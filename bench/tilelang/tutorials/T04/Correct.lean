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
open private lowerStmt lowerBody lowerPlace from VeriTile.TileLang.Scale.ThreadLaunch
open private single extents span from VeriTile.TileLang.DSL.Loops
open private result from VeriTile.TileLang.Scale.CursorEvent
open private int32Lit int64Lit from VeriTile.TileLang.Scale.CursorLoop

/-! ## 1. Addresses, Symmetric Heap, AST Specialization, and Shared Front-End Launches -/

/-- Region name produced by `ScaleArgs.ofProgram` for buffer identifier `n`. -/
abbrev bufReg (n : Name) : RegionName := ⟨n.toString⟩

private theorem bufReg_ne {s₁ s₂ : String}
    (h11 : s₁ ≠ s₂ := by decide)
    (h12 : s₁ ≠ Lean.idBeginEscape.toString ++ s₂ ++ Lean.idEndEscape.toString := by decide)
    (h21 : Lean.idBeginEscape.toString ++ s₁ ++ Lean.idEndEscape.toString ≠ s₂ := by decide)
    (h22 : Lean.idBeginEscape.toString ++ s₁ ++ Lean.idEndEscape.toString ≠
           Lean.idBeginEscape.toString ++ s₂ ++ Lean.idEndEscape.toString := by decide) :
    bufReg (Lean.Name.str .anonymous s₁) ≠ bufReg (Lean.Name.str .anonymous s₂) := by
  intro h
  exact VeriTile.TileLang.DSL.atomicName_toString_ne h11 h12 h21 h22 (by injection h)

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

/-! ## 3. Routing Instance, Symbolic Action Scripts, and `Unroll.programWithPutBlock` Correspondence -/

/-- Fixed asymmetric 1/1/2/0 Dispatch `send_splits_cumsum` table (`NUM_TOT_EXPERTS + 1 = 7`):
- Rank 0: `[0, 1, 1, 1, 1, 2, 2]` (1 row local to r0, 1 row remote to r1).
- Rank 1: `[0, 1, 1, 2, 2, 2, 2]` (2 rows remote to r0, 0 rows local to r1 — empty route). -/
def k6DispCumsum (r idx : Nat) : Int :=
  match r, idx with
  | 0, 0 => 0 | 0, 1 => 1 | 0, 2 => 1 | 0, 3 => 1 | 0, 4 => 1 | 0, 5 => 2 | 0, 6 => 2
  | 1, 0 => 0 | 1, 1 => 1 | 1, 2 => 1 | 1, 3 => 2 | 1, 4 => 2 | 1, 5 => 2 | 1, 6 => 2
  | _, _ => 0

/-- Dispatch `splits_src` / `splits_dst` 4-word (`EXPERTS_PER_RANK + 1`) header entry for
sender `r`, destination `pid`, word `j < 4` (`j < 3` is expert count, `j = 3` is `m_st`). -/
def k6DispSplitVal (r pid j : Nat) : Int :=
  if j < 3 then k6DispCumsum r (3 * pid + j + 1) - k6DispCumsum r (3 * pid + j)
  else k6DispCumsum r (3 * pid)

/-- Fixed Combine `send_splits_cumsum` table derived from Dispatch's delivered `splits_dst` headers:
- Rank 0: `[0, 1, 1, 1, 2, 2, 3]` (1 row back to r0, 2 rows back to r1).
- Rank 1: `[0, 0, 1, 1, 1, 1, 1]` (1 row back to r0, 0 rows back to r1 — empty route). -/
def k6CombCumsum (r idx : Nat) : Int :=
  match r, idx with
  | 0, 0 => 0 | 0, 1 => 1 | 0, 2 => 1 | 0, 3 => 1 | 0, 4 => 2 | 0, 5 => 2 | 0, 6 => 3
  | 1, 0 => 0 | 1, 1 => 0 | 1, 2 => 1 | 1, 3 => 1 | 1, 4 => 1 | 1, 5 => 1 | 1, 6 => 1
  | _, _ => 0

/-- Combine `recv_offset[r, pid]` table read from Dispatch's delivered `splits_dst[r, pid * 4 + 3]`:
- Rank 0: `[0, 0]`, Rank 1: `[1, 2]`. -/
def k6CombRecvOff (r pid : Nat) : Int :=
  match r, pid with
  | 0, 0 => 0 | 0, 1 => 0
  | 1, 0 => 1 | 1, 1 => 2
  | _, _ => 0

/-- Dispatch metadata precondition: `send_splits_cumsum` holds the fixed 1/1/2/0 routing table. -/
def K6DispatchMeta (σ : DistState) : Prop :=
  ∀ r : Fin 2, ∀ k : Fin 7, σ.cell (cumsumAddr r.val k.val) = .of .int (k6DispCumsum r.val k.val)

/-- Dispatch payload-cell typing precondition: every `send_tensor` cell read by `T.put_block`
carries a scalar cell admitted by `PutCut.toScalar` (e.g. `.bf16`). -/
def K6DispatchInputs (σ : DistState) : Prop :=
  ∀ r : Fin 2, ∀ off : Fin 16, (PutCut.toScalar (σ.cell (sendAddr r.val off.val))).isSome

/-- Combine metadata precondition: `send_splits_cumsum` and `recv_offset` hold the fixed Combine
routing tables derived from Dispatch's delivered `splits_dst` headers. -/
def K6CombineMeta (σ : DistState) : Prop :=
  (∀ r : Fin 2, ∀ k : Fin 7, σ.cell (cumsumAddr r.val k.val) = .of .int (k6CombCumsum r.val k.val)) ∧
  (∀ r pid : Fin 2, σ.cell (recvOffAddr r.val pid.val) = .of .int (k6CombRecvOff r.val pid.val))

/-- Combine payload-cell typing precondition: every `send_tensor` cell read by Combine's
`T.put_block` carries a scalar cell admitted by `PutCut.toScalar`. -/
def K6CombineInputs (σ : DistState) : Prop :=
  (∀ off : Fin 24, (PutCut.toScalar (σ.cell (sendAddr 0 off.val))).isSome) ∧
  (∀ off : Fin 8, (PutCut.toScalar (σ.cell (sendAddr 1 off.val))).isSome)

/-- All 4 exit-handshake signal words (`ACT_POS = 0`) start cleared at `0`. -/
def K6FreshSignals (σ : DistState) : Prop :=
  ∀ r pid : Fin 2, σ.cell (sigAddr r.val pid.val) = .of .nat 0

/-- All 4 exit-handshake signal words (`ACT_POS = 0`) reach `CALL_COUNT = 2`. -/
def K6DoneSignals (σ : DistState) : Prop :=
  ∀ r pid : Fin 2, σ.cell (sigAddr r.val pid.val) = .of .nat 2

/-- Functional postcondition of K6 BF16 Dispatch (`MODE = 0`): all 4 routed 8-element BF16 rows
land in `data_dst` at their target `(dst_rank, dst_row_base + row)` slots, all 16 `int32`
per-rank split headers land in `splits_dst`, and all 4 signal words reach `2`. -/
def K6DispatchResult (init fin : DistState) : Prop :=
  K6DoneSignals fin ∧
  (∀ col : Fin 8, fin.cell (dataDstAddr 0 (0 * 8 + col.val)) = init.cell (sendAddr 0 (0 * 8 + col.val))) ∧
  (∀ col : Fin 8, fin.cell (dataDstAddr 1 (0 * 8 + col.val)) = init.cell (sendAddr 0 (1 * 8 + col.val))) ∧
  (∀ col : Fin 8, fin.cell (dataDstAddr 0 (2 * 8 + col.val)) = init.cell (sendAddr 1 (0 * 8 + col.val))) ∧
  (∀ col : Fin 8, fin.cell (dataDstAddr 0 (3 * 8 + col.val)) = init.cell (sendAddr 1 (1 * 8 + col.val))) ∧
  (∀ r pid : Fin 2, ∀ j : Fin 4,
    fin.cell (splitsDstAddr pid.val (r.val * 4 + j.val)) = .of .int (k6DispSplitVal r.val pid.val j.val))

/-- Functional postcondition of K6 BF16 Combine (`MODE = 1`): all 4 routed 8-element BF16 rows
are returned to their originating `(dst_rank, recv_offset + row)` slots in `data_dst`, and all
4 signal words reach `2`. -/
def K6CombineResult (init fin : DistState) : Prop :=
  K6DoneSignals fin ∧
  (∀ col : Fin 8, fin.cell (dataDstAddr 0 (0 * 8 + col.val)) = init.cell (sendAddr 0 (0 * 8 + col.val))) ∧
  (∀ col : Fin 8, fin.cell (dataDstAddr 0 (1 * 8 + col.val)) = init.cell (sendAddr 1 (0 * 8 + col.val))) ∧
  (∀ col : Fin 8, fin.cell (dataDstAddr 1 (0 * 8 + col.val)) = init.cell (sendAddr 0 (1 * 8 + col.val))) ∧
  (∀ col : Fin 8, fin.cell (dataDstAddr 1 (1 * 8 + col.val)) = init.cell (sendAddr 0 (2 * 8 + col.val)))

/-- Host compaction boundary between Dispatch final state `dispFin` and Combine initial state
`combInit`: each rank packs its received `data_dst` rows into Combine's `send_tensor`, populates
`recv_offset` from Dispatch's delivered `splits_dst[r, src * 4 + 3]`, sets the matching
Combine `send_splits_cumsum`, and resets the exit-handshake `signal` words to `0`. -/
def K6CompactedFromDispatch (dispFin combInit : DistState) : Prop :=
  K6CombineMeta combInit ∧
  K6FreshSignals combInit ∧
  (∀ col : Fin 8, combInit.cell (sendAddr 0 (0 * 8 + col.val)) = dispFin.cell (dataDstAddr 0 (0 * 8 + col.val))) ∧
  (∀ col : Fin 8, combInit.cell (sendAddr 0 (1 * 8 + col.val)) = dispFin.cell (dataDstAddr 0 (2 * 8 + col.val))) ∧
  (∀ col : Fin 8, combInit.cell (sendAddr 0 (2 * 8 + col.val)) = dispFin.cell (dataDstAddr 0 (3 * 8 + col.val))) ∧
  (∀ col : Fin 8, combInit.cell (sendAddr 1 (0 * 8 + col.val)) = dispFin.cell (dataDstAddr 1 (0 * 8 + col.val))) ∧
  (∀ r src : Fin 2, combInit.cell (recvOffAddr r.val src.val) = dispFin.cell (splitsDstAddr r.val (src.val * 4 + 3)))

/-- End-to-end Dispatch → Combine round-trip restoration: every rank `r ∈ Fin 2` recovers all
`MAX_M * HIDDEN = 16` original BF16 cells of `dispInit`'s `send_tensor` in `combFin`'s `data_dst`,
and all 4 signal words reach `2`. -/
def K6RoundTripRestored (dispInit combFin : DistState) : Prop :=
  K6DoneSignals combFin ∧
  ∀ r : Fin 2, ∀ off : Fin 16, combFin.cell (dataDstAddr r.val off.val) = dispInit.cell (sendAddr r.val off.val)

private theorem k6CombineInputs_of_compacted {dispInit dispFin combInit : DistState}
    (hin : K6DispatchInputs dispInit)
    (hres : K6DispatchResult dispInit dispFin)
    (hcmp : K6CompactedFromDispatch dispFin combInit) :
    K6CombineInputs combInit := by
  obtain ⟨-, hd00, hd10, hd02, hd03, -⟩ := hres
  obtain ⟨-, -, hc00, hc01, hc02, hc10, -⟩ := hcmp
  constructor
  · intro off
    by_cases h1 : off.val < 8
    · have h := hc00 ⟨off.val, h1⟩; simp only [Nat.zero_mul, Nat.zero_add] at h
      have hd := hd00 ⟨off.val, h1⟩; simp only [Nat.zero_mul, Nat.zero_add] at hd
      rw [h, hd]; exact hin 0 ⟨off.val, by omega⟩
    · by_cases h2 : off.val < 16
      · have h := hc01 ⟨off.val - 8, by omega⟩
        have heq : 1 * 8 + (off.val - 8) = off.val := by omega
        have heq0 : 0 * 8 + (off.val - 8) = off.val - 8 := by omega
        rw [heq] at h; rw [h, hd02 ⟨off.val - 8, by omega⟩, heq0]
        exact hin 1 ⟨off.val - 8, by omega⟩
      · have h := hc02 ⟨off.val - 16, by omega⟩
        have heq : 2 * 8 + (off.val - 16) = off.val := by omega
        have heq1 : 1 * 8 + (off.val - 16) = off.val - 8 := by omega
        rw [heq] at h; rw [h, hd03 ⟨off.val - 16, by omega⟩, heq1]
        exact hin 1 ⟨off.val - 8, by omega⟩
  · intro off
    have h := hc10 off; simp only [Nat.zero_mul, Nat.zero_add] at h
    have hd := hd10 off; simp only [Nat.zero_mul, Nat.zero_add] at hd
    rw [h, hd]
    exact hin 0 ⟨1 * 8 + off.val, by omega⟩

private theorem k6RoundTrip_of_results {dispInit dispFin combInit combFin : DistState}
    (hd : K6DispatchResult dispInit dispFin)
    (hcmp : K6CompactedFromDispatch dispFin combInit)
    (hc : K6CombineResult combInit combFin) :
    K6RoundTripRestored dispInit combFin := by
  obtain ⟨-, hd00, hd10, hd02, hd03, -⟩ := hd
  obtain ⟨-, -, hcm00, hcm01, hcm02, hcm10, -⟩ := hcmp
  obtain ⟨hdone, hc00, hc01, hc10, hc11⟩ := hc
  refine ⟨hdone, fun r off => ?_⟩
  fin_cases r
  · by_cases h1 : off.val < 8
    · have a := hc00 ⟨off.val, h1⟩; have b := hcm00 ⟨off.val, h1⟩; have c := hd00 ⟨off.val, h1⟩
      simpa using a.trans (b.trans c)
    · have a := hc01 ⟨off.val - 8, by omega⟩; have b := hcm10 ⟨off.val - 8, by omega⟩; have c := hd10 ⟨off.val - 8, by omega⟩
      have heq : 1 * 8 + (off.val - 8) = off.val := by omega
      rw [heq] at a c; exact a.trans (b.trans c)
  · by_cases h1 : off.val < 8
    · have a := hc10 ⟨off.val, h1⟩; have b := hcm01 ⟨off.val, h1⟩; have c := hd02 ⟨off.val, h1⟩
      simpa using a.trans (b.trans c)
    · have a := hc11 ⟨off.val - 8, by omega⟩; have b := hcm02 ⟨off.val - 8, by omega⟩; have c := hd03 ⟨off.val - 8, by omega⟩
      have heq : 1 * 8 + (off.val - 8) = off.val := by omega
      rw [heq] at a c; exact a.trans (b.trans c)

/-! ### Symbolic Per-Thread Action Scripts -/

/-- Symbolic event action emitted by a K6 thread through `Unroll.programWithPutBlock`. -/
inductive K6Act where
  | putLoad (src : Addr)
  | putStore (dst : Addr)
  | syncBump (c : Cta) (ph : Nat)
  | syncWait (c : Cta) (ph : Nat)
  | storeSig (p : Addr) (val : Nat) (m : Dist.Mode)
  | waitSig (p : Addr) (val : Nat) (m : Dist.Mode)
  deriving DecidableEq

/-- Exact `(Event, AccessValue)` emitted by a `K6Act` given an optional pending loaded cell. -/
def K6Act.matches (act : K6Act) (pend : Option MemCell) (e : Event) (d : AccessValue) : Prop :=
  match act with
  | .putLoad src => e = .access .load src .plain ∧ d = .noValue
  | .putStore dst => ∃ cell, pend = some cell ∧ e = .access .store dst .plain ∧ d = .store cell
  | .syncBump c ph => e = SyncCut.half c 1 ph ∧ d = .noValue
  | .syncWait c ph => e = SyncCut.half c 1 ph ∧ d = .noValue
  | .storeSig p val m => e = .access .store p m ∧ d = .store (.of .nat val)
  | .waitSig p val m => e = .wait (.word p) .eq val m ∧ d = .noValue

def k6CopyActs (src dst : Addr) (n : Nat) : List K6Act :=
  (List.range n).flatMap fun i => [.putLoad (PutCut.shift src i), .putStore (PutCut.shift dst i)]

def k6SyncActs (c : Cta) (ph : Nat) : List K6Act :=
  [.syncBump c ph, .syncWait c (ph + 1)]

def k6ExitActs (sm wm : Dist.Mode) (r pid ph : Nat) : List K6Act :=
  k6SyncActs (k6Cta r pid) ph ++
  [.storeSig (sigAddr pid r) 2 sm, .waitSig (sigAddr r pid) 2 wm] ++
  k6SyncActs (k6Cta r pid) (ph + 2)

/-- Exact event script of thread `(r, pid)` in K6 Dispatch (`MODE = 0`). -/
def k6DispActs (sm wm : Dist.Mode) (r pid : Nat) : List K6Act :=
  let mSt := (k6DispCumsum r (3 * pid)).toNat
  let nRows := (k6DispCumsum r (3 * pid + 3) - k6DispCumsum r (3 * pid)).toNat
  let dstRowBase := r * 2
  let stage1 := (List.range nRows).flatMap fun row =>
    k6CopyActs (sendAddr r ((mSt + row) * 8)) (dataSrcAddr r ((mSt + row) * 8)) 8
  let stage2 := (List.range nRows).flatMap fun row =>
    k6CopyActs (dataSrcAddr r ((mSt + row) * 8)) (dataDstAddr pid ((dstRowBase + row) * 8)) 8
  let splits := k6CopyActs (splitsSrcAddr r (pid * 4)) (splitsDstAddr pid (r * 4)) 4
  stage1 ++ k6SyncActs (k6Cta r pid) 0 ++ stage2 ++ splits ++ k6ExitActs sm wm r pid 2

/-- Exact event script of thread `(r, pid)` in K6 Combine (`MODE = 1`). -/
def k6CombActs (sm wm : Dist.Mode) (r pid : Nat) : List K6Act :=
  let mSt := (k6CombCumsum r (3 * pid)).toNat
  let nRows := (k6CombCumsum r (3 * pid + 3) - k6CombCumsum r (3 * pid)).toNat
  let srcRowBase := pid * 2
  let dstRowBase := (k6CombRecvOff r pid).toNat
  let stage1 := (List.range nRows).flatMap fun row =>
    k6CopyActs (sendAddr r ((mSt + row) * 8)) (dataSrcAddr r ((srcRowBase + row) * 8)) 8
  let stage2 := (List.range nRows).flatMap fun row =>
    k6CopyActs (dataSrcAddr r ((srcRowBase + row) * 8)) (dataDstAddr pid ((dstRowBase + row) * 8)) 8
  stage1 ++ k6SyncActs (k6Cta r pid) 0 ++ stage2 ++ k6ExitActs sm wm r pid 2

/-- Apply a list of `DistState.putCell` writes left-to-right (Segment 1 local writes). -/
def applyCells : List (Addr × MemCell) → DistState → DistState
  | [], σ => σ
  | (p, v) :: ws, σ => applyCells ws (σ.putCell p v)

/-- Dispatch Segment 1 writes (`splits_src[r, pid * 4 + 0..3]`). -/
def k6DispInitWrites (r pid : Nat) : List (Addr × MemCell) :=
  [ (splitsSrcAddr r (pid * 4 + 0), .of .int (k6DispSplitVal r pid 0)),
    (splitsSrcAddr r (pid * 4 + 1), .of .int (k6DispSplitVal r pid 1)),
    (splitsSrcAddr r (pid * 4 + 2), .of .int (k6DispSplitVal r pid 2)),
    (splitsSrcAddr r (pid * 4 + 3), .of .int (k6DispSplitVal r pid 3)) ]

/-- Dispatch Segment 1 read-only address envelope (`send_splits_cumsum` on rank `r`). -/
def k6DispInitReads (r : Nat) : Set Addr :=
  { p | ∃ k : Fin 7, p = cumsumAddr r k.val }

/-- Combine Segment 1 read-only address envelope (`send_splits_cumsum` + `recv_offset` on rank `r`). -/
def k6CombInitReads (r : Nat) : Set Addr :=
  { p | (∃ k : Fin 7, p = cumsumAddr r k.val) ∨ (∃ pid : Fin 2, p = recvOffAddr r pid.val) }

/-- Inductive simulation witness that an `Unroll.programWithPutBlock` cursor executes the exact
action list `acts` with memory-preserving empty-footprint segments and symbolic `put_block` cell
forwarding. -/
inductive Follows (prog : AgentProgram (Except String Scale.Cursor)) (a : Agent) :
    Except String Scale.Cursor → List K6Act → Option MemCell → Prop
  | finish {c : Scale.Cursor} :
      (∀ σ : DistState,
        (prog.segment (.ok c)).run σ = some σ ∧
        (prog.segment (.ok c)).reads σ = ∅ ∧
        (prog.segment (.ok c)).writes σ = ∅ ∧
        prog.next (.ok c) σ = .finish) →
      Follows prog a (.ok c) [] none
  | stepNonLoad {c : Scale.Cursor} {act : K6Act} {e : Event} {d : AccessValue}
      {k : List (Option MemCell) → Except String Scale.Cursor}
      {rest : List K6Act} {pend : Option MemCell} :
      act.matches pend e d →
      (∀ src, act ≠ .putLoad src) →
      (∀ σ : DistState,
        (prog.segment (.ok c)).run σ = some σ ∧
        (prog.segment (.ok c)).reads σ = ∅ ∧
        (prog.segment (.ok c)).writes σ = ∅ ∧
        prog.next (.ok c) σ = .emitGroup ⟨a, e, d⟩ [] k) →
      (∀ vs, Follows prog a (k vs) rest none) →
      Follows prog a (.ok c) (act :: rest) pend
  | stepLoad {c : Scale.Cursor} {src : Addr}
      {k : List (Option MemCell) → Except String Scale.Cursor}
      {rest : List K6Act} :
      (∀ σ : DistState,
        (prog.segment (.ok c)).run σ = some σ ∧
        (prog.segment (.ok c)).reads σ = ∅ ∧
        (prog.segment (.ok c)).writes σ = ∅ ∧
        prog.next (.ok c) σ = .emitGroup ⟨a, .access .load src .plain, .noValue⟩ [] k) →
      (∀ cell, (PutCut.toScalar cell).isSome → Follows prog a (k [some cell]) rest (some cell)) →
      Follows prog a (.ok c) (.putLoad src :: rest) none

/-- Initial-segment witness: Segment 1 runs under metadata predicate `P`, reads within `rds`,
writes exactly `wrs` via `applyCells`, emits the first action of `acts`, and hands off to
memory-independent `Follows` for every remaining step. -/
inductive InitFollows (P : DistState → Prop) (rds : Set Addr) (wrs : List (Addr × MemCell))
    (prog : AgentProgram (Except String Scale.Cursor)) (a : Agent) :
    Except String Scale.Cursor → List K6Act → Prop
  | stepNonLoad {c : Scale.Cursor} {act : K6Act} {e : Event} {d : AccessValue}
      {k : List (Option MemCell) → Except String Scale.Cursor}
      {rest : List K6Act} :
      act.matches none e d →
      (∀ src, act ≠ .putLoad src) →
      (∀ σ : DistState, P σ →
        (prog.segment (.ok c)).run σ = some (applyCells wrs σ) ∧
        (prog.segment (.ok c)).reads σ ⊆ rds ∧
        (∀ p, p ∈ (prog.segment (.ok c)).writes σ ↔ p ∈ wrs.map Prod.fst) ∧
        prog.next (.ok c) σ = .emitGroup ⟨a, e, d⟩ [] k) →
      (∀ vs, Follows prog a (k vs) rest none) →
      InitFollows P rds wrs prog a (.ok c) (act :: rest)
  | stepLoad {c : Scale.Cursor} {src : Addr}
      {k : List (Option MemCell) → Except String Scale.Cursor}
      {rest : List K6Act} :
      (∀ σ : DistState, P σ →
        (prog.segment (.ok c)).run σ = some (applyCells wrs σ) ∧
        (prog.segment (.ok c)).reads σ ⊆ rds ∧
        (∀ p, p ∈ (prog.segment (.ok c)).writes σ ↔ p ∈ wrs.map Prod.fst) ∧
        prog.next (.ok c) σ = .emitGroup ⟨a, .access .load src .plain, .noValue⟩ [] k) →
      (∀ cell, (PutCut.toScalar cell).isSome → Follows prog a (k [some cell]) rest (some cell)) →
      InitFollows P rds wrs prog a (.ok c) (.putLoad src :: rest)

/-! ### Generic `Unroll.programWithPutBlock` Pure/Flat Step Helpers -/

private theorem unit_stop_step {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Scale.Cursor} {s : Statement} {ss : List Statement}
    {nx : Next (Except String Scale.Cursor)}
    (htodo : p.todo = s :: ss)
    (hpending : p.pending = none)
    (hterm : p.terminal = none)
    (hnest : Macro.anyNestedList (Scale.Cursor.site p.signals) p.code = Bool.true)
    (hstop : Unroll.stop p.signals s = Bool.true)
    (hcut : Unroll.cutInWithPutBlock ctx layout p (p.frame (.single default)) = .ok nx) :
    ∀ σ : DistState,
      ((Unroll.programWithPutBlock ctx layout).segment (.ok p)).run σ = some σ ∧
      ((Unroll.programWithPutBlock ctx layout).segment (.ok p)).reads σ = ∅ ∧
      ((Unroll.programWithPutBlock ctx layout).segment (.ok p)).writes σ = ∅ ∧
      (Unroll.programWithPutBlock ctx layout).next (.ok p) σ = nx := by
  have hres : Nested.resume p (s :: ss) = p := by
    cases p; simp only [Nested.resume]; simp only at htodo hpending hterm
    subst htodo; subst hpending; subst hterm; rfl
  have hcutσ : ∀ τ, Unroll.cutInWithPutBlock ctx layout p (p.frame τ) = .ok nx := by
    intro τ
    have hm := Unroll.cutInWith_memory Cursor.resolveCutWithPutBlock ctx layout p (p.frame (.single default)) τ
    change Unroll.cutInWithPutBlock ctx layout p (p.frame τ) =
      Unroll.cutInWithPutBlock ctx layout p (p.frame (.single default)) at hm
    rw [hm, hcut]
  have hwalk : ∀ τ,
      (Unroll.walkWithPutBlock ctx layout p).run (p.frame τ) = .ok (p.frame τ, s :: ss) ∧
      (Unroll.walkWithPutBlock ctx layout p).reads (p.frame τ) = ∅ ∧
      (Unroll.walkWithPutBlock ctx layout p).writes (p.frame τ) = ∅ := by
    intro τ
    unfold Unroll.walkWithPutBlock Unroll.walkWith
    rw [if_pos hnest, hpending, htodo]
    simp only [LocalWord.writeback, Walk.seq, Walk.fx, Fx.seq, Fx.ok, Unroll.walkL]
    rw [Unroll.walkS.eq_def]
    cases s <;>
      simp only [Unroll.plain, hstop, ↓reduceIte, Walk.leaf, Fx.cond, Fx.ok,
        Bind.bind, Except.bind, Functor.map, Except.map,
        Unroll.checkWith, List.append_nil, hres, hcutσ τ, Set.empty_union] <;>
      exact ⟨trivial, trivial, trivial⟩
  intro σ
  obtain ⟨hrun, hrd, hwr⟩ := hwalk σ
  refine ⟨?_, hrd, hwr, ?_⟩
  · show (Prod.fst <$> (Unroll.walkWithPutBlock ctx layout p).run (p.frame σ)).toOption.map (·.memory) = some σ
    rw [hrun]; rfl
  · show ((Unroll.walkWithPutBlock ctx layout p).run (p.frame σ) >>= fun fr =>
        Unroll.cutInWithPutBlock ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish = nx
    rw [hrun]
    show (Unroll.cutInWithPutBlock ctx layout (Nested.resume p (s :: ss)) (p.frame σ)).toOption.getD .finish = nx
    rw [hres, hcutσ σ]; rfl

private theorem flat_site_step {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Scale.Cursor} {s : Statement} {ss : List Statement}
    {nx : Next (Except String Scale.Cursor)}
    (htodo : p.todo = s :: ss)
    (hpending : p.pending = none)
    (hterm : p.terminal = none)
    (hsite : Scale.Cursor.site p.signals s = Bool.true)
    (hcut : (Scale.Cursor.start (p.frame (.single default)) ss p.signals).resolveCutWithPutBlock s ctx.agent layout = .ok nx) :
    ∀ σ : DistState,
      ((Unroll.programWithPutBlock ctx layout).segment (.ok p)).run σ = some σ ∧
      ((Unroll.programWithPutBlock ctx layout).segment (.ok p)).reads σ = ∅ ∧
      ((Unroll.programWithPutBlock ctx layout).segment (.ok p)).writes σ = ∅ ∧
      (Unroll.programWithPutBlock ctx layout).next (.ok p) σ = nx := by
  have hcode : p.code = [] := by simp [Scale.Cursor.code, htodo, hsite]
  have hrest : p.rest = s :: ss := by simp [Scale.Cursor.rest, htodo, hsite]
  have hnest : Macro.anyNestedList (Scale.Cursor.site p.signals) p.code = Bool.false := by rw [hcode]; rfl
  have hstart : ∀ τ, Scale.Cursor.start (p.frame τ) ss p.signals =
      Scale.Cursor.start (p.frame (.single default)) ss p.signals := fun _ => rfl
  have hcutAfter : ∀ τ, p.cutAfterWith Cursor.resolveCutWithPutBlock ctx layout (p.frame τ) = .ok nx := by
    intro τ
    simp only [Scale.Cursor.cutAfterWith, hterm, hrest, hstart τ, hcut]
  have hres : Nested.resume p (s :: ss) = p := by
    cases p; simp only [Nested.resume]; simp only at htodo hpending hterm
    subst htodo; subst hpending; subst hterm; rfl
  have hwalk : ∀ τ,
      (Unroll.walkWithPutBlock ctx layout p).run (p.frame τ) = .ok (p.frame τ, s :: ss) ∧
      (Unroll.walkWithPutBlock ctx layout p).reads (p.frame τ) = ∅ ∧
      (Unroll.walkWithPutBlock ctx layout p).writes (p.frame τ) = ∅ := by
    intro τ
    unfold Unroll.walkWithPutBlock Unroll.walkWith
    rw [if_neg (by rw [hnest]; decide)]
    simp only [Nested.flatWith, Scale.Cursor.checkedEffectWith, Scale.Cursor.effect,
      Scale.Cursor.localPrefix, hcode, Macro.anyNestedList, Bool.false_eq_true, ↓reduceIte,
      hpending, LocalWord.writeback, stmtsFx, Fx.seq, Fx.ok, Fx.cond,
      hcutAfter τ, hrest, Bind.bind, Except.bind, Functor.map, Except.map, Set.empty_union]
    exact ⟨trivial, trivial, trivial⟩
  intro σ
  obtain ⟨hrun, hrd, hwr⟩ := hwalk σ
  have hnu : Unroll.unitHead? p.signals s = none := by
    cases s <;> simp [Unroll.unitHead?, Scale.Cursor.site] at hsite ⊢
  refine ⟨?_, hrd, hwr, ?_⟩
  · show (Prod.fst <$> (Unroll.walkWithPutBlock ctx layout p).run (p.frame σ)).toOption.map (·.memory) = some σ
    rw [hrun]; rfl
  · show ((Unroll.walkWithPutBlock ctx layout p).run (p.frame σ) >>= fun fr =>
        Unroll.cutInWithPutBlock ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish = nx
    rw [hrun]
    show (Unroll.cutInWithPutBlock ctx layout (Nested.resume p (s :: ss)) (p.frame σ)).toOption.getD .finish = nx
    have hrest : p.rest = s :: ss := by
      simp [Scale.Cursor.rest, htodo, hsite]
    rw [← hrest]
    unfold Unroll.cutInWithPutBlock
    rw [Unroll.cutInWith_rest, hcutAfter σ]; rfl

private theorem exitAt_lowering {f g : Expr.Frame} {i : Name} {v : Nat} {Rb ss : List Statement}
    {c : Scale.Cursor}
    (hfix : c.fixed = g.fixed) (hfl : c.floats = g.floats)
    (hne : c.names ≠ g.names)
    (huser : Unroll.userNames c.names = Unroll.userNames g.names)
    (hnonreg : (Unroll.loweringNames c.names).all (fun p => Unroll.isNonRegion p.2) = Bool.true) :
    Unroll.exitAt f g i v Rb ss c =
      .ok { Unroll.exitTo f i v ss c with
        names := Unroll.loweringNames c.names ++ Unroll.userNames f.names
        todo := Unroll.unit i v (Rb ++ c.todo) :: ss } := by
  unfold Unroll.exitAt
  rw [if_pos ⟨hfix, hfl, Or.inr ⟨huser, hnonreg⟩⟩, if_neg hne]

private theorem exitAt_same {f g : Expr.Frame} {i : Name} {v : Nat} {Rb ss : List Statement}
    {c : Scale.Cursor}
    (hnames : c.names = g.names) (hfix : c.fixed = g.fixed) (hfl : c.floats = g.floats) :
    Unroll.exitAt f g i v Rb ss c =
      .ok { Unroll.exitTo f i v ss c with
        names := f.names
        todo := Unroll.unit i v (Rb ++ c.todo) :: ss } := by
  unfold Unroll.exitAt
  rw [if_pos ⟨hfix, hfl, Or.inl hnames⟩, if_pos hnames]

private theorem isNonRegion_of_toScalar {cell : MemCell} {v : Expr.Scalar}
    (h : PutCut.toScalar cell = some v) : Unroll.isNonRegion v = Bool.true := by
  obtain ⟨d, x⟩ := cell
  cases d <;> simp only [PutCut.toScalar, Option.some.injEq, reduceCtorEq] at h <;> subst h <;> rfl

/-- Pure scalar expression: reads no memory. -/
private def pureVal : Value → Bool
  | .integer _ | .boolean _ | .ident _ | .string _ => Bool.true
  | .neg x => pureVal x
  | .binary _ x y => pureVal x && pureVal y
  | _ => Bool.false

private theorem pureVal_reads : ∀ {v : Value}, pureVal v = Bool.true → ∀ (f : Expr.Frame),
    Expr.evalReads f v = ∅
  | .integer _, _, _ => rfl
  | .boolean _, _, _ => rfl
  | .ident _, _, _ => rfl
  | .string _, _, _ => rfl
  | .neg x, h, f => by
    simp only [Expr.evalReads]
    exact pureVal_reads (v := x) h f
  | .binary _ x y, h, f => by
    have h' : pureVal x = Bool.true ∧ pureVal y = Bool.true := Bool.and_eq_true _ _ |>.mp h
    simp only [Expr.evalReads, pureVal_reads (v := x) h'.1 f, pureVal_reads (v := y) h'.2 f, Set.empty_union]
  | .decimal _, h, _ | .tuple _, h, _ | .list _, h, _ | .index _ _, h, _
  | .not _, h, _ | .conditional _ _ _, h, _ | .call _ _, h, _
  | .layout _ _ _, h, _ | .layoutMap _ _, h, _ => by cases h
termination_by v => sizeOf v

private theorem pureVal_eval {v : Value} (h : pureVal v = Bool.true) (f : Expr.Frame) (σ : DistState) :
    Expr.eval { f with memory := σ } v = Expr.eval f v ∧ Expr.evalReads f v = ∅ := by
  have hr := pureVal_reads h f
  exact ⟨(Expr.eval_congr f σ v (by rw [hr]; intro _ h'; cases h')).1, hr⟩

private def PureWalk (W : Walk) : Prop :=
  ∀ f σ, W.reads f = ∅ ∧ W.writes f = ∅ ∧
    ∀ g r, W.run f = .ok (g, r) →
      g.memory = f.memory ∧ W.run { f with memory := σ } = .ok ({ g with memory := σ }, r)

private def PureFx (F : Fx) : Prop :=
  ∀ f σ, F.reads f = ∅ ∧ F.writes f = ∅ ∧
    ∀ g, F.run f = .ok g →
      g.memory = f.memory ∧ F.run { f with memory := σ } = .ok { g with memory := σ }

private theorem pureFx_ok : PureFx Fx.ok := fun _ _ => ⟨rfl, rfl, fun _ h => by cases h; exact ⟨rfl, rfl⟩⟩

private theorem pureFx_assign {ctx : Worker} {x : Name} {v : Value} (hv : pureVal v = Bool.true)
    (halloc : ctx.allocs = []) :
    PureFx (stmtFx ctx (.assign (.variable x) v)) := by
  intro f σ
  have hstmt : stmtFx ctx (.assign (.variable x) v) = stepFx (.assign (.variable x) v) := by
    cases v <;> simp [stmtFx, halloc]
  rw [hstmt]
  obtain ⟨_, hr⟩ := pureVal_eval hv f σ
  have hreads : Expr.stepReads f (.assign (.variable x) v) = ∅ := by simp [Expr.stepReads, hr]
  have hwrites : Expr.stepWrites f (.assign (.variable x) v) = ∅ := rfl
  refine ⟨hreads, hwrites, fun g hg => ?_⟩
  have hag : DistState.AgreesOn (Expr.stepReads f (.assign (.variable x) v)) f.memory σ := by
    rw [hreads]; intro _ h'; cases h'
  obtain ⟨ns, w, rfl, hσ, hw, -⟩ := (Expr.step_congr f σ (.assign (.variable x) v) hag).2.2 g hg
  cases w with
  | none => exact ⟨rfl, hσ⟩
  | some pc =>
    rw [hwrites] at hw
    have : pc.1 ∈ (∅ : Set Addr) := by rw [hw]; simp [Expr.writeSet]
    exact absurd this (Set.notMem_empty _)

private theorem pureWalk_leaf {chk : Expr.Frame → Except String Unit} {r : List Statement}
    (hmem : ∀ f σ, chk { f with memory := σ } = chk f) :
    PureWalk (.leaf chk r) := by
  intro f σ
  refine ⟨by simp [Walk.leaf, Fx.cond, Fx.ok]; cases chk f <;> rfl,
          by simp [Walk.leaf, Fx.cond, Fx.ok]; cases chk f <;> rfl, fun g r' hg => ?_⟩
  simp only [Walk.leaf, Functor.map, Except.map] at hg ⊢
  cases hc : chk f with
  | error e => rw [hc] at hg; cases hg
  | ok u =>
    rw [hc] at hg; cases hg
    rw [hmem f σ, hc]; exact ⟨rfl, rfl⟩

private theorem pureWalk_fail (e : String) : PureWalk (.fail e) := by
  intro _ _
  exact ⟨rfl, rfl, fun _ _ h => by cases h⟩

private theorem pureWalk_seq {F : Fx} {W : Walk} (hF : PureFx F) (hW : PureWalk W) :
    PureWalk (.seq F W) := by
  intro f σ
  obtain ⟨hrF, hwF, hrunF⟩ := hF f σ
  refine ⟨?_, ?_, fun g r hg => ?_⟩
  · simp only [Walk.seq, Fx.seq, Walk.fx, hrF, Set.empty_union]
    cases hf : F.run f with
    | error _ => rfl
    | ok f1 => exact (hW f1 σ).1
  · simp only [Walk.seq, Fx.seq, Walk.fx, hwF, Set.empty_union]
    cases hf : F.run f with
    | error _ => rfl
    | ok f1 => exact (hW f1 σ).2.1
  · simp only [Walk.seq, Bind.bind, Except.bind] at hg ⊢
    cases hf : F.run f with
    | error _ => rw [hf] at hg; cases hg
    | ok f1 =>
      rw [hf] at hg
      obtain ⟨hm1, hf1⟩ := hrunF f1 hf
      obtain ⟨hm2, hw2⟩ := (hW f1 σ).2.2 g r hg
      rw [hf1]
      exact ⟨hm2.trans hm1, hw2⟩

private theorem pureWalk_cond {α : Type} {ev : Expr.Frame → Except String α}
    {rd : Expr.Frame → Set Addr} {k : α → Walk}
    (hrd : ∀ f, rd f = ∅) (hev : ∀ f σ, ev { f with memory := σ } = ev f)
    (hk : ∀ a, PureWalk (k a)) : PureWalk (.cond ev rd k) := by
  intro f σ
  refine ⟨?_, ?_, fun g r hg => ?_⟩
  · simp only [Walk.cond, Fx.cond, Walk.fx, hrd, Set.empty_union]
    cases hv : ev f with
    | error _ => rfl
    | ok a => exact (hk a f σ).1
  · simp only [Walk.cond, Fx.cond, Walk.fx]
    cases hv : ev f with
    | error _ => rfl
    | ok a => exact (hk a f σ).2.1
  · simp only [Walk.cond, Bind.bind, Except.bind] at hg ⊢
    cases hv : ev f with
    | error _ => rw [hv] at hg; cases hg
    | ok a =>
      rw [hv] at hg
      rw [hev f σ, hv]
      exact (hk a f σ).2.2 g r hg

private theorem pureWalk_dynK {ctx : Worker} {signals : List Name}
    {chk : List Statement → Expr.Frame → Except String Unit}
    (hchk : ∀ r f σ, chk r { f with memory := σ } = chk r f)
    {i : Name} {B : List Statement} {Wb : Walk} {after : List Statement} {K : Walk}
    (hK : PureWalk K) (hWb : PureWalk Wb) :
    ∀ vs : List Nat, PureWalk (Unroll.dynK ctx signals chk i B Wb after K vs)
  | [] => hK
  | v :: vs => by
    have ih := @pureWalk_dynK ctx signals chk hchk i B Wb after K hK hWb vs
    intro f σ
    unfold Unroll.dynK Unroll.scopeW
    obtain ⟨hrb, hwb, hrunb⟩ := hWb (Unroll.enter f i v) σ
    refine ⟨?_, ?_, fun g r hg => ?_⟩
    · simp only [hrb, Set.empty_union]
      cases h1 : Wb.run (Unroll.enter f i v) with
      | error _ => rfl
      | ok gr =>
        rcases gr with ⟨g1, r1⟩
        cases r1 with
        | nil => exact (ih { f with memory := g1.memory } σ).1
        | cons t S =>
          simp only [Unroll.iterCont]
          split
          · simp only [Walk.cond, Fx.cond, Walk.fx, Set.empty_union]
            cases Unroll.scopeStop ctx i v { f with memory := g1.memory } g1 (t :: S) with
            | error _ => rfl
            | ok B' => exact (pureWalk_leaf (hchk _) { f with memory := g1.memory } σ).1
          · rfl
    · simp only [hwb, Set.empty_union]
      cases h1 : Wb.run (Unroll.enter f i v) with
      | error _ => rfl
      | ok gr =>
        rcases gr with ⟨g1, r1⟩
        cases r1 with
        | nil => exact (ih { f with memory := g1.memory } σ).2.1
        | cons t S =>
          simp only [Unroll.iterCont]
          split
          · simp only [Walk.cond, Fx.cond, Walk.fx]
            cases Unroll.scopeStop ctx i v { f with memory := g1.memory } g1 (t :: S) with
            | error _ => rfl
            | ok B' => exact (pureWalk_leaf (hchk _) { f with memory := g1.memory } σ).2.1
          · rfl
    · simp only [Bind.bind, Except.bind] at hg ⊢
      cases h1 : Wb.run (Unroll.enter f i v) with
      | error _ => rw [h1] at hg; cases hg
      | ok gr =>
        rcases gr with ⟨g1, r1⟩
        rw [h1] at hg
        obtain ⟨hm1, hw1⟩ := hrunb g1 r1 h1
        have henter : Unroll.enter { f with memory := σ } i v = { Unroll.enter f i v with memory := σ } := rfl
        rw [henter, hw1]
        have hf1 : ({ f with memory := g1.memory } : Expr.Frame) = f := by
          cases f; simp only [Unroll.enter] at hm1; simp [hm1]
        cases r1 with
        | nil =>
          simp only [Unroll.iterCont] at hg ⊢
          rw [hf1] at hg
          exact (ih f σ).2.2 g r hg
        | cons t S =>
          simp only [Unroll.iterCont] at hg ⊢
          by_cases hcond : ((Scale.Cursor.site signals t && (Macro.rebinds t).isEmpty) ||
              (Unroll.unitHead? signals t).isSome) = Bool.true
          · simp only [hcond, ↓reduceIte, Walk.cond, Bind.bind, Except.bind] at hg ⊢
            rw [hf1] at hg
            have hss : Unroll.scopeStop ctx i v { f with memory := σ } { g1 with memory := σ } (t :: S) =
                Unroll.scopeStop ctx i v f g1 (t :: S) := by
              rw [Unroll.scopeStop_memory]
              rfl
            rw [hss]
            cases hs : Unroll.scopeStop ctx i v f g1 (t :: S) with
            | error _ => rw [hs] at hg; cases hg
            | ok B' =>
              rw [hs] at hg
              exact (pureWalk_leaf (hchk _) f σ).2.2 g r hg
          · simp only [hcond] at hg; cases hg

mutual
private def pureStmt (signals : List Name) (s : Statement) : Bool :=
  if Scale.Cursor.site signals s then Bool.true
  else match s with
    | .assign (.variable _) v => pureVal v
    | .branch c yes no => pureVal c && pureStmts signals yes && pureStmts signals no
    | .loop bs it args body =>
      match (Statement.loop bs it args body).loopForm with
      | .ok l =>
        (match l.schedule with | .pipelined st => pureVal st | _ => Bool.true) &&
        l.ranges.all (fun r => pureVal r.start && pureVal r.stop && pureVal r.step) &&
        pureStmts signals body
      | .error _ => Bool.false
    | _ => Bool.false

private def pureStmts (signals : List Name) : List Statement → Bool
  | [] => Bool.true
  | s :: ss => pureStmt signals s && pureStmts signals ss
end

private theorem planReads_empty_of_pure {l : LoopForm}
    (hs : (match l.schedule with | .pipelined st => pureVal st | _ => Bool.true) = Bool.true)
    (hr : l.ranges.all (fun r => pureVal r.start && pureVal r.stop && pureVal r.step) = Bool.true)
    (f : Expr.Frame) : planReads f l = ∅ := by
  have hv : ∀ v ∈ loopValues l, pureVal v = Bool.true := by
    intro v hv
    simp only [loopValues, List.mem_append, List.mem_flatMap] at hv
    rcases hv with hst | ⟨r, hrMem, hvMem⟩
    · cases hsc : l.schedule with
      | pipelined st =>
        rw [hsc] at hst hs
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hst
        subst hst; exact hs
      | _ => rw [hsc] at hst; simp at hst
    · have hr' := (List.all_eq_true.mp hr) r hrMem
      simp only [Bool.and_eq_true] at hr'
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hvMem
      rcases hvMem with rfl | rfl | rfl
      · exact hr'.1.1
      · exact hr'.1.2
      · exact hr'.2
  ext p
  simp only [planReads, Set.mem_setOf_eq, Set.mem_empty_iff_false, iff_false, not_exists]
  intro v ⟨hv', hp⟩
  have := (pureVal_eval (hv v hv') f f.memory).2
  rw [this] at hp; exact hp

private theorem pureFx_seq {F G : Fx} (hF : PureFx F) (hG : PureFx G) :
    PureFx (Fx.seq F G) := by
  intro f σ
  obtain ⟨hrF, hwF, hrunF⟩ := hF f σ
  refine ⟨?_, ?_, fun g hg => ?_⟩
  · simp only [Fx.seq, hrF, Set.empty_union]
    cases hf : F.run f with
    | error _ => rfl
    | ok f1 => exact (hG f1 σ).1
  · simp only [Fx.seq, hwF, Set.empty_union]
    cases hf : F.run f with
    | error _ => rfl
    | ok f1 => exact (hG f1 σ).2.1
  · simp only [Fx.seq, Bind.bind, Except.bind] at hg ⊢
    cases hf : F.run f with
    | error _ => rw [hf] at hg; cases hg
    | ok f1 =>
      rw [hf] at hg
      obtain ⟨hm1, hf1⟩ := hrunF f1 hf
      obtain ⟨hm2, hg2⟩ := (hG f1 σ).2.2 g hg
      rw [hf1]
      exact ⟨hm2.trans hm1, hg2⟩

private theorem pureFx_fail (e : String) : PureFx (Fx.fail e) :=
  fun _ _ => ⟨rfl, rfl, fun _ h => by cases h⟩

private theorem pureFx_cond {α : Type} {ev : Expr.Frame → Except String α}
    {rd : Expr.Frame → Set Addr} {k : α → Fx}
    (hrd : ∀ f, rd f = ∅) (hev : ∀ f σ, ev { f with memory := σ } = ev f)
    (hk : ∀ a, PureFx (k a)) : PureFx (Fx.cond ev rd k) := by
  intro f σ
  refine ⟨?_, ?_, fun g hg => ?_⟩
  · simp only [Fx.cond, hrd, Set.empty_union]
    cases hv : ev f with
    | error _ => rfl
    | ok a => exact (hk a f σ).1
  · simp only [Fx.cond]
    cases hv : ev f with
    | error _ => rfl
    | ok a => exact (hk a f σ).2.1
  · simp only [Fx.cond, Bind.bind, Except.bind] at hg ⊢
    cases hv : ev f with
    | error _ => rw [hv] at hg; cases hg
    | ok a =>
      rw [hv] at hg; rw [hev f σ, hv]
      exact (hk a f σ).2.2 g hg

private theorem pureFx_scope (bs : List (Name × Expr.Scalar)) {F : Fx} (hF : PureFx F) :
    PureFx (Fx.scope bs F) := by
  intro f σ
  let f0 : Expr.Frame := { f with names := bs ++ f.names, fixed := bs.map Prod.fst ++ f.fixed }
  obtain ⟨hr, hw, hrun⟩ := hF f0 σ
  refine ⟨hr, hw, fun g hg => ?_⟩
  simp only [Fx.scope, Exec.iteration, Bind.bind, Except.bind, Pure.pure, Except.pure] at hg ⊢
  cases h1 : F.run f0 with
  | error _ => rw [h1] at hg; cases hg
  | ok g1 =>
    rw [h1] at hg; cases hg
    obtain ⟨hm1, h1'⟩ := hrun g1 h1
    have hf0 : ({ { f with memory := σ } with
        names := bs ++ f.names, fixed := bs.map Prod.fst ++ f.fixed } : Expr.Frame) =
        { f0 with memory := σ } := rfl
    rw [hf0, h1']
    exact ⟨hm1, rfl⟩

private theorem pureFx_iter {β : Type} {k : β → Fx} (hk : ∀ b, PureFx (k b)) :
    ∀ plan : List β, PureFx (Fx.iter k plan)
  | [] => pureFx_ok
  | b :: bs => pureFx_seq (hk b) (pureFx_iter hk bs)

private theorem pureFx_stmt_and_stmts {ctx : Worker} {signals : List Name} (halloc : ctx.allocs = []) :
    (∀ s, Macro.anyNested (Unroll.stop signals) s = Bool.false →
      Unroll.stop signals s = Bool.false → pureStmt signals s = Bool.true → PureFx (stmtFx ctx s)) ∧
    (∀ ss, Macro.anyNestedList (Unroll.stop signals) ss = Bool.false →
      pureStmts signals ss = Bool.true → PureFx (stmtsFx ctx ss)) := by
  have h : ∀ n,
      (∀ s, sizeOf s ≤ n → Macro.anyNested (Unroll.stop signals) s = Bool.false →
        Unroll.stop signals s = Bool.false → pureStmt signals s = Bool.true → PureFx (stmtFx ctx s)) ∧
      (∀ ss, sizeOf ss ≤ n → Macro.anyNestedList (Unroll.stop signals) ss = Bool.false →
        pureStmts signals ss = Bool.true → PureFx (stmtsFx ctx ss)) := by
    intro n
    induction n using Nat.strong_induction_on with
    | _ n ih =>
    constructor
    · intro s hsz hnest hns hp
      have hsite : Scale.Cursor.site signals s = Bool.false := by
        cases hc : Scale.Cursor.site signals s
        · rfl
        · simp [Unroll.stop, hc] at hns
      rw [pureStmt.eq_def, hsite] at hp; simp only [Bool.false_eq_true, ↓reduceIte] at hp
      cases s with
      | assign dst v =>
        cases dst with
        | «variable» x => exact pureFx_assign hp halloc
        | _ => cases hp
      | branch c yes no =>
        simp only [Bool.and_eq_true] at hp
        simp only [Macro.anyNested, hns, Bool.false_or, Bool.or_eq_false_iff] at hnest
        simp only [stmtFx]
        refine pureFx_cond (fun f => (pureVal_eval hp.1.1 f f.memory).2)
          (fun f σ => (pureVal_eval hp.1.1 f σ).1) (fun v => ?_)
        cases v with
        | boolean b =>
          cases b
          · exact (ih (sizeOf no) (by simp only [Statement.branch.sizeOf_spec] at hsz; omega)).2
              no (Nat.le_refl _) hnest.2 hp.2
          · exact (ih (sizeOf yes) (by simp only [Statement.branch.sizeOf_spec] at hsz; omega)).2
              yes (Nat.le_refl _) hnest.1 hp.1.2
        | _ => exact pureFx_fail _
      | loop bs it args body =>
        simp only [Macro.anyNested, hns, Bool.false_or] at hnest
        simp only [stmtFx]
        cases hlf : (Statement.loop bs it args body).loopForm with
        | error _ => simp only [hlf] at hp; cases hp
        | ok l =>
          simp only [hlf, Bool.and_eq_true] at hp
          have hbody : PureFx (stmtsFx ctx body) :=
            (ih (sizeOf body) (by simp only [Statement.loop.sizeOf_spec] at hsz; omega)).2
              body (Nat.le_refl _) hnest hp.2
          have hpr : ∀ f, planReads f l = ∅ := fun f => planReads_empty_of_pure hp.1.1 hp.1.2 f
          refine pureFx_cond hpr (fun f σ => ?_) (fun plan => pureFx_iter (fun b => pureFx_scope b hbody) plan)
          have hag : DistState.AgreesOn (planReads f l) f.memory σ := by
            rw [hpr]; intro _ h'; cases h'
          exact (loopPlan_congr f σ l hag).2
      | _ => cases hp
    · intro ss hsz hnest hp
      cases ss with
      | nil => exact pureFx_ok
      | cons s rest =>
        simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hnest
        simp only [pureStmts, Bool.and_eq_true] at hp
        have hns : Unroll.stop signals s = Bool.false := by
          cases hs : Unroll.stop signals s
          · rfl
          · have : Macro.anyNested (Unroll.stop signals) s = Bool.true := by
              cases s <;> simp [Macro.anyNested, hs]
            rw [this] at hnest; exact absurd hnest.1 (by decide)
        exact pureFx_seq
          ((ih (sizeOf s) (by simp only [List.cons.sizeOf_spec] at hsz; omega)).1 s (Nat.le_refl _) hnest.1 hns hp.1)
          ((ih (sizeOf rest) (by simp only [List.cons.sizeOf_spec] at hsz; omega)).2 rest (Nat.le_refl _) hnest.2 hp.2)
  exact ⟨fun s => (h (sizeOf s)).1 s (Nat.le_refl _), fun ss => (h (sizeOf ss)).2 ss (Nat.le_refl _)⟩

private theorem pureWalk_walkL {ctx : Worker} {signals : List Name}
    {chk : List Statement → Expr.Frame → Except String Unit}
    (hchk : ∀ r f σ, chk r { f with memory := σ } = chk r f)
    (halloc : ctx.allocs = []) :
    ∀ l after K, pureStmts signals l = Bool.true → PureWalk K →
      PureWalk (Unroll.walkL ctx signals chk l after K) := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K hl hK
  cases l with
  | nil => exact hK
  | cons s ss =>
    simp only [pureStmts, Bool.and_eq_true] at hl
    have hK' : PureWalk (Unroll.walkL ctx signals chk ss after K) :=
      ih (sizeOf ss) (by rw [← hn]; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K hl.2 hK
    dsimp only [Unroll.walkL]
    have hplain : ∀ (s0 : Statement),
        (∀ c y n, s0 ≠ .branch c y n) → (∀ bs it args b, s0 ≠ .loop bs it args b) →
        pureStmt signals s0 = Bool.true →
        PureWalk (Unroll.plain ctx signals chk s0 (ss ++ after) (Unroll.walkL ctx signals chk ss after K)
          (Ops.libraryAt ctx.mode ctx.support ctx.rounding) (.fail Nested.loopRefusal)) := by
      intro s0 hnb hnl hp0
      simp only [Unroll.plain]
      by_cases hst : Unroll.stop signals s0 = Bool.true
      · rw [if_pos hst]; exact pureWalk_leaf (hchk _)
      · rw [if_neg hst]
        cases hdyn : Unroll.dynamicCells? (Unroll.threadScalarCells ctx.allocs) signals s0 with
        | some x =>
          rcases x with ⟨lf, bi, B⟩
          obtain ⟨bs', it', args', hEq, _⟩ := Unroll.dynamicCells_shape hdyn
          exact absurd hEq (hnl bs' it' args' B)
        | none =>
          by_cases hne : Macro.anyNested (Unroll.stop signals) s0 = Bool.true
          · rw [if_pos hne]; exact pureWalk_fail _
          · rw [if_neg hne]
            exact pureWalk_seq ((pureFx_stmt_and_stmts halloc).1 _ (Bool.eq_false_iff.mpr hne)
              (Bool.eq_false_iff.mpr hst) hp0) hK'
    cases s with
    | branch c yes no =>
      rw [Unroll.walkS.eq_def]; dsimp only
      by_cases hst : Unroll.stop signals (.branch c yes no) = Bool.true
      · rw [if_pos hst]; exact pureWalk_leaf (hchk _)
      · rw [if_neg hst]
        have hsite : Scale.Cursor.site signals (.branch c yes no) = Bool.false := by
          cases hc : Scale.Cursor.site signals (.branch c yes no)
          · rfl
          · exact absurd (by simp [Unroll.stop, hc]) hst
        have hp := hl.1
        rw [pureStmt.eq_def, hsite] at hp; simp only [Bool.false_eq_true, ↓reduceIte, Bool.and_eq_true] at hp
        by_cases hne : (Macro.anyNestedList (Unroll.stop signals) yes ||
            Macro.anyNestedList (Unroll.stop signals) no) = Bool.true
        · rw [if_pos hne]
          refine pureWalk_cond (fun f => (pureVal_eval hp.1.1 f f.memory).2)
            (fun f σ => (pureVal_eval hp.1.1 f σ).1) (fun v => ?_)
          cases v with
          | boolean b =>
            cases b
            · exact ih (sizeOf no) (by rw [← hn]; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                no rfl (ss ++ after) _ hp.2 hK'
            · exact ih (sizeOf yes) (by rw [← hn]; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                yes rfl (ss ++ after) _ hp.1.2 hK'
          | _ => exact pureWalk_fail _
        · rw [if_neg hne]
          have hnest : Macro.anyNested (Unroll.stop signals) (.branch c yes no) = Bool.false := by
            simp only [Macro.anyNested, Bool.eq_false_iff.mpr hst, Bool.false_or]
            exact Bool.eq_false_iff.mpr hne
          exact pureWalk_seq ((pureFx_stmt_and_stmts halloc).1 _ hnest (Bool.eq_false_iff.mpr hst) hl.1) hK'
    | loop bs it args body =>
      rw [Unroll.walkS.eq_def]; dsimp only
      simp only [Unroll.plain]
      by_cases hst : Unroll.stop signals (.loop bs it args body) = Bool.true
      · rw [if_pos hst]; exact pureWalk_leaf (hchk _)
      · rw [if_neg hst]
        have hsite : Scale.Cursor.site signals (.loop bs it args body) = Bool.false := by
          cases hc : Scale.Cursor.site signals (.loop bs it args body)
          · rfl
          · exact absurd (by simp [Unroll.stop, hc]) hst
        have hp := hl.1
        rw [pureStmt.eq_def, hsite] at hp; simp only [Bool.false_eq_true, ↓reduceIte] at hp
        cases hdyn : Unroll.dynamicCells? (Unroll.threadScalarCells ctx.allocs) signals
            (.loop bs it args body) with
        | some x =>
          rcases x with ⟨lf, bi, B⟩
          obtain ⟨bs', it', args', hEq, hlf⟩ := Unroll.dynamicCells_shape hdyn
          injection hEq with hbs' hit' hargs' hB; subst hbs'; subst hit'; subst hargs'; subst hB
          rw [hlf] at hp
          simp only [Bool.and_eq_true] at hp
          have hWb : PureWalk (Unroll.walkL ctx signals chk body [] (.leaf (chk []) [])) :=
            ih (sizeOf body) (by rw [← hn]; simp only [List.cons.sizeOf_spec, Statement.loop.sizeOf_spec]; omega)
              body rfl [] _ hp.2 (pureWalk_leaf (hchk _))
          have hpr : ∀ f, planReads f lf = ∅ := fun f => planReads_empty_of_pure hp.1.1 hp.1.2 f
          refine pureWalk_cond hpr (fun f σ => ?_) (fun vs => pureWalk_dynK hchk hK' hWb vs)
          have hag : DistState.AgreesOn (planReads f lf) f.memory σ := by
            rw [hpr]; intro _ h'; cases h'
          exact (Unroll.dynPlan_congr lf bi f σ hag).2
        | none =>
          by_cases hne : Macro.anyNested (Unroll.stop signals) (.loop bs it args body) = Bool.true
          · rw [if_pos hne]; exact pureWalk_fail _
          · rw [if_neg hne]
            exact pureWalk_seq ((pureFx_stmt_and_stmts halloc).1 _ (Bool.eq_false_iff.mpr hne)
              (Bool.eq_false_iff.mpr hst) hl.1) hK'
    | _ =>
      rw [Unroll.walkS.eq_def]; dsimp only
      exact hplain _ (fun _ _ _ h => by cases h) (fun _ _ _ _ h => by cases h) hl.1

private theorem pure_walk_step {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Scale.Cursor} {g₀ : Expr.Frame} {r₀ : List Statement}
    {nx : Next (Except String Scale.Cursor)}
    (halloc : ctx.allocs = [])
    (hpending : p.pending = none)
    (hpure : pureStmts p.signals p.todo = Bool.true)
    (hnest : Macro.anyNestedList (Scale.Cursor.site p.signals) p.code = Bool.true)
    (hrun0 : (Unroll.walkWithPutBlock ctx layout p).run (p.frame (.single default)) = .ok (g₀, r₀))
    (hcut0 : Unroll.cutInWithPutBlock ctx layout (Nested.resume p r₀) g₀ = .ok nx) :
    ∀ σ : DistState,
      ((Unroll.programWithPutBlock ctx layout).segment (.ok p)).run σ = some σ ∧
      ((Unroll.programWithPutBlock ctx layout).segment (.ok p)).reads σ = ∅ ∧
      ((Unroll.programWithPutBlock ctx layout).segment (.ok p)).writes σ = ∅ ∧
      (Unroll.programWithPutBlock ctx layout).next (.ok p) σ = nx := by
  have hpw : PureWalk (Unroll.walkWithPutBlock ctx layout p) := by
    unfold Unroll.walkWithPutBlock Unroll.walkWith
    rw [if_pos hnest, hpending]
    refine pureWalk_seq pureFx_ok (pureWalk_walkL (fun r f σ => ?_) halloc p.todo [] _ hpure
      (pureWalk_leaf (fun f σ => ?_)))
    · unfold Unroll.checkWith; rw [Unroll.cutInWith_memory]
    · unfold Unroll.checkWith; rw [Unroll.cutInWith_memory]
  intro σ
  obtain ⟨hrd, hwr, hrun⟩ := hpw (p.frame (.single default)) σ
  obtain ⟨hmem0, hrunσ⟩ := hrun g₀ r₀ hrun0
  have hframe : { p.frame (.single default) with memory := σ } = p.frame σ := rfl
  rw [hframe] at hrunσ
  have hcutσ : Unroll.cutInWithPutBlock ctx layout (Nested.resume p r₀) { g₀ with memory := σ } = .ok nx := by
    unfold Unroll.cutInWithPutBlock
    rw [Unroll.cutInWith_memory]
    exact hcut0
  refine ⟨?_, ?_, ?_, ?_⟩
  · show (Prod.fst <$> (Unroll.walkWithPutBlock ctx layout p).run (p.frame σ)).toOption.map (·.memory) = some σ
    rw [hrunσ]; rfl
  · exact (hpw (p.frame σ) σ).1
  · exact (hpw (p.frame σ) σ).2.1
  · show ((Unroll.walkWithPutBlock ctx layout p).run (p.frame σ) >>= fun fr =>
        Unroll.cutInWithPutBlock ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish = nx
    rw [hrunσ]
    show (Unroll.cutInWithPutBlock ctx layout (Nested.resume p r₀) { g₀ with memory := σ }).toOption.getD .finish = nx
    rw [hcutσ]; rfl

private theorem empty_todo_finish {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Scale.Cursor} (htodo : p.todo = []) (hpending : p.pending = none) (hterm : p.terminal = none) :
    ∀ σ : DistState,
      ((Unroll.programWithPutBlock ctx layout).segment (.ok p)).run σ = some σ ∧
      ((Unroll.programWithPutBlock ctx layout).segment (.ok p)).reads σ = ∅ ∧
      ((Unroll.programWithPutBlock ctx layout).segment (.ok p)).writes σ = ∅ ∧
      (Unroll.programWithPutBlock ctx layout).next (.ok p) σ = .finish := by
  intro σ
  have hcode : p.code = [] := by simp [Scale.Cursor.code, htodo]
  have hrest : p.rest = [] := by simp [Scale.Cursor.rest, htodo]
  have hnest : Macro.anyNestedList (Scale.Cursor.site p.signals) p.code = Bool.false := by
    rw [hcode]; rfl
  have hwalk : ∀ τ,
      (Unroll.walkWithPutBlock ctx layout p).run (p.frame τ) = .ok (p.frame τ, []) ∧
      (Unroll.walkWithPutBlock ctx layout p).reads (p.frame τ) = ∅ ∧
      (Unroll.walkWithPutBlock ctx layout p).writes (p.frame τ) = ∅ := by
    intro τ
    unfold Unroll.walkWithPutBlock Unroll.walkWith
    rw [if_neg (by rw [hnest]; decide)]
    simp only [Nested.flatWith, Scale.Cursor.checkedEffectWith, Scale.Cursor.effect,
      Scale.Cursor.localPrefix, hcode, Macro.anyNestedList, Bool.false_eq_true, ↓reduceIte,
      hpending, LocalWord.writeback, stmtsFx, Fx.seq, Fx.ok, Fx.cond, Scale.Cursor.cutAfterWith,
      hterm, hrest, Bind.bind, Except.bind, Functor.map, Except.map, Set.empty_union]
    exact ⟨trivial, trivial, trivial⟩
  obtain ⟨hrun, hrd, hwr⟩ := hwalk σ
  refine ⟨?_, hrd, hwr, ?_⟩
  · show (Prod.fst <$> (Unroll.walkWithPutBlock ctx layout p).run (p.frame σ)).toOption.map (·.memory) = some σ
    rw [hrun]; rfl
  · show ((Unroll.walkWithPutBlock ctx layout p).run (p.frame σ) >>= fun fr =>
        Unroll.cutInWithPutBlock ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish = .finish
    rw [hrun]
    simp only [Nested.resume, Unroll.cutInWithPutBlock, Unroll.cutInWith, hterm,
      Scale.Cursor.cutAfterWith, Scale.Cursor.rest, List.dropWhile, Bind.bind, Except.bind]
    rfl

/-! ### Parameterized K6 AST & Modular `Follows` Lemmas -/

def k6SyncStmt : Statement := .invoke `T.sync_threads []

def k6DispPut1Stmt : Statement :=
  .invoke `T.put_block
    [.pos (.call `T.address_of [.pos (.index `send_tensor
        [.atIndex (.binary .add (.ident `m_st) (.ident `row)), .atIndex (.integer 0)])]),
     .pos (.call `T.address_of [.pos (.index `data_src
        [.atIndex (.binary .add (.ident `m_st) (.ident `row)), .atIndex (.integer 0)])]),
     .pos (.integer 8),
     .keyword `dst_pe (.neg (.integer 1))]

def k6DispDstRowAssign : Statement :=
  .assign (.variable `dst_row_base)
    (.binary .add
      (.binary .mul (.integer 0) (.binary .mul (.integer 2) (.integer 2)))
      (.binary .mul (.ident `rank) (.integer 2)))

def k6DispPut2Stmt : Statement :=
  .invoke `T.put_block
    [.pos (.call `T.address_of [.pos (.index `data_src
        [.atIndex (.binary .add (.ident `m_st) (.ident `row)), .atIndex (.integer 0)])]),
     .pos (.call `T.address_of [.pos (.index `data_dst
        [.atIndex (.binary .add (.ident `dst_row_base) (.ident `row)), .atIndex (.integer 0)])]),
     .pos (.integer 8),
     .keyword `dst_pe (.ident `pid)]

def k6DispPutSplitsStmt : Statement :=
  .invoke `T.put_block
    [.pos (.call `T.address_of [.pos (.index `splits_src [.atIndex (.ident `split_src_base)])]),
     .pos (.call `T.address_of [.pos (.index `splits_dst [.atIndex (.ident `split_dst_base)])]),
     .pos (.binary .add (.binary .floorDiv (.integer 6) (.integer 2)) (.integer 1)),
     .keyword `dst_pe (.ident `pid)]

def k6CombPut1Stmt : Statement :=
  .invoke `T.put_block
    [.pos (.call `T.address_of [.pos (.index `send_tensor
        [.atIndex (.binary .add (.ident `m_st) (.ident `row)), .atIndex (.integer 0)])]),
     .pos (.call `T.address_of [.pos (.index `data_src
        [.atIndex (.binary .add (.ident `src_row_base) (.ident `row)), .atIndex (.integer 0)])]),
     .pos (.integer 8),
     .keyword `dst_pe (.neg (.integer 1))]

def k6CombPut2Stmt : Statement :=
  .invoke `T.put_block
    [.pos (.call `T.address_of [.pos (.index `data_src
        [.atIndex (.binary .add (.ident `src_row_base) (.ident `row)), .atIndex (.integer 0)])]),
     .pos (.call `T.address_of [.pos (.index `data_dst
        [.atIndex (.binary .add (.ident `dst_row_base) (.ident `row)), .atIndex (.integer 0)])]),
     .pos (.integer 8),
     .keyword `dst_pe (.ident `pid)]

def k6DynLoop (bodyStmt : Statement) : Statement :=
  .loop [`row] `T.serial [.pos (.ident `num_rows_cur_block)] [bodyStmt]

def k6StStmt (sScope : String) : Statement :=
  .invoke `T.st
    [.pos (.index `signal [.atIndex (.binary .add (.binary .mul (.integer 0) (.integer 2)) (.ident `rank))]),
     .pos (.integer 2),
     .keyword `scope (.string sScope),
     .keyword `sem (.string "release"),
     .keyword `dst_pe (.ident `pid)]

def k6WaitStmt (wScope wSem : String) : Statement :=
  .invoke `T.wait_eq
    [.pos (.index `signal [.atIndex (.binary .add (.binary .mul (.integer 0) (.integer 2)) (.ident `pid))]),
     .pos (.integer 2),
     .keyword `scope (.string wScope),
     .keyword `semantics (.string wSem)]

def k6ExitStmts (sScope wScope wSem : String) : List Statement :=
  [k6SyncStmt,
   .branch (.binary .eq (.ident `tx) (.integer 0)) [k6StStmt sScope, k6WaitStmt wScope wSem] [],
   k6SyncStmt]

def k6DispSplitsLoop : Statement :=
  .loop [`e] `T.serial
    [.pos (.ident `tx), .pos (.binary .floorDiv (.integer 6) (.integer 2)), .pos (.integer 1)]
    [.assign (.index `splits_src [.atIndex (.binary .add (.ident `split_src_base) (.ident `e))])
      (.binary .sub
        (.index `send_splits_cumsum [.atIndex (.binary .add (.binary .add (.ident `exp_st) (.ident `e)) (.integer 1))])
        (.index `send_splits_cumsum [.atIndex (.binary .add (.ident `exp_st) (.ident `e))]))]

def k6DispSplitsLast : Statement :=
  .branch (.binary .eq (.ident `tx) (.integer 0))
    [.assign (.index `splits_src [.atIndex (.binary .add (.ident `split_src_base) (.binary .floorDiv (.integer 6) (.integer 2)))])
      (.ident `m_st)]
    []

def k6DispBranchBody : List Statement :=
  [.assign (.variable `split_src_base) (.binary .add (.ident `exp_st) (.ident `pid)),
   .assign (.variable `split_dst_base)
     (.binary .add
       (.binary .mul (.integer 0) (.binary .add (.integer 6) (.integer 2)))
       (.binary .mul (.ident `rank) (.binary .add (.binary .floorDiv (.integer 6) (.integer 2)) (.integer 1)))),
   k6DispSplitsLoop,
   k6DispSplitsLast,
   k6DynLoop k6DispPut1Stmt,
   k6SyncStmt,
   k6DispDstRowAssign,
   k6DynLoop k6DispPut2Stmt,
   k6DispPutSplitsStmt]

def k6CombBranchBody : List Statement :=
  [.assign (.variable `src_row_base)
     (.binary .add
       (.binary .mul (.integer 0) (.binary .mul (.integer 2) (.integer 2)))
       (.binary .mul (.ident `pid) (.integer 2))),
   .assign (.variable `dst_row_base) (.index `recv_offset [.atIndex (.ident `pid)]),
   k6DynLoop k6CombPut1Stmt,
   k6SyncStmt,
   k6DynLoop k6CombPut2Stmt]

def k6ParamBody (mode : Nat) (sScope wScope wSem : String) : List Statement :=
  [MemCut.declareRanks 2,
   SyncCut.declareThreads 1,
   .assign (.variable `rank) (.call `T.get_rank []),
   .assign (.variable `tx) (.call `T.get_thread_binding [.pos (.integer 0)]),
   .assign (.variable `exp_st) (.binary .mul (.ident `pid) (.binary .floorDiv (.integer 6) (.integer 2))),
   .assign (.variable `exp_ed) (.binary .add (.ident `exp_st) (.binary .floorDiv (.integer 6) (.integer 2))),
   .assign (.variable `m_st) (.index `send_splits_cumsum [.atIndex (.ident `exp_st)]),
   .assign (.variable `m_ed) (.index `send_splits_cumsum [.atIndex (.ident `exp_ed)]),
   .assign (.variable `num_rows_cur_block) (.binary .sub (.ident `m_ed) (.ident `m_st)),
   .branch (.binary .eq (.integer mode) (.integer 0)) k6DispBranchBody k6CombBranchBody] ++
  k6ExitStmts sScope wScope wSem

set_option maxHeartbeats 1200000 in
private theorem k6Body_eq_disp : k6BodyOf k6DispatchSpec = k6ParamBody 0 "sys" "sys" "acquire" := rfl
set_option maxHeartbeats 1200000 in
private theorem k6Body_eq_comb : k6BodyOf k6CombineSpec = k6ParamBody 1 "sys" "sys" "acquire" := rfl
set_option maxHeartbeats 1200000 in
private theorem k6Body_eq_gpu : k6BodyOf k6DispatchSpecGpu = k6ParamBody 0 "gpu" "gpu" "acquire" := rfl
set_option maxHeartbeats 1200000 in
private theorem k6Body_eq_vol : k6BodyOf k6DispatchSpecVolatile = k6ParamBody 0 "sys" "sys" "volatile" := rfl

/-- Generic lexical-name invariant carried across all post-Segment-1 K6 cursors:
tracks barrier phase `ph`, `#block_threads = 1`, `#num_ranks = 2`, no stray `put_warp` lowering
bindings, and non-region lowering bindings (so `Unroll.exitAt` succeeds). -/
private structure K6BaseNames (r pid ph : Nat) (names : List (Name × Expr.Scalar)) : Prop where
  phase : SyncCut.phaseOf names = .ok ph
  threads : SyncCut.threadsOf names = .ok 1
  ranks : names.lookup MemCut.ranksName = some (.integer 2)
  clean : PutCut.clear names = names
  nonreg : (Unroll.loweringNames names).all (fun p => Unroll.isNonRegion p.2) = Bool.true
  rankVal : names.lookup `rank = some (.integer r)
  pidVal : names.lookup `pid = some (.integer pid)
  txVal : names.lookup `tx = some (.integer 0)
  sigVal : names.lookup `signal = some (.region ⟨⟨.global r, bufReg `signal, 0⟩, Expr.denseAxes [4], .int, Bool.false⟩)
  noDeepEP : names.lookup MemCut.deepEPName = none

private theorem k6BaseNames_stepPhase {r pid ph : Nat} {names : List (Name × Expr.Scalar)}
    (hb : K6BaseNames r pid ph names) :
    K6BaseNames r pid (ph + 1) ((SyncCut.phaseName, .integer (ph + 1)) :: names) where
  phase := Scale.Cursor.phaseOf_cons names ph
  threads := by
    have hne : SyncCut.threadsName ≠ SyncCut.phaseName := by decide
    simpa [SyncCut.threadsOf, lookup_cons_ne hne] using hb.threads
  ranks := by
    have hne : MemCut.ranksName ≠ SyncCut.phaseName := by decide
    rw [lookup_cons_ne hne]; exact hb.ranks
  clean := by
    have hres : PutCut.reserved SyncCut.phaseName = Bool.false := by decide
    simp only [PutCut.clear, List.filter_cons, hres, Bool.not_false, ↓reduceIte]
    exact congrArg _ hb.clean
  nonreg := by
    have hl : isLoweringName SyncCut.phaseName = Bool.true := by decide
    simp only [Unroll.loweringNames, List.filter_cons, hl, ↓reduceIte, List.all_cons,
      Unroll.isNonRegion, Bool.true_and]
    exact hb.nonreg
  rankVal := by rw [lookup_cons_ne (by decide)]; exact hb.rankVal
  pidVal := by rw [lookup_cons_ne (by decide)]; exact hb.pidVal
  txVal := by rw [lookup_cons_ne (by decide)]; exact hb.txVal
  sigVal := by rw [lookup_cons_ne (by decide)]; exact hb.sigVal
  noDeepEP := by rw [lookup_cons_ne (by decide)]; exact hb.noDeepEP

private theorem k6BaseNames_consUser {r pid ph : Nat} {names : List (Name × Expr.Scalar)}
    {x : Name} {v : Expr.Scalar}
    (hb : K6BaseNames r pid ph names)
    (hx1 : x ≠ SyncCut.phaseName) (hx2 : x ≠ SyncCut.threadsName) (hx3 : x ≠ MemCut.ranksName)
    (hx4 : PutCut.reserved x = Bool.false) (hx5 : isLoweringName x = Bool.false)
    (hx6 : x ≠ `rank) (hx7 : x ≠ `pid) (hx8 : x ≠ `tx) (hx9 : x ≠ `signal)
    (hx10 : x ≠ MemCut.deepEPName) :
    K6BaseNames r pid ph ((x, v) :: names) where
  phase := by rw [phaseOf_cons_ne hx1]; exact hb.phase
  threads := by simpa [SyncCut.threadsOf, lookup_cons_ne hx2.symm] using hb.threads
  ranks := by rw [lookup_cons_ne hx3.symm]; exact hb.ranks
  clean := by
    simp only [PutCut.clear, List.filter_cons, hx4, Bool.not_false, ↓reduceIte]
    exact congrArg _ hb.clean
  nonreg := by
    simp only [Unroll.loweringNames, List.filter_cons, hx5, Bool.false_eq_true, ↓reduceIte]
    exact hb.nonreg
  rankVal := by rw [lookup_cons_ne hx6.symm]; exact hb.rankVal
  pidVal := by rw [lookup_cons_ne hx7.symm]; exact hb.pidVal
  txVal := by rw [lookup_cons_ne hx8.symm]; exact hb.txVal
  sigVal := by rw [lookup_cons_ne hx9.symm]; exact hb.sigVal
  noDeepEP := by rw [lookup_cons_ne hx10.symm]; exact hb.noDeepEP

private theorem lookup_user_append {k : Name} (h : isLoweringName k = Bool.false) :
    ∀ (a b : List (Name × Expr.Scalar)),
      (Unroll.loweringNames a ++ Unroll.userNames b).lookup k = b.lookup k := by
  intro a b
  have ha : (Unroll.loweringNames a).lookup k = none := by
    induction a with
    | nil => rfl
    | cons kv tl ih =>
      rcases kv with ⟨n, v⟩
      unfold Unroll.loweringNames
      by_cases hn : isLoweringName n = Bool.true
      · have hne : k ≠ n := fun heq => by subst heq; rw [hn] at h; cases h
        simp only [List.filter_cons, hn, ↓reduceIte, List.lookup, beq_false_of_ne hne]
        exact ih
      · have hnf : isLoweringName n = Bool.false := by cases h' : isLoweringName n <;> simp_all
        simp only [List.filter_cons, hnf, Bool.false_eq_true, ↓reduceIte]
        exact ih
  have hb : (Unroll.userNames b).lookup k = b.lookup k := by
    induction b with
    | nil => rfl
    | cons kv tl ih =>
      rcases kv with ⟨n, v⟩
      unfold Unroll.userNames
      by_cases hn : isLoweringName n = Bool.true
      · have hne : k ≠ n := fun heq => by subst heq; rw [hn] at h; cases h
        simp only [List.filter_cons, hn, Bool.not_true, Bool.false_eq_true, ↓reduceIte,
          List.lookup, beq_false_of_ne hne]
        exact ih
      · have hnf : isLoweringName n = Bool.false := by cases h' : isLoweringName n <;> simp_all
        simp only [List.filter_cons, hnf, Bool.not_false, ↓reduceIte, List.lookup]
        cases (k == n)
        · exact ih
        · rfl
  have happ : ∀ (l1 l2 : List (Name × Expr.Scalar)), l1.lookup k = none → (l1 ++ l2).lookup k = l2.lookup k := by
    intro l1 l2 h1
    induction l1 with
    | nil => rfl
    | cons kv tl ih =>
      rcases kv with ⟨n, v⟩
      simp only [List.cons_append, List.lookup] at h1 ⊢
      cases hc : (k == n)
      · rw [hc] at h1; exact ih h1
      · rw [hc] at h1; cases h1
  rw [happ _ _ ha, hb]

private theorem loweringNames_cons_user {x : Name} {v : Expr.Scalar}
    (hx : isLoweringName x = Bool.false) (ns : List (Name × Expr.Scalar)) :
    Unroll.loweringNames ((x, v) :: ns) = Unroll.loweringNames ns := by
  simp [Unroll.loweringNames, hx]

private theorem userNames_cons_lowering {x : Name} {v : Expr.Scalar}
    (hx : isLoweringName x = Bool.true) (ns : List (Name × Expr.Scalar)) :
    Unroll.userNames ((x, v) :: ns) = Unroll.userNames ns := by
  simp [Unroll.userNames, hx]

private theorem userNames_clear (ns : List (Name × Expr.Scalar)) :
    Unroll.userNames (PutCut.clear ns) = Unroll.userNames ns := by
  induction ns with
  | nil => rfl
  | cons kv tl ih =>
    rcases kv with ⟨n, v⟩
    by_cases hr : PutCut.reserved n = Bool.true
    · have hl : isLoweringName n = Bool.true := by
        unfold PutCut.reserved at hr
        simp only [Bool.or_eq_true, beq_iff_eq] at hr
        rcases hr with rfl | rfl <;> decide
      simp only [PutCut.clear, List.filter_cons, hr, Bool.not_true, Bool.false_eq_true, ↓reduceIte,
        userNames_cons_lowering hl]
      exact ih
    · have hrf : PutCut.reserved n = Bool.false := by cases h' : PutCut.reserved n <;> simp_all
      simp only [PutCut.clear, List.filter_cons, hrf, Bool.not_false, ↓reduceIte]
      unfold Unroll.userNames
      simp only [List.filter_cons]
      split
      · exact congrArg _ ih
      · exact ih

private theorem k6BaseNames_afterPutDone {r pid ph : Nat} {names : List (Name × Expr.Scalar)}
    (hb : K6BaseNames r pid ph names) :
    K6BaseNames r pid ph (Unroll.loweringNames names ++ Unroll.userNames names) where
  phase := by
    unfold SyncCut.phaseOf
    rw [lookup_lowering_append (by decide)]; exact hb.phase
  threads := by
    unfold SyncCut.threadsOf
    rw [lookup_lowering_append (by decide)]; exact hb.threads
  ranks := by
    rw [lookup_lowering_append (by decide)]; exact hb.ranks
  clean := by
    have hclear_app : ∀ l1 l2, PutCut.clear (l1 ++ l2) = PutCut.clear l1 ++ PutCut.clear l2 :=
      fun l1 l2 => List.filter_append ..
    have h1 : PutCut.clear (Unroll.loweringNames names) = Unroll.loweringNames names := by
      have h : ∀ l, PutCut.clear l = l → PutCut.clear (Unroll.loweringNames l) = Unroll.loweringNames l := by
        intro l hl
        induction l with
        | nil => rfl
        | cons kv tl ih =>
          rcases kv with ⟨n, v⟩
          by_cases hr : PutCut.reserved n = Bool.true
          · simp only [PutCut.clear, List.filter_cons, hr, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hl
            have hlen := congrArg List.length hl
            have hle : (List.filter (fun p => !PutCut.reserved p.1) tl).length ≤ tl.length := List.length_filter_le ..
            simp at hlen; omega
          · have hrf : PutCut.reserved n = Bool.false := by cases h' : PutCut.reserved n <;> simp_all
            simp only [PutCut.clear, List.filter_cons, hrf, Bool.not_false, ↓reduceIte, List.cons.injEq] at hl
            unfold Unroll.loweringNames
            simp only [List.filter_cons]
            split
            · simp only [PutCut.clear, List.filter_cons, hrf, Bool.not_false, ↓reduceIte, List.cons.injEq, true_and]
              exact ih hl.2
            · exact ih hl.2
      exact h names hb.clean
    have h2 : PutCut.clear (Unroll.userNames names) = Unroll.userNames names := by
      have h : ∀ l, PutCut.clear l = l → PutCut.clear (Unroll.userNames l) = Unroll.userNames l := by
        intro l hl
        induction l with
        | nil => rfl
        | cons kv tl ih =>
          rcases kv with ⟨n, v⟩
          by_cases hr : PutCut.reserved n = Bool.true
          · simp only [PutCut.clear, List.filter_cons, hr, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hl
            have hlen := congrArg List.length hl
            have hle : (List.filter (fun p => !PutCut.reserved p.1) tl).length ≤ tl.length := List.length_filter_le ..
            simp at hlen; omega
          · have hrf : PutCut.reserved n = Bool.false := by cases h' : PutCut.reserved n <;> simp_all
            simp only [PutCut.clear, List.filter_cons, hrf, Bool.not_false, ↓reduceIte, List.cons.injEq] at hl
            unfold Unroll.userNames
            simp only [List.filter_cons]
            split
            · simp only [PutCut.clear, List.filter_cons, hrf, Bool.not_false, ↓reduceIte, List.cons.injEq, true_and]
              exact ih hl.2
            · exact ih hl.2
      exact h names hb.clean
    rw [hclear_app, h1, h2]
  nonreg := by
    have hlo : Unroll.loweringNames (Unroll.loweringNames names ++ Unroll.userNames names) =
        Unroll.loweringNames names := by
      have h1 : ∀ l, Unroll.loweringNames (Unroll.loweringNames l) = Unroll.loweringNames l := by
        intro l; unfold Unroll.loweringNames; induction l with
        | nil => rfl
        | cons kv tl ih =>
          simp only [List.filter_cons]
          cases h' : isLoweringName kv.1 <;> simp [h', ih]
      have h2 : ∀ l, Unroll.loweringNames (Unroll.userNames l) = [] := by
        intro l; unfold Unroll.loweringNames Unroll.userNames; induction l with
        | nil => rfl
        | cons kv tl ih =>
          simp only [List.filter_cons]
          cases h' : isLoweringName kv.1 <;> simp [h', ih]
      rw [show Unroll.loweringNames (Unroll.loweringNames names ++ Unroll.userNames names) =
          Unroll.loweringNames (Unroll.loweringNames names) ++ Unroll.loweringNames (Unroll.userNames names) from
        List.filter_append .., h1, h2, List.append_nil]
    rw [hlo]; exact hb.nonreg
  rankVal := by rw [lookup_user_append (by decide)]; exact hb.rankVal
  pidVal := by rw [lookup_user_append (by decide)]; exact hb.pidVal
  txVal := by rw [lookup_user_append (by decide)]; exact hb.txVal
  sigVal := by rw [lookup_user_append (by decide)]; exact hb.sigVal
  noDeepEP := by rw [lookup_lowering_append (by decide)]; exact hb.noDeepEP

/-- Step 1 of the modular K6 script: `T.sync_threads()` emits `syncBump ph`, `syncWait (ph + 1)`,
advancing `phaseOf` from even `ph` to `ph + 2`. -/
private theorem k6_sync_follows {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {r pid ph : Nat} {c : Scale.Cursor} {rest : List Statement} {acts : List K6Act}
    (hag : ctx.agent = k6Thread r pid)
    (heven : ph % 2 = 0)
    (htodo : c.todo = k6SyncStmt :: rest)
    (hpend : c.pending = none) (hterm : c.terminal = none) (hsig : c.signals = [`signal])
    (hb : K6BaseNames r pid ph c.names)
    (hnext : Follows (Unroll.programWithPutBlock ctx layout) (k6Thread r pid)
      (.ok { c with
        names := (SyncCut.phaseName, .integer (ph + 2)) ::
          (SyncCut.phaseName, .integer (ph + 1)) :: c.names,
        todo := rest }) acts none) :
    Follows (Unroll.programWithPutBlock ctx layout) (k6Thread r pid)
      (.ok c) (k6SyncActs (k6Cta r pid) ph ++ acts) none := by
  have hcut1 : (Scale.Cursor.start (c.frame (.single default)) rest c.signals).resolveCutWithPutBlock
      k6SyncStmt ctx.agent layout =
      .ok (.emitGroup ⟨k6Thread r pid, SyncCut.half (k6Cta r pid) 1 ph, .noValue⟩ [] fun _ =>
        .ok ((Scale.Cursor.start (c.frame (.single default)) rest c.signals).barrierNext k6SyncStmt ph)) := by
    change (Scale.Cursor.start (c.frame (.single default)) rest c.signals).resolveCutWithPutBlock
      Scale.Cursor.syncThreads ctx.agent layout = _
    rw [Scale.Cursor.resolveCutWithPutBlock_other _ _ _ _ (fun _ h => by injection h with hn; exact absurd hn (by decide))]
    rw [Scale.Cursor.resolveCut_syncThreads, hag]
    exact Scale.Cursor.resolveBlockBarrier_thread hb.threads hb.phase
  have hstep1 := flat_site_step htodo hpend hterm (by simp [k6SyncStmt, Scale.Cursor.site, Elab.isSyncCall, syncSignature?]) hcut1
  refine .stepNonLoad (e := SyncCut.half (k6Cta r pid) 1 ph) (d := .noValue) ⟨rfl, rfl⟩
    (fun _ h => by cases h) hstep1 fun _ => ?_
  let c1 : Scale.Cursor := (Scale.Cursor.start (c.frame (.single default)) rest c.signals).barrierNext k6SyncStmt ph
  have hc1_todo : c1.todo = k6SyncStmt :: rest := by simp [c1, Scale.Cursor.barrierNext, Scale.Cursor.start, heven]
  have hc1_names : c1.names = (SyncCut.phaseName, .integer (ph + 1)) :: c.names := rfl
  have hb1 : K6BaseNames r pid (ph + 1) c1.names := k6BaseNames_stepPhase hb
  have hodd : ¬ ((ph + 1) % 2 = 0) := by omega
  have hcut2 : (Scale.Cursor.start (c1.frame (.single default)) rest c1.signals).resolveCutWithPutBlock
      k6SyncStmt ctx.agent layout =
      .ok (.emitGroup ⟨k6Thread r pid, SyncCut.half (k6Cta r pid) 1 (ph + 1), .noValue⟩ [] fun _ =>
        .ok ((Scale.Cursor.start (c1.frame (.single default)) rest c1.signals).barrierNext k6SyncStmt (ph + 1))) := by
    change (Scale.Cursor.start (c1.frame (.single default)) rest c1.signals).resolveCutWithPutBlock
      Scale.Cursor.syncThreads ctx.agent layout = _
    rw [Scale.Cursor.resolveCutWithPutBlock_other _ _ _ _ (fun _ h => by injection h with hn; exact absurd hn (by decide))]
    rw [Scale.Cursor.resolveCut_syncThreads, hag]
    exact Scale.Cursor.resolveBlockBarrier_thread hb1.threads hb1.phase
  have hstep2 := flat_site_step hc1_todo rfl rfl (by simp [k6SyncStmt, Scale.Cursor.site, Elab.isSyncCall, syncSignature?]) hcut2
  refine .stepNonLoad (e := SyncCut.half (k6Cta r pid) 1 (ph + 1)) (d := .noValue) ⟨rfl, rfl⟩
    (fun _ h => by cases h) hstep2 fun _ => ?_
  have hc2 : (Scale.Cursor.start (c1.frame (.single default)) rest c1.signals).barrierNext k6SyncStmt (ph + 1) =
      { c with names := (SyncCut.phaseName, .integer (ph + 2)) ::
          (SyncCut.phaseName, .integer (ph + 1)) :: c.names, todo := rest } := by
    cases c; simp only [c1, Scale.Cursor.barrierNext, Scale.Cursor.start, Scale.Cursor.frame,
      hodd, ↓reduceIte] at hpend hterm ⊢
    subst hpend; subst hterm; rfl
  rw [hc2]; exact hnext

private theorem eval_ident (f : Expr.Frame) (x : Name) (v : Expr.Scalar)
    (hx : f.names.lookup x = some v) : Expr.eval f (.ident x) = .ok v := by
  rw [Expr.eval]; simp [hx, Pure.pure, Except.pure]

private theorem eval_bin_add_nat (f : Expr.Frame) (x y : Value) (a b : Nat)
    (ha : a < 16) (hb : b < 16)
    (hx : Expr.eval f x = .ok (.integer a)) (hy : Expr.eval f y = .ok (.integer b)) :
    Expr.eval f (.binary .add x y) = .ok (.integer ((a + b : Nat) : Int)) := by
  rw [Expr.eval]
  · rw [hx, hy]
    interval_cases a <;> interval_cases b <;> rfl
  · intro h; cases h
  · intro h; cases h

private theorem eval_bin_mul_nat (f : Expr.Frame) (x y : Value) (a b : Nat)
    (ha : a < 8) (hb : b < 8)
    (hx : Expr.eval f x = .ok (.integer a)) (hy : Expr.eval f y = .ok (.integer b)) :
    Expr.eval f (.binary .mul x y) = .ok (.integer ((a * b : Nat) : Int)) := by
  rw [Expr.eval]
  · rw [hx, hy]
    interval_cases a <;> interval_cases b <;> rfl
  · intro h; cases h
  · intro h; cases h

private theorem eval_zero_mul_2 (f : Expr.Frame) :
    Expr.eval f (.binary .mul (.integer 0) (.integer 2)) = .ok (.integer 0) := by
  exact eval_bin_mul_nat f (.integer 0) (.integer 2) 0 2 (by omega) (by omega)
    (by rw [Expr.eval]; rfl) (by rw [Expr.eval]; rfl)

private theorem eval_zero_mul_2_2 (f : Expr.Frame) :
    Expr.eval f (.binary .mul (.integer 0) (.binary .mul (.integer 2) (.integer 2))) = .ok (.integer 0) := by
  have h22 : Expr.eval f (.binary .mul (.integer 2) (.integer 2)) = .ok (.integer 4) :=
    eval_bin_mul_nat f (.integer 2) (.integer 2) 2 2 (by omega) (by omega)
      (by rw [Expr.eval]; rfl) (by rw [Expr.eval]; rfl)
  exact eval_bin_mul_nat f (.integer 0) (.binary .mul (.integer 2) (.integer 2)) 0 4 (by omega) (by omega)
    (by rw [Expr.eval]; rfl) h22

/-- Step 2 of the modular K6 script: the exit handshake `[sync_threads, if tx == 0: {st; wait_eq},
sync_threads]` emits `k6ExitActs sm wm r pid ph` and finishes cleanly. Works identically for
Dispatch, Combine, GPU-scope negative control, and Volatile-wait negative control! -/
private theorem k6_exit_tail_follows {ctx : Worker}
    {r pid ph : Nat} {sScope wScope wSem : String} {sm wm : Dist.Mode}
    {c : Scale.Cursor}
    (hr : r < 2) (hpid : pid < 2)
    (hag : ctx.agent = k6Thread r pid) (halloc : ctx.allocs = []) (_hmode : ctx.mode = .tileScale)
    (heven : ph % 2 = 0)
    (htodo : c.todo = k6ExitStmts sScope wScope wSem)
    (hpend : c.pending = none) (hterm : c.terminal = none) (hsig : c.signals = [`signal])
    (hb : K6BaseNames r pid ph c.names)
    (hlowSt : Mem.lower .tileScale71e7145 .st sScope "release" (MemCut.args (k6Thread r pid) (sigAddr pid r)) =
      some (.lanes [[.access .store (sigAddr pid r) sm]]))
    (hlowWt : Comm.lowerWait .eq wScope wSem { MemCut.args (k6Thread r pid) (sigAddr r pid) with value := 2 } =
      some (.events [.wait (.word (sigAddr r pid)) .eq 2 wm])) :
    Follows (Unroll.programWithPutBlock ctx k6SignalRegion) (k6Thread r pid)
      (.ok c) (k6ExitActs sm wm r pid ph) none := by
  unfold k6ExitActs
  simp only [List.append_assoc]
  refine k6_sync_follows hag heven htodo hpend hterm hsig hb ?_
  set c1 : Scale.Cursor :=
    { c with
      names := (SyncCut.phaseName, .integer (ph + 2)) ::
        (SyncCut.phaseName, .integer (ph + 1)) :: c.names,
      todo := [.branch (.binary .eq (.ident `tx) (.integer 0)) [k6StStmt sScope, k6WaitStmt wScope wSem] [], k6SyncStmt] }
  have hb1 : K6BaseNames r pid (ph + 2) c1.names := k6BaseNames_stepPhase (k6BaseNames_stepPhase hb)
  have hstCut : (Scale.Cursor.start (c1.frame (.single default)) [k6WaitStmt wScope wSem, k6SyncStmt] [`signal]).resolveCutWithPutBlock
      (k6StStmt sScope) ctx.agent k6SignalRegion =
      .ok (.emitGroup ⟨k6Thread r pid, .access .store (sigAddr pid r) sm, .store (.of .nat 2)⟩ [] fun _ =>
        .ok (Scale.Cursor.start (c1.frame (.single default)) [k6WaitStmt wScope wSem, k6SyncStmt] [`signal])) := by
    unfold k6StStmt
    rw [Scale.Cursor.resolveCutWithPutBlock_other _ _ _ _ (fun _ h => by injection h with hn; exact absurd hn (by decide))]
    unfold Scale.Cursor.resolveCut
    rw [hag]
    let qs := Scale.Cursor.start (c1.frame (.single default)) [k6WaitStmt wScope wSem, k6SyncStmt] [`signal]
    change qs.resolveSt (k6Thread r pid) _ = _
    have hmc : qs.memCell
        (.index `signal [.atIndex (.binary .add (.binary .mul (.integer 0) (.integer 2)) (.ident `rank))]) =
        .ok ⟨sigAddr r r, [], .int, Bool.false⟩ := by
      unfold Scale.Cursor.memCell
      have hidx : Expr.subscripts (qs.frame (.single default))
          [.atIndex (.binary .add (.binary .mul (.integer 0) (.integer 2)) (.ident `rank))] = .ok [.point r] := by
        have hzero : Expr.eval (qs.frame (.single default))
            (.binary .add (.binary .mul (.integer 0) (.integer 2)) (.ident `rank)) = .ok (.integer r) := by
          have hrk := eval_ident (qs.frame (.single default)) `rank (.integer r) hb1.rankVal
          have hadd := eval_bin_add_nat (qs.frame (.single default)) (.binary .mul (.integer 0) (.integer 2))
            (.ident `rank) 0 r (by omega) (by omega) (eval_zero_mul_2 _) hrk
          simpa using hadd
        simp only [Expr.subscripts, hzero, Bind.bind, Except.bind]
        rfl
      have hcs : (!([Index.atIndex (.binary .add (.binary .mul (.integer 0) (.integer 2)) (.ident `rank))]).isEmpty &&
          (Params.indicesNames [.atIndex (.binary .add (.binary .mul (.integer 0) (.integer 2)) (.ident `rank))]).isEmpty) = Bool.true := by
        decide
      have hsigQ : qs.names.lookup `signal =
          some (.region ⟨⟨.global r, bufReg `signal, 0⟩, Expr.denseAxes [4], .int, Bool.false⟩) := hb1.sigVal
      have hsel : (Expr.Region.mk ⟨.global r, bufReg `signal, 0⟩ (Expr.denseAxes [4]) .int Bool.false).select [.point r] =
          .ok ⟨sigAddr r r, [], .int, Bool.false⟩ := by
        have hlt : (r : Int) < 4 := by omega
        have hge : (0 : Int) ≤ (r : Int) := by omega
        simp [Expr.Region.select, Expr.denseAxes, sigAddr, hlt, hge]
        rfl
      simp only [hcs, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure, hsigQ, hidx, hsel]
      rfl
    have hpe : qs.peArg (some (.ident `pid)) = .ok (some pid) := by
      simp [Scale.Cursor.peArg, Params.valueNames, Params.attributeBase, Expr.eval, qs,
        Scale.Cursor.frame, Scale.Cursor.start, hb1.pidVal]
      rfl
    have hpeer : MemCut.peer (k6Thread r pid) qs.names (sigAddr r r) (some pid) = .ok (sigAddr pid r) := by
      have hnotneg : ¬ ((pid : Int) < 0) := by omega
      have hlt : pid < 2 := hpid
      have hrk : MemCut.ranksOf qs.names = .ok 2 := by simp [MemCut.ranksOf, qs, Scale.Cursor.start, Scale.Cursor.frame, hb1.ranks]
      simp [MemCut.peer, hrk, hnotneg, hlt, sigAddr, k6Thread, k6Cta, Agent.rankOf,
        Bind.bind, Except.bind, Pure.pure, Except.pure]
    have hsrc : MemCut.sourceOf qs.names = .tileScale71e7145 := by
      simp [MemCut.sourceOf, qs, Scale.Cursor.start, Scale.Cursor.frame, hb1.noDeepEP]
    have hev2 : Expr.eval (qs.frame (.single default)) (.integer 2) = .ok (.integer 2) := by
      rw [Expr.eval]; rfl
    unfold Scale.Cursor.resolveSt
    conv_lhs => whnf
    erw [hmc]
    conv_lhs => whnf
    erw [hpe]
    conv_lhs => whnf
    erw [hpeer]
    conv_lhs => whnf
    erw [hev2]
    conv_lhs => whnf
    erw [hsrc, hlowSt]
    rfl
  have hbrNotSite : Scale.Cursor.site [`signal]
      (.branch (.binary .eq (.ident `tx) (.integer 0)) [k6StStmt sScope, k6WaitStmt wScope wSem] []) = Bool.false := by
    simp [Scale.Cursor.site, Params.valueRefs, Params.attributeBase]
  have hstSite : Scale.Cursor.site [`signal] (k6StStmt sScope) = Bool.true := by
    simp [k6StStmt, Scale.Cursor.site, Elab.isSyncCall, syncSignature?]
  have hstStop : Unroll.stop [`signal] (k6StStmt sScope) = Bool.true := by
    simp [Unroll.stop, hstSite]
  have hstNest : Macro.anyNested (Scale.Cursor.site [`signal]) (k6StStmt sScope) = Bool.true := by
    rw [k6StStmt]; exact hstSite
  have hnest : Macro.anyNestedList (Scale.Cursor.site c1.signals) c1.code = Bool.true := by
    simp only [c1, hsig, Scale.Cursor.code, List.takeWhile, hbrNotSite, Bool.not_false,
      Macro.anyNestedList, Macro.anyNested, hstNest, Bool.true_or, Bool.false_or]
  have hcut0 : Unroll.cutInWithPutBlock ctx k6SignalRegion
      (Nested.resume c1 [k6StStmt sScope, k6WaitStmt wScope wSem, k6SyncStmt]) (c1.frame (.single default)) =
      .ok (.emitGroup ⟨k6Thread r pid, .access .store (sigAddr pid r) sm, .store (.of .nat 2)⟩ [] fun _ =>
        .ok (Scale.Cursor.start (c1.frame (.single default)) [k6WaitStmt wScope wSem, k6SyncStmt] [`signal])) := by
    let p' := Nested.resume c1 [k6StStmt sScope, k6WaitStmt wScope wSem, k6SyncStmt]
    have hp'rest : p'.rest = [k6StStmt sScope, k6WaitStmt wScope wSem, k6SyncStmt] := by
      unfold Scale.Cursor.rest
      change List.dropWhile (fun x => !Scale.Cursor.site c1.signals x) [k6StStmt sScope, k6WaitStmt wScope wSem, k6SyncStmt] = _
      simp [c1, hsig, hstSite]
    have hresEq : Nested.resume p' p'.rest = p' := by rw [hp'rest]; rfl
    change Unroll.cutInWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion p' (c1.frame (.single default)) = _
    rw [← hresEq, Unroll.cutInWith_rest]
    simp only [p', Scale.Cursor.cutAfterWith, Nested.resume, c1, hterm, hsig,
      Scale.Cursor.rest, List.dropWhile, hstSite, Bool.not_true]
    exact hstCut
  have hrun0 : (Unroll.walkWithPutBlock ctx k6SignalRegion c1).run (c1.frame (.single default)) =
      .ok (c1.frame (.single default), [k6StStmt sScope, k6WaitStmt wScope wSem, k6SyncStmt]) := by
    unfold Unroll.walkWithPutBlock Unroll.walkWith
    rw [if_pos hnest]
    have hc1Pend : c1.pending = none := hpend
    have hc1Sig : c1.signals = [`signal] := hsig
    have hc1Todo : c1.todo =
        [.branch (.binary .eq (.ident `tx) (.integer 0)) [k6StStmt sScope, k6WaitStmt wScope wSem] [], k6SyncStmt] := rfl
    simp only [hc1Pend, hc1Sig, hc1Todo, LocalWord.writeback, Walk.seq, Fx.ok, Bind.bind, Except.bind, Unroll.walkL]
    rw [Unroll.walkS.eq_def]
    have hcond : Expr.eval (c1.frame (.single default)) (.binary .eq (.ident `tx) (.integer 0)) = .ok (.boolean Bool.true) := by
      simp only [Expr.eval, Scale.Cursor.frame, hb1.txVal, Bind.bind, Except.bind]
      rfl
    have hbrStop : Unroll.stop [`signal]
        (.branch (.binary .eq (.ident `tx) (.integer 0)) [k6StStmt sScope, k6WaitStmt wScope wSem] []) = Bool.false := by
      simp [Unroll.stop, hbrNotSite, Unroll.unitHead?]
    have hstStopNest : Macro.anyNested (Unroll.stop [`signal]) (k6StStmt sScope) = Bool.true := by
      rw [k6StStmt]; exact hstStop
    have hbrNest : Macro.anyNestedList (Unroll.stop [`signal]) [k6StStmt sScope, k6WaitStmt wScope wSem] = Bool.true := by
      simp [Macro.anyNestedList, hstStopNest]
    simp only [hbrStop, Bool.false_eq_true, ↓reduceIte, hbrNest, Bool.true_or, Walk.cond, hcond,
      Bind.bind, Except.bind, Unroll.walkL]
    have hstStep : (Unroll.walkS ctx [`signal] (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
        (k6StStmt sScope) ([k6WaitStmt wScope wSem] ++ [k6SyncStmt])
        (Unroll.walkL ctx [`signal] (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
          [k6WaitStmt wScope wSem] [k6SyncStmt]
          (Unroll.walkL ctx [`signal] (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
            [k6SyncStmt] [] (Walk.leaf (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1 []) [])))
        (Ops.libraryAt ctx.mode ctx.support ctx.rounding)).run (c1.frame (.single default)) =
        .ok (c1.frame (.single default), [k6StStmt sScope, k6WaitStmt wScope wSem, k6SyncStmt]) := by
      have hstStop' : Unroll.stop [`signal] (.invoke `T.st
          [.pos (.index `signal [.atIndex (.binary .add (.binary .mul (.integer 0) (.integer 2)) (.ident `rank))]),
           .pos (.integer 2), .keyword `scope (.string sScope), .keyword `sem (.string "release"),
           .keyword `dst_pe (.ident `pid)]) = Bool.true := hstStop
      rw [k6StStmt, Unroll.walkS.eq_def]
      simp only [Unroll.plain, hstStop', ↓reduceIte, Walk.leaf, Functor.map, Except.map, Unroll.checkWith,
        List.cons_append, List.nil_append]
      have hchk : Unroll.cutInWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion
          (Nested.resume c1 [.invoke `T.st
            [.pos (.index `signal [.atIndex (.binary .add (.binary .mul (.integer 0) (.integer 2)) (.ident `rank))]),
             .pos (.integer 2), .keyword `scope (.string sScope), .keyword `sem (.string "release"),
             .keyword `dst_pe (.ident `pid)], k6WaitStmt wScope wSem, k6SyncStmt]) (c1.frame (.single default)) =
          .ok (.emitGroup ⟨k6Thread r pid, .access .store (sigAddr pid r) sm, .store (.of .nat 2)⟩ [] fun _ =>
            .ok (Scale.Cursor.start (c1.frame (.single default)) [k6WaitStmt wScope wSem, k6SyncStmt] [`signal])) := hcut0
      rw [hchk]
    exact hstStep
  have hwtSite : Scale.Cursor.site [`signal] (k6WaitStmt wScope wSem) = Bool.true := by
    simp [k6WaitStmt, Scale.Cursor.site, Elab.isSyncCall, syncSignature?]
  have hsyncSite : Scale.Cursor.site [`signal] k6SyncStmt = Bool.true := by
    simp [k6SyncStmt, Scale.Cursor.site, Elab.isSyncCall, syncSignature?]
  have hstPure : pureStmt [`signal] (k6StStmt sScope) = Bool.true := by unfold pureStmt; simp [hstSite]
  have hwtPure : pureStmt [`signal] (k6WaitStmt wScope wSem) = Bool.true := by unfold pureStmt; simp [hwtSite]
  have hsyncPure : pureStmt [`signal] k6SyncStmt = Bool.true := by unfold pureStmt; simp [hsyncSite]
  have hstepSt := pure_walk_step (ctx := ctx) (layout := k6SignalRegion) (p := c1) halloc hpend
    (by simp [c1, hsig, pureStmts, pureStmt, pureVal, hstPure, hwtPure, hsyncPure])
    hnest hrun0 hcut0
  refine .stepNonLoad ⟨rfl, rfl⟩ (fun _ h => by cases h) hstepSt fun _ => ?_
  set c2 : Scale.Cursor := Scale.Cursor.start (c1.frame (.single default)) [k6WaitStmt wScope wSem, k6SyncStmt] [`signal]
  have hwtCut : (Scale.Cursor.start (c2.frame (.single default)) [k6SyncStmt] [`signal]).resolveCutWithPutBlock
      (k6WaitStmt wScope wSem) ctx.agent k6SignalRegion =
      .ok (.emitGroup ⟨k6Thread r pid, .wait (.word (sigAddr r pid)) .eq 2 wm, .noValue⟩ [] fun _ =>
        .ok (Scale.Cursor.start (c2.frame (.single default)) [k6SyncStmt] [`signal])) := by
    unfold k6WaitStmt
    rw [Scale.Cursor.resolveCutWithPutBlock_other _ _ _ _ (fun _ h => by injection h with hn; exact absurd hn (by decide))]
    unfold Scale.Cursor.resolveCut
    rw [hag]
    let qw := Scale.Cursor.start (c2.frame (.single default)) [k6SyncStmt] [`signal]
    change qw.resolveWait (k6Thread r pid) .eq _ k6SignalRegion = _
    have hidx : Expr.subscripts (qw.frame (.single default))
        [.atIndex (.binary .add (.binary .mul (.integer 0) (.integer 2)) (.ident `pid))] = .ok [.point pid] := by
      have hzero : Expr.eval (qw.frame (.single default))
          (.binary .add (.binary .mul (.integer 0) (.integer 2)) (.ident `pid)) = .ok (.integer pid) := by
        have hpd := eval_ident (qw.frame (.single default)) `pid (.integer pid) hb1.pidVal
        have hadd := eval_bin_add_nat (qw.frame (.single default)) (.binary .mul (.integer 0) (.integer 2))
          (.ident `pid) 0 pid (by omega) (by omega) (eval_zero_mul_2 _) hpd
        simpa using hadd
      simp only [Expr.subscripts, hzero, Bind.bind, Except.bind]
      rfl
    have hsigW : qw.names.lookup `signal =
        some (.region ⟨⟨.global r, bufReg `signal, 0⟩, Expr.denseAxes [4], .int, Bool.false⟩) := hb1.sigVal
    have hsel : (Expr.Region.mk ⟨.global r, bufReg `signal, 0⟩ (Expr.denseAxes [4]) .int Bool.false).select [.point pid] =
        .ok ⟨sigAddr r pid, [], .int, Bool.false⟩ := by
      have hlt : (pid : Int) < 4 := by omega
      have hge : (0 : Int) ≤ (pid : Int) := by omega
      simp [Expr.Region.select, Expr.denseAxes, sigAddr, hlt, hge]
      rfl
    have hws : WaitCut.strings qw.names .eq (some (.string wScope)) (some (.string wSem)) = .ok (wScope, wSem) := by
      simp [WaitCut.strings, MemCut.sourceOf, qw, c2, Scale.Cursor.start, Scale.Cursor.frame, hb1.noDeepEP]
    have hev2 : Expr.eval (qw.frame (.single default)) (.integer 2) = .ok (.integer 2) := by
      rw [Expr.eval]; rfl
    unfold Scale.Cursor.resolveWait
    conv_lhs => whnf
    erw [hws]
    conv_lhs => whnf
    erw [hev2]
    conv_lhs => whnf
    conv_lhs => arg @4; whnf; rw [hsigW]; whnf; rw [hidx]; whnf; rw [hsel]; whnf
    conv_lhs => whnf
    simp only [MemCut.peer, k6Thread, k6Cta, Agent.rankOf, beq_self_eq_true, ↓reduceIte,
      k6SignalRegion, sigAddr, bufReg, Bind.bind, Except.bind, Pure.pure, Except.pure]
    erw [hlowWt]
    rfl
  have hstepWt := flat_site_step (ctx := ctx) (layout := k6SignalRegion) (p := c2) rfl rfl rfl hwtSite hwtCut
  refine .stepNonLoad ⟨rfl, rfl⟩ (fun _ h => by cases h) hstepWt fun _ => ?_
  set c3 : Scale.Cursor := Scale.Cursor.start (c2.frame (.single default)) [k6SyncStmt] [`signal]
  refine k6_sync_follows hag (by omega) rfl rfl rfl rfl hb1 ?_
  exact .finish (empty_todo_finish rfl rfl rfl)

/-- Step 3 of the modular K6 script: top-level `T.put_block` copying `n` elements (`B = 1`,
`PutBlockCut.elems 1 ch n 0 = List.range n`) emits `k6CopyActs src dst n` and lands in `c'`
with `todo = rest` and unchanged `names`. -/
private theorem k6_putBlock_top_follows {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {r pid ph n ch : Nat} {src dst : Addr} {putStmt : Statement} {args : List Argument}
    {c : Scale.Cursor} {rest : List Statement} {acts : List K6Act}
    (hag : ctx.agent = k6Thread r pid)
    (hput : putStmt = .invoke `T.put_block args)
    (hplan : (Scale.Cursor.start (c.frame (.single default)) rest [`signal]).putDone.putBlockPlan
      (k6Thread r pid) args = .ok (⟨src, dst, n⟩, ch))
    (helems : PutBlockCut.elems 1 ch n 0 = List.range n)
    (hn : 0 < n)
    (htodo : c.todo = putStmt :: rest)
    (hpend : c.pending = none) (hterm : c.terminal = none) (hsig : c.signals = [`signal])
    (hb : K6BaseNames r pid ph c.names)
    (hnext : Follows (Unroll.programWithPutBlock ctx layout) (k6Thread r pid)
      (.ok (Scale.Cursor.start (c.frame (.single default)) rest [`signal])) acts none) :
    Follows (Unroll.programWithPutBlock ctx layout) (k6Thread r pid)
      (.ok c) (k6CopyActs src dst n ++ acts) none := by
  have hputSite : Scale.Cursor.site [`signal] putStmt = Bool.true := by
    rw [hput]; simp [Scale.Cursor.site, Elab.isSyncCall, syncSignature?]
  have hclear_start : (Scale.Cursor.start (c.frame (.single default)) rest [`signal]).putDone =
      Scale.Cursor.start (c.frame (.single default)) rest [`signal] := by
    simp [Scale.Cursor.putDone, Scale.Cursor.start, Scale.Cursor.frame, hb.clean]
  have hgo : ∀ (rem : Nat) (i : Nat), 0 < rem → i + rem = n →
      ∀ (cur : Scale.Cursor),
        cur.todo = putStmt :: rest → cur.pending = none → cur.terminal = none → cur.signals = [`signal] →
        cur.fixed = c.fixed → cur.floats = c.floats →
        PutCut.clear cur.names = c.names →
        PutCut.stepOf cur.names = .ok (2 * i) →
        SyncCut.threadsOf cur.names = .ok 1 →
        Follows (Unroll.programWithPutBlock ctx layout) (k6Thread r pid)
          (.ok cur) (((List.range n).drop i).flatMap (fun j =>
            [.putLoad (PutCut.shift src j), .putStore (PutCut.shift dst j)]) ++ acts) none := by
    intro rem
    induction rem with
    | zero =>
      intro i hpos _ _ _ _ _ _ _ _ _ _ _
      omega
    | succ rem ih =>
      intro i _ hi cur hct hcp hctm hcs hcf hcfl hcl hst hth
      have hilt : i < n := by omega
      have hdrop : (List.range n).drop i = i :: (List.range n).drop (i + 1) := by
        rw [List.drop_eq_getElem_cons (by simp; omega)]
        simp [List.getElem_range]
      simp only [hdrop, List.flatMap_cons, List.cons_append, List.nil_append]
      let q0 : Scale.Cursor := Scale.Cursor.start (cur.frame (.single default)) rest [`signal]
      have hq0Done : q0.putDone = (Scale.Cursor.start (c.frame (.single default)) rest [`signal]).putDone := by
        simp [q0, Scale.Cursor.putDone, Scale.Cursor.start, Scale.Cursor.frame, hcf, hcfl, hcl, hb.clean]
      have hcutLoad : q0.resolveCutWithPutBlock putStmt ctx.agent layout =
          .ok (.emitGroup ⟨k6Thread r pid, .access .load (PutCut.shift src i) .plain, .noValue⟩ []
            (PutCut.loadResult (q0.putNext putStmt (2 * i + 1)))) := by
        rw [hput, hag]
        unfold Scale.Cursor.resolveCutWithPutBlock Scale.Cursor.resolvePutBlock
        have hthQ : SyncCut.threadsOf q0.names = .ok 1 := hth
        have hstQ : PutCut.stepOf q0.names = .ok (2 * i) := hst
        simp only [Bind.bind, Except.bind, Pure.pure, Except.pure, hthQ, hq0Done, hplan, hstQ]
        simp only [k6Thread, show (0 : Nat) < 1 by decide, ↓reduceIte]
        unfold PutBlockCut.step
        have helem : (PutBlockCut.elems 1 ch n 0)[(2 * i) / 2]? = some i := by
          rw [helems, show (2 * i) / 2 = i by omega, List.getElem?_range hilt]
        simp only [helem, PutBlockCut.row_args, show (2 * i) % 2 = 0 by omega, ↓reduceIte, Pure.pure, Except.pure]
      have hstepLoad := flat_site_step hct hcp hctm (by rw [hcs]; exact hputSite) (by rw [hcs]; exact hcutLoad)
      refine .stepLoad hstepLoad fun cell hsc => ?_
      cases hto : PutCut.toScalar cell with
      | none => rw [hto] at hsc; cases hsc
      | some sv =>
        simp only [PutCut.loadResult, hto]
        let cur1 : Scale.Cursor := q0.putNext putStmt (2 * i + 1) (some sv)
        let q1 : Scale.Cursor := Scale.Cursor.start (cur1.frame (.single default)) rest [`signal]
        have hclear1 : PutCut.clear cur1.names = c.names := by
          have hc' : PutCut.clear (PutCut.bind (2 * i + 1) (some sv) (PutCut.clear cur.names)) = PutCut.clear cur.names := by
            simp only [PutCut.bind, PutCut.clear, List.filter_cons]
            have hr1 : PutCut.reserved PutCut.stepName = Bool.true := by decide
            have hr2 : PutCut.reserved PutCut.valueName = Bool.true := by decide
            simp only [hr1, hr2, Bool.not_true, Bool.false_eq_true, ↓reduceIte, List.filter_filter]
            congr 1; funext x; cases PutCut.reserved x.1 <;> rfl
          simpa [cur1, q0, Scale.Cursor.putNext, Scale.Cursor.start, Scale.Cursor.frame, hcl] using hc'
        have hq1Done : q1.putDone = (Scale.Cursor.start (c.frame (.single default)) rest [`signal]).putDone := by
          simp only [q1, Scale.Cursor.putDone, Scale.Cursor.start, Scale.Cursor.frame, hclear1, hb.clean]
          simp [cur1, q0, Scale.Cursor.putNext, Scale.Cursor.start, Scale.Cursor.frame, hcf, hcfl]
        have hth1 : SyncCut.threadsOf q1.names = .ok 1 := by
          have : q1.names = (PutCut.stepName, .integer (2 * i + 1)) :: (PutCut.valueName, sv) :: c.names := by
            simp [q1, cur1, q0, Scale.Cursor.putNext, Scale.Cursor.start, Scale.Cursor.frame, PutCut.bind, hcl]
          rw [this]
          simp only [SyncCut.threadsOf, lookup_cons_ne (by decide : SyncCut.threadsName ≠ PutCut.stepName),
            lookup_cons_ne (by decide : SyncCut.threadsName ≠ PutCut.valueName)]
          exact hb.threads
        have hst1 : PutCut.stepOf q1.names = .ok (2 * i + 1) := by
          have hqn : q1.names = (PutCut.stepName, .integer ((2 * i + 1 : Nat) : Int)) :: (PutCut.valueName, sv) :: c.names := by
            simp [q1, cur1, q0, Scale.Cursor.putNext, Scale.Cursor.start, Scale.Cursor.frame, PutCut.bind, hcl]
          rw [hqn]
          have hge : (0 : Int) ≤ 2 * (i : Int) + 1 := by omega
          have htn : (2 * (i : Int) + 1).toNat = 2 * i + 1 := by omega
          simp [PutCut.stepOf, List.lookup, hge, htn]
        have hval1 : q1.names.lookup PutCut.valueName = some sv := by
          simp [q1, cur1, q0, Scale.Cursor.putNext, Scale.Cursor.start, Scale.Cursor.frame, PutCut.bind,
            lookup_cons_ne (by decide : PutCut.valueName ≠ PutCut.stepName), List.lookup]
        have hofSc : PutCut.ofScalar sv = some cell := by
          obtain ⟨d, x⟩ := cell
          cases d <;> simp only [PutCut.toScalar, Option.some.injEq, reduceCtorEq] at hto <;>
            (subst hto; rfl)
        have hcutStore : q1.resolveCutWithPutBlock putStmt ctx.agent layout =
            .ok (.emitGroup ⟨k6Thread r pid, .access .store (PutCut.shift dst i) .plain, .store cell⟩ []
              fun _ => .ok (if (2 * i + 1) / 2 + 1 < (PutBlockCut.elems 1 ch n 0).length
                then q1.putNext putStmt (2 * i + 1 + 1) none else q1.putDone)) := by
          rw [hput, hag]
          unfold Scale.Cursor.resolveCutWithPutBlock Scale.Cursor.resolvePutBlock
          simp only [Bind.bind, Except.bind, Pure.pure, Except.pure, hth1, hq1Done, hplan, hst1]
          simp only [k6Thread, show (0 : Nat) < 1 by decide, ↓reduceIte]
          unfold PutBlockCut.step
          have helem : (PutBlockCut.elems 1 ch n 0)[(2 * i + 1) / 2]? = some i := by
            rw [helems, show (2 * i + 1) / 2 = i by omega, List.getElem?_range hilt]
          simp only [helem, PutBlockCut.row_args, show ¬ ((2 * i + 1) % 2 = 0) by omega, ↓reduceIte,
            hval1, hofSc, Pure.pure, Except.pure]
        have hstepStore := flat_site_step (p := cur1) rfl rfl rfl hputSite hcutStore
        refine .stepNonLoad ⟨cell, rfl, rfl, rfl⟩ (fun _ h => by cases h) hstepStore fun _ => ?_
        have hlen : (PutBlockCut.elems 1 ch n 0).length = n := by rw [helems, List.length_range]
        have hdiv : (2 * i + 1) / 2 + 1 = i + 1 := by omega
        rw [hlen, hdiv]
        cases rem with
        | zero =>
          have hnotlt : ¬ (i + 1 < n) := by omega
          have hdrop0 : (List.range n).drop (i + 1) = [] := by
            rw [List.drop_eq_nil_iff]; simp; omega
          rw [if_neg hnotlt, hdrop0, List.flatMap_nil, List.nil_append]
          rw [hq1Done, hclear_start]
          exact hnext
        | succ rem' =>
          have hlt' : i + 1 < n := by omega
          rw [if_pos hlt']
          refine ih (i + 1) (by omega) (by omega) (q1.putNext putStmt (2 * i + 1 + 1) none) rfl rfl rfl rfl
            (by simp [q1, cur1, q0, Scale.Cursor.putNext, Scale.Cursor.start, Scale.Cursor.frame, hcf])
            (by simp [q1, cur1, q0, Scale.Cursor.putNext, Scale.Cursor.start, Scale.Cursor.frame, hcfl]) ?_ ?_ ?_
          · simp only [Scale.Cursor.putNext, PutCut.bind, PutCut.clear, List.filter_cons]
            have hr1 : PutCut.reserved PutCut.stepName = Bool.true := by decide
            simp only [hr1, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
            have : ∀ l, PutCut.clear (PutCut.clear l) = PutCut.clear l := fun l => by
              simp only [PutCut.clear, List.filter_filter]; congr 1; funext x; cases PutCut.reserved x.1 <;> rfl
            have hq1cl : PutCut.clear q1.names = c.names := hclear1
            simpa [PutCut.clear] using (this q1.names).trans hq1cl
          · have hst2 : PutCut.stepOf ((PutCut.stepName, .integer ((2 * i + 1 + 1 : Nat) : Int)) :: PutCut.clear q1.names) =
                .ok (2 * (i + 1)) := by
              have hge : (0 : Int) ≤ ((2 * i + 1 + 1 : Nat) : Int) := by omega
              simp only [PutCut.stepOf, List.lookup, beq_self_eq_true, hge, ↓reduceIte, Int.toNat_natCast]
              exact congrArg Except.ok (by omega)
            exact hst2
          · have hq1cl : PutCut.clear q1.names = c.names := hclear1
            simp only [Scale.Cursor.putNext, PutCut.bind, hq1cl, SyncCut.threadsOf,
              lookup_cons_ne (by decide : SyncCut.threadsName ≠ PutCut.stepName)]
            exact hb.threads
  cases n with
  | zero => omega
  | succ m =>
    have hst0 : PutCut.stepOf c.names = .ok 0 := by
      have hnone : c.names.lookup PutCut.stepName = none := by
        have hc := hb.clean
        have h : ∀ l, PutCut.clear l = l → l.lookup PutCut.stepName = none := by
          intro l hl
          induction l with
          | nil => rfl
          | cons kv tl ihtl =>
            rcases kv with ⟨k, v⟩
            by_cases hr : PutCut.reserved k = Bool.true
            · simp only [PutCut.clear, List.filter_cons, hr, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hl
              have hlen := congrArg List.length hl
              have hle : (List.filter (fun p => !PutCut.reserved p.1) tl).length ≤ tl.length := List.length_filter_le ..
              simp at hlen; omega
            · have hrf : PutCut.reserved k = Bool.false := by cases h' : PutCut.reserved k <;> simp_all
              have hne : PutCut.stepName ≠ k := fun heq => by subst heq; revert hrf; decide
              simp only [PutCut.clear, List.filter_cons, hrf, Bool.not_false, ↓reduceIte, List.cons.injEq] at hl
              simp only [List.lookup, beq_false_of_ne hne]
              exact ihtl hl.2
        exact h c.names hc
      simp [PutCut.stepOf, hnone]
    simpa [k6CopyActs] using hgo (m + 1) 0 (by omega) (by omega) c htodo hpend hterm hsig rfl rfl hb.clean hst0 hb.threads

/-- Helper: `PutCut.clear` is idempotent. -/
private theorem putCut_clear_idem (l : List (Name × Expr.Scalar)) :
    PutCut.clear (PutCut.clear l) = PutCut.clear l := by
  simp only [PutCut.clear, List.filter_filter]
  congr 1; funext x; cases PutCut.reserved x.1 <;> rfl

/-- Helper: `PutCut.clear` drops `PutCut.stepName` and `PutCut.valueName` from `PutCut.bind`. -/
private theorem putCut_clear_bind (k : Nat) (v : Option Expr.Scalar) (l : List (Name × Expr.Scalar)) :
    PutCut.clear (PutCut.bind k v l) = PutCut.clear l := by
  cases v with
  | none =>
    simp [PutCut.bind, PutCut.clear, show PutCut.reserved PutCut.stepName = Bool.true by decide]
  | some sv =>
    simp [PutCut.bind, PutCut.clear,
      show PutCut.reserved PutCut.stepName = Bool.true by decide,
      show PutCut.reserved PutCut.valueName = Bool.true by decide]

/-- Helper: `PutCut.clear` preserves `Unroll.loweringNames` up to removing `PutCut.reserved`. -/
private theorem loweringNames_nonreg_bind {ns : List (Name × Expr.Scalar)} {k : Nat} {v : Option Expr.Scalar}
    (hns : (Unroll.loweringNames ns).all (fun p => Unroll.isNonRegion p.2) = Bool.true)
    (hv : ∀ sv, v = some sv → Unroll.isNonRegion sv = Bool.true) :
    (Unroll.loweringNames (PutCut.bind k v ns)).all (fun p => Unroll.isNonRegion p.2) = Bool.true := by
  cases v with
  | none =>
    simp only [PutCut.bind, Unroll.loweringNames, List.filter_cons,
      show isLoweringName PutCut.stepName = Bool.true by decide, ↓reduceIte,
      List.all_cons, Unroll.isNonRegion, Bool.true_and]
    exact hns
  | some sv =>
    simp only [PutCut.bind, Unroll.loweringNames, List.filter_cons,
      show isLoweringName PutCut.stepName = Bool.true by decide,
      show isLoweringName PutCut.valueName = Bool.true by decide, ↓reduceIte,
      List.all_cons, hv sv rfl, Bool.true_and]
    exact hns

/-- Helper: `PutCut.clear` preserves `nonreg` of lowering names. -/
private theorem loweringNames_nonreg_clear {ns : List (Name × Expr.Scalar)}
    (hns : (Unroll.loweringNames ns).all (fun p => Unroll.isNonRegion p.2) = Bool.true) :
    (Unroll.loweringNames (PutCut.clear ns)).all (fun p => Unroll.isNonRegion p.2) = Bool.true := by
  induction ns with
  | nil => rfl
  | cons kv tl ih =>
    rcases kv with ⟨k, v⟩
    unfold Unroll.loweringNames at hns ⊢
    unfold PutCut.clear
    simp only [List.filter_cons] at hns ⊢
    by_cases hl : isLoweringName k = Bool.true
    · simp only [hl, ↓reduceIte, List.all_cons, Bool.and_eq_true] at hns
      by_cases hr : PutCut.reserved k = Bool.true
      · simp only [hr, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
        exact ih hns.2
      · have hrf : PutCut.reserved k = Bool.false := by cases h' : PutCut.reserved k <;> simp_all
        simp only [hrf, Bool.not_false, ↓reduceIte, List.filter_cons, hl, List.all_cons, hns.1,
          Bool.true_and]
        exact ih hns.2
    · have hlf : isLoweringName k = Bool.false := by cases h' : isLoweringName k <;> simp_all
      simp only [hlf, Bool.false_eq_true, ↓reduceIte] at hns
      by_cases hr : PutCut.reserved k = Bool.true
      · simp only [hr, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
        exact ih hns
      · have hrf : PutCut.reserved k = Bool.false := by cases h' : PutCut.reserved k <;> simp_all
        simp only [hrf, Bool.not_false, ↓reduceIte, List.filter_cons, hlf, Bool.false_eq_true, ↓reduceIte]
        exact ih hns

/-- Helper: `PutCut.clear` preserves `SyncCut.threadsOf`. -/
private theorem threadsOf_clear (ns : List (Name × Expr.Scalar)) :
    SyncCut.threadsOf (PutCut.clear ns) = SyncCut.threadsOf ns := by
  suffices h : (PutCut.clear ns).lookup SyncCut.threadsName = ns.lookup SyncCut.threadsName by
    simp [SyncCut.threadsOf, h]
  induction ns with
  | nil => rfl
  | cons kv tl ih =>
    rcases kv with ⟨k, v⟩
    by_cases hr : PutCut.reserved k = Bool.true
    · have hne : SyncCut.threadsName ≠ k := by intro heq; subst heq; revert hr; decide
      simp only [PutCut.clear, List.filter_cons, hr, Bool.not_true, Bool.false_eq_true, ↓reduceIte,
        List.lookup, beq_false_of_ne hne]
      exact ih
    · have hrf : PutCut.reserved k = Bool.false := by cases h' : PutCut.reserved k <;> simp_all
      simp only [PutCut.clear, List.filter_cons, hrf, Bool.not_false, ↓reduceIte, List.lookup]
      cases (SyncCut.threadsName == k)
      · exact ih
      · rfl

/-- Helper: `Unroll.loweringNames` commutes with `PutCut.bind` and `PutCut.clear`. -/
private theorem loweringNames_cons_lowering {k : Name} {v : Expr.Scalar}
    (hk : isLoweringName k = Bool.true) (ns : List (Name × Expr.Scalar)) :
    Unroll.loweringNames ((k, v) :: ns) = (k, v) :: Unroll.loweringNames ns := by
  simp [Unroll.loweringNames, hk]

private theorem loweringNames_append_user (a b : List (Name × Expr.Scalar)) :
    Unroll.loweringNames (Unroll.loweringNames a ++ Unroll.userNames b) = Unroll.loweringNames a := by
  have h1 : ∀ l, Unroll.loweringNames (Unroll.loweringNames l) = Unroll.loweringNames l := by
    intro l; unfold Unroll.loweringNames; induction l with
    | nil => rfl
    | cons kv tl ih => simp only [List.filter_cons]; cases h : isLoweringName kv.1 <;> simp [h, ih]
  have h2 : ∀ l, Unroll.loweringNames (Unroll.userNames l) = [] := by
    intro l; unfold Unroll.loweringNames Unroll.userNames; induction l with
    | nil => rfl
    | cons kv tl ih => simp only [List.filter_cons]; cases h : isLoweringName kv.1 <;> simp [h, ih]
  rw [show Unroll.loweringNames (Unroll.loweringNames a ++ Unroll.userNames b) =
      Unroll.loweringNames (Unroll.loweringNames a) ++ Unroll.loweringNames (Unroll.userNames b) from
    List.filter_append .., h1, h2, List.append_nil]

private theorem userNames_append_user (a b : List (Name × Expr.Scalar)) :
    Unroll.userNames (Unroll.loweringNames a ++ Unroll.userNames b) = Unroll.userNames b := by
  have h1 : ∀ l, Unroll.userNames (Unroll.loweringNames l) = [] := by
    intro l; unfold Unroll.userNames Unroll.loweringNames; induction l with
    | nil => rfl
    | cons kv tl ih => simp only [List.filter_cons]; cases h : isLoweringName kv.1 <;> simp [h, ih]
  have h2 : ∀ l, Unroll.userNames (Unroll.userNames l) = Unroll.userNames l := by
    intro l; unfold Unroll.userNames; induction l with
    | nil => rfl
    | cons kv tl ih => simp only [List.filter_cons]; cases h : isLoweringName kv.1 <;> simp [h, ih]
  rw [show Unroll.userNames (Unroll.loweringNames a ++ Unroll.userNames b) =
      Unroll.userNames (Unroll.loweringNames a) ++ Unroll.userNames (Unroll.userNames b) from
    List.filter_append .., h1, h2, List.nil_append]

private theorem clear_append (a b : List (Name × Expr.Scalar)) :
    PutCut.clear (a ++ b) = PutCut.clear a ++ PutCut.clear b := List.filter_append ..

private theorem clear_userNames_eq (ns : List (Name × Expr.Scalar)) :
    PutCut.clear (Unroll.userNames ns) = Unroll.userNames ns := by
  induction ns with
  | nil => rfl
  | cons kv tl ih =>
    rcases kv with ⟨k, v⟩
    unfold Unroll.userNames at ih ⊢
    simp only [List.filter_cons]
    by_cases hl : isLoweringName k = Bool.true
    · simp only [hl, Bool.not_true, Bool.false_eq_true, ↓reduceIte]; exact ih
    · have hlf : isLoweringName k = Bool.false := by cases h' : isLoweringName k <;> simp_all
      have hrf : PutCut.reserved k = Bool.false := by
        cases h' : PutCut.reserved k
        · rfl
        · unfold PutCut.reserved at h'
          simp only [Bool.or_eq_true, beq_iff_eq] at h'
          rcases h' with rfl | rfl <;> exact absurd hlf (by decide)
      simp only [hlf, Bool.not_false, ↓reduceIte, PutCut.clear, List.filter_cons, hrf, List.cons.injEq, true_and]
      exact ih

set_option maxHeartbeats 600000 in
/-- Step 4 of the modular K6 script: a unit-wrapped `T.put_block` (`Unroll.unit `row v [putStmt]`)
copying 8 BF16 elements (`B = 1`, `c = 8`, `n = 8`, `elems = List.range 8`) emits
`k6CopyActs src dst 8` and lands on `Unroll.unit `row v [] :: rest` with
`names = Unroll.loweringNames c.names ++ Unroll.userNames c.names`! -/
private theorem k6_putBlock_unit_follows {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {r pid ph v : Nat} {src dst : Addr} {putStmt : Statement} {args : List Argument}
    {c : Scale.Cursor} {rest : List Statement} {acts : List K6Act}
    (hag : ctx.agent = k6Thread r pid)
    (hv : v + 1 < 2^31)
    (hput : putStmt = .invoke `T.put_block args)
    (hcoords : Params.argumentsCoords args = [])
    (hplan0 : (Scale.Cursor.start (Unroll.enter (c.frame (.single default)) `row v) [] [`signal]).putDone.putBlockPlan
      (k6Thread r pid) args = .ok (⟨src, dst, 8⟩, 8))
    (hplanN : (Scale.Cursor.start (Unroll.enter
        (Expr.Frame.mk (.single default) (Unroll.loweringNames c.names ++ Unroll.userNames c.names)
          c.fixed c.floats) `row v) [] [`signal]).putDone.putBlockPlan
      (k6Thread r pid) args = .ok (⟨src, dst, 8⟩, 8))
    (hfixedRow : `row ∉ c.fixed)
    (htodo : c.todo = Unroll.unit `row v [putStmt] :: rest)
    (hpend : c.pending = none) (hterm : c.terminal = none) (hsig : c.signals = [`signal])
    (hb : K6BaseNames r pid ph c.names)
    (hnext : Follows (Unroll.programWithPutBlock ctx layout) (k6Thread r pid)
      (.ok { c with
        names := Unroll.loweringNames c.names ++ Unroll.userNames c.names,
        todo := Unroll.unit `row v [] :: rest }) acts none) :
    Follows (Unroll.programWithPutBlock ctx layout) (k6Thread r pid)
      (.ok c) (k6CopyActs src dst 8 ++ acts) none := by
  have helems : PutBlockCut.elems 1 8 8 0 = List.range 8 := by decide
  have hputSite : Scale.Cursor.site [`signal] putStmt = Bool.true := by
    rw [hput]; simp [Scale.Cursor.site, Elab.isSyncCall, syncSignature?]
  have hunitHead : Unroll.unitHead? [`signal] (Unroll.unit `row v [putStmt]) = some (`row, v, [], putStmt, []) := by
    unfold Unroll.unitHead? Unroll.unit
    have hnr : Unroll.replayable putStmt = Bool.false := by rw [hput]; rfl
    have hreb : (Macro.rebinds putStmt).isEmpty = Bool.true := by rw [hput]; simp [Macro.rebinds, hcoords]
    have hdw : List.dropWhile Unroll.replayable [putStmt] = [putStmt] := by simp [List.dropWhile, hnr]
    have htw : List.takeWhile Unroll.replayable [putStmt] = [] := by simp [List.takeWhile, hnr]
    simp only [htw, beq_self_eq_true, Bool.true_and,
      show decide (v + 1 < 2 ^ 31) = Bool.true from decide_eq_true hv]
    split
    · rename_i t S heq
      rw [hdw] at heq; cases heq
      simp [hputSite, hreb]
    · rename_i heq
      rw [hdw] at heq; cases heq
  have hunitStop : Unroll.stop [`signal] (Unroll.unit `row v [putStmt]) = Bool.true := by
    simp [Unroll.stop, hunitHead]
  have hnotFixRow : c.fixed.contains `row = Bool.false := by
    cases h : c.fixed.contains `row
    · rfl
    · exact absurd (List.contains_iff_mem.mp h) hfixedRow
  have hputNest : Macro.anyNested (Scale.Cursor.site [`signal]) putStmt = Bool.true := by
    have hinv : Macro.anyNested (Scale.Cursor.site [`signal]) (.invoke `T.put_block args) =
        Scale.Cursor.site [`signal] (.invoke `T.put_block args) := rfl
    rw [hput, hinv, ← hput]; exact hputSite
  have hcodeUnit : ∀ (cur : Scale.Cursor),
      cur.todo = Unroll.unit `row v [putStmt] :: rest → cur.signals = [`signal] →
      Macro.anyNestedList (Scale.Cursor.site cur.signals) cur.code = Bool.true := by
    intro cur hct hcs
    have hns : Scale.Cursor.site [`signal] (Unroll.unit `row v [putStmt]) = Bool.false := rfl
    rw [Scale.Cursor.code, hct, hcs, List.takeWhile, hns]
    simp only [Bool.not_false, Macro.anyNestedList, Macro.anyNested, Unroll.unit, hputNest, Bool.true_or, Bool.or_true]
  let nsN : List (Name × Expr.Scalar) := Unroll.loweringNames c.names ++ Unroll.userNames c.names
  have hbN : K6BaseNames r pid ph nsN := k6BaseNames_afterPutDone hb
  have hloN : Unroll.loweringNames nsN = Unroll.loweringNames c.names := loweringNames_append_user _ _
  have husN : Unroll.userNames nsN = Unroll.userNames c.names := userNames_append_user _ _
  have hrowLo : isLoweringName `row = Bool.false := by decide
  have hrowRes : PutCut.reserved `row = Bool.false := by decide
  have hstepUnit : ∀ (cur : Scale.Cursor) (i : Nat) (hilt : i < 8),
      cur.todo = Unroll.unit `row v [putStmt] :: rest →
      cur.pending = none → cur.terminal = none → cur.signals = [`signal] →
      cur.fixed = c.fixed → cur.floats = c.floats →
      Unroll.loweringNames (PutCut.clear cur.names) = Unroll.loweringNames c.names →
      Unroll.userNames cur.names = Unroll.userNames c.names →
      (Scale.Cursor.start (Unroll.enter (cur.frame (.single default)) `row v) [] [`signal]).putDone.putBlockPlan
        (k6Thread r pid) args = .ok (⟨src, dst, 8⟩, 8) →
      PutCut.stepOf cur.names = .ok (2 * i) →
      SyncCut.threadsOf cur.names = .ok 1 →
      (∀ (cell : MemCell) (sv : Expr.Scalar), PutCut.toScalar cell = some sv →
        let cur1 : Scale.Cursor :=
          { c with
            names := (PutCut.stepName, .integer ((2 * i + 1 : Nat) : Int)) :: (PutCut.valueName, sv) :: nsN,
            todo := Unroll.unit `row v [putStmt] :: rest }
        Follows (Unroll.programWithPutBlock ctx layout) (k6Thread r pid)
          (.ok cur1) (.putStore (PutCut.shift dst i) ::
            (((List.range 8).drop (i + 1)).flatMap (fun j =>
              [.putLoad (PutCut.shift src j), .putStore (PutCut.shift dst j)]) ++ acts)) (some cell)) →
      Follows (Unroll.programWithPutBlock ctx layout) (k6Thread r pid)
        (.ok cur) (.putLoad (PutCut.shift src i) :: .putStore (PutCut.shift dst i) ::
          (((List.range 8).drop (i + 1)).flatMap (fun j =>
            [.putLoad (PutCut.shift src j), .putStore (PutCut.shift dst j)]) ++ acts)) none := by
    intro cur i hilt hct hcp hctm hcs hcf hcfl hlo huser hplan hst hth hcont
    let f0 := cur.frame (.single default)
    let g0 := Unroll.enter f0 `row v
    let qIn := Scale.Cursor.start g0 [] [`signal]
    have hthIn : SyncCut.threadsOf qIn.names = .ok 1 := by
      simp only [qIn, g0, f0, Scale.Cursor.start, Unroll.enter, Scale.Cursor.frame,
        SyncCut.threadsOf, lookup_cons_ne (by decide : SyncCut.threadsName ≠ `row)]
      exact hth
    have hstIn : PutCut.stepOf qIn.names = .ok (2 * i) := by
      simp only [qIn, g0, f0, Scale.Cursor.start, Unroll.enter, Scale.Cursor.frame,
        PutCut.stepOf, lookup_cons_ne (by decide : PutCut.stepName ≠ `row)]
      exact hst
    have hresIn : qIn.resolveCutWithPutBlock putStmt ctx.agent layout =
        .ok (.emitGroup ⟨k6Thread r pid, .access .load (PutCut.shift src i) .plain, .noValue⟩ []
          (PutCut.loadResult (qIn.putNext putStmt (2 * i + 1)))) := by
      rw [hput, hag]
      have hplan' : qIn.putDone.putBlockPlan (Agent.thread (k6Cta r pid) 0 0) args = .ok (⟨src, dst, 8⟩, 8) := hplan
      unfold Scale.Cursor.resolveCutWithPutBlock Scale.Cursor.resolvePutBlock
      simp only [k6Thread, Bind.bind, Except.bind, Pure.pure, Except.pure, hthIn,
        show (0 : Nat) < 1 by decide, ↓reduceIte, hplan', hstIn]
      unfold PutBlockCut.step
      have helem : (PutBlockCut.elems 1 8 8 0)[(2 * i) / 2]? = some i := by
        rw [helems, show (2 * i) / 2 = i by omega, List.getElem?_range hilt]
      simp only [helem, PutBlockCut.row_args, show (2 * i) % 2 = 0 by omega, ↓reduceIte, Pure.pure, Except.pure]
    have hcutLoad : Unroll.cutInWithPutBlock ctx layout cur f0 =
        .ok (.emitGroup ⟨k6Thread r pid, .access .load (PutCut.shift src i) .plain, .noValue⟩ []
          fun vs => PutCut.loadResult (qIn.putNext putStmt (2 * i + 1)) vs >>=
            Unroll.exitAt f0 g0 `row v [] rest) := by
      unfold Unroll.cutInWithPutBlock
      have hfix0 : f0.fixed.contains `row = Bool.false := by
        change cur.fixed.contains `row = Bool.false; rw [hcf]; exact hnotFixRow
      have hnu : Unroll.unitHead? cur.signals putStmt = none := by rw [hcs, hput]; simp [Unroll.unitHead?]
      rw [Unroll.cutInWith_unit Cursor.resolveCutWithPutBlock ctx layout hctm hct
        (by rw [hcs]; exact hunitHead) hnu hfix0 rfl]
      simp only [hcs, qIn, g0, hresIn, Functor.map, Except.map]
      rfl
    have hstep := unit_stop_step hct hcp hctm (hcodeUnit cur hct hcs) (by rw [hcs]; exact hunitStop) hcutLoad
    refine .stepLoad hstep fun cell hsc => ?_
    cases hto : PutCut.toScalar cell with
    | none => rw [hto] at hsc; cases hsc
    | some sv =>
      simp only [Bind.bind, Except.bind, PutCut.loadResult, hto]
      let cq := qIn.putNext putStmt (2 * i + 1) (some sv)
      have hcqNames : cq.names = (PutCut.stepName, .integer ((2 * i + 1 : Nat) : Int)) :: (PutCut.valueName, sv) ::
          (`row, .integer v) :: PutCut.clear cur.names := by
        simp [cq, qIn, g0, f0, Scale.Cursor.putNext, PutCut.bind, Scale.Cursor.start,
          Unroll.enter, Scale.Cursor.frame, PutCut.clear, hrowRes]
      have hne : cq.names ≠ g0.names := by
        intro heq
        have hhd := congrArg List.head? heq
        rw [hcqNames] at hhd
        have hne_nm : PutCut.stepName ≠ `row := by decide
        simp [g0, Unroll.enter, hne_nm] at hhd
      have huserEq : Unroll.userNames cq.names = Unroll.userNames g0.names := by
        rw [hcqNames]
        rw [userNames_cons_lowering (by decide), userNames_cons_lowering (by decide)]
        simp only [g0, Unroll.enter, f0, Scale.Cursor.frame, Unroll.userNames, List.filter_cons,
          hrowLo, Bool.not_false, ↓reduceIte]
        exact congrArg _ (userNames_clear cur.names)
      have hloCq : Unroll.loweringNames cq.names =
          (PutCut.stepName, .integer ((2 * i + 1 : Nat) : Int)) :: (PutCut.valueName, sv) :: Unroll.loweringNames c.names := by
        rw [hcqNames]
        rw [loweringNames_cons_lowering (by decide), loweringNames_cons_lowering (by decide),
          loweringNames_cons_user hrowLo, hlo]
      have hnonreg : (Unroll.loweringNames cq.names).all (fun p => Unroll.isNonRegion p.2) = Bool.true := by
        rw [hloCq]
        simp only [List.all_cons, isNonRegion_of_toScalar hto, Bool.true_and]
        exact hb.nonreg
      have hexit := exitAt_lowering (f := f0) (g := g0) (i := `row) (v := v) (Rb := []) (ss := rest) (c := cq)
        rfl rfl hne huserEq hnonreg
      rw [hexit]
      have hcurEq : { Unroll.exitTo f0 `row v rest cq with
          names := Unroll.loweringNames cq.names ++ Unroll.userNames f0.names,
          todo := Unroll.unit `row v ([] ++ cq.todo) :: rest } =
          { c with
            names := (PutCut.stepName, .integer ((2 * i + 1 : Nat) : Int)) :: (PutCut.valueName, sv) :: nsN,
            todo := Unroll.unit `row v [putStmt] :: rest } := by
        have hnm : Unroll.loweringNames cq.names ++ Unroll.userNames f0.names =
            (PutCut.stepName, .integer ((2 * i + 1 : Nat) : Int)) :: (PutCut.valueName, sv) :: nsN := by
          rw [hloCq]; change _ ++ Unroll.userNames cur.names = _; rw [huser]; rfl
        rw [hnm]
        cases c
        simp only [Unroll.exitTo, f0, Scale.Cursor.frame, cq, qIn, Scale.Cursor.putNext,
          Scale.Cursor.start, List.nil_append] at hpend hterm hsig hcf hcfl ⊢
        subst hpend; subst hterm; subst hsig; subst hcf; subst hcfl; rfl
      rw [hcurEq]
      exact hcont cell sv hto
  have hstore : ∀ (rem i : Nat), 0 < rem → i + rem = 8 →
      ∀ (cur : Scale.Cursor),
        cur.todo = Unroll.unit `row v [putStmt] :: rest →
        cur.pending = none → cur.terminal = none → cur.signals = [`signal] →
        cur.fixed = c.fixed → cur.floats = c.floats →
        Unroll.loweringNames (PutCut.clear cur.names) = Unroll.loweringNames c.names →
        Unroll.userNames cur.names = Unroll.userNames c.names →
        (Scale.Cursor.start (Unroll.enter (cur.frame (.single default)) `row v) [] [`signal]).putDone.putBlockPlan
          (k6Thread r pid) args = .ok (⟨src, dst, 8⟩, 8) →
        PutCut.stepOf cur.names = .ok (2 * i) →
        SyncCut.threadsOf cur.names = .ok 1 →
        Follows (Unroll.programWithPutBlock ctx layout) (k6Thread r pid)
          (.ok cur) (((List.range 8).drop i).flatMap (fun j =>
            [.putLoad (PutCut.shift src j), .putStore (PutCut.shift dst j)]) ++ acts) none := by
    intro rem
    induction rem with
    | zero => intro i hpos _; omega
    | succ rem ih =>
      intro i _ hi cur hct hcp hctm hcs hcf hcfl hlo huser hplan hst hth
      have hilt : i < 8 := by omega
      have hdrop : (List.range 8).drop i = i :: (List.range 8).drop (i + 1) := by
        rw [List.drop_eq_getElem_cons (by simp; omega)]; simp [List.getElem_range]
      simp only [hdrop, List.flatMap_cons, List.cons_append, List.nil_append]
      refine hstepUnit cur i hilt hct hcp hctm hcs hcf hcfl hlo huser hplan hst hth fun cell sv hto => ?_
      let cur1 : Scale.Cursor :=
        { c with
          names := (PutCut.stepName, .integer ((2 * i + 1 : Nat) : Int)) :: (PutCut.valueName, sv) :: nsN,
          todo := Unroll.unit `row v [putStmt] :: rest }
      let f1 := cur1.frame (.single default)
      let g1 := Unroll.enter f1 `row v
      let q1 := Scale.Cursor.start g1 [] [`signal]
      have hq1Done : q1.putDone = (Scale.Cursor.start (Unroll.enter
          (Expr.Frame.mk (.single default) nsN c.fixed c.floats) `row v) [] [`signal]).putDone := by
        have hcl1 : PutCut.clear ((`row, .integer v) :: (PutCut.stepName, .integer ((2 * i + 1 : Nat) : Int)) :: (PutCut.valueName, sv) :: nsN) =
            (`row, .integer v) :: nsN := by
          simp only [PutCut.clear, List.filter_cons, hrowRes,
            show PutCut.reserved PutCut.stepName = Bool.true by decide,
            show PutCut.reserved PutCut.valueName = Bool.true by decide,
            Bool.not_true, Bool.not_false, Bool.false_eq_true, ↓reduceIte]
          exact congrArg _ hbN.clean
        have hclN : PutCut.clear ((`row, .integer v) :: nsN) = (`row, .integer v) :: nsN := by
          simp only [PutCut.clear, List.filter_cons, hrowRes, Bool.not_false, ↓reduceIte]
          exact congrArg _ hbN.clean
        simp only [q1, g1, f1, cur1, Scale.Cursor.putDone, Scale.Cursor.start, Unroll.enter,
          Scale.Cursor.frame, hcl1, hclN]
      have hth1 : SyncCut.threadsOf q1.names = .ok 1 := by
        simp only [q1, g1, f1, cur1, Scale.Cursor.start, Unroll.enter, Scale.Cursor.frame,
          SyncCut.threadsOf, lookup_cons_ne (by decide : SyncCut.threadsName ≠ `row),
          lookup_cons_ne (by decide : SyncCut.threadsName ≠ PutCut.stepName),
          lookup_cons_ne (by decide : SyncCut.threadsName ≠ PutCut.valueName)]
        exact hbN.threads
      have hst1 : PutCut.stepOf q1.names = .ok (2 * i + 1) := by
        have hq1n : q1.names = (`row, .integer v) :: (PutCut.stepName, .integer ((2 * i + 1 : Nat) : Int)) ::
            (PutCut.valueName, sv) :: nsN := rfl
        rw [hq1n, PutCut.stepOf, lookup_cons_ne (by decide : PutCut.stepName ≠ `row)]
        have hge : (0 : Int) ≤ 2 * (i : Int) + 1 := by omega
        have htn : (2 * (i : Int) + 1).toNat = 2 * i + 1 := by omega
        simp [List.lookup, hge, htn]
      have hval1 : q1.names.lookup PutCut.valueName = some sv := by
        have hq1n : q1.names = (`row, .integer v) :: (PutCut.stepName, .integer ((2 * i + 1 : Nat) : Int)) ::
            (PutCut.valueName, sv) :: nsN := rfl
        rw [hq1n, lookup_cons_ne (by decide : PutCut.valueName ≠ `row),
          lookup_cons_ne (by decide : PutCut.valueName ≠ PutCut.stepName)]
        simp [List.lookup]
      have hofSc : PutCut.ofScalar sv = some cell := by
        obtain ⟨d, x⟩ := cell
        cases d <;> simp only [PutCut.toScalar, Option.some.injEq, reduceCtorEq] at hto <;> (subst hto; rfl)
      have hres1 : q1.resolveCutWithPutBlock putStmt ctx.agent layout =
          .ok (.emitGroup ⟨k6Thread r pid, .access .store (PutCut.shift dst i) .plain, .store cell⟩ []
            fun _ => .ok (if (2 * i + 1) / 2 + 1 < (PutBlockCut.elems 1 8 8 0).length
              then q1.putNext putStmt (2 * i + 1 + 1) none else q1.putDone)) := by
        rw [hput, hag]
        have hplanN' : q1.putDone.putBlockPlan (Agent.thread (k6Cta r pid) 0 0) args = .ok (⟨src, dst, 8⟩, 8) := by
          rw [hq1Done]; exact hplanN
        unfold Scale.Cursor.resolveCutWithPutBlock Scale.Cursor.resolvePutBlock
        simp only [k6Thread, Bind.bind, Except.bind, Pure.pure, Except.pure, hth1,
          show (0 : Nat) < 1 by decide, ↓reduceIte, hplanN', hst1]
        unfold PutBlockCut.step
        have helem : (PutBlockCut.elems 1 8 8 0)[(2 * i + 1) / 2]? = some i := by
          rw [helems, show (2 * i + 1) / 2 = i by omega, List.getElem?_range hilt]
        simp only [helem, PutBlockCut.row_args, show ¬ ((2 * i + 1) % 2 = 0) by omega, ↓reduceIte,
          hval1, hofSc, Pure.pure, Except.pure]
      have hcutStore : Unroll.cutInWithPutBlock ctx layout cur1 f1 =
          .ok (.emitGroup ⟨k6Thread r pid, .access .store (PutCut.shift dst i) .plain, .store cell⟩ []
            fun _ => (if (2 * i + 1) / 2 + 1 < (PutBlockCut.elems 1 8 8 0).length
              then q1.putNext putStmt (2 * i + 1 + 1) none else q1.putDone) |>
              Unroll.exitAt f1 g1 `row v [] rest) := by
        unfold Unroll.cutInWithPutBlock
        have hfix1 : f1.fixed.contains `row = Bool.false := hnotFixRow
        have hnu : Unroll.unitHead? cur1.signals putStmt = none := by simp [cur1, hsig, hput, Unroll.unitHead?]
        have hcur1Term : cur1.terminal = none := hterm
        have hcur1Todo : cur1.todo = Unroll.unit `row v [putStmt] :: rest := rfl
        have hcur1UH : Unroll.unitHead? cur1.signals (Unroll.unit `row v [putStmt]) = some (`row, v, [], putStmt, []) := by
          change Unroll.unitHead? c.signals _ = _; rw [hsig]; exact hunitHead
        rw [Unroll.cutInWith_unit Cursor.resolveCutWithPutBlock ctx layout hcur1Term hcur1Todo
          hcur1UH hnu hfix1 rfl]
        simp only [cur1, hsig, q1, g1, hres1, Functor.map, Except.map]
        rfl
      have hstep1 := unit_stop_step (p := cur1) rfl hpend hterm (hcodeUnit cur1 rfl hsig)
        (by simp [cur1, hsig, hunitStop]) hcutStore
      refine .stepNonLoad ⟨cell, rfl, rfl, rfl⟩ (fun _ h => by cases h) hstep1 fun _ => ?_
      have hlen : (PutBlockCut.elems 1 8 8 0).length = 8 := by rw [helems, List.length_range]
      have hdiv : (2 * i + 1) / 2 + 1 = i + 1 := by omega
      rw [hlen, hdiv]
      have hcl1 : PutCut.clear q1.names = (`row, .integer v) :: nsN := by
        simp only [q1, g1, f1, cur1, Scale.Cursor.start, Unroll.enter, Scale.Cursor.frame, PutCut.clear,
          List.filter_cons, hrowRes, show PutCut.reserved PutCut.stepName = Bool.true by decide,
          show PutCut.reserved PutCut.valueName = Bool.true by decide,
          Bool.not_true, Bool.not_false, Bool.false_eq_true, ↓reduceIte]
        exact congrArg _ hbN.clean
      cases rem with
      | zero =>
        have hnotlt : ¬ (i + 1 < 8) := by omega
        have hdrop0 : (List.range 8).drop (i + 1) = [] := by rw [List.drop_eq_nil_iff]; simp; omega
        rw [if_neg hnotlt, hdrop0, List.flatMap_nil, List.nil_append]
        have hne1 : q1.putDone.names ≠ g1.names := by
          intro heq
          have hlenEq := congrArg List.length heq
          simp only [Scale.Cursor.putDone, hcl1, g1, f1, cur1, Unroll.enter, Scale.Cursor.frame,
            List.length_cons] at hlenEq
          omega
        have hus1 : Unroll.userNames q1.putDone.names = Unroll.userNames g1.names := by
          simp only [Scale.Cursor.putDone, hcl1, g1, f1, cur1, Unroll.enter, Scale.Cursor.frame,
            Unroll.userNames, List.filter_cons, hrowLo, Bool.not_false, ↓reduceIte,
            show isLoweringName PutCut.stepName = Bool.true by decide,
            show isLoweringName PutCut.valueName = Bool.true by decide,
            Bool.not_true, Bool.false_eq_true]
        have hlo1 : Unroll.loweringNames q1.putDone.names = Unroll.loweringNames c.names := by
          simp only [Scale.Cursor.putDone, hcl1, loweringNames_cons_user hrowLo, hloN]
        have hnr1 : (Unroll.loweringNames q1.putDone.names).all (fun p => Unroll.isNonRegion p.2) = Bool.true := by
          rw [hlo1]; exact hb.nonreg
        rw [exitAt_lowering rfl rfl hne1 hus1 hnr1]
        have hfinEq : { Unroll.exitTo f1 `row v rest q1.putDone with
            names := Unroll.loweringNames q1.putDone.names ++ Unroll.userNames f1.names,
            todo := Unroll.unit `row v ([] ++ q1.putDone.todo) :: rest } =
            { c with names := nsN, todo := Unroll.unit `row v [] :: rest } := by
          have hnm : Unroll.loweringNames q1.putDone.names ++ Unroll.userNames f1.names = nsN := by
            rw [hlo1]
            change _ ++ Unroll.userNames ((PutCut.stepName, _) :: (PutCut.valueName, _) :: nsN) = nsN
            rw [userNames_cons_lowering (by decide), userNames_cons_lowering (by decide), husN]
          rw [hnm]
          cases c
          simp only [Unroll.exitTo, f1, cur1, q1, Scale.Cursor.putDone, Scale.Cursor.start,
            Scale.Cursor.frame, List.nil_append] at hpend hterm hsig ⊢
          subst hpend; subst hterm; subst hsig; rfl
        rw [hfinEq]; exact hnext
      | succ rem' =>
        have hlt' : i + 1 < 8 := by omega
        rw [if_pos hlt']
        let cq2 := q1.putNext putStmt (2 * i + 1 + 1) none
        have hcq2Names : cq2.names = (PutCut.stepName, .integer ((2 * i + 1 + 1 : Nat) : Int)) :: (`row, .integer v) :: nsN := by
          simp [cq2, Scale.Cursor.putNext, PutCut.bind, hcl1]
        have hne2 : cq2.names ≠ g1.names := by
          intro heq
          have hhd := congrArg List.head? heq
          rw [hcq2Names] at hhd
          have hne_nm : PutCut.stepName ≠ `row := by decide
          simp [g1, Unroll.enter, hne_nm] at hhd
        have hus2 : Unroll.userNames cq2.names = Unroll.userNames g1.names := by
          rw [hcq2Names]
          simp only [g1, f1, cur1, Unroll.enter, Scale.Cursor.frame,
            Unroll.userNames, List.filter_cons, hrowLo, Bool.not_false, ↓reduceIte,
            show isLoweringName PutCut.stepName = Bool.true by decide,
            show isLoweringName PutCut.valueName = Bool.true by decide,
            Bool.not_true, Bool.false_eq_true]
        have hlo2 : Unroll.loweringNames cq2.names =
            (PutCut.stepName, .integer ((2 * i + 1 + 1 : Nat) : Int)) :: Unroll.loweringNames c.names := by
          rw [hcq2Names, loweringNames_cons_lowering (by decide), loweringNames_cons_user hrowLo, hloN]
        have hnr2 : (Unroll.loweringNames cq2.names).all (fun p => Unroll.isNonRegion p.2) = Bool.true := by
          rw [hlo2]
          simp only [List.all_cons, Unroll.isNonRegion, Bool.true_and]
          exact hb.nonreg
        rw [exitAt_lowering rfl rfl hne2 hus2 hnr2]
        let cur2 : Scale.Cursor :=
          { Unroll.exitTo f1 `row v rest cq2 with
            names := Unroll.loweringNames cq2.names ++ Unroll.userNames f1.names,
            todo := Unroll.unit `row v ([] ++ cq2.todo) :: rest }
        have hcur2Names : cur2.names = (PutCut.stepName, .integer ((2 * i + 1 + 1 : Nat) : Int)) :: nsN := by
          simp only [cur2, hlo2, f1, cur1, Scale.Cursor.frame,
            userNames_cons_lowering (by decide : isLoweringName PutCut.stepName = Bool.true),
            userNames_cons_lowering (by decide : isLoweringName PutCut.valueName = Bool.true),
            husN, List.cons_append, nsN]
        have hcur2Cl : PutCut.clear cur2.names = nsN := by
          rw [hcur2Names]
          simp only [PutCut.clear, List.filter_cons,
            show PutCut.reserved PutCut.stepName = Bool.true by decide,
            Bool.not_true, Bool.false_eq_true, ↓reduceIte]
          exact hbN.clean
        refine ih (i + 1) (by omega) (by omega) cur2 rfl rfl rfl rfl rfl rfl
          (by rw [hcur2Cl]; exact hloN)
          (by rw [hcur2Names, userNames_cons_lowering (by decide), husN]) ?_ ?_ ?_
        · have hpd : (Scale.Cursor.start (Unroll.enter (cur2.frame (.single default)) `row v) [] [`signal]).putDone =
              (Scale.Cursor.start (Unroll.enter
                (Expr.Frame.mk (.single default) nsN c.fixed c.floats) `row v) [] [`signal]).putDone := by
            have hcl2 : PutCut.clear ((`row, .integer v) :: cur2.names) = (`row, .integer v) :: nsN := by
              simp only [PutCut.clear, List.filter_cons, hrowRes, Bool.not_false, ↓reduceIte]
              exact congrArg _ hcur2Cl
            have hclN : PutCut.clear ((`row, .integer v) :: nsN) = (`row, .integer v) :: nsN := by
              simp only [PutCut.clear, List.filter_cons, hrowRes, Bool.not_false, ↓reduceIte]
              exact congrArg _ hbN.clean
            change Scale.Cursor.mk (PutCut.clear ((`row, .integer v) :: cur2.names)) (`row :: cur2.fixed) cur2.floats [] [`signal] none none =
              Scale.Cursor.mk (PutCut.clear ((`row, .integer v) :: nsN)) (`row :: c.fixed) c.floats [] [`signal] none none
            rw [hcl2, hclN]; rfl
          rw [hpd]; exact hplanN
        · rw [hcur2Names]
          have hge : (0 : Int) ≤ ((2 * i + 1 + 1 : Nat) : Int) := by omega
          simp only [PutCut.stepOf, List.lookup, beq_self_eq_true, hge, ↓reduceIte, Int.toNat_natCast]
          exact congrArg Except.ok (by omega)
        · rw [hcur2Names]; simp only [SyncCut.threadsOf,
            lookup_cons_ne (by decide : SyncCut.threadsName ≠ PutCut.stepName)]; exact hbN.threads
  have hst0 : PutCut.stepOf c.names = .ok 0 := by
    have hnone : c.names.lookup PutCut.stepName = none := by
      have h : ∀ l, PutCut.clear l = l → l.lookup PutCut.stepName = none := by
        intro l hl
        induction l with
        | nil => rfl
        | cons kv tl ihtl =>
          rcases kv with ⟨k, val⟩
          by_cases hr : PutCut.reserved k = Bool.true
          · simp only [PutCut.clear, List.filter_cons, hr, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hl
            have hlen := congrArg List.length hl
            have hle : (List.filter (fun p => !PutCut.reserved p.1) tl).length ≤ tl.length := List.length_filter_le ..
            simp at hlen; omega
          · have hrf : PutCut.reserved k = Bool.false := by cases h' : PutCut.reserved k <;> simp_all
            have hne : PutCut.stepName ≠ k := fun heq => by subst heq; revert hrf; decide
            simp only [PutCut.clear, List.filter_cons, hrf, Bool.not_false, ↓reduceIte, List.cons.injEq] at hl
            simp only [List.lookup, beq_false_of_ne hne]; exact ihtl hl.2
      exact h c.names hb.clean
    simp [PutCut.stepOf, hnone]
  simpa [k6CopyActs] using hstore 8 0 (by omega) rfl c htodo hpend hterm hsig rfl rfl
    (by rw [hb.clean]) rfl hplan0 hst0 hb.threads

/-! ### Section 3D: Pure-Prefix Skipping, Dynamic Loop, and Full Dispatch / Combine Tails -/

/-- `Unroll.cutInWith` depends on its cursor argument only through `terminal`, `todo`, and `signals`
(all lexical bindings come from the frame `f`). -/
private theorem cutInWith_cursor_irrel (res : Scale.CutResolver) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p q : Scale.Cursor) (f : Expr.Frame)
    (hterm : p.terminal = q.terminal) (htodo : p.todo = q.todo) (hsig : p.signals = q.signals) :
    Unroll.cutInWith res ctx layout p f = Unroll.cutInWith res ctx layout q f := by
  cases p with | mk pn pf pfl pt psig ppend pterm =>
  cases q with | mk qn qf qfl qt qsig qpend qterm =>
  simp only at hterm htodo hsig
  subst hterm; subst htodo; subst hsig
  rw [Unroll.cutInWith, Unroll.cutInWith]
  cases pterm with
  | some term => rfl
  | none =>
    cases pt with
    | nil => rfl
    | cons s ss =>
      dsimp only
      cases Unroll.unitHead? psig s <;> rfl

private theorem pureWalk_flatWith {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {c : Scale.Cursor} (hpend : c.pending = none)
    (hnf : Macro.anyNestedList (Scale.Cursor.site c.signals) c.code = Bool.false)
    (hpfx : PureFx (stmtsFx ctx c.code)) :
    PureWalk (Nested.flatWith Cursor.resolveCutWithPutBlock ctx layout c) := by
  have hfx : PureFx (c.checkedEffectWith Cursor.resolveCutWithPutBlock ctx layout) := by
    unfold Scale.Cursor.checkedEffectWith Scale.Cursor.effect Scale.Cursor.localPrefix
    rw [hnf, hpend]
    simp only [Bool.false_eq_true, ↓reduceIte]
    refine pureFx_seq (pureFx_seq pureFx_ok hpfx) ?_
    exact pureFx_cond (fun _ => rfl) (Scale.Cursor.cutAfterWith_memory _ _ _ _) (fun _ => pureFx_ok)
  intro f σ
  obtain ⟨hr, hw, hrun⟩ := hfx f σ
  refine ⟨hr, hw, fun g r hg => ?_⟩
  simp only [Nested.flatWith, Functor.map, Except.map] at hg ⊢
  cases h1 : (c.checkedEffectWith Cursor.resolveCutWithPutBlock ctx layout).run f with
  | error _ => rw [h1] at hg; cases hg
  | ok g1 =>
    rw [h1] at hg; cases hg
    obtain ⟨hm1, h1'⟩ := hrun g h1
    rw [h1']; exact ⟨hm1, rfl⟩

/-- If a cursor `c` walks a pure prefix (zero reads, zero writes) to a stop `s :: ss` with frame `f'`,
then `c` and `c' := { c with names := f'.names, fixed := f'.fixed, floats := f'.floats, todo := s :: ss }`
have identical segment semantics and `next` transition; thus `Follows ... c' → Follows ... c`! -/
private theorem follows_of_pure_prefix {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {a : Agent} {c : Scale.Cursor} {f' : Expr.Frame} {s : Statement} {ss : List Statement}
    {acts : List K6Act} {pend : Option MemCell}
    (halloc : ctx.allocs = [])
    (hpend : c.pending = none) (_hterm : c.terminal = none)
    (hpure : pureStmts c.signals c.todo = Bool.true)
    (hnoStop : Macro.anyNestedList (Scale.Cursor.site c.signals) c.code = Bool.false →
      Macro.anyNestedList (Unroll.stop c.signals) c.code = Bool.false)
    (hstop : Unroll.stop c.signals s = Bool.true)
    (hsKind : Scale.Cursor.site c.signals s = Bool.true ∨
      Macro.anyNestedList (Scale.Cursor.site c.signals)
        ({ c with names := f'.names, fixed := f'.fixed, floats := f'.floats, todo := s :: ss } : Scale.Cursor).code = Bool.true)
    (hrun : (Unroll.walkWithPutBlock ctx layout c).run (c.frame (.single default)) = .ok (f', s :: ss))
    (hnext : Follows (Unroll.programWithPutBlock ctx layout) a
      (.ok { c with names := f'.names, fixed := f'.fixed, floats := f'.floats, todo := s :: ss }) acts pend) :
    Follows (Unroll.programWithPutBlock ctx layout) a (.ok c) acts pend := by
  let c' : Scale.Cursor := { c with names := f'.names, fixed := f'.fixed, floats := f'.floats, todo := s :: ss }
  have hpureCode : pureStmts c.signals c.code = Bool.true := by
    have htw : ∀ l : List Statement, pureStmts c.signals l = Bool.true →
        pureStmts c.signals (l.takeWhile (fun x => !Scale.Cursor.site c.signals x)) = Bool.true := by
      intro l hl
      induction l with
      | nil => rfl
      | cons hd tl ih =>
        simp only [pureStmts, Bool.and_eq_true] at hl
        simp only [List.takeWhile]
        cases hs : Scale.Cursor.site c.signals hd
        · simp only [Bool.not_false, pureStmts, hl.1, Bool.true_and]; exact ih hl.2
        · rfl
    exact htw c.todo hpure
  have hwalkC : ∀ σ,
      (Unroll.walkWithPutBlock ctx layout c).run (c.frame σ) = .ok (c'.frame σ, s :: ss) ∧
      (Unroll.walkWithPutBlock ctx layout c).reads (c.frame σ) = ∅ ∧
      (Unroll.walkWithPutBlock ctx layout c).writes (c.frame σ) = ∅ := by
    intro σ
    have hpw : PureWalk (Unroll.walkWithPutBlock ctx layout c) := by
      unfold Unroll.walkWithPutBlock Unroll.walkWith
      by_cases hnest : Macro.anyNestedList (Scale.Cursor.site c.signals) c.code = Bool.true
      · rw [if_pos hnest]
        simp only [hpend, LocalWord.writeback]
        refine pureWalk_seq (fun _ _ => ⟨rfl, rfl, fun _ h => by cases h; exact ⟨rfl, rfl⟩⟩) ?_
        refine pureWalk_walkL (fun r f τ => by
            unfold Unroll.checkWith; congr 1
            exact Unroll.cutInWith_memory Cursor.resolveCutWithPutBlock ctx layout (Nested.resume c r) f τ)
          halloc c.todo [] _ hpure (pureWalk_leaf fun f τ => by
            unfold Unroll.checkWith; congr 1
            exact Unroll.cutInWith_memory Cursor.resolveCutWithPutBlock ctx layout (Nested.resume c []) f τ)
      · rw [if_neg hnest]
        have hnf : Macro.anyNestedList (Scale.Cursor.site c.signals) c.code = Bool.false :=
          Bool.eq_false_iff.mpr hnest
        exact pureWalk_flatWith hpend hnf ((pureFx_stmt_and_stmts halloc).2 c.code (hnoStop hnf) hpureCode)
    have h0 := hpw (c.frame (.single default)) σ
    obtain ⟨_, _, hrunσ⟩ := h0
    obtain ⟨hmemEq, hσ⟩ := hrunσ f' (s :: ss) hrun
    have hfr : { c.frame (.single default) with memory := σ } = c.frame σ := rfl
    rw [hfr] at hσ
    have h0σ := hpw (c.frame σ) σ
    exact ⟨hσ, h0σ.1, h0σ.2.1⟩
  have hsegC' : ∀ σ, ((Unroll.programWithPutBlock ctx layout).segment (.ok c')).run σ = some σ := by
    cases hnext with
    | finish h => intro σ; exact (h σ).1
    | stepNonLoad _ _ h _ => intro σ; exact (h σ).1
    | stepLoad h _ => intro σ; exact (h σ).1
  have hwalkC' : ∀ σ, (Unroll.walkWithPutBlock ctx layout c').run (c'.frame σ) = .ok (c'.frame σ, s :: ss) := by
    intro σ
    rcases hsKind with hsite | hnest'
    · have hcode' : c'.code = [] := by simp [c', Scale.Cursor.code, hsite]
      have hrest' : c'.rest = s :: ss := by simp [c', Scale.Cursor.rest, hsite]
      have hnf : Macro.anyNestedList (Scale.Cursor.site c'.signals) c'.code = Bool.false := by rw [hcode']; rfl
      have hseg := hsegC' σ
      have hc'p : c'.pending = none := hpend
      cases hcut : c'.cutAfterWith Cursor.resolveCutWithPutBlock ctx layout (c'.frame σ) with
      | ok nx =>
        unfold Unroll.walkWithPutBlock Unroll.walkWith
        rw [if_neg (by simp [hnf])]
        unfold Nested.flatWith Scale.Cursor.checkedEffectWith Scale.Cursor.effect Scale.Cursor.localPrefix
        rw [hnf, hc'p, hcode', hrest']
        simp [LocalWord.writeback, stmtsFx, Fx.seq, Fx.cond, Fx.ok, Bind.bind, Except.bind,
          Functor.map, Except.map, hcut]
      | error e =>
        exfalso
        have hbad : (Unroll.walkWithPutBlock ctx layout c').run (c'.frame σ) = .error e := by
          unfold Unroll.walkWithPutBlock Unroll.walkWith
          rw [if_neg (by simp [hnf])]
          unfold Nested.flatWith Scale.Cursor.checkedEffectWith Scale.Cursor.effect Scale.Cursor.localPrefix
          rw [hnf, hc'p, hcode', hrest']
          simp [LocalWord.writeback, stmtsFx, Fx.seq, Fx.cond, Fx.ok, Bind.bind, Except.bind,
            Functor.map, Except.map, hcut]
        change (Prod.fst <$> (Unroll.walkWithPutBlock ctx layout c').run (c'.frame σ)).toOption.map (·.memory) = some σ at hseg
        rw [hbad] at hseg; cases hseg
    · have hseg := hsegC' σ
      unfold Unroll.walkWithPutBlock Unroll.walkWith
      rw [if_pos hnest']
      have hc'p : c'.pending = none := hpend
      have hc't : c'.todo = s :: ss := rfl
      simp only [hc'p, hc't, LocalWord.writeback, Walk.seq, Fx.ok, Bind.bind, Except.bind, Unroll.walkL]
      rw [Unroll.walkS.eq_def]
      have hcheck : Unroll.checkWith Cursor.resolveCutWithPutBlock ctx layout c' (s :: ss) (c'.frame σ) = .ok () := by
        cases hch : Unroll.checkWith Cursor.resolveCutWithPutBlock ctx layout c' (s :: ss) (c'.frame σ) with
        | ok u => cases u; rfl
        | error e =>
          have hbad : (Unroll.walkWithPutBlock ctx layout c').run (c'.frame σ) = .error e := by
            unfold Unroll.walkWithPutBlock Unroll.walkWith
            rw [if_pos hnest']
            simp only [hc'p, hc't, LocalWord.writeback, Walk.seq, Fx.ok, Bind.bind, Except.bind, Unroll.walkL]
            rw [Unroll.walkS.eq_def]
            cases s <;> simp [Unroll.plain, c', hstop, Walk.leaf, hch]
          change (Prod.fst <$> (Unroll.walkWithPutBlock ctx layout c').run (c'.frame σ)).toOption.map (·.memory) = some σ at hseg
          rw [hbad] at hseg; cases hseg
      cases s <;> simp [Unroll.plain, c', hstop, Walk.leaf, hcheck]
  have hEq : ∀ σ,
      ((Unroll.programWithPutBlock ctx layout).segment (.ok c)).run σ = some σ ∧
      ((Unroll.programWithPutBlock ctx layout).segment (.ok c)).reads σ = ∅ ∧
      ((Unroll.programWithPutBlock ctx layout).segment (.ok c)).writes σ = ∅ ∧
      (Unroll.programWithPutBlock ctx layout).next (.ok c) σ =
        (Unroll.programWithPutBlock ctx layout).next (.ok c') σ := by
    intro σ
    obtain ⟨hrc, hrd, hwr⟩ := hwalkC σ
    refine ⟨?_, hrd, hwr, ?_⟩
    · change (Prod.fst <$> (Unroll.walkWithPutBlock ctx layout c).run (c.frame σ)).toOption.map (·.memory) = some σ
      rw [hrc]; rfl
    · change ((Unroll.walkWithPutBlock ctx layout c).run (c.frame σ) >>= fun fr =>
          Unroll.cutInWithPutBlock ctx layout (Nested.resume c fr.2) fr.1).toOption.getD .finish =
        ((Unroll.walkWithPutBlock ctx layout c').run (c'.frame σ) >>= fun fr =>
          Unroll.cutInWithPutBlock ctx layout (Nested.resume c' fr.2) fr.1).toOption.getD .finish
      rw [hrc, hwalkC' σ]
      change (Unroll.cutInWithPutBlock ctx layout (Nested.resume c (s :: ss)) (c'.frame σ)).toOption.getD .finish =
        (Unroll.cutInWithPutBlock ctx layout (Nested.resume c' (s :: ss)) (c'.frame σ)).toOption.getD .finish
      unfold Unroll.cutInWithPutBlock
      exact congrArg (fun x => x.toOption.getD .finish)
        (cutInWith_cursor_irrel Cursor.resolveCutWithPutBlock ctx layout
          (Nested.resume c (s :: ss)) (Nested.resume c' (s :: ss)) (c'.frame σ) rfl rfl rfl)
  cases hnext with
  | finish h =>
    refine .finish fun σ => ?_
    obtain ⟨h1, h2, h3, h4⟩ := hEq σ
    exact ⟨h1, h2, h3, h4.trans (h σ).2.2.2⟩
  | stepNonLoad hm hnl h hk =>
    refine .stepNonLoad hm hnl (fun σ => ?_) hk
    obtain ⟨h1, h2, h3, h4⟩ := hEq σ
    exact ⟨h1, h2, h3, h4.trans (h σ).2.2.2⟩
  | stepLoad h hk =>
    refine .stepLoad (fun σ => ?_) hk
    obtain ⟨h1, h2, h3, h4⟩ := hEq σ
    exact ⟨h1, h2, h3, h4.trans (h σ).2.2.2⟩

/-- Bridge from Segment 1's memory-reading/writing walk (`c0` to first stop `c1`) into `InitFollows`
using `Follows` on `c1`! -/
private theorem initFollows_of_segment1 {P : DistState → Prop} {rds : Set Addr} {wrs : List (Addr × MemCell)}
    {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {a : Agent} {c0 c1 : Scale.Cursor} {s : Statement} {ss : List Statement}
    {acts : List K6Act}
    (hpend1 : c1.pending = none) (hterm0 : c0.terminal = none) (hterm1 : c1.terminal = none)
    (hsigEq : c0.signals = c1.signals) (htodo1 : c1.todo = s :: ss)
    (hstop : Unroll.stop c1.signals s = Bool.true)
    (hsKind : Scale.Cursor.site c1.signals s = Bool.true ∨
      Macro.anyNestedList (Scale.Cursor.site c1.signals) c1.code = Bool.true)
    (hseg1 : ∀ σ, P σ →
      (Unroll.walkWithPutBlock ctx layout c0).run (c0.frame σ) =
        .ok ({ c1.frame σ with memory := applyCells wrs σ }, s :: ss) ∧
      (Unroll.walkWithPutBlock ctx layout c0).reads (c0.frame σ) ⊆ rds ∧
      (∀ p, p ∈ (Unroll.walkWithPutBlock ctx layout c0).writes (c0.frame σ) ↔ p ∈ wrs.map Prod.fst))
    (hnext : Follows (Unroll.programWithPutBlock ctx layout) a (.ok c1) acts none)
    (hne : acts ≠ []) :
    InitFollows P rds wrs (Unroll.programWithPutBlock ctx layout) a (.ok c0) acts := by
  have hsegC1 : ∀ σ, ((Unroll.programWithPutBlock ctx layout).segment (.ok c1)).run σ = some σ := by
    cases hnext with
    | finish h => intro σ; exact (h σ).1
    | stepNonLoad _ _ h _ => intro σ; exact (h σ).1
    | stepLoad h _ => intro σ; exact (h σ).1
  have hwalkC1 : ∀ σ, (Unroll.walkWithPutBlock ctx layout c1).run (c1.frame σ) = .ok (c1.frame σ, s :: ss) := by
    intro σ
    rcases hsKind with hsite | hnest1
    · have hcode1 : c1.code = [] := by simp [Scale.Cursor.code, htodo1, hsite]
      have hrest1 : c1.rest = s :: ss := by simp [Scale.Cursor.rest, htodo1, hsite]
      have hnf : Macro.anyNestedList (Scale.Cursor.site c1.signals) c1.code = Bool.false := by rw [hcode1]; rfl
      have hseg := hsegC1 σ
      cases hcut : c1.cutAfterWith Cursor.resolveCutWithPutBlock ctx layout (c1.frame σ) with
      | ok nx =>
        unfold Unroll.walkWithPutBlock Unroll.walkWith
        rw [if_neg (by simp [hnf])]
        unfold Nested.flatWith Scale.Cursor.checkedEffectWith Scale.Cursor.effect Scale.Cursor.localPrefix
        rw [hnf, hpend1, hcode1, hrest1]
        simp [LocalWord.writeback, stmtsFx, Fx.seq, Fx.cond, Fx.ok, Bind.bind, Except.bind,
          Functor.map, Except.map, hcut]
      | error e =>
        exfalso
        have hbad : (Unroll.walkWithPutBlock ctx layout c1).run (c1.frame σ) = .error e := by
          unfold Unroll.walkWithPutBlock Unroll.walkWith
          rw [if_neg (by simp [hnf])]
          unfold Nested.flatWith Scale.Cursor.checkedEffectWith Scale.Cursor.effect Scale.Cursor.localPrefix
          rw [hnf, hpend1, hcode1, hrest1]
          simp [LocalWord.writeback, stmtsFx, Fx.seq, Fx.cond, Fx.ok, Bind.bind, Except.bind,
            Functor.map, Except.map, hcut]
        change (Prod.fst <$> (Unroll.walkWithPutBlock ctx layout c1).run (c1.frame σ)).toOption.map (·.memory) = some σ at hseg
        rw [hbad] at hseg; cases hseg
    · have hseg := hsegC1 σ
      unfold Unroll.walkWithPutBlock Unroll.walkWith
      rw [if_pos hnest1]
      simp only [hpend1, htodo1, LocalWord.writeback, Walk.seq, Fx.ok, Bind.bind, Except.bind, Unroll.walkL]
      rw [Unroll.walkS.eq_def]
      have hcheck : Unroll.checkWith Cursor.resolveCutWithPutBlock ctx layout c1 (s :: ss) (c1.frame σ) = .ok () := by
        cases hch : Unroll.checkWith Cursor.resolveCutWithPutBlock ctx layout c1 (s :: ss) (c1.frame σ) with
        | ok u => cases u; rfl
        | error e =>
          have hbad : (Unroll.walkWithPutBlock ctx layout c1).run (c1.frame σ) = .error e := by
            unfold Unroll.walkWithPutBlock Unroll.walkWith
            rw [if_pos hnest1]
            simp only [hpend1, htodo1, LocalWord.writeback, Walk.seq, Fx.ok, Bind.bind, Except.bind, Unroll.walkL]
            rw [Unroll.walkS.eq_def]
            cases s <;> simp [Unroll.plain, hstop, Walk.leaf, hch]
          change (Prod.fst <$> (Unroll.walkWithPutBlock ctx layout c1).run (c1.frame σ)).toOption.map (·.memory) = some σ at hseg
          rw [hbad] at hseg; cases hseg
      cases s <;> simp [Unroll.plain, hstop, Walk.leaf, hcheck]
  have hStep : ∀ σ, P σ →
      ((Unroll.programWithPutBlock ctx layout).segment (.ok c0)).run σ = some (applyCells wrs σ) ∧
      ((Unroll.programWithPutBlock ctx layout).segment (.ok c0)).reads σ ⊆ rds ∧
      (∀ p, p ∈ ((Unroll.programWithPutBlock ctx layout).segment (.ok c0)).writes σ ↔ p ∈ wrs.map Prod.fst) ∧
      (Unroll.programWithPutBlock ctx layout).next (.ok c0) σ =
        (Unroll.programWithPutBlock ctx layout).next (.ok c1) σ := by
    intro σ hP
    obtain ⟨hrc, hrd, hwr⟩ := hseg1 σ hP
    refine ⟨?_, hrd, hwr, ?_⟩
    · change (Prod.fst <$> (Unroll.walkWithPutBlock ctx layout c0).run (c0.frame σ)).toOption.map (·.memory) = some (applyCells wrs σ)
      rw [hrc]; rfl
    · change ((Unroll.walkWithPutBlock ctx layout c0).run (c0.frame σ) >>= fun fr =>
          Unroll.cutInWithPutBlock ctx layout (Nested.resume c0 fr.2) fr.1).toOption.getD .finish =
        ((Unroll.walkWithPutBlock ctx layout c1).run (c1.frame σ) >>= fun fr =>
          Unroll.cutInWithPutBlock ctx layout (Nested.resume c1 fr.2) fr.1).toOption.getD .finish
      rw [hrc, hwalkC1 σ]
      change (Unroll.cutInWithPutBlock ctx layout (Nested.resume c0 (s :: ss))
          { c1.frame σ with memory := applyCells wrs σ }).toOption.getD .finish =
        (Unroll.cutInWithPutBlock ctx layout (Nested.resume c1 (s :: ss)) (c1.frame σ)).toOption.getD .finish
      unfold Unroll.cutInWithPutBlock
      rw [Unroll.cutInWith_memory Cursor.resolveCutWithPutBlock ctx layout _ (c1.frame σ) (applyCells wrs σ)]
      exact congrArg (fun x => x.toOption.getD .finish)
        (cutInWith_cursor_irrel Cursor.resolveCutWithPutBlock ctx layout
          (Nested.resume c0 (s :: ss)) (Nested.resume c1 (s :: ss)) (c1.frame σ)
          (by simp [Nested.resume, hterm0, hterm1]) rfl (by simp [Nested.resume, hsigEq]))
  cases hnext with
  | finish _ => exact absurd rfl hne
  | stepNonLoad hm hnl h hk =>
    refine .stepNonLoad hm hnl (fun σ hP => ?_) hk
    obtain ⟨h1, h2, h3, h4⟩ := hStep σ hP
    exact ⟨h1, h2, h3, h4.trans (h σ).2.2.2⟩
  | stepLoad h hk =>
    refine .stepLoad (fun σ hP => ?_) hk
    obtain ⟨h1, h2, h3, h4⟩ := hStep σ hP
    exact ⟨h1, h2, h3, h4.trans (h σ).2.2.2⟩

/-- Generic `putBlockPlan` evaluator for K6's 4 BF16 8-element row puts (`send_tensor → data_src`
and `data_src → data_dst` in Dispatch and Combine). -/
private theorem k6_putBlockPlan_bf16
    {r pid sRows dRows sBase dBase v dstR : Nat}
    {sBuf dBuf sVar dVar : Name} {dstPeArg : Value} {q : Scale.Cursor}
    (hsBufNe : bufReg sBuf ≠ bufReg dBuf)
    (hsVarBase : Params.attributeBase sVar = []) (hdVarBase : Params.attributeBase dVar = [])
    (hclean : PutCut.clear q.names = q.names)
    (hsBuf : q.names.lookup sBuf = some (.region ⟨⟨.global r, bufReg sBuf, 0⟩, Expr.denseAxes [sRows, 8], .bf16, Bool.false⟩))
    (hdBuf : q.names.lookup dBuf = some (.region ⟨⟨.global r, bufReg dBuf, 0⟩, Expr.denseAxes [dRows, 8], .bf16, Bool.false⟩))
    (hsVar : q.names.lookup sVar = some (.integer sBase))
    (hdVar : q.names.lookup dVar = some (.integer dBase))
    (hrow : q.names.lookup `row = some (.integer v))
    (hsLt : sBase + v < sRows) (hdLt : dBase + v < dRows)
    (hsBnd : sRows ≤ 8) (hdBnd : dRows ≤ 8)
    (hpe : (dstPeArg = .neg (.integer 1) ∧ dstR = r) ∨
      (dstPeArg = .ident `pid ∧ dstR = pid ∧ pid < 2 ∧ q.names.lookup `pid = some (.integer pid) ∧
        q.names.lookup MemCut.ranksName = some (.integer 2))) :
    q.putDone.putBlockPlan (k6Thread r pid)
      [.pos (.call `T.address_of [.pos (.index sBuf [.atIndex (.binary .add (.ident sVar) (.ident `row)), .atIndex (.integer 0)])]),
       .pos (.call `T.address_of [.pos (.index dBuf [.atIndex (.binary .add (.ident dVar) (.ident `row)), .atIndex (.integer 0)])]),
       .pos (.integer 8),
       .keyword `dst_pe dstPeArg] =
      .ok (⟨⟨.global r, bufReg sBuf, (sBase + v) * 8⟩, ⟨.global dstR, bufReg dBuf, (dBase + v) * 8⟩, 8⟩, 8) := by
  have hqd : q.putDone.names = q.names := by simp [Scale.Cursor.putDone, hclean]
  have hrange : ∀ (buf var : Name) (rows base : Nat),
      Params.attributeBase var = [] →
      q.names.lookup buf = some (.region ⟨⟨.global r, bufReg buf, 0⟩, Expr.denseAxes [rows, 8], .bf16, Bool.false⟩) →
      q.names.lookup var = some (.integer base) →
      base + v < rows → rows ≤ 8 →
      PutCut.range (q.putDone.frame (.single default))
        (.call `T.address_of [.pos (.index buf [.atIndex (.binary .add (.ident var) (.ident `row)), .atIndex (.integer 0)])]) 8 =
        .ok ⟨⟨.global r, bufReg buf, (base + v) * 8⟩, [⟨8, 1⟩], .bf16, Bool.false⟩ := by
    intro buf var rows base hvb hbl hvl hlt hrb
    have hadd : Expr.eval (q.putDone.frame (.single default)) (.binary .add (.ident var) (.ident `row)) =
        .ok (.integer ((base + v : Nat) : Int)) := by
      have hv1 := eval_ident (q.putDone.frame (.single default)) var (.integer base) (by simpa [Scale.Cursor.frame, hqd] using hvl)
      have hv2 := eval_ident (q.putDone.frame (.single default)) `row (.integer v) (by simpa [Scale.Cursor.frame, hqd] using hrow)
      exact eval_bin_add_nat (q.putDone.frame (.single default)) (.ident var) (.ident `row) base v
        (by omega) (by omega) hv1 hv2
    have hsubs : Expr.subscripts (q.putDone.frame (.single default))
        [.atIndex (.binary .add (.ident var) (.ident `row)), .atIndex (.integer 0)] =
        .ok [.point ((base + v : Nat) : Int), .point 0] := by
      have h0 : Expr.eval (q.putDone.frame (.single default)) (.integer 0) = .ok (.integer 0) := by
        rw [Expr.eval]; rfl
      simp only [Expr.subscripts, hadd, h0, Bind.bind, Except.bind,
        Pure.pure, Except.pure]
      rfl
    have hsel : (Expr.Region.mk ⟨.global r, bufReg buf, 0⟩ (Expr.denseAxes [rows, 8]) .bf16 Bool.false).select
        [.point ((base + v : Nat) : Int), .range (some 0) (some 8)] =
        .ok ⟨⟨.global r, bufReg buf, (base + v) * 8⟩, [⟨8, 1⟩], .bf16, Bool.false⟩ := by
      have hltI : (base : Int) + (v : Int) < (rows : Int) := by omega
      have hgeI : (0 : Int) ≤ (base : Int) + (v : Int) := by omega
      have htn : ((base : Int) + (v : Int)).toNat = base + v := by omega
      simp [Expr.Region.select, Expr.denseAxes, hltI, hgeI, htn]; rfl
    unfold PutCut.range
    have hcs : (!([Index.atIndex (.binary .add (.ident var) (.ident `row)), Index.atIndex (.integer 0)]).isEmpty &&
        (Params.indicesNames [.atIndex (.binary .add (.ident var) (.ident `row)), Index.atIndex (.integer 0)]).isEmpty) = Bool.true := by
      simp [Params.indicesNames, Params.valueNames, hvb]
      rfl
    have hbl' : (q.putDone.frame (.single default)).names.lookup buf =
        some (.region ⟨⟨.global r, bufReg buf, 0⟩, Expr.denseAxes [rows, 8], .bf16, Bool.false⟩) := by
      simpa [Scale.Cursor.frame, hqd] using hbl
    simp only [hcs, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure, hbl', hsubs]
    dsimp only [List.getLast?, List.dropLast]
    have hgl : ([Expr.Subscript.point ((base + v : Nat) : Int), Expr.Subscript.point 0]).getLast (by simp) =
        Expr.Subscript.point 0 := rfl
    simp only [hgl, List.cons_append, List.nil_append, Int.zero_add, Nat.cast_ofNat, hsel]
    rfl
  have hrs := hrange sBuf sVar sRows sBase hsVarBase hsBuf hsVar hsLt hsBnd
  have hrd := hrange dBuf dVar dRows dBase hdVarBase hdBuf hdVar hdLt hdBnd
  have hdisj : PutCut.disjoint ⟨.global r, bufReg sBuf, (sBase + v) * 8⟩
      ⟨.global dstR, bufReg dBuf, (dBase + v) * 8⟩ 8 = Bool.true := by
    simp [PutCut.disjoint, hsBufNe]
  have hsMod : ((sBase + v) * 8) % 8 = 0 := by omega
  have hdMod : ((dBase + v) * 8) % 8 = 0 := by omega
  rcases hpe with ⟨hdpa, hdst⟩ | ⟨hdpa, hdst, hpidLt, hpidVal, hranks⟩
  · subst dstPeArg; subst dstR
    have hpe1 : q.putDone.peArg (some (.neg (.integer 1))) = .ok (some (-1)) := by
      simp [Scale.Cursor.peArg, Params.valueNames, Expr.eval]; rfl
    unfold Scale.Cursor.putBlockPlan
    conv_lhs => whnf
    erw [hrs]
    conv_lhs => whnf
    erw [hrd]
    conv_lhs => whnf
    simp only [MemCut.peer, k6Thread, k6Cta, Agent.rankOf, beq_self_eq_true, ↓reduceIte]
    conv_lhs => whnf
    erw [hpe1]
    simp only [beq_self_eq_true, Bind.bind, Except.bind, Pure.pure, Except.pure]
    simp [hsMod, hdMod, hdisj]; rfl
  · subst dstPeArg; subst dstR
    have hpe1 : q.putDone.peArg (some (.ident `pid)) = .ok (some pid) := by
      simp [Scale.Cursor.peArg, Params.valueNames, Expr.eval, Scale.Cursor.frame, hqd, hpidVal]; rfl
    have hnotneg : ¬ ((pid : Int) < 0) := by omega
    have hneNeg1 : ¬ ((pid : Int) = -1) := by omega
    have hrk : MemCut.ranksOf q.putDone.names = .ok 2 := by simp [MemCut.ranksOf, hqd, hranks]
    unfold Scale.Cursor.putBlockPlan
    conv_lhs => whnf
    erw [hrs]
    conv_lhs => whnf
    erw [hrd]
    conv_lhs => whnf
    simp only [MemCut.peer, k6Thread, k6Cta, Agent.rankOf, beq_self_eq_true, ↓reduceIte]
    conv_lhs => whnf
    erw [hpe1]
    simp only [show (some (pid : Int) == some (-1)) = Bool.false from by simp [hneNeg1],
      Bool.false_and, Bool.false_eq_true, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure]
    simp only [hnotneg, ↓reduceIte, hrk, Int.toNat_natCast, hpidLt]
    simp [hsMod, hdMod, hdisj]

/-- `putBlockPlan` evaluator for `k6DispPutSplitsStmt` (4 int32s from `splits_src` to `splits_dst`). -/
private theorem k6_putBlockPlan_splits
    {r pid sBase dBase : Nat} {q : Scale.Cursor}
    (hpid : pid < 2)
    (hclean : PutCut.clear q.names = q.names)
    (hsBuf : q.names.lookup `splits_src = some (.region ⟨⟨.global r, bufReg `splits_src, 0⟩, Expr.denseAxes [8], .int, Bool.false⟩))
    (hdBuf : q.names.lookup `splits_dst = some (.region ⟨⟨.global r, bufReg `splits_dst, 0⟩, Expr.denseAxes [16], .int, Bool.false⟩))
    (hsVar : q.names.lookup `split_src_base = some (.integer sBase))
    (hdVar : q.names.lookup `split_dst_base = some (.integer dBase))
    (hpidVal : q.names.lookup `pid = some (.integer pid))
    (hranks : q.names.lookup MemCut.ranksName = some (.integer 2))
    (hsMod : sBase % 4 = 0) (hdMod : dBase % 4 = 0)
    (hsLe : sBase + 4 ≤ 8) (hdLe : dBase + 4 ≤ 16) :
    q.putDone.putBlockPlan (k6Thread r pid)
      [.pos (.call `T.address_of [.pos (.index `splits_src [.atIndex (.ident `split_src_base)])]),
       .pos (.call `T.address_of [.pos (.index `splits_dst [.atIndex (.ident `split_dst_base)])]),
       .pos (.binary .add (.binary .floorDiv (.integer 6) (.integer 2)) (.integer 1)),
       .keyword `dst_pe (.ident `pid)] =
      .ok (⟨splitsSrcAddr r sBase, splitsDstAddr pid dBase, 4⟩, 4) := by
  have hqd : q.putDone.names = q.names := by simp [Scale.Cursor.putDone, hclean]
  have hrange : ∀ (buf var : Name) (len base : Nat),
      Params.attributeBase var = [] →
      q.names.lookup buf = some (.region ⟨⟨.global r, bufReg buf, 0⟩, Expr.denseAxes [len], .int, Bool.false⟩) →
      q.names.lookup var = some (.integer base) →
      base + 4 ≤ len →
      PutCut.range (q.putDone.frame (.single default))
        (.call `T.address_of [.pos (.index buf [.atIndex (.ident var)])]) 4 =
        .ok ⟨⟨.global r, bufReg buf, base⟩, [⟨4, 1⟩], .int, Bool.false⟩ := by
    intro buf var len base hvb hbl hvl hle
    have hsubs : Expr.subscripts (q.putDone.frame (.single default)) [.atIndex (.ident var)] =
        .ok [.point (base : Int)] := by
      have hv := eval_ident (q.putDone.frame (.single default)) var (.integer base) (by simpa [Scale.Cursor.frame, hqd] using hvl)
      simp only [Expr.subscripts, hv, Bind.bind, Except.bind, Pure.pure, Except.pure]
      rfl
    have hsel : (Expr.Region.mk ⟨.global r, bufReg buf, 0⟩ (Expr.denseAxes [len]) .int Bool.false).select
        [.range (some (base : Int)) (some ((base : Int) + 4))] =
        .ok ⟨⟨.global r, bufReg buf, base⟩, [⟨4, 1⟩], .int, Bool.false⟩ := by
      have hge : (0 : Int) ≤ (base : Int) := by omega
      have hle1 : (base : Int) ≤ (base : Int) + 4 := by omega
      have hle2 : (base : Int) + 4 ≤ (len : Int) := by omega
      have hdiff : ((base : Int) + 4 - (base : Int)).toNat = 4 := by omega
      simp [Expr.Region.select, Expr.denseAxes, hge, hle1, hle2, Int.toNat_natCast,
        Bind.bind, Except.bind, Pure.pure, Except.pure]
    unfold PutCut.range
    have hcs : (!([Index.atIndex (.ident var)]).isEmpty &&
        (Params.indicesNames [.atIndex (.ident var)]).isEmpty) = Bool.true := by
      simp [Params.indicesNames, Params.valueNames, hvb]
    have hbl' : (q.putDone.frame (.single default)).names.lookup buf =
        some (.region ⟨⟨.global r, bufReg buf, 0⟩, Expr.denseAxes [len], .int, Bool.false⟩) := by
      simpa [Scale.Cursor.frame, hqd] using hbl
    simp only [hcs, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure, hbl', hsubs]
    dsimp only [List.getLast?, List.dropLast]
    have hgl : ([Expr.Subscript.point (base : Int)]).getLast (by simp) = Expr.Subscript.point (base : Int) := rfl
    simp only [hgl, List.nil_append, Nat.cast_ofNat, hsel]
    rfl
  have hrs := hrange `splits_src `split_src_base 8 sBase rfl hsBuf hsVar hsLe
  have hrd := hrange `splits_dst `split_dst_base 16 dBase rfl hdBuf hdVar hdLe
  have hdisj : PutCut.disjoint (splitsSrcAddr r sBase) (splitsDstAddr pid dBase) 4 = Bool.true := by
    have hne : bufReg `splits_src ≠ bufReg `splits_dst := bufReg_ne
    simp [PutCut.disjoint, splitsSrcAddr, splitsDstAddr, hne]
  have hpe1 : q.putDone.peArg (some (.ident `pid)) = .ok (some pid) := by
    simp [Scale.Cursor.peArg, Params.valueNames, Expr.eval, Scale.Cursor.frame, hqd, hpidVal]; rfl
  have hnotneg : ¬ ((pid : Int) < 0) := by omega
  have hneNeg1 : ¬ ((pid : Int) = -1) := by omega
  have hrk : MemCut.ranksOf q.putDone.names = .ok 2 := by simp [MemCut.ranksOf, hqd, hranks]
  have hev4 : Expr.eval (q.putDone.frame (.single default))
      (.binary .add (.binary .floorDiv (.integer 6) (.integer 2)) (.integer 1)) = .ok (.integer 4) := by
    have hdiv : Expr.eval (q.putDone.frame (.single default)) (.binary .floorDiv (.integer 6) (.integer 2)) = .ok (.integer 3) := by
      rw [Expr.eval]
      · rw [show Expr.eval (q.putDone.frame (.single default)) (.integer 6) = .ok (.integer 6) from by rw [Expr.eval]; rfl,
          show Expr.eval (q.putDone.frame (.single default)) (.integer 2) = .ok (.integer 2) from by rw [Expr.eval]; rfl]
        rfl
      · intro h; cases h
      · intro h; cases h
    exact eval_bin_add_nat _ _ _ 3 1 (by omega) (by omega) hdiv (by rw [Expr.eval]; rfl)
  have hsz4 : q.putDone.putBlockSize (some (.binary .add (.binary .floorDiv (.integer 6) (.integer 2)) (.integer 1))) =
      .ok 4 := by
    unfold Scale.Cursor.putBlockSize
    simp only [hev4]
    rfl
  unfold Scale.Cursor.putBlockPlan
  conv_lhs => whnf
  erw [hsz4]
  conv_lhs => whnf
  erw [hrs]
  conv_lhs => whnf
  erw [hrd]
  conv_lhs => whnf
  simp only [MemCut.peer, k6Thread, k6Cta, Agent.rankOf, beq_self_eq_true, ↓reduceIte]
  conv_lhs => whnf
  erw [hpe1]
  simp only [show (some (pid : Int) == some (-1)) = Bool.false from by simp [hneNeg1],
    Bool.false_and, Bool.false_eq_true, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure]
  simp only [hnotneg, ↓reduceIte, hrk, Int.toNat_natCast, hpid]
  have hdisj' : PutCut.disjoint { space := Space.global r, region := bufReg `splits_src, offset := sBase }
      { space := Space.global pid, region := bufReg `splits_dst, offset := dBase } 4 = Bool.true := hdisj
  simp [splitsSrcAddr, splitsDstAddr, hsMod, hdMod, hdisj']

/-- From `Follows` on a non-empty script at a stop `c'`, `cutInWithPutBlock` succeeds (`checkWith = .ok ()`). -/
private theorem follows_check_ok {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {a : Agent} {c' : Scale.Cursor} {s : Statement} {ss : List Statement}
    {acts : List K6Act} {pend : Option MemCell}
    (hpend : c'.pending = none) (_hterm : c'.terminal = none) (htodo : c'.todo = s :: ss)
    (hstop : Unroll.stop c'.signals s = Bool.true)
    (hsKind : Scale.Cursor.site c'.signals s = Bool.true ∨
      Macro.anyNestedList (Scale.Cursor.site c'.signals) c'.code = Bool.true)
    (hne : acts ≠ [])
    (hnext : Follows (Unroll.programWithPutBlock ctx layout) a (.ok c') acts pend) :
    ∃ nx, Unroll.cutInWithPutBlock ctx layout (Nested.resume c' (s :: ss)) (c'.frame (.single default)) = .ok nx := by
  rcases hsKind with hsite | hnest
  · have hcode : c'.code = [] := by simp [Scale.Cursor.code, htodo, hsite]
    have hrest : c'.rest = s :: ss := by simp [Scale.Cursor.rest, htodo, hsite]
    have hnf : Macro.anyNestedList (Scale.Cursor.site c'.signals) c'.code = Bool.false := by rw [hcode]; rfl
    have hseg : ((Unroll.programWithPutBlock ctx layout).segment (.ok c')).run (.single default) =
        some (.single default) := by
      cases hnext with
      | finish h => exact (h (.single default)).1
      | stepNonLoad _ _ h _ => exact (h (.single default)).1
      | stepLoad h _ => exact (h (.single default)).1
    cases hcut : c'.cutAfterWith Cursor.resolveCutWithPutBlock ctx layout (c'.frame (.single default)) with
    | ok nx =>
      refine ⟨nx, ?_⟩
      have hresEq : Nested.resume c' c'.rest = Nested.resume c' (s :: ss) := by rw [hrest]
      rw [← hresEq]; exact (Unroll.cutInWith_rest _ _ _ _ _).trans hcut
    | error e =>
      exfalso
      have hbad : (Unroll.walkWithPutBlock ctx layout c').run (c'.frame (.single default)) = .error e := by
        unfold Unroll.walkWithPutBlock Unroll.walkWith
        rw [if_neg (by simp [hnf])]
        unfold Nested.flatWith Scale.Cursor.checkedEffectWith Scale.Cursor.effect Scale.Cursor.localPrefix
        rw [hnf, hpend, hcode, hrest]
        simp [LocalWord.writeback, stmtsFx, Fx.seq, Fx.cond, Fx.ok, Bind.bind, Except.bind,
          Functor.map, Except.map, hcut]
      change (Prod.fst <$> (Unroll.walkWithPutBlock ctx layout c').run (c'.frame (.single default))).toOption.map
        (·.memory) = some (.single default) at hseg
      rw [hbad] at hseg; cases hseg
  · have hseg : ((Unroll.programWithPutBlock ctx layout).segment (.ok c')).run (.single default) =
        some (.single default) := by
      cases hnext with
      | finish h => exact (h (.single default)).1
      | stepNonLoad _ _ h _ => exact (h (.single default)).1
      | stepLoad h _ => exact (h (.single default)).1
    cases hc : Unroll.cutInWithPutBlock ctx layout (Nested.resume c' (s :: ss)) (c'.frame (.single default)) with
    | ok nx => exact ⟨nx, rfl⟩
    | error e =>
      exfalso
      have hbad : (Unroll.walkWithPutBlock ctx layout c').run (c'.frame (.single default)) = .error e := by
        unfold Unroll.walkWithPutBlock Unroll.walkWith
        rw [if_pos hnest]
        simp only [hpend, htodo, LocalWord.writeback, Walk.seq, Fx.ok, Bind.bind, Except.bind, Unroll.walkL]
        rw [Unroll.walkS.eq_def]
        have hch : Unroll.checkWith Cursor.resolveCutWithPutBlock ctx layout c' (s :: ss)
            (c'.frame (.single default)) = .error e := by
          unfold Unroll.checkWith; change (fun _ => ()) <$> Unroll.cutInWithPutBlock _ _ _ _ = _
          rw [hc]; rfl
        cases s <;> simp [Unroll.plain, hstop, Walk.leaf, hch]
      change (Prod.fst <$> (Unroll.walkWithPutBlock ctx layout c').run (c'.frame (.single default))).toOption.map
        (·.memory) = some (.single default) at hseg
      rw [hbad] at hseg; cases hseg

/-- Helper: `stmtFx ctx (Unroll.unit `row v [])` is a no-op on any frame where `` `row `` is not fixed. -/
private theorem stmtFx_empty_unit (ctx : Worker) (v : Nat) (hv : v < 4) (f : Expr.Frame)
    (hfix : f.fixed.contains `row = Bool.false) :
    (stmtFx ctx (Unroll.unit `row v [])).run f = .ok f := by
  have hplan : loopPlan f ⟨.serial, [⟨`row, .integer v, .integer (v + 1), .integer 1⟩], []⟩ =
      .ok [[(`row, .integer v)]] := by
    have hstep : loopPlan f ⟨.serial, [⟨`row, .integer v, .integer (v + 1), .integer 1⟩], []⟩ =
        loopPlanWith (fun val => do
          match ← Expr.eval f val with
          | .integer k => pure k
          | _ => throw "expected a signed int32 loop bound")
          f.fixed ⟨.serial, [⟨`row, .integer v, .integer (v + 1), .integer 1⟩], []⟩ := by
      unfold loopPlan loopPlanWith
      simp only [List.map, List.nodup_cons, List.not_mem_nil, not_false_eq_true, List.nodup_nil,
        and_self, decide_true, List.all_cons, List.all_nil, hfix, Bool.not_false, Bool.and_self, ↓reduceIte]
      rfl
    rw [hstep]
    unfold loopPlanWith
    simp only [List.map, List.nodup_cons, List.not_mem_nil, not_false_eq_true, List.nodup_nil,
      and_self, decide_true, List.all_cons, List.all_nil, hfix, Bool.not_false, Bool.and_self, ↓reduceIte,
      Bind.bind, Except.bind, Pure.pure, Except.pure]
    have hlo : Expr.eval f (.integer v) = .ok (.integer v) := by
      rw [Expr.eval]; rw [if_pos (by omega)]; rfl
    have hhi : Expr.eval f (.integer (v + 1)) = .ok (.integer (v + 1)) := by
      rw [Expr.eval]; rw [if_pos (by omega)]; rfl
    have h1 : Expr.eval f (.integer 1) = .ok (.integer 1) := by rw [Expr.eval]; rfl
    rw [hlo, hhi, h1]
    interval_cases v <;> rfl
  unfold stmtFx Unroll.unit
  have hlf : (Statement.loop [`row] `T.serial [.pos (.integer v), .pos (.integer (v + 1))] []).loopForm =
      .ok ⟨.serial, [⟨`row, .integer v, .integer (v + 1), .integer 1⟩], []⟩ := rfl
  simp only [hlf, hplan, Fx.cond, Fx.iter, Fx.seq, Fx.scope, Fx.ok, Exec.iteration, stmtsFx,
    Bind.bind, Except.bind, Pure.pure, Except.pure]

/-- Skip an exhausted unit loop `Unroll.unit `row v []` followed immediately by a stop `nextStmt`. -/
private theorem k6_empty_unit_skip {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {a : Agent} {v : Nat} {c : Scale.Cursor} {nextStmt : Statement} {rest : List Statement}
    {acts : List K6Act}
    (halloc : ctx.allocs = []) (hv : v < 4)
    (hpend : c.pending = none) (hterm : c.terminal = none) (hsig : c.signals = [`signal])
    (hfixedRow : `row ∉ c.fixed)
    (htodo : c.todo = Unroll.unit `row v [] :: nextStmt :: rest)
    (hpureRest : pureStmts [`signal] (nextStmt :: rest) = Bool.true)
    (hstop : Unroll.stop [`signal] nextStmt = Bool.true)
    (hsKind : Scale.Cursor.site [`signal] nextStmt = Bool.true ∨
      Macro.anyNestedList (Scale.Cursor.site [`signal])
        ({ c with todo := nextStmt :: rest } : Scale.Cursor).code = Bool.true)
    (hne : acts ≠ [])
    (hnext : Follows (Unroll.programWithPutBlock ctx layout) a (.ok { c with todo := nextStmt :: rest }) acts none) :
    Follows (Unroll.programWithPutBlock ctx layout) a (.ok c) acts none := by
  let c' : Scale.Cursor := { c with todo := nextStmt :: rest }
  have hnotFix : c.fixed.contains `row = Bool.false := by
    cases h : c.fixed.contains `row
    · rfl
    · exact absurd (List.contains_iff_mem.mp h) hfixedRow
  have hunitNotSite : Scale.Cursor.site [`signal] (Unroll.unit `row v []) = Bool.false := rfl
  have hunitNotStop : Unroll.stop [`signal] (Unroll.unit `row v []) = Bool.false := by
    simp only [Unroll.stop, Unroll.unitHead?, Unroll.unit, List.dropWhile]; rfl
  have hunitNotDyn : Unroll.dynamicCells? (Unroll.threadScalarCells ctx.allocs) [`signal] (Unroll.unit `row v []) = none := by
    unfold Unroll.dynamicCells? Unroll.unit
    have hlf : (Statement.loop [`row] `T.serial [.pos (.integer v), .pos (.integer (v + 1))] []).loopForm =
        .ok ⟨.serial, [⟨`row, .integer v, .integer (v + 1), .integer 1⟩], []⟩ := rfl
    simp [hlf, Macro.anyNestedList]
  have hunitNotNest : Macro.anyNested (Unroll.stop [`signal]) (Unroll.unit `row v []) = Bool.false := by
    have hu : Macro.anyNested (Unroll.stop [`signal]) (Unroll.unit `row v []) =
        (Unroll.stop [`signal] (Unroll.unit `row v []) || Macro.anyNestedList (Unroll.stop [`signal]) []) := rfl
    rw [hu, hunitNotStop]; rfl
  have hunitPure : pureStmt [`signal] (Unroll.unit `row v []) = Bool.true := by
    have hps : pureStmt [`signal] (Unroll.unit `row v []) =
        (if Scale.Cursor.site [`signal] (Unroll.unit `row v []) then Bool.true
         else match (Unroll.unit `row v []).loopForm with
           | .ok l =>
             (match l.schedule with | .pipelined st => pureVal st | _ => Bool.true) &&
             l.ranges.all (fun r => pureVal r.start && pureVal r.stop && pureVal r.step) &&
             pureStmts [`signal] []
           | .error _ => Bool.false) := by rw [pureStmt.eq_def]; rfl
    rw [hps, hunitNotSite]; rfl
  have hpureC : pureStmts c.signals c.todo = Bool.true := by
    rw [hsig, htodo]; simp only [pureStmts, hunitPure, Bool.true_and]; exact hpureRest
  have hnoStopC : Macro.anyNestedList (Scale.Cursor.site c.signals) c.code = Bool.false →
      Macro.anyNestedList (Unroll.stop c.signals) c.code = Bool.false := by
    intro hnf
    rcases hsKind with hsite | hnest'
    · have hcode : c.code = [Unroll.unit `row v []] := by
        rw [Scale.Cursor.code, htodo, hsig]
        simp only [List.takeWhile, hunitNotSite, hsite, Bool.not_false, Bool.not_true]
      rw [hcode, hsig]; simp [Macro.anyNestedList, hunitNotNest]
    · exfalso
      have hnestC : Macro.anyNestedList (Scale.Cursor.site c.signals) c.code = Bool.true := by
        rw [Scale.Cursor.code, htodo, hsig, List.takeWhile]
        simp only [hunitNotSite, Bool.not_false]
        have hc'code : c'.code = List.takeWhile (fun s => !Scale.Cursor.site [`signal] s) (nextStmt :: rest) := by
          simp [c', Scale.Cursor.code, hsig]
        rw [← hc'code]
        have hu : Macro.anyNested (Scale.Cursor.site [`signal]) (Unroll.unit `row v []) = Bool.false := rfl
        simp only [Macro.anyNestedList, hu, Bool.false_or]
        simpa [c', hsig] using hnest'
      rw [hnestC] at hnf; cases hnf
  have hrunC : (Unroll.walkWithPutBlock ctx layout c).run (c.frame (.single default)) =
      .ok (c.frame (.single default), nextStmt :: rest) := by
    rcases hsKind with hsite | hnest'
    · have hcode : c.code = [Unroll.unit `row v []] := by
        rw [Scale.Cursor.code, htodo, hsig]
        simp only [List.takeWhile, hunitNotSite, hsite, Bool.not_false, Bool.not_true]
      have hrest : c.rest = nextStmt :: rest := by
        rw [Scale.Cursor.rest, htodo, hsig]
        simp only [List.dropWhile, hunitNotSite, hsite, Bool.not_false, Bool.not_true]
      have hnf : Macro.anyNestedList (Scale.Cursor.site c.signals) c.code = Bool.false := by
        rw [hcode, hsig]
        have hu : Macro.anyNested (Scale.Cursor.site [`signal]) (Unroll.unit `row v []) = Bool.false := rfl
        simp [Macro.anyNestedList, hu]
      obtain ⟨nx, hcutOk⟩ := follows_check_ok (c' := c') hpend hterm rfl (by rw [hsig]; exact hstop)
        (Or.inl (by rw [hsig]; exact hsite)) hne hnext
      have hcutC : c.cutAfterWith Cursor.resolveCutWithPutBlock ctx layout (c.frame (.single default)) = .ok nx := by
        rw [← Unroll.cutInWith_rest]
        have hresEq : Nested.resume c c.rest = Nested.resume c (nextStmt :: rest) := by rw [hrest]
        rw [hresEq]
        exact (cutInWith_cursor_irrel Cursor.resolveCutWithPutBlock ctx layout
          (Nested.resume c (nextStmt :: rest)) (Nested.resume c' (nextStmt :: rest))
          (c.frame (.single default)) rfl rfl rfl).trans hcutOk
      unfold Unroll.walkWithPutBlock Unroll.walkWith
      rw [if_neg (by simp [hnf])]
      unfold Nested.flatWith Scale.Cursor.checkedEffectWith Scale.Cursor.effect Scale.Cursor.localPrefix
      rw [hnf]
      simp only [Bool.false_eq_true, ↓reduceIte, hpend, hcode, hrest, LocalWord.writeback, stmtsFx, Fx.seq,
        Fx.cond, Fx.ok, Bind.bind, Except.bind, Functor.map, Except.map]
      rw [stmtFx_empty_unit ctx v hv (c.frame (.single default)) hnotFix]
      simp [hcutC]
    · have hnestC : Macro.anyNestedList (Scale.Cursor.site c.signals) c.code = Bool.true := by
        rw [Scale.Cursor.code, htodo, hsig, List.takeWhile]
        simp only [hunitNotSite, Bool.not_false]
        have hc'code : c'.code = List.takeWhile (fun s => !Scale.Cursor.site [`signal] s) (nextStmt :: rest) := by
          simp [c', Scale.Cursor.code, hsig]
        rw [← hc'code]
        have hu : Macro.anyNested (Scale.Cursor.site [`signal]) (Unroll.unit `row v []) = Bool.false := rfl
        simp only [Macro.anyNestedList, hu, Bool.false_or]
        simpa [c', hsig] using hnest'
      obtain ⟨nx, hcutOk⟩ := follows_check_ok (c' := c') hpend hterm rfl (by rw [hsig]; exact hstop)
        (Or.inr (by simpa [c', hsig] using hnest')) hne hnext
      have hcheck : Unroll.checkWith Cursor.resolveCutWithPutBlock ctx layout c (nextStmt :: rest)
          (c.frame (.single default)) = .ok () := by
        unfold Unroll.checkWith
        rw [cutInWith_cursor_irrel Cursor.resolveCutWithPutBlock ctx layout
          (Nested.resume c (nextStmt :: rest)) (Nested.resume c' (nextStmt :: rest))
          (c.frame (.single default)) rfl rfl rfl]
        exact congrArg (fun x => (fun _ => ()) <$> x) hcutOk
      unfold Unroll.walkWithPutBlock Unroll.walkWith
      rw [if_pos hnestC]
      simp only [hpend, htodo, hsig, LocalWord.writeback, Walk.seq, Fx.ok, Bind.bind, Except.bind]
      rw [Unroll.walkL, List.append_nil]
      have hstepU : (Unroll.walkS ctx [`signal] (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx layout c)
          (Unroll.unit `row v []) (nextStmt :: rest)
          (Unroll.walkL ctx [`signal] (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx layout c) (nextStmt :: rest) []
            (Walk.leaf (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx layout c []) []))
          (Ops.libraryAt ctx.mode ctx.support ctx.rounding)).run (c.frame (.single default)) =
          .ok (c.frame (.single default), nextStmt :: rest) := by
        have hunitNotStop' : Unroll.stop [`signal]
            (.loop [`row] `T.serial [.pos (.integer v), .pos (.integer (v + 1))] []) = Bool.false := hunitNotStop
        have hunitNotDyn' : Unroll.dynamicCells? (Unroll.threadScalarCells ctx.allocs) [`signal]
            (.loop [`row] `T.serial [.pos (.integer v), .pos (.integer (v + 1))] []) = none := hunitNotDyn
        have hunitNotNest' : Macro.anyNested (Unroll.stop [`signal])
            (.loop [`row] `T.serial [.pos (.integer v), .pos (.integer (v + 1))] []) = Bool.false := hunitNotNest
        have hunitFx' : (stmtFx ctx (.loop [`row] `T.serial [.pos (.integer v), .pos (.integer (v + 1))] [])).run
            (c.frame (.single default)) = .ok (c.frame (.single default)) :=
          stmtFx_empty_unit ctx v hv (c.frame (.single default)) hnotFix
        rw [Unroll.unit, Unroll.walkS.eq_def]
        simp only [Unroll.plain, hunitNotStop', Bool.false_eq_true, ↓reduceIte, hunitNotDyn', hunitNotNest',
          Walk.seq, hunitFx', Bind.bind, Except.bind, Unroll.walkL, List.append_nil]
        rw [Unroll.walkS.eq_def]
        cases nextStmt <;> simp [Unroll.plain, hstop, Walk.leaf, hcheck]
      exact hstepU
  exact follows_of_pure_prefix halloc hpend hterm hpureC hnoStopC (by rw [hsig]; exact hstop)
    (by simpa [c', hsig] using hsKind) hrunC hnext

/-- Dynamic `for row in T.serial(num_rows_cur_block): put_block(...)` loop followed immediately by
a flat site `nextStmt`: handles `nrows ∈ {0, 1, 2}` uniformly and preserves all user/lowering lookups! -/
private theorem k6_dynLoop_follows {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {r pid ph nrows : Nat} {srcFn dstFn : Nat → Addr} {putStmt nextStmt : Statement} {args : List Argument}
    {c : Scale.Cursor} {rest : List Statement} {acts : List K6Act}
    (hag : ctx.agent = k6Thread r pid) (halloc : ctx.allocs = [])
    (hnrows : nrows ≤ 2)
    (hput : putStmt = .invoke `T.put_block args)
    (hcoords : Params.argumentsCoords args = [])
    (hadr : Unroll.headerAdmitted [] ⟨.serial, [⟨`row, .integer 0, .ident `num_rows_cur_block, .integer 1⟩], [putStmt]⟩ [putStmt] = Bool.true)
    (hfixedRow : `row ∉ c.fixed)
    (htodo : c.todo = k6DynLoop putStmt :: nextStmt :: rest)
    (hpend : c.pending = none) (hterm : c.terminal = none) (hsig : c.signals = [`signal])
    (hpureRest : pureStmts [`signal] (nextStmt :: rest) = Bool.true)
    (hstopNext : Unroll.stop [`signal] nextStmt = Bool.true)
    (hnextSite : Scale.Cursor.site [`signal] nextStmt = Bool.true)
    (hb : K6BaseNames r pid ph c.names)
    (hnrVal : c.names.lookup `num_rows_cur_block = some (.integer nrows))
    (hplan : ∀ (v : Nat), v < nrows → ∀ (ns : List (Name × Expr.Scalar)),
      Unroll.loweringNames ns = Unroll.loweringNames c.names →
      Unroll.userNames ns = Unroll.userNames c.names →
      K6BaseNames r pid ph ns →
      (Scale.Cursor.start (Unroll.enter (Expr.Frame.mk (.single default) ns c.fixed c.floats) `row v) [] [`signal]).putDone.putBlockPlan
        (k6Thread r pid) args = .ok (⟨srcFn v, dstFn v, 8⟩, 8))
    (hne : acts ≠ [])
    (hnext : ∀ (ns : List (Name × Expr.Scalar)),
      Unroll.loweringNames ns = Unroll.loweringNames c.names →
      Unroll.userNames ns = Unroll.userNames c.names →
      K6BaseNames r pid ph ns →
      Follows (Unroll.programWithPutBlock ctx layout) (k6Thread r pid)
        (.ok { c with names := ns, todo := nextStmt :: rest }) acts none) :
    Follows (Unroll.programWithPutBlock ctx layout) (k6Thread r pid)
      (.ok c) (((List.range nrows).flatMap fun v => k6CopyActs (srcFn v) (dstFn v) 8) ++ acts) none := by
  have hnotFix : c.fixed.contains `row = Bool.false := by
    cases h : c.fixed.contains `row
    · rfl
    · exact absurd (List.contains_iff_mem.mp h) hfixedRow
  have hputSite : Scale.Cursor.site [`signal] putStmt = Bool.true := by
    rw [hput]; simp [Scale.Cursor.site, Elab.isSyncCall, syncSignature?]
  have hputStop : Unroll.stop [`signal] putStmt = Bool.true := by
    simp [Unroll.stop, hputSite]
  have hputReb : (Macro.rebinds putStmt).isEmpty = Bool.true := by
    rw [hput]; simp [Macro.rebinds, hcoords]
  have hputNest : Macro.anyNested (Scale.Cursor.site [`signal]) putStmt = Bool.true := by
    have hinv : Macro.anyNested (Scale.Cursor.site [`signal]) (.invoke `T.put_block args) =
        Scale.Cursor.site [`signal] (.invoke `T.put_block args) := rfl
    rw [hput, hinv, ← hput]; exact hputSite
  have hputPure : pureStmt [`signal] putStmt = Bool.true := by
    unfold pureStmt; simp [hputSite]
  have hloopNotSite : Scale.Cursor.site [`signal] (k6DynLoop putStmt) = Bool.false := rfl
  have hloopNotStop : Unroll.stop [`signal] (k6DynLoop putStmt) = Bool.false := by
    simp only [Unroll.stop, Unroll.unitHead?, k6DynLoop]; rfl
  have hloopNest : Macro.anyNestedList (Scale.Cursor.site [`signal]) [putStmt] = Bool.true := by
    simp [Macro.anyNestedList, hputNest]
  have hnestC : Macro.anyNestedList (Scale.Cursor.site c.signals) c.code = Bool.true := by
    rw [Scale.Cursor.code, htodo, hsig]
    simp only [List.takeWhile, hloopNotSite, Bool.not_false]
    have hl : Macro.anyNested (Scale.Cursor.site [`signal]) (k6DynLoop putStmt) = Bool.true := by
      change (Scale.Cursor.site [`signal] (k6DynLoop putStmt) || Macro.anyNestedList (Scale.Cursor.site [`signal]) [putStmt]) = Bool.true
      rw [hloopNest, Bool.or_true]
    simp only [Macro.anyNestedList, hl, Bool.true_or]
  let lform : LoopForm := ⟨.serial, [⟨`row, .integer 0, .ident `num_rows_cur_block, .integer 1⟩], [putStmt]⟩
  have hlfDyn : (k6DynLoop putStmt).loopForm = .ok lform := rfl
  have hloopPure : pureStmt [`signal] (k6DynLoop putStmt) = Bool.true := by
    have hps : pureStmt [`signal] (k6DynLoop putStmt) =
        (if Scale.Cursor.site [`signal] (k6DynLoop putStmt) then Bool.true
         else match (k6DynLoop putStmt).loopForm with
           | .ok l =>
             (match l.schedule with | .pipelined st => pureVal st | _ => Bool.true) &&
             l.ranges.all (fun r => pureVal r.start && pureVal r.stop && pureVal r.step) &&
             pureStmts [`signal] [putStmt]
           | .error _ => Bool.false) := by rw [pureStmt.eq_def]; rfl
    rw [hps, hloopNotSite, hlfDyn]
    simp [lform, pureVal, pureStmts, hputPure]
  have hpureC : pureStmts c.signals c.todo = Bool.true := by
    rw [hsig, htodo]; simp only [pureStmts, hloopPure, Bool.true_and]; exact hpureRest
  have hdyn : Unroll.dynamicCells? (Unroll.threadScalarCells ctx.allocs) [`signal] (k6DynLoop putStmt) =
      some (lform, `row, [putStmt]) := by
    unfold Unroll.dynamicCells? k6DynLoop
    have hlf : (Statement.loop [`row] `T.serial [.pos (.ident `num_rows_cur_block)] [putStmt]).loopForm = .ok lform := rfl
    have hstopL : Macro.anyNestedList (Unroll.stop [`signal]) [putStmt] = Bool.true := by
      have hp : Macro.anyNested (Unroll.stop [`signal]) putStmt = Bool.true := by
        have hinv : Macro.anyNested (Unroll.stop [`signal]) (.invoke `T.put_block args) =
            Unroll.stop [`signal] (.invoke `T.put_block args) := rfl
        rw [hput, hinv, ← hput]; exact hputStop
      simp [Macro.anyNestedList, hp]
    have hhdr : Unroll.headerAdmitted (Unroll.threadScalarCells ctx.allocs) lform [putStmt] = Bool.true := by
      rw [halloc]; exact hadr
    have hstep : Unroll.constantStep (.integer 1) = Bool.true := rfl
    simp [hlf, hstopL, hhdr, hstep, lform]
  have hunitNest : ∀ v, Macro.anyNestedList (Scale.Cursor.site [`signal])
      (List.takeWhile (fun x => !Scale.Cursor.site [`signal] x) (Unroll.unit `row v [putStmt] :: (nextStmt :: rest))) = Bool.true := by
    intro v
    have hns : Scale.Cursor.site [`signal] (Unroll.unit `row v [putStmt]) = Bool.false := rfl
    rw [List.takeWhile, hns]
    simp only [Bool.not_false, Macro.anyNestedList, Macro.anyNested, Unroll.unit, hputNest, Bool.true_or, Bool.or_true]
  have hunitStop : ∀ v, v + 1 < 2 ^ 31 → Unroll.stop [`signal] (Unroll.unit `row v [putStmt]) = Bool.true := by
    intro v hv
    have huh : Unroll.unitHead? [`signal] (Unroll.unit `row v [putStmt]) = some (`row, v, [], putStmt, []) := by
      unfold Unroll.unitHead? Unroll.unit
      have hnr : Unroll.replayable putStmt = Bool.false := by rw [hput]; rfl
      have hdw : List.dropWhile Unroll.replayable [putStmt] = [putStmt] := by simp [List.dropWhile, hnr]
      have htw : List.takeWhile Unroll.replayable [putStmt] = [] := by simp [List.takeWhile, hnr]
      simp only [htw, beq_self_eq_true, Bool.true_and,
        show decide (v + 1 < 2 ^ 31) = Bool.true from decide_eq_true hv]
      split
      · rename_i t S heq; rw [hdw] at heq; cases heq; simp [hputSite, hputReb]
      · rename_i heq; rw [hdw] at heq; cases heq
    simp [Unroll.stop, huh]
  have hscopeStop : ∀ (v : Nat),
      Unroll.scopeStop ctx `row v (c.frame (.single default)) (Unroll.enter (c.frame (.single default)) `row v) [putStmt] =
        .ok [putStmt] := by
    intro v
    have hlen : (Unroll.enter (c.frame (.single default)) `row v).names.length -
        ((c.frame (.single default)).names.length + 1) = 0 := by
      simp [Unroll.enter]
    simp [Unroll.scopeStop, hlen, Unroll.replayWith?, stmtsFx, Fx.ok]
  have hplanDyn : Unroll.dynPlan lform `row (c.frame (.single default)) = .ok (List.range nrows) := by
    have hev := eval_ident (c.frame (.single default)) `num_rows_cur_block (.integer nrows) hnrVal
    unfold Unroll.dynPlan
    have hnotFix' : (c.frame (.single default)).fixed.contains `row = Bool.false := hnotFix
    have hlp : loopPlan (c.frame (.single default)) lform =
        .ok ((List.range nrows).map fun k => [(`row, .integer k)]) := by
      have hstep : loopPlan (c.frame (.single default)) lform =
          loopPlanWith (fun val => do
            match ← Expr.eval (c.frame (.single default)) val with
            | .integer k => pure k
            | _ => throw "expected a signed int32 loop bound")
            (c.frame (.single default)).fixed lform := by
        unfold loopPlan loopPlanWith
        simp only [lform, List.map, List.nodup_cons, List.not_mem_nil, not_false_eq_true, List.nodup_nil,
          and_self, decide_true, List.all_cons, List.all_nil, hnotFix', Bool.not_false, Bool.and_self, ↓reduceIte]
        rfl
      rw [hstep]
      unfold loopPlanWith
      simp only [lform, List.map, List.nodup_cons, List.not_mem_nil, not_false_eq_true, List.nodup_nil,
        and_self, decide_true, List.all_cons, List.all_nil, hnotFix', Bool.not_false, Bool.and_self, ↓reduceIte,
        Bind.bind, Except.bind, Pure.pure, Except.pure]
      have h0 : Expr.eval (c.frame (.single default)) (.integer 0) = .ok (.integer 0) := by rw [Expr.eval]; rfl
      have h1 : Expr.eval (c.frame (.single default)) (.integer 1) = .ok (.integer 1) := by rw [Expr.eval]; rfl
      rw [h0, hev, h1]
      interval_cases nrows <;> rfl
    rw [hlp]
    simp only [Bind.bind, Except.bind, hnotFix', Bool.false_eq_true, ↓reduceIte]
    interval_cases nrows <;> ((conv_lhs => whnf); rfl)
  let nsN := Unroll.loweringNames c.names ++ Unroll.userNames c.names
  have hbN : K6BaseNames r pid ph nsN := k6BaseNames_afterPutDone hb
  have hloN : Unroll.loweringNames nsN = Unroll.loweringNames c.names := loweringNames_append_user _ _
  have husN : Unroll.userNames nsN = Unroll.userNames c.names := userNames_append_user _ _
  have hunitPure : ∀ v, pureStmt [`signal] (Unroll.unit `row v [putStmt]) = Bool.true := by
    intro v
    have hns : Scale.Cursor.site [`signal] (Unroll.unit `row v [putStmt]) = Bool.false := rfl
    have hlfU : (Unroll.unit `row v [putStmt]).loopForm =
        .ok ⟨.serial, [⟨`row, .integer v, .integer (v + 1), .integer 1⟩], [putStmt]⟩ := rfl
    have hps : pureStmt [`signal] (Unroll.unit `row v [putStmt]) =
        (if Scale.Cursor.site [`signal] (Unroll.unit `row v [putStmt]) then Bool.true
         else match (Unroll.unit `row v [putStmt]).loopForm with
           | .ok l =>
             (match l.schedule with | .pipelined st => pureVal st | _ => Bool.true) &&
             l.ranges.all (fun r => pureVal r.start && pureVal r.stop && pureVal r.step) &&
             pureStmts [`signal] [putStmt]
           | .error _ => Bool.false) := by rw [pureStmt.eq_def]; rfl
    rw [hps, hns, hlfU]; simp [pureVal, pureStmts, hputPure]
  have hwbOk : ∀ (v : Nat), v < nrows →
      Unroll.checkWith Cursor.resolveCutWithPutBlock ctx layout c [putStmt]
        (Unroll.enter (c.frame (.single default)) `row v) = .ok () := by
    intro v hv
    let g0 := Unroll.enter (c.frame (.single default)) `row v
    let q0 := Scale.Cursor.start g0 [] [`signal]
    have hth0 : SyncCut.threadsOf q0.names = .ok 1 := by
      simp only [q0, g0, Scale.Cursor.start, Unroll.enter, Scale.Cursor.frame,
        SyncCut.threadsOf, lookup_cons_ne (by decide : SyncCut.threadsName ≠ `row)]
      exact hb.threads
    have hst0 : PutCut.stepOf q0.names = .ok 0 := by
      have hnone : c.names.lookup PutCut.stepName = none := by
        have h : ∀ l, PutCut.clear l = l → l.lookup PutCut.stepName = none := by
          intro l hl
          induction l with
          | nil => rfl
          | cons kv tl ihtl =>
            rcases kv with ⟨k, val⟩
            by_cases hr : PutCut.reserved k = Bool.true
            · simp only [PutCut.clear, List.filter_cons, hr, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hl
              have hlen := congrArg List.length hl
              have hle : (List.filter (fun p => !PutCut.reserved p.1) tl).length ≤ tl.length := List.length_filter_le ..
              simp at hlen; omega
            · have hrf : PutCut.reserved k = Bool.false := by cases h' : PutCut.reserved k <;> simp_all
              have hne : PutCut.stepName ≠ k := fun heq => by subst heq; revert hrf; decide
              simp only [PutCut.clear, List.filter_cons, hrf, Bool.not_false, ↓reduceIte, List.cons.injEq] at hl
              simp only [List.lookup, beq_false_of_ne hne]; exact ihtl hl.2
        exact h c.names hb.clean
      simp only [q0, g0, Scale.Cursor.start, Unroll.enter, Scale.Cursor.frame,
        PutCut.stepOf, lookup_cons_ne (by decide : PutCut.stepName ≠ `row), hnone]
    have hplan0 : q0.putDone.putBlockPlan (Agent.thread (k6Cta r pid) 0 0) args = .ok (⟨srcFn v, dstFn v, 8⟩, 8) :=
      hplan v hv c.names rfl rfl hb
    have hres0 : q0.resolveCutWithPutBlock putStmt ctx.agent layout =
        .ok (.emitGroup ⟨k6Thread r pid, .access .load (PutCut.shift (srcFn v) 0) .plain, .noValue⟩ []
          (PutCut.loadResult (q0.putNext putStmt 1))) := by
      rw [hput, hag]
      unfold Scale.Cursor.resolveCutWithPutBlock Scale.Cursor.resolvePutBlock
      simp only [k6Thread, Bind.bind, Except.bind, Pure.pure, Except.pure, hth0,
        show (0 : Nat) < 1 by decide, ↓reduceIte, hplan0, hst0]
      unfold PutBlockCut.step
      have helems : PutBlockCut.elems 1 8 8 0 = List.range 8 := by decide
      simp [helems, PutBlockCut.row_args, Pure.pure, Except.pure]
    unfold Unroll.checkWith
    let pr := Nested.resume c [putStmt]
    have hprRest : pr.rest = [putStmt] := by
      unfold Scale.Cursor.rest
      change List.dropWhile (fun x => !Scale.Cursor.site c.signals x) [putStmt] = _
      simp [hsig, hputSite]
    have hprEq : Nested.resume pr pr.rest = pr := by rw [hprRest]; rfl
    change (fun _ => ()) <$> Unroll.cutInWith Cursor.resolveCutWithPutBlock ctx layout pr g0 = .ok ()
    rw [← hprEq, Unroll.cutInWith_rest]
    simp only [pr, Scale.Cursor.cutAfterWith, Nested.resume, hterm, hsig, Scale.Cursor.rest,
      List.dropWhile, hputSite, Bool.not_true]
    change (fun _ => ()) <$> q0.resolveCutWithPutBlock putStmt ctx.agent layout = .ok ()
    rw [hres0]; rfl
  have hloopStep : ∀ (K : Walk),
      (Unroll.walkS ctx [`signal] (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx layout c)
        (k6DynLoop putStmt) (nextStmt :: rest) K (Ops.libraryAt ctx.mode ctx.support ctx.rounding)).run
        (c.frame (.single default)) =
      (Unroll.dynK ctx [`signal] (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx layout c)
        `row [putStmt]
        (Unroll.walkL ctx [`signal] (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx layout c)
          [putStmt] [] (Walk.leaf (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx layout c []) []))
        (nextStmt :: rest) K (List.range nrows)).run (c.frame (.single default)) := by
    intro K
    rw [k6DynLoop, Unroll.walkS.eq_def]
    simp only [Unroll.plain,
      show Unroll.stop [`signal] (.loop [`row] `T.serial [.pos (.ident `num_rows_cur_block)] [putStmt]) = Bool.false from hloopNotStop,
      Bool.false_eq_true, ↓reduceIte,
      show Unroll.dynamicCells? (Unroll.threadScalarCells ctx.allocs) [`signal]
        (.loop [`row] `T.serial [.pos (.ident `num_rows_cur_block)] [putStmt]) = some (lform, `row, [putStmt]) from hdyn,
      Walk.cond, hplanDyn, Bind.bind, Except.bind]
  have hnoStopC : Macro.anyNestedList (Scale.Cursor.site c.signals) c.code = Bool.false →
      Macro.anyNestedList (Unroll.stop c.signals) c.code = Bool.false :=
    fun h => absurd h (by rw [hnestC]; decide)
  interval_cases nrows
  · -- `nrows = 0`: skips loop directly to `nextStmt :: rest`
    simp only [List.range_zero, List.flatMap_nil, List.nil_append]
    have hcont := hnext c.names rfl rfl hb
    obtain ⟨nx, hcutOk⟩ := follows_check_ok (c' := { c with todo := nextStmt :: rest })
      hpend hterm rfl (by rw [hsig]; exact hstopNext) (Or.inl (by rw [hsig]; exact hnextSite)) hne hcont
    have hcheck : Unroll.checkWith Cursor.resolveCutWithPutBlock ctx layout c (nextStmt :: rest)
        (c.frame (.single default)) = .ok () := by
      unfold Unroll.checkWith
      rw [cutInWith_cursor_irrel Cursor.resolveCutWithPutBlock ctx layout
        (Nested.resume c (nextStmt :: rest)) (Nested.resume { c with todo := nextStmt :: rest } (nextStmt :: rest))
        (c.frame (.single default)) rfl rfl rfl]
      exact congrArg (fun x => (fun _ => ()) <$> x) hcutOk
    have hrun0 : (Unroll.walkWithPutBlock ctx layout c).run (c.frame (.single default)) =
        .ok (c.frame (.single default), nextStmt :: rest) := by
      unfold Unroll.walkWithPutBlock Unroll.walkWith
      rw [if_pos hnestC]
      simp only [hpend, htodo, hsig, LocalWord.writeback, Walk.seq, Fx.ok, Bind.bind, Except.bind]
      rw [Unroll.walkL, List.append_nil, hloopStep]
      simp only [List.range_zero, Unroll.dynK, Unroll.walkL, List.append_nil]
      rw [Unroll.walkS.eq_def]
      cases nextStmt <;> simp [Unroll.plain, hstopNext, Walk.leaf, hcheck]
    exact follows_of_pure_prefix halloc hpend hterm hpureC hnoStopC (by rw [hsig]; exact hstopNext)
      (Or.inl (by rw [hsig]; exact hnextSite)) hrun0 hcont
  · -- `nrows = 1`: enters `Unroll.unit `row 0 [putStmt] :: nextStmt :: rest`
    simp only [show List.range 1 = [0] from rfl, List.flatMap_cons, List.flatMap_nil, List.append_nil]
    let cU0 : Scale.Cursor := { c with todo := Unroll.unit `row 0 [putStmt] :: nextStmt :: rest }
    have hcontU0 : Follows (Unroll.programWithPutBlock ctx layout) (k6Thread r pid)
        (.ok cU0) (k6CopyActs (srcFn 0) (dstFn 0) 8 ++ acts) none := by
      refine k6_putBlock_unit_follows (v := 0) hag (by omega) hput hcoords
        (hplan 0 (by omega) c.names rfl rfl hb)
        (hplan 0 (by omega) nsN hloN husN hbN)
        hfixedRow rfl hpend hterm hsig hb ?_
      exact k6_empty_unit_skip halloc (by omega) hpend hterm hsig hfixedRow rfl hpureRest hstopNext
        (Or.inl hnextSite) hne (hnext nsN hloN husN hbN)
    have hne0 : k6CopyActs (srcFn 0) (dstFn 0) 8 ++ acts ≠ [] := by intro h; simp [k6CopyActs, List.range_succ] at h
    have hnestU0 : Macro.anyNestedList (Scale.Cursor.site cU0.signals) cU0.code = Bool.true := by
      simpa [cU0, hsig, Scale.Cursor.code] using hunitNest 0
    obtain ⟨nx, hcutOk⟩ := follows_check_ok (c' := cU0) hpend hterm rfl
      (by rw [show cU0.signals = [`signal] from hsig]; exact hunitStop 0 (by omega))
      (Or.inr hnestU0) hne0 hcontU0
    have hcheck : Unroll.checkWith Cursor.resolveCutWithPutBlock ctx layout c
        (Unroll.unit `row 0 [putStmt] :: nextStmt :: rest) (c.frame (.single default)) = .ok () := by
      unfold Unroll.checkWith
      rw [cutInWith_cursor_irrel Cursor.resolveCutWithPutBlock ctx layout
        (Nested.resume c (Unroll.unit `row 0 [putStmt] :: nextStmt :: rest))
        (Nested.resume cU0 (Unroll.unit `row 0 [putStmt] :: nextStmt :: rest))
        (c.frame (.single default)) rfl rfl rfl]
      exact congrArg (fun x => (fun _ => ()) <$> x) hcutOk
    have hrun1 : (Unroll.walkWithPutBlock ctx layout c).run (c.frame (.single default)) =
        .ok (c.frame (.single default), Unroll.unit `row 0 [putStmt] :: nextStmt :: rest) := by
      unfold Unroll.walkWithPutBlock Unroll.walkWith
      rw [if_pos hnestC]
      simp only [hpend, htodo, hsig, LocalWord.writeback, Walk.seq, Fx.ok, Bind.bind, Except.bind]
      rw [Unroll.walkL, List.append_nil, hloopStep]
      simp only [show List.range 1 = [0] from rfl, Unroll.dynK, Unroll.scopeW, Bind.bind, Except.bind]
      rw [Unroll.walkL, List.append_nil]
      have hwb := hwbOk 0 (by omega)
      have hputW : (Unroll.walkS ctx [`signal] (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx layout c)
          putStmt [] (Unroll.walkL ctx [`signal] (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx layout c) [] []
            (Walk.leaf (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx layout c []) []))
          (Ops.libraryAt ctx.mode ctx.support ctx.rounding)).run
          (Unroll.enter (c.frame (.single default)) `row 0) =
          .ok (Unroll.enter (c.frame (.single default)) `row 0, [putStmt]) := by
        rw [hput, Unroll.walkS.eq_def]
        simp only [Unroll.plain, show Unroll.stop [`signal] (.invoke `T.put_block args) = Bool.true from by rw [← hput]; exact hputStop,
          ↓reduceIte, Walk.leaf, show Unroll.checkWith Cursor.resolveCutWithPutBlock ctx layout c [.invoke `T.put_block args]
            (Unroll.enter (c.frame (.single default)) `row 0) = .ok () from by rw [← hput]; exact hwb]
        rfl
      rw [hputW]
      simp only [Bind.bind, Except.bind, Unroll.iterCont, hputSite, hputReb, Bool.and_self, Bool.true_or,
        ↓reduceIte, Walk.cond]
      erw [hscopeStop 0]
      simp only [Unroll.units, List.map_nil, List.nil_append, Walk.leaf]
      erw [hcheck]
      rfl
    exact follows_of_pure_prefix halloc hpend hterm hpureC hnoStopC (by rw [hsig]; exact hunitStop 0 (by omega))
      (Or.inr (by simpa [cU0, hsig] using hnestU0)) hrun1 hcontU0
  · -- `nrows = 2`: enters `Unroll.unit `row 0 [putStmt] :: Unroll.unit `row 1 [putStmt] :: nextStmt :: rest`
    simp only [show List.range 2 = [0, 1] from rfl, List.flatMap_cons, List.flatMap_nil, List.append_nil,
      List.append_assoc]
    let cU1 : Scale.Cursor := { c with names := nsN, todo := Unroll.unit `row 1 [putStmt] :: nextStmt :: rest }
    have hcontU1 : Follows (Unroll.programWithPutBlock ctx layout) (k6Thread r pid)
        (.ok cU1) (k6CopyActs (srcFn 1) (dstFn 1) 8 ++ acts) none := by
      have hnsN_eq : Unroll.loweringNames nsN ++ Unroll.userNames nsN = nsN := by rw [hloN, husN]
      refine k6_putBlock_unit_follows (v := 1) hag (by omega) hput hcoords
        (hplan 1 (by omega) nsN hloN husN hbN)
        (by rw [hnsN_eq]; exact hplan 1 (by omega) nsN hloN husN hbN)
        hfixedRow rfl hpend hterm hsig hbN ?_
      have hrew : ({ cU1 with
          names := Unroll.loweringNames cU1.names ++ Unroll.userNames cU1.names,
          todo := Unroll.unit `row 1 [] :: nextStmt :: rest } : Scale.Cursor) =
          { c with names := nsN, todo := Unroll.unit `row 1 [] :: nextStmt :: rest } := by
        simp [cU1, hnsN_eq]
      rw [hrew]
      exact k6_empty_unit_skip halloc (by omega) hpend hterm hsig hfixedRow rfl hpureRest hstopNext
        (Or.inl hnextSite) hne (hnext nsN hloN husN hbN)
    let cU01 : Scale.Cursor :=
      { c with todo := Unroll.unit `row 0 [putStmt] :: Unroll.unit `row 1 [putStmt] :: nextStmt :: rest }
    have hne1 : k6CopyActs (srcFn 1) (dstFn 1) 8 ++ acts ≠ [] := by intro h; simp [k6CopyActs, List.range_succ] at h
    have hnestU1 : Macro.anyNestedList (Scale.Cursor.site [`signal]) cU1.code = Bool.true := by
      simpa [cU1, hsig, Scale.Cursor.code] using hunitNest 1
    have hcontU01 : Follows (Unroll.programWithPutBlock ctx layout) (k6Thread r pid)
        (.ok cU01) (k6CopyActs (srcFn 0) (dstFn 0) 8 ++ (k6CopyActs (srcFn 1) (dstFn 1) 8 ++ acts)) none := by
      refine k6_putBlock_unit_follows (v := 0) hag (by omega) hput hcoords
        (hplan 0 (by omega) c.names rfl rfl hb)
        (hplan 0 (by omega) nsN hloN husN hbN)
        hfixedRow rfl hpend hterm hsig hb ?_
      exact k6_empty_unit_skip halloc (by omega) hpend hterm hsig hfixedRow rfl
        (by simp only [pureStmts, hunitPure 1, Bool.true_and]; exact hpureRest)
        (hunitStop 1 (by omega)) (Or.inr hnestU1) hne1 hcontU1
    have hne01 : k6CopyActs (srcFn 0) (dstFn 0) 8 ++ (k6CopyActs (srcFn 1) (dstFn 1) 8 ++ acts) ≠ [] := by
      intro h; simp [k6CopyActs, List.range_succ] at h
    have hnestU01 : Macro.anyNestedList (Scale.Cursor.site cU01.signals) cU01.code = Bool.true := by
      have hns : Scale.Cursor.site [`signal] (Unroll.unit `row 0 [putStmt]) = Bool.false := rfl
      rw [Scale.Cursor.code, show cU01.signals = [`signal] from hsig]
      change Macro.anyNestedList (Scale.Cursor.site [`signal])
        (List.takeWhile (fun s => !Scale.Cursor.site [`signal] s)
          (Unroll.unit `row 0 [putStmt] :: Unroll.unit `row 1 [putStmt] :: nextStmt :: rest)) = Bool.true
      rw [List.takeWhile, hns]
      simp only [Bool.not_false, Macro.anyNestedList, Macro.anyNested, Unroll.unit, hputNest, Bool.true_or, Bool.or_true]
    obtain ⟨nx, hcutOk⟩ := follows_check_ok (c' := cU01) hpend hterm rfl
      (by rw [show cU01.signals = [`signal] from hsig]; exact hunitStop 0 (by omega))
      (Or.inr hnestU01) hne01 hcontU01
    have hcheck : Unroll.checkWith Cursor.resolveCutWithPutBlock ctx layout c
        (Unroll.unit `row 0 [putStmt] :: Unroll.unit `row 1 [putStmt] :: nextStmt :: rest)
        (c.frame (.single default)) = .ok () := by
      unfold Unroll.checkWith
      rw [cutInWith_cursor_irrel Cursor.resolveCutWithPutBlock ctx layout
        (Nested.resume c (Unroll.unit `row 0 [putStmt] :: Unroll.unit `row 1 [putStmt] :: nextStmt :: rest))
        (Nested.resume cU01 (Unroll.unit `row 0 [putStmt] :: Unroll.unit `row 1 [putStmt] :: nextStmt :: rest))
        (c.frame (.single default)) rfl rfl rfl]
      exact congrArg (fun x => (fun _ => ()) <$> x) hcutOk
    have hrun2 : (Unroll.walkWithPutBlock ctx layout c).run (c.frame (.single default)) =
        .ok (c.frame (.single default),
          Unroll.unit `row 0 [putStmt] :: Unroll.unit `row 1 [putStmt] :: nextStmt :: rest) := by
      unfold Unroll.walkWithPutBlock Unroll.walkWith
      rw [if_pos hnestC]
      simp only [hpend, htodo, hsig, LocalWord.writeback, Walk.seq, Fx.ok, Bind.bind, Except.bind]
      rw [Unroll.walkL, List.append_nil, hloopStep]
      simp only [show List.range 2 = [0, 1] from rfl, Unroll.dynK, Unroll.scopeW, Bind.bind, Except.bind]
      rw [Unroll.walkL, List.append_nil]
      have hwb := hwbOk 0 (by omega)
      have hputW : (Unroll.walkS ctx [`signal] (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx layout c)
          putStmt [] (Unroll.walkL ctx [`signal] (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx layout c) [] []
            (Walk.leaf (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx layout c []) []))
          (Ops.libraryAt ctx.mode ctx.support ctx.rounding)).run
          (Unroll.enter (c.frame (.single default)) `row 0) =
          .ok (Unroll.enter (c.frame (.single default)) `row 0, [putStmt]) := by
        rw [hput, Unroll.walkS.eq_def]
        simp only [Unroll.plain, show Unroll.stop [`signal] (.invoke `T.put_block args) = Bool.true from by rw [← hput]; exact hputStop,
          ↓reduceIte, Walk.leaf, show Unroll.checkWith Cursor.resolveCutWithPutBlock ctx layout c [.invoke `T.put_block args]
            (Unroll.enter (c.frame (.single default)) `row 0) = .ok () from by rw [← hput]; exact hwb]
        rfl
      rw [hputW]
      simp only [Bind.bind, Except.bind, Unroll.iterCont, hputSite, hputReb, Bool.and_self, Bool.true_or,
        ↓reduceIte, Walk.cond]
      erw [hscopeStop 0]
      simp only [Unroll.units, List.map_cons, List.map_nil, List.cons_append, List.nil_append, Walk.leaf]
      erw [hcheck]
      rfl
    exact follows_of_pure_prefix halloc hpend hterm hpureC hnoStopC (by rw [hsig]; exact hunitStop 0 (by omega))
      (Or.inr (by simpa [cU01, hsig] using hnestU01)) hrun2 hcontU01

/-- Step a single pure non-site, non-nested statement `s0` before a nested-site tail `ss`:
`c` and `c' := { c with names := f'.names, fixed := f'.fixed, floats := f'.floats, todo := ss }`
have identical `walkWithPutBlock`, segment, and `next`, so `Follows ... c' → Follows ... c`. -/
private theorem follows_of_pure_stmt {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {a : Agent} {c : Scale.Cursor} {s0 : Statement} {ss : List Statement}
    {ns' : List (Name × Expr.Scalar)} {acts : List K6Act} {pend : Option MemCell}
    (hpend : c.pending = none) (_hterm : c.terminal = none)
    (htodo : c.todo = s0 :: ss)
    (hs0NotSite : Scale.Cursor.site c.signals s0 = Bool.false)
    (hs0NotStop : Unroll.stop c.signals s0 = Bool.false)
    (hs0NotDyn : Unroll.dynamicCells? (Unroll.threadScalarCells ctx.allocs) c.signals s0 = none)
    (hs0NotNest : Macro.anyNested (Unroll.stop c.signals) s0 = Bool.false)
    (hs0NotBranch : ∀ cond y n, s0 ≠ .branch cond y n)
    (hs0Fx : ∀ σ,
      (stmtFx ctx s0).run (c.frame σ) = .ok ({ c with names := ns', todo := ss }.frame σ) ∧
      (stmtFx ctx s0).reads (c.frame σ) = ∅ ∧
      (stmtFx ctx s0).writes (c.frame σ) = ∅)
    (hnest' : Macro.anyNestedList (Scale.Cursor.site c.signals)
      ({ c with names := ns', todo := ss } : Scale.Cursor).code = Bool.true)
    (hnext : Follows (Unroll.programWithPutBlock ctx layout) a
      (.ok { c with names := ns', todo := ss }) acts pend) :
    Follows (Unroll.programWithPutBlock ctx layout) a (.ok c) acts pend := by
  let c' : Scale.Cursor := { c with names := ns', todo := ss }
  have hnest : Macro.anyNestedList (Scale.Cursor.site c.signals) c.code = Bool.true := by
    rw [Scale.Cursor.code, htodo, List.takeWhile, hs0NotSite]
    simp only [Bool.not_false, Macro.anyNestedList]
    have hc'code : c'.code = List.takeWhile (fun s => !Scale.Cursor.site c.signals s) ss := rfl
    rw [← hc'code, hnest', Bool.or_true]
  have hchkEq : ∀ r f,
      Unroll.checkWith Cursor.resolveCutWithPutBlock ctx layout c r f =
      Unroll.checkWith Cursor.resolveCutWithPutBlock ctx layout c' r f := by
    intro r f
    unfold Unroll.checkWith
    congr 1
    exact cutInWith_cursor_irrel Cursor.resolveCutWithPutBlock ctx layout
      (Nested.resume c r) (Nested.resume c' r) f rfl rfl rfl
  have hwalkEq : ∀ σ,
      (Unroll.walkWithPutBlock ctx layout c).run (c.frame σ) =
        (Unroll.walkWithPutBlock ctx layout c').run (c'.frame σ) ∧
      (Unroll.walkWithPutBlock ctx layout c).reads (c.frame σ) =
        (Unroll.walkWithPutBlock ctx layout c').reads (c'.frame σ) ∧
      (Unroll.walkWithPutBlock ctx layout c).writes (c.frame σ) =
        (Unroll.walkWithPutBlock ctx layout c').writes (c'.frame σ) := by
    intro σ
    obtain ⟨hfxRun, hfxRd, hfxWr⟩ := hs0Fx σ
    have hfnEq : Unroll.checkWith Cursor.resolveCutWithPutBlock ctx layout c =
        Unroll.checkWith Cursor.resolveCutWithPutBlock ctx layout c' := by
      funext r f; exact hchkEq r f
    unfold Unroll.walkWithPutBlock Unroll.walkWith
    rw [if_pos hnest, if_pos hnest']
    simp only [hpend, htodo, c', LocalWord.writeback, Walk.seq, Walk.fx, Fx.seq, Fx.ok,
      Bind.bind, Except.bind, Set.empty_union, Unroll.walkL, hfnEq]
    rw [Unroll.walkS.eq_def]
    cases s0 with
    | branch cond y n => exact absurd rfl (hs0NotBranch cond y n)
    | _ =>
      simp only [Unroll.plain, hs0NotStop, Bool.false_eq_true, ↓reduceIte, hs0NotDyn, hs0NotNest,
        Walk.seq, Walk.fx, Fx.seq, hfxRun, hfxRd, hfxWr, Bind.bind, Except.bind, Set.empty_union]
      exact ⟨rfl, rfl, rfl⟩
  have hEq : ∀ σ,
      ((Unroll.programWithPutBlock ctx layout).segment (.ok c)).run σ =
        ((Unroll.programWithPutBlock ctx layout).segment (.ok c')).run σ ∧
      ((Unroll.programWithPutBlock ctx layout).segment (.ok c)).reads σ =
        ((Unroll.programWithPutBlock ctx layout).segment (.ok c')).reads σ ∧
      ((Unroll.programWithPutBlock ctx layout).segment (.ok c)).writes σ =
        ((Unroll.programWithPutBlock ctx layout).segment (.ok c')).writes σ ∧
      (Unroll.programWithPutBlock ctx layout).next (.ok c) σ =
        (Unroll.programWithPutBlock ctx layout).next (.ok c') σ := by
    intro σ
    obtain ⟨h1, h2, h3⟩ := hwalkEq σ
    refine ⟨?_, h2, h3, ?_⟩
    · change (Prod.fst <$> (Unroll.walkWithPutBlock ctx layout c).run (c.frame σ)).toOption.map (·.memory) = _
      rw [h1]; rfl
    · change ((Unroll.walkWithPutBlock ctx layout c).run (c.frame σ) >>= fun fr =>
          Unroll.cutInWithPutBlock ctx layout (Nested.resume c fr.2) fr.1).toOption.getD .finish =
        ((Unroll.walkWithPutBlock ctx layout c').run (c'.frame σ) >>= fun fr =>
          Unroll.cutInWithPutBlock ctx layout (Nested.resume c' fr.2) fr.1).toOption.getD .finish
      rw [h1]
      cases hres : (Unroll.walkWithPutBlock ctx layout c').run (c'.frame σ) with
      | error e => rfl
      | ok fr =>
        change (Unroll.cutInWithPutBlock ctx layout (Nested.resume c fr.2) fr.1).toOption.getD .finish =
          (Unroll.cutInWithPutBlock ctx layout (Nested.resume c' fr.2) fr.1).toOption.getD .finish
        unfold Unroll.cutInWithPutBlock
        exact congrArg (fun x => x.toOption.getD .finish)
          (cutInWith_cursor_irrel Cursor.resolveCutWithPutBlock ctx layout
            (Nested.resume c fr.2) (Nested.resume c' fr.2) fr.1 rfl rfl rfl)
  cases hnext with
  | finish h =>
    refine .finish fun σ => ?_
    obtain ⟨h1, h2, h3, h4⟩ := hEq σ
    obtain ⟨g1, g2, g3, g4⟩ := h σ
    exact ⟨h1.trans g1, h2.trans g2, h3.trans g3, h4.trans g4⟩
  | stepNonLoad hm hnl h hk =>
    refine .stepNonLoad hm hnl (fun σ => ?_) hk
    obtain ⟨h1, h2, h3, h4⟩ := hEq σ
    obtain ⟨g1, g2, g3, g4⟩ := h σ
    exact ⟨h1.trans g1, h2.trans g2, h3.trans g3, h4.trans g4⟩
  | stepLoad h hk =>
    refine .stepLoad (fun σ => ?_) hk
    obtain ⟨h1, h2, h3, h4⟩ := hEq σ
    obtain ⟨g1, g2, g3, g4⟩ := h σ
    exact ⟨h1.trans g1, h2.trans g2, h3.trans g3, h4.trans g4⟩

/-- Pure post-Segment-1 statement list of K6 Dispatch (`MODE = 0`), parameterized by exit scopes/semantics. -/
def k6DispPureTail (sScope wScope wSem : String) : List Statement :=
  [k6DynLoop k6DispPut1Stmt, k6SyncStmt, k6DispDstRowAssign, k6DynLoop k6DispPut2Stmt,
   k6DispPutSplitsStmt] ++ k6ExitStmts sScope wScope wSem

/-- Pure post-Segment-1 statement list of K6 Combine (`MODE = 1`), parameterized by exit scopes/semantics. -/
def k6CombPureTail (sScope wScope wSem : String) : List Statement :=
  [k6DynLoop k6CombPut1Stmt, k6SyncStmt, k6DynLoop k6CombPut2Stmt] ++ k6ExitStmts sScope wScope wSem

/-- Helper: `Unroll.headerAdmitted []` holds for any K6 `T.put_block` dynamic `num_rows_cur_block` loop. -/
private theorem k6_headerAdmitted_put (sBuf dBuf sVar dVar : Name) (dstPe : Value)
    (hpe : Unroll.valueWritesCell [] dstPe = Bool.false ∧ Unroll.dstTouchesCell [] dstPe = Bool.false) :
    let putStmt : Statement := .invoke `T.put_block
      [.pos (.call `T.address_of [.pos (.index sBuf [.atIndex (.binary .add (.ident sVar) (.ident `row)), .atIndex (.integer 0)])]),
       .pos (.call `T.address_of [.pos (.index dBuf [.atIndex (.binary .add (.ident dVar) (.ident `row)), .atIndex (.integer 0)])]),
       .pos (.integer 8), .keyword `dst_pe dstPe]
    Unroll.headerAdmitted []
      ⟨.serial, [⟨`row, .integer 0, .ident `num_rows_cur_block, .integer 1⟩], [putStmt]⟩ [putStmt] = Bool.true := by
  intro putStmt
  unfold Unroll.headerAdmitted
  have hc : Unroll.headerCellsVs (loopValues ⟨.serial, [⟨`row, .integer 0, .ident `num_rows_cur_block, .integer 1⟩], [putStmt]⟩) = some [] := by
    simp [loopValues, Unroll.headerCellsVs, Unroll.headerCellsV]
  rw [hc]
  simp only [List.all_nil, Bool.true_and, Unroll.writesCellL, Unroll.writesCellS, Bool.or_false, Bool.not_eq_true',
    putStmt, Unroll.argsWriteCell, Unroll.valueWritesCell, Unroll.indicesWriteCell, hpe.1]
  have hi : ∀ (b x : Name), Unroll.dstTouchesCell []
      (.index b [.atIndex (.binary .add (.ident x) (.ident `row)), .atIndex (.integer 0)]) = Bool.false :=
    fun b x => by simp [Unroll.dstTouchesCell]
  have ha : ∀ (b x : Name), Unroll.dstTouchesCell []
      (.call `T.address_of [.pos (.index b [.atIndex (.binary .add (.ident x) (.ident `row)), .atIndex (.integer 0)])]) = Bool.false :=
    fun b x => by simp [Unroll.dstTouchesCell]
  have h8 : Unroll.dstTouchesCell [] (.integer 8) = Bool.false := by simp [Unroll.dstTouchesCell]
  rw [Bool.or_eq_false_iff]
  refine ⟨?_, ?_⟩
  · conv_lhs => whnf
    dsimp only
    erw [ha sBuf sVar]
    conv_lhs => whnf
    dsimp only
    erw [ha dBuf dVar]
    conv_lhs => whnf
    dsimp only
    erw [h8]
    conv_lhs => whnf
    dsimp only
    erw [hpe.2]
    rfl
  · rw [Bool.or_eq_false_iff]
    refine ⟨?_, ?_⟩
    · conv_lhs => whnf
      dsimp only
      erw [hi sBuf sVar]
      conv_lhs => whnf
    · conv_lhs => whnf
      dsimp only
      erw [hi dBuf dVar]
      conv_lhs => whnf

/-- Complete tail `Follows` for K6 Dispatch (works for standard, GPU-scope, and Volatile-wait launches!). -/
private theorem k6_dispTail_follows {ctx : Worker}
    {r pid : Nat} {sScope wScope wSem : String} {sm wm : Dist.Mode}
    {c : Scale.Cursor}
    (hr : r < 2) (hpid : pid < 2)
    (hag : ctx.agent = k6Thread r pid) (halloc : ctx.allocs = []) (_hmode : ctx.mode = .tileScale)
    (hfixedRow : `row ∉ c.fixed) (hfixedDst : `dst_row_base ∉ c.fixed)
    (htodo : c.todo = k6DispPureTail sScope wScope wSem)
    (hpend : c.pending = none) (hterm : c.terminal = none) (hsig : c.signals = [`signal])
    (hb : K6BaseNames r pid 0 c.names)
    (hsend : c.names.lookup `send_tensor = some (.region ⟨⟨.global r, bufReg `send_tensor, 0⟩, Expr.denseAxes [2, 8], .bf16, Bool.false⟩))
    (hdsrc : c.names.lookup `data_src = some (.region ⟨⟨.global r, bufReg `data_src, 0⟩, Expr.denseAxes [2, 8], .bf16, Bool.false⟩))
    (hddst : c.names.lookup `data_dst = some (.region ⟨⟨.global r, bufReg `data_dst, 0⟩, Expr.denseAxes [8, 8], .bf16, Bool.false⟩))
    (hssrc : c.names.lookup `splits_src = some (.region ⟨⟨.global r, bufReg `splits_src, 0⟩, Expr.denseAxes [8], .int, Bool.false⟩))
    (hsdst : c.names.lookup `splits_dst = some (.region ⟨⟨.global r, bufReg `splits_dst, 0⟩, Expr.denseAxes [16], .int, Bool.false⟩))
    (hmst : c.names.lookup `m_st = some (.integer (k6DispCumsum r (3 * pid)).toNat))
    (hnr : c.names.lookup `num_rows_cur_block = some (.integer (k6DispCumsum r (3 * pid + 3) - k6DispCumsum r (3 * pid)).toNat))
    (hssb : c.names.lookup `split_src_base = some (.integer (pid * 4)))
    (hsdb : c.names.lookup `split_dst_base = some (.integer (r * 4)))
    (hnoDst : c.names.lookup `dst_row_base = none)
    (hlowSt : Mem.lower .tileScale71e7145 .st sScope "release" (MemCut.args (k6Thread r pid) (sigAddr pid r)) =
      some (.lanes [[.access .store (sigAddr pid r) sm]]))
    (hlowWt : Comm.lowerWait .eq wScope wSem { MemCut.args (k6Thread r pid) (sigAddr r pid) with value := 2 } =
      some (.events [.wait (.word (sigAddr r pid)) .eq 2 wm])) :
    Follows (Unroll.programWithPutBlock ctx k6SignalRegion) (k6Thread r pid)
      (.ok c) (k6DispActs sm wm r pid) none := by
  let mSt := (k6DispCumsum r (3 * pid)).toNat
  let nRows := (k6DispCumsum r (3 * pid + 3) - k6DispCumsum r (3 * pid)).toNat
  have hbounds : nRows ≤ 2 ∧ mSt + nRows ≤ 2 := by
    have : r = 0 ∨ r = 1 := by omega
    have : pid = 0 ∨ pid = 1 := by omega
    rcases ‹r = 0 ∨ r = 1› with rfl | rfl <;> rcases ‹pid = 0 ∨ pid = 1› with rfl | rfl <;>
      simp [mSt, nRows, k6DispCumsum]
  have hlookupKeep : ∀ (k : Name), isLoweringName k = Bool.false →
      ∀ (ns : List (Name × Expr.Scalar)), Unroll.userNames ns = Unroll.userNames c.names →
      ns.lookup k = c.names.lookup k := by
    intro k hk ns hus
    have h1 := lookup_user_append hk [] ns
    have h2 := lookup_user_append hk [] c.names
    simp only [Unroll.loweringNames, List.filter_nil, List.nil_append] at h1 h2
    rw [← h1, hus, h2]
  have hsyncSite : Scale.Cursor.site [`signal] k6SyncStmt = Bool.true := by
    simp [k6SyncStmt, Scale.Cursor.site, Elab.isSyncCall, syncSignature?]
  have hsyncStop : Unroll.stop [`signal] k6SyncStmt = Bool.true := by simp [Unroll.stop, hsyncSite]
  have hsplSite : Scale.Cursor.site [`signal] k6DispPutSplitsStmt = Bool.true := by
    simp [k6DispPutSplitsStmt, Scale.Cursor.site, Elab.isSyncCall, syncSignature?]
  have hsplStop : Unroll.stop [`signal] k6DispPutSplitsStmt = Bool.true := by simp [Unroll.stop, hsplSite]
  have hpureExit : pureStmts [`signal] (k6ExitStmts sScope wScope wSem) = Bool.true := by
    have hst : Scale.Cursor.site [`signal] (k6StStmt sScope) = Bool.true := by
      simp [k6StStmt, Scale.Cursor.site, Elab.isSyncCall, syncSignature?]
    have hwt : Scale.Cursor.site [`signal] (k6WaitStmt wScope wSem) = Bool.true := by
      simp [k6WaitStmt, Scale.Cursor.site, Elab.isSyncCall, syncSignature?]
    have hstP : pureStmt [`signal] (k6StStmt sScope) = Bool.true := by unfold pureStmt; simp [hst]
    have hwtP : pureStmt [`signal] (k6WaitStmt wScope wSem) = Bool.true := by unfold pureStmt; simp [hwt]
    have hsyP : pureStmt [`signal] k6SyncStmt = Bool.true := by unfold pureStmt; simp [hsyncSite]
    simp [k6ExitStmts, pureStmts, pureStmt, pureVal, hstP, hwtP, hsyP]
  have hput2Site : Scale.Cursor.site [`signal] k6DispPut2Stmt = Bool.true := by
    simp [k6DispPut2Stmt, Scale.Cursor.site, Elab.isSyncCall, syncSignature?]
  have hpureAfterSync : pureStmts [`signal]
      (k6DispDstRowAssign :: k6DynLoop k6DispPut2Stmt :: k6DispPutSplitsStmt :: k6ExitStmts sScope wScope wSem) = Bool.true := by
    have hp2 : pureStmt [`signal] k6DispPut2Stmt = Bool.true := by unfold pureStmt; simp [hput2Site]
    have hps : pureStmt [`signal] k6DispPutSplitsStmt = Bool.true := by unfold pureStmt; simp [hsplSite]
    have hdl2 : pureStmt [`signal] (k6DynLoop k6DispPut2Stmt) = Bool.true := by
      have hlf : (k6DynLoop k6DispPut2Stmt).loopForm =
          .ok ⟨.serial, [⟨`row, .integer 0, .ident `num_rows_cur_block, .integer 1⟩], [k6DispPut2Stmt]⟩ := rfl
      have h1 : pureStmt [`signal] (k6DynLoop k6DispPut2Stmt) =
          (if Scale.Cursor.site [`signal] (k6DynLoop k6DispPut2Stmt) then Bool.true
           else match (k6DynLoop k6DispPut2Stmt).loopForm with
             | .ok l =>
               (match l.schedule with | .pipelined st => pureVal st | _ => Bool.true) &&
               l.ranges.all (fun r => pureVal r.start && pureVal r.stop && pureVal r.step) &&
               pureStmts [`signal] [k6DispPut2Stmt]
             | .error _ => Bool.false) := by rw [pureStmt.eq_def]; rfl
      rw [h1, show Scale.Cursor.site [`signal] (k6DynLoop k6DispPut2Stmt) = Bool.false from rfl, hlf]
      simp [pureVal, pureStmts, hp2]
    have hda : pureStmt [`signal] k6DispDstRowAssign = Bool.true := by
      have h1 : pureStmt [`signal] k6DispDstRowAssign =
          (if Scale.Cursor.site [`signal] k6DispDstRowAssign then Bool.true
           else pureVal (.binary .add (.binary .mul (.integer 0) (.binary .mul (.integer 2) (.integer 2)))
             (.binary .mul (.ident `rank) (.integer 2)))) := by rw [pureStmt.eq_def]; rfl
      rw [h1]; rfl
    simp only [pureStmts, hda, hdl2, hps, Bool.true_and]; exact hpureExit
  have hneAfter1 : k6SyncActs (k6Cta r pid) 0 ++
      ((List.range nRows).flatMap (fun row =>
          k6CopyActs (dataSrcAddr r ((mSt + row) * 8)) (dataDstAddr pid ((r * 2 + row) * 8)) 8) ++
        (k6CopyActs (splitsSrcAddr r (pid * 4)) (splitsDstAddr pid (r * 4)) 4 ++ k6ExitActs sm wm r pid 2)) ≠ [] := by
    intro h; simp [k6SyncActs] at h
  unfold k6DispActs
  simp only [List.append_assoc]
  refine k6_dynLoop_follows (nrows := nRows)
    (srcFn := fun row => sendAddr r ((mSt + row) * 8))
    (dstFn := fun row => dataSrcAddr r ((mSt + row) * 8))
    hag halloc hbounds.1 rfl rfl (k6_headerAdmitted_put _ _ _ _ _ ⟨by simp [Unroll.valueWritesCell], by simp [Unroll.dstTouchesCell]⟩) hfixedRow htodo hpend hterm hsig
    (by simp only [pureStmts, show pureStmt [`signal] k6SyncStmt = Bool.true from by unfold pureStmt; simp [hsyncSite], Bool.true_and]; exact hpureAfterSync)
    hsyncStop hsyncSite hb hnr ?_ hneAfter1 ?_
  · intro v hv ns _ hus hb'
    have hcl : PutCut.clear ((`row, .integer v) :: ns) = (`row, .integer v) :: ns := by
      simp only [PutCut.clear, List.filter_cons, show PutCut.reserved `row = Bool.false by decide,
        Bool.not_false, ↓reduceIte]
      exact congrArg _ hb'.clean
    exact k6_putBlockPlan_bf16 (sRows := 2) (dRows := 2) (sBase := mSt) (dBase := mSt) (v := v) (dstR := r)
      bufReg_ne rfl rfl hcl
      (by change ((`row, .integer v) :: ns).lookup `send_tensor = _; rw [lookup_cons_ne (by decide), hlookupKeep `send_tensor (by decide) ns hus]; exact hsend)
      (by change ((`row, .integer v) :: ns).lookup `data_src = _; rw [lookup_cons_ne (by decide), hlookupKeep `data_src (by decide) ns hus]; exact hdsrc)
      (by change ((`row, .integer v) :: ns).lookup `m_st = _; rw [lookup_cons_ne (by decide), hlookupKeep `m_st (by decide) ns hus]; exact hmst)
      (by change ((`row, .integer v) :: ns).lookup `m_st = _; rw [lookup_cons_ne (by decide), hlookupKeep `m_st (by decide) ns hus]; exact hmst)
      (by change ((`row, .integer v) :: ns).lookup `row = _; simp [List.lookup])
      (by omega) (by omega) (by omega) (by omega) (Or.inl ⟨rfl, rfl⟩)
  · intro ns1 hlo1 hus1 hb1
    refine k6_sync_follows hag rfl rfl hpend hterm hsig hb1 ?_
    let ns2 : List (Name × Expr.Scalar) :=
      (SyncCut.phaseName, .integer 2) :: (SyncCut.phaseName, .integer 1) :: ns1
    have hb2 : K6BaseNames r pid 2 ns2 := k6BaseNames_stepPhase (k6BaseNames_stepPhase hb1)
    have hus2 : Unroll.userNames ns2 = Unroll.userNames c.names := by
      simp only [ns2, userNames_cons_lowering (by decide : isLoweringName SyncCut.phaseName = Bool.true)]
      exact hus1
    let ns3 : List (Name × Expr.Scalar) := (`dst_row_base, .integer (r * 2)) :: ns2
    have hb3 : K6BaseNames r pid 2 ns3 := k6BaseNames_consUser hb2
      (by decide) (by decide) (by decide) (by decide) (by decide)
      (by decide) (by decide) (by decide) (by decide) (by decide)
    have hnotFixDst : c.fixed.contains `dst_row_base = Bool.false := by
      cases h : c.fixed.contains `dst_row_base
      · rfl
      · exact absurd (List.contains_iff_mem.mp h) hfixedDst
    let c2d : Scale.Cursor :=
      { c with
        names := ns2,
        todo := k6DispDstRowAssign :: k6DynLoop k6DispPut2Stmt :: k6DispPutSplitsStmt :: k6ExitStmts sScope wScope wSem }
    let c3d : Scale.Cursor :=
      { c with
        names := ns3,
        todo := k6DynLoop k6DispPut2Stmt :: k6DispPutSplitsStmt :: k6ExitStmts sScope wScope wSem }
    have hdstFx : ∀ σ,
        (stmtFx ctx k6DispDstRowAssign).run (c2d.frame σ) = .ok (c3d.frame σ) ∧
        (stmtFx ctx k6DispDstRowAssign).reads (c2d.frame σ) = ∅ ∧
        (stmtFx ctx k6DispDstRowAssign).writes (c2d.frame σ) = ∅ := by
      intro σ
      have hev : Expr.eval (c2d.frame σ) (.binary .add (.binary .mul (.integer 0) (.binary .mul (.integer 2) (.integer 2)))
          (.binary .mul (.ident `rank) (.integer 2))) = .ok (.integer ((r * 2 : Nat) : Int)) := by
        have hrk := eval_ident (c2d.frame σ) `rank (.integer r) hb2.rankVal
        have hmul2 : Expr.eval (c2d.frame σ) (.binary .mul (.ident `rank) (.integer 2)) = .ok (.integer ((r * 2 : Nat) : Int)) :=
          eval_bin_mul_nat (c2d.frame σ) (.ident `rank) (.integer 2) r 2 (by omega) (by omega) hrk (by rw [Expr.eval]; rfl)
        simpa using eval_bin_add_nat (c2d.frame σ) (.binary .mul (.integer 0) (.binary .mul (.integer 2) (.integer 2)))
          (.binary .mul (.ident `rank) (.integer 2)) 0 (r * 2) (by omega) (by omega) (eval_zero_mul_2_2 _) hmul2
      refine ⟨?_, ?_, ?_⟩
      · have hnoDst2 : ns2.lookup `dst_row_base = none := by
          rw [hlookupKeep `dst_row_base (by decide) ns2 hus2]; exact hnoDst
        unfold stmtFx k6DispDstRowAssign
        simp only [stepFx, Expr.step]
        rw [hev]
        conv_lhs => whnf
        simp only [c2d, c3d, Scale.Cursor.frame]
        cases h : List.instDecidableMemOfLawfulBEq `dst_row_base c.fixed with
        | isTrue ht => exact absurd ht hfixedDst
        | isFalse _ => simp [hnoDst2]; rfl
      · unfold stmtFx k6DispDstRowAssign
        simp [stepFx, Expr.stepReads, Expr.evalReads]
      · rfl
    have hnest2 : Macro.anyNestedList (Scale.Cursor.site c.signals) c3d.code = Bool.true := by
      rw [hsig, Scale.Cursor.code]
      have hns : Scale.Cursor.site [`signal] (k6DynLoop k6DispPut2Stmt) = Bool.false := rfl
      change Macro.anyNestedList (Scale.Cursor.site [`signal])
        (List.takeWhile (fun s => !Scale.Cursor.site [`signal] s)
          (k6DynLoop k6DispPut2Stmt :: k6DispPutSplitsStmt :: k6ExitStmts sScope wScope wSem)) = Bool.true
      rw [List.takeWhile, hns]
      have hp2N : Macro.anyNested (Scale.Cursor.site [`signal]) k6DispPut2Stmt = Bool.true := by
        have hinv : Macro.anyNested (Scale.Cursor.site [`signal]) k6DispPut2Stmt = Scale.Cursor.site [`signal] k6DispPut2Stmt := rfl
        rw [hinv]; exact hput2Site
      simp only [Bool.not_false, Macro.anyNestedList, Macro.anyNested, k6DynLoop, hp2N, Bool.true_or, Bool.or_true]
    refine follows_of_pure_stmt (c := c2d) hpend hterm rfl (by rw [show c2d.signals = [`signal] from hsig]; rfl)
      (by rw [show c2d.signals = [`signal] from hsig]; simp [Unroll.stop, Scale.Cursor.site, k6DispDstRowAssign, Unroll.unitHead?])
      (by rw [show c2d.signals = [`signal] from hsig]; rfl)
      (by rw [show c2d.signals = [`signal] from hsig]; simp [Macro.anyNested, Unroll.stop, Scale.Cursor.site, k6DispDstRowAssign, Unroll.unitHead?])
      (fun _ _ _ h => by cases h) hdstFx (by simpa [c2d, c3d, hsig] using hnest2) ?_
    have hneAfter2 : k6CopyActs (splitsSrcAddr r (pid * 4)) (splitsDstAddr pid (r * 4)) 4 ++ k6ExitActs sm wm r pid 2 ≠ [] := by
      intro h; simp [k6CopyActs, List.range_succ] at h
    refine k6_dynLoop_follows (nrows := nRows)
      (srcFn := fun row => dataSrcAddr r ((mSt + row) * 8))
      (dstFn := fun row => dataDstAddr pid ((r * 2 + row) * 8))
      hag halloc hbounds.1 rfl rfl (k6_headerAdmitted_put _ _ _ _ _ ⟨by simp [Unroll.valueWritesCell], by simp [Unroll.dstTouchesCell]⟩) hfixedRow rfl hpend hterm hsig
      (by simp only [pureStmts, show pureStmt [`signal] k6DispPutSplitsStmt = Bool.true from by unfold pureStmt; simp [hsplSite], Bool.true_and]; exact hpureExit)
      hsplStop hsplSite hb3
      (by rw [lookup_cons_ne (by decide), hlookupKeep `num_rows_cur_block (by decide) ns2 hus2]; exact hnr)
      ?_ hneAfter2 ?_
    · intro v hv ns _ hus hb'
      have hcl : PutCut.clear ((`row, .integer v) :: ns) = (`row, .integer v) :: ns := by
        simp only [PutCut.clear, List.filter_cons, show PutCut.reserved `row = Bool.false by decide,
          Bool.not_false, ↓reduceIte]
        exact congrArg _ hb'.clean
      have hlk3 : ∀ k, isLoweringName k = Bool.false → ns.lookup k = ns3.lookup k := by
        intro k hk
        have h1 := lookup_user_append hk [] ns
        have h2 := lookup_user_append hk [] ns3
        simp only [Unroll.loweringNames, List.filter_nil, List.nil_append] at h1 h2
        rw [← h1, hus, h2]
      exact k6_putBlockPlan_bf16 (sRows := 2) (dRows := 8) (sBase := mSt) (dBase := r * 2) (v := v) (dstR := pid)
        bufReg_ne rfl rfl hcl
        (by change ((`row, .integer v) :: ns).lookup `data_src = _; rw [lookup_cons_ne (by decide), hlk3 `data_src (by decide), lookup_cons_ne (by decide),
              hlookupKeep `data_src (by decide) ns2 hus2]; exact hdsrc)
        (by change ((`row, .integer v) :: ns).lookup `data_dst = _; rw [lookup_cons_ne (by decide), hlk3 `data_dst (by decide), lookup_cons_ne (by decide),
              hlookupKeep `data_dst (by decide) ns2 hus2]; exact hddst)
        (by change ((`row, .integer v) :: ns).lookup `m_st = _; rw [lookup_cons_ne (by decide), hlk3 `m_st (by decide), lookup_cons_ne (by decide),
              hlookupKeep `m_st (by decide) ns2 hus2]; exact hmst)
        (by change ((`row, .integer v) :: ns).lookup `dst_row_base = _; rw [lookup_cons_ne (by decide), hlk3 `dst_row_base (by decide)]; simp [ns3, List.lookup])
        (by change ((`row, .integer v) :: ns).lookup `row = _; simp [List.lookup])
        (by omega) (by omega) (by omega) (by omega)
        (Or.inr ⟨rfl, rfl, hpid,
          by change ((`row, .integer v) :: ns).lookup `pid = _; rw [lookup_cons_ne (by decide)]; exact hb'.pidVal,
          by change ((`row, .integer v) :: ns).lookup MemCut.ranksName = _; rw [lookup_cons_ne (by decide)]; exact hb'.ranks⟩)
    · intro ns4 _ hus4 hb4
      have hlk3 : ∀ k, isLoweringName k = Bool.false → ns4.lookup k = ns3.lookup k := by
        intro k hk
        have h1 := lookup_user_append hk [] ns4
        have h2 := lookup_user_append hk [] ns3
        simp only [Unroll.loweringNames, List.filter_nil, List.nil_append] at h1 h2
        rw [← h1, hus4, h2]
      refine k6_putBlock_top_follows (n := 4) (ch := 4) hag rfl ?_ (by decide) (by omega) rfl hpend hterm hsig hb4 ?_
      · exact k6_putBlockPlan_splits hpid hb4.clean
          (by change ns4.lookup `splits_src = _; rw [hlk3 `splits_src (by decide), lookup_cons_ne (by decide),
                hlookupKeep `splits_src (by decide) ns2 hus2]; exact hssrc)
          (by change ns4.lookup `splits_dst = _; rw [hlk3 `splits_dst (by decide), lookup_cons_ne (by decide),
                hlookupKeep `splits_dst (by decide) ns2 hus2]; exact hsdst)
          (by change ns4.lookup `split_src_base = _; rw [hlk3 `split_src_base (by decide), lookup_cons_ne (by decide),
                hlookupKeep `split_src_base (by decide) ns2 hus2]; exact hssb)
          (by change ns4.lookup `split_dst_base = _; rw [hlk3 `split_dst_base (by decide), lookup_cons_ne (by decide),
                hlookupKeep `split_dst_base (by decide) ns2 hus2]; exact hsdb)
          hb4.pidVal hb4.ranks (by omega) (by omega) (by omega) (by omega)
      · exact k6_exit_tail_follows hr hpid hag halloc _hmode rfl rfl rfl rfl rfl hb4 hlowSt hlowWt

/-- Complete tail `Follows` for K6 Combine (`MODE = 1`). -/
private theorem k6_combTail_follows {ctx : Worker}
    {r pid : Nat} {sScope wScope wSem : String} {sm wm : Dist.Mode}
    {c : Scale.Cursor}
    (hr : r < 2) (hpid : pid < 2)
    (hag : ctx.agent = k6Thread r pid) (halloc : ctx.allocs = []) (_hmode : ctx.mode = .tileScale)
    (hfixedRow : `row ∉ c.fixed)
    (htodo : c.todo = k6CombPureTail sScope wScope wSem)
    (hpend : c.pending = none) (hterm : c.terminal = none) (hsig : c.signals = [`signal])
    (hb : K6BaseNames r pid 0 c.names)
    (hsend : c.names.lookup `send_tensor = some (.region ⟨⟨.global r, bufReg `send_tensor, 0⟩, Expr.denseAxes [4, 8], .bf16, Bool.false⟩))
    (hdsrc : c.names.lookup `data_src = some (.region ⟨⟨.global r, bufReg `data_src, 0⟩, Expr.denseAxes [8, 8], .bf16, Bool.false⟩))
    (hddst : c.names.lookup `data_dst = some (.region ⟨⟨.global r, bufReg `data_dst, 0⟩, Expr.denseAxes [2, 8], .bf16, Bool.false⟩))
    (hmst : c.names.lookup `m_st = some (.integer (k6CombCumsum r (3 * pid)).toNat))
    (hnr : c.names.lookup `num_rows_cur_block = some (.integer (k6CombCumsum r (3 * pid + 3) - k6CombCumsum r (3 * pid)).toNat))
    (hsrb : c.names.lookup `src_row_base = some (.integer (pid * 2)))
    (hdrb : c.names.lookup `dst_row_base = some (.integer (k6CombRecvOff r pid).toNat))
    (hlowSt : Mem.lower .tileScale71e7145 .st sScope "release" (MemCut.args (k6Thread r pid) (sigAddr pid r)) =
      some (.lanes [[.access .store (sigAddr pid r) sm]]))
    (hlowWt : Comm.lowerWait .eq wScope wSem { MemCut.args (k6Thread r pid) (sigAddr r pid) with value := 2 } =
      some (.events [.wait (.word (sigAddr r pid)) .eq 2 wm])) :
    Follows (Unroll.programWithPutBlock ctx k6SignalRegion) (k6Thread r pid)
      (.ok c) (k6CombActs sm wm r pid) none := by
  let mSt := (k6CombCumsum r (3 * pid)).toNat
  let nRows := (k6CombCumsum r (3 * pid + 3) - k6CombCumsum r (3 * pid)).toNat
  let dBase := (k6CombRecvOff r pid).toNat
  have hbounds : nRows ≤ 2 ∧ mSt + nRows ≤ 4 ∧ pid * 2 + nRows ≤ 8 ∧ dBase + nRows ≤ 2 := by
    have : r = 0 ∨ r = 1 := by omega
    have : pid = 0 ∨ pid = 1 := by omega
    rcases ‹r = 0 ∨ r = 1› with rfl | rfl <;> rcases ‹pid = 0 ∨ pid = 1› with rfl | rfl <;>
      simp [mSt, nRows, dBase, k6CombCumsum, k6CombRecvOff]
  have hlookupKeep : ∀ (k : Name), isLoweringName k = Bool.false →
      ∀ (ns : List (Name × Expr.Scalar)), Unroll.userNames ns = Unroll.userNames c.names →
      ns.lookup k = c.names.lookup k := by
    intro k hk ns hus
    have h1 := lookup_user_append hk [] ns
    have h2 := lookup_user_append hk [] c.names
    simp only [Unroll.loweringNames, List.filter_nil, List.nil_append] at h1 h2
    rw [← h1, hus, h2]
  have hsyncSite : Scale.Cursor.site [`signal] k6SyncStmt = Bool.true := by
    simp [k6SyncStmt, Scale.Cursor.site, Elab.isSyncCall, syncSignature?]
  have hsyncStop : Unroll.stop [`signal] k6SyncStmt = Bool.true := by simp [Unroll.stop, hsyncSite]
  have hpureExit : pureStmts [`signal] (k6ExitStmts sScope wScope wSem) = Bool.true := by
    have hst : Scale.Cursor.site [`signal] (k6StStmt sScope) = Bool.true := by
      simp [k6StStmt, Scale.Cursor.site, Elab.isSyncCall, syncSignature?]
    have hwt : Scale.Cursor.site [`signal] (k6WaitStmt wScope wSem) = Bool.true := by
      simp [k6WaitStmt, Scale.Cursor.site, Elab.isSyncCall, syncSignature?]
    have hstP : pureStmt [`signal] (k6StStmt sScope) = Bool.true := by unfold pureStmt; simp [hst]
    have hwtP : pureStmt [`signal] (k6WaitStmt wScope wSem) = Bool.true := by unfold pureStmt; simp [hwt]
    have hsyP : pureStmt [`signal] k6SyncStmt = Bool.true := by unfold pureStmt; simp [hsyncSite]
    simp [k6ExitStmts, pureStmts, pureStmt, pureVal, hstP, hwtP, hsyP]
  have hput2Site : Scale.Cursor.site [`signal] k6CombPut2Stmt = Bool.true := by
    simp [k6CombPut2Stmt, Scale.Cursor.site, Elab.isSyncCall, syncSignature?]
  have hpureAfterSync : pureStmts [`signal] (k6DynLoop k6CombPut2Stmt :: k6ExitStmts sScope wScope wSem) = Bool.true := by
    have hp2 : pureStmt [`signal] k6CombPut2Stmt = Bool.true := by unfold pureStmt; simp [hput2Site]
    have hdl2 : pureStmt [`signal] (k6DynLoop k6CombPut2Stmt) = Bool.true := by
      have hlf : (k6DynLoop k6CombPut2Stmt).loopForm =
          .ok ⟨.serial, [⟨`row, .integer 0, .ident `num_rows_cur_block, .integer 1⟩], [k6CombPut2Stmt]⟩ := rfl
      have h1 : pureStmt [`signal] (k6DynLoop k6CombPut2Stmt) =
          (if Scale.Cursor.site [`signal] (k6DynLoop k6CombPut2Stmt) then Bool.true
           else match (k6DynLoop k6CombPut2Stmt).loopForm with
             | .ok l =>
               (match l.schedule with | .pipelined st => pureVal st | _ => Bool.true) &&
               l.ranges.all (fun r => pureVal r.start && pureVal r.stop && pureVal r.step) &&
               pureStmts [`signal] [k6CombPut2Stmt]
             | .error _ => Bool.false) := by rw [pureStmt.eq_def]; rfl
      rw [h1, show Scale.Cursor.site [`signal] (k6DynLoop k6CombPut2Stmt) = Bool.false from rfl, hlf]
      simp [pureVal, pureStmts, hp2]
    simp only [pureStmts, hdl2, Bool.true_and]; exact hpureExit
  have hneAfter1 : k6SyncActs (k6Cta r pid) 0 ++
      ((List.range nRows).flatMap (fun row =>
          k6CopyActs (dataSrcAddr r ((pid * 2 + row) * 8)) (dataDstAddr pid ((dBase + row) * 8)) 8) ++
        k6ExitActs sm wm r pid 2) ≠ [] := by
    intro h; simp [k6SyncActs] at h
  have hneExit : k6ExitActs sm wm r pid 2 ≠ [] := by intro h; simp [k6ExitActs, k6SyncActs] at h
  unfold k6CombActs
  simp only [List.append_assoc]
  refine k6_dynLoop_follows (nrows := nRows)
    (srcFn := fun row => sendAddr r ((mSt + row) * 8))
    (dstFn := fun row => dataSrcAddr r ((pid * 2 + row) * 8))
    hag halloc hbounds.1 rfl rfl (k6_headerAdmitted_put _ _ _ _ _ ⟨by simp [Unroll.valueWritesCell], by simp [Unroll.dstTouchesCell]⟩) hfixedRow htodo hpend hterm hsig
    (by simp only [pureStmts, show pureStmt [`signal] k6SyncStmt = Bool.true from by unfold pureStmt; simp [hsyncSite], Bool.true_and]; exact hpureAfterSync)
    hsyncStop hsyncSite hb hnr ?_ hneAfter1 ?_
  · intro v hv ns _ hus hb'
    have hcl : PutCut.clear ((`row, .integer v) :: ns) = (`row, .integer v) :: ns := by
      simp only [PutCut.clear, List.filter_cons, show PutCut.reserved `row = Bool.false by decide,
        Bool.not_false, ↓reduceIte]
      exact congrArg _ hb'.clean
    exact k6_putBlockPlan_bf16 (sRows := 4) (dRows := 8) (sBase := mSt) (dBase := pid * 2) (v := v) (dstR := r)
      bufReg_ne rfl rfl hcl
      (by change ((`row, .integer v) :: ns).lookup `send_tensor = _; rw [lookup_cons_ne (by decide), hlookupKeep `send_tensor (by decide) ns hus]; exact hsend)
      (by change ((`row, .integer v) :: ns).lookup `data_src = _; rw [lookup_cons_ne (by decide), hlookupKeep `data_src (by decide) ns hus]; exact hdsrc)
      (by change ((`row, .integer v) :: ns).lookup `m_st = _; rw [lookup_cons_ne (by decide), hlookupKeep `m_st (by decide) ns hus]; exact hmst)
      (by change ((`row, .integer v) :: ns).lookup `src_row_base = _; rw [lookup_cons_ne (by decide), hlookupKeep `src_row_base (by decide) ns hus]; exact hsrb)
      (by change ((`row, .integer v) :: ns).lookup `row = _; simp [List.lookup])
      (by omega) (by omega) (by omega) (by omega) (Or.inl ⟨rfl, rfl⟩)
  · intro ns1 _ hus1 hb1
    refine k6_sync_follows hag rfl rfl hpend hterm hsig hb1 ?_
    let ns2 : List (Name × Expr.Scalar) :=
      (SyncCut.phaseName, .integer 2) :: (SyncCut.phaseName, .integer 1) :: ns1
    have hb2 : K6BaseNames r pid 2 ns2 := k6BaseNames_stepPhase (k6BaseNames_stepPhase hb1)
    have hus2 : Unroll.userNames ns2 = Unroll.userNames c.names := by
      simp only [ns2, userNames_cons_lowering (by decide : isLoweringName SyncCut.phaseName = Bool.true)]
      exact hus1
    refine k6_dynLoop_follows (nrows := nRows)
      (srcFn := fun row => dataSrcAddr r ((pid * 2 + row) * 8))
      (dstFn := fun row => dataDstAddr pid ((dBase + row) * 8))
      hag halloc hbounds.1 rfl rfl (k6_headerAdmitted_put _ _ _ _ _ ⟨by simp [Unroll.valueWritesCell], by simp [Unroll.dstTouchesCell]⟩) hfixedRow rfl hpend hterm hsig hpureExit
      hsyncStop hsyncSite hb2
      (by change ns2.lookup `num_rows_cur_block = _; rw [hlookupKeep `num_rows_cur_block (by decide) ns2 hus2]; exact hnr)
      ?_ hneExit ?_
    · intro v hv ns _ hus hb'
      have hcl : PutCut.clear ((`row, .integer v) :: ns) = (`row, .integer v) :: ns := by
        simp only [PutCut.clear, List.filter_cons, show PutCut.reserved `row = Bool.false by decide,
          Bool.not_false, ↓reduceIte]
        exact congrArg _ hb'.clean
      have hus' : Unroll.userNames ns = Unroll.userNames ns2 := hus
      have hlk2 : ∀ k, isLoweringName k = Bool.false → ns.lookup k = c.names.lookup k := by
        intro k hk
        have h1 := lookup_user_append hk [] ns
        have h2 := lookup_user_append hk [] c.names
        simp only [Unroll.loweringNames, List.filter_nil, List.nil_append] at h1 h2
        rw [← h1, hus', hus2, h2]
      exact k6_putBlockPlan_bf16 (sRows := 8) (dRows := 2) (sBase := pid * 2) (dBase := dBase) (v := v) (dstR := pid)
        bufReg_ne rfl rfl hcl
        (by change ((`row, .integer v) :: ns).lookup `data_src = _; rw [lookup_cons_ne (by decide), hlk2 `data_src (by decide)]; exact hdsrc)
        (by change ((`row, .integer v) :: ns).lookup `data_dst = _; rw [lookup_cons_ne (by decide), hlk2 `data_dst (by decide)]; exact hddst)
        (by change ((`row, .integer v) :: ns).lookup `src_row_base = _; rw [lookup_cons_ne (by decide), hlk2 `src_row_base (by decide)]; exact hsrb)
        (by change ((`row, .integer v) :: ns).lookup `dst_row_base = _; rw [lookup_cons_ne (by decide), hlk2 `dst_row_base (by decide)]; exact hdrb)
        (by change ((`row, .integer v) :: ns).lookup `row = _; simp [List.lookup])
        (by omega) (by omega) (by omega) (by omega)
        (Or.inr ⟨rfl, rfl, hpid,
          by change ((`row, .integer v) :: ns).lookup `pid = _; rw [lookup_cons_ne (by decide)]; exact hb'.pidVal,
          by change ((`row, .integer v) :: ns).lookup MemCut.ranksName = _; rw [lookup_cons_ne (by decide)]; exact hb'.ranks⟩)
    · intro ns3 _ _ hb3
      exact k6_exit_tail_follows hr hpid hag halloc _hmode rfl rfl hpend hterm hsig hb3 hlowSt hlowWt

/-! ### 3E. Segment 1 Stepping & Initial-Cursor `InitFollows` (Dispatch, Combine, Negative Controls) -/

/-- Bridge from Segment 1's walk (`c0` reaching `c1`'s walk on `applyCells wrs σ`) directly into
`InitFollows`, reusing `Follows` on `c1` without re-unrolling `c1`'s dynamic loops! -/
private theorem initFollows_of_walk_prefix {P : DistState → Prop} {rds : Set Addr}
    {wrs : List (Addr × MemCell)}
    {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {a : Agent} {c0 c1 : Scale.Cursor} {acts : List K6Act}
    (hterm0 : c0.terminal = none) (hterm1 : c1.terminal = none)
    (hsigEq : c0.signals = c1.signals)
    (hwalkEq : ∀ σ, P σ →
      (Unroll.walkWithPutBlock ctx layout c0).run (c0.frame σ) =
        (Unroll.walkWithPutBlock ctx layout c1).run (c1.frame (applyCells wrs σ)) ∧
      (Unroll.walkWithPutBlock ctx layout c0).reads (c0.frame σ) ⊆
        rds ∪ (Unroll.walkWithPutBlock ctx layout c1).reads (c1.frame (applyCells wrs σ)) ∧
      (∀ p, p ∈ (Unroll.walkWithPutBlock ctx layout c0).writes (c0.frame σ) ↔
        p ∈ wrs.map Prod.fst ∨ p ∈ (Unroll.walkWithPutBlock ctx layout c1).writes (c1.frame (applyCells wrs σ))))
    (hnext : Follows (Unroll.programWithPutBlock ctx layout) a (.ok c1) acts none)
    (hne : acts ≠ []) :
    InitFollows P rds wrs (Unroll.programWithPutBlock ctx layout) a (.ok c0) acts := by
  have hStep : ∀ σ, P σ →
      ((Unroll.programWithPutBlock ctx layout).segment (.ok c0)).run σ = some (applyCells wrs σ) ∧
      ((Unroll.programWithPutBlock ctx layout).segment (.ok c0)).reads σ ⊆ rds ∧
      (∀ p, p ∈ ((Unroll.programWithPutBlock ctx layout).segment (.ok c0)).writes σ ↔ p ∈ wrs.map Prod.fst) ∧
      (Unroll.programWithPutBlock ctx layout).next (.ok c0) σ =
        (Unroll.programWithPutBlock ctx layout).next (.ok c1) (applyCells wrs σ) := by
    intro σ hP
    let τ := applyCells wrs σ
    obtain ⟨hrun, hrd, hwr⟩ := hwalkEq σ hP
    have hseg1 : ((Unroll.programWithPutBlock ctx layout).segment (.ok c1)).run τ = some τ ∧
        ((Unroll.programWithPutBlock ctx layout).segment (.ok c1)).reads τ = ∅ ∧
        ((Unroll.programWithPutBlock ctx layout).segment (.ok c1)).writes τ = ∅ := by
      cases hnext with
      | finish h => exact ⟨(h τ).1, (h τ).2.1, (h τ).2.2.1⟩
      | stepNonLoad _ _ h _ => exact ⟨(h τ).1, (h τ).2.1, (h τ).2.2.1⟩
      | stepLoad h _ => exact ⟨(h τ).1, (h τ).2.1, (h τ).2.2.1⟩
    refine ⟨?_, ?_, ?_, ?_⟩
    · change (Prod.fst <$> (Unroll.walkWithPutBlock ctx layout c0).run (c0.frame σ)).toOption.map (·.memory) = some τ
      rw [hrun]; exact hseg1.1
    · change (Unroll.walkWithPutBlock ctx layout c0).reads (c0.frame σ) ⊆ rds
      have h1 : (Unroll.walkWithPutBlock ctx layout c1).reads (c1.frame τ) = ∅ := hseg1.2.1
      rw [h1, Set.union_empty] at hrd; exact hrd
    · intro p
      change p ∈ (Unroll.walkWithPutBlock ctx layout c0).writes (c0.frame σ) ↔ p ∈ wrs.map Prod.fst
      have h1 : (Unroll.walkWithPutBlock ctx layout c1).writes (c1.frame τ) = ∅ := hseg1.2.2
      rw [hwr p, h1]; simp
    · change ((Unroll.walkWithPutBlock ctx layout c0).run (c0.frame σ) >>= fun fr =>
          Unroll.cutInWithPutBlock ctx layout (Nested.resume c0 fr.2) fr.1).toOption.getD .finish =
        ((Unroll.walkWithPutBlock ctx layout c1).run (c1.frame τ) >>= fun fr =>
          Unroll.cutInWithPutBlock ctx layout (Nested.resume c1 fr.2) fr.1).toOption.getD .finish
      rw [hrun]
      cases (Unroll.walkWithPutBlock ctx layout c1).run (c1.frame τ) with
      | error e => rfl
      | ok fr =>
        change (Unroll.cutInWithPutBlock ctx layout (Nested.resume c0 fr.2) fr.1).toOption.getD .finish =
          (Unroll.cutInWithPutBlock ctx layout (Nested.resume c1 fr.2) fr.1).toOption.getD .finish
        unfold Unroll.cutInWithPutBlock
        exact congrArg (fun x => x.toOption.getD .finish)
          (cutInWith_cursor_irrel Cursor.resolveCutWithPutBlock ctx layout
            (Nested.resume c0 fr.2) (Nested.resume c1 fr.2) fr.1
            (by simp [Nested.resume, hterm0, hterm1]) rfl (by simp [Nested.resume, hsigEq]))
  cases hnext with
  | finish _ => exact absurd rfl hne
  | stepNonLoad hm hnl h hk =>
    refine .stepNonLoad hm hnl (fun σ hP => ?_) hk
    obtain ⟨h1, h2, h3, h4⟩ := hStep σ hP
    exact ⟨h1, h2, h3, h4.trans (h (applyCells wrs σ)).2.2.2⟩
  | stepLoad h hk =>
    refine .stepLoad (fun σ hP => ?_) hk
    obtain ⟨h1, h2, h3, h4⟩ := hStep σ hP
    exact ⟨h1, h2, h3, h4.trans (h (applyCells wrs σ)).2.2.2⟩

/-- Step one non-stop, non-dynamic, non-nested, non-branch statement `s0` in `Unroll.walkL`. -/
private theorem walkL_step_plain {ctx : Worker} {signals : List Name}
    {chk : List Statement → Expr.Frame → Except String Unit}
    {s0 : Statement} {ss after : List Statement} {K : Walk} {f f' : Expr.Frame}
    (hns : Unroll.stop signals s0 = Bool.false)
    (hnd : Unroll.dynamicCells? (Unroll.threadScalarCells ctx.allocs) signals s0 = none)
    (hnn : Macro.anyNested (Unroll.stop signals) s0 = Bool.false)
    (hnb : ∀ c y n, s0 ≠ .branch c y n)
    (hrun : (stmtFx ctx s0).run f = .ok f') :
    (Unroll.walkL ctx signals chk (s0 :: ss) after K).run f =
      (Unroll.walkL ctx signals chk ss after K).run f' ∧
    (Unroll.walkL ctx signals chk (s0 :: ss) after K).reads f =
      (stmtFx ctx s0).reads f ∪ (Unroll.walkL ctx signals chk ss after K).reads f' ∧
    (Unroll.walkL ctx signals chk (s0 :: ss) after K).writes f =
      (stmtFx ctx s0).writes f ∪ (Unroll.walkL ctx signals chk ss after K).writes f' := by
  rw [Unroll.walkL, Unroll.walkS.eq_def]
  cases s0 with
  | branch c y n => exact absurd rfl (hnb c y n)
  | _ =>
    simp only [Unroll.plain, hns, Bool.false_eq_true, ↓reduceIte, hnd, hnn,
      Walk.seq, Walk.fx, Fx.seq, hrun, Bind.bind, Except.bind]
    exact ⟨trivial, trivial, trivial⟩

/-- Helper: `Expr.indexCell` on a 1-D `.int` region with index `k < len`. -/
private theorem indexCell_int1d {f : Expr.Frame} {buf : Name} {r len k : Nat} {idx : Value}
    (hbuf : f.names.lookup buf = some (.region ⟨⟨.global r, bufReg buf, 0⟩, Expr.denseAxes [len], .int, Bool.false⟩))
    (hsubs : Expr.subscripts f [.atIndex idx] = .ok [.point (k : Int)])
    (hsel : (Expr.Region.mk ⟨.global r, bufReg buf, 0⟩ (Expr.denseAxes [len]) .int Bool.false).select
      [.point (k : Int)] = .ok ⟨⟨.global r, bufReg buf, k⟩, [], .int, Bool.false⟩) :
    Expr.indexCell f buf [.atIndex idx] = {⟨.global r, bufReg buf, k⟩} := by
  unfold Expr.indexCell
  conv_lhs =>
    arg @2; whnf
    arg @4; whnf
    rw [hbuf]; whnf
  conv_lhs =>
    arg @2; whnf
    rw [hsubs]; dsimp only
    rw [hsel]

/-- Evaluate a 1-D `.int` region lookup `buf[idx]` with concrete index `k < len` and cell `.of .int val`
(`0 ≤ val < 4`, so `narrow val = val`). -/
private theorem eval_index_int1d {f : Expr.Frame} {buf : Name} {r len k : Nat} {val : Int}
    {idx : Value}
    (hbuf : f.names.lookup buf = some (.region ⟨⟨.global r, bufReg buf, 0⟩, Expr.denseAxes [len], .int, Bool.false⟩))
    (hidx : Expr.eval f idx = .ok (.integer k))
    (hidxRd : Expr.evalReads f idx = ∅)
    (hlt : k < len)
    (hcell : f.memory.cell ⟨.global r, bufReg buf, k⟩ = .of .int val)
    (hvlo : 0 ≤ val) (hvhi : val < 4) :
    Expr.eval f (.index buf [.atIndex idx]) = .ok (.integer val) ∧
    Expr.evalReads f (.index buf [.atIndex idx]) = {⟨.global r, bufReg buf, k⟩} := by
  have hsubs : Expr.subscripts f [.atIndex idx] = .ok [.point (k : Int)] := by
    simp only [Expr.subscripts, hidx, Bind.bind, Except.bind, Pure.pure, Except.pure]
    rfl
  have hsel : (Expr.Region.mk ⟨.global r, bufReg buf, 0⟩ (Expr.denseAxes [len]) .int Bool.false).select
      [.point (k : Int)] = .ok ⟨⟨.global r, bufReg buf, k⟩, [], .int, Bool.false⟩ := by
    have hltI : (k : Int) < (len : Int) := by omega
    have hgeI : (0 : Int) ≤ (k : Int) := by omega
    simp [Expr.Region.select, Expr.denseAxes, hltI, hgeI, Int.toNat_natCast]; rfl
  constructor
  · rw [Expr.eval]
    conv_lhs => whnf
    conv_lhs => arg @4; whnf; rw [hbuf]; whnf
    conv_lhs => whnf; rw [hsubs]; dsimp only; rw [hsel]; whnf
    rw [hcell]
    have hvEq : ∃ n : Nat, n < 4 ∧ val = (n : Int) := ⟨val.toNat, by omega, by omega⟩
    rcases hvEq with ⟨n, hn, rfl⟩
    interval_cases n <;> rfl
  · simp only [Expr.evalReads, Expr.indexReads, hidxRd, Set.empty_union, Set.union_empty,
      indexCell_int1d hbuf hsubs hsel]

/-- Evaluate a variable assignment `x = rhs` where `x ∉ f.fixed`, `x` is unbound, and `rhs` evaluates
to `.integer v` with read set `R`. -/
private theorem stmtFx_assign_var {ctx : Worker} {f : Expr.Frame} {x : Name} {rhs : Value} {v : Int}
    {R : Set Addr}
    (hnc : ∀ c a, rhs ≠ .call c a)
    (hnotFix : x ∉ f.fixed) (hnone : f.names.lookup x = none)
    (hev : Expr.eval f rhs = .ok (.integer v))
    (hrd : Expr.evalReads f rhs = R) :
    (stmtFx ctx (.assign (.variable x) rhs)).run f = .ok { f with names := (x, .integer v) :: f.names } ∧
    (stmtFx ctx (.assign (.variable x) rhs)).reads f = R ∧
    (stmtFx ctx (.assign (.variable x) rhs)).writes f = ∅ := by
  have hstmt : stmtFx ctx (.assign (.variable x) rhs) = stepFx (.assign (.variable x) rhs) := by
    cases rhs with
    | call c a => exact absurd rfl (hnc c a)
    | _ => rfl
  rw [hstmt]
  refine ⟨?_, ?_, rfl⟩
  · unfold stepFx Expr.step
    dsimp only
    rw [hev]
    conv_lhs => whnf
    cases h : List.instDecidableMemOfLawfulBEq x f.fixed with
    | isTrue ht => exact absurd ht hnotFix
    | isFalse _ => simp [hnone]; rfl
  · simp [stepFx, Expr.stepReads, hrd]

/-- Evaluate a 1-D `.int` element write `buf[idx] = rhs` (`0 ≤ v < 4`, so `narrow v = v`). -/
private theorem stmtFx_assign_index_int1d {ctx : Worker} {f : Expr.Frame} {buf : Name}
    {r len k : Nat} {v : Int} {idx rhs : Value} {R : Set Addr}
    (hbuf : f.names.lookup buf = some (.region ⟨⟨.global r, bufReg buf, 0⟩, Expr.denseAxes [len], .int, Bool.false⟩))
    (hidx : Expr.eval f idx = .ok (.integer k))
    (hidxRd : Expr.evalReads f idx = ∅)
    (hlt : k < len)
    (hrhs : Expr.eval f rhs = .ok (.integer v))
    (hrhsRd : Expr.evalReads f rhs = R)
    (hvlo : 0 ≤ v) (hvhi : v < 4) :
    (stmtFx ctx (.assign (.index buf [.atIndex idx]) rhs)).run f =
      .ok { f with memory := f.memory.putCell ⟨.global r, bufReg buf, k⟩ (.of .int v) } ∧
    (stmtFx ctx (.assign (.index buf [.atIndex idx]) rhs)).reads f = R ∧
    (stmtFx ctx (.assign (.index buf [.atIndex idx]) rhs)).writes f = {⟨.global r, bufReg buf, k⟩} := by
  have hsubs : Expr.subscripts f [.atIndex idx] = .ok [.point (k : Int)] := by
    simp only [Expr.subscripts, hidx, Bind.bind, Except.bind, Pure.pure, Except.pure]
    rfl
  have hsel : (Expr.Region.mk ⟨.global r, bufReg buf, 0⟩ (Expr.denseAxes [len]) .int Bool.false).select
      [.point (k : Int)] = .ok ⟨⟨.global r, bufReg buf, k⟩, [], .int, Bool.false⟩ := by
    have hltI : (k : Int) < (len : Int) := by omega
    have hgeI : (0 : Int) ≤ (k : Int) := by omega
    simp [Expr.Region.select, Expr.denseAxes, hltI, hgeI, Int.toNat_natCast]; rfl
  refine ⟨?_, ?_, ?_⟩
  · unfold stmtFx stepFx Expr.step
    dsimp only
    rw [hrhs]
    conv_lhs => whnf
    conv_lhs => arg @4; whnf; rw [hbuf]; whnf
    conv_lhs => whnf; rw [hsubs]; dsimp only; rw [hsel]; whnf
    have hvEq : ∃ n : Nat, n < 4 ∧ v = (n : Int) := ⟨v.toNat, by omega, by omega⟩
    rcases hvEq with ⟨n, hn, rfl⟩
    interval_cases n <;> ((conv_lhs => whnf); rfl)
  · simp [stmtFx, stepFx, Expr.stepReads, Expr.indexReads, hidxRd, hrhsRd]
  · simp only [stmtFx, stepFx, Expr.stepWrites, indexCell_int1d hbuf hsubs hsel]

private theorem eval_bin_sub_nat (f : Expr.Frame) (x y : Value) (a b : Nat)
    (ha : a < 16) (hb : b < 16) (hle : b ≤ a)
    (hx : Expr.eval f x = .ok (.integer a)) (hy : Expr.eval f y = .ok (.integer b)) :
    Expr.eval f (.binary .sub x y) = .ok (.integer ((a - b : Nat) : Int)) := by
  rw [Expr.eval]
  · rw [hx, hy]
    interval_cases a <;> interval_cases b <;> first | omega | rfl
  · intro h; cases h
  · intro h; cases h

private theorem eval_div_6_2 (f : Expr.Frame) :
    Expr.eval f (.binary .floorDiv (.integer 6) (.integer 2)) = .ok (.integer 3) := by
  rw [Expr.eval]
  · rw [show Expr.eval f (.integer 6) = .ok (.integer 6) from by rw [Expr.eval]; rfl,
      show Expr.eval f (.integer 2) = .ok (.integer 2) from by rw [Expr.eval]; rfl]
    rfl
  · intro h; cases h
  · intro h; cases h

private theorem eval_bin_eq_nat (f : Expr.Frame) (x y : Value) (a b : Nat)
    (ha : a < 4) (hb : b < 4)
    (hx : Expr.eval f x = .ok (.integer a)) (hy : Expr.eval f y = .ok (.integer b)) :
    Expr.eval f (.binary .eq x y) = .ok (.boolean (a == b)) := by
  rw [Expr.eval]
  · rw [hx, hy]
    interval_cases a <;> interval_cases b <;> rfl
  · intro h; cases h
  · intro h; cases h

/-- Lowered K6 thread body after `ScaleArgs.initialCursor` replaces `T.get_rank()` with `r` and
`T.get_thread_binding(0)` with `0`. -/
def k6LoweredParamBody (r mode : Nat) (sScope wScope wSem : String) : List Statement :=
  [MemCut.declareRanks 2,
   SyncCut.declareThreads 1,
   .assign (.variable `rank) (.integer r),
   .assign (.variable `tx) (.integer 0),
   .assign (.variable `exp_st) (.binary .mul (.ident `pid) (.binary .floorDiv (.integer 6) (.integer 2))),
   .assign (.variable `exp_ed) (.binary .add (.ident `exp_st) (.binary .floorDiv (.integer 6) (.integer 2))),
   .assign (.variable `m_st) (.index `send_splits_cumsum [.atIndex (.ident `exp_st)]),
   .assign (.variable `m_ed) (.index `send_splits_cumsum [.atIndex (.ident `exp_ed)]),
   .assign (.variable `num_rows_cur_block) (.binary .sub (.ident `m_ed) (.ident `m_st)),
   .branch (.binary .eq (.integer mode) (.integer 0)) k6DispBranchBody k6CombBranchBody] ++
  k6ExitStmts sScope wScope wSem

/-- Initial cursor of `k6RawLaunchOf` for Dispatch / Combine / negative controls. -/
def k6InitCursor (args : ScaleArgs) (r mode : Nat) (sScope wScope wSem : String) : Scale.Cursor where
  names := (`pid, .integer (args.cta.pid.headD 0)) :: args.tensors
  fixed := args.tensors.map Prod.fst ++ [`pid]
  floats := none
  todo := k6LoweredParamBody r mode sScope wScope wSem
  signals := [`signal]
  pending := none
  terminal := none

private def k6PlaceNoQuery : Place → Bool
  | .index _ cs => !indicesHaveScaleQuery cs
  | _ => Bool.true

mutual
private def k6StmtNoQuery : Statement → Bool
  | .assign p v | .update p _ v => k6PlaceNoQuery p && !hasScaleQuery v
  | .annotate _ s d => !hasScaleQuery s && !hasScaleQuery d
  | .invoke _ vs => !argsHaveScaleQuery vs
  | .ret v | .assertStatic v _ => !hasScaleQuery v
  | .branch c t e => !hasScaleQuery c && k6StmtsNoQuery t && k6StmtsNoQuery e
  | .loop _ _ vs body => !argsHaveScaleQuery vs && k6StmtsNoQuery body
  | .kernel .. => Bool.false
  | .role n body | .whileLoop n body => !hasScaleQuery n && k6StmtsNoQuery body
  | .breakLoop | .continueLoop => Bool.true

private def k6StmtsNoQuery : List Statement → Bool
  | [] => Bool.true
  | s :: ss => k6StmtNoQuery s && k6StmtsNoQuery ss
end

private theorem k6_lowerPlace_pure (a : ScaleArgs) (p : Place) (h : k6PlaceNoQuery p = Bool.true) :
    lowerPlace a p = .ok p := by
  cases p with
  | index b cs =>
    simp only [k6PlaceNoQuery, Bool.not_eq_true'] at h
    simp [lowerPlace, lowerScaleQueriesIndices_pure _ _ _ h, bind, Except.bind, pure, Except.pure]
  | «variable» _ => simp [lowerPlace]
  | unpack _ => simp [lowerPlace]

mutual
private theorem k6_lowerStmt_pure (a : ScaleArgs) : (s : Statement) → k6StmtNoQuery s = Bool.true →
    lowerStmt a s = .ok s
  | .assign p v, h => by
    simp only [k6StmtNoQuery, Bool.and_eq_true, Bool.not_eq_true'] at h
    simp [lowerStmt, k6_lowerPlace_pure a p h.1, lowerScaleQueries_pure _ _ v h.2, bind, Except.bind, pure, Except.pure]
  | .update p op v, h => by
    simp only [k6StmtNoQuery, Bool.and_eq_true, Bool.not_eq_true'] at h
    simp [lowerStmt, k6_lowerPlace_pure a p h.1, lowerScaleQueries_pure _ _ v h.2, bind, Except.bind, pure, Except.pure]
  | .annotate n x y, h => by
    simp only [k6StmtNoQuery, Bool.and_eq_true, Bool.not_eq_true'] at h
    simp [lowerStmt, lowerScaleQueries_pure _ _ x h.1, lowerScaleQueries_pure _ _ y h.2, bind, Except.bind, pure, Except.pure]
  | .invoke n vs, h => by
    simp only [k6StmtNoQuery, Bool.not_eq_true'] at h
    simp [lowerStmt, lowerScaleQueriesArgs_pure _ _ vs h, bind, Except.bind, pure, Except.pure]
  | .ret v, h => by
    simp only [k6StmtNoQuery, Bool.not_eq_true'] at h
    simp [lowerStmt, lowerScaleQueries_pure _ _ v h, bind, Except.bind, pure, Except.pure]
  | .assertStatic v m, h => by
    simp only [k6StmtNoQuery, Bool.not_eq_true'] at h
    simp [lowerStmt, lowerScaleQueries_pure _ _ v h, bind, Except.bind, pure, Except.pure]
  | .branch c t e, h => by
    simp only [k6StmtNoQuery, Bool.and_eq_true, Bool.not_eq_true'] at h
    simp [lowerStmt, lowerScaleQueries_pure _ _ c h.1.1, k6_lowerBody_pure a t h.1.2,
      k6_lowerBody_pure a e h.2, bind, Except.bind, pure, Except.pure]
  | .loop bs it vs body, h => by
    simp only [k6StmtNoQuery, Bool.and_eq_true, Bool.not_eq_true'] at h
    simp [lowerStmt, lowerScaleQueriesArgs_pure _ _ vs h.1, k6_lowerBody_pure a body h.2, bind, Except.bind, pure, Except.pure]
  | .kernel .., h => by simp [k6StmtNoQuery] at h
  | .role n body, h => by
    simp only [k6StmtNoQuery, Bool.and_eq_true, Bool.not_eq_true'] at h
    simp [lowerStmt, lowerScaleQueries_pure _ _ n h.1, k6_lowerBody_pure a body h.2, bind, Except.bind, pure, Except.pure]
  | .whileLoop n body, h => by
    simp only [k6StmtNoQuery, Bool.and_eq_true, Bool.not_eq_true'] at h
    simp [lowerStmt, lowerScaleQueries_pure _ _ n h.1, k6_lowerBody_pure a body h.2, bind, Except.bind, pure, Except.pure]
  | .breakLoop, _ => by simp [lowerStmt]
  | .continueLoop, _ => by simp [lowerStmt]

private theorem k6_lowerBody_pure (a : ScaleArgs) : (b : List Statement) → k6StmtsNoQuery b = Bool.true →
    lowerBody a b = .ok b
  | [], _ => by simp [lowerBody]
  | s :: ss, h => by
    simp only [k6StmtsNoQuery, Bool.and_eq_true] at h
    simp [lowerBody, k6_lowerStmt_pure a s h.1, k6_lowerBody_pure a ss h.2, bind, Except.bind, pure, Except.pure]
end

private theorem k6_unrollStart_eq {args : ScaleArgs} {r mode : Nat} {sScope wScope wSem : String}
    (hfr : args.toExecFrame k6Layout none =
      .ok ⟨k6Layout, (`pid, .integer (args.cta.pid.headD 0)) :: args.tensors,
        args.tensors.map Prod.fst ++ [`pid], none⟩)
    (hrank : evalQueryNat args `T.get_rank none = .ok r)
    (htx : evalQueryNat args `T.get_thread_binding (some 0) = .ok 0) :
    (Unroll.unrollStart <$> args.initialCursor k6Layout
      (k6ParamBody mode sScope wScope wSem) [`signal] none) =
    .ok (k6InitCursor args r mode sScope wScope wSem) := by
  have hqRank : ∀ f, lowerScaleQueries args f (.call `T.get_rank []) = .ok (.integer r) := by
    intro f; rw [lowerScaleQueries.eq_def]
    simp [isScaleScalarQuery, hrank, bind, Except.bind, pure, Except.pure]
  have hqTx : ∀ f, lowerScaleQueries args f (.call `T.get_thread_binding [.pos (.integer 0)]) = .ok (.integer 0) := by
    intro f; rw [lowerScaleQueries.eq_def]
    have h0 : lowerScaleQueries args f (.integer 0) = .ok (.integer 0) := by rw [lowerScaleQueries.eq_def]
    have hev0 : Expr.eval f (.integer 0) = .ok (.integer 0) := by rw [Expr.eval]; rfl
    simp only [isScaleScalarQuery, h0, hev0, Bind.bind, Except.bind, Pure.pure, Except.pure, List.isEmpty]
    conv_lhs => whnf
    rw [htx]
  have hnoqRest : k6StmtsNoQuery
      ([.assign (.variable `exp_st) (.binary .mul (.ident `pid) (.binary .floorDiv (.integer 6) (.integer 2))),
        .assign (.variable `exp_ed) (.binary .add (.ident `exp_st) (.binary .floorDiv (.integer 6) (.integer 2))),
        .assign (.variable `m_st) (.index `send_splits_cumsum [.atIndex (.ident `exp_st)]),
        .assign (.variable `m_ed) (.index `send_splits_cumsum [.atIndex (.ident `exp_ed)]),
        .assign (.variable `num_rows_cur_block) (.binary .sub (.ident `m_ed) (.ident `m_st)),
        .branch (.binary .eq (.integer mode) (.integer 0)) k6DispBranchBody k6CombBranchBody] ++
       k6ExitStmts sScope wScope wSem) = Bool.true := by
    simp [k6StmtsNoQuery, k6StmtNoQuery, k6PlaceNoQuery, k6DispBranchBody, k6CombBranchBody,
      k6ExitStmts, k6StStmt, k6WaitStmt, k6DynLoop, k6DispSplitsLoop, k6DispSplitsLast,
      k6DispPut1Stmt, k6DispPut2Stmt, k6DispPutSplitsStmt, k6CombPut1Stmt, k6CombPut2Stmt,
      k6SyncStmt, k6DispDstRowAssign, hasScaleQuery, argsHaveScaleQuery, indicesHaveScaleQuery,
      isScaleScalarQuery]
  have hnoq1 : k6StmtNoQuery (MemCut.declareRanks 2) = Bool.true := by
    simp [k6StmtNoQuery, MemCut.declareRanks, k6PlaceNoQuery, hasScaleQuery]
  have hnoq2 : k6StmtNoQuery (SyncCut.declareThreads 1) = Bool.true := by
    simp [k6StmtNoQuery, SyncCut.declareThreads, k6PlaceNoQuery, hasScaleQuery]
  have hlb : lowerBody args (k6ParamBody mode sScope wScope wSem) =
      .ok (k6LoweredParamBody r mode sScope wScope wSem) := by
    let tail :=
      [.assign (.variable `exp_st) (.binary .mul (.ident `pid) (.binary .floorDiv (.integer 6) (.integer 2))),
       .assign (.variable `exp_ed) (.binary .add (.ident `exp_st) (.binary .floorDiv (.integer 6) (.integer 2))),
       .assign (.variable `m_st) (.index `send_splits_cumsum [.atIndex (.ident `exp_st)]),
       .assign (.variable `m_ed) (.index `send_splits_cumsum [.atIndex (.ident `exp_ed)]),
       .assign (.variable `num_rows_cur_block) (.binary .sub (.ident `m_ed) (.ident `m_st)),
       .branch (.binary .eq (.integer mode) (.integer 0)) k6DispBranchBody k6CombBranchBody] ++
      k6ExitStmts sScope wScope wSem
    have hstep : ∀ s ss s' ss', lowerStmt args s = .ok s' → lowerBody args ss = .ok ss' →
        lowerBody args (s :: ss) = .ok (s' :: ss') := by
      intro s ss s' ss' hs hss
      rw [lowerBody.eq_2, hs, hss]; rfl
    have hlt : lowerBody args tail = .ok tail := k6_lowerBody_pure args tail hnoqRest
    have hl4 : lowerStmt args (.assign (.variable `tx) (.call `T.get_thread_binding [.pos (.integer 0)])) =
        .ok (.assign (.variable `tx) (.integer 0)) := by
      rw [lowerStmt.eq_1, k6_lowerPlace_pure args (.variable `tx) rfl, hqTx]; rfl
    have hl3 : lowerStmt args (.assign (.variable `rank) (.call `T.get_rank [])) =
        .ok (.assign (.variable `rank) (.integer r)) := by
      rw [lowerStmt.eq_1, k6_lowerPlace_pure args (.variable `rank) rfl, hqRank]; rfl
    have hl2 : lowerStmt args (SyncCut.declareThreads 1) = .ok (SyncCut.declareThreads 1) :=
      k6_lowerStmt_pure args _ hnoq2
    have hl1 : lowerStmt args (MemCut.declareRanks 2) = .ok (MemCut.declareRanks 2) :=
      k6_lowerStmt_pure args _ hnoq1
    exact hstep _ _ _ _ hl1 (hstep _ _ _ _ hl2 (hstep _ _ _ _ hl3 (hstep _ _ _ _ hl4 hlt)))
  have huAssign : ∀ p v, Unroll.unrollS [`signal] (.assign p v) = [.assign p v] := fun _ _ => rfl
  have huInvoke : ∀ n vs, Unroll.unrollS [`signal] (.invoke n vs) = [.invoke n vs] := fun _ _ => rfl
  have huDyn : ∀ body, Unroll.unrollS [`signal] (k6DynLoop body) = [k6DynLoop body] := by
    intro body; unfold k6DynLoop Unroll.unrollS Unroll.plan?; rfl
  have huSplits : Unroll.unrollS [`signal] k6DispSplitsLoop = [k6DispSplitsLoop] := by
    unfold k6DispSplitsLoop Unroll.unrollS Unroll.plan?; rfl
  have huLast : Unroll.unrollS [`signal] k6DispSplitsLast = [k6DispSplitsLast] := by
    simp [k6DispSplitsLast, Unroll.unrollS, Unroll.unrollL, Unroll.plan?]
  have huDispBr : Unroll.unrollL [`signal] k6DispBranchBody = k6DispBranchBody := by
    unfold k6DispBranchBody
    simp only [Unroll.unrollL, huAssign, huSplits, huLast, huDyn, huInvoke,
      k6SyncStmt, k6DispDstRowAssign, k6DispPutSplitsStmt, List.cons_append, List.nil_append]
  have huCombBr : Unroll.unrollL [`signal] k6CombBranchBody = k6CombBranchBody := by
    unfold k6CombBranchBody
    simp only [Unroll.unrollL, huAssign, huDyn, huInvoke, k6SyncStmt, List.cons_append, List.nil_append]
  have huExit : Unroll.unrollL [`signal] (k6ExitStmts sScope wScope wSem) = k6ExitStmts sScope wScope wSem := by
    unfold k6ExitStmts
    simp only [Unroll.unrollL, Unroll.unrollS, huInvoke, k6SyncStmt, k6StStmt, k6WaitStmt,
      List.cons_append, List.nil_append]
  have huAppend : ∀ xs ys, Unroll.unrollL [`signal] (xs ++ ys) =
      Unroll.unrollL [`signal] xs ++ Unroll.unrollL [`signal] ys := by
    intro xs ys; induction xs with
    | nil => rfl
    | cons x xs ih => simp [Unroll.unrollL, ih, List.append_assoc]
  have huDecl1 : Unroll.unrollS [`signal] (MemCut.declareRanks 2) = [MemCut.declareRanks 2] := rfl
  have huDecl2 : Unroll.unrollS [`signal] (SyncCut.declareThreads 1) = [SyncCut.declareThreads 1] := rfl
  have huBranch : ∀ c t e, Unroll.unrollS [`signal] (.branch c t e) =
      [.branch c (Unroll.unrollL [`signal] t) (Unroll.unrollL [`signal] e)] := fun _ _ _ => rfl
  have hunroll : Unroll.unrollL [`signal] (k6LoweredParamBody r mode sScope wScope wSem) =
      k6LoweredParamBody r mode sScope wScope wSem := by
    unfold k6LoweredParamBody
    rw [huAppend, huExit]
    simp only [Unroll.unrollL, huDecl1, huDecl2, huAssign, huBranch, huDispBr, huCombBr,
      List.cons_append, List.nil_append]
  unfold ScaleArgs.initialCursor
  rw [hfr, hlb]
  simp only [Bind.bind, Except.bind, Pure.pure, Except.pure, Functor.map, Except.map,
    Unroll.unrollStart, Scale.Cursor.start, hunroll, k6InitCursor]

private theorem k6Disp_unrollStart_eq_std (r pid : Fin 2) :
    (Unroll.unrollStart <$> (k6DispArgsVal r.val pid.val).initialCursor k6Layout
      (k6ParamBody 0 "sys" "sys" "acquire") [`signal] none) =
    .ok (k6InitCursor (k6DispArgsVal r.val pid.val) r.val 0 "sys" "sys" "acquire") := by
  fin_cases r <;> fin_cases pid
  · exact k6_unrollStart_eq (rfl : (k6DispArgsVal 0 0).toExecFrame k6Layout none = .ok _) rfl rfl
  · exact k6_unrollStart_eq (rfl : (k6DispArgsVal 0 1).toExecFrame k6Layout none = .ok _) rfl rfl
  · exact k6_unrollStart_eq (rfl : (k6DispArgsVal 1 0).toExecFrame k6Layout none = .ok _) rfl rfl
  · exact k6_unrollStart_eq (rfl : (k6DispArgsVal 1 1).toExecFrame k6Layout none = .ok _) rfl rfl

private theorem k6Disp_unrollStart_eq_gpu (r pid : Fin 2) :
    (Unroll.unrollStart <$> (k6DispArgsVal r.val pid.val).initialCursor k6Layout
      (k6ParamBody 0 "gpu" "gpu" "acquire") [`signal] none) =
    .ok (k6InitCursor (k6DispArgsVal r.val pid.val) r.val 0 "gpu" "gpu" "acquire") := by
  fin_cases r <;> fin_cases pid
  · exact k6_unrollStart_eq (rfl : (k6DispArgsVal 0 0).toExecFrame k6Layout none = .ok _) rfl rfl
  · exact k6_unrollStart_eq (rfl : (k6DispArgsVal 0 1).toExecFrame k6Layout none = .ok _) rfl rfl
  · exact k6_unrollStart_eq (rfl : (k6DispArgsVal 1 0).toExecFrame k6Layout none = .ok _) rfl rfl
  · exact k6_unrollStart_eq (rfl : (k6DispArgsVal 1 1).toExecFrame k6Layout none = .ok _) rfl rfl

private theorem k6Disp_unrollStart_eq_vol (r pid : Fin 2) :
    (Unroll.unrollStart <$> (k6DispArgsVal r.val pid.val).initialCursor k6Layout
      (k6ParamBody 0 "sys" "sys" "volatile") [`signal] none) =
    .ok (k6InitCursor (k6DispArgsVal r.val pid.val) r.val 0 "sys" "sys" "volatile") := by
  fin_cases r <;> fin_cases pid
  · exact k6_unrollStart_eq (rfl : (k6DispArgsVal 0 0).toExecFrame k6Layout none = .ok _) rfl rfl
  · exact k6_unrollStart_eq (rfl : (k6DispArgsVal 0 1).toExecFrame k6Layout none = .ok _) rfl rfl
  · exact k6_unrollStart_eq (rfl : (k6DispArgsVal 1 0).toExecFrame k6Layout none = .ok _) rfl rfl
  · exact k6_unrollStart_eq (rfl : (k6DispArgsVal 1 1).toExecFrame k6Layout none = .ok _) rfl rfl

private theorem k6Comb_unrollStart_eq (r pid : Fin 2) :
    (Unroll.unrollStart <$> (k6CombArgsVal r.val pid.val).initialCursor k6Layout
      (k6ParamBody 1 "sys" "sys" "acquire") [`signal] none) =
    .ok (k6InitCursor (k6CombArgsVal r.val pid.val) r.val 1 "sys" "sys" "acquire") := by
  fin_cases r <;> fin_cases pid
  · exact k6_unrollStart_eq (rfl : (k6CombArgsVal 0 0).toExecFrame k6Layout none = .ok _) rfl rfl
  · exact k6_unrollStart_eq (rfl : (k6CombArgsVal 0 1).toExecFrame k6Layout none = .ok _) rfl rfl
  · exact k6_unrollStart_eq (rfl : (k6CombArgsVal 1 0).toExecFrame k6Layout none = .ok _) rfl rfl
  · exact k6_unrollStart_eq (rfl : (k6CombArgsVal 1 1).toExecFrame k6Layout none = .ok _) rfl rfl

private theorem k6Raw_start_and_program {p : Program} {w : CellWrites}
    {argsVal : Nat → Nat → ScaleArgs} {mode : Nat} {sScope wScope wSem : String}
    (hargs : ∀ r pid : Fin 2, k6ArgsOf p r.val pid.val = .ok (argsVal r.val pid.val))
    (hagent : ∀ r pid : Nat, (argsVal r pid).threadAgent = k6Thread r pid)
    (hsigReg : ∀ r pid : Nat, (argsVal r pid).signalRegion = k6SignalRegion)
    (huni : Nested.uniformCheck (k6BodyOf p) = .ok ())
    (hbody : k6BodyOf p = k6ParamBody mode sScope wScope wSem)
    (hunroll : ∀ r pid : Fin 2,
      (Unroll.unrollStart <$> (argsVal r.val pid.val).initialCursor k6Layout
        (k6ParamBody mode sScope wScope wSem) [`signal] none) =
      .ok (k6InitCursor (argsVal r.val pid.val) r.val mode sScope wScope wSem))
    (r pid : Fin 2) :
    (k6RawLaunchOf p w).start (k6Thread r.val pid.val) =
      some (.ok (k6InitCursor (argsVal r.val pid.val) r.val mode sScope wScope wSem)) ∧
    (k6RawLaunchOf p w).program (k6Thread r.val pid.val) =
      Unroll.programWithPutBlock (argsVal r.val pid.val).worker k6SignalRegion := by
  have hth : k6ThreadsOf p (k6Thread r.val pid.val) = some (argsVal r.val pid.val) := by
    simp only [k6ThreadsOf, k6Thread, k6Cta, r.isLt, pid.isLt, and_self, ↓reduceIte,
      hargs r pid, Except.toOption]
  constructor
  · change ((Nested.threadLaunch (k6Env w) k6Layout (k6ThreadsOf p) (k6BodyOf p) [`signal] none).start
      (k6Thread r.val pid.val)).map (Unroll.unrollStart <$> ·) = _
    rw [Nested.threadLaunch_start huni]
    simp only [Scale.threadLaunch, hth, if_pos (hagent r.val pid.val).symm, Option.map_some,
      hbody, hunroll r pid]
  · dsimp only [k6RawLaunchOf, Unroll.threadLaunchWithPutBlock, Unroll.threadLaunchWith]
    rw [hth]
    simp only [if_pos (hagent r.val pid.val).symm, hsigReg r.val pid.val]

/-- Segment 1 execution for `k6DispSplitsLoop` (`for e in T.serial(tx, 6 // 2, 1): ...`):
reads only `cumsumAddr r (3*pid + 0..3)` and writes `splitsSrcAddr r (4*pid + 0..2)`. -/
private theorem k6_dispSplitsLoop_fx {ctx : Worker} {r pid : Fin 2} {f : Expr.Frame}
    (hfixE : `e ∉ f.fixed)
    (htx : f.names.lookup `tx = some (.integer 0))
    (hexp : f.names.lookup `exp_st = some (.integer (pid.val * 3)))
    (hssb : f.names.lookup `split_src_base = some (.integer (pid.val * 4)))
    (hssrc : f.names.lookup `splits_src = some (.region ⟨⟨.global r.val, bufReg `splits_src, 0⟩, Expr.denseAxes [8], .int, Bool.false⟩))
    (hcs : f.names.lookup `send_splits_cumsum = some (.region ⟨⟨.global r.val, bufReg `send_splits_cumsum, 0⟩, Expr.denseAxes [7], .int, Bool.false⟩))
    (hmeta : K6DispatchMeta f.memory) :
    let w0 := (splitsSrcAddr r.val (pid.val * 4 + 0), MemCell.of .int (k6DispSplitVal r.val pid.val 0))
    let w1 := (splitsSrcAddr r.val (pid.val * 4 + 1), MemCell.of .int (k6DispSplitVal r.val pid.val 1))
    let w2 := (splitsSrcAddr r.val (pid.val * 4 + 2), MemCell.of .int (k6DispSplitVal r.val pid.val 2))
    (stmtFx ctx k6DispSplitsLoop).run f = .ok { f with memory := applyCells [w0, w1, w2] f.memory } ∧
    (stmtFx ctx k6DispSplitsLoop).reads f ⊆ k6DispInitReads r.val ∧
    (stmtFx ctx k6DispSplitsLoop).writes f = {w0.1, w1.1, w2.1} := by
  intro w0 w1 w2
  have hnotFixE : f.fixed.contains `e = Bool.false := by
    cases h : f.fixed.contains `e
    · rfl
    · exact absurd (List.contains_iff_mem.mp h) hfixE
  let lf : LoopForm := ⟨.serial, [⟨`e, .ident `tx, .binary .floorDiv (.integer 6) (.integer 2), .integer 1⟩],
    [.assign (.index `splits_src [.atIndex (.binary .add (.ident `split_src_base) (.ident `e))])
      (.binary .sub
        (.index `send_splits_cumsum [.atIndex (.binary .add (.binary .add (.ident `exp_st) (.ident `e)) (.integer 1))])
        (.index `send_splits_cumsum [.atIndex (.binary .add (.ident `exp_st) (.ident `e))]))]⟩
  have hlf : k6DispSplitsLoop.loopForm = .ok lf := rfl
  have hplan : loopPlan f lf = .ok [[(`e, .integer 0)], [(`e, .integer 1)], [(`e, .integer 2)]] := by
    have hstep : loopPlan f lf =
        loopPlanWith (fun val => do
          match ← Expr.eval f val with
          | .integer k => pure k
          | _ => throw "expected a signed int32 loop bound") f.fixed lf := by
      unfold loopPlan loopPlanWith
      simp only [lf, List.map, List.nodup_cons, List.not_mem_nil, not_false_eq_true, List.nodup_nil,
        and_self, decide_true, List.all_cons, List.all_nil, hnotFixE, Bool.not_false, Bool.and_self, ↓reduceIte]
      rfl
    rw [hstep]
    unfold loopPlanWith
    simp only [lf, List.map, List.nodup_cons, List.not_mem_nil, not_false_eq_true, List.nodup_nil,
      and_self, decide_true, List.all_cons, List.all_nil, hnotFixE, Bool.not_false, Bool.and_self, ↓reduceIte,
      Bind.bind, Except.bind, Pure.pure, Except.pure]
    rw [eval_ident f `tx (.integer 0) htx, eval_div_6_2 f,
      show Expr.eval f (.integer 1) = .ok (.integer 1) from by rw [Expr.eval]; rfl]
    rfl
  have hplanRd : planReads f lf = ∅ := by
    ext p; simp only [planReads, lf, loopValues, Set.mem_setOf_eq, Set.mem_empty_iff_false, iff_false, not_exists]
    intro v ⟨hv, hp⟩
    simp only [List.nil_append, List.flatMap_cons, List.flatMap_nil, List.append_nil,
      List.mem_cons, List.not_mem_nil, or_false] at hv
    rcases hv with rfl | rfl | rfl <;> simp [Expr.evalReads] at hp
  have hneReg : bufReg `send_splits_cumsum ≠ bufReg `splits_src := bufReg_ne
  have hiter : ∀ (e : Nat) (he : e < 3) (σ : DistState),
      K6DispatchMeta σ →
      let g := { f with memory := σ }
      (Fx.scope [(`e, .integer e)] (stmtsFx ctx lf.body)).run g =
        .ok { g with memory := σ.putCell (splitsSrcAddr r.val (pid.val * 4 + e)) (.of .int (k6DispSplitVal r.val pid.val e)) } ∧
      (Fx.scope [(`e, .integer e)] (stmtsFx ctx lf.body)).reads g ⊆ k6DispInitReads r.val ∧
      (Fx.scope [(`e, .integer e)] (stmtsFx ctx lf.body)).writes g = {splitsSrcAddr r.val (pid.val * 4 + e)} := by
    intro e he σ hσ g
    let g0 : Expr.Frame := { g with names := (`e, .integer e) :: g.names, fixed := `e :: g.fixed }
    have hevIdx : Expr.eval g0 (.binary .add (.ident `split_src_base) (.ident `e)) =
        .ok (.integer ((pid.val * 4 + e : Nat) : Int)) := by
      refine eval_bin_add_nat g0 _ _ (pid.val * 4) e (by omega) (by omega) ?_ ?_
      · exact eval_ident g0 `split_src_base _ (by simp [g0, g, lookup_cons_ne (by decide : `split_src_base ≠ `e), hssb])
      · exact eval_ident g0 `e _ (by simp [g0, List.lookup])
    have hevIdxRd : Expr.evalReads g0 (.binary .add (.ident `split_src_base) (.ident `e)) = ∅ := by
      simp [Expr.evalReads]
    have hevI1 : Expr.eval g0 (.binary .add (.ident `exp_st) (.ident `e)) =
        .ok (.integer ((pid.val * 3 + e : Nat) : Int)) := by
      refine eval_bin_add_nat g0 _ _ (pid.val * 3) e (by omega) (by omega) ?_ ?_
      · exact eval_ident g0 `exp_st _ (by simp [g0, g, lookup_cons_ne (by decide : `exp_st ≠ `e), hexp])
      · exact eval_ident g0 `e _ (by simp [g0, List.lookup])
    have hevI2 : Expr.eval g0 (.binary .add (.binary .add (.ident `exp_st) (.ident `e)) (.integer 1)) =
        .ok (.integer ((pid.val * 3 + e + 1 : Nat) : Int)) :=
      eval_bin_add_nat g0 _ _ (pid.val * 3 + e) 1 (by omega) (by omega) hevI1 (by rw [Expr.eval]; rfl)
    have hcs0 : g0.names.lookup `send_splits_cumsum =
        some (.region ⟨⟨.global r.val, bufReg `send_splits_cumsum, 0⟩, Expr.denseAxes [7], .int, Bool.false⟩) := by
      simp [g0, g, lookup_cons_ne (by decide : `send_splits_cumsum ≠ `e), hcs]
    have hss0 : g0.names.lookup `splits_src =
        some (.region ⟨⟨.global r.val, bufReg `splits_src, 0⟩, Expr.denseAxes [8], .int, Bool.false⟩) := by
      simp [g0, g, lookup_cons_ne (by decide : `splits_src ≠ `e), hssrc]
    let a := (k6DispCumsum r.val (pid.val * 3 + e + 1)).toNat
    let b := (k6DispCumsum r.val (pid.val * 3 + e)).toNat
    have hvalFacts : a < 16 ∧ b < 16 ∧ b ≤ a ∧
        k6DispCumsum r.val (pid.val * 3 + e + 1) = (a : Int) ∧
        k6DispCumsum r.val (pid.val * 3 + e) = (b : Int) ∧
        k6DispSplitVal r.val pid.val e = ((a - b : Nat) : Int) ∧
        0 ≤ k6DispSplitVal r.val pid.val e ∧ k6DispSplitVal r.val pid.val e < 4 ∧
        0 ≤ k6DispCumsum r.val (pid.val * 3 + e) ∧ k6DispCumsum r.val (pid.val * 3 + e) < 4 ∧
        0 ≤ k6DispCumsum r.val (pid.val * 3 + e + 1) ∧ k6DispCumsum r.val (pid.val * 3 + e + 1) < 4 := by
      dsimp only [a, b]
      fin_cases r <;> fin_cases pid <;> interval_cases e <;>
        exact ⟨by decide, by decide, by decide, rfl, rfl, rfl,
          by decide, by decide, by decide, by decide, by decide, by decide⟩
    rcases hvalFacts with ⟨ha, hb, hba, hca, hcb, hsp, hsplo, hsphi, hc1lo, hc1hi, hc2lo, hc2hi⟩
    have hc1 := eval_index_int1d (f := g0) hcs0 hevI1 (by simp [Expr.evalReads]) (by omega)
      (hσ r ⟨pid.val * 3 + e, by omega⟩) hc1lo hc1hi
    have hc2 := eval_index_int1d (f := g0) hcs0 hevI2 (by simp [Expr.evalReads]) (by omega)
      (hσ r ⟨pid.val * 3 + e + 1, by omega⟩) hc2lo hc2hi
    have hrhs : Expr.eval g0 (.binary .sub
        (.index `send_splits_cumsum [.atIndex (.binary .add (.binary .add (.ident `exp_st) (.ident `e)) (.integer 1))])
        (.index `send_splits_cumsum [.atIndex (.binary .add (.ident `exp_st) (.ident `e))])) =
        .ok (.integer (k6DispSplitVal r.val pid.val e)) := by
      rw [hsp]; exact eval_bin_sub_nat g0 _ _ a b ha hb hba (by rw [← hca]; exact hc2.1) (by rw [← hcb]; exact hc1.1)
    have hrhsRd : Expr.evalReads g0 (.binary .sub
        (.index `send_splits_cumsum [.atIndex (.binary .add (.binary .add (.ident `exp_st) (.ident `e)) (.integer 1))])
        (.index `send_splits_cumsum [.atIndex (.binary .add (.ident `exp_st) (.ident `e))])) =
        {cumsumAddr r.val (pid.val * 3 + e + 1), cumsumAddr r.val (pid.val * 3 + e)} := by
      rw [Expr.evalReads, hc2.2, hc1.2]
      ext p; simp [cumsumAddr, or_comm]
    have hst := stmtFx_assign_index_int1d (ctx := ctx) (f := g0) hss0 hevIdx hevIdxRd (by omega)
      hrhs hrhsRd hsplo hsphi
    have hg0eq :
        ({ g with
          names := [(`e, Expr.Scalar.integer (e : Int))] ++ g.names,
          fixed := List.map Prod.fst [(`e, Expr.Scalar.integer (e : Int))] ++ g.fixed } : Expr.Frame) = g0 := rfl
    refine ⟨?_, ?_, ?_⟩
    · simp only [Fx.scope, Exec.iteration, lf, stmtsFx, Fx.seq, Fx.ok, Bind.bind, Except.bind,
        Pure.pure, Except.pure, hg0eq]
      rw [hst.1]; rfl
    · simp only [Fx.scope, lf, stmtsFx, Fx.seq, Fx.ok, hg0eq, hst.1, hst.2.1, Set.union_empty]
      intro p hp
      simp only [Set.mem_insert_iff, Set.mem_singleton_iff] at hp
      rcases hp with rfl | rfl
      · exact ⟨⟨pid.val * 3 + e + 1, by omega⟩, rfl⟩
      · exact ⟨⟨pid.val * 3 + e, by omega⟩, rfl⟩
    · simp only [Fx.scope, lf, stmtsFx, Fx.seq, Fx.ok, hg0eq, hst.1, hst.2.2, Set.union_empty, splitsSrcAddr]
  have hmeta1 : K6DispatchMeta (f.memory.putCell w0.1 w0.2) := by
    intro r' k
    rw [DistState.cell_putCell_ne _ (by intro heq; exact hneReg (congrArg Addr.region heq))]
    exact hmeta r' k
  have hmeta2 : K6DispatchMeta ((f.memory.putCell w0.1 w0.2).putCell w1.1 w1.2) := by
    intro r' k
    rw [DistState.cell_putCell_ne _ (by intro heq; exact hneReg (congrArg Addr.region heq))]
    exact hmeta1 r' k
  have hi0 := hiter 0 (by omega) f.memory hmeta
  have hi1 := hiter 1 (by omega) (f.memory.putCell w0.1 w0.2) hmeta1
  have hi2 := hiter 2 (by omega) ((f.memory.putCell w0.1 w0.2).putCell w1.1 w1.2) hmeta2
  dsimp only [lf] at hi0 hi1 hi2
  simp only [Nat.cast_zero, Nat.cast_one, Nat.cast_ofNat] at hi0 hi1 hi2
  unfold k6DispSplitsLoop at hlf
  refine ⟨?_, ?_, ?_⟩
  · unfold k6DispSplitsLoop stmtFx; rw [hlf]
    simp only [Fx.cond, hplan, Fx.iter, Fx.seq, Fx.ok, Bind.bind, Except.bind, applyCells]
    rw [show f = { f with memory := f.memory } from rfl, hi0.1]; dsimp only
    rw [hi1.1]; dsimp only
    rw [hi2.1]
  · unfold k6DispSplitsLoop stmtFx; rw [hlf]
    simp only [Fx.cond, hplanRd, hplan, Fx.iter, Fx.seq, Fx.ok, Set.empty_union]
    rw [show f = { f with memory := f.memory } from rfl, hi0.1]; dsimp only
    rw [hi1.1]; dsimp only
    rw [hi2.1]; dsimp only
    simp only [Set.union_empty]
    intro p hp
    rcases hp with h0 | h1 | h2
    · exact hi0.2.1 h0
    · exact hi1.2.1 h1
    · exact hi2.2.1 h2
  · unfold k6DispSplitsLoop stmtFx; rw [hlf]
    simp only [Fx.cond, hplan, Fx.iter, Fx.seq, Fx.ok]
    rw [show f = { f with memory := f.memory } from rfl, hi0.1]; dsimp only
    rw [hi1.1]; dsimp only
    rw [hi2.1]; dsimp only
    rw [hi0.2.2, hi1.2.2, hi2.2.2]
    ext p; simp [w0, w1, w2]; tauto

/-- Segment 1 execution for `k6DispSplitsLast` (`if tx == 0: splits_src[split_src_base + 3] = m_st`). -/
private theorem k6_dispSplitsLast_fx {ctx : Worker} {r pid : Fin 2} {f : Expr.Frame}
    (htx : f.names.lookup `tx = some (.integer 0))
    (hssb : f.names.lookup `split_src_base = some (.integer (pid.val * 4)))
    (hmst : f.names.lookup `m_st = some (.integer (k6DispCumsum r.val (pid.val * 3))))
    (hssrc : f.names.lookup `splits_src = some (.region ⟨⟨.global r.val, bufReg `splits_src, 0⟩, Expr.denseAxes [8], .int, Bool.false⟩)) :
    let w3 := (splitsSrcAddr r.val (pid.val * 4 + 3), MemCell.of .int (k6DispSplitVal r.val pid.val 3))
    (stmtFx ctx k6DispSplitsLast).run f = .ok { f with memory := f.memory.putCell w3.1 w3.2 } ∧
    (stmtFx ctx k6DispSplitsLast).reads f = ∅ ∧
    (stmtFx ctx k6DispSplitsLast).writes f = {w3.1} := by
  intro w3
  have hcond : Expr.eval f (.binary .eq (.ident `tx) (.integer 0)) = .ok (.boolean Bool.true) := by
    exact eval_bin_eq_nat f (.ident `tx) (.integer 0) 0 0 (by omega) (by omega)
      (eval_ident f `tx _ htx) (by rw [Expr.eval]; rfl)
  have hidx : Expr.eval f (.binary .add (.ident `split_src_base) (.binary .floorDiv (.integer 6) (.integer 2))) =
      .ok (.integer ((pid.val * 4 + 3 : Nat) : Int)) :=
    eval_bin_add_nat f _ _ (pid.val * 4) 3 (by omega) (by omega) (eval_ident f `split_src_base _ hssb) (eval_div_6_2 f)
  have hmstEq : k6DispCumsum r.val (pid.val * 3) = k6DispSplitVal r.val pid.val 3 ∧
      0 ≤ k6DispSplitVal r.val pid.val 3 ∧ k6DispSplitVal r.val pid.val 3 < 4 := by
    fin_cases r <;> fin_cases pid <;> exact ⟨rfl, by decide, by decide⟩
  have hst := stmtFx_assign_index_int1d (ctx := ctx) (f := f) (R := ∅) hssrc hidx (by simp [Expr.evalReads])
    (by have := pid.isLt; omega) (by rw [← hmstEq.1]; exact eval_ident f `m_st _ hmst) rfl
    hmstEq.2.1 hmstEq.2.2
  have hst' := hst
  simp only [stmtFx] at hst'
  refine ⟨?_, ?_, ?_⟩
  · simp [k6DispSplitsLast, stmtFx, Fx.cond, hcond, stmtsFx, Fx.seq, Fx.ok, Bind.bind, Except.bind,
      hst'.1, w3, splitsSrcAddr]
  · simp [k6DispSplitsLast, stmtFx, Fx.cond, hcond, Expr.evalReads, stmtsFx, Fx.seq, Fx.ok,
      hst'.1, hst'.2.1]
  · simp [k6DispSplitsLast, stmtFx, Fx.cond, hcond, stmtsFx, Fx.seq, Fx.ok,
      hst'.1, hst'.2.2, w3, splitsSrcAddr]

set_option maxHeartbeats 1200000 in
/-- Complete `InitFollows` for K6 Dispatch (`MODE = 0`, parameterized by exit scopes/semantics: covers
standard Dispatch, GPU-scope negative control, and Volatile-wait negative control in one theorem!). -/
private theorem k6_disp_initFollows {p : Program} {w : CellWrites}
    {sScope wScope wSem : String} {sm wm : Dist.Mode}
    (hargs : ∀ r pid : Fin 2, k6ArgsOf p r.val pid.val = .ok (k6DispArgsVal r.val pid.val))
    (huni : Nested.uniformCheck (k6BodyOf p) = .ok ())
    (hbody : k6BodyOf p = k6ParamBody 0 sScope wScope wSem)
    (hunroll : ∀ r pid : Fin 2,
      (Unroll.unrollStart <$> (k6DispArgsVal r.val pid.val).initialCursor k6Layout
        (k6ParamBody 0 sScope wScope wSem) [`signal] none) =
      .ok (k6InitCursor (k6DispArgsVal r.val pid.val) r.val 0 sScope wScope wSem))
    (hlowSt : ∀ r pid : Fin 2,
      Mem.lower .tileScale71e7145 .st sScope "release" (MemCut.args (k6Thread r.val pid.val) (sigAddr pid.val r.val)) =
        some (.lanes [[.access .store (sigAddr pid.val r.val) sm]]))
    (hlowWt : ∀ r pid : Fin 2,
      Comm.lowerWait .eq wScope wSem { MemCut.args (k6Thread r.val pid.val) (sigAddr r.val pid.val) with value := 2 } =
        some (.events [.wait (.word (sigAddr r.val pid.val)) .eq 2 wm]))
    (r pid : Fin 2) :
    ∃ c0, (k6RawLaunchOf p w).start (k6Thread r.val pid.val) = some (.ok c0) ∧
      InitFollows K6DispatchMeta (k6DispInitReads r.val) (k6DispInitWrites r.val pid.val)
        ((k6RawLaunchOf p w).program (k6Thread r.val pid.val)) (k6Thread r.val pid.val)
        (.ok c0) (k6DispActs sm wm r.val pid.val) := by
  obtain ⟨hstart, hprog⟩ := k6Raw_start_and_program hargs k6DispArgsVal_agent (fun _ _ => rfl)
    huni hbody hunroll r pid
  set aVal := k6DispArgsVal r.val pid.val
  set ctx := aVal.worker
  set c0 := k6InitCursor aVal r.val 0 sScope wScope wSem
  refine ⟨c0, hstart, ?_⟩
  rw [hprog]
  let mStInt := k6DispCumsum r.val (pid.val * 3)
  let mEdInt := k6DispCumsum r.val (pid.val * 3 + 3)
  let nRowsNat := (k6DispCumsum r.val (3 * pid.val + 3) - k6DispCumsum r.val (3 * pid.val)).toNat
  have hmNat : mStInt = ((k6DispCumsum r.val (3 * pid.val)).toNat : Int) ∧
      mEdInt = ((k6DispCumsum r.val (3 * pid.val + 3)).toNat : Int) ∧
      (mEdInt - mStInt = (nRowsNat : Int)) ∧
      (k6DispCumsum r.val (3 * pid.val)).toNat < 16 ∧
      (k6DispCumsum r.val (3 * pid.val + 3)).toNat < 16 ∧
      (k6DispCumsum r.val (3 * pid.val)).toNat ≤ (k6DispCumsum r.val (3 * pid.val + 3)).toNat ∧
      0 ≤ mStInt ∧ mStInt < 4 ∧ 0 ≤ mEdInt ∧ mEdInt < 4 := by
    dsimp only [mStInt, mEdInt, nRowsNat]
    fin_cases r <;> fin_cases pid <;>
      exact ⟨rfl, rfl, rfl, by decide, by decide, by decide, by decide, by decide, by decide, by decide⟩
  have hSubNat : (((k6DispCumsum r.val (3 * pid.val + 3)).toNat - (k6DispCumsum r.val (3 * pid.val)).toNat : Nat) : Int) = (nRowsNat : Int) := by
    dsimp only [nRowsNat]; fin_cases r <;> fin_cases pid <;> rfl
  let ns1 : List (Name × Expr.Scalar) :=
    (`split_dst_base, .integer ((r.val * 4 : Nat) : Int)) ::
    (`split_src_base, .integer ((pid.val * 4 : Nat) : Int)) ::
    (`num_rows_cur_block, .integer nRowsNat) ::
    (`m_ed, .integer mEdInt) ::
    (`m_st, .integer mStInt) ::
    (`exp_ed, .integer ((pid.val * 3 + 3 : Nat) : Int)) ::
    (`exp_st, .integer ((pid.val * 3 : Nat) : Int)) ::
    (`tx, .integer 0) ::
    (`rank, .integer r.val) ::
    (SyncCut.threadsName, .integer 1) ::
    (MemCut.ranksName, .integer 2) ::
    c0.names
  let c1 : Scale.Cursor :=
    { c0 with names := ns1, todo := k6DispPureTail sScope wScope wSem }
  have hfixedEq : c0.fixed = [`send_tensor, `data_src, `data_dst, `splits_src, `splits_dst,
      `signal, `send_splits_cumsum, `recv_offset, `pid] := rfl
  have hag : ctx.agent = k6Thread r.val pid.val := k6DispArgsVal_agent r.val pid.val
  have halloc : ctx.allocs = [] := rfl
  have hmode : ctx.mode = .tileScale := rfl
  have hbase1 : K6BaseNames r.val pid.val 0 c1.names :=
    ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
  have htail : Follows (Unroll.programWithPutBlock ctx k6SignalRegion) (k6Thread r.val pid.val)
      (.ok c1) (k6DispActs sm wm r.val pid.val) none := by
    refine k6_dispTail_follows r.isLt pid.isLt hag halloc hmode
      (by show `row ∉ c0.fixed; rw [hfixedEq]; decide)
      (by show `dst_row_base ∉ c0.fixed; rw [hfixedEq]; decide) rfl rfl rfl rfl hbase1
      rfl rfl rfl rfl rfl
      (by change ns1.lookup `m_st = _; rw [← hmNat.1]; rfl)
      rfl rfl rfl rfl
      (hlowSt r pid) (hlowWt r pid)
  have hne : k6DispActs sm wm r.val pid.val ≠ [] := by
    fin_cases r <;> fin_cases pid <;> simp [k6DispActs, k6SyncActs, k6CopyActs, List.range_succ]
  have hnest0 : Macro.anyNestedList (Scale.Cursor.site c0.signals) c0.code = Bool.true := by
    simp [c0, k6InitCursor, k6LoweredParamBody, Scale.Cursor.code,
      k6DispBranchBody, k6DynLoop, k6DispPut1Stmt, k6DispSplitsLoop, k6DispSplitsLast,
      Scale.Cursor.site, Elab.isSyncCall, syncSignature?, Macro.anyNestedList, Macro.anyNested,
      MemCut.declareRanks, SyncCut.declareThreads, Params.valueRefs, Params.attributeBase]
  have hnest1 : Macro.anyNestedList (Scale.Cursor.site c1.signals) c1.code = Bool.true := by
    simp [c1, c0, k6InitCursor, k6DispPureTail, Scale.Cursor.code, k6DynLoop, k6DispPut1Stmt,
      Scale.Cursor.site, Elab.isSyncCall, syncSignature?, Macro.anyNestedList, Macro.anyNested]
  have hchk : Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c0 =
      Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1 := by
    funext rest fr
    unfold Unroll.checkWith
    rw [cutInWith_cursor_irrel Cursor.resolveCutWithPutBlock ctx k6SignalRegion
      (Nested.resume c0 rest) (Nested.resume c1 rest) fr rfl rfl rfl]
  refine initFollows_of_walk_prefix (c1 := c1) rfl rfl rfl (fun σ hmeta => ?_) htail hne
  unfold Unroll.walkWithPutBlock Unroll.walkWith
  rw [if_pos hnest0, if_pos hnest1, hchk]
  simp only [c0, c1, k6InitCursor, LocalWord.writeback, Walk.seq, Walk.fx, Fx.seq, Fx.ok,
    Bind.bind, Except.bind, Set.empty_union]
  -- Step the 9 top-level statements before the `MODE == 0` branch
  let f0 := (k6InitCursor aVal r.val 0 sScope wScope wSem).frame σ
  let f1 := { f0 with names := (MemCut.ranksName, .integer 2) :: f0.names }
  let f2 := { f1 with names := (SyncCut.threadsName, .integer 1) :: f1.names }
  let f3 := { f2 with names := (`rank, .integer r.val) :: f2.names }
  let f4 := { f3 with names := (`tx, .integer 0) :: f3.names }
  let f5 := { f4 with names := (`exp_st, .integer ((pid.val * 3 : Nat) : Int)) :: f4.names }
  let f6 := { f5 with names := (`exp_ed, .integer ((pid.val * 3 + 3 : Nat) : Int)) :: f5.names }
  let f7 := { f6 with names := (`m_st, .integer mStInt) :: f6.names }
  let f8 := { f7 with names := (`m_ed, .integer mEdInt) :: f7.names }
  let f9 := { f8 with names := (`num_rows_cur_block, .integer nRowsNat) :: f8.names }
  let f10 := { f9 with names := (`split_src_base, .integer ((pid.val * 4 : Nat) : Int)) :: f9.names }
  let f11 := { f10 with names := (`split_dst_base, .integer ((r.val * 4 : Nat) : Int)) :: f10.names }
  have hs1 := stmtFx_assign_var (ctx := ctx) (f := f0) (x := MemCut.ranksName) (rhs := .integer 2) (v := 2) (R := ∅)
    (fun _ _ h => by cases h) (by change MemCut.ranksName ∉ c0.fixed; rw [hfixedEq]; decide)
    rfl (by rw [Expr.eval]; rfl) rfl
  have hs2 := stmtFx_assign_var (ctx := ctx) (f := f1) (x := SyncCut.threadsName) (rhs := .integer 1) (v := 1) (R := ∅)
    (fun _ _ h => by cases h) (by change SyncCut.threadsName ∉ c0.fixed; rw [hfixedEq]; decide)
    rfl (by rw [Expr.eval]; rfl) rfl
  have hs3 := stmtFx_assign_var (ctx := ctx) (f := f2) (x := `rank) (rhs := .integer r.val) (v := r.val) (R := ∅)
    (fun _ _ h => by cases h) (by change `rank ∉ c0.fixed; rw [hfixedEq]; decide)
    rfl (by rw [Expr.eval, if_pos (by have := r.isLt; omega)]; rfl) rfl
  have hs4 := stmtFx_assign_var (ctx := ctx) (f := f3) (x := `tx) (rhs := .integer 0) (v := 0) (R := ∅)
    (fun _ _ h => by cases h) (by change `tx ∉ c0.fixed; rw [hfixedEq]; decide)
    rfl (by rw [Expr.eval]; rfl) rfl
  have hs5 := stmtFx_assign_var (ctx := ctx) (f := f4) (x := `exp_st) (v := ((pid.val * 3 : Nat) : Int)) (R := ∅)
    (fun _ _ h => by cases h) (by change `exp_st ∉ c0.fixed; rw [hfixedEq]; decide)
    rfl
    (eval_bin_mul_nat f4 _ _ pid.val 3 (by omega) (by omega)
      (eval_ident f4 `pid _ rfl) (eval_div_6_2 f4))
    (by simp [Expr.evalReads])
  have hs6 := stmtFx_assign_var (ctx := ctx) (f := f5) (x := `exp_ed) (v := ((pid.val * 3 + 3 : Nat) : Int)) (R := ∅)
    (fun _ _ h => by cases h) (by change `exp_ed ∉ c0.fixed; rw [hfixedEq]; decide)
    rfl
    (eval_bin_add_nat f5 _ _ (pid.val * 3) 3 (by omega) (by omega)
      (eval_ident f5 `exp_st _ rfl) (eval_div_6_2 f5))
    (by simp [Expr.evalReads])
  have hev7 := eval_index_int1d (f := f6) rfl
    (eval_ident f6 `exp_st _ rfl) rfl (by omega)
    (hmeta r ⟨pid.val * 3, by omega⟩) hmNat.2.2.2.2.2.2.1 hmNat.2.2.2.2.2.2.2.1
  have hs7 := stmtFx_assign_var (ctx := ctx) (f := f6) (x := `m_st) (v := mStInt)
    (R := {cumsumAddr r.val (pid.val * 3)})
    (fun _ _ h => by cases h) (by change `m_st ∉ c0.fixed; rw [hfixedEq]; decide)
    rfl hev7.1 hev7.2
  have hev8 := eval_index_int1d (f := f7) rfl
    (eval_ident f7 `exp_ed _ rfl) rfl (by omega)
    (hmeta r ⟨pid.val * 3 + 3, by omega⟩) hmNat.2.2.2.2.2.2.2.2.1 hmNat.2.2.2.2.2.2.2.2.2
  have hs8 := stmtFx_assign_var (ctx := ctx) (f := f7) (x := `m_ed) (v := mEdInt)
    (R := {cumsumAddr r.val (pid.val * 3 + 3)})
    (fun _ _ h => by cases h) (by change `m_ed ∉ c0.fixed; rw [hfixedEq]; decide)
    rfl hev8.1 hev8.2
  have hev9 : Expr.eval f8 (.binary .sub (.ident `m_ed) (.ident `m_st)) = .ok (.integer nRowsNat) := by
    have hsub := eval_bin_sub_nat f8 (.ident `m_ed) (.ident `m_st)
      (k6DispCumsum r.val (3 * pid.val + 3)).toNat (k6DispCumsum r.val (3 * pid.val)).toNat
      hmNat.2.2.2.2.1 hmNat.2.2.2.1 hmNat.2.2.2.2.2.1
      (by rw [← hmNat.2.1]; exact eval_ident f8 `m_ed _ rfl)
      (by rw [← hmNat.1]; exact eval_ident f8 `m_st _ rfl)
    rwa [hSubNat] at hsub
  have hs9 := stmtFx_assign_var (ctx := ctx) (f := f8) (x := `num_rows_cur_block) (v := nRowsNat) (R := ∅)
    (fun _ _ h => by cases h) (by change `num_rows_cur_block ∉ c0.fixed; rw [hfixedEq]; decide)
    rfl hev9 (by simp [Expr.evalReads])
  have hev10 : Expr.eval f9 (.binary .add (.ident `exp_st) (.ident `pid)) = .ok (.integer ((pid.val * 4 : Nat) : Int)) := by
    have h := eval_bin_add_nat f9 _ _ (pid.val * 3) pid.val (by omega) (by omega)
      (eval_ident f9 `exp_st _ rfl) (eval_ident f9 `pid _ rfl)
    have hEq : pid.val * 3 + pid.val = pid.val * 4 := by omega
    rwa [hEq] at h
  have hs10 := stmtFx_assign_var (ctx := ctx) (f := f9) (x := `split_src_base) (v := ((pid.val * 4 : Nat) : Int)) (R := ∅)
    (fun _ _ h => by cases h) (by change `split_src_base ∉ c0.fixed; rw [hfixedEq]; decide)
    rfl hev10 (by simp [Expr.evalReads])
  have hev11 : Expr.eval f10 (.binary .add
        (.binary .mul (.integer 0) (.binary .add (.integer 6) (.integer 2)))
        (.binary .mul (.ident `rank) (.binary .add (.binary .floorDiv (.integer 6) (.integer 2)) (.integer 1)))) =
      .ok (.integer ((r.val * 4 : Nat) : Int)) := by
    have h0m : Expr.eval f10 (.binary .mul (.integer 0) (.binary .add (.integer 6) (.integer 2))) = .ok (.integer 0) := by
      have h62 := eval_bin_add_nat f10 (.integer 6) (.integer 2) 6 2 (by omega) (by omega)
        (by rw [Expr.eval]; rfl) (by rw [Expr.eval]; rfl)
      rw [Expr.eval]
      · rw [show Expr.eval f10 (.integer 0) = .ok (.integer 0) from by rw [Expr.eval]; rfl, h62]; rfl
      · intro h; cases h
      · intro h; cases h
    have h31 : Expr.eval f10 (.binary .add (.binary .floorDiv (.integer 6) (.integer 2)) (.integer 1)) = .ok (.integer 4) :=
      eval_bin_add_nat f10 _ _ 3 1 (by omega) (by omega) (eval_div_6_2 f10) (by rw [Expr.eval]; rfl)
    have hrm := eval_bin_mul_nat f10 _ _ r.val 4 (by omega) (by omega)
      (eval_ident f10 `rank _ rfl) h31
    simpa using eval_bin_add_nat f10 _ _ 0 (r.val * 4) (by omega) (by omega) h0m hrm
  have hs11 := stmtFx_assign_var (ctx := ctx) (f := f10) (x := `split_dst_base) (v := ((r.val * 4 : Nat) : Int)) (R := ∅)
    (fun _ _ h => by cases h) (by change `split_dst_base ∉ c0.fixed; rw [hfixedEq]; decide)
    rfl hev11 (by simp [Expr.evalReads])
  have hlp := k6_dispSplitsLoop_fx (ctx := ctx) (r := r) (pid := pid) (f := f11)
    (by change `e ∉ c0.fixed; rw [hfixedEq]; decide)
    rfl rfl rfl rfl rfl hmeta
  set w0 := (splitsSrcAddr r.val (pid.val * 4 + 0), MemCell.of .int (k6DispSplitVal r.val pid.val 0))
  set w1 := (splitsSrcAddr r.val (pid.val * 4 + 1), MemCell.of .int (k6DispSplitVal r.val pid.val 1))
  set w2 := (splitsSrcAddr r.val (pid.val * 4 + 2), MemCell.of .int (k6DispSplitVal r.val pid.val 2))
  set w3 := (splitsSrcAddr r.val (pid.val * 4 + 3), MemCell.of .int (k6DispSplitVal r.val pid.val 3))
  let f12 := { f11 with memory := applyCells [w0, w1, w2] f11.memory }
  have hlast := k6_dispSplitsLast_fx (ctx := ctx) (r := r) (pid := pid) (f := f12)
    rfl rfl rfl rfl
  -- Step `walkL` cleanly through all 9 prefix statements + `branch (0 == 0)` + 4 Dispatch statements
  have hw1 {ss after K} := walkL_step_plain (chk := Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
    (s0 := MemCut.declareRanks 2) (signals := [`signal]) (ss := ss) (after := after) (K := K)
    (by simp [Unroll.stop, Scale.Cursor.site, MemCut.declareRanks, Unroll.unitHead?])
    (by simp [Unroll.dynamicCells?, MemCut.declareRanks])
    (by simp [Macro.anyNested, Unroll.stop, Scale.Cursor.site, MemCut.declareRanks, Unroll.unitHead?])
    (fun _ _ _ h => by cases h) hs1.1
  have hw2 {ss after K} := walkL_step_plain (chk := Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
    (s0 := SyncCut.declareThreads 1) (signals := [`signal]) (ss := ss) (after := after) (K := K)
    (by simp [Unroll.stop, Scale.Cursor.site, SyncCut.declareThreads, Unroll.unitHead?])
    (by simp [Unroll.dynamicCells?, SyncCut.declareThreads])
    (by simp [Macro.anyNested, Unroll.stop, Scale.Cursor.site, SyncCut.declareThreads, Unroll.unitHead?])
    (fun _ _ _ h => by cases h) hs2.1
  have hassignPlain : ∀ (x : Name) (v : Value),
      (∀ c a, v ≠ .call c a) →
      Unroll.stop [`signal] (.assign (.variable x) v) = Bool.false ∧
      Macro.anyNested (Unroll.stop [`signal]) (.assign (.variable x) v) = Bool.false := by
    intro x v hnc
    have hs : Unroll.stop [`signal] (.assign (.variable x) v) = Bool.false := by
      cases v with
      | call c a => exact absurd rfl (hnc c a)
      | _ => simp [Unroll.stop, Scale.Cursor.site, Unroll.unitHead?]
    exact ⟨hs, by simp [Macro.anyNested, hs]⟩
  have hw3 {ss after K} := walkL_step_plain (chk := Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
    (s0 := .assign (.variable `rank) (.integer r.val)) (signals := [`signal]) (ss := ss) (after := after) (K := K)
    (hassignPlain _ _ (fun _ _ h => by cases h)).1 (by simp [Unroll.dynamicCells?])
    (hassignPlain _ _ (fun _ _ h => by cases h)).2 (fun _ _ _ h => by cases h) hs3.1
  have hw4 {ss after K} := walkL_step_plain (chk := Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
    (s0 := .assign (.variable `tx) (.integer 0)) (signals := [`signal]) (ss := ss) (after := after) (K := K)
    (hassignPlain _ _ (fun _ _ h => by cases h)).1 (by simp [Unroll.dynamicCells?])
    (hassignPlain _ _ (fun _ _ h => by cases h)).2 (fun _ _ _ h => by cases h) hs4.1
  have hw5 {ss after K} := walkL_step_plain (chk := Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
    (s0 := .assign (.variable `exp_st) (.binary .mul (.ident `pid) (.binary .floorDiv (.integer 6) (.integer 2)))) (signals := [`signal]) (ss := ss) (after := after) (K := K)
    (hassignPlain _ _ (fun _ _ h => by cases h)).1 (by simp [Unroll.dynamicCells?])
    (hassignPlain _ _ (fun _ _ h => by cases h)).2 (fun _ _ _ h => by cases h) hs5.1
  have hw6 {ss after K} := walkL_step_plain (chk := Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
    (s0 := .assign (.variable `exp_ed) (.binary .add (.ident `exp_st) (.binary .floorDiv (.integer 6) (.integer 2)))) (signals := [`signal]) (ss := ss) (after := after) (K := K)
    (hassignPlain _ _ (fun _ _ h => by cases h)).1 (by simp [Unroll.dynamicCells?])
    (hassignPlain _ _ (fun _ _ h => by cases h)).2 (fun _ _ _ h => by cases h) hs6.1
  have hw7 {ss after K} := walkL_step_plain (chk := Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
    (s0 := .assign (.variable `m_st) (.index `send_splits_cumsum [.atIndex (.ident `exp_st)])) (signals := [`signal]) (ss := ss) (after := after) (K := K)
    (hassignPlain _ _ (fun _ _ h => by cases h)).1 (by simp [Unroll.dynamicCells?])
    (hassignPlain _ _ (fun _ _ h => by cases h)).2 (fun _ _ _ h => by cases h) hs7.1
  have hw8 {ss after K} := walkL_step_plain (chk := Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
    (s0 := .assign (.variable `m_ed) (.index `send_splits_cumsum [.atIndex (.ident `exp_ed)])) (signals := [`signal]) (ss := ss) (after := after) (K := K)
    (hassignPlain _ _ (fun _ _ h => by cases h)).1 (by simp [Unroll.dynamicCells?])
    (hassignPlain _ _ (fun _ _ h => by cases h)).2 (fun _ _ _ h => by cases h) hs8.1
  have hw9 {ss after K} := walkL_step_plain (chk := Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
    (s0 := .assign (.variable `num_rows_cur_block) (.binary .sub (.ident `m_ed) (.ident `m_st))) (signals := [`signal]) (ss := ss) (after := after) (K := K)
    (hassignPlain _ _ (fun _ _ h => by cases h)).1 (by simp [Unroll.dynamicCells?])
    (hassignPlain _ _ (fun _ _ h => by cases h)).2 (fun _ _ _ h => by cases h) hs9.1
  have hw10 {ss after K} := walkL_step_plain (chk := Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
    (s0 := .assign (.variable `split_src_base) (.binary .add (.ident `exp_st) (.ident `pid))) (signals := [`signal]) (ss := ss) (after := after) (K := K)
    (hassignPlain _ _ (fun _ _ h => by cases h)).1 (by simp [Unroll.dynamicCells?])
    (hassignPlain _ _ (fun _ _ h => by cases h)).2 (fun _ _ _ h => by cases h) hs10.1
  have hw11 {ss after K} := walkL_step_plain (chk := Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
    (s0 := .assign (.variable `split_dst_base)
      (.binary .add (.binary .mul (.integer 0) (.binary .add (.integer 6) (.integer 2)))
        (.binary .mul (.ident `rank) (.binary .add (.binary .floorDiv (.integer 6) (.integer 2)) (.integer 1)))))
    (signals := [`signal]) (ss := ss) (after := after) (K := K)
    (hassignPlain _ _ (fun _ _ h => by cases h)).1 (by simp [Unroll.dynamicCells?])
    (hassignPlain _ _ (fun _ _ h => by cases h)).2 (fun _ _ _ h => by cases h) hs11.1
  have hlpNotStop : Unroll.stop [`signal] k6DispSplitsLoop = Bool.false := by
    simp [Unroll.stop, Scale.Cursor.site, k6DispSplitsLoop, Unroll.unitHead?]
  have hlpNotDyn : Unroll.dynamicCells? (Unroll.threadScalarCells ctx.allocs) [`signal] k6DispSplitsLoop = none := by
    simp [halloc, Unroll.dynamicCells?, k6DispSplitsLoop, Statement.loopForm, Macro.anyNestedList, Macro.anyNested,
      Unroll.stop, Scale.Cursor.site, Unroll.unitHead?]
    split <;> first | rfl | (split <;> rfl)
  have hlpNotNest : Macro.anyNested (Unroll.stop [`signal]) k6DispSplitsLoop = Bool.false := by
    simp [Macro.anyNested, Macro.anyNestedList, k6DispSplitsLoop, Unroll.stop, Scale.Cursor.site, Unroll.unitHead?]
  have hw12 {ss after K} := walkL_step_plain (chk := Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
    (s0 := k6DispSplitsLoop) (signals := [`signal]) (ss := ss) (after := after) (K := K)
    hlpNotStop hlpNotDyn hlpNotNest (fun _ _ _ h => by cases h) hlp.1
  have hlastStep : ∀ (ss after : List Statement) (K : Walk),
      (Unroll.walkL ctx [`signal] (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
        (k6DispSplitsLast :: ss) after K).run f12 =
        (Unroll.walkL ctx [`signal] (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
          ss after K).run { f12 with memory := f12.memory.putCell w3.1 w3.2 } ∧
      (Unroll.walkL ctx [`signal] (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
        (k6DispSplitsLast :: ss) after K).reads f12 =
        (Unroll.walkL ctx [`signal] (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
          ss after K).reads { f12 with memory := f12.memory.putCell w3.1 w3.2 } ∧
      (Unroll.walkL ctx [`signal] (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
        (k6DispSplitsLast :: ss) after K).writes f12 =
        {w3.1} ∪ (Unroll.walkL ctx [`signal] (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
          ss after K).writes { f12 with memory := f12.memory.putCell w3.1 w3.2 } := by
    intro ss after K
    rw [Unroll.walkL, k6DispSplitsLast, Unroll.walkS.eq_def]
    have hns : Unroll.stop [`signal] (.branch (.binary .eq (.ident `tx) (.integer 0))
        [.assign (.index `splits_src [.atIndex (.binary .add (.ident `split_src_base) (.binary .floorDiv (.integer 6) (.integer 2)))]) (.ident `m_st)] []) = Bool.false := by
      simp [Unroll.stop, Scale.Cursor.site, Params.valueRefs, Params.attributeBase, Unroll.unitHead?]
    have hnn : (Macro.anyNestedList (Unroll.stop [`signal])
        [.assign (.index `splits_src [.atIndex (.binary .add (.ident `split_src_base) (.binary .floorDiv (.integer 6) (.integer 2)))]) (.ident `m_st)] ||
        Macro.anyNestedList (Unroll.stop [`signal]) []) = Bool.false := by
      simp [Macro.anyNestedList, Macro.anyNested, Unroll.stop, Scale.Cursor.site, Unroll.unitHead?]
    simp only [hns, hnn, Bool.false_eq_true, ↓reduceIte, Walk.seq, Walk.fx, Fx.seq]
    have hlast' := hlast
    dsimp only [k6DispSplitsLast] at hlast'
    rw [hlast'.1, hlast'.2.1, hlast'.2.2, Set.empty_union]
    exact ⟨rfl, rfl, rfl⟩
  have hbrStep : ∀ (after : List Statement) (K : Walk),
      (Unroll.walkL ctx [`signal] (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
        (.branch (.binary .eq (.integer 0) (.integer 0)) k6DispBranchBody k6CombBranchBody :: after) [] K).run f9 =
        (Unroll.walkL ctx [`signal] (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
          k6DispBranchBody after (Unroll.walkL ctx [`signal] (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1) after [] K)).run f9 ∧
      (Unroll.walkL ctx [`signal] (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
        (.branch (.binary .eq (.integer 0) (.integer 0)) k6DispBranchBody k6CombBranchBody :: after) [] K).reads f9 =
        (Unroll.walkL ctx [`signal] (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
          k6DispBranchBody after (Unroll.walkL ctx [`signal] (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1) after [] K)).reads f9 ∧
      (Unroll.walkL ctx [`signal] (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
        (.branch (.binary .eq (.integer 0) (.integer 0)) k6DispBranchBody k6CombBranchBody :: after) [] K).writes f9 =
        (Unroll.walkL ctx [`signal] (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
          k6DispBranchBody after (Unroll.walkL ctx [`signal] (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1) after [] K)).writes f9 := by
    intro after K
    rw [Unroll.walkL, Unroll.walkS.eq_def]
    have hns : Unroll.stop [`signal] (.branch (.binary .eq (.integer 0) (.integer 0)) k6DispBranchBody k6CombBranchBody) = Bool.false := by
      simp [Unroll.stop, Scale.Cursor.site, Params.valueRefs, Unroll.unitHead?]
    have hneBr : (Macro.anyNestedList (Unroll.stop [`signal]) k6DispBranchBody ||
        Macro.anyNestedList (Unroll.stop [`signal]) k6CombBranchBody) = Bool.true := by
      simp [k6DispBranchBody, k6DynLoop, k6DispPut1Stmt, k6DispSplitsLoop, k6DispSplitsLast,
        Macro.anyNestedList, Macro.anyNested, Unroll.stop, Scale.Cursor.site, Elab.isSyncCall,
        syncSignature?, Unroll.unitHead?]
    have hcond0 : Expr.eval f9 (.binary .eq (.integer 0) (.integer 0)) = .ok (.boolean Bool.true) :=
      eval_bin_eq_nat f9 (.integer 0) (.integer 0) 0 0 (by omega) (by omega)
        (by rw [Expr.eval]; rfl) (by rw [Expr.eval]; rfl)
    simp only [hns, Bool.false_eq_true, ↓reduceIte, hneBr, Walk.cond, Walk.fx, Fx.cond,
      hcond0, Expr.evalReads, Bind.bind, Except.bind, Set.empty_union, List.append_nil]
    exact ⟨trivial, trivial, trivial⟩
  have hwalkLAppend : ∀ (xs ys : List Statement) (K : Walk),
      Unroll.walkL ctx [`signal] (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
        (xs ++ ys) [] K =
      Unroll.walkL ctx [`signal] (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
        xs ys (Unroll.walkL ctx [`signal] (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1) ys [] K) := by
    intro xs ys K
    induction xs with
    | nil => rfl
    | cons x xs ih =>
      simp only [List.cons_append, Unroll.walkL]
      rw [ih]; simp [List.append_nil]
  have hf13 : ({ f12 with memory := f12.memory.putCell w3.1 w3.2 } : Expr.Frame) =
      c1.frame (applyCells (k6DispInitWrites r.val pid.val) σ) := rfl
  refine ⟨?_, ?_, ?_⟩
  · change (Unroll.walkL ctx [`signal] (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
      (k6LoweredParamBody r.val 0 sScope wScope wSem) [] _).run f0 = _
    unfold k6LoweredParamBody
    simp only [List.cons_append]
    rw [hw1.1, hw2.1, hw3.1, hw4.1, hw5.1, hw6.1, hw7.1, hw8.1, hw9.1, (hbrStep _ _).1]
    unfold k6DispBranchBody
    rw [hw10.1, hw11.1, hw12.1, (hlastStep _ _ _).1, hf13]
    rw [← hwalkLAppend]; rfl
  · change (Unroll.walkL ctx [`signal] (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
      (k6LoweredParamBody r.val 0 sScope wScope wSem) [] _).reads f0 ⊆ _
    unfold k6LoweredParamBody
    simp only [List.cons_append]
    rw [hw1.2.1, hw2.2.1, hw3.2.1, hw4.2.1, hw5.2.1, hw6.2.1, hw7.2.1, hw8.2.1, hw9.2.1, (hbrStep _ _).2.1]
    unfold k6DispBranchBody
    rw [hw10.2.1, hw11.2.1, hw12.2.1, (hlastStep _ _ _).2.1, hf13, ← hwalkLAppend]
    dsimp only [MemCut.declareRanks, SyncCut.declareThreads]
    rw [hs1.2.1, hs2.2.1, hs3.2.1, hs4.2.1, hs5.2.1, hs6.2.1, hs7.2.1, hs8.2.1, hs9.2.1, hs10.2.1, hs11.2.1]
    simp only [Set.empty_union]
    intro p hp
    rcases hp with h7 | h8 | hlpR | hrest
    · left; rw [Set.mem_singleton_iff] at h7; exact ⟨⟨pid.val * 3, by omega⟩, h7⟩
    · left; rw [Set.mem_singleton_iff] at h8; exact ⟨⟨pid.val * 3 + 3, by omega⟩, h8⟩
    · left; exact hlp.2.1 hlpR
    · right; exact hrest
  · intro p
    change p ∈ (Unroll.walkL ctx [`signal] (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
      (k6LoweredParamBody r.val 0 sScope wScope wSem) [] _).writes f0 ↔ _
    unfold k6LoweredParamBody
    simp only [List.cons_append]
    rw [hw1.2.2, hw2.2.2, hw3.2.2, hw4.2.2, hw5.2.2, hw6.2.2, hw7.2.2, hw8.2.2, hw9.2.2, (hbrStep _ _).2.2]
    unfold k6DispBranchBody
    rw [hw10.2.2, hw11.2.2, hw12.2.2, (hlastStep _ _ _).2.2, hf13, ← hwalkLAppend]
    dsimp only [MemCut.declareRanks, SyncCut.declareThreads]
    rw [hs1.2.2, hs2.2.2, hs3.2.2, hs4.2.2, hs5.2.2, hs6.2.2, hs7.2.2, hs8.2.2, hs9.2.2, hs10.2.2, hs11.2.2, hlp.2.2]
    simp only [Set.empty_union, Set.mem_union, Set.mem_insert_iff, Set.mem_singleton_iff,
      k6DispInitWrites, List.map, List.mem_cons, List.not_mem_nil, or_false]
    tauto

set_option maxHeartbeats 1200000 in
/-- Complete `InitFollows` for K6 Combine (`MODE = 1`). Segment 1 writes ZERO memory cells (`wrs = []`). -/
private theorem k6_comb_initFollows (w : CellWrites) (r pid : Fin 2) :
    ∃ c0, (k6CombineRawLaunch w).start (k6Thread r.val pid.val) = some (.ok c0) ∧
      InitFollows K6CombineMeta (k6CombInitReads r.val) []
        ((k6CombineRawLaunch w).program (k6Thread r.val pid.val)) (k6Thread r.val pid.val)
        (.ok c0) (k6CombActs (.atomic .sys .release) (.atomic .sys .acquire) r.val pid.val) := by
  obtain ⟨hstart, hprog⟩ := k6Raw_start_and_program k6ArgsOf_comb_eq k6CombArgsVal_agent (fun _ _ => rfl)
    k6Body_uniform_comb k6Body_eq_comb k6Comb_unrollStart_eq r pid
  set aVal := k6CombArgsVal r.val pid.val
  set ctx := aVal.worker
  set c0 := k6InitCursor aVal r.val 1 "sys" "sys" "acquire"
  refine ⟨c0, hstart, ?_⟩
  rw [hprog]
  let mStInt := k6CombCumsum r.val (pid.val * 3)
  let mEdInt := k6CombCumsum r.val (pid.val * 3 + 3)
  let nRowsNat := (k6CombCumsum r.val (3 * pid.val + 3) - k6CombCumsum r.val (3 * pid.val)).toNat
  let roffInt := k6CombRecvOff r.val pid.val
  have hmNat : mStInt = ((k6CombCumsum r.val (3 * pid.val)).toNat : Int) ∧
      mEdInt = ((k6CombCumsum r.val (3 * pid.val + 3)).toNat : Int) ∧
      roffInt = ((k6CombRecvOff r.val pid.val).toNat : Int) ∧
      (k6CombCumsum r.val (3 * pid.val)).toNat < 16 ∧
      (k6CombCumsum r.val (3 * pid.val + 3)).toNat < 16 ∧
      (k6CombCumsum r.val (3 * pid.val)).toNat ≤ (k6CombCumsum r.val (3 * pid.val + 3)).toNat ∧
      0 ≤ mStInt ∧ mStInt < 4 ∧ 0 ≤ mEdInt ∧ mEdInt < 4 ∧ 0 ≤ roffInt ∧ roffInt < 4 := by
    dsimp only [mStInt, mEdInt, roffInt]
    fin_cases r <;> fin_cases pid <;>
      exact ⟨rfl, rfl, rfl, by decide, by decide, by decide, by decide, by decide, by decide, by decide, by decide, by decide⟩
  have hSubNat : (((k6CombCumsum r.val (3 * pid.val + 3)).toNat - (k6CombCumsum r.val (3 * pid.val)).toNat : Nat) : Int) = (nRowsNat : Int) := by
    dsimp only [nRowsNat]; fin_cases r <;> fin_cases pid <;> rfl
  let ns1 : List (Name × Expr.Scalar) :=
    (`dst_row_base, .integer roffInt) ::
    (`src_row_base, .integer ((pid.val * 2 : Nat) : Int)) ::
    (`num_rows_cur_block, .integer nRowsNat) ::
    (`m_ed, .integer mEdInt) ::
    (`m_st, .integer mStInt) ::
    (`exp_ed, .integer ((pid.val * 3 + 3 : Nat) : Int)) ::
    (`exp_st, .integer ((pid.val * 3 : Nat) : Int)) ::
    (`tx, .integer 0) ::
    (`rank, .integer r.val) ::
    (SyncCut.threadsName, .integer 1) ::
    (MemCut.ranksName, .integer 2) ::
    c0.names
  let c1 : Scale.Cursor :=
    { c0 with names := ns1, todo := k6CombPureTail "sys" "sys" "acquire" }
  have hfixedEq : c0.fixed = [`send_tensor, `data_src, `data_dst, `splits_src, `splits_dst,
      `signal, `send_splits_cumsum, `recv_offset, `pid] := rfl
  have hag : ctx.agent = k6Thread r.val pid.val := k6CombArgsVal_agent r.val pid.val
  have halloc : ctx.allocs = [] := rfl
  have hmode : ctx.mode = .tileScale := rfl
  have hbase1 : K6BaseNames r.val pid.val 0 c1.names :=
    ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
  have htail : Follows (Unroll.programWithPutBlock ctx k6SignalRegion) (k6Thread r.val pid.val)
      (.ok c1) (k6CombActs (.atomic .sys .release) (.atomic .sys .acquire) r.val pid.val) none := by
    refine k6_combTail_follows r.isLt pid.isLt hag halloc hmode
      (by show `row ∉ c0.fixed; rw [hfixedEq]; decide) rfl rfl rfl rfl hbase1
      rfl rfl rfl
      (by change ns1.lookup `m_st = _; rw [← hmNat.1]; rfl)
      rfl rfl
      (by change ns1.lookup `dst_row_base = _; rw [← hmNat.2.2.1]; rfl)
      rfl rfl
  have hne : k6CombActs (.atomic .sys .release) (.atomic .sys .acquire) r.val pid.val ≠ [] := by
    fin_cases r <;> fin_cases pid <;> simp [k6CombActs, k6SyncActs, k6CopyActs, List.range_succ]
  have hnest0 : Macro.anyNestedList (Scale.Cursor.site c0.signals) c0.code = Bool.true := by
    simp [c0, k6InitCursor, k6LoweredParamBody, Scale.Cursor.code,
      k6DispBranchBody, k6DynLoop, k6DispPut1Stmt, k6DispSplitsLoop, k6DispSplitsLast,
      Scale.Cursor.site, Elab.isSyncCall, syncSignature?, Macro.anyNestedList, Macro.anyNested,
      MemCut.declareRanks, SyncCut.declareThreads, Params.valueRefs, Params.attributeBase]
  have hnest1 : Macro.anyNestedList (Scale.Cursor.site c1.signals) c1.code = Bool.true := by
    simp [c1, c0, k6InitCursor, k6CombPureTail, Scale.Cursor.code, k6DynLoop, k6CombPut1Stmt,
      Scale.Cursor.site, Elab.isSyncCall, syncSignature?, Macro.anyNestedList, Macro.anyNested]
  have hchk : Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c0 =
      Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1 := by
    funext rest fr
    unfold Unroll.checkWith
    rw [cutInWith_cursor_irrel Cursor.resolveCutWithPutBlock ctx k6SignalRegion
      (Nested.resume c0 rest) (Nested.resume c1 rest) fr rfl rfl rfl]
  refine initFollows_of_walk_prefix (c1 := c1) rfl rfl rfl (fun σ hmeta => ?_) htail hne
  unfold Unroll.walkWithPutBlock Unroll.walkWith
  rw [if_pos hnest0, if_pos hnest1, hchk]
  simp only [c0, c1, k6InitCursor, LocalWord.writeback, Walk.seq, Walk.fx, Fx.seq, Fx.ok,
    Bind.bind, Except.bind, Set.empty_union, applyCells]
  let f0 := (k6InitCursor aVal r.val 1 "sys" "sys" "acquire").frame σ
  let f1 := { f0 with names := (MemCut.ranksName, .integer 2) :: f0.names }
  let f2 := { f1 with names := (SyncCut.threadsName, .integer 1) :: f1.names }
  let f3 := { f2 with names := (`rank, .integer r.val) :: f2.names }
  let f4 := { f3 with names := (`tx, .integer 0) :: f3.names }
  let f5 := { f4 with names := (`exp_st, .integer ((pid.val * 3 : Nat) : Int)) :: f4.names }
  let f6 := { f5 with names := (`exp_ed, .integer ((pid.val * 3 + 3 : Nat) : Int)) :: f5.names }
  let f7 := { f6 with names := (`m_st, .integer mStInt) :: f6.names }
  let f8 := { f7 with names := (`m_ed, .integer mEdInt) :: f7.names }
  let f9 := { f8 with names := (`num_rows_cur_block, .integer nRowsNat) :: f8.names }
  let f10 := { f9 with names := (`src_row_base, .integer ((pid.val * 2 : Nat) : Int)) :: f9.names }
  let f11 := { f10 with names := (`dst_row_base, .integer roffInt) :: f10.names }
  have hs1 := stmtFx_assign_var (ctx := ctx) (f := f0) (x := MemCut.ranksName) (rhs := .integer 2) (v := 2) (R := ∅)
    (fun _ _ h => by cases h) (by change MemCut.ranksName ∉ c0.fixed; rw [hfixedEq]; decide)
    rfl (by rw [Expr.eval]; rfl) rfl
  have hs2 := stmtFx_assign_var (ctx := ctx) (f := f1) (x := SyncCut.threadsName) (rhs := .integer 1) (v := 1) (R := ∅)
    (fun _ _ h => by cases h) (by change SyncCut.threadsName ∉ c0.fixed; rw [hfixedEq]; decide)
    rfl (by rw [Expr.eval]; rfl) rfl
  have hs3 := stmtFx_assign_var (ctx := ctx) (f := f2) (x := `rank) (rhs := .integer r.val) (v := r.val) (R := ∅)
    (fun _ _ h => by cases h) (by change `rank ∉ c0.fixed; rw [hfixedEq]; decide)
    rfl (by rw [Expr.eval, if_pos (by have := r.isLt; omega)]; rfl) rfl
  have hs4 := stmtFx_assign_var (ctx := ctx) (f := f3) (x := `tx) (rhs := .integer 0) (v := 0) (R := ∅)
    (fun _ _ h => by cases h) (by change `tx ∉ c0.fixed; rw [hfixedEq]; decide)
    rfl (by rw [Expr.eval]; rfl) rfl
  have hs5 := stmtFx_assign_var (ctx := ctx) (f := f4) (x := `exp_st) (v := ((pid.val * 3 : Nat) : Int)) (R := ∅)
    (fun _ _ h => by cases h) (by change `exp_st ∉ c0.fixed; rw [hfixedEq]; decide)
    rfl
    (eval_bin_mul_nat f4 _ _ pid.val 3 (by omega) (by omega)
      (eval_ident f4 `pid _ rfl) (eval_div_6_2 f4))
    (by simp [Expr.evalReads])
  have hs6 := stmtFx_assign_var (ctx := ctx) (f := f5) (x := `exp_ed) (v := ((pid.val * 3 + 3 : Nat) : Int)) (R := ∅)
    (fun _ _ h => by cases h) (by change `exp_ed ∉ c0.fixed; rw [hfixedEq]; decide)
    rfl
    (eval_bin_add_nat f5 _ _ (pid.val * 3) 3 (by omega) (by omega)
      (eval_ident f5 `exp_st _ rfl) (eval_div_6_2 f5))
    (by simp [Expr.evalReads])
  have hev7 := eval_index_int1d (f := f6) rfl
    (eval_ident f6 `exp_st _ rfl) rfl (by omega)
    (hmeta.1 r ⟨pid.val * 3, by omega⟩) hmNat.2.2.2.2.2.2.1 hmNat.2.2.2.2.2.2.2.1
  have hs7 := stmtFx_assign_var (ctx := ctx) (f := f6) (x := `m_st) (v := mStInt)
    (R := {cumsumAddr r.val (pid.val * 3)})
    (fun _ _ h => by cases h) (by change `m_st ∉ c0.fixed; rw [hfixedEq]; decide)
    rfl hev7.1 hev7.2
  have hev8 := eval_index_int1d (f := f7) rfl
    (eval_ident f7 `exp_ed _ rfl) rfl (by omega)
    (hmeta.1 r ⟨pid.val * 3 + 3, by omega⟩) hmNat.2.2.2.2.2.2.2.2.1 hmNat.2.2.2.2.2.2.2.2.2.1
  have hs8 := stmtFx_assign_var (ctx := ctx) (f := f7) (x := `m_ed) (v := mEdInt)
    (R := {cumsumAddr r.val (pid.val * 3 + 3)})
    (fun _ _ h => by cases h) (by change `m_ed ∉ c0.fixed; rw [hfixedEq]; decide)
    rfl hev8.1 hev8.2
  have hev9 : Expr.eval f8 (.binary .sub (.ident `m_ed) (.ident `m_st)) = .ok (.integer nRowsNat) := by
    have hsub := eval_bin_sub_nat f8 (.ident `m_ed) (.ident `m_st)
      (k6CombCumsum r.val (3 * pid.val + 3)).toNat (k6CombCumsum r.val (3 * pid.val)).toNat
      hmNat.2.2.2.2.1 hmNat.2.2.2.1 hmNat.2.2.2.2.2.1
      (by rw [← hmNat.2.1]; exact eval_ident f8 `m_ed _ rfl)
      (by rw [← hmNat.1]; exact eval_ident f8 `m_st _ rfl)
    rwa [hSubNat] at hsub
  have hs9 := stmtFx_assign_var (ctx := ctx) (f := f8) (x := `num_rows_cur_block) (v := nRowsNat) (R := ∅)
    (fun _ _ h => by cases h) (by change `num_rows_cur_block ∉ c0.fixed; rw [hfixedEq]; decide)
    rfl hev9 (by simp [Expr.evalReads])
  have hev10 : Expr.eval f9 (.binary .add
        (.binary .mul (.integer 0) (.binary .mul (.integer 2) (.integer 2)))
        (.binary .mul (.ident `pid) (.integer 2))) = .ok (.integer ((pid.val * 2 : Nat) : Int)) := by
    have hpm := eval_bin_mul_nat f9 (.ident `pid) (.integer 2) pid.val 2 (by omega) (by omega)
      (eval_ident f9 `pid (.integer pid.val) rfl) (by rw [Expr.eval]; rfl)
    simpa using eval_bin_add_nat f9 _ _ 0 (pid.val * 2) (by omega) (by omega) (eval_zero_mul_2_2 f9) hpm
  have hs10 := stmtFx_assign_var (ctx := ctx) (f := f9) (x := `src_row_base) (v := ((pid.val * 2 : Nat) : Int)) (R := ∅)
    (fun _ _ h => by cases h) (by change `src_row_base ∉ c0.fixed; rw [hfixedEq]; decide)
    rfl hev10 (by simp [Expr.evalReads])
  have hev11 := eval_index_int1d (f := f10) (k := pid.val) rfl
    (eval_ident f10 `pid (.integer pid.val) rfl) rfl (by have := pid.isLt; omega)
    (hmeta.2 r pid) hmNat.2.2.2.2.2.2.2.2.2.2.1 hmNat.2.2.2.2.2.2.2.2.2.2.2
  have hs11 := stmtFx_assign_var (ctx := ctx) (f := f10) (x := `dst_row_base) (v := roffInt)
    (R := {recvOffAddr r.val pid.val})
    (fun _ _ h => by cases h) (by change `dst_row_base ∉ c0.fixed; rw [hfixedEq]; decide)
    rfl hev11.1 hev11.2
  have hw1 {ss after K} := walkL_step_plain (chk := Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
    (s0 := MemCut.declareRanks 2) (signals := [`signal]) (ss := ss) (after := after) (K := K)
    (by simp [Unroll.stop, Scale.Cursor.site, MemCut.declareRanks, Unroll.unitHead?])
    (by simp [Unroll.dynamicCells?, MemCut.declareRanks])
    (by simp [Macro.anyNested, Unroll.stop, Scale.Cursor.site, MemCut.declareRanks, Unroll.unitHead?])
    (fun _ _ _ h => by cases h) hs1.1
  have hw2 {ss after K} := walkL_step_plain (chk := Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
    (s0 := SyncCut.declareThreads 1) (signals := [`signal]) (ss := ss) (after := after) (K := K)
    (by simp [Unroll.stop, Scale.Cursor.site, SyncCut.declareThreads, Unroll.unitHead?])
    (by simp [Unroll.dynamicCells?, SyncCut.declareThreads])
    (by simp [Macro.anyNested, Unroll.stop, Scale.Cursor.site, SyncCut.declareThreads, Unroll.unitHead?])
    (fun _ _ _ h => by cases h) hs2.1
  have hassignPlain : ∀ (x : Name) (v : Value),
      (∀ c a, v ≠ .call c a) →
      Unroll.stop [`signal] (.assign (.variable x) v) = Bool.false ∧
      Macro.anyNested (Unroll.stop [`signal]) (.assign (.variable x) v) = Bool.false := by
    intro x v hnc
    have hs : Unroll.stop [`signal] (.assign (.variable x) v) = Bool.false := by
      cases v with
      | call c a => exact absurd rfl (hnc c a)
      | _ => simp [Unroll.stop, Scale.Cursor.site, Unroll.unitHead?]
    exact ⟨hs, by simp [Macro.anyNested, hs]⟩
  have hw3 {ss after K} := walkL_step_plain (chk := Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
    (s0 := .assign (.variable `rank) (.integer r.val)) (signals := [`signal]) (ss := ss) (after := after) (K := K)
    (hassignPlain _ _ (fun _ _ h => by cases h)).1 (by simp [Unroll.dynamicCells?])
    (hassignPlain _ _ (fun _ _ h => by cases h)).2 (fun _ _ _ h => by cases h) hs3.1
  have hw4 {ss after K} := walkL_step_plain (chk := Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
    (s0 := .assign (.variable `tx) (.integer 0)) (signals := [`signal]) (ss := ss) (after := after) (K := K)
    (hassignPlain _ _ (fun _ _ h => by cases h)).1 (by simp [Unroll.dynamicCells?])
    (hassignPlain _ _ (fun _ _ h => by cases h)).2 (fun _ _ _ h => by cases h) hs4.1
  have hw5 {ss after K} := walkL_step_plain (chk := Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
    (s0 := .assign (.variable `exp_st) (.binary .mul (.ident `pid) (.binary .floorDiv (.integer 6) (.integer 2)))) (signals := [`signal]) (ss := ss) (after := after) (K := K)
    (hassignPlain _ _ (fun _ _ h => by cases h)).1 (by simp [Unroll.dynamicCells?])
    (hassignPlain _ _ (fun _ _ h => by cases h)).2 (fun _ _ _ h => by cases h) hs5.1
  have hw6 {ss after K} := walkL_step_plain (chk := Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
    (s0 := .assign (.variable `exp_ed) (.binary .add (.ident `exp_st) (.binary .floorDiv (.integer 6) (.integer 2)))) (signals := [`signal]) (ss := ss) (after := after) (K := K)
    (hassignPlain _ _ (fun _ _ h => by cases h)).1 (by simp [Unroll.dynamicCells?])
    (hassignPlain _ _ (fun _ _ h => by cases h)).2 (fun _ _ _ h => by cases h) hs6.1
  have hw7 {ss after K} := walkL_step_plain (chk := Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
    (s0 := .assign (.variable `m_st) (.index `send_splits_cumsum [.atIndex (.ident `exp_st)])) (signals := [`signal]) (ss := ss) (after := after) (K := K)
    (hassignPlain _ _ (fun _ _ h => by cases h)).1 (by simp [Unroll.dynamicCells?])
    (hassignPlain _ _ (fun _ _ h => by cases h)).2 (fun _ _ _ h => by cases h) hs7.1
  have hw8 {ss after K} := walkL_step_plain (chk := Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
    (s0 := .assign (.variable `m_ed) (.index `send_splits_cumsum [.atIndex (.ident `exp_ed)])) (signals := [`signal]) (ss := ss) (after := after) (K := K)
    (hassignPlain _ _ (fun _ _ h => by cases h)).1 (by simp [Unroll.dynamicCells?])
    (hassignPlain _ _ (fun _ _ h => by cases h)).2 (fun _ _ _ h => by cases h) hs8.1
  have hw9 {ss after K} := walkL_step_plain (chk := Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
    (s0 := .assign (.variable `num_rows_cur_block) (.binary .sub (.ident `m_ed) (.ident `m_st))) (signals := [`signal]) (ss := ss) (after := after) (K := K)
    (hassignPlain _ _ (fun _ _ h => by cases h)).1 (by simp [Unroll.dynamicCells?])
    (hassignPlain _ _ (fun _ _ h => by cases h)).2 (fun _ _ _ h => by cases h) hs9.1
  have hw10 {ss after K} := walkL_step_plain (chk := Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
    (s0 := .assign (.variable `src_row_base)
      (.binary .add (.binary .mul (.integer 0) (.binary .mul (.integer 2) (.integer 2)))
        (.binary .mul (.ident `pid) (.integer 2)))) (signals := [`signal]) (ss := ss) (after := after) (K := K)
    (hassignPlain _ _ (fun _ _ h => by cases h)).1 (by simp [Unroll.dynamicCells?])
    (hassignPlain _ _ (fun _ _ h => by cases h)).2 (fun _ _ _ h => by cases h) hs10.1
  have hw11 {ss after K} := walkL_step_plain (chk := Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
    (s0 := .assign (.variable `dst_row_base) (.index `recv_offset [.atIndex (.ident `pid)])) (signals := [`signal]) (ss := ss) (after := after) (K := K)
    (hassignPlain _ _ (fun _ _ h => by cases h)).1 (by simp [Unroll.dynamicCells?])
    (hassignPlain _ _ (fun _ _ h => by cases h)).2 (fun _ _ _ h => by cases h) hs11.1
  have hbrStep : ∀ (after : List Statement) (K : Walk),
      (Unroll.walkL ctx [`signal] (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
        (.branch (.binary .eq (.integer 1) (.integer 0)) k6DispBranchBody k6CombBranchBody :: after) [] K).run f9 =
        (Unroll.walkL ctx [`signal] (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
          k6CombBranchBody after (Unroll.walkL ctx [`signal] (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1) after [] K)).run f9 ∧
      (Unroll.walkL ctx [`signal] (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
        (.branch (.binary .eq (.integer 1) (.integer 0)) k6DispBranchBody k6CombBranchBody :: after) [] K).reads f9 =
        (Unroll.walkL ctx [`signal] (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
          k6CombBranchBody after (Unroll.walkL ctx [`signal] (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1) after [] K)).reads f9 ∧
      (Unroll.walkL ctx [`signal] (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
        (.branch (.binary .eq (.integer 1) (.integer 0)) k6DispBranchBody k6CombBranchBody :: after) [] K).writes f9 =
        (Unroll.walkL ctx [`signal] (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
          k6CombBranchBody after (Unroll.walkL ctx [`signal] (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1) after [] K)).writes f9 := by
    intro after K
    rw [Unroll.walkL, Unroll.walkS.eq_def]
    have hns : Unroll.stop [`signal] (.branch (.binary .eq (.integer 1) (.integer 0)) k6DispBranchBody k6CombBranchBody) = Bool.false := by
      simp [Unroll.stop, Scale.Cursor.site, Params.valueRefs, Unroll.unitHead?]
    have hneBr : (Macro.anyNestedList (Unroll.stop [`signal]) k6DispBranchBody ||
        Macro.anyNestedList (Unroll.stop [`signal]) k6CombBranchBody) = Bool.true := by
      simp [k6DispBranchBody, k6DynLoop, k6DispPut1Stmt, k6DispSplitsLoop, k6DispSplitsLast,
        Macro.anyNestedList, Macro.anyNested, Unroll.stop, Scale.Cursor.site, Elab.isSyncCall,
        syncSignature?, Unroll.unitHead?]
    have hcond1 : Expr.eval f9 (.binary .eq (.integer 1) (.integer 0)) = .ok (.boolean Bool.false) :=
      eval_bin_eq_nat f9 (.integer 1) (.integer 0) 1 0 (by omega) (by omega)
        (by rw [Expr.eval]; rfl) (by rw [Expr.eval]; rfl)
    simp only [hns, Bool.false_eq_true, ↓reduceIte, hneBr, Walk.cond, Walk.fx, Fx.cond,
      hcond1, Expr.evalReads, Bind.bind, Except.bind, Set.empty_union, List.append_nil]
    exact ⟨trivial, trivial, trivial⟩
  have hwalkLAppend : ∀ (xs ys : List Statement) (K : Walk),
      Unroll.walkL ctx [`signal] (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
        (xs ++ ys) [] K =
      Unroll.walkL ctx [`signal] (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
        xs ys (Unroll.walkL ctx [`signal] (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1) ys [] K) := by
    intro xs ys K
    induction xs with
    | nil => rfl
    | cons x xs ih =>
      simp only [List.cons_append, Unroll.walkL]
      rw [ih]; simp [List.append_nil]
  have hf11 : ({ f10 with names := (`dst_row_base, .integer roffInt) :: f10.names } : Expr.Frame) =
      c1.frame σ := rfl
  refine ⟨?_, ?_, ?_⟩
  · change (Unroll.walkL ctx [`signal] (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
      (k6LoweredParamBody r.val 1 "sys" "sys" "acquire") [] _).run f0 = _
    unfold k6LoweredParamBody
    simp only [List.cons_append]
    rw [hw1.1, hw2.1, hw3.1, hw4.1, hw5.1, hw6.1, hw7.1, hw8.1, hw9.1, (hbrStep _ _).1]
    unfold k6CombBranchBody
    rw [hw10.1, hw11.1, hf11, ← hwalkLAppend]; rfl
  · change (Unroll.walkL ctx [`signal] (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
      (k6LoweredParamBody r.val 1 "sys" "sys" "acquire") [] _).reads f0 ⊆ _
    unfold k6LoweredParamBody
    simp only [List.cons_append]
    rw [hw1.2.1, hw2.2.1, hw3.2.1, hw4.2.1, hw5.2.1, hw6.2.1, hw7.2.1, hw8.2.1, hw9.2.1, (hbrStep _ _).2.1]
    unfold k6CombBranchBody
    rw [hw10.2.1, hw11.2.1, hf11, ← hwalkLAppend]
    dsimp only [MemCut.declareRanks, SyncCut.declareThreads]
    rw [hs1.2.1, hs2.2.1, hs3.2.1, hs4.2.1, hs5.2.1, hs6.2.1, hs7.2.1, hs8.2.1, hs9.2.1, hs10.2.1, hs11.2.1]
    simp only [Set.empty_union]
    intro p hp
    rcases hp with h7 | h8 | h11 | hrest
    · left; left; rw [Set.mem_singleton_iff] at h7; exact ⟨⟨pid.val * 3, by omega⟩, h7⟩
    · left; left; rw [Set.mem_singleton_iff] at h8; exact ⟨⟨pid.val * 3 + 3, by omega⟩, h8⟩
    · left; right; rw [Set.mem_singleton_iff] at h11; exact ⟨pid, h11⟩
    · right; exact hrest
  · intro p
    change p ∈ (Unroll.walkL ctx [`signal] (Unroll.checkWith Cursor.resolveCutWithPutBlock ctx k6SignalRegion c1)
      (k6LoweredParamBody r.val 1 "sys" "sys" "acquire") [] _).writes f0 ↔ _
    unfold k6LoweredParamBody
    simp only [List.cons_append]
    rw [hw1.2.2, hw2.2.2, hw3.2.2, hw4.2.2, hw5.2.2, hw6.2.2, hw7.2.2, hw8.2.2, hw9.2.2, (hbrStep _ _).2.2]
    unfold k6CombBranchBody
    rw [hw10.2.2, hw11.2.2, hf11, ← hwalkLAppend]
    dsimp only [MemCut.declareRanks, SyncCut.declareThreads]
    rw [hs1.2.2, hs2.2.2, hs3.2.2, hs4.2.2, hs5.2.2, hs6.2.2, hs7.2.2, hs8.2.2, hs9.2.2, hs10.2.2, hs11.2.2]
    simp only [Set.empty_union, List.map, List.not_mem_nil, false_or]
    rfl

/-! ## 4. End-to-End S4 Proofs (Raw + Wrapped): DRF, NoFault, Post, Completes, Round-Trip, Witness, Negative Controls -/

/-! ### 4A. Thread Identity, Pure Single-Thread Simulator, and Address Ownership -/

private theorem k6Thread_inj {r1 pid1 r2 pid2 : Nat}
    (h : k6Thread r1 pid1 = k6Thread r2 pid2) : r1 = r2 ∧ pid1 = pid2 := by
  simp only [k6Thread, k6Cta, Agent.thread.injEq, Cta.mk.injEq, List.cons.injEq, and_true] at h
  exact h

private theorem k6Raw_start_eq_none_of_not_thread {p : Program} {w : CellWrites} {a : Agent}
    (h : ∀ r pid : Fin 2, a ≠ k6Thread r.val pid.val) :
    (k6RawLaunchOf p w).start a = none := by
  have hth : k6ThreadsOf p a = none := by
    cases a with
    | thread c g t =>
      rcases c with ⟨r, ps⟩
      cases ps with
      | nil => rfl
      | cons pid rs =>
        cases rs with
        | nil =>
          cases g with
          | succ _ => rfl
          | zero =>
            cases t with
            | succ _ => rfl
            | zero =>
              by_cases hlt : r < 2 ∧ pid < 2
              · exact absurd rfl (h ⟨r, hlt.1⟩ ⟨pid, hlt.2⟩)
              · simp only [k6ThreadsOf, if_neg hlt]
        | cons _ _ => rfl
    | _ => rfl
  simp [k6RawLaunchOf, Unroll.threadLaunchWithPutBlock, Unroll.threadLaunchWith,
    Unroll.threadLaunch, Nested.threadLaunch, Scale.threadLaunch, hth]
  split <;> rfl

/-- Pure single-thread symbolic simulator for `K6Act` lists over `DistState`. -/
private def k6SimAct (st : DistState × Option MemCell) : K6Act → DistState × Option MemCell
  | .putLoad src => (st.1, some (st.1.cell src))
  | .putStore dst => (st.1.putCell dst (st.2.getD (.of .nat 0)), none)
  | .storeSig p val _ => (st.1.putCell p (.of .nat val), none)
  | .syncBump _ _ | .syncWait _ _ | .waitSig _ _ _ => (st.1, none)

private def k6SimList (st : DistState × Option MemCell) (xs : List K6Act) : DistState × Option MemCell :=
  xs.foldl k6SimAct st

private theorem k6SimList_nil (st : DistState × Option MemCell) : k6SimList st [] = st := rfl

private theorem k6SimList_cons (st : DistState × Option MemCell) (x : K6Act) (xs : List K6Act) :
    k6SimList st (x :: xs) = k6SimList (k6SimAct st x) xs := rfl

private theorem k6SimList_append (st : DistState × Option MemCell) (xs ys : List K6Act) :
    k6SimList st (xs ++ ys) = k6SimList (k6SimList st xs) ys := by
  simp [k6SimList, List.foldl_append]

private theorem k6SimList_snoc (st : DistState × Option MemCell) (xs : List K6Act) (x : K6Act) :
    k6SimList st (xs ++ [x]) = k6SimAct (k6SimList st xs) x := by
  simp [k6SimList, List.foldl_append]

private def k6SimThread (init : DistState) (wrs : List (Addr × MemCell))
    (progressed : Bool) (done : List K6Act) : DistState × Option MemCell :=
  if progressed then k6SimList (applyCells wrs init, none) done else (init, none)

private theorem applyCells_cell_of_not_mem (wrs : List (Addr × MemCell)) (σ : DistState) {p : Addr}
    (h : p ∉ wrs.map Prod.fst) : (applyCells wrs σ).cell p = σ.cell p := by
  induction wrs generalizing σ with
  | nil => rfl
  | cons kv rest ih =>
    rcases kv with ⟨k, v⟩
    simp only [List.map_cons, List.mem_cons, not_or] at h
    rw [applyCells, ih (σ.putCell k v) h.2, DistState.cell_putCell_ne _ h.1]

private theorem k6SimList_cell_of_not_written (st : DistState × Option MemCell) (xs : List K6Act) {p : Addr}
    (h : ∀ x ∈ xs, (∀ d, x = .putStore d → p ≠ d) ∧ (∀ d v m, x = .storeSig d v m → p ≠ d)) :
    (k6SimList st xs).1.cell p = st.1.cell p := by
  induction xs generalizing st with
  | nil => rfl
  | cons x xs ih =>
    have hx := h x (List.mem_cons_self ..)
    have hxs : ∀ y ∈ xs, (∀ d, y = .putStore d → p ≠ d) ∧ (∀ d v m, y = .storeSig d v m → p ≠ d) :=
      fun y hy => h y (List.mem_cons_of_mem _ hy)
    rw [k6SimList_cons, ih (k6SimAct st x) hxs]
    cases x with
    | putLoad _ => rfl
    | putStore d => exact DistState.cell_putCell_ne _ (hx.1 d rfl) _
    | storeSig d v m => exact DistState.cell_putCell_ne _ (hx.2 d v m rfl) _
    | syncBump _ _ => rfl
    | syncWait _ _ => rfl
    | waitSig _ _ _ => rfl

private theorem k6Sim_copyActs_cell (σ : DistState) (src dst : Addr) (n : Nat)
    (hdisj : ∀ i j, i < n → j < n → PutCut.shift dst i ≠ PutCut.shift src j) :
    (k6SimList (σ, none) (k6CopyActs src dst n)).2 = none ∧
    (∀ i, i < n → (k6SimList (σ, none) (k6CopyActs src dst n)).1.cell (PutCut.shift dst i) =
      σ.cell (PutCut.shift src i)) ∧
    (∀ p, (∀ i, i < n → p ≠ PutCut.shift dst i) →
      (k6SimList (σ, none) (k6CopyActs src dst n)).1.cell p = σ.cell p) := by
  induction n with
  | zero =>
    refine ⟨rfl, fun i hi => by omega, fun _ _ => rfl⟩
  | succ k ih =>
    have hdisj' : ∀ i j, i < k → j < k → PutCut.shift dst i ≠ PutCut.shift src j :=
      fun i j hi hj => hdisj i j (by omega) (by omega)
    obtain ⟨hpend, hcp, hoth⟩ := ih hdisj'
    have hrange : k6CopyActs src dst (k + 1) =
        k6CopyActs src dst k ++ [.putLoad (PutCut.shift src k), .putStore (PutCut.shift dst k)] := by
      simp [k6CopyActs, List.range_succ, List.flatMap_append]
    rw [hrange, k6SimList_append]
    set st1 := k6SimList (σ, none) (k6CopyActs src dst k)
    have hsrcUnch : st1.1.cell (PutCut.shift src k) = σ.cell (PutCut.shift src k) :=
      hoth _ (fun i hi => (hdisj i k (by omega) (by omega)).symm)
    have hstep : k6SimList st1 [.putLoad (PutCut.shift src k), .putStore (PutCut.shift dst k)] =
        (st1.1.putCell (PutCut.shift dst k) (σ.cell (PutCut.shift src k)), none) := by
      simp [k6SimList, k6SimAct, hsrcUnch]
    rw [hstep]
    refine ⟨rfl, fun i hi => ?_, fun p hp => ?_⟩
    · by_cases hik : i = k
      · subst hik; exact DistState.cell_putCell _ _ _
      · have hilt : i < k := by omega
        have hne : PutCut.shift dst i ≠ PutCut.shift dst k := by
          intro heq; simp only [PutCut.shift, Addr.mk.injEq] at heq; omega
        rw [DistState.cell_putCell_ne _ hne]
        exact hcp i hilt
    · rw [DistState.cell_putCell_ne _ (hp k (by omega))]
      exact hoth p (fun i hi => hp i (by omega))

/-- Unique writing-thread owner of every mutable K6 cell (`splits_src`, `data_src`, `data_dst`,
`splits_dst`, `signal`). Read-only regions (`send_tensor`, `send_splits_cumsum`, `recv_offset`)
map to `none`. -/
private def k6WriteOwner (isDisp : Bool) (p : Addr) : Option (Fin 2 × Fin 2) :=
  match p.space with
  | .global r =>
    if hr : r < 2 then
      if p.region == bufReg `splits_src then
        if ho : isDisp = Bool.true ∧ p.offset < 8 then some (⟨r, hr⟩, ⟨p.offset / 4, by omega⟩) else none
      else if p.region == bufReg `data_src then
        if isDisp then
          if ho : p.offset < 16 then
            if r = 0 then some (0, ⟨p.offset / 8, by omega⟩) else some (1, 0)
          else none
        else
          if ho : p.offset < 32 then some (⟨r, hr⟩, ⟨p.offset / 16, by omega⟩) else none
      else if p.region == bufReg `data_dst then
        if isDisp then
          if ho : p.offset < 32 then some (⟨p.offset / 16, by omega⟩, ⟨r, hr⟩) else none
        else
          if ho : r = 0 ∧ p.offset < 16 then some (⟨p.offset / 8, by omega⟩, 0)
          else if r = 1 ∧ p.offset < 16 then some (0, 1)
          else none
      else if p.region == bufReg `splits_dst then
        if ho : isDisp = Bool.true ∧ p.offset < 8 then some (⟨p.offset / 4, by omega⟩, ⟨r, hr⟩) else none
      else if p.region == bufReg `signal then
        if hsrc : p.offset < 2 then some (⟨p.offset, hsrc⟩, ⟨r, hr⟩) else none
      else none
    else none
  | _ => none

private theorem k6WriteOwner_send (isDisp : Bool) (r off : Nat) :
    k6WriteOwner isDisp (sendAddr r off) = none := by
  unfold k6WriteOwner sendAddr
  by_cases hr : r < 2
  · simp [hr, bufReg_ne (s₁ := "send_tensor") (s₂ := "splits_src"),
      bufReg_ne (s₁ := "send_tensor") (s₂ := "data_src"),
      bufReg_ne (s₁ := "send_tensor") (s₂ := "data_dst"),
      bufReg_ne (s₁ := "send_tensor") (s₂ := "splits_dst"),
      bufReg_ne (s₁ := "send_tensor") (s₂ := "signal")]
  · simp [hr]

private theorem k6WriteOwner_cumsum (isDisp : Bool) (r off : Nat) :
    k6WriteOwner isDisp (cumsumAddr r off) = none := by
  unfold k6WriteOwner cumsumAddr
  by_cases hr : r < 2
  · simp [hr, bufReg_ne (s₁ := "send_splits_cumsum") (s₂ := "splits_src"),
      bufReg_ne (s₁ := "send_splits_cumsum") (s₂ := "data_src"),
      bufReg_ne (s₁ := "send_splits_cumsum") (s₂ := "data_dst"),
      bufReg_ne (s₁ := "send_splits_cumsum") (s₂ := "splits_dst"),
      bufReg_ne (s₁ := "send_splits_cumsum") (s₂ := "signal")]
  · simp [hr]

private theorem k6WriteOwner_recvOff (isDisp : Bool) (r off : Nat) :
    k6WriteOwner isDisp (recvOffAddr r off) = none := by
  unfold k6WriteOwner recvOffAddr
  by_cases hr : r < 2
  · simp [hr, bufReg_ne (s₁ := "recv_offset") (s₂ := "splits_src"),
      bufReg_ne (s₁ := "recv_offset") (s₂ := "data_src"),
      bufReg_ne (s₁ := "recv_offset") (s₂ := "data_dst"),
      bufReg_ne (s₁ := "recv_offset") (s₂ := "splits_dst"),
      bufReg_ne (s₁ := "recv_offset") (s₂ := "signal")]
  · simp [hr]

private theorem k6WriteOwner_sig (isDisp : Bool) (dst src : Fin 2) :
    k6WriteOwner isDisp (sigAddr dst.val src.val) = some (src, dst) := by
  unfold k6WriteOwner sigAddr
  simp [dst.isLt, src.isLt, bufReg_ne (s₁ := "signal") (s₂ := "splits_src"),
    bufReg_ne (s₁ := "signal") (s₂ := "data_src"),
    bufReg_ne (s₁ := "signal") (s₂ := "data_dst"),
    bufReg_ne (s₁ := "signal") (s₂ := "splits_dst")]

private theorem k6WriteOwner_splitsSrc_disp (r pid : Fin 2) (j : Fin 4) :
    k6WriteOwner Bool.true (splitsSrcAddr r.val (pid.val * 4 + j.val)) = some (r, pid) := by
  unfold k6WriteOwner splitsSrcAddr
  have h1 : pid.val * 4 + j.val < 8 := by have := pid.isLt; have := j.isLt; omega
  have h2 : (pid.val * 4 + j.val) / 4 = pid.val := by have := j.isLt; omega
  simp [r.isLt, h1, h2]

private theorem k6WriteOwner_splitsDst_disp (r pid : Fin 2) (j : Fin 4) :
    k6WriteOwner Bool.true (splitsDstAddr pid.val (r.val * 4 + j.val)) = some (r, pid) := by
  unfold k6WriteOwner splitsDstAddr
  have h1 : r.val * 4 + j.val < 8 := by have := r.isLt; have := j.isLt; omega
  have h2 : (r.val * 4 + j.val) / 4 = r.val := by have := j.isLt; omega
  simp [pid.isLt, h1, h2, bufReg_ne (s₁ := "splits_dst") (s₂ := "splits_src"),
    bufReg_ne (s₁ := "splits_dst") (s₂ := "data_src"),
    bufReg_ne (s₁ := "splits_dst") (s₂ := "data_dst")]

/-- Every action in a thread's script has valid ownership, accessibility, and address properties. -/
private def K6ActGood (isDisp : Bool) (r pid : Fin 2) (act : K6Act) : Prop :=
  match act with
  | .putLoad src =>
      (k6WriteOwner isDisp src = none ∨ k6WriteOwner isDisp src = some (r, pid)) ∧
      src.region ≠ bufReg `signal ∧
      AccessibleAt k6Symm (k6Thread r.val pid.val) src
  | .putStore dst =>
      k6WriteOwner isDisp dst = some (r, pid) ∧
      dst.region ≠ bufReg `signal ∧
      AccessibleAt k6Symm (k6Thread r.val pid.val) dst
  | .syncBump c _ => c = k6Cta r.val pid.val
  | .syncWait c _ => c = k6Cta r.val pid.val
  | .storeSig p val _ =>
      p = sigAddr pid.val r.val ∧ val = 2 ∧
      k6WriteOwner isDisp p = some (r, pid) ∧
      AccessibleAt k6Symm (k6Thread r.val pid.val) p
  | .waitSig p val _ =>
      p = sigAddr r.val pid.val ∧ val = 2 ∧
      AccessibleAt k6Symm (k6Thread r.val pid.val) p

private theorem mem_k6CopyActs {src dst : Addr} {n : Nat} {x : K6Act} :
    x ∈ k6CopyActs src dst n ↔
      ∃ i, i < n ∧ (x = .putLoad (PutCut.shift src i) ∨ x = .putStore (PutCut.shift dst i)) := by
  simp [k6CopyActs]

private theorem mem_k6SyncActs {c : Cta} {ph : Nat} {x : K6Act} :
    x ∈ k6SyncActs c ph ↔ x = .syncBump c ph ∨ x = .syncWait c (ph + 1) := by
  simp [k6SyncActs]

private theorem mem_k6ExitActs {sm wm : Dist.Mode} {r pid ph : Nat} {x : K6Act} :
    x ∈ k6ExitActs sm wm r pid ph ↔
      x = .syncBump (k6Cta r pid) ph ∨ x = .syncWait (k6Cta r pid) (ph + 1) ∨
      x = .storeSig (sigAddr pid r) 2 sm ∨ x = .waitSig (sigAddr r pid) 2 wm ∨
      x = .syncBump (k6Cta r pid) (ph + 2) ∨ x = .syncWait (k6Cta r pid) (ph + 3) := by
  simp [k6ExitActs, k6SyncActs]

private theorem mem_putLoad_copyActs {srcBase dstBase : Addr} {n : Nat} {s : Addr}
    (h : K6Act.putLoad s ∈ k6CopyActs srcBase dstBase n) :
    ∃ i : Fin n, s = PutCut.shift srcBase i.val := by
  rw [mem_k6CopyActs] at h
  rcases h with ⟨i, hi, heq | hne⟩
  · cases heq; exact ⟨⟨i, hi⟩, rfl⟩
  · cases hne

private theorem k6PreCond_of_shape {cta : Cta} {pre1 pre2 suf : List K6Act} {sAct : K6Act}
    (h1 : ∀ x ∈ pre1, (∀ c ph, x ≠ .syncBump c ph) ∧ (∀ c ph, x ≠ .syncWait c ph) ∧ (∀ a v m, x ≠ .waitSig a v m))
    (h2 : ∀ x ∈ pre2, (∀ c ph, x ≠ .syncBump c ph) ∧ (∀ c ph, x ≠ .syncWait c ph) ∧ (∀ a v m, x ≠ .waitSig a v m))
    (hs : (∀ c ph, sAct ≠ .syncBump c ph) ∧ (∀ c ph, sAct ≠ .syncWait c ph) ∧ (∀ a v m, sAct ≠ .waitSig a v m)) :
    let xs := pre1 ++ [.syncBump cta 0, .syncWait cta 1] ++ pre2 ++ [.syncBump cta 2, .syncWait cta 3, sAct] ++ suf
    ∀ k, k < pre1.length + 2 + pre2.length + 3 →
      (∀ c ph, xs[k]? = some (.syncBump c ph) → ph % 2 = 0) ∧
      (∀ c ph, xs[k]? = some (.syncWait c ph) →
        ph % 2 = 1 ∧ (ph / 2 + 1) ≤
          (xs.take k).countP (fun x => match x with | .syncBump c' _ => c' == c | _ => Bool.false)) ∧
      (∀ sigP val wm, xs[k]? ≠ some (.waitSig sigP val wm)) := by
  intro xs k hk
  have hxs : xs = pre1 ++ ([.syncBump cta 0, .syncWait cta 1] ++ (pre2 ++ ([.syncBump cta 2, .syncWait cta 3, sAct] ++ suf))) := by
    simp only [xs, List.append_assoc]
  by_cases hlt1 : k < pre1.length
  · rw [hxs, List.getElem?_append_left hlt1]
    refine ⟨fun c ph h => absurd rfl ((h1 _ (List.mem_of_getElem? h)).1 c ph),
      fun c ph h => absurd rfl ((h1 _ (List.mem_of_getElem? h)).2.1 c ph),
      fun a v m h => (h1 _ (List.mem_of_getElem? h)).2.2 a v m rfl⟩
  · by_cases heq1 : k = pre1.length
    · subst heq1
      have hget : xs[pre1.length]? = some (.syncBump cta 0) := by
        rw [hxs, List.getElem?_append_right le_rfl]; simp
      rw [hget]
      exact ⟨fun _ _ h => (by cases h; rfl), fun _ _ h => (by cases h), fun _ _ _ h => (by cases h)⟩
    · by_cases heq2 : k = pre1.length + 1
      · subst heq2
        have hget : xs[pre1.length + 1]? = some (.syncWait cta 1) := by
          rw [hxs, List.getElem?_append_right (by omega), show pre1.length + 1 - pre1.length = 1 by omega]; rfl
        rw [hget]
        refine ⟨fun _ _ h => (by cases h), fun c ph h => ?_, fun _ _ _ h => (by cases h)⟩
        cases h; refine ⟨rfl, ?_⟩
        have htk : xs.take (pre1.length + 1) = pre1 ++ [.syncBump cta 0] := by
          rw [hxs, List.take_append]; simp
        rw [htk, List.countP_append, List.countP_cons, List.countP_nil]; simp
      · by_cases hlt2 : k < pre1.length + 2 + pre2.length
        · have hget : xs[k]? = pre2[k - (pre1.length + 2)]? := by
            rw [hxs, List.getElem?_append_right (by omega), List.getElem?_append_right (by simp; omega)]
            rw [List.getElem?_append_left (by simp; omega)]; congr 1
          rw [hget]
          refine ⟨fun c ph h => absurd rfl ((h2 _ (List.mem_of_getElem? h)).1 c ph),
            fun c ph h => absurd rfl ((h2 _ (List.mem_of_getElem? h)).2.1 c ph),
            fun a v m h => (h2 _ (List.mem_of_getElem? h)).2.2 a v m rfl⟩
        · by_cases heq3 : k = pre1.length + 2 + pre2.length
          · subst heq3
            have hget : xs[pre1.length + 2 + pre2.length]? = some (.syncBump cta 2) := by
              rw [hxs, List.getElem?_append_right (by omega), List.getElem?_append_right (by simp; omega),
                List.getElem?_append_right (by simp; omega)]
              have : pre1.length + 2 + pre2.length - pre1.length - 2 - pre2.length = 0 := by omega
              simp [this]
            rw [hget]
            exact ⟨fun _ _ h => (by cases h; rfl), fun _ _ h => (by cases h), fun _ _ _ h => (by cases h)⟩
          · by_cases heq4 : k = pre1.length + 2 + pre2.length + 1
            · subst heq4
              have hget : xs[pre1.length + 2 + pre2.length + 1]? = some (.syncWait cta 3) := by
                rw [hxs, List.getElem?_append_right (by omega), List.getElem?_append_right (by simp; omega),
                  List.getElem?_append_right (by simp; omega)]
                have : pre1.length + 2 + pre2.length + 1 - pre1.length - 2 - pre2.length = 1 := by omega
                simp [this]
              rw [hget]
              refine ⟨fun _ _ h => (by cases h), fun c ph h => ?_, fun _ _ _ h => (by cases h)⟩
              cases h; refine ⟨rfl, ?_⟩
              have htk : xs.take (pre1.length + 2 + pre2.length + 1) =
                  pre1 ++ [.syncBump cta 0, .syncWait cta 1] ++ pre2 ++ [.syncBump cta 2] := by
                have hlen : (pre1 ++ [K6Act.syncBump cta 0, K6Act.syncWait cta 1] ++ pre2).length = pre1.length + 2 + pre2.length := by simp; omega
                have hxs2 : xs = (pre1 ++ [.syncBump cta 0, .syncWait cta 1] ++ pre2) ++
                    ([.syncBump cta 2, .syncWait cta 3, sAct] ++ suf) := by simp only [xs, List.append_assoc]
                rw [hxs2, List.take_append, hlen, List.take_of_length_le (by rw [hlen]; omega)]; simp [List.append_assoc]
              rw [htk, List.countP_append, List.countP_append, List.countP_append]; simp; omega
            · have heq5 : k = pre1.length + 2 + pre2.length + 2 := by omega
              subst heq5
              have hget : xs[pre1.length + 2 + pre2.length + 2]? = some sAct := by
                rw [hxs, List.getElem?_append_right (by omega), List.getElem?_append_right (by simp; omega),
                  List.getElem?_append_right (by simp; omega)]
                have : pre1.length + 2 + pre2.length + 2 - pre1.length - 2 - pre2.length = 2 := by omega
                simp [this]
              rw [hget]
              exact ⟨fun c ph h => (by cases h; exact absurd rfl (hs.1 c ph)),
                fun c ph h => (by cases h; exact absurd rfl (hs.2.1 c ph)),
                fun a v m h => (by cases h; exact hs.2.2 a v m rfl)⟩

private theorem k6ActGood_disp (sm wm : Dist.Mode) (r pid : Fin 2) :
    ∀ act ∈ k6DispActs sm wm r.val pid.val, K6ActGood Bool.true r pid act := by
  intro act hact
  simp only [k6DispActs, List.mem_append, List.mem_flatMap, List.mem_range, mem_k6CopyActs,
    mem_k6SyncActs, mem_k6ExitActs] at hact
  have hBnd : (k6DispCumsum r.val (3 * pid.val)).toNat +
      (k6DispCumsum r.val (3 * pid.val + 3) - k6DispCumsum r.val (3 * pid.val)).toNat ≤ 2 ∧
      (r.val = 0 → (k6DispCumsum r.val (3 * pid.val)).toNat = pid.val ∧
        (k6DispCumsum r.val (3 * pid.val + 3) - k6DispCumsum r.val (3 * pid.val)).toNat = 1) ∧
      (r.val = 1 → pid.val = 1 →
        (k6DispCumsum r.val (3 * pid.val + 3) - k6DispCumsum r.val (3 * pid.val)).toNat = 0) := by
    fin_cases r <;> fin_cases pid <;> decide
  rcases hact with ((((⟨row, hrow, i, hi, rfl | rfl⟩ | (rfl | rfl)) |
      ⟨row, hrow, i, hi, rfl | rfl⟩) | ⟨i, hi, rfl | rfl⟩) |
      (rfl | rfl | rfl | rfl | rfl | rfl))
  · refine ⟨Or.inl (k6WriteOwner_send Bool.true _ _), bufReg_ne (s₁ := "send_tensor") (s₂ := "signal"),
      ⟨trivial, Or.inl rfl⟩⟩
  · refine ⟨?_, bufReg_ne (s₁ := "data_src") (s₂ := "signal"), ⟨trivial, Or.inl rfl⟩⟩
    unfold k6WriteOwner PutCut.shift dataSrcAddr
    have hoff : ((k6DispCumsum r.val (3 * pid.val)).toNat + row) * 8 + i < 16 := by omega
    simp only [r.isLt, ↓reduceDIte, bufReg_ne (s₁ := "data_src") (s₂ := "splits_src"),
      beq_iff_eq, ↓reduceIte, hoff]
    by_cases hr0 : r.val = 0
    · obtain ⟨hm, hn⟩ := hBnd.2.1 hr0
      have hdiv : (((k6DispCumsum r.val (3 * pid.val)).toNat + row) * 8 + i) / 8 = pid.val := by omega
      rw [if_pos hr0]; exact congrArg some (Prod.ext (Fin.ext hr0.symm) (Fin.ext hdiv))
    · have hr1 : r.val = 1 := by have := r.isLt; omega
      have hp0 : pid.val = 0 := by by_contra hne; have hp1 : pid.val = 1 := by have := pid.isLt; omega
                                   have := hBnd.2.2 hr1 hp1; omega
      rw [if_neg hr0]; congr 1; ext <;> simp [hr1, hp0]
  · rfl
  · rfl
  · refine ⟨Or.inr ?_, bufReg_ne (s₁ := "data_src") (s₂ := "signal"), ⟨trivial, Or.inl rfl⟩⟩
    unfold k6WriteOwner PutCut.shift dataSrcAddr
    have hoff : ((k6DispCumsum r.val (3 * pid.val)).toNat + row) * 8 + i < 16 := by omega
    simp only [r.isLt, ↓reduceDIte, bufReg_ne (s₁ := "data_src") (s₂ := "splits_src"),
      beq_iff_eq, ↓reduceIte, hoff]
    by_cases hr0 : r.val = 0
    · obtain ⟨hm, hn⟩ := hBnd.2.1 hr0
      have hdiv : (((k6DispCumsum r.val (3 * pid.val)).toNat + row) * 8 + i) / 8 = pid.val := by omega
      rw [if_pos hr0]; exact congrArg some (Prod.ext (Fin.ext hr0.symm) (Fin.ext hdiv))
    · have hr1 : r.val = 1 := by have := r.isLt; omega
      have hp0 : pid.val = 0 := by by_contra hne; have hp1 : pid.val = 1 := by have := pid.isLt; omega
                                   have := hBnd.2.2 hr1 hp1; omega
      rw [if_neg hr0]; congr 1; ext <;> simp [hr1, hp0]
  · refine ⟨?_, bufReg_ne (s₁ := "data_dst") (s₂ := "signal"), ⟨trivial, Or.inr (by simp [k6Symm, PutCut.shift, dataDstAddr])⟩⟩
    unfold k6WriteOwner PutCut.shift dataDstAddr
    have hoff : (r.val * 2 + row) * 8 + i < 32 := by have := r.isLt; omega
    have hdiv : ((r.val * 2 + row) * 8 + i) / 16 = r.val := by omega
    simp only [pid.isLt, ↓reduceDIte, bufReg_ne (s₁ := "data_dst") (s₂ := "splits_src"),
      bufReg_ne (s₁ := "data_dst") (s₂ := "data_src"), beq_iff_eq, ↓reduceIte, hoff, hdiv]
  · refine ⟨Or.inr (k6WriteOwner_splitsSrc_disp r pid ⟨i, hi⟩), bufReg_ne (s₁ := "splits_src") (s₂ := "signal"),
      ⟨trivial, Or.inl rfl⟩⟩
  · refine ⟨k6WriteOwner_splitsDst_disp r pid ⟨i, hi⟩, bufReg_ne (s₁ := "splits_dst") (s₂ := "signal"),
      ⟨trivial, Or.inr (by simp [k6Symm, PutCut.shift, splitsDstAddr])⟩⟩
  · rfl
  · rfl
  · exact ⟨rfl, rfl, k6WriteOwner_sig Bool.true pid r, ⟨trivial, Or.inr (by simp [k6Symm, sigAddr])⟩⟩
  · exact ⟨rfl, rfl, ⟨trivial, Or.inl rfl⟩⟩
  · rfl
  · rfl

private theorem k6ActGood_comb (sm wm : Dist.Mode) (r pid : Fin 2) :
    ∀ act ∈ k6CombActs sm wm r.val pid.val, K6ActGood Bool.false r pid act := by
  intro act hact
  simp only [k6CombActs, List.mem_append, List.mem_flatMap, List.mem_range, mem_k6CopyActs,
    mem_k6SyncActs, mem_k6ExitActs] at hact
  have hBnd : (k6CombCumsum r.val (3 * pid.val + 3) - k6CombCumsum r.val (3 * pid.val)).toNat ≤ 2 ∧
      (pid.val = 0 → (k6CombRecvOff r.val pid.val).toNat = r.val ∧
        (k6CombCumsum r.val (3 * pid.val + 3) - k6CombCumsum r.val (3 * pid.val)).toNat = 1) ∧
      (pid.val = 1 → r.val = 0 → (k6CombRecvOff r.val pid.val).toNat = 0) ∧
      (pid.val = 1 → r.val = 1 →
        (k6CombCumsum r.val (3 * pid.val + 3) - k6CombCumsum r.val (3 * pid.val)).toNat = 0) := by
    fin_cases r <;> fin_cases pid <;> decide
  rcases hact with (((⟨row, hrow, i, hi, rfl | rfl⟩ | (rfl | rfl)) |
      ⟨row, hrow, i, hi, rfl | rfl⟩) | (rfl | rfl | rfl | rfl | rfl | rfl))
  · refine ⟨Or.inl (k6WriteOwner_send Bool.false _ _), bufReg_ne (s₁ := "send_tensor") (s₂ := "signal"),
      ⟨trivial, Or.inl rfl⟩⟩
  · refine ⟨?_, bufReg_ne (s₁ := "data_src") (s₂ := "signal"), ⟨trivial, Or.inl rfl⟩⟩
    unfold k6WriteOwner PutCut.shift dataSrcAddr
    have hoff : (pid.val * 2 + row) * 8 + i < 32 := by have := pid.isLt; omega
    have hdiv : ((pid.val * 2 + row) * 8 + i) / 16 = pid.val := by omega
    simp only [r.isLt, ↓reduceDIte, bufReg_ne (s₁ := "data_src") (s₂ := "splits_src"),
      beq_iff_eq, ↓reduceIte, Bool.false_eq_true, hoff, hdiv]
  · rfl
  · rfl
  · refine ⟨Or.inr ?_, bufReg_ne (s₁ := "data_src") (s₂ := "signal"), ⟨trivial, Or.inl rfl⟩⟩
    unfold k6WriteOwner PutCut.shift dataSrcAddr
    have hoff : (pid.val * 2 + row) * 8 + i < 32 := by have := pid.isLt; omega
    have hdiv : ((pid.val * 2 + row) * 8 + i) / 16 = pid.val := by omega
    simp only [r.isLt, ↓reduceDIte, bufReg_ne (s₁ := "data_src") (s₂ := "splits_src"),
      beq_iff_eq, ↓reduceIte, Bool.false_eq_true, hoff, hdiv]
  · refine ⟨?_, bufReg_ne (s₁ := "data_dst") (s₂ := "signal"), ⟨trivial, Or.inr (by simp [k6Symm, PutCut.shift, dataDstAddr])⟩⟩
    unfold k6WriteOwner PutCut.shift dataDstAddr
    simp only [pid.isLt, ↓reduceDIte, bufReg_ne (s₁ := "data_dst") (s₂ := "splits_src"),
      bufReg_ne (s₁ := "data_dst") (s₂ := "data_src"), beq_iff_eq, ↓reduceIte, Bool.false_eq_true]
    by_cases hp0 : pid.val = 0
    · obtain ⟨hro, hn⟩ := hBnd.2.1 hp0
      have hoff : ((k6CombRecvOff r.val pid.val).toNat + row) * 8 + i < 16 := by have := r.isLt; omega
      have hdiv : (((k6CombRecvOff r.val pid.val).toNat + row) * 8 + i) / 8 = r.val := by omega
      rw [dif_pos ⟨hp0, hoff⟩]; exact congrArg some (Prod.ext (Fin.ext hdiv) (Fin.ext hp0.symm))
    · have hp1 : pid.val = 1 := by have := pid.isLt; omega
      have hr0 : r.val = 0 := by by_contra hne; have hr1 : r.val = 1 := by have := r.isLt; omega
                                 have := hBnd.2.2.2 hp1 hr1; omega
      have hro := hBnd.2.2.1 hp1 hr0
      have hoff : ((k6CombRecvOff r.val pid.val).toNat + row) * 8 + i < 16 := by omega
      rw [dif_neg (fun h => hp0 h.1), if_pos ⟨hp1, hoff⟩]; congr 1; ext <;> simp [hr0, hp1]
  · rfl
  · rfl
  · exact ⟨rfl, rfl, k6WriteOwner_sig Bool.false pid r, ⟨trivial, Or.inr (by simp [k6Symm, sigAddr])⟩⟩
  · exact ⟨rfl, rfl, ⟨trivial, Or.inl rfl⟩⟩
  · rfl
  · rfl

/-! ### 4B. Single-Thread Simulator Facts: Scalar Validity, Signal Values, and Final Postconditions -/

private theorem k6Sim_disp_props (init : DistState) (hIn : K6DispatchInputs init) (hFresh : K6FreshSignals init)
    (sm wm : Dist.Mode) (r pid : Fin 2) :
    (∀ k src, (k6DispActs sm wm r.val pid.val)[k]? = some (.putLoad src) →
      (PutCut.toScalar ((k6SimThread init (k6DispInitWrites r.val pid.val) Bool.true
        ((k6DispActs sm wm r.val pid.val).take k)).1.cell src)).isSome) ∧
    (∀ k, k ≤ (k6DispActs sm wm r.val pid.val).length →
      (k6SimThread init (k6DispInitWrites r.val pid.val) Bool.true
        ((k6DispActs sm wm r.val pid.val).take k)).1.cell (sigAddr pid.val r.val) = .of .nat 0 ∨
      (k6SimThread init (k6DispInitWrites r.val pid.val) Bool.true
        ((k6DispActs sm wm r.val pid.val).take k)).1.cell (sigAddr pid.val r.val) = .of .nat 2) ∧
    (k6SimThread init (k6DispInitWrites r.val pid.val) Bool.true
      (k6DispActs sm wm r.val pid.val)).1.cell (sigAddr pid.val r.val) = .of .nat 2 := by
  have hApplySig : (applyCells (k6DispInitWrites r.val pid.val) init).cell (sigAddr pid.val r.val) = .of .nat 0 := by
    rw [applyCells_cell_of_not_mem]
    · exact hFresh pid r
    · simp only [k6DispInitWrites, List.map, List.mem_cons, List.not_mem_nil, or_false, not_or]
      refine ⟨?_, ?_, ?_, ?_⟩ <;> (intro h; exact (bufReg_ne (s₁ := "signal") (s₂ := "splits_src")) (congrArg Addr.region h))
  have hApplySend : ∀ off : Fin 16,
      (applyCells (k6DispInitWrites r.val pid.val) init).cell (sendAddr r.val off.val) = init.cell (sendAddr r.val off.val) := by
    intro off
    rw [applyCells_cell_of_not_mem]
    simp only [k6DispInitWrites, List.map, List.mem_cons, List.not_mem_nil, or_false, not_or]
    refine ⟨?_, ?_, ?_, ?_⟩ <;> (intro h; exact (bufReg_ne (s₁ := "send_tensor") (s₂ := "splits_src")) (congrArg Addr.region h))
  have hApplySplit : ∀ j : Fin 4,
      (applyCells (k6DispInitWrites r.val pid.val) init).cell (splitsSrcAddr r.val (pid.val * 4 + j.val)) =
        .of .int (k6DispSplitVal r.val pid.val j.val) := by
    intro j
    fin_cases j <;>
      (simp only [k6DispInitWrites, applyCells, splitsSrcAddr]
       repeat rw [DistState.cell_putCell_ne _ (by intro h; simp only [Addr.mk.injEq] at h; omega)]
       exact DistState.cell_putCell _ _ _)
  have hstep : ∀ (xs : List K6Act) (σ : DistState) (p0 : Option MemCell)
      (hSig : σ.cell (sigAddr pid.val r.val) = .of .nat 0 ∨ σ.cell (sigAddr pid.val r.val) = .of .nat 2)
      (hOnlySig : ∀ x ∈ xs, ∀ d v m, x = .storeSig d v m → d = sigAddr pid.val r.val ∧ v = 2)
      (hNoPutSig : ∀ x ∈ xs, ∀ d, x = .putStore d → d ≠ sigAddr pid.val r.val),
      (k6SimList (σ, p0) xs).1.cell (sigAddr pid.val r.val) = .of .nat 0 ∨
      (k6SimList (σ, p0) xs).1.cell (sigAddr pid.val r.val) = .of .nat 2 := by
    intro xs
    induction xs with
    | nil => intro σ p0 hSig _ _; exact hSig
    | cons x xs ih =>
      intro σ p0 hSig hOnlySig hNoPutSig
      rw [k6SimList_cons]
      refine ih _ _ ?_ (fun y hy => hOnlySig y (List.mem_cons_of_mem _ hy))
        (fun y hy => hNoPutSig y (List.mem_cons_of_mem _ hy))
      cases x with
      | putLoad _ => exact hSig
      | putStore d =>
        have hne := hNoPutSig _ (List.mem_cons_self ..) d rfl
        dsimp only [k6SimAct]; rw [DistState.cell_putCell_ne _ hne.symm]; exact hSig
      | storeSig d v m =>
        obtain ⟨rfl, rfl⟩ := hOnlySig _ (List.mem_cons_self ..) d v m rfl
        right; exact DistState.cell_putCell _ _ _
      | syncBump _ _ => exact hSig
      | syncWait _ _ => exact hSig
      | waitSig _ _ _ => exact hSig
  refine ⟨?_, ?_, ?_⟩
  · intro k src hk
    have hlt : k < (k6DispActs sm wm r.val pid.val).length := by
      by_contra hge; rw [List.getElem?_eq_none (by omega)] at hk; cases hk
    have hNoSendWr : ∀ x ∈ (k6DispActs sm wm r.val pid.val).take k,
        (∀ d, x = .putStore d → d.region ≠ bufReg `send_tensor) ∧
        (∀ d v m, x = .storeSig d v m → d.region ≠ bufReg `send_tensor) := by
      intro x hx
      have hxm := List.mem_of_mem_take hx
      simp only [k6DispActs, List.mem_append, List.mem_flatMap, List.mem_range, mem_k6CopyActs,
        mem_k6SyncActs, mem_k6ExitActs] at hxm
      rcases hxm with ((((⟨_, _, _, _, rfl | rfl⟩ | (rfl | rfl)) | ⟨_, _, _, _, rfl | rfl⟩) | ⟨_, _, rfl | rfl⟩) |
          (rfl | rfl | rfl | rfl | rfl | rfl)) <;>
        exact ⟨fun _ h => by cases h <;> exact bufReg_ne, fun _ _ _ h => by cases h <;> exact bufReg_ne⟩
    have hNoSplitsWr : ∀ x ∈ (k6DispActs sm wm r.val pid.val).take k,
        (∀ d, x = .putStore d → d.region ≠ bufReg `splits_src) ∧
        (∀ d v m, x = .storeSig d v m → d.region ≠ bufReg `splits_src) := by
      intro x hx
      have hxm := List.mem_of_mem_take hx
      simp only [k6DispActs, List.mem_append, List.mem_flatMap, List.mem_range, mem_k6CopyActs,
        mem_k6SyncActs, mem_k6ExitActs] at hxm
      rcases hxm with ((((⟨_, _, _, _, rfl | rfl⟩ | (rfl | rfl)) | ⟨_, _, _, _, rfl | rfl⟩) | ⟨_, _, rfl | rfl⟩) |
          (rfl | rfl | rfl | rfl | rfl | rfl)) <;>
        exact ⟨fun _ h => by cases h <;> exact bufReg_ne, fun _ _ _ h => by cases h <;> exact bufReg_ne⟩
    have hSendPres : ∀ off : Fin 16,
        (k6SimThread init (k6DispInitWrites r.val pid.val) Bool.true ((k6DispActs sm wm r.val pid.val).take k)).1.cell
          (sendAddr r.val off.val) = init.cell (sendAddr r.val off.val) := by
      intro off
      rw [k6SimThread, if_pos rfl, k6SimList_cell_of_not_written]
      · exact hApplySend off
      · intro x hx
        exact ⟨fun d hd heq => (hNoSendWr x hx).1 d hd (congrArg Addr.region heq.symm),
               fun d v m hm heq => (hNoSendWr x hx).2 d v m hm (congrArg Addr.region heq.symm)⟩
    have hSplitsPres : ∀ j : Fin 4,
        (k6SimThread init (k6DispInitWrites r.val pid.val) Bool.true ((k6DispActs sm wm r.val pid.val).take k)).1.cell
          (splitsSrcAddr r.val (pid.val * 4 + j.val)) = .of .int (k6DispSplitVal r.val pid.val j.val) := by
      intro j
      rw [k6SimThread, if_pos rfl, k6SimList_cell_of_not_written]
      · exact hApplySplit j
      · intro x hx
        exact ⟨fun d hd heq => (hNoSplitsWr x hx).1 d hd (congrArg Addr.region heq.symm),
               fun d v m hm heq => (hNoSplitsWr x hx).2 d v m hm (congrArg Addr.region heq.symm)⟩
    have hCopy1 : ∀ (baseOff : Nat) (hrow : baseOff + 8 ≤ 16),
        let st := k6SimList (applyCells (k6DispInitWrites r.val pid.val) init, none)
          (k6CopyActs (sendAddr r.val baseOff) (dataSrcAddr r.val baseOff) 8)
        st.2 = none ∧
        (∀ c : Fin 8, st.1.cell (dataSrcAddr r.val (baseOff + c.val)) = init.cell (sendAddr r.val (baseOff + c.val))) ∧
        (∀ p, p.region ≠ bufReg `data_src → st.1.cell p = (applyCells (k6DispInitWrites r.val pid.val) init).cell p) := by
      intro baseOff hrow
      have hc := k6Sim_copyActs_cell (applyCells (k6DispInitWrites r.val pid.val) init)
        (sendAddr r.val baseOff) (dataSrcAddr r.val baseOff) 8
        (fun i j _ _ h => (bufReg_ne (s₁ := "data_src") (s₂ := "send_tensor")) (congrArg Addr.region h))
      refine ⟨hc.1, fun c => ?_, fun p hp => hc.2.2 p (fun i _ heq => hp (by rw [heq]; rfl))⟩
      have h1 := hc.2.1 c.val c.isLt
      have h2 := hApplySend ⟨baseOff + c.val, by omega⟩
      change _ = init.cell (sendAddr r.val (baseOff + c.val))
      rw [← h2]; exact h1
    -- Generic tail-no-dataSrc-write helper for stage2 + splits + exit
    have hTailNoDS : ∀ (rr pp : Nat) (nR mS dRB : Nat) (x : K6Act),
        x ∈ k6SyncActs (k6Cta rr pp) 0 ++
            ((List.range nR).flatMap fun row =>
              k6CopyActs (dataSrcAddr rr ((mS + row) * 8)) (dataDstAddr pp ((dRB + row) * 8)) 8) ++
            k6CopyActs (splitsSrcAddr rr (pp * 4)) (splitsDstAddr pp (rr * 4)) 4 ++
            k6ExitActs sm wm rr pp 2 →
        (∀ d, x = .putStore d → d.region ≠ bufReg `data_src) ∧
        (∀ d v m, x = .storeSig d v m → d.region ≠ bufReg `data_src) := by
      intro rr pp nR mS dRB x hx
      simp only [List.mem_append, List.mem_flatMap, List.mem_range, mem_k6CopyActs,
        mem_k6SyncActs, mem_k6ExitActs] at hx
      rcases hx with ((((rfl | rfl) | ⟨_, _, _, _, rfl | rfl⟩) | ⟨_, _, rfl | rfl⟩) |
          (rfl | rfl | rfl | rfl | rfl | rfl)) <;>
        exact ⟨fun _ h => by cases h <;> exact bufReg_ne, fun _ _ _ h => by cases h <;> exact bufReg_ne⟩
    fin_cases r <;> fin_cases pid
    · have hlen : (k6DispActs sm wm 0 0).length = 48 := rfl
      rw [hlen] at hlt
      by_cases h1 : k < 16
      · have hmem : K6Act.putLoad src ∈ k6CopyActs (sendAddr 0 0) (dataSrcAddr 0 0) 8 := by
          have h16 : (k6DispActs sm wm 0 0).take 16 = k6CopyActs (sendAddr 0 0) (dataSrcAddr 0 0) 8 := rfl
          rw [← h16]; exact List.mem_of_getElem? (by rw [List.getElem?_take_of_lt h1]; exact hk)
        obtain ⟨c, rfl⟩ := mem_putLoad_copyActs hmem
        simpa [PutCut.shift, sendAddr] using (hSendPres ⟨c.val, by omega⟩) ▸ hIn 0 ⟨c.val, by omega⟩
      · by_cases h2 : k < 34
        · have hmem : K6Act.putLoad src ∈ k6SyncActs (k6Cta 0 0) 0 ++ k6CopyActs (dataSrcAddr 0 0) (dataDstAddr 0 0) 8 := by
            have hmid : ((k6DispActs sm wm 0 0).drop 16).take 18 =
                k6SyncActs (k6Cta 0 0) 0 ++ k6CopyActs (dataSrcAddr 0 0) (dataDstAddr 0 0) 8 := rfl
            rw [← hmid]
            exact List.mem_of_getElem? (by rw [List.getElem?_take_of_lt (i := k - 16) (by omega), List.getElem?_drop, show 16 + (k - 16) = k by omega]; exact hk)
          rw [List.mem_append, mem_k6SyncActs] at hmem
          rcases hmem with (h | h) | hcp
          · cases h
          · cases h
          · obtain ⟨c, rfl⟩ := mem_putLoad_copyActs hcp
            have htk : (k6DispActs sm wm 0 0).take k =
                k6CopyActs (sendAddr 0 0) (dataSrcAddr 0 0) 8 ++
                ((k6DispActs sm wm 0 0).drop 16).take (k - 16) := by
              have h16 : (k6DispActs sm wm 0 0).take 16 = k6CopyActs (sendAddr 0 0) (dataSrcAddr 0 0) 8 := rfl
              rw [← h16, ← List.take_add, show 16 + (k - 16) = k by omega]
            have hdrop16 : (k6DispActs sm wm 0 0).drop 16 =
                k6SyncActs (k6Cta 0 0) 0 ++
                ((List.range 1).flatMap fun row => k6CopyActs (dataSrcAddr 0 ((0 + row) * 8)) (dataDstAddr 0 ((0 + row) * 8)) 8) ++
                k6CopyActs (splitsSrcAddr 0 0) (splitsDstAddr 0 0) 4 ++ k6ExitActs sm wm 0 0 2 := rfl
            rw [k6SimThread, if_pos rfl, htk, k6SimList_append, k6SimList_cell_of_not_written]
            · have hc := (hCopy1 0 (by omega)).2.1 c
              change (PutCut.toScalar ((k6SimList _ _).1.cell (dataSrcAddr 0 (0 + c.val)))).isSome
              rw [hc]; simpa [sendAddr] using hIn 0 ⟨c.val, by omega⟩
            · intro x hx
              have ht := hTailNoDS 0 0 1 0 0 x (hdrop16 ▸ List.mem_of_mem_take hx)
              exact ⟨fun d hd heq => ht.1 d hd (congrArg Addr.region heq.symm),
                     fun d v m hm heq => ht.2 d v m hm (congrArg Addr.region heq.symm)⟩
        · have hmem : K6Act.putLoad src ∈ k6CopyActs (splitsSrcAddr 0 0) (splitsDstAddr 0 0) 4 ++ k6ExitActs sm wm 0 0 2 := by
            have hd : (k6DispActs sm wm 0 0).drop 34 =
                k6CopyActs (splitsSrcAddr 0 0) (splitsDstAddr 0 0) 4 ++ k6ExitActs sm wm 0 0 2 := rfl
            rw [← hd]
            exact List.mem_of_getElem? (by rw [List.getElem?_drop, show 34 + (k - 34) = k by omega]; exact hk)
          rw [List.mem_append, mem_k6ExitActs] at hmem
          rcases hmem with hcp | (h | h | h | h | h | h)
          · obtain ⟨j, rfl⟩ := mem_putLoad_copyActs hcp
            have hj := hSplitsPres j
            simpa [PutCut.shift, splitsSrcAddr] using congrArg (fun c => (PutCut.toScalar c).isSome) hj
          · cases h
          · cases h
          · cases h
          · cases h
          · cases h
          · cases h
    · have hlen : (k6DispActs sm wm 0 1).length = 48 := rfl
      rw [hlen] at hlt
      by_cases h1 : k < 16
      · have hmem : K6Act.putLoad src ∈ k6CopyActs (sendAddr 0 8) (dataSrcAddr 0 8) 8 := by
          have h16 : (k6DispActs sm wm 0 1).take 16 = k6CopyActs (sendAddr 0 8) (dataSrcAddr 0 8) 8 := rfl
          rw [← h16]; exact List.mem_of_getElem? (by rw [List.getElem?_take_of_lt h1]; exact hk)
        obtain ⟨c, rfl⟩ := mem_putLoad_copyActs hmem
        simpa [PutCut.shift, sendAddr] using (hSendPres ⟨8 + c.val, by omega⟩) ▸ hIn 0 ⟨8 + c.val, by omega⟩
      · by_cases h2 : k < 34
        · have hmem : K6Act.putLoad src ∈ k6SyncActs (k6Cta 0 1) 0 ++ k6CopyActs (dataSrcAddr 0 8) (dataDstAddr 1 0) 8 := by
            have hmid : ((k6DispActs sm wm 0 1).drop 16).take 18 =
                k6SyncActs (k6Cta 0 1) 0 ++ k6CopyActs (dataSrcAddr 0 8) (dataDstAddr 1 0) 8 := rfl
            rw [← hmid]
            exact List.mem_of_getElem? (by rw [List.getElem?_take_of_lt (i := k - 16) (by omega), List.getElem?_drop, show 16 + (k - 16) = k by omega]; exact hk)
          rw [List.mem_append, mem_k6SyncActs] at hmem
          rcases hmem with (h | h) | hcp
          · cases h
          · cases h
          · obtain ⟨c, rfl⟩ := mem_putLoad_copyActs hcp
            have htk : (k6DispActs sm wm 0 1).take k =
                k6CopyActs (sendAddr 0 8) (dataSrcAddr 0 8) 8 ++
                ((k6DispActs sm wm 0 1).drop 16).take (k - 16) := by
              have h16 : (k6DispActs sm wm 0 1).take 16 = k6CopyActs (sendAddr 0 8) (dataSrcAddr 0 8) 8 := rfl
              rw [← h16, ← List.take_add, show 16 + (k - 16) = k by omega]
            have hdrop16 : (k6DispActs sm wm 0 1).drop 16 =
                k6SyncActs (k6Cta 0 1) 0 ++
                ((List.range 1).flatMap fun row => k6CopyActs (dataSrcAddr 0 ((1 + row) * 8)) (dataDstAddr 1 ((0 + row) * 8)) 8) ++
                k6CopyActs (splitsSrcAddr 0 4) (splitsDstAddr 1 0) 4 ++ k6ExitActs sm wm 0 1 2 := rfl
            rw [k6SimThread, if_pos rfl, htk, k6SimList_append, k6SimList_cell_of_not_written]
            · have hc := (hCopy1 8 (by omega)).2.1 c
              change (PutCut.toScalar ((k6SimList _ _).1.cell (dataSrcAddr 0 (8 + c.val)))).isSome
              rw [hc]; exact hIn 0 ⟨8 + c.val, by omega⟩
            · intro x hx
              have ht := hTailNoDS 0 1 1 1 0 x (hdrop16 ▸ List.mem_of_mem_take hx)
              exact ⟨fun d hd heq => ht.1 d hd (congrArg Addr.region heq.symm),
                     fun d v m hm heq => ht.2 d v m hm (congrArg Addr.region heq.symm)⟩
        · have hmem : K6Act.putLoad src ∈ k6CopyActs (splitsSrcAddr 0 4) (splitsDstAddr 1 0) 4 ++ k6ExitActs sm wm 0 1 2 := by
            have hd : (k6DispActs sm wm 0 1).drop 34 =
                k6CopyActs (splitsSrcAddr 0 4) (splitsDstAddr 1 0) 4 ++ k6ExitActs sm wm 0 1 2 := rfl
            rw [← hd]
            exact List.mem_of_getElem? (by rw [List.getElem?_drop, show 34 + (k - 34) = k by omega]; exact hk)
          rw [List.mem_append, mem_k6ExitActs] at hmem
          rcases hmem with hcp | (h | h | h | h | h | h)
          · obtain ⟨j, rfl⟩ := mem_putLoad_copyActs hcp
            have hj := hSplitsPres j
            simpa [PutCut.shift, splitsSrcAddr] using congrArg (fun c => (PutCut.toScalar c).isSome) hj
          · cases h
          · cases h
          · cases h
          · cases h
          · cases h
          · cases h
    · have hlen : (k6DispActs sm wm 1 0).length = 80 := rfl
      rw [hlen] at hlt
      by_cases h1 : k < 32
      · have hmem : K6Act.putLoad src ∈ k6CopyActs (sendAddr 1 0) (dataSrcAddr 1 0) 8 ++ k6CopyActs (sendAddr 1 8) (dataSrcAddr 1 8) 8 := by
          have h32 : (k6DispActs sm wm 1 0).take 32 =
              k6CopyActs (sendAddr 1 0) (dataSrcAddr 1 0) 8 ++ k6CopyActs (sendAddr 1 8) (dataSrcAddr 1 8) 8 := rfl
          rw [← h32]; exact List.mem_of_getElem? (by rw [List.getElem?_take_of_lt h1]; exact hk)
        rw [List.mem_append] at hmem
        rcases hmem with hc1 | hc2
        · obtain ⟨c, rfl⟩ := mem_putLoad_copyActs hc1
          simpa [PutCut.shift, sendAddr] using (hSendPres ⟨c.val, by omega⟩) ▸ hIn 1 ⟨c.val, by omega⟩
        · obtain ⟨c, rfl⟩ := mem_putLoad_copyActs hc2
          simpa [PutCut.shift, sendAddr] using (hSendPres ⟨8 + c.val, by omega⟩) ▸ hIn 1 ⟨8 + c.val, by omega⟩
      · by_cases h2 : k < 66
        · have hmem : K6Act.putLoad src ∈ k6SyncActs (k6Cta 1 0) 0 ++
              k6CopyActs (dataSrcAddr 1 0) (dataDstAddr 0 16) 8 ++ k6CopyActs (dataSrcAddr 1 8) (dataDstAddr 0 24) 8 := by
            have hmid : ((k6DispActs sm wm 1 0).drop 32).take 34 =
                k6SyncActs (k6Cta 1 0) 0 ++ k6CopyActs (dataSrcAddr 1 0) (dataDstAddr 0 16) 8 ++
                k6CopyActs (dataSrcAddr 1 8) (dataDstAddr 0 24) 8 := rfl
            rw [← hmid]
            exact List.mem_of_getElem? (by rw [List.getElem?_take_of_lt (i := k - 32) (by omega), List.getElem?_drop, show 32 + (k - 32) = k by omega]; exact hk)
          have hsrc : ∃ off : Fin 16, src = dataSrcAddr 1 off.val := by
            rw [List.mem_append, List.mem_append, mem_k6SyncActs] at hmem
            rcases hmem with ((h | h) | hc1) | hc2
            · cases h
            · cases h
            · obtain ⟨c, rfl⟩ := mem_putLoad_copyActs hc1; exact ⟨⟨c.val, by omega⟩, by simp [PutCut.shift, dataSrcAddr]⟩
            · obtain ⟨c, rfl⟩ := mem_putLoad_copyActs hc2; exact ⟨⟨8 + c.val, by omega⟩, by simp [PutCut.shift, dataSrcAddr]⟩
          rcases hsrc with ⟨off, rfl⟩
          have htk : (k6DispActs sm wm 1 0).take k =
              (k6CopyActs (sendAddr 1 0) (dataSrcAddr 1 0) 8 ++
               k6CopyActs (sendAddr 1 8) (dataSrcAddr 1 8) 8) ++
              ((k6DispActs sm wm 1 0).drop 32).take (k - 32) := by
            have h32 : (k6DispActs sm wm 1 0).take 32 =
                k6CopyActs (sendAddr 1 0) (dataSrcAddr 1 0) 8 ++
                k6CopyActs (sendAddr 1 8) (dataSrcAddr 1 8) 8 := rfl
            rw [← h32, ← List.take_add, show 32 + (k - 32) = k by omega]
          have hdrop32 : (k6DispActs sm wm 1 0).drop 32 =
              k6SyncActs (k6Cta 1 0) 0 ++
              ((List.range 2).flatMap fun row => k6CopyActs (dataSrcAddr 1 ((0 + row) * 8)) (dataDstAddr 0 ((2 + row) * 8)) 8) ++
              k6CopyActs (splitsSrcAddr 1 0) (splitsDstAddr 0 4) 4 ++ k6ExitActs sm wm 1 0 2 := rfl
          rw [k6SimThread, if_pos rfl, htk, k6SimList_append, k6SimList_cell_of_not_written]
          · rw [k6SimList_append]
            have hr0 := hCopy1 0 (by omega)
            set st0 := k6SimList (applyCells (k6DispInitWrites 1 0) init, none)
              (k6CopyActs (sendAddr 1 0) (dataSrcAddr 1 0) 8)
            have hr1 := k6Sim_copyActs_cell st0.1 (sendAddr 1 8) (dataSrcAddr 1 8) 8
              (fun i j _ _ h => (bufReg_ne (s₁ := "data_src") (s₂ := "send_tensor")) (congrArg Addr.region h))
            rw [show st0 = (st0.1, none) from Prod.ext rfl hr0.1]
            by_cases hoff : off.val < 8
            · rw [hr1.2.2 _ (fun i hi heq => by simp [PutCut.shift, dataSrcAddr] at heq; omega)]
              have hc := hr0.2.1 ⟨off.val, hoff⟩
              rw [show dataSrcAddr 1 off.val = dataSrcAddr 1 (0 + off.val) by simp, hc]
              simpa using hIn 1 off
            · have hc := hr1.2.1 (off.val - 8) (by omega)
              have heq1 : PutCut.shift (dataSrcAddr 1 8) (off.val - 8) = dataSrcAddr 1 off.val := by
                simp [PutCut.shift, dataSrcAddr]; omega
              have heq2 : PutCut.shift (sendAddr 1 8) (off.val - 8) = sendAddr 1 off.val := by
                simp [PutCut.shift, sendAddr]; omega
              rw [heq1, heq2] at hc
              rw [hc, hr0.2.2 _ (bufReg_ne (s₁ := "send_tensor") (s₂ := "data_src")), hApplySend off]
              exact hIn 1 off
          · intro x hx
            have ht := hTailNoDS 1 0 2 0 2 x (hdrop32 ▸ List.mem_of_mem_take hx)
            exact ⟨fun d hd heq => ht.1 d hd (congrArg Addr.region heq.symm),
                   fun d v m hm heq => ht.2 d v m hm (congrArg Addr.region heq.symm)⟩
        · have hmem : K6Act.putLoad src ∈ k6CopyActs (splitsSrcAddr 1 0) (splitsDstAddr 0 4) 4 ++ k6ExitActs sm wm 1 0 2 := by
            have hd : (k6DispActs sm wm 1 0).drop 66 =
                k6CopyActs (splitsSrcAddr 1 0) (splitsDstAddr 0 4) 4 ++ k6ExitActs sm wm 1 0 2 := rfl
            rw [← hd]
            exact List.mem_of_getElem? (by rw [List.getElem?_drop, show 66 + (k - 66) = k by omega]; exact hk)
          rw [List.mem_append, mem_k6ExitActs] at hmem
          rcases hmem with hcp | (h | h | h | h | h | h)
          · obtain ⟨j, rfl⟩ := mem_putLoad_copyActs hcp
            have hj := hSplitsPres j
            simpa [PutCut.shift, splitsSrcAddr] using congrArg (fun c => (PutCut.toScalar c).isSome) hj
          · cases h
          · cases h
          · cases h
          · cases h
          · cases h
          · cases h
    · have hmem : K6Act.putLoad src ∈ k6SyncActs (k6Cta 1 1) 0 ++
          k6CopyActs (splitsSrcAddr 1 4) (splitsDstAddr 1 4) 4 ++ k6ExitActs sm wm 1 1 2 := by
        have hdeq : k6DispActs sm wm 1 1 =
            k6SyncActs (k6Cta 1 1) 0 ++ k6CopyActs (splitsSrcAddr 1 4) (splitsDstAddr 1 4) 4 ++ k6ExitActs sm wm 1 1 2 := rfl
        rw [← hdeq]; exact List.mem_of_getElem? hk
      rw [List.mem_append, List.mem_append, mem_k6SyncActs, mem_k6ExitActs] at hmem
      rcases hmem with ((h | h) | hcp) | (h | h | h | h | h | h)
      · cases h
      · cases h
      · obtain ⟨j, rfl⟩ := mem_putLoad_copyActs hcp
        have hj := hSplitsPres j
        simpa [PutCut.shift, splitsSrcAddr] using congrArg (fun c => (PutCut.toScalar c).isSome) hj
      · cases h
      · cases h
      · cases h
      · cases h
      · cases h
      · cases h
  · intro k _
    rw [k6SimThread, if_pos rfl]
    refine hstep _ _ _ (Or.inl hApplySig) ?_ ?_
    · intro x hx d v m hm
      have hg := k6ActGood_disp sm wm r pid x (List.mem_of_mem_take hx)
      rw [hm] at hg; exact ⟨hg.1, hg.2.1⟩
    · intro x hx d hd heq
      have hg := k6ActGood_disp sm wm r pid x (List.mem_of_mem_take hx)
      rw [hd] at hg; exact hg.2.1 (by rw [heq]; rfl)
  · rw [k6SimThread, if_pos rfl]
    have hpre : k6DispActs sm wm r.val pid.val =
        (((List.range (k6DispCumsum r.val (3 * pid.val + 3) - k6DispCumsum r.val (3 * pid.val)).toNat).flatMap fun row =>
            k6CopyActs (sendAddr r.val (((k6DispCumsum r.val (3 * pid.val)).toNat + row) * 8))
              (dataSrcAddr r.val (((k6DispCumsum r.val (3 * pid.val)).toNat + row) * 8)) 8) ++
          k6SyncActs (k6Cta r.val pid.val) 0 ++
          ((List.range (k6DispCumsum r.val (3 * pid.val + 3) - k6DispCumsum r.val (3 * pid.val)).toNat).flatMap fun row =>
            k6CopyActs (dataSrcAddr r.val (((k6DispCumsum r.val (3 * pid.val)).toNat + row) * 8))
              (dataDstAddr pid.val ((r.val * 2 + row) * 8)) 8) ++
          k6CopyActs (splitsSrcAddr r.val (pid.val * 4)) (splitsDstAddr pid.val (r.val * 4)) 4 ++
          k6SyncActs (k6Cta r.val pid.val) 2) ++
        [.storeSig (sigAddr pid.val r.val) 2 sm, .waitSig (sigAddr r.val pid.val) 2 wm] ++
        k6SyncActs (k6Cta r.val pid.val) 4 := by
      simp [k6DispActs, k6ExitActs, List.append_assoc]
    rw [hpre, k6SimList_append, k6SimList_append]
    simp [k6SimList, k6SimAct, k6SyncActs, DistState.cell_putCell]

private theorem k6Sim_comb_props (init : DistState) (hIn : K6CombineInputs init) (hFresh : K6FreshSignals init)
    (sm wm : Dist.Mode) (r pid : Fin 2) :
    (∀ k src, (k6CombActs sm wm r.val pid.val)[k]? = some (.putLoad src) →
      (PutCut.toScalar ((k6SimThread init [] Bool.true
        ((k6CombActs sm wm r.val pid.val).take k)).1.cell src)).isSome) ∧
    (∀ k, k ≤ (k6CombActs sm wm r.val pid.val).length →
      (k6SimThread init [] Bool.true ((k6CombActs sm wm r.val pid.val).take k)).1.cell (sigAddr pid.val r.val) = .of .nat 0 ∨
      (k6SimThread init [] Bool.true ((k6CombActs sm wm r.val pid.val).take k)).1.cell (sigAddr pid.val r.val) = .of .nat 2) ∧
    (k6SimThread init [] Bool.true (k6CombActs sm wm r.val pid.val)).1.cell (sigAddr pid.val r.val) = .of .nat 2 := by
  have hstep : ∀ (xs : List K6Act) (σ : DistState) (p0 : Option MemCell)
      (hSig : σ.cell (sigAddr pid.val r.val) = .of .nat 0 ∨ σ.cell (sigAddr pid.val r.val) = .of .nat 2)
      (hOnlySig : ∀ x ∈ xs, ∀ d v m, x = .storeSig d v m → d = sigAddr pid.val r.val ∧ v = 2)
      (hNoPutSig : ∀ x ∈ xs, ∀ d, x = .putStore d → d ≠ sigAddr pid.val r.val),
      (k6SimList (σ, p0) xs).1.cell (sigAddr pid.val r.val) = .of .nat 0 ∨
      (k6SimList (σ, p0) xs).1.cell (sigAddr pid.val r.val) = .of .nat 2 := by
    intro xs
    induction xs with
    | nil => intro σ p0 hSig _ _; exact hSig
    | cons x xs ih =>
      intro σ p0 hSig hOnlySig hNoPutSig
      rw [k6SimList_cons]
      refine ih _ _ ?_ (fun y hy => hOnlySig y (List.mem_cons_of_mem _ hy))
        (fun y hy => hNoPutSig y (List.mem_cons_of_mem _ hy))
      cases x with
      | putLoad _ => exact hSig
      | putStore d =>
        have hne := hNoPutSig _ (List.mem_cons_self ..) d rfl
        dsimp only [k6SimAct]; rw [DistState.cell_putCell_ne _ hne.symm]; exact hSig
      | storeSig d v m =>
        obtain ⟨rfl, rfl⟩ := hOnlySig _ (List.mem_cons_self ..) d v m rfl
        right; exact DistState.cell_putCell _ _ _
      | syncBump _ _ => exact hSig
      | syncWait _ _ => exact hSig
      | waitSig _ _ _ => exact hSig
  refine ⟨?_, ?_, ?_⟩
  · intro k src hk
    have hlt : k < (k6CombActs sm wm r.val pid.val).length := by
      by_contra hge; rw [List.getElem?_eq_none (by omega)] at hk; cases hk
    have hNoSendWr : ∀ x ∈ (k6CombActs sm wm r.val pid.val).take k,
        (∀ d, x = .putStore d → d.region ≠ bufReg `send_tensor) ∧
        (∀ d v m, x = .storeSig d v m → d.region ≠ bufReg `send_tensor) := by
      intro x hx
      have hxm := List.mem_of_mem_take hx
      simp only [k6CombActs, List.mem_append, List.mem_flatMap, List.mem_range, mem_k6CopyActs,
        mem_k6SyncActs, mem_k6ExitActs] at hxm
      rcases hxm with (((⟨_, _, _, _, rfl | rfl⟩ | (rfl | rfl)) | ⟨_, _, _, _, rfl | rfl⟩) |
          (rfl | rfl | rfl | rfl | rfl | rfl)) <;>
        exact ⟨fun _ h => by cases h <;> exact bufReg_ne, fun _ _ _ h => by cases h <;> exact bufReg_ne⟩
    have hSendPres : ∀ off : Nat,
        (k6SimThread init [] Bool.true ((k6CombActs sm wm r.val pid.val).take k)).1.cell (sendAddr r.val off) =
          init.cell (sendAddr r.val off) := by
      intro off
      rw [k6SimThread, if_pos rfl, k6SimList_cell_of_not_written]
      · rfl
      · intro x hx
        exact ⟨fun d hd heq => (hNoSendWr x hx).1 d hd (congrArg Addr.region heq.symm),
               fun d v m hm heq => (hNoSendWr x hx).2 d v m hm (congrArg Addr.region heq.symm)⟩
    have hTailNoDS : ∀ (rr pp nR sRB dRB : Nat) (x : K6Act),
        x ∈ k6SyncActs (k6Cta rr pp) 0 ++
            ((List.range nR).flatMap fun row =>
              k6CopyActs (dataSrcAddr rr ((sRB + row) * 8)) (dataDstAddr pp ((dRB + row) * 8)) 8) ++
            k6ExitActs sm wm rr pp 2 →
        (∀ d, x = .putStore d → d.region ≠ bufReg `data_src) ∧
        (∀ d v m, x = .storeSig d v m → d.region ≠ bufReg `data_src) := by
      intro rr pp nR sRB dRB x hx
      simp only [List.mem_append, List.mem_flatMap, List.mem_range, mem_k6CopyActs,
        mem_k6SyncActs, mem_k6ExitActs] at hx
      rcases hx with (((rfl | rfl) | ⟨_, _, _, _, rfl | rfl⟩) | (rfl | rfl | rfl | rfl | rfl | rfl)) <;>
        exact ⟨fun _ h => by cases h <;> exact bufReg_ne, fun _ _ _ h => by cases h <;> exact bufReg_ne⟩
    fin_cases r <;> fin_cases pid
    · have hlen : (k6CombActs sm wm 0 0).length = 40 := rfl
      rw [hlen] at hlt
      by_cases h1 : k < 16
      · have hmem : K6Act.putLoad src ∈ k6CopyActs (sendAddr 0 0) (dataSrcAddr 0 0) 8 := by
          have h16 : (k6CombActs sm wm 0 0).take 16 = k6CopyActs (sendAddr 0 0) (dataSrcAddr 0 0) 8 := rfl
          rw [← h16]; exact List.mem_of_getElem? (by rw [List.getElem?_take_of_lt h1]; exact hk)
        obtain ⟨c, rfl⟩ := mem_putLoad_copyActs hmem
        simpa [PutCut.shift, sendAddr] using (hSendPres c.val) ▸ hIn.1 ⟨c.val, by omega⟩
      · have hmem : K6Act.putLoad src ∈ k6SyncActs (k6Cta 0 0) 0 ++
            k6CopyActs (dataSrcAddr 0 0) (dataDstAddr 0 0) 8 ++ k6ExitActs sm wm 0 0 2 := by
          have hd : (k6CombActs sm wm 0 0).drop 16 =
              k6SyncActs (k6Cta 0 0) 0 ++ k6CopyActs (dataSrcAddr 0 0) (dataDstAddr 0 0) 8 ++ k6ExitActs sm wm 0 0 2 := rfl
          rw [← hd]; exact List.mem_of_getElem? (by rw [List.getElem?_drop, show 16 + (k - 16) = k by omega]; exact hk)
        rw [List.mem_append, List.mem_append, mem_k6SyncActs, mem_k6ExitActs] at hmem
        rcases hmem with ((h | h) | hcp) | (h | h | h | h | h | h)
        · cases h
        · cases h
        · obtain ⟨c, rfl⟩ := mem_putLoad_copyActs hcp
          have htk : (k6CombActs sm wm 0 0).take k =
              k6CopyActs (sendAddr 0 0) (dataSrcAddr 0 0) 8 ++
              ((k6CombActs sm wm 0 0).drop 16).take (k - 16) := by
            have h16 : (k6CombActs sm wm 0 0).take 16 = k6CopyActs (sendAddr 0 0) (dataSrcAddr 0 0) 8 := rfl
            rw [← h16, ← List.take_add, show 16 + (k - 16) = k by omega]
          have hdrop16 : (k6CombActs sm wm 0 0).drop 16 =
              k6SyncActs (k6Cta 0 0) 0 ++
              ((List.range 1).flatMap fun row => k6CopyActs (dataSrcAddr 0 ((0 + row) * 8)) (dataDstAddr 0 ((0 + row) * 8)) 8) ++
              k6ExitActs sm wm 0 0 2 := rfl
          rw [k6SimThread, if_pos rfl, applyCells, htk, k6SimList_append, k6SimList_cell_of_not_written]
          · have hc := (k6Sim_copyActs_cell init (sendAddr 0 0) (dataSrcAddr 0 0) 8
              (fun i j _ _ h => (bufReg_ne (s₁ := "data_src") (s₂ := "send_tensor")) (congrArg Addr.region h))).2.1 c.val c.isLt
            rw [hc]; simpa [PutCut.shift, sendAddr] using hIn.1 ⟨c.val, by omega⟩
          · intro x hx
            have ht := hTailNoDS 0 0 1 0 0 x (hdrop16 ▸ List.mem_of_mem_take hx)
            exact ⟨fun d hd heq => ht.1 d hd (congrArg Addr.region heq.symm),
                   fun d v m hm heq => ht.2 d v m hm (congrArg Addr.region heq.symm)⟩
        · cases h
        · cases h
        · cases h
        · cases h
        · cases h
        · cases h
    · have hlen : (k6CombActs sm wm 0 1).length = 72 := rfl
      rw [hlen] at hlt
      by_cases h1 : k < 32
      · have hmem : K6Act.putLoad src ∈ k6CopyActs (sendAddr 0 8) (dataSrcAddr 0 16) 8 ++ k6CopyActs (sendAddr 0 16) (dataSrcAddr 0 24) 8 := by
          have h32 : (k6CombActs sm wm 0 1).take 32 =
              k6CopyActs (sendAddr 0 8) (dataSrcAddr 0 16) 8 ++ k6CopyActs (sendAddr 0 16) (dataSrcAddr 0 24) 8 := rfl
          rw [← h32]; exact List.mem_of_getElem? (by rw [List.getElem?_take_of_lt h1]; exact hk)
        rw [List.mem_append] at hmem
        rcases hmem with hc1 | hc2
        · obtain ⟨c, rfl⟩ := mem_putLoad_copyActs hc1
          simpa [PutCut.shift, sendAddr] using (hSendPres (8 + c.val)) ▸ hIn.1 ⟨8 + c.val, by omega⟩
        · obtain ⟨c, rfl⟩ := mem_putLoad_copyActs hc2
          simpa [PutCut.shift, sendAddr] using (hSendPres (16 + c.val)) ▸ hIn.1 ⟨16 + c.val, by omega⟩
      · have hmem : K6Act.putLoad src ∈ k6SyncActs (k6Cta 0 1) 0 ++
            k6CopyActs (dataSrcAddr 0 16) (dataDstAddr 1 0) 8 ++ k6CopyActs (dataSrcAddr 0 24) (dataDstAddr 1 8) 8 ++
            k6ExitActs sm wm 0 1 2 := by
          have hd : (k6CombActs sm wm 0 1).drop 32 =
              k6SyncActs (k6Cta 0 1) 0 ++ k6CopyActs (dataSrcAddr 0 16) (dataDstAddr 1 0) 8 ++
              k6CopyActs (dataSrcAddr 0 24) (dataDstAddr 1 8) 8 ++ k6ExitActs sm wm 0 1 2 := rfl
          rw [← hd]; exact List.mem_of_getElem? (by rw [List.getElem?_drop, show 32 + (k - 32) = k by omega]; exact hk)
        have hsrc : ∃ off : Fin 16, src = dataSrcAddr 0 (16 + off.val) := by
          rw [List.mem_append, List.mem_append, List.mem_append, mem_k6SyncActs, mem_k6ExitActs] at hmem
          rcases hmem with (((h | h) | hc1) | hc2) | (h | h | h | h | h | h)
          · cases h
          · cases h
          · obtain ⟨c, rfl⟩ := mem_putLoad_copyActs hc1; exact ⟨⟨c.val, by omega⟩, by simp [PutCut.shift, dataSrcAddr]⟩
          · obtain ⟨c, rfl⟩ := mem_putLoad_copyActs hc2; exact ⟨⟨8 + c.val, by omega⟩, by simp [PutCut.shift, dataSrcAddr]; omega⟩
          · cases h
          · cases h
          · cases h
          · cases h
          · cases h
          · cases h
        rcases hsrc with ⟨off, rfl⟩
        have htk : (k6CombActs sm wm 0 1).take k =
            (k6CopyActs (sendAddr 0 8) (dataSrcAddr 0 16) 8 ++
             k6CopyActs (sendAddr 0 16) (dataSrcAddr 0 24) 8) ++
            ((k6CombActs sm wm 0 1).drop 32).take (k - 32) := by
          have h32 : (k6CombActs sm wm 0 1).take 32 =
              k6CopyActs (sendAddr 0 8) (dataSrcAddr 0 16) 8 ++
              k6CopyActs (sendAddr 0 16) (dataSrcAddr 0 24) 8 := rfl
          rw [← h32, ← List.take_add, show 32 + (k - 32) = k by omega]
        have hdrop32 : (k6CombActs sm wm 0 1).drop 32 =
            k6SyncActs (k6Cta 0 1) 0 ++
            ((List.range 2).flatMap fun row => k6CopyActs (dataSrcAddr 0 ((2 + row) * 8)) (dataDstAddr 1 ((0 + row) * 8)) 8) ++
            k6ExitActs sm wm 0 1 2 := rfl
        rw [k6SimThread, if_pos rfl, applyCells, htk, k6SimList_append, k6SimList_cell_of_not_written]
        · rw [k6SimList_append]
          have hr0 := k6Sim_copyActs_cell init (sendAddr 0 8) (dataSrcAddr 0 16) 8
            (fun i j _ _ h => (bufReg_ne (s₁ := "data_src") (s₂ := "send_tensor")) (congrArg Addr.region h))
          set st0 := k6SimList (init, none) (k6CopyActs (sendAddr 0 8) (dataSrcAddr 0 16) 8)
          have hr1 := k6Sim_copyActs_cell st0.1 (sendAddr 0 16) (dataSrcAddr 0 24) 8
            (fun i j _ _ h => (bufReg_ne (s₁ := "data_src") (s₂ := "send_tensor")) (congrArg Addr.region h))
          rw [show st0 = (st0.1, none) from Prod.ext rfl hr0.1]
          by_cases hoff : off.val < 8
          · rw [hr1.2.2 _ (fun i hi heq => by simp [PutCut.shift, dataSrcAddr] at heq; omega)]
            have hc := hr0.2.1 off.val hoff
            rw [show dataSrcAddr 0 (16 + off.val) = PutCut.shift (dataSrcAddr 0 16) off.val by rfl, hc]
            simpa [PutCut.shift, sendAddr] using hIn.1 ⟨8 + off.val, by omega⟩
          · have hc := hr1.2.1 (off.val - 8) (by omega)
            have heq1 : PutCut.shift (dataSrcAddr 0 24) (off.val - 8) = dataSrcAddr 0 (16 + off.val) := by
              simp [PutCut.shift, dataSrcAddr]; omega
            have heq2 : PutCut.shift (sendAddr 0 16) (off.val - 8) = sendAddr 0 (8 + off.val) := by
              simp [PutCut.shift, sendAddr]; omega
            rw [heq1, heq2] at hc
            rw [hc, hr0.2.2 _ (fun i _ heq => (bufReg_ne (s₁ := "send_tensor") (s₂ := "data_src")) (congrArg Addr.region heq))]
            exact hIn.1 ⟨8 + off.val, by omega⟩
        · intro x hx
          have ht := hTailNoDS 0 1 2 2 0 x (hdrop32 ▸ List.mem_of_mem_take hx)
          exact ⟨fun d hd heq => ht.1 d hd (congrArg Addr.region heq.symm),
                 fun d v m hm heq => ht.2 d v m hm (congrArg Addr.region heq.symm)⟩
    · have hlen : (k6CombActs sm wm 1 0).length = 40 := rfl
      rw [hlen] at hlt
      by_cases h1 : k < 16
      · have hmem : K6Act.putLoad src ∈ k6CopyActs (sendAddr 1 0) (dataSrcAddr 1 0) 8 := by
          have h16 : (k6CombActs sm wm 1 0).take 16 = k6CopyActs (sendAddr 1 0) (dataSrcAddr 1 0) 8 := rfl
          rw [← h16]; exact List.mem_of_getElem? (by rw [List.getElem?_take_of_lt h1]; exact hk)
        obtain ⟨c, rfl⟩ := mem_putLoad_copyActs hmem
        simpa [PutCut.shift, sendAddr] using (hSendPres c.val) ▸ hIn.2 c
      · have hmem : K6Act.putLoad src ∈ k6SyncActs (k6Cta 1 0) 0 ++
            k6CopyActs (dataSrcAddr 1 0) (dataDstAddr 0 8) 8 ++ k6ExitActs sm wm 1 0 2 := by
          have hd : (k6CombActs sm wm 1 0).drop 16 =
              k6SyncActs (k6Cta 1 0) 0 ++ k6CopyActs (dataSrcAddr 1 0) (dataDstAddr 0 8) 8 ++ k6ExitActs sm wm 1 0 2 := rfl
          rw [← hd]; exact List.mem_of_getElem? (by rw [List.getElem?_drop, show 16 + (k - 16) = k by omega]; exact hk)
        rw [List.mem_append, List.mem_append, mem_k6SyncActs, mem_k6ExitActs] at hmem
        rcases hmem with ((h | h) | hcp) | (h | h | h | h | h | h)
        · cases h
        · cases h
        · obtain ⟨c, rfl⟩ := mem_putLoad_copyActs hcp
          have htk : (k6CombActs sm wm 1 0).take k =
              k6CopyActs (sendAddr 1 0) (dataSrcAddr 1 0) 8 ++
              ((k6CombActs sm wm 1 0).drop 16).take (k - 16) := by
            have h16 : (k6CombActs sm wm 1 0).take 16 = k6CopyActs (sendAddr 1 0) (dataSrcAddr 1 0) 8 := rfl
            rw [← h16, ← List.take_add, show 16 + (k - 16) = k by omega]
          have hdrop16 : (k6CombActs sm wm 1 0).drop 16 =
              k6SyncActs (k6Cta 1 0) 0 ++
              ((List.range 1).flatMap fun row => k6CopyActs (dataSrcAddr 1 ((0 + row) * 8)) (dataDstAddr 0 ((1 + row) * 8)) 8) ++
              k6ExitActs sm wm 1 0 2 := rfl
          rw [k6SimThread, if_pos rfl, applyCells, htk, k6SimList_append, k6SimList_cell_of_not_written]
          · have hc := (k6Sim_copyActs_cell init (sendAddr 1 0) (dataSrcAddr 1 0) 8
              (fun i j _ _ h => (bufReg_ne (s₁ := "data_src") (s₂ := "send_tensor")) (congrArg Addr.region h))).2.1 c.val c.isLt
            rw [hc]; simpa [PutCut.shift, sendAddr] using hIn.2 c
          · intro x hx
            have ht := hTailNoDS 1 0 1 0 1 x (hdrop16 ▸ List.mem_of_mem_take hx)
            exact ⟨fun d hd heq => ht.1 d hd (congrArg Addr.region heq.symm),
                   fun d v m hm heq => ht.2 d v m hm (congrArg Addr.region heq.symm)⟩
        · cases h
        · cases h
        · cases h
        · cases h
        · cases h
        · cases h
    · have hmem : K6Act.putLoad src ∈ k6SyncActs (k6Cta 1 1) 0 ++ k6ExitActs sm wm 1 1 2 := by
        have hdeq : k6CombActs sm wm 1 1 = k6SyncActs (k6Cta 1 1) 0 ++ k6ExitActs sm wm 1 1 2 := rfl
        rw [← hdeq]; exact List.mem_of_getElem? hk
      rw [List.mem_append, mem_k6SyncActs, mem_k6ExitActs] at hmem
      rcases hmem with (h | h) | (h | h | h | h | h | h) <;> cases h
  · intro k _
    rw [k6SimThread, if_pos rfl]
    refine hstep _ _ _ (Or.inl (hFresh pid r)) ?_ ?_
    · intro x hx d v m hm
      have hg := k6ActGood_comb sm wm r pid x (List.mem_of_mem_take hx)
      rw [hm] at hg; exact ⟨hg.1, hg.2.1⟩
    · intro x hx d hd heq
      have hg := k6ActGood_comb sm wm r pid x (List.mem_of_mem_take hx)
      rw [hd] at hg; exact hg.2.1 (by rw [heq]; rfl)
  · rw [k6SimThread, if_pos rfl]
    have hpre : k6CombActs sm wm r.val pid.val =
        (((List.range (k6CombCumsum r.val (3 * pid.val + 3) - k6CombCumsum r.val (3 * pid.val)).toNat).flatMap fun row =>
            k6CopyActs (sendAddr r.val (((k6CombCumsum r.val (3 * pid.val)).toNat + row) * 8))
              (dataSrcAddr r.val ((pid.val * 2 + row) * 8)) 8) ++
          k6SyncActs (k6Cta r.val pid.val) 0 ++
          ((List.range (k6CombCumsum r.val (3 * pid.val + 3) - k6CombCumsum r.val (3 * pid.val)).toNat).flatMap fun row =>
            k6CopyActs (dataSrcAddr r.val ((pid.val * 2 + row) * 8))
              (dataDstAddr pid.val (((k6CombRecvOff r.val pid.val).toNat + row) * 8)) 8) ++
          k6SyncActs (k6Cta r.val pid.val) 2) ++
        [.storeSig (sigAddr pid.val r.val) 2 sm, .waitSig (sigAddr r.val pid.val) 2 wm] ++
        k6SyncActs (k6Cta r.val pid.val) 4 := by
      simp [k6CombActs, k6ExitActs, List.append_assoc]
    rw [hpre, k6SimList_append, k6SimList_append]
    simp [k6SimList, k6SimAct, k6SyncActs, DistState.cell_putCell]

/-- Exact final cell values produced by `k6SimThread` for Dispatch (`MODE = 0`). -/
private theorem k6Sim_disp_final (init : DistState) (sm wm : Dist.Mode) :
    (∀ col : Fin 8, (k6SimThread init (k6DispInitWrites 0 0) Bool.true (k6DispActs sm wm 0 0)).1.cell
      (dataDstAddr 0 (0 * 8 + col.val)) = init.cell (sendAddr 0 (0 * 8 + col.val))) ∧
    (∀ col : Fin 8, (k6SimThread init (k6DispInitWrites 0 1) Bool.true (k6DispActs sm wm 0 1)).1.cell
      (dataDstAddr 1 (0 * 8 + col.val)) = init.cell (sendAddr 0 (1 * 8 + col.val))) ∧
    (∀ col : Fin 8, (k6SimThread init (k6DispInitWrites 1 0) Bool.true (k6DispActs sm wm 1 0)).1.cell
      (dataDstAddr 0 (2 * 8 + col.val)) = init.cell (sendAddr 1 (0 * 8 + col.val))) ∧
    (∀ col : Fin 8, (k6SimThread init (k6DispInitWrites 1 0) Bool.true (k6DispActs sm wm 1 0)).1.cell
      (dataDstAddr 0 (3 * 8 + col.val)) = init.cell (sendAddr 1 (1 * 8 + col.val))) ∧
    (∀ r pid : Fin 2, ∀ j : Fin 4,
      (k6SimThread init (k6DispInitWrites r.val pid.val) Bool.true (k6DispActs sm wm r.val pid.val)).1.cell
        (splitsDstAddr pid.val (r.val * 4 + j.val)) = .of .int (k6DispSplitVal r.val pid.val j.val)) := by
  have hSendApp : ∀ r pid off, (applyCells (k6DispInitWrites r pid) init).cell (sendAddr r off) = init.cell (sendAddr r off) := by
    intro r pid off; rw [applyCells_cell_of_not_mem]
    simp only [k6DispInitWrites, List.map, List.mem_cons, List.not_mem_nil, or_false, not_or]
    refine ⟨?_, ?_, ?_, ?_⟩ <;> (intro h; exact (bufReg_ne (s₁ := "send_tensor") (s₂ := "splits_src")) (congrArg Addr.region h))
  have hSync : ∀ st c ph, (k6SimList st (k6SyncActs c ph)).1 = st.1 ∧ (k6SimList st (k6SyncActs c ph)).2 = none :=
    fun _ _ _ => ⟨rfl, rfl⟩
  have hExitNonSig : ∀ st r pid ph (p : Addr), p.region ≠ bufReg `signal →
      (k6SimList st (k6ExitActs sm wm r pid ph)).1.cell p = st.1.cell p := by
    intro st r pid ph p hp
    simp only [k6ExitActs, k6SyncActs, k6SimList, List.foldl_append, List.foldl_cons, List.foldl_nil, k6SimAct]
    rw [DistState.cell_putCell_ne]; exact fun h => hp (congrArg Addr.region h)
  have hSplitsNonData : ∀ st sBase dRank dOff (p : Addr), p.region ≠ bufReg `splits_dst →
      (k6SimList st (k6CopyActs sBase (splitsDstAddr dRank dOff) 4)).1.cell p = st.1.cell p := by
    intro st sBase dRank dOff p hp
    refine k6SimList_cell_of_not_written _ _ (fun x hx => ?_)
    rw [mem_k6CopyActs] at hx
    rcases hx with ⟨_, _, rfl | rfl⟩ <;>
      exact ⟨fun d hd heq => (by cases hd <;> exact hp (congrArg Addr.region heq)), fun _ _ _ h => (nomatch h)⟩
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro col
    rw [k6SimThread, if_pos rfl]
    have hdeq : k6DispActs sm wm 0 0 =
        k6CopyActs (sendAddr 0 0) (dataSrcAddr 0 0) 8 ++ k6SyncActs (k6Cta 0 0) 0 ++
        k6CopyActs (dataSrcAddr 0 0) (dataDstAddr 0 0) 8 ++
        k6CopyActs (splitsSrcAddr 0 0) (splitsDstAddr 0 0) 4 ++ k6ExitActs sm wm 0 0 2 := by
      simp [k6DispActs, k6DispCumsum, List.range_succ, List.append_assoc]
    rw [hdeq, k6SimList_append,
      hExitNonSig _ _ _ _ (dataDstAddr 0 (0 * 8 + col.val)) (bufReg_ne (s₁ := "data_dst") (s₂ := "signal")),
      k6SimList_append,
      hSplitsNonData _ _ _ _ (dataDstAddr 0 (0 * 8 + col.val)) (bufReg_ne (s₁ := "data_dst") (s₂ := "splits_dst")),
      k6SimList_append]
    have h1 := k6Sim_copyActs_cell (applyCells (k6DispInitWrites 0 0) init) (sendAddr 0 0) (dataSrcAddr 0 0) 8
      (fun i j _ _ h => (bufReg_ne (s₁ := "data_src") (s₂ := "send_tensor")) (congrArg Addr.region h))
    set st1 := k6SimList (applyCells (k6DispInitWrites 0 0) init, none) (k6CopyActs (sendAddr 0 0) (dataSrcAddr 0 0) 8)
    rw [k6SimList_append, show k6SimList st1 (k6SyncActs (k6Cta 0 0) 0) = (st1.1, none) from Prod.ext rfl rfl]
    have h2 := k6Sim_copyActs_cell st1.1 (dataSrcAddr 0 0) (dataDstAddr 0 0) 8
      (fun i j _ _ h => (bufReg_ne (s₁ := "data_dst") (s₂ := "data_src")) (congrArg Addr.region h))
    have h2c := h2.2.1 col.val col.isLt
    have h1c := h1.2.1 col.val col.isLt
    have h3c := hSendApp 0 0 (0 + col.val)
    rw [show PutCut.shift (sendAddr 0 0) col.val = sendAddr 0 (0 + col.val) from rfl] at h1c
    simpa [PutCut.shift, dataDstAddr, dataSrcAddr, sendAddr] using (h2c.trans h1c).trans h3c
  · intro col
    rw [k6SimThread, if_pos rfl]
    have hdeq : k6DispActs sm wm 0 1 =
        k6CopyActs (sendAddr 0 8) (dataSrcAddr 0 8) 8 ++ k6SyncActs (k6Cta 0 1) 0 ++
        k6CopyActs (dataSrcAddr 0 8) (dataDstAddr 1 0) 8 ++
        k6CopyActs (splitsSrcAddr 0 4) (splitsDstAddr 1 0) 4 ++ k6ExitActs sm wm 0 1 2 := by
      simp [k6DispActs, k6DispCumsum, List.range_succ, List.append_assoc]
    rw [hdeq, k6SimList_append,
      hExitNonSig _ _ _ _ (dataDstAddr 1 (0 * 8 + col.val)) (bufReg_ne (s₁ := "data_dst") (s₂ := "signal")),
      k6SimList_append,
      hSplitsNonData _ _ _ _ (dataDstAddr 1 (0 * 8 + col.val)) (bufReg_ne (s₁ := "data_dst") (s₂ := "splits_dst")),
      k6SimList_append]
    have h1 := k6Sim_copyActs_cell (applyCells (k6DispInitWrites 0 1) init) (sendAddr 0 8) (dataSrcAddr 0 8) 8
      (fun i j _ _ h => (bufReg_ne (s₁ := "data_src") (s₂ := "send_tensor")) (congrArg Addr.region h))
    set st1 := k6SimList (applyCells (k6DispInitWrites 0 1) init, none) (k6CopyActs (sendAddr 0 8) (dataSrcAddr 0 8) 8)
    rw [k6SimList_append, show k6SimList st1 (k6SyncActs (k6Cta 0 1) 0) = (st1.1, none) from Prod.ext rfl rfl]
    have h2 := k6Sim_copyActs_cell st1.1 (dataSrcAddr 0 8) (dataDstAddr 1 0) 8
      (fun i j _ _ h => (bufReg_ne (s₁ := "data_dst") (s₂ := "data_src")) (congrArg Addr.region h))
    have h2c := h2.2.1 col.val col.isLt
    have h1c := h1.2.1 col.val col.isLt
    have h3c := hSendApp 0 1 (8 + col.val)
    rw [show PutCut.shift (sendAddr 0 8) col.val = sendAddr 0 (8 + col.val) from rfl] at h1c
    simpa [PutCut.shift, dataDstAddr, dataSrcAddr, sendAddr] using (h2c.trans h1c).trans h3c
  · intro col
    rw [k6SimThread, if_pos rfl]
    have hdeq : k6DispActs sm wm 1 0 =
        k6CopyActs (sendAddr 1 0) (dataSrcAddr 1 0) 8 ++ k6CopyActs (sendAddr 1 8) (dataSrcAddr 1 8) 8 ++
        k6SyncActs (k6Cta 1 0) 0 ++
        k6CopyActs (dataSrcAddr 1 0) (dataDstAddr 0 16) 8 ++ k6CopyActs (dataSrcAddr 1 8) (dataDstAddr 0 24) 8 ++
        k6CopyActs (splitsSrcAddr 1 0) (splitsDstAddr 0 4) 4 ++ k6ExitActs sm wm 1 0 2 := by
      simp [k6DispActs, k6DispCumsum, List.range_succ, List.append_assoc]
    rw [hdeq, k6SimList_append,
      hExitNonSig _ _ _ _ (dataDstAddr 0 (2 * 8 + col.val)) (bufReg_ne (s₁ := "data_dst") (s₂ := "signal")),
      k6SimList_append,
      hSplitsNonData _ _ _ _ (dataDstAddr 0 (2 * 8 + col.val)) (bufReg_ne (s₁ := "data_dst") (s₂ := "splits_dst")),
      k6SimList_append, k6SimList_append, k6SimList_append, k6SimList_append]
    have h1a := k6Sim_copyActs_cell (applyCells (k6DispInitWrites 1 0) init) (sendAddr 1 0) (dataSrcAddr 1 0) 8
      (fun i j _ _ h => (bufReg_ne (s₁ := "data_src") (s₂ := "send_tensor")) (congrArg Addr.region h))
    set st1a := k6SimList (applyCells (k6DispInitWrites 1 0) init, none) (k6CopyActs (sendAddr 1 0) (dataSrcAddr 1 0) 8)
    rw [show st1a = (st1a.1, none) from Prod.ext rfl h1a.1]
    have h1b := k6Sim_copyActs_cell st1a.1 (sendAddr 1 8) (dataSrcAddr 1 8) 8
      (fun i j _ _ h => (bufReg_ne (s₁ := "data_src") (s₂ := "send_tensor")) (congrArg Addr.region h))
    set st1b := k6SimList (st1a.1, none) (k6CopyActs (sendAddr 1 8) (dataSrcAddr 1 8) 8)
    rw [show k6SimList st1b (k6SyncActs (k6Cta 1 0) 0) = (st1b.1, none) from Prod.ext rfl rfl]
    have h2a := k6Sim_copyActs_cell st1b.1 (dataSrcAddr 1 0) (dataDstAddr 0 16) 8
      (fun i j _ _ h => (bufReg_ne (s₁ := "data_dst") (s₂ := "data_src")) (congrArg Addr.region h))
    set st2a := k6SimList (st1b.1, none) (k6CopyActs (dataSrcAddr 1 0) (dataDstAddr 0 16) 8)
    rw [show st2a = (st2a.1, none) from Prod.ext rfl h2a.1]
    have h2b := k6Sim_copyActs_cell st2a.1 (dataSrcAddr 1 8) (dataDstAddr 0 24) 8
      (fun i j _ _ h => (bufReg_ne (s₁ := "data_dst") (s₂ := "data_src")) (congrArg Addr.region h))
    rw [h2b.2.2 _ (fun i hi heq => by simp [PutCut.shift, dataDstAddr] at heq; omega)]
    have hc1 := h2a.2.1 col.val col.isLt
    have hc2 := h1b.2.2 (dataSrcAddr 1 col.val) (fun i hi heq => by simp [PutCut.shift, dataSrcAddr] at heq; omega)
    have hc3 := h1a.2.1 col.val col.isLt
    have hc4 := hSendApp 1 0 (0 + col.val)
    rw [show PutCut.shift (dataSrcAddr 1 0) col.val = dataSrcAddr 1 col.val by simp [PutCut.shift, dataSrcAddr]] at hc1 hc3
    rw [show PutCut.shift (sendAddr 1 0) col.val = sendAddr 1 (0 + col.val) from rfl] at hc3
    simpa [PutCut.shift, dataDstAddr, dataSrcAddr, sendAddr] using (hc1.trans (hc2.trans hc3)).trans hc4
  · intro col
    rw [k6SimThread, if_pos rfl]
    have hdeq : k6DispActs sm wm 1 0 =
        k6CopyActs (sendAddr 1 0) (dataSrcAddr 1 0) 8 ++ k6CopyActs (sendAddr 1 8) (dataSrcAddr 1 8) 8 ++
        k6SyncActs (k6Cta 1 0) 0 ++
        k6CopyActs (dataSrcAddr 1 0) (dataDstAddr 0 16) 8 ++ k6CopyActs (dataSrcAddr 1 8) (dataDstAddr 0 24) 8 ++
        k6CopyActs (splitsSrcAddr 1 0) (splitsDstAddr 0 4) 4 ++ k6ExitActs sm wm 1 0 2 := by
      simp [k6DispActs, k6DispCumsum, List.range_succ, List.append_assoc]
    rw [hdeq, k6SimList_append,
      hExitNonSig _ _ _ _ (dataDstAddr 0 (3 * 8 + col.val)) (bufReg_ne (s₁ := "data_dst") (s₂ := "signal")),
      k6SimList_append,
      hSplitsNonData _ _ _ _ (dataDstAddr 0 (3 * 8 + col.val)) (bufReg_ne (s₁ := "data_dst") (s₂ := "splits_dst")),
      k6SimList_append, k6SimList_append, k6SimList_append, k6SimList_append]
    have h1a := k6Sim_copyActs_cell (applyCells (k6DispInitWrites 1 0) init) (sendAddr 1 0) (dataSrcAddr 1 0) 8
      (fun i j _ _ h => (bufReg_ne (s₁ := "data_src") (s₂ := "send_tensor")) (congrArg Addr.region h))
    set st1a := k6SimList (applyCells (k6DispInitWrites 1 0) init, none) (k6CopyActs (sendAddr 1 0) (dataSrcAddr 1 0) 8)
    rw [show st1a = (st1a.1, none) from Prod.ext rfl h1a.1]
    have h1b := k6Sim_copyActs_cell st1a.1 (sendAddr 1 8) (dataSrcAddr 1 8) 8
      (fun i j _ _ h => (bufReg_ne (s₁ := "data_src") (s₂ := "send_tensor")) (congrArg Addr.region h))
    set st1b := k6SimList (st1a.1, none) (k6CopyActs (sendAddr 1 8) (dataSrcAddr 1 8) 8)
    rw [show k6SimList st1b (k6SyncActs (k6Cta 1 0) 0) = (st1b.1, none) from Prod.ext rfl rfl]
    have h2a := k6Sim_copyActs_cell st1b.1 (dataSrcAddr 1 0) (dataDstAddr 0 16) 8
      (fun i j _ _ h => (bufReg_ne (s₁ := "data_dst") (s₂ := "data_src")) (congrArg Addr.region h))
    set st2a := k6SimList (st1b.1, none) (k6CopyActs (dataSrcAddr 1 0) (dataDstAddr 0 16) 8)
    rw [show st2a = (st2a.1, none) from Prod.ext rfl h2a.1]
    have h2b := k6Sim_copyActs_cell st2a.1 (dataSrcAddr 1 8) (dataDstAddr 0 24) 8
      (fun i j _ _ h => (bufReg_ne (s₁ := "data_dst") (s₂ := "data_src")) (congrArg Addr.region h))
    have hc1 := h2b.2.1 col.val col.isLt
    have hc2 := h2a.2.2 (dataSrcAddr 1 (8 + col.val)) (fun i _ heq => (bufReg_ne (s₁ := "data_src") (s₂ := "data_dst")) (congrArg Addr.region heq))
    have hc3 := h1b.2.1 col.val col.isLt
    have hc4 := h1a.2.2 (sendAddr 1 (8 + col.val)) (fun i _ heq => (bufReg_ne (s₁ := "send_tensor") (s₂ := "data_src")) (congrArg Addr.region heq))
    have hc5 := hSendApp 1 0 (8 + col.val)
    simpa [PutCut.shift, dataDstAddr, dataSrcAddr, sendAddr] using (hc1.trans (hc2.trans (hc3.trans hc4))).trans hc5
  · intro r pid j
    rw [k6SimThread, if_pos rfl]
    have hdeq : k6DispActs sm wm r.val pid.val =
        ((List.range (k6DispCumsum r.val (3 * pid.val + 3) - k6DispCumsum r.val (3 * pid.val)).toNat).flatMap fun row =>
            k6CopyActs (sendAddr r.val (((k6DispCumsum r.val (3 * pid.val)).toNat + row) * 8))
              (dataSrcAddr r.val (((k6DispCumsum r.val (3 * pid.val)).toNat + row) * 8)) 8) ++
        k6SyncActs (k6Cta r.val pid.val) 0 ++
        ((List.range (k6DispCumsum r.val (3 * pid.val + 3) - k6DispCumsum r.val (3 * pid.val)).toNat).flatMap fun row =>
            k6CopyActs (dataSrcAddr r.val (((k6DispCumsum r.val (3 * pid.val)).toNat + row) * 8))
              (dataDstAddr pid.val ((r.val * 2 + row) * 8)) 8) ++
        k6CopyActs (splitsSrcAddr r.val (pid.val * 4)) (splitsDstAddr pid.val (r.val * 4)) 4 ++
        k6ExitActs sm wm r.val pid.val 2 := by
      simp [k6DispActs, List.append_assoc]
    rw [hdeq, k6SimList_append, hExitNonSig _ _ _ _ _ (bufReg_ne (s₁ := "splits_dst") (s₂ := "signal")),
      k6SimList_append]
    set pre :=
      ((List.range (k6DispCumsum r.val (3 * pid.val + 3) - k6DispCumsum r.val (3 * pid.val)).toNat).flatMap fun row =>
          k6CopyActs (sendAddr r.val (((k6DispCumsum r.val (3 * pid.val)).toNat + row) * 8))
            (dataSrcAddr r.val (((k6DispCumsum r.val (3 * pid.val)).toNat + row) * 8)) 8) ++
      k6SyncActs (k6Cta r.val pid.val) 0 ++
      ((List.range (k6DispCumsum r.val (3 * pid.val + 3) - k6DispCumsum r.val (3 * pid.val)).toNat).flatMap fun row =>
          k6CopyActs (dataSrcAddr r.val (((k6DispCumsum r.val (3 * pid.val)).toNat + row) * 8))
            (dataDstAddr pid.val ((r.val * 2 + row) * 8)) 8)
    have hprePend : (k6SimList (applyCells (k6DispInitWrites r.val pid.val) init, none) pre).2 = none := by
      fin_cases r <;> fin_cases pid <;>
        simp [pre, k6DispCumsum, k6CopyActs, k6SyncActs, k6SimList, k6SimAct, List.range_succ]
    have hcp := k6Sim_copyActs_cell (k6SimList (applyCells (k6DispInitWrites r.val pid.val) init, none) pre).1
      (splitsSrcAddr r.val (pid.val * 4)) (splitsDstAddr pid.val (r.val * 4)) 4
      (fun i k _ _ h => (bufReg_ne (s₁ := "splits_dst") (s₂ := "splits_src")) (congrArg Addr.region h))
    rw [show k6SimList (applyCells (k6DispInitWrites r.val pid.val) init, none) pre =
        ((k6SimList (applyCells (k6DispInitWrites r.val pid.val) init, none) pre).1, none) from Prod.ext rfl hprePend]
    have h1 := hcp.2.1 j.val j.isLt
    have h2 : (k6SimList (applyCells (k6DispInitWrites r.val pid.val) init, none) pre).1.cell
        (splitsSrcAddr r.val (pid.val * 4 + j.val)) =
        (applyCells (k6DispInitWrites r.val pid.val) init).cell (splitsSrcAddr r.val (pid.val * 4 + j.val)) := by
      refine k6SimList_cell_of_not_written _ _ (fun x hx => ?_)
      simp only [pre, List.mem_append, List.mem_flatMap, List.mem_range, mem_k6CopyActs, mem_k6SyncActs] at hx
      rcases hx with ((⟨_, _, _, _, rfl | rfl⟩ | (rfl | rfl)) | ⟨_, _, _, _, rfl | rfl⟩) <;>
        exact ⟨fun _ h heq => (by cases h <;> first
            | exact (bufReg_ne (s₁ := "splits_src") (s₂ := "data_src")) (congrArg Addr.region heq)
            | exact (bufReg_ne (s₁ := "splits_src") (s₂ := "data_dst")) (congrArg Addr.region heq)),
          fun _ _ _ h => (by cases h)⟩
    have h3 : (applyCells (k6DispInitWrites r.val pid.val) init).cell (splitsSrcAddr r.val (pid.val * 4 + j.val)) =
        .of .int (k6DispSplitVal r.val pid.val j.val) := by
      fin_cases j <;>
        (simp only [k6DispInitWrites, applyCells, splitsSrcAddr]
         repeat rw [DistState.cell_putCell_ne _ (by intro h; simp only [Addr.mk.injEq] at h; omega)]
         exact DistState.cell_putCell _ _ _)
    simpa [PutCut.shift, splitsDstAddr, splitsSrcAddr] using h1.trans (h2.trans h3)

/-- Exact final cell values produced by `k6SimThread` for Combine (`MODE = 1`). -/
private theorem k6Sim_comb_final (init : DistState) (sm wm : Dist.Mode) :
    (∀ col : Fin 8, (k6SimThread init [] Bool.true (k6CombActs sm wm 0 0)).1.cell
      (dataDstAddr 0 (0 * 8 + col.val)) = init.cell (sendAddr 0 (0 * 8 + col.val))) ∧
    (∀ col : Fin 8, (k6SimThread init [] Bool.true (k6CombActs sm wm 1 0)).1.cell
      (dataDstAddr 0 (1 * 8 + col.val)) = init.cell (sendAddr 1 (0 * 8 + col.val))) ∧
    (∀ col : Fin 8, (k6SimThread init [] Bool.true (k6CombActs sm wm 0 1)).1.cell
      (dataDstAddr 1 (0 * 8 + col.val)) = init.cell (sendAddr 0 (1 * 8 + col.val))) ∧
    (∀ col : Fin 8, (k6SimThread init [] Bool.true (k6CombActs sm wm 0 1)).1.cell
      (dataDstAddr 1 (1 * 8 + col.val)) = init.cell (sendAddr 0 (2 * 8 + col.val))) := by
  have hExitNonSig : ∀ st r pid ph (p : Addr), p.region ≠ bufReg `signal →
      (k6SimList st (k6ExitActs sm wm r pid ph)).1.cell p = st.1.cell p := by
    intro st r pid ph p hp
    simp only [k6ExitActs, k6SyncActs, k6SimList, List.foldl_append, List.foldl_cons, List.foldl_nil, k6SimAct]
    rw [DistState.cell_putCell_ne]; exact fun h => hp (congrArg Addr.region h)
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro col
    rw [k6SimThread, if_pos rfl, applyCells]
    have hdeq : k6CombActs sm wm 0 0 =
        k6CopyActs (sendAddr 0 0) (dataSrcAddr 0 0) 8 ++ k6SyncActs (k6Cta 0 0) 0 ++
        k6CopyActs (dataSrcAddr 0 0) (dataDstAddr 0 0) 8 ++ k6ExitActs sm wm 0 0 2 := by
      simp [k6CombActs, k6CombCumsum, k6CombRecvOff, List.range_succ, List.append_assoc]
    rw [hdeq, k6SimList_append, hExitNonSig _ _ _ _ (dataDstAddr 0 (0 * 8 + col.val)) (bufReg_ne (s₁ := "data_dst") (s₂ := "signal")),
      k6SimList_append]
    have h1 := k6Sim_copyActs_cell init (sendAddr 0 0) (dataSrcAddr 0 0) 8
      (fun i j _ _ h => (bufReg_ne (s₁ := "data_src") (s₂ := "send_tensor")) (congrArg Addr.region h))
    set st1 := k6SimList (init, none) (k6CopyActs (sendAddr 0 0) (dataSrcAddr 0 0) 8)
    rw [k6SimList_append, show k6SimList st1 (k6SyncActs (k6Cta 0 0) 0) = (st1.1, none) from Prod.ext rfl rfl]
    have h2 := k6Sim_copyActs_cell st1.1 (dataSrcAddr 0 0) (dataDstAddr 0 0) 8
      (fun i j _ _ h => (bufReg_ne (s₁ := "data_dst") (s₂ := "data_src")) (congrArg Addr.region h))
    simpa [PutCut.shift, dataDstAddr, dataSrcAddr, sendAddr] using (h2.2.1 col.val col.isLt).trans (h1.2.1 col.val col.isLt)
  · intro col
    rw [k6SimThread, if_pos rfl, applyCells]
    have hdeq : k6CombActs sm wm 1 0 =
        k6CopyActs (sendAddr 1 0) (dataSrcAddr 1 0) 8 ++ k6SyncActs (k6Cta 1 0) 0 ++
        k6CopyActs (dataSrcAddr 1 0) (dataDstAddr 0 8) 8 ++ k6ExitActs sm wm 1 0 2 := by
      simp [k6CombActs, k6CombCumsum, k6CombRecvOff, List.range_succ, List.append_assoc]
    rw [hdeq, k6SimList_append, hExitNonSig _ _ _ _ (dataDstAddr 0 (1 * 8 + col.val)) (bufReg_ne (s₁ := "data_dst") (s₂ := "signal")),
      k6SimList_append]
    have h1 := k6Sim_copyActs_cell init (sendAddr 1 0) (dataSrcAddr 1 0) 8
      (fun i j _ _ h => (bufReg_ne (s₁ := "data_src") (s₂ := "send_tensor")) (congrArg Addr.region h))
    set st1 := k6SimList (init, none) (k6CopyActs (sendAddr 1 0) (dataSrcAddr 1 0) 8)
    rw [k6SimList_append, show k6SimList st1 (k6SyncActs (k6Cta 1 0) 0) = (st1.1, none) from Prod.ext rfl rfl]
    have h2 := k6Sim_copyActs_cell st1.1 (dataSrcAddr 1 0) (dataDstAddr 0 8) 8
      (fun i j _ _ h => (bufReg_ne (s₁ := "data_dst") (s₂ := "data_src")) (congrArg Addr.region h))
    simpa [PutCut.shift, dataDstAddr, dataSrcAddr, sendAddr] using (h2.2.1 col.val col.isLt).trans (h1.2.1 col.val col.isLt)
  · intro col
    rw [k6SimThread, if_pos rfl, applyCells]
    have hdeq : k6CombActs sm wm 0 1 =
        k6CopyActs (sendAddr 0 8) (dataSrcAddr 0 16) 8 ++ k6CopyActs (sendAddr 0 16) (dataSrcAddr 0 24) 8 ++
        k6SyncActs (k6Cta 0 1) 0 ++
        k6CopyActs (dataSrcAddr 0 16) (dataDstAddr 1 0) 8 ++ k6CopyActs (dataSrcAddr 0 24) (dataDstAddr 1 8) 8 ++
        k6ExitActs sm wm 0 1 2 := by
      simp [k6CombActs, k6CombCumsum, k6CombRecvOff, List.range_succ, List.append_assoc]
    rw [hdeq, k6SimList_append, hExitNonSig _ _ _ _ (dataDstAddr 1 (0 * 8 + col.val)) (bufReg_ne (s₁ := "data_dst") (s₂ := "signal")),
      k6SimList_append, k6SimList_append, k6SimList_append, k6SimList_append]
    have h1a := k6Sim_copyActs_cell init (sendAddr 0 8) (dataSrcAddr 0 16) 8
      (fun i j _ _ h => (bufReg_ne (s₁ := "data_src") (s₂ := "send_tensor")) (congrArg Addr.region h))
    set st1a := k6SimList (init, none) (k6CopyActs (sendAddr 0 8) (dataSrcAddr 0 16) 8)
    rw [show st1a = (st1a.1, none) from Prod.ext rfl h1a.1]
    have h1b := k6Sim_copyActs_cell st1a.1 (sendAddr 0 16) (dataSrcAddr 0 24) 8
      (fun i j _ _ h => (bufReg_ne (s₁ := "data_src") (s₂ := "send_tensor")) (congrArg Addr.region h))
    set st1b := k6SimList (st1a.1, none) (k6CopyActs (sendAddr 0 16) (dataSrcAddr 0 24) 8)
    rw [show k6SimList st1b (k6SyncActs (k6Cta 0 1) 0) = (st1b.1, none) from Prod.ext rfl rfl]
    have h2a := k6Sim_copyActs_cell st1b.1 (dataSrcAddr 0 16) (dataDstAddr 1 0) 8
      (fun i j _ _ h => (bufReg_ne (s₁ := "data_dst") (s₂ := "data_src")) (congrArg Addr.region h))
    set st2a := k6SimList (st1b.1, none) (k6CopyActs (dataSrcAddr 0 16) (dataDstAddr 1 0) 8)
    rw [show st2a = (st2a.1, none) from Prod.ext rfl h2a.1]
    have h2b := k6Sim_copyActs_cell st2a.1 (dataSrcAddr 0 24) (dataDstAddr 1 8) 8
      (fun i j _ _ h => (bufReg_ne (s₁ := "data_dst") (s₂ := "data_src")) (congrArg Addr.region h))
    rw [h2b.2.2 _ (fun i hi heq => by simp [PutCut.shift, dataDstAddr] at heq; omega)]
    have hc1 := h2a.2.1 col.val col.isLt
    have hc2 := h1b.2.2 (dataSrcAddr 0 (16 + col.val)) (fun i hi heq => by simp [PutCut.shift, dataSrcAddr] at heq; omega)
    have hc3 := h1a.2.1 col.val col.isLt
    simpa [PutCut.shift, dataDstAddr, dataSrcAddr, sendAddr] using hc1.trans (hc2.trans hc3)
  · intro col
    rw [k6SimThread, if_pos rfl, applyCells]
    have hdeq : k6CombActs sm wm 0 1 =
        k6CopyActs (sendAddr 0 8) (dataSrcAddr 0 16) 8 ++ k6CopyActs (sendAddr 0 16) (dataSrcAddr 0 24) 8 ++
        k6SyncActs (k6Cta 0 1) 0 ++
        k6CopyActs (dataSrcAddr 0 16) (dataDstAddr 1 0) 8 ++ k6CopyActs (dataSrcAddr 0 24) (dataDstAddr 1 8) 8 ++
        k6ExitActs sm wm 0 1 2 := by
      simp [k6CombActs, k6CombCumsum, k6CombRecvOff, List.range_succ, List.append_assoc]
    rw [hdeq, k6SimList_append, hExitNonSig _ _ _ _ (dataDstAddr 1 (1 * 8 + col.val)) (bufReg_ne (s₁ := "data_dst") (s₂ := "signal")),
      k6SimList_append, k6SimList_append, k6SimList_append, k6SimList_append]
    have h1a := k6Sim_copyActs_cell init (sendAddr 0 8) (dataSrcAddr 0 16) 8
      (fun i j _ _ h => (bufReg_ne (s₁ := "data_src") (s₂ := "send_tensor")) (congrArg Addr.region h))
    set st1a := k6SimList (init, none) (k6CopyActs (sendAddr 0 8) (dataSrcAddr 0 16) 8)
    rw [show st1a = (st1a.1, none) from Prod.ext rfl h1a.1]
    have h1b := k6Sim_copyActs_cell st1a.1 (sendAddr 0 16) (dataSrcAddr 0 24) 8
      (fun i j _ _ h => (bufReg_ne (s₁ := "data_src") (s₂ := "send_tensor")) (congrArg Addr.region h))
    set st1b := k6SimList (st1a.1, none) (k6CopyActs (sendAddr 0 16) (dataSrcAddr 0 24) 8)
    rw [show k6SimList st1b (k6SyncActs (k6Cta 0 1) 0) = (st1b.1, none) from Prod.ext rfl rfl]
    have h2a := k6Sim_copyActs_cell st1b.1 (dataSrcAddr 0 16) (dataDstAddr 1 0) 8
      (fun i j _ _ h => (bufReg_ne (s₁ := "data_dst") (s₂ := "data_src")) (congrArg Addr.region h))
    set st2a := k6SimList (st1b.1, none) (k6CopyActs (dataSrcAddr 0 16) (dataDstAddr 1 0) 8)
    rw [show st2a = (st2a.1, none) from Prod.ext rfl h2a.1]
    have h2b := k6Sim_copyActs_cell st2a.1 (dataSrcAddr 0 24) (dataDstAddr 1 8) 8
      (fun i j _ _ h => (bufReg_ne (s₁ := "data_dst") (s₂ := "data_src")) (congrArg Addr.region h))
    have hc1 := h2b.2.1 col.val col.isLt
    have hc2 := h2a.2.2 (dataSrcAddr 0 (24 + col.val)) (fun i _ heq => (bufReg_ne (s₁ := "data_src") (s₂ := "data_dst")) (congrArg Addr.region heq))
    have hc3 := h1b.2.1 col.val col.isLt
    have hc4 := h1a.2.2 (sendAddr 0 (16 + col.val)) (fun i _ heq => (bufReg_ne (s₁ := "send_tensor") (s₂ := "data_src")) (congrArg Addr.region heq))
    simpa [PutCut.shift, dataDstAddr, dataSrcAddr, sendAddr] using hc1.trans (hc2.trans (hc3.trans hc4))

/-! ### 4C. Generic 4-Thread S4 Execution Invariant (`K6ExecInv`) -/

/-- Per-thread execution state along a `K6Act` script. -/
private inductive K6Slot (P : DistState → Prop) (rds : Set Addr) (wrs : List (Addr × MemCell))
    (prog : AgentProgram (Except String Scale.Cursor)) (a : Agent) (script : List K6Act) :
    Option (Dist.Cursor (Except String Scale.Cursor)) → Nat → Bool → Option MemCell → Prop where
  | initReady {c0 : Scale.Cursor} :
      InitFollows P rds wrs prog a (.ok c0) script →
      K6Slot P rds wrs prog a script (some (.ready (.ok c0))) 0 Bool.false none
  | waiting {idx : Nat} {act : K6Act} {rest : List K6Act} {e : Event} {d : AccessValue}
      {k : List (Option MemCell) → Except String Scale.Cursor} {pend : Option MemCell} :
      script.drop idx = act :: rest →
      act.matches pend e d →
      (∀ src, act = .putLoad src → ∀ cell, (PutCut.toScalar cell).isSome → Follows prog a (k [some cell]) rest (some cell)) →
      ((∀ src, act ≠ .putLoad src) → ∀ vs, Follows prog a (k vs) rest none) →
      K6Slot P rds wrs prog a script (some (.waiting ⟨a, e, d⟩ [] k)) idx Bool.true pend
  | ready {idx : Nat} {pc : Except String Scale.Cursor} {pend : Option MemCell} :
      0 < idx →
      idx ≤ script.length →
      Follows prog a pc (script.drop idx) pend →
      K6Slot P rds wrs prog a script (some (.ready pc)) idx Bool.false pend
  | done :
      K6Slot P rds wrs prog a script none script.length Bool.false none

/-- History invariant guaranteeing zero in-flight transfers and zero races under system-scope atomics. -/
private def K6HistInv' (isDisp : Bool) (h : History) : Prop :=
  ∀ o ∈ h,
    (∀ a t s, o ≠ .delivered a t s) ∧
    (∀ a t, o.event? ≠ some (a, .initiate t)) ∧
    (∃ r pid : Fin 2, o.program? = some (k6Thread r.val pid.val) ∧ o.owner = k6Thread r.val pid.val ∧
      ∀ p k m, o.access p k m →
        (k6WriteOwner isDisp p = none ∧ p.region ≠ bufReg `signal ∧ k.writes = Bool.false) ∨
        (k6WriteOwner isDisp p = some (r, pid) ∧ p.region ≠ bufReg `signal) ∨
        (p.region = bufReg `signal ∧ (m = .atomic .sys .release ∨ m = .atomic .sys .acquire)))

private theorem k6HistInv'_not_inFlight {isDisp : Bool} {s : Machine} (hh : K6HistInv' isDisp s.history)
    (p : Addr) : ¬ InFlight s.trace p := by
  rintro ⟨t, hpos, -⟩
  have hzero : s.trace.countP (fun x => x.2 = .initiate t) = 0 := by
    rw [List.countP_eq_zero]
    intro x hx
    simp only [Machine.trace, List.mem_filterMap] at hx
    rcases hx with ⟨o, ho, heo⟩
    simp only [decide_eq_true_eq]
    intro heq
    exact (hh o ho).2.1 x.1 t (by rw [heo, show x = (x.1, .initiate t) from Prod.ext rfl heq])
  simp [Transfer.pending, hzero] at hpos

private theorem k6HistInv'_not_dataRace {P : Type} {l : Launch P} {isDisp : Bool} {h : History}
    (hh : K6HistInv' isDisp h) : ¬ DataRace l h := by
  rintro ⟨i, j, x, y, p, k, k', m, m', hlt, hi, hj, hax, hay, hwr, hna, hnhb⟩
  have hx := hh x (List.mem_of_getElem? hi)
  have hy := hh y (List.mem_of_getElem? hj)
  rcases hx.2.2 with ⟨rx, px, hpx, _, haxInv⟩
  rcases hy.2.2 with ⟨ry, py, hpy, _, hayInv⟩
  rcases haxInv p k m hax with ⟨hwo, hns, hkx⟩ | ⟨hwo, hns⟩ | ⟨hsig, hmx⟩
  · rcases hayInv p k' m' hay with ⟨_, _, hky⟩ | ⟨hwo', _⟩ | ⟨hsig', _⟩
    · rcases hwr with h | h <;> simp_all
    · rw [hwo] at hwo'; cases hwo'
    · exact absurd hsig' hns
  · rcases hayInv p k' m' hay with ⟨hwo', _, _⟩ | ⟨hwo', _⟩ | ⟨hsig', _⟩
    · rw [hwo] at hwo'; cases hwo'
    · rw [hwo] at hwo'
      injection hwo' with heq
      injection heq with hr hp
      subst hr; subst hp
      exact hnhb (.single ⟨x, y, hi, hj, hlt, Or.inl ⟨k6Thread rx.val px.val, hpx, hpy⟩⟩)
    · exact absurd hsig' hns
  · rcases hayInv p k' m' hay with ⟨_, hns', _⟩ | ⟨_, hns'⟩ | ⟨_, hmy⟩
    · exact absurd hsig hns'
    · exact absurd hsig hns'
    · apply hna
      rcases hmx with rfl | rfl <;> rcases hmy with rfl | rfl <;>
        exact ⟨trivial, trivial⟩

/-- Whole-launch execution invariant for a 4-thread K6 raw launch (`k6RawLaunchOf p w`),
parameterized so Dispatch and Combine share one step-preservation proof. -/
private structure K6ExecInv (isDisp : Bool) (p : Program) (w : CellWrites)
    (P : DistState → Prop) (rds : Fin 2 → Set Addr) (wrs : Fin 2 → Fin 2 → List (Addr × MemCell))
    (acts : Fin 2 → Fin 2 → List K6Act) (init : DistState)
    (s : Config (Except String Scale.Cursor)) : Prop where
  pendingNil : s.pending = []
  histInv : K6HistInv' isDisp s.history
  nonK6 : ∀ a, (∀ r pid : Fin 2, a ≠ k6Thread r.val pid.val) → s.pc a = none
  stateEx : ∃ (idx : Fin 2 → Fin 2 → Nat) (wt : Fin 2 → Fin 2 → Bool) (pend : Fin 2 → Fin 2 → Option MemCell),
    (∀ r pid : Fin 2,
      K6Slot P (rds r) (wrs r pid) ((k6RawLaunchOf p w).program (k6Thread r.val pid.val))
        (k6Thread r.val pid.val) (acts r pid)
        (s.pc (k6Thread r.val pid.val)) (idx r pid) (wt r pid) (pend r pid)) ∧
    (∀ r pid : Fin 2,
      pend r pid = (k6SimThread init (wrs r pid) (0 < idx r pid || wt r pid) ((acts r pid).take (idx r pid))).2) ∧
    (∀ q : Addr,
      match k6WriteOwner isDisp q with
      | none => s.mem.cell q = init.cell q
      | some (r, pid) =>
        s.mem.cell q = (k6SimThread init (wrs r pid) (0 < idx r pid || wt r pid) ((acts r pid).take (idx r pid))).1.cell q)

/-- Packaging the static properties of Dispatch or Combine needed to maintain `K6ExecInv`. -/
private structure K6LaunchSpec (isDisp : Bool) (p : Program) (w : CellWrites)
    (P : DistState → Prop) (rds : Fin 2 → Set Addr) (wrs : Fin 2 → Fin 2 → List (Addr × MemCell))
    (acts : Fin 2 → Fin 2 → List K6Act) (init : DistState) : Prop where
  initMeta : P init
  metaFromReadOnly : ∀ σ : DistState, (∀ q, k6WriteOwner isDisp q = none → σ.cell q = init.cell q) → P σ
  initFollows : ∀ r pid : Fin 2, ∃ c0,
    (k6RawLaunchOf p w).start (k6Thread r.val pid.val) = some (.ok c0) ∧
    InitFollows P (rds r) (wrs r pid) ((k6RawLaunchOf p w).program (k6Thread r.val pid.val))
      (k6Thread r.val pid.val) (.ok c0) (acts r pid)
  rdsGood : ∀ r pid : Fin 2, ∀ q ∈ rds r,
    k6WriteOwner isDisp q = none ∧ q.region ≠ bufReg `signal ∧ AccessibleAt k6Symm (k6Thread r.val pid.val) q
  wrsGood : ∀ r pid : Fin 2, ∀ kv ∈ wrs r pid,
    k6WriteOwner isDisp kv.1 = some (r, pid) ∧ kv.1.region ≠ bufReg `signal ∧
    AccessibleAt k6Symm (k6Thread r.val pid.val) kv.1
  actsGood : ∀ r pid : Fin 2, ∀ act ∈ acts r pid, K6ActGood isDisp r pid act
  actsSysModes : ∀ r pid : Fin 2, ∀ act ∈ acts r pid,
    (∀ q v m, act = .storeSig q v m → m = .atomic .sys .release) ∧
    (∀ q v m, act = .waitSig q v m → m = .atomic .sys .acquire)
  loadScalarOk : ∀ r pid : Fin 2, ∀ k src, (acts r pid)[k]? = some (K6Act.putLoad src) →
    (PutCut.toScalar ((k6SimThread init (wrs r pid) Bool.true ((acts r pid).take k)).1.cell src)).isSome
  sigNatOk : ∀ r pid : Fin 2, ∀ k, k ≤ (acts r pid).length →
    (k6SimThread init (wrs r pid) Bool.true ((acts r pid).take k)).1.cell (sigAddr pid.val r.val) = .of .nat 0 ∨
    (k6SimThread init (wrs r pid) Bool.true ((acts r pid).take k)).1.cell (sigAddr pid.val r.val) = .of .nat 2
  freshSig : K6FreshSignals init
  segAgent : ∀ r pid : Fin 2, ∀ pc,
    (((k6RawLaunchOf p w).program (k6Thread r.val pid.val)).segment pc).agent = k6Thread r.val pid.val

private theorem k6ExecInv_initial {isDisp p w P rds wrs acts init}
    (spec : K6LaunchSpec isDisp p w P rds wrs acts init) :
    K6ExecInv isDisp p w P rds wrs acts init ((k6RawLaunchOf p w).initial init) := by
  refine ⟨rfl, fun o ho => by simp [Launch.initial] at ho, fun a ha => ?_, ?_⟩
  · simp [Launch.initial, k6Raw_start_eq_none_of_not_thread ha]
  · refine ⟨fun _ _ => 0, fun _ _ => Bool.false, fun _ _ => none, fun r pid => ?_, fun _ _ => rfl, fun q => ?_⟩
    · obtain ⟨c0, hst, hif⟩ := spec.initFollows r pid
      simp only [Launch.initial, hst, Option.map_some]
      exact .initReady hif
    · cases k6WriteOwner isDisp q <;> rfl

private theorem k6SimThread_cell_readOnly {isDisp} {wrs : List (Addr × MemCell)} {acts : List K6Act}
    {r pid : Fin 2} {init : DistState} {progressed : Bool} {k : Nat} {q : Addr}
    (hwr : ∀ kv ∈ wrs, k6WriteOwner isDisp kv.1 = some (r, pid))
    (hact : ∀ a ∈ acts, K6ActGood isDisp r pid a)
    (hq : k6WriteOwner isDisp q = none) :
    (k6SimThread init wrs progressed (acts.take k)).1.cell q = init.cell q := by
  cases progressed
  · rfl
  · rw [k6SimThread, if_pos rfl, k6SimList_cell_of_not_written, applyCells_cell_of_not_mem]
    · intro hm
      rw [List.mem_map] at hm
      rcases hm with ⟨kv, hkv, rfl⟩
      have := hwr kv hkv; rw [hq] at this; cases this
    · intro x hx
      have hg := hact x (List.mem_of_mem_take hx)
      cases x with
      | putStore d =>
        exact ⟨fun _ h heq => (by cases h; rw [heq, hg.1] at hq; cases hq), fun _ _ _ h => (nomatch h)⟩
      | storeSig d v m =>
        exact ⟨fun _ h => (nomatch h), fun _ _ _ h heq => (by cases h; rw [heq, hg.2.2.1] at hq; cases hq)⟩
      | _ => exact ⟨fun _ h => (nomatch h), fun _ _ _ h => (nomatch h)⟩

private theorem k6ExecInv_step {isDisp p w P rds wrs acts init s t ch}
    (spec : K6LaunchSpec isDisp p w P rds wrs acts init)
    (hinv : K6ExecInv isDisp p w P rds wrs acts init s)
    (hst : step (k6RawLaunchOf p w) s ch t) :
    K6ExecInv isDisp p w P rds wrs acts init t := by
  obtain ⟨hpendNil, hhist, hnonK6, idx, wt, pend, hslot, hpendEq, hmemEq⟩ := hinv
  have hP : P s.mem := spec.metaFromReadOnly s.mem (fun q hq => by simpa [hq] using hmemEq q)
  cases hst with
  | deliver outstanding =>
    generalize hpd : s.pending = pd at outstanding
    cases outstanding
    rw [hpendNil] at hpd; simp at hpd
  | segment atPC code owner access success =>
    rename_i a pc seg mem
    subst code
    have hexRP : ∃ r pid : Fin 2, a = k6Thread r.val pid.val := by
      by_contra h
      push Not at h
      rw [hnonK6 a h] at atPC; cases atPC
    rcases hexRP with ⟨r0, pid0, rfl⟩
    have hsl0 := hslot r0 pid0
    rw [atPC] at hsl0
    generalize hi0 : idx r0 pid0 = i0 at hsl0
    generalize hw0 : wt r0 pid0 = w0 at hsl0
    generalize hp0 : pend r0 pid0 = p0 at hsl0
    cases hsl0 with
    | initReady hif =>
      rename_i c0
      -- Segment 1 of `(r0, pid0)` runs under `P s.mem`
      have hsegRun : (((k6RawLaunchOf p w).program (k6Thread r0.val pid0.val)).segment (.ok c0)).run s.mem =
            some (applyCells (wrs r0 pid0) s.mem) ∧
          (((k6RawLaunchOf p w).program (k6Thread r0.val pid0.val)).segment (.ok c0)).reads s.mem ⊆ rds r0 ∧
          (∀ q, q ∈ (((k6RawLaunchOf p w).program (k6Thread r0.val pid0.val)).segment (.ok c0)).writes s.mem ↔
            q ∈ (wrs r0 pid0).map Prod.fst) ∧
          ∃ act rest e d k,
            acts r0 pid0 = act :: rest ∧ act.matches none e d ∧
            ((k6RawLaunchOf p w).program (k6Thread r0.val pid0.val)).next (.ok c0) s.mem =
              .emitGroup ⟨k6Thread r0.val pid0.val, e, d⟩ [] k ∧
            (∀ src, act = .putLoad src → ∀ cell, (PutCut.toScalar cell).isSome →
              Follows ((k6RawLaunchOf p w).program (k6Thread r0.val pid0.val)) (k6Thread r0.val pid0.val) (k [some cell]) rest (some cell)) ∧
            ((∀ src, act ≠ .putLoad src) → ∀ vs,
              Follows ((k6RawLaunchOf p w).program (k6Thread r0.val pid0.val)) (k6Thread r0.val pid0.val) (k vs) rest none) := by
        have hif' : ∃ sc0, acts r0 pid0 = sc0 ∧
            InitFollows P (rds r0) (wrs r0 pid0) ((k6RawLaunchOf p w).program (k6Thread r0.val pid0.val))
              (k6Thread r0.val pid0.val) (.ok c0) sc0 := ⟨_, rfl, hif⟩
        rcases hif' with ⟨sc0, hsc, hif⟩
        cases hif with
        | stepNonLoad hm hnl hseg hcont =>
          obtain ⟨h1, h2, h3, h4⟩ := hseg s.mem hP
          exact ⟨h1, h2, h3, _, _, _, _, _, hsc, hm, h4, fun src hs => absurd hs (hnl src), fun _ => hcont⟩
        | stepLoad hseg hcont =>
          obtain ⟨h1, h2, h3, h4⟩ := hseg s.mem hP
          exact ⟨h1, h2, h3, _, _, _, _, _, hsc, ⟨rfl, rfl⟩, h4, fun src hs => (by cases hs; exact hcont),
            fun hnl => absurd rfl (hnl _)⟩
      obtain ⟨hrun, hrds, hwrs, act, rest, e, d, k, hactsEq, hmat, hnxt, hldC, hnlC⟩ := hsegRun
      rw [hrun] at success; injection success with hmem'; subst hmem'
      refine ⟨hpendNil, ?_, ?_, ?_⟩
      · intro o ho
        simp only [List.mem_append, List.mem_singleton] at ho
        rcases ho with ho | rfl
        · exact hhist o ho
        · refine ⟨fun _ _ _ h => (nomatch h), fun _ _ h => (nomatch h), r0, pid0, rfl, rfl, fun q kk m hacc => ?_⟩
          cases kk <;> cases m <;> simp only [Occurrence.access] at hacc
          · left
            have hg := spec.rdsGood r0 pid0 q (hrds hacc)
            exact ⟨hg.1, hg.2.1, rfl⟩
          · right; left
            rw [hwrs q, List.mem_map] at hacc
            rcases hacc with ⟨kv, hkv, rfl⟩
            have hg := spec.wrsGood r0 pid0 kv hkv
            exact ⟨hg.1, hg.2.1⟩
      · intro b hb
        dsimp only
        rw [Function.update_of_ne (by intro heq; subst heq; exact hb r0 pid0 rfl)]
        exact hnonK6 b hb
      · let wt' : Fin 2 → Fin 2 → Bool := fun r pid => if r = r0 ∧ pid = pid0 then Bool.true else wt r pid
        refine ⟨idx, wt', pend, fun r pid => ?_, fun r pid => ?_, fun q => ?_⟩
        · by_cases heq : r = r0 ∧ pid = pid0
          · rcases heq with ⟨rfl, rfl⟩
            simp only [Function.update_self, hnxt, Next.cursor, wt', and_self, ↓reduceIte, hi0, hp0]
            exact .waiting (by simpa using hactsEq) hmat hldC hnlC
          · have hne : k6Thread r.val pid.val ≠ k6Thread r0.val pid0.val := by
              intro h; obtain ⟨h1, h2⟩ := k6Thread_inj h
              exact heq ⟨Fin.ext h1, Fin.ext h2⟩
            simp only [Function.update_of_ne hne, wt', if_neg heq]
            exact hslot r pid
        · by_cases heq : r = r0 ∧ pid = pid0
          · rcases heq with ⟨rfl, rfl⟩
            simp [wt', hi0, hp0, k6SimThread, k6SimList]
          · simp only [wt', if_neg heq]; exact hpendEq r pid
        · have hAppCell : ∀ (l : List (Addr × MemCell)) (σ1 σ2 : DistState),
              (∀ kv ∈ l, k6WriteOwner isDisp kv.1 = some (r0, pid0)) →
              ((k6WriteOwner isDisp q = some (r0, pid0) → σ1.cell q = σ2.cell q) →
                (k6WriteOwner isDisp q = some (r0, pid0) → (applyCells l σ1).cell q = (applyCells l σ2).cell q)) ∧
              (k6WriteOwner isDisp q ≠ some (r0, pid0) → (applyCells l σ1).cell q = σ1.cell q) := by
            intro l
            induction l with
            | nil => intro σ1 σ2 _; exact ⟨id, fun _ => rfl⟩
            | cons kv rest ih =>
              intro σ1 σ2 hl
              have hkv := hl kv (List.mem_cons_self ..)
              have hrest := fun x hx => hl x (List.mem_cons_of_mem _ hx)
              constructor
              · intro hEq hown
                apply (ih (σ1.putCell kv.1 kv.2) (σ2.putCell kv.1 kv.2) hrest).1 _ hown
                intro _
                by_cases hq : q = kv.1
                · subst hq; simp
                · rw [DistState.cell_putCell_ne _ hq, DistState.cell_putCell_ne _ hq, hEq hown]
              · intro hneq
                rw [applyCells, (ih (σ1.putCell kv.1 kv.2) σ2 hrest).2 hneq]
                have hq : q ≠ kv.1 := fun h => hneq (h ▸ hkv)
                exact DistState.cell_putCell_ne _ hq _
          have hApp := hAppCell (wrs r0 pid0) s.mem init (fun kv hkv => (spec.wrsGood r0 pid0 kv hkv).1)
          cases hwo : k6WriteOwner isDisp q with
          | none =>
            rw [hApp.2 (by rw [hwo]; intro h; cases h)]
            simpa [hwo] using hmemEq q
          | some rp =>
            rcases rp with ⟨r, pid⟩
            by_cases heq : r = r0 ∧ pid = pid0
            · rcases heq with ⟨rfl, rfl⟩
              simp only [wt', and_self, ↓reduceIte, Bool.or_true, hi0, List.take_zero, k6SimThread, k6SimList, List.foldl_nil]
              refine hApp.1 (fun _ => ?_) hwo
              have := hmemEq q; simp only [hwo, hi0, hw0, Nat.lt_irrefl, decide_false, Bool.false_or, k6SimThread, Bool.false_eq_true, ↓reduceIte] at this
              exact this
            · simp only [wt', if_neg heq]
              rw [hApp.2 (by rw [hwo]; intro h; injection h with h'; injection h' with h1 h2; exact heq ⟨h1, h2⟩)]
              simpa [hwo] using hmemEq q
    | ready hpos hle hf =>
      rw [← hi0] at hpos hle hf
      -- Subsequent empty segment of `(r0, pid0)`: `run = some s.mem`, `reads = ∅`, `writes = ∅`
      generalize hsc : (acts r0 pid0).drop (idx r0 pid0) = sc0 at hf
      cases hf with
      | finish hseg =>
        obtain ⟨hrun, hrds, hwrs, hnxt⟩ := hseg s.mem
        rw [hrun] at success; injection success with hmem'; subst hmem'
        have hidxLen : idx r0 pid0 = (acts r0 pid0).length := by
          rw [List.drop_eq_nil_iff] at hsc; omega
        refine ⟨hpendNil, ?_, ?_, ?_⟩
        · intro o ho
          simp only [List.mem_append, List.mem_singleton] at ho
          rcases ho with ho | rfl
          · exact hhist o ho
          · refine ⟨fun _ _ _ h => (nomatch h), fun _ _ h => (nomatch h), r0, pid0, rfl, rfl, fun q kk m hacc => ?_⟩
            cases kk <;> cases m <;> simp only [Occurrence.access, hrds, hwrs, Set.mem_empty_iff_false] at hacc
        · intro b hb
          dsimp only
          rw [Function.update_of_ne (by intro heq; subst heq; exact hb r0 pid0 rfl)]
          exact hnonK6 b hb
        · refine ⟨idx, wt, pend, fun r pid => ?_, hpendEq, hmemEq⟩
          by_cases heq : r = r0 ∧ pid = pid0
          · rcases heq with ⟨rfl, rfl⟩
            simp only [Function.update_self, hnxt, Next.cursor]
            rw [hidxLen, hw0, hp0]; exact .done
          · have hne : k6Thread r.val pid.val ≠ k6Thread r0.val pid0.val := by
              intro h; obtain ⟨h1, h2⟩ := k6Thread_inj h
              exact heq ⟨Fin.ext h1, Fin.ext h2⟩
            dsimp only
            rw [Function.update_of_ne hne]
            exact hslot r pid
      | stepNonLoad hm hnl hseg hcont =>
        obtain ⟨hrun, hrds, hwrs, hnxt⟩ := hseg s.mem
        rw [hrun] at success; injection success with hmem'; subst hmem'
        refine ⟨hpendNil, ?_, ?_, ?_⟩
        · intro o ho
          simp only [List.mem_append, List.mem_singleton] at ho
          rcases ho with ho | rfl
          · exact hhist o ho
          · refine ⟨fun _ _ _ h => (nomatch h), fun _ _ h => (nomatch h), r0, pid0, rfl, rfl, fun q kk m hacc => ?_⟩
            cases kk <;> cases m <;> simp only [Occurrence.access, hrds, hwrs, Set.mem_empty_iff_false] at hacc
        · intro b hb
          dsimp only
          rw [Function.update_of_ne (by intro heq; subst heq; exact hb r0 pid0 rfl)]
          exact hnonK6 b hb
        · let wt' : Fin 2 → Fin 2 → Bool := fun r pid => if r = r0 ∧ pid = pid0 then Bool.true else wt r pid
          refine ⟨idx, wt', pend, fun r pid => ?_, fun r pid => ?_, fun q => ?_⟩
          · by_cases heq : r = r0 ∧ pid = pid0
            · rcases heq with ⟨rfl, rfl⟩
              simp only [Function.update_self, hnxt, Next.cursor, wt', and_self, ↓reduceIte]
              rw [hp0]
              exact .waiting (by assumption) hm (fun src hs => absurd hs (hnl src)) (fun _ => hcont)
            · have hne : k6Thread r.val pid.val ≠ k6Thread r0.val pid0.val := by
                intro h; obtain ⟨h1, h2⟩ := k6Thread_inj h
                exact heq ⟨Fin.ext h1, Fin.ext h2⟩
              simp only [Function.update_of_ne hne, wt', if_neg heq]
              exact hslot r pid
          · by_cases heq : r = r0 ∧ pid = pid0
            · rcases heq with ⟨rfl, rfl⟩
              have hposB : decide (0 < idx r pid) = Bool.true := decide_eq_true hpos
              simpa [wt', hposB] using hpendEq r pid
            · simp only [wt', if_neg heq]; exact hpendEq r pid
          · cases hwo : k6WriteOwner isDisp q with
            | none => simpa [hwo] using hmemEq q
            | some rp =>
              rcases rp with ⟨r, pid⟩
              by_cases heq : r = r0 ∧ pid = pid0
              · rcases heq with ⟨rfl, rfl⟩
                have hposB : decide (0 < idx r pid) = Bool.true := decide_eq_true hpos
                have h := hmemEq q; simp only [hwo, hposB, Bool.true_or] at h ⊢; exact h
              · dsimp only [wt']; rw [if_neg heq]; simpa [hwo] using hmemEq q
      | stepLoad hseg hcont =>
        obtain ⟨hrun, hrds, hwrs, hnxt⟩ := hseg s.mem
        rw [hrun] at success; injection success with hmem'; subst hmem'
        refine ⟨hpendNil, ?_, ?_, ?_⟩
        · intro o ho
          simp only [List.mem_append, List.mem_singleton] at ho
          rcases ho with ho | rfl
          · exact hhist o ho
          · refine ⟨fun _ _ _ h => (nomatch h), fun _ _ h => (nomatch h), r0, pid0, rfl, rfl, fun q kk m hacc => ?_⟩
            cases kk <;> cases m <;> simp only [Occurrence.access, hrds, hwrs, Set.mem_empty_iff_false] at hacc
        · intro b hb
          dsimp only
          rw [Function.update_of_ne (by intro heq; subst heq; exact hb r0 pid0 rfl)]
          exact hnonK6 b hb
        · let wt' : Fin 2 → Fin 2 → Bool := fun r pid => if r = r0 ∧ pid = pid0 then Bool.true else wt r pid
          refine ⟨idx, wt', pend, fun r pid => ?_, fun r pid => ?_, fun q => ?_⟩
          · by_cases heq : r = r0 ∧ pid = pid0
            · rcases heq with ⟨rfl, rfl⟩
              simp only [Function.update_self, hnxt, Next.cursor, wt', and_self, ↓reduceIte]
              rw [hp0]
              exact .waiting (act := .putLoad _) hsc ⟨rfl, rfl⟩ (fun src hs => (by cases hs; exact hcont))
                (fun hnl => absurd rfl (hnl _))
            · have hne : k6Thread r.val pid.val ≠ k6Thread r0.val pid0.val := by
                intro h; obtain ⟨h1, h2⟩ := k6Thread_inj h
                exact heq ⟨Fin.ext h1, Fin.ext h2⟩
              simp only [Function.update_of_ne hne, wt', if_neg heq]
              exact hslot r pid
          · by_cases heq : r = r0 ∧ pid = pid0
            · rcases heq with ⟨rfl, rfl⟩
              have hposB : decide (0 < idx r pid) = Bool.true := decide_eq_true hpos
              simpa [wt', hposB] using hpendEq r pid
            · simp only [wt', if_neg heq]; exact hpendEq r pid
          · cases hwo : k6WriteOwner isDisp q with
            | none => simpa [hwo] using hmemEq q
            | some rp =>
              rcases rp with ⟨r, pid⟩
              by_cases heq : r = r0 ∧ pid = pid0
              · rcases heq with ⟨rfl, rfl⟩
                have hposB : decide (0 < idx r pid) = Bool.true := decide_eq_true hpos
                have h := hmemEq q; simp only [hwo, hposB, Bool.true_or] at h ⊢; exact h
              · dsimp only [wt']; rw [if_neg heq]; simpa [hwo] using hmemEq q
  | fire atPC owned events =>
    rename_i a hh tt k final values
    have hexRP : ∃ r pid : Fin 2, a = k6Thread r.val pid.val := by
      by_contra h
      push Not at h
      rw [hnonK6 a h] at atPC; cases atPC
    rcases hexRP with ⟨r0, pid0, rfl⟩
    have hsl0 := hslot r0 pid0
    rw [atPC] at hsl0
    generalize hi0 : idx r0 pid0 = i0 at hsl0
    generalize hw0 : wt r0 pid0 = w0 at hsl0
    generalize hp0 : pend r0 pid0 = p0 at hsl0
    cases hsl0 with
    | waiting hdrop hmat hldC hnlC =>
      rw [← hi0] at hdrop
      rw [← hp0] at hmat
      rename_i act rest e d
      cases events with
      | cons _ _ _ hfire hrest =>
        cases hrest with
        | nil =>
          have hlt : idx r0 pid0 < (acts r0 pid0).length := by
            by_contra hge; rw [List.drop_eq_nil_of_le (by omega)] at hdrop; cases hdrop
          have hget : (acts r0 pid0)[idx r0 pid0]? = some act := by
            rw [List.getElem?_eq_getElem hlt]
            have hcons := List.drop_eq_getElem_cons hlt
            rw [hdrop] at hcons; injection hcons with h1; exact congrArg some h1.symm
          have htakeSucc : (acts r0 pid0).take (idx r0 pid0 + 1) = (acts r0 pid0).take (idx r0 pid0) ++ [act] := by
            rw [List.take_add_one, hget]; simp
          have hdropSucc : (acts r0 pid0).drop (idx r0 pid0 + 1) = rest := by
            have := congrArg List.tail hdrop
            simpa [List.tail_drop] using this
          have hactMem : act ∈ acts r0 pid0 := List.mem_of_getElem? hget
          have hgood := spec.actsGood r0 pid0 act hactMem
          have hsysM := spec.actsSysModes r0 pid0 act hactMem
          have hpend0 := hpendEq r0 pid0
          simp only [hw0, Bool.or_true] at hpend0
          let idx' : Fin 2 → Fin 2 → Nat := fun r pid => if r = r0 ∧ pid = pid0 then idx r0 pid0 + 1 else idx r pid
          let wt' : Fin 2 → Fin 2 → Bool := fun r pid => if r = r0 ∧ pid = pid0 then Bool.false else wt r pid
          -- Handle all 6 `K6Act` constructors uniformly!
          cases act with
          | putLoad src =>
            rcases hmat with ⟨rfl, rfl⟩
            cases hfire
            have hsrcEq : s.mem.cell src = (k6SimThread init (wrs r0 pid0) Bool.true ((acts r0 pid0).take (idx r0 pid0))).1.cell src := by
              rcases hgood.1 with hro | hown
              · have h1 := hmemEq src; simp only [hro] at h1
                rw [h1, k6SimThread_cell_readOnly (fun kv hkv => (spec.wrsGood r0 pid0 kv hkv).1)
                  (spec.actsGood r0 pid0) hro]
              · have h1 := hmemEq src; simp only [hown, hw0, Bool.or_true] at h1; exact h1
            have hsc : (PutCut.toScalar (s.mem.cell src)).isSome := by
              rw [hsrcEq]; exact spec.loadScalarOk r0 pid0 (idx r0 pid0) src hget
            let pend' : Fin 2 → Fin 2 → Option MemCell :=
              fun r pid => if r = r0 ∧ pid = pid0 then some (s.mem.cell src) else pend r pid
            refine ⟨hpendNil, ?_, ?_, idx', wt', pend', ?_, ?_, ?_⟩
            · intro o ho
              simp only [List.mem_append, List.mem_singleton] at ho
              rcases ho with ho | rfl
              · exact hhist o ho
              · refine ⟨fun _ _ _ h => (nomatch h), fun _ _ h => (nomatch h), r0, pid0, rfl, rfl, fun q kk m hacc => ?_⟩
                simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
                rcases hacc with ⟨rfl, rfl, rfl⟩
                rcases hgood.1 with hro | hown
                · left; exact ⟨hro, hgood.2.1, rfl⟩
                · right; left; exact ⟨hown, hgood.2.1⟩
            · intro b hb
              dsimp only
              rw [Function.update_of_ne (by intro heq; subst heq; exact hb r0 pid0 rfl)]
              exact hnonK6 b hb
            · intro r pid
              by_cases heq : r = r0 ∧ pid = pid0
              · rcases heq with ⟨rfl, rfl⟩
                simp only [Function.update_self, idx', wt', pend', and_self, ↓reduceIte]
                exact .ready (by omega) (by omega) (hdropSucc ▸ hldC src rfl (s.mem.cell src) hsc)
              · have hne : k6Thread r.val pid.val ≠ k6Thread r0.val pid0.val := by
                  intro h; obtain ⟨h1, h2⟩ := k6Thread_inj h; exact heq ⟨Fin.ext h1, Fin.ext h2⟩
                simp only [Function.update_of_ne hne, idx', wt', pend', if_neg heq]
                exact hslot r pid
            · intro r pid
              by_cases heq : r = r0 ∧ pid = pid0
              · rcases heq with ⟨rfl, rfl⟩
                simp only [idx', wt', pend', and_self, ↓reduceIte, Nat.zero_lt_succ, decide_true, Bool.true_or,
                  htakeSucc, k6SimThread, k6SimList_snoc, k6SimAct, hsrcEq]
              · simp only [idx', wt', pend', if_neg heq]; exact hpendEq r pid
            · intro q
              cases hwo : k6WriteOwner isDisp q with
              | none => simpa [hwo] using hmemEq q
              | some rp =>
                rcases rp with ⟨r, pid⟩
                by_cases heq : r = r0 ∧ pid = pid0
                · rcases heq with ⟨rfl, rfl⟩
                  simp only [idx', wt', and_self, ↓reduceIte, Nat.zero_lt_succ, decide_true, Bool.true_or,
                    htakeSucc, k6SimThread, k6SimList_snoc, k6SimAct]
                  simpa [hwo, hw0, k6SimThread] using hmemEq q
                · simp only [idx', wt', if_neg heq]; simpa [hwo] using hmemEq q
          | putStore dst =>
            rcases hmat with ⟨cell, hpcEq, rfl, rfl⟩
            cases hfire
            let pend' : Fin 2 → Fin 2 → Option MemCell :=
              fun r pid => if r = r0 ∧ pid = pid0 then none else pend r pid
            refine ⟨hpendNil, ?_, ?_, idx', wt', pend', ?_, ?_, ?_⟩
            · intro o ho
              simp only [List.mem_append, List.mem_singleton] at ho
              rcases ho with ho | rfl
              · exact hhist o ho
              · refine ⟨fun _ _ _ h => (nomatch h), fun _ _ h => (nomatch h), r0, pid0, rfl, rfl, fun q kk m hacc => ?_⟩
                simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
                rcases hacc with ⟨rfl, rfl, rfl⟩
                right; left; exact ⟨hgood.1, hgood.2.1⟩
            · intro b hb
              dsimp only
              rw [Function.update_of_ne (by intro heq; subst heq; exact hb r0 pid0 rfl)]
              exact hnonK6 b hb
            · intro r pid
              by_cases heq : r = r0 ∧ pid = pid0
              · rcases heq with ⟨rfl, rfl⟩
                simp only [Function.update_self, idx', wt', pend', and_self, ↓reduceIte]
                exact .ready (by omega) (by omega) (hdropSucc ▸ hnlC (fun _ h => (nomatch h)) [none])
              · have hne : k6Thread r.val pid.val ≠ k6Thread r0.val pid0.val := by
                  intro h; obtain ⟨h1, h2⟩ := k6Thread_inj h; exact heq ⟨Fin.ext h1, Fin.ext h2⟩
                simp only [Function.update_of_ne hne, idx', wt', pend', if_neg heq]
                exact hslot r pid
            · intro r pid
              by_cases heq : r = r0 ∧ pid = pid0
              · rcases heq with ⟨rfl, rfl⟩
                simp only [idx', wt', pend', and_self, ↓reduceIte, Nat.zero_lt_succ, decide_true, Bool.true_or,
                  htakeSucc, k6SimThread, k6SimList_snoc, k6SimAct]
              · simp only [idx', wt', pend', if_neg heq]; exact hpendEq r pid
            · intro q
              by_cases hq : q = dst
              · subst hq
                simp only [hgood.1, idx', wt', and_self, ↓reduceIte, Nat.zero_lt_succ, decide_true, Bool.true_or,
                  htakeSucc, k6SimThread, k6SimList_snoc, k6SimAct, k6RawLaunchOf,
                  Unroll.threadLaunchWithPutBlock, Unroll.threadLaunchWith, Unroll.threadLaunch,
                  Nested.threadLaunch, Scale.threadLaunch, k6Env, w.read_same, DistState.cell_putCell]
                simp only [k6SimThread, ↓reduceIte] at hpend0
                rw [← hpend0, hpcEq]; rfl
              · rw [show (k6RawLaunchOf p w).cells = w from rfl, w.read_other _ _ _ _ hq]
                cases hwo : k6WriteOwner isDisp q with
                | none => simpa [hwo] using hmemEq q
                | some rp =>
                  rcases rp with ⟨r, pid⟩
                  by_cases heq : r = r0 ∧ pid = pid0
                  · rcases heq with ⟨rfl, rfl⟩
                    simp only [idx', wt', and_self, ↓reduceIte, Nat.zero_lt_succ, decide_true, Bool.true_or,
                      htakeSucc, k6SimThread, k6SimList_snoc, k6SimAct, DistState.cell_putCell_ne _ hq]
                    simpa [hwo, hw0, k6SimThread] using hmemEq q
                  · simp only [idx', wt', if_neg heq]; simpa [hwo] using hmemEq q
          | storeSig sigP val sm =>
            rcases hmat with ⟨rfl, rfl⟩
            cases hfire
            have hsmEq : sm = .atomic .sys .release := hsysM.1 sigP val sm rfl
            let pend' : Fin 2 → Fin 2 → Option MemCell :=
              fun r pid => if r = r0 ∧ pid = pid0 then none else pend r pid
            refine ⟨hpendNil, ?_, ?_, idx', wt', pend', ?_, ?_, ?_⟩
            · intro o ho
              simp only [List.mem_append, List.mem_singleton] at ho
              rcases ho with ho | rfl
              · exact hhist o ho
              · refine ⟨fun _ _ _ h => (nomatch h), fun _ _ h => (nomatch h), r0, pid0, rfl, rfl, fun q kk m hacc => ?_⟩
                simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
                rcases hacc with ⟨rfl, rfl, rfl⟩
                right; right; exact ⟨by rw [hgood.1]; rfl, Or.inl hsmEq⟩
            · intro b hb
              dsimp only
              rw [Function.update_of_ne (by intro heq; subst heq; exact hb r0 pid0 rfl)]
              exact hnonK6 b hb
            · intro r pid
              by_cases heq : r = r0 ∧ pid = pid0
              · rcases heq with ⟨rfl, rfl⟩
                simp only [Function.update_self, idx', wt', pend', and_self, ↓reduceIte]
                exact .ready (by omega) (by omega) (hdropSucc ▸ hnlC (fun _ h => (nomatch h)) [none])
              · have hne : k6Thread r.val pid.val ≠ k6Thread r0.val pid0.val := by
                  intro h; obtain ⟨h1, h2⟩ := k6Thread_inj h; exact heq ⟨Fin.ext h1, Fin.ext h2⟩
                simp only [Function.update_of_ne hne, idx', wt', pend', if_neg heq]
                exact hslot r pid
            · intro r pid
              by_cases heq : r = r0 ∧ pid = pid0
              · rcases heq with ⟨rfl, rfl⟩
                simp only [idx', wt', pend', and_self, ↓reduceIte, Nat.zero_lt_succ, decide_true, Bool.true_or,
                  htakeSucc, k6SimThread, k6SimList_snoc, k6SimAct]
              · simp only [idx', wt', pend', if_neg heq]; exact hpendEq r pid
            · intro q
              by_cases hq : q = sigP
              · subst hq
                simp only [hgood.2.2.1, idx', wt', and_self, ↓reduceIte, Nat.zero_lt_succ, decide_true, Bool.true_or,
                  htakeSucc, k6SimThread, k6SimList_snoc, k6SimAct, k6RawLaunchOf,
                  Unroll.threadLaunchWithPutBlock, Unroll.threadLaunchWith, Unroll.threadLaunch,
                  Nested.threadLaunch, Scale.threadLaunch, k6Env, w.read_same, DistState.cell_putCell]
              · rw [show (k6RawLaunchOf p w).cells = w from rfl, w.read_other _ _ _ _ hq]
                cases hwo : k6WriteOwner isDisp q with
                | none => simpa [hwo] using hmemEq q
                | some rp =>
                  rcases rp with ⟨r, pid⟩
                  by_cases heq : r = r0 ∧ pid = pid0
                  · rcases heq with ⟨rfl, rfl⟩
                    simp only [idx', wt', and_self, ↓reduceIte, Nat.zero_lt_succ, decide_true, Bool.true_or,
                      htakeSucc, k6SimThread, k6SimList_snoc, k6SimAct, DistState.cell_putCell_ne _ hq]
                    simpa [hwo, hw0, k6SimThread] using hmemEq q
                  · simp only [idx', wt', if_neg heq]; simpa [hwo] using hmemEq q
          | waitSig sigP val wm =>
            rcases hmat with ⟨rfl, rfl⟩
            cases hfire
            have hwmEq : wm = .atomic .sys .acquire := hsysM.2 sigP val wm rfl
            let pend' : Fin 2 → Fin 2 → Option MemCell :=
              fun r pid => if r = r0 ∧ pid = pid0 then none else pend r pid
            refine ⟨hpendNil, ?_, ?_, idx', wt', pend', ?_, ?_, ?_⟩
            · intro o ho
              simp only [List.mem_append, List.mem_singleton] at ho
              rcases ho with ho | rfl
              · exact hhist o ho
              · refine ⟨fun _ _ _ h => (nomatch h), fun _ _ h => (nomatch h), r0, pid0, rfl, rfl, fun q kk m hacc => ?_⟩
                simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
                rcases hacc with ⟨rfl, rfl, rfl⟩
                right; right; exact ⟨by rw [hgood.1]; rfl, Or.inr hwmEq⟩
            · intro b hb
              dsimp only
              rw [Function.update_of_ne (by intro heq; subst heq; exact hb r0 pid0 rfl)]
              exact hnonK6 b hb
            · intro r pid
              by_cases heq : r = r0 ∧ pid = pid0
              · rcases heq with ⟨rfl, rfl⟩
                simp only [Function.update_self, idx', wt', pend', and_self, ↓reduceIte]
                exact .ready (by omega) (by omega) (hdropSucc ▸ hnlC (fun _ h => (nomatch h)) _)
              · have hne : k6Thread r.val pid.val ≠ k6Thread r0.val pid0.val := by
                  intro h; obtain ⟨h1, h2⟩ := k6Thread_inj h; exact heq ⟨Fin.ext h1, Fin.ext h2⟩
                simp only [Function.update_of_ne hne, idx', wt', pend', if_neg heq]
                exact hslot r pid
            · intro r pid
              by_cases heq : r = r0 ∧ pid = pid0
              · rcases heq with ⟨rfl, rfl⟩
                simp only [idx', wt', pend', and_self, ↓reduceIte, Nat.zero_lt_succ, decide_true, Bool.true_or,
                  htakeSucc, k6SimThread, k6SimList_snoc, k6SimAct]
              · simp only [idx', wt', pend', if_neg heq]; exact hpendEq r pid
            · intro q
              cases hwo : k6WriteOwner isDisp q with
              | none => simpa [hwo] using hmemEq q
              | some rp =>
                rcases rp with ⟨r, pid⟩
                by_cases heq : r = r0 ∧ pid = pid0
                · rcases heq with ⟨rfl, rfl⟩
                  simp only [idx', wt', and_self, ↓reduceIte, Nat.zero_lt_succ, decide_true, Bool.true_or,
                    htakeSucc, k6SimThread, k6SimList_snoc, k6SimAct]
                  simpa [hwo, hw0, k6SimThread] using hmemEq q
                · simp only [idx', wt', if_neg heq]; simpa [hwo] using hmemEq q
          | syncBump c ph =>
            rcases hmat with ⟨rfl, rfl⟩
            unfold SyncCut.half at hfire
            split at hfire <;> cases hfire <;>
            · let pend' : Fin 2 → Fin 2 → Option MemCell :=
                fun r pid => if r = r0 ∧ pid = pid0 then none else pend r pid
              refine ⟨hpendNil, ?_, ?_, idx', wt', pend', ?_, ?_, ?_⟩
              · intro o ho
                simp only [List.mem_append, List.mem_singleton] at ho
                rcases ho with ho | rfl
                · exact hhist o ho
                · refine ⟨fun _ _ _ h => (nomatch h), ?_, r0, pid0, rfl, rfl, fun q kk m hacc => ?_⟩
                  · intro a' t' heq; unfold SyncCut.half at heq; split at heq <;> simp [Occurrence.event?] at heq
                  · unfold SyncCut.half at hacc; split at hacc <;>
                      simp [Occurrence.access, Event.accesses, Bump.accesses, SyncCut.phaseObject] at hacc
              · intro b hb
                dsimp only
                rw [Function.update_of_ne (by intro heq; subst heq; exact hb r0 pid0 rfl)]
                exact hnonK6 b hb
              · intro r pid
                by_cases heq : r = r0 ∧ pid = pid0
                · rcases heq with ⟨rfl, rfl⟩
                  simp only [Function.update_self, idx', wt', pend', and_self, ↓reduceIte]
                  exact .ready (by omega) (by omega) (hdropSucc ▸ hnlC (fun _ h => (nomatch h)) _)
                · have hne : k6Thread r.val pid.val ≠ k6Thread r0.val pid0.val := by
                    intro h; obtain ⟨h1, h2⟩ := k6Thread_inj h; exact heq ⟨Fin.ext h1, Fin.ext h2⟩
                  simp only [Function.update_of_ne hne, idx', wt', pend', if_neg heq]
                  exact hslot r pid
              · intro r pid
                by_cases heq : r = r0 ∧ pid = pid0
                · rcases heq with ⟨rfl, rfl⟩
                  simp only [idx', wt', pend', and_self, ↓reduceIte, Nat.zero_lt_succ, decide_true, Bool.true_or,
                    htakeSucc, k6SimThread, k6SimList_snoc, k6SimAct]
                · simp only [idx', wt', pend', if_neg heq]; exact hpendEq r pid
              · intro q
                cases hwo : k6WriteOwner isDisp q with
                | none => simpa [hwo] using hmemEq q
                | some rp =>
                  rcases rp with ⟨r, pid⟩
                  by_cases heq : r = r0 ∧ pid = pid0
                  · rcases heq with ⟨rfl, rfl⟩
                    simp only [idx', wt', and_self, ↓reduceIte, Nat.zero_lt_succ, decide_true, Bool.true_or,
                      htakeSucc, k6SimThread, k6SimList_snoc, k6SimAct]
                    simpa [hwo, hw0, k6SimThread] using hmemEq q
                  · simp only [idx', wt', if_neg heq]; simpa [hwo] using hmemEq q
          | syncWait c ph =>
            rcases hmat with ⟨rfl, rfl⟩
            unfold SyncCut.half at hfire
            split at hfire <;> cases hfire <;>
            · let pend' : Fin 2 → Fin 2 → Option MemCell :=
                fun r pid => if r = r0 ∧ pid = pid0 then none else pend r pid
              refine ⟨hpendNil, ?_, ?_, idx', wt', pend', ?_, ?_, ?_⟩
              · intro o ho
                simp only [List.mem_append, List.mem_singleton] at ho
                rcases ho with ho | rfl
                · exact hhist o ho
                · refine ⟨fun _ _ _ h => (nomatch h), ?_, r0, pid0, rfl, rfl, fun q kk m hacc => ?_⟩
                  · intro a' t' heq; unfold SyncCut.half at heq; split at heq <;> simp [Occurrence.event?] at heq
                  · unfold SyncCut.half at hacc; split at hacc <;>
                      simp [Occurrence.access, Event.accesses, Bump.accesses, SyncCut.phaseObject] at hacc
              · intro b hb
                dsimp only
                rw [Function.update_of_ne (by intro heq; subst heq; exact hb r0 pid0 rfl)]
                exact hnonK6 b hb
              · intro r pid
                by_cases heq : r = r0 ∧ pid = pid0
                · rcases heq with ⟨rfl, rfl⟩
                  simp only [Function.update_self, idx', wt', pend', and_self, ↓reduceIte]
                  exact .ready (by omega) (by omega) (hdropSucc ▸ hnlC (fun _ h => (nomatch h)) _)
                · have hne : k6Thread r.val pid.val ≠ k6Thread r0.val pid0.val := by
                    intro h; obtain ⟨h1, h2⟩ := k6Thread_inj h; exact heq ⟨Fin.ext h1, Fin.ext h2⟩
                  simp only [Function.update_of_ne hne, idx', wt', pend', if_neg heq]
                  exact hslot r pid
              · intro r pid
                by_cases heq : r = r0 ∧ pid = pid0
                · rcases heq with ⟨rfl, rfl⟩
                  simp only [idx', wt', pend', and_self, ↓reduceIte, Nat.zero_lt_succ, decide_true, Bool.true_or,
                    htakeSucc, k6SimThread, k6SimList_snoc, k6SimAct]
                · simp only [idx', wt', pend', if_neg heq]; exact hpendEq r pid
              · intro q
                cases hwo : k6WriteOwner isDisp q with
                | none => simpa [hwo] using hmemEq q
                | some rp =>
                  rcases rp with ⟨r, pid⟩
                  by_cases heq : r = r0 ∧ pid = pid0
                  · rcases heq with ⟨rfl, rfl⟩
                    simp only [idx', wt', and_self, ↓reduceIte, Nat.zero_lt_succ, decide_true, Bool.true_or,
                      htakeSucc, k6SimThread, k6SimList_snoc, k6SimAct]
                    simpa [hwo, hw0, k6SimThread] using hmemEq q
                  · simp only [idx', wt', if_neg heq]; simpa [hwo] using hmemEq q

private theorem k6ExecInv_run {isDisp p w P rds wrs acts init sched fin}
    (spec : K6LaunchSpec isDisp p w P rds wrs acts init)
    (run : Run (k6RawLaunchOf p w) ((k6RawLaunchOf p w).initial init) sched fin) :
    K6ExecInv isDisp p w P rds wrs acts init fin := by
  suffices ∀ s, K6ExecInv isDisp p w P rds wrs acts init s →
      ∀ {sched fin}, Run (k6RawLaunchOf p w) s sched fin →
      K6ExecInv isDisp p w P rds wrs acts init fin from
    this _ (k6ExecInv_initial spec) run
  intro s hs sched fin run
  induction run with
  | nil => exact hs
  | cons st _ ih => exact ih (k6ExecInv_step spec hs st)

/-- Fault freedom from `K6ExecInv`: every ready state has `step.segment`; every waiting state
either has `step.fire` or is a `BlockedGroup` (only on unsatisfied `.wait` with valid count). -/
private theorem k6ExecInv_not_fault {isDisp p w P rds wrs acts init s}
    (spec : K6LaunchSpec isDisp p w P rds wrs acts init)
    (hinv : K6ExecInv isDisp p w P rds wrs acts init s) :
    ¬ Fault (k6RawLaunchOf p w) s := by
  obtain ⟨hpendNil, hhist, hnonK6, idx, wt, pend, hslot, hpendEq, hmemEq⟩ := hinv
  have hP : P s.mem := spec.metaFromReadOnly s.mem (fun q hq => by simpa [hq] using hmemEq q)
  have hnoIF : ∀ q, ¬ InFlight s.trace q := k6HistInv'_not_inFlight hhist
  rintro (⟨a, cur, hpc, hns, hnb⟩ | ⟨o, ho, -⟩)
  · have hexRP : ∃ r pid : Fin 2, a = k6Thread r.val pid.val := by
      by_contra h; push Not at h; rw [hnonK6 a h] at hpc; cases hpc
    rcases hexRP with ⟨r0, pid0, rfl⟩
    have hsl := hslot r0 pid0
    rw [hpc] at hsl
    generalize hi0 : idx r0 pid0 = i0 at hsl
    generalize hw0 : wt r0 pid0 = w0 at hsl
    generalize hp0 : pend r0 pid0 = p0 at hsl
    cases hsl with
    | initReady hif =>
      rename_i c0
      have hseg : ∃ mem, (((k6RawLaunchOf p w).program (k6Thread r0.val pid0.val)).segment (.ok c0)).run s.mem = some mem ∧
          (((k6RawLaunchOf p w).program (k6Thread r0.val pid0.val)).segment (.ok c0)).reads s.mem ⊆ rds r0 ∧
          (∀ q, q ∈ (((k6RawLaunchOf p w).program (k6Thread r0.val pid0.val)).segment (.ok c0)).writes s.mem ↔
            q ∈ (wrs r0 pid0).map Prod.fst) := by
        generalize hsc : acts r0 pid0 = sc0 at hif
        cases hif with
        | stepNonLoad _ _ hs _ => obtain ⟨h1, h2, h3, -⟩ := hs s.mem hP; exact ⟨_, h1, h2, h3⟩
        | stepLoad hs _ => obtain ⟨h1, h2, h3, -⟩ := hs s.mem hP; exact ⟨_, h1, h2, h3⟩
      rcases hseg with ⟨mem, hrun, hrds, hwrs⟩
      refine hns ⟨_, .segment hpc rfl (spec.segAgent r0 pid0 _) (fun q hq => ⟨?_, hnoIF q⟩) hrun⟩
      rcases hq with hr | hw
      · exact (spec.rdsGood r0 pid0 q (hrds hr)).2.2
      · rw [hwrs q, List.mem_map] at hw
        rcases hw with ⟨kv, hkv, rfl⟩
        exact (spec.wrsGood r0 pid0 kv hkv).2.2
    | @ready _ pc _ _ _ hf =>
      have hseg : (((k6RawLaunchOf p w).program (k6Thread r0.val pid0.val)).segment pc).run s.mem = some s.mem ∧
          (((k6RawLaunchOf p w).program (k6Thread r0.val pid0.val)).segment pc).reads s.mem = ∅ ∧
          (((k6RawLaunchOf p w).program (k6Thread r0.val pid0.val)).segment pc).writes s.mem = ∅ := by
        generalize hsc : (acts r0 pid0).drop i0 = sc0 at hf
        cases hf with
        | finish hs => obtain ⟨h1, h2, h3, -⟩ := hs s.mem; exact ⟨h1, h2, h3⟩
        | stepNonLoad _ _ hs _ => obtain ⟨h1, h2, h3, -⟩ := hs s.mem; exact ⟨h1, h2, h3⟩
        | stepLoad hs _ => obtain ⟨h1, h2, h3, -⟩ := hs s.mem; exact ⟨h1, h2, h3⟩
      exact hns ⟨_, .segment hpc rfl (spec.segAgent r0 pid0 _) (fun q hq => by simp [hseg.2.1, hseg.2.2] at hq) hseg.1⟩
    | @waiting _ act rest e d k _ hdrop hmat _ _ =>
      rw [← hi0] at hdrop
      rw [← hp0] at hmat
      have hlt : idx r0 pid0 < (acts r0 pid0).length := by
        by_contra hge; rw [List.drop_eq_nil_of_le (by omega)] at hdrop; cases hdrop
      have hget : (acts r0 pid0)[idx r0 pid0]? = some act := by
        rw [List.getElem?_eq_getElem hlt]
        have hcons := List.drop_eq_getElem_cons hlt
        rw [hdrop] at hcons; injection hcons with h1; exact congrArg some h1.symm
      have hgood := spec.actsGood r0 pid0 act (List.mem_of_getElem? hget)
      have hown : ∀ x ∈ [Emission.mk (k6Thread r0.val pid0.val) e d], x.actor.within (k6Thread r0.val pid0.val) := by
        intro x hx; simp only [List.mem_singleton] at hx; subst hx; exact within_self' _
      have hnoPF : ¬ PendingFence s.toMachine ⟨k6Thread r0.val pid0.val, e, d⟩ := by
        rintro (⟨old, hold, -⟩ | ⟨-, old, hold, -⟩) <;> (rw [hpendNil] at hold; cases hold)
      cases act with
      | putLoad src =>
        rcases hmat with ⟨rfl, rfl⟩
        have hacc : (Event.access .load src .plain).AccessibleBy k6Symm (k6Thread r0.val pid0.val) := by
          intro _ q _ hq; simp [Event.accesses] at hq; rw [hq.2.1]; exact hgood.2.2
        exact hns ⟨_, .fire hpc hown (.cons hacc (fun _ q _ _ => hnoIF q) hnoPF (.load _ _ _) (.nil _))⟩
      | putStore dst =>
        rcases hmat with ⟨cell, _, rfl, rfl⟩
        have hacc : (Event.access .store dst .plain).AccessibleBy k6Symm (k6Thread r0.val pid0.val) := by
          intro _ q _ hq; simp [Event.accesses] at hq; rw [hq.2.1]; exact hgood.2.2
        exact hns ⟨_, .fire hpc hown (.cons hacc (fun _ q _ _ => hnoIF q) hnoPF (.store _ _ _ _) (.nil _))⟩
      | storeSig sigP val sm =>
        rcases hmat with ⟨rfl, rfl⟩
        have hacc : (Event.access .store sigP sm).AccessibleBy k6Symm (k6Thread r0.val pid0.val) := by
          intro _ q _ hq; simp [Event.accesses] at hq; rw [hq.2.1]; exact hgood.2.2.2
        exact hns ⟨_, .fire hpc hown (.cons hacc (fun _ q _ _ => hnoIF q) hnoPF (.store _ _ _ _) (.nil _))⟩
      | waitSig sigP val wm =>
        rcases hmat with ⟨rfl, rfl⟩
        rcases hgood with ⟨rfl, rfl, haccAt⟩
        have hacc : (Event.wait (.word (sigAddr r0.val pid0.val)) .eq 2 wm).AccessibleBy k6Symm (k6Thread r0.val pid0.val) := by
          intro _ q _ hq; simp [Event.accesses] at hq; rw [hq.2.1]; exact haccAt
        -- Signal cell `sigAddr r0 pid0` is owned by `(pid0, r0)`, so it holds `.of .nat 0` or `.of .nat 2`
        have hsigVal : s.mem.cell (sigAddr r0.val pid0.val) = .of .nat 0 ∨
            s.mem.cell (sigAddr r0.val pid0.val) = .of .nat 2 := by
          have h1 := hmemEq (sigAddr r0.val pid0.val)
          rw [k6WriteOwner_sig isDisp r0 pid0] at h1
          cases hpr : (0 < idx pid0 r0 || wt pid0 r0)
          · simp only [hpr, k6SimThread, Bool.false_eq_true, ↓reduceIte] at h1
            left; rw [h1]; exact spec.freshSig r0 pid0
          · simp only [hpr] at h1
            rw [h1]
            have hle' : idx pid0 r0 ≤ (acts pid0 r0).length := by
              have hsl' := hslot pid0 r0
              generalize s.pc (k6Thread pid0.val r0.val) = opt' at hsl'
              generalize hi' : idx pid0 r0 = i' at hsl'
              generalize wt pid0 r0 = w' at hsl'
              generalize pend pid0 r0 = p' at hsl'
              cases hsl' with
              | initReady => omega
              | waiting hd _ _ _ =>
                by_contra hgt; rw [List.drop_eq_nil_of_le (by omega)] at hd; cases hd
              | ready _ hle _ => omega
              | done => omega
            exact spec.sigNatOk pid0 r0 (idx pid0 r0) hle'
        rcases hsigVal with h0 | h2
        · -- Blocked at wait (`0 ≠ 2`), NOT a fault!
          apply hnb
          refine ⟨hown, [], ⟨k6Thread r0.val pid0.val, .wait (.word (sigAddr r0.val pid0.val)) .eq 2 wm, .noValue⟩,
            [], s.toMachine, [], rfl, .nil _, hacc, (fun _ q _ _ => hnoIF q), Or.inr ?_⟩
          refine ⟨.word (sigAddr r0.val pid0.val), .eq, 2, wm, 0, rfl, rfl, ?_, by simp [Cmp.holds]⟩
          simp [Machine.count?, h0]
        · -- Enabled (`2 = 2`), so `step.fire` exists!
          refine hns ⟨_, .fire hpc hown (.cons hacc (fun _ q _ _ => hnoIF q) hnoPF
            (.wait _ _ _ _ _ 2 (by simp [Machine.count?, h2]) (by simp [Cmp.holds])) (.nil _))⟩
      | syncBump c ph =>
        rcases hmat with ⟨rfl, rfl⟩
        unfold SyncCut.half at hpc hnb hown hnoPF
        by_cases hev : ph % 2 = 0 <;> simp only [hev, ↓reduceIte] at hpc hnb hown hnoPF
        · have hacc : (Event.bump ⟨SyncCut.phaseObject c 1, .add, 1, .atomic .cta .release⟩).AccessibleBy k6Symm (k6Thread r0.val pid0.val) := by
            intro _ q _ hq; simp [Event.accesses, Bump.accesses, SyncCut.phaseObject] at hq
          exact hns ⟨_, .fire hpc hown (.cons hacc (fun _ q _ _ => hnoIF q) hnoPF
            (.bump _ _ (Counter.value (k6RawLaunchOf p w).initialCount s.trace (SyncCut.phaseObject c 1))
              (fun _ => rfl)) (.nil _))⟩
        · have hacc : (Event.wait (SyncCut.phaseObject c 1) .ge ((ph / 2 + 1) * 1) (.atomic .cta .acquire)).AccessibleBy k6Symm (k6Thread r0.val pid0.val) := by
            intro _ q _ hq; simp [Event.accesses, SyncCut.phaseObject] at hq
          by_cases hen : Cmp.ge.holds (Counter.value (k6RawLaunchOf p w).initialCount s.trace (SyncCut.phaseObject c 1)) ((ph / 2 + 1) * 1)
          · exact hns ⟨_, .fire hpc hown (.cons hacc (fun _ q _ _ => hnoIF q) hnoPF
              (.wait _ _ _ _ _ _ rfl hen) (.nil _))⟩
          · apply hnb
            exact ⟨hown, [], _, [], s.toMachine, [], rfl, .nil _, hacc, (fun _ q _ _ => hnoIF q),
              Or.inr ⟨_, _, _, _, _, rfl, rfl, rfl, hen⟩⟩
      | syncWait c ph =>
        rcases hmat with ⟨rfl, rfl⟩
        unfold SyncCut.half at hpc hnb hown hnoPF
        by_cases hev : ph % 2 = 0 <;> simp only [hev, ↓reduceIte] at hpc hnb hown hnoPF
        · have hacc : (Event.bump ⟨SyncCut.phaseObject c 1, .add, 1, .atomic .cta .release⟩).AccessibleBy k6Symm (k6Thread r0.val pid0.val) := by
            intro _ q _ hq; simp [Event.accesses, Bump.accesses, SyncCut.phaseObject] at hq
          exact hns ⟨_, .fire hpc hown (.cons hacc (fun _ q _ _ => hnoIF q) hnoPF
            (.bump _ _ (Counter.value (k6RawLaunchOf p w).initialCount s.trace (SyncCut.phaseObject c 1))
              (fun _ => rfl)) (.nil _))⟩
        · have hacc : (Event.wait (SyncCut.phaseObject c 1) .ge ((ph / 2 + 1) * 1) (.atomic .cta .acquire)).AccessibleBy k6Symm (k6Thread r0.val pid0.val) := by
            intro _ q _ hq; simp [Event.accesses, SyncCut.phaseObject] at hq
          by_cases hen : Cmp.ge.holds (Counter.value (k6RawLaunchOf p w).initialCount s.trace (SyncCut.phaseObject c 1)) ((ph / 2 + 1) * 1)
          · exact hns ⟨_, .fire hpc hown (.cons hacc (fun _ q _ _ => hnoIF q) hnoPF
              (.wait _ _ _ _ _ _ rfl hen) (.nil _))⟩
          · apply hnb
            exact ⟨hown, [], _, [], s.toMachine, [], rfl, .nil _, hacc, (fun _ q _ _ => hnoIF q),
              Or.inr ⟨_, _, _, _, _, rfl, rfl, rfl, hen⟩⟩
  · rw [hpendNil] at ho; cases ho

/-! ### 4D. Deterministic Single-Thread Stepper for `Completes` and AST Negative Controls -/

/-- Run helper: concatenate two `Run` derivations. -/
private theorem run_append {P : Type} {l : Launch P} {s t u : Config P} {xs ys : Schedule}
    (r1 : Run l s xs t) (r2 : Run l t ys u) : Run l s (xs ++ ys) u := by
  induction r1 with
  | nil => exact r2
  | cons st _ ih => exact .cons st (ih r2)

/-- `Counter.value` on `SyncCut.phaseObject c 1` increases by 1 on a `.syncBump` of `c` and is
unchanged by every other event. -/
private theorem counter_value_append_event (initC : Counter → Nat) (tr : Trace) (a : Agent) (ev : Event) (c : Counter) :
    Counter.value initC (tr ++ [(a, ev)]) c =
      match ev.bump? with
      | some b => if b.counter = c then b.op.apply (Counter.value initC tr c) b.amount else Counter.value initC tr c
      | none => Counter.value initC tr c := by
  cases h : ev.bump? <;> simp [Counter.value, List.foldl_append, h]

/-- Clean single-action execution lemma for `k6RawLaunchOf p w` (used by BOTH `Completes` AND
both AST negative controls!). Returns the exact post-segment + post-fire state `s2` with:
- `Run (k6RawLaunchOf p w) s [.agent a, .agent a] s2`,
- `s2.history = s.history ++ [.segment a rd wr, .issued a ⟨a, e, d⟩]`,
- `s2.pending = []`,
- `s2.pc` updated ONLY at `a` to the next `K6Slot.ready` at `idx + 1`,
- exact `s2.mem` update (matching `applyCells wrs` when `idx = 0`, plus `w.put` on `.putStore`/`.storeSig`). -/
private theorem k6Exec_oneAct {isDisp p w P rds wrs acts}
    {r0 pid0 : Fin 2} {s : Config (Except String Scale.Cursor)} {idx : Nat} {pend : Option MemCell}
    {act : K6Act} {rest : List K6Act}
    (hpendNil : s.pending = [])
    (hnoIF : ∀ q, ¬ InFlight s.trace q)
    (hP : P s.mem)
    (hsegA : ∀ pc, (((k6RawLaunchOf p w).program (k6Thread r0.val pid0.val)).segment pc).agent = k6Thread r0.val pid0.val)
    (hrdsGood : ∀ q ∈ rds, AccessibleAt k6Symm (k6Thread r0.val pid0.val) q)
    (hwrsGood : ∀ kv ∈ wrs, AccessibleAt k6Symm (k6Thread r0.val pid0.val) kv.1)
    (hslot : K6Slot P rds wrs ((k6RawLaunchOf p w).program (k6Thread r0.val pid0.val))
      (k6Thread r0.val pid0.val) acts (s.pc (k6Thread r0.val pid0.val)) idx Bool.false pend)
    (hdrop : acts.drop idx = act :: rest)
    (hgood : K6ActGood isDisp r0 pid0 act)
    (hLoadOk : ∀ src, act = .putLoad src →
      (PutCut.toScalar (if idx = 0 then (applyCells wrs s.mem).cell src else s.mem.cell src)).isSome)
    (hSyncOk : ∀ c ph, (act = .syncBump c ph → ph % 2 = 0) ∧
      (act = .syncWait c ph → ph % 2 = 1 ∧ (ph / 2 + 1) ≤ Counter.value (k6RawLaunchOf p w).initialCount s.trace (SyncCut.phaseObject c 1)))
    (hWaitOk : ∀ sigP val wm, act = .waitSig sigP val wm →
      (if idx = 0 then (applyCells wrs s.mem).cell sigP else s.mem.cell sigP) = .of .nat val) :
    ∃ (s2 : Config (Except String Scale.Cursor)) (rd wr : Set Addr) (e : Event) (d : AccessValue) (pend' : Option MemCell),
      Run (k6RawLaunchOf p w) s [.agent (k6Thread r0.val pid0.val), .agent (k6Thread r0.val pid0.val)] s2 ∧
      act.matches pend e d ∧
      s2.pending = [] ∧
      s2.history = s.history ++ [.segment (k6Thread r0.val pid0.val) rd wr, .issued (k6Thread r0.val pid0.val) ⟨k6Thread r0.val pid0.val, e, d⟩] ∧
      (∀ b, b ≠ k6Thread r0.val pid0.val → s2.pc b = s.pc b) ∧
      s2.pc (k6Thread r0.val pid0.val) ≠ none ∧
      K6Slot P rds wrs ((k6RawLaunchOf p w).program (k6Thread r0.val pid0.val))
        (k6Thread r0.val pid0.val) acts (s2.pc (k6Thread r0.val pid0.val)) (idx + 1) Bool.false pend' ∧
      (let m1 := if idx = 0 then applyCells wrs s.mem else s.mem
       (∀ src, act = .putLoad src → s2.mem = m1 ∧ pend' = some (m1.cell src)) ∧
       (∀ dst, act = .putStore dst → ∃ cell, pend = some cell ∧ s2.mem = w.put m1 dst cell ∧ pend' = none) ∧
       (∀ sigP val sm, act = .storeSig sigP val sm → s2.mem = w.put m1 sigP (.of .nat val) ∧ pend' = none) ∧
       (∀ c ph, act = .syncBump c ph → s2.mem = m1 ∧ pend' = none) ∧
       (∀ c ph, act = .syncWait c ph → s2.mem = m1 ∧ pend' = none) ∧
       (∀ sigP val wm, act = .waitSig sigP val wm → s2.mem = m1 ∧ pend' = none)) := by
  have hlt : idx < acts.length := by
    by_contra hge; rw [List.drop_eq_nil_of_le (by omega)] at hdrop; cases hdrop
  have hdropSucc : acts.drop (idx + 1) = rest := by
    have := congrArg List.tail hdrop; simpa [List.tail_drop] using this
  -- Step 1: execute `step.segment`
  have hstep1 : ∃ (rd wr : Set Addr) (e : Event) (d : AccessValue) (k : List (Option MemCell) → Except String Scale.Cursor) (s1 : Config (Except String Scale.Cursor)),
      step (k6RawLaunchOf p w) s (.agent (k6Thread r0.val pid0.val)) s1 ∧
      s1.mem = (if idx = 0 then applyCells wrs s.mem else s.mem) ∧
      s1.pending = [] ∧
      s1.history = s.history ++ [.segment (k6Thread r0.val pid0.val) rd wr] ∧
      s1.pc = Function.update s.pc (k6Thread r0.val pid0.val) (some (.waiting ⟨k6Thread r0.val pid0.val, e, d⟩ [] k)) ∧
      act.matches pend e d ∧
      (∀ src, act = .putLoad src → ∀ cell, (PutCut.toScalar cell).isSome →
        Follows ((k6RawLaunchOf p w).program (k6Thread r0.val pid0.val)) (k6Thread r0.val pid0.val) (k [some cell]) rest (some cell)) ∧
      ((∀ src, act ≠ .putLoad src) → ∀ vs,
        Follows ((k6RawLaunchOf p w).program (k6Thread r0.val pid0.val)) (k6Thread r0.val pid0.val) (k vs) rest none) := by
    generalize hpc0 : s.pc (k6Thread r0.val pid0.val) = opt at hslot
    cases hslot with
    | initReady hif =>
      cases hif with
      | stepNonLoad hm hnl hseg hcont =>
        rename_i c0 act' e d k rest'
        simp only [List.drop_zero] at hdrop; injection hdrop with ha hr; subst ha; subst hr
        obtain ⟨hrun, hrds, hwrs, hnxt⟩ := hseg s.mem hP
        have hst1 : step (k6RawLaunchOf p w) s (.agent (k6Thread r0.val pid0.val)) _ :=
          .segment hpc0 rfl (hsegA _) (fun q hq => ⟨by
            rcases hq with hr | hw
            · exact hrdsGood q (hrds hr)
            · rw [hwrs q, List.mem_map] at hw; rcases hw with ⟨kv, hkv, rfl⟩; exact hwrsGood kv hkv,
            hnoIF q⟩) hrun
        exact ⟨_, _, e, d, k, _, hst1, rfl, hpendNil, rfl, by simp [hnxt, Next.cursor], hm,
          fun src hs => absurd hs (hnl src), fun _ => hcont⟩
      | stepLoad hseg hcont =>
        rename_i c0 src k rest'
        simp only [List.drop_zero] at hdrop; injection hdrop with ha hr; subst ha; subst hr
        obtain ⟨hrun, hrds, hwrs, hnxt⟩ := hseg s.mem hP
        have hst1 : step (k6RawLaunchOf p w) s (.agent (k6Thread r0.val pid0.val)) _ :=
          .segment hpc0 rfl (hsegA _) (fun q hq => ⟨by
            rcases hq with hr | hw
            · exact hrdsGood q (hrds hr)
            · rw [hwrs q, List.mem_map] at hw; rcases hw with ⟨kv, hkv, rfl⟩; exact hwrsGood kv hkv,
            hnoIF q⟩) hrun
        exact ⟨_, _, _, _, k, _, hst1, rfl, hpendNil, rfl, by simp [hnxt, Next.cursor], ⟨rfl, rfl⟩,
          fun _ h => (by cases h; exact hcont), fun hnl => absurd rfl (hnl src)⟩
    | ready hpos _ hf =>
      have hne0 : idx ≠ 0 := by omega
      generalize hsc : acts.drop idx = sc0 at hf
      cases hf with
      | finish _ => rw [hsc] at hdrop; cases hdrop
      | stepNonLoad hm hnl hseg hcont =>
        rename_i pc act' e d k rest'
        rw [hsc] at hdrop; injection hdrop with ha hr; subst ha; subst hr
        obtain ⟨hrun, hrds, hwrs, hnxt⟩ := hseg s.mem
        have hst1 : step (k6RawLaunchOf p w) s (.agent (k6Thread r0.val pid0.val)) _ :=
          .segment hpc0 rfl (hsegA _) (fun q hq => by simp [hrds, hwrs] at hq) hrun
        exact ⟨_, _, e, d, k, _, hst1, by simp [hne0], hpendNil, rfl, by simp [hnxt, Next.cursor], hm,
          fun src hs => absurd hs (hnl src), fun _ => hcont⟩
      | stepLoad hseg hcont =>
        rename_i pc src k rest'
        rw [hsc] at hdrop; injection hdrop with ha hr; subst ha; subst hr
        obtain ⟨hrun, hrds, hwrs, hnxt⟩ := hseg s.mem
        have hst1 : step (k6RawLaunchOf p w) s (.agent (k6Thread r0.val pid0.val)) _ :=
          .segment hpc0 rfl (hsegA _) (fun q hq => by simp [hrds, hwrs] at hq) hrun
        exact ⟨_, _, _, _, k, _, hst1, by simp [hne0], hpendNil, rfl, by simp [hnxt, Next.cursor], ⟨rfl, rfl⟩,
          fun _ h => (by cases h; exact hcont), fun hnl => absurd rfl (hnl src)⟩
    | done => omega
  rcases hstep1 with ⟨rd, wr, e, d, k, s1, hst1, hm1, hp1, hh1, hpc1, hmat, hldC, hnlC⟩
  have htr1 : s1.trace = s.trace := by
    simp [Machine.trace, hh1, Occurrence.event?]
  have hnoIF1 : ∀ q, ¬ InFlight s1.trace q := by rw [htr1]; exact hnoIF
  have hnoPF1 : ¬ PendingFence s1.toMachine ⟨k6Thread r0.val pid0.val, e, d⟩ := by
    rintro (⟨old, hold, -⟩ | ⟨-, old, hold, -⟩) <;> (rw [hp1] at hold; cases hold)
  have hown1 : ∀ x ∈ [Emission.mk (k6Thread r0.val pid0.val) e d], x.actor.within (k6Thread r0.val pid0.val) := by
    intro x hx; simp only [List.mem_singleton] at hx; subst hx; exact within_self' _
  have hpc1a : s1.pc (k6Thread r0.val pid0.val) = some (.waiting ⟨k6Thread r0.val pid0.val, e, d⟩ [] k) := by
    rw [hpc1, Function.update_self]
  -- Step 2: execute `step.fire`
  cases act with
  | putLoad src =>
    rcases hmat with ⟨rfl, rfl⟩
    have hacc : (Event.access .load src .plain).AccessibleBy k6Symm (k6Thread r0.val pid0.val) := by
      intro _ q _ hq; simp [Event.accesses] at hq; rw [hq.2.1]; exact hgood.2.2
    have hst2 : step (k6RawLaunchOf p w) s1 (.agent (k6Thread r0.val pid0.val)) _ :=
      .fire hpc1a hown1 (.cons hacc (fun _ q _ _ => hnoIF1 q) hnoPF1 (.load _ _ _) (.nil _))
    refine ⟨_, rd, wr, _, _, some (s1.mem.cell src), .cons hst1 (.cons hst2 (.nil _)), ⟨rfl, rfl⟩,
      hp1, by simp [hh1], ?_, by simp, ?_, ?_⟩
    · intro b hb; simp [hpc1, Function.update_of_ne hb]
    · simp only [Function.update_self]
      have hsc := hLoadOk src rfl
      rw [show (if idx = 0 then (applyCells wrs s.mem).cell src else s.mem.cell src) = s1.mem.cell src by rw [hm1]; split <;> rfl] at hsc
      exact .ready (by omega) (by omega) (hdropSucc ▸ hldC src rfl (s1.mem.cell src) hsc)
    · exact ⟨fun _ h => (by cases h; exact ⟨hm1, by rw [hm1]⟩), fun _ h => (nomatch h), fun _ _ _ h => (nomatch h),
        fun _ _ h => (nomatch h), fun _ _ h => (nomatch h), fun _ _ _ h => (nomatch h)⟩
  | putStore dst =>
    rcases hmat with ⟨cell, hpcEq, rfl, rfl⟩
    have hacc : (Event.access .store dst .plain).AccessibleBy k6Symm (k6Thread r0.val pid0.val) := by
      intro _ q _ hq; simp [Event.accesses] at hq; rw [hq.2.1]; exact hgood.2.2
    have hst2 : step (k6RawLaunchOf p w) s1 (.agent (k6Thread r0.val pid0.val)) _ :=
      .fire hpc1a hown1 (.cons hacc (fun _ q _ _ => hnoIF1 q) hnoPF1 (.store _ _ _ _) (.nil _))
    refine ⟨_, rd, wr, _, _, none, .cons hst1 (.cons hst2 (.nil _)), ⟨cell, hpcEq, rfl, rfl⟩,
      hp1, by simp [hh1], ?_, by simp, ?_, ?_⟩
    · intro b hb; simp [hpc1, Function.update_of_ne hb]
    · simp only [Function.update_self]
      exact .ready (by omega) (by omega) (hdropSucc ▸ hnlC (fun _ h => (nomatch h)) [none])
    · exact ⟨fun _ h => (nomatch h), fun _ h => (by cases h; exact ⟨cell, hpcEq, by rw [← hm1]; rfl, rfl⟩),
        fun _ _ _ h => (nomatch h), fun _ _ h => (nomatch h), fun _ _ h => (nomatch h), fun _ _ _ h => (nomatch h)⟩
  | storeSig sigP val sm =>
    rcases hmat with ⟨rfl, rfl⟩
    have hacc : (Event.access .store sigP sm).AccessibleBy k6Symm (k6Thread r0.val pid0.val) := by
      intro _ q _ hq; simp [Event.accesses] at hq; rw [hq.2.1]; exact hgood.2.2.2
    have hst2 : step (k6RawLaunchOf p w) s1 (.agent (k6Thread r0.val pid0.val)) _ :=
      .fire hpc1a hown1 (.cons hacc (fun _ q _ _ => hnoIF1 q) hnoPF1 (.store _ _ _ _) (.nil _))
    refine ⟨_, rd, wr, _, _, none, .cons hst1 (.cons hst2 (.nil _)), ⟨rfl, rfl⟩,
      hp1, by simp [hh1], ?_, by simp, ?_, ?_⟩
    · intro b hb; simp [hpc1, Function.update_of_ne hb]
    · simp only [Function.update_self]
      exact .ready (by omega) (by omega) (hdropSucc ▸ hnlC (fun _ h => (nomatch h)) [none])
    · exact ⟨fun _ h => (nomatch h), fun _ h => (nomatch h),
        fun _ _ _ h => (by cases h; exact ⟨by rw [← hm1]; rfl, rfl⟩),
        fun _ _ h => (nomatch h), fun _ _ h => (nomatch h), fun _ _ _ h => (nomatch h)⟩
  | waitSig sigP val wm =>
    rcases hmat with ⟨rfl, rfl⟩
    have hacc : (Event.wait (.word sigP) .eq val wm).AccessibleBy k6Symm (k6Thread r0.val pid0.val) := by
      intro _ q _ hq; simp [Event.accesses] at hq; rw [hq.2.1]; exact hgood.2.2
    have hval := hWaitOk sigP val wm rfl
    rw [show (if idx = 0 then (applyCells wrs s.mem).cell sigP else s.mem.cell sigP) = s1.mem.cell sigP by rw [hm1]; split <;> rfl] at hval
    have hst2 : step (k6RawLaunchOf p w) s1 (.agent (k6Thread r0.val pid0.val)) _ :=
      .fire hpc1a hown1 (.cons hacc (fun _ q _ _ => hnoIF1 q) hnoPF1
        (.wait _ _ _ _ _ val (by simp [Machine.count?, hval]) (by simp [Cmp.holds])) (.nil _))
    refine ⟨_, rd, wr, _, _, none, .cons hst1 (.cons hst2 (.nil _)), ⟨rfl, rfl⟩,
      hp1, by simp [hh1], ?_, by simp, ?_, ?_⟩
    · intro b hb; simp [hpc1, Function.update_of_ne hb]
    · simp only [Function.update_self]
      exact .ready (by omega) (by omega) (hdropSucc ▸ hnlC (fun _ h => (nomatch h)) _)
    · exact ⟨fun _ h => (nomatch h), fun _ h => (nomatch h), fun _ _ _ h => (nomatch h),
        fun _ _ h => (nomatch h), fun _ _ h => (nomatch h), fun _ _ _ h => (by cases h; exact ⟨hm1, rfl⟩)⟩
  | syncBump c ph =>
    rcases hmat with ⟨rfl, rfl⟩
    have heven := (hSyncOk c ph).1 rfl
    have hevEq : SyncCut.half c 1 ph = .bump ⟨SyncCut.phaseObject c 1, .add, 1, .atomic .cta .release⟩ := by
      simp [SyncCut.half, heven]
    have hacc : (SyncCut.half c 1 ph).AccessibleBy k6Symm (k6Thread r0.val pid0.val) := by
      rw [hevEq]; intro _ q _ hq; simp [Event.accesses, Bump.accesses, SyncCut.phaseObject] at hq
    have hfire : Fire (k6RawLaunchOf p w) s1.toMachine ⟨k6Thread r0.val pid0.val, SyncCut.half c 1 ph, .noValue⟩
        s1.mem s1.pending none := by
      rw [hevEq]
      exact .bump _ _ (Counter.value (k6RawLaunchOf p w).initialCount s1.trace (SyncCut.phaseObject c 1)) (fun _ => rfl)
    have hst2 : step (k6RawLaunchOf p w) s1 (.agent (k6Thread r0.val pid0.val)) _ :=
      .fire hpc1a hown1 (.cons hacc (fun _ q _ _ => hnoIF1 q) hnoPF1 hfire (.nil _))
    refine ⟨_, rd, wr, _, _, none, .cons hst1 (.cons hst2 (.nil _)), ⟨rfl, rfl⟩,
      hp1, by simp [hh1], ?_, by simp, ?_, ?_⟩
    · intro b hb; simp [hpc1, Function.update_of_ne hb]
    · simp only [Function.update_self]
      exact .ready (by omega) (by omega) (hdropSucc ▸ hnlC (fun _ h => (nomatch h)) _)
    · exact ⟨fun _ h => (nomatch h), fun _ h => (nomatch h), fun _ _ _ h => (nomatch h),
        fun _ _ h => (by cases h; exact ⟨hm1, rfl⟩), fun _ _ h => (nomatch h), fun _ _ _ h => (nomatch h)⟩
  | syncWait c ph =>
    rcases hmat with ⟨rfl, rfl⟩
    obtain ⟨hodd, hge⟩ := (hSyncOk c ph).2 rfl
    have hevEq : SyncCut.half c 1 ph = .wait (SyncCut.phaseObject c 1) .ge ((ph / 2 + 1) * 1) (.atomic .cta .acquire) := by
      simp [SyncCut.half, hodd]
    have hacc : (SyncCut.half c 1 ph).AccessibleBy k6Symm (k6Thread r0.val pid0.val) := by
      rw [hevEq]; intro _ q _ hq; simp [Event.accesses, SyncCut.phaseObject] at hq
    have hfire : Fire (k6RawLaunchOf p w) s1.toMachine ⟨k6Thread r0.val pid0.val, SyncCut.half c 1 ph, .noValue⟩
        s1.mem s1.pending none := by
      rw [hevEq]
      refine .wait _ _ _ _ _ (Counter.value (k6RawLaunchOf p w).initialCount s1.trace (SyncCut.phaseObject c 1)) rfl ?_
      simp only [Cmp.holds, Nat.mul_one, htr1]
      exact hge
    have hst2 : step (k6RawLaunchOf p w) s1 (.agent (k6Thread r0.val pid0.val)) _ :=
      .fire hpc1a hown1 (.cons hacc (fun _ q _ _ => hnoIF1 q) hnoPF1 hfire (.nil _))
    refine ⟨_, rd, wr, _, _, none, .cons hst1 (.cons hst2 (.nil _)), ⟨rfl, rfl⟩,
      hp1, by simp [hh1], ?_, by simp, ?_, ?_⟩
    · intro b hb; simp [hpc1, Function.update_of_ne hb]
    · simp only [Function.update_self]
      exact .ready (by omega) (by omega) (hdropSucc ▸ hnlC (fun _ h => (nomatch h)) _)
    · exact ⟨fun _ h => (nomatch h), fun _ h => (nomatch h), fun _ _ _ h => (nomatch h),
        fun _ _ h => (nomatch h), fun _ _ h => (by cases h; exact ⟨hm1, rfl⟩), fun _ _ _ h => (nomatch h)⟩

/-- Single-thread execution invariant (works for arbitrary `(sm, wm)`, including both positive
`Completes` AND both negative controls `gpu`/`volatile`!). -/
private structure K6DetState (isDisp : Bool) (p : Program) (w : CellWrites)
    (P : DistState → Prop) (rds : Fin 2 → Set Addr) (wrs : Fin 2 → Fin 2 → List (Addr × MemCell))
    (acts : Fin 2 → Fin 2 → List K6Act) (init : DistState)
    (idx : Fin 2 → Fin 2 → Nat) (doneFlag : Fin 2 → Fin 2 → Bool)
    (s : Config (Except String Scale.Cursor)) : Prop where
  pendingNil : s.pending = []
  noInit : ∀ o ∈ s.history, (∀ a t s0, o ≠ .delivered a t s0) ∧ (∀ a t, o.event? ≠ some (a, .initiate t))
  nonK6 : ∀ a, (∀ r pid : Fin 2, a ≠ k6Thread r.val pid.val) → s.pc a = none
  slots : ∀ r pid : Fin 2,
    (doneFlag r pid = Bool.true → s.pc (k6Thread r.val pid.val) = none ∧ idx r pid = (acts r pid).length) ∧
    (doneFlag r pid = Bool.false →
      s.pc (k6Thread r.val pid.val) ≠ none ∧
      K6Slot P (rds r) (wrs r pid) ((k6RawLaunchOf p w).program (k6Thread r.val pid.val))
        (k6Thread r.val pid.val) (acts r pid) (s.pc (k6Thread r.val pid.val))
        (idx r pid) Bool.false (k6SimThread init (wrs r pid) (0 < idx r pid) ((acts r pid).take (idx r pid))).2)
  memEq : ∀ q : Addr,
    match k6WriteOwner isDisp q with
    | none => s.mem.cell q = init.cell q
    | some (r, pid) =>
      s.mem.cell q = (k6SimThread init (wrs r pid) (0 < idx r pid) ((acts r pid).take (idx r pid))).1.cell q

private theorem k6DetState_not_inFlight {isDisp p w P rds wrs acts init idx df s}
    (hd : K6DetState isDisp p w P rds wrs acts init idx df s) (q : Addr) : ¬ InFlight s.trace q := by
  rintro ⟨t, hpos, -⟩
  have hzero : s.trace.countP (fun x => x.2 = .initiate t) = 0 := by
    rw [List.countP_eq_zero]
    intro x hx
    simp only [Machine.trace, List.mem_filterMap] at hx
    rcases hx with ⟨o, ho, heo⟩
    simp only [decide_eq_true_eq]
    intro heq
    exact (hd.noInit o ho).2 x.1 t (by rw [heo, show x = (x.1, .initiate t) from Prod.ext rfl heq])
  simp [Transfer.pending, hzero] at hpos

/-- Helper: execute `n` consecutive actions of thread `(r0, pid0)` starting from `K6DetState`,
advancing ONLY `idx r0 pid0` by `n` and appending ONLY occurrences owned by `k6Thread r0 pid0`. -/
private theorem k6Det_run_steps {isDisp p w P rds wrs acts init}
    (hmetaRO : ∀ σ : DistState, (∀ q, k6WriteOwner isDisp q = none → σ.cell q = init.cell q) → P σ)
    (hrdsGood : ∀ r pid : Fin 2, ∀ q ∈ rds r, AccessibleAt k6Symm (k6Thread r.val pid.val) q)
    (hwrsGood : ∀ r pid : Fin 2, ∀ kv ∈ wrs r pid,
      k6WriteOwner isDisp kv.1 = some (r, pid) ∧ AccessibleAt k6Symm (k6Thread r.val pid.val) kv.1)
    (hactsGood : ∀ r pid : Fin 2, ∀ act ∈ acts r pid, K6ActGood isDisp r pid act)
    (hloadOk : ∀ r pid : Fin 2, ∀ k src, (acts r pid)[k]? = some (K6Act.putLoad src) →
      (PutCut.toScalar ((k6SimThread init (wrs r pid) Bool.true ((acts r pid).take k)).1.cell src)).isSome)
    (hsegA : ∀ r pid : Fin 2, ∀ pc,
      (((k6RawLaunchOf p w).program (k6Thread r.val pid.val)).segment pc).agent = k6Thread r.val pid.val)
    (r0 pid0 : Fin 2) :
    ∀ (n : Nat) (idx : Fin 2 → Fin 2 → Nat) (df : Fin 2 → Fin 2 → Bool)
      (s : Config (Except String Scale.Cursor)),
      K6DetState isDisp p w P rds wrs acts init idx df s →
      df r0 pid0 = Bool.false →
      idx r0 pid0 + n ≤ (acts r0 pid0).length →
      (∀ k, idx r0 pid0 ≤ k → k < idx r0 pid0 + n →
        (∀ c ph, (acts r0 pid0)[k]? = some (.syncBump c ph) → ph % 2 = 0) ∧
        (∀ c ph, (acts r0 pid0)[k]? = some (.syncWait c ph) →
          ph % 2 = 1 ∧ (ph / 2 + 1) ≤
            Counter.value (k6RawLaunchOf p w).initialCount s.trace (SyncCut.phaseObject c 1) +
            (((acts r0 pid0).drop (idx r0 pid0)).take (k - idx r0 pid0)).countP
              (fun x => match x with | .syncBump c' _ => c' == c | _ => Bool.false)) ∧
        (∀ sigP val wm, (acts r0 pid0)[k]? = some (.waitSig sigP val wm) →
          s.mem.cell sigP = .of .nat val ∧
          (∀ j, idx r0 pid0 ≤ j → j < k →
            (∀ d, (acts r0 pid0)[j]? = some (.putStore d) → d ≠ sigP) ∧
            (∀ d v m, (acts r0 pid0)[j]? = some (.storeSig d v m) → d ≠ sigP)) ∧
          (idx r0 pid0 = 0 → sigP ∉ (wrs r0 pid0).map Prod.fst))) →
      ∃ (sched : Schedule) (s' : Config (Except String Scale.Cursor)),
        Run (k6RawLaunchOf p w) s sched s' ∧
        K6DetState isDisp p w P rds wrs acts init
          (fun r pid => if r = r0 ∧ pid = pid0 then idx r0 pid0 + n else idx r pid) df s' ∧
        (∀ c, Counter.value (k6RawLaunchOf p w).initialCount s'.trace (SyncCut.phaseObject c 1) =
          Counter.value (k6RawLaunchOf p w).initialCount s.trace (SyncCut.phaseObject c 1) +
          (((acts r0 pid0).drop (idx r0 pid0)).take n).countP
            (fun x => match x with | .syncBump c' _ => c' == c | _ => Bool.false)) ∧
        (∃ tail : List Occurrence,
          s'.history = s.history ++ tail ∧
          (n = 0 → tail = []) ∧
          (∀ o ∈ tail, o.program? = some (k6Thread r0.val pid0.val) ∧ o.owner = k6Thread r0.val pid0.val ∧
            (∀ a t s0, o ≠ .delivered a t s0) ∧ (∀ a t, o.event? ≠ some (a, .initiate t)) ∧
            (∀ b c, (o.event? >>= fun ae => ae.2.bump?) = some b → b.counter = c → c.IsBarrier) ∧
            (∀ ev, o.event? = some (k6Thread r0.val pid0.val, ev) →
              ∃ k, idx r0 pid0 ≤ k ∧ k < idx r0 pid0 + n ∧ ∃ act d pend0,
                (acts r0 pid0)[k]? = some act ∧ act.matches pend0 ev d)) ∧
          (0 < n → ∃ act e d pend0,
            (acts r0 pid0)[idx r0 pid0 + n - 1]? = some act ∧ act.matches pend0 e d ∧
            s'.history[s'.history.length - 1]? = some (.issued (k6Thread r0.val pid0.val) ⟨k6Thread r0.val pid0.val, e, d⟩))) := by
  intro n
  induction n with
  | zero =>
    intro idx df s hdet _ _ _
    refine ⟨[], s, .nil _, ?_, fun c => by simp, ⟨[], by simp, fun _ => rfl, by simp, fun h => by omega⟩⟩
    have heq : (fun r pid => if r = r0 ∧ pid = pid0 then idx r0 pid0 + 0 else idx r pid) = idx := by
      funext r pid; by_cases h : r = r0 ∧ pid = pid0
      · rcases h with ⟨rfl, rfl⟩; simp
      · simp [h]
    rwa [heq]
  | succ m ih =>
    intro idx df s hdet hdf hle hcond
    have hlt : idx r0 pid0 < (acts r0 pid0).length := by omega
    have hget : (acts r0 pid0)[idx r0 pid0]? = some ((acts r0 pid0)[idx r0 pid0]) := List.getElem?_eq_getElem hlt
    set act := (acts r0 pid0)[idx r0 pid0]
    have hdrop : (acts r0 pid0).drop (idx r0 pid0) = act :: (acts r0 pid0).drop (idx r0 pid0 + 1) :=
      List.drop_eq_getElem_cons hlt
    have hgood := hactsGood r0 pid0 act (List.mem_of_getElem? hget)
    have hP : P s.mem := hmetaRO s.mem (fun q hq => by simpa [hq] using hdet.memEq q)
    have hnoIF := k6DetState_not_inFlight hdet
    have hc0 := hcond (idx r0 pid0) le_rfl (by omega)
    have hLoad0 : ∀ src, act = .putLoad src →
        (PutCut.toScalar (if idx r0 pid0 = 0 then (applyCells (wrs r0 pid0) s.mem).cell src else s.mem.cell src)).isSome := by
      intro src hsrc
      have hsc := hloadOk r0 pid0 (idx r0 pid0) src (by rw [hget, hsrc])
      have hEq : (if idx r0 pid0 = 0 then (applyCells (wrs r0 pid0) s.mem).cell src else s.mem.cell src) =
          (k6SimThread init (wrs r0 pid0) Bool.true ((acts r0 pid0).take (idx r0 pid0))).1.cell src := by
        rw [hsrc] at hgood
        by_cases hz : idx r0 pid0 = 0
        · simp only [hz, ↓reduceIte, List.take_zero, k6SimThread, k6SimList, List.foldl_nil]
          have hApp : ∀ (l : List (Addr × MemCell)) (σ1 σ2 : DistState),
              (∀ kv ∈ l, k6WriteOwner isDisp kv.1 = some (r0, pid0)) →
              (σ1.cell src = σ2.cell src) → (applyCells l σ1).cell src = (applyCells l σ2).cell src := by
            intro l
            induction l with
            | nil => intro σ1 σ2 _ heq; exact heq
            | cons kv rest ihl =>
              intro σ1 σ2 hl heq
              refine ihl _ _ (fun x hx => hl x (List.mem_cons_of_mem _ hx)) ?_
              by_cases hq : src = kv.1
              · subst hq; simp
              · rw [DistState.cell_putCell_ne _ hq, DistState.cell_putCell_ne _ hq, heq]
          refine hApp (wrs r0 pid0) s.mem init (fun kv hkv => (hwrsGood r0 pid0 kv hkv).1) ?_
          rcases hgood.1 with hro | hown
          · simpa [hro] using hdet.memEq src
          · have := hdet.memEq src; simp only [hown, hz, Nat.lt_irrefl, decide_false, k6SimThread, Bool.false_eq_true, ↓reduceIte] at this
            exact this
        · simp only [hz, ↓reduceIte]
          have hpos : decide (0 < idx r0 pid0) = Bool.true := decide_eq_true (by omega)
          rcases hgood.1 with hro | hown
          · have h1 := hdet.memEq src; simp only [hro] at h1
            rw [h1, k6SimThread_cell_readOnly (fun kv hkv => (hwrsGood r0 pid0 kv hkv).1) (hactsGood r0 pid0) hro]
          · have h1 := hdet.memEq src; simpa [hown, hpos] using h1
      rw [hEq]; exact hsc
    have hWait0 : ∀ sigP val wm, act = .waitSig sigP val wm →
        (if idx r0 pid0 = 0 then (applyCells (wrs r0 pid0) s.mem).cell sigP else s.mem.cell sigP) = .of .nat val := by
      intro sigP val wm hw
      obtain ⟨hcell, _, hnotWr⟩ := hc0.2.2 sigP val wm (by rw [hget, hw])
      by_cases hz : idx r0 pid0 = 0
      · simp only [hz, ↓reduceIte, applyCells_cell_of_not_mem _ _ (hnotWr hz), hcell]
      · simp only [hz, ↓reduceIte, hcell]
    have hSync0 : ∀ c ph, (act = .syncBump c ph → ph % 2 = 0) ∧
        (act = .syncWait c ph → ph % 2 = 1 ∧ (ph / 2 + 1) ≤
          Counter.value (k6RawLaunchOf p w).initialCount s.trace (SyncCut.phaseObject c 1)) := by
      intro c ph
      exact ⟨fun hb => hc0.1 c ph (by rw [hget, hb]),
             fun hw => by
               have h1 := hc0.2.1 c ph (by rw [hget, hw])
               simpa using h1⟩
    obtain ⟨s2, rd, wr, e, d, pend', hrun1, hmat, hp2, hh2, hpcOth, hpc2Ne, hsl2, hmem2⟩ :=
      k6Exec_oneAct hdet.pendingNil hnoIF hP (hsegA r0 pid0) (hrdsGood r0 pid0)
        (fun kv hkv => (hwrsGood r0 pid0 kv hkv).2) ((hdet.slots r0 pid0).2 hdf).2 hdrop hgood
        hLoad0 hSync0 hWait0
    -- Build `idx1` and verify `K6DetState` at `s2`
    let idx1 : Fin 2 → Fin 2 → Nat := fun r pid => if r = r0 ∧ pid = pid0 then idx r0 pid0 + 1 else idx r pid
    have htakeSucc : (acts r0 pid0).take (idx r0 pid0 + 1) = (acts r0 pid0).take (idx r0 pid0) ++ [act] := by
      rw [List.take_add_one, hget]; simp
    have hpend'Eq : pend' = (k6SimThread init (wrs r0 pid0) Bool.true ((acts r0 pid0).take (idx r0 pid0 + 1))).2 := by
      rw [htakeSucc, k6SimThread, if_pos rfl, k6SimList_snoc]
      cases hact : act with
      | putLoad src =>
        rw [hact] at hgood
        obtain ⟨_, rfl⟩ := hmem2.1 src hact
        -- Show `(if idx = 0 then applyCells wrs s.mem else s.mem).cell src = (k6SimList ...).1.cell src`
        have hEq : (if idx r0 pid0 = 0 then (applyCells (wrs r0 pid0) s.mem).cell src else s.mem.cell src) =
            (k6SimList (applyCells (wrs r0 pid0) init, none) ((acts r0 pid0).take (idx r0 pid0))).1.cell src := by
          by_cases hz : idx r0 pid0 = 0
          · simp only [hz, ↓reduceIte, List.take_zero, k6SimList, List.foldl_nil]
            have hApp : ∀ (l : List (Addr × MemCell)) (σ1 σ2 : DistState),
                (∀ kv ∈ l, k6WriteOwner isDisp kv.1 = some (r0, pid0)) →
                (σ1.cell src = σ2.cell src) → (applyCells l σ1).cell src = (applyCells l σ2).cell src := by
              intro l; induction l with
              | nil => intro σ1 σ2 _ heq; exact heq
              | cons kv rest ihl =>
                intro σ1 σ2 hl heq
                refine ihl _ _ (fun x hx => hl x (List.mem_cons_of_mem _ hx)) ?_
                by_cases hq : src = kv.1
                · subst hq; simp
                · rw [DistState.cell_putCell_ne _ hq, DistState.cell_putCell_ne _ hq, heq]
            refine hApp (wrs r0 pid0) s.mem init (fun kv hkv => (hwrsGood r0 pid0 kv hkv).1) ?_
            rcases hgood.1 with hro | hown
            · simpa [hro] using hdet.memEq src
            · have := hdet.memEq src; simp only [hown, hz, Nat.lt_irrefl, decide_false, k6SimThread, Bool.false_eq_true, ↓reduceIte] at this
              exact this
          · simp only [hz, ↓reduceIte]
            have hpos : decide (0 < idx r0 pid0) = Bool.true := decide_eq_true (by omega)
            rcases hgood.1 with hro | hown
            · have h1 := hdet.memEq src; simp only [hro] at h1
              rw [h1, show (k6SimList (applyCells (wrs r0 pid0) init, none) ((acts r0 pid0).take (idx r0 pid0))).1.cell src =
                (k6SimThread init (wrs r0 pid0) Bool.true ((acts r0 pid0).take (idx r0 pid0))).1.cell src from rfl,
                k6SimThread_cell_readOnly (fun kv hkv => (hwrsGood r0 pid0 kv hkv).1) (hactsGood r0 pid0) hro]
            · have h1 := hdet.memEq src; simpa [hown, hpos, k6SimThread] using h1
        simp only [k6SimAct]
        by_cases hz : idx r0 pid0 = 0
        · simp only [hz, ↓reduceIte] at hEq ⊢; rw [hEq]
        · simp only [hz, ↓reduceIte] at hEq ⊢; rw [hEq]
      | putStore dst => obtain ⟨_, _, _, rfl⟩ := hmem2.2.1 dst hact; rfl
      | storeSig p0 v0 m0 => obtain ⟨_, rfl⟩ := hmem2.2.2.1 p0 v0 m0 hact; rfl
      | syncBump c ph => obtain ⟨_, rfl⟩ := hmem2.2.2.2.1 c ph hact; rfl
      | syncWait c ph => obtain ⟨_, rfl⟩ := hmem2.2.2.2.2.1 c ph hact; rfl
      | waitSig p0 v0 m0 => obtain ⟨_, rfl⟩ := hmem2.2.2.2.2.2 p0 v0 m0 hact; rfl
    have hnoInitNew : (∀ a t s0, Occurrence.issued (k6Thread r0.val pid0.val) ⟨k6Thread r0.val pid0.val, e, d⟩ ≠ .delivered a t s0) ∧
        (∀ a t, (Occurrence.issued (k6Thread r0.val pid0.val) ⟨k6Thread r0.val pid0.val, e, d⟩).event? ≠ some (a, .initiate t)) ∧
        (∀ b c, ((Occurrence.issued (k6Thread r0.val pid0.val) ⟨k6Thread r0.val pid0.val, e, d⟩).event? >>= fun ae => ae.2.bump?) = some b →
          b.counter = c → c.IsBarrier) := by
      refine ⟨fun _ _ _ h => (nomatch h), ?_, ?_⟩
      · intro a t heq
        cases hact : act <;> rw [hact] at hmat
        · rcases hmat with ⟨rfl, rfl⟩; simp [Occurrence.event?] at heq
        · rcases hmat with ⟨_, _, rfl, rfl⟩; simp [Occurrence.event?] at heq
        · rcases hmat with ⟨rfl, rfl⟩; unfold SyncCut.half at heq; split at heq <;> simp [Occurrence.event?] at heq
        · rcases hmat with ⟨rfl, rfl⟩; unfold SyncCut.half at heq; split at heq <;> simp [Occurrence.event?] at heq
        · rcases hmat with ⟨rfl, rfl⟩; simp [Occurrence.event?] at heq
        · rcases hmat with ⟨rfl, rfl⟩; simp [Occurrence.event?] at heq
      · intro b c hb hbc
        cases hact : act <;> rw [hact] at hmat
        · rcases hmat with ⟨rfl, rfl⟩; simp [Occurrence.event?, Event.bump?] at hb
        · rcases hmat with ⟨_, _, rfl, rfl⟩; simp [Occurrence.event?, Event.bump?] at hb
        · rcases hmat with ⟨rfl, rfl⟩; unfold SyncCut.half at hb; split at hb
          · simp [Occurrence.event?, Event.bump?] at hb; rw [← hbc, ← hb]; simp [SyncCut.phaseObject, Counter.IsBarrier]
          · simp [Occurrence.event?, Event.bump?] at hb
        · rcases hmat with ⟨rfl, rfl⟩; unfold SyncCut.half at hb; split at hb
          · simp [Occurrence.event?, Event.bump?] at hb; rw [← hbc, ← hb]; simp [SyncCut.phaseObject, Counter.IsBarrier]
          · simp [Occurrence.event?, Event.bump?] at hb
        · rcases hmat with ⟨rfl, rfl⟩; simp [Occurrence.event?, Event.bump?] at hb
        · rcases hmat with ⟨rfl, rfl⟩; simp [Occurrence.event?, Event.bump?] at hb
    have hdet2 : K6DetState isDisp p w P rds wrs acts init idx1 df s2 := by
      refine ⟨hp2, ?_, ?_, ?_, ?_⟩
      · intro o ho
        rw [hh2] at ho; simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at ho
        rcases ho with ho | rfl | rfl
        · exact hdet.noInit o ho
        · exact ⟨fun _ _ _ h => (nomatch h), fun _ _ h => (nomatch h)⟩
        · exact ⟨hnoInitNew.1, hnoInitNew.2.1⟩
      · intro a ha; rw [hpcOth a (ha r0 pid0)]; exact hdet.nonK6 a ha
      · intro r pid
        by_cases heq : r = r0 ∧ pid = pid0
        · rcases heq with ⟨rfl, rfl⟩
          refine ⟨fun ht => (by rw [hdf] at ht; cases ht), fun _ => ?_⟩
          simp only [idx1, and_self, ↓reduceIte, Nat.zero_lt_succ, decide_true]
          refine ⟨hpc2Ne, ?_⟩
          rw [← hpend'Eq]; exact hsl2
        · have hne : k6Thread r.val pid.val ≠ k6Thread r0.val pid0.val := by
            intro h; obtain ⟨h1, h2⟩ := k6Thread_inj h; exact heq ⟨Fin.ext h1, Fin.ext h2⟩
          simp only [idx1, if_neg heq, hpcOth _ hne]
          exact hdet.slots r pid
      · intro q
        -- First relate `m1 := if idx r0 pid0 = 0 then applyCells (wrs r0 pid0) s.mem else s.mem` to `k6SimThread`
        have hm1Eq : ∀ q', match k6WriteOwner isDisp q' with
            | none => (if idx r0 pid0 = 0 then applyCells (wrs r0 pid0) s.mem else s.mem).cell q' = init.cell q'
            | some (r, pid) =>
              (if idx r0 pid0 = 0 then applyCells (wrs r0 pid0) s.mem else s.mem).cell q' =
                (k6SimThread init (wrs r pid) (if r = r0 ∧ pid = pid0 then Bool.true else (0 < idx r pid))
                  ((acts r pid).take (idx r pid))).1.cell q' := by
          intro q'
          by_cases hz : idx r0 pid0 = 0
          · simp only [hz, ↓reduceIte]
            have hApp : ∀ (l : List (Addr × MemCell)) (σ1 σ2 : DistState),
                (∀ kv ∈ l, k6WriteOwner isDisp kv.1 = some (r0, pid0)) →
                ((k6WriteOwner isDisp q' = some (r0, pid0) → σ1.cell q' = σ2.cell q') →
                  (k6WriteOwner isDisp q' = some (r0, pid0) → (applyCells l σ1).cell q' = (applyCells l σ2).cell q')) ∧
                (k6WriteOwner isDisp q' ≠ some (r0, pid0) → (applyCells l σ1).cell q' = σ1.cell q') := by
              intro l; induction l with
              | nil => intro σ1 σ2 _; exact ⟨id, fun _ => rfl⟩
              | cons kv rest ihl =>
                intro σ1 σ2 hl
                have hkv := hl kv (List.mem_cons_self ..)
                have hrest := fun x hx => hl x (List.mem_cons_of_mem _ hx)
                constructor
                · intro hEq hown
                  apply (ihl (σ1.putCell kv.1 kv.2) (σ2.putCell kv.1 kv.2) hrest).1 _ hown
                  intro _; by_cases hqq : q' = kv.1
                  · subst hqq; simp
                  · rw [DistState.cell_putCell_ne _ hqq, DistState.cell_putCell_ne _ hqq, hEq hown]
                · intro hneq
                  rw [applyCells, (ihl (σ1.putCell kv.1 kv.2) σ2 hrest).2 hneq]
                  exact DistState.cell_putCell_ne _ (fun h => hneq (by rw [h]; exact hkv)) _
            have hA := hApp (wrs r0 pid0) s.mem init (fun kv hkv => (hwrsGood r0 pid0 kv hkv).1)
            cases hwo : k6WriteOwner isDisp q' with
            | none => rw [hA.2 (by rw [hwo]; intro h; cases h)]; simpa [hwo] using hdet.memEq q'
            | some rp =>
              rcases rp with ⟨r, pid⟩
              by_cases heq : r = r0 ∧ pid = pid0
              · rcases heq with ⟨rfl, rfl⟩
                simp only [and_self, ↓reduceIte, hz, List.take_zero, k6SimThread, k6SimList, List.foldl_nil]
                refine hA.1 (fun _ => ?_) hwo
                have := hdet.memEq q'; simp only [hwo, hz, Nat.lt_irrefl, decide_false, k6SimThread, Bool.false_eq_true, ↓reduceIte] at this
                exact this
              · simp only [if_neg heq]
                rw [hA.2 (by rw [hwo]; intro h; injection h with h'; injection h' with h1 h2; exact heq ⟨h1, h2⟩)]
                simpa [hwo] using hdet.memEq q'
          · simp only [hz, ↓reduceIte]
            have hpos : decide (0 < idx r0 pid0) = Bool.true := decide_eq_true (by omega)
            cases hwo : k6WriteOwner isDisp q' with
            | none => simpa [hwo] using hdet.memEq q'
            | some rp =>
              rcases rp with ⟨r, pid⟩
              by_cases heq : r = r0 ∧ pid = pid0
              · rcases heq with ⟨rfl, rfl⟩; simpa [hwo, hpos] using hdet.memEq q'
              · simpa [hwo, if_neg heq] using hdet.memEq q'
        cases hact : act with
        | putLoad src =>
          obtain ⟨hm2, _⟩ := hmem2.1 src hact; rw [hm2]
          cases hwo : k6WriteOwner isDisp q with
          | none => simpa [hwo] using hm1Eq q
          | some rp =>
            rcases rp with ⟨r, pid⟩
            by_cases heq : r = r0 ∧ pid = pid0
            · rcases heq with ⟨rfl, rfl⟩
              simp only [idx1, and_self, ↓reduceIte, Nat.zero_lt_succ, decide_true, htakeSucc, k6SimThread, k6SimList_snoc, hact, k6SimAct]
              simpa [hwo, k6SimThread] using hm1Eq q
            · simp only [idx1, if_neg heq]; simpa [hwo, if_neg heq] using hm1Eq q
        | putStore dst =>
          rw [hact] at hgood; obtain ⟨cell, hpcEq, hm2, _⟩ := hmem2.2.1 dst hact; rw [hm2]
          by_cases hqd : q = dst
          · subst hqd
            simp only [hgood.1, idx1, and_self, ↓reduceIte, Nat.zero_lt_succ, decide_true, htakeSucc,
              k6SimThread, k6SimList_snoc, hact, k6SimAct, w.read_same, DistState.cell_putCell]
            have hpendPrev : (k6SimList (applyCells (wrs r0 pid0) init, none) ((acts r0 pid0).take (idx r0 pid0))).2 = some cell := by
              by_cases hz : idx r0 pid0 = 0
              · simp [hz, k6SimThread] at hpcEq
              · have hpos : decide (0 < idx r0 pid0) = Bool.true := decide_eq_true (by omega)
                simpa [hpos, k6SimThread] using hpcEq
            rw [hpendPrev]; rfl
          · rw [w.read_other _ _ _ _ hqd]
            cases hwo : k6WriteOwner isDisp q with
            | none => simpa [hwo] using hm1Eq q
            | some rp =>
              rcases rp with ⟨r, pid⟩
              by_cases heq : r = r0 ∧ pid = pid0
              · rcases heq with ⟨rfl, rfl⟩
                simp only [idx1, and_self, ↓reduceIte, Nat.zero_lt_succ, decide_true, htakeSucc,
                  k6SimThread, k6SimList_snoc, hact, k6SimAct, DistState.cell_putCell_ne _ hqd]
                simpa [hwo, k6SimThread] using hm1Eq q
              · simp only [idx1, if_neg heq]; simpa [hwo, if_neg heq] using hm1Eq q
        | storeSig sigP val sm =>
          rw [hact] at hgood; obtain ⟨hm2, _⟩ := hmem2.2.2.1 sigP val sm hact; rw [hm2]
          by_cases hqd : q = sigP
          · subst hqd
            simp only [hgood.2.2.1, idx1, and_self, ↓reduceIte, Nat.zero_lt_succ, decide_true, htakeSucc,
              k6SimThread, k6SimList_snoc, hact, k6SimAct, w.read_same, DistState.cell_putCell]
          · rw [w.read_other _ _ _ _ hqd]
            cases hwo : k6WriteOwner isDisp q with
            | none => simpa [hwo] using hm1Eq q
            | some rp =>
              rcases rp with ⟨r, pid⟩
              by_cases heq : r = r0 ∧ pid = pid0
              · rcases heq with ⟨rfl, rfl⟩
                simp only [idx1, and_self, ↓reduceIte, Nat.zero_lt_succ, decide_true, htakeSucc,
                  k6SimThread, k6SimList_snoc, hact, k6SimAct, DistState.cell_putCell_ne _ hqd]
                simpa [hwo, k6SimThread] using hm1Eq q
              · simp only [idx1, if_neg heq]; simpa [hwo, if_neg heq] using hm1Eq q
        | syncBump c ph =>
          obtain ⟨hm2, _⟩ := hmem2.2.2.2.1 c ph hact; rw [hm2]
          cases hwo : k6WriteOwner isDisp q with
          | none => simpa [hwo] using hm1Eq q
          | some rp =>
            rcases rp with ⟨r, pid⟩
            by_cases heq : r = r0 ∧ pid = pid0
            · rcases heq with ⟨rfl, rfl⟩
              simp only [idx1, and_self, ↓reduceIte, Nat.zero_lt_succ, decide_true, htakeSucc, k6SimThread, k6SimList_snoc, hact, k6SimAct]
              simpa [hwo, k6SimThread] using hm1Eq q
            · simp only [idx1, if_neg heq]; simpa [hwo, if_neg heq] using hm1Eq q
        | syncWait c ph =>
          obtain ⟨hm2, _⟩ := hmem2.2.2.2.2.1 c ph hact; rw [hm2]
          cases hwo : k6WriteOwner isDisp q with
          | none => simpa [hwo] using hm1Eq q
          | some rp =>
            rcases rp with ⟨r, pid⟩
            by_cases heq : r = r0 ∧ pid = pid0
            · rcases heq with ⟨rfl, rfl⟩
              simp only [idx1, and_self, ↓reduceIte, Nat.zero_lt_succ, decide_true, htakeSucc, k6SimThread, k6SimList_snoc, hact, k6SimAct]
              simpa [hwo, k6SimThread] using hm1Eq q
            · simp only [idx1, if_neg heq]; simpa [hwo, if_neg heq] using hm1Eq q
        | waitSig sigP val wm =>
          obtain ⟨hm2, _⟩ := hmem2.2.2.2.2.2 sigP val wm hact; rw [hm2]
          cases hwo : k6WriteOwner isDisp q with
          | none => simpa [hwo] using hm1Eq q
          | some rp =>
            rcases rp with ⟨r, pid⟩
            by_cases heq : r = r0 ∧ pid = pid0
            · rcases heq with ⟨rfl, rfl⟩
              simp only [idx1, and_self, ↓reduceIte, Nat.zero_lt_succ, decide_true, htakeSucc, k6SimThread, k6SimList_snoc, hact, k6SimAct]
              simpa [hwo, k6SimThread] using hm1Eq q
            · simp only [idx1, if_neg heq]; simpa [hwo, if_neg heq] using hm1Eq q
    -- Track `Counter.value` delta across the single action `act`
    have hcntDelta : ∀ c, Counter.value (k6RawLaunchOf p w).initialCount s2.trace (SyncCut.phaseObject c 1) =
        Counter.value (k6RawLaunchOf p w).initialCount s.trace (SyncCut.phaseObject c 1) +
        (if (match act with | .syncBump c' _ => c' == c | _ => Bool.false) then 1 else 0) := by
      intro c
      have htr2 : s2.trace = s.trace ++ [(k6Thread r0.val pid0.val, e)] := by
        simp [Machine.trace, hh2, Occurrence.event?]
      rw [htr2, counter_value_append_event]
      cases hact : act with
      | syncBump c' ph =>
        rw [hact] at hmat
        rcases hmat with ⟨rfl, rfl⟩
        have heven := hc0.1 c' ph (by rw [hget, hact])
        have hevEq : SyncCut.half c' 1 ph = .bump ⟨SyncCut.phaseObject c' 1, .add, 1, .atomic .cta .release⟩ := by
          simp [SyncCut.half, heven]
        rw [hevEq]
        simp only [Event.bump?, SignalOp.apply, SyncCut.phaseObject, Counter.phase.injEq, and_true]
        by_cases hcc : c' = c <;> simp [hcc]
      | syncWait c' ph =>
        rw [hact] at hmat
        rcases hmat with ⟨rfl, rfl⟩
        have hodd := (hc0.2.1 c' ph (by rw [hget, hact])).1
        have hevEq : SyncCut.half c' 1 ph = .wait (SyncCut.phaseObject c' 1) .ge ((ph / 2 + 1) * 1) (.atomic .cta .acquire) := by
          simp [SyncCut.half, hodd]
        rw [hevEq]; simp [Event.bump?]
      | putLoad _ => rw [hact] at hmat; rcases hmat with ⟨rfl, rfl⟩; simp [Event.bump?]
      | putStore _ => rw [hact] at hmat; rcases hmat with ⟨_, _, rfl, rfl⟩; simp [Event.bump?]
      | storeSig _ _ _ => rw [hact] at hmat; rcases hmat with ⟨rfl, rfl⟩; simp [Event.bump?]
      | waitSig _ _ _ => rw [hact] at hmat; rcases hmat with ⟨rfl, rfl⟩; simp [Event.bump?]
    -- Invoke IH for remaining `m` steps from `s2`
    have hcondRest : ∀ k, idx1 r0 pid0 ≤ k → k < idx1 r0 pid0 + m →
        (∀ c ph, (acts r0 pid0)[k]? = some (.syncBump c ph) → ph % 2 = 0) ∧
        (∀ c ph, (acts r0 pid0)[k]? = some (.syncWait c ph) →
          ph % 2 = 1 ∧ (ph / 2 + 1) ≤
            Counter.value (k6RawLaunchOf p w).initialCount s2.trace (SyncCut.phaseObject c 1) +
            (((acts r0 pid0).drop (idx1 r0 pid0)).take (k - idx1 r0 pid0)).countP
              (fun x => match x with | .syncBump c' _ => c' == c | _ => Bool.false)) ∧
        (∀ sigP val wm, (acts r0 pid0)[k]? = some (.waitSig sigP val wm) →
          s2.mem.cell sigP = .of .nat val ∧
          (∀ j, idx1 r0 pid0 ≤ j → j < k →
            (∀ d, (acts r0 pid0)[j]? = some (.putStore d) → d ≠ sigP) ∧
            (∀ d v m', (acts r0 pid0)[j]? = some (.storeSig d v m') → d ≠ sigP)) ∧
          (idx1 r0 pid0 = 0 → sigP ∉ (wrs r0 pid0).map Prod.fst)) := by
      intro k hk1 hk2
      simp only [idx1, and_self, ↓reduceIte] at hk1 hk2 ⊢
      have hck := hcond k (by omega) (by omega)
      refine ⟨hck.1, fun c ph hcw => ?_, fun sigP val wm hws => ?_⟩
      · obtain ⟨hodd, hge⟩ := hck.2.1 c ph hcw
        refine ⟨hodd, ?_⟩
        rw [hcntDelta c]
        have htk : ((acts r0 pid0).drop (idx r0 pid0)).take (k - idx r0 pid0) =
            act :: ((acts r0 pid0).drop (idx r0 pid0 + 1)).take (k - (idx r0 pid0 + 1)) := by
          rw [hdrop, show k - idx r0 pid0 = (k - (idx r0 pid0 + 1)) + 1 by omega, List.take_succ_cons]
        rw [htk, List.countP_cons] at hge
        omega
      · obtain ⟨hcell, hnoWr, hnotInit⟩ := hck.2.2 sigP val wm hws
        have hnoAct := hnoWr (idx r0 pid0) le_rfl (by omega)
        have hm1Cell : (if idx r0 pid0 = 0 then applyCells (wrs r0 pid0) s.mem else s.mem).cell sigP = .of .nat val := by
          by_cases hz : idx r0 pid0 = 0
          · simp only [hz, ↓reduceIte, applyCells_cell_of_not_mem _ _ (hnotInit hz), hcell]
          · simp only [hz, ↓reduceIte, hcell]
        have hs2Cell : s2.mem.cell sigP = .of .nat val := by
          cases hact : act with
          | putLoad src => rw [(hmem2.1 src hact).1]; exact hm1Cell
          | putStore d =>
            obtain ⟨_, _, hm2, _⟩ := hmem2.2.1 d hact; rw [hm2]
            rw [w.read_other _ _ _ _ (hnoAct.1 d (by rw [hget, hact])).symm]; exact hm1Cell
          | storeSig d v m' =>
            rw [(hmem2.2.2.1 d v m' hact).1]
            rw [w.read_other _ _ _ _ (hnoAct.2 d v m' (by rw [hget, hact])).symm]; exact hm1Cell
          | syncBump c ph => rw [(hmem2.2.2.2.1 c ph hact).1]; exact hm1Cell
          | syncWait c ph => rw [(hmem2.2.2.2.2.1 c ph hact).1]; exact hm1Cell
          | waitSig p0 v0 m0 => rw [(hmem2.2.2.2.2.2 p0 v0 m0 hact).1]; exact hm1Cell
        exact ⟨hs2Cell, fun j hj1 hj2 => hnoWr j (by omega) hj2, fun hz => by omega⟩
    obtain ⟨schedRest, s', hrunRest, hdet', hcnt', tailRest, hhist', htailNil0, htailProp, hlast'⟩ :=
      ih idx1 df s2 hdet2 hdf (by simp only [idx1, and_self, ↓reduceIte]; omega) hcondRest
    refine ⟨[.agent (k6Thread r0.val pid0.val), .agent (k6Thread r0.val pid0.val)] ++ schedRest, s',
      run_append hrun1 hrunRest, ?_, ?_, ?_⟩
    · have heqIdx : (fun r pid => if r = r0 ∧ pid = pid0 then idx1 r0 pid0 + m else idx1 r pid) =
          (fun r pid => if r = r0 ∧ pid = pid0 then idx r0 pid0 + (m + 1) else idx r pid) := by
        funext r pid; by_cases h : r = r0 ∧ pid = pid0
        · rcases h with ⟨rfl, rfl⟩; simp only [idx1, and_self, ↓reduceIte]; omega
        · simp [idx1, h]
      rwa [heqIdx] at hdet'
    · intro c
      have h1 := hcnt' c
      simp only [idx1, and_self, ↓reduceIte] at h1
      rw [h1, hcntDelta c, hdrop, List.take_succ_cons, List.countP_cons]
      omega
    · refine ⟨[.segment (k6Thread r0.val pid0.val) rd wr,
        .issued (k6Thread r0.val pid0.val) ⟨k6Thread r0.val pid0.val, e, d⟩] ++ tailRest,
        by rw [hhist', hh2, List.append_assoc], fun h => by omega, ?_, ?_⟩
      · intro o ho
        simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at ho
        rcases ho with (rfl | rfl) | hm
        · exact ⟨rfl, rfl, fun _ _ _ h => (by cases h), fun _ _ h => (by cases h),
            fun _ _ h => (by simp [Occurrence.event?] at h), fun _ h => (by simp [Occurrence.event?] at h)⟩
        · refine ⟨rfl, rfl, hnoInitNew.1, hnoInitNew.2.1, hnoInitNew.2.2, fun ev hev => ?_⟩
          simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hev
          exact ⟨idx r0 pid0, le_rfl, by omega, act, d, _, hget, hev.2 ▸ hmat⟩
        · obtain ⟨h1, h2, h3, h4, h5, h6⟩ := htailProp o hm
          refine ⟨h1, h2, h3, h4, h5, fun ev hev => ?_⟩
          obtain ⟨k, hk1, hk2, act', d', p0', hg', hm'⟩ := h6 ev hev
          simp only [idx1, and_self, ↓reduceIte] at hk1 hk2
          exact ⟨k, by omega, by omega, act', d', p0', hg', hm'⟩
      · intro _
        cases m with
        | zero =>
          have htNil : tailRest = [] := htailNil0 rfl
          have hhEq : s'.history = s.history ++
              [.segment (k6Thread r0.val pid0.val) rd wr,
               .issued (k6Thread r0.val pid0.val) ⟨k6Thread r0.val pid0.val, e, d⟩] := by
            rw [hhist', htNil, List.append_nil, hh2]
          refine ⟨act, e, d, _, by simpa using hget, hmat, ?_⟩
          rw [hhEq]
          simp
        | succ m' =>
          have hlast := hlast' (Nat.succ_pos m')
          simp only [idx1, and_self, ↓reduceIte] at hlast
          simpa [show idx r0 pid0 + 1 + (m' + 1) - 1 = idx r0 pid0 + (m' + 1 + 1) - 1 by omega] using hlast

/-- Finish a thread `(r0, pid0)` whose `idx r0 pid0 = (acts r0 pid0).length` via its final empty segment. -/
private theorem k6Det_finish_thread {isDisp p w P rds wrs acts init idx df s}
    (hsegA : ∀ pc, (((k6RawLaunchOf p w).program (k6Thread r0.val pid0.val)).segment pc).agent = k6Thread r0.val pid0.val)
    (hdet : K6DetState isDisp p w P rds wrs acts init idx df s)
    (hdf : df r0 pid0 = Bool.false)
    (hlen : idx r0 pid0 = (acts r0 pid0).length)
    (hpos : 0 < (acts r0 pid0).length) :
    ∃ s', step (k6RawLaunchOf p w) s (.agent (k6Thread r0.val pid0.val)) s' ∧
      K6DetState isDisp p w P rds wrs acts init idx
        (fun r pid => if r = r0 ∧ pid = pid0 then Bool.true else df r pid) s' ∧
      (∀ c, Counter.value (k6RawLaunchOf p w).initialCount s'.trace (SyncCut.phaseObject c 1) =
        Counter.value (k6RawLaunchOf p w).initialCount s.trace (SyncCut.phaseObject c 1)) := by
  obtain ⟨hnotNone, hsl⟩ := (hdet.slots r0 pid0).2 hdf
  generalize hpc0 : s.pc (k6Thread r0.val pid0.val) = opt at hsl
  generalize hp0 : (k6SimThread init (wrs r0 pid0) (decide (0 < idx r0 pid0)) ((acts r0 pid0).take (idx r0 pid0))).2 = p0 at hsl
  generalize hi0 : idx r0 pid0 = i0 at hsl
  cases hsl with
  | initReady _ => omega
  | done => exact absurd hpc0 hnotNone
  | ready _ _ hf =>
    rw [← hi0] at hf
    rename_i pc _ _
    have hdropNil : (acts r0 pid0).drop (idx r0 pid0) = [] := by rw [hlen, List.drop_length]
    generalize hsc : (acts r0 pid0).drop (idx r0 pid0) = sc0 at hf
    rw [hdropNil] at hsc
    cases hf with
    | stepNonLoad _ _ _ _ => cases hsc
    | stepLoad _ _ => cases hsc
    | finish hseg =>
      obtain ⟨hrun, hrds, hwrs, hnxt⟩ := hseg s.mem
      have hst : step (k6RawLaunchOf p w) s (.agent (k6Thread r0.val pid0.val)) _ :=
        .segment hpc0 rfl (hsegA _) (fun q hq => by simp [hrds, hwrs] at hq) hrun
      refine ⟨_, hst, ?_, fun c => by simp [Machine.trace, Occurrence.event?]⟩
      refine ⟨hdet.pendingNil, ?_, ?_, ?_, hdet.memEq⟩
      · intro o ho; simp only [List.mem_append, List.mem_singleton] at ho
        rcases ho with ho | rfl
        · exact hdet.noInit o ho
        · exact ⟨fun _ _ _ h => (nomatch h), fun _ _ h => (nomatch h)⟩
      · intro a ha
        dsimp only
        rw [Function.update_of_ne (ha r0 pid0)]
        exact hdet.nonK6 a ha
      · intro r pid
        by_cases heq : r = r0 ∧ pid = pid0
        · rcases heq with ⟨rfl, rfl⟩
          simp only [Function.update_self, hnxt, Next.cursor, and_self, ↓reduceIte]
          exact ⟨fun _ => ⟨trivial, hlen⟩, fun h => by cases h⟩
        · have hne : k6Thread r.val pid.val ≠ k6Thread r0.val pid0.val := by
            intro h; obtain ⟨h1, h2⟩ := k6Thread_inj h; exact heq ⟨Fin.ext h1, Fin.ext h2⟩
          simp only [Function.update_of_ne hne, if_neg heq]
          exact hdet.slots r pid

/-! ### 4E. Concrete Instances, Raw & Wrapped Positive Theorems, Round-Trip, Witness, Negative Controls -/

private theorem k6_lowerSt_sys (r pid : Fin 2) :
    Mem.lower .tileScale71e7145 .st "sys" "release" (MemCut.args (k6Thread r.val pid.val) (sigAddr pid.val r.val)) =
      some (.lanes [[.access .store (sigAddr pid.val r.val) (.atomic .sys .release)]]) := by
  fin_cases r <;> fin_cases pid <;> rfl

private theorem k6_lowerWt_sys (r pid : Fin 2) :
    Comm.lowerWait .eq "sys" "acquire" { MemCut.args (k6Thread r.val pid.val) (sigAddr r.val pid.val) with value := 2 } =
      some (.events [.wait (.word (sigAddr r.val pid.val)) .eq 2 (.atomic .sys .acquire)]) := by
  fin_cases r <;> fin_cases pid <;> rfl

private theorem k6_lowerSt_gpu (r pid : Fin 2) :
    Mem.lower .tileScale71e7145 .st "gpu" "release" (MemCut.args (k6Thread r.val pid.val) (sigAddr pid.val r.val)) =
      some (.lanes [[.access .store (sigAddr pid.val r.val) (.atomic .gpu .release)]]) := by
  fin_cases r <;> fin_cases pid <;> rfl

private theorem k6_lowerWt_gpu (r pid : Fin 2) :
    Comm.lowerWait .eq "gpu" "acquire" { MemCut.args (k6Thread r.val pid.val) (sigAddr r.val pid.val) with value := 2 } =
      some (.events [.wait (.word (sigAddr r.val pid.val)) .eq 2 (.atomic .gpu .acquire)]) := by
  fin_cases r <;> fin_cases pid <;> rfl

private theorem k6_lowerWt_vol (r pid : Fin 2) :
    Comm.lowerWait .eq "sys" "volatile" { MemCut.args (k6Thread r.val pid.val) (sigAddr r.val pid.val) with value := 2 } =
      some (.events [.wait (.word (sigAddr r.val pid.val)) .eq 2 .plain]) := by
  fin_cases r <;> fin_cases pid <;> rfl

private theorem k6Raw_segAgent {p : Program} {w : CellWrites} {argsVal : Nat → Nat → ScaleArgs}
    (hargs : ∀ r pid : Fin 2, k6ArgsOf p r.val pid.val = .ok (argsVal r.val pid.val))
    (hagent : ∀ r pid : Nat, (argsVal r pid).threadAgent = k6Thread r pid)
    (r pid : Fin 2) (pc : Except String Scale.Cursor) :
    (((k6RawLaunchOf p w).program (k6Thread r.val pid.val)).segment pc).agent = k6Thread r.val pid.val := by
  have hth : k6ThreadsOf p (k6Thread r.val pid.val) = some (argsVal r.val pid.val) := by
    simp only [k6ThreadsOf, k6Thread, k6Cta, r.isLt, pid.isLt, and_self, ↓reduceIte,
      hargs r pid, Except.toOption]
  dsimp only [k6RawLaunchOf, Unroll.threadLaunchWithPutBlock, Unroll.threadLaunchWith]
  rw [hth]; dsimp only
  rw [if_pos (hagent r.val pid.val).symm]
  cases pc with
  | error _ => exact hagent r.val pid.val
  | ok _ => exact hagent r.val pid.val

private theorem k6DispSpec_ok (w : CellWrites) (init : DistState)
    (hMeta : K6DispatchMeta init) (hIn : K6DispatchInputs init) (hFresh : K6FreshSignals init) :
    K6LaunchSpec Bool.true k6DispatchSpec w K6DispatchMeta
      (fun r => k6DispInitReads r.val) (fun r pid => k6DispInitWrites r.val pid.val)
      (fun r pid => k6DispActs (.atomic .sys .release) (.atomic .sys .acquire) r.val pid.val) init where
  initMeta := hMeta
  metaFromReadOnly σ hro := fun r k => by
    rw [hro _ (k6WriteOwner_cumsum Bool.true r.val k.val)]; exact hMeta r k
  initFollows r pid := k6_disp_initFollows k6ArgsOf_disp_eq k6Body_uniform_disp k6Body_eq_disp
    k6Disp_unrollStart_eq_std k6_lowerSt_sys k6_lowerWt_sys r pid
  rdsGood r pid q hq := by
    rcases hq with ⟨k, rfl⟩
    exact ⟨k6WriteOwner_cumsum Bool.true r.val k.val, bufReg_ne (s₁ := "send_splits_cumsum") (s₂ := "signal"),
      ⟨trivial, Or.inl rfl⟩⟩
  wrsGood r pid kv hkv := by
    simp only [k6DispInitWrites, List.mem_cons, List.not_mem_nil, or_false] at hkv
    rcases hkv with rfl | rfl | rfl | rfl
    · exact ⟨k6WriteOwner_splitsSrc_disp r pid 0, bufReg_ne (s₁ := "splits_src") (s₂ := "signal"), ⟨trivial, Or.inl rfl⟩⟩
    · exact ⟨k6WriteOwner_splitsSrc_disp r pid 1, bufReg_ne (s₁ := "splits_src") (s₂ := "signal"), ⟨trivial, Or.inl rfl⟩⟩
    · exact ⟨k6WriteOwner_splitsSrc_disp r pid 2, bufReg_ne (s₁ := "splits_src") (s₂ := "signal"), ⟨trivial, Or.inl rfl⟩⟩
    · exact ⟨k6WriteOwner_splitsSrc_disp r pid 3, bufReg_ne (s₁ := "splits_src") (s₂ := "signal"), ⟨trivial, Or.inl rfl⟩⟩
  actsGood r pid := k6ActGood_disp (.atomic .sys .release) (.atomic .sys .acquire) r pid
  actsSysModes r pid act hact := by
    simp only [k6DispActs, List.mem_append, List.mem_flatMap, List.mem_range, mem_k6CopyActs,
      mem_k6SyncActs, mem_k6ExitActs] at hact
    rcases hact with ((((⟨_, _, _, _, rfl | rfl⟩ | (rfl | rfl)) | ⟨_, _, _, _, rfl | rfl⟩) | ⟨_, _, rfl | rfl⟩) |
        (rfl | rfl | rfl | rfl | rfl | rfl)) <;>
      exact ⟨fun _ _ _ h => by cases h <;> rfl, fun _ _ _ h => by cases h <;> rfl⟩
  loadScalarOk r pid := (k6Sim_disp_props init hIn hFresh (.atomic .sys .release) (.atomic .sys .acquire) r pid).1
  sigNatOk r pid := (k6Sim_disp_props init hIn hFresh (.atomic .sys .release) (.atomic .sys .acquire) r pid).2.1
  freshSig := hFresh
  segAgent := k6Raw_segAgent k6ArgsOf_disp_eq k6DispArgsVal_agent

private theorem k6CombSpec_ok (w : CellWrites) (init : DistState)
    (hMeta : K6CombineMeta init) (hIn : K6CombineInputs init) (hFresh : K6FreshSignals init) :
    K6LaunchSpec Bool.false k6CombineSpec w K6CombineMeta
      (fun r => k6CombInitReads r.val) (fun _ _ => [])
      (fun r pid => k6CombActs (.atomic .sys .release) (.atomic .sys .acquire) r.val pid.val) init where
  initMeta := hMeta
  metaFromReadOnly σ hro := ⟨fun r k => by
      rw [hro _ (k6WriteOwner_cumsum Bool.false r.val k.val)]; exact hMeta.1 r k,
    fun r pid => by
      rw [hro _ (k6WriteOwner_recvOff Bool.false r.val pid.val)]; exact hMeta.2 r pid⟩
  initFollows r pid := k6_comb_initFollows w r pid
  rdsGood r pid q hq := by
    rcases hq with ⟨k, rfl⟩ | ⟨j, rfl⟩
    · exact ⟨k6WriteOwner_cumsum Bool.false r.val k.val, bufReg_ne (s₁ := "send_splits_cumsum") (s₂ := "signal"), ⟨trivial, Or.inl rfl⟩⟩
    · exact ⟨k6WriteOwner_recvOff Bool.false r.val j.val, bufReg_ne (s₁ := "recv_offset") (s₂ := "signal"), ⟨trivial, Or.inl rfl⟩⟩
  wrsGood _ _ _ h := by cases h
  actsGood r pid := k6ActGood_comb (.atomic .sys .release) (.atomic .sys .acquire) r pid
  actsSysModes r pid act hact := by
    simp only [k6CombActs, List.mem_append, List.mem_flatMap, List.mem_range, mem_k6CopyActs,
      mem_k6SyncActs, mem_k6ExitActs] at hact
    rcases hact with (((⟨_, _, _, _, rfl | rfl⟩ | (rfl | rfl)) | ⟨_, _, _, _, rfl | rfl⟩) |
        (rfl | rfl | rfl | rfl | rfl | rfl)) <;>
      exact ⟨fun _ _ _ h => by cases h <;> rfl, fun _ _ _ h => by cases h <;> rfl⟩
  loadScalarOk r pid := (k6Sim_comb_props init hIn hFresh (.atomic .sys .release) (.atomic .sys .acquire) r pid).1
  sigNatOk r pid := (k6Sim_comb_props init hIn hFresh (.atomic .sys .release) (.atomic .sys .acquire) r pid).2.1
  freshSig := hFresh
  segAgent := k6Raw_segAgent k6ArgsOf_comb_eq k6CombArgsVal_agent

/-- Shared completing-schedule builder for any `K6LaunchSpec` whose 4 threads end with
`[.storeSig (sigAddr pid r) 2 sm, .waitSig (sigAddr r pid) 2 wm, syncBump 4, syncWait 5]`. -/
private theorem k6_raw_completes_of_spec {isDisp p w P rds wrs acts init}
    (spec : K6LaunchSpec isDisp p w P rds wrs acts init)
    (hbeforeLen : ∀ r pid : Fin 2, 3 < (acts r pid).length)
    (hpreCond : ∀ r pid : Fin 2, ∀ k, k < (acts r pid).length - 3 →
      (∀ c ph, (acts r pid)[k]? = some (.syncBump c ph) → ph % 2 = 0) ∧
      (∀ c ph, (acts r pid)[k]? = some (.syncWait c ph) →
        ph % 2 = 1 ∧ (ph / 2 + 1) ≤
          ((acts r pid).take k).countP (fun x => match x with | .syncBump c' _ => c' == c | _ => Bool.false)) ∧
      (∀ sigP val wm, (acts r pid)[k]? ≠ some (.waitSig sigP val wm)))
    (hpreSig : ∀ r pid : Fin 2,
      (k6SimThread init (wrs r pid) Bool.true ((acts r pid).take ((acts r pid).length - 3))).1.cell (sigAddr pid.val r.val) = .of .nat 2)
    (hpreBumps : ∀ r pid : Fin 2,
      ((acts r pid).take ((acts r pid).length - 3)).countP
        (fun x => match x with | .syncBump c' _ => c' == k6Cta r.val pid.val | _ => Bool.false) = 2)
    (hsufEq : ∀ r pid : Fin 2,
      (acts r pid).drop ((acts r pid).length - 3) =
        [.waitSig (sigAddr r.val pid.val) 2 (.atomic .sys .acquire),
         .syncBump (k6Cta r.val pid.val) 4,
         .syncWait (k6Cta r.val pid.val) 5]) :
    Completes (k6RawLaunchOf p w) init := by
  have hinitDet : K6DetState isDisp p w P rds wrs acts init (fun _ _ => 0) (fun _ _ => Bool.false)
      ((k6RawLaunchOf p w).initial init) := by
    refine ⟨rfl, fun o ho => by simp [Launch.initial] at ho,
      fun a ha => by simp [Launch.initial, k6Raw_start_eq_none_of_not_thread ha],
      fun r pid => ⟨fun h => (nomatch h), fun _ => ?_⟩, fun q => ?_⟩
    · obtain ⟨c0, hst, hif⟩ := spec.initFollows r pid
      simp only [Launch.initial, hst, Option.map_some]
      exact ⟨by simp, .initReady hif⟩
    · cases k6WriteOwner isDisp q <;> rfl
  -- Phase 1: run each thread `(r, pid)` through `(acts r pid).length - 3` (ending right after `storeSig`)
  let nPre (r pid : Fin 2) : Nat := (acts r pid).length - 3
  have hrunPre : ∀ (r0 pid0 : Fin 2) (idx : Fin 2 → Fin 2 → Nat) (df : Fin 2 → Fin 2 → Bool)
      (s : Config (Except String Scale.Cursor)),
      K6DetState isDisp p w P rds wrs acts init idx df s →
      idx r0 pid0 = 0 → df r0 pid0 = Bool.false →
      Counter.value (k6RawLaunchOf p w).initialCount s.trace (SyncCut.phaseObject (k6Cta r0.val pid0.val) 1) = 0 →
      ∃ sched s', Run (k6RawLaunchOf p w) s sched s' ∧
        K6DetState isDisp p w P rds wrs acts init
          (fun r pid => if r = r0 ∧ pid = pid0 then nPre r0 pid0 else idx r pid) df s' ∧
        Counter.value (k6RawLaunchOf p w).initialCount s'.trace (SyncCut.phaseObject (k6Cta r0.val pid0.val) 1) = 2 ∧
        (∀ r pid : Fin 2, (r, pid) ≠ (r0, pid0) →
          Counter.value (k6RawLaunchOf p w).initialCount s'.trace (SyncCut.phaseObject (k6Cta r.val pid.val) 1) =
          Counter.value (k6RawLaunchOf p w).initialCount s.trace (SyncCut.phaseObject (k6Cta r.val pid.val) 1)) := by
    intro r0 pid0 idx df s hdet hidx0 hdf0 hcnt0
    obtain ⟨sched, s', hrun, hdet', hcnt', -⟩ :=
      k6Det_run_steps spec.metaFromReadOnly (fun r pid q hq => (spec.rdsGood r pid q hq).2.2)
        (fun r pid kv hkv => ⟨(spec.wrsGood r pid kv hkv).1, (spec.wrsGood r pid kv hkv).2.2⟩)
        spec.actsGood spec.loadScalarOk spec.segAgent r0 pid0 (nPre r0 pid0) idx df s hdet hdf0
        (by rw [hidx0]; dsimp only [nPre]; have := hbeforeLen r0 pid0; omega) (by
          intro k hk1 hk2
          rw [hidx0] at hk1 hk2 ⊢
          have hc := hpreCond r0 pid0 k (by dsimp only [nPre] at hk2; omega)
          refine ⟨hc.1, fun c ph hcw => ?_, fun sigP val wm hws => absurd hws (hc.2.2 sigP val wm)⟩
          have hg := spec.actsGood r0 pid0 _ (List.mem_of_getElem? hcw)
          rw [show c = k6Cta r0.val pid0.val from hg] at hcw ⊢
          obtain ⟨hodd, hge⟩ := hc.2.1 _ ph hcw
          refine ⟨hodd, ?_⟩
          simpa [hcnt0] using hge)
    refine ⟨sched, s', hrun, by simpa [hidx0] using hdet', ?_, ?_⟩
    · have h1 := hcnt' (k6Cta r0.val pid0.val)
      simpa [hidx0, hcnt0, nPre, hpreBumps r0 pid0] using h1
    · intro r pid hne
      have h1 := hcnt' (k6Cta r.val pid.val)
      have hzero : ((acts r0 pid0).take (nPre r0 pid0)).countP
          (fun x => match x with | .syncBump c' _ => c' == k6Cta r.val pid.val | _ => Bool.false) = 0 := by
        rw [List.countP_eq_zero]
        intro x hx
        cases x with
        | syncBump c' _ =>
          have hg := spec.actsGood r0 pid0 _ (List.mem_of_mem_take hx)
          change c' = k6Cta r0.val pid0.val at hg
          subst hg
          simp only [beq_iff_eq, k6Cta, Cta.mk.injEq, List.cons.injEq, and_true]
          intro ⟨h1, h2⟩; exact hne (Prod.ext (Fin.ext h1.symm) (Fin.ext h2.symm))
        | _ => simp
      simpa [hidx0, hzero] using h1
  have hcntInit : ∀ r pid : Fin 2,
      Counter.value (k6RawLaunchOf p w).initialCount ((k6RawLaunchOf p w).initial init).trace
        (SyncCut.phaseObject (k6Cta r.val pid.val) 1) = 0 := fun _ _ => rfl
  obtain ⟨sc00, s00, hr00, hd00, hc00, ho00⟩ := hrunPre 0 0 _ _ _ hinitDet rfl rfl (hcntInit 0 0)
  obtain ⟨sc01, s01, hr01, hd01, hc01, ho01⟩ := hrunPre 0 1 _ _ _ hd00 rfl rfl (by rw [ho00 0 1 (by decide)]; exact hcntInit 0 1)
  obtain ⟨sc10, s10, hr10, hd10, hc10, ho10⟩ := hrunPre 1 0 _ _ _ hd01 rfl rfl (by rw [ho01 1 0 (by decide), ho00 1 0 (by decide)]; exact hcntInit 1 0)
  obtain ⟨sc11, s11, hr11, hd11, hc11, ho11⟩ := hrunPre 1 1 _ _ _ hd10 rfl rfl (by rw [ho10 1 1 (by decide), ho01 1 1 (by decide), ho00 1 1 (by decide)]; exact hcntInit 1 1)
  have hidxAll : (fun r pid : Fin 2 => if r = 1 ∧ pid = 1 then nPre 1 1 else
      if r = 1 ∧ pid = 0 then nPre 1 0 else if r = 0 ∧ pid = 1 then nPre 0 1 else
      if r = 0 ∧ pid = 0 then nPre 0 0 else 0) = nPre := by
    funext r pid; fin_cases r <;> fin_cases pid <;> rfl
  rw [hidxAll] at hd11
  have hcAll : ∀ r pid : Fin 2,
      Counter.value (k6RawLaunchOf p w).initialCount s11.trace (SyncCut.phaseObject (k6Cta r.val pid.val) 1) = 2 := by
    intro r pid; fin_cases r <;> fin_cases pid
    · have h1 := ho11 0 0 (by decide); have h2 := ho10 0 0 (by decide); have h3 := ho01 0 0 (by decide)
      dsimp only [Fin.val_zero, Fin.val_one] at h1 h2 h3 hc00 ⊢; rw [h1, h2, h3]; exact hc00
    · have h1 := ho11 0 1 (by decide); have h2 := ho10 0 1 (by decide)
      dsimp only [Fin.val_zero, Fin.val_one] at h1 h2 hc01 ⊢; rw [h1, h2]; exact hc01
    · have h1 := ho11 1 0 (by decide)
      dsimp only [Fin.val_zero, Fin.val_one] at h1 hc10 ⊢; rw [h1]; exact hc10
    · exact hc11
  -- Phase 2: run each thread through its 3 remaining actions (`waitSig 2`, `syncBump 4`, `syncWait 5`) + final segment
  have hrunPost : ∀ (r0 pid0 : Fin 2) (idx : Fin 2 → Fin 2 → Nat) (df : Fin 2 → Fin 2 → Bool)
      (s : Config (Except String Scale.Cursor)),
      K6DetState isDisp p w P rds wrs acts init idx df s →
      idx r0 pid0 = nPre r0 pid0 → df r0 pid0 = Bool.false →
      s.mem.cell (sigAddr r0.val pid0.val) = .of .nat 2 →
      Counter.value (k6RawLaunchOf p w).initialCount s.trace (SyncCut.phaseObject (k6Cta r0.val pid0.val) 1) = 2 →
      ∃ sched s', Run (k6RawLaunchOf p w) s sched s' ∧
        K6DetState isDisp p w P rds wrs acts init
          (fun r pid => if r = r0 ∧ pid = pid0 then (acts r0 pid0).length else idx r pid)
          (fun r pid => if r = r0 ∧ pid = pid0 then Bool.true else df r pid) s' ∧
        (∀ r pid : Fin 2, s'.mem.cell (sigAddr r.val pid.val) = s.mem.cell (sigAddr r.val pid.val)) ∧
        (∀ r pid : Fin 2, (r, pid) ≠ (r0, pid0) →
          Counter.value (k6RawLaunchOf p w).initialCount s'.trace (SyncCut.phaseObject (k6Cta r.val pid.val) 1) =
          Counter.value (k6RawLaunchOf p w).initialCount s.trace (SyncCut.phaseObject (k6Cta r.val pid.val) 1)) := by
    intro r0 pid0 idx df s hdet hidxP hdf0 hsig2 hcnt2
    have hdrop3 := hsufEq r0 pid0
    have hlenGt := hbeforeLen r0 pid0
    have hget0 : (acts r0 pid0)[nPre r0 pid0]? = some (.waitSig (sigAddr r0.val pid0.val) 2 (.atomic .sys .acquire)) := by
      have := congrArg (·[0]?) hdrop3; simpa [List.getElem?_drop] using this
    have hget1 : (acts r0 pid0)[nPre r0 pid0 + 1]? = some (.syncBump (k6Cta r0.val pid0.val) 4) := by
      have := congrArg (·[1]?) hdrop3; simpa [List.getElem?_drop] using this
    have hget2 : (acts r0 pid0)[nPre r0 pid0 + 2]? = some (.syncWait (k6Cta r0.val pid0.val) 5) := by
      have := congrArg (·[2]?) hdrop3; simpa [List.getElem?_drop] using this
    obtain ⟨sched3, s3, hrun3, hdet3, hcnt3, -⟩ :=
      k6Det_run_steps spec.metaFromReadOnly (fun r pid q hq => (spec.rdsGood r pid q hq).2.2)
        (fun r pid kv hkv => ⟨(spec.wrsGood r pid kv hkv).1, (spec.wrsGood r pid kv hkv).2.2⟩)
        spec.actsGood spec.loadScalarOk spec.segAgent r0 pid0 3 idx df s hdet hdf0
        (by rw [hidxP]; dsimp [nPre]; omega) (by
          intro k hk1 hk2
          rw [hidxP] at hk1 hk2 ⊢
          have hkCases : k = nPre r0 pid0 ∨ k = nPre r0 pid0 + 1 ∨ k = nPre r0 pid0 + 2 := by omega
          rcases hkCases with rfl | rfl | rfl
          · rw [hget0]; refine ⟨fun _ _ h => (nomatch h), fun _ _ h => (nomatch h), fun sigP val wm h => ?_⟩
            cases h; exact ⟨hsig2, fun j hj1 hj2 => by omega, fun hz => by dsimp [nPre] at hz; omega⟩
          · rw [hget1]; refine ⟨fun c ph h => (by cases h; rfl), fun _ _ h => (nomatch h), fun _ _ _ h => (nomatch h)⟩
          · rw [hget2]; refine ⟨fun _ _ h => (nomatch h), fun c ph h => ?_, fun _ _ _ h => (nomatch h)⟩
            cases h; refine ⟨rfl, ?_⟩
            rw [hcnt2, show nPre r0 pid0 + 2 - nPre r0 pid0 = 2 by omega, hdrop3]
            simp [List.take])
    have hlenEq : (fun r pid => if r = r0 ∧ pid = pid0 then idx r0 pid0 + 3 else idx r pid) =
        (fun r pid => if r = r0 ∧ pid = pid0 then (acts r0 pid0).length else idx r pid) := by
      funext r pid; by_cases h : r = r0 ∧ pid = pid0
      · rcases h with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte, hidxP]; dsimp [nPre]; omega
      · simp [h]
    rw [hlenEq] at hdet3
    obtain ⟨s', hstFin, hdet', hcntFin⟩ :=
      k6Det_finish_thread (spec.segAgent r0 pid0) hdet3 hdf0 (by simp) (by omega)
    refine ⟨sched3 ++ [.agent (k6Thread r0.val pid0.val)], s',
      run_append hrun3 (.cons hstFin (.nil _)), hdet', ?_, ?_⟩
    · intro r pid
      have h1 := hdet'.memEq (sigAddr r.val pid.val)
      have h2 := hdet.memEq (sigAddr r.val pid.val)
      rw [k6WriteOwner_sig isDisp r pid] at h1 h2; dsimp only at h1 h2
      rw [h1, h2]
      by_cases heq : pid = r0 ∧ r = pid0
      · rcases heq with ⟨rfl, rfl⟩
        simp only [and_self, ↓reduceIte]
        have hpos1 : decide (0 < (acts pid r).length) = Bool.true := decide_eq_true (by omega)
        have hpos2 : decide (0 < idx pid r) = Bool.true := decide_eq_true (by rw [hidxP]; dsimp [nPre]; omega)
        rw [hpos1, hpos2, List.take_length, k6SimThread, k6SimThread, if_pos rfl, if_pos rfl]
        have hsplit : acts pid r = (acts pid r).take (nPre pid r) ++ (acts pid r).drop (nPre pid r) :=
          (List.take_append_drop _ _).symm
        conv_lhs => rw [hsplit, hdrop3, k6SimList_append]
        simp [hidxP, k6SimList, k6SimAct]
      · simp only [if_neg heq]
    · intro r pid hne
      rw [hcntFin, hcnt3, hidxP, hdrop3]
      have hneC : (k6Cta r0.val pid0.val == k6Cta r.val pid.val) = Bool.false := by
        simp only [beq_eq_false_iff_ne, ne_eq, k6Cta, Cta.mk.injEq, List.cons.injEq, and_true]
        intro ⟨h1, h2⟩; exact hne (Prod.ext (Fin.ext h1.symm) (Fin.ext h2.symm))
      simp [hneC]
  have hsig11 : ∀ r pid : Fin 2, s11.mem.cell (sigAddr r.val pid.val) = .of .nat 2 := by
    intro r pid
    have h1 := hd11.memEq (sigAddr r.val pid.val)
    rw [k6WriteOwner_sig isDisp r pid] at h1; dsimp only at h1
    have hpos : decide (0 < nPre pid r) = Bool.true := decide_eq_true (by have := hbeforeLen pid r; dsimp [nPre]; omega)
    rw [h1, hpos]; exact hpreSig pid r
  obtain ⟨sp00, f00, hrp00, hdp00, hs00, hcp00⟩ := hrunPost 0 0 _ _ _ hd11 rfl rfl (hsig11 0 0) (hcAll 0 0)
  obtain ⟨sp01, f01, hrp01, hdp01, hs01, hcp01⟩ := hrunPost 0 1 _ _ _ hdp00 rfl rfl (by rw [hs00]; exact hsig11 0 1) (by rw [hcp00 0 1 (by decide)]; exact hcAll 0 1)
  obtain ⟨sp10, f10, hrp10, hdp10, hs10, hcp10⟩ := hrunPost 1 0 _ _ _ hdp01 rfl rfl (by rw [hs01, hs00]; exact hsig11 1 0) (by rw [hcp01 1 0 (by decide), hcp00 1 0 (by decide)]; exact hcAll 1 0)
  obtain ⟨sp11, f11, hrp11, hdp11, hs11, hcp11⟩ := hrunPost 1 1 _ _ _ hdp10 rfl rfl (by rw [hs10, hs01, hs00]; exact hsig11 1 1) (by rw [hcp10 1 1 (by decide), hcp01 1 1 (by decide), hcp00 1 1 (by decide)]; exact hcAll 1 1)
  have hfullRun : Run (k6RawLaunchOf p w) ((k6RawLaunchOf p w).initial init)
      (sc00 ++ sc01 ++ sc10 ++ sc11 ++ sp00 ++ sp01 ++ sp10 ++ sp11) f11 := by
    simp only [List.append_assoc]
    exact run_append hr00 (run_append hr01 (run_append hr10 (run_append hr11
      (run_append hrp00 (run_append hrp01 (run_append hrp10 hrp11))))))
  have hcomp : Complete f11 := by
    refine ⟨fun a => ?_, fun o ho => by rw [hdp11.pendingNil] at ho; cases ho⟩
    by_cases hex : ∃ r pid : Fin 2, a = k6Thread r.val pid.val
    · rcases hex with ⟨r, pid, rfl⟩
      have hdfT : (if r = 1 ∧ pid = 1 then Bool.true else if r = 1 ∧ pid = 0 then Bool.true else
          if r = 0 ∧ pid = 1 then Bool.true else if r = 0 ∧ pid = 0 then Bool.true else Bool.false) = Bool.true := by
        fin_cases r <;> fin_cases pid <;> rfl
      exact ((hdp11.slots r pid).1 hdfT).1
    · push Not at hex; exact hdp11.nonK6 a hex
  exact ⟨_, f11, hfullRun, hcomp, k6HistInv'_not_dataRace (k6ExecInv_run spec hfullRun).histInv⟩

/-! #### Direct Raw-Launch Theorems (`#3091`/`#3092` Standard) -/

/-- Direct DRF on the raw `Unroll.threadLaunchWithPutBlock` Dispatch (`MODE = 0`) launch. -/
theorem k6DispatchRaw_drf (w : CellWrites) (init : DistState)
    (hMeta : K6DispatchMeta init) (hIn : K6DispatchInputs init) (hFresh : K6FreshSignals init) :
    DRF (k6DispatchRawLaunch w) init := fun _ _ run =>
  k6HistInv'_not_dataRace (k6ExecInv_run (k6DispSpec_ok w init hMeta hIn hFresh) run).histInv

/-- Direct fault freedom on the raw `Unroll.threadLaunchWithPutBlock` Dispatch (`MODE = 0`) launch. -/
theorem k6DispatchRaw_no_fault (w : CellWrites) (init : DistState)
    (hMeta : K6DispatchMeta init) (hIn : K6DispatchInputs init) (hFresh : K6FreshSignals init) :
    ∀ sched fin, Run (k6DispatchRawLaunch w) ((k6DispatchRawLaunch w).initial init) sched fin →
      ¬ Fault (k6DispatchRawLaunch w) fin := fun _ _ run =>
  k6ExecInv_not_fault (k6DispSpec_ok w init hMeta hIn hFresh)
    (k6ExecInv_run (k6DispSpec_ok w init hMeta hIn hFresh) run)

/-- Direct functional postcondition on every complete run of the raw Dispatch (`MODE = 0`) launch. -/
theorem k6DispatchRaw_post (w : CellWrites) (init : DistState)
    (hMeta : K6DispatchMeta init) (hIn : K6DispatchInputs init) (hFresh : K6FreshSignals init) :
    ∀ sched fin, Run (k6DispatchRawLaunch w) ((k6DispatchRawLaunch w).initial init) sched fin →
      Complete fin → K6DispatchResult init fin.mem := by
  intro sched fin run hcomp
  obtain ⟨-, -, -, idx, wt, pend, hslot, -, hmemEq⟩ :=
    k6ExecInv_run (k6DispSpec_ok w init hMeta hIn hFresh) run
  have hdone : ∀ r pid : Fin 2, idx r pid = (k6DispActs (.atomic .sys .release) (.atomic .sys .acquire) r.val pid.val).length ∧
      (0 < idx r pid || wt r pid) = Bool.true := by
    intro r pid
    have hsl := hslot r pid; rw [hcomp.1 (k6Thread r.val pid.val)] at hsl
    generalize hi0 : idx r pid = i0 at hsl
    generalize hw0 : wt r pid = w0 at hsl
    generalize hp0 : pend r pid = p0 at hsl
    cases hsl
    refine ⟨rfl, ?_⟩
    fin_cases r <;> fin_cases pid <;> decide
  have hfin := k6Sim_disp_final init (.atomic .sys .release) (.atomic .sys .acquire)
  refine ⟨fun r pid => ?_, fun col => ?_, fun col => ?_, fun col => ?_, fun col => ?_, fun r pid j => ?_⟩
  · have hm := hmemEq (sigAddr r.val pid.val)
    rw [k6WriteOwner_sig Bool.true r pid] at hm; dsimp only at hm
    rw [(hdone pid r).2, (hdone pid r).1, List.take_length] at hm
    rw [hm]; exact (k6Sim_disp_props init hIn hFresh _ _ pid r).2.2
  · have hm := hmemEq (dataDstAddr 0 (0 * 8 + col.val))
    have hwo : k6WriteOwner Bool.true (dataDstAddr 0 (0 * 8 + col.val)) = some (0, 0) := by
      unfold k6WriteOwner dataDstAddr
      have h1 : 0 * 8 + col.val < 32 := by have := col.isLt; omega
      have h2 : (0 * 8 + col.val) / 16 = 0 := by have := col.isLt; omega
      simp only [show (0 : Nat) < 2 by decide, ↓reduceDIte, bufReg_ne (s₁ := "data_dst") (s₂ := "splits_src"),
        bufReg_ne (s₁ := "data_dst") (s₂ := "data_src"), beq_iff_eq, ↓reduceIte, h1, h2]; rfl
    rw [hwo] at hm; dsimp only at hm
    rw [(hdone 0 0).2, (hdone 0 0).1, List.take_length] at hm
    rw [hm]; exact hfin.1 col
  · have hm := hmemEq (dataDstAddr 1 (0 * 8 + col.val))
    have hwo : k6WriteOwner Bool.true (dataDstAddr 1 (0 * 8 + col.val)) = some (0, 1) := by
      unfold k6WriteOwner dataDstAddr
      have h1 : 0 * 8 + col.val < 32 := by have := col.isLt; omega
      have h2 : (0 * 8 + col.val) / 16 = 0 := by have := col.isLt; omega
      simp only [show (1 : Nat) < 2 by decide, ↓reduceDIte, bufReg_ne (s₁ := "data_dst") (s₂ := "splits_src"),
        bufReg_ne (s₁ := "data_dst") (s₂ := "data_src"), beq_iff_eq, ↓reduceIte, h1, h2]; rfl
    rw [hwo] at hm; dsimp only at hm
    rw [(hdone 0 1).2, (hdone 0 1).1, List.take_length] at hm
    rw [hm]; exact hfin.2.1 col
  · have hm := hmemEq (dataDstAddr 0 (2 * 8 + col.val))
    have hwo : k6WriteOwner Bool.true (dataDstAddr 0 (2 * 8 + col.val)) = some (1, 0) := by
      unfold k6WriteOwner dataDstAddr
      have h1 : 2 * 8 + col.val < 32 := by have := col.isLt; omega
      have h2 : (2 * 8 + col.val) / 16 = 1 := by have := col.isLt; omega
      simp only [show (0 : Nat) < 2 by decide, ↓reduceDIte, bufReg_ne (s₁ := "data_dst") (s₂ := "splits_src"),
        bufReg_ne (s₁ := "data_dst") (s₂ := "data_src"), beq_iff_eq, ↓reduceIte, h1, h2]; rfl
    rw [hwo] at hm; dsimp only at hm
    rw [(hdone 1 0).2, (hdone 1 0).1, List.take_length] at hm
    rw [hm]; exact hfin.2.2.1 col
  · have hm := hmemEq (dataDstAddr 0 (3 * 8 + col.val))
    have hwo : k6WriteOwner Bool.true (dataDstAddr 0 (3 * 8 + col.val)) = some (1, 0) := by
      unfold k6WriteOwner dataDstAddr
      have h1 : 3 * 8 + col.val < 32 := by have := col.isLt; omega
      have h2 : (3 * 8 + col.val) / 16 = 1 := by have := col.isLt; omega
      simp only [show (0 : Nat) < 2 by decide, ↓reduceDIte, bufReg_ne (s₁ := "data_dst") (s₂ := "splits_src"),
        bufReg_ne (s₁ := "data_dst") (s₂ := "data_src"), beq_iff_eq, ↓reduceIte, h1, h2]; rfl
    rw [hwo] at hm; dsimp only at hm
    rw [(hdone 1 0).2, (hdone 1 0).1, List.take_length] at hm
    rw [hm]; exact hfin.2.2.2.1 col
  · have hm := hmemEq (splitsDstAddr pid.val (r.val * 4 + j.val))
    rw [k6WriteOwner_splitsDst_disp r pid j] at hm; dsimp only at hm
    rw [(hdone r pid).2, (hdone r pid).1, List.take_length] at hm
    rw [hm]; exact hfin.2.2.2.2 r pid j

/-- Direct `Completes` on the raw `Unroll.threadLaunchWithPutBlock` Dispatch (`MODE = 0`) launch. -/
theorem k6DispatchRaw_completes (w : CellWrites) (init : DistState)
    (hMeta : K6DispatchMeta init) (hIn : K6DispatchInputs init) (hFresh : K6FreshSignals init) :
    Completes (k6DispatchRawLaunch w) init := by
  refine k6_raw_completes_of_spec (k6DispSpec_ok w init hMeta hIn hFresh)
    (fun r pid => by fin_cases r <;> fin_cases pid <;> decide)
    (fun r pid k hk => ?_) (fun r pid => ?_)
    (fun r pid => by fin_cases r <;> fin_cases pid <;> decide)
    (fun r pid => by fin_cases r <;> fin_cases pid <;> rfl)
  · have hcpNoSync : ∀ (s d : Addr) (n : Nat) (x : K6Act), x ∈ k6CopyActs s d n →
        (∀ c ph, x ≠ .syncBump c ph) ∧ (∀ c ph, x ≠ .syncWait c ph) ∧ (∀ a v m, x ≠ .waitSig a v m) := by
      intro s d n x hx; rw [mem_k6CopyActs] at hx
      rcases hx with ⟨_, _, rfl | rfl⟩ <;> exact ⟨fun _ _ h => (nomatch h), fun _ _ h => (nomatch h), fun _ _ _ h => (nomatch h)⟩
    have hdispShape : ∀ sm wm (r pid : Fin 2),
        k6DispActs sm wm r.val pid.val =
          ((List.range (k6DispCumsum r.val (3 * pid.val + 3) - k6DispCumsum r.val (3 * pid.val)).toNat).flatMap fun row =>
              k6CopyActs (sendAddr r.val (((k6DispCumsum r.val (3 * pid.val)).toNat + row) * 8))
                (dataSrcAddr r.val (((k6DispCumsum r.val (3 * pid.val)).toNat + row) * 8)) 8) ++
          [.syncBump (k6Cta r.val pid.val) 0, .syncWait (k6Cta r.val pid.val) 1] ++
          (((List.range (k6DispCumsum r.val (3 * pid.val + 3) - k6DispCumsum r.val (3 * pid.val)).toNat).flatMap fun row =>
              k6CopyActs (dataSrcAddr r.val (((k6DispCumsum r.val (3 * pid.val)).toNat + row) * 8))
                (dataDstAddr pid.val ((r.val * 2 + row) * 8)) 8) ++
            k6CopyActs (splitsSrcAddr r.val (pid.val * 4)) (splitsDstAddr pid.val (r.val * 4)) 4) ++
          [.syncBump (k6Cta r.val pid.val) 2, .syncWait (k6Cta r.val pid.val) 3, .storeSig (sigAddr pid.val r.val) 2 sm] ++
          [.waitSig (sigAddr r.val pid.val) 2 wm, .syncBump (k6Cta r.val pid.val) 4, .syncWait (k6Cta r.val pid.val) 5] := by
      intro sm wm r pid; simp [k6DispActs, k6SyncActs, k6ExitActs, List.append_assoc]
    rw [hdispShape] at hk ⊢
    refine k6PreCond_of_shape
      (fun x hx => by simp only [List.mem_flatMap, List.mem_range] at hx; rcases hx with ⟨_, _, hx⟩; exact hcpNoSync _ _ _ _ hx)
      (fun x hx => by simp only [List.mem_append, List.mem_flatMap, List.mem_range] at hx; rcases hx with ⟨_, _, hx⟩ | hx <;> exact hcpNoSync _ _ _ _ hx)
      ⟨by rintro _ _ ⟨⟩, by rintro _ _ ⟨⟩, by rintro _ _ _ ⟨⟩⟩
      k (by simp only [List.length_append, List.length_cons, List.length_nil] at hk ⊢; omega)
  · have hsp : k6DispActs (.atomic .sys .release) (.atomic .sys .acquire) r.val pid.val =
        (k6DispActs (.atomic .sys .release) (.atomic .sys .acquire) r.val pid.val).take
          ((k6DispActs (.atomic .sys .release) (.atomic .sys .acquire) r.val pid.val).length - 3) ++
        [.waitSig (sigAddr r.val pid.val) 2 (.atomic .sys .acquire),
         .syncBump (k6Cta r.val pid.val) 4, .syncWait (k6Cta r.val pid.val) 5] := by
      fin_cases r <;> fin_cases pid <;> rfl
    have hfull := (k6Sim_disp_props init hIn hFresh (.atomic .sys .release) (.atomic .sys .acquire) r pid).2.2
    rw [k6SimThread, if_pos rfl] at hfull ⊢
    rw [hsp, k6SimList_append] at hfull
    simpa [k6SimList, k6SimAct] using hfull

/-- Direct DRF on the raw `Unroll.threadLaunchWithPutBlock` Combine (`MODE = 1`) launch. -/
theorem k6CombineRaw_drf (w : CellWrites) (init : DistState)
    (hMeta : K6CombineMeta init) (hIn : K6CombineInputs init) (hFresh : K6FreshSignals init) :
    DRF (k6CombineRawLaunch w) init := fun _ _ run =>
  k6HistInv'_not_dataRace (k6ExecInv_run (k6CombSpec_ok w init hMeta hIn hFresh) run).histInv

/-- Direct fault freedom on the raw `Unroll.threadLaunchWithPutBlock` Combine (`MODE = 1`) launch. -/
theorem k6CombineRaw_no_fault (w : CellWrites) (init : DistState)
    (hMeta : K6CombineMeta init) (hIn : K6CombineInputs init) (hFresh : K6FreshSignals init) :
    ∀ sched fin, Run (k6CombineRawLaunch w) ((k6CombineRawLaunch w).initial init) sched fin →
      ¬ Fault (k6CombineRawLaunch w) fin := fun _ _ run =>
  k6ExecInv_not_fault (k6CombSpec_ok w init hMeta hIn hFresh)
    (k6ExecInv_run (k6CombSpec_ok w init hMeta hIn hFresh) run)

/-- Direct functional postcondition on every complete run of the raw Combine (`MODE = 1`) launch. -/
theorem k6CombineRaw_post (w : CellWrites) (init : DistState)
    (hMeta : K6CombineMeta init) (hIn : K6CombineInputs init) (hFresh : K6FreshSignals init) :
    ∀ sched fin, Run (k6CombineRawLaunch w) ((k6CombineRawLaunch w).initial init) sched fin →
      Complete fin → K6CombineResult init fin.mem := by
  intro sched fin run hcomp
  obtain ⟨-, -, -, idx, wt, pend, hslot, -, hmemEq⟩ :=
    k6ExecInv_run (k6CombSpec_ok w init hMeta hIn hFresh) run
  have hdone : ∀ r pid : Fin 2, idx r pid = (k6CombActs (.atomic .sys .release) (.atomic .sys .acquire) r.val pid.val).length ∧
      (0 < idx r pid || wt r pid) = Bool.true := by
    intro r pid
    have hsl := hslot r pid; rw [hcomp.1 (k6Thread r.val pid.val)] at hsl
    generalize hi0 : idx r pid = i0 at hsl
    generalize hw0 : wt r pid = w0 at hsl
    generalize hp0 : pend r pid = p0 at hsl
    cases hsl
    refine ⟨rfl, ?_⟩
    fin_cases r <;> fin_cases pid <;> decide
  have hfin := k6Sim_comb_final init (.atomic .sys .release) (.atomic .sys .acquire)
  refine ⟨fun r pid => ?_, fun col => ?_, fun col => ?_, fun col => ?_, fun col => ?_⟩
  · have hm := hmemEq (sigAddr r.val pid.val)
    rw [k6WriteOwner_sig Bool.false r pid] at hm; dsimp only at hm
    rw [(hdone pid r).2, (hdone pid r).1, List.take_length] at hm
    rw [hm]; exact (k6Sim_comb_props init hIn hFresh _ _ pid r).2.2
  · have hm := hmemEq (dataDstAddr 0 (0 * 8 + col.val))
    have hwo : k6WriteOwner Bool.false (dataDstAddr 0 (0 * 8 + col.val)) = some (0, 0) := by
      unfold k6WriteOwner dataDstAddr
      have h1 : 0 * 8 + col.val < 16 := by have := col.isLt; omega
      have h2 : (0 * 8 + col.val) / 8 = 0 := by have := col.isLt; omega
      simp only [show (0 : Nat) < 2 by decide, ↓reduceDIte, bufReg_ne (s₁ := "data_dst") (s₂ := "splits_src"),
        bufReg_ne (s₁ := "data_dst") (s₂ := "data_src"), beq_iff_eq, ↓reduceIte, Bool.false_eq_true, h1, and_self, h2]; rfl
    rw [hwo] at hm; dsimp only at hm
    rw [(hdone 0 0).2, (hdone 0 0).1, List.take_length] at hm
    rw [hm]; exact hfin.1 col
  · have hm := hmemEq (dataDstAddr 0 (1 * 8 + col.val))
    have hwo : k6WriteOwner Bool.false (dataDstAddr 0 (1 * 8 + col.val)) = some (1, 0) := by
      unfold k6WriteOwner dataDstAddr
      have h1 : 1 * 8 + col.val < 16 := by have := col.isLt; omega
      have h2 : (1 * 8 + col.val) / 8 = 1 := by have := col.isLt; omega
      simp only [show (0 : Nat) < 2 by decide, ↓reduceDIte, bufReg_ne (s₁ := "data_dst") (s₂ := "splits_src"),
        bufReg_ne (s₁ := "data_dst") (s₂ := "data_src"), beq_iff_eq, ↓reduceIte, Bool.false_eq_true, h1, and_self, h2]; rfl
    rw [hwo] at hm; dsimp only at hm
    rw [(hdone 1 0).2, (hdone 1 0).1, List.take_length] at hm
    rw [hm]; exact hfin.2.1 col
  · have hm := hmemEq (dataDstAddr 1 (0 * 8 + col.val))
    have hwo : k6WriteOwner Bool.false (dataDstAddr 1 (0 * 8 + col.val)) = some (0, 1) := by
      unfold k6WriteOwner dataDstAddr
      have h1 : 0 * 8 + col.val < 16 := by have := col.isLt; omega
      simp only [show (1 : Nat) < 2 by decide, ↓reduceDIte, bufReg_ne (s₁ := "data_dst") (s₂ := "splits_src"),
        bufReg_ne (s₁ := "data_dst") (s₂ := "data_src"), beq_iff_eq, ↓reduceIte, Bool.false_eq_true, h1,
        show (1 : Nat) ≠ 0 by decide, false_and, and_self]
    rw [hwo] at hm; dsimp only at hm
    rw [(hdone 0 1).2, (hdone 0 1).1, List.take_length] at hm
    rw [hm]; exact hfin.2.2.1 col
  · have hm := hmemEq (dataDstAddr 1 (1 * 8 + col.val))
    have hwo : k6WriteOwner Bool.false (dataDstAddr 1 (1 * 8 + col.val)) = some (0, 1) := by
      unfold k6WriteOwner dataDstAddr
      have h1 : 1 * 8 + col.val < 16 := by have := col.isLt; omega
      simp only [show (1 : Nat) < 2 by decide, ↓reduceDIte, bufReg_ne (s₁ := "data_dst") (s₂ := "splits_src"),
        bufReg_ne (s₁ := "data_dst") (s₂ := "data_src"), beq_iff_eq, ↓reduceIte, Bool.false_eq_true, h1,
        show (1 : Nat) ≠ 0 by decide, false_and, and_self]
    rw [hwo] at hm; dsimp only at hm
    rw [(hdone 0 1).2, (hdone 0 1).1, List.take_length] at hm
    rw [hm]; exact hfin.2.2.2 col

/-- Direct `Completes` on the raw `Unroll.threadLaunchWithPutBlock` Combine (`MODE = 1`) launch. -/
theorem k6CombineRaw_completes (w : CellWrites) (init : DistState)
    (hMeta : K6CombineMeta init) (hIn : K6CombineInputs init) (hFresh : K6FreshSignals init) :
    Completes (k6CombineRawLaunch w) init := by
  refine k6_raw_completes_of_spec (k6CombSpec_ok w init hMeta hIn hFresh)
    (fun r pid => by fin_cases r <;> fin_cases pid <;> decide)
    (fun r pid k hk => ?_) (fun r pid => ?_)
    (fun r pid => by fin_cases r <;> fin_cases pid <;> decide)
    (fun r pid => by fin_cases r <;> fin_cases pid <;> rfl)
  · have hcpNoSync : ∀ (s d : Addr) (n : Nat) (x : K6Act), x ∈ k6CopyActs s d n →
        (∀ c ph, x ≠ .syncBump c ph) ∧ (∀ c ph, x ≠ .syncWait c ph) ∧ (∀ a v m, x ≠ .waitSig a v m) := by
      intro s d n x hx; rw [mem_k6CopyActs] at hx
      rcases hx with ⟨_, _, rfl | rfl⟩ <;> exact ⟨fun _ _ h => (nomatch h), fun _ _ h => (nomatch h), fun _ _ _ h => (nomatch h)⟩
    have hcombShape : ∀ sm wm (r pid : Fin 2),
        k6CombActs sm wm r.val pid.val =
          ((List.range (k6CombCumsum r.val (3 * pid.val + 3) - k6CombCumsum r.val (3 * pid.val)).toNat).flatMap fun row =>
              k6CopyActs (sendAddr r.val (((k6CombCumsum r.val (3 * pid.val)).toNat + row) * 8))
                (dataSrcAddr r.val ((pid.val * 2 + row) * 8)) 8) ++
          [.syncBump (k6Cta r.val pid.val) 0, .syncWait (k6Cta r.val pid.val) 1] ++
          ((List.range (k6CombCumsum r.val (3 * pid.val + 3) - k6CombCumsum r.val (3 * pid.val)).toNat).flatMap fun row =>
              k6CopyActs (dataSrcAddr r.val ((pid.val * 2 + row) * 8))
                (dataDstAddr pid.val (((k6CombRecvOff r.val pid.val).toNat + row) * 8)) 8) ++
          [.syncBump (k6Cta r.val pid.val) 2, .syncWait (k6Cta r.val pid.val) 3, .storeSig (sigAddr pid.val r.val) 2 sm] ++
          [.waitSig (sigAddr r.val pid.val) 2 wm, .syncBump (k6Cta r.val pid.val) 4, .syncWait (k6Cta r.val pid.val) 5] := by
      intro sm wm r pid; simp [k6CombActs, k6SyncActs, k6ExitActs, List.append_assoc]
    rw [hcombShape] at hk ⊢
    refine k6PreCond_of_shape
      (fun x hx => by simp only [List.mem_flatMap, List.mem_range] at hx; rcases hx with ⟨_, _, hx⟩; exact hcpNoSync _ _ _ _ hx)
      (fun x hx => by simp only [List.mem_flatMap, List.mem_range] at hx; rcases hx with ⟨_, _, hx⟩; exact hcpNoSync _ _ _ _ hx)
      ⟨by rintro _ _ ⟨⟩, by rintro _ _ ⟨⟩, by rintro _ _ _ ⟨⟩⟩
      k (by simp only [List.length_append, List.length_cons, List.length_nil] at hk ⊢; omega)
  · have hsp : k6CombActs (.atomic .sys .release) (.atomic .sys .acquire) r.val pid.val =
        (k6CombActs (.atomic .sys .release) (.atomic .sys .acquire) r.val pid.val).take
          ((k6CombActs (.atomic .sys .release) (.atomic .sys .acquire) r.val pid.val).length - 3) ++
        [.waitSig (sigAddr r.val pid.val) 2 (.atomic .sys .acquire),
         .syncBump (k6Cta r.val pid.val) 4, .syncWait (k6Cta r.val pid.val) 5] := by
      fin_cases r <;> fin_cases pid <;> rfl
    have hfull := (k6Sim_comb_props init hIn hFresh (.atomic .sys .release) (.atomic .sys .acquire) r pid).2.2
    rw [k6SimThread, if_pos rfl] at hfull ⊢
    rw [hsp, k6SimList_append] at hfull
    simpa [k6SimList, k6SimAct] using hfull

/-- Direct raw-launch Dispatch → Combine round-trip token restoration theorem. -/
theorem k6Raw_roundtrip_restores_tokens (w : CellWrites)
    {dispInit combInit : DistState}
    {dispSched combSched : Schedule}
    {dispFin combFin : Config (Except String Scale.Cursor)}
    (hMeta : K6DispatchMeta dispInit)
    (hIn : K6DispatchInputs dispInit)
    (hFresh : K6FreshSignals dispInit)
    (hDispRun : Run (k6DispatchRawLaunch w) ((k6DispatchRawLaunch w).initial dispInit) dispSched dispFin)
    (hDispComp : Complete dispFin)
    (hCmp : K6CompactedFromDispatch dispFin.mem combInit)
    (hCombRun : Run (k6CombineRawLaunch w) ((k6CombineRawLaunch w).initial combInit) combSched combFin)
    (hCombComp : Complete combFin) :
    K6RoundTripRestored dispInit combFin.mem := by
  have hd := k6DispatchRaw_post w dispInit hMeta hIn hFresh dispSched dispFin hDispRun hDispComp
  have hCombIn := k6CombineInputs_of_compacted hIn hd hCmp
  have hc := k6CombineRaw_post w combInit hCmp.1 hCombIn hCmp.2.1 combSched combFin hCombRun hCombComp
  exact k6RoundTrip_of_results hd hCmp hc

/-! #### Wrapped-Launch Theorems (`ReachWrap.wrapLaunch`) -/

/-- DRF on the wrapped K6 BF16 Dispatch (`MODE = 0`) launch. -/
theorem k6_dispatch_drf (w : CellWrites) (init : DistState)
    (hMeta : K6DispatchMeta init) (hIn : K6DispatchInputs init) (hFresh : K6FreshSignals init) :
    DRF (k6DispatchLaunch w) init :=
  wrap_drf (k6DispatchRaw_drf w init hMeta hIn hFresh)

/-- Fault freedom on the wrapped K6 BF16 Dispatch (`MODE = 0`) launch. -/
theorem k6_dispatch_no_fault (w : CellWrites) (init : DistState)
    (hMeta : K6DispatchMeta init) (hIn : K6DispatchInputs init) (hFresh : K6FreshSignals init) :
    ∀ sched fin, Run (k6DispatchLaunch w) ((k6DispatchLaunch w).initial init) sched fin →
      ¬ Fault (k6DispatchLaunch w) fin :=
  wrap_not_fault (k6DispatchRaw_no_fault w init hMeta hIn hFresh)

/-- Functional postcondition on every complete run of the wrapped K6 BF16 Dispatch launch. -/
theorem k6_dispatch_post (w : CellWrites) (init : DistState)
    (hMeta : K6DispatchMeta init) (hIn : K6DispatchInputs init) (hFresh : K6FreshSignals init) :
    ∀ sched fin, Run (k6DispatchLaunch w) ((k6DispatchLaunch w).initial init) sched fin →
      Complete fin → K6DispatchResult init fin.mem := by
  intro sched fin run hcomp
  obtain ⟨fin', run', hR⟩ := wrap_run_sim (wrap_initial_rel (k6DispatchRawLaunch w) init) run
  rw [show fin.mem = fin'.mem from congrArg Machine.mem hR.1]
  exact k6DispatchRaw_post w init hMeta hIn hFresh sched fin' run' (wrap_complete hR hcomp)

/-- Whole-launch `ImplementsAll ∧ Completes` for K6 BF16 Dispatch (`MODE = 0`) lowered directly
from verbatim `References.K6AllToAll.program` via the shared TileScale front end. -/
theorem k6_dispatch_implementsAll_completes (w : CellWrites) (init : DistState)
    (hMeta : K6DispatchMeta init) (hIn : K6DispatchInputs init) (hFresh : K6FreshSignals init) :
    ImplementsAll (k6DispatchLaunch w) init (fun f => K6DispatchResult init f.mem) ∧
    Completes (k6DispatchLaunch w) init :=
  ⟨wrap_implementsAll_mem (k6_dispatch_soundLaunch w)
      (k6DispatchRaw_drf w init hMeta hIn hFresh)
      (k6DispatchRaw_no_fault w init hMeta hIn hFresh)
      (k6DispatchRaw_post w init hMeta hIn hFresh),
   wrap_completes (k6DispatchRaw_completes w init hMeta hIn hFresh)⟩

/-- DRF on the wrapped K6 BF16 Combine (`MODE = 1`) launch. -/
theorem k6_combine_drf (w : CellWrites) (init : DistState)
    (hMeta : K6CombineMeta init) (hIn : K6CombineInputs init) (hFresh : K6FreshSignals init) :
    DRF (k6CombineLaunch w) init :=
  wrap_drf (k6CombineRaw_drf w init hMeta hIn hFresh)

/-- Fault freedom on the wrapped K6 BF16 Combine (`MODE = 1`) launch. -/
theorem k6_combine_no_fault (w : CellWrites) (init : DistState)
    (hMeta : K6CombineMeta init) (hIn : K6CombineInputs init) (hFresh : K6FreshSignals init) :
    ∀ sched fin, Run (k6CombineLaunch w) ((k6CombineLaunch w).initial init) sched fin →
      ¬ Fault (k6CombineLaunch w) fin :=
  wrap_not_fault (k6CombineRaw_no_fault w init hMeta hIn hFresh)

/-- Functional postcondition on every complete run of the wrapped K6 BF16 Combine launch. -/
theorem k6_combine_post (w : CellWrites) (init : DistState)
    (hMeta : K6CombineMeta init) (hIn : K6CombineInputs init) (hFresh : K6FreshSignals init) :
    ∀ sched fin, Run (k6CombineLaunch w) ((k6CombineLaunch w).initial init) sched fin →
      Complete fin → K6CombineResult init fin.mem := by
  intro sched fin run hcomp
  obtain ⟨fin', run', hR⟩ := wrap_run_sim (wrap_initial_rel (k6CombineRawLaunch w) init) run
  rw [show fin.mem = fin'.mem from congrArg Machine.mem hR.1]
  exact k6CombineRaw_post w init hMeta hIn hFresh sched fin' run' (wrap_complete hR hcomp)

/-- Whole-launch `ImplementsAll ∧ Completes` for K6 BF16 Combine (`MODE = 1`) lowered directly
from verbatim `References.K6AllToAll.program` via the shared TileScale front end. -/
theorem k6_combine_implementsAll_completes (w : CellWrites) (init : DistState)
    (hMeta : K6CombineMeta init) (hIn : K6CombineInputs init) (hFresh : K6FreshSignals init) :
    ImplementsAll (k6CombineLaunch w) init (fun f => K6CombineResult init f.mem) ∧
    Completes (k6CombineLaunch w) init :=
  ⟨wrap_implementsAll_mem (k6_combine_soundLaunch w)
      (k6CombineRaw_drf w init hMeta hIn hFresh)
      (k6CombineRaw_no_fault w init hMeta hIn hFresh)
      (k6CombineRaw_post w init hMeta hIn hFresh),
   wrap_completes (k6CombineRaw_completes w init hMeta hIn hFresh)⟩

/-- End-to-end wrapped-launch Dispatch → Combine round-trip correctness theorem: composing any
completed Dispatch run with host compaction and any completed Combine run restores all 32 BF16
token cells across both ranks verbatim. -/
theorem k6_roundTrip_correct (w : CellWrites)
    {dispInit combInit : DistState}
    {dispSched combSched : Schedule}
    {dispFin : Config (RPC (k6DispatchRawLaunch w))}
    {combFin : Config (RPC (k6CombineRawLaunch w))}
    (hMeta : K6DispatchMeta dispInit)
    (hIn : K6DispatchInputs dispInit)
    (hFresh : K6FreshSignals dispInit)
    (hDispRun : Run (k6DispatchLaunch w) ((k6DispatchLaunch w).initial dispInit) dispSched dispFin)
    (hDispComp : Complete dispFin)
    (hCmp : K6CompactedFromDispatch dispFin.mem combInit)
    (hCombRun : Run (k6CombineLaunch w) ((k6CombineLaunch w).initial combInit) combSched combFin)
    (hCombComp : Complete combFin) :
    K6RoundTripRestored dispInit combFin.mem := by
  have hd := k6_dispatch_post w dispInit hMeta hIn hFresh dispSched dispFin hDispRun hDispComp
  have hCombIn := k6CombineInputs_of_compacted hIn hd hCmp
  have hc := k6_combine_post w combInit hCmp.1 hCombIn hCmp.2.1 combSched combFin hCombRun hCombComp
  exact k6RoundTrip_of_results hd hCmp hc

/-! #### Concrete 32-Value BF16 Round-Trip Witness -/

/-- Concrete BF16 cell encoding for witness values `1..32` (`r ∈ {0,1}`, `off ∈ 0..15`). -/
def k6WitnessCell (r off : Nat) : MemCell :=
  .of .bf16 (some ((r * 16 + off + 1 : Nat) : ℝ))

/-- Concrete Dispatch initial `DistState` populating all 32 distinct BF16 `send_tensor` cells,
the fixed 1/1/2/0 `send_splits_cumsum` metadata, and cleared `signal = 0` words. -/
noncomputable def k6WitnessDispInit : DistState :=
  let s0 : DistState := k6Layout
  let s1 := (List.range 2).foldl (fun acc r =>
    (List.range 7).foldl (fun acc2 k =>
      acc2.putCell (cumsumAddr r k) (.of .int (k6DispCumsum r k))) acc) s0
  let s2 := (List.range 2).foldl (fun acc r =>
    (List.range 2).foldl (fun acc2 pid =>
      acc2.putCell (sigAddr r pid) (.of .nat 0)) acc) s1
  (List.range 2).foldl (fun acc r =>
    (List.range 16).foldl (fun acc2 off =>
      acc2.putCell (sendAddr r off) (k6WitnessCell r off)) acc) s2

/-- Concrete host compaction producing Combine's initial `DistState` from any Dispatch terminal
state `dispFin`. -/
noncomputable def k6WitnessCompact (dispFin : DistState) : DistState :=
  let s0 : DistState := k6Layout
  let s1 := (List.range 2).foldl (fun acc r =>
    (List.range 7).foldl (fun acc2 k =>
      acc2.putCell (cumsumAddr r k) (.of .int (k6CombCumsum r k))) acc) s0
  let s2 := (List.range 2).foldl (fun acc r =>
    (List.range 2).foldl (fun acc2 pid =>
      acc2.putCell (recvOffAddr r pid) (dispFin.cell (splitsDstAddr r (pid * 4 + 3)))) acc) s1
  let s3 := (List.range 2).foldl (fun acc r =>
    (List.range 2).foldl (fun acc2 pid =>
      acc2.putCell (sigAddr r pid) (.of .nat 0)) acc) s2
  let s4 := (List.range 8).foldl (fun acc c =>
    acc.putCell (sendAddr 0 c) (dispFin.cell (dataDstAddr 0 c))) s3
  let s5 := (List.range 8).foldl (fun acc c =>
    acc.putCell (sendAddr 0 (8 + c)) (dispFin.cell (dataDstAddr 0 (16 + c)))) s4
  let s6 := (List.range 8).foldl (fun acc c =>
    acc.putCell (sendAddr 0 (16 + c)) (dispFin.cell (dataDstAddr 0 (24 + c)))) s5
  (List.range 8).foldl (fun acc c =>
    acc.putCell (sendAddr 1 c) (dispFin.cell (dataDstAddr 1 c))) s6

private theorem k6WitnessDispInit_valid :
    K6DispatchMeta k6WitnessDispInit ∧
    K6DispatchInputs k6WitnessDispInit ∧
    K6FreshSignals k6WitnessDispInit ∧
    (∀ r : Fin 2, ∀ off : Fin 16,
      k6WitnessDispInit.cell (sendAddr r.val off.val) = k6WitnessCell r.val off.val) := by
  have hfold_ne : ∀ (xs : List Nat) (f : Nat → Addr) (g : Nat → MemCell) (σ : DistState) (p : Addr),
      (∀ x ∈ xs, p ≠ f x) → (xs.foldl (fun acc x => acc.putCell (f x) (g x)) σ).cell p = σ.cell p := by
    intro xs f g σ p hne
    induction xs generalizing σ with
    | nil => rfl
    | cons x xs ih =>
      rw [List.foldl_cons, ih (σ.putCell (f x) (g x)) (fun y hy => hne y (List.mem_cons_of_mem _ hy)),
        DistState.cell_putCell_ne _ (hne x (List.mem_cons_self ..))]
  have hfold_eq : ∀ (n : Nat) (f : Nat → Addr) (g : Nat → MemCell) (σ : DistState) (k : Nat),
      k < n → (∀ i j, i < n → j < n → f i = f j → i = j) →
      ((List.range n).foldl (fun acc x => acc.putCell (f x) (g x)) σ).cell (f k) = g k := by
    intro n f g σ k hk hinj
    induction n generalizing σ with
    | zero => omega
    | succ m ih =>
      rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]
      by_cases hkm : k = m
      · subst hkm; exact DistState.cell_putCell _ _ _
      · rw [DistState.cell_putCell_ne _ (fun h => hkm (hinj k m hk (by omega) h))]
        exact ih σ (by omega) (fun i j hi hj h => hinj i j (by omega) (by omega) h)
  have hfold2_ne : ∀ (xs ys : List Nat) (f : Nat → Nat → Addr) (g : Nat → Nat → MemCell) (σ : DistState) (p : Addr),
      (∀ x ∈ xs, ∀ y ∈ ys, p ≠ f x y) →
      (xs.foldl (fun acc x => ys.foldl (fun acc2 y => acc2.putCell (f x y) (g x y)) acc) σ).cell p = σ.cell p := by
    intro xs ys f g σ p hne
    induction xs generalizing σ with
    | nil => rfl
    | cons x xs ih =>
      rw [List.foldl_cons, ih _ (fun a ha b hb => hne a (List.mem_cons_of_mem _ ha) b hb),
        hfold_ne ys (f x) (g x) σ p (fun b hb => hne x (List.mem_cons_self ..) b hb)]
  have hSendCell : ∀ r : Fin 2, ∀ off : Fin 16,
      k6WitnessDispInit.cell (sendAddr r.val off.val) = k6WitnessCell r.val off.val := by
    intro r off
    unfold k6WitnessDispInit
    simp only [show List.range 2 = [0, 1] from rfl, List.foldl_cons, List.foldl_nil]
    fin_cases r
    · rw [hfold_ne _ _ _ _ _ (fun x _ h => by simp [sendAddr] at h)]
      exact hfold_eq 16 (sendAddr 0) (k6WitnessCell 0) _ off.val off.isLt (fun i j _ _ h => by simp [sendAddr] at h; exact h)
    · exact hfold_eq 16 (sendAddr 1) (k6WitnessCell 1) _ off.val off.isLt (fun i j _ _ h => by simp [sendAddr] at h; exact h)
  refine ⟨fun r k => ?_, fun r off => ?_, fun r pid => ?_, hSendCell⟩
  · unfold k6WitnessDispInit
    rw [hfold2_ne _ _ _ _ _ _ (fun x _ y _ h => (bufReg_ne (s₁ := "send_splits_cumsum") (s₂ := "send_tensor")) (congrArg Addr.region h)),
      hfold2_ne _ _ _ _ _ _ (fun x _ y _ h => (bufReg_ne (s₁ := "send_splits_cumsum") (s₂ := "signal")) (congrArg Addr.region h))]
    simp only [show List.range 2 = [0, 1] from rfl, List.foldl_cons, List.foldl_nil]
    fin_cases r
    · rw [hfold_ne _ _ _ _ _ (fun x _ h => by simp [cumsumAddr] at h)]
      exact hfold_eq 7 (cumsumAddr 0) (fun x => .of .int (k6DispCumsum 0 x)) _ k.val k.isLt (fun i j _ _ h => by simp [cumsumAddr] at h; exact h)
    · exact hfold_eq 7 (cumsumAddr 1) (fun x => .of .int (k6DispCumsum 1 x)) _ k.val k.isLt (fun i j _ _ h => by simp [cumsumAddr] at h; exact h)
  · rw [hSendCell r off]; rfl
  · unfold k6WitnessDispInit
    rw [hfold2_ne _ _ _ _ _ _ (fun x _ y _ h => (bufReg_ne (s₁ := "signal") (s₂ := "send_tensor")) (congrArg Addr.region h))]
    simp only [show List.range 2 = [0, 1] from rfl, List.foldl_cons, List.foldl_nil]
    fin_cases r
    · rw [DistState.cell_putCell_ne _ (by simp [sigAddr]), DistState.cell_putCell_ne _ (by simp [sigAddr])]
      fin_cases pid
      · rw [DistState.cell_putCell_ne _ (by simp [sigAddr])]; exact DistState.cell_putCell _ _ _
      · exact DistState.cell_putCell _ _ _
    · fin_cases pid
      · rw [DistState.cell_putCell_ne _ (by simp [sigAddr])]; exact DistState.cell_putCell _ _ _
      · exact DistState.cell_putCell _ _ _

private theorem k6WitnessCompact_valid {dispFin : DistState}
    (hd : K6DispatchResult k6WitnessDispInit dispFin) :
    K6CompactedFromDispatch dispFin (k6WitnessCompact dispFin) := by
  have hfold_ne : ∀ (xs : List Nat) (f : Nat → Addr) (g : Nat → MemCell) (σ : DistState) (p : Addr),
      (∀ x ∈ xs, p ≠ f x) → (xs.foldl (fun acc x => acc.putCell (f x) (g x)) σ).cell p = σ.cell p := by
    intro xs f g σ p hne
    induction xs generalizing σ with
    | nil => rfl
    | cons x xs ih =>
      rw [List.foldl_cons, ih (σ.putCell (f x) (g x)) (fun y hy => hne y (List.mem_cons_of_mem _ hy)),
        DistState.cell_putCell_ne _ (hne x (List.mem_cons_self ..))]
  have hfold_eq : ∀ (n : Nat) (f : Nat → Addr) (g : Nat → MemCell) (σ : DistState) (k : Nat),
      k < n → (∀ i j, i < n → j < n → f i = f j → i = j) →
      ((List.range n).foldl (fun acc x => acc.putCell (f x) (g x)) σ).cell (f k) = g k := by
    intro n f g σ k hk hinj
    induction n generalizing σ with
    | zero => omega
    | succ m ih =>
      rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]
      by_cases hkm : k = m
      · subst hkm; exact DistState.cell_putCell _ _ _
      · rw [DistState.cell_putCell_ne _ (fun h => hkm (hinj k m hk (by omega) h))]
        exact ih σ (by omega) (fun i j hi hj h => hinj i j (by omega) (by omega) h)
  have hfold2_ne : ∀ (xs ys : List Nat) (f : Nat → Nat → Addr) (g : Nat → Nat → MemCell) (σ : DistState) (p : Addr),
      (∀ x ∈ xs, ∀ y ∈ ys, p ≠ f x y) →
      (xs.foldl (fun acc x => ys.foldl (fun acc2 y => acc2.putCell (f x y) (g x y)) acc) σ).cell p = σ.cell p := by
    intro xs ys f g σ p hne
    induction xs generalizing σ with
    | nil => rfl
    | cons x xs ih =>
      rw [List.foldl_cons, ih _ (fun a ha b hb => hne a (List.mem_cons_of_mem _ ha) b hb),
        hfold_ne ys (f x) (g x) σ p (fun b hb => hne x (List.mem_cons_self ..) b hb)]
  have hRO : ∀ r src : Fin 2,
      (k6WitnessCompact dispFin).cell (recvOffAddr r.val src.val) = dispFin.cell (splitsDstAddr r.val (src.val * 4 + 3)) := by
    intro r src
    unfold k6WitnessCompact
    rw [hfold_ne _ _ _ _ _ (fun x _ h => (bufReg_ne (s₁ := "recv_offset") (s₂ := "send_tensor")) (congrArg Addr.region h)),
      hfold_ne _ _ _ _ _ (fun x _ h => (bufReg_ne (s₁ := "recv_offset") (s₂ := "send_tensor")) (congrArg Addr.region h)),
      hfold_ne _ _ _ _ _ (fun x _ h => (bufReg_ne (s₁ := "recv_offset") (s₂ := "send_tensor")) (congrArg Addr.region h)),
      hfold_ne _ _ _ _ _ (fun x _ h => (bufReg_ne (s₁ := "recv_offset") (s₂ := "send_tensor")) (congrArg Addr.region h)),
      hfold2_ne _ _ _ _ _ _ (fun x _ y _ h => (bufReg_ne (s₁ := "recv_offset") (s₂ := "signal")) (congrArg Addr.region h))]
    simp only [show List.range 2 = [0, 1] from rfl, List.foldl_cons, List.foldl_nil]
    fin_cases r
    · rw [DistState.cell_putCell_ne _ (by simp [recvOffAddr]), DistState.cell_putCell_ne _ (by simp [recvOffAddr])]
      fin_cases src
      · rw [DistState.cell_putCell_ne _ (by simp [recvOffAddr])]; exact DistState.cell_putCell _ _ _
      · exact DistState.cell_putCell _ _ _
    · fin_cases src
      · rw [DistState.cell_putCell_ne _ (by simp [recvOffAddr])]; exact DistState.cell_putCell _ _ _
      · exact DistState.cell_putCell _ _ _
  refine ⟨⟨fun r k => ?_, fun r pid => ?_⟩, fun r pid => ?_, fun col => ?_, fun col => ?_, fun col => ?_, fun col => ?_, hRO⟩
  · unfold k6WitnessCompact
    rw [hfold_ne _ _ _ _ _ (fun x _ h => (bufReg_ne (s₁ := "send_splits_cumsum") (s₂ := "send_tensor")) (congrArg Addr.region h)),
      hfold_ne _ _ _ _ _ (fun x _ h => (bufReg_ne (s₁ := "send_splits_cumsum") (s₂ := "send_tensor")) (congrArg Addr.region h)),
      hfold_ne _ _ _ _ _ (fun x _ h => (bufReg_ne (s₁ := "send_splits_cumsum") (s₂ := "send_tensor")) (congrArg Addr.region h)),
      hfold_ne _ _ _ _ _ (fun x _ h => (bufReg_ne (s₁ := "send_splits_cumsum") (s₂ := "send_tensor")) (congrArg Addr.region h)),
      hfold2_ne _ _ _ _ _ _ (fun x _ y _ h => (bufReg_ne (s₁ := "send_splits_cumsum") (s₂ := "signal")) (congrArg Addr.region h)),
      hfold2_ne _ _ _ _ _ _ (fun x _ y _ h => (bufReg_ne (s₁ := "send_splits_cumsum") (s₂ := "recv_offset")) (congrArg Addr.region h))]
    simp only [show List.range 2 = [0, 1] from rfl, List.foldl_cons, List.foldl_nil]
    fin_cases r
    · rw [hfold_ne _ _ _ _ _ (fun x _ h => by simp [cumsumAddr] at h)]
      exact hfold_eq 7 (cumsumAddr 0) _ _ k.val k.isLt (fun i j _ _ h => by simp [cumsumAddr] at h; exact h)
    · exact hfold_eq 7 (cumsumAddr 1) _ _ k.val k.isLt (fun i j _ _ h => by simp [cumsumAddr] at h; exact h)
  · have hs := hd.2.2.2.2.2 pid r 3
    change dispFin.cell (splitsDstAddr r.val (pid.val * 4 + 3)) = _ at hs
    rw [hRO r pid, hs]
    fin_cases r <;> fin_cases pid <;> rfl
  · unfold k6WitnessCompact
    rw [hfold_ne _ _ _ _ _ (fun x _ h => (bufReg_ne (s₁ := "signal") (s₂ := "send_tensor")) (congrArg Addr.region h)),
      hfold_ne _ _ _ _ _ (fun x _ h => (bufReg_ne (s₁ := "signal") (s₂ := "send_tensor")) (congrArg Addr.region h)),
      hfold_ne _ _ _ _ _ (fun x _ h => (bufReg_ne (s₁ := "signal") (s₂ := "send_tensor")) (congrArg Addr.region h)),
      hfold_ne _ _ _ _ _ (fun x _ h => (bufReg_ne (s₁ := "signal") (s₂ := "send_tensor")) (congrArg Addr.region h))]
    simp only [show List.range 2 = [0, 1] from rfl, List.foldl_cons, List.foldl_nil]
    fin_cases r
    · rw [DistState.cell_putCell_ne _ (by simp [sigAddr]), DistState.cell_putCell_ne _ (by simp [sigAddr])]
      fin_cases pid
      · rw [DistState.cell_putCell_ne _ (by simp [sigAddr])]; exact DistState.cell_putCell _ _ _
      · exact DistState.cell_putCell _ _ _
    · fin_cases pid
      · rw [DistState.cell_putCell_ne _ (by simp [sigAddr])]; exact DistState.cell_putCell _ _ _
      · exact DistState.cell_putCell _ _ _
  · unfold k6WitnessCompact
    rw [hfold_ne _ _ _ _ _ (fun x _ h => by simp [sendAddr] at h),
      hfold_ne _ _ _ _ _ (fun x hx h => by simp [sendAddr] at h; have := col.isLt; omega),
      hfold_ne _ _ _ _ _ (fun x hx h => by simp [sendAddr] at h; have := col.isLt; omega)]
    simpa using hfold_eq 8 (sendAddr 0) (fun c => dispFin.cell (dataDstAddr 0 c)) _ col.val col.isLt
      (fun i j _ _ h => by simp [sendAddr] at h; exact h)
  · unfold k6WitnessCompact
    rw [hfold_ne _ _ _ _ _ (fun x _ h => by simp [sendAddr] at h),
      hfold_ne _ _ _ _ _ (fun x hx h => by simp [sendAddr] at h; have := col.isLt; omega)]
    simpa [show 1 * 8 + col.val = 8 + col.val by omega, show 2 * 8 + col.val = 16 + col.val by omega] using
      hfold_eq 8 (fun c => sendAddr 0 (8 + c)) (fun c => dispFin.cell (dataDstAddr 0 (16 + c))) _ col.val col.isLt
        (fun i j _ _ h => by simp [sendAddr] at h; omega)
  · unfold k6WitnessCompact
    rw [hfold_ne _ _ _ _ _ (fun x _ h => by simp [sendAddr] at h)]
    simpa [show 2 * 8 + col.val = 16 + col.val by omega, show 3 * 8 + col.val = 24 + col.val by omega] using
      hfold_eq 8 (fun c => sendAddr 0 (16 + c)) (fun c => dispFin.cell (dataDstAddr 0 (24 + c))) _ col.val col.isLt
        (fun i j _ _ h => by simp [sendAddr] at h; omega)
  · unfold k6WitnessCompact
    simpa using hfold_eq 8 (sendAddr 1) (fun c => dispFin.cell (dataDstAddr 1 c)) _ col.val col.isLt
      (fun i j _ _ h => by simp [sendAddr] at h; exact h)

/-- Concrete 32-value BF16 round-trip witness (`1..32` across 2 ranks × 2 rows × 8 columns)
exercising the full asymmetric 1/1/2/0 routing table through both wrapped launches. -/
theorem k6_concrete_roundTrip_witness :
    ∃ (dispSched combSched : Schedule)
      (dispFin : Config (RPC (k6DispatchRawLaunch k6StdCells)))
      (combFin : Config (RPC (k6CombineRawLaunch k6StdCells))),
      Run (k6DispatchLaunch k6StdCells) ((k6DispatchLaunch k6StdCells).initial k6WitnessDispInit) dispSched dispFin ∧
      Complete dispFin ∧ ¬ DataRace (k6DispatchLaunch k6StdCells) dispFin.history ∧
      Run (k6CombineLaunch k6StdCells) ((k6CombineLaunch k6StdCells).initial (k6WitnessCompact dispFin.mem)) combSched combFin ∧
      Complete combFin ∧ ¬ DataRace (k6CombineLaunch k6StdCells) combFin.history ∧
      K6DoneSignals combFin.mem ∧
      (∀ r : Fin 2, ∀ off : Fin 16, combFin.mem.cell (dataDstAddr r.val off.val) = k6WitnessCell r.val off.val) := by
  obtain ⟨hMeta, hIn, hFresh, hCells⟩ := k6WitnessDispInit_valid
  obtain ⟨hDispImp, dispSched, dispFin, hDispRun, hDispComp, hDispNoRace⟩ :=
    k6_dispatch_implementsAll_completes k6StdCells k6WitnessDispInit hMeta hIn hFresh
  have hDispRes := hDispImp.2 dispSched dispFin hDispRun hDispComp
  have hCmp := k6WitnessCompact_valid hDispRes
  have hCombIn := k6CombineInputs_of_compacted hIn hDispRes hCmp
  obtain ⟨_, combSched, combFin, hCombRun, hCombComp, hCombNoRace⟩ :=
    k6_combine_implementsAll_completes k6StdCells (k6WitnessCompact dispFin.mem) hCmp.1 hCombIn hCmp.2.1
  have hRT := k6_roundTrip_correct k6StdCells hMeta hIn hFresh hDispRun hDispComp hCmp hCombRun hCombComp
  refine ⟨dispSched, combSched, dispFin, combFin, hDispRun, hDispComp, hDispNoRace,
    hCombRun, hCombComp, hCombNoRace, hRT.1, fun r off => (hRT.2 r off).trans (hCells r off)⟩

/-! #### AST Negative Controls (Raw + Wrapped): GPU Scope & Volatile Wait -/

/-- Shared negative-control proof for Dispatch AST mutants (`k6DispatchSpecGpu` and
`k6DispatchSpecVolatile`): executes `(0, 1)` up to its `T.st(..., dst_pe=1)` on `sigAddr 1 0`
at history index `i`, then `(1, 0)` up to its `T.wait_eq(...)` on `sigAddr 1 0` at history index `j > i`.
Because no `DirectHB` edge can cross the thread partition `split = i + 1` when `sm`/`wm` fail
`Mode.Pairs` and `Mode.AtomicFor`, `(i, j)` is a reachable S4 `DataRace` on `sigAddr 1 0`! -/
private theorem k6Disp_raw_neg_of_bad_modes {p : Program} {w : CellWrites}
    {sScope wScope wSem : String} {sm wm : Dist.Mode}
    (hargs : ∀ r pid : Fin 2, k6ArgsOf p r.val pid.val = .ok (k6DispArgsVal r.val pid.val))
    (huni : Nested.uniformCheck (k6BodyOf p) = .ok ())
    (hbody : k6BodyOf p = k6ParamBody 0 sScope wScope wSem)
    (hunroll : ∀ r pid : Fin 2,
      (Unroll.unrollStart <$> (k6DispArgsVal r.val pid.val).initialCursor k6Layout
        (k6ParamBody 0 sScope wScope wSem) [`signal] none) =
      .ok (k6InitCursor (k6DispArgsVal r.val pid.val) r.val 0 sScope wScope wSem))
    (hlowSt : ∀ r pid : Fin 2,
      Mem.lower .tileScale71e7145 .st sScope "release" (MemCut.args (k6Thread r.val pid.val) (sigAddr pid.val r.val)) =
        some (.lanes [[.access .store (sigAddr pid.val r.val) sm]]))
    (hlowWt : ∀ r pid : Fin 2,
      Comm.lowerWait .eq wScope wSem { MemCut.args (k6Thread r.val pid.val) (sigAddr r.val pid.val) with value := 2 } =
        some (.events [.wait (.word (sigAddr r.val pid.val)) .eq 2 wm]))
    (hNotAtomic : ¬ Mode.AtomicFor (k6Thread 0 1) (k6Thread 1 0) sm wm)
    (hNotPairs : ¬ Mode.Pairs .global (sigAddr 1 0) (k6Thread 0 1) (k6Thread 1 0) sm wm)
    (init : DistState)
    (hMeta : K6DispatchMeta init) (hIn : K6DispatchInputs init) (hFresh : K6FreshSignals init) :
    ¬ DRF (k6RawLaunchOf p w) init := by
  let acts := fun r pid : Fin 2 => k6DispActs sm wm r.val pid.val
  let wrs := fun r pid : Fin 2 => k6DispInitWrites r.val pid.val
  let rds := fun r : Fin 2 => k6DispInitReads r.val
  have hifAll : ∀ r pid : Fin 2, ∃ c0,
      (k6RawLaunchOf p w).start (k6Thread r.val pid.val) = some (.ok c0) ∧
      InitFollows K6DispatchMeta (rds r) (wrs r pid)
        ((k6RawLaunchOf p w).program (k6Thread r.val pid.val)) (k6Thread r.val pid.val)
        (.ok c0) (acts r pid) :=
    fun r pid => k6_disp_initFollows hargs huni hbody hunroll hlowSt hlowWt r pid
  have hmetaRO : ∀ σ : DistState, (∀ q, k6WriteOwner Bool.true q = none → σ.cell q = init.cell q) → K6DispatchMeta σ :=
    fun σ hro r k => by rw [hro _ (k6WriteOwner_cumsum Bool.true r.val k.val)]; exact hMeta r k
  have hrdsG : ∀ r pid : Fin 2, ∀ q ∈ rds r, AccessibleAt k6Symm (k6Thread r.val pid.val) q := by
    intro r pid q ⟨k, hk⟩; subst hk; exact ⟨trivial, Or.inl rfl⟩
  have hwrsG : ∀ r pid : Fin 2, ∀ kv ∈ wrs r pid,
      k6WriteOwner Bool.true kv.1 = some (r, pid) ∧ AccessibleAt k6Symm (k6Thread r.val pid.val) kv.1 := by
    intro r pid kv hkv
    simp only [wrs, k6DispInitWrites, List.mem_cons, List.not_mem_nil, or_false] at hkv
    rcases hkv with rfl | rfl | rfl | rfl
    · exact ⟨k6WriteOwner_splitsSrc_disp r pid 0, ⟨trivial, Or.inl rfl⟩⟩
    · exact ⟨k6WriteOwner_splitsSrc_disp r pid 1, ⟨trivial, Or.inl rfl⟩⟩
    · exact ⟨k6WriteOwner_splitsSrc_disp r pid 2, ⟨trivial, Or.inl rfl⟩⟩
    · exact ⟨k6WriteOwner_splitsSrc_disp r pid 3, ⟨trivial, Or.inl rfl⟩⟩
  have hsegA := k6Raw_segAgent (w := w) hargs k6DispArgsVal_agent
  have hinitDet : K6DetState Bool.true p w K6DispatchMeta rds wrs acts init (fun _ _ => 0) (fun _ _ => Bool.false)
      ((k6RawLaunchOf p w).initial init) := by
    refine ⟨rfl, fun o ho => by simp [Launch.initial] at ho,
      fun a ha => by simp [Launch.initial, k6Raw_start_eq_none_of_not_thread ha],
      fun r pid => ⟨fun h => (nomatch h), fun _ => ?_⟩, fun q => ?_⟩
    · obtain ⟨c0, hst, hif⟩ := hifAll r pid
      simp only [Launch.initial, hst, Option.map_some]
      exact ⟨by simp, .initReady hif⟩
    · cases k6WriteOwner Bool.true q <;> rfl
  have hcpNoSync : ∀ (s d : Addr) (n : Nat) (x : K6Act), x ∈ k6CopyActs s d n →
      (∀ c ph, x ≠ .syncBump c ph) ∧ (∀ c ph, x ≠ .syncWait c ph) ∧ (∀ a v m, x ≠ .waitSig a v m) := by
    intro s d n x hx; rw [mem_k6CopyActs] at hx
    rcases hx with ⟨_, _, rfl | rfl⟩ <;> exact ⟨fun _ _ h => (nomatch h), fun _ _ h => (nomatch h), fun _ _ _ h => (nomatch h)⟩
  have hdispShape : ∀ r pid : Fin 2,
      acts r pid =
        ((List.range (k6DispCumsum r.val (3 * pid.val + 3) - k6DispCumsum r.val (3 * pid.val)).toNat).flatMap fun row =>
            k6CopyActs (sendAddr r.val (((k6DispCumsum r.val (3 * pid.val)).toNat + row) * 8))
              (dataSrcAddr r.val (((k6DispCumsum r.val (3 * pid.val)).toNat + row) * 8)) 8) ++
        [.syncBump (k6Cta r.val pid.val) 0, .syncWait (k6Cta r.val pid.val) 1] ++
        (((List.range (k6DispCumsum r.val (3 * pid.val + 3) - k6DispCumsum r.val (3 * pid.val)).toNat).flatMap fun row =>
            k6CopyActs (dataSrcAddr r.val (((k6DispCumsum r.val (3 * pid.val)).toNat + row) * 8))
              (dataDstAddr pid.val ((r.val * 2 + row) * 8)) 8) ++
          k6CopyActs (splitsSrcAddr r.val (pid.val * 4)) (splitsDstAddr pid.val (r.val * 4)) 4) ++
        [.syncBump (k6Cta r.val pid.val) 2, .syncWait (k6Cta r.val pid.val) 3, .storeSig (sigAddr pid.val r.val) 2 sm] ++
        [.waitSig (sigAddr r.val pid.val) 2 wm, .syncBump (k6Cta r.val pid.val) 4, .syncWait (k6Cta r.val pid.val) 5] := by
    intro r pid; simp [acts, k6DispActs, k6SyncActs, k6ExitActs, List.append_assoc]
  -- Step 1: Run `(0, 1)` for 45 actions (indices `0..44`, ending on `storeSig (sigAddr 1 0) 2 sm` at index 44!)
  obtain ⟨sc1, s1, hrun1, hdet1, _, tail1, hh1, _, htail1Prop, hlast1⟩ :=
    k6Det_run_steps hmetaRO hrdsG hwrsG (k6ActGood_disp sm wm)
      (fun r pid => (k6Sim_disp_props init hIn hFresh sm wm r pid).1) hsegA
      0 1 45 (fun _ _ => 0) (fun _ _ => Bool.false) ((k6RawLaunchOf p w).initial init) hinitDet rfl
      (by simp [k6DispActs, k6DispCumsum, k6CopyActs, k6SyncActs, k6ExitActs]) (by
        intro k _ hk
        have hpc := hdispShape 0 1 ▸ k6PreCond_of_shape (cta := k6Cta 0 1) (sAct := .storeSig (sigAddr 1 0) 2 sm)
          (pre1 := (List.range (k6DispCumsum 0 (3 * 1 + 3) - k6DispCumsum 0 (3 * 1)).toNat).flatMap fun row =>
              k6CopyActs (sendAddr 0 (((k6DispCumsum 0 (3 * 1)).toNat + row) * 8))
                (dataSrcAddr 0 (((k6DispCumsum 0 (3 * 1)).toNat + row) * 8)) 8)
          (pre2 := ((List.range (k6DispCumsum 0 (3 * 1 + 3) - k6DispCumsum 0 (3 * 1)).toNat).flatMap fun row =>
              k6CopyActs (dataSrcAddr 0 (((k6DispCumsum 0 (3 * 1)).toNat + row) * 8))
                (dataDstAddr 1 ((0 * 2 + row) * 8)) 8) ++
            k6CopyActs (splitsSrcAddr 0 (1 * 4)) (splitsDstAddr 1 (0 * 4)) 4)
          (suf := [.waitSig (sigAddr 0 1) 2 wm, .syncBump (k6Cta 0 1) 4, .syncWait (k6Cta 0 1) 5])
          (fun x hx => by simp only [List.mem_flatMap, List.mem_range] at hx; rcases hx with ⟨_, _, hx⟩; exact hcpNoSync _ _ _ _ hx)
          (fun x hx => by simp only [List.mem_append, List.mem_flatMap, List.mem_range] at hx; rcases hx with ⟨_, _, hx⟩ | hx <;> exact hcpNoSync _ _ _ _ hx)
          ⟨by rintro _ _ ⟨⟩, by rintro _ _ ⟨⟩, by rintro _ _ _ ⟨⟩⟩
          k (by simp [k6DispCumsum, k6CopyActs] at *; omega)
        exact ⟨hpc.1, fun c ph h => ⟨(hpc.2.1 c ph h).1, Nat.le_trans (hpc.2.1 c ph h).2 (by simp only [Nat.sub_zero, List.drop_zero]; exact Nat.le_add_left _ _)⟩,
          fun a v m h => absurd h (hpc.2.2 a v m)⟩)
  -- Check `s1.mem.cell (sigAddr 1 0) = .of .nat 2`
  have hsig10 : s1.mem.cell (sigAddr 1 0) = .of .nat 2 := by
    have hm := hdet1.memEq (sigAddr 1 0)
    have hwo := k6WriteOwner_sig Bool.true 1 0
    simp only [Fin.val_one, Fin.val_zero] at hwo
    rw [hwo] at hm
    simp only [and_self, ↓reduceIte, Nat.zero_lt_succ, decide_true] at hm
    have hsp : k6DispActs sm wm 0 1 = (k6DispActs sm wm 0 1).take 45 ++
        [.waitSig (sigAddr 0 1) 2 wm, .syncBump (k6Cta 0 1) 4, .syncWait (k6Cta 0 1) 5] := rfl
    have hfull := (k6Sim_disp_props init hIn hFresh sm wm 0 1).2.2
    simp only [Fin.val_zero, Fin.val_one] at hfull
    rw [k6SimThread, if_pos rfl] at hfull hm
    rw [hsp, k6SimList_append] at hfull
    rw [hm]; simpa [k6SimList, k6SimAct] using hfull
  -- Step 2: Run `(1, 0)` for 78 actions (indices `0..77`, ending on `waitSig (sigAddr 1 0) 2 wm` at index 77!)
  obtain ⟨sc2, s2, hrun2, hdet2, _, tail2, hh2, _, htail2Prop, hlast2⟩ :=
    k6Det_run_steps hmetaRO hrdsG hwrsG (k6ActGood_disp sm wm)
      (fun r pid => (k6Sim_disp_props init hIn hFresh sm wm r pid).1) hsegA
      1 0 78 _ (fun _ _ => Bool.false) s1 hdet1 rfl
      (by simp [k6DispActs, k6DispCumsum, k6CopyActs, k6SyncActs, k6ExitActs]) (by
        intro k _ hk
        have hzero : (if (1 : Fin 2) = 0 ∧ (0 : Fin 2) = 1 then 45 else 0) = 0 := rfl
        rw [hzero] at hk ⊢
        by_cases hk77 : k < 77
        · have hpc := hdispShape 1 0 ▸ k6PreCond_of_shape (cta := k6Cta 1 0) (sAct := .storeSig (sigAddr 0 1) 2 sm)
            (pre1 := (List.range (k6DispCumsum 1 (3 * 0 + 3) - k6DispCumsum 1 (3 * 0)).toNat).flatMap fun row =>
                k6CopyActs (sendAddr 1 (((k6DispCumsum 1 (3 * 0)).toNat + row) * 8))
                  (dataSrcAddr 1 (((k6DispCumsum 1 (3 * 0)).toNat + row) * 8)) 8)
            (pre2 := ((List.range (k6DispCumsum 1 (3 * 0 + 3) - k6DispCumsum 1 (3 * 0)).toNat).flatMap fun row =>
                k6CopyActs (dataSrcAddr 1 (((k6DispCumsum 1 (3 * 0)).toNat + row) * 8))
                  (dataDstAddr 0 ((1 * 2 + row) * 8)) 8) ++
              k6CopyActs (splitsSrcAddr 1 (0 * 4)) (splitsDstAddr 0 (1 * 4)) 4)
            (suf := [.waitSig (sigAddr 1 0) 2 wm, .syncBump (k6Cta 1 0) 4, .syncWait (k6Cta 1 0) 5])
            (fun x hx => by simp only [List.mem_flatMap, List.mem_range] at hx; rcases hx with ⟨_, _, hx⟩; exact hcpNoSync _ _ _ _ hx)
            (fun x hx => by simp only [List.mem_append, List.mem_flatMap, List.mem_range] at hx; rcases hx with ⟨_, _, hx⟩ | hx <;> exact hcpNoSync _ _ _ _ hx)
            ⟨by rintro _ _ ⟨⟩, by rintro _ _ ⟨⟩, by rintro _ _ _ ⟨⟩⟩
            k (by simp [k6DispCumsum, k6CopyActs] at *; omega)
          exact ⟨hpc.1, fun c ph h => ⟨(hpc.2.1 c ph h).1, Nat.le_trans (hpc.2.1 c ph h).2 (by simp only [Nat.sub_zero, List.drop_zero]; exact Nat.le_add_left _ _)⟩,
            fun a v m h => absurd h (hpc.2.2 a v m)⟩
        · have hkEq : k = 77 := by omega
          subst hkEq
          have hget77 : (acts 1 0)[77]? = some (.waitSig (sigAddr 1 0) 2 wm) := rfl
          rw [hget77]
          refine ⟨fun _ _ h => (nomatch h), fun _ _ h => (nomatch h), fun sigP val wm' h => ?_⟩
          cases h
          refine ⟨hsig10, fun j _ hj => ?_, fun _ => ?_⟩
          · refine ⟨fun d hd heq => ?_, fun d v m' hm heq => ?_⟩
            · have hg := k6ActGood_disp sm wm 1 0 _ (List.mem_of_getElem? hd)
              exact hg.2.1 (by rw [heq]; rfl)
            · have hg := k6ActGood_disp sm wm 1 0 _ (List.mem_of_getElem? hm)
              rw [hg.1] at heq; simp [sigAddr] at heq
          · simp only [wrs, k6DispInitWrites, List.map, List.mem_cons, List.not_mem_nil, or_false, not_or]
            refine ⟨?_, ?_, ?_, ?_⟩ <;> (intro h; exact (bufReg_ne (s₁ := "signal") (s₂ := "splits_src")) (congrArg Addr.region h)))
  -- Extract the exact `(i, j)` occurrences in `s2.history = tail1 ++ tail2`
  have hs1Hist : s1.history = tail1 := by simpa [Launch.initial] using hh1
  have hs2Hist : s2.history = tail1 ++ tail2 := by rw [hh2, hs1Hist]
  obtain ⟨act1, e1, d1, p1, hget1, hmat1, hidx1⟩ := hlast1 (by decide)
  obtain ⟨act2, e2, d2, p2, hget2, hmat2, hidx2⟩ := hlast2 (by decide)
  have hact1Eq : act1 = .storeSig (sigAddr 1 0) 2 sm := by
    have : (acts 0 1)[44]? = some (.storeSig (sigAddr 1 0) 2 sm) := rfl
    rw [this] at hget1; exact (Option.some.inj hget1).symm
  have hact2Eq : act2 = .waitSig (sigAddr 1 0) 2 wm := by
    have : (acts 1 0)[77]? = some (.waitSig (sigAddr 1 0) 2 wm) := rfl
    have hzero : (if (1 : Fin 2) = 0 ∧ (0 : Fin 2) = 1 then 45 else 0) + 78 - 1 = 77 := rfl
    rw [hzero, this] at hget2; exact (Option.some.inj hget2).symm
  rw [hact1Eq] at hmat1; rcases hmat1 with ⟨rfl, rfl⟩
  rw [hact2Eq] at hmat2; rcases hmat2 with ⟨rfl, rfl⟩
  have hlen1Pos : 0 < tail1.length := by
    by_contra hz
    have hnil : tail1 = [] := List.eq_nil_of_length_eq_zero (by omega)
    rw [hs1Hist, hnil] at hidx1; simp at hidx1
  have hlen2Pos : 0 < tail2.length := by
    by_contra hz
    have hnil : tail2 = [] := List.eq_nil_of_length_eq_zero (by omega)
    rw [hs2Hist, hnil, List.append_nil] at hidx2
    rw [hs1Hist] at hidx1; rw [hidx1] at hidx2; simp at hidx2
  let i := tail1.length - 1
  let j := s2.history.length - 1
  have hilt : i < tail1.length := by omega
  have hij : i < j := by dsimp only [i, j]; rw [hs2Hist, List.length_append]; omega
  have hiAt : s2.history[i]? = some (.issued (k6Thread 0 1) ⟨k6Thread 0 1, .access .store (sigAddr 1 0) sm, .store (.of .nat 2)⟩) := by
    rw [hs2Hist, List.getElem?_append_left hilt, ← hs1Hist]; dsimp only [i]; rw [← hs1Hist]; simpa using hidx1
  have hjAt : s2.history[j]? = some (.issued (k6Thread 1 0) ⟨k6Thread 1 0, .wait (.word (sigAddr 1 0)) .eq 2 wm, .noValue⟩) := hidx2
  -- Prove NO `DirectHB` edge crosses `split := tail1.length`!
  have hNoCross : ∀ a b, DirectHB (k6RawLaunchOf p w) s2.history (sigAddr 1 0) a b →
      a < tail1.length → b < tail1.length := by
    intro a b hdhb ha
    by_contra hge
    have hge' : tail1.length ≤ b := by omega
    obtain ⟨x, y, hxAt, hyAt, hab, hcases⟩ := hdhb
    have hxMem : x ∈ tail1 := by
      rw [hs2Hist, List.getElem?_append_left ha] at hxAt; exact List.mem_of_getElem? hxAt
    have hyMem : y ∈ tail2 := by
      rw [hs2Hist, List.getElem?_append_right hge'] at hyAt; exact List.mem_of_getElem? hyAt
    obtain ⟨hpx, hox, hndelx, _, hbumpx, hevx⟩ := htail1Prop x hxMem
    obtain ⟨hpy, hoy, hndely, _, _, hevy⟩ := htail2Prop y hyMem
    rcases hcases with ⟨ag, h1, h2⟩ | hround | ⟨ag, tr, _, hdel⟩ | ⟨ax, ay, c, m, hex, hey, hrel, hrf, hsync⟩ | hcnt | hbar | hq
    · rw [hpx] at h1; rw [hpy] at h2; cases h1; cases h2
    · -- `RoundEdge`: `k6Roster` of `(0, 1)`'s CTA only contains `k6Thread 0 1`, never `k6Thread 1 0`!
      obtain ⟨c, a0, b0, m0, m0', members, k0, _, hros, _, haMem, hbMem, _, _, _, hsrc, hdst, _⟩ := hround
      rw [hxAt] at hsrc; rw [hyAt] at hdst
      simp only [Bind.bind, Option.bind] at hsrc hdst
      have hax : a0 = k6Thread 0 1 := by
        cases x with
        | segment => simp [Occurrence.event?] at hsrc
        | issued _ em =>
          simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hsrc
          rw [← hsrc.1]; exact hox
        | delivered a' t' s' => exact absurd rfl (hndelx a' t' s')
      have hby : b0 = k6Thread 1 0 := by
        cases y with
        | segment => simp [Occurrence.event?] at hdst
        | issued _ em =>
          simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hdst
          rw [← hdst.1]; exact hoy
        | delivered a' t' s' => exact absurd rfl (hndely a' t' s')
      subst hax; subst hby
      unfold k6RawLaunchOf Unroll.threadLaunchWithPutBlock Unroll.threadLaunchWith Unroll.threadLaunch
        Nested.threadLaunch Scale.threadLaunch k6Env k6Roster at hros
      cases c with
      | phase cta id =>
        rcases cta with ⟨rr, blk⟩
        cases blk with
        | nil => cases hros
        | cons pp blk' =>
          cases blk' with
          | nil =>
            dsimp only at hros
            split at hros
            · injection hros with hm; subst hm
              simp only [List.mem_singleton] at haMem hbMem
              rw [← haMem] at hbMem; cases hbMem
            · cases hros
          | cons _ _ => cases hros
      | _ => cases hros
    · exact absurd hdel (hndely ag tr a)
    · -- `SyncEdge` + `ReadsFrom`: the only non-barrier `releaseOf?` in `tail1` is `storeSig (sigAddr 1 0) 2 sm`!
      rcases ax with ⟨axa, axe⟩; rcases ay with ⟨aya, aye⟩; dsimp only at *
      have haxEq : axa = k6Thread 0 1 := by
        cases x with
        | segment => simp [Occurrence.event?] at hex
        | issued _ em => simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hex; rw [← hex.1]; exact hox
        | delivered a' t' s' => exact absurd rfl (hndelx a' t' s')
      have hayEq : aya = k6Thread 1 0 := by
        cases y with
        | segment => simp [Occurrence.event?] at hey
        | issued _ em => simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hey; rw [← hey.1]; exact hoy
        | delivered a' t' s' => exact absurd rfl (hndely a' t' s')
      obtain ⟨kx, _, hkxLt, actx, dx, px0, hgetx, hmatx⟩ := hevx axe (by simpa [← haxEq] using hex)
      obtain ⟨ky, _, hkyLt, acty, dy, py0, hgety, hmaty⟩ := hevy aye (by simpa [← hayEq] using hey)
      obtain ⟨c', m1, m2, hrel', hacq', hpairs⟩ := hsync
      rw [hrel] at hrel'; injection hrel' with hcm; injection hcm with hcEq hmEq; subst hcEq; subst hmEq
      -- Inspect `actx`: `releaseOf? = some (c, m)` with `¬ c.IsBarrier` forces `actx = .putStore` or `.storeSig`
      cases actx with
      | putLoad _ => rcases hmatx with ⟨rfl, _⟩; simp [Event.releaseOf?, AccessKind.writes] at hrel
      | syncWait _ ph =>
        rcases hmatx with ⟨rfl, _⟩; unfold SyncCut.half at hrel; split at hrel <;> simp [Event.releaseOf?] at hrel
        rcases hrel with ⟨rfl, _⟩; exact hrf.2.2 (by simp [SyncCut.phaseObject, Counter.IsBarrier])
      | syncBump _ ph =>
        rcases hmatx with ⟨rfl, _⟩; unfold SyncCut.half at hrel; split at hrel <;> simp [Event.releaseOf?] at hrel
        rcases hrel with ⟨rfl, _⟩; exact hrf.2.2 (by simp [SyncCut.phaseObject, Counter.IsBarrier])
      | waitSig _ _ _ => rcases hmatx with ⟨rfl, _⟩; simp [Event.releaseOf?] at hrel
      | putStore _ =>
        rcases hmatx with ⟨_, _, rfl, _⟩
        simp [Event.releaseOf?, AccessKind.writes] at hrel
        rcases hrel with ⟨_, rfl⟩
        simp [Mode.Pairs] at hpairs
      | storeSig sigPx valx smx =>
        rcases hmatx with ⟨rfl, _⟩
        simp [Event.releaseOf?, AccessKind.writes] at hrel
        rcases hrel with ⟨rfl, rfl⟩
        have hgx := k6ActGood_disp sm wm 0 1 _ (List.mem_of_getElem? hgetx)
        rcases hgx with ⟨rfl, rfl, -⟩
        -- `actx` is on `.word (sigAddr 1 0)` with mode `smx = sm`!
        have hsmxEq : smx = sm := by
          have hxMemActs := List.mem_of_getElem? hgetx
          simp only [k6DispActs, List.mem_append, List.mem_flatMap, List.mem_range,
            mem_k6CopyActs, mem_k6SyncActs, mem_k6ExitActs] at hxMemActs
          rcases hxMemActs with ((((⟨_, _, _, _, h' | h'⟩ | (h' | h')) | ⟨_, _, _, _, h' | h'⟩) | ⟨_, _, h' | h'⟩) |
              (h' | h' | h' | h' | h' | h')) <;> first | (cases h'; rfl) | cases h'
        subst hsmxEq
        -- Now inspect `acty`: `acquireOf? = some (.word (sigAddr 1 0), m2)` forces `acty = .waitSig (sigAddr 1 0) 2 wm`!
        cases acty with
        | putStore _ => rcases hmaty with ⟨_, _, rfl, _⟩; simp [Event.acquireOf?, AccessKind.reads] at hacq'
        | storeSig _ _ _ => rcases hmaty with ⟨rfl, _⟩; simp [Event.acquireOf?, AccessKind.reads] at hacq'
        | syncBump _ ph =>
          rcases hmaty with ⟨rfl, _⟩; unfold SyncCut.half at hacq'; split at hacq' <;>
            simp [Event.acquireOf?, SyncCut.phaseObject] at hacq'
        | syncWait _ ph =>
          rcases hmaty with ⟨rfl, _⟩; unfold SyncCut.half at hacq'; split at hacq' <;>
            simp [Event.acquireOf?, SyncCut.phaseObject] at hacq'
        | putLoad _ =>
          rcases hmaty with ⟨rfl, _⟩; simp [Event.acquireOf?, AccessKind.reads] at hacq'
          rcases hacq' with ⟨_, rfl⟩; simp [Mode.Pairs] at hpairs
        | waitSig sigPy valy wmy =>
          rcases hmaty with ⟨rfl, _⟩
          simp [Event.acquireOf?] at hacq'
          rcases hacq' with ⟨_, rfl⟩
          have hwmyEq : wmy = wm := by
            have hyMemActs := List.mem_of_getElem? hgety
            simp only [k6DispActs, List.mem_append, List.mem_flatMap, List.mem_range,
              mem_k6CopyActs, mem_k6SyncActs, mem_k6ExitActs] at hyMemActs
            rcases hyMemActs with ((((⟨_, _, _, _, h' | h'⟩ | (h' | h')) | ⟨_, _, _, _, h' | h'⟩) | ⟨_, _, h' | h'⟩) |
                (h' | h' | h' | h' | h' | h')) <;> first | (cases h'; rfl) | cases h'
          subst hwmyEq
          rw [haxEq, hayEq] at hpairs
          exact hNotPairs hpairs
    · -- `CountingEdge`: requires `event.bump? = some ⟨c, .add, ...⟩` with `¬ c.IsBarrier` — impossible in `tail1`!
      obtain ⟨_, ev, _, c, amt, bm, _, _, _, _, hsrc, hbmp, _, _, hnb, _⟩ := hcnt
      rw [hxAt] at hsrc
      simp only [Bind.bind, Option.bind] at hsrc
      have hbc := hbumpx ⟨c, .add, amt, bm⟩ c (by simp only [Bind.bind, Option.bind, hsrc, hbmp]) rfl
      exact hnb hbc
    · obtain ⟨a', t', s', hdel⟩ := BarrierCompletionEdge.delivered hbar
      rw [hxAt] at hdel; injection hdel with hdel'; exact hndelx a' t' s' hdel'
    · obtain ⟨a', t', s', hdel⟩ := QuietCompletionEdge.delivered hq
      rw [hxAt] at hdel; injection hdel with hdel'; exact hndelx a' t' s' hdel'
  have hNoHBCross : ∀ a b, HB (k6RawLaunchOf p w) s2.history (sigAddr 1 0) a b →
      a < tail1.length → b < tail1.length := by
    intro a b hhb
    induction hhb with
    | single hd => exact hNoCross _ _ hd
    | tail _ hd ih => intro ha; exact hNoCross _ _ hd (ih ha)
  intro hdrf
  refine hdrf (sc1 ++ sc2) s2 (run_append hrun1 hrun2) ?_
  refine ⟨i, j, _, _, sigAddr 1 0, .store, .load, sm, wm, hij, hiAt, hjAt,
    by simp [Occurrence.access, Event.accesses], by simp [Occurrence.access, Event.accesses],
    Or.inl rfl, hNotAtomic, fun hhb => ?_⟩
  have hltJ := hNoHBCross i j hhb hilt
  dsimp only [j] at hltJ; rw [hs2Hist, List.length_append] at hltJ; omega

/-- Raw-launch AST negative control 1: weakening `scope="sys"` → `scope="gpu"` on `T.st`/`T.wait_eq`
breaks cross-rank `DRF` via a reachable S4 `DataRace` on `signal[1, 0]`. -/
theorem k6Raw_neg_scope_gpu (w : CellWrites) (init : DistState)
    (hMeta : K6DispatchMeta init) (hIn : K6DispatchInputs init) (hFresh : K6FreshSignals init) :
    ¬ DRF (k6DispatchGpuRawLaunch w) init :=
  k6Disp_raw_neg_of_bad_modes k6ArgsOf_gpu_eq k6Body_uniform_gpu k6Body_eq_gpu
    k6Disp_unrollStart_eq_gpu k6_lowerSt_gpu k6_lowerWt_gpu
    (by simp [Mode.AtomicFor, Scope.covers, k6Thread, k6Cta, Agent.rankOf])
    (by simp [Mode.Pairs, Scope.covers, k6Thread, k6Cta, Agent.rankOf])
    init hMeta hIn hFresh

/-- Wrapped-launch AST negative control 1: weakening `scope="sys"` → `scope="gpu"` breaks `DRF`. -/
theorem k6_neg_scope_gpu (w : CellWrites) (init : DistState)
    (hMeta : K6DispatchMeta init) (hIn : K6DispatchInputs init) (hFresh : K6FreshSignals init) :
    ¬ DRF (k6DispatchGpuLaunch w) init := by
  intro hdrf
  refine k6Raw_neg_scope_gpu w init hMeta hIn hFresh fun sched f' run' hrace => ?_
  obtain ⟨f, run, hR⟩ := wrap_run_rev_initial (k6DispatchGpuRawLaunch w) run'
  rw [← show f.history = f'.history from congrArg Machine.history hR.1] at hrace
  exact hdrf sched f run hrace

/-- Raw-launch AST negative control 2: weakening `semantics="acquire"` → `semantics="volatile"`
on `T.wait_eq` lowers the wait to `.plain` and breaks `DRF` via a reachable S4 `DataRace` on `signal[1, 0]`. -/
theorem k6Raw_neg_volatile_wait (w : CellWrites) (init : DistState)
    (hMeta : K6DispatchMeta init) (hIn : K6DispatchInputs init) (hFresh : K6FreshSignals init) :
    ¬ DRF (k6DispatchVolRawLaunch w) init :=
  k6Disp_raw_neg_of_bad_modes k6ArgsOf_vol_eq k6Body_uniform_vol k6Body_eq_vol
    k6Disp_unrollStart_eq_vol k6_lowerSt_sys k6_lowerWt_vol
    (by simp [Mode.AtomicFor])
    (by simp [Mode.Pairs])
    init hMeta hIn hFresh

/-- Wrapped-launch AST negative control 2: weakening `semantics="acquire"` → `semantics="volatile"`
breaks `DRF`. -/
theorem k6_neg_volatile_wait (w : CellWrites) (init : DistState)
    (hMeta : K6DispatchMeta init) (hIn : K6DispatchInputs init) (hFresh : K6FreshSignals init) :
    ¬ DRF (k6DispatchVolLaunch w) init := by
  intro hdrf
  refine k6Raw_neg_volatile_wait w init hMeta hIn hFresh fun sched f' run' hrace => ?_
  obtain ⟨f, run, hR⟩ := wrap_run_rev_initial (k6DispatchVolRawLaunch w) run'
  rw [← show f.history = f'.history from congrArg Machine.history hR.1] at hrace
  exact hdrf sched f run hrace

/-! ### 4F. Axiom Purity (`#axiomsClean`) & Trust-Assumption Pins (`#print_trust_assumptions: none`) -/

#axiomsClean k6Spec_valid
#axiomsClean k6DispatchSpecGpu_valid
#axiomsClean k6DispatchSpecVolatile_valid
#axiomsClean k6Body_uniform_disp
#axiomsClean k6Body_uniform_comb
#axiomsClean k6Body_uniform_gpu
#axiomsClean k6Body_uniform_vol
#axiomsClean k6DispatchRaw_drf
#axiomsClean k6DispatchRaw_no_fault
#axiomsClean k6DispatchRaw_post
#axiomsClean k6DispatchRaw_completes
#axiomsClean k6CombineRaw_drf
#axiomsClean k6CombineRaw_no_fault
#axiomsClean k6CombineRaw_post
#axiomsClean k6CombineRaw_completes
#axiomsClean k6Raw_roundtrip_restores_tokens
#axiomsClean k6Raw_neg_scope_gpu
#axiomsClean k6Raw_neg_volatile_wait
#axiomsClean k6_dispatch_drf
#axiomsClean k6_dispatch_no_fault
#axiomsClean k6_dispatch_post
#axiomsClean k6_dispatch_implementsAll_completes
#axiomsClean k6_combine_drf
#axiomsClean k6_combine_no_fault
#axiomsClean k6_combine_post
#axiomsClean k6_combine_implementsAll_completes
#axiomsClean k6_roundTrip_correct
#axiomsClean k6_concrete_roundTrip_witness
#axiomsClean k6_neg_scope_gpu
#axiomsClean k6_neg_volatile_wait

/--
info: Trust assumptions used by k6DispatchRaw_drf:
  none
-/
#guard_msgs in #print_trust_assumptions k6DispatchRaw_drf
/--
info: Trust assumptions used by k6CombineRaw_drf:
  none
-/
#guard_msgs in #print_trust_assumptions k6CombineRaw_drf
/--
info: Trust assumptions used by k6Raw_roundtrip_restores_tokens:
  none
-/
#guard_msgs in #print_trust_assumptions k6Raw_roundtrip_restores_tokens
/--
info: Trust assumptions used by k6Raw_neg_scope_gpu:
  none
-/
#guard_msgs in #print_trust_assumptions k6Raw_neg_scope_gpu
/--
info: Trust assumptions used by k6Raw_neg_volatile_wait:
  none
-/
#guard_msgs in #print_trust_assumptions k6Raw_neg_volatile_wait
/--
info: Trust assumptions used by k6_dispatch_implementsAll_completes:
  none
-/
#guard_msgs in #print_trust_assumptions k6_dispatch_implementsAll_completes
/--
info: Trust assumptions used by k6_combine_implementsAll_completes:
  none
-/
#guard_msgs in #print_trust_assumptions k6_combine_implementsAll_completes
/--
info: Trust assumptions used by k6_roundTrip_correct:
  none
-/
#guard_msgs in #print_trust_assumptions k6_roundTrip_correct
/--
info: Trust assumptions used by k6_concrete_roundTrip_witness:
  none
-/
#guard_msgs in #print_trust_assumptions k6_concrete_roundTrip_witness
/--
info: Trust assumptions used by k6_neg_scope_gpu:
  none
-/
#guard_msgs in #print_trust_assumptions k6_neg_scope_gpu
/--
info: Trust assumptions used by k6_neg_volatile_wait:
  none
-/
#guard_msgs in #print_trust_assumptions k6_neg_volatile_wait

end VeriTile.Bench.TileScaleTutorials.T04.Correct

