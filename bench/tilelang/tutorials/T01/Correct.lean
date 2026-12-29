import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.TileLang.Scale.ResolverProgram
import VeriTile.TileLang.Scale.Scoped
import VeriTile.Dist.Roster
import VeriTile.Meta.StatementAudit
import bench.tilelang.deepep_v1.ReachWrap
import bench.tilelang.deepep_v1.UnrollScopedReach
import bench.tilelang.tutorials.T01.References.K1NotifyWait
import Mathlib.Tactic.FinCases

/-! # TileScale Tutorial 01 (K1) — Distributed Notify-Wait Ring S4 Proof (#2774 Phase 2 PR 4)

Proves S4 safety (`SoundLaunch`, `DRF`, `NoFault`, `ImplementsAll`) and completion (`Completes`)
for the reduced 2-rank, 2-slot, **2-epoch wrap-around**, **multi-thread CTA-synchronized**
producer-consumer ring on the verbatim `tilescale { ... }` quotation
`References.K1NotifyWait.program` (a project-authored port targeting TileScale `71e71457`; the
pinned upstream TileScale tree has no such tutorial), lowered directly through the shared
per-agent TileScale front end (`Program.bind` + `ScaleArgs.ofProgram` + `Program.threadBody` +
`Unroll.threadLaunchWithPutBlock` / `Unroll.programWithPutBlock` + `PutBlockCut.resolvePutBlock`,
with zero `bench/tilelang/tutorials/Common.lean` dependency).

## Scope disclosure
- **Project-authored port & shared per-agent TileScale front end:** `References.K1NotifyWait.program`
  is specialized via `Program.bind`, its body extracted via `Program.threadBody` with launch-fact
  declarations `MemCut.declareRanks 2` and `SyncCut.declareThreads 2`, its per-thread arguments
  constructed via `ScaleArgs.ofProgram`, and its S4 launch constructed via
  `Unroll.threadLaunchWithPutBlock` (`k1RawLaunch`) wrapped by `ReachWrap.wrapLaunch` (`k1Launch`)
  for `SoundLaunch` / `ImplementsAll` (bisimilar step-for-step to `k1RawLaunch`).
- **Reduced geometry proved (16-byte aligned, multi-thread CTA sync):** 2 ranks, 2 queue slots
  (`QUEUE_SIZE = 2`), 4 inputs per rank (`NUM_INPUTS = 4`, so every queue slot is reused across
  **2 full epochs**: epoch 0 for items `0, 1` and epoch 1 for items `2, 3`), `BLOCK_SIZE = 8`
  (2 full 16-byte chunks of `float32`, `c = 16 / 4 = 4` elements/chunk), `NUM_PRODUCER_SMS = 1`,
  `NUM_CONSUMER_SMS = 1`, `THREADS = 2`, `dtype = "float32"`, `reach := .global`.
  - Thread `t = 0` executes `if tx == 0: T.wait_eq / T.st` and owns `PutBlockCut.elems 2 4 8 0 = [0, 1, 2, 3]`.
  - Thread `t = 1` skips `if tx == 0`, owns `PutBlockCut.elems 2 4 8 1 = [4, 5, 6, 7]`, and
    synchronizes with thread `t = 0` solely through the real 2-thread CTA barriers
    `T.sync_threads()` (`SyncCut.half` / `RoundEdge` under `RosterDiscipline`).
- **Zero `CountingEdge`s:** cross-rank release-acquire synchronization for both epochs (and
  slot-reuse back-pressure `consumer release 2 → producer wait 2`) uses pure CUDA `ReadsFrom` +
  `SyncEdge.hb_of_readsFrom`, composed with intra-CTA `RoundEdge` barriers for thread `t = 1`.
- **AST negative controls directly on `K1NotifyWait.program` via `Unroll.threadLaunchWithPutBlock`
  (one kind of change, applied to every matching site):**
  1. `k1_neg_scope_gpu` (and `k1Raw_neg_scope_gpu`): mutating every `scope="sys"` → `scope="gpu"`
     directly in `k1Spec` produces a reachable S4 **payload `DataRace`** on `queue_buf[1, 0]` (`¬ DRF`).
  2. `k1_neg_volatile_wait` (and `k1Raw_neg_volatile_wait`): mutating every `semantics="acquire"` →
     `semantics="volatile"` directly in `k1Spec` produces a reachable S4 **payload `DataRace`** on
     `queue_buf[1, 0]` (`¬ DRF`).

Status: UNSIGNED. Standard-axiom kernel-checked proof, zero `CountingEdge`s,
`#print_trust_assumptions` = `none`. -/
namespace VeriTile.Bench.TileScaleTutorials.T01.Correct

open Lean VeriTile VeriTile.Triton VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Dist VeriTile.Dist.Primitive
open VeriTile.Bench.DeepEP.ReachWrap
open VeriTile.Bench.DeepEP.UnrollScopedReach
open VeriTile.Bench.TileScaleTutorials.T01.References
open private scaleArg? from VeriTile.TileLang.DSL.Accepted
open private wordAt from VeriTile.TileLang.Scale.Cursor
open private checkNonLiteralSteps invokeWritesCell keywordTouchesCell argVal from VeriTile.TileLang.Scale.CursorLoop
open private intBound from VeriTile.TileLang.Exec.Stmt
open private lowerBody lowerStmt lowerPlace queryFrame from VeriTile.TileLang.Scale.ThreadLaunch
open private evalScalarInt checkedNat from VeriTile.TileLang.Scale.Args

/-! ## 1. AST Specialization, Symmetric Heap, Actors, and Shared TileScale Front-End Launch -/

/-- Region name produced by `ScaleArgs.ofProgram` for buffer identifier `n`. -/
abbrev bufReg (n : Name) : RegionName := ⟨n.toString⟩

def inAddr (r off : Nat) : Addr := ⟨.global r, bufReg `input_buf, off⟩
def outAddr (r off : Nat) : Addr := ⟨.global r, bufReg `output_buf, off⟩
def qAddr (r off : Nat) : Addr := ⟨.global r, bufReg `queue_buf, off⟩
def sigAddr (r off : Nat) : Addr := ⟨.global r, bufReg `signal_buf, off⟩

private theorem regName_ne {s₁ s₂ : String}
    (h11 : s₁ ≠ s₂ := by decide)
    (h12 : s₁ ≠ Lean.idBeginEscape.toString ++ s₂ ++ Lean.idEndEscape.toString := by decide)
    (h21 : Lean.idBeginEscape.toString ++ s₁ ++ Lean.idEndEscape.toString ≠ s₂ := by decide)
    (h22 : Lean.idBeginEscape.toString ++ s₁ ++ Lean.idEndEscape.toString ≠
           Lean.idBeginEscape.toString ++ s₂ ++ Lean.idEndEscape.toString := by decide) :
    (⟨(Lean.Name.str .anonymous s₁).toString⟩ : RegionName) ≠
      ⟨(Lean.Name.str .anonymous s₂).toString⟩ := fun h =>
  VeriTile.TileLang.DSL.atomicName_toString_ne h11 h12 h21 h22 (by injection h)

private theorem in_ne_out : bufReg `input_buf ≠ bufReg `output_buf := regName_ne
private theorem in_ne_q : bufReg `input_buf ≠ bufReg `queue_buf := regName_ne
private theorem in_ne_sig : bufReg `input_buf ≠ bufReg `signal_buf := regName_ne
private theorem out_ne_q : bufReg `output_buf ≠ bufReg `queue_buf := regName_ne
private theorem out_ne_sig : bufReg `output_buf ≠ bufReg `signal_buf := regName_ne
private theorem q_ne_sig : bufReg `queue_buf ≠ bufReg `signal_buf := regName_ne

private theorem sigAddr_eq_iff {r1 o1 r2 o2 : Nat} :
    sigAddr r1 o1 = sigAddr r2 o2 ↔ r1 = r2 ∧ o1 = o2 := by
  constructor
  · intro h
    exact ⟨Space.global.inj (congrArg Addr.space h), congrArg Addr.offset h⟩
  · rintro ⟨rfl, rfl⟩; rfl

private theorem sigAddr_ne_of_ne {r1 o1 r2 o2 : Nat} (h : r1 ≠ r2 ∨ o1 ≠ o2) :
    sigAddr r1 o1 ≠ sigAddr r2 o2 := by
  intro heq; rw [sigAddr_eq_iff] at heq
  rcases h with h1 | h2
  · exact h1 heq.1
  · exact h2 heq.2

private theorem qAddr_eq_iff {r1 o1 r2 o2 : Nat} :
    qAddr r1 o1 = qAddr r2 o2 ↔ r1 = r2 ∧ o1 = o2 := by
  constructor
  · intro h
    exact ⟨Space.global.inj (congrArg Addr.space h), congrArg Addr.offset h⟩
  · rintro ⟨rfl, rfl⟩; rfl

private theorem outAddr_eq_iff {r1 o1 r2 o2 : Nat} :
    outAddr r1 o1 = outAddr r2 o2 ↔ r1 = r2 ∧ o1 = o2 := by
  constructor
  · intro h
    exact ⟨Space.global.inj (congrArg Addr.space h), congrArg Addr.offset h⟩
  · rintro ⟨rfl, rfl⟩; rfl

/-- Standard `CellWrites` backed by `DistState.putCell` (used for the concrete witness). -/
def k1StdCells : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other s _ _ v h := DistState.cell_putCell_ne s h v
  local_frame _ _ _ a := by unfold DistState.SameLocal DistState.view; cases a <;> rfl
  commute s _ _ u v h := DistState.putCell_commute s h u v

/-- Symmetric heap for K1: `queue_buf` and `signal_buf` are symmetric; `input_buf` and `output_buf` are local. -/
def k1Symm (reg : RegionName) : Bool :=
  decide (reg = bufReg `queue_buf) || decide (reg = bufReg `signal_buf)

/-- Typed `int32` signal-word reading for `signal_buf` (used by `Cursor.resolveWait`/`resolveSt`). -/
def k1SignalRegion (_ : Addr) : Option Frontend.SignalRegion.Reading := some .int32

/-- Reduced 16-byte-aligned multi-thread specialization of verbatim `K1NotifyWait.program`:
2 ranks, 2 queue slots, 4 inputs/rank (2 wrap-around epochs), `BLOCK_SIZE = 8` (2 full 16-byte
`float32` chunks), `1` producer CTA + `1` consumer CTA, `THREADS = 2`. -/
def k1Spec? : Except String Program :=
  K1NotifyWait.program.bind
    [(`NUM_INPUTS, .integer 4), (`QUEUE_SIZE, .integer 2), (`BLOCK_SIZE, .integer 8),
     (`NUM_PRODUCER_SMS, .integer 1), (`NUM_CONSUMER_SMS, .integer 1),
     (`THREADS, .integer 2)]

def k1Spec : Program := k1Spec?.toOption.getD K1NotifyWait.program

theorem k1Spec_valid :
    k1Spec? = .ok k1Spec ∧
    k1Spec.accepted = Bool.true ∧
    k1Spec.noncoherentLoadsAccepted = Bool.true :=
  ⟨rfl, by decide +kernel, by decide +kernel⟩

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

/-- Rewrite every string keyword argument `key = oldVal` to `key = newVal` directly inside
an elaborated `VeriTile.TileLang.Program` AST (one kind of change, applied to every matching site). -/
def mutateKwString (key : Name) (oldVal newVal : String) (p : Program) : Program :=
  match p.definition with
  | .factory f macros prim ret =>
    let prim' := { prim with body := prim.body.map (mutateStmtKwFuel 32 key oldVal newVal) }
    { p with definition := .factory f macros prim' ret }
  | .direct proc =>
    let proc' := { proc with body := proc.body.map (mutateStmtKwFuel 32 key oldVal newVal) }
    { p with definition := .direct proc' }

/-- Mutated K1 AST with every `scope="sys"` downgraded to `scope="gpu"`. -/
def k1SpecGpu : Program := mutateKwString `scope "sys" "gpu" k1Spec

/-- Mutated K1 AST with every `semantics="acquire"` downgraded to `semantics="volatile"`. -/
def k1SpecVolatile : Program := mutateKwString `semantics "acquire" "volatile" k1Spec

theorem k1SpecGpu_valid :
    k1SpecGpu.accepted = Bool.true ∧ k1SpecGpu.noncoherentLoadsAccepted = Bool.true :=
  ⟨by decide +kernel, by decide +kernel⟩

theorem k1SpecVolatile_valid :
    k1SpecVolatile.accepted = Bool.true ∧ k1SpecVolatile.noncoherentLoadsAccepted = Bool.true :=
  ⟨by decide +kernel, by decide +kernel⟩

/-- Thread body extracted via `Program.threadBody` with the two TileScale launch-fact declarations
required by `MemCut` and `SyncCut` (`#num_ranks = 2`, `#block_threads = 2`). -/
def k1BodyOf (p : Program) : List Statement :=
  MemCut.declareRanks 2 :: SyncCut.declareThreads 2 ::
    (p.threadBody.toOption.map (·.code)).getD []

def k1ProdCta (r : Nat) : Cta := ⟨r, [0]⟩
def k1ConsCta (r : Nat) : Cta := ⟨r, [1]⟩
def k1Prod (r t : Nat) : Agent := .thread (k1ProdCta r) 0 t
def k1Cons (r t : Nat) : Agent := .thread (k1ConsCta r) 0 t

/-- Per-thread `ScaleArgs` built directly from `p` via `ScaleArgs.ofProgram`. -/
def k1ArgsOf (p : Program) (r pid t : Nat) : Except String ScaleArgs :=
  ScaleArgs.ofProgram p r 2 [pid] [t, 0, 0] k1Symm k1SignalRegion .triv Ops.supportConservative

/-- Active 8-thread participant map: 2 ranks × {producer CTA 0, consumer CTA 1} × 2 threads. -/
def k1ThreadsOf (p : Program) : Agent → Option ScaleArgs
  | .thread ⟨r, [pid]⟩ 0 t =>
    if r < 2 ∧ pid < 2 ∧ t < 2 then (k1ArgsOf p r pid t).toOption else none
  | _ => none

/-- Block-barrier phase object for CTA `c` (`THREADS = 2`, 1 warp). -/
def k1PhaseObj (c : Cta) : Counter := SyncCut.phaseObject c 2

/-- Roster for each CTA's 2-thread block barrier phase object. -/
def k1Roster : Counter → Option (List Agent)
  | .phase ⟨r, [pid]⟩ id =>
    if r < 2 ∧ pid < 2 ∧ id = Primitive.blockPhaseId [] 1 then
      some [.thread ⟨r, [pid]⟩ 0 0, .thread ⟨r, [pid]⟩ 0 1]
    else none
  | _ => none

/-- S4 launch environment for K1 (`reach := .global`, symmetric `queue_buf`/`signal_buf`,
1-D grid, 2-thread CTA barrier rosters). -/
def k1Env (w : CellWrites) : Dist.Launch Unit where
  program _ := ⟨fun _ => ⟨.rank 0, fun _ => none, fun _ => ∅, fun _ => ∅⟩, fun _ _ => .finish⟩
  start _ := none
  symm := k1Symm
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster := k1Roster
  cells := w

/-- Minimal 2-rank layout state passed to `Unroll.threadLaunchWithPutBlock` (`ScaleArgs.toExecFrame`
reads only `numRanks`, never any cell value). -/
def k1Layout : DistState := { DistState.single default with numRanks := 2 }

/-- Raw shared-TileScale-front-end launch built directly via `Unroll.threadLaunchWithPutBlock`
(`Unroll.programWithPutBlock` + `PutBlockCut.resolvePutBlock`) from `Program.threadBody` and
`ScaleArgs.ofProgram`. -/
noncomputable def k1RawLaunchOf (p : Program) (w : CellWrites) :
    Dist.Launch (Except String Scale.Cursor) :=
  Unroll.threadLaunchWithPutBlock (k1Env w) k1Layout (k1ThreadsOf p) (k1BodyOf p) [`signal_buf]

/-- Reachable-state wrapper launch (`ReachWrap.wrapLaunch`) carrying full `SoundLaunch` and
step-for-step forward/reverse simulation with `k1RawLaunchOf p w`. -/
noncomputable def k1LaunchOf (p : Program) (w : CellWrites) :
    Dist.Launch (RPC (k1RawLaunchOf p w)) :=
  wrapLaunch (k1RawLaunchOf p w)

noncomputable abbrev k1RawLaunch (w : CellWrites) := k1RawLaunchOf k1Spec w
noncomputable abbrev k1Launch (w : CellWrites) := k1LaunchOf k1Spec w

/-- Explicit `ScaleArgs` record equal to `k1ArgsOf p r pid t` for `k1Spec`, `k1SpecGpu`, and
`k1SpecVolatile`. -/
def k1ArgsVal (r pid t : Nat) : ScaleArgs where
  rank := r
  numRanks := 2
  cta := ⟨r, [pid]⟩
  grid := [2]
  binders := [`pid]
  threads := [2, 1, 1]
  threadCoord := [t, 0, 0]
  symmetric := k1Symm
  signalRegion := k1SignalRegion
  tensors := [
    (`input_buf, .region ⟨⟨.global r, bufReg `input_buf, 0⟩, Expr.denseAxes [4, 8], .fp32, Bool.false⟩),
    (`output_buf, .region ⟨⟨.global r, bufReg `output_buf, 0⟩, Expr.denseAxes [4, 8], .fp32, Bool.false⟩),
    (`queue_buf, .region ⟨⟨.global r, bufReg `queue_buf, 0⟩, Expr.denseAxes [2, 8], .fp32, Bool.false⟩),
    (`signal_buf, .region ⟨⟨.global r, bufReg `signal_buf, 0⟩, Expr.denseAxes [2], .int, Bool.false⟩)
  ]
  allocs := []
  rounding := .triv
  support := Ops.supportConservative
  consts := []

private theorem k1ArgsOf_spec_eq (r pid t : Fin 2) :
    k1ArgsOf k1Spec r.val pid.val t.val = .ok (k1ArgsVal r.val pid.val t.val) := by
  unfold k1ArgsOf ScaleArgs.ofProgram ScaleArgs.ofProgramCore
  rw [show k1Spec.mode = .tileScale from rfl, k1Spec_valid.2.1]
  fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl

private theorem k1ArgsOf_gpu_eq (r pid t : Fin 2) :
    k1ArgsOf k1SpecGpu r.val pid.val t.val = .ok (k1ArgsVal r.val pid.val t.val) := by
  unfold k1ArgsOf ScaleArgs.ofProgram ScaleArgs.ofProgramCore
  rw [show k1SpecGpu.mode = .tileScale from rfl, k1SpecGpu_valid.1]
  fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl

private theorem k1ArgsOf_vol_eq (r pid t : Fin 2) :
    k1ArgsOf k1SpecVolatile r.val pid.val t.val = .ok (k1ArgsVal r.val pid.val t.val) := by
  unfold k1ArgsOf ScaleArgs.ofProgram ScaleArgs.ofProgramCore
  rw [show k1SpecVolatile.mode = .tileScale from rfl, k1SpecVolatile_valid.1]
  fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl

private theorem k1ArgsVal_agent (r pid t : Fin 2) :
    (k1ArgsVal r.val pid.val t.val).threadAgent = .thread ⟨r.val, [pid.val]⟩ 0 t.val := by
  fin_cases t <;> simp [k1ArgsVal, ScaleArgs.threadAgent, ScaleArgs.warpIdx,
    ScaleArgs.linearThreadIdx, warpSize]

/-- All three specialized ASTs (`k1Spec`, `k1SpecGpu`, `k1SpecVolatile`) share the identical
parameterized thread body `k1ParamBody wScope wSem sScope`. -/
def k1SyncStmt : Statement := .invoke `T.sync_threads []

def k1ProdWaitStmt (wScope wSem : String) : Statement :=
  .invoke `T.wait_eq
    [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
     .pos (.binary .mul (.ident `queue_repeat) (.integer 2)),
     .keyword `peer (.ident `peer_rank),
     .keyword `scope (.string wScope),
     .keyword `semantics (.string wSem)]

def k1ProdPutStmt : Statement :=
  .invoke `T.put_block
    [.pos (.call `T.address_of [.pos (.index `input_buf [.atIndex (.ident `i), .atIndex (.integer 0)])]),
     .pos (.call `T.address_of [.pos (.index `queue_buf [.atIndex (.ident `queue_offset), .atIndex (.integer 0)])]),
     .pos (.integer 8),
     .keyword `dst_pe (.ident `peer_rank)]

def k1ProdStStmt (sScope : String) : Statement :=
  .invoke `T.st
    [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
     .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1)),
     .keyword `scope (.string sScope),
     .keyword `sem (.string "release"),
     .keyword `dst_pe (.ident `peer_rank)]

def k1ProdIfWait (wScope wSem : String) : Statement :=
  .branch (.binary .eq (.ident `tx) (.integer 0)) [k1ProdWaitStmt wScope wSem] []

def k1ProdIfSt (sScope : String) : Statement :=
  .branch (.binary .eq (.ident `tx) (.integer 0)) [k1ProdStStmt sScope] []

def k1ProdLoopBody (wScope wSem sScope : String) : List Statement :=
  [.assign (.variable `queue_offset) (.binary .mod (.ident `i) (.integer 2)),
   .assign (.variable `queue_repeat) (.binary .floorDiv (.ident `i) (.integer 2)),
   k1ProdIfWait wScope wSem,
   k1SyncStmt,
   k1ProdPutStmt,
   k1SyncStmt,
   k1ProdIfSt sScope]

def k1ConsWaitStmt (wScope wSem : String) : Statement :=
  .invoke `T.wait_eq
    [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
     .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1)),
     .keyword `scope (.string wScope),
     .keyword `semantics (.string wSem)]

def k1ConsPutStmt : Statement :=
  .invoke `T.put_block
    [.pos (.call `T.address_of [.pos (.index `queue_buf [.atIndex (.ident `queue_offset), .atIndex (.integer 0)])]),
     .pos (.call `T.address_of [.pos (.index `output_buf [.atIndex (.ident `i), .atIndex (.integer 0)])]),
     .pos (.integer 8),
     .keyword `dst_pe (.neg (.integer 1))]

def k1ConsStStmt (sScope : String) : Statement :=
  .invoke `T.st
    [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
     .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 2)),
     .keyword `scope (.string sScope),
     .keyword `sem (.string "release"),
     .keyword `dst_pe (.neg (.integer 1))]

def k1ConsIfWait (wScope wSem : String) : Statement :=
  .branch (.binary .eq (.ident `tx) (.integer 0)) [k1ConsWaitStmt wScope wSem] []

def k1ConsIfSt (sScope : String) : Statement :=
  .branch (.binary .eq (.ident `tx) (.integer 0)) [k1ConsStStmt sScope] []

def k1ConsLoopBody (wScope wSem sScope : String) : List Statement :=
  [.assign (.variable `queue_offset) (.binary .mod (.ident `i) (.integer 2)),
   .assign (.variable `queue_repeat) (.binary .floorDiv (.ident `i) (.integer 2)),
   k1ConsIfWait wScope wSem,
   k1SyncStmt,
   k1ConsPutStmt,
   k1SyncStmt,
   k1ConsIfSt sScope]

def k1ParamBody (wScope wSem sScope : String) : List Statement :=
  [MemCut.declareRanks 2,
   SyncCut.declareThreads 2,
   .assign (.variable `rank) (.call `T.get_rank []),
   .assign (.variable `num_ranks) (.call `T.get_num_ranks []),
   .assign (.variable `tx) (.call `T.get_thread_binding [.pos (.integer 0)]),
   .branch (.binary .lt (.ident `pid) (.integer 1))
     [.assign (.variable `peer_rank) (.binary .mod (.binary .add (.ident `rank) (.integer 1)) (.ident `num_ranks)),
      .loop [`i] `T.serial [.pos (.ident `pid), .pos (.integer 4), .pos (.integer 1)]
        (k1ProdLoopBody wScope wSem sScope)]
     [.assign (.variable `cid) (.binary .sub (.ident `pid) (.integer 1)),
      .loop [`i] `T.serial [.pos (.ident `cid), .pos (.integer 4), .pos (.integer 1)]
        (k1ConsLoopBody wScope wSem sScope)]]

private theorem k1Body_eq_normal : k1BodyOf k1Spec = k1ParamBody "sys" "acquire" "sys" := rfl
private theorem k1Body_eq_gpu : k1BodyOf k1SpecGpu = k1ParamBody "gpu" "acquire" "gpu" := rfl
private theorem k1Body_eq_vol : k1BodyOf k1SpecVolatile = k1ParamBody "sys" "volatile" "sys" := rfl

private theorem k1Body_uniform_of_check {b : List Statement}
    (h : (match Nested.uniformCheck b with | .ok () => Bool.true | .error _ => Bool.false) = Bool.true) :
    Nested.uniformCheck b = .ok () := by
  cases hu : Nested.uniformCheck b with
  | error _ => rw [hu] at h; cases h
  | ok u => cases u; rfl

private theorem k1Body_uniform_normal : Nested.uniformCheck (k1BodyOf k1Spec) = .ok () :=
  k1Body_uniform_of_check (by decide +kernel)

private theorem k1Body_uniform_gpu : Nested.uniformCheck (k1BodyOf k1SpecGpu) = .ok () :=
  k1Body_uniform_of_check (by decide +kernel)

private theorem k1Body_uniform_vol : Nested.uniformCheck (k1BodyOf k1SpecVolatile) = .ok () :=
  k1Body_uniform_of_check (by decide +kernel)

/-! ## 2. Exact Per-Thread Action Script & `Unroll.programWithPutBlock` Step Correspondence -/

/-- Symbolic per-thread action emitted by K1 through `Unroll.programWithPutBlock`. -/
inductive K1Act where
  | waitSig (p : Addr) (val : Nat) (m : Dist.Mode)
  | storeSig (p : Addr) (val : Nat) (m : Dist.Mode)
  | syncBump (c : Cta) (ph : Nat)
  | syncWait (c : Cta) (ph : Nat)
  | putLoad (src : Addr)
  | putStore (dst : Addr)
  deriving DecidableEq

/-- Exact `(Event, AccessValue)` emitted by a `K1Act` given an optional pending loaded cell. -/
def K1Act.matches (act : K1Act) (pend : Option MemCell) (e : Event) (d : AccessValue) : Prop :=
  match act with
  | .waitSig p val m => e = .wait (.word p) .eq val m ∧ d = .noValue
  | .storeSig p val m => e = .access .store p m ∧ d = .store (.of .nat val)
  | .syncBump c ph => e = SyncCut.half c 2 ph ∧ d = .noValue
  | .syncWait c ph => e = SyncCut.half c 2 ph ∧ d = .noValue
  | .putLoad src => e = .access .load src .plain ∧ d = .noValue
  | .putStore dst => ∃ cell, pend = some cell ∧ e = .access .store dst .plain ∧ d = .store cell

def k1ProdPutActs (r t iter : Nat) : List K1Act :=
  let peer := (r + 1) % 2
  let slot := iter % 2
  let base := 4 * t
  [.putLoad (inAddr r (iter * 8 + base + 0)), .putStore (qAddr peer (slot * 8 + base + 0)),
   .putLoad (inAddr r (iter * 8 + base + 1)), .putStore (qAddr peer (slot * 8 + base + 1)),
   .putLoad (inAddr r (iter * 8 + base + 2)), .putStore (qAddr peer (slot * 8 + base + 2)),
   .putLoad (inAddr r (iter * 8 + base + 3)), .putStore (qAddr peer (slot * 8 + base + 3))]

def k1ConsPutActs (r t iter : Nat) : List K1Act :=
  let slot := iter % 2
  let base := 4 * t
  [.putLoad (qAddr r (slot * 8 + base + 0)), .putStore (outAddr r (iter * 8 + base + 0)),
   .putLoad (qAddr r (slot * 8 + base + 1)), .putStore (outAddr r (iter * 8 + base + 1)),
   .putLoad (qAddr r (slot * 8 + base + 2)), .putStore (outAddr r (iter * 8 + base + 2)),
   .putLoad (qAddr r (slot * 8 + base + 3)), .putStore (outAddr r (iter * 8 + base + 3))]

def k1Prod0IterActs (sm wm : Dist.Mode) (r iter : Nat) : List K1Act :=
  let peer := (r + 1) % 2
  let slot := iter % 2
  let rep := iter / 2
  [.waitSig (sigAddr peer slot) (rep * 2) wm,
   .syncBump (k1ProdCta r) (4 * iter),
   .syncWait (k1ProdCta r) (4 * iter + 1)] ++
  k1ProdPutActs r 0 iter ++
  [.syncBump (k1ProdCta r) (4 * iter + 2),
   .syncWait (k1ProdCta r) (4 * iter + 3),
   .storeSig (sigAddr peer slot) (rep * 2 + 1) sm]

def k1Prod1IterActs (r iter : Nat) : List K1Act :=
  [.syncBump (k1ProdCta r) (4 * iter),
   .syncWait (k1ProdCta r) (4 * iter + 1)] ++
  k1ProdPutActs r 1 iter ++
  [.syncBump (k1ProdCta r) (4 * iter + 2),
   .syncWait (k1ProdCta r) (4 * iter + 3)]

def k1Cons0IterActs (sm wm : Dist.Mode) (r iter : Nat) : List K1Act :=
  let slot := iter % 2
  let rep := iter / 2
  [.waitSig (sigAddr r slot) (rep * 2 + 1) wm,
   .syncBump (k1ConsCta r) (4 * iter),
   .syncWait (k1ConsCta r) (4 * iter + 1)] ++
  k1ConsPutActs r 0 iter ++
  [.syncBump (k1ConsCta r) (4 * iter + 2),
   .syncWait (k1ConsCta r) (4 * iter + 3),
   .storeSig (sigAddr r slot) (rep * 2 + 2) sm]

def k1Cons1IterActs (r iter : Nat) : List K1Act :=
  [.syncBump (k1ConsCta r) (4 * iter),
   .syncWait (k1ConsCta r) (4 * iter + 1)] ++
  k1ConsPutActs r 1 iter ++
  [.syncBump (k1ConsCta r) (4 * iter + 2),
   .syncWait (k1ConsCta r) (4 * iter + 3)]

def k1Prod0Acts (sm wm : Dist.Mode) (r : Nat) : List K1Act :=
  k1Prod0IterActs sm wm r 0 ++ k1Prod0IterActs sm wm r 1 ++
  k1Prod0IterActs sm wm r 2 ++ k1Prod0IterActs sm wm r 3

def k1Prod1Acts (r : Nat) : List K1Act :=
  k1Prod1IterActs r 0 ++ k1Prod1IterActs r 1 ++
  k1Prod1IterActs r 2 ++ k1Prod1IterActs r 3

def k1Cons0Acts (sm wm : Dist.Mode) (r : Nat) : List K1Act :=
  k1Cons0IterActs sm wm r 0 ++ k1Cons0IterActs sm wm r 1 ++
  k1Cons0IterActs sm wm r 2 ++ k1Cons0IterActs sm wm r 3

def k1Cons1Acts (r : Nat) : List K1Act :=
  k1Cons1IterActs r 0 ++ k1Cons1IterActs r 1 ++
  k1Cons1IterActs r 2 ++ k1Cons1IterActs r 3

/-- Expected action script for every active thread agent of K1. -/
def k1ActsOf (sm wm : Dist.Mode) : Agent → Option (List K1Act)
  | .thread ⟨r, [0]⟩ 0 0 => if r < 2 then some (k1Prod0Acts sm wm r) else none
  | .thread ⟨r, [0]⟩ 0 1 => if r < 2 then some (k1Prod1Acts r) else none
  | .thread ⟨r, [1]⟩ 0 0 => if r < 2 then some (k1Cons0Acts sm wm r) else none
  | .thread ⟨r, [1]⟩ 0 1 => if r < 2 then some (k1Cons1Acts r) else none
  | _ => none

/-- Inductive simulation witness that an `Unroll.programWithPutBlock` cursor executes the exact
action list `acts` with memory-preserving empty-footprint segments and symbolic `put_block` cell
forwarding. -/
inductive Follows (prog : AgentProgram (Except String Scale.Cursor)) (a : Agent) :
    Except String Scale.Cursor → List K1Act → Option MemCell → Prop
  | finish {c : Scale.Cursor} :
      (∀ σ : DistState,
        (prog.segment (.ok c)).run σ = some σ ∧
        (prog.segment (.ok c)).reads σ = ∅ ∧
        (prog.segment (.ok c)).writes σ = ∅ ∧
        prog.next (.ok c) σ = .finish) →
      Follows prog a (.ok c) [] none
  | stepNonLoad {c : Scale.Cursor} {act : K1Act} {e : Event} {d : AccessValue}
      {k : List (Option MemCell) → Except String Scale.Cursor}
      {rest : List K1Act} {pend : Option MemCell} :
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
      {rest : List K1Act} :
      (∀ σ : DistState,
        (prog.segment (.ok c)).run σ = some σ ∧
        (prog.segment (.ok c)).reads σ = ∅ ∧
        (prog.segment (.ok c)).writes σ = ∅ ∧
        prog.next (.ok c) σ = .emitGroup ⟨a, .access .load src .plain, .noValue⟩ [] k) →
      (∀ cell, (PutCut.toScalar cell).isSome → Follows prog a (k [some cell]) rest (some cell)) →
      (∀ vs, (∀ cell, vs = [some cell] → PutCut.toScalar cell = none) → ∃ err, k vs = .error err) →
      Follows prog a (.ok c) (.putLoad src :: rest) none

/-! ### Generic `Unroll.programWithPutBlock` step helpers -/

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
  refine ⟨?_, ?_, ?_, ?_⟩
  · show (Prod.fst <$> (Unroll.walkWithPutBlock ctx layout p).run (p.frame σ)).toOption.map (·.memory) = some σ
    rw [hrun]; rfl
  · exact hrd
  · exact hwr
  · show ((Unroll.walkWithPutBlock ctx layout p).run (p.frame σ) >>= fun fr =>
        Unroll.cutInWithPutBlock ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish = nx
    rw [hrun]
    show (Unroll.cutInWithPutBlock ctx layout (Nested.resume p (s :: ss)) (p.frame σ)).toOption.getD .finish = nx
    rw [hres, hcutσ σ]; rfl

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
    have hx : pureVal x = Bool.true := h
    have hr := pureVal_reads hx f
    cases x <;> simp only [Expr.evalReads] at hr ⊢ <;> exact hr
  | .binary _ x y, h, f => by
    have h' : pureVal x = Bool.true ∧ pureVal y = Bool.true := Bool.and_eq_true _ _ |>.mp h
    simp only [Expr.evalReads, pureVal_reads h'.1 f, pureVal_reads h'.2 f, Set.empty_union]
  | .decimal _, h, _ | .tuple _, h, _ | .list _, h, _ | .index _ _, h, _
  | .not _, h, _ | .conditional _ _ _, h, _ | .call _ _, h, _
  | .layout _ _ _, h, _ | .layoutMap _ _, h, _ => by cases h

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

private theorem pureFx_ok : PureFx Fx.ok := fun f σ => ⟨rfl, rfl, fun g h => by cases h; exact ⟨rfl, rfl⟩⟩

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
  intro f σ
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
/-- Every statement whose non-site statements are pure scalar assignments, pure branches,
and pure serial loops builds a `PureWalk` under `Unroll.walkL`. -/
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

/-- Unified pure-walk step theorem: if `p.todo` is `pureStmts`, `p.pending = none`,
`anyNestedList (Cursor.site p.signals) p.code = Bool.true`, `ctx.allocs = []`, and at
`DistState.single default` the walk lands on `(g₀, r₀)` with `cutInWithPutBlock = .ok nx`,
then for EVERY `σ : DistState` the segment is a memory-preserving no-op and `next (.ok p) σ = nx`! -/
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

/-- Also cover the flat (`anyNestedList = Bool.false`, empty `todo = []`) finish case! -/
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

/-! ### K1 Per-Step `Unroll.programWithPutBlock` Lemmas -/

def k1Rb (iter : Nat) : List Statement :=
  [.assign (.variable `queue_offset) (.integer (iter % 2)),
   .assign (.variable `queue_repeat) (.integer (iter / 2))]

def k1ProdBaseNames (r t : Nat) : List (Name × Expr.Scalar) :=
  [(`peer_rank, .integer ((r + 1) % 2)), (`tx, .integer t), (`num_ranks, .integer 2),
   (`rank, .integer r), (`pid, .integer 0)] ++ (k1ArgsVal r 0 t).tensors

def k1ConsBaseNames (r t : Nat) : List (Name × Expr.Scalar) :=
  [(`cid, .integer 0), (`tx, .integer t), (`num_ranks, .integer 2),
   (`rank, .integer r), (`pid, .integer 1)] ++ (k1ArgsVal r 1 t).tensors

def k1Fixed : List Name := [`input_buf, `output_buf, `queue_buf, `signal_buf, `pid]

def k1PhaseNames : Nat → List (Name × Expr.Scalar)
  | 0 => [(SyncCut.threadsName, .integer 2), (MemCut.ranksName, .integer 2)]
  | ph + 1 => (SyncCut.phaseName, .integer (ph + 1)) :: k1PhaseNames ph

def k1PutNames (step : Nat) (val : Option Expr.Scalar) (ph : Nat) (base : List (Name × Expr.Scalar)) :
    List (Name × Expr.Scalar) :=
  PutCut.bind step val (k1PhaseNames ph ++ base)

private theorem k1PhaseNames_lookup_other {n : Name}
    (h1 : n ≠ SyncCut.phaseName) (h2 : n ≠ SyncCut.threadsName) (h3 : n ≠ MemCut.ranksName) :
    ∀ ph rest, (k1PhaseNames ph ++ rest).lookup n = rest.lookup n
  | 0, rest => by
    simp [k1PhaseNames, List.lookup, beq_false_of_ne h2, beq_false_of_ne h3]
  | ph + 1, rest => by
    simp [k1PhaseNames, List.lookup, beq_false_of_ne h1, k1PhaseNames_lookup_other h1 h2 h3 ph rest]

private theorem k1PhaseNames_phaseOf (ph : Nat) (rest : List (Name × Expr.Scalar))
    (hrest : rest.lookup SyncCut.phaseName = none) :
    SyncCut.phaseOf (k1PhaseNames ph ++ rest) = .ok ph := by
  cases ph with
  | zero =>
    have h1 : (SyncCut.phaseName == SyncCut.threadsName) = Bool.false := by decide
    have h2 : (SyncCut.phaseName == MemCut.ranksName) = Bool.false := by decide
    simp [SyncCut.phaseOf, k1PhaseNames, List.lookup, h1, h2, hrest]
  | succ k =>
    have h1 : (SyncCut.phaseName == SyncCut.phaseName) = Bool.true := by decide
    · simp only [k1PhaseNames, List.cons_append, List.lookup, h1, SyncCut.phaseOf]
      split
      · exact congrArg Except.ok (by omega)
      · rename_i hle; exact absurd (by omega : (0 : Int) ≤ (k : Int) + 1) hle

private theorem k1PhaseNames_threadsOf (ph : Nat) (rest : List (Name × Expr.Scalar)) :
    SyncCut.threadsOf (k1PhaseNames ph ++ rest) = .ok 2 := by
  induction ph with
  | zero => simp [SyncCut.threadsOf, k1PhaseNames]
  | succ k ih =>
    simp only [k1PhaseNames, List.cons_append]
    have hne : (SyncCut.threadsName == SyncCut.phaseName) = Bool.false := by decide
    unfold SyncCut.threadsOf at ih ⊢
    simpa [List.lookup, hne] using ih

private theorem k1PhaseNames_ranksOf (ph : Nat) (rest : List (Name × Expr.Scalar)) :
    MemCut.ranksOf (k1PhaseNames ph ++ rest) = .ok 2 := by
  induction ph with
  | zero =>
    have hne : (MemCut.ranksName == SyncCut.threadsName) = Bool.false := by decide
    simp [MemCut.ranksOf, k1PhaseNames, List.lookup, hne]
  | succ k ih =>
    simp only [k1PhaseNames, List.cons_append]
    have hne : (MemCut.ranksName == SyncCut.phaseName) = Bool.false := by decide
    unfold MemCut.ranksOf at ih ⊢
    simpa [List.lookup, hne] using ih

private theorem k1PhaseNames_sourceOf (ph : Nat) (rest : List (Name × Expr.Scalar))
    (hrest : rest.lookup MemCut.deepEPName = none) :
    MemCut.sourceOf (k1PhaseNames ph ++ rest) = .tileScale71e7145 := by
  have hne1 : MemCut.deepEPName ≠ SyncCut.phaseName := by decide
  have hne2 : MemCut.deepEPName ≠ SyncCut.threadsName := by decide
  have hne3 : MemCut.deepEPName ≠ MemCut.ranksName := by decide
  simp [MemCut.sourceOf, k1PhaseNames_lookup_other hne1 hne2 hne3, hrest]

private theorem isLow_threads : isLoweringName SyncCut.threadsName = Bool.true := by decide
private theorem isLow_ranks : isLoweringName MemCut.ranksName = Bool.true := by decide
private theorem isLow_phase : isLoweringName SyncCut.phaseName = Bool.true := by decide
private theorem notRes_threads : PutCut.reserved SyncCut.threadsName = Bool.false := by decide
private theorem notRes_ranks : PutCut.reserved MemCut.ranksName = Bool.false := by decide
private theorem notRes_phase : PutCut.reserved SyncCut.phaseName = Bool.false := by decide

private theorem k1PhaseNames_userNames (ph : Nat) (base : List (Name × Expr.Scalar))
    (hb : Unroll.userNames base = base) :
    Unroll.userNames (k1PhaseNames ph ++ base) = base := by
  induction ph with
  | zero =>
    simp only [k1PhaseNames, Unroll.userNames, List.cons_append, List.nil_append, List.filter_cons,
      isLow_threads, isLow_ranks, Bool.not_true]
    exact hb
  | succ k ih =>
    simp only [k1PhaseNames, Unroll.userNames, List.cons_append, List.filter_cons, isLow_phase,
      Bool.not_true]
    exact ih

private theorem k1PhaseNames_loweringNames (ph : Nat) (base : List (Name × Expr.Scalar))
    (hb : Unroll.loweringNames base = []) :
    Unroll.loweringNames (k1PhaseNames ph ++ base) = k1PhaseNames ph := by
  induction ph with
  | zero =>
    simp only [k1PhaseNames, Unroll.loweringNames, List.cons_append, List.nil_append, List.filter_cons,
      isLow_threads, isLow_ranks, ↓reduceIte]
    exact congrArg _ (congrArg _ hb)
  | succ k ih =>
    simp only [k1PhaseNames, Unroll.loweringNames, List.cons_append, List.filter_cons, isLow_phase, ↓reduceIte]
    exact congrArg _ ih

private theorem k1PhaseNames_nonRegion (ph : Nat) :
    (k1PhaseNames ph).all (fun p => Unroll.isNonRegion p.2) = Bool.true := by
  induction ph with
  | zero => rfl
  | succ k ih => simpa [k1PhaseNames, Unroll.isNonRegion] using ih

private theorem k1PhaseNames_clear (ph : Nat) (base : List (Name × Expr.Scalar))
    (hb : PutCut.clear base = base) :
    PutCut.clear (k1PhaseNames ph ++ base) = k1PhaseNames ph ++ base := by
  induction ph with
  | zero =>
    simp only [k1PhaseNames, PutCut.clear, List.cons_append, List.nil_append, List.filter_cons,
      notRes_threads, notRes_ranks, Bool.not_false, ↓reduceIte]
    exact congrArg _ (congrArg _ hb)
  | succ k ih =>
    simp only [k1PhaseNames, PutCut.clear, List.cons_append, List.filter_cons, notRes_phase,
      Bool.not_false, ↓reduceIte]
    exact congrArg _ ih

private theorem unitHead_k1Rb {iter : Nat} {site : Statement} {rest : List Statement}
    (hiter : iter + 1 < 2^31)
    (hsite : Scale.Cursor.site [`signal_buf] site = Bool.true)
    (hnoreb : (Macro.rebinds site).isEmpty = Bool.true)
    (hnotrep : Unroll.replayable site = Bool.false) :
    Unroll.unitHead? [`signal_buf] (Unroll.unit `i iter (k1Rb iter ++ site :: rest)) =
      some (`i, iter, k1Rb iter, site, rest) := by
  unfold Unroll.unit
  rw [Unroll.unitHead?.eq_def]
  have hr1 : Unroll.replayable (.assign (.variable `queue_offset) (.integer (iter % 2))) = Bool.true := rfl
  have hr2 : Unroll.replayable (.assign (.variable `queue_repeat) (.integer (iter / 2))) = Bool.true := rfl
  have hdec : decide (iter + 1 < 2 ^ 31) = Bool.true := decide_eq_true hiter
  have hcond : ((iter + 1 == iter + 1) && decide (iter + 1 < 2 ^ 31) &&
      ((Scale.Cursor.site [`signal_buf] site && (Macro.rebinds site).isEmpty) ||
        (Unroll.unitHead? [`signal_buf] site).isSome)) = Bool.true := by
    rw [beq_self_eq_true, hdec, hsite, hnoreb]; rfl
  have hdrop : List.dropWhile Unroll.replayable (k1Rb iter ++ site :: rest) = site :: rest := by
    simp [k1Rb, hr1, hr2, hnotrep]
  have htake : List.takeWhile Unroll.replayable (k1Rb iter ++ site :: rest) = k1Rb iter := by
    simp [k1Rb, hr1, hr2, hnotrep]
  change (match hdrop' : List.dropWhile Unroll.replayable (k1Rb iter ++ site :: rest) with
    | t :: S =>
      if ((iter + 1 == iter + 1) && decide (iter + 1 < 2 ^ 31) &&
          ((Scale.Cursor.site [`signal_buf] t && (Macro.rebinds t).isEmpty) ||
            (Unroll.unitHead? [`signal_buf] t).isSome)) = Bool.true then
        some (`i, iter, List.takeWhile Unroll.replayable (k1Rb iter ++ site :: rest), t, S)
      else none
    | [] => none) = some (`i, iter, k1Rb iter, site, rest)
  split
  · rename_i t S hEq
    rw [hdrop] at hEq
    injection hEq with ht hS; subst ht; subst hS
    rw [if_pos hcond, htake]
  · rename_i hEq
    rw [hdrop] at hEq; cases hEq

private theorem stop_k1Rb {iter : Nat} {site : Statement} {rest : List Statement}
    (hiter : iter + 1 < 2^31)
    (hsite : Scale.Cursor.site [`signal_buf] site = Bool.true)
    (hnoreb : (Macro.rebinds site).isEmpty = Bool.true)
    (hnotrep : Unroll.replayable site = Bool.false) :
    Unroll.stop [`signal_buf] (Unroll.unit `i iter (k1Rb iter ++ site :: rest)) = Bool.true := by
  simp [Unroll.stop, unitHead_k1Rb hiter hsite hnoreb hnotrep]

private theorem anyNested_k1Rb {iter : Nat} {site : Statement} {rest tail : List Statement}
    {ns : List (Name × Expr.Scalar)} {fx : List Name} {fl : Option Expr.Floats}
    (hsite : Scale.Cursor.site [`signal_buf] site = Bool.true) :
    Macro.anyNestedList (Scale.Cursor.site [`signal_buf])
      (Scale.Cursor.code (Scale.Cursor.mk ns fx fl
        (Unroll.unit `i iter (k1Rb iter ++ site :: rest) :: tail)
        [`signal_buf] none none)) = Bool.true := by
  have han : Macro.anyNested (Scale.Cursor.site [`signal_buf]) site = Bool.true := by
    cases site <;> simp [Macro.anyNested, hsite]
  simp [Scale.Cursor.code, Unroll.unit, Scale.Cursor.site, k1Rb,
    Macro.anyNestedList, Macro.anyNested, han]

private theorem run_k1Rb {ctx : Worker} {iter : Nat} {f : Expr.Frame}
    (hiter : iter < 4) (_halloc : ctx.allocs = [])
    (hnf1 : f.fixed.contains `queue_offset = Bool.false)
    (hnf2 : f.fixed.contains `queue_repeat = Bool.false)
    (hlu1 : f.names.lookup `queue_offset = none)
    (hlu2 : f.names.lookup `queue_repeat = none) :
    (stmtsFx ctx (k1Rb iter)).run (Unroll.enter f `i iter) =
      .ok { Unroll.enter f `i iter with
        names := (`queue_repeat, .integer (iter / 2)) ::
                 (`queue_offset, .integer (iter % 2)) ::
                 (`i, .integer iter) :: f.names } := by
  have h1 : iter % 2 < 2 ^ 31 := by omega
  have h2 : iter / 2 < 2 ^ 31 := by omega
  have hqoi : (`queue_offset == `i) = Bool.false := by decide
  have hqro : (`queue_repeat == `queue_offset) = Bool.false := by decide
  have hqri : (`queue_repeat == `i) = Bool.false := by decide
  have hlu1' : ((`i, Expr.Scalar.integer iter) :: f.names).lookup `queue_offset = none := by
    simp only [List.lookup, hqoi, hlu1]
  have hlu2' : ((`queue_offset, Expr.Scalar.integer (iter % 2)) :: (`i, Expr.Scalar.integer iter) :: f.names).lookup `queue_repeat = none := by
    simp only [List.lookup, hqro, hqri, hlu2]
  have hnm1 : `queue_offset ∉ (`i :: f.fixed) := by
    intro h; simp only [List.mem_cons] at h
    rcases h with h | h
    · exact absurd h (by decide)
    · have he := List.elem_eq_true_of_mem h
      change f.fixed.elem `queue_offset = Bool.false at hnf1
      rw [he] at hnf1; cases hnf1
  have hnm2 : `queue_repeat ∉ (`i :: f.fixed) := by
    intro h; simp only [List.mem_cons] at h
    rcases h with h | h
    · exact absurd h (by decide)
    · have he := List.elem_eq_true_of_mem h
      change f.fixed.elem `queue_repeat = Bool.false at hnf2
      rw [he] at hnf2; cases hnf2
  have hstep1 : Expr.step (Unroll.enter f `i iter) (.assign (.variable `queue_offset) (.integer (iter % 2))) =
      .ok { Unroll.enter f `i iter with
        names := (`queue_offset, .integer (iter % 2)) :: (`i, .integer iter) :: f.names } := by
    unfold Expr.step Expr.eval
    simp only [h1, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure]
    unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.assign
    simp only [Unroll.enter, hnm1, hlu1', ↓reduceIte, Pure.pure, Except.pure]
    rfl
  have hstep2 : Expr.step
      { Unroll.enter f `i iter with names := (`queue_offset, .integer (iter % 2)) :: (`i, .integer iter) :: f.names }
      (.assign (.variable `queue_repeat) (.integer (iter / 2))) =
      .ok { Unroll.enter f `i iter with
        names := (`queue_repeat, .integer (iter / 2)) :: (`queue_offset, .integer (iter % 2)) :: (`i, .integer iter) :: f.names } := by
    unfold Expr.step Expr.eval
    simp only [h2, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure]
    unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.assign
    simp only [Unroll.enter, hnm2, hlu2', ↓reduceIte, Pure.pure, Except.pure]
    rfl
  simp only [k1Rb, stmtsFx, stmtFx, stepFx, Fx.seq, Fx.ok, Bind.bind, Except.bind, hstep1, hstep2]

private theorem scopeStop_k1Rb {ctx : Worker} {iter : Nat} {h : Expr.Frame} {r : List Statement}
    (hiter : iter < 4) (halloc : ctx.allocs = [])
    (hnf1 : h.fixed.contains `queue_offset = Bool.false)
    (hnf2 : h.fixed.contains `queue_repeat = Bool.false)
    (hlu1 : h.names.lookup `queue_offset = none)
    (hlu2 : h.names.lookup `queue_repeat = none) :
    let g : Expr.Frame := { Unroll.enter h `i iter with
      names := (`queue_repeat, .integer (iter / 2)) ::
               (`queue_offset, .integer (iter % 2)) ::
               (`i, .integer iter) :: h.names }
    Unroll.scopeStop ctx `i iter h g r = .ok (k1Rb iter ++ r) := by
  intro g
  have hlen : g.names.length - (h.names.length + 1) = 2 := by
    simp only [g, List.length_cons]; omega
  have htake : g.names.take (g.names.length - (h.names.length + 1)) =
      [(`queue_repeat, .integer (iter / 2)), (`queue_offset, .integer (iter % 2))] := by
    rw [hlen]; rfl
  have hrep : Unroll.replayWith? h.names `i
      [(`queue_repeat, .integer (iter / 2)), (`queue_offset, .integer (iter % 2))] =
      some (k1Rb iter) := by
    have h01 : iter = 0 ∨ iter = 1 ∨ iter = 2 ∨ iter = 3 := by omega
    rcases h01 with rfl | rfl | rfl | rfl <;> rfl
  have hrb := run_k1Rb (ctx := ctx) (f := h) hiter halloc hnf1 hnf2 hlu1 hlu2
  unfold Unroll.scopeStop
  rw [htake, hrep]
  dsimp only
  have hall : (k1Rb iter).all Unroll.replayable = Bool.true := by
    simp [k1Rb, Unroll.replayable, Unroll.replayValue]
  rw [if_pos hall, hrb]
  dsimp only
  rw [if_pos ⟨rfl, rfl, rfl⟩]

private theorem userNames_prodBase (r t : Nat) :
    Unroll.userNames (k1ProdBaseNames r t) = k1ProdBaseNames r t := rfl

private theorem userNames_consBase (r t : Nat) :
    Unroll.userNames (k1ConsBaseNames r t) = k1ConsBaseNames r t := rfl

private theorem loweringNames_prodBase (r t : Nat) :
    Unroll.loweringNames (k1ProdBaseNames r t) = [] := rfl

private theorem loweringNames_consBase (r t : Nat) :
    Unroll.loweringNames (k1ConsBaseNames r t) = [] := rfl

private theorem clear_prodBase (r t : Nat) :
    PutCut.clear (k1ProdBaseNames r t) = k1ProdBaseNames r t := rfl

private theorem clear_consBase (r t : Nat) :
    PutCut.clear (k1ConsBaseNames r t) = k1ConsBaseNames r t := rfl

/-- Generic `T.sync_threads()` step (arrival when `ph` even, return when `ph` odd),
shared across BOTH producer and consumer CTAs, BOTH threads `t ∈ {0, 1}`, BOTH barrier sites,
and BOTH initial (`ph = 0`) and post-barrier (`ph ≥ 1`) name lists! -/
private theorem k1_sync_step (r pid t : Fin 2) (iter : Fin 4) (ph : Nat)
    (rest tail : List Statement)
    (ns base : List (Name × Expr.Scalar))
    (huser : Unroll.userNames ns = base)
    (hlow : Unroll.loweringNames ns = k1PhaseNames ph)
    (hthr0 : SyncCut.threadsOf ns = .ok 2)
    (hph0 : SyncCut.phaseOf ns = .ok ph)
    (hlu1' : ns.lookup `queue_offset = none)
    (hlu2' : ns.lookup `queue_repeat = none) :
    let a := k1ArgsVal r.val pid.val t.val
    let cur : Scale.Cursor :=
      { names := ns, fixed := k1Fixed, floats := none,
        todo := Unroll.unit `i iter.val (k1Rb iter.val ++ k1SyncStmt :: rest) :: tail,
        signals := [`signal_buf], pending := none, terminal := none }
    let nextTodo := if ph % 2 = 0 then cur.todo
                    else Unroll.unit `i iter.val (k1Rb iter.val ++ rest) :: tail
    let nextCur : Scale.Cursor := { cur with names := k1PhaseNames (ph + 1) ++ base, todo := nextTodo }
    ∃ k,
      (∀ σ : DistState,
        ((Unroll.programWithPutBlock a.worker k1SignalRegion).segment (.ok cur)).run σ = some σ ∧
        ((Unroll.programWithPutBlock a.worker k1SignalRegion).segment (.ok cur)).reads σ = ∅ ∧
        ((Unroll.programWithPutBlock a.worker k1SignalRegion).segment (.ok cur)).writes σ = ∅ ∧
        (Unroll.programWithPutBlock a.worker k1SignalRegion).next (.ok cur) σ =
          .emitGroup ⟨a.threadAgent, SyncCut.half ⟨r.val, [pid.val]⟩ 2 ph, .noValue⟩ [] k) ∧
      ∀ vs, k vs = .ok nextCur := by
  intro a cur nextTodo nextCur
  have hunit := unitHead_k1Rb (iter := iter.val) (site := k1SyncStmt) (rest := rest)
    (by omega) rfl rfl rfl
  have hrb := run_k1Rb (ctx := a.worker) (f := cur.frame (.single default)) iter.isLt rfl rfl rfl hlu1' hlu2'
  have hcutEq := Unroll.cutInWith_unit Cursor.resolveCutWithPutBlock a.worker k1SignalRegion
    (p := cur) (f := cur.frame (.single default))
    (s := Unroll.unit `i iter.val (k1Rb iter.val ++ k1SyncStmt :: rest)) (ss := tail)
    rfl rfl hunit (by simp [Unroll.unitHead?.eq_def, k1SyncStmt]) rfl hrb
  have hthr : SyncCut.threadsOf
      ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
       (`i, .integer iter.val) :: cur.names) = .ok 2 := by
    unfold SyncCut.threadsOf at hthr0 ⊢
    simpa [cur, SyncCut.threadsName, List.lookup] using hthr0
  have hph : SyncCut.phaseOf
      ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
       (`i, .integer iter.val) :: cur.names) = .ok ph := by
    unfold SyncCut.phaseOf at hph0 ⊢
    simpa [cur, SyncCut.phaseName, List.lookup] using hph0
  have hev : SyncCut.blockEvent a.threadAgent 2 ph = .ok (SyncCut.half ⟨r.val, [pid.val]⟩ 2 ph) := by
    rw [k1ArgsVal_agent r pid t]
    exact SyncCut.blockEvent_eq ph (by decide)
  have hcut : ∃ k, Unroll.cutInWithPutBlock a.worker k1SignalRegion cur (cur.frame (.single default)) =
      .ok (.emitGroup ⟨a.threadAgent, SyncCut.half ⟨r.val, [pid.val]⟩ 2 ph, .noValue⟩ [] k) ∧
      ∀ vs, k vs = .ok nextCur := by
    unfold Unroll.cutInWithPutBlock
    rw [hcutEq]
    have hrc : ∀ q ag, Cursor.resolveCutWithPutBlock q k1SyncStmt ag k1SignalRegion =
        Cursor.resolveCut q k1SyncStmt ag k1SignalRegion := fun _ _ => rfl
    rw [hrc]
    simp only [Cursor.resolveCut, Cursor.resolveBlockBarrier, Scale.Cursor.start, Scale.Cursor.frame,
      k1SyncStmt, ScaleArgs.worker_agent, hthr, hph, hev,
      Bind.bind, Except.bind, Pure.pure, Except.pure, Functor.map, Except.map]
    refine ⟨_, rfl, fun vs => ?_⟩
    dsimp only [Function.comp]
    rw [exitAt_lowering]
    · simp only [Unroll.exitTo, Scale.Cursor.barrierNext, Unroll.loweringNames, Unroll.userNames,
        List.filter_cons, SyncCut.phaseName, isLoweringName, cur]
      change Except.ok {
        names := (SyncCut.phaseName, .integer (ph + 1)) ::
          Unroll.loweringNames ns ++ Unroll.userNames ns,
        fixed := k1Fixed, floats := none,
        todo := Unroll.unit `i iter.val (k1Rb iter.val ++
          (if ph % 2 = 0 then k1SyncStmt :: rest else rest)) :: tail,
        signals := [`signal_buf], pending := none, terminal := none } = Except.ok nextCur
      rw [hlow, huser]
      by_cases hp : ph % 2 = 0 <;> simp [nextCur, nextTodo, cur, k1PhaseNames, hp]
    · rfl
    · rfl
    · intro h; simp [Scale.Cursor.barrierNext, SyncCut.phaseName] at h
    · simp [Unroll.userNames, Scale.Cursor.barrierNext, SyncCut.phaseName, isLoweringName]
    · simp only [Scale.Cursor.barrierNext, Unroll.loweringNames, List.filter_cons,
        SyncCut.phaseName, isLoweringName, cur]
      change ((SyncCut.phaseName, Expr.Scalar.integer (ph + 1)) ::
        Unroll.loweringNames ns).all (fun p => Unroll.isNonRegion p.2) = Bool.true
      rw [hlow]
      simpa [Unroll.isNonRegion] using k1PhaseNames_nonRegion ph
  obtain ⟨k, hcut, hk⟩ := hcut
  exact ⟨k, unit_stop_step rfl rfl rfl (anyNested_k1Rb rfl) (stop_k1Rb (by omega) rfl rfl rfl) hcut, hk⟩

private theorem k1_eval_mul2 (iter : Fin 4) (rest : List (Name × Expr.Scalar)) (fx : List Name) (fl : Option Expr.Floats) :
    Expr.eval (Expr.Frame.mk (DistState.single default)
      ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) :: (`i, .integer iter.val) :: rest) fx fl)
      (.binary .mul (.ident `queue_repeat) (.integer 2)) = .ok (.integer (iter.val / 2 * 2)) := by
  rcases iter with ⟨n, hn⟩; interval_cases n <;>
    simp [Expr.eval, Bind.bind, Except.bind, Pure.pure, Except.pure] <;> rfl

private theorem k1_eval_mul2_add1 (iter : Fin 4) (rest : List (Name × Expr.Scalar)) (fx : List Name) (fl : Option Expr.Floats) :
    Expr.eval (Expr.Frame.mk (DistState.single default)
      ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) :: (`i, .integer iter.val) :: rest) fx fl)
      (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1)) = .ok (.integer (iter.val / 2 * 2 + 1)) := by
  rcases iter with ⟨n, hn⟩; interval_cases n <;>
    simp [Expr.eval, Bind.bind, Except.bind, Pure.pure, Except.pure] <;> rfl

private theorem k1_eval_mul2_add2 (iter : Fin 4) (rest : List (Name × Expr.Scalar)) (fx : List Name) (fl : Option Expr.Floats) :
    Expr.eval (Expr.Frame.mk (DistState.single default)
      ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) :: (`i, .integer iter.val) :: rest) fx fl)
      (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 2)) = .ok (.integer (iter.val / 2 * 2 + 2)) := by
  rcases iter with ⟨n, hn⟩; interval_cases n <;>
    simp [Expr.eval, Bind.bind, Except.bind, Pure.pure, Except.pure] <;> rfl

private theorem k1_sub_qo (iter : Fin 4) (rest : List (Name × Expr.Scalar)) (fx : List Name) (fl : Option Expr.Floats) :
    Expr.subscripts (Expr.Frame.mk (DistState.single default)
      ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) :: (`i, .integer iter.val) :: rest) fx fl)
      [.atIndex (.ident `queue_offset)] = .ok [.point (iter.val % 2)] := by
  rcases iter with ⟨n, hn⟩; interval_cases n <;>
    simp [Expr.subscripts, Expr.eval, Bind.bind, Except.bind, Pure.pure, Except.pure] <;> rfl

private theorem k1_sub_i0 (iter : Fin 4) (rest : List (Name × Expr.Scalar)) (fx : List Name) (fl : Option Expr.Floats) :
    Expr.subscripts (Expr.Frame.mk (DistState.single default)
      ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) :: (`i, .integer iter.val) :: rest) fx fl)
      [.atIndex (.ident `i), .atIndex (.integer 0)] = .ok [.point iter.val, .point 0] := by
  rcases iter with ⟨n, hn⟩; interval_cases n <;>
    simp [Expr.subscripts, Expr.eval, Bind.bind, Except.bind, Pure.pure, Except.pure] <;> rfl

private theorem k1_sub_qo0 (iter : Fin 4) (rest : List (Name × Expr.Scalar)) (fx : List Name) (fl : Option Expr.Floats) :
    Expr.subscripts (Expr.Frame.mk (DistState.single default)
      ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) :: (`i, .integer iter.val) :: rest) fx fl)
      [.atIndex (.ident `queue_offset), .atIndex (.integer 0)] = .ok [.point (iter.val % 2), .point 0] := by
  rcases iter with ⟨n, hn⟩; interval_cases n <;>
    simp [Expr.subscripts, Expr.eval, Bind.bind, Except.bind, Pure.pure, Except.pure] <;> rfl

private theorem k1_peArg_neg1 (q : Scale.Cursor) :
    Cursor.peArg q (some (.neg (.integer 1))) = .ok (some (-1)) := by
  have hvn : (Params.valueNames (.neg (.integer 1))).isEmpty = Bool.true := rfl
  simp only [Cursor.peArg, hvn, ↓reduceIte, Expr.eval, Bind.bind, Except.bind, Pure.pure, Except.pure]
  rfl

private theorem k1_peArg_peer (q : Scale.Cursor) (k : Int)
    (hlu : q.names.lookup `peer_rank = some (.integer k)) :
    Cursor.peArg q (some (.ident `peer_rank)) = .ok (some k) := by
  have hvn : (Params.valueNames (.ident `peer_rank)).isEmpty = Bool.true := rfl
  simp only [Cursor.peArg, hvn, ↓reduceIte, Scale.Cursor.frame, Expr.eval, hlu,
    Bind.bind, Except.bind, Pure.pure, Except.pure]

private theorem k1_sel_sig (r : Fin 2) (iter : Fin 4) :
    Expr.Region.select ⟨⟨.global r.val, bufReg `signal_buf, 0⟩, Expr.denseAxes [2], .int, Bool.false⟩ [.point (iter.val % 2)] =
      .ok ⟨sigAddr r.val (iter.val % 2), [], .int, Bool.false⟩ := by
  fin_cases r <;> fin_cases iter <;> rfl

private theorem k1_sel_in (r : Fin 2) (iter : Fin 4) :
    Expr.Region.select ⟨⟨.global r.val, bufReg `input_buf, 0⟩, Expr.denseAxes [4, 8], .fp32, Bool.false⟩
      [.point iter.val, .range (some 0) (some (0 + (8 : Nat)))] =
      .ok ⟨inAddr r.val (iter.val * 8), [{ extent := 8, stride := 1 }], .fp32, Bool.false⟩ := by
  fin_cases r <;> fin_cases iter <;> rfl

private theorem k1_sel_q (r : Fin 2) (iter : Fin 4) :
    Expr.Region.select ⟨⟨.global r.val, bufReg `queue_buf, 0⟩, Expr.denseAxes [2, 8], .fp32, Bool.false⟩
      [.point (iter.val % 2), .range (some 0) (some (0 + (8 : Nat)))] =
      .ok ⟨qAddr r.val (iter.val % 2 * 8), [{ extent := 8, stride := 1 }], .fp32, Bool.false⟩ := by
  fin_cases r <;> fin_cases iter <;> rfl

private theorem k1_sel_out (r : Fin 2) (iter : Fin 4) :
    Expr.Region.select ⟨⟨.global r.val, bufReg `output_buf, 0⟩, Expr.denseAxes [4, 8], .fp32, Bool.false⟩
      [.point iter.val, .range (some 0) (some (0 + (8 : Nat)))] =
      .ok ⟨outAddr r.val (iter.val * 8), [{ extent := 8, stride := 1 }], .fp32, Bool.false⟩ := by
  fin_cases r <;> fin_cases iter <;> rfl

private theorem k1_putBlockSize_8 (q : Scale.Cursor) :
    Cursor.putBlockSize q (some (.integer 8)) = .ok 8 := by
  simp only [Cursor.putBlockSize]

private theorem k1_waitThr_even (iter : Fin 4) :
    WaitCut.threshold Comm.Relation.eq (iter.val / 2 * 2) = .ok (Comm.Relation.eq, iter.val / 2 * 2) := by
  rcases iter with ⟨n, hn⟩; interval_cases n <;> simp [WaitCut.threshold]

private theorem k1_waitThr_odd (iter : Fin 4) :
    WaitCut.threshold Comm.Relation.eq (iter.val / 2 * 2 + 1) = .ok (Comm.Relation.eq, iter.val / 2 * 2 + 1) := by
  rcases iter with ⟨n, hn⟩; interval_cases n <;> simp [WaitCut.threshold]

private theorem k1_sigCell_odd (iter : Fin 4) :
    MemCut.signalCell (.integer (iter.val / 2 * 2 + 1)) = .ok (.of .nat (iter.val / 2 * 2 + 1)) := by
  rcases iter with ⟨n, hn⟩; interval_cases n <;> simp [MemCut.signalCell]

private theorem k1_sigCell_even (iter : Fin 4) :
    MemCut.signalCell (.integer (iter.val / 2 * 2 + 2)) = .ok (.of .nat (iter.val / 2 * 2 + 2)) := by
  rcases iter with ⟨n, hn⟩; interval_cases n <;> simp [MemCut.signalCell]

private theorem k1_peer_global (r : Fin 2) (pid t : Fin 2) (reg : RegionName) (off : Nat)
    (ns : List (Name × Expr.Scalar)) (hrks : MemCut.ranksOf ns = .ok 2) :
    MemCut.peer (k1ArgsVal r.val pid.val t.val).threadAgent ns ⟨.global r.val, reg, off⟩ (some ((r.val + 1) % 2)) =
      .ok ⟨.global ((r.val + 1) % 2), reg, off⟩ := by
  rw [k1ArgsVal_agent r pid t]
  rcases r with ⟨rv, hrv⟩; interval_cases rv <;>
    simp [MemCut.peer, hrks, Agent.rankOf, Bind.bind, Except.bind, Pure.pure, Except.pure]

private theorem k1_peer_local (r : Fin 2) (pid t : Fin 2) (reg : RegionName) (off : Nat)
    (ns : List (Name × Expr.Scalar)) :
    MemCut.peer (k1ArgsVal r.val pid.val t.val).threadAgent ns ⟨.global r.val, reg, off⟩ (some (-1)) =
      .ok ⟨.global r.val, reg, off⟩ := by
  rw [k1ArgsVal_agent r pid t]
  unfold MemCut.peer
  simp [Agent.rankOf]

private theorem k1_peer_none (r : Fin 2) (pid t : Fin 2) (reg : RegionName) (off : Nat)
    (ns : List (Name × Expr.Scalar)) :
    MemCut.peer (k1ArgsVal r.val pid.val t.val).threadAgent ns ⟨.global r.val, reg, off⟩ none =
      .ok ⟨.global r.val, reg, off⟩ := by
  rw [k1ArgsVal_agent r pid t]
  unfold MemCut.peer
  simp [Agent.rankOf]

private theorem k1_resolveWait_prod_core (q : Scale.Cursor) (a : Agent) (p0 p1 : Addr)
    (wScope wSem : String) (wm : Dist.Mode) (v : Int) (n : Nat) (peer : Int)
    (hsrc : MemCut.sourceOf q.names = .tileScale71e7145)
    (hev : Expr.eval (q.frame (.single default)) (.binary .mul (.ident `queue_repeat) (.integer 2)) = .ok (.integer v))
    (hthrW : WaitCut.threshold .eq v = .ok (.eq, n))
    (hword : wordAt q (.index `signal_buf [.atIndex (.ident `queue_offset)]) = .ok ⟨p0, [], .int, Bool.false⟩)
    (hpe : q.peArg (some (.ident `peer_rank)) = .ok (some peer))
    (hneNeg1 : (some peer == some (-1)) = Bool.false)
    (hpeer : MemCut.peer a q.names p0 (some peer) = .ok p1)
    (hsr : k1SignalRegion p1 = some .int32)
    (hlw : Comm.lowerWait .eq wScope wSem { MemCut.args a p1 with value := n } =
      some (.events [.wait (.word p1) .eq n wm])) :
    q.resolveWait a .eq
      [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
       .pos (.binary .mul (.ident `queue_repeat) (.integer 2)),
       .keyword `peer (.ident `peer_rank),
       .keyword `scope (.string wScope),
       .keyword `semantics (.string wSem)] k1SignalRegion =
      .ok (.emitGroup ⟨a, .wait (.word p1) .eq n wm, .noValue⟩ [] fun _ => .ok q) := by
  have hbind : TileSignature.binds ⟨[`value, `expected, `peer, `scope, `semantics], 2, 5⟩
      [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
       .pos (.binary .mul (.ident `queue_repeat) (.integer 2)),
       .keyword `peer (.ident `peer_rank), .keyword `scope (.string wScope),
       .keyword `semantics (.string wSem)] = Bool.true := rfl
  have hvn : (Params.valueNames (.binary .mul (.ident `queue_repeat) (.integer 2))).isEmpty = Bool.true := rfl
  have hsa0 : scaleArg? [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
       .pos (.binary .mul (.ident `queue_repeat) (.integer 2)),
       .keyword `peer (.ident `peer_rank), .keyword `scope (.string wScope),
       .keyword `semantics (.string wSem)] `value 0 =
      some (.index `signal_buf [.atIndex (.ident `queue_offset)]) := rfl
  have hsa1 : scaleArg? [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
       .pos (.binary .mul (.ident `queue_repeat) (.integer 2)),
       .keyword `peer (.ident `peer_rank), .keyword `scope (.string wScope),
       .keyword `semantics (.string wSem)] `expected 1 =
      some (.binary .mul (.ident `queue_repeat) (.integer 2)) := rfl
  have hsa2 : scaleArg? [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
       .pos (.binary .mul (.ident `queue_repeat) (.integer 2)),
       .keyword `peer (.ident `peer_rank), .keyword `scope (.string wScope),
       .keyword `semantics (.string wSem)] `peer 2 = some (.ident `peer_rank) := rfl
  have hsa3 : scaleArg? [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
       .pos (.binary .mul (.ident `queue_repeat) (.integer 2)),
       .keyword `peer (.ident `peer_rank), .keyword `scope (.string wScope),
       .keyword `semantics (.string wSem)] `scope 3 = some (.string wScope) := rfl
  have hsa4 : scaleArg? [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
       .pos (.binary .mul (.ident `queue_repeat) (.integer 2)),
       .keyword `peer (.ident `peer_rank), .keyword `scope (.string wScope),
       .keyword `semantics (.string wSem)] `semantics 4 = some (.string wSem) := rfl
  unfold Cursor.resolveWait
  simp only [hbind, hvn, hsa0, hsa1, hsa2, hsa3, hsa4, List.drop, List.all, Bool.and_true, ↓reduceIte,
    WaitCut.strings, hsrc, Option.getD, hev, hthrW, hword, hpe, hpeer, hsr, hlw, hneNeg1,
    Bool.false_eq_true, beq_self_eq_true, Bool.not_false, Bind.bind, Except.bind, Pure.pure, Except.pure]

private theorem k1_resolveWait_cons_core (q : Scale.Cursor) (a : Agent) (p0 p1 : Addr)
    (wScope wSem : String) (wm : Dist.Mode) (v : Int) (n : Nat)
    (hsrc : MemCut.sourceOf q.names = .tileScale71e7145)
    (hev : Expr.eval (q.frame (.single default))
      (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1)) = .ok (.integer v))
    (hthrW : WaitCut.threshold .eq v = .ok (.eq, n))
    (hword : wordAt q (.index `signal_buf [.atIndex (.ident `queue_offset)]) = .ok ⟨p0, [], .int, Bool.false⟩)
    (hpe : q.peArg none = .ok none)
    (hpeer : MemCut.peer a q.names p0 none = .ok p1)
    (hsr : k1SignalRegion p1 = some .int32)
    (hlw : Comm.lowerWait .eq wScope wSem { MemCut.args a p1 with value := n } =
      some (.events [.wait (.word p1) .eq n wm])) :
    q.resolveWait a .eq
      [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
       .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1)),
       .keyword `scope (.string wScope),
       .keyword `semantics (.string wSem)] k1SignalRegion =
      .ok (.emitGroup ⟨a, .wait (.word p1) .eq n wm, .noValue⟩ [] fun _ => .ok q) := by
  have hbind : TileSignature.binds ⟨[`value, `expected, `peer, `scope, `semantics], 2, 5⟩
      [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
       .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1)),
       .keyword `scope (.string wScope), .keyword `semantics (.string wSem)] = Bool.true := rfl
  have hvn : (Params.valueNames (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1))).isEmpty = Bool.true := rfl
  have hsa0 : scaleArg? [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
       .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1)),
       .keyword `scope (.string wScope), .keyword `semantics (.string wSem)] `value 0 =
      some (.index `signal_buf [.atIndex (.ident `queue_offset)]) := rfl
  have hsa1 : scaleArg? [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
       .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1)),
       .keyword `scope (.string wScope), .keyword `semantics (.string wSem)] `expected 1 =
      some (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1)) := rfl
  have hsa2 : scaleArg? [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
       .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1)),
       .keyword `scope (.string wScope), .keyword `semantics (.string wSem)] `peer 2 = none := rfl
  have hsa3 : scaleArg? [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
       .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1)),
       .keyword `scope (.string wScope), .keyword `semantics (.string wSem)] `scope 3 = some (.string wScope) := rfl
  have hsa4 : scaleArg? [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
       .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1)),
       .keyword `scope (.string wScope), .keyword `semantics (.string wSem)] `semantics 4 = some (.string wSem) := rfl
  unfold Cursor.resolveWait
  simp only [hbind, hvn, hsa0, hsa1, hsa2, hsa3, hsa4, List.drop, List.all, Bool.and_true, Bool.and_false,
    Bool.false_eq_true, ↓reduceIte, WaitCut.strings, hsrc, Option.getD, hev, hthrW, hword, hpe, hpeer,
    hsr, hlw, beq_self_eq_true, Bool.not_false, Bool.not_true, Bind.bind, Except.bind, Pure.pure, Except.pure]

private theorem k1_resolveSt_prod_core (q : Scale.Cursor) (a : Agent) (p0 p1 : Addr)
    (sScope : String) (sm : Dist.Mode) (v peer : Int) (cell : MemCell)
    (hsrc : MemCut.sourceOf q.names = .tileScale71e7145)
    (hmc : q.memCell (.index `signal_buf [.atIndex (.ident `queue_offset)]) = .ok ⟨p0, [], .int, Bool.false⟩)
    (hpe : q.peArg (some (.ident `peer_rank)) = .ok (some peer))
    (hpeer : MemCut.peer a q.names p0 (some peer) = .ok p1)
    (hsig : q.signals.contains `signal_buf = Bool.true)
    (hev : Expr.eval (q.frame (.single default))
      (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1)) = .ok (.integer v))
    (hcell : MemCut.signalCell (.integer v) = .ok cell)
    (hsm : Mem.lower .tileScale71e7145 .st sScope "release" (MemCut.args a p1) =
      some (.lanes [[.access .store p1 sm]])) :
    q.resolveSt a
      [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
       .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1)),
       .keyword `scope (.string sScope), .keyword `sem (.string "release"),
       .keyword `dst_pe (.ident `peer_rank)] =
      .ok (.emitGroup ⟨a, .access .store p1 sm, .store cell⟩ [] fun _ => .ok q) := by
  have hbind : TileSignature.binds ⟨[`dst, `value, `scope, `sem, `na, `dst_pe], 2, 6⟩
      [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
       .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1)),
       .keyword `scope (.string sScope), .keyword `sem (.string "release"),
       .keyword `dst_pe (.ident `peer_rank)] = Bool.true := rfl
  have hvn : (Params.valueNames (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1))).isEmpty = Bool.true := rfl
  have hsa0 : scaleArg? [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
       .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1)),
       .keyword `scope (.string sScope), .keyword `sem (.string "release"),
       .keyword `dst_pe (.ident `peer_rank)] `dst 0 =
      some (.index `signal_buf [.atIndex (.ident `queue_offset)]) := rfl
  have hsa1 : scaleArg? [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
       .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1)),
       .keyword `scope (.string sScope), .keyword `sem (.string "release"),
       .keyword `dst_pe (.ident `peer_rank)] `value 1 =
      some (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1)) := rfl
  have hsa2 : scaleArg? [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
       .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1)),
       .keyword `scope (.string sScope), .keyword `sem (.string "release"),
       .keyword `dst_pe (.ident `peer_rank)] `scope 2 = some (.string sScope) := rfl
  have hsa3 : scaleArg? [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
       .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1)),
       .keyword `scope (.string sScope), .keyword `sem (.string "release"),
       .keyword `dst_pe (.ident `peer_rank)] `sem 3 = some (.string "release") := rfl
  have hsa4 : scaleArg? [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
       .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1)),
       .keyword `scope (.string sScope), .keyword `sem (.string "release"),
       .keyword `dst_pe (.ident `peer_rank)] `na 4 = none := rfl
  have hsa5 : scaleArg? [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
       .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1)),
       .keyword `scope (.string sScope), .keyword `sem (.string "release"),
       .keyword `dst_pe (.ident `peer_rank)] `dst_pe 5 = some (.ident `peer_rank) := rfl
  unfold Cursor.resolveSt
  simp only [hbind, hvn, hsa0, hsa1, hsa2, hsa3, hsa4, hsa5, ↓reduceIte, hsrc, Option.getD,
    MemCut.naLiteral, hmc, hpe, hpeer, hsig, hev, hcell, hsm,
    Bind.bind, Except.bind, Pure.pure, Except.pure]

private theorem k1_resolveSt_cons_core (q : Scale.Cursor) (a : Agent) (p0 p1 : Addr)
    (sScope : String) (sm : Dist.Mode) (v : Int) (cell : MemCell)
    (hsrc : MemCut.sourceOf q.names = .tileScale71e7145)
    (hmc : q.memCell (.index `signal_buf [.atIndex (.ident `queue_offset)]) = .ok ⟨p0, [], .int, Bool.false⟩)
    (hpe : q.peArg (some (.neg (.integer 1))) = .ok (some (-1)))
    (hpeer : MemCut.peer a q.names p0 (some (-1)) = .ok p1)
    (hsig : q.signals.contains `signal_buf = Bool.true)
    (hev : Expr.eval (q.frame (.single default))
      (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 2)) = .ok (.integer v))
    (hcell : MemCut.signalCell (.integer v) = .ok cell)
    (hsm : Mem.lower .tileScale71e7145 .st sScope "release" (MemCut.args a p1) =
      some (.lanes [[.access .store p1 sm]])) :
    q.resolveSt a
      [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
       .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 2)),
       .keyword `scope (.string sScope), .keyword `sem (.string "release"),
       .keyword `dst_pe (.neg (.integer 1))] =
      .ok (.emitGroup ⟨a, .access .store p1 sm, .store cell⟩ [] fun _ => .ok q) := by
  have hbind : TileSignature.binds ⟨[`dst, `value, `scope, `sem, `na, `dst_pe], 2, 6⟩
      [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
       .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 2)),
       .keyword `scope (.string sScope), .keyword `sem (.string "release"),
       .keyword `dst_pe (.neg (.integer 1))] = Bool.true := rfl
  have hvn : (Params.valueNames (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 2))).isEmpty = Bool.true := rfl
  have hsa0 : scaleArg? [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
       .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 2)),
       .keyword `scope (.string sScope), .keyword `sem (.string "release"),
       .keyword `dst_pe (.neg (.integer 1))] `dst 0 =
      some (.index `signal_buf [.atIndex (.ident `queue_offset)]) := rfl
  have hsa1 : scaleArg? [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
       .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 2)),
       .keyword `scope (.string sScope), .keyword `sem (.string "release"),
       .keyword `dst_pe (.neg (.integer 1))] `value 1 =
      some (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 2)) := rfl
  have hsa2 : scaleArg? [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
       .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 2)),
       .keyword `scope (.string sScope), .keyword `sem (.string "release"),
       .keyword `dst_pe (.neg (.integer 1))] `scope 2 = some (.string sScope) := rfl
  have hsa3 : scaleArg? [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
       .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 2)),
       .keyword `scope (.string sScope), .keyword `sem (.string "release"),
       .keyword `dst_pe (.neg (.integer 1))] `sem 3 = some (.string "release") := rfl
  have hsa4 : scaleArg? [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
       .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 2)),
       .keyword `scope (.string sScope), .keyword `sem (.string "release"),
       .keyword `dst_pe (.neg (.integer 1))] `na 4 = none := rfl
  have hsa5 : scaleArg? [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
       .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 2)),
       .keyword `scope (.string sScope), .keyword `sem (.string "release"),
       .keyword `dst_pe (.neg (.integer 1))] `dst_pe 5 = some (.neg (.integer 1)) := rfl
  unfold Cursor.resolveSt
  simp only [hbind, hvn, hsa0, hsa1, hsa2, hsa3, hsa4, hsa5, ↓reduceIte, hsrc, Option.getD,
    MemCut.naLiteral, hmc, hpe, hpeer, hsig, hev, hcell, hsm,
    Bind.bind, Except.bind, Pure.pure, Except.pure]

/-- Producer `T.wait_eq` step (`t = 0`), parameterized by `(wScope, wSem)` and `ns`. -/
private theorem k1_prod_wait_step (r : Fin 2) (iter : Fin 4) (ns : List (Name × Expr.Scalar))
    (hlu1' : ns.lookup `queue_offset = none)
    (hlu2' : ns.lookup `queue_repeat = none)
    (hsrc0 : MemCut.sourceOf ns = .tileScale71e7145)
    (hrks0 : MemCut.ranksOf ns = .ok 2)
    (hluSig0 : ns.lookup `signal_buf =
      some (.region ⟨⟨.global r.val, bufReg `signal_buf, 0⟩, Expr.denseAxes [2], .int, Bool.false⟩))
    (hluPeer0 : ns.lookup `peer_rank = some (.integer ((r.val + 1) % 2)))
    (wScope wSem : String) (wm : Dist.Mode)
    (hlw : ∀ ag p v, Comm.lowerWait .eq wScope wSem { MemCut.args ag p with value := v } =
      some (.events [.wait (.word p) .eq v wm]))
    (rest tail : List Statement) :
    let a := k1ArgsVal r.val 0 0
    let cur : Scale.Cursor :=
      { names := ns, fixed := k1Fixed, floats := none,
        todo := Unroll.unit `i iter.val (k1Rb iter.val ++ k1ProdWaitStmt wScope wSem :: rest) :: tail,
        signals := [`signal_buf], pending := none, terminal := none }
    let peer := (r.val + 1) % 2
    let nextCur : Scale.Cursor :=
      { cur with todo := Unroll.unit `i iter.val (k1Rb iter.val ++ rest) :: tail }
    ∃ k,
      (∀ σ : DistState,
        ((Unroll.programWithPutBlock a.worker k1SignalRegion).segment (.ok cur)).run σ = some σ ∧
        ((Unroll.programWithPutBlock a.worker k1SignalRegion).segment (.ok cur)).reads σ = ∅ ∧
        ((Unroll.programWithPutBlock a.worker k1SignalRegion).segment (.ok cur)).writes σ = ∅ ∧
        (Unroll.programWithPutBlock a.worker k1SignalRegion).next (.ok cur) σ =
          .emitGroup ⟨a.threadAgent, .wait (.word (sigAddr peer (iter.val % 2))) .eq (iter.val / 2 * 2) wm, .noValue⟩ [] k) ∧
      ∀ vs, k vs = .ok nextCur := by
  intro a cur peer nextCur
  have hunit := unitHead_k1Rb (iter := iter.val) (site := k1ProdWaitStmt wScope wSem) (rest := rest)
    (by omega) rfl rfl rfl
  have hrb := run_k1Rb (ctx := a.worker) (f := cur.frame (.single default)) iter.isLt rfl rfl rfl hlu1' hlu2'
  have hcutEq := Unroll.cutInWith_unit Cursor.resolveCutWithPutBlock a.worker k1SignalRegion
    (p := cur) (f := cur.frame (.single default))
    (s := Unroll.unit `i iter.val (k1Rb iter.val ++ k1ProdWaitStmt wScope wSem :: rest)) (ss := tail)
    rfl rfl hunit (by simp [Unroll.unitHead?.eq_def, k1ProdWaitStmt]) rfl hrb
  have hsrc : MemCut.sourceOf
      ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
       (`i, .integer iter.val) :: cur.names) = .tileScale71e7145 := by
    unfold MemCut.sourceOf at hsrc0 ⊢
    simpa [cur, MemCut.deepEPName, List.lookup] using hsrc0
  have hrks : MemCut.ranksOf
      ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
       (`i, .integer iter.val) :: cur.names) = .ok 2 := by
    unfold MemCut.ranksOf at hrks0 ⊢
    simpa [cur, MemCut.ranksName, List.lookup] using hrks0
  have hluSig : ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
      (`i, .integer iter.val) :: cur.names).lookup `signal_buf =
      some (.region ⟨⟨.global r.val, bufReg `signal_buf, 0⟩, Expr.denseAxes [2], .int, Bool.false⟩) := by
    simpa [cur, List.lookup] using hluSig0
  have hluPeer : ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
      (`i, .integer iter.val) :: cur.names).lookup `peer_rank =
      some (.integer ((r.val + 1) % 2)) := by
    simpa [cur, List.lookup] using hluPeer0
  have hlw' := hlw a.threadAgent (sigAddr peer (iter.val % 2)) (iter.val / 2 * 2)
  have hcut : ∃ k, Unroll.cutInWithPutBlock a.worker k1SignalRegion cur (cur.frame (.single default)) =
      .ok (.emitGroup ⟨a.threadAgent, .wait (.word (sigAddr peer (iter.val % 2))) .eq (iter.val / 2 * 2) wm, .noValue⟩ [] k) ∧
      ∀ vs, k vs = .ok nextCur := by
    unfold Unroll.cutInWithPutBlock
    rw [hcutEq]
    have hrc : ∀ q ag, Cursor.resolveCutWithPutBlock q (k1ProdWaitStmt wScope wSem) ag k1SignalRegion =
        q.resolveWait ag .eq
          [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
           .pos (.binary .mul (.ident `queue_repeat) (.integer 2)),
           .keyword `peer (.ident `peer_rank),
           .keyword `scope (.string wScope),
           .keyword `semantics (.string wSem)] k1SignalRegion := fun _ _ => rfl
    rw [hrc]
    have hbind : TileSignature.binds ⟨[`value, `expected, `peer, `scope, `semantics], 2, 5⟩
        [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
         .pos (.binary .mul (.ident `queue_repeat) (.integer 2)),
         .keyword `peer (.ident `peer_rank),
         .keyword `scope (.string wScope),
         .keyword `semantics (.string wSem)] = Bool.true := rfl
    have hvn : (Params.valueNames (.binary .mul (.ident `queue_repeat) (.integer 2))).isEmpty = Bool.true := rfl
    have hsa0 : scaleArg? [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
         .pos (.binary .mul (.ident `queue_repeat) (.integer 2)),
         .keyword `peer (.ident `peer_rank), .keyword `scope (.string wScope),
         .keyword `semantics (.string wSem)] `value 0 =
        some (.index `signal_buf [.atIndex (.ident `queue_offset)]) := rfl
    have hsa1 : scaleArg? [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
         .pos (.binary .mul (.ident `queue_repeat) (.integer 2)),
         .keyword `peer (.ident `peer_rank), .keyword `scope (.string wScope),
         .keyword `semantics (.string wSem)] `expected 1 =
        some (.binary .mul (.ident `queue_repeat) (.integer 2)) := rfl
    have hsa2 : scaleArg? [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
         .pos (.binary .mul (.ident `queue_repeat) (.integer 2)),
         .keyword `peer (.ident `peer_rank), .keyword `scope (.string wScope),
         .keyword `semantics (.string wSem)] `peer 2 =
        some (.ident `peer_rank) := rfl
    have hsa3 : scaleArg? [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
         .pos (.binary .mul (.ident `queue_repeat) (.integer 2)),
         .keyword `peer (.ident `peer_rank), .keyword `scope (.string wScope),
         .keyword `semantics (.string wSem)] `scope 3 =
        some (.string wScope) := rfl
    have hsa4 : scaleArg? [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
         .pos (.binary .mul (.ident `queue_repeat) (.integer 2)),
         .keyword `peer (.ident `peer_rank), .keyword `scope (.string wScope),
         .keyword `semantics (.string wSem)] `semantics 4 =
        some (.string wSem) := rfl
    have hsr : k1SignalRegion (sigAddr peer (iter.val % 2)) = some .int32 := by
      simp [k1SignalRegion]
    have hpe : Cursor.peArg (Scale.Cursor.mk
        ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) :: (`i, .integer iter.val) :: cur.names)
        (`i :: cur.fixed) cur.floats rest cur.signals none none)
        (some (.ident `peer_rank)) = .ok (some ((r.val + 1) % 2)) :=
      k1_peArg_peer _ _ hluPeer
    have hev1 := k1_eval_mul2 iter cur.names (`i :: cur.fixed) cur.floats
    have hsub := k1_sub_qo iter cur.names (`i :: cur.fixed) cur.floats
    have hsel := k1_sel_sig r iter
    have hthrW := k1_waitThr_even iter
    have hpeer : MemCut.peer a.threadAgent
        ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) :: (`i, .integer iter.val) :: cur.names)
        (sigAddr r.val (iter.val % 2)) (some ((r.val + 1) % 2)) = .ok (sigAddr peer (iter.val % 2)) :=
      k1_peer_global r 0 0 (bufReg `signal_buf) (iter.val % 2) _ hrks
    have hsigMem : cur.signals.contains `signal_buf = Bool.true := rfl
    have hind : Params.indicesNames [.atIndex (.ident `queue_offset)] = [] := rfl
    have hword : wordAt (Scale.Cursor.mk
        ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) :: (`i, .integer iter.val) :: cur.names)
        (`i :: cur.fixed) cur.floats rest cur.signals none none)
        (.index `signal_buf [.atIndex (.ident `queue_offset)]) =
        .ok ⟨sigAddr r.val (iter.val % 2), [], .int, Bool.false⟩ := by
      unfold wordAt
      simp only [Scale.Cursor.frame, hsigMem, hind, hluSig, hsub, hsel,
        List.isEmpty, Bool.not_false, Bool.and_true, beq_self_eq_true, Bool.true_or,
        Bind.bind, Except.bind, Pure.pure, Except.pure, ↓reduceIte]
    have hneNeg1 : (some ((r.val + 1) % 2 : Int) == some (-1)) = Bool.false :=
      (fun (k : Fin 2) => by rcases k with ⟨rv, hrv⟩; interval_cases rv <;> rfl) r
    have hres := k1_resolveWait_prod_core
      (Scale.Cursor.mk
        ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) :: (`i, .integer iter.val) :: cur.names)
        (`i :: cur.fixed) cur.floats rest cur.signals none none)
      a.threadAgent (sigAddr r.val (iter.val % 2)) (sigAddr peer (iter.val % 2))
      wScope wSem wm (iter.val / 2 * 2) (iter.val / 2 * 2) ((r.val + 1) % 2)
      hsrc hev1 hthrW hword hpe hneNeg1 hpeer hsr hlw'
    simp only [Scale.Cursor.start, Scale.Cursor.frame, Unroll.enter, ScaleArgs.worker_agent]
    rw [hres]
    simp only [Functor.map, Except.map, Bind.bind, Except.bind]
    refine ⟨_, rfl, fun vs => ?_⟩
    dsimp only [Function.comp]
    exact exitAt_same rfl rfl rfl
  obtain ⟨k, hcut, hk⟩ := hcut
  exact ⟨k, unit_stop_step rfl rfl rfl (anyNested_k1Rb rfl) (stop_k1Rb (by omega) rfl rfl rfl) hcut, hk⟩

/-- Consumer `T.wait_eq` step (`t = 0`), parameterized by `(wScope, wSem)` and `ns`. -/
private theorem k1_cons_wait_step (r : Fin 2) (iter : Fin 4) (ns : List (Name × Expr.Scalar))
    (hlu1' : ns.lookup `queue_offset = none)
    (hlu2' : ns.lookup `queue_repeat = none)
    (hsrc0 : MemCut.sourceOf ns = .tileScale71e7145)
    (hluSig0 : ns.lookup `signal_buf =
      some (.region ⟨⟨.global r.val, bufReg `signal_buf, 0⟩, Expr.denseAxes [2], .int, Bool.false⟩))
    (wScope wSem : String) (wm : Dist.Mode)
    (hlw : ∀ ag p v, Comm.lowerWait .eq wScope wSem { MemCut.args ag p with value := v } =
      some (.events [.wait (.word p) .eq v wm]))
    (rest tail : List Statement) :
    let a := k1ArgsVal r.val 1 0
    let cur : Scale.Cursor :=
      { names := ns, fixed := k1Fixed, floats := none,
        todo := Unroll.unit `i iter.val (k1Rb iter.val ++ k1ConsWaitStmt wScope wSem :: rest) :: tail,
        signals := [`signal_buf], pending := none, terminal := none }
    let nextCur : Scale.Cursor :=
      { cur with todo := Unroll.unit `i iter.val (k1Rb iter.val ++ rest) :: tail }
    ∃ k,
      (∀ σ : DistState,
        ((Unroll.programWithPutBlock a.worker k1SignalRegion).segment (.ok cur)).run σ = some σ ∧
        ((Unroll.programWithPutBlock a.worker k1SignalRegion).segment (.ok cur)).reads σ = ∅ ∧
        ((Unroll.programWithPutBlock a.worker k1SignalRegion).segment (.ok cur)).writes σ = ∅ ∧
        (Unroll.programWithPutBlock a.worker k1SignalRegion).next (.ok cur) σ =
          .emitGroup ⟨a.threadAgent, .wait (.word (sigAddr r.val (iter.val % 2))) .eq (iter.val / 2 * 2 + 1) wm, .noValue⟩ [] k) ∧
      ∀ vs, k vs = .ok nextCur := by
  intro a cur nextCur
  have hunit := unitHead_k1Rb (iter := iter.val) (site := k1ConsWaitStmt wScope wSem) (rest := rest)
    (by omega) rfl rfl rfl
  have hrb := run_k1Rb (ctx := a.worker) (f := cur.frame (.single default)) iter.isLt rfl rfl rfl hlu1' hlu2'
  have hcutEq := Unroll.cutInWith_unit Cursor.resolveCutWithPutBlock a.worker k1SignalRegion
    (p := cur) (f := cur.frame (.single default))
    (s := Unroll.unit `i iter.val (k1Rb iter.val ++ k1ConsWaitStmt wScope wSem :: rest)) (ss := tail)
    rfl rfl hunit (by simp [Unroll.unitHead?.eq_def, k1ConsWaitStmt]) rfl hrb
  have hsrc : MemCut.sourceOf
      ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
       (`i, .integer iter.val) :: cur.names) = .tileScale71e7145 := by
    unfold MemCut.sourceOf at hsrc0 ⊢
    simpa [cur, MemCut.deepEPName, List.lookup] using hsrc0
  have hluSig : ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
      (`i, .integer iter.val) :: cur.names).lookup `signal_buf =
      some (.region ⟨⟨.global r.val, bufReg `signal_buf, 0⟩, Expr.denseAxes [2], .int, Bool.false⟩) := by
    simpa [cur, List.lookup] using hluSig0
  have hlw' := hlw a.threadAgent (sigAddr r.val (iter.val % 2)) (iter.val / 2 * 2 + 1)
  have hcut : ∃ k, Unroll.cutInWithPutBlock a.worker k1SignalRegion cur (cur.frame (.single default)) =
      .ok (.emitGroup ⟨a.threadAgent, .wait (.word (sigAddr r.val (iter.val % 2))) .eq (iter.val / 2 * 2 + 1) wm, .noValue⟩ [] k) ∧
      ∀ vs, k vs = .ok nextCur := by
    unfold Unroll.cutInWithPutBlock
    rw [hcutEq]
    have hrc : ∀ q ag, Cursor.resolveCutWithPutBlock q (k1ConsWaitStmt wScope wSem) ag k1SignalRegion =
        q.resolveWait ag .eq
          [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
           .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1)),
           .keyword `scope (.string wScope),
           .keyword `semantics (.string wSem)] k1SignalRegion := fun _ _ => rfl
    rw [hrc]
    have hbind : TileSignature.binds ⟨[`value, `expected, `peer, `scope, `semantics], 2, 5⟩
        [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
         .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1)),
         .keyword `scope (.string wScope),
         .keyword `semantics (.string wSem)] = Bool.true := rfl
    have hvn : (Params.valueNames (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1))).isEmpty = Bool.true := rfl
    have hsa0 : scaleArg? [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
         .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1)),
         .keyword `scope (.string wScope), .keyword `semantics (.string wSem)] `value 0 =
        some (.index `signal_buf [.atIndex (.ident `queue_offset)]) := rfl
    have hsa1 : scaleArg? [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
         .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1)),
         .keyword `scope (.string wScope), .keyword `semantics (.string wSem)] `expected 1 =
        some (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1)) := rfl
    have hsa2 : scaleArg? [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
         .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1)),
         .keyword `scope (.string wScope), .keyword `semantics (.string wSem)] `peer 2 = none := rfl
    have hsa3 : scaleArg? [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
         .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1)),
         .keyword `scope (.string wScope), .keyword `semantics (.string wSem)] `scope 3 =
        some (.string wScope) := rfl
    have hsa4 : scaleArg? [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
         .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1)),
         .keyword `scope (.string wScope), .keyword `semantics (.string wSem)] `semantics 4 =
        some (.string wSem) := rfl
    have hsr : k1SignalRegion (sigAddr r.val (iter.val % 2)) = some .int32 := by
      simp [k1SignalRegion]
    have hpe : Cursor.peArg (Scale.Cursor.mk
        ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) :: (`i, .integer iter.val) :: cur.names)
        (`i :: cur.fixed) cur.floats rest cur.signals none none)
        none = .ok none := rfl
    have hev1 := k1_eval_mul2_add1 iter cur.names (`i :: cur.fixed) cur.floats
    have hsub := k1_sub_qo iter cur.names (`i :: cur.fixed) cur.floats
    have hsel := k1_sel_sig r iter
    have hthrW := k1_waitThr_odd iter
    have hpeer : MemCut.peer a.threadAgent
        ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) :: (`i, .integer iter.val) :: cur.names)
        (sigAddr r.val (iter.val % 2)) none = .ok (sigAddr r.val (iter.val % 2)) :=
      k1_peer_none r 1 0 (bufReg `signal_buf) (iter.val % 2) _
    have hsigMem : cur.signals.contains `signal_buf = Bool.true := rfl
    have hind : Params.indicesNames [.atIndex (.ident `queue_offset)] = [] := rfl
    have hword : wordAt (Scale.Cursor.mk
        ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) :: (`i, .integer iter.val) :: cur.names)
        (`i :: cur.fixed) cur.floats rest cur.signals none none)
        (.index `signal_buf [.atIndex (.ident `queue_offset)]) =
        .ok ⟨sigAddr r.val (iter.val % 2), [], .int, Bool.false⟩ := by
      unfold wordAt
      simp only [Scale.Cursor.frame, hsigMem, hind, hluSig, hsub, hsel,
        List.isEmpty, Bool.not_false, Bool.and_true, beq_self_eq_true, Bool.true_or,
        Bind.bind, Except.bind, Pure.pure, Except.pure, ↓reduceIte]
    have hres := k1_resolveWait_cons_core
      (Scale.Cursor.mk
        ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) :: (`i, .integer iter.val) :: cur.names)
        (`i :: cur.fixed) cur.floats rest cur.signals none none)
      a.threadAgent (sigAddr r.val (iter.val % 2)) (sigAddr r.val (iter.val % 2))
      wScope wSem wm (iter.val / 2 * 2 + 1) (iter.val / 2 * 2 + 1)
      hsrc hev1 hthrW hword hpe hpeer hsr hlw'
    simp only [Scale.Cursor.start, Scale.Cursor.frame, Unroll.enter, ScaleArgs.worker_agent]
    rw [hres]
    simp only [Functor.map, Except.map, Bind.bind, Except.bind]
    refine ⟨_, rfl, fun vs => ?_⟩
    dsimp only [Function.comp]
    exact exitAt_same rfl rfl rfl
  obtain ⟨k, hcut, hk⟩ := hcut
  exact ⟨k, unit_stop_step rfl rfl rfl (anyNested_k1Rb rfl) (stop_k1Rb (by omega) rfl rfl rfl) hcut, hk⟩

/-- Producer `T.st` step (`t = 0`), parameterized by `sScope` (`"sys"` or `"gpu"`). -/
private theorem k1_prod_st_step (r : Fin 2) (iter : Fin 4) (ph : Nat)
    (sScope : String) (sm : Dist.Mode)
    (hsm : ∀ ag p, Mem.lower .tileScale71e7145 .st sScope "release" (MemCut.args ag p) =
      some (.lanes [[.access .store p sm]]))
    (tail : List Statement) :
    let a := k1ArgsVal r.val 0 0
    let cur : Scale.Cursor :=
      { names := k1PhaseNames ph ++ k1ProdBaseNames r.val 0, fixed := k1Fixed, floats := none,
        todo := Unroll.unit `i iter.val (k1Rb iter.val ++ [k1ProdStStmt sScope]) :: tail,
        signals := [`signal_buf], pending := none, terminal := none }
    let peer := (r.val + 1) % 2
    let nextCur : Scale.Cursor :=
      { cur with todo := Unroll.unit `i iter.val (k1Rb iter.val) :: tail }
    ∃ k,
      (∀ σ : DistState,
        ((Unroll.programWithPutBlock a.worker k1SignalRegion).segment (.ok cur)).run σ = some σ ∧
        ((Unroll.programWithPutBlock a.worker k1SignalRegion).segment (.ok cur)).reads σ = ∅ ∧
        ((Unroll.programWithPutBlock a.worker k1SignalRegion).segment (.ok cur)).writes σ = ∅ ∧
        (Unroll.programWithPutBlock a.worker k1SignalRegion).next (.ok cur) σ =
          .emitGroup ⟨a.threadAgent, .access .store (sigAddr peer (iter.val % 2)) sm,
            .store (.of .nat (iter.val / 2 * 2 + 1))⟩ [] k) ∧
      ∀ vs, k vs = .ok nextCur := by
  intro a cur peer nextCur
  have hunit := unitHead_k1Rb (iter := iter.val) (site := k1ProdStStmt sScope) (rest := [])
    (by omega) rfl rfl rfl
  have hlu1' : cur.names.lookup `queue_offset = none := by
    rw [show cur.names = k1PhaseNames ph ++ k1ProdBaseNames r.val 0 from rfl,
      k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
  have hlu2' : cur.names.lookup `queue_repeat = none := by
    rw [show cur.names = k1PhaseNames ph ++ k1ProdBaseNames r.val 0 from rfl,
      k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
  have hrb := run_k1Rb (ctx := a.worker) (f := cur.frame (.single default)) iter.isLt rfl rfl rfl hlu1' hlu2'
  have hcutEq := Unroll.cutInWith_unit Cursor.resolveCutWithPutBlock a.worker k1SignalRegion
    (p := cur) (f := cur.frame (.single default))
    (s := Unroll.unit `i iter.val (k1Rb iter.val ++ [k1ProdStStmt sScope])) (ss := tail)
    rfl rfl hunit (by simp [Unroll.unitHead?.eq_def, k1ProdStStmt]) rfl hrb
  have hsrc : MemCut.sourceOf
      ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
       (`i, .integer iter.val) :: cur.names) = .tileScale71e7145 := by
    have h := k1PhaseNames_sourceOf ph (k1ProdBaseNames r.val 0) rfl
    unfold MemCut.sourceOf at h ⊢
    simpa [cur, MemCut.deepEPName, List.lookup] using h
  have hrks : MemCut.ranksOf
      ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
       (`i, .integer iter.val) :: cur.names) = .ok 2 := by
    have h := k1PhaseNames_ranksOf ph (k1ProdBaseNames r.val 0)
    unfold MemCut.ranksOf at h ⊢
    simpa [cur, MemCut.ranksName, List.lookup] using h
  have hluSig : ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
      (`i, .integer iter.val) :: cur.names).lookup `signal_buf =
      some (.region ⟨⟨.global r.val, bufReg `signal_buf, 0⟩, Expr.denseAxes [2], .int, Bool.false⟩) := by
    simp only [cur, List.lookup]
    rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
  have hluPeer : ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
      (`i, .integer iter.val) :: cur.names).lookup `peer_rank =
      some (.integer ((r.val + 1) % 2)) := by
    simp only [cur, List.lookup]
    rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
  have hcut : ∃ k, Unroll.cutInWithPutBlock a.worker k1SignalRegion cur (cur.frame (.single default)) =
      .ok (.emitGroup ⟨a.threadAgent, .access .store (sigAddr peer (iter.val % 2)) sm,
        .store (.of .nat (iter.val / 2 * 2 + 1))⟩ [] k) ∧
      ∀ vs, k vs = .ok nextCur := by
    unfold Unroll.cutInWithPutBlock
    rw [hcutEq]
    have hrc : ∀ q ag, Cursor.resolveCutWithPutBlock q (k1ProdStStmt sScope) ag k1SignalRegion =
        q.resolveSt ag
          [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
           .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1)),
           .keyword `scope (.string sScope),
           .keyword `sem (.string "release"),
           .keyword `dst_pe (.ident `peer_rank)] := fun _ _ => rfl
    rw [hrc]
    have hbind : TileSignature.binds ⟨[`dst, `value, `scope, `sem, `na, `dst_pe], 2, 6⟩
        [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
         .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1)),
         .keyword `scope (.string sScope),
         .keyword `sem (.string "release"),
         .keyword `dst_pe (.ident `peer_rank)] = Bool.true := rfl
    have hvn : (Params.valueNames (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1))).isEmpty = Bool.true := rfl
    have hsa0 : scaleArg? [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
         .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1)),
         .keyword `scope (.string sScope), .keyword `sem (.string "release"),
         .keyword `dst_pe (.ident `peer_rank)] `dst 0 =
        some (.index `signal_buf [.atIndex (.ident `queue_offset)]) := rfl
    have hsa1 : scaleArg? [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
         .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1)),
         .keyword `scope (.string sScope), .keyword `sem (.string "release"),
         .keyword `dst_pe (.ident `peer_rank)] `value 1 =
        some (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1)) := rfl
    have hsa2 : scaleArg? [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
         .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1)),
         .keyword `scope (.string sScope), .keyword `sem (.string "release"),
         .keyword `dst_pe (.ident `peer_rank)] `scope 2 =
        some (.string sScope) := rfl
    have hsa3 : scaleArg? [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
         .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1)),
         .keyword `scope (.string sScope), .keyword `sem (.string "release"),
         .keyword `dst_pe (.ident `peer_rank)] `sem 3 =
        some (.string "release") := rfl
    have hsa4 : scaleArg? [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
         .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1)),
         .keyword `scope (.string sScope), .keyword `sem (.string "release"),
         .keyword `dst_pe (.ident `peer_rank)] `na 4 = none := rfl
    have hsa5 : scaleArg? [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
         .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1)),
         .keyword `scope (.string sScope), .keyword `sem (.string "release"),
         .keyword `dst_pe (.ident `peer_rank)] `dst_pe 5 =
        some (.ident `peer_rank) := rfl
    have hpe : Cursor.peArg (Scale.Cursor.mk
        ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) :: (`i, .integer iter.val) :: cur.names)
        (`i :: cur.fixed) cur.floats [] cur.signals none none)
        (some (.ident `peer_rank)) = .ok (some ((r.val + 1) % 2)) :=
      k1_peArg_peer _ _ hluPeer
    have hev1 := k1_eval_mul2_add1 iter cur.names (`i :: cur.fixed) cur.floats
    have hsub := k1_sub_qo iter cur.names (`i :: cur.fixed) cur.floats
    have hsel := k1_sel_sig r iter
    have hpeer : MemCut.peer a.threadAgent
        ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) :: (`i, .integer iter.val) :: cur.names)
        (sigAddr r.val (iter.val % 2)) (some ((r.val + 1) % 2)) = .ok (sigAddr peer (iter.val % 2)) :=
      k1_peer_global r 0 0 (bufReg `signal_buf) (iter.val % 2) _ hrks
    have hcell := k1_sigCell_odd iter
    have hsigMem : cur.signals.contains `signal_buf = Bool.true := rfl
    have hind : Params.indicesNames [.atIndex (.ident `queue_offset)] = [] := rfl
    have hmc : (Scale.Cursor.mk
        ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) :: (`i, .integer iter.val) :: cur.names)
        (`i :: cur.fixed) cur.floats [] cur.signals none none).memCell
        (.index `signal_buf [.atIndex (.ident `queue_offset)]) =
        .ok ⟨sigAddr r.val (iter.val % 2), [], .int, Bool.false⟩ := by
      unfold Scale.Cursor.memCell
      simp only [Scale.Cursor.frame, hind, hluSig, hsub, hsel,
        List.isEmpty, Bool.not_false, Bool.and_true,
        Bind.bind, Except.bind, Pure.pure, Except.pure, ↓reduceIte]
      rfl
    have hres := k1_resolveSt_prod_core
      (Scale.Cursor.mk
        ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) :: (`i, .integer iter.val) :: cur.names)
        (`i :: cur.fixed) cur.floats [] cur.signals none none)
      a.threadAgent (sigAddr r.val (iter.val % 2)) (sigAddr peer (iter.val % 2))
      sScope sm (iter.val / 2 * 2 + 1) ((r.val + 1) % 2) (.of .nat (iter.val / 2 * 2 + 1))
      hsrc hmc hpe hpeer hsigMem hev1 hcell (hsm a.threadAgent (sigAddr peer (iter.val % 2)))
    simp only [Scale.Cursor.start, Scale.Cursor.frame, Unroll.enter, ScaleArgs.worker_agent]
    rw [hres]
    simp only [Functor.map, Except.map, Bind.bind, Except.bind]
    refine ⟨_, rfl, fun vs => ?_⟩
    dsimp only [Function.comp]
    rw [exitAt_same rfl rfl rfl]
    simp [Unroll.exitTo, nextCur, cur, List.append_nil]
  obtain ⟨k, hcut, hk⟩ := hcut
  exact ⟨k, unit_stop_step rfl rfl rfl (anyNested_k1Rb rfl) (stop_k1Rb (by omega) rfl rfl rfl) hcut, hk⟩

/-- Consumer `T.st` step (`t = 0`), parameterized by `sScope` (`"sys"` or `"gpu"`). -/
private theorem k1_cons_st_step (r : Fin 2) (iter : Fin 4) (ph : Nat)
    (sScope : String) (sm : Dist.Mode)
    (hsm : ∀ ag p, Mem.lower .tileScale71e7145 .st sScope "release" (MemCut.args ag p) =
      some (.lanes [[.access .store p sm]]))
    (tail : List Statement) :
    let a := k1ArgsVal r.val 1 0
    let cur : Scale.Cursor :=
      { names := k1PhaseNames ph ++ k1ConsBaseNames r.val 0, fixed := k1Fixed, floats := none,
        todo := Unroll.unit `i iter.val (k1Rb iter.val ++ [k1ConsStStmt sScope]) :: tail,
        signals := [`signal_buf], pending := none, terminal := none }
    let nextCur : Scale.Cursor :=
      { cur with todo := Unroll.unit `i iter.val (k1Rb iter.val) :: tail }
    ∃ k,
      (∀ σ : DistState,
        ((Unroll.programWithPutBlock a.worker k1SignalRegion).segment (.ok cur)).run σ = some σ ∧
        ((Unroll.programWithPutBlock a.worker k1SignalRegion).segment (.ok cur)).reads σ = ∅ ∧
        ((Unroll.programWithPutBlock a.worker k1SignalRegion).segment (.ok cur)).writes σ = ∅ ∧
        (Unroll.programWithPutBlock a.worker k1SignalRegion).next (.ok cur) σ =
          .emitGroup ⟨a.threadAgent, .access .store (sigAddr r.val (iter.val % 2)) sm,
            .store (.of .nat (iter.val / 2 * 2 + 2))⟩ [] k) ∧
      ∀ vs, k vs = .ok nextCur := by
  intro a cur nextCur
  have hunit := unitHead_k1Rb (iter := iter.val) (site := k1ConsStStmt sScope) (rest := [])
    (by omega) rfl rfl rfl
  have hlu1' : cur.names.lookup `queue_offset = none := by
    rw [show cur.names = k1PhaseNames ph ++ k1ConsBaseNames r.val 0 from rfl,
      k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
  have hlu2' : cur.names.lookup `queue_repeat = none := by
    rw [show cur.names = k1PhaseNames ph ++ k1ConsBaseNames r.val 0 from rfl,
      k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
  have hrb := run_k1Rb (ctx := a.worker) (f := cur.frame (.single default)) iter.isLt rfl rfl rfl hlu1' hlu2'
  have hcutEq := Unroll.cutInWith_unit Cursor.resolveCutWithPutBlock a.worker k1SignalRegion
    (p := cur) (f := cur.frame (.single default))
    (s := Unroll.unit `i iter.val (k1Rb iter.val ++ [k1ConsStStmt sScope])) (ss := tail)
    rfl rfl hunit (by simp [Unroll.unitHead?.eq_def, k1ConsStStmt]) rfl hrb
  have hsrc : MemCut.sourceOf
      ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
       (`i, .integer iter.val) :: cur.names) = .tileScale71e7145 := by
    have h := k1PhaseNames_sourceOf ph (k1ConsBaseNames r.val 0) rfl
    unfold MemCut.sourceOf at h ⊢
    simpa [cur, MemCut.deepEPName, List.lookup] using h
  have hluSig : ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
      (`i, .integer iter.val) :: cur.names).lookup `signal_buf =
      some (.region ⟨⟨.global r.val, bufReg `signal_buf, 0⟩, Expr.denseAxes [2], .int, Bool.false⟩) := by
    simp only [cur, List.lookup]
    rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
  have hcut : ∃ k, Unroll.cutInWithPutBlock a.worker k1SignalRegion cur (cur.frame (.single default)) =
      .ok (.emitGroup ⟨a.threadAgent, .access .store (sigAddr r.val (iter.val % 2)) sm,
        .store (.of .nat (iter.val / 2 * 2 + 2))⟩ [] k) ∧
      ∀ vs, k vs = .ok nextCur := by
    unfold Unroll.cutInWithPutBlock
    rw [hcutEq]
    have hrc : ∀ q ag, Cursor.resolveCutWithPutBlock q (k1ConsStStmt sScope) ag k1SignalRegion =
        q.resolveSt ag
          [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
           .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 2)),
           .keyword `scope (.string sScope),
           .keyword `sem (.string "release"),
           .keyword `dst_pe (.neg (.integer 1))] := fun _ _ => rfl
    rw [hrc]
    have hbind : TileSignature.binds ⟨[`dst, `value, `scope, `sem, `na, `dst_pe], 2, 6⟩
        [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
         .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 2)),
         .keyword `scope (.string sScope),
         .keyword `sem (.string "release"),
         .keyword `dst_pe (.neg (.integer 1))] = Bool.true := rfl
    have hvn : (Params.valueNames (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 2))).isEmpty = Bool.true := rfl
    have hsa0 : scaleArg? [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
         .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 2)),
         .keyword `scope (.string sScope), .keyword `sem (.string "release"),
         .keyword `dst_pe (.neg (.integer 1))] `dst 0 =
        some (.index `signal_buf [.atIndex (.ident `queue_offset)]) := rfl
    have hsa1 : scaleArg? [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
         .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 2)),
         .keyword `scope (.string sScope), .keyword `sem (.string "release"),
         .keyword `dst_pe (.neg (.integer 1))] `value 1 =
        some (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 2)) := rfl
    have hsa2 : scaleArg? [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
         .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 2)),
         .keyword `scope (.string sScope), .keyword `sem (.string "release"),
         .keyword `dst_pe (.neg (.integer 1))] `scope 2 =
        some (.string sScope) := rfl
    have hsa3 : scaleArg? [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
         .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 2)),
         .keyword `scope (.string sScope), .keyword `sem (.string "release"),
         .keyword `dst_pe (.neg (.integer 1))] `sem 3 =
        some (.string "release") := rfl
    have hsa4 : scaleArg? [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
         .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 2)),
         .keyword `scope (.string sScope), .keyword `sem (.string "release"),
         .keyword `dst_pe (.neg (.integer 1))] `na 4 = none := rfl
    have hsa5 : scaleArg? [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
         .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 2)),
         .keyword `scope (.string sScope), .keyword `sem (.string "release"),
         .keyword `dst_pe (.neg (.integer 1))] `dst_pe 5 =
        some (.neg (.integer 1)) := rfl
    have hpe : Cursor.peArg (Scale.Cursor.mk
        ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) :: (`i, .integer iter.val) :: cur.names)
        (`i :: cur.fixed) cur.floats [] cur.signals none none)
        (some (.neg (.integer 1))) = .ok (some (-1)) := k1_peArg_neg1 _
    have hev1 := k1_eval_mul2_add2 iter cur.names (`i :: cur.fixed) cur.floats
    have hsub := k1_sub_qo iter cur.names (`i :: cur.fixed) cur.floats
    have hsel := k1_sel_sig r iter
    have hpeer : MemCut.peer a.threadAgent
        ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) :: (`i, .integer iter.val) :: cur.names)
        (sigAddr r.val (iter.val % 2)) (some (-1)) = .ok (sigAddr r.val (iter.val % 2)) :=
      k1_peer_local r 1 0 (bufReg `signal_buf) (iter.val % 2) _
    have hcell := k1_sigCell_even iter
    have hsigMem : cur.signals.contains `signal_buf = Bool.true := rfl
    have hind : Params.indicesNames [.atIndex (.ident `queue_offset)] = [] := rfl
    have hmc : (Scale.Cursor.mk
        ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) :: (`i, .integer iter.val) :: cur.names)
        (`i :: cur.fixed) cur.floats [] cur.signals none none).memCell
        (.index `signal_buf [.atIndex (.ident `queue_offset)]) =
        .ok ⟨sigAddr r.val (iter.val % 2), [], .int, Bool.false⟩ := by
      unfold Scale.Cursor.memCell
      simp only [Scale.Cursor.frame, hind, hluSig, hsub, hsel,
        List.isEmpty, Bool.not_false, Bool.and_true,
        Bind.bind, Except.bind, Pure.pure, Except.pure, ↓reduceIte]
      rfl
    have hres := k1_resolveSt_cons_core
      (Scale.Cursor.mk
        ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) :: (`i, .integer iter.val) :: cur.names)
        (`i :: cur.fixed) cur.floats [] cur.signals none none)
      a.threadAgent (sigAddr r.val (iter.val % 2)) (sigAddr r.val (iter.val % 2))
      sScope sm (iter.val / 2 * 2 + 2) (.of .nat (iter.val / 2 * 2 + 2))
      hsrc hmc hpe hpeer hsigMem hev1 hcell (hsm a.threadAgent (sigAddr r.val (iter.val % 2)))
    simp only [Scale.Cursor.start, Scale.Cursor.frame, Unroll.enter, ScaleArgs.worker_agent]
    rw [hres]
    simp only [Functor.map, Except.map, Bind.bind, Except.bind]
    refine ⟨_, rfl, fun vs => ?_⟩
    dsimp only [Function.comp]
    rw [exitAt_same rfl rfl rfl]
    simp [Unroll.exitTo, nextCur, cur, List.append_nil]
  obtain ⟨k, hcut, hk⟩ := hcut
  exact ⟨k, unit_stop_step rfl rfl rfl (anyNested_k1Rb rfl) (stop_k1Rb (by omega) rfl rfl rfl) hcut, hk⟩

/-- Shared `putBlockPlan` lemma for producer `T.put_block` (independent of `ph`, `t`, and `PutCut` step). -/
private theorem k1_prod_putBlockPlan (r t : Fin 2) (iter : Fin 4) (ph : Nat) (rest : List Statement) :
    let a := k1ArgsVal r.val 0 t.val
    let gNames := (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
                  (`i, .integer iter.val) :: (k1PhaseNames ph ++ k1ProdBaseNames r.val t.val)
    (Scale.Cursor.start ⟨.single default, gNames, `i :: k1Fixed, none⟩ rest [`signal_buf]).putBlockPlan
      a.threadAgent
      [.pos (.call `T.address_of [.pos (.index `input_buf [.atIndex (.ident `i), .atIndex (.integer 0)])]),
       .pos (.call `T.address_of [.pos (.index `queue_buf [.atIndex (.ident `queue_offset), .atIndex (.integer 0)])]),
       .pos (.integer 8), .keyword `dst_pe (.ident `peer_rank)] =
      .ok (⟨inAddr r.val (iter.val * 8), qAddr ((r.val + 1) % 2) (iter.val % 2 * 8), 8⟩, 4) := by
  intro a gNames
  have hrks : MemCut.ranksOf gNames = .ok 2 := by
    have h := k1PhaseNames_ranksOf ph (k1ProdBaseNames r.val t.val)
    unfold MemCut.ranksOf at h ⊢; simpa [gNames, MemCut.ranksName, List.lookup] using h
  have hluIn : gNames.lookup `input_buf =
      some (.region ⟨⟨.global r.val, bufReg `input_buf, 0⟩, Expr.denseAxes [4, 8], .fp32, Bool.false⟩) := by
    simp only [gNames, List.lookup]
    rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
  have hluQ : gNames.lookup `queue_buf =
      some (.region ⟨⟨.global r.val, bufReg `queue_buf, 0⟩, Expr.denseAxes [2, 8], .fp32, Bool.false⟩) := by
    simp only [gNames, List.lookup]
    rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
  have hluPeer : gNames.lookup `peer_rank = some (.integer ((r.val + 1) % 2)) := by
    simp only [gNames, List.lookup]
    rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
  have hdisj : PutCut.disjoint (inAddr r.val (iter.val * 8)) (qAddr ((r.val + 1) % 2) (iter.val % 2 * 8)) 8 = Bool.true := by
    fin_cases r <;> simp only [PutCut.disjoint, inAddr, qAddr, decide_eq_true_eq] <;> left <;> decide
  have hbind : TileSignature.binds ⟨[`src, `dst, `size, `dst_pe], 3, 4⟩
      [.pos (.call `T.address_of [.pos (.index `input_buf [.atIndex (.ident `i), .atIndex (.integer 0)])]),
       .pos (.call `T.address_of [.pos (.index `queue_buf [.atIndex (.ident `queue_offset), .atIndex (.integer 0)])]),
       .pos (.integer 8), .keyword `dst_pe (.ident `peer_rank)] = Bool.true := rfl
  have hsa0 : scaleArg? [.pos (.call `T.address_of [.pos (.index `input_buf [.atIndex (.ident `i), .atIndex (.integer 0)])]),
       .pos (.call `T.address_of [.pos (.index `queue_buf [.atIndex (.ident `queue_offset), .atIndex (.integer 0)])]),
       .pos (.integer 8), .keyword `dst_pe (.ident `peer_rank)] `src 0 =
      some (.call `T.address_of [.pos (.index `input_buf [.atIndex (.ident `i), .atIndex (.integer 0)])]) := rfl
  have hsa1 : scaleArg? [.pos (.call `T.address_of [.pos (.index `input_buf [.atIndex (.ident `i), .atIndex (.integer 0)])]),
       .pos (.call `T.address_of [.pos (.index `queue_buf [.atIndex (.ident `queue_offset), .atIndex (.integer 0)])]),
       .pos (.integer 8), .keyword `dst_pe (.ident `peer_rank)] `dst 1 =
      some (.call `T.address_of [.pos (.index `queue_buf [.atIndex (.ident `queue_offset), .atIndex (.integer 0)])]) := rfl
  have hsa2 : scaleArg? [.pos (.call `T.address_of [.pos (.index `input_buf [.atIndex (.ident `i), .atIndex (.integer 0)])]),
       .pos (.call `T.address_of [.pos (.index `queue_buf [.atIndex (.ident `queue_offset), .atIndex (.integer 0)])]),
       .pos (.integer 8), .keyword `dst_pe (.ident `peer_rank)] `size 2 =
      some (.integer 8) := rfl
  have hsa3 : scaleArg? [.pos (.call `T.address_of [.pos (.index `input_buf [.atIndex (.ident `i), .atIndex (.integer 0)])]),
       .pos (.call `T.address_of [.pos (.index `queue_buf [.atIndex (.ident `queue_offset), .atIndex (.integer 0)])]),
       .pos (.integer 8), .keyword `dst_pe (.ident `peer_rank)] `dst_pe 3 =
      some (.ident `peer_rank) := rfl
  have hta : a.threadAgent = .thread ⟨r.val, [0]⟩ 0 t.val := k1ArgsVal_agent r 0 t
  rw [hta]
  unfold Cursor.putBlockPlan
  have hsubIn : Expr.subscripts { memory := DistState.single default, names := gNames, fixed := `i :: k1Fixed, floats := none }
      [.atIndex (.ident `i), .atIndex (.integer 0)] = .ok [.point iter.val, .point 0] :=
    k1_sub_i0 iter (k1PhaseNames ph ++ k1ProdBaseNames r.val t.val) (`i :: k1Fixed) none
  have hsubQ : Expr.subscripts { memory := DistState.single default, names := gNames, fixed := `i :: k1Fixed, floats := none }
      [.atIndex (.ident `queue_offset), .atIndex (.integer 0)] = .ok [.point (iter.val % 2), .point 0] :=
    k1_sub_qo0 iter (k1PhaseNames ph ++ k1ProdBaseNames r.val t.val) (`i :: k1Fixed) none
  have hselIn := k1_sel_in r iter
  have hselQ := k1_sel_q r iter
  have hsz : Cursor.putBlockSize (Scale.Cursor.mk gNames (`i :: k1Fixed) none rest [`signal_buf] none none)
      (some (.integer 8)) = .ok 8 := k1_putBlockSize_8 _
  have hpe : Cursor.peArg (Scale.Cursor.mk gNames (`i :: k1Fixed) none rest [`signal_buf] none none)
      (some (.ident `peer_rank)) = .ok (some ((r.val + 1) % 2)) :=
    k1_peArg_peer _ _ hluPeer
  have hpeerIn : MemCut.peer (.thread ⟨r.val, [0]⟩ 0 t.val) gNames (inAddr r.val (iter.val * 8)) none =
      .ok (inAddr r.val (iter.val * 8)) := by
    simp [MemCut.peer, Agent.rankOf, inAddr]
  have hpeerQ : MemCut.peer (.thread ⟨r.val, [0]⟩ 0 t.val) gNames (qAddr r.val (iter.val % 2 * 8)) (some ((r.val + 1) % 2)) =
      .ok (qAddr ((r.val + 1) % 2) (iter.val % 2 * 8)) := by
    have h := k1_peer_global r 0 t (bufReg `queue_buf) (iter.val % 2 * 8) gNames hrks
    rw [k1ArgsVal_agent r 0 t] at h; exact h
  have halign : ((inAddr r.val (iter.val * 8)).offset % 4 = 0 ∧ (qAddr ((r.val + 1) % 2) (iter.val % 2 * 8)).offset % 4 = 0) := by
    simp only [inAddr, qAddr]; omega
  have hindIn : Params.indicesNames [.atIndex (.ident `i), .atIndex (.integer 0)] = [] := rfl
  have hindQ : Params.indicesNames [.atIndex (.ident `queue_offset), .atIndex (.integer 0)] = [] := rfl
  have hgl1 : ([Expr.Subscript.point iter.val, Expr.Subscript.point 0]).getLast? = some (.point 0) := rfl
  have hgl2 : ([Expr.Subscript.point (iter.val % 2), Expr.Subscript.point 0]).getLast? = some (.point 0) := rfl
  have hneNeg1 : ((some ((r.val + 1) % 2 : Int) == some (-1)) && !Bool.false) = Bool.false :=
    (fun (k : Fin 2) => by rcases k with ⟨rv, hrv⟩; interval_cases rv <;> rfl) r
  simp only [hbind, hsa0, hsa1, hsa2, hsa3, Scale.Cursor.start, Scale.Cursor.frame,
    hsz, PutCut.range, hindIn, hindQ, hsubIn, hsubQ, hluIn, hluQ, hgl1, hgl2, List.dropLast,
    List.cons_append, List.nil_append, hselIn, hselQ, List.map, List.isEmpty, Bool.not_false,
    Bool.and_true, beq_self_eq_true, PutVec.chunk,
    hpe, hpeerIn, hpeerQ, halign, hdisj,
    Bind.bind, Except.bind, Pure.pure, Except.pure, ↓reduceIte]
  rfl

/-- Shared `putBlockPlan` lemma for consumer `T.put_block` (independent of `ph`, `t`, and `PutCut` step). -/
private theorem k1_cons_putBlockPlan (r t : Fin 2) (iter : Fin 4) (ph : Nat) (rest : List Statement) :
    let a := k1ArgsVal r.val 1 t.val
    let gNames := (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
                  (`i, .integer iter.val) :: (k1PhaseNames ph ++ k1ConsBaseNames r.val t.val)
    (Scale.Cursor.start ⟨.single default, gNames, `i :: k1Fixed, none⟩ rest [`signal_buf]).putBlockPlan
      a.threadAgent
      [.pos (.call `T.address_of [.pos (.index `queue_buf [.atIndex (.ident `queue_offset), .atIndex (.integer 0)])]),
       .pos (.call `T.address_of [.pos (.index `output_buf [.atIndex (.ident `i), .atIndex (.integer 0)])]),
       .pos (.integer 8), .keyword `dst_pe (.neg (.integer 1))] =
      .ok (⟨qAddr r.val (iter.val % 2 * 8), outAddr r.val (iter.val * 8), 8⟩, 4) := by
  intro a gNames
  have hluQ : gNames.lookup `queue_buf =
      some (.region ⟨⟨.global r.val, bufReg `queue_buf, 0⟩, Expr.denseAxes [2, 8], .fp32, Bool.false⟩) := by
    simp only [gNames, List.lookup]
    rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
  have hluOut : gNames.lookup `output_buf =
      some (.region ⟨⟨.global r.val, bufReg `output_buf, 0⟩, Expr.denseAxes [4, 8], .fp32, Bool.false⟩) := by
    simp only [gNames, List.lookup]
    rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
  have hdisj : PutCut.disjoint (qAddr r.val (iter.val % 2 * 8)) (outAddr r.val (iter.val * 8)) 8 = Bool.true := by
    simp only [PutCut.disjoint, qAddr, outAddr, decide_eq_true_eq]
    right; left; exact out_ne_q.symm
  have hbind : TileSignature.binds ⟨[`src, `dst, `size, `dst_pe], 3, 4⟩
      [.pos (.call `T.address_of [.pos (.index `queue_buf [.atIndex (.ident `queue_offset), .atIndex (.integer 0)])]),
       .pos (.call `T.address_of [.pos (.index `output_buf [.atIndex (.ident `i), .atIndex (.integer 0)])]),
       .pos (.integer 8), .keyword `dst_pe (.neg (.integer 1))] = Bool.true := rfl
  have hsa0 : scaleArg? [.pos (.call `T.address_of [.pos (.index `queue_buf [.atIndex (.ident `queue_offset), .atIndex (.integer 0)])]),
       .pos (.call `T.address_of [.pos (.index `output_buf [.atIndex (.ident `i), .atIndex (.integer 0)])]),
       .pos (.integer 8), .keyword `dst_pe (.neg (.integer 1))] `src 0 =
      some (.call `T.address_of [.pos (.index `queue_buf [.atIndex (.ident `queue_offset), .atIndex (.integer 0)])]) := rfl
  have hsa1 : scaleArg? [.pos (.call `T.address_of [.pos (.index `queue_buf [.atIndex (.ident `queue_offset), .atIndex (.integer 0)])]),
       .pos (.call `T.address_of [.pos (.index `output_buf [.atIndex (.ident `i), .atIndex (.integer 0)])]),
       .pos (.integer 8), .keyword `dst_pe (.neg (.integer 1))] `dst 1 =
      some (.call `T.address_of [.pos (.index `output_buf [.atIndex (.ident `i), .atIndex (.integer 0)])]) := rfl
  have hsa2 : scaleArg? [.pos (.call `T.address_of [.pos (.index `queue_buf [.atIndex (.ident `queue_offset), .atIndex (.integer 0)])]),
       .pos (.call `T.address_of [.pos (.index `output_buf [.atIndex (.ident `i), .atIndex (.integer 0)])]),
       .pos (.integer 8), .keyword `dst_pe (.neg (.integer 1))] `size 2 =
      some (.integer 8) := rfl
  have hsa3 : scaleArg? [.pos (.call `T.address_of [.pos (.index `queue_buf [.atIndex (.ident `queue_offset), .atIndex (.integer 0)])]),
       .pos (.call `T.address_of [.pos (.index `output_buf [.atIndex (.ident `i), .atIndex (.integer 0)])]),
       .pos (.integer 8), .keyword `dst_pe (.neg (.integer 1))] `dst_pe 3 =
      some (.neg (.integer 1)) := rfl
  have hta : a.threadAgent = .thread ⟨r.val, [1]⟩ 0 t.val := k1ArgsVal_agent r 1 t
  rw [hta]
  unfold Cursor.putBlockPlan
  have hsubQ : Expr.subscripts { memory := DistState.single default, names := gNames, fixed := `i :: k1Fixed, floats := none }
      [.atIndex (.ident `queue_offset), .atIndex (.integer 0)] = .ok [.point (iter.val % 2), .point 0] :=
    k1_sub_qo0 iter (k1PhaseNames ph ++ k1ConsBaseNames r.val t.val) (`i :: k1Fixed) none
  have hsubOut : Expr.subscripts { memory := DistState.single default, names := gNames, fixed := `i :: k1Fixed, floats := none }
      [.atIndex (.ident `i), .atIndex (.integer 0)] = .ok [.point iter.val, .point 0] :=
    k1_sub_i0 iter (k1PhaseNames ph ++ k1ConsBaseNames r.val t.val) (`i :: k1Fixed) none
  have hselQ := k1_sel_q r iter
  have hselOut := k1_sel_out r iter
  have hsz : Cursor.putBlockSize (Scale.Cursor.mk gNames (`i :: k1Fixed) none rest [`signal_buf] none none)
      (some (.integer 8)) = .ok 8 := k1_putBlockSize_8 _
  have hpe : Cursor.peArg (Scale.Cursor.mk gNames (`i :: k1Fixed) none rest [`signal_buf] none none)
      (some (.neg (.integer 1))) = .ok (some (-1)) := k1_peArg_neg1 _
  have hpeerQ : MemCut.peer (.thread ⟨r.val, [1]⟩ 0 t.val) gNames (qAddr r.val (iter.val % 2 * 8)) none =
      .ok (qAddr r.val (iter.val % 2 * 8)) := by
    simp [MemCut.peer, Agent.rankOf, qAddr]
  have hpeerOut : MemCut.peer (.thread ⟨r.val, [1]⟩ 0 t.val) gNames (outAddr r.val (iter.val * 8)) (some (-1)) =
      .ok (outAddr r.val (iter.val * 8)) := by
    have h := k1_peer_local r 1 t (bufReg `output_buf) (iter.val * 8) gNames
    rw [k1ArgsVal_agent r 1 t] at h; exact h
  have halign : ((qAddr r.val (iter.val % 2 * 8)).offset % 4 = 0 ∧ (outAddr r.val (iter.val * 8)).offset % 4 = 0) := by
    simp only [qAddr, outAddr]; omega
  have hindQ : Params.indicesNames [.atIndex (.ident `queue_offset), .atIndex (.integer 0)] = [] := rfl
  have hindOut : Params.indicesNames [.atIndex (.ident `i), .atIndex (.integer 0)] = [] := rfl
  have hgl1 : ([Expr.Subscript.point (iter.val % 2), Expr.Subscript.point 0]).getLast? = some (.point 0) := rfl
  have hgl2 : ([Expr.Subscript.point iter.val, Expr.Subscript.point 0]).getLast? = some (.point 0) := rfl
  simp only [hbind, hsa0, hsa1, hsa2, hsa3, Scale.Cursor.start, Scale.Cursor.frame,
    hsz, PutCut.range, hindQ, hindOut, hsubQ, hsubOut, hluQ, hluOut, hgl1, hgl2, List.dropLast,
    List.cons_append, List.nil_append, hselQ, hselOut, List.map, List.isEmpty, Bool.not_false,
    Bool.not_true, Bool.and_true, Bool.and_false, beq_self_eq_true, PutVec.chunk,
    hpe, hpeerQ, hpeerOut, halign, hdisj,
    Bind.bind, Except.bind, Pure.pure, Except.pure, ↓reduceIte]
  rfl

private theorem notRes_qr : PutCut.reserved `queue_repeat = Bool.false := by decide
private theorem notRes_qo : PutCut.reserved `queue_offset = Bool.false := by decide
private theorem notRes_i : PutCut.reserved `i = Bool.false := by decide
private theorem res_step : PutCut.reserved PutCut.stepName = Bool.true := by decide
private theorem res_val : PutCut.reserved PutCut.valueName = Bool.true := by decide
private theorem isLow_step : isLoweringName PutCut.stepName = Bool.true := by decide
private theorem isLow_val : isLoweringName PutCut.valueName = Bool.true := by decide
private theorem isNotLow_qr : isLoweringName `queue_repeat = Bool.false := by decide
private theorem isNotLow_qo : isLoweringName `queue_offset = Bool.false := by decide
private theorem isNotLow_i : isLoweringName `i = Bool.false := by decide

/-- Producer `T.put_block` load step (`k = 2 * j`, `j : Fin 4`) with symbolic `cell : MemCell`. -/
private theorem k1_prod_putLoad_step (r t : Fin 2) (iter j : Fin 4) (ph : Nat)
    (rest tail : List Statement) :
    let a := k1ArgsVal r.val 0 t.val
    let cur : Scale.Cursor :=
      { names := if j.val = 0 then k1PhaseNames ph ++ k1ProdBaseNames r.val t.val
                 else k1PutNames (2 * j.val) none ph (k1ProdBaseNames r.val t.val),
        fixed := k1Fixed, floats := none,
        todo := Unroll.unit `i iter.val (k1Rb iter.val ++ k1ProdPutStmt :: rest) :: tail,
        signals := [`signal_buf], pending := none, terminal := none }
    let src := inAddr r.val (iter.val * 8 + (4 * t.val + j.val))
    ∃ k,
      (∀ σ : DistState,
        ((Unroll.programWithPutBlock a.worker k1SignalRegion).segment (.ok cur)).run σ = some σ ∧
        ((Unroll.programWithPutBlock a.worker k1SignalRegion).segment (.ok cur)).reads σ = ∅ ∧
        ((Unroll.programWithPutBlock a.worker k1SignalRegion).segment (.ok cur)).writes σ = ∅ ∧
        (Unroll.programWithPutBlock a.worker k1SignalRegion).next (.ok cur) σ =
          .emitGroup ⟨a.threadAgent, .access .load src .plain, .noValue⟩ [] k) ∧
      (∀ cell v, PutCut.toScalar cell = some v →
        k [some cell] = .ok
          { cur with names := k1PutNames (2 * j.val + 1) (some v) ph (k1ProdBaseNames r.val t.val) }) ∧
      (∀ vs, (∀ cell, vs = [some cell] → PutCut.toScalar cell = none) → ∃ err, k vs = .error err) := by
  intro a cur src
  have hunit := unitHead_k1Rb (iter := iter.val) (site := k1ProdPutStmt) (rest := rest)
    (by omega) rfl rfl rfl
  have hlu1' : cur.names.lookup `queue_offset = none := by
    dsimp only [cur]; split
    · rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
    · simp only [k1PutNames, PutCut.bind, PutCut.stepName, List.lookup]
      rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
  have hlu2' : cur.names.lookup `queue_repeat = none := by
    dsimp only [cur]; split
    · rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
    · simp only [k1PutNames, PutCut.bind, PutCut.stepName, List.lookup]
      rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
  have hrb := run_k1Rb (ctx := a.worker) (f := cur.frame (.single default)) iter.isLt rfl rfl rfl hlu1' hlu2'
  have hcutEq := Unroll.cutInWith_unit Cursor.resolveCutWithPutBlock a.worker k1SignalRegion
    (p := cur) (f := cur.frame (.single default))
    (s := Unroll.unit `i iter.val (k1Rb iter.val ++ k1ProdPutStmt :: rest)) (ss := tail)
    rfl rfl hunit (by simp [Unroll.unitHead?.eq_def, k1ProdPutStmt]) rfl hrb
  have hclr : PutCut.clear
      ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
       (`i, .integer iter.val) :: cur.names) =
      (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
      (`i, .integer iter.val) :: (k1PhaseNames ph ++ k1ProdBaseNames r.val t.val) := by
    dsimp only [cur]; split
    · simp only [PutCut.clear, List.filter_cons, notRes_qr, notRes_qo, notRes_i, Bool.not_false, ↓reduceIte]
      exact congrArg _ (congrArg _ (congrArg _ (k1PhaseNames_clear ph _ (clear_prodBase r.val t.val))))
    · simp only [k1PutNames, PutCut.bind, PutCut.clear, List.filter_cons,
        notRes_qr, notRes_qo, notRes_i, res_step, Bool.not_false, Bool.not_true, ↓reduceIte]
      exact congrArg _ (congrArg _ (congrArg _ (k1PhaseNames_clear ph _ (clear_prodBase r.val t.val))))
  have hthr : SyncCut.threadsOf
      ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
       (`i, .integer iter.val) :: cur.names) = .ok 2 := by
    have h := k1PhaseNames_threadsOf ph (k1ProdBaseNames r.val t.val)
    unfold SyncCut.threadsOf at h ⊢
    have h1 : (SyncCut.threadsName == `queue_repeat) = Bool.false := by decide
    have h2 : (SyncCut.threadsName == `queue_offset) = Bool.false := by decide
    have h3 : (SyncCut.threadsName == `i) = Bool.false := by decide
    have h4 : (SyncCut.threadsName == PutCut.stepName) = Bool.false := by decide
    have hlu : ((`queue_repeat, Expr.Scalar.integer (iter.val / 2)) ::
        (`queue_offset, Expr.Scalar.integer (iter.val % 2)) ::
        (`i, Expr.Scalar.integer iter.val) :: cur.names).lookup SyncCut.threadsName =
        (k1PhaseNames ph ++ k1ProdBaseNames r.val t.val).lookup SyncCut.threadsName := by
      dsimp only [cur]; split
      · simp only [List.lookup, h1, h2, h3]
      · simp only [k1PutNames, PutCut.bind, List.lookup, h1, h2, h3, h4]
    rw [hlu]; exact h
  have hstep : PutCut.stepOf
      ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
       (`i, .integer iter.val) :: cur.names) = .ok (2 * j.val) := by
    have h1 : (PutCut.stepName == `queue_repeat) = Bool.false := by decide
    have h2 : (PutCut.stepName == `queue_offset) = Bool.false := by decide
    have h3 : (PutCut.stepName == `i) = Bool.false := by decide
    have h4 : (PutCut.stepName == PutCut.stepName) = Bool.true := by decide
    dsimp only [cur]; split
    · rename_i hj0; rw [hj0]
      have hnone : (k1PhaseNames ph ++ k1ProdBaseNames r.val t.val).lookup PutCut.stepName = none := by
        rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
      simp [PutCut.stepOf, List.lookup, h1, h2, h3, hnone]
    · simp only [PutCut.stepOf, k1PutNames, PutCut.bind, List.lookup, h1, h2, h3, h4]
      split
      · exact congrArg Except.ok (by omega)
      · rename_i hle; exact absurd (by omega : (0 : Int) ≤ ↑(2 * j.val)) hle
  have hplan := k1_prod_putBlockPlan r t iter ph rest
  have hta : a.threadAgent = .thread ⟨r.val, [0]⟩ 0 t.val := k1ArgsVal_agent r 0 t
  have hel : (PutBlockCut.elems 2 4 8 t.val)[(2 * j.val) / 2]? = some (4 * t.val + j.val) := by
    fin_cases t <;> fin_cases j <;> rfl
  have hcut : ∃ k, Unroll.cutInWithPutBlock a.worker k1SignalRegion cur (cur.frame (.single default)) =
      .ok (.emitGroup ⟨a.threadAgent, .access .load src .plain, .noValue⟩ [] k) ∧
      (∀ cell v, PutCut.toScalar cell = some v →
        k [some cell] = .ok
          { cur with names := k1PutNames (2 * j.val + 1) (some v) ph (k1ProdBaseNames r.val t.val) }) ∧
      (∀ vs, (∀ cell, vs = [some cell] → PutCut.toScalar cell = none) → ∃ err, k vs = .error err) := by
    unfold Unroll.cutInWithPutBlock
    rw [hcutEq]
    unfold Cursor.resolveCutWithPutBlock Cursor.resolvePutBlock
    simp only [k1ProdPutStmt, ScaleArgs.worker_agent, Scale.Cursor.start, Scale.Cursor.frame, Scale.Cursor.putDone, Unroll.enter, hclr]
    have hplan' := hplan
    dsimp only [Scale.Cursor.start] at hplan'
    rw [hta] at hplan' ⊢
    simp only [cur] at hplan' hthr hstep ⊢
    simp only [hthr, t.isLt, ↓reduceIte, hplan', hstep, PutBlockCut.step,
      Bind.bind, Except.bind, Pure.pure, Except.pure, hel, PutBlockCut.row_args,
      Nat.mul_mod_right, PutCut.shift, inAddr, src, Functor.map, Except.map]
    refine ⟨_, rfl, ⟨fun cell v hv => ?_, fun vs hnone => ?_⟩⟩
    swap
    · dsimp only [Function.comp]
      cases vs with
      | nil => exact ⟨_, rfl⟩
      | cons v rest =>
        cases v with
        | none => exact ⟨_, rfl⟩
        | some cell =>
          cases rest with
          | nil => simp only [PutCut.loadResult, hnone cell rfl]; exact ⟨_, rfl⟩
          | cons _ _ => exact ⟨_, rfl⟩
    dsimp only [Function.comp]
    simp only [PutCut.loadResult, hv]
    have hclr' : PutCut.clear
        ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
         (`i, .integer iter.val) ::
         (if j.val = 0 then k1PhaseNames ph ++ k1ProdBaseNames r.val t.val
          else k1PutNames (2 * j.val) none ph (k1ProdBaseNames r.val t.val))) =
        (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
        (`i, .integer iter.val) :: (k1PhaseNames ph ++ k1ProdBaseNames r.val t.val) := hclr
    have hne : (Scale.Cursor.putNext
        (Scale.Cursor.mk ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
                   (`i, .integer iter.val) ::
                   (if j.val = 0 then k1PhaseNames ph ++ k1ProdBaseNames r.val t.val
                    else k1PutNames (2 * j.val) none ph (k1ProdBaseNames r.val t.val)))
          (`i :: k1Fixed) none rest [`signal_buf] none none)
        k1ProdPutStmt (2 * j.val + 1) (some v)).names ≠
        (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
        (`i, .integer iter.val) ::
        (if j.val = 0 then k1PhaseNames ph ++ k1ProdBaseNames r.val t.val
         else k1PutNames (2 * j.val) none ph (k1ProdBaseNames r.val t.val)) := by
      intro h; simp [Scale.Cursor.putNext, PutCut.bind, PutCut.stepName] at h
    rw [exitAt_lowering rfl rfl hne]
    · simp only [Unroll.exitTo, Scale.Cursor.putNext, hclr', PutCut.bind, Unroll.loweringNames,
        Unroll.userNames, List.filter_cons, isLow_step, isLow_val, isNotLow_qr, isNotLow_qo, isNotLow_i, ↓reduceIte]
      have hL : Unroll.loweringNames (k1PhaseNames ph ++ k1ProdBaseNames r.val t.val) = k1PhaseNames ph :=
        k1PhaseNames_loweringNames ph _ (loweringNames_prodBase r.val t.val)
      have hU : Unroll.userNames cur.names = k1ProdBaseNames r.val t.val := by
        dsimp only [cur]; split
        · exact k1PhaseNames_userNames ph _ (userNames_prodBase r.val t.val)
        · simp only [k1PutNames, PutCut.bind, Unroll.userNames, List.filter_cons, isLow_step, Bool.not_true]
          exact k1PhaseNames_userNames ph _ (userNames_prodBase r.val t.val)
      have hU' : Unroll.userNames (if j.val = 0 then k1PhaseNames ph ++ k1ProdBaseNames r.val t.val
          else k1PutNames (2 * j.val) none ph (k1ProdBaseNames r.val t.val)) = k1ProdBaseNames r.val t.val := hU
      change Except.ok (Scale.Cursor.mk
        ((PutCut.stepName, .integer (2 * j.val + 1)) :: (PutCut.valueName, v) ::
          Unroll.loweringNames (k1PhaseNames ph ++ k1ProdBaseNames r.val t.val) ++
          Unroll.userNames (if j.val = 0 then k1PhaseNames ph ++ k1ProdBaseNames r.val t.val
            else k1PutNames (2 * j.val) none ph (k1ProdBaseNames r.val t.val)))
        k1Fixed none (Unroll.unit `i iter.val (k1Rb iter.val ++ k1ProdPutStmt :: rest) :: tail)
        [`signal_buf] none none) = _
      rw [hL, hU']; rfl
    · simp only [Scale.Cursor.putNext, hclr', PutCut.bind, Unroll.userNames, List.filter_cons,
        isLow_step, isLow_val, isNotLow_qr, isNotLow_qo, isNotLow_i, Bool.not_true, Bool.not_false, ↓reduceIte]
      have hU1 : Unroll.userNames (k1PhaseNames ph ++ k1ProdBaseNames r.val t.val) = k1ProdBaseNames r.val t.val :=
        k1PhaseNames_userNames ph _ (userNames_prodBase r.val t.val)
      have hU2 : Unroll.userNames (if j.val = 0 then k1PhaseNames ph ++ k1ProdBaseNames r.val t.val
          else k1PutNames (2 * j.val) none ph (k1ProdBaseNames r.val t.val)) = k1ProdBaseNames r.val t.val := by
        split
        · exact hU1
        · simp only [k1PutNames, PutCut.bind, Unroll.userNames, List.filter_cons, isLow_step, Bool.not_true]
          exact hU1
      change (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
        (`i, .integer iter.val) :: Unroll.userNames (k1PhaseNames ph ++ k1ProdBaseNames r.val t.val) =
        (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
        (`i, .integer iter.val) :: Unroll.userNames (if j.val = 0 then k1PhaseNames ph ++ k1ProdBaseNames r.val t.val
          else k1PutNames (2 * j.val) none ph (k1ProdBaseNames r.val t.val))
      rw [hU1, hU2]
    · simp only [Scale.Cursor.putNext, hclr', PutCut.bind, Unroll.loweringNames, List.filter_cons,
        isLow_step, isLow_val, isNotLow_qr, isNotLow_qo, isNotLow_i, ↓reduceIte]
      have hL : Unroll.loweringNames (k1PhaseNames ph ++ k1ProdBaseNames r.val t.val) = k1PhaseNames ph :=
        k1PhaseNames_loweringNames ph _ (loweringNames_prodBase r.val t.val)
      change ((PutCut.stepName, Expr.Scalar.integer (2 * j.val + 1)) :: (PutCut.valueName, v) ::
        Unroll.loweringNames (k1PhaseNames ph ++ k1ProdBaseNames r.val t.val)).all
        (fun p => Unroll.isNonRegion p.2) = Bool.true
      rw [hL, List.all_cons, List.all_cons,
        show Unroll.isNonRegion (.integer (2 * j.val + 1)) = Bool.true from rfl,
        isNonRegion_of_toScalar hv]
      simpa using k1PhaseNames_nonRegion ph
  obtain ⟨k, hcut, hk⟩ := hcut
  exact ⟨k, unit_stop_step rfl rfl rfl (anyNested_k1Rb rfl) (stop_k1Rb (by omega) rfl rfl rfl) hcut, hk⟩

/-- Producer `T.put_block` store step (`k = 2 * j + 1`, `j : Fin 4`) with symbolic `cell : MemCell`. -/
private theorem k1_prod_putStore_step (r t : Fin 2) (iter j : Fin 4) (ph : Nat)
    (rest tail : List Statement) (cell : MemCell) (v : Expr.Scalar) (hv : PutCut.toScalar cell = some v) :
    let a := k1ArgsVal r.val 0 t.val
    let cur : Scale.Cursor :=
      { names := k1PutNames (2 * j.val + 1) (some v) ph (k1ProdBaseNames r.val t.val),
        fixed := k1Fixed, floats := none,
        todo := Unroll.unit `i iter.val (k1Rb iter.val ++ k1ProdPutStmt :: rest) :: tail,
        signals := [`signal_buf], pending := none, terminal := none }
    let dst := qAddr ((r.val + 1) % 2) (iter.val % 2 * 8 + (4 * t.val + j.val))
    let nextCur : Scale.Cursor :=
      if j.val + 1 < 4 then
        { cur with names := k1PutNames (2 * j.val + 2) none ph (k1ProdBaseNames r.val t.val) }
      else
        { cur with names := k1PhaseNames ph ++ k1ProdBaseNames r.val t.val,
                   todo := Unroll.unit `i iter.val (k1Rb iter.val ++ rest) :: tail }
    ∃ k,
      (∀ σ : DistState,
        ((Unroll.programWithPutBlock a.worker k1SignalRegion).segment (.ok cur)).run σ = some σ ∧
        ((Unroll.programWithPutBlock a.worker k1SignalRegion).segment (.ok cur)).reads σ = ∅ ∧
        ((Unroll.programWithPutBlock a.worker k1SignalRegion).segment (.ok cur)).writes σ = ∅ ∧
        (Unroll.programWithPutBlock a.worker k1SignalRegion).next (.ok cur) σ =
          .emitGroup ⟨a.threadAgent, .access .store dst .plain, .store cell⟩ [] k) ∧
      ∀ vs, k vs = .ok nextCur := by
  intro a cur dst nextCur
  have hunit := unitHead_k1Rb (iter := iter.val) (site := k1ProdPutStmt) (rest := rest)
    (by omega) rfl rfl rfl
  have hlu1' : cur.names.lookup `queue_offset = none := by
    simp only [cur, k1PutNames, PutCut.bind, PutCut.stepName, PutCut.valueName, List.lookup]
    rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
  have hlu2' : cur.names.lookup `queue_repeat = none := by
    simp only [cur, k1PutNames, PutCut.bind, PutCut.stepName, PutCut.valueName, List.lookup]
    rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
  have hrb := run_k1Rb (ctx := a.worker) (f := cur.frame (.single default)) iter.isLt rfl rfl rfl hlu1' hlu2'
  have hcutEq := Unroll.cutInWith_unit Cursor.resolveCutWithPutBlock a.worker k1SignalRegion
    (p := cur) (f := cur.frame (.single default))
    (s := Unroll.unit `i iter.val (k1Rb iter.val ++ k1ProdPutStmt :: rest)) (ss := tail)
    rfl rfl hunit (by simp [Unroll.unitHead?.eq_def, k1ProdPutStmt]) rfl hrb
  have hclr : PutCut.clear
      ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
       (`i, .integer iter.val) :: cur.names) =
      (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
      (`i, .integer iter.val) :: (k1PhaseNames ph ++ k1ProdBaseNames r.val t.val) := by
    simp only [cur, k1PutNames, PutCut.bind, PutCut.clear, List.filter_cons,
      notRes_qr, notRes_qo, notRes_i, res_step, res_val, Bool.not_false, Bool.not_true, ↓reduceIte]
    exact congrArg _ (congrArg _ (congrArg _ (k1PhaseNames_clear ph _ (clear_prodBase r.val t.val))))
  have hthr : SyncCut.threadsOf
      ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
       (`i, .integer iter.val) :: cur.names) = .ok 2 := by
    have h := k1PhaseNames_threadsOf ph (k1ProdBaseNames r.val t.val)
    unfold SyncCut.threadsOf at h ⊢
    simpa [cur, k1PutNames, PutCut.bind, PutCut.stepName, PutCut.valueName, SyncCut.threadsName, List.lookup] using h
  have hstep : PutCut.stepOf
      ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
       (`i, .integer iter.val) :: cur.names) = .ok (2 * j.val + 1) := by
    simp only [PutCut.stepOf, cur, k1PutNames, PutCut.bind, List.lookup,
      show (PutCut.stepName == `queue_repeat) = Bool.false from by decide,
      show (PutCut.stepName == `queue_offset) = Bool.false from by decide,
      show (PutCut.stepName == `i) = Bool.false from by decide,
      show (PutCut.stepName == PutCut.stepName) = Bool.true from by decide]
    split
    · exact congrArg Except.ok (by omega)
    · rename_i hle; exact absurd (by omega : (0 : Int) ≤ ↑(2 * j.val + 1)) hle
  have hval : ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
      (`i, .integer iter.val) :: cur.names).lookup PutCut.valueName = some v := by
    simp only [cur, k1PutNames, PutCut.bind, List.lookup,
      show (PutCut.valueName == `queue_repeat) = Bool.false from by decide,
      show (PutCut.valueName == `queue_offset) = Bool.false from by decide,
      show (PutCut.valueName == `i) = Bool.false from by decide,
      show (PutCut.valueName == PutCut.stepName) = Bool.false from by decide,
      show (PutCut.valueName == PutCut.valueName) = Bool.true from by decide]
  have hplan := k1_prod_putBlockPlan r t iter ph rest
  have hta : a.threadAgent = .thread ⟨r.val, [0]⟩ 0 t.val := k1ArgsVal_agent r 0 t
  have hel : (PutBlockCut.elems 2 4 8 t.val)[(2 * j.val + 1) / 2]? = some (4 * t.val + j.val) := by
    fin_cases t <;> fin_cases j <;> rfl
  have hodd : (2 * j.val + 1) % 2 ≠ 0 := by omega
  have hof : PutCut.ofScalar v = some cell := PutCut.ofScalar_toScalar hv
  have hcut : ∃ k, Unroll.cutInWithPutBlock a.worker k1SignalRegion cur (cur.frame (.single default)) =
      .ok (.emitGroup ⟨a.threadAgent, .access .store dst .plain, .store cell⟩ [] k) ∧
      ∀ vs, k vs = .ok nextCur := by
    unfold Unroll.cutInWithPutBlock
    rw [hcutEq]
    unfold Cursor.resolveCutWithPutBlock Cursor.resolvePutBlock
    simp only [k1ProdPutStmt, ScaleArgs.worker_agent, Scale.Cursor.start, Scale.Cursor.frame, Scale.Cursor.putDone, Unroll.enter, hclr]
    have hplan' := hplan
    dsimp only [Scale.Cursor.start] at hplan'
    rw [hta] at hplan' ⊢
    simp only [cur] at hplan' hthr hstep hval ⊢
    simp only [hthr, t.isLt, ↓reduceIte, hplan', hstep, hval, PutBlockCut.step,
      Bind.bind, Except.bind, Pure.pure, Except.pure, hel, PutBlockCut.row_args,
      hodd, hof, PutCut.shift, qAddr, dst, Functor.map, Except.map]
    refine ⟨_, rfl, fun vs => ?_⟩
    have hlen : (PutBlockCut.elems 2 4 8 t.val).length = 4 := by fin_cases t <;> rfl
    have hdiv : (2 * j.val + 1) / 2 = j.val := by omega
    have hL : Unroll.loweringNames (k1PhaseNames ph ++ k1ProdBaseNames r.val t.val) = k1PhaseNames ph :=
      k1PhaseNames_loweringNames ph _ (loweringNames_prodBase r.val t.val)
    have hU : Unroll.userNames (k1PhaseNames ph ++ k1ProdBaseNames r.val t.val) = k1ProdBaseNames r.val t.val :=
      k1PhaseNames_userNames ph _ (userNames_prodBase r.val t.val)
    have hUcur : Unroll.userNames cur.names = k1ProdBaseNames r.val t.val := by
      simp only [cur, k1PutNames, PutCut.bind, Unroll.userNames, List.filter_cons,
        isLow_step, isLow_val, Bool.not_true]; exact hU
    have hclr' : PutCut.clear
        ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
         (`i, .integer iter.val) :: k1PutNames (2 * j.val + 1) (some v) ph (k1ProdBaseNames r.val t.val)) =
        (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
        (`i, .integer iter.val) :: (k1PhaseNames ph ++ k1ProdBaseNames r.val t.val) := hclr
    have hUcur' : Unroll.userNames (k1PutNames (2 * j.val + 1) (some v) ph (k1ProdBaseNames r.val t.val)) =
        k1ProdBaseNames r.val t.val := hUcur
    simp only [hlen, hdiv]
    split
    · rename_i hlt
      dsimp only [Function.comp]
      rw [exitAt_lowering rfl rfl (fun h => by simp [Scale.Cursor.putNext, PutCut.bind, PutCut.stepName] at h)]
      · simp only [nextCur, hlt, ↓reduceIte, Unroll.exitTo, Scale.Cursor.putNext, hclr', PutCut.bind,
          Unroll.loweringNames, Unroll.userNames, List.filter_cons,
          isLow_step, isNotLow_qr, isNotLow_qo, isNotLow_i, ↓reduceIte]
        change Except.ok (Scale.Cursor.mk
          ((PutCut.stepName, .integer (2 * j.val + 2)) ::
            Unroll.loweringNames (k1PhaseNames ph ++ k1ProdBaseNames r.val t.val) ++
            Unroll.userNames (k1PutNames (2 * j.val + 1) (some v) ph (k1ProdBaseNames r.val t.val)))
          k1Fixed none (Unroll.unit `i iter.val (k1Rb iter.val ++ k1ProdPutStmt :: rest) :: tail)
          [`signal_buf] none none) = _
        rw [hL, hUcur']
        simp only [k1PutNames, PutCut.bind]
        exact congrArg (fun z => Except.ok (Scale.Cursor.mk
          ((PutCut.stepName, .integer z) :: k1PhaseNames ph ++ k1ProdBaseNames r.val t.val)
          k1Fixed none (Unroll.unit `i iter.val (k1Rb iter.val ++ k1ProdPutStmt :: rest) :: tail)
          [`signal_buf] none none)) (by omega)
      · simp only [Scale.Cursor.putNext, hclr', PutCut.bind, Unroll.userNames, List.filter_cons,
          isLow_step, isNotLow_qr, isNotLow_qo, isNotLow_i, Bool.not_true, Bool.not_false, ↓reduceIte]
        change (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
          (`i, .integer iter.val) :: Unroll.userNames (k1PhaseNames ph ++ k1ProdBaseNames r.val t.val) =
          (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
          (`i, .integer iter.val) :: Unroll.userNames (k1PutNames (2 * j.val + 1) (some v) ph (k1ProdBaseNames r.val t.val))
        rw [hU, hUcur']
      · simp only [Scale.Cursor.putNext, hclr', PutCut.bind, Unroll.loweringNames, List.filter_cons,
          isLow_step, isNotLow_qr, isNotLow_qo, isNotLow_i, ↓reduceIte]
        change ((PutCut.stepName, Expr.Scalar.integer (2 * j.val + 2)) ::
          Unroll.loweringNames (k1PhaseNames ph ++ k1ProdBaseNames r.val t.val)).all
          (fun p => Unroll.isNonRegion p.2) = Bool.true
        rw [hL]; simpa [Unroll.isNonRegion] using k1PhaseNames_nonRegion ph
    · rename_i hnlt
      have hne : (Scale.Cursor.mk
          ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
           (`i, .integer iter.val) :: (k1PhaseNames ph ++ k1ProdBaseNames r.val t.val))
          (`i :: k1Fixed) none rest [`signal_buf] none none).names ≠
          (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
          (`i, .integer iter.val) :: k1PutNames (2 * j.val + 1) (some v) ph (k1ProdBaseNames r.val t.val) := by
        intro h
        have hlenEq := congrArg List.length h
        simp only [k1PutNames, PutCut.bind, List.length_cons, List.length_append] at hlenEq
        omega
      dsimp only [Function.comp]
      rw [exitAt_lowering rfl rfl hne]
      · simp only [nextCur, hnlt, ↓reduceIte, Unroll.exitTo,
          Unroll.loweringNames, Unroll.userNames, List.filter_cons,
          isNotLow_qr, isNotLow_qo, isNotLow_i, ↓reduceIte]
        change Except.ok (Scale.Cursor.mk
          (Unroll.loweringNames (k1PhaseNames ph ++ k1ProdBaseNames r.val t.val) ++
            Unroll.userNames (k1PutNames (2 * j.val + 1) (some v) ph (k1ProdBaseNames r.val t.val)))
          k1Fixed none (Unroll.unit `i iter.val (k1Rb iter.val ++ rest) :: tail)
          [`signal_buf] none none) = _
        rw [hL, hUcur']
      · simp only [Unroll.userNames, List.filter_cons,
          isNotLow_qr, isNotLow_qo, isNotLow_i, Bool.not_false, ↓reduceIte]
        change (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
          (`i, .integer iter.val) :: Unroll.userNames (k1PhaseNames ph ++ k1ProdBaseNames r.val t.val) =
          (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
          (`i, .integer iter.val) :: Unroll.userNames (k1PutNames (2 * j.val + 1) (some v) ph (k1ProdBaseNames r.val t.val))
        rw [hU, hUcur']
      · simp only [Unroll.loweringNames, List.filter_cons,
          isNotLow_qr, isNotLow_qo, isNotLow_i]
        change (Unroll.loweringNames (k1PhaseNames ph ++ k1ProdBaseNames r.val t.val)).all
          (fun p => Unroll.isNonRegion p.2) = Bool.true
        rw [hL]; exact k1PhaseNames_nonRegion ph
  obtain ⟨k, hcut, hk⟩ := hcut
  exact ⟨k, unit_stop_step rfl rfl rfl (anyNested_k1Rb rfl) (stop_k1Rb (by omega) rfl rfl rfl) hcut, hk⟩

/-- Consumer `T.put_block` load step (`k = 2 * j`, `j : Fin 4`) with symbolic `cell : MemCell`. -/
private theorem k1_cons_putLoad_step (r t : Fin 2) (iter j : Fin 4) (ph : Nat)
    (rest tail : List Statement) :
    let a := k1ArgsVal r.val 1 t.val
    let cur : Scale.Cursor :=
      { names := if j.val = 0 then k1PhaseNames ph ++ k1ConsBaseNames r.val t.val
                 else k1PutNames (2 * j.val) none ph (k1ConsBaseNames r.val t.val),
        fixed := k1Fixed, floats := none,
        todo := Unroll.unit `i iter.val (k1Rb iter.val ++ k1ConsPutStmt :: rest) :: tail,
        signals := [`signal_buf], pending := none, terminal := none }
    let src := qAddr r.val (iter.val % 2 * 8 + (4 * t.val + j.val))
    ∃ k,
      (∀ σ : DistState,
        ((Unroll.programWithPutBlock a.worker k1SignalRegion).segment (.ok cur)).run σ = some σ ∧
        ((Unroll.programWithPutBlock a.worker k1SignalRegion).segment (.ok cur)).reads σ = ∅ ∧
        ((Unroll.programWithPutBlock a.worker k1SignalRegion).segment (.ok cur)).writes σ = ∅ ∧
        (Unroll.programWithPutBlock a.worker k1SignalRegion).next (.ok cur) σ =
          .emitGroup ⟨a.threadAgent, .access .load src .plain, .noValue⟩ [] k) ∧
      (∀ cell v, PutCut.toScalar cell = some v →
        k [some cell] = .ok
          { cur with names := k1PutNames (2 * j.val + 1) (some v) ph (k1ConsBaseNames r.val t.val) }) ∧
      (∀ vs, (∀ cell, vs = [some cell] → PutCut.toScalar cell = none) → ∃ err, k vs = .error err) := by
  intro a cur src
  have hunit := unitHead_k1Rb (iter := iter.val) (site := k1ConsPutStmt) (rest := rest)
    (by omega) rfl rfl rfl
  have hlu1' : cur.names.lookup `queue_offset = none := by
    dsimp only [cur]; split
    · rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
    · simp only [k1PutNames, PutCut.bind, PutCut.stepName, List.lookup]
      rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
  have hlu2' : cur.names.lookup `queue_repeat = none := by
    dsimp only [cur]; split
    · rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
    · simp only [k1PutNames, PutCut.bind, PutCut.stepName, List.lookup]
      rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
  have hrb := run_k1Rb (ctx := a.worker) (f := cur.frame (.single default)) iter.isLt rfl rfl rfl hlu1' hlu2'
  have hcutEq := Unroll.cutInWith_unit Cursor.resolveCutWithPutBlock a.worker k1SignalRegion
    (p := cur) (f := cur.frame (.single default))
    (s := Unroll.unit `i iter.val (k1Rb iter.val ++ k1ConsPutStmt :: rest)) (ss := tail)
    rfl rfl hunit (by simp [Unroll.unitHead?.eq_def, k1ConsPutStmt]) rfl hrb
  have hclr : PutCut.clear
      ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
       (`i, .integer iter.val) :: cur.names) =
      (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
      (`i, .integer iter.val) :: (k1PhaseNames ph ++ k1ConsBaseNames r.val t.val) := by
    dsimp only [cur]; split
    · simp only [PutCut.clear, List.filter_cons, notRes_qr, notRes_qo, notRes_i, Bool.not_false, ↓reduceIte]
      exact congrArg _ (congrArg _ (congrArg _ (k1PhaseNames_clear ph _ (clear_consBase r.val t.val))))
    · simp only [k1PutNames, PutCut.bind, PutCut.clear, List.filter_cons,
        notRes_qr, notRes_qo, notRes_i, res_step, Bool.not_false, Bool.not_true, ↓reduceIte]
      exact congrArg _ (congrArg _ (congrArg _ (k1PhaseNames_clear ph _ (clear_consBase r.val t.val))))
  have hthr : SyncCut.threadsOf
      ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
       (`i, .integer iter.val) :: cur.names) = .ok 2 := by
    have h := k1PhaseNames_threadsOf ph (k1ConsBaseNames r.val t.val)
    unfold SyncCut.threadsOf at h ⊢
    have h1 : (SyncCut.threadsName == `queue_repeat) = Bool.false := by decide
    have h2 : (SyncCut.threadsName == `queue_offset) = Bool.false := by decide
    have h3 : (SyncCut.threadsName == `i) = Bool.false := by decide
    have h4 : (SyncCut.threadsName == PutCut.stepName) = Bool.false := by decide
    have hlu : ((`queue_repeat, Expr.Scalar.integer (iter.val / 2)) ::
        (`queue_offset, Expr.Scalar.integer (iter.val % 2)) ::
        (`i, Expr.Scalar.integer iter.val) :: cur.names).lookup SyncCut.threadsName =
        (k1PhaseNames ph ++ k1ConsBaseNames r.val t.val).lookup SyncCut.threadsName := by
      dsimp only [cur]; split
      · simp only [List.lookup, h1, h2, h3]
      · simp only [k1PutNames, PutCut.bind, List.lookup, h1, h2, h3, h4]
    rw [hlu]; exact h
  have hstep : PutCut.stepOf
      ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
       (`i, .integer iter.val) :: cur.names) = .ok (2 * j.val) := by
    have h1 : (PutCut.stepName == `queue_repeat) = Bool.false := by decide
    have h2 : (PutCut.stepName == `queue_offset) = Bool.false := by decide
    have h3 : (PutCut.stepName == `i) = Bool.false := by decide
    have h4 : (PutCut.stepName == PutCut.stepName) = Bool.true := by decide
    dsimp only [cur]; split
    · rename_i hj0; rw [hj0]
      have hnone : (k1PhaseNames ph ++ k1ConsBaseNames r.val t.val).lookup PutCut.stepName = none := by
        rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
      simp [PutCut.stepOf, List.lookup, h1, h2, h3, hnone]
    · simp only [PutCut.stepOf, k1PutNames, PutCut.bind, List.lookup, h1, h2, h3, h4]
      split
      · exact congrArg Except.ok (by omega)
      · rename_i hle; exact absurd (by omega : (0 : Int) ≤ ↑(2 * j.val)) hle
  have hplan := k1_cons_putBlockPlan r t iter ph rest
  have hta : a.threadAgent = .thread ⟨r.val, [1]⟩ 0 t.val := k1ArgsVal_agent r 1 t
  have hel : (PutBlockCut.elems 2 4 8 t.val)[(2 * j.val) / 2]? = some (4 * t.val + j.val) := by
    fin_cases t <;> fin_cases j <;> rfl
  have hcut : ∃ k, Unroll.cutInWithPutBlock a.worker k1SignalRegion cur (cur.frame (.single default)) =
      .ok (.emitGroup ⟨a.threadAgent, .access .load src .plain, .noValue⟩ [] k) ∧
      (∀ cell v, PutCut.toScalar cell = some v →
        k [some cell] = .ok
          { cur with names := k1PutNames (2 * j.val + 1) (some v) ph (k1ConsBaseNames r.val t.val) }) ∧
      (∀ vs, (∀ cell, vs = [some cell] → PutCut.toScalar cell = none) → ∃ err, k vs = .error err) := by
    unfold Unroll.cutInWithPutBlock
    rw [hcutEq]
    unfold Cursor.resolveCutWithPutBlock Cursor.resolvePutBlock
    simp only [k1ConsPutStmt, ScaleArgs.worker_agent, Scale.Cursor.start, Scale.Cursor.frame, Scale.Cursor.putDone, Unroll.enter, hclr]
    have hplan' := hplan
    dsimp only [Scale.Cursor.start] at hplan'
    rw [hta] at hplan' ⊢
    simp only [cur] at hplan' hthr hstep ⊢
    simp only [hthr, t.isLt, ↓reduceIte, hplan', hstep, PutBlockCut.step,
      Bind.bind, Except.bind, Pure.pure, Except.pure, hel, PutBlockCut.row_args,
      Nat.mul_mod_right, PutCut.shift, qAddr, src, Functor.map, Except.map]
    refine ⟨_, rfl, ⟨fun cell v hv => ?_, fun vs hnone => ?_⟩⟩
    swap
    · dsimp only [Function.comp]
      cases vs with
      | nil => exact ⟨_, rfl⟩
      | cons v rest =>
        cases v with
        | none => exact ⟨_, rfl⟩
        | some cell =>
          cases rest with
          | nil => simp only [PutCut.loadResult, hnone cell rfl]; exact ⟨_, rfl⟩
          | cons _ _ => exact ⟨_, rfl⟩
    dsimp only [Function.comp]
    simp only [PutCut.loadResult, hv]
    have hclr' : PutCut.clear
        ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
         (`i, .integer iter.val) ::
         (if j.val = 0 then k1PhaseNames ph ++ k1ConsBaseNames r.val t.val
          else k1PutNames (2 * j.val) none ph (k1ConsBaseNames r.val t.val))) =
        (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
        (`i, .integer iter.val) :: (k1PhaseNames ph ++ k1ConsBaseNames r.val t.val) := hclr
    have hne : (Scale.Cursor.putNext
        (Scale.Cursor.mk ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
                   (`i, .integer iter.val) ::
                   (if j.val = 0 then k1PhaseNames ph ++ k1ConsBaseNames r.val t.val
                    else k1PutNames (2 * j.val) none ph (k1ConsBaseNames r.val t.val)))
          (`i :: k1Fixed) none rest [`signal_buf] none none)
        k1ConsPutStmt (2 * j.val + 1) (some v)).names ≠
        (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
        (`i, .integer iter.val) ::
        (if j.val = 0 then k1PhaseNames ph ++ k1ConsBaseNames r.val t.val
         else k1PutNames (2 * j.val) none ph (k1ConsBaseNames r.val t.val)) := by
      intro h; simp [Scale.Cursor.putNext, PutCut.bind, PutCut.stepName] at h
    rw [exitAt_lowering rfl rfl hne]
    · simp only [Unroll.exitTo, Scale.Cursor.putNext, hclr', PutCut.bind, Unroll.loweringNames,
        Unroll.userNames, List.filter_cons, isLow_step, isLow_val, isNotLow_qr, isNotLow_qo, isNotLow_i, ↓reduceIte]
      have hL : Unroll.loweringNames (k1PhaseNames ph ++ k1ConsBaseNames r.val t.val) = k1PhaseNames ph :=
        k1PhaseNames_loweringNames ph _ (loweringNames_consBase r.val t.val)
      have hU : Unroll.userNames cur.names = k1ConsBaseNames r.val t.val := by
        dsimp only [cur]; split
        · exact k1PhaseNames_userNames ph _ (userNames_consBase r.val t.val)
        · simp only [k1PutNames, PutCut.bind, Unroll.userNames, List.filter_cons, isLow_step, Bool.not_true]
          exact k1PhaseNames_userNames ph _ (userNames_consBase r.val t.val)
      have hU' : Unroll.userNames (if j.val = 0 then k1PhaseNames ph ++ k1ConsBaseNames r.val t.val
          else k1PutNames (2 * j.val) none ph (k1ConsBaseNames r.val t.val)) = k1ConsBaseNames r.val t.val := hU
      change Except.ok (Scale.Cursor.mk
        ((PutCut.stepName, .integer (2 * j.val + 1)) :: (PutCut.valueName, v) ::
          Unroll.loweringNames (k1PhaseNames ph ++ k1ConsBaseNames r.val t.val) ++
          Unroll.userNames (if j.val = 0 then k1PhaseNames ph ++ k1ConsBaseNames r.val t.val
            else k1PutNames (2 * j.val) none ph (k1ConsBaseNames r.val t.val)))
        k1Fixed none (Unroll.unit `i iter.val (k1Rb iter.val ++ k1ConsPutStmt :: rest) :: tail)
        [`signal_buf] none none) = _
      rw [hL, hU']; rfl
    · simp only [Scale.Cursor.putNext, hclr', PutCut.bind, Unroll.userNames, List.filter_cons,
        isLow_step, isLow_val, isNotLow_qr, isNotLow_qo, isNotLow_i, Bool.not_true, Bool.not_false, ↓reduceIte]
      have hU1 : Unroll.userNames (k1PhaseNames ph ++ k1ConsBaseNames r.val t.val) = k1ConsBaseNames r.val t.val :=
        k1PhaseNames_userNames ph _ (userNames_consBase r.val t.val)
      have hU2 : Unroll.userNames (if j.val = 0 then k1PhaseNames ph ++ k1ConsBaseNames r.val t.val
          else k1PutNames (2 * j.val) none ph (k1ConsBaseNames r.val t.val)) = k1ConsBaseNames r.val t.val := by
        split
        · exact hU1
        · simp only [k1PutNames, PutCut.bind, Unroll.userNames, List.filter_cons, isLow_step, Bool.not_true]
          exact hU1
      change (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
        (`i, .integer iter.val) :: Unroll.userNames (k1PhaseNames ph ++ k1ConsBaseNames r.val t.val) =
        (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
        (`i, .integer iter.val) :: Unroll.userNames (if j.val = 0 then k1PhaseNames ph ++ k1ConsBaseNames r.val t.val
          else k1PutNames (2 * j.val) none ph (k1ConsBaseNames r.val t.val))
      rw [hU1, hU2]
    · simp only [Scale.Cursor.putNext, hclr', PutCut.bind, Unroll.loweringNames, List.filter_cons,
        isLow_step, isLow_val, isNotLow_qr, isNotLow_qo, isNotLow_i, ↓reduceIte]
      have hL : Unroll.loweringNames (k1PhaseNames ph ++ k1ConsBaseNames r.val t.val) = k1PhaseNames ph :=
        k1PhaseNames_loweringNames ph _ (loweringNames_consBase r.val t.val)
      change ((PutCut.stepName, Expr.Scalar.integer (2 * j.val + 1)) :: (PutCut.valueName, v) ::
        Unroll.loweringNames (k1PhaseNames ph ++ k1ConsBaseNames r.val t.val)).all
        (fun p => Unroll.isNonRegion p.2) = Bool.true
      rw [hL, List.all_cons, List.all_cons,
        show Unroll.isNonRegion (.integer (2 * j.val + 1)) = Bool.true from rfl,
        isNonRegion_of_toScalar hv]
      simpa using k1PhaseNames_nonRegion ph
  obtain ⟨k, hcut, hk⟩ := hcut
  exact ⟨k, unit_stop_step rfl rfl rfl (anyNested_k1Rb rfl) (stop_k1Rb (by omega) rfl rfl rfl) hcut, hk⟩

/-- Consumer `T.put_block` store step (`k = 2 * j + 1`, `j : Fin 4`) with symbolic `cell : MemCell`. -/
private theorem k1_cons_putStore_step (r t : Fin 2) (iter j : Fin 4) (ph : Nat)
    (rest tail : List Statement) (cell : MemCell) (v : Expr.Scalar) (hv : PutCut.toScalar cell = some v) :
    let a := k1ArgsVal r.val 1 t.val
    let cur : Scale.Cursor :=
      { names := k1PutNames (2 * j.val + 1) (some v) ph (k1ConsBaseNames r.val t.val),
        fixed := k1Fixed, floats := none,
        todo := Unroll.unit `i iter.val (k1Rb iter.val ++ k1ConsPutStmt :: rest) :: tail,
        signals := [`signal_buf], pending := none, terminal := none }
    let dst := outAddr r.val (iter.val * 8 + (4 * t.val + j.val))
    let nextCur : Scale.Cursor :=
      if j.val + 1 < 4 then
        { cur with names := k1PutNames (2 * j.val + 2) none ph (k1ConsBaseNames r.val t.val) }
      else
        { cur with names := k1PhaseNames ph ++ k1ConsBaseNames r.val t.val,
                   todo := Unroll.unit `i iter.val (k1Rb iter.val ++ rest) :: tail }
    ∃ k,
      (∀ σ : DistState,
        ((Unroll.programWithPutBlock a.worker k1SignalRegion).segment (.ok cur)).run σ = some σ ∧
        ((Unroll.programWithPutBlock a.worker k1SignalRegion).segment (.ok cur)).reads σ = ∅ ∧
        ((Unroll.programWithPutBlock a.worker k1SignalRegion).segment (.ok cur)).writes σ = ∅ ∧
        (Unroll.programWithPutBlock a.worker k1SignalRegion).next (.ok cur) σ =
          .emitGroup ⟨a.threadAgent, .access .store dst .plain, .store cell⟩ [] k) ∧
      ∀ vs, k vs = .ok nextCur := by
  intro a cur dst nextCur
  have hunit := unitHead_k1Rb (iter := iter.val) (site := k1ConsPutStmt) (rest := rest)
    (by omega) rfl rfl rfl
  have hlu1' : cur.names.lookup `queue_offset = none := by
    simp only [cur, k1PutNames, PutCut.bind, PutCut.stepName, PutCut.valueName, List.lookup]
    rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
  have hlu2' : cur.names.lookup `queue_repeat = none := by
    simp only [cur, k1PutNames, PutCut.bind, PutCut.stepName, PutCut.valueName, List.lookup]
    rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
  have hrb := run_k1Rb (ctx := a.worker) (f := cur.frame (.single default)) iter.isLt rfl rfl rfl hlu1' hlu2'
  have hcutEq := Unroll.cutInWith_unit Cursor.resolveCutWithPutBlock a.worker k1SignalRegion
    (p := cur) (f := cur.frame (.single default))
    (s := Unroll.unit `i iter.val (k1Rb iter.val ++ k1ConsPutStmt :: rest)) (ss := tail)
    rfl rfl hunit (by simp [Unroll.unitHead?.eq_def, k1ConsPutStmt]) rfl hrb
  have hclr : PutCut.clear
      ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
       (`i, .integer iter.val) :: cur.names) =
      (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
      (`i, .integer iter.val) :: (k1PhaseNames ph ++ k1ConsBaseNames r.val t.val) := by
    simp only [cur, k1PutNames, PutCut.bind, PutCut.clear, List.filter_cons,
      notRes_qr, notRes_qo, notRes_i, res_step, res_val, Bool.not_false, Bool.not_true, ↓reduceIte]
    exact congrArg _ (congrArg _ (congrArg _ (k1PhaseNames_clear ph _ (clear_consBase r.val t.val))))
  have hthr : SyncCut.threadsOf
      ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
       (`i, .integer iter.val) :: cur.names) = .ok 2 := by
    have h := k1PhaseNames_threadsOf ph (k1ConsBaseNames r.val t.val)
    unfold SyncCut.threadsOf at h ⊢
    simpa [cur, k1PutNames, PutCut.bind, PutCut.stepName, PutCut.valueName, SyncCut.threadsName, List.lookup] using h
  have hstep : PutCut.stepOf
      ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
       (`i, .integer iter.val) :: cur.names) = .ok (2 * j.val + 1) := by
    simp only [PutCut.stepOf, cur, k1PutNames, PutCut.bind, List.lookup,
      show (PutCut.stepName == `queue_repeat) = Bool.false from by decide,
      show (PutCut.stepName == `queue_offset) = Bool.false from by decide,
      show (PutCut.stepName == `i) = Bool.false from by decide,
      show (PutCut.stepName == PutCut.stepName) = Bool.true from by decide]
    split
    · exact congrArg Except.ok (by omega)
    · rename_i hle; exact absurd (by omega : (0 : Int) ≤ ↑(2 * j.val + 1)) hle
  have hval : ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
      (`i, .integer iter.val) :: cur.names).lookup PutCut.valueName = some v := by
    simp only [cur, k1PutNames, PutCut.bind, List.lookup,
      show (PutCut.valueName == `queue_repeat) = Bool.false from by decide,
      show (PutCut.valueName == `queue_offset) = Bool.false from by decide,
      show (PutCut.valueName == `i) = Bool.false from by decide,
      show (PutCut.valueName == PutCut.stepName) = Bool.false from by decide,
      show (PutCut.valueName == PutCut.valueName) = Bool.true from by decide]
  have hplan := k1_cons_putBlockPlan r t iter ph rest
  have hta : a.threadAgent = .thread ⟨r.val, [1]⟩ 0 t.val := k1ArgsVal_agent r 1 t
  have hel : (PutBlockCut.elems 2 4 8 t.val)[(2 * j.val + 1) / 2]? = some (4 * t.val + j.val) := by
    fin_cases t <;> fin_cases j <;> rfl
  have hodd : (2 * j.val + 1) % 2 ≠ 0 := by omega
  have hof : PutCut.ofScalar v = some cell := PutCut.ofScalar_toScalar hv
  have hcut : ∃ k, Unroll.cutInWithPutBlock a.worker k1SignalRegion cur (cur.frame (.single default)) =
      .ok (.emitGroup ⟨a.threadAgent, .access .store dst .plain, .store cell⟩ [] k) ∧
      ∀ vs, k vs = .ok nextCur := by
    unfold Unroll.cutInWithPutBlock
    rw [hcutEq]
    unfold Cursor.resolveCutWithPutBlock Cursor.resolvePutBlock
    simp only [k1ConsPutStmt, ScaleArgs.worker_agent, Scale.Cursor.start, Scale.Cursor.frame, Scale.Cursor.putDone, Unroll.enter, hclr]
    have hplan' := hplan
    dsimp only [Scale.Cursor.start] at hplan'
    rw [hta] at hplan' ⊢
    simp only [cur] at hplan' hthr hstep hval ⊢
    simp only [hthr, t.isLt, ↓reduceIte, hplan', hstep, hval, PutBlockCut.step,
      Bind.bind, Except.bind, Pure.pure, Except.pure, hel, PutBlockCut.row_args,
      hodd, hof, PutCut.shift, outAddr, dst, Functor.map, Except.map]
    refine ⟨_, rfl, fun vs => ?_⟩
    have hlen : (PutBlockCut.elems 2 4 8 t.val).length = 4 := by fin_cases t <;> rfl
    have hdiv : (2 * j.val + 1) / 2 = j.val := by omega
    have hL : Unroll.loweringNames (k1PhaseNames ph ++ k1ConsBaseNames r.val t.val) = k1PhaseNames ph :=
      k1PhaseNames_loweringNames ph _ (loweringNames_consBase r.val t.val)
    have hU : Unroll.userNames (k1PhaseNames ph ++ k1ConsBaseNames r.val t.val) = k1ConsBaseNames r.val t.val :=
      k1PhaseNames_userNames ph _ (userNames_consBase r.val t.val)
    have hUcur : Unroll.userNames cur.names = k1ConsBaseNames r.val t.val := by
      simp only [cur, k1PutNames, PutCut.bind, Unroll.userNames, List.filter_cons,
        isLow_step, isLow_val, Bool.not_true]; exact hU
    have hclr' : PutCut.clear
        ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
         (`i, .integer iter.val) :: k1PutNames (2 * j.val + 1) (some v) ph (k1ConsBaseNames r.val t.val)) =
        (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
        (`i, .integer iter.val) :: (k1PhaseNames ph ++ k1ConsBaseNames r.val t.val) := hclr
    have hUcur' : Unroll.userNames (k1PutNames (2 * j.val + 1) (some v) ph (k1ConsBaseNames r.val t.val)) =
        k1ConsBaseNames r.val t.val := hUcur
    simp only [hlen, hdiv]
    split
    · rename_i hlt
      dsimp only [Function.comp]
      rw [exitAt_lowering rfl rfl (fun h => by simp [Scale.Cursor.putNext, PutCut.bind, PutCut.stepName] at h)]
      · simp only [nextCur, hlt, ↓reduceIte, Unroll.exitTo, Scale.Cursor.putNext, hclr', PutCut.bind,
          Unroll.loweringNames, Unroll.userNames, List.filter_cons,
          isLow_step, isNotLow_qr, isNotLow_qo, isNotLow_i, ↓reduceIte]
        change Except.ok (Scale.Cursor.mk
          ((PutCut.stepName, .integer (2 * j.val + 2)) ::
            Unroll.loweringNames (k1PhaseNames ph ++ k1ConsBaseNames r.val t.val) ++
            Unroll.userNames (k1PutNames (2 * j.val + 1) (some v) ph (k1ConsBaseNames r.val t.val)))
          k1Fixed none (Unroll.unit `i iter.val (k1Rb iter.val ++ k1ConsPutStmt :: rest) :: tail)
          [`signal_buf] none none) = _
        rw [hL, hUcur']
        simp only [k1PutNames, PutCut.bind]
        exact congrArg (fun z => Except.ok (Scale.Cursor.mk
          ((PutCut.stepName, .integer z) :: k1PhaseNames ph ++ k1ConsBaseNames r.val t.val)
          k1Fixed none (Unroll.unit `i iter.val (k1Rb iter.val ++ k1ConsPutStmt :: rest) :: tail)
          [`signal_buf] none none)) (by omega)
      · simp only [Scale.Cursor.putNext, hclr', PutCut.bind, Unroll.userNames, List.filter_cons,
          isLow_step, isNotLow_qr, isNotLow_qo, isNotLow_i, Bool.not_true, Bool.not_false, ↓reduceIte]
        change (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
          (`i, .integer iter.val) :: Unroll.userNames (k1PhaseNames ph ++ k1ConsBaseNames r.val t.val) =
          (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
          (`i, .integer iter.val) :: Unroll.userNames (k1PutNames (2 * j.val + 1) (some v) ph (k1ConsBaseNames r.val t.val))
        rw [hU, hUcur']
      · simp only [Scale.Cursor.putNext, hclr', PutCut.bind, Unroll.loweringNames, List.filter_cons,
          isLow_step, isNotLow_qr, isNotLow_qo, isNotLow_i, ↓reduceIte]
        change ((PutCut.stepName, Expr.Scalar.integer (2 * j.val + 2)) ::
          Unroll.loweringNames (k1PhaseNames ph ++ k1ConsBaseNames r.val t.val)).all
          (fun p => Unroll.isNonRegion p.2) = Bool.true
        rw [hL]; simpa [Unroll.isNonRegion] using k1PhaseNames_nonRegion ph
    · rename_i hnlt
      have hne : (Scale.Cursor.mk
          ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
           (`i, .integer iter.val) :: (k1PhaseNames ph ++ k1ConsBaseNames r.val t.val))
          (`i :: k1Fixed) none rest [`signal_buf] none none).names ≠
          (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
          (`i, .integer iter.val) :: k1PutNames (2 * j.val + 1) (some v) ph (k1ConsBaseNames r.val t.val) := by
        intro h
        have hlenEq := congrArg List.length h
        simp only [k1PutNames, PutCut.bind, List.length_cons, List.length_append] at hlenEq
        omega
      dsimp only [Function.comp]
      rw [exitAt_lowering rfl rfl hne]
      · simp only [nextCur, hnlt, ↓reduceIte, Unroll.exitTo,
          Unroll.loweringNames, Unroll.userNames, List.filter_cons,
          isNotLow_qr, isNotLow_qo, isNotLow_i, ↓reduceIte]
        change Except.ok (Scale.Cursor.mk
          (Unroll.loweringNames (k1PhaseNames ph ++ k1ConsBaseNames r.val t.val) ++
            Unroll.userNames (k1PutNames (2 * j.val + 1) (some v) ph (k1ConsBaseNames r.val t.val)))
          k1Fixed none (Unroll.unit `i iter.val (k1Rb iter.val ++ rest) :: tail)
          [`signal_buf] none none) = _
        rw [hL, hUcur']
      · simp only [Unroll.userNames, List.filter_cons,
          isNotLow_qr, isNotLow_qo, isNotLow_i, Bool.not_false, ↓reduceIte]
        change (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
          (`i, .integer iter.val) :: Unroll.userNames (k1PhaseNames ph ++ k1ConsBaseNames r.val t.val) =
          (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
          (`i, .integer iter.val) :: Unroll.userNames (k1PutNames (2 * j.val + 1) (some v) ph (k1ConsBaseNames r.val t.val))
        rw [hU, hUcur']
      · simp only [Unroll.loweringNames, List.filter_cons,
          isNotLow_qr, isNotLow_qo, isNotLow_i]
        change (Unroll.loweringNames (k1PhaseNames ph ++ k1ConsBaseNames r.val t.val)).all
          (fun p => Unroll.isNonRegion p.2) = Bool.true
        rw [hL]; exact k1PhaseNames_nonRegion ph
  obtain ⟨k, hcut, hk⟩ := hcut
  exact ⟨k, unit_stop_step rfl rfl rfl (anyNested_k1Rb rfl) (stop_k1Rb (by omega) rfl rfl rfl) hcut, hk⟩

/-! ### Part 2b: Initial Name Lists, `put_block` Composition, Pure Walks & Full `Follows` -/

/-- Name list immediately after the K1 prelude for a producer thread (`ph = 0`). -/
def k1ProdInitNames (r t : Nat) : List (Name × Expr.Scalar) :=
  [(`peer_rank, .integer ((r + 1) % 2)), (`tx, .integer t), (`num_ranks, .integer 2),
   (`rank, .integer r), (SyncCut.threadsName, .integer 2), (MemCut.ranksName, .integer 2),
   (`pid, .integer 0)] ++ (k1ArgsVal r 0 t).tensors

/-- Name list immediately after the K1 prelude for a consumer thread (`ph = 0`). -/
def k1ConsInitNames (r t : Nat) : List (Name × Expr.Scalar) :=
  [(`cid, .integer 0), (`tx, .integer t), (`num_ranks, .integer 2),
   (`rank, .integer r), (SyncCut.threadsName, .integer 2), (MemCut.ranksName, .integer 2),
   (`pid, .integer 1)] ++ (k1ArgsVal r 1 t).tensors

/-- Unified phase-indexed name list for producer threads: `k1ProdInitNames` at `ph = 0`,
`k1PhaseNames ph ++ k1ProdBaseNames` for `ph ≥ 1`. -/
def k1ProdNames : Nat → Nat → Nat → List (Name × Expr.Scalar)
  | 0, r, t => k1ProdInitNames r t
  | ph + 1, r, t => k1PhaseNames (ph + 1) ++ k1ProdBaseNames r t

/-- Unified phase-indexed name list for consumer threads: `k1ConsInitNames` at `ph = 0`,
`k1PhaseNames ph ++ k1ConsBaseNames` for `ph ≥ 1`. -/
def k1ConsNames : Nat → Nat → Nat → List (Name × Expr.Scalar)
  | 0, r, t => k1ConsInitNames r t
  | ph + 1, r, t => k1PhaseNames (ph + 1) ++ k1ConsBaseNames r t

private theorem k1ProdNames_userNames (ph r t : Nat) :
    Unroll.userNames (k1ProdNames ph r t) = k1ProdBaseNames r t := by
  cases ph with
  | zero =>
    simp only [k1ProdNames, k1ProdInitNames, k1ProdBaseNames, Unroll.userNames, List.cons_append,
      List.nil_append, List.filter_cons, isLow_threads, isLow_ranks, Bool.not_true,
      show isLoweringName `peer_rank = Bool.false from by decide,
      show isLoweringName `tx = Bool.false from by decide,
      show isLoweringName `num_ranks = Bool.false from by decide,
      show isLoweringName `rank = Bool.false from by decide,
      show isLoweringName `pid = Bool.false from by decide, Bool.not_false]
    exact congrArg _ (congrArg _ (congrArg _ (congrArg _ (congrArg _ rfl))))
  | succ k => exact k1PhaseNames_userNames (k + 1) _ (userNames_prodBase r t)

private theorem k1ConsNames_userNames (ph r t : Nat) :
    Unroll.userNames (k1ConsNames ph r t) = k1ConsBaseNames r t := by
  cases ph with
  | zero =>
    simp only [k1ConsNames, k1ConsInitNames, k1ConsBaseNames, Unroll.userNames, List.cons_append,
      List.nil_append, List.filter_cons, isLow_threads, isLow_ranks, Bool.not_true,
      show isLoweringName `cid = Bool.false from by decide,
      show isLoweringName `tx = Bool.false from by decide,
      show isLoweringName `num_ranks = Bool.false from by decide,
      show isLoweringName `rank = Bool.false from by decide,
      show isLoweringName `pid = Bool.false from by decide, Bool.not_false]
    exact congrArg _ (congrArg _ (congrArg _ (congrArg _ (congrArg _ rfl))))
  | succ k => exact k1PhaseNames_userNames (k + 1) _ (userNames_consBase r t)

private theorem k1ProdNames_loweringNames (ph r t : Nat) :
    Unroll.loweringNames (k1ProdNames ph r t) = k1PhaseNames ph := by
  cases ph with
  | zero =>
    simp only [k1ProdNames, k1ProdInitNames, k1PhaseNames, Unroll.loweringNames, List.cons_append,
      List.nil_append, List.filter_cons, isLow_threads, isLow_ranks,
      show isLoweringName `peer_rank = Bool.false from by decide,
      show isLoweringName `tx = Bool.false from by decide,
      show isLoweringName `num_ranks = Bool.false from by decide,
      show isLoweringName `rank = Bool.false from by decide,
      show isLoweringName `pid = Bool.false from by decide]
    rfl
  | succ k => exact k1PhaseNames_loweringNames (k + 1) _ (loweringNames_prodBase r t)

private theorem k1ConsNames_loweringNames (ph r t : Nat) :
    Unroll.loweringNames (k1ConsNames ph r t) = k1PhaseNames ph := by
  cases ph with
  | zero =>
    simp only [k1ConsNames, k1ConsInitNames, k1PhaseNames, Unroll.loweringNames, List.cons_append,
      List.nil_append, List.filter_cons, isLow_threads, isLow_ranks,
      show isLoweringName `cid = Bool.false from by decide,
      show isLoweringName `tx = Bool.false from by decide,
      show isLoweringName `num_ranks = Bool.false from by decide,
      show isLoweringName `rank = Bool.false from by decide,
      show isLoweringName `pid = Bool.false from by decide]
    rfl
  | succ k => exact k1PhaseNames_loweringNames (k + 1) _ (loweringNames_consBase r t)

private theorem k1ProdNames_threadsOf (ph r t : Nat) :
    SyncCut.threadsOf (k1ProdNames ph r t) = .ok 2 := by
  cases ph with
  | zero => rfl
  | succ k => exact k1PhaseNames_threadsOf (k + 1) _

private theorem k1ConsNames_threadsOf (ph r t : Nat) :
    SyncCut.threadsOf (k1ConsNames ph r t) = .ok 2 := by
  cases ph with
  | zero => rfl
  | succ k => exact k1PhaseNames_threadsOf (k + 1) _

private theorem k1ProdNames_phaseOf (ph r t : Nat) :
    SyncCut.phaseOf (k1ProdNames ph r t) = .ok ph := by
  cases ph with
  | zero => rfl
  | succ k => exact k1PhaseNames_phaseOf (k + 1) _ rfl

private theorem k1ConsNames_phaseOf (ph r t : Nat) :
    SyncCut.phaseOf (k1ConsNames ph r t) = .ok ph := by
  cases ph with
  | zero => rfl
  | succ k => exact k1PhaseNames_phaseOf (k + 1) _ rfl

private theorem k1ProdNames_ranksOf (ph r t : Nat) :
    MemCut.ranksOf (k1ProdNames ph r t) = .ok 2 := by
  cases ph with
  | zero => rfl
  | succ k => exact k1PhaseNames_ranksOf (k + 1) _

private theorem k1ProdNames_sourceOf (ph r t : Nat) :
    MemCut.sourceOf (k1ProdNames ph r t) = .tileScale71e7145 := by
  cases ph with
  | zero => rfl
  | succ k => exact k1PhaseNames_sourceOf (k + 1) _ rfl

private theorem k1ConsNames_sourceOf (ph r t : Nat) :
    MemCut.sourceOf (k1ConsNames ph r t) = .tileScale71e7145 := by
  cases ph with
  | zero => rfl
  | succ k => exact k1PhaseNames_sourceOf (k + 1) _ rfl

private theorem k1ProdNames_lookup_qo (ph r t : Nat) : (k1ProdNames ph r t).lookup `queue_offset = none := by
  cases ph with
  | zero => rfl
  | succ k => rw [k1ProdNames, k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl

private theorem k1ProdNames_lookup_qr (ph r t : Nat) : (k1ProdNames ph r t).lookup `queue_repeat = none := by
  cases ph with
  | zero => rfl
  | succ k => rw [k1ProdNames, k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl

private theorem k1ConsNames_lookup_qo (ph r t : Nat) : (k1ConsNames ph r t).lookup `queue_offset = none := by
  cases ph with
  | zero => rfl
  | succ k => rw [k1ConsNames, k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl

private theorem k1ConsNames_lookup_qr (ph r t : Nat) : (k1ConsNames ph r t).lookup `queue_repeat = none := by
  cases ph with
  | zero => rfl
  | succ k => rw [k1ConsNames, k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl

private theorem k1ProdNames_lookup_sig (ph r t : Nat) :
    (k1ProdNames ph r t).lookup `signal_buf =
      some (.region ⟨⟨.global r, bufReg `signal_buf, 0⟩, Expr.denseAxes [2], .int, Bool.false⟩) := by
  cases ph with
  | zero => rfl
  | succ k => rw [k1ProdNames, k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl

private theorem k1ConsNames_lookup_sig (ph r t : Nat) :
    (k1ConsNames ph r t).lookup `signal_buf =
      some (.region ⟨⟨.global r, bufReg `signal_buf, 0⟩, Expr.denseAxes [2], .int, Bool.false⟩) := by
  cases ph with
  | zero => rfl
  | succ k => rw [k1ConsNames, k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl

private theorem k1ProdNames_lookup_peer (ph r t : Nat) :
    (k1ProdNames ph r t).lookup `peer_rank = some (.integer ((r + 1) % 2)) := by
  cases ph with
  | zero => rfl
  | succ k => rw [k1ProdNames, k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl

private theorem k1ProdNames_lookup_tx (ph r t : Nat) :
    (k1ProdNames ph r t).lookup `tx = some (.integer t) := by
  cases ph with
  | zero => rfl
  | succ k => rw [k1ProdNames, k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl

private theorem k1ConsNames_lookup_tx (ph r t : Nat) :
    (k1ConsNames ph r t).lookup `tx = some (.integer t) := by
  cases ph with
  | zero => rfl
  | succ k => rw [k1ConsNames, k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl

/-- `Unroll.cutInWith` depends only on `p.terminal`, `p.todo`, and `p.signals`. -/
private theorem cutInWith_eq_of_fields {res : CutResolver} {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p q : Scale.Cursor} {f : Expr.Frame}
    (ht : p.terminal = q.terminal) (ho : p.todo = q.todo) (hs : p.signals = q.signals) :
    Unroll.cutInWith res ctx layout p f = Unroll.cutInWith res ctx layout q f := by
  cases p with | mk p1 p2 p3 p4 p5 p6 p7 =>
  cases q with | mk q1 q2 q3 q4 q5 q6 q7 =>
  dsimp only at ht ho hs; subst ht; subst ho; subst hs
  rw [Unroll.cutInWith, Unroll.cutInWith]
  cases p7 <;> cases p4 <;> rfl

/-- Recover `Unroll.cutInWithPutBlock ... = .ok (.emitGroup ...)` from a unit-stop `next` result,
allowing pure-walk transitions to reuse every already-proved step lemma directly. -/
private theorem cutInWithPutBlock_of_unit_stop_next {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {q : Scale.Cursor} {s : Statement} {ss : List Statement}
    {e : Emission} {es : List Emission} {k : List (Option MemCell) → Except String Scale.Cursor}
    (htodo : q.todo = s :: ss) (hpending : q.pending = none) (hterm : q.terminal = none)
    (hnest : Macro.anyNestedList (Scale.Cursor.site q.signals) q.code = Bool.true)
    (hstop : Unroll.stop q.signals s = Bool.true)
    (hnext : (Unroll.programWithPutBlock ctx layout).next (.ok q) (.single default) = .emitGroup e es k) :
    Unroll.cutInWithPutBlock ctx layout q (q.frame (.single default)) = .ok (.emitGroup e es k) := by
  have hres : Nested.resume q (s :: ss) = q := by
    cases q; simp only [Nested.resume]; simp only at htodo hpending hterm
    subst htodo; subst hpending; subst hterm; rfl
  cases hc : Unroll.cutInWithPutBlock ctx layout q (q.frame (.single default)) with
  | error err =>
    exfalso
    have hwalk : (Unroll.walkWithPutBlock ctx layout q).run (q.frame (.single default)) = .error err := by
      unfold Unroll.walkWithPutBlock Unroll.walkWith
      rw [if_pos hnest, hpending, htodo]
      simp only [LocalWord.writeback, Walk.seq, Walk.fx, Fx.seq, Fx.ok, Unroll.walkL]
      rw [Unroll.walkS.eq_def]
      cases s <;>
        simp only [Unroll.plain, hstop, ↓reduceIte, Walk.leaf, Fx.cond, Fx.ok,
          Bind.bind, Except.bind, Functor.map, Except.map,
          Unroll.checkWith, List.append_nil, hres, hc]
    have hfin : (Unroll.programWithPutBlock ctx layout).next (.ok q) (.single default) = Next.finish := by
      show ((Unroll.walkWithPutBlock ctx layout q).run (q.frame (.single default)) >>= _).toOption.getD Next.finish = Next.finish
      rw [hwalk]; rfl
    rw [hfin] at hnext; cases hnext
  | ok nx =>
    have hstep := unit_stop_step htodo hpending hterm hnest hstop hc (.single default)
    rw [hstep.2.2.2] at hnext
    exact congrArg Except.ok hnext

private theorem except_bind_ok {α : Type} (e : Except String α) : (e >>= Except.ok) = e := by
  cases e <;> rfl

private theorem except_bind_assoc {α β γ : Type} (e : Except String α)
    (f : α → Except String β) (g : β → Except String γ) :
    (e >>= fun x => f x >>= g) = ((e >>= f) >>= g) := by
  cases e <;> rfl

private theorem walkS_unit (ctx : Worker) (sigs : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit)
    (i : Name) (v : Nat) (B after : List Statement) (K : Walk) :
    Unroll.walkS ctx sigs chk (Unroll.unit i v B) after K =
      Unroll.plain ctx sigs chk (Unroll.unit i v B) after K
        (Ops.libraryAt ctx.mode ctx.support ctx.rounding)
        (Unroll.walkL ctx sigs chk B [] (.leaf (chk []) []) (Ops.libraryAt ctx.mode ctx.support ctx.rounding)) := by
  rw [Unroll.walkS.eq_def]; rfl

private theorem walkS_loop (ctx : Worker) (sigs : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit)
    (bs : List Name) (it : Name) (args : List Argument) (B after : List Statement) (K : Walk) :
    Unroll.walkS ctx sigs chk (.loop bs it args B) after K =
      Unroll.plain ctx sigs chk (.loop bs it args B) after K
        (Ops.libraryAt ctx.mode ctx.support ctx.rounding)
        (Unroll.walkL ctx sigs chk B [] (.leaf (chk []) []) (Ops.libraryAt ctx.mode ctx.support ctx.rounding)) := by
  rw [Unroll.walkS.eq_def]

mutual
private theorem dstTouchesCell_nil : ∀ v : Value, Unroll.dstTouchesCell [] v = Bool.false
  | .call n args => by
    cases args with
    | nil => simp [Unroll.dstTouchesCell]
    | cons a rest =>
      cases rest with
      | nil =>
        cases a with
        | pos v =>
          by_cases hn : n = `T.address_of
          · subst hn; rw [Unroll.dstTouchesCell]; exact dstTouchesCell_nil v
          · simp [Unroll.dstTouchesCell, hn]
        | keyword _ _ => simp [Unroll.dstTouchesCell]
      | cons _ _ => simp [Unroll.dstTouchesCell]
  | .list xs => by rw [Unroll.dstTouchesCell]; exact dstTouchesCells_nil xs
  | .tuple xs => by rw [Unroll.dstTouchesCell]; exact dstTouchesCells_nil xs
  | .ident _ | .index _ _ | .integer _ | .decimal _ | .boolean _ | .string _
  | .neg _ | .not _ | .binary _ _ _ | .conditional _ _ _ | .layoutMap _ _ | .layout _ _ _ => by
    simp [Unroll.dstTouchesCell]
termination_by v => sizeOf v
decreasing_by all_goals decreasing_tactic

private theorem dstTouchesCells_nil : ∀ xs : List Value, Unroll.dstTouchesCells [] xs = Bool.false
  | [] => by simp [Unroll.dstTouchesCells]
  | x :: xs => by rw [Unroll.dstTouchesCells, dstTouchesCell_nil x, dstTouchesCells_nil xs]; rfl
termination_by xs => sizeOf xs
decreasing_by all_goals decreasing_tactic
end

private theorem keywordTouchesCell_nil (args : List Argument) : keywordTouchesCell [] args = Bool.false := by
  induction args with
  | nil => rfl
  | cons a rest ih =>
    cases a <;> simp [keywordTouchesCell, dstTouchesCell_nil] at ih ⊢ <;> exact ih

private theorem invokeWritesCell_nil (c : Name) (args : List Argument) : invokeWritesCell [] c args = Bool.false := by
  have hany : ∀ l : List Argument, (l.any fun a => Unroll.dstTouchesCell [] (argVal a)) = Bool.false := by
    intro l; induction l with
    | nil => rfl
    | cons a rest ih => simp [dstTouchesCell_nil]
  unfold invokeWritesCell
  split
  all_goals
    first
    | exact hany args
    | (cases args with
       | nil => simp [keywordTouchesCell_nil]
       | cons a rest =>
         cases rest with
         | nil => simp [dstTouchesCell_nil, keywordTouchesCell_nil]
         | cons b rest' => simp [dstTouchesCell_nil, keywordTouchesCell_nil])

mutual
private theorem valueWritesCell_nil : ∀ v : Value, Unroll.valueWritesCell [] v = Bool.false
  | .call c args => by rw [Unroll.valueWritesCell, invokeWritesCell_nil, argsWriteCell_nil]; rfl
  | .index _ cs => by rw [Unroll.valueWritesCell]; exact indicesWriteCell_nil cs
  | .list xs | .tuple xs => by rw [Unroll.valueWritesCell]; exact valuesWriteCell_nil xs
  | .neg x | .not x => by rw [Unroll.valueWritesCell]; exact valueWritesCell_nil x
  | .binary _ x y => by rw [Unroll.valueWritesCell, valueWritesCell_nil x, valueWritesCell_nil y]; rfl
  | .conditional a b c => by
    rw [Unroll.valueWritesCell, valueWritesCell_nil a, valueWritesCell_nil b, valueWritesCell_nil c]; rfl
  | .integer _ | .decimal _ | .boolean _ | .string _ | .ident _ | .layoutMap _ _ | .layout _ _ _ => by
    simp [Unroll.valueWritesCell]
termination_by v => sizeOf v
decreasing_by all_goals decreasing_tactic

private theorem valuesWriteCell_nil : ∀ xs : List Value, Unroll.valuesWriteCell [] xs = Bool.false
  | [] => by simp [Unroll.valuesWriteCell]
  | x :: xs => by rw [Unroll.valuesWriteCell, valueWritesCell_nil x, valuesWriteCell_nil xs]; rfl
termination_by xs => sizeOf xs
decreasing_by all_goals decreasing_tactic

private theorem argsWriteCell_nil : ∀ xs : List Argument, Unroll.argsWriteCell [] xs = Bool.false
  | [] => by simp [Unroll.argsWriteCell]
  | .pos x :: xs | .keyword _ x :: xs => by rw [Unroll.argsWriteCell, valueWritesCell_nil x, argsWriteCell_nil xs]; rfl
termination_by xs => sizeOf xs
decreasing_by all_goals decreasing_tactic

private theorem indicesWriteCell_nil : ∀ is : List Index, Unroll.indicesWriteCell [] is = Bool.false
  | [] => by simp [Unroll.indicesWriteCell]
  | .atIndex v :: is => by rw [Unroll.indicesWriteCell, valueWritesCell_nil v, indicesWriteCell_nil is]; rfl
  | .slice a b :: is => by
    cases a with
    | none =>
      cases b with
      | none => rw [Unroll.indicesWriteCell]; exact indicesWriteCell_nil is
      | some y => rw [Unroll.indicesWriteCell, valueWritesCell_nil y, indicesWriteCell_nil is]; rfl
    | some x =>
      cases b with
      | none => rw [Unroll.indicesWriteCell, valueWritesCell_nil x, indicesWriteCell_nil is]; rfl
      | some y => rw [Unroll.indicesWriteCell, valueWritesCell_nil x, valueWritesCell_nil y, indicesWriteCell_nil is]; rfl
termination_by is => sizeOf is
decreasing_by all_goals decreasing_tactic
end

mutual
private theorem writesCellS_nil : ∀ s : Statement, Unroll.writesCellS [] s = Bool.false
  | .assign (.variable _) v => by simp [Unroll.writesCellS, valueWritesCell_nil]
  | .assign (.index _ cs) v => by simp [Unroll.writesCellS, indicesWriteCell_nil, valueWritesCell_nil]
  | .assign (.unpack ns) v => by simp [Unroll.writesCellS, valueWritesCell_nil]
  | .update (.variable _) _ v => by simp [Unroll.writesCellS, valueWritesCell_nil]
  | .update (.index _ cs) _ v => by simp [Unroll.writesCellS, indicesWriteCell_nil, valueWritesCell_nil]
  | .update (.unpack ns) _ v => by simp [Unroll.writesCellS, valueWritesCell_nil]
  | .annotate _ s d => by simp [Unroll.writesCellS, valueWritesCell_nil]
  | .invoke c args => by simp [Unroll.writesCellS, invokeWritesCell_nil, argsWriteCell_nil]
  | .ret v => by simp [Unroll.writesCellS, valueWritesCell_nil]
  | .branch c y n => by simp [Unroll.writesCellS, valueWritesCell_nil, writesCellL_nil y, writesCellL_nil n]
  | .loop _ _ args body => by simp [Unroll.writesCellS, argsWriteCell_nil, writesCellL_nil body]
  | .kernel grid _ body => by simp [Unroll.writesCellS, argsWriteCell_nil, writesCellL_nil body]
  | .role n body => by simp [Unroll.writesCellS, valueWritesCell_nil, writesCellL_nil body]
  | .whileLoop c body => by simp [Unroll.writesCellS, valueWritesCell_nil, writesCellL_nil body]
  | .assertStatic c _ => by simp [Unroll.writesCellS, valueWritesCell_nil]
  | .breakLoop | .continueLoop => rfl

private theorem writesCellL_nil : ∀ ss : List Statement, Unroll.writesCellL [] ss = Bool.false
  | [] => rfl
  | s :: ss => by simp [Unroll.writesCellL, writesCellS_nil s, writesCellL_nil ss]
end

private theorem sync_threads_isSync : Elab.isSyncCall (.invoke `T.sync_threads []) = Bool.true := by decide

private theorem tx_eq0_not_sig :
    (Params.valueRefs (.binary .eq (.ident `tx) (.integer 0))).any [`signal_buf].contains = Bool.false := by decide

private theorem pid_lt1_not_sig :
    (Params.valueRefs (.binary .lt (.ident `pid) (.integer 1))).any [`signal_buf].contains = Bool.false := by decide

private theorem site_prodWait (wScope wSem : String) :
    Scale.Cursor.site [`signal_buf] (k1ProdWaitStmt wScope wSem) = Bool.true := by
  simp [Scale.Cursor.site, k1ProdWaitStmt]

private theorem site_consWait (wScope wSem : String) :
    Scale.Cursor.site [`signal_buf] (k1ConsWaitStmt wScope wSem) = Bool.true := by
  simp [Scale.Cursor.site, k1ConsWaitStmt]

private theorem site_sync :
    Scale.Cursor.site [`signal_buf] k1SyncStmt = Bool.true := by
  simp [Scale.Cursor.site, k1SyncStmt, sync_threads_isSync]

private theorem site_prodSt (sScope : String) :
    Scale.Cursor.site [`signal_buf] (k1ProdStStmt sScope) = Bool.true := by
  simp [Scale.Cursor.site, k1ProdStStmt]

private theorem site_consSt (sScope : String) :
    Scale.Cursor.site [`signal_buf] (k1ConsStStmt sScope) = Bool.true := by
  simp [Scale.Cursor.site, k1ConsStStmt]

private theorem rebinds_prodWait (wScope wSem : String) :
    Macro.rebinds (k1ProdWaitStmt wScope wSem) = [] := rfl
private theorem rebinds_consWait (wScope wSem : String) :
    Macro.rebinds (k1ConsWaitStmt wScope wSem) = [] := rfl
private theorem rebinds_sync : Macro.rebinds k1SyncStmt = [] := rfl
private theorem rebinds_prodSt (sScope : String) :
    Macro.rebinds (k1ProdStStmt sScope) = [] := rfl
private theorem rebinds_consSt (sScope : String) :
    Macro.rebinds (k1ConsStStmt sScope) = [] := rfl

private theorem walkS_invoke_stop {ctx : Worker} {sigs : List Name}
    {chk : List Statement → Expr.Frame → Except String Unit}
    {c : Name} {args : List Argument} {after : List Statement} {K : Walk}
    (h : Unroll.stop sigs (.invoke c args) = Bool.true) :
    Unroll.walkS ctx sigs chk (.invoke c args) after K =
      Walk.leaf (chk (.invoke c args :: after)) (.invoke c args :: after) := by
  rw [Unroll.walkS.eq_def]; simp only [Unroll.plain, h, ↓reduceIte]

private theorem walkS_assign_run (ctx : Worker) (sigs : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit)
    (x : Name) (v : Value) (after : List Statement) (K : Walk) (f : Expr.Frame)
    (hstop : Unroll.stop sigs (.assign (.variable x) v) = Bool.false) :
    (Unroll.walkS ctx sigs chk (.assign (.variable x) v) after K).run f =
      (stmtFx ctx (.assign (.variable x) v)).run f >>= K.run := by
  rw [Unroll.walkS.eq_def]
  simp only [Unroll.plain, hstop, Unroll.dynamicCells?, Macro.anyNested,
    Bool.false_eq_true, ↓reduceIte, Walk.seq, Walk.fx]

private theorem enter_frame_eta (h : Expr.Frame) (i : Name) (v : Nat) :
    ({ h with memory := (Unroll.enter h i v).memory } : Expr.Frame) = h := rfl

private theorem enter_mem (h : Expr.Frame) (i : Name) (v : Nat) :
    (Unroll.enter h i v).memory = h.memory := rfl

private theorem walkS_branch_run (ctx : Worker) (sigs : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit)
    (cond : Value) (yes no after : List Statement) (K : Walk) (f : Expr.Frame)
    (hstop : Unroll.stop sigs (.branch cond yes no) = Bool.false)
    (hnest : (Macro.anyNestedList (Unroll.stop sigs) yes || Macro.anyNestedList (Unroll.stop sigs) no) = Bool.true) :
    (Unroll.walkS ctx sigs chk (.branch cond yes no) after K).run f =
      (Expr.eval f cond >>= fun
        | .boolean Bool.true => (Unroll.walkL ctx sigs chk yes after K).run f
        | .boolean Bool.false => (Unroll.walkL ctx sigs chk no after K).run f
        | _ => .error "expected a boolean condition") := by
  rw [Unroll.walkS.eq_def]
  simp only [hstop, hnest, Bool.false_eq_true, ↓reduceIte, Walk.cond, Walk.fail]
  cases Expr.eval f cond with
  | error e => rfl
  | ok v => cases v with
    | boolean b => cases b <;> rfl
    | _ => rfl

private theorem unitHead_invoke_none (n : Name) (args : List Argument) :
    Unroll.unitHead? [`signal_buf] (.invoke n args) = none := by
  rw [Unroll.unitHead?.eq_def]

private theorem stop_unit_k1Rb (v : Nat) :
    Unroll.stop [`signal_buf] (Unroll.unit `i v (k1Rb v)) = Bool.false := by
  unfold Unroll.stop; rw [Unroll.unitHead?.eq_def]
  simp [Scale.Cursor.site, Unroll.unit, k1Rb, Unroll.replayable, Unroll.replayValue, List.dropWhile]

private theorem stop_k1Rb_list (v : Nat) :
    Macro.anyNestedList (Unroll.stop [`signal_buf]) (k1Rb v) = Bool.false := by
  simp [Macro.anyNestedList, Macro.anyNested, k1Rb, Unroll.stop, Scale.Cursor.site, Unroll.unitHead?.eq_def]

private theorem anyNested_unit_k1Rb (v : Nat) :
    Macro.anyNested (Unroll.stop [`signal_buf]) (Unroll.unit `i v (k1Rb v)) = Bool.false := by
  unfold Unroll.unit
  rw [Macro.anyNested.eq_def]
  simp only [show Unroll.stop [`signal_buf]
      (.loop [`i] `T.serial [.pos (.integer v), .pos (.integer (v + 1))] (k1Rb v)) = Bool.false from stop_unit_k1Rb v,
    Bool.false_or]
  exact stop_k1Rb_list v

private theorem stop_unit_k1Rb_branch (v : Nat) (c : Value) (y n : List Statement)
    (hc : (Params.valueRefs c).any [`signal_buf].contains = Bool.false) :
    Unroll.stop [`signal_buf] (Unroll.unit `i v (k1Rb v ++ [.branch c y n])) = Bool.false := by
  unfold Unroll.stop; rw [Unroll.unitHead?.eq_def]
  have hu : Unroll.unitHead? [`signal_buf] (.branch c y n) = none := by rw [Unroll.unitHead?.eq_def]
  simp [Scale.Cursor.site, Unroll.unit, k1Rb, Unroll.replayable, Unroll.replayValue, List.dropWhile,
    hc, hu]

private theorem stop_unit_prodBody (v : Nat) (wScope wSem sScope : String) :
    Unroll.stop [`signal_buf] (Unroll.unit `i v (k1ProdLoopBody wScope wSem sScope)) = Bool.false := by
  unfold Unroll.stop; rw [Unroll.unitHead?.eq_def]
  have hu : Unroll.unitHead? [`signal_buf]
      (.assign (.variable `queue_offset) (.binary .mod (.ident `i) (.integer 2))) = none := by
    rw [Unroll.unitHead?.eq_def]
  simp [Scale.Cursor.site, Unroll.unit, k1ProdLoopBody, Unroll.replayable, Unroll.replayValue,
    List.dropWhile, hu]

private theorem stop_unit_consBody (v : Nat) (wScope wSem sScope : String) :
    Unroll.stop [`signal_buf] (Unroll.unit `i v (k1ConsLoopBody wScope wSem sScope)) = Bool.false := by
  unfold Unroll.stop; rw [Unroll.unitHead?.eq_def]
  have hu : Unroll.unitHead? [`signal_buf]
      (.assign (.variable `queue_offset) (.binary .mod (.ident `i) (.integer 2))) = none := by
    rw [Unroll.unitHead?.eq_def]
  simp [Scale.Cursor.site, Unroll.unit, k1ConsLoopBody, Unroll.replayable, Unroll.replayValue,
    List.dropWhile, hu]

private theorem stop_loop_serial (vName : Name) (B : List Statement) :
    Unroll.stop [`signal_buf] (.loop [`i] `T.serial [.pos (.ident vName), .pos (.integer 4), .pos (.integer 1)] B) = Bool.false := by
  unfold Unroll.stop; rw [Unroll.unitHead?.eq_def]; rfl

private theorem anyNested_of_pred {p : Statement → Bool} {s : Statement} (h : p s = Bool.true) :
    Macro.anyNested p s = Bool.true := by
  cases s <;> simp [Macro.anyNested, h]

private theorem pureStmt_of_site {s : Statement} (h : Scale.Cursor.site [`signal_buf] s = Bool.true) :
    pureStmt [`signal_buf] s = Bool.true := by
  rw [pureStmt.eq_def]; simp [h]

/-- Flat finish when `cur.todo = [Unroll.unit `i iter (k1Rb iter)]` (no sites anywhere in `todo`). -/
private theorem flat_unit_finish {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Scale.Cursor} {iter : Nat}
    (halloc : ctx.allocs = [])
    (hiter : iter < 4)
    (htodo : p.todo = [Unroll.unit `i iter (k1Rb iter)])
    (hfix : p.fixed = k1Fixed)
    (hpending : p.pending = none)
    (hterm : p.terminal = none)
    (hsig : p.signals = [`signal_buf])
    (hlu1 : p.names.lookup `queue_offset = none)
    (hlu2 : p.names.lookup `queue_repeat = none) :
    ∀ σ : DistState,
      ((Unroll.programWithPutBlock ctx layout).segment (.ok p)).run σ = some σ ∧
      ((Unroll.programWithPutBlock ctx layout).segment (.ok p)).reads σ = ∅ ∧
      ((Unroll.programWithPutBlock ctx layout).segment (.ok p)).writes σ = ∅ ∧
      (Unroll.programWithPutBlock ctx layout).next (.ok p) σ = .finish := by
  have hsite : Scale.Cursor.site [`signal_buf] (Unroll.unit `i iter (k1Rb iter)) = Bool.false := rfl
  have hcode : p.code = [Unroll.unit `i iter (k1Rb iter)] := by
    simp [Scale.Cursor.code, htodo, hsig, hsite]
  have hnest : Macro.anyNestedList (Scale.Cursor.site p.signals) p.code = Bool.false := by
    rw [hsig, hcode]; rfl
  have hstopNest : Macro.anyNestedList (Unroll.stop p.signals) [Unroll.unit `i iter (k1Rb iter)] = Bool.false := by
    rw [hsig]; simp [Macro.anyNestedList, anyNested_unit_k1Rb]
  have hlf : (Statement.loop [`i] `T.serial [.pos (.integer iter), .pos (.integer (iter + 1))] (k1Rb iter)).loopForm =
      .ok ⟨.serial, [⟨`i, .integer iter, .integer (iter + 1), .integer 1⟩], k1Rb iter⟩ := rfl
  have hpure : pureStmts p.signals [Unroll.unit `i iter (k1Rb iter)] = Bool.true := by
    rw [hsig]
    simp only [pureStmts, Bool.and_true]
    rw [pureStmt.eq_def]
    simp only [Scale.Cursor.site, Unroll.unit, Bool.false_eq_true, ↓reduceIte]
    rw [hlf]; simp [pureVal, pureStmts, pureStmt, Scale.Cursor.site, k1Rb]
  have hpf : PureFx (stmtsFx ctx [Unroll.unit `i iter (k1Rb iter)]) :=
    (pureFx_stmt_and_stmts halloc).2 _ hstopNest hpure
  have hrun0 : (stmtsFx ctx [Unroll.unit `i iter (k1Rb iter)]).run (p.frame (.single default)) =
      .ok (p.frame (.single default)) := by
    have hpl : loopPlan (p.frame (.single default))
        ⟨.serial, [⟨`i, .integer iter, .integer (iter + 1), .integer 1⟩], k1Rb iter⟩ =
        .ok [[(`i, .integer iter)]] := by
      have h := Unroll.loopPlan_lit (p.frame (.single default)) `i (k1Rb iter)
        (a := iter) (b := iter + 1) (c := 1) (by omega) (by omega) (by omega) (by omega)
      have hnf : (p.frame (.single default)).fixed.contains `i = Bool.false := by
        simp [Scale.Cursor.frame, hfix, k1Fixed]
      rw [if_neg (by rw [hnf]; decide)] at h
      have hsub : (iter + 1 - iter + 1 - 1) / 1 = 1 := by omega
      rw [hsub] at h
      simpa using h
    have hrb := run_k1Rb (ctx := ctx) (f := p.frame (.single default)) hiter halloc
      (by simp [Scale.Cursor.frame, hfix, k1Fixed])
      (by simp [Scale.Cursor.frame, hfix, k1Fixed]) hlu1 hlu2
    have hstep1 : (stmtFx ctx (Unroll.unit `i iter (k1Rb iter))).run (p.frame (.single default)) =
        .ok (p.frame (.single default)) := by
      simp only [stmtFx, Unroll.unit, hlf, Fx.cond, hpl, Fx.iter, Fx.scope,
        Exec.iteration, Fx.seq, Fx.ok, Bind.bind, Except.bind, Pure.pure, Except.pure, List.map,
        List.singleton_append]
      have hrb' : (stmtsFx ctx (k1Rb iter)).run
          { memory := (p.frame (.single default)).memory,
            names := (`i, .integer iter) :: (p.frame (.single default)).names,
            fixed := `i :: (p.frame (.single default)).fixed,
            floats := (p.frame (.single default)).floats } =
          .ok { memory := (p.frame (.single default)).memory,
                names := (`queue_repeat, .integer (iter / 2)) :: (`queue_offset, .integer (iter % 2)) ::
                         (`i, .integer iter) :: (p.frame (.single default)).names,
                fixed := `i :: (p.frame (.single default)).fixed,
                floats := (p.frame (.single default)).floats } := hrb
      rw [hrb']
    simp only [stmtsFx, Fx.seq, Fx.ok, Bind.bind, Except.bind, hstep1]
  have hwalk : ∀ τ,
      (Unroll.walkWithPutBlock ctx layout p).run (p.frame τ) = .ok (p.frame τ, []) ∧
      (Unroll.walkWithPutBlock ctx layout p).reads (p.frame τ) = ∅ ∧
      (Unroll.walkWithPutBlock ctx layout p).writes (p.frame τ) = ∅ := by
    intro τ
    obtain ⟨_, _, hrun⟩ := hpf (p.frame (.single default)) τ
    obtain ⟨_, hrunτ⟩ := hrun (p.frame (.single default)) hrun0
    have hfr : ({ p.frame (.single default) with memory := τ } : Expr.Frame) = p.frame τ := rfl
    rw [hfr] at hrunτ
    have hlp : p.localPrefix = .ok [Unroll.unit `i iter (k1Rb iter)] := by
      rw [Scale.Cursor.localPrefix, hcode]
      have hnest' := hnest; rw [hcode] at hnest'
      simp [hnest']
    have hrest : p.rest = [] := by
      simp [Scale.Cursor.rest, htodo, hsig, hsite]
    unfold Unroll.walkWithPutBlock Unroll.walkWith
    rw [if_neg (by rw [hnest]; decide)]
    simp only [Nested.flatWith, Scale.Cursor.checkedEffectWith, Scale.Cursor.effect, hpending,
      LocalWord.writeback, hlp, hrest, hterm, Fx.seq, Fx.ok, Fx.cond,
      Scale.Cursor.cutAfterWith, Bind.bind, Except.bind, Functor.map, Except.map, Set.empty_union]
    rw [hrunτ, (hpf (p.frame τ) τ).1, (hpf (p.frame τ) τ).2.1]
    simp
  intro σ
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

/-- Producer `T.put_block` 8-step (`j = 0, 1, 2, 3` load+store) `Follows` composition. -/
private theorem k1_prod_put_follows (r t : Fin 2) (iter : Fin 4) (ph : Nat)
    (rest tail : List Statement) (acts : List K1Act)
    (hcont : Follows (Unroll.programWithPutBlock (k1ArgsVal r.val 0 t.val).worker k1SignalRegion)
      (.thread ⟨r.val, [0]⟩ 0 t.val)
      (.ok { names := k1PhaseNames ph ++ k1ProdBaseNames r.val t.val, fixed := k1Fixed, floats := none,
             todo := Unroll.unit `i iter.val (k1Rb iter.val ++ rest) :: tail,
             signals := [`signal_buf], pending := none, terminal := none })
      acts none) :
    Follows (Unroll.programWithPutBlock (k1ArgsVal r.val 0 t.val).worker k1SignalRegion)
      (.thread ⟨r.val, [0]⟩ 0 t.val)
      (.ok { names := k1PhaseNames ph ++ k1ProdBaseNames r.val t.val, fixed := k1Fixed, floats := none,
             todo := Unroll.unit `i iter.val (k1Rb iter.val ++ k1ProdPutStmt :: rest) :: tail,
             signals := [`signal_buf], pending := none, terminal := none })
      (k1ProdPutActs r.val t.val iter.val ++ acts) none := by
  have hstep : ∀ (j : Fin 4) (tailActs : List K1Act),
      Follows (Unroll.programWithPutBlock (k1ArgsVal r.val 0 t.val).worker k1SignalRegion)
        (.thread ⟨r.val, [0]⟩ 0 t.val)
        (.ok (if j.val + 1 < 4 then
                { names := k1PutNames (2 * j.val + 2) none ph (k1ProdBaseNames r.val t.val),
                  fixed := k1Fixed, floats := none,
                  todo := Unroll.unit `i iter.val (k1Rb iter.val ++ k1ProdPutStmt :: rest) :: tail,
                  signals := [`signal_buf], pending := none, terminal := none }
              else
                { names := k1PhaseNames ph ++ k1ProdBaseNames r.val t.val,
                  fixed := k1Fixed, floats := none,
                  todo := Unroll.unit `i iter.val (k1Rb iter.val ++ rest) :: tail,
                  signals := [`signal_buf], pending := none, terminal := none }))
        tailActs none →
      Follows (Unroll.programWithPutBlock (k1ArgsVal r.val 0 t.val).worker k1SignalRegion)
        (.thread ⟨r.val, [0]⟩ 0 t.val)
        (.ok { names := if j.val = 0 then k1PhaseNames ph ++ k1ProdBaseNames r.val t.val
                        else k1PutNames (2 * j.val) none ph (k1ProdBaseNames r.val t.val),
               fixed := k1Fixed, floats := none,
               todo := Unroll.unit `i iter.val (k1Rb iter.val ++ k1ProdPutStmt :: rest) :: tail,
               signals := [`signal_buf], pending := none, terminal := none })
        (.putLoad (inAddr r.val (iter.val * 8 + 4 * t.val + j.val)) ::
         .putStore (qAddr ((r.val + 1) % 2) (iter.val % 2 * 8 + 4 * t.val + j.val)) :: tailActs) none := by
    intro j tailActs hnext
    have hta : (k1ArgsVal r.val 0 t.val).threadAgent = .thread ⟨r.val, [0]⟩ 0 t.val := k1ArgsVal_agent r 0 t
    obtain ⟨kL, hsegL, hkL, hkLNone⟩ := k1_prod_putLoad_step r t iter j ph rest tail
    refine Follows.stepLoad (by rw [Nat.add_assoc, ← hta]; exact hsegL) (fun cell hsome => ?_) hkLNone
    obtain ⟨v, hv⟩ := Option.isSome_iff_exists.mp hsome
    rw [hkL cell v hv]
    obtain ⟨kS, hsegS, hkS⟩ := k1_prod_putStore_step r t iter j ph rest tail cell v hv
    refine Follows.stepNonLoad ⟨cell, rfl, rfl, rfl⟩ (fun _ h => by cases h)
      (by rw [Nat.add_assoc, ← hta]; exact hsegS) fun vs => ?_
    rw [hkS vs]
    simpa only using hnext
  have h3 := hstep ⟨3, by omega⟩ acts (by simpa using hcont)
  have h2 := hstep ⟨2, by omega⟩ _ (by simpa using h3)
  have h1 := hstep ⟨1, by omega⟩ _ (by simpa using h2)
  have h0 := hstep ⟨0, by omega⟩ _ (by simpa using h1)
  simpa [k1ProdPutActs, List.cons_append, List.nil_append] using h0

/-- Consumer `T.put_block` 8-step (`j = 0, 1, 2, 3` load+store) `Follows` composition. -/
private theorem k1_cons_put_follows (r t : Fin 2) (iter : Fin 4) (ph : Nat)
    (rest tail : List Statement) (acts : List K1Act)
    (hcont : Follows (Unroll.programWithPutBlock (k1ArgsVal r.val 1 t.val).worker k1SignalRegion)
      (.thread ⟨r.val, [1]⟩ 0 t.val)
      (.ok { names := k1PhaseNames ph ++ k1ConsBaseNames r.val t.val, fixed := k1Fixed, floats := none,
             todo := Unroll.unit `i iter.val (k1Rb iter.val ++ rest) :: tail,
             signals := [`signal_buf], pending := none, terminal := none })
      acts none) :
    Follows (Unroll.programWithPutBlock (k1ArgsVal r.val 1 t.val).worker k1SignalRegion)
      (.thread ⟨r.val, [1]⟩ 0 t.val)
      (.ok { names := k1PhaseNames ph ++ k1ConsBaseNames r.val t.val, fixed := k1Fixed, floats := none,
             todo := Unroll.unit `i iter.val (k1Rb iter.val ++ k1ConsPutStmt :: rest) :: tail,
             signals := [`signal_buf], pending := none, terminal := none })
      (k1ConsPutActs r.val t.val iter.val ++ acts) none := by
  have hstep : ∀ (j : Fin 4) (tailActs : List K1Act),
      Follows (Unroll.programWithPutBlock (k1ArgsVal r.val 1 t.val).worker k1SignalRegion)
        (.thread ⟨r.val, [1]⟩ 0 t.val)
        (.ok (if j.val + 1 < 4 then
                { names := k1PutNames (2 * j.val + 2) none ph (k1ConsBaseNames r.val t.val),
                  fixed := k1Fixed, floats := none,
                  todo := Unroll.unit `i iter.val (k1Rb iter.val ++ k1ConsPutStmt :: rest) :: tail,
                  signals := [`signal_buf], pending := none, terminal := none }
              else
                { names := k1PhaseNames ph ++ k1ConsBaseNames r.val t.val,
                  fixed := k1Fixed, floats := none,
                  todo := Unroll.unit `i iter.val (k1Rb iter.val ++ rest) :: tail,
                  signals := [`signal_buf], pending := none, terminal := none }))
        tailActs none →
      Follows (Unroll.programWithPutBlock (k1ArgsVal r.val 1 t.val).worker k1SignalRegion)
        (.thread ⟨r.val, [1]⟩ 0 t.val)
        (.ok { names := if j.val = 0 then k1PhaseNames ph ++ k1ConsBaseNames r.val t.val
                        else k1PutNames (2 * j.val) none ph (k1ConsBaseNames r.val t.val),
               fixed := k1Fixed, floats := none,
               todo := Unroll.unit `i iter.val (k1Rb iter.val ++ k1ConsPutStmt :: rest) :: tail,
               signals := [`signal_buf], pending := none, terminal := none })
        (.putLoad (qAddr r.val (iter.val % 2 * 8 + 4 * t.val + j.val)) ::
         .putStore (outAddr r.val (iter.val * 8 + 4 * t.val + j.val)) :: tailActs) none := by
    intro j tailActs hnext
    have hta : (k1ArgsVal r.val 1 t.val).threadAgent = .thread ⟨r.val, [1]⟩ 0 t.val := k1ArgsVal_agent r 1 t
    obtain ⟨kL, hsegL, hkL, hkLNone⟩ := k1_cons_putLoad_step r t iter j ph rest tail
    refine Follows.stepLoad (by rw [Nat.add_assoc, ← hta]; exact hsegL) (fun cell hsome => ?_) hkLNone
    obtain ⟨v, hv⟩ := Option.isSome_iff_exists.mp hsome
    rw [hkL cell v hv]
    obtain ⟨kS, hsegS, hkS⟩ := k1_cons_putStore_step r t iter j ph rest tail cell v hv
    refine Follows.stepNonLoad ⟨cell, rfl, rfl, rfl⟩ (fun _ h => by cases h)
      (by rw [Nat.add_assoc, ← hta]; exact hsegS) fun vs => ?_
    rw [hkS vs]
    simpa only using hnext
  have h3 := hstep ⟨3, by omega⟩ acts (by simpa using hcont)
  have h2 := hstep ⟨2, by omega⟩ _ (by simpa using h3)
  have h1 := hstep ⟨1, by omega⟩ _ (by simpa using h2)
  have h0 := hstep ⟨0, by omega⟩ _ (by simpa using h1)
  simpa [k1ConsPutActs, List.cons_append, List.nil_append] using h0

/-! ### Pure-walk evaluation helpers (`dynPlan`, `tx == 0`, `walkS`) -/

private theorem eval_nat_lt (f : Expr.Frame) (k : Nat) (hk : k < 2 ^ 31) :
    Expr.eval f (.integer k) = .ok (.integer k) := by
  rw [Expr.eval.eq_def]; dsimp only
  rw [if_pos hk]; rfl

private theorem natValues_one_lt (k : Nat) (hk : (k : Int) + 1 < 2 ^ 31) :
    Unroll.natValues `i [[(`i, .integer k)]] = some [k] := by
  unfold Unroll.natValues; dsimp only
  have h : (`i == `i && decide ((0 : Int) ≤ (k : Int)) && decide ((k : Int) + 1 < 2 ^ 31)) = Bool.true := by
    simp only [beq_self_eq_true, Bool.true_and, Bool.and_eq_true, decide_eq_true_iff]
    exact ⟨by omega, hk⟩
  rw [if_pos h]; rfl

private theorem k1_dynPlan_unit (iter : Fin 4) (B : List Statement) (f : Expr.Frame)
    (hfix : f.fixed = k1Fixed) :
    Unroll.dynPlan ⟨.serial, [⟨`i, .integer iter.val, .integer (iter.val + 1), .integer 1⟩], B⟩ `i f =
      .ok [iter.val] := by
  have hnf : f.fixed.contains `i = Bool.false := by rw [hfix]; rfl
  have h0 : Expr.eval f (.integer 0) = .ok (.integer 0) := by rw [Expr.eval.eq_def]; rfl
  have h1 : Expr.eval f (.integer 1) = .ok (.integer 1) := by rw [Expr.eval.eq_def]; rfl
  have h2 : Expr.eval f (.integer 2) = .ok (.integer 2) := by rw [Expr.eval.eq_def]; rfl
  have h3 : Expr.eval f (.integer 3) = .ok (.integer 3) := by rw [Expr.eval.eq_def]; rfl
  have h4 : Expr.eval f (.integer 4) = .ok (.integer 4) := by rw [Expr.eval.eq_def]; rfl
  rcases iter with ⟨iv, hiv⟩
  interval_cases iv
  · have hpl : loopPlan f ⟨.serial, [⟨`i, .integer 0, .integer 1, .integer 1⟩], B⟩ = .ok [[(`i, .integer 0)]] := by
      simp only [loopPlan, loopPlanWith, intBound, h0, h1, hfix, Bind.bind, Except.bind, Pure.pure, Except.pure]; rfl
    have hchk : checkNonLiteralSteps f [⟨`i, .integer 0, .integer 1, .integer 1⟩] = .ok () := rfl
    have hnv : Unroll.natValues `i [[(`i, .integer 0)]] = some [0] := rfl
    unfold Unroll.dynPlan; simp only [hpl, hchk, hnf, hnv, Bool.false_eq_true, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure]
  · have hpl : loopPlan f ⟨.serial, [⟨`i, .integer 1, .integer 2, .integer 1⟩], B⟩ = .ok [[(`i, .integer 1)]] := by
      simp only [loopPlan, loopPlanWith, intBound, h1, h2, hfix, Bind.bind, Except.bind, Pure.pure, Except.pure]; rfl
    have hchk : checkNonLiteralSteps f [⟨`i, .integer 1, .integer 2, .integer 1⟩] = .ok () := rfl
    have hnv : Unroll.natValues `i [[(`i, .integer 1)]] = some [1] := rfl
    unfold Unroll.dynPlan; simp only [hpl, hchk, hnf, hnv, Bool.false_eq_true, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure]
  · have hpl : loopPlan f ⟨.serial, [⟨`i, .integer 2, .integer 3, .integer 1⟩], B⟩ = .ok [[(`i, .integer 2)]] := by
      simp only [loopPlan, loopPlanWith, intBound, h2, h3, h1, hfix, Bind.bind, Except.bind, Pure.pure, Except.pure]; rfl
    have hchk : checkNonLiteralSteps f [⟨`i, .integer 2, .integer 3, .integer 1⟩] = .ok () := rfl
    have hnv : Unroll.natValues `i [[(`i, .integer 2)]] = some [2] := rfl
    unfold Unroll.dynPlan; simp only [hpl, hchk, hnf, hnv, Bool.false_eq_true, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure]
  · have hpl : loopPlan f ⟨.serial, [⟨`i, .integer 3, .integer 4, .integer 1⟩], B⟩ = .ok [[(`i, .integer 3)]] := by
      simp only [loopPlan, loopPlanWith, intBound, h3, h4, h1, hfix, Bind.bind, Except.bind, Pure.pure, Except.pure]; rfl
    have hchk : checkNonLiteralSteps f [⟨`i, .integer 3, .integer 4, .integer 1⟩] = .ok () := rfl
    have hnv : Unroll.natValues `i [[(`i, .integer 3)]] = some [3] := rfl
    unfold Unroll.dynPlan; simp only [hpl, hchk, hnf, hnv, Bool.false_eq_true, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure]

private theorem k1_dynPlan_range4 (vName : Name) (B : List Statement) (f : Expr.Frame)
    (hfix : f.fixed = k1Fixed) (hv : f.names.lookup vName = some (.integer 0)) :
    Unroll.dynPlan ⟨.serial, [⟨`i, .ident vName, .integer 4, .integer 1⟩], B⟩ `i f =
      .ok [0, 1, 2, 3] := by
  have hnf : f.fixed.contains `i = Bool.false := by rw [hfix]; rfl
  have hev : Expr.eval f (.ident vName) = .ok (.integer 0) := by
    rw [Expr.eval.eq_def]; simp [hv]; rfl
  have h4 : Expr.eval f (.integer 4) = .ok (.integer 4) := by rw [Expr.eval.eq_def]; rfl
  have h1 : Expr.eval f (.integer 1) = .ok (.integer 1) := by rw [Expr.eval.eq_def]; rfl
  have hpl : loopPlan f ⟨.serial, [⟨`i, .ident vName, .integer 4, .integer 1⟩], B⟩ =
      .ok [[(`i, .integer 0)], [(`i, .integer 1)], [(`i, .integer 2)], [(`i, .integer 3)]] := by
    simp only [loopPlan, loopPlanWith, intBound, hev, h4, h1, hfix,
      Bind.bind, Except.bind, Pure.pure, Except.pure]
    rfl
  have hchk : checkNonLiteralSteps f [⟨`i, .ident vName, .integer 4, .integer 1⟩] = .ok () := rfl
  have hnv : Unroll.natValues `i
      [[(`i, .integer 0)], [(`i, .integer 1)], [(`i, .integer 2)], [(`i, .integer 3)]] =
      some [0, 1, 2, 3] := rfl
  unfold Unroll.dynPlan
  simp only [hpl, hchk, hnf, hnv, Bool.false_eq_true, ↓reduceIte,
    Bind.bind, Except.bind, Pure.pure, Except.pure]

private theorem k1_eval_tx_eq0 (f : Expr.Frame) (tv : Nat) (htv : tv < 2)
    (htx : f.names.lookup `tx = some (.integer tv)) :
    Expr.eval f (.binary .eq (.ident `tx) (.integer 0)) = .ok (.boolean (decide (tv = 0))) := by
  interval_cases tv <;> simp [Expr.eval, htx, Bind.bind, Except.bind, Pure.pure, Except.pure] <;> rfl

private theorem k1_eval_mod2_div2 (ctx : Worker) (f : Expr.Frame) (iter : Fin 4)
    (_halloc : ctx.allocs = [])
    (hnf1 : f.fixed.contains `queue_offset = Bool.false)
    (hnf2 : f.fixed.contains `queue_repeat = Bool.false)
    (hlu_i : f.names.lookup `i = some (.integer iter.val))
    (hlu1 : f.names.lookup `queue_offset = none)
    (hlu2 : f.names.lookup `queue_repeat = none) :
    (stmtsFx ctx [.assign (.variable `queue_offset) (.binary .mod (.ident `i) (.integer 2)),
                  .assign (.variable `queue_repeat) (.binary .floorDiv (.ident `i) (.integer 2))]).run f =
      .ok { f with names := (`queue_repeat, .integer (iter.val / 2)) ::
                             (`queue_offset, .integer (iter.val % 2)) :: f.names } := by
  have he1 : Expr.eval f (.binary .mod (.ident `i) (.integer 2)) = .ok (.integer (iter.val % 2)) := by
    rcases iter with ⟨n, hn⟩
    interval_cases n <;> simp [Expr.eval, hlu_i, Bind.bind, Except.bind, Pure.pure, Except.pure] <;> rfl
  have hs1 : Expr.step f (.assign (.variable `queue_offset) (.binary .mod (.ident `i) (.integer 2))) =
      .ok { f with names := (`queue_offset, .integer (iter.val % 2)) :: f.names } := by
    simp only [Expr.step, he1, Bind.bind, Except.bind]
    unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.assign
    have hnf1' : ¬ (`queue_offset ∈ f.fixed) := by simpa using hnf1
    simp [hnf1', hlu1]; rfl
  have he2 : Expr.eval { f with names := (`queue_offset, .integer (iter.val % 2)) :: f.names }
      (.binary .floorDiv (.ident `i) (.integer 2)) = .ok (.integer (iter.val / 2)) := by
    have hlu_i' : ∀ v, List.lookup `i ((`queue_offset, v) :: f.names) = some (.integer iter.val) := fun v => by
      simp only [List.lookup, show (`i == `queue_offset) = Bool.false from by decide]; exact hlu_i
    rcases iter with ⟨n, hn⟩
    interval_cases n <;> simp [Expr.eval, hlu_i', Bind.bind, Except.bind, Pure.pure, Except.pure] <;> rfl
  have hs2 : Expr.step { f with names := (`queue_offset, .integer (iter.val % 2)) :: f.names }
      (.assign (.variable `queue_repeat) (.binary .floorDiv (.ident `i) (.integer 2))) =
      .ok { f with names := (`queue_repeat, .integer (iter.val / 2)) ::
                             (`queue_offset, .integer (iter.val % 2)) :: f.names } := by
    simp only [Expr.step, he2, Bind.bind, Except.bind]
    unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.assign
    have hnf2' : ¬ (`queue_repeat ∈ f.fixed) := by simpa using hnf2
    have hlu2' : ((`queue_offset, Expr.Scalar.integer (iter.val % 2)) :: f.names).lookup `queue_repeat = none := by
      simp only [List.lookup, show (`queue_repeat == `queue_offset) = Bool.false from by decide]
      exact hlu2
    simp [hnf2', hlu2']; rfl
  simp only [stmtsFx, stmtFx, stepFx, Fx.seq, Fx.ok, Bind.bind, Except.bind, hs1, hs2]

/-- `checkWith` at `[]` always succeeds when `p.terminal = none`. -/
private theorem checkWith_nil {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Scale.Cursor} {g : Expr.Frame} (hterm : p.terminal = none) :
    Unroll.checkWith Cursor.resolveCutWithPutBlock ctx layout p [] g = .ok () := by
  simp [Unroll.checkWith, Unroll.cutInWith, Nested.resume, hterm, Scale.Cursor.cutAfterWith,
    Scale.Cursor.rest, List.dropWhile, Functor.map, Except.map]

/-- If `cutInWithPutBlock` succeeds on a unit-stop cursor `q`, then `checkWith` also succeeds on the
inner `(site :: rest)` at the replayed frame `g`. -/
private theorem checkWith_of_cutIn_unit {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p q : Scale.Cursor} {g : Expr.Frame} {i : Name} {v : Nat} {Rb rest tail : List Statement}
    {site : Statement} {nx : Next (Except String Scale.Cursor)}
    (hsig_p : p.signals = [`signal_buf]) (hterm_p : p.terminal = none)
    (hsig_q : q.signals = [`signal_buf])
    (hcut : Unroll.cutInWithPutBlock ctx layout q (q.frame (.single default)) = .ok nx)
    (hunit : Unroll.unitHead? q.signals (Unroll.unit i v (Rb ++ site :: rest)) = some (i, v, Rb, site, rest))
    (hsite : Scale.Cursor.site [`signal_buf] site = Bool.true)
    (huNone : Unroll.unitHead? [`signal_buf] site = none)
    (htodo_q : q.todo = Unroll.unit i v (Rb ++ site :: rest) :: tail)
    (hterm_q : q.terminal = none)
    (hnf : (q.frame (.single default)).fixed.contains i = Bool.false)
    (hrb : (stmtsFx ctx Rb).run (Unroll.enter (q.frame (.single default)) i v) = .ok g) :
    Unroll.checkWith Cursor.resolveCutWithPutBlock ctx layout p (site :: rest) g = .ok () := by
  have hcutEq := Unroll.cutInWith_unit Cursor.resolveCutWithPutBlock ctx layout
    (p := q) (f := q.frame (.single default))
    (s := Unroll.unit i v (Rb ++ site :: rest)) (ss := tail)
    hterm_q htodo_q hunit (by rw [hsig_q]; exact huNone) hnf hrb
  unfold Unroll.cutInWithPutBlock at hcut
  rw [hcutEq, hsig_q] at hcut
  have hresOk : ∃ m, (Scale.Cursor.start g rest [`signal_buf]).resolveCutWithPutBlock site ctx.agent layout = .ok m := by
    cases h : (Scale.Cursor.start g rest [`signal_buf]).resolveCutWithPutBlock site ctx.agent layout with
    | error e => rw [h] at hcut; cases hcut
    | ok m => exact ⟨m, rfl⟩
  obtain ⟨m, hm⟩ := hresOk
  unfold Unroll.checkWith
  rw [Unroll.cutInWith]
  simp only [Nested.resume, hterm_p, hsig_p, Scale.Cursor.cutAfterWith, Scale.Cursor.rest,
    List.dropWhile, hsite, Bool.not_true, hm, Functor.map, Except.map]
  cases hq : Unroll.unitHead? p.signals site with
  | none => rfl
  | some x => rw [hsig_p, huNone] at hq; cases hq

private theorem checkWith_of_cutIn_ok {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Scale.Cursor} {r : List Statement} {g : Expr.Frame} {nx : Next (Except String Scale.Cursor)}
    (h : Unroll.cutInWithPutBlock ctx layout (Nested.resume p r) g = .ok nx) :
    Unroll.checkWith Cursor.resolveCutWithPutBlock ctx layout p r g = .ok () := by
  unfold Unroll.checkWith
  unfold Unroll.cutInWithPutBlock at h
  rw [h]; rfl

private theorem pureStmt_unit {v : Nat} {B : List Statement}
    (hB : pureStmts [`signal_buf] B = Bool.true) :
    pureStmt [`signal_buf] (Unroll.unit `i v B) = Bool.true := by
  have hlf : (Statement.loop [`i] `T.serial [.pos (.integer v), .pos (.integer (v + 1))] B).loopForm =
      .ok ⟨.serial, [⟨`i, .integer v, .integer (v + 1), .integer 1⟩], B⟩ := rfl
  rw [pureStmt.eq_def]
  simp only [Scale.Cursor.site, Unroll.unit, Bool.false_eq_true, ↓reduceIte]
  rw [hlf]; simp [pureVal, hB]

private theorem k1_unit_dynamicCells {ctx : Worker} (halloc : ctx.allocs = []) (v : Nat) {B : List Statement}
    (hnest : Macro.anyNestedList (Unroll.stop [`signal_buf]) B = Bool.true) :
    Unroll.dynamicCells? (Unroll.threadScalarCells ctx.allocs) [`signal_buf] (Unroll.unit `i v B) =
      some (⟨.serial, [⟨`i, .integer v, .integer (v + 1), .integer 1⟩], B⟩, `i, B) := by
  have hlf : (Statement.loop [`i] `T.serial [.pos (.integer v), .pos (.integer (v + 1))] B).loopForm =
      .ok ⟨.serial, [⟨`i, .integer v, .integer (v + 1), .integer 1⟩], B⟩ := rfl
  have hha : Unroll.headerAdmitted (Unroll.threadScalarCells ctx.allocs)
      ⟨.serial, [⟨`i, .integer v, .integer (v + 1), .integer 1⟩], B⟩ B = Bool.true := by
    simp [Unroll.headerAdmitted, Unroll.headerCellsVs, Unroll.headerCellsV, Exec.loopValues, halloc,
      Unroll.threadScalarCells, writesCellL_nil]
  unfold Unroll.dynamicCells? Unroll.unit
  dsimp only
  rw [hlf]; simp [hnest, hha, Unroll.constantStep]

private theorem pureStmts_units_prod (wScope wSem sScope : String) :
    ∀ vs, pureStmts [`signal_buf] (Unroll.units `i (k1ProdLoopBody wScope wSem sScope) vs) = Bool.true
  | [] => rfl
  | v :: vs => by
    have hB : pureStmts [`signal_buf] (k1ProdLoopBody wScope wSem sScope) = Bool.true := by
      simp [pureStmts, pureStmt, Scale.Cursor.site, sync_threads_isSync, pureVal,
        k1ProdLoopBody, k1ProdIfWait, k1ProdWaitStmt, k1SyncStmt, k1ProdPutStmt, k1ProdIfSt, k1ProdStStmt]
    show pureStmts [`signal_buf] (Unroll.unit `i v _ :: Unroll.units `i _ vs) = Bool.true
    rw [pureStmts.eq_def]; dsimp only
    rw [pureStmt_unit hB, pureStmts_units_prod wScope wSem sScope vs]; rfl

private theorem pureStmts_units_cons (wScope wSem sScope : String) :
    ∀ vs, pureStmts [`signal_buf] (Unroll.units `i (k1ConsLoopBody wScope wSem sScope) vs) = Bool.true
  | [] => rfl
  | v :: vs => by
    have hB : pureStmts [`signal_buf] (k1ConsLoopBody wScope wSem sScope) = Bool.true := by
      simp [pureStmts, pureStmt, Scale.Cursor.site, sync_threads_isSync, pureVal,
        k1ConsLoopBody, k1ConsIfWait, k1ConsWaitStmt, k1SyncStmt, k1ConsPutStmt, k1ConsIfSt, k1ConsStStmt]
    show pureStmts [`signal_buf] (Unroll.unit `i v _ :: Unroll.units `i _ vs) = Bool.true
    rw [pureStmts.eq_def]; dsimp only
    rw [pureStmt_unit hB, pureStmts_units_cons wScope wSem sScope vs]; rfl

/-- Pure-walk step for `t = 0` producer entering `if tx == 0: T.st(...)` after `sync2`. -/
private theorem k1_walk_to_st_prod (r : Fin 2) (iter : Fin 4) (ph : Nat)
    (sScope : String) (sm : Dist.Mode)
    (hsm : ∀ ag p, Mem.lower .tileScale71e7145 .st sScope "release" (MemCut.args ag p) =
      some (.lanes [[.access .store p sm]]))
    (tail : List Statement) (htail : pureStmts [`signal_buf] tail = Bool.true) :
    let a := k1ArgsVal r.val 0 0
    let cur : Scale.Cursor :=
      { names := k1PhaseNames ph ++ k1ProdBaseNames r.val 0, fixed := k1Fixed, floats := none,
        todo := Unroll.unit `i iter.val (k1Rb iter.val ++ [k1ProdIfSt sScope]) :: tail,
        signals := [`signal_buf], pending := none, terminal := none }
    let nextCur : Scale.Cursor :=
      { cur with todo := Unroll.unit `i iter.val (k1Rb iter.val) :: tail }
    ∃ k,
      (∀ σ : DistState,
        ((Unroll.programWithPutBlock a.worker k1SignalRegion).segment (.ok cur)).run σ = some σ ∧
        ((Unroll.programWithPutBlock a.worker k1SignalRegion).segment (.ok cur)).reads σ = ∅ ∧
        ((Unroll.programWithPutBlock a.worker k1SignalRegion).segment (.ok cur)).writes σ = ∅ ∧
        (Unroll.programWithPutBlock a.worker k1SignalRegion).next (.ok cur) σ =
          .emitGroup ⟨a.threadAgent, .access .store (sigAddr ((r.val + 1) % 2) (iter.val % 2)) sm,
            .store (.of .nat (iter.val / 2 * 2 + 1))⟩ [] k) ∧
      ∀ vs, k vs = .ok nextCur := by
  intro a cur nextCur
  obtain ⟨k, hstepSt, hk⟩ := k1_prod_st_step r iter ph sScope sm hsm tail
  let stCur : Scale.Cursor :=
    { names := cur.names, fixed := k1Fixed, floats := none,
      todo := Unroll.unit `i iter.val (k1Rb iter.val ++ [k1ProdStStmt sScope]) :: tail,
      signals := [`signal_buf], pending := none, terminal := none }
  have hcutSt : Unroll.cutInWithPutBlock a.worker k1SignalRegion stCur (stCur.frame (.single default)) =
      .ok (.emitGroup ⟨a.threadAgent, .access .store (sigAddr ((r.val + 1) % 2) (iter.val % 2)) sm,
        .store (.of .nat (iter.val / 2 * 2 + 1))⟩ [] k) :=
    cutInWithPutBlock_of_unit_stop_next rfl rfl rfl (anyNested_k1Rb rfl) (stop_k1Rb (by omega) rfl rfl rfl)
      (hstepSt (.single default)).2.2.2
  have hlu1 : cur.names.lookup `queue_offset = none := by
    rw [show cur.names = k1PhaseNames ph ++ k1ProdBaseNames r.val 0 from rfl,
      k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
  have hlu2 : cur.names.lookup `queue_repeat = none := by
    rw [show cur.names = k1PhaseNames ph ++ k1ProdBaseNames r.val 0 from rfl,
      k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
  have hrb := run_k1Rb (ctx := a.worker) (f := cur.frame (.single default)) iter.isLt rfl rfl rfl hlu1 hlu2
  have htx : ((`queue_repeat, Expr.Scalar.integer (iter.val / 2)) ::
      (`queue_offset, Expr.Scalar.integer (iter.val % 2)) ::
      (`i, Expr.Scalar.integer iter.val) :: cur.names).lookup `tx = some (.integer 0) := by
    simp only [cur, List.lookup]
    rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
  have hss := scopeStop_k1Rb (ctx := a.worker) (h := cur.frame (.single default))
    (iter := iter.val) (r := [k1ProdStStmt sScope]) iter.isLt rfl rfl rfl hlu1 hlu2
  have hnest : Macro.anyNestedList (Scale.Cursor.site cur.signals) cur.code = Bool.true := by
    simp [cur, Scale.Cursor.code, Macro.anyNestedList, Macro.anyNested, Unroll.unit, k1Rb,
      k1ProdIfSt, k1ProdStStmt, Scale.Cursor.site]
  have hpure : pureStmts cur.signals cur.todo = Bool.true := by
    have hB : pureStmts [`signal_buf] (k1Rb iter.val ++ [k1ProdIfSt sScope]) = Bool.true := by
      simp [pureStmts, pureStmt, Scale.Cursor.site, pureVal, k1Rb, k1ProdIfSt, k1ProdStStmt]
    simp [cur, pureStmts, pureStmt_unit hB, htail]
  have hchkIn : Unroll.checkWith Cursor.resolveCutWithPutBlock a.worker k1SignalRegion cur
      [k1ProdStStmt sScope]
      { Unroll.enter (cur.frame (.single default)) `i iter.val with
        names := (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
                 (`i, .integer iter.val) :: (cur.frame (.single default)).names } = .ok () :=
    checkWith_of_cutIn_unit rfl rfl rfl hcutSt (unitHead_k1Rb (by omega) rfl rfl rfl) rfl (unitHead_invoke_none _ _) rfl rfl rfl hrb
  have hcutRes : Unroll.cutInWithPutBlock a.worker k1SignalRegion
      (Nested.resume cur (Unroll.unit `i iter.val (k1Rb iter.val ++ [k1ProdStStmt sScope]) :: tail))
      (cur.frame (.single default)) =
      .ok (.emitGroup ⟨a.threadAgent, .access .store (sigAddr ((r.val + 1) % 2) (iter.val % 2)) sm,
        .store (.of .nat (iter.val / 2 * 2 + 1))⟩ [] k) :=
    (cutInWith_eq_of_fields (p := Nested.resume cur _) (q := stCur) rfl rfl rfl).trans hcutSt
  have hchkOut : Unroll.checkWith Cursor.resolveCutWithPutBlock a.worker k1SignalRegion cur
      (Unroll.unit `i iter.val (k1Rb iter.val ++ [k1ProdStStmt sScope]) :: tail)
      (cur.frame (.single default)) = .ok () := checkWith_of_cutIn_ok hcutRes
  have hdyn : Unroll.dynamicCells? (Unroll.threadScalarCells a.worker.allocs) [`signal_buf]
      (Unroll.unit `i iter.val (k1Rb iter.val ++ [k1ProdIfSt sScope])) =
      some (⟨.serial, [⟨`i, .integer iter.val, .integer (iter.val + 1), .integer 1⟩],
             k1Rb iter.val ++ [k1ProdIfSt sScope]⟩, `i, k1Rb iter.val ++ [k1ProdIfSt sScope]) :=
    k1_unit_dynamicCells rfl iter.val (by simp [Macro.anyNestedList, Macro.anyNested, Unroll.stop, Scale.Cursor.site, k1Rb, k1ProdIfSt, k1ProdStStmt])
  have hdp := k1_dynPlan_unit iter (k1Rb iter.val ++ [k1ProdIfSt sScope]) (cur.frame (.single default)) rfl
  have hstopU : Unroll.stop [`signal_buf] (Unroll.unit `i iter.val (k1Rb iter.val ++ [k1ProdIfSt sScope])) = Bool.false :=
    stop_unit_k1Rb_branch iter.val _ _ _ rfl
  have hrun0 : (Unroll.walkWithPutBlock a.worker k1SignalRegion cur).run (cur.frame (.single default)) =
      .ok (cur.frame (.single default), Unroll.unit `i iter.val (k1Rb iter.val ++ [k1ProdStStmt sScope]) :: tail) := by
    have hcurP : cur.pending = none := rfl
    have hcurT : cur.todo = Unroll.unit `i iter.val (k1Rb iter.val ++ [k1ProdIfSt sScope]) :: tail := rfl
    have hcurS : cur.signals = [`signal_buf] := rfl
    unfold Unroll.walkWithPutBlock Unroll.walkWith
    rw [if_pos hnest, hcurP, hcurT, hcurS]
    simp only [LocalWord.writeback, Walk.seq, Walk.fx, Fx.seq, Fx.ok, Unroll.walkL,
      Bind.bind, Except.bind]
    rw [walkS_unit]
    simp only [Unroll.plain, hstopU, Bool.false_eq_true, ↓reduceIte, hdyn, Walk.cond, Fx.cond,
      hdp, Unroll.dynK, Unroll.scopeW, Bind.bind, Except.bind]
    -- Walk inside `k1Rb iter.val ++ [k1ProdIfSt sScope]`
    simp only [k1Rb, List.cons_append, List.nil_append, Unroll.walkL]
    rw [Unroll.walkS.eq_def]; simp only [Unroll.plain, Unroll.stop, Scale.Cursor.site, Unroll.unitHead?.eq_def,
      Unroll.dynamicCells?, Macro.anyNested, Bool.false_or, Option.isSome, Bool.false_eq_true, ↓reduceIte, Walk.seq, Walk.fx]
    rw [Unroll.walkS.eq_def]; simp only [Unroll.plain, Unroll.stop, Scale.Cursor.site, Unroll.unitHead?.eq_def,
      Unroll.dynamicCells?, Macro.anyNested, Bool.false_or, Option.isSome, Bool.false_eq_true, ↓reduceIte, Walk.seq, Walk.fx]
    have hmnS : Macro.anyNestedList (Unroll.stop [`signal_buf]) [k1ProdStStmt sScope] = Bool.true := by
      simp [Macro.anyNestedList, Macro.anyNested, Unroll.stop, Scale.Cursor.site, k1ProdStStmt]
    rw [Unroll.walkS.eq_def]; simp only [k1ProdIfSt, Unroll.stop, Scale.Cursor.site, Unroll.unitHead?.eq_def,
      tx_eq0_not_sig, hmnS, Option.isSome, Bool.false_or, Bool.false_eq_true, Bool.true_or, ↓reduceIte, Walk.cond]
    have hrb' : ((stmtFx a.worker (.assign (.variable `queue_offset) (.integer (iter.val % 2)))).run
        (Unroll.enter (cur.frame (.single default)) `i iter.val) >>=
        (stmtFx a.worker (.assign (.variable `queue_repeat) (.integer (iter.val / 2)))).run) =
        .ok { Unroll.enter (cur.frame (.single default)) `i iter.val with
          names := (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
                   (`i, .integer iter.val) :: (cur.frame (.single default)).names } := by
      simpa [k1Rb, stmtsFx, Fx.seq, Fx.ok, except_bind_ok] using hrb
    rw [except_bind_assoc, hrb']
    simp only [Bind.bind, Except.bind]
    rw [k1_eval_tx_eq0 _ 0 (by omega) htx]
    simp only [decide_true, Unroll.walkL]
    have hstopSt : Unroll.stop [`signal_buf] (k1ProdStStmt sScope) = Bool.true := by
      simp [Unroll.stop, site_prodSt]
    rw [show k1ProdStStmt sScope = .invoke `T.st _ from rfl, walkS_invoke_stop hstopSt]
    simp only [show Statement.invoke `T.st _ = k1ProdStStmt sScope from rfl,
      Walk.leaf, Fx.cond, Fx.ok, List.append_nil, hchkIn, Bind.bind, Except.bind,
      Functor.map, Except.map, Unroll.iterCont, site_prodSt, rebinds_prodSt, List.isEmpty,
      Bool.and_true, Bool.true_or, ↓reduceIte, Walk.cond, enter_frame_eta, hss, Unroll.units,
      List.map_nil, List.nil_append, hchkOut]
    rfl
  exact ⟨k, pure_walk_step rfl rfl hpure hnest hrun0 hcutRes, hk⟩

/-- Pure-walk step for `t = 0` consumer entering `if tx == 0: T.st(...)` after `sync2`. -/
private theorem k1_walk_to_st_cons (r : Fin 2) (iter : Fin 4) (ph : Nat)
    (sScope : String) (sm : Dist.Mode)
    (hsm : ∀ ag p, Mem.lower .tileScale71e7145 .st sScope "release" (MemCut.args ag p) =
      some (.lanes [[.access .store p sm]]))
    (tail : List Statement) (htail : pureStmts [`signal_buf] tail = Bool.true) :
    let a := k1ArgsVal r.val 1 0
    let cur : Scale.Cursor :=
      { names := k1PhaseNames ph ++ k1ConsBaseNames r.val 0, fixed := k1Fixed, floats := none,
        todo := Unroll.unit `i iter.val (k1Rb iter.val ++ [k1ConsIfSt sScope]) :: tail,
        signals := [`signal_buf], pending := none, terminal := none }
    let nextCur : Scale.Cursor :=
      { cur with todo := Unroll.unit `i iter.val (k1Rb iter.val) :: tail }
    ∃ k,
      (∀ σ : DistState,
        ((Unroll.programWithPutBlock a.worker k1SignalRegion).segment (.ok cur)).run σ = some σ ∧
        ((Unroll.programWithPutBlock a.worker k1SignalRegion).segment (.ok cur)).reads σ = ∅ ∧
        ((Unroll.programWithPutBlock a.worker k1SignalRegion).segment (.ok cur)).writes σ = ∅ ∧
        (Unroll.programWithPutBlock a.worker k1SignalRegion).next (.ok cur) σ =
          .emitGroup ⟨a.threadAgent, .access .store (sigAddr r.val (iter.val % 2)) sm,
            .store (.of .nat (iter.val / 2 * 2 + 2))⟩ [] k) ∧
      ∀ vs, k vs = .ok nextCur := by
  intro a cur nextCur
  obtain ⟨k, hstepSt, hk⟩ := k1_cons_st_step r iter ph sScope sm hsm tail
  let stCur : Scale.Cursor :=
    { names := cur.names, fixed := k1Fixed, floats := none,
      todo := Unroll.unit `i iter.val (k1Rb iter.val ++ [k1ConsStStmt sScope]) :: tail,
      signals := [`signal_buf], pending := none, terminal := none }
  have hcutSt : Unroll.cutInWithPutBlock a.worker k1SignalRegion stCur (stCur.frame (.single default)) =
      .ok (.emitGroup ⟨a.threadAgent, .access .store (sigAddr r.val (iter.val % 2)) sm,
        .store (.of .nat (iter.val / 2 * 2 + 2))⟩ [] k) :=
    cutInWithPutBlock_of_unit_stop_next rfl rfl rfl (anyNested_k1Rb rfl) (stop_k1Rb (by omega) rfl rfl rfl)
      (hstepSt (.single default)).2.2.2
  have hlu1 : cur.names.lookup `queue_offset = none := by
    rw [show cur.names = k1PhaseNames ph ++ k1ConsBaseNames r.val 0 from rfl,
      k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
  have hlu2 : cur.names.lookup `queue_repeat = none := by
    rw [show cur.names = k1PhaseNames ph ++ k1ConsBaseNames r.val 0 from rfl,
      k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
  have hrb := run_k1Rb (ctx := a.worker) (f := cur.frame (.single default)) iter.isLt rfl rfl rfl hlu1 hlu2
  have htx : ((`queue_repeat, Expr.Scalar.integer (iter.val / 2)) ::
      (`queue_offset, Expr.Scalar.integer (iter.val % 2)) ::
      (`i, Expr.Scalar.integer iter.val) :: cur.names).lookup `tx = some (.integer 0) := by
    simp only [cur, List.lookup]
    rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
  have hss := scopeStop_k1Rb (ctx := a.worker) (h := cur.frame (.single default))
    (iter := iter.val) (r := [k1ConsStStmt sScope]) iter.isLt rfl rfl rfl hlu1 hlu2
  have hnest : Macro.anyNestedList (Scale.Cursor.site cur.signals) cur.code = Bool.true := by
    simp [cur, Scale.Cursor.code, Macro.anyNestedList, Macro.anyNested, Unroll.unit, k1Rb,
      k1ConsIfSt, k1ConsStStmt, Scale.Cursor.site]
  have hpure : pureStmts cur.signals cur.todo = Bool.true := by
    have hB : pureStmts [`signal_buf] (k1Rb iter.val ++ [k1ConsIfSt sScope]) = Bool.true := by
      simp [pureStmts, pureStmt, Scale.Cursor.site, pureVal, k1Rb, k1ConsIfSt, k1ConsStStmt]
    simp [cur, pureStmts, pureStmt_unit hB, htail]
  have hchkIn : Unroll.checkWith Cursor.resolveCutWithPutBlock a.worker k1SignalRegion cur
      [k1ConsStStmt sScope]
      { Unroll.enter (cur.frame (.single default)) `i iter.val with
        names := (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
                 (`i, .integer iter.val) :: (cur.frame (.single default)).names } = .ok () :=
    checkWith_of_cutIn_unit rfl rfl rfl hcutSt (unitHead_k1Rb (by omega) rfl rfl rfl) rfl (unitHead_invoke_none _ _) rfl rfl rfl hrb
  have hcutRes : Unroll.cutInWithPutBlock a.worker k1SignalRegion
      (Nested.resume cur (Unroll.unit `i iter.val (k1Rb iter.val ++ [k1ConsStStmt sScope]) :: tail))
      (cur.frame (.single default)) =
      .ok (.emitGroup ⟨a.threadAgent, .access .store (sigAddr r.val (iter.val % 2)) sm,
        .store (.of .nat (iter.val / 2 * 2 + 2))⟩ [] k) :=
    (cutInWith_eq_of_fields (p := Nested.resume cur _) (q := stCur) rfl rfl rfl).trans hcutSt
  have hchkOut : Unroll.checkWith Cursor.resolveCutWithPutBlock a.worker k1SignalRegion cur
      (Unroll.unit `i iter.val (k1Rb iter.val ++ [k1ConsStStmt sScope]) :: tail)
      (cur.frame (.single default)) = .ok () := checkWith_of_cutIn_ok hcutRes
  have hdyn : Unroll.dynamicCells? (Unroll.threadScalarCells a.worker.allocs) [`signal_buf]
      (Unroll.unit `i iter.val (k1Rb iter.val ++ [k1ConsIfSt sScope])) =
      some (⟨.serial, [⟨`i, .integer iter.val, .integer (iter.val + 1), .integer 1⟩],
             k1Rb iter.val ++ [k1ConsIfSt sScope]⟩, `i, k1Rb iter.val ++ [k1ConsIfSt sScope]) :=
    k1_unit_dynamicCells rfl iter.val (by simp [Macro.anyNestedList, Macro.anyNested, Unroll.stop, Scale.Cursor.site, k1Rb, k1ConsIfSt, k1ConsStStmt])
  have hdp := k1_dynPlan_unit iter (k1Rb iter.val ++ [k1ConsIfSt sScope]) (cur.frame (.single default)) rfl
  have hstopU : Unroll.stop [`signal_buf] (Unroll.unit `i iter.val (k1Rb iter.val ++ [k1ConsIfSt sScope])) = Bool.false :=
    stop_unit_k1Rb_branch iter.val _ _ _ rfl
  have hrun0 : (Unroll.walkWithPutBlock a.worker k1SignalRegion cur).run (cur.frame (.single default)) =
      .ok (cur.frame (.single default), Unroll.unit `i iter.val (k1Rb iter.val ++ [k1ConsStStmt sScope]) :: tail) := by
    have hcurP : cur.pending = none := rfl
    have hcurT : cur.todo = Unroll.unit `i iter.val (k1Rb iter.val ++ [k1ConsIfSt sScope]) :: tail := rfl
    have hcurS : cur.signals = [`signal_buf] := rfl
    unfold Unroll.walkWithPutBlock Unroll.walkWith
    rw [if_pos hnest, hcurP, hcurT, hcurS]
    simp only [LocalWord.writeback, Walk.seq, Walk.fx, Fx.seq, Fx.ok, Unroll.walkL,
      Bind.bind, Except.bind]
    rw [walkS_unit]
    simp only [Unroll.plain, hstopU, Bool.false_eq_true, ↓reduceIte, hdyn, Walk.cond, Fx.cond,
      hdp, Unroll.dynK, Unroll.scopeW, Bind.bind, Except.bind]
    simp only [k1Rb, List.cons_append, List.nil_append, Unroll.walkL]
    rw [Unroll.walkS.eq_def]; simp only [Unroll.plain, Unroll.stop, Scale.Cursor.site, Unroll.unitHead?.eq_def,
      Unroll.dynamicCells?, Macro.anyNested, Bool.false_or, Option.isSome, Bool.false_eq_true, ↓reduceIte, Walk.seq, Walk.fx]
    rw [Unroll.walkS.eq_def]; simp only [Unroll.plain, Unroll.stop, Scale.Cursor.site, Unroll.unitHead?.eq_def,
      Unroll.dynamicCells?, Macro.anyNested, Bool.false_or, Option.isSome, Bool.false_eq_true, ↓reduceIte, Walk.seq, Walk.fx]
    have hmnS : Macro.anyNestedList (Unroll.stop [`signal_buf]) [k1ConsStStmt sScope] = Bool.true := by
      simp [Macro.anyNestedList, Macro.anyNested, Unroll.stop, Scale.Cursor.site, k1ConsStStmt]
    rw [Unroll.walkS.eq_def]; simp only [k1ConsIfSt, Unroll.stop, Scale.Cursor.site, Unroll.unitHead?.eq_def,
      tx_eq0_not_sig, hmnS, Option.isSome, Bool.false_or, Bool.false_eq_true, Bool.true_or, ↓reduceIte, Walk.cond]
    have hrb' : ((stmtFx a.worker (.assign (.variable `queue_offset) (.integer (iter.val % 2)))).run
        (Unroll.enter (cur.frame (.single default)) `i iter.val) >>=
        (stmtFx a.worker (.assign (.variable `queue_repeat) (.integer (iter.val / 2)))).run) =
        .ok { Unroll.enter (cur.frame (.single default)) `i iter.val with
          names := (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
                   (`i, .integer iter.val) :: (cur.frame (.single default)).names } := by
      simpa [k1Rb, stmtsFx, Fx.seq, Fx.ok, except_bind_ok] using hrb
    rw [except_bind_assoc, hrb']
    simp only [Bind.bind, Except.bind]
    rw [k1_eval_tx_eq0 _ 0 (by omega) htx]
    simp only [decide_true, Unroll.walkL]
    have hstopSt : Unroll.stop [`signal_buf] (k1ConsStStmt sScope) = Bool.true := by
      simp [Unroll.stop, site_consSt]
    rw [show k1ConsStStmt sScope = .invoke `T.st _ from rfl, walkS_invoke_stop hstopSt]
    simp only [show Statement.invoke `T.st _ = k1ConsStStmt sScope from rfl,
      Walk.leaf, Fx.cond, Fx.ok, List.append_nil, hchkIn, Bind.bind, Except.bind,
      Functor.map, Except.map, Unroll.iterCont, site_consSt, rebinds_consSt, List.isEmpty,
      Bool.and_true, Bool.true_or, ↓reduceIte, Walk.cond, enter_frame_eta, hss, Unroll.units,
      List.map_nil, List.nil_append, hchkOut]
    rfl
  exact ⟨k, pure_walk_step rfl rfl hpure hnest hrun0 hcutRes, hk⟩

/-- Helper: walking a single iteration body `k1ProdLoopBody` from `Unroll.enter f `i iter` stops at
`k1ProdWaitStmt` (`t = 0`) or `k1SyncStmt` (`t = 1`). -/
private theorem k1_walk_prodBody (ctx : Worker) (chk : List Statement → Expr.Frame → Except String Unit)
    (wScope wSem sScope : String) (iter : Fin 4) (t : Fin 2) (f : Expr.Frame)
    (halloc : ctx.allocs = []) (hfix : f.fixed = k1Fixed)
    (hlu1 : f.names.lookup `queue_offset = none) (hlu2 : f.names.lookup `queue_repeat = none)
    (htx : f.names.lookup `tx = some (.integer t.val))
    (hchk : chk (if t.val = 0 then [k1ProdWaitStmt wScope wSem, k1SyncStmt, k1ProdPutStmt, k1SyncStmt, k1ProdIfSt sScope]
                 else [k1SyncStmt, k1ProdPutStmt, k1SyncStmt, k1ProdIfSt sScope])
      { Unroll.enter f `i iter.val with
        names := (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
                 (`i, .integer iter.val) :: f.names } = .ok ()) :
    (Unroll.walkL ctx [`signal_buf] chk (k1ProdLoopBody wScope wSem sScope) [] (.leaf (chk []) [])).run
      (Unroll.enter f `i iter.val) =
      .ok ({ Unroll.enter f `i iter.val with
             names := (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
                      (`i, .integer iter.val) :: f.names },
           if t.val = 0 then [k1ProdWaitStmt wScope wSem, k1SyncStmt, k1ProdPutStmt, k1SyncStmt, k1ProdIfSt sScope]
           else [k1SyncStmt, k1ProdPutStmt, k1SyncStmt, k1ProdIfSt sScope]) := by
  have hmd := k1_eval_mod2_div2 ctx (Unroll.enter f `i iter.val) iter halloc
    (by simp [Unroll.enter, hfix, k1Fixed]) (by simp [Unroll.enter, hfix, k1Fixed])
    (by simp [Unroll.enter])
    (by simp only [Unroll.enter, List.lookup, show (`queue_offset == `i) = Bool.false from by decide]; exact hlu1)
    (by simp only [Unroll.enter, List.lookup, show (`queue_repeat == `i) = Bool.false from by decide]; exact hlu2)
  have htx' : ((`queue_repeat, Expr.Scalar.integer (iter.val / 2)) ::
      (`queue_offset, Expr.Scalar.integer (iter.val % 2)) ::
      (`i, Expr.Scalar.integer iter.val) :: f.names).lookup `tx = some (.integer t.val) := by
    simpa [List.lookup] using htx
  simp only [k1ProdLoopBody, Unroll.walkL]
  rw [Unroll.walkS.eq_def]; simp only [Unroll.plain, Unroll.stop, Scale.Cursor.site, Unroll.unitHead?.eq_def,
    Unroll.dynamicCells?, Macro.anyNested, Bool.false_or, Option.isSome, Bool.false_eq_true, ↓reduceIte, Walk.seq, Walk.fx]
  rw [Unroll.walkS.eq_def]; simp only [Unroll.plain, Unroll.stop, Scale.Cursor.site, Unroll.unitHead?.eq_def,
    Unroll.dynamicCells?, Macro.anyNested, Bool.false_or, Option.isSome, Bool.false_eq_true, ↓reduceIte, Walk.seq, Walk.fx]
  have hmnW : Macro.anyNestedList (Unroll.stop [`signal_buf]) [k1ProdWaitStmt wScope wSem] = Bool.true := by
    simp [Macro.anyNestedList, Macro.anyNested, Unroll.stop, Scale.Cursor.site, k1ProdWaitStmt]
  rw [Unroll.walkS.eq_def]; simp only [k1ProdIfWait, Unroll.stop, Scale.Cursor.site, Unroll.unitHead?.eq_def,
    tx_eq0_not_sig, hmnW, Option.isSome, Bool.false_or, Bool.false_eq_true, Bool.true_or, ↓reduceIte, Walk.cond]
  have hmd' : ((stmtFx ctx (.assign (.variable `queue_offset) (.binary .mod (.ident `i) (.integer 2)))).run
      (Unroll.enter f `i iter.val) >>=
      (stmtFx ctx (.assign (.variable `queue_repeat) (.binary .floorDiv (.ident `i) (.integer 2)))).run) =
      .ok { Unroll.enter f `i iter.val with
        names := (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
                 (`i, .integer iter.val) :: f.names } := by
    simpa [stmtsFx, Fx.seq, Fx.ok, except_bind_ok] using hmd
  rw [except_bind_assoc, hmd']
  simp only [Bind.bind, Except.bind]
  rw [k1_eval_tx_eq0 { Unroll.enter f `i iter.val with
    names := (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
             (`i, .integer iter.val) :: f.names } t.val t.isLt htx']
  rcases t with ⟨tv, htv⟩
  interval_cases tv
  · simp only [decide_true, ↓reduceIte, Unroll.walkL, List.append_nil] at hchk ⊢
    have hstopW : Unroll.stop [`signal_buf] (k1ProdWaitStmt wScope wSem) = Bool.true := by
      simp [Unroll.stop, site_prodWait]
    rw [show k1ProdWaitStmt wScope wSem = .invoke `T.wait_eq _ from rfl, walkS_invoke_stop hstopW]
    simp only [show Statement.invoke `T.wait_eq _ = k1ProdWaitStmt wScope wSem from rfl,
      Walk.leaf, Fx.cond, Fx.ok, List.nil_append, hchk, Bind.bind, Except.bind]
    rfl
  · simp only [Nat.one_ne_zero, ↓reduceIte] at hchk
    simp only [Nat.one_ne_zero, decide_false, ↓reduceIte, Unroll.walkL, List.append_nil]
    have hstopS : Unroll.stop [`signal_buf] k1SyncStmt = Bool.true := by
      simp [Unroll.stop, site_sync]
    rw [show k1SyncStmt = .invoke `T.sync_threads [] from rfl, walkS_invoke_stop hstopS]
    simp only [show Statement.invoke `T.sync_threads [] = k1SyncStmt from rfl,
      Walk.leaf, Fx.cond, Fx.ok, hchk, Bind.bind, Except.bind, Functor.map, Except.map]

/-- Helper: walking a single iteration body `k1ConsLoopBody` from `Unroll.enter f `i iter` stops at
`k1ConsWaitStmt` (`t = 0`) or `k1SyncStmt` (`t = 1`). -/
private theorem k1_walk_consBody (ctx : Worker) (chk : List Statement → Expr.Frame → Except String Unit)
    (wScope wSem sScope : String) (iter : Fin 4) (t : Fin 2) (f : Expr.Frame)
    (halloc : ctx.allocs = []) (hfix : f.fixed = k1Fixed)
    (hlu1 : f.names.lookup `queue_offset = none) (hlu2 : f.names.lookup `queue_repeat = none)
    (htx : f.names.lookup `tx = some (.integer t.val))
    (hchk : chk (if t.val = 0 then [k1ConsWaitStmt wScope wSem, k1SyncStmt, k1ConsPutStmt, k1SyncStmt, k1ConsIfSt sScope]
                 else [k1SyncStmt, k1ConsPutStmt, k1SyncStmt, k1ConsIfSt sScope])
      { Unroll.enter f `i iter.val with
        names := (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
                 (`i, .integer iter.val) :: f.names } = .ok ()) :
    (Unroll.walkL ctx [`signal_buf] chk (k1ConsLoopBody wScope wSem sScope) [] (.leaf (chk []) [])).run
      (Unroll.enter f `i iter.val) =
      .ok ({ Unroll.enter f `i iter.val with
             names := (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
                      (`i, .integer iter.val) :: f.names },
           if t.val = 0 then [k1ConsWaitStmt wScope wSem, k1SyncStmt, k1ConsPutStmt, k1SyncStmt, k1ConsIfSt sScope]
           else [k1SyncStmt, k1ConsPutStmt, k1SyncStmt, k1ConsIfSt sScope]) := by
  have hmd := k1_eval_mod2_div2 ctx (Unroll.enter f `i iter.val) iter halloc
    (by simp [Unroll.enter, hfix, k1Fixed]) (by simp [Unroll.enter, hfix, k1Fixed])
    (by simp [Unroll.enter])
    (by simp only [Unroll.enter, List.lookup, show (`queue_offset == `i) = Bool.false from by decide]; exact hlu1)
    (by simp only [Unroll.enter, List.lookup, show (`queue_repeat == `i) = Bool.false from by decide]; exact hlu2)
  have htx' : ((`queue_repeat, Expr.Scalar.integer (iter.val / 2)) ::
      (`queue_offset, Expr.Scalar.integer (iter.val % 2)) ::
      (`i, Expr.Scalar.integer iter.val) :: f.names).lookup `tx = some (.integer t.val) := by
    simpa [List.lookup] using htx
  simp only [k1ConsLoopBody, Unroll.walkL]
  rw [Unroll.walkS.eq_def]; simp only [Unroll.plain, Unroll.stop, Scale.Cursor.site, Unroll.unitHead?.eq_def,
    Unroll.dynamicCells?, Macro.anyNested, Bool.false_or, Option.isSome, Bool.false_eq_true, ↓reduceIte, Walk.seq, Walk.fx]
  rw [Unroll.walkS.eq_def]; simp only [Unroll.plain, Unroll.stop, Scale.Cursor.site, Unroll.unitHead?.eq_def,
    Unroll.dynamicCells?, Macro.anyNested, Bool.false_or, Option.isSome, Bool.false_eq_true, ↓reduceIte, Walk.seq, Walk.fx]
  have hmnW : Macro.anyNestedList (Unroll.stop [`signal_buf]) [k1ConsWaitStmt wScope wSem] = Bool.true := by
    simp [Macro.anyNestedList, Macro.anyNested, Unroll.stop, Scale.Cursor.site, k1ConsWaitStmt]
  rw [Unroll.walkS.eq_def]; simp only [k1ConsIfWait, Unroll.stop, Scale.Cursor.site, Unroll.unitHead?.eq_def,
    tx_eq0_not_sig, hmnW, Option.isSome, Bool.false_or, Bool.false_eq_true, Bool.true_or, ↓reduceIte, Walk.cond]
  have hmd' : ((stmtFx ctx (.assign (.variable `queue_offset) (.binary .mod (.ident `i) (.integer 2)))).run
      (Unroll.enter f `i iter.val) >>=
      (stmtFx ctx (.assign (.variable `queue_repeat) (.binary .floorDiv (.ident `i) (.integer 2)))).run) =
      .ok { Unroll.enter f `i iter.val with
        names := (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
                 (`i, .integer iter.val) :: f.names } := by
    simpa [stmtsFx, Fx.seq, Fx.ok, except_bind_ok] using hmd
  rw [except_bind_assoc, hmd']
  simp only [Bind.bind, Except.bind]
  rw [k1_eval_tx_eq0 { Unroll.enter f `i iter.val with
    names := (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
             (`i, .integer iter.val) :: f.names } t.val t.isLt htx']
  rcases t with ⟨tv, htv⟩
  interval_cases tv
  · simp only [decide_true, ↓reduceIte, Unroll.walkL, List.append_nil] at hchk ⊢
    have hstopW : Unroll.stop [`signal_buf] (k1ConsWaitStmt wScope wSem) = Bool.true := by
      simp [Unroll.stop, site_consWait]
    rw [show k1ConsWaitStmt wScope wSem = .invoke `T.wait_eq _ from rfl, walkS_invoke_stop hstopW]
    simp only [show Statement.invoke `T.wait_eq _ = k1ConsWaitStmt wScope wSem from rfl,
      Walk.leaf, Fx.cond, Fx.ok, List.nil_append, hchk, Bind.bind, Except.bind]
    rfl
  · simp only [Nat.one_ne_zero, ↓reduceIte] at hchk
    simp only [Nat.one_ne_zero, decide_false, ↓reduceIte, Unroll.walkL, List.append_nil]
    have hstopS : Unroll.stop [`signal_buf] k1SyncStmt = Bool.true := by
      simp [Unroll.stop, site_sync]
    rw [show k1SyncStmt = .invoke `T.sync_threads [] from rfl, walkS_invoke_stop hstopS]
    simp only [show Statement.invoke `T.sync_threads [] = k1SyncStmt from rfl,
      Walk.leaf, Fx.cond, Fx.ok, hchk, Bind.bind, Except.bind, Functor.map, Except.map]

/-- Helper: walking a single finished unit `Unroll.unit `i iter (k1Rb iter)` executes `k1Rb iter`
and leaves the frame unchanged, continuing into `K`. -/
private theorem k1_walkS_emptyUnit (ctx : Worker) (chk : List Statement → Expr.Frame → Except String Unit)
    (iter : Fin 4) (after : List Statement) (K : Walk) (f : Expr.Frame)
    (halloc : ctx.allocs = []) (hfix : f.fixed = k1Fixed)
    (hlu1 : f.names.lookup `queue_offset = none) (hlu2 : f.names.lookup `queue_repeat = none) :
    (Unroll.walkS ctx [`signal_buf] chk (Unroll.unit `i iter.val (k1Rb iter.val)) after K).run f =
      K.run f := by
  have hstop : Unroll.stop [`signal_buf] (Unroll.unit `i iter.val (k1Rb iter.val)) = Bool.false :=
    stop_unit_k1Rb iter.val
  have hlf : (Statement.loop [`i] `T.serial [.pos (.integer iter.val), .pos (.integer (iter.val + 1))] (k1Rb iter.val)).loopForm =
      .ok ⟨.serial, [⟨`i, .integer iter.val, .integer (iter.val + 1), .integer 1⟩], k1Rb iter.val⟩ := rfl
  have hdyn : Unroll.dynamicCells? (Unroll.threadScalarCells ctx.allocs) [`signal_buf]
      (Unroll.unit `i iter.val (k1Rb iter.val)) = none := by
    have hmn := stop_k1Rb_list iter.val
    unfold Unroll.dynamicCells? Unroll.unit
    dsimp only
    rw [hlf]; simp [hmn]
  have hnest : Macro.anyNested (Unroll.stop [`signal_buf]) (Unroll.unit `i iter.val (k1Rb iter.val)) = Bool.false :=
    anyNested_unit_k1Rb iter.val
  have hpl : loopPlan f ⟨.serial, [⟨`i, .integer iter.val, .integer (iter.val + 1), .integer 1⟩], k1Rb iter.val⟩ =
      .ok [[(`i, .integer iter.val)]] := by
    have h := Unroll.loopPlan_lit f `i (k1Rb iter.val) (a := iter.val) (b := iter.val + 1) (c := 1)
      (by omega) (by omega) (by omega) (by omega)
    have hnf : f.fixed.contains `i = Bool.false := by rw [hfix]; rfl
    rw [if_neg (by rw [hnf]; decide)] at h
    have hsub : (iter.val + 1 - iter.val + 1 - 1) / 1 = 1 := by omega
    rw [hsub] at h
    simpa using h
  have hrb := run_k1Rb (ctx := ctx) (f := f) iter.isLt halloc
    (by rw [hfix]; rfl) (by rw [hfix]; rfl) hlu1 hlu2
  rw [walkS_unit]
  simp only [Unroll.plain, hstop, hdyn, hnest, Bool.false_eq_true, ↓reduceIte, Walk.seq, Walk.fx]
  simp only [stmtFx, Unroll.unit, hlf, Fx.cond, hpl, Fx.iter, Fx.scope, Exec.iteration, Fx.seq, Fx.ok,
    Bind.bind, Except.bind, Pure.pure, Except.pure, List.map, List.singleton_append]
  have hrb' : (stmtsFx ctx (k1Rb iter.val)).run
      { memory := f.memory, names := (`i, .integer iter.val) :: f.names,
        fixed := `i :: f.fixed, floats := f.floats } =
      .ok { memory := f.memory,
            names := (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
                     (`i, .integer iter.val) :: f.names,
            fixed := `i :: f.fixed, floats := f.floats } := hrb
  rw [hrb']

/-- Helper: walking `Unroll.unit `i iter (k1Rb iter ++ [ifSt])` for `t = 1` skips the `tx == 0`
branch, finishes the unit with `[]`, and continues into `K`. -/
private theorem k1_walkS_ifSt_t1 (ctx : Worker) (chk : List Statement → Expr.Frame → Except String Unit)
    (stStmt : Statement) (hsite : Scale.Cursor.site [`signal_buf] stStmt = Bool.true)
    (iter : Fin 4) (after : List Statement) (K : Walk) (f : Expr.Frame)
    (halloc : ctx.allocs = []) (hfix : f.fixed = k1Fixed)
    (hlu1 : f.names.lookup `queue_offset = none) (hlu2 : f.names.lookup `queue_repeat = none)
    (htx : f.names.lookup `tx = some (.integer 1))
    (hchkNil : chk [] { Unroll.enter f `i iter.val with
      names := (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
               (`i, .integer iter.val) :: f.names } = .ok ()) :
    let ifSt := Statement.branch (.binary .eq (.ident `tx) (.integer 0)) [stStmt] []
    (Unroll.walkS ctx [`signal_buf] chk (Unroll.unit `i iter.val (k1Rb iter.val ++ [ifSt])) after K).run f =
      K.run f := by
  intro ifSt
  have hstop : Unroll.stop [`signal_buf] (Unroll.unit `i iter.val (k1Rb iter.val ++ [ifSt])) = Bool.false :=
    stop_unit_k1Rb_branch iter.val _ _ _ rfl
  have hmnSt : Macro.anyNested (Unroll.stop [`signal_buf]) stStmt = Bool.true :=
    anyNested_of_pred (by simp [Unroll.stop, hsite])
  have hdyn : Unroll.dynamicCells? (Unroll.threadScalarCells ctx.allocs) [`signal_buf]
      (Unroll.unit `i iter.val (k1Rb iter.val ++ [ifSt])) =
      some (⟨.serial, [⟨`i, .integer iter.val, .integer (iter.val + 1), .integer 1⟩],
             k1Rb iter.val ++ [ifSt]⟩, `i, k1Rb iter.val ++ [ifSt]) :=
    k1_unit_dynamicCells halloc iter.val
      (by simp [Macro.anyNestedList, Macro.anyNested, k1Rb, ifSt, hmnSt])
  have hdp := k1_dynPlan_unit iter (k1Rb iter.val ++ [ifSt]) f hfix
  have hrb := run_k1Rb (ctx := ctx) (f := f) iter.isLt halloc
    (by rw [hfix]; rfl) (by rw [hfix]; rfl) hlu1 hlu2
  have htx' : ((`queue_repeat, Expr.Scalar.integer (iter.val / 2)) ::
      (`queue_offset, Expr.Scalar.integer (iter.val % 2)) ::
      (`i, Expr.Scalar.integer iter.val) :: f.names).lookup `tx = some (.integer 1) := by
    simpa [List.lookup] using htx
  rw [walkS_unit]
  simp only [Unroll.plain, hstop, Bool.false_eq_true, ↓reduceIte, hdyn, Walk.cond, Fx.cond,
    hdp, Unroll.dynK, Unroll.scopeW, Bind.bind, Except.bind]
  simp only [k1Rb, List.cons_append, List.nil_append, Unroll.walkL]
  rw [Unroll.walkS.eq_def]; simp only [Unroll.plain, Unroll.stop, Scale.Cursor.site, Unroll.unitHead?.eq_def,
    Unroll.dynamicCells?, Macro.anyNested, Bool.false_or, Option.isSome, Bool.false_eq_true, ↓reduceIte, Walk.seq, Walk.fx]
  rw [Unroll.walkS.eq_def]; simp only [Unroll.plain, Unroll.stop, Scale.Cursor.site, Unroll.unitHead?.eq_def,
    Unroll.dynamicCells?, Macro.anyNested, Bool.false_or, Option.isSome, Bool.false_eq_true, ↓reduceIte, Walk.seq, Walk.fx]
  have hmnL : Macro.anyNestedList (Unroll.stop [`signal_buf]) [stStmt] = Bool.true := by
    simp [Macro.anyNestedList, hmnSt]
  rw [Unroll.walkS.eq_def]; simp only [ifSt, Unroll.stop, Scale.Cursor.site, Unroll.unitHead?.eq_def,
    tx_eq0_not_sig, hmnL, Option.isSome, Bool.false_or, Bool.false_eq_true, Bool.true_or, ↓reduceIte, Walk.cond]
  have hrb' : ((stmtFx ctx (.assign (.variable `queue_offset) (.integer (iter.val % 2)))).run
      (Unroll.enter f `i iter.val) >>=
      (stmtFx ctx (.assign (.variable `queue_repeat) (.integer (iter.val / 2)))).run) =
      .ok { Unroll.enter f `i iter.val with
        names := (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
                 (`i, .integer iter.val) :: f.names } := by
    simpa [k1Rb, stmtsFx, Fx.seq, Fx.ok, except_bind_ok] using hrb
  rw [except_bind_assoc, hrb']
  simp only [Bind.bind, Except.bind]
  rw [k1_eval_tx_eq0 { Unroll.enter f `i iter.val with
    names := (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
             (`i, .integer iter.val) :: f.names } 1 (by omega) htx']
  simp only [Nat.one_ne_zero, decide_false, Unroll.walkL, Walk.leaf, Fx.cond, Fx.ok, hchkNil, Unroll.iterCont]
  rfl

/-- Pure-walk step for `t = 0` producer advancing from finished iteration `iter < 3` into `iter + 1`
and emitting `T.wait_eq`. -/
private theorem k1_walk_next_iter_prod0 (r : Fin 2) (iter nextIter : Fin 4) (ph : Nat)
    (wScope wSem sScope : String) (wm : Dist.Mode)
    (hlw : ∀ ag p v, Comm.lowerWait .eq wScope wSem { MemCut.args ag p with value := v } =
      some (.events [.wait (.word p) .eq v wm]))
    (tail : List Statement) (htail : pureStmts [`signal_buf] tail = Bool.true) :
    let a := k1ArgsVal r.val 0 0
    let cur : Scale.Cursor :=
      { names := k1PhaseNames ph ++ k1ProdBaseNames r.val 0, fixed := k1Fixed, floats := none,
        todo := Unroll.unit `i iter.val (k1Rb iter.val) ::
                Unroll.unit `i nextIter.val (k1ProdLoopBody wScope wSem sScope) :: tail,
        signals := [`signal_buf], pending := none, terminal := none }
    let nextCur : Scale.Cursor :=
      { cur with todo := (Unroll.unit `i nextIter.val
          (k1Rb nextIter.val ++ [k1SyncStmt, k1ProdPutStmt, k1SyncStmt, k1ProdIfSt sScope])) :: tail }
    ∃ k,
      (∀ σ : DistState,
        ((Unroll.programWithPutBlock a.worker k1SignalRegion).segment (.ok cur)).run σ = some σ ∧
        ((Unroll.programWithPutBlock a.worker k1SignalRegion).segment (.ok cur)).reads σ = ∅ ∧
        ((Unroll.programWithPutBlock a.worker k1SignalRegion).segment (.ok cur)).writes σ = ∅ ∧
        (Unroll.programWithPutBlock a.worker k1SignalRegion).next (.ok cur) σ =
          .emitGroup ⟨a.threadAgent, .wait (.word (sigAddr ((r.val + 1) % 2) (nextIter.val % 2)))
            .eq (nextIter.val / 2 * 2) wm, .noValue⟩ [] k) ∧
      ∀ vs, k vs = .ok nextCur := by
  intro a cur nextCur
  have hlu1 : cur.names.lookup `queue_offset = none := by
    rw [show cur.names = k1PhaseNames ph ++ k1ProdBaseNames r.val 0 from rfl,
      k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
  have hlu2 : cur.names.lookup `queue_repeat = none := by
    rw [show cur.names = k1PhaseNames ph ++ k1ProdBaseNames r.val 0 from rfl,
      k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
  have hsrc : MemCut.sourceOf cur.names = .tileScale71e7145 := k1PhaseNames_sourceOf ph _ rfl
  have hrks : MemCut.ranksOf cur.names = .ok 2 := k1PhaseNames_ranksOf ph _
  have hluSig : cur.names.lookup `signal_buf =
      some (.region ⟨⟨.global r.val, bufReg `signal_buf, 0⟩, Expr.denseAxes [2], .int, Bool.false⟩) := by
    rw [show cur.names = k1PhaseNames ph ++ k1ProdBaseNames r.val 0 from rfl,
      k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
  have hluPeer : cur.names.lookup `peer_rank = some (.integer ((r.val + 1) % 2)) := by
    rw [show cur.names = k1PhaseNames ph ++ k1ProdBaseNames r.val 0 from rfl,
      k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
  have htx : cur.names.lookup `tx = some (.integer 0) := by
    rw [show cur.names = k1PhaseNames ph ++ k1ProdBaseNames r.val 0 from rfl,
      k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
  obtain ⟨k, hstepW, hk⟩ := k1_prod_wait_step r nextIter cur.names hlu1 hlu2 hsrc hrks hluSig hluPeer
    wScope wSem wm hlw [k1SyncStmt, k1ProdPutStmt, k1SyncStmt, k1ProdIfSt sScope] tail
  let wCur : Scale.Cursor :=
    { names := cur.names, fixed := k1Fixed, floats := none,
      todo := Unroll.unit `i nextIter.val (k1Rb nextIter.val ++
        k1ProdWaitStmt wScope wSem :: [k1SyncStmt, k1ProdPutStmt, k1SyncStmt, k1ProdIfSt sScope]) :: tail,
      signals := [`signal_buf], pending := none, terminal := none }
  have hcutW : Unroll.cutInWithPutBlock a.worker k1SignalRegion wCur (wCur.frame (.single default)) =
      .ok (.emitGroup ⟨a.threadAgent, .wait (.word (sigAddr ((r.val + 1) % 2) (nextIter.val % 2)))
        .eq (nextIter.val / 2 * 2) wm, .noValue⟩ [] k) :=
    cutInWithPutBlock_of_unit_stop_next rfl rfl rfl (anyNested_k1Rb rfl) (stop_k1Rb (by omega) rfl rfl rfl)
      (hstepW (.single default)).2.2.2
  have hrb := run_k1Rb (ctx := a.worker) (f := cur.frame (.single default)) nextIter.isLt rfl rfl rfl hlu1 hlu2
  have hchkIn := checkWith_of_cutIn_unit (p := cur) rfl rfl rfl hcutW (unitHead_k1Rb (by omega) rfl rfl rfl) rfl (unitHead_invoke_none _ _) rfl rfl rfl hrb
  have hcutRes : Unroll.cutInWithPutBlock a.worker k1SignalRegion
      (Nested.resume cur wCur.todo) (cur.frame (.single default)) =
      .ok (.emitGroup ⟨a.threadAgent, .wait (.word (sigAddr ((r.val + 1) % 2) (nextIter.val % 2)))
        .eq (nextIter.val / 2 * 2) wm, .noValue⟩ [] k) :=
    (cutInWith_eq_of_fields (p := Nested.resume cur wCur.todo) (q := wCur) rfl rfl rfl).trans hcutW
  have hchkOut : Unroll.checkWith Cursor.resolveCutWithPutBlock a.worker k1SignalRegion cur
      wCur.todo (cur.frame (.single default)) = .ok () := checkWith_of_cutIn_ok hcutRes
  have hss := scopeStop_k1Rb (ctx := a.worker) (h := cur.frame (.single default))
    (iter := nextIter.val)
    (r := [k1ProdWaitStmt wScope wSem, k1SyncStmt, k1ProdPutStmt, k1SyncStmt, k1ProdIfSt sScope])
    nextIter.isLt rfl rfl rfl hlu1 hlu2
  have hnest : Macro.anyNestedList (Scale.Cursor.site cur.signals) cur.code = Bool.true := by
    simp [cur, Scale.Cursor.code, Macro.anyNestedList, Macro.anyNested, Unroll.unit, k1Rb,
      k1ProdLoopBody, k1ProdIfWait, k1ProdWaitStmt, Scale.Cursor.site]
  have hpure : pureStmts cur.signals cur.todo = Bool.true := by
    have hB1 : pureStmts [`signal_buf] (k1Rb iter.val) = Bool.true := by
      simp [pureStmts, pureStmt, Scale.Cursor.site, pureVal, k1Rb]
    have hB2 : pureStmts [`signal_buf] (k1ProdLoopBody wScope wSem sScope) = Bool.true := by
      simp [pureStmts, pureStmt, Scale.Cursor.site, sync_threads_isSync, pureVal,
        k1ProdLoopBody, k1ProdIfWait, k1ProdWaitStmt, k1SyncStmt, k1ProdPutStmt, k1ProdIfSt, k1ProdStStmt]
    simp [cur, pureStmts, pureStmt_unit hB1, pureStmt_unit hB2, htail]
  have hstop2 : Unroll.stop [`signal_buf] (Unroll.unit `i nextIter.val (k1ProdLoopBody wScope wSem sScope)) = Bool.false :=
    stop_unit_prodBody nextIter.val wScope wSem sScope
  have hdyn2 : Unroll.dynamicCells? (Unroll.threadScalarCells a.worker.allocs) [`signal_buf]
      (Unroll.unit `i nextIter.val (k1ProdLoopBody wScope wSem sScope)) =
      some (⟨.serial, [⟨`i, .integer nextIter.val, .integer (nextIter.val + 1), .integer 1⟩],
             k1ProdLoopBody wScope wSem sScope⟩, `i, k1ProdLoopBody wScope wSem sScope) :=
    k1_unit_dynamicCells rfl nextIter.val (by simp [Macro.anyNestedList, Macro.anyNested, Unroll.stop, Scale.Cursor.site, k1ProdLoopBody, k1ProdIfWait, k1ProdWaitStmt])
  have hdp2 := k1_dynPlan_unit nextIter (k1ProdLoopBody wScope wSem sScope) (cur.frame (.single default)) rfl
  have hwb := k1_walk_prodBody a.worker (Unroll.checkWith Cursor.resolveCutWithPutBlock a.worker k1SignalRegion cur)
    wScope wSem sScope nextIter ⟨0, by omega⟩ (cur.frame (.single default)) rfl rfl hlu1 hlu2 htx
    (by simpa using hchkIn)
  have hrun0 : (Unroll.walkWithPutBlock a.worker k1SignalRegion cur).run (cur.frame (.single default)) =
      .ok (cur.frame (.single default), wCur.todo) := by
    have hcurP : cur.pending = none := rfl
    have hcurT : cur.todo = Unroll.unit `i iter.val (k1Rb iter.val) ::
        Unroll.unit `i nextIter.val (k1ProdLoopBody wScope wSem sScope) :: tail := rfl
    have hcurS : cur.signals = [`signal_buf] := rfl
    unfold Unroll.walkWithPutBlock Unroll.walkWith
    rw [if_pos hnest, hcurP, hcurT, hcurS]
    simp only [LocalWord.writeback, Walk.seq, Walk.fx, Fx.seq, Fx.ok, Unroll.walkL,
      Bind.bind, Except.bind]
    rw [k1_walkS_emptyUnit a.worker _ iter _ _ (cur.frame (.single default)) rfl rfl hlu1 hlu2]
    rw [walkS_unit]
    simp only [Unroll.plain, hstop2, Bool.false_eq_true, ↓reduceIte, hdyn2, Walk.cond, Fx.cond,
      hdp2, Unroll.dynK, Unroll.scopeW, Bind.bind, Except.bind, hwb]
    dsimp only [wCur] at hchkOut
    simp only [Unroll.iterCont, site_prodWait, rebinds_prodWait, List.isEmpty,
      Bool.and_true, Bool.true_or, ↓reduceIte, Walk.cond, enter_frame_eta, hss, Unroll.units,
      List.map_nil, List.nil_append, List.append_nil, Walk.leaf, hchkOut, Bind.bind, Except.bind,
      Functor.map, Except.map]
    rfl
  exact ⟨k, pure_walk_step rfl rfl hpure hnest hrun0 hcutRes, hk⟩

/-- Pure-walk step for `t = 0` consumer advancing from finished iteration `iter < 3` into `iter + 1`
and emitting `T.wait_eq`. -/
private theorem k1_walk_next_iter_cons0 (r : Fin 2) (iter nextIter : Fin 4) (ph : Nat)
    (wScope wSem sScope : String) (wm : Dist.Mode)
    (hlw : ∀ ag p v, Comm.lowerWait .eq wScope wSem { MemCut.args ag p with value := v } =
      some (.events [.wait (.word p) .eq v wm]))
    (tail : List Statement) (htail : pureStmts [`signal_buf] tail = Bool.true) :
    let a := k1ArgsVal r.val 1 0
    let cur : Scale.Cursor :=
      { names := k1PhaseNames ph ++ k1ConsBaseNames r.val 0, fixed := k1Fixed, floats := none,
        todo := Unroll.unit `i iter.val (k1Rb iter.val) ::
                Unroll.unit `i nextIter.val (k1ConsLoopBody wScope wSem sScope) :: tail,
        signals := [`signal_buf], pending := none, terminal := none }
    let nextCur : Scale.Cursor :=
      { cur with todo := (Unroll.unit `i nextIter.val
          (k1Rb nextIter.val ++ [k1SyncStmt, k1ConsPutStmt, k1SyncStmt, k1ConsIfSt sScope])) :: tail }
    ∃ k,
      (∀ σ : DistState,
        ((Unroll.programWithPutBlock a.worker k1SignalRegion).segment (.ok cur)).run σ = some σ ∧
        ((Unroll.programWithPutBlock a.worker k1SignalRegion).segment (.ok cur)).reads σ = ∅ ∧
        ((Unroll.programWithPutBlock a.worker k1SignalRegion).segment (.ok cur)).writes σ = ∅ ∧
        (Unroll.programWithPutBlock a.worker k1SignalRegion).next (.ok cur) σ =
          .emitGroup ⟨a.threadAgent, .wait (.word (sigAddr r.val (nextIter.val % 2)))
            .eq (nextIter.val / 2 * 2 + 1) wm, .noValue⟩ [] k) ∧
      ∀ vs, k vs = .ok nextCur := by
  intro a cur nextCur
  have hlu1 : cur.names.lookup `queue_offset = none := by
    rw [show cur.names = k1PhaseNames ph ++ k1ConsBaseNames r.val 0 from rfl,
      k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
  have hlu2 : cur.names.lookup `queue_repeat = none := by
    rw [show cur.names = k1PhaseNames ph ++ k1ConsBaseNames r.val 0 from rfl,
      k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
  have hsrc : MemCut.sourceOf cur.names = .tileScale71e7145 := k1PhaseNames_sourceOf ph _ rfl
  have hluSig : cur.names.lookup `signal_buf =
      some (.region ⟨⟨.global r.val, bufReg `signal_buf, 0⟩, Expr.denseAxes [2], .int, Bool.false⟩) := by
    rw [show cur.names = k1PhaseNames ph ++ k1ConsBaseNames r.val 0 from rfl,
      k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
  have htx : cur.names.lookup `tx = some (.integer 0) := by
    rw [show cur.names = k1PhaseNames ph ++ k1ConsBaseNames r.val 0 from rfl,
      k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
  obtain ⟨k, hstepW, hk⟩ := k1_cons_wait_step r nextIter cur.names hlu1 hlu2 hsrc hluSig
    wScope wSem wm hlw [k1SyncStmt, k1ConsPutStmt, k1SyncStmt, k1ConsIfSt sScope] tail
  let wCur : Scale.Cursor :=
    { names := cur.names, fixed := k1Fixed, floats := none,
      todo := Unroll.unit `i nextIter.val (k1Rb nextIter.val ++
        k1ConsWaitStmt wScope wSem :: [k1SyncStmt, k1ConsPutStmt, k1SyncStmt, k1ConsIfSt sScope]) :: tail,
      signals := [`signal_buf], pending := none, terminal := none }
  have hcutW : Unroll.cutInWithPutBlock a.worker k1SignalRegion wCur (wCur.frame (.single default)) =
      .ok (.emitGroup ⟨a.threadAgent, .wait (.word (sigAddr r.val (nextIter.val % 2)))
        .eq (nextIter.val / 2 * 2 + 1) wm, .noValue⟩ [] k) :=
    cutInWithPutBlock_of_unit_stop_next rfl rfl rfl (anyNested_k1Rb rfl) (stop_k1Rb (by omega) rfl rfl rfl)
      (hstepW (.single default)).2.2.2
  have hrb := run_k1Rb (ctx := a.worker) (f := cur.frame (.single default)) nextIter.isLt rfl rfl rfl hlu1 hlu2
  have hchkIn := checkWith_of_cutIn_unit (p := cur) rfl rfl rfl hcutW (unitHead_k1Rb (by omega) rfl rfl rfl) rfl (unitHead_invoke_none _ _) rfl rfl rfl hrb
  have hcutRes : Unroll.cutInWithPutBlock a.worker k1SignalRegion
      (Nested.resume cur wCur.todo) (cur.frame (.single default)) =
      .ok (.emitGroup ⟨a.threadAgent, .wait (.word (sigAddr r.val (nextIter.val % 2)))
        .eq (nextIter.val / 2 * 2 + 1) wm, .noValue⟩ [] k) :=
    (cutInWith_eq_of_fields (p := Nested.resume cur wCur.todo) (q := wCur) rfl rfl rfl).trans hcutW
  have hchkOut : Unroll.checkWith Cursor.resolveCutWithPutBlock a.worker k1SignalRegion cur
      wCur.todo (cur.frame (.single default)) = .ok () := checkWith_of_cutIn_ok hcutRes
  have hss := scopeStop_k1Rb (ctx := a.worker) (h := cur.frame (.single default))
    (iter := nextIter.val)
    (r := [k1ConsWaitStmt wScope wSem, k1SyncStmt, k1ConsPutStmt, k1SyncStmt, k1ConsIfSt sScope])
    nextIter.isLt rfl rfl rfl hlu1 hlu2
  have hnest : Macro.anyNestedList (Scale.Cursor.site cur.signals) cur.code = Bool.true := by
    simp [cur, Scale.Cursor.code, Macro.anyNestedList, Macro.anyNested, Unroll.unit, k1Rb,
      k1ConsLoopBody, k1ConsIfWait, k1ConsWaitStmt, Scale.Cursor.site]
  have hpure : pureStmts cur.signals cur.todo = Bool.true := by
    have hB1 : pureStmts [`signal_buf] (k1Rb iter.val) = Bool.true := by
      simp [pureStmts, pureStmt, Scale.Cursor.site, pureVal, k1Rb]
    have hB2 : pureStmts [`signal_buf] (k1ConsLoopBody wScope wSem sScope) = Bool.true := by
      simp [pureStmts, pureStmt, Scale.Cursor.site, sync_threads_isSync, pureVal,
        k1ConsLoopBody, k1ConsIfWait, k1ConsWaitStmt, k1SyncStmt, k1ConsPutStmt, k1ConsIfSt, k1ConsStStmt]
    simp [cur, pureStmts, pureStmt_unit hB1, pureStmt_unit hB2, htail]
  have hstop2 : Unroll.stop [`signal_buf] (Unroll.unit `i nextIter.val (k1ConsLoopBody wScope wSem sScope)) = Bool.false :=
    stop_unit_consBody nextIter.val wScope wSem sScope
  have hdyn2 : Unroll.dynamicCells? (Unroll.threadScalarCells a.worker.allocs) [`signal_buf]
      (Unroll.unit `i nextIter.val (k1ConsLoopBody wScope wSem sScope)) =
      some (⟨.serial, [⟨`i, .integer nextIter.val, .integer (nextIter.val + 1), .integer 1⟩],
             k1ConsLoopBody wScope wSem sScope⟩, `i, k1ConsLoopBody wScope wSem sScope) :=
    k1_unit_dynamicCells rfl nextIter.val (by simp [Macro.anyNestedList, Macro.anyNested, Unroll.stop, Scale.Cursor.site, k1ConsLoopBody, k1ConsIfWait, k1ConsWaitStmt])
  have hdp2 := k1_dynPlan_unit nextIter (k1ConsLoopBody wScope wSem sScope) (cur.frame (.single default)) rfl
  have hwb := k1_walk_consBody a.worker (Unroll.checkWith Cursor.resolveCutWithPutBlock a.worker k1SignalRegion cur)
    wScope wSem sScope nextIter ⟨0, by omega⟩ (cur.frame (.single default)) rfl rfl hlu1 hlu2 htx
    (by simpa using hchkIn)
  have hrun0 : (Unroll.walkWithPutBlock a.worker k1SignalRegion cur).run (cur.frame (.single default)) =
      .ok (cur.frame (.single default), wCur.todo) := by
    have hcurP : cur.pending = none := rfl
    have hcurT : cur.todo = Unroll.unit `i iter.val (k1Rb iter.val) ::
        Unroll.unit `i nextIter.val (k1ConsLoopBody wScope wSem sScope) :: tail := rfl
    have hcurS : cur.signals = [`signal_buf] := rfl
    unfold Unroll.walkWithPutBlock Unroll.walkWith
    rw [if_pos hnest, hcurP, hcurT, hcurS]
    simp only [LocalWord.writeback, Walk.seq, Walk.fx, Fx.seq, Fx.ok, Unroll.walkL,
      Bind.bind, Except.bind]
    rw [k1_walkS_emptyUnit a.worker _ iter _ _ (cur.frame (.single default)) rfl rfl hlu1 hlu2]
    rw [walkS_unit]
    simp only [Unroll.plain, hstop2, Bool.false_eq_true, ↓reduceIte, hdyn2, Walk.cond, Fx.cond,
      hdp2, Unroll.dynK, Unroll.scopeW, Bind.bind, Except.bind, hwb]
    dsimp only [wCur] at hchkOut
    simp only [Unroll.iterCont, site_consWait, rebinds_consWait, List.isEmpty,
      Bool.and_true, Bool.true_or, ↓reduceIte, Walk.cond, enter_frame_eta, hss, Unroll.units,
      List.map_nil, List.nil_append, List.append_nil, Walk.leaf, hchkOut, Bind.bind, Except.bind,
      Functor.map, Except.map]
    rfl
  exact ⟨k, pure_walk_step rfl rfl hpure hnest hrun0 hcutRes, hk⟩

/-- Pure-walk step for `t = 1` producer/consumer finishing iteration 3 (`tail = []`). -/
private theorem k1_walk_finish_t1 (r pid : Fin 2) (ph : Nat) (stStmt : Statement)
    (hsite : Scale.Cursor.site [`signal_buf] stStmt = Bool.true) :
    let a := k1ArgsVal r.val pid.val 1
    let base := if pid.val = 0 then k1ProdBaseNames r.val 1 else k1ConsBaseNames r.val 1
    let ifSt := Statement.branch (.binary .eq (.ident `tx) (.integer 0)) [stStmt] []
    let cur : Scale.Cursor :=
      { names := k1PhaseNames ph ++ base, fixed := k1Fixed, floats := none,
        todo := [Unroll.unit `i 3 (k1Rb 3 ++ [ifSt])],
        signals := [`signal_buf], pending := none, terminal := none }
    ∀ σ : DistState,
      ((Unroll.programWithPutBlock a.worker k1SignalRegion).segment (.ok cur)).run σ = some σ ∧
      ((Unroll.programWithPutBlock a.worker k1SignalRegion).segment (.ok cur)).reads σ = ∅ ∧
      ((Unroll.programWithPutBlock a.worker k1SignalRegion).segment (.ok cur)).writes σ = ∅ ∧
      (Unroll.programWithPutBlock a.worker k1SignalRegion).next (.ok cur) σ = .finish := by
  intro a base ifSt cur
  have hlu1 : cur.names.lookup `queue_offset = none := by
    rw [show cur.names = k1PhaseNames ph ++ base from rfl,
      k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]
    rcases pid with ⟨pv, hpv⟩; interval_cases pv <;> rfl
  have hlu2 : cur.names.lookup `queue_repeat = none := by
    rw [show cur.names = k1PhaseNames ph ++ base from rfl,
      k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]
    rcases pid with ⟨pv, hpv⟩; interval_cases pv <;> rfl
  have htx : cur.names.lookup `tx = some (.integer 1) := by
    rw [show cur.names = k1PhaseNames ph ++ base from rfl,
      k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]
    rcases pid with ⟨pv, hpv⟩; interval_cases pv <;> rfl
  have hnest : Macro.anyNestedList (Scale.Cursor.site cur.signals) cur.code = Bool.true := by
    have hns : Scale.Cursor.site [`signal_buf] (Unroll.unit `i 3 (k1Rb 3 ++ [ifSt])) = Bool.false := rfl
    have hc : cur.code = [Unroll.unit `i 3 (k1Rb 3 ++ [ifSt])] := by
      simp [cur, Scale.Cursor.code, hns]
    have hmnSt : Macro.anyNested (Scale.Cursor.site [`signal_buf]) stStmt = Bool.true :=
      anyNested_of_pred hsite
    rw [hc]
    simp [cur, Macro.anyNestedList, Macro.anyNested, Unroll.unit, k1Rb, ifSt, hmnSt, Scale.Cursor.site]
  have hpure : pureStmts cur.signals cur.todo = Bool.true := by
    have hpSt : pureStmt [`signal_buf] stStmt = Bool.true := pureStmt_of_site hsite
    have hB : pureStmts [`signal_buf] (k1Rb 3 ++ [ifSt]) = Bool.true := by
      simp [pureStmts, pureStmt, Scale.Cursor.site, pureVal, k1Rb, ifSt, hpSt]
    simp [cur, pureStmts, pureStmt_unit hB]
  have hcutNil : Unroll.cutInWithPutBlock a.worker k1SignalRegion (Nested.resume cur [])
      (cur.frame (.single default)) = .ok Next.finish := by
    unfold Unroll.cutInWithPutBlock
    rw [Unroll.cutInWith]
    simp [Nested.resume, Scale.Cursor.cutAfterWith, Scale.Cursor.rest, cur]
  have hrun0 : (Unroll.walkWithPutBlock a.worker k1SignalRegion cur).run (cur.frame (.single default)) =
      .ok (cur.frame (.single default), []) := by
    have hcurP : cur.pending = none := rfl
    have hcurT : cur.todo = [Unroll.unit `i 3 (k1Rb 3 ++ [ifSt])] := rfl
    have hcurS : cur.signals = [`signal_buf] := rfl
    unfold Unroll.walkWithPutBlock Unroll.walkWith
    rw [if_pos hnest, hcurP, hcurT, hcurS]
    simp only [LocalWord.writeback, Walk.seq, Walk.fx, Fx.seq, Fx.ok, Unroll.walkL,
      Bind.bind, Except.bind]
    rw [k1_walkS_ifSt_t1 a.worker _ stStmt hsite ⟨3, by omega⟩ _ _ (cur.frame (.single default))
      rfl rfl hlu1 hlu2 htx (checkWith_nil (p := cur) rfl)]
    simp [Walk.leaf, Fx.cond, Fx.ok, checkWith_nil (p := cur) rfl, Functor.map, Except.map]
  exact pure_walk_step rfl rfl hpure hnest hrun0 hcutNil

/-- Pure-walk step for `t = 1` producer advancing from `iter` (skipping `if tx == 0`) into `nextIter`
and emitting `syncBump ph` (`ph` even). -/
private theorem k1_walk_next_iter_prod1 (r : Fin 2) (iter nextIter : Fin 4) (ph : Nat)
    (heven : ph % 2 = 0) (wScope wSem sScope : String)
    (tail : List Statement) (htail : pureStmts [`signal_buf] tail = Bool.true) :
    let a := k1ArgsVal r.val 0 1
    let cur : Scale.Cursor :=
      { names := k1PhaseNames ph ++ k1ProdBaseNames r.val 1, fixed := k1Fixed, floats := none,
        todo := Unroll.unit `i iter.val (k1Rb iter.val ++ [k1ProdIfSt sScope]) ::
                Unroll.unit `i nextIter.val (k1ProdLoopBody wScope wSem sScope) :: tail,
        signals := [`signal_buf], pending := none, terminal := none }
    let nextCur : Scale.Cursor :=
      { cur with names := k1PhaseNames (ph + 1) ++ k1ProdBaseNames r.val 1,
                 todo := (Unroll.unit `i nextIter.val
                   (k1Rb nextIter.val ++ [k1SyncStmt, k1ProdPutStmt, k1SyncStmt, k1ProdIfSt sScope])) :: tail }
    ∃ k,
      (∀ σ : DistState,
        ((Unroll.programWithPutBlock a.worker k1SignalRegion).segment (.ok cur)).run σ = some σ ∧
        ((Unroll.programWithPutBlock a.worker k1SignalRegion).segment (.ok cur)).reads σ = ∅ ∧
        ((Unroll.programWithPutBlock a.worker k1SignalRegion).segment (.ok cur)).writes σ = ∅ ∧
        (Unroll.programWithPutBlock a.worker k1SignalRegion).next (.ok cur) σ =
          .emitGroup ⟨a.threadAgent, SyncCut.half (k1ProdCta r.val) 2 ph, .noValue⟩ [] k) ∧
      ∀ vs, k vs = .ok nextCur := by
  intro a cur nextCur
  have hlu1 : cur.names.lookup `queue_offset = none := by
    rw [show cur.names = k1PhaseNames ph ++ k1ProdBaseNames r.val 1 from rfl,
      k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
  have hlu2 : cur.names.lookup `queue_repeat = none := by
    rw [show cur.names = k1PhaseNames ph ++ k1ProdBaseNames r.val 1 from rfl,
      k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
  have htx : cur.names.lookup `tx = some (.integer 1) := by
    rw [show cur.names = k1PhaseNames ph ++ k1ProdBaseNames r.val 1 from rfl,
      k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
  obtain ⟨k, hstepS, hk⟩ := k1_sync_step r 0 1 nextIter ph
    [k1ProdPutStmt, k1SyncStmt, k1ProdIfSt sScope] tail cur.names (k1ProdBaseNames r.val 1)
    (k1PhaseNames_userNames ph _ (userNames_prodBase r.val 1))
    (k1PhaseNames_loweringNames ph _ (loweringNames_prodBase r.val 1))
    (k1PhaseNames_threadsOf ph _) (k1PhaseNames_phaseOf ph _ rfl) hlu1 hlu2
  let sCur : Scale.Cursor :=
    { names := cur.names, fixed := k1Fixed, floats := none,
      todo := Unroll.unit `i nextIter.val (k1Rb nextIter.val ++
        k1SyncStmt :: [k1ProdPutStmt, k1SyncStmt, k1ProdIfSt sScope]) :: tail,
      signals := [`signal_buf], pending := none, terminal := none }
  have hcutS : Unroll.cutInWithPutBlock a.worker k1SignalRegion sCur (sCur.frame (.single default)) =
      .ok (.emitGroup ⟨a.threadAgent, SyncCut.half (k1ProdCta r.val) 2 ph, .noValue⟩ [] k) :=
    cutInWithPutBlock_of_unit_stop_next rfl rfl rfl (anyNested_k1Rb rfl) (stop_k1Rb (by omega) rfl rfl rfl)
      (hstepS (.single default)).2.2.2
  have hrb := run_k1Rb (ctx := a.worker) (f := cur.frame (.single default)) nextIter.isLt rfl rfl rfl hlu1 hlu2
  have hchkIn := checkWith_of_cutIn_unit (p := cur) rfl rfl rfl hcutS (unitHead_k1Rb (by omega) rfl rfl rfl) rfl (unitHead_invoke_none _ _) rfl rfl rfl hrb
  have hcutRes : Unroll.cutInWithPutBlock a.worker k1SignalRegion
      (Nested.resume cur sCur.todo) (cur.frame (.single default)) =
      .ok (.emitGroup ⟨a.threadAgent, SyncCut.half (k1ProdCta r.val) 2 ph, .noValue⟩ [] k) :=
    (cutInWith_eq_of_fields (p := Nested.resume cur sCur.todo) (q := sCur) rfl rfl rfl).trans hcutS
  have hchkOut : Unroll.checkWith Cursor.resolveCutWithPutBlock a.worker k1SignalRegion cur
      sCur.todo (cur.frame (.single default)) = .ok () := checkWith_of_cutIn_ok hcutRes
  have hss := scopeStop_k1Rb (ctx := a.worker) (h := cur.frame (.single default))
    (iter := nextIter.val) (r := [k1SyncStmt, k1ProdPutStmt, k1SyncStmt, k1ProdIfSt sScope])
    nextIter.isLt rfl rfl rfl hlu1 hlu2
  have hnest : Macro.anyNestedList (Scale.Cursor.site cur.signals) cur.code = Bool.true := by
    simp [cur, Scale.Cursor.code, Macro.anyNestedList, Macro.anyNested, Unroll.unit, k1Rb,
      k1ProdIfSt, k1ProdStStmt, Scale.Cursor.site]
  have hpure : pureStmts cur.signals cur.todo = Bool.true := by
    have hB1 : pureStmts [`signal_buf] (k1Rb iter.val ++ [k1ProdIfSt sScope]) = Bool.true := by
      simp [pureStmts, pureStmt, Scale.Cursor.site, pureVal, k1Rb, k1ProdIfSt, k1ProdStStmt]
    have hB2 : pureStmts [`signal_buf] (k1ProdLoopBody wScope wSem sScope) = Bool.true := by
      simp [pureStmts, pureStmt, Scale.Cursor.site, sync_threads_isSync, pureVal,
        k1ProdLoopBody, k1ProdIfWait, k1ProdWaitStmt, k1SyncStmt, k1ProdPutStmt, k1ProdIfSt, k1ProdStStmt]
    simp [cur, pureStmts, pureStmt_unit hB1, pureStmt_unit hB2, htail]
  have hstop2 : Unroll.stop [`signal_buf] (Unroll.unit `i nextIter.val (k1ProdLoopBody wScope wSem sScope)) = Bool.false :=
    stop_unit_prodBody nextIter.val wScope wSem sScope
  have hdyn2 : Unroll.dynamicCells? (Unroll.threadScalarCells a.worker.allocs) [`signal_buf]
      (Unroll.unit `i nextIter.val (k1ProdLoopBody wScope wSem sScope)) =
      some (⟨.serial, [⟨`i, .integer nextIter.val, .integer (nextIter.val + 1), .integer 1⟩],
             k1ProdLoopBody wScope wSem sScope⟩, `i, k1ProdLoopBody wScope wSem sScope) :=
    k1_unit_dynamicCells rfl nextIter.val (by simp [Macro.anyNestedList, Macro.anyNested, Unroll.stop, Scale.Cursor.site, k1ProdLoopBody, k1ProdIfWait, k1ProdWaitStmt])
  have hdp2 := k1_dynPlan_unit nextIter (k1ProdLoopBody wScope wSem sScope) (cur.frame (.single default)) rfl
  have hwb := k1_walk_prodBody a.worker (Unroll.checkWith Cursor.resolveCutWithPutBlock a.worker k1SignalRegion cur)
    wScope wSem sScope nextIter ⟨1, by omega⟩ (cur.frame (.single default)) rfl rfl hlu1 hlu2 htx
    (by simpa using hchkIn)
  have hrun0 : (Unroll.walkWithPutBlock a.worker k1SignalRegion cur).run (cur.frame (.single default)) =
      .ok (cur.frame (.single default), sCur.todo) := by
    have hcurP : cur.pending = none := rfl
    have hcurT : cur.todo = Unroll.unit `i iter.val (k1Rb iter.val ++ [k1ProdIfSt sScope]) ::
        Unroll.unit `i nextIter.val (k1ProdLoopBody wScope wSem sScope) :: tail := rfl
    have hcurS : cur.signals = [`signal_buf] := rfl
    unfold Unroll.walkWithPutBlock Unroll.walkWith
    rw [if_pos hnest, hcurP, hcurT, hcurS]
    simp only [LocalWord.writeback, Walk.seq, Walk.fx, Fx.seq, Fx.ok, Unroll.walkL,
      Bind.bind, Except.bind, k1ProdIfSt]
    rw [k1_walkS_ifSt_t1 a.worker _ (k1ProdStStmt sScope) rfl iter _ _ (cur.frame (.single default))
      rfl rfl hlu1 hlu2 htx (checkWith_nil (p := cur) rfl)]
    rw [walkS_unit]
    simp only [Unroll.plain, hstop2, Bool.false_eq_true, ↓reduceIte, hdyn2, Walk.cond, Fx.cond,
      hdp2, Unroll.dynK, Unroll.scopeW, Bind.bind, Except.bind, hwb]
    dsimp only [sCur] at hchkOut
    simp only [Nat.one_ne_zero, Unroll.iterCont, site_sync, rebinds_sync, List.isEmpty,
      Bool.and_true, Bool.true_or, ↓reduceIte, Walk.cond, enter_frame_eta, hss, Unroll.units,
      List.map_nil, List.nil_append, List.append_nil, Walk.leaf, hchkOut, Bind.bind, Except.bind,
      Functor.map, Except.map]
    rfl
  exact ⟨k, pure_walk_step rfl rfl hpure hnest hrun0 hcutRes, fun vs => by simpa [heven] using hk vs⟩

/-- Pure-walk step for `t = 1` consumer advancing from `iter` (skipping `if tx == 0`) into `nextIter`
and emitting `syncBump ph` (`ph` even). -/
private theorem k1_walk_next_iter_cons1 (r : Fin 2) (iter nextIter : Fin 4) (ph : Nat)
    (heven : ph % 2 = 0) (wScope wSem sScope : String)
    (tail : List Statement) (htail : pureStmts [`signal_buf] tail = Bool.true) :
    let a := k1ArgsVal r.val 1 1
    let cur : Scale.Cursor :=
      { names := k1PhaseNames ph ++ k1ConsBaseNames r.val 1, fixed := k1Fixed, floats := none,
        todo := Unroll.unit `i iter.val (k1Rb iter.val ++ [k1ConsIfSt sScope]) ::
                Unroll.unit `i nextIter.val (k1ConsLoopBody wScope wSem sScope) :: tail,
        signals := [`signal_buf], pending := none, terminal := none }
    let nextCur : Scale.Cursor :=
      { cur with names := k1PhaseNames (ph + 1) ++ k1ConsBaseNames r.val 1,
                 todo := (Unroll.unit `i nextIter.val
                   (k1Rb nextIter.val ++ [k1SyncStmt, k1ConsPutStmt, k1SyncStmt, k1ConsIfSt sScope])) :: tail }
    ∃ k,
      (∀ σ : DistState,
        ((Unroll.programWithPutBlock a.worker k1SignalRegion).segment (.ok cur)).run σ = some σ ∧
        ((Unroll.programWithPutBlock a.worker k1SignalRegion).segment (.ok cur)).reads σ = ∅ ∧
        ((Unroll.programWithPutBlock a.worker k1SignalRegion).segment (.ok cur)).writes σ = ∅ ∧
        (Unroll.programWithPutBlock a.worker k1SignalRegion).next (.ok cur) σ =
          .emitGroup ⟨a.threadAgent, SyncCut.half (k1ConsCta r.val) 2 ph, .noValue⟩ [] k) ∧
      ∀ vs, k vs = .ok nextCur := by
  intro a cur nextCur
  have hlu1 : cur.names.lookup `queue_offset = none := by
    rw [show cur.names = k1PhaseNames ph ++ k1ConsBaseNames r.val 1 from rfl,
      k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
  have hlu2 : cur.names.lookup `queue_repeat = none := by
    rw [show cur.names = k1PhaseNames ph ++ k1ConsBaseNames r.val 1 from rfl,
      k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
  have htx : cur.names.lookup `tx = some (.integer 1) := by
    rw [show cur.names = k1PhaseNames ph ++ k1ConsBaseNames r.val 1 from rfl,
      k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
  obtain ⟨k, hstepS, hk⟩ := k1_sync_step r 1 1 nextIter ph
    [k1ConsPutStmt, k1SyncStmt, k1ConsIfSt sScope] tail cur.names (k1ConsBaseNames r.val 1)
    (k1PhaseNames_userNames ph _ (userNames_consBase r.val 1))
    (k1PhaseNames_loweringNames ph _ (loweringNames_consBase r.val 1))
    (k1PhaseNames_threadsOf ph _) (k1PhaseNames_phaseOf ph _ rfl) hlu1 hlu2
  let sCur : Scale.Cursor :=
    { names := cur.names, fixed := k1Fixed, floats := none,
      todo := Unroll.unit `i nextIter.val (k1Rb nextIter.val ++
        k1SyncStmt :: [k1ConsPutStmt, k1SyncStmt, k1ConsIfSt sScope]) :: tail,
      signals := [`signal_buf], pending := none, terminal := none }
  have hcutS : Unroll.cutInWithPutBlock a.worker k1SignalRegion sCur (sCur.frame (.single default)) =
      .ok (.emitGroup ⟨a.threadAgent, SyncCut.half (k1ConsCta r.val) 2 ph, .noValue⟩ [] k) :=
    cutInWithPutBlock_of_unit_stop_next rfl rfl rfl (anyNested_k1Rb rfl) (stop_k1Rb (by omega) rfl rfl rfl)
      (hstepS (.single default)).2.2.2
  have hrb := run_k1Rb (ctx := a.worker) (f := cur.frame (.single default)) nextIter.isLt rfl rfl rfl hlu1 hlu2
  have hchkIn := checkWith_of_cutIn_unit (p := cur) rfl rfl rfl hcutS (unitHead_k1Rb (by omega) rfl rfl rfl) rfl (unitHead_invoke_none _ _) rfl rfl rfl hrb
  have hcutRes : Unroll.cutInWithPutBlock a.worker k1SignalRegion
      (Nested.resume cur sCur.todo) (cur.frame (.single default)) =
      .ok (.emitGroup ⟨a.threadAgent, SyncCut.half (k1ConsCta r.val) 2 ph, .noValue⟩ [] k) :=
    (cutInWith_eq_of_fields (p := Nested.resume cur sCur.todo) (q := sCur) rfl rfl rfl).trans hcutS
  have hchkOut : Unroll.checkWith Cursor.resolveCutWithPutBlock a.worker k1SignalRegion cur
      sCur.todo (cur.frame (.single default)) = .ok () := checkWith_of_cutIn_ok hcutRes
  have hss := scopeStop_k1Rb (ctx := a.worker) (h := cur.frame (.single default))
    (iter := nextIter.val) (r := [k1SyncStmt, k1ConsPutStmt, k1SyncStmt, k1ConsIfSt sScope])
    nextIter.isLt rfl rfl rfl hlu1 hlu2
  have hnest : Macro.anyNestedList (Scale.Cursor.site cur.signals) cur.code = Bool.true := by
    simp [cur, Scale.Cursor.code, Macro.anyNestedList, Macro.anyNested, Unroll.unit, k1Rb,
      k1ConsIfSt, k1ConsStStmt, Scale.Cursor.site]
  have hpure : pureStmts cur.signals cur.todo = Bool.true := by
    have hB1 : pureStmts [`signal_buf] (k1Rb iter.val ++ [k1ConsIfSt sScope]) = Bool.true := by
      simp [pureStmts, pureStmt, Scale.Cursor.site, pureVal, k1Rb, k1ConsIfSt, k1ConsStStmt]
    have hB2 : pureStmts [`signal_buf] (k1ConsLoopBody wScope wSem sScope) = Bool.true := by
      simp [pureStmts, pureStmt, Scale.Cursor.site, sync_threads_isSync, pureVal,
        k1ConsLoopBody, k1ConsIfWait, k1ConsWaitStmt, k1SyncStmt, k1ConsPutStmt, k1ConsIfSt, k1ConsStStmt]
    simp [cur, pureStmts, pureStmt_unit hB1, pureStmt_unit hB2, htail]
  have hstop2 : Unroll.stop [`signal_buf] (Unroll.unit `i nextIter.val (k1ConsLoopBody wScope wSem sScope)) = Bool.false :=
    stop_unit_consBody nextIter.val wScope wSem sScope
  have hdyn2 : Unroll.dynamicCells? (Unroll.threadScalarCells a.worker.allocs) [`signal_buf]
      (Unroll.unit `i nextIter.val (k1ConsLoopBody wScope wSem sScope)) =
      some (⟨.serial, [⟨`i, .integer nextIter.val, .integer (nextIter.val + 1), .integer 1⟩],
             k1ConsLoopBody wScope wSem sScope⟩, `i, k1ConsLoopBody wScope wSem sScope) :=
    k1_unit_dynamicCells rfl nextIter.val (by simp [Macro.anyNestedList, Macro.anyNested, Unroll.stop, Scale.Cursor.site, k1ConsLoopBody, k1ConsIfWait, k1ConsWaitStmt])
  have hdp2 := k1_dynPlan_unit nextIter (k1ConsLoopBody wScope wSem sScope) (cur.frame (.single default)) rfl
  have hwb := k1_walk_consBody a.worker (Unroll.checkWith Cursor.resolveCutWithPutBlock a.worker k1SignalRegion cur)
    wScope wSem sScope nextIter ⟨1, by omega⟩ (cur.frame (.single default)) rfl rfl hlu1 hlu2 htx
    (by simpa using hchkIn)
  have hrun0 : (Unroll.walkWithPutBlock a.worker k1SignalRegion cur).run (cur.frame (.single default)) =
      .ok (cur.frame (.single default), sCur.todo) := by
    have hcurP : cur.pending = none := rfl
    have hcurT : cur.todo = Unroll.unit `i iter.val (k1Rb iter.val ++ [k1ConsIfSt sScope]) ::
        Unroll.unit `i nextIter.val (k1ConsLoopBody wScope wSem sScope) :: tail := rfl
    have hcurS : cur.signals = [`signal_buf] := rfl
    unfold Unroll.walkWithPutBlock Unroll.walkWith
    rw [if_pos hnest, hcurP, hcurT, hcurS]
    simp only [LocalWord.writeback, Walk.seq, Walk.fx, Fx.seq, Fx.ok, Unroll.walkL,
      Bind.bind, Except.bind, k1ConsIfSt]
    rw [k1_walkS_ifSt_t1 a.worker _ (k1ConsStStmt sScope) rfl iter _ _ (cur.frame (.single default))
      rfl rfl hlu1 hlu2 htx (checkWith_nil (p := cur) rfl)]
    rw [walkS_unit]
    simp only [Unroll.plain, hstop2, Bool.false_eq_true, ↓reduceIte, hdyn2, Walk.cond, Fx.cond,
      hdp2, Unroll.dynK, Unroll.scopeW, Bind.bind, Except.bind, hwb]
    dsimp only [sCur] at hchkOut
    simp only [Nat.one_ne_zero, Unroll.iterCont, site_sync, rebinds_sync, List.isEmpty,
      Bool.and_true, Bool.true_or, ↓reduceIte, Walk.cond, enter_frame_eta, hss, Unroll.units,
      List.map_nil, List.nil_append, List.append_nil, Walk.leaf, hchkOut, Bind.bind, Except.bind,
      Functor.map, Except.map]
    rfl
  exact ⟨k, pure_walk_step rfl rfl hpure hnest hrun0 hcutRes, fun vs => by simpa [heven] using hk vs⟩

/-! ### Iteration-body `Follows` compositions (all 4 roles, all 4 iterations) -/

/-- Producer `t = 0`: from right after `wait_eq` of `iter` through `sync1`, `put_block`, `sync2`, `st`
to the end-of-iteration cursor `Unroll.unit `i iter (k1Rb iter) :: tail`. -/
private theorem k1_prod0_postWait_follows (r : Fin 2) (iter : Fin 4)
    (_wScope _wSem sScope : String) (sm : Dist.Mode)
    (hsm : ∀ ag p, Mem.lower .tileScale71e7145 .st sScope "release" (MemCut.args ag p) =
      some (.lanes [[.access .store p sm]]))
    (tail : List Statement) (htail : pureStmts [`signal_buf] tail = Bool.true)
    (restActs : List K1Act)
    (hcont : Follows (Unroll.programWithPutBlock (k1ArgsVal r.val 0 0).worker k1SignalRegion)
      (.thread ⟨r.val, [0]⟩ 0 0)
      (.ok { names := k1PhaseNames (4 * iter.val + 4) ++ k1ProdBaseNames r.val 0,
             fixed := k1Fixed, floats := none,
             todo := Unroll.unit `i iter.val (k1Rb iter.val) :: tail,
             signals := [`signal_buf], pending := none, terminal := none })
      restActs none) :
    Follows (Unroll.programWithPutBlock (k1ArgsVal r.val 0 0).worker k1SignalRegion)
      (.thread ⟨r.val, [0]⟩ 0 0)
      (.ok { names := k1ProdNames (4 * iter.val) r.val 0,
             fixed := k1Fixed, floats := none,
             todo := Unroll.unit `i iter.val
               (k1Rb iter.val ++ [k1SyncStmt, k1ProdPutStmt, k1SyncStmt, k1ProdIfSt sScope]) :: tail,
             signals := [`signal_buf], pending := none, terminal := none })
      ([.syncBump (k1ProdCta r.val) (4 * iter.val),
        .syncWait (k1ProdCta r.val) (4 * iter.val + 1)] ++
       k1ProdPutActs r.val 0 iter.val ++
       [.syncBump (k1ProdCta r.val) (4 * iter.val + 2),
        .syncWait (k1ProdCta r.val) (4 * iter.val + 3),
        .storeSig (sigAddr ((r.val + 1) % 2) (iter.val % 2)) (iter.val / 2 * 2 + 1) sm] ++
       restActs) none := by
  have hta : (k1ArgsVal r.val 0 0).threadAgent = .thread ⟨r.val, [0]⟩ 0 0 := k1ArgsVal_agent r 0 0
  have hev0 : (4 * iter.val) % 2 = 0 := by omega
  have hod1 : (4 * iter.val + 1) % 2 ≠ 0 := by omega
  have hev2 : (4 * iter.val + 2) % 2 = 0 := by omega
  have hod3 : (4 * iter.val + 3) % 2 ≠ 0 := by omega
  obtain ⟨k0, hs0, hk0⟩ := k1_sync_step r 0 0 iter (4 * iter.val)
    [k1ProdPutStmt, k1SyncStmt, k1ProdIfSt sScope] tail
    (k1ProdNames (4 * iter.val) r.val 0) (k1ProdBaseNames r.val 0)
    (k1ProdNames_userNames _ _ _) (k1ProdNames_loweringNames _ _ _)
    (k1ProdNames_threadsOf _ _ _) (k1ProdNames_phaseOf _ _ _)
    (k1ProdNames_lookup_qo _ _ _) (k1ProdNames_lookup_qr _ _ _)
  simp only [List.cons_append, List.nil_append, List.append_assoc]
  refine Follows.stepNonLoad ⟨rfl, rfl⟩ (fun _ h => by cases h)
    (by rw [← hta]; exact hs0) fun vs => ?_
  rw [hk0 vs]; simp only [hev0, ↓reduceIte]
  obtain ⟨k1, hs1, hk1⟩ := k1_sync_step r 0 0 iter (4 * iter.val + 1)
    [k1ProdPutStmt, k1SyncStmt, k1ProdIfSt sScope] tail
    (k1PhaseNames (4 * iter.val + 1) ++ k1ProdBaseNames r.val 0) (k1ProdBaseNames r.val 0)
    (k1PhaseNames_userNames _ _ (userNames_prodBase _ _))
    (k1PhaseNames_loweringNames _ _ (loweringNames_prodBase _ _))
    (k1PhaseNames_threadsOf _ _) (k1PhaseNames_phaseOf _ _ rfl)
    (by rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl)
    (by rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl)
  refine Follows.stepNonLoad ⟨rfl, rfl⟩ (fun _ h => by cases h)
    (by rw [← hta]; exact hs1) fun vs => ?_
  rw [hk1 vs]; simp only [hod1, ↓reduceIte]
  refine k1_prod_put_follows r 0 iter (4 * iter.val + 2) [k1SyncStmt, k1ProdIfSt sScope] tail _ ?_
  simp only [Fin.val_zero]
  obtain ⟨k2, hs2, hk2⟩ := k1_sync_step r 0 0 iter (4 * iter.val + 2)
    [k1ProdIfSt sScope] tail
    (k1PhaseNames (4 * iter.val + 2) ++ k1ProdBaseNames r.val 0) (k1ProdBaseNames r.val 0)
    (k1PhaseNames_userNames _ _ (userNames_prodBase _ _))
    (k1PhaseNames_loweringNames _ _ (loweringNames_prodBase _ _))
    (k1PhaseNames_threadsOf _ _) (k1PhaseNames_phaseOf _ _ rfl)
    (by rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl)
    (by rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl)
  refine Follows.stepNonLoad ⟨rfl, rfl⟩ (fun _ h => by cases h)
    (by rw [← hta]; exact hs2) fun vs => ?_
  rw [hk2 vs]; simp only [hev2, ↓reduceIte]
  obtain ⟨k3, hs3, hk3⟩ := k1_sync_step r 0 0 iter (4 * iter.val + 3)
    [k1ProdIfSt sScope] tail
    (k1PhaseNames (4 * iter.val + 3) ++ k1ProdBaseNames r.val 0) (k1ProdBaseNames r.val 0)
    (k1PhaseNames_userNames _ _ (userNames_prodBase _ _))
    (k1PhaseNames_loweringNames _ _ (loweringNames_prodBase _ _))
    (k1PhaseNames_threadsOf _ _) (k1PhaseNames_phaseOf _ _ rfl)
    (by rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl)
    (by rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl)
  refine Follows.stepNonLoad ⟨rfl, rfl⟩ (fun _ h => by cases h)
    (by rw [← hta]; exact hs3) fun vs => ?_
  rw [hk3 vs]; simp only [hod3, ↓reduceIte]
  obtain ⟨k4, hs4, hk4⟩ := k1_walk_to_st_prod r iter (4 * iter.val + 4) sScope sm hsm tail htail
  refine Follows.stepNonLoad ⟨rfl, rfl⟩ (fun _ h => by cases h)
    (by rw [← hta]; exact hs4) fun vs => ?_
  rw [hk4 vs]; exact hcont

/-- Consumer `t = 0`: from right after `wait_eq` of `iter` through `sync1`, `put_block`, `sync2`, `st`
to the end-of-iteration cursor `Unroll.unit `i iter (k1Rb iter) :: tail`. -/
private theorem k1_cons0_postWait_follows (r : Fin 2) (iter : Fin 4)
    (_wScope _wSem sScope : String) (sm : Dist.Mode)
    (hsm : ∀ ag p, Mem.lower .tileScale71e7145 .st sScope "release" (MemCut.args ag p) =
      some (.lanes [[.access .store p sm]]))
    (tail : List Statement) (htail : pureStmts [`signal_buf] tail = Bool.true)
    (restActs : List K1Act)
    (hcont : Follows (Unroll.programWithPutBlock (k1ArgsVal r.val 1 0).worker k1SignalRegion)
      (.thread ⟨r.val, [1]⟩ 0 0)
      (.ok { names := k1PhaseNames (4 * iter.val + 4) ++ k1ConsBaseNames r.val 0,
             fixed := k1Fixed, floats := none,
             todo := Unroll.unit `i iter.val (k1Rb iter.val) :: tail,
             signals := [`signal_buf], pending := none, terminal := none })
      restActs none) :
    Follows (Unroll.programWithPutBlock (k1ArgsVal r.val 1 0).worker k1SignalRegion)
      (.thread ⟨r.val, [1]⟩ 0 0)
      (.ok { names := k1ConsNames (4 * iter.val) r.val 0,
             fixed := k1Fixed, floats := none,
             todo := Unroll.unit `i iter.val
               (k1Rb iter.val ++ [k1SyncStmt, k1ConsPutStmt, k1SyncStmt, k1ConsIfSt sScope]) :: tail,
             signals := [`signal_buf], pending := none, terminal := none })
      ([.syncBump (k1ConsCta r.val) (4 * iter.val),
        .syncWait (k1ConsCta r.val) (4 * iter.val + 1)] ++
       k1ConsPutActs r.val 0 iter.val ++
       [.syncBump (k1ConsCta r.val) (4 * iter.val + 2),
        .syncWait (k1ConsCta r.val) (4 * iter.val + 3),
        .storeSig (sigAddr r.val (iter.val % 2)) (iter.val / 2 * 2 + 2) sm] ++
       restActs) none := by
  have hta : (k1ArgsVal r.val 1 0).threadAgent = .thread ⟨r.val, [1]⟩ 0 0 := k1ArgsVal_agent r 1 0
  have hev0 : (4 * iter.val) % 2 = 0 := by omega
  have hod1 : (4 * iter.val + 1) % 2 ≠ 0 := by omega
  have hev2 : (4 * iter.val + 2) % 2 = 0 := by omega
  have hod3 : (4 * iter.val + 3) % 2 ≠ 0 := by omega
  obtain ⟨k0, hs0, hk0⟩ := k1_sync_step r 1 0 iter (4 * iter.val)
    [k1ConsPutStmt, k1SyncStmt, k1ConsIfSt sScope] tail
    (k1ConsNames (4 * iter.val) r.val 0) (k1ConsBaseNames r.val 0)
    (k1ConsNames_userNames _ _ _) (k1ConsNames_loweringNames _ _ _)
    (k1ConsNames_threadsOf _ _ _) (k1ConsNames_phaseOf _ _ _)
    (k1ConsNames_lookup_qo _ _ _) (k1ConsNames_lookup_qr _ _ _)
  simp only [List.cons_append, List.nil_append, List.append_assoc]
  refine Follows.stepNonLoad ⟨rfl, rfl⟩ (fun _ h => by cases h)
    (by rw [← hta]; exact hs0) fun vs => ?_
  rw [hk0 vs]; simp only [hev0, ↓reduceIte]
  obtain ⟨k1, hs1, hk1⟩ := k1_sync_step r 1 0 iter (4 * iter.val + 1)
    [k1ConsPutStmt, k1SyncStmt, k1ConsIfSt sScope] tail
    (k1PhaseNames (4 * iter.val + 1) ++ k1ConsBaseNames r.val 0) (k1ConsBaseNames r.val 0)
    (k1PhaseNames_userNames _ _ (userNames_consBase _ _))
    (k1PhaseNames_loweringNames _ _ (loweringNames_consBase _ _))
    (k1PhaseNames_threadsOf _ _) (k1PhaseNames_phaseOf _ _ rfl)
    (by rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl)
    (by rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl)
  refine Follows.stepNonLoad ⟨rfl, rfl⟩ (fun _ h => by cases h)
    (by rw [← hta]; exact hs1) fun vs => ?_
  rw [hk1 vs]; simp only [hod1, ↓reduceIte]
  refine k1_cons_put_follows r 0 iter (4 * iter.val + 2) [k1SyncStmt, k1ConsIfSt sScope] tail _ ?_
  simp only [Fin.val_zero]
  obtain ⟨k2, hs2, hk2⟩ := k1_sync_step r 1 0 iter (4 * iter.val + 2)
    [k1ConsIfSt sScope] tail
    (k1PhaseNames (4 * iter.val + 2) ++ k1ConsBaseNames r.val 0) (k1ConsBaseNames r.val 0)
    (k1PhaseNames_userNames _ _ (userNames_consBase _ _))
    (k1PhaseNames_loweringNames _ _ (loweringNames_consBase _ _))
    (k1PhaseNames_threadsOf _ _) (k1PhaseNames_phaseOf _ _ rfl)
    (by rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl)
    (by rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl)
  refine Follows.stepNonLoad ⟨rfl, rfl⟩ (fun _ h => by cases h)
    (by rw [← hta]; exact hs2) fun vs => ?_
  rw [hk2 vs]; simp only [hev2, ↓reduceIte]
  obtain ⟨k3, hs3, hk3⟩ := k1_sync_step r 1 0 iter (4 * iter.val + 3)
    [k1ConsIfSt sScope] tail
    (k1PhaseNames (4 * iter.val + 3) ++ k1ConsBaseNames r.val 0) (k1ConsBaseNames r.val 0)
    (k1PhaseNames_userNames _ _ (userNames_consBase _ _))
    (k1PhaseNames_loweringNames _ _ (loweringNames_consBase _ _))
    (k1PhaseNames_threadsOf _ _) (k1PhaseNames_phaseOf _ _ rfl)
    (by rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl)
    (by rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl)
  refine Follows.stepNonLoad ⟨rfl, rfl⟩ (fun _ h => by cases h)
    (by rw [← hta]; exact hs3) fun vs => ?_
  rw [hk3 vs]; simp only [hod3, ↓reduceIte]
  obtain ⟨k4, hs4, hk4⟩ := k1_walk_to_st_cons r iter (4 * iter.val + 4) sScope sm hsm tail htail
  refine Follows.stepNonLoad ⟨rfl, rfl⟩ (fun _ h => by cases h)
    (by rw [← hta]; exact hs4) fun vs => ?_
  rw [hk4 vs]; exact hcont

/-- Producer `t = 1`: from right after `syncBump (4 * iter)` through `syncWait`, `put_block`, `sync2`
to the end-of-iteration cursor `Unroll.unit `i iter (k1Rb iter ++ [k1ProdIfSt sScope]) :: tail`. -/
private theorem k1_prod1_postBump_follows (r : Fin 2) (iter : Fin 4)
    (sScope : String) (tail : List Statement) (restActs : List K1Act)
    (hcont : Follows (Unroll.programWithPutBlock (k1ArgsVal r.val 0 1).worker k1SignalRegion)
      (.thread ⟨r.val, [0]⟩ 0 1)
      (.ok { names := k1PhaseNames (4 * iter.val + 4) ++ k1ProdBaseNames r.val 1,
             fixed := k1Fixed, floats := none,
             todo := Unroll.unit `i iter.val (k1Rb iter.val ++ [k1ProdIfSt sScope]) :: tail,
             signals := [`signal_buf], pending := none, terminal := none })
      restActs none) :
    Follows (Unroll.programWithPutBlock (k1ArgsVal r.val 0 1).worker k1SignalRegion)
      (.thread ⟨r.val, [0]⟩ 0 1)
      (.ok { names := k1PhaseNames (4 * iter.val + 1) ++ k1ProdBaseNames r.val 1,
             fixed := k1Fixed, floats := none,
             todo := Unroll.unit `i iter.val
               (k1Rb iter.val ++ [k1SyncStmt, k1ProdPutStmt, k1SyncStmt, k1ProdIfSt sScope]) :: tail,
             signals := [`signal_buf], pending := none, terminal := none })
      ([.syncWait (k1ProdCta r.val) (4 * iter.val + 1)] ++
       k1ProdPutActs r.val 1 iter.val ++
       [.syncBump (k1ProdCta r.val) (4 * iter.val + 2),
        .syncWait (k1ProdCta r.val) (4 * iter.val + 3)] ++
       restActs) none := by
  have hta : (k1ArgsVal r.val 0 1).threadAgent = .thread ⟨r.val, [0]⟩ 0 1 := k1ArgsVal_agent r 0 1
  have hod1 : (4 * iter.val + 1) % 2 ≠ 0 := by omega
  have hev2 : (4 * iter.val + 2) % 2 = 0 := by omega
  have hod3 : (4 * iter.val + 3) % 2 ≠ 0 := by omega
  simp only [List.cons_append, List.nil_append, List.append_assoc]
  obtain ⟨k1, hs1, hk1⟩ := k1_sync_step r 0 1 iter (4 * iter.val + 1)
    [k1ProdPutStmt, k1SyncStmt, k1ProdIfSt sScope] tail
    (k1PhaseNames (4 * iter.val + 1) ++ k1ProdBaseNames r.val 1) (k1ProdBaseNames r.val 1)
    (k1PhaseNames_userNames _ _ (userNames_prodBase _ _))
    (k1PhaseNames_loweringNames _ _ (loweringNames_prodBase _ _))
    (k1PhaseNames_threadsOf _ _) (k1PhaseNames_phaseOf _ _ rfl)
    (by rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl)
    (by rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl)
  refine Follows.stepNonLoad ⟨rfl, rfl⟩ (fun _ h => by cases h)
    (by rw [← hta]; exact hs1) fun vs => ?_
  rw [hk1 vs]; simp only [hod1, ↓reduceIte]
  refine k1_prod_put_follows r 1 iter (4 * iter.val + 2) [k1SyncStmt, k1ProdIfSt sScope] tail _ ?_
  simp only [Fin.val_one]
  obtain ⟨k2, hs2, hk2⟩ := k1_sync_step r 0 1 iter (4 * iter.val + 2)
    [k1ProdIfSt sScope] tail
    (k1PhaseNames (4 * iter.val + 2) ++ k1ProdBaseNames r.val 1) (k1ProdBaseNames r.val 1)
    (k1PhaseNames_userNames _ _ (userNames_prodBase _ _))
    (k1PhaseNames_loweringNames _ _ (loweringNames_prodBase _ _))
    (k1PhaseNames_threadsOf _ _) (k1PhaseNames_phaseOf _ _ rfl)
    (by rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl)
    (by rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl)
  refine Follows.stepNonLoad ⟨rfl, rfl⟩ (fun _ h => by cases h)
    (by rw [← hta]; exact hs2) fun vs => ?_
  rw [hk2 vs]; simp only [hev2, ↓reduceIte]
  obtain ⟨k3, hs3, hk3⟩ := k1_sync_step r 0 1 iter (4 * iter.val + 3)
    [k1ProdIfSt sScope] tail
    (k1PhaseNames (4 * iter.val + 3) ++ k1ProdBaseNames r.val 1) (k1ProdBaseNames r.val 1)
    (k1PhaseNames_userNames _ _ (userNames_prodBase _ _))
    (k1PhaseNames_loweringNames _ _ (loweringNames_prodBase _ _))
    (k1PhaseNames_threadsOf _ _) (k1PhaseNames_phaseOf _ _ rfl)
    (by rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl)
    (by rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl)
  refine Follows.stepNonLoad ⟨rfl, rfl⟩ (fun _ h => by cases h)
    (by rw [← hta]; exact hs3) fun vs => ?_
  rw [hk3 vs]; simp only [hod3, ↓reduceIte]
  exact hcont

/-- Consumer `t = 1`: from right after `syncBump (4 * iter)` through `syncWait`, `put_block`, `sync2`
to the end-of-iteration cursor `Unroll.unit `i iter (k1Rb iter ++ [k1ConsIfSt sScope]) :: tail`. -/
private theorem k1_cons1_postBump_follows (r : Fin 2) (iter : Fin 4)
    (sScope : String) (tail : List Statement) (restActs : List K1Act)
    (hcont : Follows (Unroll.programWithPutBlock (k1ArgsVal r.val 1 1).worker k1SignalRegion)
      (.thread ⟨r.val, [1]⟩ 0 1)
      (.ok { names := k1PhaseNames (4 * iter.val + 4) ++ k1ConsBaseNames r.val 1,
             fixed := k1Fixed, floats := none,
             todo := Unroll.unit `i iter.val (k1Rb iter.val ++ [k1ConsIfSt sScope]) :: tail,
             signals := [`signal_buf], pending := none, terminal := none })
      restActs none) :
    Follows (Unroll.programWithPutBlock (k1ArgsVal r.val 1 1).worker k1SignalRegion)
      (.thread ⟨r.val, [1]⟩ 0 1)
      (.ok { names := k1PhaseNames (4 * iter.val + 1) ++ k1ConsBaseNames r.val 1,
             fixed := k1Fixed, floats := none,
             todo := Unroll.unit `i iter.val
               (k1Rb iter.val ++ [k1SyncStmt, k1ConsPutStmt, k1SyncStmt, k1ConsIfSt sScope]) :: tail,
             signals := [`signal_buf], pending := none, terminal := none })
      ([.syncWait (k1ConsCta r.val) (4 * iter.val + 1)] ++
       k1ConsPutActs r.val 1 iter.val ++
       [.syncBump (k1ConsCta r.val) (4 * iter.val + 2),
        .syncWait (k1ConsCta r.val) (4 * iter.val + 3)] ++
       restActs) none := by
  have hta : (k1ArgsVal r.val 1 1).threadAgent = .thread ⟨r.val, [1]⟩ 0 1 := k1ArgsVal_agent r 1 1
  have hod1 : (4 * iter.val + 1) % 2 ≠ 0 := by omega
  have hev2 : (4 * iter.val + 2) % 2 = 0 := by omega
  have hod3 : (4 * iter.val + 3) % 2 ≠ 0 := by omega
  simp only [List.cons_append, List.nil_append, List.append_assoc]
  obtain ⟨k1, hs1, hk1⟩ := k1_sync_step r 1 1 iter (4 * iter.val + 1)
    [k1ConsPutStmt, k1SyncStmt, k1ConsIfSt sScope] tail
    (k1PhaseNames (4 * iter.val + 1) ++ k1ConsBaseNames r.val 1) (k1ConsBaseNames r.val 1)
    (k1PhaseNames_userNames _ _ (userNames_consBase _ _))
    (k1PhaseNames_loweringNames _ _ (loweringNames_consBase _ _))
    (k1PhaseNames_threadsOf _ _) (k1PhaseNames_phaseOf _ _ rfl)
    (by rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl)
    (by rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl)
  refine Follows.stepNonLoad ⟨rfl, rfl⟩ (fun _ h => by cases h)
    (by rw [← hta]; exact hs1) fun vs => ?_
  rw [hk1 vs]; simp only [hod1, ↓reduceIte]
  refine k1_cons_put_follows r 1 iter (4 * iter.val + 2) [k1SyncStmt, k1ConsIfSt sScope] tail _ ?_
  simp only [Fin.val_one]
  obtain ⟨k2, hs2, hk2⟩ := k1_sync_step r 1 1 iter (4 * iter.val + 2)
    [k1ConsIfSt sScope] tail
    (k1PhaseNames (4 * iter.val + 2) ++ k1ConsBaseNames r.val 1) (k1ConsBaseNames r.val 1)
    (k1PhaseNames_userNames _ _ (userNames_consBase _ _))
    (k1PhaseNames_loweringNames _ _ (loweringNames_consBase _ _))
    (k1PhaseNames_threadsOf _ _) (k1PhaseNames_phaseOf _ _ rfl)
    (by rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl)
    (by rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl)
  refine Follows.stepNonLoad ⟨rfl, rfl⟩ (fun _ h => by cases h)
    (by rw [← hta]; exact hs2) fun vs => ?_
  rw [hk2 vs]; simp only [hev2, ↓reduceIte]
  obtain ⟨k3, hs3, hk3⟩ := k1_sync_step r 1 1 iter (4 * iter.val + 3)
    [k1ConsIfSt sScope] tail
    (k1PhaseNames (4 * iter.val + 3) ++ k1ConsBaseNames r.val 1) (k1ConsBaseNames r.val 1)
    (k1PhaseNames_userNames _ _ (userNames_consBase _ _))
    (k1PhaseNames_loweringNames _ _ (loweringNames_consBase _ _))
    (k1PhaseNames_threadsOf _ _) (k1PhaseNames_phaseOf _ _ rfl)
    (by rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl)
    (by rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl)
  refine Follows.stepNonLoad ⟨rfl, rfl⟩ (fun _ h => by cases h)
    (by rw [← hta]; exact hs3) fun vs => ?_
  rw [hk3 vs]; simp only [hod3, ↓reduceIte]
  exact hcont

/-! ### Prelude lowering & full 4-iteration `Follows` for all 8 threads -/

/-- Query-lowered body produced by `ScaleArgs.initialCursor` for `(r, t)`. -/
def k1LoweredBody (r t : Nat) (wScope wSem sScope : String) : List Statement :=
  [MemCut.declareRanks 2,
   SyncCut.declareThreads 2,
   .assign (.variable `rank) (.integer r),
   .assign (.variable `num_ranks) (.integer 2),
   .assign (.variable `tx) (.integer t),
   .branch (.binary .lt (.ident `pid) (.integer 1))
     [.assign (.variable `peer_rank) (.binary .mod (.binary .add (.ident `rank) (.integer 1)) (.ident `num_ranks)),
      .loop [`i] `T.serial [.pos (.ident `pid), .pos (.integer 4), .pos (.integer 1)]
        (k1ProdLoopBody wScope wSem sScope)]
     [.assign (.variable `cid) (.binary .sub (.ident `pid) (.integer 1)),
      .loop [`i] `T.serial [.pos (.ident `cid), .pos (.integer 4), .pos (.integer 1)]
        (k1ConsLoopBody wScope wSem sScope)]]

/-- Exact starting cursor of `Unroll.threadLaunchWithPutBlock` for `(r, pid, t)`. -/
def k1StartCursor (r pid t : Nat) (wScope wSem sScope : String) : Scale.Cursor where
  names := (`pid, .integer pid) :: (k1ArgsVal r pid t).tensors
  fixed := k1Fixed
  floats := none
  todo := k1LoweredBody r t wScope wSem sScope
  signals := [`signal_buf]
  pending := none
  terminal := none

private theorem k1_step_assign_lit (f : Expr.Frame) (x : Name) (v : Nat)
    (hv : v < 2147483648)
    (hnf : f.fixed.contains x = Bool.false) (hlu : f.names.lookup x = none) :
    Expr.step f (.assign (.variable x) (.integer v)) =
      .ok { f with names := (x, .integer v) :: f.names } := by
  have he : Expr.eval f (.integer v) = .ok (.integer v) := by
    rw [Expr.eval.eq_def]; simp [hv]; rfl
  simp only [Expr.step, he, Bind.bind, Except.bind]
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.assign
  have hnf' : ¬ (x ∈ f.fixed) := by simpa using hnf
  simp [hnf', hlu]; rfl

private theorem lowerBody_k1ProdLoopBody (a : ScaleArgs) (wScope wSem sScope : String) :
    lowerBody a (k1ProdLoopBody wScope wSem sScope) = .ok (k1ProdLoopBody wScope wSem sScope) := by
  simp [k1ProdLoopBody, k1ProdIfWait, k1ProdWaitStmt, k1SyncStmt, k1ProdPutStmt, k1ProdIfSt, k1ProdStStmt,
    lowerBody, lowerStmt, lowerPlace, lowerScaleQueries, lowerScaleQueriesArgs, lowerScaleQueriesIndices,
    isScaleScalarQuery, Bind.bind, Except.bind, Pure.pure, Except.pure]

private theorem lowerBody_k1ConsLoopBody (a : ScaleArgs) (wScope wSem sScope : String) :
    lowerBody a (k1ConsLoopBody wScope wSem sScope) = .ok (k1ConsLoopBody wScope wSem sScope) := by
  simp [k1ConsLoopBody, k1ConsIfWait, k1ConsWaitStmt, k1SyncStmt, k1ConsPutStmt, k1ConsIfSt, k1ConsStStmt,
    lowerBody, lowerStmt, lowerPlace, lowerScaleQueries, lowerScaleQueriesArgs, lowerScaleQueriesIndices,
    isScaleScalarQuery, Bind.bind, Except.bind, Pure.pure, Except.pure]

private theorem k1_unrollStart_initialCursor (r pid t : Fin 2) (σ : DistState) (hσ : σ.numRanks = 2)
    (wScope wSem sScope : String) :
    Unroll.unrollStart <$> (k1ArgsVal r.val pid.val t.val).initialCursor σ
      (k1ParamBody wScope wSem sScope) [`signal_buf] none =
      .ok (k1StartCursor r.val pid.val t.val wScope wSem sScope) := by
  have hvalid : (k1ArgsVal r.val pid.val t.val).valid = Bool.true := by
    rcases r with ⟨rv, hrv⟩; rcases pid with ⟨pv, hpv⟩; rcases t with ⟨tv, htv⟩
    interval_cases rv <;> interval_cases pv <;> interval_cases tv <;> rfl
  have htf : (k1ArgsVal r.val pid.val t.val).toExecFrame σ none =
      .ok ⟨σ, (`pid, .integer pid.val) :: (k1ArgsVal r.val pid.val t.val).tensors, k1Fixed, none⟩ := by
    unfold ScaleArgs.toExecFrame
    rw [hvalid]
    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, k1ArgsVal, hσ, bne_self_eq_false]
    rfl
  have hlb_rank : lowerStmt (k1ArgsVal r.val pid.val t.val)
      (.assign (.variable `rank) (.call `T.get_rank [])) =
      .ok (.assign (.variable `rank) (.integer r.val)) := by
    have hr1 : r.val ≤ 1 := by omega
    have hlt : r.val < int32Limit := by unfold int32Limit; omega
    simp [lowerStmt, lowerPlace, lowerScaleQueries, isScaleScalarQuery, evalQueryNat, checkedNat,
      k1ArgsVal, hr1, hlt, Bind.bind, Except.bind, Pure.pure, Except.pure]
  have hlb_nr : lowerStmt (k1ArgsVal r.val pid.val t.val)
      (.assign (.variable `num_ranks) (.call `T.get_num_ranks [])) =
      .ok (.assign (.variable `num_ranks) (.integer 2)) := by
    have hlt : 2 < int32Limit := by unfold int32Limit; omega
    simp [lowerStmt, lowerPlace, lowerScaleQueries, isScaleScalarQuery, evalQueryNat, checkedNat,
      k1ArgsVal, hlt, Bind.bind, Except.bind, Pure.pure, Except.pure]
  have hlb_tx : lowerStmt (k1ArgsVal r.val pid.val t.val)
      (.assign (.variable `tx) (.call `T.get_thread_binding [.pos (.integer 0)])) =
      .ok (.assign (.variable `tx) (.integer t.val)) := by
    have he0 := eval_nat_lt queryFrame 0 (by omega)
    have hlt : t.val < int32Limit := by unfold int32Limit; omega
    have ht2 : t.val < 2 := t.isLt
    simp [lowerStmt, lowerPlace, lowerScaleQueries, isScaleScalarQuery, Bind.bind, Except.bind,
      Pure.pure, Except.pure, he0, evalScalarInt, evalQueryNat, checkedNat,
      k1ArgsVal, ht2, hlt]
  have hlb : lowerBody (k1ArgsVal r.val pid.val t.val) (k1ParamBody wScope wSem sScope) =
      .ok (k1LoweredBody r.val t.val wScope wSem sScope) := by
    simp only [k1ParamBody, k1LoweredBody, lowerBody, hlb_rank, hlb_nr, hlb_tx,
      Bind.bind, Except.bind, Pure.pure, Except.pure]
    simp [lowerBody, lowerStmt, lowerPlace, lowerScaleQueries, lowerScaleQueriesArgs,
      MemCut.declareRanks, SyncCut.declareThreads,
      lowerBody_k1ProdLoopBody, lowerBody_k1ConsLoopBody,
      Bind.bind, Except.bind, Pure.pure, Except.pure]
  have hunr : Unroll.unrollL [`signal_buf] (k1LoweredBody r.val t.val wScope wSem sScope) =
      k1LoweredBody r.val t.val wScope wSem sScope := rfl
  unfold ScaleArgs.initialCursor
  simp only [htf, hlb, Bind.bind, Except.bind, Pure.pure, Except.pure, Functor.map, Except.map,
    Unroll.unrollStart, Scale.Cursor.start, hunr]
  rfl

private theorem k1_eval_pid_lt1 (r pid t : Fin 2) :
    Expr.eval
      ⟨.single default,
       (`tx, .integer t.val) :: (`num_ranks, .integer 2) :: (`rank, .integer r.val) ::
       (SyncCut.threadsName, .integer 2) :: (MemCut.ranksName, .integer 2) ::
       (`pid, .integer pid.val) :: (k1ArgsVal r.val pid.val t.val).tensors,
       k1Fixed, none⟩
      (.binary .lt (.ident `pid) (.integer 1)) = .ok (.boolean (decide (pid.val = 0))) := by
  rcases pid with ⟨pv, hpv⟩
  interval_cases pv <;> simp [Expr.eval, List.lookup, SyncCut.threadsName, MemCut.ranksName,
    Bind.bind, Except.bind, Pure.pure, Except.pure] <;> rfl

private theorem k1_step_peer_rank (ctx : Worker) (f : Expr.Frame) (r' : Fin 2)
    (hfix : f.fixed = k1Fixed)
    (hr : f.names.lookup `rank = some (.integer r'.val))
    (hn : f.names.lookup `num_ranks = some (.integer 2))
    (hlu : f.names.lookup `peer_rank = none) :
    (stmtFx ctx
      (.assign (.variable `peer_rank)
        (.binary .mod (.binary .add (.ident `rank) (.integer 1)) (.ident `num_ranks)))).run f =
    .ok { f with names := (`peer_rank, .integer ((r'.val + 1) % 2)) :: f.names } := by
  have he : Expr.eval f
      (.binary .mod (.binary .add (.ident `rank) (.integer 1)) (.ident `num_ranks)) =
      .ok (.integer ((r'.val + 1) % 2)) := by
    rcases r' with ⟨rv, hrv⟩
    interval_cases rv <;> simp [Expr.eval, hr, hn, Bind.bind, Except.bind, Pure.pure, Except.pure] <;> rfl
  simp only [stmtFx, stepFx, Expr.step, he, Bind.bind, Except.bind]
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.assign
  have hnf : ¬ (`peer_rank ∈ f.fixed) := by rw [hfix]; decide
  simp [hnf, hlu]; rfl

private theorem k1_step_cid (r' t' : Fin 2) :
    (stmtFx (k1ArgsVal r'.val 1 t'.val).worker
      (.assign (.variable `cid) (.binary .sub (.ident `pid) (.integer 1)))).run
      ⟨.single default,
       (`tx, .integer t'.val) :: (`num_ranks, .integer 2) :: (`rank, .integer r'.val) ::
       (SyncCut.threadsName, .integer 2) :: (MemCut.ranksName, .integer 2) ::
       (`pid, .integer 1) :: (k1ArgsVal r'.val 1 t'.val).tensors,
       k1Fixed, none⟩ =
    .ok ⟨.single default, k1ConsInitNames r'.val t'.val, k1Fixed, none⟩ := by
  let fC : Expr.Frame :=
    ⟨.single default,
     (`tx, .integer t'.val) :: (`num_ranks, .integer 2) :: (`rank, .integer r'.val) ::
     (SyncCut.threadsName, .integer 2) :: (MemCut.ranksName, .integer 2) ::
     (`pid, .integer 1) :: (k1ArgsVal r'.val 1 t'.val).tensors,
     k1Fixed, none⟩
  have he : Expr.eval fC (.binary .sub (.ident `pid) (.integer 1)) = .ok (.integer 0) := by
    have hp : Expr.eval fC (.ident `pid) = .ok (.integer 1) := by
      rw [Expr.eval.eq_def]; simp [fC, List.lookup, SyncCut.threadsName, MemCut.ranksName]; rfl
    have h1 : Expr.eval fC (.integer 1) = .ok (.integer 1) := eval_nat_lt fC 1 (by omega)
    rw [Expr.eval.eq_def]; simp only [hp, h1, Bind.bind, Except.bind]; rfl
  change (stmtFx _ _).run fC = _
  simp only [stmtFx, stepFx, Expr.step, he, Bind.bind, Except.bind]
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.assign
  have hnf : ¬ (`cid ∈ k1Fixed) := by decide
  have hlu : fC.names.lookup `cid = none := rfl
  simp [fC, hnf, hlu]; rfl

/-- Helper: execute the 5 straight-line prelude assignments (`declareRanks`, `declareThreads`,
`rank`, `num_ranks`, `tx`) and enter `if pid < 1` (`pid = 0` or `pid = 1`), producing `k1ProdInitNames`
or `k1ConsInitNames` and arriving at the `T.serial` loop! -/
private theorem k1_prelude_walk (r pid t : Fin 2) (wScope wSem sScope : String)
    (chk : List Statement → Expr.Frame → Except String Unit)
    (hnext :
      let ns := if pid.val = 0 then k1ProdInitNames r.val t.val else k1ConsInitNames r.val t.val
      let loopStmt := if pid.val = 0 then
          Statement.loop [`i] `T.serial [.pos (.ident `pid), .pos (.integer 4), .pos (.integer 1)]
            (k1ProdLoopBody wScope wSem sScope)
        else
          Statement.loop [`i] `T.serial [.pos (.ident `cid), .pos (.integer 4), .pos (.integer 1)]
            (k1ConsLoopBody wScope wSem sScope)
      (Unroll.walkL (k1ArgsVal r.val pid.val t.val).worker [`signal_buf] chk [loopStmt] [] (.leaf (chk []) [])).run
        ⟨.single default, ns, k1Fixed, none⟩ =
        .ok (⟨.single default, ns, k1Fixed, none⟩, res)) :
    let start := k1StartCursor r.val pid.val t.val wScope wSem sScope
    let ns := if pid.val = 0 then k1ProdInitNames r.val t.val else k1ConsInitNames r.val t.val
    (Unroll.walkL (k1ArgsVal r.val pid.val t.val).worker [`signal_buf] chk start.todo [] (.leaf (chk []) [])).run
      (start.frame (.single default)) =
      .ok (⟨.single default, ns, k1Fixed, none⟩, res) := by
  intro start ns
  have hbr := k1_eval_pid_lt1 r pid t
  have hstLit : ∀ x k, Unroll.stop [`signal_buf] (.assign (.variable x) (.integer k)) = Bool.false := fun _ _ => by
    unfold Unroll.stop; rw [Unroll.unitHead?.eq_def]; rfl
  have hstBin : ∀ x op a b, Unroll.stop [`signal_buf] (.assign (.variable x) (.binary op a b)) = Bool.false := fun _ _ _ _ => by
    unfold Unroll.stop; rw [Unroll.unitHead?.eq_def]; rfl
  have hs1 := k1_step_assign_lit ⟨.single default, start.names, k1Fixed, none⟩
    MemCut.ranksName 2 (by omega) rfl rfl
  have hs2 := k1_step_assign_lit
    ⟨.single default, (MemCut.ranksName, .integer 2) :: start.names, k1Fixed, none⟩
    SyncCut.threadsName 2 (by omega) rfl rfl
  have hs3 := k1_step_assign_lit
    ⟨.single default, (SyncCut.threadsName, .integer 2) :: (MemCut.ranksName, .integer 2) :: start.names, k1Fixed, none⟩
    `rank r.val (by omega) rfl rfl
  have hs4 := k1_step_assign_lit
    ⟨.single default, (`rank, .integer r.val) :: (SyncCut.threadsName, .integer 2) ::
      (MemCut.ranksName, .integer 2) :: start.names, k1Fixed, none⟩
    `num_ranks 2 (by omega) rfl rfl
  have hs5 := k1_step_assign_lit
    ⟨.single default, (`num_ranks, .integer 2) :: (`rank, .integer r.val) ::
      (SyncCut.threadsName, .integer 2) :: (MemCut.ranksName, .integer 2) :: start.names, k1Fixed, none⟩
    `tx t.val (by omega) rfl rfl
  simp only [Nat.cast_ofNat] at hs1 hs2 hs4
  have hfr0 : start.frame (.single default) = ⟨.single default, start.names, k1Fixed, none⟩ := rfl
  rw [hfr0]
  have htd0 : start.todo = k1LoweredBody r.val t.val wScope wSem sScope := rfl
  rw [htd0]
  simp only [k1LoweredBody, Unroll.walkL, MemCut.declareRanks, SyncCut.declareThreads]
  rw [walkS_assign_run _ _ _ _ _ _ _ _ (hstLit _ _)]
  simp only [stmtFx, stepFx, hs1, Bind.bind, Except.bind]
  rw [walkS_assign_run _ _ _ _ _ _ _ _ (hstLit _ _)]
  simp only [stmtFx, stepFx, hs2, Bind.bind, Except.bind]
  rw [walkS_assign_run _ _ _ _ _ _ _ _ (hstLit _ _)]
  simp only [stmtFx, stepFx, hs3, Bind.bind, Except.bind]
  rw [walkS_assign_run _ _ _ _ _ _ _ _ (hstLit _ _)]
  simp only [stmtFx, stepFx, hs4, Bind.bind, Except.bind]
  rw [walkS_assign_run _ _ _ _ _ _ _ _ (hstLit _ _)]
  simp only [stmtFx, stepFx, hs5, Bind.bind, Except.bind]
  have hbrStop : Unroll.stop [`signal_buf] (.branch (.binary .lt (.ident `pid) (.integer 1))
      [.assign (.variable `peer_rank) (.binary .mod (.binary .add (.ident `rank) (.integer 1)) (.ident `num_ranks)),
       .loop [`i] `T.serial [.pos (.ident `pid), .pos (.integer 4), .pos (.integer 1)]
         (k1ProdLoopBody wScope wSem sScope)]
      [.assign (.variable `cid) (.binary .sub (.ident `pid) (.integer 1)),
       .loop [`i] `T.serial [.pos (.ident `cid), .pos (.integer 4), .pos (.integer 1)]
         (k1ConsLoopBody wScope wSem sScope)]) = Bool.false := by
    unfold Unroll.stop; rw [Unroll.unitHead?.eq_def]
    simp [Scale.Cursor.site, pid_lt1_not_sig]
  have hbrNest : (Macro.anyNestedList (Unroll.stop [`signal_buf])
      [.assign (.variable `peer_rank) (.binary .mod (.binary .add (.ident `rank) (.integer 1)) (.ident `num_ranks)),
       .loop [`i] `T.serial [.pos (.ident `pid), .pos (.integer 4), .pos (.integer 1)]
         (k1ProdLoopBody wScope wSem sScope)] ||
      Macro.anyNestedList (Unroll.stop [`signal_buf])
      [.assign (.variable `cid) (.binary .sub (.ident `pid) (.integer 1)),
       .loop [`i] `T.serial [.pos (.ident `cid), .pos (.integer 4), .pos (.integer 1)]
         (k1ConsLoopBody wScope wSem sScope)]) = Bool.true := by
    simp [Macro.anyNestedList, Macro.anyNested, Unroll.stop, Scale.Cursor.site,
      k1ProdLoopBody, k1ProdIfWait, k1ProdWaitStmt]
  rw [walkS_branch_run _ _ _ _ _ _ _ _ _ hbrStop hbrNest]
  rw [show start.names = (`pid, .integer pid.val) :: (k1ArgsVal r.val pid.val t.val).tensors from rfl, hbr]
  simp only [Bind.bind, Except.bind]
  dsimp only [start, ns] at hnext ⊢
  clear hs1 hs2 hs3 hs4 hs5 hfr0 htd0 start ns
  rcases pid with ⟨pv, hpv⟩
  interval_cases pv
  · simp only [decide_true, Unroll.walkL, List.append_nil, Nat.cast_zero]
    rw [walkS_assign_run _ _ _ _ _ _ _ _ (hstBin _ _ _ _),
      k1_step_peer_rank _ _ r rfl rfl rfl rfl]
    simp only [Bind.bind, Except.bind]
    simpa [Unroll.walkL, k1ProdInitNames] using hnext
  · simp only [Nat.one_ne_zero, decide_false, Unroll.walkL, List.append_nil, Nat.cast_one]
    rw [walkS_assign_run _ _ _ _ _ _ _ _ (hstBin _ _ _ _), k1_step_cid r t]
    simp only [Bind.bind, Except.bind]
    simpa [Unroll.walkL, Nat.one_ne_zero] using hnext

private theorem k1_startCursor_pure_nest (r pid t : Fin 2) (wScope wSem sScope : String) :
    let start := k1StartCursor r.val pid.val t.val wScope wSem sScope
    pureStmts start.signals start.todo = Bool.true ∧
    Macro.anyNestedList (Scale.Cursor.site start.signals) start.code = Bool.true := by
  intro start
  have hlfP : (Statement.loop [`i] `T.serial [.pos (.ident `pid), .pos (.integer 4), .pos (.integer 1)]
      (k1ProdLoopBody wScope wSem sScope)).loopForm =
      .ok ⟨.serial, [⟨`i, .ident `pid, .integer 4, .integer 1⟩], k1ProdLoopBody wScope wSem sScope⟩ := rfl
  have hlfC : (Statement.loop [`i] `T.serial [.pos (.ident `cid), .pos (.integer 4), .pos (.integer 1)]
      (k1ConsLoopBody wScope wSem sScope)).loopForm =
      .ok ⟨.serial, [⟨`i, .ident `cid, .integer 4, .integer 1⟩], k1ConsLoopBody wScope wSem sScope⟩ := rfl
  refine ⟨?_, ?_⟩
  · have hpP : pureStmts [`signal_buf] (k1ProdLoopBody wScope wSem sScope) = Bool.true := by
      simp [pureStmts, pureStmt, Scale.Cursor.site, sync_threads_isSync, pureVal,
        k1ProdLoopBody, k1ProdIfWait, k1ProdWaitStmt, k1SyncStmt, k1ProdPutStmt, k1ProdIfSt, k1ProdStStmt]
    have hpC : pureStmts [`signal_buf] (k1ConsLoopBody wScope wSem sScope) = Bool.true := by
      simp [pureStmts, pureStmt, Scale.Cursor.site, sync_threads_isSync, pureVal,
        k1ConsLoopBody, k1ConsIfWait, k1ConsWaitStmt, k1SyncStmt, k1ConsPutStmt, k1ConsIfSt, k1ConsStStmt]
    simp only [start, k1StartCursor, k1LoweredBody, pureStmts, pureStmt, Scale.Cursor.site,
      MemCut.declareRanks, SyncCut.declareThreads, pid_lt1_not_sig, pureVal, hlfP, hlfC, hpP, hpC,
      List.all_cons, List.all_nil, Bool.false_eq_true, ↓reduceIte, Bool.and_true]
  · simp [start, k1StartCursor, Scale.Cursor.code, k1LoweredBody, MemCut.declareRanks, SyncCut.declareThreads,
      pid_lt1_not_sig, List.takeWhile, Macro.anyNestedList, Macro.anyNested, Scale.Cursor.site,
      k1ProdLoopBody, k1ProdIfWait, k1ProdWaitStmt]

/-- Full 4-iteration `Follows` for Producer `t = 0` from `k1StartCursor`. -/
private theorem k1_follows_prod0 (r : Fin 2) (wScope wSem sScope : String) (sm wm : Dist.Mode)
    (hlw : ∀ ag p v, Comm.lowerWait .eq wScope wSem { MemCut.args ag p with value := v } =
      some (.events [.wait (.word p) .eq v wm]))
    (hsm : ∀ ag p, Mem.lower .tileScale71e7145 .st sScope "release" (MemCut.args ag p) =
      some (.lanes [[.access .store p sm]])) :
    Follows (Unroll.programWithPutBlock (k1ArgsVal r.val 0 0).worker k1SignalRegion)
      (.thread ⟨r.val, [0]⟩ 0 0)
      (.ok (k1StartCursor r.val 0 0 wScope wSem sScope))
      (k1Prod0Acts sm wm r.val) none := by
  let a := k1ArgsVal r.val 0 0
  have hta : a.threadAgent = .thread ⟨r.val, [0]⟩ 0 0 := k1ArgsVal_agent r 0 0
  let B := k1ProdLoopBody wScope wSem sScope
  let tail0 := Unroll.units `i B [1, 2, 3]
  let tail1 := Unroll.units `i B [2, 3]
  let tail2 := Unroll.units `i B [3]
  have hfin3 : Follows (Unroll.programWithPutBlock a.worker k1SignalRegion) (.thread ⟨r.val, [0]⟩ 0 0)
      (.ok { names := k1PhaseNames 16 ++ k1ProdBaseNames r.val 0, fixed := k1Fixed, floats := none,
             todo := [Unroll.unit `i 3 (k1Rb 3)], signals := [`signal_buf], pending := none, terminal := none })
      [] none :=
    Follows.finish (flat_unit_finish rfl (by omega) rfl rfl rfl rfl rfl
      (by rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl)
      (by rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl))
  have h3 := k1_prod0_postWait_follows r ⟨3, by omega⟩ wScope wSem sScope sm hsm [] rfl [] hfin3
  have h2to3 : Follows (Unroll.programWithPutBlock a.worker k1SignalRegion) (.thread ⟨r.val, [0]⟩ 0 0)
      (.ok { names := k1PhaseNames 12 ++ k1ProdBaseNames r.val 0, fixed := k1Fixed, floats := none,
             todo := Unroll.unit `i 2 (k1Rb 2) :: tail2,
             signals := [`signal_buf], pending := none, terminal := none })
      (k1Prod0IterActs sm wm r.val 3) none := by
    obtain ⟨k, hs, hk⟩ := k1_walk_next_iter_prod0 r ⟨2, by omega⟩ ⟨3, by omega⟩ 12 wScope wSem sScope wm hlw [] rfl
    simp only [k1Prod0IterActs, List.cons_append, List.nil_append]
    refine Follows.stepNonLoad ⟨rfl, rfl⟩ (fun _ h => by cases h)
      (by rw [← hta]; exact hs) fun vs => ?_
    rw [hk vs]; simpa [k1ProdNames, List.append_nil] using h3
  have h2 := k1_prod0_postWait_follows r ⟨2, by omega⟩ wScope wSem sScope sm hsm tail2
    (pureStmts_units_prod wScope wSem sScope [3]) _ h2to3
  have h1to2 : Follows (Unroll.programWithPutBlock a.worker k1SignalRegion) (.thread ⟨r.val, [0]⟩ 0 0)
      (.ok { names := k1PhaseNames 8 ++ k1ProdBaseNames r.val 0, fixed := k1Fixed, floats := none,
             todo := Unroll.unit `i 1 (k1Rb 1) :: tail1,
             signals := [`signal_buf], pending := none, terminal := none })
      (k1Prod0IterActs sm wm r.val 2 ++ k1Prod0IterActs sm wm r.val 3) none := by
    obtain ⟨k, hs, hk⟩ := k1_walk_next_iter_prod0 r ⟨1, by omega⟩ ⟨2, by omega⟩ 8 wScope wSem sScope wm hlw tail2
      (pureStmts_units_prod wScope wSem sScope [3])
    simp only [k1Prod0IterActs, List.cons_append, List.nil_append, List.append_assoc]
    refine Follows.stepNonLoad ⟨rfl, rfl⟩ (fun _ h => by cases h)
      (by rw [← hta]; exact hs) fun vs => ?_
    rw [hk vs]; simpa [k1ProdNames, List.append_assoc] using h2
  have h1 := k1_prod0_postWait_follows r ⟨1, by omega⟩ wScope wSem sScope sm hsm tail1
    (pureStmts_units_prod wScope wSem sScope [2, 3]) _ h1to2
  have h0to1 : Follows (Unroll.programWithPutBlock a.worker k1SignalRegion) (.thread ⟨r.val, [0]⟩ 0 0)
      (.ok { names := k1PhaseNames 4 ++ k1ProdBaseNames r.val 0, fixed := k1Fixed, floats := none,
             todo := Unroll.unit `i 0 (k1Rb 0) :: tail0,
             signals := [`signal_buf], pending := none, terminal := none })
      (k1Prod0IterActs sm wm r.val 1 ++ k1Prod0IterActs sm wm r.val 2 ++ k1Prod0IterActs sm wm r.val 3) none := by
    obtain ⟨k, hs, hk⟩ := k1_walk_next_iter_prod0 r ⟨0, by omega⟩ ⟨1, by omega⟩ 4 wScope wSem sScope wm hlw tail1
      (pureStmts_units_prod wScope wSem sScope [2, 3])
    simp only [k1Prod0IterActs, List.cons_append, List.nil_append, List.append_assoc]
    refine Follows.stepNonLoad ⟨rfl, rfl⟩ (fun _ h => by cases h)
      (by rw [← hta]; exact hs) fun vs => ?_
    rw [hk vs]; simpa [k1ProdNames, List.append_assoc] using h1
  have h0 := k1_prod0_postWait_follows r ⟨0, by omega⟩ wScope wSem sScope sm hsm tail0
    (pureStmts_units_prod wScope wSem sScope [1, 2, 3]) _ h0to1
  -- Prelude step from `k1StartCursor` directly into `wait_eq` of iter 0!
  let start := k1StartCursor r.val 0 0 wScope wSem sScope
  let g0 : Expr.Frame := ⟨.single default, k1ProdInitNames r.val 0, k1Fixed, none⟩
  obtain ⟨k0, hstepW0, hk0⟩ := k1_prod_wait_step r ⟨0, by omega⟩ (k1ProdInitNames r.val 0)
    (k1ProdNames_lookup_qo 0 r.val 0) (k1ProdNames_lookup_qr 0 r.val 0)
    (k1ProdNames_sourceOf 0 r.val 0) (k1ProdNames_ranksOf 0 r.val 0)
    (k1ProdNames_lookup_sig 0 r.val 0) (k1ProdNames_lookup_peer 0 r.val 0)
    wScope wSem wm hlw [k1SyncStmt, k1ProdPutStmt, k1SyncStmt, k1ProdIfSt sScope] tail0
  let wCur0 : Scale.Cursor :=
    { names := k1ProdInitNames r.val 0, fixed := k1Fixed, floats := none,
      todo := Unroll.unit `i 0 (k1Rb 0 ++
        k1ProdWaitStmt wScope wSem :: [k1SyncStmt, k1ProdPutStmt, k1SyncStmt, k1ProdIfSt sScope]) :: tail0,
      signals := [`signal_buf], pending := none, terminal := none }
  have hcutW0 : Unroll.cutInWithPutBlock a.worker k1SignalRegion wCur0 (wCur0.frame (.single default)) =
      .ok (.emitGroup ⟨a.threadAgent, .wait (.word (sigAddr ((r.val + 1) % 2) 0)) .eq 0 wm, .noValue⟩ [] k0) :=
    cutInWithPutBlock_of_unit_stop_next rfl rfl rfl (anyNested_k1Rb rfl) (stop_k1Rb (by omega) rfl rfl rfl)
      (hstepW0 (.single default)).2.2.2
  have hrb0 := run_k1Rb (ctx := a.worker) (f := g0) (iter := 0) (by omega) rfl rfl rfl
    (k1ProdNames_lookup_qo 0 r.val 0) (k1ProdNames_lookup_qr 0 r.val 0)
  have hchkIn0 := checkWith_of_cutIn_unit (p := start) rfl rfl rfl hcutW0 (unitHead_k1Rb (iter := 0) (by omega) rfl rfl rfl) rfl (unitHead_invoke_none _ _) rfl rfl rfl hrb0
  have hcutRes0 : Unroll.cutInWithPutBlock a.worker k1SignalRegion (Nested.resume start wCur0.todo) g0 =
      .ok (.emitGroup ⟨a.threadAgent, .wait (.word (sigAddr ((r.val + 1) % 2) 0)) .eq 0 wm, .noValue⟩ [] k0) :=
    (cutInWith_eq_of_fields (p := Nested.resume start wCur0.todo) (q := wCur0) rfl rfl rfl).trans hcutW0
  have hchkOut0 : Unroll.checkWith Cursor.resolveCutWithPutBlock a.worker k1SignalRegion start wCur0.todo g0 = .ok () :=
    checkWith_of_cutIn_ok hcutRes0
  have hss0 := scopeStop_k1Rb (ctx := a.worker) (h := g0) (iter := 0)
    (r := [k1ProdWaitStmt wScope wSem, k1SyncStmt, k1ProdPutStmt, k1SyncStmt, k1ProdIfSt sScope])
    (by omega) rfl rfl rfl (k1ProdNames_lookup_qo 0 r.val 0) (k1ProdNames_lookup_qr 0 r.val 0)
  obtain ⟨hpure, hnest⟩ := k1_startCursor_pure_nest r 0 0 wScope wSem sScope
  simp only [Fin.val_zero] at hpure hnest
  have hlfL : (Statement.loop [`i] `T.serial [.pos (.ident `pid), .pos (.integer 4), .pos (.integer 1)] B).loopForm =
      .ok ⟨.serial, [⟨`i, .ident `pid, .integer 4, .integer 1⟩], B⟩ := rfl
  have hstopL : Unroll.stop [`signal_buf] (.loop [`i] `T.serial [.pos (.ident `pid), .pos (.integer 4), .pos (.integer 1)] B) = Bool.false :=
    stop_loop_serial `pid B
  have hdynL : Unroll.dynamicCells? (Unroll.threadScalarCells a.worker.allocs) [`signal_buf]
      (.loop [`i] `T.serial [.pos (.ident `pid), .pos (.integer 4), .pos (.integer 1)] B) =
      some (⟨.serial, [⟨`i, .ident `pid, .integer 4, .integer 1⟩], B⟩, `i, B) := by
    have hmn : Macro.anyNestedList (Unroll.stop [`signal_buf]) B = Bool.true := by
      simp [B, Macro.anyNestedList, Macro.anyNested, Unroll.stop, Scale.Cursor.site,
        k1ProdLoopBody, k1ProdIfWait, k1ProdWaitStmt]
    have hha : Unroll.headerAdmitted (Unroll.threadScalarCells a.worker.allocs)
        ⟨.serial, [⟨`i, .ident `pid, .integer 4, .integer 1⟩], B⟩ B = Bool.true := by
      simp [Unroll.headerAdmitted, Unroll.headerCellsVs, Unroll.headerCellsV, Exec.loopValues,
        Unroll.threadScalarCells, a, k1ArgsVal, ScaleArgs.worker, ScaleArgs.execContext, writesCellL_nil]
    unfold Unroll.dynamicCells?
    dsimp only
    rw [hlfL]; simp [hmn, hha, Unroll.constantStep]
  have hdpL := k1_dynPlan_range4 `pid B g0 rfl (by rfl)
  have hwb0 := k1_walk_prodBody a.worker (Unroll.checkWith Cursor.resolveCutWithPutBlock a.worker k1SignalRegion start)
    wScope wSem sScope ⟨0, by omega⟩ ⟨0, by omega⟩ g0 rfl rfl
    (k1ProdNames_lookup_qo 0 r.val 0) (k1ProdNames_lookup_qr 0 r.val 0)
    (k1ProdNames_lookup_tx 0 r.val 0) (by simpa using hchkIn0)
  have hrun0 : (Unroll.walkWithPutBlock a.worker k1SignalRegion start).run (start.frame (.single default)) =
      .ok (g0, wCur0.todo) := by
    unfold Unroll.walkWithPutBlock Unroll.walkWith
    rw [if_pos hnest]
    simp only [start, LocalWord.writeback, Walk.seq, Walk.fx, Fx.seq, Fx.ok, Bind.bind, Except.bind]
    apply k1_prelude_walk r 0 0 wScope wSem sScope
    simp only [Fin.val_zero, ↓reduceIte, Unroll.walkL]
    dsimp only [a, B, g0, start, wCur0, tail0] at hstopL hdynL hdpL hwb0 hss0 hchkOut0 ⊢
    rw [walkS_loop]
    simp only [Unroll.plain, hstopL, Bool.false_eq_true, ↓reduceIte, hdynL, Walk.cond, Fx.cond,
      hdpL, Unroll.dynK, Unroll.scopeW, Bind.bind, Except.bind, hwb0]
    dsimp only [Unroll.enter] at hss0 ⊢
    simp only [Unroll.iterCont, site_prodWait, rebinds_prodWait, List.isEmpty,
      Bool.and_true, Bool.true_or, ↓reduceIte, Walk.cond, hss0,
      List.append_nil, Walk.leaf, hchkOut0, Bind.bind, Except.bind,
      Functor.map, Except.map]
  have hpreStep := pure_walk_step rfl rfl hpure hnest hrun0 hcutRes0
  simp only [k1Prod0Acts, k1Prod0IterActs, List.cons_append, List.nil_append, List.append_assoc]
  refine Follows.stepNonLoad ⟨rfl, rfl⟩ (fun _ h => by cases h)
    (by rw [← hta]; exact hpreStep) fun vs => ?_
  rw [hk0 vs]
  simpa [k1ProdNames, List.append_assoc] using h0

/-- Full 4-iteration `Follows` for Consumer `t = 0` from `k1StartCursor`. -/
private theorem k1_follows_cons0 (r : Fin 2) (wScope wSem sScope : String) (sm wm : Dist.Mode)
    (hlw : ∀ ag p v, Comm.lowerWait .eq wScope wSem { MemCut.args ag p with value := v } =
      some (.events [.wait (.word p) .eq v wm]))
    (hsm : ∀ ag p, Mem.lower .tileScale71e7145 .st sScope "release" (MemCut.args ag p) =
      some (.lanes [[.access .store p sm]])) :
    Follows (Unroll.programWithPutBlock (k1ArgsVal r.val 1 0).worker k1SignalRegion)
      (.thread ⟨r.val, [1]⟩ 0 0)
      (.ok (k1StartCursor r.val 1 0 wScope wSem sScope))
      (k1Cons0Acts sm wm r.val) none := by
  let a := k1ArgsVal r.val 1 0
  have hta : a.threadAgent = .thread ⟨r.val, [1]⟩ 0 0 := k1ArgsVal_agent r 1 0
  let B := k1ConsLoopBody wScope wSem sScope
  let tail0 := Unroll.units `i B [1, 2, 3]
  let tail1 := Unroll.units `i B [2, 3]
  let tail2 := Unroll.units `i B [3]
  have hfin3 : Follows (Unroll.programWithPutBlock a.worker k1SignalRegion) (.thread ⟨r.val, [1]⟩ 0 0)
      (.ok { names := k1PhaseNames 16 ++ k1ConsBaseNames r.val 0, fixed := k1Fixed, floats := none,
             todo := [Unroll.unit `i 3 (k1Rb 3)], signals := [`signal_buf], pending := none, terminal := none })
      [] none :=
    Follows.finish (flat_unit_finish rfl (by omega) rfl rfl rfl rfl rfl
      (by rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl)
      (by rw [k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl))
  have h3 := k1_cons0_postWait_follows r ⟨3, by omega⟩ wScope wSem sScope sm hsm [] rfl [] hfin3
  have h2to3 : Follows (Unroll.programWithPutBlock a.worker k1SignalRegion) (.thread ⟨r.val, [1]⟩ 0 0)
      (.ok { names := k1PhaseNames 12 ++ k1ConsBaseNames r.val 0, fixed := k1Fixed, floats := none,
             todo := Unroll.unit `i 2 (k1Rb 2) :: tail2,
             signals := [`signal_buf], pending := none, terminal := none })
      (k1Cons0IterActs sm wm r.val 3) none := by
    obtain ⟨k, hs, hk⟩ := k1_walk_next_iter_cons0 r ⟨2, by omega⟩ ⟨3, by omega⟩ 12 wScope wSem sScope wm hlw [] rfl
    simp only [k1Cons0IterActs, List.cons_append, List.nil_append]
    refine Follows.stepNonLoad ⟨rfl, rfl⟩ (fun _ h => by cases h)
      (by rw [← hta]; exact hs) fun vs => ?_
    rw [hk vs]; simpa [k1ConsNames, List.append_nil] using h3
  have h2 := k1_cons0_postWait_follows r ⟨2, by omega⟩ wScope wSem sScope sm hsm tail2
    (pureStmts_units_cons wScope wSem sScope [3]) _ h2to3
  have h1to2 : Follows (Unroll.programWithPutBlock a.worker k1SignalRegion) (.thread ⟨r.val, [1]⟩ 0 0)
      (.ok { names := k1PhaseNames 8 ++ k1ConsBaseNames r.val 0, fixed := k1Fixed, floats := none,
             todo := Unroll.unit `i 1 (k1Rb 1) :: tail1,
             signals := [`signal_buf], pending := none, terminal := none })
      (k1Cons0IterActs sm wm r.val 2 ++ k1Cons0IterActs sm wm r.val 3) none := by
    obtain ⟨k, hs, hk⟩ := k1_walk_next_iter_cons0 r ⟨1, by omega⟩ ⟨2, by omega⟩ 8 wScope wSem sScope wm hlw tail2
      (pureStmts_units_cons wScope wSem sScope [3])
    simp only [k1Cons0IterActs, List.cons_append, List.nil_append, List.append_assoc]
    refine Follows.stepNonLoad ⟨rfl, rfl⟩ (fun _ h => by cases h)
      (by rw [← hta]; exact hs) fun vs => ?_
    rw [hk vs]; simpa [k1ConsNames, List.append_assoc] using h2
  have h1 := k1_cons0_postWait_follows r ⟨1, by omega⟩ wScope wSem sScope sm hsm tail1
    (pureStmts_units_cons wScope wSem sScope [2, 3]) _ h1to2
  have h0to1 : Follows (Unroll.programWithPutBlock a.worker k1SignalRegion) (.thread ⟨r.val, [1]⟩ 0 0)
      (.ok { names := k1PhaseNames 4 ++ k1ConsBaseNames r.val 0, fixed := k1Fixed, floats := none,
             todo := Unroll.unit `i 0 (k1Rb 0) :: tail0,
             signals := [`signal_buf], pending := none, terminal := none })
      (k1Cons0IterActs sm wm r.val 1 ++ k1Cons0IterActs sm wm r.val 2 ++ k1Cons0IterActs sm wm r.val 3) none := by
    obtain ⟨k, hs, hk⟩ := k1_walk_next_iter_cons0 r ⟨0, by omega⟩ ⟨1, by omega⟩ 4 wScope wSem sScope wm hlw tail1
      (pureStmts_units_cons wScope wSem sScope [2, 3])
    simp only [k1Cons0IterActs, List.cons_append, List.nil_append, List.append_assoc]
    refine Follows.stepNonLoad ⟨rfl, rfl⟩ (fun _ h => by cases h)
      (by rw [← hta]; exact hs) fun vs => ?_
    rw [hk vs]; simpa [k1ConsNames, List.append_assoc] using h1
  have h0 := k1_cons0_postWait_follows r ⟨0, by omega⟩ wScope wSem sScope sm hsm tail0
    (pureStmts_units_cons wScope wSem sScope [1, 2, 3]) _ h0to1
  let start := k1StartCursor r.val 1 0 wScope wSem sScope
  let g0 : Expr.Frame := ⟨.single default, k1ConsInitNames r.val 0, k1Fixed, none⟩
  obtain ⟨k0, hstepW0, hk0⟩ := k1_cons_wait_step r ⟨0, by omega⟩ (k1ConsInitNames r.val 0)
    (k1ConsNames_lookup_qo 0 r.val 0) (k1ConsNames_lookup_qr 0 r.val 0)
    (k1ConsNames_sourceOf 0 r.val 0) (k1ConsNames_lookup_sig 0 r.val 0)
    wScope wSem wm hlw [k1SyncStmt, k1ConsPutStmt, k1SyncStmt, k1ConsIfSt sScope] tail0
  let wCur0 : Scale.Cursor :=
    { names := k1ConsInitNames r.val 0, fixed := k1Fixed, floats := none,
      todo := Unroll.unit `i 0 (k1Rb 0 ++
        k1ConsWaitStmt wScope wSem :: [k1SyncStmt, k1ConsPutStmt, k1SyncStmt, k1ConsIfSt sScope]) :: tail0,
      signals := [`signal_buf], pending := none, terminal := none }
  have hcutW0 : Unroll.cutInWithPutBlock a.worker k1SignalRegion wCur0 (wCur0.frame (.single default)) =
      .ok (.emitGroup ⟨a.threadAgent, .wait (.word (sigAddr r.val 0)) .eq 1 wm, .noValue⟩ [] k0) :=
    cutInWithPutBlock_of_unit_stop_next rfl rfl rfl (anyNested_k1Rb rfl) (stop_k1Rb (by omega) rfl rfl rfl)
      (hstepW0 (.single default)).2.2.2
  have hrb0 := run_k1Rb (ctx := a.worker) (f := g0) (iter := 0) (by omega) rfl rfl rfl
    (k1ConsNames_lookup_qo 0 r.val 0) (k1ConsNames_lookup_qr 0 r.val 0)
  have hchkIn0 := checkWith_of_cutIn_unit (p := start) rfl rfl rfl hcutW0 (unitHead_k1Rb (iter := 0) (by omega) rfl rfl rfl) rfl (unitHead_invoke_none _ _) rfl rfl rfl hrb0
  have hcutRes0 : Unroll.cutInWithPutBlock a.worker k1SignalRegion (Nested.resume start wCur0.todo) g0 =
      .ok (.emitGroup ⟨a.threadAgent, .wait (.word (sigAddr r.val 0)) .eq 1 wm, .noValue⟩ [] k0) :=
    (cutInWith_eq_of_fields (p := Nested.resume start wCur0.todo) (q := wCur0) rfl rfl rfl).trans hcutW0
  have hchkOut0 : Unroll.checkWith Cursor.resolveCutWithPutBlock a.worker k1SignalRegion start wCur0.todo g0 = .ok () :=
    checkWith_of_cutIn_ok hcutRes0
  have hss0 := scopeStop_k1Rb (ctx := a.worker) (h := g0) (iter := 0)
    (r := [k1ConsWaitStmt wScope wSem, k1SyncStmt, k1ConsPutStmt, k1SyncStmt, k1ConsIfSt sScope])
    (by omega) rfl rfl rfl (k1ConsNames_lookup_qo 0 r.val 0) (k1ConsNames_lookup_qr 0 r.val 0)
  obtain ⟨hpure, hnest⟩ := k1_startCursor_pure_nest r 1 0 wScope wSem sScope
  simp only [Fin.val_zero, Fin.val_one] at hpure hnest
  have hlfL : (Statement.loop [`i] `T.serial [.pos (.ident `cid), .pos (.integer 4), .pos (.integer 1)] B).loopForm =
      .ok ⟨.serial, [⟨`i, .ident `cid, .integer 4, .integer 1⟩], B⟩ := rfl
  have hstopL : Unroll.stop [`signal_buf] (.loop [`i] `T.serial [.pos (.ident `cid), .pos (.integer 4), .pos (.integer 1)] B) = Bool.false :=
    stop_loop_serial `cid B
  have hdynL : Unroll.dynamicCells? (Unroll.threadScalarCells a.worker.allocs) [`signal_buf]
      (.loop [`i] `T.serial [.pos (.ident `cid), .pos (.integer 4), .pos (.integer 1)] B) =
      some (⟨.serial, [⟨`i, .ident `cid, .integer 4, .integer 1⟩], B⟩, `i, B) := by
    have hmn : Macro.anyNestedList (Unroll.stop [`signal_buf]) B = Bool.true := by
      simp [B, Macro.anyNestedList, Macro.anyNested, Unroll.stop, Scale.Cursor.site,
        k1ConsLoopBody, k1ConsIfWait, k1ConsWaitStmt]
    have hha : Unroll.headerAdmitted (Unroll.threadScalarCells a.worker.allocs)
        ⟨.serial, [⟨`i, .ident `cid, .integer 4, .integer 1⟩], B⟩ B = Bool.true := by
      simp [Unroll.headerAdmitted, Unroll.headerCellsVs, Unroll.headerCellsV, Exec.loopValues,
        Unroll.threadScalarCells, a, k1ArgsVal, ScaleArgs.worker, ScaleArgs.execContext, writesCellL_nil]
    unfold Unroll.dynamicCells?
    dsimp only
    rw [hlfL]; simp [hmn, hha, Unroll.constantStep]
  have hdpL := k1_dynPlan_range4 `cid B g0 rfl (by rfl)
  have hwb0 := k1_walk_consBody a.worker (Unroll.checkWith Cursor.resolveCutWithPutBlock a.worker k1SignalRegion start)
    wScope wSem sScope ⟨0, by omega⟩ ⟨0, by omega⟩ g0 rfl rfl
    (k1ConsNames_lookup_qo 0 r.val 0) (k1ConsNames_lookup_qr 0 r.val 0)
    (k1ConsNames_lookup_tx 0 r.val 0) (by simpa using hchkIn0)
  have hrun0 : (Unroll.walkWithPutBlock a.worker k1SignalRegion start).run (start.frame (.single default)) =
      .ok (g0, wCur0.todo) := by
    unfold Unroll.walkWithPutBlock Unroll.walkWith
    rw [if_pos hnest]
    simp only [start, LocalWord.writeback, Walk.seq, Walk.fx, Fx.seq, Fx.ok, Bind.bind, Except.bind]
    apply k1_prelude_walk r 1 0 wScope wSem sScope
    simp only [Fin.val_zero, Fin.val_one, Nat.one_ne_zero, ↓reduceIte, Unroll.walkL]
    dsimp only [a, B, g0, start, wCur0, tail0] at hstopL hdynL hdpL hwb0 hss0 hchkOut0 ⊢
    rw [walkS_loop]
    simp only [Unroll.plain, hstopL, Bool.false_eq_true, ↓reduceIte, hdynL, Walk.cond, Fx.cond,
      hdpL, Unroll.dynK, Unroll.scopeW, Bind.bind, Except.bind, hwb0]
    dsimp only [Unroll.enter] at hss0 ⊢
    simp only [Unroll.iterCont, site_consWait, rebinds_consWait, List.isEmpty,
      Bool.and_true, Bool.true_or, ↓reduceIte, Walk.cond, hss0,
      List.append_nil, Walk.leaf, hchkOut0, Bind.bind, Except.bind,
      Functor.map, Except.map]
  have hpreStep := pure_walk_step rfl rfl hpure hnest hrun0 hcutRes0
  simp only [k1Cons0Acts, k1Cons0IterActs, List.cons_append, List.nil_append, List.append_assoc]
  refine Follows.stepNonLoad ⟨rfl, rfl⟩ (fun _ h => by cases h)
    (by rw [← hta]; exact hpreStep) fun vs => ?_
  rw [hk0 vs]
  simpa [k1ConsNames, List.append_assoc] using h0

/-- Full 4-iteration `Follows` for Producer `t = 1` from `k1StartCursor`. -/
private theorem k1_follows_prod1 (r : Fin 2) (wScope wSem sScope : String) :
    Follows (Unroll.programWithPutBlock (k1ArgsVal r.val 0 1).worker k1SignalRegion)
      (.thread ⟨r.val, [0]⟩ 0 1)
      (.ok (k1StartCursor r.val 0 1 wScope wSem sScope))
      (k1Prod1Acts r.val) none := by
  let a := k1ArgsVal r.val 0 1
  have hta : a.threadAgent = .thread ⟨r.val, [0]⟩ 0 1 := k1ArgsVal_agent r 0 1
  let B := k1ProdLoopBody wScope wSem sScope
  let tail0 := Unroll.units `i B [1, 2, 3]
  let tail1 := Unroll.units `i B [2, 3]
  let tail2 := Unroll.units `i B [3]
  have hfin3 : Follows (Unroll.programWithPutBlock a.worker k1SignalRegion) (.thread ⟨r.val, [0]⟩ 0 1)
      (.ok { names := k1PhaseNames 16 ++ k1ProdBaseNames r.val 1, fixed := k1Fixed, floats := none,
             todo := [Unroll.unit `i 3 (k1Rb 3 ++ [k1ProdIfSt sScope])],
             signals := [`signal_buf], pending := none, terminal := none })
      [] none :=
    Follows.finish (by simpa [k1ProdIfSt] using k1_walk_finish_t1 r 0 16 (k1ProdStStmt sScope) rfl)
  have h3 := k1_prod1_postBump_follows r ⟨3, by omega⟩ sScope [] [] hfin3
  have h2to3 : Follows (Unroll.programWithPutBlock a.worker k1SignalRegion) (.thread ⟨r.val, [0]⟩ 0 1)
      (.ok { names := k1PhaseNames 12 ++ k1ProdBaseNames r.val 1, fixed := k1Fixed, floats := none,
             todo := Unroll.unit `i 2 (k1Rb 2 ++ [k1ProdIfSt sScope]) :: tail2,
             signals := [`signal_buf], pending := none, terminal := none })
      (k1Prod1IterActs r.val 3) none := by
    obtain ⟨k, hs, hk⟩ := k1_walk_next_iter_prod1 r ⟨2, by omega⟩ ⟨3, by omega⟩ 12 rfl wScope wSem sScope [] rfl
    simp only [k1Prod1IterActs, List.cons_append, List.nil_append]
    refine Follows.stepNonLoad ⟨rfl, rfl⟩ (fun _ h => by cases h)
      (by rw [← hta]; exact hs) fun vs => ?_
    rw [hk vs]; simpa [List.append_nil] using h3
  have h2 := k1_prod1_postBump_follows r ⟨2, by omega⟩ sScope tail2 _ h2to3
  have h1to2 : Follows (Unroll.programWithPutBlock a.worker k1SignalRegion) (.thread ⟨r.val, [0]⟩ 0 1)
      (.ok { names := k1PhaseNames 8 ++ k1ProdBaseNames r.val 1, fixed := k1Fixed, floats := none,
             todo := Unroll.unit `i 1 (k1Rb 1 ++ [k1ProdIfSt sScope]) :: tail1,
             signals := [`signal_buf], pending := none, terminal := none })
      (k1Prod1IterActs r.val 2 ++ k1Prod1IterActs r.val 3) none := by
    obtain ⟨k, hs, hk⟩ := k1_walk_next_iter_prod1 r ⟨1, by omega⟩ ⟨2, by omega⟩ 8 rfl wScope wSem sScope tail2
      (pureStmts_units_prod wScope wSem sScope [3])
    simp only [k1Prod1IterActs, List.cons_append, List.nil_append, List.append_assoc]
    refine Follows.stepNonLoad ⟨rfl, rfl⟩ (fun _ h => by cases h)
      (by rw [← hta]; exact hs) fun vs => ?_
    rw [hk vs]; simpa [List.append_assoc] using h2
  have h1 := k1_prod1_postBump_follows r ⟨1, by omega⟩ sScope tail1 _ h1to2
  have h0to1 : Follows (Unroll.programWithPutBlock a.worker k1SignalRegion) (.thread ⟨r.val, [0]⟩ 0 1)
      (.ok { names := k1PhaseNames 4 ++ k1ProdBaseNames r.val 1, fixed := k1Fixed, floats := none,
             todo := Unroll.unit `i 0 (k1Rb 0 ++ [k1ProdIfSt sScope]) :: tail0,
             signals := [`signal_buf], pending := none, terminal := none })
      (k1Prod1IterActs r.val 1 ++ k1Prod1IterActs r.val 2 ++ k1Prod1IterActs r.val 3) none := by
    obtain ⟨k, hs, hk⟩ := k1_walk_next_iter_prod1 r ⟨0, by omega⟩ ⟨1, by omega⟩ 4 rfl wScope wSem sScope tail1
      (pureStmts_units_prod wScope wSem sScope [2, 3])
    simp only [k1Prod1IterActs, List.cons_append, List.nil_append, List.append_assoc]
    refine Follows.stepNonLoad ⟨rfl, rfl⟩ (fun _ h => by cases h)
      (by rw [← hta]; exact hs) fun vs => ?_
    rw [hk vs]; simpa [List.append_assoc] using h1
  have h0 := k1_prod1_postBump_follows r ⟨0, by omega⟩ sScope tail0 _ h0to1
  let start := k1StartCursor r.val 0 1 wScope wSem sScope
  let g0 : Expr.Frame := ⟨.single default, k1ProdInitNames r.val 1, k1Fixed, none⟩
  obtain ⟨k0, hstepS0, hk0⟩ := k1_sync_step r 0 1 ⟨0, by omega⟩ 0
    [k1ProdPutStmt, k1SyncStmt, k1ProdIfSt sScope] tail0
    (k1ProdInitNames r.val 1) (k1ProdBaseNames r.val 1)
    (k1ProdNames_userNames 0 r.val 1) (k1ProdNames_loweringNames 0 r.val 1)
    (k1ProdNames_threadsOf 0 r.val 1) (k1ProdNames_phaseOf 0 r.val 1)
    (k1ProdNames_lookup_qo 0 r.val 1) (k1ProdNames_lookup_qr 0 r.val 1)
  let sCur0 : Scale.Cursor :=
    { names := k1ProdInitNames r.val 1, fixed := k1Fixed, floats := none,
      todo := Unroll.unit `i 0 (k1Rb 0 ++
        k1SyncStmt :: [k1ProdPutStmt, k1SyncStmt, k1ProdIfSt sScope]) :: tail0,
      signals := [`signal_buf], pending := none, terminal := none }
  have hcutS0 : Unroll.cutInWithPutBlock a.worker k1SignalRegion sCur0 (sCur0.frame (.single default)) =
      .ok (.emitGroup ⟨a.threadAgent, SyncCut.half (k1ProdCta r.val) 2 0, .noValue⟩ [] k0) :=
    cutInWithPutBlock_of_unit_stop_next rfl rfl rfl (anyNested_k1Rb rfl) (stop_k1Rb (by omega) rfl rfl rfl)
      (hstepS0 (.single default)).2.2.2
  have hrb0 := run_k1Rb (ctx := a.worker) (f := g0) (iter := 0) (by omega) rfl rfl rfl
    (k1ProdNames_lookup_qo 0 r.val 1) (k1ProdNames_lookup_qr 0 r.val 1)
  have hchkIn0 := checkWith_of_cutIn_unit (p := start) rfl rfl rfl hcutS0 (unitHead_k1Rb (iter := 0) (by omega) rfl rfl rfl) rfl (unitHead_invoke_none _ _) rfl rfl rfl hrb0
  have hcutRes0 : Unroll.cutInWithPutBlock a.worker k1SignalRegion (Nested.resume start sCur0.todo) g0 =
      .ok (.emitGroup ⟨a.threadAgent, SyncCut.half (k1ProdCta r.val) 2 0, .noValue⟩ [] k0) :=
    (cutInWith_eq_of_fields (p := Nested.resume start sCur0.todo) (q := sCur0) rfl rfl rfl).trans hcutS0
  have hchkOut0 : Unroll.checkWith Cursor.resolveCutWithPutBlock a.worker k1SignalRegion start sCur0.todo g0 = .ok () :=
    checkWith_of_cutIn_ok hcutRes0
  have hss0 := scopeStop_k1Rb (ctx := a.worker) (h := g0) (iter := 0)
    (r := [k1SyncStmt, k1ProdPutStmt, k1SyncStmt, k1ProdIfSt sScope])
    (by omega) rfl rfl rfl (k1ProdNames_lookup_qo 0 r.val 1) (k1ProdNames_lookup_qr 0 r.val 1)
  obtain ⟨hpure, hnest⟩ := k1_startCursor_pure_nest r 0 1 wScope wSem sScope
  simp only [Fin.val_zero, Fin.val_one] at hpure hnest
  have hlfL : (Statement.loop [`i] `T.serial [.pos (.ident `pid), .pos (.integer 4), .pos (.integer 1)] B).loopForm =
      .ok ⟨.serial, [⟨`i, .ident `pid, .integer 4, .integer 1⟩], B⟩ := rfl
  have hstopL : Unroll.stop [`signal_buf] (.loop [`i] `T.serial [.pos (.ident `pid), .pos (.integer 4), .pos (.integer 1)] B) = Bool.false :=
    stop_loop_serial `pid B
  have hdynL : Unroll.dynamicCells? (Unroll.threadScalarCells a.worker.allocs) [`signal_buf]
      (.loop [`i] `T.serial [.pos (.ident `pid), .pos (.integer 4), .pos (.integer 1)] B) =
      some (⟨.serial, [⟨`i, .ident `pid, .integer 4, .integer 1⟩], B⟩, `i, B) := by
    have hmn : Macro.anyNestedList (Unroll.stop [`signal_buf]) B = Bool.true := by
      simp [B, Macro.anyNestedList, Macro.anyNested, Unroll.stop, Scale.Cursor.site,
        k1ProdLoopBody, k1ProdIfWait, k1ProdWaitStmt]
    have hha : Unroll.headerAdmitted (Unroll.threadScalarCells a.worker.allocs)
        ⟨.serial, [⟨`i, .ident `pid, .integer 4, .integer 1⟩], B⟩ B = Bool.true := by
      simp [Unroll.headerAdmitted, Unroll.headerCellsVs, Unroll.headerCellsV, Exec.loopValues,
        Unroll.threadScalarCells, a, k1ArgsVal, ScaleArgs.worker, ScaleArgs.execContext, writesCellL_nil]
    unfold Unroll.dynamicCells?
    dsimp only
    rw [hlfL]; simp [hmn, hha, Unroll.constantStep]
  have hdpL := k1_dynPlan_range4 `pid B g0 rfl (by rfl)
  have hwb0 := k1_walk_prodBody a.worker (Unroll.checkWith Cursor.resolveCutWithPutBlock a.worker k1SignalRegion start)
    wScope wSem sScope ⟨0, by omega⟩ ⟨1, by omega⟩ g0 rfl rfl
    (k1ProdNames_lookup_qo 0 r.val 1) (k1ProdNames_lookup_qr 0 r.val 1)
    (k1ProdNames_lookup_tx 0 r.val 1) (by simpa using hchkIn0)
  have hrun0 : (Unroll.walkWithPutBlock a.worker k1SignalRegion start).run (start.frame (.single default)) =
      .ok (g0, sCur0.todo) := by
    unfold Unroll.walkWithPutBlock Unroll.walkWith
    rw [if_pos hnest]
    simp only [start, LocalWord.writeback, Walk.seq, Walk.fx, Fx.seq, Fx.ok, Bind.bind, Except.bind]
    apply k1_prelude_walk r 0 1 wScope wSem sScope
    simp only [Fin.val_zero, Fin.val_one, ↓reduceIte, Unroll.walkL]
    dsimp only [a, B, g0, start, sCur0, tail0] at hstopL hdynL hdpL hwb0 hss0 hchkOut0 ⊢
    rw [walkS_loop]
    simp only [Unroll.plain, hstopL, Bool.false_eq_true, ↓reduceIte, hdynL, Walk.cond, Fx.cond,
      hdpL, Unroll.dynK, Unroll.scopeW, Bind.bind, Except.bind, hwb0]
    dsimp only [Unroll.enter] at hss0 ⊢
    simp only [Nat.one_ne_zero, Unroll.iterCont, site_sync, rebinds_sync, List.isEmpty,
      Bool.and_true, Bool.true_or, ↓reduceIte, Walk.cond, hss0,
      List.append_nil, Walk.leaf, hchkOut0, Bind.bind, Except.bind,
      Functor.map, Except.map]
  have hpreStep := pure_walk_step rfl rfl hpure hnest hrun0 hcutRes0
  simp only [k1Prod1Acts, k1Prod1IterActs, List.cons_append, List.nil_append, List.append_assoc]
  refine Follows.stepNonLoad ⟨rfl, rfl⟩ (fun _ h => by cases h)
    (by rw [← hta]; exact hpreStep) fun vs => ?_
  rw [hk0 vs]
  simpa [List.append_assoc] using h0

/-- Full 4-iteration `Follows` for Consumer `t = 1` from `k1StartCursor`. -/
private theorem k1_follows_cons1 (r : Fin 2) (wScope wSem sScope : String) :
    Follows (Unroll.programWithPutBlock (k1ArgsVal r.val 1 1).worker k1SignalRegion)
      (.thread ⟨r.val, [1]⟩ 0 1)
      (.ok (k1StartCursor r.val 1 1 wScope wSem sScope))
      (k1Cons1Acts r.val) none := by
  let a := k1ArgsVal r.val 1 1
  have hta : a.threadAgent = .thread ⟨r.val, [1]⟩ 0 1 := k1ArgsVal_agent r 1 1
  let B := k1ConsLoopBody wScope wSem sScope
  let tail0 := Unroll.units `i B [1, 2, 3]
  let tail1 := Unroll.units `i B [2, 3]
  let tail2 := Unroll.units `i B [3]
  have hfin3 : Follows (Unroll.programWithPutBlock a.worker k1SignalRegion) (.thread ⟨r.val, [1]⟩ 0 1)
      (.ok { names := k1PhaseNames 16 ++ k1ConsBaseNames r.val 1, fixed := k1Fixed, floats := none,
             todo := [Unroll.unit `i 3 (k1Rb 3 ++ [k1ConsIfSt sScope])],
             signals := [`signal_buf], pending := none, terminal := none })
      [] none :=
    Follows.finish (by simpa [k1ConsIfSt] using k1_walk_finish_t1 r 1 16 (k1ConsStStmt sScope) rfl)
  have h3 := k1_cons1_postBump_follows r ⟨3, by omega⟩ sScope [] [] hfin3
  have h2to3 : Follows (Unroll.programWithPutBlock a.worker k1SignalRegion) (.thread ⟨r.val, [1]⟩ 0 1)
      (.ok { names := k1PhaseNames 12 ++ k1ConsBaseNames r.val 1, fixed := k1Fixed, floats := none,
             todo := Unroll.unit `i 2 (k1Rb 2 ++ [k1ConsIfSt sScope]) :: tail2,
             signals := [`signal_buf], pending := none, terminal := none })
      (k1Cons1IterActs r.val 3) none := by
    obtain ⟨k, hs, hk⟩ := k1_walk_next_iter_cons1 r ⟨2, by omega⟩ ⟨3, by omega⟩ 12 rfl wScope wSem sScope [] rfl
    simp only [k1Cons1IterActs, List.cons_append, List.nil_append]
    refine Follows.stepNonLoad ⟨rfl, rfl⟩ (fun _ h => by cases h)
      (by rw [← hta]; exact hs) fun vs => ?_
    rw [hk vs]; simpa [List.append_nil] using h3
  have h2 := k1_cons1_postBump_follows r ⟨2, by omega⟩ sScope tail2 _ h2to3
  have h1to2 : Follows (Unroll.programWithPutBlock a.worker k1SignalRegion) (.thread ⟨r.val, [1]⟩ 0 1)
      (.ok { names := k1PhaseNames 8 ++ k1ConsBaseNames r.val 1, fixed := k1Fixed, floats := none,
             todo := Unroll.unit `i 1 (k1Rb 1 ++ [k1ConsIfSt sScope]) :: tail1,
             signals := [`signal_buf], pending := none, terminal := none })
      (k1Cons1IterActs r.val 2 ++ k1Cons1IterActs r.val 3) none := by
    obtain ⟨k, hs, hk⟩ := k1_walk_next_iter_cons1 r ⟨1, by omega⟩ ⟨2, by omega⟩ 8 rfl wScope wSem sScope tail2
      (pureStmts_units_cons wScope wSem sScope [3])
    simp only [k1Cons1IterActs, List.cons_append, List.nil_append, List.append_assoc]
    refine Follows.stepNonLoad ⟨rfl, rfl⟩ (fun _ h => by cases h)
      (by rw [← hta]; exact hs) fun vs => ?_
    rw [hk vs]; simpa [List.append_assoc] using h2
  have h1 := k1_cons1_postBump_follows r ⟨1, by omega⟩ sScope tail1 _ h1to2
  have h0to1 : Follows (Unroll.programWithPutBlock a.worker k1SignalRegion) (.thread ⟨r.val, [1]⟩ 0 1)
      (.ok { names := k1PhaseNames 4 ++ k1ConsBaseNames r.val 1, fixed := k1Fixed, floats := none,
             todo := Unroll.unit `i 0 (k1Rb 0 ++ [k1ConsIfSt sScope]) :: tail0,
             signals := [`signal_buf], pending := none, terminal := none })
      (k1Cons1IterActs r.val 1 ++ k1Cons1IterActs r.val 2 ++ k1Cons1IterActs r.val 3) none := by
    obtain ⟨k, hs, hk⟩ := k1_walk_next_iter_cons1 r ⟨0, by omega⟩ ⟨1, by omega⟩ 4 rfl wScope wSem sScope tail1
      (pureStmts_units_cons wScope wSem sScope [2, 3])
    simp only [k1Cons1IterActs, List.cons_append, List.nil_append, List.append_assoc]
    refine Follows.stepNonLoad ⟨rfl, rfl⟩ (fun _ h => by cases h)
      (by rw [← hta]; exact hs) fun vs => ?_
    rw [hk vs]; simpa [List.append_assoc] using h1
  have h0 := k1_cons1_postBump_follows r ⟨0, by omega⟩ sScope tail0 _ h0to1
  let start := k1StartCursor r.val 1 1 wScope wSem sScope
  let g0 : Expr.Frame := ⟨.single default, k1ConsInitNames r.val 1, k1Fixed, none⟩
  obtain ⟨k0, hstepS0, hk0⟩ := k1_sync_step r 1 1 ⟨0, by omega⟩ 0
    [k1ConsPutStmt, k1SyncStmt, k1ConsIfSt sScope] tail0
    (k1ConsInitNames r.val 1) (k1ConsBaseNames r.val 1)
    (k1ConsNames_userNames 0 r.val 1) (k1ConsNames_loweringNames 0 r.val 1)
    (k1ConsNames_threadsOf 0 r.val 1) (k1ConsNames_phaseOf 0 r.val 1)
    (k1ConsNames_lookup_qo 0 r.val 1) (k1ConsNames_lookup_qr 0 r.val 1)
  let sCur0 : Scale.Cursor :=
    { names := k1ConsInitNames r.val 1, fixed := k1Fixed, floats := none,
      todo := Unroll.unit `i 0 (k1Rb 0 ++
        k1SyncStmt :: [k1ConsPutStmt, k1SyncStmt, k1ConsIfSt sScope]) :: tail0,
      signals := [`signal_buf], pending := none, terminal := none }
  have hcutS0 : Unroll.cutInWithPutBlock a.worker k1SignalRegion sCur0 (sCur0.frame (.single default)) =
      .ok (.emitGroup ⟨a.threadAgent, SyncCut.half (k1ConsCta r.val) 2 0, .noValue⟩ [] k0) :=
    cutInWithPutBlock_of_unit_stop_next rfl rfl rfl (anyNested_k1Rb rfl) (stop_k1Rb (by omega) rfl rfl rfl)
      (hstepS0 (.single default)).2.2.2
  have hrb0 := run_k1Rb (ctx := a.worker) (f := g0) (iter := 0) (by omega) rfl rfl rfl
    (k1ConsNames_lookup_qo 0 r.val 1) (k1ConsNames_lookup_qr 0 r.val 1)
  have hchkIn0 := checkWith_of_cutIn_unit (p := start) rfl rfl rfl hcutS0 (unitHead_k1Rb (iter := 0) (by omega) rfl rfl rfl) rfl (unitHead_invoke_none _ _) rfl rfl rfl hrb0
  have hcutRes0 : Unroll.cutInWithPutBlock a.worker k1SignalRegion (Nested.resume start sCur0.todo) g0 =
      .ok (.emitGroup ⟨a.threadAgent, SyncCut.half (k1ConsCta r.val) 2 0, .noValue⟩ [] k0) :=
    (cutInWith_eq_of_fields (p := Nested.resume start sCur0.todo) (q := sCur0) rfl rfl rfl).trans hcutS0
  have hchkOut0 : Unroll.checkWith Cursor.resolveCutWithPutBlock a.worker k1SignalRegion start sCur0.todo g0 = .ok () :=
    checkWith_of_cutIn_ok hcutRes0
  have hss0 := scopeStop_k1Rb (ctx := a.worker) (h := g0) (iter := 0)
    (r := [k1SyncStmt, k1ConsPutStmt, k1SyncStmt, k1ConsIfSt sScope])
    (by omega) rfl rfl rfl (k1ConsNames_lookup_qo 0 r.val 1) (k1ConsNames_lookup_qr 0 r.val 1)
  obtain ⟨hpure, hnest⟩ := k1_startCursor_pure_nest r 1 1 wScope wSem sScope
  simp only [Fin.val_one] at hpure hnest
  have hlfL : (Statement.loop [`i] `T.serial [.pos (.ident `cid), .pos (.integer 4), .pos (.integer 1)] B).loopForm =
      .ok ⟨.serial, [⟨`i, .ident `cid, .integer 4, .integer 1⟩], B⟩ := rfl
  have hstopL : Unroll.stop [`signal_buf] (.loop [`i] `T.serial [.pos (.ident `cid), .pos (.integer 4), .pos (.integer 1)] B) = Bool.false :=
    stop_loop_serial `cid B
  have hdynL : Unroll.dynamicCells? (Unroll.threadScalarCells a.worker.allocs) [`signal_buf]
      (.loop [`i] `T.serial [.pos (.ident `cid), .pos (.integer 4), .pos (.integer 1)] B) =
      some (⟨.serial, [⟨`i, .ident `cid, .integer 4, .integer 1⟩], B⟩, `i, B) := by
    have hmn : Macro.anyNestedList (Unroll.stop [`signal_buf]) B = Bool.true := by
      simp [B, Macro.anyNestedList, Macro.anyNested, Unroll.stop, Scale.Cursor.site,
        k1ConsLoopBody, k1ConsIfWait, k1ConsWaitStmt]
    have hha : Unroll.headerAdmitted (Unroll.threadScalarCells a.worker.allocs)
        ⟨.serial, [⟨`i, .ident `cid, .integer 4, .integer 1⟩], B⟩ B = Bool.true := by
      simp [Unroll.headerAdmitted, Unroll.headerCellsVs, Unroll.headerCellsV, Exec.loopValues,
        Unroll.threadScalarCells, a, k1ArgsVal, ScaleArgs.worker, ScaleArgs.execContext, writesCellL_nil]
    unfold Unroll.dynamicCells?
    dsimp only
    rw [hlfL]; simp [hmn, hha, Unroll.constantStep]
  have hdpL := k1_dynPlan_range4 `cid B g0 rfl (by rfl)
  have hwb0 := k1_walk_consBody a.worker (Unroll.checkWith Cursor.resolveCutWithPutBlock a.worker k1SignalRegion start)
    wScope wSem sScope ⟨0, by omega⟩ ⟨1, by omega⟩ g0 rfl rfl
    (k1ConsNames_lookup_qo 0 r.val 1) (k1ConsNames_lookup_qr 0 r.val 1)
    (k1ConsNames_lookup_tx 0 r.val 1) (by simpa using hchkIn0)
  have hrun0 : (Unroll.walkWithPutBlock a.worker k1SignalRegion start).run (start.frame (.single default)) =
      .ok (g0, sCur0.todo) := by
    unfold Unroll.walkWithPutBlock Unroll.walkWith
    rw [if_pos hnest]
    simp only [start, LocalWord.writeback, Walk.seq, Walk.fx, Fx.seq, Fx.ok, Bind.bind, Except.bind]
    apply k1_prelude_walk r 1 1 wScope wSem sScope
    simp only [Fin.val_one, Nat.one_ne_zero, ↓reduceIte, Unroll.walkL]
    dsimp only [a, B, g0, start, sCur0, tail0] at hstopL hdynL hdpL hwb0 hss0 hchkOut0 ⊢
    rw [walkS_loop]
    simp only [Unroll.plain, hstopL, Bool.false_eq_true, ↓reduceIte, hdynL, Walk.cond, Fx.cond,
      hdpL, Unroll.dynK, Unroll.scopeW, Bind.bind, Except.bind, hwb0]
    dsimp only [Unroll.enter] at hss0 ⊢
    simp only [Nat.one_ne_zero, Unroll.iterCont, site_sync, rebinds_sync, List.isEmpty,
      Bool.and_true, Bool.true_or, ↓reduceIte, Walk.cond, hss0,
      List.append_nil, Walk.leaf, hchkOut0, Bind.bind, Except.bind,
      Functor.map, Except.map]
  have hpreStep := pure_walk_step rfl rfl hpure hnest hrun0 hcutRes0
  simp only [k1Cons1Acts, k1Cons1IterActs, List.cons_append, List.nil_append, List.append_assoc]
  refine Follows.stepNonLoad ⟨rfl, rfl⟩ (fun _ h => by cases h)
    (by rw [← hta]; exact hpreStep) fun vs => ?_
  rw [hk0 vs]
  simpa [List.append_assoc] using h0

/-! ### Top-level `k1RawLaunchOf` start/program `Follows` for all 3 AST specs -/

private theorem k1_lowerWait_sys_acq (ag : Agent) (p : Addr) (v : Nat) :
    Comm.lowerWait .eq "sys" "acquire" { MemCut.args ag p with value := v } =
      some (.events [.wait (.word p) .eq v (.atomic .sys .acquire)]) :=
  Comm.lowerWait_eq (scope := "sys") (semantics := "acquire") (m := .atomic .sys .acquire) rfl .eq _

private theorem k1_lowerWait_gpu_acq (ag : Agent) (p : Addr) (v : Nat) :
    Comm.lowerWait .eq "gpu" "acquire" { MemCut.args ag p with value := v } =
      some (.events [.wait (.word p) .eq v (.atomic .gpu .acquire)]) :=
  Comm.lowerWait_eq (scope := "gpu") (semantics := "acquire") (m := .atomic .gpu .acquire) rfl .eq _

private theorem k1_lowerWait_sys_vol (ag : Agent) (p : Addr) (v : Nat) :
    Comm.lowerWait .eq "sys" "volatile" { MemCut.args ag p with value := v } =
      some (.events [.wait (.word p) .eq v .plain]) :=
  Comm.lowerWait_eq (scope := "sys") (semantics := "volatile") (m := .plain) rfl .eq _

private theorem k1_lowerSt_sys_rel (ag : Agent) (p : Addr) :
    Mem.lower .tileScale71e7145 .st "sys" "release" (MemCut.args ag p) =
      some (.lanes [[.access .store p (.atomic .sys .release)]]) := rfl

private theorem k1_lowerSt_gpu_rel (ag : Agent) (p : Addr) :
    Mem.lower .tileScale71e7145 .st "gpu" "release" (MemCut.args ag p) =
      some (.lanes [[.access .store p (.atomic .gpu .release)]]) := rfl

/-- Exact start-state & action-script correspondence for `k1RawLaunchOf p w` across all 8 threads! -/
private theorem k1Raw_follows_param (p : Program) (w : CellWrites)
    (wScope wSem sScope : String) (sm wm : Dist.Mode)
    (hargs : ∀ r pid t : Fin 2, k1ArgsOf p r.val pid.val t.val = .ok (k1ArgsVal r.val pid.val t.val))
    (hbody : k1BodyOf p = k1ParamBody wScope wSem sScope)
    (hunif : Nested.uniformCheck (k1BodyOf p) = .ok ())
    (hlw : ∀ ag p v, Comm.lowerWait .eq wScope wSem { MemCut.args ag p with value := v } =
      some (.events [.wait (.word p) .eq v wm]))
    (hsm : ∀ ag p, Mem.lower .tileScale71e7145 .st sScope "release" (MemCut.args ag p) =
      some (.lanes [[.access .store p sm]])) :
    (∀ a, ((k1RawLaunchOf p w).start a).isSome ↔ (k1ActsOf sm wm a).isSome) ∧
    (∀ a pc acts, (k1RawLaunchOf p w).start a = some pc → k1ActsOf sm wm a = some acts →
      Follows ((k1RawLaunchOf p w).program a) a pc acts none) := by
  have hthr : ∀ a, k1ThreadsOf p a =
      match a with
      | .thread ⟨r, [pid]⟩ 0 t =>
        if r < 2 ∧ pid < 2 ∧ t < 2 then some (k1ArgsVal r pid t) else none
      | _ => none := by
    intro a
    unfold k1ThreadsOf
    cases a with
    | thread c g t =>
      cases c with
      | mk r ps =>
        cases ps with
        | nil => rfl
        | cons pid rest =>
          cases rest with
          | nil =>
            cases g with
            | zero =>
              by_cases h : r < 2 ∧ pid < 2 ∧ t < 2
              · obtain ⟨hr, hp, ht⟩ := h
                simp only [hr, hp, ht, and_self, ↓reduceIte, hargs ⟨r, hr⟩ ⟨pid, hp⟩ ⟨t, ht⟩]
                rfl
              · simp only [h, ↓reduceIte]
            | succ _ => rfl
          | cons _ _ => rfl
    | _ => rfl
  have hstart : ∀ a, (k1RawLaunchOf p w).start a =
      match a with
      | .thread ⟨r, [pid]⟩ 0 t =>
        if r < 2 ∧ pid < 2 ∧ t < 2 then
          some (.ok (k1StartCursor r pid t wScope wSem sScope))
        else none
      | _ => none := by
    intro a
    simp only [k1RawLaunchOf, Unroll.threadLaunchWith, Unroll.threadLaunch, Nested.threadLaunch,
      Scale.threadLaunch, hunif, hthr a]
    cases a with
    | thread c g t =>
      cases c with
      | mk r ps =>
        cases ps with
        | nil => rfl
        | cons pid rest =>
          cases rest with
          | nil =>
            cases g with
            | zero =>
              by_cases h : r < 2 ∧ pid < 2 ∧ t < 2
              · obtain ⟨hr, hp, ht⟩ := h
                simp only [hr, hp, ht, and_self, ↓reduceIte, Option.map_some]
                rw [if_pos (k1ArgsVal_agent ⟨r, hr⟩ ⟨pid, hp⟩ ⟨t, ht⟩).symm, hbody]
                exact congrArg some (k1_unrollStart_initialCursor ⟨r, hr⟩ ⟨pid, hp⟩ ⟨t, ht⟩ _ rfl wScope wSem sScope)
              · simp only [h, ↓reduceIte, Option.map_none]
            | succ _ => rfl
          | cons _ _ => rfl
    | _ => rfl
  have hprog : ∀ (r pid t : Fin 2),
      (k1RawLaunchOf p w).program (.thread ⟨r.val, [pid.val]⟩ 0 t.val) =
        Unroll.programWithPutBlock (k1ArgsVal r.val pid.val t.val).worker k1SignalRegion := by
    intro r pid t
    simp only [k1RawLaunchOf, Unroll.threadLaunchWith, hthr,
      r.isLt, pid.isLt, t.isLt, and_self, ↓reduceIte]
    rw [if_pos (k1ArgsVal_agent r pid t).symm]
    rfl
  constructor
  · intro a
    rw [hstart a]
    cases a with
    | thread c g t =>
      cases c with
      | mk r ps =>
        cases ps with
        | nil => simp [k1ActsOf]
        | cons pid rest =>
          cases rest with
          | nil =>
            cases g with
            | zero =>
              by_cases hr : r < 2
              · by_cases hp : pid < 2
                · by_cases ht : t < 2
                  · interval_cases pid <;> interval_cases t <;> simp [k1ActsOf, hr]
                  · simp [k1ActsOf, show ¬ (t < 2) from ht, show ¬ (t = 0) by omega, show ¬ (t = 1) by omega]
                · simp [k1ActsOf, show ¬ (pid < 2) from hp, show ¬ (pid = 0) by omega, show ¬ (pid = 1) by omega]
              · rcases pid with _ | _ | _ <;> rcases t with _ | _ | _ <;> simp [k1ActsOf, hr]
            | succ _ => simp [k1ActsOf]
          | cons _ _ => simp [k1ActsOf]
    | _ => simp [k1ActsOf]
  · intro a pc acts hs ha
    rw [hstart a] at hs
    cases a with
    | thread c g t =>
      cases c with
      | mk r ps =>
        cases ps with
        | nil => simp at hs
        | cons pid rest =>
          cases rest with
          | nil =>
            cases g with
            | zero =>
              by_cases h : r < 2 ∧ pid < 2 ∧ t < 2
              · obtain ⟨hr, hp, ht⟩ := h
                simp only [hr, hp, ht, and_self, ↓reduceIte, Option.some.injEq] at hs
                subst hs
                rw [hprog ⟨r, hr⟩ ⟨pid, hp⟩ ⟨t, ht⟩]
                interval_cases pid <;> interval_cases t <;> simp only [k1ActsOf, hr, ↓reduceIte, Option.some.injEq] at ha <;> subst ha
                · exact k1_follows_prod0 ⟨r, hr⟩ wScope wSem sScope sm wm hlw hsm
                · exact k1_follows_prod1 ⟨r, hr⟩ wScope wSem sScope
                · exact k1_follows_cons0 ⟨r, hr⟩ wScope wSem sScope sm wm hlw hsm
                · exact k1_follows_cons1 ⟨r, hr⟩ wScope wSem sScope
              · simp only [h, ↓reduceIte] at hs; cases hs
            | succ _ => simp at hs
          | cons _ _ => simp at hs
    | _ => simp at hs

private theorem k1Raw_follows_spec (w : CellWrites) :
    (∀ a, ((k1RawLaunch w).start a).isSome ↔ (k1ActsOf (.atomic .sys .release) (.atomic .sys .acquire) a).isSome) ∧
    (∀ a pc acts, (k1RawLaunch w).start a = some pc →
      k1ActsOf (.atomic .sys .release) (.atomic .sys .acquire) a = some acts →
      Follows ((k1RawLaunch w).program a) a pc acts none) :=
  k1Raw_follows_param k1Spec w "sys" "acquire" "sys" (.atomic .sys .release) (.atomic .sys .acquire)
    k1ArgsOf_spec_eq k1Body_eq_normal k1Body_uniform_normal k1_lowerWait_sys_acq k1_lowerSt_sys_rel

private theorem k1Raw_follows_gpu (w : CellWrites) :
    (∀ a, ((k1RawLaunchOf k1SpecGpu w).start a).isSome ↔
      (k1ActsOf (.atomic .gpu .release) (.atomic .gpu .acquire) a).isSome) ∧
    (∀ a pc acts, (k1RawLaunchOf k1SpecGpu w).start a = some pc →
      k1ActsOf (.atomic .gpu .release) (.atomic .gpu .acquire) a = some acts →
      Follows ((k1RawLaunchOf k1SpecGpu w).program a) a pc acts none) :=
  k1Raw_follows_param k1SpecGpu w "gpu" "acquire" "gpu" (.atomic .gpu .release) (.atomic .gpu .acquire)
    k1ArgsOf_gpu_eq k1Body_eq_gpu k1Body_uniform_gpu k1_lowerWait_gpu_acq k1_lowerSt_gpu_rel

private theorem k1Raw_follows_vol (w : CellWrites) :
    (∀ a, ((k1RawLaunchOf k1SpecVolatile w).start a).isSome ↔
      (k1ActsOf (.atomic .sys .release) .plain a).isSome) ∧
    (∀ a pc acts, (k1RawLaunchOf k1SpecVolatile w).start a = some pc →
      k1ActsOf (.atomic .sys .release) .plain a = some acts →
      Follows ((k1RawLaunchOf k1SpecVolatile w).program a) a pc acts none) :=
  k1Raw_follows_param k1SpecVolatile w "sys" "volatile" "sys" (.atomic .sys .release) .plain
    k1ArgsOf_vol_eq k1Body_eq_vol k1Body_uniform_vol k1_lowerWait_sys_vol k1_lowerSt_sys_rel

/-! ## 3. Specifications, Unconditional Prefix Invariant, `SoundLaunch`, and Raw↔Wrap Equivalence -/

/-- Initial signal words start at zero (`signal_buf[r, slot] = 0`). -/
def K1FreshSignals (init : DistState) : Prop :=
  ∀ r s : Fin 2, init.cell (sigAddr r.val s.val) = .of .nat 0

/-- Initial input payload cells are typed scalars accepted by `PutCut.toScalar` (e.g. `float32`). -/
def K1TypedInputs (init : DistState) : Prop :=
  ∀ r : Fin 2, ∀ off < 32, (PutCut.toScalar (init.cell (inAddr r.val off))).isSome = Bool.true

/-- Functional postcondition: every rank `r`'s 32 input elements (4 items × 8 `float32`)
arrive verbatim in `(r + 1) % 2`'s `output_buf`. -/
def K1Result (init final : DistState) : Prop :=
  ∀ r : Fin 2, ∀ off < 32, final.cell (outAddr ((r.val + 1) % 2) off) = init.cell (inAddr r.val off)

/-- Final signal state: after 2 full wrap-around epochs (4 items across 2 slots), every
`signal_buf[r, slot]` holds `4`. -/
def K1FinalSignals (final : DistState) : Prop :=
  ∀ r s : Fin 2, final.cell (sigAddr r.val s.val) = .of .nat 4

/-- Exact `Dist.Event` emitted by each `K1Act` (independent of any pending loaded cell value). -/
def K1Act.eventOf : K1Act → Event
  | .waitSig p val m => .wait (.word p) .eq val m
  | .storeSig p _ m => .access .store p m
  | .syncBump c ph => SyncCut.half c 2 ph
  | .syncWait c ph => SyncCut.half c 2 ph
  | .putLoad src => .access .load src .plain
  | .putStore dst => .access .store dst .plain

private theorem K1Act.matches_event {act : K1Act} {pend : Option MemCell} {e : Event} {d : AccessValue}
    (h : act.matches pend e d) : e = act.eventOf := by
  cases act with
  | waitSig _ _ _ => exact h.1
  | storeSig _ _ _ => exact h.1
  | syncBump _ _ => exact h.1
  | syncWait _ _ => exact h.1
  | putLoad _ => exact h.1
  | putStore _ => obtain ⟨_, _, he, _⟩ := h; exact he

private theorem K1Act.not_initiate (act : K1Act) (t : Transfer) : act.eventOf ≠ .initiate t := by
  cases act with
  | syncBump c ph =>
    unfold K1Act.eventOf SyncCut.half; by_cases h : ph % 2 = 0 <;> simp [h]
  | syncWait c ph =>
    unfold K1Act.eventOf SyncCut.half; by_cases h : ph % 2 = 0 <;> simp [h]
  | waitSig _ _ _ => intro h; cases h
  | storeSig _ _ _ => intro h; cases h
  | putLoad _ => intro h; cases h
  | putStore _ => intro h; cases h

private theorem K1Act.not_barrier_of_nonSync {act : K1Act}
    (h : ∀ c ph, act ≠ .syncBump c ph ∧ act ≠ .syncWait c ph) :
    (∀ b, act.eventOf.bump? = some b → ¬ b.counter.IsBarrier) ∧
    (∀ c cmp n m, act.eventOf = .wait c cmp n m → ¬ c.IsBarrier) := by
  cases act with
  | waitSig p val m =>
    refine ⟨(fun _ hb => by cases hb), fun c cmp n m he => ?_⟩
    cases he; simp [Counter.IsBarrier]
  | storeSig p val m => exact ⟨(fun _ hb => by cases hb), (fun _ _ _ _ he => by cases he)⟩
  | putLoad src => exact ⟨(fun _ hb => by cases hb), (fun _ _ _ _ he => by cases he)⟩
  | putStore dst => exact ⟨(fun _ hb => by cases hb), (fun _ _ _ _ he => by cases he)⟩
  | syncBump c ph => exact absurd rfl (h c ph).1
  | syncWait c ph => exact absurd rfl (h c ph).2

private theorem SyncCut.half_even (c : Cta) (m : Nat) :
    SyncCut.half c 2 (2 * m) = .bump ⟨SyncCut.phaseObject c 2, .add, 1, .atomic .cta .release⟩ := by
  unfold SyncCut.half
  rw [if_pos (by omega)]

private theorem SyncCut.half_odd (c : Cta) (m : Nat) :
    SyncCut.half c 2 (2 * m + 1) =
      .wait (SyncCut.phaseObject c 2) .ge ((m + 1) * 2) (.atomic .cta .acquire) := by
  unfold SyncCut.half
  rw [if_neg (by omega)]
  have hdiv : (2 * m + 1) / 2 = m := by omega
  rw [hdiv]

private theorem k1Roster_phase (r pid : Nat) (hr : r < 2) (hp : pid < 2) :
    k1Roster (SyncCut.phaseObject ⟨r, [pid]⟩ 2) =
      some [.thread ⟨r, [pid]⟩ 0 0, .thread ⟨r, [pid]⟩ 0 1] := by
  simp [k1Roster, SyncCut.phaseObject, hr, hp]

/-- Unconditional per-actor prefix invariant for `k1RawLaunchOf p w` (no premises on `init`). -/
private structure K1PrefixInv (L : Dist.Launch (Except String Scale.Cursor))
    (sm wm : Dist.Mode) (f : Config (Except String Scale.Cursor)) : Prop where
  pending_nil : f.pending = []
  hist_ok : ∀ o ∈ f.history,
    (∃ a, o = .segment a ∅ ∅ ∧ (k1ActsOf sm wm a).isSome) ∨
    (∃ a x, o = .issued a x ∧ x.actor = a ∧ (k1ActsOf sm wm a).isSome)
  non_act : ∀ a, k1ActsOf sm wm a = none → f.pc a = none
  actor_state : ∀ a acts, k1ActsOf sm wm a = some acts →
    ∃ n pend, n ≤ acts.length ∧
      f.trace.filter (fun y => decide (y.1 = a)) = (acts.take n).map (fun act => (a, act.eventOf)) ∧
      match f.pc a with
      | none => n = acts.length
      | some (.ready (.error _)) => True
      | some (.ready (.ok c)) => Follows (L.program a) a (.ok c) (acts.drop n) pend
      | some (.waiting h t k) =>
        t = [] ∧ h.actor = a ∧
        ∃ act rest, acts.drop n = act :: rest ∧ act.matches pend h.event h.data ∧
          ((∃ src, act = .putLoad src ∧
            (∀ cell, (PutCut.toScalar cell).isSome → Follows (L.program a) a (k [some cell]) rest (some cell)) ∧
            (∀ vs, (∀ cell, vs = [some cell] → PutCut.toScalar cell = none) → ∃ err, k vs = .error err)) ∨
           ((∀ src, act ≠ .putLoad src) ∧ ∀ vs, Follows (L.program a) a (k vs) rest none))

private theorem k1PrefixInv_initial {L : Dist.Launch (Except String Scale.Cursor)} {sm wm : Dist.Mode}
    (hf : (∀ a, (L.start a).isSome ↔ (k1ActsOf sm wm a).isSome) ∧
          (∀ a pc acts, L.start a = some pc → k1ActsOf sm wm a = some acts →
            Follows (L.program a) a pc acts none))
    (init : DistState) : K1PrefixInv L sm wm (L.initial init) := by
  refine ⟨rfl, (fun _ ho => by cases ho), fun a ha => ?_, fun a acts ha => ?_⟩
  · have hnone : L.start a = none := by
      cases hs : L.start a with
      | none => rfl
      | some pc =>
        have := (hf.1 a).1 (by simp [hs])
        simp [ha] at this
    simp [Launch.initial, hnone]
  · have hsome : (L.start a).isSome := (hf.1 a).2 (by simp [ha])
    obtain ⟨pc, hpc⟩ := Option.isSome_iff_exists.mp hsome
    have hfol := hf.2 a pc acts hpc ha
    refine ⟨0, none, Nat.zero_le _, rfl, ?_⟩
    simp only [Launch.initial, hpc, Option.map_some]
    cases pc with
    | error _ => trivial
    | ok c => simpa using hfol

private theorem k1Raw_segment_error (p : Program) (w : CellWrites) (a : Agent) (err : String) (σ : DistState) :
    (((k1RawLaunchOf p w).program a).segment (.error err)).run σ = none := by
  simp only [k1RawLaunchOf, Unroll.threadLaunchWith]
  cases k1ThreadsOf p a with
  | none => rfl
  | some sa => dsimp only; split <;> rfl

private theorem k1Raw_next_error (p : Program) (w : CellWrites) (a : Agent) (err : String) (σ : DistState) :
    ((k1RawLaunchOf p w).program a).next (.error err) σ = .finish := by
  simp only [k1RawLaunchOf, Unroll.threadLaunchWith]
  cases k1ThreadsOf p a with
  | none => rfl
  | some sa => dsimp only; split <;> rfl

private theorem k1PrefixInv_step {L : Dist.Launch (Except String Scale.Cursor)} {sm wm : Dist.Mode}
    (herr : ∀ a err σ, ((L.program a).segment (.error err)).run σ = none)
    {s u : Config (Except String Scale.Cursor)} {ch : Choice}
    (inv : K1PrefixInv L sm wm s) (hstep : step L s ch u) : K1PrefixInv L sm wm u := by
  cases hstep with
  | deliver hout => rw [inv.pending_nil] at hout; simp at hout
  | @segment a pc seg mem atPC hcode _ _ hsucc =>
    cases ha : k1ActsOf sm wm a with
    | none => rw [inv.non_act a ha] at atPC; cases atPC
    | some acts =>
      obtain ⟨n, pend, hle, htr, hst⟩ := inv.actor_state a acts ha
      rw [atPC] at hst
      cases pc with
      | error err => rw [hcode, herr] at hsucc; cases hsucc
      | ok c =>
        have hseg_empty : seg.reads s.mem = ∅ ∧ seg.writes s.mem = ∅ := by
          rw [hcode]
          generalize acts.drop n = rem at hst
          cases hst with
          | finish h => exact ⟨(h s.mem).2.1, (h s.mem).2.2.1⟩
          | stepNonLoad _ _ h _ => exact ⟨(h s.mem).2.1, (h s.mem).2.2.1⟩
          | stepLoad h _ _ => exact ⟨(h s.mem).2.1, (h s.mem).2.2.1⟩
        have htrace_eq : Machine.trace ⟨mem, s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)], s.pending⟩ =
            s.trace := by
          simp [Machine.trace, Occurrence.event?]
        refine ⟨inv.pending_nil, ?_, ?_, ?_⟩
        · intro o ho
          simp only [List.mem_append, List.mem_singleton] at ho
          rcases ho with ho | rfl
          · exact inv.hist_ok o ho
          · exact .inl ⟨a, by rw [hseg_empty.1, hseg_empty.2], by simp [ha]⟩
        · intro b hb
          have hne : b ≠ a := fun he => by subst he; rw [ha] at hb; cases hb
          simp only [Function.update_of_ne hne]
          exact inv.non_act b hb
        · intro b bActs hb
          by_cases heq : b = a
          · subst heq
            rw [ha] at hb; cases hb
            refine ⟨n, pend, hle, by simpa only [htrace_eq] using htr, ?_⟩
            simp only [Function.update_self]
            generalize hdrop : acts.drop n = rem at hst
            cases hst with
            | finish h =>
              rw [(h s.mem).2.2.2]; simp only [Next.cursor]
              have := List.drop_eq_nil_iff.mp hdrop
              omega
            | @stepNonLoad c act e d k rest _ hmat hnl hseg hcont =>
              rw [(hseg s.mem).2.2.2]; simp only [Next.cursor]
              exact ⟨trivial, trivial, act, rest, rfl, hmat, .inr ⟨hnl, hcont⟩⟩
            | @stepLoad c src k rest hseg hcont hnone =>
              rw [(hseg s.mem).2.2.2]; simp only [Next.cursor]
              exact ⟨trivial, trivial, .putLoad src, rest, rfl, ⟨rfl, rfl⟩, .inl ⟨src, rfl, hcont, hnone⟩⟩
          · obtain ⟨nb, pb, hleb, htrb, hstb⟩ := inv.actor_state b bActs hb
            refine ⟨nb, pb, hleb, by simpa only [htrace_eq] using htrb, ?_⟩
            simp only [Function.update_of_ne heq]
            exact hstb
  | @fire a h t k final values atPC _ events =>
    cases ha : k1ActsOf sm wm a with
    | none => rw [inv.non_act a ha] at atPC; cases atPC
    | some acts =>
      obtain ⟨n, pend, hle, htr, hst⟩ := inv.actor_state a acts ha
      rw [atPC] at hst
      obtain ⟨rfl, hactA, act, rest, hdrop, hmat, hkind⟩ := hst
      cases events with
      | @cons _ _ mem pend' v _ _ _ _ _ _ hfire hrest =>
        cases hrest with
        | nil =>
          have hEv : h.event = act.eventOf := K1Act.matches_event hmat
          have hpend_nil : pend' = [] := by
            cases hfire with
            | initiate _ _ => exact absurd hEv.symm (act.not_initiate _)
            | _ => exact inv.pending_nil
          have htrace_snoc : Machine.trace ⟨mem, s.history ++ [.issued a h], pend'⟩ =
              s.trace ++ [(a, act.eventOf)] := by
            simp [Machine.trace, Occurrence.event?, hactA, hEv]
          have hn_lt : n < acts.length := by
            have := congrArg List.length hdrop
            simp only [List.length_drop, List.length_cons] at this
            omega
          have htake_succ : acts.take (n + 1) = acts.take n ++ [act] := by
            have hget : acts[n]? = some act := by
              have h1 : (acts.drop n)[0]? = acts[n + 0]? := List.getElem?_drop
              rw [Nat.add_zero, hdrop] at h1; exact h1.symm
            rw [List.take_add_one, hget]; rfl
          refine ⟨hpend_nil, ?_, ?_, ?_⟩
          · intro o ho
            simp only [List.mem_append, List.mem_singleton] at ho
            rcases ho with ho | rfl
            · exact inv.hist_ok o ho
            · exact .inr ⟨a, h, rfl, hactA, by simp [ha]⟩
          · intro b hb
            have hne : b ≠ a := fun he => by subst he; rw [ha] at hb; cases hb
            simp only [Function.update_of_ne hne]
            exact inv.non_act b hb
          · intro b bActs hb
            by_cases heq : b = a
            · subst heq
              rw [ha] at hb; cases hb
              have htr_new : (Machine.trace ⟨mem, s.history ++ [.issued b h], pend'⟩).filter
                  (fun y => decide (y.1 = b)) =
                  (acts.take (n + 1)).map (fun x => (b, x.eventOf)) := by
                rw [htrace_snoc, List.filter_append, htr, htake_succ, List.map_append]
                simp
              have hdrop_succ : acts.drop (n + 1) = rest := by
                have := congrArg List.tail hdrop
                simpa [List.tail_drop] using this
              rcases hkind with ⟨src, rfl, hcont, hnone⟩ | ⟨hnl, hcont⟩
              · cases h with
                | mk actor ev dat =>
                  dsimp only at hactA hmat; subst hactA
                  obtain ⟨rfl, rfl⟩ := hmat
                  cases hfire with
                  | load _ _ _ =>
                    by_cases hsc : (PutCut.toScalar (s.mem.cell src)).isSome = Bool.true
                    · refine ⟨n + 1, some (s.mem.cell src), by omega, htr_new, ?_⟩
                      simp only [Function.update_self]
                      have hfol := hcont (s.mem.cell src) hsc
                      cases hk : k [some (s.mem.cell src)] with
                      | error _ => trivial
                      | ok c' => rw [hk] at hfol; rwa [hdrop_succ]
                    · have hnone' : PutCut.toScalar (s.mem.cell src) = none := by
                        cases hopt : PutCut.toScalar (s.mem.cell src) with
                        | none => rfl
                        | some v => simp [hopt] at hsc
                      obtain ⟨err, herr'⟩ := hnone [some (s.mem.cell src)] (fun _ heq => by cases heq; exact hnone')
                      refine ⟨n + 1, none, by omega, htr_new, ?_⟩
                      simp only [Function.update_self, herr']
              · refine ⟨n + 1, none, by omega, htr_new, ?_⟩
                simp only [Function.update_self]
                have hfol := hcont [v]
                cases hk : k [v] with
                | error _ => trivial
                | ok c' => rw [hk] at hfol; rwa [hdrop_succ]
            · obtain ⟨nb, pb, hleb, htrb, hstb⟩ := inv.actor_state b bActs hb
              have htr_other : (Machine.trace ⟨mem, s.history ++ [.issued a h], pend'⟩).filter
                  (fun y => decide (y.1 = b)) =
                  s.trace.filter (fun y => decide (y.1 = b)) := by
                rw [htrace_snoc, List.filter_append]
                have hne' : a ≠ b := fun h => heq h.symm
                simp [hne']
              refine ⟨nb, pb, hleb, by rw [htr_other, htrb], ?_⟩
              simp only [Function.update_of_ne heq]
              exact hstb

private theorem k1PrefixInv_run {L : Dist.Launch (Except String Scale.Cursor)} {sm wm : Dist.Mode}
    (hf : (∀ a, (L.start a).isSome ↔ (k1ActsOf sm wm a).isSome) ∧
          (∀ a pc acts, L.start a = some pc → k1ActsOf sm wm a = some acts →
            Follows (L.program a) a pc acts none))
    (herr : ∀ a err σ, ((L.program a).segment (.error err)).run σ = none)
    {init : DistState} {sched : Schedule} {f : Config (Except String Scale.Cursor)}
    (run : Run L (L.initial init) sched f) : K1PrefixInv L sm wm f := by
  have hgo : ∀ {s f : Config (Except String Scale.Cursor)} {cs : Schedule},
      K1PrefixInv L sm wm s → Run L s cs f → K1PrefixInv L sm wm f := by
    intro s f cs inv hr
    induction hr with
    | nil => exact inv
    | cons hst _ ih => exact ih (k1PrefixInv_step herr inv hst)
  exact hgo (k1PrefixInv_initial hf init) run

/-! ### `RosterDiscipline` for all 8 K1 threads (unconditional over all `init : DistState`) -/

private theorem rosterDiscipline_prefix {L : Dist.Launch P} {pre post : Trace}
    (h : RosterDiscipline L (pre ++ post)) : RosterDiscipline L pre := by
  intro p1 x p2 he c hb
  exact h p1 x (p2 ++ post) (by rw [he, List.append_assoc, List.cons_append]) c hb

private def k1BarriersOk (cta : Cta) : Nat → Bool → List K1Act → Prop
  | _, _, [] => True
  | k, Bool.false, .syncBump c ph :: xs => c = cta ∧ ph = 2 * k ∧ k1BarriersOk cta (k + 1) Bool.true xs
  | _, Bool.true, .syncBump _ _ :: _ => False
  | k, Bool.true, .syncWait c ph :: xs => c = cta ∧ ph = 2 * (k - 1) + 1 ∧ k1BarriersOk cta k Bool.false xs
  | _, Bool.false, .syncWait _ _ :: _ => False
  | k, w, _ :: xs => k1BarriersOk cta k w xs

/-- Barrier-phase sequence invariant for one CTA member `a` on CTA `c = ⟨r, [pid]⟩` (`r < 2, pid < 2`). -/
private theorem k1_barriers_roster_aux {L : Dist.Launch P}
    (hros : ∀ r pid, r < 2 → pid < 2 →
      L.roster (SyncCut.phaseObject ⟨r, [pid]⟩ 2) = some [.thread ⟨r, [pid]⟩ 0 0, .thread ⟨r, [pid]⟩ 0 1])
    (hinit : ∀ c, L.initialCount c = 0)
    (r pid t : Nat) (hr : r < 2) (hp : pid < 2) (ht : t < 2) :
    let cta : Cta := ⟨r, [pid]⟩
    let a : Agent := .thread cta 0 t
    let phi : Counter := SyncCut.phaseObject cta 2
    ∀ (acts : List K1Act) (pre : Trace) (m : Nat) (expectWait : Bool),
      RosterDiscipline L pre →
      Trace.arrivals pre a phi = m →
      (expectWait = Bool.true → 0 < m) →
      (expectWait = Bool.false → m = 0 ∨ (a, .wait phi .ge (m * 2) (.atomic .cta .acquire)) ∈ pre) →
      k1BarriersOk cta m expectWait acts →
      RosterDiscipline L (pre ++ acts.map (fun act => (a, act.eventOf))) := by
  intro cta a phi acts
  induction acts with
  | nil =>
    intro pre _ _ hpre _ _ _ _
    simpa using hpre
  | cons act rest ih =>
    intro pre m ew hpre harr hpos hwait hok
    have hmem : a ∈ [.thread cta 0 0, .thread cta 0 1] := by
      dsimp only [a]; interval_cases t <;> simp
    have hnd : ([.thread cta 0 0, .thread cta 0 1] : List Agent).Nodup := by
      simp
    have hros' : L.roster phi = some [.thread cta 0 0, .thread cta 0 1] := hros r pid hr hp
    have hstep_snoc : ∀ (hR : ∀ c, c.IsBarrier →
        (∀ b, act.eventOf.bump? = some b → b.counter = c →
          ∃ members md, L.roster c = some members ∧ members.Nodup ∧ L.initialCount c = 0 ∧
            a ∈ members ∧ b = ⟨c, .add, 1, md⟩ ∧
            (Trace.arrivals pre a c = 0 ∨
              ∃ m', (a, .wait c .ge (Trace.arrivals pre a c * members.length) m') ∈ pre)) ∧
        ∀ cmp n md members, act.eventOf = .wait c cmp n md → L.roster c = some members →
          a ∈ members ∧ cmp = .ge ∧ 0 < Trace.arrivals pre a c ∧
            n = Trace.arrivals pre a c * members.length),
        RosterDiscipline L (pre ++ [(a, act.eventOf)]) := by
      intro hR p1 y p2 he c hb
      rcases List.eq_nil_or_concat p2 with rfl | ⟨p2', z, rfl⟩
      · have h1 := List.append_inj' he rfl
        have hp1 : p1 = pre := h1.1.symm
        have hy : y = (a, act.eventOf) := by simpa using h1.2.symm
        subst hp1; subst hy
        exact hR c hb
      · have he' : pre ++ [(a, act.eventOf)] = (p1 ++ y :: p2') ++ [z] := by simpa using he
        have hp1 : pre = p1 ++ y :: p2' := (List.append_inj' he' rfl).1
        exact hpre p1 y p2' hp1 c hb
    cases act with
    | syncBump c ph =>
      rcases ew with _ | _
      · obtain ⟨rfl, rfl, hok'⟩ := hok
        have hev : (K1Act.syncBump cta (2 * m)).eventOf =
            .bump ⟨phi, .add, 1, .atomic .cta .release⟩ := SyncCut.half_even cta m
        have hpre' : RosterDiscipline L (pre ++ [(a, (K1Act.syncBump cta (2 * m)).eventOf)]) := by
          apply hstep_snoc
          intro c' _
          rw [hev]
          refine ⟨fun b hb hc => ?_, (fun _ _ _ _ hw => by cases hw)⟩
          simp only [Event.bump?, Option.some.injEq] at hb
          subst hb; subst hc
          refine ⟨_, .atomic .cta .release, hros', hnd, hinit _, hmem, rfl, ?_⟩
          rw [harr]
          rcases hwait rfl with hm0 | hmemW
          · exact .inl hm0
          · exact .inr ⟨.atomic .cta .acquire, hmemW⟩
        have harr' : Trace.arrivals (pre ++ [(a, (K1Act.syncBump cta (2 * m)).eventOf)]) a phi = m + 1 := by
          rw [hev]; simp [Trace.arrivals, Event.bump?, ← harr]
        have := ih (pre ++ [(a, (K1Act.syncBump cta (2 * m)).eventOf)]) (m + 1) Bool.true
          hpre' harr' (fun _ => Nat.succ_pos m) (fun h => by cases h) hok'
        simpa [List.append_assoc] using this
      · exact False.elim hok
    | syncWait c ph =>
      rcases ew with _ | _
      · exact False.elim hok
      · obtain ⟨rfl, rfl, hok'⟩ := hok
        have hmpos : 0 < m := hpos rfl
        have hm1 : m - 1 + 1 = m := by omega
        have hev : (K1Act.syncWait cta (2 * (m - 1) + 1)).eventOf =
            .wait phi .ge (m * 2) (.atomic .cta .acquire) := by
          simpa [hm1] using SyncCut.half_odd cta (m - 1)
        have hpre' : RosterDiscipline L (pre ++ [(a, (K1Act.syncWait cta (2 * (m - 1) + 1)).eventOf)]) := by
          apply hstep_snoc
          intro c' _
          rw [hev]
          refine ⟨(fun _ hb => by cases hb), fun cmp n md members hw hrm => ?_⟩
          cases hw
          rw [hros'] at hrm; cases hrm
          rw [harr]
          exact ⟨hmem, rfl, hmpos, rfl⟩
        have harr' : Trace.arrivals (pre ++ [(a, (K1Act.syncWait cta (2 * (m - 1) + 1)).eventOf)]) a phi = m := by
          simp only [Trace.arrivals, List.countP_append, List.countP_cons, List.countP_nil, hev,
            Event.bump?, Option.map_none, reduceCtorEq, and_false, decide_false]
          exact harr
        have hmemW : (a, .wait phi .ge (m * 2) (.atomic .cta .acquire)) ∈
            pre ++ [(a, (K1Act.syncWait cta (2 * (m - 1) + 1)).eventOf)] := by
          rw [hev]; simp
        have := ih (pre ++ [(a, (K1Act.syncWait cta (2 * (m - 1) + 1)).eventOf)]) m Bool.false
          hpre' harr' (fun h => by cases h) (fun _ => .inr hmemW) hok'
        simpa [List.append_assoc] using this
    | waitSig p v md | storeSig p v md | putLoad p | putStore p =>
      have hnonSync : ∀ (act' : K1Act),
          (∀ b, act'.eventOf.bump? = some b → ¬ b.counter.IsBarrier) →
          (∀ c cmp n md', act'.eventOf = .wait c cmp n md' → ¬ c.IsBarrier) →
          act'.eventOf.bump? = none →
          k1BarriersOk cta m ew rest →
          RosterDiscipline L (pre ++ ((a, act'.eventOf) :: rest.map (fun x => (a, x.eventOf)))) := by
        intro act' hnbB hnbW hbn hok'
        have hpre' : RosterDiscipline L (pre ++ [(a, act'.eventOf)]) := by
          intro p1 y p2 he c hb
          rcases List.eq_nil_or_concat p2 with rfl | ⟨p2', z, rfl⟩
          · have h1 := List.append_inj' he rfl
            have hp1 : p1 = pre := h1.1.symm
            have hy : y = (a, act'.eventOf) := by simpa using h1.2.symm
            subst hp1; subst hy
            exact ⟨fun b hbm hc => absurd (hc ▸ hb) (hnbB b hbm),
                   fun cmp n md' _ hw _ => absurd hb (hnbW c cmp n md' hw)⟩
          · have he' : pre ++ [(a, act'.eventOf)] = (p1 ++ y :: p2') ++ [z] := by simpa using he
            have hp1 : pre = p1 ++ y :: p2' := (List.append_inj' he' rfl).1
            exact hpre p1 y p2' hp1 c hb
        have harr' : Trace.arrivals (pre ++ [(a, act'.eventOf)]) a phi = m := by
          simp only [Trace.arrivals, List.countP_append, List.countP_cons, List.countP_nil,
            hbn, Option.map_none, reduceCtorEq, and_false, decide_false]
          exact harr
        have hwait' : ew = Bool.false → m = 0 ∨
            (a, .wait phi .ge (m * 2) (.atomic .cta .acquire)) ∈ pre ++ [(a, act'.eventOf)] := by
          intro h; rcases hwait h with h0 | hm'
          · exact .inl h0
          · exact .inr (List.mem_append_left _ hm')
        have := ih (pre ++ [(a, act'.eventOf)]) m ew hpre' harr' hpos hwait' hok'
        simpa [List.append_assoc] using this
      all_goals
        refine hnonSync _ (fun _ hb => by cases hb)
          (fun _ _ _ _ hw => by cases hw; try simp [Counter.IsBarrier]) rfl ?_
        rcases ew with _ | _ <;> exact hok

private theorem k1Raw_rosters_param (p : Program) (w : CellWrites) (sm wm : Dist.Mode)
    (hf : (∀ a, ((k1RawLaunchOf p w).start a).isSome ↔ (k1ActsOf sm wm a).isSome) ∧
          (∀ a pc acts, (k1RawLaunchOf p w).start a = some pc → k1ActsOf sm wm a = some acts →
            Follows ((k1RawLaunchOf p w).program a) a pc acts none))
    (init : DistState) (sched : Schedule) (f : Config (Except String Scale.Cursor))
    (run : Run (k1RawLaunchOf p w) ((k1RawLaunchOf p w).initial init) sched f) :
    RosterDiscipline (k1RawLaunchOf p w) f.trace := by
  have inv := k1PrefixInv_run hf (k1Raw_segment_error p w) run
  refine RosterDiscipline.of_actors fun x => ?_
  cases hx : k1ActsOf sm wm x with
  | none =>
    have hnil : f.trace.filter (fun y => decide (y.1 = x)) = [] := by
      rw [List.filter_eq_nil_iff]
      intro y hy
      simp only [Machine.trace, List.mem_filterMap] at hy
      obtain ⟨o, ho, heo⟩ := hy
      rcases inv.hist_ok o ho with ⟨a, rfl, _⟩ | ⟨a, em, rfl, hact, hsome⟩
      · simp [Occurrence.event?] at heo
      · simp only [Occurrence.event?, Option.some.injEq] at heo
        subst heo; dsimp only; rw [hact]
        intro heq; simp only [decide_eq_true_eq] at heq; subst heq
        simp [hx] at hsome
    rw [hnil]
    intro pre _ _ he; cases pre <;> cases he
  | some acts =>
    obtain ⟨n, _, hle, htr, _⟩ := inv.actor_state x acts hx
    rw [htr]
    have hfull : RosterDiscipline (k1RawLaunchOf p w) (acts.map (fun act => (x, act.eventOf))) →
        RosterDiscipline (k1RawLaunchOf p w) ((acts.take n).map (fun act => (x, act.eventOf))) := by
      intro hF
      have hsp : acts.map (fun act => (x, act.eventOf)) =
          (acts.take n).map (fun act => (x, act.eventOf)) ++ (acts.drop n).map (fun act => (x, act.eventOf)) := by
        rw [← List.map_append, List.take_append_drop]
      rw [hsp] at hF
      exact rosterDiscipline_prefix hF
    apply hfull
    have hros : ∀ r pid, r < 2 → pid < 2 →
        (k1RawLaunchOf p w).roster (SyncCut.phaseObject ⟨r, [pid]⟩ 2) =
          some [.thread ⟨r, [pid]⟩ 0 0, .thread ⟨r, [pid]⟩ 0 1] := fun r pid hr hp => by
      simpa [k1RawLaunchOf, Unroll.threadLaunchWith, Unroll.threadLaunchLibWith, k1Env] using
        k1Roster_phase r pid hr hp
    have hinit : ∀ c, (k1RawLaunchOf p w).initialCount c = 0 := fun c => by
      cases c <;> rfl
    have hbase : RosterDiscipline (k1RawLaunchOf p w) [] := fun pre _ _ he => by
      cases pre <;> cases he
    cases x with
    | thread c g t =>
      cases c with
      | mk r ps =>
        cases ps with
        | nil => simp [k1ActsOf] at hx
        | cons pid rest =>
          cases rest with
          | nil =>
            cases g with
            | zero =>
              by_cases hr : r < 2
              · by_cases hp : pid < 2
                · by_cases ht : t < 2
                  · interval_cases pid <;> interval_cases t
                    · simp only [k1ActsOf, hr, ↓reduceIte, Option.some.injEq] at hx; subst hx
                      have := k1_barriers_roster_aux hros hinit r 0 0 hr (by omega) (by omega)
                        (k1Prod0Acts sm wm r) [] 0 Bool.false hbase rfl (fun h => by cases h) (fun _ => .inl rfl)
                        (by simp [k1BarriersOk, k1Prod0Acts, k1Prod0IterActs, k1ProdPutActs, k1ProdCta])
                      simpa using this
                    · simp only [k1ActsOf, hr, ↓reduceIte, Option.some.injEq] at hx; subst hx
                      have := k1_barriers_roster_aux hros hinit r 0 1 hr (by omega) (by omega)
                        (k1Prod1Acts r) [] 0 Bool.false hbase rfl (fun h => by cases h) (fun _ => .inl rfl)
                        (by simp [k1BarriersOk, k1Prod1Acts, k1Prod1IterActs, k1ProdPutActs, k1ProdCta])
                      simpa using this
                    · simp only [k1ActsOf, hr, ↓reduceIte, Option.some.injEq] at hx; subst hx
                      have := k1_barriers_roster_aux hros hinit r 1 0 hr (by omega) (by omega)
                        (k1Cons0Acts sm wm r) [] 0 Bool.false hbase rfl (fun h => by cases h) (fun _ => .inl rfl)
                        (by simp [k1BarriersOk, k1Cons0Acts, k1Cons0IterActs, k1ConsPutActs, k1ConsCta])
                      simpa using this
                    · simp only [k1ActsOf, hr, ↓reduceIte, Option.some.injEq] at hx; subst hx
                      have := k1_barriers_roster_aux hros hinit r 1 1 hr (by omega) (by omega)
                        (k1Cons1Acts r) [] 0 Bool.false hbase rfl (fun h => by cases h) (fun _ => .inl rfl)
                        (by simp [k1BarriersOk, k1Cons1Acts, k1Cons1IterActs, k1ConsPutActs, k1ConsCta])
                      simpa using this
                  · rcases pid with _ | _ | _ <;> rcases t with _ | _ | _ <;> simp [k1ActsOf] at hx <;> omega
                · rcases pid with _ | _ | _ <;> rcases t with _ | _ | _ <;> simp [k1ActsOf] at hx <;> omega
              · rcases pid with _ | _ | _ <;> rcases t with _ | _ | _ <;> simp [k1ActsOf, hr] at hx
            | succ _ => simp [k1ActsOf] at hx
          | cons _ _ => simp [k1ActsOf] at hx
    | _ => simp [k1ActsOf] at hx

/-! ### `UnrollStartsWith`, `NextLocal` on `wrapLaunch`, `SoundLaunch`, and Raw↔Wrap Equivalence -/

private theorem k1Raw_startsWith_param (p : Program) (w : CellWrites) (wScope wSem sScope : String)
    (hargs : ∀ r pid t : Fin 2, k1ArgsOf p r.val pid.val t.val = .ok (k1ArgsVal r.val pid.val t.val))
    (hbody : k1BodyOf p = k1ParamBody wScope wSem sScope)
    (hunif : Nested.uniformCheck (k1BodyOf p) = .ok ()) :
    UnrollStartsWith Cursor.resolveCutWithPutBlock (k1RawLaunchOf p w) := by
  have hthr : ∀ a, k1ThreadsOf p a =
      match a with
      | .thread ⟨r, [pid]⟩ 0 t =>
        if r < 2 ∧ pid < 2 ∧ t < 2 then some (k1ArgsVal r pid t) else none
      | _ => none := by
    intro a; unfold k1ThreadsOf
    cases a with
    | thread c g t =>
      cases c with
      | mk r ps =>
        cases ps with
        | nil => rfl
        | cons pid rest =>
          cases rest with
          | nil =>
            cases g with
            | zero =>
              by_cases h : r < 2 ∧ pid < 2 ∧ t < 2
              · obtain ⟨hr, hp, ht⟩ := h
                simp only [hr, hp, ht, and_self, ↓reduceIte, hargs ⟨r, hr⟩ ⟨pid, hp⟩ ⟨t, ht⟩]; rfl
              · simp only [h, ↓reduceIte]
            | succ _ => rfl
          | cons _ _ => rfl
    | _ => rfl
  intro a pc hs
  simp only [k1RawLaunchOf, Unroll.threadLaunchWith, Unroll.threadLaunch, Nested.threadLaunch,
    Scale.threadLaunch, hunif, hthr a] at hs
  cases a with
  | thread c g t =>
    cases c with
    | mk r ps =>
      cases ps with
      | nil => simp at hs
      | cons pid rest =>
        cases rest with
        | nil =>
          cases g with
          | zero =>
            by_cases h : r < 2 ∧ pid < 2 ∧ t < 2
            · obtain ⟨hr, hp, ht⟩ := h
              simp only [hr, hp, ht, and_self, ↓reduceIte, Option.map_some, Option.some.injEq] at hs
              have hag := k1ArgsVal_agent ⟨r, hr⟩ ⟨pid, hp⟩ ⟨t, ht⟩
              rw [if_pos hag.symm, hbody] at hs
              have hsc := k1_unrollStart_initialCursor ⟨r, hr⟩ ⟨pid, hp⟩ ⟨t, ht⟩ k1Layout rfl wScope wSem sScope
              rw [hsc] at hs
              subst hs
              refine ⟨fun q hq => ?_, (k1ArgsVal r pid t).worker, k1SignalRegion,
                Ops.libraryAt (k1ArgsVal r pid t).worker.mode (k1ArgsVal r pid t).worker.support
                  (k1ArgsVal r pid t).worker.rounding, ?_, ?_, ?_, ?_⟩
              · cases hq
                intro nm sc hmem
                simp only [k1StartCursor, k1ArgsVal, List.mem_cons, List.not_mem_nil, or_false] at hmem
                rcases hmem with h1 | h1 | h1 | h1 | h1 <;> cases h1 <;> exact ViewName.visible_global ..
              · simp only [k1RawLaunchOf, Unroll.threadLaunchWith, hthr, hr, hp, ht, and_self, ↓reduceIte]
                rw [if_pos hag.symm]; rfl
              · simpa [ScaleArgs.worker_agent] using hag
              · exact contractsSoundAt_libraryAt (k1ArgsVal r pid t).worker
              · simp [AllocsScoped, k1ArgsVal, ScaleArgs.worker, ScaleArgs.execContext]
            · simp only [h, ↓reduceIte, Option.map_none] at hs; cases hs
          | succ _ => simp at hs
        | cons _ _ => simp at hs
  | _ => simp at hs

/-- Every reachable cursor of `k1RawLaunchOf p w` either is `.error _` or follows a suffix of its
action script (so `next` is completely independent of `σ`, giving `NextLocal` on `wrapLaunch`!). -/
private theorem k1Raw_pcReach_const_next {L : Dist.Launch (Except String Scale.Cursor)} {sm wm : Dist.Mode}
    (hf : (∀ a, (L.start a).isSome ↔ (k1ActsOf sm wm a).isSome) ∧
          (∀ a pc acts, L.start a = some pc → k1ActsOf sm wm a = some acts →
            Follows (L.program a) a pc acts none))
    (hnextErr : ∀ a err σ, (L.program a).next (.error err) σ = .finish) :
    ∀ a c, PCReach L a c →
      match c with
      | .ready (.error _) => True
      | .ready (.ok cur) => ∃ acts pend, Follows (L.program a) a (.ok cur) acts pend
      | .waiting _ _ k =>
        ∀ vs, match k vs with
          | .error _ => True
          | .ok cur => ∃ acts pend, Follows (L.program a) a (.ok cur) acts pend := by
  intro a c hr
  induction hr with
  | @start pc hs =>
    have hsome : (k1ActsOf sm wm a).isSome := (hf.1 a).1 (by simp [hs])
    obtain ⟨acts, ha⟩ := Option.isSome_iff_exists.mp hsome
    have hfol := hf.2 a pc acts hs ha
    cases pc with
    | error _ => trivial
    | ok cur => exact ⟨acts, none, hfol⟩
  | @next pc σ c' _ hc ih =>
    cases pc with
    | error err => rw [hnextErr] at hc; cases hc
    | ok cur =>
      obtain ⟨acts, pend, hfol⟩ := ih
      cases hfol with
      | finish h => rw [(h σ).2.2.2] at hc; cases hc
      | @stepNonLoad _ act e d k rest _ _ _ hseg hcont =>
        rw [(hseg σ).2.2.2] at hc; simp only [Next.cursor, Option.some.injEq] at hc; subst hc
        intro vs
        have h' := hcont vs
        cases hk : k vs with
        | error _ => trivial
        | ok c2 => rw [hk] at h'; exact ⟨rest, none, h'⟩
      | @stepLoad _ src k rest hseg hcont hnone =>
        rw [(hseg σ).2.2.2] at hc; simp only [Next.cursor, Option.some.injEq] at hc; subst hc
        intro vs
        by_cases hvs : ∃ cell, vs = [some cell] ∧ (PutCut.toScalar cell).isSome = Bool.true
        · obtain ⟨cell, rfl, hsc⟩ := hvs
          have h' := hcont cell hsc
          cases hk : k [some cell] with
          | error _ => trivial
          | ok c2 => rw [hk] at h'; exact ⟨rest, some cell, h'⟩
        · have hbad : ∀ cell, vs = [some cell] → PutCut.toScalar cell = none := by
            intro cell heq
            cases hopt : PutCut.toScalar cell with
            | none => rfl
            | some v => exact absurd ⟨cell, heq, by simp [hopt]⟩ hvs
          obtain ⟨err, herr'⟩ := hnone vs hbad
          rw [herr']; trivial
  | @fire _ _ k _ _ vs _ _ ih =>
    have h' := ih vs
    cases hkv : k vs with
    | error _ => trivial
    | ok cur => rw [hkv] at h'; exact h'

private theorem k1_localNext_param {L : Dist.Launch (Except String Scale.Cursor)} {sm wm : Dist.Mode}
    (hf : (∀ a, (L.start a).isSome ↔ (k1ActsOf sm wm a).isSome) ∧
          (∀ a pc acts, L.start a = some pc → k1ActsOf sm wm a = some acts →
            Follows (L.program a) a pc acts none))
    (hnextErr : ∀ a err σ, (L.program a).next (.error err) σ = .finish) :
    ∀ a, ((wrapLaunch L).program a).NextLocal := by
  intro a q σ τ _ _
  by_cases ho : q.owner = a
  · have hconst : (L.program a).next q.pc σ = (L.program a).next q.pc τ := by
      have hr := k1Raw_pcReach_const_next hf hnextErr a (.ready q.pc) (ho ▸ q.reach)
      cases hpc : q.pc with
      | error err => rw [hnextErr, hnextErr]
      | ok cur =>
        rw [hpc] at hr
        obtain ⟨acts, pend, hfol⟩ := hr
        cases hfol with
        | finish h => rw [(h σ).2.2.2, (h τ).2.2.2]
        | stepNonLoad _ _ h _ => rw [(h σ).2.2.2, (h τ).2.2.2]
        | stepLoad h _ _ => rw [(h σ).2.2.2, (h τ).2.2.2]
    show (if ho : q.owner = a then _ else _) = (if ho : q.owner = a then _ else _)
    rw [dif_pos ho, dif_pos ho]
    split
    · rename_i hn1
      split
      · rfl
      · rename_i h t k hn2; rw [hn1, hn2] at hconst; cases hconst
    · rename_i h t k hn1
      split
      · rename_i hn2; rw [hn1, hn2] at hconst; cases hconst
      · rename_i h' t' k' hn2; rw [hn1, hn2] at hconst; cases hconst; rfl
  · show (if ho : q.owner = a then _ else _) = (if ho : q.owner = a then _ else _)
    rw [dif_neg ho, dif_neg ho]

private theorem k1_sound_param (p : Program) (w : CellWrites)
    (wScope wSem sScope : String) (sm wm : Dist.Mode)
    (hargs : ∀ r pid t : Fin 2, k1ArgsOf p r.val pid.val t.val = .ok (k1ArgsVal r.val pid.val t.val))
    (hbody : k1BodyOf p = k1ParamBody wScope wSem sScope)
    (hunif : Nested.uniformCheck (k1BodyOf p) = .ok ())
    (hf : (∀ a, ((k1RawLaunchOf p w).start a).isSome ↔ (k1ActsOf sm wm a).isSome) ∧
          (∀ a pc acts, (k1RawLaunchOf p w).start a = some pc → k1ActsOf sm wm a = some acts →
            Follows ((k1RawLaunchOf p w).program a) a pc acts none)) :
    SoundLaunch (k1LaunchOf p w) := by
  have hsw := k1Raw_startsWith_param p w wScope wSem sScope hargs hbody hunif
  refine ⟨k1_localNext_param hf (k1Raw_next_error p w),
    wrap_footprints (unrollWithPutBlock_footprints hsw),
    wrap_pidLength fun a c hs hc => ?_,
    wrap_groups (unrollWithPutBlock_groups hsw),
    wrap_nestedPath_ownActor (unrollWithPutBlock_ownActor hsw),
    wrap_uniqueThreadPath_ownActor (unrollWithPutBlock_ownActor hsw),
    wrap_rosters (k1Raw_rosters_param p w sm wm hf)⟩
  have hsome : (k1ActsOf sm wm a).isSome := (hf.1 a).1 hs
  cases a with
  | thread c' g t =>
    cases c' with
    | mk r ps =>
      cases ps with
      | nil => simp [k1ActsOf] at hsome
      | cons pid rest =>
        cases rest with
        | nil =>
          simp only [Agent.cta?, Option.some.injEq] at hc
          subst hc; rfl
        | cons _ _ => simp [k1ActsOf] at hsome
  | _ => simp [k1ActsOf] at hsome

/-- Headline `SoundLaunch` for the wrapped shared-front-end K1 launch `k1Launch w`. -/
theorem k1_sound (w : CellWrites) : SoundLaunch (k1Launch w) :=
  k1_sound_param k1Spec w "sys" "acquire" "sys" (.atomic .sys .release) (.atomic .sys .acquire)
    k1ArgsOf_spec_eq k1Body_eq_normal k1Body_uniform_normal (k1Raw_follows_spec w)

/-- `SoundLaunch` for the GPU-scope AST negative control `k1LaunchOf k1SpecGpu w`. -/
theorem k1Gpu_sound (w : CellWrites) : SoundLaunch (k1LaunchOf k1SpecGpu w) :=
  k1_sound_param k1SpecGpu w "gpu" "acquire" "gpu" (.atomic .gpu .release) (.atomic .gpu .acquire)
    k1ArgsOf_gpu_eq k1Body_eq_gpu k1Body_uniform_gpu (k1Raw_follows_gpu w)

/-- `SoundLaunch` for the volatile-wait AST negative control `k1LaunchOf k1SpecVolatile w`. -/
theorem k1Vol_sound (w : CellWrites) : SoundLaunch (k1LaunchOf k1SpecVolatile w) :=
  k1_sound_param k1SpecVolatile w "sys" "volatile" "sys" (.atomic .sys .release) .plain
    k1ArgsOf_vol_eq k1Body_eq_vol k1Body_uniform_vol (k1Raw_follows_vol w)

/-! ### Explicit Raw↔Wrap Simulation, Fault Correspondence, and `Complete` Equivalence -/

/-- Forward run simulation from the wrapped launch `k1LaunchOf p w` to the raw shared-front-end
launch `k1RawLaunchOf p w` (preserving the entire `Machine` state: memory, history, trace, pending). -/
theorem k1_run_sim (p : Program) (w : CellWrites) {init : DistState} {sched : Schedule}
    {f : Config (RPC (k1RawLaunchOf p w))}
    (run : Run (k1LaunchOf p w) ((k1LaunchOf p w).initial init) sched f) :
    ∃ f', Run (k1RawLaunchOf p w) ((k1RawLaunchOf p w).initial init) sched f' ∧
      CfgRel (k1RawLaunchOf p w) f f' ∧ f.toMachine = f'.toMachine := by
  obtain ⟨f', run', hR⟩ := wrap_run_sim (wrap_initial_rel (k1RawLaunchOf p w) init) run
  exact ⟨f', run', hR, hR.1⟩

/-- Reverse run simulation from the raw shared-front-end launch `k1RawLaunchOf p w` to the
wrapped launch `k1LaunchOf p w` (preserving the entire `Machine` state). -/
theorem k1_run_rev (p : Program) (w : CellWrites) {init : DistState} {sched : Schedule}
    {f' : Config (Except String Scale.Cursor)}
    (run' : Run (k1RawLaunchOf p w) ((k1RawLaunchOf p w).initial init) sched f') :
    ∃ f, Run (k1LaunchOf p w) ((k1LaunchOf p w).initial init) sched f ∧
      CfgRel (k1RawLaunchOf p w) f f' ∧ f.toMachine = f'.toMachine := by
  obtain ⟨f, run, hR⟩ := wrap_run_rev_initial (k1RawLaunchOf p w) run'
  exact ⟨f, run, hR, hR.1⟩

/-- Fault correspondence: any `Fault` of a reachable `k1LaunchOf p w` configuration transfers
directly to a `Fault` of its matching `k1RawLaunchOf p w` configuration. -/
theorem k1_fault_transfer (p : Program) (w : CellWrites) {init : DistState} {sched : Schedule}
    {f : Config (RPC (k1RawLaunchOf p w))} {f' : Config (Except String Scale.Cursor)}
    (run : Run (k1LaunchOf p w) ((k1LaunchOf p w).initial init) sched f)
    (hR : CfgRel (k1RawLaunchOf p w) f f') (hf : Fault (k1LaunchOf p w) f) :
    Fault (k1RawLaunchOf p w) f' :=
  wrap_fault_transfer hR (wrap_run_own (wrap_initial_own (k1RawLaunchOf p w) init) run) hf

/-- `Complete` equivalence between matching `k1LaunchOf p w` and `k1RawLaunchOf p w` configurations. -/
theorem k1_complete_iff (p : Program) (w : CellWrites)
    {f : Config (RPC (k1RawLaunchOf p w))} {f' : Config (Except String Scale.Cursor)}
    (hR : CfgRel (k1RawLaunchOf p w) f f') :
    Complete f ↔ Complete f' :=
  ⟨wrap_complete hR, wrap_complete_rev hR⟩

/-! ## 4. Multi-Epoch Protocol Invariant, CTA `RoundEdge`, Cross-Rank `ReadsFrom`, `DRF`, `NoFault`, `Post` -/

abbrev k1Sm : Dist.Mode := .atomic .sys .release
abbrev k1Wm : Dist.Mode := .atomic .sys .acquire
abbrev k1Acts : Agent → Option (List K1Act) := k1ActsOf k1Sm k1Wm

/-- Number of events issued by actor `a` in history `h`. -/
private def occCount (h : History) (a : Agent) : Nat :=
  (h.filterMap Occurrence.event?).countP (fun y => decide (y.1 = a))

/-- Current action-script position of actor `a` in configuration `f`. -/
private def k1Pos (f : Config (Except String Scale.Cursor)) (a : Agent) : Nat :=
  occCount f.history a

private theorem occCount_eq_filter_len (h : History) (a : Agent) :
    occCount h a = ((h.filterMap Occurrence.event?).filter (fun y => decide (y.1 = a))).length := by
  simp [occCount, List.countP_eq_length_filter]

private theorem occCount_append (h1 h2 : History) (a : Agent) :
    occCount (h1 ++ h2) a = occCount h1 a + occCount h2 a := by
  simp [occCount, List.filterMap_append, List.countP_append]

private theorem occCount_take_mono {h : History} {i j : Nat} (hij : i ≤ j) (a : Agent) :
    occCount (h.take i) a ≤ occCount (h.take j) a := by
  have hsp := (List.take_append_drop i (h.take j)).symm
  rw [List.take_take, Nat.min_eq_left hij] at hsp
  rw [hsp, occCount_append]; omega

private theorem occCount_take_issued {h : History} {i : Nat} {a : Agent} {x : Emission}
    (hi : h[i]? = some (.issued a x)) (hact : x.actor = a) :
    occCount (h.take (i + 1)) a = occCount (h.take i) a + 1 := by
  rw [List.take_add_one, hi, Option.toList_some, occCount_append]
  simp [occCount, Occurrence.event?, hact]

private theorem occCount_take_lt_of_issued {h : History} {i j : Nat} {a : Agent} {x y : Emission}
    (hi : h[i]? = some (.issued a x)) (hxa : x.actor = a)
    (hj : h[j]? = some (.issued a y)) (hya : y.actor = a) :
    i < j ↔ occCount (h.take i) a < occCount (h.take j) a := by
  constructor
  · intro hlt
    have h1 := occCount_take_issued hi hxa
    have h2 := occCount_take_mono (h := h) (by omega : i + 1 ≤ j) a
    omega
  · intro hlt
    by_contra hge
    have hji : j ≤ i := Nat.le_of_not_lt hge
    rcases Nat.eq_or_lt_of_le hji with rfl | hgt
    · omega
    · have h1 := occCount_take_issued hj hya
      have h2 := occCount_take_mono (h := h) (by omega : j + 1 ≤ i) a
      omega

private theorem k1PrefixInv_pos_eq {L : Dist.Launch (Except String Scale.Cursor)} {sm wm : Dist.Mode}
    {f : Config (Except String Scale.Cursor)} (inv : K1PrefixInv L sm wm f)
    {a : Agent} {acts : List K1Act} (ha : k1ActsOf sm wm a = some acts) :
    k1Pos f a ≤ acts.length ∧
    f.trace.filter (fun y => decide (y.1 = a)) = (acts.take (k1Pos f a)).map (fun act => (a, act.eventOf)) := by
  obtain ⟨n, _, hle, htr, _⟩ := inv.actor_state a acts ha
  have hlen : k1Pos f a = n := by
    rw [k1Pos, occCount_eq_filter_len]
    change (f.trace.filter (fun y => decide (y.1 = a))).length = n
    rw [htr, List.length_map, List.length_take, Nat.min_eq_left hle]
  rw [hlen]
  exact ⟨hle, htr⟩

/-- Every issued occurrence at index `i` of actor `a` corresponds to action `k = occCount (h.take i) a`
in `acts`, with `k < k1Pos f a` and `x.event = acts[k].eventOf`. -/
private theorem k1PrefixInv_at_issued {L : Dist.Launch (Except String Scale.Cursor)} {sm wm : Dist.Mode}
    {f : Config (Except String Scale.Cursor)} (inv : K1PrefixInv L sm wm f)
    {i : Nat} {a : Agent} {x : Emission} {acts : List K1Act}
    (ha : k1ActsOf sm wm a = some acts)
    (hi : f.history[i]? = some (.issued a x)) (hxa : x.actor = a) :
    let k := occCount (f.history.take i) a
    k < k1Pos f a ∧ k < acts.length ∧ ∃ act, acts[k]? = some act ∧ x.event = act.eventOf := by
  obtain ⟨hle, htr⟩ := k1PrefixInv_pos_eq inv ha
  have hi_lt : i < f.history.length := (List.getElem?_eq_some_iff.mp hi).1
  have hsp : f.history = f.history.take i ++ .issued a x :: f.history.drop (i + 1) := by
    have h1 := List.take_append_drop i f.history
    have h2 : f.history.drop i = .issued a x :: f.history.drop (i + 1) := by
      rw [List.drop_eq_getElem_cons hi_lt]
      have hg : f.history[i] = .issued a x := Option.some.inj (by rw [← List.getElem?_eq_getElem hi_lt, hi])
      rw [hg]
    rw [← h2, h1]
  have hflt : f.trace.filter (fun y => decide (y.1 = a)) =
      ((f.history.take i).filterMap Occurrence.event?).filter (fun y => decide (y.1 = a)) ++
      (a, x.event) :: ((f.history.drop (i + 1)).filterMap Occurrence.event?).filter (fun y => decide (y.1 = a)) := by
    conv_lhs => unfold Machine.trace; rw [hsp]
    simp [List.filterMap_append, List.filter_append, Occurrence.event?, hxa]
  set k := occCount (f.history.take i) a
  have hk_len : (((f.history.take i).filterMap Occurrence.event?).filter (fun y => decide (y.1 = a))).length = k :=
    (occCount_eq_filter_len (f.history.take i) a).symm
  have hget_tr : (f.trace.filter (fun y => decide (y.1 = a)))[k]? = some (a, x.event) := by
    rw [hflt, List.getElem?_append_right (by omega), hk_len, Nat.sub_self]; rfl
  rw [htr] at hget_tr
  have hk_lt_pos : k < k1Pos f a := by
    have := (List.getElem?_eq_some_iff.mp hget_tr).1
    simp only [List.length_map, List.length_take, Nat.min_eq_left hle] at this
    exact this
  have hk_lt_acts : k < acts.length := Nat.lt_of_lt_of_le hk_lt_pos hle
  rw [List.getElem?_map, List.getElem?_take_of_lt hk_lt_pos] at hget_tr
  obtain ⟨act, hact, heq⟩ := Option.map_eq_some_iff.mp hget_tr
  exact ⟨hk_lt_pos, hk_lt_acts, act, hact, (Prod.mk.inj heq).2.symm⟩

/-- Conversely, for every `k < k1Pos f a`, there is a unique history index `i` where actor `a`
issued its `k`-th action `acts[k]`. -/
private theorem k1PrefixInv_exists_issued {L : Dist.Launch (Except String Scale.Cursor)} {sm wm : Dist.Mode}
    {f : Config (Except String Scale.Cursor)} (inv : K1PrefixInv L sm wm f)
    {a : Agent} {acts : List K1Act} (ha : k1ActsOf sm wm a = some acts)
    {k : Nat} (hk : k < k1Pos f a) :
    ∃ i x, i < f.history.length ∧ f.history[i]? = some (.issued a x) ∧ x.actor = a ∧
      occCount (f.history.take i) a = k := by
  have hex : ∀ (h : History),
      (∀ o ∈ h, (∃ b, o = .segment b ∅ ∅) ∨ (∃ b x, o = .issued b x ∧ x.actor = b)) →
      ∀ k, k < occCount h a →
      ∃ i x, i < h.length ∧ h[i]? = some (.issued a x) ∧ x.actor = a ∧ occCount (h.take i) a = k := by
    intro h
    induction h using List.reverseRecOn with
    | nil => intro _ k hk; simp [occCount] at hk
    | append_singleton hs o ih =>
      intro hok k hk
      have hok_s : ∀ o' ∈ hs, (∃ b, o' = .segment b ∅ ∅) ∨ (∃ b x, o' = .issued b x ∧ x.actor = b) :=
        fun o' ho' => hok o' (List.mem_append_left _ ho')
      rcases hok o (by simp) with ⟨b, rfl⟩ | ⟨b, x, rfl, hxb⟩
      · have hcnt : occCount (hs ++ [.segment b ∅ ∅]) a = occCount hs a := by
          rw [occCount_append]; simp [occCount, Occurrence.event?]
        rw [hcnt] at hk
        obtain ⟨i, x, hilt, hgi, hxa, hci⟩ := ih hok_s k hk
        refine ⟨i, x, by simp; omega, by rw [List.getElem?_append_left hilt]; exact hgi, hxa, ?_⟩
        rw [List.take_append_of_le_length (Nat.le_of_lt hilt)]; exact hci
      · by_cases hba : b = a
        · subst hba
          have hcnt : occCount (hs ++ [.issued b x]) b = occCount hs b + 1 := by
            rw [occCount_append]; simp [occCount, Occurrence.event?, hxb]
          rw [hcnt] at hk
          by_cases hlt : k < occCount hs b
          · obtain ⟨i, y, hilt, hgi, hya, hci⟩ := ih hok_s k hlt
            refine ⟨i, y, by simp; omega, by rw [List.getElem?_append_left hilt]; exact hgi, hya, ?_⟩
            rw [List.take_append_of_le_length (Nat.le_of_lt hilt)]; exact hci
          · have hkeq : k = occCount hs b := by omega
            refine ⟨hs.length, x, by simp, by simp, hxb, ?_⟩
            rw [List.take_left]; exact hkeq.symm
        · have hcnt : occCount (hs ++ [.issued b x]) a = occCount hs a := by
            rw [occCount_append]; simp [occCount, Occurrence.event?, hxb, hba]
          rw [hcnt] at hk
          obtain ⟨i, y, hilt, hgi, hya, hci⟩ := ih hok_s k hk
          refine ⟨i, y, by simp; omega, by rw [List.getElem?_append_left hilt]; exact hgi, hya, ?_⟩
          rw [List.take_append_of_le_length (Nat.le_of_lt hilt)]; exact hci
  exact hex f.history (fun o ho => by
    rcases inv.hist_ok o ho with ⟨b, rfl, _⟩ | ⟨b, x, rfl, hxb, _⟩
    · exact .inl ⟨b, rfl⟩
    · exact .inr ⟨b, x, rfl, hxb⟩) k hk

/-- Program-order `HB` between any two issued actions of the same actor `a` with `k1 < k2`. -/
private theorem k1_po_hb {L : Dist.Launch (Except String Scale.Cursor)} {h : History} {p : Addr}
    {i j : Nat} {a : Agent} {x y : Emission}
    (hlt : i < j) (hi : h[i]? = some (.issued a x)) (hj : h[j]? = some (.issued a y)) :
    HB L h p i j :=
  .single ⟨.issued a x, .issued a y, hi, hj, hlt, .inl ⟨a, rfl, rfl⟩⟩

/-! ### Action-index helpers & CTA `RoundEdge` via `(k1_sound w).no_lag` -/

/-- Index of the `m`-th (`1 ≤ m ≤ 8`) CTA barrier bump (`syncBump cta (2*(m-1))`) for thread `t ∈ {0, 1}`. -/
private def k1BumpIdx (t m : Nat) : Nat :=
  let iter := (m - 1) / 2
  let half := (m - 1) % 2
  if t = 0 then 14 * iter + (if half = 0 then 1 else 11)
  else 12 * iter + (if half = 0 then 0 else 10)

/-- Index of the `m`-th (`1 ≤ m ≤ 8`) CTA barrier wait (`syncWait cta (2*(m-1) + 1)`) for thread `t ∈ {0, 1}`. -/
private def k1WaitIdx (t m : Nat) : Nat := k1BumpIdx t m + 1

private def K1Act.isSyncBump : K1Act → Bool
  | .syncBump _ _ => Bool.true
  | _ => Bool.false

private theorem k1Acts_bump_wait_at (sm wm : Dist.Mode) (r pid t : Fin 2) (m : Nat)
    (hm1 : 1 ≤ m) (hm8 : m ≤ 8) :
    let cta : Cta := ⟨r.val, [pid.val]⟩
    let a : Agent := .thread cta 0 t.val
    ∃ acts, k1ActsOf sm wm a = some acts ∧
      acts[k1BumpIdx t.val m]? = some (.syncBump cta (2 * (m - 1))) ∧
      acts[k1WaitIdx t.val m]? = some (.syncWait cta (2 * (m - 1) + 1)) ∧
      Trace.arrivals ((acts.take (k1BumpIdx t.val m + 1)).map (fun x => (a, x.eventOf))) a (SyncCut.phaseObject cta 2) = m ∧
      Trace.arrivals ((acts.take (k1WaitIdx t.val m)).map (fun x => (a, x.eventOf))) a (SyncCut.phaseObject cta 2) = m ∧
      (∀ n ≤ acts.length,
        Trace.arrivals ((acts.take n).map (fun x => (a, x.eventOf))) a (SyncCut.phaseObject cta 2) ≥ m ↔
          k1BumpIdx t.val m < n) := by
  rcases r with ⟨rv, hrv⟩; rcases pid with ⟨pv, hpv⟩; rcases t with ⟨tv, htv⟩
  dsimp only
  have hrec : ∀ (cta : Cta) (a : Agent) (acts : List K1Act),
      acts[k1BumpIdx tv m]? = some (.syncBump cta (2 * (m - 1))) →
      acts[k1WaitIdx tv m]? = some (.syncWait cta (2 * (m - 1) + 1)) →
      (acts.take (k1BumpIdx tv m + 1)).countP K1Act.isSyncBump = m →
      (∀ x ∈ acts, (x.eventOf.bump?.map Bump.counter = some (SyncCut.phaseObject cta 2)) ↔
        x.isSyncBump = Bool.true) →
      (∀ n ≤ acts.length,
        (acts.take n).countP K1Act.isSyncBump ≥ m ↔ k1BumpIdx tv m < n) →
      acts[k1BumpIdx tv m]? = some (.syncBump cta (2 * (m - 1))) ∧
      acts[k1WaitIdx tv m]? = some (.syncWait cta (2 * (m - 1) + 1)) ∧
      Trace.arrivals ((acts.take (k1BumpIdx tv m + 1)).map (fun x => (a, x.eventOf))) a (SyncCut.phaseObject cta 2) = m ∧
      Trace.arrivals ((acts.take (k1WaitIdx tv m)).map (fun x => (a, x.eventOf))) a (SyncCut.phaseObject cta 2) = m ∧
      (∀ n ≤ acts.length,
        Trace.arrivals ((acts.take n).map (fun x => (a, x.eventOf))) a (SyncCut.phaseObject cta 2) ≥ m ↔
          k1BumpIdx tv m < n) := by
    intro cta a acts hB hW hcm hiff hge
    have harr_eq : ∀ n, Trace.arrivals ((acts.take n).map (fun x => (a, x.eventOf))) a (SyncCut.phaseObject cta 2) =
        (acts.take n).countP K1Act.isSyncBump := by
      intro n
      simp only [Trace.arrivals, List.countP_map]
      refine List.countP_congr fun x hx => ?_
      have hx' : x ∈ acts := List.mem_of_mem_take hx
      simp only [Function.comp, true_and, decide_eq_true_eq]
      exact hiff x hx'
    refine ⟨hB, hW, ?_, ?_, ?_⟩
    · rw [harr_eq]; exact hcm
    · rw [k1WaitIdx, harr_eq]; exact hcm
    · intro n hn; rw [harr_eq]; exact hge n hn
  have hev_iff : ∀ (cta : Cta) (acts : List K1Act),
      (∀ x ∈ acts, match x with
        | .syncBump c ph => c = cta ∧ ph % 2 = 0
        | .syncWait c ph => c = cta ∧ ph % 2 = 1
        | _ => True) →
      ∀ x ∈ acts, (x.eventOf.bump?.map Bump.counter = some (SyncCut.phaseObject cta 2)) ↔
        x.isSyncBump = Bool.true := by
    intro cta acts hok x hx
    have h := hok x hx
    cases x with
    | syncBump c ph =>
      obtain ⟨rfl, hev⟩ := h
      simp [K1Act.eventOf, K1Act.isSyncBump, SyncCut.half, hev, Event.bump?]
    | syncWait c ph =>
      obtain ⟨rfl, hodd⟩ := h
      have hne : ph % 2 ≠ 0 := by omega
      simp [K1Act.eventOf, K1Act.isSyncBump, SyncCut.half, hne, Event.bump?]
    | waitSig _ _ _ | storeSig _ _ _ | putLoad _ | putStore _ =>
      simp [K1Act.eventOf, K1Act.isSyncBump, Event.bump?]
  have hge_of_at : ∀ (cta : Cta) (acts : List K1Act),
      acts[k1BumpIdx tv m]? = some (.syncBump cta (2 * (m - 1))) →
      (acts.take (k1BumpIdx tv m + 1)).countP K1Act.isSyncBump = m →
      ∀ n ≤ acts.length,
        (acts.take n).countP K1Act.isSyncBump ≥ m ↔ k1BumpIdx tv m < n := by
    intro cta acts hB hcm n hn
    have hcm_prev : (acts.take (k1BumpIdx tv m)).countP K1Act.isSyncBump = m - 1 := by
      have h1 : acts.take (k1BumpIdx tv m + 1) = acts.take (k1BumpIdx tv m) ++ [.syncBump cta (2 * (m - 1))] := by
        rw [List.take_add_one, hB]; rfl
      rw [h1, List.countP_append] at hcm; simp [K1Act.isSyncBump] at hcm; omega
    have hmono : ∀ a b, a ≤ b →
        (acts.take a).countP K1Act.isSyncBump ≤ (acts.take b).countP K1Act.isSyncBump := by
      intro a b hab
      have hsp := (List.take_append_drop a (acts.take b)).symm
      rw [List.take_take, Nat.min_eq_left hab] at hsp
      rw [hsp, List.countP_append]; omega
    constructor
    · intro hge
      by_contra hle
      have : n ≤ k1BumpIdx tv m := Nat.le_of_not_lt hle
      have := hmono n (k1BumpIdx tv m) this
      omega
    · intro hlt
      have := hmono (k1BumpIdx tv m + 1) n (Nat.succ_le_of_lt hlt)
      omega
  interval_cases pv <;> interval_cases tv
  · refine ⟨k1Prod0Acts sm wm rv, by simp [k1ActsOf, hrv], ?_⟩
    have hok : ∀ x ∈ k1Prod0Acts sm wm rv, match x with
        | .syncBump c ph => c = ⟨rv, [0]⟩ ∧ ph % 2 = 0
        | .syncWait c ph => c = ⟨rv, [0]⟩ ∧ ph % 2 = 1
        | _ => True := by
      simp [k1Prod0Acts, k1Prod0IterActs, k1ProdPutActs, k1ProdCta]
    have hB : (k1Prod0Acts sm wm rv)[k1BumpIdx 0 m]? = some (.syncBump ⟨rv, [0]⟩ (2 * (m - 1))) := by
      interval_cases m <;> rfl
    have hW : (k1Prod0Acts sm wm rv)[k1WaitIdx 0 m]? = some (.syncWait ⟨rv, [0]⟩ (2 * (m - 1) + 1)) := by
      interval_cases m <;> rfl
    have hcm : ((k1Prod0Acts sm wm rv).take (k1BumpIdx 0 m + 1)).countP K1Act.isSyncBump = m := by
      interval_cases m <;> rfl
    exact hrec _ _ _ hB hW hcm (hev_iff _ _ hok) (hge_of_at _ _ hB hcm)
  · refine ⟨k1Prod1Acts rv, by simp [k1ActsOf, hrv], ?_⟩
    have hok : ∀ x ∈ k1Prod1Acts rv, match x with
        | .syncBump c ph => c = ⟨rv, [0]⟩ ∧ ph % 2 = 0
        | .syncWait c ph => c = ⟨rv, [0]⟩ ∧ ph % 2 = 1
        | _ => True := by
      simp [k1Prod1Acts, k1Prod1IterActs, k1ProdPutActs, k1ProdCta]
    have hB : (k1Prod1Acts rv)[k1BumpIdx 1 m]? = some (.syncBump ⟨rv, [0]⟩ (2 * (m - 1))) := by
      interval_cases m <;> rfl
    have hW : (k1Prod1Acts rv)[k1WaitIdx 1 m]? = some (.syncWait ⟨rv, [0]⟩ (2 * (m - 1) + 1)) := by
      interval_cases m <;> rfl
    have hcm : ((k1Prod1Acts rv).take (k1BumpIdx 1 m + 1)).countP K1Act.isSyncBump = m := by
      interval_cases m <;> rfl
    exact hrec _ _ _ hB hW hcm (hev_iff _ _ hok) (hge_of_at _ _ hB hcm)
  · refine ⟨k1Cons0Acts sm wm rv, by simp [k1ActsOf, hrv], ?_⟩
    have hok : ∀ x ∈ k1Cons0Acts sm wm rv, match x with
        | .syncBump c ph => c = ⟨rv, [1]⟩ ∧ ph % 2 = 0
        | .syncWait c ph => c = ⟨rv, [1]⟩ ∧ ph % 2 = 1
        | _ => True := by
      simp [k1Cons0Acts, k1Cons0IterActs, k1ConsPutActs, k1ConsCta]
    have hB : (k1Cons0Acts sm wm rv)[k1BumpIdx 0 m]? = some (.syncBump ⟨rv, [1]⟩ (2 * (m - 1))) := by
      interval_cases m <;> rfl
    have hW : (k1Cons0Acts sm wm rv)[k1WaitIdx 0 m]? = some (.syncWait ⟨rv, [1]⟩ (2 * (m - 1) + 1)) := by
      interval_cases m <;> rfl
    have hcm : ((k1Cons0Acts sm wm rv).take (k1BumpIdx 0 m + 1)).countP K1Act.isSyncBump = m := by
      interval_cases m <;> rfl
    exact hrec _ _ _ hB hW hcm (hev_iff _ _ hok) (hge_of_at _ _ hB hcm)
  · refine ⟨k1Cons1Acts rv, by simp [k1ActsOf, hrv], ?_⟩
    have hok : ∀ x ∈ k1Cons1Acts rv, match x with
        | .syncBump c ph => c = ⟨rv, [1]⟩ ∧ ph % 2 = 0
        | .syncWait c ph => c = ⟨rv, [1]⟩ ∧ ph % 2 = 1
        | _ => True := by
      simp [k1Cons1Acts, k1Cons1IterActs, k1ConsPutActs, k1ConsCta]
    have hB : (k1Cons1Acts rv)[k1BumpIdx 1 m]? = some (.syncBump ⟨rv, [1]⟩ (2 * (m - 1))) := by
      interval_cases m <;> rfl
    have hW : (k1Cons1Acts rv)[k1WaitIdx 1 m]? = some (.syncWait ⟨rv, [1]⟩ (2 * (m - 1) + 1)) := by
      interval_cases m <;> rfl
    have hcm : ((k1Cons1Acts rv).take (k1BumpIdx 1 m + 1)).countP K1Act.isSyncBump = m := by
      interval_cases m <;> rfl
    exact hrec _ _ _ hB hW hcm (hev_iff _ _ hok) (hge_of_at _ _ hB hcm)

/-- CTA `no_lag` & `RoundEdge` for any reachable run of `k1RawLaunch w`:
whenever CTA member `t2` has passed its `m`-th `syncWait` (`k1WaitIdx t2 m < k1Pos f a2`),
every member `t1` of the same CTA has already passed its `m`-th `syncBump` strictly earlier in
`f.history`, with a direct `RoundEdge` (hence `HB`) for every address `p`! -/
private theorem k1_cta_roundEdge {w : CellWrites} {init : DistState} {sched : Schedule}
    {f : Config (Except String Scale.Cursor)}
    (run : Run (k1RawLaunch w) ((k1RawLaunch w).initial init) sched f)
    (r pid t1 t2 : Fin 2) (m : Nat) (hm1 : 1 ≤ m) (hm8 : m ≤ 8)
    (hpos2 : k1WaitIdx t2.val m < k1Pos f (.thread ⟨r.val, [pid.val]⟩ 0 t2.val)) :
    let cta : Cta := ⟨r.val, [pid.val]⟩
    let a1 : Agent := .thread cta 0 t1.val
    let a2 : Agent := .thread cta 0 t2.val
    k1BumpIdx t1.val m < k1Pos f a1 ∧
    ∀ (i j : Nat) (x1 x2 : Emission),
      f.history[i]? = some (.issued a1 x1) → x1.actor = a1 → occCount (f.history.take i) a1 = k1BumpIdx t1.val m →
      f.history[j]? = some (.issued a2 x2) → x2.actor = a2 → occCount (f.history.take j) a2 = k1WaitIdx t2.val m →
      i < j ∧ ∀ p : Addr, RoundEdge (k1RawLaunch w) f.history p i j := by
  intro cta a1 a2
  have inv := k1PrefixInv_run (k1Raw_follows_spec w) (k1Raw_segment_error k1Spec w) run
  obtain ⟨acts1, ha1, hB1, _, hcm1, _, hge1⟩ := k1Acts_bump_wait_at k1Sm k1Wm r pid t1 m hm1 hm8
  obtain ⟨acts2, ha2, _, hW2, _, hcm2, _⟩ := k1Acts_bump_wait_at k1Sm k1Wm r pid t2 m hm1 hm8
  -- Locate `a2`'s `m`-th `syncWait` in `f.history` (and therefore in `f.trace`):
  obtain ⟨j0, x20, hj0_lt, hj0, hx20a, hcj0⟩ := k1PrefixInv_exists_issued inv ha2 hpos2
  have hwait_ev : ∀ j x2, f.history[j]? = some (.issued a2 x2) → x2.actor = a2 →
      occCount (f.history.take j) a2 = k1WaitIdx t2.val m →
      x2.event = .wait (SyncCut.phaseObject cta 2) .ge (m * 2) (.atomic .cta .acquire) := by
    intro j x2 hj hxa hcj
    obtain ⟨_, _, act, hact, hev⟩ := k1PrefixInv_at_issued inv ha2 hj hxa
    rw [hcj, hW2] at hact; cases hact
    have hm1' : m - 1 + 1 = m := by omega
    rw [hev]; simpa [K1Act.eventOf, hm1'] using SyncCut.half_odd cta (m - 1)
  have hbump_ev : ∀ i x1, f.history[i]? = some (.issued a1 x1) → x1.actor = a1 →
      occCount (f.history.take i) a1 = k1BumpIdx t1.val m →
      x1.event = .bump ⟨SyncCut.phaseObject cta 2, .add, 1, .atomic .cta .release⟩ := by
    intro i x1 hi hxa hci
    obtain ⟨_, _, act, hact, hev⟩ := k1PrefixInv_at_issued inv ha1 hi hxa
    rw [hci, hB1] at hact; cases hact
    rw [hev]; exact SyncCut.half_even cta (m - 1)
  -- Lift `run` to `k1Launch w` so we can invoke `(k1_sound w).no_lag`:
  obtain ⟨fw, runw, _, hmach⟩ := k1_run_rev k1Spec w run
  have htr_eq : fw.trace = f.trace := by
    unfold Machine.trace; rw [congrArg Machine.history hmach]
  -- Helper: split `f.trace` at any `j` where `f.history[j]? = some (.issued a2 x2)`
  have hsplit : ∀ j x2, f.history[j]? = some (.issued a2 x2) → x2.actor = a2 →
      occCount (f.history.take j) a2 = k1WaitIdx t2.val m →
      let pre := (f.history.take j).filterMap Occurrence.event?
      let post := (f.history.drop (j + 1)).filterMap Occurrence.event?
      f.trace = pre ++ (a2, .wait (SyncCut.phaseObject cta 2) .ge (m * 2) (.atomic .cta .acquire)) :: post ∧
      Trace.arrivals pre a2 (SyncCut.phaseObject cta 2) = m ∧
      ∀ y ∈ [.thread cta 0 0, .thread cta 0 1], m ≤ Trace.arrivals pre y (SyncCut.phaseObject cta 2) := by
    intro j x2 hj hxa hcj pre post
    have hj_lt : j < f.history.length := (List.getElem?_eq_some_iff.mp hj).1
    have hsp : f.history = f.history.take j ++ .issued a2 x2 :: f.history.drop (j + 1) := by
      have h1 := List.take_append_drop j f.history
      have h2 : f.history.drop j = .issued a2 x2 :: f.history.drop (j + 1) := by
        rw [List.drop_eq_getElem_cons hj_lt]
        have hg : f.history[j] = .issued a2 x2 := Option.some.inj (by rw [← List.getElem?_eq_getElem hj_lt, hj])
        rw [hg]
      rw [← h2, h1]
    have hev2 := hwait_ev j x2 hj hxa hcj
    have htr_sp : f.trace = pre ++ (a2, .wait (SyncCut.phaseObject cta 2) .ge (m * 2) (.atomic .cta .acquire)) :: post := by
      conv_lhs => unfold Machine.trace; rw [hsp]
      simp [pre, post, List.filterMap_append, Occurrence.event?, hxa, hev2]
    have hpre_flt2 : pre.filter (fun y => decide (y.1 = a2)) =
        (acts2.take (k1WaitIdx t2.val m)).map (fun act => (a2, act.eventOf)) := by
      have hfull := (k1PrefixInv_pos_eq inv ha2).2
      rw [htr_sp, List.filter_append] at hfull
      have hlen_pre : (pre.filter (fun y => decide (y.1 = a2))).length = k1WaitIdx t2.val m := by
        rw [← occCount_eq_filter_len]; exact hcj
      have htake := congrArg (List.take (k1WaitIdx t2.val m)) hfull
      rw [List.take_append_of_le_length (by rw [hlen_pre]), List.take_of_length_le (by rw [hlen_pre])] at htake
      rw [← List.map_take, List.take_take] at htake
      have hmin : min (k1WaitIdx t2.val m) (k1Pos f a2) = k1WaitIdx t2.val m := by
        have hlt : k1WaitIdx t2.val m < k1Pos f a2 := by
          obtain ⟨h1, _, _⟩ := k1PrefixInv_at_issued inv ha2 hj hxa; omega
        omega
      rw [hmin] at htake; exact htake
    have harr2 : Trace.arrivals pre a2 (SyncCut.phaseObject cta 2) = m := by
      have hflt : Trace.arrivals (pre.filter (fun y => decide (y.1 = a2))) a2 (SyncCut.phaseObject cta 2) =
          Trace.arrivals pre a2 (SyncCut.phaseObject cta 2) := by
        simp only [Trace.arrivals, List.countP_filter]
        congr 1; funext y; by_cases h : y.1 = a2 <;> simp [h]
      rw [← hflt, hpre_flt2]; exact hcm2
    have hnolag : ∀ y ∈ [.thread cta 0 0, .thread cta 0 1],
        m ≤ Trace.arrivals pre y (SyncCut.phaseObject cta 2) := by
      intro y hy
      have hros_w : (k1Launch w).roster (SyncCut.phaseObject cta 2) =
          some [.thread cta 0 0, .thread cta 0 1] := by
        simpa [k1Launch, k1LaunchOf, wrapLaunch, k1RawLaunch, k1RawLaunchOf, Unroll.threadLaunchWith,
          k1Env] using k1Roster_phase r.val pid.val r.isLt pid.isLt
      have hbar : (SyncCut.phaseObject cta 2).IsBarrier := trivial
      have hnl := (k1_sound w).no_lag runw hbar hros_w pre a2 .ge (m * 2) (.atomic .cta .acquire) post
        (htr_eq.trans htr_sp) y hy
      omega
    exact ⟨htr_sp, harr2, hnolag⟩
  -- Deduce `k1BumpIdx t1 m < k1Pos f a1` from `j0`!
  have hmem1 : a1 ∈ [.thread cta 0 0, .thread cta 0 1] := by
    have : t1.val = 0 ∨ t1.val = 1 := by omega
    rcases this with h | h <;> simp [a1, h]
  have hmem2 : a2 ∈ [.thread cta 0 0, .thread cta 0 1] := by
    have : t2.val = 0 ∨ t2.val = 1 := by omega
    rcases this with h | h <;> simp [a2, h]
  have hpos1 : k1BumpIdx t1.val m < k1Pos f a1 := by
    obtain ⟨_, _, hnolag⟩ := hsplit j0 x20 hj0 hx20a hcj0
    have hm_le := hnolag a1 hmem1
    have hle_full : Trace.arrivals ((f.history.take j0).filterMap Occurrence.event?) a1 (SyncCut.phaseObject cta 2) ≤
        Trace.arrivals f.trace a1 (SyncCut.phaseObject cta 2) := by
      have hsp : f.history = f.history.take j0 ++ f.history.drop j0 := (List.take_append_drop j0 f.history).symm
      conv_rhs => unfold Machine.trace; rw [hsp]
      simp only [Trace.arrivals, List.filterMap_append, List.countP_append]; omega
    have harr_full : Trace.arrivals f.trace a1 (SyncCut.phaseObject cta 2) =
        Trace.arrivals ((acts1.take (k1Pos f a1)).map (fun act => (a1, act.eventOf))) a1 (SyncCut.phaseObject cta 2) := by
      have hflt : Trace.arrivals (f.trace.filter (fun y => decide (y.1 = a1))) a1 (SyncCut.phaseObject cta 2) =
          Trace.arrivals f.trace a1 (SyncCut.phaseObject cta 2) := by
        simp only [Trace.arrivals, List.countP_filter]
        congr 1; funext y; by_cases h : y.1 = a1 <;> simp [h]
      rw [← hflt, (k1PrefixInv_pos_eq inv ha1).2]
    have hge_m : Trace.arrivals ((acts1.take (k1Pos f a1)).map (fun act => (a1, act.eventOf))) a1 (SyncCut.phaseObject cta 2) ≥ m := by
      rw [← harr_full]; omega
    exact (hge1 (k1Pos f a1) (k1PrefixInv_pos_eq inv ha1).1).1 hge_m
  refine ⟨hpos1, fun i j x1 x2 hi hx1a hci hj hx2a hcj => ?_⟩
  obtain ⟨htr_sp, _, hnolag⟩ := hsplit j x2 hj hx2a hcj
  set pre := (f.history.take j).filterMap Occurrence.event?
  -- Show `i < j`: if `j ≤ i`, then `pre` contains at most `k1BumpIdx t1 m` actions of `a1`, so `< m` arrivals!
  have hij : i < j := by
    by_contra hge
    have hji : j ≤ i := Nat.le_of_not_lt hge
    have hcj_le : occCount (f.history.take j) a1 ≤ k1BumpIdx t1.val m := by
      have := occCount_take_mono (h := f.history) hji a1; omega
    have hpre_flt1 : pre.filter (fun y => decide (y.1 = a1)) =
        (acts1.take (occCount (f.history.take j) a1)).map (fun act => (a1, act.eventOf)) := by
      have hfull := (k1PrefixInv_pos_eq inv ha1).2
      have hsp_h : f.history = f.history.take j ++ f.history.drop j := (List.take_append_drop j f.history).symm
      conv_lhs at hfull => unfold Machine.trace; rw [hsp_h]
      simp only [List.filterMap_append, List.filter_append] at hfull
      have hlen_pre : (pre.filter (fun y => decide (y.1 = a1))).length = occCount (f.history.take j) a1 :=
        (occCount_eq_filter_len (f.history.take j) a1).symm
      have htake := congrArg (List.take (occCount (f.history.take j) a1)) hfull
      rw [List.take_append_of_le_length (by rw [hlen_pre]), List.take_of_length_le (by rw [hlen_pre])] at htake
      rw [← List.map_take, List.take_take] at htake
      have hle_pos : occCount (f.history.take j) a1 ≤ k1Pos f a1 := by
        have h1 := occCount_take_mono (h := f.history) (Nat.le_of_lt (List.getElem?_eq_some_iff.mp hj).1) a1
        rw [List.take_length] at h1
        exact h1
      rw [Nat.min_eq_left hle_pos] at htake; exact htake
    have harr1_pre : Trace.arrivals pre a1 (SyncCut.phaseObject cta 2) =
        Trace.arrivals ((acts1.take (occCount (f.history.take j) a1)).map (fun act => (a1, act.eventOf))) a1 (SyncCut.phaseObject cta 2) := by
      have hflt : Trace.arrivals (pre.filter (fun y => decide (y.1 = a1))) a1 (SyncCut.phaseObject cta 2) =
          Trace.arrivals pre a1 (SyncCut.phaseObject cta 2) := by
        simp only [Trace.arrivals, List.countP_filter]
        congr 1; funext y; by_cases h : y.1 = a1 <;> simp [h]
      rw [← hflt, hpre_flt1]
    have hm_le := hnolag a1 hmem1
    rw [harr1_pre] at hm_le
    have hlt := (hge1 (occCount (f.history.take j) a1) (le_trans (occCount_take_mono (h := f.history) (Nat.le_of_lt (List.getElem?_eq_some_iff.mp hj).1) a1 |> fun h => by rw [List.take_length] at h; exact h) (k1PrefixInv_pos_eq inv ha1).1)).1 hm_le
    omega
  refine ⟨hij, fun p => ?_⟩
  -- Build `RoundEdge (k1RawLaunch w) f.history p i j` directly!
  have hros_raw : (k1RawLaunch w).roster (SyncCut.phaseObject cta 2) =
      some [.thread cta 0 0, .thread cta 0 1] := by
    simpa [k1RawLaunch, k1RawLaunchOf, Unroll.threadLaunchWith, k1Env] using
      k1Roster_phase r.val pid.val r.isLt pid.isLt
  have hdisc := k1Raw_rosters_param k1Spec w k1Sm k1Wm (k1Raw_follows_spec w) init sched f run
  have hbumped : (f.history[i]? >>= Occurrence.event?) =
      some (a1, .bump ⟨SyncCut.phaseObject cta 2, .add, 1, .atomic .cta .release⟩) := by
    rw [hi]; simp [Occurrence.event?, hx1a, hbump_ev i x1 hi hx1a hci]
  have hwaited : (f.history[j]? >>= Occurrence.event?) =
      some (a2, .wait (SyncCut.phaseObject cta 2) .ge (m * 2) (.atomic .cta .acquire)) := by
    rw [hj]; simp [Occurrence.event?, hx2a, hwait_ev j x2 hj hx2a hcj]
  -- Every bump to `phi` in `f.history.take j` is by a member with `add 1 (.atomic .cta .release)`:
  have hall_bumps : ∀ x ∈ f.history.take j, ∀ ae ∈ x.event?, ∀ bump ∈ ae.2.bump?,
      bump.counter = SyncCut.phaseObject cta 2 →
      ae.1 ∈ [.thread cta 0 0, .thread cta 0 1] ∧
      ae.2 = .bump ⟨SyncCut.phaseObject cta 2, .add, 1, .atomic .cta .release⟩ := by
    intro o ho ae hae bump hbmp hbc
    have ho_f : o ∈ f.history := List.mem_of_mem_take ho
    rcases inv.hist_ok o ho_f with ⟨_, rfl, _⟩ | ⟨b, em, rfl, hba, hsome⟩
    · simp [Occurrence.event?] at hae
    · simp only [Occurrence.event?, Option.mem_def, Option.some.injEq] at hae
      subst hae; dsimp only at hbmp ⊢; rw [hba]
      obtain ⟨actsB, haB⟩ := Option.isSome_iff_exists.mp hsome
      have ho_idx := List.mem_iff_getElem?.mp ho_f
      obtain ⟨idx, hidx⟩ := ho_idx
      obtain ⟨_, _, actB, _, hevB⟩ := k1PrefixInv_at_issued inv haB hidx hba
      rw [hevB] at hbmp ⊢
      cases actB with
      | syncBump c' ph' =>
        by_cases hev_ph : ph' % 2 = 0
        · simp only [K1Act.eventOf, SyncCut.half, hev_ph, ↓reduceIte, Event.bump?, Option.mem_def] at hbmp ⊢
          cases hbmp
          have hcta_eq : c' = cta := by
            have : (SyncCut.phaseObject c' 2) = (SyncCut.phaseObject cta 2) := hbc
            simp only [SyncCut.phaseObject, Counter.phase.injEq] at this
            exact this.1
          subst hcta_eq
          have hmemB : b ∈ [.thread cta 0 0, .thread cta 0 1] := by
            have htr_mem : (b, em.event) ∈ f.trace := by
              unfold Machine.trace; rw [List.mem_filterMap]
              exact ⟨.issued b em, ho_f, by simp [Occurrence.event?, hba]⟩
            obtain ⟨p1, p2, hsp_tr⟩ := List.append_of_mem htr_mem
            have h1 := (hdisc p1 (b, em.event) p2 hsp_tr (SyncCut.phaseObject cta 2) trivial).1
              ⟨SyncCut.phaseObject cta 2, .add, 1, .atomic .cta .release⟩
              (by rw [hevB]; simp [K1Act.eventOf, SyncCut.half, hev_ph, Event.bump?]) rfl
            obtain ⟨ms, _, hr', _, _, hmb, _⟩ := h1
            rw [hros_raw] at hr'; cases hr'; exact hmb
          exact ⟨hmemB, rfl⟩
        · simp [K1Act.eventOf, SyncCut.half, hev_ph, Event.bump?] at hbmp
      | syncWait c' ph' =>
        by_cases hev_ph : ph' % 2 = 0
        · simp only [K1Act.eventOf, SyncCut.half, hev_ph, ↓reduceIte, Event.bump?, Option.mem_def] at hbmp ⊢
          cases hbmp
          have hcta_eq : c' = cta := by
            have : (SyncCut.phaseObject c' 2) = (SyncCut.phaseObject cta 2) := hbc
            simp only [SyncCut.phaseObject, Counter.phase.injEq] at this
            exact this.1
          subst hcta_eq
          have htr_mem : (b, em.event) ∈ f.trace := by
            unfold Machine.trace; rw [List.mem_filterMap]
            exact ⟨.issued b em, ho_f, by simp [Occurrence.event?, hba]⟩
          obtain ⟨p1, p2, hsp_tr⟩ := List.append_of_mem htr_mem
          have h1 := (hdisc p1 (b, em.event) p2 hsp_tr (SyncCut.phaseObject cta 2) trivial).1
            ⟨SyncCut.phaseObject cta 2, .add, 1, .atomic .cta .release⟩
            (by rw [hevB]; simp [K1Act.eventOf, SyncCut.half, hev_ph, Event.bump?]) rfl
          obtain ⟨ms, _, hr', _, _, hmb, _⟩ := h1
          rw [hros_raw] at hr'; cases hr'
          exact ⟨hmb, rfl⟩
        · simp [K1Act.eventOf, SyncCut.half, hev_ph, Event.bump?] at hbmp
      | waitSig _ _ _ | storeSig _ _ _ | putLoad _ | putStore _ =>
        simp [K1Act.eventOf, Event.bump?] at hbmp
  -- Show arrival count at `i + 1` for `a1` is `m`, and arrival count at `j` for every member is `≥ m`:
  have harr_eq_tr : ∀ (n : Nat) (who : Agent), n ≤ j →
      ((f.history.take n).filterMap Occurrence.event?).countP
        (fun ae => decide (ae.1 = who ∧ ae.2.bump? = some ⟨SyncCut.phaseObject cta 2, .add, 1, .atomic .cta .release⟩)) =
      Trace.arrivals ((f.history.take n).filterMap Occurrence.event?) who (SyncCut.phaseObject cta 2) := by
    intro n who hnj
    unfold Trace.arrivals
    refine List.countP_congr fun ae hae => ?_
    simp only [List.mem_filterMap] at hae
    obtain ⟨o, ho, heo⟩ := hae
    have hoj : o ∈ f.history.take j := by
      have hsp := (List.take_append_drop n (f.history.take j)).symm
      rw [List.take_take, Nat.min_eq_left hnj] at hsp
      rw [hsp]; exact List.mem_append_left _ ho
    simp only [decide_eq_true_eq]
    constructor
    · rintro ⟨rfl, hb⟩; exact ⟨rfl, by rw [hb]; rfl⟩
    · rintro ⟨rfl, hb⟩
      obtain ⟨bmp, hbmp, hbc⟩ := Option.map_eq_some_iff.mp hb
      obtain ⟨_, heq⟩ := hall_bumps o hoj ae heo bmp hbmp hbc
      exact ⟨rfl, by rw [heq]; rfl⟩
  have harr_i1 : ((f.history.take (i + 1)).filterMap Occurrence.event?).countP
      (fun ae => decide (ae.1 = a1 ∧ ae.2.bump? = some ⟨SyncCut.phaseObject cta 2, .add, 1, .atomic .cta .release⟩)) = m := by
    rw [harr_eq_tr (i + 1) a1 (Nat.succ_le_of_lt hij)]
    have hflt : Trace.arrivals (((f.history.take (i + 1)).filterMap Occurrence.event?).filter (fun y => decide (y.1 = a1)))
        a1 (SyncCut.phaseObject cta 2) =
        Trace.arrivals ((f.history.take (i + 1)).filterMap Occurrence.event?) a1 (SyncCut.phaseObject cta 2) := by
      simp only [Trace.arrivals, List.countP_filter]
      congr 1; funext y; by_cases h : y.1 = a1 <;> simp [h]
    rw [← hflt]
    have hfull := (k1PrefixInv_pos_eq inv ha1).2
    have hsp_h : f.history = f.history.take (i + 1) ++ f.history.drop (i + 1) :=
      (List.take_append_drop (i + 1) f.history).symm
    conv_lhs at hfull => unfold Machine.trace; rw [hsp_h]
    simp only [List.filterMap_append, List.filter_append] at hfull
    have hlen_i1 : (((f.history.take (i + 1)).filterMap Occurrence.event?).filter (fun y => decide (y.1 = a1))).length =
        k1BumpIdx t1.val m + 1 := by
      rw [← occCount_eq_filter_len, occCount_take_issued hi hx1a, hci]
    have htake := congrArg (List.take (k1BumpIdx t1.val m + 1)) hfull
    rw [List.take_append_of_le_length (by rw [hlen_i1]), List.take_of_length_le (by rw [hlen_i1])] at htake
    rw [← List.map_take, List.take_take, Nat.min_eq_left (Nat.succ_le_of_lt hpos1)] at htake
    rw [htake]; exact hcm1
  refine ⟨SyncCut.phaseObject cta 2, a1, a2, .atomic .cta .release, .atomic .cta .acquire,
    [.thread cta 0 0, .thread cta 0 1], m, trivial, hros_raw, by simp, hmem1, hmem2,
    rfl, by omega, hij, hbumped, hwaited, hall_bumps,
    ⟨harr_i1, fun who hwho => by dsimp only; rw [harr_eq_tr j who (Nat.le_refl j)]; exact hnolag who hwho⟩,
    by simp [Mode.Pairs, Scope.covers, Agent.cta?, MemOrder.releases, MemOrder.acquires, a1, a2]⟩

/-! ### Exact 2-epoch signal & payload memory invariant `K1MemInv` -/

/-- Exact value of `signal_buf[(r+1)%2, slot]` as a pure function of producer `t = 0` position `p0`
and consumer `t = 0` position `c0`. -/
private def k1SigExpected (p0 c0 slot : Nat) : Nat :=
  if 14 * (slot + 2) + 14 ≤ c0 then 4
  else if 14 * (slot + 2) + 14 ≤ p0 then 3
  else if 14 * slot + 14 ≤ c0 then 2
  else if 14 * slot + 14 ≤ p0 then 1
  else 0

/-- Action index of `putStore` of lane `j` (`j < 4`) in iteration `iter` (`iter < 4`) for thread `t ∈ {0, 1}`. -/
private def k1PutStoreIdx (t iter j : Nat) : Nat :=
  if t = 0 then 14 * iter + 4 + 2 * j else 12 * iter + 3 + 2 * j

/-- Action index of `putLoad` of lane `j` (`j < 4`) in iteration `iter` (`iter < 4`) for thread `t ∈ {0, 1}`. -/
private def k1PutLoadIdx (t iter j : Nat) : Nat :=
  if t = 0 then 14 * iter + 3 + 2 * j else 12 * iter + 2 + 2 * j

/-- Exact expected pending cell before action `n` of actor `a`, when `acts[n]` is a `putStore`. -/
private def k1PendExpected (init : DistState) (a : Agent) (n : Nat) : Option MemCell :=
  match a with
  | .thread ⟨r, [0]⟩ 0 0 =>
    let iter := n / 14; let rem := n % 14
    if iter < 4 ∧ (rem = 4 ∨ rem = 6 ∨ rem = 8 ∨ rem = 10) then
      some (init.cell (inAddr r (iter * 8 + (rem - 4) / 2)))
    else none
  | .thread ⟨r, [0]⟩ 0 1 =>
    let iter := n / 12; let rem := n % 12
    if iter < 4 ∧ (rem = 3 ∨ rem = 5 ∨ rem = 7 ∨ rem = 9) then
      some (init.cell (inAddr r (iter * 8 + 4 + (rem - 3) / 2)))
    else none
  | .thread ⟨r, [1]⟩ 0 0 =>
    let iter := n / 14; let rem := n % 14
    if iter < 4 ∧ (rem = 4 ∨ rem = 6 ∨ rem = 8 ∨ rem = 10) then
      some (init.cell (inAddr ((r + 1) % 2) (iter * 8 + (rem - 4) / 2)))
    else none
  | .thread ⟨r, [1]⟩ 0 1 =>
    let iter := n / 12; let rem := n % 12
    if iter < 4 ∧ (rem = 3 ∨ rem = 5 ∨ rem = 7 ∨ rem = 9) then
      some (init.cell (inAddr ((r + 1) % 2) (iter * 8 + 4 + (rem - 3) / 2)))
    else none
  | _ => none

/-- Full 2-epoch execution invariant for `k1RawLaunch w` under `K1FreshSignals init ∧ K1TypedInputs init`. -/
private structure K1MemInv (w : CellWrites) (init : DistState)
    (f : Config (Except String Scale.Cursor)) : Prop where
  in_ro : ∀ r : Fin 2, ∀ off < 32, f.mem.cell (inAddr r.val off) = init.cell (inAddr r.val off)
  sig_ord : ∀ r slot : Fin 2,
    let peer := (r.val + 1) % 2
    let p0 := k1Pos f (k1Prod r.val 0)
    let c0 := k1Pos f (k1Cons peer 0)
    (14 * slot.val < c0 → 14 * slot.val + 14 ≤ p0) ∧
    (14 * (slot.val + 2) < p0 → 14 * slot.val + 14 ≤ c0) ∧
    (14 * (slot.val + 2) < c0 → 14 * (slot.val + 2) + 14 ≤ p0)
  sig_val : ∀ r slot : Fin 2,
    let peer := (r.val + 1) % 2
    f.mem.cell (sigAddr peer slot.val) =
      .of .nat (k1SigExpected (k1Pos f (k1Prod r.val 0)) (k1Pos f (k1Cons peer 0)) slot.val)
  q_val : ∀ r slot t : Fin 2, ∀ j : Fin 4,
    let peer := (r.val + 1) % 2
    let off := slot.val * 8 + 4 * t.val + j.val
    let pPos := k1Pos f (k1Prod r.val t.val)
    (k1PutStoreIdx t.val (slot.val + 2) j.val < pPos →
      f.mem.cell (qAddr peer off) = init.cell (inAddr r.val ((slot.val + 2) * 8 + 4 * t.val + j.val))) ∧
    (k1PutStoreIdx t.val slot.val j.val < pPos → pPos ≤ k1PutStoreIdx t.val (slot.val + 2) j.val →
      f.mem.cell (qAddr peer off) = init.cell (inAddr r.val (slot.val * 8 + 4 * t.val + j.val)))
  out_val : ∀ r t : Fin 2, ∀ iter j : Fin 4,
    let peer := (r.val + 1) % 2
    let off := iter.val * 8 + 4 * t.val + j.val
    k1PutStoreIdx t.val iter.val j.val < k1Pos f (k1Cons peer t.val) →
      f.mem.cell (outAddr peer off) = init.cell (inAddr r.val off)
  no_err_pend : ∀ a acts, k1Acts a = some acts →
    (∀ err, f.pc a ≠ some (.ready (.error err))) ∧
    match f.pc a with
    | none => k1Pos f a = acts.length
    | some (.ready (.error _)) => False
    | some (.ready (.ok c)) =>
      Follows ((k1RawLaunch w).program a) a (.ok c) (acts.drop (k1Pos f a)) (k1PendExpected init a (k1Pos f a))
    | some (.waiting h t k) =>
      t = [] ∧ h.actor = a ∧
      ∃ act rest, acts.drop (k1Pos f a) = act :: rest ∧
        act.matches (k1PendExpected init a (k1Pos f a)) h.event h.data ∧
        ((∃ src, act = .putLoad src ∧
          (∀ cell, (PutCut.toScalar cell).isSome → Follows ((k1RawLaunch w).program a) a (k [some cell]) rest (some cell)) ∧
          (∀ vs, (∀ cell, vs = [some cell] → PutCut.toScalar cell = none) → ∃ err, k vs = .error err)) ∨
         ((∀ src, act ≠ .putLoad src) ∧ ∀ vs, Follows ((k1RawLaunch w).program a) a (k vs) rest none))

private theorem k1PendExpected_zero (init : DistState) (a : Agent) :
    k1PendExpected init a 0 = none := by
  unfold k1PendExpected; split <;> simp

/-- Exact action lookup for any valid index `n < acts.length` in `k1Acts a = some acts`,
giving the exact `k1PendExpected` after firing `acts[n]`. -/
private theorem k1Acts_spec_lookup (r pid t : Fin 2) (n : Nat) :
    let peer := (r.val + 1) % 2
    match pid.val, t.val with
    | 0, 0 => n < 56 →
      let iter := n / 14; let rem := n % 14
      (k1Prod0Acts k1Sm k1Wm r.val)[n]? = some (
        if rem = 0 then .waitSig (sigAddr peer (iter % 2)) (iter / 2 * 2) k1Wm
        else if rem = 1 then .syncBump (k1ProdCta r.val) (4 * iter)
        else if rem = 2 then .syncWait (k1ProdCta r.val) (4 * iter + 1)
        else if rem = 3 then .putLoad (inAddr r.val (iter * 8 + 0))
        else if rem = 4 then .putStore (qAddr peer (iter % 2 * 8 + 0))
        else if rem = 5 then .putLoad (inAddr r.val (iter * 8 + 1))
        else if rem = 6 then .putStore (qAddr peer (iter % 2 * 8 + 1))
        else if rem = 7 then .putLoad (inAddr r.val (iter * 8 + 2))
        else if rem = 8 then .putStore (qAddr peer (iter % 2 * 8 + 2))
        else if rem = 9 then .putLoad (inAddr r.val (iter * 8 + 3))
        else if rem = 10 then .putStore (qAddr peer (iter % 2 * 8 + 3))
        else if rem = 11 then .syncBump (k1ProdCta r.val) (4 * iter + 2)
        else if rem = 12 then .syncWait (k1ProdCta r.val) (4 * iter + 3)
        else .storeSig (sigAddr peer (iter % 2)) (iter / 2 * 2 + 1) k1Sm)
    | 0, 1 => n < 48 →
      let iter := n / 12; let rem := n % 12
      (k1Prod1Acts r.val)[n]? = some (
        if rem = 0 then .syncBump (k1ProdCta r.val) (4 * iter)
        else if rem = 1 then .syncWait (k1ProdCta r.val) (4 * iter + 1)
        else if rem = 2 then .putLoad (inAddr r.val (iter * 8 + 4))
        else if rem = 3 then .putStore (qAddr peer (iter % 2 * 8 + 4))
        else if rem = 4 then .putLoad (inAddr r.val (iter * 8 + 5))
        else if rem = 5 then .putStore (qAddr peer (iter % 2 * 8 + 5))
        else if rem = 6 then .putLoad (inAddr r.val (iter * 8 + 6))
        else if rem = 7 then .putStore (qAddr peer (iter % 2 * 8 + 6))
        else if rem = 8 then .putLoad (inAddr r.val (iter * 8 + 7))
        else if rem = 9 then .putStore (qAddr peer (iter % 2 * 8 + 7))
        else if rem = 10 then .syncBump (k1ProdCta r.val) (4 * iter + 2)
        else .syncWait (k1ProdCta r.val) (4 * iter + 3))
    | 1, 0 => n < 56 →
      let iter := n / 14; let rem := n % 14
      (k1Cons0Acts k1Sm k1Wm r.val)[n]? = some (
        if rem = 0 then .waitSig (sigAddr r.val (iter % 2)) (iter / 2 * 2 + 1) k1Wm
        else if rem = 1 then .syncBump (k1ConsCta r.val) (4 * iter)
        else if rem = 2 then .syncWait (k1ConsCta r.val) (4 * iter + 1)
        else if rem = 3 then .putLoad (qAddr r.val (iter % 2 * 8 + 0))
        else if rem = 4 then .putStore (outAddr r.val (iter * 8 + 0))
        else if rem = 5 then .putLoad (qAddr r.val (iter % 2 * 8 + 1))
        else if rem = 6 then .putStore (outAddr r.val (iter * 8 + 1))
        else if rem = 7 then .putLoad (qAddr r.val (iter % 2 * 8 + 2))
        else if rem = 8 then .putStore (outAddr r.val (iter * 8 + 2))
        else if rem = 9 then .putLoad (qAddr r.val (iter % 2 * 8 + 3))
        else if rem = 10 then .putStore (outAddr r.val (iter * 8 + 3))
        else if rem = 11 then .syncBump (k1ConsCta r.val) (4 * iter + 2)
        else if rem = 12 then .syncWait (k1ConsCta r.val) (4 * iter + 3)
        else .storeSig (sigAddr r.val (iter % 2)) (iter / 2 * 2 + 2) k1Sm)
    | 1, 1 => n < 48 →
      let iter := n / 12; let rem := n % 12
      (k1Cons1Acts r.val)[n]? = some (
        if rem = 0 then .syncBump (k1ConsCta r.val) (4 * iter)
        else if rem = 1 then .syncWait (k1ConsCta r.val) (4 * iter + 1)
        else if rem = 2 then .putLoad (qAddr r.val (iter % 2 * 8 + 4))
        else if rem = 3 then .putStore (outAddr r.val (iter * 8 + 4))
        else if rem = 4 then .putLoad (qAddr r.val (iter % 2 * 8 + 5))
        else if rem = 5 then .putStore (outAddr r.val (iter * 8 + 5))
        else if rem = 6 then .putLoad (qAddr r.val (iter % 2 * 8 + 6))
        else if rem = 7 then .putStore (outAddr r.val (iter * 8 + 6))
        else if rem = 8 then .putLoad (qAddr r.val (iter % 2 * 8 + 7))
        else if rem = 9 then .putStore (outAddr r.val (iter * 8 + 7))
        else if rem = 10 then .syncBump (k1ConsCta r.val) (4 * iter + 2)
        else .syncWait (k1ConsCta r.val) (4 * iter + 3))
    | _, _ => True := by
  rcases pid with ⟨pv, hpv⟩; rcases t with ⟨tv, htv⟩
  interval_cases pv <;> interval_cases tv <;> dsimp only <;> intro hn <;> interval_cases n <;> rfl

private theorem run_append_one {P : Type} {L : Dist.Launch P} {s0 s1 s2 : Config P}
    {pre : Schedule} {c : Choice} (rpre : Run L s0 pre s1) (hst : step L s1 c s2) :
    Run L s0 (pre ++ [c]) s2 := by
  induction rpre with
  | nil => exact .cons hst (.nil _)
  | cons h1 _ ih1 => exact .cons h1 (ih1 hst)

/-- Helper: `Run` snoc induction (avoids rewriting the initial state). -/
private theorem run_snoc_ind {P : Type} {L : Dist.Launch P} {s0 : Config P}
    (Q : Config P → Prop) (h0 : Q s0)
    (hstep : ∀ s u ch sched, Run L s0 sched s → Q s → step L s ch u → Q u)
    {sched : Schedule} {f : Config P} (run : Run L s0 sched f) : Q f := by
  have hgo : ∀ {s f : Config P} {cs : Schedule} {pre : Schedule},
      Run L s0 pre s → Q s → Run L s cs f → Q f := by
    intro s f cs pre rpre qs rcs
    induction rcs generalizing pre with
    | nil => exact qs
    | @cons s1 s2 s3 c cs' hst _ ih =>
      exact ih (run_append_one rpre hst) (hstep s1 s2 c pre rpre qs hst)
  exact hgo (.nil s0) h0 run

/-! ### `K1MemInv` preservation (`k1MemInv_run`) -/

private theorem k1Acts_decode {sm wm : Dist.Mode} {a : Agent} {acts : List K1Act}
    (ha : k1ActsOf sm wm a = some acts) :
    ∃ r pid t : Fin 2, a = .thread ⟨r.val, [pid.val]⟩ 0 t.val := by
  cases a with
  | thread c g t =>
    cases c with
    | mk r ps =>
      cases ps with
      | nil => simp [k1ActsOf] at ha
      | cons pid rest =>
        cases rest with
        | nil =>
          cases g with
          | zero =>
            by_cases hr : r < 2
            · rcases pid with _ | _ | _
              · rcases t with _ | _ | _
                · exact ⟨⟨r, hr⟩, ⟨0, by omega⟩, ⟨0, by omega⟩, rfl⟩
                · exact ⟨⟨r, hr⟩, ⟨0, by omega⟩, ⟨1, by omega⟩, rfl⟩
                · simp [k1ActsOf] at ha
              · rcases t with _ | _ | _
                · exact ⟨⟨r, hr⟩, ⟨1, by omega⟩, ⟨0, by omega⟩, rfl⟩
                · exact ⟨⟨r, hr⟩, ⟨1, by omega⟩, ⟨1, by omega⟩, rfl⟩
                · simp [k1ActsOf] at ha
              · simp [k1ActsOf] at ha
            · rcases pid with _ | _ | _ <;> rcases t with _ | _ | _ <;>
                (simp only [k1ActsOf, hr, ↓reduceIte] at ha; cases ha)
          | succ _ => simp [k1ActsOf] at ha
        | cons _ _ => simp [k1ActsOf] at ha
  | _ => simp [k1ActsOf] at ha

private theorem k1Pos_initial (w : CellWrites) (init : DistState) (a : Agent) :
    k1Pos ((k1RawLaunch w).initial init) a = 0 := by
  simp [k1Pos, occCount, Launch.initial]

private theorem k1Pos_segment {s : Config (Except String Scale.Cursor)}
    {a : Agent} {r w : Set Addr} (b : Agent) :
    occCount (s.history ++ [.segment a r w]) b = k1Pos s b := by
  rw [occCount_append]; simp [k1Pos, occCount, Occurrence.event?]

private theorem k1Pos_mk_segment {mem : DistState} {s : Config (Except String Scale.Cursor)}
    {pend : List Outstanding} {pc : Agent → Option (Cursor (Except String Scale.Cursor))}
    {a : Agent} {r w : Set Addr} (b : Agent) :
    k1Pos ⟨⟨mem, s.history ++ [.segment a r w], pend⟩, pc⟩ b = k1Pos s b :=
  k1Pos_segment b

private theorem k1Pos_fire_single {h : History} {a b : Agent} {x : Emission} (hxa : x.actor = a) :
    occCount (h ++ [.issued a x]) b = occCount h b + (if b = a then 1 else 0) := by
  rw [occCount_append]
  by_cases hba : b = a
  · subst hba; simp [occCount, Occurrence.event?, hxa]
  · simp [occCount, Occurrence.event?, hxa, hba, Ne.symm hba]

private theorem k1Pos_mk_fire {mem : DistState} {s : Config (Except String Scale.Cursor)}
    {pend : List Outstanding} {pc : Agent → Option (Cursor (Except String Scale.Cursor))}
    {a b : Agent} {x : Emission} (hxa : x.actor = a) :
    k1Pos ⟨⟨mem, s.history ++ [.issued a x], pend⟩, pc⟩ b = k1Pos s b + (if b = a then 1 else 0) :=
  k1Pos_fire_single hxa

private theorem inAddr_ne_qAddr (r1 o1 r2 o2 : Nat) : inAddr r1 o1 ≠ qAddr r2 o2 := by
  intro h; exact in_ne_q (congrArg Addr.region h)

private theorem inAddr_ne_outAddr (r1 o1 r2 o2 : Nat) : inAddr r1 o1 ≠ outAddr r2 o2 := by
  intro h; exact in_ne_out (congrArg Addr.region h)

private theorem inAddr_ne_sigAddr (r1 o1 r2 o2 : Nat) : inAddr r1 o1 ≠ sigAddr r2 o2 := by
  intro h; exact in_ne_sig (congrArg Addr.region h)

private theorem outAddr_ne_qAddr (r1 o1 r2 o2 : Nat) : outAddr r1 o1 ≠ qAddr r2 o2 := by
  intro h; exact out_ne_q (congrArg Addr.region h)

private theorem outAddr_ne_sigAddr (r1 o1 r2 o2 : Nat) : outAddr r1 o1 ≠ sigAddr r2 o2 := by
  intro h; exact out_ne_sig (congrArg Addr.region h)

private theorem qAddr_ne_sigAddr (r1 o1 r2 o2 : Nat) : qAddr r1 o1 ≠ sigAddr r2 o2 := by
  intro h; exact q_ne_sig (congrArg Addr.region h)

private theorem k1_cta_pre_put_bound {w : CellWrites} {init : DistState} {sched : Schedule}
    {f : Config (Except String Scale.Cursor)}
    (run : Run (k1RawLaunch w) ((k1RawLaunch w).initial init) sched f)
    (r pid t : Fin 2) (iter : Nat) (hiter : iter < 4)
    (hpos : k1WaitIdx t.val (2 * iter + 1) < k1Pos f (.thread ⟨r.val, [pid.val]⟩ 0 t.val)) :
    14 * iter + 1 < k1Pos f (.thread ⟨r.val, [pid.val]⟩ 0 0) := by
  have h := (k1_cta_roundEdge run r pid ⟨0, by omega⟩ t (2 * iter + 1) (by omega) (by omega) hpos).1
  have hb : k1BumpIdx 0 (2 * iter + 1) = 14 * iter + 1 := by
    simp [k1BumpIdx, Nat.mul_div_cancel_left _ (by omega : 0 < 2)]
  rw [hb] at h; exact h

private theorem k1_cta_post_put_bound {w : CellWrites} {init : DistState} {sched : Schedule}
    {f : Config (Except String Scale.Cursor)}
    (run : Run (k1RawLaunch w) ((k1RawLaunch w).initial init) sched f)
    (r pid t : Fin 2) (iter : Nat) (hiter : iter < 4)
    (hpos0 : 14 * iter + 12 < k1Pos f (.thread ⟨r.val, [pid.val]⟩ 0 0)) :
    k1BumpIdx t.val (2 * iter + 2) < k1Pos f (.thread ⟨r.val, [pid.val]⟩ 0 t.val) := by
  have hw : k1WaitIdx 0 (2 * iter + 2) = 14 * iter + 12 := by
    simp [k1WaitIdx, k1BumpIdx]; omega
  exact (k1_cta_roundEdge run r pid t ⟨0, by omega⟩ (2 * iter + 2) (by omega) (by omega) (hw ▸ hpos0)).1

private theorem k1MemInv_initial (w : CellWrites) {init : DistState} (hfresh : K1FreshSignals init) :
    K1MemInv w init ((k1RawLaunch w).initial init) where
  in_ro := fun _ _ _ => rfl
  sig_ord := fun r slot => by
    simp only [k1Pos_initial]; omega
  sig_val := fun r slot => by
    dsimp only
    rw [k1Pos_initial, k1Pos_initial]
    simp only [k1SigExpected, Launch.initial]
    have h0 : ¬ (14 * (slot.val + 2) + 14 ≤ 0) := by omega
    have h1 : ¬ (14 * slot.val + 14 ≤ 0) := by omega
    simp only [h0, h1, ↓reduceIte]
    exact hfresh ⟨(r.val + 1) % 2, by omega⟩ slot
  q_val := fun r slot t j => by
    dsimp only; rw [k1Pos_initial]; constructor <;> (intro h; simp only [k1PutStoreIdx] at h; split_ifs at h <;> omega)
  out_val := fun r t iter j => by
    dsimp only; rw [k1Pos_initial]; intro h; simp only [k1PutStoreIdx] at h; split_ifs at h <;> omega
  no_err_pend := fun a acts ha => by
    have hfl := k1Raw_follows_spec w
    have ha' : (k1ActsOf k1Sm k1Wm a).isSome := by change (k1Acts a).isSome; rw [ha]; rfl
    have hsome : ((k1RawLaunch w).start a).isSome := (hfl.1 a).mpr ha'
    obtain ⟨pc, hpc⟩ := Option.isSome_iff_exists.mp hsome
    have hfl_a := hfl.2 a pc acts hpc ha
    rcases pc with err | c
    · cases hfl_a
    · refine ⟨fun err h => by simp [Launch.initial, hpc] at h, ?_⟩
      rw [k1Pos_initial, List.drop_zero, k1PendExpected_zero]
      simp only [Launch.initial, hpc, Option.map_some]
      exact hfl_a

/-- Helper: memory unchanged on `fire`, updating only `a` from `n` to `n + 1` with `k1PendExpected` matched. -/
private theorem k1MemInv_no_err_pend_fire_update {w : CellWrites} {init : DistState}
    {s : Config (Except String Scale.Cursor)} {a : Agent} {acts rest : List K1Act}
    {h : Emission} {k : List (Option MemCell) → Except String Scale.Cursor}
    {mem' : DistState} {vs : List (Option MemCell)} {act : K1Act}
    (inv : K1MemInv w init s) (ha : k1Acts a = some acts)
    (hxa : h.actor = a)
    (hdrop : acts.drop (k1Pos s a) = act :: rest)
    (hfl_next : Follows ((k1RawLaunch w).program a) a (k vs) rest (k1PendExpected init a (k1Pos s a + 1))) :
    let u : Config (Except String Scale.Cursor) :=
      { mem := mem', history := s.history ++ [.issued a h], pending := [],
        pc := Function.update s.pc a (some (.ready (k vs))) }
    ∀ b actsB, k1Acts b = some actsB →
      (∀ err, u.pc b ≠ some (.ready (.error err))) ∧
      match u.pc b with
      | none => k1Pos u b = actsB.length
      | some (.ready (.error _)) => False
      | some (.ready (.ok c)) =>
        Follows ((k1RawLaunch w).program b) b (.ok c) (actsB.drop (k1Pos u b)) (k1PendExpected init b (k1Pos u b))
      | some (.waiting h' t' k') =>
        t' = [] ∧ h'.actor = b ∧
        ∃ act' rest', actsB.drop (k1Pos u b) = act' :: rest' ∧
          act'.matches (k1PendExpected init b (k1Pos u b)) h'.event h'.data ∧
          ((∃ src, act' = .putLoad src ∧
            (∀ cell, (PutCut.toScalar cell).isSome → Follows ((k1RawLaunch w).program b) b (k' [some cell]) rest' (some cell)) ∧
            (∀ vs', (∀ cell, vs' = [some cell] → PutCut.toScalar cell = none) → ∃ err, k' vs' = .error err)) ∨
           ((∀ src, act' ≠ .putLoad src) ∧ ∀ vs', Follows ((k1RawLaunch w).program b) b (k' vs') rest' none)) := by
  intro u b actsB hb
  have hpos_u : k1Pos u b = k1Pos s b + (if b = a then 1 else 0) := k1Pos_fire_single hxa
  by_cases hba : b = a
  · subst hba
    rw [ha] at hb; cases hb
    have hdrop1 : acts.drop (k1Pos s b + 1) = rest := by
      have := congrArg List.tail hdrop
      rw [List.tail_drop] at this; exact this
    have hpos_b : k1Pos u b = k1Pos s b + 1 := by simp [hpos_u]
    rcases hkv : k vs with err | c
    · rw [hkv] at hfl_next; cases hfl_next
    · refine ⟨fun err heq => by simp [u, hkv] at heq, ?_⟩
      have hpc_u : u.pc b = some (.ready (.ok c)) := by simp [u, hkv]
      rw [hpc_u, hpos_b, hdrop1]; dsimp only; rw [← hkv]; exact hfl_next
  · have hpos_b : k1Pos u b = k1Pos s b := by simp [hpos_u, hba]
    have hpc_b : u.pc b = s.pc b := Function.update_of_ne hba _ _
    rw [hpc_b, hpos_b]
    exact inv.no_err_pend b actsB hb

/-- Helper: `k1PendExpected` at `k1Prod r 0` and `k1Cons r 0` and `k1Prod r 1` and `k1Cons r 1`. -/
private theorem k1PendExpected_prod0 (init : DistState) (r n : Nat) :
    k1PendExpected init (k1Prod r 0) n =
      if n / 14 < 4 ∧ (n % 14 = 4 ∨ n % 14 = 6 ∨ n % 14 = 8 ∨ n % 14 = 10) then
        some (init.cell (inAddr r (n / 14 * 8 + (n % 14 - 4) / 2)))
      else none := rfl

private theorem k1PendExpected_prod1 (init : DistState) (r n : Nat) :
    k1PendExpected init (k1Prod r 1) n =
      if n / 12 < 4 ∧ (n % 12 = 3 ∨ n % 12 = 5 ∨ n % 12 = 7 ∨ n % 12 = 9) then
        some (init.cell (inAddr r (n / 12 * 8 + 4 + (n % 12 - 3) / 2)))
      else none := rfl

private theorem k1PendExpected_cons0 (init : DistState) (r n : Nat) :
    k1PendExpected init (k1Cons r 0) n =
      if n / 14 < 4 ∧ (n % 14 = 4 ∨ n % 14 = 6 ∨ n % 14 = 8 ∨ n % 14 = 10) then
        some (init.cell (inAddr ((r + 1) % 2) (n / 14 * 8 + (n % 14 - 4) / 2)))
      else none := rfl

private theorem k1PendExpected_cons1 (init : DistState) (r n : Nat) :
    k1PendExpected init (k1Cons r 1) n =
      if n / 12 < 4 ∧ (n % 12 = 3 ∨ n % 12 = 5 ∨ n % 12 = 7 ∨ n % 12 = 9) then
        some (init.cell (inAddr ((r + 1) % 2) (n / 12 * 8 + 4 + (n % 12 - 3) / 2)))
      else none := rfl

private theorem k1PendExpected_at_putStore (init : DistState) (r pid t : Fin 2) (iter j : Fin 4) :
    k1PendExpected init (.thread ⟨r.val, [pid.val]⟩ 0 t.val) (k1PutStoreIdx t.val iter.val j.val) =
      some (init.cell (inAddr (if pid.val = 0 then r.val else (r.val + 1) % 2)
        (iter.val * 8 + 4 * t.val + j.val))) := by
  rcases pid with ⟨pv, hpv⟩; rcases t with ⟨tv, htv⟩
  rcases iter with ⟨iv, hiv⟩; rcases j with ⟨jv, hjv⟩
  interval_cases pv <;> interval_cases tv <;>
    (simp only [k1PendExpected, k1PutStoreIdx]; interval_cases iv <;> interval_cases jv <;> rfl)

private theorem k1PendExpected_after_putLoad (init : DistState) (r pid t : Fin 2) (iter j : Fin 4) :
    k1PendExpected init (.thread ⟨r.val, [pid.val]⟩ 0 t.val) (k1PutLoadIdx t.val iter.val j.val + 1) =
      some (init.cell (inAddr (if pid.val = 0 then r.val else (r.val + 1) % 2)
        (iter.val * 8 + 4 * t.val + j.val))) := by
  have h : k1PutLoadIdx t.val iter.val j.val + 1 = k1PutStoreIdx t.val iter.val j.val := by
    simp [k1PutLoadIdx, k1PutStoreIdx]; split_ifs <;> omega
  rw [h]; exact k1PendExpected_at_putStore init r pid t iter j

private theorem k1PendExpected_after_putStore (init : DistState) (r pid t : Fin 2) (iter j : Fin 4) :
    k1PendExpected init (.thread ⟨r.val, [pid.val]⟩ 0 t.val) (k1PutStoreIdx t.val iter.val j.val + 1) = none := by
  rcases pid with ⟨pv, hpv⟩; rcases t with ⟨tv, htv⟩
  rcases iter with ⟨iv, hiv⟩; rcases j with ⟨jv, hjv⟩
  interval_cases pv <;> interval_cases tv <;>
    (simp only [k1PendExpected, k1PutStoreIdx]; interval_cases iv <;> interval_cases jv <;> rfl)

private theorem k1PendExpected_after_nonLoad (init : DistState) (r pid t : Fin 2) (n : Nat)
    (h0 : t.val = 0 → n % 14 = 0 ∨ n % 14 = 1 ∨ n % 14 = 2 ∨ n % 14 = 11 ∨ n % 14 = 12 ∨ n % 14 = 13)
    (h1 : t.val = 1 → n % 12 = 0 ∨ n % 12 = 1 ∨ n % 12 = 10 ∨ n % 12 = 11) :
    k1PendExpected init (.thread ⟨r.val, [pid.val]⟩ 0 t.val) (n + 1) = none := by
  rcases pid with ⟨pv, hpv⟩; rcases t with ⟨tv, htv⟩
  interval_cases pv <;> interval_cases tv
  · have h := h0 rfl; simp only [k1PendExpected]; split_ifs with hc <;> [omega; rfl]
  · have h := h1 rfl; simp only [k1PendExpected]; split_ifs with hc <;> [omega; rfl]
  · have h := h0 rfl; simp only [k1PendExpected]; split_ifs with hc <;> [omega; rfl]
  · have h := h1 rfl; simp only [k1PendExpected]; split_ifs with hc <;> [omega; rfl]

/-- Clean 9-way classification of every action `acts[n]` of every actor in `k1Acts`. -/
private inductive K1ActClass (r pid t : Fin 2) (n : Nat) (act : K1Act) : Prop where
  | prodWaitSig (iter : Fin 4) : pid.val = 0 → t.val = 0 → n = 14 * iter.val →
      act = .waitSig (sigAddr ((r.val + 1) % 2) (iter.val % 2)) (iter.val / 2 * 2) k1Wm →
      K1ActClass r pid t n act
  | consWaitSig (iter : Fin 4) : pid.val = 1 → t.val = 0 → n = 14 * iter.val →
      act = .waitSig (sigAddr r.val (iter.val % 2)) (iter.val / 2 * 2 + 1) k1Wm →
      K1ActClass r pid t n act
  | prodStoreSig (iter : Fin 4) : pid.val = 0 → t.val = 0 → n = 14 * iter.val + 13 →
      act = .storeSig (sigAddr ((r.val + 1) % 2) (iter.val % 2)) (iter.val / 2 * 2 + 1) k1Sm →
      K1ActClass r pid t n act
  | consStoreSig (iter : Fin 4) : pid.val = 1 → t.val = 0 → n = 14 * iter.val + 13 →
      act = .storeSig (sigAddr r.val (iter.val % 2)) (iter.val / 2 * 2 + 2) k1Sm →
      K1ActClass r pid t n act
  | prodPutLoad (iter j : Fin 4) : pid.val = 0 → n = k1PutLoadIdx t.val iter.val j.val →
      act = .putLoad (inAddr r.val (iter.val * 8 + 4 * t.val + j.val)) →
      K1ActClass r pid t n act
  | prodPutStore (iter j : Fin 4) : pid.val = 0 → n = k1PutStoreIdx t.val iter.val j.val →
      act = .putStore (qAddr ((r.val + 1) % 2) (iter.val % 2 * 8 + 4 * t.val + j.val)) →
      K1ActClass r pid t n act
  | consPutLoad (iter j : Fin 4) : pid.val = 1 → n = k1PutLoadIdx t.val iter.val j.val →
      act = .putLoad (qAddr r.val (iter.val % 2 * 8 + 4 * t.val + j.val)) →
      K1ActClass r pid t n act
  | consPutStore (iter j : Fin 4) : pid.val = 1 → n = k1PutStoreIdx t.val iter.val j.val →
      act = .putStore (outAddr r.val (iter.val * 8 + 4 * t.val + j.val)) →
      K1ActClass r pid t n act
  | syncOp (ph : Nat) :
      ((act = .syncBump ⟨r.val, [pid.val]⟩ ph ∧ ph % 2 = 0) ∨
       (act = .syncWait ⟨r.val, [pid.val]⟩ ph ∧ ph % 2 = 1)) →
      (t.val = 0 → n % 14 = 1 ∨ n % 14 = 2 ∨ n % 14 = 11 ∨ n % 14 = 12) →
      (t.val = 1 → n % 12 = 0 ∨ n % 12 = 1 ∨ n % 12 = 10 ∨ n % 12 = 11) →
      K1ActClass r pid t n act

private theorem k1Acts_classify (r pid t : Fin 2) {acts : List K1Act} {n : Nat} {act : K1Act}
    (ha : k1Acts (.thread ⟨r.val, [pid.val]⟩ 0 t.val) = some acts)
    (hat : acts[n]? = some act) :
    K1ActClass r pid t n act := by
  have hn_lt : n < acts.length := (List.getElem?_eq_some_iff.mp hat).1
  rcases pid with ⟨pv, hpv⟩; rcases t with ⟨tv, htv⟩
  have hlk := k1Acts_spec_lookup r ⟨pv, hpv⟩ ⟨tv, htv⟩ n
  interval_cases pv <;> interval_cases tv
  · have hacts : acts = k1Prod0Acts k1Sm k1Wm r.val := by
      simpa [k1Acts, k1ActsOf, r.isLt] using ha.symm
    subst hacts
    have hn56 : n < 56 := by simpa [k1Prod0Acts, k1Prod0IterActs, k1ProdPutActs] using hn_lt
    have hsp := hlk hn56; rw [hat] at hsp; cases hsp
    let iter : Fin 4 := ⟨n / 14, by omega⟩
    have hiter_val : iter.val = n / 14 := rfl
    have hn_div : n = 14 * iter.val + n % 14 := by omega
    have hrem : n % 14 < 14 := Nat.mod_lt _ (by omega)
    revert hn_div; generalize n % 14 = rem at hrem ⊢; intro hn_div
    interval_cases rem
    · exact .prodWaitSig iter rfl rfl (by omega) (by simp [hiter_val])
    · exact .syncOp (4 * iter.val) (.inl ⟨by simp [k1ProdCta, hiter_val], by omega⟩) (fun _ => by omega) (fun h => by simp at h)
    · exact .syncOp (4 * iter.val + 1) (.inr ⟨by simp [k1ProdCta, hiter_val], by omega⟩) (fun _ => by omega) (fun h => by simp at h)
    · exact .prodPutLoad iter ⟨0, by omega⟩ rfl (by simp [k1PutLoadIdx]; omega) (by simp [hiter_val])
    · exact .prodPutStore iter ⟨0, by omega⟩ rfl (by simp [k1PutStoreIdx]; omega) (by simp [hiter_val])
    · exact .prodPutLoad iter ⟨1, by omega⟩ rfl (by simp [k1PutLoadIdx]; omega) (by simp [hiter_val])
    · exact .prodPutStore iter ⟨1, by omega⟩ rfl (by simp [k1PutStoreIdx]; omega) (by simp [hiter_val])
    · exact .prodPutLoad iter ⟨2, by omega⟩ rfl (by simp [k1PutLoadIdx]; omega) (by simp [hiter_val])
    · exact .prodPutStore iter ⟨2, by omega⟩ rfl (by simp [k1PutStoreIdx]; omega) (by simp [hiter_val])
    · exact .prodPutLoad iter ⟨3, by omega⟩ rfl (by simp [k1PutLoadIdx]; omega) (by simp [hiter_val])
    · exact .prodPutStore iter ⟨3, by omega⟩ rfl (by simp [k1PutStoreIdx]; omega) (by simp [hiter_val])
    · exact .syncOp (4 * iter.val + 2) (.inl ⟨by simp [k1ProdCta, hiter_val], by omega⟩) (fun _ => by omega) (fun h => by simp at h)
    · exact .syncOp (4 * iter.val + 3) (.inr ⟨by simp [k1ProdCta, hiter_val], by omega⟩) (fun _ => by omega) (fun h => by simp at h)
    · exact .prodStoreSig iter rfl rfl (by omega) (by simp [hiter_val])
  · have hacts : acts = k1Prod1Acts r.val := by
      simpa [k1Acts, k1ActsOf, r.isLt] using ha.symm
    subst hacts
    have hn48 : n < 48 := by simpa [k1Prod1Acts, k1Prod1IterActs, k1ProdPutActs] using hn_lt
    have hsp := hlk hn48; rw [hat] at hsp; cases hsp
    let iter : Fin 4 := ⟨n / 12, by omega⟩
    have hiter_val : iter.val = n / 12 := rfl
    have hn_div : n = 12 * iter.val + n % 12 := by omega
    have hrem : n % 12 < 12 := Nat.mod_lt _ (by omega)
    revert hn_div; generalize n % 12 = rem at hrem ⊢; intro hn_div
    interval_cases rem
    · exact .syncOp (4 * iter.val) (.inl ⟨by simp [k1ProdCta, hiter_val], by omega⟩) (fun h => by simp at h) (fun _ => by omega)
    · exact .syncOp (4 * iter.val + 1) (.inr ⟨by simp [k1ProdCta, hiter_val], by omega⟩) (fun h => by simp at h) (fun _ => by omega)
    · exact .prodPutLoad iter ⟨0, by omega⟩ rfl (by simp [k1PutLoadIdx]; omega) (by simp [hiter_val])
    · exact .prodPutStore iter ⟨0, by omega⟩ rfl (by simp [k1PutStoreIdx]; omega) (by simp [hiter_val])
    · exact .prodPutLoad iter ⟨1, by omega⟩ rfl (by simp [k1PutLoadIdx]; omega) (by simp [hiter_val])
    · exact .prodPutStore iter ⟨1, by omega⟩ rfl (by simp [k1PutStoreIdx]; omega) (by simp [hiter_val])
    · exact .prodPutLoad iter ⟨2, by omega⟩ rfl (by simp [k1PutLoadIdx]; omega) (by simp [hiter_val])
    · exact .prodPutStore iter ⟨2, by omega⟩ rfl (by simp [k1PutStoreIdx]; omega) (by simp [hiter_val])
    · exact .prodPutLoad iter ⟨3, by omega⟩ rfl (by simp [k1PutLoadIdx]; omega) (by simp [hiter_val])
    · exact .prodPutStore iter ⟨3, by omega⟩ rfl (by simp [k1PutStoreIdx]; omega) (by simp [hiter_val])
    · exact .syncOp (4 * iter.val + 2) (.inl ⟨by simp [k1ProdCta, hiter_val], by omega⟩) (fun h => by simp at h) (fun _ => by omega)
    · exact .syncOp (4 * iter.val + 3) (.inr ⟨by simp [k1ProdCta, hiter_val], by omega⟩) (fun h => by simp at h) (fun _ => by omega)
  · have hacts : acts = k1Cons0Acts k1Sm k1Wm r.val := by
      simpa [k1Acts, k1ActsOf, r.isLt] using ha.symm
    subst hacts
    have hn56 : n < 56 := by simpa [k1Cons0Acts, k1Cons0IterActs, k1ConsPutActs] using hn_lt
    have hsp := hlk hn56; rw [hat] at hsp; cases hsp
    let iter : Fin 4 := ⟨n / 14, by omega⟩
    have hiter_val : iter.val = n / 14 := rfl
    have hn_div : n = 14 * iter.val + n % 14 := by omega
    have hrem : n % 14 < 14 := Nat.mod_lt _ (by omega)
    revert hn_div; generalize n % 14 = rem at hrem ⊢; intro hn_div
    interval_cases rem
    · exact .consWaitSig iter rfl rfl (by omega) (by simp [hiter_val])
    · exact .syncOp (4 * iter.val) (.inl ⟨by simp [k1ConsCta, hiter_val], by omega⟩) (fun _ => by omega) (fun h => by simp at h)
    · exact .syncOp (4 * iter.val + 1) (.inr ⟨by simp [k1ConsCta, hiter_val], by omega⟩) (fun _ => by omega) (fun h => by simp at h)
    · exact .consPutLoad iter ⟨0, by omega⟩ rfl (by simp [k1PutLoadIdx]; omega) (by simp [hiter_val])
    · exact .consPutStore iter ⟨0, by omega⟩ rfl (by simp [k1PutStoreIdx]; omega) (by simp [hiter_val])
    · exact .consPutLoad iter ⟨1, by omega⟩ rfl (by simp [k1PutLoadIdx]; omega) (by simp [hiter_val])
    · exact .consPutStore iter ⟨1, by omega⟩ rfl (by simp [k1PutStoreIdx]; omega) (by simp [hiter_val])
    · exact .consPutLoad iter ⟨2, by omega⟩ rfl (by simp [k1PutLoadIdx]; omega) (by simp [hiter_val])
    · exact .consPutStore iter ⟨2, by omega⟩ rfl (by simp [k1PutStoreIdx]; omega) (by simp [hiter_val])
    · exact .consPutLoad iter ⟨3, by omega⟩ rfl (by simp [k1PutLoadIdx]; omega) (by simp [hiter_val])
    · exact .consPutStore iter ⟨3, by omega⟩ rfl (by simp [k1PutStoreIdx]; omega) (by simp [hiter_val])
    · exact .syncOp (4 * iter.val + 2) (.inl ⟨by simp [k1ConsCta, hiter_val], by omega⟩) (fun _ => by omega) (fun h => by simp at h)
    · exact .syncOp (4 * iter.val + 3) (.inr ⟨by simp [k1ConsCta, hiter_val], by omega⟩) (fun _ => by omega) (fun h => by simp at h)
    · exact .consStoreSig iter rfl rfl (by omega) (by simp [hiter_val])
  · have hacts : acts = k1Cons1Acts r.val := by
      simpa [k1Acts, k1ActsOf, r.isLt] using ha.symm
    subst hacts
    have hn48 : n < 48 := by simpa [k1Cons1Acts, k1Cons1IterActs, k1ConsPutActs] using hn_lt
    have hsp := hlk hn48; rw [hat] at hsp; cases hsp
    let iter : Fin 4 := ⟨n / 12, by omega⟩
    have hiter_val : iter.val = n / 12 := rfl
    have hn_div : n = 12 * iter.val + n % 12 := by omega
    have hrem : n % 12 < 12 := Nat.mod_lt _ (by omega)
    revert hn_div; generalize n % 12 = rem at hrem ⊢; intro hn_div
    interval_cases rem
    · exact .syncOp (4 * iter.val) (.inl ⟨by simp [k1ConsCta, hiter_val], by omega⟩) (fun h => by simp at h) (fun _ => by omega)
    · exact .syncOp (4 * iter.val + 1) (.inr ⟨by simp [k1ConsCta, hiter_val], by omega⟩) (fun h => by simp at h) (fun _ => by omega)
    · exact .consPutLoad iter ⟨0, by omega⟩ rfl (by simp [k1PutLoadIdx]; omega) (by simp [hiter_val])
    · exact .consPutStore iter ⟨0, by omega⟩ rfl (by simp [k1PutStoreIdx]; omega) (by simp [hiter_val])
    · exact .consPutLoad iter ⟨1, by omega⟩ rfl (by simp [k1PutLoadIdx]; omega) (by simp [hiter_val])
    · exact .consPutStore iter ⟨1, by omega⟩ rfl (by simp [k1PutStoreIdx]; omega) (by simp [hiter_val])
    · exact .consPutLoad iter ⟨2, by omega⟩ rfl (by simp [k1PutLoadIdx]; omega) (by simp [hiter_val])
    · exact .consPutStore iter ⟨2, by omega⟩ rfl (by simp [k1PutStoreIdx]; omega) (by simp [hiter_val])
    · exact .consPutLoad iter ⟨3, by omega⟩ rfl (by simp [k1PutLoadIdx]; omega) (by simp [hiter_val])
    · exact .consPutStore iter ⟨3, by omega⟩ rfl (by simp [k1PutStoreIdx]; omega) (by simp [hiter_val])
    · exact .syncOp (4 * iter.val + 2) (.inl ⟨by simp [k1ConsCta, hiter_val], by omega⟩) (fun h => by simp at h) (fun _ => by omega)
    · exact .syncOp (4 * iter.val + 3) (.inr ⟨by simp [k1ConsCta, hiter_val], by omega⟩) (fun h => by simp at h) (fun _ => by omega)

/-- Clean non-initiate single-emission `FireGroup` inversion. -/
private theorem k1_fire_single_noInit {w : CellWrites} {s : Config (Except String Scale.Cursor)}
    {a : Agent} {h : Emission} {final : Machine} {vs : List (Option MemCell)}
    (hp : s.pending = []) (hni : ∀ tr, h.event ≠ .initiate tr)
    (hevs : FireGroup (k1RawLaunch w) a s.toMachine [h] final vs) :
    ∃ v mem' pend', Fire (k1RawLaunch w) s.toMachine h mem' pend' v ∧
      pend' = [] ∧ final = ⟨mem', s.history ++ [.issued a h], []⟩ ∧ vs = [v] := by
  cases hevs with
  | @cons _ _ mem' pend' v _ _ _ _ _ _ hfire hrest =>
    cases hrest with
    | nil =>
      have hp' : pend' = [] := by
        cases hfire with
        | initiate _ tr _ => exact absurd rfl (hni tr)
        | _ => exact hp
      exact ⟨v, mem', pend', hfire, hp', by simp [hp'], rfl⟩

private theorem k1_readAs_nat_of_nat (n : Nat) : (MemCell.of .nat n).readAs .nat = some n := by
  simp [MemCell.of, MemCell.readAs]

/-- Helper: when an actor `a = .thread ⟨r, [pid]⟩ 0 t` advances by 1 at an index `n` that crosses
no `sig_ord` / `k1SigExpected` / `k1PutStoreIdx` threshold and leaves memory unchanged. -/
private theorem k1MemInv_noMemChange_noThreshold {w : CellWrites} {init : DistState}
    {s : Config (Except String Scale.Cursor)} {a : Agent} {acts rest : List K1Act}
    {h : Emission} {k : List (Option MemCell) → Except String Scale.Cursor}
    {v : Option MemCell} {act : K1Act} (r pid t : Fin 2)
    (inv : K1MemInv w init s) (ha : k1Acts a = some acts) (ha_eq : a = .thread ⟨r.val, [pid.val]⟩ 0 t.val)
    (hxa : h.actor = a) (hdrop : acts.drop (k1Pos s a) = act :: rest)
    (hfl_next : Follows ((k1RawLaunch w).program a) a (k [v]) rest (k1PendExpected init a (k1Pos s a + 1)))
    (hnot_sig0 : t.val = 0 → ∀ sl : Fin 2, k1Pos s a ≠ 14 * sl.val ∧ k1Pos s a ≠ 14 * (sl.val + 2) ∧
      k1Pos s a ≠ 14 * sl.val + 13 ∧ k1Pos s a ≠ 14 * (sl.val + 2) + 13)
    (hnot_put : ∀ it j : Fin 4, k1Pos s a ≠ k1PutStoreIdx t.val it.val j.val) :
    K1MemInv w init ⟨⟨s.mem, s.history ++ [.issued a h], []⟩,
      Function.update s.pc a (some (.ready (k [v])))⟩ := by
  set u : Config (Except String Scale.Cursor) :=
    ⟨⟨s.mem, s.history ++ [.issued a h], []⟩, Function.update s.pc a (some (.ready (k [v])))⟩
  have hpos : ∀ b, k1Pos u b = k1Pos s b + (if b = a then 1 else 0) := fun b => k1Pos_fire_single hxa
  refine ⟨inv.in_ro, ?_, ?_, ?_, ?_, k1MemInv_no_err_pend_fire_update inv ha hxa hdrop hfl_next⟩
  · intro r' sl'
    have hso := inv.sig_ord r' sl'
    dsimp only at hso ⊢
    simp only [hpos]
    by_cases hp : k1Prod r'.val 0 = a
    · have ht0 : t.val = 0 := by rw [ha_eq] at hp; simp [k1Prod, k1ProdCta] at hp; exact hp.2.symm
      have hne_c : k1Cons ((r'.val + 1) % 2) 0 ≠ a := by rw [← hp]; intro h; simp [k1Prod, k1Cons, k1ProdCta, k1ConsCta] at h
      have hns := hnot_sig0 ht0 sl'
      simp only [hp, ↓reduceIte, hne_c]; rw [hp] at hso
      exact ⟨fun h1 => by have := hso.1 h1; omega, fun h2 => hso.2.1 (by omega), fun h3 => by have := hso.2.2 h3; omega⟩
    · by_cases hc : k1Cons ((r'.val + 1) % 2) 0 = a
      · have ht0 : t.val = 0 := by rw [ha_eq] at hc; simp [k1Cons, k1ConsCta] at hc; exact hc.2.symm
        have hns := hnot_sig0 ht0 sl'
        simp only [hp, hc, ↓reduceIte]; rw [hc] at hso
        exact ⟨fun h1 => hso.1 (by omega), fun h2 => by have := hso.2.1 h2; omega, fun h3 => hso.2.2 (by omega)⟩
      · simpa [hp, hc] using hso
  · intro r' sl'
    have hsv := inv.sig_val r' sl'
    dsimp only at hsv ⊢
    rw [hsv]; apply congrArg (fun x : Nat => MemCell.of .nat x)
    simp only [hpos]
    by_cases hp : k1Prod r'.val 0 = a
    · have ht0 : t.val = 0 := by rw [ha_eq] at hp; simp [k1Prod, k1ProdCta] at hp; exact hp.2.symm
      have hne_c : k1Cons ((r'.val + 1) % 2) 0 ≠ a := by rw [← hp]; intro h; simp [k1Prod, k1Cons, k1ProdCta, k1ConsCta] at h
      have hns := hnot_sig0 ht0 sl'
      simp only [hp, ↓reduceIte, hne_c]; unfold k1SigExpected; split_ifs <;> omega
    · by_cases hc : k1Cons ((r'.val + 1) % 2) 0 = a
      · have ht0 : t.val = 0 := by rw [ha_eq] at hc; simp [k1Cons, k1ConsCta] at hc; exact hc.2.symm
        have hns := hnot_sig0 ht0 sl'
        simp only [hp, hc, ↓reduceIte]; unfold k1SigExpected; split_ifs <;> omega
      · simp [hp, hc]
  · intro r' sl' t'' j'
    have hqv := inv.q_val r' sl' t'' j'
    dsimp only at hqv ⊢
    simp only [hpos]
    by_cases hp : k1Prod r'.val t''.val = a
    · have ht_eq : t''.val = t.val := by rw [ha_eq] at hp; simp [k1Prod, k1ProdCta] at hp; exact hp.2
      have hne1 : k1Pos s a ≠ k1PutStoreIdx t.val sl'.val j'.val := hnot_put ⟨sl'.val, by omega⟩ j'
      have hne2 : k1Pos s a ≠ k1PutStoreIdx t.val (sl'.val + 2) j'.val := hnot_put ⟨sl'.val + 2, by omega⟩ j'
      simp only [hp, ↓reduceIte]; rw [hp] at hqv; rw [ht_eq] at hqv ⊢
      exact ⟨fun h1 => hqv.1 (by omega), fun h1 h2 => hqv.2 (by omega) (by omega)⟩
    · simpa [hp] using hqv
  · intro r' t'' it' j'
    have hov := inv.out_val r' t'' it' j'
    dsimp only at hov ⊢
    simp only [hpos]
    by_cases hc : k1Cons ((r'.val + 1) % 2) t''.val = a
    · have ht_eq : t''.val = t.val := by rw [ha_eq] at hc; simp [k1Cons, k1ConsCta] at hc; exact hc.2
      have hne1 := hnot_put it' j'
      simp only [hc, ↓reduceIte]; rw [hc] at hov; rw [ht_eq] at hov ⊢
      exact fun h1 => hov (by omega)
    · simpa [hc] using hov

private theorem K1PrefixInv.no_pending {L sm wm f} (inv : K1PrefixInv L sm wm f) : f.pending = [] :=
  inv.pending_nil

private theorem K1PrefixInv.only_k1_pc {L sm wm f} (inv : K1PrefixInv L sm wm f) (a : Agent)
    (h : (f.pc a).isSome) : (k1ActsOf sm wm a).isSome := by
  cases ha : k1ActsOf sm wm a with
  | some _ => rfl
  | none => rw [inv.non_act a ha] at h; cases h

private theorem k1Raw_segment_agent (p : Program) (w : CellWrites) (a : Agent) (pc : Except String Scale.Cursor) :
    (((k1RawLaunchOf p w).program a).segment pc).agent = a := by
  simp only [k1RawLaunchOf, Unroll.threadLaunchWith]
  cases k1ThreadsOf p a with
  | none => rfl
  | some sa =>
    dsimp only
    split
    · rename_i heq; cases pc <;> exact heq.symm
    · rfl

private theorem k1RawLaunch_cells (w : CellWrites) : (k1RawLaunch w).cells = w := rfl

set_option maxHeartbeats 800000 in
/-- `K1MemInv` preservation across one `step` of `k1RawLaunch w` (clean 9-case `K1ActClass` dispatch). -/
private theorem k1MemInv_step {w : CellWrites} {init : DistState}
    (htyped : K1TypedInputs init)
    {s u : Config (Except String Scale.Cursor)} {ch : Choice} {sched : Schedule}
    (run : Run (k1RawLaunch w) ((k1RawLaunch w).initial init) sched s)
    (inv : K1MemInv w init s) (st : step (k1RawLaunch w) s ch u) :
    K1MemInv w init u := by
  have pinv := k1PrefixInv_run (k1Raw_follows_spec w) (k1Raw_segment_error k1Spec w) run
  cases st with
  | deliver outstanding =>
    rw [pinv.no_pending] at outstanding; simp at outstanding
  | @segment a pc seg mem atPC hcode _ _ hsucc =>
    have hsome := pinv.only_k1_pc a (by rw [atPC]; simp)
    obtain ⟨acts, ha⟩ := Option.isSome_iff_exists.mp hsome
    have hnep := inv.no_err_pend a acts ha
    rcases pc with err | c
    · exact absurd atPC (hnep.1 err)
    · have hfl : Follows ((k1RawLaunch w).program a) a (.ok c) (acts.drop (k1Pos s a))
          (k1PendExpected init a (k1Pos s a)) := by
        have h2 := hnep.2; rw [atPC] at h2; exact h2
      have hmem_eq : mem = s.mem := by
        rw [hcode] at hsucc
        generalize acts.drop (k1Pos s a) = rem at hfl
        generalize k1PendExpected init a (k1Pos s a) = pend0 at hfl
        cases hfl with
        | finish hseg => obtain ⟨hr, _, _, _⟩ := hseg s.mem; rw [hr] at hsucc; exact (Option.some.inj hsucc).symm
        | stepNonLoad _ _ hseg _ => obtain ⟨hr, _, _, _⟩ := hseg s.mem; rw [hr] at hsucc; exact (Option.some.inj hsucc).symm
        | stepLoad hseg _ _ => obtain ⟨hr, _, _, _⟩ := hseg s.mem; rw [hr] at hsucc; exact (Option.some.inj hsucc).symm
      subst hmem_eq
      have hpos_eq : ∀ b, k1Pos { s with
          mem := s.mem,
          history := s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)],
          pc := Function.update s.pc a (((k1RawLaunch w).program a).next (.ok c) s.mem).cursor } b = k1Pos s b :=
        fun b => k1Pos_segment b
      refine ⟨inv.in_ro, fun r sl => by simp only [hpos_eq]; exact inv.sig_ord r sl,
        fun r sl => by simp only [hpos_eq]; exact inv.sig_val r sl,
        fun r sl t j => by simp only [hpos_eq]; exact inv.q_val r sl t j,
        fun r t it j => by simp only [hpos_eq]; exact inv.out_val r t it j, ?_⟩
      intro b actsB hb
      by_cases hba : b = a
      · subst hba
        have ha' : k1Acts b = some acts := ha
        rw [ha'] at hb; cases hb
        have hpb := hpos_eq b
        generalize hdrop_eq : acts.drop (k1Pos s b) = rem at hfl
        generalize hpend_eq : k1PendExpected init b (k1Pos s b) = pend0 at hfl
        cases hfl with
        | finish hseg =>
          obtain ⟨_, _, _, hnx⟩ := hseg s.mem
          refine ⟨fun err => by simp [hnx, Next.cursor], ?_⟩
          simp only [Function.update_self, hnx, Next.cursor, k1Pos_mk_segment]
          have hle := (k1PrefixInv_pos_eq pinv ha).1
          have hlen : (acts.drop (k1Pos s b)).length = 0 := by simp [hdrop_eq]
          rw [List.length_drop] at hlen; omega
        | stepNonLoad hmat hnl hseg hk =>
          obtain ⟨_, _, _, hnx⟩ := hseg s.mem
          refine ⟨fun err => by simp [hnx, Next.cursor], ?_⟩
          simp only [Function.update_self, hnx, Next.cursor, k1Pos_mk_segment]
          exact ⟨trivial, trivial, _, _, hdrop_eq, hpend_eq ▸ hmat, .inr ⟨hnl, hk⟩⟩
        | stepLoad hseg hk hke =>
          obtain ⟨_, _, _, hnx⟩ := hseg s.mem
          refine ⟨fun err => by simp [hnx, Next.cursor], ?_⟩
          simp only [Function.update_self, hnx, Next.cursor, k1Pos_mk_segment]
          exact ⟨trivial, trivial, _, _, hdrop_eq, ⟨rfl, rfl⟩, .inl ⟨_, rfl, hk, hke⟩⟩
      · simp only [Function.update_of_ne hba, hpos_eq]
        exact inv.no_err_pend b actsB hb
  | @fire a h t k final vs atPC _ hevs =>
    have hsome := pinv.only_k1_pc a (by rw [atPC]; simp)
    obtain ⟨acts, ha⟩ := Option.isSome_iff_exists.mp hsome
    have h2 := (inv.no_err_pend a acts ha).2; rw [atPC] at h2
    obtain ⟨rfl, hxa, act, rest, hdrop, hmat, hcont⟩ := h2
    have hni : ∀ tr, h.event ≠ .initiate tr := fun tr heq =>
      K1Act.not_initiate act tr ((K1Act.matches_event hmat).symm.trans heq)
    obtain ⟨v, mem', pend', hfire, hp_nil, hfin, rfl⟩ := k1_fire_single_noInit pinv.no_pending hni hevs
    subst hfin
    set n := k1Pos s a
    have hact_at : acts[n]? = some act := by
      have h1 := List.getElem?_drop (xs := acts) (i := n) (j := 0)
      rw [Nat.add_zero, hdrop] at h1; exact h1.symm
    obtain ⟨r, pid, t', ha_eq⟩ := k1Acts_decode ha
    have ha' : k1Acts (.thread ⟨r.val, [pid.val]⟩ 0 t'.val) = some acts := ha_eq ▸ ha
    have hcls := k1Acts_classify r pid t' ha' hact_at
    have hpos_upd : ∀ b, k1Pos (⟨⟨mem', s.history ++ [.issued a h], []⟩,
        Function.update s.pc a (some (.ready (k [v])))⟩ : Config (Except String Scale.Cursor)) b =
        k1Pos s b + (if b = a then 1 else 0) :=
      fun b => k1Pos_fire_single hxa
    cases hcls with
    | prodWaitSig iter hpid ht0 hn_eq hact_eq =>
      subst hact_eq
      obtain ⟨hev, _⟩ := hmat
      cases hfire with
      | wait _ _ _ _ _ old hread hena =>
        cases hev
        have ha_p : a = k1Prod r.val 0 := by rw [ha_eq, hpid, ht0]; rfl
        have hfl_next : Follows ((k1RawLaunch w).program a) a (k [some (.of .nat old)]) rest (k1PendExpected init a (n + 1)) := by
          have hpn : k1PendExpected init a (n + 1) = none := by
            rw [ha_eq]; exact k1PendExpected_after_nonLoad init r pid t' n (fun _ => by omega) (fun h => by omega)
          rw [hpn]
          rcases hcont with ⟨_, hbad, _⟩ | ⟨_, hfk⟩; · cases hbad
          · exact hfk _
        let slot : Fin 2 := ⟨iter.val % 2, by omega⟩
        have hslot_val : slot.val = iter.val % 2 := rfl
        have hsig_s := inv.sig_val r slot; dsimp only at hsig_s
        have hold_eq : old = k1SigExpected (k1Pos s (k1Prod r.val 0)) (k1Pos s (k1Cons ((r.val + 1) % 2) 0)) slot.val := by
          simp only [Machine.count?, ← hslot_val, hsig_s, k1_readAs_nat_of_nat, Option.some.injEq] at hread; exact hread.symm
        have heq_val : old = iter.val / 2 * 2 := by simpa [Cmp.holds] using hena
        refine ⟨inv.in_ro, ?_, ?_, ?_, ?_, k1MemInv_no_err_pend_fire_update inv ha hxa hdrop hfl_next⟩
        · intro r' sl'; have hso := inv.sig_ord r' sl'; dsimp only at hso ⊢; simp only [hpos_upd]
          by_cases hr' : r'.val = r.val
          · have hreq : r' = r := Fin.ext hr'; subst r'
            have hne_c : k1Cons ((r.val + 1) % 2) 0 ≠ k1Prod r.val 0 := by intro h; simp [k1Prod, k1Cons, k1ProdCta, k1ConsCta] at h
            simp only [ha_p, hne_c, ↓reduceIte]
            have hp0 : k1Pos s (k1Prod r.val 0) = 14 * iter.val := by rw [← ha_p]; exact hn_eq
            refine ⟨fun h1 => by have := hso.1 h1; omega, fun h2 => ?_, fun h3 => by have := hso.2.2 h3; omega⟩
            by_cases hsl : sl'.val = iter.val % 2
            · by_cases hi2 : iter.val < 2
              · omega
              · have hsl_eq : sl' = slot := Fin.ext hsl; subst sl'
                rw [hp0] at hold_eq
                by_contra hlt
                have : k1SigExpected (14 * iter.val) (k1Pos s (k1Cons ((r.val + 1) % 2) 0)) slot.val ≤ 1 := by
                  unfold k1SigExpected; split_ifs <;> omega
                omega
            · exact hso.2.1 (by omega)
          · have hne_p : k1Prod r'.val 0 ≠ a := by rw [ha_p]; intro h; exact hr' (by simpa [k1Prod, k1ProdCta] using h)
            have hne_c : k1Cons ((r'.val + 1) % 2) 0 ≠ a := by rw [ha_p]; intro h; simp [k1Prod, k1Cons, k1ProdCta, k1ConsCta] at h
            simpa [hne_p, hne_c] using hso
        · intro r' sl'; dsimp only; have hsv := inv.sig_val r' sl'; dsimp only at hsv; rw [hsv]
          apply congrArg (fun x : Nat => MemCell.of .nat x); simp only [hpos_upd]
          by_cases hp : k1Prod r'.val 0 = a
          · have hne_c : k1Cons ((r'.val + 1) % 2) 0 ≠ a := by rw [← hp]; intro h; simp [k1Prod, k1Cons, k1ProdCta, k1ConsCta] at h
            simp only [hne_c, hp, ↓reduceIte]; unfold k1SigExpected; split_ifs <;> omega
          · have hne_c : k1Cons ((r'.val + 1) % 2) 0 ≠ a := by rw [ha_p]; intro h; simp [k1Prod, k1Cons, k1ProdCta, k1ConsCta] at h
            simp [hp, hne_c]
        · intro r' sl' t'' j'; have hqv := inv.q_val r' sl' t'' j'; dsimp only at hqv ⊢; simp only [hpos_upd]
          by_cases hp : k1Prod r'.val t''.val = a
          · have ht'' : t''.val = 0 := by rw [ha_p] at hp; simp [k1Prod, k1ProdCta] at hp; exact congrArg Fin.val hp.2
            simp only [hp, ↓reduceIte]; rw [hp] at hqv
            exact ⟨fun h1 => hqv.1 (by simp [k1PutStoreIdx, ht''] at h1 ⊢; omega),
                   fun h1 h2 => hqv.2 (by simp [k1PutStoreIdx, ht''] at h1 ⊢; omega) (by simp [k1PutStoreIdx, ht''] at h2 ⊢; omega)⟩
          · simpa [hp] using hqv
        · intro r' t'' it' j'
          dsimp only
          have hne_c : k1Cons ((r'.val + 1) % 2) t''.val ≠ a := by rw [ha_p]; intro h; simp [k1Prod, k1Cons, k1ProdCta, k1ConsCta] at h
          simpa [hpos_upd, hne_c] using inv.out_val r' t'' it' j'
      | _ => cases hev
    | consWaitSig iter hpid ht0 hn_eq hact_eq =>
      subst hact_eq
      obtain ⟨hev, _⟩ := hmat
      cases hfire with
      | wait _ _ _ _ _ old hread hena =>
        cases hev
        have ha_c : a = k1Cons r.val 0 := by rw [ha_eq, hpid, ht0]; rfl
        have hfl_next : Follows ((k1RawLaunch w).program a) a (k [some (.of .nat old)]) rest (k1PendExpected init a (n + 1)) := by
          have hpn : k1PendExpected init a (n + 1) = none := by
            rw [ha_eq]; exact k1PendExpected_after_nonLoad init r pid t' n (fun _ => by omega) (fun h => by omega)
          rw [hpn]
          rcases hcont with ⟨_, hbad, _⟩ | ⟨_, hfk⟩; · cases hbad
          · exact hfk _
        let r_p : Fin 2 := ⟨(r.val + 1) % 2, by omega⟩
        have hrp_val : r_p.val = (r.val + 1) % 2 := rfl
        have hr_peer : (r_p.val + 1) % 2 = r.val := by omega
        let slot : Fin 2 := ⟨iter.val % 2, by omega⟩
        have hslot_val : slot.val = iter.val % 2 := rfl
        have hsig_s := inv.sig_val r_p slot; dsimp only at hsig_s; simp only [hr_peer] at hsig_s
        have hold_eq : old = k1SigExpected (k1Pos s (k1Prod r_p.val 0)) (k1Pos s (k1Cons r.val 0)) slot.val := by
          simp only [Machine.count?, ← hslot_val, hsig_s, k1_readAs_nat_of_nat, Option.some.injEq] at hread; exact hread.symm
        have heq_val : old = iter.val / 2 * 2 + 1 := by simpa [Cmp.holds] using hena
        refine ⟨inv.in_ro, ?_, ?_, ?_, ?_, k1MemInv_no_err_pend_fire_update inv ha hxa hdrop hfl_next⟩
        · intro r' sl'; have hso := inv.sig_ord r' sl'; dsimp only at hso ⊢; simp only [hpos_upd]
          by_cases hr' : (r'.val + 1) % 2 = r.val
          · have hreq : r' = r_p := Fin.ext (by omega); subst r'
            have hne_p : k1Prod r_p.val 0 ≠ k1Cons r.val 0 := by intro h; simp [k1Prod, k1Cons, k1ProdCta, k1ConsCta] at h
            simp only [hr_peer, ha_c, hne_p, ↓reduceIte] at hso ⊢
            have hc0 : k1Pos s (k1Cons r.val 0) = 14 * iter.val := by rw [← ha_c]; exact hn_eq
            refine ⟨fun h1 => ?_, fun h2 => by have := hso.2.1 h2; omega, fun h3 => ?_⟩
            · by_cases hsl : sl'.val = iter.val % 2
              · by_cases hi2 : iter.val < 2
                · have hsl_eq : sl' = slot := Fin.ext hsl; subst sl'
                  rw [hc0] at hold_eq
                  by_contra hlt
                  have : k1SigExpected (k1Pos s (k1Prod r_p.val 0)) (14 * iter.val) slot.val = 0 := by
                    unfold k1SigExpected; split_ifs <;> omega
                  omega
                · exact hso.1 (by omega)
              · exact hso.1 (by omega)
            · by_cases hsl : sl'.val = iter.val % 2
              · by_cases hi2 : iter.val < 2
                · omega
                · have hsl_eq : sl' = slot := Fin.ext hsl; subst sl'
                  rw [hc0] at hold_eq
                  by_contra hlt
                  have : k1SigExpected (k1Pos s (k1Prod r_p.val 0)) (14 * iter.val) slot.val ≤ 2 := by
                    unfold k1SigExpected; split_ifs <;> omega
                  omega
              · exact hso.2.2 (by omega)
          · have hne_p : k1Prod r'.val 0 ≠ a := by rw [ha_c]; intro h; simp [k1Prod, k1Cons, k1ProdCta, k1ConsCta] at h
            have hne_c : k1Cons ((r'.val + 1) % 2) 0 ≠ a := by rw [ha_c]; intro h; exact hr' (by simpa [k1Cons, k1ConsCta] using h)
            simpa [hne_p, hne_c] using hso
        · intro r' sl'; dsimp only; have hsv := inv.sig_val r' sl'; dsimp only at hsv; rw [hsv]
          apply congrArg (fun x : Nat => MemCell.of .nat x); simp only [hpos_upd]
          have hne_p : k1Prod r'.val 0 ≠ a := by rw [ha_c]; intro h; simp [k1Prod, k1Cons, k1ProdCta, k1ConsCta] at h
          by_cases hc : k1Cons ((r'.val + 1) % 2) 0 = a
          · simp only [hne_p, hc, ↓reduceIte]; unfold k1SigExpected; split_ifs <;> omega
          · simp [hne_p, hc]
        · intro r' sl' t'' j'
          dsimp only
          have hne_p : k1Prod r'.val t''.val ≠ a := by rw [ha_c]; intro h; simp [k1Prod, k1Cons, k1ProdCta, k1ConsCta] at h
          simpa [hpos_upd, hne_p] using inv.q_val r' sl' t'' j'
        · intro r' t'' it' j'; have hov := inv.out_val r' t'' it' j'; dsimp only at hov ⊢; simp only [hpos_upd]
          by_cases hc : k1Cons ((r'.val + 1) % 2) t''.val = a
          · have ht'' : t''.val = 0 := by rw [ha_c] at hc; simp [k1Cons, k1ConsCta] at hc; exact congrArg Fin.val hc.2
            simp only [hc, ↓reduceIte]; rw [hc] at hov
            exact fun h1 => hov (by simp [k1PutStoreIdx, ht''] at h1 ⊢; omega)
          · simpa [hc] using hov
      | _ => cases hev
    | prodStoreSig iter hpid ht0 hn_eq hact_eq =>
      subst hact_eq
      obtain ⟨hev, hdata⟩ := hmat
      cases hfire with
      | store _ _ _ _ =>
        cases hev; cases hdata
        have ha_p : a = k1Prod r.val 0 := by rw [ha_eq, hpid, ht0]; rfl
        have hfl_next : Follows ((k1RawLaunch w).program a) a (k [none]) rest (k1PendExpected init a (n + 1)) := by
          have hpn : k1PendExpected init a (n + 1) = none := by
            rw [ha_eq]; exact k1PendExpected_after_nonLoad init r pid t' n (fun _ => by omega) (fun h => by omega)
          rw [hpn]
          rcases hcont with ⟨_, hbad, _⟩ | ⟨_, hfk⟩; · cases hbad
          · exact hfk _
        let slot : Fin 2 := ⟨iter.val % 2, by omega⟩
        have hslot_val : slot.val = iter.val % 2 := rfl
        have hp0 : k1Pos s (k1Prod r.val 0) = 14 * iter.val + 13 := by rw [← ha_p]; exact hn_eq
        refine ⟨fun r' off hoff => by dsimp only; rw [k1RawLaunch_cells, w.read_other _ _ _ _ (inAddr_ne_sigAddr _ _ _ _)]; exact inv.in_ro r' off hoff,
          ?_, ?_, ?_, ?_, k1MemInv_no_err_pend_fire_update inv ha hxa hdrop hfl_next⟩
        · intro r' sl'; have hso := inv.sig_ord r' sl'; dsimp only at hso ⊢; simp only [hpos_upd]
          by_cases hp : k1Prod r'.val 0 = a
          · have hne_c : k1Cons ((r'.val + 1) % 2) 0 ≠ a := by rw [← hp]; intro h; simp [k1Prod, k1Cons, k1ProdCta, k1ConsCta] at h
            simp only [hne_c, hp, ↓reduceIte]; rw [hp] at hso
            exact ⟨fun h1 => by have := hso.1 h1; omega, fun h2 => hso.2.1 (by omega), fun h3 => by have := hso.2.2 h3; omega⟩
          · have hne_c : k1Cons ((r'.val + 1) % 2) 0 ≠ a := by rw [ha_p]; intro h; simp [k1Prod, k1Cons, k1ProdCta, k1ConsCta] at h
            simpa [hp, hne_c] using hso
        · intro r' sl'; dsimp only; rw [k1RawLaunch_cells]
          by_cases hsame : sigAddr ((r'.val + 1) % 2) sl'.val = sigAddr ((r.val + 1) % 2) (iter.val % 2)
          · obtain ⟨hpr, hsl⟩ := sigAddr_eq_iff.mp hsame
            have hreq : r' = r := Fin.ext (by omega); subst r'
            have hsl_eq : sl' = slot := Fin.ext hsl; subst sl'
            rw [hsame, w.read_same]; apply congrArg (fun x : Nat => MemCell.of .nat x)
            have hne_c : k1Cons ((r.val + 1) % 2) 0 ≠ k1Prod r.val 0 := by intro h; simp [k1Prod, k1Cons, k1ProdCta, k1ConsCta] at h
            simp only [k1Pos_mk_fire hxa]
            simp only [ha_p, hne_c, ↓reduceIte, hp0]
            have hso := inv.sig_ord r slot; dsimp only at hso; rw [hp0] at hso
            have hc0_lt : k1Pos s (k1Cons ((r.val + 1) % 2) 0) ≤ 14 * iter.val := by
              by_cases hi2 : iter.val < 2
              · by_contra hgt; have := hso.1 (by omega); omega
              · by_contra hgt; have := hso.2.2 (by omega); omega
            unfold k1SigExpected; split_ifs <;> omega
          · rw [w.read_other _ _ _ _ hsame]
            have hsv := inv.sig_val r' sl'; dsimp only at hsv; rw [hsv]
            apply congrArg (fun x : Nat => MemCell.of .nat x); simp only [k1Pos_mk_fire hxa]
            have hne_c : k1Cons ((r'.val + 1) % 2) 0 ≠ a := by rw [ha_p]; intro h; simp [k1Prod, k1Cons, k1ProdCta, k1ConsCta] at h
            by_cases hp : k1Prod r'.val 0 = a
            · have hr' : r'.val = r.val := by rw [ha_p] at hp; simpa [k1Prod, k1ProdCta] using hp
              have hsl_ne : sl'.val ≠ iter.val % 2 := fun h => hsame (by rw [hr', h])
              simp only [hne_c, hp, ↓reduceIte]; unfold k1SigExpected; split_ifs <;> omega
            · simp [hp, hne_c]
        · intro r' sl' t'' j'; dsimp only
          rw [k1RawLaunch_cells, w.read_other _ _ _ _ (qAddr_ne_sigAddr _ _ _ _)]
          have hqv := inv.q_val r' sl' t'' j'; dsimp only at hqv; simp only [k1Pos_mk_fire hxa]
          by_cases hp : k1Prod r'.val t''.val = a
          · have ht'' : t''.val = 0 := by rw [ha_p] at hp; simp [k1Prod, k1ProdCta] at hp; exact congrArg Fin.val hp.2
            simp only [hp, ↓reduceIte]; rw [hp] at hqv
            exact ⟨fun h1 => hqv.1 (by simp [k1PutStoreIdx, ht''] at h1 ⊢; omega),
                   fun h1 h2 => hqv.2 (by simp [k1PutStoreIdx, ht''] at h1 ⊢; omega) (by simp [k1PutStoreIdx, ht''] at h2 ⊢; omega)⟩
          · simpa [hp] using hqv
        · intro r' t'' it' j'; dsimp only
          rw [k1RawLaunch_cells, w.read_other _ _ _ _ (outAddr_ne_sigAddr _ _ _ _)]
          have hne_c : k1Cons ((r'.val + 1) % 2) t''.val ≠ a := by rw [ha_p]; intro h; simp [k1Prod, k1Cons, k1ProdCta, k1ConsCta] at h
          simpa [k1Pos_mk_fire hxa, hne_c] using inv.out_val r' t'' it' j'
      | _ => cases hev
    | consStoreSig iter hpid ht0 hn_eq hact_eq =>
      subst hact_eq
      obtain ⟨hev, hdata⟩ := hmat
      cases hfire with
      | store _ _ _ _ =>
        cases hev; cases hdata
        have ha_c : a = k1Cons r.val 0 := by rw [ha_eq, hpid, ht0]; rfl
        have hfl_next : Follows ((k1RawLaunch w).program a) a (k [none]) rest (k1PendExpected init a (n + 1)) := by
          have hpn : k1PendExpected init a (n + 1) = none := by
            rw [ha_eq]; exact k1PendExpected_after_nonLoad init r pid t' n (fun _ => by omega) (fun h => by omega)
          rw [hpn]
          rcases hcont with ⟨_, hbad, _⟩ | ⟨_, hfk⟩; · cases hbad
          · exact hfk _
        let r_p : Fin 2 := ⟨(r.val + 1) % 2, by omega⟩
        have hrp_val : r_p.val = (r.val + 1) % 2 := rfl
        have hr_peer : (r_p.val + 1) % 2 = r.val := by omega
        let slot : Fin 2 := ⟨iter.val % 2, by omega⟩
        have hslot_val : slot.val = iter.val % 2 := rfl
        have hc0 : k1Pos s (k1Cons r.val 0) = 14 * iter.val + 13 := by rw [← ha_c]; exact hn_eq
        refine ⟨fun r' off hoff => by dsimp only; rw [k1RawLaunch_cells, w.read_other _ _ _ _ (inAddr_ne_sigAddr _ _ _ _)]; exact inv.in_ro r' off hoff,
          ?_, ?_, ?_, ?_, k1MemInv_no_err_pend_fire_update inv ha hxa hdrop hfl_next⟩
        · intro r' sl'; have hso := inv.sig_ord r' sl'; dsimp only at hso ⊢; simp only [hpos_upd]
          have hne_p : k1Prod r'.val 0 ≠ a := by rw [ha_c]; intro h; simp [k1Prod, k1Cons, k1ProdCta, k1ConsCta] at h
          by_cases hc : k1Cons ((r'.val + 1) % 2) 0 = a
          · simp only [hne_p, hc, ↓reduceIte]; rw [hc] at hso
            exact ⟨fun h1 => hso.1 (by omega), fun h2 => by have := hso.2.1 h2; omega, fun h3 => hso.2.2 (by omega)⟩
          · simpa [hne_p, hc] using hso
        · intro r' sl'; dsimp only; rw [k1RawLaunch_cells]
          by_cases hsame : sigAddr ((r'.val + 1) % 2) sl'.val = sigAddr r.val (iter.val % 2)
          · obtain ⟨hpr, hsl⟩ := sigAddr_eq_iff.mp hsame
            have hreq : r' = r_p := Fin.ext (by omega); subst r'
            have hsl_eq : sl' = slot := Fin.ext hsl; subst sl'
            rw [hsame, w.read_same]; apply congrArg (fun x : Nat => MemCell.of .nat x)
            have hne_p : k1Prod r_p.val 0 ≠ k1Cons r.val 0 := by intro h; simp [k1Prod, k1Cons, k1ProdCta, k1ConsCta] at h
            simp only [k1Pos_mk_fire hxa]
            simp only [hr_peer, ha_c, hne_p, ↓reduceIte, hc0]
            have hso := inv.sig_ord r_p slot; dsimp only at hso; simp only [hr_peer, hc0] at hso
            have hp0_le : iter.val < 2 → k1Pos s (k1Prod r_p.val 0) ≤ 14 * (slot.val + 2) := by
              intro hi2; by_contra hgt; have := hso.2.1 (by omega); omega
            unfold k1SigExpected; split_ifs <;> omega
          · rw [w.read_other _ _ _ _ hsame]
            have hsv := inv.sig_val r' sl'; dsimp only at hsv; rw [hsv]
            apply congrArg (fun x : Nat => MemCell.of .nat x); simp only [k1Pos_mk_fire hxa]
            have hne_p : k1Prod r'.val 0 ≠ a := by rw [ha_c]; intro h; simp [k1Prod, k1Cons, k1ProdCta, k1ConsCta] at h
            by_cases hc : k1Cons ((r'.val + 1) % 2) 0 = a
            · have hr' : (r'.val + 1) % 2 = r.val := by rw [ha_c] at hc; simpa [k1Cons, k1ConsCta] using hc
              have hsl_ne : sl'.val ≠ iter.val % 2 := fun h => hsame (by rw [hr', h])
              simp only [hne_p, hc, ↓reduceIte]; unfold k1SigExpected; split_ifs <;> omega
            · simp [hne_p, hc]
        · intro r' sl' t'' j'; dsimp only
          rw [k1RawLaunch_cells, w.read_other _ _ _ _ (qAddr_ne_sigAddr _ _ _ _)]
          have hne_p : k1Prod r'.val t''.val ≠ a := by rw [ha_c]; intro h; simp [k1Prod, k1Cons, k1ProdCta, k1ConsCta] at h
          simpa [k1Pos_mk_fire hxa, hne_p] using inv.q_val r' sl' t'' j'
        · intro r' t'' it' j'; dsimp only
          rw [k1RawLaunch_cells, w.read_other _ _ _ _ (outAddr_ne_sigAddr _ _ _ _)]
          have hov := inv.out_val r' t'' it' j'; dsimp only at hov; simp only [k1Pos_mk_fire hxa]
          by_cases hc : k1Cons ((r'.val + 1) % 2) t''.val = a
          · have ht'' : t''.val = 0 := by rw [ha_c] at hc; simp [k1Cons, k1ConsCta] at hc; exact congrArg Fin.val hc.2
            simp only [hc, ↓reduceIte]; rw [hc] at hov
            exact fun h1 => hov (by simp [k1PutStoreIdx, ht''] at h1 ⊢; omega)
          · simpa [hc] using hov
      | _ => cases hev
    | prodPutLoad iter j hpid hn_eq hact_eq =>
      subst hact_eq
      obtain ⟨hev, _⟩ := hmat
      cases hfire with
      | load _ _ _ =>
        cases hev
        have hcell : s.mem.cell (inAddr r.val (iter.val * 8 + 4 * t'.val + j.val)) =
            init.cell (inAddr r.val (iter.val * 8 + 4 * t'.val + j.val)) :=
          inv.in_ro r _ (by omega)
        have hsc : (PutCut.toScalar (s.mem.cell (inAddr r.val (iter.val * 8 + 4 * t'.val + j.val)))).isSome = Bool.true := by
          rw [hcell]; exact htyped r _ (by omega)
        have hpend_next : k1PendExpected init a (n + 1) =
            some (s.mem.cell (inAddr r.val (iter.val * 8 + 4 * t'.val + j.val))) := by
          rw [hcell, ha_eq, hn_eq, k1PendExpected_after_putLoad]; simp [hpid]
        have hfl_next : Follows ((k1RawLaunch w).program a) a
            (k [some (s.mem.cell (inAddr r.val (iter.val * 8 + 4 * t'.val + j.val)))]) rest (k1PendExpected init a (n + 1)) := by
          rw [hpend_next]
          rcases hcont with ⟨_, _, hfk, _⟩ | ⟨hbad, _⟩; · exact hfk _ hsc
          · exact absurd rfl (hbad _)
        exact k1MemInv_noMemChange_noThreshold r pid t' inv ha ha_eq hxa hdrop hfl_next
          (fun ht0 sl => by simp only [k1PutLoadIdx, ht0, ↓reduceIte] at hn_eq; omega)
          (fun it' j' => by simp only [k1PutLoadIdx, k1PutStoreIdx] at hn_eq ⊢; split_ifs at hn_eq ⊢ <;> omega)
      | _ => cases hev
    | prodPutStore iter j hpid hn_eq hact_eq =>
      subst hact_eq
      obtain ⟨cell, hpend_s, hev, hdata⟩ := hmat
      have hcell_eq : cell = init.cell (inAddr r.val (iter.val * 8 + 4 * t'.val + j.val)) := by
        rw [ha_eq, hn_eq, k1PendExpected_at_putStore] at hpend_s
        simp only [hpid, ↓reduceIte, Option.some.injEq] at hpend_s; exact hpend_s.symm
      subst hcell_eq
      cases hfire with
      | store _ _ _ _ =>
        cases hev; cases hdata
        have hfl_next : Follows ((k1RawLaunch w).program a) a (k [none]) rest (k1PendExpected init a (n + 1)) := by
          have hpn : k1PendExpected init a (n + 1) = none := by
            rw [ha_eq, hn_eq]; exact k1PendExpected_after_putStore init r pid t' iter j
          rw [hpn]
          rcases hcont with ⟨_, hbad, _⟩ | ⟨_, hfk⟩; · cases hbad
          · exact hfk _
        have hnot_sig0 : t'.val = 0 → ∀ sl : Fin 2, n ≠ 14 * sl.val ∧ n ≠ 14 * (sl.val + 2) ∧
            n ≠ 14 * sl.val + 13 ∧ n ≠ 14 * (sl.val + 2) + 13 := by
          intro ht0 sl; simp only [k1PutStoreIdx, ht0, ↓reduceIte] at hn_eq; omega
        refine ⟨fun r' off hoff => by dsimp only; rw [k1RawLaunch_cells, w.read_other _ _ _ _ (inAddr_ne_qAddr _ _ _ _)]; exact inv.in_ro r' off hoff,
          ?_, ?_, ?_, ?_, k1MemInv_no_err_pend_fire_update inv ha hxa hdrop hfl_next⟩
        · intro r' sl'; have hso := inv.sig_ord r' sl'; dsimp only at hso ⊢; simp only [k1Pos_mk_fire hxa]
          have hne_c : k1Cons ((r'.val + 1) % 2) 0 ≠ a := by rw [ha_eq, hpid]; intro h; simp [k1Cons, k1ConsCta] at h
          by_cases hp : k1Prod r'.val 0 = a
          · have ht0 : t'.val = 0 := by rw [ha_eq] at hp; simp [k1Prod, k1ProdCta] at hp; exact hp.2.symm
            have hns := hnot_sig0 ht0 sl'
            simp only [hne_c, hp, ↓reduceIte]; rw [hp] at hso
            exact ⟨fun h1 => by have := hso.1 h1; omega, fun h2 => hso.2.1 (by omega), fun h3 => by have := hso.2.2 h3; omega⟩
          · simpa [hp, hne_c] using hso
        · intro r' sl'
          dsimp only
          rw [k1RawLaunch_cells, w.read_other _ _ _ _ (Ne.symm (qAddr_ne_sigAddr _ _ _ _))]
          have hsv := inv.sig_val r' sl'; dsimp only at hsv; rw [hsv]
          apply congrArg (fun x : Nat => MemCell.of .nat x); simp only [k1Pos_mk_fire hxa]
          have hne_c : k1Cons ((r'.val + 1) % 2) 0 ≠ a := by rw [ha_eq, hpid]; intro h; simp [k1Cons, k1ConsCta] at h
          by_cases hp : k1Prod r'.val 0 = a
          · have ht0 : t'.val = 0 := by rw [ha_eq] at hp; simp [k1Prod, k1ProdCta] at hp; exact hp.2.symm
            have hns := hnot_sig0 ht0 sl'
            simp only [hne_c, hp, ↓reduceIte]; unfold k1SigExpected; split_ifs <;> omega
          · simp [hp, hne_c]
        · intro r' sl' t'' j'
          dsimp only; rw [k1RawLaunch_cells]
          by_cases hsame : qAddr ((r'.val + 1) % 2) (sl'.val * 8 + 4 * t''.val + j'.val) =
              qAddr ((r.val + 1) % 2) (iter.val % 2 * 8 + 4 * t'.val + j.val)
          · obtain ⟨hpr, hoff⟩ := qAddr_eq_iff.mp hsame
            have hreq : r' = r := Fin.ext (by omega); subst r'
            have hteq : t'' = t' := Fin.ext (by omega); subst t''
            have hjeq : j' = j := Fin.ext (by omega); subst j'
            have hsl : sl'.val = iter.val % 2 := by omega
            have ha_p : k1Prod r.val t'.val = a := by rw [ha_eq, hpid]; rfl
            rw [hsame, w.read_same]; simp only [k1Pos_mk_fire hxa]; simp only [ha_p, ↓reduceIte]
            constructor
            · intro h1
              have hi_eq : iter.val = sl'.val + 2 := by
                simp only [k1PutStoreIdx] at hn_eq h1; split_ifs at hn_eq h1 <;> omega
              rw [hi_eq]
            · intro h1 h2
              have hi_eq : iter.val = sl'.val := by
                simp only [k1PutStoreIdx] at hn_eq h1 h2; split_ifs at hn_eq h1 h2 <;> omega
              rw [hi_eq]
          · rw [w.read_other _ _ _ _ hsame]
            have hqv := inv.q_val r' sl' t'' j'; dsimp only at hqv; simp only [k1Pos_mk_fire hxa]
            by_cases hp : k1Prod r'.val t''.val = a
            · have hr' : r'.val = r.val := by rw [ha_eq] at hp; simp [k1Prod, k1ProdCta] at hp; exact hp.1.1
              have ht_eq : t''.val = t'.val := by rw [ha_eq] at hp; simp [k1Prod, k1ProdCta] at hp; exact hp.2
              have hne_both : ¬ (sl'.val = iter.val % 2 ∧ j'.val = j.val) := by
                rintro ⟨hsl, hj⟩; exact hsame (by rw [hr', hsl, ht_eq, hj])
              simp only [hp, ↓reduceIte]; rw [hp] at hqv
              exact ⟨fun h1 => hqv.1 (by simp only [k1PutStoreIdx, ht_eq] at hn_eq h1 ⊢; split_ifs at hn_eq h1 ⊢ <;> omega),
                     fun h1 h2 => hqv.2 (by simp only [k1PutStoreIdx, ht_eq] at hn_eq h1 ⊢; split_ifs at hn_eq h1 ⊢ <;> omega)
                       (by simp only [k1PutStoreIdx, ht_eq] at hn_eq h2 ⊢; split_ifs at hn_eq h2 ⊢ <;> omega)⟩
            · simpa [hp] using hqv
        · intro r' t'' it' j'; dsimp only
          rw [k1RawLaunch_cells, w.read_other _ _ _ _ (outAddr_ne_qAddr _ _ _ _)]
          have hne_c : k1Cons ((r'.val + 1) % 2) t''.val ≠ a := by rw [ha_eq, hpid]; intro h; simp [k1Cons, k1ConsCta] at h
          simpa [k1Pos_mk_fire hxa, hne_c] using inv.out_val r' t'' it' j'
      | _ => cases hev
    | consPutLoad iter j hpid hn_eq hact_eq =>
      subst hact_eq
      obtain ⟨hev, _⟩ := hmat
      cases hfire with
      | load _ _ _ =>
        cases hev
        let r_p : Fin 2 := ⟨(r.val + 1) % 2, by omega⟩
        have hrp_val : r_p.val = (r.val + 1) % 2 := rfl
        have hr_peer : (r_p.val + 1) % 2 = r.val := by omega
        let slot : Fin 2 := ⟨iter.val % 2, by omega⟩
        have hslot_val : slot.val = iter.val % 2 := rfl
        have hwait_lt : k1WaitIdx t'.val (2 * iter.val + 1) < k1Pos s (.thread ⟨r.val, [pid.val]⟩ 0 t'.val) := by
          rw [← ha_eq]; change k1WaitIdx t'.val (2 * iter.val + 1) < n
          simp only [k1WaitIdx, k1BumpIdx, k1PutLoadIdx] at hn_eq ⊢
          have h1 : (2 * iter.val + 1 - 1) / 2 = iter.val := by omega
          have h2 : (2 * iter.val + 1 - 1) % 2 = 0 := by omega
          rw [h1, h2]; split_ifs at hn_eq ⊢ <;> omega
        have hc0_gt : 14 * iter.val + 1 < k1Pos s (k1Cons r.val 0) := by
          have := k1_cta_pre_put_bound run r pid t' iter.val iter.isLt hwait_lt
          simpa [hpid, k1Cons, k1ConsCta] using this
        have hso := inv.sig_ord r_p slot; dsimp only at hso; simp only [hr_peer] at hso
        have hqv := inv.q_val r_p slot t' j; dsimp only at hqv; simp only [hr_peer] at hqv
        have hcell : s.mem.cell (qAddr r.val (iter.val % 2 * 8 + 4 * t'.val + j.val)) =
            init.cell (inAddr r_p.val (iter.val * 8 + 4 * t'.val + j.val)) := by
          by_cases hi2 : iter.val < 2
          · have hiter_eq : iter.val = slot.val := by omega
            have hp0_ge : 14 * slot.val + 14 ≤ k1Pos s (k1Prod r_p.val 0) := hso.1 (by omega)
            have hpp_gt : k1BumpIdx t'.val (2 * slot.val + 2) < k1Pos s (k1Prod r_p.val t'.val) := by
              have := k1_cta_post_put_bound run r_p ⟨0, by omega⟩ t' slot.val (by omega) (by simpa [k1Prod, k1ProdCta] using (by omega : 14 * slot.val + 12 < k1Pos s (k1Prod r_p.val 0)))
              simpa [k1Prod, k1ProdCta] using this
            have hps0_lt : k1PutStoreIdx t'.val slot.val j.val < k1Pos s (k1Prod r_p.val t'.val) := by
              have h1 : (2 * slot.val + 2 - 1) / 2 = slot.val := by omega
              have h2 : (2 * slot.val + 2 - 1) % 2 = 1 := by omega
              have hb_eq : k1BumpIdx t'.val (2 * slot.val + 2) =
                  if t'.val = 0 then 14 * slot.val + 11 else 12 * slot.val + 10 := by
                simp only [k1BumpIdx, h1, h2, show (1 : Nat) ≠ 0 by omega, ↓reduceIte]
              rw [hb_eq] at hpp_gt; simp only [k1PutStoreIdx]; split_ifs at hpp_gt ⊢ <;> omega
            have hps1_ge : k1Pos s (k1Prod r_p.val t'.val) ≤ k1PutStoreIdx t'.val (slot.val + 2) j.val := by
              by_contra hgt
              have hlt' : k1PutStoreIdx t'.val (slot.val + 2) j.val < k1Pos s (k1Prod r_p.val t'.val) := Nat.lt_of_not_le hgt
              have hw_p : k1WaitIdx t'.val (2 * (slot.val + 2) + 1) < k1Pos s (k1Prod r_p.val t'.val) := by
                simp only [k1WaitIdx, k1BumpIdx, k1PutStoreIdx] at hlt' ⊢
                have h1 : (2 * (slot.val + 2) + 1 - 1) / 2 = slot.val + 2 := by omega
                have h2 : (2 * (slot.val + 2) + 1 - 1) % 2 = 0 := by omega
                rw [h1, h2]; split_ifs at hlt' ⊢ <;> omega
              have hp0_gt : 14 * (slot.val + 2) + 1 < k1Pos s (k1Prod r_p.val 0) := by
                have := k1_cta_pre_put_bound run r_p ⟨0, by omega⟩ t' (slot.val + 2) (by omega)
                  (by simpa [k1Prod, k1ProdCta] using hw_p)
                simpa [k1Prod, k1ProdCta] using this
              have hc0_ge : 14 * slot.val + 14 ≤ k1Pos s (k1Cons r.val 0) := hso.2.1 (by omega)
              have hc_gt : k1BumpIdx t'.val (2 * slot.val + 2) < k1Pos s (k1Cons r.val t'.val) := by
                have := k1_cta_post_put_bound run r ⟨1, by omega⟩ t' slot.val (by omega)
                  (by simpa [k1Cons, k1ConsCta] using (by omega : 14 * slot.val + 12 < k1Pos s (k1Cons r.val 0)))
                simpa [k1Cons, k1ConsCta] using this
              have ha_c : k1Cons r.val t'.val = a := by rw [ha_eq, hpid]; rfl
              have hcn : k1Pos s (k1Cons r.val t'.val) = n := by rw [ha_c]
              rw [hcn, hn_eq] at hc_gt
              simp only [k1BumpIdx, k1PutLoadIdx] at hc_gt
              have h1 : (2 * slot.val + 2 - 1) / 2 = slot.val := by omega
              have h2 : (2 * slot.val + 2 - 1) % 2 = 1 := by omega
              rw [h1, h2] at hc_gt; split_ifs at hc_gt <;> omega
            have hres := hqv.2 hps0_lt hps1_ge
            rw [← hslot_val, hiter_eq]; exact hres
          · have hiter_eq : iter.val = slot.val + 2 := by omega
            have hp0_ge : 14 * (slot.val + 2) + 14 ≤ k1Pos s (k1Prod r_p.val 0) := hso.2.2 (by omega)
            have hpp_gt : k1BumpIdx t'.val (2 * (slot.val + 2) + 2) < k1Pos s (k1Prod r_p.val t'.val) := by
              have := k1_cta_post_put_bound run r_p ⟨0, by omega⟩ t' (slot.val + 2) (by omega)
                (by simpa [k1Prod, k1ProdCta] using (by omega : 14 * (slot.val + 2) + 12 < k1Pos s (k1Prod r_p.val 0)))
              simpa [k1Prod, k1ProdCta] using this
            have hps1_lt : k1PutStoreIdx t'.val (slot.val + 2) j.val < k1Pos s (k1Prod r_p.val t'.val) := by
              have h1 : (2 * (slot.val + 2) + 2 - 1) / 2 = slot.val + 2 := by omega
              have h2 : (2 * (slot.val + 2) + 2 - 1) % 2 = 1 := by omega
              have hb_eq : k1BumpIdx t'.val (2 * (slot.val + 2) + 2) =
                  if t'.val = 0 then 14 * (slot.val + 2) + 11 else 12 * (slot.val + 2) + 10 := by
                simp only [k1BumpIdx, h1, h2, show (1 : Nat) ≠ 0 by omega, ↓reduceIte]
              rw [hb_eq] at hpp_gt; simp only [k1PutStoreIdx]; split_ifs at hpp_gt ⊢ <;> omega
            have hres := hqv.1 hps1_lt
            rw [← hslot_val, hiter_eq]; exact hres
        have hsc : (PutCut.toScalar (s.mem.cell (qAddr r.val (iter.val % 2 * 8 + 4 * t'.val + j.val)))).isSome = Bool.true := by
          rw [hcell]; exact htyped r_p _ (by omega)
        have hpend_next : k1PendExpected init a (n + 1) =
            some (s.mem.cell (qAddr r.val (iter.val % 2 * 8 + 4 * t'.val + j.val))) := by
          rw [hcell, ha_eq, hn_eq, k1PendExpected_after_putLoad]; simp [hpid, hrp_val]
        have hfl_next : Follows ((k1RawLaunch w).program a) a
            (k [some (s.mem.cell (qAddr r.val (iter.val % 2 * 8 + 4 * t'.val + j.val)))]) rest (k1PendExpected init a (n + 1)) := by
          rw [hpend_next]
          rcases hcont with ⟨_, _, hfk, _⟩ | ⟨hbad, _⟩; · exact hfk _ hsc
          · exact absurd rfl (hbad _)
        exact k1MemInv_noMemChange_noThreshold r pid t' inv ha ha_eq hxa hdrop hfl_next
          (fun ht0 sl => by simp only [k1PutLoadIdx, ht0, ↓reduceIte] at hn_eq; omega)
          (fun it' j' => by simp only [k1PutLoadIdx, k1PutStoreIdx] at hn_eq ⊢; split_ifs at hn_eq ⊢ <;> omega)
      | _ => cases hev
    | consPutStore iter j hpid hn_eq hact_eq =>
      subst hact_eq
      obtain ⟨cell, hpend_s, hev, hdata⟩ := hmat
      have hcell_eq : cell = init.cell (inAddr ((r.val + 1) % 2) (iter.val * 8 + 4 * t'.val + j.val)) := by
        rw [ha_eq, hn_eq, k1PendExpected_at_putStore] at hpend_s
        simp only [hpid, show (1 : Nat) ≠ 0 by omega, ↓reduceIte, Option.some.injEq] at hpend_s; exact hpend_s.symm
      subst hcell_eq
      cases hfire with
      | store _ _ _ _ =>
        cases hev; cases hdata
        have hfl_next : Follows ((k1RawLaunch w).program a) a (k [none]) rest (k1PendExpected init a (n + 1)) := by
          have hpn : k1PendExpected init a (n + 1) = none := by
            rw [ha_eq, hn_eq]; exact k1PendExpected_after_putStore init r pid t' iter j
          rw [hpn]
          rcases hcont with ⟨_, hbad, _⟩ | ⟨_, hfk⟩; · cases hbad
          · exact hfk _
        have hnot_sig0 : t'.val = 0 → ∀ sl : Fin 2, n ≠ 14 * sl.val ∧ n ≠ 14 * (sl.val + 2) ∧
            n ≠ 14 * sl.val + 13 ∧ n ≠ 14 * (sl.val + 2) + 13 := by
          intro ht0 sl; simp only [k1PutStoreIdx, ht0, ↓reduceIte] at hn_eq; omega
        refine ⟨fun r' off hoff => by dsimp only; rw [k1RawLaunch_cells, w.read_other _ _ _ _ (inAddr_ne_outAddr _ _ _ _)]; exact inv.in_ro r' off hoff,
          ?_, ?_, ?_, ?_, k1MemInv_no_err_pend_fire_update inv ha hxa hdrop hfl_next⟩
        · intro r' sl'; have hso := inv.sig_ord r' sl'; dsimp only at hso ⊢; simp only [k1Pos_mk_fire hxa]
          have hne_p : k1Prod r'.val 0 ≠ a := by rw [ha_eq, hpid]; intro h; simp [k1Prod, k1ProdCta] at h
          by_cases hc : k1Cons ((r'.val + 1) % 2) 0 = a
          · have ht0 : t'.val = 0 := by rw [ha_eq] at hc; simp [k1Cons, k1ConsCta] at hc; exact hc.2.symm
            have hns := hnot_sig0 ht0 sl'
            simp only [hne_p, hc, ↓reduceIte]; rw [hc] at hso
            exact ⟨fun h1 => hso.1 (by omega), fun h2 => by have := hso.2.1 h2; omega, fun h3 => hso.2.2 (by omega)⟩
          · simpa [hne_p, hc] using hso
        · intro r' sl'
          dsimp only
          rw [k1RawLaunch_cells, w.read_other _ _ _ _ (Ne.symm (outAddr_ne_sigAddr _ _ _ _))]
          have hsv := inv.sig_val r' sl'; dsimp only at hsv; rw [hsv]
          apply congrArg (fun x : Nat => MemCell.of .nat x); simp only [k1Pos_mk_fire hxa]
          have hne_p : k1Prod r'.val 0 ≠ a := by rw [ha_eq, hpid]; intro h; simp [k1Prod, k1ProdCta] at h
          by_cases hc : k1Cons ((r'.val + 1) % 2) 0 = a
          · have ht0 : t'.val = 0 := by rw [ha_eq] at hc; simp [k1Cons, k1ConsCta] at hc; exact hc.2.symm
            have hns := hnot_sig0 ht0 sl'
            simp only [hne_p, hc, ↓reduceIte]; unfold k1SigExpected; split_ifs <;> omega
          · simp [hne_p, hc]
        · intro r' sl' t'' j'
          dsimp only
          rw [k1RawLaunch_cells, w.read_other _ _ _ _ (Ne.symm (outAddr_ne_qAddr _ _ _ _))]
          have hne_p : k1Prod r'.val t''.val ≠ a := by rw [ha_eq, hpid]; intro h; simp [k1Prod, k1ProdCta] at h
          simpa [k1Pos_mk_fire hxa, hne_p] using inv.q_val r' sl' t'' j'
        · intro r' t'' it' j'
          dsimp only; rw [k1RawLaunch_cells]
          by_cases hsame : outAddr ((r'.val + 1) % 2) (it'.val * 8 + 4 * t''.val + j'.val) =
              outAddr r.val (iter.val * 8 + 4 * t'.val + j.val)
          · obtain ⟨hpr, hoff⟩ := outAddr_eq_iff.mp hsame
            have hr' : r'.val = (r.val + 1) % 2 := by omega
            rw [hsame, w.read_same]; intro _
            have hteq : t''.val = t'.val := by omega
            have hjeq : j'.val = j.val := by omega
            have hiteq : it'.val = iter.val := by omega
            rw [hr', hteq, hjeq, hiteq]
          · rw [w.read_other _ _ _ _ hsame]
            have hov := inv.out_val r' t'' it' j'; dsimp only at hov; simp only [k1Pos_mk_fire hxa]
            by_cases hc : k1Cons ((r'.val + 1) % 2) t''.val = a
            · have hr' : (r'.val + 1) % 2 = r.val := by rw [ha_eq] at hc; simp [k1Cons, k1ConsCta] at hc; exact hc.1.1
              have ht_eq : t''.val = t'.val := by rw [ha_eq] at hc; simp [k1Cons, k1ConsCta] at hc; exact hc.2
              have hne_both : ¬ (it'.val = iter.val ∧ j'.val = j.val) := by
                rintro ⟨hit, hj⟩; exact hsame (by rw [hr', hit, ht_eq, hj])
              simp only [hc, ↓reduceIte]; rw [hc] at hov
              exact fun h1 => hov (by simp only [k1PutStoreIdx, ht_eq] at hn_eq h1 ⊢; split_ifs at hn_eq h1 ⊢ <;> omega)
            · simpa [hc] using hov
      | _ => cases hev
    | syncOp ph hsync hrem0 hrem1 =>
      have hmem_eq : mem' = s.mem := by
        rcases hsync with ⟨rfl, hev_ph⟩ | ⟨rfl, hodd_ph⟩
        · obtain ⟨hev, _⟩ := hmat
          have hev' : h.event = .bump ⟨SyncCut.phaseObject ⟨r.val, [pid.val]⟩ 2, .add, 1, .atomic .cta .release⟩ := by
            rw [hev]; simp [SyncCut.half, hev_ph]
          cases hfire with
          | bump _ _ _ _ => cases hev'; rfl
          | _ => cases hev'
        · obtain ⟨hev, _⟩ := hmat
          have hne : ph % 2 ≠ 0 := by omega
          have hev' : h.event = .wait (SyncCut.phaseObject ⟨r.val, [pid.val]⟩ 2) .ge ((ph / 2 + 1) * 2) (.atomic .cta .acquire) := by
            rw [hev]; simp [SyncCut.half, hne]
          cases hfire with
          | wait _ _ _ _ _ _ _ _ => cases hev'; rfl
          | _ => cases hev'
      subst hmem_eq
      have hfl_next : Follows ((k1RawLaunch w).program a) a (k [v]) rest (k1PendExpected init a (n + 1)) := by
        have hp_n : k1PendExpected init a (n + 1) = none := by
          rw [ha_eq]; exact k1PendExpected_after_nonLoad init r pid t' n
            (fun ht0 => by have := hrem0 ht0; omega) (fun ht1 => by have := hrem1 ht1; omega)
        rw [hp_n]
        rcases hcont with ⟨_, hbad, _⟩ | ⟨_, hfk⟩
        · rcases hsync with ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> cases hbad
        · exact hfk _
      exact k1MemInv_noMemChange_noThreshold r pid t' inv ha ha_eq hxa hdrop hfl_next
        (fun ht0 sl => by have := hrem0 ht0; omega)
        (fun it' j' => by
          by_cases ht0 : t'.val = 0
          · have := hrem0 ht0; simp [k1PutStoreIdx, ht0]; omega
          · have ht1 : t'.val = 1 := by omega
            have := hrem1 ht1; simp [k1PutStoreIdx, ht1]; omega)

/-- Full 2-epoch invariant holds on every reachable configuration of `k1RawLaunch w`. -/
private theorem k1MemInv_run {w : CellWrites} {init : DistState}
    (hfresh : K1FreshSignals init) (htyped : K1TypedInputs init)
    {sched : Schedule} {f : Config (Except String Scale.Cursor)}
    (run : Run (k1RawLaunch w) ((k1RawLaunch w).initial init) sched f) :
    K1MemInv w init f :=
  run_snoc_ind (K1MemInv w init) (k1MemInv_initial w hfresh)
    (fun _ _ _ _ rpre inv st => k1MemInv_step htyped rpre inv st) run

/-! ### Exact history-prefix extraction, cross-rank `ReadsFrom` `HB`, `DRF`, `NoFault`, `Post` -/

/-- Every step of `k1RawLaunch w` appends exactly 1 occurrence to `history`, so every prefix
`f.history.take k` (`k ≤ f.history.length`) is the history of a reachable prefix run! -/
private theorem k1_run_prefix {w : CellWrites} {init : DistState} {sched : Schedule}
    {f : Config (Except String Scale.Cursor)}
    (run : Run (k1RawLaunch w) ((k1RawLaunch w).initial init) sched f) :
    ∀ k ≤ f.history.length, ∃ sched_p fp,
      Run (k1RawLaunch w) ((k1RawLaunch w).initial init) sched_p fp ∧ fp.history = f.history.take k := by
  have hQ : ∀ f : Config (Except String Scale.Cursor),
      (∃ s0, Run (k1RawLaunch w) ((k1RawLaunch w).initial init) s0 f) →
      (∀ k ≤ f.history.length, ∃ sched_p fp,
        Run (k1RawLaunch w) ((k1RawLaunch w).initial init) sched_p fp ∧ fp.history = f.history.take k) := by
    intro f ⟨s0, r0⟩
    refine run_snoc_ind (fun cfg => ∀ k ≤ cfg.history.length, ∃ sched_p fp,
        Run (k1RawLaunch w) ((k1RawLaunch w).initial init) sched_p fp ∧ fp.history = cfg.history.take k)
      (fun k hk => by
        simp only [Launch.initial, List.length_nil] at hk
        have hk0 : k = 0 := by omega
        subst hk0
        exact ⟨[], (k1RawLaunch w).initial init, .nil _, rfl⟩)
      (fun s u ch sc rpre ih st k hk => by
        have pinv := k1PrefixInv_run (k1Raw_follows_spec w) (k1Raw_segment_error k1Spec w) rpre
        have hone : ∃ o, u.history = s.history ++ [o] := by
          cases st with
          | segment => exact ⟨_, rfl⟩
          | @fire a h t cont final vs atPC _ hevs =>
            have hsome := pinv.only_k1_pc a (by rw [atPC]; simp)
            obtain ⟨acts, ha⟩ := Option.isSome_iff_exists.mp hsome
            obtain ⟨_, _, _, _, hpc⟩ := pinv.actor_state a acts ha
            rw [atPC] at hpc
            obtain ⟨rfl, _⟩ := hpc
            have hhh := fireGroup_history hevs
            exact ⟨.issued a h, by simpa using hhh⟩
          | deliver outstanding =>
            rw [pinv.no_pending] at outstanding; simp at outstanding
        obtain ⟨o, hu_hist⟩ := hone
        rw [hu_hist, List.length_append, List.length_singleton] at hk
        by_cases hle : k ≤ s.history.length
        · obtain ⟨sp, fp, rp, hp⟩ := ih k hle
          exact ⟨sp, fp, rp, by rw [hu_hist, List.take_append_of_le_length hle]; exact hp⟩
        · have hkeq : k = s.history.length + 1 := by omega
          refine ⟨sc ++ [ch], u, run_append_one rpre st, ?_⟩
          rw [hkeq, hu_hist, List.take_of_length_le (by simp)] ) r0
  exact hQ f ⟨sched, run⟩

/-- Helper: every occurrence in `f.history` that writes `sigAddr peer slot` (`peer = (r + 1) % 2`)
is one of the 4 `storeSig` actions: `P(r, 0)` at `14*slot + 13` or `14*(slot+2) + 13`,
or `C(peer, 0)` at `14*slot + 13` or `14*(slot+2) + 13`. -/
private theorem k1_sig_writer_classify {w : CellWrites} {init : DistState} {sched : Schedule}
    {f : Config (Except String Scale.Cursor)}
    (run : Run (k1RawLaunch w) ((k1RawLaunch w).initial init) sched f)
    {k : Nat} {o : Occurrence} {ak : AccessKind} {m : Dist.Mode}
    (r slot : Fin 2)
    (hk : f.history[k]? = some o)
    (hacc : o.access (sigAddr ((r.val + 1) % 2) slot.val) ak m) (hwr : ak.writes = Bool.true) :
    ∃ x, o = .issued x.actor x ∧
      ((x.actor = k1Prod r.val 0 ∧
        (occCount (f.history.take k) (k1Prod r.val 0) = 14 * slot.val + 13 ∨
         occCount (f.history.take k) (k1Prod r.val 0) = 14 * (slot.val + 2) + 13)) ∨
       (x.actor = k1Cons ((r.val + 1) % 2) 0 ∧
        (occCount (f.history.take k) (k1Cons ((r.val + 1) % 2) 0) = 14 * slot.val + 13 ∨
         occCount (f.history.take k) (k1Cons ((r.val + 1) % 2) 0) = 14 * (slot.val + 2) + 13))) := by
  have pinv := k1PrefixInv_run (k1Raw_follows_spec w) (k1Raw_segment_error k1Spec w) run
  have ho_mem : o ∈ f.history := List.mem_of_getElem? hk
  rcases pinv.hist_ok o ho_mem with ⟨b, rfl, _⟩ | ⟨b, x, rfl, hxb, hsome⟩
  · cases ak <;> cases m <;> simp [Occurrence.access] at hacc
  · obtain ⟨acts, ha⟩ := Option.isSome_iff_exists.mp hsome
    obtain ⟨_, _, act, hat, hev⟩ := k1PrefixInv_at_issued pinv ha hk hxb
    obtain ⟨r', pid', t', hb_eq⟩ := k1Acts_decode ha
    have ha' : k1Acts (.thread ⟨r'.val, [pid'.val]⟩ 0 t'.val) = some acts := hb_eq ▸ ha
    have hcls := k1Acts_classify r' pid' t' ha' hat
    simp only [Occurrence.access, hev] at hacc
    cases hcls with
    | prodWaitSig iter _ _ _ hact_eq =>
      subst hact_eq; simp [K1Act.eventOf, Event.accesses] at hacc
      obtain ⟨rfl, _, _⟩ := hacc; cases hwr
    | consWaitSig iter _ _ _ hact_eq =>
      subst hact_eq; simp [K1Act.eventOf, Event.accesses] at hacc
      obtain ⟨rfl, _, _⟩ := hacc; cases hwr
    | prodPutLoad iter j _ _ hact_eq =>
      subst hact_eq; simp [K1Act.eventOf, Event.accesses] at hacc
      obtain ⟨rfl, _, _⟩ := hacc; cases hwr
    | consPutLoad iter j _ _ hact_eq =>
      subst hact_eq; simp [K1Act.eventOf, Event.accesses] at hacc
      obtain ⟨rfl, _, _⟩ := hacc; cases hwr
    | prodPutStore iter j _ _ hact_eq =>
      subst hact_eq; simp [K1Act.eventOf, Event.accesses] at hacc
      exact absurd hacc.2.1.symm (qAddr_ne_sigAddr _ _ _ _)
    | consPutStore iter j _ _ hact_eq =>
      subst hact_eq; simp [K1Act.eventOf, Event.accesses] at hacc
      exact absurd hacc.2.1.symm (outAddr_ne_sigAddr _ _ _ _)
    | syncOp ph hsync _ _ =>
      rcases hsync with ⟨rfl, hev_ph⟩ | ⟨rfl, hodd_ph⟩
      · simp [K1Act.eventOf, SyncCut.half, hev_ph, Event.accesses, Bump.accesses, SyncCut.phaseObject] at hacc
      · have hne : ph % 2 ≠ 0 := by omega
        simp [K1Act.eventOf, SyncCut.half, hne, Event.accesses, SyncCut.phaseObject] at hacc
    | prodStoreSig iter hpid ht0 hn_eq hact_eq =>
      subst hact_eq; simp [K1Act.eventOf, Event.accesses] at hacc
      obtain ⟨_, hp_eq, _⟩ := hacc
      obtain ⟨hpr, hsl⟩ := sigAddr_eq_iff.mp hp_eq
      have hr_eq : r'.val = r.val := by omega
      have hb_p : b = k1Prod r.val 0 := by rw [hb_eq, hr_eq, hpid, ht0]; rfl
      refine ⟨x, by rw [hxb], .inl ⟨by rw [hxb, hb_p], ?_⟩⟩
      rw [← hb_p]
      have : iter.val = slot.val ∨ iter.val = slot.val + 2 := by omega
      rcases this with h | h <;> [left; right] <;> omega
    | consStoreSig iter hpid ht0 hn_eq hact_eq =>
      subst hact_eq; simp [K1Act.eventOf, Event.accesses] at hacc
      obtain ⟨_, hp_eq, _⟩ := hacc
      obtain ⟨hpr, hsl⟩ := sigAddr_eq_iff.mp hp_eq
      have hb_c : b = k1Cons ((r.val + 1) % 2) 0 := by rw [hb_eq, hpr, hpid, ht0]; rfl
      refine ⟨x, by rw [hxb], .inr ⟨by rw [hxb, hb_c], ?_⟩⟩
      rw [← hb_c]
      have : iter.val = slot.val ∨ iter.val = slot.val + 2 := by omega
      rcases this with h | h <;> [left; right] <;> omega

/-- Strict history-index ordering between cross-rank signal release and acquire via `k1_run_prefix`
and `k1MemInv_run.sig_ord`. -/
private theorem k1_sig_ord_lt {w : CellWrites} {init : DistState}
    (hfresh : K1FreshSignals init) (htyped : K1TypedInputs init)
    {sched : Schedule} {f : Config (Except String Scale.Cursor)}
    (run : Run (k1RawLaunch w) ((k1RawLaunch w).initial init) sched f)
    {i j : Nat} {a1 a2 : Agent} {x2 : Emission}
    (hj : f.history[j]? = some (.issued a2 x2)) (hx2 : x2.actor = a2)
    (hne : a1 ≠ a2)
    (hpref : ∀ fp : Config (Except String Scale.Cursor),
      fp.history = f.history.take (j + 1) → K1MemInv w init fp →
      occCount (f.history.take i) a1 < k1Pos fp a1) :
    i < j := by
  have hj_lt : j < f.history.length := (List.getElem?_eq_some_iff.mp hj).1
  obtain ⟨sp, fp, rp, hfp⟩ := k1_run_prefix run (j + 1) (Nat.succ_le_of_lt hj_lt)
  have hinv_p := k1MemInv_run hfresh htyped rp
  have hlt_fp := hpref fp hfp hinv_p
  rw [k1Pos, hfp] at hlt_fp
  have htake_j1 : occCount (f.history.take (j + 1)) a1 = occCount (f.history.take j) a1 := by
    rw [List.take_add_one, hj, Option.toList_some, occCount_append]
    simp [occCount, Occurrence.event?, hx2, Ne.symm hne]
  rw [htake_j1] at hlt_fp
  by_contra hge
  have hji : j ≤ i := Nat.le_of_not_lt hge
  have hmono := occCount_take_mono (h := f.history) hji a1
  omega

/-- Cross-rank `ReadsFrom` + `SyncEdge.hb_of_readsFrom` (ZERO `CountingEdge`s!) for all 3
cross-rank release-acquire pairs on `sigAddr ((r+1)%2) slot`:
- `phase = 0`: `P(r, 0)` `storeSig 1` (`14*slot + 13`) → `C(peer, 0)` `waitSig 1` (`14*slot`)
- `phase = 1`: `C(peer, 0)` `storeSig 2` (`14*slot + 13`) → `P(r, 0)` `waitSig 2` (`14*(slot+2)`)
- `phase = 2`: `P(r, 0)` `storeSig 3` (`14*(slot+2) + 13`) → `C(peer, 0)` `waitSig 3` (`14*(slot+2)`). -/
private theorem k1_sig_readsFrom_hb {w : CellWrites} {init : DistState}
    (hfresh : K1FreshSignals init) (htyped : K1TypedInputs init)
    {sched : Schedule} {f : Config (Except String Scale.Cursor)}
    (run : Run (k1RawLaunch w) ((k1RawLaunch w).initial init) sched f)
    (r slot : Fin 2) (phase : Fin 3) :
    let peer := (r.val + 1) % 2
    let aRel := if phase.val = 1 then k1Cons peer 0 else k1Prod r.val 0
    let aAcq := if phase.val = 1 then k1Prod r.val 0 else k1Cons peer 0
    let nRel := if phase.val = 2 then 14 * (slot.val + 2) + 13 else 14 * slot.val + 13
    let nAcq := if phase.val = 0 then 14 * slot.val else 14 * (slot.val + 2)
    ∀ i j x1 x2,
      f.history[i]? = some (.issued aRel x1) → x1.actor = aRel → occCount (f.history.take i) aRel = nRel →
      f.history[j]? = some (.issued aAcq x2) → x2.actor = aAcq → occCount (f.history.take j) aAcq = nAcq →
      ∀ p : Addr, HB (k1RawLaunch w) f.history p i j := by
  intro peer aRel aAcq nRel nAcq i j x1 x2 hi hx1 hci hj hx2 hcj p
  have pinv := k1PrefixInv_run (k1Raw_follows_spec w) (k1Raw_segment_error k1Spec w) run
  have hne_pc : k1Prod r.val 0 ≠ k1Cons peer 0 := by intro h; simp [k1Prod, k1Cons, k1ProdCta, k1ConsCta] at h
  have hne_aa : aRel ≠ aAcq := by
    rcases phase with ⟨phv, hph⟩; interval_cases phv
    · exact hne_pc
    · exact Ne.symm hne_pc
    · exact hne_pc
  -- 1. Prove `i < j`:
  have hij : i < j := by
    apply k1_sig_ord_lt hfresh htyped run hj hx2 hne_aa
    intro fp hfp hinv_p
    have hpos_acq : k1Pos fp aAcq = nAcq + 1 := by
      rw [k1Pos, hfp, occCount_take_issued hj hx2, hcj]
    have hso := hinv_p.sig_ord r slot
    dsimp only at hso
    rcases phase with ⟨phv, hph⟩; interval_cases phv
    · simp only [aRel, aAcq, nRel, nAcq, peer, show (0 : Nat) ≠ 1 by decide, show (0 : Nat) ≠ 2 by decide, ↓reduceIte] at hci hpos_acq ⊢
      have := hso.1 (by omega : 14 * slot.val < k1Pos fp (k1Cons ((r.val + 1) % 2) 0))
      omega
    · simp only [aRel, aAcq, nRel, nAcq, peer, show (1 : Nat) ≠ 0 by decide, show (1 : Nat) ≠ 2 by decide, ↓reduceIte] at hci hpos_acq ⊢
      have := hso.2.1 (by omega : 14 * (slot.val + 2) < k1Pos fp (k1Prod r.val 0))
      omega
    · simp only [aRel, aAcq, nRel, nAcq, peer, show (2 : Nat) ≠ 0 by decide, show (2 : Nat) ≠ 1 by decide, ↓reduceIte] at hci hpos_acq ⊢
      have := hso.2.2 (by omega : 14 * (slot.val + 2) < k1Pos fp (k1Cons ((r.val + 1) % 2) 0))
      omega
  -- 2. Prove `ReadsFrom f.history i j (.word (sigAddr peer slot))`: no write to `sigAddr peer slot` strictly between `i` and `j`!
  have hrf : ReadsFrom f.history i j (.word (sigAddr peer slot.val)) := by
    refine ⟨hij, fun k o hik hkj hk ak m hacc hwr => ?_, by simp [Counter.IsBarrier]⟩
    exfalso
    obtain ⟨xk, rfl, hwk⟩ := k1_sig_writer_classify run r slot hk hacc hwr
    have hk_lt : k < f.history.length := (List.getElem?_eq_some_iff.mp hk).1
    obtain ⟨sp, fp, rp, hfp⟩ := k1_run_prefix run (k + 1) (Nat.succ_le_of_lt hk_lt)
    have hinv_p := k1MemInv_run hfresh htyped rp
    have hso_k := hinv_p.sig_ord r slot
    dsimp only at hso_k
    rcases phase with ⟨phv, hph⟩; interval_cases phv
    · simp only [aRel, aAcq, nRel, nAcq, peer, show (0 : Nat) ≠ 1 by decide, show (0 : Nat) ≠ 2 by decide, ↓reduceIte] at hi hx1 hci hj hx2 hcj
      rcases hwk with ⟨hact_p, hcp | hcp⟩ | ⟨hact_c, hcc | hcc⟩
      · have := (occCount_take_lt_of_issued hi hx1 (hact_p ▸ hk) hact_p).1 hik; omega
      · have hp_k : k1Pos fp (k1Prod r.val 0) = 14 * (slot.val + 2) + 14 := by
          rw [k1Pos, hfp, occCount_take_issued (hact_p ▸ hk) hact_p, hcp]
        have hc_k : 14 * slot.val + 14 ≤ k1Pos fp (k1Cons ((r.val + 1) % 2) 0) := hso_k.2.1 (by omega)
        have hmono := occCount_take_mono (h := f.history) (by omega : k + 1 ≤ j) (k1Cons ((r.val + 1) % 2) 0)
        rw [k1Pos, hfp] at hc_k; omega
      · have := (occCount_take_lt_of_issued (hact_c ▸ hk) hact_c hj hx2).1 hkj; omega
      · have := (occCount_take_lt_of_issued (hact_c ▸ hk) hact_c hj hx2).1 hkj; omega
    · simp only [aRel, aAcq, nRel, nAcq, peer, show (1 : Nat) ≠ 0 by decide, show (1 : Nat) ≠ 2 by decide, ↓reduceIte] at hi hx1 hci hj hx2 hcj
      rcases hwk with ⟨hact_p, hcp | hcp⟩ | ⟨hact_c, hcc | hcc⟩
      · have hi_lt : i < f.history.length := (List.getElem?_eq_some_iff.mp hi).1
        obtain ⟨spi, fpi, rpi, hfpi⟩ := k1_run_prefix run (i + 1) (Nat.succ_le_of_lt hi_lt)
        have hso_i := (k1MemInv_run hfresh htyped rpi).sig_ord r slot
        dsimp only at hso_i
        have hc_i : k1Pos fpi (k1Cons ((r.val + 1) % 2) 0) = 14 * slot.val + 14 := by
          rw [k1Pos, hfpi, occCount_take_issued hi hx1, hci]
        have hp_i : 14 * slot.val + 14 ≤ k1Pos fpi (k1Prod r.val 0) := hso_i.1 (by omega)
        have hmono := occCount_take_mono (h := f.history) (by omega : i + 1 ≤ k) (k1Prod r.val 0)
        rw [k1Pos, hfpi] at hp_i; omega
      · have := (occCount_take_lt_of_issued (hact_p ▸ hk) hact_p hj hx2).1 hkj; omega
      · have := (occCount_take_lt_of_issued hi hx1 (hact_c ▸ hk) hact_c).1 hik; omega
      · have hc_k : k1Pos fp (k1Cons ((r.val + 1) % 2) 0) = 14 * (slot.val + 2) + 14 := by
          rw [k1Pos, hfp, occCount_take_issued (hact_c ▸ hk) hact_c, hcc]
        have hp_k : 14 * (slot.val + 2) + 14 ≤ k1Pos fp (k1Prod r.val 0) := hso_k.2.2 (by omega)
        have hmono := occCount_take_mono (h := f.history) (by omega : k + 1 ≤ j) (k1Prod r.val 0)
        rw [k1Pos, hfp] at hp_k; omega
    · simp only [aRel, aAcq, nRel, nAcq, peer, show (2 : Nat) ≠ 0 by decide, show (2 : Nat) ≠ 1 by decide, ↓reduceIte] at hi hx1 hci hj hx2 hcj
      rcases hwk with ⟨hact_p, hcp | hcp⟩ | ⟨hact_c, hcc | hcc⟩
      · have := (occCount_take_lt_of_issued hi hx1 (hact_p ▸ hk) hact_p).1 hik; omega
      · have := (occCount_take_lt_of_issued hi hx1 (hact_p ▸ hk) hact_p).1 hik; omega
      · have hi_lt : i < f.history.length := (List.getElem?_eq_some_iff.mp hi).1
        obtain ⟨spi, fpi, rpi, hfpi⟩ := k1_run_prefix run (i + 1) (Nat.succ_le_of_lt hi_lt)
        have hso_i := (k1MemInv_run hfresh htyped rpi).sig_ord r slot
        dsimp only at hso_i
        have hp_i : k1Pos fpi (k1Prod r.val 0) = 14 * (slot.val + 2) + 14 := by
          rw [k1Pos, hfpi, occCount_take_issued hi hx1, hci]
        have hc_i : 14 * slot.val + 14 ≤ k1Pos fpi (k1Cons ((r.val + 1) % 2) 0) := hso_i.2.1 (by omega)
        have hmono := occCount_take_mono (h := f.history) (by omega : i + 1 ≤ k) (k1Cons ((r.val + 1) % 2) 0)
        rw [k1Pos, hfpi] at hc_i; omega
      · have := (occCount_take_lt_of_issued (hact_c ▸ hk) hact_c hj hx2).1 hkj; omega
  -- 3. Identify `x1.event` (`.access .store (sigAddr peer slot) k1Sm`) and `x2.event` (`.wait (.word (sigAddr peer slot)) .eq _ k1Wm`),
  --    then apply `SyncEdge.hb_of_readsFrom`!
  have hrel_ev : x1.event = .access .store (sigAddr peer slot.val) k1Sm := by
    rcases phase with ⟨phv, hph⟩; interval_cases phv
    · simp only [aRel, nRel, show (0 : Nat) ≠ 1 by decide, show (0 : Nat) ≠ 2 by decide, ↓reduceIte] at hi hx1 hci
      have ha1 : k1Acts (k1Prod r.val 0) = some (k1Prod0Acts k1Sm k1Wm r.val) := by
        simp [k1Acts, k1ActsOf, k1Prod, k1ProdCta, r.isLt]
      obtain ⟨_, _, act, hat, hev⟩ := k1PrefixInv_at_issued pinv ha1 hi hx1
      rw [hci] at hat
      have hlk := k1Acts_spec_lookup r ⟨0, by omega⟩ ⟨0, by omega⟩ (14 * slot.val + 13)
      dsimp only at hlk; specialize hlk (by omega)
      rw [hat] at hlk; cases hlk
      rw [hev]; simp [K1Act.eventOf, peer, show (14 * slot.val + 13) % 14 = 13 by omega,
        show (14 * slot.val + 13) / 14 = slot.val by omega, show slot.val % 2 = slot.val by omega]
    · simp only [aRel, nRel, show (1 : Nat) ≠ 2 by decide, ↓reduceIte] at hi hx1 hci
      have ha1 : k1Acts (k1Cons peer 0) = some (k1Cons0Acts k1Sm k1Wm peer) := by
        simp [k1Acts, k1ActsOf, k1Cons, k1ConsCta, show peer < 2 by omega]
      obtain ⟨_, _, act, hat, hev⟩ := k1PrefixInv_at_issued pinv ha1 hi hx1
      rw [hci] at hat
      have hlk := k1Acts_spec_lookup ⟨peer, by omega⟩ ⟨1, by omega⟩ ⟨0, by omega⟩ (14 * slot.val + 13)
      dsimp only at hlk; specialize hlk (by omega)
      rw [hat] at hlk; cases hlk
      rw [hev]; simp [K1Act.eventOf, peer, show (14 * slot.val + 13) % 14 = 13 by omega,
        show (14 * slot.val + 13) / 14 = slot.val by omega, show slot.val % 2 = slot.val by omega]
    · simp only [aRel, nRel, show (2 : Nat) ≠ 1 by decide, ↓reduceIte] at hi hx1 hci
      have ha1 : k1Acts (k1Prod r.val 0) = some (k1Prod0Acts k1Sm k1Wm r.val) := by
        simp [k1Acts, k1ActsOf, k1Prod, k1ProdCta, r.isLt]
      obtain ⟨_, _, act, hat, hev⟩ := k1PrefixInv_at_issued pinv ha1 hi hx1
      rw [hci] at hat
      have hlk := k1Acts_spec_lookup r ⟨0, by omega⟩ ⟨0, by omega⟩ (14 * (slot.val + 2) + 13)
      dsimp only at hlk; specialize hlk (by omega)
      rw [hat] at hlk; cases hlk
      rw [hev]; simp [K1Act.eventOf, peer, show (14 * (slot.val + 2) + 13) % 14 = 13 by omega,
        show (14 * (slot.val + 2) + 13) / 14 = slot.val + 2 by omega, show (slot.val + 2) % 2 = slot.val by omega]
  have hacq_ev : ∃ v, x2.event = .wait (.word (sigAddr peer slot.val)) .eq v k1Wm := by
    rcases phase with ⟨phv, hph⟩; interval_cases phv
    · simp only [aAcq, nAcq, show (0 : Nat) ≠ 1 by decide, ↓reduceIte] at hj hx2 hcj
      have ha2 : k1Acts (k1Cons peer 0) = some (k1Cons0Acts k1Sm k1Wm peer) := by
        simp [k1Acts, k1ActsOf, k1Cons, k1ConsCta, show peer < 2 by omega]
      obtain ⟨_, _, act, hat, hev⟩ := k1PrefixInv_at_issued pinv ha2 hj hx2
      rw [hcj] at hat
      have hlk := k1Acts_spec_lookup ⟨peer, by omega⟩ ⟨1, by omega⟩ ⟨0, by omega⟩ (14 * slot.val)
      dsimp only at hlk; specialize hlk (by omega)
      rw [hat] at hlk; cases hlk
      exact ⟨1, by rw [hev]; simp [K1Act.eventOf, peer, show (14 * slot.val) % 14 = 0 by omega,
        show (14 * slot.val) / 14 = slot.val by omega, show slot.val % 2 = slot.val by omega,
        show slot.val / 2 = 0 by omega]⟩
    · simp only [aAcq, nAcq, show (1 : Nat) ≠ 0 by decide, ↓reduceIte] at hj hx2 hcj
      have ha2 : k1Acts (k1Prod r.val 0) = some (k1Prod0Acts k1Sm k1Wm r.val) := by
        simp [k1Acts, k1ActsOf, k1Prod, k1ProdCta, r.isLt]
      obtain ⟨_, _, act, hat, hev⟩ := k1PrefixInv_at_issued pinv ha2 hj hx2
      rw [hcj] at hat
      have hlk := k1Acts_spec_lookup r ⟨0, by omega⟩ ⟨0, by omega⟩ (14 * (slot.val + 2))
      dsimp only at hlk; specialize hlk (by omega)
      rw [hat] at hlk; cases hlk
      exact ⟨2, by rw [hev]; simp [K1Act.eventOf, peer, show (14 * (slot.val + 2)) % 14 = 0 by omega,
        show (14 * (slot.val + 2)) / 14 = slot.val + 2 by omega, show (slot.val + 2) % 2 = slot.val by omega,
        show (slot.val + 2) / 2 = 1 by omega]⟩
    · simp only [aAcq, nAcq, show (2 : Nat) ≠ 0 by decide, show (2 : Nat) ≠ 1 by decide, ↓reduceIte] at hj hx2 hcj
      have ha2 : k1Acts (k1Cons peer 0) = some (k1Cons0Acts k1Sm k1Wm peer) := by
        simp [k1Acts, k1ActsOf, k1Cons, k1ConsCta, show peer < 2 by omega]
      obtain ⟨_, _, act, hat, hev⟩ := k1PrefixInv_at_issued pinv ha2 hj hx2
      rw [hcj] at hat
      have hlk := k1Acts_spec_lookup ⟨peer, by omega⟩ ⟨1, by omega⟩ ⟨0, by omega⟩ (14 * (slot.val + 2))
      dsimp only at hlk; specialize hlk (by omega)
      rw [hat] at hlk; cases hlk
      exact ⟨3, by rw [hev]; simp [K1Act.eventOf, peer, show (14 * (slot.val + 2)) % 14 = 0 by omega,
        show (14 * (slot.val + 2)) / 14 = slot.val + 2 by omega, show (slot.val + 2) % 2 = slot.val by omega,
        show (slot.val + 2) / 2 = 1 by omega]⟩
  obtain ⟨vAcq, hacq_ev⟩ := hacq_ev
  have hedge : SyncEdge (k1RawLaunch w).reach p (aRel, x1.event) (aAcq, x2.event) :=
    ⟨.word (sigAddr peer slot.val), k1Sm, k1Wm,
      by rw [hrel_ev]; rfl, by rw [hacq_ev]; rfl, ⟨rfl, rfl, trivial, trivial⟩⟩
  exact SyncEdge.hb_of_readsFrom hedge
    (by rw [hi]; simp [Occurrence.event?, hx1])
    (by rw [hj]; simp [Occurrence.event?, hx2])
    (by rw [hrel_ev]; rfl) hrf

/-- Complete 4-point linear `HB` chain `W0 <HB R0 <HB W1 <HB R1` on every `queue_buf` cell
`qAddr ((r+1)%2) (slot*8 + 4*t + j)`, composing PO + CTA `RoundEdge` + cross-rank `ReadsFrom`! -/
private theorem k1_qAddr_step_hb {w : CellWrites} {init : DistState}
    (hfresh : K1FreshSignals init) (htyped : K1TypedInputs init)
    {sched : Schedule} {f : Config (Except String Scale.Cursor)}
    (run : Run (k1RawLaunch w) ((k1RawLaunch w).initial init) sched f)
    (r slot t : Fin 2) (j : Fin 4) (stepIdx : Fin 3) :
    let peer := (r.val + 1) % 2
    let p := qAddr peer (slot.val * 8 + 4 * t.val + j.val)
    let a1 := if stepIdx.val = 1 then k1Cons peer t.val else k1Prod r.val t.val
    let a2 := if stepIdx.val = 1 then k1Prod r.val t.val else k1Cons peer t.val
    let k1 := if stepIdx.val = 0 then k1PutStoreIdx t.val slot.val j.val
              else if stepIdx.val = 1 then k1PutLoadIdx t.val slot.val j.val
              else k1PutStoreIdx t.val (slot.val + 2) j.val
    let k2 := if stepIdx.val = 0 then k1PutLoadIdx t.val slot.val j.val
              else if stepIdx.val = 1 then k1PutStoreIdx t.val (slot.val + 2) j.val
              else k1PutLoadIdx t.val (slot.val + 2) j.val
    ∀ i1 i2 x1 x2,
      f.history[i1]? = some (.issued a1 x1) → x1.actor = a1 → occCount (f.history.take i1) a1 = k1 →
      f.history[i2]? = some (.issued a2 x2) → x2.actor = a2 → occCount (f.history.take i2) a2 = k2 →
      HB (k1RawLaunch w) f.history p i1 i2 := by
  intro peer p a1 a2 k1 k2 i1 i2 x1 x2 hi1 hx1 hc1 hi2 hx2 hc2
  have pinv := k1PrefixInv_run (k1Raw_follows_spec w) (k1Raw_segment_error k1Spec w) run
  have hinv := k1MemInv_run hfresh htyped run
  have hso := hinv.sig_ord r slot
  dsimp only at hso
  -- Helper: given an actor's issued action at `idx` with count `c`, any earlier count `c' < c` exists at `idx' < idx` with PO `HB`:
  have hpo_back : ∀ {a : Agent} {acts : List K1Act} {idx : Nat} {x : Emission} {c' : Nat},
      k1Acts a = some acts → f.history[idx]? = some (.issued a x) → x.actor = a →
      c' < occCount (f.history.take idx) a →
      ∃ idx' x', f.history[idx']? = some (.issued a x') ∧ x'.actor = a ∧
        occCount (f.history.take idx') a = c' ∧ HB (k1RawLaunch w) f.history p idx' idx := by
    intro a acts idx x c' ha hidx hxa hlt
    have hc_lt := (k1PrefixInv_at_issued pinv ha hidx hxa).1
    obtain ⟨idx', x', _, hidx', hx'a, hc'⟩ := k1PrefixInv_exists_issued pinv ha (lt_trans hlt hc_lt)
    have hidx_lt : idx' < idx := (occCount_take_lt_of_issued hidx' hx'a hidx hxa).2 (by omega)
    exact ⟨idx', x', hidx', hx'a, hc', k1_po_hb hidx_lt hidx' hidx⟩
  have hpo_fwd : ∀ {a : Agent} {acts : List K1Act} {idx : Nat} {x : Emission} {c' : Nat},
      k1Acts a = some acts → f.history[idx]? = some (.issued a x) → x.actor = a →
      occCount (f.history.take idx) a < c' → c' < k1Pos f a →
      ∃ idx' x', f.history[idx']? = some (.issued a x') ∧ x'.actor = a ∧
        occCount (f.history.take idx') a = c' ∧ HB (k1RawLaunch w) f.history p idx idx' := by
    intro a acts idx x c' ha hidx hxa hlt hlt_pos
    obtain ⟨idx', x', _, hidx', hx'a, hc'⟩ := k1PrefixInv_exists_issued pinv ha hlt_pos
    have hidx_lt : idx < idx' := (occCount_take_lt_of_issued hidx hxa hidx' hx'a).2 (by omega)
    exact ⟨idx', x', hidx', hx'a, hc', k1_po_hb hidx_lt hidx hidx'⟩
  -- Build the 7-hop chain for each `stepIdx ∈ {0, 1, 2}`:
  -- `i1 →(PO) iB1 →(RoundEdge) iW1 →(PO) iRel →(ReadsFrom) iAcq →(PO) iB2 →(RoundEdge) iW2 →(PO) i2`!
  have ha_p0 : k1Acts (k1Prod r.val 0) = some (k1Prod0Acts k1Sm k1Wm r.val) := by
    simp [k1Acts, k1ActsOf, k1Prod, k1ProdCta, r.isLt]
  have ha_c0 : k1Acts (k1Cons peer 0) = some (k1Cons0Acts k1Sm k1Wm peer) := by
    simp [k1Acts, k1ActsOf, k1Cons, k1ConsCta, show peer < 2 by omega]
  have ha_pt : ∃ acts, k1Acts (k1Prod r.val t.val) = some acts := by
    rcases t with ⟨tv, htv⟩; interval_cases tv <;> simp [k1Acts, k1ActsOf, k1Prod, k1ProdCta, r.isLt]
  have ha_ct : ∃ acts, k1Acts (k1Cons peer t.val) = some acts := by
    rcases t with ⟨tv, htv⟩; interval_cases tv <;> simp [k1Acts, k1ActsOf, k1Cons, k1ConsCta, show peer < 2 by omega]
  obtain ⟨actsPt, hapt⟩ := ha_pt
  obtain ⟨actsCt, hact⟩ := ha_ct
  rcases stepIdx with ⟨sv, hsv⟩; interval_cases sv
  · simp only [a1, a2, k1, k2, show (0 : Nat) ≠ 1 by decide, ↓reduceIte] at hi1 hx1 hc1 hi2 hx2 hc2
    -- Back from `R0` (`i2`) to `C(peer, t)` `syncWait` (`m2 = 2*slot+1`):
    have hw2_lt : k1WaitIdx t.val (2 * slot.val + 1) < k1PutLoadIdx t.val slot.val j.val := by
      have h1 : (2 * slot.val + 1 - 1) / 2 = slot.val := by omega
      have h2 : (2 * slot.val + 1 - 1) % 2 = 0 := by omega
      simp only [k1WaitIdx, k1BumpIdx, k1PutLoadIdx, h1, h2, ↓reduceIte]; split_ifs <;> omega
    obtain ⟨iW2, xW2, hiW2, hxW2, hcW2, hW2_i2⟩ := hpo_back hact hi2 hx2 (by omega : k1WaitIdx t.val (2 * slot.val + 1) < occCount (f.history.take i2) (k1Cons peer t.val))
    have hpos_W2 : k1WaitIdx t.val (2 * slot.val + 1) < k1Pos f (k1Cons peer t.val) := by
      have := (k1PrefixInv_at_issued pinv hact hiW2 hxW2).1; omega
    obtain ⟨hpos_B2, hround2⟩ := k1_cta_roundEdge run ⟨peer, by omega⟩ ⟨1, by omega⟩ ⟨0, by omega⟩ t
      (2 * slot.val + 1) (by omega) (by omega) (by simpa [k1Cons, k1ConsCta] using hpos_W2)
    obtain ⟨iB2, xB2, _, hiB2, hxB2, hcB2⟩ := k1PrefixInv_exists_issued pinv ha_c0 (by simpa [k1Cons, k1ConsCta] using hpos_B2)
    have hB2_W2 : HB (k1RawLaunch w) f.history p iB2 iW2 := by
      have ⟨hlt, hre⟩ := hround2 iB2 iW2 xB2 xW2 (by simpa [k1Cons, k1ConsCta] using hiB2)
        (by simpa [k1Cons, k1ConsCta] using hxB2) (by simpa [k1Cons, k1ConsCta] using hcB2)
        (by simpa [k1Cons, k1ConsCta] using hiW2) (by simpa [k1Cons, k1ConsCta] using hxW2)
        (by simpa [k1Cons, k1ConsCta] using hcW2)
      exact .single ⟨_, _, hiB2, hiW2, hlt, .inr (.inl (hre p))⟩
    -- Back from `C(peer, 0)` `syncBump` (`14*slot + 1`) to `C(peer, 0)` `waitSig 1` (`14*slot`):
    have hb2_eq : k1BumpIdx 0 (2 * slot.val + 1) = 14 * slot.val + 1 := by
      simp [k1BumpIdx, Nat.mul_div_cancel_left _ (by omega : 0 < 2)]
    obtain ⟨iAcq, xAcq, hiAcq, hxAcq, hcAcq, hAcq_B2⟩ := hpo_back ha_c0 hiB2 hxB2 (by omega : 14 * slot.val < occCount (f.history.take iB2) (k1Cons peer 0))
    have hc0_gt : 14 * slot.val < k1Pos f (k1Cons peer 0) := by
      have := (k1PrefixInv_at_issued pinv ha_c0 hiAcq hxAcq).1; omega
    have hp0_ge : 14 * slot.val + 14 ≤ k1Pos f (k1Prod r.val 0) := hso.1 hc0_gt
    obtain ⟨iRel, xRel, _, hiRel, hxRel, hcRel⟩ := k1PrefixInv_exists_issued pinv ha_p0 (by omega : 14 * slot.val + 13 < k1Pos f (k1Prod r.val 0))
    have hRel_Acq : HB (k1RawLaunch w) f.history p iRel iAcq :=
      k1_sig_readsFrom_hb hfresh htyped run r slot ⟨0, by omega⟩ iRel iAcq xRel xAcq hiRel hxRel hcRel hiAcq hxAcq hcAcq p
    -- Back from `P(r, 0)` `storeSig 1` (`14*slot + 13`) to `P(r, 0)` `syncWait` (`m1 = 2*slot + 2`, idx `14*slot + 12`):
    have hw1_eq : k1WaitIdx 0 (2 * slot.val + 2) = 14 * slot.val + 12 := by
      have h1 : (2 * slot.val + 2 - 1) / 2 = slot.val := by omega
      have h2 : (2 * slot.val + 2 - 1) % 2 = 1 := by omega
      simp only [k1WaitIdx, k1BumpIdx, h1, h2, show (1 : Nat) ≠ 0 by omega, ↓reduceIte]
    obtain ⟨iW1, xW1, hiW1, hxW1, hcW1, hW1_Rel⟩ := hpo_back ha_p0 hiRel hxRel (by omega : k1WaitIdx 0 (2 * slot.val + 2) < occCount (f.history.take iRel) (k1Prod r.val 0))
    obtain ⟨hpos_B1, hround1⟩ := k1_cta_roundEdge run r ⟨0, by omega⟩ t ⟨0, by omega⟩
      (2 * slot.val + 2) (by omega) (by omega) (by simpa [k1Prod, k1ProdCta] using (by omega : k1WaitIdx 0 (2 * slot.val + 2) < k1Pos f (k1Prod r.val 0)))
    have hb1_gt : k1PutStoreIdx t.val slot.val j.val < k1BumpIdx t.val (2 * slot.val + 2) := by
      have h1 : (2 * slot.val + 2 - 1) / 2 = slot.val := by omega
      have h2 : (2 * slot.val + 2 - 1) % 2 = 1 := by omega
      simp only [k1PutStoreIdx, k1BumpIdx, h1, h2, show (1 : Nat) ≠ 0 by omega, ↓reduceIte]; split_ifs <;> omega
    obtain ⟨iB1, xB1, hiB1, hxB1, hcB1, hi1_B1⟩ := hpo_fwd hapt hi1 hx1
      (by omega : occCount (f.history.take i1) (k1Prod r.val t.val) < k1BumpIdx t.val (2 * slot.val + 2))
      (by simpa [k1Prod, k1ProdCta] using hpos_B1)
    have hB1_W1 : HB (k1RawLaunch w) f.history p iB1 iW1 := by
      have ⟨hlt, hre⟩ := hround1 iB1 iW1 xB1 xW1 (by simpa [k1Prod, k1ProdCta] using hiB1)
        (by simpa [k1Prod, k1ProdCta] using hxB1) (by simpa [k1Prod, k1ProdCta] using hcB1)
        (by simpa [k1Prod, k1ProdCta] using hiW1) (by simpa [k1Prod, k1ProdCta] using hxW1)
        (by simpa [k1Prod, k1ProdCta] using hcW1)
      exact .single ⟨_, _, hiB1, hiW1, hlt, .inr (.inl (hre p))⟩
    exact (((((hi1_B1.trans hB1_W1).trans hW1_Rel).trans hRel_Acq).trans hAcq_B2).trans hB2_W2).trans hW2_i2
  · simp only [a1, a2, k1, k2, show (1 : Nat) ≠ 0 by decide, ↓reduceIte] at hi1 hx1 hc1 hi2 hx2 hc2
    have hw2_lt : k1WaitIdx t.val (2 * (slot.val + 2) + 1) < k1PutStoreIdx t.val (slot.val + 2) j.val := by
      have h1 : (2 * (slot.val + 2) + 1 - 1) / 2 = slot.val + 2 := by omega
      have h2 : (2 * (slot.val + 2) + 1 - 1) % 2 = 0 := by omega
      simp only [k1WaitIdx, k1BumpIdx, k1PutStoreIdx, h1, h2, ↓reduceIte]; split_ifs <;> omega
    obtain ⟨iW2, xW2, hiW2, hxW2, hcW2, hW2_i2⟩ := hpo_back hapt hi2 hx2 (by omega : k1WaitIdx t.val (2 * (slot.val + 2) + 1) < occCount (f.history.take i2) (k1Prod r.val t.val))
    have hpos_W2 : k1WaitIdx t.val (2 * (slot.val + 2) + 1) < k1Pos f (k1Prod r.val t.val) := by
      have := (k1PrefixInv_at_issued pinv hapt hiW2 hxW2).1; omega
    obtain ⟨hpos_B2, hround2⟩ := k1_cta_roundEdge run r ⟨0, by omega⟩ ⟨0, by omega⟩ t
      (2 * (slot.val + 2) + 1) (by omega) (by omega) (by simpa [k1Prod, k1ProdCta] using hpos_W2)
    obtain ⟨iB2, xB2, _, hiB2, hxB2, hcB2⟩ := k1PrefixInv_exists_issued pinv ha_p0 (by simpa [k1Prod, k1ProdCta] using hpos_B2)
    have hB2_W2 : HB (k1RawLaunch w) f.history p iB2 iW2 := by
      have ⟨hlt, hre⟩ := hround2 iB2 iW2 xB2 xW2 (by simpa [k1Prod, k1ProdCta] using hiB2)
        (by simpa [k1Prod, k1ProdCta] using hxB2) (by simpa [k1Prod, k1ProdCta] using hcB2)
        (by simpa [k1Prod, k1ProdCta] using hiW2) (by simpa [k1Prod, k1ProdCta] using hxW2)
        (by simpa [k1Prod, k1ProdCta] using hcW2)
      exact .single ⟨_, _, hiB2, hiW2, hlt, .inr (.inl (hre p))⟩
    have hb2_eq : k1BumpIdx 0 (2 * (slot.val + 2) + 1) = 14 * (slot.val + 2) + 1 := by
      simp [k1BumpIdx, Nat.mul_div_cancel_left _ (by omega : 0 < 2)]
    obtain ⟨iAcq, xAcq, hiAcq, hxAcq, hcAcq, hAcq_B2⟩ := hpo_back ha_p0 hiB2 hxB2 (by omega : 14 * (slot.val + 2) < occCount (f.history.take iB2) (k1Prod r.val 0))
    have hp0_gt : 14 * (slot.val + 2) < k1Pos f (k1Prod r.val 0) := by
      have := (k1PrefixInv_at_issued pinv ha_p0 hiAcq hxAcq).1; omega
    have hc0_ge : 14 * slot.val + 14 ≤ k1Pos f (k1Cons peer 0) := hso.2.1 hp0_gt
    obtain ⟨iRel, xRel, _, hiRel, hxRel, hcRel⟩ := k1PrefixInv_exists_issued pinv ha_c0 (by omega : 14 * slot.val + 13 < k1Pos f (k1Cons peer 0))
    have hRel_Acq : HB (k1RawLaunch w) f.history p iRel iAcq :=
      k1_sig_readsFrom_hb hfresh htyped run r slot ⟨1, by omega⟩ iRel iAcq xRel xAcq hiRel hxRel hcRel hiAcq hxAcq hcAcq p
    have hw1_eq : k1WaitIdx 0 (2 * slot.val + 2) = 14 * slot.val + 12 := by
      have h1 : (2 * slot.val + 2 - 1) / 2 = slot.val := by omega
      have h2 : (2 * slot.val + 2 - 1) % 2 = 1 := by omega
      simp only [k1WaitIdx, k1BumpIdx, h1, h2, show (1 : Nat) ≠ 0 by omega, ↓reduceIte]
    obtain ⟨iW1, xW1, hiW1, hxW1, hcW1, hW1_Rel⟩ := hpo_back ha_c0 hiRel hxRel (by omega : k1WaitIdx 0 (2 * slot.val + 2) < occCount (f.history.take iRel) (k1Cons peer 0))
    obtain ⟨hpos_B1, hround1⟩ := k1_cta_roundEdge run ⟨peer, by omega⟩ ⟨1, by omega⟩ t ⟨0, by omega⟩
      (2 * slot.val + 2) (by omega) (by omega) (by simpa [k1Cons, k1ConsCta] using (by omega : k1WaitIdx 0 (2 * slot.val + 2) < k1Pos f (k1Cons peer 0)))
    have hb1_gt : k1PutLoadIdx t.val slot.val j.val < k1BumpIdx t.val (2 * slot.val + 2) := by
      have h1 : (2 * slot.val + 2 - 1) / 2 = slot.val := by omega
      have h2 : (2 * slot.val + 2 - 1) % 2 = 1 := by omega
      simp only [k1PutLoadIdx, k1BumpIdx, h1, h2, show (1 : Nat) ≠ 0 by omega, ↓reduceIte]; split_ifs <;> omega
    obtain ⟨iB1, xB1, hiB1, hxB1, hcB1, hi1_B1⟩ := hpo_fwd hact hi1 hx1
      (by omega : occCount (f.history.take i1) (k1Cons peer t.val) < k1BumpIdx t.val (2 * slot.val + 2))
      (by simpa [k1Cons, k1ConsCta] using hpos_B1)
    have hB1_W1 : HB (k1RawLaunch w) f.history p iB1 iW1 := by
      have ⟨hlt, hre⟩ := hround1 iB1 iW1 xB1 xW1 (by simpa [k1Cons, k1ConsCta] using hiB1)
        (by simpa [k1Cons, k1ConsCta] using hxB1) (by simpa [k1Cons, k1ConsCta] using hcB1)
        (by simpa [k1Cons, k1ConsCta] using hiW1) (by simpa [k1Cons, k1ConsCta] using hxW1)
        (by simpa [k1Cons, k1ConsCta] using hcW1)
      exact .single ⟨_, _, hiB1, hiW1, hlt, .inr (.inl (hre p))⟩
    exact (((((hi1_B1.trans hB1_W1).trans hW1_Rel).trans hRel_Acq).trans hAcq_B2).trans hB2_W2).trans hW2_i2
  · simp only [a1, a2, k1, k2, show (2 : Nat) ≠ 0 by decide, show (2 : Nat) ≠ 1 by decide, ↓reduceIte] at hi1 hx1 hc1 hi2 hx2 hc2
    have hw2_lt : k1WaitIdx t.val (2 * (slot.val + 2) + 1) < k1PutLoadIdx t.val (slot.val + 2) j.val := by
      have h1 : (2 * (slot.val + 2) + 1 - 1) / 2 = slot.val + 2 := by omega
      have h2 : (2 * (slot.val + 2) + 1 - 1) % 2 = 0 := by omega
      simp only [k1WaitIdx, k1BumpIdx, k1PutLoadIdx, h1, h2, ↓reduceIte]; split_ifs <;> omega
    obtain ⟨iW2, xW2, hiW2, hxW2, hcW2, hW2_i2⟩ := hpo_back hact hi2 hx2 (by omega : k1WaitIdx t.val (2 * (slot.val + 2) + 1) < occCount (f.history.take i2) (k1Cons peer t.val))
    have hpos_W2 : k1WaitIdx t.val (2 * (slot.val + 2) + 1) < k1Pos f (k1Cons peer t.val) := by
      have := (k1PrefixInv_at_issued pinv hact hiW2 hxW2).1; omega
    obtain ⟨hpos_B2, hround2⟩ := k1_cta_roundEdge run ⟨peer, by omega⟩ ⟨1, by omega⟩ ⟨0, by omega⟩ t
      (2 * (slot.val + 2) + 1) (by omega) (by omega) (by simpa [k1Cons, k1ConsCta] using hpos_W2)
    obtain ⟨iB2, xB2, _, hiB2, hxB2, hcB2⟩ := k1PrefixInv_exists_issued pinv ha_c0 (by simpa [k1Cons, k1ConsCta] using hpos_B2)
    have hB2_W2 : HB (k1RawLaunch w) f.history p iB2 iW2 := by
      have ⟨hlt, hre⟩ := hround2 iB2 iW2 xB2 xW2 (by simpa [k1Cons, k1ConsCta] using hiB2)
        (by simpa [k1Cons, k1ConsCta] using hxB2) (by simpa [k1Cons, k1ConsCta] using hcB2)
        (by simpa [k1Cons, k1ConsCta] using hiW2) (by simpa [k1Cons, k1ConsCta] using hxW2)
        (by simpa [k1Cons, k1ConsCta] using hcW2)
      exact .single ⟨_, _, hiB2, hiW2, hlt, .inr (.inl (hre p))⟩
    have hb2_eq : k1BumpIdx 0 (2 * (slot.val + 2) + 1) = 14 * (slot.val + 2) + 1 := by
      simp [k1BumpIdx, Nat.mul_div_cancel_left _ (by omega : 0 < 2)]
    obtain ⟨iAcq, xAcq, hiAcq, hxAcq, hcAcq, hAcq_B2⟩ := hpo_back ha_c0 hiB2 hxB2 (by omega : 14 * (slot.val + 2) < occCount (f.history.take iB2) (k1Cons peer 0))
    have hc0_gt : 14 * (slot.val + 2) < k1Pos f (k1Cons peer 0) := by
      have := (k1PrefixInv_at_issued pinv ha_c0 hiAcq hxAcq).1; omega
    have hp0_ge : 14 * (slot.val + 2) + 14 ≤ k1Pos f (k1Prod r.val 0) := hso.2.2 hc0_gt
    obtain ⟨iRel, xRel, _, hiRel, hxRel, hcRel⟩ := k1PrefixInv_exists_issued pinv ha_p0 (by omega : 14 * (slot.val + 2) + 13 < k1Pos f (k1Prod r.val 0))
    have hRel_Acq : HB (k1RawLaunch w) f.history p iRel iAcq :=
      k1_sig_readsFrom_hb hfresh htyped run r slot ⟨2, by omega⟩ iRel iAcq xRel xAcq hiRel hxRel hcRel hiAcq hxAcq hcAcq p
    have hw1_eq : k1WaitIdx 0 (2 * (slot.val + 2) + 2) = 14 * (slot.val + 2) + 12 := by
      have h1 : (2 * (slot.val + 2) + 2 - 1) / 2 = slot.val + 2 := by omega
      have h2 : (2 * (slot.val + 2) + 2 - 1) % 2 = 1 := by omega
      simp only [k1WaitIdx, k1BumpIdx, h1, h2, show (1 : Nat) ≠ 0 by omega, ↓reduceIte]
    obtain ⟨iW1, xW1, hiW1, hxW1, hcW1, hW1_Rel⟩ := hpo_back ha_p0 hiRel hxRel (by omega : k1WaitIdx 0 (2 * (slot.val + 2) + 2) < occCount (f.history.take iRel) (k1Prod r.val 0))
    obtain ⟨hpos_B1, hround1⟩ := k1_cta_roundEdge run r ⟨0, by omega⟩ t ⟨0, by omega⟩
      (2 * (slot.val + 2) + 2) (by omega) (by omega) (by simpa [k1Prod, k1ProdCta] using (by omega : k1WaitIdx 0 (2 * (slot.val + 2) + 2) < k1Pos f (k1Prod r.val 0)))
    have hb1_gt : k1PutStoreIdx t.val (slot.val + 2) j.val < k1BumpIdx t.val (2 * (slot.val + 2) + 2) := by
      have h1 : (2 * (slot.val + 2) + 2 - 1) / 2 = slot.val + 2 := by omega
      have h2 : (2 * (slot.val + 2) + 2 - 1) % 2 = 1 := by omega
      simp only [k1PutStoreIdx, k1BumpIdx, h1, h2, show (1 : Nat) ≠ 0 by omega, ↓reduceIte]; split_ifs <;> omega
    obtain ⟨iB1, xB1, hiB1, hxB1, hcB1, hi1_B1⟩ := hpo_fwd hapt hi1 hx1
      (by omega : occCount (f.history.take i1) (k1Prod r.val t.val) < k1BumpIdx t.val (2 * (slot.val + 2) + 2))
      (by simpa [k1Prod, k1ProdCta] using hpos_B1)
    have hB1_W1 : HB (k1RawLaunch w) f.history p iB1 iW1 := by
      have ⟨hlt, hre⟩ := hround1 iB1 iW1 xB1 xW1 (by simpa [k1Prod, k1ProdCta] using hiB1)
        (by simpa [k1Prod, k1ProdCta] using hxB1) (by simpa [k1Prod, k1ProdCta] using hcB1)
        (by simpa [k1Prod, k1ProdCta] using hiW1) (by simpa [k1Prod, k1ProdCta] using hxW1)
        (by simpa [k1Prod, k1ProdCta] using hcW1)
      exact .single ⟨_, _, hiB1, hiW1, hlt, .inr (.inl (hre p))⟩
    exact (((((hi1_B1.trans hB1_W1).trans hW1_Rel).trans hRel_Acq).trans hAcq_B2).trans hB2_W2).trans hW2_i2

/-- Direct data-race freedom (`DRF`) on the raw shared-front-end launch `k1RawLaunch w`
(zero `CountingEdge`s). -/
theorem k1Raw_drf (w : CellWrites) {init : DistState}
    (hfresh : K1FreshSignals init) (htyped : K1TypedInputs init) :
    DRF (k1RawLaunch w) init := by
  intro sched f run hrace
  obtain ⟨i, j, ox, oy, p, kx, ky, mx, my, hij, hi, hj, hax, hay, hwr, hnot_at, hnot_hb⟩ := hrace
  have pinv := k1PrefixInv_run (k1Raw_follows_spec w) (k1Raw_segment_error k1Spec w) run
  -- Extract both occurrences as `.issued` with classified `K1ActClass`:
  rcases pinv.hist_ok ox (List.mem_of_getElem? hi) with ⟨_, rfl, _⟩ | ⟨ax, ex, rfl, hex_a, hsome_x⟩
  · cases kx <;> cases mx <;> simp [Occurrence.access] at hax
  rcases pinv.hist_ok oy (List.mem_of_getElem? hj) with ⟨_, rfl, _⟩ | ⟨ay, ey, rfl, hey_a, hsome_y⟩
  · cases ky <;> cases my <;> simp [Occurrence.access] at hay
  obtain ⟨actsX, hax_s⟩ := Option.isSome_iff_exists.mp hsome_x
  obtain ⟨actsY, hay_s⟩ := Option.isSome_iff_exists.mp hsome_y
  obtain ⟨_, _, actX, hatX, hevX⟩ := k1PrefixInv_at_issued pinv hax_s hi hex_a
  obtain ⟨_, _, actY, hatY, hevY⟩ := k1PrefixInv_at_issued pinv hay_s hj hey_a
  obtain ⟨rx, pidx, tx, hax_eq⟩ := k1Acts_decode hax_s
  obtain ⟨ry, pidy, ty, hay_eq⟩ := k1Acts_decode hay_s
  have hclsX := k1Acts_classify rx pidx tx (hax_eq ▸ hax_s) hatX
  have hclsY := k1Acts_classify ry pidy ty (hay_eq ▸ hay_s) hatY
  simp only [Occurrence.access, hevX] at hax
  simp only [Occurrence.access, hevY] at hay
  -- Eliminate impossible `syncOp` cases immediately:
  have hsync_no_acc : ∀ {c : Cta} {ph : Nat} {k m},
      ((k, p, m) ∈ (K1Act.syncBump c ph).eventOf.accesses → ph % 2 = 0 → False) ∧
      ((k, p, m) ∈ (K1Act.syncWait c ph).eventOf.accesses → ph % 2 = 1 → False) := by
    intro c ph k m
    exact ⟨fun hm hev => by simp [K1Act.eventOf, SyncCut.half, hev, Event.accesses, Bump.accesses, SyncCut.phaseObject] at hm,
           fun hm hodd => by simp [K1Act.eventOf, SyncCut.half, show ph % 2 ≠ 0 by omega, Event.accesses, SyncCut.phaseObject] at hm⟩
  -- Helper: same actor ⇒ `k1_po_hb` contradicts `hnot_hb`!
  have hne_actor : ax ≠ ay := by
    intro heq; subst heq; exact hnot_hb (k1_po_hb hij hi hj)
  -- Helper: both `.atomic .sys _` contradicts `hnot_at`!
  have hsys_at : ∀ o1 o2, mx = .atomic .sys o1 → my = .atomic .sys o2 → False := by
    intro o1 o2 h1 h2; subst h1; subst h2
    exact hnot_at ⟨trivial, trivial⟩
  -- Dispatch on `hclsX` and `hclsY`:
  cases hclsX with
  | syncOp ph hsync _ _ =>
    rcases hsync with ⟨rfl, h⟩ | ⟨rfl, h⟩
    · exact (hsync_no_acc (c := ⟨rx.val, [pidx.val]⟩) (ph := ph)).1 hax h
    · exact (hsync_no_acc (c := ⟨rx.val, [pidx.val]⟩) (ph := ph)).2 hax h
  | prodWaitSig itx _ _ _ hactX =>
    subst hactX; simp [K1Act.eventOf, Event.accesses] at hax
    obtain ⟨rfl, rfl, rfl⟩ := hax
    cases hclsY with
    | syncOp ph hsync _ _ =>
      rcases hsync with ⟨rfl, h⟩ | ⟨rfl, h⟩
      · exact (hsync_no_acc (c := ⟨ry.val, [pidy.val]⟩) (ph := ph)).1 hay h
      · exact (hsync_no_acc (c := ⟨ry.val, [pidy.val]⟩) (ph := ph)).2 hay h
    | prodWaitSig _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact hsys_at _ _ rfl hay.2.2
    | consWaitSig _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact hsys_at _ _ rfl hay.2.2
    | prodStoreSig _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact hsys_at _ _ rfl hay.2.2
    | consStoreSig _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact hsys_at _ _ rfl hay.2.2
    | prodPutLoad _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact inAddr_ne_sigAddr _ _ _ _ hay.2.1.symm
    | prodPutStore _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact qAddr_ne_sigAddr _ _ _ _ hay.2.1.symm
    | consPutLoad _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact qAddr_ne_sigAddr _ _ _ _ hay.2.1.symm
    | consPutStore _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact outAddr_ne_sigAddr _ _ _ _ hay.2.1.symm
  | consWaitSig itx _ _ _ hactX =>
    subst hactX; simp [K1Act.eventOf, Event.accesses] at hax
    obtain ⟨rfl, rfl, rfl⟩ := hax
    cases hclsY with
    | syncOp ph hsync _ _ =>
      rcases hsync with ⟨rfl, h⟩ | ⟨rfl, h⟩
      · exact (hsync_no_acc (c := ⟨ry.val, [pidy.val]⟩) (ph := ph)).1 hay h
      · exact (hsync_no_acc (c := ⟨ry.val, [pidy.val]⟩) (ph := ph)).2 hay h
    | prodWaitSig _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact hsys_at _ _ rfl hay.2.2
    | consWaitSig _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact hsys_at _ _ rfl hay.2.2
    | prodStoreSig _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact hsys_at _ _ rfl hay.2.2
    | consStoreSig _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact hsys_at _ _ rfl hay.2.2
    | prodPutLoad _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact inAddr_ne_sigAddr _ _ _ _ hay.2.1.symm
    | prodPutStore _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact qAddr_ne_sigAddr _ _ _ _ hay.2.1.symm
    | consPutLoad _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact qAddr_ne_sigAddr _ _ _ _ hay.2.1.symm
    | consPutStore _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact outAddr_ne_sigAddr _ _ _ _ hay.2.1.symm
  | prodStoreSig itx _ _ _ hactX =>
    subst hactX; simp [K1Act.eventOf, Event.accesses] at hax
    obtain ⟨rfl, rfl, rfl⟩ := hax
    cases hclsY with
    | syncOp ph hsync _ _ =>
      rcases hsync with ⟨rfl, h⟩ | ⟨rfl, h⟩
      · exact (hsync_no_acc (c := ⟨ry.val, [pidy.val]⟩) (ph := ph)).1 hay h
      · exact (hsync_no_acc (c := ⟨ry.val, [pidy.val]⟩) (ph := ph)).2 hay h
    | prodWaitSig _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact hsys_at _ _ rfl hay.2.2
    | consWaitSig _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact hsys_at _ _ rfl hay.2.2
    | prodStoreSig _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact hsys_at _ _ rfl hay.2.2
    | consStoreSig _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact hsys_at _ _ rfl hay.2.2
    | prodPutLoad _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact inAddr_ne_sigAddr _ _ _ _ hay.2.1.symm
    | prodPutStore _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact qAddr_ne_sigAddr _ _ _ _ hay.2.1.symm
    | consPutLoad _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact qAddr_ne_sigAddr _ _ _ _ hay.2.1.symm
    | consPutStore _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact outAddr_ne_sigAddr _ _ _ _ hay.2.1.symm
  | consStoreSig itx _ _ _ hactX =>
    subst hactX; simp [K1Act.eventOf, Event.accesses] at hax
    obtain ⟨rfl, rfl, rfl⟩ := hax
    cases hclsY with
    | syncOp ph hsync _ _ =>
      rcases hsync with ⟨rfl, h⟩ | ⟨rfl, h⟩
      · exact (hsync_no_acc (c := ⟨ry.val, [pidy.val]⟩) (ph := ph)).1 hay h
      · exact (hsync_no_acc (c := ⟨ry.val, [pidy.val]⟩) (ph := ph)).2 hay h
    | prodWaitSig _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact hsys_at _ _ rfl hay.2.2
    | consWaitSig _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact hsys_at _ _ rfl hay.2.2
    | prodStoreSig _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact hsys_at _ _ rfl hay.2.2
    | consStoreSig _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact hsys_at _ _ rfl hay.2.2
    | prodPutLoad _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact inAddr_ne_sigAddr _ _ _ _ hay.2.1.symm
    | prodPutStore _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact qAddr_ne_sigAddr _ _ _ _ hay.2.1.symm
    | consPutLoad _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact qAddr_ne_sigAddr _ _ _ _ hay.2.1.symm
    | consPutStore _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact outAddr_ne_sigAddr _ _ _ _ hay.2.1.symm
  | prodPutLoad itx jx _ _ hactX =>
    subst hactX; simp [K1Act.eventOf, Event.accesses] at hax
    obtain ⟨rfl, rfl, rfl⟩ := hax
    cases hclsY with
    | syncOp ph hsync _ _ =>
      rcases hsync with ⟨rfl, h⟩ | ⟨rfl, h⟩
      · exact (hsync_no_acc (c := ⟨ry.val, [pidy.val]⟩) (ph := ph)).1 hay h
      · exact (hsync_no_acc (c := ⟨ry.val, [pidy.val]⟩) (ph := ph)).2 hay h
    | prodPutLoad _ _ _ _ hactY =>
      subst hactY; simp [K1Act.eventOf, Event.accesses] at hay
      obtain ⟨rfl, _, _⟩ := hay; simp [AccessKind.writes] at hwr
    | prodWaitSig _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact inAddr_ne_sigAddr _ _ _ _ hay.2.1
    | consWaitSig _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact inAddr_ne_sigAddr _ _ _ _ hay.2.1
    | prodStoreSig _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact inAddr_ne_sigAddr _ _ _ _ hay.2.1
    | consStoreSig _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact inAddr_ne_sigAddr _ _ _ _ hay.2.1
    | prodPutStore _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact inAddr_ne_qAddr _ _ _ _ hay.2.1
    | consPutLoad _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact inAddr_ne_qAddr _ _ _ _ hay.2.1
    | consPutStore _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact inAddr_ne_outAddr _ _ _ _ hay.2.1
  | consPutStore itx jx hpidx _ hactX =>
    subst hactX; simp [K1Act.eventOf, Event.accesses] at hax
    obtain ⟨rfl, rfl, rfl⟩ := hax
    cases hclsY with
    | syncOp ph hsync _ _ =>
      rcases hsync with ⟨rfl, h⟩ | ⟨rfl, h⟩
      · exact (hsync_no_acc (c := ⟨ry.val, [pidy.val]⟩) (ph := ph)).1 hay h
      · exact (hsync_no_acc (c := ⟨ry.val, [pidy.val]⟩) (ph := ph)).2 hay h
    | consPutStore ity jy hpidy _ hactY =>
      subst hactY; simp [K1Act.eventOf, Event.accesses] at hay
      obtain ⟨hpr, hoff⟩ := outAddr_eq_iff.mp hay.2.1
      have htx : tx.val = ty.val := by omega
      exact hne_actor (by rw [hax_eq, hay_eq, hpr, hpidx, hpidy, htx])
    | prodWaitSig _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact outAddr_ne_sigAddr _ _ _ _ hay.2.1
    | consWaitSig _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact outAddr_ne_sigAddr _ _ _ _ hay.2.1
    | prodStoreSig _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact outAddr_ne_sigAddr _ _ _ _ hay.2.1
    | consStoreSig _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact outAddr_ne_sigAddr _ _ _ _ hay.2.1
    | prodPutLoad _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact inAddr_ne_outAddr _ _ _ _ hay.2.1.symm
    | prodPutStore _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact outAddr_ne_qAddr _ _ _ _ hay.2.1
    | consPutLoad _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact outAddr_ne_qAddr _ _ _ _ hay.2.1
  | prodPutStore itx jx hpidx hnx hactX =>
    subst hactX; simp [K1Act.eventOf, Event.accesses] at hax
    obtain ⟨rfl, rfl, rfl⟩ := hax
    cases hclsY with
    | syncOp ph hsync _ _ =>
      rcases hsync with ⟨rfl, h⟩ | ⟨rfl, h⟩
      · exact (hsync_no_acc (c := ⟨ry.val, [pidy.val]⟩) (ph := ph)).1 hay h
      · exact (hsync_no_acc (c := ⟨ry.val, [pidy.val]⟩) (ph := ph)).2 hay h
    | prodPutStore ity jy hpidy _ hactY =>
      subst hactY; simp [K1Act.eventOf, Event.accesses] at hay
      obtain ⟨hpr, hoff⟩ := qAddr_eq_iff.mp hay.2.1
      have hrx : rx.val = ry.val := by omega
      have htx : tx.val = ty.val := by omega
      exact hne_actor (by rw [hax_eq, hay_eq, hrx, hpidx, hpidy, htx])
    | consPutLoad ity jy hpidy hny hactY =>
      -- `x` is `P(rx, tx)` `putStore (qAddr peer (sl*8 + 4*tx + jx))` at `itx`;
      -- `y` is `C(peer, tx)` `putLoad` at `ity`!
      subst hactY; simp [K1Act.eventOf, Event.accesses] at hay
      obtain ⟨hpr, hoff⟩ := qAddr_eq_iff.mp hay.2.1
      let slot : Fin 2 := ⟨itx.val % 2, by omega⟩
      have hslot_val : slot.val = itx.val % 2 := rfl
      have hsl : ity.val % 2 = slot.val := by omega
      have htx : ty = tx := Fin.ext (by omega)
      have hjx : jy = jx := Fin.ext (by omega)
      subst ty; subst jy
      have hax_p : ax = k1Prod rx.val tx.val := by rw [hax_eq, hpidx]; rfl
      have hay_c : ay = k1Cons ((rx.val + 1) % 2) tx.val := by rw [hay_eq, ← hpr, hpidy]; rfl
      -- Four cases for `(itx, ity)` in `{slot, slot+2} × {slot, slot+2}`:
      have hitx_c : itx.val = slot.val ∨ itx.val = slot.val + 2 := by omega
      have hity_c : ity.val = slot.val ∨ ity.val = slot.val + 2 := by omega
      rcases hitx_c with hix | hix <;> rcases hity_c with hiy | hiy
      · -- `W0 → R0` (`stepIdx = 0`):
        exact hnot_hb (k1_qAddr_step_hb hfresh htyped run rx slot tx jx ⟨0, by omega⟩ i j ex ey
          (hax_p ▸ hi) (hax_p ▸ hex_a) (by simp only [show (0 : Nat) ≠ 1 by decide, ↓reduceIte]; rw [← hax_p, hnx, hix])
          (hay_c ▸ hj) (hay_c ▸ hey_a) (by simp only [show (0 : Nat) ≠ 1 by decide, ↓reduceIte]; rw [← hay_c, hny, hiy]))
      · -- `W0 → R1`: `W0 →(PO on P) W1 →(stepIdx=2) R1`!
        have hpos_p : k1PutStoreIdx tx.val (slot.val + 2) jx.val < k1Pos f (k1Prod rx.val tx.val) := by
          -- `R1` happened ⇒ `C(peer, 0)` passed `14*(slot+2)` ⇒ `P(rx, 0)` passed `14*(slot+2)+14` ⇒ `P(rx, tx)` passed `W1`!
          have hinv := k1MemInv_run hfresh htyped run
          have hwc : k1WaitIdx tx.val (2 * (slot.val + 2) + 1) < k1Pos f (k1Cons ((rx.val + 1) % 2) tx.val) := by
            have h1 := (k1PrefixInv_at_issued pinv (hay_c ▸ hay_s) (hay_c ▸ hj) (hay_c ▸ hey_a)).1
            rw [← hay_c, hny, hiy] at h1; rw [hay_c] at h1
            have ha1 : (2 * (slot.val + 2) + 1 - 1) / 2 = slot.val + 2 := by omega
            have ha2 : (2 * (slot.val + 2) + 1 - 1) % 2 = 0 := by omega
            simp only [k1WaitIdx, k1BumpIdx, k1PutLoadIdx, ha1, ha2, ↓reduceIte] at h1 ⊢
            split_ifs at h1 ⊢ <;> omega
          have hc0 : 14 * (slot.val + 2) + 1 < k1Pos f (k1Cons ((rx.val + 1) % 2) 0) :=
            k1_cta_pre_put_bound run ⟨(rx.val + 1) % 2, by omega⟩ ⟨1, by omega⟩ tx (slot.val + 2) (by omega) hwc
          have hp0 := (hinv.sig_ord rx slot).2.2 (by omega : 14 * (slot.val + 2) < k1Pos f (k1Cons ((rx.val + 1) % 2) 0))
          have hpp : k1BumpIdx tx.val (2 * (slot.val + 2) + 2) < k1Pos f (k1Prod rx.val tx.val) :=
            k1_cta_post_put_bound run rx ⟨0, by omega⟩ tx (slot.val + 2) (by omega)
              (by omega : 14 * (slot.val + 2) + 12 < k1Pos f (k1Prod rx.val 0))
          have ha1 : (2 * (slot.val + 2) + 2 - 1) / 2 = slot.val + 2 := by omega
          have ha2 : (2 * (slot.val + 2) + 2 - 1) % 2 = 1 := by omega
          have hb_eq : k1BumpIdx tx.val (2 * (slot.val + 2) + 2) =
              if tx.val = 0 then 14 * (slot.val + 2) + 11 else 12 * (slot.val + 2) + 10 := by
            simp only [k1BumpIdx, ha1, ha2, show (1 : Nat) ≠ 0 by omega, ↓reduceIte]
          rw [hb_eq] at hpp; simp only [k1PutStoreIdx]
          split_ifs at hpp ⊢ <;> omega
        obtain ⟨iw1, xw1, _, hiw1, hxw1, hcw1⟩ := k1PrefixInv_exists_issued pinv (hax_p ▸ hax_s) hpos_p
        have hlt_w : i < iw1 := (occCount_take_lt_of_issued (hax_p ▸ hi) (hax_p ▸ hex_a) hiw1 hxw1).2 (by
          rw [hcw1, ← hax_p, hnx, hix]; simp [k1PutStoreIdx]; split_ifs <;> omega)
        have hpo_w : HB (k1RawLaunch w) f.history (qAddr ((rx.val + 1) % 2) (slot.val * 8 + 4 * tx.val + jx.val)) i iw1 :=
          k1_po_hb hlt_w (hax_p ▸ hi) hiw1
        have hw1_r1 := k1_qAddr_step_hb hfresh htyped run rx slot tx jx ⟨2, by omega⟩ iw1 j xw1 ey
          hiw1 hxw1 (by simp only [show (2 : Nat) ≠ 0 by decide, show (2 : Nat) ≠ 1 by decide, ↓reduceIte]; exact hcw1)
          (hay_c ▸ hj) (hay_c ▸ hey_a) (by simp only [show (2 : Nat) ≠ 0 by decide, show (2 : Nat) ≠ 1 by decide, ↓reduceIte]; rw [← hay_c, hny, hiy])
        exact hnot_hb (hpo_w.trans hw1_r1)
      · -- `W1` at `i < j` `R0`: IMPOSSIBLE because `R0 <HB W1` gives `j < i`!
        have hr0_w1 := k1_qAddr_step_hb hfresh htyped run rx slot tx jx ⟨1, by omega⟩ j i ey ex
          (hay_c ▸ hj) (hay_c ▸ hey_a) (by simp only [show (1 : Nat) ≠ 0 by decide, ↓reduceIte]; rw [← hay_c, hny, hiy])
          (hax_p ▸ hi) (hax_p ▸ hex_a) (by simp only [show (1 : Nat) ≠ 0 by decide, ↓reduceIte]; rw [← hax_p, hnx, hix])
        have hji : j < i := hr0_w1.lt
        omega
      · -- `W1 → R1` (`stepIdx = 2`):
        exact hnot_hb (k1_qAddr_step_hb hfresh htyped run rx slot tx jx ⟨2, by omega⟩ i j ex ey
          (hax_p ▸ hi) (hax_p ▸ hex_a) (by simp only [show (2 : Nat) ≠ 0 by decide, show (2 : Nat) ≠ 1 by decide, ↓reduceIte]; rw [← hax_p, hnx, hix])
          (hay_c ▸ hj) (hay_c ▸ hey_a) (by simp only [show (2 : Nat) ≠ 0 by decide, show (2 : Nat) ≠ 1 by decide, ↓reduceIte]; rw [← hay_c, hny, hiy]))
    | prodWaitSig _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact qAddr_ne_sigAddr _ _ _ _ hay.2.1
    | consWaitSig _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact qAddr_ne_sigAddr _ _ _ _ hay.2.1
    | prodStoreSig _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact qAddr_ne_sigAddr _ _ _ _ hay.2.1
    | consStoreSig _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact qAddr_ne_sigAddr _ _ _ _ hay.2.1
    | prodPutLoad _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact inAddr_ne_qAddr _ _ _ _ hay.2.1.symm
    | consPutStore _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact outAddr_ne_qAddr _ _ _ _ hay.2.1.symm
  | consPutLoad itx jx hpidx hnx hactX =>
    subst hactX; simp [K1Act.eventOf, Event.accesses] at hax
    obtain ⟨rfl, rfl, rfl⟩ := hax
    cases hclsY with
    | syncOp ph hsync _ _ =>
      rcases hsync with ⟨rfl, h⟩ | ⟨rfl, h⟩
      · exact (hsync_no_acc (c := ⟨ry.val, [pidy.val]⟩) (ph := ph)).1 hay h
      · exact (hsync_no_acc (c := ⟨ry.val, [pidy.val]⟩) (ph := ph)).2 hay h
    | consPutLoad _ _ _ _ hactY =>
      subst hactY; simp [K1Act.eventOf, Event.accesses] at hay
      obtain ⟨rfl, _, _⟩ := hay; simp [AccessKind.writes] at hwr
    | prodPutStore ity jy hpidy hny hactY =>
      -- `x` is `C(rx, tx)` `putLoad (qAddr rx (sl*8 + 4*tx + jx))` at `itx`;
      -- `y` is `P(ry, tx)` `putStore` at `ity`!
      subst hactY; simp [K1Act.eventOf, Event.accesses] at hay
      obtain ⟨hpr, hoff⟩ := qAddr_eq_iff.mp hay.2.1
      let slot : Fin 2 := ⟨itx.val % 2, by omega⟩
      have hslot_val : slot.val = itx.val % 2 := rfl
      have hsl : ity.val % 2 = slot.val := by omega
      have htx : ty = tx := Fin.ext (by omega)
      have hjx : jy = jx := Fin.ext (by omega)
      subst ty; subst jy
      have hax_c : ax = k1Cons ((ry.val + 1) % 2) tx.val := by rw [hax_eq, hpr, hpidx]; rfl
      have hay_p : ay = k1Prod ry.val tx.val := by rw [hay_eq, hpidy]; rfl
      have hitx_c : itx.val = slot.val ∨ itx.val = slot.val + 2 := by omega
      have hity_c : ity.val = slot.val ∨ ity.val = slot.val + 2 := by omega
      rcases hitx_c with hix | hix <;> rcases hity_c with hiy | hiy
      · -- `R0` at `i < j` `W0`: IMPOSSIBLE because `W0 <HB R0` gives `j < i`!
        have hw0_r0 := k1_qAddr_step_hb hfresh htyped run ry slot tx jx ⟨0, by omega⟩ j i ey ex
          (hay_p ▸ hj) (hay_p ▸ hey_a) (by simp only [show (0 : Nat) ≠ 1 by decide, ↓reduceIte]; rw [← hay_p, hny, hiy])
          (hax_c ▸ hi) (hax_c ▸ hex_a) (by simp only [show (0 : Nat) ≠ 1 by decide, ↓reduceIte]; rw [← hax_c, hnx, hix])
        have hji : j < i := hw0_r0.lt; omega
      · -- `R0 → W1` (`stepIdx = 1`):
        have hhb := k1_qAddr_step_hb hfresh htyped run ry slot tx jx ⟨1, by omega⟩ i j ex ey
          (hax_c ▸ hi) (hax_c ▸ hex_a) (by simp only [show (1 : Nat) ≠ 0 by decide, ↓reduceIte]; rw [← hax_c, hnx, hix])
          (hay_p ▸ hj) (hay_p ▸ hey_a) (by simp only [show (1 : Nat) ≠ 0 by decide, ↓reduceIte]; rw [← hay_p, hny, hiy])
        simpa [hpr, hslot_val] using hnot_hb (by simpa [hpr, hslot_val] using hhb)
      · -- `R1` at `i < j` `W0`: IMPOSSIBLE because `W0 <HB R1` (`W0 <PO W1 <HB R1`) gives `j < i`!
        have hinv := k1MemInv_run hfresh htyped run
        have hwc : k1WaitIdx tx.val (2 * (slot.val + 2) + 1) < k1Pos f (k1Cons ((ry.val + 1) % 2) tx.val) := by
          have h1 := (k1PrefixInv_at_issued pinv (hax_c ▸ hax_s) (hax_c ▸ hi) (hax_c ▸ hex_a)).1
          rw [← hax_c, hnx, hix] at h1; rw [hax_c] at h1
          have ha1 : (2 * (slot.val + 2) + 1 - 1) / 2 = slot.val + 2 := by omega
          have ha2 : (2 * (slot.val + 2) + 1 - 1) % 2 = 0 := by omega
          simp only [k1WaitIdx, k1BumpIdx, k1PutLoadIdx, ha1, ha2, ↓reduceIte] at h1 ⊢
          split_ifs at h1 ⊢ <;> omega
        have hc0 : 14 * (slot.val + 2) + 1 < k1Pos f (k1Cons ((ry.val + 1) % 2) 0) :=
          k1_cta_pre_put_bound run ⟨(ry.val + 1) % 2, by omega⟩ ⟨1, by omega⟩ tx (slot.val + 2) (by omega) hwc
        have hp0 := (hinv.sig_ord ry slot).2.2 (by omega : 14 * (slot.val + 2) < k1Pos f (k1Cons ((ry.val + 1) % 2) 0))
        have hpp : k1BumpIdx tx.val (2 * (slot.val + 2) + 2) < k1Pos f (k1Prod ry.val tx.val) :=
          k1_cta_post_put_bound run ry ⟨0, by omega⟩ tx (slot.val + 2) (by omega)
            (by omega : 14 * (slot.val + 2) + 12 < k1Pos f (k1Prod ry.val 0))
        have hpos_w1 : k1PutStoreIdx tx.val (slot.val + 2) jx.val < k1Pos f (k1Prod ry.val tx.val) := by
          have ha1 : (2 * (slot.val + 2) + 2 - 1) / 2 = slot.val + 2 := by omega
          have ha2 : (2 * (slot.val + 2) + 2 - 1) % 2 = 1 := by omega
          have hb_eq : k1BumpIdx tx.val (2 * (slot.val + 2) + 2) =
              if tx.val = 0 then 14 * (slot.val + 2) + 11 else 12 * (slot.val + 2) + 10 := by
            simp only [k1BumpIdx, ha1, ha2, show (1 : Nat) ≠ 0 by omega, ↓reduceIte]
          rw [hb_eq] at hpp; simp only [k1PutStoreIdx]
          split_ifs at hpp ⊢ <;> omega
        obtain ⟨iw1, xw1, _, hiw1, hxw1, hcw1⟩ := k1PrefixInv_exists_issued pinv (hay_p ▸ hay_s) hpos_w1
        have hlt_w : j < iw1 := (occCount_take_lt_of_issued (hay_p ▸ hj) (hay_p ▸ hey_a) hiw1 hxw1).2 (by
          rw [hcw1, ← hay_p, hny, hiy]; simp [k1PutStoreIdx]; split_ifs <;> omega)
        have hw1_r1 := k1_qAddr_step_hb hfresh htyped run ry slot tx jx ⟨2, by omega⟩ iw1 i xw1 ex
          hiw1 hxw1 (by simp only [show (2 : Nat) ≠ 0 by decide, show (2 : Nat) ≠ 1 by decide, ↓reduceIte]; exact hcw1)
          (hax_c ▸ hi) (hax_c ▸ hex_a) (by simp only [show (2 : Nat) ≠ 0 by decide, show (2 : Nat) ≠ 1 by decide, ↓reduceIte]; rw [← hax_c, hnx, hix])
        have hwi : iw1 < i := hw1_r1.lt; omega
      · -- `R1` at `i < j` `W1`: IMPOSSIBLE because `W1 <HB R1` gives `j < i`!
        have hw1_r1 := k1_qAddr_step_hb hfresh htyped run ry slot tx jx ⟨2, by omega⟩ j i ey ex
          (hay_p ▸ hj) (hay_p ▸ hey_a) (by simp only [show (2 : Nat) ≠ 0 by decide, show (2 : Nat) ≠ 1 by decide, ↓reduceIte]; rw [← hay_p, hny, hiy])
          (hax_c ▸ hi) (hax_c ▸ hex_a) (by simp only [show (2 : Nat) ≠ 0 by decide, show (2 : Nat) ≠ 1 by decide, ↓reduceIte]; rw [← hax_c, hnx, hix])
        have hji : j < i := hw1_r1.lt; omega
    | prodWaitSig _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact qAddr_ne_sigAddr _ _ _ _ hay.2.1
    | consWaitSig _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact qAddr_ne_sigAddr _ _ _ _ hay.2.1
    | prodStoreSig _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact qAddr_ne_sigAddr _ _ _ _ hay.2.1
    | consStoreSig _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact qAddr_ne_sigAddr _ _ _ _ hay.2.1
    | prodPutLoad _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact inAddr_ne_qAddr _ _ _ _ hay.2.1.symm
    | consPutStore _ _ _ _ hactY => subst hactY; simp [K1Act.eventOf, Event.accesses] at hay; exact outAddr_ne_qAddr _ _ _ _ hay.2.1.symm

/-- Data-race freedom (`DRF`) on the wrapped launch `k1Launch w` (zero `CountingEdge`s). -/
theorem k1_drf (w : CellWrites) {init : DistState}
    (hfresh : K1FreshSignals init) (htyped : K1TypedInputs init) :
    DRF (k1Launch w) init :=
  wrap_drf (k1Raw_drf w hfresh htyped)

/-- Helper: every action emitted by `k1RawLaunch w` is `AccessibleBy k1Symm a`. -/
private theorem k1Act_accessible (r pid t : Fin 2) {n : Nat} {act : K1Act}
    (hcls : K1ActClass r pid t n act) :
    act.eventOf.AccessibleBy k1Symm (.thread ⟨r.val, [pid.val]⟩ 0 t.val) := by
  intro k p m hmem
  cases hcls with
  | prodWaitSig _ _ _ _ hact =>
    subst hact; simp [K1Act.eventOf, Event.accesses] at hmem; obtain ⟨_, rfl, _⟩ := hmem
    simp [AccessibleAt, Accessible, sigAddr, k1Symm, bufReg]
  | consWaitSig _ _ _ _ hact =>
    subst hact; simp [K1Act.eventOf, Event.accesses] at hmem; obtain ⟨_, rfl, _⟩ := hmem
    simp [AccessibleAt, Accessible, sigAddr, k1Symm, bufReg]
  | prodStoreSig _ _ _ _ hact =>
    subst hact; simp [K1Act.eventOf, Event.accesses] at hmem; obtain ⟨_, rfl, _⟩ := hmem
    simp [AccessibleAt, Accessible, sigAddr, k1Symm, bufReg]
  | consStoreSig _ _ _ _ hact =>
    subst hact; simp [K1Act.eventOf, Event.accesses] at hmem; obtain ⟨_, rfl, _⟩ := hmem
    simp [AccessibleAt, Accessible, sigAddr, k1Symm, bufReg]
  | prodPutLoad _ _ _ _ hact =>
    subst hact; simp [K1Act.eventOf, Event.accesses] at hmem; obtain ⟨_, rfl, _⟩ := hmem
    simp [AccessibleAt, Accessible, inAddr, Agent.rankOf]
  | prodPutStore _ _ _ _ hact =>
    subst hact; simp [K1Act.eventOf, Event.accesses] at hmem; obtain ⟨_, rfl, _⟩ := hmem
    simp [AccessibleAt, Accessible, qAddr, k1Symm, bufReg]
  | consPutLoad _ _ _ _ hact =>
    subst hact; simp [K1Act.eventOf, Event.accesses] at hmem; obtain ⟨_, rfl, _⟩ := hmem
    simp [AccessibleAt, Accessible, qAddr, k1Symm, bufReg]
  | consPutStore _ _ _ _ hact =>
    subst hact; simp [K1Act.eventOf, Event.accesses] at hmem; obtain ⟨_, rfl, _⟩ := hmem
    simp [AccessibleAt, Accessible, outAddr, Agent.rankOf]
  | syncOp ph hsync _ _ =>
    rcases hsync with ⟨rfl, hev⟩ | ⟨rfl, hodd⟩
    · simp [K1Act.eventOf, SyncCut.half, hev, Event.accesses, Bump.accesses, SyncCut.phaseObject] at hmem
    · simp [K1Act.eventOf, SyncCut.half, show ph % 2 ≠ 0 by omega, Event.accesses, SyncCut.phaseObject] at hmem

/-- Helper: `InFlight f.trace p` is always `False` on `k1RawLaunch w` (no `.initiate` events). -/
private theorem k1Raw_not_inFlight {w : CellWrites} {init : DistState} {sched : Schedule}
    {f : Config (Except String Scale.Cursor)}
    (run : Run (k1RawLaunch w) ((k1RawLaunch w).initial init) sched f) (p : Addr) :
    ¬ InFlight f.trace p := by
  have pinv := k1PrefixInv_run (k1Raw_follows_spec w) (k1Raw_segment_error k1Spec w) run
  intro hinf
  unfold InFlight at hinf
  -- `InFlight` requires some `.initiate t` in `f.trace`, which never occurs!
  obtain ⟨tr, hpend, _⟩ := hinf
  have hpos : 0 < f.trace.countP (fun x => decide (x.2 = .initiate tr)) := by
    unfold Transfer.pending at hpend; omega
  obtain ⟨y, hmem, hy_eq⟩ := List.countP_pos_iff.mp hpos
  simp only [decide_eq_true_eq] at hy_eq
  simp only [Machine.trace, List.mem_filterMap] at hmem
  obtain ⟨o, ho, heo⟩ := hmem
  rcases pinv.hist_ok o ho with ⟨_, rfl, _⟩ | ⟨b, x, rfl, hxb, hsome⟩
  · simp [Occurrence.event?] at heo
  · simp only [Occurrence.event?, Option.some.injEq] at heo
    obtain ⟨acts, ha⟩ := Option.isSome_iff_exists.mp hsome
    obtain ⟨idx, hidx⟩ := List.mem_iff_getElem?.mp ho
    obtain ⟨_, _, act, _, hev⟩ := k1PrefixInv_at_issued pinv ha hidx hxb
    exact K1Act.not_initiate act tr (hev.symm.trans ((congrArg Prod.snd heo).trans hy_eq))

/-- Direct fault freedom (`NoFault`) on the raw shared-front-end launch `k1RawLaunch w`. -/
theorem k1Raw_no_fault (w : CellWrites) {init : DistState}
    (hfresh : K1FreshSignals init) (htyped : K1TypedInputs init) :
    ∀ sched f, Run (k1RawLaunch w) ((k1RawLaunch w).initial init) sched f → ¬ Fault (k1RawLaunch w) f := by
  intro sched f run hf
  have pinv := k1PrefixInv_run (k1Raw_follows_spec w) (k1Raw_segment_error k1Spec w) run
  have hinv := k1MemInv_run hfresh htyped run
  rcases hf with ⟨a, cursor, hpc, hnostep, hnotblk⟩ | ⟨o, ho, _⟩
  · have hsome := pinv.only_k1_pc a (by rw [hpc]; simp)
    obtain ⟨acts, ha⟩ := Option.isSome_iff_exists.mp hsome
    have hnep := hinv.no_err_pend a acts ha
    cases cursor with
    | ready pc =>
      rcases pc with err | c
      · exact absurd hpc (hnep.1 err)
      · have hfl : Follows ((k1RawLaunch w).program a) a (.ok c) (acts.drop (k1Pos f a))
            (k1PendExpected init a (k1Pos f a)) := by
          have h2 := hnep.2; rw [hpc] at h2; exact h2
        have hseg : (((k1RawLaunch w).program a).segment (.ok c)).run f.mem = some f.mem ∧
            (((k1RawLaunch w).program a).segment (.ok c)).reads f.mem = ∅ ∧
            (((k1RawLaunch w).program a).segment (.ok c)).writes f.mem = ∅ := by
          generalize acts.drop (k1Pos f a) = rem at hfl
          generalize k1PendExpected init a (k1Pos f a) = pend0 at hfl
          cases hfl with
          | finish hs => exact ⟨(hs f.mem).1, (hs f.mem).2.1, (hs f.mem).2.2.1⟩
          | stepNonLoad _ _ hs _ => exact ⟨(hs f.mem).1, (hs f.mem).2.1, (hs f.mem).2.2.1⟩
          | stepLoad hs _ _ => exact ⟨(hs f.mem).1, (hs f.mem).2.1, (hs f.mem).2.2.1⟩
        exact hnostep ⟨_, step.segment hpc rfl (k1Raw_segment_agent k1Spec w a (.ok c))
          (fun p hp => by simp [hseg.2.1, hseg.2.2] at hp) hseg.1⟩
    | waiting h t k =>
      have h2 := hnep.2; rw [hpc] at h2
      obtain ⟨rfl, hxa, act, rest, hdrop, hmat, _⟩ := h2
      have hact_at : acts[k1Pos f a]? = some act := by
        have h1 := List.getElem?_drop (xs := acts) (i := k1Pos f a) (j := 0)
        rw [Nat.add_zero, hdrop] at h1; exact h1.symm
      obtain ⟨r, pid, t', ha_eq⟩ := k1Acts_decode ha
      have hcls := k1Acts_classify r pid t' (ha_eq ▸ ha) hact_at
      have hacc : h.event.AccessibleBy (k1RawLaunch w).symm h.actor := by
        rw [hxa, K1Act.matches_event hmat, ha_eq]
        exact k1Act_accessible r pid t' hcls
      have havail : ∀ k' p m, (k', p, m) ∈ h.event.accesses → ¬ InFlight f.trace p :=
        fun _ p _ _ => k1Raw_not_inFlight run p
      have hord : ¬ PendingFence f.toMachine h := by
        intro hpf
        rcases hpf with ⟨old, hold, _⟩ | ⟨_, old, hold, _⟩ <;> (rw [pinv.no_pending] at hold; cases hold)
      have howned : ∀ x ∈ [h], x.actor.within a := fun x hx => by
        simp only [List.mem_singleton] at hx; subst hx; rw [hxa]; exact within_self' a
      have hfire_contra : ∀ {mem' p' v'}, Fire (k1RawLaunch w) f.toMachine h mem' p' v' → False :=
        fun hfr => hnostep ⟨_, step.fire hpc howned (.cons hacc havail hord hfr (.nil _))⟩
      have hblk_contra : ∀ {c cmp val m actual}, h.data = .noValue → h.event = .wait c cmp val m →
          f.count? (k1RawLaunch w).initialCount c = some actual → ¬ cmp.holds actual val → False :=
        @fun c cmp val m actual hd he hr hnh => hnotblk ⟨howned, [], h, [], f.toMachine, [], rfl, .nil _,
          ⟨hacc, havail, .inr ⟨c, cmp, val, m, actual, hd, he, hr, hnh⟩⟩⟩
      cases hcls with
      | prodPutLoad _ _ _ _ hact_eq =>
        subst hact_eq; obtain ⟨hev, hd⟩ := hmat
        cases h with | mk a' e' d' =>
          simp only at hxa hev hd; subst hxa hev hd
          exact hfire_contra (Fire.load ..)
      | consPutLoad _ _ _ _ hact_eq =>
        subst hact_eq; obtain ⟨hev, hd⟩ := hmat
        cases h with | mk a' e' d' =>
          simp only at hxa hev hd; subst hxa hev hd
          exact hfire_contra (Fire.load ..)
      | prodPutStore _ _ _ _ hact_eq =>
        subst hact_eq; obtain ⟨cell, _, hev, hd⟩ := hmat
        cases h with | mk a' e' d' =>
          simp only at hxa hev hd; subst hxa hev hd
          exact hfire_contra (Fire.store ..)
      | consPutStore _ _ _ _ hact_eq =>
        subst hact_eq; obtain ⟨cell, _, hev, hd⟩ := hmat
        cases h with | mk a' e' d' =>
          simp only at hxa hev hd; subst hxa hev hd
          exact hfire_contra (Fire.store ..)
      | prodStoreSig _ _ _ _ hact_eq =>
        subst hact_eq; obtain ⟨hev, hd⟩ := hmat
        cases h with | mk a' e' d' =>
          simp only at hxa hev hd; subst hxa hev hd
          exact hfire_contra (Fire.store ..)
      | consStoreSig _ _ _ _ hact_eq =>
        subst hact_eq; obtain ⟨hev, hd⟩ := hmat
        cases h with | mk a' e' d' =>
          simp only at hxa hev hd; subst hxa hev hd
          exact hfire_contra (Fire.store ..)
      | prodWaitSig iter _ _ _ hact_eq =>
        subst hact_eq; obtain ⟨hev, hd⟩ := hmat
        let slot : Fin 2 := ⟨iter.val % 2, by omega⟩
        have hsv := hinv.sig_val r slot
        have hcnt : f.count? (k1RawLaunch w).initialCount (.word (sigAddr ((r.val + 1) % 2) slot.val)) =
            some (k1SigExpected (k1Pos f (k1Prod r.val 0)) (k1Pos f (k1Cons ((r.val + 1) % 2) 0)) slot.val) := by
          simp [Machine.count?, hsv]
        by_cases heq : k1SigExpected (k1Pos f (k1Prod r.val 0)) (k1Pos f (k1Cons ((r.val + 1) % 2) 0)) slot.val = iter.val / 2 * 2
        · cases h with | mk a' e' d' =>
            simp only at hxa hev hd; subst hxa hev hd
            exact hfire_contra (Fire.wait _ _ _ _ _ _ hcnt heq)
        · exact hblk_contra hd hev hcnt heq
      | consWaitSig iter _ _ _ hact_eq =>
        subst hact_eq; obtain ⟨hev, hd⟩ := hmat
        let r_p : Fin 2 := ⟨(r.val + 1) % 2, by omega⟩
        have hrp_val : r_p.val = (r.val + 1) % 2 := rfl
        let slot : Fin 2 := ⟨iter.val % 2, by omega⟩
        have hr_peer : (r_p.val + 1) % 2 = r.val := by omega
        have hsv := hinv.sig_val r_p slot; simp only [hr_peer] at hsv
        have hcnt : f.count? (k1RawLaunch w).initialCount (.word (sigAddr r.val slot.val)) =
            some (k1SigExpected (k1Pos f (k1Prod r_p.val 0)) (k1Pos f (k1Cons r.val 0)) slot.val) := by
          simp [Machine.count?, hsv]
        by_cases heq : k1SigExpected (k1Pos f (k1Prod r_p.val 0)) (k1Pos f (k1Cons r.val 0)) slot.val = iter.val / 2 * 2 + 1
        · cases h with | mk a' e' d' =>
            simp only at hxa hev hd; subst hxa hev hd
            exact hfire_contra (Fire.wait _ _ _ _ _ _ hcnt heq)
        · exact hblk_contra hd hev hcnt heq
      | syncOp ph hsync _ _ =>
        rcases hsync with ⟨rfl, hev_ph⟩ | ⟨rfl, hodd_ph⟩
        · obtain ⟨hev, hd⟩ := hmat
          have hev' : h.event = .bump ⟨SyncCut.phaseObject ⟨r.val, [pid.val]⟩ 2, .add, 1, .atomic .cta .release⟩ := by
            rw [hev]; simp [SyncCut.half, hev_ph]
          cases h with | mk a' e' d' =>
            simp only at hxa hev' hd; subst hxa hev' hd
            exact hfire_contra (Fire.bump _ _ (Counter.value (k1RawLaunch w).initialCount f.trace (SyncCut.phaseObject ⟨r.val, [pid.val]⟩ 2)) (fun _ => rfl))
        · obtain ⟨hev, hd⟩ := hmat
          have hne : ph % 2 ≠ 0 := by omega
          have hev' : h.event = .wait (SyncCut.phaseObject ⟨r.val, [pid.val]⟩ 2) .ge ((ph / 2 + 1) * 2) (.atomic .cta .acquire) := by
            rw [hev]; simp [SyncCut.half, hne]
          set actual := Counter.value (k1RawLaunch w).initialCount f.trace (SyncCut.phaseObject ⟨r.val, [pid.val]⟩ 2)
          have hcnt : f.count? (k1RawLaunch w).initialCount (SyncCut.phaseObject ⟨r.val, [pid.val]⟩ 2) = some actual := rfl
          by_cases hge : actual ≥ (ph / 2 + 1) * 2
          · cases h with | mk a' e' d' =>
              simp only at hxa hev' hd; subst hxa hev' hd
              exact hfire_contra (Fire.wait _ _ _ _ _ actual hcnt hge)
          · exact hblk_contra hd hev' hcnt hge
  · rw [pinv.no_pending] at ho; cases ho

/-- Fault freedom (`NoFault`) on the wrapped launch `k1Launch w`. -/
theorem k1_no_fault (w : CellWrites) {init : DistState}
    (hfresh : K1FreshSignals init) (htyped : K1TypedInputs init) :
    ∀ sched f, Run (k1Launch w) ((k1Launch w).initial init) sched f → ¬ Fault (k1Launch w) f :=
  wrap_not_fault (k1Raw_no_fault w hfresh htyped)

/-- Direct functional & final-signal postcondition on every completed run of `k1RawLaunch w`. -/
theorem k1Raw_post (w : CellWrites) {init : DistState}
    (hfresh : K1FreshSignals init) (htyped : K1TypedInputs init) :
    ∀ sched f, Run (k1RawLaunch w) ((k1RawLaunch w).initial init) sched f → Complete f →
      K1Result init f.mem ∧ K1FinalSignals f.mem := by
  intro sched f run hcomp
  have hinv := k1MemInv_run hfresh htyped run
  have hpos_c0 : ∀ r' : Fin 2, k1Pos f (k1Cons r'.val 0) = 56 := by
    intro r'
    have ha : k1Acts (k1Cons r'.val 0) = some (k1Cons0Acts k1Sm k1Wm r'.val) := by
      simp [k1Acts, k1ActsOf, k1Cons, k1ConsCta, r'.isLt]
    have h2 := (hinv.no_err_pend _ _ ha).2
    rw [hcomp.1] at h2; simpa [k1Cons0Acts, k1Cons0IterActs, k1ConsPutActs] using h2
  have hpos_c1 : ∀ r' : Fin 2, k1Pos f (k1Cons r'.val 1) = 48 := by
    intro r'
    have ha : k1Acts (k1Cons r'.val 1) = some (k1Cons1Acts r'.val) := by
      simp [k1Acts, k1ActsOf, k1Cons, k1ConsCta, r'.isLt]
    have h2 := (hinv.no_err_pend _ _ ha).2
    rw [hcomp.1] at h2; simpa [k1Cons1Acts, k1Cons1IterActs, k1ConsPutActs] using h2
  constructor
  · intro r off hoff
    let iter : Fin 4 := ⟨off / 8, by omega⟩
    let t : Fin 2 := ⟨(off % 8) / 4, by omega⟩
    let j : Fin 4 := ⟨off % 4, by omega⟩
    have hiter_v : iter.val = off / 8 := rfl
    have ht_v : t.val = (off % 8) / 4 := rfl
    have hj_v : j.val = off % 4 := rfl
    have hoff_eq : iter.val * 8 + 4 * t.val + j.val = off := by omega
    have hlt : k1PutStoreIdx t.val iter.val j.val < k1Pos f (k1Cons ((r.val + 1) % 2) t.val) := by
      have hc : t.val = 0 ∨ t.val = 1 := by omega
      rcases hc with ht | ht
      · rw [ht, hpos_c0 ⟨(r.val + 1) % 2, by omega⟩]; simp [k1PutStoreIdx]; omega
      · rw [ht, hpos_c1 ⟨(r.val + 1) % 2, by omega⟩]; simp [k1PutStoreIdx]; omega
    simpa [hoff_eq] using hinv.out_val r t iter j hlt
  · intro r' s
    let r : Fin 2 := ⟨(r'.val + 1) % 2, by omega⟩
    have hr_v : r.val = (r'.val + 1) % 2 := rfl
    have hr_peer : (r.val + 1) % 2 = r'.val := by omega
    have hsv := hinv.sig_val r s
    simp only [hr_peer, hpos_c0 r'] at hsv
    rw [hsv]; apply congrArg (fun x : Nat => MemCell.of .nat x)
    unfold k1SigExpected; split_ifs <;> omega

/-- Functional & final-signal postcondition on every completed run of `k1Launch w`. -/
theorem k1_post (w : CellWrites) {init : DistState}
    (hfresh : K1FreshSignals init) (htyped : K1TypedInputs init) :
    ∀ sched f, Run (k1Launch w) ((k1Launch w).initial init) sched f → Complete f →
      K1Result init f.mem ∧ K1FinalSignals f.mem := by
  intro sched f run hcomp
  obtain ⟨f', run', hR⟩ := wrap_run_sim (wrap_initial_rel (k1RawLaunch w) init) run
  rw [congrArg Machine.mem hR.1]
  exact k1Raw_post w hfresh htyped sched f' run' (wrap_complete hR hcomp)

/-! ## 5. Deadlock-Freedom, `Completes`, `ImplementsAll`, and Concrete 64-Input Witness -/

/-- The 8 active thread actors of the reduced 2-rank × 2-CTA × 2-thread K1 launch. -/
private def k1AllActors : List Agent :=
  [k1Prod 0 0, k1Prod 0 1, k1Prod 1 0, k1Prod 1 1,
   k1Cons 0 0, k1Cons 0 1, k1Cons 1 0, k1Cons 1 1]

private theorem k1AllActors_mem_iff (a : Agent) :
    a ∈ k1AllActors ↔ (k1Acts a).isSome := by
  constructor
  · intro h
    simp only [k1AllActors, List.mem_cons, List.not_mem_nil, or_false] at h
    rcases h with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
      simp [k1Acts, k1ActsOf, k1Prod, k1Cons, k1ProdCta, k1ConsCta]
  · intro h
    obtain ⟨acts, ha⟩ := Option.isSome_iff_exists.mp h
    obtain ⟨r, pid, t, rfl⟩ := k1Acts_decode ha
    rcases r with ⟨rv, hrv⟩; rcases pid with ⟨pv, hpv⟩; rcases t with ⟨tv, htv⟩
    interval_cases rv <;> interval_cases pv <;> interval_cases tv <;>
      simp [k1AllActors, k1Prod, k1Cons, k1ProdCta, k1ConsCta]

private def k1ActsLen (a : Agent) : Nat :=
  match k1Acts a with
  | some acts => acts.length
  | none => 0

private def k1ActorRem (f : Config (Except String Scale.Cursor)) (a : Agent) : Nat :=
  match f.pc a with
  | none => 0
  | some (.ready _) => 2 * (k1ActsLen a - k1Pos f a) + 1
  | some (.waiting _ _ _) => 2 * (k1ActsLen a - k1Pos f a)

private def k1TotalRem (f : Config (Except String Scale.Cursor)) : Nat :=
  (k1AllActors.map (k1ActorRem f)).sum

private theorem k1_sum_lt_of_pointwise {α : Type} {l : List α} {f g : α → Nat}
    (hle : ∀ x ∈ l, f x ≤ g x) (hlt : ∃ x ∈ l, f x < g x) :
    (l.map f).sum < (l.map g).sum := by
  induction l with
  | nil => obtain ⟨_, h, _⟩ := hlt; cases h
  | cons hd tl ih =>
    simp only [List.map_cons, List.sum_cons]
    have hhd : f hd ≤ g hd := hle hd (List.mem_cons_self ..)
    have htl : ∀ x ∈ tl, f x ≤ g x := fun x hx => hle x (List.mem_cons_of_mem _ hx)
    have hsum_le : ∀ (m : List α), (∀ x ∈ m, f x ≤ g x) → (m.map f).sum ≤ (m.map g).sum := by
      intro m hm
      induction m with
      | nil => simp
      | cons a as iha =>
        simp only [List.map_cons, List.sum_cons]
        have := hm a (List.mem_cons_self ..)
        have := iha (fun x hx => hm x (List.mem_cons_of_mem _ hx))
        omega
    obtain ⟨x, hx, hxf⟩ := hlt
    rcases List.mem_cons.mp hx with rfl | hx'
    · have := hsum_le tl htl; omega
    · have := ih htl ⟨x, hx', hxf⟩; omega

/-- Helper: every `.agent a` step of `k1RawLaunch w` strictly decreases `k1TotalRem`. -/
private theorem k1TotalRem_step_lt {w : CellWrites} {init : DistState}
    {sched : Schedule} {s u : Config (Except String Scale.Cursor)} {a : Agent}
    (run : Run (k1RawLaunch w) ((k1RawLaunch w).initial init) sched s)
    (inv : K1MemInv w init s)
    (st : step (k1RawLaunch w) s (.agent a) u) :
    k1TotalRem u < k1TotalRem s := by
  have pinv := k1PrefixInv_run (k1Raw_follows_spec w) (k1Raw_segment_error k1Spec w) run
  have hmem_a : a ∈ k1AllActors := by
    rw [k1AllActors_mem_iff]
    cases st with
    | segment atPC => exact pinv.only_k1_pc a (by rw [atPC]; simp)
    | fire atPC => exact pinv.only_k1_pc a (by rw [atPC]; simp)
  obtain ⟨acts, ha⟩ := Option.isSome_iff_exists.mp ((k1AllActors_mem_iff a).mp hmem_a)
  have hlen_a : k1ActsLen a = acts.length := by simp [k1ActsLen, ha]
  have hpos_le : k1Pos s a ≤ acts.length := (k1PrefixInv_pos_eq pinv ha).1
  cases st with
  | @segment _ pc seg mem atPC _ _ _ _ =>
    have hrem_other : ∀ b, b ≠ a →
        k1ActorRem ⟨⟨mem, s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)], s.pending⟩,
          Function.update s.pc a (((k1RawLaunch w).program a).next pc s.mem).cursor⟩ b = k1ActorRem s b := by
      intro b hne
      simp only [k1ActorRem, k1Pos_mk_segment, Function.update_of_ne hne]
    have hrem_lt :
        k1ActorRem ⟨⟨mem, s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)], s.pending⟩,
          Function.update s.pc a (((k1RawLaunch w).program a).next pc s.mem).cursor⟩ a < k1ActorRem s a := by
      simp only [k1ActorRem, k1Pos_mk_segment, atPC, Function.update_self, hlen_a]
      cases ((k1RawLaunch w).program a).next pc s.mem <;> simp [Next.cursor]
    exact k1_sum_lt_of_pointwise
      (fun b _ => by
        by_cases h : b = a
        · subst h; exact Nat.le_of_lt hrem_lt
        · rw [hrem_other b h])
      ⟨a, hmem_a, hrem_lt⟩
  | @fire _ h t k final vs atPC _ hevs =>
    have h2 := (inv.no_err_pend a acts ha).2; rw [atPC] at h2
    obtain ⟨rfl, hxa, act, rest, hdrop, hmat, _⟩ := h2
    have hni : ∀ tr, h.event ≠ .initiate tr := fun tr heq =>
      K1Act.not_initiate act tr ((K1Act.matches_event hmat).symm.trans heq)
    obtain ⟨v, mem', _, _, _, hfin, rfl⟩ := k1_fire_single_noInit pinv.no_pending hni hevs
    subst hfin
    have hlt_len : k1Pos s a < acts.length := by
      have := congrArg List.length hdrop
      simp only [List.length_drop, List.length_cons] at this; omega
    have hrem_other : ∀ b, b ≠ a →
        k1ActorRem ⟨⟨mem', s.history ++ [.issued a h], []⟩,
          Function.update s.pc a (some (.ready (k [v])))⟩ b = k1ActorRem s b := by
      intro b hne
      simp only [k1ActorRem, k1Pos_mk_fire hxa, hne, ↓reduceIte, Nat.add_zero, Function.update_of_ne hne]
    have hrem_lt :
        k1ActorRem ⟨⟨mem', s.history ++ [.issued a h], []⟩,
          Function.update s.pc a (some (.ready (k [v])))⟩ a < k1ActorRem s a := by
      simp only [k1ActorRem, k1Pos_mk_fire hxa, ↓reduceIte, atPC, Function.update_self, hlen_a]
      omega
    exact k1_sum_lt_of_pointwise
      (fun b _ => by
        by_cases h : b = a
        · subst h; exact Nat.le_of_lt hrem_lt
        · rw [hrem_other b h])
      ⟨a, hmem_a, hrem_lt⟩

/-- Helper: `Counter.value` on CTA phase object equals the sum of both threads' arrivals! -/
private theorem k1_phase_counter_eq_arrivals {w : CellWrites} {init : DistState}
    {sched : Schedule} {f : Config (Except String Scale.Cursor)}
    (run : Run (k1RawLaunch w) ((k1RawLaunch w).initial init) sched f)
    (r pid : Fin 2) :
    let cta : Cta := ⟨r.val, [pid.val]⟩
    let phi := SyncCut.phaseObject cta 2
    Counter.value (k1RawLaunch w).initialCount f.trace phi =
      Trace.arrivals f.trace (.thread cta 0 0) phi + Trace.arrivals f.trace (.thread cta 0 1) phi := by
  intro cta phi
  have hdisc := k1Raw_rosters_param k1Spec w k1Sm k1Wm (k1Raw_follows_spec w) init sched f run
  have hros : (k1RawLaunch w).roster phi = some [.thread cta 0 0, .thread cta 0 1] := by
    simpa [k1RawLaunch, k1RawLaunchOf, Unroll.threadLaunchWith, k1Env] using
      k1Roster_phase r.val pid.val r.isLt pid.isLt
  have hinit0 : (k1RawLaunch w).initialCount phi = 0 := rfl
  -- Every entry in `f.trace` whose `bump?.counter = phi` has `op = .add`, `amount = 1`, and actor in `{t0, t1}`:
  have hbumps : ∀ y ∈ f.trace, ∀ b, y.2.bump? = some b → b.counter = phi →
      b.op = .add ∧ b.amount = 1 ∧ (y.1 = .thread cta 0 0 ∨ y.1 = .thread cta 0 1) := by
    intro y hy b hb hbc
    obtain ⟨p1, p2, hsp⟩ := List.append_of_mem hy
    have h1 := (hdisc p1 y p2 hsp phi trivial).1 b hb hbc
    obtain ⟨ms, _, hr', _, _, hmem, hbeq, _⟩ := h1
    rw [hros] at hr'; cases hr'
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem
    exact ⟨by rw [hbeq], by rw [hbeq], hmem⟩
  have hne01 : Agent.thread cta 0 0 ≠ Agent.thread cta 0 1 := by intro h; cases h
  -- General foldl lemma over any trace `tr` satisfying `hbumps`:
  have hgo : ∀ (tr : Trace),
      (∀ y ∈ tr, ∀ b, y.2.bump? = some b → b.counter = phi →
        b.op = .add ∧ b.amount = 1 ∧ (y.1 = .thread cta 0 0 ∨ y.1 = .thread cta 0 1)) →
      Counter.value (k1RawLaunch w).initialCount tr phi =
        Trace.arrivals tr (.thread cta 0 0) phi + Trace.arrivals tr (.thread cta 0 1) phi := by
    intro tr
    induction tr using List.reverseRecOn with
    | nil => intro _; simp [Counter.value, Trace.arrivals, hinit0]
    | append_singleton xs y ih =>
      intro hok
      have hxs : ∀ z ∈ xs, ∀ b, z.2.bump? = some b → b.counter = phi →
          b.op = .add ∧ b.amount = 1 ∧ (z.1 = .thread cta 0 0 ∨ z.1 = .thread cta 0 1) :=
        fun z hz => hok z (List.mem_append_left _ hz)
      have hih := ih hxs
      simp only [Counter.value, List.foldl_append, List.foldl_cons, List.foldl_nil] at hih ⊢
      simp only [Trace.arrivals, List.countP_append, List.countP_cons, List.countP_nil] at hih ⊢
      rw [hih]
      cases hb : y.2.bump? with
      | none => simp
      | some b =>
        dsimp only
        by_cases hbc : b.counter = phi
        · obtain ⟨hop, hamt, hmem⟩ := hok y (by simp) b hb hbc
          simp only [hbc, ↓reduceIte, hop, hamt, SignalOp.apply, Option.map_some]
          rcases hmem with h0 | h1
          · simp only [h0, hne01, false_and, true_and, decide_true, decide_false, Bool.false_eq_true, ↓reduceIte]; omega
          · simp only [h1, Ne.symm hne01, false_and, true_and, decide_true, decide_false, Bool.false_eq_true, ↓reduceIte]; omega
        · simp only [hbc, ↓reduceIte, Option.map_some, Option.some.injEq, and_false, decide_false, Bool.false_eq_true]; omega
  exact hgo f.trace hbumps

/-- Progress / deadlock-freedom step: every non-`Complete` reachable configuration of
`k1RawLaunch w` admits at least one enabled `.agent a` step! -/
private theorem k1Raw_progress_step {w : CellWrites} {init : DistState}
    (hfresh : K1FreshSignals init) (htyped : K1TypedInputs init)
    {sched : Schedule} {f : Config (Except String Scale.Cursor)}
    (run : Run (k1RawLaunch w) ((k1RawLaunch w).initial init) sched f)
    (hnot : ¬ Complete f) :
    ∃ a u, step (k1RawLaunch w) f (.agent a) u := by
  have pinv := k1PrefixInv_run (k1Raw_follows_spec w) (k1Raw_segment_error k1Spec w) run
  have hinv := k1MemInv_run hfresh htyped run
  have hnf := k1Raw_no_fault w hfresh htyped sched f run
  by_contra hnostep
  push Not at hnostep
  -- First, some actor `a0 ∈ k1AllActors` has `f.pc a0 ≠ none`!
  have hex_active : ∃ a ∈ k1AllActors, f.pc a ≠ none := by
    by_contra hall
    push Not at hall
    apply hnot
    refine ⟨fun a => ?_, fun o ho => by rw [pinv.no_pending] at ho; cases ho⟩
    by_cases hmem : a ∈ k1AllActors
    · exact hall a hmem
    · by_contra hne
      exact hmem ((k1AllActors_mem_iff a).mpr (pinv.only_k1_pc a (Option.isSome_iff_ne_none.mpr hne)))
  -- For EVERY actor `a ∈ k1AllActors` with `f.pc a ≠ none`, `¬ Fault` + `hnostep` forces it to be
  -- blocked at either `waitSig` (with `k1SigExpected ≠ expected`) OR `syncWait` (with `Counter.value < m * 2`)!
  have hblocked : ∀ (r pid t : Fin 2),
      let a := Agent.thread ⟨r.val, [pid.val]⟩ 0 t.val
      f.pc a ≠ none →
      (∃ (m : Nat), 1 ≤ m ∧ m ≤ 8 ∧ k1Pos f a = k1WaitIdx t.val m ∧
        Counter.value (k1RawLaunch w).initialCount f.trace (SyncCut.phaseObject ⟨r.val, [pid.val]⟩ 2) < m * 2) ∨
      (t.val = 0 ∧ ∃ (iter : Fin 4), k1Pos f a = 14 * iter.val ∧
        ((pid.val = 0 ∧ k1SigExpected (k1Pos f (k1Prod r.val 0)) (k1Pos f (k1Cons ((r.val + 1) % 2) 0)) (iter.val % 2) ≠ iter.val / 2 * 2) ∨
         (pid.val = 1 ∧ k1SigExpected (k1Pos f (k1Prod ((r.val + 1) % 2) 0)) (k1Pos f (k1Cons r.val 0)) (iter.val % 2) ≠ iter.val / 2 * 2 + 1))) := by
    intro r pid t a hne
    have hmem : a ∈ k1AllActors := by
      rcases r with ⟨rv, hrv⟩; rcases pid with ⟨pv, hpv⟩; rcases t with ⟨tv, htv⟩
      interval_cases rv <;> interval_cases pv <;> interval_cases tv <;>
        simp [a, k1AllActors, k1Prod, k1Cons, k1ProdCta, k1ConsCta]
    obtain ⟨acts, ha⟩ := Option.isSome_iff_exists.mp ((k1AllActors_mem_iff a).mp hmem)
    obtain ⟨cursor, hpc⟩ := Option.ne_none_iff_exists'.mp hne
    cases cursor with
    | ready _ => exact absurd (.inl ⟨a, .ready _, hpc, fun ⟨u, hu⟩ => hnostep a u hu, trivial⟩) hnf
    | waiting h t' k =>
      have h2 := (hinv.no_err_pend a acts ha).2; rw [hpc] at h2
      obtain ⟨rfl, hxa, act, rest, hdrop, hmat, _⟩ := h2
      have hact_at : acts[k1Pos f a]? = some act := by
        have h1 := List.getElem?_drop (xs := acts) (i := k1Pos f a) (j := 0)
        rw [Nat.add_zero, hdrop] at h1; exact h1.symm
      have hcls := k1Acts_classify r pid t ha hact_at
      have hblk : BlockedGroup (k1RawLaunch w) a f.toMachine [h] := by
        by_contra hnb
        exact hnf (.inl ⟨a, .waiting h [] k, hpc, fun ⟨u, hu⟩ => hnostep a u hu, fun ⟨_, hb⟩ => hnb hb⟩)
      obtain ⟨pre, x, post, mid, vs, hsp, hfg, _, _, hpf_or_wt⟩ := hblk
      have hpre_nil : pre = [] ∧ x = h ∧ post = [] := by
        cases pre with
        | nil => simp only [List.nil_append, List.cons.injEq] at hsp; exact ⟨rfl, hsp.1.symm, hsp.2.symm⟩
        | cons _ pre' => cases pre' <;> simp at hsp
      obtain ⟨rfl, rfl, rfl⟩ := hpre_nil
      cases hfg
      rcases hpf_or_wt with hpf | ⟨c, cmp, val, m, actual, _, hev_w, hcnt, hnh⟩
      · rcases hpf with ⟨old, hold, _⟩ | ⟨_, old, hold, _⟩ <;> (rw [pinv.no_pending] at hold; cases hold)
      · rw [K1Act.matches_event hmat] at hev_w
        cases hcls with
        | prodPutLoad _ _ _ _ hact_eq => subst hact_eq; cases hev_w
        | consPutLoad _ _ _ _ hact_eq => subst hact_eq; cases hev_w
        | prodPutStore _ _ _ _ hact_eq => subst hact_eq; cases hev_w
        | consPutStore _ _ _ _ hact_eq => subst hact_eq; cases hev_w
        | prodStoreSig _ _ _ _ hact_eq => subst hact_eq; cases hev_w
        | consStoreSig _ _ _ _ hact_eq => subst hact_eq; cases hev_w
        | prodWaitSig iter hpid ht0 hn_eq hact_eq =>
          subst hact_eq; cases hev_w
          let slot : Fin 2 := ⟨iter.val % 2, by omega⟩
          have hslot_v : slot.val = iter.val % 2 := rfl
          have hsv := hinv.sig_val r slot; dsimp only at hsv
          simp only [Machine.count?, ← hslot_v, hsv, k1_readAs_nat_of_nat, Option.some.injEq] at hcnt
          subst hcnt
          exact .inr ⟨ht0, iter, hn_eq, .inl ⟨hpid, hnh⟩⟩
        | consWaitSig iter hpid ht0 hn_eq hact_eq =>
          subst hact_eq; cases hev_w
          let r_p : Fin 2 := ⟨(r.val + 1) % 2, by omega⟩
          have hrp_v : r_p.val = (r.val + 1) % 2 := rfl
          let slot : Fin 2 := ⟨iter.val % 2, by omega⟩
          have hslot_v : slot.val = iter.val % 2 := rfl
          have hr_peer : (r_p.val + 1) % 2 = r.val := by omega
          have hsv := hinv.sig_val r_p slot; dsimp only at hsv; simp only [hr_peer] at hsv
          simp only [Machine.count?, ← hslot_v, hsv, k1_readAs_nat_of_nat, Option.some.injEq] at hcnt
          subst hcnt
          exact .inr ⟨ht0, iter, hn_eq, .inr ⟨hpid, hnh⟩⟩
        | syncOp ph hsync hrem0 hrem1 =>
          rcases hsync with ⟨rfl, hev_ph⟩ | ⟨rfl, hodd_ph⟩
          · simp [K1Act.eventOf, SyncCut.half, hev_ph] at hev_w
          · have hne_ph : ph % 2 ≠ 0 := by omega
            simp only [K1Act.eventOf, SyncCut.half, hne_ph, ↓reduceIte, Event.wait.injEq] at hev_w
            obtain ⟨rfl, rfl, rfl, _⟩ := hev_w
            have hact_eq : actual = Counter.value (k1RawLaunch w).initialCount f.trace (SyncCut.phaseObject ⟨r.val, [pid.val]⟩ 2) := by
              simp only [Machine.count?, SyncCut.phaseObject, Option.some.injEq] at hcnt; exact hcnt.symm
            subst hact_eq
            -- Identify the round `m ∈ 1..8` from `k1Pos f a`:
            have hlt_len : k1Pos f a < acts.length := (List.getElem?_eq_some_iff.mp hact_at).1
            have hex_m : ∃ m, 1 ≤ m ∧ m ≤ 8 ∧ k1Pos f a = k1WaitIdx t.val m ∧ ph / 2 + 1 = m := by
              -- Match `acts[k1Pos f a]? = some (.syncWait _ ph)` against `k1Acts_bump_wait_at`!
              have hrem_wait : (t.val = 0 → k1Pos f a % 14 = 2 ∨ k1Pos f a % 14 = 12) ∧
                  (t.val = 1 → k1Pos f a % 12 = 1 ∨ k1Pos f a % 12 = 11) := by
                constructor
                · intro ht0
                  have h1 := hrem0 ht0
                  have hpv : pid.val = 0 ∨ pid.val = 1 := by omega
                  have h56 : k1Pos f a < 56 := by
                    rcases hpv with hp | hp <;>
                      (simp [a, k1Acts, k1ActsOf, hp, ht0, r.isLt] at ha; subst ha;
                       simpa [k1Prod0Acts, k1Prod0IterActs, k1ProdPutActs, k1Cons0Acts, k1Cons0IterActs, k1ConsPutActs] using hlt_len)
                  have hlk := k1Acts_spec_lookup r pid t (k1Pos f a)
                  rcases hpv with hp | hp <;>
                    (simp only [a, k1Acts, k1ActsOf, hp, ht0, r.isLt, ↓reduceIte, Option.some.injEq] at ha; subst ha;
                     simp only [hp, ht0] at hlk;
                     have hsp := Option.some.inj (hact_at.symm.trans (hlk h56));
                     rcases h1 with h | h | h | h <;> (simp [h] at hsp; try cases hsp; omega))
                · intro ht1
                  have h1 := hrem1 ht1
                  have hpv : pid.val = 0 ∨ pid.val = 1 := by omega
                  have h48 : k1Pos f a < 48 := by
                    rcases hpv with hp | hp <;>
                      (simp [a, k1Acts, k1ActsOf, hp, ht1, r.isLt] at ha; subst ha;
                       simpa [k1Prod1Acts, k1Prod1IterActs, k1ProdPutActs, k1Cons1Acts, k1Cons1IterActs, k1ConsPutActs] using hlt_len)
                  have hlk := k1Acts_spec_lookup r pid t (k1Pos f a)
                  rcases hpv with hp | hp <;>
                    (simp only [a, k1Acts, k1ActsOf, hp, ht1, r.isLt, ↓reduceIte, Option.some.injEq] at ha; subst ha;
                     simp only [hp, ht1] at hlk;
                     have hsp := Option.some.inj (hact_at.symm.trans (hlk h48));
                     rcases h1 with h | h | h | h <;> (simp [h] at hsp; try cases hsp; omega))
              by_cases ht0 : t.val = 0
              · have hpv : pid.val = 0 ∨ pid.val = 1 := by omega
                have h56 : k1Pos f a < 56 := by
                  rcases hpv with hp | hp <;>
                    (simp [a, k1Acts, k1ActsOf, hp, ht0, r.isLt] at ha; subst ha;
                     simpa [k1Prod0Acts, k1Prod0IterActs, k1ProdPutActs, k1Cons0Acts, k1Cons0IterActs, k1ConsPutActs] using hlt_len)
                rcases hrem_wait.1 ht0 with h2' | h12'
                · refine ⟨2 * (k1Pos f a / 14) + 1, by omega, by omega, ?_, ?_⟩
                  · have ha1 : (2 * (k1Pos f a / 14) + 1 - 1) / 2 = k1Pos f a / 14 := by omega
                    have ha2 : (2 * (k1Pos f a / 14) + 1 - 1) % 2 = 0 := by omega
                    simp only [k1WaitIdx, k1BumpIdx, ht0, ha1, ha2, ↓reduceIte]; omega
                  · obtain ⟨acts', ha', _, hW, _⟩ := k1Acts_bump_wait_at k1Sm k1Wm r pid t (2 * (k1Pos f a / 14) + 1) (by omega) (by omega)
                    change k1Acts a = some acts' at ha'; rw [ha] at ha'; cases ha'
                    have hwi : k1WaitIdx t.val (2 * (k1Pos f a / 14) + 1) = k1Pos f a := by
                      have ha1 : (2 * (k1Pos f a / 14) + 1 - 1) / 2 = k1Pos f a / 14 := by omega
                      have ha2 : (2 * (k1Pos f a / 14) + 1 - 1) % 2 = 0 := by omega
                      simp only [k1WaitIdx, k1BumpIdx, ht0, ha1, ha2, ↓reduceIte]; omega
                    rw [hwi, hact_at] at hW; cases hW; omega
                · refine ⟨2 * (k1Pos f a / 14) + 2, by omega, by omega, ?_, ?_⟩
                  · have ha1 : (2 * (k1Pos f a / 14) + 2 - 1) / 2 = k1Pos f a / 14 := by omega
                    have ha2 : (2 * (k1Pos f a / 14) + 2 - 1) % 2 = 1 := by omega
                    simp only [k1WaitIdx, k1BumpIdx, ht0, ha1, ha2, show (1 : Nat) ≠ 0 by decide, ↓reduceIte]; omega
                  · obtain ⟨acts', ha', _, hW, _⟩ := k1Acts_bump_wait_at k1Sm k1Wm r pid t (2 * (k1Pos f a / 14) + 2) (by omega) (by omega)
                    change k1Acts a = some acts' at ha'; rw [ha] at ha'; cases ha'
                    have hwi : k1WaitIdx t.val (2 * (k1Pos f a / 14) + 2) = k1Pos f a := by
                      have ha1 : (2 * (k1Pos f a / 14) + 2 - 1) / 2 = k1Pos f a / 14 := by omega
                      have ha2 : (2 * (k1Pos f a / 14) + 2 - 1) % 2 = 1 := by omega
                      simp only [k1WaitIdx, k1BumpIdx, ht0, ha1, ha2, show (1 : Nat) ≠ 0 by decide, ↓reduceIte]; omega
                    rw [hwi, hact_at] at hW; cases hW; omega
              · have ht1 : t.val = 1 := by omega
                have hpv : pid.val = 0 ∨ pid.val = 1 := by omega
                have h48 : k1Pos f a < 48 := by
                  rcases hpv with hp | hp <;>
                    (simp [a, k1Acts, k1ActsOf, hp, ht1, r.isLt] at ha; subst ha;
                     simpa [k1Prod1Acts, k1Prod1IterActs, k1ProdPutActs, k1Cons1Acts, k1Cons1IterActs, k1ConsPutActs] using hlt_len)
                rcases hrem_wait.2 ht1 with h1' | h11'
                · refine ⟨2 * (k1Pos f a / 12) + 1, by omega, by omega, ?_, ?_⟩
                  · have ha1 : (2 * (k1Pos f a / 12) + 1 - 1) / 2 = k1Pos f a / 12 := by omega
                    have ha2 : (2 * (k1Pos f a / 12) + 1 - 1) % 2 = 0 := by omega
                    simp only [k1WaitIdx, k1BumpIdx, ht1, ha1, ha2, show (1 : Nat) ≠ 0 by decide, ↓reduceIte]; omega
                  · obtain ⟨acts', ha', _, hW, _⟩ := k1Acts_bump_wait_at k1Sm k1Wm r pid t (2 * (k1Pos f a / 12) + 1) (by omega) (by omega)
                    change k1Acts a = some acts' at ha'; rw [ha] at ha'; cases ha'
                    have hwi : k1WaitIdx t.val (2 * (k1Pos f a / 12) + 1) = k1Pos f a := by
                      have ha1 : (2 * (k1Pos f a / 12) + 1 - 1) / 2 = k1Pos f a / 12 := by omega
                      have ha2 : (2 * (k1Pos f a / 12) + 1 - 1) % 2 = 0 := by omega
                      simp only [k1WaitIdx, k1BumpIdx, ht1, ha1, ha2, show (1 : Nat) ≠ 0 by decide, ↓reduceIte]; omega
                    rw [hwi, hact_at] at hW; cases hW; omega
                · refine ⟨2 * (k1Pos f a / 12) + 2, by omega, by omega, ?_, ?_⟩
                  · have ha1 : (2 * (k1Pos f a / 12) + 2 - 1) / 2 = k1Pos f a / 12 := by omega
                    have ha2 : (2 * (k1Pos f a / 12) + 2 - 1) % 2 = 1 := by omega
                    simp only [k1WaitIdx, k1BumpIdx, ht1, ha1, ha2, show (1 : Nat) ≠ 0 by decide, ↓reduceIte]; omega
                  · obtain ⟨acts', ha', _, hW, _⟩ := k1Acts_bump_wait_at k1Sm k1Wm r pid t (2 * (k1Pos f a / 12) + 2) (by omega) (by omega)
                    change k1Acts a = some acts' at ha'; rw [ha] at ha'; cases ha'
                    have hwi : k1WaitIdx t.val (2 * (k1Pos f a / 12) + 2) = k1Pos f a := by
                      have ha1 : (2 * (k1Pos f a / 12) + 2 - 1) / 2 = k1Pos f a / 12 := by omega
                      have ha2 : (2 * (k1Pos f a / 12) + 2 - 1) % 2 = 1 := by omega
                      simp only [k1WaitIdx, k1BumpIdx, ht1, ha1, ha2, show (1 : Nat) ≠ 0 by decide, ↓reduceIte]; omega
                    rw [hwi, hact_at] at hW; cases hW; omega
            obtain ⟨m, hm1, hm8, hpos_m, hph_m⟩ := hex_m
            left; exact ⟨m, hm1, hm8, hpos_m, by simp [Cmp.holds] at hnh; omega⟩
  -- Key CTA lemma: for ANY CTA `(r, pid)`, NEITHER thread can be blocked at `syncWait` unless `t = 0` is blocked at `waitSig`!
  -- Specifically, if EITHER `t = 0` or `t = 1` has `f.pc ≠ none`, then `t = 0` MUST be blocked at `waitSig`!
  have hcta_waitSig : ∀ (r pid : Fin 2),
      let cta : Cta := ⟨r.val, [pid.val]⟩
      (f.pc (.thread cta 0 0) ≠ none ∨ f.pc (.thread cta 0 1) ≠ none) →
      ∃ iter : Fin 4, k1Pos f (.thread cta 0 0) = 14 * iter.val ∧
        ((pid.val = 0 ∧ k1SigExpected (k1Pos f (k1Prod r.val 0)) (k1Pos f (k1Cons ((r.val + 1) % 2) 0)) (iter.val % 2) ≠ iter.val / 2 * 2) ∨
         (pid.val = 1 ∧ k1SigExpected (k1Pos f (k1Prod ((r.val + 1) % 2) 0)) (k1Pos f (k1Cons r.val 0)) (iter.val % 2) ≠ iter.val / 2 * 2 + 1)) := by
    intro r pid cta hact_any
    -- Arrival count lower bound helper: `k1BumpIdx t m < k1Pos f a_t → m ≤ Trace.arrivals f.trace a_t phi`
    have harr_ge : ∀ (t : Fin 2) (m : Nat), 1 ≤ m → m ≤ 8 →
        k1BumpIdx t.val m < k1Pos f (.thread cta 0 t.val) →
        m ≤ Trace.arrivals f.trace (.thread cta 0 t.val) (SyncCut.phaseObject cta 2) := by
      intro t m hm1 hm8 hlt
      obtain ⟨acts, ha, _, _, _, _, hge⟩ := k1Acts_bump_wait_at k1Sm k1Wm r pid t m hm1 hm8
      have hflt : Trace.arrivals (f.trace.filter (fun y => decide (y.1 = .thread cta 0 t.val))) (.thread cta 0 t.val) (SyncCut.phaseObject cta 2) =
          Trace.arrivals f.trace (.thread cta 0 t.val) (SyncCut.phaseObject cta 2) := by
        simp only [Trace.arrivals, List.countP_filter]
        congr 1; funext y; by_cases h : y.1 = .thread cta 0 t.val <;> simp [h]
      rw [← hflt, (k1PrefixInv_pos_eq pinv ha).2]
      exact (hge (k1Pos f (.thread cta 0 t.val)) (k1PrefixInv_pos_eq pinv ha).1).2 hlt
    have hcnt_eq := k1_phase_counter_eq_arrivals run r pid
    have hpos_done : ∀ (t : Fin 2), f.pc (.thread cta 0 t.val) = none →
        k1Pos f (.thread cta 0 t.val) = if t.val = 0 then 56 else 48 := by
      intro t hnone
      rcases pid with ⟨pv, hpv⟩; rcases t with ⟨tv, htv⟩
      interval_cases pv <;> interval_cases tv
      · have ha : k1Acts (.thread cta 0 0) = some (k1Prod0Acts k1Sm k1Wm r.val) := by simp [cta, k1Acts, k1ActsOf, r.isLt]
        have h2 := (hinv.no_err_pend _ _ ha).2; rw [hnone] at h2
        simpa [k1Prod0Acts, k1Prod0IterActs, k1ProdPutActs] using h2
      · have ha : k1Acts (.thread cta 0 1) = some (k1Prod1Acts r.val) := by simp [cta, k1Acts, k1ActsOf, r.isLt]
        have h2 := (hinv.no_err_pend _ _ ha).2; rw [hnone] at h2
        simpa [k1Prod1Acts, k1Prod1IterActs, k1ProdPutActs] using h2
      · have ha : k1Acts (.thread cta 0 0) = some (k1Cons0Acts k1Sm k1Wm r.val) := by simp [cta, k1Acts, k1ActsOf, r.isLt]
        have h2 := (hinv.no_err_pend _ _ ha).2; rw [hnone] at h2
        simpa [k1Cons0Acts, k1Cons0IterActs, k1ConsPutActs] using h2
      · have ha : k1Acts (.thread cta 0 1) = some (k1Cons1Acts r.val) := by simp [cta, k1Acts, k1ActsOf, r.isLt]
        have h2 := (hinv.no_err_pend _ _ ha).2; rw [hnone] at h2
        simpa [k1Cons1Acts, k1Cons1IterActs, k1ConsPutActs] using h2
    have hnot_sync_both : ∀ (m0 m1 : Nat), 1 ≤ m0 → m0 ≤ 8 → 1 ≤ m1 → m1 ≤ 8 →
        k1Pos f (.thread cta 0 0) = k1WaitIdx 0 m0 →
        k1Pos f (.thread cta 0 1) = k1WaitIdx 1 m1 →
        Counter.value (k1RawLaunch w).initialCount f.trace (SyncCut.phaseObject cta 2) < m0 * 2 →
        Counter.value (k1RawLaunch w).initialCount f.trace (SyncCut.phaseObject cta 2) < m1 * 2 →
        False := by
      intro m0 m1 hm01 hm08 hm11 hm18 hp0 hp1 hc0 hc1
      have hmin : m0 ≤ m1 ∨ m1 ≤ m0 := le_total m0 m1
      rcases hmin with hle | hle
      · have ha0 := harr_ge ⟨0, by omega⟩ m0 hm01 hm08 (by dsimp only; rw [hp0, k1WaitIdx]; omega)
        have ha1 := harr_ge ⟨1, by omega⟩ m0 hm01 hm08 (by
          dsimp only; rw [hp1, k1WaitIdx]; simp only [k1BumpIdx]
          have : (m0 - 1) / 2 ≤ (m1 - 1) / 2 := Nat.div_le_div_right (by omega)
          split_ifs <;> omega)
        dsimp only [cta] at ha0 ha1 hcnt_eq hc0; rw [hcnt_eq] at hc0; omega
      · have ha0 := harr_ge ⟨0, by omega⟩ m1 hm11 hm18 (by
          dsimp only; rw [hp0, k1WaitIdx]; simp only [k1BumpIdx]
          have : (m1 - 1) / 2 ≤ (m0 - 1) / 2 := Nat.div_le_div_right (by omega)
          split_ifs <;> omega)
        have ha1 := harr_ge ⟨1, by omega⟩ m1 hm11 hm18 (by dsimp only; rw [hp1, k1WaitIdx]; omega)
        dsimp only [cta] at ha0 ha1 hcnt_eq hc1; rw [hcnt_eq] at hc1; omega
    by_cases h0 : f.pc (.thread cta 0 0) = none
    · -- `t = 0` is done (`pos = 56`), so `t = 1` must be active and blocked at `syncWait m1`!
      have h1 : f.pc (.thread cta 0 1) ≠ none := hact_any.resolve_left (not_not.mpr h0)
      rcases hblocked r pid ⟨1, by omega⟩ h1 with ⟨m1, hm11, hm18, hp1, hc1⟩ | ⟨hbad, _⟩
      · dsimp only at hp1
        have ha0 := harr_ge ⟨0, by omega⟩ m1 hm11 hm18 (by
          dsimp only; rw [hpos_done ⟨0, by omega⟩ h0]; simp only [k1BumpIdx, ↓reduceIte]; split_ifs <;> omega)
        have ha1 := harr_ge ⟨1, by omega⟩ m1 hm11 hm18 (by dsimp only; rw [hp1, k1WaitIdx]; omega)
        dsimp only at ha0 ha1; dsimp only [cta] at ha0 ha1 hcnt_eq hc1; rw [hcnt_eq] at hc1; omega
      · dsimp only at hbad; omega
    · rcases hblocked r pid ⟨0, by omega⟩ h0 with ⟨m0, hm01, hm08, hp0, hc0⟩ | ⟨_, iter, hpos0, hne_sig⟩
      · dsimp only at hp0
        -- `t = 0` blocked at `syncWait m0`: check `t = 1`!
        by_cases h1 : f.pc (.thread cta 0 1) = none
        · have ha0 := harr_ge ⟨0, by omega⟩ m0 hm01 hm08 (by dsimp only; rw [hp0, k1WaitIdx]; omega)
          have ha1 := harr_ge ⟨1, by omega⟩ m0 hm01 hm08 (by
            dsimp only; rw [hpos_done ⟨1, by omega⟩ h1]; simp only [k1BumpIdx, show (1 : Nat) ≠ 0 by decide, ↓reduceIte]; split_ifs <;> omega)
          dsimp only at ha0 ha1; dsimp only [cta] at ha0 ha1 hcnt_eq hc0; rw [hcnt_eq] at hc0; omega
        · rcases hblocked r pid ⟨1, by omega⟩ h1 with ⟨m1, hm11, hm18, hp1, hc1⟩ | ⟨hbad, _⟩
          · dsimp only at hp1
            exact absurd (hnot_sync_both m0 m1 hm01 hm08 hm11 hm18 hp0 hp1 hc0 hc1) id
          · dsimp only at hbad; omega
      · exact ⟨iter, hpos0, hne_sig⟩
  -- Now pick the channel `r : Fin 2` containing an active actor:
  obtain ⟨a_act, ha_mem, ha_ne⟩ := hex_active
  obtain ⟨acts_a, ha_some⟩ := Option.isSome_iff_exists.mp ((k1AllActors_mem_iff a_act).mp ha_mem)
  obtain ⟨r_a, pid_a, t_a, rfl⟩ := k1Acts_decode ha_some
  -- Set `r` to be the producer rank of this channel (`r_a` if `pid_a = 0`, else `(r_a + 1) % 2`):
  let r : Fin 2 := if pid_a.val = 0 then r_a else ⟨(r_a.val + 1) % 2, by omega⟩
  let peer : Fin 2 := ⟨(r.val + 1) % 2, by omega⟩
  have hpeer_v : peer.val = (r.val + 1) % 2 := rfl
  have hr_peer_eq : (peer.val + 1) % 2 = r.val := by omega
  have hchan_active : (f.pc (k1Prod r.val 0) ≠ none ∨ f.pc (k1Prod r.val 1) ≠ none) ∨
      (f.pc (k1Cons peer.val 0) ≠ none ∨ f.pc (k1Cons peer.val 1) ≠ none) := by
    rcases pid_a with ⟨pv, hpv⟩; rcases t_a with ⟨tv, htv⟩
    interval_cases pv <;> interval_cases tv
    · exact .inl (.inl (by simpa [r, k1Prod, k1ProdCta] using ha_ne))
    · exact .inl (.inr (by simpa [r, k1Prod, k1ProdCta] using ha_ne))
    · exact .inr (.inl (by
        have hpe : peer.val = r_a.val := by simp [peer, r]; omega
        simpa [hpe, k1Cons, k1ConsCta] using ha_ne))
    · exact .inr (.inr (by
        have hpe : peer.val = r_a.val := by simp [peer, r]; omega
        simpa [hpe, k1Cons, k1ConsCta] using ha_ne))
  have hso0 := hinv.sig_ord r ⟨0, by omega⟩
  have hso1 := hinv.sig_ord r ⟨1, by omega⟩
  have hpos_p0_done : f.pc (k1Prod r.val 0) = none → k1Pos f (k1Prod r.val 0) = 56 := by
    intro hn
    have ha : k1Acts (k1Prod r.val 0) = some (k1Prod0Acts k1Sm k1Wm r.val) := by
      simp [k1Acts, k1ActsOf, k1Prod, k1ProdCta, r.isLt]
    have h2 := (hinv.no_err_pend _ _ ha).2; rw [hn] at h2
    simpa [k1Prod0Acts, k1Prod0IterActs, k1ProdPutActs] using h2
  have hpos_c0_done : f.pc (k1Cons peer.val 0) = none → k1Pos f (k1Cons peer.val 0) = 56 := by
    intro hn
    have ha : k1Acts (k1Cons peer.val 0) = some (k1Cons0Acts k1Sm k1Wm peer.val) := by
      simp [k1Acts, k1ActsOf, k1Cons, k1ConsCta, peer.isLt]
    have h2 := (hinv.no_err_pend _ _ ha).2; rw [hn] at h2
    simpa [k1Cons0Acts, k1Cons0IterActs, k1ConsPutActs] using h2
  -- Exhaust the 4 cases of `(P0 active?, C0 active?)` using `hcta_waitSig` + `hso0`/`hso1`!
  by_cases hp_act : f.pc (k1Prod r.val 0) ≠ none ∨ f.pc (k1Prod r.val 1) ≠ none
  · obtain ⟨itP, hp0_eq, hbadP⟩ := hcta_waitSig r ⟨0, by omega⟩ hp_act
    have hbadP' : k1SigExpected (k1Pos f (k1Prod r.val 0)) (k1Pos f (k1Cons peer.val 0)) (itP.val % 2) ≠ itP.val / 2 * 2 := by
      rcases hbadP with ⟨_, h⟩ | ⟨h0, _⟩
      · exact h
      · dsimp only at h0; omega
    by_cases hc_act : f.pc (k1Cons peer.val 0) ≠ none ∨ f.pc (k1Cons peer.val 1) ≠ none
    · obtain ⟨itC, hc0_eq, hbadC⟩ := hcta_waitSig peer ⟨1, by omega⟩ hc_act
      have hbadC' : k1SigExpected (k1Pos f (k1Prod r.val 0)) (k1Pos f (k1Cons peer.val 0)) (itC.val % 2) ≠ itC.val / 2 * 2 + 1 := by
        rcases hbadC with ⟨h0, _⟩ | ⟨_, h⟩
        · dsimp only at h0; omega
        · simpa [hr_peer_eq] using h
      dsimp only at hso0 hso1
      simp only [k1Prod, k1ProdCta, k1Cons, k1ConsCta, hpeer_v] at hp0_eq hc0_eq hbadP' hbadC' hso0 hso1
      rw [hp0_eq, hc0_eq] at hbadP' hbadC' hso0 hso1
      rcases itP with ⟨ip, hip⟩; rcases itC with ⟨ic, hic⟩
      interval_cases ip <;> interval_cases ic <;> (
        dsimp only at hbadP' hbadC' hso0 hso1
        first
        | (simp [k1SigExpected] at hbadP'; done)
        | (simp [k1SigExpected] at hbadC'; done)
        | omega)
    · -- `C0` is done (`c0 = 56`), `p0 = 14 * itP`: impossible since `14*3 < 56 → 56 ≤ p0`!
      push Not at hc_act
      have hc56 := hpos_c0_done hc_act.1
      dsimp only at hso0 hso1
      simp only [k1Prod, k1ProdCta, k1Cons, k1ConsCta, hpeer_v] at hp0_eq hc56 hso0 hso1
      rw [hp0_eq, hc56] at hso0 hso1
      omega
  · -- `P0` is done (`p0 = 56`), so `C0` MUST be active!
    have hc_act : f.pc (k1Cons peer.val 0) ≠ none ∨ f.pc (k1Cons peer.val 1) ≠ none :=
      hchan_active.resolve_left hp_act
    push Not at hp_act
    have hp56 := hpos_p0_done hp_act.1
    obtain ⟨itC, hc0_eq, hbadC⟩ := hcta_waitSig peer ⟨1, by omega⟩ hc_act
    have hbadC' : k1SigExpected (k1Pos f (k1Prod r.val 0)) (k1Pos f (k1Cons peer.val 0)) (itC.val % 2) ≠ itC.val / 2 * 2 + 1 := by
      rcases hbadC with ⟨h0, _⟩ | ⟨_, h⟩
      · dsimp only at h0; omega
      · simpa [hr_peer_eq] using h
    dsimp only at hso0 hso1
    simp only [k1Prod, k1ProdCta, k1Cons, k1ConsCta, hpeer_v] at hp56 hc0_eq hbadC' hso0 hso1
    rw [hp56, hc0_eq] at hbadC' hso0 hso1
    rcases itC with ⟨ic, hic⟩
    interval_cases ic <;> (
      dsimp only at hbadC' hso0 hso1
      first
      | (simp [k1SigExpected] at hbadC'; done)
      | omega)

/-- Full deadlock-freedom (`CanCompleteFromEveryPrefix`) on the raw shared-front-end launch `k1RawLaunch w`. -/
theorem k1Raw_can_complete_from_every_prefix (w : CellWrites) {init : DistState}
    (hfresh : K1FreshSignals init) (htyped : K1TypedInputs init) :
    CanCompleteFromEveryPrefix (k1RawLaunch w) init := by
  have hgo : ∀ (bound : Nat) (sched : Schedule) (f : Config (Except String Scale.Cursor)),
      Run (k1RawLaunch w) ((k1RawLaunch w).initial init) sched f →
      k1TotalRem f ≤ bound →
      ∃ rest g, Run (k1RawLaunch w) f rest g ∧ Complete g := by
    intro bound
    induction bound with
    | zero =>
      intro sched f run hle
      by_cases hc : Complete f
      · exact ⟨[], f, .nil f, hc⟩
      · obtain ⟨a, u, hst⟩ := k1Raw_progress_step hfresh htyped run hc
        have hlt := k1TotalRem_step_lt run (k1MemInv_run hfresh htyped run) hst
        omega
    | succ b ih =>
      intro sched f run hle
      by_cases hc : Complete f
      · exact ⟨[], f, .nil f, hc⟩
      · obtain ⟨a, u, hst⟩ := k1Raw_progress_step hfresh htyped run hc
        have hlt := k1TotalRem_step_lt run (k1MemInv_run hfresh htyped run) hst
        obtain ⟨rest, g, rrest, hcg⟩ := ih (sched ++ [.agent a]) u (run_append_one run hst) (by omega)
        exact ⟨.agent a :: rest, g, .cons hst rrest, hcg⟩
  intro sched f run
  exact hgo (k1TotalRem f) sched f run (Nat.le_refl _)

/-- Direct race-free completion (`Completes`) on the raw shared-front-end launch `k1RawLaunch w`. -/
theorem k1Raw_completes (w : CellWrites) {init : DistState}
    (hfresh : K1FreshSignals init) (htyped : K1TypedInputs init) :
    Completes (k1RawLaunch w) init := by
  obtain ⟨sched, f, run, hc⟩ :=
    k1Raw_can_complete_from_every_prefix w hfresh htyped [] _ (.nil _)
  exact ⟨sched, f, run, hc, k1Raw_drf w hfresh htyped sched f run⟩

/-- Race-free completion (`Completes`) on the wrapped launch `k1Launch w`. -/
theorem k1_completes (w : CellWrites) {init : DistState}
    (hfresh : K1FreshSignals init) (htyped : K1TypedInputs init) :
    Completes (k1Launch w) init :=
  wrap_completes (k1Raw_completes w hfresh htyped)

/-- Combined headline judgment: `ImplementsAll ∧ Completes` on `k1Launch w` (zero `CountingEdge`s). -/
theorem k1_implementsAll_completes (w : CellWrites) {init : DistState}
    (hfresh : K1FreshSignals init) (htyped : K1TypedInputs init) :
    ImplementsAll (k1Launch w) init (fun f => K1Result init f.mem ∧ K1FinalSignals f.mem) ∧
    Completes (k1Launch w) init :=
  ⟨wrap_implementsAll_mem (Q := fun m => K1Result init m ∧ K1FinalSignals m)
    (k1_sound w) (k1Raw_drf w hfresh htyped)
    (k1Raw_no_fault w hfresh htyped) (k1Raw_post w hfresh htyped),
   k1_completes w hfresh htyped⟩

/-- Concrete 64-input initial state: distinct `fp32` payload values `(r * 32 + off + 1)` on
`input_buf[r, off]` (`r < 2, off < 32`) and zeroed `signal_buf[r, slot] = 0`. -/
noncomputable def k1ConcreteInit : DistState where
  numRanks := 2
  cell p :=
    if p.region = bufReg `input_buf then
      match p.space with
      | .global r => MemCell.of .fp32 ((r * 32 + p.offset + 1 : Nat) : ℝ)
      | _ => .of .nat 0
    else .of .nat 0
  context _ := ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 0⟩

private theorem k1ConcreteInit_fresh : K1FreshSignals k1ConcreteInit := by
  intro r s
  simp [k1ConcreteInit, sigAddr, Ne.symm in_ne_sig]

private theorem k1ConcreteInit_typed : K1TypedInputs k1ConcreteInit := by
  intro r off hoff
  simp [k1ConcreteInit, inAddr, PutCut.toScalar, MemCell.of]

/-- Concrete 64-input 2-epoch witness on `k1Launch k1StdCells` (all 64 `output_buf` cells read back
exact distinct `fp32` values `r * 32 + off + 1`, all 4 `signal_buf` cells reach `4`). -/
theorem k1_concrete_witness :
    ∃ sched final,
      Run (k1Launch k1StdCells) ((k1Launch k1StdCells).initial k1ConcreteInit) sched final ∧
      Complete final ∧
      ¬ DataRace (k1Launch k1StdCells) final.history ∧
      (∀ r : Fin 2, ∀ off < 32,
        final.mem.cell (outAddr ((r.val + 1) % 2) off) =
          MemCell.of .fp32 ((r.val * 32 + off + 1 : Nat) : ℝ)) ∧
      (∀ r s : Fin 2, final.mem.cell (sigAddr r.val s.val) = .of .nat 4) := by
  have ⟨himp, hcomp⟩ := k1_implementsAll_completes k1StdCells k1ConcreteInit_fresh k1ConcreteInit_typed
  obtain ⟨sched, final, run, hdone, hnodr⟩ := hcomp
  obtain ⟨hres, hsig⟩ := himp.2 sched final run hdone
  refine ⟨sched, final, run, hdone, hnodr, fun r off hoff => ?_, hsig⟩
  rw [hres r off hoff]
  simp [k1ConcreteInit, inAddr]

/-! ## 6. AST Negative Controls Directly on `K1NotifyWait.program` + Trust Audit -/

/-- Helper: compose two `Run`s sequentially. -/
private theorem run_trans {P : Type} {L : Dist.Launch P} {s1 s2 s3 : Config P}
    {cs1 cs2 : Schedule} (r1 : Run L s1 cs1 s2) (r2 : Run L s2 cs2 s3) :
    Run L s1 (cs1 ++ cs2) s3 := by
  induction r1 with
  | nil => exact r2
  | cons h _ ih => exact .cons h (ih r2)

/-- Helper: `¬ InFlight` for any history with no `.initiate` emissions (and no `.delivered`). -/
private def NoInitHist (h : History) : Prop :=
  ∀ o ∈ h, (∃ a, o = .segment a ∅ ∅) ∨ (∃ a x, o = .issued a x ∧ x.actor = a ∧ ∀ tr, x.event ≠ .initiate tr)

private theorem noInitHist_not_inFlight {h : History} (hn : NoInitHist h) (p : Addr) :
    ¬ InFlight (h.filterMap Occurrence.event?) p := by
  intro ⟨tr, hpend, _⟩
  have hpos : 0 < (h.filterMap Occurrence.event?).countP (fun x => decide (x.2 = .initiate tr)) := by
    unfold Transfer.pending at hpend; omega
  obtain ⟨y, hmem, hy_eq⟩ := List.countP_pos_iff.mp hpos
  simp only [decide_eq_true_eq] at hy_eq
  simp only [List.mem_filterMap] at hmem
  obtain ⟨o, ho, heo⟩ := hmem
  rcases hn o ho with ⟨_, rfl⟩ | ⟨a, x, rfl, _, hni⟩
  · simp [Occurrence.event?] at heo
  · simp only [Occurrence.event?, Option.some.injEq] at heo
    exact hni tr ((congrArg Prod.snd heo).trans hy_eq)

private theorem noInitHist_append_two {h : History} {a : Agent} {x : Emission}
    (hn : NoInitHist h) (hxa : x.actor = a) (hni : ∀ tr, x.event ≠ .initiate tr) :
    NoInitHist (h ++ [.segment a ∅ ∅, .issued a x]) := by
  intro o ho
  simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at ho
  rcases ho with ho | rfl | rfl
  · exact hn o ho
  · exact .inl ⟨a, rfl⟩
  · exact .inr ⟨a, x, rfl, hxa, hni⟩

/-- Helper: one 2-step execution (`segment` + `fire`) of a single `K1Act` for a ready thread `a`. -/
private theorem k1_exec_step2 {p : Program} {w : CellWrites} {s : Config (Except String Scale.Cursor)}
    {a : Agent} {pc : Except String Scale.Cursor} {h : Emission}
    {k : List (Option MemCell) → Except String Scale.Cursor}
    {mem' : DistState} {v : Option MemCell}
    (hpc : s.pc a = some (.ready pc))
    (hp : s.pending = []) (hn : NoInitHist s.history)
    (hseg : (((k1RawLaunchOf p w).program a).segment pc).agent = a ∧
      (((k1RawLaunchOf p w).program a).segment pc).reads s.mem = ∅ ∧
      (((k1RawLaunchOf p w).program a).segment pc).writes s.mem = ∅ ∧
      (((k1RawLaunchOf p w).program a).segment pc).run s.mem = some s.mem)
    (hnx : ((k1RawLaunchOf p w).program a).next pc s.mem = .emitGroup h [] k)
    (hxa : h.actor = a) (hacc : h.event.AccessibleBy k1Symm a)
    (hfire : Fire (k1RawLaunchOf p w) { mem := s.mem, history := s.history ++ [.segment a ∅ ∅], pending := [] } h mem' [] v) :
    let u : Config (Except String Scale.Cursor) :=
      { mem := mem', history := s.history ++ [.segment a ∅ ∅, .issued a h], pending := [],
        pc := Function.update s.pc a (some (.ready (k [v]))) }
    Run (k1RawLaunchOf p w) s [.agent a, .agent a] u := by
  intro u
  have st1 : step (k1RawLaunchOf p w) s (.agent a)
      ⟨⟨s.mem, s.history ++ [.segment a ∅ ∅], s.pending⟩,
        Function.update s.pc a (some (.waiting h [] k))⟩ := by
    have hst := step.segment (l := k1RawLaunchOf p w) hpc rfl hseg.1
      (fun q hq => by simp [hseg.2.1, hseg.2.2.1] at hq) hseg.2.2.2
    simpa [hseg.2.1, hseg.2.2.1, hnx, Next.cursor] using hst
  set mid : Config (Except String Scale.Cursor) :=
    ⟨⟨s.mem, s.history ++ [.segment a ∅ ∅], s.pending⟩,
      Function.update s.pc a (some (.waiting h [] k))⟩
  have hmid_m : mid.toMachine = { mem := s.mem, history := s.history ++ [.segment a ∅ ∅], pending := [] } := by
    cases s with | mk m pc_ => cases m; simp [mid] at hp ⊢; exact hp
  have hmid_ni : NoInitHist mid.history := by
    intro o ho; simp only [mid, List.mem_append, List.mem_singleton] at ho
    rcases ho with ho | rfl
    · exact hn o ho
    · exact .inl ⟨a, rfl⟩
  have hpf : ¬ PendingFence mid.toMachine h := by
    intro hbad
    rcases hbad with ⟨old, hold, _⟩ | ⟨_, old, hold, _⟩ <;> (rw [hmid_m] at hold; cases hold)
  have hfg : FireGroup (k1RawLaunchOf p w) a mid.toMachine [h]
      ⟨mem', s.history ++ [.segment a ∅ ∅, .issued a h], []⟩ [v] := by
    have hfg' := FireGroup.cons (l := k1RawLaunchOf p w) (program := a) (s := mid.toMachine)
      (by rw [hxa]; exact hacc)
      (fun _ q _ _ => noInitHist_not_inFlight hmid_ni q)
      hpf (hmid_m ▸ hfire) (.nil _)
    simpa [mid, List.append_assoc] using hfg'
  have st2 : step (k1RawLaunchOf p w) mid (.agent a) u := by
    have hst := step.fire (l := k1RawLaunchOf p w) (s := mid) (k := k)
      (by simp [mid]) (fun x hx => by simp only [List.mem_singleton] at hx; subst hx; rw [hxa]; exact within_self' a)
      hfg
    simpa [u, mid, Function.update_idem] using hst
  exact .cons st1 (.cons st2 (.nil _))

/-- Helper: count of `add 1` bumps to `SyncCut.phaseObject cta 2` in a trace extended by 1 event. -/
private theorem counterValue_append_seg_ev (L : Dist.Launch (Except String Scale.Cursor))
    (h : History) (a : Agent) (x : Emission) (c : Counter) :
    Counter.value L.initialCount ((h ++ [Occurrence.segment a ∅ ∅, Occurrence.issued a x]).filterMap Occurrence.event?) c =
      match x.event.bump? with
      | some b => if b.counter = c then b.op.apply (Counter.value L.initialCount (h.filterMap Occurrence.event?) c) b.amount
                  else Counter.value L.initialCount (h.filterMap Occurrence.event?) c
      | none => Counter.value L.initialCount (h.filterMap Occurrence.event?) c := by
  simp only [Counter.value, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
    Occurrence.event?, List.foldl_append, List.foldl_cons, List.foldl_nil]
  cases x.event.bump? <;> rfl

/-- Helper: execute 4 `(putLoad, putStore)` pairs of `P(0, t)` in iter 0 (`j = 0..3`), preserving
`sigAddr 1 0` and all non-`qAddr` cells, and returning the history index `iFirst` of the first `putStore`. -/
private theorem k1_neg_exec_4puts {p : Program} {w : CellWrites} {init : DistState}
    (htyped : K1TypedInputs init)
    {s : Config (Except String Scale.Cursor)} {t : Fin 2} {pc0 : Except String Scale.Cursor}
    {rest : List K1Act}
    (hpc : s.pc (k1Prod 0 t.val) = some (.ready pc0))
    (hp : s.pending = []) (hn : NoInitHist s.history)
    (hin : ∀ j < 4, s.mem.cell (inAddr 0 (4 * t.val + j)) = init.cell (inAddr 0 (4 * t.val + j)))
    (hfl : Follows ((k1RawLaunchOf p w).program (k1Prod 0 t.val)) (k1Prod 0 t.val) pc0
      (k1ProdPutActs 0 t.val 0 ++ rest) none) :
    ∃ sched u pc1 i0 em0,
      Run (k1RawLaunchOf p w) s sched u ∧
      u.pc = Function.update s.pc (k1Prod 0 t.val) (some (.ready pc1)) ∧
      Follows ((k1RawLaunchOf p w).program (k1Prod 0 t.val)) (k1Prod 0 t.val) pc1 rest none ∧
      u.pending = [] ∧ NoInitHist u.history ∧
      u.mem.cell (sigAddr 1 0) = s.mem.cell (sigAddr 1 0) ∧
      (∀ off < 32, u.mem.cell (inAddr 0 off) = s.mem.cell (inAddr 0 off)) ∧
      (∀ c : Cta, Counter.value (k1RawLaunchOf p w).initialCount u.trace (SyncCut.phaseObject c 2) =
        Counter.value (k1RawLaunchOf p w).initialCount s.trace (SyncCut.phaseObject c 2)) ∧
      i0 < u.history.length ∧
      u.history[i0]? = some (.issued (k1Prod 0 t.val) em0) ∧
      em0.actor = k1Prod 0 t.val ∧
      em0.event = .access .store (qAddr 1 (4 * t.val)) .plain := by
  -- Helper: execute one `(putLoad (inAddr 0 off), putStore (qAddr 1 off))` pair!
  have hone : ∀ {s' : Config (Except String Scale.Cursor)} {pc' : Except String Scale.Cursor}
      {off : Nat} {tail : List K1Act},
      off < 32 →
      s'.pc (k1Prod 0 t.val) = some (.ready pc') →
      s'.pending = [] → NoInitHist s'.history →
      s'.mem.cell (inAddr 0 off) = init.cell (inAddr 0 off) →
      Follows ((k1RawLaunchOf p w).program (k1Prod 0 t.val)) (k1Prod 0 t.val) pc'
        (.putLoad (inAddr 0 off) :: .putStore (qAddr 1 off) :: tail) none →
      ∃ sc' u' pc'' iS emS,
        Run (k1RawLaunchOf p w) s' sc' u' ∧
        u'.pc = Function.update s'.pc (k1Prod 0 t.val) (some (.ready pc'')) ∧
        Follows ((k1RawLaunchOf p w).program (k1Prod 0 t.val)) (k1Prod 0 t.val) pc'' tail none ∧
        u'.pending = [] ∧ NoInitHist u'.history ∧
        u'.mem.cell (sigAddr 1 0) = s'.mem.cell (sigAddr 1 0) ∧
        (∀ off' < 32, u'.mem.cell (inAddr 0 off') = s'.mem.cell (inAddr 0 off')) ∧
        (∀ c : Cta, Counter.value (k1RawLaunchOf p w).initialCount u'.trace (SyncCut.phaseObject c 2) =
          Counter.value (k1RawLaunchOf p w).initialCount s'.trace (SyncCut.phaseObject c 2)) ∧
        iS < u'.history.length ∧
        u'.history[iS]? = some (.issued (k1Prod 0 t.val) emS) ∧
        emS.actor = k1Prod 0 t.val ∧
        emS.event = .access .store (qAddr 1 off) .plain ∧
        ∃ ext, u'.history = s'.history ++ ext := by
    intro s' pc' off tail hoff hpc' hp' hn' hcell hfl'
    cases hfl' with
    | stepNonLoad _ hnl _ _ => exact absurd rfl (hnl _)
    | @stepLoad _ _ kL _ hsegL hkL _ =>
      obtain ⟨hrunL, hrdL, hwrL, hnxL'⟩ := hsegL s'.mem
      set hL : Emission := ⟨k1Prod 0 t.val, .access .load (inAddr 0 off) .plain, .noValue⟩
      have haccL : hL.event.AccessibleBy k1Symm (k1Prod 0 t.val) := by
        intro k q m hm; simp [hL, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm
        simp [AccessibleAt, Accessible, inAddr, k1Prod, k1ProdCta, Agent.rankOf]
      have hfireL : Fire (k1RawLaunchOf p w) { mem := s'.mem, history := s'.history ++ [.segment (k1Prod 0 t.val) ∅ ∅], pending := [] }
          hL s'.mem [] (some (s'.mem.cell (inAddr 0 off))) := Fire.load ..
      have r1 := k1_exec_step2 hpc' hp' hn' ⟨k1Raw_segment_agent p w _ _, hrdL, hwrL, hrunL⟩ hnxL' rfl haccL hfireL
      set s1 : Config (Except String Scale.Cursor) :=
        { mem := s'.mem, history := s'.history ++ [.segment (k1Prod 0 t.val) ∅ ∅, .issued (k1Prod 0 t.val) hL],
          pending := [], pc := Function.update s'.pc (k1Prod 0 t.val) (some (.ready (kL [some (s'.mem.cell (inAddr 0 off))]))) }
      have hni1 : NoInitHist s1.history := noInitHist_append_two hn' rfl (fun _ h => by cases h)
      have hsc : (PutCut.toScalar (s'.mem.cell (inAddr 0 off))).isSome = Bool.true := by
        rw [hcell]; exact htyped ⟨0, by omega⟩ off hoff
      have hfl1 := hkL (s'.mem.cell (inAddr 0 off)) hsc
      generalize hpc1_eq : kL [some (s'.mem.cell (inAddr 0 off))] = pc1_val at hfl1
      cases hfl1 with
      | @stepNonLoad cS _ eS dS kS _ _ hmatS _ hsegS hkS =>
        obtain ⟨hrunS, hrdS, hwrS, hnxS'⟩ := hsegS s1.mem
        obtain ⟨cellS, hcS, hevS, hdS⟩ := hmatS
        cases hcS
        set hS : Emission := ⟨k1Prod 0 t.val, eS, dS⟩
        have haccS : hS.event.AccessibleBy k1Symm (k1Prod 0 t.val) := by
          intro k q m hm; simp only [hS, hevS, Event.accesses, List.mem_singleton] at hm; obtain ⟨_, rfl, _⟩ := hm
          simp [AccessibleAt, Accessible, qAddr, k1Symm, bufReg]
        have hfireS : Fire (k1RawLaunchOf p w) { mem := s1.mem, history := s1.history ++ [.segment (k1Prod 0 t.val) ∅ ∅], pending := [] }
            hS (w.put s1.mem (qAddr 1 off) (s'.mem.cell (inAddr 0 off))) [] none := by
          simp only [hS, hevS, hdS]; exact Fire.store ..
        have hpc_s1 : s1.pc (k1Prod 0 t.val) = some (.ready (.ok cS)) := by
          simp only [s1, Function.update_self, hpc1_eq]
        have r2 := k1_exec_step2 (s := s1) hpc_s1 rfl hni1 ⟨k1Raw_segment_agent p w _ _, hrdS, hwrS, hrunS⟩ hnxS' rfl haccS hfireS
        set u' : Config (Except String Scale.Cursor) :=
          { mem := w.put s1.mem (qAddr 1 off) (s'.mem.cell (inAddr 0 off)),
            history := s1.history ++ [.segment (k1Prod 0 t.val) ∅ ∅, .issued (k1Prod 0 t.val) hS],
            pending := [], pc := Function.update s1.pc (k1Prod 0 t.val) (some (.ready (kS [none]))) }
        have hni2 : NoInitHist u'.history := noInitHist_append_two hni1 rfl (fun _ h => by simp [hS, hevS] at h)
        refine ⟨_, u', kS [none], s1.history.length + 1, hS, run_trans r1 r2,
          by simp [u', s1, Function.update_idem], hkS [none], rfl, hni2,
          w.read_other _ _ _ _ (Ne.symm (qAddr_ne_sigAddr _ _ _ _)),
          fun off' _ => w.read_other _ _ _ _ (inAddr_ne_qAddr _ _ _ _),
          fun c => by
            unfold Machine.trace
            change Counter.value _ ((s1.history ++ [Occurrence.segment _ ∅ ∅, Occurrence.issued _ hS]).filterMap Occurrence.event?) _ = _
            rw [counterValue_append_seg_ev]; simp only [hS, hevS, Event.bump?]
            change Counter.value _ ((s'.history ++ [Occurrence.segment _ ∅ ∅, Occurrence.issued _ hL]).filterMap Occurrence.event?) _ = _
            rw [counterValue_append_seg_ev]; rfl,
          by simp [u'],
          by simp only [u', List.getElem?_append_right (by omega : s1.history.length ≤ s1.history.length + 1), Nat.add_sub_cancel_left]; rfl,
          rfl, hevS, [Occurrence.segment (k1Prod 0 t.val) ∅ ∅, Occurrence.issued (k1Prod 0 t.val) hL,
            Occurrence.segment (k1Prod 0 t.val) ∅ ∅, Occurrence.issued (k1Prod 0 t.val) hS],
          by simp [u', s1, List.append_assoc]⟩
  -- Execute all 4 lanes `j = 0, 1, 2, 3` sequentially!
  simp only [k1ProdPutActs, Nat.zero_mul, Nat.zero_add, Nat.zero_mod, List.cons_append, List.nil_append] at hfl
  obtain ⟨sc0, u0, pc0', i0, em0, r0, hpc0, hfl0, hp0, hn0, hsig0, hin0, hcnt0, hi0_lt, hi0, hem0a, hem0e, _⟩ :=
    hone (by omega) hpc hp hn (by simpa using hin 0 (by omega)) hfl
  obtain ⟨sc1, u1, pc1', _, _, r1, hpc1, hfl1, hp1, hn1, hsig1, hin1, hcnt1, _, _, _, _, ext1, hext1⟩ :=
    hone (by omega) (by rw [hpc0]; simp) hp0 hn0 (by rw [hin0 _ (by omega)]; exact hin 1 (by omega)) hfl0
  obtain ⟨sc2, u2, pc2', _, _, r2, hpc2, hfl2, hp2, hn2, hsig2, hin2, hcnt2, _, _, _, _, ext2, hext2⟩ :=
    hone (by omega) (by rw [hpc1]; simp) hp1 hn1 (by rw [hin1 _ (by omega), hin0 _ (by omega)]; exact hin 2 (by omega)) hfl1
  obtain ⟨sc3, u3, pc3', _, _, r3, hpc3, hfl3, hp3, hn3, hsig3, hin3, hcnt3, _, _, _, _, ext3, hext3⟩ :=
    hone (by omega) (by rw [hpc2]; simp) hp2 hn2 (by rw [hin2 _ (by omega), hin1 _ (by omega), hin0 _ (by omega)]; exact hin 3 (by omega)) hfl2
  have hpref : ∃ ext, u3.history = u0.history ++ ext := ⟨ext1 ++ ext2 ++ ext3, by rw [hext3, hext2, hext1]; simp [List.append_assoc]⟩
  obtain ⟨ext, hext⟩ := hpref
  refine ⟨_, u3, pc3', i0, em0, run_trans (run_trans (run_trans r0 r1) r2) r3,
    by rw [hpc3, hpc2, hpc1, hpc0]; simp [Function.update_idem], hfl3, hp3, hn3,
    by rw [hsig3, hsig2, hsig1, hsig0],
    fun off' hoff' => by rw [hin3 _ hoff', hin2 _ hoff', hin1 _ hoff', hin0 _ hoff'],
    fun c => by rw [hcnt3, hcnt2, hcnt1, hcnt0],
    by rw [hext, List.length_append]; omega,
    by rw [hext, List.getElem?_append_left hi0_lt]; exact hi0,
    hem0a, by simpa using hem0e⟩

/-- Parameterized 1-item prefix builder on `k1RawLaunchOf p w` for any `(p, sm, wm)` matching
`k1Raw_follows_param`: produces a reachable configuration `f` with `iW < iR` where
`f.history[iW]` is `P(0, 0)` `putStore (qAddr 1 0)` and `f.history[iR]` is `C(1, 0)` `putLoad (qAddr 1 0)`. -/
private theorem k1Raw_neg_prefix (p : Program) (w : CellWrites) (sm wm : Dist.Mode)
    (hfl_all : (∀ a, ((k1RawLaunchOf p w).start a).isSome ↔ (k1ActsOf sm wm a).isSome) ∧
      (∀ a pc acts, (k1RawLaunchOf p w).start a = some pc → k1ActsOf sm wm a = some acts →
        Follows ((k1RawLaunchOf p w).program a) a pc acts none))
    {init : DistState} (hfresh : K1FreshSignals init) (htyped : K1TypedInputs init) :
    ∃ (sched : Schedule) (f : Config (Except String Scale.Cursor)) (iW iR : Nat) (emW emR : Emission),
      Run (k1RawLaunchOf p w) ((k1RawLaunchOf p w).initial init) sched f ∧
      iW < iR ∧
      f.history[iW]? = some (.issued (k1Prod 0 0) emW) ∧ emW.actor = k1Prod 0 0 ∧
      emW.event = .access .store (qAddr 1 0) .plain ∧
      f.history[iR]? = some (.issued (k1Cons 1 0) emR) ∧ emR.actor = k1Cons 1 0 ∧
      emR.event = .access .load (qAddr 1 0) .plain := by
  set L := k1RawLaunchOf p w
  -- Extract initial `Follows` for the 4 active actors of channel `0 → 1`: `P(0,0), P(0,1), C(1,0), C(1,1)`
  have hinit_fl : ∀ a acts, k1ActsOf sm wm a = some acts →
      ∃ pc, L.start a = some pc ∧ Follows (L.program a) a pc acts none := by
    intro a acts ha
    obtain ⟨pc, hpc⟩ := Option.isSome_iff_exists.mp ((hfl_all.1 a).mpr (by rw [ha]; rfl))
    exact ⟨pc, hpc, hfl_all.2 a pc acts hpc ha⟩
  obtain ⟨pcP0, hsP0, hflP0⟩ := hinit_fl (k1Prod 0 0) (k1Prod0Acts sm wm 0) (by simp [k1ActsOf, k1Prod, k1ProdCta])
  obtain ⟨pcP1, hsP1, hflP1⟩ := hinit_fl (k1Prod 0 1) (k1Prod1Acts 0) (by simp [k1ActsOf, k1Prod, k1ProdCta])
  obtain ⟨pcC0, hsC0, hflC0⟩ := hinit_fl (k1Cons 1 0) (k1Cons0Acts sm wm 1) (by simp [k1ActsOf, k1Cons, k1ConsCta])
  obtain ⟨pcC1, hsC1, hflC1⟩ := hinit_fl (k1Cons 1 1) (k1Cons1Acts 1) (by simp [k1ActsOf, k1Cons, k1ConsCta])
  set s0 := L.initial init
  have hpc0_P0 : s0.pc (k1Prod 0 0) = some (.ready pcP0) := by simp [s0, Launch.initial, hsP0]
  have hpc0_P1 : s0.pc (k1Prod 0 1) = some (.ready pcP1) := by simp [s0, Launch.initial, hsP1]
  have hpc0_C0 : s0.pc (k1Cons 1 0) = some (.ready pcC0) := by simp [s0, Launch.initial, hsC0]
  have hpc0_C1 : s0.pc (k1Cons 1 1) = some (.ready pcC1) := by simp [s0, Launch.initial, hsC1]
  have hne_P0_P1 : k1Prod 0 0 ≠ k1Prod 0 1 := by intro h; cases h
  have hne_P0_C0 : k1Prod 0 0 ≠ k1Cons 1 0 := by intro h; cases h
  have hne_P0_C1 : k1Prod 0 0 ≠ k1Cons 1 1 := by intro h; cases h
  have hne_P1_C0 : k1Prod 0 1 ≠ k1Cons 1 0 := by intro h; cases h
  have hne_P1_C1 : k1Prod 0 1 ≠ k1Cons 1 1 := by intro h; cases h
  have hne_C0_C1 : k1Cons 1 0 ≠ k1Cons 1 1 := by intro h; cases h
  -- Generic micro-helpers for `waitSig`, `syncBump`, `syncWait`, `storeSig`, `putLoad`:
  have hstep_waitSig : ∀ {s : Config (Except String Scale.Cursor)} {a : Agent} {pc : Except String Scale.Cursor}
      {val : Nat} {m : Dist.Mode} {rest : List K1Act},
      s.pc a = some (.ready pc) → s.pending = [] → NoInitHist s.history →
      s.mem.cell (sigAddr 1 0) = .of .nat val →
      Follows (L.program a) a pc (.waitSig (sigAddr 1 0) val m :: rest) none →
      ∃ u pc', Run L s [.agent a, .agent a] u ∧ u.pc = Function.update s.pc a (some (.ready pc')) ∧
        Follows (L.program a) a pc' rest none ∧ u.mem = s.mem ∧ u.pending = [] ∧ NoInitHist u.history ∧
        (∀ c, Counter.value L.initialCount u.trace c = Counter.value L.initialCount s.trace c) ∧
        ∃ ext, u.history = s.history ++ ext := by
    intro s a pc val m rest hpc hp hn hsig hfl
    cases hfl with
    | @stepNonLoad _ _ e d k _ _ hmat _ hseg hk =>
      obtain ⟨hrun, hrd, hwr, hnx'⟩ := hseg s.mem
      obtain ⟨hev, hd⟩ := hmat
      set h : Emission := ⟨a, e, d⟩
      have hacc : h.event.AccessibleBy k1Symm a := by
        intro _ _ _ hm; simp only [h, hev, Event.accesses, List.mem_singleton] at hm; obtain ⟨_, rfl, _⟩ := hm
        simp [AccessibleAt, Accessible, sigAddr, k1Symm, bufReg]
      have hcnt : Machine.count? { mem := s.mem, history := s.history ++ [.segment a ∅ ∅], pending := [] } L.initialCount (.word (sigAddr 1 0)) = some val := by
        simp [Machine.count?, hsig]
      have hfire : Fire L { mem := s.mem, history := s.history ++ [.segment a ∅ ∅], pending := [] } h s.mem [] (some (.of .nat val)) := by
        simp only [h, hev, hd]; exact Fire.wait _ _ _ _ _ val hcnt rfl
      refine ⟨_, k [some (.of .nat val)], k1_exec_step2 hpc hp hn ⟨k1Raw_segment_agent p w _ _, hrd, hwr, hrun⟩ hnx' rfl hacc hfire,
        rfl, hk _, rfl, rfl, noInitHist_append_two hn rfl (fun _ he => by simp [h, hev] at he),
        fun c => by unfold Machine.trace; dsimp only; rw [counterValue_append_seg_ev]; simp [h, hev, Event.bump?],
        _, rfl⟩
  have hstep_bump : ∀ {s : Config (Except String Scale.Cursor)} {a : Agent} {pc : Except String Scale.Cursor}
      {cta : Cta} {ph : Nat} {rest : List K1Act},
      ph % 2 = 0 → s.pc a = some (.ready pc) → s.pending = [] → NoInitHist s.history →
      Follows (L.program a) a pc (.syncBump cta ph :: rest) none →
      ∃ u pc', Run L s [.agent a, .agent a] u ∧ u.pc = Function.update s.pc a (some (.ready pc')) ∧
        Follows (L.program a) a pc' rest none ∧ u.mem = s.mem ∧ u.pending = [] ∧ NoInitHist u.history ∧
        Counter.value L.initialCount u.trace (SyncCut.phaseObject cta 2) =
          Counter.value L.initialCount s.trace (SyncCut.phaseObject cta 2) + 1 ∧
        (∀ c, c ≠ SyncCut.phaseObject cta 2 → Counter.value L.initialCount u.trace c = Counter.value L.initialCount s.trace c) ∧
        ∃ ext, u.history = s.history ++ ext := by
    intro s a pc cta ph rest hph hpc hp hn hfl
    cases hfl with
    | @stepNonLoad _ _ e d k _ _ hmat _ hseg hk =>
      obtain ⟨hrun, hrd, hwr, hnx'⟩ := hseg s.mem
      obtain ⟨hev, hd⟩ := hmat
      set h : Emission := ⟨a, e, d⟩
      have hev' : h.event = .bump ⟨SyncCut.phaseObject cta 2, .add, 1, .atomic .cta .release⟩ := by
        simp [h, hev, SyncCut.half, hph]
      have hacc : h.event.AccessibleBy k1Symm a := by intro _ _ _ hm; rw [hev'] at hm; simp [Event.accesses, Bump.accesses, SyncCut.phaseObject] at hm
      have hfire : Fire L { mem := s.mem, history := s.history ++ [.segment a ∅ ∅], pending := [] } h s.mem [] none := by
        have hhd : h = ⟨a, .bump ⟨SyncCut.phaseObject cta 2, .add, 1, .atomic .cta .release⟩, .noValue⟩ := by
          simp [h, hev, SyncCut.half, hph, hd]
        rw [hhd]
        exact Fire.bump _ _ (Counter.value L.initialCount ((s.history ++ [Occurrence.segment a ∅ ∅]).filterMap Occurrence.event?) (SyncCut.phaseObject cta 2)) (fun _ => rfl)
      refine ⟨_, k [none], k1_exec_step2 hpc hp hn ⟨k1Raw_segment_agent p w _ _, hrd, hwr, hrun⟩ hnx' rfl hacc hfire,
        rfl, hk _, rfl, rfl, noInitHist_append_two hn rfl (fun _ he => by rw [hev'] at he; cases he),
        by unfold Machine.trace; dsimp only; rw [counterValue_append_seg_ev, hev']; simp [Event.bump?, SignalOp.apply],
        fun c hne => by unfold Machine.trace; dsimp only; rw [counterValue_append_seg_ev, hev']; simp [Event.bump?, Ne.symm hne],
        _, rfl⟩
  have hstep_syncWait : ∀ {s : Config (Except String Scale.Cursor)} {a : Agent} {pc : Except String Scale.Cursor}
      {cta : Cta} {ph : Nat} {rest : List K1Act},
      ph % 2 = 1 → s.pc a = some (.ready pc) → s.pending = [] → NoInitHist s.history →
      Counter.value L.initialCount s.trace (SyncCut.phaseObject cta 2) ≥ (ph / 2 + 1) * 2 →
      Follows (L.program a) a pc (.syncWait cta ph :: rest) none →
      ∃ u pc', Run L s [.agent a, .agent a] u ∧ u.pc = Function.update s.pc a (some (.ready pc')) ∧
        Follows (L.program a) a pc' rest none ∧ u.mem = s.mem ∧ u.pending = [] ∧ NoInitHist u.history ∧
        (∀ c, Counter.value L.initialCount u.trace c = Counter.value L.initialCount s.trace c) ∧
        ∃ ext, u.history = s.history ++ ext := by
    intro s a pc cta ph rest hph hpc hp hn hge hfl
    cases hfl with
    | @stepNonLoad _ _ e d k _ _ hmat _ hseg hk =>
      obtain ⟨hrun, hrd, hwr, hnx'⟩ := hseg s.mem
      obtain ⟨hev, hd⟩ := hmat
      set h : Emission := ⟨a, e, d⟩
      have hne : ph % 2 ≠ 0 := by omega
      have hev' : h.event = .wait (SyncCut.phaseObject cta 2) .ge ((ph / 2 + 1) * 2) (.atomic .cta .acquire) := by
        simp [h, hev, SyncCut.half, hne]
      have hacc : h.event.AccessibleBy k1Symm a := by intro _ _ _ hm; rw [hev'] at hm; simp [Event.accesses, SyncCut.phaseObject] at hm
      have htr_seg : ((s.history ++ [Occurrence.segment a ∅ ∅]).filterMap Occurrence.event?) = s.trace := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?]
      have hfire : Fire L { mem := s.mem, history := s.history ++ [.segment a ∅ ∅], pending := [] } h s.mem [] none := by
        have hhd : h = ⟨a, .wait (SyncCut.phaseObject cta 2) .ge ((ph / 2 + 1) * 2) (.atomic .cta .acquire), .noValue⟩ := by
          simp [h, hev, SyncCut.half, hne, hd]
        rw [hhd]
        refine Fire.wait _ _ _ _ _ (Counter.value L.initialCount s.trace (SyncCut.phaseObject cta 2)) ?_ ?_
        · simp [Machine.count?, Machine.trace, htr_seg, SyncCut.phaseObject]
        · simpa [Cmp.holds] using hge
      refine ⟨_, k [none],
        k1_exec_step2 hpc hp hn ⟨k1Raw_segment_agent p w _ _, hrd, hwr, hrun⟩ hnx' rfl hacc hfire,
        rfl, hk _, rfl, rfl, noInitHist_append_two hn rfl (fun _ he => by rw [hev'] at he; cases he),
        fun c => by unfold Machine.trace; dsimp only; rw [counterValue_append_seg_ev, hev']; rfl,
        _, rfl⟩
  -- Phase 1: `P(0, 0)` runs `waitSig 0` + `syncBump 0`
  simp only [k1Prod0Acts, k1Prod0IterActs, List.cons_append, List.nil_append] at hflP0
  obtain ⟨s1, pcP0_1, r1, hpc1, hflP0_1, hm1, hp1, hn1, hc1, _⟩ :=
    hstep_waitSig hpc0_P0 rfl (fun _ ho => by cases ho) (hfresh ⟨1, by omega⟩ ⟨0, by omega⟩) hflP0
  obtain ⟨s2, pcP0_2, r2, hpc2, hflP0_2, hm2, hp2, hn2, hc2_eq, hc2_oth, _⟩ :=
    hstep_bump (by omega) (by rw [hpc1]; simp) hp1 hn1 hflP0_1
  -- Phase 2: `P(0, 1)` runs `syncBump 0`
  simp only [k1Prod1Acts, k1Prod1IterActs, List.cons_append, List.nil_append] at hflP1
  obtain ⟨s3, pcP1_1, r3, hpc3, hflP1_1, hm3, hp3, hn3, hc3_eq, hc3_oth, _⟩ :=
    hstep_bump (by omega) (by rw [hpc2, hpc1]; simp [Ne.symm hne_P0_P1, hpc0_P1]) hp2 hn2 hflP1
  have hc_prod_2 : Counter.value L.initialCount s3.trace (SyncCut.phaseObject (k1ProdCta 0) 2) = 2 := by
    rw [hc3_eq, hc2_eq, hc1]; rfl
  -- Phase 3: `P(0, 0)` runs `syncWait 1` + 4 puts (recording `iW`!) + `syncBump 2`
  obtain ⟨s4, pcP0_3, r4, hpc4, hflP0_3, hm4, hp4, hn4, hc4, _⟩ :=
    hstep_syncWait (by omega) (by rw [hpc3, hpc2]; simp [hne_P0_P1]) hp3 hn3 (by omega) hflP0_2
  obtain ⟨sc5, s5, pcP0_4, iW, emW, r5, hpc5, hflP0_4, hp5, hn5, hsig5, hin5, hc5, hiW_lt, hiW, hemWa, hemWe⟩ :=
    k1_neg_exec_4puts htyped (t := ⟨0, by omega⟩) (by rw [hpc4]; simp) hp4 hn4
      (fun j _ => by rw [hm4, hm3, hm2, hm1]; rfl) hflP0_3
  obtain ⟨s6, pcP0_5, r6, hpc6, hflP0_5, hm6, hp6, hn6, hc6_eq, hc6_oth, ext6, hext6⟩ :=
    hstep_bump (by omega) (by rw [hpc5]; simp) hp5 hn5 hflP0_4
  -- Phase 4: `P(0, 1)` runs `syncWait 1` + 4 puts + `syncBump 2`
  have hc_prod_3 : Counter.value L.initialCount s6.trace (SyncCut.phaseObject (k1ProdCta 0) 2) = 3 := by
    rw [hc6_eq, hc5, hc4, hc_prod_2]
  obtain ⟨s7, pcP1_2, r7, hpc7, hflP1_2, hm7, hp7, hn7, hc7, ext7, hext7⟩ :=
    hstep_syncWait (by omega) (by rw [hpc6, hpc5, hpc4, hpc3]; simp [Ne.symm hne_P0_P1]) hp6 hn6 (by omega) hflP1_1
  obtain ⟨sc8, s8, pcP1_3, _, _, r8, hpc8, hflP1_3, hp8, hn8, hsig8, hin8, hc8, _, _, _, _⟩ :=
    k1_neg_exec_4puts htyped (t := ⟨1, by omega⟩) (by rw [hpc7]; simp) hp7 hn7
      (fun j hj => by rw [hm7, hm6, hin5 _ (by omega), hm4, hm3, hm2, hm1]; rfl) hflP1_2
  obtain ⟨s9, pcP1_4, r9, hpc9, hflP1_4, hm9, hp9, hn9, hc9_eq, hc9_oth, ext9, hext9⟩ :=
    hstep_bump (by omega) (by rw [hpc8]; simp) hp8 hn8 hflP1_3
  have hc_prod_4 : Counter.value L.initialCount s9.trace (SyncCut.phaseObject (k1ProdCta 0) 2) = 4 := by
    rw [hc9_eq, hc8, hc7, hc_prod_3]
  -- Phase 5: `P(0, 0)` runs `syncWait 3` + `storeSig (sigAddr 1 0) 1 sm`
  obtain ⟨s10, pcP0_6, r10, hpc10, hflP0_6, hm10, hp10, hn10, hc10, ext10, hext10⟩ :=
    hstep_syncWait (by omega) (by rw [hpc9, hpc8, hpc7, hpc6]; simp [hne_P0_P1]) hp9 hn9 (by omega) hflP0_5
  -- Execute `P(0, 0)` `storeSig (sigAddr 1 0) 1 sm`:
  have hs11 : ∃ s11 pcP0_7, Run L s10 [.agent (k1Prod 0 0), .agent (k1Prod 0 0)] s11 ∧
      s11.pc = Function.update s10.pc (k1Prod 0 0) (some (.ready pcP0_7)) ∧
      s11.mem.cell (sigAddr 1 0) = .of .nat 1 ∧ s11.pending = [] ∧ NoInitHist s11.history ∧
      Counter.value L.initialCount s11.trace (SyncCut.phaseObject (k1ConsCta 1) 2) = 0 := by
    cases hflP0_6 with
    | @stepNonLoad _ _ e d k _ _ hmat _ hseg hk =>
      obtain ⟨hrun, hrd, hwr, hnx'⟩ := hseg s10.mem
      obtain ⟨hev, hd⟩ := hmat
      set h : Emission := ⟨k1Prod 0 0, e, d⟩
      have hacc : h.event.AccessibleBy k1Symm (k1Prod 0 0) := by
        intro _ _ _ hm; simp only [h, hev, Event.accesses, List.mem_singleton] at hm; obtain ⟨_, rfl, _⟩ := hm
        simp [AccessibleAt, Accessible, sigAddr, k1Symm, bufReg]
      have hfire : Fire L { mem := s10.mem, history := s10.history ++ [.segment (k1Prod 0 0) ∅ ∅], pending := [] }
          h (w.put s10.mem (sigAddr 1 0) (.of .nat 1)) [] none := by
        simp only [h, hev, hd]; exact Fire.store ..
      have hne_cta : SyncCut.phaseObject (k1ConsCta 1) 2 ≠ SyncCut.phaseObject (k1ProdCta 0) 2 := by
        intro heq; simp [SyncCut.phaseObject, k1ConsCta, k1ProdCta] at heq
      have hc10_cons : Counter.value L.initialCount s10.trace (SyncCut.phaseObject (k1ConsCta 1) 2) = 0 := by
        rw [hc10, hc9_oth _ hne_cta, hc8, hc7, hc6_oth _ hne_cta, hc5, hc4, hc3_oth _ hne_cta, hc2_oth _ hne_cta, hc1]; rfl
      refine ⟨_, k [none], k1_exec_step2 (by rw [hpc10]; simp) hp10 hn10 ⟨k1Raw_segment_agent p w _ _, hrd, hwr, hrun⟩ hnx' rfl hacc hfire,
        rfl, w.read_same .., rfl, noInitHist_append_two hn10 rfl (fun _ he => by simp [h, hev] at he), ?_⟩
      unfold Machine.trace; dsimp only; rw [counterValue_append_seg_ev]; simp only [h, hev, Event.bump?]; exact hc10_cons
  obtain ⟨s11, pcP0_7, r11, hpc11, hsig11, hp11, hn11, hc11_cons⟩ := hs11
  -- Phase 6: `C(1, 0)` runs `waitSig (sigAddr 1 0) 1 wm` + `syncBump 0`
  simp only [k1Cons0Acts, k1Cons0IterActs, List.cons_append, List.nil_append] at hflC0
  have hpc11_C0 : s11.pc (k1Cons 1 0) = some (.ready pcC0) := by
    rw [hpc11, hpc10, hpc9, hpc8, hpc7, hpc6, hpc5, hpc4, hpc3, hpc2, hpc1]
    simp [Ne.symm hne_P0_C0, Ne.symm hne_P1_C0, hpc0_C0]
  obtain ⟨s12, pcC0_1, r12, hpc12, hflC0_1, hm12, hp12, hn12, hc12, _⟩ :=
    hstep_waitSig hpc11_C0 hp11 hn11 hsig11 hflC0
  obtain ⟨s13, pcC0_2, r13, hpc13, hflC0_2, hm13, hp13, hn13, hc13_eq, hc13_oth, _⟩ :=
    hstep_bump (by omega) (by rw [hpc12]; simp) hp12 hn12 hflC0_1
  -- Phase 7: `C(1, 1)` runs `syncBump 0`
  simp only [k1Cons1Acts, k1Cons1IterActs, List.cons_append, List.nil_append] at hflC1
  have hpc13_C1 : s13.pc (k1Cons 1 1) = some (.ready pcC1) := by
    rw [hpc13, hpc12, hpc11, hpc10, hpc9, hpc8, hpc7, hpc6, hpc5, hpc4, hpc3, hpc2, hpc1]
    simp [Ne.symm hne_P0_C1, Ne.symm hne_P1_C1, Ne.symm hne_C0_C1, hpc0_C1]
  obtain ⟨s14, pcC1_1, r14, hpc14, hflC1_1, hm14, hp14, hn14, hc14_eq, hc14_oth, _⟩ :=
    hstep_bump (by omega) hpc13_C1 hp13 hn13 hflC1
  have hc_cons_2 : Counter.value L.initialCount s14.trace (SyncCut.phaseObject (k1ConsCta 1) 2) = 2 := by
    rw [hc14_eq, hc13_eq, hc12, hc11_cons]
  -- Phase 8: `C(1, 0)` runs `syncWait 1` + `putLoad (qAddr 1 0)` (recording `iR`!)
  obtain ⟨s15, pcC0_3, r15, hpc15, hflC0_3, hm15, hp15, hn15, hc15, _⟩ :=
    hstep_syncWait (by omega) (by rw [hpc14, hpc13]; simp [hne_C0_C1]) hp14 hn14 (by omega) hflC0_2
  simp only [k1ConsPutActs, Nat.zero_mul, Nat.zero_add, Nat.zero_mod, List.cons_append, List.nil_append] at hflC0_3
  cases hflC0_3 with
  | stepNonLoad _ hnl _ _ => exact absurd rfl (hnl _)
  | @stepLoad _ _ kR _ hsegR _ _ =>
    obtain ⟨hrunR, hrdR, hwrR, hnxR'⟩ := hsegR s15.mem
    set hR : Emission := ⟨k1Cons 1 0, .access .load (qAddr 1 0) .plain, .noValue⟩
    have haccR : hR.event.AccessibleBy k1Symm (k1Cons 1 0) := by
      intro _ _ _ hm; simp [hR, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm
      simp [AccessibleAt, Accessible, qAddr, k1Symm, bufReg]
    have hfireR : Fire L { mem := s15.mem, history := s15.history ++ [.segment (k1Cons 1 0) ∅ ∅], pending := [] }
        hR s15.mem [] (some (s15.mem.cell (qAddr 1 0))) := Fire.load ..
    have r16 := k1_exec_step2 (by rw [hpc15]; simp) hp15 hn15 ⟨k1Raw_segment_agent p w _ _, hrdR, hwrR, hrunR⟩ hnxR' rfl haccR hfireR
    set f : Config (Except String Scale.Cursor) :=
      { mem := s15.mem, history := s15.history ++ [.segment (k1Cons 1 0) ∅ ∅, .issued (k1Cons 1 0) hR],
        pending := [], pc := Function.update s15.pc (k1Cons 1 0) (some (.ready (kR [some (s15.mem.cell (qAddr 1 0))]))) }
    -- Compose the entire run `s0 →* s5 →* s15 →* f`!
    have r_pre : Run L s0 _ s5 := run_trans (run_trans (run_trans (run_trans r1 r2) r3) r4) r5
    have r_mid : Run L s5 _ s15 :=
      run_trans (run_trans (run_trans (run_trans (run_trans (run_trans (run_trans (run_trans (run_trans r6 r7) r8) r9) r10) r11) r12) r13) r14) r15
    have r_full : Run L s0 _ f := run_trans (run_trans r_pre r_mid) r16
    obtain ⟨extMid, hextMid⟩ := r_mid.history_ext
    have hlen_lt : iW < s15.history.length := by rw [hextMid, List.length_append]; omega
    have hiW_f : f.history[iW]? = some (.issued (k1Prod 0 0) emW) := by
      change (s15.history ++ [.segment (k1Cons 1 0) ∅ ∅, .issued (k1Cons 1 0) hR])[iW]? = _
      rw [List.getElem?_append_left hlen_lt, hextMid, List.getElem?_append_left hiW_lt]
      exact hiW
    have hiR_f : f.history[s15.history.length + 1]? = some (.issued (k1Cons 1 0) hR) := by
      change (s15.history ++ [.segment (k1Cons 1 0) ∅ ∅, .issued (k1Cons 1 0) hR])[s15.history.length + 1]? = _
      rw [List.getElem?_append_right (by omega : s15.history.length ≤ s15.history.length + 1)]
      simp
    exact ⟨_, f, iW, s15.history.length + 1, emW, hR, r_full, by omega,
      hiW_f, hemWa, by simpa using hemWe, hiR_f, rfl, rfl⟩

/-- Rank-0 closure proves `¬ DRF` for any mutated `(p, sm, wm)` whose `SyncEdge` cannot cross
ranks (`sm = .atomic .gpu .release ∧ wm = .atomic .gpu .acquire`, or `wm = .plain`). -/
private theorem k1Raw_neg_of_param (p : Program) (w : CellWrites) (sm wm : Dist.Mode)
    (hfl_all : (∀ a, ((k1RawLaunchOf p w).start a).isSome ↔ (k1ActsOf sm wm a).isSome) ∧
      (∀ a pc acts, (k1RawLaunchOf p w).start a = some pc → k1ActsOf sm wm a = some acts →
        Follows ((k1RawLaunchOf p w).program a) a pc acts none))
    (hno_cross : ∀ a1 a2 : Agent, a1.rankOf ≠ a2.rankOf →
      ¬ Mode.Pairs .global (qAddr 1 0) a1 a2 sm wm)
    {init : DistState} (hfresh : K1FreshSignals init) (htyped : K1TypedInputs init) :
    ¬ DRF (k1RawLaunchOf p w) init := by
  intro hdrf
  obtain ⟨sched, f, iW, iR, emW, emR, run, hlt, hiW, hemWa, hemWe, hiR, hemRa, hemRe⟩ :=
    k1Raw_neg_prefix p w sm wm hfl_all hfresh htyped
  have pinv := k1PrefixInv_run hfl_all (k1Raw_segment_error p w) run
  -- Prove `¬ HB (k1RawLaunchOf p w) f.history (qAddr 1 0) iW iR` via rank-0 closure!
  have hno_hb : ¬ HB (k1RawLaunchOf p w) f.history (qAddr 1 0) iW iR := by
    have hclosed : ∀ i j, DirectHB (k1RawLaunchOf p w) f.history (qAddr 1 0) i j →
        (∀ ox, f.history[i]? = some ox → ox.owner.rankOf = 0) →
        (∀ oy, f.history[j]? = some oy → oy.owner.rankOf = 0) := by
      intro i j hdhb hr0 oy hj
      obtain ⟨ox, oy', hi, hj', _, hkind⟩ := hdhb
      rw [hj] at hj'; cases hj'
      have hox0 : ox.owner.rankOf = 0 := hr0 ox hi
      have hown : ∀ o ∈ f.history, ∀ a, o.program? = some a → o.owner = a := by
        intro o ho a hp
        rcases pinv.hist_ok o ho with ⟨b, rfl, _⟩ | ⟨b, em, rfl, hba, _⟩
        · simp [Occurrence.program?] at hp; subst hp; rfl
        · simp [Occurrence.program?] at hp; subst hp; exact hba
      rcases hkind with ⟨a, hpx, hpy⟩ | hround | ⟨a, t, _, hdel⟩ | ⟨ax, ay, c, m, hex, hey, hrel, hrf, hsync⟩ |
          hcnt | hbar | hquiet
      · -- Program order: `oy.owner = a = ox.owner`!
        rw [hown oy (List.mem_of_getElem? hj) a hpy, ← hown ox (List.mem_of_getElem? hi) a hpx]; exact hox0
      · -- `RoundEdge`: `a, b ∈ members` of `k1Roster`, which only contains threads of ONE CTA (same rank)!
        obtain ⟨c, a, b, m1, m2, ms, k, _, hros, _, ha, hb, _, _, _, hi', hj', _⟩ := hround
        rw [hi] at hi'; rw [hj] at hj'
        have hax : ox.owner = a := by
          rcases pinv.hist_ok ox (List.mem_of_getElem? hi) with ⟨_, rfl, _⟩ | ⟨_, em, rfl, _, _⟩
          · simp [Occurrence.event?] at hi'
          · simp [Occurrence.event?] at hi'; exact hi'.1
        have hay : oy.owner = b := by
          rcases pinv.hist_ok oy (List.mem_of_getElem? hj) with ⟨_, rfl, _⟩ | ⟨_, em, rfl, _, _⟩
          · simp [Occurrence.event?] at hj'
          · simp [Occurrence.event?] at hj'; exact hj'.1
        have hsame_r : a.rankOf = b.rankOf := by
          change k1Roster c = some ms at hros
          cases c with
          | phase cta id =>
            rcases cta with ⟨rk, ps⟩
            cases ps with
            | nil => simp [k1Roster] at hros
            | cons pid rest =>
              cases rest with
              | nil =>
                simp only [k1Roster] at hros
                split_ifs at hros
                · cases hros
                  simp only [List.mem_cons, List.not_mem_nil, or_false] at ha hb
                  rcases ha with rfl | rfl <;> rcases hb with rfl | rfl <;> rfl
              | cons _ _ => simp [k1Roster] at hros
          | _ => simp [k1Roster] at hros
        rw [hay, ← hsame_r, ← hax]; exact hox0
      · -- Transfer initiate → deliver: impossible (`no_delivered`)!
        rcases pinv.hist_ok oy (List.mem_of_getElem? hj) with ⟨_, h, _⟩ | ⟨_, _, h, _, _⟩ <;> (rw [hdel] at h; cases h)
      · -- `ReadsFrom` + `SyncEdge`: `¬ c.IsBarrier`, so `m1 ∈ {sm, .plain}` and `m2 ∈ {wm, .plain}`!
        have hact_modes : ∀ (b : Agent) (acts : List K1Act), k1ActsOf sm wm b = some acts →
            ∀ act ∈ acts,
              (∀ c0 m0, act.eventOf.releaseOf? = some (c0, m0) → ¬ c0.IsBarrier → m0 = sm ∨ m0 = .plain) ∧
              (∀ c0 m0, act.eventOf.acquireOf? = some (c0, m0) → ¬ c0.IsBarrier → m0 = wm ∨ m0 = .plain) := by
          intro b acts hb act hmem
          have hchk : (∀ p v m', act = .storeSig p v m' → m' = sm) ∧
              (∀ p v m', act = .waitSig p v m' → m' = wm) := by
            obtain ⟨rb, pidb, tb, rfl⟩ := k1Acts_decode hb
            rcases pidb with ⟨pv, hpv⟩; rcases tb with ⟨tv, htv⟩
            interval_cases pv <;> interval_cases tv
            · simp only [k1ActsOf, rb.isLt, ↓reduceIte, Option.some.injEq] at hb; subst hb
              revert act hmem; simp [k1Prod0Acts, k1Prod0IterActs, k1ProdPutActs]
            · simp only [k1ActsOf, rb.isLt, ↓reduceIte, Option.some.injEq] at hb; subst hb
              revert act hmem; simp [k1Prod1Acts, k1Prod1IterActs, k1ProdPutActs]
            · simp only [k1ActsOf, rb.isLt, ↓reduceIte, Option.some.injEq] at hb; subst hb
              revert act hmem; simp [k1Cons0Acts, k1Cons0IterActs, k1ConsPutActs]
            · simp only [k1ActsOf, rb.isLt, ↓reduceIte, Option.some.injEq] at hb; subst hb
              revert act hmem; simp [k1Cons1Acts, k1Cons1IterActs, k1ConsPutActs]
          cases act with
          | storeSig p' v' m' =>
            have hm' := hchk.1 p' v' m' rfl; subst hm'
            exact ⟨fun c0 m0 hr _ => (by cases hr; exact .inl rfl), fun _ _ ha _ => (by cases ha)⟩
          | waitSig p' v' m' =>
            have hm' := hchk.2 p' v' m' rfl; subst hm'
            exact ⟨fun _ _ hr _ => (by cases hr), fun c0 m0 ha _ => (by cases ha; exact .inl rfl)⟩
          | putLoad src =>
            exact ⟨fun _ _ hr _ => (by cases hr), fun _ _ ha _ => (by cases ha; exact .inr rfl)⟩
          | putStore dst =>
            exact ⟨fun _ _ hr _ => (by cases hr; exact .inr rfl), fun _ _ ha _ => (by cases ha)⟩
          | syncBump cta ph =>
            constructor <;> (intro c0 m0 h hnb; by_cases hev : ph % 2 = 0 <;>
              (simp [K1Act.eventOf, SyncCut.half, hev, Event.releaseOf?, Event.acquireOf?, SyncCut.phaseObject] at h;
               try (obtain ⟨rfl, _⟩ := h; exact absurd trivial hnb)))
          | syncWait cta ph =>
            constructor <;> (intro c0 m0 h hnb; by_cases hev : ph % 2 = 0 <;>
              (simp [K1Act.eventOf, SyncCut.half, hev, Event.releaseOf?, Event.acquireOf?, SyncCut.phaseObject] at h;
               try (obtain ⟨rfl, _⟩ := h; exact absurd trivial hnb)))
        rcases pinv.hist_ok ox (List.mem_of_getElem? hi) with ⟨_, rfl, _⟩ | ⟨bx, ex, rfl, hbxa, hsome_x⟩
        · simp [Occurrence.event?] at hex
        rcases pinv.hist_ok oy (List.mem_of_getElem? hj) with ⟨_, rfl, _⟩ | ⟨by_, ey, rfl, hbya, hsome_y⟩
        · simp [Occurrence.event?] at hey
        simp only [Occurrence.event?, Option.some.injEq] at hex hey
        subst hex; subst hey
        obtain ⟨actsX, hax_s⟩ := Option.isSome_iff_exists.mp hsome_x
        obtain ⟨actsY, hay_s⟩ := Option.isSome_iff_exists.mp hsome_y
        obtain ⟨_, _, actX, hatX, hevX⟩ := k1PrefixInv_at_issued pinv hax_s hi hbxa
        obtain ⟨_, _, actY, hatY, hevY⟩ := k1PrefixInv_at_issued pinv hay_s hj hbya
        obtain ⟨c', m1, m2, hrel', hacq', hpairs⟩ := hsync
        rw [hrel] at hrel'; cases hrel'
        have hm1 := (hact_modes bx actsX hax_s actX (List.mem_of_getElem? hatX)).1 c m (hevX ▸ hrel) hrf.2.2
        have hm2 := (hact_modes by_ actsY hay_s actY (List.mem_of_getElem? hatY)).2 c m2 (hevY ▸ hacq') hrf.2.2
        rcases hm1 with rfl | rfl
        · rcases hm2 with rfl | rfl
          · by_contra hne_r
            have hne' : ex.actor.rankOf ≠ ey.actor.rankOf := by
              simp only [Occurrence.owner] at hox0 hne_r
              intro heq; exact hne_r (heq ▸ hox0)
            exact hno_cross ex.actor ey.actor hne' hpairs
          · exfalso; cases m <;> simp [Mode.Pairs] at hpairs
        · exfalso; cases m2 <;> simp [Mode.Pairs] at hpairs
      · -- `CountingEdge`: impossible since every `.bump` is on a barrier counter (`.phase`)!
        obtain ⟨_, ev, _, c, _, _, _, _, _, _, hi', hbmp, _, _, hnotbar, _⟩ := hcnt
        rw [hi] at hi'
        rcases pinv.hist_ok ox (List.mem_of_getElem? hi) with ⟨_, rfl, _⟩ | ⟨bx, ex, rfl, hbxa, hsome_x⟩
        · simp [Bind.bind, Option.bind, Occurrence.event?] at hi'
        simp only [Bind.bind, Option.bind, Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hi'
        obtain ⟨_, hev_eq⟩ := hi'
        obtain ⟨actsX, hax_s⟩ := Option.isSome_iff_exists.mp hsome_x
        obtain ⟨_, _, actX, _, hevX⟩ := k1PrefixInv_at_issued pinv hax_s hi hbxa
        rw [← hev_eq, hevX] at hbmp
        cases actX with
        | syncBump cta ph =>
          by_cases hev_ph : ph % 2 = 0
          · simp only [K1Act.eventOf, SyncCut.half, hev_ph, ↓reduceIte, Event.bump?, Option.some.injEq, Bump.mk.injEq] at hbmp
            rw [← hbmp.1] at hnotbar; exact absurd trivial hnotbar
          · simp [K1Act.eventOf, SyncCut.half, hev_ph, Event.bump?] at hbmp
        | syncWait cta ph =>
          by_cases hev_ph : ph % 2 = 0
          · simp only [K1Act.eventOf, SyncCut.half, hev_ph, ↓reduceIte, Event.bump?, Option.some.injEq, Bump.mk.injEq] at hbmp
            rw [← hbmp.1] at hnotbar; exact absurd trivial hnotbar
          · simp [K1Act.eventOf, SyncCut.half, hev_ph, Event.bump?] at hbmp
        | waitSig _ _ _ | storeSig _ _ _ | putLoad _ | putStore _ =>
          simp [K1Act.eventOf, Event.bump?] at hbmp
      · -- `BarrierCompletionEdge`: requires `.delivered`, impossible!
        obtain ⟨_, _, _, hdel⟩ := hbar.delivered
        rcases pinv.hist_ok _ (List.mem_of_getElem? hdel) with ⟨_, h, _⟩ | ⟨_, _, h, _, _⟩ <;> cases h
      · -- `QuietCompletionEdge`: requires `.delivered`, impossible!
        obtain ⟨_, _, _, hdel⟩ := hquiet.delivered
        rcases pinv.hist_ok _ (List.mem_of_getElem? hdel) with ⟨_, h, _⟩ | ⟨_, _, h, _, _⟩ <;> cases h
    intro hhb
    have hstep : ∀ i j, HB (k1RawLaunchOf p w) f.history (qAddr 1 0) i j →
        (∀ ox, f.history[i]? = some ox → ox.owner.rankOf = 0) →
        (∀ oy, f.history[j]? = some oy → oy.owner.rankOf = 0) := by
      intro i j h
      induction h with
      | single e => exact hclosed _ _ e
      | tail _ e ih => exact fun hr0 => hclosed _ _ e (ih hr0)
    have h0 : ∀ ox, f.history[iW]? = some ox → ox.owner.rankOf = 0 := by
      intro ox h; rw [hiW] at h; cases h; simp [Occurrence.owner, hemWa, k1Prod, k1ProdCta, Agent.rankOf]
    have h1 := hstep iW iR hhb h0 (.issued (k1Cons 1 0) emR) hiR
    simp [Occurrence.owner, hemRa, k1Cons, k1ConsCta, Agent.rankOf] at h1
  apply hdrf sched f run
  refine ⟨iW, iR, .issued (k1Prod 0 0) emW, .issued (k1Cons 1 0) emR, qAddr 1 0,
    .store, .load, .plain, .plain, hlt, hiW, hiR, ?_, ?_, .inl rfl, ?_, hno_hb⟩
  · simp [Occurrence.access, hemWe, Event.accesses]
  · simp [Occurrence.access, hemRe, Event.accesses]
  · simp [Mode.AtomicFor]

/-- Direct negative control on `k1RawLaunchOf k1SpecGpu w` (mutating every `scope="sys"` to
`"gpu"` directly on `References.K1NotifyWait.program`): reachable S4 payload `DataRace` on
`queue_buf[1, 0]` (`¬ DRF`). -/
theorem k1Raw_neg_scope_gpu (w : CellWrites) {init : DistState}
    (hfresh : K1FreshSignals init) (htyped : K1TypedInputs init) :
    ¬ DRF (k1RawLaunchOf k1SpecGpu w) init :=
  k1Raw_neg_of_param k1SpecGpu w (.atomic .gpu .release) (.atomic .gpu .acquire)
    (k1Raw_follows_gpu w)
    (fun _ _ hne hp => hne hp.2.2.1)
    hfresh htyped

/-- Wrapped negative control on `k1LaunchOf k1SpecGpu w` (`scope="sys"` → `"gpu"`, `¬ DRF`). -/
theorem k1_neg_scope_gpu (w : CellWrites) {init : DistState}
    (hfresh : K1FreshSignals init) (htyped : K1TypedInputs init) :
    ¬ DRF (k1LaunchOf k1SpecGpu w) init := by
  intro hdrf
  apply k1Raw_neg_scope_gpu w hfresh htyped
  intro sched f run hrace
  obtain ⟨fw, runw, _, hmach⟩ := k1_run_rev k1SpecGpu w run
  rw [← congrArg Machine.history hmach] at hrace
  exact hdrf sched fw runw hrace

/-- Direct negative control on `k1RawLaunchOf k1SpecVolatile w` (mutating every
`semantics="acquire"` to `"volatile"` directly on `References.K1NotifyWait.program`):
reachable S4 payload `DataRace` on `queue_buf[1, 0]` (`¬ DRF`). -/
theorem k1Raw_neg_volatile_wait (w : CellWrites) {init : DistState}
    (hfresh : K1FreshSignals init) (htyped : K1TypedInputs init) :
    ¬ DRF (k1RawLaunchOf k1SpecVolatile w) init :=
  k1Raw_neg_of_param k1SpecVolatile w (.atomic .sys .release) .plain
    (k1Raw_follows_vol w)
    (fun _ _ _ hp => (hp : False))
    hfresh htyped

/-- Wrapped negative control on `k1LaunchOf k1SpecVolatile w` (`semantics="acquire"` → `"volatile"`, `¬ DRF`). -/
theorem k1_neg_volatile_wait (w : CellWrites) {init : DistState}
    (hfresh : K1FreshSignals init) (htyped : K1TypedInputs init) :
    ¬ DRF (k1LaunchOf k1SpecVolatile w) init := by
  intro hdrf
  apply k1Raw_neg_volatile_wait w hfresh htyped
  intro sched f run hrace
  obtain ⟨fw, runw, _, hmach⟩ := k1_run_rev k1SpecVolatile w run
  rw [← congrArg Machine.history hmach] at hrace
  exact hdrf sched fw runw hrace

/-! ## 7. Axiom Cleanliness and Trust Assumption Audit -/

#axiomsClean k1Spec_valid
#axiomsClean k1SpecGpu_valid
#axiomsClean k1SpecVolatile_valid
#axiomsClean k1_sound
#axiomsClean k1Gpu_sound
#axiomsClean k1Vol_sound
#axiomsClean k1_run_sim
#axiomsClean k1_run_rev
#axiomsClean k1_fault_transfer
#axiomsClean k1_complete_iff
#axiomsClean k1Raw_drf
#axiomsClean k1_drf
#axiomsClean k1Raw_no_fault
#axiomsClean k1_no_fault
#axiomsClean k1Raw_post
#axiomsClean k1_post
#axiomsClean k1Raw_can_complete_from_every_prefix
#axiomsClean k1Raw_completes
#axiomsClean k1_completes
#axiomsClean k1_implementsAll_completes
#axiomsClean k1_concrete_witness
#axiomsClean k1Raw_neg_scope_gpu
#axiomsClean k1_neg_scope_gpu
#axiomsClean k1Raw_neg_volatile_wait
#axiomsClean k1_neg_volatile_wait

/--
info: Trust assumptions used by k1_implementsAll_completes:
  none
-/
#guard_msgs in #print_trust_assumptions k1_implementsAll_completes

/--
info: Trust assumptions used by k1Raw_drf:
  none
-/
#guard_msgs in #print_trust_assumptions k1Raw_drf

/--
info: Trust assumptions used by k1Raw_no_fault:
  none
-/
#guard_msgs in #print_trust_assumptions k1Raw_no_fault

/--
info: Trust assumptions used by k1Raw_post:
  none
-/
#guard_msgs in #print_trust_assumptions k1Raw_post

/--
info: Trust assumptions used by k1Raw_completes:
  none
-/
#guard_msgs in #print_trust_assumptions k1Raw_completes

/--
info: Trust assumptions used by k1_concrete_witness:
  none
-/
#guard_msgs in #print_trust_assumptions k1_concrete_witness

/--
info: Trust assumptions used by k1_neg_scope_gpu:
  none
-/
#guard_msgs in #print_trust_assumptions k1_neg_scope_gpu

/--
info: Trust assumptions used by k1Raw_neg_scope_gpu:
  none
-/
#guard_msgs in #print_trust_assumptions k1Raw_neg_scope_gpu

/--
info: Trust assumptions used by k1_neg_volatile_wait:
  none
-/
#guard_msgs in #print_trust_assumptions k1_neg_volatile_wait

/--
info: Trust assumptions used by k1Raw_neg_volatile_wait:
  none
-/
#guard_msgs in #print_trust_assumptions k1Raw_neg_volatile_wait

end VeriTile.Bench.TileScaleTutorials.T01.Correct
