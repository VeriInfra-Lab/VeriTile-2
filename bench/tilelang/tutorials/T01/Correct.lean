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
      ∀ cell v, PutCut.toScalar cell = some v →
        k [some cell] = .ok
          { cur with names := k1PutNames (2 * j.val + 1) (some v) ph (k1ProdBaseNames r.val t.val) } := by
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
      ∀ cell v, PutCut.toScalar cell = some v →
        k [some cell] = .ok
          { cur with names := k1PutNames (2 * j.val + 1) (some v) ph (k1ProdBaseNames r.val t.val) } := by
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
    refine ⟨_, rfl, fun cell v hv => ?_⟩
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
      ∀ cell v, PutCut.toScalar cell = some v →
        k [some cell] = .ok
          { cur with names := k1PutNames (2 * j.val + 1) (some v) ph (k1ConsBaseNames r.val t.val) } := by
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
      ∀ cell v, PutCut.toScalar cell = some v →
        k [some cell] = .ok
          { cur with names := k1PutNames (2 * j.val + 1) (some v) ph (k1ConsBaseNames r.val t.val) } := by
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
    refine ⟨_, rfl, fun cell v hv => ?_⟩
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
        | pos v => by_cases hn : n = `T.address_of <;> simp [Unroll.dstTouchesCell, hn, dstTouchesCell_nil]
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
    cases a <;> cases b <;> simp [Unroll.indicesWriteCell, valueWritesCell_nil, indicesWriteCell_nil]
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
    obtain ⟨kL, hsegL, hkL⟩ := k1_prod_putLoad_step r t iter j ph rest tail
    refine Follows.stepLoad (by rw [Nat.add_assoc, ← hta]; exact hsegL) fun cell hsome => ?_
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
    obtain ⟨kL, hsegL, hkL⟩ := k1_cons_putLoad_step r t iter j ph rest tail
    refine Follows.stepLoad (by rw [Nat.add_assoc, ← hta]; exact hsegL) fun cell hsome => ?_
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
      simp only [loopPlan, loopPlanWith, intBound, h2, h3, hfix, Bind.bind, Except.bind, Pure.pure, Except.pure]; rfl
    have hchk : checkNonLiteralSteps f [⟨`i, .integer 2, .integer 3, .integer 1⟩] = .ok () := rfl
    have hnv : Unroll.natValues `i [[(`i, .integer 2)]] = some [2] := rfl
    unfold Unroll.dynPlan; simp only [hpl, hchk, hnf, hnv, Bool.false_eq_true, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure]
  · have hpl : loopPlan f ⟨.serial, [⟨`i, .integer 3, .integer 4, .integer 1⟩], B⟩ = .ok [[(`i, .integer 3)]] := by
      simp only [loopPlan, loopPlanWith, intBound, h3, h4, hfix, Bind.bind, Except.bind, Pure.pure, Except.pure]; rfl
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
                 (`i, .integer iter.val) :: cur.names } = .ok () :=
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
      tx_eq0_not_sig, hmnS, Option.isSome, Bool.false_eq_true, Bool.true_or, ↓reduceIte, Walk.cond]
    have hrb' : ((stmtFx a.worker (.assign (.variable `queue_offset) (.integer (iter.val % 2)))).run
        (Unroll.enter (cur.frame (.single default)) `i iter.val) >>=
        (stmtFx a.worker (.assign (.variable `queue_repeat) (.integer (iter.val / 2)))).run) =
        .ok { Unroll.enter (cur.frame (.single default)) `i iter.val with
          names := (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
                   (`i, .integer iter.val) :: cur.names } := by
      simpa [k1Rb, stmtsFx, Fx.seq, Fx.ok, except_bind_ok] using hrb
    rw [except_bind_assoc, hrb']
    simp only [Bind.bind, Except.bind]
    rw [k1_eval_tx_eq0 _ 0 (by omega) htx]
    simp only [decide_true, Unroll.walkL]
    rw [Unroll.walkS.eq_def]
    simp only [Unroll.plain, Unroll.stop, Scale.Cursor.site, k1ProdStStmt, ↓reduceIte,
      Walk.leaf, Fx.cond, Fx.ok, List.append_nil, hchkIn, Bind.bind, Except.bind,
      Unroll.iterCont, Macro.rebinds, List.isEmpty, Bool.and_true, Bool.true_or, hss, Unroll.units,
      List.nil_append, hchkOut]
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
                 (`i, .integer iter.val) :: cur.names } = .ok () :=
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
      tx_eq0_not_sig, hmnS, Option.isSome, Bool.false_eq_true, Bool.true_or, ↓reduceIte, Walk.cond]
    have hrb' : ((stmtFx a.worker (.assign (.variable `queue_offset) (.integer (iter.val % 2)))).run
        (Unroll.enter (cur.frame (.single default)) `i iter.val) >>=
        (stmtFx a.worker (.assign (.variable `queue_repeat) (.integer (iter.val / 2)))).run) =
        .ok { Unroll.enter (cur.frame (.single default)) `i iter.val with
          names := (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
                   (`i, .integer iter.val) :: cur.names } := by
      simpa [k1Rb, stmtsFx, Fx.seq, Fx.ok, except_bind_ok] using hrb
    rw [except_bind_assoc, hrb']
    simp only [Bind.bind, Except.bind]
    rw [k1_eval_tx_eq0 _ 0 (by omega) htx]
    simp only [decide_true, Unroll.walkL]
    rw [Unroll.walkS.eq_def]
    simp only [Unroll.plain, Unroll.stop, Scale.Cursor.site, k1ConsStStmt, ↓reduceIte,
      Walk.leaf, Fx.cond, Fx.ok, List.append_nil, hchkIn, Bind.bind, Except.bind,
      Unroll.iterCont, Macro.rebinds, List.isEmpty, Bool.and_true, Bool.true_or, hss, Unroll.units,
      List.nil_append, hchkOut]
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
    tx_eq0_not_sig, hmnW, Option.isSome, Bool.false_eq_true, Bool.true_or, ↓reduceIte, Walk.cond]
  have hmd' : ((stmtFx ctx (.assign (.variable `queue_offset) (.binary .mod (.ident `i) (.integer 2)))).run
      (Unroll.enter f `i iter.val) >>=
      (stmtFx ctx (.assign (.variable `queue_repeat) (.binary .floorDiv (.ident `i) (.integer 2)))).run) =
      .ok { Unroll.enter f `i iter.val with
        names := (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
                 (`i, .integer iter.val) :: f.names } := by
    simpa [stmtsFx, Fx.seq, Fx.ok, except_bind_ok] using hmd
  rw [except_bind_assoc, hmd']
  simp only [Bind.bind, Except.bind]
  rw [k1_eval_tx_eq0 _ t.val t.isLt htx']
  rcases t with ⟨tv, htv⟩
  interval_cases tv
  · simp only [decide_true, ↓reduceIte, Unroll.walkL, List.append_nil] at hchk ⊢
    rw [Unroll.walkS.eq_def]
    simp only [Unroll.plain, Unroll.stop, Scale.Cursor.site, k1ProdWaitStmt, ↓reduceIte,
      Walk.leaf, Fx.cond, Fx.ok, List.nil_append, hchk, Bind.bind, Except.bind]
    rfl
  · simp only [decide_false, ↓reduceIte, Unroll.walkL, List.append_nil] at hchk ⊢
    rw [Unroll.walkS.eq_def]
    simp only [Unroll.plain, Unroll.stop, Scale.Cursor.site, k1SyncStmt, ↓reduceIte,
      Walk.leaf, Fx.cond, Fx.ok, List.nil_append, hchk, Bind.bind, Except.bind]
    rfl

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
    tx_eq0_not_sig, hmnW, Option.isSome, Bool.false_eq_true, Bool.true_or, ↓reduceIte, Walk.cond]
  have hmd' : ((stmtFx ctx (.assign (.variable `queue_offset) (.binary .mod (.ident `i) (.integer 2)))).run
      (Unroll.enter f `i iter.val) >>=
      (stmtFx ctx (.assign (.variable `queue_repeat) (.binary .floorDiv (.ident `i) (.integer 2)))).run) =
      .ok { Unroll.enter f `i iter.val with
        names := (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
                 (`i, .integer iter.val) :: f.names } := by
    simpa [stmtsFx, Fx.seq, Fx.ok, except_bind_ok] using hmd
  rw [except_bind_assoc, hmd']
  simp only [Bind.bind, Except.bind]
  rw [k1_eval_tx_eq0 _ t.val t.isLt htx']
  rcases t with ⟨tv, htv⟩
  interval_cases tv
  · simp only [decide_true, ↓reduceIte, Unroll.walkL, List.append_nil] at hchk ⊢
    rw [Unroll.walkS.eq_def]
    simp only [Unroll.plain, Unroll.stop, Scale.Cursor.site, k1ConsWaitStmt, ↓reduceIte,
      Walk.leaf, Fx.cond, Fx.ok, List.nil_append, hchk, Bind.bind, Except.bind]
    rfl
  · simp only [decide_false, ↓reduceIte, Unroll.walkL, List.append_nil] at hchk ⊢
    rw [Unroll.walkS.eq_def]
    simp only [Unroll.plain, Unroll.stop, Scale.Cursor.site, k1SyncStmt, ↓reduceIte,
      Walk.leaf, Fx.cond, Fx.ok, List.nil_append, hchk, Bind.bind, Except.bind]
    rfl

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
    tx_eq0_not_sig, hmnL, Option.isSome, Bool.false_eq_true, Bool.true_or, ↓reduceIte, Walk.cond]
  have hrb' : ((stmtFx ctx (.assign (.variable `queue_offset) (.integer (iter.val % 2)))).run
      (Unroll.enter f `i iter.val) >>=
      (stmtFx ctx (.assign (.variable `queue_repeat) (.integer (iter.val / 2)))).run) =
      .ok { Unroll.enter f `i iter.val with
        names := (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
                 (`i, .integer iter.val) :: f.names } := by
    simpa [k1Rb, stmtsFx, Fx.seq, Fx.ok, except_bind_ok] using hrb
  rw [except_bind_assoc, hrb']
  simp only [Bind.bind, Except.bind]
  rw [k1_eval_tx_eq0 _ 1 (by omega) htx']
  simp only [decide_false, Unroll.walkL, Walk.leaf, Fx.cond, Fx.ok, hchkNil, Unroll.iterCont]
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
    simp only [Unroll.iterCont, Scale.Cursor.site, k1ProdWaitStmt, Macro.rebinds, List.isEmpty,
      Bool.and_true, Bool.true_or, hss, Unroll.units, List.nil_append, Walk.leaf, hchkOut,
      Bind.bind, Except.bind]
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
    simp only [Unroll.iterCont, Scale.Cursor.site, k1ConsWaitStmt, Macro.rebinds, List.isEmpty,
      Bool.and_true, Bool.true_or, hss, Unroll.units, List.nil_append, Walk.leaf, hchkOut,
      Bind.bind, Except.bind]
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
    simp only [Unroll.iterCont, Scale.Cursor.site, k1SyncStmt, Macro.rebinds, List.isEmpty,
      Bool.and_true, Bool.true_or, hss, Unroll.units, List.nil_append, Walk.leaf, hchkOut,
      Bind.bind, Except.bind]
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
    simp only [Unroll.iterCont, Scale.Cursor.site, k1SyncStmt, Macro.rebinds, List.isEmpty,
      Bool.and_true, Bool.true_or, hss, Unroll.units, List.nil_append, Walk.leaf, hchkOut,
      Bind.bind, Except.bind]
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
      Pure.pure, Except.pure, Functor.map, Except.map, he0, evalScalarInt, evalQueryNat, checkedNat,
      k1ArgsVal, ht2, hlt]
  have hlb : lowerBody (k1ArgsVal r.val pid.val t.val) (k1ParamBody wScope wSem sScope) =
      .ok (k1LoweredBody r.val t.val wScope wSem sScope) := by
    simp only [k1ParamBody, k1LoweredBody, lowerBody, hlb_rank, hlb_nr, hlb_tx,
      Bind.bind, Except.bind, Pure.pure, Except.pure]
    simp [lowerStmt, lowerPlace, lowerScaleQueries, lowerScaleQueriesArgs,
      MemCut.declareRanks, SyncCut.declareThreads, isScaleScalarQuery,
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

/-- Helper: execute the 5 straight-line prelude assignments (`declareRanks`, `declareThreads`,
`rank`, `num_ranks`, `tx`) and enter `if pid < 1` (`pid = 0` or `pid = 1`), producing `k1ProdInitNames`
or `k1ConsInitNames` and arriving at the `T.serial` loop! -/
private theorem k1_prelude_walk (r pid t : Fin 2) (wScope wSem sScope : String)
    (chk : List Statement → Expr.Frame → Except String Unit)
    (hnext :
      let start := k1StartCursor r.val pid.val t.val wScope wSem sScope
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
  have hpref : (stmtsFx (k1ArgsVal r.val pid.val t.val).worker
      [MemCut.declareRanks 2, SyncCut.declareThreads 2,
       .assign (.variable `rank) (.integer r.val),
       .assign (.variable `num_ranks) (.integer 2),
       .assign (.variable `tx) (.integer t.val)]).run (start.frame (.single default)) =
      .ok ⟨.single default,
           (`tx, .integer t.val) :: (`num_ranks, .integer 2) :: (`rank, .integer r.val) ::
           (SyncCut.threadsName, .integer 2) :: (MemCut.ranksName, .integer 2) ::
           (`pid, .integer pid.val) :: (k1ArgsVal r.val pid.val t.val).tensors,
           k1Fixed, none⟩ := by
    change (stmtsFx (k1ArgsVal r.val pid.val t.val).worker
      [MemCut.declareRanks 2, SyncCut.declareThreads 2,
       .assign (.variable `rank) (.integer r.val),
       .assign (.variable `num_ranks) (.integer 2),
       .assign (.variable `tx) (.integer t.val)]).run
      ⟨.single default, start.names, k1Fixed, none⟩ = _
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
    simp only [stmtsFx, stmtFx, stepFx, MemCut.declareRanks, SyncCut.declareThreads,
      Fx.seq, Fx.ok, Bind.bind, Except.bind]
    rw [hs1]; dsimp only; rw [hs2]; dsimp only; rw [hs3]; dsimp only; rw [hs4]; dsimp only; rw [hs5]; rfl
  have hbr := k1_eval_pid_lt1 r pid t
  have hstepP : ∀ (r' t' : Fin 2),
      (stmtFx (k1ArgsVal r'.val 0 t'.val).worker
        (.assign (.variable `peer_rank)
          (.binary .mod (.binary .add (.ident `rank) (.integer 1)) (.ident `num_ranks)))).run
        ⟨.single default,
         (`tx, .integer t'.val) :: (`num_ranks, .integer 2) :: (`rank, .integer r'.val) ::
         (SyncCut.threadsName, .integer 2) :: (MemCut.ranksName, .integer 2) ::
         (`pid, .integer 0) :: (k1ArgsVal r'.val 0 t'.val).tensors,
         k1Fixed, none⟩ =
      .ok ⟨.single default, k1ProdInitNames r'.val t'.val, k1Fixed, none⟩ := by
    intro r' t'
    have he : Expr.eval
        ⟨.single default,
         (`tx, .integer t'.val) :: (`num_ranks, .integer 2) :: (`rank, .integer r'.val) ::
         (SyncCut.threadsName, .integer 2) :: (MemCut.ranksName, .integer 2) ::
         (`pid, .integer 0) :: (k1ArgsVal r'.val 0 t'.val).tensors,
         k1Fixed, none⟩
        (.binary .mod (.binary .add (.ident `rank) (.integer 1)) (.ident `num_ranks)) =
        .ok (.integer ((r'.val + 1) % 2)) := by
      rcases r' with ⟨rv, hrv⟩
      interval_cases rv <;> simp [Expr.eval, List.lookup, Bind.bind, Except.bind, Pure.pure, Except.pure] <;> rfl
    simp only [stmtFx, stepFx, Expr.step, he, Bind.bind, Except.bind]
    unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.assign
    have hnf : ¬ (`peer_rank ∈ k1Fixed) := by decide
    have hlu : ((`tx, Expr.Scalar.integer t'.val) :: (`num_ranks, .integer 2) :: (`rank, .integer r'.val) ::
         (SyncCut.threadsName, .integer 2) :: (MemCut.ranksName, .integer 2) ::
         (`pid, .integer 0) :: (k1ArgsVal r'.val 0 t'.val).tensors).lookup `peer_rank = none := rfl
    simp [hnf, hlu]; rfl
  have hstepC : ∀ (r' t' : Fin 2),
      (stmtFx (k1ArgsVal r'.val 1 t'.val).worker
        (.assign (.variable `cid) (.binary .sub (.ident `pid) (.integer 1)))).run
        ⟨.single default,
         (`tx, .integer t'.val) :: (`num_ranks, .integer 2) :: (`rank, .integer r'.val) ::
         (SyncCut.threadsName, .integer 2) :: (MemCut.ranksName, .integer 2) ::
         (`pid, .integer 1) :: (k1ArgsVal r'.val 1 t'.val).tensors,
         k1Fixed, none⟩ =
      .ok ⟨.single default, k1ConsInitNames r'.val t'.val, k1Fixed, none⟩ := by
    intro r' t'
    have he : Expr.eval
        ⟨.single default,
         (`tx, .integer t'.val) :: (`num_ranks, .integer 2) :: (`rank, .integer r'.val) ::
         (SyncCut.threadsName, .integer 2) :: (MemCut.ranksName, .integer 2) ::
         (`pid, .integer 1) :: (k1ArgsVal r'.val 1 t'.val).tensors,
         k1Fixed, none⟩
        (.binary .sub (.ident `pid) (.integer 1)) = .ok (.integer 0) := by
      simp [Expr.eval, List.lookup, SyncCut.threadsName, MemCut.ranksName,
        Bind.bind, Except.bind, Pure.pure, Except.pure]; rfl
    simp only [stmtFx, stepFx, Expr.step, he, Bind.bind, Except.bind]
    unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.assign
    have hnf : ¬ (`cid ∈ k1Fixed) := by decide
    have hlu : ((`tx, Expr.Scalar.integer t'.val) :: (`num_ranks, .integer 2) :: (`rank, .integer r'.val) ::
         (SyncCut.threadsName, .integer 2) :: (MemCut.ranksName, .integer 2) ::
         (`pid, .integer 1) :: (k1ArgsVal r'.val 1 t'.val).tensors).lookup `cid = none := rfl
    simp [hnf, hlu]; rfl
  simp only [start, k1StartCursor, k1LoweredBody, Unroll.walkL]
  rw [Unroll.walkS.eq_def]; simp only [Unroll.plain, Unroll.stop, Scale.Cursor.site, Unroll.unitHead?.eq_def,
    Unroll.dynamicCells?, Macro.anyNested, MemCut.declareRanks, Bool.false_or, Option.isSome, Bool.false_eq_true, ↓reduceIte, Walk.seq, Walk.fx]
  rw [Unroll.walkS.eq_def]; simp only [Unroll.plain, Unroll.stop, Scale.Cursor.site, Unroll.unitHead?.eq_def,
    Unroll.dynamicCells?, Macro.anyNested, SyncCut.declareThreads, Bool.false_or, Option.isSome, Bool.false_eq_true, ↓reduceIte, Walk.seq, Walk.fx]
  rw [Unroll.walkS.eq_def]; simp only [Unroll.plain, Unroll.stop, Scale.Cursor.site, Unroll.unitHead?.eq_def,
    Unroll.dynamicCells?, Macro.anyNested, Bool.false_or, Option.isSome, Bool.false_eq_true, ↓reduceIte, Walk.seq, Walk.fx]
  rw [Unroll.walkS.eq_def]; simp only [Unroll.plain, Unroll.stop, Scale.Cursor.site, Unroll.unitHead?.eq_def,
    Unroll.dynamicCells?, Macro.anyNested, Bool.false_or, Option.isSome, Bool.false_eq_true, ↓reduceIte, Walk.seq, Walk.fx]
  rw [Unroll.walkS.eq_def]; simp only [Unroll.plain, Unroll.stop, Scale.Cursor.site, Unroll.unitHead?.eq_def,
    Unroll.dynamicCells?, Macro.anyNested, Bool.false_or, Option.isSome, Bool.false_eq_true, ↓reduceIte, Walk.seq, Walk.fx]
  have hbrStop : Unroll.stop [`signal_buf] (.branch (.binary .lt (.ident `pid) (.integer 1))
      [.assign (.variable `peer_rank) (.binary .mod (.binary .add (.ident `rank) (.integer 1)) (.ident `num_ranks)),
       .loop [`i] `T.serial [.pos (.ident `pid), .pos (.integer 4), .pos (.integer 1)]
         (k1ProdLoopBody wScope wSem sScope)]
      [.assign (.variable `cid) (.binary .sub (.ident `pid) (.integer 1)),
       .loop [`i] `T.serial [.pos (.ident `cid), .pos (.integer 4), .pos (.integer 1)]
         (k1ConsLoopBody wScope wSem sScope)]) = Bool.false := by
    unfold Unroll.stop; rw [Unroll.unitHead?.eq_def]; rfl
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
  rw [Unroll.walkS.eq_def]; simp only [hbrStop, hbrNest, Bool.false_eq_true, ↓reduceIte, Walk.cond]
  have hpref' :
      ((stmtFx (k1ArgsVal r.val pid.val t.val).worker (.assign (.variable MemCut.ranksName) (.integer 2))).run
        (start.frame (.single default)) >>= fun x1 =>
       (stmtFx (k1ArgsVal r.val pid.val t.val).worker (.assign (.variable SyncCut.threadsName) (.integer 2))).run x1 >>= fun x2 =>
       (stmtFx (k1ArgsVal r.val pid.val t.val).worker (.assign (.variable `rank) (.integer r.val))).run x2 >>= fun x3 =>
       (stmtFx (k1ArgsVal r.val pid.val t.val).worker (.assign (.variable `num_ranks) (.integer 2))).run x3 >>= fun x4 =>
       (stmtFx (k1ArgsVal r.val pid.val t.val).worker (.assign (.variable `tx) (.integer t.val))).run x4) =
      .ok ⟨.single default,
           (`tx, .integer t.val) :: (`num_ranks, .integer 2) :: (`rank, .integer r.val) ::
           (SyncCut.threadsName, .integer 2) :: (MemCut.ranksName, .integer 2) ::
           (`pid, .integer pid.val) :: (k1ArgsVal r.val pid.val t.val).tensors,
           k1Fixed, none⟩ := by
    simpa [stmtsFx, Fx.seq, Fx.ok, MemCut.declareRanks, SyncCut.declareThreads, except_bind_ok] using hpref
  have hbind5 : ∀ {α β : Type} (e1 : Except String α) (f2 f3 f4 f5 : α → Except String α) (k : α → Except String β),
      (e1 >>= fun x1 => f2 x1 >>= fun x2 => f3 x2 >>= fun x3 => f4 x3 >>= fun x4 => f5 x4 >>= k) =
      ((e1 >>= fun x1 => f2 x1 >>= fun x2 => f3 x2 >>= fun x3 => f4 x3 >>= f5) >>= k) := by
    intro _ _ e1 f2 f3 f4 f5 k
    simp only [except_bind_assoc]
  rw [hbind5]
  change ((stmtFx (k1ArgsVal r.val pid.val t.val).worker (.assign (.variable MemCut.ranksName) (.integer 2))).run
      (start.frame (.single default)) >>= _) >>= _ = _
  rw [hpref']
  simp only [Bind.bind, Except.bind, hbr]
  dsimp only [start, ns] at hnext ⊢
  clear hpref hpref' start ns
  rcases pid with ⟨pv, hpv⟩
  interval_cases pv
  · simp only [decide_true, Unroll.walkL, List.append_nil, Nat.cast_zero]
    rw [Unroll.walkS.eq_def]; simp only [Unroll.plain, Unroll.stop, Scale.Cursor.site, Unroll.unitHead?.eq_def,
      Unroll.dynamicCells?, Macro.anyNested, Bool.false_or, Option.isSome, Bool.false_eq_true, ↓reduceIte, Walk.seq, Walk.fx,
      Bind.bind, Except.bind, hstepP r t]
    simpa [Unroll.walkL] using hnext
  · simp only [Unroll.walkL, List.append_nil, Nat.cast_one]
    rw [Unroll.walkS.eq_def]; simp only [Unroll.plain, Unroll.stop, Scale.Cursor.site, Unroll.unitHead?.eq_def,
      Unroll.dynamicCells?, Macro.anyNested, Bool.false_or, Option.isSome, Bool.false_eq_true, ↓reduceIte, Walk.seq, Walk.fx,
      Bind.bind, Except.bind, hstepC r t]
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
    dsimp only [B] at hstopL hdynL hdpL
    rw [walkS_loop]
    simp only [Unroll.plain, hstopL, Bool.false_eq_true, ↓reduceIte, hdynL, Walk.cond, Fx.cond,
      hdpL, Unroll.dynK, Unroll.scopeW, Bind.bind, Except.bind, hwb0]
    simp only [Unroll.iterCont, Scale.Cursor.site, k1ProdWaitStmt, Macro.rebinds, List.isEmpty,
      Bool.and_true, Bool.true_or, hss0, List.append_nil, Walk.leaf, hchkOut0,
      Bind.bind, Except.bind]
    rfl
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
    dsimp only [B] at hstopL hdynL hdpL
    rw [walkS_loop]
    simp only [Unroll.plain, hstopL, Bool.false_eq_true, ↓reduceIte, hdynL, Walk.cond, Fx.cond,
      hdpL, Unroll.dynK, Unroll.scopeW, Bind.bind, Except.bind, hwb0]
    simp only [Unroll.iterCont, Scale.Cursor.site, k1ConsWaitStmt, Macro.rebinds, List.isEmpty,
      Bool.and_true, Bool.true_or, hss0, List.append_nil, Walk.leaf, hchkOut0,
      Bind.bind, Except.bind]
    rfl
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
    dsimp only [B] at hstopL hdynL hdpL
    rw [walkS_loop]
    simp only [Unroll.plain, hstopL, Bool.false_eq_true, ↓reduceIte, hdynL, Walk.cond, Fx.cond,
      hdpL, Unroll.dynK, Unroll.scopeW, Bind.bind, Except.bind, hwb0]
    simp only [Unroll.iterCont, Scale.Cursor.site, k1SyncStmt, Macro.rebinds, List.isEmpty,
      Bool.and_true, Bool.true_or, hss0, List.append_nil, Walk.leaf, hchkOut0,
      Bind.bind, Except.bind]
    rfl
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
    simp only [Fin.val_zero, Fin.val_one, Nat.one_ne_zero, ↓reduceIte, Unroll.walkL]
    dsimp only [B] at hstopL hdynL hdpL
    rw [walkS_loop]
    simp only [Unroll.plain, hstopL, Bool.false_eq_true, ↓reduceIte, hdynL, Walk.cond, Fx.cond,
      hdpL, Unroll.dynK, Unroll.scopeW, Bind.bind, Except.bind, hwb0]
    simp only [Unroll.iterCont, Scale.Cursor.site, k1SyncStmt, Macro.rebinds, List.isEmpty,
      Bool.and_true, Bool.true_or, hss0, List.append_nil, Walk.leaf, hchkOut0,
      Bind.bind, Except.bind]
    rfl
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
    simp only [k1RawLaunchOf, Unroll.threadLaunchWith, Unroll.threadLaunchLibWith, hthr,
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

end VeriTile.Bench.TileScaleTutorials.T01.Correct

