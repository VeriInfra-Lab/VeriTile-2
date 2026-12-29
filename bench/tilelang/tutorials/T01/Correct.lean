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
shared across BOTH producer and consumer CTAs, BOTH threads `t ∈ {0, 1}`, BOTH barrier sites! -/
private theorem k1_sync_step (r pid t : Fin 2) (iter : Fin 4) (ph : Nat)
    (rest tail : List Statement)
    (base : List (Name × Expr.Scalar))
    (huser : Unroll.userNames base = base)
    (hlow : Unroll.loweringNames base = [])
    (hph0 : base.lookup SyncCut.phaseName = none)
    (hlu1 : base.lookup `queue_offset = none)
    (hlu2 : base.lookup `queue_repeat = none) :
    let a := k1ArgsVal r.val pid.val t.val
    let cur : Scale.Cursor :=
      { names := k1PhaseNames ph ++ base, fixed := k1Fixed, floats := none,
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
  have hlu1' : cur.names.lookup `queue_offset = none := by
    rw [show cur.names = k1PhaseNames ph ++ base from rfl,
      k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; exact hlu1
  have hlu2' : cur.names.lookup `queue_repeat = none := by
    rw [show cur.names = k1PhaseNames ph ++ base from rfl,
      k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; exact hlu2
  have hrb := run_k1Rb (ctx := a.worker) (f := cur.frame (.single default)) iter.isLt rfl rfl rfl hlu1' hlu2'
  have hcutEq := Unroll.cutInWith_unit Cursor.resolveCutWithPutBlock a.worker k1SignalRegion
    (p := cur) (f := cur.frame (.single default))
    (s := Unroll.unit `i iter.val (k1Rb iter.val ++ k1SyncStmt :: rest)) (ss := tail)
    rfl rfl hunit (by simp [Unroll.unitHead?.eq_def, k1SyncStmt]) rfl hrb
  have hthr : SyncCut.threadsOf
      ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
       (`i, .integer iter.val) :: cur.names) = .ok 2 := by
    have h := k1PhaseNames_threadsOf ph base
    unfold SyncCut.threadsOf at h ⊢
    simpa [cur, SyncCut.threadsName, List.lookup] using h
  have hph : SyncCut.phaseOf
      ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
       (`i, .integer iter.val) :: cur.names) = .ok ph := by
    have h := k1PhaseNames_phaseOf ph base hph0
    unfold SyncCut.phaseOf at h ⊢
    simpa [cur, SyncCut.phaseName, List.lookup] using h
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
      have hL : Unroll.loweringNames (k1PhaseNames ph ++ base) = k1PhaseNames ph :=
        k1PhaseNames_loweringNames ph base hlow
      have hU : Unroll.userNames (k1PhaseNames ph ++ base) = base :=
        k1PhaseNames_userNames ph base huser
      change Except.ok {
        names := (SyncCut.phaseName, .integer (ph + 1)) ::
          Unroll.loweringNames (k1PhaseNames ph ++ base) ++ Unroll.userNames (k1PhaseNames ph ++ base),
        fixed := k1Fixed, floats := none,
        todo := Unroll.unit `i iter.val (k1Rb iter.val ++
          (if ph % 2 = 0 then k1SyncStmt :: rest else rest)) :: tail,
        signals := [`signal_buf], pending := none, terminal := none } = Except.ok nextCur
      rw [hL, hU]
      by_cases hp : ph % 2 = 0 <;> simp [nextCur, nextTodo, cur, k1PhaseNames, hp]
    · rfl
    · rfl
    · intro h; simp [Scale.Cursor.barrierNext, SyncCut.phaseName] at h
    · simp [Unroll.userNames, Scale.Cursor.barrierNext, SyncCut.phaseName, isLoweringName]
    · simp only [Scale.Cursor.barrierNext, Unroll.loweringNames, List.filter_cons,
        SyncCut.phaseName, isLoweringName, cur]
      have hL : Unroll.loweringNames (k1PhaseNames ph ++ base) = k1PhaseNames ph :=
        k1PhaseNames_loweringNames ph base hlow
      change ((SyncCut.phaseName, Expr.Scalar.integer (ph + 1)) ::
        Unroll.loweringNames (k1PhaseNames ph ++ base)).all (fun p => Unroll.isNonRegion p.2) = Bool.true
      rw [hL]
      simpa [Unroll.isNonRegion] using k1PhaseNames_nonRegion ph
  obtain ⟨k, hcut, hk⟩ := hcut
  exact ⟨k, unit_stop_step rfl rfl rfl (anyNested_k1Rb rfl) (stop_k1Rb (by omega) rfl rfl rfl) hcut, hk⟩

/-- Producer `T.wait_eq` step (`t = 0`), parameterized by `(wScope, wSem)`. -/
private theorem k1_prod_wait_step (r : Fin 2) (iter : Fin 4) (ph : Nat)
    (wScope wSem : String) (wm : Dist.Mode)
    (hlw : ∀ ag p v, Comm.lowerWait .eq wScope wSem { MemCut.args ag p with value := v } =
      some (.events [.wait (.word p) .eq v wm]))
    (rest tail : List Statement) :
    let a := k1ArgsVal r.val 0 0
    let cur : Scale.Cursor :=
      { names := k1PhaseNames ph ++ k1ProdBaseNames r.val 0, fixed := k1Fixed, floats := none,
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
  have hlu1' : cur.names.lookup `queue_offset = none := by
    rw [show cur.names = k1PhaseNames ph ++ k1ProdBaseNames r.val 0 from rfl,
      k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
  have hlu2' : cur.names.lookup `queue_repeat = none := by
    rw [show cur.names = k1PhaseNames ph ++ k1ProdBaseNames r.val 0 from rfl,
      k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
  have hrb := run_k1Rb (ctx := a.worker) (f := cur.frame (.single default)) iter.isLt rfl rfl rfl hlu1' hlu2'
  have hcutEq := Unroll.cutInWith_unit Cursor.resolveCutWithPutBlock a.worker k1SignalRegion
    (p := cur) (f := cur.frame (.single default))
    (s := Unroll.unit `i iter.val (k1Rb iter.val ++ k1ProdWaitStmt wScope wSem :: rest)) (ss := tail)
    rfl rfl hunit (by simp [Unroll.unitHead?.eq_def, k1ProdWaitStmt]) rfl hrb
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
  have hlw' := hlw a.threadAgent (sigAddr peer (iter.val % 2)) (iter.val / 2 * 2)
  have hcut : ∃ k, Unroll.cutInWithPutBlock a.worker k1SignalRegion cur (cur.frame (.single default)) =
      .ok (.emitGroup ⟨a.threadAgent, .wait (.word (sigAddr peer (iter.val % 2))) .eq (iter.val / 2 * 2) wm, .noValue⟩ [] k) ∧
      ∀ vs, k vs = .ok nextCur := by
    unfold Unroll.cutInWithPutBlock
    rw [hcutEq]
    have hrc : ∀ q ag, Cursor.resolveCutWithPutBlock q (k1ProdWaitStmt wScope wSem) ag k1SignalRegion =
        Cursor.resolveCut q (k1ProdWaitStmt wScope wSem) ag k1SignalRegion := fun _ _ => rfl
    rw [hrc]
    have hbind : TileSignature.binds ⟨[`value, `expected, `peer, `scope, `semantics], 2, 5⟩
        [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
         .pos (.binary .mul (.ident `queue_repeat) (.integer 2)),
         .keyword `peer (.ident `peer_rank),
         .keyword `scope (.string wScope),
         .keyword `semantics (.string wSem)] = Bool.true := rfl
    have hkw : (([.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
         .pos (.binary .mul (.ident `queue_repeat) (.integer 2)),
         .keyword `peer (.ident `peer_rank),
         .keyword `scope (.string wScope),
         .keyword `semantics (.string wSem)].drop 3).all
        fun | Argument.keyword .. => Bool.true | _ => Bool.false) = Bool.true := rfl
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
    unfold k1ProdWaitStmt Cursor.resolveCut Cursor.resolveWait
    simp only [hbind, hkw, hvn, hsa0, hsa1, hsa2, hsa3, hsa4, Scale.Cursor.start, Scale.Cursor.frame,
      Bool.and_true, ↓reduceIte, ScaleArgs.worker_agent, WaitCut.strings, hsrc, Option.getD,
      k1SignalRegion, Bind.bind, Except.bind, Pure.pure, Except.pure, Functor.map, Except.map]
    unfold_private VeriTile.TileLang.Scale.Cursor VeriTile.TileLang.Scale.Cursor.wordAt
    fin_cases r <;> fin_cases iter
    all_goals
      dsimp only [Fin.val_zero, Fin.val_one, Fin.val_two, Fin.mk_zero, Fin.mk_one, peer] at hlw' hluSig hluPeer hrks ⊢
      have hev1 : Expr.eval (Expr.Frame.mk (DistState.single default)
          ((`queue_repeat, .integer _) :: (`queue_offset, .integer _) :: (`i, .integer _) :: cur.names)
          (Unroll.enter { memory := DistState.single default, names := cur.names, fixed := cur.fixed } `i _).fixed
          none) (.binary .mul (.ident `queue_repeat) (.integer 2)) = .ok (.integer _) := rfl
      have hsub : Expr.subscripts (Expr.Frame.mk (DistState.single default)
          ((`queue_repeat, .integer _) :: (`queue_offset, .integer _) :: (`i, .integer _) :: cur.names)
          (Unroll.enter { memory := DistState.single default, names := cur.names, fixed := cur.fixed } `i _).fixed
          none) [.atIndex (.ident `queue_offset)] = .ok [.point _] := rfl
      have hpe : Cursor.peArg (Scale.Cursor.mk
          ((`queue_repeat, .integer _) :: (`queue_offset, .integer _) :: (`i, .integer _) :: cur.names)
          (Unroll.enter { memory := DistState.single default, names := cur.names, fixed := cur.fixed } `i _).fixed
          none rest cur.signals none none) (some (.ident `peer_rank)) = .ok (some _) := by
        simp only [Cursor.peArg, Scale.Cursor.frame, Expr.eval, hluPeer, Bind.bind, Except.bind, Pure.pure, Except.pure]
      simp only [hev1, hsub, hluSig, hpe, WaitCut.threshold, MemCut.peer, hrks, Scale.Cursor.frame,
        Bind.bind, Except.bind, Pure.pure, Except.pure, ↓reduceIte]
      have hsel : Expr.Region.select ⟨⟨.global _, bufReg `signal_buf, 0⟩, Expr.denseAxes [2], .int, Bool.false⟩ [.point _] =
          .ok ⟨sigAddr _ _, [], .int, Bool.false⟩ := rfl
      simp only [hsel, sigAddr, MemCut.peer, hrks, ScaleArgs.threadAgent, ScaleArgs.warpIdx,
        ScaleArgs.linearThreadIdx, warpSize, k1ArgsVal, hlw', ↓reduceIte] at hlw' ⊢
      refine ⟨_, rfl, fun vs => ?_⟩
      dsimp only [Function.comp]
      exact exitAt_same rfl rfl rfl
  obtain ⟨k, hcut, hk⟩ := hcut
  exact ⟨k, unit_stop_step rfl rfl rfl (anyNested_k1Rb rfl) (stop_k1Rb (by omega) rfl rfl rfl) hcut, hk⟩

/-- Consumer `T.wait_eq` step (`t = 0`), parameterized by `(wScope, wSem)`. -/
private theorem k1_cons_wait_step (r : Fin 2) (iter : Fin 4) (ph : Nat)
    (wScope wSem : String) (wm : Dist.Mode)
    (hlw : ∀ ag p v, Comm.lowerWait .eq wScope wSem { MemCut.args ag p with value := v } =
      some (.events [.wait (.word p) .eq v wm]))
    (rest tail : List Statement) :
    let a := k1ArgsVal r.val 1 0
    let cur : Scale.Cursor :=
      { names := k1PhaseNames ph ++ k1ConsBaseNames r.val 0, fixed := k1Fixed, floats := none,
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
  have hlu1' : cur.names.lookup `queue_offset = none := by
    rw [show cur.names = k1PhaseNames ph ++ k1ConsBaseNames r.val 0 from rfl,
      k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
  have hlu2' : cur.names.lookup `queue_repeat = none := by
    rw [show cur.names = k1PhaseNames ph ++ k1ConsBaseNames r.val 0 from rfl,
      k1PhaseNames_lookup_other (by decide) (by decide) (by decide)]; rfl
  have hrb := run_k1Rb (ctx := a.worker) (f := cur.frame (.single default)) iter.isLt rfl rfl rfl hlu1' hlu2'
  have hcutEq := Unroll.cutInWith_unit Cursor.resolveCutWithPutBlock a.worker k1SignalRegion
    (p := cur) (f := cur.frame (.single default))
    (s := Unroll.unit `i iter.val (k1Rb iter.val ++ k1ConsWaitStmt wScope wSem :: rest)) (ss := tail)
    rfl rfl hunit (by simp [Unroll.unitHead?.eq_def, k1ConsWaitStmt]) rfl hrb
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
  have hlw' := hlw a.threadAgent (sigAddr r.val (iter.val % 2)) (iter.val / 2 * 2 + 1)
  have hcut : ∃ k, Unroll.cutInWithPutBlock a.worker k1SignalRegion cur (cur.frame (.single default)) =
      .ok (.emitGroup ⟨a.threadAgent, .wait (.word (sigAddr r.val (iter.val % 2))) .eq (iter.val / 2 * 2 + 1) wm, .noValue⟩ [] k) ∧
      ∀ vs, k vs = .ok nextCur := by
    unfold Unroll.cutInWithPutBlock
    rw [hcutEq]
    have hrc : ∀ q ag, Cursor.resolveCutWithPutBlock q (k1ConsWaitStmt wScope wSem) ag k1SignalRegion =
        Cursor.resolveCut q (k1ConsWaitStmt wScope wSem) ag k1SignalRegion := fun _ _ => rfl
    rw [hrc]
    have hbind : TileSignature.binds ⟨[`value, `expected, `peer, `scope, `semantics], 2, 5⟩
        [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
         .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1)),
         .keyword `peer (.neg (.integer 1)),
         .keyword `scope (.string wScope),
         .keyword `semantics (.string wSem)] = Bool.true := rfl
    have hkw : ([.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
         .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1)),
         .keyword `peer (.neg (.integer 1)),
         .keyword `scope (.string wScope),
         .keyword `semantics (.string wSem)].drop 3).all
        (fun | Argument.keyword .. => Bool.true | _ => Bool.false) = Bool.true := rfl
    have hvn : (Params.valueNames (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1))).isEmpty = Bool.true := rfl
    have hsa0 : scaleArg? [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
         .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1)),
         .keyword `peer (.neg (.integer 1)), .keyword `scope (.string wScope),
         .keyword `semantics (.string wSem)] `value 0 =
        some (.index `signal_buf [.atIndex (.ident `queue_offset)]) := rfl
    have hsa1 : scaleArg? [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
         .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1)),
         .keyword `peer (.neg (.integer 1)), .keyword `scope (.string wScope),
         .keyword `semantics (.string wSem)] `expected 1 =
        some (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1)) := rfl
    have hsa2 : scaleArg? [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
         .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1)),
         .keyword `peer (.neg (.integer 1)), .keyword `scope (.string wScope),
         .keyword `semantics (.string wSem)] `peer 2 =
        some (.neg (.integer 1)) := rfl
    have hsa3 : scaleArg? [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
         .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1)),
         .keyword `peer (.neg (.integer 1)), .keyword `scope (.string wScope),
         .keyword `semantics (.string wSem)] `scope 3 =
        some (.string wScope) := rfl
    have hsa4 : scaleArg? [.pos (.index `signal_buf [.atIndex (.ident `queue_offset)]),
         .pos (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1)),
         .keyword `peer (.neg (.integer 1)), .keyword `scope (.string wScope),
         .keyword `semantics (.string wSem)] `semantics 4 =
        some (.string wSem) := rfl
    unfold k1ConsWaitStmt Cursor.resolveCut Cursor.resolveWait
    simp only [hbind, hkw, hvn, hsa0, hsa1, hsa2, hsa3, hsa4, Scale.Cursor.start, Scale.Cursor.frame,
      Bool.and_true, ↓reduceIte, ScaleArgs.worker_agent, WaitCut.strings, hsrc, Option.getD,
      k1SignalRegion, Bind.bind, Except.bind, Pure.pure, Except.pure, Functor.map, Except.map]
    unfold_private VeriTile.TileLang.Scale.Cursor VeriTile.TileLang.Scale.Cursor.wordAt
    fin_cases r <;> fin_cases iter
    all_goals
      dsimp only [Fin.val_zero, Fin.val_one, Fin.val_two, Fin.mk_zero, Fin.mk_one] at hlw' hluSig ⊢
      have hev1 : Expr.eval (Expr.Frame.mk (DistState.single default)
          ((`queue_repeat, .integer _) :: (`queue_offset, .integer _) :: (`i, .integer _) :: cur.names)
          (Unroll.enter { memory := DistState.single default, names := cur.names, fixed := cur.fixed } `i _).fixed
          none) (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1)) = .ok (.integer _) := rfl
      have hsub : Expr.subscripts (Expr.Frame.mk (DistState.single default)
          ((`queue_repeat, .integer _) :: (`queue_offset, .integer _) :: (`i, .integer _) :: cur.names)
          (Unroll.enter { memory := DistState.single default, names := cur.names, fixed := cur.fixed } `i _).fixed
          none) [.atIndex (.ident `queue_offset)] = .ok [.point _] := rfl
      have hpe : Cursor.peArg (Scale.Cursor.mk
          ((`queue_repeat, .integer _) :: (`queue_offset, .integer _) :: (`i, .integer _) :: cur.names)
          (Unroll.enter { memory := DistState.single default, names := cur.names, fixed := cur.fixed } `i _).fixed
          none rest cur.signals none none) (some (.neg (.integer 1))) = .ok (some (-1)) := rfl
      simp only [hev1, hsub, hluSig, hpe, WaitCut.threshold, MemCut.peer, Scale.Cursor.frame,
        Bind.bind, Except.bind, Pure.pure, Except.pure, ↓reduceIte]
      have hsel : Expr.Region.select ⟨⟨.global _, bufReg `signal_buf, 0⟩, Expr.denseAxes [2], .int, Bool.false⟩ [.point _] =
          .ok ⟨sigAddr _ _, [], .int, Bool.false⟩ := rfl
      simp only [hsel, sigAddr, MemCut.peer, ScaleArgs.threadAgent, ScaleArgs.warpIdx,
        ScaleArgs.linearThreadIdx, warpSize, k1ArgsVal, hlw', ↓reduceIte] at hlw' ⊢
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
        Cursor.resolveCut q (k1ProdStStmt sScope) ag k1SignalRegion := fun _ _ => rfl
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
    unfold k1ProdStStmt Cursor.resolveCut Cursor.resolveSt
    simp only [hbind, hvn, hsa0, hsa1, hsa2, hsa3, hsa4, hsa5, Scale.Cursor.start, Scale.Cursor.frame,
      ↓reduceIte, ScaleArgs.worker_agent, hsrc, Option.getD, MemCut.naLiteral, Scale.Cursor.memCell,
      Bind.bind, Except.bind, Pure.pure, Except.pure, Functor.map, Except.map]
    fin_cases r <;> fin_cases iter
    all_goals
      dsimp only [Fin.val_zero, Fin.val_one, Fin.val_two, Fin.mk_zero, Fin.mk_one, peer] at hluSig hluPeer hrks ⊢
      have hev1 : Expr.eval (Expr.Frame.mk (DistState.single default)
          ((`queue_repeat, .integer _) :: (`queue_offset, .integer _) :: (`i, .integer _) :: cur.names)
          (Unroll.enter { memory := DistState.single default, names := cur.names, fixed := cur.fixed } `i _).fixed
          none) (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 1)) = .ok (.integer _) := rfl
      have hsub : Expr.subscripts (Expr.Frame.mk (DistState.single default)
          ((`queue_repeat, .integer _) :: (`queue_offset, .integer _) :: (`i, .integer _) :: cur.names)
          (Unroll.enter { memory := DistState.single default, names := cur.names, fixed := cur.fixed } `i _).fixed
          none) [.atIndex (.ident `queue_offset)] = .ok [.point _] := rfl
      have hpe : Cursor.peArg (Scale.Cursor.mk
          ((`queue_repeat, .integer _) :: (`queue_offset, .integer _) :: (`i, .integer _) :: cur.names)
          (Unroll.enter { memory := DistState.single default, names := cur.names, fixed := cur.fixed } `i _).fixed
          none [] cur.signals none none) (some (.ident `peer_rank)) = .ok (some _) := by
        simp only [Cursor.peArg, Scale.Cursor.frame, Expr.eval, hluPeer, Bind.bind, Except.bind, Pure.pure, Except.pure]
      have hsel : Expr.Region.select ⟨⟨.global _, bufReg `signal_buf, 0⟩, Expr.denseAxes [2], .int, Bool.false⟩ [.point _] =
          .ok ⟨sigAddr _ _, [], .int, Bool.false⟩ := rfl
      simp only [hev1, hsub, hluSig, hsel, hpe, MemCut.peer, hrks, MemCut.signalCell,
        Scale.Cursor.frame, ScaleArgs.threadAgent, ScaleArgs.warpIdx, ScaleArgs.linearThreadIdx, warpSize,
        k1ArgsVal, sigAddr, hsm, Bind.bind, Except.bind, Pure.pure, Except.pure, ↓reduceIte]
      refine ⟨_, rfl, fun vs => ?_⟩
      dsimp only [Function.comp]
      have := exitAt_same (f := cur.frame (.single default))
        (g := { Unroll.enter (cur.frame (.single default)) `i _ with
          names := (`queue_repeat, .integer _) :: (`queue_offset, .integer _) ::
            (`i, .integer _) :: cur.names })
        (i := `i) (v := _) (Rb := k1Rb _) (ss := tail) rfl rfl rfl
      simpa [nextCur, cur, List.append_nil] using this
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
        Cursor.resolveCut q (k1ConsStStmt sScope) ag k1SignalRegion := fun _ _ => rfl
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
    unfold k1ConsStStmt Cursor.resolveCut Cursor.resolveSt
    simp only [hbind, hvn, hsa0, hsa1, hsa2, hsa3, hsa4, hsa5, Scale.Cursor.start, Scale.Cursor.frame,
      ↓reduceIte, ScaleArgs.worker_agent, hsrc, Option.getD, MemCut.naLiteral, Scale.Cursor.memCell,
      Bind.bind, Except.bind, Pure.pure, Except.pure, Functor.map, Except.map]
    fin_cases r <;> fin_cases iter
    all_goals
      dsimp only [Fin.val_zero, Fin.val_one, Fin.val_two, Fin.mk_zero, Fin.mk_one] at hluSig ⊢
      have hev1 : Expr.eval (Expr.Frame.mk (DistState.single default)
          ((`queue_repeat, .integer _) :: (`queue_offset, .integer _) :: (`i, .integer _) :: cur.names)
          (Unroll.enter { memory := DistState.single default, names := cur.names, fixed := cur.fixed } `i _).fixed
          none) (.binary .add (.binary .mul (.ident `queue_repeat) (.integer 2)) (.integer 2)) = .ok (.integer _) := rfl
      have hsub : Expr.subscripts (Expr.Frame.mk (DistState.single default)
          ((`queue_repeat, .integer _) :: (`queue_offset, .integer _) :: (`i, .integer _) :: cur.names)
          (Unroll.enter { memory := DistState.single default, names := cur.names, fixed := cur.fixed } `i _).fixed
          none) [.atIndex (.ident `queue_offset)] = .ok [.point _] := rfl
      have hpe : Cursor.peArg (Scale.Cursor.mk
          ((`queue_repeat, .integer _) :: (`queue_offset, .integer _) :: (`i, .integer _) :: cur.names)
          (Unroll.enter { memory := DistState.single default, names := cur.names, fixed := cur.fixed } `i _).fixed
          none [] cur.signals none none) (some (.neg (.integer 1))) = .ok (some (-1)) := rfl
      have hsel : Expr.Region.select ⟨⟨.global _, bufReg `signal_buf, 0⟩, Expr.denseAxes [2], .int, Bool.false⟩ [.point _] =
          .ok ⟨sigAddr _ _, [], .int, Bool.false⟩ := rfl
      simp only [hev1, hsub, hluSig, hsel, hpe, MemCut.peer, MemCut.signalCell,
        Scale.Cursor.frame, ScaleArgs.threadAgent, ScaleArgs.warpIdx, ScaleArgs.linearThreadIdx, warpSize,
        k1ArgsVal, sigAddr, hsm, Bind.bind, Except.bind, Pure.pure, Except.pure, ↓reduceIte]
      refine ⟨_, rfl, fun vs => ?_⟩
      dsimp only [Function.comp]
      have := exitAt_same (f := cur.frame (.single default))
        (g := { Unroll.enter (cur.frame (.single default)) `i _ with
          names := (`queue_repeat, .integer _) :: (`queue_offset, .integer _) ::
            (`i, .integer _) :: cur.names })
        (i := `i) (v := _) (Rb := k1Rb _) (ss := tail) rfl rfl rfl
      simpa [nextCur, cur, List.append_nil] using this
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
  fin_cases r <;> fin_cases iter
  all_goals
    dsimp only [gNames, Fin.val_zero, Fin.val_one, Fin.val_two, Fin.mk_zero, Fin.mk_one] at hluIn hluQ hluPeer hrks hdisj ⊢
    have hsubIn : Expr.subscripts (Expr.Frame.mk (DistState.single default)
        ((`queue_repeat, .integer _) :: (`queue_offset, .integer _) :: (`i, .integer _) :: (k1PhaseNames ph ++ k1ProdBaseNames _ t.val))
        (`i :: k1Fixed) none)
        [.atIndex (.ident `i), .atIndex (.integer 0)] = .ok [.point _, .point 0] := rfl
    have hsubQ : Expr.subscripts (Expr.Frame.mk (DistState.single default)
        ((`queue_repeat, .integer _) :: (`queue_offset, .integer _) :: (`i, .integer _) :: (k1PhaseNames ph ++ k1ProdBaseNames _ t.val))
        (`i :: k1Fixed) none)
        [.atIndex (.ident `queue_offset), .atIndex (.integer 0)] = .ok [.point _, .point 0] := rfl
    have hselIn : Expr.Region.select ⟨⟨.global _, bufReg `input_buf, 0⟩, Expr.denseAxes [4, 8], .fp32, Bool.false⟩ [.point _, .point 0] =
        .ok ⟨inAddr _ _, [], .fp32, Bool.false⟩ := rfl
    have hselQ : Expr.Region.select ⟨⟨.global _, bufReg `queue_buf, 0⟩, Expr.denseAxes [2, 8], .fp32, Bool.false⟩ [.point _, .point 0] =
        .ok ⟨qAddr _ _, [], .fp32, Bool.false⟩ := rfl
    have hsz : Cursor.putBlockSize (Scale.Cursor.mk
        ((`queue_repeat, .integer _) :: (`queue_offset, .integer _) :: (`i, .integer _) :: (k1PhaseNames ph ++ k1ProdBaseNames _ t.val))
        (`i :: k1Fixed) none rest [`signal_buf] none none)
        (some (.integer 8)) = .ok 8 := rfl
    have hpe : Cursor.peArg (Scale.Cursor.mk
        ((`queue_repeat, .integer _) :: (`queue_offset, .integer _) :: (`i, .integer _) :: (k1PhaseNames ph ++ k1ProdBaseNames _ t.val))
        (`i :: k1Fixed) none rest [`signal_buf] none none)
        (some (.ident `peer_rank)) = .ok (some _) := by
      simp only [Cursor.peArg, Scale.Cursor.frame, Expr.eval, hluPeer, Bind.bind, Except.bind, Pure.pure, Except.pure]
    simp only [hbind, hsa0, hsa1, hsa2, hsa3, Scale.Cursor.start, Scale.Cursor.frame,
      hsz, PutCut.range, hsubIn, hsubQ, hluIn, hluQ, hselIn, hselQ, PutVec.chunk,
      hpe, MemCut.peer, hrks, Agent.rankOf, inAddr, qAddr,
      Bind.bind, Except.bind, Pure.pure, Except.pure, ↓reduceIte] at hdisj ⊢
    change (if PutCut.disjoint _ _ 8 = Bool.true then Except.ok _ else _) = _
    rw [if_pos hdisj]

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
  fin_cases r <;> fin_cases iter
  all_goals
    dsimp only [gNames, Fin.val_zero, Fin.val_one, Fin.val_two, Fin.mk_zero, Fin.mk_one] at hluQ hluOut hdisj ⊢
    have hsubQ : Expr.subscripts (Expr.Frame.mk (DistState.single default)
        ((`queue_repeat, .integer _) :: (`queue_offset, .integer _) :: (`i, .integer _) :: (k1PhaseNames ph ++ k1ConsBaseNames _ t.val))
        (`i :: k1Fixed) none)
        [.atIndex (.ident `queue_offset), .atIndex (.integer 0)] = .ok [.point _, .point 0] := rfl
    have hsubOut : Expr.subscripts (Expr.Frame.mk (DistState.single default)
        ((`queue_repeat, .integer _) :: (`queue_offset, .integer _) :: (`i, .integer _) :: (k1PhaseNames ph ++ k1ConsBaseNames _ t.val))
        (`i :: k1Fixed) none)
        [.atIndex (.ident `i), .atIndex (.integer 0)] = .ok [.point _, .point 0] := rfl
    have hselQ : Expr.Region.select ⟨⟨.global _, bufReg `queue_buf, 0⟩, Expr.denseAxes [2, 8], .fp32, Bool.false⟩ [.point _, .point 0] =
        .ok ⟨qAddr _ _, [], .fp32, Bool.false⟩ := rfl
    have hselOut : Expr.Region.select ⟨⟨.global _, bufReg `output_buf, 0⟩, Expr.denseAxes [4, 8], .fp32, Bool.false⟩ [.point _, .point 0] =
        .ok ⟨outAddr _ _, [], .fp32, Bool.false⟩ := rfl
    have hsz : Cursor.putBlockSize (Scale.Cursor.mk
        ((`queue_repeat, .integer _) :: (`queue_offset, .integer _) :: (`i, .integer _) :: (k1PhaseNames ph ++ k1ConsBaseNames _ t.val))
        (`i :: k1Fixed) none rest [`signal_buf] none none)
        (some (.integer 8)) = .ok 8 := rfl
    have hpe : Cursor.peArg (Scale.Cursor.mk
        ((`queue_repeat, .integer _) :: (`queue_offset, .integer _) :: (`i, .integer _) :: (k1PhaseNames ph ++ k1ConsBaseNames _ t.val))
        (`i :: k1Fixed) none rest [`signal_buf] none none)
        (some (.neg (.integer 1))) = .ok (some (-1)) := rfl
    simp only [hbind, hsa0, hsa1, hsa2, hsa3, Scale.Cursor.start, Scale.Cursor.frame,
      hsz, PutCut.range, hsubQ, hsubOut, hluQ, hluOut, hselQ, hselOut, PutVec.chunk,
      hpe, MemCut.peer, Agent.rankOf, qAddr, outAddr,
      Bind.bind, Except.bind, Pure.pure, Except.pure, ↓reduceIte] at hdisj ⊢
    change (if PutCut.disjoint _ _ 8 = Bool.true then Except.ok _ else _) = _
    rw [if_pos hdisj]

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
    have hne : (Scale.Cursor.putNext
        (Scale.Cursor.start { Unroll.enter (cur.frame (.single default)) `i iter.val with
          names := (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
                   (`i, .integer iter.val) :: cur.names } rest [`signal_buf])
        k1ProdPutStmt (2 * j.val + 1) (some v)).names ≠
        (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
        (`i, .integer iter.val) :: cur.names := by
      intro h; simp [Scale.Cursor.putNext, PutCut.bind, PutCut.stepName] at h
    rw [exitAt_lowering rfl rfl hne]
    · simp only [Unroll.exitTo, Scale.Cursor.putNext, hclr, PutCut.bind, Unroll.loweringNames,
        Unroll.userNames, List.filter_cons, isLow_step, isLow_val, isNotLow_qr, isNotLow_qo, isNotLow_i, ↓reduceIte]
      have hL : Unroll.loweringNames (k1PhaseNames ph ++ k1ProdBaseNames r.val t.val) = k1PhaseNames ph :=
        k1PhaseNames_loweringNames ph _ (loweringNames_prodBase r.val t.val)
      have hU : Unroll.userNames cur.names = k1ProdBaseNames r.val t.val := by
        dsimp only [cur]; split
        · exact k1PhaseNames_userNames ph _ (userNames_prodBase r.val t.val)
        · simp only [k1PutNames, PutCut.bind, Unroll.userNames, List.filter_cons, isLow_step, Bool.not_true]
          exact k1PhaseNames_userNames ph _ (userNames_prodBase r.val t.val)
      change Except.ok {
        names := (PutCut.stepName, .integer (2 * j.val + 1)) :: (PutCut.valueName, v) ::
          Unroll.loweringNames (k1PhaseNames ph ++ k1ProdBaseNames r.val t.val) ++ Unroll.userNames cur.names,
        fixed := k1Fixed, floats := none,
        todo := Unroll.unit `i iter.val (k1Rb iter.val ++ k1ProdPutStmt :: rest) :: tail,
        signals := [`signal_buf], pending := none, terminal := none } = _
      rw [hL, hU]; rfl
    · simp only [Scale.Cursor.putNext, hclr, PutCut.bind, Unroll.userNames, List.filter_cons,
        isLow_step, isLow_val, isNotLow_qr, isNotLow_qo, isNotLow_i, Bool.not_true, Bool.not_false, ↓reduceIte]
      have hU1 : Unroll.userNames (k1PhaseNames ph ++ k1ProdBaseNames r.val t.val) = k1ProdBaseNames r.val t.val :=
        k1PhaseNames_userNames ph _ (userNames_prodBase r.val t.val)
      have hU2 : Unroll.userNames cur.names = k1ProdBaseNames r.val t.val := by
        dsimp only [cur]; split
        · exact hU1
        · simp only [k1PutNames, PutCut.bind, Unroll.userNames, List.filter_cons, isLow_step, Bool.not_true]
          exact hU1
      change (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
        (`i, .integer iter.val) :: Unroll.userNames (k1PhaseNames ph ++ k1ProdBaseNames r.val t.val) =
        (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
        (`i, .integer iter.val) :: Unroll.userNames cur.names
      rw [hU1, hU2]
    · simp only [Scale.Cursor.putNext, hclr, PutCut.bind, Unroll.loweringNames, List.filter_cons,
        isLow_step, isLow_val, isNotLow_qr, isNotLow_qo, isNotLow_i, ↓reduceIte]
      have hL : Unroll.loweringNames (k1PhaseNames ph ++ k1ProdBaseNames r.val t.val) = k1PhaseNames ph :=
        k1PhaseNames_loweringNames ph _ (loweringNames_prodBase r.val t.val)
      change ((PutCut.stepName, Expr.Scalar.integer (2 * j.val + 1)) :: (PutCut.valueName, v) ::
        Unroll.loweringNames (k1PhaseNames ph ++ k1ProdBaseNames r.val t.val)).all
        (fun p => Unroll.isNonRegion p.2) = Bool.true
      rw [hL]
      simp [Unroll.isNonRegion, isNonRegion_of_toScalar hv, k1PhaseNames_nonRegion ph]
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
    simp only [hlen, hdiv]
    split
    · rename_i hlt
      dsimp only [Function.comp]
      rw [exitAt_lowering rfl rfl (fun h => by simp [Scale.Cursor.putNext, PutCut.bind, PutCut.stepName] at h)]
      · simp only [nextCur, hlt, ↓reduceIte, Unroll.exitTo, Scale.Cursor.putNext, hclr, PutCut.bind,
          Unroll.loweringNames, Unroll.userNames, List.filter_cons,
          isLow_step, isNotLow_qr, isNotLow_qo, isNotLow_i, ↓reduceIte]
        change Except.ok {
          names := (PutCut.stepName, .integer (2 * j.val + 2)) ::
            Unroll.loweringNames (k1PhaseNames ph ++ k1ProdBaseNames r.val t.val) ++ Unroll.userNames cur.names,
          fixed := k1Fixed, floats := none,
          todo := Unroll.unit `i iter.val (k1Rb iter.val ++ k1ProdPutStmt :: rest) :: tail,
          signals := [`signal_buf], pending := none, terminal := none } = _
        rw [hL, hUcur]; rfl
      · simp only [Scale.Cursor.putNext, hclr, PutCut.bind, Unroll.userNames, List.filter_cons,
          isLow_step, isNotLow_qr, isNotLow_qo, isNotLow_i, Bool.not_true, Bool.not_false, ↓reduceIte]
        change (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
          (`i, .integer iter.val) :: Unroll.userNames (k1PhaseNames ph ++ k1ProdBaseNames r.val t.val) =
          (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
          (`i, .integer iter.val) :: Unroll.userNames cur.names
        rw [hU, hUcur]
      · simp only [Scale.Cursor.putNext, hclr, PutCut.bind, Unroll.loweringNames, List.filter_cons,
          isLow_step, isNotLow_qr, isNotLow_qo, isNotLow_i, ↓reduceIte]
        change ((PutCut.stepName, Expr.Scalar.integer (2 * j.val + 2)) ::
          Unroll.loweringNames (k1PhaseNames ph ++ k1ProdBaseNames r.val t.val)).all
          (fun p => Unroll.isNonRegion p.2) = Bool.true
        rw [hL]; simpa [Unroll.isNonRegion] using k1PhaseNames_nonRegion ph
    · rename_i hnlt
      have hne : (Scale.Cursor.putDone (Scale.Cursor.start
          { Unroll.enter (cur.frame (.single default)) `i iter.val with
            names := (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
                     (`i, .integer iter.val) :: cur.names } rest [`signal_buf])).names ≠
          (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
          (`i, .integer iter.val) :: cur.names := by
        simp only [Scale.Cursor.putDone, hclr]
        intro h
        have hlenEq := congrArg List.length h
        simp only [cur, k1PutNames, PutCut.bind, List.length_cons, List.length_append] at hlenEq
        omega
      dsimp only [Function.comp]
      rw [exitAt_lowering rfl rfl hne]
      · simp only [nextCur, hnlt, ↓reduceIte, Unroll.exitTo, Scale.Cursor.putDone, hclr,
          Unroll.loweringNames, Unroll.userNames, List.filter_cons,
          isNotLow_qr, isNotLow_qo, isNotLow_i, ↓reduceIte]
        change Except.ok {
          names := Unroll.loweringNames (k1PhaseNames ph ++ k1ProdBaseNames r.val t.val) ++ Unroll.userNames cur.names,
          fixed := k1Fixed, floats := none,
          todo := Unroll.unit `i iter.val (k1Rb iter.val ++ rest) :: tail,
          signals := [`signal_buf], pending := none, terminal := none } = _
        rw [hL, hUcur]; rfl
      · simp only [Scale.Cursor.putDone, hclr, Unroll.userNames, List.filter_cons,
          isNotLow_qr, isNotLow_qo, isNotLow_i, Bool.not_false, ↓reduceIte]
        change (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
          (`i, .integer iter.val) :: Unroll.userNames (k1PhaseNames ph ++ k1ProdBaseNames r.val t.val) =
          (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
          (`i, .integer iter.val) :: Unroll.userNames cur.names
        rw [hU, hUcur]
      · simp only [Scale.Cursor.putDone, hclr, Unroll.loweringNames, List.filter_cons,
          isNotLow_qr, isNotLow_qo, isNotLow_i, ↓reduceIte]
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
    have hne : (Scale.Cursor.putNext
        (Scale.Cursor.start { Unroll.enter (cur.frame (.single default)) `i iter.val with
          names := (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
                   (`i, .integer iter.val) :: cur.names } rest [`signal_buf])
        k1ConsPutStmt (2 * j.val + 1) (some v)).names ≠
        (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
        (`i, .integer iter.val) :: cur.names := by
      intro h; simp [Scale.Cursor.putNext, PutCut.bind, PutCut.stepName] at h
    rw [exitAt_lowering rfl rfl hne]
    · simp only [Unroll.exitTo, Scale.Cursor.putNext, hclr, PutCut.bind, Unroll.loweringNames,
        Unroll.userNames, List.filter_cons, isLow_step, isLow_val, isNotLow_qr, isNotLow_qo, isNotLow_i, ↓reduceIte]
      have hL : Unroll.loweringNames (k1PhaseNames ph ++ k1ConsBaseNames r.val t.val) = k1PhaseNames ph :=
        k1PhaseNames_loweringNames ph _ (loweringNames_consBase r.val t.val)
      have hU : Unroll.userNames cur.names = k1ConsBaseNames r.val t.val := by
        dsimp only [cur]; split
        · exact k1PhaseNames_userNames ph _ (userNames_consBase r.val t.val)
        · simp only [k1PutNames, PutCut.bind, Unroll.userNames, List.filter_cons, isLow_step, Bool.not_true]
          exact k1PhaseNames_userNames ph _ (userNames_consBase r.val t.val)
      change Except.ok {
        names := (PutCut.stepName, .integer (2 * j.val + 1)) :: (PutCut.valueName, v) ::
          Unroll.loweringNames (k1PhaseNames ph ++ k1ConsBaseNames r.val t.val) ++ Unroll.userNames cur.names,
        fixed := k1Fixed, floats := none,
        todo := Unroll.unit `i iter.val (k1Rb iter.val ++ k1ConsPutStmt :: rest) :: tail,
        signals := [`signal_buf], pending := none, terminal := none } = _
      rw [hL, hU]; rfl
    · simp only [Scale.Cursor.putNext, hclr, PutCut.bind, Unroll.userNames, List.filter_cons,
        isLow_step, isLow_val, isNotLow_qr, isNotLow_qo, isNotLow_i, Bool.not_true, Bool.not_false, ↓reduceIte]
      have hU1 : Unroll.userNames (k1PhaseNames ph ++ k1ConsBaseNames r.val t.val) = k1ConsBaseNames r.val t.val :=
        k1PhaseNames_userNames ph _ (userNames_consBase r.val t.val)
      have hU2 : Unroll.userNames cur.names = k1ConsBaseNames r.val t.val := by
        dsimp only [cur]; split
        · exact hU1
        · simp only [k1PutNames, PutCut.bind, Unroll.userNames, List.filter_cons, isLow_step, Bool.not_true]
          exact hU1
      change (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
        (`i, .integer iter.val) :: Unroll.userNames (k1PhaseNames ph ++ k1ConsBaseNames r.val t.val) =
        (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
        (`i, .integer iter.val) :: Unroll.userNames cur.names
      rw [hU1, hU2]
    · simp only [Scale.Cursor.putNext, hclr, PutCut.bind, Unroll.loweringNames, List.filter_cons,
        isLow_step, isLow_val, isNotLow_qr, isNotLow_qo, isNotLow_i, ↓reduceIte]
      have hL : Unroll.loweringNames (k1PhaseNames ph ++ k1ConsBaseNames r.val t.val) = k1PhaseNames ph :=
        k1PhaseNames_loweringNames ph _ (loweringNames_consBase r.val t.val)
      change ((PutCut.stepName, Expr.Scalar.integer (2 * j.val + 1)) :: (PutCut.valueName, v) ::
        Unroll.loweringNames (k1PhaseNames ph ++ k1ConsBaseNames r.val t.val)).all
        (fun p => Unroll.isNonRegion p.2) = Bool.true
      rw [hL]
      simp [Unroll.isNonRegion, isNonRegion_of_toScalar hv, k1PhaseNames_nonRegion ph]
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
    simp only [hlen, hdiv]
    split
    · rename_i hlt
      dsimp only [Function.comp]
      rw [exitAt_lowering rfl rfl (fun h => by simp [Scale.Cursor.putNext, PutCut.bind, PutCut.stepName] at h)]
      · simp only [nextCur, hlt, ↓reduceIte, Unroll.exitTo, Scale.Cursor.putNext, hclr, PutCut.bind,
          Unroll.loweringNames, Unroll.userNames, List.filter_cons,
          isLow_step, isNotLow_qr, isNotLow_qo, isNotLow_i, ↓reduceIte]
        change Except.ok {
          names := (PutCut.stepName, .integer (2 * j.val + 2)) ::
            Unroll.loweringNames (k1PhaseNames ph ++ k1ConsBaseNames r.val t.val) ++ Unroll.userNames cur.names,
          fixed := k1Fixed, floats := none,
          todo := Unroll.unit `i iter.val (k1Rb iter.val ++ k1ConsPutStmt :: rest) :: tail,
          signals := [`signal_buf], pending := none, terminal := none } = _
        rw [hL, hUcur]; rfl
      · simp only [Scale.Cursor.putNext, hclr, PutCut.bind, Unroll.userNames, List.filter_cons,
          isLow_step, isNotLow_qr, isNotLow_qo, isNotLow_i, Bool.not_true, Bool.not_false, ↓reduceIte]
        change (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
          (`i, .integer iter.val) :: Unroll.userNames (k1PhaseNames ph ++ k1ConsBaseNames r.val t.val) =
          (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
          (`i, .integer iter.val) :: Unroll.userNames cur.names
        rw [hU, hUcur]
      · simp only [Scale.Cursor.putNext, hclr, PutCut.bind, Unroll.loweringNames, List.filter_cons,
          isLow_step, isNotLow_qr, isNotLow_qo, isNotLow_i, ↓reduceIte]
        change ((PutCut.stepName, Expr.Scalar.integer (2 * j.val + 2)) ::
          Unroll.loweringNames (k1PhaseNames ph ++ k1ConsBaseNames r.val t.val)).all
          (fun p => Unroll.isNonRegion p.2) = Bool.true
        rw [hL]; simpa [Unroll.isNonRegion] using k1PhaseNames_nonRegion ph
    · rename_i hnlt
      have hne : (Scale.Cursor.putDone (Scale.Cursor.start
          { Unroll.enter (cur.frame (.single default)) `i iter.val with
            names := (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
                     (`i, .integer iter.val) :: cur.names } rest [`signal_buf])).names ≠
          (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
          (`i, .integer iter.val) :: cur.names := by
        simp only [Scale.Cursor.putDone, hclr]
        intro h
        have hlenEq := congrArg List.length h
        simp only [cur, k1PutNames, PutCut.bind, List.length_cons, List.length_append] at hlenEq
        omega
      dsimp only [Function.comp]
      rw [exitAt_lowering rfl rfl hne]
      · simp only [nextCur, hnlt, ↓reduceIte, Unroll.exitTo, Scale.Cursor.putDone, hclr,
          Unroll.loweringNames, Unroll.userNames, List.filter_cons,
          isNotLow_qr, isNotLow_qo, isNotLow_i, ↓reduceIte]
        change Except.ok {
          names := Unroll.loweringNames (k1PhaseNames ph ++ k1ConsBaseNames r.val t.val) ++ Unroll.userNames cur.names,
          fixed := k1Fixed, floats := none,
          todo := Unroll.unit `i iter.val (k1Rb iter.val ++ rest) :: tail,
          signals := [`signal_buf], pending := none, terminal := none } = _
        rw [hL, hUcur]; rfl
      · simp only [Scale.Cursor.putDone, hclr, Unroll.userNames, List.filter_cons,
          isNotLow_qr, isNotLow_qo, isNotLow_i, Bool.not_false, ↓reduceIte]
        change (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
          (`i, .integer iter.val) :: Unroll.userNames (k1PhaseNames ph ++ k1ConsBaseNames r.val t.val) =
          (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
          (`i, .integer iter.val) :: Unroll.userNames cur.names
        rw [hU, hUcur]
      · simp only [Scale.Cursor.putDone, hclr, Unroll.loweringNames, List.filter_cons,
          isNotLow_qr, isNotLow_qo, isNotLow_i, ↓reduceIte]
        change (Unroll.loweringNames (k1PhaseNames ph ++ k1ConsBaseNames r.val t.val)).all
          (fun p => Unroll.isNonRegion p.2) = Bool.true
        rw [hL]; exact k1PhaseNames_nonRegion ph
  obtain ⟨k, hcut, hk⟩ := hcut
  exact ⟨k, unit_stop_step rfl rfl rfl (anyNested_k1Rb rfl) (stop_k1Rb (by omega) rfl rfl rfl) hcut, hk⟩

end VeriTile.Bench.TileScaleTutorials.T01.Correct

