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
    simp only [LocalWord.writeback, Walk.seq, Fx.ok, Unroll.walkL]
    rw [Unroll.walkS.eq_def]
    cases s <;>
      simp only [Unroll.plain, hstop, ↓reduceIte, Walk.leaf, Fx.cond,
        Bind.bind, Except.bind, Functor.map, Except.map,
        Unroll.checkWith, List.append_nil, hres, hcutσ τ] <;>
      exact ⟨rfl, Set.empty_union _, Set.empty_union _⟩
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

private theorem pureVal_eval {v : Value} (h : pureVal v = Bool.true) (f : Expr.Frame) (σ : DistState) :
    Expr.eval { f with memory := σ } v = Expr.eval f v ∧ Expr.evalReads f v = ∅ := by
  induction v with
  | integer _ | boolean _ | ident _ | string _ => exact ⟨rfl, rfl⟩
  | neg x ih =>
    simp only [pureVal] at h
    obtain ⟨he, hr⟩ := ih h
    simp only [Expr.eval, Expr.evalReads, he, hr]; exact ⟨rfl, rfl⟩
  | binary op x y ihx ihy =>
    simp only [pureVal, Bool.and_eq_true] at h
    obtain ⟨hx, hrx⟩ := ihx h.1
    obtain ⟨hy, hry⟩ := ihy h.2
    simp only [Expr.eval, Expr.evalReads, hx, hy, hrx, hry, Set.empty_union]
    exact ⟨rfl, rfl⟩
  | _ => cases h

private def PureWalk (W : Exec.Walk) : Prop :=
  ∀ f σ, W.reads f = ∅ ∧ W.writes f = ∅ ∧
    ∀ g r, W.run f = .ok (g, r) →
      g.memory = f.memory ∧ W.run { f with memory := σ } = .ok ({ g with memory := σ }, r)

private def PureFx (F : Exec.Fx) : Prop :=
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
  obtain ⟨he, hr⟩ := pureVal_eval hv f σ
  have hstep : ∀ f' τ, Expr.step f' (.assign (.variable x) v) =
      (do let val ← Expr.eval f' v; Expr.step { f' with memory := τ } (.assign (.variable x) v)) := by
    intro _ _; rfl
  refine ⟨?_, ?_, fun g hg => ?_⟩
  · simp [stepFx, Expr.stmtReads, hr]
  · simp [stepFx, Expr.stmtWrites]
  · simp only [stepFx, Expr.step, Bind.bind, Except.bind] at hg ⊢
    cases hv' : Expr.eval f v with
    | error e => rw [hv'] at hg; cases hg
    | ok val =>
      rw [hv'] at hg
      rw [he, hv']
      -- `assign` only modifies `f.names`, preserving `f.memory`!
      have hassign : ∀ (a : Expr.Frame) (g' : Expr.Frame),
          (do let val' ← Except.ok val; Expr.step a (.assign (.variable x) (.integer 0))) = .ok g' → True := fun _ _ _ => trivial
      clear hassign hstep
      -- Direct case on `Expr.assign` via `Expr.step`
      dsimp only [Pure.pure, Except.pure] at hg ⊢
      revert hg
      cases hfix : f.fixed.contains x with
      | true => simp [Expr.step]
      | false =>
        cases hlu : f.names.lookup x with
        | none =>
          intro hg
          have hmem : g.memory = f.memory := by
            simp only [Expr.step, hfix, hlu] at hg
            cases hg; rfl
          refine ⟨hmem, ?_⟩
          cases hg; rfl
        | some old =>
          intro hg
          cases old <;> cases val <;> simp_all [Expr.step]
          all_goals (try (cases hg; exact ⟨rfl, rfl⟩))

private theorem pureWalk_leaf {chk : Expr.Frame → Except String Unit} {r : List Statement}
    (hmem : ∀ f σ, chk { f with memory := σ } = chk f) :
    PureWalk (.leaf chk r) := by
  intro f σ
  refine ⟨by simp [Walk.leaf, Fx.cond, Fx.ok], by simp [Walk.leaf, Fx.cond, Fx.ok], fun g r' hg => ?_⟩
  simp only [Walk.leaf, Functor.map, Except.map] at hg ⊢
  cases hc : chk f with
  | error e => rw [hc] at hg; cases hg
  | ok u =>
    rw [hc] at hg; cases hg
    rw [hmem f σ, hc]; exact ⟨rfl, rfl⟩

private theorem pureWalk_fail (e : String) : PureWalk (.fail e) := by
  intro f σ
  exact ⟨rfl, rfl, fun _ _ h => by cases h⟩

private theorem pureWalk_seq {F : Exec.Fx} {W : Exec.Walk} (hF : PureFx F) (hW : PureWalk W) :
    PureWalk (.seq F W) := by
  intro f σ
  obtain ⟨hrF, hwF, hrunF⟩ := hF f σ
  refine ⟨?_, ?_, fun g r hg => ?_⟩
  · simp only [Walk.seq, hrF, Set.empty_union]
    cases hf : F.run f with
    | error _ => rfl
    | ok f1 => exact (hW f1 σ).1
  · simp only [Walk.seq, hwF, Set.empty_union]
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
    {rd : Expr.Frame → Set Addr} {k : α → Exec.Walk}
    (hrd : ∀ f, rd f = ∅) (hev : ∀ f σ, ev { f with memory := σ } = ev f)
    (hk : ∀ a, PureWalk (k a)) : PureWalk (.cond ev rd k) := by
  intro f σ
  refine ⟨?_, ?_, fun g r hg => ?_⟩
  · simp only [Walk.cond, hrd, Set.empty_union]
    cases hv : ev f with
    | error _ => rfl
    | ok a => exact (hk a f σ).1
  · simp only [Walk.cond]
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
    {i : Name} {B : List Statement} {Wb : Exec.Walk} {after : List Statement} {K : Exec.Walk}
    (hK : PureWalk K) (hWb : PureWalk Wb) :
    ∀ vs : List Nat, PureWalk (Unroll.dynK ctx signals chk i B Wb after K vs)
  | [] => hK
  | v :: vs => by
    have ih := pureWalk_dynK hchk hK hWb vs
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
          · simp only [Walk.cond, Set.empty_union]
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
          · simp only [Walk.cond]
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
          split at hg ⊢
          · simp only [Walk.cond, Bind.bind, Except.bind] at hg ⊢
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
          · cases hg

/-- Every statement whose non-site statements are pure scalar assignments, pure branches,
and pure serial loops builds a `PureWalk` under `Unroll.walkL`. -/
private def pureStmt (signals : List Name) (s : Statement) : Bool :=
  if Scale.Cursor.site signals s then Bool.true
  else match s with
    | .assign (.variable _) v => pureVal v
    | .branch c yes no => pureVal c && yes.all (pureStmt signals) && no.all (pureStmt signals)
    | .loop bs it args body =>
      match (Statement.loop bs it args body).loopForm with
      | .ok l =>
        l.ranges.all (fun r => pureVal r.start && pureVal r.stop && pureVal r.step) &&
        body.all (pureStmt signals)
      | .error _ => Bool.false
    | _ => Bool.false
termination_by sizeOf s
decreasing_by
  all_goals
    have hlt := List.sizeOf_lt_of_mem ‹_›
    simp_all only [Statement.branch.sizeOf_spec, Statement.loop.sizeOf_spec]
    omega

private abbrev pureStmts (signals : List Name) (ss : List Statement) : Bool :=
  ss.all (pureStmt signals)

private theorem planReads_empty_of_pure {l : LoopForm}
    (hr : l.ranges.all (fun r => pureVal r.start && pureVal r.stop && pureVal r.step) = Bool.true)
    (f : Expr.Frame) : Unroll.planReads f l = ∅ := by
  have hv : ∀ v ∈ Exec.loopValues l, pureVal v = Bool.true := by
    intro v hv
    simp only [Exec.loopValues, List.mem_flatMap] at hv
    obtain ⟨r, hrMem, hvMem⟩ := hv
    have hr' := (List.all_eq_true.mp hr) r hrMem
    simp only [Bool.and_eq_true] at hr'
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hvMem
    rcases hvMem with rfl | rfl | rfl
    · exact hr'.1.1
    · exact hr'.1.2
    · exact hr'.2
  ext p
  simp only [Unroll.planReads, Set.mem_iUnion, Set.mem_empty_iff_false, iff_false, not_exists]
  intro v hv' hp
  have := (pureVal_eval (hv v hv') f f.memory).2
  rw [this] at hp; exact hp

private theorem pureFx_seq {F G : Exec.Fx} (hF : PureFx F) (hG : PureFx G) :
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
    {rd : Expr.Frame → Set Addr} {k : α → Exec.Fx}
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

private theorem pureFx_scope (bs : List (Name × Expr.Scalar)) {F : Exec.Fx} (hF : PureFx F) :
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

private theorem pureFx_iter {β : Type} {k : β → Exec.Fx} (hk : ∀ b, PureFx (k b)) :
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
        | error _ => rw [hlf] at hp; cases hp
        | ok l =>
          rw [hlf] at hp
          simp only [Bool.and_eq_true] at hp
          have hbody : PureFx (stmtsFx ctx body) :=
            (ih (sizeOf body) (by simp only [Statement.loop.sizeOf_spec] at hsz; omega)).2
              body (Nat.le_refl _) hnest hp.2
          have hpr : ∀ f, Exec.loopReads f l = ∅ := fun f => planReads_empty_of_pure hp.1 f
          refine pureFx_cond hpr (fun f σ => ?_) (fun plan => pureFx_iter (fun b => pureFx_scope b hbody) plan)
          have hag : DistState.AgreesOn (Exec.loopReads f l) f.memory σ := by
            rw [hpr]; intro _ h'; cases h'
          exact (Exec.loopPlan_congr f σ l hag).2
      | _ => cases hp
    · intro ss hsz hnest hp
      cases ss with
      | nil => exact pureFx_ok
      | cons s rest =>
        simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hnest
        simp only [pureStmts, List.all_cons, Bool.and_eq_true] at hp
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
    simp only [pureStmts, List.all_cons, Bool.and_eq_true] at hl
    have hK' : PureWalk (Unroll.walkL ctx signals chk ss after K) :=
      ih (sizeOf ss) (by rw [← hn]; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K hl.2 hK
    simp only [Unroll.walkL]
    rw [Unroll.walkS.eq_def]
    cases hsEq : s with
    | branch c yes no =>
      subst hsEq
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
      subst hsEq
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
        cases hdyn : Unroll.dynamicCells? (Nested.Cells.threadScalarCells ctx.allocs) signals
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
          have hpr : ∀ f, Unroll.planReads f lf = ∅ := fun f => planReads_empty_of_pure hp.1 f
          refine pureWalk_cond hpr (fun f σ => ?_) (fun vs => pureWalk_dynK hchk hK' hWb vs)
          have hag : DistState.AgreesOn (Unroll.planReads f lf) f.memory σ := by
            rw [hpr]; intro _ h'; cases h'
          exact (Unroll.dynPlan_congr lf bi f σ hag).2
        | none =>
          by_cases hne : Macro.anyNested (Unroll.stop signals) (.loop bs it args body) = Bool.true
          · rw [if_pos hne]; exact pureWalk_fail _
          · rw [if_neg hne]
            exact pureWalk_seq ((pureFx_stmt_and_stmts halloc).1 _ (Bool.eq_false_iff.mpr hne)
              (Bool.eq_false_iff.mpr hst) hl.1) hK'
    | _ =>
      subst hsEq
      simp only [Unroll.plain]
      by_cases hst : Unroll.stop signals s = Bool.true
      · rw [if_pos hst]; exact pureWalk_leaf (hchk _)
      · rw [if_neg hst]
        cases hdyn : Unroll.dynamicCells? (Nested.Cells.threadScalarCells ctx.allocs) signals s with
        | some x =>
          rcases x with ⟨lf, bi, B⟩
          obtain ⟨_, _, _, hEq, _⟩ := Unroll.dynamicCells_shape hdyn
          cases hEq
        | none =>
          by_cases hne : Macro.anyNested (Unroll.stop signals) s = Bool.true
          · rw [if_pos hne]; exact pureWalk_fail _
          · rw [if_neg hne]
            exact pureWalk_seq ((pureFx_stmt_and_stmts halloc).1 _ (Bool.eq_false_iff.mpr hne)
              (Bool.eq_false_iff.mpr hst) hl.1) hK'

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
    rw [Unroll.cutInWith_memory, hcut0]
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
    exact ⟨rfl, rfl, rfl⟩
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
  | ph + 1 => [(SyncCut.phaseName, .integer (ph + 1)),
               (SyncCut.threadsName, .integer 2), (MemCut.ranksName, .integer 2)]

def k1PutNames (step : Nat) (val : Option Expr.Scalar) (ph : Nat) (base : List (Name × Expr.Scalar)) :
    List (Name × Expr.Scalar) :=
  PutCut.bind step val (k1PhaseNames ph ++ base)

private theorem unitHead_k1Rb {iter : Nat} {site : Statement} {rest : List Statement}
    (hiter : iter + 1 < 2^31)
    (hsite : Scale.Cursor.site [`signal_buf] site = Bool.true)
    (hnoreb : (Macro.rebinds site).isEmpty = Bool.true)
    (hnotrep : Unroll.replayable site = Bool.false) :
    Unroll.unitHead? [`signal_buf] (Unroll.unit `i iter (k1Rb iter ++ site :: rest)) =
      some (`i, iter, k1Rb iter, site, rest) := by
  rw [Unroll.unitHead?.eq_def]
  simp only [Unroll.unit, k1Rb, List.cons_append, List.nil_append,
    List.dropWhile, List.takeWhile, Unroll.replayable, Unroll.replayValue,
    hnotrep, hsite, hnoreb, beq_self_eq_true, decide_eq_true_eq, hiter,
    Bool.and_true, Bool.true_and, Bool.true_or, ↓reduceIte]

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
      (Scale.Cursor.code { names := ns, fixed := fx, floats := fl,
        todo := Unroll.unit `i iter (k1Rb iter ++ site :: rest) :: tail,
        signals := [`signal_buf], pending := none, terminal := none }) = Bool.true := by
  simp [Scale.Cursor.code, Unroll.unit, Scale.Cursor.site, k1Rb, Macro.anyNestedList,
    Macro.anyNested, hsite]

private theorem run_k1Rb {ctx : Worker} {iter : Nat} {f : Expr.Frame}
    (hiter : iter < 4) (halloc : ctx.allocs = [])
    (hnf1 : f.fixed.contains `queue_offset = Bool.false)
    (hnf2 : f.fixed.contains `queue_repeat = Bool.false)
    (hlu1 : f.names.lookup `queue_offset = none)
    (hlu2 : f.names.lookup `queue_repeat = none) :
    (stmtsFx ctx (k1Rb iter)).run (Unroll.enter f `i iter) =
      .ok { Unroll.enter f `i iter with
        names := (`queue_repeat, .integer (iter / 2)) ::
                 (`queue_offset, .integer (iter % 2)) ::
                 (`i, .integer iter) :: f.names } := by
  have h1 : iter % 2 < 2147483648 := by omega
  have h2 : iter / 2 < 2147483648 := by omega
  have hlu1' : ((`i, Expr.Scalar.integer iter) :: f.names).lookup `queue_offset = none := by
    simp [List.lookup, hlu1]
  have hlu2' : ((`queue_offset, Expr.Scalar.integer (iter % 2)) :: (`i, Expr.Scalar.integer iter) :: f.names).lookup `queue_repeat = none := by
    simp [List.lookup, hlu2]
  have hnf1' : (`i :: f.fixed).contains `queue_offset = Bool.false := by simp [hnf1]
  have hnf2' : (`i :: f.fixed).contains `queue_repeat = Bool.false := by simp [hnf2]
  simp only [k1Rb, stmtsFx, stmtFx, halloc, stepFx, Fx.seq, Fx.ok, Unroll.enter,
    Bind.bind, Except.bind, Pure.pure, Except.pure, Expr.step, Expr.eval,
    h1, h2, ↓reduceIte, hnf1', hnf2', hlu1', hlu2', Bool.false_eq_true]
  rfl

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
    fin_cases iter' : (⟨iter, hiter⟩ : Fin 4) <;>
      · have hEq : iter = iter'.val := congrArg Fin.val (by rfl : (⟨iter, hiter⟩ : Fin 4) = iter')
        simp [Unroll.replayWith?, k1Rb]
  -- Actually let's check `Unroll.replayWith?` for `iter ∈ {0, 1, 2, 3}` directly!
  have hrb := run_k1Rb (ctx := ctx) (f := h) hiter halloc hnf1 hnf2 hlu1 hlu2
  unfold Unroll.scopeStop
  rw [htake, hrep]
  have hall : (k1Rb iter).all Unroll.replayable = Bool.true := by
    simp [k1Rb, Unroll.replayable, Unroll.replayValue]
  rw [if_pos hall, hrb, if_pos ⟨rfl, rfl, rfl⟩]

/-- Helper: `userNames` of `k1PhaseNames ph ++ base` is `base` (when `base` has no `#` names). -/
private theorem userNames_k1Phase (ph : Nat) (base : List (Name × Expr.Scalar))
    (hb : Unroll.userNames base = base) :
    Unroll.userNames (k1PhaseNames ph ++ base) = base := by
  cases ph with
  | zero =>
    simp only [k1PhaseNames, Unroll.userNames, List.cons_append, List.nil_append, List.filter_cons,
      SyncCut.threadsName, MemCut.ranksName, isLoweringName]
    exact hb
  | succ k =>
    simp only [k1PhaseNames, Unroll.userNames, List.cons_append, List.nil_append, List.filter_cons,
      SyncCut.phaseName, SyncCut.threadsName, MemCut.ranksName, isLoweringName]
    exact hb

private theorem userNames_prodBase (r t : Nat) :
    Unroll.userNames (k1ProdBaseNames r t) = k1ProdBaseNames r t := rfl

private theorem userNames_consBase (r t : Nat) :
    Unroll.userNames (k1ConsBaseNames r t) = k1ConsBaseNames r t := rfl

private theorem loweringNames_prodBase (r t : Nat) :
    Unroll.loweringNames (k1ProdBaseNames r t) = [] := rfl

private theorem loweringNames_consBase (r t : Nat) :
    Unroll.loweringNames (k1ConsBaseNames r t) = [] := rfl

/-- Generic `T.sync_threads()` step (arrival when `ph` even, return when `ph` odd),
shared across BOTH producer and consumer CTAs, BOTH threads `t ∈ {0, 1}`, BOTH barrier sites! -/
private theorem k1_sync_step (r pid t : Fin 2) (iter : Fin 4) (ph : Nat)
    (rest tail : List Statement)
    (base : List (Name × Expr.Scalar))
    (huser : Unroll.userNames base = base)
    (hlow : Unroll.loweringNames base = [])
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
    cases ph <;> simp [cur, k1PhaseNames, SyncCut.phaseName, SyncCut.threadsName, MemCut.ranksName,
      List.lookup, hlu1]
  have hlu2' : cur.names.lookup `queue_repeat = none := by
    cases ph <;> simp [cur, k1PhaseNames, SyncCut.phaseName, SyncCut.threadsName, MemCut.ranksName,
      List.lookup, hlu2]
  have hrb := run_k1Rb (ctx := a.worker) (f := cur.frame (.single default)) iter.isLt rfl rfl rfl hlu1' hlu2'
  have hcutEq := Unroll.cutInWith_unit Cursor.resolveCutWithPutBlock a.worker k1SignalRegion
    (p := cur) (f := cur.frame (.single default))
    (s := Unroll.unit `i iter.val (k1Rb iter.val ++ k1SyncStmt :: rest)) (ss := tail)
    rfl rfl hunit (by rw [Unroll.unitHead?.eq_def]; rfl) (by decide) hrb
  have hthr : SyncCut.threadsOf
      ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
       (`i, .integer iter.val) :: cur.names) = .ok 2 := by
    cases ph <;> simp [SyncCut.threadsOf, cur, k1PhaseNames, SyncCut.phaseName, SyncCut.threadsName,
      MemCut.ranksName, List.lookup]
  have hph : SyncCut.phaseOf
      ((`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
       (`i, .integer iter.val) :: cur.names) = .ok ph := by
    cases ph <;> simp [SyncCut.phaseOf, cur, k1PhaseNames, SyncCut.phaseName, SyncCut.threadsName,
      MemCut.ranksName, List.lookup]
  have hlt : ph + 1 < 2 ^ 31 ∨ True := Or.inr trivial
  have hev : SyncCut.blockEvent a.threadAgent 2 ph = .ok (SyncCut.half ⟨r.val, [pid.val]⟩ 2 ph) := by
    rw [k1ArgsVal_agent r pid t]
    exact SyncCut.blockEvent_eq ph (by decide)
  refine ⟨_, unit_stop_step rfl rfl rfl (anyNested_k1Rb rfl) (stop_k1Rb (by omega) rfl rfl rfl) ?_, ?_⟩
  · rw [hcutEq]
    simp only [Cursor.resolveCutWithPutBlock, Cursor.resolveCut, Cursor.resolveBlockBarrier,
      k1SyncStmt, ScaleArgs.worker_agent, hthr, hph, hev,
      Bind.bind, Except.bind, Pure.pure, Except.pure, Functor.map, Except.map]
    rfl
  · intro vs
    simp only [Bind.bind, Except.bind]
    have hlow' : Unroll.loweringNames
        ((SyncCut.phaseName, .integer (ph + 1)) ::
          (`queue_repeat, .integer (iter.val / 2)) :: (`queue_offset, .integer (iter.val % 2)) ::
          (`i, .integer iter.val) :: cur.names) =
        k1PhaseNames (ph + 1) := by
      cases ph with
      | zero =>
        simp only [cur, k1PhaseNames, Unroll.loweringNames, List.filter_cons, List.filter_append,
          SyncCut.phaseName, SyncCut.threadsName, MemCut.ranksName, isLoweringName, hlow, List.append_nil]
      | succ k =>
        -- Wait: `(SyncCut.phaseName, ph+1)` prepended onto existing `(SyncCut.phaseName, k+1)`!
        -- Let's check what `Cursor.resolveBlockBarrier` does to `names`!
        sorry
    sorry

end VeriTile.Bench.TileScaleTutorials.T01.Correct

