import bench.tilelang.tutorials.T03.References.K3AllGatherPush1D
import VeriTile.TileLang.Scale.ResolverProgram
import VeriTile.TileLang.Scale.Scoped
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.Dist.Spec.AllGather
import VeriTile.Dist.Judgment
import VeriTile.Dist.ScopeCheck
import VeriTile.Meta.StatementAudit
import Mathlib.Tactic.FinCases

/-! # TileScale Tutorial 03 (K3) — Shared-Frontend Intra-Node 1D Push AllGather S4 Proof (#2774)

Proves S4 safety (`SoundLaunch`, `DRF`, `NoFault`, `ImplementsAll`) against S7 `allGather`,
cross-rank delivery-to-wait `HB` (via CTA `RoundEdge` + pure CUDA `ReadsFrom` +
`SyncEdge.hb_of_readsFrom`, zero `CountingEdge`s), completion (`Completes`), concrete non-vacuity
witness, and AST negative controls directly on the elaborated `tilescale { ... }` quotation
`References.K3AllGatherPush1D.program` lowered through the shared per-agent TileScale front end:
`Program.bind` + `ScaleArgs.ofProgram` + `Program.threadBody` + `Nested.threadLaunchWithPutBlock`
(`Nested.programWithPutBlock` + `PutBlockCut.resolvePutBlock`), with zero dependency on
`bench/tilelang/tutorials/Common.lean`.

## Scope disclosure (E-TS1)
- **Project-authored port & shared per-agent TileScale front end:** `References.K3AllGatherPush1D.program`
  is a project-authored port of repaired T03 K3 targeting TileScale `71e71457` (the pinned upstream
  TileScale tree has no such tutorial), lowered directly through `Program.bind`, `ScaleArgs.ofProgram`,
  `Program.threadBody`, and `Nested.threadLaunchWithPutBlock` (`Nested.programWithPutBlock` +
  `PutBlockCut.resolvePutBlock`), including real 3-thread CTA `T.sync_threads()` barriers via
  `SyncCut` and rostered `RoundEdge`.
- **Intra-node only (E-TS1):** TileScale `71e71457` provides single-node multi-GPU CUDA IPC/VMM
  peer operations (`reach := .global`). Physical multi-node RDMA/NVSHMEM is outside TileScale scope.
- **Reduced geometry & `dtype` specialization:** 3-rank intra-node 1D push (`WORLD_SIZE = 3`,
  `ELEMS_PER_RANK = 12`, `SIGNAL_VALUE = 11`, `THREADS = 3`, `dtype = "int32"`). With `int32`
  (`c = 16 / 4 = 4` elements per 16-byte chunk), `ELEMS_PER_RANK = 12` forms 3 full 16-byte chunks
  so `PutBlockCut.elems 3 4 12 t = [4*t, 4*t+1, 4*t+2, 4*t+3]` is non-empty for every thread
  `t ∈ {0, 1, 2}`, both start offsets `rank * 12` are 16-byte aligned, and `tx ∈ {0, 1, 2}` covers
  all remote peers `tx < WORLD_SIZE ∧ tx ≠ rank` on the waiting CTA (`pid == rank`).
- **AST negative controls directly on `K3AllGatherPush1D.program` (one kind of change, every site):**
  1. `k3_neg_scope_gpu`: mutating every `scope="sys"` → `scope="gpu"` in `K3AllGatherPush1D.program`
     lowers through `Nested.threadLaunchWithPutBlock` to a launch with a reachable S4 `DataRace`
     (`¬ DRF`) on `symm_flag`.
  2. `k3_neg_volatile_wait`: mutating every `semantics="acquire"` → `semantics="volatile"` in
     `K3AllGatherPush1D.program` lowers through `Nested.threadLaunchWithPutBlock` to a launch with
     a reachable S4 `DataRace` (`¬ DRF`) on `symm_flag`.

Status: UNSIGNED. Standard-axiom kernel-checked proof, zero `CountingEdge`s,
`#print_trust_assumptions` = `none`. -/
namespace VeriTile.Bench.TileScaleTutorials.T03.K3Correct

open Lean VeriTile VeriTile.Triton VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Dist VeriTile.Dist.Primitive
open VeriTile.Bench.TileScaleTutorials.T03.References
open scoped Classical

/-! ## 1. Addresses, Symmetric Heap, Roster, AST Mutation, and Shared-Frontend Specialization -/

def bufReg (n : Name) : RegionName := ⟨n.toString⟩
def bufAddr (r off : Nat) : Addr := ⟨.global r, bufReg `symm_buf, off⟩
def flagAddr (r off : Nat) : Addr := ⟨.global r, bufReg `symm_flag, off⟩

def k3Thread (r pid t : Nat) : Agent := .thread ⟨r, [pid]⟩ 0 t

def k3Symm : RegionName → Bool :=
  fun reg => reg == bufReg `symm_buf || reg == bufReg `symm_flag

def k3SigRegion : Addr → Option Frontend.SignalRegion.Reading :=
  fun p => if p.region == bufReg `symm_flag then some .int32 else none

def k3PhaseObj (r pid : Nat) : Counter :=
  SyncCut.phaseObject ⟨r, [pid]⟩ 3

def k3Roster : Counter → Option (List Agent)
  | .phase ⟨r, [pid]⟩ id =>
    if r < 3 ∧ pid < 3 ∧ id = blockPhaseId [] ((3 + 31) / 32) then
      some [k3Thread r pid 0, k3Thread r pid 1, k3Thread r pid 2]
    else none
  | _ => none

def k3Cells : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other := fun s p q v h => s.cell_putCell_ne h v
  local_frame := by intro s p v a; cases a <;> rfl
  commute := fun s p q u v h => s.putCell_commute h u v

def k3StubState : DistState where
  numRanks := 3
  cell _ := .of .nat 0
  context _ := ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩

private theorem buf_ne_flag : bufReg `symm_buf ≠ bufReg `symm_flag := by
  intro h
  have h1 : (`symm_buf).toString = (`symm_flag).toString := by injection h
  exact VeriTile.TileLang.DSL.atomicName_toString_ne
    (s₁ := "symm_buf") (s₂ := "symm_flag")
    (by decide) (by decide) (by decide) (by decide) h1

private theorem bufAddr_ne_flagAddr (r1 o1 r2 o2 : Nat) : bufAddr r1 o1 ≠ flagAddr r2 o2 :=
  fun h => buf_ne_flag (congrArg Addr.region h)

private theorem bufAddr_eq_iff {r1 o1 r2 o2 : Nat} :
    bufAddr r1 o1 = bufAddr r2 o2 ↔ r1 = r2 ∧ o1 = o2 := by
  constructor
  · intro h
    exact ⟨Space.global.inj (congrArg Addr.space h), congrArg Addr.offset h⟩
  · rintro ⟨rfl, rfl⟩; rfl

private theorem flagAddr_eq_iff {r1 o1 r2 o2 : Nat} :
    flagAddr r1 o1 = flagAddr r2 o2 ↔ r1 = r2 ∧ o1 = o2 := by
  constructor
  · intro h
    exact ⟨Space.global.inj (congrArg Addr.space h), congrArg Addr.offset h⟩
  · rintro ⟨rfl, rfl⟩; rfl

private theorem k3Thread_eq_iff {r1 p1 t1 r2 p2 t2 : Nat} :
    k3Thread r1 p1 t1 = k3Thread r2 p2 t2 ↔ r1 = r2 ∧ p1 = p2 ∧ t1 = t2 := by
  constructor
  · intro h
    simp only [k3Thread, Agent.thread.injEq, Cta.mk.injEq, List.cons.injEq, and_true] at h
    exact ⟨h.1.1, h.1.2, h.2.2⟩
  · rintro ⟨rfl, rfl, rfl⟩; rfl

/-- Pure structural keyword-string mutation on an elaborated `Program` AST (one kind of change,
applied to every matching keyword argument). -/
private def mutateKwArg (key : Name) (oldVal newVal : String) : Argument → Argument
  | .keyword k (.string s) =>
    if k == key && s == oldVal then .keyword k (.string newVal) else .keyword k (.string s)
  | a => a

mutual
private def mutateKwStmt (key : Name) (oldVal newVal : String) : Statement → Statement
  | .invoke fn args => .invoke fn (args.map (mutateKwArg key oldVal newVal))
  | .branch c yes no =>
    .branch c (mutateKwStmts key oldVal newVal yes) (mutateKwStmts key oldVal newVal no)
  | .loop bs it args body => .loop bs it args (mutateKwStmts key oldVal newVal body)
  | .kernel g bs body => .kernel g bs (mutateKwStmts key oldVal newVal body)
  | .role n body => .role n (mutateKwStmts key oldVal newVal body)
  | .whileLoop c body => .whileLoop c (mutateKwStmts key oldVal newVal body)
  | s => s

private def mutateKwStmts (key : Name) (oldVal newVal : String) : List Statement → List Statement
  | [] => []
  | s :: ss => mutateKwStmt key oldVal newVal s :: mutateKwStmts key oldVal newVal ss
end

def mutateKwProgram (key : Name) (oldVal newVal : String) (p : Program) : Program :=
  match p.definition with
  | .factory f pre prim ret =>
    { p with
      definition := .factory f pre
        { prim with body := mutateKwStmts key oldVal newVal prim.body } ret }
  | .direct fn =>
    { p with
      definition := .direct { fn with body := mutateKwStmts key oldVal newVal fn.body } }

def k3BindArgs : List (Name × Value) :=
  [(`WORLD_SIZE, .integer 3), (`ELEMS_PER_RANK, .integer 12),
   (`SIGNAL_VALUE, .integer 11), (`THREADS, .integer 3), (`dtype, .string "int32")]

def k3Spec? : Except String Program := K3AllGatherPush1D.program.bind k3BindArgs
def k3Spec : Program := k3Spec?.toOption.getD K3AllGatherPush1D.program

/-- Negative-control AST 1: mutating every `scope="sys"` → `scope="gpu"` directly in
`K3AllGatherPush1D.program`, specialized identically via `Program.bind`. -/
def k3GpuProgram : Program := mutateKwProgram `scope "sys" "gpu" K3AllGatherPush1D.program
def k3SpecGpu? : Except String Program := k3GpuProgram.bind k3BindArgs
def k3SpecGpu : Program := k3SpecGpu?.toOption.getD k3GpuProgram

/-- Negative-control AST 2: mutating every `semantics="acquire"` → `semantics="volatile"` directly
in `K3AllGatherPush1D.program`, specialized identically via `Program.bind`. -/
def k3VolatileProgram : Program := mutateKwProgram `semantics "acquire" "volatile" K3AllGatherPush1D.program
def k3SpecVolatile? : Except String Program := k3VolatileProgram.bind k3BindArgs
def k3SpecVolatile : Program := k3SpecVolatile?.toOption.getD k3VolatileProgram

theorem k3Spec_valid :
    k3Spec? = .ok k3Spec ∧
    k3Spec.accepted = Bool.true ∧
    k3Spec.noncoherentLoadsAccepted = Bool.true :=
  ⟨rfl, by decide +kernel, by decide +kernel⟩

theorem k3SpecGpu_valid :
    k3SpecGpu? = .ok k3SpecGpu ∧
    k3SpecGpu.accepted = Bool.true ∧
    k3SpecGpu.noncoherentLoadsAccepted = Bool.true :=
  ⟨rfl, by decide +kernel, by decide +kernel⟩

theorem k3SpecVolatile_valid :
    k3SpecVolatile? = .ok k3SpecVolatile ∧
    k3SpecVolatile.accepted = Bool.true ∧
    k3SpecVolatile.noncoherentLoadsAccepted = Bool.true :=
  ⟨rfl, by decide +kernel, by decide +kernel⟩

/-- Thread body extracted directly from any specialized K3 `Program` via `Program.threadBody`. -/
def k3ThreadBodyOf? (p : Program) : Except String Scale.ThreadBody := p.threadBody

/-- Launch statement list: cursor launch facts (`declareThreads 3`, `declareRanks 3`) followed by
the verbatim `Program.threadBody` statements. -/
def k3LaunchBodyOf (p : Program) : List Statement :=
  SyncCut.declareThreads 3 :: MemCut.declareRanks 3 ::
    ((k3ThreadBodyOf? p).toOption.map (·.code)).getD []

abbrev k3ThreadBody? : Except String Scale.ThreadBody := k3ThreadBodyOf? k3Spec
abbrev k3LaunchBody : List Statement := k3LaunchBodyOf k3Spec

def k3WaitStmt (waitScope waitSem : String) : Statement :=
  .invoke `T.wait_eq
    [.pos (.index `symm_flag [.atIndex (.ident `tx)]),
     .pos (.integer 11),
     .keyword `scope (.string waitScope),
     .keyword `semantics (.string waitSem)]

def k3SyncStmt : Statement := .invoke `T.sync_threads []

def k3PutArgs : List Argument :=
  [.pos (.call `T.address_of [.pos (.index `symm_buf [.atIndex (.ident `rank), .atIndex (.integer 0)])]),
   .pos (.call `T.address_of [.pos (.index `symm_buf [.atIndex (.ident `rank), .atIndex (.integer 0)])]),
   .pos (.integer 12),
   .keyword `dst_pe (.ident `pid)]

def k3PutStmt : Statement := .invoke `T.put_block k3PutArgs

def k3StStmt (stScope : String) : Statement :=
  .invoke `T.st
    [.pos (.index `symm_flag [.atIndex (.ident `rank)]),
     .pos (.integer 11),
     .keyword `scope (.string stScope),
     .keyword `sem (.string "release"),
     .keyword `dst_pe (.ident `pid)]

def k3WaitBranch (waitScope waitSem : String) : Statement :=
  .branch
    (.binary .and (.binary .lt (.ident `tx) (.integer 3)) (.binary .ne (.ident `tx) (.ident `rank)))
    [k3WaitStmt waitScope waitSem] []

def k3StBranch (stScope : String) : Statement :=
  .branch (.binary .eq (.ident `tx) (.integer 0)) [k3StStmt stScope] []

def k3MainBranch (stScope waitScope waitSem : String) : Statement :=
  .branch (.binary .eq (.ident `pid) (.ident `rank))
    [k3WaitBranch waitScope waitSem, k3SyncStmt]
    [k3PutStmt, k3SyncStmt, k3StBranch stScope]

def k3ExpectedCode (stScope waitScope waitSem : String) : List Statement :=
  [.assign (.variable `rank) (.call `T.get_rank []),
   .assign (.variable `tx) (.call `T.get_thread_binding [.pos (.integer 0)]),
   k3MainBranch stScope waitScope waitSem]

theorem k3ThreadBody_ok :
    k3ThreadBody? = .ok ⟨[], k3ExpectedCode "sys" "sys" "acquire"⟩ ∧
    Nested.uniformCheck k3LaunchBody = .ok () :=
  ⟨rfl, by decide +kernel⟩

theorem k3ThreadBody_gpu :
    k3ThreadBodyOf? k3SpecGpu = .ok ⟨[], k3ExpectedCode "gpu" "gpu" "acquire"⟩ ∧
    Nested.uniformCheck (k3LaunchBodyOf k3SpecGpu) = .ok () :=
  ⟨rfl, by decide +kernel⟩

theorem k3ThreadBody_volatile :
    k3ThreadBodyOf? k3SpecVolatile = .ok ⟨[], k3ExpectedCode "sys" "sys" "volatile"⟩ ∧
    Nested.uniformCheck (k3LaunchBodyOf k3SpecVolatile) = .ok () :=
  ⟨rfl, by decide +kernel⟩

/-- Per-thread `ScaleArgs` built directly from `p` via `ScaleArgs.ofProgram`. -/
def k3ArgsOf? (p : Program) (r pid t : Nat) : Except String ScaleArgs :=
  ScaleArgs.ofProgram p r 3 [pid] [t, 0, 0] k3Symm k3SigRegion .triv Ops.supportConservative

abbrev k3Args? (r pid t : Nat) : Except String ScaleArgs := k3ArgsOf? k3Spec r pid t

/-- Canonical `ScaleArgs` matching `ScaleArgs.ofProgram` for `(r, pid, t)`. -/
def k3Args (r pid t : Nat) : ScaleArgs where
  rank := r
  numRanks := 3
  cta := ⟨r, [pid]⟩
  grid := [3]
  binders := [`pid]
  threads := [3, 1, 1]
  threadCoord := [t, 0, 0]
  symmetric := k3Symm
  signalRegion := k3SigRegion
  tensors :=
    [(`symm_buf, .region ⟨bufAddr r 0, Expr.denseAxes [3, 12], .int, Bool.false⟩),
     (`symm_flag, .region ⟨flagAddr r 0, Expr.denseAxes [3], .int, Bool.false⟩)]
  allocs := []
  rounding := .triv
  support := Ops.supportConservative

theorem k3Args_ofProgram (r pid t : Fin 3) :
    k3Args? r.val pid.val t.val = .ok (k3Args r.val pid.val t.val) := by
  unfold k3Args? k3ArgsOf? ScaleArgs.ofProgram ScaleArgs.ofProgramCore
  rw [k3Spec_valid.2.1]
  fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl'

theorem k3Args_ofProgram_gpu (r pid t : Fin 3) :
    k3ArgsOf? k3SpecGpu r.val pid.val t.val = .ok (k3Args r.val pid.val t.val) := by
  unfold k3ArgsOf? ScaleArgs.ofProgram ScaleArgs.ofProgramCore
  rw [k3SpecGpu_valid.2.1]
  fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl'

theorem k3Args_ofProgram_volatile (r pid t : Fin 3) :
    k3ArgsOf? k3SpecVolatile r.val pid.val t.val = .ok (k3Args r.val pid.val t.val) := by
  unfold k3ArgsOf? ScaleArgs.ofProgram ScaleArgs.ofProgramCore
  rw [k3SpecVolatile_valid.2.1]
  fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl'

theorem k3Args_threadAgent (r pid : Nat) (t : Fin 3) :
    (k3Args r pid t.val).threadAgent = k3Thread r pid t.val := by
  fin_cases t <;>
    simp [k3Args, k3Thread, ScaleArgs.threadAgent, ScaleArgs.warpIdx,
      ScaleArgs.linearThreadIdx, warpSize]

/-- Participating thread map built directly from `ScaleArgs.ofProgram`. -/
def k3ThreadsOf (p : Program) : Agent → Option ScaleArgs
  | .thread ⟨r, [pid]⟩ 0 t =>
    if r < 3 ∧ pid < 3 ∧ t < 3 then (k3ArgsOf? p r pid t).toOption else none
  | _ => none

/-- S4 launch environment for K3 (`reach := .global`, symmetric `symm_buf` and `symm_flag`,
rostered 3-thread CTA phase barriers for `T.sync_threads()`). -/
def k3Env (w : CellWrites) : Dist.Launch Unit where
  program a := ⟨fun _ => ⟨a, some, fun _ => ∅, fun _ => ∅⟩, fun _ _ => .finish⟩
  start _ := none
  symm := k3Symm
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster := k3Roster
  cells := w

/-- Raw shared-frontend S4 launch directly from `Nested.threadLaunchWithPutBlock`. -/
noncomputable def k3RawLaunchOf (p : Program) (w : CellWrites) :
    Dist.Launch (Except String Cursor) :=
  Nested.threadLaunchWithPutBlock (k3Env w) k3StubState (k3ThreadsOf p)
    (k3LaunchBodyOf p) [`symm_flag]

/-! ## 2. Scoped-PC Launch Wrapper (`k3LaunchOf`) for Unconditional `SoundLaunch` -/

/-- A cursor program state tagged with its owning agent and `Expr.Scoped` invariant. -/
structure K3PC where
  owner : Agent
  pc : Except String Cursor
  isScoped : ∀ p, pc = .ok p → Expr.Scoped owner p.names

private def noRunSeg (a : Agent) : Segment := ⟨a, fun _ => none, fun _ => ∅, fun _ => ∅⟩

private theorem noRunSeg_footprintSound (a : Agent) : (noRunSeg a).FootprintSound := by
  constructor
  · intro _ _ h; cases h
  · intro _ _ h; cases h
  · intro _ _ _ _; exact ⟨rfl, rfl, fun _ h => by cases h⟩

open Classical in
/-- Lift `raw.program a` to `K3PC`, restricting `segment` to `s.owner = a` (so `s.isScoped`
discharges `FootprintSound` for every `s : K3PC`) and wrapping singleton same-agent emissions. -/
noncomputable def k3ScopeProg (raw : Dist.Launch (Except String Cursor)) (a : Agent) :
    AgentProgram K3PC where
  segment s := if s.owner = a then (raw.program a).segment s.pc else noRunSeg a
  next s σ :=
    if s.owner = a then
      match (raw.program a).next s.pc σ with
      | .finish => .finish
      | .emitGroup h t k =>
        if t = [] ∧ h.actor = a then
          .emitGroup h [] fun vs =>
            if hs : ∀ p, k vs = .ok p → Expr.Scoped a p.names then K3PC.mk a (k vs) hs
            else K3PC.mk a (.error "unscoped") (fun _ h' => by cases h')
        else .finish
    else .finish

open Classical in
/-- Shared-frontend S4 `Launch` for K3 over `K3PC`, built directly on `k3RawLaunchOf`
(`Nested.threadLaunchWithPutBlock`). -/
noncomputable def k3LaunchOf (p : Program) (w : CellWrites) : Dist.Launch K3PC where
  program := k3ScopeProg (k3RawLaunchOf p w)
  start a := match (k3RawLaunchOf p w).start a with
    | none => none
    | some pc =>
      if hs : ∀ p, pc = .ok p → Expr.Scoped a p.names then some (K3PC.mk a pc hs)
      else some (K3PC.mk a (.error "unscoped start") (fun _ h' => by cases h'))
  symm := k3Symm
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster := k3Roster
  cells := w

noncomputable abbrev k3Launch (w : CellWrites) : Dist.Launch K3PC := k3LaunchOf k3Spec w

/-! ## 3. Exact Stage Cursors and Reduction of `Nested.programWithPutBlock` -/

theorem k3_putBlock_elems (t : Fin 3) :
    PutBlockCut.elems 3 4 12 t.val = [4 * t.val, 4 * t.val + 1, 4 * t.val + 2, 4 * t.val + 3] := by
  fin_cases t <;> decide

private theorem k3_putBlock_elems_get (t : Fin 3) (j : Fin 4) :
    (PutBlockCut.elems 3 4 12 t.val)[j.val]? = some (4 * t.val + j.val) := by
  fin_cases t <;> fin_cases j <;> decide

private theorem k3_putBlock_elems_len (t : Fin 3) :
    (PutBlockCut.elems 3 4 12 t.val).length = 4 := by
  fin_cases t <;> decide

def k3InitNames (r pid : Nat) : List (Name × Expr.Scalar) :=
  [(`pid, .integer pid),
   (`symm_buf, .region ⟨bufAddr r 0, Expr.denseAxes [3, 12], .int, Bool.false⟩),
   (`symm_flag, .region ⟨flagAddr r 0, Expr.denseAxes [3], .int, Bool.false⟩)]

def k3Fixed : List Name := [`symm_buf, `symm_flag, `pid]

def k3ActiveNames (r pid t : Nat) : List (Name × Expr.Scalar) :=
  [(`tx, .integer t),
   (`rank, .integer r),
   (MemCut.ranksName, .integer 3),
   (SyncCut.threadsName, .integer 3)] ++ k3InitNames r pid

def k3InitCur (stScope waitScope waitSem : String) (r pid t : Nat) : Cursor where
  names := k3InitNames r pid
  fixed := k3Fixed
  floats := none
  todo :=
    [SyncCut.declareThreads 3, MemCut.declareRanks 3,
     .assign (.variable `rank) (.integer r),
     .assign (.variable `tx) (.integer t),
     k3MainBranch stScope waitScope waitSem]
  signals := [`symm_flag]

def k3WaitSyncArrCur (r pid t : Nat) : Cursor where
  names := k3ActiveNames r pid t
  fixed := k3Fixed
  floats := none
  todo := [k3SyncStmt]
  signals := [`symm_flag]

def k3WaitSyncWaitCur (r pid t : Nat) : Cursor where
  names := (SyncCut.phaseName, .integer 1) :: k3ActiveNames r pid t
  fixed := k3Fixed
  floats := none
  todo := [k3SyncStmt]
  signals := [`symm_flag]

def k3PutCur (stScope : String) (r pid t k : Nat) (val : Option Expr.Scalar) : Cursor where
  names := PutCut.bind k val (k3ActiveNames r pid t)
  fixed := k3Fixed
  floats := none
  todo := [k3PutStmt, k3SyncStmt, k3StBranch stScope]
  signals := [`symm_flag]

def k3SendSyncArrCur (stScope : String) (r pid t : Nat) : Cursor where
  names := k3ActiveNames r pid t
  fixed := k3Fixed
  floats := none
  todo := [k3SyncStmt, k3StBranch stScope]
  signals := [`symm_flag]

def k3SendSyncWaitCur (stScope : String) (r pid t : Nat) : Cursor where
  names := (SyncCut.phaseName, .integer 1) :: k3ActiveNames r pid t
  fixed := k3Fixed
  floats := none
  todo := [k3SyncStmt, k3StBranch stScope]
  signals := [`symm_flag]

def k3AfterSyncCur (stScope : String) (r pid t : Nat) : Cursor where
  names := (SyncCut.phaseName, .integer 2) :: (SyncCut.phaseName, .integer 1) :: k3ActiveNames r pid t
  fixed := k3Fixed
  floats := none
  todo := [k3StBranch stScope]
  signals := [`symm_flag]

def k3DoneCur (r pid t : Nat) : Cursor where
  names := (SyncCut.phaseName, .integer 2) :: (SyncCut.phaseName, .integer 1) :: k3ActiveNames r pid t
  fixed := k3Fixed
  floats := none
  todo := []
  signals := [`symm_flag]

private theorem k3InitNames_scoped (r pid t : Nat) :
    Expr.Scoped (k3Thread r pid t) (k3InitNames r pid) := by
  intro n reg hmem
  simp only [k3InitNames, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq,
    Expr.Scalar.region.injEq] at hmem
  rcases hmem with ⟨-, h⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩
  · cases h
  · rw [ViewName.visible_iff_accessible]; exact True.intro
  · rw [ViewName.visible_iff_accessible]; exact True.intro

private theorem k3ActiveNames_scoped (r pid t : Nat) :
    Expr.Scoped (k3Thread r pid t) (k3ActiveNames r pid t) := by
  intro n reg hmem
  simp only [k3ActiveNames, List.cons_append, List.nil_append, List.mem_cons, Prod.mk.injEq] at hmem
  rcases hmem with ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩ | h
  · cases h
  · cases h
  · cases h
  · cases h
  · exact k3InitNames_scoped r pid t n reg h

private theorem k3PhaseNames_scoped_1 (r pid t : Nat) :
    Expr.Scoped (k3Thread r pid t) ((SyncCut.phaseName, .integer 1) :: k3ActiveNames r pid t) := by
  intro n reg hmem
  simp only [List.mem_cons, Prod.mk.injEq] at hmem
  rcases hmem with ⟨-, h⟩ | h
  · cases h
  · exact k3ActiveNames_scoped r pid t n reg h

private theorem k3Phase2Names_scoped (r pid t : Nat) :
    Expr.Scoped (k3Thread r pid t)
      ((SyncCut.phaseName, .integer 2) :: (SyncCut.phaseName, .integer 1) :: k3ActiveNames r pid t) := by
  intro n reg hmem
  simp only [List.mem_cons, Prod.mk.injEq] at hmem
  rcases hmem with ⟨-, h⟩ | ⟨-, h⟩ | h
  · cases h
  · cases h
  · exact k3ActiveNames_scoped r pid t n reg h

private theorem k3PutCur_scoped (stScope : String) (r pid t k : Nat) (val : Option Expr.Scalar)
    (hval : ∀ reg, val ≠ some (.region reg)) :
    Expr.Scoped (k3Thread r pid t) (k3PutCur stScope r pid t k val).names := by
  intro n reg hmem
  cases val with
  | none =>
    simp only [k3PutCur, PutCut.bind, List.mem_cons, Prod.mk.injEq] at hmem
    rcases hmem with ⟨-, h⟩ | h
    · cases h
    · exact k3ActiveNames_scoped r pid t n reg h
  | some v =>
    simp only [k3PutCur, PutCut.bind, List.mem_cons, Prod.mk.injEq] at hmem
    rcases hmem with ⟨-, h⟩ | ⟨-, h⟩ | h
    · cases h
    · exact absurd (congrArg some h.symm) (hval reg)
    · exact k3ActiveNames_scoped r pid t n reg h

private theorem k3ActiveNames_clear (r pid t : Nat) :
    PutCut.clear (k3ActiveNames r pid t) = k3ActiveNames r pid t := by
  simp [k3ActiveNames, k3InitNames, PutCut.clear, PutCut.reserved, PutCut.stepName,
    PutCut.valueName, MemCut.ranksName, SyncCut.threadsName]

private theorem k3PutCur_clear (stScope : String) (r pid t k : Nat) (val : Option Expr.Scalar) :
    PutCut.clear (k3PutCur stScope r pid t k val).names = k3ActiveNames r pid t := by
  change PutCut.clear (PutCut.bind k val (k3ActiveNames r pid t)) = k3ActiveNames r pid t
  rw [PutCut.clear_bind, k3ActiveNames_clear]

private theorem k3Start_repaired (w : CellWrites) (r pid t : Fin 3) :
    (k3RawLaunchOf k3Spec w).start (k3Thread r.val pid.val t.val) =
      some (.ok (k3InitCur "sys" "sys" "acquire" r.val pid.val t.val)) := by
  have hth : k3ThreadsOf k3Spec (k3Thread r.val pid.val t.val) = some (k3Args r.val pid.val t.val) := by
    simp [k3ThreadsOf, k3Thread, r.isLt, pid.isLt, t.isLt, k3Args_ofProgram r pid t, Except.toOption]
  have hbody : k3LaunchBodyOf k3Spec =
      SyncCut.declareThreads 3 :: MemCut.declareRanks 3 :: k3ExpectedCode "sys" "sys" "acquire" := by
    simp [k3LaunchBodyOf, k3ThreadBody_ok.1, Except.toOption]
  unfold k3RawLaunchOf Nested.threadLaunchWithPutBlock Nested.threadLaunchWith
  simp only [Nested.threadLaunch, Scale.threadLaunch, hth,
    k3Args_threadAgent r.val pid.val t, ↓reduceIte, Option.map_some, hbody]
  fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl'

private theorem k3Start_gpu (w : CellWrites) (r pid t : Fin 3) :
    (k3RawLaunchOf k3SpecGpu w).start (k3Thread r.val pid.val t.val) =
      some (.ok (k3InitCur "gpu" "gpu" "acquire" r.val pid.val t.val)) := by
  have hth : k3ThreadsOf k3SpecGpu (k3Thread r.val pid.val t.val) = some (k3Args r.val pid.val t.val) := by
    simp [k3ThreadsOf, k3Thread, r.isLt, pid.isLt, t.isLt, k3Args_ofProgram_gpu r pid t, Except.toOption]
  have hbody : k3LaunchBodyOf k3SpecGpu =
      SyncCut.declareThreads 3 :: MemCut.declareRanks 3 :: k3ExpectedCode "gpu" "gpu" "acquire" := by
    simp [k3LaunchBodyOf, k3ThreadBody_gpu.1, Except.toOption]
  unfold k3RawLaunchOf Nested.threadLaunchWithPutBlock Nested.threadLaunchWith
  simp only [Nested.threadLaunch, Scale.threadLaunch, hth,
    k3Args_threadAgent r.val pid.val t, ↓reduceIte, Option.map_some, hbody]
  fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl'

private theorem k3Start_volatile (w : CellWrites) (r pid t : Fin 3) :
    (k3RawLaunchOf k3SpecVolatile w).start (k3Thread r.val pid.val t.val) =
      some (.ok (k3InitCur "sys" "sys" "volatile" r.val pid.val t.val)) := by
  have hth : k3ThreadsOf k3SpecVolatile (k3Thread r.val pid.val t.val) = some (k3Args r.val pid.val t.val) := by
    simp [k3ThreadsOf, k3Thread, r.isLt, pid.isLt, t.isLt, k3Args_ofProgram_volatile r pid t, Except.toOption]
  have hbody : k3LaunchBodyOf k3SpecVolatile =
      SyncCut.declareThreads 3 :: MemCut.declareRanks 3 :: k3ExpectedCode "sys" "sys" "volatile" := by
    simp [k3LaunchBodyOf, k3ThreadBody_volatile.1, Except.toOption]
  unfold k3RawLaunchOf Nested.threadLaunchWithPutBlock Nested.threadLaunchWith
  simp only [Nested.threadLaunch, Scale.threadLaunch, hth,
    k3Args_threadAgent r.val pid.val t, ↓reduceIte, Option.map_some, hbody]
  fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl'

private theorem k3RawLaunch_program_of (p : Program)
    (hargs : ∀ r pid t : Fin 3, k3ArgsOf? p r.val pid.val t.val = .ok (k3Args r.val pid.val t.val))
    (w : CellWrites) (r pid t : Fin 3) :
    (k3RawLaunchOf p w).program (k3Thread r.val pid.val t.val) =
      Nested.programWithPutBlock (k3Args r.val pid.val t.val).worker k3SigRegion := by
  have hth : k3ThreadsOf p (k3Thread r.val pid.val t.val) = some (k3Args r.val pid.val t.val) := by
    simp [k3ThreadsOf, k3Thread, r.isLt, pid.isLt, t.isLt, hargs r pid t, Except.toOption]
  simp only [k3RawLaunchOf, Nested.threadLaunchWithPutBlock, Nested.threadLaunchWith, hth,
    k3Args_threadAgent r.val pid.val t, ↓reduceIte]
  rfl

/-! ### Generic Walk Evaluation Helpers -/

private theorem nested_flat_empty_step {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor}
    {nxt : Next (Except String Cursor)}
    (hp : p.pending = none) (hcode : p.code = [])
    (hcut : p.cutAfterWithPutBlock ctx layout (p.frame (.single default)) = .ok nxt)
    (σ : DistState) :
    ((Nested.programWithPutBlock ctx layout).segment (.ok p)).reads σ = ∅ ∧
    ((Nested.programWithPutBlock ctx layout).segment (.ok p)).writes σ = ∅ ∧
    ((Nested.programWithPutBlock ctx layout).segment (.ok p)).run σ = some σ ∧
    (Nested.programWithPutBlock ctx layout).next (.ok p) σ = nxt := by
  have hflat : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.false := by
    rw [hcode]; rfl
  have hwalk : Nested.walkWithPutBlock ctx layout p =
      Nested.flatWith Cursor.resolveCutWithPutBlock ctx layout p := by
    unfold Nested.walkWithPutBlock Nested.walkWith; rw [hflat]; rfl
  have heff : (p.effect ctx).run (p.frame σ) = .ok (p.frame σ) := by
    unfold Cursor.effect Cursor.localPrefix; rw [hflat, hp, hcode]; rfl
  have hcutσ : p.cutAfterWithPutBlock ctx layout (p.frame σ) = .ok nxt := hcut
  have hchk : (p.checkedEffectWithPutBlock ctx layout).run (p.frame σ) = .ok (p.frame σ) := by
    change ((p.effect ctx).run (p.frame σ) >>= fun f =>
      p.cutAfterWithPutBlock ctx layout f >>= fun _ => Except.ok f) = Except.ok (p.frame σ)
    rw [heff]; simp [Bind.bind, Except.bind, hcutσ]
  have hwr : (Nested.walkWithPutBlock ctx layout p).run (p.frame σ) = .ok (p.frame σ, p.rest) := by
    rw [hwalk]; simp [Nested.flatWith, hchk]
  have hresCut : (Nested.resume p p.rest).cutAfterWithPutBlock ctx layout (p.frame σ) = .ok nxt := by
    have hrr : (Nested.resume p p.rest).rest = p.rest := by
      cases h : p.rest with
      | nil => rfl
      | cons s ss =>
        show List.dropWhile (fun s => !Cursor.site p.signals s) (s :: ss) = s :: ss
        exact List.dropWhile_cons_of_neg (by simp [Cursor.rest_head h])
    have heq : (Nested.resume p p.rest).cutAfterWithPutBlock ctx layout (p.frame σ) =
        p.cutAfterWithPutBlock ctx layout (p.frame σ) := by
      unfold Cursor.cutAfterWithPutBlock Cursor.cutAfterWith; rw [hrr]; rfl
    rw [heq]; exact hcutσ
  refine ⟨?_, ?_, ?_, ?_⟩
  · show (Nested.walkWithPutBlock ctx layout p).reads (p.frame σ) = ∅
    rw [hwalk]
    simp only [Nested.flatWith, Cursor.checkedEffectWith, Fx.seq, Fx.cond, Cursor.effect,
      Cursor.localPrefix, hp, hcode, Macro.anyNestedList, Bool.false_eq_true, ↓reduceIte,
      LocalWord.writeback, Fx.ok, stmtsFx, Bind.bind, Except.bind, Set.empty_union, Set.union_empty]
    cases p.cutAfterWith Cursor.resolveCutWithPutBlock ctx layout (p.frame σ) <;> simp
  · show (Nested.walkWithPutBlock ctx layout p).writes (p.frame σ) = ∅
    rw [hwalk]
    simp only [Nested.flatWith, Cursor.checkedEffectWith, Fx.seq, Fx.cond, Cursor.effect,
      Cursor.localPrefix, hp, hcode, Macro.anyNestedList, Bool.false_eq_true, ↓reduceIte,
      LocalWord.writeback, Fx.ok, stmtsFx, Bind.bind, Except.bind, Set.empty_union, Set.union_empty]
    cases p.cutAfterWith Cursor.resolveCutWithPutBlock ctx layout (p.frame σ) <;> simp
  · show (Prod.fst <$> (Nested.walkWithPutBlock ctx layout p).run (p.frame σ)).toOption.map (·.memory) = some σ
    rw [hwr]; rfl
  · show ((Nested.walkWithPutBlock ctx layout p).run (p.frame σ) >>= fun fr =>
      (Nested.resume p fr.2).cutAfterWithPutBlock ctx layout fr.1).toOption.getD .finish = nxt
    rw [hwr]; simp only [Bind.bind, Except.bind, hresCut]; rfl

private theorem walk_seq_eval {A : Fx} {f g : Expr.Frame}
    (hrun : A.run f = .ok g) (hreads : A.reads f = ∅) (hwrites : A.writes f = ∅) (W : Walk) :
    (Walk.seq A W).reads f = W.reads g ∧
    (Walk.seq A W).writes f = W.writes g ∧
    (Walk.seq A W).run f = W.run g := by
  refine ⟨?_, ?_, ?_⟩
  · show A.reads f ∪ (match A.run f with | .ok x => W.reads x | .error _ => ∅) = W.reads g
    rw [hreads, hrun]; exact Set.empty_union _
  · show A.writes f ∪ (match A.run f with | .ok x => W.writes x | .error _ => ∅) = W.writes g
    rw [hwrites, hrun]; exact Set.empty_union _
  · show A.run f >>= W.run = W.run g
    rw [hrun]; rfl

private theorem walk_cond_eval {α : Type} {g : Expr.Frame → Except String α} {G : Expr.Frame → Set Addr}
    {f : Expr.Frame} {v : α}
    (hrun : g f = .ok v) (hreads : G f = ∅) (k : α → Walk) :
    (Walk.cond g G k).reads f = (k v).reads f ∧
    (Walk.cond g G k).writes f = (k v).writes f ∧
    (Walk.cond g G k).run f = (k v).run f := by
  refine ⟨?_, ?_, ?_⟩
  · show G f ∪ (match g f with | .ok x => (k x).reads f | .error _ => ∅) = (k v).reads f
    rw [hreads, hrun]; exact Set.empty_union _
  · show (match g f with | .ok x => (k x).writes f | .error _ => ∅) = (k v).writes f
    rw [hrun]
  · show g f >>= (fun x => (k x).run f) = (k v).run f
    rw [hrun]; rfl

private theorem walk_leaf_eval {chk : Expr.Frame → Except String Unit} {r : List Statement}
    {f : Expr.Frame} :
    (Walk.leaf chk r).reads f = ∅ ∧
    (Walk.leaf chk r).writes f = ∅ ∧
    (Walk.leaf chk r).run f = (fun _ => (f, r)) <$> chk f := by
  refine ⟨?_, ?_, rfl⟩
  · simp only [Walk.leaf, Fx.cond, Fx.ok]
    cases chk f <;> exact Set.empty_union _
  · simp only [Walk.leaf, Fx.cond, Fx.ok]
    cases chk f <;> rfl

private theorem stmtFx_var_int {ctx : Worker} {f : Expr.Frame} {n : Name} {v : Value} {z : Int}
    (hnonCall : ∀ c args, v ≠ .call c args)
    (hstep : Expr.step f (.assign (.variable n) v) = .ok { f with names := (n, .integer z) :: f.names })
    (hreads : Expr.evalReads f v = ∅) :
    (stmtFx ctx (.assign (.variable n) v)).reads f = ∅ ∧
    (stmtFx ctx (.assign (.variable n) v)).writes f = ∅ ∧
    (stmtFx ctx (.assign (.variable n) v)).run f = .ok { f with names := (n, .integer z) :: f.names } := by
  have hfx : stmtFx ctx (.assign (.variable n) v) = stepFx (.assign (.variable n) v) := by
    cases v with
    | call c args => exact absurd rfl (hnonCall c args)
    | _ => rfl
  rw [hfx]
  refine ⟨?_, rfl, hstep⟩
  show Expr.stepReads f (.assign (.variable n) v) = ∅
  exact hreads

/-! ### Stage-by-Stage Reduction of `Nested.programWithPutBlock` -/

private theorem k3_putBlockPlan (stScope : String) (r pid t : Fin 3) (hne : pid ≠ r) :
    (k3SendSyncArrCur stScope r.val pid.val t.val).putBlockPlan (k3Thread r.val pid.val t.val) k3PutArgs =
      .ok (⟨bufAddr r.val (r.val * 12), bufAddr pid.val (r.val * 12), 12⟩, 4) := by
  fin_cases r <;> fin_cases pid <;> fin_cases t <;>
    first | exact absurd rfl hne | rfl'

private theorem k3_resolvePut_load (stScope : String) (r pid t : Fin 3) (hne : pid ≠ r) (j : Fin 4)
    (q : Cursor) (hq : q.names = PutCut.bind (2 * j.val) none (k3ActiveNames r.val pid.val t.val) ∨
      (j.val = 0 ∧ q.names = k3ActiveNames r.val pid.val t.val))
    (hfix : q.fixed = k3Fixed) (hfl : q.floats = none)
    (htodo : q.todo = [k3SyncStmt, k3StBranch stScope]) (hsig : q.signals = [`symm_flag])
    (hpend : q.pending = none) (hterm : q.terminal = none) :
    q.resolvePutBlock k3PutStmt (k3Thread r.val pid.val t.val) k3PutArgs =
      .ok (.emitGroup ⟨k3Thread r.val pid.val t.val,
        .access .load (bufAddr r.val (r.val * 12 + (4 * t.val + j.val))) .plain, .noValue⟩ []
        (PutCut.loadResult fun v => k3PutCur stScope r.val pid.val t.val (2 * j.val + 1) v)) := by
  have hclear : PutCut.clear q.names = k3ActiveNames r.val pid.val t.val := by
    rcases hq with h | ⟨_, h⟩
    · rw [h, PutCut.clear_bind, k3ActiveNames_clear]
    · rw [h, k3ActiveNames_clear]
  have hputDone : q.putDone = k3SendSyncArrCur stScope r.val pid.val t.val := by
    cases q; simp only at hfix hfl htodo hsig hpend hterm hclear
    subst hfix hfl htodo hsig hpend hterm
    simp [Cursor.putDone, k3SendSyncArrCur, hclear]
  have hputNext : ∀ v, q.putNext k3PutStmt (2 * j.val + 1) v =
      k3PutCur stScope r.val pid.val t.val (2 * j.val + 1) v := by
    intro v; cases q; simp only at hfix hfl htodo hsig hpend hterm hclear
    subst hfix hfl htodo hsig hpend hterm
    simp [Cursor.putNext, k3PutCur, hclear]
  have hth : SyncCut.threadsOf q.names = .ok 3 := by
    rcases hq with h | ⟨_, h⟩
    · rw [h]; fin_cases r <;> fin_cases pid <;> fin_cases t <;> fin_cases j <;> rfl
    · rw [h]; fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl
  have hst : PutCut.stepOf q.names = .ok (2 * j.val) := by
    rcases hq with h | ⟨hj0, h⟩
    · rw [h, PutCut.stepOf_bind]
    · rw [h, hj0]; fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl
  have hplan : q.putDone.putBlockPlan (k3Thread r.val pid.val t.val) k3PutArgs =
      .ok (⟨bufAddr r.val (r.val * 12), bufAddr pid.val (r.val * 12), 12⟩, 4) := by
    rw [hputDone]; exact k3_putBlockPlan stScope r pid t hne
  unfold Cursor.resolvePutBlock
  rw [hplan]
  simp only [k3Thread, hth, hst,
    Bind.bind, Except.bind, Pure.pure, Except.pure, t.isLt, ↓reduceIte]
  unfold PutBlockCut.step
  have hdiv : 2 * j.val / 2 = j.val := by omega
  have hmod : 2 * j.val % 2 = 0 := by omega
  simp only [hdiv, k3_putBlock_elems_get t j, PutBlockCut.row_args, hmod, ↓reduceIte,
    PutCut.shift, bufAddr]
  have hfn : q.putNext k3PutStmt (2 * j.val + 1) =
      (fun v => k3PutCur stScope r.val pid.val t.val (2 * j.val + 1) v) := funext hputNext
  rw [hfn]; rfl

private theorem k3_resolvePut_store (stScope : String) (r pid t : Fin 3) (hne : pid ≠ r) (j : Fin 4)
    (v : Expr.Scalar) (c : MemCell) (hc : PutCut.ofScalar v = some c) :
    let q := { k3PutCur stScope r.val pid.val t.val (2 * j.val + 1) (some v) with
      todo := [k3SyncStmt, k3StBranch stScope] }
    q.resolvePutBlock k3PutStmt (k3Thread r.val pid.val t.val) k3PutArgs =
      .ok (.emitGroup ⟨k3Thread r.val pid.val t.val,
        .access .store (bufAddr pid.val (r.val * 12 + (4 * t.val + j.val))) .plain, .store c⟩ []
        fun _ => .ok (if j.val + 1 < 4 then k3PutCur stScope r.val pid.val t.val (2 * j.val + 2) none
          else k3SendSyncArrCur stScope r.val pid.val t.val)) := by
  intro q
  have hclear : PutCut.clear q.names = k3ActiveNames r.val pid.val t.val := by
    dsimp only [q, k3PutCur]; rw [PutCut.clear_bind, k3ActiveNames_clear]
  have hputDone : q.putDone = k3SendSyncArrCur stScope r.val pid.val t.val := by
    dsimp only [Cursor.putDone, q, k3PutCur, k3SendSyncArrCur]
    rw [PutCut.clear_bind, k3ActiveNames_clear]
  have hputNext : q.putNext k3PutStmt (2 * j.val + 2) none =
      k3PutCur stScope r.val pid.val t.val (2 * j.val + 2) none := by
    dsimp only [Cursor.putNext, q, k3PutCur]
    rw [PutCut.clear_bind, k3ActiveNames_clear]
  have hth : SyncCut.threadsOf q.names = .ok 3 := by
    have hlu : q.names.lookup SyncCut.threadsName = some (.integer 3) := by
      dsimp only [q, k3PutCur, PutCut.bind, k3ActiveNames, k3InitNames]
      rfl'
    simp [SyncCut.threadsOf, hlu]
  have hst : PutCut.stepOf q.names = .ok (2 * j.val + 1) := by
    dsimp only [q, k3PutCur]; exact PutCut.stepOf_bind _ _ _
  have hlv : q.names.lookup PutCut.valueName = some v := by
    dsimp only [q, k3PutCur]; exact PutCut.lookup_value_bind _ _ _
  have hplan : q.putDone.putBlockPlan (k3Thread r.val pid.val t.val) k3PutArgs =
      .ok (⟨bufAddr r.val (r.val * 12), bufAddr pid.val (r.val * 12), 12⟩, 4) := by
    rw [hputDone]; exact k3_putBlockPlan stScope r pid t hne
  unfold Cursor.resolvePutBlock
  rw [hplan]
  simp only [k3Thread, hth, hst, hlv,
    Bind.bind, Except.bind, Pure.pure, Except.pure, t.isLt, ↓reduceIte]
  unfold PutBlockCut.step
  have hdiv : (2 * j.val + 1) / 2 = j.val := by omega
  have hmod : (2 * j.val + 1) % 2 = 1 := by omega
  simp only [hdiv, k3_putBlock_elems_get t j, PutBlockCut.row_args, hmod,
    show (1 : Nat) ≠ 0 by decide, ↓reduceIte, hc, k3_putBlock_elems_len t,
    PutCut.shift, bufAddr, hputNext, hputDone]
  rfl

private theorem k3_stage_put_load (stScope : String) (r pid t : Fin 3) (hne : pid ≠ r)
    (j : Fin 4) (σ : DistState) :
    let ctx := (k3Args r.val pid.val t.val).worker
    let p := k3PutCur stScope r.val pid.val t.val (2 * j.val) none
    ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok p)).reads σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok p)).writes σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok p)).run σ = some σ ∧
    (Nested.programWithPutBlock ctx k3SigRegion).next (.ok p) σ =
      .emitGroup ⟨k3Thread r.val pid.val t.val,
        .access .load (bufAddr r.val (r.val * 12 + (4 * t.val + j.val))) .plain, .noValue⟩ []
        (PutCut.loadResult fun v => k3PutCur stScope r.val pid.val t.val (2 * j.val + 1) v) := by
  intro ctx p
  apply nested_flat_empty_step rfl (by simp [p, k3PutCur, Cursor.code, Cursor.site, k3PutStmt]) _ σ
  have hres : p.rest = [k3PutStmt, k3SyncStmt, k3StBranch stScope] := by
    simp [p, k3PutCur, Cursor.rest, Cursor.site, k3PutStmt]
  unfold Cursor.cutAfterWithPutBlock Cursor.cutAfterWith
  rw [hres]
  change (Cursor.start (p.frame (.single default)) [k3SyncStmt, k3StBranch stScope] [`symm_flag]).resolveCutWithPutBlock
    k3PutStmt ctx.agent k3SigRegion = _
  have hag : ctx.agent = k3Thread r.val pid.val t.val := by
    rw [ScaleArgs.worker_agent]; exact k3Args_threadAgent r.val pid.val t
  rw [hag]
  exact k3_resolvePut_load stScope r pid t hne j _ (Or.inl rfl) rfl rfl rfl rfl rfl rfl

private theorem k3_stage_put_store (stScope : String) (r pid t : Fin 3) (hne : pid ≠ r)
    (j : Fin 4) (v : Expr.Scalar) (c : MemCell) (hc : PutCut.ofScalar v = some c) (σ : DistState) :
    let ctx := (k3Args r.val pid.val t.val).worker
    let p := k3PutCur stScope r.val pid.val t.val (2 * j.val + 1) (some v)
    ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok p)).reads σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok p)).writes σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok p)).run σ = some σ ∧
    (Nested.programWithPutBlock ctx k3SigRegion).next (.ok p) σ =
      .emitGroup ⟨k3Thread r.val pid.val t.val,
        .access .store (bufAddr pid.val (r.val * 12 + (4 * t.val + j.val))) .plain, .store c⟩ []
        fun _ => .ok (if j.val + 1 < 4 then k3PutCur stScope r.val pid.val t.val (2 * j.val + 2) none
          else k3SendSyncArrCur stScope r.val pid.val t.val) := by
  intro ctx p
  apply nested_flat_empty_step rfl (by simp [p, k3PutCur, Cursor.code, Cursor.site, k3PutStmt]) _ σ
  have hres : p.rest = [k3PutStmt, k3SyncStmt, k3StBranch stScope] := by
    simp [p, k3PutCur, Cursor.rest, Cursor.site, k3PutStmt]
  unfold Cursor.cutAfterWithPutBlock Cursor.cutAfterWith
  rw [hres]
  have hag : ctx.agent = k3Thread r.val pid.val t.val := by
    rw [ScaleArgs.worker_agent]; exact k3Args_threadAgent r.val pid.val t
  rw [hag]
  exact k3_resolvePut_store stScope r pid t hne j v c hc

private theorem k3_stage_send_sync_arr (stScope : String) (r pid t : Fin 3) (σ : DistState) :
    let ctx := (k3Args r.val pid.val t.val).worker
    let p := k3SendSyncArrCur stScope r.val pid.val t.val
    ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok p)).reads σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok p)).writes σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok p)).run σ = some σ ∧
    (Nested.programWithPutBlock ctx k3SigRegion).next (.ok p) σ =
      .emitGroup ⟨k3Thread r.val pid.val t.val, SyncCut.half ⟨r.val, [pid.val]⟩ 3 0, .noValue⟩ []
        fun _ => .ok (k3SendSyncWaitCur stScope r.val pid.val t.val) := by
  intro ctx p
  apply nested_flat_empty_step rfl rfl _ σ
  dsimp only [ctx, p]
  fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl'

private theorem k3_stage_send_sync_wait (stScope : String) (r pid t : Fin 3) (σ : DistState) :
    let ctx := (k3Args r.val pid.val t.val).worker
    let p := k3SendSyncWaitCur stScope r.val pid.val t.val
    ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok p)).reads σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok p)).writes σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok p)).run σ = some σ ∧
    (Nested.programWithPutBlock ctx k3SigRegion).next (.ok p) σ =
      .emitGroup ⟨k3Thread r.val pid.val t.val, SyncCut.half ⟨r.val, [pid.val]⟩ 3 1, .noValue⟩ []
        fun _ => .ok (k3AfterSyncCur stScope r.val pid.val t.val) := by
  intro ctx p
  apply nested_flat_empty_step rfl rfl _ σ
  dsimp only [ctx, p]
  fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl'

private theorem k3_stage_wait_sync_arr (r pid t : Fin 3) (σ : DistState) :
    let ctx := (k3Args r.val pid.val t.val).worker
    let p := k3WaitSyncArrCur r.val pid.val t.val
    ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok p)).reads σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok p)).writes σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok p)).run σ = some σ ∧
    (Nested.programWithPutBlock ctx k3SigRegion).next (.ok p) σ =
      .emitGroup ⟨k3Thread r.val pid.val t.val, SyncCut.half ⟨r.val, [pid.val]⟩ 3 0, .noValue⟩ []
        fun _ => .ok (k3WaitSyncWaitCur r.val pid.val t.val) := by
  intro ctx p
  apply nested_flat_empty_step rfl rfl _ σ
  dsimp only [ctx, p]
  fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl'

private theorem k3_stage_wait_sync_wait (r pid t : Fin 3) (σ : DistState) :
    let ctx := (k3Args r.val pid.val t.val).worker
    let p := k3WaitSyncWaitCur r.val pid.val t.val
    ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok p)).reads σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok p)).writes σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok p)).run σ = some σ ∧
    (Nested.programWithPutBlock ctx k3SigRegion).next (.ok p) σ =
      .emitGroup ⟨k3Thread r.val pid.val t.val, SyncCut.half ⟨r.val, [pid.val]⟩ 3 1, .noValue⟩ []
        fun _ => .ok (k3DoneCur r.val pid.val t.val) := by
  intro ctx p
  apply nested_flat_empty_step rfl rfl _ σ
  dsimp only [ctx, p]
  fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl'

private theorem k3_stage_done (r pid t : Fin 3) (σ : DistState) :
    let ctx := (k3Args r.val pid.val t.val).worker
    let p := k3DoneCur r.val pid.val t.val
    ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok p)).reads σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok p)).writes σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok p)).run σ = some σ ∧
    (Nested.programWithPutBlock ctx k3SigRegion).next (.ok p) σ = .finish := by
  intro ctx p
  exact nested_flat_empty_step rfl rfl rfl σ

private theorem k3_stage_after_sync_t0 (stScope : String) (sm : Dist.Mode)
    (hmem : (stScope = "sys" ∧ sm = .atomic .sys .release) ∨ (stScope = "gpu" ∧ sm = .atomic .gpu .release))
    (r pid : Fin 3) (σ : DistState) :
    let ctx := (k3Args r.val pid.val 0).worker
    let p := k3AfterSyncCur stScope r.val pid.val 0
    ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok p)).reads σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok p)).writes σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok p)).run σ = some σ ∧
    (Nested.programWithPutBlock ctx k3SigRegion).next (.ok p) σ =
      .emitGroup ⟨k3Thread r.val pid.val 0,
        .access .store (flagAddr pid.val r.val) sm, .store (.of .nat 11)⟩ []
        fun _ => .ok (k3DoneCur r.val pid.val 0) := by
  intro ctx p
  have hcut : (Nested.resume p [k3StStmt stScope]).cutAfterWithPutBlock ctx k3SigRegion (p.frame σ) =
      .ok (.emitGroup ⟨k3Thread r.val pid.val 0,
        .access .store (flagAddr pid.val r.val) sm, .store (.of .nat 11)⟩ []
        fun _ => .ok (k3DoneCur r.val pid.val 0)) := by
    have hag : ctx.agent = k3Thread r.val pid.val 0 := by
      rw [ScaleArgs.worker_agent]; exact k3Args_threadAgent r.val pid.val 0
    have hrest : (Nested.resume p [k3StStmt stScope]).rest = [k3StStmt stScope] := by
      simp [Nested.resume, p, k3AfterSyncCur, Cursor.rest, Cursor.site, k3StStmt]
    unfold Cursor.cutAfterWithPutBlock Cursor.cutAfterWith
    rw [hrest, hag]
    dsimp only [Nested.resume, p, k3AfterSyncCur]
    rw [Cursor.resolveCutWithPutBlock_other _ _ _ _ (fun _ h => by simp [k3StStmt] at h)]
    rcases hmem with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> (fin_cases r <;> fin_cases pid <;> rfl')
  have hnested : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.true := rfl
  have hW : Nested.walkWithPutBlock ctx k3SigRegion p =
      Walk.seq (LocalWord.writeback ctx none)
        (Walk.cond (Expr.eval · (.binary .eq (.ident `tx) (.integer 0)))
          (Expr.evalReads · (.binary .eq (.ident `tx) (.integer 0)))
          fun
            | .boolean Bool.true => Walk.leaf (Nested.checkWith Cursor.resolveCutWithPutBlock ctx k3SigRegion p [k3StStmt stScope]) [k3StStmt stScope]
            | .boolean Bool.false => Walk.leaf (Nested.checkWith Cursor.resolveCutWithPutBlock ctx k3SigRegion p []) []
            | _ => Walk.fail "expected a boolean condition") := by
    unfold Nested.walkWithPutBlock Nested.walkWith; rw [hnested]; rfl
  have h0 := walk_seq_eval (A := LocalWord.writeback ctx none) (f := p.frame σ) (g := p.frame σ) rfl rfl rfl
  have hev : Expr.eval (p.frame σ) (.binary .eq (.ident `tx) (.integer 0)) = .ok (.boolean Bool.true) := by
    dsimp only [p]; fin_cases r <;> fin_cases pid <;> rfl'
  have hrd : Expr.evalReads (p.frame σ) (.binary .eq (.ident `tx) (.integer 0)) = ∅ := by
    simp [Expr.evalReads]
  have hc := walk_cond_eval (g := (Expr.eval · (.binary .eq (.ident `tx) (.integer 0))))
    (G := (Expr.evalReads · (.binary .eq (.ident `tx) (.integer 0)))) hev hrd
  have hl := walk_leaf_eval (chk := Nested.checkWith Cursor.resolveCutWithPutBlock ctx k3SigRegion p [k3StStmt stScope])
    (r := [k3StStmt stScope]) (f := p.frame σ)
  have hrun : (Nested.walkWithPutBlock ctx k3SigRegion p).run (p.frame σ) = .ok (p.frame σ, [k3StStmt stScope]) := by
    rw [hW, (h0 _).2.2, (hc _).2.2, hl.2.2]
    unfold Nested.checkWith
    change (fun _ => (p.frame σ, [k3StStmt stScope])) <$>
      ((fun _ => ()) <$> (Nested.resume p [k3StStmt stScope]).cutAfterWithPutBlock ctx k3SigRegion (p.frame σ)) = _
    rw [hcut]; rfl
  refine ⟨?_, ?_, ?_, ?_⟩
  · show (Nested.walkWithPutBlock ctx k3SigRegion p).reads (p.frame σ) = ∅
    rw [hW, (h0 _).1, (hc _).1, hl.1]
  · show (Nested.walkWithPutBlock ctx k3SigRegion p).writes (p.frame σ) = ∅
    rw [hW, (h0 _).2.1, (hc _).2.1, hl.2.1]
  · show (Prod.fst <$> (Nested.walkWithPutBlock ctx k3SigRegion p).run (p.frame σ)).toOption.map (·.memory) = some σ
    rw [hrun]; rfl
  · show ((Nested.walkWithPutBlock ctx k3SigRegion p).run (p.frame σ) >>= fun fr =>
      (Nested.resume p fr.2).cutAfterWithPutBlock ctx k3SigRegion fr.1).toOption.getD .finish = _
    rw [hrun]; dsimp only [Bind.bind, Except.bind]; rw [hcut]; rfl

private theorem k3_stage_after_sync_tnz (stScope : String) (r pid t : Fin 3) (ht : t.val ≠ 0)
    (σ : DistState) :
    let ctx := (k3Args r.val pid.val t.val).worker
    let p := k3AfterSyncCur stScope r.val pid.val t.val
    ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok p)).reads σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok p)).writes σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok p)).run σ = some σ ∧
    (Nested.programWithPutBlock ctx k3SigRegion).next (.ok p) σ = .finish := by
  intro ctx p
  have hcut : (Nested.resume p []).cutAfterWithPutBlock ctx k3SigRegion (p.frame σ) = .ok .finish := rfl
  have hnested : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.true := rfl
  have hW : Nested.walkWithPutBlock ctx k3SigRegion p =
      Walk.seq (LocalWord.writeback ctx none)
        (Walk.cond (Expr.eval · (.binary .eq (.ident `tx) (.integer 0)))
          (Expr.evalReads · (.binary .eq (.ident `tx) (.integer 0)))
          fun
            | .boolean Bool.true => Walk.leaf (Nested.checkWith Cursor.resolveCutWithPutBlock ctx k3SigRegion p [k3StStmt stScope]) [k3StStmt stScope]
            | .boolean Bool.false => Walk.leaf (Nested.checkWith Cursor.resolveCutWithPutBlock ctx k3SigRegion p []) []
            | _ => Walk.fail "expected a boolean condition") := by
    unfold Nested.walkWithPutBlock Nested.walkWith; rw [hnested]; rfl
  have h0 := walk_seq_eval (A := LocalWord.writeback ctx none) (f := p.frame σ) (g := p.frame σ) rfl rfl rfl
  have hev : Expr.eval (p.frame σ) (.binary .eq (.ident `tx) (.integer 0)) = .ok (.boolean Bool.false) := by
    dsimp only [p]; fin_cases r <;> fin_cases pid <;> fin_cases t <;> first | exact absurd rfl ht | rfl'
  have hrd : Expr.evalReads (p.frame σ) (.binary .eq (.ident `tx) (.integer 0)) = ∅ := by
    simp [Expr.evalReads]
  have hc := walk_cond_eval (g := (Expr.eval · (.binary .eq (.ident `tx) (.integer 0))))
    (G := (Expr.evalReads · (.binary .eq (.ident `tx) (.integer 0)))) hev hrd
  have hl := walk_leaf_eval (chk := Nested.checkWith Cursor.resolveCutWithPutBlock ctx k3SigRegion p [])
    (r := []) (f := p.frame σ)
  have hrun : (Nested.walkWithPutBlock ctx k3SigRegion p).run (p.frame σ) = .ok (p.frame σ, []) := by
    rw [hW, (h0 _).2.2, (hc _).2.2, hl.2.2]
    unfold Nested.checkWith
    change (fun _ => (p.frame σ, [])) <$>
      ((fun _ => ()) <$> (Nested.resume p []).cutAfterWithPutBlock ctx k3SigRegion (p.frame σ)) = _
    rw [hcut]; rfl
  refine ⟨?_, ?_, ?_, ?_⟩
  · show (Nested.walkWithPutBlock ctx k3SigRegion p).reads (p.frame σ) = ∅
    rw [hW, (h0 _).1, (hc _).1, hl.1]
  · show (Nested.walkWithPutBlock ctx k3SigRegion p).writes (p.frame σ) = ∅
    rw [hW, (h0 _).2.1, (hc _).2.1, hl.2.1]
  · show (Prod.fst <$> (Nested.walkWithPutBlock ctx k3SigRegion p).run (p.frame σ)).toOption.map (·.memory) = some σ
    rw [hrun]; rfl
  · show ((Nested.walkWithPutBlock ctx k3SigRegion p).run (p.frame σ) >>= fun fr =>
      (Nested.resume p fr.2).cutAfterWithPutBlock ctx k3SigRegion fr.1).toOption.getD .finish = .finish
    rw [hrun]; dsimp only [Bind.bind, Except.bind]; rw [hcut]; rfl

private theorem k3_init_prefix_eval (stScope waitScope waitSem : String) (r pid t : Fin 3) (σ : DistState) :
    let ctx := (k3Args r.val pid.val t.val).worker
    let p := k3InitCur stScope waitScope waitSem r.val pid.val t.val
    let f0 := p.frame σ
    let f1 : Expr.Frame := { f0 with names := (SyncCut.threadsName, .integer 3) :: f0.names }
    let f2 : Expr.Frame := { f1 with names := (MemCut.ranksName, .integer 3) :: f1.names }
    let f3 : Expr.Frame := { f2 with names := (`rank, .integer r.val) :: f2.names }
    let f4 : Expr.Frame := { f3 with names := (`tx, .integer t.val) :: f3.names }
    f4 = { f0 with names := k3ActiveNames r.val pid.val t.val } ∧
    (stmtFx ctx (SyncCut.declareThreads 3)).reads f0 = ∅ ∧
    (stmtFx ctx (SyncCut.declareThreads 3)).writes f0 = ∅ ∧
    (stmtFx ctx (SyncCut.declareThreads 3)).run f0 = .ok f1 ∧
    (stmtFx ctx (MemCut.declareRanks 3)).reads f1 = ∅ ∧
    (stmtFx ctx (MemCut.declareRanks 3)).writes f1 = ∅ ∧
    (stmtFx ctx (MemCut.declareRanks 3)).run f1 = .ok f2 ∧
    (stmtFx ctx (.assign (.variable `rank) (.integer r.val))).reads f2 = ∅ ∧
    (stmtFx ctx (.assign (.variable `rank) (.integer r.val))).writes f2 = ∅ ∧
    (stmtFx ctx (.assign (.variable `rank) (.integer r.val))).run f2 = .ok f3 ∧
    (stmtFx ctx (.assign (.variable `tx) (.integer t.val))).reads f3 = ∅ ∧
    (stmtFx ctx (.assign (.variable `tx) (.integer t.val))).writes f3 = ∅ ∧
    (stmtFx ctx (.assign (.variable `tx) (.integer t.val))).run f3 = .ok f4 := by
  intro ctx p f0 f1 f2 f3 f4
  have hs1 := stmtFx_var_int (ctx := ctx) (f := f0) (n := SyncCut.threadsName) (v := .integer 3) (z := 3)
    (fun _ _ h => by cases h) (by dsimp only [f0, f1, p]; fin_cases r <;> fin_cases pid <;> rfl') (by simp [Expr.evalReads])
  have hs2 := stmtFx_var_int (ctx := ctx) (f := f1) (n := MemCut.ranksName) (v := .integer 3) (z := 3)
    (fun _ _ h => by cases h) (by dsimp only [f0, f1, f2, p]; fin_cases r <;> fin_cases pid <;> rfl') (by simp [Expr.evalReads])
  have hs3 := stmtFx_var_int (ctx := ctx) (f := f2) (n := `rank) (v := .integer r.val) (z := r.val)
    (fun _ _ h => by cases h) (by dsimp only [f0, f1, f2, f3, p]; fin_cases r <;> fin_cases pid <;> rfl') (by simp [Expr.evalReads])
  have hs4 := stmtFx_var_int (ctx := ctx) (f := f3) (n := `tx) (v := .integer t.val) (z := t.val)
    (fun _ _ h => by cases h) (by dsimp only [f0, f1, f2, f3, f4, p]; fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl') (by simp [Expr.evalReads])
  exact ⟨rfl, hs1.1, hs1.2.1, hs1.2.2, hs2.1, hs2.2.1, hs2.2.2,
    hs3.1, hs3.2.1, hs3.2.2, hs4.1, hs4.2.1, hs4.2.2⟩

private theorem k3_stage_init_sender (stScope waitScope waitSem : String)
    (r pid t : Fin 3) (hne : pid ≠ r) (σ : DistState) :
    let ctx := (k3Args r.val pid.val t.val).worker
    let p := k3InitCur stScope waitScope waitSem r.val pid.val t.val
    ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok p)).reads σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok p)).writes σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok p)).run σ = some σ ∧
    (Nested.programWithPutBlock ctx k3SigRegion).next (.ok p) σ =
      .emitGroup ⟨k3Thread r.val pid.val t.val,
        .access .load (bufAddr r.val (r.val * 12 + 4 * t.val)) .plain, .noValue⟩ []
        (PutCut.loadResult fun v => k3PutCur stScope r.val pid.val t.val 1 v) := by
  intro ctx p
  let fAct : Expr.Frame := { p.frame σ with names := k3ActiveNames r.val pid.val t.val }
  let tail := [k3PutStmt, k3SyncStmt, k3StBranch stScope]
  have hcut : (Nested.resume p tail).cutAfterWithPutBlock ctx k3SigRegion fAct =
      .ok (.emitGroup ⟨k3Thread r.val pid.val t.val,
        .access .load (bufAddr r.val (r.val * 12 + 4 * t.val)) .plain, .noValue⟩ []
        (PutCut.loadResult fun v => k3PutCur stScope r.val pid.val t.val 1 v)) := by
    have hag : ctx.agent = k3Thread r.val pid.val t.val := by
      rw [ScaleArgs.worker_agent]; exact k3Args_threadAgent r.val pid.val t
    have hrest : (Nested.resume p tail).rest = tail := by
      simp [Nested.resume, tail, p, k3InitCur, Cursor.rest, Cursor.site, k3PutStmt]
    unfold Cursor.cutAfterWithPutBlock Cursor.cutAfterWith
    rw [hrest, hag]
    have h0 := k3_resolvePut_load stScope r pid t hne 0
      (Cursor.start fAct [k3SyncStmt, k3StBranch stScope] [`symm_flag])
      (Or.inr ⟨rfl, rfl⟩) rfl rfl rfl rfl rfl rfl
    simpa [Nat.add_zero] using h0
  have hnested : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.true := rfl
  have hW : Nested.walkWithPutBlock ctx k3SigRegion p =
      Walk.seq (LocalWord.writeback ctx none)
        (Walk.seq (stmtFx ctx (SyncCut.declareThreads 3))
          (Walk.seq (stmtFx ctx (MemCut.declareRanks 3))
            (Walk.seq (stmtFx ctx (.assign (.variable `rank) (.integer r.val)))
              (Walk.seq (stmtFx ctx (.assign (.variable `tx) (.integer t.val)))
                (Walk.cond (Expr.eval · (.binary .eq (.ident `pid) (.ident `rank)))
                  (Expr.evalReads · (.binary .eq (.ident `pid) (.ident `rank)))
                  fun
                    | .boolean Bool.true =>
                      Walk.cond (Expr.eval · (.binary .and (.binary .lt (.ident `tx) (.integer 3)) (.binary .ne (.ident `tx) (.ident `rank))))
                        (Expr.evalReads · (.binary .and (.binary .lt (.ident `tx) (.integer 3)) (.binary .ne (.ident `tx) (.ident `rank))))
                        fun
                          | .boolean Bool.true => Walk.leaf (Nested.checkWith Cursor.resolveCutWithPutBlock ctx k3SigRegion p [k3WaitStmt waitScope waitSem, k3SyncStmt]) [k3WaitStmt waitScope waitSem, k3SyncStmt]
                          | .boolean Bool.false => Walk.leaf (Nested.checkWith Cursor.resolveCutWithPutBlock ctx k3SigRegion p [k3SyncStmt]) [k3SyncStmt]
                          | _ => Walk.fail "expected a boolean condition"
                    | .boolean Bool.false => Walk.leaf (Nested.checkWith Cursor.resolveCutWithPutBlock ctx k3SigRegion p tail) tail
                    | _ => Walk.fail "expected a boolean condition"))))) := by
    unfold Nested.walkWithPutBlock Nested.walkWith; rw [hnested]; rfl
  obtain ⟨hf4, r1, w1, e1, r2, w2, e2, r3, w3, e3, r4, w4, e4⟩ :=
    k3_init_prefix_eval stScope waitScope waitSem r pid t σ
  have h0 := walk_seq_eval (A := LocalWord.writeback ctx none) (f := p.frame σ) (g := p.frame σ) rfl rfl rfl
  have h1 := walk_seq_eval e1 r1 w1
  have h2 := walk_seq_eval e2 r2 w2
  have h3 := walk_seq_eval e3 r3 w3
  have h4 := walk_seq_eval e4 r4 w4
  have hev : Expr.eval fAct (.binary .eq (.ident `pid) (.ident `rank)) = .ok (.boolean Bool.false) := by
    dsimp only [fAct, p]; fin_cases r <;> fin_cases pid <;> fin_cases t <;> first | exact absurd rfl hne | rfl'
  have hrd : Expr.evalReads fAct (.binary .eq (.ident `pid) (.ident `rank)) = ∅ := by
    simp [Expr.evalReads]
  have hc := walk_cond_eval (g := (Expr.eval · (.binary .eq (.ident `pid) (.ident `rank))))
    (G := (Expr.evalReads · (.binary .eq (.ident `pid) (.ident `rank)))) hev hrd
  have hl := walk_leaf_eval (chk := Nested.checkWith Cursor.resolveCutWithPutBlock ctx k3SigRegion p tail)
    (r := tail) (f := fAct)
  have hrun : (Nested.walkWithPutBlock ctx k3SigRegion p).run (p.frame σ) = .ok (fAct, tail) := by
    rw [hW, (h0 _).2.2, (h1 _).2.2, (h2 _).2.2, (h3 _).2.2, (h4 _).2.2, hf4, (hc _).2.2, hl.2.2]
    unfold Nested.checkWith
    change (fun _ => (fAct, tail)) <$>
      ((fun _ => ()) <$> (Nested.resume p tail).cutAfterWithPutBlock ctx k3SigRegion fAct) = _
    rw [hcut]; rfl
  refine ⟨?_, ?_, ?_, ?_⟩
  · show (Nested.walkWithPutBlock ctx k3SigRegion p).reads (p.frame σ) = ∅
    rw [hW, (h0 _).1, (h1 _).1, (h2 _).1, (h3 _).1, (h4 _).1, hf4, (hc _).1, hl.1]
  · show (Nested.walkWithPutBlock ctx k3SigRegion p).writes (p.frame σ) = ∅
    rw [hW, (h0 _).2.1, (h1 _).2.1, (h2 _).2.1, (h3 _).2.1, (h4 _).2.1, hf4, (hc _).2.1, hl.2.1]
  · show (Prod.fst <$> (Nested.walkWithPutBlock ctx k3SigRegion p).run (p.frame σ)).toOption.map (·.memory) = some σ
    rw [hrun]; rfl
  · show ((Nested.walkWithPutBlock ctx k3SigRegion p).run (p.frame σ) >>= fun fr =>
      (Nested.resume p fr.2).cutAfterWithPutBlock ctx k3SigRegion fr.1).toOption.getD .finish = _
    rw [hrun]; dsimp only [Bind.bind, Except.bind]; rw [hcut]; rfl

private theorem resolveWait_of_const_layout {q : Cursor} {a : Agent} {rel : Comm.Relation} {args : List Argument}
    {em : Emission} {k : List (Option MemCell) → Except String Cursor}
    {l : Addr → Option Frontend.SignalRegion.Reading}
    (hconst : q.resolveWait a rel args (fun _ => some .int32) = .ok (.emitGroup em [] k))
    (hword : ∀ c cmp n mo, em.event = .wait (.word c) cmp n mo → l c = some .int32) :
    q.resolveWait a rel args l = .ok (.emitGroup em [] k) := by
  have h_if : ∀ (p : Addr) (r : Comm.Relation) (sc sm : String) (n : Nat),
      (match Comm.lowerWait r sc sm { MemCut.args a p with value := n } with
       | some (.events [e]) => Except.ok (Next.emitGroup ⟨a, e, .noValue⟩ [] fun _ => .ok q)
       | _ => Except.error "unsupported wait scope or semantics") = Except.ok (.emitGroup em [] k) →
      (if l p = some .int32 then
        match Comm.lowerWait r sc sm { MemCut.args a p with value := n } with
        | some (.events [e]) => Except.ok (Next.emitGroup ⟨a, e, .noValue⟩ [] fun _ => .ok q)
        | _ => Except.error "unsupported wait scope or semantics"
       else Except.error "signal layout mismatch") = Except.ok (.emitGroup em [] k) := by
    intro p r sc sm n h
    cases hwm : Comm.waitMode sc sm with
    | none => simp [Comm.lowerWait, hwm] at h
    | some cm =>
      rw [Comm.lowerWait_eq hwm] at h ⊢
      simp only [Except.ok.injEq, Next.emitGroup.injEq] at h
      have hev : em.event = .wait (.word p) r.cmp n (Ordering.cuda.mode cm) := by
        rw [← h.1]; rfl
      rw [if_pos (hword p _ _ _ hev)]
      simpa only [Except.ok.injEq, Next.emitGroup.injEq] using h
  unfold Cursor.resolveWait at hconst ⊢
  simp only [Bind.bind, Except.bind, Pure.pure, Except.pure, ↓reduceIte] at hconst ⊢
  split at hconst <;> (try cases hconst); rename_i h1; rw [if_pos h1]
  split at hconst <;> (try cases hconst)
  split at hconst <;> (try cases hconst)
  split at hconst <;> (try cases hconst)
  split at hconst <;> (try cases hconst); rename_i h2; rw [if_pos h2]
  split at hconst <;> (try cases hconst)
  split at hconst <;> (try cases hconst)
  split at hconst <;> (try cases hconst)
  split at hconst <;> (try cases hconst)
  split at hconst <;> (try cases hconst); rename_i h3; rw [if_pos h3]
  split at hconst <;> (try cases hconst)
  split at hconst
  all_goals (split at hconst <;> (try cases hconst); try (rename_i h4; rw [if_neg h4]; split at hconst <;> (try cases hconst)))
  all_goals exact h_if _ _ _ _ _ hconst

private theorem k3_stage_init_waiter_active (stScope waitScope waitSem : String) (wm : Dist.Mode)
    (hwait : (waitScope = "sys" ∧ waitSem = "acquire" ∧ wm = .atomic .sys .acquire) ∨
             (waitScope = "gpu" ∧ waitSem = "acquire" ∧ wm = .atomic .gpu .acquire) ∨
             (waitScope = "sys" ∧ waitSem = "volatile" ∧ wm = .plain))
    (r t : Fin 3) (hne : t ≠ r) (σ : DistState) :
    let ctx := (k3Args r.val r.val t.val).worker
    let p := k3InitCur stScope waitScope waitSem r.val r.val t.val
    ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok p)).reads σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok p)).writes σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok p)).run σ = some σ ∧
    (Nested.programWithPutBlock ctx k3SigRegion).next (.ok p) σ =
      .emitGroup ⟨k3Thread r.val r.val t.val,
        .wait (.word (flagAddr r.val t.val)) .eq 11 wm, .noValue⟩ []
        fun _ => .ok (k3WaitSyncArrCur r.val r.val t.val) := by
  intro ctx p
  let fAct : Expr.Frame := { p.frame σ with names := k3ActiveNames r.val r.val t.val }
  let tail := [k3WaitStmt waitScope waitSem, k3SyncStmt]
  have hcut : (Nested.resume p tail).cutAfterWithPutBlock ctx k3SigRegion fAct =
      .ok (.emitGroup ⟨k3Thread r.val r.val t.val,
        .wait (.word (flagAddr r.val t.val)) .eq 11 wm, .noValue⟩ []
        fun _ => .ok (k3WaitSyncArrCur r.val r.val t.val)) := by
    have hag : ctx.agent = k3Thread r.val r.val t.val := by
      rw [ScaleArgs.worker_agent]; exact k3Args_threadAgent r.val r.val t
    have hrest : (Nested.resume p tail).rest = tail := by
      simp [Nested.resume, tail, p, k3InitCur, Cursor.rest, Cursor.site, k3WaitStmt]
    unfold Cursor.cutAfterWithPutBlock Cursor.cutAfterWith
    rw [hrest, hag]
    dsimp only [Nested.resume, p, tail, k3InitCur, fAct]
    rw [Cursor.resolveCutWithPutBlock_other _ _ _ _ (fun _ h => by simp [k3WaitStmt] at h)]
    dsimp only [Cursor.resolveCut, k3WaitStmt, Cursor.start]
    change (k3WaitSyncArrCur r.val r.val t.val).resolveWait (k3Thread r.val r.val t.val) .eq _ k3SigRegion = _
    apply resolveWait_of_const_layout
    · rcases hwait with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ <;> (fin_cases r <;> fin_cases t <;> rfl')
    · intro c cmp n mo hev
      injection hev with hc
      injection hc with hcf
      subst hcf
      simp [k3SigRegion, flagAddr]
  have hnested : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.true := rfl
  have hW : Nested.walkWithPutBlock ctx k3SigRegion p =
      Walk.seq (LocalWord.writeback ctx none)
        (Walk.seq (stmtFx ctx (SyncCut.declareThreads 3))
          (Walk.seq (stmtFx ctx (MemCut.declareRanks 3))
            (Walk.seq (stmtFx ctx (.assign (.variable `rank) (.integer r.val)))
              (Walk.seq (stmtFx ctx (.assign (.variable `tx) (.integer t.val)))
                (Walk.cond (Expr.eval · (.binary .eq (.ident `pid) (.ident `rank)))
                  (Expr.evalReads · (.binary .eq (.ident `pid) (.ident `rank)))
                  fun
                    | .boolean Bool.true =>
                      Walk.cond (Expr.eval · (.binary .and (.binary .lt (.ident `tx) (.integer 3)) (.binary .ne (.ident `tx) (.ident `rank))))
                        (Expr.evalReads · (.binary .and (.binary .lt (.ident `tx) (.integer 3)) (.binary .ne (.ident `tx) (.ident `rank))))
                        fun
                          | .boolean Bool.true => Walk.leaf (Nested.checkWith Cursor.resolveCutWithPutBlock ctx k3SigRegion p tail) tail
                          | .boolean Bool.false => Walk.leaf (Nested.checkWith Cursor.resolveCutWithPutBlock ctx k3SigRegion p [k3SyncStmt]) [k3SyncStmt]
                          | _ => Walk.fail "expected a boolean condition"
                    | .boolean Bool.false => Walk.leaf (Nested.checkWith Cursor.resolveCutWithPutBlock ctx k3SigRegion p [k3PutStmt, k3SyncStmt, k3StBranch stScope]) [k3PutStmt, k3SyncStmt, k3StBranch stScope]
                    | _ => Walk.fail "expected a boolean condition"))))) := by
    unfold Nested.walkWithPutBlock Nested.walkWith; rw [hnested]; rfl
  obtain ⟨hf4, r1, w1, e1, r2, w2, e2, r3, w3, e3, r4, w4, e4⟩ :=
    k3_init_prefix_eval stScope waitScope waitSem r r t σ
  have h0 := walk_seq_eval (A := LocalWord.writeback ctx none) (f := p.frame σ) (g := p.frame σ) rfl rfl rfl
  have h1 := walk_seq_eval e1 r1 w1
  have h2 := walk_seq_eval e2 r2 w2
  have h3 := walk_seq_eval e3 r3 w3
  have h4 := walk_seq_eval e4 r4 w4
  have hev1 : Expr.eval fAct (.binary .eq (.ident `pid) (.ident `rank)) = .ok (.boolean Bool.true) := by
    dsimp only [fAct, p]; fin_cases r <;> fin_cases t <;> rfl'
  have hrd1 : Expr.evalReads fAct (.binary .eq (.ident `pid) (.ident `rank)) = ∅ := by
    simp [Expr.evalReads]
  have hev2 : Expr.eval fAct (.binary .and (.binary .lt (.ident `tx) (.integer 3)) (.binary .ne (.ident `tx) (.ident `rank))) =
      .ok (.boolean Bool.true) := by
    dsimp only [fAct, p]; fin_cases r <;> fin_cases t <;> first | exact absurd rfl hne | rfl'
  have hrd2 : Expr.evalReads fAct (.binary .and (.binary .lt (.ident `tx) (.integer 3)) (.binary .ne (.ident `tx) (.ident `rank))) = ∅ := by
    simp [Expr.evalReads]
  have hc1 := walk_cond_eval (g := (Expr.eval · (.binary .eq (.ident `pid) (.ident `rank))))
    (G := (Expr.evalReads · (.binary .eq (.ident `pid) (.ident `rank)))) hev1 hrd1
  have hc2 := walk_cond_eval (g := (Expr.eval · (.binary .and (.binary .lt (.ident `tx) (.integer 3)) (.binary .ne (.ident `tx) (.ident `rank)))))
    (G := (Expr.evalReads · (.binary .and (.binary .lt (.ident `tx) (.integer 3)) (.binary .ne (.ident `tx) (.ident `rank))))) hev2 hrd2
  have hl := walk_leaf_eval (chk := Nested.checkWith Cursor.resolveCutWithPutBlock ctx k3SigRegion p tail)
    (r := tail) (f := fAct)
  have hrun : (Nested.walkWithPutBlock ctx k3SigRegion p).run (p.frame σ) = .ok (fAct, tail) := by
    rw [hW, (h0 _).2.2, (h1 _).2.2, (h2 _).2.2, (h3 _).2.2, (h4 _).2.2, hf4, (hc1 _).2.2, (hc2 _).2.2, hl.2.2]
    unfold Nested.checkWith
    change (fun _ => (fAct, tail)) <$>
      ((fun _ => ()) <$> (Nested.resume p tail).cutAfterWithPutBlock ctx k3SigRegion fAct) = _
    rw [hcut]; rfl
  refine ⟨?_, ?_, ?_, ?_⟩
  · show (Nested.walkWithPutBlock ctx k3SigRegion p).reads (p.frame σ) = ∅
    rw [hW, (h0 _).1, (h1 _).1, (h2 _).1, (h3 _).1, (h4 _).1, hf4, (hc1 _).1, (hc2 _).1, hl.1]
  · show (Nested.walkWithPutBlock ctx k3SigRegion p).writes (p.frame σ) = ∅
    rw [hW, (h0 _).2.1, (h1 _).2.1, (h2 _).2.1, (h3 _).2.1, (h4 _).2.1, hf4, (hc1 _).2.1, (hc2 _).2.1, hl.2.1]
  · show (Prod.fst <$> (Nested.walkWithPutBlock ctx k3SigRegion p).run (p.frame σ)).toOption.map (·.memory) = some σ
    rw [hrun]; rfl
  · show ((Nested.walkWithPutBlock ctx k3SigRegion p).run (p.frame σ) >>= fun fr =>
      (Nested.resume p fr.2).cutAfterWithPutBlock ctx k3SigRegion fr.1).toOption.getD .finish = _
    rw [hrun]; dsimp only [Bind.bind, Except.bind]; rw [hcut]; rfl

private theorem k3_stage_init_waiter_self (stScope waitScope waitSem : String)
    (r : Fin 3) (σ : DistState) :
    let ctx := (k3Args r.val r.val r.val).worker
    let p := k3InitCur stScope waitScope waitSem r.val r.val r.val
    ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok p)).reads σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok p)).writes σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok p)).run σ = some σ ∧
    (Nested.programWithPutBlock ctx k3SigRegion).next (.ok p) σ =
      .emitGroup ⟨k3Thread r.val r.val r.val, SyncCut.half ⟨r.val, [r.val]⟩ 3 0, .noValue⟩ []
        fun _ => .ok (k3WaitSyncWaitCur r.val r.val r.val) := by
  intro ctx p
  let fAct : Expr.Frame := { p.frame σ with names := k3ActiveNames r.val r.val r.val }
  have hcut : (Nested.resume p [k3SyncStmt]).cutAfterWithPutBlock ctx k3SigRegion fAct =
      .ok (.emitGroup ⟨k3Thread r.val r.val r.val, SyncCut.half ⟨r.val, [r.val]⟩ 3 0, .noValue⟩ []
        fun _ => .ok (k3WaitSyncWaitCur r.val r.val r.val)) := by
    dsimp only [ctx, p, fAct]; fin_cases r <;> rfl'
  have hnested : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.true := rfl
  have hW : Nested.walkWithPutBlock ctx k3SigRegion p =
      Walk.seq (LocalWord.writeback ctx none)
        (Walk.seq (stmtFx ctx (SyncCut.declareThreads 3))
          (Walk.seq (stmtFx ctx (MemCut.declareRanks 3))
            (Walk.seq (stmtFx ctx (.assign (.variable `rank) (.integer r.val)))
              (Walk.seq (stmtFx ctx (.assign (.variable `tx) (.integer r.val)))
                (Walk.cond (Expr.eval · (.binary .eq (.ident `pid) (.ident `rank)))
                  (Expr.evalReads · (.binary .eq (.ident `pid) (.ident `rank)))
                  fun
                    | .boolean Bool.true =>
                      Walk.cond (Expr.eval · (.binary .and (.binary .lt (.ident `tx) (.integer 3)) (.binary .ne (.ident `tx) (.ident `rank))))
                        (Expr.evalReads · (.binary .and (.binary .lt (.ident `tx) (.integer 3)) (.binary .ne (.ident `tx) (.ident `rank))))
                        fun
                          | .boolean Bool.true => Walk.leaf (Nested.checkWith Cursor.resolveCutWithPutBlock ctx k3SigRegion p [k3WaitStmt waitScope waitSem, k3SyncStmt]) [k3WaitStmt waitScope waitSem, k3SyncStmt]
                          | .boolean Bool.false => Walk.leaf (Nested.checkWith Cursor.resolveCutWithPutBlock ctx k3SigRegion p [k3SyncStmt]) [k3SyncStmt]
                          | _ => Walk.fail "expected a boolean condition"
                    | .boolean Bool.false => Walk.leaf (Nested.checkWith Cursor.resolveCutWithPutBlock ctx k3SigRegion p [k3PutStmt, k3SyncStmt, k3StBranch stScope]) [k3PutStmt, k3SyncStmt, k3StBranch stScope]
                    | _ => Walk.fail "expected a boolean condition"))))) := by
    unfold Nested.walkWithPutBlock Nested.walkWith; rw [hnested]; rfl
  obtain ⟨hf4, r1, w1, e1, r2, w2, e2, r3, w3, e3, r4, w4, e4⟩ :=
    k3_init_prefix_eval stScope waitScope waitSem r r r σ
  have h0 := walk_seq_eval (A := LocalWord.writeback ctx none) (f := p.frame σ) (g := p.frame σ) rfl rfl rfl
  have h1 := walk_seq_eval e1 r1 w1
  have h2 := walk_seq_eval e2 r2 w2
  have h3 := walk_seq_eval e3 r3 w3
  have h4 := walk_seq_eval e4 r4 w4
  have hev1 : Expr.eval fAct (.binary .eq (.ident `pid) (.ident `rank)) = .ok (.boolean Bool.true) := by
    dsimp only [fAct, p]; fin_cases r <;> rfl'
  have hrd1 : Expr.evalReads fAct (.binary .eq (.ident `pid) (.ident `rank)) = ∅ := by
    simp [Expr.evalReads]
  have hev2 : Expr.eval fAct (.binary .and (.binary .lt (.ident `tx) (.integer 3)) (.binary .ne (.ident `tx) (.ident `rank))) =
      .ok (.boolean Bool.false) := by
    dsimp only [fAct, p]; fin_cases r <;> rfl'
  have hrd2 : Expr.evalReads fAct (.binary .and (.binary .lt (.ident `tx) (.integer 3)) (.binary .ne (.ident `tx) (.ident `rank))) = ∅ := by
    simp [Expr.evalReads]
  have hc1 := walk_cond_eval (g := (Expr.eval · (.binary .eq (.ident `pid) (.ident `rank))))
    (G := (Expr.evalReads · (.binary .eq (.ident `pid) (.ident `rank)))) hev1 hrd1
  have hc2 := walk_cond_eval (g := (Expr.eval · (.binary .and (.binary .lt (.ident `tx) (.integer 3)) (.binary .ne (.ident `tx) (.ident `rank)))))
    (G := (Expr.evalReads · (.binary .and (.binary .lt (.ident `tx) (.integer 3)) (.binary .ne (.ident `tx) (.ident `rank))))) hev2 hrd2
  have hl := walk_leaf_eval (chk := Nested.checkWith Cursor.resolveCutWithPutBlock ctx k3SigRegion p [k3SyncStmt])
    (r := [k3SyncStmt]) (f := fAct)
  have hrun : (Nested.walkWithPutBlock ctx k3SigRegion p).run (p.frame σ) = .ok (fAct, [k3SyncStmt]) := by
    rw [hW, (h0 _).2.2, (h1 _).2.2, (h2 _).2.2, (h3 _).2.2, (h4 _).2.2, hf4, (hc1 _).2.2, (hc2 _).2.2, hl.2.2]
    unfold Nested.checkWith
    change (fun _ => (fAct, [k3SyncStmt])) <$>
      ((fun _ => ()) <$> (Nested.resume p [k3SyncStmt]).cutAfterWithPutBlock ctx k3SigRegion fAct) = _
    rw [hcut]; rfl
  refine ⟨?_, ?_, ?_, ?_⟩
  · show (Nested.walkWithPutBlock ctx k3SigRegion p).reads (p.frame σ) = ∅
    rw [hW, (h0 _).1, (h1 _).1, (h2 _).1, (h3 _).1, (h4 _).1, hf4, (hc1 _).1, (hc2 _).1, hl.1]
  · show (Nested.walkWithPutBlock ctx k3SigRegion p).writes (p.frame σ) = ∅
    rw [hW, (h0 _).2.1, (h1 _).2.1, (h2 _).2.1, (h3 _).2.1, (h4 _).2.1, hf4, (hc1 _).2.1, (hc2 _).2.1, hl.2.1]
  · show (Prod.fst <$> (Nested.walkWithPutBlock ctx k3SigRegion p).run (p.frame σ)).toOption.map (·.memory) = some σ
    rw [hrun]; rfl
  · show ((Nested.walkWithPutBlock ctx k3SigRegion p).run (p.frame σ) >>= fun fr =>
      (Nested.resume p fr.2).cutAfterWithPutBlock ctx k3SigRegion fr.1).toOption.getD .finish = _
    rw [hrun]; dsimp only [Bind.bind, Except.bind]; rw [hcut]; rfl

/-! ## 4. Structural `SoundLaunch` Fields and `k3LaunchOf` Step Helpers -/

private theorem k3ThreadsOf_some_eq {p : Program}
    (hargs : ∀ r pid t : Fin 3, k3ArgsOf? p r.val pid.val t.val = .ok (k3Args r.val pid.val t.val))
    {a : Agent} {arg : ScaleArgs} :
    k3ThreadsOf p a = some arg ↔
      ∃ r pid t : Fin 3, a = k3Thread r.val pid.val t.val ∧ arg = k3Args r.val pid.val t.val := by
  constructor
  · intro h
    cases a with
    | thread c g t =>
      cases c with | mk r pids =>
      cases g with
      | zero =>
        cases pids with
        | nil => simp [k3ThreadsOf] at h
        | cons pid rest =>
          cases rest with
          | nil =>
            simp only [k3ThreadsOf] at h
            by_cases hb : r < 3 ∧ pid < 3 ∧ t < 3
            · rw [if_pos hb] at h
              rcases hb with ⟨hr, hp, ht⟩
              have ha := hargs ⟨r, hr⟩ ⟨pid, hp⟩ ⟨t, ht⟩
              simp only [ha, Except.toOption, Option.some.injEq] at h
              exact ⟨⟨r, hr⟩, ⟨pid, hp⟩, ⟨t, ht⟩, rfl, h.symm⟩
            · rw [if_neg hb] at h; cases h
          | cons _ _ => simp [k3ThreadsOf] at h
      | succ _ => simp [k3ThreadsOf] at h
    | _ => simp [k3ThreadsOf] at h
  · rintro ⟨r, pid, t, rfl, rfl⟩
    simp [k3ThreadsOf, k3Thread, r.isLt, pid.isLt, t.isLt, hargs r pid t, Except.toOption]

private theorem sameLocal_symm {a : Agent} {σ₁ σ₂ : DistState}
    (h : DistState.SameLocal a σ₁ σ₂) : DistState.SameLocal a σ₂ σ₁ := by
  unfold DistState.SameLocal at h ⊢
  have h1 := congrArg (fun b : BlockState => { b with mem := (σ₁.view a).mem }) h
  dsimp only at h1
  rw [← h1]

private theorem k3RawLaunch_localNext (p : Program) (w : CellWrites) (a : Agent) :
    ((k3RawLaunchOf p w).program a).NextLocal := by
  intro pc σ τ hag hsl
  simp only [k3RawLaunchOf, Nested.threadLaunchWithPutBlock, Nested.threadLaunchWith] at hag hsl ⊢
  cases hth : k3ThreadsOf p a with
  | none => rfl
  | some arg =>
    by_cases ha : a = arg.threadAgent
    · subst ha
      simp only [hth, ↓reduceIte] at hag hsl ⊢
      cases pc with
      | error _ => rfl
      | ok cur =>
        have hws := Nested.walkWith_sound_lib Cursor.resolveCutWithPutBlock
          (contractsSoundAt_libraryAt arg.worker) (thread_allocsScoped _ _ _) arg.signalRegion cur
        have hsegR : ((Nested.programWithPutBlock arg.worker arg.signalRegion).segment (.ok cur)).reads σ =
            (Nested.walkWithPutBlock arg.worker arg.signalRegion cur).reads (cur.frame σ) := rfl
        have hsegAg : ((Nested.programWithPutBlock arg.worker arg.signalRegion).segment (.ok cur)).agent =
            arg.worker.agent := rfl
        rw [hsegR] at hag; rw [hsegAg] at hsl
        cases hrun : (Nested.walkWithPutBlock arg.worker arg.signalRegion cur).run (cur.frame σ) with
        | ok fr =>
          exact (Nested.nextWithPutBlock_determine_lib (contractsSoundAt_libraryAt arg.worker)
            (thread_allocsScoped _ _ _) hag hsl hrun).symm
        | error e =>
          have hrunτ : ∀ fr, (Nested.walkWithPutBlock arg.worker arg.signalRegion cur).run (cur.frame τ) ≠ .ok fr := by
            intro fr hτ
            have hdet := hws.fx.determine (cur.frame σ) τ hag hsl
            have hdet1 : (Nested.walkWith Cursor.resolveCutWithPutBlock arg.worker arg.signalRegion cur).fx.reads (cur.frame τ) =
                (Nested.walkWith Cursor.resolveCutWithPutBlock arg.worker arg.signalRegion cur).fx.reads (cur.frame σ) := hdet.1
            have hag' : DistState.AgreesOn ((Nested.walkWith Cursor.resolveCutWithPutBlock arg.worker arg.signalRegion cur).reads (cur.frame τ)) τ σ := by
              change DistState.AgreesOn ((Nested.walkWith Cursor.resolveCutWithPutBlock arg.worker arg.signalRegion cur).fx.reads (cur.frame τ)) τ σ
              rw [hdet1]; exact fun q hq => (hag q hq).symm
            have hsl' := sameLocal_symm hsl
            obtain ⟨g', hg'⟩ := hws.rest (cur.frame τ) σ hag' hsl' fr.1 fr.2 hτ
            change (Nested.walkWithPutBlock arg.worker arg.signalRegion cur).run (cur.frame σ) = .ok (g', fr.2) at hg'
            rw [hrun] at hg'; cases hg'
          have hτerr : ∃ e', (Nested.walkWithPutBlock arg.worker arg.signalRegion cur).run (cur.frame τ) = .error e' := by
            cases h2 : (Nested.walkWithPutBlock arg.worker arg.signalRegion cur).run (cur.frame τ) with
            | error e' => exact ⟨e', rfl⟩
            | ok fr => exact absurd h2 (hrunτ fr)
          obtain ⟨e', he'⟩ := hτerr
          show ((Nested.walkWithPutBlock arg.worker arg.signalRegion cur).run (cur.frame σ) >>= _).toOption.getD Next.finish =
            ((Nested.walkWithPutBlock arg.worker arg.signalRegion cur).run (cur.frame τ) >>= _).toOption.getD Next.finish
          rw [hrun, he']; rfl
    · simp only [ha, ↓reduceIte]; rfl

private theorem k3LaunchOf_localNext (p : Program) (w : CellWrites) (a : Agent) :
    ((k3LaunchOf p w).program a).NextLocal := by
  intro pc σ τ hag hsl
  simp only [k3LaunchOf, k3ScopeProg] at hag hsl ⊢
  by_cases ho : pc.owner = a
  · simp only [ho, ↓reduceIte] at hag hsl ⊢
    have hn := k3RawLaunch_localNext p w a pc.pc σ τ hag hsl
    rw [hn]
  · simp only [ho, ↓reduceIte]

private theorem k3LaunchOf_footprints {p : Program}
    (hargs : ∀ r pid t : Fin 3, k3ArgsOf? p r.val pid.val t.val = .ok (k3Args r.val pid.val t.val))
    (w : CellWrites) (a : Agent) (pc : K3PC) :
    (((k3LaunchOf p w).program a).segment pc).FootprintSound := by
  simp only [k3LaunchOf, k3ScopeProg]
  by_cases ho : pc.owner = a
  · simp only [ho, ↓reduceIte]
    apply Nested.threadLaunchWith_footprints_lib Cursor.resolveCutWithPutBlock a pc.pc
    · intro arg _; exact contractsSoundAt_libraryAt arg.worker
    · intro arg cur hth hcur
      obtain ⟨r, pid, t, ha, rfl⟩ := (k3ThreadsOf_some_eq hargs).1 hth
      rw [k3Args_threadAgent r.val pid.val t, ← ha, ← ho]
      exact pc.isScoped cur hcur
  · simp only [ho, ↓reduceIte]
    exact noRunSeg_footprintSound a

private theorem k3LaunchOf_pidLength {p : Program}
    (hargs : ∀ r pid t : Fin 3, k3ArgsOf? p r.val pid.val t.val = .ok (k3Args r.val pid.val t.val))
    (w : CellWrites) (a : Agent) (c : Cta)
    (hs : ((k3LaunchOf p w).start a).isSome) (hcta : a.cta? = some c) :
    c.pid.length = (k3LaunchOf p w).gridRank c.rank := by
  have hraw : ((k3RawLaunchOf p w).start a).isSome := by
    simp only [k3LaunchOf] at hs
    cases h : (k3RawLaunchOf p w).start a <;> simp [h] at hs ⊢
  have hth : (k3ThreadsOf p a).isSome := by
    unfold k3RawLaunchOf Nested.threadLaunchWithPutBlock Nested.threadLaunchWith Nested.threadLaunch
      Scale.threadLaunch at hraw
    dsimp only at hraw
    cases hu : Nested.uniformCheck (k3LaunchBodyOf p) <;>
      cases ht : k3ThreadsOf p a <;> simp [hu, ht] at hraw ⊢
  obtain ⟨arg, harg⟩ := Option.isSome_iff_exists.1 hth
  obtain ⟨r, pid, t, rfl, _⟩ := (k3ThreadsOf_some_eq hargs).1 harg
  simp [k3Thread, Agent.cta?] at hcta
  subst hcta; rfl

private theorem k3LaunchOf_groups (p : Program) (w : CellWrites)
    (a : Agent) (pc : K3PC) (s : DistState) (h : Emission) (t : List Emission) (k : List (Option MemCell) → K3PC)
    (hn : ((k3LaunchOf p w).program a).next pc s = .emitGroup h t k) :
    CASGroup h t ∧ ∀ x ∈ h :: t, x.actor.within a := by
  simp only [k3LaunchOf, k3ScopeProg] at hn
  split at hn
  · split at hn
    · cases hn
    · split at hn
      · rename_i hcond
        injection hn with hh ht _
        subst hh; subst ht
        refine ⟨Or.inl rfl, fun x hx => ?_⟩
        simp only [List.mem_singleton] at hx; subst hx
        rw [hcond.2]
        cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf]
      · cases hn
  · cases hn

private theorem k3LaunchOf_start_eq {p : Program} {stScope waitScope waitSem : String}
    (hstart : ∀ r pid t : Fin 3, (k3RawLaunchOf p w).start (k3Thread r.val pid.val t.val) =
      some (.ok (k3InitCur stScope waitScope waitSem r.val pid.val t.val)))
    (r pid t : Fin 3) :
    (k3LaunchOf p w).start (k3Thread r.val pid.val t.val) =
      some (K3PC.mk (k3Thread r.val pid.val t.val)
        (.ok (k3InitCur stScope waitScope waitSem r.val pid.val t.val))
        (fun cur hc => by cases hc; exact k3InitNames_scoped r.val pid.val t.val)) := by
  simp only [k3LaunchOf, hstart r pid t]
  have hs : ∀ cur, (Except.ok (k3InitCur stScope waitScope waitSem r.val pid.val t.val) : Except String Cursor) = Except.ok cur →
      Expr.Scoped (k3Thread r.val pid.val t.val) cur.names := fun cur hc => by
    cases hc; exact k3InitNames_scoped r.val pid.val t.val
  rw [dif_pos hs]

private theorem k3LaunchOf_start_none {p : Program}
    (hargs : ∀ r pid t : Fin 3, k3ArgsOf? p r.val pid.val t.val = .ok (k3Args r.val pid.val t.val))
    (w : CellWrites) {a : Agent} (hne : ∀ r pid t : Fin 3, a ≠ k3Thread r.val pid.val t.val) :
    (k3LaunchOf p w).start a = none := by
  have hth : k3ThreadsOf p a = none := by
    cases h : k3ThreadsOf p a with
    | none => rfl
    | some arg =>
      obtain ⟨r, pid, t, ha, _⟩ := (k3ThreadsOf_some_eq hargs).1 h
      exact absurd ha (hne r pid t)
  have hraw : (k3RawLaunchOf p w).start a = none := by
    unfold k3RawLaunchOf Nested.threadLaunchWithPutBlock Nested.threadLaunchWith Nested.threadLaunch
      Scale.threadLaunch
    dsimp only
    cases Nested.uniformCheck (k3LaunchBodyOf p) <;> simp [hth]
  simp [k3LaunchOf, hraw]

private theorem k3LaunchOf_step_emit {p : Program}
    (hargs : ∀ r pid t : Fin 3, k3ArgsOf? p r.val pid.val t.val = .ok (k3Args r.val pid.val t.val))
    (w : CellWrites) (r pid t : Fin 3) (cur : Cursor)
    (hsc : ∀ q, Except.ok cur = .ok q → Expr.Scoped (k3Thread r.val pid.val t.val) q.names)
    (em : Emission) (k : List (Option MemCell) → Except String Cursor) (σ : DistState)
    (hact : em.actor = k3Thread r.val pid.val t.val)
    (hstep :
      let ctx := (k3Args r.val pid.val t.val).worker
      ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok cur)).reads σ = ∅ ∧
      ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok cur)).writes σ = ∅ ∧
      ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok cur)).run σ = some σ ∧
      (Nested.programWithPutBlock ctx k3SigRegion).next (.ok cur) σ = .emitGroup em [] k) :
    let a := k3Thread r.val pid.val t.val
    let pc : K3PC := K3PC.mk a (.ok cur) hsc
    (((k3LaunchOf p w).program a).segment pc).agent = a ∧
    (((k3LaunchOf p w).program a).segment pc).reads σ = ∅ ∧
    (((k3LaunchOf p w).program a).segment pc).writes σ = ∅ ∧
    (((k3LaunchOf p w).program a).segment pc).run σ = some σ ∧
    ((k3LaunchOf p w).program a).next pc σ = .emitGroup em [] (fun vs =>
      if hs : ∀ q, k vs = .ok q → Expr.Scoped a q.names then K3PC.mk a (k vs) hs
      else K3PC.mk a (.error "unscoped") (fun _ h' => by cases h')) := by
  intro a pc
  have hprog := k3RawLaunch_program_of p hargs w r pid t
  have hag : (((Nested.programWithPutBlock (k3Args r.val pid.val t.val).worker k3SigRegion).segment (.ok cur))).agent = a := by
    show (k3Args r.val pid.val t.val).worker.agent = a
    rw [ScaleArgs.worker_agent]; exact k3Args_threadAgent r.val pid.val t
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · simp only [k3LaunchOf, k3ScopeProg, pc, ↓reduceIte]; rw [hprog]; exact hag
  · simp only [k3LaunchOf, k3ScopeProg, pc, ↓reduceIte]; rw [hprog]; exact hstep.1
  · simp only [k3LaunchOf, k3ScopeProg, pc, ↓reduceIte]; rw [hprog]; exact hstep.2.1
  · simp only [k3LaunchOf, k3ScopeProg, pc, ↓reduceIte]; rw [hprog]; exact hstep.2.2.1
  · simp only [k3LaunchOf, k3ScopeProg, pc, ↓reduceIte]; rw [hprog, hstep.2.2.2]; dsimp only; rw [hact]; simp [a]

private theorem k3LaunchOf_step_finish {p : Program}
    (hargs : ∀ r pid t : Fin 3, k3ArgsOf? p r.val pid.val t.val = .ok (k3Args r.val pid.val t.val))
    (w : CellWrites) (r pid t : Fin 3) (cur : Cursor)
    (hsc : ∀ q, Except.ok cur = .ok q → Expr.Scoped (k3Thread r.val pid.val t.val) q.names)
    (σ : DistState)
    (hstep :
      let ctx := (k3Args r.val pid.val t.val).worker
      ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok cur)).reads σ = ∅ ∧
      ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok cur)).writes σ = ∅ ∧
      ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok cur)).run σ = some σ ∧
      (Nested.programWithPutBlock ctx k3SigRegion).next (.ok cur) σ = .finish) :
    let a := k3Thread r.val pid.val t.val
    let pc : K3PC := K3PC.mk a (.ok cur) hsc
    (((k3LaunchOf p w).program a).segment pc).agent = a ∧
    (((k3LaunchOf p w).program a).segment pc).reads σ = ∅ ∧
    (((k3LaunchOf p w).program a).segment pc).writes σ = ∅ ∧
    (((k3LaunchOf p w).program a).segment pc).run σ = some σ ∧
    ((k3LaunchOf p w).program a).next pc σ = .finish := by
  intro a pc
  have hprog := k3RawLaunch_program_of p hargs w r pid t
  have hag : (((Nested.programWithPutBlock (k3Args r.val pid.val t.val).worker k3SigRegion).segment (.ok cur))).agent = a := by
    show (k3Args r.val pid.val t.val).worker.agent = a
    rw [ScaleArgs.worker_agent]; exact k3Args_threadAgent r.val pid.val t
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · simp only [k3LaunchOf, k3ScopeProg, pc, ↓reduceIte]; rw [hprog]; exact hag
  · simp only [k3LaunchOf, k3ScopeProg, pc, ↓reduceIte]; rw [hprog]; exact hstep.1
  · simp only [k3LaunchOf, k3ScopeProg, pc, ↓reduceIte]; rw [hprog]; exact hstep.2.1
  · simp only [k3LaunchOf, k3ScopeProg, pc, ↓reduceIte]; rw [hprog]; exact hstep.2.2.1
  · simp only [k3LaunchOf, k3ScopeProg, pc, ↓reduceIte]; rw [hprog, hstep.2.2.2]

/-! ## 5. Expected Per-Thread Event Streams and Global Reachability Invariant (`K3StateInv`) -/

/-- The exact deterministic sequence of S4 emissions for thread `(r, pid, t)` in K3. -/
def k3Events (sm wm : Dist.Mode) (init : DistState) (r pid t : Fin 3) : List Emission :=
  let a := k3Thread r.val pid.val t.val
  let arr : Emission := ⟨a, SyncCut.half ⟨r.val, [pid.val]⟩ 3 0, .noValue⟩
  let wt : Emission := ⟨a, SyncCut.half ⟨r.val, [pid.val]⟩ 3 1, .noValue⟩
  if pid = r then
    if t = r then [arr, wt]
    else [⟨a, .wait (.word (flagAddr r.val t.val)) .eq 11 wm, .noValue⟩, arr, wt]
  else
    let putPair (j : Nat) : List Emission :=
      [⟨a, .access .load (bufAddr r.val (r.val * 12 + (4 * t.val + j))) .plain, .noValue⟩,
       ⟨a, .access .store (bufAddr pid.val (r.val * 12 + (4 * t.val + j))) .plain,
         .store (init.cell (bufAddr r.val (r.val * 12 + (4 * t.val + j))))⟩]
    let base := putPair 0 ++ putPair 1 ++ putPair 2 ++ putPair 3 ++ [arr, wt]
    if t.val = 0 then
      base ++ [⟨a, .access .store (flagAddr pid.val r.val) sm, .store (.of .nat 11)⟩]
    else base

/-- Emissions issued by agent `a` in history `h`, in history order. -/
def agentEmissions (a : Agent) (h : History) : List Emission :=
  h.filterMap fun
    | .issued b em => if b = a then some em else none
    | _ => none

private theorem agentEmissions_nil (a : Agent) : agentEmissions a [] = [] := rfl

private theorem agentEmissions_append (a : Agent) (h₁ h₂ : History) :
    agentEmissions a (h₁ ++ h₂) = agentEmissions a h₁ ++ agentEmissions a h₂ := by
  simp [agentEmissions, List.filterMap_append]

private theorem agentEmissions_segment (a b : Agent) (rd wr : Set Addr) :
    agentEmissions a [.segment b rd wr] = [] := rfl

private theorem agentEmissions_issued_self (a : Agent) (em : Emission) :
    agentEmissions a [.issued a em] = [em] := by
  simp [agentEmissions]

private theorem agentEmissions_issued_ne {a b : Agent} (hne : b ≠ a) (em : Emission) :
    agentEmissions a [.issued b em] = [] := by
  simp [agentEmissions, hne]

private def isReadyCur (a : Agent) (c : Cursor) (cur : Option (Dist.Cursor K3PC)) : Prop :=
  ∃ hs, cur = some (.ready (K3PC.mk a (.ok c) hs))

private def isReadyErr (a : Agent) (cur : Option (Dist.Cursor K3PC)) : Prop :=
  ∃ e hs, cur = some (.ready (K3PC.mk a (.error e) hs))

private def isWaitingConst (a : Agent) (em : Emission) (nextCur : Cursor)
    (cur : Option (Dist.Cursor K3PC)) : Prop :=
  ∃ kf, cur = some (.waiting em [] kf) ∧ ∀ vs, ∃ hs, kf vs = K3PC.mk a (.ok nextCur) hs

private def isWaitingLoad (a : Agent) (stScope : String) (r pid t : Fin 3) (j : Fin 4)
    (cur : Option (Dist.Cursor K3PC)) : Prop :=
  ∃ kf, cur = some (.waiting
      ⟨a, .access .load (bufAddr r.val (r.val * 12 + (4 * t.val + j.val))) .plain, .noValue⟩ [] kf) ∧
    ∀ c : MemCell,
      match PutCut.toScalar c with
      | some v => ∃ hs, kf [some c] =
          K3PC.mk a (.ok (k3PutCur stScope r.val pid.val t.val (2 * j.val + 1) (some v))) hs
      | none => ∃ e hs, kf [some c] = K3PC.mk a (.error e) hs

/-- Exact cursor-position invariant for thread `(r, pid, t)` after `k` emitted events. -/
def K3ThreadCursor (stScope waitScope waitSem : String) (sm wm : Dist.Mode) (init : DistState)
    (r pid t : Fin 3) (k : Nat) (cur : Option (Dist.Cursor K3PC)) : Prop :=
  let a := k3Thread r.val pid.val t.val
  let arr : Emission := ⟨a, SyncCut.half ⟨r.val, [pid.val]⟩ 3 0, .noValue⟩
  let wt : Emission := ⟨a, SyncCut.half ⟨r.val, [pid.val]⟩ 3 1, .noValue⟩
  if pid = r then
    if t = r then
      match k with
      | 0 => isReadyCur a (k3InitCur stScope waitScope waitSem r.val r.val r.val) cur ∨
             isWaitingConst a arr (k3WaitSyncWaitCur r.val r.val r.val) cur
      | 1 => isReadyCur a (k3WaitSyncWaitCur r.val r.val r.val) cur ∨
             isWaitingConst a wt (k3DoneCur r.val r.val r.val) cur
      | 2 => isReadyCur a (k3DoneCur r.val r.val r.val) cur ∨ cur = none
      | _ => False
    else
      match k with
      | 0 => isReadyCur a (k3InitCur stScope waitScope waitSem r.val r.val t.val) cur ∨
             isWaitingConst a ⟨a, .wait (.word (flagAddr r.val t.val)) .eq 11 wm, .noValue⟩
               (k3WaitSyncArrCur r.val r.val t.val) cur
      | 1 => isReadyCur a (k3WaitSyncArrCur r.val r.val t.val) cur ∨
             isWaitingConst a arr (k3WaitSyncWaitCur r.val r.val t.val) cur
      | 2 => isReadyCur a (k3WaitSyncWaitCur r.val r.val t.val) cur ∨
             isWaitingConst a wt (k3DoneCur r.val r.val t.val) cur
      | 3 => isReadyCur a (k3DoneCur r.val r.val t.val) cur ∨ cur = none
      | _ => False
  else
    let storeCase (j : Fin 4) (nextC : Cursor) : Prop :=
      let cell := init.cell (bufAddr r.val (r.val * 12 + (4 * t.val + j.val)))
      (∃ v, PutCut.toScalar cell = some v ∧
        (isReadyCur a (k3PutCur stScope r.val pid.val t.val (2 * j.val + 1) (some v)) cur ∨
         isWaitingConst a
           ⟨a, .access .store (bufAddr pid.val (r.val * 12 + (4 * t.val + j.val))) .plain, .store cell⟩
           nextC cur)) ∨
      (PutCut.toScalar cell = none ∧ isReadyErr a cur)
    match k with
    | 0 => isReadyCur a (k3InitCur stScope waitScope waitSem r.val pid.val t.val) cur ∨
           isWaitingLoad a stScope r pid t 0 cur
    | 1 => storeCase 0 (k3PutCur stScope r.val pid.val t.val 2 none)
    | 2 => isReadyCur a (k3PutCur stScope r.val pid.val t.val 2 none) cur ∨
           isWaitingLoad a stScope r pid t 1 cur
    | 3 => storeCase 1 (k3PutCur stScope r.val pid.val t.val 4 none)
    | 4 => isReadyCur a (k3PutCur stScope r.val pid.val t.val 4 none) cur ∨
           isWaitingLoad a stScope r pid t 2 cur
    | 5 => storeCase 2 (k3PutCur stScope r.val pid.val t.val 6 none)
    | 6 => isReadyCur a (k3PutCur stScope r.val pid.val t.val 6 none) cur ∨
           isWaitingLoad a stScope r pid t 3 cur
    | 7 => storeCase 3 (k3SendSyncArrCur stScope r.val pid.val t.val)
    | 8 => isReadyCur a (k3SendSyncArrCur stScope r.val pid.val t.val) cur ∨
           isWaitingConst a arr (k3SendSyncWaitCur stScope r.val pid.val t.val) cur
    | 9 => isReadyCur a (k3SendSyncWaitCur stScope r.val pid.val t.val) cur ∨
           isWaitingConst a wt (k3AfterSyncCur stScope r.val pid.val t.val) cur
    | 10 =>
      if t.val = 0 then
        isReadyCur a (k3AfterSyncCur stScope r.val pid.val 0) cur ∨
        isWaitingConst a ⟨a, .access .store (flagAddr pid.val r.val) sm, .store (.of .nat 11)⟩
          (k3DoneCur r.val pid.val 0) cur
      else
        isReadyCur a (k3AfterSyncCur stScope r.val pid.val t.val) cur ∨ cur = none
    | 11 =>
      if t.val = 0 then
        isReadyCur a (k3DoneCur r.val pid.val 0) cur ∨ cur = none
      else False
    | _ => False

/-- Global execution invariant for K3 (parameterized over repaired and mutated ASTs). -/
structure K3StateInv (stScope waitScope waitSem : String) (sm wm : Dist.Mode)
    (init : DistState) (s : Config K3PC) : Prop where
  noPending : s.pending = []
  nonThreadNone : ∀ a, (∀ r pid t : Fin 3, a ≠ k3Thread r.val pid.val t.val) → s.pc a = none
  threadOk : ∀ r pid t : Fin 3, ∃ k,
    k ≤ (k3Events sm wm init r pid t).length ∧
    agentEmissions (k3Thread r.val pid.val t.val) s.history = (k3Events sm wm init r pid t).take k ∧
    K3ThreadCursor stScope waitScope waitSem sm wm init r pid t k (s.pc (k3Thread r.val pid.val t.val))
  histShape : ∀ o ∈ s.history, match o with
    | .segment a rd wr => rd = ∅ ∧ wr = ∅ ∧ ∃ r pid t : Fin 3, a = k3Thread r.val pid.val t.val
    | .issued a em => em.actor = a ∧ ∃ r pid t : Fin 3, a = k3Thread r.val pid.val t.val
    | .delivered .. => False
  memSelf : ∀ r : Fin 3, ∀ off : Fin 12,
    s.mem.cell (bufAddr r.val (r.val * 12 + off.val)) = init.cell (bufAddr r.val (r.val * 12 + off.val))
  memRemote : ∀ src dst : Fin 3, src ≠ dst → ∀ t : Fin 3, ∀ j : Fin 4,
    2 * j.val + 1 < (agentEmissions (k3Thread src.val dst.val t.val) s.history).length →
    s.mem.cell (bufAddr dst.val (src.val * 12 + (4 * t.val + j.val))) =
      init.cell (bufAddr src.val (src.val * 12 + (4 * t.val + j.val)))
  memFlag : ∀ src dst : Fin 3, src ≠ dst →
    s.mem.cell (flagAddr dst.val src.val) =
      if 10 < (agentEmissions (k3Thread src.val dst.val 0) s.history).length then .of .nat 11
      else init.cell (flagAddr dst.val src.val)

private theorem k3StateInv_initial {p : Program} {stScope waitScope waitSem : String}
    {sm wm : Dist.Mode} (w : CellWrites) (init : DistState)
    (hargs : ∀ r pid t : Fin 3, k3ArgsOf? p r.val pid.val t.val = .ok (k3Args r.val pid.val t.val))
    (hstart : ∀ r pid t : Fin 3, (k3RawLaunchOf p w).start (k3Thread r.val pid.val t.val) =
      some (.ok (k3InitCur stScope waitScope waitSem r.val pid.val t.val))) :
    K3StateInv stScope waitScope waitSem sm wm init ((k3LaunchOf p w).initial init) where
  noPending := rfl
  nonThreadNone a hne := by
    simp [Launch.initial, k3LaunchOf_start_none hargs w hne]
  threadOk r pid t := by
    refine ⟨0, Nat.zero_le _, rfl, ?_⟩
    have hpc : ((k3LaunchOf p w).initial init).pc (k3Thread r.val pid.val t.val) =
        some (.ready (K3PC.mk (k3Thread r.val pid.val t.val)
          (.ok (k3InitCur stScope waitScope waitSem r.val pid.val t.val))
          (fun cur hc => by cases hc; exact k3InitNames_scoped r.val pid.val t.val))) := by
      simp [Launch.initial, k3LaunchOf_start_eq hstart r pid t]
    unfold K3ThreadCursor
    by_cases h1 : pid = r
    · rcases h1.symm with rfl
      by_cases h2 : t = r
      · rcases h2.symm with rfl; simp only [↓reduceIte]; left; exact ⟨_, hpc⟩
      · simp only [↓reduceIte, h2]; left; exact ⟨_, hpc⟩
    · simp only [h1, ↓reduceIte]; left; exact ⟨_, hpc⟩
  histShape o ho := by simp [Launch.initial] at ho
  memSelf _ _ := rfl
  memRemote _ _ _ _ _ h := by simp [Launch.initial, agentEmissions] at h
  memFlag _ _ _ := by simp [Launch.initial, agentEmissions]

private theorem k3Events_take_succ {sm wm : Dist.Mode} {init : DistState} {r pid t : Fin 3}
    {k : Nat} {em : Emission}
    (hlt : k < (k3Events sm wm init r pid t).length)
    (hget : (k3Events sm wm init r pid t)[k] = em) :
    (k3Events sm wm init r pid t).take k ++ [em] = (k3Events sm wm init r pid t).take (k + 1) := by
  rw [List.take_succ_eq_append_getElem hlt, hget]

private theorem k3Scope_const_cont {a : Agent} {nextCur : Cursor}
    (hsc : Expr.Scoped a nextCur.names) :
    ∀ _ : List (Option MemCell), ∃ hs,
      (if hs' : ∀ q, Except.ok nextCur = .ok q → Expr.Scoped a q.names then
        K3PC.mk a (.ok nextCur) hs'
      else K3PC.mk a (.error "unscoped") (fun _ h' => by cases h')) =
      K3PC.mk a (.ok nextCur) hs := fun _ => by
  have hs' : ∀ q, (Except.ok nextCur : Except String Cursor) = Except.ok q → Expr.Scoped a q.names := fun q hq => by
    cases hq; exact hsc
  exact ⟨hs', dif_pos hs'⟩

private theorem k3Scope_load_cont (stScope : String) (r pid t : Fin 3) (j : Fin 4) :
    let a := k3Thread r.val pid.val t.val
    let k : List (Option MemCell) → Except String Cursor :=
      PutCut.loadResult fun v => k3PutCur stScope r.val pid.val t.val (2 * j.val + 1) v
    ∀ c : MemCell,
      match PutCut.toScalar c with
      | some v => ∃ hs,
          (if hs' : ∀ q, k [some c] = .ok q → Expr.Scoped a q.names then K3PC.mk a (k [some c]) hs'
           else K3PC.mk a (.error "unscoped") (fun _ h' => by cases h')) =
          K3PC.mk a (.ok (k3PutCur stScope r.val pid.val t.val (2 * j.val + 1) (some v))) hs
      | none => ∃ e hs,
          (if hs' : ∀ q, k [some c] = .ok q → Expr.Scoped a q.names then K3PC.mk a (k [some c]) hs'
           else K3PC.mk a (.error "unscoped") (fun _ h' => by cases h')) =
          K3PC.mk a (.error e) hs := by
  intro a k c
  cases hts : PutCut.toScalar c with
  | none =>
    have hk : k [some c] = .error "unsupported put_warp cell" := by
      simp [k, PutCut.loadResult, hts]
    have hs'' : ∀ q, (Except.error "unsupported put_warp cell" : Except String Cursor) = .ok q →
        Expr.Scoped a q.names := fun _ hq => by cases hq
    refine ⟨"unsupported put_warp cell", hs'', ?_⟩
    simp only [hk, dif_pos hs'']
  | some v =>
    have hnotReg : ∀ reg, some v ≠ some (.region reg) := by
      intro reg hreg
      have hv : v = .region reg := Option.some.inj hreg
      subst hv
      rcases c with ⟨d, x⟩
      cases d <;> simp [PutCut.toScalar] at hts
    have hk : k [some c] = .ok (k3PutCur stScope r.val pid.val t.val (2 * j.val + 1) (some v)) := by
      simp [k, PutCut.loadResult, hts]
    have hs' : ∀ q, k [some c] = .ok q → Expr.Scoped a q.names := fun q hq => by
      rw [hk] at hq; cases hq; exact k3PutCur_scoped stScope r.val pid.val t.val (2 * j.val + 1) (some v) hnotReg
    have hs'' : ∀ q, (Except.ok (k3PutCur stScope r.val pid.val t.val (2 * j.val + 1) (some v)) : Except String Cursor) = .ok q →
        Expr.Scoped a q.names := fun q hq => by
      cases hq; exact k3PutCur_scoped stScope r.val pid.val t.val (2 * j.val + 1) (some v) hnotReg
    refine ⟨hs'', ?_⟩
    simp only [hk, dif_pos hs'']

private theorem fire_pending_eq {P : Type} {l : Launch P} {s : Machine} {em : Emission} {m' p' v}
    (hf : Fire l s em m' p' v) (hni : ∀ tr, em.event ≠ .initiate tr) : p' = s.pending := by
  cases hf with
  | initiate => exact absurd rfl (hni _)
  | _ => rfl

private theorem not_inFlight_of_no_initiate {tr : Trace}
    (h : ∀ x ∈ tr, ∀ tr', x.2 ≠ .initiate tr') (q : Addr) : ¬ InFlight tr q := by
  rintro ⟨t, hpos, _⟩
  have hz : tr.countP (fun x => decide (x.2 = .initiate t)) = 0 := by
    rw [List.countP_eq_zero]; intro x hx; simp [h x hx t]
  simp [Transfer.pending, hz] at hpos

private theorem k3StateInv_step {p : Program} {stScope waitScope waitSem : String}
    {sm wm : Dist.Mode} (w : CellWrites) (init : DistState)
    (hargs : ∀ r pid t : Fin 3, k3ArgsOf? p r.val pid.val t.val = .ok (k3Args r.val pid.val t.val))
    (hmem : (stScope = "sys" ∧ sm = .atomic .sys .release) ∨ (stScope = "gpu" ∧ sm = .atomic .gpu .release))
    (hwait : (waitScope = "sys" ∧ waitSem = "acquire" ∧ wm = .atomic .sys .acquire) ∨
             (waitScope = "gpu" ∧ waitSem = "acquire" ∧ wm = .atomic .gpu .acquire) ∨
             (waitScope = "sys" ∧ waitSem = "volatile" ∧ wm = .plain))
    {s u : Config K3PC} {ch : Choice}
    (inv : K3StateInv stScope waitScope waitSem sm wm init s)
    (st : step (k3LaunchOf p w) s ch u) :
    K3StateInv stScope waitScope waitSem sm wm init u := by
  cases st with
  | @deliver pre _ _ _ _ outstanding => rw [inv.noPending] at outstanding; cases pre <;> simp at outstanding
  | @segment a pc seg mem atPC code owner _ success =>
    have hex : ∃ r pid t : Fin 3, a = k3Thread r.val pid.val t.val := by
      by_contra h
      push Not at h
      rw [inv.nonThreadNone a h] at atPC; cases atPC
    obtain ⟨r, pid, t, rfl⟩ := hex
    obtain ⟨k, hkle, hem, hcur⟩ := inv.threadOk r pid t
    have hsegEq : seg = ((k3LaunchOf p w).program (k3Thread r.val pid.val t.val)).segment pc := code
    -- Extract segment behavior from `hcur`
    have hstepCase : seg.reads s.mem = ∅ ∧ seg.writes s.mem = ∅ ∧ mem = s.mem ∧
        K3ThreadCursor stScope waitScope waitSem sm wm init r pid t k
          ((((k3LaunchOf p w).program (k3Thread r.val pid.val t.val)).next pc s.mem).cursor) := by
      have err_absurd : ∀ e hs, pc = K3PC.mk (k3Thread r.val pid.val t.val) (.error e) hs → False := by
        intro e hs hpc
        rw [hsegEq, hpc] at success
        simp [k3LaunchOf, k3ScopeProg, k3RawLaunch_program_of p hargs w r pid t,
          Nested.programWithPutBlock, Nested.programWith] at success
      have hdoEmit : ∀ (cur : Cursor) (hs : _) (em' : Emission) (k' : List (Option MemCell) → Except String Cursor)
          (hpc : pc = K3PC.mk (k3Thread r.val pid.val t.val) (.ok cur) hs)
          (hact : em'.actor = k3Thread r.val pid.val t.val)
          (hstep :
            let ctx := (k3Args r.val pid.val t.val).worker
            ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok cur)).reads s.mem = ∅ ∧
            ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok cur)).writes s.mem = ∅ ∧
            ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok cur)).run s.mem = some s.mem ∧
            (Nested.programWithPutBlock ctx k3SigRegion).next (.ok cur) s.mem = .emitGroup em' [] k'),
          seg.reads s.mem = ∅ ∧ seg.writes s.mem = ∅ ∧ mem = s.mem ∧
          (((k3LaunchOf p w).program (k3Thread r.val pid.val t.val)).next pc s.mem).cursor =
            some (.waiting em' [] (fun vs =>
              if hs' : ∀ q, k' vs = .ok q → Expr.Scoped (k3Thread r.val pid.val t.val) q.names
              then K3PC.mk (k3Thread r.val pid.val t.val) (k' vs) hs'
              else K3PC.mk (k3Thread r.val pid.val t.val) (.error "unscoped") (fun _ h' => by cases h'))) := by
        intro cur hs em' k' hpc hact hstep
        obtain ⟨_, hr, hw, hrun, hnx⟩ := k3LaunchOf_step_emit hargs w r pid t cur hs em' k' s.mem hact hstep
        rw [hsegEq, hpc] at success ⊢
        rw [hrun] at success
        exact ⟨hr, hw, (Option.some.inj success).symm, by rw [hnx]; rfl⟩
      have hdoFin : ∀ (cur : Cursor) (hs : _)
          (hpc : pc = K3PC.mk (k3Thread r.val pid.val t.val) (.ok cur) hs)
          (hstep :
            let ctx := (k3Args r.val pid.val t.val).worker
            ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok cur)).reads s.mem = ∅ ∧
            ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok cur)).writes s.mem = ∅ ∧
            ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok cur)).run s.mem = some s.mem ∧
            (Nested.programWithPutBlock ctx k3SigRegion).next (.ok cur) s.mem = .finish),
          seg.reads s.mem = ∅ ∧ seg.writes s.mem = ∅ ∧ mem = s.mem ∧
          (((k3LaunchOf p w).program (k3Thread r.val pid.val t.val)).next pc s.mem).cursor = none := by
        intro cur hs hpc hstep
        obtain ⟨_, hr, hw, hrun, hnx⟩ := k3LaunchOf_step_finish hargs w r pid t cur hs s.mem hstep
        rw [hsegEq, hpc] at success ⊢
        rw [hrun] at success
        exact ⟨hr, hw, (Option.some.inj success).symm, by rw [hnx]; rfl⟩
      unfold K3ThreadCursor at hcur ⊢
      by_cases hpr : pid = r
      · rcases hpr.symm with rfl
        by_cases htr : t = r
        · rcases htr.symm with rfl
          simp only [↓reduceIte] at hcur ⊢
          have hk : k = 0 ∨ k = 1 ∨ k = 2 ∨ 3 ≤ k := by omega
          rcases hk with rfl | rfl | rfl | hge
          · rcases hcur with ⟨hs, h⟩ | ⟨_, h, _⟩
            · rw [atPC] at h; cases h
              obtain ⟨hr, hw, hm, hnx⟩ := hdoEmit _ hs _ _ rfl rfl (k3_stage_init_waiter_self stScope waitScope waitSem r s.mem)
              exact ⟨hr, hw, hm, Or.inr ⟨_, hnx, k3Scope_const_cont (k3PhaseNames_scoped_1 r.val r.val r.val)⟩⟩
            · rw [atPC] at h; cases h
          · rcases hcur with ⟨hs, h⟩ | ⟨_, h, _⟩
            · rw [atPC] at h; cases h
              obtain ⟨hr, hw, hm, hnx⟩ := hdoEmit _ hs _ _ rfl rfl (k3_stage_wait_sync_wait r r r s.mem)
              exact ⟨hr, hw, hm, Or.inr ⟨_, hnx, k3Scope_const_cont (k3Phase2Names_scoped r.val r.val r.val)⟩⟩
            · rw [atPC] at h; cases h
          · rcases hcur with ⟨hs, h⟩ | h
            · rw [atPC] at h; cases h
              obtain ⟨hr, hw, hm, hnx⟩ := hdoFin _ hs rfl (k3_stage_done r r r s.mem)
              exact ⟨hr, hw, hm, Or.inr hnx⟩
            · rw [atPC] at h; cases h
          · rcases Nat.exists_eq_add_of_le' hge with ⟨m, rfl⟩; exact False.elim hcur
        · simp only [↓reduceIte, htr] at hcur ⊢
          have hk : k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 ∨ 4 ≤ k := by omega
          rcases hk with rfl | rfl | rfl | rfl | hge
          · rcases hcur with ⟨hs, h⟩ | ⟨_, h, _⟩
            · rw [atPC] at h; cases h
              obtain ⟨hr, hw, hm, hnx⟩ := hdoEmit _ hs _ _ rfl rfl
                (k3_stage_init_waiter_active stScope waitScope waitSem wm hwait r t htr s.mem)
              exact ⟨hr, hw, hm, Or.inr ⟨_, hnx, k3Scope_const_cont (k3ActiveNames_scoped r.val r.val t.val)⟩⟩
            · rw [atPC] at h; cases h
          · rcases hcur with ⟨hs, h⟩ | ⟨_, h, _⟩
            · rw [atPC] at h; cases h
              obtain ⟨hr, hw, hm, hnx⟩ := hdoEmit _ hs _ _ rfl rfl (k3_stage_wait_sync_arr r r t s.mem)
              exact ⟨hr, hw, hm, Or.inr ⟨_, hnx, k3Scope_const_cont (k3PhaseNames_scoped_1 r.val r.val t.val)⟩⟩
            · rw [atPC] at h; cases h
          · rcases hcur with ⟨hs, h⟩ | ⟨_, h, _⟩
            · rw [atPC] at h; cases h
              obtain ⟨hr, hw, hm, hnx⟩ := hdoEmit _ hs _ _ rfl rfl (k3_stage_wait_sync_wait r r t s.mem)
              exact ⟨hr, hw, hm, Or.inr ⟨_, hnx, k3Scope_const_cont (k3Phase2Names_scoped r.val r.val t.val)⟩⟩
            · rw [atPC] at h; cases h
          · rcases hcur with ⟨hs, h⟩ | h
            · rw [atPC] at h; cases h
              obtain ⟨hr, hw, hm, hnx⟩ := hdoFin _ hs rfl (k3_stage_done r r t s.mem)
              exact ⟨hr, hw, hm, Or.inr hnx⟩
            · rw [atPC] at h; cases h
          · rcases Nat.exists_eq_add_of_le' hge with ⟨m, rfl⟩; exact False.elim hcur
      · simp only [hpr, ↓reduceIte] at hcur ⊢
        -- Sender `pid ≠ r`
        have hStoreStep : ∀ (j : Fin 4) (nextC : Cursor) (hscN : Expr.Scoped (k3Thread r.val pid.val t.val) nextC.names)
            (hnextEq : (if j.val + 1 < 4 then k3PutCur stScope r.val pid.val t.val (2 * j.val + 2) none
              else k3SendSyncArrCur stScope r.val pid.val t.val) = nextC)
            (hSt : (∃ v, PutCut.toScalar (init.cell (bufAddr r.val (r.val * 12 + (4 * t.val + j.val)))) = some v ∧
              (isReadyCur (k3Thread r.val pid.val t.val) (k3PutCur stScope r.val pid.val t.val (2 * j.val + 1) (some v)) (s.pc (k3Thread r.val pid.val t.val)) ∨
               isWaitingConst (k3Thread r.val pid.val t.val)
                 ⟨k3Thread r.val pid.val t.val, .access .store (bufAddr pid.val (r.val * 12 + (4 * t.val + j.val))) .plain,
                  .store (init.cell (bufAddr r.val (r.val * 12 + (4 * t.val + j.val))))⟩
                 nextC (s.pc (k3Thread r.val pid.val t.val)))) ∨
              (PutCut.toScalar (init.cell (bufAddr r.val (r.val * 12 + (4 * t.val + j.val)))) = none ∧
               isReadyErr (k3Thread r.val pid.val t.val) (s.pc (k3Thread r.val pid.val t.val)))),
            seg.reads s.mem = ∅ ∧ seg.writes s.mem = ∅ ∧ mem = s.mem ∧
            ((∃ v, PutCut.toScalar (init.cell (bufAddr r.val (r.val * 12 + (4 * t.val + j.val)))) = some v ∧
              (isReadyCur (k3Thread r.val pid.val t.val) (k3PutCur stScope r.val pid.val t.val (2 * j.val + 1) (some v))
                 ((((k3LaunchOf p w).program (k3Thread r.val pid.val t.val)).next pc s.mem).cursor) ∨
               isWaitingConst (k3Thread r.val pid.val t.val)
                 ⟨k3Thread r.val pid.val t.val, .access .store (bufAddr pid.val (r.val * 12 + (4 * t.val + j.val))) .plain,
                  .store (init.cell (bufAddr r.val (r.val * 12 + (4 * t.val + j.val))))⟩
                 nextC ((((k3LaunchOf p w).program (k3Thread r.val pid.val t.val)).next pc s.mem).cursor))) ∨
              (PutCut.toScalar (init.cell (bufAddr r.val (r.val * 12 + (4 * t.val + j.val)))) = none ∧
               isReadyErr (k3Thread r.val pid.val t.val)
                 ((((k3LaunchOf p w).program (k3Thread r.val pid.val t.val)).next pc s.mem).cursor))) := by
          intro j nextC hscN hnextEq hSt
          rcases hSt with ⟨v, hv, ⟨hs, h⟩ | ⟨_, h, _⟩⟩ | ⟨_, e, hs, h⟩
          · rw [atPC] at h; cases h
            have hc := PutCut.ofScalar_toScalar hv
            have hst := k3_stage_put_store stScope r pid t hpr j v _ hc s.mem
            rw [hnextEq] at hst
            obtain ⟨hr, hw, hm, hnx⟩ := hdoEmit _ hs _ _ rfl rfl hst
            exact ⟨hr, hw, hm, Or.inl ⟨v, hv, Or.inr ⟨_, hnx, k3Scope_const_cont hscN⟩⟩⟩
          · rw [atPC] at h; cases h
          · rw [atPC] at h; cases h; exact False.elim (err_absurd e hs rfl)
        have hk : k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4 ∨ k = 5 ∨ k = 6 ∨ k = 7 ∨ k = 8 ∨ k = 9 ∨ k = 10 ∨ k = 11 ∨ 12 ≤ k := by omega
        rcases hk with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
        · rcases hcur with ⟨hs, h⟩ | ⟨_, h, _⟩
          · rw [atPC] at h; cases h
            obtain ⟨hr, hw, hm, hnx⟩ := hdoEmit _ hs _ _ rfl rfl (k3_stage_init_sender stScope waitScope waitSem r pid t hpr s.mem)
            exact ⟨hr, hw, hm, Or.inr ⟨_, hnx, k3Scope_load_cont stScope r pid t 0⟩⟩
          · rw [atPC] at h; cases h
        · exact hStoreStep 0 _ (k3PutCur_scoped stScope r.val pid.val t.val 2 none (fun _ h => by cases h)) rfl hcur
        · rcases hcur with ⟨hs, h⟩ | ⟨_, h, _⟩
          · rw [atPC] at h; cases h
            obtain ⟨hr, hw, hm, hnx⟩ := hdoEmit _ hs _ _ rfl rfl (k3_stage_put_load stScope r pid t hpr 1 s.mem)
            exact ⟨hr, hw, hm, Or.inr ⟨_, hnx, k3Scope_load_cont stScope r pid t 1⟩⟩
          · rw [atPC] at h; cases h
        · exact hStoreStep 1 _ (k3PutCur_scoped stScope r.val pid.val t.val 4 none (fun _ h => by cases h)) rfl hcur
        · rcases hcur with ⟨hs, h⟩ | ⟨_, h, _⟩
          · rw [atPC] at h; cases h
            obtain ⟨hr, hw, hm, hnx⟩ := hdoEmit _ hs _ _ rfl rfl (k3_stage_put_load stScope r pid t hpr 2 s.mem)
            exact ⟨hr, hw, hm, Or.inr ⟨_, hnx, k3Scope_load_cont stScope r pid t 2⟩⟩
          · rw [atPC] at h; cases h
        · exact hStoreStep 2 _ (k3PutCur_scoped stScope r.val pid.val t.val 6 none (fun _ h => by cases h)) rfl hcur
        · rcases hcur with ⟨hs, h⟩ | ⟨_, h, _⟩
          · rw [atPC] at h; cases h
            obtain ⟨hr, hw, hm, hnx⟩ := hdoEmit _ hs _ _ rfl rfl (k3_stage_put_load stScope r pid t hpr 3 s.mem)
            exact ⟨hr, hw, hm, Or.inr ⟨_, hnx, k3Scope_load_cont stScope r pid t 3⟩⟩
          · rw [atPC] at h; cases h
        · exact hStoreStep 3 _ (k3ActiveNames_scoped r.val pid.val t.val) rfl hcur
        · rcases hcur with ⟨hs, h⟩ | ⟨_, h, _⟩
          · rw [atPC] at h; cases h
            obtain ⟨hr, hw, hm, hnx⟩ := hdoEmit _ hs _ _ rfl rfl (k3_stage_send_sync_arr stScope r pid t s.mem)
            exact ⟨hr, hw, hm, Or.inr ⟨_, hnx, k3Scope_const_cont (k3PhaseNames_scoped_1 r.val pid.val t.val)⟩⟩
          · rw [atPC] at h; cases h
        · rcases hcur with ⟨hs, h⟩ | ⟨_, h, _⟩
          · rw [atPC] at h; cases h
            obtain ⟨hr, hw, hm, hnx⟩ := hdoEmit _ hs _ _ rfl rfl (k3_stage_send_sync_wait stScope r pid t s.mem)
            exact ⟨hr, hw, hm, Or.inr ⟨_, hnx, k3Scope_const_cont (k3Phase2Names_scoped r.val pid.val t.val)⟩⟩
          · rw [atPC] at h; cases h
        · by_cases ht0 : t.val = 0
          · simp only [ht0, ↓reduceIte] at hcur ⊢
            have htEq : t = 0 := Fin.ext ht0; subst htEq
            simp only [Fin.val_zero] at atPC hcur ⊢
            rcases hcur with ⟨hs, h⟩ | ⟨_, h, _⟩
            · rw [atPC] at h; cases h
              obtain ⟨hr, hw, hm, hnx⟩ := hdoEmit _ hs _ _ rfl rfl (k3_stage_after_sync_t0 stScope sm hmem r pid s.mem)
              exact ⟨hr, hw, hm, Or.inr ⟨_, hnx, k3Scope_const_cont (k3Phase2Names_scoped r.val pid.val 0)⟩⟩
            · rw [atPC] at h; cases h
          · simp only [ht0, ↓reduceIte] at hcur ⊢
            rcases hcur with ⟨hs, h⟩ | h
            · rw [atPC] at h; cases h
              obtain ⟨hr, hw, hm, hnx⟩ := hdoFin _ hs rfl (k3_stage_after_sync_tnz stScope r pid t ht0 s.mem)
              exact ⟨hr, hw, hm, Or.inr hnx⟩
            · rw [atPC] at h; cases h
        · by_cases ht0 : t.val = 0
          · simp only [ht0, ↓reduceIte] at hcur ⊢
            have htEq : t = 0 := Fin.ext ht0; subst htEq
            simp only [Fin.val_zero] at atPC hcur ⊢
            rcases hcur with ⟨hs, h⟩ | h
            · rw [atPC] at h; cases h
              obtain ⟨hr, hw, hm, hnx⟩ := hdoFin _ hs rfl (k3_stage_done r pid 0 s.mem)
              exact ⟨hr, hw, hm, Or.inr hnx⟩
            · rw [atPC] at h; cases h
          · simp only [ht0, ↓reduceIte] at hcur
        · rcases Nat.exists_eq_add_of_le' hge with ⟨m, rfl⟩; exact False.elim hcur
    obtain ⟨hr, hw, hm, hnextCur⟩ := hstepCase
    subst hm
    refine ⟨inv.noPending, ?_, ?_, ?_, inv.memSelf, ?_, ?_⟩
    · intro b hne
      dsimp only
      rw [Function.update_of_ne (hne r pid t)]
      exact inv.nonThreadNone b hne
    · intro r' pid' t'
      by_cases heq : k3Thread r'.val pid'.val t'.val = k3Thread r.val pid.val t.val
      · rw [k3Thread_eq_iff] at heq
        rcases heq with ⟨h1, h2, h3⟩
        have hr' : r' = r := Fin.ext h1; have hp' : pid' = pid := Fin.ext h2; have ht' : t' = t := Fin.ext h3
        subst hr'; subst hp'; subst ht'
        refine ⟨k, hkle, ?_, ?_⟩
        · dsimp only; rw [agentEmissions_append, agentEmissions_segment, List.append_nil]; exact hem
        · dsimp only; rw [Function.update_self]; exact hnextCur
      · obtain ⟨k', hk', hem', hcur'⟩ := inv.threadOk r' pid' t'
        refine ⟨k', hk', ?_, ?_⟩
        · dsimp only; rw [agentEmissions_append, agentEmissions_segment, List.append_nil]; exact hem'
        · dsimp only; rw [Function.update_of_ne heq]; exact hcur'
    · intro o ho
      simp only [List.mem_append, List.mem_singleton] at ho
      rcases ho with ho | rfl
      · exact inv.histShape o ho
      · exact ⟨hr, hw, r, pid, t, rfl⟩
    · intro src dst hne t' j' hlt
      rw [agentEmissions_append, agentEmissions_segment, List.append_nil] at hlt
      exact inv.memRemote src dst hne t' j' hlt
    · intro src dst hne
      rw [agentEmissions_append, agentEmissions_segment, List.append_nil]
      exact inv.memFlag src dst hne
  | @fire a h tl kf final values atPC _ events =>
    have hex : ∃ r pid t : Fin 3, a = k3Thread r.val pid.val t.val := by
      by_contra h'
      push Not at h'
      rw [inv.nonThreadNone a h'] at atPC; cases atPC
    obtain ⟨r, pid, t, rfl⟩ := hex
    obtain ⟨k, hkle, hem, hcur⟩ := inv.threadOk r pid t
    -- Helper: fire a singleton group `[em]` where `events : FireGroup _ _ _ [em] final values`
    have fireSingle : ∀ (em : Emission) (htl : tl = []) (heqH : h = em)
        (hlt : k < (k3Events sm wm init r pid t).length)
        (hget : (k3Events sm wm init r pid t)[k] = em)
        (hact : em.actor = k3Thread r.val pid.val t.val)
        (hni : ∀ tr, em.event ≠ .initiate tr),
        ∃ m' p' v, final.mem = m' ∧ p' = [] ∧ values = [v] ∧ final.history = s.history ++ [.issued (k3Thread r.val pid.val t.val) em] ∧
          final.pending = [] ∧ Fire (k3LaunchOf p w) s.toMachine em m' p' v := by
      intro em htl heqH _ _ _ hni
      subst htl; subst heqH
      cases events with
      | cons _ _ _ hf rest =>
        cases rest with
        | nil =>
          have hp := (fire_pending_eq hf hni).trans inv.noPending
          exact ⟨_, _, _, rfl, hp, rfl, rfl, hp, hf⟩
    -- Common invariant rebuild given `em`, `k + 1`, `final.mem` updates, and new cursor
    have rebuild : ∀ (em : Emission)
        (hhist : final.history = s.history ++ [.issued (k3Thread r.val pid.val t.val) em])
        (hp : final.pending = [])
        (hact : em.actor = k3Thread r.val pid.val t.val)
        (hlt : k < (k3Events sm wm init r pid t).length)
        (hget : (k3Events sm wm init r pid t)[k] = em)
        (hnextCur : K3ThreadCursor stScope waitScope waitSem sm wm init r pid t (k + 1) (some (.ready (kf values))))
        (hSelf : ∀ r' : Fin 3, ∀ off : Fin 12,
          final.mem.cell (bufAddr r'.val (r'.val * 12 + off.val)) = init.cell (bufAddr r'.val (r'.val * 12 + off.val)))
        (hRem : ∀ src dst : Fin 3, src ≠ dst → ∀ t' : Fin 3, ∀ j' : Fin 4,
          2 * j'.val + 1 < (agentEmissions (k3Thread src.val dst.val t'.val) final.history).length →
          final.mem.cell (bufAddr dst.val (src.val * 12 + (4 * t'.val + j'.val))) =
            init.cell (bufAddr src.val (src.val * 12 + (4 * t'.val + j'.val))))
        (hFlg : ∀ src dst : Fin 3, src ≠ dst →
          final.mem.cell (flagAddr dst.val src.val) =
            if 10 < (agentEmissions (k3Thread src.val dst.val 0) final.history).length then .of .nat 11
            else init.cell (flagAddr dst.val src.val)),
        K3StateInv stScope waitScope waitSem sm wm init
          { final with pc := Function.update s.pc (k3Thread r.val pid.val t.val) (some (.ready (kf values))) } := by
      intro em hhist hp hact hlt hget hnextCur hSelf hRem hFlg
      refine ⟨hp, ?_, ?_, ?_, hSelf, hRem, hFlg⟩
      · intro b hne
        dsimp only
        rw [Function.update_of_ne (hne r pid t)]
        exact inv.nonThreadNone b hne
      · intro r' pid' t'
        by_cases heq : k3Thread r'.val pid'.val t'.val = k3Thread r.val pid.val t.val
        · rw [k3Thread_eq_iff] at heq
          rcases heq with ⟨h1, h2, h3⟩
          have hr' : r' = r := Fin.ext h1; have hp' : pid' = pid := Fin.ext h2; have ht' : t' = t := Fin.ext h3
          subst hr'; subst hp'; subst ht'
          refine ⟨k + 1, hlt, ?_, ?_⟩
          · dsimp only; rw [hhist, agentEmissions_append, agentEmissions_issued_self, hem]
            exact k3Events_take_succ hlt hget
          · dsimp only; rw [Function.update_self]; exact hnextCur
        · obtain ⟨k', hk', hem', hcur'⟩ := inv.threadOk r' pid' t'
          refine ⟨k', hk', ?_, ?_⟩
          · dsimp only; rw [hhist, agentEmissions_append, agentEmissions_issued_ne (Ne.symm heq), List.append_nil]
            exact hem'
          · dsimp only; rw [Function.update_of_ne heq]; exact hcur'
      · intro o ho
        rw [hhist] at ho
        simp only [List.mem_append, List.mem_singleton] at ho
        rcases ho with ho | rfl
        · exact inv.histShape o ho
        · exact ⟨hact, r, pid, t, rfl⟩
    -- Non-writing event helper (`final.mem = s.mem`)
    have memUnchanged : ∀ (em : Emission)
        (hhist : final.history = s.history ++ [.issued (k3Thread r.val pid.val t.val) em])
        (hmemEq : final.mem = s.mem)
        (hNotBufWrite : ∀ (src dst : Fin 3) (t' : Fin 3) (j' : Fin 4), src ≠ dst →
          k3Thread src.val dst.val t'.val = k3Thread r.val pid.val t.val →
          k ≠ 2 * j'.val + 1)
        (hNotFlagWrite : ∀ (src dst : Fin 3), src ≠ dst →
          k3Thread src.val dst.val 0 = k3Thread r.val pid.val t.val →
          k ≠ 10),
        (∀ r' : Fin 3, ∀ off : Fin 12,
          final.mem.cell (bufAddr r'.val (r'.val * 12 + off.val)) = init.cell (bufAddr r'.val (r'.val * 12 + off.val))) ∧
        (∀ src dst : Fin 3, src ≠ dst → ∀ t' : Fin 3, ∀ j' : Fin 4,
          2 * j'.val + 1 < (agentEmissions (k3Thread src.val dst.val t'.val) final.history).length →
          final.mem.cell (bufAddr dst.val (src.val * 12 + (4 * t'.val + j'.val))) =
            init.cell (bufAddr src.val (src.val * 12 + (4 * t'.val + j'.val)))) ∧
        (∀ src dst : Fin 3, src ≠ dst →
          final.mem.cell (flagAddr dst.val src.val) =
            if 10 < (agentEmissions (k3Thread src.val dst.val 0) final.history).length then .of .nat 11
            else init.cell (flagAddr dst.val src.val)) := by
      intro em hhist hmemEq hNB hNF
      rw [hmemEq]
      refine ⟨inv.memSelf, ?_, ?_⟩
      · intro src dst hne t' j' hlt
        apply inv.memRemote src dst hne t' j'
        rw [hhist, agentEmissions_append] at hlt
        by_cases heq : k3Thread src.val dst.val t'.val = k3Thread r.val pid.val t.val
        · rw [heq, agentEmissions_issued_self] at hlt
          have hlen : (agentEmissions (k3Thread r.val pid.val t.val) s.history).length = k := by
            rw [hem, List.length_take, Nat.min_eq_left hkle]
          simp only [List.length_append, List.length_singleton, hlen] at hlt
          have hneq := hNB src dst t' j' hne heq
          rw [heq, hlen]; omega
        · rw [agentEmissions_issued_ne (Ne.symm heq), List.append_nil] at hlt
          exact hlt
      · intro src dst hne
        rw [inv.memFlag src dst hne, hhist, agentEmissions_append]
        by_cases heq : k3Thread src.val dst.val 0 = k3Thread r.val pid.val t.val
        · rw [heq, agentEmissions_issued_self]
          have hlen : (agentEmissions (k3Thread r.val pid.val t.val) s.history).length = k := by
            rw [hem, List.length_take, Nat.min_eq_left hkle]
          simp only [List.length_append, List.length_singleton, hlen]
          have hneq := hNF src dst hne heq
          by_cases h10 : 10 < k
          · rw [if_pos h10, if_pos (by omega)]
          · rw [if_neg h10, if_neg (by omega)]
        · rw [agentEmissions_issued_ne (Ne.symm heq), List.append_nil]
    unfold K3ThreadCursor at hcur
    by_cases hpr : pid = r
    · rcases hpr.symm with rfl
      by_cases htr : t = r
      · rcases htr.symm with rfl
        simp only [↓reduceIte] at hcur
        have hne_sd : ∀ (src dst : Fin 3) (t' : Fin 3), src ≠ dst →
            k3Thread src.val dst.val t'.val ≠ k3Thread r.val r.val r.val := by
          intro src dst _ hne heq; rw [k3Thread_eq_iff] at heq; exact hne (Fin.ext (heq.1.trans heq.2.1.symm))
        have hk : k = 0 ∨ k = 1 ∨ k = 2 ∨ 3 ≤ k := by omega
        rcases hk with rfl | rfl | rfl | hge
        · rcases hcur with ⟨_, hc⟩ | ⟨kf', hc, hkf⟩
          · rw [atPC] at hc; cases hc
          · rw [atPC] at hc; injection hc with hc'; cases hc'
            have hlt : 0 < (k3Events sm wm init r r r).length := by simp [k3Events]
            have hget : (k3Events sm wm init r r r)[0] = ⟨k3Thread r.val r.val r.val, SyncCut.half ⟨r.val, [r.val]⟩ 3 0, .noValue⟩ := by
              simp [k3Events]
            obtain ⟨m', _, v, hm', _, rfl, hhist, hp, hf⟩ := fireSingle _ rfl rfl hlt hget rfl (by simp [SyncCut.half])
            have hmemEq : final.mem = s.mem := by rw [hm']; cases hf; rfl
            obtain ⟨hs1, hs2, hs3⟩ := memUnchanged _ hhist hmemEq
              (fun src dst t' _ hne heq => absurd heq (hne_sd src dst t' hne))
              (fun src dst hne heq => absurd heq (hne_sd src dst 0 hne))
            obtain ⟨hsN, hkfEq⟩ := hkf [v]
            exact rebuild _ hhist hp rfl hlt hget (by unfold K3ThreadCursor; simp only [↓reduceIte]; exact Or.inl ⟨hsN, congrArg (some ∘ Dist.Cursor.ready) hkfEq⟩) hs1 hs2 hs3
        · rcases hcur with ⟨_, hc⟩ | ⟨kf', hc, hkf⟩
          · rw [atPC] at hc; cases hc
          · rw [atPC] at hc; injection hc with hc'; cases hc'
            have hlt : 1 < (k3Events sm wm init r r r).length := by simp [k3Events]
            have hget : (k3Events sm wm init r r r)[1] = ⟨k3Thread r.val r.val r.val, SyncCut.half ⟨r.val, [r.val]⟩ 3 1, .noValue⟩ := by
              simp [k3Events]
            obtain ⟨m', _, v, hm', _, rfl, hhist, hp, hf⟩ := fireSingle _ rfl rfl hlt hget rfl (by simp [SyncCut.half])
            have hmemEq : final.mem = s.mem := by rw [hm']; cases hf; rfl
            obtain ⟨hs1, hs2, hs3⟩ := memUnchanged _ hhist hmemEq
              (fun src dst t' _ hne heq => absurd heq (hne_sd src dst t' hne))
              (fun src dst hne heq => absurd heq (hne_sd src dst 0 hne))
            obtain ⟨hsN, hkfEq⟩ := hkf [v]
            exact rebuild _ hhist hp rfl hlt hget (by unfold K3ThreadCursor; simp only [↓reduceIte]; exact Or.inl ⟨hsN, congrArg (some ∘ Dist.Cursor.ready) hkfEq⟩) hs1 hs2 hs3
        · rcases hcur with ⟨_, hc⟩ | hc <;> (rw [atPC] at hc; cases hc)
        · rcases Nat.exists_eq_add_of_le' hge with ⟨m, rfl⟩; exact False.elim hcur
      · simp only [↓reduceIte, htr] at hcur
        have hne_sd : ∀ (src dst : Fin 3) (t' : Fin 3), src ≠ dst →
            k3Thread src.val dst.val t'.val ≠ k3Thread r.val r.val t.val := by
          intro src dst _ hne heq; rw [k3Thread_eq_iff] at heq; exact hne (Fin.ext (heq.1.trans heq.2.1.symm))
        have hk : k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 ∨ 4 ≤ k := by omega
        rcases hk with rfl | rfl | rfl | rfl | hge
        · rcases hcur with ⟨_, hc⟩ | ⟨kf', hc, hkf⟩
          · rw [atPC] at hc; cases hc
          · rw [atPC] at hc; injection hc with hc'; cases hc'
            have hlt : 0 < (k3Events sm wm init r r t).length := by simp [k3Events, htr]
            have hget : (k3Events sm wm init r r t)[0] = ⟨k3Thread r.val r.val t.val, .wait (.word (flagAddr r.val t.val)) .eq 11 wm, .noValue⟩ := by
              simp [k3Events, htr]
            obtain ⟨m', _, v, hm', _, rfl, hhist, hp, hf⟩ := fireSingle _ rfl rfl hlt hget rfl (by simp)
            have hmemEq : final.mem = s.mem := by rw [hm']; cases hf; rfl
            obtain ⟨hs1, hs2, hs3⟩ := memUnchanged _ hhist hmemEq
              (fun src dst t' _ hne heq => absurd heq (hne_sd src dst t' hne))
              (fun src dst hne heq => absurd heq (hne_sd src dst 0 hne))
            obtain ⟨hsN, hkfEq⟩ := hkf [v]
            exact rebuild _ hhist hp rfl hlt hget (by unfold K3ThreadCursor; simp only [↓reduceIte, htr]; exact Or.inl ⟨hsN, congrArg (some ∘ Dist.Cursor.ready) hkfEq⟩) hs1 hs2 hs3
        · rcases hcur with ⟨_, hc⟩ | ⟨kf', hc, hkf⟩
          · rw [atPC] at hc; cases hc
          · rw [atPC] at hc; injection hc with hc'; cases hc'
            have hlt : 1 < (k3Events sm wm init r r t).length := by simp [k3Events, htr]
            have hget : (k3Events sm wm init r r t)[1] = ⟨k3Thread r.val r.val t.val, SyncCut.half ⟨r.val, [r.val]⟩ 3 0, .noValue⟩ := by
              simp [k3Events, htr]
            obtain ⟨m', _, v, hm', _, rfl, hhist, hp, hf⟩ := fireSingle _ rfl rfl hlt hget rfl (by simp [SyncCut.half])
            have hmemEq : final.mem = s.mem := by rw [hm']; cases hf; rfl
            obtain ⟨hs1, hs2, hs3⟩ := memUnchanged _ hhist hmemEq
              (fun src dst t' _ hne heq => absurd heq (hne_sd src dst t' hne))
              (fun src dst hne heq => absurd heq (hne_sd src dst 0 hne))
            obtain ⟨hsN, hkfEq⟩ := hkf [v]
            exact rebuild _ hhist hp rfl hlt hget (by unfold K3ThreadCursor; simp only [↓reduceIte, htr]; exact Or.inl ⟨hsN, congrArg (some ∘ Dist.Cursor.ready) hkfEq⟩) hs1 hs2 hs3
        · rcases hcur with ⟨_, hc⟩ | ⟨kf', hc, hkf⟩
          · rw [atPC] at hc; cases hc
          · rw [atPC] at hc; injection hc with hc'; cases hc'
            have hlt : 2 < (k3Events sm wm init r r t).length := by simp [k3Events, htr]
            have hget : (k3Events sm wm init r r t)[2] = ⟨k3Thread r.val r.val t.val, SyncCut.half ⟨r.val, [r.val]⟩ 3 1, .noValue⟩ := by
              simp [k3Events, htr]
            obtain ⟨m', _, v, hm', _, rfl, hhist, hp, hf⟩ := fireSingle _ rfl rfl hlt hget rfl (by simp [SyncCut.half])
            have hmemEq : final.mem = s.mem := by rw [hm']; cases hf; rfl
            obtain ⟨hs1, hs2, hs3⟩ := memUnchanged _ hhist hmemEq
              (fun src dst t' _ hne heq => absurd heq (hne_sd src dst t' hne))
              (fun src dst hne heq => absurd heq (hne_sd src dst 0 hne))
            obtain ⟨hsN, hkfEq⟩ := hkf [v]
            exact rebuild _ hhist hp rfl hlt hget (by unfold K3ThreadCursor; simp only [↓reduceIte, htr]; exact Or.inl ⟨hsN, congrArg (some ∘ Dist.Cursor.ready) hkfEq⟩) hs1 hs2 hs3
        · rcases hcur with ⟨_, hc⟩ | hc <;> (rw [atPC] at hc; cases hc)
        · rcases Nat.exists_eq_add_of_le' hge with ⟨m, rfl⟩; exact False.elim hcur
    · simp only [hpr, ↓reduceIte] at hcur
      -- Sender `pid ≠ r`
      have hLoadFire : ∀ (j : Fin 4) (hkEq : k = 2 * j.val)
          (hWait : isWaitingLoad (k3Thread r.val pid.val t.val) stScope r pid t j (s.pc (k3Thread r.val pid.val t.val)))
          (hNext : ∀ v, PutCut.toScalar (init.cell (bufAddr r.val (r.val * 12 + (4 * t.val + j.val)))) = some v →
            ∀ hs, K3ThreadCursor stScope waitScope waitSem sm wm init r pid t (2 * j.val + 1)
              (some (.ready (K3PC.mk (k3Thread r.val pid.val t.val) (.ok (k3PutCur stScope r.val pid.val t.val (2 * j.val + 1) (some v))) hs))))
          (hNextErr : PutCut.toScalar (init.cell (bufAddr r.val (r.val * 12 + (4 * t.val + j.val)))) = none →
            ∀ e hs, K3ThreadCursor stScope waitScope waitSem sm wm init r pid t (2 * j.val + 1)
              (some (.ready (K3PC.mk (k3Thread r.val pid.val t.val) (.error e) hs)))),
          K3StateInv stScope waitScope waitSem sm wm init
            { final with pc := Function.update s.pc (k3Thread r.val pid.val t.val) (some (.ready (kf values))) } := by
        intro j hkEq ⟨kf', hc, hkf⟩ hNext hNextErr
        subst hkEq
        rw [atPC] at hc; injection hc with hc'; cases hc'
        have hlt : 2 * j.val < (k3Events sm wm init r pid t).length := by
          unfold k3Events; rw [if_neg hpr]; split_ifs <;> simp <;> omega
        have hget : (k3Events sm wm init r pid t)[2 * j.val] =
            ⟨k3Thread r.val pid.val t.val, .access .load (bufAddr r.val (r.val * 12 + (4 * t.val + j.val))) .plain, .noValue⟩ := by
          fin_cases j <;> (simp only [k3Events, hpr, ↓reduceIte]; split_ifs <;> rfl)
        obtain ⟨m', _, v, hm', _, rfl, hhist, hp, hf⟩ := fireSingle _ rfl rfl hlt hget rfl (by simp)
        have hmemEq : final.mem = s.mem := by rw [hm']; cases hf; rfl
        have hvEq : v = some (init.cell (bufAddr r.val (r.val * 12 + (4 * t.val + j.val)))) := by
          cases hf
          have hoff : 4 * t.val + j.val < 12 := by omega
          rw [inv.memSelf r ⟨4 * t.val + j.val, hoff⟩]
        subst hvEq
        obtain ⟨hs1, hs2, hs3⟩ := memUnchanged _ hhist hmemEq
          (fun _ _ _ j' _ _ => by omega) (fun _ _ _ _ => by omega)
        have hkf' := hkf (init.cell (bufAddr r.val (r.val * 12 + (4 * t.val + j.val))))
        cases hts : PutCut.toScalar (init.cell (bufAddr r.val (r.val * 12 + (4 * t.val + j.val)))) with
        | some sc =>
          rw [hts] at hkf'
          obtain ⟨hsN, hkfEq⟩ := hkf'
          exact rebuild _ hhist hp rfl hlt hget (by rw [hkfEq]; exact hNext sc hts hsN) hs1 hs2 hs3
        | none =>
          rw [hts] at hkf'
          obtain ⟨e, hsN, hkfEq⟩ := hkf'
          exact rebuild _ hhist hp rfl hlt hget (by rw [hkfEq]; exact hNextErr hts e hsN) hs1 hs2 hs3
      have hStoreFire : ∀ (j : Fin 4) (hkEq : k = 2 * j.val + 1) (nextC : Cursor)
          (hWait : isWaitingConst (k3Thread r.val pid.val t.val)
            ⟨k3Thread r.val pid.val t.val, .access .store (bufAddr pid.val (r.val * 12 + (4 * t.val + j.val))) .plain,
              .store (init.cell (bufAddr r.val (r.val * 12 + (4 * t.val + j.val))))⟩ nextC
            (s.pc (k3Thread r.val pid.val t.val)))
          (hNext : ∀ hs, K3ThreadCursor stScope waitScope waitSem sm wm init r pid t (2 * j.val + 2)
            (some (.ready (K3PC.mk (k3Thread r.val pid.val t.val) (.ok nextC) hs)))),
          K3StateInv stScope waitScope waitSem sm wm init
            { final with pc := Function.update s.pc (k3Thread r.val pid.val t.val) (some (.ready (kf values))) } := by
        intro j hkEq nextC ⟨kf', hc, hkf⟩ hNext
        subst hkEq
        rw [atPC] at hc; injection hc with hc'; cases hc'
        have hlt : 2 * j.val + 1 < (k3Events sm wm init r pid t).length := by
          unfold k3Events; rw [if_neg hpr]; split_ifs <;> simp <;> omega
        have hget : (k3Events sm wm init r pid t)[2 * j.val + 1] =
            ⟨k3Thread r.val pid.val t.val, .access .store (bufAddr pid.val (r.val * 12 + (4 * t.val + j.val))) .plain,
              .store (init.cell (bufAddr r.val (r.val * 12 + (4 * t.val + j.val))))⟩ := by
          fin_cases j <;> (simp only [k3Events, hpr, ↓reduceIte]; split_ifs <;> rfl)
        obtain ⟨m', _, v, hm', _, rfl, hhist, hp, hf⟩ := fireSingle _ rfl rfl hlt hget rfl (by simp)
        have hmemEq : final.mem = w.put s.mem (bufAddr pid.val (r.val * 12 + (4 * t.val + j.val)))
            (init.cell (bufAddr r.val (r.val * 12 + (4 * t.val + j.val)))) := by
          rw [hm']; cases hf; rfl
        obtain ⟨hsN, hkfEq⟩ := hkf [v]
        refine rebuild _ hhist hp rfl hlt hget (by rw [hkfEq]; exact hNext hsN) ?_ ?_ ?_
        · intro r' off
          rw [hmemEq, w.read_other]
          · exact inv.memSelf r' off
          · intro heq; rw [bufAddr_eq_iff] at heq
            have hprV : pid.val ≠ r.val := fun h => hpr (Fin.ext h)
            omega
        · intro src dst hne t' j' hlt'
          by_cases hsame : bufAddr dst.val (src.val * 12 + (4 * t'.val + j'.val)) =
              bufAddr pid.val (r.val * 12 + (4 * t.val + j.val))
          · rw [bufAddr_eq_iff] at hsame
            have hsrc : src = r := Fin.ext (by omega)
            have hdst : dst = pid := Fin.ext hsame.1
            have ht' : t' = t := Fin.ext (by omega)
            have hj' : j' = j := Fin.ext (by omega)
            subst hsrc; subst hdst; subst ht'; subst hj'
            rw [hmemEq, w.read_same]
          · rw [hmemEq, w.read_other _ _ _ _ hsame]
            apply inv.memRemote src dst hne t' j'
            rw [hhist, agentEmissions_append] at hlt'
            by_cases heq : k3Thread src.val dst.val t'.val = k3Thread r.val pid.val t.val
            · rw [k3Thread_eq_iff] at heq
              rcases heq with ⟨h1, h2, h3⟩
              have hsrc : src = r := Fin.ext h1; have hdst : dst = pid := Fin.ext h2; have ht' : t' = t := Fin.ext h3
              rcases hsrc.symm with rfl; rcases hdst.symm with rfl; rcases ht'.symm with rfl
              have hjne : j' ≠ j := fun h => by subst h; exact hsame rfl
              rw [agentEmissions_issued_self] at hlt'
              have hlen : (agentEmissions (k3Thread r.val pid.val t.val) s.history).length = 2 * j.val + 1 := by
                rw [hem, List.length_take, Nat.min_eq_left hkle]
              simp only [List.length_append, List.length_singleton, hlen] at hlt'
              have hjneV : j'.val ≠ j.val := fun h => hjne (Fin.ext h)
              rw [hlen]; omega
            · rw [agentEmissions_issued_ne (Ne.symm heq), List.append_nil] at hlt'
              exact hlt'
        · intro src dst hne
          rw [hmemEq, w.read_other _ _ _ _ (bufAddr_ne_flagAddr _ _ _ _).symm, inv.memFlag src dst hne,
            hhist, agentEmissions_append]
          by_cases heq : k3Thread src.val dst.val 0 = k3Thread r.val pid.val t.val
          · rw [heq, agentEmissions_issued_self]
            have hlen : (agentEmissions (k3Thread r.val pid.val t.val) s.history).length = 2 * j.val + 1 := by
              rw [hem, List.length_take, Nat.min_eq_left hkle]
            simp only [List.length_append, List.length_singleton, hlen]
            rw [if_neg (by omega), if_neg (by omega)]
          · rw [agentEmissions_issued_ne (Ne.symm heq), List.append_nil]
      have hk : k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4 ∨ k = 5 ∨ k = 6 ∨ k = 7 ∨ k = 8 ∨ k = 9 ∨ k = 10 ∨ k = 11 ∨ 12 ≤ k := by omega
      rcases hk with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
      · rcases hcur with ⟨_, hc⟩ | hW
        · rw [atPC] at hc; cases hc
        · exact hLoadFire 0 rfl hW
            (fun v hv hs => by unfold K3ThreadCursor; simp only [hpr, ↓reduceIte]; exact Or.inl ⟨v, hv, Or.inl ⟨hs, rfl⟩⟩)
            (fun hv e hs => by unfold K3ThreadCursor; simp only [hpr, ↓reduceIte]; exact Or.inr ⟨hv, e, hs, rfl⟩)
      · rcases hcur with ⟨_, _, ⟨_, hc⟩ | hW⟩ | ⟨_, _, _, hc⟩
        · rw [atPC] at hc; cases hc
        · exact hStoreFire 0 rfl _ hW (fun hs => by unfold K3ThreadCursor; simp only [hpr, ↓reduceIte]; exact Or.inl ⟨hs, rfl⟩)
        · rw [atPC] at hc; cases hc
      · rcases hcur with ⟨_, hc⟩ | hW
        · rw [atPC] at hc; cases hc
        · exact hLoadFire 1 rfl hW
            (fun v hv hs => by unfold K3ThreadCursor; simp only [hpr, ↓reduceIte]; exact Or.inl ⟨v, hv, Or.inl ⟨hs, rfl⟩⟩)
            (fun hv e hs => by unfold K3ThreadCursor; simp only [hpr, ↓reduceIte]; exact Or.inr ⟨hv, e, hs, rfl⟩)
      · rcases hcur with ⟨_, _, ⟨_, hc⟩ | hW⟩ | ⟨_, _, _, hc⟩
        · rw [atPC] at hc; cases hc
        · exact hStoreFire 1 rfl _ hW (fun hs => by unfold K3ThreadCursor; simp only [hpr, ↓reduceIte]; exact Or.inl ⟨hs, rfl⟩)
        · rw [atPC] at hc; cases hc
      · rcases hcur with ⟨_, hc⟩ | hW
        · rw [atPC] at hc; cases hc
        · exact hLoadFire 2 rfl hW
            (fun v hv hs => by unfold K3ThreadCursor; simp only [hpr, ↓reduceIte]; exact Or.inl ⟨v, hv, Or.inl ⟨hs, rfl⟩⟩)
            (fun hv e hs => by unfold K3ThreadCursor; simp only [hpr, ↓reduceIte]; exact Or.inr ⟨hv, e, hs, rfl⟩)
      · rcases hcur with ⟨_, _, ⟨_, hc⟩ | hW⟩ | ⟨_, _, _, hc⟩
        · rw [atPC] at hc; cases hc
        · exact hStoreFire 2 rfl _ hW (fun hs => by unfold K3ThreadCursor; simp only [hpr, ↓reduceIte]; exact Or.inl ⟨hs, rfl⟩)
        · rw [atPC] at hc; cases hc
      · rcases hcur with ⟨_, hc⟩ | hW
        · rw [atPC] at hc; cases hc
        · exact hLoadFire 3 rfl hW
            (fun v hv hs => by unfold K3ThreadCursor; simp only [hpr, ↓reduceIte]; exact Or.inl ⟨v, hv, Or.inl ⟨hs, rfl⟩⟩)
            (fun hv e hs => by unfold K3ThreadCursor; simp only [hpr, ↓reduceIte]; exact Or.inr ⟨hv, e, hs, rfl⟩)
      · rcases hcur with ⟨_, _, ⟨_, hc⟩ | hW⟩ | ⟨_, _, _, hc⟩
        · rw [atPC] at hc; cases hc
        · exact hStoreFire 3 rfl _ hW (fun hs => by unfold K3ThreadCursor; simp only [hpr, ↓reduceIte]; exact Or.inl ⟨hs, rfl⟩)
        · rw [atPC] at hc; cases hc
      · rcases hcur with ⟨_, hc⟩ | ⟨kf', hc, hkf⟩
        · rw [atPC] at hc; cases hc
        · rw [atPC] at hc; injection hc with hc'; cases hc'
          have hlt : 8 < (k3Events sm wm init r pid t).length := by
            unfold k3Events; rw [if_neg hpr]; split_ifs <;> simp
          have hget : (k3Events sm wm init r pid t)[8] = ⟨k3Thread r.val pid.val t.val, SyncCut.half ⟨r.val, [pid.val]⟩ 3 0, .noValue⟩ := by
            simp only [k3Events, hpr, ↓reduceIte]; split_ifs <;> rfl
          obtain ⟨m', _, v, hm', _, rfl, hhist, hp, hf⟩ := fireSingle _ rfl rfl hlt hget rfl (by simp [SyncCut.half])
          have hmemEq : final.mem = s.mem := by rw [hm']; cases hf; rfl
          obtain ⟨hs1, hs2, hs3⟩ := memUnchanged _ hhist hmemEq
            (fun _ _ _ j' _ _ => by omega) (fun _ _ _ _ => by omega)
          obtain ⟨hsN, hkfEq⟩ := hkf [v]
          exact rebuild _ hhist hp rfl hlt hget (by unfold K3ThreadCursor; simp only [hpr, ↓reduceIte]; exact Or.inl ⟨hsN, congrArg (some ∘ Dist.Cursor.ready) hkfEq⟩) hs1 hs2 hs3
      · rcases hcur with ⟨_, hc⟩ | ⟨kf', hc, hkf⟩
        · rw [atPC] at hc; cases hc
        · rw [atPC] at hc; injection hc with hc'; cases hc'
          have hlt : 9 < (k3Events sm wm init r pid t).length := by
            unfold k3Events; rw [if_neg hpr]; split_ifs <;> simp
          have hget : (k3Events sm wm init r pid t)[9] = ⟨k3Thread r.val pid.val t.val, SyncCut.half ⟨r.val, [pid.val]⟩ 3 1, .noValue⟩ := by
            simp only [k3Events, hpr, ↓reduceIte]; split_ifs <;> rfl
          obtain ⟨m', _, v, hm', _, rfl, hhist, hp, hf⟩ := fireSingle _ rfl rfl hlt hget rfl (by simp [SyncCut.half])
          have hmemEq : final.mem = s.mem := by rw [hm']; cases hf; rfl
          obtain ⟨hs1, hs2, hs3⟩ := memUnchanged _ hhist hmemEq
            (fun _ _ _ j' _ _ => by omega) (fun _ _ _ _ => by omega)
          obtain ⟨hsN, hkfEq⟩ := hkf [v]
          exact rebuild _ hhist hp rfl hlt hget (by
            unfold K3ThreadCursor; simp only [hpr, ↓reduceIte]
            by_cases ht0 : t.val = 0
            · simp only [ht0, ↓reduceIte]
              have htEq : t = 0 := Fin.ext ht0; subst htEq
              exact Or.inl ⟨hsN, congrArg (some ∘ Dist.Cursor.ready) hkfEq⟩
            · simp only [ht0, ↓reduceIte]
              exact Or.inl ⟨hsN, congrArg (some ∘ Dist.Cursor.ready) hkfEq⟩) hs1 hs2 hs3
      · by_cases ht0 : t.val = 0
        · simp only [ht0, ↓reduceIte] at hcur
          have htEq : t = 0 := Fin.ext ht0; subst htEq
          simp only [Fin.val_zero] at atPC hcur ⊢
          rcases hcur with ⟨_, hc⟩ | ⟨kf', hc, hkf⟩
          · rw [atPC] at hc; cases hc
          · rw [atPC] at hc; injection hc with hc'; cases hc'
            have hlt : 10 < (k3Events sm wm init r pid 0).length := by
              unfold k3Events; rw [if_neg hpr]; simp
            have hget : (k3Events sm wm init r pid 0)[10] =
                ⟨k3Thread r.val pid.val 0, .access .store (flagAddr pid.val r.val) sm, .store (.of .nat 11)⟩ := by
              simp only [k3Events, hpr, ↓reduceIte, Fin.val_zero]; rfl
            obtain ⟨m', _, v, hm', _, rfl, hhist, hp, hf⟩ := fireSingle _ rfl rfl hlt hget rfl (by simp)
            have hmemEq : final.mem = w.put s.mem (flagAddr pid.val r.val) (.of .nat 11) := by
              rw [hm']; cases hf; rfl
            simp only [Fin.val_zero] at hhist hem
            obtain ⟨hsN, hkfEq⟩ := hkf [v]
            refine rebuild _ hhist hp rfl hlt hget
              (by unfold K3ThreadCursor; simp only [hpr, ↓reduceIte, Fin.val_zero]; exact Or.inl ⟨hsN, congrArg (some ∘ Dist.Cursor.ready) hkfEq⟩) ?_ ?_ ?_
            · intro r' off
              rw [hmemEq, w.read_other _ _ _ _ (bufAddr_ne_flagAddr _ _ _ _)]
              exact inv.memSelf r' off
            · intro src dst hne t' j' hlt'
              rw [hmemEq, w.read_other _ _ _ _ (bufAddr_ne_flagAddr _ _ _ _)]
              apply inv.memRemote src dst hne t' j'
              rw [hhist, agentEmissions_append] at hlt'
              by_cases heq : k3Thread src.val dst.val t'.val = k3Thread r.val pid.val 0
              · rw [heq, agentEmissions_issued_self] at hlt'
                have hlen : (agentEmissions (k3Thread r.val pid.val 0) s.history).length = 10 := by
                  rw [hem, List.length_take, Nat.min_eq_left hkle]
                rw [heq, hlen]; omega
              · rw [agentEmissions_issued_ne (Ne.symm heq), List.append_nil] at hlt'
                exact hlt'
            · intro src dst hne
              by_cases hsame : flagAddr dst.val src.val = flagAddr pid.val r.val
              · rw [flagAddr_eq_iff] at hsame
                have hsrc : src = r := Fin.ext hsame.2
                have hdst : dst = pid := Fin.ext hsame.1
                rcases hsrc.symm with rfl; rcases hdst.symm with rfl
                rw [hmemEq, w.read_same, hhist, agentEmissions_append, agentEmissions_issued_self]
                have hlen : (agentEmissions (k3Thread r.val pid.val 0) s.history).length = 10 := by
                  rw [hem, List.length_take, Nat.min_eq_left hkle]
                simp [hlen]
              · rw [hmemEq, w.read_other _ _ _ _ hsame, inv.memFlag src dst hne, hhist, agentEmissions_append]
                have hneA : k3Thread src.val dst.val 0 ≠ k3Thread r.val pid.val 0 := by
                  intro heq; rw [k3Thread_eq_iff] at heq; exact hsame (by rw [heq.1, heq.2.1])
                rw [agentEmissions_issued_ne (Ne.symm hneA), List.append_nil]
        · simp only [ht0, ↓reduceIte] at hcur
          rcases hcur with ⟨_, hc⟩ | hc <;> (rw [atPC] at hc; cases hc)
      · by_cases ht0 : t.val = 0
        · simp only [ht0, ↓reduceIte] at hcur
          have htEq : t = 0 := Fin.ext ht0; subst htEq
          simp only [Fin.val_zero] at atPC hcur
          rcases hcur with ⟨_, hc⟩ | hc <;> (rw [atPC] at hc; cases hc)
        · simp only [ht0, ↓reduceIte] at hcur
      · rcases Nat.exists_eq_add_of_le' hge with ⟨m, rfl⟩; exact False.elim hcur

private theorem k3StateInv_run {p : Program} {stScope waitScope waitSem : String}
    {sm wm : Dist.Mode} (w : CellWrites) (init : DistState)
    (hargs : ∀ r pid t : Fin 3, k3ArgsOf? p r.val pid.val t.val = .ok (k3Args r.val pid.val t.val))
    (hstart : ∀ r pid t : Fin 3, (k3RawLaunchOf p w).start (k3Thread r.val pid.val t.val) =
      some (.ok (k3InitCur stScope waitScope waitSem r.val pid.val t.val)))
    (hmem : (stScope = "sys" ∧ sm = .atomic .sys .release) ∨ (stScope = "gpu" ∧ sm = .atomic .gpu .release))
    (hwait : (waitScope = "sys" ∧ waitSem = "acquire" ∧ wm = .atomic .sys .acquire) ∨
             (waitScope = "gpu" ∧ waitSem = "acquire" ∧ wm = .atomic .gpu .acquire) ∨
             (waitScope = "sys" ∧ waitSem = "volatile" ∧ wm = .plain))
    {cs f} (run : Run (k3LaunchOf p w) ((k3LaunchOf p w).initial init) cs f) :
    K3StateInv stScope waitScope waitSem sm wm init f := by
  suffices ∀ s, K3StateInv stScope waitScope waitSem sm wm init s →
      ∀ {cs f}, Run (k3LaunchOf p w) s cs f → K3StateInv stScope waitScope waitSem sm wm init f from
    this _ (k3StateInv_initial w init hargs hstart) run
  intro s hs cs f r
  induction r with
  | nil => exact hs
  | cons st _ ih => exact ih (k3StateInv_step w init hargs hmem hwait hs st)

/-! ## 6. History / Barrier / `RosterDiscipline` / `SoundLaunch` Corollaries -/

/-- Every emission of thread `(r, pid, t)` in any prefix `h.take n` is a prefix of `k3Events`. -/
private theorem agentEmissions_take_prefix (a : Agent) (h : History) (n : Nat) :
    ∃ m, m ≤ (agentEmissions a h).length ∧ agentEmissions a (h.take n) = (agentEmissions a h).take m := by
  have hsp : h = h.take n ++ h.drop n := (List.take_append_drop n h).symm
  refine ⟨(agentEmissions a (h.take n)).length, ?_, ?_⟩
  · conv_rhs => rw [hsp, agentEmissions_append]
    simp
  · conv_rhs => rw [hsp, agentEmissions_append]
    simp

private theorem agentEmissions_mem_of_getElem? {a : Agent} {h : History} {i : Nat} {em : Emission}
    (hi : h[i]? = some (.issued a em)) :
    em ∈ agentEmissions a h := by
  have hm := List.mem_of_getElem? hi
  simp only [agentEmissions, List.mem_filterMap]
  exact ⟨.issued a em, hm, by simp⟩

/-- Position map: if `h[i]? = some (.issued a em)`, then `em` is at position `(agentEmissions a (h.take i)).length`
in `agentEmissions a h`, and strictly earlier positions in `agentEmissions a h` come from strictly smaller indices! -/
private theorem agentEmissions_pos_of_getElem? {a : Agent} {h : History} {i : Nat} {em : Emission}
    (hi : h[i]? = some (.issued a em)) :
    let pos := (agentEmissions a (h.take i)).length
    pos < (agentEmissions a h).length ∧ (agentEmissions a h)[pos]? = some em := by
  intro pos
  have hlt : i < h.length := (List.getElem?_eq_some_iff.mp hi).1
  have h2 : h.drop i = .issued a em :: h.drop (i + 1) := by
    rw [List.drop_eq_getElem_cons hlt]
    have hget : h[i] = .issued a em := Option.some.inj (by rw [← List.getElem?_eq_getElem hlt]; exact hi)
    rw [hget]
  have hsplit : h = h.take i ++ [.issued a em] ++ h.drop (i + 1) := by
    calc h = h.take i ++ h.drop i := (List.take_append_drop i h).symm
      _ = h.take i ++ (.issued a em :: h.drop (i + 1)) := by rw [h2]
      _ = h.take i ++ [.issued a em] ++ h.drop (i + 1) := by simp
  have hemSplit : agentEmissions a h = agentEmissions a (h.take i) ++ [em] ++ agentEmissions a (h.drop (i + 1)) := by
    conv_lhs => rw [hsplit]
    simp only [agentEmissions_append, agentEmissions_issued_self]
  rw [hemSplit]
  refine ⟨by simp [pos], ?_⟩
  rw [List.getElem?_append_left (by simp [pos]), List.getElem?_append_right (Nat.le_refl _)]
  simp

private theorem agentEmissions_getElem?_exists_index {a : Agent} {h : History} {pos : Nat} {em : Emission}
    (hpos : (agentEmissions a h)[pos]? = some em) :
    ∃ i, h[i]? = some (.issued a em) ∧ (agentEmissions a (h.take i)).length = pos := by
  induction h generalizing pos with
  | nil => simp [agentEmissions] at hpos
  | cons o rest ih =>
    cases o with
    | segment _ _ _ =>
      simp only [agentEmissions, List.filterMap_cons] at hpos
      obtain ⟨i, hi, hlen⟩ := ih hpos
      exact ⟨i + 1, hi, by simp only [List.take_succ_cons, agentEmissions, List.filterMap_cons] at hlen ⊢; exact hlen⟩
    | delivered _ _ _ =>
      simp only [agentEmissions, List.filterMap_cons] at hpos
      obtain ⟨i, hi, hlen⟩ := ih hpos
      exact ⟨i + 1, hi, by simp only [List.take_succ_cons, agentEmissions, List.filterMap_cons] at hlen ⊢; exact hlen⟩
    | issued b em' =>
      by_cases hba : b = a
      · subst hba
        simp only [agentEmissions, List.filterMap_cons, ↓reduceIte] at hpos
        cases pos with
        | zero =>
          simp at hpos; subst hpos
          exact ⟨0, rfl, rfl⟩
        | succ pos' =>
          simp only [List.getElem?_cons_succ] at hpos
          obtain ⟨i, hi, hlen⟩ := ih hpos
          exact ⟨i + 1, hi, by simp only [List.take_succ_cons, agentEmissions, List.filterMap_cons, ↓reduceIte, List.length_cons] at hlen ⊢; omega⟩
      · simp only [agentEmissions, List.filterMap_cons, hba, ↓reduceIte] at hpos
        obtain ⟨i, hi, hlen⟩ := ih hpos
        exact ⟨i + 1, hi, by simp only [List.take_succ_cons, agentEmissions, List.filterMap_cons, hba, ↓reduceIte] at hlen ⊢; exact hlen⟩

private theorem agentEmissions_mono_index {a : Agent} {h : History} {i j : Nat}
    (hlt : (agentEmissions a (h.take i)).length < (agentEmissions a (h.take j)).length) :
    i < j := by
  by_contra hge
  have hle : j ≤ i := by omega
  have hpre : h.take j = (h.take i).take j := by rw [List.take_take, Nat.min_eq_left hle]
  obtain ⟨m, hm, heq⟩ := agentEmissions_take_prefix a (h.take i) j
  rw [← hpre] at heq
  have hlen : (agentEmissions a (h.take j)).length ≤ (agentEmissions a (h.take i)).length := by
    rw [heq, List.length_take]; omega
  omega

/-- Direct `HB` from program order of any two occurrences issued by the same agent `a` at `i < j`. -/
private theorem hb_of_po {l : Launch K3PC} {h : History} {p : Addr} {i j : Nat} {a : Agent} {x y : Occurrence}
    (hij : i < j) (hx : h[i]? = some x) (hy : h[j]? = some y)
    (hpx : x.program? = some a) (hpy : y.program? = some a) :
    HB l h p i j :=
  .single ⟨x, y, hx, hy, hij, Or.inl ⟨a, hpx, hpy⟩⟩

/-- Convert `Trace.arrivals` over a history prefix `h.take n` to `countP` over `agentEmissions`. -/
private theorem arrivals_eq_agentEmissions_countP {h : History}
    (hsh : ∀ o ∈ h, match o with
      | .segment _ _ _ => True
      | .issued a em => em.actor = a
      | .delivered .. => False)
    (a : Agent) (c : Counter) :
    Trace.arrivals (h.filterMap Occurrence.event?) a c =
      (agentEmissions a h).countP (fun em => decide (em.event.bump?.map Bump.counter = some c)) := by
  induction h with
  | nil => rfl
  | cons o rest ih =>
    have hrest : ∀ x ∈ rest, match x with
      | .segment _ _ _ => True | .issued a em => em.actor = a | .delivered .. => False :=
      fun x hx => hsh x (List.mem_cons_of_mem _ hx)
    have ho := hsh o (List.mem_cons_self ..)
    cases o with
    | segment _ _ _ =>
      simp only [List.filterMap_cons, Occurrence.event?, agentEmissions]
      exact ih hrest
    | delivered _ _ _ => exact False.elim ho
    | issued b em =>
      simp only [List.filterMap_cons, Occurrence.event?, Trace.arrivals, List.countP_cons,
        agentEmissions] at *
      by_cases hba : b = a
      · subst hba
        simp only [↓reduceIte, List.countP_cons, ho, true_and]
        rw [ih hrest]
      · simp only [hba, ↓reduceIte, ho, false_and, decide_false, Bool.false_eq_true, Nat.add_zero]
        rw [ih hrest]

/-- Exact arrival count of thread `(r, pid, t)` on `c` in `(k3Events sm wm init r pid t).take k`. -/
private theorem k3Events_arrivals_bound (sm wm : Dist.Mode) (init : DistState) (r pid t : Fin 3)
    (c : Counter) (k : Nat) :
    let arrPos := if pid = r then (if t = r then 0 else 1) else 8
    ((k3Events sm wm init r pid t).take k).countP
      (fun em => decide (em.event.bump?.map Bump.counter = some c)) =
      if c = k3PhaseObj r.val pid.val ∧ arrPos < k then 1 else 0 := by
  intro arrPos
  by_cases hc : c = k3PhaseObj r.val pid.val
  · subst hc
    have htakeAll : ∀ {α : Type} (l : List α), l.length ≤ k → l.take k = l := fun l hl => List.take_of_length_le hl
    unfold k3Events arrPos
    by_cases h1 : pid = r
    · by_cases h2 : t = r
      · simp only [h1, h2, ↓reduceIte, true_and]
        rcases (show k = 0 ∨ 1 ≤ k by omega) with rfl | hge
        · simp [List.take_zero]
        · rcases (show k = 1 ∨ 2 ≤ k by omega) with rfl | hge2
          · simp [List.take_succ_cons, List.take_zero, SyncCut.half, k3PhaseObj, Event.bump?]
          · rw [htakeAll _ (by simp; omega)]
            simp [SyncCut.half, k3PhaseObj, Event.bump?, show 0 < k by omega]
      · simp only [h1, h2, ↓reduceIte, true_and]
        rcases (show k = 0 ∨ k = 1 ∨ k = 2 ∨ 3 ≤ k by omega) with rfl | rfl | rfl | hge
        · simp [List.take_zero]
        · simp [List.take_succ_cons, List.take_zero, SyncCut.half, k3PhaseObj, Event.bump?]
        · simp [List.take_succ_cons, List.take_zero, SyncCut.half, k3PhaseObj, Event.bump?]
        · rw [htakeAll _ (by simp; omega)]
          simp [SyncCut.half, k3PhaseObj, Event.bump?, show 1 < k by omega]
    · by_cases h3 : t.val = 0
      · simp only [h1, h3, ↓reduceIte, true_and]
        rcases (show k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4 ∨ k = 5 ∨ k = 6 ∨ k = 7 ∨ k = 8 ∨ k = 9 ∨ k = 10 ∨ 11 ≤ k by omega) with
          rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
        all_goals try (simp [List.cons_append, List.nil_append, List.take_zero, List.take_succ_cons, SyncCut.half, k3PhaseObj, Event.bump?]; done)
        rw [htakeAll _ (by simp; omega)]
        simp [List.cons_append, List.nil_append, SyncCut.half, k3PhaseObj, Event.bump?, show 8 < k by omega]
      · simp only [h1, h3, ↓reduceIte, true_and]
        rcases (show k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4 ∨ k = 5 ∨ k = 6 ∨ k = 7 ∨ k = 8 ∨ k = 9 ∨ 10 ≤ k by omega) with
          rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
        all_goals try (simp [List.cons_append, List.nil_append, List.take_zero, List.take_succ_cons, SyncCut.half, k3PhaseObj, Event.bump?]; done)
        rw [htakeAll _ (by simp; omega)]
        simp [List.cons_append, List.nil_append, SyncCut.half, k3PhaseObj, Event.bump?, show 8 < k by omega]
  · rw [if_neg (fun h => hc h.1)]
    rw [List.countP_eq_zero]
    intro em hmem
    have hmem' := List.mem_of_mem_take hmem
    unfold k3Events at hmem'
    split_ifs at hmem' <;>
      (simp only [List.cons_append, List.nil_append, List.mem_cons,
        List.not_mem_nil, or_false] at hmem';
       rcases hmem' with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
       (simp [SyncCut.half, Event.bump?]; try exact Ne.symm hc))

private theorem k3_counter_value_eq_sum {stScope waitScope waitSem : String}
    {sm wm : Dist.Mode} {init : DistState} {s : Config K3PC}
    (inv : K3StateInv stScope waitScope waitSem sm wm init s) (n : Nat) (r pid : Fin 3) :
    let tr := (s.history.take n).filterMap Occurrence.event?
    let c := k3PhaseObj r.val pid.val
    Counter.value (fun _ => 0) tr c =
      Trace.arrivals tr (k3Thread r.val pid.val 0) c +
      Trace.arrivals tr (k3Thread r.val pid.val 1) c +
      Trace.arrivals tr (k3Thread r.val pid.val 2) c := by
  intro tr c
  -- Every bump of `c` in `s.history` is `.add 1` by `k3Thread r pid t` (`t : Fin 3`)
  have hstep : ∀ (h : History),
      (∀ o ∈ h, match o with
        | .segment _ _ _ => True
        | .issued a em => em.actor = a ∧
            (∀ b, em.event.bump? = some b → b.counter = c →
              b.op = .add ∧ b.amount = 1 ∧ ∃ t : Fin 3, a = k3Thread r.val pid.val t.val)
        | .delivered .. => False) →
      Counter.value (fun _ => 0) (h.filterMap Occurrence.event?) c =
        Trace.arrivals (h.filterMap Occurrence.event?) (k3Thread r.val pid.val 0) c +
        Trace.arrivals (h.filterMap Occurrence.event?) (k3Thread r.val pid.val 1) c +
        Trace.arrivals (h.filterMap Occurrence.event?) (k3Thread r.val pid.val 2) c := by
    intro h hh
    suffices ∀ initV : Nat,
        (h.filterMap Occurrence.event?).foldl
          (fun v x => match x.2.bump? with
            | some b => if b.counter = c then b.op.apply v b.amount else v
            | none => v) initV =
        initV +
          Trace.arrivals (h.filterMap Occurrence.event?) (k3Thread r.val pid.val 0) c +
          Trace.arrivals (h.filterMap Occurrence.event?) (k3Thread r.val pid.val 1) c +
          Trace.arrivals (h.filterMap Occurrence.event?) (k3Thread r.val pid.val 2) c by
      simpa [Counter.value] using this 0
    induction h with
    | nil => intro initV; simp [Trace.arrivals]
    | cons o rest ih =>
      intro initV
      have hrest := fun x hx => hh x (List.mem_cons_of_mem _ hx)
      have ho := hh o (List.mem_cons_self ..)
      cases o with
      | segment _ _ _ => exact ih hrest initV
      | delivered _ _ _ => exact False.elim ho
      | issued a em =>
        rcases ho with ⟨hact, hbump⟩
        have hfm : List.filterMap Occurrence.event? (.issued a em :: rest) =
            (a, em.event) :: List.filterMap Occurrence.event? rest := by
          simp [Occurrence.event?, hact]
        have har : ∀ x, Trace.arrivals ((a, em.event) :: List.filterMap Occurrence.event? rest) x c =
            Trace.arrivals (List.filterMap Occurrence.event? rest) x c +
              if decide (a = x ∧ em.event.bump?.map Bump.counter = some c) then 1 else 0 := by
          intro x; simp [Trace.arrivals, List.countP_cons]
        rw [hfm, List.foldl_cons, har, har, har]
        cases hb : em.event.bump? with
        | none =>
          simp only [Option.map_none, reduceCtorEq, and_false, decide_false, Bool.false_eq_true,
            ↓reduceIte, Nat.add_zero]
          exact ih hrest initV
        | some b =>
          by_cases hbc : b.counter = c
          · obtain ⟨hop, hamt, t, rfl⟩ := hbump b hb hbc
            have hstepV : b.op.apply initV b.amount = initV + 1 := by simp [hop, hamt, SignalOp.apply]
            simp only [hbc, ↓reduceIte, hstepV, Option.map_some, and_true]
            rw [ih hrest (initV + 1)]
            fin_cases t <;> (simp [k3Thread_eq_iff]; omega)
          · simp only [hbc, ↓reduceIte, Option.map_some, Option.some.injEq, and_false,
              decide_false, Bool.false_eq_true, Nat.add_zero]
            exact ih hrest initV
  apply hstep (s.history.take n)
  intro o ho
  have ho' := List.mem_of_mem_take ho
  have hsh := inv.histShape o ho'
  cases o with
  | segment _ _ _ => exact True.intro
  | delivered _ _ _ => exact False.elim hsh
  | issued a em =>
    rcases hsh with ⟨hact, r', pid', t', rfl⟩
    refine ⟨hact, fun b hb hbc => ?_⟩
    obtain ⟨k, _, hem, _⟩ := inv.threadOk r' pid' t'
    have hmem : em ∈ agentEmissions (k3Thread r'.val pid'.val t'.val) s.history := by
      simp only [agentEmissions, List.mem_filterMap]; exact ⟨_, ho', by simp⟩
    rw [hem] at hmem
    have hmem' := List.mem_of_mem_take hmem
    unfold k3Events at hmem'
    have hphaseEq : k3PhaseObj r'.val pid'.val = c → r' = r ∧ pid' = pid := by
      intro hpeq
      simp only [k3PhaseObj, c, SyncCut.phaseObject, Counter.phase.injEq, Cta.mk.injEq, List.cons.injEq, and_true] at hpeq
      exact ⟨Fin.ext hpeq.1, Fin.ext hpeq.2⟩
    split_ifs at hmem' <;>
      (simp only [List.cons_append, List.nil_append, List.mem_cons,
        List.not_mem_nil, or_false] at hmem';
       rcases hmem' with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
       simp only [SyncCut.half, ↓reduceIte, Event.bump?, Option.some.injEq, reduceCtorEq] at hb;
       subst hb; obtain ⟨rfl, rfl⟩ := hphaseEq hbc; exact ⟨rfl, rfl, t', rfl⟩)

/-- **`RosterDiscipline`** holds on every reachable trace of `k3LaunchOf p w`! -/
private theorem k3StateInv_rosterDiscipline {p : Program} {stScope waitScope waitSem : String}
    {sm wm : Dist.Mode} {w : CellWrites} {init : DistState} {s : Config K3PC}
    (inv : K3StateInv stScope waitScope waitSem sm wm init s) :
    RosterDiscipline (k3LaunchOf p w) s.trace := by
  -- Map `s.trace = pre ++ x :: post` back to an index `idx` in `s.history`
  have htraceIdx : ∀ pre x post, s.trace = pre ++ x :: post →
      ∃ idx a em, s.history[idx]? = some (.issued a em) ∧ x = (a, em.event) ∧
        pre = (s.history.take idx).filterMap Occurrence.event? := by
    intro pre x post heq
    have aux : ∀ (h : History) (pre : Trace) (x : Agent × Event) (post : Trace),
        (∀ o ∈ h, match o with | .segment _ _ _ => True | .issued a em => em.actor = a | .delivered .. => False) →
        h.filterMap Occurrence.event? = pre ++ x :: post →
        ∃ idx a em, h[idx]? = some (.issued a em) ∧ x = (a, em.event) ∧
          pre = (h.take idx).filterMap Occurrence.event? := by
      intro h
      induction h with
      | nil => intro pre x post _ h; simp at h
      | cons o rest ih =>
        intro pre x post hh heq
        have hrest := fun y hy => hh y (List.mem_cons_of_mem _ hy)
        have ho := hh o (List.mem_cons_self ..)
        cases o with
        | segment owner rd wr =>
          have hfm : List.filterMap Occurrence.event? (.segment owner rd wr :: rest) =
              List.filterMap Occurrence.event? rest := rfl
          rw [hfm] at heq
          obtain ⟨idx, a, em, hi, hx, hpre⟩ := ih pre x post hrest heq
          exact ⟨idx + 1, a, em, hi, hx, by simp [List.take_succ_cons, Occurrence.event?, hpre]⟩
        | delivered _ _ _ => exact False.elim ho
        | issued a em =>
          have hfm : List.filterMap Occurrence.event? (.issued a em :: rest) =
              (a, em.event) :: List.filterMap Occurrence.event? rest := by
            simp [Occurrence.event?, ho]
          rw [hfm] at heq
          cases pre with
          | nil =>
            simp only [List.nil_append, List.cons.injEq] at heq
            exact ⟨0, a, em, rfl, heq.1.symm, rfl⟩
          | cons y pre' =>
            simp only [List.cons_append, List.cons.injEq] at heq
            obtain ⟨idx, b, em', hi, hx, hpre⟩ := ih pre' x post hrest heq.2
            exact ⟨idx + 1, b, em', hi, hx, by simp [List.take_succ_cons, Occurrence.event?, ho, heq.1, hpre]⟩
    exact aux s.history pre x post (fun o ho => by
      have hs := inv.histShape o ho; cases o with | segment => trivial | issued => exact hs.1 | delivered => exact False.elim hs) heq
  intro pre x post heq c _
  obtain ⟨idx, a, em, hidx, rfl, hpre⟩ := htraceIdx pre x post heq
  have hsh := inv.histShape _ (List.mem_of_getElem? hidx)
  obtain ⟨_, r, pid, t, rfl⟩ := hsh
  obtain ⟨k, hkle, hem, _⟩ := inv.threadOk r pid t
  obtain ⟨hposLt, hposGet⟩ := agentEmissions_pos_of_getElem? hidx
  obtain ⟨pos, hposDef⟩ : ∃ pos, pos = (agentEmissions (k3Thread r.val pid.val t.val) (s.history.take idx)).length := ⟨_, rfl⟩
  have hpreEm : agentEmissions (k3Thread r.val pid.val t.val) (s.history.take idx) =
      (k3Events sm wm init r pid t).take pos := by
    obtain ⟨m, hm, htake⟩ := agentEmissions_take_prefix (k3Thread r.val pid.val t.val) s.history idx
    have hmEq : m = pos := by
      have h1 := congrArg List.length htake
      rw [List.length_take, Nat.min_eq_left hm, ← hposDef] at h1; exact h1.symm
    subst hmEq
    rw [htake, hem, List.take_take, Nat.min_eq_left]
    rw [hem, List.length_take, Nat.min_eq_left hkle, ← hposDef] at hposLt; omega
  have hposLtK : pos < k := by
    rw [hem, List.length_take, Nat.min_eq_left hkle, ← hposDef] at hposLt; exact hposLt
  have hgetEv : (k3Events sm wm init r pid t)[pos]? = some em := by
    rw [hem, ← hposDef, List.getElem?_take_of_lt hposLtK] at hposGet; exact hposGet
  have hshTake : ∀ o ∈ s.history.take idx, match o with | .segment _ _ _ => True | .issued a em => em.actor = a | .delivered .. => False := by
    intro o ho; have hs := inv.histShape o (List.mem_of_mem_take ho)
    cases o with | segment => trivial | issued => exact hs.1 | delivered => exact False.elim hs
  have harrPre : Trace.arrivals pre (k3Thread r.val pid.val t.val) c =
      if c = k3PhaseObj r.val pid.val ∧ (if pid = r then (if t = r then 0 else 1) else 8) < pos then 1 else 0 := by
    rw [hpre, arrivals_eq_agentEmissions_countP hshTake, hpreEm]
    exact k3Events_arrivals_bound sm wm init r pid t c pos
  have hrost : (k3LaunchOf p w).roster (k3PhaseObj r.val pid.val) =
      some [k3Thread r.val pid.val 0, k3Thread r.val pid.val 1, k3Thread r.val pid.val 2] := by
    simp [k3LaunchOf, k3Roster, k3PhaseObj, SyncCut.phaseObject, r.isLt, pid.isLt]
  have hnodup : [k3Thread r.val pid.val 0, k3Thread r.val pid.val 1, k3Thread r.val pid.val 2].Nodup := by
    simp [k3Thread_eq_iff]
  have hmemT : k3Thread r.val pid.val t.val ∈ [k3Thread r.val pid.val 0, k3Thread r.val pid.val 1, k3Thread r.val pid.val 2] := by
    fin_cases t <;> simp
  constructor
  · intro b hb hbc
    have hcases : c = k3PhaseObj r.val pid.val ∧ pos = (if pid = r then (if t = r then 0 else 1) else 8) ∧
        b = ⟨c, .add, 1, .atomic .cta .release⟩ := by
      have hpos : pos = 0 ∨ pos = 1 ∨ pos = 2 ∨ pos = 3 ∨ pos = 4 ∨ pos = 5 ∨ pos = 6 ∨
          pos = 7 ∨ pos = 8 ∨ pos = 9 ∨ pos = 10 ∨ 11 ≤ pos := by omega
      unfold k3Events at hgetEv
      by_cases h1 : pid = r
      · by_cases h2 : t = r
        · simp only [h1, h2, ↓reduceIte] at hgetEv ⊢
          rcases hpos with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
          all_goals try (rw [List.getElem?_eq_none (by simp; omega)] at hgetEv; cases hgetEv)
          all_goals try (simp [SyncCut.half] at hgetEv; done)
          all_goals (simp [SyncCut.half] at hgetEv; subst hgetEv; try (simp [Event.bump?] at hb; done))
          simp [Event.bump?] at hb; subst hb; simp only at hbc; exact ⟨hbc.symm, rfl, by rw [hbc]⟩
        · simp only [h1, h2, ↓reduceIte] at hgetEv ⊢
          rcases hpos with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
          all_goals try (rw [List.getElem?_eq_none (by simp; omega)] at hgetEv; cases hgetEv)
          all_goals try (simp [SyncCut.half] at hgetEv; done)
          all_goals (simp [SyncCut.half] at hgetEv; subst hgetEv; try (simp [Event.bump?] at hb; done))
          simp [Event.bump?] at hb; subst hb; simp only at hbc; exact ⟨hbc.symm, rfl, by rw [hbc]⟩
      · by_cases h3 : t.val = 0
        · simp only [h1, h3, ↓reduceIte] at hgetEv ⊢
          rcases hpos with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
          all_goals try (rw [List.getElem?_eq_none (by simp; omega)] at hgetEv; cases hgetEv)
          all_goals (simp [List.cons_append, List.nil_append, SyncCut.half] at hgetEv; subst hgetEv; try (simp [Event.bump?] at hb; done))
          simp [Event.bump?] at hb; subst hb; simp only at hbc; exact ⟨hbc.symm, rfl, by rw [hbc]⟩
        · simp only [h1, h3, ↓reduceIte] at hgetEv ⊢
          rcases hpos with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
          all_goals try (rw [List.getElem?_eq_none (by simp; omega)] at hgetEv; cases hgetEv)
          all_goals try (simp [List.cons_append, List.nil_append, SyncCut.half] at hgetEv; done)
          all_goals (simp [List.cons_append, List.nil_append, SyncCut.half] at hgetEv; subst hgetEv; try (simp [Event.bump?] at hb; done))
          simp [Event.bump?] at hb; subst hb; simp only at hbc; exact ⟨hbc.symm, rfl, by rw [hbc]⟩
    rcases hcases with ⟨rfl, hposEq, rfl⟩
    refine ⟨[k3Thread r.val pid.val 0, k3Thread r.val pid.val 1, k3Thread r.val pid.val 2],
      .atomic .cta .release, hrost, hnodup, rfl, hmemT, rfl, Or.inl ?_⟩
    rw [harrPre, hposEq]; simp
  · intro cmp n m members hev hrm
    have hcases : c = k3PhaseObj r.val pid.val ∧ pos = (if pid = r then (if t = r then 0 else 1) else 8) + 1 ∧
        cmp = .ge ∧ n = 3 := by
      have hpos : pos = 0 ∨ pos = 1 ∨ pos = 2 ∨ pos = 3 ∨ pos = 4 ∨ pos = 5 ∨ pos = 6 ∨
          pos = 7 ∨ pos = 8 ∨ pos = 9 ∨ pos = 10 ∨ 11 ≤ pos := by omega
      unfold k3Events at hgetEv
      by_cases h1 : pid = r
      · by_cases h2 : t = r
        · simp only [h1, h2, ↓reduceIte] at hgetEv ⊢
          rcases hpos with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
          all_goals try (rw [List.getElem?_eq_none (by simp; omega)] at hgetEv; cases hgetEv)
          all_goals try (simp [SyncCut.half] at hgetEv; done)
          all_goals (simp [SyncCut.half] at hgetEv; subst hgetEv; try (simp at hev; done))
          simp at hev; rcases hev with ⟨rfl, rfl, rfl, rfl⟩; exact ⟨rfl, rfl, rfl, rfl⟩
        · simp only [h1, h2, ↓reduceIte] at hgetEv ⊢
          rcases hpos with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
          all_goals try (rw [List.getElem?_eq_none (by simp; omega)] at hgetEv; cases hgetEv)
          all_goals try (simp [SyncCut.half] at hgetEv; done)
          all_goals (simp [SyncCut.half] at hgetEv; subst hgetEv; try (simp at hev; done))
          · simp at hev; rcases hev with ⟨rfl, _, _, _⟩; simp [k3LaunchOf, k3Roster] at hrm
          · simp at hev; rcases hev with ⟨rfl, rfl, rfl, rfl⟩; exact ⟨rfl, rfl, rfl, rfl⟩
      · by_cases h3 : t.val = 0
        · simp only [h1, h3, ↓reduceIte] at hgetEv ⊢
          rcases hpos with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
          all_goals try (rw [List.getElem?_eq_none (by simp; omega)] at hgetEv; cases hgetEv)
          all_goals (simp [List.cons_append, List.nil_append, SyncCut.half] at hgetEv; subst hgetEv; try (simp at hev; done))
          simp at hev; rcases hev with ⟨rfl, rfl, rfl, rfl⟩; exact ⟨rfl, rfl, rfl, rfl⟩
        · simp only [h1, h3, ↓reduceIte] at hgetEv ⊢
          rcases hpos with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
          all_goals try (rw [List.getElem?_eq_none (by simp; omega)] at hgetEv; cases hgetEv)
          all_goals try (simp [List.cons_append, List.nil_append, SyncCut.half] at hgetEv; done)
          all_goals (simp [List.cons_append, List.nil_append, SyncCut.half] at hgetEv; subst hgetEv; try (simp at hev; done))
          simp at hev; rcases hev with ⟨rfl, rfl, rfl, rfl⟩; exact ⟨rfl, rfl, rfl, rfl⟩
    rcases hcases with ⟨rfl, hposEq, rfl, rfl⟩
    rw [hrost] at hrm; cases hrm
    have harr1 : Trace.arrivals pre (k3Thread r.val pid.val t.val) (k3PhaseObj r.val pid.val) = 1 := by
      rw [harrPre, hposEq]; simp
    exact ⟨hmemT, rfl, by rw [harr1]; decide, by simp [harr1]⟩

/-- **`SoundLaunch` for the shared-frontend K3 launch (`k3Launch w`):**
unconditionally discharges all 7 `SoundLaunch` obligations including `RosterDiscipline` on the
rostered 3-thread `T.sync_threads()` CTA barriers! -/
theorem k3_soundLaunch (w : CellWrites) : SoundLaunch (k3Launch w) where
  localNext := k3LaunchOf_localNext k3Spec w
  footprints := k3LaunchOf_footprints k3Args_ofProgram w
  pidLength := k3LaunchOf_pidLength k3Args_ofProgram w
  groups := k3LaunchOf_groups k3Spec w
  nestedPath s sched f run x hx y hy a hxa hya := by
    have inv := k3StateInv_run (stScope := "sys") (waitScope := "sys") (waitSem := "acquire")
      (sm := .atomic .sys .release) (wm := .atomic .sys .acquire) w s
      k3Args_ofProgram (k3Start_repaired w) (Or.inl ⟨rfl, rfl⟩) (Or.inl ⟨rfl, rfl, rfl⟩) run
    have hown : ∀ o ∈ f.history, o.program? = some a → o.owner = a := by
      intro o ho hpa; have hs := inv.histShape o ho
      cases o with
      | segment _ _ _ => simp [Occurrence.program?] at hpa; exact hpa
      | issued _ _ => simp [Occurrence.program?] at hpa; subst hpa; exact hs.1
      | delivered _ _ _ => exact False.elim hs
    rw [hown x hx hxa, hown y hy hya]
    exact Or.inl (by cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf])
  uniqueThreadPath s sched f run x hx y hy c g t hxo hyo a b hxa hyb := by
    have inv := k3StateInv_run (stScope := "sys") (waitScope := "sys") (waitSem := "acquire")
      (sm := .atomic .sys .release) (wm := .atomic .sys .acquire) w s
      k3Args_ofProgram (k3Start_repaired w) (Or.inl ⟨rfl, rfl⟩) (Or.inl ⟨rfl, rfl, rfl⟩) run
    have hown : ∀ o ∈ f.history, ∀ q, o.program? = some q → o.owner = q := by
      intro o ho q hpa; have hs := inv.histShape o ho
      cases o with
      | segment _ _ _ => simp [Occurrence.program?] at hpa; exact hpa
      | issued _ _ => simp [Occurrence.program?] at hpa; subst hpa; exact hs.1
      | delivered _ _ _ => exact False.elim hs
    rw [← hown x hx a hxa, ← hown y hy b hyb, hxo, hyo]
  rosters s sched f run :=
    k3StateInv_rosterDiscipline (k3StateInv_run (stScope := "sys") (waitScope := "sys") (waitSem := "acquire")
      (sm := .atomic .sys .release) (wm := .atomic .sys .acquire) w s
      k3Args_ofProgram (k3Start_repaired w) (Or.inl ⟨rfl, rfl⟩) (Or.inl ⟨rfl, rfl, rfl⟩) run)

/-! ## 7. Specification, `DRF`, `NoFault`, Cross-Rank + CTA `HB`, `ImplementsAll`, and `Completes` -/

/-- Host precondition for repaired T03 K3: `(WORLD_SIZE,)` `symm_flag` is zero-initialized. -/
def K3FreshFlags (s : DistState) : Prop :=
  ∀ r p : Fin 3, r ≠ p → s.cell (flagAddr r.val p.val) = .of .nat 0

/-- Supported-dtype input precondition on local `symm_buf` slices (`PutCut.toScalar` succeeds). -/
def K3Inputs (s : DistState) : Prop :=
  ∀ r : Fin 3, ∀ k : Fin 12, (PutCut.toScalar (s.cell (bufAddr r.val (r.val * 12 + k.val)))).isSome

/-- S7 AllGather postcondition across all 3 ranks × 3 segments × 12 elements. -/
def K3Result (init s : DistState) : Prop :=
  ∀ dst src : Fin 3, ∀ k : Fin 12,
    s.cell (bufAddr dst.val (src.val * 12 + k.val)) = init.cell (bufAddr src.val (src.val * 12 + k.val))

/-- All 3 × 2 remote signal flags equal `SIGNAL_VALUE = 11`. -/
def K3Flags (s : DistState) : Prop :=
  ∀ dst src : Fin 3, dst ≠ src → s.cell (flagAddr dst.val src.val) = .of .nat 11

/-- Explicit bridge connecting `K3Result` on `int32` buffers to S7 `VeriTile.Dist.allGather`. -/
theorem k3_result_matches_s7_allGather (x : Fin 3 → Fin 12 → Int) (init s : DistState)
    (hin : ∀ r : Fin 3, ∀ k : Fin 12, init.cell (bufAddr r.val (r.val * 12 + k.val)) = .of .int (x r k))
    (hres : K3Result init s) :
    ∀ dst src : Fin 3, ∀ k : Fin 12,
      (s.cell (bufAddr dst.val (src.val * 12 + k.val))).readAs .int = some (x src k) ∧
      ((x src k : ℝ) = allGather (fun r (ik : Fin 1 × Fin 12) => (x r ik.2 : ℝ)) dst
        (finProdFinEquiv (src, (0 : Fin 1)), k)) := by
  intro dst src k
  refine ⟨by rw [hres dst src k, hin src k]; rfl, ?_⟩
  rw [allGather_apply]

/-- Exact characterization of every memory access recorded in `K3StateInv`. -/
private theorem k3_access_char {stScope waitScope waitSem : String} {sm wm : Dist.Mode}
    {init : DistState} {s : Config K3PC} (inv : K3StateInv stScope waitScope waitSem sm wm init s)
    {o : Occurrence} (ho : o ∈ s.history) {q : Addr} {ak : AccessKind} {m : Dist.Mode}
    (hacc : o.access q ak m) :
    ∃ r pid t : Fin 3, o.owner = k3Thread r.val pid.val t.val ∧ o.program? = some (k3Thread r.val pid.val t.val) ∧
      ((pid = r ∧ t ≠ r ∧ ak = .load ∧ m = wm ∧ q = flagAddr r.val t.val) ∨
       (pid ≠ r ∧ ak = .load ∧ m = .plain ∧ ∃ j : Fin 4, q = bufAddr r.val (r.val * 12 + (4 * t.val + j.val))) ∨
       (pid ≠ r ∧ ak = .store ∧ m = .plain ∧ ∃ j : Fin 4, q = bufAddr pid.val (r.val * 12 + (4 * t.val + j.val))) ∨
       (pid ≠ r ∧ t.val = 0 ∧ ak = .store ∧ m = sm ∧ q = flagAddr pid.val r.val)) := by
  have hsh := inv.histShape o ho
  cases o with
  | segment a rd wr =>
    rcases hsh with ⟨rfl, rfl, _⟩
    cases ak <;> cases m <;> simp [Occurrence.access] at hacc
  | delivered _ _ _ => exact False.elim hsh
  | issued a em =>
    rcases hsh with ⟨hact, r, pid, t, rfl⟩
    obtain ⟨k, _, hem, _⟩ := inv.threadOk r pid t
    have hmem : em ∈ agentEmissions (k3Thread r.val pid.val t.val) s.history := by
      simp only [agentEmissions, List.mem_filterMap]; exact ⟨_, ho, by simp⟩
    rw [hem] at hmem
    have hmem' := List.mem_of_mem_take hmem
    refine ⟨r, pid, t, hact, rfl, ?_⟩
    unfold k3Events at hmem'
    split_ifs at hmem' with hpr htr ht0
    · simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem'
      rcases hmem' with rfl | rfl <;> simp [Occurrence.access, SyncCut.half, SyncCut.phaseObject, Event.accesses, Bump.accesses] at hacc
    · simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem'
      rcases hmem' with rfl | rfl | rfl
      · simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
        rcases hacc with ⟨rfl, rfl, rfl⟩
        exact Or.inl ⟨hpr, htr, rfl, rfl, rfl⟩
      · simp [Occurrence.access, SyncCut.half, SyncCut.phaseObject, Event.accesses, Bump.accesses] at hacc
      · simp [Occurrence.access, SyncCut.half, SyncCut.phaseObject, Event.accesses] at hacc
    · simp only [List.cons_append, List.nil_append, List.mem_cons, List.not_mem_nil, or_false] at hmem'
      rcases hmem' with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
      all_goals try (simp [Occurrence.access, SyncCut.half, SyncCut.phaseObject, Event.accesses, Bump.accesses] at hacc; done)
      all_goals (simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc; rcases hacc with ⟨rfl, rfl, rfl⟩)
      · exact Or.inr (Or.inl ⟨hpr, rfl, rfl, 0, rfl⟩)
      · exact Or.inr (Or.inr (Or.inl ⟨hpr, rfl, rfl, 0, rfl⟩))
      · exact Or.inr (Or.inl ⟨hpr, rfl, rfl, 1, rfl⟩)
      · exact Or.inr (Or.inr (Or.inl ⟨hpr, rfl, rfl, 1, rfl⟩))
      · exact Or.inr (Or.inl ⟨hpr, rfl, rfl, 2, rfl⟩)
      · exact Or.inr (Or.inr (Or.inl ⟨hpr, rfl, rfl, 2, rfl⟩))
      · exact Or.inr (Or.inl ⟨hpr, rfl, rfl, 3, rfl⟩)
      · exact Or.inr (Or.inr (Or.inl ⟨hpr, rfl, rfl, 3, rfl⟩))
      · exact Or.inr (Or.inr (Or.inr ⟨hpr, ht0, rfl, rfl, rfl⟩))
    · simp only [List.cons_append, List.nil_append, List.mem_cons, List.not_mem_nil, or_false] at hmem'
      rcases hmem' with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
      all_goals try (simp [Occurrence.access, SyncCut.half, SyncCut.phaseObject, Event.accesses, Bump.accesses] at hacc; done)
      all_goals (simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc; rcases hacc with ⟨rfl, rfl, rfl⟩)
      · exact Or.inr (Or.inl ⟨hpr, rfl, rfl, 0, rfl⟩)
      · exact Or.inr (Or.inr (Or.inl ⟨hpr, rfl, rfl, 0, rfl⟩))
      · exact Or.inr (Or.inl ⟨hpr, rfl, rfl, 1, rfl⟩)
      · exact Or.inr (Or.inr (Or.inl ⟨hpr, rfl, rfl, 1, rfl⟩))
      · exact Or.inr (Or.inl ⟨hpr, rfl, rfl, 2, rfl⟩)
      · exact Or.inr (Or.inr (Or.inl ⟨hpr, rfl, rfl, 2, rfl⟩))
      · exact Or.inr (Or.inl ⟨hpr, rfl, rfl, 3, rfl⟩)
      · exact Or.inr (Or.inr (Or.inl ⟨hpr, rfl, rfl, 3, rfl⟩))

/-- **Repaired K3 is Data-Race-Free (`DRF`) across ALL schedules and ALL initial states.** -/
theorem k3_drf (w : CellWrites) (init : DistState) : DRF (k3Launch w) init := by
  intro cs f run
  have inv := k3StateInv_run (stScope := "sys") (waitScope := "sys") (waitSem := "acquire")
    (sm := .atomic .sys .release) (wm := .atomic .sys .acquire) w init
    k3Args_ofProgram (k3Start_repaired w) (Or.inl ⟨rfl, rfl⟩) (Or.inl ⟨rfl, rfl, rfl⟩) run
  rintro ⟨i, j, x, y, p, k1, k2, m1, m2, hij, hi, hj, hacc1, hacc2, hwr, hnatom, hnhb⟩
  obtain ⟨r1, p1, t1, ho1, hp1, hc1⟩ := k3_access_char inv (List.mem_of_getElem? hi) hacc1
  obtain ⟨r2, p2, t2, ho2, hp2, hc2⟩ := k3_access_char inv (List.mem_of_getElem? hj) hacc2
  rcases hc1 with ⟨_, _, rfl, rfl, rfl⟩ | ⟨hne1, rfl, rfl, j1, rfl⟩ | ⟨hne1, rfl, rfl, j1, rfl⟩ | ⟨hne1, ht1, rfl, rfl, rfl⟩ <;>
  rcases hc2 with ⟨_, _, rfl, rfl, heq⟩ | ⟨hne2, rfl, rfl, j2, heq⟩ | ⟨hne2, rfl, rfl, j2, heq⟩ | ⟨hne2, ht2, rfl, rfl, heq⟩
  all_goals try (simp [AccessKind.writes] at hwr; done)
  all_goals try (exact absurd heq (bufAddr_ne_flagAddr _ _ _ _))
  all_goals try (exact absurd heq.symm (bufAddr_ne_flagAddr _ _ _ _))
  all_goals try (apply hnatom; rw [ho1, ho2]; simp [Mode.AtomicFor, Scope.covers]; done)
  · rw [bufAddr_eq_iff] at heq; have hne2V : p2.val ≠ r2.val := fun h => hne2 (Fin.ext h); omega
  · rw [bufAddr_eq_iff] at heq; have hne1V : p1.val ≠ r1.val := fun h => hne1 (Fin.ext h); omega
  · rw [bufAddr_eq_iff] at heq
    have hsame : k3Thread r1.val p1.val t1.val = k3Thread r2.val p2.val t2.val := by
      rw [k3Thread_eq_iff]; omega
    rw [hsame] at hp1
    exact hnhb (hb_of_po hij hi hj hp1 hp2)

private theorem k3_accessible_buf (a : Agent) (r off : Nat) :
    AccessibleAt k3Symm a (bufAddr r off) :=
  ⟨trivial, by simp [k3Symm, bufAddr]⟩

private theorem k3_accessible_flag (a : Agent) (r off : Nat) :
    AccessibleAt k3Symm a (flagAddr r off) :=
  ⟨trivial, by simp [k3Symm, flagAddr]⟩

/-- **Repaired K3 is Fault-Free (`¬ Fault`) across all reachable prefixes from any `K3FreshFlags ∧ K3Inputs` state.** -/
theorem k3_no_fault (w : CellWrites) (init : DistState)
    (hfresh : K3FreshFlags init) (hin : K3Inputs init)
    {cs f} (run : Run (k3Launch w) ((k3Launch w).initial init) cs f) :
    ¬ Fault (k3Launch w) f := by
  have inv := k3StateInv_run (stScope := "sys") (waitScope := "sys") (waitSem := "acquire")
    (sm := .atomic .sys .release) (wm := .atomic .sys .acquire) w init
    k3Args_ofProgram (k3Start_repaired w) (Or.inl ⟨rfl, rfl⟩) (Or.inl ⟨rfl, rfl, rfl⟩) run
  have hnoInFlight : ∀ q, ¬ InFlight f.trace q := by
    intro q
    apply not_inFlight_of_no_initiate
    intro ae hmem tr' heqTr
    simp only [Machine.trace, List.mem_filterMap] at hmem
    obtain ⟨o, ho, hev⟩ := hmem
    have hs := inv.histShape o ho
    cases o with
    | segment _ _ _ => simp [Occurrence.event?] at hev
    | delivered _ _ _ => exact False.elim hs
    | issued a em =>
      rcases hs with ⟨_, r, pid, tx, rfl⟩
      obtain ⟨k, _, hem, _⟩ := inv.threadOk r pid tx
      have hme : em ∈ agentEmissions (k3Thread r.val pid.val tx.val) f.history := by
        simp only [agentEmissions, List.mem_filterMap]; exact ⟨_, ho, by simp⟩
      rw [hem] at hme
      have hme' := List.mem_of_mem_take hme
      simp only [Occurrence.event?, Option.some.injEq] at hev
      rw [← hev] at heqTr
      unfold k3Events at hme'
      split_ifs at hme' <;>
        (simp only [List.cons_append, List.nil_append, List.mem_cons,
          List.not_mem_nil, or_false] at hme';
         rcases hme' with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
         simp [SyncCut.half] at heqTr)
  have hnoPF : ∀ x, ¬ PendingFence f.toMachine x := by
    rintro x (⟨old, ho, _⟩ | ⟨_, old, ho, _⟩) <;> rw [inv.noPending] at ho <;> cases ho
  rintro (⟨a, cursor, hat, hnostep, hbad⟩ | ⟨o, ho, _⟩)
  · have hex : ∃ r pid t : Fin 3, a = k3Thread r.val pid.val t.val := by
      by_contra h'; push Not at h'; rw [inv.nonThreadNone a h'] at hat; cases hat
    obtain ⟨r, pid, t, rfl⟩ := hex
    obtain ⟨k, _, _, hcur⟩ := inv.threadOk r pid t
    have hsegStep : ∀ (cur : Cursor) (hs : _)
        (hpc : cursor = .ready (K3PC.mk (k3Thread r.val pid.val t.val) (.ok cur) hs))
        (hrun :
          let ctx := (k3Args r.val pid.val t.val).worker
          ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok cur)).reads f.mem = ∅ ∧
          ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok cur)).writes f.mem = ∅ ∧
          ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok cur)).run f.mem = some f.mem),
        False := by
      intro cur hs hpc hrun
      subst hpc
      have hprog := k3RawLaunch_program_of k3Spec k3Args_ofProgram w r pid t
      have hag : (((k3Launch w).program (k3Thread r.val pid.val t.val)).segment
          (K3PC.mk (k3Thread r.val pid.val t.val) (.ok cur) hs)).agent = k3Thread r.val pid.val t.val := by
        simp only [k3Launch, k3LaunchOf, k3ScopeProg, ↓reduceIte, hprog]
        show (k3Args r.val pid.val t.val).worker.agent = k3Thread r.val pid.val t.val
        rw [ScaleArgs.worker_agent]; exact k3Args_threadAgent r.val pid.val t
      have hrd : (((k3Launch w).program (k3Thread r.val pid.val t.val)).segment
          (K3PC.mk (k3Thread r.val pid.val t.val) (.ok cur) hs)).reads f.mem = ∅ := by
        simp only [k3Launch, k3LaunchOf, k3ScopeProg, ↓reduceIte, hprog]; exact hrun.1
      have hwr : (((k3Launch w).program (k3Thread r.val pid.val t.val)).segment
          (K3PC.mk (k3Thread r.val pid.val t.val) (.ok cur) hs)).writes f.mem = ∅ := by
        simp only [k3Launch, k3LaunchOf, k3ScopeProg, ↓reduceIte, hprog]; exact hrun.2.1
      have hok : (((k3Launch w).program (k3Thread r.val pid.val t.val)).segment
          (K3PC.mk (k3Thread r.val pid.val t.val) (.ok cur) hs)).run f.mem = some f.mem := by
        simp only [k3Launch, k3LaunchOf, k3ScopeProg, ↓reduceIte, hprog]; exact hrun.2.2
      exact hnostep ⟨_, step.segment hat rfl hag (fun q hq => by simp [hrd, hwr] at hq) hok⟩
    have hfireOrBlock : ∀ (em : Emission) (kf : List (Option MemCell) → K3PC)
        (hpc : cursor = .waiting em [] kf)
        (hact : em.actor = k3Thread r.val pid.val t.val)
        (hacc : em.event.AccessibleBy k3Symm (k3Thread r.val pid.val t.val))
        (hstep : (∃ m' p' v, Fire (k3Launch w) f.toMachine em m' p' v) ∨
          (∃ c cmp n mo actual, em.data = .noValue ∧ em.event = .wait c cmp n mo ∧
            f.toMachine.count? (k3Launch w).initialCount c = some actual ∧ ¬ cmp.holds actual n)),
        False := by
      intro em kf hpc hact hacc hstep
      subst hpc
      rcases hstep with ⟨m', p', v, hf⟩ | ⟨c, cmp, n, mo, actual, hd, hev, hrd, hdis⟩
      · exact hnostep ⟨_, step.fire hat
          (fun x hx => by simp at hx; subst hx; rw [hact]; simp [Agent.within, k3Thread])
          (.cons (by rw [hact]; exact hacc) (fun _ q _ _ => hnoInFlight q) (hnoPF em) hf (.nil _))⟩
      · apply hbad
        refine ⟨fun x hx => by simp at hx; subst hx; rw [hact]; simp [Agent.within, k3Thread],
          [], em, [], f.toMachine, [], rfl, .nil _, by rw [hact]; exact hacc,
          fun _ q _ _ => hnoInFlight q, Or.inr ⟨c, cmp, n, mo, actual, hd, hev, hrd, hdis⟩⟩
    have hsyncWait : ∀ (kf : List (Option MemCell) → K3PC),
        cursor = .waiting ⟨k3Thread r.val pid.val t.val, SyncCut.half ⟨r.val, [pid.val]⟩ 3 1, .noValue⟩ [] kf → False := by
      intro kf hpc
      apply hfireOrBlock _ kf hpc rfl (by simp [SyncCut.half, SyncCut.phaseObject, Event.AccessibleBy, Event.accesses])
      by_cases hge : 3 ≤ Counter.value (k3Launch w).initialCount f.trace (k3PhaseObj r.val pid.val)
      · exact Or.inl ⟨_, _, _, Fire.wait _ (k3PhaseObj r.val pid.val) .ge 3 (.atomic .cta .acquire) _ rfl hge⟩
      · exact Or.inr ⟨k3PhaseObj r.val pid.val, .ge, 3, .atomic .cta .acquire, _, rfl, rfl, rfl, hge⟩
    have hsyncArr : ∀ (kf : List (Option MemCell) → K3PC),
        cursor = .waiting ⟨k3Thread r.val pid.val t.val, SyncCut.half ⟨r.val, [pid.val]⟩ 3 0, .noValue⟩ [] kf → False := by
      intro kf hpc
      apply hfireOrBlock _ kf hpc rfl (by simp [SyncCut.half, SyncCut.phaseObject, Event.AccessibleBy, Event.accesses, Bump.accesses])
      exact Or.inl ⟨_, _, _, Fire.bump _ _ (Counter.value (k3Launch w).initialCount f.trace (k3PhaseObj r.val pid.val)) (fun _ => rfl)⟩
    have hflagWait : ∀ (hpr : pid = r) (hne : t ≠ r) (kf : List (Option MemCell) → K3PC),
        cursor = .waiting ⟨k3Thread r.val r.val t.val, .wait (.word (flagAddr r.val t.val)) .eq 11 (.atomic .sys .acquire), .noValue⟩ [] kf → False := by
      intro hpr hne kf hpc
      rcases hpr.symm with rfl
      apply hfireOrBlock _ kf hpc rfl (by
        intro _ q _ hq; simp [Event.accesses] at hq; rcases hq with ⟨-, rfl, -⟩; exact k3_accessible_flag _ _ _)
      have hfl := inv.memFlag t r hne
      split_ifs at hfl with h10
      · exact Or.inl ⟨_, _, _, Fire.wait _ (.word (flagAddr r.val t.val)) .eq 11 (.atomic .sys .acquire) 11
          (by simp [Machine.count?, hfl]) rfl⟩
      · have hz := hfresh r t hne.symm
        rw [hz] at hfl
        exact Or.inr ⟨.word (flagAddr r.val t.val), .eq, 11, .atomic .sys .acquire, 0, rfl, rfl,
          by simp [Machine.count?, hfl], by simp [Cmp.holds]⟩
    unfold K3ThreadCursor at hcur
    by_cases hpr : pid = r
    · rcases hpr.symm with rfl
      by_cases htr : t = r
      · rcases htr.symm with rfl
        simp only [↓reduceIte] at hcur
        have hk : k = 0 ∨ k = 1 ∨ k = 2 ∨ 3 ≤ k := by omega
        rcases hk with rfl | rfl | rfl | hge
        · rcases hcur with ⟨hs, h⟩ | ⟨kf, h, _⟩
          · rw [hat] at h; cases h; have h1 := k3_stage_init_waiter_self "sys" "sys" "acquire" r f.mem
            exact hsegStep _ hs rfl ⟨h1.1, h1.2.1, h1.2.2.1⟩
          · rw [hat] at h; cases h; exact hsyncArr kf rfl
        · rcases hcur with ⟨hs, h⟩ | ⟨kf, h, _⟩
          · rw [hat] at h; cases h; have h1 := k3_stage_wait_sync_wait r r r f.mem
            exact hsegStep _ hs rfl ⟨h1.1, h1.2.1, h1.2.2.1⟩
          · rw [hat] at h; cases h; exact hsyncWait kf rfl
        · rcases hcur with ⟨hs, h⟩ | h
          · rw [hat] at h; cases h; have h1 := k3_stage_done r r r f.mem
            exact hsegStep _ hs rfl ⟨h1.1, h1.2.1, h1.2.2.1⟩
          · rw [hat] at h; cases h
        · rcases Nat.exists_eq_add_of_le' hge with ⟨m, rfl⟩; exact False.elim hcur
      · simp only [↓reduceIte, htr] at hcur
        have hk : k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 ∨ 4 ≤ k := by omega
        rcases hk with rfl | rfl | rfl | rfl | hge
        · rcases hcur with ⟨hs, h⟩ | ⟨kf, h, _⟩
          · rw [hat] at h; cases h
            have h1 := k3_stage_init_waiter_active "sys" "sys" "acquire" (.atomic .sys .acquire) (Or.inl ⟨rfl, rfl, rfl⟩) r t htr f.mem
            exact hsegStep _ hs rfl ⟨h1.1, h1.2.1, h1.2.2.1⟩
          · rw [hat] at h; cases h; exact hflagWait rfl htr kf rfl
        · rcases hcur with ⟨hs, h⟩ | ⟨kf, h, _⟩
          · rw [hat] at h; cases h; have h1 := k3_stage_wait_sync_arr r r t f.mem
            exact hsegStep _ hs rfl ⟨h1.1, h1.2.1, h1.2.2.1⟩
          · rw [hat] at h; cases h; exact hsyncArr kf rfl
        · rcases hcur with ⟨hs, h⟩ | ⟨kf, h, _⟩
          · rw [hat] at h; cases h; have h1 := k3_stage_wait_sync_wait r r t f.mem
            exact hsegStep _ hs rfl ⟨h1.1, h1.2.1, h1.2.2.1⟩
          · rw [hat] at h; cases h; exact hsyncWait kf rfl
        · rcases hcur with ⟨hs, h⟩ | h
          · rw [hat] at h; cases h; have h1 := k3_stage_done r r t f.mem
            exact hsegStep _ hs rfl ⟨h1.1, h1.2.1, h1.2.2.1⟩
          · rw [hat] at h; cases h
        · rcases Nat.exists_eq_add_of_le' hge with ⟨m, rfl⟩; exact False.elim hcur
    · simp only [hpr, ↓reduceIte] at hcur
      have hloadStep : ∀ (j : Fin 4) (kf : List (Option MemCell) → K3PC),
          cursor = .waiting ⟨k3Thread r.val pid.val t.val, .access .load (bufAddr r.val (r.val * 12 + (4 * t.val + j.val))) .plain, .noValue⟩ [] kf → False := by
        intro j kf hpc
        apply hfireOrBlock _ kf hpc rfl (by
          intro _ q _ hq; simp [Event.accesses] at hq; rcases hq with ⟨-, rfl, -⟩; exact k3_accessible_buf _ _ _)
        exact Or.inl ⟨_, _, _, Fire.load _ _ _⟩
      have hstCase : ∀ (j : Fin 4) (nextC : Cursor),
          ((∃ v, PutCut.toScalar (init.cell (bufAddr r.val (r.val * 12 + (4 * t.val + j.val)))) = some v ∧
            (isReadyCur (k3Thread r.val pid.val t.val) (k3PutCur "sys" r.val pid.val t.val (2 * j.val + 1) (some v)) (f.pc (k3Thread r.val pid.val t.val)) ∨
             isWaitingConst (k3Thread r.val pid.val t.val)
               ⟨k3Thread r.val pid.val t.val, .access .store (bufAddr pid.val (r.val * 12 + (4 * t.val + j.val))) .plain,
                .store (init.cell (bufAddr r.val (r.val * 12 + (4 * t.val + j.val))))⟩
               nextC (f.pc (k3Thread r.val pid.val t.val)))) ∨
           (PutCut.toScalar (init.cell (bufAddr r.val (r.val * 12 + (4 * t.val + j.val)))) = none ∧
            isReadyErr (k3Thread r.val pid.val t.val) (f.pc (k3Thread r.val pid.val t.val)))) → False := by
        intro j nextC hst
        rcases hst with ⟨v, hv, ⟨hs, h⟩ | ⟨kf, h, _⟩⟩ | ⟨hnone, _⟩
        · rw [hat] at h; cases h
          have h1 := k3_stage_put_store "sys" r pid t hpr j v _ (PutCut.ofScalar_toScalar hv) f.mem
          exact hsegStep _ hs rfl ⟨h1.1, h1.2.1, h1.2.2.1⟩
        · rw [hat] at h; cases h
          apply hfireOrBlock _ kf rfl rfl (by
            intro _ q _ hq; simp [Event.accesses] at hq; rcases hq with ⟨-, rfl, -⟩; exact k3_accessible_buf _ _ _)
          exact Or.inl ⟨_, _, _, Fire.store _ _ _ _⟩
        · have hok := hin r ⟨4 * t.val + j.val, by omega⟩
          rw [hnone] at hok; simp at hok
      have hk : k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4 ∨ k = 5 ∨ k = 6 ∨ k = 7 ∨ k = 8 ∨ k = 9 ∨ k = 10 ∨ k = 11 ∨ 12 ≤ k := by omega
      rcases hk with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
      · rcases hcur with ⟨hs, h⟩ | ⟨kf, h, _⟩
        · rw [hat] at h; cases h; have h1 := k3_stage_init_sender "sys" "sys" "acquire" r pid t hpr f.mem
          exact hsegStep _ hs rfl ⟨h1.1, h1.2.1, h1.2.2.1⟩
        · rw [hat] at h; cases h; exact hloadStep 0 kf rfl
      · exact hstCase 0 _ hcur
      · rcases hcur with ⟨hs, h⟩ | ⟨kf, h, _⟩
        · rw [hat] at h; cases h; have h1 := k3_stage_put_load "sys" r pid t hpr 1 f.mem
          exact hsegStep _ hs rfl ⟨h1.1, h1.2.1, h1.2.2.1⟩
        · rw [hat] at h; cases h; exact hloadStep 1 kf rfl
      · exact hstCase 1 _ hcur
      · rcases hcur with ⟨hs, h⟩ | ⟨kf, h, _⟩
        · rw [hat] at h; cases h; have h1 := k3_stage_put_load "sys" r pid t hpr 2 f.mem
          exact hsegStep _ hs rfl ⟨h1.1, h1.2.1, h1.2.2.1⟩
        · rw [hat] at h; cases h; exact hloadStep 2 kf rfl
      · exact hstCase 2 _ hcur
      · rcases hcur with ⟨hs, h⟩ | ⟨kf, h, _⟩
        · rw [hat] at h; cases h; have h1 := k3_stage_put_load "sys" r pid t hpr 3 f.mem
          exact hsegStep _ hs rfl ⟨h1.1, h1.2.1, h1.2.2.1⟩
        · rw [hat] at h; cases h; exact hloadStep 3 kf rfl
      · exact hstCase 3 _ hcur
      · rcases hcur with ⟨hs, h⟩ | ⟨kf, h, _⟩
        · rw [hat] at h; cases h; have h1 := k3_stage_send_sync_arr "sys" r pid t f.mem
          exact hsegStep _ hs rfl ⟨h1.1, h1.2.1, h1.2.2.1⟩
        · rw [hat] at h; cases h; exact hsyncArr kf rfl
      · rcases hcur with ⟨hs, h⟩ | ⟨kf, h, _⟩
        · rw [hat] at h; cases h; have h1 := k3_stage_send_sync_wait "sys" r pid t f.mem
          exact hsegStep _ hs rfl ⟨h1.1, h1.2.1, h1.2.2.1⟩
        · rw [hat] at h; cases h; exact hsyncWait kf rfl
      · by_cases ht0 : t.val = 0
        · simp only [ht0, ↓reduceIte] at hcur
          have htEq : t = 0 := Fin.ext ht0; subst htEq
          simp only [Fin.val_zero] at hat hcur ⊢
          rcases hcur with ⟨hs, h⟩ | ⟨kf, h, _⟩
          · rw [hat] at h; cases h
            have h1 := k3_stage_after_sync_t0 "sys" (.atomic .sys .release) (Or.inl ⟨rfl, rfl⟩) r pid f.mem
            exact hsegStep _ hs rfl ⟨h1.1, h1.2.1, h1.2.2.1⟩
          · rw [hat] at h; cases h
            apply hfireOrBlock _ kf rfl rfl (by
              intro _ q _ hq; simp [Event.accesses] at hq; rcases hq with ⟨-, rfl, -⟩; exact k3_accessible_flag _ _ _)
            exact Or.inl ⟨_, _, _, Fire.store _ _ _ _⟩
        · simp only [ht0, ↓reduceIte] at hcur
          rcases hcur with ⟨hs, h⟩ | h
          · rw [hat] at h; cases h; have h1 := k3_stage_after_sync_tnz "sys" r pid t ht0 f.mem
            exact hsegStep _ hs rfl ⟨h1.1, h1.2.1, h1.2.2.1⟩
          · rw [hat] at h; cases h
      · by_cases ht0 : t.val = 0
        · simp only [ht0, ↓reduceIte] at hcur
          have htEq : t = 0 := Fin.ext ht0; subst htEq
          simp only [Fin.val_zero] at hat hcur ⊢
          rcases hcur with ⟨hs, h⟩ | h
          · rw [hat] at h; cases h; have h1 := k3_stage_done r pid 0 f.mem
            exact hsegStep _ hs rfl ⟨h1.1, h1.2.1, h1.2.2.1⟩
          · rw [hat] at h; cases h
        · simp only [ht0, ↓reduceIte] at hcur
      · rcases Nat.exists_eq_add_of_le' hge with ⟨m, rfl⟩; exact False.elim hcur
  · rw [inv.noPending] at ho; cases ho

/-- On any run where `f.history[j]? = some (.issued a em)` and `em.event = .wait c cmp n mo`,
the wait condition `cmp.holds actual n` held at prefix `f.history.take j`. -/
private theorem run_wait_enabled_at {l : Launch K3PC} {init : DistState} {cs f}
    (run : Run l (l.initial init) cs f) {j : Nat} {a : Agent} {c : Counter} {cmp : Cmp} {n : Nat} {mo : Dist.Mode}
    (hj : f.history[j]? = some (.issued a ⟨a, .wait c cmp n mo, .noValue⟩)) :
    ∃ actual, (Machine.mk init (f.history.take j) []).count? l.initialCount c = some actual ∧
      cmp.holds actual n ∨
    ∃ m_pre : DistState, (Machine.mk m_pre (f.history.take j) []).count? l.initialCount c = some actual ∧
      cmp.holds actual n := by
  -- Even simpler: prove directly for `c = .phase ..` (which depends only on `history.take j`) and `.word p` via `K3StateInv`!
  suffices ∀ {s : Config K3PC}, (∀ j' < s.history.length, ∀ a c cmp n mo,
        s.history[j']? = some (.issued a ⟨a, .wait c cmp n mo, .noValue⟩) →
        ∃ m_pre actual, (Machine.mk m_pre (s.history.take j') []).count? l.initialCount c = some actual ∧ cmp.holds actual n) →
      ∀ {cs f}, Run l s cs f →
      ∀ j' < f.history.length, ∀ a c cmp n mo,
        f.history[j']? = some (.issued a ⟨a, .wait c cmp n mo, .noValue⟩) →
        ∃ m_pre actual, (Machine.mk m_pre (f.history.take j') []).count? l.initialCount c = some actual ∧ cmp.holds actual n by
    have hlt := (List.getElem?_eq_some_iff.mp hj).1
    obtain ⟨m_pre, actual, h1, h2⟩ := this (fun j' hlt' => by simp [Launch.initial] at hlt') run j hlt a c cmp n mo hj
    exact ⟨actual, Or.inr ⟨m_pre, h1, h2⟩⟩
  intro s hs cs f r
  induction r with
  | nil => exact hs
  | @cons s t u ch rest st _ ih =>
    apply ih
    intro j' hlt' a' c' cmp' n' mo' hj'
    cases ch with
    | delivery _ =>
      cases st with
      | deliver =>
        by_cases hltS : j' < s.history.length
        · rw [List.getElem?_append_left hltS] at hj'
          rw [List.take_append_of_le_length (Nat.le_of_lt hltS)]
          exact hs j' hltS a' c' cmp' n' mo' hj'
        · simp only [List.length_append, List.length_singleton] at hlt'
          have hjeq : j' = s.history.length := by omega
          subst hjeq
          rw [List.getElem?_append_right (Nat.le_refl _)] at hj'
          simp at hj'
    | agent b =>
      cases st with
      | segment =>
        by_cases hltS : j' < s.history.length
        · rw [List.getElem?_append_left hltS] at hj'
          rw [List.take_append_of_le_length (Nat.le_of_lt hltS)]
          exact hs j' hltS a' c' cmp' n' mo' hj'
        · simp only [List.length_append, List.length_singleton] at hlt'
          have hjeq : j' = s.history.length := by omega
          subst hjeq
          rw [List.getElem?_append_right (Nat.le_refl _)] at hj'
          simp at hj'
      | fire _ _ events =>
        have aux : ∀ {m final : Machine} {es : List Emission} {vs},
            FireGroup l b m es final vs →
            (∀ j' < m.history.length, ∀ a c cmp n mo,
              m.history[j']? = some (.issued a ⟨a, .wait c cmp n mo, .noValue⟩) →
              ∃ m_pre actual, (Machine.mk m_pre (m.history.take j') []).count? l.initialCount c = some actual ∧ cmp.holds actual n) →
            ∀ j' < final.history.length, ∀ a c cmp n mo,
              final.history[j']? = some (.issued a ⟨a, .wait c cmp n mo, .noValue⟩) →
              ∃ m_pre actual, (Machine.mk m_pre (final.history.take j') []).count? l.initialCount c = some actual ∧ cmp.holds actual n := by
          intro m final es vs fg
          induction fg with
          | nil => exact id
          | @cons sm x mem' pend' v xs fin' vs' _ _ _ hf rest' ihg =>
            intro hsm
            apply ihg
            intro j' hlt' a' c' cmp' n' mo' hj'
            by_cases hltM : j' < sm.history.length
            · rw [List.getElem?_append_left hltM] at hj'
              rw [List.take_append_of_le_length (Nat.le_of_lt hltM)]
              exact hsm j' hltM a' c' cmp' n' mo' hj'
            · simp only [List.length_append, List.length_singleton] at hlt'
              have hjeq : j' = sm.history.length := by omega
              subst hjeq
              rw [List.getElem?_append_right (Nat.le_refl _)] at hj'
              simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq, Occurrence.issued.injEq] at hj'
              rcases hj' with ⟨rfl, rfl⟩
              rw [List.take_append_of_le_length (Nat.le_refl _), List.take_length]
              cases hf with
              | wait _ _ _ _ _ old hread hena =>
                exact ⟨sm.mem, old, hread, hena⟩
        exact aux events hs j' hlt' a' c' cmp' n' mo' hj'

/-- On any run from `K3FreshFlags init`, if waiter `(dst, dst, src)` issued its `wait_eq` on
`flagAddr dst src == 11` at index `jW`, then sender `(src, dst, 0)` ALREADY issued its release
store on `flagAddr dst src = 11` at some index `iRel < jW`! -/
private theorem k3_wait_implies_earlier_release (w : CellWrites) (init : DistState)
    (hfresh : K3FreshFlags init) {cs f}
    (run : Run (k3Launch w) ((k3Launch w).initial init) cs f)
    {src dst : Fin 3} (hne : src ≠ dst) {jW : Nat}
    (hjW : f.history[jW]? = some (.issued (k3Thread dst.val dst.val src.val)
      ⟨k3Thread dst.val dst.val src.val, .wait (.word (flagAddr dst.val src.val)) .eq 11 (.atomic .sys .acquire), .noValue⟩)) :
    ∃ iRel, iRel < jW ∧
      f.history[iRel]? = some (.issued (k3Thread src.val dst.val 0)
        ⟨k3Thread src.val dst.val 0, .access .store (flagAddr dst.val src.val) (.atomic .sys .release), .store (.of .nat 11)⟩) := by
  -- Prove by induction on `run` that whenever `wait` fires, `agentEmissions (src, dst, 0)` already has length > 10!
  suffices ∀ {s : Config K3PC},
      K3StateInv "sys" "sys" "acquire" (.atomic .sys .release) (.atomic .sys .acquire) init s →
      (∀ j' < s.history.length,
        s.history[j']? = some (.issued (k3Thread dst.val dst.val src.val)
          ⟨k3Thread dst.val dst.val src.val, .wait (.word (flagAddr dst.val src.val)) .eq 11 (.atomic .sys .acquire), .noValue⟩) →
        ∃ iRel, iRel < j' ∧
          s.history[iRel]? = some (.issued (k3Thread src.val dst.val 0)
            ⟨k3Thread src.val dst.val 0, .access .store (flagAddr dst.val src.val) (.atomic .sys .release), .store (.of .nat 11)⟩)) →
      ∀ {cs f}, Run (k3Launch w) s cs f →
      ∀ j' < f.history.length,
        f.history[j']? = some (.issued (k3Thread dst.val dst.val src.val)
          ⟨k3Thread dst.val dst.val src.val, .wait (.word (flagAddr dst.val src.val)) .eq 11 (.atomic .sys .acquire), .noValue⟩) →
        ∃ iRel, iRel < j' ∧
          f.history[iRel]? = some (.issued (k3Thread src.val dst.val 0)
            ⟨k3Thread src.val dst.val 0, .access .store (flagAddr dst.val src.val) (.atomic .sys .release), .store (.of .nat 11)⟩) by
    exact this (k3StateInv_initial w init k3Args_ofProgram (k3Start_repaired w))
      (fun j' hlt' => by simp [Launch.initial] at hlt') run jW (List.getElem?_eq_some_iff.mp hjW).1 hjW
  intro s hs hprev cs f r
  induction r with
  | nil => exact hprev
  | @cons s t u ch rest st _ ih =>
    have htInv := k3StateInv_step w init k3Args_ofProgram (Or.inl ⟨rfl, rfl⟩) (Or.inl ⟨rfl, rfl, rfl⟩) hs st
    apply ih htInv
    intro j' hlt' hj'
    cases st with
    | @deliver pre _ _ _ _ out => rw [hs.noPending] at out; cases pre <;> simp at out
    | segment =>
      by_cases hltS : j' < s.history.length
      · rw [List.getElem?_append_left hltS] at hj'
        obtain ⟨iRel, hltI, hiRel⟩ := hprev j' hltS hj'
        exact ⟨iRel, hltI, by rw [List.getElem?_append_left (Nat.lt_trans hltI hltS)]; exact hiRel⟩
      · simp only [List.length_append, List.length_singleton] at hlt'
        have hjeq : j' = s.history.length := by omega
        subst hjeq; rw [List.getElem?_append_right (Nat.le_refl _)] at hj'; simp at hj'
    | @fire a h tl kf fin vals atPC _ events =>
      have hsing : tl = [] := by
        obtain ⟨r', pid', t', rfl⟩ : ∃ r' pid' t' : Fin 3, a = k3Thread r'.val pid'.val t'.val := by
          by_contra hc; push Not at hc; rw [hs.nonThreadNone a hc] at atPC; cases atPC
        obtain ⟨k, _, _, hcur⟩ := hs.threadOk r' pid' t'
        unfold K3ThreadCursor at hcur
        have hk : k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4 ∨ k = 5 ∨ k = 6 ∨ k = 7 ∨ k = 8 ∨ k = 9 ∨ k = 10 ∨ k = 11 ∨ 12 ≤ k := by omega
        by_cases h1 : pid' = r'
        · subst pid'
          by_cases h2 : t' = r'
          · subst t'
            simp only [↓reduceIte] at hcur
            rcases hk with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
            all_goals try (rcases Nat.exists_eq_add_of_le' hge with ⟨m, rfl⟩; exact False.elim hcur)
            all_goals try exact False.elim hcur
            all_goals try (rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [atPC] at hc; cases hc; try rfl))
            rcases hcur with ⟨_, hc⟩ | hc <;> (rw [atPC] at hc; cases hc)
          · simp only [↓reduceIte, h2] at hcur
            rcases hk with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
            all_goals try (rcases Nat.exists_eq_add_of_le' hge with ⟨m, rfl⟩; exact False.elim hcur)
            all_goals try exact False.elim hcur
            all_goals try (rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [atPC] at hc; cases hc; try rfl))
            rcases hcur with ⟨_, hc⟩ | hc <;> (rw [atPC] at hc; cases hc)
        · simp only [h1, ↓reduceIte] at hcur
          rcases hk with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
          all_goals try (rcases Nat.exists_eq_add_of_le' hge with ⟨m, rfl⟩; exact False.elim hcur)
          all_goals try (rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [atPC] at hc; cases hc; try rfl))
          all_goals try (rcases hcur with ⟨_, _, ⟨_, hc⟩ | ⟨_, hc, _⟩⟩ | ⟨_, _, _, hc⟩ <;> (rw [atPC] at hc; cases hc; try rfl))
          · by_cases ht0 : t'.val = 0
            · have htEq : t' = 0 := Fin.ext ht0; subst htEq
              simp only [Fin.val_zero] at atPC; simp only [Fin.val_zero, ↓reduceIte] at hcur
              rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [atPC] at hc; cases hc; try rfl)
            · simp only [ht0, ↓reduceIte] at hcur
              rcases hcur with ⟨_, hc⟩ | hc <;> (rw [atPC] at hc; cases hc)
          · by_cases ht0 : t'.val = 0
            · have htEq : t' = 0 := Fin.ext ht0; subst htEq
              simp only [Fin.val_zero] at atPC; simp only [Fin.val_zero, ↓reduceIte] at hcur
              rcases hcur with ⟨_, hc⟩ | hc <;> (rw [atPC] at hc; cases hc)
            · simp only [ht0, ↓reduceIte] at hcur
      subst hsing
      cases events with
      | cons _ _ _ hf rest' =>
        cases rest' with
        | nil =>
          by_cases hltS : j' < s.history.length
          · rw [List.getElem?_append_left hltS] at hj'
            obtain ⟨iRel, hltI, hiRel⟩ := hprev j' hltS hj'
            exact ⟨iRel, hltI, by rw [List.getElem?_append_left (Nat.lt_trans hltI hltS)]; exact hiRel⟩
          · simp only [List.length_append, List.length_singleton] at hlt'
            have hjeq : j' = s.history.length := by omega
            subst hjeq
            rw [List.getElem?_append_right (Nat.le_refl _)] at hj'
            simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq, Occurrence.issued.injEq] at hj'
            rcases hj' with ⟨rfl, rfl⟩
            cases hf with
            | wait _ _ _ _ _ old hread hena =>
              have hfl := hs.memFlag src dst hne
              simp only [Machine.count?, Cmp.holds] at hread hena
              subst hena
              by_cases h10 : 10 < (agentEmissions (k3Thread src.val dst.val 0) s.history).length
              · obtain ⟨k, hkle, hem, _⟩ := hs.threadOk src dst 0
                simp only [Fin.val_zero] at hem
                have hget10 : (agentEmissions (k3Thread src.val dst.val 0) s.history)[10]? =
                    some ⟨k3Thread src.val dst.val 0, .access .store (flagAddr dst.val src.val) (.atomic .sys .release), .store (.of .nat 11)⟩ := by
                  rw [hem, List.getElem?_take_of_lt (by rw [hem, List.length_take, Nat.min_eq_left hkle] at h10; exact h10)]
                  unfold k3Events; rw [if_neg hne.symm]; rfl
                obtain ⟨iRel, hiRel, _⟩ := agentEmissions_getElem?_exists_index hget10
                have hiLt : iRel < s.history.length := (List.getElem?_eq_some_iff.mp hiRel).1
                exact ⟨iRel, hiLt, by rw [List.getElem?_append_left hiLt]; exact hiRel⟩
              · rw [if_neg h10, hfresh dst src hne.symm] at hfl
                rw [hfl] at hread; simp [MemCell.readAs, MemCell.of] at hread

/-- **Cross-rank delivery-to-wait `HB` ordering (zero `CountingEdge`s, real CTA `RoundEdge` + CUDA `ReadsFrom` + `SyncEdge`):**
On every completed schedule of K3 from `K3FreshFlags init ∧ K3Inputs init`, for every `src ≠ dst`,
every thread `t : Fin 3`, and every element `j : Fin 4` in thread `t`'s 16-byte chunk, sender thread
`(src, dst, t)`'s payload store to `bufAddr dst (src * 12 + (4 * t + j))` happens-before (`HB`)
waiter thread `(dst, dst, src)`'s acquire wait on `flagAddr dst src` via:
1. PO: payload store → sender thread `t`'s CTA barrier arrival;
2. `RoundEdge`: sender thread `t`'s CTA barrier arrival → sender thread `0`'s CTA barrier return;
3. PO: sender thread `0`'s CTA barrier return → sender thread `0`'s `sys.release` store to `flagAddr dst src`;
4. `ReadsFrom` + `SyncEdge.hb_of_readsFrom`: sender thread `0`'s `sys.release` → waiter `(dst, dst, src)`'s `sys.acquire`! -/
theorem k3_hb_delivery_before_wait (w : CellWrites) (init : DistState)
    (hfresh : K3FreshFlags init)
    {cs f} (run : Run (k3Launch w) ((k3Launch w).initial init) cs f) (done : Complete f)
    (src dst : Fin 3) (hne : src ≠ dst) (t : Fin 3) (j : Fin 4) :
    ∃ iSt jW,
      f.history[iSt]? = some (.issued (k3Thread src.val dst.val t.val)
        ⟨k3Thread src.val dst.val t.val,
         .access .store (bufAddr dst.val (src.val * 12 + (4 * t.val + j.val))) .plain,
         .store (init.cell (bufAddr src.val (src.val * 12 + (4 * t.val + j.val))))⟩) ∧
      f.history[jW]? = some (.issued (k3Thread dst.val dst.val src.val)
        ⟨k3Thread dst.val dst.val src.val,
         .wait (.word (flagAddr dst.val src.val)) .eq 11 (.atomic .sys .acquire), .noValue⟩) ∧
      HB (k3Launch w) f.history (bufAddr dst.val (src.val * 12 + (4 * t.val + j.val))) iSt jW := by
  have inv := k3StateInv_run (stScope := "sys") (waitScope := "sys") (waitSem := "acquire")
    (sm := .atomic .sys .release) (wm := .atomic .sys .acquire) w init
    k3Args_ofProgram (k3Start_repaired w) (Or.inl ⟨rfl, rfl⟩) (Or.inl ⟨rfl, rfl, rfl⟩) run
  -- 1. Waiter `(dst, dst, src)` completed (`pc = none`), so it issued its `wait_eq` at pos 0 → index `jW`.
  obtain ⟨kW, hkWle, hemW, hcurW⟩ := inv.threadOk dst dst src
  have hpcW : f.pc (k3Thread dst.val dst.val src.val) = none := done.1 _
  have hkW3 : kW = 3 := by
    unfold K3ThreadCursor at hcurW
    simp only [↓reduceIte, hne, hpcW] at hcurW
    have hk : kW = 0 ∨ kW = 1 ∨ kW = 2 ∨ kW = 3 ∨ 4 ≤ kW := by omega
    rcases hk with rfl | rfl | rfl | rfl | hge
    · rcases hcurW with ⟨_, h⟩ | ⟨_, h, _⟩ <;> cases h
    · rcases hcurW with ⟨_, h⟩ | ⟨_, h, _⟩ <;> cases h
    · rcases hcurW with ⟨_, h⟩ | ⟨_, h, _⟩ <;> cases h
    · rfl
    · rcases Nat.exists_eq_add_of_le' hge with ⟨m, rfl⟩; exact False.elim hcurW
  have hgetW : (agentEmissions (k3Thread dst.val dst.val src.val) f.history)[0]? =
      some ⟨k3Thread dst.val dst.val src.val, .wait (.word (flagAddr dst.val src.val)) .eq 11 (.atomic .sys .acquire), .noValue⟩ := by
    rw [hemW, hkW3]; unfold k3Events; simp [hne]
  obtain ⟨jW, hjW, _⟩ := agentEmissions_getElem?_exists_index hgetW
  -- 2. By `k3_wait_implies_earlier_release`, sender `(src, dst, 0)` issued its release at `iRel < jW`.
  obtain ⟨iRel, hltRelW, hiRel⟩ := k3_wait_implies_earlier_release w init hfresh run hne hjW
  -- 3. `ReadsFrom` + `SyncEdge` from `iRel` to `jW`: `(src, dst, 0)` is the ONLY writer of `flagAddr dst src` and writes it ONCE (at pos 10)!
  have hposRel10 : (agentEmissions (k3Thread src.val dst.val 0) (f.history.take iRel)).length = 10 := by
    obtain ⟨k0, hk0le, hem0, _⟩ := inv.threadOk src dst 0
    simp only [Fin.val_zero] at hem0
    obtain ⟨hlt0, hget0⟩ := agentEmissions_pos_of_getElem? hiRel
    obtain ⟨pos0, hpos0⟩ : ∃ pos0, pos0 = (agentEmissions (k3Thread src.val dst.val 0) (f.history.take iRel)).length := ⟨_, rfl⟩
    rw [← hpos0] at hlt0 hget0 ⊢
    have hltK : pos0 < k0 := by rw [hem0, List.length_take, Nat.min_eq_left hk0le] at hlt0; exact hlt0
    rw [hem0, List.getElem?_take_of_lt hltK] at hget0
    unfold k3Events at hget0; rw [if_neg hne.symm] at hget0
    have hpos : pos0 = 0 ∨ pos0 = 1 ∨ pos0 = 2 ∨ pos0 = 3 ∨ pos0 = 4 ∨ pos0 = 5 ∨ pos0 = 6 ∨
        pos0 = 7 ∨ pos0 = 8 ∨ pos0 = 9 ∨ pos0 = 10 ∨ 11 ≤ pos0 := by omega
    rcases hpos with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
    · simp [List.cons_append, List.nil_append] at hget0
    · simp [List.cons_append, List.nil_append] at hget0
    · simp [List.cons_append, List.nil_append] at hget0
    · simp [List.cons_append, List.nil_append] at hget0
    · simp [List.cons_append, List.nil_append] at hget0
    · simp [List.cons_append, List.nil_append] at hget0
    · simp [List.cons_append, List.nil_append] at hget0
    · simp [List.cons_append, List.nil_append] at hget0
    · simp [List.cons_append, List.nil_append, SyncCut.half] at hget0
    · simp [List.cons_append, List.nil_append, SyncCut.half] at hget0
    · rfl
    · rw [List.getElem?_eq_none (by simp; omega)] at hget0; cases hget0
  have hrf : ReadsFrom f.history iRel jW (.word (flagAddr dst.val src.val)) := by
    refine ⟨hltRelW, fun m x hm1 hm2 hm => ?_, by simp [Counter.IsBarrier]⟩
    intro ak mode hacc hw
    obtain ⟨r1, p1, t1, _, _, hc1⟩ := k3_access_char inv (List.mem_of_getElem? hm) hacc
    rcases hc1 with ⟨_, _, rfl, _, _⟩ | ⟨_, rfl, _, _, _⟩ | ⟨_, rfl, _, _, heq⟩ | ⟨hne1, ht1, rfl, _, heq⟩
    · simp [AccessKind.writes] at hw
    · simp [AccessKind.writes] at hw
    · exact absurd heq.symm (bufAddr_ne_flagAddr _ _ _ _)
    · rw [flagAddr_eq_iff] at heq
      have hr1 : r1 = src := Fin.ext heq.2.symm
      have hp1 : p1 = dst := Fin.ext heq.1.symm
      have ht1' : t1 = 0 := Fin.ext ht1
      subst r1; subst p1; subst t1
      have hxEq : x = .issued (k3Thread src.val dst.val 0)
          ⟨k3Thread src.val dst.val 0, .access .store (flagAddr dst.val src.val) (.atomic .sys .release), .store (.of .nat 11)⟩ := by
        have hsh := inv.histShape x (List.mem_of_getElem? hm)
        cases x with
        | segment _ _ _ => rcases hsh with ⟨rfl, rfl, _⟩; cases mode <;> simp [Occurrence.access] at hacc
        | delivered _ _ _ => exact False.elim hsh
        | issued b em =>
          rcases hsh with ⟨hact, r', p', t', rfl⟩
          obtain ⟨k0, _, hem0, _⟩ := inv.threadOk r' p' t'
          have hmem : em ∈ agentEmissions (k3Thread r'.val p'.val t'.val) f.history := by
            simp only [agentEmissions, List.mem_filterMap]; exact ⟨_, List.mem_of_getElem? hm, by simp⟩
          rw [hem0] at hmem
          have hmem' := List.mem_of_mem_take hmem
          unfold k3Events at hmem'
          split_ifs at hmem' with h1' h2' h3'
          · simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem'
            rcases hmem' with rfl | rfl <;> simp [Occurrence.access, SyncCut.half, SyncCut.phaseObject, Event.accesses, Bump.accesses] at hacc
          · simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem'
            rcases hmem' with rfl | rfl | rfl
            · simp [Occurrence.access, Event.accesses] at hacc
            · simp [Occurrence.access, SyncCut.half, SyncCut.phaseObject, Event.accesses, Bump.accesses] at hacc
            · simp [Occurrence.access, SyncCut.half, SyncCut.phaseObject, Event.accesses] at hacc
          · simp only [List.cons_append, List.nil_append, List.mem_cons, List.not_mem_nil, or_false] at hmem'
            rcases hmem' with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
            all_goals try (simp [Occurrence.access, SyncCut.half, SyncCut.phaseObject, Event.accesses, Bump.accesses] at hacc; done)
            all_goals (simp [Occurrence.access, Event.accesses] at hacc; rcases hacc with ⟨hq, -⟩)
            all_goals try exact absurd hq.symm (bufAddr_ne_flagAddr _ _ _ _)
            rw [flagAddr_eq_iff] at hq
            have hr' : r' = src := Fin.ext hq.2.symm
            have hp' : p' = dst := Fin.ext hq.1.symm
            have ht' : t' = 0 := Fin.ext h3'
            subst r'; subst p'; subst t'; rfl
          · simp only [List.cons_append, List.nil_append, List.mem_cons, List.not_mem_nil, or_false] at hmem'
            rcases hmem' with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
            all_goals try (simp [Occurrence.access, SyncCut.half, SyncCut.phaseObject, Event.accesses, Bump.accesses] at hacc; done)
            all_goals (simp [Occurrence.access, Event.accesses] at hacc; rcases hacc with ⟨hq, -⟩; exact absurd hq.symm (bufAddr_ne_flagAddr _ _ _ _))
      subst hxEq
      obtain ⟨hltm, hgetm⟩ := agentEmissions_pos_of_getElem? hm
      obtain ⟨k0, hk0le, hem0, _⟩ := inv.threadOk src dst 0
      simp only [Fin.val_zero] at hem0
      obtain ⟨posm, hposm⟩ : ∃ posm, posm = (agentEmissions (k3Thread src.val dst.val 0) (f.history.take m)).length := ⟨_, rfl⟩
      rw [← hposm] at hltm hgetm
      have hltKm : posm < k0 := by rw [hem0, List.length_take, Nat.min_eq_left hk0le] at hltm; exact hltm
      rw [hem0, List.getElem?_take_of_lt hltKm] at hgetm
      unfold k3Events at hgetm; rw [if_neg hne.symm] at hgetm
      have hposm10 : posm = 10 := by
        have hpos : posm = 0 ∨ posm = 1 ∨ posm = 2 ∨ posm = 3 ∨ posm = 4 ∨ posm = 5 ∨ posm = 6 ∨
            posm = 7 ∨ posm = 8 ∨ posm = 9 ∨ posm = 10 ∨ 11 ≤ posm := by omega
        rcases hpos with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
        · simp [List.cons_append, List.nil_append] at hgetm
        · simp [List.cons_append, List.nil_append] at hgetm
        · simp [List.cons_append, List.nil_append] at hgetm
        · simp [List.cons_append, List.nil_append] at hgetm
        · simp [List.cons_append, List.nil_append] at hgetm
        · simp [List.cons_append, List.nil_append] at hgetm
        · simp [List.cons_append, List.nil_append] at hgetm
        · simp [List.cons_append, List.nil_append] at hgetm
        · simp [List.cons_append, List.nil_append, SyncCut.half] at hgetm
        · simp [List.cons_append, List.nil_append, SyncCut.half] at hgetm
        · rfl
        · rw [List.getElem?_eq_none (by simp; omega)] at hgetm; cases hgetm
      let emRel : Emission := ⟨k3Thread src.val dst.val 0, .access .store (flagAddr dst.val src.val) (.atomic .sys .release), .store (.of .nat 11)⟩
      have htakeM : f.history.take m = f.history.take iRel ++ [.issued (k3Thread src.val dst.val 0) emRel] ++ (f.history.drop (iRel + 1)).take (m - (iRel + 1)) := by
        have hltI : iRel < f.history.length := (List.getElem?_eq_some_iff.mp hiRel).1
        have h1 : f.history.take m = (f.history.take iRel ++ f.history.drop iRel).take m := by
          rw [List.take_append_drop]
        rw [h1, List.take_append, List.take_take, Nat.min_eq_right (Nat.le_of_lt hm1),
          List.length_take_of_le (Nat.le_of_lt hltI)]
        have hdrop : f.history.drop iRel = .issued (k3Thread src.val dst.val 0) emRel :: f.history.drop (iRel + 1) := by
          rw [List.drop_eq_getElem_cons hltI]
          have hget : f.history[iRel] = .issued (k3Thread src.val dst.val 0) emRel :=
            Option.some.inj (by rw [← List.getElem?_eq_getElem hltI]; exact hiRel)
          rw [hget]
        rw [hdrop]
        have hmpos : m - iRel = (m - (iRel + 1)) + 1 := by omega
        rw [hmpos, List.take_succ_cons]; simp [List.append_assoc]
      have hlenM : 11 ≤ posm := by
        rw [hposm, htakeM, agentEmissions_append, agentEmissions_append, agentEmissions_issued_self]
        simp [hposRel10]; omega
      omega
  let pCell := bufAddr dst.val (src.val * 12 + (4 * t.val + j.val))
  have hhbRelW : HB (k3Launch w) f.history pCell iRel jW :=
    SyncEdge.hb_of_readsFrom (l := k3Launch w) (p := pCell)
      (rel := (k3Thread src.val dst.val 0, .access .store (flagAddr dst.val src.val) (.atomic .sys .release)))
      (acq := (k3Thread dst.val dst.val src.val, .wait (.word (flagAddr dst.val src.val)) .eq 11 (.atomic .sys .acquire)))
      (c := .word (flagAddr dst.val src.val)) (m := .atomic .sys .release)
      ⟨.word (flagAddr dst.val src.val), .atomic .sys .release, .atomic .sys .acquire, rfl, rfl,
        by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers]⟩
      (by rw [hiRel]; rfl) (by rw [hjW]; rfl) rfl hrf
  -- 4. Sender `(src, dst, 0)` issued its barrier wait at pos 9 → index `iBWait < iRel` → PO to `iRel`!
  obtain ⟨k0, hk0le, hem0, _⟩ := inv.threadOk src dst 0
  simp only [Fin.val_zero] at hem0
  have hk0ge11 : 10 < k0 := by
    obtain ⟨hlt0, _⟩ := agentEmissions_pos_of_getElem? hiRel
    rw [hem0, List.length_take, Nat.min_eq_left hk0le, hposRel10] at hlt0; exact hlt0
  have hgetBW : (agentEmissions (k3Thread src.val dst.val 0) f.history)[9]? =
      some ⟨k3Thread src.val dst.val 0, SyncCut.half ⟨src.val, [dst.val]⟩ 3 1, .noValue⟩ := by
    rw [hem0, List.getElem?_take_of_lt (by omega)]; unfold k3Events; rw [if_neg hne.symm]; rfl
  obtain ⟨iBW, hiBW, hposBW⟩ := agentEmissions_getElem?_exists_index hgetBW
  have hltBWRel : iBW < iRel := agentEmissions_mono_index (by rw [hposBW, hposRel10]; decide)
  have hhbBWRel : HB (k3Launch w) f.history pCell iBW iRel :=
    hb_of_po hltBWRel hiBW hiRel rfl rfl
  -- 5. At `iBW`, `Counter.value ≥ 3` on `k3PhaseObj src dst`, so by pigeonhole EVERY `u : Fin 3` arrived before `iBW`!
  obtain ⟨actual, hactC⟩ := run_wait_enabled_at run hiBW
  have hge3 : 3 ≤ Counter.value (fun _ => 0) ((f.history.take iBW).filterMap Occurrence.event?) (k3PhaseObj src.val dst.val) := by
    have hinit0 : (k3Launch w).initialCount = fun _ => 0 := by funext c; cases c <;> rfl
    rcases hactC with ⟨hr, hena⟩ | ⟨_, hr, hena⟩
    · have hEq : Counter.value (fun _ => 0) ((f.history.take iBW).filterMap Occurrence.event?) (k3PhaseObj src.val dst.val) = actual := by
        simpa [Machine.count?, Machine.trace, hinit0, k3PhaseObj, SyncCut.phaseObject] using hr
      rw [hEq]; exact hena
    · have hEq : Counter.value (fun _ => 0) ((f.history.take iBW).filterMap Occurrence.event?) (k3PhaseObj src.val dst.val) = actual := by
        simpa [Machine.count?, Machine.trace, hinit0, k3PhaseObj, SyncCut.phaseObject] using hr
      rw [hEq]; exact hena
  rw [k3_counter_value_eq_sum inv iBW src dst] at hge3
  have hshTakeBW : ∀ o ∈ f.history.take iBW, match o with
      | .segment _ _ _ => True | .issued a em => em.actor = a | .delivered .. => False := fun o ho => by
    have hs := inv.histShape o (List.mem_of_mem_take ho)
    cases o with | segment => trivial | issued => exact hs.1 | delivered => exact False.elim hs
  have harrLe : ∀ u : Fin 3,
      Trace.arrivals ((f.history.take iBW).filterMap Occurrence.event?) (k3Thread src.val dst.val u.val) (k3PhaseObj src.val dst.val) ≤ 1 := by
    intro u
    rw [arrivals_eq_agentEmissions_countP hshTakeBW]
    obtain ⟨ku, hkule, hemu, _⟩ := inv.threadOk src dst u
    obtain ⟨mu, _, htakeU⟩ := agentEmissions_take_prefix (k3Thread src.val dst.val u.val) f.history iBW
    rw [htakeU, hemu, List.take_take, k3Events_arrivals_bound]
    split_ifs <;> decide
  have harrEq1 : ∀ u : Fin 3,
      Trace.arrivals ((f.history.take iBW).filterMap Occurrence.event?) (k3Thread src.val dst.val u.val) (k3PhaseObj src.val dst.val) = 1 := by
    have h0 := harrLe 0; have h1 := harrLe 1; have h2 := harrLe 2
    simp only [Fin.val_zero, Fin.val_one, Fin.val_two] at h0 h1 h2
    intro u; fin_cases u <;> (dsimp; omega)
  -- In particular, thread `t` ALREADY arrived before `iBW` (so `(agentEmissions (src, dst, t) (f.history.take iBW)).length > 8`)!
  have htArrived : 8 < (agentEmissions (k3Thread src.val dst.val t.val) (f.history.take iBW)).length := by
    have h1 := harrEq1 t
    rw [arrivals_eq_agentEmissions_countP hshTakeBW] at h1
    obtain ⟨kt, hktle, hemt, _⟩ := inv.threadOk src dst t
    obtain ⟨mt, hmtle, htakeT⟩ := agentEmissions_take_prefix (k3Thread src.val dst.val t.val) f.history iBW
    rw [htakeT, hemt, List.take_take] at h1
    rw [k3Events_arrivals_bound] at h1
    simp only [hne.symm, ↓reduceIte, true_and] at h1
    have hmin : 8 < min mt kt := by by_contra hc; rw [if_neg hc] at h1; cases h1
    rw [htakeT, List.length_take, Nat.min_eq_left hmtle]
    omega
  -- Find thread `t`'s barrier arrival at pos 8 (`iBA < iBW`) and payload store at pos `2 * j + 1` (`iSt < iBA`)!
  obtain ⟨kt, hktle, hemt, _⟩ := inv.threadOk src dst t
  have hktGt8 : 8 < kt := by
    obtain ⟨mt, hmtle, htakeT⟩ := agentEmissions_take_prefix (k3Thread src.val dst.val t.val) f.history iBW
    rw [htakeT, List.length_take, Nat.min_eq_left hmtle] at htArrived
    rw [hemt, List.length_take, Nat.min_eq_left hktle] at hmtle; omega
  have hgetBA : (agentEmissions (k3Thread src.val dst.val t.val) f.history)[8]? =
      some ⟨k3Thread src.val dst.val t.val, SyncCut.half ⟨src.val, [dst.val]⟩ 3 0, .noValue⟩ := by
    rw [hemt, List.getElem?_take_of_lt hktGt8]; unfold k3Events; rw [if_neg hne.symm]; split_ifs <;> rfl
  obtain ⟨iBA, hiBA, hposBA⟩ := agentEmissions_getElem?_exists_index hgetBA
  have hltBABW : iBA < iBW := agentEmissions_mono_index (by rw [hposBA]; exact htArrived)
  have hgetSt : (agentEmissions (k3Thread src.val dst.val t.val) f.history)[2 * j.val + 1]? =
      some ⟨k3Thread src.val dst.val t.val,
        .access .store pCell .plain, .store (init.cell (bufAddr src.val (src.val * 12 + (4 * t.val + j.val))))⟩ := by
    rw [hemt, List.getElem?_take_of_lt (by omega)]; unfold k3Events; rw [if_neg hne.symm]
    split_ifs <;> (fin_cases j <;> rfl)
  obtain ⟨iSt, hiSt, hposSt⟩ := agentEmissions_getElem?_exists_index hgetSt
  have hltStBA : iSt < iBA := agentEmissions_mono_index (by rw [hposSt, hposBA]; omega)
  have hhbStBA : HB (k3Launch w) f.history pCell iSt iBA :=
    hb_of_po hltStBA hiSt hiBA rfl rfl
  -- 6. `RoundEdge` from `iBA` (thread `t`'s arrival) to `iBW` (thread `0`'s barrier wait)!
  have hround : RoundEdge (k3Launch w) f.history pCell iBA iBW := by
    refine ⟨k3PhaseObj src.val dst.val, k3Thread src.val dst.val t.val, k3Thread src.val dst.val 0,
      .atomic .cta .release, .atomic .cta .acquire,
      [k3Thread src.val dst.val 0, k3Thread src.val dst.val 1, k3Thread src.val dst.val 2], 1,
      trivial,
      by simp [k3Launch, k3LaunchOf, k3Roster, k3PhaseObj, SyncCut.phaseObject, src.isLt, dst.isLt],
      by simp [k3Thread_eq_iff],
      by fin_cases t <;> simp, by simp, rfl, Nat.zero_lt_one, hltBABW,
      by rw [hiBA]; rfl, by rw [hiBW]; rfl, ?_, ⟨?_, ?_⟩,
      by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, k3Thread, Agent.cta?]⟩
    · intro x hx ae hae bump hbump hbc
      have hx' := List.mem_of_mem_take hx
      have hsh := inv.histShape x hx'
      cases x with
      | segment _ _ _ => simp [Occurrence.event?] at hae
      | delivered _ _ _ => exact False.elim hsh
      | issued a em =>
        rcases hsh with ⟨hact, r', p', t', rfl⟩
        simp only [Occurrence.event?, Option.mem_def, Option.some.injEq] at hae; subst hae
        obtain ⟨k', _, hem', _⟩ := inv.threadOk r' p' t'
        have hmem : em ∈ agentEmissions (k3Thread r'.val p'.val t'.val) f.history := by
          simp only [agentEmissions, List.mem_filterMap]; exact ⟨_, hx', by simp⟩
        rw [hem'] at hmem
        have hmem' := List.mem_of_mem_take hmem
        have hpeq : k3PhaseObj r'.val p'.val = k3PhaseObj src.val dst.val → r' = src ∧ p' = dst := by
          intro h; simp only [k3PhaseObj, SyncCut.phaseObject, Counter.phase.injEq, Cta.mk.injEq,
            List.cons.injEq, and_true] at h; exact ⟨Fin.ext h.1, Fin.ext h.2⟩
        unfold k3Events at hmem'
        split_ifs at hmem' <;>
          (simp only [List.cons_append, List.nil_append, List.mem_cons,
            List.not_mem_nil, or_false] at hmem';
           rcases hmem' with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
           simp only [SyncCut.half, ↓reduceIte, Event.bump?, Option.mem_def, Option.some.injEq, reduceCtorEq] at hbump;
           subst hbump; obtain ⟨rfl, rfl⟩ := hpeq hbc;
           exact ⟨by fin_cases t' <;> simp, by simp [SyncCut.half, k3PhaseObj]⟩)
    · -- `arrivals (iBA + 1) (k3Thread src dst t) = 1`
      have htake1 : f.history.take (iBA + 1) = f.history.take iBA ++ [.issued (k3Thread src.val dst.val t.val)
          ⟨k3Thread src.val dst.val t.val, SyncCut.half ⟨src.val, [dst.val]⟩ 3 0, .noValue⟩] := by
        have hlt := (List.getElem?_eq_some_iff.mp hiBA).1
        rw [List.take_succ_eq_append_getElem hlt]
        have hg : f.history[iBA] = .issued (k3Thread src.val dst.val t.val)
            ⟨k3Thread src.val dst.val t.val, SyncCut.half ⟨src.val, [dst.val]⟩ 3 0, .noValue⟩ :=
          Option.some.inj (by rw [← List.getElem?_eq_getElem hlt]; exact hiBA)
        rw [hg]
      dsimp only
      rw [htake1, List.filterMap_append, List.countP_append]
      have hleft0 : ((f.history.take iBA).filterMap Occurrence.event?).countP
          (fun ae => decide (ae.1 = k3Thread src.val dst.val t.val ∧
            ae.2.bump? = some ⟨k3PhaseObj src.val dst.val, .add, 1, .atomic .cta .release⟩)) = 0 := by
        rw [List.countP_eq_zero]
        intro ae hae
        have hle : Trace.arrivals ((f.history.take iBA).filterMap Occurrence.event?) (k3Thread src.val dst.val t.val)
            (k3PhaseObj src.val dst.val) = 0 := by
          have hsh0 : ∀ o ∈ f.history.take iBA, match o with
              | .segment _ _ _ => True | .issued a em => em.actor = a | .delivered .. => False := fun o ho => by
            have hs := inv.histShape o (List.mem_of_mem_take ho)
            cases o with | segment => trivial | issued => exact hs.1 | delivered => exact False.elim hs
          rw [arrivals_eq_agentEmissions_countP hsh0]
          obtain ⟨m0, hm0le, htake0⟩ := agentEmissions_take_prefix (k3Thread src.val dst.val t.val) f.history iBA
          have hm0Eq : m0 = 8 := by
            have h1 := congrArg List.length htake0
            rw [hposBA, List.length_take, Nat.min_eq_left hm0le] at h1; exact h1.symm
          subst hm0Eq
          rw [htake0, hemt, List.take_take, Nat.min_eq_left (by omega), k3Events_arrivals_bound]
          simp [hne.symm]
        simp only [Trace.arrivals, List.countP_eq_zero] at hle
        have hnot := hle ae hae
        simp only [decide_eq_true_eq, not_and] at hnot ⊢
        intro h1 h2; exact hnot h1 (by rw [h2]; rfl)
      rw [hleft0]; simp [Occurrence.event?, SyncCut.half, k3PhaseObj, Event.bump?]
    · -- `∀ who ∈ members, 1 ≤ arrivals iBW who`
      intro who hwho
      have hexU : ∃ u : Fin 3, who = k3Thread src.val dst.val u.val := by
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hwho
        rcases hwho with rfl | rfl | rfl
        · exact ⟨0, rfl⟩
        · exact ⟨1, rfl⟩
        · exact ⟨2, rfl⟩
      obtain ⟨u, rfl⟩ := hexU
      have h1 := harrEq1 u
      have hcongr : ((f.history.take iBW).filterMap Occurrence.event?).countP
          (fun ae => decide (ae.1 = k3Thread src.val dst.val u.val ∧
            ae.2.bump? = some ⟨k3PhaseObj src.val dst.val, .add, 1, .atomic .cta .release⟩)) =
          Trace.arrivals ((f.history.take iBW).filterMap Occurrence.event?) (k3Thread src.val dst.val u.val)
            (k3PhaseObj src.val dst.val) := by
        simp only [Trace.arrivals]
        apply List.countP_congr
        intro ae hae
        simp only [List.mem_filterMap] at hae
        obtain ⟨o, ho, heo⟩ := hae
        have hsh := inv.histShape o (List.mem_of_mem_take ho)
        cases o with
        | segment _ _ _ => simp [Occurrence.event?] at heo
        | delivered _ _ _ => exact False.elim hsh
        | issued a em =>
          rcases hsh with ⟨hact, r', p', t', rfl⟩
          simp only [Occurrence.event?, Option.some.injEq] at heo; subst heo
          by_cases heqA : k3Thread r'.val p'.val t'.val = k3Thread src.val dst.val u.val
          · rw [k3Thread_eq_iff] at heqA; rcases heqA with ⟨h1', h2', h3'⟩
            rcases (Fin.ext h1' : r' = src) with rfl
            rcases (Fin.ext h2' : p' = dst) with rfl
            rcases (Fin.ext h3' : t' = u) with rfl
            obtain ⟨ku, _, hemu, _⟩ := inv.threadOk r' p' t'
            have hmem : em ∈ agentEmissions (k3Thread r'.val p'.val t'.val) f.history := by
              simp only [agentEmissions, List.mem_filterMap]; exact ⟨_, List.mem_of_mem_take ho, by simp⟩
            rw [hemu] at hmem
            have hmem' := List.mem_of_mem_take hmem
            unfold k3Events at hmem'; rw [if_neg hne.symm] at hmem'
            split_ifs at hmem' <;>
              (simp only [List.cons_append, List.nil_append, List.mem_cons,
                List.not_mem_nil, or_false] at hmem';
               rcases hmem' with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
               simp [SyncCut.half, k3PhaseObj, Event.bump?])
          · simp [hact, heqA]
      dsimp only; rw [hcongr, h1]
  have hhbBABW : HB (k3Launch w) f.history pCell iBA iBW :=
    .single ⟨_, _, hiBA, hiBW, hltBABW, Or.inr (Or.inl hround)⟩
  exact ⟨iSt, jW, hiSt, hjW, hhbStBA.trans (hhbBABW.trans (hhbBWRel.trans hhbRelW))⟩

/-- **All-Schedules Postcondition (`K3Result ∧ K3Flags`)** on every completed run of `k3Launch w`. -/
theorem k3_post (w : CellWrites) (init : DistState) (_hin : K3Inputs init)
    {cs f} (run : Run (k3Launch w) ((k3Launch w).initial init) cs f) (done : Complete f) :
    K3Result init f.mem ∧ K3Flags f.mem := by
  have inv := k3StateInv_run (stScope := "sys") (waitScope := "sys") (waitSem := "acquire")
    (sm := .atomic .sys .release) (wm := .atomic .sys .acquire) w init
    k3Args_ofProgram (k3Start_repaired w) (Or.inl ⟨rfl, rfl⟩) (Or.inl ⟨rfl, rfl, rfl⟩) run
  have hsenderDone : ∀ (src dst t : Fin 3), src ≠ dst →
      (agentEmissions (k3Thread src.val dst.val t.val) f.history).length =
        if t.val = 0 then 11 else 10 := by
    intro src dst t hne
    obtain ⟨k, hkle, hem, hcur⟩ := inv.threadOk src dst t
    have hpc : f.pc (k3Thread src.val dst.val t.val) = none := done.1 _
    rw [hem, List.length_take, Nat.min_eq_left hkle]
    unfold K3ThreadCursor at hcur
    rw [if_neg hne.symm, hpc] at hcur
    have hk : k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4 ∨ k = 5 ∨ k = 6 ∨ k = 7 ∨ k = 8 ∨ k = 9 ∨ k = 10 ∨ k = 11 ∨ 12 ≤ k := by omega
    rcases hk with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
    · rcases hcur with ⟨_, h⟩ | ⟨_, h, _⟩ <;> cases h
    · rcases hcur with ⟨_, _, ⟨_, h⟩ | ⟨_, h, _⟩⟩ | ⟨_, _, _, h⟩ <;> cases h
    · rcases hcur with ⟨_, h⟩ | ⟨_, h, _⟩ <;> cases h
    · rcases hcur with ⟨_, _, ⟨_, h⟩ | ⟨_, h, _⟩⟩ | ⟨_, _, _, h⟩ <;> cases h
    · rcases hcur with ⟨_, h⟩ | ⟨_, h, _⟩ <;> cases h
    · rcases hcur with ⟨_, _, ⟨_, h⟩ | ⟨_, h, _⟩⟩ | ⟨_, _, _, h⟩ <;> cases h
    · rcases hcur with ⟨_, h⟩ | ⟨_, h, _⟩ <;> cases h
    · rcases hcur with ⟨_, _, ⟨_, h⟩ | ⟨_, h, _⟩⟩ | ⟨_, _, _, h⟩ <;> cases h
    · rcases hcur with ⟨_, h⟩ | ⟨_, h, _⟩ <;> cases h
    · rcases hcur with ⟨_, h⟩ | ⟨_, h, _⟩ <;> cases h
    · split_ifs at hcur with ht0
      · rcases hcur with ⟨_, h⟩ | ⟨_, h, _⟩ <;> cases h
      · simp [ht0]
    · split_ifs at hcur with ht0
      · simp [ht0]
      · exact False.elim hcur
    · rcases Nat.exists_eq_add_of_le' hge with ⟨m, rfl⟩; exact False.elim hcur
  constructor
  · intro dst src off
    by_cases hsd : src = dst
    · subst hsd; exact inv.memSelf src off
    · let t : Fin 3 := ⟨off.val / 4, by omega⟩
      let j : Fin 4 := ⟨off.val % 4, Nat.mod_lt _ (by decide)⟩
      have hoff : 4 * t.val + j.val = off.val := by dsimp [t, j]; omega
      have hlen := hsenderDone src dst t hsd
      have hlt : 2 * j.val + 1 < (agentEmissions (k3Thread src.val dst.val t.val) f.history).length := by
        rw [hlen]; split_ifs <;> omega
      have hrem := inv.memRemote src dst hsd t j hlt
      simpa [hoff] using hrem
  · intro dst src hne
    have hfl := inv.memFlag src dst hne.symm
    have hlen := hsenderDone src dst 0 hne.symm
    simp only [Fin.val_zero, ↓reduceIte] at hlen
    rw [hlen] at hfl; simpa using hfl

/-! ## 8. Constructive Completing Run, `ImplementsAll ∧ Completes`, Concrete Witness, and Negative Controls -/

private theorem run_trans {l : Launch K3PC} {s t u : Config K3PC} {c1 c2 : Schedule}
    (r1 : Run l s c1 t) (r2 : Run l t c2 u) : Run l s (c1 ++ c2) u := by
  induction r1 with
  | nil => exact r2
  | cons st _ ih => exact .cons st (ih r2)

/-- Helper: execute a single segment + singleton fire step of thread `a` cleanly. -/
private theorem k3_run_seg_fire {p : Program} {w : CellWrites}
    (hargs : ∀ r pid t : Fin 3, k3ArgsOf? p r.val pid.val t.val = .ok (k3Args r.val pid.val t.val))
    {r pid t : Fin 3} {cur : Cursor} {hs : _} {em : Emission}
    {k : List (Option MemCell) → Except String Cursor} {s : Config K3PC} {mem' : DistState} {v : Option MemCell}
    (hpc : s.pc (k3Thread r.val pid.val t.val) = some (.ready (K3PC.mk (k3Thread r.val pid.val t.val) (.ok cur) hs)))
    (hnoIF : ∀ q, ¬ InFlight s.trace q) (hnoPF : ¬ PendingFence s.toMachine em)
    (hact : em.actor = k3Thread r.val pid.val t.val)
    (hacc : em.event.AccessibleBy k3Symm (k3Thread r.val pid.val t.val))
    (hstep :
      let ctx := (k3Args r.val pid.val t.val).worker
      ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok cur)).reads s.mem = ∅ ∧
      ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok cur)).writes s.mem = ∅ ∧
      ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok cur)).run s.mem = some s.mem ∧
      (Nested.programWithPutBlock ctx k3SigRegion).next (.ok cur) s.mem = .emitGroup em [] k)
    (hfire : Fire (k3LaunchOf p w) { s.toMachine with history := s.history ++ [.segment (k3Thread r.val pid.val t.val) ∅ ∅] }
      em mem' s.pending v) :
    let a := k3Thread r.val pid.val t.val
    let kf : List (Option MemCell) → K3PC := fun vs =>
      if hs' : ∀ q, k vs = .ok q → Expr.Scoped a q.names then K3PC.mk a (k vs) hs'
      else K3PC.mk a (.error "unscoped") (fun _ h' => by cases h')
    let u : Config K3PC :=
      { mem := mem',
        history := s.history ++ [.segment a ∅ ∅, .issued a em],
        pending := s.pending,
        pc := Function.update s.pc a (some (.ready (kf [v]))) }
    Run (k3LaunchOf p w) s [.agent a, .agent a] u := by
  intro a kf u
  obtain ⟨hag, hrd, hwr, hrun, hnx⟩ := k3LaunchOf_step_emit hargs w r pid t cur hs em k s.mem hact hstep
  let sMid : Config K3PC :=
    { mem := s.mem, history := s.history ++ [.segment a ∅ ∅], pending := s.pending,
      pc := Function.update s.pc a (some (.waiting em [] kf)) }
  have st1 : step (k3LaunchOf p w) s (.agent a) sMid := by
    have h1 := step.segment (l := k3LaunchOf p w) (s := s) hpc rfl hag
      (fun q hq => by simp [hrd, hwr] at hq) hrun
    simpa only [sMid, hrd, hwr, hnx, Next.cursor] using h1
  have htr1 : sMid.trace = s.trace := by
    simp [sMid, Machine.trace, Occurrence.event?]
  have hpf1 : ¬ PendingFence sMid.toMachine em := by
    rintro (⟨old, ho, idx, mo, b, q, r', hnbi, hfc, hlt, hidx, hb, hbq, hsh, hq, hdst⟩ | hpa)
    · apply hnoPF; left
      refine ⟨old, ho, idx, mo, b, q, r', hnbi, hfc, hlt, ?_, hb, hbq, hsh, hq, hdst⟩
      by_cases hltS : idx < s.history.length
      · rwa [List.getElem?_append_left hltS] at hidx
      · by_cases heqS : idx = s.history.length
        · subst heqS; rw [List.getElem?_append_right (Nat.le_refl _)] at hidx; simp [Occurrence.event?] at hidx
        · rw [List.getElem?_eq_none (by simp [sMid]; omega)] at hidx; cases hidx
    · exact hnoPF (Or.inr hpa)
  have st2 : step (k3LaunchOf p w) sMid (.agent a) u := by
    have hpcMid : sMid.pc a = some (.waiting em [] kf) := Function.update_self a _ s.pc
    have hwin : ∀ x ∈ [em], x.actor.within a := fun x hx => by
      simp only [List.mem_singleton] at hx; subst hx; rw [hact]; simp [Agent.within, k3Thread, a]
    have hf2 := step.fire (l := k3LaunchOf p w) (s := sMid) hpcMid hwin
      (.cons (by rw [hact]; exact hacc) (fun _ q _ _ => by rw [htr1]; exact hnoIF q) hpf1 hfire (.nil _))
    simpa only [u, sMid, Function.update_idem, List.append_assoc, List.cons_append, List.nil_append] using hf2
  exact .cons st1 (.cons st2 (.nil _))

/-- Helper: execute a `.finish` segment step of thread `a`. -/
private theorem k3_run_finish {p : Program} {w : CellWrites}
    (hargs : ∀ r pid t : Fin 3, k3ArgsOf? p r.val pid.val t.val = .ok (k3Args r.val pid.val t.val))
    {r pid t : Fin 3} {cur : Cursor} {hs : _} {s : Config K3PC}
    (hpc : s.pc (k3Thread r.val pid.val t.val) = some (.ready (K3PC.mk (k3Thread r.val pid.val t.val) (.ok cur) hs)))
    (hstep :
      let ctx := (k3Args r.val pid.val t.val).worker
      ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok cur)).reads s.mem = ∅ ∧
      ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok cur)).writes s.mem = ∅ ∧
      ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok cur)).run s.mem = some s.mem ∧
      (Nested.programWithPutBlock ctx k3SigRegion).next (.ok cur) s.mem = .finish) :
    let a := k3Thread r.val pid.val t.val
    Run (k3LaunchOf p w) s [.agent a]
      { mem := s.mem, history := s.history ++ [.segment a ∅ ∅], pending := s.pending, pc := Function.update s.pc a none } := by
  intro a
  obtain ⟨hag, hrd, hwr, hrun, hnx⟩ := k3LaunchOf_step_finish hargs w r pid t cur hs s.mem hstep
  have h1 := step.segment (l := k3LaunchOf p w) (s := s) hpc rfl hag
    (fun q hq => by simp [hrd, hwr] at hq) hrun
  exact .cons (by simpa only [hrd, hwr, hnx, Next.cursor] using h1) (.nil _)

/-- Run one sender thread `(src, dst, t)` (`src ≠ dst`) through its 4 `put_block` load/store pairs
plus its CTA barrier arrival (`half ... 0`), leaving it at `k3SendSyncWaitCur`! -/
private theorem k3_run_sender_to_arr {p : Program} {stScope waitScope waitSem : String} {w : CellWrites}
    (hargs : ∀ r pid t : Fin 3, k3ArgsOf? p r.val pid.val t.val = .ok (k3Args r.val pid.val t.val))
    {src dst t : Fin 3} (hne : src ≠ dst) {init : DistState} (hin : K3Inputs init)
    {s : Config K3PC}
    (hpc : ∃ hs, s.pc (k3Thread src.val dst.val t.val) =
      some (.ready (K3PC.mk (k3Thread src.val dst.val t.val) (.ok (k3InitCur stScope waitScope waitSem src.val dst.val t.val)) hs)))
    (hmemS : ∀ j : Fin 4, s.mem.cell (bufAddr src.val (src.val * 12 + (4 * t.val + j.val))) =
      init.cell (bufAddr src.val (src.val * 12 + (4 * t.val + j.val))))
    (hpend : s.pending = [])
    (hnoIF : ∀ q, ¬ InFlight s.trace q) :
    ∃ cs u, Run (k3LaunchOf p w) s cs u ∧
      u.pending = [] ∧
      (∀ q, ¬ InFlight u.trace q) ∧
      (∃ hs, u.pc (k3Thread src.val dst.val t.val) =
        some (.ready (K3PC.mk (k3Thread src.val dst.val t.val) (.ok (k3SendSyncWaitCur stScope src.val dst.val t.val)) hs))) ∧
      (∀ a, a ≠ k3Thread src.val dst.val t.val → u.pc a = s.pc a) ∧
      (∀ q, q.region = bufReg `symm_flag → u.mem.cell q = s.mem.cell q) ∧
      (∀ r' : Fin 3, ∀ off : Fin 12, u.mem.cell (bufAddr r'.val (r'.val * 12 + off.val)) = s.mem.cell (bufAddr r'.val (r'.val * 12 + off.val))) ∧
      (∀ o ∈ u.history, o ∈ s.history ∨ o.program? = some (k3Thread src.val dst.val t.val)) ∧
      Counter.value (k3LaunchOf p w).initialCount u.trace (k3PhaseObj src.val dst.val) =
        Counter.value (k3LaunchOf p w).initialCount s.trace (k3PhaseObj src.val dst.val) + 1 := by
  let a := k3Thread src.val dst.val t.val
  have hnoPF : ∀ m : Machine, m.pending = [] → ∀ x, ¬ PendingFence m x := by
    rintro m hp x (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> rw [hp] at ho <;> cases ho
  -- Step a single put_block element `j` (load then store)
  have hPutPair : ∀ (j : Fin 4) (cur0 : Cursor) (nextC : Cursor)
      (s0 : Config K3PC) (hs0 : _)
      (hpc0 : s0.pc a = some (.ready (K3PC.mk a (.ok cur0) hs0)))
      (hp0 : s0.pending = []) (hif0 : ∀ q, ¬ InFlight s0.trace q)
      (hcell : s0.mem.cell (bufAddr src.val (src.val * 12 + (4 * t.val + j.val))) =
        init.cell (bufAddr src.val (src.val * 12 + (4 * t.val + j.val))))
      (hstepL :
        let ctx := (k3Args src.val dst.val t.val).worker
        ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok cur0)).reads s0.mem = ∅ ∧
        ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok cur0)).writes s0.mem = ∅ ∧
        ((Nested.programWithPutBlock ctx k3SigRegion).segment (.ok cur0)).run s0.mem = some s0.mem ∧
        (Nested.programWithPutBlock ctx k3SigRegion).next (.ok cur0) s0.mem =
          .emitGroup ⟨a, .access .load (bufAddr src.val (src.val * 12 + (4 * t.val + j.val))) .plain, .noValue⟩ []
            (PutCut.loadResult fun v => k3PutCur stScope src.val dst.val t.val (2 * j.val + 1) v))
      (hnextEq : (if j.val + 1 < 4 then k3PutCur stScope src.val dst.val t.val (2 * j.val + 2) none
        else k3SendSyncArrCur stScope src.val dst.val t.val) = nextC)
      (hscN : Expr.Scoped a nextC.names),
      ∃ cs1 s1, Run (k3LaunchOf p w) s0 cs1 s1 ∧
        s1.pending = [] ∧ (∀ q, ¬ InFlight s1.trace q) ∧
        (∃ hs1, s1.pc a = some (.ready (K3PC.mk a (.ok nextC) hs1))) ∧
        (∀ b, b ≠ a → s1.pc b = s0.pc b) ∧
        s1.mem = w.put s0.mem (bufAddr dst.val (src.val * 12 + (4 * t.val + j.val)))
          (init.cell (bufAddr src.val (src.val * 12 + (4 * t.val + j.val)))) ∧
        (∀ o ∈ s1.history, o ∈ s0.history ∨ o.program? = some a) ∧
        Counter.value (k3LaunchOf p w).initialCount s1.trace (k3PhaseObj src.val dst.val) =
          Counter.value (k3LaunchOf p w).initialCount s0.trace (k3PhaseObj src.val dst.val) := by
    intro j cur0 nextC s0 hs0 hpc0 hp0 hif0 hcell hstepL hnextEq hscN
    have rL := k3_run_seg_fire (w := w) hargs hpc0 hif0 (hnoPF _ hp0 _) rfl
      (by intro _ q _ hq; simp [Event.accesses] at hq; rcases hq with ⟨-, rfl, -⟩; exact k3_accessible_buf _ _ _)
      hstepL (Fire.load _ _ _)
    obtain ⟨v, hv⟩ := Option.isSome_iff_exists.1 (hin src ⟨4 * t.val + j.val, by omega⟩)
    have hkfL := k3Scope_load_cont stScope src dst t j (s0.mem.cell (bufAddr src.val (src.val * 12 + (4 * t.val + j.val))))
    rw [hcell, hv] at hkfL
    obtain ⟨hsMid, hmidEq⟩ := hkfL
    have hstS := k3_stage_put_store stScope src dst t hne.symm j v _ (PutCut.ofScalar_toScalar hv) s0.mem
    rw [hnextEq] at hstS
    have hifMid : ∀ q, ¬ InFlight ((s0.history ++ [Occurrence.segment a ∅ ∅, Occurrence.issued a ⟨a, .access .load (bufAddr src.val (src.val * 12 + (4 * t.val + j.val))) .plain, .noValue⟩]).filterMap Occurrence.event?) q := by
      intro q ⟨tr, hpos, hdst⟩
      apply hif0 q ⟨tr, ?_, hdst⟩
      simpa [Transfer.pending, Machine.trace, Occurrence.event?] using hpos
    let sMidL : Config K3PC :=
      { mem := s0.mem,
        history := s0.history ++ [Occurrence.segment a ∅ ∅, Occurrence.issued a ⟨a, .access .load (bufAddr src.val (src.val * 12 + (4 * t.val + j.val))) .plain, .noValue⟩],
        pending := s0.pending,
        pc := Function.update s0.pc a (some (.ready (K3PC.mk a (.ok (k3PutCur stScope src.val dst.val t.val (2 * j.val + 1) (some v))) hsMid))) }
    have rL' : Run (k3LaunchOf p w) s0 [Choice.agent a, Choice.agent a] sMidL := by
      simpa only [sMidL, a, hcell, hmidEq] using rL
    have rS := k3_run_seg_fire (w := w) hargs (s := sMidL)
      (Function.update_self a _ s0.pc) hifMid (hnoPF sMidL.toMachine hp0 _) rfl
      (by intro _ q _ hq; simp [Event.accesses] at hq; rcases hq with ⟨-, rfl, -⟩; exact k3_accessible_buf _ _ _)
      hstS (Fire.store _ _ _ _)
    obtain ⟨hs1, h1Eq⟩ := k3Scope_const_cont (nextCur := nextC) hscN [none]
    refine ⟨_, _, run_trans rL' rS, hp0, ?_, ⟨hs1, by dsimp only [sMidL]; rw [Function.update_self, h1Eq]⟩,
      fun b hb => by dsimp only [sMidL]; rw [Function.update_of_ne hb, Function.update_of_ne hb], rfl, ?_, ?_⟩
    · intro q ⟨tr, hpos, hdst⟩
      apply hif0 q ⟨tr, ?_, hdst⟩
      simpa [sMidL, Transfer.pending, Machine.trace, Occurrence.event?] using hpos
    · intro o ho
      dsimp only [sMidL] at ho
      simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at ho
      rcases ho with (ho | rfl | rfl) | rfl | rfl
      · exact Or.inl ho
      · exact Or.inr rfl
      · exact Or.inr rfl
      · exact Or.inr rfl
      · exact Or.inr rfl
    · simp [sMidL, Counter.value, Machine.trace, List.filterMap_append, List.foldl_append, Occurrence.event?, Event.bump?]
  obtain ⟨hs0, hpc0⟩ := hpc
  have hstep0 := k3_stage_init_sender stScope waitScope waitSem src dst t hne.symm s.mem
  obtain ⟨c0, s1, r0, hp1, hif1, ⟨hs1, hpc1⟩, hpcO1, hm1, hh1, hc1⟩ := hPutPair 0 _ _ s hs0 hpc0 hpend hnoIF (hmemS 0)
    (by simpa [Nat.add_zero] using hstep0) rfl (k3PutCur_scoped stScope src.val dst.val t.val 2 none (fun _ h => by cases h))
  have hneS : ∀ (o1 o2 : Nat), bufAddr src.val o2 ≠ bufAddr dst.val o1 := fun _ _ h => by
    rw [bufAddr_eq_iff] at h; exact hne (Fin.ext h.1)
  have hcell1 : s1.mem.cell (bufAddr src.val (src.val * 12 + (4 * t.val + 1))) = init.cell (bufAddr src.val (src.val * 12 + (4 * t.val + 1))) := by
    rw [hm1, w.read_other _ _ _ _ (hneS _ _)]; exact hmemS 1
  obtain ⟨c1, s2, r1, hp2, hif2, ⟨hs2, hpc2⟩, hpcO2, hm2, hh2, hc2⟩ := hPutPair 1 _ _ s1 hs1 hpc1 hp1 hif1 hcell1
    (k3_stage_put_load stScope src dst t hne.symm 1 s1.mem) rfl (k3PutCur_scoped stScope src.val dst.val t.val 4 none (fun _ h => by cases h))
  have hcell2 : s2.mem.cell (bufAddr src.val (src.val * 12 + (4 * t.val + 2))) = init.cell (bufAddr src.val (src.val * 12 + (4 * t.val + 2))) := by
    rw [hm2, w.read_other _ _ _ _ (hneS _ _), hm1, w.read_other _ _ _ _ (hneS _ _)]; exact hmemS 2
  obtain ⟨c2, s3, r2, hp3, hif3, ⟨hs3, hpc3⟩, hpcO3, hm3, hh3, hc3⟩ := hPutPair 2 _ _ s2 hs2 hpc2 hp2 hif2 hcell2
    (k3_stage_put_load stScope src dst t hne.symm 2 s2.mem) rfl (k3PutCur_scoped stScope src.val dst.val t.val 6 none (fun _ h => by cases h))
  have hcell3 : s3.mem.cell (bufAddr src.val (src.val * 12 + (4 * t.val + 3))) = init.cell (bufAddr src.val (src.val * 12 + (4 * t.val + 3))) := by
    rw [hm3, w.read_other _ _ _ _ (hneS _ _), hm2, w.read_other _ _ _ _ (hneS _ _), hm1, w.read_other _ _ _ _ (hneS _ _)]; exact hmemS 3
  obtain ⟨c3, s4, r3, hp4, hif4, ⟨hs4, hpc4⟩, hpcO4, hm4, hh4, hc4⟩ := hPutPair 3 _ _ s3 hs3 hpc3 hp3 hif3 hcell3
    (k3_stage_put_load stScope src dst t hne.symm 3 s3.mem) rfl (k3ActiveNames_scoped src.val dst.val t.val)
  -- Barrier arrival
  have hfireArr : Fire (k3LaunchOf p w)
      { s4.toMachine with history := s4.history ++ [.segment (k3Thread src.val dst.val t.val) ∅ ∅] }
      ⟨k3Thread src.val dst.val t.val, SyncCut.half ⟨src.val, [dst.val]⟩ 3 0, .noValue⟩
      s4.mem s4.pending none := by
    dsimp [SyncCut.half, SyncCut.phaseObject]
    exact Fire.bump _ _ (Counter.value (k3LaunchOf p w).initialCount s4.trace (k3PhaseObj src.val dst.val))
      (fun _ => by simp [Machine.count?, Machine.trace, Occurrence.event?, k3PhaseObj, SyncCut.phaseObject])
  have rArr := k3_run_seg_fire (w := w) hargs hpc4 hif4 (hnoPF _ hp4 _) rfl
    (by simp [SyncCut.half, SyncCut.phaseObject, Event.AccessibleBy, Event.accesses, Bump.accesses])
    (k3_stage_send_sync_arr stScope src dst t s4.mem) hfireArr
  obtain ⟨hs5, h5Eq⟩ := k3Scope_const_cont (nextCur := k3SendSyncWaitCur stScope src.val dst.val t.val) (k3PhaseNames_scoped_1 src.val dst.val t.val) [none]
  refine ⟨_, _, run_trans (run_trans (run_trans (run_trans r0 r1) r2) r3) rArr, hp4, ?_,
    ⟨hs5, by dsimp only; rw [Function.update_self, h5Eq]⟩,
    fun b hb => by dsimp only; rw [Function.update_of_ne hb, hpcO4 b hb, hpcO3 b hb, hpcO2 b hb, hpcO1 b hb],
    fun q hreg => by
      have hneF : ∀ o, q ≠ bufAddr dst.val o := fun o heq => by subst heq; exact buf_ne_flag hreg
      rw [hm4, w.read_other _ _ _ _ (hneF _), hm3, w.read_other _ _ _ _ (hneF _),
          hm2, w.read_other _ _ _ _ (hneF _), hm1, w.read_other _ _ _ _ (hneF _)],
    fun r' off => by
      have hneB : ∀ j' : Fin 4, bufAddr r'.val (r'.val * 12 + off.val) ≠ bufAddr dst.val (src.val * 12 + (4 * t.val + j'.val)) := by
        intro j' heq; rw [bufAddr_eq_iff] at heq; have hneV : src.val ≠ dst.val := fun h => hne (Fin.ext h); omega
      rw [hm4, w.read_other _ _ _ _ (hneB 3), hm3, w.read_other _ _ _ _ (hneB 2),
          hm2, w.read_other _ _ _ _ (hneB 1), hm1, w.read_other _ _ _ _ (hneB 0)],
    ?_, ?_⟩
  · intro q ⟨tr, hpos, hdst⟩
    apply hif4 q ⟨tr, ?_, hdst⟩
    simpa [Transfer.pending, Machine.trace, Occurrence.event?, SyncCut.half] using hpos
  · intro o ho
    simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at ho
    rcases ho with ho | rfl | rfl
    · rcases hh4 o ho with ho | h; swap; exact Or.inr h
      rcases hh3 o ho with ho | h; swap; exact Or.inr h
      rcases hh2 o ho with ho | h; swap; exact Or.inr h
      exact hh1 o ho
    · exact Or.inr rfl
    · exact Or.inr rfl
  · have hstepC : Counter.value (k3LaunchOf p w).initialCount
        ({ mem := s4.mem,
           history := s4.history ++ [Occurrence.segment (k3Thread src.val dst.val t.val) ∅ ∅,
             Occurrence.issued (k3Thread src.val dst.val t.val)
               ⟨k3Thread src.val dst.val t.val, SyncCut.half ⟨src.val, [dst.val]⟩ 3 0, .noValue⟩],
           pending := s4.pending } : Machine).trace (k3PhaseObj src.val dst.val) =
        Counter.value (k3LaunchOf p w).initialCount s4.trace (k3PhaseObj src.val dst.val) + 1 := by
      simp [Counter.value, Machine.trace, List.filterMap_append, List.foldl_append, Occurrence.event?,
        SyncCut.half, k3PhaseObj, Event.bump?, SignalOp.apply]
    dsimp only; rw [hstepC, hc4, hc3, hc2, hc1]

/-- Helper: finish sender thread `t = 0` from `k3SendSyncWaitCur` (barrier wait + flag store + finish). -/
private theorem k3_run_sender_t0_finish {p : Program} {stScope : String} {sm : Dist.Mode}
    {w : CellWrites}
    (hargs : ∀ r pid t : Fin 3, k3ArgsOf? p r.val pid.val t.val = .ok (k3Args r.val pid.val t.val))
    (hmem : (stScope = "sys" ∧ sm = .atomic .sys .release) ∨ (stScope = "gpu" ∧ sm = .atomic .gpu .release))
    {src dst : Fin 3} {s3 : Config K3PC}
    (hpc : ∃ hs, s3.pc (k3Thread src.val dst.val 0) =
      some (.ready (K3PC.mk (k3Thread src.val dst.val 0) (.ok (k3SendSyncWaitCur stScope src.val dst.val 0)) hs)))
    (hp3 : s3.pending = []) (hif3 : ∀ q, ¬ InFlight s3.trace q)
    (hge3 : 3 ≤ Counter.value (k3LaunchOf p w).initialCount s3.trace (k3PhaseObj src.val dst.val)) :
    ∃ cs s5f, Run (k3LaunchOf p w) s3 cs s5f ∧
      s5f.mem = w.put s3.mem (flagAddr dst.val src.val) (.of .nat 11) ∧
      s5f.pending = [] ∧ (∀ q, ¬ InFlight s5f.trace q) ∧
      s5f.pc (k3Thread src.val dst.val 0) = none ∧
      (∀ a, a ≠ k3Thread src.val dst.val 0 → s5f.pc a = s3.pc a) ∧
      (∀ o ∈ s5f.history, o ∈ s3.history ∨ o.program? = some (k3Thread src.val dst.val 0)) ∧
      3 ≤ Counter.value (k3LaunchOf p w).initialCount s5f.trace (k3PhaseObj src.val dst.val) := by
  have hnoPF : ∀ m : Machine, m.pending = [] → ∀ x, ¬ PendingFence m x := by
    rintro m hp x (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> rw [hp] at ho <;> cases ho
  obtain ⟨hs3_0, hpc3_0'⟩ := hpc
  have rW0 := k3_run_seg_fire (w := w) hargs (r := src) (pid := dst) (t := 0) hpc3_0' hif3 (hnoPF _ hp3 _) rfl
    (by simp [SyncCut.half, SyncCut.phaseObject, Event.AccessibleBy, Event.accesses])
    (k3_stage_send_sync_wait stScope src dst 0 s3.mem)
    (by dsimp [SyncCut.half, SyncCut.phaseObject]; exact Fire.wait _ (k3PhaseObj src.val dst.val) .ge 3 (.atomic .cta .acquire) _ rfl (by
      simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil, Occurrence.event?, List.append_nil]; exact hge3))
  obtain ⟨hs4_0, h4_0Eq⟩ := k3Scope_const_cont (nextCur := k3AfterSyncCur stScope src.val dst.val 0) (k3Phase2Names_scoped src.val dst.val 0) [none]
  let h4 := s3.history ++ [Occurrence.segment (k3Thread src.val dst.val 0) ∅ ∅,
      Occurrence.issued (k3Thread src.val dst.val 0) ⟨k3Thread src.val dst.val 0, SyncCut.half ⟨src.val, [dst.val]⟩ 3 1, .noValue⟩]
  let s4 : Config K3PC :=
    { mem := s3.mem, history := h4, pending := s3.pending,
      pc := Function.update s3.pc (k3Thread src.val dst.val 0) (some (.ready (K3PC.mk (k3Thread src.val dst.val 0) (.ok (k3AfterSyncCur stScope src.val dst.val 0)) hs4_0))) }
  have rW0' : Run (k3LaunchOf p w) s3 [Choice.agent (k3Thread src.val dst.val 0), Choice.agent (k3Thread src.val dst.val 0)] s4 := by
    simpa only [s4, h4, h4_0Eq, SyncCut.phaseObject, k3PhaseObj, Fin.val_zero] using rW0
  have hif4 : ∀ q, ¬ InFlight s4.trace q := by
    intro q ⟨tr, hpos, hdst⟩
    apply hif3 q ⟨tr, ?_, hdst⟩
    simpa [s4, h4, Transfer.pending, Machine.trace, Occurrence.event?, SyncCut.half] using hpos
  have rSt0 := k3_run_seg_fire (w := w) hargs (s := s4) (r := src) (pid := dst) (t := 0)
    (Function.update_self _ _ _) hif4 (hnoPF s4.toMachine hp3 _) rfl
    (by intro _ q _ hq; simp [Event.accesses] at hq; rcases hq with ⟨-, rfl, -⟩; exact k3_accessible_flag _ _ _)
    (k3_stage_after_sync_t0 stScope sm hmem src dst s3.mem) (Fire.store _ _ _ _)
  obtain ⟨hs5_0, h5_0Eq⟩ := k3Scope_const_cont (nextCur := k3DoneCur src.val dst.val 0) (k3Phase2Names_scoped src.val dst.val 0) [none]
  let h5 := h4 ++ [Occurrence.segment (k3Thread src.val dst.val 0) ∅ ∅,
      Occurrence.issued (k3Thread src.val dst.val 0) ⟨k3Thread src.val dst.val 0, .access .store (flagAddr dst.val src.val) sm, .store (.of .nat 11)⟩]
  let s5 : Config K3PC :=
    { mem := w.put s3.mem (flagAddr dst.val src.val) (.of .nat 11), history := h5, pending := s3.pending,
      pc := Function.update s4.pc (k3Thread src.val dst.val 0) (some (.ready (K3PC.mk (k3Thread src.val dst.val 0) (.ok (k3DoneCur src.val dst.val 0)) hs5_0))) }
  have rSt0' : Run (k3LaunchOf p w) s4 [Choice.agent (k3Thread src.val dst.val 0), Choice.agent (k3Thread src.val dst.val 0)] s5 := by
    simpa only [s5, h5, s4, h5_0Eq, Fin.val_zero] using rSt0
  have rFin0 := k3_run_finish (w := w) hargs (s := s5) (r := src) (pid := dst) (t := 0)
    (Function.update_self _ _ _) (k3_stage_done src dst 0 _)
  let s5f : Config K3PC :=
    { mem := s5.mem, history := h5 ++ [Occurrence.segment (k3Thread src.val dst.val 0) ∅ ∅], pending := s3.pending,
      pc := Function.update s5.pc (k3Thread src.val dst.val 0) none }
  have rFin0' : Run (k3LaunchOf p w) s5 [Choice.agent (k3Thread src.val dst.val 0)] s5f := by
    simpa only [s5f, s5, Fin.val_zero] using rFin0
  refine ⟨_, s5f, run_trans (run_trans rW0' rSt0') rFin0', rfl, hp3, ?_,
    by dsimp only [s5f]; rw [Function.update_self],
    fun a ha => by dsimp only [s5f, s5, s4]; rw [Function.update_of_ne ha, Function.update_of_ne ha, Function.update_of_ne ha],
    ?_, ?_⟩
  · intro q ⟨tr, hpos, hdst⟩
    apply hif3 q ⟨tr, ?_, hdst⟩
    simpa [s5f, h5, h4, Transfer.pending, Machine.trace, Occurrence.event?, SyncCut.half] using hpos
  · intro o ho
    dsimp only [s5f, h5, h4] at ho
    simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at ho
    rcases ho with ((ho | rfl | rfl) | rfl | rfl) | rfl
    · exact Or.inl ho
    · exact Or.inr rfl
    · exact Or.inr rfl
    · exact Or.inr rfl
    · exact Or.inr rfl
    · exact Or.inr rfl
  · simp only [s5f, h5, h4, Counter.value, Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
      Occurrence.event?, List.foldl_append, List.foldl_nil, SyncCut.half, Event.bump?]
    exact hge3

/-- Helper: finish sender thread `t ≠ 0` from `k3SendSyncWaitCur` (barrier wait + finish). -/
private theorem k3_run_sender_tnz_finish {p : Program} {stScope : String} {w : CellWrites}
    (hargs : ∀ r pid t : Fin 3, k3ArgsOf? p r.val pid.val t.val = .ok (k3Args r.val pid.val t.val))
    {src dst t : Fin 3} (htnz : t.val ≠ 0) {s0 : Config K3PC}
    (hpc : ∃ hs, s0.pc (k3Thread src.val dst.val t.val) =
      some (.ready (K3PC.mk (k3Thread src.val dst.val t.val) (.ok (k3SendSyncWaitCur stScope src.val dst.val t.val)) hs)))
    (hp0 : s0.pending = []) (hif0 : ∀ q, ¬ InFlight s0.trace q)
    (hge0 : 3 ≤ Counter.value (k3LaunchOf p w).initialCount s0.trace (k3PhaseObj src.val dst.val)) :
    ∃ cs1 s1, Run (k3LaunchOf p w) s0 cs1 s1 ∧
      s1.mem = s0.mem ∧ s1.pending = [] ∧ (∀ q, ¬ InFlight s1.trace q) ∧
      s1.pc (k3Thread src.val dst.val t.val) = none ∧
      (∀ a, a ≠ k3Thread src.val dst.val t.val → s1.pc a = s0.pc a) ∧
      (∀ o ∈ s1.history, o ∈ s0.history ∨ o.program? = some (k3Thread src.val dst.val t.val)) ∧
      3 ≤ Counter.value (k3LaunchOf p w).initialCount s1.trace (k3PhaseObj src.val dst.val) := by
  have hnoPF : ∀ m : Machine, m.pending = [] → ∀ x, ¬ PendingFence m x := by
    rintro m hp x (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> rw [hp] at ho <;> cases ho
  obtain ⟨hs0, hpc0⟩ := hpc
  have rW := k3_run_seg_fire (w := w) hargs hpc0 hif0 (hnoPF _ hp0 _) rfl
    (by simp [SyncCut.half, SyncCut.phaseObject, Event.AccessibleBy, Event.accesses])
    (k3_stage_send_sync_wait stScope src dst t s0.mem)
    (by dsimp [SyncCut.half, SyncCut.phaseObject]; exact Fire.wait _ (k3PhaseObj src.val dst.val) .ge 3 (.atomic .cta .acquire) _ rfl (by
      simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil, Occurrence.event?, List.append_nil]; exact hge0))
  obtain ⟨hsA, hAEq⟩ := k3Scope_const_cont (nextCur := k3AfterSyncCur stScope src.val dst.val t.val) (k3Phase2Names_scoped src.val dst.val t.val) [none]
  let sA : Config K3PC :=
    { mem := s0.mem,
      history := s0.history ++ [Occurrence.segment (k3Thread src.val dst.val t.val) ∅ ∅,
        Occurrence.issued (k3Thread src.val dst.val t.val) ⟨k3Thread src.val dst.val t.val, SyncCut.half ⟨src.val, [dst.val]⟩ 3 1, .noValue⟩],
      pending := s0.pending,
      pc := Function.update s0.pc (k3Thread src.val dst.val t.val) (some (.ready (K3PC.mk (k3Thread src.val dst.val t.val) (.ok (k3AfterSyncCur stScope src.val dst.val t.val)) hsA))) }
  have rW' : Run (k3LaunchOf p w) s0 [Choice.agent (k3Thread src.val dst.val t.val), Choice.agent (k3Thread src.val dst.val t.val)] sA := by
    simpa only [sA, hAEq, SyncCut.phaseObject, k3PhaseObj] using rW
  have rF := k3_run_finish (w := w) hargs (s := sA)
    (Function.update_self _ _ _) (k3_stage_after_sync_tnz stScope src dst t htnz s0.mem)
  refine ⟨_, _, run_trans rW' rF, rfl, hp0, ?_, by dsimp only [sA]; rw [Function.update_self],
    fun a ha => by dsimp only [sA]; rw [Function.update_of_ne ha, Function.update_of_ne ha], ?_, ?_⟩
  · intro q ⟨tr, hpos, hdst⟩
    apply hif0 q ⟨tr, ?_, hdst⟩
    simpa [sA, Transfer.pending, Machine.trace, Occurrence.event?, SyncCut.half] using hpos
  · intro o ho; dsimp only [sA] at ho
    simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at ho
    rcases ho with (ho | rfl | rfl) | rfl
    · exact Or.inl ho
    · exact Or.inr rfl
    · exact Or.inr rfl
    · exact Or.inr rfl
  · simp only [sA, Counter.value, Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
      Occurrence.event?, List.foldl_append, List.foldl_nil, SyncCut.half, Event.bump?]
    exact hge0

/-- Run an entire sender CTA `(src, dst)` (`src ≠ dst`, all 3 threads) from `k3InitCur` to `none`! -/
private theorem k3_run_sender_cta {p : Program} {stScope waitScope waitSem : String} {sm : Dist.Mode}
    {w : CellWrites}
    (hargs : ∀ r pid t : Fin 3, k3ArgsOf? p r.val pid.val t.val = .ok (k3Args r.val pid.val t.val))
    (hmem : (stScope = "sys" ∧ sm = .atomic .sys .release) ∨ (stScope = "gpu" ∧ sm = .atomic .gpu .release))
    {src dst : Fin 3} (hne : src ≠ dst) {init : DistState} (hin : K3Inputs init)
    {s : Config K3PC}
    (hpc : ∀ t : Fin 3, ∃ hs, s.pc (k3Thread src.val dst.val t.val) =
      some (.ready (K3PC.mk (k3Thread src.val dst.val t.val) (.ok (k3InitCur stScope waitScope waitSem src.val dst.val t.val)) hs)))
    (hmemS : ∀ r' : Fin 3, ∀ off : Fin 12,
      s.mem.cell (bufAddr r'.val (r'.val * 12 + off.val)) = init.cell (bufAddr r'.val (r'.val * 12 + off.val)))
    (hpend : s.pending = []) (hnoIF : ∀ q, ¬ InFlight s.trace q) :
    ∃ cs u, Run (k3LaunchOf p w) s cs u ∧
      u.pending = [] ∧ (∀ q, ¬ InFlight u.trace q) ∧
      (∀ t : Fin 3, u.pc (k3Thread src.val dst.val t.val) = none) ∧
      (∀ a, (∀ t : Fin 3, a ≠ k3Thread src.val dst.val t.val) → u.pc a = s.pc a) ∧
      u.mem.cell (flagAddr dst.val src.val) = .of .nat 11 ∧
      (∀ q, q.region = bufReg `symm_flag → q ≠ flagAddr dst.val src.val → u.mem.cell q = s.mem.cell q) ∧
      (∀ r' : Fin 3, ∀ off : Fin 12,
        u.mem.cell (bufAddr r'.val (r'.val * 12 + off.val)) = init.cell (bufAddr r'.val (r'.val * 12 + off.val))) ∧
      (∀ o ∈ u.history, o ∈ s.history ∨ ∃ t : Fin 3, o.program? = some (k3Thread src.val dst.val t.val)) := by
  obtain ⟨_, s1, r1, hp1, hif1, hpc1_0, hpcO1, hfl1, hms1, hh1, hc1⟩ :=
    k3_run_sender_to_arr (w := w) (t := 0) hargs hne hin (hpc 0) (fun j => hmemS src ⟨4 * 0 + j.val, by omega⟩) hpend hnoIF
  obtain ⟨_, s2, r2, hp2, hif2, hpc2_1, hpcO2, hfl2, hms2, hh2, hc2⟩ :=
    k3_run_sender_to_arr (w := w) (t := 1) hargs hne hin (by rw [hpcO1 _ (by simp [k3Thread_eq_iff])]; exact hpc 1)
      (fun j => by simpa [Fin.val_one] using (hms1 src ⟨4 * 1 + j.val, by omega⟩).trans (hmemS src ⟨4 * 1 + j.val, by omega⟩)) hp1 hif1
  obtain ⟨_, s3, r3, hp3, hif3, hpc3_2, hpcO3, hfl3, hms3, hh3, hc3⟩ :=
    k3_run_sender_to_arr (w := w) (t := 2) hargs hne hin
      (by rw [hpcO2 _ (by simp [k3Thread_eq_iff]), hpcO1 _ (by simp [k3Thread_eq_iff])]; exact hpc 2)
      (fun j => by simpa [Fin.val_two] using ((hms2 src ⟨4 * 2 + j.val, by omega⟩).trans (hms1 src ⟨4 * 2 + j.val, by omega⟩)).trans (hmemS src ⟨4 * 2 + j.val, by omega⟩)) hp2 hif2
  have hge3 : 3 ≤ Counter.value (k3LaunchOf p w).initialCount s3.trace (k3PhaseObj src.val dst.val) := by
    rw [hc3, hc2, hc1]; omega
  obtain ⟨_, s5f, r5f, hm5f, hp5f, hif5f, hpc5_0, hpc5O, hh5f, hge5f⟩ :=
    k3_run_sender_t0_finish (w := w) hargs hmem (by rw [hpcO3 _ (by simp [k3Thread_eq_iff]), hpcO2 _ (by simp [k3Thread_eq_iff])]; exact hpc1_0) hp3 hif3 hge3
  obtain ⟨_, s6, r6, hm6, hp6, hif6, hpc6_1, hpcO6, hh6, hge6⟩ :=
    k3_run_sender_tnz_finish (w := w) (t := 1) hargs (by decide) (by rw [hpc5O _ (by simp [k3Thread_eq_iff]), hpcO3 _ (by simp [k3Thread_eq_iff])]; exact hpc2_1) hp5f hif5f hge5f
  obtain ⟨_, s7, r7, hm7, hp7, hif7, hpc7_2, hpcO7, hh7, _⟩ :=
    k3_run_sender_tnz_finish (w := w) (t := 2) hargs (by decide) (by rw [hpcO6 _ (by simp [k3Thread_eq_iff]), hpc5O _ (by simp [k3Thread_eq_iff])]; exact hpc3_2) hp6 hif6 hge6
  have hmEq : s7.mem = w.put s3.mem (flagAddr dst.val src.val) (.of .nat 11) := by rw [hm7, hm6, hm5f]
  refine ⟨_, s7, run_trans (run_trans (run_trans r1 r2) r3) (run_trans (run_trans r5f r6) r7), hp7, hif7, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro t; fin_cases t
    · rw [hpcO7 _ (by simp [k3Thread_eq_iff]), hpcO6 _ (by simp [k3Thread_eq_iff])]; exact hpc5_0
    · rw [hpcO7 _ (by simp [k3Thread_eq_iff])]; exact hpc6_1
    · exact hpc7_2
  · intro a hneA
    have h0 := hneA 0; simp only [Fin.val_zero] at h0
    rw [hpcO7 a (hneA 2), hpcO6 a (hneA 1), hpc5O a h0,
        hpcO3 a (hneA 2), hpcO2 a (hneA 1), hpcO1 a (hneA 0)]
  · rw [hmEq, w.read_same]
  · intro q hreg hneQ
    rw [hmEq, w.read_other _ _ _ _ hneQ, hfl3 q hreg, hfl2 q hreg, hfl1 q hreg]
  · intro r' off
    rw [hmEq, w.read_other _ _ _ _ (bufAddr_ne_flagAddr _ _ _ _), hms3 r' off, hms2 r' off, hms1 r' off, hmemS r' off]
  · intro o ho
    rcases hh7 o ho with ho | h; swap; exact Or.inr ⟨2, h⟩
    rcases hh6 o ho with ho | h; swap; exact Or.inr ⟨1, h⟩
    rcases hh5f o ho with ho | h; swap; exact Or.inr ⟨0, h⟩
    rcases hh3 o ho with ho | h; swap; exact Or.inr ⟨2, h⟩
    rcases hh2 o ho with ho | h; swap; exact Or.inr ⟨1, h⟩
    rcases hh1 o ho with ho | h; swap; exact Or.inr ⟨0, h⟩
    exact Or.inl ho

/-- Run an entire waiter CTA `(r, r)` (all 3 threads) from `k3InitCur` to `none` once all remote flags on `r` are `11`! -/
private theorem k3_run_waiter_cta {p : Program} {stScope waitScope waitSem : String} {wm : Dist.Mode}
    {w : CellWrites}
    (hargs : ∀ r pid t : Fin 3, k3ArgsOf? p r.val pid.val t.val = .ok (k3Args r.val pid.val t.val))
    (hwait : (waitScope = "sys" ∧ waitSem = "acquire" ∧ wm = .atomic .sys .acquire) ∨
             (waitScope = "gpu" ∧ waitSem = "acquire" ∧ wm = .atomic .gpu .acquire) ∨
             (waitScope = "sys" ∧ waitSem = "volatile" ∧ wm = .plain))
    {r : Fin 3} {s : Config K3PC}
    (hpc : ∀ t : Fin 3, ∃ hs, s.pc (k3Thread r.val r.val t.val) =
      some (.ready (K3PC.mk (k3Thread r.val r.val t.val) (.ok (k3InitCur stScope waitScope waitSem r.val r.val t.val)) hs)))
    (hflags : ∀ t : Fin 3, t ≠ r → s.mem.cell (flagAddr r.val t.val) = .of .nat 11)
    (hpend : s.pending = []) (hnoIF : ∀ q, ¬ InFlight s.trace q) :
    ∃ cs u, Run (k3LaunchOf p w) s cs u ∧
      u.pending = [] ∧ (∀ q, ¬ InFlight u.trace q) ∧
      (∀ t : Fin 3, u.pc (k3Thread r.val r.val t.val) = none) ∧
      (∀ a, (∀ t : Fin 3, a ≠ k3Thread r.val r.val t.val) → u.pc a = s.pc a) ∧
      u.mem = s.mem := by
  have hnoPF : ∀ m : Machine, m.pending = [] → ∀ x, ¬ PendingFence m x := by
    rintro m hp x (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> rw [hp] at ho <;> cases ho
  -- Helper: run one waiter thread `t` to its barrier arrival (`k3WaitSyncWaitCur`)
  have hToArr : ∀ (t : Fin 3) (s0 : Config K3PC),
      (∃ hs, s0.pc (k3Thread r.val r.val t.val) =
        some (.ready (K3PC.mk (k3Thread r.val r.val t.val) (.ok (k3InitCur stScope waitScope waitSem r.val r.val t.val)) hs))) →
      s0.mem = s.mem → s0.pending = [] → (∀ q, ¬ InFlight s0.trace q) →
      ∃ cs1 s1, Run (k3LaunchOf p w) s0 cs1 s1 ∧
        s1.mem = s.mem ∧ s1.pending = [] ∧ (∀ q, ¬ InFlight s1.trace q) ∧
        (∃ hs1, s1.pc (k3Thread r.val r.val t.val) =
          some (.ready (K3PC.mk (k3Thread r.val r.val t.val) (.ok (k3WaitSyncWaitCur r.val r.val t.val)) hs1))) ∧
        (∀ a, a ≠ k3Thread r.val r.val t.val → s1.pc a = s0.pc a) ∧
        Counter.value (k3LaunchOf p w).initialCount s1.trace (k3PhaseObj r.val r.val) =
          Counter.value (k3LaunchOf p w).initialCount s0.trace (k3PhaseObj r.val r.val) + 1 := by
    intro t s0 ⟨hs0, hpc0⟩ hm0 hp0 hif0
    by_cases htr : t = r
    · subst htr
      have hfireA : Fire (k3LaunchOf p w)
          { s0.toMachine with history := s0.history ++ [.segment (k3Thread t.val t.val t.val) ∅ ∅] }
          ⟨k3Thread t.val t.val t.val, SyncCut.half ⟨t.val, [t.val]⟩ 3 0, .noValue⟩
          s0.mem s0.pending none := by
        dsimp [SyncCut.half, SyncCut.phaseObject]
        exact Fire.bump _ _ (Counter.value (k3LaunchOf p w).initialCount s0.trace (k3PhaseObj t.val t.val))
          (fun _ => by simp [Machine.count?, Machine.trace, Occurrence.event?, k3PhaseObj, SyncCut.phaseObject])
      have rA := k3_run_seg_fire (w := w) hargs hpc0 hif0 (hnoPF _ hp0 _) rfl
        (by simp [SyncCut.half, SyncCut.phaseObject, Event.AccessibleBy, Event.accesses, Bump.accesses])
        (k3_stage_init_waiter_self stScope waitScope waitSem t s0.mem) hfireA
      obtain ⟨hs1, h1Eq⟩ := k3Scope_const_cont (nextCur := k3WaitSyncWaitCur t.val t.val t.val) (k3PhaseNames_scoped_1 t.val t.val t.val) [none]
      refine ⟨_, _, rA, hm0, hp0, ?_, ⟨hs1, by dsimp only; rw [Function.update_self, h1Eq]⟩,
        fun a ha => by dsimp only; exact Function.update_of_ne ha _ _, ?_⟩
      · intro q ⟨tr, hpos, hdst⟩
        apply hif0 q ⟨tr, ?_, hdst⟩
        simpa [Transfer.pending, Machine.trace, Occurrence.event?, SyncCut.half] using hpos
      · simp [Counter.value, Machine.trace, List.filterMap_append, List.foldl_append, Occurrence.event?,
          SyncCut.half, k3PhaseObj, Event.bump?, SignalOp.apply]
    · have rW := k3_run_seg_fire (w := w) hargs hpc0 hif0 (hnoPF _ hp0 _) rfl
        (by intro _ q _ hq; simp [Event.accesses] at hq; rcases hq with ⟨-, rfl, -⟩; exact k3_accessible_flag _ _ _)
        (k3_stage_init_waiter_active stScope waitScope waitSem wm hwait r t htr s0.mem)
        (Fire.wait _ (.word (flagAddr r.val t.val)) .eq 11 wm 11 (by simp [Machine.count?, hm0, hflags t htr]) rfl)
      obtain ⟨hsMid, hmidEq⟩ := k3Scope_const_cont (nextCur := k3WaitSyncArrCur r.val r.val t.val) (k3ActiveNames_scoped r.val r.val t.val) [some (.of .nat 11)]
      let sM : Config K3PC :=
        { mem := s0.mem,
          history := s0.history ++ [Occurrence.segment (k3Thread r.val r.val t.val) ∅ ∅,
            Occurrence.issued (k3Thread r.val r.val t.val) ⟨k3Thread r.val r.val t.val, .wait (.word (flagAddr r.val t.val)) .eq 11 wm, .noValue⟩],
          pending := s0.pending,
          pc := Function.update s0.pc (k3Thread r.val r.val t.val) (some (.ready (K3PC.mk (k3Thread r.val r.val t.val) (.ok (k3WaitSyncArrCur r.val r.val t.val)) hsMid))) }
      have rW' : Run (k3LaunchOf p w) s0 [Choice.agent (k3Thread r.val r.val t.val), Choice.agent (k3Thread r.val r.val t.val)] sM := by
        simpa only [sM, hmidEq] using rW
      have hifM : ∀ q, ¬ InFlight sM.trace q := by
        intro q ⟨tr, hpos, hdst⟩
        apply hif0 q ⟨tr, ?_, hdst⟩
        simpa [sM, Transfer.pending, Machine.trace, Occurrence.event?] using hpos
      have hfireA : Fire (k3LaunchOf p w)
          { sM.toMachine with history := sM.history ++ [.segment (k3Thread r.val r.val t.val) ∅ ∅] }
          ⟨k3Thread r.val r.val t.val, SyncCut.half ⟨r.val, [r.val]⟩ 3 0, .noValue⟩
          s0.mem s0.pending none := by
        dsimp [SyncCut.half, SyncCut.phaseObject]
        exact Fire.bump _ _ (Counter.value (k3LaunchOf p w).initialCount sM.trace (k3PhaseObj r.val r.val))
          (fun _ => by simp [Machine.count?, Machine.trace, Occurrence.event?, k3PhaseObj, SyncCut.phaseObject])
      have rA := k3_run_seg_fire (w := w) hargs (s := sM)
        (Function.update_self _ _ _) hifM (hnoPF sM.toMachine hp0 _) rfl
        (by simp [SyncCut.half, SyncCut.phaseObject, Event.AccessibleBy, Event.accesses, Bump.accesses])
        (k3_stage_wait_sync_arr r r t s0.mem) hfireA
      obtain ⟨hs1, h1Eq⟩ := k3Scope_const_cont (nextCur := k3WaitSyncWaitCur r.val r.val t.val) (k3PhaseNames_scoped_1 r.val r.val t.val) [none]
      refine ⟨_, _, run_trans rW' rA, hm0, hp0, ?_, ⟨hs1, by dsimp only; rw [Function.update_self, h1Eq]⟩,
        fun a ha => by simp [sM, Function.update_of_ne ha], ?_⟩
      · intro q ⟨tr, hpos, hdst⟩
        apply hifM q ⟨tr, ?_, hdst⟩
        simpa [Transfer.pending, Machine.trace, Occurrence.event?, SyncCut.half] using hpos
      · simp [sM, Counter.value, Machine.trace, List.filterMap_append, List.foldl_append, Occurrence.event?,
          SyncCut.half, k3PhaseObj, Event.bump?, SignalOp.apply]
  -- Helper: finish one waiter thread `t` from `k3WaitSyncWaitCur` once `Counter.value ≥ 3`
  have hFromWait : ∀ (t : Fin 3) (s0 : Config K3PC),
      (∃ hs, s0.pc (k3Thread r.val r.val t.val) =
        some (.ready (K3PC.mk (k3Thread r.val r.val t.val) (.ok (k3WaitSyncWaitCur r.val r.val t.val)) hs))) →
      s0.mem = s.mem → s0.pending = [] → (∀ q, ¬ InFlight s0.trace q) →
      3 ≤ Counter.value (k3LaunchOf p w).initialCount s0.trace (k3PhaseObj r.val r.val) →
      ∃ cs1 s1, Run (k3LaunchOf p w) s0 cs1 s1 ∧
        s1.mem = s.mem ∧ s1.pending = [] ∧ (∀ q, ¬ InFlight s1.trace q) ∧
        s1.pc (k3Thread r.val r.val t.val) = none ∧
        (∀ a, a ≠ k3Thread r.val r.val t.val → s1.pc a = s0.pc a) ∧
        3 ≤ Counter.value (k3LaunchOf p w).initialCount s1.trace (k3PhaseObj r.val r.val) := by
    intro t s0 ⟨hs0, hpc0⟩ hm0 hp0 hif0 hge0
    have rW := k3_run_seg_fire (w := w) hargs hpc0 hif0 (hnoPF _ hp0 _) rfl
      (by simp [SyncCut.half, SyncCut.phaseObject, Event.AccessibleBy, Event.accesses])
      (k3_stage_wait_sync_wait r r t s0.mem)
      (by dsimp [SyncCut.half, SyncCut.phaseObject]; exact Fire.wait _ (k3PhaseObj r.val r.val) .ge 3 (.atomic .cta .acquire) _ rfl (by
        simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil, Occurrence.event?, List.append_nil]; exact hge0))
    obtain ⟨hsD, hDEq⟩ := k3Scope_const_cont (nextCur := k3DoneCur r.val r.val t.val) (k3Phase2Names_scoped r.val r.val t.val) [none]
    let sD : Config K3PC :=
      { mem := s0.mem,
        history := s0.history ++ [Occurrence.segment (k3Thread r.val r.val t.val) ∅ ∅,
          Occurrence.issued (k3Thread r.val r.val t.val) ⟨k3Thread r.val r.val t.val, SyncCut.half ⟨r.val, [r.val]⟩ 3 1, .noValue⟩],
        pending := s0.pending,
        pc := Function.update s0.pc (k3Thread r.val r.val t.val) (some (.ready (K3PC.mk (k3Thread r.val r.val t.val) (.ok (k3DoneCur r.val r.val t.val)) hsD))) }
    have rW' : Run (k3LaunchOf p w) s0 [Choice.agent (k3Thread r.val r.val t.val), Choice.agent (k3Thread r.val r.val t.val)] sD := by
      simpa only [sD, hDEq, SyncCut.phaseObject, k3PhaseObj] using rW
    have rF := k3_run_finish (w := w) hargs (s := sD)
      (Function.update_self _ _ _) (k3_stage_done r r t s0.mem)
    refine ⟨_, _, run_trans rW' rF, hm0, hp0, ?_, by simp [sD, Function.update_self],
      fun a ha => by simp [sD, Function.update_of_ne ha], ?_⟩
    · intro q ⟨tr, hpos, hdst⟩
      apply hif0 q ⟨tr, ?_, hdst⟩
      simpa [sD, Transfer.pending, Machine.trace, Occurrence.event?, SyncCut.half] using hpos
    · simp only [sD, Counter.value, Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
        Occurrence.event?, List.foldl_append, List.foldl_nil, SyncCut.half, Event.bump?]
      exact hge0
  obtain ⟨_, s1, r1, hm1, hp1, hif1, hpc1_0, hpcO1, hc1⟩ := hToArr 0 s (hpc 0) rfl hpend hnoIF
  obtain ⟨_, s2, r2, hm2, hp2, hif2, hpc2_1, hpcO2, hc2⟩ := hToArr 1 s1 (by rw [hpcO1 _ (by simp [k3Thread_eq_iff])]; exact hpc 1) hm1 hp1 hif1
  obtain ⟨_, s3, r3, hm3, hp3, hif3, hpc3_2, hpcO3, hc3⟩ := hToArr 2 s2 (by rw [hpcO2 _ (by simp [k3Thread_eq_iff]), hpcO1 _ (by simp [k3Thread_eq_iff])]; exact hpc 2) hm2 hp2 hif2
  have hge3 : 3 ≤ Counter.value (k3LaunchOf p w).initialCount s3.trace (k3PhaseObj r.val r.val) := by
    rw [hc3, hc2, hc1]; omega
  obtain ⟨_, s4, r4, hm4, hp4, hif4, hpc4_0, hpcO4, hge4⟩ := hFromWait 0 s3 (by rw [hpcO3 _ (by simp [k3Thread_eq_iff]), hpcO2 _ (by simp [k3Thread_eq_iff])]; exact hpc1_0) hm3 hp3 hif3 hge3
  obtain ⟨_, s5, r5, hm5, hp5, hif5, hpc5_1, hpcO5, hge5⟩ := hFromWait 1 s4 (by rw [hpcO4 _ (by simp [k3Thread_eq_iff]), hpcO3 _ (by simp [k3Thread_eq_iff])]; exact hpc2_1) hm4 hp4 hif4 hge4
  obtain ⟨_, s6, r6, hm6, hp6, hif6, hpc6_2, hpcO6, _⟩ := hFromWait 2 s5 (by rw [hpcO5 _ (by simp [k3Thread_eq_iff]), hpcO4 _ (by simp [k3Thread_eq_iff])]; exact hpc3_2) hm5 hp5 hif5 hge5
  refine ⟨_, s6, run_trans (run_trans (run_trans r1 r2) r3) (run_trans (run_trans r4 r5) r6), hp6, hif6, ?_, ?_, hm6⟩
  · intro t; fin_cases t
    · rw [hpcO6 _ (by simp [k3Thread_eq_iff]), hpcO5 _ (by simp [k3Thread_eq_iff])]; exact hpc4_0
    · rw [hpcO6 _ (by simp [k3Thread_eq_iff])]; exact hpc5_1
    · exact hpc6_2
  · intro a hneA
    rw [hpcO6 a (hneA 2), hpcO5 a (hneA 1), hpcO4 a (hneA 0), hpcO3 a (hneA 2), hpcO2 a (hneA 1), hpcO1 a (hneA 0)]

/-- **Main K3 S4 Correctness Theorem:** The shared-frontend K3 launch (`k3Launch w`, lowered
directly from `References.K3AllGatherPush1D.program` via `Program.bind` + `ScaleArgs.ofProgram` +
`Program.threadBody` + `Nested.threadLaunchWithPutBlock`) satisfies `ImplementsAll` against
`K3Result ∧ K3Flags` (matching S7 `allGather`) and `Completes` for every `CellWrites` and every
`K3FreshFlags init ∧ K3Inputs init`. -/
theorem k3_implementsAll_completes (w : CellWrites) (init : DistState)
    (hfresh : K3FreshFlags init) (hin : K3Inputs init) :
    ImplementsAll (k3Launch w) init (fun f => K3Result init f.mem ∧ K3Flags f.mem) ∧
    Completes (k3Launch w) init := by
  have hsound := k3_soundLaunch w
  have hdrf := k3_drf w init
  -- Constructive completing run: all 6 sender CTAs, then all 3 waiter CTAs!
  have hcomp : ∃ cs f, Run (k3Launch w) ((k3Launch w).initial init) cs f ∧ Complete f := by
    let s0 := (k3Launch w).initial init
    have hp0 : s0.pending = [] := rfl
    have hif0 : ∀ q, ¬ InFlight s0.trace q :=
    not_inFlight_of_no_initiate (fun _ hm => by simp [s0, Launch.initial, Machine.trace] at hm)
    have hinitPC : ∀ r pid t : Fin 3, ∃ hs, s0.pc (k3Thread r.val pid.val t.val) =
        some (.ready (K3PC.mk (k3Thread r.val pid.val t.val) (.ok (k3InitCur "sys" "sys" "acquire" r.val pid.val t.val)) hs)) := by
      intro r pid t
      refine ⟨fun _ hc => by cases hc; exact k3InitNames_scoped r.val pid.val t.val, ?_⟩
      simp [s0, Launch.initial, k3Launch, k3LaunchOf_start_eq (k3Start_repaired w) r pid t]
    have hneCta : ∀ {r1 p1 r2 p2 : Fin 3} (h : r1 ≠ r2 ∨ p1 ≠ p2) (t1 t2 : Fin 3),
        k3Thread r1.val p1.val t1.val ≠ k3Thread r2.val p2.val t2.val := by
      intro r1 p1 r2 p2 h t1 t2 heq; rw [k3Thread_eq_iff] at heq
      rcases h with h1 | h2
      · exact h1 (Fin.ext heq.1)
      · exact h2 (Fin.ext heq.2.1)
    have hS : ∀ {s : Config K3PC} {src dst : Fin 3}, src ≠ dst →
        (∀ t : Fin 3, ∃ hs, s.pc (k3Thread src.val dst.val t.val) =
          some (.ready (K3PC.mk (k3Thread src.val dst.val t.val) (.ok (k3InitCur "sys" "sys" "acquire" src.val dst.val t.val)) hs))) →
        (∀ r' : Fin 3, ∀ off : Fin 12, s.mem.cell (bufAddr r'.val (r'.val * 12 + off.val)) = init.cell (bufAddr r'.val (r'.val * 12 + off.val))) →
        s.pending = [] → (∀ q, ¬ InFlight s.trace q) →
        ∃ cs u, Run (k3Launch w) s cs u ∧ u.pending = [] ∧ (∀ q, ¬ InFlight u.trace q) ∧
          (∀ t : Fin 3, u.pc (k3Thread src.val dst.val t.val) = none) ∧
          (∀ a, (∀ t : Fin 3, a ≠ k3Thread src.val dst.val t.val) → u.pc a = s.pc a) ∧
          u.mem.cell (flagAddr dst.val src.val) = .of .nat 11 ∧
          (∀ q, q.region = bufReg `symm_flag → q ≠ flagAddr dst.val src.val → u.mem.cell q = s.mem.cell q) ∧
          (∀ r' : Fin 3, ∀ off : Fin 12, u.mem.cell (bufAddr r'.val (r'.val * 12 + off.val)) = init.cell (bufAddr r'.val (r'.val * 12 + off.val))) ∧
          (∀ o ∈ u.history, o ∈ s.history ∨ ∃ t : Fin 3, o.program? = some (k3Thread src.val dst.val t.val)) :=
      fun hne hpc hms hp hif => k3_run_sender_cta (p := k3Spec) (sm := .atomic .sys .release) k3Args_ofProgram (Or.inl ⟨rfl, rfl⟩) hne hin hpc hms hp hif
    obtain ⟨_, s1, r1, hp1, hif1, hd1, ho1, hf1, hfo1, hm1, _⟩ := hS (src := 0) (dst := 1) (by decide) (hinitPC 0 1) (fun _ _ => rfl) hp0 hif0
    obtain ⟨_, s2, r2, hp2, hif2, hd2, ho2, hf2, hfo2, hm2, _⟩ := hS (src := 0) (dst := 2) (by decide) (fun t => by rw [ho1 _ (hneCta (Or.inr (by decide)) t)]; exact hinitPC 0 2 t) hm1 hp1 hif1
    obtain ⟨_, s3, r3, hp3, hif3, hd3, ho3, hf3, hfo3, hm3, _⟩ := hS (src := 1) (dst := 0) (by decide) (fun t => by rw [ho2 _ (hneCta (Or.inl (by decide)) t), ho1 _ (hneCta (Or.inl (by decide)) t)]; exact hinitPC 1 0 t) hm2 hp2 hif2
    obtain ⟨_, s4, r4, hp4, hif4, hd4, ho4, hf4, hfo4, hm4, _⟩ := hS (src := 1) (dst := 2) (by decide) (fun t => by rw [ho3 _ (hneCta (Or.inr (by decide)) t), ho2 _ (hneCta (Or.inl (by decide)) t), ho1 _ (hneCta (Or.inl (by decide)) t)]; exact hinitPC 1 2 t) hm3 hp3 hif3
    obtain ⟨_, s5, r5, hp5, hif5, hd5, ho5, hf5, hfo5, hm5, _⟩ := hS (src := 2) (dst := 0) (by decide) (fun t => by rw [ho4 _ (hneCta (Or.inl (by decide)) t), ho3 _ (hneCta (Or.inl (by decide)) t), ho2 _ (hneCta (Or.inl (by decide)) t), ho1 _ (hneCta (Or.inl (by decide)) t)]; exact hinitPC 2 0 t) hm4 hp4 hif4
    obtain ⟨_, s6, r6, hp6, hif6, hd6, ho6, hf6, hfo6, _, _⟩ := hS (src := 2) (dst := 1) (by decide) (fun t => by rw [ho5 _ (hneCta (Or.inr (by decide)) t), ho4 _ (hneCta (Or.inl (by decide)) t), ho3 _ (hneCta (Or.inl (by decide)) t), ho2 _ (hneCta (Or.inl (by decide)) t), ho1 _ (hneCta (Or.inl (by decide)) t)]; exact hinitPC 2 1 t) hm5 hp5 hif5
    have hflAll : ∀ dst src : Fin 3, dst ≠ src → s6.mem.cell (flagAddr dst.val src.val) = .of .nat 11 := by
      intro dst src hne
      have hneF : ∀ {r1 o1 r2 o2 : Nat}, (r1 ≠ r2 ∨ o1 ≠ o2) → flagAddr r1 o1 ≠ flagAddr r2 o2 := by
        intro r1 o1 r2 o2 h heq; rw [flagAddr_eq_iff] at heq; rcases h with h1 | h2; exact h1 heq.1; exact h2 heq.2
      fin_cases dst <;> fin_cases src <;> first
        | exact absurd rfl hne
        | (rw [hfo6 _ rfl (hneF (by decide)), hfo5 _ rfl (hneF (by decide)), hfo4 _ rfl (hneF (by decide)), hfo3 _ rfl (hneF (by decide)), hfo2 _ rfl (hneF (by decide))]; exact hf1)
        | (rw [hfo6 _ rfl (hneF (by decide)), hfo5 _ rfl (hneF (by decide)), hfo4 _ rfl (hneF (by decide)), hfo3 _ rfl (hneF (by decide))]; exact hf2)
        | (rw [hfo6 _ rfl (hneF (by decide)), hfo5 _ rfl (hneF (by decide)), hfo4 _ rfl (hneF (by decide))]; exact hf3)
        | (rw [hfo6 _ rfl (hneF (by decide)), hfo5 _ rfl (hneF (by decide))]; exact hf4)
        | (rw [hfo6 _ rfl (hneF (by decide))]; exact hf5)
        | exact hf6
    have hWPC : ∀ r t : Fin 3, ∃ hs, s6.pc (k3Thread r.val r.val t.val) =
        some (.ready (K3PC.mk (k3Thread r.val r.val t.val) (.ok (k3InitCur "sys" "sys" "acquire" r.val r.val t.val)) hs)) := by
      intro r t
      have hneS : ∀ (src dst : Fin 3), src ≠ dst → ∀ u : Fin 3, k3Thread r.val r.val t.val ≠ k3Thread src.val dst.val u.val := by
        intro src dst hne u heq; rw [k3Thread_eq_iff] at heq; exact hne (Fin.ext (heq.1.symm.trans heq.2.1))
      rw [ho6 _ (hneS 2 1 (by decide)), ho5 _ (hneS 2 0 (by decide)), ho4 _ (hneS 1 2 (by decide)),
          ho3 _ (hneS 1 0 (by decide)), ho2 _ (hneS 0 2 (by decide)), ho1 _ (hneS 0 1 (by decide))]
      exact hinitPC r r t
    obtain ⟨_, s7, r7, hp7, hif7, hd7, ho7, hm7⟩ :=
      k3_run_waiter_cta (p := k3Spec) (wm := .atomic .sys .acquire) k3Args_ofProgram (Or.inl ⟨rfl, rfl, rfl⟩) (r := 0) (hWPC 0) (fun t ht => hflAll 0 t ht.symm) hp6 hif6
    obtain ⟨_, s8, r8, hp8, hif8, hd8, ho8, hm8⟩ :=
      k3_run_waiter_cta (p := k3Spec) (wm := .atomic .sys .acquire) k3Args_ofProgram (Or.inl ⟨rfl, rfl, rfl⟩) (r := 1)
        (fun t => by rw [ho7 _ (hneCta (Or.inl (by decide)) t)]; exact hWPC 1 t)
        (fun t ht => by rw [hm7]; exact hflAll 1 t ht.symm) hp7 hif7
    obtain ⟨_, s9, r9, hp9, _, hd9, ho9, _⟩ :=
      k3_run_waiter_cta (p := k3Spec) (wm := .atomic .sys .acquire) k3Args_ofProgram (Or.inl ⟨rfl, rfl, rfl⟩) (r := 2)
        (fun t => by rw [ho8 _ (hneCta (Or.inl (by decide)) t), ho7 _ (hneCta (Or.inl (by decide)) t)]; exact hWPC 2 t)
        (fun t ht => by rw [hm8, hm7]; exact hflAll 2 t ht.symm) hp8 hif8
    have hrun := run_trans (run_trans (run_trans (run_trans (run_trans r1 r2) r3) r4) r5)
      (run_trans r6 (run_trans (run_trans r7 r8) r9))
    refine ⟨_, s9, hrun, ?_, by rw [hp9]; intro o ho; cases ho⟩
    intro a
    by_cases hth : ∃ r pid t : Fin 3, a = k3Thread r.val pid.val t.val
    · obtain ⟨r, pid, t, rfl⟩ := hth
      fin_cases r <;> fin_cases pid
      · rw [ho9 _ (hneCta (Or.inl (by decide)) t), ho8 _ (hneCta (Or.inl (by decide)) t)]; exact hd7 t
      · rw [ho9 _ (hneCta (Or.inl (by decide)) t), ho8 _ (hneCta (Or.inl (by decide)) t), ho7 _ (hneCta (Or.inr (by decide)) t),
            ho6 _ (hneCta (Or.inl (by decide)) t), ho5 _ (hneCta (Or.inl (by decide)) t), ho4 _ (hneCta (Or.inl (by decide)) t),
            ho3 _ (hneCta (Or.inl (by decide)) t), ho2 _ (hneCta (Or.inr (by decide)) t)]; exact hd1 t
      · rw [ho9 _ (hneCta (Or.inl (by decide)) t), ho8 _ (hneCta (Or.inl (by decide)) t), ho7 _ (hneCta (Or.inr (by decide)) t),
            ho6 _ (hneCta (Or.inl (by decide)) t), ho5 _ (hneCta (Or.inl (by decide)) t), ho4 _ (hneCta (Or.inl (by decide)) t),
            ho3 _ (hneCta (Or.inl (by decide)) t)]; exact hd2 t
      · rw [ho9 _ (hneCta (Or.inl (by decide)) t), ho8 _ (hneCta (Or.inr (by decide)) t), ho7 _ (hneCta (Or.inl (by decide)) t),
            ho6 _ (hneCta (Or.inl (by decide)) t), ho5 _ (hneCta (Or.inl (by decide)) t), ho4 _ (hneCta (Or.inr (by decide)) t)]; exact hd3 t
      · rw [ho9 _ (hneCta (Or.inl (by decide)) t)]; exact hd8 t
      · rw [ho9 _ (hneCta (Or.inl (by decide)) t), ho8 _ (hneCta (Or.inr (by decide)) t), ho7 _ (hneCta (Or.inl (by decide)) t),
            ho6 _ (hneCta (Or.inl (by decide)) t), ho5 _ (hneCta (Or.inl (by decide)) t)]; exact hd4 t
      · rw [ho9 _ (hneCta (Or.inr (by decide)) t), ho8 _ (hneCta (Or.inl (by decide)) t), ho7 _ (hneCta (Or.inl (by decide)) t),
            ho6 _ (hneCta (Or.inr (by decide)) t)]; exact hd5 t
      · rw [ho9 _ (hneCta (Or.inr (by decide)) t), ho8 _ (hneCta (Or.inl (by decide)) t), ho7 _ (hneCta (Or.inl (by decide)) t)]; exact hd6 t
      · exact hd9 t
    · push Not at hth
      rw [ho9 a (hth 2 2), ho8 a (hth 1 1), ho7 a (hth 0 0), ho6 a (hth 2 1), ho5 a (hth 2 0),
          ho4 a (hth 1 2), ho3 a (hth 1 0), ho2 a (hth 0 2), ho1 a (hth 0 1)]
      simp [s0, Launch.initial, k3Launch, k3LaunchOf_start_none k3Args_ofProgram w hth]
  obtain ⟨cs, f, run, done⟩ := hcomp
  exact ⟨⟨⟨hsound, hdrf, fun _ _ r => k3_no_fault w init hfresh hin r⟩,
          fun _ _ r d => k3_post w init hin r d⟩,
         ⟨cs, f, run, done, hdrf cs f run⟩⟩

/-! ### Concrete 3-Rank × 12-Element Non-Vacuity Witness -/

def witnessInit : DistState where
  numRanks := 3
  context := (DistState.single default).context
  cell p :=
    match p.space with
    | .global r =>
      if p.region = bufReg `symm_buf then
        if p.offset / 12 = r then .of .int (Int.ofNat (p.offset + 1)) else .of .int 0
      else .of .nat 0
    | _ => .of .nat 0

theorem witness_initial_not_result : ¬ K3Result witnessInit witnessInit := by
  intro h
  have h10 := h 1 0 0
  simp [witnessInit, bufAddr, MemCell.of] at h10

theorem witness_fresh : K3FreshFlags witnessInit := by
  intro r p _; simp [witnessInit, flagAddr, buf_ne_flag.symm]

theorem witness_inputs : K3Inputs witnessInit := by
  intro r k
  have hdiv : (r.val * 12 + k.val) / 12 = r.val := by omega
  simp [witnessInit, bufAddr, hdiv, PutCut.toScalar, MemCell.of]

/-- Concrete 3-rank non-vacuity witness on 36 distinct int32 inputs (`1..36`):
initial state fails `K3Result`, and `k3Launch` completes race-free with exact readback. -/
theorem k3_concrete_witness :
    ¬ K3Result witnessInit witnessInit ∧
    ∃ cs f, Run (k3Launch k3Cells) ((k3Launch k3Cells).initial witnessInit) cs f ∧
      Complete f ∧ ¬ DataRace (k3Launch k3Cells) f.history ∧
      K3Result witnessInit f.mem ∧ K3Flags f.mem := by
  obtain ⟨⟨_, hpost⟩, cs, f, run, done, hnr⟩ :=
    k3_implementsAll_completes k3Cells witnessInit witness_fresh witness_inputs
  obtain ⟨hres, hfl⟩ := hpost cs f run done
  exact ⟨witness_initial_not_result, cs, f, run, done, hnr, hres, hfl⟩

/-! ### AST Negative Controls Directly on `K3AllGatherPush1D.program` via `Nested.threadLaunchWithPutBlock` -/

/-- Shared negative-control witness: for any K3 AST variant passing `Nested.threadLaunchWithPutBlock`
whose `(sm, wm)` fail `Mode.AtomicFor` and `Mode.Pairs` across ranks 0 and 1, running sender CTA
`(0, 1)` (all 3 threads through `T.put_block`, `T.sync_threads()`, and `t = 0`'s `T.st`) followed by
waiter thread `(1, 1, 0)`'s `T.wait_eq` yields a concrete reachable S4 `DataRace` on `flagAddr 1 0`! -/
private theorem k3_neg_flag_race {p : Program} {stScope waitScope waitSem : String}
    {sm wm : Dist.Mode} (w : CellWrites) (init : DistState) (hin : K3Inputs init)
    (hargs : ∀ r pid t : Fin 3, k3ArgsOf? p r.val pid.val t.val = .ok (k3Args r.val pid.val t.val))
    (hstart : ∀ r pid t : Fin 3, (k3RawLaunchOf p w).start (k3Thread r.val pid.val t.val) =
      some (.ok (k3InitCur stScope waitScope waitSem r.val pid.val t.val)))
    (hmem : (stScope = "sys" ∧ sm = .atomic .sys .release) ∨ (stScope = "gpu" ∧ sm = .atomic .gpu .release))
    (hwait : (waitScope = "sys" ∧ waitSem = "acquire" ∧ wm = .atomic .sys .acquire) ∨
             (waitScope = "gpu" ∧ waitSem = "acquire" ∧ wm = .atomic .gpu .acquire) ∨
             (waitScope = "sys" ∧ waitSem = "volatile" ∧ wm = .plain))
    (hnatom : ¬ Mode.AtomicFor (k3Thread 0 1 0) (k3Thread 1 1 0) sm wm)
    (hnpairs : ¬ Mode.Pairs .global (flagAddr 1 0) (k3Thread 0 1 0) (k3Thread 1 1 0) sm wm) :
    ¬ DRF (k3LaunchOf p w) init := by
  intro hdrf
  let s0 := (k3LaunchOf p w).initial init
  have hp0 : s0.pending = [] := rfl
  have hif0 : ∀ q, ¬ InFlight s0.trace q :=
    not_inFlight_of_no_initiate (fun _ hm => by simp [s0, Launch.initial, Machine.trace] at hm)
  have hinitPC : ∀ r pid t : Fin 3, ∃ hs, s0.pc (k3Thread r.val pid.val t.val) =
      some (.ready (K3PC.mk (k3Thread r.val pid.val t.val) (.ok (k3InitCur stScope waitScope waitSem r.val pid.val t.val)) hs)) := by
    intro r pid t
    refine ⟨fun _ hc => by cases hc; exact k3InitNames_scoped r.val pid.val t.val, ?_⟩
    simp [s0, Launch.initial, k3LaunchOf_start_eq hstart r pid t]
  -- 1. Run sender CTA `(0, 1)` completely (all 3 threads); every occurrence in `s1.history` belongs to rank 0!
  obtain ⟨cs1, s1, r1, hp1, hif1, hd1, ho1, hfl10, _, _, hh1⟩ :=
    k3_run_sender_cta (p := p) (w := w) (sm := sm) hargs hmem (src := 0) (dst := 1) (by decide) hin (hinitPC 0 1) (fun _ _ => rfl) hp0 hif0
  have inv1 := k3StateInv_run w init hargs hstart hmem hwait r1
  -- Find `(0, 1, 0)`'s release store to `flagAddr 1 0` in `s1.history` at index `iRel`
  have hiRelEx : ∃ iRel, iRel < s1.history.length ∧
      s1.history[iRel]? = some (.issued (k3Thread 0 1 0)
        ⟨k3Thread 0 1 0, .access .store (flagAddr 1 0) sm, .store (.of .nat 11)⟩) := by
    obtain ⟨k0, hk0le, hem0, hcur0⟩ := inv1.threadOk 0 1 0
    simp only [Fin.val_zero, Fin.val_one] at hem0
    have hpc0 : s1.pc (k3Thread 0 1 0) = none := hd1 0
    have hk011 : k0 = 11 := by
      unfold K3ThreadCursor at hcur0
      simp only [Fin.val_zero, Fin.val_one, show (1 : Fin 3) ≠ 0 by decide, ↓reduceIte, hpc0] at hcur0
      have hk0 : k0 = 0 ∨ k0 = 1 ∨ k0 = 2 ∨ k0 = 3 ∨ k0 = 4 ∨ k0 = 5 ∨ k0 = 6 ∨ k0 = 7 ∨ k0 = 8 ∨ k0 = 9 ∨ k0 = 10 ∨ k0 = 11 ∨ 12 ≤ k0 := by omega
      rcases hk0 with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
      · rcases hcur0 with ⟨_, h⟩ | ⟨_, h, _⟩ <;> cases h
      · rcases hcur0 with ⟨_, _, ⟨_, h⟩ | ⟨_, h, _⟩⟩ | ⟨_, _, _, h⟩ <;> cases h
      · rcases hcur0 with ⟨_, h⟩ | ⟨_, h, _⟩ <;> cases h
      · rcases hcur0 with ⟨_, _, ⟨_, h⟩ | ⟨_, h, _⟩⟩ | ⟨_, _, _, h⟩ <;> cases h
      · rcases hcur0 with ⟨_, h⟩ | ⟨_, h, _⟩ <;> cases h
      · rcases hcur0 with ⟨_, _, ⟨_, h⟩ | ⟨_, h, _⟩⟩ | ⟨_, _, _, h⟩ <;> cases h
      · rcases hcur0 with ⟨_, h⟩ | ⟨_, h, _⟩ <;> cases h
      · rcases hcur0 with ⟨_, _, ⟨_, h⟩ | ⟨_, h, _⟩⟩ | ⟨_, _, _, h⟩ <;> cases h
      · rcases hcur0 with ⟨_, h⟩ | ⟨_, h, _⟩ <;> cases h
      · rcases hcur0 with ⟨_, h⟩ | ⟨_, h, _⟩ <;> cases h
      · rcases hcur0 with ⟨_, h⟩ | ⟨_, h, _⟩ <;> cases h
      · rfl
      · rcases Nat.exists_eq_add_of_le' hge with ⟨m, rfl⟩; exact False.elim hcur0
    have hget10 : (agentEmissions (k3Thread 0 1 0) s1.history)[10]? =
        some ⟨k3Thread 0 1 0, .access .store (flagAddr 1 0) sm, .store (.of .nat 11)⟩ := by
      rw [hem0, hk011]; unfold k3Events; simp
    obtain ⟨iRel, hiRel, _⟩ := agentEmissions_getElem?_exists_index hget10
    exact ⟨iRel, (List.getElem?_eq_some_iff.mp hiRel).1, hiRel⟩
  obtain ⟨iRel, hiRelLt, hiRel⟩ := hiRelEx
  -- Every occurrence in `s1.history` belongs to rank 0 (`k3Thread 0 1 t`)!
  have hs1Rank0 : ∀ o ∈ s1.history, ∃ t : Fin 3, o.program? = some (k3Thread 0 1 t.val) := by
    intro o ho
    rcases hh1 o ho with ho0 | h
    · simp [s0, Launch.initial] at ho0
    · exact h
  -- 2. Run waiter thread `(1, 1, 0)` through its `T.wait_eq(flagAddr 1 0, 11, wm)`!
  obtain ⟨hsW, hpcW⟩ := hinitPC 1 1 0
  have hpcW1 : s1.pc (k3Thread 1 1 0) = some (.ready (K3PC.mk (k3Thread 1 1 0) (.ok (k3InitCur stScope waitScope waitSem 1 1 0)) hsW)) := by
    rw [ho1 _ (fun t heq => by rw [k3Thread_eq_iff] at heq; omega)]; exact hpcW
  have hnoPF1 : ¬ PendingFence s1.toMachine ⟨k3Thread 1 1 0, .wait (.word (flagAddr 1 0)) .eq 11 wm, .noValue⟩ := by
    rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> rw [hp1] at ho <;> cases ho
  have rW := k3_run_seg_fire (w := w) hargs hpcW1 hif1 hnoPF1 rfl
    (by intro _ q _ hq; simp [Event.accesses] at hq; rcases hq with ⟨-, rfl, -⟩; exact k3_accessible_flag _ _ _)
    (k3_stage_init_waiter_active stScope waitScope waitSem wm hwait 1 0 (by decide) s1.mem)
    (Fire.wait _ (.word (flagAddr 1 0)) .eq 11 wm 11 (by simp only [Fin.val_zero, Fin.val_one] at hfl10; simp [Machine.count?, hfl10]) rfl)
  obtain ⟨hs2W, h2WEq⟩ := k3Scope_const_cont (nextCur := k3WaitSyncArrCur 1 1 0) (k3ActiveNames_scoped 1 1 0) [some (.of .nat 11)]
  let s2 : Config K3PC :=
    { mem := s1.mem,
      history := s1.history ++ [Occurrence.segment (k3Thread 1 1 0) ∅ ∅,
        Occurrence.issued (k3Thread 1 1 0) ⟨k3Thread 1 1 0, .wait (.word (flagAddr 1 0)) .eq 11 wm, .noValue⟩],
      pending := s1.pending,
      pc := Function.update s1.pc (k3Thread 1 1 0) (some (.ready (K3PC.mk (k3Thread 1 1 0) (.ok (k3WaitSyncArrCur 1 1 0)) hs2W))) }
  have rW' : Run (k3LaunchOf p w) s1 [Choice.agent (k3Thread 1 1 0), Choice.agent (k3Thread 1 1 0)] s2 := by
    simpa only [s2, h2WEq, Fin.val_zero, Fin.val_one] using rW
  have hrun := run_trans r1 rW'
  let jW := s1.history.length + 1
  apply hdrf _ _ hrun
  refine ⟨iRel, jW,
    .issued (k3Thread 0 1 0) ⟨k3Thread 0 1 0, .access .store (flagAddr 1 0) sm, .store (.of .nat 11)⟩,
    .issued (k3Thread 1 1 0) ⟨k3Thread 1 1 0, .wait (.word (flagAddr 1 0)) .eq 11 wm, .noValue⟩,
    flagAddr 1 0, .store, .load, sm, wm, by omega,
    by change (s1.history ++ _)[iRel]? = _; rw [List.getElem?_append_left hiRelLt]; exact hiRel,
    by change (s1.history ++ _)[s1.history.length + 1]? = _; rw [List.getElem?_append_right (by omega)]; simp,
    by simp [Occurrence.access, Event.accesses],
    by simp [Occurrence.access, Event.accesses],
    Or.inl rfl, hnatom, ?_⟩
  -- Prove `¬ HB`: `i < s1.history.length` is closed under `DirectHB` because no edge crosses from `< s1.history.length` to `≥ s1.history.length`!
  intro hhb
  have hclosed : ∀ {a b : Nat}, HB (k3LaunchOf p w) s2.history (flagAddr 1 0) a b →
      a < s1.history.length → b < s1.history.length := by
    intro a b h
    induction h with
    | @single b hd =>
      intro ha
      by_contra hge
      have hbGe : s1.history.length ≤ b := by omega
      obtain ⟨x, y, hx, hy, hlt, hdir⟩ := hd
      have hx1 : s1.history[a]? = some x := by
        change (s1.history ++ _)[a]? = some x at hx; rwa [List.getElem?_append_left ha] at hx
      have hyCase : (b = s1.history.length ∧ y = .segment (k3Thread 1 1 0) ∅ ∅) ∨
          (b = s1.history.length + 1 ∧ y = .issued (k3Thread 1 1 0) ⟨k3Thread 1 1 0, .wait (.word (flagAddr 1 0)) .eq 11 wm, .noValue⟩) := by
        change (s1.history ++ _)[b]? = some y at hy
        rw [List.getElem?_append_right hbGe] at hy
        match hbSub : b - s1.history.length with
        | 0 => rw [hbSub] at hy; simp at hy; exact Or.inl ⟨by omega, hy.symm⟩
        | 1 => rw [hbSub] at hy; simp at hy; exact Or.inr ⟨by omega, hy.symm⟩
        | _ + 2 => rw [hbSub] at hy; simp at hy
      rcases hdir with ⟨ag, hpx, hpy⟩ | hround | ⟨ag, tr, _, hyD⟩ | ⟨ea, eb, c, mo, hea, heb, hrel, _, hsync⟩ | hcnt | hbc | hqc
      · -- PO: `x.program?` is rank 0, `y.program?` is `k3Thread 1 1 0`, impossible!
        obtain ⟨tx, htx⟩ := hs1Rank0 x (List.mem_of_getElem? hx1)
        rcases hyCase with ⟨_, rfl⟩ | ⟨_, rfl⟩ <;>
          (simp [Occurrence.program?] at hpy; subst hpy; rw [hpx] at htx; simp [k3Thread_eq_iff] at htx)
      · -- RoundEdge: `y` would have to be `.wait (.phase ..) .ge ..`, impossible!
        obtain ⟨c, _, _, _, _, _, _, hcB, _, _, _, _, _, _, _, _, hyW, _⟩ := hround
        rw [hy] at hyW
        rcases hyCase with ⟨_, rfl⟩ | ⟨_, rfl⟩ <;> simp [Occurrence.event?] at hyW
      · -- Initiate/Deliver: `y` is not `.delivered`!
        rcases hyCase with ⟨_, rfl⟩ | ⟨_, rfl⟩ <;> cases hyD
      · -- ReadsFrom + SyncEdge: `y` must be `wait_eq` on `flagAddr 1 0` by `(1, 1, 0)`, and `x` must release `.word (flagAddr 1 0)` → `(0, 1, 0)` with `sm`, contradicting `hnpairs`!
        rcases hyCase with ⟨_, rfl⟩ | ⟨_, rfl⟩
        · simp [Occurrence.event?] at heb
        · simp only [Occurrence.event?, Option.some.injEq] at heb; subst heb
          obtain ⟨c', m1, m2, hrel', hacq', hpairs⟩ := hsync
          simp only [Event.acquireOf?, Option.some.injEq, Prod.mk.injEq] at hacq'
          rcases hacq' with ⟨rfl, rfl⟩
          have hsh := inv1.histShape x (List.mem_of_getElem? hx1)
          cases x with
          | segment _ _ _ => simp [Occurrence.event?] at hea
          | delivered _ _ _ => exact False.elim hsh
          | issued ax emx =>
            rcases hsh with ⟨hact, rx, px, tx, rfl⟩
            simp only [Occurrence.event?, Option.some.injEq] at hea; subst hea
            obtain ⟨kx, _, hemx, _⟩ := inv1.threadOk rx px tx
            have hmem : emx ∈ agentEmissions (k3Thread rx.val px.val tx.val) s1.history := by
              simp only [agentEmissions, List.mem_filterMap]; exact ⟨_, List.mem_of_getElem? hx1, by simp⟩
            rw [hemx] at hmem
            have hmem' := List.mem_of_mem_take hmem
            unfold k3Events at hmem'
            split_ifs at hmem' with h1 h2 h3
            · simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem'
              rcases hmem' with rfl | rfl <;> simp [SyncCut.half, SyncCut.phaseObject, Event.releaseOf?] at hrel'
            · simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem'
              rcases hmem' with rfl | rfl | rfl <;> simp [SyncCut.half, SyncCut.phaseObject, Event.releaseOf?] at hrel'
            · simp only [List.cons_append, List.nil_append, List.mem_cons,
                List.not_mem_nil, or_false] at hmem'
              rcases hmem' with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
              all_goals try (simp [SyncCut.half, SyncCut.phaseObject, Event.releaseOf?, AccessKind.writes] at hrel'; done)
              all_goals try (simp [Event.releaseOf?, AccessKind.writes] at hrel'; exact absurd hrel'.1 (bufAddr_ne_flagAddr _ _ _ _))
              simp [Event.releaseOf?, AccessKind.writes] at hrel'
              rcases hrel' with ⟨hceq, rfl⟩
              rw [flagAddr_eq_iff] at hceq
              have hrx : rx = 0 := Fin.ext hceq.2; have hpx' : px = 1 := Fin.ext hceq.1; have htx' : tx = 0 := Fin.ext h3
              subst hrx; subst hpx'; subst htx'
              rw [hact] at hpairs; exact hnpairs hpairs
            · simp only [List.cons_append, List.nil_append, List.mem_cons,
                List.not_mem_nil, or_false] at hmem'
              rcases hmem' with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
              all_goals try (simp [SyncCut.half, SyncCut.phaseObject, Event.releaseOf?, AccessKind.writes] at hrel'; done)
              all_goals (simp [Event.releaseOf?, AccessKind.writes] at hrel'; exact absurd hrel'.1 (bufAddr_ne_flagAddr _ _ _ _))
      · -- CountingEdge: `x` must be a `.bump (.word (flagAddr 1 0))` — impossible, no word bumps in K3!
        obtain ⟨_, evx, _, c, _, _, _, _, _, _, hxE, hbump, hyW, _⟩ := hcnt
        rw [hy] at hyW; rcases hyCase with ⟨_, rfl⟩ | ⟨_, rfl⟩ <;> simp [Occurrence.event?] at hyW
        rcases hyW with ⟨-, rfl, -, -, -⟩
        rw [hx] at hxE
        have hsh := inv1.histShape x (List.mem_of_getElem? hx1)
        cases x with
        | segment _ _ _ => simp [Occurrence.event?] at hxE
        | delivered _ _ _ => exact False.elim hsh
        | issued ax emx =>
          rcases hsh with ⟨_, rx, px, tx, rfl⟩
          simp [Occurrence.event?] at hxE; rcases hxE with ⟨-, rfl⟩
          obtain ⟨kx, _, hemx, _⟩ := inv1.threadOk rx px tx
          have hmem : emx ∈ agentEmissions (k3Thread rx.val px.val tx.val) s1.history := by
            simp only [agentEmissions, List.mem_filterMap]; exact ⟨_, List.mem_of_getElem? hx1, by simp⟩
          rw [hemx] at hmem; have hmem' := List.mem_of_mem_take hmem
          unfold k3Events at hmem'
          split_ifs at hmem' <;>
            (simp only [List.cons_append, List.nil_append, List.mem_cons,
              List.not_mem_nil, or_false] at hmem';
             rcases hmem' with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
             simp [SyncCut.half, Event.bump?, SyncCut.phaseObject] at hbump)
      · -- BarrierCompletionEdge: `x` is not `.delivered`!
        obtain ⟨_, _, _, _, _, _, hxD, _⟩ := hbc
        rw [hx] at hxD; cases hxD
        exact False.elim (inv1.histShape _ (List.mem_of_getElem? hx1))
      · -- QuietCompletionEdge: `x` is not `.delivered`!
        obtain ⟨_, _, _, _, _, _, _, _, hxD, _⟩ := hqc
        rw [hx] at hxD; cases hxD
        exact False.elim (inv1.histShape _ (List.mem_of_getElem? hx1))
    | @tail b c _ hd ih =>
      intro ha
      have hb := ih ha
      -- Same single-step closure at `(b, c)`!
      by_contra hge
      have hcGe : s1.history.length ≤ c := by omega
      obtain ⟨x, y, hx, hy, _, hdir⟩ := hd
      have hx1 : s1.history[b]? = some x := by
        change (s1.history ++ _)[b]? = some x at hx; rwa [List.getElem?_append_left hb] at hx
      have hyCase : (c = s1.history.length ∧ y = .segment (k3Thread 1 1 0) ∅ ∅) ∨
          (c = s1.history.length + 1 ∧ y = .issued (k3Thread 1 1 0) ⟨k3Thread 1 1 0, .wait (.word (flagAddr 1 0)) .eq 11 wm, .noValue⟩) := by
        change (s1.history ++ _)[c]? = some y at hy
        rw [List.getElem?_append_right hcGe] at hy
        match hcSub : c - s1.history.length with
        | 0 => rw [hcSub] at hy; simp at hy; exact Or.inl ⟨by omega, hy.symm⟩
        | 1 => rw [hcSub] at hy; simp at hy; exact Or.inr ⟨by omega, hy.symm⟩
        | _ + 2 => rw [hcSub] at hy; simp at hy
      rcases hdir with ⟨ag, hpx, hpy⟩ | hround | ⟨ag, tr, _, hyD⟩ | ⟨ea, eb, ctr, mo, hea, heb, hrel, _, hsync⟩ | hcnt | hbc | hqc
      · obtain ⟨tx, htx⟩ := hs1Rank0 x (List.mem_of_getElem? hx1)
        rcases hyCase with ⟨_, rfl⟩ | ⟨_, rfl⟩ <;>
          (simp [Occurrence.program?] at hpy; subst hpy; rw [hpx] at htx; simp [k3Thread_eq_iff] at htx)
      · obtain ⟨ctr, _, _, _, _, _, _, hcB, _, _, _, _, _, _, _, _, hyW, _⟩ := hround
        rw [hy] at hyW; rcases hyCase with ⟨_, rfl⟩ | ⟨_, rfl⟩ <;> simp [Occurrence.event?] at hyW
      · rcases hyCase with ⟨_, rfl⟩ | ⟨_, rfl⟩ <;> cases hyD
      · rcases hyCase with ⟨_, rfl⟩ | ⟨_, rfl⟩
        · simp [Occurrence.event?] at heb
        · simp only [Occurrence.event?, Option.some.injEq] at heb; subst heb
          obtain ⟨c', m1, m2, hrel', hacq', hpairs⟩ := hsync
          simp only [Event.acquireOf?, Option.some.injEq, Prod.mk.injEq] at hacq'
          rcases hacq' with ⟨rfl, rfl⟩
          have hsh := inv1.histShape x (List.mem_of_getElem? hx1)
          cases x with
          | segment _ _ _ => simp [Occurrence.event?] at hea
          | delivered _ _ _ => exact False.elim hsh
          | issued ax emx =>
            rcases hsh with ⟨hact, rx, px, tx, rfl⟩
            simp only [Occurrence.event?, Option.some.injEq] at hea; subst hea
            obtain ⟨kx, _, hemx, _⟩ := inv1.threadOk rx px tx
            have hmem : emx ∈ agentEmissions (k3Thread rx.val px.val tx.val) s1.history := by
              simp only [agentEmissions, List.mem_filterMap]; exact ⟨_, List.mem_of_getElem? hx1, by simp⟩
            rw [hemx] at hmem; have hmem' := List.mem_of_mem_take hmem
            unfold k3Events at hmem'
            split_ifs at hmem' with h1 h2 h3
            · simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem'
              rcases hmem' with rfl | rfl <;> simp [SyncCut.half, SyncCut.phaseObject, Event.releaseOf?] at hrel'
            · simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem'
              rcases hmem' with rfl | rfl | rfl <;> simp [SyncCut.half, SyncCut.phaseObject, Event.releaseOf?] at hrel'
            · simp only [List.cons_append, List.nil_append, List.mem_cons,
                List.not_mem_nil, or_false] at hmem'
              rcases hmem' with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
              all_goals try (simp [SyncCut.half, SyncCut.phaseObject, Event.releaseOf?, AccessKind.writes] at hrel'; done)
              all_goals try (simp [Event.releaseOf?, AccessKind.writes] at hrel'; exact absurd hrel'.1 (bufAddr_ne_flagAddr _ _ _ _))
              simp [Event.releaseOf?, AccessKind.writes] at hrel'
              rcases hrel' with ⟨hceq, rfl⟩
              rw [flagAddr_eq_iff] at hceq
              have hrx : rx = 0 := Fin.ext hceq.2; have hpx' : px = 1 := Fin.ext hceq.1; have htx' : tx = 0 := Fin.ext h3
              subst hrx; subst hpx'; subst htx'
              rw [hact] at hpairs; exact hnpairs hpairs
            · simp only [List.cons_append, List.nil_append, List.mem_cons,
                List.not_mem_nil, or_false] at hmem'
              rcases hmem' with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
              all_goals try (simp [SyncCut.half, SyncCut.phaseObject, Event.releaseOf?, AccessKind.writes] at hrel'; done)
              all_goals (simp [Event.releaseOf?, AccessKind.writes] at hrel'; exact absurd hrel'.1 (bufAddr_ne_flagAddr _ _ _ _))
      · obtain ⟨_, evx, _, ctr, _, _, _, _, _, _, hxE, hbump, hyW, _⟩ := hcnt
        rw [hy] at hyW; rcases hyCase with ⟨_, rfl⟩ | ⟨_, rfl⟩ <;> simp [Occurrence.event?] at hyW
        rcases hyW with ⟨-, rfl, -, -, -⟩
        rw [hx] at hxE
        have hsh := inv1.histShape x (List.mem_of_getElem? hx1)
        cases x with
        | segment _ _ _ => simp [Occurrence.event?] at hxE
        | delivered _ _ _ => exact False.elim hsh
        | issued ax emx =>
          rcases hsh with ⟨_, rx, px, tx, rfl⟩
          simp [Occurrence.event?] at hxE; rcases hxE with ⟨-, rfl⟩
          obtain ⟨kx, _, hemx, _⟩ := inv1.threadOk rx px tx
          have hmem : emx ∈ agentEmissions (k3Thread rx.val px.val tx.val) s1.history := by
            simp only [agentEmissions, List.mem_filterMap]; exact ⟨_, List.mem_of_getElem? hx1, by simp⟩
          rw [hemx] at hmem; have hmem' := List.mem_of_mem_take hmem
          unfold k3Events at hmem'
          split_ifs at hmem' <;>
            (simp only [List.cons_append, List.nil_append, List.mem_cons,
              List.not_mem_nil, or_false] at hmem';
             rcases hmem' with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
             simp [SyncCut.half, Event.bump?, SyncCut.phaseObject] at hbump)
      · obtain ⟨_, _, _, _, _, _, hxD, _⟩ := hbc; rw [hx] at hxD; cases hxD
        exact False.elim (inv1.histShape _ (List.mem_of_getElem? hx1))
      · obtain ⟨_, _, _, _, _, _, _, _, hxD, _⟩ := hqc; rw [hx] at hxD; cases hxD
        exact False.elim (inv1.histShape _ (List.mem_of_getElem? hx1))
  have hlt := hclosed hhb hiRelLt
  omega

/-- **Negative Control 1 (`scope="sys"` → `scope="gpu"` directly in `K3AllGatherPush1D.program`):**
Mutating `"sys"` to `"gpu"` in the elaborated K3 AST passes `Program.bind` + `ScaleArgs.ofProgram`
+ `Program.threadBody` + `Nested.threadLaunchWithPutBlock` and breaks cross-rank `DRF` (`¬ DRF`). -/
theorem k3_neg_scope_gpu (w : CellWrites) (init : DistState) (hin : K3Inputs init) :
    ¬ DRF (k3LaunchOf k3SpecGpu w) init :=
  k3_neg_flag_race (stScope := "gpu") (waitScope := "gpu") (waitSem := "acquire")
    (sm := .atomic .gpu .release) (wm := .atomic .gpu .acquire) w init hin
    k3Args_ofProgram_gpu (k3Start_gpu w) (Or.inr ⟨rfl, rfl⟩) (Or.inr (Or.inl ⟨rfl, rfl, rfl⟩))
    (by simp [Mode.AtomicFor, Scope.covers, k3Thread, Agent.rankOf])
    (by simp [Mode.Pairs, Scope.covers, k3Thread, Agent.rankOf])

/-- **Negative Control 2 (`semantics="acquire"` → `semantics="volatile"` in `K3AllGatherPush1D.program`):**
Mutating `"acquire"` to `"volatile"` in the elaborated K3 AST passes `Program.bind` +
`ScaleArgs.ofProgram` + `Program.threadBody` + `Nested.threadLaunchWithPutBlock` and lowers
`T.wait_eq` to a W1 `.plain` poll, breaking `DRF` (`¬ DRF`). -/
theorem k3_neg_volatile_wait (w : CellWrites) (init : DistState) (hin : K3Inputs init) :
    ¬ DRF (k3LaunchOf k3SpecVolatile w) init :=
  k3_neg_flag_race (stScope := "sys") (waitScope := "sys") (waitSem := "volatile")
    (sm := .atomic .sys .release) (wm := .plain) w init hin
    k3Args_ofProgram_volatile (k3Start_volatile w) (Or.inl ⟨rfl, rfl⟩) (Or.inr (Or.inr ⟨rfl, rfl, rfl⟩))
    (by simp [Mode.AtomicFor]) (by simp [Mode.Pairs])

/-! ### Raw Shared-Frontend Launch Simulation (`k3RawLaunchOf` ↔ `k3LaunchOf`) and Direct Corollaries -/

private def K3SimCursor (a : Agent) :
    Option (Dist.Cursor K3PC) → Option (Dist.Cursor (Except String Cursor)) → Prop
  | none, none => True
  | some (.ready pcW), some (.ready pcR) => pcW.owner = a ∧ pcW.pc = pcR
  | some (.waiting h tl kfW), some (.waiting h' tl' kfR) =>
      h = h' ∧ tl = [] ∧ tl' = [] ∧ h.actor = a ∧
      ∀ vs, (kfW vs).owner = a ∧ (kfW vs).pc = kfR vs
  | _, _ => False

private def K3Sim (sW : Config K3PC) (sR : Config (Except String Cursor)) : Prop :=
  sW.toMachine = sR.toMachine ∧ ∀ a, K3SimCursor a (sW.pc a) (sR.pc a)

private theorem k3LoadResult_scoped (stScope : String) (r pid t : Fin 3) (j : Fin 4) :
    ∀ vs q, PutCut.loadResult (fun v => k3PutCur stScope r.val pid.val t.val (2 * j.val + 1) v) vs = .ok q →
      Expr.Scoped (k3Thread r.val pid.val t.val) q.names := by
  intro vs q hq
  cases vs with
  | nil => simp [PutCut.loadResult] at hq
  | cons hd tl =>
    cases tl with
    | cons _ _ => simp [PutCut.loadResult] at hq
    | nil =>
      cases hd with
      | none => simp [PutCut.loadResult] at hq
      | some c =>
        simp only [PutCut.loadResult] at hq
        cases hts : PutCut.toScalar c with
        | none => simp [hts] at hq
        | some sc =>
          simp only [hts, Except.ok.injEq] at hq
          subst hq
          apply k3PutCur_scoped
          intro reg hreg
          have hsc : sc = .region reg := Option.some.inj hreg
          subst hsc; rcases c with ⟨d, x⟩; cases d <;> simp [PutCut.toScalar] at hts

private theorem k3Env_fire_iff {p : Program} {w : CellWrites} {m : Machine} {em : Emission} {m' pend' v} :
    Fire (k3LaunchOf p w) m em m' pend' v ↔ Fire (k3RawLaunchOf p w) m em m' pend' v := by
  constructor <;> intro h <;> cases h with
  | load => exact Fire.load _ _ _
  | store => exact Fire.store _ _ _ _
  | update a q r w' => exact Fire.update a q r w'
  | bump a b old hr => exact Fire.bump a b old hr
  | discardAdd a q n mo old hr => exact Fire.discardAdd a q n mo old hr
  | wait a c cmp n mo old hr hh => exact Fire.wait a c cmp n mo old hr hh
  | fence a sc => exact Fire.fence a sc
  | initiate a tr hacc => exact Fire.initiate a tr hacc

private theorem k3Env_fireGroup_iff {p : Program} {w : CellWrites} {a : Agent} {m fin : Machine} {xs vals} :
    FireGroup (k3LaunchOf p w) a m xs fin vals ↔ FireGroup (k3RawLaunchOf p w) a m xs fin vals := by
  constructor <;> intro h <;> induction h with
  | nil => exact FireGroup.nil _
  | cons hacc hnf hpf hf _ ih => exact FireGroup.cons hacc hnf hpf (by simpa [k3Env_fire_iff] using hf) ih

private theorem k3Env_blockedGroup_iff {p : Program} {w : CellWrites} {a : Agent} {m : Machine} {xs} :
    BlockedGroup (k3LaunchOf p w) a m xs ↔ BlockedGroup (k3RawLaunchOf p w) a m xs := by
  constructor
  · rintro ⟨pre, em, post, mid, vals, hsplit, hfg, hacc, hnf, hblk⟩
    exact ⟨pre, em, post, mid, vals, hsplit, (k3Env_fireGroup_iff).mp hfg, hacc, hnf, hblk⟩
  · rintro ⟨pre, em, post, mid, vals, hsplit, hfg, hacc, hnf, hblk⟩
    exact ⟨pre, em, post, mid, vals, hsplit, (k3Env_fireGroup_iff).mpr hfg, hacc, hnf, hblk⟩

private theorem k3Env_hb_iff {p : Program} {w : CellWrites} {h : History} {q : Addr} {i j : Nat} :
    HB (k3LaunchOf p w) h q i j ↔ HB (k3RawLaunchOf p w) h q i j :=
  Iff.rfl

private theorem k3Env_dataRace_iff {p : Program} {w : CellWrites} {h : History} :
    DataRace (k3LaunchOf p w) h ↔ DataRace (k3RawLaunchOf p w) h :=
  Iff.rfl

private theorem k3Sim_initial {p : Program} {stScope waitScope waitSem : String}
    (w : CellWrites) (init : DistState)
    (hargs : ∀ r pid t : Fin 3, k3ArgsOf? p r.val pid.val t.val = .ok (k3Args r.val pid.val t.val))
    (hstart : ∀ r pid t : Fin 3, (k3RawLaunchOf p w).start (k3Thread r.val pid.val t.val) =
      some (.ok (k3InitCur stScope waitScope waitSem r.val pid.val t.val))) :
    K3Sim ((k3LaunchOf p w).initial init) ((k3RawLaunchOf p w).initial init) := by
  refine ⟨rfl, fun a => ?_⟩
  by_cases hex : ∃ r pid t : Fin 3, a = k3Thread r.val pid.val t.val
  · obtain ⟨r, pid, t, rfl⟩ := hex
    simp only [Launch.initial, k3LaunchOf_start_eq hstart r pid t, hstart r pid t, K3SimCursor]
    exact ⟨rfl, rfl⟩
  · push Not at hex
    have hnoneR : (k3RawLaunchOf p w).start a = none := by
      have hnoneW := k3LaunchOf_start_none hargs w hex
      unfold k3LaunchOf at hnoneW
      cases hs : (k3RawLaunchOf p w).start a with
      | none => rfl
      | some pc => simp [hs] at hnoneW; split at hnoneW <;> cases hnoneW
    simp [Launch.initial, k3LaunchOf_start_none hargs w hex, hnoneR, K3SimCursor]

private theorem k3Sim_complete_iff {sW : Config K3PC} {sR : Config (Except String Cursor)}
    (hsim : K3Sim sW sR) : Complete sW ↔ Complete sR := by
  have hpc : (∀ a, sW.pc a = none) ↔ (∀ a, sR.pc a = none) := by
    constructor <;> intro h a
    · have ha := hsim.2 a; rw [h a] at ha; cases hr : sR.pc a with
      | none => rfl
      | some c => rw [hr] at ha; simp [K3SimCursor] at ha
    · have ha := hsim.2 a; rw [h a] at ha; cases hw : sW.pc a with
      | none => rfl
      | some c => rw [hw] at ha; simp [K3SimCursor] at ha
  have hpend : sW.pending = sR.pending := congrArg Machine.pending hsim.1
  simp [Complete, hpc, hpend]

private theorem k3StateInv_next_preserved {p : Program} {stScope waitScope waitSem : String}
    {sm wm : Dist.Mode} {w : CellWrites} {init : DistState} {sW : Config K3PC}
    (hargs : ∀ r pid t : Fin 3, k3ArgsOf? p r.val pid.val t.val = .ok (k3Args r.val pid.val t.val))
    (hmem : (stScope = "sys" ∧ sm = .atomic .sys .release) ∨ (stScope = "gpu" ∧ sm = .atomic .gpu .release))
    (hwait : (waitScope = "sys" ∧ waitSem = "acquire" ∧ wm = .atomic .sys .acquire) ∨
             (waitScope = "gpu" ∧ waitSem = "acquire" ∧ wm = .atomic .gpu .acquire) ∨
             (waitScope = "sys" ∧ waitSem = "volatile" ∧ wm = .plain))
    (inv : K3StateInv stScope waitScope waitSem sm wm init sW)
    {a : Agent} {pcW : K3PC} (hpc : sW.pc a = some (.ready pcW))
    {σ σ' : DistState} (hrun : (((k3RawLaunchOf p w).program a).segment pcW.pc).run σ = some σ') :
    pcW.owner = a ∧
    match ((k3RawLaunchOf p w).program a).next pcW.pc σ with
    | .finish => True
    | .emitGroup h t k => t = [] ∧ h.actor = a ∧ ∀ vs q, k vs = .ok q → Expr.Scoped a q.names := by
  obtain ⟨r, pid, t, rfl⟩ : ∃ r pid t : Fin 3, a = k3Thread r.val pid.val t.val := by
    by_contra h'; push Not at h'; rw [inv.nonThreadNone a h'] at hpc; cases hpc
  have hprog := k3RawLaunch_program_of p hargs w r pid t
  rw [hprog] at hrun ⊢
  obtain ⟨k, _, _, hcur⟩ := inv.threadOk r pid t
  have hconst : ∀ {cur nextC : Cursor} {em : Emission},
      pcW.owner = k3Thread r.val pid.val t.val →
      pcW.pc = .ok cur →
      (Nested.programWithPutBlock (k3Args r.val pid.val t.val).worker k3SigRegion).next (.ok cur) σ =
        .emitGroup em [] (fun _ => .ok nextC) →
      em.actor = k3Thread r.val pid.val t.val →
      Expr.Scoped (k3Thread r.val pid.val t.val) nextC.names →
      pcW.owner = k3Thread r.val pid.val t.val ∧
      match (Nested.programWithPutBlock (k3Args r.val pid.val t.val).worker k3SigRegion).next pcW.pc σ with
      | .finish => True
      | .emitGroup h tl kf => tl = [] ∧ h.actor = k3Thread r.val pid.val t.val ∧
          ∀ vs q, kf vs = .ok q → Expr.Scoped (k3Thread r.val pid.val t.val) q.names := by
    intro cur nextC em ho hp' hnx hact hsc
    rw [hp', hnx]
    exact ⟨ho, rfl, hact, fun _ q hq => by cases hq; exact hsc⟩
  have hfin : ∀ {cur : Cursor},
      pcW.owner = k3Thread r.val pid.val t.val →
      pcW.pc = .ok cur →
      (Nested.programWithPutBlock (k3Args r.val pid.val t.val).worker k3SigRegion).next (.ok cur) σ = .finish →
      pcW.owner = k3Thread r.val pid.val t.val ∧
      match (Nested.programWithPutBlock (k3Args r.val pid.val t.val).worker k3SigRegion).next pcW.pc σ with
      | .finish => True
      | .emitGroup h tl kf => tl = [] ∧ h.actor = k3Thread r.val pid.val t.val ∧
          ∀ vs q, kf vs = .ok q → Expr.Scoped (k3Thread r.val pid.val t.val) q.names := by
    intro cur ho hp' hnx; rw [hp', hnx]; exact ⟨ho, trivial⟩
  have herr : ∀ (e : String), pcW.pc = .error e → False := by
    intro e he; rw [he] at hrun; simp [Nested.programWithPutBlock, Nested.programWith] at hrun
  unfold K3ThreadCursor at hcur
  have hk : k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4 ∨ k = 5 ∨ k = 6 ∨ k = 7 ∨ k = 8 ∨ k = 9 ∨ k = 10 ∨ k = 11 ∨ 12 ≤ k := by omega
  by_cases hpr : pid = r
  · subst pid
    by_cases htr : t = r
    · subst t
      simp only [↓reduceIte] at hcur
      rcases hk with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
      · rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [hpc] at hc; cases hc)
        exact hconst rfl rfl (k3_stage_init_waiter_self stScope waitScope waitSem r σ).2.2.2 rfl (k3PhaseNames_scoped_1 r.val r.val r.val)
      · rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [hpc] at hc; cases hc)
        exact hconst rfl rfl (k3_stage_wait_sync_wait r r r σ).2.2.2 rfl (k3Phase2Names_scoped r.val r.val r.val)
      · rcases hcur with ⟨_, hc⟩ | hc <;> (rw [hpc] at hc; cases hc)
        exact hfin rfl rfl (k3_stage_done r r r σ).2.2.2
      all_goals try exact False.elim hcur
      · rcases Nat.exists_eq_add_of_le' hge with ⟨m, rfl⟩; exact False.elim hcur
    · simp only [↓reduceIte, htr] at hcur
      rcases hk with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
      · rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [hpc] at hc; cases hc)
        exact hconst rfl rfl (k3_stage_init_waiter_active stScope waitScope waitSem wm hwait r t htr σ).2.2.2 rfl (k3ActiveNames_scoped r.val r.val t.val)
      · rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [hpc] at hc; cases hc)
        exact hconst rfl rfl (k3_stage_wait_sync_arr r r t σ).2.2.2 rfl (k3PhaseNames_scoped_1 r.val r.val t.val)
      · rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [hpc] at hc; cases hc)
        exact hconst rfl rfl (k3_stage_wait_sync_wait r r t σ).2.2.2 rfl (k3Phase2Names_scoped r.val r.val t.val)
      · rcases hcur with ⟨_, hc⟩ | hc <;> (rw [hpc] at hc; cases hc)
        exact hfin rfl rfl (k3_stage_done r r t σ).2.2.2
      all_goals try exact False.elim hcur
      · rcases Nat.exists_eq_add_of_le' hge with ⟨m, rfl⟩; exact False.elim hcur
  · simp only [hpr, ↓reduceIte] at hcur
    have hloadCase : ∀ (j : Fin 4) {cur : Cursor},
        pcW.owner = k3Thread r.val pid.val t.val → pcW.pc = .ok cur →
        (Nested.programWithPutBlock (k3Args r.val pid.val t.val).worker k3SigRegion).next (.ok cur) σ =
          .emitGroup ⟨k3Thread r.val pid.val t.val,
            .access .load (bufAddr r.val (r.val * 12 + (4 * t.val + j.val))) .plain, .noValue⟩ []
            (PutCut.loadResult fun v => k3PutCur stScope r.val pid.val t.val (2 * j.val + 1) v) →
        pcW.owner = k3Thread r.val pid.val t.val ∧
        match (Nested.programWithPutBlock (k3Args r.val pid.val t.val).worker k3SigRegion).next pcW.pc σ with
        | .finish => True
        | .emitGroup h tl kf => tl = [] ∧ h.actor = k3Thread r.val pid.val t.val ∧
            ∀ vs q, kf vs = .ok q → Expr.Scoped (k3Thread r.val pid.val t.val) q.names := by
      intro j cur ho hp' hnx
      rw [hp', hnx]
      exact ⟨ho, rfl, rfl, k3LoadResult_scoped stScope r pid t j⟩
    have hstoreCase : ∀ (j : Fin 4) (v : Expr.Scalar)
        (hv : PutCut.toScalar (init.cell (bufAddr r.val (r.val * 12 + (4 * t.val + j.val)))) = some v),
        pcW.owner = k3Thread r.val pid.val t.val →
        pcW.pc = .ok (k3PutCur stScope r.val pid.val t.val (2 * j.val + 1) (some v)) →
        pcW.owner = k3Thread r.val pid.val t.val ∧
        match (Nested.programWithPutBlock (k3Args r.val pid.val t.val).worker k3SigRegion).next pcW.pc σ with
        | .finish => True
        | .emitGroup h tl kf => tl = [] ∧ h.actor = k3Thread r.val pid.val t.val ∧
            ∀ vs q, kf vs = .ok q → Expr.Scoped (k3Thread r.val pid.val t.val) q.names := by
      intro j v hv ho hp'
      have hst := (k3_stage_put_store stScope r pid t hpr j v _ (PutCut.ofScalar_toScalar hv) σ).2.2.2
      apply hconst ho hp' hst rfl
      split_ifs
      · exact k3PutCur_scoped stScope r.val pid.val t.val (2 * j.val + 2) none (fun _ h => by cases h)
      · exact k3ActiveNames_scoped r.val pid.val t.val
    rcases hk with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
    · rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [hpc] at hc; cases hc)
      exact hloadCase 0 rfl rfl (by simpa [Nat.add_zero] using (k3_stage_init_sender stScope waitScope waitSem r pid t hpr σ).2.2.2)
    · rcases hcur with ⟨v, hv, ⟨_, hc⟩ | ⟨_, hc, _⟩⟩ | ⟨_, e, _, hc⟩ <;> (rw [hpc] at hc; cases hc)
      · exact hstoreCase 0 v hv rfl rfl
      · exact False.elim (herr e rfl)
    · rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [hpc] at hc; cases hc)
      exact hloadCase 1 rfl rfl (k3_stage_put_load stScope r pid t hpr 1 σ).2.2.2
    · rcases hcur with ⟨v, hv, ⟨_, hc⟩ | ⟨_, hc, _⟩⟩ | ⟨_, e, _, hc⟩ <;> (rw [hpc] at hc; cases hc)
      · exact hstoreCase 1 v hv rfl rfl
      · exact False.elim (herr e rfl)
    · rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [hpc] at hc; cases hc)
      exact hloadCase 2 rfl rfl (k3_stage_put_load stScope r pid t hpr 2 σ).2.2.2
    · rcases hcur with ⟨v, hv, ⟨_, hc⟩ | ⟨_, hc, _⟩⟩ | ⟨_, e, _, hc⟩ <;> (rw [hpc] at hc; cases hc)
      · exact hstoreCase 2 v hv rfl rfl
      · exact False.elim (herr e rfl)
    · rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [hpc] at hc; cases hc)
      exact hloadCase 3 rfl rfl (k3_stage_put_load stScope r pid t hpr 3 σ).2.2.2
    · rcases hcur with ⟨v, hv, ⟨_, hc⟩ | ⟨_, hc, _⟩⟩ | ⟨_, e, _, hc⟩ <;> (rw [hpc] at hc; cases hc)
      · exact hstoreCase 3 v hv rfl rfl
      · exact False.elim (herr e rfl)
    · rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [hpc] at hc; cases hc)
      exact hconst rfl rfl (k3_stage_send_sync_arr stScope r pid t σ).2.2.2 rfl (k3PhaseNames_scoped_1 r.val pid.val t.val)
    · rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [hpc] at hc; cases hc)
      exact hconst rfl rfl (k3_stage_send_sync_wait stScope r pid t σ).2.2.2 rfl (k3Phase2Names_scoped r.val pid.val t.val)
    · by_cases ht0 : t.val = 0
      · have htEq : t = 0 := Fin.ext ht0; subst htEq
        simp only [Fin.val_zero] at hpc; simp only [Fin.val_zero, ↓reduceIte] at hcur
        rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [hpc] at hc; cases hc)
        exact hconst rfl rfl (k3_stage_after_sync_t0 stScope sm hmem r pid σ).2.2.2 rfl (k3Phase2Names_scoped r.val pid.val 0)
      · simp only [ht0, ↓reduceIte] at hcur
        rcases hcur with ⟨_, hc⟩ | hc <;> (rw [hpc] at hc; cases hc)
        exact hfin rfl rfl (k3_stage_after_sync_tnz stScope r pid t ht0 σ).2.2.2
    · by_cases ht0 : t.val = 0
      · have htEq : t = 0 := Fin.ext ht0; subst htEq
        simp only [Fin.val_zero] at hpc; simp only [Fin.val_zero, ↓reduceIte] at hcur
        rcases hcur with ⟨_, hc⟩ | hc <;> (rw [hpc] at hc; cases hc)
        exact hfin rfl rfl (k3_stage_done r pid 0 σ).2.2.2
      · simp only [ht0, ↓reduceIte] at hcur
    · rcases Nat.exists_eq_add_of_le' hge with ⟨m, rfl⟩; exact False.elim hcur

private theorem k3Sim_step_raw_to_wrap {p : Program} {stScope waitScope waitSem : String}
    {sm wm : Dist.Mode} {w : CellWrites} {init : DistState}
    {sW : Config K3PC} {sR tR : Config (Except String Cursor)} {ch : Choice}
    (hargs : ∀ r pid t : Fin 3, k3ArgsOf? p r.val pid.val t.val = .ok (k3Args r.val pid.val t.val))
    (hmem : (stScope = "sys" ∧ sm = .atomic .sys .release) ∨ (stScope = "gpu" ∧ sm = .atomic .gpu .release))
    (hwait : (waitScope = "sys" ∧ waitSem = "acquire" ∧ wm = .atomic .sys .acquire) ∨
             (waitScope = "gpu" ∧ waitSem = "acquire" ∧ wm = .atomic .gpu .acquire) ∨
             (waitScope = "sys" ∧ waitSem = "volatile" ∧ wm = .plain))
    (inv : K3StateInv stScope waitScope waitSem sm wm init sW)
    (hsim : K3Sim sW sR)
    (hst : step (k3RawLaunchOf p w) sR ch tR) :
    ∃ tW, step (k3LaunchOf p w) sW ch tW ∧ K3Sim tW tR := by
  cases hst with
  | @segment a pcR seg mem atPC segDef agentEq noIF ran =>
    have hcurA := hsim.2 a
    rw [atPC] at hcurA
    cases hpcW : sW.pc a with
    | none => rw [hpcW] at hcurA; exact False.elim hcurA
    | some cW =>
      rw [hpcW] at hcurA
      cases cW with
      | waiting _ _ _ => exact False.elim hcurA
      | ready pcW =>
        rcases hcurA with ⟨ho, hpcEq⟩
        have hmemEq : sW.mem = sR.mem := congrArg Machine.mem hsim.1
        have hsegEq : ((k3LaunchOf p w).program a).segment pcW = seg := by
          simp only [k3LaunchOf, k3ScopeProg, ho, ↓reduceIte, hpcEq, segDef]
        have hranW : (((k3RawLaunchOf p w).program a).segment pcW.pc).run sW.mem = some mem := by
          rw [hpcEq, hmemEq, ← segDef]; exact ran
        obtain ⟨_, hpres⟩ := k3StateInv_next_preserved hargs hmem hwait inv hpcW hranW
        refine ⟨_, step.segment hpcW hsegEq.symm agentEq (by rw [hsim.1]; exact noIF) (by rw [hmemEq]; exact ran), ?_, ?_⟩
        · dsimp only [Config.toMachine]; rw [hsim.1]
        · intro b
          by_cases hb : b = a
          · subst hb
            simp only [Function.update_self, k3LaunchOf, k3ScopeProg, ho, ↓reduceIte, hpcEq, hmemEq]
            cases hnx : ((k3RawLaunchOf p w).program b).next pcR sR.mem with
            | finish => simp [Next.cursor, K3SimCursor]
            | emitGroup h tl kf =>
              rw [hpcEq, hmemEq, hnx] at hpres
              rcases hpres with ⟨rfl, hact, hsc⟩
              simp only [hact, and_self, ↓reduceIte, Next.cursor, K3SimCursor, true_and]
              exact fun vs => by
                have hsc' : ∀ q, kf vs = .ok q → Expr.Scoped b q.names := hsc vs
                simp [dif_pos hsc']
          · simp only [Function.update_of_ne hb]; exact hsim.2 b
  | @fire a h tl kfR fin vals atPC owned fg =>
    have hcurA := hsim.2 a
    rw [atPC] at hcurA
    cases hpcW : sW.pc a with
    | none => rw [hpcW] at hcurA; exact False.elim hcurA
    | some cW =>
      rw [hpcW] at hcurA
      cases cW with
      | ready _ => exact False.elim hcurA
      | waiting hW tlW kfW =>
        rcases hcurA with ⟨rfl, rfl, rfl, hact, hkf⟩
        have fgW : FireGroup (k3LaunchOf p w) a sW.toMachine (hW :: []) fin vals := by
          rw [hsim.1]; exact (k3Env_fireGroup_iff).mpr fg
        refine ⟨_, step.fire hpcW owned fgW, rfl, fun b => ?_⟩
        by_cases hb : b = a
        · subst hb; simp only [Function.update_self, K3SimCursor]; exact hkf vals
        · simp only [Function.update_of_ne hb]; exact hsim.2 b
  | @deliver pre post o b old out =>
    rw [← congrArg Machine.pending hsim.1, inv.noPending] at out
    cases pre <;> simp at out

private theorem k3Sim_step_wrap_to_raw {p : Program} {stScope waitScope waitSem : String}
    {sm wm : Dist.Mode} {w : CellWrites} {init : DistState}
    {sW tW : Config K3PC} {sR : Config (Except String Cursor)} {ch : Choice}
    (hargs : ∀ r pid t : Fin 3, k3ArgsOf? p r.val pid.val t.val = .ok (k3Args r.val pid.val t.val))
    (hmem : (stScope = "sys" ∧ sm = .atomic .sys .release) ∨ (stScope = "gpu" ∧ sm = .atomic .gpu .release))
    (hwait : (waitScope = "sys" ∧ waitSem = "acquire" ∧ wm = .atomic .sys .acquire) ∨
             (waitScope = "gpu" ∧ waitSem = "acquire" ∧ wm = .atomic .gpu .acquire) ∨
             (waitScope = "sys" ∧ waitSem = "volatile" ∧ wm = .plain))
    (inv : K3StateInv stScope waitScope waitSem sm wm init sW)
    (hsim : K3Sim sW sR)
    (hst : step (k3LaunchOf p w) sW ch tW) :
    ∃ tR, step (k3RawLaunchOf p w) sR ch tR ∧ K3Sim tW tR := by
  cases hst with
  | @segment a pcW seg mem atPC segDef agentEq noIF ran =>
    have hcurA := hsim.2 a
    rw [atPC] at hcurA
    cases hpcR : sR.pc a with
    | none => rw [hpcR] at hcurA; exact False.elim hcurA
    | some cR =>
      rw [hpcR] at hcurA
      cases cR with
      | waiting _ _ _ => exact False.elim hcurA
      | ready pcR =>
        rcases hcurA with ⟨ho, hpcEq⟩
        have hmemEq : sW.mem = sR.mem := congrArg Machine.mem hsim.1
        have hsegEq : ((k3RawLaunchOf p w).program a).segment pcR = seg := by
          rw [segDef]; simp only [k3LaunchOf, k3ScopeProg, ho, ↓reduceIte, hpcEq]
        have hranW : (((k3RawLaunchOf p w).program a).segment pcW.pc).run sW.mem = some mem := by
          rw [hpcEq, hsegEq]; exact ran
        obtain ⟨_, hpres⟩ := k3StateInv_next_preserved hargs hmem hwait inv atPC hranW
        refine ⟨_, step.segment hpcR hsegEq.symm agentEq (by rw [← hsim.1]; exact noIF) (by rw [← hmemEq]; exact ran), ?_, ?_⟩
        · dsimp only [Config.toMachine]; rw [hsim.1]
        · intro b
          by_cases hb : b = a
          · subst hb
            simp only [Function.update_self, k3LaunchOf, k3ScopeProg, ho, ↓reduceIte, hpcEq, hmemEq]
            cases hnx : ((k3RawLaunchOf p w).program b).next pcR sR.mem with
            | finish => simp [Next.cursor, K3SimCursor]
            | emitGroup h tl kf =>
              rw [hpcEq, hmemEq, hnx] at hpres
              rcases hpres with ⟨rfl, hact, hsc⟩
              simp only [hact, and_self, ↓reduceIte, Next.cursor, K3SimCursor, true_and]
              exact fun vs => by
                have hsc' : ∀ q, kf vs = .ok q → Expr.Scoped b q.names := hsc vs
                simp [dif_pos hsc']
          · simp only [Function.update_of_ne hb]; exact hsim.2 b
  | @fire a h tl kfW fin vals atPC owned fg =>
    have hcurA := hsim.2 a
    rw [atPC] at hcurA
    cases hpcR : sR.pc a with
    | none => rw [hpcR] at hcurA; exact False.elim hcurA
    | some cR =>
      rw [hpcR] at hcurA
      cases cR with
      | ready _ => exact False.elim hcurA
      | waiting hR tlR kfR =>
        rcases hcurA with ⟨rfl, rfl, rfl, hact, hkf⟩
        have fgR : FireGroup (k3RawLaunchOf p w) a sR.toMachine (h :: []) fin vals := by
          rw [← hsim.1]; exact (k3Env_fireGroup_iff).mp fg
        refine ⟨_, step.fire hpcR owned fgR, rfl, fun b => ?_⟩
        by_cases hb : b = a
        · subst hb; simp only [Function.update_self, K3SimCursor]; exact hkf vals
        · simp only [Function.update_of_ne hb]; exact hsim.2 b
  | @deliver pre post o b old out =>
    rw [inv.noPending] at out; cases pre <;> simp at out

/-- **Forward Simulation (`k3RawLaunchOf` → `k3LaunchOf`):** Every execution of the raw
shared-frontend launch (`Nested.threadLaunchWithPutBlock`) simulates step-for-step to an execution
of `k3LaunchOf` with identical `mem`, `history`, `pending`, cursor structure, and `Complete`/`Fault`
correspondence. -/
theorem k3Raw_sim_wrap {p : Program} {stScope waitScope waitSem : String} {sm wm : Dist.Mode}
    {w : CellWrites} {init : DistState} {cs : Schedule} {sR : Config (Except String Cursor)}
    (hargs : ∀ r pid t : Fin 3, k3ArgsOf? p r.val pid.val t.val = .ok (k3Args r.val pid.val t.val))
    (hstart : ∀ r pid t : Fin 3, (k3RawLaunchOf p w).start (k3Thread r.val pid.val t.val) =
      some (.ok (k3InitCur stScope waitScope waitSem r.val pid.val t.val)))
    (hmem : (stScope = "sys" ∧ sm = .atomic .sys .release) ∨ (stScope = "gpu" ∧ sm = .atomic .gpu .release))
    (hwait : (waitScope = "sys" ∧ waitSem = "acquire" ∧ wm = .atomic .sys .acquire) ∨
             (waitScope = "gpu" ∧ waitSem = "acquire" ∧ wm = .atomic .gpu .acquire) ∨
             (waitScope = "sys" ∧ waitSem = "volatile" ∧ wm = .plain))
    (runR : Run (k3RawLaunchOf p w) ((k3RawLaunchOf p w).initial init) cs sR) :
    ∃ sW, Run (k3LaunchOf p w) ((k3LaunchOf p w).initial init) cs sW ∧ K3Sim sW sR := by
  have go : ∀ {aR bR : Config (Except String Cursor)} {cs'},
      Run (k3RawLaunchOf p w) aR cs' bR →
      ∀ aW, K3StateInv stScope waitScope waitSem sm wm init aW → K3Sim aW aR →
      ∃ bW, Run (k3LaunchOf p w) aW cs' bW ∧ K3Sim bW bR := by
    intro aR bR cs' r
    induction r with
    | nil => exact fun aW _ hsim => ⟨aW, .nil _, hsim⟩
    | @cons s t u ch rest st _ ih =>
      intro aW invW hsim
      obtain ⟨tW, stW, hsimT⟩ := k3Sim_step_raw_to_wrap hargs hmem hwait invW hsim st
      have invT := k3StateInv_step w init hargs hmem hwait invW stW
      obtain ⟨bW, rW, hsimB⟩ := ih tW invT hsimT
      exact ⟨bW, .cons stW rW, hsimB⟩
  exact go runR _ (k3StateInv_initial w init hargs hstart) (k3Sim_initial w init hargs hstart)

/-- **Backward Simulation (`k3LaunchOf` → `k3RawLaunchOf`):** Every execution of `k3LaunchOf`
simulates step-for-step back to an execution of the raw shared-frontend launch
(`Nested.threadLaunchWithPutBlock`) with identical `mem`, `history`, `pending`, and cursor state. -/
theorem k3Wrap_sim_raw {p : Program} {stScope waitScope waitSem : String} {sm wm : Dist.Mode}
    {w : CellWrites} {init : DistState} {cs : Schedule} {sW : Config K3PC}
    (hargs : ∀ r pid t : Fin 3, k3ArgsOf? p r.val pid.val t.val = .ok (k3Args r.val pid.val t.val))
    (hstart : ∀ r pid t : Fin 3, (k3RawLaunchOf p w).start (k3Thread r.val pid.val t.val) =
      some (.ok (k3InitCur stScope waitScope waitSem r.val pid.val t.val)))
    (hmem : (stScope = "sys" ∧ sm = .atomic .sys .release) ∨ (stScope = "gpu" ∧ sm = .atomic .gpu .release))
    (hwait : (waitScope = "sys" ∧ waitSem = "acquire" ∧ wm = .atomic .sys .acquire) ∨
             (waitScope = "gpu" ∧ waitSem = "acquire" ∧ wm = .atomic .gpu .acquire) ∨
             (waitScope = "sys" ∧ waitSem = "volatile" ∧ wm = .plain))
    (runW : Run (k3LaunchOf p w) ((k3LaunchOf p w).initial init) cs sW) :
    ∃ sR, Run (k3RawLaunchOf p w) ((k3RawLaunchOf p w).initial init) cs sR ∧ K3Sim sW sR := by
  have go : ∀ {aW bW : Config K3PC} {cs'},
      Run (k3LaunchOf p w) aW cs' bW →
      ∀ aR, K3StateInv stScope waitScope waitSem sm wm init aW → K3Sim aW aR →
      ∃ bR, Run (k3RawLaunchOf p w) aR cs' bR ∧ K3Sim bW bR := by
    intro aW bW cs' r
    induction r with
    | nil => exact fun aR _ hsim => ⟨aR, .nil _, hsim⟩
    | @cons s t u ch rest st _ ih =>
      intro aR invW hsim
      obtain ⟨tR, stR, hsimT⟩ := k3Sim_step_wrap_to_raw hargs hmem hwait invW hsim st
      have invT := k3StateInv_step w init hargs hmem hwait invW st
      obtain ⟨bR, rR, hsimB⟩ := ih tR invT hsimT
      exact ⟨bR, .cons stR rR, hsimB⟩
  exact go runW _ (k3StateInv_initial w init hargs hstart) (k3Sim_initial w init hargs hstart)

private theorem k3Sim_fault_raw_to_wrap {p : Program} {stScope waitScope waitSem : String}
    {sm wm : Dist.Mode} {w : CellWrites} {init : DistState}
    {sW : Config K3PC} {sR : Config (Except String Cursor)}
    (hargs : ∀ r pid t : Fin 3, k3ArgsOf? p r.val pid.val t.val = .ok (k3Args r.val pid.val t.val))
    (hmem : (stScope = "sys" ∧ sm = .atomic .sys .release) ∨ (stScope = "gpu" ∧ sm = .atomic .gpu .release))
    (hwait : (waitScope = "sys" ∧ waitSem = "acquire" ∧ wm = .atomic .sys .acquire) ∨
             (waitScope = "gpu" ∧ waitSem = "acquire" ∧ wm = .atomic .gpu .acquire) ∨
             (waitScope = "sys" ∧ waitSem = "volatile" ∧ wm = .plain))
    (inv : K3StateInv stScope waitScope waitSem sm wm init sW)
    (hsim : K3Sim sW sR)
    (hfR : Fault (k3RawLaunchOf p w) sR) :
    Fault (k3LaunchOf p w) sW := by
  rcases hfR with ⟨a, curR, hatR, hnostepR, hbadR⟩ | ⟨o, ho, _⟩
  · have hcurA := hsim.2 a
    rw [hatR] at hcurA
    cases hpcW : sW.pc a with
    | none => rw [hpcW] at hcurA; exact False.elim hcurA
    | some curW =>
      rw [hpcW] at hcurA
      left
      refine ⟨a, curW, hpcW, ?_, ?_⟩
      · rintro ⟨nextW, stW⟩
        obtain ⟨nextR, stR, _⟩ := k3Sim_step_wrap_to_raw hargs hmem hwait inv hsim stW
        exact hnostepR ⟨nextR, stR⟩
      · cases curW with
        | ready _ => trivial
        | waiting hW tlW kfW =>
          cases curR with
          | ready _ => exact False.elim hcurA
          | waiting hR tlR kfR =>
            rcases hcurA with ⟨rfl, rfl, rfl, _, _⟩
            intro ⟨hown, hblk⟩
            apply hbadR
            exact ⟨hown, by rw [← hsim.1]; exact (k3Env_blockedGroup_iff).mp hblk⟩
  · rw [← congrArg Machine.pending hsim.1, inv.noPending] at ho; cases ho

/-- **Raw-launch `DRF` directly on `Nested.threadLaunchWithPutBlock` (`k3RawLaunchOf k3Spec w`).** -/
theorem k3Raw_drf (w : CellWrites) (init : DistState) : DRF (k3RawLaunchOf k3Spec w) init := by
  intro cs fR runR
  obtain ⟨fW, runW, hsim⟩ := k3Raw_sim_wrap (stScope := "sys") (waitScope := "sys") (waitSem := "acquire")
    (sm := .atomic .sys .release) (wm := .atomic .sys .acquire)
    k3Args_ofProgram (k3Start_repaired w) (Or.inl ⟨rfl, rfl⟩) (Or.inl ⟨rfl, rfl, rfl⟩) runR
  have hhist : fR.history = fW.history := (congrArg Machine.history hsim.1).symm
  rw [hhist, ← k3Env_dataRace_iff]
  exact k3_drf w init cs fW runW

/-- **Raw-launch `NoFault` directly on `Nested.threadLaunchWithPutBlock` (`k3RawLaunchOf k3Spec w`).** -/
theorem k3Raw_no_fault (w : CellWrites) (init : DistState)
    (hfresh : K3FreshFlags init) (hin : K3Inputs init)
    {cs fR} (runR : Run (k3RawLaunchOf k3Spec w) ((k3RawLaunchOf k3Spec w).initial init) cs fR) :
    ¬ Fault (k3RawLaunchOf k3Spec w) fR := by
  intro hfR
  obtain ⟨fW, runW, hsim⟩ := k3Raw_sim_wrap (stScope := "sys") (waitScope := "sys") (waitSem := "acquire")
    (sm := .atomic .sys .release) (wm := .atomic .sys .acquire)
    k3Args_ofProgram (k3Start_repaired w) (Or.inl ⟨rfl, rfl⟩) (Or.inl ⟨rfl, rfl, rfl⟩) runR
  have invW := k3StateInv_run (stScope := "sys") (waitScope := "sys") (waitSem := "acquire")
    (sm := .atomic .sys .release) (wm := .atomic .sys .acquire) w init
    k3Args_ofProgram (k3Start_repaired w) (Or.inl ⟨rfl, rfl⟩) (Or.inl ⟨rfl, rfl, rfl⟩) runW
  exact k3_no_fault w init hfresh hin runW
    (k3Sim_fault_raw_to_wrap k3Args_ofProgram (Or.inl ⟨rfl, rfl⟩) (Or.inl ⟨rfl, rfl, rfl⟩) invW hsim hfR)

/-- **Raw-launch postcondition directly on `Nested.threadLaunchWithPutBlock` (`k3RawLaunchOf k3Spec w`):**
every completed execution satisfies `K3Result init f.mem ∧ K3Flags f.mem` (matching S7 `allGather`). -/
theorem k3Raw_post (w : CellWrites) (init : DistState)
    (hin : K3Inputs init)
    {cs fR} (runR : Run (k3RawLaunchOf k3Spec w) ((k3RawLaunchOf k3Spec w).initial init) cs fR)
    (done : Complete fR) :
    K3Result init fR.mem ∧ K3Flags fR.mem := by
  obtain ⟨fW, runW, hsim⟩ := k3Raw_sim_wrap (stScope := "sys") (waitScope := "sys") (waitSem := "acquire")
    (sm := .atomic .sys .release) (wm := .atomic .sys .acquire)
    k3Args_ofProgram (k3Start_repaired w) (Or.inl ⟨rfl, rfl⟩) (Or.inl ⟨rfl, rfl, rfl⟩) runR
  have hmem : fR.mem = fW.mem := (congrArg Machine.mem hsim.1).symm
  rw [hmem]
  exact k3_post w init hin runW ((k3Sim_complete_iff hsim).mpr done)

/-- **Raw-launch cross-rank `HB` directly on `Nested.threadLaunchWithPutBlock` (`k3RawLaunchOf k3Spec w`).** -/
theorem k3Raw_hb_delivery_before_wait (w : CellWrites) (init : DistState)
    (hfresh : K3FreshFlags init)
    {cs fR} (runR : Run (k3RawLaunchOf k3Spec w) ((k3RawLaunchOf k3Spec w).initial init) cs fR)
    (done : Complete fR) (src dst : Fin 3) (hne : src ≠ dst) (t : Fin 3) (j : Fin 4) :
    ∃ iSt jW,
      fR.history[iSt]? = some (.issued (k3Thread src.val dst.val t.val)
        ⟨k3Thread src.val dst.val t.val,
         .access .store (bufAddr dst.val (src.val * 12 + (4 * t.val + j.val))) .plain,
         .store (init.cell (bufAddr src.val (src.val * 12 + (4 * t.val + j.val))))⟩) ∧
      fR.history[jW]? = some (.issued (k3Thread dst.val dst.val src.val)
        ⟨k3Thread dst.val dst.val src.val,
         .wait (.word (flagAddr dst.val src.val)) .eq 11 (.atomic .sys .acquire), .noValue⟩) ∧
      HB (k3RawLaunchOf k3Spec w) fR.history (bufAddr dst.val (src.val * 12 + (4 * t.val + j.val))) iSt jW := by
  obtain ⟨fW, runW, hsim⟩ := k3Raw_sim_wrap (stScope := "sys") (waitScope := "sys") (waitSem := "acquire")
    (sm := .atomic .sys .release) (wm := .atomic .sys .acquire)
    k3Args_ofProgram (k3Start_repaired w) (Or.inl ⟨rfl, rfl⟩) (Or.inl ⟨rfl, rfl, rfl⟩) runR
  have hhist : fR.history = fW.history := (congrArg Machine.history hsim.1).symm
  rw [hhist]
  obtain ⟨iSt, jW, h1, h2, hhb⟩ := k3_hb_delivery_before_wait w init hfresh runW
    ((k3Sim_complete_iff hsim).mpr done) src dst hne t j
  exact ⟨iSt, jW, h1, h2, (k3Env_hb_iff).mp hhb⟩

/-- **Raw-launch `Completes` directly on `Nested.threadLaunchWithPutBlock` (`k3RawLaunchOf k3Spec w`).** -/
theorem k3Raw_completes (w : CellWrites) (init : DistState)
    (hfresh : K3FreshFlags init) (hin : K3Inputs init) :
    Completes (k3RawLaunchOf k3Spec w) init := by
  obtain ⟨cs, fW, runW, doneW, hndrfW⟩ := (k3_implementsAll_completes w init hfresh hin).2
  obtain ⟨fR, runR, hsim⟩ := k3Wrap_sim_raw (stScope := "sys") (waitScope := "sys") (waitSem := "acquire")
    (sm := .atomic .sys .release) (wm := .atomic .sys .acquire)
    k3Args_ofProgram (k3Start_repaired w) (Or.inl ⟨rfl, rfl⟩) (Or.inl ⟨rfl, rfl, rfl⟩) runW
  have hhist : fR.history = fW.history := (congrArg Machine.history hsim.1).symm
  exact ⟨cs, fR, runR, (k3Sim_complete_iff hsim).mp doneW, by rw [hhist, ← k3Env_dataRace_iff]; exact hndrfW⟩

/-- **Raw-launch Negative Control 1 (`scope="sys"` → `scope="gpu"` directly on `Nested.threadLaunchWithPutBlock`).** -/
theorem k3Raw_neg_scope_gpu (w : CellWrites) (init : DistState) (hin : K3Inputs init) :
    ¬ DRF (k3RawLaunchOf k3SpecGpu w) init := by
  intro hdrfR
  apply k3_neg_scope_gpu w init hin
  intro cs fW runW
  obtain ⟨fR, runR, hsim⟩ := k3Wrap_sim_raw (stScope := "gpu") (waitScope := "gpu") (waitSem := "acquire")
    (sm := .atomic .gpu .release) (wm := .atomic .gpu .acquire)
    k3Args_ofProgram_gpu (k3Start_gpu w) (Or.inr ⟨rfl, rfl⟩) (Or.inr (Or.inl ⟨rfl, rfl, rfl⟩)) runW
  have hhist : fW.history = fR.history := congrArg Machine.history hsim.1
  rw [hhist, k3Env_dataRace_iff]
  exact hdrfR cs fR runR

/-- **Raw-launch Negative Control 2 (`semantics="acquire"` → `semantics="volatile"` directly on `Nested.threadLaunchWithPutBlock`).** -/
theorem k3Raw_neg_volatile_wait (w : CellWrites) (init : DistState) (hin : K3Inputs init) :
    ¬ DRF (k3RawLaunchOf k3SpecVolatile w) init := by
  intro hdrfR
  apply k3_neg_volatile_wait w init hin
  intro cs fW runW
  obtain ⟨fR, runR, hsim⟩ := k3Wrap_sim_raw (stScope := "sys") (waitScope := "sys") (waitSem := "volatile")
    (sm := .atomic .sys .release) (wm := .plain)
    k3Args_ofProgram_volatile (k3Start_volatile w) (Or.inl ⟨rfl, rfl⟩) (Or.inr (Or.inr ⟨rfl, rfl, rfl⟩)) runW
  have hhist : fW.history = fR.history := congrArg Machine.history hsim.1
  rw [hhist, k3Env_dataRace_iff]
  exact hdrfR cs fR runR

/-! ## 9. Axiom Hygiene and Trust Assumption Audit -/

#axiomsClean k3Spec_valid
#axiomsClean k3SpecGpu_valid
#axiomsClean k3SpecVolatile_valid
#axiomsClean k3ThreadBody_ok
#axiomsClean k3ThreadBody_gpu
#axiomsClean k3ThreadBody_volatile
#axiomsClean k3Args_ofProgram
#axiomsClean k3_putBlock_elems
#axiomsClean k3_soundLaunch
#axiomsClean k3_drf
#axiomsClean k3_no_fault
#axiomsClean k3_hb_delivery_before_wait
#axiomsClean k3_post
#axiomsClean k3_result_matches_s7_allGather
#axiomsClean k3_implementsAll_completes
#axiomsClean k3_concrete_witness
#axiomsClean k3_neg_scope_gpu
#axiomsClean k3_neg_volatile_wait
#axiomsClean k3Raw_sim_wrap
#axiomsClean k3Wrap_sim_raw
#axiomsClean k3Raw_drf
#axiomsClean k3Raw_no_fault
#axiomsClean k3Raw_post
#axiomsClean k3Raw_hb_delivery_before_wait
#axiomsClean k3Raw_completes
#axiomsClean k3Raw_neg_scope_gpu
#axiomsClean k3Raw_neg_volatile_wait

/--
info: Trust assumptions used by k3_implementsAll_completes:
  none
-/
#guard_msgs in #print_trust_assumptions k3_implementsAll_completes
/--
info: Trust assumptions used by k3_hb_delivery_before_wait:
  none
-/
#guard_msgs in #print_trust_assumptions k3_hb_delivery_before_wait
/--
info: Trust assumptions used by k3_neg_scope_gpu:
  none
-/
#guard_msgs in #print_trust_assumptions k3_neg_scope_gpu
/--
info: Trust assumptions used by k3_neg_volatile_wait:
  none
-/
#guard_msgs in #print_trust_assumptions k3_neg_volatile_wait
/--
info: Trust assumptions used by k3Raw_drf:
  none
-/
#guard_msgs in #print_trust_assumptions k3Raw_drf
/--
info: Trust assumptions used by k3Raw_no_fault:
  none
-/
#guard_msgs in #print_trust_assumptions k3Raw_no_fault
/--
info: Trust assumptions used by k3Raw_post:
  none
-/
#guard_msgs in #print_trust_assumptions k3Raw_post
/--
info: Trust assumptions used by k3Raw_completes:
  none
-/
#guard_msgs in #print_trust_assumptions k3Raw_completes
/--
info: Trust assumptions used by k3Raw_neg_scope_gpu:
  none
-/
#guard_msgs in #print_trust_assumptions k3Raw_neg_scope_gpu
/--
info: Trust assumptions used by k3Raw_neg_volatile_wait:
  none
-/
#guard_msgs in #print_trust_assumptions k3Raw_neg_volatile_wait

end VeriTile.Bench.TileScaleTutorials.T03.K3Correct

