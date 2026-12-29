import bench.tilelang.tutorials.T03.References.K4AllGatherPush2D
import VeriTile.TileLang.Scale.ResolverProgram
import VeriTile.TileLang.Scale.Scoped
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.Dist.Spec.AllGather
import VeriTile.Dist.Judgment
import VeriTile.Dist.ScopeCheck
import VeriTile.Meta.StatementAudit
import Mathlib.Tactic.FinCases

/-! # TileScale Tutorial 03 (K4) — Shared-Frontend 2D Push-Relay AllGather S4 Proof (#2774)

Proves S4 safety (`SoundLaunch`, `DRF`, `NoFault`, `ImplementsAll`) against S7 `allGather`,
explicit 2-hop relay `HB` (Hop-1 store → Hop-1 CTA `RoundEdge` → Hop-1 `sys.release` →
Hop-2 `sys.acquire` wait → Hop-2 CTA `RoundEdge` → Hop-2 relay load, zero `CountingEdge`s),
completion (`Completes`), concrete non-vacuity witness, and AST negative controls directly on
the elaborated `tilescale { ... }` quotation `References.K4AllGatherPush2D.program` lowered
through the shared per-agent TileScale front end: `Program.bind` + `ScaleArgs.ofProgram` +
`Program.threadBody` + `Nested.threadLaunchWithPutBlock` (`Nested.programWithPutBlock` +
`PutBlockCut.resolvePutBlock`), with zero dependency on `bench/tilelang/tutorials/Common.lean`.

## Scope disclosure (E-TS1)
- **Project-authored port & shared per-agent TileScale front end:** `References.K4AllGatherPush2D.program`
  is a project-authored port of repaired T03 K4 targeting TileScale `71e71457` (the pinned upstream
  TileScale tree has no such tutorial), lowered directly through `Program.bind`, `ScaleArgs.ofProgram`,
  `Program.threadBody`, and `Nested.threadLaunchWithPutBlock` (`Nested.programWithPutBlock` +
  `PutBlockCut.resolvePutBlock`), including real 4-thread CTA `T.sync_threads()` barriers via
  `SyncCut` and rostered `RoundEdge` (with 2 sequential barrier epochs on every Hop-2 relay CTA).
- **Intra-node / logical-node 2D only (E-TS1):** TileScale `71e71457` provides single-node
  multi-GPU CUDA IPC/VMM peer operations (`reach := .global`). Physical multi-node RDMA/NVSHMEM
  is outside TileScale scope; here the reduced instance `NNODES = 2`, `WORLD_SIZE = 4` (`2 × 2`
  logical nodes of `LOCAL_WORLD_SIZE = 2` ranks each) exercises the complete 2D push-relay
  algorithm: all 4 Hop-1 cross-logical-node transfers, all 4 intra-node direct transfers, all 4
  diagonal Hop-2 relays, and all 4 waiting CTAs (64 thread agents total).
- **Reduced geometry & `dtype` specialization:** `NNODES = 2`, `WORLD_SIZE = 4`,
  `ELEMS_PER_RANK = 16`, `SIGNAL_VALUE = 11`, `THREADS = 4`, `dtype = "int32"`. With `int32`
  (`c = 16 / 4 = 4` elements per 16-byte chunk), `ELEMS_PER_RANK = 16` forms 4 full 16-byte chunks
  so `PutBlockCut.elems 4 4 16 t = [4*t, 4*t+1, 4*t+2, 4*t+3]` is non-empty for every thread
  `t ∈ {0, 1, 2, 3}`, every start offset `rank * 16` / `segment * 16` is 16-byte aligned, and
  `tx ∈ {0, 1, 2, 3}` covers all 3 remote peers `tx < WORLD_SIZE ∧ tx ≠ rank` on every waiter CTA.
- **AST negative controls directly on `K4AllGatherPush2D.program` (one kind of change, every site):**
  1. `k4_neg_scope_gpu`: mutating every `scope="sys"` → `scope="gpu"` in `K4AllGatherPush2D.program`
     passes `Nested.threadLaunchWithPutBlock` and yields a reachable S4 **2-hop relay payload
     `DataRace`** on `bufAddr 0 32` (`¬ DRF`).
  2. `k4_neg_volatile_wait`: mutating every `semantics="acquire"` → `semantics="volatile"` in
     `K4AllGatherPush2D.program` passes `Nested.threadLaunchWithPutBlock` and yields a reachable S4
     **2-hop relay payload `DataRace`** on `bufAddr 0 32` (`¬ DRF`).

Status: UNSIGNED. Standard-axiom kernel-checked proof, zero `CountingEdge`s,
`#print_trust_assumptions` = `none`. -/
namespace VeriTile.Bench.TileScaleTutorials.T03.K4Correct

open Lean VeriTile VeriTile.Triton VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Dist VeriTile.Dist.Primitive
open VeriTile.Bench.TileScaleTutorials.T03.References
open scoped Classical

/-! ## 1. Addresses, 2×2 Routing Geometry, Symmetric Heap, Roster, and AST Specialization -/

def bufReg (n : Name) : RegionName := ⟨n.toString⟩
def bufAddr (r off : Nat) : Addr := ⟨.global r, bufReg `symm_buf, off⟩
def flagAddr (r off : Nat) : Addr := ⟨.global r, bufReg `symm_flag, off⟩

def k4Thread (r pid t : Nat) : Agent := .thread ⟨r, [pid]⟩ 0 t

def k4Symm : RegionName → Bool :=
  fun reg => reg == bufReg `symm_buf || reg == bufReg `symm_flag

def k4SigRegion : Addr → Option Frontend.SignalRegion.Reading :=
  fun p => if p.region == bufReg `symm_flag then some .int32 else none

def k4PhaseObj (r pid : Nat) : Counter :=
  SyncCut.phaseObject ⟨r, [pid]⟩ 4

def k4Roster : Counter → Option (List Agent)
  | .phase ⟨r, [pid]⟩ id =>
    if r < 4 ∧ pid < 4 ∧ id = blockPhaseId [] ((4 + 31) / 32) then
      some [k4Thread r pid 0, k4Thread r pid 1, k4Thread r pid 2, k4Thread r pid 3]
    else none
  | _ => none

def k4Cells : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other := fun s p q v h => s.cell_putCell_ne h v
  local_frame := by intro s p v a; cases a <;> rfl
  commute := fun s p q u v h => s.putCell_commute h u v

def k4StubState : DistState where
  numRanks := 4
  cell _ := .of .nat 0
  context _ := ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩

/-- Destination peer, source segment, and relay predicate for CTA `(r, pid)` in 2×2 K4. -/
def k4Peer (r pid : Nat) : Nat :=
  if pid % 2 = r % 2 then (pid / 2) * 2 + r % 2 else (r / 2) * 2 + pid % 2

def k4Seg (r pid : Nat) : Nat :=
  if pid % 2 = r % 2 then r else (pid / 2) * 2 + r % 2

def k4IsRelay (r pid : Nat) : Bool :=
  decide (pid % 2 ≠ r % 2 ∧ pid / 2 ≠ r / 2)

private theorem k4Peer_lt {r pid : Fin 4} : k4Peer r.val pid.val < 4 := by
  fin_cases r <;> fin_cases pid <;> decide

private theorem k4Seg_lt {r pid : Fin 4} : k4Seg r.val pid.val < 4 := by
  fin_cases r <;> fin_cases pid <;> decide

def k4PeerFin (r pid : Fin 4) : Fin 4 := ⟨k4Peer r.val pid.val, k4Peer_lt⟩
def k4SegFin (r pid : Fin 4) : Fin 4 := ⟨k4Seg r.val pid.val, k4Seg_lt⟩

private theorem k4PeerFin_val (r pid : Fin 4) : (k4PeerFin r pid).val = k4Peer r.val pid.val := rfl
private theorem k4SegFin_val (r pid : Fin 4) : (k4SegFin r pid).val = k4Seg r.val pid.val := rfl

private theorem k4_direct_peer_seg {r pid : Fin 4} (hne : pid ≠ r) (hnotRel : k4IsRelay r.val pid.val = Bool.false) :
    k4Peer r.val pid.val = pid.val ∧ k4Seg r.val pid.val = r.val := by
  fin_cases r <;> fin_cases pid <;> simp_all [k4Peer, k4Seg, k4IsRelay]

private theorem k4_relay_props {r pid : Fin 4} (hrel : k4IsRelay r.val pid.val = Bool.true) :
    pid ≠ r ∧
    k4Peer r.val pid.val ≠ r.val ∧
    k4Seg r.val pid.val ≠ r.val ∧
    k4Peer r.val pid.val ≠ k4Seg r.val pid.val ∧
    r.val % 2 = k4Seg r.val pid.val % 2 ∧
    k4IsRelay (k4Seg r.val pid.val) r.val = Bool.false ∧
    k4Peer (k4Seg r.val pid.val) r.val = r.val ∧
    k4Seg (k4Seg r.val pid.val) r.val = k4Seg r.val pid.val := by
  fin_cases r <;> fin_cases pid <;> simp_all [k4Peer, k4Seg, k4IsRelay]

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
  · intro h; exact ⟨Space.global.inj (congrArg Addr.space h), congrArg Addr.offset h⟩
  · rintro ⟨rfl, rfl⟩; rfl

private theorem flagAddr_eq_iff {r1 o1 r2 o2 : Nat} :
    flagAddr r1 o1 = flagAddr r2 o2 ↔ r1 = r2 ∧ o1 = o2 := by
  constructor
  · intro h; exact ⟨Space.global.inj (congrArg Addr.space h), congrArg Addr.offset h⟩
  · rintro ⟨rfl, rfl⟩; rfl

private theorem k4Thread_eq_iff {r1 p1 t1 r2 p2 t2 : Nat} :
    k4Thread r1 p1 t1 = k4Thread r2 p2 t2 ↔ r1 = r2 ∧ p1 = p2 ∧ t1 = t2 := by
  constructor
  · intro h
    simp only [k4Thread, Agent.thread.injEq, Cta.mk.injEq, List.cons.injEq, and_true] at h
    exact ⟨h.1.1, h.1.2, h.2.2⟩
  · rintro ⟨rfl, rfl, rfl⟩; rfl

/-! ### AST Specialization and Single-Kind AST Mutators Directly on `K4AllGatherPush2D.program` -/

private def k4BindArgs : List (Name × Value) :=
  [(`NNODES, .integer 2), (`WORLD_SIZE, .integer 4), (`ELEMS_PER_RANK, .integer 16),
   (`SIGNAL_VALUE, .integer 11), (`THREADS, .integer 4), (`dtype, .string "int32")]

def k4Spec? : Except String Program :=
  K4AllGatherPush2D.program.bind k4BindArgs

def k4Spec : Program := k4Spec?.toOption.getD K4AllGatherPush2D.program

private def replaceKwInArgs (key : Name) (oldVal newVal : String) : List Argument → List Argument
  | [] => []
  | .keyword k (.string s) :: rest =>
    (if k == key && s == oldVal then .keyword k (.string newVal) else .keyword k (.string s)) ::
      replaceKwInArgs key oldVal newVal rest
  | a :: rest => a :: replaceKwInArgs key oldVal newVal rest

private def replaceKwStmt (key : Name) (oldVal newVal : String) : Nat → Statement → Statement
  | 0, s => s
  | fuel + 1, s =>
    match s with
    | .invoke fn args => .invoke fn (replaceKwInArgs key oldVal newVal args)
    | .branch c yes no =>
      .branch c (yes.map (replaceKwStmt key oldVal newVal fuel)) (no.map (replaceKwStmt key oldVal newVal fuel))
    | .loop bs it args body => .loop bs it args (body.map (replaceKwStmt key oldVal newVal fuel))
    | .kernel g args body => .kernel g args (body.map (replaceKwStmt key oldVal newVal fuel))
    | .role r body => .role r (body.map (replaceKwStmt key oldVal newVal fuel))
    | .whileLoop c body => .whileLoop c (body.map (replaceKwStmt key oldVal newVal fuel))
    | other => other

private def mutateProgramKw (key : Name) (oldVal newVal : String) (p : Program) : Program :=
  match p.definition with
  | .factory f macros prim ret =>
    { p with
      definition := .factory f macros
        ({ prim with body := prim.body.map (replaceKwStmt key oldVal newVal 16) }) ret }
  | .direct proc =>
    { p with
      definition := .direct
        ({ proc with body := proc.body.map (replaceKwStmt key oldVal newVal 16) }) }

/-- AST mutant 1: every `scope="sys"` → `scope="gpu"` directly on `K4AllGatherPush2D.program`. -/
def k4SpecGpu? : Except String Program :=
  (mutateProgramKw `scope "sys" "gpu" K4AllGatherPush2D.program).bind k4BindArgs

def k4SpecGpu : Program := k4SpecGpu?.toOption.getD k4Spec

/-- AST mutant 2: every `semantics="acquire"` → `semantics="volatile"` directly on `K4AllGatherPush2D.program`. -/
def k4SpecVolatile? : Except String Program :=
  (mutateProgramKw `semantics "acquire" "volatile" K4AllGatherPush2D.program).bind k4BindArgs

def k4SpecVolatile : Program := k4SpecVolatile?.toOption.getD k4Spec

theorem k4Spec_valid :
    k4Spec? = .ok k4Spec ∧
    k4Spec.accepted = Bool.true ∧
    k4Spec.noncoherentLoadsAccepted = Bool.true :=
  ⟨rfl, by decide +kernel, by decide +kernel⟩

theorem k4SpecGpu_valid :
    k4SpecGpu? = .ok k4SpecGpu ∧
    k4SpecGpu.accepted = Bool.true ∧
    k4SpecGpu.noncoherentLoadsAccepted = Bool.true :=
  ⟨rfl, by decide +kernel, by decide +kernel⟩

theorem k4SpecVolatile_valid :
    k4SpecVolatile? = .ok k4SpecVolatile ∧
    k4SpecVolatile.accepted = Bool.true ∧
    k4SpecVolatile.noncoherentLoadsAccepted = Bool.true :=
  ⟨rfl, by decide +kernel, by decide +kernel⟩

/-! ## 2. Shared Front-End Lowering (`Program.threadBody`, `ScaleArgs.ofProgram`, `Nested.threadLaunchWithPutBlock`) -/

def k4SyncStmt : Statement := .invoke `T.sync_threads []

def k4Hop1PutArgs : List Argument :=
  [.pos (.call `T.address_of [.pos (.index `symm_buf [.atIndex (.ident `rank), .atIndex (.integer 0)])]),
   .pos (.call `T.address_of [.pos (.index `symm_buf [.atIndex (.ident `rank), .atIndex (.integer 0)])]),
   .pos (.integer 16),
   .keyword `dst_pe (.ident `peer)]

def k4Hop1PutStmt : Statement := .invoke `T.put_block k4Hop1PutArgs

def k4Hop1StStmt (stScope : String) : Statement :=
  .invoke `T.st
    [.pos (.index `symm_flag [.atIndex (.ident `rank)]),
     .pos (.integer 11),
     .keyword `scope (.string stScope),
     .keyword `sem (.string "release"),
     .keyword `dst_pe (.ident `peer)]

def k4Hop1StBranch (stScope : String) : Statement :=
  .branch (.binary .eq (.ident `tx) (.integer 0)) [k4Hop1StStmt stScope] []

def k4WaiterWaitStmt (waitScope waitSem : String) : Statement :=
  .invoke `T.wait_eq
    [.pos (.index `symm_flag [.atIndex (.ident `tx)]),
     .pos (.integer 11),
     .keyword `scope (.string waitScope),
     .keyword `semantics (.string waitSem)]

def k4RelayWaitStmt (waitScope waitSem : String) : Statement :=
  .invoke `T.wait_eq
    [.pos (.index `symm_flag [.atIndex (.ident `segment)]),
     .pos (.integer 11),
     .keyword `scope (.string waitScope),
     .keyword `semantics (.string waitSem)]

def k4ElsePutArgs : List Argument :=
  [.pos (.call `T.address_of [.pos (.index `symm_buf [.atIndex (.ident `segment), .atIndex (.integer 0)])]),
   .pos (.call `T.address_of [.pos (.index `symm_buf [.atIndex (.ident `segment), .atIndex (.integer 0)])]),
   .pos (.integer 16),
   .keyword `dst_pe (.ident `peer)]

def k4ElsePutStmt : Statement := .invoke `T.put_block k4ElsePutArgs

def k4ElseStStmt (stScope : String) : Statement :=
  .invoke `T.st
    [.pos (.index `symm_flag [.atIndex (.ident `segment)]),
     .pos (.integer 11),
     .keyword `scope (.string stScope),
     .keyword `sem (.string "release"),
     .keyword `dst_pe (.ident `peer)]

def k4ElseStBranch (stScope : String) : Statement :=
  .branch (.binary .eq (.ident `tx) (.integer 0)) [k4ElseStStmt stScope] []

def k4LocalWorldExpr : Value := .binary .floorDiv (.integer 4) (.integer 2)

def k4MainBranch (stScope waitScope waitSem : String) : Statement :=
  .branch (.binary .eq (.ident `peer_local_rank) (.ident `local_rank))
    [.branch (.binary .ne (.ident `pid) (.ident `rank))
      [.assign (.variable `peer)
        (.binary .add (.binary .mul (.ident `peer_node_id) k4LocalWorldExpr) (.ident `local_rank)),
       k4Hop1PutStmt,
       k4SyncStmt,
       k4Hop1StBranch stScope]
      [.branch (.binary .and (.binary .lt (.ident `tx) (.integer 4)) (.binary .ne (.ident `tx) (.ident `rank)))
        [k4WaiterWaitStmt waitScope waitSem] [],
       k4SyncStmt]]
    [.assign (.variable `peer)
      (.binary .add (.binary .mul (.ident `node_id) k4LocalWorldExpr) (.ident `peer_local_rank)),
     .assign (.variable `segment)
      (.binary .add (.binary .mul (.ident `peer_node_id) k4LocalWorldExpr) (.ident `local_rank)),
     .branch (.binary .ne (.ident `peer_node_id) (.ident `node_id))
      [.branch (.binary .eq (.ident `tx) (.integer 0)) [k4RelayWaitStmt waitScope waitSem] [],
       k4SyncStmt]
      [],
     k4ElsePutStmt,
     k4SyncStmt,
     k4ElseStBranch stScope]

def k4PreludeTail : List Statement :=
  [.assign (.variable `node_id) (.binary .floorDiv (.ident `rank) k4LocalWorldExpr),
   .assign (.variable `local_rank) (.binary .mod (.ident `rank) k4LocalWorldExpr),
   .assign (.variable `peer_node_id) (.binary .floorDiv (.ident `pid) k4LocalWorldExpr),
   .assign (.variable `peer_local_rank) (.binary .mod (.ident `pid) k4LocalWorldExpr)]

def k4ExpectedCode (stScope waitScope waitSem : String) : List Statement :=
  [.assign (.variable `rank) (.call `T.get_rank []),
   .assign (.variable `tx) (.call `T.get_thread_binding [.pos (.integer 0)])] ++
  k4PreludeTail ++ [k4MainBranch stScope waitScope waitSem]

def k4ThreadBodyOf? (p : Program) : Except String Scale.ThreadBody :=
  p.threadBody

def k4LaunchBodyOf (p : Program) : List Statement :=
  SyncCut.declareThreads 4 :: MemCut.declareRanks 4 ::
    ((k4ThreadBodyOf? p).toOption.map (·.code)).getD []

theorem k4ThreadBody_ok :
    k4ThreadBodyOf? k4Spec = .ok ⟨[], k4ExpectedCode "sys" "sys" "acquire"⟩ ∧
    Nested.uniformCheck (k4LaunchBodyOf k4Spec) = .ok () :=
  ⟨rfl, by decide +kernel⟩

theorem k4ThreadBody_gpu :
    k4ThreadBodyOf? k4SpecGpu = .ok ⟨[], k4ExpectedCode "gpu" "gpu" "acquire"⟩ ∧
    Nested.uniformCheck (k4LaunchBodyOf k4SpecGpu) = .ok () :=
  ⟨rfl, by decide +kernel⟩

theorem k4ThreadBody_volatile :
    k4ThreadBodyOf? k4SpecVolatile = .ok ⟨[], k4ExpectedCode "sys" "sys" "volatile"⟩ ∧
    Nested.uniformCheck (k4LaunchBodyOf k4SpecVolatile) = .ok () :=
  ⟨rfl, by decide +kernel⟩

/-- Per-thread `ScaleArgs` built directly from `p` via `ScaleArgs.ofProgram`. -/
def k4ArgsOf? (p : Program) (r pid t : Nat) : Except String ScaleArgs :=
  ScaleArgs.ofProgram p r 4 [pid] [t, 0, 0] k4Symm k4SigRegion .triv Ops.supportConservative

abbrev k4Args? (r pid t : Nat) : Except String ScaleArgs := k4ArgsOf? k4Spec r pid t

/-- Canonical `ScaleArgs` matching `ScaleArgs.ofProgram` for `(r, pid, t)`. -/
def k4Args (r pid t : Nat) : ScaleArgs where
  rank := r
  numRanks := 4
  cta := ⟨r, [pid]⟩
  grid := [4]
  binders := [`pid]
  threads := [4, 1, 1]
  threadCoord := [t, 0, 0]
  symmetric := k4Symm
  signalRegion := k4SigRegion
  tensors :=
    [(`symm_buf, .region ⟨bufAddr r 0, Expr.denseAxes [4, 16], .int, Bool.false⟩),
     (`symm_flag, .region ⟨flagAddr r 0, Expr.denseAxes [4], .int, Bool.false⟩)]
  allocs := []
  rounding := .triv
  support := Ops.supportConservative

theorem k4Args_ofProgram (r pid t : Fin 4) :
    k4Args? r.val pid.val t.val = .ok (k4Args r.val pid.val t.val) := by
  unfold k4Args? k4ArgsOf? ScaleArgs.ofProgram ScaleArgs.ofProgramCore
  rw [k4Spec_valid.2.1]
  fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl'

theorem k4Args_ofProgram_gpu (r pid t : Fin 4) :
    k4ArgsOf? k4SpecGpu r.val pid.val t.val = .ok (k4Args r.val pid.val t.val) := by
  unfold k4ArgsOf? ScaleArgs.ofProgram ScaleArgs.ofProgramCore
  rw [k4SpecGpu_valid.2.1]
  fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl'

theorem k4Args_ofProgram_volatile (r pid t : Fin 4) :
    k4ArgsOf? k4SpecVolatile r.val pid.val t.val = .ok (k4Args r.val pid.val t.val) := by
  unfold k4ArgsOf? ScaleArgs.ofProgram ScaleArgs.ofProgramCore
  rw [k4SpecVolatile_valid.2.1]
  fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl'

theorem k4Args_threadAgent (r pid : Nat) (t : Fin 4) :
    (k4Args r pid t.val).threadAgent = k4Thread r pid t.val := by
  fin_cases t <;>
    simp [k4Args, k4Thread, ScaleArgs.threadAgent, ScaleArgs.warpIdx,
      ScaleArgs.linearThreadIdx, warpSize]

/-- Participating thread map built directly from `ScaleArgs.ofProgram`. -/
def k4ThreadsOf (p : Program) : Agent → Option ScaleArgs
  | .thread ⟨r, [pid]⟩ 0 t =>
    if r < 4 ∧ pid < 4 ∧ t < 4 then (k4ArgsOf? p r pid t).toOption else none
  | _ => none

/-- S4 launch environment for K4 (`reach := .global`, symmetric `symm_buf` and `symm_flag`,
rostered 4-thread CTA phase barriers for `T.sync_threads()`). -/
def k4Env (w : CellWrites) : Dist.Launch Unit where
  program a := ⟨fun _ => ⟨a, some, fun _ => ∅, fun _ => ∅⟩, fun _ _ => .finish⟩
  start _ := none
  symm := k4Symm
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster := k4Roster
  cells := w

/-- Raw shared-frontend S4 launch directly from `Nested.threadLaunchWithPutBlock`. -/
noncomputable def k4RawLaunchOf (p : Program) (w : CellWrites) :
    Dist.Launch (Except String Cursor) :=
  Nested.threadLaunchWithPutBlock (k4Env w) k4StubState (k4ThreadsOf p) (k4LaunchBodyOf p) [`symm_flag]

/-- A cursor program state tagged with its owning agent and `Expr.Scoped` invariant. -/
structure K4PC where
  owner : Agent
  pc : Except String Cursor
  isScoped : ∀ p, pc = .ok p → Expr.Scoped owner p.names

private def noRunSeg (a : Agent) : Segment := ⟨a, fun _ => none, fun _ => ∅, fun _ => ∅⟩

private theorem noRunSeg_footprintSound (a : Agent) : (noRunSeg a).FootprintSound := by
  constructor
  · intro _ _ h; cases h
  · intro _ _ h; cases h
  · intro _ _ _ _; exact ⟨rfl, rfl, fun _ h => by cases h⟩

/-- Lift `raw.program a` to `K4PC`, restricting `segment` to `s.owner = a` (so `s.isScoped`
discharges `FootprintSound` for every `s : K4PC`) and wrapping singleton same-agent emissions. -/
noncomputable def k4ScopeProg (raw : Dist.Launch (Except String Cursor)) (a : Agent) :
    AgentProgram K4PC where
  segment s := if s.owner = a then (raw.program a).segment s.pc else noRunSeg a
  next s σ :=
    if s.owner = a then
      match (raw.program a).next s.pc σ with
      | .finish => .finish
      | .emitGroup h t k =>
        if t = [] ∧ h.actor = a then
          .emitGroup h [] fun vs =>
            if hs : ∀ p, k vs = .ok p → Expr.Scoped a p.names then K4PC.mk a (k vs) hs
            else K4PC.mk a (.error "unscoped") (fun _ h' => by cases h')
        else .finish
    else .finish

/-- Shared-frontend S4 `Launch` for K4 over `K4PC`, built directly on `k4RawLaunchOf`
(`Nested.threadLaunchWithPutBlock`). -/
noncomputable def k4LaunchOf (p : Program) (w : CellWrites) : Dist.Launch K4PC where
  program := k4ScopeProg (k4RawLaunchOf p w)
  start a := match (k4RawLaunchOf p w).start a with
    | none => none
    | some pc =>
      if hs : ∀ q, pc = .ok q → Expr.Scoped a q.names then some (K4PC.mk a pc hs)
      else none
  symm := k4Symm
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster := k4Roster
  cells := w

noncomputable abbrev k4Launch (w : CellWrites) : Dist.Launch K4PC := k4LaunchOf k4Spec w

/-! ## 3. Exact Stage Cursors and Reduction of `Nested.programWithPutBlock` -/

theorem k4_putBlock_elems (t : Fin 4) :
    PutBlockCut.elems 4 4 16 t.val = [4 * t.val, 4 * t.val + 1, 4 * t.val + 2, 4 * t.val + 3] := by
  fin_cases t <;> decide

private theorem k4_putBlock_elems_get (t : Fin 4) (j : Fin 4) :
    (PutBlockCut.elems 4 4 16 t.val)[j.val]? = some (4 * t.val + j.val) := by
  fin_cases t <;> fin_cases j <;> decide

private theorem k4_putBlock_elems_len (t : Fin 4) :
    (PutBlockCut.elems 4 4 16 t.val).length = 4 := by
  fin_cases t <;> decide

def k4InitNames (r pid : Nat) : List (Name × Expr.Scalar) :=
  [(`pid, .integer pid),
   (`symm_buf, .region ⟨bufAddr r 0, Expr.denseAxes [4, 16], .int, Bool.false⟩),
   (`symm_flag, .region ⟨flagAddr r 0, Expr.denseAxes [4], .int, Bool.false⟩)]

def k4Fixed : List Name := [`symm_buf, `symm_flag, `pid]

def k4ActiveNames (r pid t : Nat) : List (Name × Expr.Scalar) :=
  [(`peer_local_rank, .integer (pid % 2)),
   (`peer_node_id, .integer (pid / 2)),
   (`local_rank, .integer (r % 2)),
   (`node_id, .integer (r / 2)),
   (`tx, .integer t),
   (`rank, .integer r),
   (MemCut.ranksName, .integer 4),
   (SyncCut.threadsName, .integer 4)] ++ k4InitNames r pid

def k4Hop1Names (r pid t : Nat) : List (Name × Expr.Scalar) :=
  (`peer, .integer (k4Peer r pid)) :: k4ActiveNames r pid t

def k4ElseNames (r pid t : Nat) : List (Name × Expr.Scalar) :=
  (`segment, .integer (k4Seg r pid)) :: (`peer, .integer (k4Peer r pid)) :: k4ActiveNames r pid t

def k4SendBaseNames (r pid t : Nat) : List (Name × Expr.Scalar) :=
  if pid % 2 = r % 2 then k4Hop1Names r pid t else k4ElseNames r pid t

def k4SendPutStmt (r pid : Nat) : Statement :=
  if pid % 2 = r % 2 then k4Hop1PutStmt else k4ElsePutStmt

def k4SendPutArgs (r pid : Nat) : List Argument :=
  if pid % 2 = r % 2 then k4Hop1PutArgs else k4ElsePutArgs

def k4SendStStmt (stScope : String) (r pid : Nat) : Statement :=
  if pid % 2 = r % 2 then k4Hop1StStmt stScope else k4ElseStStmt stScope

def k4SendStBranch (stScope : String) (r pid : Nat) : Statement :=
  if pid % 2 = r % 2 then k4Hop1StBranch stScope else k4ElseStBranch stScope

def k4RelayPhase1Names (r pid t : Nat) : List (Name × Expr.Scalar) :=
  (SyncCut.phaseName, .integer 1) :: k4ElseNames r pid t

def k4RelayPhase2Names (r pid t : Nat) : List (Name × Expr.Scalar) :=
  (SyncCut.phaseName, .integer 2) :: (SyncCut.phaseName, .integer 1) :: k4ElseNames r pid t

def k4RelayPhase3Names (r pid t : Nat) : List (Name × Expr.Scalar) :=
  (SyncCut.phaseName, .integer 3) :: k4RelayPhase2Names r pid t

def k4RelayPhase4Names (r pid t : Nat) : List (Name × Expr.Scalar) :=
  (SyncCut.phaseName, .integer 4) :: k4RelayPhase3Names r pid t

def k4InitCur (stScope waitScope waitSem : String) (r pid t : Nat) : Cursor where
  names := k4InitNames r pid
  fixed := k4Fixed
  floats := none
  todo :=
    [SyncCut.declareThreads 4, MemCut.declareRanks 4,
     .assign (.variable `rank) (.integer r),
     .assign (.variable `tx) (.integer t)] ++
    k4PreludeTail ++ [k4MainBranch stScope waitScope waitSem]
  signals := [`symm_flag]

-- Waiter CTA cursors (`pid = r`)
def k4WaitSyncArrCur (r pid t : Nat) : Cursor where
  names := k4ActiveNames r pid t
  fixed := k4Fixed
  floats := none
  todo := [k4SyncStmt]
  signals := [`symm_flag]

def k4WaitSyncWaitCur (r pid t : Nat) : Cursor where
  names := (SyncCut.phaseName, .integer 1) :: k4ActiveNames r pid t
  fixed := k4Fixed
  floats := none
  todo := [k4SyncStmt]
  signals := [`symm_flag]

def k4WaitDoneCur (r pid t : Nat) : Cursor where
  names := (SyncCut.phaseName, .integer 2) :: (SyncCut.phaseName, .integer 1) :: k4ActiveNames r pid t
  fixed := k4Fixed
  floats := none
  todo := []
  signals := [`symm_flag]

-- Direct Sender cursors (`pid ≠ r ∧ ¬ k4IsRelay r pid`, unifying Hop-1 & Intra-Node Direct)
def k4SendPutCur (stScope : String) (r pid t k : Nat) (val : Option Expr.Scalar) : Cursor where
  names := PutCut.bind k val (k4SendBaseNames r pid t)
  fixed := k4Fixed
  floats := none
  todo := [k4SendPutStmt r pid, k4SyncStmt, k4SendStBranch stScope r pid]
  signals := [`symm_flag]

def k4SendSyncArrCur (stScope : String) (r pid t : Nat) : Cursor where
  names := k4SendBaseNames r pid t
  fixed := k4Fixed
  floats := none
  todo := [k4SyncStmt, k4SendStBranch stScope r pid]
  signals := [`symm_flag]

def k4SendSyncWaitCur (stScope : String) (r pid t : Nat) : Cursor where
  names := (SyncCut.phaseName, .integer 1) :: k4SendBaseNames r pid t
  fixed := k4Fixed
  floats := none
  todo := [k4SyncStmt, k4SendStBranch stScope r pid]
  signals := [`symm_flag]

def k4SendAfterSyncCur (stScope : String) (r pid t : Nat) : Cursor where
  names := (SyncCut.phaseName, .integer 2) :: (SyncCut.phaseName, .integer 1) :: k4SendBaseNames r pid t
  fixed := k4Fixed
  floats := none
  todo := [k4SendStBranch stScope r pid]
  signals := [`symm_flag]

def k4SendDoneCur (r pid t : Nat) : Cursor where
  names := (SyncCut.phaseName, .integer 2) :: (SyncCut.phaseName, .integer 1) :: k4SendBaseNames r pid t
  fixed := k4Fixed
  floats := none
  todo := []
  signals := [`symm_flag]

-- Hop-2 Relay cursors (`k4IsRelay r pid = true`, two barrier epochs!)
def k4RelaySync1ArrCur (stScope : String) (r pid t : Nat) : Cursor where
  names := k4ElseNames r pid t
  fixed := k4Fixed
  floats := none
  todo := [k4SyncStmt, k4ElsePutStmt, k4SyncStmt, k4ElseStBranch stScope]
  signals := [`symm_flag]

def k4RelaySync1WaitCur (stScope : String) (r pid t : Nat) : Cursor where
  names := k4RelayPhase1Names r pid t
  fixed := k4Fixed
  floats := none
  todo := [k4SyncStmt, k4ElsePutStmt, k4SyncStmt, k4ElseStBranch stScope]
  signals := [`symm_flag]

def k4RelayPutCur (stScope : String) (r pid t k : Nat) (val : Option Expr.Scalar) : Cursor where
  names := PutCut.bind k val (k4RelayPhase2Names r pid t)
  fixed := k4Fixed
  floats := none
  todo := [k4ElsePutStmt, k4SyncStmt, k4ElseStBranch stScope]
  signals := [`symm_flag]

def k4RelaySync2ArrCur (stScope : String) (r pid t : Nat) : Cursor where
  names := k4RelayPhase2Names r pid t
  fixed := k4Fixed
  floats := none
  todo := [k4SyncStmt, k4ElseStBranch stScope]
  signals := [`symm_flag]

def k4RelaySync2WaitCur (stScope : String) (r pid t : Nat) : Cursor where
  names := k4RelayPhase3Names r pid t
  fixed := k4Fixed
  floats := none
  todo := [k4SyncStmt, k4ElseStBranch stScope]
  signals := [`symm_flag]

def k4RelayAfterSync2Cur (stScope : String) (r pid t : Nat) : Cursor where
  names := k4RelayPhase4Names r pid t
  fixed := k4Fixed
  floats := none
  todo := [k4ElseStBranch stScope]
  signals := [`symm_flag]

def k4RelayDoneCur (r pid t : Nat) : Cursor where
  names := k4RelayPhase4Names r pid t
  fixed := k4Fixed
  floats := none
  todo := []
  signals := [`symm_flag]

/-! ### `Expr.Scoped` Invariants for All K4 Cursors -/

private theorem k4InitNames_scoped (r pid t : Nat) :
    Expr.Scoped (k4Thread r pid t) (k4InitNames r pid) := by
  intro n reg hmem
  simp only [k4InitNames, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq,
    Expr.Scalar.region.injEq] at hmem
  rcases hmem with ⟨-, h⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩
  · cases h
  · rw [ViewName.visible_iff_accessible]; exact True.intro
  · rw [ViewName.visible_iff_accessible]; exact True.intro

private theorem k4ActiveNames_scoped (r pid t : Nat) :
    Expr.Scoped (k4Thread r pid t) (k4ActiveNames r pid t) := by
  intro n reg hmem
  simp only [k4ActiveNames, List.cons_append, List.nil_append, List.mem_cons, Prod.mk.injEq] at hmem
  rcases hmem with ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩ | hrest
  · cases h
  · cases h
  · cases h
  · cases h
  · cases h
  · cases h
  · cases h
  · cases h
  · exact k4InitNames_scoped r pid t n reg hrest

private theorem k4Scoped_cons_int {a : Agent} {nm : Name} {v : Int} {xs : List (Name × Expr.Scalar)}
    (h : Expr.Scoped a xs) : Expr.Scoped a ((nm, .integer v) :: xs) := by
  intro n reg hmem
  simp only [List.mem_cons, Prod.mk.injEq] at hmem
  rcases hmem with ⟨-, h'⟩ | h'
  · cases h'
  · exact h n reg h'

private theorem k4Hop1Names_scoped (r pid t : Nat) : Expr.Scoped (k4Thread r pid t) (k4Hop1Names r pid t) :=
  k4Scoped_cons_int (k4ActiveNames_scoped r pid t)

private theorem k4ElseNames_scoped (r pid t : Nat) : Expr.Scoped (k4Thread r pid t) (k4ElseNames r pid t) :=
  k4Scoped_cons_int (k4Scoped_cons_int (k4ActiveNames_scoped r pid t))

private theorem k4SendBaseNames_scoped (r pid t : Nat) : Expr.Scoped (k4Thread r pid t) (k4SendBaseNames r pid t) := by
  unfold k4SendBaseNames; split_ifs
  · exact k4Hop1Names_scoped r pid t
  · exact k4ElseNames_scoped r pid t

private theorem k4RelayPhase1Names_scoped (r pid t : Nat) : Expr.Scoped (k4Thread r pid t) (k4RelayPhase1Names r pid t) :=
  k4Scoped_cons_int (k4ElseNames_scoped r pid t)

private theorem k4RelayPhase2Names_scoped (r pid t : Nat) : Expr.Scoped (k4Thread r pid t) (k4RelayPhase2Names r pid t) :=
  k4Scoped_cons_int (k4Scoped_cons_int (k4ElseNames_scoped r pid t))

private theorem k4RelayPhase3Names_scoped (r pid t : Nat) : Expr.Scoped (k4Thread r pid t) (k4RelayPhase3Names r pid t) :=
  k4Scoped_cons_int (k4RelayPhase2Names_scoped r pid t)

private theorem k4RelayPhase4Names_scoped (r pid t : Nat) : Expr.Scoped (k4Thread r pid t) (k4RelayPhase4Names r pid t) :=
  k4Scoped_cons_int (k4RelayPhase3Names_scoped r pid t)

private theorem k4PutBind_scoped {a : Agent} {base : List (Name × Expr.Scalar)} (hb : Expr.Scoped a base)
    (k : Nat) (val : Option Expr.Scalar) (hval : ∀ reg, val ≠ some (.region reg)) :
    Expr.Scoped a (PutCut.bind k val base) := by
  intro n reg hmem
  cases val with
  | none =>
    simp only [PutCut.bind, List.mem_cons, Prod.mk.injEq] at hmem
    rcases hmem with ⟨-, h⟩ | h
    · cases h
    · exact hb n reg h
  | some v =>
    simp only [PutCut.bind, List.mem_cons, Prod.mk.injEq] at hmem
    rcases hmem with ⟨-, h⟩ | ⟨-, h⟩ | h
    · cases h
    · exact absurd (congrArg some h.symm) (hval reg)
    · exact hb n reg h

private theorem k4SendBaseNames_clear (r pid t : Nat) :
    PutCut.clear (k4SendBaseNames r pid t) = k4SendBaseNames r pid t := by
  unfold k4SendBaseNames; split_ifs <;> rfl

private theorem k4RelayPhase2Names_clear (r pid t : Nat) :
    PutCut.clear (k4RelayPhase2Names r pid t) = k4RelayPhase2Names r pid t := rfl

/-! ### Initial Cursor Lemmas for Repaired and Mutated K4 ASTs -/

private theorem k4Start_repaired (w : CellWrites) (r pid t : Fin 4) :
    (k4RawLaunchOf k4Spec w).start (k4Thread r.val pid.val t.val) =
      some (.ok (k4InitCur "sys" "sys" "acquire" r.val pid.val t.val)) := by
  have ha := k4Args_ofProgram r pid t
  have hth : k4ThreadsOf k4Spec (k4Thread r.val pid.val t.val) = some (k4Args r.val pid.val t.val) := by
    simp [k4ThreadsOf, k4Thread, r.isLt, pid.isLt, t.isLt, ha, Except.toOption]
  have hag := k4Args_threadAgent r.val pid.val t
  unfold k4RawLaunchOf Nested.threadLaunchWithPutBlock Nested.threadLaunchWith Nested.threadLaunch
  rw [k4ThreadBody_ok.2]
  simp only [Scale.threadLaunch, hth, Option.map_some, hag, ↓reduceIte, k4LaunchBodyOf, k4ThreadBody_ok.1]
  fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl'

private theorem k4Start_gpu (w : CellWrites) (r pid t : Fin 4) :
    (k4RawLaunchOf k4SpecGpu w).start (k4Thread r.val pid.val t.val) =
      some (.ok (k4InitCur "gpu" "gpu" "acquire" r.val pid.val t.val)) := by
  have ha := k4Args_ofProgram_gpu r pid t
  have hth : k4ThreadsOf k4SpecGpu (k4Thread r.val pid.val t.val) = some (k4Args r.val pid.val t.val) := by
    simp [k4ThreadsOf, k4Thread, r.isLt, pid.isLt, t.isLt, ha, Except.toOption]
  have hag := k4Args_threadAgent r.val pid.val t
  unfold k4RawLaunchOf Nested.threadLaunchWithPutBlock Nested.threadLaunchWith Nested.threadLaunch
  rw [k4ThreadBody_gpu.2]
  simp only [Scale.threadLaunch, hth, Option.map_some, hag, ↓reduceIte, k4LaunchBodyOf, k4ThreadBody_gpu.1]
  fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl'

private theorem k4Start_volatile (w : CellWrites) (r pid t : Fin 4) :
    (k4RawLaunchOf k4SpecVolatile w).start (k4Thread r.val pid.val t.val) =
      some (.ok (k4InitCur "sys" "sys" "volatile" r.val pid.val t.val)) := by
  have ha := k4Args_ofProgram_volatile r pid t
  have hth : k4ThreadsOf k4SpecVolatile (k4Thread r.val pid.val t.val) = some (k4Args r.val pid.val t.val) := by
    simp [k4ThreadsOf, k4Thread, r.isLt, pid.isLt, t.isLt, ha, Except.toOption]
  have hag := k4Args_threadAgent r.val pid.val t
  unfold k4RawLaunchOf Nested.threadLaunchWithPutBlock Nested.threadLaunchWith Nested.threadLaunch
  rw [k4ThreadBody_volatile.2]
  simp only [Scale.threadLaunch, hth, Option.map_some, hag, ↓reduceIte, k4LaunchBodyOf, k4ThreadBody_volatile.1]
  fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl'

/-! ### Generic Walk / Wait / Stage Reduction Lemmas -/

private theorem walk_seq_eval {A : Fx} {f g : Expr.Frame}
    (hR : A.reads f = ∅) (hW : A.writes f = ∅) (hRun : A.run f = .ok g)
    (B : Walk) :
    (Walk.seq A B).reads f = B.reads g ∧
    (Walk.seq A B).writes f = B.writes g ∧
    (Walk.seq A B).run f = B.run g := by
  refine ⟨?_, ?_, ?_⟩
  · show A.reads f ∪ (match A.run f with | .ok f' => B.reads f' | .error _ => ∅) = B.reads g
    rw [hR, hRun]; exact Set.empty_union _
  · show A.writes f ∪ (match A.run f with | .ok f' => B.writes f' | .error _ => ∅) = B.writes g
    rw [hW, hRun]; exact Set.empty_union _
  · show (A.run f >>= B.run) = B.run g
    rw [hRun]; rfl

private theorem walk_cond_eval {α : Type} {g : Expr.Frame → Except String α}
    {G : Expr.Frame → Set Addr} {f : Expr.Frame} {v : α}
    (hv : g f = .ok v) (hG : G f = ∅) (B : α → Walk) :
    (Walk.cond g G B).reads f = (B v).reads f ∧
    (Walk.cond g G B).writes f = (B v).writes f ∧
    (Walk.cond g G B).run f = (B v).run f := by
  refine ⟨?_, ?_, ?_⟩
  · show G f ∪ (match g f with | .ok v' => (B v').reads f | .error _ => ∅) = (B v).reads f
    rw [hG, hv]; exact Set.empty_union _
  · show (match g f with | .ok v' => (B v').writes f | .error _ => ∅) = (B v).writes f
    rw [hv]
  · show (g f >>= fun v' => (B v').run f) = (B v).run f
    rw [hv]; rfl

private theorem walk_leaf_eval {chk : Expr.Frame → Except String Unit}
    {r : List Statement} {f : Expr.Frame} :
    (Walk.leaf chk r).reads f = ∅ ∧
    (Walk.leaf chk r).writes f = ∅ ∧
    (Walk.leaf chk r).run f = (fun _ => (f, r)) <$> chk f := by
  refine ⟨?_, ?_, rfl⟩
  · simp only [Walk.leaf, Fx.cond, Fx.ok]
    cases chk f <;> exact Set.empty_union _
  · simp only [Walk.leaf, Fx.cond, Fx.ok]
    cases chk f <;> rfl

private theorem nested_flat_empty_step {ctx : Worker} {p : Cursor} {n : Next (Except String Cursor)}
    (hpend : p.pending = none) (hcode : p.code = [])
    (hcut : p.cutAfterWithPutBlock ctx k4SigRegion (p.frame (.single default)) = .ok n) (σ : DistState) :
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).reads σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).writes σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).run σ = some σ ∧
    (Nested.programWithPutBlock ctx k4SigRegion).next (.ok p) σ = n := by
  have hflat : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.false := by
    rw [hcode]; rfl
  have hwalk : Nested.walkWithPutBlock ctx k4SigRegion p =
      Nested.flatWith Cursor.resolveCutWithPutBlock ctx k4SigRegion p := by
    unfold Nested.walkWithPutBlock Nested.walkWith; rw [hflat]; rfl
  have heff : (p.effect ctx).run (p.frame σ) = .ok (p.frame σ) := by
    unfold Cursor.effect Cursor.localPrefix; rw [hflat, hpend, hcode]; rfl
  have hcutσ : p.cutAfterWithPutBlock ctx k4SigRegion (p.frame σ) = .ok n := hcut
  have hchk : (p.checkedEffectWithPutBlock ctx k4SigRegion).run (p.frame σ) = .ok (p.frame σ) := by
    change ((p.effect ctx).run (p.frame σ) >>= fun f =>
      p.cutAfterWithPutBlock ctx k4SigRegion f >>= fun _ => Except.ok f) = Except.ok (p.frame σ)
    rw [heff]; simp [Bind.bind, Except.bind, hcutσ]
  have hwr : (Nested.walkWithPutBlock ctx k4SigRegion p).run (p.frame σ) = .ok (p.frame σ, p.rest) := by
    rw [hwalk]; simp [Nested.flatWith, hchk]
  have hresCut : (Nested.resume p p.rest).cutAfterWithPutBlock ctx k4SigRegion (p.frame σ) = .ok n := by
    have hrr : (Nested.resume p p.rest).rest = p.rest := by
      cases h : p.rest with
      | nil => rfl
      | cons s ss =>
        show List.dropWhile (fun s => !Cursor.site p.signals s) (s :: ss) = s :: ss
        exact List.dropWhile_cons_of_neg (by simp [Cursor.rest_head h])
    have heq : (Nested.resume p p.rest).cutAfterWithPutBlock ctx k4SigRegion (p.frame σ) =
        p.cutAfterWithPutBlock ctx k4SigRegion (p.frame σ) := by
      unfold Cursor.cutAfterWithPutBlock Cursor.cutAfterWith; rw [hrr]; rfl
    rw [heq]; exact hcutσ
  refine ⟨?_, ?_, ?_, ?_⟩
  · show (Nested.walkWithPutBlock ctx k4SigRegion p).reads (p.frame σ) = ∅
    rw [hwalk]
    simp only [Nested.flatWith, Cursor.checkedEffectWith, Fx.seq, Fx.cond, Cursor.effect,
      Cursor.localPrefix, hpend, hcode, Macro.anyNestedList, Bool.false_eq_true, ↓reduceIte,
      LocalWord.writeback, Fx.ok, stmtsFx, Bind.bind, Except.bind, Set.empty_union, Set.union_empty]
    cases p.cutAfterWith Cursor.resolveCutWithPutBlock ctx k4SigRegion (p.frame σ) <;> simp
  · show (Nested.walkWithPutBlock ctx k4SigRegion p).writes (p.frame σ) = ∅
    rw [hwalk]
    simp only [Nested.flatWith, Cursor.checkedEffectWith, Fx.seq, Fx.cond, Cursor.effect,
      Cursor.localPrefix, hpend, hcode, Macro.anyNestedList, Bool.false_eq_true, ↓reduceIte,
      LocalWord.writeback, Fx.ok, stmtsFx, Bind.bind, Except.bind, Set.empty_union, Set.union_empty]
    cases p.cutAfterWith Cursor.resolveCutWithPutBlock ctx k4SigRegion (p.frame σ) <;> simp
  · show (Prod.fst <$> (Nested.walkWithPutBlock ctx k4SigRegion p).run (p.frame σ)).toOption.map (·.memory) = some σ
    rw [hwr]; rfl
  · show ((Nested.walkWithPutBlock ctx k4SigRegion p).run (p.frame σ) >>= fun fr =>
      (Nested.resume p fr.2).cutAfterWithPutBlock ctx k4SigRegion fr.1).toOption.getD .finish = n
    rw [hwr]; simp only [Bind.bind, Except.bind, hresCut]; rfl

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

/-! ### `put_block` Plan & Load/Store Resolution for Both Direct Senders and Hop-2 Relays -/

private theorem k4_send_putBlockPlan (stScope : String) (r pid t : Fin 4) (hne : pid ≠ r)
    (hnotRel : k4IsRelay r.val pid.val = Bool.false) :
    (k4SendSyncArrCur stScope r.val pid.val t.val).putBlockPlan (k4Thread r.val pid.val t.val) (k4SendPutArgs r.val pid.val) =
      .ok (⟨bufAddr r.val (r.val * 16), bufAddr pid.val (r.val * 16), 16⟩, 4) := by
  fin_cases r <;> fin_cases pid <;> fin_cases t <;> first
    | exact absurd rfl hne
    | exact absurd hnotRel (by decide)
    | rfl'

private theorem k4_relay_putBlockPlan (stScope : String) (r pid t : Fin 4)
    (hrel : k4IsRelay r.val pid.val = Bool.true) :
    (k4RelaySync2ArrCur stScope r.val pid.val t.val).putBlockPlan (k4Thread r.val pid.val t.val) k4ElsePutArgs =
      .ok (⟨bufAddr r.val (k4Seg r.val pid.val * 16), bufAddr (k4Peer r.val pid.val) (k4Seg r.val pid.val * 16), 16⟩, 4) := by
  fin_cases r <;> fin_cases pid <;> fin_cases t <;> first
    | exact absurd hrel (by decide)
    | rfl'

private theorem k4_send_resolvePut_load (stScope : String) (r pid t : Fin 4) (hne : pid ≠ r)
    (hnotRel : k4IsRelay r.val pid.val = Bool.false) (j : Fin 4)
    (q : Cursor) (hq : q.names = PutCut.bind (2 * j.val) none (k4SendBaseNames r.val pid.val t.val) ∨
      (j.val = 0 ∧ q.names = k4SendBaseNames r.val pid.val t.val))
    (hfix : q.fixed = k4Fixed) (hfl : q.floats = none)
    (htodo : q.todo = [k4SyncStmt, k4SendStBranch stScope r.val pid.val])
    (hsig : q.signals = [`symm_flag]) (hpend : q.pending = none) (hterm : q.terminal = none) :
    q.resolvePutBlock (k4SendPutStmt r.val pid.val) (k4Thread r.val pid.val t.val) (k4SendPutArgs r.val pid.val) =
      .ok (.emitGroup ⟨k4Thread r.val pid.val t.val,
        .access .load (bufAddr r.val (r.val * 16 + (4 * t.val + j.val))) .plain, .noValue⟩ []
        (PutCut.loadResult fun v => k4SendPutCur stScope r.val pid.val t.val (2 * j.val + 1) v)) := by
  have hclear : PutCut.clear q.names = k4SendBaseNames r.val pid.val t.val := by
    rcases hq with h | ⟨_, h⟩
    · rw [h, PutCut.clear_bind, k4SendBaseNames_clear]
    · rw [h, k4SendBaseNames_clear]
  have hputDone : q.putDone = k4SendSyncArrCur stScope r.val pid.val t.val := by
    cases q; simp only at hfix hfl htodo hsig hpend hterm hclear
    subst hfix hfl htodo hsig hpend hterm
    simp [Cursor.putDone, k4SendSyncArrCur, hclear]
  have hputNext : ∀ v, q.putNext (k4SendPutStmt r.val pid.val) (2 * j.val + 1) v =
      k4SendPutCur stScope r.val pid.val t.val (2 * j.val + 1) v := by
    intro v; cases q; simp only at hfix hfl htodo hsig hpend hterm hclear
    subst hfix hfl htodo hsig hpend hterm
    simp [Cursor.putNext, k4SendPutCur, hclear]
  have hth : SyncCut.threadsOf q.names = .ok 4 := by
    rcases hq with h | ⟨_, h⟩
    · rw [h]; fin_cases r <;> fin_cases pid <;> fin_cases t <;> fin_cases j <;> rfl'
    · rw [h]; fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl'
  have hst : PutCut.stepOf q.names = .ok (2 * j.val) := by
    rcases hq with h | ⟨hj0, h⟩
    · rw [h, PutCut.stepOf_bind]
    · rw [h, hj0]; fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl'
  have hplan : q.putDone.putBlockPlan (k4Thread r.val pid.val t.val) (k4SendPutArgs r.val pid.val) =
      .ok (⟨bufAddr r.val (r.val * 16), bufAddr pid.val (r.val * 16), 16⟩, 4) := by
    rw [hputDone]; exact k4_send_putBlockPlan stScope r pid t hne hnotRel
  unfold Cursor.resolvePutBlock
  rw [hplan]
  simp only [k4Thread, hth, hst, Bind.bind, Except.bind, Pure.pure, Except.pure, t.isLt, ↓reduceIte]
  unfold PutBlockCut.step
  have hdiv : (2 * j.val) / 2 = j.val := by omega
  have hmod : (2 * j.val) % 2 = 0 := by omega
  simp only [hdiv, k4_putBlock_elems_get t j, PutBlockCut.row_args, hmod, ↓reduceIte,
    PutCut.shift, bufAddr]
  have hfn : q.putNext (k4SendPutStmt r.val pid.val) (2 * j.val + 1) =
      (fun v => k4SendPutCur stScope r.val pid.val t.val (2 * j.val + 1) v) := funext hputNext
  rw [hfn]; rfl

private theorem k4_send_resolvePut_store (stScope : String) (r pid t : Fin 4) (hne : pid ≠ r)
    (hnotRel : k4IsRelay r.val pid.val = Bool.false) (j : Fin 4)
    (v : Expr.Scalar) (c : MemCell) (hc : PutCut.ofScalar v = some c) :
    let q := { k4SendPutCur stScope r.val pid.val t.val (2 * j.val + 1) (some v) with
      todo := [k4SyncStmt, k4SendStBranch stScope r.val pid.val] }
    q.resolvePutBlock (k4SendPutStmt r.val pid.val) (k4Thread r.val pid.val t.val) (k4SendPutArgs r.val pid.val) =
      .ok (.emitGroup ⟨k4Thread r.val pid.val t.val,
        .access .store (bufAddr pid.val (r.val * 16 + (4 * t.val + j.val))) .plain, .store c⟩ []
        fun _ => .ok (if j.val + 1 < 4 then k4SendPutCur stScope r.val pid.val t.val (2 * j.val + 2) none
          else k4SendSyncArrCur stScope r.val pid.val t.val)) := by
  intro q
  have hputDone : q.putDone = k4SendSyncArrCur stScope r.val pid.val t.val := by
    dsimp only [Cursor.putDone, q, k4SendPutCur, k4SendSyncArrCur]
    rw [PutCut.clear_bind, k4SendBaseNames_clear]
  have hputNext : q.putNext (k4SendPutStmt r.val pid.val) (2 * j.val + 2) none =
      k4SendPutCur stScope r.val pid.val t.val (2 * j.val + 2) none := by
    dsimp only [Cursor.putNext, q, k4SendPutCur]; rw [PutCut.clear_bind, k4SendBaseNames_clear]
  have hth : SyncCut.threadsOf q.names = .ok 4 := by
    have hlu : q.names.lookup SyncCut.threadsName = some (.integer 4) := by
      dsimp only [q, k4SendPutCur, PutCut.bind, k4SendBaseNames]
      split_ifs <;> rfl'
    simp [SyncCut.threadsOf, hlu]
  have hst : PutCut.stepOf q.names = .ok (2 * j.val + 1) := by
    dsimp only [q, k4SendPutCur]; exact PutCut.stepOf_bind _ _ _
  have hlv : q.names.lookup PutCut.valueName = some v := by
    dsimp only [q, k4SendPutCur]; exact PutCut.lookup_value_bind _ _ _
  have hplan : q.putDone.putBlockPlan (k4Thread r.val pid.val t.val) (k4SendPutArgs r.val pid.val) =
      .ok (⟨bufAddr r.val (r.val * 16), bufAddr pid.val (r.val * 16), 16⟩, 4) := by
    rw [hputDone]; exact k4_send_putBlockPlan stScope r pid t hne hnotRel
  unfold Cursor.resolvePutBlock
  rw [hplan]
  simp only [k4Thread, hth, hst, hlv, Bind.bind, Except.bind, Pure.pure, Except.pure, t.isLt, ↓reduceIte]
  unfold PutBlockCut.step
  have hdiv : (2 * j.val + 1) / 2 = j.val := by omega
  have hmod : (2 * j.val + 1) % 2 = 1 := by omega
  simp only [hdiv, k4_putBlock_elems_get t j, PutBlockCut.row_args, hmod,
    show (1 : Nat) ≠ 0 by decide, ↓reduceIte, hc, k4_putBlock_elems_len t,
    PutCut.shift, bufAddr, hputNext, hputDone]
  rfl

private theorem k4_relay_resolvePut_load (stScope : String) (r pid t : Fin 4)
    (hrel : k4IsRelay r.val pid.val = Bool.true) (j : Fin 4)
    (q : Cursor) (hq : q.names = PutCut.bind (2 * j.val) none (k4RelayPhase2Names r.val pid.val t.val) ∨
      (j.val = 0 ∧ q.names = k4RelayPhase2Names r.val pid.val t.val))
    (hfix : q.fixed = k4Fixed) (hfl : q.floats = none)
    (htodo : q.todo = [k4SyncStmt, k4ElseStBranch stScope])
    (hsig : q.signals = [`symm_flag]) (hpend : q.pending = none) (hterm : q.terminal = none) :
    q.resolvePutBlock k4ElsePutStmt (k4Thread r.val pid.val t.val) k4ElsePutArgs =
      .ok (.emitGroup ⟨k4Thread r.val pid.val t.val,
        .access .load (bufAddr r.val (k4Seg r.val pid.val * 16 + (4 * t.val + j.val))) .plain, .noValue⟩ []
        (PutCut.loadResult fun v => k4RelayPutCur stScope r.val pid.val t.val (2 * j.val + 1) v)) := by
  have hclear : PutCut.clear q.names = k4RelayPhase2Names r.val pid.val t.val := by
    rcases hq with h | ⟨_, h⟩
    · rw [h, PutCut.clear_bind, k4RelayPhase2Names_clear]
    · rw [h, k4RelayPhase2Names_clear]
  have hputDone : q.putDone = k4RelaySync2ArrCur stScope r.val pid.val t.val := by
    cases q; simp only at hfix hfl htodo hsig hpend hterm hclear
    subst hfix hfl htodo hsig hpend hterm
    simp [Cursor.putDone, k4RelaySync2ArrCur, hclear]
  have hputNext : ∀ v, q.putNext k4ElsePutStmt (2 * j.val + 1) v =
      k4RelayPutCur stScope r.val pid.val t.val (2 * j.val + 1) v := by
    intro v; cases q; simp only at hfix hfl htodo hsig hpend hterm hclear
    subst hfix hfl htodo hsig hpend hterm
    simp [Cursor.putNext, k4RelayPutCur, hclear]
  have hth : SyncCut.threadsOf q.names = .ok 4 := by
    rcases hq with h | ⟨_, h⟩
    · rw [h]; fin_cases r <;> fin_cases pid <;> fin_cases t <;> fin_cases j <;> rfl'
    · rw [h]; fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl'
  have hst : PutCut.stepOf q.names = .ok (2 * j.val) := by
    rcases hq with h | ⟨hj0, h⟩
    · rw [h, PutCut.stepOf_bind]
    · rw [h, hj0]; fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl'
  have hplan : q.putDone.putBlockPlan (k4Thread r.val pid.val t.val) k4ElsePutArgs =
      .ok (⟨bufAddr r.val (k4Seg r.val pid.val * 16), bufAddr (k4Peer r.val pid.val) (k4Seg r.val pid.val * 16), 16⟩, 4) := by
    rw [hputDone]; exact k4_relay_putBlockPlan stScope r pid t hrel
  unfold Cursor.resolvePutBlock
  rw [hplan]
  simp only [k4Thread, hth, hst, Bind.bind, Except.bind, Pure.pure, Except.pure, t.isLt, ↓reduceIte]
  unfold PutBlockCut.step
  have hdiv : (2 * j.val) / 2 = j.val := by omega
  have hmod : (2 * j.val) % 2 = 0 := by omega
  simp only [hdiv, k4_putBlock_elems_get t j, PutBlockCut.row_args, hmod, ↓reduceIte,
    PutCut.shift, bufAddr]
  have hfn : q.putNext k4ElsePutStmt (2 * j.val + 1) =
      (fun v => k4RelayPutCur stScope r.val pid.val t.val (2 * j.val + 1) v) := funext hputNext
  rw [hfn]; rfl

private theorem k4_relay_resolvePut_store (stScope : String) (r pid t : Fin 4)
    (hrel : k4IsRelay r.val pid.val = Bool.true) (j : Fin 4)
    (v : Expr.Scalar) (c : MemCell) (hc : PutCut.ofScalar v = some c) :
    let q := { k4RelayPutCur stScope r.val pid.val t.val (2 * j.val + 1) (some v) with
      todo := [k4SyncStmt, k4ElseStBranch stScope] }
    q.resolvePutBlock k4ElsePutStmt (k4Thread r.val pid.val t.val) k4ElsePutArgs =
      .ok (.emitGroup ⟨k4Thread r.val pid.val t.val,
        .access .store (bufAddr (k4Peer r.val pid.val) (k4Seg r.val pid.val * 16 + (4 * t.val + j.val))) .plain, .store c⟩ []
        fun _ => .ok (if j.val + 1 < 4 then k4RelayPutCur stScope r.val pid.val t.val (2 * j.val + 2) none
          else k4RelaySync2ArrCur stScope r.val pid.val t.val)) := by
  intro q
  have hputDone : q.putDone = k4RelaySync2ArrCur stScope r.val pid.val t.val := by
    dsimp only [Cursor.putDone, q, k4RelayPutCur, k4RelaySync2ArrCur]
    rw [PutCut.clear_bind, k4RelayPhase2Names_clear]
  have hputNext : q.putNext k4ElsePutStmt (2 * j.val + 2) none =
      k4RelayPutCur stScope r.val pid.val t.val (2 * j.val + 2) none := by
    dsimp only [Cursor.putNext, q, k4RelayPutCur]; rw [PutCut.clear_bind, k4RelayPhase2Names_clear]
  have hth : SyncCut.threadsOf q.names = .ok 4 := by
    have hlu : q.names.lookup SyncCut.threadsName = some (.integer 4) := by
      dsimp only [q, k4RelayPutCur, PutCut.bind, k4RelayPhase2Names, k4ElseNames, k4ActiveNames, k4InitNames]
      rfl'
    simp [SyncCut.threadsOf, hlu]
  have hst : PutCut.stepOf q.names = .ok (2 * j.val + 1) := by
    dsimp only [q, k4RelayPutCur]; exact PutCut.stepOf_bind _ _ _
  have hlv : q.names.lookup PutCut.valueName = some v := by
    dsimp only [q, k4RelayPutCur]; exact PutCut.lookup_value_bind _ _ _
  have hplan : q.putDone.putBlockPlan (k4Thread r.val pid.val t.val) k4ElsePutArgs =
      .ok (⟨bufAddr r.val (k4Seg r.val pid.val * 16), bufAddr (k4Peer r.val pid.val) (k4Seg r.val pid.val * 16), 16⟩, 4) := by
    rw [hputDone]; exact k4_relay_putBlockPlan stScope r pid t hrel
  unfold Cursor.resolvePutBlock
  rw [hplan]
  simp only [k4Thread, hth, hst, hlv, Bind.bind, Except.bind, Pure.pure, Except.pure, t.isLt, ↓reduceIte]
  unfold PutBlockCut.step
  have hdiv : (2 * j.val + 1) / 2 = j.val := by omega
  have hmod : (2 * j.val + 1) % 2 = 1 := by omega
  simp only [hdiv, k4_putBlock_elems_get t j, PutBlockCut.row_args, hmod,
    show (1 : Nat) ≠ 0 by decide, ↓reduceIte, hc, k4_putBlock_elems_len t,
    PutCut.shift, bufAddr, hputNext, hputDone]
  rfl

/-! ### Stage Reductions for Every K4 Cursor -/

private theorem k4_stage_send_put_load (stScope : String) (r pid t : Fin 4) (hne : pid ≠ r)
    (hnotRel : k4IsRelay r.val pid.val = Bool.false) (j : Fin 4) (σ : DistState) :
    let ctx := (k4Args r.val pid.val t.val).worker
    let p := k4SendPutCur stScope r.val pid.val t.val (2 * j.val) none
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).reads σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).writes σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).run σ = some σ ∧
    (Nested.programWithPutBlock ctx k4SigRegion).next (.ok p) σ =
      .emitGroup ⟨k4Thread r.val pid.val t.val,
        .access .load (bufAddr r.val (r.val * 16 + (4 * t.val + j.val))) .plain, .noValue⟩ []
        (PutCut.loadResult fun v => k4SendPutCur stScope r.val pid.val t.val (2 * j.val + 1) v) := by
  intro ctx p
  apply nested_flat_empty_step rfl (by unfold p k4SendPutCur k4SendPutStmt Cursor.code Cursor.site; split_ifs <;> rfl) _ σ
  have hres : p.rest = [k4SendPutStmt r.val pid.val, k4SyncStmt, k4SendStBranch stScope r.val pid.val] := by
    unfold p k4SendPutCur k4SendPutStmt Cursor.rest Cursor.site; split_ifs <;> rfl
  unfold Cursor.cutAfterWithPutBlock Cursor.cutAfterWith
  rw [hres]
  have hag : ctx.agent = k4Thread r.val pid.val t.val := by
    rw [ScaleArgs.worker_agent]; exact k4Args_threadAgent r.val pid.val t
  rw [hag]
  by_cases hmod : pid.val % 2 = r.val % 2
  · have hq := k4_send_resolvePut_load stScope r pid t hne hnotRel j
      (Cursor.start (p.frame (.single default)) [k4SyncStmt, k4SendStBranch stScope r.val pid.val] [`symm_flag])
      (Or.inl rfl) rfl rfl rfl rfl rfl rfl
    simp only [k4SendPutStmt, k4SendPutArgs, hmod, ↓reduceIte] at hq ⊢
    exact hq
  · have hq := k4_send_resolvePut_load stScope r pid t hne hnotRel j
      (Cursor.start (p.frame (.single default)) [k4SyncStmt, k4SendStBranch stScope r.val pid.val] [`symm_flag])
      (Or.inl rfl) rfl rfl rfl rfl rfl rfl
    simp only [k4SendPutStmt, k4SendPutArgs, hmod, ↓reduceIte] at hq ⊢
    exact hq

private theorem k4_stage_send_put_store (stScope : String) (r pid t : Fin 4) (hne : pid ≠ r)
    (hnotRel : k4IsRelay r.val pid.val = Bool.false) (j : Fin 4)
    (v : Expr.Scalar) (c : MemCell) (hc : PutCut.ofScalar v = some c) (σ : DistState) :
    let ctx := (k4Args r.val pid.val t.val).worker
    let p := k4SendPutCur stScope r.val pid.val t.val (2 * j.val + 1) (some v)
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).reads σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).writes σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).run σ = some σ ∧
    (Nested.programWithPutBlock ctx k4SigRegion).next (.ok p) σ =
      .emitGroup ⟨k4Thread r.val pid.val t.val,
        .access .store (bufAddr pid.val (r.val * 16 + (4 * t.val + j.val))) .plain, .store c⟩ []
        fun _ => .ok (if j.val + 1 < 4 then k4SendPutCur stScope r.val pid.val t.val (2 * j.val + 2) none
          else k4SendSyncArrCur stScope r.val pid.val t.val) := by
  intro ctx p
  apply nested_flat_empty_step rfl (by unfold p k4SendPutCur k4SendPutStmt Cursor.code Cursor.site; split_ifs <;> rfl) _ σ
  have hres : p.rest = [k4SendPutStmt r.val pid.val, k4SyncStmt, k4SendStBranch stScope r.val pid.val] := by
    unfold p k4SendPutCur k4SendPutStmt Cursor.rest Cursor.site; split_ifs <;> rfl
  unfold Cursor.cutAfterWithPutBlock Cursor.cutAfterWith
  rw [hres]
  have hag : ctx.agent = k4Thread r.val pid.val t.val := by
    rw [ScaleArgs.worker_agent]; exact k4Args_threadAgent r.val pid.val t
  rw [hag]
  by_cases hmod : pid.val % 2 = r.val % 2
  · have hq := k4_send_resolvePut_store stScope r pid t hne hnotRel j v c hc
    simp only [k4SendPutStmt, k4SendPutArgs, hmod, ↓reduceIte] at hq ⊢
    exact hq
  · have hq := k4_send_resolvePut_store stScope r pid t hne hnotRel j v c hc
    simp only [k4SendPutStmt, k4SendPutArgs, hmod, ↓reduceIte] at hq ⊢
    exact hq

private theorem k4_stage_relay_put_load (stScope : String) (r pid t : Fin 4)
    (hrel : k4IsRelay r.val pid.val = Bool.true) (j : Fin 4) (σ : DistState) :
    let ctx := (k4Args r.val pid.val t.val).worker
    let p := k4RelayPutCur stScope r.val pid.val t.val (2 * j.val) none
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).reads σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).writes σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).run σ = some σ ∧
    (Nested.programWithPutBlock ctx k4SigRegion).next (.ok p) σ =
      .emitGroup ⟨k4Thread r.val pid.val t.val,
        .access .load (bufAddr r.val (k4Seg r.val pid.val * 16 + (4 * t.val + j.val))) .plain, .noValue⟩ []
        (PutCut.loadResult fun v => k4RelayPutCur stScope r.val pid.val t.val (2 * j.val + 1) v) := by
  intro ctx p
  apply nested_flat_empty_step rfl rfl _ σ
  have hres : p.rest = [k4ElsePutStmt, k4SyncStmt, k4ElseStBranch stScope] := rfl
  unfold Cursor.cutAfterWithPutBlock Cursor.cutAfterWith
  rw [hres]
  have hag : ctx.agent = k4Thread r.val pid.val t.val := by
    rw [ScaleArgs.worker_agent]; exact k4Args_threadAgent r.val pid.val t
  rw [hag]
  exact k4_relay_resolvePut_load stScope r pid t hrel j _ (Or.inl rfl) rfl rfl rfl rfl rfl rfl

private theorem k4_stage_relay_put_store (stScope : String) (r pid t : Fin 4)
    (hrel : k4IsRelay r.val pid.val = Bool.true) (j : Fin 4)
    (v : Expr.Scalar) (c : MemCell) (hc : PutCut.ofScalar v = some c) (σ : DistState) :
    let ctx := (k4Args r.val pid.val t.val).worker
    let p := k4RelayPutCur stScope r.val pid.val t.val (2 * j.val + 1) (some v)
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).reads σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).writes σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).run σ = some σ ∧
    (Nested.programWithPutBlock ctx k4SigRegion).next (.ok p) σ =
      .emitGroup ⟨k4Thread r.val pid.val t.val,
        .access .store (bufAddr (k4Peer r.val pid.val) (k4Seg r.val pid.val * 16 + (4 * t.val + j.val))) .plain, .store c⟩ []
        fun _ => .ok (if j.val + 1 < 4 then k4RelayPutCur stScope r.val pid.val t.val (2 * j.val + 2) none
          else k4RelaySync2ArrCur stScope r.val pid.val t.val) := by
  intro ctx p
  apply nested_flat_empty_step rfl rfl _ σ
  have hres : p.rest = [k4ElsePutStmt, k4SyncStmt, k4ElseStBranch stScope] := rfl
  unfold Cursor.cutAfterWithPutBlock Cursor.cutAfterWith
  rw [hres]
  have hag : ctx.agent = k4Thread r.val pid.val t.val := by
    rw [ScaleArgs.worker_agent]; exact k4Args_threadAgent r.val pid.val t
  rw [hag]
  exact k4_relay_resolvePut_store stScope r pid t hrel j v c hc

private theorem k4_stage_wait_sync_arr (r pid t : Fin 4) (σ : DistState) :
    let ctx := (k4Args r.val pid.val t.val).worker
    let p := k4WaitSyncArrCur r.val pid.val t.val
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).reads σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).writes σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).run σ = some σ ∧
    (Nested.programWithPutBlock ctx k4SigRegion).next (.ok p) σ =
      .emitGroup ⟨k4Thread r.val pid.val t.val, SyncCut.half ⟨r.val, [pid.val]⟩ 4 0, .noValue⟩ []
        fun _ => .ok (k4WaitSyncWaitCur r.val pid.val t.val) := by
  intro ctx p
  apply nested_flat_empty_step rfl rfl _ σ
  dsimp only [ctx, p]; fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl'

private theorem k4_stage_wait_sync_wait (r pid t : Fin 4) (σ : DistState) :
    let ctx := (k4Args r.val pid.val t.val).worker
    let p := k4WaitSyncWaitCur r.val pid.val t.val
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).reads σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).writes σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).run σ = some σ ∧
    (Nested.programWithPutBlock ctx k4SigRegion).next (.ok p) σ =
      .emitGroup ⟨k4Thread r.val pid.val t.val, SyncCut.half ⟨r.val, [pid.val]⟩ 4 1, .noValue⟩ []
        fun _ => .ok (k4WaitDoneCur r.val pid.val t.val) := by
  intro ctx p
  apply nested_flat_empty_step rfl rfl _ σ
  dsimp only [ctx, p]; fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl'

private theorem k4_stage_wait_done (r pid t : Fin 4) (σ : DistState) :
    let ctx := (k4Args r.val pid.val t.val).worker
    let p := k4WaitDoneCur r.val pid.val t.val
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).reads σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).writes σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).run σ = some σ ∧
    (Nested.programWithPutBlock ctx k4SigRegion).next (.ok p) σ = .finish := by
  intro ctx p; exact nested_flat_empty_step rfl rfl rfl σ

private theorem k4_stage_send_sync_arr (stScope : String) (r pid t : Fin 4) (σ : DistState) :
    let ctx := (k4Args r.val pid.val t.val).worker
    let p := k4SendSyncArrCur stScope r.val pid.val t.val
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).reads σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).writes σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).run σ = some σ ∧
    (Nested.programWithPutBlock ctx k4SigRegion).next (.ok p) σ =
      .emitGroup ⟨k4Thread r.val pid.val t.val, SyncCut.half ⟨r.val, [pid.val]⟩ 4 0, .noValue⟩ []
        fun _ => .ok (k4SendSyncWaitCur stScope r.val pid.val t.val) := by
  intro ctx p
  apply nested_flat_empty_step rfl rfl _ σ
  dsimp only [ctx, p]; fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl'

private theorem k4_stage_send_sync_wait (stScope : String) (r pid t : Fin 4) (σ : DistState) :
    let ctx := (k4Args r.val pid.val t.val).worker
    let p := k4SendSyncWaitCur stScope r.val pid.val t.val
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).reads σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).writes σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).run σ = some σ ∧
    (Nested.programWithPutBlock ctx k4SigRegion).next (.ok p) σ =
      .emitGroup ⟨k4Thread r.val pid.val t.val, SyncCut.half ⟨r.val, [pid.val]⟩ 4 1, .noValue⟩ []
        fun _ => .ok (k4SendAfterSyncCur stScope r.val pid.val t.val) := by
  intro ctx p
  apply nested_flat_empty_step rfl rfl _ σ
  dsimp only [ctx, p]; fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl'

private theorem k4_stage_send_done (r pid t : Fin 4) (σ : DistState) :
    let ctx := (k4Args r.val pid.val t.val).worker
    let p := k4SendDoneCur r.val pid.val t.val
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).reads σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).writes σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).run σ = some σ ∧
    (Nested.programWithPutBlock ctx k4SigRegion).next (.ok p) σ = .finish := by
  intro ctx p; exact nested_flat_empty_step rfl rfl rfl σ

private theorem k4_stage_send_after_sync_t0 (stScope : String) (sm : Dist.Mode)
    (hmem : (stScope = "sys" ∧ sm = .atomic .sys .release) ∨ (stScope = "gpu" ∧ sm = .atomic .gpu .release))
    (r pid : Fin 4) (hne : pid ≠ r) (hnotRel : k4IsRelay r.val pid.val = Bool.false) (σ : DistState) :
    let ctx := (k4Args r.val pid.val 0).worker
    let p := k4SendAfterSyncCur stScope r.val pid.val 0
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).reads σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).writes σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).run σ = some σ ∧
    (Nested.programWithPutBlock ctx k4SigRegion).next (.ok p) σ =
      .emitGroup ⟨k4Thread r.val pid.val 0,
        .access .store (flagAddr pid.val r.val) sm, .store (.of .nat 11)⟩ []
        fun _ => .ok (k4SendDoneCur r.val pid.val 0) := by
  intro ctx p
  let stS := k4SendStStmt stScope r.val pid.val
  have hcut : (Nested.resume p [stS]).cutAfterWithPutBlock ctx k4SigRegion (p.frame σ) =
      .ok (.emitGroup ⟨k4Thread r.val pid.val 0,
        .access .store (flagAddr pid.val r.val) sm, .store (.of .nat 11)⟩ []
        fun _ => .ok (k4SendDoneCur r.val pid.val 0)) := by
    have hag : ctx.agent = k4Thread r.val pid.val 0 := by
      rw [ScaleArgs.worker_agent]; exact k4Args_threadAgent r.val pid.val 0
    have hrest : (Nested.resume p [stS]).rest = [stS] := by
      unfold Nested.resume p stS k4SendAfterSyncCur k4SendStStmt Cursor.rest Cursor.site
      split_ifs <;> rfl
    unfold Cursor.cutAfterWithPutBlock Cursor.cutAfterWith
    rw [hrest, hag]
    dsimp only [Nested.resume, p, stS, k4SendAfterSyncCur]
    rw [Cursor.resolveCutWithPutBlock_other _ _ _ _ (fun _ h => by unfold k4SendStStmt at h; split_ifs at h <;> simp [k4Hop1StStmt, k4ElseStStmt] at h)]
    rcases hmem with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;>
      (fin_cases r <;> fin_cases pid <;> first | exact absurd rfl hne | exact absurd hnotRel (by decide) | rfl')
  have hnested : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.true := by
    unfold p k4SendAfterSyncCur k4SendStBranch Cursor.code Cursor.site; split_ifs <;> rfl
  have hW : Nested.walkWithPutBlock ctx k4SigRegion p =
      Walk.seq (LocalWord.writeback ctx none)
        (Walk.cond (Expr.eval · (.binary .eq (.ident `tx) (.integer 0)))
          (Expr.evalReads · (.binary .eq (.ident `tx) (.integer 0)))
          fun
            | .boolean Bool.true => Walk.leaf (Nested.checkWith Cursor.resolveCutWithPutBlock ctx k4SigRegion p [stS]) [stS]
            | .boolean Bool.false => Walk.leaf (Nested.checkWith Cursor.resolveCutWithPutBlock ctx k4SigRegion p []) []
            | _ => Walk.fail "expected a boolean condition") := by
    unfold Nested.walkWithPutBlock Nested.walkWith; rw [hnested]; simp only [↓reduceIte]
    unfold p stS k4SendAfterSyncCur k4SendStBranch k4SendStStmt; split_ifs <;> rfl
  have h0 := walk_seq_eval (A := LocalWord.writeback ctx none) (f := p.frame σ) (g := p.frame σ) rfl rfl rfl
  have hev : Expr.eval (p.frame σ) (.binary .eq (.ident `tx) (.integer 0)) = .ok (.boolean Bool.true) := by
    dsimp only [p]; fin_cases r <;> fin_cases pid <;> rfl'
  have hrd : Expr.evalReads (p.frame σ) (.binary .eq (.ident `tx) (.integer 0)) = ∅ := by simp [Expr.evalReads]
  have hc := walk_cond_eval (g := (Expr.eval · (.binary .eq (.ident `tx) (.integer 0))))
    (G := (Expr.evalReads · (.binary .eq (.ident `tx) (.integer 0)))) hev hrd
  have hl := walk_leaf_eval (chk := Nested.checkWith Cursor.resolveCutWithPutBlock ctx k4SigRegion p [stS]) (r := [stS]) (f := p.frame σ)
  have hrun : (Nested.walkWithPutBlock ctx k4SigRegion p).run (p.frame σ) = .ok (p.frame σ, [stS]) := by
    rw [hW, (h0 _).2.2, (hc _).2.2, hl.2.2]; unfold Nested.checkWith
    change (fun _ => (p.frame σ, [stS])) <$> ((fun _ => ()) <$> (Nested.resume p [stS]).cutAfterWithPutBlock ctx k4SigRegion (p.frame σ)) = _
    rw [hcut]; rfl
  refine ⟨?_, ?_, ?_, ?_⟩
  · show (Nested.walkWithPutBlock ctx k4SigRegion p).reads (p.frame σ) = ∅; rw [hW, (h0 _).1, (hc _).1, hl.1]
  · show (Nested.walkWithPutBlock ctx k4SigRegion p).writes (p.frame σ) = ∅; rw [hW, (h0 _).2.1, (hc _).2.1, hl.2.1]
  · show (Prod.fst <$> (Nested.walkWithPutBlock ctx k4SigRegion p).run (p.frame σ)).toOption.map (·.memory) = some σ; rw [hrun]; rfl
  · show ((Nested.walkWithPutBlock ctx k4SigRegion p).run (p.frame σ) >>= fun fr =>
      (Nested.resume p fr.2).cutAfterWithPutBlock ctx k4SigRegion fr.1).toOption.getD .finish = _
    rw [hrun]; dsimp only [Bind.bind, Except.bind]; rw [hcut]; rfl

private theorem k4_stage_send_after_sync_tnz (stScope : String) (r pid t : Fin 4) (ht : t.val ≠ 0)
    (σ : DistState) :
    let ctx := (k4Args r.val pid.val t.val).worker
    let p := k4SendAfterSyncCur stScope r.val pid.val t.val
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).reads σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).writes σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).run σ = some σ ∧
    (Nested.programWithPutBlock ctx k4SigRegion).next (.ok p) σ = .finish := by
  intro ctx p
  let stS := k4SendStStmt stScope r.val pid.val
  have hcut : (Nested.resume p []).cutAfterWithPutBlock ctx k4SigRegion (p.frame σ) = .ok .finish := rfl
  have hnested : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.true := by
    unfold p k4SendAfterSyncCur k4SendStBranch Cursor.code Cursor.site; split_ifs <;> rfl
  have hW : Nested.walkWithPutBlock ctx k4SigRegion p =
      Walk.seq (LocalWord.writeback ctx none)
        (Walk.cond (Expr.eval · (.binary .eq (.ident `tx) (.integer 0)))
          (Expr.evalReads · (.binary .eq (.ident `tx) (.integer 0)))
          fun
            | .boolean Bool.true => Walk.leaf (Nested.checkWith Cursor.resolveCutWithPutBlock ctx k4SigRegion p [stS]) [stS]
            | .boolean Bool.false => Walk.leaf (Nested.checkWith Cursor.resolveCutWithPutBlock ctx k4SigRegion p []) []
            | _ => Walk.fail "expected a boolean condition") := by
    unfold Nested.walkWithPutBlock Nested.walkWith; rw [hnested]; simp only [↓reduceIte]
    unfold p stS k4SendAfterSyncCur k4SendStBranch k4SendStStmt; split_ifs <;> rfl
  have h0 := walk_seq_eval (A := LocalWord.writeback ctx none) (f := p.frame σ) (g := p.frame σ) rfl rfl rfl
  have hev : Expr.eval (p.frame σ) (.binary .eq (.ident `tx) (.integer 0)) = .ok (.boolean Bool.false) := by
    dsimp only [p]; fin_cases r <;> fin_cases pid <;> fin_cases t <;> first | exact absurd rfl ht | rfl'
  have hrd : Expr.evalReads (p.frame σ) (.binary .eq (.ident `tx) (.integer 0)) = ∅ := by simp [Expr.evalReads]
  have hc := walk_cond_eval (g := (Expr.eval · (.binary .eq (.ident `tx) (.integer 0))))
    (G := (Expr.evalReads · (.binary .eq (.ident `tx) (.integer 0)))) hev hrd
  have hl := walk_leaf_eval (chk := Nested.checkWith Cursor.resolveCutWithPutBlock ctx k4SigRegion p []) (r := ([] : List Statement)) (f := p.frame σ)
  have hrun : (Nested.walkWithPutBlock ctx k4SigRegion p).run (p.frame σ) = .ok (p.frame σ, []) := by
    rw [hW, (h0 _).2.2, (hc _).2.2, hl.2.2]; unfold Nested.checkWith
    change (fun _ => (p.frame σ, [])) <$> ((fun _ => ()) <$> (Nested.resume p []).cutAfterWithPutBlock ctx k4SigRegion (p.frame σ)) = _
    rw [hcut]; rfl
  refine ⟨?_, ?_, ?_, ?_⟩
  · show (Nested.walkWithPutBlock ctx k4SigRegion p).reads (p.frame σ) = ∅; rw [hW, (h0 _).1, (hc _).1, hl.1]
  · show (Nested.walkWithPutBlock ctx k4SigRegion p).writes (p.frame σ) = ∅; rw [hW, (h0 _).2.1, (hc _).2.1, hl.2.1]
  · show (Prod.fst <$> (Nested.walkWithPutBlock ctx k4SigRegion p).run (p.frame σ)).toOption.map (·.memory) = some σ; rw [hrun]; rfl
  · show ((Nested.walkWithPutBlock ctx k4SigRegion p).run (p.frame σ) >>= fun fr =>
      (Nested.resume p fr.2).cutAfterWithPutBlock ctx k4SigRegion fr.1).toOption.getD .finish = _
    rw [hrun]; dsimp only [Bind.bind, Except.bind]; rw [hcut]; rfl

-- Hop-2 Relay non-init stages (Barrier 1, Barrier 2, AfterSync2, Done)
private theorem k4_stage_relay_sync1_arr (stScope : String) (r pid t : Fin 4) (σ : DistState) :
    let ctx := (k4Args r.val pid.val t.val).worker
    let p := k4RelaySync1ArrCur stScope r.val pid.val t.val
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).reads σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).writes σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).run σ = some σ ∧
    (Nested.programWithPutBlock ctx k4SigRegion).next (.ok p) σ =
      .emitGroup ⟨k4Thread r.val pid.val t.val, SyncCut.half ⟨r.val, [pid.val]⟩ 4 0, .noValue⟩ []
        fun _ => .ok (k4RelaySync1WaitCur stScope r.val pid.val t.val) := by
  intro ctx p
  apply nested_flat_empty_step rfl rfl _ σ
  dsimp only [ctx, p]; fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl'

def k4RelayAfterSync1Cur (stScope : String) (r pid t : Nat) : Cursor where
  names := k4RelayPhase2Names r pid t
  fixed := k4Fixed
  floats := none
  todo := [k4ElsePutStmt, k4SyncStmt, k4ElseStBranch stScope]
  signals := [`symm_flag]

private theorem k4_stage_relay_sync1_wait (stScope : String) (r pid t : Fin 4) (σ : DistState) :
    let ctx := (k4Args r.val pid.val t.val).worker
    let p := k4RelaySync1WaitCur stScope r.val pid.val t.val
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).reads σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).writes σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).run σ = some σ ∧
    (Nested.programWithPutBlock ctx k4SigRegion).next (.ok p) σ =
      .emitGroup ⟨k4Thread r.val pid.val t.val, SyncCut.half ⟨r.val, [pid.val]⟩ 4 1, .noValue⟩ []
        fun _ => .ok (k4RelayAfterSync1Cur stScope r.val pid.val t.val) := by
  intro ctx p
  apply nested_flat_empty_step rfl rfl _ σ
  dsimp only [ctx, p]; fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl'

private theorem k4_stage_relay_after_sync1 (stScope : String) (r pid t : Fin 4)
    (hrel : k4IsRelay r.val pid.val = Bool.true) (σ : DistState) :
    let ctx := (k4Args r.val pid.val t.val).worker
    let p := k4RelayAfterSync1Cur stScope r.val pid.val t.val
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).reads σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).writes σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).run σ = some σ ∧
    (Nested.programWithPutBlock ctx k4SigRegion).next (.ok p) σ =
      .emitGroup ⟨k4Thread r.val pid.val t.val,
        .access .load (bufAddr r.val (k4Seg r.val pid.val * 16 + (4 * t.val + 0))) .plain, .noValue⟩ []
        (PutCut.loadResult fun v => k4RelayPutCur stScope r.val pid.val t.val 1 v) := by
  intro ctx p
  apply nested_flat_empty_step rfl rfl _ σ
  have hres : p.rest = [k4ElsePutStmt, k4SyncStmt, k4ElseStBranch stScope] := rfl
  unfold Cursor.cutAfterWithPutBlock Cursor.cutAfterWith
  rw [hres]
  have hag : ctx.agent = k4Thread r.val pid.val t.val := by
    rw [ScaleArgs.worker_agent]; exact k4Args_threadAgent r.val pid.val t
  rw [hag]
  exact k4_relay_resolvePut_load stScope r pid t hrel 0 _ (Or.inr ⟨rfl, rfl⟩) rfl rfl rfl rfl rfl rfl

private theorem k4_stage_relay_sync2_arr (stScope : String) (r pid t : Fin 4) (σ : DistState) :
    let ctx := (k4Args r.val pid.val t.val).worker
    let p := k4RelaySync2ArrCur stScope r.val pid.val t.val
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).reads σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).writes σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).run σ = some σ ∧
    (Nested.programWithPutBlock ctx k4SigRegion).next (.ok p) σ =
      .emitGroup ⟨k4Thread r.val pid.val t.val, SyncCut.half ⟨r.val, [pid.val]⟩ 4 2, .noValue⟩ []
        fun _ => .ok (k4RelaySync2WaitCur stScope r.val pid.val t.val) := by
  intro ctx p
  apply nested_flat_empty_step rfl rfl _ σ
  dsimp only [ctx, p]; fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl'

private theorem k4_stage_relay_sync2_wait (stScope : String) (r pid t : Fin 4) (σ : DistState) :
    let ctx := (k4Args r.val pid.val t.val).worker
    let p := k4RelaySync2WaitCur stScope r.val pid.val t.val
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).reads σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).writes σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).run σ = some σ ∧
    (Nested.programWithPutBlock ctx k4SigRegion).next (.ok p) σ =
      .emitGroup ⟨k4Thread r.val pid.val t.val, SyncCut.half ⟨r.val, [pid.val]⟩ 4 3, .noValue⟩ []
        fun _ => .ok (k4RelayAfterSync2Cur stScope r.val pid.val t.val) := by
  intro ctx p
  apply nested_flat_empty_step rfl rfl _ σ
  dsimp only [ctx, p]; fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl'

private theorem k4_stage_relay_after_sync2_t0 (stScope : String) (sm : Dist.Mode)
    (hmem : (stScope = "sys" ∧ sm = .atomic .sys .release) ∨ (stScope = "gpu" ∧ sm = .atomic .gpu .release))
    (r pid : Fin 4) (hrel : k4IsRelay r.val pid.val = Bool.true) (σ : DistState) :
    let ctx := (k4Args r.val pid.val 0).worker
    let p := k4RelayAfterSync2Cur stScope r.val pid.val 0
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).reads σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).writes σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).run σ = some σ ∧
    (Nested.programWithPutBlock ctx k4SigRegion).next (.ok p) σ =
      .emitGroup ⟨k4Thread r.val pid.val 0,
        .access .store (flagAddr (k4Peer r.val pid.val) (k4Seg r.val pid.val)) sm, .store (.of .nat 11)⟩ []
        fun _ => .ok (k4RelayDoneCur r.val pid.val 0) := by
  intro ctx p
  have hcut : (Nested.resume p [k4ElseStStmt stScope]).cutAfterWithPutBlock ctx k4SigRegion (p.frame σ) =
      .ok (.emitGroup ⟨k4Thread r.val pid.val 0,
        .access .store (flagAddr (k4Peer r.val pid.val) (k4Seg r.val pid.val)) sm, .store (.of .nat 11)⟩ []
        fun _ => .ok (k4RelayDoneCur r.val pid.val 0)) := by
    have hag : ctx.agent = k4Thread r.val pid.val 0 := by
      rw [ScaleArgs.worker_agent]; exact k4Args_threadAgent r.val pid.val 0
    have hrest : (Nested.resume p [k4ElseStStmt stScope]).rest = [k4ElseStStmt stScope] := rfl
    unfold Cursor.cutAfterWithPutBlock Cursor.cutAfterWith
    rw [hrest, hag]
    dsimp only [Nested.resume, p, k4RelayAfterSync2Cur]
    rw [Cursor.resolveCutWithPutBlock_other _ _ _ _ (fun _ h => by simp [k4ElseStStmt] at h)]
    rcases hmem with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;>
      (fin_cases r <;> fin_cases pid <;> first | exact absurd hrel (by decide) | rfl')
  have hnested : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.true := rfl
  have hW : Nested.walkWithPutBlock ctx k4SigRegion p =
      Walk.seq (LocalWord.writeback ctx none)
        (Walk.cond (Expr.eval · (.binary .eq (.ident `tx) (.integer 0)))
          (Expr.evalReads · (.binary .eq (.ident `tx) (.integer 0)))
          fun
            | .boolean Bool.true => Walk.leaf (Nested.checkWith Cursor.resolveCutWithPutBlock ctx k4SigRegion p [k4ElseStStmt stScope]) [k4ElseStStmt stScope]
            | .boolean Bool.false => Walk.leaf (Nested.checkWith Cursor.resolveCutWithPutBlock ctx k4SigRegion p []) []
            | _ => Walk.fail "expected a boolean condition") := by
    unfold Nested.walkWithPutBlock Nested.walkWith; rw [hnested]; rfl
  have h0 := walk_seq_eval (A := LocalWord.writeback ctx none) (f := p.frame σ) (g := p.frame σ) rfl rfl rfl
  have hev : Expr.eval (p.frame σ) (.binary .eq (.ident `tx) (.integer 0)) = .ok (.boolean Bool.true) := by
    dsimp only [p]; fin_cases r <;> fin_cases pid <;> rfl'
  have hrd : Expr.evalReads (p.frame σ) (.binary .eq (.ident `tx) (.integer 0)) = ∅ := by simp [Expr.evalReads]
  have hc := walk_cond_eval (g := (Expr.eval · (.binary .eq (.ident `tx) (.integer 0))))
    (G := (Expr.evalReads · (.binary .eq (.ident `tx) (.integer 0)))) hev hrd
  have hl := walk_leaf_eval (chk := Nested.checkWith Cursor.resolveCutWithPutBlock ctx k4SigRegion p [k4ElseStStmt stScope]) (r := [k4ElseStStmt stScope]) (f := p.frame σ)
  have hrun : (Nested.walkWithPutBlock ctx k4SigRegion p).run (p.frame σ) = .ok (p.frame σ, [k4ElseStStmt stScope]) := by
    rw [hW, (h0 _).2.2, (hc _).2.2, hl.2.2]; unfold Nested.checkWith
    change (fun _ => (p.frame σ, [k4ElseStStmt stScope])) <$> ((fun _ => ()) <$> (Nested.resume p [k4ElseStStmt stScope]).cutAfterWithPutBlock ctx k4SigRegion (p.frame σ)) = _
    rw [hcut]; rfl
  refine ⟨?_, ?_, ?_, ?_⟩
  · show (Nested.walkWithPutBlock ctx k4SigRegion p).reads (p.frame σ) = ∅; rw [hW, (h0 _).1, (hc _).1, hl.1]
  · show (Nested.walkWithPutBlock ctx k4SigRegion p).writes (p.frame σ) = ∅; rw [hW, (h0 _).2.1, (hc _).2.1, hl.2.1]
  · show (Prod.fst <$> (Nested.walkWithPutBlock ctx k4SigRegion p).run (p.frame σ)).toOption.map (·.memory) = some σ; rw [hrun]; rfl
  · show ((Nested.walkWithPutBlock ctx k4SigRegion p).run (p.frame σ) >>= fun fr =>
      (Nested.resume p fr.2).cutAfterWithPutBlock ctx k4SigRegion fr.1).toOption.getD .finish = _
    rw [hrun]; dsimp only [Bind.bind, Except.bind]; rw [hcut]; rfl

private theorem k4_stage_relay_after_sync2_tnz (stScope : String) (r pid t : Fin 4) (ht : t.val ≠ 0)
    (σ : DistState) :
    let ctx := (k4Args r.val pid.val t.val).worker
    let p := k4RelayAfterSync2Cur stScope r.val pid.val t.val
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).reads σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).writes σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).run σ = some σ ∧
    (Nested.programWithPutBlock ctx k4SigRegion).next (.ok p) σ = .finish := by
  intro ctx p
  have hcut : (Nested.resume p []).cutAfterWithPutBlock ctx k4SigRegion (p.frame σ) = .ok .finish := rfl
  have hnested : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.true := rfl
  have hW : Nested.walkWithPutBlock ctx k4SigRegion p =
      Walk.seq (LocalWord.writeback ctx none)
        (Walk.cond (Expr.eval · (.binary .eq (.ident `tx) (.integer 0)))
          (Expr.evalReads · (.binary .eq (.ident `tx) (.integer 0)))
          fun
            | .boolean Bool.true => Walk.leaf (Nested.checkWith Cursor.resolveCutWithPutBlock ctx k4SigRegion p [k4ElseStStmt stScope]) [k4ElseStStmt stScope]
            | .boolean Bool.false => Walk.leaf (Nested.checkWith Cursor.resolveCutWithPutBlock ctx k4SigRegion p []) []
            | _ => Walk.fail "expected a boolean condition") := by
    unfold Nested.walkWithPutBlock Nested.walkWith; rw [hnested]; rfl
  have h0 := walk_seq_eval (A := LocalWord.writeback ctx none) (f := p.frame σ) (g := p.frame σ) rfl rfl rfl
  have hev : Expr.eval (p.frame σ) (.binary .eq (.ident `tx) (.integer 0)) = .ok (.boolean Bool.false) := by
    dsimp only [p]; fin_cases r <;> fin_cases pid <;> fin_cases t <;> first | exact absurd rfl ht | rfl'
  have hrd : Expr.evalReads (p.frame σ) (.binary .eq (.ident `tx) (.integer 0)) = ∅ := by simp [Expr.evalReads]
  have hc := walk_cond_eval (g := (Expr.eval · (.binary .eq (.ident `tx) (.integer 0))))
    (G := (Expr.evalReads · (.binary .eq (.ident `tx) (.integer 0)))) hev hrd
  have hl := walk_leaf_eval (chk := Nested.checkWith Cursor.resolveCutWithPutBlock ctx k4SigRegion p []) (r := ([] : List Statement)) (f := p.frame σ)
  have hrun : (Nested.walkWithPutBlock ctx k4SigRegion p).run (p.frame σ) = .ok (p.frame σ, []) := by
    rw [hW, (h0 _).2.2, (hc _).2.2, hl.2.2]; unfold Nested.checkWith
    change (fun _ => (p.frame σ, [])) <$> ((fun _ => ()) <$> (Nested.resume p []).cutAfterWithPutBlock ctx k4SigRegion (p.frame σ)) = _
    rw [hcut]; rfl
  refine ⟨?_, ?_, ?_, ?_⟩
  · show (Nested.walkWithPutBlock ctx k4SigRegion p).reads (p.frame σ) = ∅; rw [hW, (h0 _).1, (hc _).1, hl.1]
  · show (Nested.walkWithPutBlock ctx k4SigRegion p).writes (p.frame σ) = ∅; rw [hW, (h0 _).2.1, (hc _).2.1, hl.2.1]
  · show (Prod.fst <$> (Nested.walkWithPutBlock ctx k4SigRegion p).run (p.frame σ)).toOption.map (·.memory) = some σ; rw [hrun]; rfl
  · show ((Nested.walkWithPutBlock ctx k4SigRegion p).run (p.frame σ) >>= fun fr =>
      (Nested.resume p fr.2).cutAfterWithPutBlock ctx k4SigRegion fr.1).toOption.getD .finish = _
    rw [hrun]; dsimp only [Bind.bind, Except.bind]; rw [hcut]; rfl

private theorem k4_stage_relay_done (r pid t : Fin 4) (σ : DistState) :
    let ctx := (k4Args r.val pid.val t.val).worker
    let p := k4RelayDoneCur r.val pid.val t.val
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).reads σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).writes σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).run σ = some σ ∧
    (Nested.programWithPutBlock ctx k4SigRegion).next (.ok p) σ = .finish := by
  intro ctx p; exact nested_flat_empty_step rfl rfl rfl σ

/-! ### Initial Stage Reductions (`k4InitCur` for Waiters, Direct Senders, and Hop-2 Relays) -/

private theorem k4_eval_nat (f : Expr.Frame) (n : Nat) (hn : n < 2147483648) :
    Expr.eval f (.integer n) = .ok (.integer n) := by
  rw [Expr.eval]; simp [hn]; rfl

private theorem k4_eval_ident (f : Expr.Frame) (n : Name) (sc : Expr.Scalar)
    (h : f.names.lookup n = some sc) :
    Expr.eval f (.ident n) = .ok sc := by
  rw [Expr.eval]; simp [h]; rfl

private theorem k4_eval_localWorld (f : Expr.Frame) :
    Expr.eval f k4LocalWorldExpr = .ok (.integer 2) := by
  rw [k4LocalWorldExpr, Expr.eval, k4_eval_nat f 4 (by decide), k4_eval_nat f 2 (by decide)]
  · rfl
  · intro h; cases h
  · intro h; cases h

private theorem k4_eval_div2 (f : Expr.Frame) (x : Value) (a : Fin 4)
    (hx : Expr.eval f x = .ok (.integer a.val)) :
    Expr.eval f (.binary .floorDiv x k4LocalWorldExpr) = .ok (.integer (a.val / 2)) := by
  rw [Expr.eval, hx, k4_eval_localWorld f]
  · fin_cases a <;> rfl
  · intro h; cases h
  · intro h; cases h

private theorem k4_eval_mod2 (f : Expr.Frame) (x : Value) (a : Fin 4)
    (hx : Expr.eval f x = .ok (.integer a.val)) :
    Expr.eval f (.binary .mod x k4LocalWorldExpr) = .ok (.integer (a.val % 2)) := by
  rw [Expr.eval, hx, k4_eval_localWorld f]
  · fin_cases a <;> rfl
  · intro h; cases h
  · intro h; cases h

private theorem k4_eval_mul2_add (f : Expr.Frame) (x y : Value) (a b : Fin 2)
    (hx : Expr.eval f x = .ok (.integer a.val)) (hy : Expr.eval f y = .ok (.integer b.val)) :
    Expr.eval f (.binary .add (.binary .mul x k4LocalWorldExpr) y) = .ok (.integer (a.val * 2 + b.val)) := by
  have hm : Expr.eval f (.binary .mul x k4LocalWorldExpr) = .ok (.integer (a.val * 2)) := by
    rw [Expr.eval, hx, k4_eval_localWorld f]
    · fin_cases a <;> rfl
    · intro h; cases h
    · intro h; cases h
  rw [Expr.eval, hm, hy]
  · fin_cases a <;> fin_cases b <;> rfl
  · intro h; cases h
  · intro h; cases h

private theorem k4_step_var_nat_of_eval {f : Expr.Frame} {n : Name} {x : Value} {z : Nat}
    (hz : z < 2147483648)
    (hev : Expr.eval f x = .ok (.integer z))
    (hstep : Expr.step f (.assign (.variable n) (.integer z)) = .ok { f with names := (n, .integer z) :: f.names }) :
    Expr.step f (.assign (.variable n) x) = .ok { f with names := (n, .integer z) :: f.names } := by
  simp only [Expr.step] at hstep ⊢
  rw [k4_eval_nat f z hz] at hstep
  rw [hev]
  exact hstep

private theorem k4_prelude_walk (ctx : Worker) (stScope waitScope waitSem : String) (r pid t : Fin 4) (σ : DistState)
    (B : Walk) :
    let p := k4InitCur stScope waitScope waitSem r.val pid.val t.val
    let fAct : Expr.Frame := { (p.frame σ) with names := k4ActiveNames r.val pid.val t.val }
    let sFx := fun s => stmtFx ctx s
    let W := Walk.seq (LocalWord.writeback ctx none)
      (Walk.seq (sFx (SyncCut.declareThreads 4))
        (Walk.seq (sFx (MemCut.declareRanks 4))
          (Walk.seq (sFx (.assign (.variable `rank) (.integer r.val)))
            (Walk.seq (sFx (.assign (.variable `tx) (.integer t.val)))
              (Walk.seq (sFx (.assign (.variable `node_id) (.binary .floorDiv (.ident `rank) k4LocalWorldExpr)))
                (Walk.seq (sFx (.assign (.variable `local_rank) (.binary .mod (.ident `rank) k4LocalWorldExpr)))
                  (Walk.seq (sFx (.assign (.variable `peer_node_id) (.binary .floorDiv (.ident `pid) k4LocalWorldExpr)))
                    (Walk.seq (sFx (.assign (.variable `peer_local_rank) (.binary .mod (.ident `pid) k4LocalWorldExpr))) B))))))))
    W.reads (p.frame σ) = B.reads fAct ∧
    W.writes (p.frame σ) = B.writes fAct ∧
    W.run (p.frame σ) = B.run fAct := by
  intro p fAct sFx W
  let f0 : Expr.Frame := ⟨σ, k4InitNames r.val pid.val, k4Fixed, none⟩
  have hf0 : p.frame σ = f0 := rfl
  have hfAct : fAct = { f0 with names := k4ActiveNames r.val pid.val t.val } := rfl
  rw [hf0, hfAct]
  have h0 := walk_seq_eval (A := LocalWord.writeback ctx none) (f := f0) (g := f0) rfl rfl rfl
  let f1 : Expr.Frame := { f0 with names := (SyncCut.threadsName, .integer 4) :: k4InitNames r.val pid.val }
  let f2 : Expr.Frame := { f0 with names := (MemCut.ranksName, .integer 4) :: f1.names }
  let f3 : Expr.Frame := { f0 with names := (`rank, .integer r.val) :: f2.names }
  let f4 : Expr.Frame := { f0 with names := (`tx, .integer t.val) :: f3.names }
  let f5 : Expr.Frame := { f0 with names := (`node_id, .integer (r.val / 2)) :: f4.names }
  let f6 : Expr.Frame := { f0 with names := (`local_rank, .integer (r.val % 2)) :: f5.names }
  let f7 : Expr.Frame := { f0 with names := (`peer_node_id, .integer (pid.val / 2)) :: f6.names }
  have h1 := walk_seq_eval (A := sFx (SyncCut.declareThreads 4)) (f := f0) (g := f1)
    (by rfl) (by rfl) (by dsimp only [sFx, stmtFx, stepFx, f0, f1]; rfl')
  have h2 := walk_seq_eval (A := sFx (MemCut.declareRanks 4)) (f := f1) (g := f2)
    (by rfl) (by rfl) (by dsimp only [sFx, stmtFx, stepFx, f0, f1, f2]; rfl')
  have h3 := walk_seq_eval (A := sFx (.assign (.variable `rank) (.integer r.val))) (f := f2) (g := f3)
    (by rfl) (by rfl) (by dsimp only [sFx, stmtFx, stepFx, f0, f1, f2, f3]; fin_cases r <;> rfl')
  have h4 := walk_seq_eval (A := sFx (.assign (.variable `tx) (.integer t.val))) (f := f3) (g := f4)
    (by rfl) (by rfl) (by dsimp only [sFx, stmtFx, stepFx, f0, f1, f2, f3, f4]; fin_cases t <;> rfl')
  have hev5 : Expr.eval f4 (.binary .floorDiv (.ident `rank) k4LocalWorldExpr) = .ok (.integer (r.val / 2)) :=
    k4_eval_div2 f4 (.ident `rank) r (k4_eval_ident f4 `rank (.integer r.val) rfl)
  have h5 := walk_seq_eval (A := sFx (.assign (.variable `node_id) (.binary .floorDiv (.ident `rank) k4LocalWorldExpr))) (f := f4) (g := f5)
    (by simp [sFx, stmtFx, stepFx, Expr.stepReads, Expr.evalReads, k4LocalWorldExpr]) (by rfl)
    (k4_step_var_nat_of_eval (by fin_cases r <;> decide) hev5 (by dsimp only [f0, f1, f2, f3, f4, f5]; fin_cases r <;> rfl'))
  have hev6 : Expr.eval f5 (.binary .mod (.ident `rank) k4LocalWorldExpr) = .ok (.integer (r.val % 2)) :=
    k4_eval_mod2 f5 (.ident `rank) r (k4_eval_ident f5 `rank (.integer r.val) rfl)
  have h6 := walk_seq_eval (A := sFx (.assign (.variable `local_rank) (.binary .mod (.ident `rank) k4LocalWorldExpr))) (f := f5) (g := f6)
    (by simp [sFx, stmtFx, stepFx, Expr.stepReads, Expr.evalReads, k4LocalWorldExpr]) (by rfl)
    (k4_step_var_nat_of_eval (by fin_cases r <;> decide) hev6 (by dsimp only [f0, f1, f2, f3, f4, f5, f6]; fin_cases r <;> rfl'))
  have hev7 : Expr.eval f6 (.binary .floorDiv (.ident `pid) k4LocalWorldExpr) = .ok (.integer (pid.val / 2)) :=
    k4_eval_div2 f6 (.ident `pid) pid (k4_eval_ident f6 `pid (.integer pid.val) rfl)
  have h7 := walk_seq_eval (A := sFx (.assign (.variable `peer_node_id) (.binary .floorDiv (.ident `pid) k4LocalWorldExpr))) (f := f6) (g := f7)
    (by simp [sFx, stmtFx, stepFx, Expr.stepReads, Expr.evalReads, k4LocalWorldExpr]) (by rfl)
    (k4_step_var_nat_of_eval (by fin_cases pid <;> decide) hev7 (by dsimp only [f0, f1, f2, f3, f4, f5, f6, f7]; fin_cases pid <;> rfl'))
  have hev8 : Expr.eval f7 (.binary .mod (.ident `pid) k4LocalWorldExpr) = .ok (.integer (pid.val % 2)) :=
    k4_eval_mod2 f7 (.ident `pid) pid (k4_eval_ident f7 `pid (.integer pid.val) rfl)
  have h8 := walk_seq_eval (A := sFx (.assign (.variable `peer_local_rank) (.binary .mod (.ident `pid) k4LocalWorldExpr))) (f := f7) (g := { f0 with names := k4ActiveNames r.val pid.val t.val })
    (by simp [sFx, stmtFx, stepFx, Expr.stepReads, Expr.evalReads, k4LocalWorldExpr]) (by rfl)
    (k4_step_var_nat_of_eval (by fin_cases pid <;> decide) hev8 (by dsimp only [f0, f1, f2, f3, f4, f5, f6, f7, k4ActiveNames]; fin_cases pid <;> rfl'))
  refine ⟨?_, ?_, ?_⟩
  · rw [(h0 _).1, (h1 _).1, (h2 _).1, (h3 _).1, (h4 _).1, (h5 _).1, (h6 _).1, (h7 _).1, (h8 _).1]
  · rw [(h0 _).2.1, (h1 _).2.1, (h2 _).2.1, (h3 _).2.1, (h4 _).2.1, (h5 _).2.1, (h6 _).2.1, (h7 _).2.1, (h8 _).2.1]
  · rw [(h0 _).2.2, (h1 _).2.2, (h2 _).2.2, (h3 _).2.2, (h4 _).2.2, (h5 _).2.2, (h6 _).2.2, (h7 _).2.2, (h8 _).2.2]

private theorem k4_init_walk_eq (ctx : Worker) (stScope waitScope waitSem : String) (r pid t : Fin 4) :
    let p := k4InitCur stScope waitScope waitSem r.val pid.val t.val
    let sFx := fun s => stmtFx ctx s
    let leaf := fun ss => Walk.leaf (Nested.checkWith Cursor.resolveCutWithPutBlock ctx k4SigRegion p ss) ss
    let B : Walk :=
      Walk.cond (Expr.eval · (.binary .eq (.ident `peer_local_rank) (.ident `local_rank)))
        (Expr.evalReads · (.binary .eq (.ident `peer_local_rank) (.ident `local_rank)))
        fun
          | .boolean Bool.true =>
            Walk.cond (Expr.eval · (.binary .ne (.ident `pid) (.ident `rank)))
              (Expr.evalReads · (.binary .ne (.ident `pid) (.ident `rank)))
              fun
                | .boolean Bool.true =>
                  Walk.seq (sFx (.assign (.variable `peer)
                    (.binary .add (.binary .mul (.ident `peer_node_id) k4LocalWorldExpr) (.ident `local_rank))))
                    (leaf [k4Hop1PutStmt, k4SyncStmt, k4Hop1StBranch stScope])
                | .boolean Bool.false =>
                  Walk.cond (Expr.eval · (.binary .and (.binary .lt (.ident `tx) (.integer 4)) (.binary .ne (.ident `tx) (.ident `rank))))
                    (Expr.evalReads · (.binary .and (.binary .lt (.ident `tx) (.integer 4)) (.binary .ne (.ident `tx) (.ident `rank))))
                    fun
                      | .boolean Bool.true => leaf [k4WaiterWaitStmt waitScope waitSem, k4SyncStmt]
                      | .boolean Bool.false => leaf [k4SyncStmt]
                      | _ => Walk.fail "expected a boolean condition"
                | _ => Walk.fail "expected a boolean condition"
          | .boolean Bool.false =>
            Walk.seq (sFx (.assign (.variable `peer)
              (.binary .add (.binary .mul (.ident `node_id) k4LocalWorldExpr) (.ident `peer_local_rank))))
              (Walk.seq (sFx (.assign (.variable `segment)
                (.binary .add (.binary .mul (.ident `peer_node_id) k4LocalWorldExpr) (.ident `local_rank))))
                (Walk.cond (Expr.eval · (.binary .ne (.ident `peer_node_id) (.ident `node_id)))
                  (Expr.evalReads · (.binary .ne (.ident `peer_node_id) (.ident `node_id)))
                  fun
                    | .boolean Bool.true =>
                      Walk.cond (Expr.eval · (.binary .eq (.ident `tx) (.integer 0)))
                        (Expr.evalReads · (.binary .eq (.ident `tx) (.integer 0)))
                        fun
                          | .boolean Bool.true => leaf [k4RelayWaitStmt waitScope waitSem, k4SyncStmt, k4ElsePutStmt, k4SyncStmt, k4ElseStBranch stScope]
                          | .boolean Bool.false => leaf [k4SyncStmt, k4ElsePutStmt, k4SyncStmt, k4ElseStBranch stScope]
                          | _ => Walk.fail "expected a boolean condition"
                    | .boolean Bool.false => leaf [k4ElsePutStmt, k4SyncStmt, k4ElseStBranch stScope]
                    | _ => Walk.fail "expected a boolean condition"))
          | _ => Walk.fail "expected a boolean condition"
    Nested.walkWithPutBlock ctx k4SigRegion p =
      Walk.seq (LocalWord.writeback ctx none)
        (Walk.seq (sFx (SyncCut.declareThreads 4))
          (Walk.seq (sFx (MemCut.declareRanks 4))
            (Walk.seq (sFx (.assign (.variable `rank) (.integer r.val)))
              (Walk.seq (sFx (.assign (.variable `tx) (.integer t.val)))
                (Walk.seq (sFx (.assign (.variable `node_id) (.binary .floorDiv (.ident `rank) k4LocalWorldExpr)))
                  (Walk.seq (sFx (.assign (.variable `local_rank) (.binary .mod (.ident `rank) k4LocalWorldExpr)))
                    (Walk.seq (sFx (.assign (.variable `peer_node_id) (.binary .floorDiv (.ident `pid) k4LocalWorldExpr)))
                      (Walk.seq (sFx (.assign (.variable `peer_local_rank) (.binary .mod (.ident `pid) k4LocalWorldExpr))) B)))))))) := by
  intro p sFx leaf B
  have hnested : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.true := rfl
  unfold Nested.walkWithPutBlock Nested.walkWith; rw [hnested]; rfl

private theorem k4_stage_init_waiter_self (stScope waitScope waitSem : String) (r : Fin 4) (σ : DistState) :
    let ctx := (k4Args r.val r.val r.val).worker
    let p := k4InitCur stScope waitScope waitSem r.val r.val r.val
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).reads σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).writes σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).run σ = some σ ∧
    (Nested.programWithPutBlock ctx k4SigRegion).next (.ok p) σ =
      .emitGroup ⟨k4Thread r.val r.val r.val, SyncCut.half ⟨r.val, [r.val]⟩ 4 0, .noValue⟩ []
        fun _ => .ok (k4WaitSyncWaitCur r.val r.val r.val) := by
  intro ctx p
  let fAct : Expr.Frame := { (p.frame σ) with names := k4ActiveNames r.val r.val r.val }
  have hcut : (Nested.resume p [k4SyncStmt]).cutAfterWithPutBlock ctx k4SigRegion fAct =
      .ok (.emitGroup ⟨k4Thread r.val r.val r.val, SyncCut.half ⟨r.val, [r.val]⟩ 4 0, .noValue⟩ []
        fun _ => .ok (k4WaitSyncWaitCur r.val r.val r.val)) := by
    dsimp only [ctx, p, fAct]; fin_cases r <;> rfl'
  have hW := k4_init_walk_eq ctx stScope waitScope waitSem r r r
  have hpre := k4_prelude_walk ctx stScope waitScope waitSem r r r σ
  have hc1 := walk_cond_eval (f := fAct) (v := .boolean Bool.true)
    (g := (Expr.eval · (.binary .eq (.ident `peer_local_rank) (.ident `local_rank))))
    (G := (Expr.evalReads · (.binary .eq (.ident `peer_local_rank) (.ident `local_rank))))
    (by dsimp only [fAct]; fin_cases r <;> rfl') (by simp [Expr.evalReads])
  have hc2 := walk_cond_eval (f := fAct) (v := .boolean Bool.false)
    (g := (Expr.eval · (.binary .ne (.ident `pid) (.ident `rank))))
    (G := (Expr.evalReads · (.binary .ne (.ident `pid) (.ident `rank))))
    (by dsimp only [fAct]; fin_cases r <;> rfl') (by simp [Expr.evalReads])
  have hc3 := walk_cond_eval (f := fAct) (v := .boolean Bool.false)
    (g := (Expr.eval · (.binary .and (.binary .lt (.ident `tx) (.integer 4)) (.binary .ne (.ident `tx) (.ident `rank)))))
    (G := (Expr.evalReads · (.binary .and (.binary .lt (.ident `tx) (.integer 4)) (.binary .ne (.ident `tx) (.ident `rank)))))
    (by dsimp only [fAct]; fin_cases r <;> rfl') (by simp [Expr.evalReads])
  have hl := walk_leaf_eval (chk := Nested.checkWith Cursor.resolveCutWithPutBlock ctx k4SigRegion p [k4SyncStmt]) (r := [k4SyncStmt]) (f := fAct)
  have hrun : (Nested.walkWithPutBlock ctx k4SigRegion p).run (p.frame σ) = .ok (fAct, [k4SyncStmt]) := by
    rw [hW, (hpre _).2.2, (hc1 _).2.2, (hc2 _).2.2, (hc3 _).2.2, hl.2.2]; unfold Nested.checkWith
    change (fun _ => (fAct, [k4SyncStmt])) <$> ((fun _ => ()) <$> (Nested.resume p [k4SyncStmt]).cutAfterWithPutBlock ctx k4SigRegion fAct) = _
    rw [hcut]; rfl
  refine ⟨?_, ?_, ?_, ?_⟩
  · show (Nested.walkWithPutBlock ctx k4SigRegion p).reads (p.frame σ) = ∅; rw [hW, (hpre _).1, (hc1 _).1, (hc2 _).1, (hc3 _).1, hl.1]
  · show (Nested.walkWithPutBlock ctx k4SigRegion p).writes (p.frame σ) = ∅; rw [hW, (hpre _).2.1, (hc1 _).2.1, (hc2 _).2.1, (hc3 _).2.1, hl.2.1]
  · show (Prod.fst <$> (Nested.walkWithPutBlock ctx k4SigRegion p).run (p.frame σ)).toOption.map (·.memory) = some σ; rw [hrun]; rfl
  · show ((Nested.walkWithPutBlock ctx k4SigRegion p).run (p.frame σ) >>= fun fr =>
      (Nested.resume p fr.2).cutAfterWithPutBlock ctx k4SigRegion fr.1).toOption.getD .finish = _
    rw [hrun]; dsimp only [Bind.bind, Except.bind]; rw [hcut]; rfl

private theorem k4_stage_init_waiter_active (stScope waitScope waitSem : String) (wm : Dist.Mode)
    (hwait : (waitScope = "sys" ∧ waitSem = "acquire" ∧ wm = .atomic .sys .acquire) ∨
             (waitScope = "gpu" ∧ waitSem = "acquire" ∧ wm = .atomic .gpu .acquire) ∨
             (waitScope = "sys" ∧ waitSem = "volatile" ∧ wm = .plain))
    (r t : Fin 4) (hne : t ≠ r) (σ : DistState) :
    let ctx := (k4Args r.val r.val t.val).worker
    let p := k4InitCur stScope waitScope waitSem r.val r.val t.val
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).reads σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).writes σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).run σ = some σ ∧
    (Nested.programWithPutBlock ctx k4SigRegion).next (.ok p) σ =
      .emitGroup ⟨k4Thread r.val r.val t.val,
        .wait (.word (flagAddr r.val t.val)) .eq 11 wm, .noValue⟩ []
        fun _ => .ok (k4WaitSyncArrCur r.val r.val t.val) := by
  intro ctx p
  let fAct : Expr.Frame := { (p.frame σ) with names := k4ActiveNames r.val r.val t.val }
  let tail : List Statement := [k4WaiterWaitStmt waitScope waitSem, k4SyncStmt]
  have hcut : (Nested.resume p tail).cutAfterWithPutBlock ctx k4SigRegion fAct =
      .ok (.emitGroup ⟨k4Thread r.val r.val t.val,
        .wait (.word (flagAddr r.val t.val)) .eq 11 wm, .noValue⟩ []
        fun _ => .ok (k4WaitSyncArrCur r.val r.val t.val)) := by
    have hag : ctx.agent = k4Thread r.val r.val t.val := by
      rw [ScaleArgs.worker_agent]; exact k4Args_threadAgent r.val r.val t
    have hrest : (Nested.resume p tail).rest = tail := by
      simp [Nested.resume, tail, p, k4InitCur, Cursor.rest, Cursor.site, k4WaiterWaitStmt]
    unfold Cursor.cutAfterWithPutBlock Cursor.cutAfterWith
    rw [hrest, hag]
    dsimp only [Nested.resume, p, tail, k4InitCur, fAct]
    rw [Cursor.resolveCutWithPutBlock_other _ _ _ _ (fun _ h => by simp [k4WaiterWaitStmt] at h)]
    dsimp only [Cursor.resolveCut, k4WaiterWaitStmt, Cursor.start]
    change (k4WaitSyncArrCur r.val r.val t.val).resolveWait (k4Thread r.val r.val t.val) .eq _ k4SigRegion = _
    apply resolveWait_of_const_layout
    · rcases hwait with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ <;> (fin_cases r <;> fin_cases t <;> rfl')
    · intro c _ _ _ hev; injection hev with hc; injection hc with hcf; subst hcf; simp [k4SigRegion, flagAddr]
  have hW := k4_init_walk_eq ctx stScope waitScope waitSem r r t
  have hpre := k4_prelude_walk ctx stScope waitScope waitSem r r t σ
  have hc1 := walk_cond_eval (f := fAct) (v := .boolean Bool.true)
    (g := (Expr.eval · (.binary .eq (.ident `peer_local_rank) (.ident `local_rank))))
    (G := (Expr.evalReads · (.binary .eq (.ident `peer_local_rank) (.ident `local_rank))))
    (by dsimp only [fAct]; fin_cases r <;> fin_cases t <;> rfl') (by simp [Expr.evalReads])
  have hc2 := walk_cond_eval (f := fAct) (v := .boolean Bool.false)
    (g := (Expr.eval · (.binary .ne (.ident `pid) (.ident `rank))))
    (G := (Expr.evalReads · (.binary .ne (.ident `pid) (.ident `rank))))
    (by dsimp only [fAct]; fin_cases r <;> fin_cases t <;> rfl') (by simp [Expr.evalReads])
  have hc3 := walk_cond_eval (f := fAct) (v := .boolean Bool.true)
    (g := (Expr.eval · (.binary .and (.binary .lt (.ident `tx) (.integer 4)) (.binary .ne (.ident `tx) (.ident `rank)))))
    (G := (Expr.evalReads · (.binary .and (.binary .lt (.ident `tx) (.integer 4)) (.binary .ne (.ident `tx) (.ident `rank)))))
    (by dsimp only [fAct]; fin_cases r <;> fin_cases t <;> first | exact absurd rfl hne | rfl') (by simp [Expr.evalReads])
  have hl := walk_leaf_eval (chk := Nested.checkWith Cursor.resolveCutWithPutBlock ctx k4SigRegion p tail) (r := tail) (f := fAct)
  have hrun : (Nested.walkWithPutBlock ctx k4SigRegion p).run (p.frame σ) = .ok (fAct, tail) := by
    rw [hW, (hpre _).2.2, (hc1 _).2.2, (hc2 _).2.2, (hc3 _).2.2, hl.2.2]; unfold Nested.checkWith
    change (fun _ => (fAct, tail)) <$> ((fun _ => ()) <$> (Nested.resume p tail).cutAfterWithPutBlock ctx k4SigRegion fAct) = _
    rw [hcut]; rfl
  refine ⟨?_, ?_, ?_, ?_⟩
  · show (Nested.walkWithPutBlock ctx k4SigRegion p).reads (p.frame σ) = ∅; rw [hW, (hpre _).1, (hc1 _).1, (hc2 _).1, (hc3 _).1, hl.1]
  · show (Nested.walkWithPutBlock ctx k4SigRegion p).writes (p.frame σ) = ∅; rw [hW, (hpre _).2.1, (hc1 _).2.1, (hc2 _).2.1, (hc3 _).2.1, hl.2.1]
  · show (Prod.fst <$> (Nested.walkWithPutBlock ctx k4SigRegion p).run (p.frame σ)).toOption.map (·.memory) = some σ; rw [hrun]; rfl
  · show ((Nested.walkWithPutBlock ctx k4SigRegion p).run (p.frame σ) >>= fun fr =>
      (Nested.resume p fr.2).cutAfterWithPutBlock ctx k4SigRegion fr.1).toOption.getD .finish = _
    rw [hrun]; dsimp only [Bind.bind, Except.bind]; rw [hcut]; rfl

private theorem k4_stage_init_sender (stScope waitScope waitSem : String) (r pid t : Fin 4)
    (hne : pid ≠ r) (hnotRel : k4IsRelay r.val pid.val = Bool.false) (σ : DistState) :
    let ctx := (k4Args r.val pid.val t.val).worker
    let p := k4InitCur stScope waitScope waitSem r.val pid.val t.val
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).reads σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).writes σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).run σ = some σ ∧
    (Nested.programWithPutBlock ctx k4SigRegion).next (.ok p) σ =
      .emitGroup ⟨k4Thread r.val pid.val t.val,
        .access .load (bufAddr r.val (r.val * 16 + (4 * t.val + 0))) .plain, .noValue⟩ []
        (PutCut.loadResult fun v => k4SendPutCur stScope r.val pid.val t.val 1 v) := by
  intro ctx p
  let fAct : Expr.Frame := { (p.frame σ) with names := k4ActiveNames r.val pid.val t.val }
  let fSend : Expr.Frame := { (p.frame σ) with names := k4SendBaseNames r.val pid.val t.val }
  let tail : List Statement := [k4SendPutStmt r.val pid.val, k4SyncStmt, k4SendStBranch stScope r.val pid.val]
  have hcut : (Nested.resume p tail).cutAfterWithPutBlock ctx k4SigRegion fSend =
      .ok (.emitGroup ⟨k4Thread r.val pid.val t.val,
        .access .load (bufAddr r.val (r.val * 16 + (4 * t.val + 0))) .plain, .noValue⟩ []
        (PutCut.loadResult fun v => k4SendPutCur stScope r.val pid.val t.val 1 v)) := by
    have hag : ctx.agent = k4Thread r.val pid.val t.val := by
      rw [ScaleArgs.worker_agent]; exact k4Args_threadAgent r.val pid.val t
    have hrest : (Nested.resume p tail).rest = tail := by
      unfold Nested.resume tail k4SendPutStmt Cursor.rest Cursor.site; split_ifs <;> rfl
    unfold Cursor.cutAfterWithPutBlock Cursor.cutAfterWith
    rw [hrest, hag]
    dsimp only [Nested.resume, p, tail, k4InitCur, fSend]
    by_cases hmod : pid.val % 2 = r.val % 2
    · have hq := k4_send_resolvePut_load stScope r pid t hne hnotRel 0
        (Cursor.start fSend [k4SyncStmt, k4SendStBranch stScope r.val pid.val] [`symm_flag])
        (Or.inr ⟨rfl, rfl⟩) rfl rfl rfl rfl rfl rfl
      simp only [k4SendPutStmt, k4SendPutArgs, hmod, ↓reduceIte] at hq ⊢
      exact hq
    · have hq := k4_send_resolvePut_load stScope r pid t hne hnotRel 0
        (Cursor.start fSend [k4SyncStmt, k4SendStBranch stScope r.val pid.val] [`symm_flag])
        (Or.inr ⟨rfl, rfl⟩) rfl rfl rfl rfl rfl rfl
      simp only [k4SendPutStmt, k4SendPutArgs, hmod, ↓reduceIte] at hq ⊢
      exact hq
  revert hcut
  dsimp only [ctx]
  generalize (k4Args r.val pid.val t.val).worker = wctx
  intro hcut
  have hW := k4_init_walk_eq wctx stScope waitScope waitSem r pid t
  have hpre := k4_prelude_walk wctx stScope waitScope waitSem r pid t σ
  let sFx := fun s => stmtFx wctx s
  by_cases hmod : pid.val % 2 = r.val % 2
  · -- Hop-1 sender (`peer_local_rank = local_rank ∧ pid ≠ rank`)
    have hc1 := walk_cond_eval (f := fAct) (v := .boolean Bool.true)
      (g := (Expr.eval · (.binary .eq (.ident `peer_local_rank) (.ident `local_rank))))
      (G := (Expr.evalReads · (.binary .eq (.ident `peer_local_rank) (.ident `local_rank))))
      (by dsimp only [fAct]; fin_cases r <;> fin_cases pid <;> first | exact absurd hmod (by decide) | rfl') (by simp [Expr.evalReads])
    have hc2 := walk_cond_eval (f := fAct) (v := .boolean Bool.true)
      (g := (Expr.eval · (.binary .ne (.ident `pid) (.ident `rank))))
      (G := (Expr.evalReads · (.binary .ne (.ident `pid) (.ident `rank))))
      (by dsimp only [fAct]; fin_cases r <;> fin_cases pid <;> first | exact absurd rfl hne | rfl') (by simp [Expr.evalReads])
    have hp1_ev : Expr.eval fAct (.binary .add (.binary .mul (.ident `peer_node_id) k4LocalWorldExpr) (.ident `local_rank)) =
        .ok (.integer (k4Peer r.val pid.val)) := by
      have h := k4_eval_mul2_add fAct (.ident `peer_node_id) (.ident `local_rank)
        ⟨pid.val / 2, by omega⟩ ⟨r.val % 2, by omega⟩
        (k4_eval_ident fAct `peer_node_id (.integer (pid.val / 2)) rfl)
        (k4_eval_ident fAct `local_rank (.integer (r.val % 2)) rfl)
      simpa only [k4Peer, hmod, ↓reduceIte] using h
    have hp1 := walk_seq_eval
      (A := sFx (.assign (.variable `peer) (.binary .add (.binary .mul (.ident `peer_node_id) k4LocalWorldExpr) (.ident `local_rank))))
      (f := fAct) (g := fSend)
      (by simp [sFx, stmtFx, stepFx, Expr.stepReads, Expr.evalReads, k4LocalWorldExpr]) (by rfl)
      (by
        have hfs : fSend = { fAct with names := (`peer, .integer (k4Peer r.val pid.val)) :: fAct.names } := by
          dsimp only [fAct, fSend, k4SendBaseNames, k4Hop1Names]; rw [if_pos hmod]
        rw [hfs]
        exact k4_step_var_nat_of_eval (by have := @k4Peer_lt r pid; omega) hp1_ev (by dsimp only [fAct]; fin_cases r <;> fin_cases pid <;> rfl'))
    have htailEq : tail = [k4Hop1PutStmt, k4SyncStmt, k4Hop1StBranch stScope] := by
      simp [tail, k4SendPutStmt, k4SendStBranch, hmod]
    have hl := walk_leaf_eval (chk := Nested.checkWith Cursor.resolveCutWithPutBlock wctx k4SigRegion p tail) (r := tail) (f := fSend)
    have hrun : (Nested.walkWithPutBlock wctx k4SigRegion p).run (p.frame σ) = .ok (fSend, tail) := by
      rw [hW, (hpre _).2.2, (hc1 _).2.2, (hc2 _).2.2, (hp1 _).2.2, ← htailEq, hl.2.2]; unfold Nested.checkWith
      change (fun _ => (fSend, tail)) <$> ((fun _ => ()) <$> (Nested.resume p tail).cutAfterWithPutBlock wctx k4SigRegion fSend) = _
      rw [hcut]; rfl
    refine ⟨?_, ?_, ?_, ?_⟩
    · show (Nested.walkWithPutBlock wctx k4SigRegion p).reads (p.frame σ) = ∅; rw [hW, (hpre _).1, (hc1 _).1, (hc2 _).1, (hp1 _).1, ← htailEq, hl.1]
    · show (Nested.walkWithPutBlock wctx k4SigRegion p).writes (p.frame σ) = ∅; rw [hW, (hpre _).2.1, (hc1 _).2.1, (hc2 _).2.1, (hp1 _).2.1, ← htailEq, hl.2.1]
    · show (Prod.fst <$> (Nested.walkWithPutBlock wctx k4SigRegion p).run (p.frame σ)).toOption.map (·.memory) = some σ; rw [hrun]; rfl
    · show ((Nested.walkWithPutBlock wctx k4SigRegion p).run (p.frame σ) >>= fun fr =>
        (Nested.resume p fr.2).cutAfterWithPutBlock wctx k4SigRegion fr.1).toOption.getD .finish = _
      rw [hrun]; dsimp only [Bind.bind, Except.bind]; rw [hcut]; rfl
  · -- Intra-node direct sender (`peer_local_rank ≠ local_rank ∧ peer_node_id = node_id`)
    have hnodeEq : pid.val / 2 = r.val / 2 := by
      fin_cases r <;> fin_cases pid <;> simp_all [k4IsRelay]
    let fPeer : Expr.Frame := { (p.frame σ) with names := (`peer, .integer (k4Peer r.val pid.val)) :: k4ActiveNames r.val pid.val t.val }
    have hc1 := walk_cond_eval (f := fAct) (v := .boolean Bool.false)
      (g := (Expr.eval · (.binary .eq (.ident `peer_local_rank) (.ident `local_rank))))
      (G := (Expr.evalReads · (.binary .eq (.ident `peer_local_rank) (.ident `local_rank))))
      (by dsimp only [fAct]; fin_cases r <;> fin_cases pid <;> first | exact absurd (by decide) hmod | rfl') (by simp [Expr.evalReads])
    have hp1_ev : Expr.eval fAct (.binary .add (.binary .mul (.ident `node_id) k4LocalWorldExpr) (.ident `peer_local_rank)) =
        .ok (.integer (k4Peer r.val pid.val)) := by
      have h := k4_eval_mul2_add fAct (.ident `node_id) (.ident `peer_local_rank)
        ⟨r.val / 2, by omega⟩ ⟨pid.val % 2, by omega⟩
        (k4_eval_ident fAct `node_id (.integer (r.val / 2)) rfl)
        (k4_eval_ident fAct `peer_local_rank (.integer (pid.val % 2)) rfl)
      simpa only [k4Peer, hmod, ↓reduceIte] using h
    have hp1 := walk_seq_eval
      (A := sFx (.assign (.variable `peer) (.binary .add (.binary .mul (.ident `node_id) k4LocalWorldExpr) (.ident `peer_local_rank))))
      (f := fAct) (g := fPeer)
      (by simp [sFx, stmtFx, stepFx, Expr.stepReads, Expr.evalReads, k4LocalWorldExpr]) (by rfl)
      (k4_step_var_nat_of_eval (by have := @k4Peer_lt r pid; omega) hp1_ev (by dsimp only [fAct, fPeer]; fin_cases r <;> fin_cases pid <;> rfl'))
    have hp2_ev : Expr.eval fPeer (.binary .add (.binary .mul (.ident `peer_node_id) k4LocalWorldExpr) (.ident `local_rank)) =
        .ok (.integer (k4Seg r.val pid.val)) := by
      have h := k4_eval_mul2_add fPeer (.ident `peer_node_id) (.ident `local_rank)
        ⟨pid.val / 2, by omega⟩ ⟨r.val % 2, by omega⟩
        (k4_eval_ident fPeer `peer_node_id (.integer (pid.val / 2)) rfl)
        (k4_eval_ident fPeer `local_rank (.integer (r.val % 2)) rfl)
      simpa only [k4Seg, hmod, ↓reduceIte] using h
    have hp2 := walk_seq_eval
      (A := sFx (.assign (.variable `segment) (.binary .add (.binary .mul (.ident `peer_node_id) k4LocalWorldExpr) (.ident `local_rank))))
      (f := fPeer) (g := fSend)
      (by simp [sFx, stmtFx, stepFx, Expr.stepReads, Expr.evalReads, k4LocalWorldExpr]) (by rfl)
      (by
        have hfs : fSend = { fPeer with names := (`segment, .integer (k4Seg r.val pid.val)) :: fPeer.names } := by
          dsimp only [fPeer, fSend, k4SendBaseNames, k4ElseNames]; rw [if_neg hmod]
        rw [hfs]
        exact k4_step_var_nat_of_eval (by have := @k4Seg_lt r pid; omega) hp2_ev (by dsimp only [fPeer]; fin_cases r <;> fin_cases pid <;> rfl'))
    have hc3 := walk_cond_eval (f := fSend) (v := .boolean Bool.false)
      (g := (Expr.eval · (.binary .ne (.ident `peer_node_id) (.ident `node_id))))
      (G := (Expr.evalReads · (.binary .ne (.ident `peer_node_id) (.ident `node_id))))
      (by dsimp only [fSend, k4SendBaseNames]; rw [if_neg hmod]; fin_cases r <;> fin_cases pid <;> first | exact absurd hnodeEq (by decide) | rfl')
      (by simp [Expr.evalReads])
    have htailEq : tail = [k4ElsePutStmt, k4SyncStmt, k4ElseStBranch stScope] := by
      simp [tail, k4SendPutStmt, k4SendStBranch, hmod]
    have hl := walk_leaf_eval (chk := Nested.checkWith Cursor.resolveCutWithPutBlock wctx k4SigRegion p tail) (r := tail) (f := fSend)
    have hrun : (Nested.walkWithPutBlock wctx k4SigRegion p).run (p.frame σ) = .ok (fSend, tail) := by
      rw [hW, (hpre _).2.2, (hc1 _).2.2, (hp1 _).2.2, (hp2 _).2.2, (hc3 _).2.2, ← htailEq, hl.2.2]; unfold Nested.checkWith
      change (fun _ => (fSend, tail)) <$> ((fun _ => ()) <$> (Nested.resume p tail).cutAfterWithPutBlock wctx k4SigRegion fSend) = _
      rw [hcut]; rfl
    refine ⟨?_, ?_, ?_, ?_⟩
    · show (Nested.walkWithPutBlock wctx k4SigRegion p).reads (p.frame σ) = ∅; rw [hW, (hpre _).1, (hc1 _).1, (hp1 _).1, (hp2 _).1, (hc3 _).1, ← htailEq, hl.1]
    · show (Nested.walkWithPutBlock wctx k4SigRegion p).writes (p.frame σ) = ∅; rw [hW, (hpre _).2.1, (hc1 _).2.1, (hp1 _).2.1, (hp2 _).2.1, (hc3 _).2.1, ← htailEq, hl.2.1]
    · show (Prod.fst <$> (Nested.walkWithPutBlock wctx k4SigRegion p).run (p.frame σ)).toOption.map (·.memory) = some σ; rw [hrun]; rfl
    · show ((Nested.walkWithPutBlock wctx k4SigRegion p).run (p.frame σ) >>= fun fr =>
        (Nested.resume p fr.2).cutAfterWithPutBlock wctx k4SigRegion fr.1).toOption.getD .finish = _
      rw [hrun]; dsimp only [Bind.bind, Except.bind]; rw [hcut]; rfl

private theorem k4_stage_init_relay_t0 (stScope waitScope waitSem : String) (wm : Dist.Mode)
    (hwait : (waitScope = "sys" ∧ waitSem = "acquire" ∧ wm = .atomic .sys .acquire) ∨
             (waitScope = "gpu" ∧ waitSem = "acquire" ∧ wm = .atomic .gpu .acquire) ∨
             (waitScope = "sys" ∧ waitSem = "volatile" ∧ wm = .plain))
    (r pid : Fin 4) (hrel : k4IsRelay r.val pid.val = Bool.true) (σ : DistState) :
    let ctx := (k4Args r.val pid.val 0).worker
    let p := k4InitCur stScope waitScope waitSem r.val pid.val 0
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).reads σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).writes σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).run σ = some σ ∧
    (Nested.programWithPutBlock ctx k4SigRegion).next (.ok p) σ =
      .emitGroup ⟨k4Thread r.val pid.val 0,
        .wait (.word (flagAddr r.val (k4Seg r.val pid.val))) .eq 11 wm, .noValue⟩ []
        fun _ => .ok (k4RelaySync1ArrCur stScope r.val pid.val 0) := by
  intro ctx p
  let fAct : Expr.Frame := { (p.frame σ) with names := k4ActiveNames r.val pid.val 0 }
  let fPeer : Expr.Frame := { (p.frame σ) with names := (`peer, .integer (k4Peer r.val pid.val)) :: k4ActiveNames r.val pid.val 0 }
  let fElse : Expr.Frame := { (p.frame σ) with names := k4ElseNames r.val pid.val 0 }
  let tail : List Statement := [k4RelayWaitStmt waitScope waitSem, k4SyncStmt, k4ElsePutStmt, k4SyncStmt, k4ElseStBranch stScope]
  have hmod : pid.val % 2 ≠ r.val % 2 := by fin_cases r <;> fin_cases pid <;> simp_all [k4IsRelay]
  have hnode : pid.val / 2 ≠ r.val / 2 := by fin_cases r <;> fin_cases pid <;> simp_all [k4IsRelay]
  have hcut : (Nested.resume p tail).cutAfterWithPutBlock ctx k4SigRegion fElse =
      .ok (.emitGroup ⟨k4Thread r.val pid.val 0,
        .wait (.word (flagAddr r.val (k4Seg r.val pid.val))) .eq 11 wm, .noValue⟩ []
        fun _ => .ok (k4RelaySync1ArrCur stScope r.val pid.val 0)) := by
    have hag : ctx.agent = k4Thread r.val pid.val 0 := by
      rw [ScaleArgs.worker_agent]; exact k4Args_threadAgent r.val pid.val 0
    have hrest : (Nested.resume p tail).rest = tail := by
      simp [Nested.resume, tail, p, k4InitCur, Cursor.rest, Cursor.site, k4RelayWaitStmt]
    unfold Cursor.cutAfterWithPutBlock Cursor.cutAfterWith
    rw [hrest, hag]
    dsimp only [Nested.resume, p, tail, k4InitCur, fElse]
    rw [Cursor.resolveCutWithPutBlock_other _ _ _ _ (fun _ h => by simp [k4RelayWaitStmt] at h)]
    dsimp only [Cursor.resolveCut, k4RelayWaitStmt, Cursor.start]
    change (k4RelaySync1ArrCur stScope r.val pid.val 0).resolveWait (k4Thread r.val pid.val 0) .eq _ k4SigRegion = _
    apply resolveWait_of_const_layout
    · rcases hwait with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ <;>
        (fin_cases r <;> fin_cases pid <;> first | exact absurd hrel (by decide) | rfl')
    · intro c _ _ _ hev; injection hev with hc; injection hc with hcf; subst hcf; simp [k4SigRegion, flagAddr]
  revert hcut
  dsimp only [ctx]
  generalize (k4Args r.val pid.val 0).worker = wctx
  intro hcut
  have hW := k4_init_walk_eq wctx stScope waitScope waitSem r pid 0
  have hpre := k4_prelude_walk wctx stScope waitScope waitSem r pid 0 σ
  simp only [Fin.val_zero] at hW hpre
  let sFx := fun s => stmtFx wctx s
  have hc1 := walk_cond_eval (f := fAct) (v := .boolean Bool.false)
    (g := (Expr.eval · (.binary .eq (.ident `peer_local_rank) (.ident `local_rank))))
    (G := (Expr.evalReads · (.binary .eq (.ident `peer_local_rank) (.ident `local_rank))))
    (by dsimp only [fAct]; fin_cases r <;> fin_cases pid <;> first | exact absurd hrel (by decide) | rfl') (by simp [Expr.evalReads])
  have hp1_ev : Expr.eval fAct (.binary .add (.binary .mul (.ident `node_id) k4LocalWorldExpr) (.ident `peer_local_rank)) =
      .ok (.integer (k4Peer r.val pid.val)) := by
    have h := k4_eval_mul2_add fAct (.ident `node_id) (.ident `peer_local_rank)
      ⟨r.val / 2, by omega⟩ ⟨pid.val % 2, by omega⟩
      (k4_eval_ident fAct `node_id (.integer (r.val / 2)) rfl)
      (k4_eval_ident fAct `peer_local_rank (.integer (pid.val % 2)) rfl)
    simpa only [k4Peer, hmod, ↓reduceIte] using h
  have hp1 := walk_seq_eval
    (A := sFx (.assign (.variable `peer) (.binary .add (.binary .mul (.ident `node_id) k4LocalWorldExpr) (.ident `peer_local_rank))))
    (f := fAct) (g := fPeer)
    (by simp [sFx, stmtFx, stepFx, Expr.stepReads, Expr.evalReads, k4LocalWorldExpr]) (by rfl)
    (k4_step_var_nat_of_eval (by have := @k4Peer_lt r pid; omega) hp1_ev (by dsimp only [fAct, fPeer]; fin_cases r <;> fin_cases pid <;> rfl'))
  have hp2_ev : Expr.eval fPeer (.binary .add (.binary .mul (.ident `peer_node_id) k4LocalWorldExpr) (.ident `local_rank)) =
      .ok (.integer (k4Seg r.val pid.val)) := by
    have h := k4_eval_mul2_add fPeer (.ident `peer_node_id) (.ident `local_rank)
      ⟨pid.val / 2, by omega⟩ ⟨r.val % 2, by omega⟩
      (k4_eval_ident fPeer `peer_node_id (.integer (pid.val / 2)) rfl)
      (k4_eval_ident fPeer `local_rank (.integer (r.val % 2)) rfl)
    simpa only [k4Seg, hmod, ↓reduceIte] using h
  have hp2 := walk_seq_eval
    (A := sFx (.assign (.variable `segment) (.binary .add (.binary .mul (.ident `peer_node_id) k4LocalWorldExpr) (.ident `local_rank))))
    (f := fPeer) (g := fElse)
    (by simp [sFx, stmtFx, stepFx, Expr.stepReads, Expr.evalReads, k4LocalWorldExpr]) (by rfl)
    (k4_step_var_nat_of_eval (by have := @k4Seg_lt r pid; omega) hp2_ev (by dsimp only [fPeer, fElse, k4ElseNames]; fin_cases r <;> fin_cases pid <;> rfl'))
  have hc3 := walk_cond_eval (f := fElse) (v := .boolean Bool.true)
    (g := (Expr.eval · (.binary .ne (.ident `peer_node_id) (.ident `node_id))))
    (G := (Expr.evalReads · (.binary .ne (.ident `peer_node_id) (.ident `node_id))))
    (by dsimp only [fElse]; fin_cases r <;> fin_cases pid <;> first | exact absurd hrel (by decide) | rfl') (by simp [Expr.evalReads])
  have hc4 := walk_cond_eval (f := fElse) (v := .boolean Bool.true)
    (g := (Expr.eval · (.binary .eq (.ident `tx) (.integer 0))))
    (G := (Expr.evalReads · (.binary .eq (.ident `tx) (.integer 0))))
    (by dsimp only [fElse]; fin_cases r <;> fin_cases pid <;> rfl') (by simp [Expr.evalReads])
  have hl := walk_leaf_eval (chk := Nested.checkWith Cursor.resolveCutWithPutBlock wctx k4SigRegion p tail) (r := tail) (f := fElse)
  have hrun : (Nested.walkWithPutBlock wctx k4SigRegion p).run (p.frame σ) = .ok (fElse, tail) := by
    rw [hW, (hpre _).2.2, (hc1 _).2.2, (hp1 _).2.2, (hp2 _).2.2, (hc3 _).2.2, (hc4 _).2.2, hl.2.2]; unfold Nested.checkWith
    change (fun _ => (fElse, tail)) <$> ((fun _ => ()) <$> (Nested.resume p tail).cutAfterWithPutBlock wctx k4SigRegion fElse) = _
    rw [hcut]; rfl
  refine ⟨?_, ?_, ?_, ?_⟩
  · show (Nested.walkWithPutBlock wctx k4SigRegion p).reads (p.frame σ) = ∅; rw [hW, (hpre _).1, (hc1 _).1, (hp1 _).1, (hp2 _).1, (hc3 _).1, (hc4 _).1, hl.1]
  · show (Nested.walkWithPutBlock wctx k4SigRegion p).writes (p.frame σ) = ∅; rw [hW, (hpre _).2.1, (hc1 _).2.1, (hp1 _).2.1, (hp2 _).2.1, (hc3 _).2.1, (hc4 _).2.1, hl.2.1]
  · show (Prod.fst <$> (Nested.walkWithPutBlock wctx k4SigRegion p).run (p.frame σ)).toOption.map (·.memory) = some σ; rw [hrun]; rfl
  · show ((Nested.walkWithPutBlock wctx k4SigRegion p).run (p.frame σ) >>= fun fr =>
      (Nested.resume p fr.2).cutAfterWithPutBlock wctx k4SigRegion fr.1).toOption.getD .finish = _
    rw [hrun]; dsimp only [Bind.bind, Except.bind]; rw [hcut]; rfl

private theorem k4_stage_init_relay_tnz (stScope waitScope waitSem : String) (r pid t : Fin 4)
    (hrel : k4IsRelay r.val pid.val = Bool.true) (ht : t.val ≠ 0) (σ : DistState) :
    let ctx := (k4Args r.val pid.val t.val).worker
    let p := k4InitCur stScope waitScope waitSem r.val pid.val t.val
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).reads σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).writes σ = ∅ ∧
    ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok p)).run σ = some σ ∧
    (Nested.programWithPutBlock ctx k4SigRegion).next (.ok p) σ =
      .emitGroup ⟨k4Thread r.val pid.val t.val, SyncCut.half ⟨r.val, [pid.val]⟩ 4 0, .noValue⟩ []
        fun _ => .ok (k4RelaySync1WaitCur stScope r.val pid.val t.val) := by
  intro ctx p
  let fAct : Expr.Frame := { (p.frame σ) with names := k4ActiveNames r.val pid.val t.val }
  let fPeer : Expr.Frame := { (p.frame σ) with names := (`peer, .integer (k4Peer r.val pid.val)) :: k4ActiveNames r.val pid.val t.val }
  let fElse : Expr.Frame := { (p.frame σ) with names := k4ElseNames r.val pid.val t.val }
  let tail : List Statement := [k4SyncStmt, k4ElsePutStmt, k4SyncStmt, k4ElseStBranch stScope]
  have hmod : pid.val % 2 ≠ r.val % 2 := by fin_cases r <;> fin_cases pid <;> simp_all [k4IsRelay]
  have hcut : (Nested.resume p tail).cutAfterWithPutBlock ctx k4SigRegion fElse =
      .ok (.emitGroup ⟨k4Thread r.val pid.val t.val, SyncCut.half ⟨r.val, [pid.val]⟩ 4 0, .noValue⟩ []
        fun _ => .ok (k4RelaySync1WaitCur stScope r.val pid.val t.val)) := by
    dsimp only [ctx, p, fElse, tail]
    fin_cases r <;> fin_cases pid <;> fin_cases t <;> first | exact absurd hrel (by decide) | rfl'
  revert hcut
  dsimp only [ctx]
  generalize (k4Args r.val pid.val t.val).worker = wctx
  intro hcut
  have hW := k4_init_walk_eq wctx stScope waitScope waitSem r pid t
  have hpre := k4_prelude_walk wctx stScope waitScope waitSem r pid t σ
  let sFx := fun s => stmtFx wctx s
  have hc1 := walk_cond_eval (f := fAct) (v := .boolean Bool.false)
    (g := (Expr.eval · (.binary .eq (.ident `peer_local_rank) (.ident `local_rank))))
    (G := (Expr.evalReads · (.binary .eq (.ident `peer_local_rank) (.ident `local_rank))))
    (by dsimp only [fAct]; fin_cases r <;> fin_cases pid <;> first | exact absurd hrel (by decide) | rfl') (by simp [Expr.evalReads])
  have hp1_ev : Expr.eval fAct (.binary .add (.binary .mul (.ident `node_id) k4LocalWorldExpr) (.ident `peer_local_rank)) =
      .ok (.integer (k4Peer r.val pid.val)) := by
    have h := k4_eval_mul2_add fAct (.ident `node_id) (.ident `peer_local_rank)
      ⟨r.val / 2, by omega⟩ ⟨pid.val % 2, by omega⟩
      (k4_eval_ident fAct `node_id (.integer (r.val / 2)) rfl)
      (k4_eval_ident fAct `peer_local_rank (.integer (pid.val % 2)) rfl)
    simpa only [k4Peer, hmod, ↓reduceIte] using h
  have hp1 := walk_seq_eval
    (A := sFx (.assign (.variable `peer) (.binary .add (.binary .mul (.ident `node_id) k4LocalWorldExpr) (.ident `peer_local_rank))))
    (f := fAct) (g := fPeer)
    (by simp [sFx, stmtFx, stepFx, Expr.stepReads, Expr.evalReads, k4LocalWorldExpr]) (by rfl)
    (k4_step_var_nat_of_eval (by have := @k4Peer_lt r pid; omega) hp1_ev (by dsimp only [fAct, fPeer]; fin_cases r <;> fin_cases pid <;> rfl'))
  have hp2_ev : Expr.eval fPeer (.binary .add (.binary .mul (.ident `peer_node_id) k4LocalWorldExpr) (.ident `local_rank)) =
      .ok (.integer (k4Seg r.val pid.val)) := by
    have h := k4_eval_mul2_add fPeer (.ident `peer_node_id) (.ident `local_rank)
      ⟨pid.val / 2, by omega⟩ ⟨r.val % 2, by omega⟩
      (k4_eval_ident fPeer `peer_node_id (.integer (pid.val / 2)) rfl)
      (k4_eval_ident fPeer `local_rank (.integer (r.val % 2)) rfl)
    simpa only [k4Seg, hmod, ↓reduceIte] using h
  have hp2 := walk_seq_eval
    (A := sFx (.assign (.variable `segment) (.binary .add (.binary .mul (.ident `peer_node_id) k4LocalWorldExpr) (.ident `local_rank))))
    (f := fPeer) (g := fElse)
    (by simp [sFx, stmtFx, stepFx, Expr.stepReads, Expr.evalReads, k4LocalWorldExpr]) (by rfl)
    (k4_step_var_nat_of_eval (by have := @k4Seg_lt r pid; omega) hp2_ev (by dsimp only [fPeer, fElse, k4ElseNames]; fin_cases r <;> fin_cases pid <;> rfl'))
  have hc3 := walk_cond_eval (f := fElse) (v := .boolean Bool.true)
    (g := (Expr.eval · (.binary .ne (.ident `peer_node_id) (.ident `node_id))))
    (G := (Expr.evalReads · (.binary .ne (.ident `peer_node_id) (.ident `node_id))))
    (by dsimp only [fElse]; fin_cases r <;> fin_cases pid <;> first | exact absurd hrel (by decide) | rfl') (by simp [Expr.evalReads])
  have hc4 := walk_cond_eval (f := fElse) (v := .boolean Bool.false)
    (g := (Expr.eval · (.binary .eq (.ident `tx) (.integer 0))))
    (G := (Expr.evalReads · (.binary .eq (.ident `tx) (.integer 0))))
    (by dsimp only [fElse]; fin_cases t <;> first | exact absurd rfl ht | rfl') (by simp [Expr.evalReads])
  have hl := walk_leaf_eval (chk := Nested.checkWith Cursor.resolveCutWithPutBlock wctx k4SigRegion p tail) (r := tail) (f := fElse)
  have hrun : (Nested.walkWithPutBlock wctx k4SigRegion p).run (p.frame σ) = .ok (fElse, tail) := by
    rw [hW, (hpre _).2.2, (hc1 _).2.2, (hp1 _).2.2, (hp2 _).2.2, (hc3 _).2.2, (hc4 _).2.2, hl.2.2]; unfold Nested.checkWith
    change (fun _ => (fElse, tail)) <$> ((fun _ => ()) <$> (Nested.resume p tail).cutAfterWithPutBlock wctx k4SigRegion fElse) = _
    rw [hcut]; rfl
  refine ⟨?_, ?_, ?_, ?_⟩
  · show (Nested.walkWithPutBlock wctx k4SigRegion p).reads (p.frame σ) = ∅; rw [hW, (hpre _).1, (hc1 _).1, (hp1 _).1, (hp2 _).1, (hc3 _).1, (hc4 _).1, hl.1]
  · show (Nested.walkWithPutBlock wctx k4SigRegion p).writes (p.frame σ) = ∅; rw [hW, (hpre _).2.1, (hc1 _).2.1, (hp1 _).2.1, (hp2 _).2.1, (hc3 _).2.1, (hc4 _).2.1, hl.2.1]
  · show (Prod.fst <$> (Nested.walkWithPutBlock wctx k4SigRegion p).run (p.frame σ)).toOption.map (·.memory) = some σ; rw [hrun]; rfl
  · show ((Nested.walkWithPutBlock wctx k4SigRegion p).run (p.frame σ) >>= fun fr =>
      (Nested.resume p fr.2).cutAfterWithPutBlock wctx k4SigRegion fr.1).toOption.getD .finish = _
    rw [hrun]; dsimp only [Bind.bind, Except.bind]; rw [hcut]; rfl

/-! ## 4. Structural `SoundLaunch` Fields (`localNext`, `footprints`, `pidLength`, `groups`) -/

private theorem k4RawLaunch_program_of (p : Program)
    (hargs : ∀ r pid t : Fin 4, k4ArgsOf? p r.val pid.val t.val = .ok (k4Args r.val pid.val t.val))
    (w : CellWrites) (r pid t : Fin 4) :
    (k4RawLaunchOf p w).program (k4Thread r.val pid.val t.val) =
      Nested.programWithPutBlock (k4Args r.val pid.val t.val).worker k4SigRegion := by
  have hth : k4ThreadsOf p (k4Thread r.val pid.val t.val) = some (k4Args r.val pid.val t.val) := by
    simp [k4ThreadsOf, k4Thread, r.isLt, pid.isLt, t.isLt, hargs r pid t, Except.toOption]
  simp only [k4RawLaunchOf, Nested.threadLaunchWithPutBlock, Nested.threadLaunchWith, hth,
    k4Args_threadAgent r.val pid.val t, ↓reduceIte]
  rfl

private theorem k4ThreadsOf_some_eq {p : Program}
    (hargs : ∀ r pid t : Fin 4, k4ArgsOf? p r.val pid.val t.val = .ok (k4Args r.val pid.val t.val))
    {a : Agent} {arg : ScaleArgs} :
    k4ThreadsOf p a = some arg ↔
      ∃ r pid t : Fin 4, a = k4Thread r.val pid.val t.val ∧ arg = k4Args r.val pid.val t.val := by
  constructor
  · intro h
    cases a with
    | thread c g t =>
      cases g with
      | zero =>
        cases c with | mk r pids =>
          cases pids with
          | nil => simp [k4ThreadsOf] at h
          | cons pid rest =>
            cases rest with
            | nil =>
              simp only [k4ThreadsOf] at h
              by_cases hb : r < 4 ∧ pid < 4 ∧ t < 4
              · rw [if_pos hb] at h
                rcases hb with ⟨hr, hp, ht⟩
                have ha := hargs ⟨r, hr⟩ ⟨pid, hp⟩ ⟨t, ht⟩
                simp only [ha, Except.toOption, Option.some.injEq] at h
                exact ⟨⟨r, hr⟩, ⟨pid, hp⟩, ⟨t, ht⟩, rfl, h.symm⟩
              · rw [if_neg hb] at h; cases h
            | cons _ _ => simp [k4ThreadsOf] at h
      | succ _ => simp [k4ThreadsOf] at h
    | _ => simp [k4ThreadsOf] at h
  · rintro ⟨r, pid, t, rfl, rfl⟩
    simp [k4ThreadsOf, k4Thread, r.isLt, pid.isLt, t.isLt, hargs r pid t, Except.toOption]

private theorem sameLocal_symm {a : Agent} {σ₁ σ₂ : DistState}
    (h : DistState.SameLocal a σ₁ σ₂) : DistState.SameLocal a σ₂ σ₁ := by
  unfold DistState.SameLocal at h ⊢
  have h1 := congrArg (fun b : BlockState => { b with mem := (σ₁.view a).mem }) h
  dsimp only at h1; rw [← h1]

private theorem k4RawLaunch_localNext (p : Program) (w : CellWrites) (a : Agent) :
    ((k4RawLaunchOf p w).program a).NextLocal := by
  intro pc σ τ hag hsl
  simp only [k4RawLaunchOf, Nested.threadLaunchWithPutBlock, Nested.threadLaunchWith] at hag hsl ⊢
  cases hth : k4ThreadsOf p a with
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

private theorem k4LaunchOf_localNext (p : Program) (w : CellWrites) (a : Agent) :
    ((k4LaunchOf p w).program a).NextLocal := by
  intro pc σ τ hag hsl
  simp only [k4LaunchOf, k4ScopeProg] at hag hsl ⊢
  by_cases ho : pc.owner = a
  · simp only [ho, ↓reduceIte] at hag hsl ⊢
    rw [k4RawLaunch_localNext p w a pc.pc σ τ hag hsl]
  · simp only [ho, ↓reduceIte]

private theorem k4LaunchOf_footprints {p : Program}
    (hargs : ∀ r pid t : Fin 4, k4ArgsOf? p r.val pid.val t.val = .ok (k4Args r.val pid.val t.val))
    (w : CellWrites) (a : Agent) (pc : K4PC) :
    (((k4LaunchOf p w).program a).segment pc).FootprintSound := by
  simp only [k4LaunchOf, k4ScopeProg]
  by_cases ho : pc.owner = a
  · simp only [ho, ↓reduceIte]
    apply Nested.threadLaunchWith_footprints_lib Cursor.resolveCutWithPutBlock a pc.pc
    · intro arg _; exact contractsSoundAt_libraryAt arg.worker
    · intro arg cur hth hcur
      obtain ⟨r, pid, t, ha, rfl⟩ := (k4ThreadsOf_some_eq hargs).1 hth
      rw [k4Args_threadAgent r.val pid.val t, ← ha, ← ho]
      exact pc.isScoped cur hcur
  · simp only [ho, ↓reduceIte]; exact noRunSeg_footprintSound a

private theorem k4LaunchOf_pidLength {p : Program}
    (hargs : ∀ r pid t : Fin 4, k4ArgsOf? p r.val pid.val t.val = .ok (k4Args r.val pid.val t.val))
    (w : CellWrites) (a : Agent) (c : Cta)
    (hs : ((k4LaunchOf p w).start a).isSome) (hcta : a.cta? = some c) :
    c.pid.length = (k4LaunchOf p w).gridRank c.rank := by
  have hraw : ((k4RawLaunchOf p w).start a).isSome := by
    simp only [k4LaunchOf] at hs
    cases h : (k4RawLaunchOf p w).start a <;> simp [h] at hs ⊢
  have hth : (k4ThreadsOf p a).isSome := by
    unfold k4RawLaunchOf Nested.threadLaunchWithPutBlock Nested.threadLaunchWith Nested.threadLaunch
      Scale.threadLaunch at hraw
    dsimp only at hraw
    cases hu : Nested.uniformCheck (k4LaunchBodyOf p) <;>
      cases ht : k4ThreadsOf p a <;> simp [hu, ht] at hraw ⊢
  obtain ⟨arg, harg⟩ := Option.isSome_iff_exists.1 hth
  obtain ⟨r, pid, t, rfl, _⟩ := (k4ThreadsOf_some_eq hargs).1 harg
  simp [k4Thread, Agent.cta?] at hcta; subst hcta; rfl

private theorem k4LaunchOf_groups (p : Program) (w : CellWrites)
    (a : Agent) (pc : K4PC) (s : DistState) (h : Emission) (t : List Emission) (k : List (Option MemCell) → K4PC)
    (hn : ((k4LaunchOf p w).program a).next pc s = .emitGroup h t k) :
    CASGroup h t ∧ ∀ x ∈ h :: t, x.actor.within a := by
  simp only [k4LaunchOf, k4ScopeProg] at hn
  split at hn
  · split at hn
    · cases hn
    · split at hn
      · rename_i hcond
        injection hn with hh ht _; subst hh; subst ht
        refine ⟨Or.inl rfl, fun x hx => ?_⟩
        simp only [List.mem_singleton] at hx; subst hx
        rw [hcond.2]; cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf]
      · cases hn
  · cases hn

private theorem k4LaunchOf_start_eq {p : Program} {stScope waitScope waitSem : String} {w : CellWrites}
    (hstart : ∀ r pid t : Fin 4, (k4RawLaunchOf p w).start (k4Thread r.val pid.val t.val) =
      some (.ok (k4InitCur stScope waitScope waitSem r.val pid.val t.val)))
    (r pid t : Fin 4) :
    (k4LaunchOf p w).start (k4Thread r.val pid.val t.val) =
      some (K4PC.mk (k4Thread r.val pid.val t.val)
        (.ok (k4InitCur stScope waitScope waitSem r.val pid.val t.val))
        (fun cur hc => by cases hc; exact k4InitNames_scoped r.val pid.val t.val)) := by
  simp only [k4LaunchOf, hstart r pid t]
  have hs : ∀ cur, (Except.ok (k4InitCur stScope waitScope waitSem r.val pid.val t.val) : Except String Cursor) = Except.ok cur →
      Expr.Scoped (k4Thread r.val pid.val t.val) cur.names := fun cur hc => by
    cases hc; exact k4InitNames_scoped r.val pid.val t.val
  rw [dif_pos hs]

private theorem k4RawLaunchOf_start_none {p : Program}
    (hargs : ∀ r pid t : Fin 4, k4ArgsOf? p r.val pid.val t.val = .ok (k4Args r.val pid.val t.val))
    (w : CellWrites) {a : Agent} (hne : ∀ r pid t : Fin 4, a ≠ k4Thread r.val pid.val t.val) :
    (k4RawLaunchOf p w).start a = none := by
  have hth : k4ThreadsOf p a = none := by
    cases h : k4ThreadsOf p a with
    | none => rfl
    | some arg =>
      obtain ⟨r, pid, t, ha, _⟩ := (k4ThreadsOf_some_eq hargs).1 h
      exact absurd ha (hne r pid t)
  unfold k4RawLaunchOf Nested.threadLaunchWithPutBlock Nested.threadLaunchWith Nested.threadLaunch
    Scale.threadLaunch
  dsimp only; cases Nested.uniformCheck (k4LaunchBodyOf p) <;> simp [hth]

private theorem k4LaunchOf_start_none {p : Program}
    (hargs : ∀ r pid t : Fin 4, k4ArgsOf? p r.val pid.val t.val = .ok (k4Args r.val pid.val t.val))
    (w : CellWrites) {a : Agent} (hne : ∀ r pid t : Fin 4, a ≠ k4Thread r.val pid.val t.val) :
    (k4LaunchOf p w).start a = none := by
  simp [k4LaunchOf, k4RawLaunchOf_start_none hargs w hne]

private theorem k4LaunchOf_step_emit {p : Program}
    (hargs : ∀ r pid t : Fin 4, k4ArgsOf? p r.val pid.val t.val = .ok (k4Args r.val pid.val t.val))
    (w : CellWrites) (r pid t : Fin 4) (cur : Cursor)
    (hsc : ∀ q, Except.ok cur = .ok q → Expr.Scoped (k4Thread r.val pid.val t.val) q.names)
    (em : Emission) (k : List (Option MemCell) → Except String Cursor) (σ : DistState)
    (hact : em.actor = k4Thread r.val pid.val t.val)
    (hstep :
      let ctx := (k4Args r.val pid.val t.val).worker
      ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok cur)).reads σ = ∅ ∧
      ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok cur)).writes σ = ∅ ∧
      ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok cur)).run σ = some σ ∧
      (Nested.programWithPutBlock ctx k4SigRegion).next (.ok cur) σ = .emitGroup em [] k) :
    let a := k4Thread r.val pid.val t.val
    let pc : K4PC := K4PC.mk a (.ok cur) hsc
    (((k4LaunchOf p w).program a).segment pc).agent = a ∧
    (((k4LaunchOf p w).program a).segment pc).reads σ = ∅ ∧
    (((k4LaunchOf p w).program a).segment pc).writes σ = ∅ ∧
    (((k4LaunchOf p w).program a).segment pc).run σ = some σ ∧
    ((k4LaunchOf p w).program a).next pc σ = .emitGroup em [] (fun vs =>
      if hs : ∀ q, k vs = .ok q → Expr.Scoped a q.names then K4PC.mk a (k vs) hs
      else K4PC.mk a (.error "unscoped") (fun _ h' => by cases h')) := by
  intro a pc
  have hprog := k4RawLaunch_program_of p hargs w r pid t
  have hag : (((Nested.programWithPutBlock (k4Args r.val pid.val t.val).worker k4SigRegion).segment (.ok cur))).agent = a := by
    show (k4Args r.val pid.val t.val).worker.agent = a
    rw [ScaleArgs.worker_agent]; exact k4Args_threadAgent r.val pid.val t
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · simp only [k4LaunchOf, k4ScopeProg, pc, ↓reduceIte]; rw [hprog]; exact hag
  · simp only [k4LaunchOf, k4ScopeProg, pc, ↓reduceIte]; rw [hprog]; exact hstep.1
  · simp only [k4LaunchOf, k4ScopeProg, pc, ↓reduceIte]; rw [hprog]; exact hstep.2.1
  · simp only [k4LaunchOf, k4ScopeProg, pc, ↓reduceIte]; rw [hprog]; exact hstep.2.2.1
  · simp only [k4LaunchOf, k4ScopeProg, pc, ↓reduceIte]; rw [hprog, hstep.2.2.2]; dsimp only; rw [hact]; simp [a]

private theorem k4LaunchOf_step_finish {p : Program}
    (hargs : ∀ r pid t : Fin 4, k4ArgsOf? p r.val pid.val t.val = .ok (k4Args r.val pid.val t.val))
    (w : CellWrites) (r pid t : Fin 4) (cur : Cursor)
    (hsc : ∀ q, Except.ok cur = .ok q → Expr.Scoped (k4Thread r.val pid.val t.val) q.names)
    (σ : DistState)
    (hstep :
      let ctx := (k4Args r.val pid.val t.val).worker
      ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok cur)).reads σ = ∅ ∧
      ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok cur)).writes σ = ∅ ∧
      ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok cur)).run σ = some σ ∧
      (Nested.programWithPutBlock ctx k4SigRegion).next (.ok cur) σ = .finish) :
    let a := k4Thread r.val pid.val t.val
    let pc : K4PC := K4PC.mk a (.ok cur) hsc
    (((k4LaunchOf p w).program a).segment pc).agent = a ∧
    (((k4LaunchOf p w).program a).segment pc).reads σ = ∅ ∧
    (((k4LaunchOf p w).program a).segment pc).writes σ = ∅ ∧
    (((k4LaunchOf p w).program a).segment pc).run σ = some σ ∧
    ((k4LaunchOf p w).program a).next pc σ = .finish := by
  intro a pc
  have hprog := k4RawLaunch_program_of p hargs w r pid t
  have hag : (((Nested.programWithPutBlock (k4Args r.val pid.val t.val).worker k4SigRegion).segment (.ok cur))).agent = a := by
    show (k4Args r.val pid.val t.val).worker.agent = a
    rw [ScaleArgs.worker_agent]; exact k4Args_threadAgent r.val pid.val t
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · simp only [k4LaunchOf, k4ScopeProg, pc, ↓reduceIte]; rw [hprog]; exact hag
  · simp only [k4LaunchOf, k4ScopeProg, pc, ↓reduceIte]; rw [hprog]; exact hstep.1
  · simp only [k4LaunchOf, k4ScopeProg, pc, ↓reduceIte]; rw [hprog]; exact hstep.2.1
  · simp only [k4LaunchOf, k4ScopeProg, pc, ↓reduceIte]; rw [hprog]; exact hstep.2.2.1
  · simp only [k4LaunchOf, k4ScopeProg, pc, ↓reduceIte]; rw [hprog, hstep.2.2.2]


/-! ## 5. Expected Per-Thread Event Streams and Global Reachability Invariant (`K4StateInv`) -/

private theorem k4_isRelay_symm {a b : Fin 4} :
    k4IsRelay a.val b.val = k4IsRelay b.val a.val := by
  fin_cases a <;> fin_cases b <;> rfl

private theorem k4_relay_hop1_is_direct {r pid : Fin 4} (hrel : k4IsRelay r.val pid.val = Bool.true) :
    r ≠ k4SegFin r pid ∧ k4IsRelay (k4SegFin r pid).val r.val = Bool.false ∧
    k4SegFin r pid ≠ r := by
  fin_cases r <;> fin_cases pid <;> simp_all [k4IsRelay, k4SegFin, k4Seg]

private theorem k4_relay_peer_seg_props {r pid : Fin 4} (hrel : k4IsRelay r.val pid.val = Bool.true) :
    k4IsRelay (k4Peer r.val pid.val) (k4Seg r.val pid.val) = Bool.true ∧
    k4Peer r.val pid.val ≠ k4Seg r.val pid.val ∧
    k4Peer r.val pid.val ≠ r.val ∧
    k4Seg r.val pid.val ≠ r.val ∧
    pid ≠ r := by
  fin_cases r <;> fin_cases pid <;> simp_all [k4IsRelay, k4Peer, k4Seg]

private theorem k4_relay_unique {r1 p1 r2 p2 : Fin 4}
    (h1 : k4IsRelay r1.val p1.val = Bool.true) (h2 : k4IsRelay r2.val p2.val = Bool.true)
    (hp : k4Peer r1.val p1.val = k4Peer r2.val p2.val)
    (hs : k4Seg r1.val p1.val = k4Seg r2.val p2.val) :
    r1 = r2 ∧ p1 = p2 := by
  fin_cases r1 <;> fin_cases p1 <;> fin_cases r2 <;> fin_cases p2 <;>
    simp_all [k4IsRelay, k4Peer, k4Seg]

private theorem k4_relay_exists_for {dst src : Fin 4} (hrel : k4IsRelay dst.val src.val = Bool.true) :
    ∃ r pid : Fin 4, k4IsRelay r.val pid.val = Bool.true ∧
      k4Peer r.val pid.val = dst.val ∧ k4Seg r.val pid.val = src.val := by
  fin_cases dst <;> fin_cases src <;> simp_all [k4IsRelay]
  · exact ⟨1, 2, by decide, by decide, by decide⟩
  · exact ⟨0, 3, by decide, by decide, by decide⟩
  · exact ⟨3, 0, by decide, by decide, by decide⟩
  · exact ⟨2, 1, by decide, by decide, by decide⟩

/-- Host precondition for T03 K4: `(WORLD_SIZE,)` `symm_flag` is zero-initialized on every rank. -/
def K4FreshFlags (s : DistState) : Prop :=
  ∀ r p : Fin 4, r ≠ p → s.cell (flagAddr r.val p.val) = .of .nat 0

/-- Supported-dtype input precondition on local `symm_buf` slices (`PutCut.toScalar` succeeds). -/
def K4Inputs (s : DistState) : Prop :=
  ∀ r : Fin 4, ∀ k : Fin 16, (PutCut.toScalar (s.cell (bufAddr r.val (r.val * 16 + k.val)))).isSome

/-- S7 AllGather postcondition across all 4 ranks × 4 segments × 16 elements. -/
def K4Result (init s : DistState) : Prop :=
  ∀ dst src : Fin 4, ∀ k : Fin 16,
    s.cell (bufAddr dst.val (src.val * 16 + k.val)) = init.cell (bufAddr src.val (src.val * 16 + k.val))

/-- All 4 × 3 remote signal flags equal `SIGNAL_VALUE = 11`. -/
def K4Flags (s : DistState) : Prop :=
  ∀ dst src : Fin 4, dst ≠ src → s.cell (flagAddr dst.val src.val) = .of .nat 11

/-- The exact deterministic sequence of S4 emissions for thread `(r, pid, t)` in K4,
parameterized by `rv : Fin 4 → MemCell` (the 4 cells read by a Hop-2 relay thread's `put_block`). -/
def k4Events (sm wm : Dist.Mode) (init : DistState) (rv : Fin 4 → MemCell) (r pid t : Fin 4) : List Emission :=
  let a := k4Thread r.val pid.val t.val
  let arr0 : Emission := ⟨a, SyncCut.half ⟨r.val, [pid.val]⟩ 4 0, .noValue⟩
  let wt1 : Emission := ⟨a, SyncCut.half ⟨r.val, [pid.val]⟩ 4 1, .noValue⟩
  let arr2 : Emission := ⟨a, SyncCut.half ⟨r.val, [pid.val]⟩ 4 2, .noValue⟩
  let wt3 : Emission := ⟨a, SyncCut.half ⟨r.val, [pid.val]⟩ 4 3, .noValue⟩
  if pid = r then
    if t = r then [arr0, wt1]
    else [⟨a, .wait (.word (flagAddr r.val t.val)) .eq 11 wm, .noValue⟩, arr0, wt1]
  else if k4IsRelay r.val pid.val = Bool.false then
    let putPair (j : Nat) : List Emission :=
      [⟨a, .access .load (bufAddr r.val (r.val * 16 + (4 * t.val + j))) .plain, .noValue⟩,
       ⟨a, .access .store (bufAddr pid.val (r.val * 16 + (4 * t.val + j))) .plain,
         .store (init.cell (bufAddr r.val (r.val * 16 + (4 * t.val + j))))⟩]
    let base := putPair 0 ++ putPair 1 ++ putPair 2 ++ putPair 3 ++ [arr0, wt1]
    if t.val = 0 then
      base ++ [⟨a, .access .store (flagAddr pid.val r.val) sm, .store (.of .nat 11)⟩]
    else base
  else
    let peer := k4Peer r.val pid.val
    let seg := k4Seg r.val pid.val
    let putPair (j : Fin 4) : List Emission :=
      [⟨a, .access .load (bufAddr r.val (seg * 16 + (4 * t.val + j.val))) .plain, .noValue⟩,
       ⟨a, .access .store (bufAddr peer (seg * 16 + (4 * t.val + j.val))) .plain, .store (rv j)⟩]
    let mid := [arr0, wt1] ++ putPair 0 ++ putPair 1 ++ putPair 2 ++ putPair 3 ++ [arr2, wt3]
    if t.val = 0 then
      [⟨a, .wait (.word (flagAddr r.val seg)) .eq 11 wm, .noValue⟩] ++ mid ++
        [⟨a, .access .store (flagAddr peer seg) sm, .store (.of .nat 11)⟩]
    else mid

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

private theorem k4Events_take_update_rv (sm wm : Dist.Mode) (init : DistState)
    (rv : Fin 4 → MemCell) (r pid t j : Fin 4) (c : MemCell)
    (hrel : k4IsRelay r.val pid.val = Bool.true) :
    (k4Events sm wm init (Function.update rv j c) r pid t).take ((if t.val = 0 then 3 else 2) + 2 * j.val) =
      (k4Events sm wm init rv r pid t).take ((if t.val = 0 then 3 else 2) + 2 * j.val) := by
  have hpr : pid ≠ r := (k4_relay_peer_seg_props hrel).2.2.2.2
  unfold k4Events
  by_cases ht : t.val = 0
  · simp only [hpr, hrel, ht, ↓reduceIte, Bool.true_eq_false]
    fin_cases j <;> simp [List.cons_append, List.nil_append, List.take_succ_cons,
      List.take_zero, Function.update]
  · simp only [hpr, hrel, ht, ↓reduceIte, Bool.true_eq_false]
    fin_cases j <;> simp [List.cons_append, List.nil_append, List.take_succ_cons,
      List.take_zero, Function.update]

private theorem k4Events_take_succ {sm wm : Dist.Mode} {init : DistState} {rv : Fin 4 → MemCell}
    {r pid t : Fin 4} {k : Nat} {em : Emission}
    (hlt : k < (k4Events sm wm init rv r pid t).length)
    (hget : (k4Events sm wm init rv r pid t)[k] = em) :
    (k4Events sm wm init rv r pid t).take k ++ [em] = (k4Events sm wm init rv r pid t).take (k + 1) := by
  rw [List.take_succ_eq_append_getElem hlt, hget]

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
    have hrest : ∀ o' ∈ rest, match o' with
      | .segment _ _ _ => True
      | .issued a em => em.actor = a
      | .delivered .. => False := fun o' ho' => hsh o' (List.mem_cons_of_mem _ ho')
    have ho := hsh o (List.mem_cons_self ..)
    cases o with
    | segment _ _ _ => exact ih hrest
    | delivered _ _ _ => exact False.elim ho
    | issued b em =>
      by_cases hba : b = a
      · subst hba
        have hfm : List.filterMap Occurrence.event? (.issued b em :: rest) =
            (b, em.event) :: List.filterMap Occurrence.event? rest := by
          simp [Occurrence.event?, ho]
        have hae : agentEmissions b (.issued b em :: rest) = em :: agentEmissions b rest := by
          simp [agentEmissions]
        rw [hfm, hae, Trace.arrivals, List.countP_cons, List.countP_cons]
        change Trace.arrivals (rest.filterMap Occurrence.event?) b c + _ = _
        rw [ih hrest]; simp
      · have hfm : List.filterMap Occurrence.event? (.issued b em :: rest) =
            (b, em.event) :: List.filterMap Occurrence.event? rest := by
          simp [Occurrence.event?, ho]
        have hae : agentEmissions a (.issued b em :: rest) = agentEmissions a rest := by
          simp [agentEmissions, hba]
        rw [hfm, hae, Trace.arrivals, List.countP_cons]
        simp only [hba, false_and, decide_false, Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
        exact ih hrest

/-- Exact arrival count of thread `(r, pid, t)` on `c` in `(k4Events sm wm init rv r pid t).take k`. -/
private theorem k4Events_arrivals_bound (sm wm : Dist.Mode) (init : DistState)
    (rv : Fin 4 → MemCell) (r pid t : Fin 4) (c : Counter) (k : Nat) :
    ((k4Events sm wm init rv r pid t).take k).countP
      (fun em => decide (em.event.bump?.map Bump.counter = some c)) =
      if c = k4PhaseObj r.val pid.val then
        if pid = r then (if (if t = r then 0 else 1) < k then 1 else 0)
        else if k4IsRelay r.val pid.val = Bool.false then (if 8 < k then 1 else 0)
        else
          (if (if t.val = 0 then 1 else 0) < k then 1 else 0) +
          (if (if t.val = 0 then 11 else 10) < k then 1 else 0)
      else 0 := by
  by_cases hc : c = k4PhaseObj r.val pid.val
  · subst hc
    have htakeAll : ∀ {α : Type} (l : List α), l.length ≤ k → l.take k = l := fun l hl => List.take_of_length_le hl
    unfold k4Events
    by_cases h1 : pid = r
    · by_cases h2 : t = r
      · simp only [h1, h2, ↓reduceIte]
        rcases (show k = 0 ∨ k = 1 ∨ 2 ≤ k by omega) with rfl | rfl | hge
        · simp [List.take_zero]
        · simp [List.take_succ_cons, List.take_zero, SyncCut.half, k4PhaseObj, Event.bump?]
        · rw [htakeAll _ (by simp; omega)]
          simp [SyncCut.half, k4PhaseObj, Event.bump?, show 0 < k by omega]
      · simp only [h1, h2, ↓reduceIte]
        rcases (show k = 0 ∨ k = 1 ∨ k = 2 ∨ 3 ≤ k by omega) with rfl | rfl | rfl | hge
        · simp [List.take_zero]
        · simp [List.take_succ_cons, List.take_zero, SyncCut.half, k4PhaseObj, Event.bump?]
        · simp [List.take_succ_cons, List.take_zero, SyncCut.half, k4PhaseObj, Event.bump?]
        · rw [htakeAll _ (by simp; omega)]
          simp [SyncCut.half, k4PhaseObj, Event.bump?, show 1 < k by omega]
    · by_cases hrel : k4IsRelay r.val pid.val = Bool.false
      · by_cases h3 : t.val = 0
        · simp only [h1, hrel, h3, ↓reduceIte]
          rcases (show k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4 ∨ k = 5 ∨ k = 6 ∨ k = 7 ∨ k = 8 ∨ k = 9 ∨ k = 10 ∨ 11 ≤ k by omega) with
            rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
          all_goals try (simp [List.cons_append, List.nil_append, List.take_zero, List.take_succ_cons, SyncCut.half, k4PhaseObj, Event.bump?]; done)
          rw [htakeAll _ (by simp; omega)]
          simp [List.cons_append, List.nil_append, SyncCut.half, k4PhaseObj, Event.bump?, show 8 < k by omega]
        · simp only [h1, hrel, h3, ↓reduceIte]
          rcases (show k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4 ∨ k = 5 ∨ k = 6 ∨ k = 7 ∨ k = 8 ∨ k = 9 ∨ 10 ≤ k by omega) with
            rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
          all_goals try (simp [List.cons_append, List.nil_append, List.take_zero, List.take_succ_cons, SyncCut.half, k4PhaseObj, Event.bump?]; done)
          rw [htakeAll _ (by simp; omega)]
          simp [List.cons_append, List.nil_append, SyncCut.half, k4PhaseObj, Event.bump?, show 8 < k by omega]
      · by_cases h3 : t.val = 0
        · simp only [h1, hrel, h3, ↓reduceIte]
          rcases (show k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4 ∨ k = 5 ∨ k = 6 ∨ k = 7 ∨ k = 8 ∨ k = 9 ∨ k = 10 ∨ k = 11 ∨ k = 12 ∨ k = 13 ∨ 14 ≤ k by omega) with
            rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
          all_goals try (simp [List.cons_append, List.nil_append, List.take_zero, List.take_succ_cons, SyncCut.half, k4PhaseObj, Event.bump?]; done)
          rw [htakeAll _ (by simp; omega)]
          simp [List.cons_append, List.nil_append, SyncCut.half, k4PhaseObj, Event.bump?, show 1 < k by omega, show 11 < k by omega]
        · simp only [h1, hrel, h3, ↓reduceIte]
          rcases (show k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4 ∨ k = 5 ∨ k = 6 ∨ k = 7 ∨ k = 8 ∨ k = 9 ∨ k = 10 ∨ k = 11 ∨ 12 ≤ k by omega) with
            rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
          all_goals try (simp [List.cons_append, List.nil_append, List.take_zero, List.take_succ_cons, SyncCut.half, k4PhaseObj, Event.bump?]; done)
          rw [htakeAll _ (by simp; omega)]
          simp [List.cons_append, List.nil_append, SyncCut.half, k4PhaseObj, Event.bump?, show 0 < k by omega, show 10 < k by omega]
  · simp only [hc, ↓reduceIte]
    rw [List.countP_eq_zero]
    intro em hmem
    have hmem' := List.mem_of_mem_take hmem
    unfold k4Events at hmem'
    simp only [k4PhaseObj] at hc
    split_ifs at hmem' <;>
      (simp only [List.cons_append, List.nil_append, List.mem_cons,
        List.not_mem_nil, or_false] at hmem';
       rcases hmem' with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
       simp [SyncCut.half, Event.bump?, Ne.symm hc])

private theorem k4_counter_value_of_shape {sm wm : Dist.Mode} {init : DistState} {h : History}
    (hsh : ∀ o ∈ h, match o with
      | .segment a rd wr => rd = ∅ ∧ wr = ∅ ∧ ∃ r pid t : Fin 4, a = k4Thread r.val pid.val t.val
      | .issued a em => em.actor = a ∧ ∃ r pid t : Fin 4, a = k4Thread r.val pid.val t.val
      | .delivered .. => False)
    (hth : ∀ r pid t : Fin 4, ∃ (k : Nat) (rv : Fin 4 → MemCell),
      agentEmissions (k4Thread r.val pid.val t.val) h = (k4Events sm wm init rv r pid t).take k)
    (n : Nat) (r pid : Fin 4) :
    let tr := (h.take n).filterMap Occurrence.event?
    let c := k4PhaseObj r.val pid.val
    Counter.value (fun _ => 0) tr c =
      Trace.arrivals tr (k4Thread r.val pid.val 0) c +
      Trace.arrivals tr (k4Thread r.val pid.val 1) c +
      Trace.arrivals tr (k4Thread r.val pid.val 2) c +
      Trace.arrivals tr (k4Thread r.val pid.val 3) c := by
  intro tr c
  have hstep : ∀ (hs : History),
      (∀ o ∈ hs, match o with
        | .segment _ _ _ => True
        | .issued a em => em.actor = a ∧
            (∀ b, em.event.bump? = some b → b.counter = c →
              b.op = .add ∧ b.amount = 1 ∧ ∃ t : Fin 4, a = k4Thread r.val pid.val t.val)
        | .delivered .. => False) →
      Counter.value (fun _ => 0) (hs.filterMap Occurrence.event?) c =
        Trace.arrivals (hs.filterMap Occurrence.event?) (k4Thread r.val pid.val 0) c +
        Trace.arrivals (hs.filterMap Occurrence.event?) (k4Thread r.val pid.val 1) c +
        Trace.arrivals (hs.filterMap Occurrence.event?) (k4Thread r.val pid.val 2) c +
        Trace.arrivals (hs.filterMap Occurrence.event?) (k4Thread r.val pid.val 3) c := by
    intro hs hhs
    suffices ∀ initV : Nat,
        (hs.filterMap Occurrence.event?).foldl
          (fun v x => match x.2.bump? with
            | some b => if b.counter = c then b.op.apply v b.amount else v
            | none => v) initV =
        initV +
          Trace.arrivals (hs.filterMap Occurrence.event?) (k4Thread r.val pid.val 0) c +
          Trace.arrivals (hs.filterMap Occurrence.event?) (k4Thread r.val pid.val 1) c +
          Trace.arrivals (hs.filterMap Occurrence.event?) (k4Thread r.val pid.val 2) c +
          Trace.arrivals (hs.filterMap Occurrence.event?) (k4Thread r.val pid.val 3) c by
      simpa [Counter.value] using this 0
    induction hs with
    | nil => intro initV; simp [Trace.arrivals]
    | cons o rest ih =>
      intro initV
      have hrest := fun x hx => hhs x (List.mem_cons_of_mem _ hx)
      have ho := hhs o (List.mem_cons_self ..)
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
        rw [hfm, List.foldl_cons, har, har, har, har]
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
            fin_cases t <;> (simp [k4Thread_eq_iff]; omega)
          · simp only [hbc, ↓reduceIte, Option.map_some, Option.some.injEq, and_false,
              decide_false, Bool.false_eq_true, Nat.add_zero]
            exact ih hrest initV
  apply hstep (h.take n)
  intro o ho
  have ho' := List.mem_of_mem_take ho
  have hshO := hsh o ho'
  cases o with
  | segment _ _ _ => exact True.intro
  | delivered _ _ _ => exact False.elim hshO
  | issued a em =>
    rcases hshO with ⟨hact, r', pid', t', rfl⟩
    refine ⟨hact, fun b hb hbc => ?_⟩
    obtain ⟨k, rv, hem⟩ := hth r' pid' t'
    have hmem : em ∈ agentEmissions (k4Thread r'.val pid'.val t'.val) h := by
      simp only [agentEmissions, List.mem_filterMap]; exact ⟨_, ho', by simp⟩
    rw [hem] at hmem
    have hmem' := List.mem_of_mem_take hmem
    unfold k4Events at hmem'
    have hphaseEq : k4PhaseObj r'.val pid'.val = c → r' = r ∧ pid' = pid := by
      intro hpeq
      simp only [k4PhaseObj, c, SyncCut.phaseObject, Counter.phase.injEq, Cta.mk.injEq, List.cons.injEq, and_true] at hpeq
      exact ⟨Fin.ext hpeq.1, Fin.ext hpeq.2⟩
    split_ifs at hmem' <;>
      (simp only [List.cons_append, List.nil_append, List.mem_cons,
        List.not_mem_nil, or_false] at hmem';
       rcases hmem' with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl)
    all_goals try (simp only [SyncCut.half, ↓reduceIte, Event.bump?, Option.some.injEq, reduceCtorEq] at hb; done)
    all_goals (simp only [SyncCut.half, ↓reduceIte, Event.bump?, Option.some.injEq] at hb; subst hb; obtain ⟨rfl, rfl⟩ := hphaseEq hbc; exact ⟨rfl, rfl, t', rfl⟩)

private def isReadyCur (a : Agent) (c : Cursor) (cur : Option (Dist.Cursor K4PC)) : Prop :=
  ∃ hs, cur = some (.ready (K4PC.mk a (.ok c) hs))

private def isReadyErr (a : Agent) (cur : Option (Dist.Cursor K4PC)) : Prop :=
  ∃ e hs, cur = some (.ready (K4PC.mk a (.error e) hs))

private def isWaitingConst (a : Agent) (em : Emission) (nextCur : Cursor)
    (cur : Option (Dist.Cursor K4PC)) : Prop :=
  ∃ kf, cur = some (.waiting em [] kf) ∧ ∀ vs, ∃ hs, kf vs = K4PC.mk a (.ok nextCur) hs

private def isWaitingSendLoad (a : Agent) (stScope : String) (r pid t : Fin 4) (j : Fin 4)
    (cur : Option (Dist.Cursor K4PC)) : Prop :=
  ∃ kf, cur = some (.waiting
      ⟨a, .access .load (bufAddr r.val (r.val * 16 + (4 * t.val + j.val))) .plain, .noValue⟩ [] kf) ∧
    ∀ c : MemCell,
      match PutCut.toScalar c with
      | some v => ∃ hs, kf [some c] =
          K4PC.mk a (.ok (k4SendPutCur stScope r.val pid.val t.val (2 * j.val + 1) (some v))) hs
      | none => ∃ e hs, kf [some c] = K4PC.mk a (.error e) hs

private def isWaitingRelayLoad (a : Agent) (stScope : String) (r pid t : Fin 4) (j : Fin 4)
    (cur : Option (Dist.Cursor K4PC)) : Prop :=
  ∃ kf, cur = some (.waiting
      ⟨a, .access .load (bufAddr r.val (k4Seg r.val pid.val * 16 + (4 * t.val + j.val))) .plain, .noValue⟩ [] kf) ∧
    ∀ c : MemCell,
      match PutCut.toScalar c with
      | some v => ∃ hs, kf [some c] =
          K4PC.mk a (.ok (k4RelayPutCur stScope r.val pid.val t.val (2 * j.val + 1) (some v))) hs
      | none => ∃ e hs, kf [some c] = K4PC.mk a (.error e) hs

/-- Exact cursor-position invariant for thread `(r, pid, t)` after `k` emitted events. -/
def K4ThreadCursor (stScope waitScope waitSem : String) (sm wm : Dist.Mode) (init : DistState)
    (rv : Fin 4 → MemCell) (r pid t : Fin 4) (k : Nat) (cur : Option (Dist.Cursor K4PC)) : Prop :=
  let a := k4Thread r.val pid.val t.val
  let arr0 : Emission := ⟨a, SyncCut.half ⟨r.val, [pid.val]⟩ 4 0, .noValue⟩
  let wt1 : Emission := ⟨a, SyncCut.half ⟨r.val, [pid.val]⟩ 4 1, .noValue⟩
  let arr2 : Emission := ⟨a, SyncCut.half ⟨r.val, [pid.val]⟩ 4 2, .noValue⟩
  let wt3 : Emission := ⟨a, SyncCut.half ⟨r.val, [pid.val]⟩ 4 3, .noValue⟩
  if pid = r then
    if t = r then
      match k with
      | 0 => isReadyCur a (k4InitCur stScope waitScope waitSem r.val r.val r.val) cur ∨
             isWaitingConst a arr0 (k4WaitSyncWaitCur r.val r.val r.val) cur
      | 1 => isReadyCur a (k4WaitSyncWaitCur r.val r.val r.val) cur ∨
             isWaitingConst a wt1 (k4WaitDoneCur r.val r.val r.val) cur
      | 2 => isReadyCur a (k4WaitDoneCur r.val r.val r.val) cur ∨ cur = none
      | _ => False
    else
      match k with
      | 0 => isReadyCur a (k4InitCur stScope waitScope waitSem r.val r.val t.val) cur ∨
             isWaitingConst a ⟨a, .wait (.word (flagAddr r.val t.val)) .eq 11 wm, .noValue⟩
               (k4WaitSyncArrCur r.val r.val t.val) cur
      | 1 => isReadyCur a (k4WaitSyncArrCur r.val r.val t.val) cur ∨
             isWaitingConst a arr0 (k4WaitSyncWaitCur r.val r.val t.val) cur
      | 2 => isReadyCur a (k4WaitSyncWaitCur r.val r.val t.val) cur ∨
             isWaitingConst a wt1 (k4WaitDoneCur r.val r.val t.val) cur
      | 3 => isReadyCur a (k4WaitDoneCur r.val r.val t.val) cur ∨ cur = none
      | _ => False
  else if k4IsRelay r.val pid.val = Bool.false then
    let storeCase (j : Fin 4) (nextC : Cursor) : Prop :=
      let cell := init.cell (bufAddr r.val (r.val * 16 + (4 * t.val + j.val)))
      (∃ v, PutCut.toScalar cell = some v ∧
        (isReadyCur a (k4SendPutCur stScope r.val pid.val t.val (2 * j.val + 1) (some v)) cur ∨
         isWaitingConst a
           ⟨a, .access .store (bufAddr pid.val (r.val * 16 + (4 * t.val + j.val))) .plain, .store cell⟩
           nextC cur)) ∨
      (PutCut.toScalar cell = none ∧ isReadyErr a cur)
    match k with
    | 0 => isReadyCur a (k4InitCur stScope waitScope waitSem r.val pid.val t.val) cur ∨
           isWaitingSendLoad a stScope r pid t 0 cur
    | 1 => storeCase 0 (k4SendPutCur stScope r.val pid.val t.val 2 none)
    | 2 => isReadyCur a (k4SendPutCur stScope r.val pid.val t.val 2 none) cur ∨
           isWaitingSendLoad a stScope r pid t 1 cur
    | 3 => storeCase 1 (k4SendPutCur stScope r.val pid.val t.val 4 none)
    | 4 => isReadyCur a (k4SendPutCur stScope r.val pid.val t.val 4 none) cur ∨
           isWaitingSendLoad a stScope r pid t 2 cur
    | 5 => storeCase 2 (k4SendPutCur stScope r.val pid.val t.val 6 none)
    | 6 => isReadyCur a (k4SendPutCur stScope r.val pid.val t.val 6 none) cur ∨
           isWaitingSendLoad a stScope r pid t 3 cur
    | 7 => storeCase 3 (k4SendSyncArrCur stScope r.val pid.val t.val)
    | 8 => isReadyCur a (k4SendSyncArrCur stScope r.val pid.val t.val) cur ∨
           isWaitingConst a arr0 (k4SendSyncWaitCur stScope r.val pid.val t.val) cur
    | 9 => isReadyCur a (k4SendSyncWaitCur stScope r.val pid.val t.val) cur ∨
           isWaitingConst a wt1 (k4SendAfterSyncCur stScope r.val pid.val t.val) cur
    | 10 =>
      if t.val = 0 then
        isReadyCur a (k4SendAfterSyncCur stScope r.val pid.val 0) cur ∨
        isWaitingConst a ⟨a, .access .store (flagAddr pid.val r.val) sm, .store (.of .nat 11)⟩
          (k4SendDoneCur r.val pid.val 0) cur
      else
        isReadyCur a (k4SendAfterSyncCur stScope r.val pid.val t.val) cur ∨ cur = none
    | 11 =>
      if t.val = 0 then
        isReadyCur a (k4SendDoneCur r.val pid.val 0) cur ∨ cur = none
      else False
    | _ => False
  else
    let peer := k4Peer r.val pid.val
    let seg := k4Seg r.val pid.val
    let storeCase (j : Fin 4) (nextC : Cursor) : Prop :=
      let cell := rv j
      (∃ v, PutCut.toScalar cell = some v ∧
        (isReadyCur a (k4RelayPutCur stScope r.val pid.val t.val (2 * j.val + 1) (some v)) cur ∨
         isWaitingConst a
           ⟨a, .access .store (bufAddr peer (seg * 16 + (4 * t.val + j.val))) .plain, .store cell⟩
           nextC cur)) ∨
      (PutCut.toScalar cell = none ∧ isReadyErr a cur)
    if t.val = 0 then
      match k with
      | 0 => isReadyCur a (k4InitCur stScope waitScope waitSem r.val pid.val 0) cur ∨
             isWaitingConst a ⟨a, .wait (.word (flagAddr r.val seg)) .eq 11 wm, .noValue⟩
               (k4RelaySync1ArrCur stScope r.val pid.val 0) cur
      | 1 => isReadyCur a (k4RelaySync1ArrCur stScope r.val pid.val 0) cur ∨
             isWaitingConst a arr0 (k4RelaySync1WaitCur stScope r.val pid.val 0) cur
      | 2 => isReadyCur a (k4RelaySync1WaitCur stScope r.val pid.val 0) cur ∨
             isWaitingConst a wt1 (k4RelayAfterSync1Cur stScope r.val pid.val 0) cur
      | 3 => isReadyCur a (k4RelayAfterSync1Cur stScope r.val pid.val 0) cur ∨
             isWaitingRelayLoad a stScope r pid t 0 cur
      | 4 => storeCase 0 (k4RelayPutCur stScope r.val pid.val 0 2 none)
      | 5 => isReadyCur a (k4RelayPutCur stScope r.val pid.val 0 2 none) cur ∨
             isWaitingRelayLoad a stScope r pid t 1 cur
      | 6 => storeCase 1 (k4RelayPutCur stScope r.val pid.val 0 4 none)
      | 7 => isReadyCur a (k4RelayPutCur stScope r.val pid.val 0 4 none) cur ∨
             isWaitingRelayLoad a stScope r pid t 2 cur
      | 8 => storeCase 2 (k4RelayPutCur stScope r.val pid.val 0 6 none)
      | 9 => isReadyCur a (k4RelayPutCur stScope r.val pid.val 0 6 none) cur ∨
             isWaitingRelayLoad a stScope r pid t 3 cur
      | 10 => storeCase 3 (k4RelaySync2ArrCur stScope r.val pid.val 0)
      | 11 => isReadyCur a (k4RelaySync2ArrCur stScope r.val pid.val 0) cur ∨
              isWaitingConst a arr2 (k4RelaySync2WaitCur stScope r.val pid.val 0) cur
      | 12 => isReadyCur a (k4RelaySync2WaitCur stScope r.val pid.val 0) cur ∨
              isWaitingConst a wt3 (k4RelayAfterSync2Cur stScope r.val pid.val 0) cur
      | 13 => isReadyCur a (k4RelayAfterSync2Cur stScope r.val pid.val 0) cur ∨
              isWaitingConst a ⟨a, .access .store (flagAddr peer seg) sm, .store (.of .nat 11)⟩
                (k4RelayDoneCur r.val pid.val 0) cur
      | 14 => isReadyCur a (k4RelayDoneCur r.val pid.val 0) cur ∨ cur = none
      | _ => False
    else
      match k with
      | 0 => isReadyCur a (k4InitCur stScope waitScope waitSem r.val pid.val t.val) cur ∨
             isWaitingConst a arr0 (k4RelaySync1WaitCur stScope r.val pid.val t.val) cur
      | 1 => isReadyCur a (k4RelaySync1WaitCur stScope r.val pid.val t.val) cur ∨
             isWaitingConst a wt1 (k4RelayAfterSync1Cur stScope r.val pid.val t.val) cur
      | 2 => isReadyCur a (k4RelayAfterSync1Cur stScope r.val pid.val t.val) cur ∨
             isWaitingRelayLoad a stScope r pid t 0 cur
      | 3 => storeCase 0 (k4RelayPutCur stScope r.val pid.val t.val 2 none)
      | 4 => isReadyCur a (k4RelayPutCur stScope r.val pid.val t.val 2 none) cur ∨
             isWaitingRelayLoad a stScope r pid t 1 cur
      | 5 => storeCase 1 (k4RelayPutCur stScope r.val pid.val t.val 4 none)
      | 6 => isReadyCur a (k4RelayPutCur stScope r.val pid.val t.val 4 none) cur ∨
             isWaitingRelayLoad a stScope r pid t 2 cur
      | 7 => storeCase 2 (k4RelayPutCur stScope r.val pid.val t.val 6 none)
      | 8 => isReadyCur a (k4RelayPutCur stScope r.val pid.val t.val 6 none) cur ∨
             isWaitingRelayLoad a stScope r pid t 3 cur
      | 9 => storeCase 3 (k4RelaySync2ArrCur stScope r.val pid.val t.val)
      | 10 => isReadyCur a (k4RelaySync2ArrCur stScope r.val pid.val t.val) cur ∨
              isWaitingConst a arr2 (k4RelaySync2WaitCur stScope r.val pid.val t.val) cur
      | 11 => isReadyCur a (k4RelaySync2WaitCur stScope r.val pid.val t.val) cur ∨
              isWaitingConst a wt3 (k4RelayAfterSync2Cur stScope r.val pid.val t.val) cur
      | 12 => isReadyCur a (k4RelayAfterSync2Cur stScope r.val pid.val t.val) cur ∨ cur = none
      | _ => False

/-- Global execution invariant for K4 (parameterized over repaired and mutated ASTs,
and unconditional for `SoundLaunch` while tracking 2-hop relay value propagation under `K4FreshFlags`). -/
structure K4StateInv (stScope waitScope waitSem : String) (sm wm : Dist.Mode)
    (init : DistState) (s : Config K4PC) : Prop where
  noPending : s.pending = []
  nonThreadNone : ∀ a, (∀ r pid t : Fin 4, a ≠ k4Thread r.val pid.val t.val) → s.pc a = none
  threadOk : ∀ r pid t : Fin 4, ∃ (k : Nat) (rv : Fin 4 → MemCell),
    k ≤ (k4Events sm wm init rv r pid t).length ∧
    agentEmissions (k4Thread r.val pid.val t.val) s.history = (k4Events sm wm init rv r pid t).take k ∧
    K4ThreadCursor stScope waitScope waitSem sm wm init rv r pid t k (s.pc (k4Thread r.val pid.val t.val)) ∧
    (K4FreshFlags init → k4IsRelay r.val pid.val = Bool.true →
      ∀ j : Fin 4, (if t.val = 0 then 3 else 2) + 2 * j.val < k →
        rv j = init.cell (bufAddr (k4Seg r.val pid.val) (k4Seg r.val pid.val * 16 + (4 * t.val + j.val))))
  histShape : ∀ o ∈ s.history, match o with
    | .segment a rd wr => rd = ∅ ∧ wr = ∅ ∧ ∃ r pid t : Fin 4, a = k4Thread r.val pid.val t.val
    | .issued a em => em.actor = a ∧ ∃ r pid t : Fin 4, a = k4Thread r.val pid.val t.val
    | .delivered .. => False
  directBarrierDone : ∀ r pid : Fin 4, pid ≠ r → k4IsRelay r.val pid.val = Bool.false →
    (∃ u : Fin 4, 9 < (agentEmissions (k4Thread r.val pid.val u.val) s.history).length) →
    ∀ v : Fin 4, 8 < (agentEmissions (k4Thread r.val pid.val v.val) s.history).length
  relayBarrier1Done : ∀ r pid : Fin 4, k4IsRelay r.val pid.val = Bool.true →
    (∃ u : Fin 4, (if u.val = 0 then 2 else 1) < (agentEmissions (k4Thread r.val pid.val u.val) s.history).length) →
    ∀ v : Fin 4, (if v.val = 0 then 1 else 0) < (agentEmissions (k4Thread r.val pid.val v.val) s.history).length
  relayWaitImpliesHop1 : K4FreshFlags init → ∀ r pid : Fin 4, k4IsRelay r.val pid.val = Bool.true →
    0 < (agentEmissions (k4Thread r.val pid.val 0) s.history).length →
    10 < (agentEmissions (k4Thread (k4Seg r.val pid.val) r.val 0) s.history).length
  memSelf : ∀ r : Fin 4, ∀ off : Fin 16,
    s.mem.cell (bufAddr r.val (r.val * 16 + off.val)) = init.cell (bufAddr r.val (r.val * 16 + off.val))
  memDirect : ∀ src dst : Fin 4, src ≠ dst → k4IsRelay src.val dst.val = Bool.false → ∀ t : Fin 4, ∀ j : Fin 4,
    2 * j.val + 1 < (agentEmissions (k4Thread src.val dst.val t.val) s.history).length →
    s.mem.cell (bufAddr dst.val (src.val * 16 + (4 * t.val + j.val))) =
      init.cell (bufAddr src.val (src.val * 16 + (4 * t.val + j.val)))
  memRelay : K4FreshFlags init → ∀ r pid : Fin 4, k4IsRelay r.val pid.val = Bool.true → ∀ t : Fin 4, ∀ j : Fin 4,
    (if t.val = 0 then 3 else 2) + 2 * j.val + 1 < (agentEmissions (k4Thread r.val pid.val t.val) s.history).length →
    s.mem.cell (bufAddr (k4Peer r.val pid.val) (k4Seg r.val pid.val * 16 + (4 * t.val + j.val))) =
      init.cell (bufAddr (k4Seg r.val pid.val) (k4Seg r.val pid.val * 16 + (4 * t.val + j.val)))
  memFlagDirect : ∀ src dst : Fin 4, src ≠ dst → k4IsRelay src.val dst.val = Bool.false →
    s.mem.cell (flagAddr dst.val src.val) =
      if 10 < (agentEmissions (k4Thread src.val dst.val 0) s.history).length then .of .nat 11
      else init.cell (flagAddr dst.val src.val)
  memFlagRelay : ∀ r pid : Fin 4, k4IsRelay r.val pid.val = Bool.true →
    s.mem.cell (flagAddr (k4Peer r.val pid.val) (k4Seg r.val pid.val)) =
      if 13 < (agentEmissions (k4Thread r.val pid.val 0) s.history).length then .of .nat 11
      else init.cell (flagAddr (k4Peer r.val pid.val) (k4Seg r.val pid.val))

private theorem k4StateInv_initial {p : Program} {stScope waitScope waitSem : String}
    {sm wm : Dist.Mode} (w : CellWrites) (init : DistState)
    (hargs : ∀ r pid t : Fin 4, k4ArgsOf? p r.val pid.val t.val = .ok (k4Args r.val pid.val t.val))
    (hstart : ∀ r pid t : Fin 4, (k4RawLaunchOf p w).start (k4Thread r.val pid.val t.val) =
      some (.ok (k4InitCur stScope waitScope waitSem r.val pid.val t.val))) :
    K4StateInv stScope waitScope waitSem sm wm init ((k4LaunchOf p w).initial init) where
  noPending := rfl
  nonThreadNone a hne := by
    simp [Launch.initial, k4LaunchOf_start_none hargs w hne]
  threadOk r pid t := by
    refine ⟨0, fun _ => .of .nat 0, Nat.zero_le _, rfl, ?_, fun _ _ _ h => by omega⟩
    have hpc : ((k4LaunchOf p w).initial init).pc (k4Thread r.val pid.val t.val) =
        some (.ready (K4PC.mk (k4Thread r.val pid.val t.val)
          (.ok (k4InitCur stScope waitScope waitSem r.val pid.val t.val))
          (fun cur hc => by cases hc; exact k4InitNames_scoped r.val pid.val t.val))) := by
      simp [Launch.initial, k4LaunchOf_start_eq hstart r pid t]
    unfold K4ThreadCursor
    by_cases h1 : pid = r
    · rcases h1.symm with rfl
      by_cases h2 : t = r
      · rcases h2.symm with rfl; simp only [↓reduceIte]; left; exact ⟨_, hpc⟩
      · simp only [↓reduceIte, h2]; left; exact ⟨_, hpc⟩
    · by_cases hrel : k4IsRelay r.val pid.val = Bool.false
      · simp only [h1, hrel, ↓reduceIte]; left; exact ⟨_, hpc⟩
      · by_cases ht : t.val = 0
        · simp only [h1, hrel, ht, ↓reduceIte]; left; exact ⟨_, by simpa [ht] using hpc⟩
        · simp only [h1, hrel, ht, ↓reduceIte]; left; exact ⟨_, hpc⟩
  histShape o ho := by simp [Launch.initial] at ho
  directBarrierDone _ _ _ _ h := by rcases h with ⟨_, hu⟩; simp [Launch.initial, agentEmissions] at hu
  relayBarrier1Done _ _ _ h := by rcases h with ⟨_, hu⟩; simp [Launch.initial, agentEmissions] at hu
  relayWaitImpliesHop1 _ _ _ _ h := by simp [Launch.initial, agentEmissions] at h
  memSelf _ _ := rfl
  memDirect _ _ _ _ _ _ h := by simp [Launch.initial, agentEmissions] at h
  memRelay _ _ _ _ _ _ h := by simp [Launch.initial, agentEmissions] at h
  memFlagDirect _ _ _ _ := by simp [Launch.initial, agentEmissions]
  memFlagRelay _ _ _ := by simp [Launch.initial, agentEmissions]

private theorem k4Scope_const_cont {a : Agent} {nextCur : Cursor}
    (hsc : Expr.Scoped a nextCur.names) :
    ∀ _ : List (Option MemCell), ∃ hs,
      (if hs' : ∀ q, Except.ok nextCur = .ok q → Expr.Scoped a q.names then
        K4PC.mk a (.ok nextCur) hs'
      else K4PC.mk a (.error "unscoped") (fun _ h' => by cases h')) =
      K4PC.mk a (.ok nextCur) hs := fun _ => by
  have hs' : ∀ q, (Except.ok nextCur : Except String Cursor) = Except.ok q → Expr.Scoped a q.names := fun q hq => by
    cases hq; exact hsc
  exact ⟨hs', dif_pos hs'⟩

private theorem k4Scope_sendLoad_cont (stScope : String) (r pid t : Fin 4) (j : Fin 4) :
    let a := k4Thread r.val pid.val t.val
    let k : List (Option MemCell) → Except String Cursor :=
      PutCut.loadResult fun v => k4SendPutCur stScope r.val pid.val t.val (2 * j.val + 1) v
    ∀ c : MemCell,
      match PutCut.toScalar c with
      | some v => ∃ hs,
          (if hs' : ∀ q, k [some c] = .ok q → Expr.Scoped a q.names then K4PC.mk a (k [some c]) hs'
           else K4PC.mk a (.error "unscoped") (fun _ h' => by cases h')) =
          K4PC.mk a (.ok (k4SendPutCur stScope r.val pid.val t.val (2 * j.val + 1) (some v))) hs
      | none => ∃ e hs,
          (if hs' : ∀ q, k [some c] = .ok q → Expr.Scoped a q.names then K4PC.mk a (k [some c]) hs'
           else K4PC.mk a (.error "unscoped") (fun _ h' => by cases h')) =
          K4PC.mk a (.error e) hs := by
  intro a k c
  cases hts : PutCut.toScalar c with
  | none =>
    have hk : k [some c] = .error "unsupported put_warp cell" := by simp [k, PutCut.loadResult, hts]
    have hs'' : ∀ q, (Except.error "unsupported put_warp cell" : Except String Cursor) = .ok q →
        Expr.Scoped a q.names := fun _ hq => by cases hq
    refine ⟨"unsupported put_warp cell", hs'', ?_⟩; simp only [hk, dif_pos hs'']
  | some v =>
    have hnotReg : ∀ reg, some v ≠ some (.region reg) := by
      intro reg hreg; have hv : v = .region reg := Option.some.inj hreg; subst hv
      rcases c with ⟨d, x⟩; cases d <;> simp [PutCut.toScalar] at hts
    have hk : k [some c] = .ok (k4SendPutCur stScope r.val pid.val t.val (2 * j.val + 1) (some v)) := by
      simp [k, PutCut.loadResult, hts]
    have hs'' : ∀ q, (Except.ok (k4SendPutCur stScope r.val pid.val t.val (2 * j.val + 1) (some v)) : Except String Cursor) = .ok q →
        Expr.Scoped a q.names := fun q hq => by
      cases hq; exact k4PutBind_scoped (k4SendBaseNames_scoped r.val pid.val t.val) _ _ hnotReg
    refine ⟨hs'', ?_⟩; simp only [hk, dif_pos hs'']

private theorem k4Scope_relayLoad_cont (stScope : String) (r pid t : Fin 4) (j : Fin 4) :
    let a := k4Thread r.val pid.val t.val
    let k : List (Option MemCell) → Except String Cursor :=
      PutCut.loadResult fun v => k4RelayPutCur stScope r.val pid.val t.val (2 * j.val + 1) v
    ∀ c : MemCell,
      match PutCut.toScalar c with
      | some v => ∃ hs,
          (if hs' : ∀ q, k [some c] = .ok q → Expr.Scoped a q.names then K4PC.mk a (k [some c]) hs'
           else K4PC.mk a (.error "unscoped") (fun _ h' => by cases h')) =
          K4PC.mk a (.ok (k4RelayPutCur stScope r.val pid.val t.val (2 * j.val + 1) (some v))) hs
      | none => ∃ e hs,
          (if hs' : ∀ q, k [some c] = .ok q → Expr.Scoped a q.names then K4PC.mk a (k [some c]) hs'
           else K4PC.mk a (.error "unscoped") (fun _ h' => by cases h')) =
          K4PC.mk a (.error e) hs := by
  intro a k c
  cases hts : PutCut.toScalar c with
  | none =>
    have hk : k [some c] = .error "unsupported put_warp cell" := by simp [k, PutCut.loadResult, hts]
    have hs'' : ∀ q, (Except.error "unsupported put_warp cell" : Except String Cursor) = .ok q →
        Expr.Scoped a q.names := fun _ hq => by cases hq
    refine ⟨"unsupported put_warp cell", hs'', ?_⟩; simp only [hk, dif_pos hs'']
  | some v =>
    have hnotReg : ∀ reg, some v ≠ some (.region reg) := by
      intro reg hreg; have hv : v = .region reg := Option.some.inj hreg; subst hv
      rcases c with ⟨d, x⟩; cases d <;> simp [PutCut.toScalar] at hts
    have hk : k [some c] = .ok (k4RelayPutCur stScope r.val pid.val t.val (2 * j.val + 1) (some v)) := by
      simp [k, PutCut.loadResult, hts]
    have hs'' : ∀ q, (Except.ok (k4RelayPutCur stScope r.val pid.val t.val (2 * j.val + 1) (some v)) : Except String Cursor) = .ok q →
        Expr.Scoped a q.names := fun q hq => by
      cases hq; exact k4PutBind_scoped (k4RelayPhase2Names_scoped r.val pid.val t.val) _ _ hnotReg
    refine ⟨hs'', ?_⟩; simp only [hk, dif_pos hs'']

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

set_option maxHeartbeats 1200000 in
private theorem k4StateInv_step {p : Program} {stScope waitScope waitSem : String}
    {sm wm : Dist.Mode} (w : CellWrites) (init : DistState)
    (hargs : ∀ r pid t : Fin 4, k4ArgsOf? p r.val pid.val t.val = .ok (k4Args r.val pid.val t.val))
    (hmem : (stScope = "sys" ∧ sm = .atomic .sys .release) ∨ (stScope = "gpu" ∧ sm = .atomic .gpu .release))
    (hwait : (waitScope = "sys" ∧ waitSem = "acquire" ∧ wm = .atomic .sys .acquire) ∨
             (waitScope = "gpu" ∧ waitSem = "acquire" ∧ wm = .atomic .gpu .acquire) ∨
             (waitScope = "sys" ∧ waitSem = "volatile" ∧ wm = .plain))
    {s u : Config K4PC} {ch : Choice}
    (inv : K4StateInv stScope waitScope waitSem sm wm init s)
    (st : step (k4LaunchOf p w) s ch u) :
    K4StateInv stScope waitScope waitSem sm wm init u := by
  cases st with
  | @deliver pre _ _ _ _ outstanding => rw [inv.noPending] at outstanding; cases pre <;> simp at outstanding
  | @segment a pc seg σ' atPC code owner _ hrun =>
    subst code
    -- Every reachable thread with `pc ≠ none` is one of `k4Thread r pid t`
    have hthr : ∃ r pid t : Fin 4, a = k4Thread r.val pid.val t.val := by
      by_contra hnone; push Not at hnone
      rw [inv.nonThreadNone a hnone] at atPC; cases atPC
    obtain ⟨r, pid, t, rfl⟩ := hthr
    obtain ⟨k, rv, hkle, hem, hcur, hrv⟩ := inv.threadOk r pid t
    have hsegRebuild : ∀ (hσ : σ' = s.mem)
        (hrd : (((k4LaunchOf p w).program (k4Thread r.val pid.val t.val)).segment pc).reads s.mem = ∅)
        (hwr : (((k4LaunchOf p w).program (k4Thread r.val pid.val t.val)).segment pc).writes s.mem = ∅)
        (hag : (((k4LaunchOf p w).program (k4Thread r.val pid.val t.val)).segment pc).agent = k4Thread r.val pid.val t.val)
        (hnextCur : K4ThreadCursor stScope waitScope waitSem sm wm init rv r pid t k
          (((k4LaunchOf p w).program (k4Thread r.val pid.val t.val)).next pc s.mem).cursor),
        K4StateInv stScope waitScope waitSem sm wm init
          { mem := σ'
            history := s.history ++ [.segment (k4Thread r.val pid.val t.val)
              ((((k4LaunchOf p w).program (k4Thread r.val pid.val t.val)).segment pc).reads s.mem)
              ((((k4LaunchOf p w).program (k4Thread r.val pid.val t.val)).segment pc).writes s.mem)]
            pending := s.pending
            pc := Function.update s.pc (k4Thread r.val pid.val t.val)
              (((k4LaunchOf p w).program (k4Thread r.val pid.val t.val)).next pc s.mem).cursor } := by
      intro hσ hrd hwr _ hnextCur
      subst hσ
      have hae : ∀ b, agentEmissions b (s.history ++ [.segment (k4Thread r.val pid.val t.val)
          ((((k4LaunchOf p w).program (k4Thread r.val pid.val t.val)).segment pc).reads s.mem)
          ((((k4LaunchOf p w).program (k4Thread r.val pid.val t.val)).segment pc).writes s.mem)]) =
          agentEmissions b s.history := fun b => by
        rw [agentEmissions_append, agentEmissions_segment, List.append_nil]
      refine {
        noPending := inv.noPending
        nonThreadNone := fun b hne => by
          dsimp only; rw [Function.update_of_ne (hne r pid t)]; exact inv.nonThreadNone b hne
        threadOk := fun r' pid' t' => by
          dsimp only
          by_cases heq : k4Thread r'.val pid'.val t'.val = k4Thread r.val pid.val t.val
          · obtain ⟨hr', hp', ht'⟩ := k4Thread_eq_iff.1 heq
            have : r' = r := Fin.ext hr'; subst this
            have : pid' = pid := Fin.ext hp'; subst this
            have : t' = t := Fin.ext ht'; subst this
            exact ⟨k, rv, hkle, by rw [hae]; exact hem, by rw [Function.update_self]; exact hnextCur, hrv⟩
          · obtain ⟨k', rv', hkle', hem', hcur', hrv'⟩ := inv.threadOk r' pid' t'
            exact ⟨k', rv', hkle', by rw [hae]; exact hem', by rw [Function.update_of_ne heq]; exact hcur', hrv'⟩
        histShape := fun o ho => by
          dsimp only at ho
          simp only [List.mem_append, List.mem_singleton] at ho
          rcases ho with ho | rfl
          · exact inv.histShape o ho
          · exact ⟨hrd, hwr, r, pid, t, rfl⟩
        directBarrierDone := fun r' pid' h1 h2 h3 v => by
          simp only [hae] at h3 ⊢; exact inv.directBarrierDone r' pid' h1 h2 h3 v
        relayBarrier1Done := fun r' pid' h1 h2 v => by
          simp only [hae] at h2 ⊢; exact inv.relayBarrier1Done r' pid' h1 h2 v
        relayWaitImpliesHop1 := fun hf r' pid' h1 h2 => by
          simp only [hae] at h2 ⊢; exact inv.relayWaitImpliesHop1 hf r' pid' h1 h2
        memSelf := inv.memSelf
        memDirect := fun s' d' h1 h2 t' j' hlt => by
          rw [hae] at hlt; exact inv.memDirect s' d' h1 h2 t' j' hlt
        memRelay := fun hf r' pid' h1 t' j' hlt => by
          rw [hae] at hlt; exact inv.memRelay hf r' pid' h1 t' j' hlt
        memFlagDirect := fun s' d' h1 h2 => by
          rw [hae]; exact inv.memFlagDirect s' d' h1 h2
        memFlagRelay := fun r' pid' h1 => by
          rw [hae]; exact inv.memFlagRelay r' pid' h1
      }
    -- Helper: impossible `isWaiting*` / `none` / `isReadyErr` when `s.pc a = some (.ready pc)`
    have errImpossible : ∀ cur, isReadyErr (k4Thread r.val pid.val t.val) cur → cur = some (.ready pc) → False := by
      rintro cur ⟨e, hs, rfl⟩ hEq
      cases hEq
      have hprog := k4RawLaunch_program_of p hargs w r pid t
      simp only [k4LaunchOf, k4ScopeProg, ↓reduceIte, hprog] at hrun
      cases hrun
    -- Dispatch by thread role and event count `k`
    unfold K4ThreadCursor at hcur
    by_cases hpr : pid = r
    · rcases hpr.symm with rfl
      by_cases htr : t = r
      · rcases htr.symm with rfl
        simp only [↓reduceIte] at hcur
        rcases (show k = 0 ∨ k = 1 ∨ k = 2 ∨ 3 ≤ k by omega) with rfl | rfl | rfl | hge
        · rcases hcur with ⟨hs, hEq⟩ | ⟨kf, hEq, _⟩
          · rw [atPC] at hEq; injection hEq with h1; injection h1 with hpc; subst hpc
            have hst := k4LaunchOf_step_emit hargs w r r r _ hs _ _ s.mem rfl
              (k4_stage_init_waiter_self stScope waitScope waitSem r s.mem)
            rw [hst.2.2.2.1] at hrun; cases hrun
            apply hsegRebuild rfl hst.2.1 hst.2.2.1 hst.1
            unfold K4ThreadCursor; simp only [↓reduceIte]
            right; rw [hst.2.2.2.2]; exact ⟨_, rfl, k4Scope_const_cont (k4Scoped_cons_int (k4ActiveNames_scoped r.val r.val r.val))⟩
          · rw [atPC] at hEq; cases hEq
        · rcases hcur with ⟨hs, hEq⟩ | ⟨kf, hEq, _⟩
          · rw [atPC] at hEq; injection hEq with h1; injection h1 with hpc; subst hpc
            have hst := k4LaunchOf_step_emit hargs w r r r _ hs _ _ s.mem rfl
              (k4_stage_wait_sync_wait r r r s.mem)
            rw [hst.2.2.2.1] at hrun; cases hrun
            apply hsegRebuild rfl hst.2.1 hst.2.2.1 hst.1
            unfold K4ThreadCursor; simp only [↓reduceIte]
            right; rw [hst.2.2.2.2]; exact ⟨_, rfl, k4Scope_const_cont (k4Scoped_cons_int (k4Scoped_cons_int (k4ActiveNames_scoped r.val r.val r.val)))⟩
          · rw [atPC] at hEq; cases hEq
        · rcases hcur with ⟨hs, hEq⟩ | hEq
          · rw [atPC] at hEq; injection hEq with h1; injection h1 with hpc; subst hpc
            have hst := k4LaunchOf_step_finish hargs w r r r _ hs s.mem (k4_stage_wait_done r r r s.mem)
            rw [hst.2.2.2.1] at hrun; cases hrun
            apply hsegRebuild rfl hst.2.1 hst.2.2.1 hst.1
            unfold K4ThreadCursor; simp only [↓reduceIte, hst.2.2.2.2, Next.cursor]; exact Or.inr trivial
          · rw [atPC] at hEq; cases hEq
        · match k, hge with | _ + 3, _ => exact False.elim hcur
      · simp only [↓reduceIte, htr] at hcur
        rcases (show k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 ∨ 4 ≤ k by omega) with rfl | rfl | rfl | rfl | hge
        · rcases hcur with ⟨hs, hEq⟩ | ⟨kf, hEq, _⟩
          · rw [atPC] at hEq; injection hEq with h1; injection h1 with hpc; subst hpc
            have hst := k4LaunchOf_step_emit hargs w r r t _ hs _ _ s.mem rfl
              (k4_stage_init_waiter_active stScope waitScope waitSem wm hwait r t htr s.mem)
            rw [hst.2.2.2.1] at hrun; cases hrun
            apply hsegRebuild rfl hst.2.1 hst.2.2.1 hst.1
            unfold K4ThreadCursor; simp only [↓reduceIte, htr]
            right; rw [hst.2.2.2.2]; exact ⟨_, rfl, k4Scope_const_cont (k4ActiveNames_scoped r.val r.val t.val)⟩
          · rw [atPC] at hEq; cases hEq
        · rcases hcur with ⟨hs, hEq⟩ | ⟨kf, hEq, _⟩
          · rw [atPC] at hEq; injection hEq with h1; injection h1 with hpc; subst hpc
            have hst := k4LaunchOf_step_emit hargs w r r t _ hs _ _ s.mem rfl
              (k4_stage_wait_sync_arr r r t s.mem)
            rw [hst.2.2.2.1] at hrun; cases hrun
            apply hsegRebuild rfl hst.2.1 hst.2.2.1 hst.1
            unfold K4ThreadCursor; simp only [↓reduceIte, htr]
            right; rw [hst.2.2.2.2]; exact ⟨_, rfl, k4Scope_const_cont (k4Scoped_cons_int (k4ActiveNames_scoped r.val r.val t.val))⟩
          · rw [atPC] at hEq; cases hEq
        · rcases hcur with ⟨hs, hEq⟩ | ⟨kf, hEq, _⟩
          · rw [atPC] at hEq; injection hEq with h1; injection h1 with hpc; subst hpc
            have hst := k4LaunchOf_step_emit hargs w r r t _ hs _ _ s.mem rfl
              (k4_stage_wait_sync_wait r r t s.mem)
            rw [hst.2.2.2.1] at hrun; cases hrun
            apply hsegRebuild rfl hst.2.1 hst.2.2.1 hst.1
            unfold K4ThreadCursor; simp only [↓reduceIte, htr]
            right; rw [hst.2.2.2.2]; exact ⟨_, rfl, k4Scope_const_cont (k4Scoped_cons_int (k4Scoped_cons_int (k4ActiveNames_scoped r.val r.val t.val)))⟩
          · rw [atPC] at hEq; cases hEq
        · rcases hcur with ⟨hs, hEq⟩ | hEq
          · rw [atPC] at hEq; injection hEq with h1; injection h1 with hpc; subst hpc
            have hst := k4LaunchOf_step_finish hargs w r r t _ hs s.mem (k4_stage_wait_done r r t s.mem)
            rw [hst.2.2.2.1] at hrun; cases hrun
            apply hsegRebuild rfl hst.2.1 hst.2.2.1 hst.1
            unfold K4ThreadCursor; simp only [↓reduceIte, htr, hst.2.2.2.2, Next.cursor]; exact Or.inr trivial
          · rw [atPC] at hEq; cases hEq
        · match k, hge with | _ + 4, _ => exact False.elim hcur
    · by_cases hrel : k4IsRelay r.val pid.val = Bool.false
      · -- Direct sender (`pid ≠ r ∧ k4IsRelay r pid = false`)
        simp only [hpr, hrel, ↓reduceIte] at hcur
        have sendStoreStep : ∀ (j : Fin 4) (nextC : Cursor)
            (hnextEq : nextC = if j.val + 1 < 4 then k4SendPutCur stScope r.val pid.val t.val (2 * j.val + 2) none
              else k4SendSyncArrCur stScope r.val pid.val t.val)
            (hscNext : Expr.Scoped (k4Thread r.val pid.val t.val) nextC.names),
            let cell := init.cell (bufAddr r.val (r.val * 16 + (4 * t.val + j.val)))
            ((∃ v, PutCut.toScalar cell = some v ∧
              (isReadyCur (k4Thread r.val pid.val t.val) (k4SendPutCur stScope r.val pid.val t.val (2 * j.val + 1) (some v)) (s.pc (k4Thread r.val pid.val t.val)) ∨
               isWaitingConst (k4Thread r.val pid.val t.val)
                 ⟨k4Thread r.val pid.val t.val, .access .store (bufAddr pid.val (r.val * 16 + (4 * t.val + j.val))) .plain, .store cell⟩
                 nextC (s.pc (k4Thread r.val pid.val t.val)))) ∨
             (PutCut.toScalar cell = none ∧ isReadyErr (k4Thread r.val pid.val t.val) (s.pc (k4Thread r.val pid.val t.val)))) →
            σ' = s.mem ∧
            (((k4LaunchOf p w).program (k4Thread r.val pid.val t.val)).segment pc).reads s.mem = ∅ ∧
            (((k4LaunchOf p w).program (k4Thread r.val pid.val t.val)).segment pc).writes s.mem = ∅ ∧
            (((k4LaunchOf p w).program (k4Thread r.val pid.val t.val)).segment pc).agent = k4Thread r.val pid.val t.val ∧
            (∃ v, PutCut.toScalar cell = some v ∧
              isWaitingConst (k4Thread r.val pid.val t.val)
                ⟨k4Thread r.val pid.val t.val, .access .store (bufAddr pid.val (r.val * 16 + (4 * t.val + j.val))) .plain, .store cell⟩
                nextC (((k4LaunchOf p w).program (k4Thread r.val pid.val t.val)).next pc s.mem).cursor) := by
          intro j nextC hnextEq hscNext cell hcase
          rcases hcase with ⟨v, hv, ⟨hs, hEq⟩ | ⟨kf, hEq, _⟩⟩ | ⟨_, herr⟩
          · rw [atPC] at hEq; injection hEq with h1; injection h1 with hpc; subst hpc
            have hof : PutCut.ofScalar v = some (init.cell (bufAddr r.val (r.val * 16 + (4 * t.val + j.val)))) :=
              PutCut.ofScalar_toScalar hv
            have hst := k4LaunchOf_step_emit hargs w r pid t _ hs _ _ s.mem rfl
              (k4_stage_send_put_store stScope r pid t hpr hrel j v _ hof s.mem)
            rw [hst.2.2.2.1] at hrun; cases hrun
            refine ⟨rfl, hst.2.1, hst.2.2.1, hst.1, v, hv, ?_⟩
            rw [hst.2.2.2.2, ← hnextEq]
            exact ⟨_, rfl, k4Scope_const_cont hscNext⟩
          · rw [atPC] at hEq; cases hEq
          · exact False.elim (errImpossible _ herr atPC)
        rcases (show k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4 ∨ k = 5 ∨ k = 6 ∨ k = 7 ∨ k = 8 ∨ k = 9 ∨ k = 10 ∨ k = 11 ∨ 12 ≤ k by omega) with
          rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
        · rcases hcur with ⟨hs, hEq⟩ | ⟨kf, hEq, _⟩
          · rw [atPC] at hEq; injection hEq with h1; injection h1 with hpc; subst hpc
            have hst := k4LaunchOf_step_emit hargs w r pid t _ hs _ _ s.mem rfl
              (k4_stage_init_sender stScope waitScope waitSem r pid t hpr hrel s.mem)
            rw [hst.2.2.2.1] at hrun; cases hrun
            apply hsegRebuild rfl hst.2.1 hst.2.2.1 hst.1
            unfold K4ThreadCursor; simp only [hpr, hrel, ↓reduceIte]
            right; rw [hst.2.2.2.2]; exact ⟨_, rfl, k4Scope_sendLoad_cont stScope r pid t 0⟩
          · rw [atPC] at hEq; cases hEq
        · obtain ⟨hσ, hrd, hwr, hag, hnw⟩ := sendStoreStep 0 _ rfl
            (k4PutBind_scoped (k4SendBaseNames_scoped r.val pid.val t.val) 2 none (fun _ h => by cases h)) hcur
          apply hsegRebuild hσ hrd hwr hag
          unfold K4ThreadCursor; simp only [hpr, hrel, ↓reduceIte]
          left; obtain ⟨v, hv, hw⟩ := hnw; exact ⟨v, hv, Or.inr hw⟩
        · rcases hcur with ⟨hs, hEq⟩ | ⟨kf, hEq, _⟩
          · rw [atPC] at hEq; injection hEq with h1; injection h1 with hpc; subst hpc
            have hst := k4LaunchOf_step_emit hargs w r pid t _ hs _ _ s.mem rfl
              (k4_stage_send_put_load stScope r pid t hpr hrel 1 s.mem)
            rw [hst.2.2.2.1] at hrun; cases hrun
            apply hsegRebuild rfl hst.2.1 hst.2.2.1 hst.1
            unfold K4ThreadCursor; simp only [hpr, hrel, ↓reduceIte]
            right; rw [hst.2.2.2.2]; exact ⟨_, rfl, k4Scope_sendLoad_cont stScope r pid t 1⟩
          · rw [atPC] at hEq; cases hEq
        · obtain ⟨hσ, hrd, hwr, hag, hnw⟩ := sendStoreStep 1 _ rfl
            (k4PutBind_scoped (k4SendBaseNames_scoped r.val pid.val t.val) 4 none (fun _ h => by cases h)) hcur
          apply hsegRebuild hσ hrd hwr hag
          unfold K4ThreadCursor; simp only [hpr, hrel, ↓reduceIte]
          left; obtain ⟨v, hv, hw⟩ := hnw; exact ⟨v, hv, Or.inr hw⟩
        · rcases hcur with ⟨hs, hEq⟩ | ⟨kf, hEq, _⟩
          · rw [atPC] at hEq; injection hEq with h1; injection h1 with hpc; subst hpc
            have hst := k4LaunchOf_step_emit hargs w r pid t _ hs _ _ s.mem rfl
              (k4_stage_send_put_load stScope r pid t hpr hrel 2 s.mem)
            rw [hst.2.2.2.1] at hrun; cases hrun
            apply hsegRebuild rfl hst.2.1 hst.2.2.1 hst.1
            unfold K4ThreadCursor; simp only [hpr, hrel, ↓reduceIte]
            right; rw [hst.2.2.2.2]; exact ⟨_, rfl, k4Scope_sendLoad_cont stScope r pid t 2⟩
          · rw [atPC] at hEq; cases hEq
        · obtain ⟨hσ, hrd, hwr, hag, hnw⟩ := sendStoreStep 2 _ rfl
            (k4PutBind_scoped (k4SendBaseNames_scoped r.val pid.val t.val) 6 none (fun _ h => by cases h)) hcur
          apply hsegRebuild hσ hrd hwr hag
          unfold K4ThreadCursor; simp only [hpr, hrel, ↓reduceIte]
          left; obtain ⟨v, hv, hw⟩ := hnw; exact ⟨v, hv, Or.inr hw⟩
        · rcases hcur with ⟨hs, hEq⟩ | ⟨kf, hEq, _⟩
          · rw [atPC] at hEq; injection hEq with h1; injection h1 with hpc; subst hpc
            have hst := k4LaunchOf_step_emit hargs w r pid t _ hs _ _ s.mem rfl
              (k4_stage_send_put_load stScope r pid t hpr hrel 3 s.mem)
            rw [hst.2.2.2.1] at hrun; cases hrun
            apply hsegRebuild rfl hst.2.1 hst.2.2.1 hst.1
            unfold K4ThreadCursor; simp only [hpr, hrel, ↓reduceIte]
            right; rw [hst.2.2.2.2]; exact ⟨_, rfl, k4Scope_sendLoad_cont stScope r pid t 3⟩
          · rw [atPC] at hEq; cases hEq
        · obtain ⟨hσ, hrd, hwr, hag, hnw⟩ := sendStoreStep 3 _ rfl
            (k4SendBaseNames_scoped r.val pid.val t.val) hcur
          apply hsegRebuild hσ hrd hwr hag
          unfold K4ThreadCursor; simp only [hpr, hrel, ↓reduceIte]
          left; obtain ⟨v, hv, hw⟩ := hnw; exact ⟨v, hv, Or.inr hw⟩
        · rcases hcur with ⟨hs, hEq⟩ | ⟨kf, hEq, _⟩
          · rw [atPC] at hEq; injection hEq with h1; injection h1 with hpc; subst hpc
            have hst := k4LaunchOf_step_emit hargs w r pid t _ hs _ _ s.mem rfl
              (k4_stage_send_sync_arr stScope r pid t s.mem)
            rw [hst.2.2.2.1] at hrun; cases hrun
            apply hsegRebuild rfl hst.2.1 hst.2.2.1 hst.1
            unfold K4ThreadCursor; simp only [hpr, hrel, ↓reduceIte]
            right; rw [hst.2.2.2.2]; exact ⟨_, rfl, k4Scope_const_cont (k4Scoped_cons_int (k4SendBaseNames_scoped r.val pid.val t.val))⟩
          · rw [atPC] at hEq; cases hEq
        · rcases hcur with ⟨hs, hEq⟩ | ⟨kf, hEq, _⟩
          · rw [atPC] at hEq; injection hEq with h1; injection h1 with hpc; subst hpc
            have hst := k4LaunchOf_step_emit hargs w r pid t _ hs _ _ s.mem rfl
              (k4_stage_send_sync_wait stScope r pid t s.mem)
            rw [hst.2.2.2.1] at hrun; cases hrun
            apply hsegRebuild rfl hst.2.1 hst.2.2.1 hst.1
            unfold K4ThreadCursor; simp only [hpr, hrel, ↓reduceIte]
            right; rw [hst.2.2.2.2]; exact ⟨_, rfl, k4Scope_const_cont (k4Scoped_cons_int (k4Scoped_cons_int (k4SendBaseNames_scoped r.val pid.val t.val)))⟩
          · rw [atPC] at hEq; cases hEq
        · by_cases ht : t.val = 0
          · have ht0 : t = 0 := Fin.ext ht; subst ht0
            simp only [Fin.val_zero, ↓reduceIte] at hcur atPC hrun owner errImpossible hsegRebuild
            rcases hcur with ⟨hs, hEq⟩ | ⟨kf, hEq, _⟩
            · rw [atPC] at hEq; injection hEq with h1; injection h1 with hpc; subst hpc
              have hst := k4LaunchOf_step_emit hargs w r pid 0 _ hs _ _ s.mem rfl
                (k4_stage_send_after_sync_t0 stScope sm hmem r pid hpr hrel s.mem)
              simp only [Fin.val_zero] at hst
              rw [hst.2.2.2.1] at hrun; cases hrun
              apply hsegRebuild rfl hst.2.1 hst.2.2.1 hst.1
              unfold K4ThreadCursor; simp only [hpr, hrel, Fin.val_zero, ↓reduceIte]
              right; rw [hst.2.2.2.2]; exact ⟨_, rfl, k4Scope_const_cont (k4Scoped_cons_int (k4Scoped_cons_int (k4SendBaseNames_scoped r.val pid.val 0)))⟩
            · rw [atPC] at hEq; cases hEq
          · simp only [ht, ↓reduceIte] at hcur
            rcases hcur with ⟨hs, hEq⟩ | hEq
            · rw [atPC] at hEq; injection hEq with h1; injection h1 with hpc; subst hpc
              have hst := k4LaunchOf_step_finish hargs w r pid t _ hs s.mem
                (k4_stage_send_after_sync_tnz stScope r pid t ht s.mem)
              rw [hst.2.2.2.1] at hrun; cases hrun
              apply hsegRebuild rfl hst.2.1 hst.2.2.1 hst.1
              unfold K4ThreadCursor; simp only [hpr, hrel, ht, ↓reduceIte, hst.2.2.2.2, Next.cursor]; exact Or.inr trivial
            · rw [atPC] at hEq; cases hEq
        · by_cases ht : t.val = 0
          · have ht0 : t = 0 := Fin.ext ht; subst ht0
            simp only [Fin.val_zero, ↓reduceIte] at hcur atPC hrun owner errImpossible hsegRebuild
            rcases hcur with ⟨hs, hEq⟩ | hEq
            · rw [atPC] at hEq; injection hEq with h1; injection h1 with hpc; subst hpc
              have hst := k4LaunchOf_step_finish hargs w r pid 0 _ hs s.mem (k4_stage_send_done r pid 0 s.mem)
              simp only [Fin.val_zero] at hst
              rw [hst.2.2.2.1] at hrun; cases hrun
              apply hsegRebuild rfl hst.2.1 hst.2.2.1 hst.1
              unfold K4ThreadCursor; simp only [hpr, hrel, Fin.val_zero, ↓reduceIte, hst.2.2.2.2, Next.cursor]; exact Or.inr trivial
            · rw [atPC] at hEq; cases hEq
          · simp only [ht, ↓reduceIte] at hcur
        · match k, hge with | _ + 12, _ => exact False.elim hcur
      · -- Hop-2 Relay (`k4IsRelay r pid = true`)
        have hrelT : k4IsRelay r.val pid.val = Bool.true := Bool.eq_true_of_not_eq_false hrel
        simp only [hpr, hrel, ↓reduceIte] at hcur
        have relayStoreStep : ∀ (j : Fin 4) (nextC : Cursor)
            (hnextEq : nextC = if j.val + 1 < 4 then k4RelayPutCur stScope r.val pid.val t.val (2 * j.val + 2) none
              else k4RelaySync2ArrCur stScope r.val pid.val t.val)
            (hscNext : Expr.Scoped (k4Thread r.val pid.val t.val) nextC.names),
            let cell := rv j
            ((∃ v, PutCut.toScalar cell = some v ∧
              (isReadyCur (k4Thread r.val pid.val t.val) (k4RelayPutCur stScope r.val pid.val t.val (2 * j.val + 1) (some v)) (s.pc (k4Thread r.val pid.val t.val)) ∨
               isWaitingConst (k4Thread r.val pid.val t.val)
                 ⟨k4Thread r.val pid.val t.val, .access .store (bufAddr (k4Peer r.val pid.val) (k4Seg r.val pid.val * 16 + (4 * t.val + j.val))) .plain, .store cell⟩
                 nextC (s.pc (k4Thread r.val pid.val t.val)))) ∨
             (PutCut.toScalar cell = none ∧ isReadyErr (k4Thread r.val pid.val t.val) (s.pc (k4Thread r.val pid.val t.val)))) →
            σ' = s.mem ∧
            (((k4LaunchOf p w).program (k4Thread r.val pid.val t.val)).segment pc).reads s.mem = ∅ ∧
            (((k4LaunchOf p w).program (k4Thread r.val pid.val t.val)).segment pc).writes s.mem = ∅ ∧
            (((k4LaunchOf p w).program (k4Thread r.val pid.val t.val)).segment pc).agent = k4Thread r.val pid.val t.val ∧
            (∃ v, PutCut.toScalar cell = some v ∧
              isWaitingConst (k4Thread r.val pid.val t.val)
                ⟨k4Thread r.val pid.val t.val, .access .store (bufAddr (k4Peer r.val pid.val) (k4Seg r.val pid.val * 16 + (4 * t.val + j.val))) .plain, .store cell⟩
                nextC (((k4LaunchOf p w).program (k4Thread r.val pid.val t.val)).next pc s.mem).cursor) := by
          intro j nextC hnextEq hscNext cell hcase
          rcases hcase with ⟨v, hv, ⟨hs, hEq⟩ | ⟨kf, hEq, _⟩⟩ | ⟨_, herr⟩
          · rw [atPC] at hEq; injection hEq with h1; injection h1 with hpc; subst hpc
            have hof : PutCut.ofScalar v = some (rv j) := PutCut.ofScalar_toScalar hv
            have hst := k4LaunchOf_step_emit hargs w r pid t _ hs _ _ s.mem rfl
              (k4_stage_relay_put_store stScope r pid t hrelT j v _ hof s.mem)
            rw [hst.2.2.2.1] at hrun; cases hrun
            refine ⟨rfl, hst.2.1, hst.2.2.1, hst.1, v, hv, ?_⟩
            rw [hst.2.2.2.2, ← hnextEq]
            exact ⟨_, rfl, k4Scope_const_cont hscNext⟩
          · rw [atPC] at hEq; cases hEq
          · exact False.elim (errImpossible _ herr atPC)
        by_cases ht : t.val = 0
        · have ht0 : t = 0 := Fin.ext ht; subst ht0
          simp only [Fin.val_zero, ↓reduceIte] at hcur atPC hrun owner errImpossible relayStoreStep hsegRebuild
          rcases (show k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4 ∨ k = 5 ∨ k = 6 ∨ k = 7 ∨ k = 8 ∨ k = 9 ∨ k = 10 ∨ k = 11 ∨ k = 12 ∨ k = 13 ∨ k = 14 ∨ 15 ≤ k by omega) with
            rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
          · rcases hcur with ⟨hs, hEq⟩ | ⟨kf, hEq, _⟩
            · rw [atPC] at hEq; injection hEq with h1; injection h1 with hpc; subst hpc
              have hst := k4LaunchOf_step_emit hargs w r pid 0 _ hs _ _ s.mem rfl
                (k4_stage_init_relay_t0 stScope waitScope waitSem wm hwait r pid hrelT s.mem)
              simp only [Fin.val_zero] at hst
              rw [hst.2.2.2.1] at hrun; cases hrun
              apply hsegRebuild rfl hst.2.1 hst.2.2.1 hst.1
              unfold K4ThreadCursor; simp only [hpr, hrel, Fin.val_zero, ↓reduceIte]
              right; rw [hst.2.2.2.2]; exact ⟨_, rfl, k4Scope_const_cont (k4ElseNames_scoped r.val pid.val 0)⟩
            · rw [atPC] at hEq; cases hEq
          · rcases hcur with ⟨hs, hEq⟩ | ⟨kf, hEq, _⟩
            · rw [atPC] at hEq; injection hEq with h1; injection h1 with hpc; subst hpc
              have hst := k4LaunchOf_step_emit hargs w r pid 0 _ hs _ _ s.mem rfl
                (k4_stage_relay_sync1_arr stScope r pid 0 s.mem)
              simp only [Fin.val_zero] at hst
              rw [hst.2.2.2.1] at hrun; cases hrun
              apply hsegRebuild rfl hst.2.1 hst.2.2.1 hst.1
              unfold K4ThreadCursor; simp only [hpr, hrel, Fin.val_zero, ↓reduceIte]
              right; rw [hst.2.2.2.2]; exact ⟨_, rfl, k4Scope_const_cont (k4RelayPhase1Names_scoped r.val pid.val 0)⟩
            · rw [atPC] at hEq; cases hEq
          · rcases hcur with ⟨hs, hEq⟩ | ⟨kf, hEq, _⟩
            · rw [atPC] at hEq; injection hEq with h1; injection h1 with hpc; subst hpc
              have hst := k4LaunchOf_step_emit hargs w r pid 0 _ hs _ _ s.mem rfl
                (k4_stage_relay_sync1_wait stScope r pid 0 s.mem)
              simp only [Fin.val_zero] at hst
              rw [hst.2.2.2.1] at hrun; cases hrun
              apply hsegRebuild rfl hst.2.1 hst.2.2.1 hst.1
              unfold K4ThreadCursor; simp only [hpr, hrel, Fin.val_zero, ↓reduceIte]
              right; rw [hst.2.2.2.2]; exact ⟨_, rfl, k4Scope_const_cont (k4RelayPhase2Names_scoped r.val pid.val 0)⟩
            · rw [atPC] at hEq; cases hEq
          · rcases hcur with ⟨hs, hEq⟩ | ⟨kf, hEq, _⟩
            · rw [atPC] at hEq; injection hEq with h1; injection h1 with hpc; subst hpc
              have hst := k4LaunchOf_step_emit hargs w r pid 0 _ hs _ _ s.mem rfl
                (k4_stage_relay_after_sync1 stScope r pid 0 hrelT s.mem)
              simp only [Fin.val_zero] at hst
              rw [hst.2.2.2.1] at hrun; cases hrun
              apply hsegRebuild rfl hst.2.1 hst.2.2.1 hst.1
              unfold K4ThreadCursor; simp only [hpr, hrel, Fin.val_zero, ↓reduceIte]
              right; rw [hst.2.2.2.2]; exact ⟨_, rfl, k4Scope_relayLoad_cont stScope r pid 0 0⟩
            · rw [atPC] at hEq; cases hEq
          · obtain ⟨hσ, hrd, hwr, hag, hnw⟩ := relayStoreStep 0 _ rfl
              (k4PutBind_scoped (k4RelayPhase2Names_scoped r.val pid.val 0) 2 none (fun _ h => by cases h)) hcur
            apply hsegRebuild hσ hrd hwr hag
            unfold K4ThreadCursor; simp only [hpr, hrel, Fin.val_zero, ↓reduceIte]
            left; obtain ⟨v, hv, hw⟩ := hnw; exact ⟨v, hv, Or.inr hw⟩
          · rcases hcur with ⟨hs, hEq⟩ | ⟨kf, hEq, _⟩
            · rw [atPC] at hEq; injection hEq with h1; injection h1 with hpc; subst hpc
              have hst := k4LaunchOf_step_emit hargs w r pid 0 _ hs _ _ s.mem rfl
                (k4_stage_relay_put_load stScope r pid 0 hrelT 1 s.mem)
              simp only [Fin.val_zero] at hst
              rw [hst.2.2.2.1] at hrun; cases hrun
              apply hsegRebuild rfl hst.2.1 hst.2.2.1 hst.1
              unfold K4ThreadCursor; simp only [hpr, hrel, Fin.val_zero, ↓reduceIte]
              right; rw [hst.2.2.2.2]; exact ⟨_, rfl, k4Scope_relayLoad_cont stScope r pid 0 1⟩
            · rw [atPC] at hEq; cases hEq
          · obtain ⟨hσ, hrd, hwr, hag, hnw⟩ := relayStoreStep 1 _ rfl
              (k4PutBind_scoped (k4RelayPhase2Names_scoped r.val pid.val 0) 4 none (fun _ h => by cases h)) hcur
            apply hsegRebuild hσ hrd hwr hag
            unfold K4ThreadCursor; simp only [hpr, hrel, Fin.val_zero, ↓reduceIte]
            left; obtain ⟨v, hv, hw⟩ := hnw; exact ⟨v, hv, Or.inr hw⟩
          · rcases hcur with ⟨hs, hEq⟩ | ⟨kf, hEq, _⟩
            · rw [atPC] at hEq; injection hEq with h1; injection h1 with hpc; subst hpc
              have hst := k4LaunchOf_step_emit hargs w r pid 0 _ hs _ _ s.mem rfl
                (k4_stage_relay_put_load stScope r pid 0 hrelT 2 s.mem)
              simp only [Fin.val_zero] at hst
              rw [hst.2.2.2.1] at hrun; cases hrun
              apply hsegRebuild rfl hst.2.1 hst.2.2.1 hst.1
              unfold K4ThreadCursor; simp only [hpr, hrel, Fin.val_zero, ↓reduceIte]
              right; rw [hst.2.2.2.2]; exact ⟨_, rfl, k4Scope_relayLoad_cont stScope r pid 0 2⟩
            · rw [atPC] at hEq; cases hEq
          · obtain ⟨hσ, hrd, hwr, hag, hnw⟩ := relayStoreStep 2 _ rfl
              (k4PutBind_scoped (k4RelayPhase2Names_scoped r.val pid.val 0) 6 none (fun _ h => by cases h)) hcur
            apply hsegRebuild hσ hrd hwr hag
            unfold K4ThreadCursor; simp only [hpr, hrel, Fin.val_zero, ↓reduceIte]
            left; obtain ⟨v, hv, hw⟩ := hnw; exact ⟨v, hv, Or.inr hw⟩
          · rcases hcur with ⟨hs, hEq⟩ | ⟨kf, hEq, _⟩
            · rw [atPC] at hEq; injection hEq with h1; injection h1 with hpc; subst hpc
              have hst := k4LaunchOf_step_emit hargs w r pid 0 _ hs _ _ s.mem rfl
                (k4_stage_relay_put_load stScope r pid 0 hrelT 3 s.mem)
              simp only [Fin.val_zero] at hst
              rw [hst.2.2.2.1] at hrun; cases hrun
              apply hsegRebuild rfl hst.2.1 hst.2.2.1 hst.1
              unfold K4ThreadCursor; simp only [hpr, hrel, Fin.val_zero, ↓reduceIte]
              right; rw [hst.2.2.2.2]; exact ⟨_, rfl, k4Scope_relayLoad_cont stScope r pid 0 3⟩
            · rw [atPC] at hEq; cases hEq
          · obtain ⟨hσ, hrd, hwr, hag, hnw⟩ := relayStoreStep 3 _ rfl
              (k4RelayPhase2Names_scoped r.val pid.val 0) hcur
            apply hsegRebuild hσ hrd hwr hag
            unfold K4ThreadCursor; simp only [hpr, hrel, Fin.val_zero, ↓reduceIte]
            left; obtain ⟨v, hv, hw⟩ := hnw; exact ⟨v, hv, Or.inr hw⟩
          · rcases hcur with ⟨hs, hEq⟩ | ⟨kf, hEq, _⟩
            · rw [atPC] at hEq; injection hEq with h1; injection h1 with hpc; subst hpc
              have hst := k4LaunchOf_step_emit hargs w r pid 0 _ hs _ _ s.mem rfl
                (k4_stage_relay_sync2_arr stScope r pid 0 s.mem)
              simp only [Fin.val_zero] at hst
              rw [hst.2.2.2.1] at hrun; cases hrun
              apply hsegRebuild rfl hst.2.1 hst.2.2.1 hst.1
              unfold K4ThreadCursor; simp only [hpr, hrel, Fin.val_zero, ↓reduceIte]
              right; rw [hst.2.2.2.2]; exact ⟨_, rfl, k4Scope_const_cont (k4RelayPhase3Names_scoped r.val pid.val 0)⟩
            · rw [atPC] at hEq; cases hEq
          · rcases hcur with ⟨hs, hEq⟩ | ⟨kf, hEq, _⟩
            · rw [atPC] at hEq; injection hEq with h1; injection h1 with hpc; subst hpc
              have hst := k4LaunchOf_step_emit hargs w r pid 0 _ hs _ _ s.mem rfl
                (k4_stage_relay_sync2_wait stScope r pid 0 s.mem)
              simp only [Fin.val_zero] at hst
              rw [hst.2.2.2.1] at hrun; cases hrun
              apply hsegRebuild rfl hst.2.1 hst.2.2.1 hst.1
              unfold K4ThreadCursor; simp only [hpr, hrel, Fin.val_zero, ↓reduceIte]
              right; rw [hst.2.2.2.2]; exact ⟨_, rfl, k4Scope_const_cont (k4RelayPhase4Names_scoped r.val pid.val 0)⟩
            · rw [atPC] at hEq; cases hEq
          · rcases hcur with ⟨hs, hEq⟩ | ⟨kf, hEq, _⟩
            · rw [atPC] at hEq; injection hEq with h1; injection h1 with hpc; subst hpc
              have hst := k4LaunchOf_step_emit hargs w r pid 0 _ hs _ _ s.mem rfl
                (k4_stage_relay_after_sync2_t0 stScope sm hmem r pid hrelT s.mem)
              simp only [Fin.val_zero] at hst
              rw [hst.2.2.2.1] at hrun; cases hrun
              apply hsegRebuild rfl hst.2.1 hst.2.2.1 hst.1
              unfold K4ThreadCursor; simp only [hpr, hrel, Fin.val_zero, ↓reduceIte]
              right; rw [hst.2.2.2.2]; exact ⟨_, rfl, k4Scope_const_cont (k4RelayPhase4Names_scoped r.val pid.val 0)⟩
            · rw [atPC] at hEq; cases hEq
          · rcases hcur with ⟨hs, hEq⟩ | hEq
            · rw [atPC] at hEq; injection hEq with h1; injection h1 with hpc; subst hpc
              have hst := k4LaunchOf_step_finish hargs w r pid 0 _ hs s.mem (k4_stage_relay_done r pid 0 s.mem)
              simp only [Fin.val_zero] at hst
              rw [hst.2.2.2.1] at hrun; cases hrun
              apply hsegRebuild rfl hst.2.1 hst.2.2.1 hst.1
              unfold K4ThreadCursor; simp only [hpr, hrel, Fin.val_zero, ↓reduceIte, hst.2.2.2.2, Next.cursor]; exact Or.inr trivial
            · rw [atPC] at hEq; cases hEq
          · match k, hge with | _ + 15, _ => exact False.elim hcur
        · simp only [ht, ↓reduceIte] at hcur
          rcases (show k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4 ∨ k = 5 ∨ k = 6 ∨ k = 7 ∨ k = 8 ∨ k = 9 ∨ k = 10 ∨ k = 11 ∨ k = 12 ∨ 13 ≤ k by omega) with
            rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
          · rcases hcur with ⟨hs, hEq⟩ | ⟨kf, hEq, _⟩
            · rw [atPC] at hEq; injection hEq with h1; injection h1 with hpc; subst hpc
              have hst := k4LaunchOf_step_emit hargs w r pid t _ hs _ _ s.mem rfl
                (k4_stage_init_relay_tnz stScope waitScope waitSem r pid t hrelT ht s.mem)
              rw [hst.2.2.2.1] at hrun; cases hrun
              apply hsegRebuild rfl hst.2.1 hst.2.2.1 hst.1
              unfold K4ThreadCursor; simp only [hpr, hrel, ht, ↓reduceIte]
              right; rw [hst.2.2.2.2]; exact ⟨_, rfl, k4Scope_const_cont (k4RelayPhase1Names_scoped r.val pid.val t.val)⟩
            · rw [atPC] at hEq; cases hEq
          · rcases hcur with ⟨hs, hEq⟩ | ⟨kf, hEq, _⟩
            · rw [atPC] at hEq; injection hEq with h1; injection h1 with hpc; subst hpc
              have hst := k4LaunchOf_step_emit hargs w r pid t _ hs _ _ s.mem rfl
                (k4_stage_relay_sync1_wait stScope r pid t s.mem)
              rw [hst.2.2.2.1] at hrun; cases hrun
              apply hsegRebuild rfl hst.2.1 hst.2.2.1 hst.1
              unfold K4ThreadCursor; simp only [hpr, hrel, ht, ↓reduceIte]
              right; rw [hst.2.2.2.2]; exact ⟨_, rfl, k4Scope_const_cont (k4RelayPhase2Names_scoped r.val pid.val t.val)⟩
            · rw [atPC] at hEq; cases hEq
          · rcases hcur with ⟨hs, hEq⟩ | ⟨kf, hEq, _⟩
            · rw [atPC] at hEq; injection hEq with h1; injection h1 with hpc; subst hpc
              have hst := k4LaunchOf_step_emit hargs w r pid t _ hs _ _ s.mem rfl
                (k4_stage_relay_after_sync1 stScope r pid t hrelT s.mem)
              rw [hst.2.2.2.1] at hrun; cases hrun
              apply hsegRebuild rfl hst.2.1 hst.2.2.1 hst.1
              unfold K4ThreadCursor; simp only [hpr, hrel, ht, ↓reduceIte]
              right; rw [hst.2.2.2.2]; exact ⟨_, rfl, k4Scope_relayLoad_cont stScope r pid t 0⟩
            · rw [atPC] at hEq; cases hEq
          · obtain ⟨hσ, hrd, hwr, hag, hnw⟩ := relayStoreStep 0 _ rfl
              (k4PutBind_scoped (k4RelayPhase2Names_scoped r.val pid.val t.val) 2 none (fun _ h => by cases h)) hcur
            apply hsegRebuild hσ hrd hwr hag
            unfold K4ThreadCursor; simp only [hpr, hrel, ht, ↓reduceIte]
            left; obtain ⟨v, hv, hw⟩ := hnw; exact ⟨v, hv, Or.inr hw⟩
          · rcases hcur with ⟨hs, hEq⟩ | ⟨kf, hEq, _⟩
            · rw [atPC] at hEq; injection hEq with h1; injection h1 with hpc; subst hpc
              have hst := k4LaunchOf_step_emit hargs w r pid t _ hs _ _ s.mem rfl
                (k4_stage_relay_put_load stScope r pid t hrelT 1 s.mem)
              rw [hst.2.2.2.1] at hrun; cases hrun
              apply hsegRebuild rfl hst.2.1 hst.2.2.1 hst.1
              unfold K4ThreadCursor; simp only [hpr, hrel, ht, ↓reduceIte]
              right; rw [hst.2.2.2.2]; exact ⟨_, rfl, k4Scope_relayLoad_cont stScope r pid t 1⟩
            · rw [atPC] at hEq; cases hEq
          · obtain ⟨hσ, hrd, hwr, hag, hnw⟩ := relayStoreStep 1 _ rfl
              (k4PutBind_scoped (k4RelayPhase2Names_scoped r.val pid.val t.val) 4 none (fun _ h => by cases h)) hcur
            apply hsegRebuild hσ hrd hwr hag
            unfold K4ThreadCursor; simp only [hpr, hrel, ht, ↓reduceIte]
            left; obtain ⟨v, hv, hw⟩ := hnw; exact ⟨v, hv, Or.inr hw⟩
          · rcases hcur with ⟨hs, hEq⟩ | ⟨kf, hEq, _⟩
            · rw [atPC] at hEq; injection hEq with h1; injection h1 with hpc; subst hpc
              have hst := k4LaunchOf_step_emit hargs w r pid t _ hs _ _ s.mem rfl
                (k4_stage_relay_put_load stScope r pid t hrelT 2 s.mem)
              rw [hst.2.2.2.1] at hrun; cases hrun
              apply hsegRebuild rfl hst.2.1 hst.2.2.1 hst.1
              unfold K4ThreadCursor; simp only [hpr, hrel, ht, ↓reduceIte]
              right; rw [hst.2.2.2.2]; exact ⟨_, rfl, k4Scope_relayLoad_cont stScope r pid t 2⟩
            · rw [atPC] at hEq; cases hEq
          · obtain ⟨hσ, hrd, hwr, hag, hnw⟩ := relayStoreStep 2 _ rfl
              (k4PutBind_scoped (k4RelayPhase2Names_scoped r.val pid.val t.val) 6 none (fun _ h => by cases h)) hcur
            apply hsegRebuild hσ hrd hwr hag
            unfold K4ThreadCursor; simp only [hpr, hrel, ht, ↓reduceIte]
            left; obtain ⟨v, hv, hw⟩ := hnw; exact ⟨v, hv, Or.inr hw⟩
          · rcases hcur with ⟨hs, hEq⟩ | ⟨kf, hEq, _⟩
            · rw [atPC] at hEq; injection hEq with h1; injection h1 with hpc; subst hpc
              have hst := k4LaunchOf_step_emit hargs w r pid t _ hs _ _ s.mem rfl
                (k4_stage_relay_put_load stScope r pid t hrelT 3 s.mem)
              rw [hst.2.2.2.1] at hrun; cases hrun
              apply hsegRebuild rfl hst.2.1 hst.2.2.1 hst.1
              unfold K4ThreadCursor; simp only [hpr, hrel, ht, ↓reduceIte]
              right; rw [hst.2.2.2.2]; exact ⟨_, rfl, k4Scope_relayLoad_cont stScope r pid t 3⟩
            · rw [atPC] at hEq; cases hEq
          · obtain ⟨hσ, hrd, hwr, hag, hnw⟩ := relayStoreStep 3 _ rfl
              (k4RelayPhase2Names_scoped r.val pid.val t.val) hcur
            apply hsegRebuild hσ hrd hwr hag
            unfold K4ThreadCursor; simp only [hpr, hrel, ht, ↓reduceIte]
            left; obtain ⟨v, hv, hw⟩ := hnw; exact ⟨v, hv, Or.inr hw⟩
          · rcases hcur with ⟨hs, hEq⟩ | ⟨kf, hEq, _⟩
            · rw [atPC] at hEq; injection hEq with h1; injection h1 with hpc; subst hpc
              have hst := k4LaunchOf_step_emit hargs w r pid t _ hs _ _ s.mem rfl
                (k4_stage_relay_sync2_arr stScope r pid t s.mem)
              rw [hst.2.2.2.1] at hrun; cases hrun
              apply hsegRebuild rfl hst.2.1 hst.2.2.1 hst.1
              unfold K4ThreadCursor; simp only [hpr, hrel, ht, ↓reduceIte]
              right; rw [hst.2.2.2.2]; exact ⟨_, rfl, k4Scope_const_cont (k4RelayPhase3Names_scoped r.val pid.val t.val)⟩
            · rw [atPC] at hEq; cases hEq
          · rcases hcur with ⟨hs, hEq⟩ | ⟨kf, hEq, _⟩
            · rw [atPC] at hEq; injection hEq with h1; injection h1 with hpc; subst hpc
              have hst := k4LaunchOf_step_emit hargs w r pid t _ hs _ _ s.mem rfl
                (k4_stage_relay_sync2_wait stScope r pid t s.mem)
              rw [hst.2.2.2.1] at hrun; cases hrun
              apply hsegRebuild rfl hst.2.1 hst.2.2.1 hst.1
              unfold K4ThreadCursor; simp only [hpr, hrel, ht, ↓reduceIte]
              right; rw [hst.2.2.2.2]; exact ⟨_, rfl, k4Scope_const_cont (k4RelayPhase4Names_scoped r.val pid.val t.val)⟩
            · rw [atPC] at hEq; cases hEq
          · rcases hcur with ⟨hs, hEq⟩ | hEq
            · rw [atPC] at hEq; injection hEq with h1; injection h1 with hpc; subst hpc
              have hst := k4LaunchOf_step_finish hargs w r pid t _ hs s.mem
                (k4_stage_relay_after_sync2_tnz stScope r pid t ht s.mem)
              rw [hst.2.2.2.1] at hrun; cases hrun
              apply hsegRebuild rfl hst.2.1 hst.2.2.1 hst.1
              unfold K4ThreadCursor; simp only [hpr, hrel, ht, ↓reduceIte, hst.2.2.2.2, Next.cursor]; exact Or.inr trivial
            · rw [atPC] at hEq; cases hEq
          · match k, hge with | _ + 13, _ => exact False.elim hcur
  | @fire a h tl kf final values atPC owned events =>
    have hthr : ∃ r pid t : Fin 4, a = k4Thread r.val pid.val t.val := by
      by_contra hnone; push Not at hnone
      rw [inv.nonThreadNone a hnone] at atPC; cases atPC
    obtain ⟨r, pid, t, rfl⟩ := hthr
    obtain ⟨k, rv, hkle, hem, hcur, hrv⟩ := inv.threadOk r pid t
    have fireSingle : ∀ (em : Emission) (htl : tl = []) (heqH : h = em)
        (hni : ∀ tr, em.event ≠ .initiate tr),
        ∃ m' p' v, final.mem = m' ∧ p' = [] ∧ values = [v] ∧
          final.history = s.history ++ [.issued (k4Thread r.val pid.val t.val) em] ∧
          final.pending = [] ∧ Fire (k4LaunchOf p w) s.toMachine em m' p' v := by
      intro em htl heqH hni
      subst htl; subst heqH
      cases events with
      | cons _ _ _ hf rest =>
        cases rest with
        | nil =>
          have hp := (fire_pending_eq hf hni).trans inv.noPending
          exact ⟨_, _, _, rfl, hp, rfl, rfl, hp, hf⟩
    have rebuild : ∀ (em : Emission) (rv' : Fin 4 → MemCell)
        (hhist : final.history = s.history ++ [.issued (k4Thread r.val pid.val t.val) em])
        (hp : final.pending = [])
        (hact : em.actor = k4Thread r.val pid.val t.val)
        (htakeEq : (k4Events sm wm init rv' r pid t).take k = (k4Events sm wm init rv r pid t).take k)
        (hlt : k < (k4Events sm wm init rv' r pid t).length)
        (hget : (k4Events sm wm init rv' r pid t)[k] = em)
        (hnextCur : K4ThreadCursor stScope waitScope waitSem sm wm init rv' r pid t (k + 1) (some (.ready (kf values))))
        (hrv' : K4FreshFlags init → k4IsRelay r.val pid.val = Bool.true →
          ∀ j : Fin 4, (if t.val = 0 then 3 else 2) + 2 * j.val < k + 1 →
            rv' j = init.cell (bufAddr (k4Seg r.val pid.val) (k4Seg r.val pid.val * 16 + (4 * t.val + j.val))))
        (hDBD : ∀ r' pid' : Fin 4, pid' ≠ r' → k4IsRelay r'.val pid'.val = Bool.false →
          (∃ u : Fin 4, 9 < (agentEmissions (k4Thread r'.val pid'.val u.val) final.history).length) →
          ∀ v : Fin 4, 8 < (agentEmissions (k4Thread r'.val pid'.val v.val) final.history).length)
        (hRBD : ∀ r' pid' : Fin 4, k4IsRelay r'.val pid'.val = Bool.true →
          (∃ u : Fin 4, (if u.val = 0 then 2 else 1) < (agentEmissions (k4Thread r'.val pid'.val u.val) final.history).length) →
          ∀ v : Fin 4, (if v.val = 0 then 1 else 0) < (agentEmissions (k4Thread r'.val pid'.val v.val) final.history).length)
        (hRWH : K4FreshFlags init → ∀ r' pid' : Fin 4, k4IsRelay r'.val pid'.val = Bool.true →
          0 < (agentEmissions (k4Thread r'.val pid'.val 0) final.history).length →
          10 < (agentEmissions (k4Thread (k4Seg r'.val pid'.val) r'.val 0) final.history).length)
        (hSelf : ∀ r' : Fin 4, ∀ off : Fin 16,
          final.mem.cell (bufAddr r'.val (r'.val * 16 + off.val)) = init.cell (bufAddr r'.val (r'.val * 16 + off.val)))
        (hDir : ∀ src dst : Fin 4, src ≠ dst → k4IsRelay src.val dst.val = Bool.false → ∀ t' j' : Fin 4,
          2 * j'.val + 1 < (agentEmissions (k4Thread src.val dst.val t'.val) final.history).length →
          final.mem.cell (bufAddr dst.val (src.val * 16 + (4 * t'.val + j'.val))) =
            init.cell (bufAddr src.val (src.val * 16 + (4 * t'.val + j'.val))))
        (hRel : K4FreshFlags init → ∀ r' pid' : Fin 4, k4IsRelay r'.val pid'.val = Bool.true → ∀ t' j' : Fin 4,
          (if t'.val = 0 then 3 else 2) + 2 * j'.val + 1 < (agentEmissions (k4Thread r'.val pid'.val t'.val) final.history).length →
          final.mem.cell (bufAddr (k4Peer r'.val pid'.val) (k4Seg r'.val pid'.val * 16 + (4 * t'.val + j'.val))) =
            init.cell (bufAddr (k4Seg r'.val pid'.val) (k4Seg r'.val pid'.val * 16 + (4 * t'.val + j'.val))))
        (hFD : ∀ src dst : Fin 4, src ≠ dst → k4IsRelay src.val dst.val = Bool.false →
          final.mem.cell (flagAddr dst.val src.val) =
            if 10 < (agentEmissions (k4Thread src.val dst.val 0) final.history).length then .of .nat 11
            else init.cell (flagAddr dst.val src.val))
        (hFR : ∀ r' pid' : Fin 4, k4IsRelay r'.val pid'.val = Bool.true →
          final.mem.cell (flagAddr (k4Peer r'.val pid'.val) (k4Seg r'.val pid'.val)) =
            if 13 < (agentEmissions (k4Thread r'.val pid'.val 0) final.history).length then .of .nat 11
            else init.cell (flagAddr (k4Peer r'.val pid'.val) (k4Seg r'.val pid'.val))),
        K4StateInv stScope waitScope waitSem sm wm init
          { toMachine := final, pc := Function.update s.pc (k4Thread r.val pid.val t.val) (some (.ready (kf values))) } := by
      intro em rv' hhist hp hact htakeEq hlt hget hnextCur hrv' hDBD hRBD hRWH hSelf hDir hRel hFD hFR
      refine {
        noPending := hp
        nonThreadNone := fun b hne => by dsimp only; rw [Function.update_of_ne (hne r pid t)]; exact inv.nonThreadNone b hne
        threadOk := fun r' pid' t' => by
          dsimp only
          by_cases heq : k4Thread r'.val pid'.val t'.val = k4Thread r.val pid.val t.val
          · obtain ⟨hr', hp', ht'⟩ := k4Thread_eq_iff.1 heq
            have : r' = r := Fin.ext hr'; subst this
            have : pid' = pid := Fin.ext hp'; subst this
            have : t' = t := Fin.ext ht'; subst this
            refine ⟨k + 1, rv', hlt, ?_, by rw [Function.update_self]; exact hnextCur, hrv'⟩
            rw [hhist, agentEmissions_append, agentEmissions_issued_self, hem, ← htakeEq]
            exact k4Events_take_succ hlt hget
          · obtain ⟨k', rv0, hkle', hem', hcur', hrv0⟩ := inv.threadOk r' pid' t'
            refine ⟨k', rv0, hkle', ?_, by rw [Function.update_of_ne heq]; exact hcur', hrv0⟩
            rw [hhist, agentEmissions_append, agentEmissions_issued_ne (Ne.symm heq), List.append_nil]
            exact hem'
        histShape := fun o ho => by
          rw [hhist] at ho; simp only [List.mem_append, List.mem_singleton] at ho
          rcases ho with ho | rfl
          · exact inv.histShape o ho
          · exact ⟨hact, r, pid, t, rfl⟩
        directBarrierDone := hDBD
        relayBarrier1Done := hRBD
        relayWaitImpliesHop1 := hRWH
        memSelf := hSelf
        memDirect := hDir
        memRelay := hRel
        memFlagDirect := hFD
        memFlagRelay := hFR
      }
    -- Monotonicity helper for `agentEmissions` length after appending `.issued a em`
    have hlenMono : ∀ (em : Emission) (hhist : final.history = s.history ++ [.issued (k4Thread r.val pid.val t.val) em])
        (b : Agent), (agentEmissions b final.history).length =
          (agentEmissions b s.history).length + (if k4Thread r.val pid.val t.val = b then 1 else 0) := by
      intro em hhist b
      rw [hhist, agentEmissions_append]
      by_cases hba : k4Thread r.val pid.val t.val = b
      · subst hba; rw [agentEmissions_issued_self]; simp
      · rw [agentEmissions_issued_ne hba]; simp [hba]
    have hlenSelf : (agentEmissions (k4Thread r.val pid.val t.val) s.history).length = k := by
      rw [hem, List.length_take, Nat.min_eq_left hkle]
    -- Helper: preserve `directBarrierDone` when `¬ (pid ≠ r ∧ k4IsRelay r pid = false ∧ k = 9)`
    have preserveDBD : ∀ (em : Emission)
        (hhist : final.history = s.history ++ [.issued (k4Thread r.val pid.val t.val) em]),
        (pid = r ∨ k4IsRelay r.val pid.val = Bool.true ∨ k ≠ 9) →
        ∀ r' pid' : Fin 4, pid' ≠ r' → k4IsRelay r'.val pid'.val = Bool.false →
          (∃ u : Fin 4, 9 < (agentEmissions (k4Thread r'.val pid'.val u.val) final.history).length) →
          ∀ v : Fin 4, 8 < (agentEmissions (k4Thread r'.val pid'.val v.val) final.history).length := by
      intro em hhist hguard r' pid' h1 h2 ⟨u, hu⟩ v
      have hu' : 9 < (agentEmissions (k4Thread r'.val pid'.val u.val) s.history).length := by
        rw [hlenMono em hhist] at hu
        by_cases heq : k4Thread r.val pid.val t.val = k4Thread r'.val pid'.val u.val
        · obtain ⟨hr', hp', ht'⟩ := k4Thread_eq_iff.1 heq
          have : r' = r := Fin.ext hr'.symm; subst this
          have : pid' = pid := Fin.ext hp'.symm; subst this
          have : u = t := Fin.ext ht'.symm; subst this
          simp only [↓reduceIte, hlenSelf] at hu ⊢
          rcases hguard with rfl | hrelT | hne9
          · exact absurd rfl h1
          · rw [hrelT] at h2; cases h2
          · omega
        · simp only [heq, ↓reduceIte, Nat.add_zero] at hu; exact hu
      have hv := inv.directBarrierDone r' pid' h1 h2 ⟨u, hu'⟩ v
      rw [hlenMono em hhist]; omega
    -- Helper: preserve `relayBarrier1Done` when `¬ (k4IsRelay r pid = true ∧ k = if t.val = 0 then 2 else 1)`
    have preserveRBD : ∀ (em : Emission)
        (hhist : final.history = s.history ++ [.issued (k4Thread r.val pid.val t.val) em]),
        (k4IsRelay r.val pid.val = Bool.false ∨ k ≠ (if t.val = 0 then 2 else 1)) →
        ∀ r' pid' : Fin 4, k4IsRelay r'.val pid'.val = Bool.true →
          (∃ u : Fin 4, (if u.val = 0 then 2 else 1) < (agentEmissions (k4Thread r'.val pid'.val u.val) final.history).length) →
          ∀ v : Fin 4, (if v.val = 0 then 1 else 0) < (agentEmissions (k4Thread r'.val pid'.val v.val) final.history).length := by
      intro em hhist hguard r' pid' h1 ⟨u, hu⟩ v
      have hu' : (if u.val = 0 then 2 else 1) < (agentEmissions (k4Thread r'.val pid'.val u.val) s.history).length := by
        rw [hlenMono em hhist] at hu
        by_cases heq : k4Thread r.val pid.val t.val = k4Thread r'.val pid'.val u.val
        · obtain ⟨hr', hp', ht'⟩ := k4Thread_eq_iff.1 heq
          have : r' = r := Fin.ext hr'.symm; subst this
          have : pid' = pid := Fin.ext hp'.symm; subst this
          have : u = t := Fin.ext ht'.symm; subst this
          simp only [↓reduceIte, hlenSelf] at hu ⊢
          rcases hguard with hrelF | hneW
          · rw [hrelF] at h1; cases h1
          · omega
        · simp only [heq, ↓reduceIte, Nat.add_zero] at hu; exact hu
      have hv := inv.relayBarrier1Done r' pid' h1 ⟨u, hu'⟩ v
      rw [hlenMono em hhist]; omega
    -- Helper: preserve `relayWaitImpliesHop1` when `¬ (k4IsRelay r pid = true ∧ t.val = 0 ∧ k = 0)`
    have preserveRWH : ∀ (em : Emission)
        (hhist : final.history = s.history ++ [.issued (k4Thread r.val pid.val t.val) em]),
        (k4IsRelay r.val pid.val = Bool.false ∨ t.val ≠ 0 ∨ k ≠ 0) →
        K4FreshFlags init → ∀ r' pid' : Fin 4, k4IsRelay r'.val pid'.val = Bool.true →
          0 < (agentEmissions (k4Thread r'.val pid'.val 0) final.history).length →
          10 < (agentEmissions (k4Thread (k4Seg r'.val pid'.val) r'.val 0) final.history).length := by
      intro em hhist hguard hf r' pid' h1 hpos
      have hpos' : 0 < (agentEmissions (k4Thread r'.val pid'.val 0) s.history).length := by
        rw [hlenMono em hhist] at hpos
        by_cases heq : k4Thread r.val pid.val t.val = k4Thread r'.val pid'.val 0
        · obtain ⟨hr', hp', ht'⟩ := k4Thread_eq_iff.1 heq
          have : r' = r := Fin.ext hr'.symm; subst this
          have : pid' = pid := Fin.ext hp'.symm; subst this
          have ht0 : t = 0 := Fin.ext ht'; subst ht0
          simp only [Fin.val_zero] at hlenSelf
          simp only [Fin.val_zero, ↓reduceIte, hlenSelf] at hpos ⊢
          rcases hguard with hrelF | htne | hne0
          · rw [hrelF] at h1; cases h1
          · exact absurd rfl htne
          · omega
        · simp only [heq, ↓reduceIte, Nat.add_zero] at hpos; exact hpos
      have h10 := inv.relayWaitImpliesHop1 hf r' pid' h1 hpos'
      rw [hlenMono em hhist]; omega
    -- Helper: preserve all 5 `mem*` fields when `final.mem = s.mem` AND firing step is NOT a store
    have preserveMemNoStore : ∀ (em : Emission)
        (hhist : final.history = s.history ++ [.issued (k4Thread r.val pid.val t.val) em])
        (hmemEq : final.mem = s.mem)
        (hnoDir : ∀ j' : Fin 4, pid ≠ r → k4IsRelay r.val pid.val = Bool.false → k ≠ 2 * j'.val + 1)
        (hnoRel : ∀ j' : Fin 4, k4IsRelay r.val pid.val = Bool.true → k ≠ (if t.val = 0 then 3 else 2) + 2 * j'.val + 1)
        (hnoFD : pid ≠ r → k4IsRelay r.val pid.val = Bool.false → t.val = 0 → k ≠ 10)
        (hnoFR : k4IsRelay r.val pid.val = Bool.true → t.val = 0 → k ≠ 13),
        (∀ r' : Fin 4, ∀ off : Fin 16,
          final.mem.cell (bufAddr r'.val (r'.val * 16 + off.val)) = init.cell (bufAddr r'.val (r'.val * 16 + off.val))) ∧
        (∀ src dst : Fin 4, src ≠ dst → k4IsRelay src.val dst.val = Bool.false → ∀ t' j' : Fin 4,
          2 * j'.val + 1 < (agentEmissions (k4Thread src.val dst.val t'.val) final.history).length →
          final.mem.cell (bufAddr dst.val (src.val * 16 + (4 * t'.val + j'.val))) =
            init.cell (bufAddr src.val (src.val * 16 + (4 * t'.val + j'.val)))) ∧
        (K4FreshFlags init → ∀ r' pid' : Fin 4, k4IsRelay r'.val pid'.val = Bool.true → ∀ t' j' : Fin 4,
          (if t'.val = 0 then 3 else 2) + 2 * j'.val + 1 < (agentEmissions (k4Thread r'.val pid'.val t'.val) final.history).length →
          final.mem.cell (bufAddr (k4Peer r'.val pid'.val) (k4Seg r'.val pid'.val * 16 + (4 * t'.val + j'.val))) =
            init.cell (bufAddr (k4Seg r'.val pid'.val) (k4Seg r'.val pid'.val * 16 + (4 * t'.val + j'.val)))) ∧
        (∀ src dst : Fin 4, src ≠ dst → k4IsRelay src.val dst.val = Bool.false →
          final.mem.cell (flagAddr dst.val src.val) =
            if 10 < (agentEmissions (k4Thread src.val dst.val 0) final.history).length then .of .nat 11
            else init.cell (flagAddr dst.val src.val)) ∧
        (∀ r' pid' : Fin 4, k4IsRelay r'.val pid'.val = Bool.true →
          final.mem.cell (flagAddr (k4Peer r'.val pid'.val) (k4Seg r'.val pid'.val)) =
            if 13 < (agentEmissions (k4Thread r'.val pid'.val 0) final.history).length then .of .nat 11
            else init.cell (flagAddr (k4Peer r'.val pid'.val) (k4Seg r'.val pid'.val))) := by
      intro em hhist hmemEq hnoDir hnoRel hnoFD hnoFR
      refine ⟨fun r' off => by rw [hmemEq]; exact inv.memSelf r' off, ?_, ?_, ?_, ?_⟩
      · intro src dst h1 h2 t' j' hlt
        rw [hmemEq]; apply inv.memDirect src dst h1 h2 t' j'
        rw [hlenMono em hhist] at hlt
        by_cases heq : k4Thread r.val pid.val t.val = k4Thread src.val dst.val t'.val
        · obtain ⟨hr', hp', ht'⟩ := k4Thread_eq_iff.1 heq
          have : src = r := Fin.ext hr'.symm; subst this
          have : dst = pid := Fin.ext hp'.symm; subst this
          have : t' = t := Fin.ext ht'.symm; subst this
          simp only [↓reduceIte, hlenSelf] at hlt ⊢
          have hne := hnoDir j' (Ne.symm h1) h2; omega
        · simp only [heq, ↓reduceIte, Nat.add_zero] at hlt; exact hlt
      · intro hf r' pid' h1 t' j' hlt
        rw [hmemEq]; apply inv.memRelay hf r' pid' h1 t' j'
        rw [hlenMono em hhist] at hlt
        by_cases heq : k4Thread r.val pid.val t.val = k4Thread r'.val pid'.val t'.val
        · obtain ⟨hr', hp', ht'⟩ := k4Thread_eq_iff.1 heq
          have : r' = r := Fin.ext hr'.symm; subst this
          have : pid' = pid := Fin.ext hp'.symm; subst this
          have : t' = t := Fin.ext ht'.symm; subst this
          simp only [↓reduceIte, hlenSelf] at hlt ⊢
          have hne := hnoRel j' h1; omega
        · simp only [heq, ↓reduceIte, Nat.add_zero] at hlt; exact hlt
      · intro src dst h1 h2
        rw [hmemEq, inv.memFlagDirect src dst h1 h2, hlenMono em hhist]
        by_cases heq : k4Thread r.val pid.val t.val = k4Thread src.val dst.val 0
        · obtain ⟨hr', hp', ht'⟩ := k4Thread_eq_iff.1 heq
          have : src = r := Fin.ext hr'.symm; subst this
          have : dst = pid := Fin.ext hp'.symm; subst this
          have ht0 : t = 0 := Fin.ext ht'; subst ht0
          simp only [Fin.val_zero] at hlenSelf
          simp only [Fin.val_zero, ↓reduceIte, hlenSelf]
          have hne := hnoFD (Ne.symm h1) h2 rfl
          by_cases h10 : 10 < k <;> simp [h10, show (10 < k + 1) ↔ (10 < k) by omega]
        · simp [heq]
      · intro r' pid' h1
        rw [hmemEq, inv.memFlagRelay r' pid' h1, hlenMono em hhist]
        by_cases heq : k4Thread r.val pid.val t.val = k4Thread r'.val pid'.val 0
        · obtain ⟨hr', hp', ht'⟩ := k4Thread_eq_iff.1 heq
          have : r' = r := Fin.ext hr'.symm; subst this
          have : pid' = pid := Fin.ext hp'.symm; subst this
          have ht0 : t = 0 := Fin.ext ht'; subst ht0
          simp only [Fin.val_zero] at hlenSelf
          simp only [Fin.val_zero, ↓reduceIte, hlenSelf]
          have hne := hnoFR h1 rfl
          by_cases h13 : 13 < k <;> simp [h13, show (13 < k + 1) ↔ (13 < k) by omega]
        · simp [heq]
    -- Helper: extract counter sum bound when a phase barrier wait fires on `k4PhaseObj r pid`
    have waitCounterBound : ∀ (n : Nat) {m' p' v},
        Fire (k4LaunchOf p w) s.toMachine ⟨k4Thread r.val pid.val t.val,
          .wait (k4PhaseObj r.val pid.val) .ge n (.atomic .cta .acquire), .noValue⟩ m' p' v →
        m' = s.mem ∧
        n ≤
          Trace.arrivals s.trace (k4Thread r.val pid.val 0) (k4PhaseObj r.val pid.val) +
          Trace.arrivals s.trace (k4Thread r.val pid.val 1) (k4PhaseObj r.val pid.val) +
          Trace.arrivals s.trace (k4Thread r.val pid.val 2) (k4PhaseObj r.val pid.val) +
          Trace.arrivals s.trace (k4Thread r.val pid.val 3) (k4PhaseObj r.val pid.val) := by
      intro n m' p' v hf
      cases hf with
      | wait _ _ _ _ _ old hread henb =>
        refine ⟨rfl, ?_⟩
        have hinit0 : (k4LaunchOf p w).initialCount = fun _ => 0 := by
          funext c; cases c <;> rfl
        have hread' : Counter.value (fun _ => 0) s.trace (k4PhaseObj r.val pid.val) = old := by
          simpa [Machine.count?, hinit0, k4PhaseObj, SyncCut.phaseObject] using hread
        have hval := k4_counter_value_of_shape inv.histShape
          (fun r' pid' t' => by obtain ⟨k', rv', _, hem', _, _⟩ := inv.threadOk r' pid' t'; exact ⟨k', rv', hem'⟩)
          s.history.length r pid
        simp only [List.take_length] at hval
        change n ≤ old at henb
        rw [← hread'] at henb
        change n ≤ Counter.value (fun _ => 0) (s.history.filterMap Occurrence.event?) (k4PhaseObj r.val pid.val) at henb
        rw [hval] at henb
        exact henb
    -- Dispatch on thread role and `k`
    unfold K4ThreadCursor at hcur
    by_cases hpr : pid = r
    · rcases hpr.symm with rfl
      by_cases htr : t = r
      · rcases htr.symm with rfl
        simp only [↓reduceIte] at hcur
        rcases (show k = 0 ∨ k = 1 ∨ k = 2 ∨ 3 ≤ k by omega) with rfl | rfl | rfl | hge
        · rcases hcur with ⟨_, hEq⟩ | ⟨kf', hEq, hkf⟩
          · rw [atPC] at hEq; cases hEq
          · rw [atPC] at hEq; injection hEq with h1; injection h1 with hH hT hK; subst hK
            obtain ⟨m', p', v, hm, hp', hv, hhist, hp, hf⟩ := fireSingle _ hT hH (fun _ h => by cases h)
            have hmeq : final.mem = s.mem := by rw [hm]; cases hf; rfl
            obtain ⟨hSelf, hDir, hRel, hFD, hFR⟩ := preserveMemNoStore _ hhist hmeq (fun _ h => absurd rfl h) (fun _ h => by simp [k4IsRelay] at h) (fun h => absurd rfl h) (fun h => by simp [k4IsRelay] at h)
            apply rebuild _ rv hhist hp rfl rfl (by simp [k4Events]) (by simp [k4Events])
              (by unfold K4ThreadCursor; simp only [↓reduceIte]; left; obtain ⟨hs, hkf'⟩ := hkf values; exact ⟨hs, by rw [hkf']⟩)
              (fun _ h => by simp [k4IsRelay] at h)
              (preserveDBD _ hhist (Or.inl rfl)) (preserveRBD _ hhist (Or.inl (by simp [k4IsRelay])))
              (preserveRWH _ hhist (Or.inl (by simp [k4IsRelay])))
              hSelf hDir hRel hFD hFR
        · rcases hcur with ⟨_, hEq⟩ | ⟨kf', hEq, hkf⟩
          · rw [atPC] at hEq; cases hEq
          · rw [atPC] at hEq; injection hEq with h1; injection h1 with hH hT hK; subst hK
            obtain ⟨m', p', v, hm, hp', hv, hhist, hp, hf⟩ := fireSingle _ hT hH (fun _ h => by cases h)
            have hmeq : final.mem = s.mem := by rw [hm]; cases hf; rfl
            obtain ⟨hSelf, hDir, hRel, hFD, hFR⟩ := preserveMemNoStore _ hhist hmeq (fun _ h => absurd rfl h) (fun _ h => by simp [k4IsRelay] at h) (fun h => absurd rfl h) (fun h => by simp [k4IsRelay] at h)
            apply rebuild _ rv hhist hp rfl rfl (by simp [k4Events]) (by simp [k4Events])
              (by unfold K4ThreadCursor; simp only [↓reduceIte]; left; obtain ⟨hs, hkf'⟩ := hkf values; exact ⟨hs, by rw [hkf']⟩)
              (fun _ h => by simp [k4IsRelay] at h)
              (preserveDBD _ hhist (Or.inl rfl)) (preserveRBD _ hhist (Or.inl (by simp [k4IsRelay])))
              (preserveRWH _ hhist (Or.inl (by simp [k4IsRelay])))
              hSelf hDir hRel hFD hFR
        · rcases hcur with ⟨_, hEq⟩ | hEq <;> (rw [atPC] at hEq; cases hEq)
        · obtain ⟨m, rfl⟩ : ∃ m, k = m + 3 := ⟨k - 3, by omega⟩; exact False.elim hcur
      · simp only [↓reduceIte, htr] at hcur
        rcases (show k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 ∨ 4 ≤ k by omega) with rfl | rfl | rfl | rfl | hge
        · rcases hcur with ⟨_, hEq⟩ | ⟨kf', hEq, hkf⟩
          · rw [atPC] at hEq; cases hEq
          · rw [atPC] at hEq; injection hEq with h1; injection h1 with hH hT hK; subst hK
            obtain ⟨m', p', v, hm, hp', hv, hhist, hp, hf⟩ := fireSingle _ hT hH (fun _ h => by cases h)
            have hmeq : final.mem = s.mem := by rw [hm]; cases hf; rfl
            obtain ⟨hSelf, hDir, hRel, hFD, hFR⟩ := preserveMemNoStore _ hhist hmeq (fun _ h => absurd rfl h) (fun _ h => by simp [k4IsRelay] at h) (fun h => absurd rfl h) (fun h => by simp [k4IsRelay] at h)
            apply rebuild _ rv hhist hp rfl rfl (by simp [k4Events, htr]) (by simp [k4Events, htr])
              (by unfold K4ThreadCursor; simp only [↓reduceIte, htr]; left; obtain ⟨hs, hkf'⟩ := hkf values; exact ⟨hs, by rw [hkf']⟩)
              (fun _ h => by simp [k4IsRelay] at h)
              (preserveDBD _ hhist (Or.inl rfl)) (preserveRBD _ hhist (Or.inl (by simp [k4IsRelay])))
              (preserveRWH _ hhist (Or.inl (by simp [k4IsRelay])))
              hSelf hDir hRel hFD hFR
        · rcases hcur with ⟨_, hEq⟩ | ⟨kf', hEq, hkf⟩
          · rw [atPC] at hEq; cases hEq
          · rw [atPC] at hEq; injection hEq with h1; injection h1 with hH hT hK; subst hK
            obtain ⟨m', p', v, hm, hp', hv, hhist, hp, hf⟩ := fireSingle _ hT hH (fun _ h => by cases h)
            have hmeq : final.mem = s.mem := by rw [hm]; cases hf; rfl
            obtain ⟨hSelf, hDir, hRel, hFD, hFR⟩ := preserveMemNoStore _ hhist hmeq (fun _ h => absurd rfl h) (fun _ h => by simp [k4IsRelay] at h) (fun h => absurd rfl h) (fun h => by simp [k4IsRelay] at h)
            apply rebuild _ rv hhist hp rfl rfl (by simp [k4Events, htr]) (by simp [k4Events, htr])
              (by unfold K4ThreadCursor; simp only [↓reduceIte, htr]; left; obtain ⟨hs, hkf'⟩ := hkf values; exact ⟨hs, by rw [hkf']⟩)
              (fun _ h => by simp [k4IsRelay] at h)
              (preserveDBD _ hhist (Or.inl rfl)) (preserveRBD _ hhist (Or.inl (by simp [k4IsRelay])))
              (preserveRWH _ hhist (Or.inl (by simp [k4IsRelay])))
              hSelf hDir hRel hFD hFR
        · rcases hcur with ⟨_, hEq⟩ | ⟨kf', hEq, hkf⟩
          · rw [atPC] at hEq; cases hEq
          · rw [atPC] at hEq; injection hEq with h1; injection h1 with hH hT hK; subst hK
            obtain ⟨m', p', v, hm, hp', hv, hhist, hp, hf⟩ := fireSingle _ hT hH (fun _ h => by cases h)
            have hmeq : final.mem = s.mem := by rw [hm]; cases hf; rfl
            obtain ⟨hSelf, hDir, hRel, hFD, hFR⟩ := preserveMemNoStore _ hhist hmeq (fun _ h => absurd rfl h) (fun _ h => by simp [k4IsRelay] at h) (fun h => absurd rfl h) (fun h => by simp [k4IsRelay] at h)
            apply rebuild _ rv hhist hp rfl rfl (by simp [k4Events, htr]) (by simp [k4Events, htr])
              (by unfold K4ThreadCursor; simp only [↓reduceIte, htr]; left; obtain ⟨hs, hkf'⟩ := hkf values; exact ⟨hs, by rw [hkf']⟩)
              (fun _ h => by simp [k4IsRelay] at h)
              (preserveDBD _ hhist (Or.inl rfl)) (preserveRBD _ hhist (Or.inl (by simp [k4IsRelay])))
              (preserveRWH _ hhist (Or.inl (by simp [k4IsRelay])))
              hSelf hDir hRel hFD hFR
        · rcases hcur with ⟨_, hEq⟩ | hEq <;> (rw [atPC] at hEq; cases hEq)
        · obtain ⟨m, rfl⟩ : ∃ m, k = m + 4 := ⟨k - 4, by omega⟩; exact False.elim hcur
    · by_cases hrel : k4IsRelay r.val pid.val = Bool.false
      · -- Direct sender (`pid ≠ r ∧ k4IsRelay r pid = false`)
        simp only [hpr, hrel, ↓reduceIte] at hcur
        have hfireLoad : ∀ (j : Fin 4) (hk : k = 2 * j.val) (nextC : Cursor),
            isWaitingSendLoad (k4Thread r.val pid.val t.val) stScope r pid t j (s.pc (k4Thread r.val pid.val t.val)) →
            let em : Emission := ⟨k4Thread r.val pid.val t.val,
              .access .load (bufAddr r.val (r.val * 16 + (4 * t.val + j.val))) .plain, .noValue⟩
            ∃ (hhist : final.history = s.history ++ [.issued (k4Thread r.val pid.val t.val) em]) (hp : final.pending = []),
              final.mem = s.mem ∧
              let cell := init.cell (bufAddr r.val (r.val * 16 + (4 * t.val + j.val)))
              ((∃ v, PutCut.toScalar cell = some v ∧
                (isReadyCur (k4Thread r.val pid.val t.val) (k4SendPutCur stScope r.val pid.val t.val (2 * j.val + 1) (some v)) (some (.ready (kf values))) ∨
                 isWaitingConst (k4Thread r.val pid.val t.val)
                   ⟨k4Thread r.val pid.val t.val, .access .store (bufAddr pid.val (r.val * 16 + (4 * t.val + j.val))) .plain, .store cell⟩
                   nextC (some (.ready (kf values))))) ∨
               (PutCut.toScalar cell = none ∧ isReadyErr (k4Thread r.val pid.val t.val) (some (.ready (kf values))))) := by
          intro j hk nextC ⟨kf', hEq, hkf⟩
          rw [atPC] at hEq; injection hEq with h1; injection h1 with hH hT hK; subst hK
          obtain ⟨m', p', v, hm, hp', hv, hhist, hp, hf⟩ := fireSingle _ hT hH (fun _ h => by cases h)
          cases hf with
          | load =>
            have hcell : s.mem.cell (bufAddr r.val (r.val * 16 + (4 * t.val + j.val))) =
                init.cell (bufAddr r.val (r.val * 16 + (4 * t.val + j.val))) :=
              inv.memSelf r ⟨4 * t.val + j.val, by omega⟩
            refine ⟨hhist, hp, hm, ?_⟩
            have hkf' := hkf (s.mem.cell (bufAddr r.val (r.val * 16 + (4 * t.val + j.val))))
            rw [hcell] at hkf'
            cases hts : PutCut.toScalar (init.cell (bufAddr r.val (r.val * 16 + (4 * t.val + j.val)))) with
            | none =>
              rw [hts] at hkf'; obtain ⟨e, hs, he⟩ := hkf'
              right; exact ⟨hts, e, hs, by rw [hv, hcell, he]⟩
            | some sv =>
              rw [hts] at hkf'; obtain ⟨hs, he⟩ := hkf'
              left; exact ⟨sv, hts, Or.inl ⟨hs, by rw [hv, hcell, he]⟩⟩
        have hfireStore : ∀ (j : Fin 4) (hk : k = 2 * j.val + 1) (nextC : Cursor)
            (hnextEq : nextC = if j.val + 1 < 4 then k4SendPutCur stScope r.val pid.val t.val (2 * j.val + 2) none
              else k4SendSyncArrCur stScope r.val pid.val t.val),
            let cell := init.cell (bufAddr r.val (r.val * 16 + (4 * t.val + j.val)))
            let em : Emission := ⟨k4Thread r.val pid.val t.val,
              .access .store (bufAddr pid.val (r.val * 16 + (4 * t.val + j.val))) .plain, .store cell⟩
            ((∃ v, PutCut.toScalar cell = some v ∧
              (isReadyCur (k4Thread r.val pid.val t.val) (k4SendPutCur stScope r.val pid.val t.val (2 * j.val + 1) (some v)) (s.pc (k4Thread r.val pid.val t.val)) ∨
               isWaitingConst (k4Thread r.val pid.val t.val) em nextC (s.pc (k4Thread r.val pid.val t.val)))) ∨
             (PutCut.toScalar cell = none ∧ isReadyErr (k4Thread r.val pid.val t.val) (s.pc (k4Thread r.val pid.val t.val)))) →
            K4StateInv stScope waitScope waitSem sm wm init
              { toMachine := final, pc := Function.update s.pc (k4Thread r.val pid.val t.val) (some (.ready (kf values))) } := by
          intro j hk nextC hnextEq cell em hcase
          rcases hcase with ⟨v, hv, ⟨_, hEq⟩ | ⟨kf', hEq, hkf⟩⟩ | ⟨_, e, hs, hEq⟩
          · rw [atPC] at hEq; cases hEq
          · rw [atPC] at hEq; injection hEq with h1; injection h1 with hH hT hK; subst hK
            obtain ⟨m', p', v', hm, hp', hv', hhist, hp, hf⟩ := fireSingle _ hT hH (fun _ h => by cases h)
            dsimp only [em] at hf
            cases hf with
            | store =>
              have hput : final.mem = w.put s.mem (bufAddr pid.val (r.val * 16 + (4 * t.val + j.val)))
                  (init.cell (bufAddr r.val (r.val * 16 + (4 * t.val + j.val)))) := hm
              have hlenLT : k < (k4Events sm wm init rv r pid t).length := by
                subst hk; unfold k4Events; simp only [hpr, hrel, ↓reduceIte]
                by_cases ht0 : t.val = 0 <;> (simp [ht0]; omega)
              have hgetEm : (k4Events sm wm init rv r pid t)[k] =
                  ⟨k4Thread r.val pid.val t.val,
                    .access .store (bufAddr pid.val (r.val * 16 + (4 * t.val + j.val))) .plain,
                    .store (init.cell (bufAddr r.val (r.val * 16 + (4 * t.val + j.val))))⟩ := by
                subst hk; unfold k4Events; simp only [hpr, hrel, ↓reduceIte]
                by_cases ht0 : t.val = 0
                · simp only [ht0, ↓reduceIte]; fin_cases j <;> rfl
                · simp only [ht0, ↓reduceIte]; fin_cases j <;> rfl
              have hnextCur : K4ThreadCursor stScope waitScope waitSem sm wm init rv r pid t (k + 1) (some (.ready (kf values))) := by
                subst hk
                obtain ⟨hs, hkf'⟩ := hkf values
                unfold K4ThreadCursor; simp only [hpr, hrel, ↓reduceIte]
                fin_cases j <;> (simp only [Nat.reduceAdd, Nat.reduceMul, Nat.reduceLT, ↓reduceIte] at hnextEq ⊢; subst hnextEq; left; exact ⟨hs, by rw [hkf']⟩)
              apply rebuild _ rv hhist hp rfl rfl hlenLT hgetEm hnextCur
                (fun _ h => by rw [hrel] at h; cases h)
                (preserveDBD _ hhist (Or.inr (Or.inr (by omega))))
                (preserveRBD _ hhist (Or.inl hrel))
                (preserveRWH _ hhist (Or.inl hrel))
              · intro r' off
                have hne : bufAddr r'.val (r'.val * 16 + off.val) ≠ bufAddr pid.val (r.val * 16 + (4 * t.val + j.val)) := by
                  intro h; rw [bufAddr_eq_iff] at h; have : pid.val ≠ r.val := fun e => hpr (Fin.ext e); omega
                rw [hput, w.read_other _ _ _ _ hne]; exact inv.memSelf r' off
              · intro src dst h1 h2 t' j' hlt
                by_cases heqA : bufAddr dst.val (src.val * 16 + (4 * t'.val + j'.val)) =
                    bufAddr pid.val (r.val * 16 + (4 * t.val + j.val))
                · rw [bufAddr_eq_iff] at heqA
                  have hsrc : src = r := Fin.ext (by omega)
                  have hdst : dst = pid := Fin.ext heqA.1
                  have ht' : t' = t := Fin.ext (by omega)
                  have hj' : j' = j := Fin.ext (by omega)
                  subst hsrc; subst hdst; subst ht'; subst hj'
                  rw [hput, w.read_same]
                · rw [hput, w.read_other _ _ _ _ heqA]
                  apply inv.memDirect src dst h1 h2 t' j'
                  rw [hlenMono _ hhist] at hlt
                  by_cases heqT : k4Thread r.val pid.val t.val = k4Thread src.val dst.val t'.val
                  · obtain ⟨hr', hp', ht'⟩ := k4Thread_eq_iff.1 heqT
                    have : src = r := Fin.ext hr'.symm; subst this
                    have : dst = pid := Fin.ext hp'.symm; subst this
                    have : t' = t := Fin.ext ht'.symm; subst this
                    have hjne : j'.val ≠ j.val := fun e => heqA (by rw [e])
                    simp only [↓reduceIte, hlenSelf] at hlt ⊢; omega
                  · simp only [heqT, ↓reduceIte, Nat.add_zero] at hlt; exact hlt
              · intro hf r' pid' hrel' t' j' hlt
                have hne : bufAddr (k4Peer r'.val pid'.val) (k4Seg r'.val pid'.val * 16 + (4 * t'.val + j'.val)) ≠
                    bufAddr pid.val (r.val * 16 + (4 * t.val + j.val)) := by
                  intro h; rw [bufAddr_eq_iff] at h
                  have hsegEq : k4Seg r'.val pid'.val = r.val := by omega
                  have hprp := (k4_relay_peer_seg_props hrel').1
                  rw [h.1, hsegEq] at hprp
                  rw [k4_isRelay_symm] at hprp; rw [hrel] at hprp; cases hprp
                rw [hput, w.read_other _ _ _ _ hne]
                apply inv.memRelay hf r' pid' hrel' t' j'
                rw [hlenMono _ hhist] at hlt
                have hneT : k4Thread r.val pid.val t.val ≠ k4Thread r'.val pid'.val t'.val := by
                  intro h; obtain ⟨hr', hp', _⟩ := k4Thread_eq_iff.1 h
                  rw [hr', hp', hrel'] at hrel; cases hrel
                simp only [hneT, ↓reduceIte, Nat.add_zero] at hlt; exact hlt
              · intro src dst h1 h2
                rw [hput, w.read_other _ _ _ _ (bufAddr_ne_flagAddr _ _ _ _).symm, inv.memFlagDirect src dst h1 h2, hlenMono _ hhist]
                by_cases heqT : k4Thread r.val pid.val t.val = k4Thread src.val dst.val 0
                · obtain ⟨hr', hp', ht'⟩ := k4Thread_eq_iff.1 heqT
                  have : src = r := Fin.ext hr'.symm; subst this
                  have : dst = pid := Fin.ext hp'.symm; subst this
                  have ht0 : t = 0 := Fin.ext ht'; subst ht0
                  simp only [Fin.val_zero] at hlenSelf
                  simp only [Fin.val_zero, ↓reduceIte, hlenSelf]
                  rw [if_neg (by omega), if_neg (by omega)]
                · simp [heqT]
              · intro r' pid' hrel'
                rw [hput, w.read_other _ _ _ _ (bufAddr_ne_flagAddr _ _ _ _).symm, inv.memFlagRelay r' pid' hrel', hlenMono _ hhist]
                have hneT : k4Thread r.val pid.val t.val ≠ k4Thread r'.val pid'.val 0 := by
                  intro h; obtain ⟨hr', hp', _⟩ := k4Thread_eq_iff.1 h
                  rw [hr', hp', hrel'] at hrel; cases hrel
                simp [hneT]
          · rw [atPC] at hEq; cases hEq
        -- Dispatch direct sender `k = 0..11`
        have hdirLoad : ∀ (j : Fin 4) (hk : k = 2 * j.val),
            let em : Emission := ⟨k4Thread r.val pid.val t.val,
              .access .load (bufAddr r.val (r.val * 16 + (4 * t.val + j.val))) .plain, .noValue⟩
            final.history = s.history ++ [.issued (k4Thread r.val pid.val t.val) em] →
            final.pending = [] → final.mem = s.mem →
            K4ThreadCursor stScope waitScope waitSem sm wm init rv r pid t (k + 1) (some (.ready (kf values))) →
            K4StateInv stScope waitScope waitSem sm wm init
              { toMachine := final, pc := Function.update s.pc (k4Thread r.val pid.val t.val) (some (.ready (kf values))) } := by
          intro j hk em hhist hp hmeq hnc
          obtain ⟨hSelf, hDir, hRel, hFD, hFR⟩ := preserveMemNoStore em hhist hmeq (fun _ _ _ => by omega) (fun _ h => by rw [hrel] at h; cases h) (fun _ _ _ => by omega) (fun h => by rw [hrel] at h; cases h)
          apply rebuild em rv hhist hp rfl rfl
            (by subst hk; unfold k4Events; simp only [hpr, hrel, ↓reduceIte]; by_cases ht0 : t.val = 0 <;> (simp [ht0]; omega))
            (by subst hk; unfold k4Events; simp only [em, hpr, hrel, ↓reduceIte]; by_cases ht0 : t.val = 0 <;> (simp only [ht0, ↓reduceIte]; fin_cases j <;> rfl))
            hnc (fun _ h => by rw [hrel] at h; cases h)
            (preserveDBD em hhist (Or.inr (Or.inr (by omega))))
            (preserveRBD em hhist (Or.inl hrel))
            (preserveRWH em hhist (Or.inl hrel))
            hSelf hDir hRel hFD hFR
        rcases (show k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4 ∨ k = 5 ∨ k = 6 ∨ k = 7 ∨ k = 8 ∨ k = 9 ∨ k = 10 ∨ k = 11 ∨ 12 ≤ k by omega) with
          rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
        · rcases hcur with ⟨_, hEq⟩ | hw
          · rw [atPC] at hEq; cases hEq
          · obtain ⟨hhist, hp, hm, hnc⟩ := hfireLoad 0 rfl _ hw
            exact hdirLoad 0 rfl hhist hp hm (by unfold K4ThreadCursor; simp only [hpr, hrel, ↓reduceIte]; exact hnc)
        · exact hfireStore 0 rfl _ rfl hcur
        · rcases hcur with ⟨_, hEq⟩ | hw
          · rw [atPC] at hEq; cases hEq
          · obtain ⟨hhist, hp, hm, hnc⟩ := hfireLoad 1 rfl _ hw
            exact hdirLoad 1 rfl hhist hp hm (by unfold K4ThreadCursor; simp only [hpr, hrel, ↓reduceIte]; exact hnc)
        · exact hfireStore 1 rfl _ rfl hcur
        · rcases hcur with ⟨_, hEq⟩ | hw
          · rw [atPC] at hEq; cases hEq
          · obtain ⟨hhist, hp, hm, hnc⟩ := hfireLoad 2 rfl _ hw
            exact hdirLoad 2 rfl hhist hp hm (by unfold K4ThreadCursor; simp only [hpr, hrel, ↓reduceIte]; exact hnc)
        · exact hfireStore 2 rfl _ rfl hcur
        · rcases hcur with ⟨_, hEq⟩ | hw
          · rw [atPC] at hEq; cases hEq
          · obtain ⟨hhist, hp, hm, hnc⟩ := hfireLoad 3 rfl _ hw
            exact hdirLoad 3 rfl hhist hp hm (by unfold K4ThreadCursor; simp only [hpr, hrel, ↓reduceIte]; exact hnc)
        · exact hfireStore 3 rfl _ rfl hcur
        · -- `k = 8`: direct sender barrier arrival (`arr0`)
          rcases hcur with ⟨_, hEq⟩ | ⟨kf', hEq, hkf⟩
          · rw [atPC] at hEq; cases hEq
          · rw [atPC] at hEq; injection hEq with h1; injection h1 with hH hT hK; subst hK
            obtain ⟨m', p', v', hm, hp', hv', hhist, hp, hf⟩ := fireSingle _ hT hH (fun _ h => by cases h)
            have hmeq : final.mem = s.mem := by rw [hm]; cases hf; rfl
            obtain ⟨hSelf, hDir, hRel, hFD, hFR⟩ := preserveMemNoStore _ hhist hmeq (fun _ _ _ => by omega) (fun _ h => by rw [hrel] at h; cases h) (fun _ _ _ => by omega) (fun h => by rw [hrel] at h; cases h)
            apply rebuild _ rv hhist hp rfl rfl
              (by unfold k4Events; simp only [hpr, hrel, ↓reduceIte]; by_cases ht0 : t.val = 0 <;> simp [ht0])
              (by unfold k4Events; simp only [hpr, hrel, ↓reduceIte]; by_cases ht0 : t.val = 0 <;> simp [ht0])
              (by unfold K4ThreadCursor; simp only [hpr, hrel, ↓reduceIte]; left; obtain ⟨hs, hkf'⟩ := hkf values; exact ⟨hs, by rw [hkf']⟩)
              (fun _ h => by rw [hrel] at h; cases h)
              (preserveDBD _ hhist (Or.inr (Or.inr (by decide))))
              (preserveRBD _ hhist (Or.inl hrel))
              (preserveRWH _ hhist (Or.inl hrel))
              hSelf hDir hRel hFD hFR
        · -- `k = 9`: direct sender barrier wait (`wt1`, threshold 4) → establishes `directBarrierDone`!
          rcases hcur with ⟨_, hEq⟩ | ⟨kf', hEq, hkf⟩
          · rw [atPC] at hEq; cases hEq
          · rw [atPC] at hEq; injection hEq with h1; injection h1 with hH hT hK; subst hK
            obtain ⟨m', p', v', hm, hp', hv', hhist, hp, hf⟩ := fireSingle _ hT hH (fun _ h => by cases h)
            have hwb := waitCounterBound 4 hf
            have hmeq : final.mem = s.mem := hm.trans hwb.1
            obtain ⟨hSelf, hDir, hRel, hFD, hFR⟩ := preserveMemNoStore _ hhist hmeq (fun _ _ _ => by omega) (fun _ h => by rw [hrel] at h; cases h) (fun _ _ _ => by omega) (fun h => by rw [hrel] at h; cases h)
            have hshS : ∀ o ∈ s.history, match o with | .segment _ _ _ => True | .issued a em => em.actor = a | .delivered .. => False := fun o ho => by
              have hs := inv.histShape o ho; cases o with | segment => trivial | issued => exact hs.1 | delivered => exact False.elim hs
            have harrAll : ∀ v : Fin 4, 8 < (agentEmissions (k4Thread r.val pid.val v.val) s.history).length := by
              have hbound : ∀ u : Fin 4, Trace.arrivals s.trace (k4Thread r.val pid.val u.val) (k4PhaseObj r.val pid.val) =
                  if 8 < (agentEmissions (k4Thread r.val pid.val u.val) s.history).length then 1 else 0 := by
                intro u
                obtain ⟨ku, rvu, hkule, hemu, _, _⟩ := inv.threadOk r pid u
                rw [Machine.trace, arrivals_eq_agentEmissions_countP hshS, hemu, k4Events_arrivals_bound, List.length_take, Nat.min_eq_left hkule]
                simp [hpr, hrel]
              have h0 := hbound 0; have h1 := hbound 1; have h2 := hbound 2; have h3 := hbound 3
              simp only [Fin.val_zero, Fin.val_one, Fin.val_two, show (3 : Fin 4).val = 3 from rfl] at h0 h1 h2 h3
              have hsum := hwb.2
              rw [h0, h1, h2, h3] at hsum
              intro v; fin_cases v <;> (split_ifs at hsum <;> omega)
            have hDBD : ∀ r' pid' : Fin 4, pid' ≠ r' → k4IsRelay r'.val pid'.val = Bool.false →
                (∃ u : Fin 4, 9 < (agentEmissions (k4Thread r'.val pid'.val u.val) final.history).length) →
                ∀ v : Fin 4, 8 < (agentEmissions (k4Thread r'.val pid'.val v.val) final.history).length := by
              intro r' pid' h1 h2 ⟨u, hu⟩ v
              by_cases hcp : r' = r ∧ pid' = pid
              · rcases hcp with ⟨rfl, rfl⟩
                rw [hlenMono _ hhist]; have := harrAll v; omega
              · have hu' : 9 < (agentEmissions (k4Thread r'.val pid'.val u.val) s.history).length := by
                  rw [hlenMono _ hhist] at hu
                  have hneT : k4Thread r.val pid.val t.val ≠ k4Thread r'.val pid'.val u.val := by
                    intro h; obtain ⟨hr', hp', _⟩ := k4Thread_eq_iff.1 h
                    exact hcp ⟨Fin.ext hr'.symm, Fin.ext hp'.symm⟩
                  simp only [hneT, ↓reduceIte, Nat.add_zero] at hu; exact hu
                have hv := inv.directBarrierDone r' pid' h1 h2 ⟨u, hu'⟩ v
                rw [hlenMono _ hhist]; omega
            apply rebuild _ rv hhist hp rfl rfl
              (by unfold k4Events; simp only [hpr, hrel, ↓reduceIte]; by_cases ht0 : t.val = 0 <;> simp [ht0])
              (by unfold k4Events; simp only [hpr, hrel, ↓reduceIte]; by_cases ht0 : t.val = 0 <;> simp [ht0])
              (by unfold K4ThreadCursor; simp only [hpr, hrel, ↓reduceIte]; obtain ⟨hs, hkf'⟩ := hkf values
                  by_cases ht0 : t.val = 0
                  · have htEq : t = 0 := Fin.ext ht0; subst htEq
                    simp only [Fin.val_zero, ↓reduceIte] at hs hkf' ⊢; left; exact ⟨hs, by rw [hkf']⟩
                  · simp only [ht0, ↓reduceIte]; left; exact ⟨hs, by rw [hkf']⟩)
              (fun _ h => by rw [hrel] at h; cases h)
              hDBD (preserveRBD _ hhist (Or.inl hrel)) (preserveRWH _ hhist (Or.inl hrel))
              hSelf hDir hRel hFD hFR
        · -- `k = 10`: direct sender `t = 0` flag store (`flagAddr pid r = 11`)
          by_cases ht0 : t.val = 0
          · have htEq : t = 0 := Fin.ext ht0; subst htEq
            simp only [Fin.val_zero] at hlenSelf
            simp only [Fin.val_zero, ↓reduceIte] at atPC hcur
            rcases hcur with ⟨_, hEq⟩ | ⟨kf', hEq, hkf⟩
            · rw [atPC] at hEq; cases hEq
            · rw [atPC] at hEq; injection hEq with h1; injection h1 with hH hT hK; subst hK
              obtain ⟨m', p', v', hm, hp', hv', hhist, hp, hf⟩ := fireSingle _ hT hH (fun _ h => by cases h)
              cases hf with
              | store =>
                have hput : final.mem = w.put s.mem (flagAddr pid.val r.val) (.of .nat 11) := hm
                apply rebuild _ rv hhist hp rfl rfl
                  (by unfold k4Events; simp [hpr, hrel])
                  (by unfold k4Events; simp [hpr, hrel])
                  (by unfold K4ThreadCursor; simp only [hpr, hrel, Fin.val_zero, ↓reduceIte]; left; obtain ⟨hs, hkf'⟩ := hkf values; exact ⟨hs, by rw [hkf']⟩)
                  (fun _ h => by rw [hrel] at h; cases h)
                  (preserveDBD _ hhist (Or.inr (Or.inr (by decide))))
                  (preserveRBD _ hhist (Or.inl hrel))
                  (preserveRWH _ hhist (Or.inl hrel))
                · intro r' off; rw [hput, w.read_other _ _ _ _ (bufAddr_ne_flagAddr _ _ _ _)]; exact inv.memSelf r' off
                · intro src dst h1 h2 t' j' hlt
                  rw [hput, w.read_other _ _ _ _ (bufAddr_ne_flagAddr _ _ _ _)]
                  apply inv.memDirect src dst h1 h2 t' j'
                  rw [hlenMono _ hhist] at hlt
                  by_cases heqT : k4Thread r.val pid.val 0 = k4Thread src.val dst.val t'.val
                  · obtain ⟨hr', hp', ht'⟩ := k4Thread_eq_iff.1 heqT
                    have : src = r := Fin.ext hr'.symm; subst this
                    have : dst = pid := Fin.ext hp'.symm; subst this
                    have : t' = 0 := Fin.ext ht'.symm; subst this
                    simp only [Fin.val_zero, ↓reduceIte, hlenSelf] at hlt ⊢; omega
                  · simp only [Fin.val_zero, heqT, ↓reduceIte, Nat.add_zero] at hlt; exact hlt
                · intro hf r' pid' hrel' t' j' hlt
                  rw [hput, w.read_other _ _ _ _ (bufAddr_ne_flagAddr _ _ _ _)]
                  apply inv.memRelay hf r' pid' hrel' t' j'
                  rw [hlenMono _ hhist] at hlt
                  have hneT : k4Thread r.val pid.val 0 ≠ k4Thread r'.val pid'.val t'.val := by
                    intro h; obtain ⟨hr', hp', _⟩ := k4Thread_eq_iff.1 h; rw [hr', hp', hrel'] at hrel; cases hrel
                  simp only [Fin.val_zero, hneT, ↓reduceIte, Nat.add_zero] at hlt; exact hlt
                · intro src dst h1 h2
                  by_cases heqF : flagAddr dst.val src.val = flagAddr pid.val r.val
                  · rw [flagAddr_eq_iff] at heqF
                    have : src = r := Fin.ext heqF.2; subst this
                    have : dst = pid := Fin.ext heqF.1; subst this
                    rw [hput, w.read_same, hlenMono _ hhist]
                    simp only [Fin.val_zero, ↓reduceIte, hlenSelf]; rfl
                  · rw [hput, w.read_other _ _ _ _ heqF, inv.memFlagDirect src dst h1 h2, hlenMono _ hhist]
                    have hneT : k4Thread r.val pid.val 0 ≠ k4Thread src.val dst.val 0 := by
                      intro h; obtain ⟨hr', hp', _⟩ := k4Thread_eq_iff.1 h; exact heqF (by rw [hr', hp'])
                    simp [hneT]
                · intro r' pid' hrel'
                  have hneF : flagAddr (k4Peer r'.val pid'.val) (k4Seg r'.val pid'.val) ≠ flagAddr pid.val r.val := by
                    intro h; rw [flagAddr_eq_iff] at h
                    have hprp := (k4_relay_peer_seg_props hrel').1
                    rw [h.1, h.2, k4_isRelay_symm] at hprp; rw [hrel] at hprp; cases hprp
                  rw [hput, w.read_other _ _ _ _ hneF, inv.memFlagRelay r' pid' hrel', hlenMono _ hhist]
                  have hneT : k4Thread r.val pid.val 0 ≠ k4Thread r'.val pid'.val 0 := by
                    intro h; obtain ⟨hr', hp', _⟩ := k4Thread_eq_iff.1 h; rw [hr', hp', hrel'] at hrel; cases hrel
                  simp [hneT]
          · simp only [ht0, ↓reduceIte] at hcur; rcases hcur with ⟨_, hEq⟩ | hEq <;> (rw [atPC] at hEq; cases hEq)
        · by_cases ht0 : t.val = 0
          · have htEq : t = 0 := Fin.ext ht0; subst htEq
            simp only [Fin.val_zero, ↓reduceIte] at atPC hcur
            rcases hcur with ⟨_, hEq⟩ | hEq <;> (rw [atPC] at hEq; cases hEq)
          · simp only [ht0, ↓reduceIte] at hcur
        · obtain ⟨m, rfl⟩ : ∃ m, k = m + 12 := ⟨k - 12, by omega⟩; exact False.elim hcur
      · -- Hop-2 Relay (`k4IsRelay r pid = true`)
        have hrelT : k4IsRelay r.val pid.val = Bool.true := Bool.eq_true_of_not_eq_false hrel
        simp only [hpr, hrel, ↓reduceIte] at hcur
        -- Helper for Hop-2 Relay `put_block` load at `k = (if t.val = 0 then 3 else 2) + 2 * j`
        have hfireRelayLoad : ∀ (j : Fin 4) (hk : k = (if t.val = 0 then 3 else 2) + 2 * j.val),
            isWaitingRelayLoad (k4Thread r.val pid.val t.val) stScope r pid t j (s.pc (k4Thread r.val pid.val t.val)) →
            K4StateInv stScope waitScope waitSem sm wm init
              { toMachine := final, pc := Function.update s.pc (k4Thread r.val pid.val t.val) (some (.ready (kf values))) } := by
          intro j hk ⟨kf', hEq, hkf⟩
          rw [atPC] at hEq; injection hEq with h1; injection h1 with hH hT hK; subst hK
          obtain ⟨m', p', v', hm, hp', hv', hhist, hp, hf⟩ := fireSingle _ hT hH (fun _ h => by cases h)
          cases hf with
          | load =>
            let cell := s.mem.cell (bufAddr r.val (k4Seg r.val pid.val * 16 + (4 * t.val + j.val)))
            let rv' := Function.update rv j cell
            have htakeEq : (k4Events sm wm init rv' r pid t).take k = (k4Events sm wm init rv r pid t).take k := by
              rw [hk]; exact k4Events_take_update_rv sm wm init rv r pid t j cell hrelT
            have hlenLT : k < (k4Events sm wm init rv' r pid t).length := by
              rw [hk]; unfold k4Events; simp only [hpr, hrel, ↓reduceIte]
              by_cases ht0 : t.val = 0 <;> (simp [ht0]; omega)
            have hgetEm : (k4Events sm wm init rv' r pid t)[k] =
                ⟨k4Thread r.val pid.val t.val,
                  .access .load (bufAddr r.val (k4Seg r.val pid.val * 16 + (4 * t.val + j.val))) .plain, .noValue⟩ := by
              subst hk; unfold k4Events; simp only [hpr, hrel, ↓reduceIte]
              by_cases ht0 : t.val = 0
              · simp only [ht0, ↓reduceIte]; fin_cases j <;> rfl
              · simp only [ht0, ↓reduceIte]; fin_cases j <;> rfl
            have hcellFresh : K4FreshFlags init →
                cell = init.cell (bufAddr (k4Seg r.val pid.val) (k4Seg r.val pid.val * 16 + (4 * t.val + j.val))) := by
              intro hf
              have hrb1 := inv.relayBarrier1Done r pid hrelT ⟨t, by rw [hlenSelf, hk]; split_ifs <;> omega⟩ 0
              simp only [Fin.val_zero, ↓reduceIte] at hrb1
              have hhop1 := inv.relayWaitImpliesHop1 hf r pid hrelT (by omega)
              have hd := k4_relay_hop1_is_direct hrelT
              have hdb := inv.directBarrierDone (k4SegFin r pid) r hd.1 hd.2.1 ⟨0, by simpa [k4SegFin] using (by omega : 9 < _)⟩ t
              have hjlt := j.isLt
              exact inv.memDirect (k4SegFin r pid) r hd.2.2 hd.2.1 t j (by have := hdb; omega)
            have hrv' : K4FreshFlags init → k4IsRelay r.val pid.val = Bool.true →
                ∀ j' : Fin 4, (if t.val = 0 then 3 else 2) + 2 * j'.val < k + 1 →
                  rv' j' = init.cell (bufAddr (k4Seg r.val pid.val) (k4Seg r.val pid.val * 16 + (4 * t.val + j'.val))) := by
              intro hf _ j' hj'
              by_cases hjj : j' = j
              · subst hjj; simp only [rv', Function.update_self]; exact hcellFresh hf
              · simp only [rv', Function.update_of_ne hjj]
                apply hrv hf hrelT j'
                have hneV : j'.val ≠ j.val := fun e => hjj (Fin.ext e)
                omega
            have hnc : K4ThreadCursor stScope waitScope waitSem sm wm init rv' r pid t (k + 1) (some (.ready (kf values))) := by
              have hkf' := hkf cell
              unfold K4ThreadCursor; simp only [hpr, hrel, ↓reduceIte]
              by_cases ht0 : t.val = 0
              · have htEq : t = 0 := Fin.ext ht0; subst htEq
                simp only [Fin.val_zero, ↓reduceIte] at hk hkf' ⊢
                rw [hk]
                fin_cases j <;> (
                  simp only [Fin.val_one, Fin.val_two, show (3 : Fin 4).val = 3 from rfl, rv'] at hkf' ⊢
                  cases hts : PutCut.toScalar cell with
                  | none => rw [hts] at hkf'; obtain ⟨e, hs, he⟩ := hkf'; right; exact ⟨hts, e, hs, by rw [hv', he]⟩
                  | some sv => rw [hts] at hkf'; obtain ⟨hs, he⟩ := hkf'; left; exact ⟨sv, hts, Or.inl ⟨hs, by rw [hv', he]⟩⟩)
              · simp only [ht0, ↓reduceIte] at hk hkf' ⊢
                rw [hk]
                fin_cases j <;> (
                  simp only [Fin.val_zero, Fin.val_one, Fin.val_two, show (3 : Fin 4).val = 3 from rfl, rv'] at hkf' ⊢
                  cases hts : PutCut.toScalar cell with
                  | none => rw [hts] at hkf'; obtain ⟨e, hs, he⟩ := hkf'; right; exact ⟨hts, e, hs, by rw [hv', he]⟩
                  | some sv => rw [hts] at hkf'; obtain ⟨hs, he⟩ := hkf'; left; exact ⟨sv, hts, Or.inl ⟨hs, by rw [hv', he]⟩⟩)
            obtain ⟨hSelf, hDir, hRel, hFD, hFR⟩ := preserveMemNoStore _ hhist hm
              (fun _ _ h => by rw [hrelT] at h; cases h)
              (fun j' _ => by split_ifs at hk ⊢ <;> omega)
              (fun _ h _ => by rw [hrelT] at h; cases h)
              (fun _ _ => by split_ifs at hk; omega)
            exact rebuild _ rv' hhist hp rfl htakeEq hlenLT hgetEm hnc hrv'
              (preserveDBD _ hhist (Or.inr (Or.inl hrelT)))
              (preserveRBD _ hhist (Or.inr (by split_ifs at hk ⊢ <;> omega)))
              (preserveRWH _ hhist (Or.inr (Or.inr (by split_ifs at hk <;> omega))))
              hSelf hDir hRel hFD hFR
        -- Helper for Hop-2 Relay `put_block` store at `k = (if t.val = 0 then 3 else 2) + 2 * j + 1`
        have hfireRelayStore : ∀ (j : Fin 4) (hk : k = (if t.val = 0 then 3 else 2) + 2 * j.val + 1)
            (nextC : Cursor)
            (hnextEq : nextC = if j.val + 1 < 4 then k4RelayPutCur stScope r.val pid.val t.val (2 * j.val + 2) none
              else k4RelaySync2ArrCur stScope r.val pid.val t.val),
            let cell := rv j
            let em : Emission := ⟨k4Thread r.val pid.val t.val,
              .access .store (bufAddr (k4Peer r.val pid.val) (k4Seg r.val pid.val * 16 + (4 * t.val + j.val))) .plain, .store cell⟩
            ((∃ v, PutCut.toScalar cell = some v ∧
              (isReadyCur (k4Thread r.val pid.val t.val) (k4RelayPutCur stScope r.val pid.val t.val (2 * j.val + 1) (some v)) (s.pc (k4Thread r.val pid.val t.val)) ∨
               isWaitingConst (k4Thread r.val pid.val t.val) em nextC (s.pc (k4Thread r.val pid.val t.val)))) ∨
             (PutCut.toScalar cell = none ∧ isReadyErr (k4Thread r.val pid.val t.val) (s.pc (k4Thread r.val pid.val t.val)))) →
            K4StateInv stScope waitScope waitSem sm wm init
              { toMachine := final, pc := Function.update s.pc (k4Thread r.val pid.val t.val) (some (.ready (kf values))) } := by
          intro j hk nextC hnextEq cell em hcase
          rcases hcase with ⟨v, hv, ⟨_, hEq⟩ | ⟨kf', hEq, hkf⟩⟩ | ⟨_, e, hs, hEq⟩
          · rw [atPC] at hEq; cases hEq
          · rw [atPC] at hEq; injection hEq with h1; injection h1 with hH hT hK; subst hK
            obtain ⟨m', p', v', hm, hp', hv', hhist, hp, hf⟩ := fireSingle _ hT hH (fun _ h => by cases h)
            dsimp only [em] at hf
            cases hf with
            | store =>
              have hput : final.mem = w.put s.mem (bufAddr (k4Peer r.val pid.val) (k4Seg r.val pid.val * 16 + (4 * t.val + j.val))) (rv j) := hm
              have hlenLT : k < (k4Events sm wm init rv r pid t).length := by
                rw [hk]; unfold k4Events; simp only [hpr, hrel, ↓reduceIte]
                by_cases ht0 : t.val = 0 <;> (simp [ht0]; omega)
              have hgetEm : (k4Events sm wm init rv r pid t)[k] =
                  ⟨k4Thread r.val pid.val t.val,
                    .access .store (bufAddr (k4Peer r.val pid.val) (k4Seg r.val pid.val * 16 + (4 * t.val + j.val))) .plain, .store (rv j)⟩ := by
                subst hk; unfold k4Events; simp only [hpr, hrel, ↓reduceIte]
                by_cases ht0 : t.val = 0
                · simp only [ht0, ↓reduceIte]; fin_cases j <;> rfl
                · simp only [ht0, ↓reduceIte]; fin_cases j <;> rfl
              have hnc : K4ThreadCursor stScope waitScope waitSem sm wm init rv r pid t (k + 1) (some (.ready (kf values))) := by
                obtain ⟨hs, hkf'⟩ := hkf values
                unfold K4ThreadCursor; simp only [hpr, hrel, ↓reduceIte]
                by_cases ht0 : t.val = 0
                · have htEq : t = 0 := Fin.ext ht0; subst htEq
                  simp only [Fin.val_zero, ↓reduceIte] at hk hnextEq hkf' ⊢
                  rw [hk]
                  fin_cases j <;> (simp only [Fin.val_two, show (3 : Fin 4).val = 3 from rfl, Nat.reduceAdd, Nat.reduceMul, Nat.reduceLT, ↓reduceIte] at hnextEq ⊢; subst hnextEq; left; exact ⟨hs, by rw [hkf']⟩)
                · simp only [ht0, ↓reduceIte] at hk hnextEq hkf' ⊢
                  rw [hk]
                  fin_cases j <;> (simp only [Nat.reduceAdd, Nat.reduceMul, Nat.reduceLT, ↓reduceIte] at hnextEq ⊢; subst hnextEq; left; exact ⟨hs, by rw [hkf']⟩)
              apply rebuild _ rv hhist hp rfl rfl hlenLT hgetEm hnc
                (fun hf _ j' hj' => hrv hf hrelT j' (by split_ifs at hk hj' ⊢ <;> omega))
                (preserveDBD _ hhist (Or.inr (Or.inl hrelT)))
                (preserveRBD _ hhist (Or.inr (by split_ifs at hk ⊢ <;> omega)))
                (preserveRWH _ hhist (Or.inr (Or.inr (by split_ifs at hk <;> omega))))
              · intro r' off
                have hne : bufAddr r'.val (r'.val * 16 + off.val) ≠ bufAddr (k4Peer r.val pid.val) (k4Seg r.val pid.val * 16 + (4 * t.val + j.val)) := by
                  intro h; rw [bufAddr_eq_iff] at h
                  have hps := (k4_relay_peer_seg_props hrelT).2.1
                  have : k4Seg r.val pid.val = r'.val := by omega
                  omega
                rw [hput, w.read_other _ _ _ _ hne]; exact inv.memSelf r' off
              · intro src dst h1 h2 t' j' hlt
                have hne : bufAddr dst.val (src.val * 16 + (4 * t'.val + j'.val)) ≠
                    bufAddr (k4Peer r.val pid.val) (k4Seg r.val pid.val * 16 + (4 * t.val + j.val)) := by
                  intro h; rw [bufAddr_eq_iff] at h
                  have hsegEq : src.val = k4Seg r.val pid.val := by omega
                  have hprp := (k4_relay_peer_seg_props hrelT).1
                  rw [← h.1, ← hsegEq, k4_isRelay_symm] at hprp; rw [h2] at hprp; cases hprp
                rw [hput, w.read_other _ _ _ _ hne]
                apply inv.memDirect src dst h1 h2 t' j'
                rw [hlenMono _ hhist] at hlt
                have hneT : k4Thread r.val pid.val t.val ≠ k4Thread src.val dst.val t'.val := by
                  intro h; obtain ⟨hr', hp', _⟩ := k4Thread_eq_iff.1 h; rw [hr', hp', h2] at hrelT; cases hrelT
                simp only [hneT, ↓reduceIte, Nat.add_zero] at hlt; exact hlt
              · intro hf r' pid' hrel' t' j' hlt
                by_cases heqA : bufAddr (k4Peer r'.val pid'.val) (k4Seg r'.val pid'.val * 16 + (4 * t'.val + j'.val)) =
                    bufAddr (k4Peer r.val pid.val) (k4Seg r.val pid.val * 16 + (4 * t.val + j.val))
                · rw [bufAddr_eq_iff] at heqA
                  have hsegEq : k4Seg r'.val pid'.val = k4Seg r.val pid.val := by omega
                  obtain ⟨hr', hp'⟩ := k4_relay_unique hrel' hrelT heqA.1 hsegEq
                  have ht' : t' = t := Fin.ext (by omega)
                  have hj' : j' = j := Fin.ext (by omega)
                  subst r'; subst pid'; subst t'; subst j'
                  rw [hput, w.read_same]
                  exact hrv hf hrelT j (by split_ifs at hk ⊢ <;> omega)
                · rw [hput, w.read_other _ _ _ _ heqA]
                  apply inv.memRelay hf r' pid' hrel' t' j'
                  rw [hlenMono _ hhist] at hlt
                  by_cases heqT : k4Thread r.val pid.val t.val = k4Thread r'.val pid'.val t'.val
                  · obtain ⟨hr', hp', ht'⟩ := k4Thread_eq_iff.1 heqT
                    have : r' = r := Fin.ext hr'.symm; subst this
                    have : pid' = pid := Fin.ext hp'.symm; subst this
                    have : t' = t := Fin.ext ht'.symm; subst this
                    have hjne : j'.val ≠ j.val := fun e => heqA (by rw [e])
                    simp only [↓reduceIte, hlenSelf] at hlt ⊢; split_ifs at hk hlt ⊢ <;> omega
                  · simp only [heqT, ↓reduceIte, Nat.add_zero] at hlt; exact hlt
              · intro src dst h1 h2
                rw [hput, w.read_other _ _ _ _ (bufAddr_ne_flagAddr _ _ _ _).symm, inv.memFlagDirect src dst h1 h2, hlenMono _ hhist]
                have hneT : k4Thread r.val pid.val t.val ≠ k4Thread src.val dst.val 0 := by
                  intro h; obtain ⟨hr', hp', _⟩ := k4Thread_eq_iff.1 h; rw [hr', hp', h2] at hrelT; cases hrelT
                simp [hneT]
              · intro r' pid' hrel'
                rw [hput, w.read_other _ _ _ _ (bufAddr_ne_flagAddr _ _ _ _).symm, inv.memFlagRelay r' pid' hrel', hlenMono _ hhist]
                by_cases heqT : k4Thread r.val pid.val t.val = k4Thread r'.val pid'.val 0
                · obtain ⟨hr', hp', ht'⟩ := k4Thread_eq_iff.1 heqT
                  have : r' = r := Fin.ext hr'.symm; subst this
                  have : pid' = pid := Fin.ext hp'.symm; subst this
                  have ht0 : t = 0 := Fin.ext ht'; subst ht0
                  simp only [Fin.val_zero] at hlenSelf hk
                  simp only [Fin.val_zero, ↓reduceIte, hlenSelf]
                  rw [if_neg (by split_ifs at hk <;> omega), if_neg (by split_ifs at hk <;> omega)]
                · simp [heqT]
          · rw [atPC] at hEq; cases hEq
        -- Helper for Hop-2 Relay Barrier 1 wait (`wt1`, threshold 4) → establishes `relayBarrier1Done`!
        have hfireRelayB1Wait : ∀ (hk : k = if t.val = 0 then 2 else 1),
            isWaitingConst (k4Thread r.val pid.val t.val)
              ⟨k4Thread r.val pid.val t.val, SyncCut.half ⟨r.val, [pid.val]⟩ 4 1, .noValue⟩
              (k4RelayAfterSync1Cur stScope r.val pid.val t.val) (s.pc (k4Thread r.val pid.val t.val)) →
            K4StateInv stScope waitScope waitSem sm wm init
              { toMachine := final, pc := Function.update s.pc (k4Thread r.val pid.val t.val) (some (.ready (kf values))) } := by
          intro hk ⟨kf', hEq, hkf⟩
          rw [atPC] at hEq; injection hEq with h1; injection h1 with hH hT hK; subst hK
          obtain ⟨m', p', v', hm, hp', hv', hhist, hp, hf⟩ := fireSingle _ hT hH (fun _ h => by cases h)
          have hwb := waitCounterBound 4 hf
          have hmeq : final.mem = s.mem := hm.trans hwb.1
          obtain ⟨hSelf, hDir, hRel, hFD, hFR⟩ := preserveMemNoStore _ hhist hmeq
            (fun _ _ h => by rw [hrelT] at h; cases h)
            (fun _ _ => by split_ifs at hk ⊢ <;> omega)
            (fun _ h _ => by rw [hrelT] at h; cases h)
            (fun _ _ => by split_ifs at hk; omega)
          have hshS : ∀ o ∈ s.history, match o with | .segment _ _ _ => True | .issued a em => em.actor = a | .delivered .. => False := fun o ho => by
            have hs := inv.histShape o ho; cases o with | segment => trivial | issued => exact hs.1 | delivered => exact False.elim hs
          have harrAll : ∀ v : Fin 4, (if v.val = 0 then 1 else 0) < (agentEmissions (k4Thread r.val pid.val v.val) s.history).length := by
            by_cases hex : ∃ u : Fin 4, (if u.val = 0 then 2 else 1) < (agentEmissions (k4Thread r.val pid.val u.val) s.history).length
            · exact inv.relayBarrier1Done r pid hrelT hex
            · push Not at hex
              have hbound : ∀ u : Fin 4, Trace.arrivals s.trace (k4Thread r.val pid.val u.val) (k4PhaseObj r.val pid.val) =
                  if (if u.val = 0 then 1 else 0) < (agentEmissions (k4Thread r.val pid.val u.val) s.history).length then 1 else 0 := by
                intro u
                obtain ⟨ku, rvu, hkule, hemu, _, _⟩ := inv.threadOk r pid u
                have hle := hex u
                rw [hemu, List.length_take, Nat.min_eq_left hkule] at hle ⊢
                rw [Machine.trace, arrivals_eq_agentEmissions_countP hshS, hemu, k4Events_arrivals_bound]
                simp only [hpr, hrel, ↓reduceIte]
                by_cases hu0 : u.val = 0
                · simp only [hu0, ↓reduceIte] at hle ⊢
                  by_cases h1 : 1 < ku <;> simp [h1, show ¬(11 < ku) by omega]
                · simp only [hu0, ↓reduceIte] at hle ⊢
                  by_cases h1 : 0 < ku <;> simp [h1, show ¬(10 < ku) by omega]
              have h0 := hbound 0; have h1 := hbound 1; have h2 := hbound 2; have h3 := hbound 3
              simp only [Fin.val_zero, Fin.val_one, Fin.val_two, show (3 : Fin 4).val = 3 from rfl, ↓reduceIte] at h0 h1 h2 h3
              have hsum := hwb.2
              rw [h0, h1, h2, h3] at hsum
              intro v
              fin_cases v <;>
                (simp only [Nat.reduceEqDiff, ↓reduceIte];
                 split_ifs at hsum <;> omega)
          have hRBD : ∀ r' pid' : Fin 4, k4IsRelay r'.val pid'.val = Bool.true →
              (∃ u : Fin 4, (if u.val = 0 then 2 else 1) < (agentEmissions (k4Thread r'.val pid'.val u.val) final.history).length) →
              ∀ v : Fin 4, (if v.val = 0 then 1 else 0) < (agentEmissions (k4Thread r'.val pid'.val v.val) final.history).length := by
            intro r' pid' h1 ⟨u, hu⟩ v
            by_cases hcp : r' = r ∧ pid' = pid
            · rcases hcp with ⟨rfl, rfl⟩; rw [hlenMono _ hhist]; have := harrAll v; omega
            · have hu' : (if u.val = 0 then 2 else 1) < (agentEmissions (k4Thread r'.val pid'.val u.val) s.history).length := by
                rw [hlenMono _ hhist] at hu
                have hneT : k4Thread r.val pid.val t.val ≠ k4Thread r'.val pid'.val u.val := by
                  intro h; obtain ⟨hr', hp', _⟩ := k4Thread_eq_iff.1 h; exact hcp ⟨Fin.ext hr'.symm, Fin.ext hp'.symm⟩
                simp only [hneT, ↓reduceIte, Nat.add_zero] at hu; exact hu
              have hv := inv.relayBarrier1Done r' pid' h1 ⟨u, hu'⟩ v
              rw [hlenMono _ hhist]; omega
          have hnc : K4ThreadCursor stScope waitScope waitSem sm wm init rv r pid t (k + 1) (some (.ready (kf values))) := by
            obtain ⟨hs, hkf'⟩ := hkf values
            unfold K4ThreadCursor; simp only [hpr, hrel, ↓reduceIte]
            by_cases ht0 : t.val = 0
            · have htEq : t = 0 := Fin.ext ht0; subst htEq
              simp only [Fin.val_zero, ↓reduceIte] at hk hkf' ⊢; rw [hk]; left; exact ⟨hs, by rw [hkf']⟩
            · simp only [ht0, ↓reduceIte] at hk hkf' ⊢; rw [hk]; left; exact ⟨hs, by rw [hkf']⟩
          apply rebuild _ rv hhist hp rfl rfl
            (by subst hk; unfold k4Events; simp only [hpr, hrel, ↓reduceIte]; by_cases ht0 : t.val = 0 <;> simp [ht0])
            (by subst hk; unfold k4Events; simp only [hpr, hrel, ↓reduceIte]; by_cases ht0 : t.val = 0 <;> simp [ht0])
            hnc (fun _ _ _ h => by split_ifs at hk h <;> omega)
            (preserveDBD _ hhist (Or.inr (Or.inl hrelT)))
            hRBD
            (preserveRWH _ hhist (Or.inr (Or.inr (by split_ifs at hk <;> omega))))
            hSelf hDir hRel hFD hFR
        -- Helper for Hop-2 Relay non-wait/non-store constant steps (`arr0`, `arr2`, `wt3`)
        have hfireRelayPlain : ∀ (em : Emission) (nextC : Cursor)
            (hact : em.actor = k4Thread r.val pid.val t.val)
            (hni : ∀ tr, em.event ≠ .initiate tr)
            (hnoMem : ∀ m' p' v, Fire (k4LaunchOf p w) s.toMachine em m' p' v → m' = s.mem)
            (hnoB1 : k ≠ if t.val = 0 then 2 else 1)
            (hnoW0 : t.val ≠ 0 ∨ k ≠ 0)
            (hnoSt : ∀ j' : Fin 4, k ≠ (if t.val = 0 then 3 else 2) + 2 * j'.val + 1)
            (hnoF : t.val = 0 → k ≠ 13)
            (hlt : k < (k4Events sm wm init rv r pid t).length)
            (hget : (k4Events sm wm init rv r pid t)[k] = em)
            (hnoLoad : ∀ j' : Fin 4, k ≠ (if t.val = 0 then 3 else 2) + 2 * j'.val)
            (hncOf : ∀ hs, K4ThreadCursor stScope waitScope waitSem sm wm init rv r pid t (k + 1)
              (some (.ready (K4PC.mk (k4Thread r.val pid.val t.val) (.ok nextC) hs)))),
            isWaitingConst (k4Thread r.val pid.val t.val) em nextC (s.pc (k4Thread r.val pid.val t.val)) →
            K4StateInv stScope waitScope waitSem sm wm init
              { toMachine := final, pc := Function.update s.pc (k4Thread r.val pid.val t.val) (some (.ready (kf values))) } := by
          intro em nextC hact hni hnoMem hnoB1 hnoW0 hnoSt hnoF hlt hget hnoLoad hncOf ⟨kf', hEq, hkf⟩
          rw [atPC] at hEq; injection hEq with h1; injection h1 with hH hT hK; subst hK
          obtain ⟨m', p', v', hm, hp', hv', hhist, hp, hf⟩ := fireSingle _ hT hH hni
          have hmeq : final.mem = s.mem := hm.trans (hnoMem m' p' v' hf)
          obtain ⟨hSelf, hDir, hRel, hFD, hFR⟩ := preserveMemNoStore _ hhist hmeq
            (fun _ _ h => by rw [hrelT] at h; cases h) (fun j' _ => hnoSt j')
            (fun _ h _ => by rw [hrelT] at h; cases h) (fun _ ht0 => hnoF ht0)
          obtain ⟨hs, hkf'⟩ := hkf values
          exact rebuild em rv hhist hp hact rfl hlt hget (by rw [hkf']; exact hncOf hs)
            (fun hf _ j' hj' => hrv hf hrelT j' (by have := hnoLoad j'; omega))
            (preserveDBD em hhist (Or.inr (Or.inl hrelT)))
            (preserveRBD em hhist (Or.inr hnoB1))
            (preserveRWH em hhist (Or.inr hnoW0))
            hSelf hDir hRel hFD hFR
        have hnoMemSync : ∀ (ph : Nat) (m' p' v),
            Fire (k4LaunchOf p w) s.toMachine ⟨k4Thread r.val pid.val t.val, SyncCut.half ⟨r.val, [pid.val]⟩ 4 ph, .noValue⟩ m' p' v →
            m' = s.mem := by
          intro ph m' p' v hf
          unfold SyncCut.half SyncCut.phaseObject at hf
          split_ifs at hf <;> (cases hf; rfl)
        by_cases ht0 : t.val = 0
        · have htEq : t = 0 := Fin.ext ht0; subst htEq
          simp only [Fin.val_zero, ↓reduceIte] at hcur atPC hlenSelf hfireRelayLoad hfireRelayStore hfireRelayB1Wait hfireRelayPlain hnoMemSync rebuild hlenMono preserveDBD preserveRBD preserveRWH preserveMemNoStore fireSingle
          rcases (show k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4 ∨ k = 5 ∨ k = 6 ∨ k = 7 ∨ k = 8 ∨ k = 9 ∨ k = 10 ∨ k = 11 ∨ k = 12 ∨ k = 13 ∨ k = 14 ∨ 15 ≤ k by omega) with
            rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
          · -- `k = 0`: Hop-2 Relay `t = 0` `wait_eq(flagAddr r seg, 11, wm)` → establishes `relayWaitImpliesHop1`!
            rcases hcur with ⟨_, hEq⟩ | ⟨kf', hEq, hkf⟩
            · rw [atPC] at hEq; cases hEq
            · rw [atPC] at hEq; injection hEq with h1; injection h1 with hH hT hK; subst hK
              obtain ⟨m', p', v', hm, hp', hv', hhist, hp, hf⟩ := fireSingle _ hT hH (fun _ h => by cases h)
              cases hf with
              | wait _ _ _ _ _ old hread hena =>
                have hmeq : final.mem = s.mem := hm
                obtain ⟨hSelf, hDir, hRel, hFD, hFR⟩ := preserveMemNoStore _ hhist hmeq
                  (fun _ _ h => by rw [hrelT] at h; cases h) (fun _ _ => by omega)
                  (fun _ h _ => by rw [hrelT] at h; cases h) (fun _ _ => by decide)
                have hRWH : K4FreshFlags init → ∀ r' pid' : Fin 4, k4IsRelay r'.val pid'.val = Bool.true →
                    0 < (agentEmissions (k4Thread r'.val pid'.val 0) final.history).length →
                    10 < (agentEmissions (k4Thread (k4Seg r'.val pid'.val) r'.val 0) final.history).length := by
                  intro hfFresh r' pid' h1 hpos
                  by_cases hcp : r' = r ∧ pid' = pid
                  · rcases hcp with ⟨hr', hp'⟩; subst r'; subst pid'
                    have hd := k4_relay_hop1_is_direct hrelT
                    have hfl := inv.memFlagDirect (k4SegFin r pid) r hd.2.2 hd.2.1
                    simp only [Machine.count?, Cmp.holds] at hread hena; subst hena
                    by_cases h10 : 10 < (agentEmissions (k4Thread (k4Seg r.val pid.val) r.val 0) s.history).length
                    · rw [hlenMono _ hhist]; omega
                    · simp only [k4SegFin_val] at hfl
                      have hf0 : init.cell (flagAddr r.val (k4Seg r.val pid.val)) = .of .nat 0 := hfFresh r (k4SegFin r pid) hd.1
                      rw [if_neg h10, hf0] at hfl
                      rw [hfl] at hread; simp [MemCell.readAs, MemCell.of] at hread
                  · have hpos' : 0 < (agentEmissions (k4Thread r'.val pid'.val 0) s.history).length := by
                      rw [hlenMono _ hhist] at hpos
                      have hneT : k4Thread r.val pid.val 0 ≠ k4Thread r'.val pid'.val 0 := by
                        intro h; obtain ⟨hr', hp', _⟩ := k4Thread_eq_iff.1 h; exact hcp ⟨Fin.ext hr'.symm, Fin.ext hp'.symm⟩
                      simp only [hneT, ↓reduceIte, Nat.add_zero] at hpos; exact hpos
                    have h10 := inv.relayWaitImpliesHop1 hfFresh r' pid' h1 hpos'
                    rw [hlenMono _ hhist]; omega
                apply rebuild _ rv hhist hp rfl rfl (by unfold k4Events; simp [hpr, hrel]) (by unfold k4Events; simp [hpr, hrel])
                  (by unfold K4ThreadCursor; simp only [hpr, hrel, Fin.val_zero, ↓reduceIte]; left; obtain ⟨hs, hkf'⟩ := hkf values; exact ⟨hs, by rw [hkf']⟩)
                  (fun _ _ _ h => by omega)
                  (preserveDBD _ hhist (Or.inr (Or.inl hrelT)))
                  (preserveRBD _ hhist (Or.inr (by simp)))
                  hRWH hSelf hDir hRel hFD hFR
          · rcases hcur with ⟨_, hEq⟩ | hw
            · rw [atPC] at hEq; cases hEq
            · exact hfireRelayPlain _ _ rfl (fun _ h => by simp [SyncCut.half] at h) (hnoMemSync 0) (by simp) (Or.inr (by decide)) (fun _ => by omega) (fun _ => by decide)
                (by unfold k4Events; simp [hpr, hrel]) (by unfold k4Events; simp [hpr, hrel]) (fun _ => by omega)
                (fun hs => by unfold K4ThreadCursor; simp only [hpr, hrel, Fin.val_zero, ↓reduceIte]; left; exact ⟨hs, rfl⟩) hw
          · rcases hcur with ⟨_, hEq⟩ | hw
            · rw [atPC] at hEq; cases hEq
            · exact hfireRelayB1Wait (by simp) hw
          · rcases hcur with ⟨_, hEq⟩ | hw
            · rw [atPC] at hEq; cases hEq
            · exact hfireRelayLoad 0 (by simp) hw
          · exact hfireRelayStore 0 (by simp) _ rfl hcur
          · rcases hcur with ⟨_, hEq⟩ | hw
            · rw [atPC] at hEq; cases hEq
            · exact hfireRelayLoad 1 (by simp) hw
          · exact hfireRelayStore 1 (by simp) _ rfl hcur
          · rcases hcur with ⟨_, hEq⟩ | hw
            · rw [atPC] at hEq; cases hEq
            · exact hfireRelayLoad 2 (by simp) hw
          · exact hfireRelayStore 2 (by simp) _ rfl hcur
          · rcases hcur with ⟨_, hEq⟩ | hw
            · rw [atPC] at hEq; cases hEq
            · exact hfireRelayLoad 3 (by simp) hw
          · exact hfireRelayStore 3 (by simp) _ rfl hcur
          · rcases hcur with ⟨_, hEq⟩ | hw
            · rw [atPC] at hEq; cases hEq
            · exact hfireRelayPlain _ _ rfl (fun _ h => by simp [SyncCut.half] at h) (hnoMemSync 2) (by simp) (Or.inr (by decide)) (fun _ => by omega) (fun _ => by decide)
                (by unfold k4Events; simp [hpr, hrel]) (by unfold k4Events; simp [hpr, hrel]) (fun _ => by omega)
                (fun hs => by unfold K4ThreadCursor; simp only [hpr, hrel, Fin.val_zero, ↓reduceIte]; left; exact ⟨hs, rfl⟩) hw
          · rcases hcur with ⟨_, hEq⟩ | hw
            · rw [atPC] at hEq; cases hEq
            · exact hfireRelayPlain _ _ rfl (fun _ h => by simp [SyncCut.half] at h) (hnoMemSync 3) (by simp) (Or.inr (by decide)) (fun _ => by omega) (fun _ => by decide)
                (by unfold k4Events; simp [hpr, hrel]) (by unfold k4Events; simp [hpr, hrel]) (fun _ => by omega)
                (fun hs => by unfold K4ThreadCursor; simp only [hpr, hrel, Fin.val_zero, ↓reduceIte]; left; exact ⟨hs, rfl⟩) hw
          · -- `k = 13`: Hop-2 Relay `t = 0` flag store (`flagAddr peer seg = 11`)!
            rcases hcur with ⟨_, hEq⟩ | ⟨kf', hEq, hkf⟩
            · rw [atPC] at hEq; cases hEq
            · rw [atPC] at hEq; injection hEq with h1; injection h1 with hH hT hK; subst hK
              obtain ⟨m', p', v', hm, hp', hv', hhist, hp, hf⟩ := fireSingle _ hT hH (fun _ h => by cases h)
              cases hf with
              | store =>
                have hput : final.mem = w.put s.mem (flagAddr (k4Peer r.val pid.val) (k4Seg r.val pid.val)) (.of .nat 11) := hm
                apply rebuild _ rv hhist hp rfl rfl (by unfold k4Events; simp [hpr, hrel]) (by unfold k4Events; simp [hpr, hrel])
                  (by unfold K4ThreadCursor; simp only [hpr, hrel, Fin.val_zero, ↓reduceIte]; left; obtain ⟨hs, hkf'⟩ := hkf values; exact ⟨hs, by rw [hkf']⟩)
                  (fun hf _ j' hj' => hrv hf hrelT j' (by simp at hj' ⊢; omega))
                  (preserveDBD _ hhist (Or.inr (Or.inl hrelT)))
                  (preserveRBD _ hhist (Or.inr (by simp)))
                  (preserveRWH _ hhist (Or.inr (Or.inr (by decide))))
                · intro r' off; rw [hput, w.read_other _ _ _ _ (bufAddr_ne_flagAddr _ _ _ _)]; exact inv.memSelf r' off
                · intro src dst h1 h2 t' j' hlt
                  rw [hput, w.read_other _ _ _ _ (bufAddr_ne_flagAddr _ _ _ _)]
                  apply inv.memDirect src dst h1 h2 t' j'
                  rw [hlenMono _ hhist] at hlt
                  have hneT : k4Thread r.val pid.val 0 ≠ k4Thread src.val dst.val t'.val := by
                    intro h; obtain ⟨hr', hp', _⟩ := k4Thread_eq_iff.1 h; rw [hr', hp', h2] at hrelT; cases hrelT
                  simp only [hneT, ↓reduceIte, Nat.add_zero] at hlt; exact hlt
                · intro hf r' pid' hrel' t' j' hlt
                  rw [hput, w.read_other _ _ _ _ (bufAddr_ne_flagAddr _ _ _ _)]
                  apply inv.memRelay hf r' pid' hrel' t' j'
                  rw [hlenMono _ hhist] at hlt
                  by_cases heqT : k4Thread r.val pid.val 0 = k4Thread r'.val pid'.val t'.val
                  · obtain ⟨hr', hp', ht'⟩ := k4Thread_eq_iff.1 heqT
                    have : r' = r := Fin.ext hr'.symm; subst this
                    have : pid' = pid := Fin.ext hp'.symm; subst this
                    have : t' = 0 := Fin.ext ht'.symm; subst this
                    simp only [Fin.val_zero, ↓reduceIte, hlenSelf] at hlt ⊢; omega
                  · simp only [heqT, ↓reduceIte, Nat.add_zero] at hlt; exact hlt
                · intro src dst h1 h2
                  have hneF : flagAddr dst.val src.val ≠ flagAddr (k4Peer r.val pid.val) (k4Seg r.val pid.val) := by
                    intro h; rw [flagAddr_eq_iff] at h
                    have hprp := (k4_relay_peer_seg_props hrelT).1
                    rw [← h.1, ← h.2, k4_isRelay_symm] at hprp; rw [h2] at hprp; cases hprp
                  rw [hput, w.read_other _ _ _ _ hneF, inv.memFlagDirect src dst h1 h2, hlenMono _ hhist]
                  have hneT : k4Thread r.val pid.val 0 ≠ k4Thread src.val dst.val 0 := by
                    intro h; obtain ⟨hr', hp', _⟩ := k4Thread_eq_iff.1 h; rw [hr', hp', h2] at hrelT; cases hrelT
                  simp [hneT]
                · intro r' pid' hrel'
                  by_cases heqF : flagAddr (k4Peer r'.val pid'.val) (k4Seg r'.val pid'.val) = flagAddr (k4Peer r.val pid.val) (k4Seg r.val pid.val)
                  · rw [flagAddr_eq_iff] at heqF
                    obtain ⟨hr', hp'⟩ := k4_relay_unique hrel' hrelT heqF.1 heqF.2
                    subst hr'; subst hp'
                    rw [hput, w.read_same, hlenMono _ hhist]; simp only [↓reduceIte, hlenSelf]; rfl
                  · rw [hput, w.read_other _ _ _ _ heqF, inv.memFlagRelay r' pid' hrel', hlenMono _ hhist]
                    have hneT : k4Thread r.val pid.val 0 ≠ k4Thread r'.val pid'.val 0 := by
                      intro h; obtain ⟨hr', hp', _⟩ := k4Thread_eq_iff.1 h; exact heqF (by rw [hr', hp'])
                    simp [hneT]
          · rcases hcur with ⟨_, hEq⟩ | hEq <;> (rw [atPC] at hEq; cases hEq)
          · obtain ⟨m, rfl⟩ : ∃ m, k = m + 15 := ⟨k - 15, by omega⟩; exact False.elim hcur
        · -- Hop-2 Relay `t ≠ 0`
          simp only [ht0, ↓reduceIte] at hcur
          rcases (show k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4 ∨ k = 5 ∨ k = 6 ∨ k = 7 ∨ k = 8 ∨ k = 9 ∨ k = 10 ∨ k = 11 ∨ k = 12 ∨ 13 ≤ k by omega) with
            rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
          · rcases hcur with ⟨_, hEq⟩ | hw
            · rw [atPC] at hEq; cases hEq
            · exact hfireRelayPlain _ _ rfl (fun _ h => by simp [SyncCut.half] at h) (hnoMemSync 0) (by simp [ht0]) (Or.inl ht0) (fun _ => by rw [if_neg ht0]; omega) (fun h => absurd h ht0)
                (by unfold k4Events; simp [hpr, hrel, ht0]) (by unfold k4Events; simp [hpr, hrel, ht0]) (fun _ => by rw [if_neg ht0]; omega)
                (fun hs => by unfold K4ThreadCursor; simp only [hpr, hrel, ht0, ↓reduceIte]; left; exact ⟨hs, rfl⟩) hw
          · rcases hcur with ⟨_, hEq⟩ | hw
            · rw [atPC] at hEq; cases hEq
            · exact hfireRelayB1Wait (by simp [ht0]) hw
          · rcases hcur with ⟨_, hEq⟩ | hw
            · rw [atPC] at hEq; cases hEq
            · exact hfireRelayLoad 0 (by simp [ht0]) hw
          · exact hfireRelayStore 0 (by simp [ht0]) _ rfl hcur
          · rcases hcur with ⟨_, hEq⟩ | hw
            · rw [atPC] at hEq; cases hEq
            · exact hfireRelayLoad 1 (by simp [ht0]) hw
          · exact hfireRelayStore 1 (by simp [ht0]) _ rfl hcur
          · rcases hcur with ⟨_, hEq⟩ | hw
            · rw [atPC] at hEq; cases hEq
            · exact hfireRelayLoad 2 (by simp [ht0]) hw
          · exact hfireRelayStore 2 (by simp [ht0]) _ rfl hcur
          · rcases hcur with ⟨_, hEq⟩ | hw
            · rw [atPC] at hEq; cases hEq
            · exact hfireRelayLoad 3 (by simp [ht0]) hw
          · exact hfireRelayStore 3 (by simp [ht0]) _ rfl hcur
          · rcases hcur with ⟨_, hEq⟩ | hw
            · rw [atPC] at hEq; cases hEq
            · exact hfireRelayPlain _ _ rfl (fun _ h => by simp [SyncCut.half] at h) (hnoMemSync 2) (by simp [ht0]) (Or.inl ht0) (fun _ => by simp [ht0]; omega) (fun h => absurd h ht0)
                (by unfold k4Events; simp [hpr, hrel, ht0]) (by unfold k4Events; simp [hpr, hrel, ht0]) (fun _ => by simp [ht0]; omega)
                (fun hs => by unfold K4ThreadCursor; simp only [hpr, hrel, ht0, ↓reduceIte]; left; exact ⟨hs, rfl⟩) hw
          · rcases hcur with ⟨_, hEq⟩ | hw
            · rw [atPC] at hEq; cases hEq
            · exact hfireRelayPlain _ _ rfl (fun _ h => by simp [SyncCut.half] at h) (hnoMemSync 3) (by simp [ht0]) (Or.inl ht0) (fun _ => by simp [ht0]; omega) (fun h => absurd h ht0)
                (by unfold k4Events; simp [hpr, hrel, ht0]) (by unfold k4Events; simp [hpr, hrel, ht0]) (fun _ => by simp [ht0]; omega)
                (fun hs => by unfold K4ThreadCursor; simp only [hpr, hrel, ht0, ↓reduceIte]; left; exact ⟨hs, rfl⟩) hw
          · rcases hcur with ⟨_, hEq⟩ | hEq <;> (rw [atPC] at hEq; cases hEq)
          · obtain ⟨m, rfl⟩ : ∃ m, k = m + 13 := ⟨k - 13, by omega⟩; exact False.elim hcur

private theorem k4StateInv_run {p : Program} {stScope waitScope waitSem : String}
    {sm wm : Dist.Mode} (w : CellWrites) (init : DistState)
    (hargs : ∀ r pid t : Fin 4, k4ArgsOf? p r.val pid.val t.val = .ok (k4Args r.val pid.val t.val))
    (hstart : ∀ r pid t : Fin 4, (k4RawLaunchOf p w).start (k4Thread r.val pid.val t.val) =
      some (.ok (k4InitCur stScope waitScope waitSem r.val pid.val t.val)))
    (hmem : (stScope = "sys" ∧ sm = .atomic .sys .release) ∨ (stScope = "gpu" ∧ sm = .atomic .gpu .release))
    (hwait : (waitScope = "sys" ∧ waitSem = "acquire" ∧ wm = .atomic .sys .acquire) ∨
             (waitScope = "gpu" ∧ waitSem = "acquire" ∧ wm = .atomic .gpu .acquire) ∨
             (waitScope = "sys" ∧ waitSem = "volatile" ∧ wm = .plain))
    {cs f} (run : Run (k4LaunchOf p w) ((k4LaunchOf p w).initial init) cs f) :
    K4StateInv stScope waitScope waitSem sm wm init f := by
  suffices ∀ {s}, K4StateInv stScope waitScope waitSem sm wm init s →
      ∀ {cs f}, Run (k4LaunchOf p w) s cs f → K4StateInv stScope waitScope waitSem sm wm init f from
    this (k4StateInv_initial w init hargs hstart) run
  intro s hs cs f r
  induction r with
  | nil => exact hs
  | cons st _ ih => exact ih (k4StateInv_step w init hargs hmem hwait hs st)


/-! ## 6. `SoundLaunch` and `RosterDiscipline` on the Two-Barrier 4-Thread CTA Roster -/

private theorem agentEmissions_take_prefix (a : Agent) (h : History) (n : Nat) :
    agentEmissions a (h.take n) = (agentEmissions a h).take (agentEmissions a (h.take n)).length := by
  have hsplit : h = h.take n ++ h.drop n := (List.take_append_drop n h).symm
  conv_rhs => rw [hsplit, agentEmissions_append]
  simp

private theorem agentEmissions_mem_of_getElem? {a : Agent} {h : History} {idx : Nat} {em : Emission}
    (hidx : h[idx]? = some (.issued a em)) :
    em ∈ agentEmissions a h := by
  simp only [agentEmissions, List.mem_filterMap]
  exact ⟨.issued a em, List.mem_of_getElem? hidx, by simp⟩

private theorem agentEmissions_pos_of_getElem? {a : Agent} {h : History} {idx : Nat} {em : Emission}
    (hidx : h[idx]? = some (.issued a em)) :
    (agentEmissions a (h.take idx)).length < (agentEmissions a h).length ∧
    (agentEmissions a h)[(agentEmissions a (h.take idx)).length]? = some em := by
  have hlt : idx < h.length := (List.getElem?_eq_some_iff.mp hidx).1
  have hget : h[idx] = .issued a em := Option.some.inj (by rw [← List.getElem?_eq_getElem hlt]; exact hidx)
  have hsplit : h = h.take idx ++ .issued a em :: h.drop (idx + 1) := by
    have h1 := (List.take_append_drop idx h).symm
    have h2 := List.drop_eq_getElem_cons hlt
    rw [hget] at h2; rw [h2] at h1; exact h1
  have h1 : agentEmissions a h =
      agentEmissions a (h.take idx) ++ em :: agentEmissions a (h.drop (idx + 1)) := by
    conv_lhs => rw [hsplit]
    rw [agentEmissions_append]; simp [agentEmissions]
  rw [h1]
  refine ⟨by simp, ?_⟩
  rw [List.getElem?_append_right (Nat.le_refl _)]; simp

private theorem agentEmissions_getElem?_exists_index {a : Agent} {h : History} {p : Nat} {em : Emission}
    (hp : (agentEmissions a h)[p]? = some em) :
    ∃ idx, h[idx]? = some (.issued a em) ∧ (agentEmissions a (h.take idx)).length = p := by
  induction h generalizing p with
  | nil => simp [agentEmissions] at hp
  | cons o rest ih =>
    cases o with
    | segment _ _ _ =>
      simp only [agentEmissions, List.filterMap_cons] at hp
      obtain ⟨idx, hidx, hlen⟩ := ih hp
      exact ⟨idx + 1, hidx, by simpa [agentEmissions, List.take_succ_cons] using hlen⟩
    | delivered _ _ _ =>
      simp only [agentEmissions, List.filterMap_cons] at hp
      obtain ⟨idx, hidx, hlen⟩ := ih hp
      exact ⟨idx + 1, hidx, by simpa [agentEmissions, List.take_succ_cons] using hlen⟩
    | issued b e =>
      by_cases hba : b = a
      · subst hba
        simp only [agentEmissions, List.filterMap_cons, ↓reduceIte] at hp
        cases p with
        | zero =>
          simp only [List.getElem?_cons_zero, Option.some.injEq] at hp; subst hp
          exact ⟨0, rfl, rfl⟩
        | succ p' =>
          simp only [List.getElem?_cons_succ] at hp
          obtain ⟨idx, hidx, hlen⟩ := ih hp
          exact ⟨idx + 1, hidx, by simp only [agentEmissions, List.take_succ_cons, List.filterMap_cons, ↓reduceIte, List.length_cons]; exact congrArg (· + 1) hlen⟩
      · simp only [agentEmissions, List.filterMap_cons, hba, ↓reduceIte] at hp
        obtain ⟨idx, hidx, hlen⟩ := ih hp
        exact ⟨idx + 1, hidx, by simp only [agentEmissions, List.take_succ_cons, List.filterMap_cons, hba, ↓reduceIte]; exact hlen⟩

private theorem agentEmissions_mono_index {a : Agent} {h : History} {i j : Nat} {e1 e2 : Emission}
    (_ : h[i]? = some (.issued a e1)) (_ : h[j]? = some (.issued a e2))
    (hlt : (agentEmissions a (h.take i)).length < (agentEmissions a (h.take j)).length) :
    i < j := by
  by_contra hge
  have hle : j ≤ i := Nat.le_of_not_lt hge
  have htake : h.take j = (h.take i).take j := by rw [List.take_take, Nat.min_eq_left hle]
  have hsub : (agentEmissions a (h.take j)).length ≤ (agentEmissions a (h.take i)).length := by
    rw [htake, agentEmissions_take_prefix a (h.take i) j]; simp
  omega

private theorem hb_of_po {l : Launch K4PC} {h : History} {p : Addr} {i j : Nat}
    {x y : Occurrence} {a : Agent}
    (hlt : i < j) (hi : h[i]? = some x) (hj : h[j]? = some y)
    (hpx : x.program? = some a) (hpy : y.program? = some a) :
    HB l h p i j :=
  Relation.TransGen.single ⟨x, y, hi, hj, hlt, Or.inl ⟨a, hpx, hpy⟩⟩

set_option maxHeartbeats 1200000 in
private theorem k4StateInv_rosterDiscipline {p : Program} {stScope waitScope waitSem : String}
    {sm wm : Dist.Mode} {w : CellWrites} {init : DistState} {s : Config K4PC}
    (inv : K4StateInv stScope waitScope waitSem sm wm init s) :
    RosterDiscipline (k4LaunchOf p w) s.trace := by
  have htraceIdx : ∀ (h : History) (pre : Trace) (x : Agent × Event) (post : Trace),
      h.filterMap Occurrence.event? = pre ++ x :: post →
      (∀ o ∈ h, match o with | .segment .. => True | .issued a em => em.actor = a | .delivered .. => False) →
      ∃ idx a em, h[idx]? = some (.issued a em) ∧ x = (a, em.event) ∧
        pre = (h.take idx).filterMap Occurrence.event? := by
    intro h
    induction h with
    | nil => intro pre x post heq _; cases pre <;> simp at heq
    | cons o rest ih =>
      intro pre x post heq hsh
      have ho := hsh o (List.mem_cons_self ..)
      have hrest := fun o' ho' => hsh o' (List.mem_cons_of_mem _ ho')
      cases o with
      | segment _ _ _ =>
        simp only [List.filterMap_cons, Occurrence.event?] at heq
        obtain ⟨idx, a, em, hidx, hx, hpre⟩ := ih pre x post heq hrest
        exact ⟨idx + 1, a, em, hidx, hx, by simpa [List.take_succ_cons, Occurrence.event?] using hpre⟩
      | delivered _ _ _ => exact False.elim ho
      | issued a em =>
        simp only [List.filterMap_cons, Occurrence.event?, ho] at heq
        cases pre with
        | nil =>
          simp only [List.nil_append, List.cons.injEq] at heq
          exact ⟨0, a, em, rfl, heq.1.symm, rfl⟩
        | cons hd tl =>
          simp only [List.cons_append, List.cons.injEq] at heq
          obtain ⟨idx, a', em', hidx, hx, hpre⟩ := ih tl x post heq.2 hrest
          exact ⟨idx + 1, a', em', hidx, hx, by simp [List.take_succ_cons, Occurrence.event?, ho, heq.1, hpre]⟩
  intro pre x post heq c hcBar
  obtain ⟨idx, a, em, hidx, rfl, hpre⟩ := htraceIdx s.history pre x post heq
    (fun o ho => by
      have h := inv.histShape o ho
      cases o with
      | segment _ _ _ => trivial
      | issued _ _ => exact h.1
      | delivered _ _ _ => exact h)
  obtain ⟨hact, r, pid, t, rfl⟩ := inv.histShape _ (List.mem_of_getElem? hidx)
  obtain ⟨k, rv, hkle, hem, _, _⟩ := inv.threadOk r pid t
  obtain ⟨hposLt, hposGet⟩ := agentEmissions_pos_of_getElem? hidx
  obtain ⟨pos, hposDef⟩ : ∃ pos, pos = (agentEmissions (k4Thread r.val pid.val t.val) (s.history.take idx)).length := ⟨_, rfl⟩
  have hpreEm : agentEmissions (k4Thread r.val pid.val t.val) (s.history.take idx) =
      (k4Events sm wm init rv r pid t).take pos := by
    rw [agentEmissions_take_prefix, hem, ← hposDef, List.take_take, Nat.min_eq_left]
    rw [hem, List.length_take, Nat.min_eq_left hkle] at hposLt; omega
  have hposLtK : pos < k := by
    rw [hem, List.length_take, Nat.min_eq_left hkle, ← hposDef] at hposLt; exact hposLt
  have hgetEv : (k4Events sm wm init rv r pid t)[pos]? = some em := by
    rw [← hposDef, hem, List.getElem?_take_of_lt hposLtK] at hposGet; exact hposGet
  have hshTake : ∀ o ∈ s.history.take idx, match o with
      | .segment .. => True | .issued b e => e.actor = b | .delivered .. => False := by
    intro o ho; have h := inv.histShape o (List.mem_of_mem_take ho)
    cases o with | segment _ _ _ => trivial | issued _ _ => exact h.1 | delivered _ _ _ => exact h
  have harrPre : Trace.arrivals pre (k4Thread r.val pid.val t.val) c =
      if c = k4PhaseObj r.val pid.val then
        if pid = r then (if (if t = r then 0 else 1) < pos then 1 else 0)
        else if k4IsRelay r.val pid.val = Bool.false then (if 8 < pos then 1 else 0)
        else
          (if (if t.val = 0 then 1 else 0) < pos then 1 else 0) +
          (if (if t.val = 0 then 11 else 10) < pos then 1 else 0)
      else 0 := by
    rw [hpre, arrivals_eq_agentEmissions_countP hshTake, hpreEm, k4Events_arrivals_bound]
  have hrost : (k4LaunchOf p w).roster (k4PhaseObj r.val pid.val) =
      some [k4Thread r.val pid.val 0, k4Thread r.val pid.val 1, k4Thread r.val pid.val 2, k4Thread r.val pid.val 3] := by
    simp [k4LaunchOf, k4Roster, k4PhaseObj, SyncCut.phaseObject, r.isLt, pid.isLt]
  have hnodup : [k4Thread r.val pid.val 0, k4Thread r.val pid.val 1, k4Thread r.val pid.val 2, k4Thread r.val pid.val 3].Nodup := by
    simp [k4Thread_eq_iff]
  have hmemT : k4Thread r.val pid.val t.val ∈
      [k4Thread r.val pid.val 0, k4Thread r.val pid.val 1, k4Thread r.val pid.val 2, k4Thread r.val pid.val 3] := by
    fin_cases t <;> simp
  have hpreMemOfPos : ∀ (p0 : Nat) (em0 : Emission),
      (agentEmissions (k4Thread r.val pid.val t.val) (s.history.take idx))[p0]? = some em0 →
      (k4Thread r.val pid.val t.val, em0.event) ∈ pre := by
    intro p0 em0 hp0
    obtain ⟨j0, hj0, _⟩ := agentEmissions_getElem?_exists_index hp0
    have hmem0 := List.mem_of_getElem? hj0
    have hact0 := hshTake _ hmem0
    rw [hpre, List.mem_filterMap]
    exact ⟨.issued (k4Thread r.val pid.val t.val) em0, hmem0, by simp [Occurrence.event?, hact0]⟩
  constructor
  · intro b hb hbc
    have hcases : c = k4PhaseObj r.val pid.val ∧
        b = ⟨c, .add, 1, .atomic .cta .release⟩ ∧
        ((pid = r ∧ pos = (if t = r then 0 else 1)) ∨
         (pid ≠ r ∧ k4IsRelay r.val pid.val = Bool.false ∧ pos = 8) ∨
         (pid ≠ r ∧ k4IsRelay r.val pid.val = Bool.true ∧
           (pos = (if t.val = 0 then 1 else 0) ∨ pos = (if t.val = 0 then 11 else 10)))) := by
      have hpos : pos = 0 ∨ pos = 1 ∨ pos = 2 ∨ pos = 3 ∨ pos = 4 ∨ pos = 5 ∨ pos = 6 ∨
          pos = 7 ∨ pos = 8 ∨ pos = 9 ∨ pos = 10 ∨ pos = 11 ∨ pos = 12 ∨ pos = 13 ∨ 14 ≤ pos := by omega
      unfold k4Events at hgetEv
      by_cases h1 : pid = r
      · subst pid
        by_cases h2 : t = r
        · simp only [h2, ↓reduceIte] at hgetEv
          rcases hpos with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
          all_goals try (rw [List.getElem?_eq_none (by simp; omega)] at hgetEv; cases hgetEv)
          all_goals try (simp [SyncCut.half] at hgetEv; done)
          all_goals (simp [SyncCut.half] at hgetEv; subst hgetEv; try (simp [Event.bump?] at hb; done))
          simp [Event.bump?] at hb; subst hb; simp only at hbc; exact ⟨hbc.symm, by rw [hbc], Or.inl ⟨rfl, by simp [h2]⟩⟩
        · simp only [h2, ↓reduceIte] at hgetEv
          rcases hpos with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
          all_goals try (rw [List.getElem?_eq_none (by simp; omega)] at hgetEv; cases hgetEv)
          all_goals try (simp [SyncCut.half] at hgetEv; done)
          all_goals (simp [SyncCut.half] at hgetEv; subst hgetEv; try (simp [Event.bump?] at hb; done))
          simp [Event.bump?] at hb; subst hb; simp only at hbc; exact ⟨hbc.symm, by rw [hbc], Or.inl ⟨rfl, by simp [h2]⟩⟩
      · by_cases hrel : k4IsRelay r.val pid.val = Bool.false
        · by_cases h3 : t.val = 0
          · simp only [h1, hrel, h3, ↓reduceIte] at hgetEv
            rcases hpos with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
            all_goals try (rw [List.getElem?_eq_none (by simp; omega)] at hgetEv; cases hgetEv)
            all_goals try (simp [List.cons_append, List.nil_append, SyncCut.half] at hgetEv; done)
            all_goals (simp [List.cons_append, List.nil_append, SyncCut.half] at hgetEv; subst hgetEv; try (simp [Event.bump?] at hb; done))
            simp [Event.bump?] at hb; subst hb; simp only at hbc; exact ⟨hbc.symm, by rw [hbc], Or.inr (Or.inl ⟨h1, hrel, rfl⟩)⟩
          · simp only [h1, hrel, h3, ↓reduceIte] at hgetEv
            rcases hpos with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
            all_goals try (rw [List.getElem?_eq_none (by simp; omega)] at hgetEv; cases hgetEv)
            all_goals try (simp [List.cons_append, List.nil_append, SyncCut.half] at hgetEv; done)
            all_goals (simp [List.cons_append, List.nil_append, SyncCut.half] at hgetEv; subst hgetEv; try (simp [Event.bump?] at hb; done))
            simp [Event.bump?] at hb; subst hb; simp only at hbc; exact ⟨hbc.symm, by rw [hbc], Or.inr (Or.inl ⟨h1, hrel, rfl⟩)⟩
        · have hrelT : k4IsRelay r.val pid.val = Bool.true := Bool.eq_true_of_not_eq_false hrel
          by_cases h3 : t.val = 0
          · simp only [h1, hrel, h3, ↓reduceIte] at hgetEv
            rcases hpos with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
            all_goals try (rw [List.getElem?_eq_none (by simp; omega)] at hgetEv; cases hgetEv)
            all_goals (simp [List.cons_append, List.nil_append, SyncCut.half] at hgetEv; subst hgetEv; try (simp [Event.bump?] at hb; done))
            · simp [Event.bump?] at hb; subst hb; simp only at hbc; exact ⟨hbc.symm, by rw [hbc], Or.inr (Or.inr ⟨h1, hrelT, Or.inl (by simp [h3])⟩)⟩
            · simp [Event.bump?] at hb; subst hb; simp only at hbc; exact ⟨hbc.symm, by rw [hbc], Or.inr (Or.inr ⟨h1, hrelT, Or.inr (by simp [h3])⟩)⟩
          · simp only [h1, hrel, h3, ↓reduceIte] at hgetEv
            rcases hpos with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
            all_goals try (rw [List.getElem?_eq_none (by simp; omega)] at hgetEv; cases hgetEv)
            all_goals try (simp [List.cons_append, List.nil_append, SyncCut.half] at hgetEv; done)
            all_goals (simp [List.cons_append, List.nil_append, SyncCut.half] at hgetEv; subst hgetEv; try (simp [Event.bump?] at hb; done))
            · simp [Event.bump?] at hb; subst hb; simp only at hbc; exact ⟨hbc.symm, by rw [hbc], Or.inr (Or.inr ⟨h1, hrelT, Or.inl (by simp [h3])⟩)⟩
            · simp [Event.bump?] at hb; subst hb; simp only at hbc; exact ⟨hbc.symm, by rw [hbc], Or.inr (Or.inr ⟨h1, hrelT, Or.inr (by simp [h3])⟩)⟩
    rcases hcases with ⟨rfl, rfl, hcase⟩
    refine ⟨[k4Thread r.val pid.val 0, k4Thread r.val pid.val 1, k4Thread r.val pid.val 2, k4Thread r.val pid.val 3],
      .atomic .cta .release, hrost, hnodup, rfl, hmemT, rfl, ?_⟩
    rcases hcase with ⟨h1, hposEq⟩ | ⟨h1, hrel, hposEq⟩ | ⟨h1, hrelT, hposEq | hposEq⟩
    · left; rw [harrPre, hposEq]; simp [h1]
    · left; rw [harrPre, hposEq]; simp [h1, hrel]
    · left; rw [harrPre, hposEq]; by_cases ht : t.val = 0 <;> simp [h1, hrelT, ht]
    · right
      have harr1 : Trace.arrivals pre (k4Thread r.val pid.val t.val) (k4PhaseObj r.val pid.val) = 1 := by
        rw [harrPre, hposEq]; by_cases ht : t.val = 0 <;> simp [h1, hrelT, ht]
      rw [harr1]
      refine ⟨.atomic .cta .acquire, ?_⟩
      change (k4Thread r.val pid.val t.val, SyncCut.half ⟨r.val, [pid.val]⟩ 4 1) ∈ pre
      apply hpreMemOfPos (if t.val = 0 then 2 else 1) ⟨k4Thread r.val pid.val t.val, SyncCut.half ⟨r.val, [pid.val]⟩ 4 1, .noValue⟩
      rw [hpreEm, hposEq]
      by_cases ht : t.val = 0
      · simp only [ht, ↓reduceIte]
        rw [List.getElem?_take_of_lt (by omega)]
        unfold k4Events; simp [h1, hrelT, ht]
      · simp only [ht, ↓reduceIte]
        rw [List.getElem?_take_of_lt (by omega)]
        unfold k4Events; simp [h1, hrelT, ht]
  · intro cmp n m members hev hrm
    have hcases : c = k4PhaseObj r.val pid.val ∧ cmp = .ge ∧
        ((pid = r ∧ pos = (if t = r then 1 else 2) ∧ n = 4) ∨
         (pid ≠ r ∧ k4IsRelay r.val pid.val = Bool.false ∧ pos = 9 ∧ n = 4) ∨
         (pid ≠ r ∧ k4IsRelay r.val pid.val = Bool.true ∧
           ((pos = (if t.val = 0 then 2 else 1) ∧ n = 4) ∨
            (pos = (if t.val = 0 then 12 else 11) ∧ n = 8)))) := by
      have hpos : pos = 0 ∨ pos = 1 ∨ pos = 2 ∨ pos = 3 ∨ pos = 4 ∨ pos = 5 ∨ pos = 6 ∨
          pos = 7 ∨ pos = 8 ∨ pos = 9 ∨ pos = 10 ∨ pos = 11 ∨ pos = 12 ∨ pos = 13 ∨ 14 ≤ pos := by omega
      unfold k4Events at hgetEv
      by_cases h1 : pid = r
      · subst pid
        by_cases h2 : t = r
        · simp only [h2, ↓reduceIte] at hgetEv
          rcases hpos with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
          all_goals try (rw [List.getElem?_eq_none (by simp; omega)] at hgetEv; cases hgetEv)
          all_goals try (simp [SyncCut.half] at hgetEv; done)
          all_goals (simp [SyncCut.half] at hgetEv; subst hgetEv; try (simp at hev; done))
          simp at hev; rcases hev with ⟨rfl, rfl, rfl, rfl⟩; exact ⟨rfl, rfl, Or.inl ⟨rfl, by simp [h2], rfl⟩⟩
        · simp only [h2, ↓reduceIte] at hgetEv
          rcases hpos with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
          all_goals try (rw [List.getElem?_eq_none (by simp; omega)] at hgetEv; cases hgetEv)
          all_goals try (simp [SyncCut.half] at hgetEv; done)
          all_goals (simp [SyncCut.half] at hgetEv; subst hgetEv; try (simp at hev; done))
          · simp at hev; rcases hev with ⟨rfl, _, _, _⟩; simp [k4LaunchOf, k4Roster] at hrm
          · simp at hev; rcases hev with ⟨rfl, rfl, rfl, rfl⟩; exact ⟨rfl, rfl, Or.inl ⟨rfl, by simp [h2], rfl⟩⟩
      · by_cases hrel : k4IsRelay r.val pid.val = Bool.false
        · by_cases h3 : t.val = 0
          · simp only [h1, hrel, h3, ↓reduceIte] at hgetEv
            rcases hpos with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
            all_goals try (rw [List.getElem?_eq_none (by simp; omega)] at hgetEv; cases hgetEv)
            all_goals try (simp [List.cons_append, List.nil_append, SyncCut.half] at hgetEv; done)
            all_goals (simp [List.cons_append, List.nil_append, SyncCut.half] at hgetEv; subst hgetEv; try (simp at hev; done))
            simp at hev; rcases hev with ⟨rfl, rfl, rfl, rfl⟩; exact ⟨rfl, rfl, Or.inr (Or.inl ⟨h1, hrel, rfl, rfl⟩)⟩
          · simp only [h1, hrel, h3, ↓reduceIte] at hgetEv
            rcases hpos with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
            all_goals try (rw [List.getElem?_eq_none (by simp; omega)] at hgetEv; cases hgetEv)
            all_goals try (simp [List.cons_append, List.nil_append, SyncCut.half] at hgetEv; done)
            all_goals (simp [List.cons_append, List.nil_append, SyncCut.half] at hgetEv; subst hgetEv; try (simp at hev; done))
            simp at hev; rcases hev with ⟨rfl, rfl, rfl, rfl⟩; exact ⟨rfl, rfl, Or.inr (Or.inl ⟨h1, hrel, rfl, rfl⟩)⟩
        · have hrelT : k4IsRelay r.val pid.val = Bool.true := Bool.eq_true_of_not_eq_false hrel
          by_cases h3 : t.val = 0
          · simp only [h1, hrel, h3, ↓reduceIte] at hgetEv
            rcases hpos with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
            all_goals try (rw [List.getElem?_eq_none (by simp; omega)] at hgetEv; cases hgetEv)
            all_goals (simp [List.cons_append, List.nil_append, SyncCut.half] at hgetEv; subst hgetEv; try (simp at hev; done))
            · simp at hev; rcases hev with ⟨rfl, _, _, _⟩; simp [k4LaunchOf, k4Roster] at hrm
            · simp at hev; rcases hev with ⟨rfl, rfl, rfl, rfl⟩; exact ⟨rfl, rfl, Or.inr (Or.inr ⟨h1, hrelT, Or.inl ⟨by simp [h3], rfl⟩⟩)⟩
            · simp at hev; rcases hev with ⟨rfl, rfl, rfl, rfl⟩; exact ⟨rfl, rfl, Or.inr (Or.inr ⟨h1, hrelT, Or.inr ⟨by simp [h3], rfl⟩⟩)⟩
          · simp only [h1, hrel, h3, ↓reduceIte] at hgetEv
            rcases hpos with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
            all_goals try (rw [List.getElem?_eq_none (by simp; omega)] at hgetEv; cases hgetEv)
            all_goals try (simp [List.cons_append, List.nil_append, SyncCut.half] at hgetEv; done)
            all_goals (simp [List.cons_append, List.nil_append, SyncCut.half] at hgetEv; subst hgetEv; try (simp at hev; done))
            · simp at hev; rcases hev with ⟨rfl, rfl, rfl, rfl⟩; exact ⟨rfl, rfl, Or.inr (Or.inr ⟨h1, hrelT, Or.inl ⟨by simp [h3], rfl⟩⟩)⟩
            · simp at hev; rcases hev with ⟨rfl, rfl, rfl, rfl⟩; exact ⟨rfl, rfl, Or.inr (Or.inr ⟨h1, hrelT, Or.inr ⟨by simp [h3], rfl⟩⟩)⟩
    rcases hcases with ⟨rfl, rfl, hcase⟩
    rw [hrost] at hrm; cases hrm
    rcases hcase with ⟨h1, hposEq, rfl⟩ | ⟨h1, hrel, hposEq, rfl⟩ | ⟨h1, hrelT, ⟨hposEq, rfl⟩ | ⟨hposEq, rfl⟩⟩
    · have harr1 : Trace.arrivals pre (k4Thread r.val pid.val t.val) (k4PhaseObj r.val pid.val) = 1 := by
        rw [harrPre, hposEq]; by_cases h2 : t = r <;> simp [h1, h2]
      exact ⟨hmemT, rfl, by rw [harr1]; decide, by simp [harr1]⟩
    · have harr1 : Trace.arrivals pre (k4Thread r.val pid.val t.val) (k4PhaseObj r.val pid.val) = 1 := by
        rw [harrPre, hposEq]; simp [h1, hrel]
      exact ⟨hmemT, rfl, by rw [harr1]; decide, by simp [harr1]⟩
    · have harr1 : Trace.arrivals pre (k4Thread r.val pid.val t.val) (k4PhaseObj r.val pid.val) = 1 := by
        rw [harrPre, hposEq]; by_cases ht : t.val = 0 <;> simp [h1, hrelT, ht]
      exact ⟨hmemT, rfl, by rw [harr1]; decide, by simp [harr1]⟩
    · have harr2 : Trace.arrivals pre (k4Thread r.val pid.val t.val) (k4PhaseObj r.val pid.val) = 2 := by
        rw [harrPre, hposEq]; by_cases ht : t.val = 0 <;> simp [h1, hrelT, ht]
      exact ⟨hmemT, rfl, by rw [harr2]; decide, by simp [harr2]⟩

private theorem k4LaunchOf_soundLaunch {p : Program} (w : CellWrites)
    (hargs : ∀ r pid t : Fin 4, k4ArgsOf? p r.val pid.val t.val = .ok (k4Args r.val pid.val t.val))
    (hstart : ∀ r pid t : Fin 4, (k4RawLaunchOf p w).start (k4Thread r.val pid.val t.val) =
      some (.ok (k4InitCur "sys" "sys" "acquire" r.val pid.val t.val))) :
    SoundLaunch (k4LaunchOf p w) where
  localNext := k4LaunchOf_localNext p w
  footprints := k4LaunchOf_footprints hargs w
  pidLength := k4LaunchOf_pidLength hargs w
  groups := k4LaunchOf_groups p w
  nestedPath := by
    intro init cs f run x hx y hy a hpx hpy
    have inv := k4StateInv_run (stScope := "sys") (waitScope := "sys") (waitSem := "acquire")
      (sm := .atomic .sys .release) (wm := .atomic .sys .acquire) w init
      hargs hstart (Or.inl ⟨rfl, rfl⟩) (Or.inl ⟨rfl, rfl, rfl⟩) run
    have hown : ∀ o ∈ f.history, o.program? = some a → o.owner = a := by
      intro o ho hpo
      have hs := inv.histShape o ho
      cases o with
      | segment b _ _ => simp [Occurrence.program?] at hpo; subst hpo; rfl
      | issued b em => simp [Occurrence.program?] at hpo; subst hpo; exact hs.1
      | delivered _ _ _ => exact False.elim hs
    rw [hown x hx hpx, hown y hy hpy]
    exact Or.inl (by cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf])
  uniqueThreadPath := by
    intro init cs f run x hx y hy c g t hox hoy a b hpx hpy
    have inv := k4StateInv_run (stScope := "sys") (waitScope := "sys") (waitSem := "acquire")
      (sm := .atomic .sys .release) (wm := .atomic .sys .acquire) w init
      hargs hstart (Or.inl ⟨rfl, rfl⟩) (Or.inl ⟨rfl, rfl, rfl⟩) run
    have hown : ∀ o ∈ f.history, ∀ u, o.program? = some u → o.owner = u := by
      intro o ho u hpo
      have hs := inv.histShape o ho
      cases o with
      | segment _ _ _ => simp [Occurrence.program?] at hpo; subst hpo; rfl
      | issued _ _ => simp [Occurrence.program?] at hpo; subst hpo; exact hs.1
      | delivered _ _ _ => exact False.elim hs
    rw [← hown x hx a hpx, hox, ← hoy, hown y hy b hpy]
  rosters := by
    intro init cs f run
    exact k4StateInv_rosterDiscipline (p := p) (k4StateInv_run (stScope := "sys") (waitScope := "sys")
      (waitSem := "acquire") (sm := .atomic .sys .release) (wm := .atomic .sys .acquire) w init
      hargs hstart (Or.inl ⟨rfl, rfl⟩) (Or.inl ⟨rfl, rfl, rfl⟩) run)

/-- **`SoundLaunch` for the shared-frontend K4 launch (`k4Launch w`):**
unconditionally discharges all 7 `SoundLaunch` obligations including multi-round `RosterDiscipline`
on the rostered 4-thread `T.sync_threads()` CTA barriers (including Hop-2 Relay's 2nd barrier round!). -/
theorem k4_soundLaunch (w : CellWrites) : SoundLaunch (k4Launch w) :=
  k4LaunchOf_soundLaunch w k4Args_ofProgram (k4Start_repaired w)


/-! ## 7. S7 AllGather Bridge, 2-Hop Relay `HB`, `DRF`, `NoFault`, and Universal Postcondition -/

/-- S7 functional bridge: `K4Result init s` equals S7 `VeriTile.Dist.allGather` (`world := 4`, `elems := 16`). -/
theorem k4_result_matches_s7_allGather (x : Fin 4 → Fin 16 → Int) (init s : DistState)
    (hin : ∀ r : Fin 4, ∀ k : Fin 16, init.cell (bufAddr r.val (r.val * 16 + k.val)) = .of .int (x r k))
    (hres : K4Result init s) :
    ∀ dst src : Fin 4, ∀ k : Fin 16,
      (s.cell (bufAddr dst.val (src.val * 16 + k.val))).readAs .int = some (x src k) ∧
      ((x src k : ℝ) = allGather (fun r (ik : Fin 1 × Fin 16) => (x r ik.2 : ℝ)) dst
        (finProdFinEquiv (src, (0 : Fin 1)), k)) := by
  intro dst src k
  refine ⟨by rw [hres dst src k, hin src k]; rfl, ?_⟩
  rw [allGather_apply]

/-- Every memory access in a reachable K4 history falls into one of 8 exact access classes. -/
private theorem k4_access_char {stScope waitScope waitSem : String} {sm wm : Dist.Mode}
    {init : DistState} {s : Config K4PC}
    (inv : K4StateInv stScope waitScope waitSem sm wm init s)
    {x : Occurrence} (hx : x ∈ s.history) {p : Addr} {ak : AccessKind} {mode : Dist.Mode}
    (hacc : x.access p ak mode) :
    ∃ r pid t : Fin 4, x.owner = k4Thread r.val pid.val t.val ∧
      x.program? = some (k4Thread r.val pid.val t.val) ∧
      ((((pid = r ∧ t ≠ r ∧ ak = .load ∧ mode = wm ∧ p = flagAddr r.val t.val) ∨
        (pid ≠ r ∧ k4IsRelay r.val pid.val = Bool.false ∧ ak = .load ∧ mode = .plain ∧
          ∃ j : Fin 4, p = bufAddr r.val (r.val * 16 + (4 * t.val + j.val)))) ∨
       ((pid ≠ r ∧ k4IsRelay r.val pid.val = Bool.false ∧ ak = .store ∧ mode = .plain ∧
          ∃ j : Fin 4, p = bufAddr pid.val (r.val * 16 + (4 * t.val + j.val))) ∨
        (pid ≠ r ∧ k4IsRelay r.val pid.val = Bool.false ∧ t.val = 0 ∧ ak = .store ∧ mode = sm ∧
          p = flagAddr pid.val r.val))) ∨
      (((pid ≠ r ∧ k4IsRelay r.val pid.val = Bool.true ∧ t.val = 0 ∧ ak = .load ∧ mode = wm ∧
          p = flagAddr r.val (k4Seg r.val pid.val)) ∨
        (pid ≠ r ∧ k4IsRelay r.val pid.val = Bool.true ∧ ak = .load ∧ mode = .plain ∧
          ∃ j : Fin 4, p = bufAddr r.val (k4Seg r.val pid.val * 16 + (4 * t.val + j.val)))) ∨
       ((pid ≠ r ∧ k4IsRelay r.val pid.val = Bool.true ∧ ak = .store ∧ mode = .plain ∧
          ∃ j : Fin 4, p = bufAddr (k4Peer r.val pid.val) (k4Seg r.val pid.val * 16 + (4 * t.val + j.val))) ∨
        (pid ≠ r ∧ k4IsRelay r.val pid.val = Bool.true ∧ t.val = 0 ∧ ak = .store ∧ mode = sm ∧
          p = flagAddr (k4Peer r.val pid.val) (k4Seg r.val pid.val))))) := by
  have hsh := inv.histShape x hx
  cases x with
  | segment a rd wr =>
    rcases hsh with ⟨rfl, rfl, _⟩
    cases ak <;> cases mode <;> simp [Occurrence.access] at hacc
  | delivered _ _ _ => exact False.elim hsh
  | issued a em =>
    rcases hsh with ⟨hact, r, pid, t, rfl⟩
    refine ⟨r, pid, t, hact, rfl, ?_⟩
    obtain ⟨k, rv, _, hem, _, _⟩ := inv.threadOk r pid t
    have hmem : em ∈ agentEmissions (k4Thread r.val pid.val t.val) s.history := by
      simp only [agentEmissions, List.mem_filterMap]; exact ⟨_, hx, by simp⟩
    rw [hem] at hmem
    have hmem' := List.mem_of_mem_take hmem
    unfold k4Events at hmem'
    by_cases hpr : pid = r
    · by_cases htr : t = r
      · simp only [hpr, htr, ↓reduceIte, List.mem_cons, List.not_mem_nil, or_false] at hmem'
        rcases hmem' with rfl | rfl <;>
          simp [Occurrence.access, SyncCut.half, SyncCut.phaseObject, Event.accesses, Bump.accesses] at hacc
      · simp only [hpr, htr, ↓reduceIte, List.mem_cons, List.not_mem_nil, or_false] at hmem'
        rcases hmem' with rfl | rfl | rfl
        · simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
          rcases hacc with ⟨rfl, rfl, rfl⟩; exact Or.inl (Or.inl (Or.inl ⟨hpr, htr, rfl, rfl, rfl⟩))
        · simp [Occurrence.access, SyncCut.half, SyncCut.phaseObject, Event.accesses, Bump.accesses] at hacc
        · simp [Occurrence.access, SyncCut.half, SyncCut.phaseObject, Event.accesses] at hacc
    · by_cases hrel : k4IsRelay r.val pid.val = Bool.false
      · by_cases ht0 : t.val = 0
        · simp only [hpr, hrel, ht0, ↓reduceIte, List.cons_append, List.nil_append,
            List.mem_cons, List.not_mem_nil, or_false] at hmem'
          rcases hmem' with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
          all_goals try (simp [Occurrence.access, SyncCut.half, SyncCut.phaseObject, Event.accesses, Bump.accesses] at hacc; done)
          all_goals (simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc; rcases hacc with ⟨rfl, rfl, rfl⟩)
          · exact Or.inl (Or.inl (Or.inr ⟨hpr, hrel, rfl, rfl, 0, by rw [ht0]; rfl⟩))
          · exact Or.inl (Or.inr (Or.inl ⟨hpr, hrel, rfl, rfl, 0, by rw [ht0]; rfl⟩))
          · exact Or.inl (Or.inl (Or.inr ⟨hpr, hrel, rfl, rfl, 1, by rw [ht0]; rfl⟩))
          · exact Or.inl (Or.inr (Or.inl ⟨hpr, hrel, rfl, rfl, 1, by rw [ht0]; rfl⟩))
          · exact Or.inl (Or.inl (Or.inr ⟨hpr, hrel, rfl, rfl, 2, by rw [ht0]; rfl⟩))
          · exact Or.inl (Or.inr (Or.inl ⟨hpr, hrel, rfl, rfl, 2, by rw [ht0]; rfl⟩))
          · exact Or.inl (Or.inl (Or.inr ⟨hpr, hrel, rfl, rfl, 3, by rw [ht0]; rfl⟩))
          · exact Or.inl (Or.inr (Or.inl ⟨hpr, hrel, rfl, rfl, 3, by rw [ht0]; rfl⟩))
          · exact Or.inl (Or.inr (Or.inr ⟨hpr, hrel, ht0, rfl, rfl, rfl⟩))
        · simp only [hpr, hrel, ht0, ↓reduceIte, List.cons_append, List.nil_append,
            List.mem_cons, List.not_mem_nil, or_false] at hmem'
          rcases hmem' with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
          all_goals try (simp [Occurrence.access, SyncCut.half, SyncCut.phaseObject, Event.accesses, Bump.accesses] at hacc; done)
          all_goals (simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc; rcases hacc with ⟨rfl, rfl, rfl⟩)
          · exact Or.inl (Or.inl (Or.inr ⟨hpr, hrel, rfl, rfl, 0, rfl⟩))
          · exact Or.inl (Or.inr (Or.inl ⟨hpr, hrel, rfl, rfl, 0, rfl⟩))
          · exact Or.inl (Or.inl (Or.inr ⟨hpr, hrel, rfl, rfl, 1, rfl⟩))
          · exact Or.inl (Or.inr (Or.inl ⟨hpr, hrel, rfl, rfl, 1, rfl⟩))
          · exact Or.inl (Or.inl (Or.inr ⟨hpr, hrel, rfl, rfl, 2, rfl⟩))
          · exact Or.inl (Or.inr (Or.inl ⟨hpr, hrel, rfl, rfl, 2, rfl⟩))
          · exact Or.inl (Or.inl (Or.inr ⟨hpr, hrel, rfl, rfl, 3, rfl⟩))
          · exact Or.inl (Or.inr (Or.inl ⟨hpr, hrel, rfl, rfl, 3, rfl⟩))
      · have hrelT : k4IsRelay r.val pid.val = Bool.true := Bool.eq_true_of_not_eq_false hrel
        by_cases ht0 : t.val = 0
        · simp only [hpr, hrelT, Bool.true_eq_false, ht0, ↓reduceIte] at hmem'
          simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false, or_assoc] at hmem'
          rcases hmem' with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
          all_goals try (simp [Occurrence.access, SyncCut.half, SyncCut.phaseObject, Event.accesses, Bump.accesses] at hacc; done)
          all_goals (simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc; rcases hacc with ⟨rfl, rfl, rfl⟩)
          · exact Or.inr (Or.inl (Or.inl ⟨hpr, hrelT, ht0, rfl, rfl, rfl⟩))
          · exact Or.inr (Or.inl (Or.inr ⟨hpr, hrelT, rfl, rfl, 0, by rw [ht0]⟩))
          · exact Or.inr (Or.inr (Or.inl ⟨hpr, hrelT, rfl, rfl, 0, by rw [ht0]⟩))
          · exact Or.inr (Or.inl (Or.inr ⟨hpr, hrelT, rfl, rfl, 1, by rw [ht0]⟩))
          · exact Or.inr (Or.inr (Or.inl ⟨hpr, hrelT, rfl, rfl, 1, by rw [ht0]⟩))
          · exact Or.inr (Or.inl (Or.inr ⟨hpr, hrelT, rfl, rfl, 2, by rw [ht0]⟩))
          · exact Or.inr (Or.inr (Or.inl ⟨hpr, hrelT, rfl, rfl, 2, by rw [ht0]⟩))
          · exact Or.inr (Or.inl (Or.inr ⟨hpr, hrelT, rfl, rfl, 3, by rw [ht0]⟩))
          · exact Or.inr (Or.inr (Or.inl ⟨hpr, hrelT, rfl, rfl, 3, by rw [ht0]⟩))
          · exact Or.inr (Or.inr (Or.inr ⟨hpr, hrelT, ht0, rfl, rfl, rfl⟩))
        · simp only [hpr, hrelT, Bool.true_eq_false, ht0, ↓reduceIte] at hmem'
          simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false, or_assoc] at hmem'
          rcases hmem' with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
          all_goals try (simp [Occurrence.access, SyncCut.half, SyncCut.phaseObject, Event.accesses, Bump.accesses] at hacc; done)
          all_goals (simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc; rcases hacc with ⟨rfl, rfl, rfl⟩)
          · exact Or.inr (Or.inl (Or.inr ⟨hpr, hrelT, rfl, rfl, 0, rfl⟩))
          · exact Or.inr (Or.inr (Or.inl ⟨hpr, hrelT, rfl, rfl, 0, rfl⟩))
          · exact Or.inr (Or.inl (Or.inr ⟨hpr, hrelT, rfl, rfl, 1, rfl⟩))
          · exact Or.inr (Or.inr (Or.inl ⟨hpr, hrelT, rfl, rfl, 1, rfl⟩))
          · exact Or.inr (Or.inl (Or.inr ⟨hpr, hrelT, rfl, rfl, 2, rfl⟩))
          · exact Or.inr (Or.inr (Or.inl ⟨hpr, hrelT, rfl, rfl, 2, rfl⟩))
          · exact Or.inr (Or.inl (Or.inr ⟨hpr, hrelT, rfl, rfl, 3, rfl⟩))
          · exact Or.inr (Or.inr (Or.inl ⟨hpr, hrelT, rfl, rfl, 3, rfl⟩))

/-- Helper: every `step.fire` in a reachable K4 state has `tl = []` (singleton emissions). -/
private theorem k4StateInv_fire_singleton {stScope waitScope waitSem : String} {sm wm : Dist.Mode}
    {init : DistState} {s : Config K4PC}
    (inv : K4StateInv stScope waitScope waitSem sm wm init s)
    {a : Agent} {h : Emission} {tl : List Emission} {kf : List (Option MemCell) → K4PC}
    (atPC : s.pc a = some (.waiting h tl kf)) : tl = [] := by
  obtain ⟨r', pid', t', rfl⟩ : ∃ r' pid' t' : Fin 4, a = k4Thread r'.val pid'.val t'.val := by
    by_contra hc; push Not at hc; rw [inv.nonThreadNone a hc] at atPC; cases atPC
  obtain ⟨k, rv, _, _, hcur, _⟩ := inv.threadOk r' pid' t'
  unfold K4ThreadCursor at hcur
  have hk : k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4 ∨ k = 5 ∨ k = 6 ∨ k = 7 ∨ k = 8 ∨ k = 9 ∨ k = 10 ∨ k = 11 ∨ k = 12 ∨ k = 13 ∨ k = 14 ∨ 15 ≤ k := by omega
  by_cases h1 : pid' = r'
  · subst pid'
    by_cases h2 : t' = r'
    · subst t'
      simp only [↓reduceIte] at hcur
      rcases hk with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
      all_goals try (rcases Nat.exists_eq_add_of_le' hge with ⟨m, rfl⟩; exact False.elim hcur)
      all_goals try exact False.elim hcur
      all_goals try (rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [atPC] at hc; cases hc <;> rfl))
      rcases hcur with ⟨_, hc⟩ | hc <;> (rw [atPC] at hc; cases hc)
    · simp only [↓reduceIte, h2] at hcur
      rcases hk with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
      all_goals try (rcases Nat.exists_eq_add_of_le' hge with ⟨m, rfl⟩; exact False.elim hcur)
      all_goals try exact False.elim hcur
      all_goals try (rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [atPC] at hc; cases hc <;> rfl))
      rcases hcur with ⟨_, hc⟩ | hc <;> (rw [atPC] at hc; cases hc)
  · by_cases hrel : k4IsRelay r'.val pid'.val = Bool.false
    · simp only [h1, hrel, ↓reduceIte] at hcur
      rcases hk with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
      all_goals try (rcases Nat.exists_eq_add_of_le' hge with ⟨m, rfl⟩; exact False.elim hcur)
      all_goals try exact False.elim hcur
      all_goals try (rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [atPC] at hc; cases hc <;> rfl))
      all_goals try (rcases hcur with ⟨_, _, ⟨_, hc⟩ | ⟨_, hc, _⟩⟩ | ⟨_, _, _, hc⟩ <;> (rw [atPC] at hc; cases hc <;> rfl))
      · by_cases ht0 : t'.val = 0
        · have htEq : t' = 0 := Fin.ext ht0; subst htEq
          simp only [Fin.val_zero, ↓reduceIte] at atPC hcur
          rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [atPC] at hc; cases hc <;> rfl)
        · simp only [ht0, ↓reduceIte] at hcur
          rcases hcur with ⟨_, hc⟩ | hc <;> (rw [atPC] at hc; cases hc)
      · by_cases ht0 : t'.val = 0
        · have htEq : t' = 0 := Fin.ext ht0; subst htEq
          simp only [Fin.val_zero, ↓reduceIte] at atPC hcur
          rcases hcur with ⟨_, hc⟩ | hc <;> (rw [atPC] at hc; cases hc)
        · simp only [ht0, ↓reduceIte] at hcur
    · by_cases ht0 : t'.val = 0
      · have htEq : t' = 0 := Fin.ext ht0; subst htEq
        simp only [h1, hrel, Fin.val_zero, ↓reduceIte] at atPC hcur
        rcases hk with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
        all_goals try (rcases Nat.exists_eq_add_of_le' hge with ⟨m, rfl⟩; exact False.elim hcur)
        all_goals try (rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [atPC] at hc; cases hc <;> rfl))
        all_goals try (rcases hcur with ⟨_, _, ⟨_, hc⟩ | ⟨_, hc, _⟩⟩ | ⟨_, _, _, hc⟩ <;> (rw [atPC] at hc; cases hc <;> rfl))
        rcases hcur with ⟨_, hc⟩ | hc <;> (rw [atPC] at hc; cases hc)
      · simp only [h1, hrel, ht0, ↓reduceIte] at hcur
        rcases hk with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
        all_goals try (rcases Nat.exists_eq_add_of_le' hge with ⟨m, rfl⟩; exact False.elim hcur)
        all_goals try exact False.elim hcur
        all_goals try (rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [atPC] at hc; cases hc <;> rfl))
        all_goals try (rcases hcur with ⟨_, _, ⟨_, hc⟩ | ⟨_, hc, _⟩⟩ | ⟨_, _, _, hc⟩ <;> (rw [atPC] at hc; cases hc <;> rfl))
        rcases hcur with ⟨_, hc⟩ | hc <;> (rw [atPC] at hc; cases hc)

/-- Run-induction helper: on every reachable K4 history from `K4FreshFlags init`, whenever a
Hop-2 Relay thread `(r, pid, 0)` issues `wait_eq(flagAddr r seg, 11)` at `jW`, the corresponding
Hop-1 Direct Sender `(seg, r, 0)` issued its `sys.release` store at some `iRel < jW`. -/
private theorem k4_relay_wait_implies_earlier_hop1_release (w : CellWrites) (init : DistState)
    (hfresh : K4FreshFlags init)
    {cs f} (run : Run (k4Launch w) ((k4Launch w).initial init) cs f)
    {r pid : Fin 4} (hrel : k4IsRelay r.val pid.val = Bool.true)
    {jW : Nat}
    (hjW : f.history[jW]? = some (.issued (k4Thread r.val pid.val 0)
      ⟨k4Thread r.val pid.val 0, .wait (.word (flagAddr r.val (k4Seg r.val pid.val))) .eq 11 (.atomic .sys .acquire), .noValue⟩)) :
    ∃ iRel < jW, f.history[iRel]? = some (.issued (k4Thread (k4Seg r.val pid.val) r.val 0)
      ⟨k4Thread (k4Seg r.val pid.val) r.val 0,
       .access .store (flagAddr r.val (k4Seg r.val pid.val)) (.atomic .sys .release),
       .store (.of .nat 11)⟩) := by
  have hsegP := k4_relay_hop1_is_direct hrel
  suffices ∀ {s : Config K4PC} {cs f}, Run (k4Launch w) s cs f →
      K4StateInv "sys" "sys" "acquire" (.atomic .sys .release) (.atomic .sys .acquire) init s →
      (∀ j' < s.history.length,
        s.history[j']? = some (.issued (k4Thread r.val pid.val 0)
          ⟨k4Thread r.val pid.val 0, .wait (.word (flagAddr r.val (k4Seg r.val pid.val))) .eq 11 (.atomic .sys .acquire), .noValue⟩) →
        ∃ iRel < j', s.history[iRel]? = some (.issued (k4Thread (k4Seg r.val pid.val) r.val 0)
          ⟨k4Thread (k4Seg r.val pid.val) r.val 0,
           .access .store (flagAddr r.val (k4Seg r.val pid.val)) (.atomic .sys .release),
           .store (.of .nat 11)⟩)) →
      ∀ j' < f.history.length,
        f.history[j']? = some (.issued (k4Thread r.val pid.val 0)
          ⟨k4Thread r.val pid.val 0, .wait (.word (flagAddr r.val (k4Seg r.val pid.val))) .eq 11 (.atomic .sys .acquire), .noValue⟩) →
        ∃ iRel < j', f.history[iRel]? = some (.issued (k4Thread (k4Seg r.val pid.val) r.val 0)
          ⟨k4Thread (k4Seg r.val pid.val) r.val 0,
           .access .store (flagAddr r.val (k4Seg r.val pid.val)) (.atomic .sys .release),
           .store (.of .nat 11)⟩) by
    exact this run (k4StateInv_initial w init k4Args_ofProgram (k4Start_repaired w))
      (fun j' hlt _ => by simp [Launch.initial] at hlt) jW (List.getElem?_eq_some_iff.mp hjW).1 hjW
  intro s cs f rRun
  induction rRun with
  | nil => intro _ hprev; exact hprev
  | @cons s t u ch rest st _ ih =>
    intro hs hprev
    have htInv := k4StateInv_step w init k4Args_ofProgram (Or.inl ⟨rfl, rfl⟩) (Or.inl ⟨rfl, rfl, rfl⟩) hs st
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
      have hsing : tl = [] := k4StateInv_fire_singleton hs atPC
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
              have hfl := hs.memFlagDirect (k4SegFin r pid) r hsegP.2.2 hsegP.2.1
              simp only [k4SegFin_val, Machine.count?, Cmp.holds] at hfl hread hena
              subst hena
              by_cases h10 : 10 < (agentEmissions (k4Thread (k4Seg r.val pid.val) r.val 0) s.history).length
              · obtain ⟨k, rv, hkle, hem, _, _⟩ := hs.threadOk (k4SegFin r pid) r 0
                simp only [k4SegFin_val, Fin.val_zero] at hem
                have hget10 : (agentEmissions (k4Thread (k4Seg r.val pid.val) r.val 0) s.history)[10]? =
                    some ⟨k4Thread (k4Seg r.val pid.val) r.val 0,
                      .access .store (flagAddr r.val (k4Seg r.val pid.val)) (.atomic .sys .release),
                      .store (.of .nat 11)⟩ := by
                  rw [hem, List.getElem?_take_of_lt (by rw [hem, List.length_take, Nat.min_eq_left hkle] at h10; exact h10)]
                  have hdirS : k4IsRelay (k4Seg r.val pid.val) r.val = Bool.false := by simpa [k4SegFin_val] using hsegP.2.1
                  unfold k4Events
                  simp only [hsegP.1, k4SegFin_val, hdirS, Fin.val_zero, ↓reduceIte]
                  rfl
                obtain ⟨iRel, hiRel, _⟩ := agentEmissions_getElem?_exists_index hget10
                have hiLt : iRel < s.history.length := (List.getElem?_eq_some_iff.mp hiRel).1
                exact ⟨iRel, hiLt, by rw [List.getElem?_append_left hiLt]; exact hiRel⟩
              · have hf0 : init.cell (flagAddr r.val (k4Seg r.val pid.val)) = .of .nat 0 := hfresh r (k4SegFin r pid) hsegP.1
                rw [if_neg h10, hf0] at hfl
                rw [hfl] at hread; simp [MemCell.readAs, MemCell.of] at hread

/-- Run-induction helper: on every reachable K4 history, whenever a thread in CTA `(r, pid)`
issues its round-1 CTA barrier wait (`SyncCut.half ⟨r, [pid]⟩ 4 1`) at index `jBW`, the CTA phase
counter `k4PhaseObj r pid` already had value `≥ 4` in `f.history.take jBW` (so every thread
`u : Fin 4` of CTA `(r, pid)` already issued its round-1 arrival `arr0` strictly before `jBW`!). -/
private theorem k4_b1_wait_implies_counter_ge4 (w : CellWrites) (init : DistState)
    {cs f} (run : Run (k4Launch w) ((k4Launch w).initial init) cs f)
    {r pid t : Fin 4} {jBW : Nat}
    (hjBW : f.history[jBW]? = some (.issued (k4Thread r.val pid.val t.val)
      ⟨k4Thread r.val pid.val t.val, SyncCut.half ⟨r.val, [pid.val]⟩ 4 1, .noValue⟩)) :
    4 ≤ Counter.value (fun _ => 0) ((f.history.take jBW).filterMap Occurrence.event?) (k4PhaseObj r.val pid.val) := by
  suffices ∀ {s : Config K4PC} {cs f}, Run (k4Launch w) s cs f →
      K4StateInv "sys" "sys" "acquire" (.atomic .sys .release) (.atomic .sys .acquire) init s →
      (∀ j' < s.history.length,
        s.history[j']? = some (.issued (k4Thread r.val pid.val t.val)
          ⟨k4Thread r.val pid.val t.val, SyncCut.half ⟨r.val, [pid.val]⟩ 4 1, .noValue⟩) →
        4 ≤ Counter.value (fun _ => 0) ((s.history.take j').filterMap Occurrence.event?) (k4PhaseObj r.val pid.val)) →
      ∀ j' < f.history.length,
        f.history[j']? = some (.issued (k4Thread r.val pid.val t.val)
          ⟨k4Thread r.val pid.val t.val, SyncCut.half ⟨r.val, [pid.val]⟩ 4 1, .noValue⟩) →
        4 ≤ Counter.value (fun _ => 0) ((f.history.take j').filterMap Occurrence.event?) (k4PhaseObj r.val pid.val) by
    exact this run (k4StateInv_initial w init k4Args_ofProgram (k4Start_repaired w))
      (fun j' hlt _ => by simp [Launch.initial] at hlt) jBW (List.getElem?_eq_some_iff.mp hjBW).1 hjBW
  intro s cs f rRun
  induction rRun with
  | nil => intro _ hprev; exact hprev
  | @cons s t' u ch rest st _ ih =>
    intro hs hprev
    have htInv := k4StateInv_step w init k4Args_ofProgram (Or.inl ⟨rfl, rfl⟩) (Or.inl ⟨rfl, rfl, rfl⟩) hs st
    apply ih htInv
    intro j' hlt' hj'
    cases st with
    | @deliver pre _ _ _ _ out => rw [hs.noPending] at out; cases pre <;> simp at out
    | segment =>
      by_cases hltS : j' < s.history.length
      · rw [List.getElem?_append_left hltS] at hj'
        rw [List.take_append_of_le_length (Nat.le_of_lt hltS)]
        exact hprev j' hltS hj'
      · simp only [List.length_append, List.length_singleton] at hlt'
        have hjeq : j' = s.history.length := by omega
        subst hjeq; rw [List.getElem?_append_right (Nat.le_refl _)] at hj'; simp at hj'
    | @fire a h tl kf fin vals atPC _ events =>
      have hsing : tl = [] := k4StateInv_fire_singleton hs atPC
      subst hsing
      cases events with
      | cons _ _ _ hf rest' =>
        cases rest' with
        | nil =>
          by_cases hltS : j' < s.history.length
          · rw [List.getElem?_append_left hltS] at hj'
            rw [List.take_append_of_le_length (Nat.le_of_lt hltS)]
            exact hprev j' hltS hj'
          · simp only [List.length_append, List.length_singleton] at hlt'
            have hjeq : j' = s.history.length := by omega
            subst hjeq
            rw [List.getElem?_append_right (Nat.le_refl _)] at hj'
            simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq, Occurrence.issued.injEq] at hj'
            rcases hj' with ⟨rfl, rfl⟩
            rw [List.take_append_of_le_length (Nat.le_refl _), List.take_length]
            dsimp [SyncCut.half, SyncCut.phaseObject] at hf
            cases hf with
            | wait _ _ _ _ _ old hread hena =>
              simp only [Machine.count?, Cmp.holds, k4Launch, k4LaunchOf,
                Option.some.injEq] at hread hena
              subst hread
              simpa [k4PhaseObj, SyncCut.phaseObject, Machine.trace] using hena

/-- Helper: given a CTA `(r, pid)` whose round-1 barrier wait (`SyncCut.half ⟨r, [pid]⟩ 4 1`)
by thread `tWait` occurs at `jBW` in a reachable K4 history (where `r, pid` is either a Direct
Sender or a Hop-2 Relay CTA), any thread `tArr`'s round-1 arrival (`SyncCut.half ⟨r, [pid]⟩ 4 0`)
happens strictly before `jBW` and forms a valid 4-thread CTA `RoundEdge` to `jBW`! -/
private theorem k4_round1_edge_before_wait (w : CellWrites) (init : DistState)
    {cs f} (run : Run (k4Launch w) ((k4Launch w).initial init) cs f)
    {r pid tArr tWait : Fin 4} (hpr : pid ≠ r)
    {jBW : Nat}
    (hjBW : f.history[jBW]? = some (.issued (k4Thread r.val pid.val tWait.val)
      ⟨k4Thread r.val pid.val tWait.val, SyncCut.half ⟨r.val, [pid.val]⟩ 4 1, .noValue⟩))
    (pCell : Addr) :
    ∃ iArr < jBW,
      f.history[iArr]? = some (.issued (k4Thread r.val pid.val tArr.val)
        ⟨k4Thread r.val pid.val tArr.val, SyncCut.half ⟨r.val, [pid.val]⟩ 4 0, .noValue⟩) ∧
      (agentEmissions (k4Thread r.val pid.val tArr.val) (f.history.take iArr)).length =
        (if k4IsRelay r.val pid.val = Bool.false then 8 else if tArr.val = 0 then 1 else 0) ∧
      HB (k4Launch w) f.history pCell iArr jBW := by
  have inv := k4StateInv_run (stScope := "sys") (waitScope := "sys") (waitSem := "acquire")
    (sm := .atomic .sys .release) (wm := .atomic .sys .acquire) w init
    k4Args_ofProgram (k4Start_repaired w) (Or.inl ⟨rfl, rfl⟩) (Or.inl ⟨rfl, rfl, rfl⟩) run
  have hge4 := k4_b1_wait_implies_counter_ge4 w init run hjBW
  have hshTake : ∀ o ∈ f.history.take jBW, match o with
      | .segment .. => True | .issued a em => em.actor = a | .delivered .. => False := by
    intro o ho; have h := inv.histShape o (List.mem_of_mem_take ho)
    cases o with | segment _ _ _ => trivial | issued _ _ => exact h.1 | delivered _ _ _ => exact h
  have hcntSum := k4_counter_value_of_shape inv.histShape
    (fun r' p' t' => by obtain ⟨k', rv', _, hem', _, _⟩ := inv.threadOk r' p' t'; exact ⟨k', rv', hem'⟩)
    jBW r pid
  rw [hcntSum] at hge4
  -- Every thread `u : Fin 4` of CTA `(r, pid)` has at most 1 arrival before `jBW`!
  -- Wait: in Hop-2 Relay, could a thread reach arrival #2 before `jBW`?
  -- No! To emit arrival #2, a thread must first pass `wt1` (which needs counter ≥ 4).
  -- Actually, even simpler: before `jBW`, could SOME thread `u` have 2 arrivals? Only if the counter
  -- ALREADY reached 4 before `u`'s `wt1`, which STILL means EVERY thread already had ≥ 1 arrival!
  -- Let's prove directly: for ANY `u : Fin 4`, `1 ≤ Trace.arrivals tr (k4Thread r pid u) c`!
  -- Wait: if `u` had 2 arrivals in `f.history.take jBW`, then `u` passed `wt1` at some `j' < jBW`,
  -- and at the EARLIEST `wt1` in `f.history.take jBW` (or by well-founded induction on `jBW`!),
  -- NO thread has passed `wt1` before that earliest `wt1`, so every thread has ≤ 1 arrival there,
  -- hence every thread has ≥ 1 arrival before `jBW`!
  have hallArr : ∀ u : Fin 4,
      1 ≤ Trace.arrivals ((f.history.take jBW).filterMap Occurrence.event?) (k4Thread r.val pid.val u.val) (k4PhaseObj r.val pid.val) := by
    -- Strong induction on `jBW` over ALL `wt1` occurrences in CTA `(r, pid)`!
    suffices ∀ (n : Nat), ∀ (tw : Fin 4),
        f.history[n]? = some (.issued (k4Thread r.val pid.val tw.val)
          ⟨k4Thread r.val pid.val tw.val, SyncCut.half ⟨r.val, [pid.val]⟩ 4 1, .noValue⟩) →
        ∀ u : Fin 4, 1 ≤ Trace.arrivals ((f.history.take n).filterMap Occurrence.event?)
          (k4Thread r.val pid.val u.val) (k4PhaseObj r.val pid.val) from
      this jBW tWait hjBW
    intro n
    induction n using Nat.strong_induction_on with
    | h n ih =>
      intro tw htw u
      by_cases hex2 : ∃ v : Fin 4, 2 ≤ Trace.arrivals ((f.history.take n).filterMap Occurrence.event?)
          (k4Thread r.val pid.val v.val) (k4PhaseObj r.val pid.val)
      · -- Some thread `v` has ≥ 2 arrivals in `f.history.take n`, so `v` already passed `wt1` at some `m < n`!
        obtain ⟨v, hv2⟩ := hex2
        have hshN : ∀ o ∈ f.history.take n, match o with
            | .segment .. => True | .issued a em => em.actor = a | .delivered .. => False := by
          intro o ho; have h := inv.histShape o (List.mem_of_mem_take ho)
          cases o with | segment _ _ _ => trivial | issued _ _ => exact h.1 | delivered _ _ _ => exact h
        obtain ⟨kv, rvv, hkvle, hemv, _, _⟩ := inv.threadOk r pid v
        have hvArr := arrivals_eq_agentEmissions_countP hshN (k4Thread r.val pid.val v.val) (k4PhaseObj r.val pid.val)
        rw [hvArr, agentEmissions_take_prefix, hemv, List.take_take] at hv2
        set lv := min (agentEmissions (k4Thread r.val pid.val v.val) (f.history.take n)).length kv
        rw [k4Events_arrivals_bound] at hv2
        simp only [↓reduceIte, hpr] at hv2
        have hrelT : k4IsRelay r.val pid.val = Bool.true := by
          by_cases hr' : k4IsRelay r.val pid.val = Bool.false
          · simp [hr'] at hv2; split_ifs at hv2 <;> omega
          · exact Bool.eq_true_of_not_eq_false hr'
        simp only [hrelT, Bool.true_eq_false, ↓reduceIte] at hv2
        have hlvGe : (if v.val = 0 then 2 else 1) < (agentEmissions (k4Thread r.val pid.val v.val) (f.history.take n)).length := by
          have : (if v.val = 0 then 11 else 10) < lv := by
            by_contra hle
            by_cases hv0 : v.val = 0 <;> simp only [hv0, ↓reduceIte] at hle hv2 <;> (split_ifs at hv2 <;> omega)
          have hle1 : lv ≤ (agentEmissions (k4Thread r.val pid.val v.val) (f.history.take n)).length := Nat.min_le_left _ _
          by_cases hv0 : v.val = 0 <;> (simp only [hv0, ↓reduceIte] at this hle1 ⊢; omega)
        have hgetWt1 : (agentEmissions (k4Thread r.val pid.val v.val) (f.history.take n))[if v.val = 0 then 2 else 1]? =
            some ⟨k4Thread r.val pid.val v.val, SyncCut.half ⟨r.val, [pid.val]⟩ 4 1, .noValue⟩ := by
          rw [agentEmissions_take_prefix, hemv, List.take_take, List.getElem?_take_of_lt (by
            have : (if v.val = 0 then 11 else 10) < lv := by
              by_contra hle
              by_cases hv0 : v.val = 0 <;> simp only [hv0, ↓reduceIte] at hle hv2 <;> (split_ifs at hv2 <;> omega)
            by_cases hv0 : v.val = 0 <;> (simp only [lv, hv0, ↓reduceIte] at this ⊢; omega))]
          unfold k4Events; by_cases hv0 : v.val = 0 <;> simp [hpr, hrelT, hv0]
        obtain ⟨m, hm, _⟩ := agentEmissions_getElem?_exists_index hgetWt1
        have hmLt : m < n := by
          have hlen := (List.getElem?_eq_some_iff.mp hm).1
          rw [List.length_take] at hlen; exact Nat.lt_of_lt_of_le hlen (Nat.min_le_left _ _)
        rw [List.getElem?_take_of_lt hmLt] at hm
        have hprev := ih m hmLt v hm u
        -- Arrivals are monotone in prefix length `m ≤ n`!
        have htakeM : f.history.take n = f.history.take m ++ (f.history.take n).drop m := by
          conv_lhs => rw [← List.take_append_drop m (f.history.take n)]
          rw [List.take_take, Nat.min_eq_left (Nat.le_of_lt hmLt)]
        rw [htakeM, List.filterMap_append, Trace.arrivals, List.countP_append]
        change Trace.arrivals ((f.history.take m).filterMap Occurrence.event?) _ _ + _ ≥ 1
        omega
      · push Not at hex2
        have hle1 : ∀ v : Fin 4, Trace.arrivals ((f.history.take n).filterMap Occurrence.event?)
            (k4Thread r.val pid.val v.val) (k4PhaseObj r.val pid.val) ≤ 1 := fun v => by
          have := hex2 v; omega
        have hgeN := k4_b1_wait_implies_counter_ge4 w init run htw
        have hsumN := k4_counter_value_of_shape inv.histShape
          (fun r' p' t' => by obtain ⟨k', rv', _, hem', _, _⟩ := inv.threadOk r' p' t'; exact ⟨k', rv', hem'⟩)
          n r pid
        rw [hsumN] at hgeN
        have h0 := hle1 0; have h1 := hle1 1; have h2 := hle1 2; have h3 := hle1 3
        simp only [Fin.val_zero, Fin.val_one, Fin.val_two, show (3 : Fin 4).val = 3 from rfl] at h0 h1 h2 h3
        rcases (show u = 0 ∨ u = 1 ∨ u = 2 ∨ u = 3 by omega) with rfl | rfl | rfl | rfl
        · simp only [Fin.val_zero]; omega
        · simp only [Fin.val_one]; omega
        · simp only [Fin.val_two]; omega
        · simp only [show (3 : Fin 4).val = 3 from rfl]; omega
  -- Extract `tArr`'s round-1 arrival index `iArr < jBW`!
  have huArr := hallArr tArr
  obtain ⟨kA, rvA, hkAle, hemA, _, _⟩ := inv.threadOk r pid tArr
  rw [arrivals_eq_agentEmissions_countP hshTake, agentEmissions_take_prefix, hemA, List.take_take,
    k4Events_arrivals_bound] at huArr
  simp only [↓reduceIte, hpr] at huArr
  let arrPos := if k4IsRelay r.val pid.val = Bool.false then 8 else if tArr.val = 0 then 1 else 0
  have harrLt : arrPos < min (agentEmissions (k4Thread r.val pid.val tArr.val) (f.history.take jBW)).length kA := by
    by_contra hle; simp only [arrPos] at hle
    by_cases hrel : k4IsRelay r.val pid.val = Bool.false
    · simp only [hrel, ↓reduceIte] at huArr hle; split_ifs at huArr; omega
    · have hrelT : k4IsRelay r.val pid.val = Bool.true := Bool.eq_true_of_not_eq_false hrel
      simp only [hrelT, Bool.true_eq_false, ↓reduceIte] at huArr hle
      by_cases ht0 : tArr.val = 0
      · simp only [ht0, ↓reduceIte] at huArr hle; split_ifs at huArr <;> omega
      · simp only [ht0, ↓reduceIte] at huArr hle; split_ifs at huArr <;> omega
  have hgetArr : (agentEmissions (k4Thread r.val pid.val tArr.val) (f.history.take jBW))[arrPos]? =
      some ⟨k4Thread r.val pid.val tArr.val, SyncCut.half ⟨r.val, [pid.val]⟩ 4 0, .noValue⟩ := by
    rw [agentEmissions_take_prefix, hemA, List.take_take, List.getElem?_take_of_lt harrLt]
    unfold k4Events; simp only [arrPos]
    by_cases hrel : k4IsRelay r.val pid.val = Bool.false
    · by_cases ht0 : tArr.val = 0 <;> simp [hpr, hrel, ht0]
    · by_cases ht0 : tArr.val = 0 <;> simp [hpr, hrel, ht0]
  obtain ⟨iArr, hiArrTake, hlenArr⟩ := agentEmissions_getElem?_exists_index hgetArr
  have hiArrLt : iArr < jBW := by
    have h1 := (List.getElem?_eq_some_iff.mp hiArrTake).1
    rw [List.length_take] at h1; exact Nat.lt_of_lt_of_le h1 (Nat.min_le_left _ _)
  rw [List.getElem?_take_of_lt hiArrLt] at hiArrTake
  rw [List.take_take, Nat.min_eq_left (Nat.le_of_lt hiArrLt)] at hlenArr
  refine ⟨iArr, hiArrLt, hiArrTake, hlenArr, ?_⟩
  -- Build `RoundEdge` on `k4PhaseObj r pid` (round `k = 1`, roster size `4`)!
  refine Relation.TransGen.single ⟨_, _, hiArrTake, hjBW, hiArrLt, Or.inr (Or.inl ?_)⟩
  refine ⟨k4PhaseObj r.val pid.val, k4Thread r.val pid.val tArr.val, k4Thread r.val pid.val tWait.val,
    .atomic .cta .release, .atomic .cta .acquire,
    [k4Thread r.val pid.val 0, k4Thread r.val pid.val 1, k4Thread r.val pid.val 2, k4Thread r.val pid.val 3], 1,
    by simp [k4PhaseObj, SyncCut.phaseObject],
    by simp [k4Launch, k4LaunchOf, k4Roster, k4PhaseObj, SyncCut.phaseObject, r.isLt, pid.isLt],
    by simp [k4Thread_eq_iff],
    by fin_cases tArr <;> simp,
    by fin_cases tWait <;> simp,
    rfl, Nat.zero_lt_one, hiArrLt,
    by rw [hiArrTake]; rfl,
    by rw [hjBW]; rfl,
    ?_, ⟨?_, ?_⟩,
    by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, k4Thread, Agent.cta?]⟩
  · -- Every bump of `k4PhaseObj r pid` before `jBW` is an `add 1 (.atomic .cta .release)` by a roster member!
    intro x hx ae hae b hb hbc
    have hxF := List.mem_of_mem_take hx
    have hsh := inv.histShape x hxF
    cases x with
    | segment _ _ _ => simp [Occurrence.event?] at hae
    | delivered _ _ _ => exact False.elim hsh
    | issued ax emx =>
      rcases hsh with ⟨hact, rx, px, tx, rfl⟩
      simp only [Occurrence.event?, Option.mem_def, Option.some.injEq] at hae; subst hae
      obtain ⟨kx, rvx, _, hemx, _, _⟩ := inv.threadOk rx px tx
      have hmem : emx ∈ agentEmissions (k4Thread rx.val px.val tx.val) f.history := by
        simp only [agentEmissions, List.mem_filterMap]; exact ⟨_, hxF, by simp⟩
      rw [hemx] at hmem; have hmem' := List.mem_of_mem_take hmem
      unfold k4Events at hmem'
      have hclose : ∀ (e : Emission), emx = e → e.event = SyncCut.half ⟨rx.val, [px.val]⟩ 4 0 ∨ e.event = SyncCut.half ⟨rx.val, [px.val]⟩ 4 2 →
          k4Thread rx.val px.val tx.val ∈ [k4Thread r.val pid.val 0, k4Thread r.val pid.val 1, k4Thread r.val pid.val 2, k4Thread r.val pid.val 3] ∧
          emx.event = .bump ⟨k4PhaseObj r.val pid.val, .add, 1, .atomic .cta .release⟩ := by
        intro e he hsy; subst he
        rcases hsy with hsy | hsy
        · rw [hsy] at hb ⊢; simp [SyncCut.half, Event.bump?] at hb; subst hb
          simp only [k4PhaseObj, SyncCut.phaseObject, Counter.phase.injEq, Cta.mk.injEq, List.cons.injEq, and_true] at hbc
          have hr' : rx = r := Fin.ext hbc.1; have hp' : px = pid := Fin.ext hbc.2; subst hr'; subst hp'
          exact ⟨by fin_cases tx <;> simp, rfl⟩
        · rw [hsy] at hb ⊢; simp [SyncCut.half, Event.bump?] at hb; subst hb
          simp only [k4PhaseObj, SyncCut.phaseObject, Counter.phase.injEq, Cta.mk.injEq, List.cons.injEq, and_true] at hbc
          have hr' : rx = r := Fin.ext hbc.1; have hp' : px = pid := Fin.ext hbc.2; subst hr'; subst hp'
          exact ⟨by fin_cases tx <;> simp, rfl⟩
      split_ifs at hmem' <;>
        (simp only [List.cons_append, List.nil_append, List.mem_cons,
          List.not_mem_nil, or_false] at hmem';
         rcases hmem' with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
         first
           | exact hclose _ rfl (Or.inl rfl)
           | exact hclose _ rfl (Or.inr rfl)
           | simp [SyncCut.half, Event.bump?] at hb)
  · -- `arrivals (iArr + 1) tArr = 1`!
    have hsplit : f.history.take (iArr + 1) = f.history.take iArr ++ [.issued (k4Thread r.val pid.val tArr.val)
        ⟨k4Thread r.val pid.val tArr.val, SyncCut.half ⟨r.val, [pid.val]⟩ 4 0, .noValue⟩] := by
      rw [List.take_add_one, hiArrTake]; simp
    have hshArr : ∀ o ∈ f.history.take iArr, match o with
        | .segment .. => True | .issued a em => em.actor = a | .delivered .. => False := by
      intro o ho; have h := inv.histShape o (List.mem_of_mem_take ho)
      cases o with | segment _ _ _ => trivial | issued _ _ => exact h.1 | delivered _ _ _ => exact h
    have h0 : ((f.history.take iArr).filterMap Occurrence.event?).countP
        (fun ae => decide (ae.1 = k4Thread r.val pid.val tArr.val ∧
          ae.2.bump? = some ⟨k4PhaseObj r.val pid.val, .add, 1, .atomic .cta .release⟩)) = 0 := by
      have hle : ((f.history.take iArr).filterMap Occurrence.event?).countP
          (fun ae => decide (ae.1 = k4Thread r.val pid.val tArr.val ∧
            ae.2.bump? = some ⟨k4PhaseObj r.val pid.val, .add, 1, .atomic .cta .release⟩)) ≤
          Trace.arrivals ((f.history.take iArr).filterMap Occurrence.event?)
            (k4Thread r.val pid.val tArr.val) (k4PhaseObj r.val pid.val) := by
        apply List.countP_mono_left
        intro ae _ hdec; simp only [decide_eq_true_eq] at hdec ⊢
        exact ⟨hdec.1, by rw [hdec.2]; rfl⟩
      have harr0 : Trace.arrivals ((f.history.take iArr).filterMap Occurrence.event?)
          (k4Thread r.val pid.val tArr.val) (k4PhaseObj r.val pid.val) = 0 := by
        rw [arrivals_eq_agentEmissions_countP hshArr, agentEmissions_take_prefix, hemA, List.take_take,
          Nat.min_eq_left (by rw [hlenArr]; exact Nat.le_of_lt (Nat.lt_of_lt_of_le harrLt (Nat.min_le_right _ _))),
          hlenArr, k4Events_arrivals_bound]
        simp only [arrPos, hpr, ↓reduceIte]
        by_cases hrel : k4IsRelay r.val pid.val = Bool.false
        · simp [hrel]
        · by_cases ht0 : tArr.val = 0 <;> simp [hrel, ht0]
      omega
    dsimp only
    rw [hsplit, List.filterMap_append, List.countP_append, h0]
    simp [Occurrence.event?, SyncCut.half, k4PhaseObj, Event.bump?]
  · -- For every `who ∈ members`, `1 ≤ arrivals jBW who`!
    intro who hwho
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hwho
    have hcountEq : ∀ u : Fin 4,
        ((f.history.take jBW).filterMap Occurrence.event?).countP
          (fun ae => decide (ae.1 = k4Thread r.val pid.val u.val ∧
            ae.2.bump? = some ⟨k4PhaseObj r.val pid.val, .add, 1, .atomic .cta .release⟩)) =
        Trace.arrivals ((f.history.take jBW).filterMap Occurrence.event?)
          (k4Thread r.val pid.val u.val) (k4PhaseObj r.val pid.val) := by
      intro u
      rw [Trace.arrivals]
      apply List.countP_congr
      intro ae hae
      simp only [List.mem_filterMap] at hae
      obtain ⟨o, ho, heo⟩ := hae
      have hsh := inv.histShape o (List.mem_of_mem_take ho)
      cases o with
      | segment _ _ _ => simp [Occurrence.event?] at heo
      | delivered _ _ _ => exact False.elim hsh
      | issued ao emo =>
        rcases hsh with ⟨hact, ro, po, to', rfl⟩
        simp only [Occurrence.event?, Option.some.injEq] at heo; subst heo
        obtain ⟨ko, rvo, _, hemo, _, _⟩ := inv.threadOk ro po to'
        have hmem : emo ∈ agentEmissions (k4Thread ro.val po.val to'.val) f.history := by
          simp only [agentEmissions, List.mem_filterMap]; exact ⟨_, List.mem_of_mem_take ho, by simp⟩
        rw [hemo] at hmem; have hmem' := List.mem_of_mem_take hmem
        unfold k4Events at hmem'
        by_cases h1 : k4Thread ro.val po.val to'.val = k4Thread r.val pid.val u.val
        · rw [k4Thread_eq_iff] at h1
          have hr' : ro = r := Fin.ext h1.1; have hp' : po = pid := Fin.ext h1.2.1; have ht' : to' = u := Fin.ext h1.2.2
          subst hr'; subst hp'; subst ht'
          split_ifs at hmem' <;>
            (simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false, or_assoc] at hmem';
             rcases hmem' with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
             simp [SyncCut.half, k4PhaseObj, Event.bump?])
        · rw [hact]; simp [h1]
    rcases hwho with rfl | rfl | rfl | rfl
    · change 1 ≤ ((f.history.take jBW).filterMap Occurrence.event?).countP
        (fun ae => decide (ae.1 = k4Thread r.val pid.val (0 : Fin 4).val ∧ _))
      rw [hcountEq 0]; exact hallArr 0
    · change 1 ≤ ((f.history.take jBW).filterMap Occurrence.event?).countP
        (fun ae => decide (ae.1 = k4Thread r.val pid.val (1 : Fin 4).val ∧ _))
      rw [hcountEq 1]; exact hallArr 1
    · change 1 ≤ ((f.history.take jBW).filterMap Occurrence.event?).countP
        (fun ae => decide (ae.1 = k4Thread r.val pid.val (2 : Fin 4).val ∧ _))
      rw [hcountEq 2]; exact hallArr 2
    · change 1 ≤ ((f.history.take jBW).filterMap Occurrence.event?).countP
        (fun ae => decide (ae.1 = k4Thread r.val pid.val (3 : Fin 4).val ∧ _))
      rw [hcountEq 3]; exact hallArr 3

/-- **Explicit 2-Hop Relay `HB` Ordering Theorem (zero `CountingEdge`s):**
On EVERY reachable execution of K4 from `K4FreshFlags init` (even partial prefixes!), whenever
Hop-2 Relay thread `(r, pid, t)` (`k4IsRelay r pid = true`) issues its `put_block` `.plain` load
of `bufAddr r (seg * 16 + (4 * t + j))` at index `jLd`, Hop-1 Direct Sender `(seg, r, t)`'s
`.plain` store to that cell already occurred at a UNIQUE index `iSt < jLd`, and
`HB (k4Launch w) f.history (bufAddr r (seg * 16 + (4 * t + j))) iSt jLd` holds via the full 2-hop
chain:
1. PO: Hop-1 `(seg, r, t)` payload store → `(seg, r, t)` CTA barrier arrival;
2. `RoundEdge`: Hop-1 `(seg, r, t)` CTA arrival → `(seg, r, 0)` CTA barrier return;
3. PO: Hop-1 `(seg, r, 0)` CTA barrier return → `(seg, r, 0)` `sys.release` store to `flagAddr r seg`;
4. `ReadsFrom` + `SyncEdge`: `(seg, r, 0)` `sys.release` → Hop-2 `(r, pid, 0)` `sys.acquire` wait;
5. PO: Hop-2 `(r, pid, 0)` `sys.acquire` wait → `(r, pid, 0)` Barrier 1 arrival;
6. `RoundEdge`: Hop-2 `(r, pid, 0)` Barrier 1 arrival → `(r, pid, t)` Barrier 1 return;
7. PO: Hop-2 `(r, pid, t)` Barrier 1 return → `(r, pid, t)` `put_block` `.plain` load! -/
theorem k4_hop1_hb_before_hop2_load (w : CellWrites) (init : DistState)
    (hfresh : K4FreshFlags init)
    {cs f} (run : Run (k4Launch w) ((k4Launch w).initial init) cs f)
    {r pid t j : Fin 4} (hrel : k4IsRelay r.val pid.val = Bool.true)
    {jLd : Nat}
    (hjLd : f.history[jLd]? = some (.issued (k4Thread r.val pid.val t.val)
      ⟨k4Thread r.val pid.val t.val,
       .access .load (bufAddr r.val (k4Seg r.val pid.val * 16 + (4 * t.val + j.val))) .plain, .noValue⟩)) :
    ∃ iSt < jLd,
      f.history[iSt]? = some (.issued (k4Thread (k4Seg r.val pid.val) r.val t.val)
        ⟨k4Thread (k4Seg r.val pid.val) r.val t.val,
         .access .store (bufAddr r.val (k4Seg r.val pid.val * 16 + (4 * t.val + j.val))) .plain,
         .store (init.cell (bufAddr (k4Seg r.val pid.val) (k4Seg r.val pid.val * 16 + (4 * t.val + j.val))))⟩) ∧
      HB (k4Launch w) f.history (bufAddr r.val (k4Seg r.val pid.val * 16 + (4 * t.val + j.val))) iSt jLd := by
  have inv := k4StateInv_run (stScope := "sys") (waitScope := "sys") (waitSem := "acquire")
    (sm := .atomic .sys .release) (wm := .atomic .sys .acquire) w init
    k4Args_ofProgram (k4Start_repaired w) (Or.inl ⟨rfl, rfl⟩) (Or.inl ⟨rfl, rfl, rfl⟩) run
  have hpr : pid ≠ r := (k4_relay_peer_seg_props hrel).2.2.2.2
  have hsegP := k4_relay_hop1_is_direct hrel
  let seg := k4SegFin r pid
  let pCell := bufAddr r.val (seg.val * 16 + (4 * t.val + j.val))
  -- 1. Hop-2 `(r, pid, t)` emitted `hjLd` at pos `(if t=0 then 3 else 2) + 2*j`, hence Barrier 1 `wt1` at `iBW2 < jLd`!
  obtain ⟨k2, rv2, hk2le, hem2, _, _⟩ := inv.threadOk r pid t
  obtain ⟨hltLd, hgetLd⟩ := agentEmissions_pos_of_getElem? hjLd
  obtain ⟨posLd, hposLd⟩ : ∃ posLd, posLd = (agentEmissions (k4Thread r.val pid.val t.val) (f.history.take jLd)).length := ⟨_, rfl⟩
  rw [← hposLd] at hltLd hgetLd
  have hposLdLtK : posLd < k2 := by rw [hem2, List.length_take, Nat.min_eq_left hk2le] at hltLd; exact hltLd
  rw [hem2, List.getElem?_take_of_lt hposLdLtK] at hgetLd
  have hposLdGe : (if t.val = 0 then 2 else 1) < posLd := by
    unfold k4Events at hgetLd
    by_cases ht0 : t.val = 0
    · simp only [hpr, hrel, Bool.true_eq_false, ht0, ↓reduceIte] at hgetLd ⊢
      rcases (show posLd = 0 ∨ posLd = 1 ∨ posLd = 2 ∨ 2 < posLd by omega) with rfl | rfl | rfl | hgt
      · simp [List.cons_append, List.nil_append] at hgetLd
      · simp [List.cons_append, List.nil_append, SyncCut.half] at hgetLd
      · simp [List.cons_append, List.nil_append, SyncCut.half] at hgetLd
      · exact hgt
    · simp only [hpr, hrel, Bool.true_eq_false, ht0, ↓reduceIte] at hgetLd ⊢
      rcases (show posLd = 0 ∨ posLd = 1 ∨ 1 < posLd by omega) with rfl | rfl | hgt
      · simp [List.cons_append, List.nil_append, SyncCut.half] at hgetLd
      · simp [List.cons_append, List.nil_append, SyncCut.half] at hgetLd
      · exact hgt
  have hgetBW2 : (agentEmissions (k4Thread r.val pid.val t.val) f.history)[if t.val = 0 then 2 else 1]? =
      some ⟨k4Thread r.val pid.val t.val, SyncCut.half ⟨r.val, [pid.val]⟩ 4 1, .noValue⟩ := by
    rw [hem2, List.getElem?_take_of_lt (Nat.lt_trans hposLdGe hposLdLtK)]
    unfold k4Events; by_cases ht0 : t.val = 0 <;> simp [hpr, hrel, ht0]
  obtain ⟨iBW2, hiBW2, hlenBW2⟩ := agentEmissions_getElem?_exists_index hgetBW2
  have hltBW2Ld : iBW2 < jLd := agentEmissions_mono_index hiBW2 hjLd (by rw [hlenBW2, ← hposLd]; exact hposLdGe)
  have hhbBW2Ld : HB (k4Launch w) f.history pCell iBW2 jLd := hb_of_po hltBW2Ld hiBW2 hjLd rfl rfl
  -- 2. `RoundEdge` on Hop-2 CTA `(r, pid)`: `(r, pid, 0)` Barrier 1 arrival `iArr2` → `iBW2`!
  obtain ⟨iArr2, hltArr2BW2, hiArr2, hlenArr2, hhbArr2BW2⟩ :=
    k4_round1_edge_before_wait w init run hpr (tArr := 0) (tWait := t) hiBW2 pCell
  simp only [Fin.val_zero, hrel, Bool.true_eq_false, ↓reduceIte] at hiArr2 hlenArr2
  -- 3. PO on `(r, pid, 0)`: `wait_eq(flagAddr r seg, 11)` at `iWait2` (pos 0) → `iArr2` (pos 1)!
  obtain ⟨k20, rv20, hk20le, hem20, _, _⟩ := inv.threadOk r pid 0
  simp only [Fin.val_zero] at hem20
  have hltArr20 : 1 < k20 := by
    obtain ⟨hlt0, _⟩ := agentEmissions_pos_of_getElem? hiArr2
    rw [hem20, List.length_take, Nat.min_eq_left hk20le, hlenArr2] at hlt0; exact hlt0
  have hgetWait2 : (agentEmissions (k4Thread r.val pid.val 0) f.history)[0]? =
      some ⟨k4Thread r.val pid.val 0, .wait (.word (flagAddr r.val seg.val)) .eq 11 (.atomic .sys .acquire), .noValue⟩ := by
    rw [hem20, List.getElem?_take_of_lt (by omega)]
    unfold k4Events; simp [hpr, hrel, seg, k4SegFin_val]
  obtain ⟨iWait2, hiWait2, hlenWait2⟩ := agentEmissions_getElem?_exists_index hgetWait2
  have hltWait2Arr2 : iWait2 < iArr2 := agentEmissions_mono_index hiWait2 hiArr2 (by rw [hlenWait2, hlenArr2]; omega)
  have hhbWait2Arr2 : HB (k4Launch w) f.history pCell iWait2 iArr2 := hb_of_po hltWait2Arr2 hiWait2 hiArr2 rfl rfl
  -- 4. `ReadsFrom` + `SyncEdge` from Hop-1 `(seg, r, 0)` `sys.release` at `iRel1` to `iWait2`!
  obtain ⟨iRel1, hltRel1W2, hiRel1⟩ := k4_relay_wait_implies_earlier_hop1_release w init hfresh run hrel hiWait2
  have hdirSeg : k4IsRelay (k4Seg r.val pid.val) r.val = Bool.false := by simpa [k4SegFin_val] using hsegP.2.1
  have hposRel1 : (agentEmissions (k4Thread seg.val r.val 0) (f.history.take iRel1)).length = 10 := by
    obtain ⟨k10, rv10, hk10le, hem10, _, _⟩ := inv.threadOk seg r 0
    simp only [Fin.val_zero, seg, k4SegFin_val] at hem10 ⊢
    obtain ⟨hlt10, hget10⟩ := agentEmissions_pos_of_getElem? hiRel1
    obtain ⟨pos0, hpos0⟩ : ∃ pos0, pos0 = (agentEmissions (k4Thread (k4Seg r.val pid.val) r.val 0) (f.history.take iRel1)).length := ⟨_, rfl⟩
    rw [← hpos0] at hlt10 hget10 ⊢
    have hltK : pos0 < k10 := by rw [hem10, List.length_take, Nat.min_eq_left hk10le] at hlt10; exact hlt10
    rw [hem10, List.getElem?_take_of_lt hltK] at hget10
    unfold k4Events at hget10; simp only [hsegP.1, hdirSeg, k4SegFin_val, Fin.val_zero, ↓reduceIte] at hget10
    rcases (show pos0 = 0 ∨ pos0 = 1 ∨ pos0 = 2 ∨ pos0 = 3 ∨ pos0 = 4 ∨ pos0 = 5 ∨ pos0 = 6 ∨
        pos0 = 7 ∨ pos0 = 8 ∨ pos0 = 9 ∨ pos0 = 10 ∨ 11 ≤ pos0 by omega) with
      rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
    all_goals try (simp [List.cons_append, List.nil_append, SyncCut.half] at hget10; done)
    · rfl
    · rw [List.getElem?_eq_none (by simp; omega)] at hget10; cases hget10
  have hrf : ReadsFrom f.history iRel1 iWait2 (.word (flagAddr r.val seg.val)) := by
    refine ⟨hltRel1W2, fun m x hm1 hm2 hm => ?_, by simp [Counter.IsBarrier]⟩
    intro ak mode hacc hw
    obtain ⟨r1, p1, t1, _, _, hc1⟩ := k4_access_char inv (List.mem_of_getElem? hm) hacc
    rcases hc1 with ((⟨_, _, rfl, _, _⟩ | ⟨_, _, rfl, _, _⟩) | (⟨_, _, rfl, _, _, heq⟩ | ⟨hne1, hrel1, ht1, rfl, _, heq⟩)) |
                    ((⟨_, _, _, rfl, _, _⟩ | ⟨_, _, rfl, _, _⟩) | (⟨_, _, rfl, _, _, heq⟩ | ⟨_, hrel1, _, rfl, _, heq⟩))
    · simp [AccessKind.writes] at hw
    · simp [AccessKind.writes] at hw
    · exact absurd heq.symm (bufAddr_ne_flagAddr _ _ _ _)
    · rw [flagAddr_eq_iff] at heq
      have hr1 : r1 = seg := Fin.ext heq.2.symm
      have hp1 : p1 = r := Fin.ext heq.1.symm
      have ht1' : t1 = 0 := Fin.ext ht1
      subst r1; subst p1; subst t1
      have hxEq : x = .issued (k4Thread seg.val r.val 0)
          ⟨k4Thread seg.val r.val 0, .access .store (flagAddr r.val seg.val) (.atomic .sys .release), .store (.of .nat 11)⟩ := by
        have hsh := inv.histShape x (List.mem_of_getElem? hm)
        cases x with
        | segment _ _ _ => rcases hsh with ⟨rfl, rfl, _⟩; cases mode <;> simp [Occurrence.access] at hacc
        | delivered _ _ _ => exact False.elim hsh
        | issued b em =>
          rcases hsh with ⟨hact, r', p', t', rfl⟩
          obtain ⟨k0, rv0, _, hem0, _, _⟩ := inv.threadOk r' p' t'
          have hmem : em ∈ agentEmissions (k4Thread r'.val p'.val t'.val) f.history := by
            simp only [agentEmissions, List.mem_filterMap]; exact ⟨_, List.mem_of_getElem? hm, by simp⟩
          rw [hem0] at hmem; have hmem' := List.mem_of_mem_take hmem
          unfold k4Events at hmem'
          by_cases h1' : p' = r'
          · by_cases h2' : t' = r'
            · simp only [h1', h2', ↓reduceIte, List.mem_cons, List.not_mem_nil, or_false] at hmem'
              rcases hmem' with rfl | rfl <;> simp [Occurrence.access, SyncCut.half, SyncCut.phaseObject, Event.accesses, Bump.accesses] at hacc
            · simp only [h1', h2', ↓reduceIte, List.mem_cons, List.not_mem_nil, or_false] at hmem'
              rcases hmem' with rfl | rfl | rfl <;> simp [Occurrence.access, SyncCut.half, SyncCut.phaseObject, Event.accesses, Bump.accesses] at hacc
          · by_cases hrel' : k4IsRelay r'.val p'.val = Bool.false
            · by_cases h3' : t'.val = 0
              · simp only [h1', hrel', h3', ↓reduceIte, List.cons_append, List.nil_append, List.mem_cons, List.not_mem_nil, or_false] at hmem'
                rcases hmem' with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
                all_goals try (simp [Occurrence.access, SyncCut.half, SyncCut.phaseObject, Event.accesses, Bump.accesses] at hacc; done)
                all_goals (simp [Occurrence.access, Event.accesses] at hacc; rcases hacc with ⟨hq, -⟩)
                all_goals try exact absurd hq.symm (bufAddr_ne_flagAddr _ _ _ _)
                rw [flagAddr_eq_iff] at hq
                have hr' : r' = seg := Fin.ext hq.2.symm; have hp' : p' = r := Fin.ext hq.1.symm; have ht' : t' = 0 := Fin.ext h3'
                subst r'; subst p'; subst t'; rfl
              · simp only [h1', hrel', h3', ↓reduceIte, List.cons_append, List.nil_append, List.mem_cons, List.not_mem_nil, or_false] at hmem'
                rcases hmem' with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
                all_goals try (simp [Occurrence.access, SyncCut.half, SyncCut.phaseObject, Event.accesses, Bump.accesses] at hacc; done)
                all_goals (simp [Occurrence.access, Event.accesses] at hacc; rcases hacc with ⟨hq, -⟩; exact absurd hq.symm (bufAddr_ne_flagAddr _ _ _ _))
            · have hrelT' : k4IsRelay r'.val p'.val = Bool.true := Bool.eq_true_of_not_eq_false hrel'
              by_cases h3' : t'.val = 0
              · simp only [h1', hrelT', Bool.true_eq_false, h3', ↓reduceIte] at hmem'
                simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false, or_assoc] at hmem'
                rcases hmem' with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
                all_goals try (simp [Occurrence.access, SyncCut.half, SyncCut.phaseObject, Event.accesses, Bump.accesses] at hacc; done)
                all_goals (simp [Occurrence.access, Event.accesses] at hacc; rcases hacc with ⟨hq, -⟩)
                all_goals try exact absurd hq.symm (bufAddr_ne_flagAddr _ _ _ _)
                rw [flagAddr_eq_iff] at hq
                have hprp := (k4_relay_peer_seg_props hrelT').1
                rw [← hq.1, ← hq.2, k4_isRelay_symm] at hprp
                have hdir := hsegP.2.1; simp only [seg, k4SegFin_val] at hprp hdir; rw [hdir] at hprp; cases hprp
              · simp only [h1', hrelT', Bool.true_eq_false, h3', ↓reduceIte] at hmem'
                simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false, or_assoc] at hmem'
                rcases hmem' with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
                all_goals try (simp [Occurrence.access, SyncCut.half, SyncCut.phaseObject, Event.accesses, Bump.accesses] at hacc; done)
                all_goals (simp [Occurrence.access, Event.accesses] at hacc; rcases hacc with ⟨hq, -⟩; exact absurd hq.symm (bufAddr_ne_flagAddr _ _ _ _))
      subst hxEq
      obtain ⟨hltm, hgetm⟩ := agentEmissions_pos_of_getElem? hm
      obtain ⟨k0, rv0, hk0le, hem0, _, _⟩ := inv.threadOk seg r 0
      simp only [Fin.val_zero] at hem0
      obtain ⟨posm, hposm⟩ : ∃ posm, posm = (agentEmissions (k4Thread seg.val r.val 0) (f.history.take m)).length := ⟨_, rfl⟩
      rw [← hposm] at hltm hgetm
      have hltKm : posm < k0 := by rw [hem0, List.length_take, Nat.min_eq_left hk0le] at hltm; exact hltm
      rw [hem0, List.getElem?_take_of_lt hltKm] at hgetm
      unfold k4Events at hgetm; simp only [seg, hsegP.1, hdirSeg, k4SegFin_val, Fin.val_zero, ↓reduceIte] at hgetm
      have hposm10 : posm = 10 := by
        rcases (show posm = 0 ∨ posm = 1 ∨ posm = 2 ∨ posm = 3 ∨ posm = 4 ∨ posm = 5 ∨ posm = 6 ∨
            posm = 7 ∨ posm = 8 ∨ posm = 9 ∨ posm = 10 ∨ 11 ≤ posm by omega) with
          rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
        all_goals try (simp [List.cons_append, List.nil_append, SyncCut.half] at hgetm; done)
        · rfl
        · rw [List.getElem?_eq_none (by simp; omega)] at hgetm; cases hgetm
      let emRel : Emission := ⟨k4Thread seg.val r.val 0, .access .store (flagAddr r.val seg.val) (.atomic .sys .release), .store (.of .nat 11)⟩
      have htakeM : f.history.take m = f.history.take iRel1 ++ [.issued (k4Thread seg.val r.val 0) emRel] ++ (f.history.drop (iRel1 + 1)).take (m - (iRel1 + 1)) := by
        have hltI : iRel1 < f.history.length := (List.getElem?_eq_some_iff.mp hiRel1).1
        have h1 : f.history.take m = (f.history.take iRel1 ++ f.history.drop iRel1).take m := by rw [List.take_append_drop]
        rw [h1, List.take_append, List.take_take, Nat.min_eq_right (Nat.le_of_lt hm1), List.length_take_of_le (Nat.le_of_lt hltI)]
        have hdrop : f.history.drop iRel1 = .issued (k4Thread seg.val r.val 0) emRel :: f.history.drop (iRel1 + 1) := by
          rw [List.drop_eq_getElem_cons hltI]
          have hget : f.history[iRel1] = .issued (k4Thread seg.val r.val 0) emRel :=
            Option.some.inj (by rw [← List.getElem?_eq_getElem hltI]; exact hiRel1)
          rw [hget]
        rw [hdrop]; have hmpos : m - iRel1 = (m - (iRel1 + 1)) + 1 := by omega
        rw [hmpos, List.take_succ_cons]; simp [List.append_assoc]
      have hlenM : 11 ≤ posm := by
        rw [hposm, htakeM, agentEmissions_append, agentEmissions_append, agentEmissions_issued_self]
        simp [hposRel1]; omega
      omega
    · simp [AccessKind.writes] at hw
    · simp [AccessKind.writes] at hw
    · exact absurd heq.symm (bufAddr_ne_flagAddr _ _ _ _)
    · rw [flagAddr_eq_iff] at heq
      have hprp := (k4_relay_peer_seg_props hrel1).1
      rw [← heq.1, ← heq.2, k4_isRelay_symm] at hprp
      have hdir := hsegP.2.1; simp only [seg, k4SegFin_val] at hprp hdir; rw [hdir] at hprp; cases hprp
  have hhbRel1W2 : HB (k4Launch w) f.history pCell iRel1 iWait2 :=
    SyncEdge.hb_of_readsFrom (l := k4Launch w) (p := pCell)
      (rel := (k4Thread seg.val r.val 0, .access .store (flagAddr r.val seg.val) (.atomic .sys .release)))
      (acq := (k4Thread r.val pid.val 0, .wait (.word (flagAddr r.val seg.val)) .eq 11 (.atomic .sys .acquire)))
      (c := .word (flagAddr r.val seg.val)) (m := .atomic .sys .release)
      ⟨.word (flagAddr r.val seg.val), .atomic .sys .release, .atomic .sys .acquire, rfl, rfl,
        by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers]⟩
      (by rw [hiRel1]; rfl) (by rw [hiWait2]; rfl) rfl hrf
  -- 5. PO on Hop-1 `(seg, r, 0)`: CTA barrier wait `iBW1` (pos 9) → `iRel1` (pos 10)!
  obtain ⟨k10, rv10, hk10le, hem10, _, _⟩ := inv.threadOk seg r 0
  simp only [Fin.val_zero] at hem10
  have hk10ge11 : 10 < k10 := by
    obtain ⟨hlt0, _⟩ := agentEmissions_pos_of_getElem? hiRel1
    simp only [seg, k4SegFin_val] at hem10 hposRel1
    rw [hem10, List.length_take, Nat.min_eq_left hk10le, hposRel1] at hlt0; exact hlt0
  have hgetBW1 : (agentEmissions (k4Thread seg.val r.val 0) f.history)[9]? =
      some ⟨k4Thread seg.val r.val 0, SyncCut.half ⟨seg.val, [r.val]⟩ 4 1, .noValue⟩ := by
    rw [hem10, List.getElem?_take_of_lt (by omega)]
    unfold k4Events; simp only [seg, hsegP.1, hdirSeg, k4SegFin_val, Fin.val_zero, ↓reduceIte]; rfl
  obtain ⟨iBW1, hiBW1, hlenBW1⟩ := agentEmissions_getElem?_exists_index hgetBW1
  have hltBW1Rel1 : iBW1 < iRel1 := agentEmissions_mono_index hiBW1 hiRel1 (by rw [hlenBW1, hposRel1]; omega)
  have hhbBW1Rel1 : HB (k4Launch w) f.history pCell iBW1 iRel1 := hb_of_po hltBW1Rel1 hiBW1 hiRel1 rfl rfl
  -- 6. `RoundEdge` on Hop-1 CTA `(seg, r)`: `(seg, r, t)` arrival `iArr1` (pos 8) → `iBW1`!
  obtain ⟨iArr1, hltArr1BW1, hiArr1, hlenArr1, hhbArr1BW1⟩ :=
    k4_round1_edge_before_wait w init run hsegP.1 (tArr := t) (tWait := 0) hiBW1 pCell
  simp only [hsegP.2.1, ↓reduceIte] at hlenArr1
  -- 7. PO on Hop-1 `(seg, r, t)`: payload store at `iSt` (pos `2*j + 1`) → `iArr1` (pos 8)!
  obtain ⟨kt, rvt, hktle, hemt, _, _⟩ := inv.threadOk seg r t
  have hktge9 : 8 < kt := by
    obtain ⟨hltt, _⟩ := agentEmissions_pos_of_getElem? hiArr1
    rw [hemt, List.length_take, Nat.min_eq_left hktle, hlenArr1] at hltt; exact hltt
  have hgetSt : (agentEmissions (k4Thread seg.val r.val t.val) f.history)[2 * j.val + 1]? =
      some ⟨k4Thread seg.val r.val t.val,
        .access .store pCell .plain,
        .store (init.cell (bufAddr seg.val (seg.val * 16 + (4 * t.val + j.val))))⟩ := by
    rw [hemt, List.getElem?_take_of_lt (by omega)]
    unfold k4Events
    simp only [seg, hsegP.1, hdirSeg, k4SegFin_val, ↓reduceIte, pCell]
    by_cases ht0 : t.val = 0 <;> (simp only [ht0, ↓reduceIte]; fin_cases j <;> rfl)
  obtain ⟨iSt, hiSt, hlenSt⟩ := agentEmissions_getElem?_exists_index hgetSt
  have hltStArr1 : iSt < iArr1 := agentEmissions_mono_index hiSt hiArr1 (by rw [hlenSt, hlenArr1]; omega)
  have hhbStArr1 : HB (k4Launch w) f.history pCell iSt iArr1 := hb_of_po hltStArr1 hiSt hiArr1 rfl rfl
  have hhbFull : HB (k4Launch w) f.history pCell iSt jLd :=
    hhbStArr1.trans (hhbArr1BW1.trans (hhbBW1Rel1.trans (hhbRel1W2.trans (hhbWait2Arr2.trans (hhbArr2BW2.trans hhbBW2Ld)))))
  exact ⟨iSt, hhbFull.lt, hiSt, hhbFull⟩

/-- **Repaired K4 is Data-Race-Free (`DRF`) across ALL schedules from any `K4FreshFlags init`.**
Discharges all 8×8 access-class pairs; the unique cross-CTA plain read/write pair (Hop-1 Direct
Sender store vs Hop-2 Relay load) is ordered by `k4_hop1_hb_before_hop2_load` (0 `CountingEdge`s)! -/
theorem k4_drf (w : CellWrites) (init : DistState) (hfresh : K4FreshFlags init) :
    DRF (k4Launch w) init := by
  intro cs f run
  have inv := k4StateInv_run (stScope := "sys") (waitScope := "sys") (waitSem := "acquire")
    (sm := .atomic .sys .release) (wm := .atomic .sys .acquire) w init
    k4Args_ofProgram (k4Start_repaired w) (Or.inl ⟨rfl, rfl⟩) (Or.inl ⟨rfl, rfl, rfl⟩) run
  -- Uniqueness helper: a Direct Sender `(src, dst, t)` issues its store to `bufAddr dst (src * 16 + (4 * t + j))` AT MOST ONCE!
  have hdirStoreUnique : ∀ {src dst t j : Fin 4} {i1 i2 : Nat} {x1 x2 : Occurrence}
      (hne : dst ≠ src) (hdir : k4IsRelay src.val dst.val = Bool.false)
      (h1 : f.history[i1]? = some x1) (h2 : f.history[i2]? = some x2)
      (ha1 : x1.access (bufAddr dst.val (src.val * 16 + (4 * t.val + j.val))) .store .plain)
      (ha2 : x2.access (bufAddr dst.val (src.val * 16 + (4 * t.val + j.val))) .store .plain)
      (hp1 : x1.program? = some (k4Thread src.val dst.val t.val))
      (hp2 : x2.program? = some (k4Thread src.val dst.val t.val)),
      i1 = i2 := by
    intro src dst t j i1 i2 x1 x2 hne hdir h1 h2 ha1 ha2 hp1 hp2
    have hposEq : ∀ {i : Nat} {x : Occurrence}, f.history[i]? = some x →
        x.access (bufAddr dst.val (src.val * 16 + (4 * t.val + j.val))) .store .plain →
        x.program? = some (k4Thread src.val dst.val t.val) →
        ∃ em, x = .issued (k4Thread src.val dst.val t.val) em ∧
          (agentEmissions (k4Thread src.val dst.val t.val) (f.history.take i)).length = 2 * j.val + 1 := by
      intro i x hi ha hp
      have hsh := inv.histShape x (List.mem_of_getElem? hi)
      cases x with
      | segment _ _ _ => rcases hsh with ⟨rfl, rfl, _⟩; simp [Occurrence.access] at ha
      | delivered _ _ _ => exact False.elim hsh
      | issued a em =>
        simp only [Occurrence.program?, Option.some.injEq] at hp; subst hp
        refine ⟨em, rfl, ?_⟩
        obtain ⟨k, rv, hkle, hem, _, _⟩ := inv.threadOk src dst t
        obtain ⟨hlt, hget⟩ := agentEmissions_pos_of_getElem? hi
        obtain ⟨pos, hpos⟩ : ∃ pos, pos = (agentEmissions (k4Thread src.val dst.val t.val) (f.history.take i)).length := ⟨_, rfl⟩
        rw [← hpos] at hlt hget ⊢
        have hltK : pos < k := by rw [hem, List.length_take, Nat.min_eq_left hkle] at hlt; exact hlt
        rw [hem, List.getElem?_take_of_lt hltK] at hget
        unfold k4Events at hget
        have hposCase : pos = 0 ∨ pos = 1 ∨ pos = 2 ∨ pos = 3 ∨ pos = 4 ∨ pos = 5 ∨ pos = 6 ∨
            pos = 7 ∨ pos = 8 ∨ pos = 9 ∨ pos = 10 ∨ 11 ≤ pos := by omega
        by_cases ht0 : t.val = 0
        · simp only [hne, hdir, ht0, ↓reduceIte] at hget
          rcases hposCase with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
          all_goals try (rw [List.getElem?_eq_none (by simp; omega)] at hget; cases hget)
          all_goals (simp [List.cons_append, List.nil_append, SyncCut.half] at hget; subst hget)
          all_goals try (simp [Occurrence.access, SyncCut.phaseObject, Event.accesses, Bump.accesses] at ha; done)
          all_goals (simp [Occurrence.access, Event.accesses] at ha; rw [bufAddr_eq_iff] at ha; omega)
        · simp only [hne, hdir, ht0, ↓reduceIte] at hget
          rcases hposCase with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
          all_goals try (rw [List.getElem?_eq_none (by simp; omega)] at hget; cases hget)
          all_goals (simp [List.cons_append, List.nil_append, SyncCut.half] at hget; try subst hget)
          all_goals try (simp [Occurrence.access, SyncCut.phaseObject, Event.accesses, Bump.accesses] at ha; done)
          all_goals (simp [Occurrence.access, Event.accesses] at ha; rw [bufAddr_eq_iff] at ha; omega)
    obtain ⟨e1, rfl, hp1'⟩ := hposEq h1 ha1 hp1
    obtain ⟨e2, rfl, hp2'⟩ := hposEq h2 ha2 hp2
    have hstrict : ∀ {ia ib : Nat} {ea : Emission}, ia < ib →
        f.history[ia]? = some (.issued (k4Thread src.val dst.val t.val) ea) →
        (agentEmissions (k4Thread src.val dst.val t.val) (f.history.take ia)).length <
        (agentEmissions (k4Thread src.val dst.val t.val) (f.history.take ib)).length := by
      intro ia ib ea hlt hia
      have hsub : f.history.take ib = f.history.take ia ++
          .issued (k4Thread src.val dst.val t.val) ea :: (f.history.drop (ia + 1)).take (ib - (ia + 1)) := by
        have hltL : ia < f.history.length := (List.getElem?_eq_some_iff.mp hia).1
        have hs1 : f.history.take ib = (f.history.take ia ++ f.history.drop ia).take ib := by rw [List.take_append_drop]
        rw [hs1, List.take_append, List.take_take, Nat.min_eq_right (Nat.le_of_lt hlt), List.length_take_of_le (Nat.le_of_lt hltL)]
        have hdrop : f.history.drop ia = .issued (k4Thread src.val dst.val t.val) ea :: f.history.drop (ia + 1) := by
          rw [List.drop_eq_getElem_cons hltL]; exact congrArg (· :: _) (Option.some.inj (by rw [← List.getElem?_eq_getElem hltL]; exact hia))
        rw [hdrop]; have hd : ib - ia = (ib - (ia + 1)) + 1 := by omega
        rw [hd, List.take_succ_cons]
      rw [hsub, agentEmissions_append]; simp [agentEmissions]
    by_contra hneI
    rcases Nat.lt_or_gt_of_ne hneI with hlt | hgt
    · have := hstrict hlt h1; omega
    · have := hstrict hgt h2; omega
  -- Symmetric uniqueness check for `i1 < i2` directly via `hdirStoreUnique`!
  rintro ⟨i, j, x, y, p, k1, k2, m1, m2, hij, hi, hj, hacc1, hacc2, hwr, hnatom, hnhb⟩
  obtain ⟨r1, p1, t1, ho1, hp1, hc1⟩ := k4_access_char inv (List.mem_of_getElem? hi) hacc1
  obtain ⟨r2, p2, t2, ho2, hp2, hc2⟩ := k4_access_char inv (List.mem_of_getElem? hj) hacc2
  -- Helper to close same-thread PO conflict
  have hpo : k4Thread r1.val p1.val t1.val = k4Thread r2.val p2.val t2.val → False := fun hsame => by
    rw [hsame] at hp1; exact hnhb (hb_of_po hij hi hj hp1 hp2)
  rcases hc1 with ((⟨_, _, rfl, rfl, rfl⟩ | ⟨hne1, hdir1, rfl, rfl, j1, rfl⟩) | (⟨hne1, hdir1, rfl, rfl, j1, rfl⟩ | ⟨hne1, hdir1, ht1, rfl, rfl, rfl⟩)) |
                  ((⟨hne1, hrel1, ht1, rfl, rfl, rfl⟩ | ⟨hne1, hrel1, rfl, rfl, j1, rfl⟩) | (⟨hne1, hrel1, rfl, rfl, j1, rfl⟩ | ⟨hne1, hrel1, ht1, rfl, rfl, rfl⟩)) <;>
  rcases hc2 with ((⟨_, _, rfl, rfl, heq⟩ | ⟨hne2, hdir2, rfl, rfl, j2, heq⟩) | (⟨hne2, hdir2, rfl, rfl, j2, heq⟩ | ⟨hne2, hdir2, ht2, rfl, rfl, heq⟩)) |
                  ((⟨hne2, hrel2, ht2, rfl, rfl, heq⟩ | ⟨hne2, hrel2, rfl, rfl, j2, heq⟩) | (⟨hne2, hrel2, rfl, rfl, j2, heq⟩ | ⟨hne2, hrel2, ht2, rfl, rfl, heq⟩))
  all_goals try (simp [AccessKind.writes] at hwr; done)
  all_goals try (exact absurd heq (bufAddr_ne_flagAddr _ _ _ _))
  all_goals try (exact absurd heq.symm (bufAddr_ne_flagAddr _ _ _ _))
  all_goals try (apply hnatom; rw [ho1, ho2]; simp [Mode.AtomicFor, Scope.covers]; done)
  -- Remaining plain-memory pairs (bufAddr = bufAddr):
  -- 1. Direct load vs Direct store: `r1 = p2` and `r1 = r2` → contradicts `p2 ≠ r2`
  · rw [bufAddr_eq_iff] at heq; have hne2V : p2.val ≠ r2.val := fun h => hne2 (Fin.ext h); omega
  -- 2. Direct load vs Relay store: `r1 = k4Peer r2 p2` and `r1 = k4Seg r2 p2` → contradicts `k4Peer ≠ k4Seg`
  · rw [bufAddr_eq_iff] at heq; have hnePS := (k4_relay_peer_seg_props hrel2).2.1; omega
  -- 3. Direct store vs Direct load: `p1 = r2` and `r1 = r2` → contradicts `p1 ≠ r1`
  · rw [bufAddr_eq_iff] at heq; have hne1V : p1.val ≠ r1.val := fun h => hne1 (Fin.ext h); omega
  -- 4. Direct store vs Direct store: same `(r, pid, t)` → PO!
  · rw [bufAddr_eq_iff] at heq; exact hpo (by rw [k4Thread_eq_iff]; omega)
  -- 5. Direct store (at `i`) vs Relay load (at `j`): ORDERED BY `k4_hop1_hb_before_hop2_load`!
  · rw [bufAddr_eq_iff] at heq
    have hp1Eq : p1 = r2 := Fin.ext heq.1
    have hr1Eq : r1 = k4SegFin r2 p2 := Fin.ext (by simp [k4SegFin_val]; omega)
    have ht1Eq : t1 = t2 := Fin.ext (by omega)
    have hj1Eq : j1 = j2 := Fin.ext (by omega)
    subst p1; subst r1; subst t1; subst j1
    have hyLd : y = .issued (k4Thread r2.val p2.val t2.val)
        ⟨k4Thread r2.val p2.val t2.val, .access .load (bufAddr r2.val (k4Seg r2.val p2.val * 16 + (4 * t2.val + j2.val))) .plain, .noValue⟩ := by
      have hsh := inv.histShape y (List.mem_of_getElem? hj)
      cases y with
      | segment _ _ _ => rcases hsh with ⟨rfl, rfl, _⟩; simp [Occurrence.access] at hacc2
      | delivered _ _ _ => exact False.elim hsh
      | issued a em =>
        simp only [Occurrence.program?, Option.some.injEq] at hp2; subst hp2
        obtain ⟨k, rv, _, hem, _, _⟩ := inv.threadOk r2 p2 t2
        have hmem : em ∈ agentEmissions (k4Thread r2.val p2.val t2.val) f.history := by
          simp only [agentEmissions, List.mem_filterMap]; exact ⟨_, List.mem_of_getElem? hj, by simp⟩
        rw [hem] at hmem; have hmem' := List.mem_of_mem_take hmem
        unfold k4Events at hmem'
        simp only [k4SegFin_val] at hacc2
        by_cases ht0 : t2.val = 0
        · simp only [hne2, hrel2, Bool.true_eq_false, ht0, ↓reduceIte] at hmem'
          simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false, or_assoc] at hmem'
          rcases hmem' with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
          all_goals try (simp [Occurrence.access, SyncCut.half, SyncCut.phaseObject, Event.accesses, Bump.accesses] at hacc2; done)
          all_goals (simp [Occurrence.access, Event.accesses] at hacc2; simp [← hacc2, ht0])
        · simp only [hne2, hrel2, Bool.true_eq_false, ht0, ↓reduceIte] at hmem'
          simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false, or_assoc] at hmem'
          rcases hmem' with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
          all_goals try (simp [Occurrence.access, SyncCut.half, SyncCut.phaseObject, Event.accesses, Bump.accesses] at hacc2; done)
          all_goals (simp [Occurrence.access, Event.accesses] at hacc2; simp [← hacc2])
    subst hyLd
    obtain ⟨iSt, _, hiSt, hhbSt⟩ := k4_hop1_hb_before_hop2_load w init hfresh run hrel2 hj
    have hiEq : i = iSt := hdirStoreUnique hne1 hdir1 hi hiSt hacc1
      (by simp [Occurrence.access, Event.accesses, k4SegFin_val]) hp1 rfl
    subst hiEq; exact hnhb (by simpa [k4SegFin_val] using hhbSt)
  -- 6. Direct store vs Relay store: `k4IsRelay p1 r1 = false` vs `k4IsRelay (k4Peer r2 p2) (k4Seg r2 p2) = true`!
  · rw [bufAddr_eq_iff] at heq
    have hprp := (k4_relay_peer_seg_props hrel2).1
    have h1 : k4Peer r2.val p2.val = p1.val := heq.1.symm
    have h2 : k4Seg r2.val p2.val = r1.val := by omega
    rw [h1, h2, k4_isRelay_symm, hdir1] at hprp; cases hprp
  -- 7. Relay load (at `i`) vs Direct store (at `j`): IMPOSSIBLE because `k4_hop1_hb_before_hop2_load` gives `j < i`, contradicting `i < j`!
  · rw [bufAddr_eq_iff] at heq
    have hp2Eq : p2 = r1 := Fin.ext heq.1.symm
    have hr2Eq : r2 = k4SegFin r1 p1 := Fin.ext (by simp [k4SegFin_val]; omega)
    have ht2Eq : t2 = t1 := Fin.ext (by omega)
    have hj2Eq : j2 = j1 := Fin.ext (by omega)
    subst p2; subst r2; subst t2; subst j2
    have hxLd : x = .issued (k4Thread r1.val p1.val t1.val)
        ⟨k4Thread r1.val p1.val t1.val, .access .load (bufAddr r1.val (k4Seg r1.val p1.val * 16 + (4 * t1.val + j1.val))) .plain, .noValue⟩ := by
      have hsh := inv.histShape x (List.mem_of_getElem? hi)
      cases x with
      | segment _ _ _ => rcases hsh with ⟨rfl, rfl, _⟩; simp [Occurrence.access] at hacc1
      | delivered _ _ _ => exact False.elim hsh
      | issued a em =>
        simp only [Occurrence.program?, Option.some.injEq] at hp1; subst hp1
        obtain ⟨k, rv, _, hem, _, _⟩ := inv.threadOk r1 p1 t1
        have hmem : em ∈ agentEmissions (k4Thread r1.val p1.val t1.val) f.history := by
          simp only [agentEmissions, List.mem_filterMap]; exact ⟨_, List.mem_of_getElem? hi, by simp⟩
        rw [hem] at hmem; have hmem' := List.mem_of_mem_take hmem
        unfold k4Events at hmem'
        by_cases ht0 : t1.val = 0
        · simp only [hne1, hrel1, Bool.true_eq_false, ht0, ↓reduceIte] at hmem'
          simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false, or_assoc] at hmem'
          rcases hmem' with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
          all_goals try (simp [Occurrence.access, SyncCut.half, SyncCut.phaseObject, Event.accesses, Bump.accesses] at hacc1; done)
          all_goals (simp [Occurrence.access, Event.accesses] at hacc1; simp [← hacc1, ht0])
        · simp only [hne1, hrel1, Bool.true_eq_false, ht0, ↓reduceIte] at hmem'
          simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false, or_assoc] at hmem'
          rcases hmem' with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
          all_goals try (simp [Occurrence.access, SyncCut.half, SyncCut.phaseObject, Event.accesses, Bump.accesses] at hacc1; done)
          all_goals (simp [Occurrence.access, Event.accesses] at hacc1; simp [← hacc1])
    subst hxLd
    obtain ⟨iSt, hltSt, hiSt, _⟩ := k4_hop1_hb_before_hop2_load w init hfresh run hrel1 hi
    have hjEq : j = iSt := hdirStoreUnique hne2 hdir2 hj hiSt
      (by simpa [k4SegFin_val] using hacc2) (by simp [Occurrence.access, Event.accesses, k4SegFin_val]) hp2 rfl
    omega
  -- 8. Relay load vs Relay store: `k4IsRelay r1 (k4Seg r1 p1) = false` vs `k4IsRelay (k4Peer r2 p2) (k4Seg r2 p2) = true`!
  · rw [bufAddr_eq_iff] at heq
    have hprp := (k4_relay_peer_seg_props hrel2).1
    have hdir := (k4_relay_hop1_is_direct hrel1).2.1
    have h1 : k4Peer r2.val p2.val = r1.val := heq.1.symm
    have h2 : k4Seg r2.val p2.val = (k4SegFin r1 p1).val := by simp [k4SegFin_val]; omega
    rw [h1, h2, k4_isRelay_symm, hdir] at hprp; cases hprp
  -- 9. Relay store vs Direct load: `k4Peer r1 p1 = r2` and `k4Seg r1 p1 = r2` → contradicts `k4Peer ≠ k4Seg`
  · rw [bufAddr_eq_iff] at heq; have hnePS := (k4_relay_peer_seg_props hrel1).2.1; omega
  -- 10. Relay store vs Direct store: `k4IsRelay` mismatch!
  · rw [bufAddr_eq_iff] at heq
    have hprp := (k4_relay_peer_seg_props hrel1).1
    have h1 : k4Peer r1.val p1.val = p2.val := heq.1
    have h2 : k4Seg r1.val p1.val = r2.val := by omega
    rw [h1, h2, k4_isRelay_symm, hdir2] at hprp; cases hprp
  -- 11. Relay store vs Relay load: `k4IsRelay` mismatch!
  · rw [bufAddr_eq_iff] at heq
    have hprp := (k4_relay_peer_seg_props hrel1).1
    have hdir := (k4_relay_hop1_is_direct hrel2).2.1
    have h1 : k4Peer r1.val p1.val = r2.val := heq.1
    have h2 : k4Seg r1.val p1.val = (k4SegFin r2 p2).val := by simp [k4SegFin_val]; omega
    rw [h1, h2, k4_isRelay_symm, hdir] at hprp; cases hprp
  -- 12. Relay store vs Relay store: by `k4_relay_unique`, same `(r, pid, t)` → PO!
  · rw [bufAddr_eq_iff] at heq
    obtain ⟨hrEq, hpEq⟩ := k4_relay_unique hrel1 hrel2 heq.1 (by omega)
    exact hpo (by rw [k4Thread_eq_iff, hrEq, hpEq]; exact ⟨rfl, rfl, by omega⟩)

private theorem k4_accessible_buf (a : Agent) (r off : Nat) :
    AccessibleAt k4Symm a (bufAddr r off) :=
  ⟨trivial, by simp [k4Symm, bufAddr]⟩

private theorem k4_accessible_flag (a : Agent) (r off : Nat) :
    AccessibleAt k4Symm a (flagAddr r off) :=
  ⟨trivial, by simp [k4Symm, flagAddr]⟩

/-- **Repaired K4 is Fault-Free (`¬ Fault`) across all reachable prefixes from any `K4FreshFlags ∧ K4Inputs` state.** -/
theorem k4_no_fault (w : CellWrites) (init : DistState)
    (hfresh : K4FreshFlags init) (hin : K4Inputs init)
    {cs f} (run : Run (k4Launch w) ((k4Launch w).initial init) cs f) :
    ¬ Fault (k4Launch w) f := by
  have inv := k4StateInv_run (stScope := "sys") (waitScope := "sys") (waitSem := "acquire")
    (sm := .atomic .sys .release) (wm := .atomic .sys .acquire) w init
    k4Args_ofProgram (k4Start_repaired w) (Or.inl ⟨rfl, rfl⟩) (Or.inl ⟨rfl, rfl, rfl⟩) run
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
      obtain ⟨k, rv, _, hem, _, _⟩ := inv.threadOk r pid tx
      have hme : em ∈ agentEmissions (k4Thread r.val pid.val tx.val) f.history := by
        simp only [agentEmissions, List.mem_filterMap]; exact ⟨_, ho, by simp⟩
      rw [hem] at hme; have hme' := List.mem_of_mem_take hme
      simp only [Occurrence.event?, Option.some.injEq] at hev
      rw [← hev] at heqTr
      unfold k4Events at hme'
      split_ifs at hme' <;>
        (simp only [List.cons_append, List.nil_append, List.mem_cons,
          List.not_mem_nil, or_false] at hme';
         rcases hme' with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
         simp [SyncCut.half] at heqTr)
  have hnoPF : ∀ x, ¬ PendingFence f.toMachine x := by
    rintro x (⟨old, ho, _⟩ | ⟨_, old, ho, _⟩) <;> rw [inv.noPending] at ho <;> cases ho
  rintro (⟨a, cursor, hat, hnostep, hbad⟩ | ⟨o, ho, _⟩)
  · have hex : ∃ r pid t : Fin 4, a = k4Thread r.val pid.val t.val := by
      by_contra h'; push Not at h'; rw [inv.nonThreadNone a h'] at hat; cases hat
    obtain ⟨r, pid, t, rfl⟩ := hex
    obtain ⟨k, rv, _, _, hcur, hrvEq⟩ := inv.threadOk r pid t
    have hsegStep : ∀ (cur : Cursor) (hs : _)
        (hpc : cursor = .ready (K4PC.mk (k4Thread r.val pid.val t.val) (.ok cur) hs))
        (hrun :
          let ctx := (k4Args r.val pid.val t.val).worker
          ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok cur)).reads f.mem = ∅ ∧
          ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok cur)).writes f.mem = ∅ ∧
          ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok cur)).run f.mem = some f.mem),
        False := by
      intro cur hs hpc hrun
      subst hpc
      have hprog := k4RawLaunch_program_of k4Spec k4Args_ofProgram w r pid t
      have hag : (((k4Launch w).program (k4Thread r.val pid.val t.val)).segment
          (K4PC.mk (k4Thread r.val pid.val t.val) (.ok cur) hs)).agent = k4Thread r.val pid.val t.val := by
        simp only [k4Launch, k4LaunchOf, k4ScopeProg, ↓reduceIte, hprog]
        show (k4Args r.val pid.val t.val).worker.agent = k4Thread r.val pid.val t.val
        rw [ScaleArgs.worker_agent]; exact k4Args_threadAgent r.val pid.val t
      have hrd : (((k4Launch w).program (k4Thread r.val pid.val t.val)).segment
          (K4PC.mk (k4Thread r.val pid.val t.val) (.ok cur) hs)).reads f.mem = ∅ := by
        simp only [k4Launch, k4LaunchOf, k4ScopeProg, ↓reduceIte, hprog]; exact hrun.1
      have hwr : (((k4Launch w).program (k4Thread r.val pid.val t.val)).segment
          (K4PC.mk (k4Thread r.val pid.val t.val) (.ok cur) hs)).writes f.mem = ∅ := by
        simp only [k4Launch, k4LaunchOf, k4ScopeProg, ↓reduceIte, hprog]; exact hrun.2.1
      have hok : (((k4Launch w).program (k4Thread r.val pid.val t.val)).segment
          (K4PC.mk (k4Thread r.val pid.val t.val) (.ok cur) hs)).run f.mem = some f.mem := by
        simp only [k4Launch, k4LaunchOf, k4ScopeProg, ↓reduceIte, hprog]; exact hrun.2.2
      exact hnostep ⟨_, step.segment hat rfl hag (fun q hq => by simp [hrd, hwr] at hq) hok⟩
    have hfireOrBlock : ∀ (em : Emission) (kf : List (Option MemCell) → K4PC)
        (hpc : cursor = .waiting em [] kf)
        (hact : em.actor = k4Thread r.val pid.val t.val)
        (hacc : em.event.AccessibleBy k4Symm (k4Thread r.val pid.val t.val))
        (hstep : (∃ m' p' v, Fire (k4Launch w) f.toMachine em m' p' v) ∨
          (∃ c cmp n mo actual, em.data = .noValue ∧ em.event = .wait c cmp n mo ∧
            f.toMachine.count? (k4Launch w).initialCount c = some actual ∧ ¬ cmp.holds actual n)),
        False := by
      intro em kf hpc hact hacc hstep
      subst hpc
      rcases hstep with ⟨m', p', v, hf⟩ | ⟨c, cmp, n, mo, actual, hd, hev, hrd, hdis⟩
      · exact hnostep ⟨_, step.fire hat
          (fun x hx => by simp at hx; subst hx; rw [hact]; simp [Agent.within, k4Thread])
          (.cons (by rw [hact]; exact hacc) (fun _ q _ _ => hnoInFlight q) (hnoPF em) hf (.nil _))⟩
      · apply hbad
        refine ⟨fun x hx => by simp at hx; subst hx; rw [hact]; simp [Agent.within, k4Thread],
          [], em, [], f.toMachine, [], rfl, .nil _, by rw [hact]; exact hacc,
          fun _ q _ _ => hnoInFlight q, Or.inr ⟨c, cmp, n, mo, actual, hd, hev, hrd, hdis⟩⟩
    have hsyncArr : ∀ (ph : Nat) (hpar : ph = 0 ∨ ph = 2) (kf : List (Option MemCell) → K4PC),
        cursor = .waiting ⟨k4Thread r.val pid.val t.val, SyncCut.half ⟨r.val, [pid.val]⟩ 4 ph, .noValue⟩ [] kf → False := by
      intro ph hpar kf hpc
      rcases hpar with rfl | rfl <;>
        (apply hfireOrBlock _ kf hpc rfl (by simp [SyncCut.half, SyncCut.phaseObject, Event.AccessibleBy, Event.accesses, Bump.accesses]);
         exact Or.inl ⟨_, _, _, Fire.bump _ _ (Counter.value (k4Launch w).initialCount f.trace (k4PhaseObj r.val pid.val)) (fun _ => rfl)⟩)
    have hsyncWait : ∀ (ph : Nat) (hpar : ph = 1 ∨ ph = 3) (kf : List (Option MemCell) → K4PC),
        cursor = .waiting ⟨k4Thread r.val pid.val t.val, SyncCut.half ⟨r.val, [pid.val]⟩ 4 ph, .noValue⟩ [] kf → False := by
      intro ph hpar kf hpc
      rcases hpar with rfl | rfl
      · apply hfireOrBlock _ kf hpc rfl (by simp [SyncCut.half, SyncCut.phaseObject, Event.AccessibleBy, Event.accesses])
        by_cases hge : 4 ≤ Counter.value (k4Launch w).initialCount f.trace (k4PhaseObj r.val pid.val)
        · exact Or.inl ⟨_, _, _, Fire.wait _ (k4PhaseObj r.val pid.val) .ge 4 (.atomic .cta .acquire) _ rfl hge⟩
        · exact Or.inr ⟨k4PhaseObj r.val pid.val, .ge, 4, .atomic .cta .acquire, _, rfl, rfl, rfl, hge⟩
      · apply hfireOrBlock _ kf hpc rfl (by simp [SyncCut.half, SyncCut.phaseObject, Event.AccessibleBy, Event.accesses])
        by_cases hge : 8 ≤ Counter.value (k4Launch w).initialCount f.trace (k4PhaseObj r.val pid.val)
        · exact Or.inl ⟨_, _, _, Fire.wait _ (k4PhaseObj r.val pid.val) .ge 8 (.atomic .cta .acquire) _ rfl hge⟩
        · exact Or.inr ⟨k4PhaseObj r.val pid.val, .ge, 8, .atomic .cta .acquire, _, rfl, rfl, rfl, hge⟩
    have hflagWait : ∀ (dstF srcF : Fin 4) (hneF : dstF ≠ srcF) (kf : List (Option MemCell) → K4PC),
        cursor = .waiting ⟨k4Thread r.val pid.val t.val, .wait (.word (flagAddr dstF.val srcF.val)) .eq 11 (.atomic .sys .acquire), .noValue⟩ [] kf → False := by
      intro dstF srcF hneF kf hpc
      apply hfireOrBlock _ kf hpc rfl (by intro _ q _ hq; simp [Event.accesses] at hq; rcases hq with ⟨-, rfl, -⟩; exact k4_accessible_flag _ _ _)
      have hcell : f.mem.cell (flagAddr dstF.val srcF.val) = .of .nat 11 ∨
                   f.mem.cell (flagAddr dstF.val srcF.val) = .of .nat 0 := by
        by_cases hrelF : k4IsRelay srcF.val dstF.val = Bool.false
        · rw [inv.memFlagDirect srcF dstF hneF.symm hrelF]
          split_ifs
          · exact Or.inl rfl
          · exact Or.inr (hfresh dstF srcF hneF)
        · have hrelFT : k4IsRelay dstF.val srcF.val = Bool.true := by
            rw [k4_isRelay_symm]; exact Bool.eq_true_of_not_eq_false hrelF
          obtain ⟨r0, p0, hr0, hp0, hs0⟩ := k4_relay_exists_for hrelFT
          rw [← hp0, ← hs0, inv.memFlagRelay r0 p0 hr0]
          split_ifs
          · exact Or.inl rfl
          · rw [hp0, hs0]; exact Or.inr (hfresh dstF srcF hneF)
      rcases hcell with h11 | h0
      · exact Or.inl ⟨_, _, _, Fire.wait _ (.word (flagAddr dstF.val srcF.val)) .eq 11 (.atomic .sys .acquire) 11 (by simp [Machine.count?, h11]) rfl⟩
      · exact Or.inr ⟨.word (flagAddr dstF.val srcF.val), .eq, 11, .atomic .sys .acquire, 0, rfl, rfl,
          by simp [Machine.count?, h0], by simp [Cmp.holds]⟩
    have hloadFire : ∀ (rB offB : Nat) (kf : List (Option MemCell) → K4PC),
        cursor = .waiting ⟨k4Thread r.val pid.val t.val, .access .load (bufAddr rB offB) .plain, .noValue⟩ [] kf → False := by
      intro rB offB kf hpc
      apply hfireOrBlock _ kf hpc rfl (by intro _ q _ hq; simp [Event.accesses] at hq; rcases hq with ⟨-, rfl, -⟩; exact k4_accessible_buf _ _ _)
      exact Or.inl ⟨_, _, _, Fire.load _ _ _⟩
    have hstoreFire : ∀ (rB offB : Nat) (c : MemCell) (kf : List (Option MemCell) → K4PC),
        cursor = .waiting ⟨k4Thread r.val pid.val t.val, .access .store (bufAddr rB offB) .plain, .store c⟩ [] kf → False := by
      intro rB offB c kf hpc
      apply hfireOrBlock _ kf hpc rfl (by intro _ q _ hq; simp [Event.accesses] at hq; rcases hq with ⟨-, rfl, -⟩; exact k4_accessible_buf _ _ _)
      exact Or.inl ⟨_, _, _, Fire.store _ _ _ _⟩
    have hflagStoreFire : ∀ (rF offF : Nat) (kf : List (Option MemCell) → K4PC),
        cursor = .waiting ⟨k4Thread r.val pid.val t.val, .access .store (flagAddr rF offF) (.atomic .sys .release), .store (.of .nat 11)⟩ [] kf → False := by
      intro rF offF kf hpc
      apply hfireOrBlock _ kf hpc rfl (by intro _ q _ hq; simp [Event.accesses] at hq; rcases hq with ⟨-, rfl, -⟩; exact k4_accessible_flag _ _ _)
      exact Or.inl ⟨_, _, _, Fire.store _ _ _ _⟩
    unfold K4ThreadCursor at hcur
    have hk : k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4 ∨ k = 5 ∨ k = 6 ∨ k = 7 ∨ k = 8 ∨ k = 9 ∨ k = 10 ∨ k = 11 ∨ k = 12 ∨ k = 13 ∨ k = 14 ∨ 15 ≤ k := by omega
    by_cases hpr : pid = r
    · subst pid
      by_cases htr : t = r
      · subst t
        simp only [↓reduceIte] at hcur
        rcases hk with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
        · rcases hcur with ⟨hs, hc⟩ | ⟨kf, hc, _⟩ <;> (rw [hat] at hc; cases hc)
          · exact hsegStep _ hs rfl (by have h := k4_stage_init_waiter_self "sys" "sys" "acquire" r f.mem; exact ⟨h.1, h.2.1, h.2.2.1⟩)
          · exact hsyncArr 0 (Or.inl rfl) kf rfl
        · rcases hcur with ⟨hs, hc⟩ | ⟨kf, hc, _⟩ <;> (rw [hat] at hc; cases hc)
          · exact hsegStep _ hs rfl (by have h := k4_stage_wait_sync_wait r r r f.mem; exact ⟨h.1, h.2.1, h.2.2.1⟩)
          · exact hsyncWait 1 (Or.inl rfl) kf rfl
        · rcases hcur with ⟨hs, hc⟩ | hc <;> (rw [hat] at hc; cases hc)
          exact hsegStep _ hs rfl (by have h := k4_stage_wait_done r r r f.mem; exact ⟨h.1, h.2.1, h.2.2.1⟩)
        all_goals try exact False.elim hcur
        · rcases Nat.exists_eq_add_of_le' hge with ⟨m, rfl⟩; exact False.elim hcur
      · simp only [↓reduceIte, htr] at hcur
        rcases hk with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
        · rcases hcur with ⟨hs, hc⟩ | ⟨kf, hc, _⟩ <;> (rw [hat] at hc; cases hc)
          · exact hsegStep _ hs rfl (by have h := k4_stage_init_waiter_active "sys" "sys" "acquire" (.atomic .sys .acquire) (Or.inl ⟨rfl, rfl, rfl⟩) r t htr f.mem; exact ⟨h.1, h.2.1, h.2.2.1⟩)
          · exact hflagWait r t (Ne.symm htr) kf rfl
        · rcases hcur with ⟨hs, hc⟩ | ⟨kf, hc, _⟩ <;> (rw [hat] at hc; cases hc)
          · exact hsegStep _ hs rfl (by have h := k4_stage_wait_sync_arr r r t f.mem; exact ⟨h.1, h.2.1, h.2.2.1⟩)
          · exact hsyncArr 0 (Or.inl rfl) kf rfl
        · rcases hcur with ⟨hs, hc⟩ | ⟨kf, hc, _⟩ <;> (rw [hat] at hc; cases hc)
          · exact hsegStep _ hs rfl (by have h := k4_stage_wait_sync_wait r r t f.mem; exact ⟨h.1, h.2.1, h.2.2.1⟩)
          · exact hsyncWait 1 (Or.inl rfl) kf rfl
        · rcases hcur with ⟨hs, hc⟩ | hc <;> (rw [hat] at hc; cases hc)
          exact hsegStep _ hs rfl (by have h := k4_stage_wait_done r r t f.mem; exact ⟨h.1, h.2.1, h.2.2.1⟩)
        all_goals try exact False.elim hcur
        · rcases Nat.exists_eq_add_of_le' hge with ⟨m, rfl⟩; exact False.elim hcur
    · by_cases hrel : k4IsRelay r.val pid.val = Bool.false
      · simp only [hpr, hrel, ↓reduceIte] at hcur
        have hStoreErr : ∀ (j : Fin 4),
            PutCut.toScalar (init.cell (bufAddr r.val (r.val * 16 + (4 * t.val + j.val)))) = none → False := by
          intro j hnone
          have his := hin r ⟨4 * t.val + j.val, by omega⟩
          rw [hnone] at his; simp at his
        rcases hk with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
        · rcases hcur with ⟨hs, hc⟩ | ⟨kf, hc, _⟩ <;> (rw [hat] at hc; cases hc)
          · exact hsegStep _ hs rfl (by have h := k4_stage_init_sender "sys" "sys" "acquire" r pid t hpr hrel f.mem; exact ⟨h.1, h.2.1, h.2.2.1⟩)
          · exact hloadFire _ _ kf rfl
        · rcases hcur with ⟨v, hv, ⟨hs, hc⟩ | ⟨kf, hc, _⟩⟩ | ⟨hnone, _, _, _⟩
          · rw [hat] at hc; cases hc; exact hsegStep _ hs rfl (by have h := k4_stage_send_put_store "sys" r pid t hpr hrel 0 v _ (PutCut.ofScalar_toScalar hv) f.mem; exact ⟨h.1, h.2.1, h.2.2.1⟩)
          · rw [hat] at hc; cases hc; exact hstoreFire _ _ _ kf rfl
          · exact hStoreErr 0 hnone
        · rcases hcur with ⟨hs, hc⟩ | ⟨kf, hc, _⟩ <;> (rw [hat] at hc; cases hc)
          · exact hsegStep _ hs rfl (by have h := k4_stage_send_put_load "sys" r pid t hpr hrel 1 f.mem; exact ⟨h.1, h.2.1, h.2.2.1⟩)
          · exact hloadFire _ _ kf rfl
        · rcases hcur with ⟨v, hv, ⟨hs, hc⟩ | ⟨kf, hc, _⟩⟩ | ⟨hnone, _, _, _⟩
          · rw [hat] at hc; cases hc; exact hsegStep _ hs rfl (by have h := k4_stage_send_put_store "sys" r pid t hpr hrel 1 v _ (PutCut.ofScalar_toScalar hv) f.mem; exact ⟨h.1, h.2.1, h.2.2.1⟩)
          · rw [hat] at hc; cases hc; exact hstoreFire _ _ _ kf rfl
          · exact hStoreErr 1 hnone
        · rcases hcur with ⟨hs, hc⟩ | ⟨kf, hc, _⟩ <;> (rw [hat] at hc; cases hc)
          · exact hsegStep _ hs rfl (by have h := k4_stage_send_put_load "sys" r pid t hpr hrel 2 f.mem; exact ⟨h.1, h.2.1, h.2.2.1⟩)
          · exact hloadFire _ _ kf rfl
        · rcases hcur with ⟨v, hv, ⟨hs, hc⟩ | ⟨kf, hc, _⟩⟩ | ⟨hnone, _, _, _⟩
          · rw [hat] at hc; cases hc; exact hsegStep _ hs rfl (by have h := k4_stage_send_put_store "sys" r pid t hpr hrel 2 v _ (PutCut.ofScalar_toScalar hv) f.mem; exact ⟨h.1, h.2.1, h.2.2.1⟩)
          · rw [hat] at hc; cases hc; exact hstoreFire _ _ _ kf rfl
          · exact hStoreErr 2 hnone
        · rcases hcur with ⟨hs, hc⟩ | ⟨kf, hc, _⟩ <;> (rw [hat] at hc; cases hc)
          · exact hsegStep _ hs rfl (by have h := k4_stage_send_put_load "sys" r pid t hpr hrel 3 f.mem; exact ⟨h.1, h.2.1, h.2.2.1⟩)
          · exact hloadFire _ _ kf rfl
        · rcases hcur with ⟨v, hv, ⟨hs, hc⟩ | ⟨kf, hc, _⟩⟩ | ⟨hnone, _, _, _⟩
          · rw [hat] at hc; cases hc; exact hsegStep _ hs rfl (by have h := k4_stage_send_put_store "sys" r pid t hpr hrel 3 v _ (PutCut.ofScalar_toScalar hv) f.mem; exact ⟨h.1, h.2.1, h.2.2.1⟩)
          · rw [hat] at hc; cases hc; exact hstoreFire _ _ _ kf rfl
          · exact hStoreErr 3 hnone
        · rcases hcur with ⟨hs, hc⟩ | ⟨kf, hc, _⟩ <;> (rw [hat] at hc; cases hc)
          · exact hsegStep _ hs rfl (by have h := k4_stage_send_sync_arr "sys" r pid t f.mem; exact ⟨h.1, h.2.1, h.2.2.1⟩)
          · exact hsyncArr 0 (Or.inl rfl) kf rfl
        · rcases hcur with ⟨hs, hc⟩ | ⟨kf, hc, _⟩ <;> (rw [hat] at hc; cases hc)
          · exact hsegStep _ hs rfl (by have h := k4_stage_send_sync_wait "sys" r pid t f.mem; exact ⟨h.1, h.2.1, h.2.2.1⟩)
          · exact hsyncWait 1 (Or.inl rfl) kf rfl
        · by_cases ht0 : t.val = 0
          · have htEq : t = 0 := Fin.ext ht0; subst htEq
            simp only [Fin.val_zero, ↓reduceIte] at hat hcur
            rcases hcur with ⟨hs, hc⟩ | ⟨kf, hc, _⟩ <;> (rw [hat] at hc; cases hc)
            · exact hsegStep _ hs rfl (by have h := k4_stage_send_after_sync_t0 "sys" (.atomic .sys .release) (Or.inl ⟨rfl, rfl⟩) r pid hpr hrel f.mem; exact ⟨h.1, h.2.1, h.2.2.1⟩)
            · exact hflagStoreFire _ _ kf rfl
          · simp only [ht0, ↓reduceIte] at hcur
            rcases hcur with ⟨hs, hc⟩ | hc <;> (rw [hat] at hc; cases hc)
            exact hsegStep _ hs rfl (by have h := k4_stage_send_after_sync_tnz "sys" r pid t ht0 f.mem; exact ⟨h.1, h.2.1, h.2.2.1⟩)
        · by_cases ht0 : t.val = 0
          · have htEq : t = 0 := Fin.ext ht0; subst htEq
            simp only [Fin.val_zero, ↓reduceIte] at hat hcur
            rcases hcur with ⟨hs, hc⟩ | hc <;> (rw [hat] at hc; cases hc)
            exact hsegStep _ hs rfl (by have h := k4_stage_send_done r pid 0 f.mem; exact ⟨h.1, h.2.1, h.2.2.1⟩)
          · simp only [ht0, ↓reduceIte] at hcur
        all_goals try exact False.elim hcur
        · rcases Nat.exists_eq_add_of_le' hge with ⟨m, rfl⟩; exact False.elim hcur
      · have hrelT : k4IsRelay r.val pid.val = Bool.true := Bool.eq_true_of_not_eq_false hrel
        have hRelayErr : ∀ (j : Fin 4) (hltK : (if t.val = 0 then 3 else 2) + 2 * j.val < k),
            PutCut.toScalar (rv j) = none → False := by
          intro j hltK hnone
          rw [hrvEq hfresh hrelT j hltK] at hnone
          have his := hin (k4SegFin r pid) ⟨4 * t.val + j.val, by omega⟩
          simp only [k4SegFin_val] at his; rw [hnone] at his; simp at his
        by_cases ht0 : t.val = 0
        · have htEq : t = 0 := Fin.ext ht0; subst htEq
          simp only [hpr, hrel, Fin.val_zero, ↓reduceIte] at hat hcur
          rcases hk with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
          · rcases hcur with ⟨hs, hc⟩ | ⟨kf, hc, _⟩ <;> (rw [hat] at hc; cases hc)
            · exact hsegStep _ hs rfl (by have h := k4_stage_init_relay_t0 "sys" "sys" "acquire" (.atomic .sys .acquire) (Or.inl ⟨rfl, rfl, rfl⟩) r pid hrelT f.mem; exact ⟨h.1, h.2.1, h.2.2.1⟩)
            · exact hflagWait r (k4SegFin r pid) (k4_relay_hop1_is_direct hrelT).1 kf rfl
          · rcases hcur with ⟨hs, hc⟩ | ⟨kf, hc, _⟩ <;> (rw [hat] at hc; cases hc)
            · exact hsegStep _ hs rfl (by have h := k4_stage_relay_sync1_arr "sys" r pid 0 f.mem; exact ⟨h.1, h.2.1, h.2.2.1⟩)
            · exact hsyncArr 0 (Or.inl rfl) kf rfl
          · rcases hcur with ⟨hs, hc⟩ | ⟨kf, hc, _⟩ <;> (rw [hat] at hc; cases hc)
            · exact hsegStep _ hs rfl (by have h := k4_stage_relay_sync1_wait "sys" r pid 0 f.mem; exact ⟨h.1, h.2.1, h.2.2.1⟩)
            · exact hsyncWait 1 (Or.inl rfl) kf rfl
          · rcases hcur with ⟨hs, hc⟩ | ⟨kf, hc, _⟩ <;> (rw [hat] at hc; cases hc)
            · exact hsegStep _ hs rfl (by have h := k4_stage_relay_after_sync1 "sys" r pid 0 hrelT f.mem; exact ⟨h.1, h.2.1, h.2.2.1⟩)
            · exact hloadFire _ _ kf rfl
          · rcases hcur with ⟨v, hv, ⟨hs, hc⟩ | ⟨kf, hc, _⟩⟩ | ⟨hnone, _, _, _⟩
            · rw [hat] at hc; cases hc; exact hsegStep _ hs rfl (by have h := k4_stage_relay_put_store "sys" r pid 0 hrelT 0 v _ (PutCut.ofScalar_toScalar hv) f.mem; exact ⟨h.1, h.2.1, h.2.2.1⟩)
            · rw [hat] at hc; cases hc; exact hstoreFire _ _ _ kf rfl
            · exact hRelayErr 0 (by simp) hnone
          · rcases hcur with ⟨hs, hc⟩ | ⟨kf, hc, _⟩ <;> (rw [hat] at hc; cases hc)
            · exact hsegStep _ hs rfl (by have h := k4_stage_relay_put_load "sys" r pid 0 hrelT 1 f.mem; exact ⟨h.1, h.2.1, h.2.2.1⟩)
            · exact hloadFire _ _ kf rfl
          · rcases hcur with ⟨v, hv, ⟨hs, hc⟩ | ⟨kf, hc, _⟩⟩ | ⟨hnone, _, _, _⟩
            · rw [hat] at hc; cases hc; exact hsegStep _ hs rfl (by have h := k4_stage_relay_put_store "sys" r pid 0 hrelT 1 v _ (PutCut.ofScalar_toScalar hv) f.mem; exact ⟨h.1, h.2.1, h.2.2.1⟩)
            · rw [hat] at hc; cases hc; exact hstoreFire _ _ _ kf rfl
            · exact hRelayErr 1 (by simp) hnone
          · rcases hcur with ⟨hs, hc⟩ | ⟨kf, hc, _⟩ <;> (rw [hat] at hc; cases hc)
            · exact hsegStep _ hs rfl (by have h := k4_stage_relay_put_load "sys" r pid 0 hrelT 2 f.mem; exact ⟨h.1, h.2.1, h.2.2.1⟩)
            · exact hloadFire _ _ kf rfl
          · rcases hcur with ⟨v, hv, ⟨hs, hc⟩ | ⟨kf, hc, _⟩⟩ | ⟨hnone, _, _, _⟩
            · rw [hat] at hc; cases hc; exact hsegStep _ hs rfl (by have h := k4_stage_relay_put_store "sys" r pid 0 hrelT 2 v _ (PutCut.ofScalar_toScalar hv) f.mem; exact ⟨h.1, h.2.1, h.2.2.1⟩)
            · rw [hat] at hc; cases hc; exact hstoreFire _ _ _ kf rfl
            · exact hRelayErr 2 (by simp) hnone
          · rcases hcur with ⟨hs, hc⟩ | ⟨kf, hc, _⟩ <;> (rw [hat] at hc; cases hc)
            · exact hsegStep _ hs rfl (by have h := k4_stage_relay_put_load "sys" r pid 0 hrelT 3 f.mem; exact ⟨h.1, h.2.1, h.2.2.1⟩)
            · exact hloadFire _ _ kf rfl
          · rcases hcur with ⟨v, hv, ⟨hs, hc⟩ | ⟨kf, hc, _⟩⟩ | ⟨hnone, _, _, _⟩
            · rw [hat] at hc; cases hc; exact hsegStep _ hs rfl (by have h := k4_stage_relay_put_store "sys" r pid 0 hrelT 3 v _ (PutCut.ofScalar_toScalar hv) f.mem; exact ⟨h.1, h.2.1, h.2.2.1⟩)
            · rw [hat] at hc; cases hc; exact hstoreFire _ _ _ kf rfl
            · exact hRelayErr 3 (by simp) hnone
          · rcases hcur with ⟨hs, hc⟩ | ⟨kf, hc, _⟩ <;> (rw [hat] at hc; cases hc)
            · exact hsegStep _ hs rfl (by have h := k4_stage_relay_sync2_arr "sys" r pid 0 f.mem; exact ⟨h.1, h.2.1, h.2.2.1⟩)
            · exact hsyncArr 2 (Or.inr rfl) kf rfl
          · rcases hcur with ⟨hs, hc⟩ | ⟨kf, hc, _⟩ <;> (rw [hat] at hc; cases hc)
            · exact hsegStep _ hs rfl (by have h := k4_stage_relay_sync2_wait "sys" r pid 0 f.mem; exact ⟨h.1, h.2.1, h.2.2.1⟩)
            · exact hsyncWait 3 (Or.inr rfl) kf rfl
          · rcases hcur with ⟨hs, hc⟩ | ⟨kf, hc, _⟩ <;> (rw [hat] at hc; cases hc)
            · exact hsegStep _ hs rfl (by have h := k4_stage_relay_after_sync2_t0 "sys" (.atomic .sys .release) (Or.inl ⟨rfl, rfl⟩) r pid hrelT f.mem; exact ⟨h.1, h.2.1, h.2.2.1⟩)
            · exact hflagStoreFire _ _ kf rfl
          · rcases hcur with ⟨hs, hc⟩ | hc <;> (rw [hat] at hc; cases hc)
            exact hsegStep _ hs rfl (by have h := k4_stage_relay_done r pid 0 f.mem; exact ⟨h.1, h.2.1, h.2.2.1⟩)
          · rcases Nat.exists_eq_add_of_le' hge with ⟨m, rfl⟩; exact False.elim hcur
        · simp only [hpr, hrel, ht0, ↓reduceIte] at hcur
          rcases hk with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
          · rcases hcur with ⟨hs, hc⟩ | ⟨kf, hc, _⟩ <;> (rw [hat] at hc; cases hc)
            · exact hsegStep _ hs rfl (by have h := k4_stage_init_relay_tnz "sys" "sys" "acquire" r pid t hrelT ht0 f.mem; exact ⟨h.1, h.2.1, h.2.2.1⟩)
            · exact hsyncArr 0 (Or.inl rfl) kf rfl
          · rcases hcur with ⟨hs, hc⟩ | ⟨kf, hc, _⟩ <;> (rw [hat] at hc; cases hc)
            · exact hsegStep _ hs rfl (by have h := k4_stage_relay_sync1_wait "sys" r pid t f.mem; exact ⟨h.1, h.2.1, h.2.2.1⟩)
            · exact hsyncWait 1 (Or.inl rfl) kf rfl
          · rcases hcur with ⟨hs, hc⟩ | ⟨kf, hc, _⟩ <;> (rw [hat] at hc; cases hc)
            · exact hsegStep _ hs rfl (by have h := k4_stage_relay_after_sync1 "sys" r pid t hrelT f.mem; exact ⟨h.1, h.2.1, h.2.2.1⟩)
            · exact hloadFire _ _ kf rfl
          · rcases hcur with ⟨v, hv, ⟨hs, hc⟩ | ⟨kf, hc, _⟩⟩ | ⟨hnone, _, _, _⟩
            · rw [hat] at hc; cases hc; exact hsegStep _ hs rfl (by have h := k4_stage_relay_put_store "sys" r pid t hrelT 0 v _ (PutCut.ofScalar_toScalar hv) f.mem; exact ⟨h.1, h.2.1, h.2.2.1⟩)
            · rw [hat] at hc; cases hc; exact hstoreFire _ _ _ kf rfl
            · exact hRelayErr 0 (by simp [ht0]) hnone
          · rcases hcur with ⟨hs, hc⟩ | ⟨kf, hc, _⟩ <;> (rw [hat] at hc; cases hc)
            · exact hsegStep _ hs rfl (by have h := k4_stage_relay_put_load "sys" r pid t hrelT 1 f.mem; exact ⟨h.1, h.2.1, h.2.2.1⟩)
            · exact hloadFire _ _ kf rfl
          · rcases hcur with ⟨v, hv, ⟨hs, hc⟩ | ⟨kf, hc, _⟩⟩ | ⟨hnone, _, _, _⟩
            · rw [hat] at hc; cases hc; exact hsegStep _ hs rfl (by have h := k4_stage_relay_put_store "sys" r pid t hrelT 1 v _ (PutCut.ofScalar_toScalar hv) f.mem; exact ⟨h.1, h.2.1, h.2.2.1⟩)
            · rw [hat] at hc; cases hc; exact hstoreFire _ _ _ kf rfl
            · exact hRelayErr 1 (by simp [ht0]) hnone
          · rcases hcur with ⟨hs, hc⟩ | ⟨kf, hc, _⟩ <;> (rw [hat] at hc; cases hc)
            · exact hsegStep _ hs rfl (by have h := k4_stage_relay_put_load "sys" r pid t hrelT 2 f.mem; exact ⟨h.1, h.2.1, h.2.2.1⟩)
            · exact hloadFire _ _ kf rfl
          · rcases hcur with ⟨v, hv, ⟨hs, hc⟩ | ⟨kf, hc, _⟩⟩ | ⟨hnone, _, _, _⟩
            · rw [hat] at hc; cases hc; exact hsegStep _ hs rfl (by have h := k4_stage_relay_put_store "sys" r pid t hrelT 2 v _ (PutCut.ofScalar_toScalar hv) f.mem; exact ⟨h.1, h.2.1, h.2.2.1⟩)
            · rw [hat] at hc; cases hc; exact hstoreFire _ _ _ kf rfl
            · exact hRelayErr 2 (by simp [ht0]) hnone
          · rcases hcur with ⟨hs, hc⟩ | ⟨kf, hc, _⟩ <;> (rw [hat] at hc; cases hc)
            · exact hsegStep _ hs rfl (by have h := k4_stage_relay_put_load "sys" r pid t hrelT 3 f.mem; exact ⟨h.1, h.2.1, h.2.2.1⟩)
            · exact hloadFire _ _ kf rfl
          · rcases hcur with ⟨v, hv, ⟨hs, hc⟩ | ⟨kf, hc, _⟩⟩ | ⟨hnone, _, _, _⟩
            · rw [hat] at hc; cases hc; exact hsegStep _ hs rfl (by have h := k4_stage_relay_put_store "sys" r pid t hrelT 3 v _ (PutCut.ofScalar_toScalar hv) f.mem; exact ⟨h.1, h.2.1, h.2.2.1⟩)
            · rw [hat] at hc; cases hc; exact hstoreFire _ _ _ kf rfl
            · exact hRelayErr 3 (by simp [ht0]) hnone
          · rcases hcur with ⟨hs, hc⟩ | ⟨kf, hc, _⟩ <;> (rw [hat] at hc; cases hc)
            · exact hsegStep _ hs rfl (by have h := k4_stage_relay_sync2_arr "sys" r pid t f.mem; exact ⟨h.1, h.2.1, h.2.2.1⟩)
            · exact hsyncArr 2 (Or.inr rfl) kf rfl
          · rcases hcur with ⟨hs, hc⟩ | ⟨kf, hc, _⟩ <;> (rw [hat] at hc; cases hc)
            · exact hsegStep _ hs rfl (by have h := k4_stage_relay_sync2_wait "sys" r pid t f.mem; exact ⟨h.1, h.2.1, h.2.2.1⟩)
            · exact hsyncWait 3 (Or.inr rfl) kf rfl
          · rcases hcur with ⟨hs, hc⟩ | hc <;> (rw [hat] at hc; cases hc)
            exact hsegStep _ hs rfl (by have h := k4_stage_relay_after_sync2_tnz "sys" r pid t ht0 f.mem; exact ⟨h.1, h.2.1, h.2.2.1⟩)
          all_goals try exact False.elim hcur
          · rcases Nat.exists_eq_add_of_le' hge with ⟨m, rfl⟩; exact False.elim hcur
  · rw [inv.noPending] at ho; cases ho

/-- **Universal Postcondition on Every Completed Execution of Repaired K4:**
`K4Result init f.mem ∧ K4Flags f.mem` (matching S7 `allGather` across all 4 ranks × 4 segments × 16 elements). -/
theorem k4_post (w : CellWrites) (init : DistState)
    (hfresh : K4FreshFlags init) (_hin : K4Inputs init)
    {cs f} (run : Run (k4Launch w) ((k4Launch w).initial init) cs f) (done : Complete f) :
    K4Result init f.mem ∧ K4Flags f.mem := by
  have inv := k4StateInv_run (stScope := "sys") (waitScope := "sys") (waitSem := "acquire")
    (sm := .atomic .sys .release) (wm := .atomic .sys .acquire) w init
    k4Args_ofProgram (k4Start_repaired w) (Or.inl ⟨rfl, rfl⟩) (Or.inl ⟨rfl, rfl, rfl⟩) run
  have hlenDirect : ∀ (src dst t : Fin 4), src ≠ dst → k4IsRelay src.val dst.val = Bool.false →
      (agentEmissions (k4Thread src.val dst.val t.val) f.history).length = if t.val = 0 then 11 else 10 := by
    intro src dst t hne hdir
    obtain ⟨k, rv, hkle, hem, hcur, _⟩ := inv.threadOk src dst t
    have hpc : f.pc (k4Thread src.val dst.val t.val) = none := done.1 _
    unfold K4ThreadCursor at hcur
    simp only [hne.symm, hdir, hpc, ↓reduceIte] at hcur
    have hk : k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4 ∨ k = 5 ∨ k = 6 ∨ k = 7 ∨ k = 8 ∨ k = 9 ∨ k = 10 ∨ k = 11 ∨ 12 ≤ k := by omega
    have hkeq : k = if t.val = 0 then 11 else 10 := by
      rcases hk with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
      all_goals try ((rcases hcur with ⟨_, h⟩ | ⟨_, h, _⟩ <;> cases h); done)
      all_goals try (rcases hcur with ⟨_, _, ⟨_, h⟩ | ⟨_, h, _⟩⟩ | ⟨_, _, _, h⟩ <;> cases h)
      · by_cases ht0 : t.val = 0
        · simp only [ht0, ↓reduceIte] at hcur; rcases hcur with ⟨_, h⟩ | ⟨_, h, _⟩ <;> cases h
        · simp [ht0]
      · by_cases ht0 : t.val = 0
        · simp [ht0]
        · simp only [ht0, ↓reduceIte] at hcur
      · rcases Nat.exists_eq_add_of_le' hge with ⟨m, rfl⟩; exact False.elim hcur
    rw [hem, List.length_take, Nat.min_eq_left hkle, hkeq]
  have hlenRelay : ∀ (r pid t : Fin 4), k4IsRelay r.val pid.val = Bool.true →
      (agentEmissions (k4Thread r.val pid.val t.val) f.history).length = if t.val = 0 then 14 else 12 := by
    intro r pid t hrel
    have hpr : pid ≠ r := (k4_relay_peer_seg_props hrel).2.2.2.2
    obtain ⟨k, rv, hkle, hem, hcur, _⟩ := inv.threadOk r pid t
    have hpc : f.pc (k4Thread r.val pid.val t.val) = none := done.1 _
    unfold K4ThreadCursor at hcur
    have hk : k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4 ∨ k = 5 ∨ k = 6 ∨ k = 7 ∨ k = 8 ∨ k = 9 ∨ k = 10 ∨ k = 11 ∨ k = 12 ∨ k = 13 ∨ k = 14 ∨ 15 ≤ k := by omega
    have hkeq : k = if t.val = 0 then 14 else 12 := by
      by_cases ht0 : t.val = 0
      · have htEq : t = 0 := Fin.ext ht0; subst htEq
        simp only [Fin.val_zero] at hpc
        simp only [hpr, hrel, Bool.true_eq_false, Fin.val_zero, hpc, ↓reduceIte] at hcur ⊢
        rcases hk with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
        all_goals try ((rcases hcur with ⟨_, h⟩ | ⟨_, h, _⟩ <;> cases h); done)
        all_goals try (rcases hcur with ⟨_, _, ⟨_, h⟩ | ⟨_, h, _⟩⟩ | ⟨_, _, _, h⟩ <;> cases h)
        · rfl
        · rcases Nat.exists_eq_add_of_le' hge with ⟨m, rfl⟩; exact False.elim hcur
      · simp only [hpr, hrel, Bool.true_eq_false, ht0, hpc, ↓reduceIte] at hcur ⊢
        rcases hk with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
        all_goals try ((rcases hcur with ⟨_, h⟩ | ⟨_, h, _⟩ <;> cases h); done)
        all_goals try (rcases hcur with ⟨_, _, ⟨_, h⟩ | ⟨_, h, _⟩⟩ | ⟨_, _, _, h⟩ <;> cases h)
        · rfl
        · rcases Nat.exists_eq_add_of_le' hge with ⟨m, rfl⟩; exact False.elim hcur
    rw [hem, List.length_take, Nat.min_eq_left hkle, hkeq]
  constructor
  · intro dst src off
    by_cases heq : dst = src
    · subst heq; exact inv.memSelf dst off
    · let t : Fin 4 := ⟨off.val / 4, by omega⟩
      let j : Fin 4 := ⟨off.val % 4, by omega⟩
      have hoff : 4 * t.val + j.val = off.val := by simp [t, j]; omega
      by_cases hdir : k4IsRelay src.val dst.val = Bool.false
      · have hmem := inv.memDirect src dst (Ne.symm heq) hdir t j (by
          rw [hlenDirect src dst t (Ne.symm heq) hdir]; by_cases ht : t.val = 0 <;> simp [ht] <;> omega)
        simpa [hoff] using hmem
      · have hrel : k4IsRelay dst.val src.val = Bool.true := by
          rw [k4_isRelay_symm]; exact Bool.eq_true_of_not_eq_false hdir
        obtain ⟨r0, p0, hr0, hp0, hs0⟩ := k4_relay_exists_for hrel
        have hmem := inv.memRelay hfresh r0 p0 hr0 t j (by
          rw [hlenRelay r0 p0 t hr0]; by_cases ht : t.val = 0 <;> simp [ht] <;> omega)
        simpa [hp0, hs0, hoff] using hmem
  · intro dst src hne
    by_cases hdir : k4IsRelay src.val dst.val = Bool.false
    · rw [inv.memFlagDirect src dst hne.symm hdir]
      have hl := hlenDirect src dst 0 hne.symm hdir; simp only [Fin.val_zero, ↓reduceIte] at hl
      rw [hl]; rfl
    · have hrel : k4IsRelay dst.val src.val = Bool.true := by
        rw [k4_isRelay_symm]; exact Bool.eq_true_of_not_eq_false hdir
      obtain ⟨r0, p0, hr0, hp0, hs0⟩ := k4_relay_exists_for hrel
      rw [← hp0, ← hs0, inv.memFlagRelay r0 p0 hr0]
      have hl := hlenRelay r0 p0 0 hr0; simp only [Fin.val_zero, ↓reduceIte] at hl
      rw [hl]; rfl


/-! ## 8. Constructive Completing Schedule, `ImplementsAll`, Concrete Witness, and AST Negative Controls -/

private theorem run_trans {P : Type} {l : Launch P} {s t u : Config P} {cs1 cs2 : Schedule}
    (r1 : Run l s cs1 t) (r2 : Run l t cs2 u) : Run l s (cs1 ++ cs2) u := by
  induction r1 with
  | nil => exact r2
  | cons st _ ih => exact Run.cons st (ih r2)

private theorem k4_run_seg_fire {p : Program} {w : CellWrites} {s : Config K4PC}
    {r pid t : Fin 4} {cur : Cursor} {hs : _} {em : Emission}
    {kf : List (Option MemCell) → Except String Cursor} {m' : DistState} {pend' : List Outstanding}
    {v : Option MemCell}
    (hargs : ∀ r pid t : Fin 4, k4ArgsOf? p r.val pid.val t.val = .ok (k4Args r.val pid.val t.val))
    (hpc : s.pc (k4Thread r.val pid.val t.val) =
      some (.ready (K4PC.mk (k4Thread r.val pid.val t.val) (.ok cur) hs)))
    (hnoIF : ∀ q, ¬ InFlight s.trace q)
    (hpend : s.pending = [])
    (hact : em.actor = k4Thread r.val pid.val t.val)
    (hacc : em.event.AccessibleBy k4Symm (k4Thread r.val pid.val t.val))
    (hstep :
      let ctx := (k4Args r.val pid.val t.val).worker
      ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok cur)).reads s.mem = ∅ ∧
      ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok cur)).writes s.mem = ∅ ∧
      ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok cur)).run s.mem = some s.mem ∧
      (Nested.programWithPutBlock ctx k4SigRegion).next (.ok cur) s.mem = .emitGroup em [] kf)
    (hfire : Fire (k4LaunchOf p w)
      { s.toMachine with history := s.history ++ [.segment (k4Thread r.val pid.val t.val) ∅ ∅] }
      em m' pend' v) :
    let a := k4Thread r.val pid.val t.val
    let kf' : List (Option MemCell) → K4PC := fun vs =>
      if hs' : ∀ q, kf vs = .ok q → Expr.Scoped a q.names then K4PC.mk a (kf vs) hs'
      else K4PC.mk a (.error "unscoped") (fun _ h' => by cases h')
    let u : Config K4PC :=
      { mem := m', history := s.history ++ [.segment a ∅ ∅, .issued a em],
        pending := pend', pc := Function.update s.pc a (some (.ready (kf' [v]))) }
    Run (k4LaunchOf p w) s [.agent a, .agent a] u := by
  intro a kf' u
  have hprog := k4RawLaunch_program_of p hargs w r pid t
  have hag : (((k4LaunchOf p w).program a).segment (K4PC.mk a (.ok cur) hs)).agent = a := by
    simp only [a, k4LaunchOf, k4ScopeProg, ↓reduceIte, hprog]
    show (k4Args r.val pid.val t.val).worker.agent = k4Thread r.val pid.val t.val
    rw [ScaleArgs.worker_agent]; exact k4Args_threadAgent r.val pid.val t
  have hrd : (((k4LaunchOf p w).program a).segment (K4PC.mk a (.ok cur) hs)).reads s.mem = ∅ := by
    simp only [a, k4LaunchOf, k4ScopeProg, ↓reduceIte, hprog]; exact hstep.1
  have hwr : (((k4LaunchOf p w).program a).segment (K4PC.mk a (.ok cur) hs)).writes s.mem = ∅ := by
    simp only [a, k4LaunchOf, k4ScopeProg, ↓reduceIte, hprog]; exact hstep.2.1
  have hrun : (((k4LaunchOf p w).program a).segment (K4PC.mk a (.ok cur) hs)).run s.mem = some s.mem := by
    simp only [a, k4LaunchOf, k4ScopeProg, ↓reduceIte, hprog]; exact hstep.2.2.1
  have hnx : ((k4LaunchOf p w).program a).next (K4PC.mk a (.ok cur) hs) s.mem = .emitGroup em [] kf' := by
    simp only [a, k4LaunchOf, k4ScopeProg, ↓reduceIte, hprog, hstep.2.2.2, hact, and_self, kf']
  have st1 := step.segment (l := k4LaunchOf p w) hpc rfl hag (fun q hq => by simp [a, hrd, hwr] at hq) hrun
  let sMid : Config K4PC :=
    { mem := s.mem, history := s.history ++ [.segment a ∅ ∅], pending := s.pending,
      pc := Function.update s.pc a (some (.waiting em [] kf')) }
  have st1' : step (k4LaunchOf p w) s (.agent a) sMid := by
    simpa only [a, sMid, hrd, hwr, hnx, Next.cursor] using st1
  have hifMid : ∀ q, ¬ InFlight sMid.trace q := by
    intro q ⟨tr, hpos, hdst⟩
    apply hnoIF q ⟨tr, ?_, hdst⟩
    simpa [sMid, Transfer.pending, Machine.trace, Occurrence.event?] using hpos
  have hnoPF : ¬ PendingFence sMid.toMachine em := by
    rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> dsimp only [sMid] at ho <;> rw [hpend] at ho <;> cases ho
  have hfg : FireGroup (k4LaunchOf p w) a sMid.toMachine [em]
      { mem := m', history := s.history ++ [.segment a ∅ ∅, .issued a em], pending := pend' } [v] := by
    have h1 := FireGroup.cons (l := k4LaunchOf p w) (program := a) (s := sMid.toMachine)
      (by rw [hact]; exact hacc) (fun _ q _ _ => hifMid q) hnoPF hfire (.nil _)
    simpa only [sMid, List.append_assoc, List.cons_append, List.nil_append] using h1
  have st2 := step.fire (l := k4LaunchOf p w) (s := sMid)
    (Function.update_self a _ s.pc)
    (fun x hx => by simp at hx; subst hx; rw [hact]; simp [Agent.within, a, k4Thread]) hfg
  have st2' : step (k4LaunchOf p w) sMid (.agent a) u := by
    simpa only [u, sMid, Function.update_idem] using st2
  exact Run.cons st1' (Run.cons st2' (.nil _))

private theorem k4_run_finish {p : Program} {w : CellWrites} {s : Config K4PC}
    {r pid t : Fin 4} {cur : Cursor} {hs : _}
    (hargs : ∀ r pid t : Fin 4, k4ArgsOf? p r.val pid.val t.val = .ok (k4Args r.val pid.val t.val))
    (hpc : s.pc (k4Thread r.val pid.val t.val) =
      some (.ready (K4PC.mk (k4Thread r.val pid.val t.val) (.ok cur) hs)))
    (hstep :
      let ctx := (k4Args r.val pid.val t.val).worker
      ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok cur)).reads s.mem = ∅ ∧
      ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok cur)).writes s.mem = ∅ ∧
      ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok cur)).run s.mem = some s.mem ∧
      (Nested.programWithPutBlock ctx k4SigRegion).next (.ok cur) s.mem = .finish) :
    let a := k4Thread r.val pid.val t.val
    let u : Config K4PC :=
      { mem := s.mem, history := s.history ++ [.segment a ∅ ∅],
        pending := s.pending, pc := Function.update s.pc a none }
    Run (k4LaunchOf p w) s [.agent a] u := by
  intro a u
  have hprog := k4RawLaunch_program_of p hargs w r pid t
  have hag : (((k4LaunchOf p w).program a).segment (K4PC.mk a (.ok cur) hs)).agent = a := by
    simp only [a, k4LaunchOf, k4ScopeProg, ↓reduceIte, hprog]
    show (k4Args r.val pid.val t.val).worker.agent = k4Thread r.val pid.val t.val
    rw [ScaleArgs.worker_agent]; exact k4Args_threadAgent r.val pid.val t
  have hrd : (((k4LaunchOf p w).program a).segment (K4PC.mk a (.ok cur) hs)).reads s.mem = ∅ := by
    simp only [a, k4LaunchOf, k4ScopeProg, ↓reduceIte, hprog]; exact hstep.1
  have hwr : (((k4LaunchOf p w).program a).segment (K4PC.mk a (.ok cur) hs)).writes s.mem = ∅ := by
    simp only [a, k4LaunchOf, k4ScopeProg, ↓reduceIte, hprog]; exact hstep.2.1
  have hrun : (((k4LaunchOf p w).program a).segment (K4PC.mk a (.ok cur) hs)).run s.mem = some s.mem := by
    simp only [a, k4LaunchOf, k4ScopeProg, ↓reduceIte, hprog]; exact hstep.2.2.1
  have hnx : ((k4LaunchOf p w).program a).next (K4PC.mk a (.ok cur) hs) s.mem = .finish := by
    simp only [a, k4LaunchOf, k4ScopeProg, ↓reduceIte, hprog, hstep.2.2.2]
  have st1 := step.segment (l := k4LaunchOf p w) hpc rfl hag (fun q hq => by simp [a, hrd, hwr] at hq) hrun
  exact Run.cons (by simpa only [a, u, hrd, hwr, hnx, Next.cursor] using st1) (.nil _)

/-- Run one Direct Sender thread `(src, dst, t)` through its 4 `put_block` pairs + CTA barrier arrival. -/
private theorem k4_run_direct_to_arr {p : Program} {stScope waitScope waitSem : String}
    {w : CellWrites}
    (hargs : ∀ r pid t : Fin 4, k4ArgsOf? p r.val pid.val t.val = .ok (k4Args r.val pid.val t.val))
    {src dst t : Fin 4} (hne : src ≠ dst) (hdir : k4IsRelay src.val dst.val = Bool.false)
    {init : DistState} (hin : K4Inputs init)
    {s : Config K4PC}
    (hpc : ∃ hs, s.pc (k4Thread src.val dst.val t.val) =
      some (.ready (K4PC.mk (k4Thread src.val dst.val t.val) (.ok (k4InitCur stScope waitScope waitSem src.val dst.val t.val)) hs)))
    (hmemS : ∀ j : Fin 4, s.mem.cell (bufAddr src.val (src.val * 16 + (4 * t.val + j.val))) =
      init.cell (bufAddr src.val (src.val * 16 + (4 * t.val + j.val))))
    (hpend : s.pending = []) (hnoIF : ∀ q, ¬ InFlight s.trace q) :
    ∃ cs u, Run (k4LaunchOf p w) s cs u ∧
      u.pending = [] ∧ (∀ q, ¬ InFlight u.trace q) ∧
      (∃ hs, u.pc (k4Thread src.val dst.val t.val) =
        some (.ready (K4PC.mk (k4Thread src.val dst.val t.val) (.ok (k4SendSyncWaitCur stScope src.val dst.val t.val)) hs))) ∧
      (∀ a, a ≠ k4Thread src.val dst.val t.val → u.pc a = s.pc a) ∧
      (∀ q, (∀ j : Fin 4, q ≠ bufAddr dst.val (src.val * 16 + (4 * t.val + j.val))) → u.mem.cell q = s.mem.cell q) ∧
      (∀ j : Fin 4, u.mem.cell (bufAddr dst.val (src.val * 16 + (4 * t.val + j.val))) =
        init.cell (bufAddr src.val (src.val * 16 + (4 * t.val + j.val)))) ∧
      (∀ o ∈ u.history, o ∈ s.history ∨ o.program? = some (k4Thread src.val dst.val t.val)) ∧
      Counter.value (k4LaunchOf p w).initialCount u.trace (k4PhaseObj src.val dst.val) =
        Counter.value (k4LaunchOf p w).initialCount s.trace (k4PhaseObj src.val dst.val) + 1 := by
  let a := k4Thread src.val dst.val t.val
  have hPutPair : ∀ (j : Fin 4) (cur0 nextC : Cursor) (s0 : Config K4PC) (hs0 : _),
      s0.pc a = some (.ready (K4PC.mk a (.ok cur0) hs0)) →
      s0.pending = [] → (∀ q, ¬ InFlight s0.trace q) →
      s0.mem.cell (bufAddr src.val (src.val * 16 + (4 * t.val + j.val))) =
        init.cell (bufAddr src.val (src.val * 16 + (4 * t.val + j.val))) →
      (let ctx := (k4Args src.val dst.val t.val).worker
       ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok cur0)).reads s0.mem = ∅ ∧
       ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok cur0)).writes s0.mem = ∅ ∧
       ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok cur0)).run s0.mem = some s0.mem ∧
       (Nested.programWithPutBlock ctx k4SigRegion).next (.ok cur0) s0.mem =
         .emitGroup ⟨a, .access .load (bufAddr src.val (src.val * 16 + (4 * t.val + j.val))) .plain, .noValue⟩ []
           (PutCut.loadResult fun v => k4SendPutCur stScope src.val dst.val t.val (2 * j.val + 1) v)) →
      (if j.val + 1 < 4 then k4SendPutCur stScope src.val dst.val t.val (2 * j.val + 2) none
       else k4SendSyncArrCur stScope src.val dst.val t.val) = nextC →
      Expr.Scoped a nextC.names →
      ∃ cs1 s1, Run (k4LaunchOf p w) s0 cs1 s1 ∧
        s1.pending = [] ∧ (∀ q, ¬ InFlight s1.trace q) ∧
        (∃ hs1, s1.pc a = some (.ready (K4PC.mk a (.ok nextC) hs1))) ∧
        (∀ b, b ≠ a → s1.pc b = s0.pc b) ∧
        s1.mem = w.put s0.mem (bufAddr dst.val (src.val * 16 + (4 * t.val + j.val)))
          (init.cell (bufAddr src.val (src.val * 16 + (4 * t.val + j.val)))) ∧
        (∀ o ∈ s1.history, o ∈ s0.history ∨ o.program? = some a) ∧
        Counter.value (k4LaunchOf p w).initialCount s1.trace (k4PhaseObj src.val dst.val) =
          Counter.value (k4LaunchOf p w).initialCount s0.trace (k4PhaseObj src.val dst.val) := by
    intro j cur0 nextC s0 hs0 hpc0 hp0 hif0 hcell hstepL hnextEq hscN
    have rL := k4_run_seg_fire (w := w) hargs hpc0 hif0 hp0 rfl
      (by intro _ q _ hq; simp [Event.accesses] at hq; rcases hq with ⟨-, rfl, -⟩; exact k4_accessible_buf _ _ _)
      hstepL (Fire.load _ _ _)
    obtain ⟨v, hv⟩ := Option.isSome_iff_exists.1 (hin src ⟨4 * t.val + j.val, by omega⟩)
    have hkfL := k4Scope_sendLoad_cont stScope src dst t j (s0.mem.cell (bufAddr src.val (src.val * 16 + (4 * t.val + j.val))))
    rw [hcell, hv] at hkfL
    obtain ⟨hsMid, hmidEq⟩ := hkfL
    have hstS := k4_stage_send_put_store stScope src dst t hne.symm hdir j v _ (PutCut.ofScalar_toScalar hv) s0.mem
    rw [hnextEq] at hstS
    have hifMid : ∀ q, ¬ InFlight ((s0.history ++ [Occurrence.segment a ∅ ∅, Occurrence.issued a ⟨a, .access .load (bufAddr src.val (src.val * 16 + (4 * t.val + j.val))) .plain, .noValue⟩]).filterMap Occurrence.event?) q := by
      intro q ⟨tr, hpos, hdst⟩
      apply hif0 q ⟨tr, ?_, hdst⟩
      simpa [Transfer.pending, Machine.trace, Occurrence.event?] using hpos
    let sMidL : Config K4PC :=
      { mem := s0.mem,
        history := s0.history ++ [Occurrence.segment a ∅ ∅, Occurrence.issued a ⟨a, .access .load (bufAddr src.val (src.val * 16 + (4 * t.val + j.val))) .plain, .noValue⟩],
        pending := s0.pending,
        pc := Function.update s0.pc a (some (.ready (K4PC.mk a (.ok (k4SendPutCur stScope src.val dst.val t.val (2 * j.val + 1) (some v))) hsMid))) }
    have rL' : Run (k4LaunchOf p w) s0 [Choice.agent a, Choice.agent a] sMidL := by
      simpa only [sMidL, a, hcell, hmidEq] using rL
    have rS := k4_run_seg_fire (w := w) hargs (s := sMidL)
      (Function.update_self a _ s0.pc) hifMid hp0 rfl
      (by intro _ q _ hq; simp [Event.accesses] at hq; rcases hq with ⟨-, rfl, -⟩; exact k4_accessible_buf _ _ _)
      hstS (Fire.store _ _ _ _)
    obtain ⟨hs1, h1Eq⟩ := k4Scope_const_cont (nextCur := nextC) hscN [none]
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
  have hstep0 := k4_stage_init_sender stScope waitScope waitSem src dst t hne.symm hdir s.mem
  obtain ⟨_, s1, r0, hp1, hif1, ⟨hs1, hpc1⟩, hpcO1, hm1, hh1, hc1⟩ := hPutPair 0 _ (k4SendPutCur stScope src.val dst.val t.val 2 none) s hs0 hpc0 hpend hnoIF (hmemS 0)
    (by simpa [Nat.add_zero] using hstep0) rfl (k4PutBind_scoped (k4SendBaseNames_scoped src.val dst.val t.val) 2 none (fun _ h => by cases h))
  have hneS : ∀ (o1 o2 : Nat), bufAddr src.val o2 ≠ bufAddr dst.val o1 := fun _ _ h => by
    rw [bufAddr_eq_iff] at h; exact hne (Fin.ext h.1)
  have hcell1 : s1.mem.cell (bufAddr src.val (src.val * 16 + (4 * t.val + 1))) = init.cell (bufAddr src.val (src.val * 16 + (4 * t.val + 1))) := by
    rw [hm1, w.read_other _ _ _ _ (hneS _ _)]; exact hmemS 1
  obtain ⟨_, s2, r1, hp2, hif2, ⟨hs2, hpc2⟩, hpcO2, hm2, hh2, hc2⟩ := hPutPair 1 _ (k4SendPutCur stScope src.val dst.val t.val 4 none) s1 hs1 hpc1 hp1 hif1 hcell1
    (k4_stage_send_put_load stScope src dst t hne.symm hdir 1 s1.mem) rfl (k4PutBind_scoped (k4SendBaseNames_scoped src.val dst.val t.val) 4 none (fun _ h => by cases h))
  have hcell2 : s2.mem.cell (bufAddr src.val (src.val * 16 + (4 * t.val + 2))) = init.cell (bufAddr src.val (src.val * 16 + (4 * t.val + 2))) := by
    rw [hm2, w.read_other _ _ _ _ (hneS _ _), hm1, w.read_other _ _ _ _ (hneS _ _)]; exact hmemS 2
  obtain ⟨_, s3, r2, hp3, hif3, ⟨hs3, hpc3⟩, hpcO3, hm3, hh3, hc3⟩ := hPutPair 2 _ (k4SendPutCur stScope src.val dst.val t.val 6 none) s2 hs2 hpc2 hp2 hif2 hcell2
    (k4_stage_send_put_load stScope src dst t hne.symm hdir 2 s2.mem) rfl (k4PutBind_scoped (k4SendBaseNames_scoped src.val dst.val t.val) 6 none (fun _ h => by cases h))
  have hcell3 : s3.mem.cell (bufAddr src.val (src.val * 16 + (4 * t.val + 3))) = init.cell (bufAddr src.val (src.val * 16 + (4 * t.val + 3))) := by
    rw [hm3, w.read_other _ _ _ _ (hneS _ _), hm2, w.read_other _ _ _ _ (hneS _ _), hm1, w.read_other _ _ _ _ (hneS _ _)]; exact hmemS 3
  obtain ⟨_, s4, r3, hp4, hif4, ⟨hs4, hpc4⟩, hpcO4, hm4, hh4, hc4⟩ := hPutPair 3 _ (k4SendSyncArrCur stScope src.val dst.val t.val) s3 hs3 hpc3 hp3 hif3 hcell3
    (k4_stage_send_put_load stScope src dst t hne.symm hdir 3 s3.mem) rfl (k4SendBaseNames_scoped src.val dst.val t.val)
  have hfireArr : Fire (k4LaunchOf p w)
      { s4.toMachine with history := s4.history ++ [.segment a ∅ ∅] }
      ⟨a, SyncCut.half ⟨src.val, [dst.val]⟩ 4 0, .noValue⟩
      s4.mem s4.pending none := by
    dsimp [SyncCut.half, SyncCut.phaseObject]
    exact Fire.bump _ _ (Counter.value (k4LaunchOf p w).initialCount s4.trace (k4PhaseObj src.val dst.val))
      (fun _ => by simp [Machine.count?, Machine.trace, Occurrence.event?, k4PhaseObj, SyncCut.phaseObject])
  have rArr := k4_run_seg_fire (w := w) hargs hpc4 hif4 hp4 rfl
    (by simp [SyncCut.half, SyncCut.phaseObject, Event.AccessibleBy, Event.accesses, Bump.accesses])
    (k4_stage_send_sync_arr stScope src dst t s4.mem) hfireArr
  obtain ⟨hs5, h5Eq⟩ := k4Scope_const_cont (nextCur := k4SendSyncWaitCur stScope src.val dst.val t.val) (k4Scoped_cons_int (k4SendBaseNames_scoped src.val dst.val t.val)) [none]
  refine ⟨_, _, run_trans (run_trans (run_trans (run_trans r0 r1) r2) r3) rArr, hp4, ?_,
    ⟨hs5, by dsimp only; rw [Function.update_self, h5Eq]⟩,
    fun b hb => by dsimp only; rw [Function.update_of_ne hb, hpcO4 b hb, hpcO3 b hb, hpcO2 b hb, hpcO1 b hb],
    fun q hneQ => by
      rw [hm4, w.read_other _ _ _ _ (hneQ 3), hm3, w.read_other _ _ _ _ (hneQ 2),
          hm2, w.read_other _ _ _ _ (hneQ 1), hm1, w.read_other _ _ _ _ (hneQ 0)],
    fun j => by
      simp only [Fin.val_zero, Fin.val_one, Fin.val_two, show (3 : Fin 4).val = 3 from rfl] at hm1 hm2 hm3 hm4
      fin_cases j <;> dsimp only
      · rw [hm4, w.read_other _ _ _ _ (by intro h; rw [bufAddr_eq_iff] at h; omega),
            hm3, w.read_other _ _ _ _ (by intro h; rw [bufAddr_eq_iff] at h; omega),
            hm2, w.read_other _ _ _ _ (by intro h; rw [bufAddr_eq_iff] at h; omega), hm1, w.read_same]
      · rw [hm4, w.read_other _ _ _ _ (by intro h; rw [bufAddr_eq_iff] at h; omega),
            hm3, w.read_other _ _ _ _ (by intro h; rw [bufAddr_eq_iff] at h; omega), hm2, w.read_same]
      · rw [hm4, w.read_other _ _ _ _ (by intro h; rw [bufAddr_eq_iff] at h; omega), hm3, w.read_same]
      · rw [hm4, w.read_same],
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
  · have hstepC : Counter.value (k4LaunchOf p w).initialCount
        ({ mem := s4.mem,
           history := s4.history ++ [Occurrence.segment a ∅ ∅,
             Occurrence.issued a ⟨a, SyncCut.half ⟨src.val, [dst.val]⟩ 4 0, .noValue⟩],
           pending := s4.pending } : Machine).trace (k4PhaseObj src.val dst.val) =
        Counter.value (k4LaunchOf p w).initialCount s4.trace (k4PhaseObj src.val dst.val) + 1 := by
      simp [Counter.value, Machine.trace, List.filterMap_append, List.foldl_append, Occurrence.event?,
        SyncCut.half, k4PhaseObj, Event.bump?, SignalOp.apply]
    dsimp only; rw [hstepC, hc4, hc3, hc2, hc1]

/-- Finish Direct Sender thread `t = 0` from `k4SendSyncWaitCur` (barrier wait, flag store, finish). -/
private theorem k4_run_direct_t0_finish {p : Program} {stScope : String} {sm : Dist.Mode}
    {w : CellWrites}
    (hargs : ∀ r pid t : Fin 4, k4ArgsOf? p r.val pid.val t.val = .ok (k4Args r.val pid.val t.val))
    (hmem : (stScope = "sys" ∧ sm = .atomic .sys .release) ∨ (stScope = "gpu" ∧ sm = .atomic .gpu .release))
    {src dst : Fin 4} (hne : src ≠ dst) (hdir : k4IsRelay src.val dst.val = Bool.false)
    {s4 : Config K4PC}
    (hpc4_0 : ∃ hs0, s4.pc (k4Thread src.val dst.val 0) =
      some (.ready (K4PC.mk (k4Thread src.val dst.val 0) (.ok (k4SendSyncWaitCur stScope src.val dst.val 0)) hs0)))
    (hp4 : s4.pending = []) (hif4 : ∀ q, ¬ InFlight s4.trace q)
    (hge4 : 4 ≤ Counter.value (k4LaunchOf p w).initialCount s4.trace (k4PhaseObj src.val dst.val)) :
    ∃ cs5 s5, Run (k4LaunchOf p w) s4 cs5 s5 ∧
      s5.mem = w.put s4.mem (flagAddr dst.val src.val) (.of .nat 11) ∧
      s5.pending = [] ∧ (∀ q, ¬ InFlight s5.trace q) ∧
      s5.pc (k4Thread src.val dst.val 0) = none ∧
      (∀ a, a ≠ k4Thread src.val dst.val 0 → s5.pc a = s4.pc a) ∧
      (∀ o ∈ s5.history, o ∈ s4.history ∨ o.program? = some (k4Thread src.val dst.val 0)) ∧
      4 ≤ Counter.value (k4LaunchOf p w).initialCount s5.trace (k4PhaseObj src.val dst.val) := by
  obtain ⟨hs0, hpc0⟩ := hpc4_0
  have rW0 := k4_run_seg_fire (w := w) (r := src) (pid := dst) (t := 0) hargs hpc0 hif4 hp4 rfl
    (by simp [SyncCut.half, SyncCut.phaseObject, Event.AccessibleBy, Event.accesses])
    (k4_stage_send_sync_wait stScope src dst 0 s4.mem)
    (by dsimp [SyncCut.half, SyncCut.phaseObject]; exact Fire.wait _ (k4PhaseObj src.val dst.val) .ge 4 (.atomic .cta .acquire) _ rfl (by
      simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil, Occurrence.event?, List.append_nil]; exact hge4))
  obtain ⟨hsA0, hA0Eq⟩ := k4Scope_const_cont (nextCur := k4SendAfterSyncCur stScope src.val dst.val 0) (k4Scoped_cons_int (k4Scoped_cons_int (k4SendBaseNames_scoped src.val dst.val 0))) [none]
  let s5a : Config K4PC :=
    { mem := s4.mem,
      history := s4.history ++ [Occurrence.segment (k4Thread src.val dst.val 0) ∅ ∅,
        Occurrence.issued (k4Thread src.val dst.val 0) ⟨k4Thread src.val dst.val 0, SyncCut.half ⟨src.val, [dst.val]⟩ 4 1, .noValue⟩],
      pending := s4.pending,
      pc := Function.update s4.pc (k4Thread src.val dst.val 0) (some (.ready (K4PC.mk (k4Thread src.val dst.val 0) (.ok (k4SendAfterSyncCur stScope src.val dst.val 0)) hsA0))) }
  have rW0' : Run (k4LaunchOf p w) s4 [Choice.agent (k4Thread src.val dst.val 0), Choice.agent (k4Thread src.val dst.val 0)] s5a := by
    simpa only [s5a, hA0Eq, SyncCut.phaseObject, k4PhaseObj, Fin.val_zero] using rW0
  have hif5a : ∀ q, ¬ InFlight s5a.trace q := by
    intro q ⟨tr, hpos, hdst⟩; apply hif4 q ⟨tr, ?_, hdst⟩
    simpa [s5a, Transfer.pending, Machine.trace, Occurrence.event?, SyncCut.half] using hpos
  have rSt0 := k4_run_seg_fire (w := w) (r := src) (pid := dst) (t := 0) hargs (s := s5a)
    (Function.update_self _ _ _) hif5a hp4 rfl
    (by intro _ q _ hq; simp [Event.accesses] at hq; rcases hq with ⟨-, rfl, -⟩; exact k4_accessible_flag _ _ _)
    (k4_stage_send_after_sync_t0 stScope sm hmem src dst hne.symm hdir s4.mem) (Fire.store _ _ _ _)
  obtain ⟨hsD0, hD0Eq⟩ := k4Scope_const_cont (nextCur := k4SendDoneCur src.val dst.val 0) (k4Scoped_cons_int (k4Scoped_cons_int (k4SendBaseNames_scoped src.val dst.val 0))) [none]
  let s5b : Config K4PC :=
    { mem := w.put s4.mem (flagAddr dst.val src.val) (.of .nat 11),
      history := s5a.history ++ [Occurrence.segment (k4Thread src.val dst.val 0) ∅ ∅,
        Occurrence.issued (k4Thread src.val dst.val 0) ⟨k4Thread src.val dst.val 0, .access .store (flagAddr dst.val src.val) sm, .store (.of .nat 11)⟩],
      pending := s4.pending,
      pc := Function.update s5a.pc (k4Thread src.val dst.val 0) (some (.ready (K4PC.mk (k4Thread src.val dst.val 0) (.ok (k4SendDoneCur src.val dst.val 0)) hsD0))) }
  have rSt0' : Run (k4LaunchOf p w) s5a [Choice.agent (k4Thread src.val dst.val 0), Choice.agent (k4Thread src.val dst.val 0)] s5b := by
    simpa only [s5b, s5a, hD0Eq, Fin.val_zero] using rSt0
  have rFin0 := k4_run_finish (w := w) (r := src) (pid := dst) (t := 0) hargs (s := s5b) (Function.update_self _ _ _) (k4_stage_send_done src dst 0 _)
  let s5 : Config K4PC :=
    { mem := s5b.mem, history := s5b.history ++ [Occurrence.segment (k4Thread src.val dst.val 0) ∅ ∅],
      pending := s4.pending, pc := Function.update s5b.pc (k4Thread src.val dst.val 0) none }
  have rFin0' : Run (k4LaunchOf p w) s5b [Choice.agent (k4Thread src.val dst.val 0)] s5 := by
    simpa only [s5, s5b, Fin.val_zero] using rFin0
  refine ⟨_, s5, run_trans (run_trans rW0' rSt0') rFin0', rfl, hp4, ?_, by dsimp only [s5]; rw [Function.update_self],
    fun a ha => by dsimp only [s5, s5b, s5a]; rw [Function.update_of_ne ha, Function.update_of_ne ha, Function.update_of_ne ha], ?_, ?_⟩
  · intro q ⟨tr, hpos, hdst⟩; apply hif5a q ⟨tr, ?_, hdst⟩
    simpa [s5, s5b, Transfer.pending, Machine.trace, Occurrence.event?, SyncCut.half] using hpos
  · intro o ho; dsimp only [s5, s5b, s5a] at ho
    simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at ho
    rcases ho with ((ho | rfl | rfl) | rfl | rfl) | rfl
    · exact Or.inl ho
    · exact Or.inr rfl
    · exact Or.inr rfl
    · exact Or.inr rfl
    · exact Or.inr rfl
    · exact Or.inr rfl
  · simp only [s5, s5b, s5a, Counter.value, Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
      Occurrence.event?, List.foldl_append, List.foldl_nil, SyncCut.half, Event.bump?]
    exact hge4

/-- Finish Direct Sender thread `t ≠ 0` from `k4SendSyncWaitCur` (barrier wait + finish). -/
private theorem k4_run_direct_tnz_finish {p : Program} {stScope : String} {w : CellWrites}
    (hargs : ∀ r pid t : Fin 4, k4ArgsOf? p r.val pid.val t.val = .ok (k4Args r.val pid.val t.val))
    {src dst t : Fin 4} (htnz : t.val ≠ 0) {s0 : Config K4PC}
    (hpc0 : ∃ hs, s0.pc (k4Thread src.val dst.val t.val) =
      some (.ready (K4PC.mk (k4Thread src.val dst.val t.val) (.ok (k4SendSyncWaitCur stScope src.val dst.val t.val)) hs)))
    (hp0 : s0.pending = []) (hif0 : ∀ q, ¬ InFlight s0.trace q)
    (hge0 : 4 ≤ Counter.value (k4LaunchOf p w).initialCount s0.trace (k4PhaseObj src.val dst.val)) :
    ∃ cs1 s1, Run (k4LaunchOf p w) s0 cs1 s1 ∧
      s1.mem = s0.mem ∧ s1.pending = [] ∧ (∀ q, ¬ InFlight s1.trace q) ∧
      s1.pc (k4Thread src.val dst.val t.val) = none ∧
      (∀ a, a ≠ k4Thread src.val dst.val t.val → s1.pc a = s0.pc a) ∧
      (∀ o ∈ s1.history, o ∈ s0.history ∨ o.program? = some (k4Thread src.val dst.val t.val)) ∧
      4 ≤ Counter.value (k4LaunchOf p w).initialCount s1.trace (k4PhaseObj src.val dst.val) := by
  obtain ⟨hs0, hpc0'⟩ := hpc0
  have rW := k4_run_seg_fire (w := w) hargs hpc0' hif0 hp0 rfl
    (by simp [SyncCut.half, SyncCut.phaseObject, Event.AccessibleBy, Event.accesses])
    (k4_stage_send_sync_wait stScope src dst t s0.mem)
    (by dsimp [SyncCut.half, SyncCut.phaseObject]; exact Fire.wait _ (k4PhaseObj src.val dst.val) .ge 4 (.atomic .cta .acquire) _ rfl (by
      simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil, Occurrence.event?, List.append_nil]; exact hge0))
  obtain ⟨hsA, hAEq⟩ := k4Scope_const_cont (nextCur := k4SendAfterSyncCur stScope src.val dst.val t.val) (k4Scoped_cons_int (k4Scoped_cons_int (k4SendBaseNames_scoped src.val dst.val t.val))) [none]
  let sA : Config K4PC :=
    { mem := s0.mem,
      history := s0.history ++ [Occurrence.segment (k4Thread src.val dst.val t.val) ∅ ∅,
        Occurrence.issued (k4Thread src.val dst.val t.val) ⟨k4Thread src.val dst.val t.val, SyncCut.half ⟨src.val, [dst.val]⟩ 4 1, .noValue⟩],
      pending := s0.pending,
      pc := Function.update s0.pc (k4Thread src.val dst.val t.val) (some (.ready (K4PC.mk (k4Thread src.val dst.val t.val) (.ok (k4SendAfterSyncCur stScope src.val dst.val t.val)) hsA))) }
  have rW' : Run (k4LaunchOf p w) s0 [Choice.agent (k4Thread src.val dst.val t.val), Choice.agent (k4Thread src.val dst.val t.val)] sA := by
    simpa only [sA, hAEq, SyncCut.phaseObject, k4PhaseObj] using rW
  have rF := k4_run_finish (w := w) hargs (s := sA)
    (Function.update_self _ _ _) (k4_stage_send_after_sync_tnz stScope src dst t htnz s0.mem)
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

/-- Run an entire Direct Sender CTA `(src, dst)` (all 4 threads) from `k4InitCur` to `none`! -/
private theorem k4_run_direct_cta {p : Program} {stScope waitScope waitSem : String} {sm : Dist.Mode}
    {w : CellWrites}
    (hargs : ∀ r pid t : Fin 4, k4ArgsOf? p r.val pid.val t.val = .ok (k4Args r.val pid.val t.val))
    (hmem : (stScope = "sys" ∧ sm = .atomic .sys .release) ∨ (stScope = "gpu" ∧ sm = .atomic .gpu .release))
    {src dst : Fin 4} (hne : src ≠ dst) (hdir : k4IsRelay src.val dst.val = Bool.false)
    {init : DistState} (hin : K4Inputs init)
    {s : Config K4PC}
    (hpc : ∀ t : Fin 4, ∃ hs, s.pc (k4Thread src.val dst.val t.val) =
      some (.ready (K4PC.mk (k4Thread src.val dst.val t.val) (.ok (k4InitCur stScope waitScope waitSem src.val dst.val t.val)) hs)))
    (hmemS : ∀ r' : Fin 4, ∀ off : Fin 16,
      s.mem.cell (bufAddr r'.val (r'.val * 16 + off.val)) = init.cell (bufAddr r'.val (r'.val * 16 + off.val)))
    (hpend : s.pending = []) (hnoIF : ∀ q, ¬ InFlight s.trace q) :
    ∃ cs u, Run (k4LaunchOf p w) s cs u ∧
      u.pending = [] ∧ (∀ q, ¬ InFlight u.trace q) ∧
      (∀ t : Fin 4, u.pc (k4Thread src.val dst.val t.val) = none) ∧
      (∀ a, (∀ t : Fin 4, a ≠ k4Thread src.val dst.val t.val) → u.pc a = s.pc a) ∧
      u.mem.cell (flagAddr dst.val src.val) = .of .nat 11 ∧
      (∀ q, q.region = bufReg `symm_flag → q ≠ flagAddr dst.val src.val → u.mem.cell q = s.mem.cell q) ∧
      (∀ r' : Fin 4, ∀ off : Fin 16,
        u.mem.cell (bufAddr r'.val (r'.val * 16 + off.val)) = init.cell (bufAddr r'.val (r'.val * 16 + off.val))) ∧
      (∀ s' d' : Fin 4, ∀ k' : Fin 16, s' ≠ d' → (d' ≠ dst ∨ s' ≠ src) →
        u.mem.cell (bufAddr d'.val (s'.val * 16 + k'.val)) = s.mem.cell (bufAddr d'.val (s'.val * 16 + k'.val))) ∧
      (∀ off : Fin 16, u.mem.cell (bufAddr dst.val (src.val * 16 + off.val)) = init.cell (bufAddr src.val (src.val * 16 + off.val))) ∧
      (∀ o ∈ u.history, o ∈ s.history ∨ ∃ t : Fin 4, o.program? = some (k4Thread src.val dst.val t.val)) := by
  -- Phase 1: all 4 threads run `put_block` + barrier arrival
  have hneSelf : ∀ (r' : Fin 4) (off : Fin 16) (t' j' : Fin 4),
      bufAddr r'.val (r'.val * 16 + off.val) ≠ bufAddr dst.val (src.val * 16 + (4 * t'.val + j'.val)) := by
    intro r' off t' j' heq; rw [bufAddr_eq_iff] at heq; have hneV : src.val ≠ dst.val := fun h => hne (Fin.ext h); omega
  obtain ⟨_, s1, r1, hp1, hif1, hpc1_0, hpcO1, hpres1, hdst1, hh1, hc1⟩ :=
    k4_run_direct_to_arr (w := w) (t := 0) hargs hne hdir hin (hpc 0) (fun j => hmemS src ⟨4 * 0 + j.val, by omega⟩) hpend hnoIF
  obtain ⟨_, s2, r2, hp2, hif2, hpc2_1, hpcO2, hpres2, hdst2, hh2, hc2⟩ :=
    k4_run_direct_to_arr (w := w) (t := 1) hargs hne hdir hin (by rw [hpcO1 _ (by simp [k4Thread_eq_iff])]; exact hpc 1)
      (fun j => by simpa [Fin.val_one] using (hpres1 _ (hneSelf src ⟨4 * 1 + j.val, by omega⟩ 0)).trans (hmemS src ⟨4 * 1 + j.val, by omega⟩)) hp1 hif1
  obtain ⟨_, s3, r3, hp3, hif3, hpc3_2, hpcO3, hpres3, hdst3, hh3, hc3⟩ :=
    k4_run_direct_to_arr (w := w) (t := 2) hargs hne hdir hin
      (by rw [hpcO2 _ (by simp [k4Thread_eq_iff]), hpcO1 _ (by simp [k4Thread_eq_iff])]; exact hpc 2)
      (fun j => by simpa [Fin.val_two] using ((hpres2 _ (hneSelf src ⟨4 * 2 + j.val, by omega⟩ 1)).trans (hpres1 _ (hneSelf src ⟨4 * 2 + j.val, by omega⟩ 0))).trans (hmemS src ⟨4 * 2 + j.val, by omega⟩)) hp2 hif2
  obtain ⟨_, s4, r4, hp4, hif4, hpc4_3, hpcO4, hpres4, hdst4, hh4, hc4⟩ :=
    k4_run_direct_to_arr (w := w) (t := 3) hargs hne hdir hin
      (by rw [hpcO3 _ (by simp [k4Thread_eq_iff]), hpcO2 _ (by simp [k4Thread_eq_iff]), hpcO1 _ (by simp [k4Thread_eq_iff])]; exact hpc 3)
      (fun j => by
        have h3v : (3 : Fin 4).val = 3 := rfl
        simpa [h3v] using (((hpres3 _ (hneSelf src ⟨4 * 3 + j.val, by omega⟩ 2)).trans (hpres2 _ (hneSelf src ⟨4 * 3 + j.val, by omega⟩ 1))).trans (hpres1 _ (hneSelf src ⟨4 * 3 + j.val, by omega⟩ 0))).trans (hmemS src ⟨4 * 3 + j.val, by omega⟩)) hp3 hif3
  have hge4 : 4 ≤ Counter.value (k4LaunchOf p w).initialCount s4.trace (k4PhaseObj src.val dst.val) := by
    rw [hc4, hc3, hc2, hc1]; omega
  -- Phase 2: thread 0 waits, stores `flagAddr dst src := 11`, finishes; threads 1, 2, 3 wait + finish!
  obtain ⟨_, s5, r5, hm5, hp5, hif5, hpc5_0, hpc5O, hh5, hge5⟩ :=
    k4_run_direct_t0_finish (w := w) hargs hmem hne hdir
      (by rw [hpcO4 _ (by simp [k4Thread_eq_iff]), hpcO3 _ (by simp [k4Thread_eq_iff]), hpcO2 _ (by simp [k4Thread_eq_iff])]; exact hpc1_0)
      hp4 hif4 hge4
  obtain ⟨_, s6, r6, hm6, hp6, hif6, hpc6_1, hpcO6, hh6, hge6⟩ :=
    k4_run_direct_tnz_finish (w := w) (t := 1) hargs (by decide)
      (by rw [hpc5O _ (by simp [k4Thread_eq_iff]), hpcO4 _ (by simp [k4Thread_eq_iff]), hpcO3 _ (by simp [k4Thread_eq_iff])]; exact hpc2_1) hp5 hif5 hge5
  obtain ⟨_, s7, r7, hm7, hp7, hif7, hpc7_2, hpcO7, hh7, hge7⟩ :=
    k4_run_direct_tnz_finish (w := w) (t := 2) hargs (by decide)
      (by rw [hpcO6 _ (by simp [k4Thread_eq_iff]), hpc5O _ (by simp [k4Thread_eq_iff]), hpcO4 _ (by simp [k4Thread_eq_iff])]; exact hpc3_2) hp6 hif6 hge6
  obtain ⟨_, s8, r8, hm8, hp8, hif8, hpc8_3, hpcO8, hh8, _⟩ :=
    k4_run_direct_tnz_finish (w := w) (t := 3) hargs (by decide)
      (by rw [hpcO7 _ (by simp [k4Thread_eq_iff]), hpcO6 _ (by simp [k4Thread_eq_iff]), hpc5O _ (by simp [k4Thread_eq_iff])]; exact hpc4_3) hp7 hif7 hge7
  have hmEq : s8.mem = w.put s4.mem (flagAddr dst.val src.val) (.of .nat 11) := by rw [hm8, hm7, hm6, hm5]
  refine ⟨_, s8, run_trans (run_trans (run_trans (run_trans r1 r2) r3) r4)
    (run_trans (run_trans (run_trans r5 r6) r7) r8),
    hp8, hif8, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro t; fin_cases t
    · rw [hpcO8 _ (by simp [k4Thread_eq_iff]), hpcO7 _ (by simp [k4Thread_eq_iff]), hpcO6 _ (by simp [k4Thread_eq_iff])]; exact hpc5_0
    · rw [hpcO8 _ (by simp [k4Thread_eq_iff]), hpcO7 _ (by simp [k4Thread_eq_iff])]; exact hpc6_1
    · rw [hpcO8 _ (by simp [k4Thread_eq_iff])]; exact hpc7_2
    · exact hpc8_3
  · intro a hneA
    have h0 := hneA 0; simp only [Fin.val_zero] at h0
    rw [hpcO8 a (hneA 3), hpcO7 a (hneA 2), hpcO6 a (hneA 1), hpc5O a h0,
        hpcO4 a (hneA 3), hpcO3 a (hneA 2), hpcO2 a (hneA 1), hpcO1 a (hneA 0)]
  · rw [hmEq, w.read_same]
  · intro q hreg hneQ
    have hneB : ∀ (t' j' : Fin 4), q ≠ bufAddr dst.val (src.val * 16 + (4 * t'.val + j'.val)) := fun _ _ heq => by
      subst heq; exact buf_ne_flag hreg
    rw [hmEq, w.read_other _ _ _ _ hneQ, hpres4 _ (hneB 3), hpres3 _ (hneB 2), hpres2 _ (hneB 1), hpres1 _ (hneB 0)]
  · intro r' off
    rw [hmEq, w.read_other _ _ _ _ (bufAddr_ne_flagAddr _ _ _ _),
        hpres4 _ (hneSelf r' off 3), hpres3 _ (hneSelf r' off 2), hpres2 _ (hneSelf r' off 1), hpres1 _ (hneSelf r' off 0), hmemS r' off]
  · intro s' d' k' _ hneSD
    have hneB : ∀ (t' j' : Fin 4), bufAddr d'.val (s'.val * 16 + k'.val) ≠ bufAddr dst.val (src.val * 16 + (4 * t'.val + j'.val)) := by
      intro t' j' heq; rw [bufAddr_eq_iff] at heq
      rcases hneSD with h1 | h2
      · exact h1 (Fin.ext heq.1)
      · exact h2 (Fin.ext (by omega))
    rw [hmEq, w.read_other _ _ _ _ (bufAddr_ne_flagAddr _ _ _ _),
        hpres4 _ (hneB 3), hpres3 _ (hneB 2), hpres2 _ (hneB 1), hpres1 _ (hneB 0)]
  · intro off
    rw [hmEq, w.read_other _ _ _ _ (bufAddr_ne_flagAddr _ _ _ _)]
    obtain ⟨t, htVal⟩ : ∃ t : Fin 4, t.val = off.val / 4 := ⟨⟨off.val / 4, by omega⟩, rfl⟩
    let j : Fin 4 := ⟨off.val % 4, by omega⟩
    have hoff : 4 * t.val + j.val = off.val := by rw [htVal]; simp [j]; omega
    rw [← hoff]
    have hneT : ∀ (t1 t2 : Fin 4), t1 ≠ t2 → ∀ j1 j2 : Fin 4,
        bufAddr dst.val (src.val * 16 + (4 * t1.val + j1.val)) ≠ bufAddr dst.val (src.val * 16 + (4 * t2.val + j2.val)) := by
      intro t1 t2 hne12 j1 j2 heq; rw [bufAddr_eq_iff] at heq; exact hne12 (Fin.ext (by omega))
    rcases (show t = 0 ∨ t = 1 ∨ t = 2 ∨ t = 3 by omega) with rfl | rfl | rfl | rfl
    · rw [hpres4 _ (hneT 0 3 (by decide) j), hpres3 _ (hneT 0 2 (by decide) j), hpres2 _ (hneT 0 1 (by decide) j)]; exact hdst1 j
    · rw [hpres4 _ (hneT 1 3 (by decide) j), hpres3 _ (hneT 1 2 (by decide) j)]; exact hdst2 j
    · rw [hpres4 _ (hneT 2 3 (by decide) j)]; exact hdst3 j
    · exact hdst4 j
  · intro o ho
    rcases hh8 o ho with ho | h; swap; exact Or.inr ⟨3, h⟩
    rcases hh7 o ho with ho | h; swap; exact Or.inr ⟨2, h⟩
    rcases hh6 o ho with ho | h; swap; exact Or.inr ⟨1, h⟩
    rcases hh5 o ho with ho | h; swap; exact Or.inr ⟨0, h⟩
    rcases hh4 o ho with ho | h; swap; exact Or.inr ⟨3, h⟩
    rcases hh3 o ho with ho | h; swap; exact Or.inr ⟨2, h⟩
    rcases hh2 o ho with ho | h; swap; exact Or.inr ⟨1, h⟩
    rcases hh1 o ho with ho | h; swap; exact Or.inr ⟨0, h⟩
    exact Or.inl ho


/-- Run one Hop-2 Relay thread `(r, pid, t)` from `k4RelaySync1WaitCur` (with `counter ≥ 4`) through
Barrier 1 wait, its 4 `put_block` load/store pairs, and Barrier 2 arrival (`k4RelaySync2WaitCur`). -/
private theorem k4_run_relay_mid_to_b2 {p : Program} {stScope : String} {w : CellWrites}
    (hargs : ∀ r pid t : Fin 4, k4ArgsOf? p r.val pid.val t.val = .ok (k4Args r.val pid.val t.val))
    {r pid t : Fin 4} (hrel : k4IsRelay r.val pid.val = Bool.true)
    {init : DistState} (hin : K4Inputs init)
    {s : Config K4PC}
    (hpc : ∃ hs, s.pc (k4Thread r.val pid.val t.val) =
      some (.ready (K4PC.mk (k4Thread r.val pid.val t.val) (.ok (k4RelaySync1WaitCur stScope r.val pid.val t.val)) hs)))
    (hmemSeg : ∀ j : Fin 4, s.mem.cell (bufAddr r.val (k4Seg r.val pid.val * 16 + (4 * t.val + j.val))) =
      init.cell (bufAddr (k4Seg r.val pid.val) (k4Seg r.val pid.val * 16 + (4 * t.val + j.val))))
    (hpend : s.pending = []) (hnoIF : ∀ q, ¬ InFlight s.trace q)
    (hge4 : 4 ≤ Counter.value (k4LaunchOf p w).initialCount s.trace (k4PhaseObj r.val pid.val)) :
    ∃ cs u, Run (k4LaunchOf p w) s cs u ∧
      u.pending = [] ∧ (∀ q, ¬ InFlight u.trace q) ∧
      (∃ hs, u.pc (k4Thread r.val pid.val t.val) =
        some (.ready (K4PC.mk (k4Thread r.val pid.val t.val) (.ok (k4RelaySync2WaitCur stScope r.val pid.val t.val)) hs))) ∧
      (∀ a, a ≠ k4Thread r.val pid.val t.val → u.pc a = s.pc a) ∧
      (∀ q, (∀ j : Fin 4, q ≠ bufAddr (k4Peer r.val pid.val) (k4Seg r.val pid.val * 16 + (4 * t.val + j.val))) →
        u.mem.cell q = s.mem.cell q) ∧
      Counter.value (k4LaunchOf p w).initialCount u.trace (k4PhaseObj r.val pid.val) =
        Counter.value (k4LaunchOf p w).initialCount s.trace (k4PhaseObj r.val pid.val) + 1 := by
  have hprp := k4_relay_peer_seg_props hrel
  let a := k4Thread r.val pid.val t.val
  let seg := k4SegFin r pid
  -- 1. Barrier 1 wait (`SyncCut.half ⟨r, [pid]⟩ 4 1`)
  obtain ⟨hs0, hpc0⟩ := hpc
  have rB1W := k4_run_seg_fire (w := w) hargs hpc0 hnoIF hpend rfl
    (by simp [SyncCut.half, SyncCut.phaseObject, Event.AccessibleBy, Event.accesses])
    (k4_stage_relay_sync1_wait stScope r pid t s.mem)
    (by dsimp [SyncCut.half, SyncCut.phaseObject]; exact Fire.wait _ (k4PhaseObj r.val pid.val) .ge 4 (.atomic .cta .acquire) _ rfl (by
      simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil, Occurrence.event?, List.append_nil]; exact hge4))
  obtain ⟨hsA1, hA1Eq⟩ := k4Scope_const_cont (nextCur := k4RelayAfterSync1Cur stScope r.val pid.val t.val) (k4RelayPhase2Names_scoped r.val pid.val t.val) [none]
  let sA1 : Config K4PC :=
    { mem := s.mem,
      history := s.history ++ [Occurrence.segment a ∅ ∅, Occurrence.issued a ⟨a, SyncCut.half ⟨r.val, [pid.val]⟩ 4 1, .noValue⟩],
      pending := s.pending,
      pc := Function.update s.pc a (some (.ready (K4PC.mk a (.ok (k4RelayAfterSync1Cur stScope r.val pid.val t.val)) hsA1))) }
  have rB1W' : Run (k4LaunchOf p w) s [Choice.agent a, Choice.agent a] sA1 := by
    simpa only [sA1, a, hA1Eq, SyncCut.phaseObject, k4PhaseObj] using rB1W
  have hifA1 : ∀ q, ¬ InFlight sA1.trace q := by
    intro q ⟨tr, hpos, hdst⟩; apply hnoIF q ⟨tr, ?_, hdst⟩
    simpa [sA1, Transfer.pending, Machine.trace, Occurrence.event?, SyncCut.half] using hpos
  have hcA1 : Counter.value (k4LaunchOf p w).initialCount sA1.trace (k4PhaseObj r.val pid.val) =
      Counter.value (k4LaunchOf p w).initialCount s.trace (k4PhaseObj r.val pid.val) := by
    simp [sA1, Counter.value, Machine.trace, List.filterMap_append, List.foldl_append, Occurrence.event?, SyncCut.half, Event.bump?]
  -- 2. Four relay `put_block` pairs
  have hPutPair : ∀ (j : Fin 4) (cur0 nextC : Cursor) (s0 : Config K4PC) (hs0' : _),
      s0.pc a = some (.ready (K4PC.mk a (.ok cur0) hs0')) →
      s0.pending = [] → (∀ q, ¬ InFlight s0.trace q) →
      s0.mem.cell (bufAddr r.val (k4Seg r.val pid.val * 16 + (4 * t.val + j.val))) =
        init.cell (bufAddr (k4Seg r.val pid.val) (k4Seg r.val pid.val * 16 + (4 * t.val + j.val))) →
      (let ctx := (k4Args r.val pid.val t.val).worker
       ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok cur0)).reads s0.mem = ∅ ∧
       ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok cur0)).writes s0.mem = ∅ ∧
       ((Nested.programWithPutBlock ctx k4SigRegion).segment (.ok cur0)).run s0.mem = some s0.mem ∧
       (Nested.programWithPutBlock ctx k4SigRegion).next (.ok cur0) s0.mem =
         .emitGroup ⟨a, .access .load (bufAddr r.val (k4Seg r.val pid.val * 16 + (4 * t.val + j.val))) .plain, .noValue⟩ []
           (PutCut.loadResult fun v => k4RelayPutCur stScope r.val pid.val t.val (2 * j.val + 1) v)) →
      (if j.val + 1 < 4 then k4RelayPutCur stScope r.val pid.val t.val (2 * j.val + 2) none
       else k4RelaySync2ArrCur stScope r.val pid.val t.val) = nextC →
      Expr.Scoped a nextC.names →
      ∃ cs1 s1, Run (k4LaunchOf p w) s0 cs1 s1 ∧
        s1.pending = [] ∧ (∀ q, ¬ InFlight s1.trace q) ∧
        (∃ hs1, s1.pc a = some (.ready (K4PC.mk a (.ok nextC) hs1))) ∧
        (∀ b, b ≠ a → s1.pc b = s0.pc b) ∧
        s1.mem = w.put s0.mem (bufAddr (k4Peer r.val pid.val) (k4Seg r.val pid.val * 16 + (4 * t.val + j.val)))
          (init.cell (bufAddr (k4Seg r.val pid.val) (k4Seg r.val pid.val * 16 + (4 * t.val + j.val)))) ∧
        Counter.value (k4LaunchOf p w).initialCount s1.trace (k4PhaseObj r.val pid.val) =
          Counter.value (k4LaunchOf p w).initialCount s0.trace (k4PhaseObj r.val pid.val) := by
    intro j cur0 nextC s0 hs0' hpc0' hp0 hif0 hcell hstepL hnextEq hscN
    have rL := k4_run_seg_fire (w := w) hargs hpc0' hif0 hp0 rfl
      (by intro _ q _ hq; simp [Event.accesses] at hq; rcases hq with ⟨-, rfl, -⟩; exact k4_accessible_buf _ _ _)
      hstepL (Fire.load _ _ _)
    obtain ⟨v, hv⟩ := Option.isSome_iff_exists.1 (hin seg ⟨4 * t.val + j.val, by omega⟩)
    simp only [seg, k4SegFin_val] at hv
    have hkfL := k4Scope_relayLoad_cont stScope r pid t j (s0.mem.cell (bufAddr r.val (k4Seg r.val pid.val * 16 + (4 * t.val + j.val))))
    rw [hcell, hv] at hkfL
    obtain ⟨hsMid, hmidEq⟩ := hkfL
    have hstS := k4_stage_relay_put_store stScope r pid t hrel j v _ (PutCut.ofScalar_toScalar hv) s0.mem
    rw [hnextEq] at hstS
    have hifMid : ∀ q, ¬ InFlight ((s0.history ++ [Occurrence.segment a ∅ ∅, Occurrence.issued a ⟨a, .access .load (bufAddr r.val (k4Seg r.val pid.val * 16 + (4 * t.val + j.val))) .plain, .noValue⟩]).filterMap Occurrence.event?) q := by
      intro q ⟨tr, hpos, hdst⟩; apply hif0 q ⟨tr, ?_, hdst⟩
      simpa [Transfer.pending, Machine.trace, Occurrence.event?] using hpos
    let sMidL : Config K4PC :=
      { mem := s0.mem,
        history := s0.history ++ [Occurrence.segment a ∅ ∅, Occurrence.issued a ⟨a, .access .load (bufAddr r.val (k4Seg r.val pid.val * 16 + (4 * t.val + j.val))) .plain, .noValue⟩],
        pending := s0.pending,
        pc := Function.update s0.pc a (some (.ready (K4PC.mk a (.ok (k4RelayPutCur stScope r.val pid.val t.val (2 * j.val + 1) (some v))) hsMid))) }
    have rL' : Run (k4LaunchOf p w) s0 [Choice.agent a, Choice.agent a] sMidL := by
      simpa only [sMidL, a, hcell, hmidEq] using rL
    have rS := k4_run_seg_fire (w := w) hargs (s := sMidL)
      (Function.update_self a _ s0.pc) hifMid hp0 rfl
      (by intro _ q _ hq; simp [Event.accesses] at hq; rcases hq with ⟨-, rfl, -⟩; exact k4_accessible_buf _ _ _)
      hstS (Fire.store _ _ _ _)
    obtain ⟨hs1, h1Eq⟩ := k4Scope_const_cont (nextCur := nextC) hscN [none]
    refine ⟨_, _, run_trans rL' rS, hp0, ?_, ⟨hs1, by dsimp only [sMidL]; rw [Function.update_self, h1Eq]⟩,
      fun b hb => by dsimp only [sMidL]; rw [Function.update_of_ne hb, Function.update_of_ne hb], rfl, ?_⟩
    · intro q ⟨tr, hpos, hdst⟩; apply hif0 q ⟨tr, ?_, hdst⟩
      simpa [sMidL, Transfer.pending, Machine.trace, Occurrence.event?] using hpos
    · simp [sMidL, Counter.value, Machine.trace, List.filterMap_append, List.foldl_append, Occurrence.event?, Event.bump?]
  have hnePR : ∀ (o1 o2 : Nat), bufAddr r.val o2 ≠ bufAddr (k4Peer r.val pid.val) o1 := fun _ _ h => by
    rw [bufAddr_eq_iff] at h; exact hprp.2.2.1 h.1.symm
  obtain ⟨_, s1, r0, hp1, hif1, ⟨hs1, hpc1⟩, hpcO1, hm1, hc1⟩ :=
    hPutPair 0 _ (k4RelayPutCur stScope r.val pid.val t.val 2 none) sA1 hsA1 (Function.update_self _ _ _) hpend hifA1 (hmemSeg 0)
      (by simpa [Nat.add_zero] using k4_stage_relay_after_sync1 stScope r pid t hrel s.mem) rfl
      (k4PutBind_scoped (k4RelayPhase2Names_scoped r.val pid.val t.val) 2 none (fun _ h => by cases h))
  have hcell1 : s1.mem.cell (bufAddr r.val (k4Seg r.val pid.val * 16 + (4 * t.val + 1))) =
      init.cell (bufAddr (k4Seg r.val pid.val) (k4Seg r.val pid.val * 16 + (4 * t.val + 1))) := by
    rw [hm1, w.read_other _ _ _ _ (hnePR _ _)]; exact hmemSeg 1
  obtain ⟨_, s2, r1, hp2, hif2, ⟨hs2, hpc2⟩, hpcO2, hm2, hc2⟩ :=
    hPutPair 1 _ (k4RelayPutCur stScope r.val pid.val t.val 4 none) s1 hs1 hpc1 hp1 hif1 hcell1
      (k4_stage_relay_put_load stScope r pid t hrel 1 s1.mem) rfl
      (k4PutBind_scoped (k4RelayPhase2Names_scoped r.val pid.val t.val) 4 none (fun _ h => by cases h))
  have hcell2 : s2.mem.cell (bufAddr r.val (k4Seg r.val pid.val * 16 + (4 * t.val + 2))) =
      init.cell (bufAddr (k4Seg r.val pid.val) (k4Seg r.val pid.val * 16 + (4 * t.val + 2))) := by
    rw [hm2, w.read_other _ _ _ _ (hnePR _ _), hm1, w.read_other _ _ _ _ (hnePR _ _)]; exact hmemSeg 2
  obtain ⟨_, s3, r2, hp3, hif3, ⟨hs3, hpc3⟩, hpcO3, hm3, hc3⟩ :=
    hPutPair 2 _ (k4RelayPutCur stScope r.val pid.val t.val 6 none) s2 hs2 hpc2 hp2 hif2 hcell2
      (k4_stage_relay_put_load stScope r pid t hrel 2 s2.mem) rfl
      (k4PutBind_scoped (k4RelayPhase2Names_scoped r.val pid.val t.val) 6 none (fun _ h => by cases h))
  have hcell3 : s3.mem.cell (bufAddr r.val (k4Seg r.val pid.val * 16 + (4 * t.val + 3))) =
      init.cell (bufAddr (k4Seg r.val pid.val) (k4Seg r.val pid.val * 16 + (4 * t.val + 3))) := by
    rw [hm3, w.read_other _ _ _ _ (hnePR _ _), hm2, w.read_other _ _ _ _ (hnePR _ _), hm1, w.read_other _ _ _ _ (hnePR _ _)]; exact hmemSeg 3
  obtain ⟨_, s4, r3, hp4, hif4, ⟨hs4, hpc4⟩, hpcO4, hm4, hc4⟩ :=
    hPutPair 3 _ (k4RelaySync2ArrCur stScope r.val pid.val t.val) s3 hs3 hpc3 hp3 hif3 hcell3
      (k4_stage_relay_put_load stScope r pid t hrel 3 s3.mem) rfl
      (k4RelayPhase2Names_scoped r.val pid.val t.val)
  -- 3. Barrier 2 arrival (`SyncCut.half ⟨r, [pid]⟩ 4 2`)
  have hfireArr2 : Fire (k4LaunchOf p w)
      { s4.toMachine with history := s4.history ++ [.segment a ∅ ∅] }
      ⟨a, SyncCut.half ⟨r.val, [pid.val]⟩ 4 2, .noValue⟩
      s4.mem s4.pending none := by
    dsimp [SyncCut.half, SyncCut.phaseObject]
    exact Fire.bump _ _ (Counter.value (k4LaunchOf p w).initialCount s4.trace (k4PhaseObj r.val pid.val))
      (fun _ => by simp [Machine.count?, Machine.trace, Occurrence.event?, k4PhaseObj, SyncCut.phaseObject])
  have rArr2 := k4_run_seg_fire (w := w) hargs hpc4 hif4 hp4 rfl
    (by simp [SyncCut.half, SyncCut.phaseObject, Event.AccessibleBy, Event.accesses, Bump.accesses])
    (k4_stage_relay_sync2_arr stScope r pid t s4.mem) hfireArr2
  obtain ⟨hs5, h5Eq⟩ := k4Scope_const_cont (nextCur := k4RelaySync2WaitCur stScope r.val pid.val t.val) (k4RelayPhase3Names_scoped r.val pid.val t.val) [none]
  refine ⟨_, _, run_trans (run_trans (run_trans (run_trans (run_trans rB1W' r0) r1) r2) r3) rArr2, hp4, ?_,
    ⟨hs5, by dsimp only; rw [Function.update_self, h5Eq]⟩,
    fun b hb => by dsimp only; rw [Function.update_of_ne hb, hpcO4 b hb, hpcO3 b hb, hpcO2 b hb, hpcO1 b hb]; dsimp only [sA1]; rw [Function.update_of_ne hb],
    fun q hneQ => by
      rw [hm4, w.read_other _ _ _ _ (hneQ 3), hm3, w.read_other _ _ _ _ (hneQ 2),
          hm2, w.read_other _ _ _ _ (hneQ 1), hm1, w.read_other _ _ _ _ (hneQ 0)],
    ?_⟩
  · intro q ⟨tr, hpos, hdst⟩; apply hif4 q ⟨tr, ?_, hdst⟩
    simpa [Transfer.pending, Machine.trace, Occurrence.event?, SyncCut.half] using hpos
  · have hstepC : Counter.value (k4LaunchOf p w).initialCount
        ({ mem := s4.mem,
           history := s4.history ++ [Occurrence.segment a ∅ ∅,
             Occurrence.issued a ⟨a, SyncCut.half ⟨r.val, [pid.val]⟩ 4 2, .noValue⟩],
           pending := s4.pending } : Machine).trace (k4PhaseObj r.val pid.val) =
        Counter.value (k4LaunchOf p w).initialCount s4.trace (k4PhaseObj r.val pid.val) + 1 := by
      simp [Counter.value, Machine.trace, List.filterMap_append, List.foldl_append, Occurrence.event?,
        SyncCut.half, k4PhaseObj, Event.bump?, SignalOp.apply]
    dsimp only; rw [hstepC, hc4, hc3, hc2, hc1, hcA1]

/-- Run one Hop-2 Relay thread `(r, pid, t)` from `k4InitCur` to `k4RelaySync1WaitCur`. -/
private theorem k4_run_relay_to_b1 {p : Program} {stScope waitScope waitSem : String} {wm : Dist.Mode}
    {w : CellWrites}
    (hargs : ∀ r pid t : Fin 4, k4ArgsOf? p r.val pid.val t.val = .ok (k4Args r.val pid.val t.val))
    (hwait : (waitScope = "sys" ∧ waitSem = "acquire" ∧ wm = .atomic .sys .acquire) ∨
             (waitScope = "gpu" ∧ waitSem = "acquire" ∧ wm = .atomic .gpu .acquire) ∨
             (waitScope = "sys" ∧ waitSem = "volatile" ∧ wm = .plain))
    {r pid t : Fin 4} (hrel : k4IsRelay r.val pid.val = Bool.true)
    {s0 : Config K4PC}
    (hpc0 : ∃ hs, s0.pc (k4Thread r.val pid.val t.val) =
      some (.ready (K4PC.mk (k4Thread r.val pid.val t.val) (.ok (k4InitCur stScope waitScope waitSem r.val pid.val t.val)) hs)))
    (hflagIn : s0.mem.cell (flagAddr r.val (k4Seg r.val pid.val)) = .of .nat 11)
    (hp0 : s0.pending = []) (hif0 : ∀ q, ¬ InFlight s0.trace q) :
    ∃ cs1 s1, Run (k4LaunchOf p w) s0 cs1 s1 ∧
      s1.mem = s0.mem ∧ s1.pending = [] ∧ (∀ q, ¬ InFlight s1.trace q) ∧
      (∃ hs1, s1.pc (k4Thread r.val pid.val t.val) =
        some (.ready (K4PC.mk (k4Thread r.val pid.val t.val) (.ok (k4RelaySync1WaitCur stScope r.val pid.val t.val)) hs1))) ∧
      (∀ a, a ≠ k4Thread r.val pid.val t.val → s1.pc a = s0.pc a) ∧
      Counter.value (k4LaunchOf p w).initialCount s1.trace (k4PhaseObj r.val pid.val) =
        Counter.value (k4LaunchOf p w).initialCount s0.trace (k4PhaseObj r.val pid.val) + 1 := by
  obtain ⟨hs0, hpc0'⟩ := hpc0
  by_cases ht0 : t.val = 0
  · have htEq : t = 0 := Fin.ext ht0; subst htEq
    simp only [Fin.val_zero] at hpc0' ⊢
    have rW := k4_run_seg_fire (w := w) hargs (r := r) (pid := pid) (t := 0) hpc0' hif0 hp0 rfl
      (by intro _ q _ hq; simp [Event.accesses] at hq; rcases hq with ⟨-, rfl, -⟩; exact k4_accessible_flag _ _ _)
      (k4_stage_init_relay_t0 stScope waitScope waitSem wm hwait r pid hrel s0.mem)
      (Fire.wait _ (.word (flagAddr r.val (k4Seg r.val pid.val))) .eq 11 wm 11 (by simp [Machine.count?, hflagIn]) rfl)
    obtain ⟨hsM, hMEq⟩ := k4Scope_const_cont (nextCur := k4RelaySync1ArrCur stScope r.val pid.val 0) (k4ElseNames_scoped r.val pid.val 0) [some (.of .nat 11)]
    let sM : Config K4PC :=
      { mem := s0.mem,
        history := s0.history ++ [Occurrence.segment (k4Thread r.val pid.val 0) ∅ ∅,
          Occurrence.issued (k4Thread r.val pid.val 0) ⟨k4Thread r.val pid.val 0, .wait (.word (flagAddr r.val (k4Seg r.val pid.val))) .eq 11 wm, .noValue⟩],
        pending := s0.pending,
        pc := Function.update s0.pc (k4Thread r.val pid.val 0) (some (.ready (K4PC.mk (k4Thread r.val pid.val 0) (.ok (k4RelaySync1ArrCur stScope r.val pid.val 0)) hsM))) }
    have rW' : Run (k4LaunchOf p w) s0 [Choice.agent (k4Thread r.val pid.val 0), Choice.agent (k4Thread r.val pid.val 0)] sM := by
      simpa only [sM, hMEq, Fin.val_zero] using rW
    have hifM : ∀ q, ¬ InFlight sM.trace q := by
      intro q ⟨tr, hpos, hdst⟩; apply hif0 q ⟨tr, ?_, hdst⟩
      simpa [sM, Transfer.pending, Machine.trace, Occurrence.event?] using hpos
    have hfireA : Fire (k4LaunchOf p w)
        { sM.toMachine with history := sM.history ++ [.segment (k4Thread r.val pid.val 0) ∅ ∅] }
        ⟨k4Thread r.val pid.val 0, SyncCut.half ⟨r.val, [pid.val]⟩ 4 0, .noValue⟩
        s0.mem s0.pending none := by
      dsimp [SyncCut.half, SyncCut.phaseObject]
      exact Fire.bump _ _ (Counter.value (k4LaunchOf p w).initialCount sM.trace (k4PhaseObj r.val pid.val))
        (fun _ => by simp [Machine.count?, Machine.trace, Occurrence.event?, k4PhaseObj, SyncCut.phaseObject])
    have rA := k4_run_seg_fire (w := w) hargs (s := sM) (r := r) (pid := pid) (t := 0)
      (Function.update_self _ _ _) hifM hp0 rfl
      (by simp [SyncCut.half, SyncCut.phaseObject, Event.AccessibleBy, Event.accesses, Bump.accesses])
      (k4_stage_relay_sync1_arr stScope r pid 0 s0.mem) hfireA
    obtain ⟨hs1, h1Eq⟩ := k4Scope_const_cont (nextCur := k4RelaySync1WaitCur stScope r.val pid.val 0) (k4RelayPhase1Names_scoped r.val pid.val 0) [none]
    refine ⟨_, _, run_trans rW' rA, rfl, hp0, ?_, ⟨hs1, by dsimp only; simp only [Fin.val_zero]; rw [Function.update_self, h1Eq]⟩,
      fun a ha => by dsimp only; simp only [Fin.val_zero]; rw [Function.update_of_ne ha]; dsimp only [sM]; rw [Function.update_of_ne ha], ?_⟩
    · intro q ⟨tr, hpos, hdst⟩; apply hifM q ⟨tr, ?_, hdst⟩
      simpa [Transfer.pending, Machine.trace, Occurrence.event?, SyncCut.half] using hpos
    · simp [sM, Counter.value, Machine.trace, List.filterMap_append, List.foldl_append, Occurrence.event?, SyncCut.half, k4PhaseObj, Event.bump?, SignalOp.apply]
  · have hfireA : Fire (k4LaunchOf p w)
        { s0.toMachine with history := s0.history ++ [.segment (k4Thread r.val pid.val t.val) ∅ ∅] }
        ⟨k4Thread r.val pid.val t.val, SyncCut.half ⟨r.val, [pid.val]⟩ 4 0, .noValue⟩
        s0.mem s0.pending none := by
      dsimp [SyncCut.half, SyncCut.phaseObject]
      exact Fire.bump _ _ (Counter.value (k4LaunchOf p w).initialCount s0.trace (k4PhaseObj r.val pid.val))
        (fun _ => by simp [Machine.count?, Machine.trace, Occurrence.event?, k4PhaseObj, SyncCut.phaseObject])
    have rA := k4_run_seg_fire (w := w) hargs hpc0' hif0 hp0 rfl
      (by simp [SyncCut.half, SyncCut.phaseObject, Event.AccessibleBy, Event.accesses, Bump.accesses])
      (k4_stage_init_relay_tnz stScope waitScope waitSem r pid t hrel ht0 s0.mem) hfireA
    obtain ⟨hs1, h1Eq⟩ := k4Scope_const_cont (nextCur := k4RelaySync1WaitCur stScope r.val pid.val t.val) (k4RelayPhase1Names_scoped r.val pid.val t.val) [none]
    refine ⟨_, _, rA, rfl, hp0, ?_, ⟨hs1, by dsimp only; rw [Function.update_self, h1Eq]⟩,
      fun a ha => by dsimp only; rw [Function.update_of_ne ha], ?_⟩
    · intro q ⟨tr, hpos, hdst⟩; apply hif0 q ⟨tr, ?_, hdst⟩
      simpa [Transfer.pending, Machine.trace, Occurrence.event?, SyncCut.half] using hpos
    · simp [Counter.value, Machine.trace, List.filterMap_append, List.foldl_append, Occurrence.event?, SyncCut.half, k4PhaseObj, Event.bump?, SignalOp.apply]

/-- Finish Hop-2 Relay thread `t = 0` from `k4RelaySync2WaitCur` (Barrier 2 wait, flag store, finish). -/
private theorem k4_run_relay_t0_finish {p : Program} {stScope : String} {sm : Dist.Mode}
    {w : CellWrites}
    (hargs : ∀ r pid t : Fin 4, k4ArgsOf? p r.val pid.val t.val = .ok (k4Args r.val pid.val t.val))
    (hmem : (stScope = "sys" ∧ sm = .atomic .sys .release) ∨ (stScope = "gpu" ∧ sm = .atomic .gpu .release))
    {r pid : Fin 4} (hrel : k4IsRelay r.val pid.val = Bool.true)
    {s8 : Config K4PC}
    (hpc8_0 : ∃ hs, s8.pc (k4Thread r.val pid.val 0) =
      some (.ready (K4PC.mk (k4Thread r.val pid.val 0) (.ok (k4RelaySync2WaitCur stScope r.val pid.val 0)) hs)))
    (hp8 : s8.pending = []) (hif8 : ∀ q, ¬ InFlight s8.trace q)
    (hge8 : 8 ≤ Counter.value (k4LaunchOf p w).initialCount s8.trace (k4PhaseObj r.val pid.val)) :
    ∃ cs9 s9, Run (k4LaunchOf p w) s8 cs9 s9 ∧
      s9.mem = w.put s8.mem (flagAddr (k4Peer r.val pid.val) (k4Seg r.val pid.val)) (.of .nat 11) ∧
      s9.pending = [] ∧ (∀ q, ¬ InFlight s9.trace q) ∧
      s9.pc (k4Thread r.val pid.val 0) = none ∧
      (∀ a, a ≠ k4Thread r.val pid.val 0 → s9.pc a = s8.pc a) ∧
      8 ≤ Counter.value (k4LaunchOf p w).initialCount s9.trace (k4PhaseObj r.val pid.val) := by
  obtain ⟨hs8_0, hpc0⟩ := hpc8_0
  have rW0 := k4_run_seg_fire (w := w) (r := r) (pid := pid) (t := 0) hargs hpc0 hif8 hp8 rfl
    (by simp [SyncCut.half, SyncCut.phaseObject, Event.AccessibleBy, Event.accesses])
    (k4_stage_relay_sync2_wait stScope r pid 0 s8.mem)
    (by dsimp [SyncCut.half, SyncCut.phaseObject]; exact Fire.wait _ (k4PhaseObj r.val pid.val) .ge 8 (.atomic .cta .acquire) _ rfl (by
      simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil, Occurrence.event?, List.append_nil]; exact hge8))
  obtain ⟨hsA0, hA0Eq⟩ := k4Scope_const_cont (nextCur := k4RelayAfterSync2Cur stScope r.val pid.val 0) (k4RelayPhase4Names_scoped r.val pid.val 0) [none]
  let s9a : Config K4PC :=
    { mem := s8.mem,
      history := s8.history ++ [Occurrence.segment (k4Thread r.val pid.val 0) ∅ ∅,
        Occurrence.issued (k4Thread r.val pid.val 0) ⟨k4Thread r.val pid.val 0, SyncCut.half ⟨r.val, [pid.val]⟩ 4 3, .noValue⟩],
      pending := s8.pending,
      pc := Function.update s8.pc (k4Thread r.val pid.val 0) (some (.ready (K4PC.mk (k4Thread r.val pid.val 0) (.ok (k4RelayAfterSync2Cur stScope r.val pid.val 0)) hsA0))) }
  have rW0' : Run (k4LaunchOf p w) s8 [Choice.agent (k4Thread r.val pid.val 0), Choice.agent (k4Thread r.val pid.val 0)] s9a := by
    simpa only [s9a, hA0Eq, SyncCut.phaseObject, k4PhaseObj, Fin.val_zero] using rW0
  have hif9a : ∀ q, ¬ InFlight s9a.trace q := by
    intro q ⟨tr, hpos, hdst⟩; apply hif8 q ⟨tr, ?_, hdst⟩
    simpa [s9a, Transfer.pending, Machine.trace, Occurrence.event?, SyncCut.half] using hpos
  have rSt0 := k4_run_seg_fire (w := w) (r := r) (pid := pid) (t := 0) hargs (s := s9a)
    (Function.update_self _ _ _) hif9a hp8 rfl
    (by intro _ q _ hq; simp [Event.accesses] at hq; rcases hq with ⟨-, rfl, -⟩; exact k4_accessible_flag _ _ _)
    (k4_stage_relay_after_sync2_t0 stScope sm hmem r pid hrel s8.mem) (Fire.store _ _ _ _)
  obtain ⟨hsD0, hD0Eq⟩ := k4Scope_const_cont (nextCur := k4RelayDoneCur r.val pid.val 0) (k4RelayPhase4Names_scoped r.val pid.val 0) [none]
  let s9b : Config K4PC :=
    { mem := w.put s8.mem (flagAddr (k4Peer r.val pid.val) (k4Seg r.val pid.val)) (.of .nat 11),
      history := s9a.history ++ [Occurrence.segment (k4Thread r.val pid.val 0) ∅ ∅,
        Occurrence.issued (k4Thread r.val pid.val 0) ⟨k4Thread r.val pid.val 0, .access .store (flagAddr (k4Peer r.val pid.val) (k4Seg r.val pid.val)) sm, .store (.of .nat 11)⟩],
      pending := s8.pending,
      pc := Function.update s9a.pc (k4Thread r.val pid.val 0) (some (.ready (K4PC.mk (k4Thread r.val pid.val 0) (.ok (k4RelayDoneCur r.val pid.val 0)) hsD0))) }
  have rSt0' : Run (k4LaunchOf p w) s9a [Choice.agent (k4Thread r.val pid.val 0), Choice.agent (k4Thread r.val pid.val 0)] s9b := by
    simpa only [s9b, s9a, hD0Eq, Fin.val_zero] using rSt0
  have rFin0 := k4_run_finish (w := w) (r := r) (pid := pid) (t := 0) hargs (s := s9b) (Function.update_self _ _ _) (k4_stage_relay_done r pid 0 _)
  let s9 : Config K4PC :=
    { mem := s9b.mem, history := s9b.history ++ [Occurrence.segment (k4Thread r.val pid.val 0) ∅ ∅],
      pending := s8.pending, pc := Function.update s9b.pc (k4Thread r.val pid.val 0) none }
  have rFin0' : Run (k4LaunchOf p w) s9b [Choice.agent (k4Thread r.val pid.val 0)] s9 := by
    simpa only [s9, s9b, Fin.val_zero] using rFin0
  refine ⟨_, s9, run_trans (run_trans rW0' rSt0') rFin0', rfl, hp8, ?_, by dsimp only [s9]; rw [Function.update_self],
    fun a ha => by dsimp only [s9, s9b, s9a]; rw [Function.update_of_ne ha, Function.update_of_ne ha, Function.update_of_ne ha], ?_⟩
  · intro q ⟨tr, hpos, hdst⟩; apply hif9a q ⟨tr, ?_, hdst⟩
    simpa [s9, s9b, Transfer.pending, Machine.trace, Occurrence.event?, SyncCut.half] using hpos
  · simp only [s9, s9b, s9a, Counter.value, Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
      Occurrence.event?, List.foldl_append, List.foldl_nil, SyncCut.half, Event.bump?]
    exact hge8

/-- Finish Hop-2 Relay thread `t ≠ 0` from `k4RelaySync2WaitCur` (Barrier 2 wait + finish). -/
private theorem k4_run_relay_tnz_finish {p : Program} {stScope : String} {w : CellWrites}
    (hargs : ∀ r pid t : Fin 4, k4ArgsOf? p r.val pid.val t.val = .ok (k4Args r.val pid.val t.val))
    {r pid t : Fin 4} (htnz : t.val ≠ 0) {s0 : Config K4PC}
    (hpc0 : ∃ hs, s0.pc (k4Thread r.val pid.val t.val) =
      some (.ready (K4PC.mk (k4Thread r.val pid.val t.val) (.ok (k4RelaySync2WaitCur stScope r.val pid.val t.val)) hs)))
    (hp0 : s0.pending = []) (hif0 : ∀ q, ¬ InFlight s0.trace q)
    (hge0 : 8 ≤ Counter.value (k4LaunchOf p w).initialCount s0.trace (k4PhaseObj r.val pid.val)) :
    ∃ cs1 s1, Run (k4LaunchOf p w) s0 cs1 s1 ∧
      s1.mem = s0.mem ∧ s1.pending = [] ∧ (∀ q, ¬ InFlight s1.trace q) ∧
      s1.pc (k4Thread r.val pid.val t.val) = none ∧
      (∀ a, a ≠ k4Thread r.val pid.val t.val → s1.pc a = s0.pc a) ∧
      8 ≤ Counter.value (k4LaunchOf p w).initialCount s1.trace (k4PhaseObj r.val pid.val) := by
  obtain ⟨hs0, hpc0'⟩ := hpc0
  have rW := k4_run_seg_fire (w := w) hargs hpc0' hif0 hp0 rfl
    (by simp [SyncCut.half, SyncCut.phaseObject, Event.AccessibleBy, Event.accesses])
    (k4_stage_relay_sync2_wait stScope r pid t s0.mem)
    (by dsimp [SyncCut.half, SyncCut.phaseObject]; exact Fire.wait _ (k4PhaseObj r.val pid.val) .ge 8 (.atomic .cta .acquire) _ rfl (by
      simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil, Occurrence.event?, List.append_nil]; exact hge0))
  obtain ⟨hsA, hAEq⟩ := k4Scope_const_cont (nextCur := k4RelayAfterSync2Cur stScope r.val pid.val t.val) (k4RelayPhase4Names_scoped r.val pid.val t.val) [none]
  let sA : Config K4PC :=
    { mem := s0.mem,
      history := s0.history ++ [Occurrence.segment (k4Thread r.val pid.val t.val) ∅ ∅,
        Occurrence.issued (k4Thread r.val pid.val t.val) ⟨k4Thread r.val pid.val t.val, SyncCut.half ⟨r.val, [pid.val]⟩ 4 3, .noValue⟩],
      pending := s0.pending,
      pc := Function.update s0.pc (k4Thread r.val pid.val t.val) (some (.ready (K4PC.mk (k4Thread r.val pid.val t.val) (.ok (k4RelayAfterSync2Cur stScope r.val pid.val t.val)) hsA))) }
  have rW' : Run (k4LaunchOf p w) s0 [Choice.agent (k4Thread r.val pid.val t.val), Choice.agent (k4Thread r.val pid.val t.val)] sA := by
    simpa only [sA, hAEq, SyncCut.phaseObject, k4PhaseObj] using rW
  have rF := k4_run_finish (w := w) hargs (s := sA)
    (Function.update_self _ _ _) (k4_stage_relay_after_sync2_tnz stScope r pid t htnz s0.mem)
  refine ⟨_, _, run_trans rW' rF, rfl, hp0, ?_, by dsimp only [sA]; rw [Function.update_self],
    fun a ha => by dsimp only [sA]; rw [Function.update_of_ne ha, Function.update_of_ne ha], ?_⟩
  · intro q ⟨tr, hpos, hdst⟩; apply hif0 q ⟨tr, ?_, hdst⟩
    simpa [sA, Transfer.pending, Machine.trace, Occurrence.event?, SyncCut.half] using hpos
  · simp only [sA, Counter.value, Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
      Occurrence.event?, List.foldl_append, List.foldl_nil, SyncCut.half, Event.bump?]
    exact hge0

/-- Run an entire Hop-2 Relay CTA `(r, pid)` (all 4 threads, both CTA barriers, `put_block`, and flag release) to `none`! -/
private theorem k4_run_relay_cta {p : Program} {stScope waitScope waitSem : String} {sm wm : Dist.Mode}
    {w : CellWrites}
    (hargs : ∀ r pid t : Fin 4, k4ArgsOf? p r.val pid.val t.val = .ok (k4Args r.val pid.val t.val))
    (hmem : (stScope = "sys" ∧ sm = .atomic .sys .release) ∨ (stScope = "gpu" ∧ sm = .atomic .gpu .release))
    (hwait : (waitScope = "sys" ∧ waitSem = "acquire" ∧ wm = .atomic .sys .acquire) ∨
             (waitScope = "gpu" ∧ waitSem = "acquire" ∧ wm = .atomic .gpu .acquire) ∨
             (waitScope = "sys" ∧ waitSem = "volatile" ∧ wm = .plain))
    {r pid : Fin 4} (hrel : k4IsRelay r.val pid.val = Bool.true)
    {init : DistState} (hin : K4Inputs init)
    {s : Config K4PC}
    (hpc : ∀ t : Fin 4, ∃ hs, s.pc (k4Thread r.val pid.val t.val) =
      some (.ready (K4PC.mk (k4Thread r.val pid.val t.val) (.ok (k4InitCur stScope waitScope waitSem r.val pid.val t.val)) hs)))
    (hflagIn : s.mem.cell (flagAddr r.val (k4Seg r.val pid.val)) = .of .nat 11)
    (hmemSeg : ∀ off : Fin 16, s.mem.cell (bufAddr r.val (k4Seg r.val pid.val * 16 + off.val)) =
      init.cell (bufAddr (k4Seg r.val pid.val) (k4Seg r.val pid.val * 16 + off.val)))
    (hpend : s.pending = []) (hnoIF : ∀ q, ¬ InFlight s.trace q) :
    ∃ cs u, Run (k4LaunchOf p w) s cs u ∧
      u.pending = [] ∧ (∀ q, ¬ InFlight u.trace q) ∧
      (∀ t : Fin 4, u.pc (k4Thread r.val pid.val t.val) = none) ∧
      (∀ a, (∀ t : Fin 4, a ≠ k4Thread r.val pid.val t.val) → u.pc a = s.pc a) ∧
      u.mem.cell (flagAddr (k4Peer r.val pid.val) (k4Seg r.val pid.val)) = .of .nat 11 ∧
      (∀ q, q.region = bufReg `symm_flag → q ≠ flagAddr (k4Peer r.val pid.val) (k4Seg r.val pid.val) → u.mem.cell q = s.mem.cell q) ∧
      (∀ s' d' : Fin 4, ∀ k' : Fin 16, k4IsRelay s'.val d'.val = Bool.false →
        u.mem.cell (bufAddr d'.val (s'.val * 16 + k'.val)) = s.mem.cell (bufAddr d'.val (s'.val * 16 + k'.val))) := by
  have hprp := k4_relay_peer_seg_props hrel
  -- Phase 1: run thread 0 (`wait_eq` + Barrier 1 arr) and threads 1, 2, 3 (Barrier 1 arr)!
  obtain ⟨_, s1, r1, hm1, hp1, hif1, hpc1_0, hpcO1, hc1⟩ :=
    k4_run_relay_to_b1 (w := w) (t := 0) hargs hwait hrel (hpc 0) hflagIn hpend hnoIF
  obtain ⟨_, s2, r2, hm2, hp2, hif2, hpc2_1, hpcO2, hc2⟩ :=
    k4_run_relay_to_b1 (w := w) (t := 1) hargs hwait hrel (by rw [hpcO1 _ (by simp [k4Thread_eq_iff])]; exact hpc 1) (by rw [hm1]; exact hflagIn) hp1 hif1
  obtain ⟨_, s3, r3, hm3, hp3, hif3, hpc3_2, hpcO3, hc3⟩ :=
    k4_run_relay_to_b1 (w := w) (t := 2) hargs hwait hrel (by rw [hpcO2 _ (by simp [k4Thread_eq_iff]), hpcO1 _ (by simp [k4Thread_eq_iff])]; exact hpc 2) (by rw [hm2, hm1]; exact hflagIn) hp2 hif2
  obtain ⟨_, s4, r4, hm4', hp4, hif4, hpc4_3, hpcO4, hc4⟩ :=
    k4_run_relay_to_b1 (w := w) (t := 3) hargs hwait hrel (by rw [hpcO3 _ (by simp [k4Thread_eq_iff]), hpcO2 _ (by simp [k4Thread_eq_iff]), hpcO1 _ (by simp [k4Thread_eq_iff])]; exact hpc 3) (by rw [hm3, hm2, hm1]; exact hflagIn) hp3 hif3
  have hm4 : s4.mem = s.mem := by rw [hm4', hm3, hm2, hm1]
  have hge4 : 4 ≤ Counter.value (k4LaunchOf p w).initialCount s4.trace (k4PhaseObj r.val pid.val) := by
    rw [hc4, hc3, hc2, hc1]; omega
  -- Phase 2: all 4 threads run Barrier 1 wait + `put_block` + Barrier 2 arrival!
  have hnePR : ∀ (o1 o2 : Nat), bufAddr r.val o2 ≠ bufAddr (k4Peer r.val pid.val) o1 := fun _ _ h => by
    rw [bufAddr_eq_iff] at h; exact hprp.2.2.1 h.1.symm
  obtain ⟨_, s5, r5, hp5, hif5, hpc5_0, hpcO5, hpres5, hc5⟩ :=
    k4_run_relay_mid_to_b2 (w := w) (t := 0) hargs hrel hin
      (by rw [hpcO4 _ (by simp [k4Thread_eq_iff]), hpcO3 _ (by simp [k4Thread_eq_iff]), hpcO2 _ (by simp [k4Thread_eq_iff])]; exact hpc1_0)
      (fun j => by rw [hm4]; exact hmemSeg ⟨4 * 0 + j.val, by omega⟩) hp4 hif4 hge4
  obtain ⟨_, s6, r6, hp6, hif6, hpc6_1, hpcO6, hpres6, hc6⟩ :=
    k4_run_relay_mid_to_b2 (w := w) (t := 1) hargs hrel hin
      (by rw [hpcO5 _ (by simp [k4Thread_eq_iff]), hpcO4 _ (by simp [k4Thread_eq_iff]), hpcO3 _ (by simp [k4Thread_eq_iff])]; exact hpc2_1)
      (fun j => by rw [hpres5 _ (fun _ => hnePR _ _), hm4]; simpa [Fin.val_one] using hmemSeg ⟨4 * 1 + j.val, by omega⟩) hp5 hif5 (by rw [hc5]; omega)
  obtain ⟨_, s7, r7, hp7, hif7, hpc7_2, hpcO7, hpres7, hc7⟩ :=
    k4_run_relay_mid_to_b2 (w := w) (t := 2) hargs hrel hin
      (by rw [hpcO6 _ (by simp [k4Thread_eq_iff]), hpcO5 _ (by simp [k4Thread_eq_iff]), hpcO4 _ (by simp [k4Thread_eq_iff])]; exact hpc3_2)
      (fun j => by rw [hpres6 _ (fun _ => hnePR _ _), hpres5 _ (fun _ => hnePR _ _), hm4]; simpa [Fin.val_two] using hmemSeg ⟨4 * 2 + j.val, by omega⟩) hp6 hif6 (by rw [hc6, hc5]; omega)
  obtain ⟨_, s8, r8, hp8, hif8, hpc8_3, hpcO8, hpres8, hc8⟩ :=
    k4_run_relay_mid_to_b2 (w := w) (t := 3) hargs hrel hin
      (by rw [hpcO7 _ (by simp [k4Thread_eq_iff]), hpcO6 _ (by simp [k4Thread_eq_iff]), hpcO5 _ (by simp [k4Thread_eq_iff])]; exact hpc4_3)
      (fun j => by
        rw [hpres7 _ (fun _ => hnePR _ _), hpres6 _ (fun _ => hnePR _ _), hpres5 _ (fun _ => hnePR _ _), hm4]
        have h3v : (3 : Fin 4).val = 3 := rfl
        simpa [h3v] using hmemSeg ⟨4 * 3 + j.val, by omega⟩) hp7 hif7 (by rw [hc7, hc6, hc5]; omega)
  have hge8 : 8 ≤ Counter.value (k4LaunchOf p w).initialCount s8.trace (k4PhaseObj r.val pid.val) := by
    rw [hc8, hc7, hc6, hc5]; omega
  -- Phase 3: thread 0 waits on Barrier 2 (≥ 8), stores `flagAddr peer seg := 11`, finishes; threads 1..3 wait + finish!
  obtain ⟨_, s9, r9, hm9, hp9, hif9, hpc9_0, hpc9O, hge9⟩ :=
    k4_run_relay_t0_finish (w := w) hargs hmem hrel
      (by rw [hpcO8 _ (by simp [k4Thread_eq_iff]), hpcO7 _ (by simp [k4Thread_eq_iff]), hpcO6 _ (by simp [k4Thread_eq_iff])]; exact hpc5_0)
      hp8 hif8 hge8
  obtain ⟨_, s10, r10, hm10, hp10, hif10, hpc10_1, hpcO10, hge10⟩ :=
    k4_run_relay_tnz_finish (w := w) (t := 1) hargs (by decide)
      (by rw [hpc9O _ (by simp [k4Thread_eq_iff]), hpcO8 _ (by simp [k4Thread_eq_iff]), hpcO7 _ (by simp [k4Thread_eq_iff])]; exact hpc6_1) hp9 hif9 hge9
  obtain ⟨_, s11, r11, hm11, hp11, hif11, hpc11_2, hpcO11, hge11⟩ :=
    k4_run_relay_tnz_finish (w := w) (t := 2) hargs (by decide)
      (by rw [hpcO10 _ (by simp [k4Thread_eq_iff]), hpc9O _ (by simp [k4Thread_eq_iff]), hpcO8 _ (by simp [k4Thread_eq_iff])]; exact hpc7_2) hp10 hif10 hge10
  obtain ⟨_, s12, r12, hm12, hp12, hif12, hpc12_3, hpcO12, _⟩ :=
    k4_run_relay_tnz_finish (w := w) (t := 3) hargs (by decide)
      (by rw [hpcO11 _ (by simp [k4Thread_eq_iff]), hpcO10 _ (by simp [k4Thread_eq_iff]), hpc9O _ (by simp [k4Thread_eq_iff])]; exact hpc8_3) hp11 hif11 hge11
  have hmEq : s12.mem = w.put s8.mem (flagAddr (k4Peer r.val pid.val) (k4Seg r.val pid.val)) (.of .nat 11) := by
    rw [hm12, hm11, hm10, hm9]
  refine ⟨_, s12, run_trans (run_trans (run_trans (run_trans r1 r2) r3) r4)
    (run_trans (run_trans (run_trans (run_trans r5 r6) r7) r8)
      (run_trans (run_trans (run_trans r9 r10) r11) r12)),
    hp12, hif12, ?_, ?_, ?_, ?_, ?_⟩
  · intro t; fin_cases t
    · rw [hpcO12 _ (by simp [k4Thread_eq_iff]), hpcO11 _ (by simp [k4Thread_eq_iff]), hpcO10 _ (by simp [k4Thread_eq_iff])]; exact hpc9_0
    · rw [hpcO12 _ (by simp [k4Thread_eq_iff]), hpcO11 _ (by simp [k4Thread_eq_iff])]; exact hpc10_1
    · rw [hpcO12 _ (by simp [k4Thread_eq_iff])]; exact hpc11_2
    · exact hpc12_3
  · intro a hneA
    have h0 := hneA 0; simp only [Fin.val_zero] at h0
    rw [hpcO12 a (hneA 3), hpcO11 a (hneA 2), hpcO10 a (hneA 1), hpc9O a h0,
        hpcO8 a (hneA 3), hpcO7 a (hneA 2), hpcO6 a (hneA 1), hpcO5 a (hneA 0),
        hpcO4 a (hneA 3), hpcO3 a (hneA 2), hpcO2 a (hneA 1), hpcO1 a (hneA 0)]
  · rw [hmEq, w.read_same]
  · intro q hreg hneQ
    have hneB : ∀ (t' j' : Fin 4), q ≠ bufAddr (k4Peer r.val pid.val) (k4Seg r.val pid.val * 16 + (4 * t'.val + j'.val)) := fun _ _ heq => by
      subst heq; exact buf_ne_flag hreg
    rw [hmEq, w.read_other _ _ _ _ hneQ, hpres8 _ (hneB 3), hpres7 _ (hneB 2), hpres6 _ (hneB 1), hpres5 _ (hneB 0), hm4]
  · intro s' d' k' hdir'
    have hneB : ∀ (t' j' : Fin 4), bufAddr d'.val (s'.val * 16 + k'.val) ≠ bufAddr (k4Peer r.val pid.val) (k4Seg r.val pid.val * 16 + (4 * t'.val + j'.val)) := by
      intro t' j' heq; rw [bufAddr_eq_iff] at heq
      have h1 : k4Peer r.val pid.val = d'.val := heq.1.symm
      have h2 : k4Seg r.val pid.val = s'.val := by omega
      have hp1 := hprp.1; rw [h1, h2, k4_isRelay_symm, hdir'] at hp1; cases hp1
    rw [hmEq, w.read_other _ _ _ _ (bufAddr_ne_flagAddr _ _ _ _),
        hpres8 _ (hneB 3), hpres7 _ (hneB 2), hpres6 _ (hneB 1), hpres5 _ (hneB 0), hm4]

/-- Run an entire Waiter CTA `(r, r)` (all 4 threads) to `none` once all 3 remote flags on `r` equal `11`! -/
private theorem k4_run_waiter_cta {p : Program} {stScope waitScope waitSem : String} {wm : Dist.Mode}
    {w : CellWrites}
    (hargs : ∀ r pid t : Fin 4, k4ArgsOf? p r.val pid.val t.val = .ok (k4Args r.val pid.val t.val))
    (hwait : (waitScope = "sys" ∧ waitSem = "acquire" ∧ wm = .atomic .sys .acquire) ∨
             (waitScope = "gpu" ∧ waitSem = "acquire" ∧ wm = .atomic .gpu .acquire) ∨
             (waitScope = "sys" ∧ waitSem = "volatile" ∧ wm = .plain))
    {r : Fin 4} {s : Config K4PC}
    (hpc : ∀ t : Fin 4, ∃ hs, s.pc (k4Thread r.val r.val t.val) =
      some (.ready (K4PC.mk (k4Thread r.val r.val t.val) (.ok (k4InitCur stScope waitScope waitSem r.val r.val t.val)) hs)))
    (hflags : ∀ t : Fin 4, t ≠ r → s.mem.cell (flagAddr r.val t.val) = .of .nat 11)
    (hpend : s.pending = []) (hnoIF : ∀ q, ¬ InFlight s.trace q) :
    ∃ cs u, Run (k4LaunchOf p w) s cs u ∧
      u.pending = [] ∧ (∀ q, ¬ InFlight u.trace q) ∧
      (∀ t : Fin 4, u.pc (k4Thread r.val r.val t.val) = none) ∧
      (∀ a, (∀ t : Fin 4, a ≠ k4Thread r.val r.val t.val) → u.pc a = s.pc a) ∧
      u.mem = s.mem := by
  have hToArr : ∀ (t : Fin 4) (s0 : Config K4PC),
      (∃ hs, s0.pc (k4Thread r.val r.val t.val) =
        some (.ready (K4PC.mk (k4Thread r.val r.val t.val) (.ok (k4InitCur stScope waitScope waitSem r.val r.val t.val)) hs))) →
      s0.mem = s.mem → s0.pending = [] → (∀ q, ¬ InFlight s0.trace q) →
      ∃ cs1 s1, Run (k4LaunchOf p w) s0 cs1 s1 ∧
        s1.mem = s.mem ∧ s1.pending = [] ∧ (∀ q, ¬ InFlight s1.trace q) ∧
        (∃ hs1, s1.pc (k4Thread r.val r.val t.val) =
          some (.ready (K4PC.mk (k4Thread r.val r.val t.val) (.ok (k4WaitSyncWaitCur r.val r.val t.val)) hs1))) ∧
        (∀ a, a ≠ k4Thread r.val r.val t.val → s1.pc a = s0.pc a) ∧
        Counter.value (k4LaunchOf p w).initialCount s1.trace (k4PhaseObj r.val r.val) =
          Counter.value (k4LaunchOf p w).initialCount s0.trace (k4PhaseObj r.val r.val) + 1 := by
    intro t s0 ⟨hs0, hpc0⟩ hm0 hp0 hif0
    by_cases htr : t = r
    · subst t
      have hfireA : Fire (k4LaunchOf p w)
          { s0.toMachine with history := s0.history ++ [.segment (k4Thread r.val r.val r.val) ∅ ∅] }
          ⟨k4Thread r.val r.val r.val, SyncCut.half ⟨r.val, [r.val]⟩ 4 0, .noValue⟩
          s0.mem s0.pending none := by
        dsimp [SyncCut.half, SyncCut.phaseObject]
        exact Fire.bump _ _ (Counter.value (k4LaunchOf p w).initialCount s0.trace (k4PhaseObj r.val r.val))
          (fun _ => by simp [Machine.count?, Machine.trace, Occurrence.event?, k4PhaseObj, SyncCut.phaseObject])
      have rA := k4_run_seg_fire (w := w) hargs hpc0 hif0 hp0 rfl
        (by simp [SyncCut.half, SyncCut.phaseObject, Event.AccessibleBy, Event.accesses, Bump.accesses])
        (k4_stage_init_waiter_self stScope waitScope waitSem r s0.mem) hfireA
      obtain ⟨hs1, h1Eq⟩ := k4Scope_const_cont (nextCur := k4WaitSyncWaitCur r.val r.val r.val) (k4Scoped_cons_int (k4ActiveNames_scoped r.val r.val r.val)) [none]
      refine ⟨_, _, rA, hm0, hp0, ?_, ⟨hs1, by dsimp only; rw [Function.update_self, h1Eq]⟩,
        fun a ha => by dsimp only; exact Function.update_of_ne ha _ _, ?_⟩
      · intro q ⟨tr, hpos, hdst⟩; apply hif0 q ⟨tr, ?_, hdst⟩
        simpa [Transfer.pending, Machine.trace, Occurrence.event?, SyncCut.half] using hpos
      · simp [Counter.value, Machine.trace, List.filterMap_append, List.foldl_append, Occurrence.event?, SyncCut.half, k4PhaseObj, Event.bump?, SignalOp.apply]
    · have rW := k4_run_seg_fire (w := w) hargs hpc0 hif0 hp0 rfl
        (by intro _ q _ hq; simp [Event.accesses] at hq; rcases hq with ⟨-, rfl, -⟩; exact k4_accessible_flag _ _ _)
        (k4_stage_init_waiter_active stScope waitScope waitSem wm hwait r t htr s0.mem)
        (Fire.wait _ (.word (flagAddr r.val t.val)) .eq 11 wm 11 (by simp [Machine.count?, hm0, hflags t htr]) rfl)
      obtain ⟨hsMid, hmidEq⟩ := k4Scope_const_cont (nextCur := k4WaitSyncArrCur r.val r.val t.val) (k4ActiveNames_scoped r.val r.val t.val) [some (.of .nat 11)]
      let sM : Config K4PC :=
        { mem := s0.mem,
          history := s0.history ++ [Occurrence.segment (k4Thread r.val r.val t.val) ∅ ∅,
            Occurrence.issued (k4Thread r.val r.val t.val) ⟨k4Thread r.val r.val t.val, .wait (.word (flagAddr r.val t.val)) .eq 11 wm, .noValue⟩],
          pending := s0.pending,
          pc := Function.update s0.pc (k4Thread r.val r.val t.val) (some (.ready (K4PC.mk (k4Thread r.val r.val t.val) (.ok (k4WaitSyncArrCur r.val r.val t.val)) hsMid))) }
      have rW' : Run (k4LaunchOf p w) s0 [Choice.agent (k4Thread r.val r.val t.val), Choice.agent (k4Thread r.val r.val t.val)] sM := by
        simpa only [sM, hmidEq] using rW
      have hifM : ∀ q, ¬ InFlight sM.trace q := by
        intro q ⟨tr, hpos, hdst⟩; apply hif0 q ⟨tr, ?_, hdst⟩
        simpa [sM, Transfer.pending, Machine.trace, Occurrence.event?] using hpos
      have hfireA : Fire (k4LaunchOf p w)
          { sM.toMachine with history := sM.history ++ [.segment (k4Thread r.val r.val t.val) ∅ ∅] }
          ⟨k4Thread r.val r.val t.val, SyncCut.half ⟨r.val, [r.val]⟩ 4 0, .noValue⟩
          s0.mem s0.pending none := by
        dsimp [SyncCut.half, SyncCut.phaseObject]
        exact Fire.bump _ _ (Counter.value (k4LaunchOf p w).initialCount sM.trace (k4PhaseObj r.val r.val))
          (fun _ => by simp [Machine.count?, Machine.trace, Occurrence.event?, k4PhaseObj, SyncCut.phaseObject])
      have rA := k4_run_seg_fire (w := w) hargs (s := sM)
        (Function.update_self _ _ _) hifM hp0 rfl
        (by simp [SyncCut.half, SyncCut.phaseObject, Event.AccessibleBy, Event.accesses, Bump.accesses])
        (k4_stage_wait_sync_arr r r t s0.mem) hfireA
      obtain ⟨hs1, h1Eq⟩ := k4Scope_const_cont (nextCur := k4WaitSyncWaitCur r.val r.val t.val) (k4Scoped_cons_int (k4ActiveNames_scoped r.val r.val t.val)) [none]
      refine ⟨_, _, run_trans rW' rA, hm0, hp0, ?_, ⟨hs1, by dsimp only; rw [Function.update_self, h1Eq]⟩,
        fun a ha => by simp [sM, Function.update_of_ne ha], ?_⟩
      · intro q ⟨tr, hpos, hdst⟩; apply hifM q ⟨tr, ?_, hdst⟩
        simpa [Transfer.pending, Machine.trace, Occurrence.event?, SyncCut.half] using hpos
      · simp [sM, Counter.value, Machine.trace, List.filterMap_append, List.foldl_append, Occurrence.event?, SyncCut.half, k4PhaseObj, Event.bump?, SignalOp.apply]
  have hFromWait : ∀ (t : Fin 4) (s0 : Config K4PC),
      (∃ hs, s0.pc (k4Thread r.val r.val t.val) =
        some (.ready (K4PC.mk (k4Thread r.val r.val t.val) (.ok (k4WaitSyncWaitCur r.val r.val t.val)) hs))) →
      s0.mem = s.mem → s0.pending = [] → (∀ q, ¬ InFlight s0.trace q) →
      4 ≤ Counter.value (k4LaunchOf p w).initialCount s0.trace (k4PhaseObj r.val r.val) →
      ∃ cs1 s1, Run (k4LaunchOf p w) s0 cs1 s1 ∧
        s1.mem = s.mem ∧ s1.pending = [] ∧ (∀ q, ¬ InFlight s1.trace q) ∧
        s1.pc (k4Thread r.val r.val t.val) = none ∧
        (∀ a, a ≠ k4Thread r.val r.val t.val → s1.pc a = s0.pc a) ∧
        4 ≤ Counter.value (k4LaunchOf p w).initialCount s1.trace (k4PhaseObj r.val r.val) := by
    intro t s0 ⟨hs0, hpc0⟩ hm0 hp0 hif0 hge0
    have rW := k4_run_seg_fire (w := w) hargs hpc0 hif0 hp0 rfl
      (by simp [SyncCut.half, SyncCut.phaseObject, Event.AccessibleBy, Event.accesses])
      (k4_stage_wait_sync_wait r r t s0.mem)
      (by dsimp [SyncCut.half, SyncCut.phaseObject]; exact Fire.wait _ (k4PhaseObj r.val r.val) .ge 4 (.atomic .cta .acquire) _ rfl (by
        simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil, Occurrence.event?, List.append_nil]; exact hge0))
    obtain ⟨hsD, hDEq⟩ := k4Scope_const_cont (nextCur := k4WaitDoneCur r.val r.val t.val) (k4Scoped_cons_int (k4Scoped_cons_int (k4ActiveNames_scoped r.val r.val t.val))) [none]
    let sD : Config K4PC :=
      { mem := s0.mem,
        history := s0.history ++ [Occurrence.segment (k4Thread r.val r.val t.val) ∅ ∅,
          Occurrence.issued (k4Thread r.val r.val t.val) ⟨k4Thread r.val r.val t.val, SyncCut.half ⟨r.val, [r.val]⟩ 4 1, .noValue⟩],
        pending := s0.pending,
        pc := Function.update s0.pc (k4Thread r.val r.val t.val) (some (.ready (K4PC.mk (k4Thread r.val r.val t.val) (.ok (k4WaitDoneCur r.val r.val t.val)) hsD))) }
    have rW' : Run (k4LaunchOf p w) s0 [Choice.agent (k4Thread r.val r.val t.val), Choice.agent (k4Thread r.val r.val t.val)] sD := by
      simpa only [sD, hDEq, SyncCut.phaseObject, k4PhaseObj] using rW
    have rF := k4_run_finish (w := w) hargs (s := sD) (Function.update_self _ _ _) (k4_stage_wait_done r r t s0.mem)
    refine ⟨_, _, run_trans rW' rF, hm0, hp0, ?_, by simp [sD, Function.update_self],
      fun a ha => by simp [sD, Function.update_of_ne ha], ?_⟩
    · intro q ⟨tr, hpos, hdst⟩; apply hif0 q ⟨tr, ?_, hdst⟩
      simpa [sD, Transfer.pending, Machine.trace, Occurrence.event?, SyncCut.half] using hpos
    · simp only [sD, Counter.value, Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
        Occurrence.event?, List.foldl_append, List.foldl_nil, SyncCut.half, Event.bump?]
      exact hge0
  obtain ⟨_, s1, r1, hm1, hp1, hif1, hpc1_0, hpcO1, hc1⟩ := hToArr 0 s (hpc 0) rfl hpend hnoIF
  obtain ⟨_, s2, r2, hm2, hp2, hif2, hpc2_1, hpcO2, hc2⟩ := hToArr 1 s1 (by rw [hpcO1 _ (by simp [k4Thread_eq_iff])]; exact hpc 1) hm1 hp1 hif1
  obtain ⟨_, s3, r3, hm3, hp3, hif3, hpc3_2, hpcO3, hc3⟩ := hToArr 2 s2 (by rw [hpcO2 _ (by simp [k4Thread_eq_iff]), hpcO1 _ (by simp [k4Thread_eq_iff])]; exact hpc 2) hm2 hp2 hif2
  obtain ⟨_, s4, r4, hm4, hp4, hif4, hpc4_3, hpcO4, hc4⟩ := hToArr 3 s3 (by rw [hpcO3 _ (by simp [k4Thread_eq_iff]), hpcO2 _ (by simp [k4Thread_eq_iff]), hpcO1 _ (by simp [k4Thread_eq_iff])]; exact hpc 3) hm3 hp3 hif3
  have hge4 : 4 ≤ Counter.value (k4LaunchOf p w).initialCount s4.trace (k4PhaseObj r.val r.val) := by
    rw [hc4, hc3, hc2, hc1]; omega
  obtain ⟨_, s5, r5, hm5, hp5, hif5, hpc5_0, hpcO5, hge5⟩ := hFromWait 0 s4 (by rw [hpcO4 _ (by simp [k4Thread_eq_iff]), hpcO3 _ (by simp [k4Thread_eq_iff]), hpcO2 _ (by simp [k4Thread_eq_iff])]; exact hpc1_0) hm4 hp4 hif4 hge4
  obtain ⟨_, s6, r6, hm6, hp6, hif6, hpc6_1, hpcO6, hge6⟩ := hFromWait 1 s5 (by rw [hpcO5 _ (by simp [k4Thread_eq_iff]), hpcO4 _ (by simp [k4Thread_eq_iff]), hpcO3 _ (by simp [k4Thread_eq_iff])]; exact hpc2_1) hm5 hp5 hif5 hge5
  obtain ⟨_, s7, r7, hm7, hp7, hif7, hpc7_2, hpcO7, hge7⟩ := hFromWait 2 s6 (by rw [hpcO6 _ (by simp [k4Thread_eq_iff]), hpcO5 _ (by simp [k4Thread_eq_iff]), hpcO4 _ (by simp [k4Thread_eq_iff])]; exact hpc3_2) hm6 hp6 hif6 hge6
  obtain ⟨_, s8, r8, hm8, hp8, hif8, hpc8_3, hpcO8, _⟩ := hFromWait 3 s7 (by rw [hpcO7 _ (by simp [k4Thread_eq_iff]), hpcO6 _ (by simp [k4Thread_eq_iff]), hpcO5 _ (by simp [k4Thread_eq_iff])]; exact hpc4_3) hm7 hp7 hif7 hge7
  refine ⟨_, s8, run_trans (run_trans (run_trans (run_trans r1 r2) r3) r4) (run_trans (run_trans (run_trans r5 r6) r7) r8), hp8, hif8, ?_, ?_, hm8⟩
  · intro t; fin_cases t
    · rw [hpcO8 _ (by simp [k4Thread_eq_iff]), hpcO7 _ (by simp [k4Thread_eq_iff]), hpcO6 _ (by simp [k4Thread_eq_iff])]; exact hpc5_0
    · rw [hpcO8 _ (by simp [k4Thread_eq_iff]), hpcO7 _ (by simp [k4Thread_eq_iff])]; exact hpc6_1
    · rw [hpcO8 _ (by simp [k4Thread_eq_iff])]; exact hpc7_2
    · exact hpc8_3
  · intro a hneA
    rw [hpcO8 a (hneA 3), hpcO7 a (hneA 2), hpcO6 a (hneA 1), hpcO5 a (hneA 0),
        hpcO4 a (hneA 3), hpcO3 a (hneA 2), hpcO2 a (hneA 1), hpcO1 a (hneA 0)]


/-- **Main K4 S4 Correctness Theorem:** The shared-frontend K4 launch (`k4Launch w`, lowered
directly from `References.K4AllGatherPush2D.program` via `Program.bind` + `ScaleArgs.ofProgram` +
`Program.threadBody` + `Nested.threadLaunchWithPutBlock`) satisfies `ImplementsAll` against
`K4Result ∧ K4Flags` (matching S7 `allGather` for 2×2 nodes/ranks × 16 elements) and `Completes`
for every `CellWrites` and every `K4FreshFlags init ∧ K4Inputs init`. -/
theorem k4_implementsAll_completes (w : CellWrites) (init : DistState)
    (hfresh : K4FreshFlags init) (hin : K4Inputs init) :
    ImplementsAll (k4Launch w) init (fun f => K4Result init f.mem ∧ K4Flags f.mem) ∧
    Completes (k4Launch w) init := by
  have hsound := k4_soundLaunch w
  have hdrf := k4_drf w init hfresh
  -- Constructive completing run: 8 Direct Sender CTAs → 4 Hop-2 Relay CTAs → 4 Waiter CTAs!
  have hcomp : ∃ cs f, Run (k4Launch w) ((k4Launch w).initial init) cs f ∧ Complete f := by
    let s0 := (k4Launch w).initial init
    have hp0 : s0.pending = [] := rfl
    have hif0 : ∀ q, ¬ InFlight s0.trace q :=
      not_inFlight_of_no_initiate (fun _ hm => by simp [s0, Launch.initial, Machine.trace] at hm)
    have hinitPC : ∀ r pid t : Fin 4, ∃ hs, s0.pc (k4Thread r.val pid.val t.val) =
        some (.ready (K4PC.mk (k4Thread r.val pid.val t.val) (.ok (k4InitCur "sys" "sys" "acquire" r.val pid.val t.val)) hs)) := by
      intro r pid t
      refine ⟨fun _ hc => by cases hc; exact k4InitNames_scoped r.val pid.val t.val, ?_⟩
      simp [s0, Launch.initial, k4Launch, k4LaunchOf_start_eq (k4Start_repaired w) r pid t]
    have hneCta : ∀ {r1 p1 r2 p2 : Fin 4} (h : r1 ≠ r2 ∨ p1 ≠ p2) (t1 t2 : Fin 4),
        k4Thread r1.val p1.val t1.val ≠ k4Thread r2.val p2.val t2.val := by
      intro r1 p1 r2 p2 h t1 t2 heq; rw [k4Thread_eq_iff] at heq
      rcases h with h1 | h2
      · exact h1 (Fin.ext heq.1)
      · exact h2 (Fin.ext heq.2.1)
    -- Clean step-by-step state predicate for Phase 1 (8 Direct Sender CTAs)
    let PDir (done : List (Fin 4 × Fin 4)) (s : Config K4PC) : Prop :=
      s.pending = [] ∧ (∀ q, ¬ InFlight s.trace q) ∧
      (∀ r pid t : Fin 4,
        if (r, pid) ∈ done then s.pc (k4Thread r.val pid.val t.val) = none
        else ∃ hs, s.pc (k4Thread r.val pid.val t.val) =
          some (.ready (K4PC.mk (k4Thread r.val pid.val t.val) (.ok (k4InitCur "sys" "sys" "acquire" r.val pid.val t.val)) hs))) ∧
      (∀ a, (∀ r pid t : Fin 4, a ≠ k4Thread r.val pid.val t.val) → s.pc a = none) ∧
      (∀ r' : Fin 4, ∀ off : Fin 16,
        s.mem.cell (bufAddr r'.val (r'.val * 16 + off.val)) = init.cell (bufAddr r'.val (r'.val * 16 + off.val))) ∧
      (∀ src dst : Fin 4, (src, dst) ∈ done →
        s.mem.cell (flagAddr dst.val src.val) = .of .nat 11 ∧
        ∀ off : Fin 16, s.mem.cell (bufAddr dst.val (src.val * 16 + off.val)) = init.cell (bufAddr src.val (src.val * 16 + off.val)))
    have hDirStep : ∀ (done : List (Fin 4 × Fin 4)) (src dst : Fin 4) (s : Config K4PC),
        PDir done s → src ≠ dst → k4IsRelay src.val dst.val = Bool.false → (src, dst) ∉ done →
        ∃ cs u, Run (k4Launch w) s cs u ∧ PDir ((src, dst) :: done) u := by
      intro done src dst s ⟨hp, hif, hpc, hnon, hms, hdone⟩ hne hdir hnot
      have hpcSD : ∀ t : Fin 4, ∃ hs, s.pc (k4Thread src.val dst.val t.val) =
          some (.ready (K4PC.mk (k4Thread src.val dst.val t.val) (.ok (k4InitCur "sys" "sys" "acquire" src.val dst.val t.val)) hs)) := by
        intro t; have h := hpc src dst t; rwa [if_neg hnot] at h
      obtain ⟨cs, u, rU, hpU, hifU, hpcD, hpcO, hflU, hflO, hmsU, hotU, hdstU, _⟩ :=
        k4_run_direct_cta (p := k4Spec) (w := w) (sm := .atomic .sys .release)
          k4Args_ofProgram (Or.inl ⟨rfl, rfl⟩) hne hdir hin hpcSD hms hp hif
      refine ⟨cs, u, rU, hpU, hifU, ?_, ?_, hmsU, ?_⟩
      · intro r pid t
        by_cases hmem : (r, pid) ∈ (src, dst) :: done
        · rw [if_pos hmem]
          simp only [List.mem_cons, Prod.mk.injEq] at hmem
          rcases hmem with ⟨rfl, rfl⟩ | hmem'
          · exact hpcD t
          · have hneRP : r ≠ src ∨ pid ≠ dst := by
              by_contra hc; push Not at hc; exact hnot (hc.1 ▸ hc.2 ▸ hmem')
            rw [hpcO _ (fun t' => hneCta hneRP t t')]
            have h := hpc r pid t; rwa [if_pos hmem'] at h
        · rw [if_neg hmem]
          have hneRP : r ≠ src ∨ pid ≠ dst := by
            by_contra hc; push Not at hc; exact hmem (by simp [hc.1, hc.2])
          have hnot' : (r, pid) ∉ done := fun hm => hmem (List.mem_cons_of_mem _ hm)
          rw [hpcO _ (fun t' => hneCta hneRP t t')]
          have h := hpc r pid t; rwa [if_neg hnot'] at h
      · intro a ha
        rw [hpcO a (fun t => ha src dst t)]; exact hnon a ha
      · intro s' d' hmem
        simp only [List.mem_cons, Prod.mk.injEq] at hmem
        rcases hmem with ⟨rfl, rfl⟩ | hmem'
        · exact ⟨hflU, hdstU⟩
        · have hneSD : d' ≠ dst ∨ s' ≠ src := by
            by_contra hc; push Not at hc; exact hnot (hc.2 ▸ hc.1 ▸ hmem')
          have hneF : flagAddr d'.val s'.val ≠ flagAddr dst.val src.val := by
            intro hf; rw [flagAddr_eq_iff] at hf
            rcases hneSD with h1 | h2
            · exact h1 (Fin.ext hf.1)
            · exact h2 (Fin.ext hf.2)
          refine ⟨?_, ?_⟩
          · rw [hflO _ (by simp [flagAddr]) hneF]; exact (hdone s' d' hmem').1
          · intro off
            by_cases hsd : s' = d'
            · subst d'; exact hmsU s' off
            · rw [hotU s' d' off hsd hneSD]; exact (hdone s' d' hmem').2 off
    have hP0 : PDir [] s0 := by
      refine ⟨hp0, hif0, fun r pid t => by simp only [List.not_mem_nil, ↓reduceIte]; exact hinitPC r pid t,
        fun a ha => by simp [s0, Launch.initial, k4Launch, k4LaunchOf_start_none k4Args_ofProgram w ha], fun _ _ => rfl, fun _ _ h => by cases h⟩
    -- Execute all 8 Direct Sender CTAs: (0,1),(1,0),(2,3),(3,2),(0,2),(2,0),(1,3),(3,1)
    obtain ⟨_, s1, r1, hP1⟩ := hDirStep _ 0 1 s0 hP0 (by decide) (by decide) (by decide)
    obtain ⟨_, s2, r2, hP2⟩ := hDirStep _ 1 0 s1 hP1 (by decide) (by decide) (by decide)
    obtain ⟨_, s3, r3, hP3⟩ := hDirStep _ 2 3 s2 hP2 (by decide) (by decide) (by decide)
    obtain ⟨_, s4, r4, hP4⟩ := hDirStep _ 3 2 s3 hP3 (by decide) (by decide) (by decide)
    obtain ⟨_, s5, r5, hP5⟩ := hDirStep _ 0 2 s4 hP4 (by decide) (by decide) (by decide)
    obtain ⟨_, s6, r6, hP6⟩ := hDirStep _ 2 0 s5 hP5 (by decide) (by decide) (by decide)
    obtain ⟨_, s7, r7, hP7⟩ := hDirStep _ 1 3 s6 hP6 (by decide) (by decide) (by decide)
    obtain ⟨_, s8, r8, hP8⟩ := hDirStep _ 3 1 s7 hP7 (by decide) (by decide) (by decide)
    have rDir := run_trans (run_trans (run_trans (run_trans r1 r2) r3) r4) (run_trans (run_trans (run_trans r5 r6) r7) r8)
    -- Phase 2: 4 Hop-2 Relay CTAs: (0,3),(1,2),(2,1),(3,0)
    let PRel (done : List (Fin 4 × Fin 4)) (flagsDone : List (Fin 4 × Fin 4)) (s : Config K4PC) : Prop :=
      s.pending = [] ∧ (∀ q, ¬ InFlight s.trace q) ∧
      (∀ r pid t : Fin 4,
        if (r, pid) ∈ done then s.pc (k4Thread r.val pid.val t.val) = none
        else ∃ hs, s.pc (k4Thread r.val pid.val t.val) =
          some (.ready (K4PC.mk (k4Thread r.val pid.val t.val) (.ok (k4InitCur "sys" "sys" "acquire" r.val pid.val t.val)) hs))) ∧
      (∀ a, (∀ r pid t : Fin 4, a ≠ k4Thread r.val pid.val t.val) → s.pc a = none) ∧
      (∀ dst src : Fin 4, (dst, src) ∈ flagsDone → s.mem.cell (flagAddr dst.val src.val) = .of .nat 11) ∧
      (∀ src dst : Fin 4, src ≠ dst → k4IsRelay src.val dst.val = Bool.false → ∀ off : Fin 16,
        s.mem.cell (bufAddr dst.val (src.val * 16 + off.val)) = init.cell (bufAddr src.val (src.val * 16 + off.val)))
    have hRelStep : ∀ (done flagsDone : List (Fin 4 × Fin 4)) (r pid : Fin 4) (s : Config K4PC),
        PRel done flagsDone s → k4IsRelay r.val pid.val = Bool.true → (r, pid) ∉ done →
        (r, k4SegFin r pid) ∈ flagsDone →
        ∃ cs u, Run (k4Launch w) s cs u ∧ PRel ((r, pid) :: done) ((k4PeerFin r pid, k4SegFin r pid) :: flagsDone) u := by
      intro done flagsDone r pid s ⟨hp, hif, hpc, hnon, hfl, hdirM⟩ hrel hnot hflIn
      have hpcRP : ∀ t : Fin 4, ∃ hs, s.pc (k4Thread r.val pid.val t.val) =
          some (.ready (K4PC.mk (k4Thread r.val pid.val t.val) (.ok (k4InitCur "sys" "sys" "acquire" r.val pid.val t.val)) hs)) := by
        intro t; have h := hpc r pid t; rwa [if_neg hnot] at h
      have hsegP := k4_relay_hop1_is_direct hrel
      obtain ⟨cs, u, rU, hpU, hifU, hpcD, hpcO, hflU, hflO, hdirU⟩ :=
        k4_run_relay_cta (p := k4Spec) (w := w) (sm := .atomic .sys .release) (wm := .atomic .sys .acquire)
          k4Args_ofProgram (Or.inl ⟨rfl, rfl⟩) (Or.inl ⟨rfl, rfl, rfl⟩) hrel hin hpcRP
          (by simpa [k4SegFin_val] using hfl r (k4SegFin r pid) hflIn)
          (fun off => by simpa [k4SegFin_val] using hdirM (k4SegFin r pid) r hsegP.2.2 hsegP.2.1 off) hp hif
      refine ⟨cs, u, rU, hpU, hifU, ?_, ?_, ?_, ?_⟩
      · intro r' pid' t'
        by_cases hmem : (r', pid') ∈ (r, pid) :: done
        · rw [if_pos hmem]
          simp only [List.mem_cons, Prod.mk.injEq] at hmem
          rcases hmem with ⟨rfl, rfl⟩ | hmem'
          · exact hpcD t'
          · have hneRP : r' ≠ r ∨ pid' ≠ pid := by
              by_contra hc; push Not at hc; exact hnot (hc.1 ▸ hc.2 ▸ hmem')
            rw [hpcO _ (fun t0 => hneCta hneRP t' t0)]
            have h := hpc r' pid' t'; rwa [if_pos hmem'] at h
        · rw [if_neg hmem]
          have hneRP : r' ≠ r ∨ pid' ≠ pid := by
            by_contra hc; push Not at hc; exact hmem (by simp [hc.1, hc.2])
          have hnot' : (r', pid') ∉ done := fun hm => hmem (List.mem_cons_of_mem _ hm)
          rw [hpcO _ (fun t0 => hneCta hneRP t' t0)]
          have h := hpc r' pid' t'; rwa [if_neg hnot'] at h
      · intro a ha; rw [hpcO a (fun t => ha r pid t)]; exact hnon a ha
      · intro dst src hmem
        simp only [List.mem_cons, Prod.mk.injEq] at hmem
        rcases hmem with ⟨rfl, rfl⟩ | hmem'
        · simpa [k4PeerFin_val, k4SegFin_val] using hflU
        · by_cases hfeq : flagAddr dst.val src.val = flagAddr (k4Peer r.val pid.val) (k4Seg r.val pid.val)
          · rw [hfeq]; exact hflU
          · rw [hflO _ (by simp [flagAddr]) hfeq]; exact hfl dst src hmem'
      · intro src dst hne hdir' off
        rw [hdirU src dst off hdir']; exact hdirM src dst hne hdir' off
    have hPR0 : PRel [(3, 1), (1, 3), (2, 0), (0, 2), (3, 2), (2, 3), (1, 0), (0, 1)]
        [(1, 3), (3, 1), (0, 2), (2, 0), (2, 3), (3, 2), (0, 1), (1, 0)] s8 := by
      rcases hP8 with ⟨hp, hif, hpc, hnon, _, hdone⟩
      refine ⟨hp, hif, hpc, hnon, ?_, ?_⟩
      · intro dst src hm
        have hsw : (src, dst) ∈ [(3, 1), (1, 3), (2, 0), (0, 2), (3, 2), (2, 3), (1, 0), (0, 1)] :=
          (by decide : ∀ dst src : Fin 4, (dst, src) ∈ [(1, 3), (3, 1), (0, 2), (2, 0), (2, 3), (3, 2), (0, 1), (1, 0)] →
            (src, dst) ∈ [(3, 1), (1, 3), (2, 0), (0, 2), (3, 2), (2, 3), (1, 0), (0, 1)]) dst src hm
        exact (hdone src dst hsw).1
      · intro src dst hne hdir' off
        have hmem : (src, dst) ∈ [(3, 1), (1, 3), (2, 0), (0, 2), (3, 2), (2, 3), (1, 0), (0, 1)] :=
          (by decide : ∀ src dst : Fin 4, src ≠ dst → k4IsRelay src.val dst.val = Bool.false →
            (src, dst) ∈ [(3, 1), (1, 3), (2, 0), (0, 2), (3, 2), (2, 3), (1, 0), (0, 1)]) src dst hne hdir'
        exact (hdone src dst hmem).2 off
    obtain ⟨_, s9, r9, hPR1⟩ := hRelStep _ _ 0 3 s8 hPR0 (by decide) (by decide) (by decide)
    obtain ⟨_, s10, r10, hPR2⟩ := hRelStep _ _ 1 2 s9 hPR1 (by decide) (by decide) (by decide)
    obtain ⟨_, s11, r11, hPR3⟩ := hRelStep _ _ 2 1 s10 hPR2 (by decide) (by decide) (by decide)
    obtain ⟨_, s12, r12, hPR4⟩ := hRelStep _ _ 3 0 s11 hPR3 (by decide) (by decide) (by decide)
    have rRel := run_trans (run_trans (run_trans r9 r10) r11) r12
    -- Phase 3: 4 Waiter CTAs: (0,0), (1,1), (2,2), (3,3)
    rcases hPR4 with ⟨hp12, hif12, hpc12, hnon12, hfl12, _⟩
    have hallFlags12 : ∀ r t : Fin 4, t ≠ r → s12.mem.cell (flagAddr r.val t.val) = .of .nat 11 := by
      intro r t hne
      apply hfl12 r t
      exact (by decide : ∀ r t : Fin 4, t ≠ r → (r, t) ∈
        [(k4PeerFin 3 0, k4SegFin 3 0), (k4PeerFin 2 1, k4SegFin 2 1), (k4PeerFin 1 2, k4SegFin 1 2), (k4PeerFin 0 3, k4SegFin 0 3),
         (1, 3), (3, 1), (0, 2), (2, 0), (2, 3), (3, 2), (0, 1), (1, 0)]) r t hne
    let PWait (done : List (Fin 4 × Fin 4)) (s : Config K4PC) : Prop :=
      s.pending = [] ∧ (∀ q, ¬ InFlight s.trace q) ∧ s.mem = s12.mem ∧
      (∀ r pid t : Fin 4,
        if (r, pid) ∈ done then s.pc (k4Thread r.val pid.val t.val) = none
        else ∃ hs, s.pc (k4Thread r.val pid.val t.val) =
          some (.ready (K4PC.mk (k4Thread r.val pid.val t.val) (.ok (k4InitCur "sys" "sys" "acquire" r.val pid.val t.val)) hs))) ∧
      (∀ a, (∀ r pid t : Fin 4, a ≠ k4Thread r.val pid.val t.val) → s.pc a = none)
    have hWaitStep : ∀ (done : List (Fin 4 × Fin 4)) (r : Fin 4) (s : Config K4PC),
        PWait done s → (r, r) ∉ done →
        ∃ cs u, Run (k4Launch w) s cs u ∧ PWait ((r, r) :: done) u := by
      intro done r s ⟨hp, hif, hm, hpc, hnon⟩ hnot
      have hpcRR : ∀ t : Fin 4, ∃ hs, s.pc (k4Thread r.val r.val t.val) =
          some (.ready (K4PC.mk (k4Thread r.val r.val t.val) (.ok (k4InitCur "sys" "sys" "acquire" r.val r.val t.val)) hs)) := by
        intro t; have h := hpc r r t; rwa [if_neg hnot] at h
      obtain ⟨cs, u, rU, hpU, hifU, hpcD, hpcO, hmU⟩ :=
        k4_run_waiter_cta (p := k4Spec) (w := w) (wm := .atomic .sys .acquire)
          k4Args_ofProgram (Or.inl ⟨rfl, rfl, rfl⟩) hpcRR (fun t hne => by rw [hm]; exact hallFlags12 r t hne) hp hif
      refine ⟨cs, u, rU, hpU, hifU, hmU.trans hm, ?_, ?_⟩
      · intro r' pid' t'
        by_cases hmem : (r', pid') ∈ (r, r) :: done
        · rw [if_pos hmem]
          simp only [List.mem_cons, Prod.mk.injEq] at hmem
          rcases hmem with ⟨rfl, rfl⟩ | hmem'
          · exact hpcD t'
          · have hneRP : r' ≠ r ∨ pid' ≠ r := by
              by_contra hc; push Not at hc; rcases hc with ⟨rfl, rfl⟩; exact hnot hmem'
            rw [hpcO _ (fun t0 => hneCta hneRP t' t0)]
            have h := hpc r' pid' t'; rwa [if_pos hmem'] at h
        · rw [if_neg hmem]
          have hneRP : r' ≠ r ∨ pid' ≠ r := by
            by_contra hc; push Not at hc; exact hmem (by simp [hc.1, hc.2])
          have hnot' : (r', pid') ∉ done := fun hm => hmem (List.mem_cons_of_mem _ hm)
          rw [hpcO _ (fun t0 => hneCta hneRP t' t0)]
          have h := hpc r' pid' t'; rwa [if_neg hnot'] at h
      · intro a ha; rw [hpcO a (fun t => ha r r t)]; exact hnon a ha
    have hPW0 : PWait [(3, 0), (2, 1), (1, 2), (0, 3), (3, 1), (1, 3), (2, 0), (0, 2), (3, 2), (2, 3), (1, 0), (0, 1)] s12 :=
      ⟨hp12, hif12, rfl, hpc12, hnon12⟩
    obtain ⟨_, s13, r13, hPW1⟩ := hWaitStep _ 0 s12 hPW0 (by decide)
    obtain ⟨_, s14, r14, hPW2⟩ := hWaitStep _ 1 s13 hPW1 (by decide)
    obtain ⟨_, s15, r15, hPW3⟩ := hWaitStep _ 2 s14 hPW2 (by decide)
    obtain ⟨_, s16, r16, hPW4⟩ := hWaitStep _ 3 s15 hPW3 (by decide)
    have rWait := run_trans (run_trans (run_trans r13 r14) r15) r16
    refine ⟨_, s16, run_trans (run_trans rDir rRel) rWait, ?_, fun _ h => by simp [hPW4.1] at h⟩
    intro a
    by_cases hex : ∃ r pid t : Fin 4, a = k4Thread r.val pid.val t.val
    · obtain ⟨r, pid, t, rfl⟩ := hex
      have hmem : (r, pid) ∈ [(3, 3), (2, 2), (1, 1), (0, 0), (3, 0), (2, 1), (1, 2), (0, 3),
          (3, 1), (1, 3), (2, 0), (0, 2), (3, 2), (2, 3), (1, 0), (0, 1)] := by
        fin_cases r <;> fin_cases pid <;> decide
      have h := hPW4.2.2.2.1 r pid t
      rwa [if_pos hmem] at h
    · push Not at hex; exact hPW4.2.2.2.2 a hex
  have hnoFault : ∀ cs f, Run (k4Launch w) ((k4Launch w).initial init) cs f → ¬ Fault (k4Launch w) f :=
    fun _ _ r => k4_no_fault w init hfresh hin r
  refine ⟨⟨⟨hsound, hdrf, hnoFault⟩, fun _ _ r done => k4_post w init hfresh hin r done⟩, ?_⟩
  obtain ⟨cs, f, run, done⟩ := hcomp
  exact ⟨cs, f, run, done, hdrf cs f run⟩

/-- **Concrete 4-Rank × 16-Element Witness for K4 (2×2 Logical Nodes, 64 Distinct `int32` Values):**
constructs an explicit initial `DistState` satisfying `K4FreshFlags` and `K4Inputs`, and derives
both `ImplementsAll` and `Completes` on the real shared-frontend launch `k4Launch w`. -/
theorem k4_concrete_witness (w : CellWrites) :
    let init : DistState :=
      { numRanks := 4
        cell := fun q =>
          match q.space with
          | .global r =>
            if q.region = bufReg `symm_buf then
              .of .int (Int.ofNat (r * 100 + q.offset + 1))
            else .of .nat 0
          | _ => .of .nat 0
        context := k4StubState.context }
    K4FreshFlags init ∧ K4Inputs init ∧
    ImplementsAll (k4Launch w) init (fun f => K4Result init f.mem ∧ K4Flags f.mem) ∧
    Completes (k4Launch w) init := by
  intro init
  have hfresh : K4FreshFlags init := by
    intro r p _; simp [init, flagAddr, buf_ne_flag.symm]
  have hin : K4Inputs init := by
    intro r k
    simp [init, bufAddr, PutCut.toScalar, MemCell.of]
  exact ⟨hfresh, hin, k4_implementsAll_completes w init hfresh hin⟩

/-! ### AST Negative Controls Directly on `K4AllGatherPush2D.program` via `Nested.threadLaunchWithPutBlock` -/

/-- Shared 2-hop negative-control witness: for any K4 AST variant passing `Nested.threadLaunchWithPutBlock`
whose `(sm, wm)` fail `Mode.AtomicFor` and `Mode.Pairs` across ranks 2 and 0 (crossing nodes 1 → 0!),
running Hop-1 Direct Sender CTA `(2, 0)` (all 4 threads through `T.put_block`, `T.sync_threads()`, and
`t = 0`'s `T.st`) followed by Hop-2 Relay thread `(0, 3, 0)`'s `T.wait_eq(flagAddr 0 2, 11, wm)` yields
a concrete reachable S4 `DataRace` on the cross-node relay handoff flag `flagAddr 0 2`! -/
private theorem k4_neg_flag_race {p : Program} {stScope waitScope waitSem : String}
    {sm wm : Dist.Mode} (w : CellWrites) (init : DistState) (hin : K4Inputs init)
    (hargs : ∀ r pid t : Fin 4, k4ArgsOf? p r.val pid.val t.val = .ok (k4Args r.val pid.val t.val))
    (hstart : ∀ r pid t : Fin 4, (k4RawLaunchOf p w).start (k4Thread r.val pid.val t.val) =
      some (.ok (k4InitCur stScope waitScope waitSem r.val pid.val t.val)))
    (hmem : (stScope = "sys" ∧ sm = .atomic .sys .release) ∨ (stScope = "gpu" ∧ sm = .atomic .gpu .release))
    (hwait : (waitScope = "sys" ∧ waitSem = "acquire" ∧ wm = .atomic .sys .acquire) ∨
             (waitScope = "gpu" ∧ waitSem = "acquire" ∧ wm = .atomic .gpu .acquire) ∨
             (waitScope = "sys" ∧ waitSem = "volatile" ∧ wm = .plain))
    (hnatom : ¬ Mode.AtomicFor (k4Thread 2 0 0) (k4Thread 0 3 0) sm wm)
    (hnpairs : ¬ Mode.Pairs .global (flagAddr 0 2) (k4Thread 2 0 0) (k4Thread 0 3 0) sm wm) :
    ¬ DRF (k4LaunchOf p w) init := by
  intro hdrf
  let s0 := (k4LaunchOf p w).initial init
  have hp0 : s0.pending = [] := rfl
  have hif0 : ∀ q, ¬ InFlight s0.trace q :=
    not_inFlight_of_no_initiate (fun _ hm => by simp [s0, Launch.initial, Machine.trace] at hm)
  have hinitPC : ∀ r pid t : Fin 4, ∃ hs, s0.pc (k4Thread r.val pid.val t.val) =
      some (.ready (K4PC.mk (k4Thread r.val pid.val t.val) (.ok (k4InitCur stScope waitScope waitSem r.val pid.val t.val)) hs)) := by
    intro r pid t
    refine ⟨fun _ hc => by cases hc; exact k4InitNames_scoped r.val pid.val t.val, ?_⟩
    simp [s0, Launch.initial, k4LaunchOf_start_eq hstart r pid t]
  -- 1. Run Hop-1 Direct Sender CTA `(2, 0)` (rank 2 on node 1 → rank 0 on node 0) completely!
  obtain ⟨cs1, s1, r1, hp1, hif1, hd1, ho1, hfl02, _, _, _, _, hh1⟩ :=
    k4_run_direct_cta (p := p) (w := w) (sm := sm) hargs hmem (src := 2) (dst := 0) (by decide) (by decide) hin (hinitPC 2 0) (fun _ _ => rfl) hp0 hif0
  have inv1 := k4StateInv_run w init hargs hstart hmem hwait r1
  -- Find `(2, 0, 0)`'s release store to `flagAddr 0 2` in `s1.history` at index `iRel`
  have hiRelEx : ∃ iRel, iRel < s1.history.length ∧
      s1.history[iRel]? = some (.issued (k4Thread 2 0 0)
        ⟨k4Thread 2 0 0, .access .store (flagAddr 0 2) sm, .store (.of .nat 11)⟩) := by
    obtain ⟨k0, rv0, hk0le, hem0, hcur0, _⟩ := inv1.threadOk 2 0 0
    simp only [Fin.val_zero, Fin.val_two] at hem0
    have hpc0 : s1.pc (k4Thread 2 0 0) = none := hd1 0
    have hk011 : k0 = 11 := by
      unfold K4ThreadCursor at hcur0
      simp only [Fin.val_zero, Fin.val_two, show (0 : Fin 4) ≠ 2 by decide, show k4IsRelay 2 0 = Bool.false by decide, ↓reduceIte, hpc0] at hcur0
      have hk0 : k0 = 0 ∨ k0 = 1 ∨ k0 = 2 ∨ k0 = 3 ∨ k0 = 4 ∨ k0 = 5 ∨ k0 = 6 ∨ k0 = 7 ∨ k0 = 8 ∨ k0 = 9 ∨ k0 = 10 ∨ k0 = 11 ∨ 12 ≤ k0 := by omega
      rcases hk0 with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
      all_goals try ((rcases hcur0 with ⟨_, h⟩ | ⟨_, h, _⟩ <;> cases h); done)
      all_goals try (rcases hcur0 with ⟨_, _, ⟨_, h⟩ | ⟨_, h, _⟩⟩ | ⟨_, _, _, h⟩ <;> cases h)
      · rfl
      · rcases Nat.exists_eq_add_of_le' hge with ⟨m, rfl⟩; exact False.elim hcur0
    have hget10 : (agentEmissions (k4Thread 2 0 0) s1.history)[10]? =
        some ⟨k4Thread 2 0 0, .access .store (flagAddr 0 2) sm, .store (.of .nat 11)⟩ := by
      rw [hem0, hk011]; unfold k4Events; simp [k4IsRelay]
    obtain ⟨iRel, hiRel, _⟩ := agentEmissions_getElem?_exists_index hget10
    exact ⟨iRel, (List.getElem?_eq_some_iff.mp hiRel).1, hiRel⟩
  obtain ⟨iRel, hiRelLt, hiRel⟩ := hiRelEx
  have hs1Rank2 : ∀ o ∈ s1.history, ∃ t : Fin 4, o.program? = some (k4Thread 2 0 t.val) := by
    intro o ho; rcases hh1 o ho with ho0 | h
    · simp [s0, Launch.initial] at ho0
    · exact h
  -- 2. Run Hop-2 Relay thread `(0, 3, 0)` through `T.wait_eq(flagAddr 0 2, 11, wm)`!
  obtain ⟨hsW, hpcW⟩ := hinitPC 0 3 0
  have hpcW1 : s1.pc (k4Thread 0 3 0) = some (.ready (K4PC.mk (k4Thread 0 3 0) (.ok (k4InitCur stScope waitScope waitSem 0 3 0)) hsW)) := by
    rw [ho1 _ (fun t heq => by rw [k4Thread_eq_iff] at heq; omega)]; exact hpcW
  have rW := k4_run_seg_fire (w := w) hargs (r := 0) (pid := 3) (t := 0) hpcW1 hif1 hp1 rfl
    (by intro _ q _ hq; simp [Event.accesses] at hq; rcases hq with ⟨-, rfl, -⟩; exact k4_accessible_flag _ _ _)
    (k4_stage_init_relay_t0 stScope waitScope waitSem wm hwait 0 3 (by decide) s1.mem)
    (Fire.wait _ (.word (flagAddr 0 2)) .eq 11 wm 11 (by simp only [Fin.val_zero, Fin.val_two] at hfl02; simp [Machine.count?, hfl02]) rfl)
  obtain ⟨hs2W, h2WEq⟩ := k4Scope_const_cont (nextCur := k4RelaySync1ArrCur stScope 0 3 0) (k4ElseNames_scoped 0 3 0) [some (.of .nat 11)]
  let s2 : Config K4PC :=
    { mem := s1.mem,
      history := s1.history ++ [Occurrence.segment (k4Thread 0 3 0) ∅ ∅,
        Occurrence.issued (k4Thread 0 3 0) ⟨k4Thread 0 3 0, .wait (.word (flagAddr 0 2)) .eq 11 wm, .noValue⟩],
      pending := s1.pending,
      pc := Function.update s1.pc (k4Thread 0 3 0) (some (.ready (K4PC.mk (k4Thread 0 3 0) (.ok (k4RelaySync1ArrCur stScope 0 3 0)) hs2W))) }
  have rW' : Run (k4LaunchOf p w) s1 [Choice.agent (k4Thread 0 3 0), Choice.agent (k4Thread 0 3 0)] s2 := by
    have h3v : (3 : Fin 4).val = 3 := rfl
    simpa only [s2, h2WEq, Fin.val_zero, h3v] using rW
  have hrun := run_trans r1 rW'
  let jW := s1.history.length + 1
  apply hdrf _ _ hrun
  refine ⟨iRel, jW,
    .issued (k4Thread 2 0 0) ⟨k4Thread 2 0 0, .access .store (flagAddr 0 2) sm, .store (.of .nat 11)⟩,
    .issued (k4Thread 0 3 0) ⟨k4Thread 0 3 0, .wait (.word (flagAddr 0 2)) .eq 11 wm, .noValue⟩,
    flagAddr 0 2, .store, .load, sm, wm, by omega,
    by change (s1.history ++ _)[iRel]? = _; rw [List.getElem?_append_left hiRelLt]; exact hiRel,
    by change (s1.history ++ _)[s1.history.length + 1]? = _; rw [List.getElem?_append_right (by omega)]; simp,
    by simp [Occurrence.access, Event.accesses],
    by simp [Occurrence.access, Event.accesses],
    Or.inl rfl, hnatom, ?_⟩
  -- Prove `¬ HB`: `a < s1.history.length` is closed under `DirectHB`!
  have hdirClosed : ∀ {a b : Nat}, DirectHB (k4LaunchOf p w) s2.history (flagAddr 0 2) a b →
      a < s1.history.length → b < s1.history.length := by
    intro a b hd ha
    by_contra hge
    have hbGe : s1.history.length ≤ b := by omega
    obtain ⟨x, y, hx, hy, _, hdir⟩ := hd
    have hx1 : s1.history[a]? = some x := by
      change (s1.history ++ _)[a]? = some x at hx; rwa [List.getElem?_append_left ha] at hx
    have hyCase : (b = s1.history.length ∧ y = .segment (k4Thread 0 3 0) ∅ ∅) ∨
        (b = s1.history.length + 1 ∧ y = .issued (k4Thread 0 3 0) ⟨k4Thread 0 3 0, .wait (.word (flagAddr 0 2)) .eq 11 wm, .noValue⟩) := by
      change (s1.history ++ _)[b]? = some y at hy
      rw [List.getElem?_append_right hbGe] at hy
      match hbSub : b - s1.history.length with
      | 0 => rw [hbSub] at hy; simp at hy; exact Or.inl ⟨by omega, hy.symm⟩
      | 1 => rw [hbSub] at hy; simp at hy; exact Or.inr ⟨by omega, hy.symm⟩
      | _ + 2 => rw [hbSub] at hy; simp at hy
    rcases hdir with ⟨ag, hpx, hpy⟩ | hround | ⟨ag, tr, _, hyD⟩ | ⟨ea, eb, ctr, mo, hea, heb, _, _, hsync⟩ | hcnt | hbc | hqc
    · obtain ⟨tx, htx⟩ := hs1Rank2 x (List.mem_of_getElem? hx1)
      rcases hyCase with ⟨_, rfl⟩ | ⟨_, rfl⟩ <;>
        (simp [Occurrence.program?] at hpy; subst hpy; rw [hpx] at htx; simp [k4Thread_eq_iff] at htx)
    · obtain ⟨ctr, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hyW, _⟩ := hround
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
          obtain ⟨tx2, htx2⟩ := hs1Rank2 _ (List.mem_of_getElem? hx1)
          simp only [Occurrence.program?, Option.some.injEq, k4Thread_eq_iff] at htx2
          have hrx2 : rx = 2 := Fin.ext htx2.1; have hpx0 : px = 0 := Fin.ext htx2.2.1
          subst hrx2; subst hpx0
          obtain ⟨kx, rvx, _, hemx, _, _⟩ := inv1.threadOk 2 0 tx
          have hmem : emx ∈ agentEmissions (k4Thread (2 : Fin 4).val (0 : Fin 4).val tx.val) s1.history := by
            simp only [agentEmissions, List.mem_filterMap]; exact ⟨_, List.mem_of_getElem? hx1, by simp⟩
          rw [hemx] at hmem; have hmem' := List.mem_of_mem_take hmem
          unfold k4Events at hmem'
          by_cases ht0 : tx.val = 0
          · simp only [Fin.val_two, Fin.val_zero, show (0 : Fin 4) ≠ 2 by decide, show k4IsRelay 2 0 = Bool.false by decide, ht0, ↓reduceIte] at hmem'
            simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false, or_assoc] at hmem'
            rcases hmem' with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
            all_goals try (simp [SyncCut.half, SyncCut.phaseObject, Event.releaseOf?, AccessKind.writes] at hrel'; done)
            all_goals try (simp [Event.releaseOf?, AccessKind.writes] at hrel'; exact absurd hrel'.1 (bufAddr_ne_flagAddr _ _ _ _))
            simp [Event.releaseOf?, AccessKind.writes] at hrel'; rcases hrel' with ⟨-, rfl⟩
            have htx' : tx = 0 := Fin.ext ht0; subst htx'
            rw [hact] at hpairs; exact hnpairs hpairs
          · simp only [Fin.val_two, Fin.val_zero, show (0 : Fin 4) ≠ 2 by decide, show k4IsRelay 2 0 = Bool.false by decide, ht0, ↓reduceIte] at hmem'
            simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false, or_assoc] at hmem'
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
        obtain ⟨kx, rvx, _, hemx, _, _⟩ := inv1.threadOk rx px tx
        have hmem : emx ∈ agentEmissions (k4Thread rx.val px.val tx.val) s1.history := by
          simp only [agentEmissions, List.mem_filterMap]; exact ⟨_, List.mem_of_getElem? hx1, by simp⟩
        rw [hemx] at hmem; have hmem' := List.mem_of_mem_take hmem
        unfold k4Events at hmem'
        split_ifs at hmem' <;>
          (simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false, or_assoc] at hmem';
           rcases hmem' with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
           simp [SyncCut.half, Event.bump?, SyncCut.phaseObject] at hbump)
    · obtain ⟨_, _, _, _, _, _, hxD, _⟩ := hbc; rw [hx] at hxD; cases hxD; exact inv1.histShape _ (List.mem_of_getElem? hx1)
    · obtain ⟨_, _, _, _, _, _, _, _, hxD, _⟩ := hqc; rw [hx] at hxD; cases hxD; exact inv1.histShape _ (List.mem_of_getElem? hx1)
  intro hhb
  have hclosed : ∀ {a b : Nat}, HB (k4LaunchOf p w) s2.history (flagAddr 0 2) a b →
      a < s1.history.length → b < s1.history.length := by
    intro a b h; induction h with
    | single hd => exact hdirClosed hd
    | tail _ hd ih => exact fun ha => hdirClosed hd (ih ha)
  have hlt := hclosed hhb hiRelLt
  omega

/-- **Negative Control 1 (`scope="sys"` → `scope="gpu"` in `K4AllGatherPush2D.program`):**
Mutating `"sys"` to `"gpu"` in the elaborated K4 AST passes `Program.bind` + `ScaleArgs.ofProgram` +
`Program.threadBody` + `Nested.threadLaunchWithPutBlock` and breaks `DRF` (`¬ DRF`) on the cross-node
Hop-1→Hop-2 relay handoff flag `flagAddr 0 2`. -/
theorem k4_neg_scope_gpu (w : CellWrites) (init : DistState) (hin : K4Inputs init) :
    ¬ DRF (k4LaunchOf k4SpecGpu w) init :=
  k4_neg_flag_race (stScope := "gpu") (waitScope := "gpu") (waitSem := "acquire")
    (sm := .atomic .gpu .release) (wm := .atomic .gpu .acquire) w init hin
    k4Args_ofProgram_gpu (k4Start_gpu w) (Or.inr ⟨rfl, rfl⟩) (Or.inr (Or.inl ⟨rfl, rfl, rfl⟩))
    (by simp [Mode.AtomicFor, Scope.covers, k4Thread, Agent.rankOf])
    (by simp [Mode.Pairs, Scope.covers, k4Thread, Agent.rankOf])

/-- **Negative Control 2 (`semantics="acquire"` → `semantics="volatile"` in `K4AllGatherPush2D.program`):**
Mutating `"acquire"` to `"volatile"` in the elaborated K4 AST passes `Program.bind` +
`ScaleArgs.ofProgram` + `Program.threadBody` + `Nested.threadLaunchWithPutBlock` and lowers
`T.wait_eq` to a W1 `.plain` poll, breaking `DRF` (`¬ DRF`) on the cross-node relay handoff flag. -/
theorem k4_neg_volatile_wait (w : CellWrites) (init : DistState) (hin : K4Inputs init) :
    ¬ DRF (k4LaunchOf k4SpecVolatile w) init :=
  k4_neg_flag_race (stScope := "sys") (waitScope := "sys") (waitSem := "volatile")
    (sm := .atomic .sys .release) (wm := .plain) w init hin
    k4Args_ofProgram_volatile (k4Start_volatile w) (Or.inl ⟨rfl, rfl⟩) (Or.inr (Or.inr ⟨rfl, rfl, rfl⟩))
    (by simp [Mode.AtomicFor]) (by simp [Mode.Pairs])


/-! ### Raw Shared-Frontend Launch Simulation (`k4RawLaunchOf` ↔ `k4LaunchOf`) and Direct Corollaries -/

private def K4SimCursor (a : Agent) :
    Option (Dist.Cursor K4PC) → Option (Dist.Cursor (Except String Cursor)) → Prop
  | none, none => True
  | some (.ready pcW), some (.ready pcR) => pcW.owner = a ∧ pcW.pc = pcR
  | some (.waiting h tl kfW), some (.waiting h' tl' kfR) =>
      h = h' ∧ tl = [] ∧ tl' = [] ∧ h.actor = a ∧
      ∀ vs, (kfW vs).owner = a ∧ (kfW vs).pc = kfR vs
  | _, _ => False

private def K4Sim (sW : Config K4PC) (sR : Config (Except String Cursor)) : Prop :=
  sW.toMachine = sR.toMachine ∧ ∀ a, K4SimCursor a (sW.pc a) (sR.pc a)

private theorem k4SendLoadResult_scoped (stScope : String) (r pid t : Fin 4) (j : Fin 4) :
    ∀ vs q, PutCut.loadResult (fun v => k4SendPutCur stScope r.val pid.val t.val (2 * j.val + 1) v) vs = .ok q →
      Expr.Scoped (k4Thread r.val pid.val t.val) q.names := by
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
          simp only [hts, Except.ok.injEq] at hq; subst hq
          dsimp only [k4SendPutCur]
          apply k4PutBind_scoped (k4SendBaseNames_scoped r.val pid.val t.val)
          intro reg hreg
          have hsc : sc = .region reg := Option.some.inj hreg
          subst hsc; rcases c with ⟨d, x⟩; cases d <;> simp [PutCut.toScalar] at hts

private theorem k4RelayLoadResult_scoped (stScope : String) (r pid t : Fin 4) (j : Fin 4) :
    ∀ vs q, PutCut.loadResult (fun v => k4RelayPutCur stScope r.val pid.val t.val (2 * j.val + 1) v) vs = .ok q →
      Expr.Scoped (k4Thread r.val pid.val t.val) q.names := by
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
          simp only [hts, Except.ok.injEq] at hq; subst hq
          dsimp only [k4RelayPutCur]
          apply k4PutBind_scoped (k4RelayPhase2Names_scoped r.val pid.val t.val)
          intro reg hreg
          have hsc : sc = .region reg := Option.some.inj hreg
          subst hsc; rcases c with ⟨d, x⟩; cases d <;> simp [PutCut.toScalar] at hts

private theorem k4Env_fire_iff {p : Program} {w : CellWrites} {m : Machine} {em : Emission} {m' pend' v} :
    Fire (k4LaunchOf p w) m em m' pend' v ↔ Fire (k4RawLaunchOf p w) m em m' pend' v := by
  constructor <;> intro h <;> cases h with
  | load => exact Fire.load _ _ _
  | store => exact Fire.store _ _ _ _
  | update a q r w' => exact Fire.update a q r w'
  | bump a b old hr => exact Fire.bump a b old hr
  | discardAdd a q n mo old hr => exact Fire.discardAdd a q n mo old hr
  | wait a c cmp n mo old hr hh => exact Fire.wait a c cmp n mo old hr hh
  | fence a sc => exact Fire.fence a sc
  | initiate a tr hacc => exact Fire.initiate a tr hacc

private theorem k4Env_fireGroup_iff {p : Program} {w : CellWrites} {a : Agent} {m fin : Machine} {xs vals} :
    FireGroup (k4LaunchOf p w) a m xs fin vals ↔ FireGroup (k4RawLaunchOf p w) a m xs fin vals := by
  constructor <;> intro h <;> induction h with
  | nil => exact FireGroup.nil _
  | cons hacc hnf hpf hf _ ih => exact FireGroup.cons hacc hnf hpf (by simpa [k4Env_fire_iff] using hf) ih

private theorem k4Env_blockedGroup_iff {p : Program} {w : CellWrites} {a : Agent} {m : Machine} {xs} :
    BlockedGroup (k4LaunchOf p w) a m xs ↔ BlockedGroup (k4RawLaunchOf p w) a m xs := by
  constructor
  · rintro ⟨pre, em, post, mid, vals, hsplit, hfg, hacc, hnf, hblk⟩
    exact ⟨pre, em, post, mid, vals, hsplit, (k4Env_fireGroup_iff).mp hfg, hacc, hnf, hblk⟩
  · rintro ⟨pre, em, post, mid, vals, hsplit, hfg, hacc, hnf, hblk⟩
    exact ⟨pre, em, post, mid, vals, hsplit, (k4Env_fireGroup_iff).mpr hfg, hacc, hnf, hblk⟩

private theorem k4Env_hb_iff {p : Program} {w : CellWrites} {h : History} {q : Addr} {i j : Nat} :
    HB (k4LaunchOf p w) h q i j ↔ HB (k4RawLaunchOf p w) h q i j :=
  Iff.rfl

private theorem k4Env_dataRace_iff {p : Program} {w : CellWrites} {h : History} :
    DataRace (k4LaunchOf p w) h ↔ DataRace (k4RawLaunchOf p w) h :=
  Iff.rfl

private theorem k4Sim_initial {p : Program} {stScope waitScope waitSem : String}
    (w : CellWrites) (init : DistState)
    (hargs : ∀ r pid t : Fin 4, k4ArgsOf? p r.val pid.val t.val = .ok (k4Args r.val pid.val t.val))
    (hstart : ∀ r pid t : Fin 4, (k4RawLaunchOf p w).start (k4Thread r.val pid.val t.val) =
      some (.ok (k4InitCur stScope waitScope waitSem r.val pid.val t.val))) :
    K4Sim ((k4LaunchOf p w).initial init) ((k4RawLaunchOf p w).initial init) := by
  refine ⟨rfl, fun a => ?_⟩
  by_cases hex : ∃ r pid t : Fin 4, a = k4Thread r.val pid.val t.val
  · obtain ⟨r, pid, t, rfl⟩ := hex
    simp only [Launch.initial, k4LaunchOf_start_eq hstart r pid t, hstart r pid t, K4SimCursor]
    exact ⟨rfl, rfl⟩
  · push Not at hex
    simp [Launch.initial, k4LaunchOf_start_none hargs w hex, k4RawLaunchOf_start_none hargs w hex, K4SimCursor]

private theorem k4Sim_complete_iff {sW : Config K4PC} {sR : Config (Except String Cursor)}
    (hsim : K4Sim sW sR) : Complete sW ↔ Complete sR := by
  have hpc : (∀ a, sW.pc a = none) ↔ (∀ a, sR.pc a = none) := by
    constructor <;> intro h a
    · have ha := hsim.2 a; rw [h a] at ha; cases hr : sR.pc a with
      | none => rfl
      | some c => rw [hr] at ha; simp [K4SimCursor] at ha
    · have ha := hsim.2 a; rw [h a] at ha; cases hw : sW.pc a with
      | none => rfl
      | some c => rw [hw] at ha; simp [K4SimCursor] at ha
  have hpend : sW.pending = sR.pending := congrArg Machine.pending hsim.1
  simp [Complete, hpc, hpend]

private theorem k4StateInv_next_preserved {p : Program} {stScope waitScope waitSem : String}
    {sm wm : Dist.Mode} {w : CellWrites} {init : DistState} {sW : Config K4PC}
    (hargs : ∀ r pid t : Fin 4, k4ArgsOf? p r.val pid.val t.val = .ok (k4Args r.val pid.val t.val))
    (hmem : (stScope = "sys" ∧ sm = .atomic .sys .release) ∨ (stScope = "gpu" ∧ sm = .atomic .gpu .release))
    (hwait : (waitScope = "sys" ∧ waitSem = "acquire" ∧ wm = .atomic .sys .acquire) ∨
             (waitScope = "gpu" ∧ waitSem = "acquire" ∧ wm = .atomic .gpu .acquire) ∨
             (waitScope = "sys" ∧ waitSem = "volatile" ∧ wm = .plain))
    (inv : K4StateInv stScope waitScope waitSem sm wm init sW)
    {a : Agent} {pcW : K4PC} (hpc : sW.pc a = some (.ready pcW))
    {σ σ' : DistState} (hrun : (((k4RawLaunchOf p w).program a).segment pcW.pc).run σ = some σ') :
    pcW.owner = a ∧
    match ((k4RawLaunchOf p w).program a).next pcW.pc σ with
    | .finish => True
    | .emitGroup h t k => t = [] ∧ h.actor = a ∧ ∀ vs q, k vs = .ok q → Expr.Scoped a q.names := by
  obtain ⟨r, pid, t, rfl⟩ : ∃ r pid t : Fin 4, a = k4Thread r.val pid.val t.val := by
    by_contra h'; push Not at h'; rw [inv.nonThreadNone a h'] at hpc; cases hpc
  have hprog := k4RawLaunch_program_of p hargs w r pid t
  rw [hprog] at hrun ⊢
  obtain ⟨k, rv, _, _, hcur, _⟩ := inv.threadOk r pid t
  have hconst : ∀ {cur nextC : Cursor} {em : Emission},
      pcW.owner = k4Thread r.val pid.val t.val → pcW.pc = .ok cur →
      (Nested.programWithPutBlock (k4Args r.val pid.val t.val).worker k4SigRegion).next (.ok cur) σ =
        .emitGroup em [] (fun _ => .ok nextC) →
      em.actor = k4Thread r.val pid.val t.val →
      Expr.Scoped (k4Thread r.val pid.val t.val) nextC.names →
      pcW.owner = k4Thread r.val pid.val t.val ∧
      match (Nested.programWithPutBlock (k4Args r.val pid.val t.val).worker k4SigRegion).next pcW.pc σ with
      | .finish => True
      | .emitGroup h tl kf => tl = [] ∧ h.actor = k4Thread r.val pid.val t.val ∧
          ∀ vs q, kf vs = .ok q → Expr.Scoped (k4Thread r.val pid.val t.val) q.names := by
    intro cur nextC em ho hp' hnx hact hsc
    rw [hp', hnx]; exact ⟨ho, rfl, hact, fun _ q hq => by cases hq; exact hsc⟩
  have hfin : ∀ {cur : Cursor},
      pcW.owner = k4Thread r.val pid.val t.val → pcW.pc = .ok cur →
      (Nested.programWithPutBlock (k4Args r.val pid.val t.val).worker k4SigRegion).next (.ok cur) σ = .finish →
      pcW.owner = k4Thread r.val pid.val t.val ∧
      match (Nested.programWithPutBlock (k4Args r.val pid.val t.val).worker k4SigRegion).next pcW.pc σ with
      | .finish => True
      | .emitGroup h tl kf => tl = [] ∧ h.actor = k4Thread r.val pid.val t.val ∧
          ∀ vs q, kf vs = .ok q → Expr.Scoped (k4Thread r.val pid.val t.val) q.names := by
    intro cur ho hp' hnx; rw [hp', hnx]; exact ⟨ho, trivial⟩
  have herr : ∀ (e : String), pcW.pc = .error e → False := by
    intro e he; rw [he] at hrun; simp [Nested.programWithPutBlock, Nested.programWith] at hrun
  unfold K4ThreadCursor at hcur
  have hk : k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4 ∨ k = 5 ∨ k = 6 ∨ k = 7 ∨ k = 8 ∨ k = 9 ∨ k = 10 ∨ k = 11 ∨ k = 12 ∨ k = 13 ∨ k = 14 ∨ 15 ≤ k := by omega
  by_cases hpr : pid = r
  · subst pid
    by_cases htr : t = r
    · subst t
      simp only [↓reduceIte] at hcur
      rcases hk with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
      · rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [hpc] at hc; cases hc)
        exact hconst rfl rfl (k4_stage_init_waiter_self stScope waitScope waitSem r σ).2.2.2 rfl (k4Scoped_cons_int (k4ActiveNames_scoped r.val r.val r.val))
      · rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [hpc] at hc; cases hc)
        exact hconst rfl rfl (k4_stage_wait_sync_wait r r r σ).2.2.2 rfl (k4Scoped_cons_int (k4Scoped_cons_int (k4ActiveNames_scoped r.val r.val r.val)))
      · rcases hcur with ⟨_, hc⟩ | hc <;> (rw [hpc] at hc; cases hc)
        exact hfin rfl rfl (k4_stage_wait_done r r r σ).2.2.2
      all_goals try exact False.elim hcur
      · rcases Nat.exists_eq_add_of_le' hge with ⟨m, rfl⟩; exact False.elim hcur
    · simp only [↓reduceIte, htr] at hcur
      rcases hk with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
      · rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [hpc] at hc; cases hc)
        exact hconst rfl rfl (k4_stage_init_waiter_active stScope waitScope waitSem wm hwait r t htr σ).2.2.2 rfl (k4ActiveNames_scoped r.val r.val t.val)
      · rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [hpc] at hc; cases hc)
        exact hconst rfl rfl (k4_stage_wait_sync_arr r r t σ).2.2.2 rfl (k4Scoped_cons_int (k4ActiveNames_scoped r.val r.val t.val))
      · rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [hpc] at hc; cases hc)
        exact hconst rfl rfl (k4_stage_wait_sync_wait r r t σ).2.2.2 rfl (k4Scoped_cons_int (k4Scoped_cons_int (k4ActiveNames_scoped r.val r.val t.val)))
      · rcases hcur with ⟨_, hc⟩ | hc <;> (rw [hpc] at hc; cases hc)
        exact hfin rfl rfl (k4_stage_wait_done r r t σ).2.2.2
      all_goals try exact False.elim hcur
      · rcases Nat.exists_eq_add_of_le' hge with ⟨m, rfl⟩; exact False.elim hcur
  · by_cases hrel : k4IsRelay r.val pid.val = Bool.false
    · simp only [hpr, hrel, ↓reduceIte] at hcur
      have hloadCase : ∀ (j : Fin 4) {cur : Cursor},
          pcW.owner = k4Thread r.val pid.val t.val → pcW.pc = .ok cur →
          (Nested.programWithPutBlock (k4Args r.val pid.val t.val).worker k4SigRegion).next (.ok cur) σ =
            .emitGroup ⟨k4Thread r.val pid.val t.val,
              .access .load (bufAddr r.val (r.val * 16 + (4 * t.val + j.val))) .plain, .noValue⟩ []
              (PutCut.loadResult fun v => k4SendPutCur stScope r.val pid.val t.val (2 * j.val + 1) v) →
          pcW.owner = k4Thread r.val pid.val t.val ∧
          match (Nested.programWithPutBlock (k4Args r.val pid.val t.val).worker k4SigRegion).next pcW.pc σ with
          | .finish => True
          | .emitGroup h tl kf => tl = [] ∧ h.actor = k4Thread r.val pid.val t.val ∧
              ∀ vs q, kf vs = .ok q → Expr.Scoped (k4Thread r.val pid.val t.val) q.names := by
        intro j cur ho hp' hnx; rw [hp', hnx]; exact ⟨ho, rfl, rfl, k4SendLoadResult_scoped stScope r pid t j⟩
      have hstoreCase : ∀ (j : Fin 4) (v : Expr.Scalar)
          (hv : PutCut.toScalar (init.cell (bufAddr r.val (r.val * 16 + (4 * t.val + j.val)))) = some v),
          pcW.owner = k4Thread r.val pid.val t.val →
          pcW.pc = .ok (k4SendPutCur stScope r.val pid.val t.val (2 * j.val + 1) (some v)) →
          pcW.owner = k4Thread r.val pid.val t.val ∧
          match (Nested.programWithPutBlock (k4Args r.val pid.val t.val).worker k4SigRegion).next pcW.pc σ with
          | .finish => True
          | .emitGroup h tl kf => tl = [] ∧ h.actor = k4Thread r.val pid.val t.val ∧
              ∀ vs q, kf vs = .ok q → Expr.Scoped (k4Thread r.val pid.val t.val) q.names := by
        intro j v hv ho hp'
        have hst := (k4_stage_send_put_store stScope r pid t hpr hrel j v _ (PutCut.ofScalar_toScalar hv) σ).2.2.2
        apply hconst ho hp' hst rfl
        split_ifs
        · exact k4PutBind_scoped (k4SendBaseNames_scoped r.val pid.val t.val) (2 * j.val + 2) none (fun _ h => by cases h)
        · exact k4SendBaseNames_scoped r.val pid.val t.val
      rcases hk with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
      · rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [hpc] at hc; cases hc)
        exact hloadCase 0 rfl rfl (by simpa [Nat.add_zero] using (k4_stage_init_sender stScope waitScope waitSem r pid t hpr hrel σ).2.2.2)
      · rcases hcur with ⟨v, hv, ⟨_, hc⟩ | ⟨_, hc, _⟩⟩ | ⟨_, e, _, hc⟩ <;> (rw [hpc] at hc; cases hc)
        · exact hstoreCase 0 v hv rfl rfl
        · exact False.elim (herr e rfl)
      · rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [hpc] at hc; cases hc)
        exact hloadCase 1 rfl rfl (k4_stage_send_put_load stScope r pid t hpr hrel 1 σ).2.2.2
      · rcases hcur with ⟨v, hv, ⟨_, hc⟩ | ⟨_, hc, _⟩⟩ | ⟨_, e, _, hc⟩ <;> (rw [hpc] at hc; cases hc)
        · exact hstoreCase 1 v hv rfl rfl
        · exact False.elim (herr e rfl)
      · rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [hpc] at hc; cases hc)
        exact hloadCase 2 rfl rfl (k4_stage_send_put_load stScope r pid t hpr hrel 2 σ).2.2.2
      · rcases hcur with ⟨v, hv, ⟨_, hc⟩ | ⟨_, hc, _⟩⟩ | ⟨_, e, _, hc⟩ <;> (rw [hpc] at hc; cases hc)
        · exact hstoreCase 2 v hv rfl rfl
        · exact False.elim (herr e rfl)
      · rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [hpc] at hc; cases hc)
        exact hloadCase 3 rfl rfl (k4_stage_send_put_load stScope r pid t hpr hrel 3 σ).2.2.2
      · rcases hcur with ⟨v, hv, ⟨_, hc⟩ | ⟨_, hc, _⟩⟩ | ⟨_, e, _, hc⟩ <;> (rw [hpc] at hc; cases hc)
        · exact hstoreCase 3 v hv rfl rfl
        · exact False.elim (herr e rfl)
      · rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [hpc] at hc; cases hc)
        exact hconst rfl rfl (k4_stage_send_sync_arr stScope r pid t σ).2.2.2 rfl (k4Scoped_cons_int (k4SendBaseNames_scoped r.val pid.val t.val))
      · rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [hpc] at hc; cases hc)
        exact hconst rfl rfl (k4_stage_send_sync_wait stScope r pid t σ).2.2.2 rfl (k4Scoped_cons_int (k4Scoped_cons_int (k4SendBaseNames_scoped r.val pid.val t.val)))
      · by_cases ht0 : t.val = 0
        · have htEq : t = 0 := Fin.ext ht0; subst htEq
          simp only [Fin.val_zero] at hpc; simp only [Fin.val_zero, ↓reduceIte] at hcur
          rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [hpc] at hc; cases hc)
          exact hconst rfl rfl (k4_stage_send_after_sync_t0 stScope sm hmem r pid hpr hrel σ).2.2.2 rfl (k4Scoped_cons_int (k4Scoped_cons_int (k4SendBaseNames_scoped r.val pid.val 0)))
        · simp only [ht0, ↓reduceIte] at hcur
          rcases hcur with ⟨_, hc⟩ | hc <;> (rw [hpc] at hc; cases hc)
          exact hfin rfl rfl (k4_stage_send_after_sync_tnz stScope r pid t ht0 σ).2.2.2
      · by_cases ht0 : t.val = 0
        · have htEq : t = 0 := Fin.ext ht0; subst htEq
          simp only [Fin.val_zero] at hpc; simp only [Fin.val_zero, ↓reduceIte] at hcur
          rcases hcur with ⟨_, hc⟩ | hc <;> (rw [hpc] at hc; cases hc)
          exact hfin rfl rfl (k4_stage_send_done r pid 0 σ).2.2.2
        · simp only [ht0, ↓reduceIte] at hcur
      all_goals try exact False.elim hcur
      · rcases Nat.exists_eq_add_of_le' hge with ⟨m, rfl⟩; exact False.elim hcur
    · have hrelT : k4IsRelay r.val pid.val = Bool.true := Bool.eq_true_of_not_eq_false hrel
      have hloadCase : ∀ (j : Fin 4) {cur : Cursor},
          pcW.owner = k4Thread r.val pid.val t.val → pcW.pc = .ok cur →
          (Nested.programWithPutBlock (k4Args r.val pid.val t.val).worker k4SigRegion).next (.ok cur) σ =
            .emitGroup ⟨k4Thread r.val pid.val t.val,
              .access .load (bufAddr r.val (k4Seg r.val pid.val * 16 + (4 * t.val + j.val))) .plain, .noValue⟩ []
              (PutCut.loadResult fun v => k4RelayPutCur stScope r.val pid.val t.val (2 * j.val + 1) v) →
          pcW.owner = k4Thread r.val pid.val t.val ∧
          match (Nested.programWithPutBlock (k4Args r.val pid.val t.val).worker k4SigRegion).next pcW.pc σ with
          | .finish => True
          | .emitGroup h tl kf => tl = [] ∧ h.actor = k4Thread r.val pid.val t.val ∧
              ∀ vs q, kf vs = .ok q → Expr.Scoped (k4Thread r.val pid.val t.val) q.names := by
        intro j cur ho hp' hnx; rw [hp', hnx]; exact ⟨ho, rfl, rfl, k4RelayLoadResult_scoped stScope r pid t j⟩
      have hstoreCase : ∀ (j : Fin 4) (v : Expr.Scalar) (hv : PutCut.toScalar (rv j) = some v),
          pcW.owner = k4Thread r.val pid.val t.val →
          pcW.pc = .ok (k4RelayPutCur stScope r.val pid.val t.val (2 * j.val + 1) (some v)) →
          pcW.owner = k4Thread r.val pid.val t.val ∧
          match (Nested.programWithPutBlock (k4Args r.val pid.val t.val).worker k4SigRegion).next pcW.pc σ with
          | .finish => True
          | .emitGroup h tl kf => tl = [] ∧ h.actor = k4Thread r.val pid.val t.val ∧
              ∀ vs q, kf vs = .ok q → Expr.Scoped (k4Thread r.val pid.val t.val) q.names := by
        intro j v hv ho hp'
        have hst := (k4_stage_relay_put_store stScope r pid t hrelT j v _ (PutCut.ofScalar_toScalar hv) σ).2.2.2
        apply hconst ho hp' hst rfl
        split_ifs
        · exact k4PutBind_scoped (k4RelayPhase2Names_scoped r.val pid.val t.val) (2 * j.val + 2) none (fun _ h => by cases h)
        · exact k4RelayPhase2Names_scoped r.val pid.val t.val
      by_cases ht0 : t.val = 0
      · have htEq : t = 0 := Fin.ext ht0; subst htEq
        simp only [Fin.val_zero] at hpc hrun hconst hfin hloadCase hstoreCase ⊢
        simp only [hpr, hrel, Fin.val_zero, ↓reduceIte] at hcur
        rcases hk with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
        · rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [hpc] at hc; cases hc)
          exact hconst rfl rfl (k4_stage_init_relay_t0 stScope waitScope waitSem wm hwait r pid hrelT σ).2.2.2 rfl (k4ElseNames_scoped r.val pid.val 0)
        · rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [hpc] at hc; cases hc)
          exact hconst rfl rfl (k4_stage_relay_sync1_arr stScope r pid 0 σ).2.2.2 rfl (k4RelayPhase1Names_scoped r.val pid.val 0)
        · rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [hpc] at hc; cases hc)
          exact hconst rfl rfl (k4_stage_relay_sync1_wait stScope r pid 0 σ).2.2.2 rfl (k4RelayPhase2Names_scoped r.val pid.val 0)
        · rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [hpc] at hc; cases hc)
          exact hloadCase 0 rfl rfl (by simpa [Nat.add_zero] using (k4_stage_relay_after_sync1 stScope r pid 0 hrelT σ).2.2.2)
        · rcases hcur with ⟨v, hv, ⟨_, hc⟩ | ⟨_, hc, _⟩⟩ | ⟨_, e, _, hc⟩ <;> (rw [hpc] at hc; cases hc)
          · exact hstoreCase 0 v hv rfl rfl
          · exact False.elim (herr e rfl)
        · rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [hpc] at hc; cases hc)
          exact hloadCase 1 rfl rfl (k4_stage_relay_put_load stScope r pid 0 hrelT 1 σ).2.2.2
        · rcases hcur with ⟨v, hv, ⟨_, hc⟩ | ⟨_, hc, _⟩⟩ | ⟨_, e, _, hc⟩ <;> (rw [hpc] at hc; cases hc)
          · exact hstoreCase 1 v hv rfl rfl
          · exact False.elim (herr e rfl)
        · rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [hpc] at hc; cases hc)
          exact hloadCase 2 rfl rfl (k4_stage_relay_put_load stScope r pid 0 hrelT 2 σ).2.2.2
        · rcases hcur with ⟨v, hv, ⟨_, hc⟩ | ⟨_, hc, _⟩⟩ | ⟨_, e, _, hc⟩ <;> (rw [hpc] at hc; cases hc)
          · exact hstoreCase 2 v hv rfl rfl
          · exact False.elim (herr e rfl)
        · rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [hpc] at hc; cases hc)
          exact hloadCase 3 rfl rfl (k4_stage_relay_put_load stScope r pid 0 hrelT 3 σ).2.2.2
        · rcases hcur with ⟨v, hv, ⟨_, hc⟩ | ⟨_, hc, _⟩⟩ | ⟨_, e, _, hc⟩ <;> (rw [hpc] at hc; cases hc)
          · exact hstoreCase 3 v hv rfl rfl
          · exact False.elim (herr e rfl)
        · rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [hpc] at hc; cases hc)
          exact hconst rfl rfl (k4_stage_relay_sync2_arr stScope r pid 0 σ).2.2.2 rfl (k4RelayPhase3Names_scoped r.val pid.val 0)
        · rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [hpc] at hc; cases hc)
          exact hconst rfl rfl (k4_stage_relay_sync2_wait stScope r pid 0 σ).2.2.2 rfl (k4RelayPhase4Names_scoped r.val pid.val 0)
        · rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [hpc] at hc; cases hc)
          exact hconst rfl rfl (k4_stage_relay_after_sync2_t0 stScope sm hmem r pid hrelT σ).2.2.2 rfl (k4RelayPhase4Names_scoped r.val pid.val 0)
        · rcases hcur with ⟨_, hc⟩ | hc <;> (rw [hpc] at hc; cases hc)
          exact hfin rfl rfl (k4_stage_relay_done r pid 0 σ).2.2.2
        · rcases Nat.exists_eq_add_of_le' hge with ⟨m, rfl⟩; exact False.elim hcur
      · simp only [hpr, hrel, ht0, ↓reduceIte] at hcur
        rcases hk with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
        · rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [hpc] at hc; cases hc)
          exact hconst rfl rfl (k4_stage_init_relay_tnz stScope waitScope waitSem r pid t hrelT ht0 σ).2.2.2 rfl (k4RelayPhase1Names_scoped r.val pid.val t.val)
        · rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [hpc] at hc; cases hc)
          exact hconst rfl rfl (k4_stage_relay_sync1_wait stScope r pid t σ).2.2.2 rfl (k4RelayPhase2Names_scoped r.val pid.val t.val)
        · rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [hpc] at hc; cases hc)
          exact hloadCase 0 rfl rfl (by simpa [Nat.add_zero] using (k4_stage_relay_after_sync1 stScope r pid t hrelT σ).2.2.2)
        · rcases hcur with ⟨v, hv, ⟨_, hc⟩ | ⟨_, hc, _⟩⟩ | ⟨_, e, _, hc⟩ <;> (rw [hpc] at hc; cases hc)
          · exact hstoreCase 0 v hv rfl rfl
          · exact False.elim (herr e rfl)
        · rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [hpc] at hc; cases hc)
          exact hloadCase 1 rfl rfl (k4_stage_relay_put_load stScope r pid t hrelT 1 σ).2.2.2
        · rcases hcur with ⟨v, hv, ⟨_, hc⟩ | ⟨_, hc, _⟩⟩ | ⟨_, e, _, hc⟩ <;> (rw [hpc] at hc; cases hc)
          · exact hstoreCase 1 v hv rfl rfl
          · exact False.elim (herr e rfl)
        · rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [hpc] at hc; cases hc)
          exact hloadCase 2 rfl rfl (k4_stage_relay_put_load stScope r pid t hrelT 2 σ).2.2.2
        · rcases hcur with ⟨v, hv, ⟨_, hc⟩ | ⟨_, hc, _⟩⟩ | ⟨_, e, _, hc⟩ <;> (rw [hpc] at hc; cases hc)
          · exact hstoreCase 2 v hv rfl rfl
          · exact False.elim (herr e rfl)
        · rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [hpc] at hc; cases hc)
          exact hloadCase 3 rfl rfl (k4_stage_relay_put_load stScope r pid t hrelT 3 σ).2.2.2
        · rcases hcur with ⟨v, hv, ⟨_, hc⟩ | ⟨_, hc, _⟩⟩ | ⟨_, e, _, hc⟩ <;> (rw [hpc] at hc; cases hc)
          · exact hstoreCase 3 v hv rfl rfl
          · exact False.elim (herr e rfl)
        · rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [hpc] at hc; cases hc)
          exact hconst rfl rfl (k4_stage_relay_sync2_arr stScope r pid t σ).2.2.2 rfl (k4RelayPhase3Names_scoped r.val pid.val t.val)
        · rcases hcur with ⟨_, hc⟩ | ⟨_, hc, _⟩ <;> (rw [hpc] at hc; cases hc)
          exact hconst rfl rfl (k4_stage_relay_sync2_wait stScope r pid t σ).2.2.2 rfl (k4RelayPhase4Names_scoped r.val pid.val t.val)
        · rcases hcur with ⟨_, hc⟩ | hc <;> (rw [hpc] at hc; cases hc)
          exact hfin rfl rfl (k4_stage_relay_after_sync2_tnz stScope r pid t ht0 σ).2.2.2
        all_goals try exact False.elim hcur
        · rcases Nat.exists_eq_add_of_le' hge with ⟨m, rfl⟩; exact False.elim hcur

private theorem k4Sim_step_raw_to_wrap {p : Program} {stScope waitScope waitSem : String}
    {sm wm : Dist.Mode} {w : CellWrites} {init : DistState}
    {sW : Config K4PC} {sR tR : Config (Except String Cursor)} {ch : Choice}
    (hargs : ∀ r pid t : Fin 4, k4ArgsOf? p r.val pid.val t.val = .ok (k4Args r.val pid.val t.val))
    (hmem : (stScope = "sys" ∧ sm = .atomic .sys .release) ∨ (stScope = "gpu" ∧ sm = .atomic .gpu .release))
    (hwait : (waitScope = "sys" ∧ waitSem = "acquire" ∧ wm = .atomic .sys .acquire) ∨
             (waitScope = "gpu" ∧ waitSem = "acquire" ∧ wm = .atomic .gpu .acquire) ∨
             (waitScope = "sys" ∧ waitSem = "volatile" ∧ wm = .plain))
    (inv : K4StateInv stScope waitScope waitSem sm wm init sW)
    (hsim : K4Sim sW sR)
    (hst : step (k4RawLaunchOf p w) sR ch tR) :
    ∃ tW, step (k4LaunchOf p w) sW ch tW ∧ K4Sim tW tR := by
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
        have hsegEq : ((k4LaunchOf p w).program a).segment pcW = seg := by
          simp only [k4LaunchOf, k4ScopeProg, ho, ↓reduceIte, hpcEq, segDef]
        have hranW : (((k4RawLaunchOf p w).program a).segment pcW.pc).run sW.mem = some mem := by
          rw [hpcEq, hmemEq, ← segDef]; exact ran
        obtain ⟨_, hpres⟩ := k4StateInv_next_preserved hargs hmem hwait inv hpcW hranW
        refine ⟨_, step.segment hpcW hsegEq.symm agentEq (by rw [hsim.1]; exact noIF) (by rw [hmemEq]; exact ran), ?_, ?_⟩
        · dsimp only [Config.toMachine]; rw [hsim.1]
        · intro b
          by_cases hb : b = a
          · subst hb
            simp only [Function.update_self, k4LaunchOf, k4ScopeProg, ho, ↓reduceIte, hpcEq, hmemEq]
            cases hnx : ((k4RawLaunchOf p w).program b).next pcR sR.mem with
            | finish => simp [Next.cursor, K4SimCursor]
            | emitGroup h tl kf =>
              rw [hpcEq, hmemEq, hnx] at hpres
              rcases hpres with ⟨rfl, hact, hsc⟩
              simp only [hact, and_self, ↓reduceIte, Next.cursor, K4SimCursor, true_and]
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
        have fgW : FireGroup (k4LaunchOf p w) a sW.toMachine (hW :: []) fin vals := by
          rw [hsim.1]; exact (k4Env_fireGroup_iff).mpr fg
        refine ⟨_, step.fire hpcW owned fgW, rfl, fun b => ?_⟩
        by_cases hb : b = a
        · subst hb; simp only [Function.update_self, K4SimCursor]; exact hkf vals
        · simp only [Function.update_of_ne hb]; exact hsim.2 b
  | @deliver pre post o b old out =>
    rw [← congrArg Machine.pending hsim.1, inv.noPending] at out
    cases pre <;> simp at out

private theorem k4Sim_step_wrap_to_raw {p : Program} {stScope waitScope waitSem : String}
    {sm wm : Dist.Mode} {w : CellWrites} {init : DistState}
    {sW tW : Config K4PC} {sR : Config (Except String Cursor)} {ch : Choice}
    (hargs : ∀ r pid t : Fin 4, k4ArgsOf? p r.val pid.val t.val = .ok (k4Args r.val pid.val t.val))
    (hmem : (stScope = "sys" ∧ sm = .atomic .sys .release) ∨ (stScope = "gpu" ∧ sm = .atomic .gpu .release))
    (hwait : (waitScope = "sys" ∧ waitSem = "acquire" ∧ wm = .atomic .sys .acquire) ∨
             (waitScope = "gpu" ∧ waitSem = "acquire" ∧ wm = .atomic .gpu .acquire) ∨
             (waitScope = "sys" ∧ waitSem = "volatile" ∧ wm = .plain))
    (inv : K4StateInv stScope waitScope waitSem sm wm init sW)
    (hsim : K4Sim sW sR)
    (hst : step (k4LaunchOf p w) sW ch tW) :
    ∃ tR, step (k4RawLaunchOf p w) sR ch tR ∧ K4Sim tW tR := by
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
        have hsegEq : ((k4RawLaunchOf p w).program a).segment pcR = seg := by
          rw [segDef]; simp only [k4LaunchOf, k4ScopeProg, ho, ↓reduceIte, hpcEq]
        have hranW : (((k4RawLaunchOf p w).program a).segment pcW.pc).run sW.mem = some mem := by
          rw [hpcEq, hsegEq]; exact ran
        obtain ⟨_, hpres⟩ := k4StateInv_next_preserved hargs hmem hwait inv atPC hranW
        refine ⟨_, step.segment hpcR hsegEq.symm agentEq (by rw [← hsim.1]; exact noIF) (by rw [← hmemEq]; exact ran), ?_, ?_⟩
        · dsimp only [Config.toMachine]; rw [hsim.1]
        · intro b
          by_cases hb : b = a
          · subst hb
            simp only [Function.update_self, k4LaunchOf, k4ScopeProg, ho, ↓reduceIte, hpcEq, hmemEq]
            cases hnx : ((k4RawLaunchOf p w).program b).next pcR sR.mem with
            | finish => simp [Next.cursor, K4SimCursor]
            | emitGroup h tl kf =>
              rw [hpcEq, hmemEq, hnx] at hpres
              rcases hpres with ⟨rfl, hact, hsc⟩
              simp only [hact, and_self, ↓reduceIte, Next.cursor, K4SimCursor, true_and]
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
        have fgR : FireGroup (k4RawLaunchOf p w) a sR.toMachine (h :: []) fin vals := by
          rw [← hsim.1]; exact (k4Env_fireGroup_iff).mp fg
        refine ⟨_, step.fire hpcR owned fgR, rfl, fun b => ?_⟩
        by_cases hb : b = a
        · subst hb; simp only [Function.update_self, K4SimCursor]; exact hkf vals
        · simp only [Function.update_of_ne hb]; exact hsim.2 b
  | @deliver pre post o b old out =>
    rw [inv.noPending] at out; cases pre <;> simp at out

/-- **Forward Simulation (`k4RawLaunchOf` → `k4LaunchOf`):** Every execution of the raw
shared-frontend launch (`Nested.threadLaunchWithPutBlock`) simulates step-for-step to an execution
of `k4LaunchOf` with identical `mem`, `history`, `pending`, cursor structure, and `Complete`/`Fault`
correspondence. -/
theorem k4Raw_sim_wrap {p : Program} {stScope waitScope waitSem : String} {sm wm : Dist.Mode}
    {w : CellWrites} {init : DistState} {cs : Schedule} {sR : Config (Except String Cursor)}
    (hargs : ∀ r pid t : Fin 4, k4ArgsOf? p r.val pid.val t.val = .ok (k4Args r.val pid.val t.val))
    (hstart : ∀ r pid t : Fin 4, (k4RawLaunchOf p w).start (k4Thread r.val pid.val t.val) =
      some (.ok (k4InitCur stScope waitScope waitSem r.val pid.val t.val)))
    (hmem : (stScope = "sys" ∧ sm = .atomic .sys .release) ∨ (stScope = "gpu" ∧ sm = .atomic .gpu .release))
    (hwait : (waitScope = "sys" ∧ waitSem = "acquire" ∧ wm = .atomic .sys .acquire) ∨
             (waitScope = "gpu" ∧ waitSem = "acquire" ∧ wm = .atomic .gpu .acquire) ∨
             (waitScope = "sys" ∧ waitSem = "volatile" ∧ wm = .plain))
    (runR : Run (k4RawLaunchOf p w) ((k4RawLaunchOf p w).initial init) cs sR) :
    ∃ sW, Run (k4LaunchOf p w) ((k4LaunchOf p w).initial init) cs sW ∧ K4Sim sW sR := by
  have go : ∀ {aR bR : Config (Except String Cursor)} {cs'},
      Run (k4RawLaunchOf p w) aR cs' bR →
      ∀ aW, K4StateInv stScope waitScope waitSem sm wm init aW → K4Sim aW aR →
      ∃ bW, Run (k4LaunchOf p w) aW cs' bW ∧ K4Sim bW bR := by
    intro aR bR cs' r
    induction r with
    | nil => exact fun aW _ hsim => ⟨aW, .nil _, hsim⟩
    | @cons s t u ch rest st _ ih =>
      intro aW invW hsim
      obtain ⟨tW, stW, hsimT⟩ := k4Sim_step_raw_to_wrap hargs hmem hwait invW hsim st
      have invT := k4StateInv_step w init hargs hmem hwait invW stW
      obtain ⟨bW, rW, hsimB⟩ := ih tW invT hsimT
      exact ⟨bW, .cons stW rW, hsimB⟩
  exact go runR _ (k4StateInv_initial w init hargs hstart) (k4Sim_initial w init hargs hstart)

/-- **Backward Simulation (`k4LaunchOf` → `k4RawLaunchOf`):** Every execution of `k4LaunchOf`
simulates step-for-step back to an execution of the raw shared-frontend launch
(`Nested.threadLaunchWithPutBlock`) with identical `mem`, `history`, `pending`, and cursor state. -/
theorem k4Wrap_sim_raw {p : Program} {stScope waitScope waitSem : String} {sm wm : Dist.Mode}
    {w : CellWrites} {init : DistState} {cs : Schedule} {sW : Config K4PC}
    (hargs : ∀ r pid t : Fin 4, k4ArgsOf? p r.val pid.val t.val = .ok (k4Args r.val pid.val t.val))
    (hstart : ∀ r pid t : Fin 4, (k4RawLaunchOf p w).start (k4Thread r.val pid.val t.val) =
      some (.ok (k4InitCur stScope waitScope waitSem r.val pid.val t.val)))
    (hmem : (stScope = "sys" ∧ sm = .atomic .sys .release) ∨ (stScope = "gpu" ∧ sm = .atomic .gpu .release))
    (hwait : (waitScope = "sys" ∧ waitSem = "acquire" ∧ wm = .atomic .sys .acquire) ∨
             (waitScope = "gpu" ∧ waitSem = "acquire" ∧ wm = .atomic .gpu .acquire) ∨
             (waitScope = "sys" ∧ waitSem = "volatile" ∧ wm = .plain))
    (runW : Run (k4LaunchOf p w) ((k4LaunchOf p w).initial init) cs sW) :
    ∃ sR, Run (k4RawLaunchOf p w) ((k4RawLaunchOf p w).initial init) cs sR ∧ K4Sim sW sR := by
  have go : ∀ {aW bW : Config K4PC} {cs'},
      Run (k4LaunchOf p w) aW cs' bW →
      ∀ aR, K4StateInv stScope waitScope waitSem sm wm init aW → K4Sim aW aR →
      ∃ bR, Run (k4RawLaunchOf p w) aR cs' bR ∧ K4Sim bW bR := by
    intro aW bW cs' r
    induction r with
    | nil => exact fun aR _ hsim => ⟨aR, .nil _, hsim⟩
    | @cons s t u ch rest st _ ih =>
      intro aR invW hsim
      obtain ⟨tR, stR, hsimT⟩ := k4Sim_step_wrap_to_raw hargs hmem hwait invW hsim st
      have invT := k4StateInv_step w init hargs hmem hwait invW st
      obtain ⟨bR, rR, hsimB⟩ := ih tR invT hsimT
      exact ⟨bR, .cons stR rR, hsimB⟩
  exact go runW _ (k4StateInv_initial w init hargs hstart) (k4Sim_initial w init hargs hstart)

private theorem k4Sim_fault_raw_to_wrap {p : Program} {stScope waitScope waitSem : String}
    {sm wm : Dist.Mode} {w : CellWrites} {init : DistState}
    {sW : Config K4PC} {sR : Config (Except String Cursor)}
    (hargs : ∀ r pid t : Fin 4, k4ArgsOf? p r.val pid.val t.val = .ok (k4Args r.val pid.val t.val))
    (hmem : (stScope = "sys" ∧ sm = .atomic .sys .release) ∨ (stScope = "gpu" ∧ sm = .atomic .gpu .release))
    (hwait : (waitScope = "sys" ∧ waitSem = "acquire" ∧ wm = .atomic .sys .acquire) ∨
             (waitScope = "gpu" ∧ waitSem = "acquire" ∧ wm = .atomic .gpu .acquire) ∨
             (waitScope = "sys" ∧ waitSem = "volatile" ∧ wm = .plain))
    (inv : K4StateInv stScope waitScope waitSem sm wm init sW)
    (hsim : K4Sim sW sR)
    (hfR : Fault (k4RawLaunchOf p w) sR) :
    Fault (k4LaunchOf p w) sW := by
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
        obtain ⟨nextR, stR, _⟩ := k4Sim_step_wrap_to_raw hargs hmem hwait inv hsim stW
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
            exact ⟨hown, by rw [← hsim.1]; exact (k4Env_blockedGroup_iff).mp hblk⟩
  · rw [← congrArg Machine.pending hsim.1, inv.noPending] at ho; cases ho

/-- **Raw-launch `DRF` directly on `Nested.threadLaunchWithPutBlock` (`k4RawLaunchOf k4Spec w`).** -/
theorem k4Raw_drf (w : CellWrites) (init : DistState) (hfresh : K4FreshFlags init) :
    DRF (k4RawLaunchOf k4Spec w) init := by
  intro cs fR runR
  obtain ⟨fW, runW, hsim⟩ := k4Raw_sim_wrap (stScope := "sys") (waitScope := "sys") (waitSem := "acquire")
    (sm := .atomic .sys .release) (wm := .atomic .sys .acquire)
    k4Args_ofProgram (k4Start_repaired w) (Or.inl ⟨rfl, rfl⟩) (Or.inl ⟨rfl, rfl, rfl⟩) runR
  have hhist : fR.history = fW.history := (congrArg Machine.history hsim.1).symm
  rw [hhist, ← k4Env_dataRace_iff]
  exact k4_drf w init hfresh cs fW runW

/-- **Raw-launch `NoFault` directly on `Nested.threadLaunchWithPutBlock` (`k4RawLaunchOf k4Spec w`).** -/
theorem k4Raw_no_fault (w : CellWrites) (init : DistState)
    (hfresh : K4FreshFlags init) (hin : K4Inputs init)
    {cs fR} (runR : Run (k4RawLaunchOf k4Spec w) ((k4RawLaunchOf k4Spec w).initial init) cs fR) :
    ¬ Fault (k4RawLaunchOf k4Spec w) fR := by
  intro hfR
  obtain ⟨fW, runW, hsim⟩ := k4Raw_sim_wrap (stScope := "sys") (waitScope := "sys") (waitSem := "acquire")
    (sm := .atomic .sys .release) (wm := .atomic .sys .acquire)
    k4Args_ofProgram (k4Start_repaired w) (Or.inl ⟨rfl, rfl⟩) (Or.inl ⟨rfl, rfl, rfl⟩) runR
  have invW := k4StateInv_run (stScope := "sys") (waitScope := "sys") (waitSem := "acquire")
    (sm := .atomic .sys .release) (wm := .atomic .sys .acquire) w init
    k4Args_ofProgram (k4Start_repaired w) (Or.inl ⟨rfl, rfl⟩) (Or.inl ⟨rfl, rfl, rfl⟩) runW
  exact k4_no_fault w init hfresh hin runW
    (k4Sim_fault_raw_to_wrap k4Args_ofProgram (Or.inl ⟨rfl, rfl⟩) (Or.inl ⟨rfl, rfl, rfl⟩) invW hsim hfR)

/-- **Raw-launch postcondition directly on `Nested.threadLaunchWithPutBlock` (`k4RawLaunchOf k4Spec w`):**
every completed execution satisfies `K4Result init f.mem ∧ K4Flags f.mem` (matching S7 `allGather`). -/
theorem k4Raw_post (w : CellWrites) (init : DistState)
    (hfresh : K4FreshFlags init) (hin : K4Inputs init)
    {cs fR} (runR : Run (k4RawLaunchOf k4Spec w) ((k4RawLaunchOf k4Spec w).initial init) cs fR)
    (done : Complete fR) :
    K4Result init fR.mem ∧ K4Flags fR.mem := by
  obtain ⟨fW, runW, hsim⟩ := k4Raw_sim_wrap (stScope := "sys") (waitScope := "sys") (waitSem := "acquire")
    (sm := .atomic .sys .release) (wm := .atomic .sys .acquire)
    k4Args_ofProgram (k4Start_repaired w) (Or.inl ⟨rfl, rfl⟩) (Or.inl ⟨rfl, rfl, rfl⟩) runR
  have hmem : fR.mem = fW.mem := (congrArg Machine.mem hsim.1).symm
  rw [hmem]
  exact k4_post w init hfresh hin runW ((k4Sim_complete_iff hsim).mpr done)

/-- **Raw-launch 2-hop relay `HB` directly on `Nested.threadLaunchWithPutBlock` (`k4RawLaunchOf k4Spec w`).** -/
theorem k4Raw_hop1_hb_before_hop2_load (w : CellWrites) (init : DistState)
    (hfresh : K4FreshFlags init)
    {cs fR} (runR : Run (k4RawLaunchOf k4Spec w) ((k4RawLaunchOf k4Spec w).initial init) cs fR)
    {r pid t j : Fin 4} (hrel : k4IsRelay r.val pid.val = Bool.true)
    {jLd : Nat}
    (hjLd : fR.history[jLd]? = some (.issued (k4Thread r.val pid.val t.val)
      ⟨k4Thread r.val pid.val t.val,
       .access .load (bufAddr r.val (k4Seg r.val pid.val * 16 + (4 * t.val + j.val))) .plain, .noValue⟩)) :
    ∃ iSt < jLd,
      fR.history[iSt]? = some (.issued (k4Thread (k4Seg r.val pid.val) r.val t.val)
        ⟨k4Thread (k4Seg r.val pid.val) r.val t.val,
         .access .store (bufAddr r.val (k4Seg r.val pid.val * 16 + (4 * t.val + j.val))) .plain,
         .store (init.cell (bufAddr (k4Seg r.val pid.val) (k4Seg r.val pid.val * 16 + (4 * t.val + j.val))))⟩) ∧
      HB (k4RawLaunchOf k4Spec w) fR.history (bufAddr r.val (k4Seg r.val pid.val * 16 + (4 * t.val + j.val))) iSt jLd := by
  obtain ⟨fW, runW, hsim⟩ := k4Raw_sim_wrap (stScope := "sys") (waitScope := "sys") (waitSem := "acquire")
    (sm := .atomic .sys .release) (wm := .atomic .sys .acquire)
    k4Args_ofProgram (k4Start_repaired w) (Or.inl ⟨rfl, rfl⟩) (Or.inl ⟨rfl, rfl, rfl⟩) runR
  have hhist : fR.history = fW.history := (congrArg Machine.history hsim.1).symm
  rw [hhist] at hjLd ⊢
  obtain ⟨iSt, hlt, hiSt, hhb⟩ := k4_hop1_hb_before_hop2_load w init hfresh runW hrel hjLd
  exact ⟨iSt, hlt, hiSt, (k4Env_hb_iff).mp hhb⟩

/-- **Raw-launch `Completes` directly on `Nested.threadLaunchWithPutBlock` (`k4RawLaunchOf k4Spec w`).** -/
theorem k4Raw_completes (w : CellWrites) (init : DistState)
    (hfresh : K4FreshFlags init) (hin : K4Inputs init) :
    Completes (k4RawLaunchOf k4Spec w) init := by
  obtain ⟨cs, fW, runW, doneW, hndrfW⟩ := (k4_implementsAll_completes w init hfresh hin).2
  obtain ⟨fR, runR, hsim⟩ := k4Wrap_sim_raw (stScope := "sys") (waitScope := "sys") (waitSem := "acquire")
    (sm := .atomic .sys .release) (wm := .atomic .sys .acquire)
    k4Args_ofProgram (k4Start_repaired w) (Or.inl ⟨rfl, rfl⟩) (Or.inl ⟨rfl, rfl, rfl⟩) runW
  have hhist : fR.history = fW.history := (congrArg Machine.history hsim.1).symm
  exact ⟨cs, fR, runR, (k4Sim_complete_iff hsim).mp doneW, by rw [hhist, ← k4Env_dataRace_iff]; exact hndrfW⟩

/-- **Raw-launch Negative Control 1 (`scope="sys"` → `scope="gpu"` directly on `Nested.threadLaunchWithPutBlock`).** -/
theorem k4Raw_neg_scope_gpu (w : CellWrites) (init : DistState) (hin : K4Inputs init) :
    ¬ DRF (k4RawLaunchOf k4SpecGpu w) init := by
  intro hdrfR
  apply k4_neg_scope_gpu w init hin
  intro cs fW runW
  obtain ⟨fR, runR, hsim⟩ := k4Wrap_sim_raw (stScope := "gpu") (waitScope := "gpu") (waitSem := "acquire")
    (sm := .atomic .gpu .release) (wm := .atomic .gpu .acquire)
    k4Args_ofProgram_gpu (k4Start_gpu w) (Or.inr ⟨rfl, rfl⟩) (Or.inr (Or.inl ⟨rfl, rfl, rfl⟩)) runW
  have hhist : fW.history = fR.history := congrArg Machine.history hsim.1
  rw [hhist, k4Env_dataRace_iff]
  exact hdrfR cs fR runR

/-- **Raw-launch Negative Control 2 (`semantics="acquire"` → `semantics="volatile"` directly on `Nested.threadLaunchWithPutBlock`).** -/
theorem k4Raw_neg_volatile_wait (w : CellWrites) (init : DistState) (hin : K4Inputs init) :
    ¬ DRF (k4RawLaunchOf k4SpecVolatile w) init := by
  intro hdrfR
  apply k4_neg_volatile_wait w init hin
  intro cs fW runW
  obtain ⟨fR, runR, hsim⟩ := k4Wrap_sim_raw (stScope := "sys") (waitScope := "sys") (waitSem := "volatile")
    (sm := .atomic .sys .release) (wm := .plain)
    k4Args_ofProgram_volatile (k4Start_volatile w) (Or.inl ⟨rfl, rfl⟩) (Or.inr (Or.inr ⟨rfl, rfl, rfl⟩)) runW
  have hhist : fW.history = fR.history := congrArg Machine.history hsim.1
  rw [hhist, k4Env_dataRace_iff]
  exact hdrfR cs fR runR

/-! ## 9. Axiom Hygiene and Trust Assumption Audit -/

#axiomsClean k4Spec_valid
#axiomsClean k4SpecGpu_valid
#axiomsClean k4SpecVolatile_valid
#axiomsClean k4ThreadBody_ok
#axiomsClean k4ThreadBody_gpu
#axiomsClean k4ThreadBody_volatile
#axiomsClean k4Args_ofProgram
#axiomsClean k4_putBlock_elems
#axiomsClean k4_soundLaunch
#axiomsClean k4_drf
#axiomsClean k4_no_fault
#axiomsClean k4_hop1_hb_before_hop2_load
#axiomsClean k4_post
#axiomsClean k4_result_matches_s7_allGather
#axiomsClean k4_implementsAll_completes
#axiomsClean k4_concrete_witness
#axiomsClean k4_neg_scope_gpu
#axiomsClean k4_neg_volatile_wait
#axiomsClean k4Raw_sim_wrap
#axiomsClean k4Wrap_sim_raw
#axiomsClean k4Raw_drf
#axiomsClean k4Raw_no_fault
#axiomsClean k4Raw_post
#axiomsClean k4Raw_hop1_hb_before_hop2_load
#axiomsClean k4Raw_completes
#axiomsClean k4Raw_neg_scope_gpu
#axiomsClean k4Raw_neg_volatile_wait

/--
info: Trust assumptions used by k4_implementsAll_completes:
  none
-/
#guard_msgs in #print_trust_assumptions k4_implementsAll_completes
/--
info: Trust assumptions used by k4_hop1_hb_before_hop2_load:
  none
-/
#guard_msgs in #print_trust_assumptions k4_hop1_hb_before_hop2_load
/--
info: Trust assumptions used by k4_neg_scope_gpu:
  none
-/
#guard_msgs in #print_trust_assumptions k4_neg_scope_gpu
/--
info: Trust assumptions used by k4_neg_volatile_wait:
  none
-/
#guard_msgs in #print_trust_assumptions k4_neg_volatile_wait
/--
info: Trust assumptions used by k4Raw_drf:
  none
-/
#guard_msgs in #print_trust_assumptions k4Raw_drf
/--
info: Trust assumptions used by k4Raw_no_fault:
  none
-/
#guard_msgs in #print_trust_assumptions k4Raw_no_fault
/--
info: Trust assumptions used by k4Raw_post:
  none
-/
#guard_msgs in #print_trust_assumptions k4Raw_post
/--
info: Trust assumptions used by k4Raw_completes:
  none
-/
#guard_msgs in #print_trust_assumptions k4Raw_completes
/--
info: Trust assumptions used by k4Raw_neg_scope_gpu:
  none
-/
#guard_msgs in #print_trust_assumptions k4Raw_neg_scope_gpu
/--
info: Trust assumptions used by k4Raw_neg_volatile_wait:
  none
-/
#guard_msgs in #print_trust_assumptions k4Raw_neg_volatile_wait

end VeriTile.Bench.TileScaleTutorials.T03.K4Correct
