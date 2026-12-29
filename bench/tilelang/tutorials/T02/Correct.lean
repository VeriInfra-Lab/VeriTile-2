import bench.tilelang.tutorials.T02.References.K2AllGather
import VeriTile.TileLang.Scale.ResolverProgram
import VeriTile.TileLang.Scale.Scoped
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.Dist.Spec.AllGather
import VeriTile.Dist.Judgment
import VeriTile.Dist.ScopeCheck
import VeriTile.Meta.StatementAudit
import Mathlib.Tactic.FinCases

/-! # TileScale Tutorial 02 (K2) — Shared-Frontend S4 Correctness & Negative Controls (#2774 Phase 2)

Migrates Tutorial 02 (`K2`, `intra_node_allgather`) completely off `bench/tilelang/tutorials/Common.lean`
onto the shared per-agent TileScale front end:
- `Program.bind` + `ScaleArgs.ofProgram` + `Program.threadBody` + `Nested.threadLaunchWithPutBlock`
  (`Nested.programWithPutBlock` + `PutBlockCut.resolvePutBlock`, `VeriTile/TileLang/Scale/ResolverProgram.lean`).

## Scope disclosure
- **Project-authored port & shared per-agent TileScale front end:** `References.K2AllGather.program`
  is a project-authored port targeting TileScale `71e71457` (the pinned upstream TileScale tree has no
  such tutorial). It is specialized via `Program.bind`, extracted via `Program.threadBody`, configured
  per thread via `ScaleArgs.ofProgram`, and lowered through `Nested.threadLaunchWithPutBlock`
  (`Nested.programWithPutBlock` + `Cursor.resolveCutWithPutBlock`).
- **Reduced geometry proved (multi-thread CTA sync):** 3-rank intra-node ring
  (`WORLD_SIZE = 3`, `M_PER_RANK = 1`, `N = 16`, repaired `DISPATCH_BLOCK_NUM = WORLD_SIZE - 1 = 2`,
  `SIGNAL_TARGET = 1`, `THREADS = 2`, `dtype = "float16"`, `reach := .global`, E-TS1).
  Each 16-element FP16 transfer splits into two 16-byte chunks (`c = 8` elements/chunk): thread `t = 0`
  copies elements `0..7` and thread `t = 1` copies elements `8..15`; both threads synchronize via the
  real `T.sync_threads()` CTA phase barrier (`SyncCut.blockEvent`, `TileLangSync.blockBarrier`,
  rostered `[t=0, t=1]`, A5(a)); only `t = 0` executes `if tx == 0: T.st(..., scope="sys", sem="release")`.
- **Direct link to raw `Nested.threadLaunchWithPutBlock` (`k2RawLaunch`):** `k2CursorLaunch` wraps
  `k2RawLaunch` only to carry the `Expr.Scoped` invariant on `K2PC` needed for unconditional
  `SoundLaunch.footprints` / `SoundLaunch.groups` on unreachable PCs. Section 7.5 proves an exact
  two-way step-and-run bisimulation (`k2Raw_to_cursor_sim`, `k2Cursor_to_raw_sim`) preserving `mem`,
  `history`, `pending`, and `Complete`, together with exact fault equivalence (`k2Raw_fault_iff`:
  wrapping cannot hide a stuck PC) and direct corollaries over `k2RawLaunch 2 w` (`k2Raw_drf`,
  `k2Raw_no_fault`, `k2Raw_post`, `k2Raw_completes`, `k2Raw_signal_publishes_payload`) and
  `k2RawLaunch 1 k2Cells` (`k2Raw_neg_missing_peer`).
- **Negative controls directly on `K2AllGather.program` / its mutations:**
  1. `k2_neg_self_put_refused`: binding `DISPATCH_BLOCK_NUM = 3` is refused at the shared front end
     (`PutBlockCut.resolvePutBlock` / `Nested.programWithPutBlock`) with `"put_block ranges are not disjoint"`.
  2. `k2_neg_missing_peer` (and `k2Raw_neg_missing_peer`): binding `DISPATCH_BLOCK_NUM = 1` lowers and
     completes cleanly, yet leaves rank 2's slice of rank 0 untouched (`¬ K2Result`).
  3. `k2_neg_no_sync_premature_signal`: deleting `T.sync_threads()` lowers cleanly through
     `Nested.programWithPutBlock`, yet admits a reachable run where thread 0 releases `signal_buffer`
     while thread 1's payload chunk `ag_buffer[1, 8]` still holds its stale initial value `0`.
  4. `k2_neg_gpu_scope_no_cross_rank_sync`: weakening `scope="sys"` to `scope="gpu"` on `T.st` starts
     at the mutated `scope="gpu"` cursor and lowers cleanly through `Nested.programWithPutBlock`, yet
     every emitted signal release fails cross-rank `SyncEdge` against every peer-rank acquire.

Status: UNSIGNED. Standard-axiom kernel-checked proof, zero `CountingEdge`s,
`#print_trust_assumptions` = `none`. -/
namespace VeriTile.Bench.TileScaleTutorials.T02.Correct

open Lean VeriTile VeriTile.Triton VeriTile.TileLang VeriTile.TileLang.Exec
open VeriTile.TileLang.Scale VeriTile.Dist VeriTile.Dist.Primitive
open VeriTile.Bench.TileScaleTutorials.T02.References

/-! ## 1. Addresses, Symmetric Heap, Roster, and Shared-Frontend Specialization -/

def bufReg (n : Name) : RegionName := ⟨n.toString⟩
def agAddr (r off : Nat) : Addr := ⟨.global r, bufReg `ag_buffer, off⟩
def sigAddr (r off : Nat) : Addr := ⟨.global r, bufReg `signal_buffer, off⟩

def k2Thread (r pid t : Nat) : Agent := .thread ⟨r, [pid]⟩ 0 t

def k2Symm : RegionName → Bool :=
  fun r => r == bufReg `ag_buffer || r == bufReg `signal_buffer

def k2SigRegion : Addr → Option Frontend.SignalRegion.Reading :=
  fun p => if p.region == bufReg `signal_buffer then some .int32 else none

def k2PhaseObj (r pid : Nat) : Counter :=
  SyncCut.phaseObject ⟨r, [pid]⟩ 2

def k2Roster : Counter → Option (List Agent)
  | .phase ⟨r, [pid]⟩ id =>
    if r < 3 ∧ pid < 3 ∧ id = Primitive.blockPhaseId [] 1 then
      some [k2Thread r pid 0, k2Thread r pid 1]
    else none
  | _ => none

def k2Cells : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other := fun s p q v h => s.cell_putCell_ne h v
  local_frame := by intro s p v a; cases a <;> rfl
  commute := fun s p q u v h => s.putCell_commute h u v

def k2StubState : DistState where
  numRanks := 3
  cell _ := .of .nat 0
  context _ := ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩

private theorem ag_ne_sig : bufReg `ag_buffer ≠ bufReg `signal_buffer := by
  intro h
  have h1 : (`ag_buffer).toString = (`signal_buffer).toString := by injection h
  exact VeriTile.TileLang.DSL.atomicName_toString_ne
    (s₁ := "ag_buffer") (s₂ := "signal_buffer")
    (by decide) (by decide) (by decide) (by decide) h1

private theorem agAddr_ne_sigAddr (r1 o1 r2 o2 : Nat) : agAddr r1 o1 ≠ sigAddr r2 o2 :=
  fun h => ag_ne_sig (congrArg Addr.region h)

private theorem agAddr_eq_iff {r1 o1 r2 o2 : Nat} :
    agAddr r1 o1 = agAddr r2 o2 ↔ r1 = r2 ∧ o1 = o2 := by
  constructor
  · intro h
    exact ⟨Space.global.inj (congrArg Addr.space h), congrArg Addr.offset h⟩
  · rintro ⟨rfl, rfl⟩; rfl

private theorem sigAddr_eq_iff {r1 o1 r2 o2 : Nat} :
    sigAddr r1 o1 = sigAddr r2 o2 ↔ r1 = r2 ∧ o1 = o2 := by
  constructor
  · intro h
    exact ⟨Space.global.inj (congrArg Addr.space h), congrArg Addr.offset h⟩
  · rintro ⟨rfl, rfl⟩; rfl

private theorem k2Thread_eq_iff {r1 p1 t1 r2 p2 t2 : Nat} :
    k2Thread r1 p1 t1 = k2Thread r2 p2 t2 ↔ r1 = r2 ∧ p1 = p2 ∧ t1 = t2 := by
  constructor
  · intro h
    simp only [k2Thread, Agent.thread.injEq, Cta.mk.injEq, List.cons.injEq, and_true] at h
    exact ⟨h.1.1, h.1.2, h.2.2⟩
  · rintro ⟨rfl, rfl, rfl⟩; rfl

private theorem mod3_peer_ne {r pid : Nat} (hr : r < 3) (hp : pid < 2) :
    (r + pid + 1) % 3 ≠ r := by
  rcases (by omega : r = 0 ∨ r = 1 ∨ r = 2) with rfl | rfl | rfl <;> omega

private theorem mod3_peer_inj {r pid1 pid2 : Nat} (hr : r < 3) (h1 : pid1 < 2) (h2 : pid2 < 2)
    (heq : (r + pid1 + 1) % 3 = (r + pid2 + 1) % 3) : pid1 = pid2 := by
  rcases (by omega : r = 0 ∨ r = 1 ∨ r = 2) with rfl | rfl | rfl <;> omega

/-- Specialize verbatim `K2AllGather.program` via `Program.bind` for the reduced 3-rank,
2-thread/CTA, 16-element FP16 geometry (`WORLD_SIZE = 3, M_PER_RANK = 1, N = 16, THREADS = 2`). -/
def k2Spec? (dispatchBlocks : Nat) : Except String Program :=
  K2AllGather.program.bind
    [(`WORLD_SIZE, .integer 3), (`M_PER_RANK, .integer 1), (`N, .integer 16),
     (`DISPATCH_BLOCK_NUM, .integer dispatchBlocks), (`SIGNAL_TARGET, .integer 1),
     (`THREADS, .integer 2), (`dtype, .string "float16")]

def k2Spec (dispatchBlocks : Nat) : Program :=
  (k2Spec? dispatchBlocks).toOption.getD K2AllGather.program

theorem k2Spec_repaired_valid :
    k2Spec? 2 = .ok (k2Spec 2) ∧
    (k2Spec 2).accepted = Bool.true ∧
    (k2Spec 2).noncoherentLoadsAccepted = Bool.true :=
  ⟨rfl, by decide +kernel, by decide +kernel⟩

theorem k2Spec_selfPut_valid :
    k2Spec? 3 = .ok (k2Spec 3) ∧
    (k2Spec 3).accepted = Bool.true ∧
    (k2Spec 3).noncoherentLoadsAccepted = Bool.true :=
  ⟨rfl, by decide +kernel, by decide +kernel⟩

theorem k2Spec_missingPeer_valid :
    k2Spec? 1 = .ok (k2Spec 1) ∧
    (k2Spec 1).accepted = Bool.true ∧
    (k2Spec 1).noncoherentLoadsAccepted = Bool.true :=
  ⟨rfl, by decide +kernel, by decide +kernel⟩

/-- Thread body extracted directly from `k2Spec d` via `Program.threadBody`. -/
def k2ThreadBody? (dispatchBlocks : Nat) : Except String Scale.ThreadBody :=
  (k2Spec dispatchBlocks).threadBody

/-- Launch statement list: cursor launch facts (`declareThreads 2`, `declareRanks 3`) followed by
the verbatim `Program.threadBody` statements of `k2Spec d`. -/
def k2LaunchBody (dispatchBlocks : Nat) : List Statement :=
  SyncCut.declareThreads 2 :: MemCut.declareRanks 3 ::
    ((k2ThreadBody? dispatchBlocks).toOption.map (·.code)).getD []

/-- The body statements of `k2Spec d` extracted by `Program.threadBody`. -/
def k2ExpectedCode (dispatchBlocks : Nat) : List Statement :=
  [.assign (.variable `rank) (.call `T.get_rank []),
   .assign (.variable `world_size) (.call `T.get_num_ranks []),
   .assign (.variable `tx) (.call `T.get_thread_binding [.pos (.integer 0)]),
   .branch (.binary .lt (.ident `pid) (.integer dispatchBlocks))
     [.assign (.variable `peer)
        (.binary .mod (.binary .add (.binary .add (.ident `rank) (.ident `pid)) (.integer 1))
          (.ident `world_size)),
      .invoke `T.put_block
        [.pos (.call `T.address_of [.pos (.index `ag_buffer
            [.atIndex (.binary .mul (.ident `rank) (.integer 1)), .atIndex (.integer 0)])]),
         .pos (.call `T.address_of [.pos (.index `ag_buffer
            [.atIndex (.binary .mul (.ident `rank) (.integer 1)), .atIndex (.integer 0)])]),
         .pos (.binary .mul (.integer 1) (.integer 16)),
         .keyword `dst_pe (.ident `peer)],
      .invoke `T.sync_threads [],
      .branch (.binary .eq (.ident `tx) (.integer 0))
        [.invoke `T.st
          [.pos (.index `signal_buffer [.atIndex (.ident `rank)]),
           .pos (.integer 1),
           .keyword `scope (.string "sys"),
           .keyword `sem (.string "release"),
           .keyword `dst_pe (.ident `peer)]]
        []]
     []]

theorem k2ThreadBody_repaired :
    k2ThreadBody? 2 = .ok ⟨[], k2ExpectedCode 2⟩ ∧
    Nested.uniformCheck (k2LaunchBody 2) = .ok () :=
  ⟨rfl, by decide +kernel⟩

theorem k2ThreadBody_missingPeer :
    k2ThreadBody? 1 = .ok ⟨[], k2ExpectedCode 1⟩ ∧
    Nested.uniformCheck (k2LaunchBody 1) = .ok () :=
  ⟨rfl, by decide +kernel⟩

theorem k2ThreadBody_selfPut :
    k2ThreadBody? 3 = .ok ⟨[], k2ExpectedCode 3⟩ ∧
    Nested.uniformCheck (k2LaunchBody 3) = .ok () :=
  ⟨rfl, by decide +kernel⟩

/-- Per-thread `ScaleArgs` built directly from `k2Spec d` via `ScaleArgs.ofProgram`. -/
def k2Args? (dispatchBlocks r pid t : Nat) : Except String ScaleArgs :=
  ScaleArgs.ofProgram (k2Spec dispatchBlocks) r 3 [pid] [t, 0, 0]
    k2Symm k2SigRegion .triv Ops.supportConservative

/-- Canonical `ScaleArgs` matching `ScaleArgs.ofProgram` for `(r, pid, t)`. -/
def k2Args (r pid t : Nat) : ScaleArgs where
  rank := r
  numRanks := 3
  cta := ⟨r, [pid]⟩
  grid := [3]
  binders := [`pid]
  threads := [2, 1, 1]
  threadCoord := [t, 0, 0]
  symmetric := k2Symm
  signalRegion := k2SigRegion
  tensors :=
    [(`ag_buffer, .region ⟨agAddr r 0, Expr.denseAxes [3, 16], .fp16, Bool.false⟩),
     (`signal_buffer, .region ⟨sigAddr r 0, Expr.denseAxes [3], .int, Bool.false⟩)]
  allocs := []
  rounding := .triv
  support := Ops.supportConservative

theorem k2Args_ofProgram_repaired (r : Fin 3) (pid : Fin 3) (t : Fin 2) :
    k2Args? 2 r.val pid.val t.val = .ok (k2Args r.val pid.val t.val) := by
  unfold k2Args? ScaleArgs.ofProgram ScaleArgs.ofProgramCore
  rw [k2Spec_repaired_valid.2.1]
  fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl'

theorem k2Args_ofProgram_missingPeer (r : Fin 3) (pid : Fin 3) (t : Fin 2) :
    k2Args? 1 r.val pid.val t.val = .ok (k2Args r.val pid.val t.val) := by
  unfold k2Args? ScaleArgs.ofProgram ScaleArgs.ofProgramCore
  rw [k2Spec_missingPeer_valid.2.1]
  fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl'

theorem k2Args_ofProgram_selfPut (r : Fin 3) (pid : Fin 3) (t : Fin 2) :
    k2Args? 3 r.val pid.val t.val = .ok (k2Args r.val pid.val t.val) := by
  unfold k2Args? ScaleArgs.ofProgram ScaleArgs.ofProgramCore
  rw [k2Spec_selfPut_valid.2.1]
  fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl'

theorem k2Args_threadAgent (r pid : Nat) (t : Fin 2) :
    (k2Args r pid t.val).threadAgent = k2Thread r pid t.val := by
  fin_cases t <;>
    simp [k2Args, k2Thread, ScaleArgs.threadAgent, ScaleArgs.warpIdx,
      ScaleArgs.linearThreadIdx, warpSize]

/-- Participating thread map built directly from `ScaleArgs.ofProgram`. -/
def k2Threads (dispatchBlocks : Nat) : Agent → Option ScaleArgs
  | .thread ⟨r, [pid]⟩ 0 t =>
    if r < 3 ∧ pid < 3 ∧ t < 2 then (k2Args? dispatchBlocks r pid t).toOption else none
  | _ => none

/-- S4 launch environment for K2 (`reach := .global`, symmetric `ag_buffer` and `signal_buffer`,
rostered 2-thread CTA phase barriers for `T.sync_threads()`). -/
def k2Env (w : CellWrites) : Dist.Launch Unit where
  program a := ⟨fun _ => ⟨a, some, fun _ => ∅, fun _ => ∅⟩, fun _ _ => .finish⟩
  start _ := none
  symm := k2Symm
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster := k2Roster
  cells := w

/-- Raw shared-frontend S4 launch directly from `Nested.threadLaunchWithPutBlock`. -/
noncomputable def k2RawLaunch (dispatchBlocks : Nat) (w : CellWrites) :
    Dist.Launch (Except String Cursor) :=
  Nested.threadLaunchWithPutBlock (k2Env w) k2StubState (k2Threads dispatchBlocks)
    (k2LaunchBody dispatchBlocks) [`signal_buffer]

/-! ## 2. Scoped-PC Launch Wrapper (`k2CursorLaunch`) for Unconditional `SoundLaunch` -/

/-- A cursor program state tagged with its owning agent and `Expr.Scoped` invariant. -/
structure K2PC where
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
/-- Lift `raw.program a` to `K2PC`, restricting `segment` to `s.owner = a` (so `s.isScoped`
discharges `FootprintSound` for every `s : K2PC`) and wrapping singleton same-agent emissions. -/
noncomputable def k2ScopeProg (raw : Dist.Launch (Except String Cursor)) (a : Agent) :
    AgentProgram K2PC where
  segment s := if s.owner = a then (raw.program a).segment s.pc else noRunSeg a
  next s σ :=
    if s.owner = a then
      match (raw.program a).next s.pc σ with
      | .finish => .finish
      | .emitGroup h t k =>
        if t = [] ∧ h.actor = a then
          .emitGroup h [] fun vs =>
            if hs : ∀ p, k vs = .ok p → Expr.Scoped a p.names then K2PC.mk a (k vs) hs
            else K2PC.mk a (.error "unscoped") (fun _ h' => by cases h')
        else .finish
    else .finish

open Classical in
/-- Shared-frontend S4 `Launch` for K2 over `K2PC`, built directly on `k2RawLaunch`
(`Nested.threadLaunchWithPutBlock`). On every reachable state of K2, `k2CursorLaunch` executes
the exact `Nested.programWithPutBlock` cursors and transitions of `k2RawLaunch`. -/
noncomputable def k2CursorLaunch (dispatchBlocks : Nat) (w : CellWrites) : Dist.Launch K2PC where
  program := k2ScopeProg (k2RawLaunch dispatchBlocks w)
  start a := match (k2RawLaunch dispatchBlocks w).start a with
    | none => none
    | some pc =>
      if hs : ∀ p, pc = .ok p → Expr.Scoped a p.names then some (K2PC.mk a pc hs)
      else some (K2PC.mk a (.error "unscoped start") (fun _ h' => by cases h'))
  symm := k2Symm
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster := k2Roster
  cells := w

/-! ## 3. Exact Stage Cursors and Reduction of `Nested.programWithPutBlock` -/

def k2PutStmt : Statement :=
  .invoke `T.put_block
    [.pos (.call `T.address_of [.pos (.index `ag_buffer
        [.atIndex (.binary .mul (.ident `rank) (.integer 1)), .atIndex (.integer 0)])]),
     .pos (.call `T.address_of [.pos (.index `ag_buffer
        [.atIndex (.binary .mul (.ident `rank) (.integer 1)), .atIndex (.integer 0)])]),
     .pos (.binary .mul (.integer 1) (.integer 16)),
     .keyword `dst_pe (.ident `peer)]

def k2SyncStmt : Statement := .invoke `T.sync_threads []

def k2StBranchStmt : Statement :=
  .branch (.binary .eq (.ident `tx) (.integer 0))
    [.invoke `T.st
      [.pos (.index `signal_buffer [.atIndex (.ident `rank)]),
       .pos (.integer 1),
       .keyword `scope (.string "sys"),
       .keyword `sem (.string "release"),
       .keyword `dst_pe (.ident `peer)]]
    []

def k2StStmt : Statement :=
  .invoke `T.st
    [.pos (.index `signal_buffer [.atIndex (.ident `rank)]),
     .pos (.integer 1),
     .keyword `scope (.string "sys"),
     .keyword `sem (.string "release"),
     .keyword `dst_pe (.ident `peer)]

/-- Initial `Expr.Frame.names` produced by `(k2Args r pid t).toExecFrame`. -/
def k2InitNames (r pid : Nat) : List (Name × Expr.Scalar) :=
  [(`pid, .integer pid),
   (`ag_buffer, .region ⟨agAddr r 0, Expr.denseAxes [3, 16], .fp16, Bool.false⟩),
   (`signal_buffer, .region ⟨sigAddr r 0, Expr.denseAxes [3], .int, Bool.false⟩)]

/-- Fixed names produced by `(k2Args r pid t).toExecFrame`. -/
def k2Fixed : List Name := [`ag_buffer, `signal_buffer, `pid]

/-- Lexical frame names after the active prefix (`declareThreads`, `declareRanks`, `rank`,
`world_size`, `tx`, `peer`). -/
def k2ActiveNames (r pid t : Nat) : List (Name × Expr.Scalar) :=
  [(`peer, .integer ((r + pid + 1) % 3)),
   (`tx, .integer t),
   (`world_size, .integer 3),
   (`rank, .integer r),
   (MemCut.ranksName, .integer 3),
   (SyncCut.threadsName, .integer 2)] ++ k2InitNames r pid

/-- Initial cursor produced by `(k2Args r pid t).initialCursor k2StubState (k2LaunchBody d) [`signal_buffer]`. -/
def k2InitCur (d r pid t : Nat) : Cursor :=
  { names := k2InitNames r pid
    fixed := k2Fixed
    floats := none
    todo :=
      [SyncCut.declareThreads 2, MemCut.declareRanks 3,
       .assign (.variable `rank) (.integer r),
       .assign (.variable `world_size) (.integer 3),
       .assign (.variable `tx) (.integer t),
       .branch (.binary .lt (.ident `pid) (.integer d))
         [.assign (.variable `peer)
            (.binary .mod (.binary .add (.binary .add (.ident `rank) (.ident `pid)) (.integer 1))
              (.ident `world_size)),
          k2PutStmt, k2SyncStmt, k2StBranchStmt]
         []]
    signals := [`signal_buffer] }

/-- Cursor during `T.put_block` at step `k` with optional pending loaded value `val`. -/
def k2PutCur (r pid t k : Nat) (val : Option Expr.Scalar) : Cursor :=
  { names := PutCut.bind k val (k2ActiveNames r pid t)
    fixed := k2Fixed
    floats := none
    todo := [k2PutStmt, k2SyncStmt, k2StBranchStmt]
    signals := [`signal_buffer] }

/-- Cursor at `T.sync_threads()` arrival (`phase = 0`). -/
def k2SyncArrCur (r pid t : Nat) : Cursor :=
  { names := k2ActiveNames r pid t
    fixed := k2Fixed
    floats := none
    todo := [k2SyncStmt, k2StBranchStmt]
    signals := [`signal_buffer] }

/-- Cursor at `T.sync_threads()` return (`phase = 1`). -/
def k2SyncWaitCur (r pid t : Nat) : Cursor :=
  { names := (SyncCut.phaseName, .integer 1) :: k2ActiveNames r pid t
    fixed := k2Fixed
    floats := none
    todo := [k2SyncStmt, k2StBranchStmt]
    signals := [`signal_buffer] }

/-- Cursor right after `T.sync_threads()` (`phase = 2`, before `if tx == 0: T.st(...)`). -/
def k2AfterSyncCur (r pid t : Nat) : Cursor :=
  { names := (SyncCut.phaseName, .integer 2) :: (SyncCut.phaseName, .integer 1) :: k2ActiveNames r pid t
    fixed := k2Fixed
    floats := none
    todo := [k2StBranchStmt]
    signals := [`signal_buffer] }

/-- Cursor after `T.st` (`todo = []`). -/
def k2DoneCur (r pid t : Nat) : Cursor :=
  { names := (SyncCut.phaseName, .integer 2) :: (SyncCut.phaseName, .integer 1) :: k2ActiveNames r pid t
    fixed := k2Fixed
    floats := none
    todo := []
    signals := [`signal_buffer] }

private theorem k2InitNames_scoped (r pid t : Nat) :
    Expr.Scoped (k2Thread r pid t) (k2InitNames r pid) := by
  intro n reg hm
  simp only [k2InitNames, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at hm
  rcases hm with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩
  · cases h
  · cases h; rw [ViewName.visible_iff_accessible]; trivial
  · cases h; rw [ViewName.visible_iff_accessible]; trivial

private theorem k2ActiveNames_scoped (r pid t : Nat) :
    Expr.Scoped (k2Thread r pid t) (k2ActiveNames r pid t) := by
  intro n reg hm
  simp only [k2ActiveNames, List.cons_append, List.nil_append, List.mem_cons, Prod.mk.injEq] at hm
  rcases hm with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | hm
  · cases h
  · cases h
  · cases h
  · cases h
  · cases h
  · cases h
  · exact k2InitNames_scoped r pid t n reg hm

private theorem k2PutCur_scoped (r pid t k : Nat) (val : Option Expr.Scalar)
    (hval : ∀ reg, val ≠ some (.region reg)) :
    Expr.Scoped (k2Thread r pid t) (k2PutCur r pid t k val).names := by
  intro n reg hm
  cases val with
  | none =>
    simp only [k2PutCur, PutCut.bind, List.mem_cons, Prod.mk.injEq] at hm
    rcases hm with ⟨_, h⟩ | hm
    · cases h
    · exact k2ActiveNames_scoped r pid t n reg hm
  | some v =>
    simp only [k2PutCur, PutCut.bind, List.mem_cons, Prod.mk.injEq] at hm
    rcases hm with ⟨_, h⟩ | ⟨_, h⟩ | hm
    · cases h
    · exact absurd (congrArg some h.symm) (hval reg)
    · exact k2ActiveNames_scoped r pid t n reg hm

private theorem k2Threads_eq_repaired (r : Fin 3) (pid : Fin 3) (t : Fin 2) :
    k2Threads 2 (k2Thread r.val pid.val t.val) = some (k2Args r.val pid.val t.val) := by
  simp only [k2Threads, k2Thread, r.isLt, pid.isLt, t.isLt, and_self, ↓reduceIte,
    k2Args_ofProgram_repaired r pid t]; rfl

private theorem k2Threads_eq_missingPeer (r : Fin 3) (pid : Fin 3) (t : Fin 2) :
    k2Threads 1 (k2Thread r.val pid.val t.val) = some (k2Args r.val pid.val t.val) := by
  simp only [k2Threads, k2Thread, r.isLt, pid.isLt, t.isLt, and_self, ↓reduceIte,
    k2Args_ofProgram_missingPeer r pid t]; rfl

private theorem k2Threads_eq_selfPut (r : Fin 3) (pid : Fin 3) (t : Fin 2) :
    k2Threads 3 (k2Thread r.val pid.val t.val) = some (k2Args r.val pid.val t.val) := by
  simp only [k2Threads, k2Thread, r.isLt, pid.isLt, t.isLt, and_self, ↓reduceIte,
    k2Args_ofProgram_selfPut r pid t]; rfl

private theorem k2Start_repaired (w : CellWrites) (r : Fin 3) (pid : Fin 3) (t : Fin 2) :
    (k2RawLaunch 2 w).start (k2Thread r.val pid.val t.val) =
      some (.ok (k2InitCur 2 r.val pid.val t.val)) := by
  unfold k2RawLaunch Nested.threadLaunchWithPutBlock Nested.threadLaunchWith
  simp only [Nested.threadLaunch, k2ThreadBody_repaired.2, Scale.threadLaunch,
    k2Threads_eq_repaired r pid t, k2Args_threadAgent r.val pid.val t, ↓reduceIte, Option.map_some]
  congr 1
  fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl'

private theorem k2Start_missingPeer (w : CellWrites) (r : Fin 3) (pid : Fin 3) (t : Fin 2) :
    (k2RawLaunch 1 w).start (k2Thread r.val pid.val t.val) =
      some (.ok (k2InitCur 1 r.val pid.val t.val)) := by
  unfold k2RawLaunch Nested.threadLaunchWithPutBlock Nested.threadLaunchWith
  simp only [Nested.threadLaunch, k2ThreadBody_missingPeer.2, Scale.threadLaunch,
    k2Threads_eq_missingPeer r pid t, k2Args_threadAgent r.val pid.val t, ↓reduceIte, Option.map_some]
  congr 1
  fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl'

private theorem k2Start_selfPut (w : CellWrites) (r : Fin 3) (pid : Fin 3) (t : Fin 2) :
    (k2RawLaunch 3 w).start (k2Thread r.val pid.val t.val) =
      some (.ok (k2InitCur 3 r.val pid.val t.val)) := by
  unfold k2RawLaunch Nested.threadLaunchWithPutBlock Nested.threadLaunchWith
  simp only [Nested.threadLaunch, k2ThreadBody_selfPut.2, Scale.threadLaunch,
    k2Threads_eq_selfPut r pid t, k2Args_threadAgent r.val pid.val t, ↓reduceIte, Option.map_some]
  congr 1
  fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl'

/-- Exact `PutBlockCut.elems` for `THREADS = 2`, FP16 chunk size `c = 8`, `N = 16`. -/
theorem k2_putBlock_elems :
    PutBlockCut.elems 2 8 16 0 = [0, 1, 2, 3, 4, 5, 6, 7] ∧
    PutBlockCut.elems 2 8 16 1 = [8, 9, 10, 11, 12, 13, 14, 15] := by
  decide

private theorem k2_putBlock_elems_get (t : Fin 2) (j : Fin 8) :
    (PutBlockCut.elems 2 8 16 t.val)[j.val]? = some (t.val * 8 + j.val) := by
  fin_cases t <;> fin_cases j <;> decide

private theorem k2_putBlock_elems_len (t : Fin 2) :
    (PutBlockCut.elems 2 8 16 t.val).length = 8 := by
  fin_cases t <;> decide

private theorem k2ActiveNames_clear (r pid t : Nat) :
    PutCut.clear (k2ActiveNames r pid t) = k2ActiveNames r pid t := by
  rfl

/-- Exact `Cursor.putBlockPlan` on `k2SyncArrCur` (with `k2PutStmt` arguments) for every active CTA
`pid < 2`: succeeds with `src = agAddr r (r * 16)`, `dst = agAddr peer (r * 16)`, `size = 16`, `c = 8`. -/
private theorem k2_putBlockPlan_active (r : Fin 3) (pid : Fin 2) (t : Fin 2) :
    let args := match k2PutStmt with | .invoke _ xs => xs | _ => []
    (k2SyncArrCur r.val pid.val t.val).putBlockPlan (k2Thread r.val pid.val t.val) args =
      .ok (⟨agAddr r.val (r.val * 16), agAddr ((r.val + pid.val + 1) % 3) (r.val * 16), 16⟩, 8) := by
  fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl'

/-- **Negative Control 1 (Front-End Self-Put Refusal, `DISPATCH_BLOCK_NUM = 3`):**
On verbatim `K2AllGather.program` bound with `DISPATCH_BLOCK_NUM = 3`, CTA `pid = 2` computes
`peer = (r + 2 + 1) % 3 = r` (self-put), and `Cursor.putBlockPlan` / `Cursor.resolveCutWithPutBlock`
refuses the self-overlap with `"put_block ranges are not disjoint"`; consequently the initial segment
of `(k2RawLaunch 3 w)` for every thread of CTA `pid = 2` fails (`run σ = none`). -/
private theorem k2RawLaunch_program_repaired (w : CellWrites) (r : Fin 3) (pid : Fin 3) (t : Fin 2) :
    (k2RawLaunch 2 w).program (k2Thread r.val pid.val t.val) =
      Nested.programWithPutBlock (k2Args r.val pid.val t.val).worker k2SigRegion := by
  unfold k2RawLaunch Nested.threadLaunchWithPutBlock Nested.threadLaunchWith
  simp only [k2Threads_eq_repaired r pid t, k2Args_threadAgent r.val pid.val t, ↓reduceIte]
  rfl

private theorem k2RawLaunch_program_missingPeer (w : CellWrites) (r : Fin 3) (pid : Fin 3) (t : Fin 2) :
    (k2RawLaunch 1 w).program (k2Thread r.val pid.val t.val) =
      Nested.programWithPutBlock (k2Args r.val pid.val t.val).worker k2SigRegion := by
  unfold k2RawLaunch Nested.threadLaunchWithPutBlock Nested.threadLaunchWith
  simp only [k2Threads_eq_missingPeer r pid t, k2Args_threadAgent r.val pid.val t, ↓reduceIte]
  rfl

private theorem k2RawLaunch_program_selfPut (w : CellWrites) (r : Fin 3) (pid : Fin 3) (t : Fin 2) :
    (k2RawLaunch 3 w).program (k2Thread r.val pid.val t.val) =
      Nested.programWithPutBlock (k2Args r.val pid.val t.val).worker k2SigRegion := by
  unfold k2RawLaunch Nested.threadLaunchWithPutBlock Nested.threadLaunchWith
  simp only [k2Threads_eq_selfPut r pid t, k2Args_threadAgent r.val pid.val t, ↓reduceIte]
  rfl

/-- Generic empty-local-prefix step lemma for `Nested.programWithPutBlock`: when `p.pending = none`,
`p.code = []`, and `p.cutAfterWithPutBlock` resolves to `.ok nxt`, the segment has empty read/write
footprints, leaves memory untouched, and `next` returns `nxt` for every state `σ`. -/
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
    unfold Nested.walkWithPutBlock Nested.walkWith
    rw [hflat]; rfl
  have heff : (p.effect ctx).run (p.frame σ) = .ok (p.frame σ) := by
    unfold Cursor.effect Cursor.localPrefix
    rw [hflat, hp, hcode]; rfl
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
      unfold Cursor.cutAfterWithPutBlock Cursor.cutAfterWith
      rw [hrr]; rfl
    rw [heq]; exact hcutσ
  refine ⟨?_, ?_, ?_, ?_⟩
  · show (Nested.walkWithPutBlock ctx layout p).reads (p.frame σ) = ∅
    rw [hwalk]
    simp only [Nested.flatWith, Cursor.checkedEffectWith,
      Fx.seq, Fx.cond, Cursor.effect, Cursor.localPrefix, hp, hcode,
      Macro.anyNestedList, Bool.false_eq_true, ↓reduceIte,
      LocalWord.writeback, Fx.ok, stmtsFx, Bind.bind, Except.bind, Set.empty_union, Set.union_empty]
    cases p.cutAfterWith Cursor.resolveCutWithPutBlock ctx layout (p.frame σ) <;> simp
  · show (Nested.walkWithPutBlock ctx layout p).writes (p.frame σ) = ∅
    rw [hwalk]
    simp only [Nested.flatWith, Cursor.checkedEffectWith,
      Fx.seq, Fx.cond, Cursor.effect, Cursor.localPrefix, hp, hcode,
      Macro.anyNestedList, Bool.false_eq_true, ↓reduceIte,
      LocalWord.writeback, Fx.ok, stmtsFx, Bind.bind, Except.bind, Set.empty_union, Set.union_empty]
    cases p.cutAfterWith Cursor.resolveCutWithPutBlock ctx layout (p.frame σ) <;> simp
  · show (Prod.fst <$> (Nested.walkWithPutBlock ctx layout p).run (p.frame σ)).toOption.map (·.memory) = some σ
    rw [hwr]; rfl
  · show ((Nested.walkWithPutBlock ctx layout p).run (p.frame σ) >>= fun fr =>
      (Nested.resume p fr.2).cutAfterWithPutBlock ctx layout fr.1).toOption.getD .finish = nxt
    rw [hwr]
    simp only [Bind.bind, Except.bind, hresCut]
    rfl

private theorem putBlockPlan_selfPut_abstract (q : Cursor) (a : Agent) (r : Fin 3)
    (hsz : q.putBlockSize (some (.binary .mul (.integer 1) (.integer 16))) = .ok 16)
    (hrange : PutCut.range (q.frame (.single default))
      (.call `T.address_of [.pos (.index `ag_buffer
        [.atIndex (.binary .mul (.ident `rank) (.integer 1)), .atIndex (.integer 0)])]) 16 =
      .ok ⟨agAddr r.val (r.val * 16), [⟨16, 1⟩], .fp16, Bool.false⟩)
    (hpe : q.peArg (some (.ident `peer)) = .ok (some r.val))
    (hs0 : MemCut.peer a q.names (agAddr r.val (r.val * 16)) none = .ok (agAddr r.val (r.val * 16)))
    (hd0 : MemCut.peer a q.names (agAddr r.val (r.val * 16)) (some r.val) = .ok (agAddr r.val (r.val * 16))) :
    let args := match k2PutStmt with | .invoke _ xs => xs | _ => []
    q.putBlockPlan a args = .error "put_block ranges are not disjoint" := by
  have hdisj : ∀ p : Addr, PutCut.disjoint p p 16 = Bool.false := by
    intro p; simp [PutCut.disjoint]
  have hmod : (agAddr r.val (r.val * 16)).offset % 8 = 0 := by
    simp only [agAddr]; omega
  dsimp only [k2PutStmt]
  unfold Cursor.putBlockPlan
  change (do
    let n ← q.putBlockSize (some (.binary .mul (.integer 1) (.integer 16)))
    unless 0 < n do throw "put_block size must be positive"
    let s ← PutCut.range (q.frame (.single default))
      (.call `T.address_of [.pos (.index `ag_buffer
        [.atIndex (.binary .mul (.ident `rank) (.integer 1)), .atIndex (.integer 0)])]) n
    let d ← PutCut.range (q.frame (.single default))
      (.call `T.address_of [.pos (.index `ag_buffer
        [.atIndex (.binary .mul (.ident `rank) (.integer 1)), .atIndex (.integer 0)])]) n
    unless decide (s.dtype = d.dtype) && s.int64 == d.int64 do
      throw "put_block source and destination dtypes differ"
    let some c := PutVec.chunk s.dtype s.int64 | throw "unsupported put_block dtype"
    let s0 ← MemCut.peer a q.names s.base none
    let pe ← q.peArg (some (.ident `peer))
    if pe == some (-1) && !Bool.false then throw "non-literal peer -1"
    let d0 ← MemCut.peer a q.names d.base pe
    unless s0.offset % c = 0 && d0.offset % c = 0 do throw "put_block range is not 16-byte aligned"
    unless PutCut.disjoint s0 d0 n do throw "put_block ranges are not disjoint"
    return (PutCut.Plan.mk s0 d0 n, c)) = .error "put_block ranges are not disjoint"
  rw [hsz]
  simp only [Bind.bind, Except.bind, Pure.pure, Except.pure, show (0 : Nat) < 16 by decide, ↓reduceIte,
    hrange, PutVec.chunk, hs0, hpe, hd0, hmod, hdisj]
  have hne : (some (r.val : Int) == some (-1)) = Bool.false := by fin_cases r <;> decide
  simp [hne]

/-- Exact `putBlockPlan` refusal for self-put (`DISPATCH_BLOCK_NUM = 3`, `pid = 2`, `peer = r`). -/
private theorem k2_putBlockPlan_selfPut (r : Fin 3) (t : Fin 2) :
    let args := match k2PutStmt with | .invoke _ xs => xs | _ => []
    (k2SyncArrCur r.val 2 t.val).putBlockPlan (k2Thread r.val 2 t.val) args =
      .error "put_block ranges are not disjoint" :=
  putBlockPlan_selfPut_abstract (k2SyncArrCur r.val 2 t.val) (k2Thread r.val 2 t.val) r
    (by fin_cases r <;> fin_cases t <;> rfl')
    (by fin_cases r <;> fin_cases t <;> rfl')
    (by fin_cases r <;> fin_cases t <;> rfl')
    (by fin_cases r <;> fin_cases t <;> rfl')
    (by fin_cases r <;> fin_cases t <;> rfl')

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

/-- Step one pure variable assignment `n = v` (not a call, `evalReads = ∅`, `eval = .ok (.integer z)`). -/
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

/-- Exact evaluation of `Nested.walkWithPutBlock` on `k2InitCur d r pid t` when `pid < d` (`d ≤ 3`):
empty read/write footprints, and returns `(activeFrame, [put, sync, stBranch])` mapped over
`resolveCutWithPutBlock`. -/
private theorem k2_init_walk_active {d : Nat} (r : Fin 3) (pid : Fin 3) (t : Fin 2)
    (hpd : pid.val < d) (hd : d ≤ 3) (σ : DistState) :
    let ctx := (k2Args r.val pid.val t.val).worker
    let p := k2InitCur d r.val pid.val t.val
    let W := Nested.walkWithPutBlock ctx k2SigRegion p
    W.reads (p.frame σ) = ∅ ∧
    W.writes (p.frame σ) = ∅ ∧
    W.run (p.frame σ) =
      (fun _ => ((k2SyncArrCur r.val pid.val t.val).frame σ, [k2PutStmt, k2SyncStmt, k2StBranchStmt])) <$>
        ((k2SyncArrCur r.val pid.val t.val).resolveCutWithPutBlock k2PutStmt
          (k2Thread r.val pid.val t.val) k2SigRegion) := by
  intro ctx p W
  have hnested : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.true := rfl
  have hW : W = .seq (LocalWord.writeback ctx none)
      (.seq (stmtFx ctx (.assign (.variable SyncCut.threadsName) (.integer 2)))
        (.seq (stmtFx ctx (.assign (.variable MemCut.ranksName) (.integer 3)))
          (.seq (stmtFx ctx (.assign (.variable `rank) (.integer r.val)))
            (.seq (stmtFx ctx (.assign (.variable `world_size) (.integer 3)))
              (.seq (stmtFx ctx (.assign (.variable `tx) (.integer t.val)))
                (.cond (Expr.eval · (.binary .lt (.ident `pid) (.integer d)))
                  (Expr.evalReads · (.binary .lt (.ident `pid) (.integer d)))
                  (fun
                    | .boolean Bool.true =>
                      .seq (stmtFx ctx (.assign (.variable `peer)
                        (.binary .mod (.binary .add (.binary .add (.ident `rank) (.ident `pid)) (.integer 1))
                          (.ident `world_size))))
                        (.leaf (Nested.checkWith Cursor.resolveCutWithPutBlock ctx k2SigRegion p
                          [k2PutStmt, k2SyncStmt, k2StBranchStmt]) [k2PutStmt, k2SyncStmt, k2StBranchStmt])
                    | .boolean Bool.false =>
                      .leaf (Nested.checkWith Cursor.resolveCutWithPutBlock ctx k2SigRegion p []) []
                    | _ => .fail "expected a boolean condition"))))))) := by
    unfold W Nested.walkWithPutBlock Nested.walkWith
    rw [hnested]
    rfl
  rw [hW]
  -- Step through the 6 pure scalar assignments and the `pid < d` branch
  let f0 := p.frame σ
  let f1 : Expr.Frame := { f0 with names := (SyncCut.threadsName, .integer 2) :: f0.names }
  let f2 : Expr.Frame := { f1 with names := (MemCut.ranksName, .integer 3) :: f1.names }
  let f3 : Expr.Frame := { f2 with names := (`rank, .integer r.val) :: f2.names }
  let f4 : Expr.Frame := { f3 with names := (`world_size, .integer 3) :: f3.names }
  let f5 : Expr.Frame := { f4 with names := (`tx, .integer t.val) :: f4.names }
  let f6 : Expr.Frame := (k2SyncArrCur r.val pid.val t.val).frame σ
  have h0 := walk_seq_eval (A := LocalWord.writeback ctx none) (f := f0) (g := f0) rfl rfl rfl
  have hs1 := stmtFx_var_int (ctx := ctx) (f := f0) (n := SyncCut.threadsName) (v := .integer 2) (z := 2)
    (fun _ _ h => by cases h) (by fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl') rfl
  have hs2 := stmtFx_var_int (ctx := ctx) (f := f1) (n := MemCut.ranksName) (v := .integer 3) (z := 3)
    (fun _ _ h => by cases h) (by fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl') rfl
  have hs3 := stmtFx_var_int (ctx := ctx) (f := f2) (n := `rank) (v := .integer r.val) (z := r.val)
    (fun _ _ h => by cases h) (by fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl') rfl
  have hs4 := stmtFx_var_int (ctx := ctx) (f := f3) (n := `world_size) (v := .integer 3) (z := 3)
    (fun _ _ h => by cases h) (by fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl') rfl
  have hs5 := stmtFx_var_int (ctx := ctx) (f := f4) (n := `tx) (v := .integer t.val) (z := t.val)
    (fun _ _ h => by cases h) (by fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl') rfl
  have hbr : Expr.eval f5 (.binary .lt (.ident `pid) (.integer d)) = .ok (.boolean Bool.true) := by
    have hdCases : d = 1 ∨ d = 2 ∨ d = 3 := by omega
    rcases hdCases with rfl | rfl | rfl <;> fin_cases r <;> fin_cases pid <;> fin_cases t <;>
      first | (dsimp at hpd; omega) | rfl'
  have hbrR : Expr.evalReads f5 (.binary .lt (.ident `pid) (.integer d)) = ∅ := by
    simp [Expr.evalReads]
  have hs6 := stmtFx_var_int (ctx := ctx) (f := f5) (n := `peer)
    (v := .binary .mod (.binary .add (.binary .add (.ident `rank) (.ident `pid)) (.integer 1))
      (.ident `world_size))
    (z := ((r.val + pid.val + 1) % 3 : Nat))
    (fun _ _ h => by cases h) (by fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl') (by simp [Expr.evalReads])
  have hf6 : { f5 with names := (`peer, .integer ((r.val + pid.val + 1) % 3 : Nat)) :: f5.names } = f6 := rfl
  have h1 := walk_seq_eval hs1.2.2 hs1.1 hs1.2.1
  have h2 := walk_seq_eval hs2.2.2 hs2.1 hs2.2.1
  have h3 := walk_seq_eval hs3.2.2 hs3.1 hs3.2.1
  have h4 := walk_seq_eval hs4.2.2 hs4.1 hs4.2.1
  have h5 := walk_seq_eval hs5.2.2 hs5.1 hs5.2.1
  have hc := walk_cond_eval (g := (Expr.eval · (.binary .lt (.ident `pid) (.integer d))))
    (G := (Expr.evalReads · (.binary .lt (.ident `pid) (.integer d)))) hbr hbrR
  have h6 := walk_seq_eval (hf6 ▸ hs6.2.2) hs6.1 hs6.2.1
  have hl := walk_leaf_eval (chk := Nested.checkWith Cursor.resolveCutWithPutBlock ctx k2SigRegion p
    [k2PutStmt, k2SyncStmt, k2StBranchStmt]) (r := [k2PutStmt, k2SyncStmt, k2StBranchStmt]) (f := f6)
  have hchk : Nested.checkWith Cursor.resolveCutWithPutBlock ctx k2SigRegion p
      [k2PutStmt, k2SyncStmt, k2StBranchStmt] f6 =
      (fun _ => ()) <$> (k2SyncArrCur r.val pid.val t.val).resolveCutWithPutBlock k2PutStmt
        (k2Thread r.val pid.val t.val) k2SigRegion := by
    unfold Nested.checkWith Cursor.cutAfterWith
    have hrr : (Nested.resume p [k2PutStmt, k2SyncStmt, k2StBranchStmt]).rest =
        [k2PutStmt, k2SyncStmt, k2StBranchStmt] := rfl
    have hterm : (Nested.resume p [k2PutStmt, k2SyncStmt, k2StBranchStmt]).terminal = none := rfl
    have hctxA : ctx.agent = k2Thread r.val pid.val t.val := k2Args_threadAgent r.val pid.val t
    rw [hterm, hrr, hctxA]
    rfl
  refine ⟨?_, ?_, ?_⟩
  · rw [(h0 _).1, (h1 _).1, (h2 _).1, (h3 _).1, (h4 _).1, (h5 _).1, (hc _).1, (h6 _).1, hl.1]
  · rw [(h0 _).2.1, (h1 _).2.1, (h2 _).2.1, (h3 _).2.1, (h4 _).2.1, (h5 _).2.1, (hc _).2.1, (h6 _).2.1, hl.2.1]
  · rw [(h0 _).2.2, (h1 _).2.2, (h2 _).2.2, (h3 _).2.2, (h4 _).2.2, (h5 _).2.2, (hc _).2.2, (h6 _).2.2, hl.2.2, hchk]
    cases (k2SyncArrCur r.val pid.val t.val).resolveCutWithPutBlock k2PutStmt
      (k2Thread r.val pid.val t.val) k2SigRegion <;> rfl

/-- Exact evaluation of `Nested.walkWithPutBlock` on `k2InitCur d r pid t` when `d ≤ pid` (`d ≤ 3`):
empty read/write footprints, and returns `.ok (midFrame, [])` (finishing immediately). -/
private theorem k2_init_walk_inactive {d : Nat} (r : Fin 3) (pid : Fin 3) (t : Fin 2)
    (hpd : d ≤ pid.val) (hd : d ≤ 3) (σ : DistState) :
    let ctx := (k2Args r.val pid.val t.val).worker
    let p := k2InitCur d r.val pid.val t.val
    let W := Nested.walkWithPutBlock ctx k2SigRegion p
    W.reads (p.frame σ) = ∅ ∧
    W.writes (p.frame σ) = ∅ ∧
    ∃ g, g.memory = σ ∧ W.run (p.frame σ) = .ok (g, []) := by
  intro ctx p W
  have hnested : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.true := rfl
  have hW : W = .seq (LocalWord.writeback ctx none)
      (.seq (stmtFx ctx (.assign (.variable SyncCut.threadsName) (.integer 2)))
        (.seq (stmtFx ctx (.assign (.variable MemCut.ranksName) (.integer 3)))
          (.seq (stmtFx ctx (.assign (.variable `rank) (.integer r.val)))
            (.seq (stmtFx ctx (.assign (.variable `world_size) (.integer 3)))
              (.seq (stmtFx ctx (.assign (.variable `tx) (.integer t.val)))
                (.cond (Expr.eval · (.binary .lt (.ident `pid) (.integer d)))
                  (Expr.evalReads · (.binary .lt (.ident `pid) (.integer d)))
                  (fun
                    | .boolean Bool.true =>
                      .seq (stmtFx ctx (.assign (.variable `peer)
                        (.binary .mod (.binary .add (.binary .add (.ident `rank) (.ident `pid)) (.integer 1))
                          (.ident `world_size))))
                        (.leaf (Nested.checkWith Cursor.resolveCutWithPutBlock ctx k2SigRegion p
                          [k2PutStmt, k2SyncStmt, k2StBranchStmt]) [k2PutStmt, k2SyncStmt, k2StBranchStmt])
                    | .boolean Bool.false =>
                      .leaf (Nested.checkWith Cursor.resolveCutWithPutBlock ctx k2SigRegion p []) []
                    | _ => .fail "expected a boolean condition"))))))) := by
    unfold W Nested.walkWithPutBlock Nested.walkWith
    rw [hnested]
    rfl
  rw [hW]
  let f0 := p.frame σ
  let f1 : Expr.Frame := { f0 with names := (SyncCut.threadsName, .integer 2) :: f0.names }
  let f2 : Expr.Frame := { f1 with names := (MemCut.ranksName, .integer 3) :: f1.names }
  let f3 : Expr.Frame := { f2 with names := (`rank, .integer r.val) :: f2.names }
  let f4 : Expr.Frame := { f3 with names := (`world_size, .integer 3) :: f3.names }
  let f5 : Expr.Frame := { f4 with names := (`tx, .integer t.val) :: f4.names }
  have h0 := walk_seq_eval (A := LocalWord.writeback ctx none) (f := f0) (g := f0) rfl rfl rfl
  have hs1 := stmtFx_var_int (ctx := ctx) (f := f0) (n := SyncCut.threadsName) (v := .integer 2) (z := 2)
    (fun _ _ h => by cases h) (by fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl') rfl
  have hs2 := stmtFx_var_int (ctx := ctx) (f := f1) (n := MemCut.ranksName) (v := .integer 3) (z := 3)
    (fun _ _ h => by cases h) (by fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl') rfl
  have hs3 := stmtFx_var_int (ctx := ctx) (f := f2) (n := `rank) (v := .integer r.val) (z := r.val)
    (fun _ _ h => by cases h) (by fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl') rfl
  have hs4 := stmtFx_var_int (ctx := ctx) (f := f3) (n := `world_size) (v := .integer 3) (z := 3)
    (fun _ _ h => by cases h) (by fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl') rfl
  have hs5 := stmtFx_var_int (ctx := ctx) (f := f4) (n := `tx) (v := .integer t.val) (z := t.val)
    (fun _ _ h => by cases h) (by fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl') rfl
  have hbr : Expr.eval f5 (.binary .lt (.ident `pid) (.integer d)) = .ok (.boolean Bool.false) := by
    have hdCases : d = 0 ∨ d = 1 ∨ d = 2 ∨ d = 3 := by omega
    rcases hdCases with rfl | rfl | rfl | rfl <;> fin_cases r <;> fin_cases pid <;> fin_cases t <;>
      first | (dsimp at hpd; omega) | rfl'
  have hbrR : Expr.evalReads f5 (.binary .lt (.ident `pid) (.integer d)) = ∅ := by
    simp [Expr.evalReads]
  have h1 := walk_seq_eval hs1.2.2 hs1.1 hs1.2.1
  have h2 := walk_seq_eval hs2.2.2 hs2.1 hs2.2.1
  have h3 := walk_seq_eval hs3.2.2 hs3.1 hs3.2.1
  have h4 := walk_seq_eval hs4.2.2 hs4.1 hs4.2.1
  have h5 := walk_seq_eval hs5.2.2 hs5.1 hs5.2.1
  have hc := walk_cond_eval (g := (Expr.eval · (.binary .lt (.ident `pid) (.integer d))))
    (G := (Expr.evalReads · (.binary .lt (.ident `pid) (.integer d)))) hbr hbrR
  have hl := walk_leaf_eval (chk := Nested.checkWith Cursor.resolveCutWithPutBlock ctx k2SigRegion p [])
    (r := []) (f := f5)
  refine ⟨?_, ?_, f5, rfl, ?_⟩
  · rw [(h0 _).1, (h1 _).1, (h2 _).1, (h3 _).1, (h4 _).1, (h5 _).1, (hc _).1, hl.1]
  · rw [(h0 _).2.1, (h1 _).2.1, (h2 _).2.1, (h3 _).2.1, (h4 _).2.1, (h5 _).2.1, (hc _).2.1, hl.2.1]
  · rw [(h0 _).2.2, (h1 _).2.2, (h2 _).2.2, (h3 _).2.2, (h4 _).2.2, (h5 _).2.2, (hc _).2.2, hl.2.2]; rfl

/-- Exact `resolveCutWithPutBlock` for `k2PutStmt` on an active CTA (`pid < 2`) at ANY load step
`2 * j` (`j : Fin 8`), parametric in `j`. -/
private theorem k2_resolvePut_load (r : Fin 3) (pid : Fin 2) (t : Fin 2) (j : Fin 8)
    (q : Cursor) (hqDone : q.putDone = k2SyncArrCur r.val pid.val t.val)
    (hth : SyncCut.threadsOf q.names = .ok 2)
    (hstep : PutCut.stepOf q.names = .ok (2 * j.val))
    (hnext : ∀ k v, q.putNext k2PutStmt k v = k2PutCur r.val pid.val t.val k v) :
    q.resolveCutWithPutBlock k2PutStmt (k2Thread r.val pid.val t.val) k2SigRegion =
      .ok (.emitGroup
        ⟨k2Thread r.val pid.val t.val,
         .access .load (agAddr r.val (r.val * 16 + (t.val * 8 + j.val))) .plain,
         .noValue⟩ []
        (PutCut.loadResult fun val => k2PutCur r.val pid.val t.val (2 * j.val + 1) val)) := by
  unfold Cursor.resolveCutWithPutBlock Cursor.resolvePutBlock
  have hplan := k2_putBlockPlan_active r pid t
  dsimp only [k2PutStmt, k2Thread, bind, Except.bind] at hplan ⊢
  rw [hth]
  have htlt : t.val < 2 := t.isLt
  simp only [htlt, ↓reduceIte, hqDone, hplan, hstep, Pure.pure, Except.pure]
  unfold PutBlockCut.step
  have hdiv : 2 * j.val / 2 = j.val := by omega
  have hmod : 2 * j.val % 2 = 0 := by omega
  rw [hdiv, k2_putBlock_elems_get t j]
  dsimp only
  rw [PutBlockCut.row_args]
  simp only [hmod, ↓reduceIte, PutCut.shift, agAddr, Pure.pure, Except.pure]
  congr 1
  congr 1
  funext val
  cases val with
  | nil => simp [PutCut.loadResult]
  | cons x xs =>
    cases xs with
    | cons _ _ => simp [PutCut.loadResult]
    | nil =>
      cases x with
      | none => simp [PutCut.loadResult]
      | some c =>
        unfold PutCut.loadResult
        dsimp only
        cases PutCut.toScalar c with
        | none => rfl
        | some s =>
          dsimp only
          rw [show q.putNext (Statement.invoke `T.put_block _) (2 * j.val + 1) (some s) =
            k2PutCur r.val pid.val t.val (2 * j.val + 1) (some s) from hnext (2 * j.val + 1) (some s)]

private theorem k2_resolvePut_store_abstract (r : Fin 3) (pid : Fin 2) (t : Fin 2) (j : Fin 8)
    (v : Expr.Scalar) (c : MemCell) (hc : PutCut.ofScalar v = some c)
    (q : Cursor)
    (hpd : q.putDone = k2SyncArrCur r.val pid.val t.val)
    (hth : SyncCut.threadsOf q.names = .ok 2)
    (hstep : PutCut.stepOf q.names = .ok (2 * j.val + 1))
    (hval : q.names.lookup PutCut.valueName = some v)
    (hnext : q.putNext k2PutStmt (2 * j.val + 2) none = k2PutCur r.val pid.val t.val (2 * j.val + 2) none) :
    q.resolveCutWithPutBlock k2PutStmt (k2Thread r.val pid.val t.val) k2SigRegion =
      .ok (.emitGroup
        ⟨k2Thread r.val pid.val t.val,
         .access .store (agAddr ((r.val + pid.val + 1) % 3) (r.val * 16 + (t.val * 8 + j.val))) .plain,
         .store c⟩ []
        fun _ => .ok (if j.val + 1 < 8 then k2PutCur r.val pid.val t.val (2 * j.val + 2) none
          else k2SyncArrCur r.val pid.val t.val)) := by
  unfold Cursor.resolveCutWithPutBlock Cursor.resolvePutBlock
  have hplan := k2_putBlockPlan_active r pid t
  dsimp only [k2PutStmt, k2Thread, bind, Except.bind] at hplan hnext ⊢
  rw [hth]
  have htlt : t.val < 2 := t.isLt
  simp only [htlt, ↓reduceIte, hpd, hplan, hstep, hval, Pure.pure, Except.pure]
  unfold PutBlockCut.step
  have hdiv : (2 * j.val + 1) / 2 = j.val := by omega
  have hmod : (2 * j.val + 1) % 2 = 1 := by omega
  rw [hdiv, k2_putBlock_elems_get t j]
  dsimp only
  rw [PutBlockCut.row_args]
  simp only [hmod, show (1 : Nat) ≠ 0 by decide, ↓reduceIte, hc, PutCut.shift, agAddr,
    k2_putBlock_elems_len t, Pure.pure, Except.pure, show 2 * j.val + 1 + 1 = 2 * j.val + 2 by omega, hnext]

/-- Exact `resolveCutWithPutBlock` for `k2PutStmt` on an active CTA (`pid < 2`) at ANY store step
`2 * j + 1` (`j : Fin 8`) with ANY cell `c` (`PutCut.ofScalar v = some c`). -/
private theorem k2_resolvePut_store (r : Fin 3) (pid : Fin 2) (t : Fin 2) (j : Fin 8)
    (v : Expr.Scalar) (c : MemCell) (hc : PutCut.ofScalar v = some c) :
    ({ k2PutCur r.val pid.val t.val (2 * j.val + 1) (some v) with
        todo := [k2SyncStmt, k2StBranchStmt] } : Cursor).resolveCutWithPutBlock
        k2PutStmt (k2Thread r.val pid.val t.val) k2SigRegion =
      .ok (.emitGroup
        ⟨k2Thread r.val pid.val t.val,
         .access .store (agAddr ((r.val + pid.val + 1) % 3) (r.val * 16 + (t.val * 8 + j.val))) .plain,
         .store c⟩ []
        fun _ => .ok (if j.val + 1 < 8 then k2PutCur r.val pid.val t.val (2 * j.val + 2) none
          else k2SyncArrCur r.val pid.val t.val)) :=
  k2_resolvePut_store_abstract r pid t j v c hc
    { k2PutCur r.val pid.val t.val (2 * j.val + 1) (some v) with todo := [k2SyncStmt, k2StBranchStmt] }
    (by simp only [Cursor.putDone, k2PutCur, PutCut.clear_bind, k2ActiveNames_clear, k2SyncArrCur])
    (by
      simp only [k2PutCur, PutCut.bind, SyncCut.threadsOf, List.lookup]
      have hne1 : (SyncCut.threadsName == PutCut.stepName) = Bool.false := by decide
      have hne2 : (SyncCut.threadsName == PutCut.valueName) = Bool.false := by decide
      rw [hne1, hne2]
      fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl)
    (PutCut.stepOf_bind (2 * j.val + 1) (some v) (k2ActiveNames r.val pid.val t.val))
    (PutCut.lookup_value_bind (2 * j.val + 1) v (k2ActiveNames r.val pid.val t.val))
    (by simp only [Cursor.putNext, k2PutCur, PutCut.clear_bind, k2ActiveNames_clear])

/-- Stage 0 (active CTA, `pid < d`, `d ≤ 2`): `k2InitCur` has empty segment footprints and emits
the first `T.put_block` load of element `t * 8 + 0`. -/
private theorem k2_stage_init_active {d : Nat} (hd : d ≤ 2) (r : Fin 3) (pid : Fin 3) (t : Fin 2)
    (hpd : pid.val < d) (σ : DistState) :
    let prog := Nested.programWithPutBlock (k2Args r.val pid.val t.val).worker k2SigRegion
    let p := k2InitCur d r.val pid.val t.val
    (prog.segment (.ok p)).reads σ = ∅ ∧
    (prog.segment (.ok p)).writes σ = ∅ ∧
    (prog.segment (.ok p)).run σ = some σ ∧
    prog.next (.ok p) σ = .emitGroup
      ⟨k2Thread r.val pid.val t.val,
       .access .load (agAddr r.val (r.val * 16 + t.val * 8)) .plain,
       .noValue⟩ []
      (PutCut.loadResult fun val => k2PutCur r.val pid.val t.val 1 val) := by
  intro prog p
  have hpid2 : pid.val < 2 := by omega
  have hres := k2_resolvePut_load r ⟨pid.val, hpid2⟩ t ⟨0, by decide⟩
    (k2SyncArrCur r.val pid.val t.val)
    (by simp [Cursor.putDone, k2SyncArrCur, k2ActiveNames_clear])
    (by fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl)
    (by fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl)
    (fun k v => by simp [Cursor.putNext, k2SyncArrCur, k2PutCur, k2ActiveNames_clear])
  simp only [Nat.add_zero] at hres
  have hw := k2_init_walk_active r pid t hpd (by omega) σ
  have hcut : (Nested.resume p [k2PutStmt, k2SyncStmt, k2StBranchStmt]).cutAfterWithPutBlock
      (k2Args r.val pid.val t.val).worker k2SigRegion ((k2SyncArrCur r.val pid.val t.val).frame σ) =
      .ok (.emitGroup
        ⟨k2Thread r.val pid.val t.val,
         .access .load (agAddr r.val (r.val * 16 + t.val * 8)) .plain,
         .noValue⟩ []
        (PutCut.loadResult fun val => k2PutCur r.val pid.val t.val 1 val)) := by
    unfold Cursor.cutAfterWithPutBlock Cursor.cutAfterWith
    have hrr : (Nested.resume p [k2PutStmt, k2SyncStmt, k2StBranchStmt]).rest =
        [k2PutStmt, k2SyncStmt, k2StBranchStmt] := rfl
    have hterm : (Nested.resume p [k2PutStmt, k2SyncStmt, k2StBranchStmt]).terminal = none := rfl
    have hctxA : (k2Args r.val pid.val t.val).worker.agent = k2Thread r.val pid.val t.val :=
      k2Args_threadAgent r.val pid.val t
    rw [hterm, hrr, hctxA]
    exact hres
  refine ⟨hw.1, hw.2.1, ?_, ?_⟩
  · show (Prod.fst <$> (Nested.walkWithPutBlock _ _ p).run (p.frame σ)).toOption.map (·.memory) = some σ
    rw [hw.2.2, hres]; rfl
  · show ((Nested.walkWithPutBlock _ _ p).run (p.frame σ) >>= fun fr =>
      (Nested.resume p fr.2).cutAfterWithPutBlock _ _ fr.1).toOption.getD .finish = _
    rw [hw.2.2, hres]
    simp only [Functor.map, Except.map, Bind.bind, Except.bind, hcut]; rfl

/-- Stage 0 (inactive CTA, `d ≤ pid`, `d ≤ 2`): `k2InitCur` has empty segment footprints and finishes. -/
private theorem k2_stage_init_inactive {d : Nat} (hd : d ≤ 2) (r : Fin 3) (pid : Fin 3) (t : Fin 2)
    (hpd : d ≤ pid.val) (σ : DistState) :
    let prog := Nested.programWithPutBlock (k2Args r.val pid.val t.val).worker k2SigRegion
    let p := k2InitCur d r.val pid.val t.val
    (prog.segment (.ok p)).reads σ = ∅ ∧
    (prog.segment (.ok p)).writes σ = ∅ ∧
    (prog.segment (.ok p)).run σ = some σ ∧
    prog.next (.ok p) σ = .finish := by
  intro prog p
  obtain ⟨hr, hw, g, hgm, hrun⟩ := k2_init_walk_inactive r pid t hpd (by omega) σ
  refine ⟨hr, hw, ?_, ?_⟩
  · show (Prod.fst <$> (Nested.walkWithPutBlock _ _ p).run (p.frame σ)).toOption.map (·.memory) = some σ
    rw [hrun]; simp only [Functor.map, Except.map, Except.toOption, Option.map_some, hgm]
  · show ((Nested.walkWithPutBlock _ _ p).run (p.frame σ) >>= fun fr =>
      (Nested.resume p fr.2).cutAfterWithPutBlock _ _ fr.1).toOption.getD .finish = .finish
    rw [hrun]; rfl

/-- Stage `putLoad j` (`j : Fin 8`): `k2PutCur (2 * j) none` has empty footprints and emits load of `t*8+j`. -/
private theorem k2_stage_put_load (r : Fin 3) (pid : Fin 2) (t : Fin 2) (j : Fin 8) (σ : DistState) :
    let prog := Nested.programWithPutBlock (k2Args r.val pid.val t.val).worker k2SigRegion
    let p := k2PutCur r.val pid.val t.val (2 * j.val) none
    (prog.segment (.ok p)).reads σ = ∅ ∧
    (prog.segment (.ok p)).writes σ = ∅ ∧
    (prog.segment (.ok p)).run σ = some σ ∧
    prog.next (.ok p) σ = .emitGroup
      ⟨k2Thread r.val pid.val t.val,
       .access .load (agAddr r.val (r.val * 16 + (t.val * 8 + j.val))) .plain,
       .noValue⟩ []
      (PutCut.loadResult fun val => k2PutCur r.val pid.val t.val (2 * j.val + 1) val) := by
  refine nested_flat_empty_step rfl rfl ?_ σ
  unfold Cursor.cutAfterWithPutBlock Cursor.cutAfterWith
  have hctxA : (k2Args r.val pid.val t.val).worker.agent = k2Thread r.val pid.val t.val :=
    k2Args_threadAgent r.val pid.val t
  rw [hctxA]
  exact k2_resolvePut_load r pid t j
    { k2PutCur r.val pid.val t.val (2 * j.val) none with todo := [k2SyncStmt, k2StBranchStmt] }
    (by simp [Cursor.putDone, k2PutCur, PutCut.clear_bind, k2ActiveNames_clear, k2SyncArrCur])
    (by
      simp only [k2PutCur, PutCut.bind, SyncCut.threadsOf, List.lookup]
      have hne1 : (SyncCut.threadsName == PutCut.stepName) = Bool.false := by decide
      rw [hne1]
      fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl)
    (PutCut.stepOf_bind (2 * j.val) none (k2ActiveNames r.val pid.val t.val))
    (fun k v => by simp [Cursor.putNext, k2PutCur, PutCut.clear_bind, k2ActiveNames_clear])

/-- Stage `putStore j v` (`j : Fin 8`, `PutCut.ofScalar v = some c`): `k2PutCur (2*j+1) (some v)`
has empty footprints and emits store of `c` to `agAddr peer (r*16 + (t*8 + j))`. -/
private theorem k2_stage_put_store (r : Fin 3) (pid : Fin 2) (t : Fin 2) (j : Fin 8)
    (v : Expr.Scalar) (c : MemCell) (hc : PutCut.ofScalar v = some c) (σ : DistState) :
    let prog := Nested.programWithPutBlock (k2Args r.val pid.val t.val).worker k2SigRegion
    let p := k2PutCur r.val pid.val t.val (2 * j.val + 1) (some v)
    (prog.segment (.ok p)).reads σ = ∅ ∧
    (prog.segment (.ok p)).writes σ = ∅ ∧
    (prog.segment (.ok p)).run σ = some σ ∧
    prog.next (.ok p) σ = .emitGroup
      ⟨k2Thread r.val pid.val t.val,
       .access .store (agAddr ((r.val + pid.val + 1) % 3) (r.val * 16 + (t.val * 8 + j.val))) .plain,
       .store c⟩ []
      fun _ => .ok (if j.val + 1 < 8 then k2PutCur r.val pid.val t.val (2 * j.val + 2) none
        else k2SyncArrCur r.val pid.val t.val) := by
  refine nested_flat_empty_step rfl rfl ?_ σ
  unfold Cursor.cutAfterWithPutBlock Cursor.cutAfterWith
  have hctxA : (k2Args r.val pid.val t.val).worker.agent = k2Thread r.val pid.val t.val :=
    k2Args_threadAgent r.val pid.val t
  rw [hctxA]
  exact k2_resolvePut_store r pid t j v c hc

/-- Stage `syncArr`: `k2SyncArrCur` has empty footprints and emits `T.sync_threads()` arrival. -/
private theorem k2_stage_sync_arr (r : Fin 3) (pid : Fin 2) (t : Fin 2) (σ : DistState) :
    let prog := Nested.programWithPutBlock (k2Args r.val pid.val t.val).worker k2SigRegion
    let p := k2SyncArrCur r.val pid.val t.val
    (prog.segment (.ok p)).reads σ = ∅ ∧
    (prog.segment (.ok p)).writes σ = ∅ ∧
    (prog.segment (.ok p)).run σ = some σ ∧
    prog.next (.ok p) σ = .emitGroup
      ⟨k2Thread r.val pid.val t.val,
       .bump ⟨k2PhaseObj r.val pid.val, .add, 1, .atomic .cta .release⟩,
       .noValue⟩ []
      fun _ => .ok (k2SyncWaitCur r.val pid.val t.val) := by
  refine nested_flat_empty_step rfl rfl ?_ σ
  fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl'

/-- Stage `syncWait`: `k2SyncWaitCur` has empty footprints and emits `T.sync_threads()` return wait. -/
private theorem k2_stage_sync_wait (r : Fin 3) (pid : Fin 2) (t : Fin 2) (σ : DistState) :
    let prog := Nested.programWithPutBlock (k2Args r.val pid.val t.val).worker k2SigRegion
    let p := k2SyncWaitCur r.val pid.val t.val
    (prog.segment (.ok p)).reads σ = ∅ ∧
    (prog.segment (.ok p)).writes σ = ∅ ∧
    (prog.segment (.ok p)).run σ = some σ ∧
    prog.next (.ok p) σ = .emitGroup
      ⟨k2Thread r.val pid.val t.val,
       .wait (k2PhaseObj r.val pid.val) .ge 2 (.atomic .cta .acquire),
       .noValue⟩ []
      fun _ => .ok (k2AfterSyncCur r.val pid.val t.val) := by
  refine nested_flat_empty_step rfl rfl ?_ σ
  fin_cases r <;> fin_cases pid <;> fin_cases t <;> rfl'

/-- Stage `afterSync` (`t = 0`): evaluates `tx == 0` true and emits `T.st(signal_buffer[rank], 1,
scope="sys", sem="release", dst_pe=peer)` in counting view (`.of .nat 1`). -/
private theorem k2_stage_after_sync_t0 (r : Fin 3) (pid : Fin 2) (σ : DistState) :
    let prog := Nested.programWithPutBlock (k2Args r.val pid.val 0).worker k2SigRegion
    let p := k2AfterSyncCur r.val pid.val 0
    (prog.segment (.ok p)).reads σ = ∅ ∧
    (prog.segment (.ok p)).writes σ = ∅ ∧
    (prog.segment (.ok p)).run σ = some σ ∧
    prog.next (.ok p) σ = .emitGroup
      ⟨k2Thread r.val pid.val 0,
       .access .store (sigAddr ((r.val + pid.val + 1) % 3) r.val) (.atomic .sys .release),
       .store (.of .nat 1)⟩ []
      fun _ => .ok (k2DoneCur r.val pid.val 0) := by
  intro prog p
  let ctx := (k2Args r.val pid.val 0).worker
  have hnested : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.true := rfl
  have hW : Nested.walkWithPutBlock ctx k2SigRegion p =
      .seq (LocalWord.writeback ctx none)
        (.cond (Expr.eval · (.binary .eq (.ident `tx) (.integer 0)))
          (Expr.evalReads · (.binary .eq (.ident `tx) (.integer 0)))
          (fun
            | .boolean Bool.true =>
              .leaf (Nested.checkWith Cursor.resolveCutWithPutBlock ctx k2SigRegion p [k2StStmt]) [k2StStmt]
            | .boolean Bool.false =>
              .leaf (Nested.checkWith Cursor.resolveCutWithPutBlock ctx k2SigRegion p []) []
            | _ => .fail "expected a boolean condition")) := by
    unfold Nested.walkWithPutBlock Nested.walkWith
    rw [hnested]; rfl
  have hbr : Expr.eval (p.frame σ) (.binary .eq (.ident `tx) (.integer 0)) = .ok (.boolean Bool.true) := by
    fin_cases r <;> fin_cases pid <;> rfl'
  have hbrR : Expr.evalReads (p.frame σ) (.binary .eq (.ident `tx) (.integer 0)) = ∅ := by
    simp [Expr.evalReads]
  have hcut : (Nested.resume p [k2StStmt]).cutAfterWithPutBlock ctx k2SigRegion (p.frame σ) =
      .ok (.emitGroup
        ⟨k2Thread r.val pid.val 0,
         .access .store (sigAddr ((r.val + pid.val + 1) % 3) r.val) (.atomic .sys .release),
         .store (.of .nat 1)⟩ []
        fun _ => .ok (k2DoneCur r.val pid.val 0)) := by
    fin_cases r <;> fin_cases pid <;> rfl'
  have h0 := walk_seq_eval (A := LocalWord.writeback ctx none) (f := p.frame σ) (g := p.frame σ) rfl rfl rfl
  have hc := walk_cond_eval (g := (Expr.eval · (.binary .eq (.ident `tx) (.integer 0))))
    (G := (Expr.evalReads · (.binary .eq (.ident `tx) (.integer 0)))) hbr hbrR
  have hl := walk_leaf_eval (chk := Nested.checkWith Cursor.resolveCutWithPutBlock ctx k2SigRegion p [k2StStmt])
    (r := [k2StStmt]) (f := p.frame σ)
  have hrun : (Nested.walkWithPutBlock ctx k2SigRegion p).run (p.frame σ) = .ok (p.frame σ, [k2StStmt]) := by
    rw [hW, (h0 _).2.2, (hc _).2.2, hl.2.2]
    unfold Nested.checkWith
    change (fun _ => (p.frame σ, [k2StStmt])) <$>
      ((fun _ => ()) <$> (Nested.resume p [k2StStmt]).cutAfterWithPutBlock ctx k2SigRegion (p.frame σ)) = _
    rw [hcut]; rfl
  refine ⟨?_, ?_, ?_, ?_⟩
  · show (Nested.walkWithPutBlock ctx k2SigRegion p).reads (p.frame σ) = ∅
    rw [hW, (h0 _).1, (hc _).1, hl.1]
  · show (Nested.walkWithPutBlock ctx k2SigRegion p).writes (p.frame σ) = ∅
    rw [hW, (h0 _).2.1, (hc _).2.1, hl.2.1]
  · show (Prod.fst <$> (Nested.walkWithPutBlock ctx k2SigRegion p).run (p.frame σ)).toOption.map (·.memory) = some σ
    rw [hrun]; rfl
  · show ((Nested.walkWithPutBlock ctx k2SigRegion p).run (p.frame σ) >>= fun fr =>
      (Nested.resume p fr.2).cutAfterWithPutBlock ctx k2SigRegion fr.1).toOption.getD .finish = _
    rw [hrun]; dsimp only [Bind.bind, Except.bind]; rw [hcut]; rfl

/-- Stage `afterSync` (`t = 1`): evaluates `tx == 0` false and finishes cleanly. -/
private theorem k2_stage_after_sync_t1 (r : Fin 3) (pid : Fin 2) (σ : DistState) :
    let prog := Nested.programWithPutBlock (k2Args r.val pid.val 1).worker k2SigRegion
    let p := k2AfterSyncCur r.val pid.val 1
    (prog.segment (.ok p)).reads σ = ∅ ∧
    (prog.segment (.ok p)).writes σ = ∅ ∧
    (prog.segment (.ok p)).run σ = some σ ∧
    prog.next (.ok p) σ = .finish := by
  intro prog p
  let ctx := (k2Args r.val pid.val 1).worker
  have hnested : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.true := rfl
  have hW : Nested.walkWithPutBlock ctx k2SigRegion p =
      .seq (LocalWord.writeback ctx none)
        (.cond (Expr.eval · (.binary .eq (.ident `tx) (.integer 0)))
          (Expr.evalReads · (.binary .eq (.ident `tx) (.integer 0)))
          (fun
            | .boolean Bool.true =>
              .leaf (Nested.checkWith Cursor.resolveCutWithPutBlock ctx k2SigRegion p [k2StStmt]) [k2StStmt]
            | .boolean Bool.false =>
              .leaf (Nested.checkWith Cursor.resolveCutWithPutBlock ctx k2SigRegion p []) []
            | _ => .fail "expected a boolean condition")) := by
    unfold Nested.walkWithPutBlock Nested.walkWith
    rw [hnested]; rfl
  have hbr : Expr.eval (p.frame σ) (.binary .eq (.ident `tx) (.integer 0)) = .ok (.boolean Bool.false) := by
    fin_cases r <;> fin_cases pid <;> rfl'
  have hbrR : Expr.evalReads (p.frame σ) (.binary .eq (.ident `tx) (.integer 0)) = ∅ := by
    simp [Expr.evalReads]
  have h0 := walk_seq_eval (A := LocalWord.writeback ctx none) (f := p.frame σ) (g := p.frame σ) rfl rfl rfl
  have hc := walk_cond_eval (g := (Expr.eval · (.binary .eq (.ident `tx) (.integer 0))))
    (G := (Expr.evalReads · (.binary .eq (.ident `tx) (.integer 0)))) hbr hbrR
  have hl := walk_leaf_eval (chk := Nested.checkWith Cursor.resolveCutWithPutBlock ctx k2SigRegion p [])
    (r := []) (f := p.frame σ)
  have hrun : (Nested.walkWithPutBlock ctx k2SigRegion p).run (p.frame σ) = .ok (p.frame σ, []) := by
    rw [hW, (h0 _).2.2, (hc _).2.2, hl.2.2]; rfl
  refine ⟨?_, ?_, ?_, ?_⟩
  · show (Nested.walkWithPutBlock ctx k2SigRegion p).reads (p.frame σ) = ∅
    rw [hW, (h0 _).1, (hc _).1, hl.1]
  · show (Nested.walkWithPutBlock ctx k2SigRegion p).writes (p.frame σ) = ∅
    rw [hW, (h0 _).2.1, (hc _).2.1, hl.2.1]
  · show (Prod.fst <$> (Nested.walkWithPutBlock ctx k2SigRegion p).run (p.frame σ)).toOption.map (·.memory) = some σ
    rw [hrun]; rfl
  · show ((Nested.walkWithPutBlock ctx k2SigRegion p).run (p.frame σ) >>= fun fr =>
      (Nested.resume p fr.2).cutAfterWithPutBlock ctx k2SigRegion fr.1).toOption.getD .finish = .finish
    rw [hrun]; rfl

/-- Stage `done` (`t = 0`): `k2DoneCur` has empty footprints and finishes cleanly. -/
private theorem k2_stage_done (r : Fin 3) (pid : Fin 2) (σ : DistState) :
    let prog := Nested.programWithPutBlock (k2Args r.val pid.val 0).worker k2SigRegion
    let p := k2DoneCur r.val pid.val 0
    (prog.segment (.ok p)).reads σ = ∅ ∧
    (prog.segment (.ok p)).writes σ = ∅ ∧
    (prog.segment (.ok p)).run σ = some σ ∧
    prog.next (.ok p) σ = .finish :=
  nested_flat_empty_step rfl rfl rfl σ

private theorem resolvePutBlock_of_plan_error {q : Cursor} {a : Agent} {c : Cta} {g t B : Nat}
    {args : List Argument} {err : String}
    (ha : a = .thread c g t) (hth : SyncCut.threadsOf q.names = .ok B) (ht : t < B)
    (hplan : q.putDone.putBlockPlan a args = .error err) :
    q.resolveCutWithPutBlock (.invoke `T.put_block args) a k2SigRegion = .error err := by
  subst ha
  unfold Cursor.resolveCutWithPutBlock Cursor.resolvePutBlock
  dsimp only [bind, Except.bind]
  rw [hth]
  simp only [ht, ↓reduceIte, hplan, Pure.pure, Except.pure]

/-- **Negative Control 1 (Front-End Self-Put Refusal, `DISPATCH_BLOCK_NUM = 3`):**
On verbatim `K2AllGather.program` bound with `DISPATCH_BLOCK_NUM = 3`, CTA `pid = 2` computes
`peer = (r + 2 + 1) % 3 = r` (self-put), and `Cursor.putBlockPlan` / `Cursor.resolveCutWithPutBlock`
refuses the self-overlap with `"put_block ranges are not disjoint"`; consequently the initial segment
of `(k2RawLaunch 3 w)` for every thread of CTA `pid = 2` fails (`run σ = none`). -/
theorem k2_neg_self_put_refused (w : CellWrites) (r : Fin 3) (t : Fin 2) (σ : DistState) :
    let a := k2Thread r.val 2 t.val
    (k2SyncArrCur r.val 2 t.val).resolveCutWithPutBlock k2PutStmt a k2SigRegion =
      .error "put_block ranges are not disjoint" ∧
    (((k2RawLaunch 3 w).program a).segment (.ok (k2InitCur 3 r.val 2 t.val))).run σ = none := by
  dsimp only
  have hres : (k2SyncArrCur r.val 2 t.val).resolveCutWithPutBlock k2PutStmt
      (k2Thread r.val 2 t.val) k2SigRegion = .error "put_block ranges are not disjoint" := by
    have hpd : (k2SyncArrCur r.val 2 t.val).putDone = k2SyncArrCur r.val 2 t.val := by
      simp only [Cursor.putDone, k2SyncArrCur, k2ActiveNames_clear]
    exact resolvePutBlock_of_plan_error rfl
      (by fin_cases r <;> fin_cases t <;> rfl) t.isLt
      (hpd.symm ▸ k2_putBlockPlan_selfPut r t)
  refine ⟨hres, ?_⟩
  rw [k2RawLaunch_program_selfPut w r ⟨2, by decide⟩ t]
  have hw := (k2_init_walk_active (d := 3) r ⟨2, by decide⟩ t (by decide) (by decide) σ).2.2
  have hrun : (Nested.walkWithPutBlock (k2Args r.val 2 t.val).worker k2SigRegion
      (k2InitCur 3 r.val 2 t.val)).run ((k2InitCur 3 r.val 2 t.val).frame σ) =
      .error "put_block ranges are not disjoint" := by
    rw [hw, hres]; rfl
  show (Prod.fst <$> (Nested.walkWithPutBlock (k2Args r.val 2 t.val).worker k2SigRegion
      (k2InitCur 3 r.val 2 t.val)).run ((k2InitCur 3 r.val 2 t.val).frame σ)).toOption.map (·.memory) = none
  rw [hrun]; rfl

/-! ## 4. Structural `SoundLaunch` Fields (`localNext`, `footprints`, `pidLength`, `groups`, `ownActor`) -/

private theorem k2Threads_some_eq {d : Nat} (hd : d = 1 ∨ d = 2) {a : Agent} {arg : ScaleArgs}
    (h : k2Threads d a = some arg) :
    ∃ r : Fin 3, ∃ pid : Fin 3, ∃ t : Fin 2,
      a = k2Thread r.val pid.val t.val ∧ arg = k2Args r.val pid.val t.val := by
  cases a with
  | thread c g t =>
    cases c with | mk r pids =>
      cases pids with
      | nil => simp [k2Threads] at h
      | cons pid rest =>
        cases rest with
        | cons _ _ => simp [k2Threads] at h
        | nil =>
          cases g with
          | succ _ => simp [k2Threads] at h
          | zero =>
            simp only [k2Threads] at h
            by_cases hlt : r < 3 ∧ pid < 3 ∧ t < 2
            · simp only [hlt] at h
              rcases hlt with ⟨hr, hp, ht⟩
              refine ⟨⟨r, hr⟩, ⟨pid, hp⟩, ⟨t, ht⟩, rfl, ?_⟩
              rcases hd with rfl | rfl
              · rw [k2Args_ofProgram_missingPeer ⟨r, hr⟩ ⟨pid, hp⟩ ⟨t, ht⟩] at h
                exact (Option.some.inj h).symm
              · rw [k2Args_ofProgram_repaired ⟨r, hr⟩ ⟨pid, hp⟩ ⟨t, ht⟩] at h
                exact (Option.some.inj h).symm
            · simp only [hlt, ↓reduceIte] at h
              cases h
  | _ => simp [k2Threads] at h

private theorem sameLocal_symm {a : Agent} {σ₁ σ₂ : DistState}
    (hl : DistState.SameLocal a σ₁ σ₂) : DistState.SameLocal a σ₂ σ₁ := by
  have hl' : { σ₁.view a with mem := (σ₂.view a).mem } = σ₂.view a := hl
  have hr := (congrArg BlockState.regs hl').symm
  have hp := (congrArg BlockState.pids hl').symm
  have hu := (congrArg BlockState.undef hl').symm
  have hn := (congrArg BlockState.numPids hl').symm
  unfold DistState.SameLocal
  cases h1 : σ₁.view a
  cases h2 : σ₂.view a
  rw [h1, h2] at hr hp hu hn
  dsimp only at hr hp hu hn
  cases hr; cases hp; cases hu; cases hn; rfl

private theorem k2RawLaunch_localNext (d : Nat) (w : CellWrites) (a : Agent) :
    ((k2RawLaunch d w).program a).NextLocal := by
  intro pc σ τ hag hl
  unfold k2RawLaunch Nested.threadLaunchWithPutBlock Nested.threadLaunchWith at hag hl ⊢
  dsimp only at hag hl ⊢
  cases hth : k2Threads d a with
  | none => rfl
  | some arg =>
    rw [hth] at hag hl
    dsimp only at hag hl ⊢
    by_cases ha : a = arg.threadAgent
    · simp only [ha, ↓reduceIte] at hag hl ⊢
      cases pc with
      | error _ => rfl
      | ok p =>
        have hk := contractsSoundAt_libraryAt arg.worker
        have haSc : AllocsScoped arg.worker := thread_allocsScoped _ _ _
        have hs := Nested.walkWith_sound_lib Cursor.resolveCutWithPutBlock hk haSc arg.signalRegion p
        cases hwσ : (Nested.walkWithPutBlock arg.worker arg.signalRegion p).run (p.frame σ) with
        | ok fr =>
          obtain ⟨f, r⟩ := fr
          exact (Nested.nextWithPutBlock_determine_lib hk haSc hag hl hwσ).symm
        | error e =>
          cases hwτ : (Nested.walkWithPutBlock arg.worker arg.signalRegion p).run (p.frame τ) with
          | error e' =>
            change ((Nested.walkWithPutBlock arg.worker arg.signalRegion p).run (p.frame σ) >>= _).toOption.getD Next.finish =
              ((Nested.walkWithPutBlock arg.worker arg.signalRegion p).run (p.frame τ) >>= _).toOption.getD Next.finish
            rw [hwσ, hwτ]; rfl
          | ok fr' =>
            obtain ⟨g, r'⟩ := fr'
            have hdet := hs.fx.determine (p.frame σ) τ hag hl
            have hag' : DistState.AgreesOn ((Nested.walkWithPutBlock arg.worker arg.signalRegion p).reads (p.frame τ)) τ σ := by
              intro q hq
              have hq' : q ∈ (Nested.walkWithPutBlock arg.worker arg.signalRegion p).reads (p.frame σ) := by
                have hreq : (Nested.walkWithPutBlock arg.worker arg.signalRegion p).reads (p.frame τ) =
                    (Nested.walkWithPutBlock arg.worker arg.signalRegion p).reads (p.frame σ) := hdet.1
                rwa [← hreq]
              exact (hag q hq').symm
            have hl' : DistState.SameLocal arg.worker.agent τ σ := sameLocal_symm hl
            obtain ⟨g', hg'⟩ := hs.rest (p.frame τ) σ hag' hl' g r' hwτ
            change (Nested.walkWith Cursor.resolveCutWithPutBlock arg.worker arg.signalRegion p).run (p.frame σ) =
              .ok (g', r') at hg'
            unfold Nested.walkWithPutBlock at hwσ
            rw [hwσ] at hg'
            cases hg'
    · simp only [ha, ↓reduceIte]; rfl

private theorem k2CursorLaunch_localNext (d : Nat) (w : CellWrites) (a : Agent) :
    ((k2CursorLaunch d w).program a).NextLocal := by
  intro s σ τ hag hl
  unfold k2CursorLaunch k2ScopeProg at hag hl ⊢
  dsimp only at hag hl ⊢
  by_cases ho : s.owner = a
  · simp only [ho, ↓reduceIte] at hag hl ⊢
    rw [k2RawLaunch_localNext d w a s.pc σ τ hag hl]
  · simp only [ho, ↓reduceIte]

private theorem k2CursorLaunch_footprints {d : Nat} (hd : d = 1 ∨ d = 2) (w : CellWrites)
    (a : Agent) (s : K2PC) :
    (((k2CursorLaunch d w).program a).segment s).FootprintSound := by
  unfold k2CursorLaunch k2ScopeProg
  dsimp only
  by_cases ho : s.owner = a
  · simp only [ho, ↓reduceIte]
    refine Nested.threadLaunchWith_footprints_lib Cursor.resolveCutWithPutBlock a s.pc
      (fun arg _ => contractsSoundAt_libraryAt arg.worker) ?_
    intro arg p hth hpc
    obtain ⟨r, pid, t, rfl, rfl⟩ := k2Threads_some_eq hd hth
    rw [k2Args_threadAgent r.val pid.val t]
    exact ho ▸ s.isScoped p hpc
  · simp only [ho, ↓reduceIte]
    exact noRunSeg_footprintSound a

private theorem k2CursorLaunch_pidLength {d : Nat} (hd : d = 1 ∨ d = 2) (w : CellWrites)
    (a : Agent) (c : Cta) (hs : ((k2CursorLaunch d w).start a).isSome) (hc : a.cta? = some c) :
    c.pid.length = (k2CursorLaunch d w).gridRank c.rank := by
  unfold k2CursorLaunch at hs
  dsimp only at hs
  cases hst : (k2RawLaunch d w).start a with
  | none => simp [hst] at hs
  | some pc =>
    unfold k2RawLaunch Nested.threadLaunchWithPutBlock Nested.threadLaunchWith Nested.threadLaunch at hst
    have huni : Nested.uniformCheck (k2LaunchBody d) = .ok () := by
      rcases hd with rfl | rfl
      · exact k2ThreadBody_missingPeer.2
      · exact k2ThreadBody_repaired.2
    simp only [huni, Scale.threadLaunch, Option.map_eq_some_iff] at hst
    obtain ⟨arg, hth, _⟩ := hst
    obtain ⟨r, pid, t, rfl, _⟩ := k2Threads_some_eq hd hth
    simp only [k2Thread, Agent.cta?, Option.some.injEq] at hc
    subst hc
    rfl

private theorem k2CursorLaunch_groups (d : Nat) (w : CellWrites)
    (a : Agent) (s : K2PC) (σ : DistState) (h : Emission) (t : List Emission)
    (k : List (Option MemCell) → K2PC)
    (hn : ((k2CursorLaunch d w).program a).next s σ = .emitGroup h t k) :
    CASGroup h t ∧ ∀ x ∈ h :: t, x.actor.within a := by
  unfold k2CursorLaunch k2ScopeProg at hn
  dsimp only at hn
  split at hn
  · split at hn
    · cases hn
    · split at hn
      · rename_i hcond
        injection hn with hh ht _
        subst hh ht
        refine ⟨Or.inl rfl, fun x hx => ?_⟩
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
        subst hx
        rw [hcond.2]
        cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf]
      · cases hn
  · cases hn

private theorem k2CursorLaunch_groups_exact (d : Nat) (w : CellWrites)
    (a : Agent) (s : K2PC) (σ : DistState) (h : Emission) (t : List Emission)
    (k : List (Option MemCell) → K2PC)
    (hn : ((k2CursorLaunch d w).program a).next s σ = .emitGroup h t k) :
    t = [] ∧ h.actor = a := by
  unfold k2CursorLaunch k2ScopeProg at hn
  dsimp only at hn
  split at hn
  · split at hn
    · cases hn
    · split at hn
      · rename_i hcond
        injection hn with hh ht _
        subst hh ht
        exact ⟨rfl, hcond.2⟩
      · cases hn
  · cases hn

private theorem k2CursorLaunch_start_eq {d : Nat} (hd : d = 1 ∨ d = 2) (w : CellWrites)
    (r : Fin 3) (pid : Fin 3) (t : Fin 2) :
    (k2CursorLaunch d w).start (k2Thread r.val pid.val t.val) =
      some (K2PC.mk (k2Thread r.val pid.val t.val) (.ok (k2InitCur d r.val pid.val t.val))
        (fun p hp => by cases hp; exact k2InitNames_scoped r.val pid.val t.val)) := by
  have hraw : (k2RawLaunch d w).start (k2Thread r.val pid.val t.val) =
      some (.ok (k2InitCur d r.val pid.val t.val)) := by
    rcases hd with rfl | rfl
    · exact k2Start_missingPeer w r pid t
    · exact k2Start_repaired w r pid t
  unfold k2CursorLaunch
  dsimp only
  rw [hraw]
  dsimp only
  have hsc : ∀ p, (Except.ok (k2InitCur d r.val pid.val t.val) : Except String Cursor) = .ok p →
      Expr.Scoped (k2Thread r.val pid.val t.val) p.names := by
    intro p hp; cases hp; exact k2InitNames_scoped r.val pid.val t.val
  rw [dif_pos hsc]

private theorem k2CursorLaunch_start_none {d : Nat} (hd : d = 1 ∨ d = 2) (w : CellWrites)
    {a : Agent} (hnot : ∀ r pid t, r < 3 → pid < 3 → t < 2 → a ≠ k2Thread r pid t) :
    (k2CursorLaunch d w).start a = none := by
  unfold k2CursorLaunch
  dsimp only
  have hraw : (k2RawLaunch d w).start a = none := by
    unfold k2RawLaunch Nested.threadLaunchWithPutBlock Nested.threadLaunchWith Nested.threadLaunch
    have huni : Nested.uniformCheck (k2LaunchBody d) = .ok () := by
      rcases hd with rfl | rfl
      · exact k2ThreadBody_missingPeer.2
      · exact k2ThreadBody_repaired.2
    simp only [huni, Scale.threadLaunch, Option.map_eq_none_iff]
    cases hth : k2Threads d a with
    | none => rfl
    | some arg =>
      obtain ⟨r, pid, t, rfl, _⟩ := k2Threads_some_eq hd hth
      exact absurd rfl (hnot r.val pid.val t.val r.isLt pid.isLt t.isLt)
  rw [hraw]

/-- Lift a `Nested.programWithPutBlock` step of `k2RawLaunch` to `k2CursorLaunch`. -/
private theorem k2CursorLaunch_step_emit {d : Nat} (hd : d = 1 ∨ d = 2) (w : CellWrites)
    (r : Fin 3) (pid : Fin 3) (t : Fin 2)
    (p : Cursor) (hpSc : Expr.Scoped (k2Thread r.val pid.val t.val) p.names)
    (e : Event) (data : AccessValue)
    (k : List (Option MemCell) → Except String Cursor)
    (hkSc : ∀ vs q, k vs = .ok q → Expr.Scoped (k2Thread r.val pid.val t.val) q.names)
    (σ : DistState)
    (hseg :
      let prog := Nested.programWithPutBlock (k2Args r.val pid.val t.val).worker k2SigRegion
      (prog.segment (.ok p)).reads σ = ∅ ∧
      (prog.segment (.ok p)).writes σ = ∅ ∧
      (prog.segment (.ok p)).run σ = some σ ∧
      prog.next (.ok p) σ = .emitGroup ⟨k2Thread r.val pid.val t.val, e, data⟩ [] k) :
    let a := k2Thread r.val pid.val t.val
    let pc : K2PC := K2PC.mk a (.ok p) (fun _ h => by cases h; exact hpSc)
    (((k2CursorLaunch d w).program a).segment pc).reads σ = ∅ ∧
    (((k2CursorLaunch d w).program a).segment pc).writes σ = ∅ ∧
    (((k2CursorLaunch d w).program a).segment pc).run σ = some σ ∧
    ((k2CursorLaunch d w).program a).next pc σ =
      .emitGroup ⟨a, e, data⟩ [] fun vs => K2PC.mk a (k vs) (hkSc vs) := by
  have hprog : (k2RawLaunch d w).program (k2Thread r.val pid.val t.val) =
      Nested.programWithPutBlock (k2Args r.val pid.val t.val).worker k2SigRegion := by
    rcases hd with rfl | rfl
    · exact k2RawLaunch_program_missingPeer w r pid t
    · exact k2RawLaunch_program_repaired w r pid t
  unfold k2CursorLaunch k2ScopeProg
  dsimp only
  simp only [↓reduceIte, hprog, hseg.1, hseg.2.1, hseg.2.2.1, hseg.2.2.2, and_self, true_and]
  congr 1
  funext vs
  rw [dif_pos (hkSc vs)]

private theorem k2CursorLaunch_step_finish {d : Nat} (hd : d = 1 ∨ d = 2) (w : CellWrites)
    (r : Fin 3) (pid : Fin 3) (t : Fin 2)
    (p : Cursor) (hpSc : Expr.Scoped (k2Thread r.val pid.val t.val) p.names)
    (σ : DistState)
    (hseg :
      let prog := Nested.programWithPutBlock (k2Args r.val pid.val t.val).worker k2SigRegion
      (prog.segment (.ok p)).reads σ = ∅ ∧
      (prog.segment (.ok p)).writes σ = ∅ ∧
      (prog.segment (.ok p)).run σ = some σ ∧
      prog.next (.ok p) σ = .finish) :
    let a := k2Thread r.val pid.val t.val
    let pc : K2PC := K2PC.mk a (.ok p) (fun _ h => by cases h; exact hpSc)
    (((k2CursorLaunch d w).program a).segment pc).reads σ = ∅ ∧
    (((k2CursorLaunch d w).program a).segment pc).writes σ = ∅ ∧
    (((k2CursorLaunch d w).program a).segment pc).run σ = some σ ∧
    ((k2CursorLaunch d w).program a).next pc σ = .finish := by
  have hprog : (k2RawLaunch d w).program (k2Thread r.val pid.val t.val) =
      Nested.programWithPutBlock (k2Args r.val pid.val t.val).worker k2SigRegion := by
    rcases hd with rfl | rfl
    · exact k2RawLaunch_program_missingPeer w r pid t
    · exact k2RawLaunch_program_repaired w r pid t
  unfold k2CursorLaunch k2ScopeProg
  dsimp only
  simp only [↓reduceIte, hprog, hseg.1, hseg.2.1, hseg.2.2.1, hseg.2.2.2, and_self]

private theorem k2PutLoad_cont_scoped (r pid t k : Nat) (vs : List (Option MemCell)) (q : Cursor)
    (hq : PutCut.loadResult (fun val => k2PutCur r pid t k val) vs = .ok q) :
    Expr.Scoped (k2Thread r pid t) q.names := by
  unfold PutCut.loadResult at hq
  cases vs with
  | nil => simp at hq
  | cons x xs =>
    cases xs with
    | cons _ _ => simp at hq
    | nil =>
      cases x with
      | none => simp at hq
      | some c =>
        cases hts : PutCut.toScalar c with
        | none => simp [hts] at hq
        | some s =>
          simp only [hts, Except.ok.injEq] at hq
          subst hq
          refine k2PutCur_scoped r pid t k (some s) ?_
          intro reg hreg
          injection hreg with hreg'
          subst hreg'
          obtain ⟨dt, val⟩ := c
          cases dt <;> simp [PutCut.toScalar] at hts

/-! ## 5. All-Schedules Reachability Invariant (`K2StateInv`), `SoundLaunch`, `DRF`, `NoFault`, `Post` -/

/-- Exact abstract stage of an active K2 thread `(r, pid, t)` (`pid < d`). -/
inductive K2ActivePos where
  | readyInit
  | waitLoad (j : Fin 8)
  | readyStore (j : Fin 8) (v : Expr.Scalar) (c : MemCell)
  | waitStore (j : Fin 8) (c : MemCell)
  | readyLoad (j : Fin 8) (hj : 0 < j.val)
  | readyErr (n : Nat) (hn : n ≤ 15) (msg : String)
  | readySyncArr
  | waitSyncArr
  | readySyncWait
  | waitSyncWait
  | readyAfterSync
  | waitSt
  | readyDone
  | finished

/-- Number of events emitted so far by an active thread at `pos`. -/
def K2ActivePos.stepCount (t : Nat) : K2ActivePos → Nat
  | .readyInit => 0
  | .waitLoad j => 2 * j.val
  | .readyStore j _ _ => 2 * j.val + 1
  | .waitStore j _ => 2 * j.val + 1
  | .readyLoad j _ => 2 * j.val
  | .readyErr n _ _ => n
  | .readySyncArr => 16
  | .waitSyncArr => 16
  | .readySyncWait => 17
  | .waitSyncWait => 17
  | .readyAfterSync => 18
  | .waitSt => 18
  | .readyDone => 19
  | .finished => if t = 0 then 19 else 18

/-- Exact cursor-matching relation for an active thread `(r, pid, t)` (`pid < d`). -/
def MatchesActive (d : Nat) (init : DistState) (r : Fin 3) (pid : Fin 3) (t : Fin 2)
    (pos : K2ActivePos) (cur : Option (VeriTile.Dist.Cursor K2PC)) : Prop :=
  let a := k2Thread r.val pid.val t.val
  let peer := (r.val + pid.val + 1) % 3
  match pos with
  | .readyInit =>
    ∃ hsc, cur = some (.ready (K2PC.mk a (.ok (k2InitCur d r.val pid.val t.val)) hsc))
  | .waitLoad j =>
    ∃ k, cur = some (.waiting
      ⟨a, .access .load (agAddr r.val (r.val * 16 + (t.val * 8 + j.val))) .plain, .noValue⟩ [] k) ∧
      ∀ vs, (k vs).owner = a ∧
        (k vs).pc = PutCut.loadResult (fun val => k2PutCur r.val pid.val t.val (2 * j.val + 1) val) vs
  | .readyStore j v c =>
    PutCut.ofScalar v = some c ∧
    c = init.cell (agAddr r.val (r.val * 16 + (t.val * 8 + j.val))) ∧
    ∃ hsc, cur = some (.ready (K2PC.mk a (.ok (k2PutCur r.val pid.val t.val (2 * j.val + 1) (some v))) hsc))
  | .waitStore j c =>
    c = init.cell (agAddr r.val (r.val * 16 + (t.val * 8 + j.val))) ∧
    ∃ k, cur = some (.waiting
      ⟨a, .access .store (agAddr peer (r.val * 16 + (t.val * 8 + j.val))) .plain, .store c⟩ [] k) ∧
      ∀ vs, (k vs).owner = a ∧
        (k vs).pc = .ok (if j.val + 1 < 8 then k2PutCur r.val pid.val t.val (2 * j.val + 2) none
          else k2SyncArrCur r.val pid.val t.val)
  | .readyLoad j _ =>
    ∃ hsc, cur = some (.ready (K2PC.mk a (.ok (k2PutCur r.val pid.val t.val (2 * j.val) none)) hsc))
  | .readyErr _ _ msg =>
    ∃ hsc, cur = some (.ready (K2PC.mk a (.error msg) hsc))
  | .readySyncArr =>
    ∃ hsc, cur = some (.ready (K2PC.mk a (.ok (k2SyncArrCur r.val pid.val t.val)) hsc))
  | .waitSyncArr =>
    ∃ k, cur = some (.waiting
      ⟨a, .bump ⟨k2PhaseObj r.val pid.val, .add, 1, .atomic .cta .release⟩, .noValue⟩ [] k) ∧
      ∀ vs, (k vs).owner = a ∧ (k vs).pc = .ok (k2SyncWaitCur r.val pid.val t.val)
  | .readySyncWait =>
    ∃ hsc, cur = some (.ready (K2PC.mk a (.ok (k2SyncWaitCur r.val pid.val t.val)) hsc))
  | .waitSyncWait =>
    ∃ k, cur = some (.waiting
      ⟨a, .wait (k2PhaseObj r.val pid.val) .ge 2 (.atomic .cta .acquire), .noValue⟩ [] k) ∧
      ∀ vs, (k vs).owner = a ∧ (k vs).pc = .ok (k2AfterSyncCur r.val pid.val t.val)
  | .readyAfterSync =>
    ∃ hsc, cur = some (.ready (K2PC.mk a (.ok (k2AfterSyncCur r.val pid.val t.val)) hsc))
  | .waitSt =>
    t.val = 0 ∧
    ∃ k, cur = some (.waiting
      ⟨a, .access .store (sigAddr peer r.val) (.atomic .sys .release), .store (.of .nat 1)⟩ [] k) ∧
      ∀ vs, (k vs).owner = a ∧ (k vs).pc = .ok (k2DoneCur r.val pid.val 0)
  | .readyDone =>
    t.val = 0 ∧
    ∃ hsc, cur = some (.ready (K2PC.mk a (.ok (k2DoneCur r.val pid.val 0)) hsc))
  | .finished => cur = none

/-- Exact cursor-matching relation for an inactive thread `(r, pid, t)` (`d ≤ pid`). -/
def MatchesInactive (d : Nat) (r : Fin 3) (pid : Fin 3) (t : Fin 2)
    (cur : Option (VeriTile.Dist.Cursor K2PC)) : Prop :=
  cur = none ∨
  ∃ hsc, cur = some (.ready (K2PC.mk (k2Thread r.val pid.val t.val)
    (.ok (k2InitCur d r.val pid.val t.val)) hsc))

/-- Valid emissions of an active K2 thread `(r, pid, t)`. -/
def K2ValidEm (init : DistState) (r pid t : Nat) (em : Emission) : Prop :=
  let a := k2Thread r pid t
  let peer := (r + pid + 1) % 3
  (∃ j : Fin 8, em = ⟨a, .access .load (agAddr r (r * 16 + (t * 8 + j.val))) .plain, .noValue⟩) ∨
  (∃ j : Fin 8, em = ⟨a, .access .store (agAddr peer (r * 16 + (t * 8 + j.val))) .plain,
    .store (init.cell (agAddr r (r * 16 + (t * 8 + j.val))))⟩) ∨
  em = ⟨a, .bump ⟨k2PhaseObj r pid, .add, 1, .atomic .cta .release⟩, .noValue⟩ ∨
  em = ⟨a, .wait (k2PhaseObj r pid) .ge 2 (.atomic .cta .acquire), .noValue⟩ ∨
  (t = 0 ∧ em = ⟨a, .access .store (sigAddr peer r) (.atomic .sys .release), .store (.of .nat 1)⟩)

/-- Valid occurrences in any reachable history of `k2CursorLaunch d w`. -/
def K2HistOcc (d : Nat) (init : DistState) : Occurrence → Prop
  | .segment _ rd wr => rd = ∅ ∧ wr = ∅
  | .delivered .. => False
  | .issued prog em =>
    prog = em.actor ∧
    ∃ r : Fin 3, ∃ pid : Fin 3, ∃ t : Fin 2, pid.val < d ∧
      prog = k2Thread r.val pid.val t.val ∧ K2ValidEm init r.val pid.val t.val em

/-- Exact per-configuration reachability invariant for `k2CursorLaunch d w` (`d ∈ {1, 2}`). -/
structure K2StateInv (d : Nat) (w : CellWrites) (init : DistState) (s : Config K2PC) : Prop where
  noPending : s.pending = []
  nonPartNone : ∀ a, (∀ r pid t, r < 3 → pid < 3 → t < 2 → a ≠ k2Thread r pid t) → s.pc a = none
  activePos : ∀ r : Fin 3, ∀ pid : Fin 3, pid.val < d → ∀ t : Fin 2,
    ∃ pos : K2ActivePos,
      MatchesActive d init r pid t pos (s.pc (k2Thread r.val pid.val t.val)) ∧
      (∀ j : Fin 8, 2 * j.val + 2 ≤ pos.stepCount t.val →
        s.mem.cell (agAddr ((r.val + pid.val + 1) % 3) (r.val * 16 + (t.val * 8 + j.val))) =
          init.cell (agAddr r.val (r.val * 16 + (t.val * 8 + j.val))) ∧
        ∃ i : Nat, s.history[i]? = some (Occurrence.issued (k2Thread r.val pid.val t.val)
          ⟨k2Thread r.val pid.val t.val,
           .access .store (agAddr ((r.val + pid.val + 1) % 3) (r.val * 16 + (t.val * 8 + j.val))) .plain,
           .store (init.cell (agAddr r.val (r.val * 16 + (t.val * 8 + j.val))))⟩)) ∧
      (t.val = 0 → 19 ≤ pos.stepCount 0 →
        s.mem.cell (sigAddr ((r.val + pid.val + 1) % 3) r.val) = .of .nat 1) ∧
      (Trace.arrivals s.trace (k2Thread r.val pid.val t.val) (k2PhaseObj r.val pid.val) =
        if 17 ≤ pos.stepCount t.val then 1 else 0) ∧
      (17 ≤ pos.stepCount t.val →
        ∃ iArr : Nat, s.history[iArr]? = some (Occurrence.issued (k2Thread r.val pid.val t.val)
          ⟨k2Thread r.val pid.val t.val,
           .bump ⟨k2PhaseObj r.val pid.val, .add, 1, .atomic .cta .release⟩, .noValue⟩) ∧
        ∀ j : Fin 8, ∃ iSt : Nat, iSt < iArr ∧ s.history[iSt]? = some (Occurrence.issued (k2Thread r.val pid.val t.val)
          ⟨k2Thread r.val pid.val t.val,
           .access .store (agAddr ((r.val + pid.val + 1) % 3) (r.val * 16 + (t.val * 8 + j.val))) .plain,
           .store (init.cell (agAddr r.val (r.val * 16 + (t.val * 8 + j.val))))⟩)) ∧
      (18 ≤ pos.stepCount t.val →
        ∃ iWait : Nat, s.history[iWait]? = some (Occurrence.issued (k2Thread r.val pid.val t.val)
          ⟨k2Thread r.val pid.val t.val,
           .wait (k2PhaseObj r.val pid.val) .ge 2 (.atomic .cta .acquire), .noValue⟩) ∧
        ∀ t' : Fin 2, ∃ iArr : Nat, iArr < iWait ∧
          s.history[iArr]? = some (Occurrence.issued (k2Thread r.val pid.val t'.val)
            ⟨k2Thread r.val pid.val t'.val,
             .bump ⟨k2PhaseObj r.val pid.val, .add, 1, .atomic .cta .release⟩, .noValue⟩) ∧
          ∀ q, RoundEdge (k2CursorLaunch d w) s.history q iArr iWait) ∧
      ((∀ r' : Fin 3, ∀ k' : Fin 16, (PutCut.toScalar (init.cell (agAddr r'.val (r'.val * 16 + k'.val)))).isSome) →
        ∀ n hn msg, pos ≠ .readyErr n hn msg)
  inactivePos : ∀ r : Fin 3, ∀ pid : Fin 3, d ≤ pid.val → ∀ t : Fin 2,
    MatchesInactive d r pid t (s.pc (k2Thread r.val pid.val t.val))
  histOk : ∀ o ∈ s.history, K2HistOcc d init o
  memSelf :
    (∀ r : Fin 3, ∀ k : Fin 16, s.mem.cell (agAddr r.val (r.val * 16 + k.val)) =
      init.cell (agAddr r.val (r.val * 16 + k.val))) ∧
    (∀ r : Fin 3, s.mem.cell (sigAddr r.val r.val) = init.cell (sigAddr r.val r.val))
  rosterDisc : RosterDiscipline (k2CursorLaunch d w) s.trace

/-! ### Helper lemmas for `Trace.arrivals`, `Counter.value`, `RoundEdge`, and `RosterDiscipline` -/

private theorem k2PhaseObj_eq_iff {r1 p1 r2 p2 : Nat} :
    k2PhaseObj r1 p1 = k2PhaseObj r2 p2 ↔ r1 = r2 ∧ p1 = p2 := by
  constructor
  · intro h
    unfold k2PhaseObj SyncCut.phaseObject at h
    injection h with hc _
    injection hc with hr hp
    injection hp with hp' _
    exact ⟨hr, hp'⟩
  · rintro ⟨rfl, rfl⟩; rfl

private theorem trace_append_seg (h : History) (a : Agent) (rd wr : Set Addr) :
    Machine.trace ⟨m, h ++ [.segment a rd wr], p⟩ = Machine.trace ⟨m, h, p⟩ := by
  simp [Machine.trace, List.filterMap_append, Occurrence.event?]

private theorem trace_append_issued {m1 m2 : DistState} (h : History) (a : Agent) (em : Emission) :
    Machine.trace ⟨m1, h ++ [.issued a em], p⟩ = Machine.trace ⟨m2, h, p⟩ ++ [(em.actor, em.event)] := by
  simp [Machine.trace, List.filterMap_append, Occurrence.event?]

private theorem arrivals_append (tr1 tr2 : Trace) (who : Agent) (c : Counter) :
    Trace.arrivals (tr1 ++ tr2) who c = Trace.arrivals tr1 who c + Trace.arrivals tr2 who c := by
  simp [Trace.arrivals, List.countP_append]

private theorem arrivals_singleton (x : Agent × Event) (who : Agent) (c : Counter) :
    Trace.arrivals [x] who c = if x.1 = who ∧ x.2.bump?.map Bump.counter = some c then 1 else 0 := by
  unfold Trace.arrivals
  simp only [List.countP_cons, List.countP_nil]
  split_ifs <;> simp_all

private theorem arrivals_take_le (tr : Trace) (n : Nat) (who : Agent) (c : Counter) :
    Trace.arrivals (tr.take n) who c ≤ Trace.arrivals tr who c := by
  have hsp : tr = tr.take n ++ tr.drop n := (List.take_append_drop n tr).symm
  conv_rhs => rw [hsp, arrivals_append]
  omega

private theorem arrivals_ge_one_of_mem {tr : Trace} {who : Agent} {c : Counter} {b : Bump}
    (hmem : (who, .bump b) ∈ tr) (hc : b.counter = c) :
    1 ≤ Trace.arrivals tr who c := by
  induction tr with
  | nil => cases hmem
  | cons x xs ih =>
    simp only [Trace.arrivals, List.countP_cons]
    rcases List.mem_cons.mp hmem with rfl | hmem
    · simp [Event.bump?, hc]
    · have := ih hmem
      unfold Trace.arrivals at this
      split <;> omega

private theorem counter_value_eq_sum_two {a0 a1 : Agent} (hne : a0 ≠ a1) (c : Counter)
    (tr : Trace)
    (hall : ∀ x ∈ tr, ∀ b, x.2.bump? = some b → b.counter = c →
      (x.1 = a0 ∨ x.1 = a1) ∧ b.op = .add ∧ b.amount = 1) :
    Counter.value (fun _ => 0) tr c = Trace.arrivals tr a0 c + Trace.arrivals tr a1 c := by
  induction tr using List.reverseRecOn with
  | nil => rfl
  | append_singleton xs x ih =>
    have hxs : ∀ y ∈ xs, ∀ b, y.2.bump? = some b → b.counter = c →
        (y.1 = a0 ∨ y.1 = a1) ∧ b.op = .add ∧ b.amount = 1 :=
      fun y hy => hall y (List.mem_append_left _ hy)
    have hx := hall x (List.mem_append_right _ (List.mem_singleton_self _))
    rw [arrivals_append, arrivals_append, arrivals_singleton, arrivals_singleton]
    have hfold : Counter.value (fun _ => 0) (xs ++ [x]) c =
        match x.2.bump? with
        | some b => if b.counter = c then b.op.apply (Counter.value (fun _ => 0) xs c) b.amount
            else Counter.value (fun _ => 0) xs c
        | none => Counter.value (fun _ => 0) xs c := by
      unfold Counter.value
      rw [List.foldl_append]
      rfl
    rw [hfold, ih hxs]
    cases hb : x.2.bump? with
    | none => simp
    | some b =>
      by_cases hbc : b.counter = c
      · obtain ⟨ha, hop, hamt⟩ := hx b hb hbc
        simp only [hbc, ↓reduceIte, hop, hamt, SignalOp.apply, Option.map_some]
        rcases ha with rfl | rfl
        · simp [hne, Nat.add_right_comm]
        · simp [hne.symm, Nat.add_assoc]
      · simp [hbc]

private theorem roundEdge_append {P : Type} {l : Launch P} {h : History} {p : Addr} {i j : Nat}
    (hr : RoundEdge l h p i j) (o : Occurrence) :
    RoundEdge l (h ++ [o]) p i j := by
  obtain ⟨c, a, b, m, m', members, k, hkind, hros, hnd, ha, hb, hinit, hkpos, hij,
    hi, hj, hall, harr, hpairs⟩ := hr
  have hjlt : j < h.length := by
    cases hj' : h[j]? with
    | none => rw [hj'] at hj; cases hj
    | some _ => exact (List.getElem?_eq_some_iff.mp hj').1
  have hilt : i < h.length := Nat.lt_trans hij hjlt
  have htakeJ : (h ++ [o]).take j = h.take j := List.take_append_of_le_length (Nat.le_of_lt hjlt)
  have htakeI : (h ++ [o]).take (i + 1) = h.take (i + 1) :=
    List.take_append_of_le_length (Nat.succ_le_of_lt hilt)
  refine ⟨c, a, b, m, m', members, k, hkind, hros, hnd, ha, hb, hinit, hkpos, hij, ?_, ?_, ?_, ?_, hpairs⟩
  · rw [List.getElem?_append_left hilt]; exact hi
  · rw [List.getElem?_append_left hjlt]; exact hj
  · rw [htakeJ]; exact hall
  · dsimp only at harr ⊢; rw [htakeI, htakeJ]; exact harr

private theorem rosterDiscipline_append_nonBarrier {P : Type} {l : Launch P} {tr : Trace}
    (hr : RosterDiscipline l tr) (x : Agent × Event)
    (hnb : ∀ b, x.2.bump? = some b → ¬ b.counter.IsBarrier)
    (hnw : ∀ c cmp n m, x.2 = .wait c cmp n m → ¬ c.IsBarrier) :
    RosterDiscipline l (tr ++ [x]) := by
  intro pre y post heq c hc
  cases post using List.reverseRecOn with
  | nil =>
    have heq' : tr ++ [x] = pre ++ [y] := by simpa using heq
    obtain ⟨rfl, rfl⟩ := List.append_inj_right' heq' rfl
    refine ⟨fun b hb hbc => absurd (hbc ▸ hc) (hnb b hb),
      fun cmp n m _ hw _ => absurd hc (hnw c cmp n m hw)⟩
  | append_singleton ps z =>
    have heq' : tr ++ [x] = (pre ++ y :: ps) ++ [z] := by simpa [List.append_assoc] using heq
    have htr : tr = pre ++ y :: ps := List.append_inj_left' heq' rfl
    exact hr pre y ps htr c hc

private theorem k2_hist_bump_char {d : Nat} {init : DistState} {h : History}
    (hok : ∀ o ∈ h, K2HistOcc d init o) {x : Agent × Event} {b : Bump}
    (hx : x ∈ h.filterMap Occurrence.event?) (hb : x.2.bump? = some b) :
    ∃ r : Fin 3, ∃ pid : Fin 3, ∃ t : Fin 2, pid.val < d ∧
      x.1 = k2Thread r.val pid.val t.val ∧
      b = ⟨k2PhaseObj r.val pid.val, .add, 1, .atomic .cta .release⟩ ∧
      x.2 = .bump b := by
  obtain ⟨o, ho, heo⟩ := List.mem_filterMap.mp hx
  have ho' := hok o ho
  cases o with
  | segment _ _ _ => simp [Occurrence.event?] at heo
  | delivered _ _ _ => exact ho'.elim
  | issued prog em =>
    simp only [Occurrence.event?, Option.some.injEq] at heo
    subst heo
    obtain ⟨hprog, r, pid, t, hpd, rfl, hvalid⟩ := ho'
    rcases hvalid with ⟨j, rfl⟩ | ⟨j, rfl⟩ | rfl | rfl | ⟨ht0, rfl⟩
    · simp [Event.bump?] at hb
    · simp [Event.bump?] at hb
    · simp only [Event.bump?, Option.some.injEq] at hb; subst hb
      exact ⟨r, pid, t, hpd, rfl, rfl, rfl⟩
    · simp [Event.bump?] at hb
    · simp [Event.bump?] at hb

private theorem k2StateInv_initial {d : Nat} (hd : d = 1 ∨ d = 2) (w : CellWrites) (init : DistState) :
    K2StateInv d w init ((k2CursorLaunch d w).initial init) where
  noPending := rfl
  nonPartNone a hnot := by
    simp only [Launch.initial, k2CursorLaunch_start_none hd w hnot, Option.map_none]
  activePos r pid hpd t := by
    refine ⟨.readyInit, ?_, fun j hj => by simp [K2ActivePos.stepCount] at hj,
      fun _ h19 => by simp [K2ActivePos.stepCount] at h19, rfl,
      fun h17 => by simp [K2ActivePos.stepCount] at h17,
      fun h18 => by simp [K2ActivePos.stepCount] at h18,
      fun _ _ _ _ h => by cases h⟩
    simp only [MatchesActive, Launch.initial, k2CursorLaunch_start_eq hd w r pid t, Option.map_some]
    exact ⟨fun p hp => by cases hp; exact k2InitNames_scoped r.val pid.val t.val, trivial⟩
  inactivePos r pid hpd t := by
    right
    simp only [Launch.initial, k2CursorLaunch_start_eq hd w r pid t, Option.map_some]
    exact ⟨fun p hp => by cases hp; exact k2InitNames_scoped r.val pid.val t.val, trivial⟩
  histOk _ ho := by simp [Launch.initial] at ho
  memSelf := ⟨fun _ _ => rfl, fun _ => rfl⟩
  rosterDisc pre x post heq := by simp [Launch.initial, Machine.trace] at heq

private theorem k2_acc_ag (a : Agent) (r off : Nat) : AccessibleAt k2Symm a (agAddr r off) :=
  ⟨trivial, Or.inr (by simp [k2Symm, agAddr])⟩

private theorem k2_acc_sig (a : Agent) (r off : Nat) : AccessibleAt k2Symm a (sigAddr r off) :=
  ⟨trivial, Or.inr (by simp [k2Symm, sigAddr])⟩

private theorem k2_cell_ne_of_diff_owner {r1 p1 t1 j1 r2 p2 t2 j2 : Nat}
    (hr1 : r1 < 3) (hp1 : p1 < 2) (ht1 : t1 < 2) (hj1 : j1 < 8)
    (hr2 : r2 < 3) (hp2 : p2 < 2) (ht2 : t2 < 2) (hj2 : j2 < 8)
    (heq : agAddr ((r1 + p1 + 1) % 3) (r1 * 16 + (t1 * 8 + j1)) =
           agAddr ((r2 + p2 + 1) % 3) (r2 * 16 + (t2 * 8 + j2))) :
    r1 = r2 ∧ p1 = p2 ∧ t1 = t2 ∧ j1 = j2 := by
  rw [agAddr_eq_iff] at heq
  rcases heq with ⟨hsp, hoff⟩
  have hrEq : r1 = r2 := by omega
  subst hrEq
  have hpEq : p1 = p2 := mod3_peer_inj hr1 hp1 hp2 hsp
  have htEq : t1 = t2 := by omega
  have hjEq : j1 = j2 := by omega
  exact ⟨rfl, hpEq, htEq, hjEq⟩

/-- Every single step of `k2CursorLaunch d w` (`d ∈ {1, 2}`) preserves `K2StateInv d w init`. -/
private theorem k2StateInv_step {d : Nat} (hd : d = 1 ∨ d = 2) (w : CellWrites) (init : DistState)
    {s u : Config K2PC} {ch : Choice}
    (inv : K2StateInv d w init s) (st : step (k2CursorLaunch d w) s ch u) :
    K2StateInv d w init u := by
  have hd2 : d ≤ 2 := by omega
  cases st with
  | deliver outstanding _ _ _ _ _ _ =>
    simp [inv.noPending] at outstanding
  | segment atPC code owner access success =>
    rename_i a pc seg mem
    subst code
    -- `a` must be a participating thread `k2Thread r pid t`
    have haPart : ∃ r : Fin 3, ∃ pid : Fin 3, ∃ t : Fin 2, a = k2Thread r.val pid.val t.val := by
      by_contra hnone
      have hnot : ∀ r pid t, r < 3 → pid < 3 → t < 2 → a ≠ k2Thread r pid t := fun r pid t hr hp ht heq =>
        hnone ⟨⟨r, hr⟩, ⟨pid, hp⟩, ⟨t, ht⟩, heq⟩
      rw [inv.nonPartNone a hnot] at atPC
      cases atPC
    obtain ⟨r, pid, t, rfl⟩ := haPart
    -- Helper to lift segment transition when `reads = ∅, writes = ∅, run = some s.mem`
    have hstepMem : ∀ (hsegR : (((k2CursorLaunch d w).program (k2Thread r.val pid.val t.val)).segment pc).reads s.mem = ∅)
        (hsegW : (((k2CursorLaunch d w).program (k2Thread r.val pid.val t.val)).segment pc).writes s.mem = ∅)
        (hsegRun : (((k2CursorLaunch d w).program (k2Thread r.val pid.val t.val)).segment pc).run s.mem = some s.mem),
        mem = s.mem ∧
        (∀ o ∈ s.history ++ [.segment (k2Thread r.val pid.val t.val)
          ((((k2CursorLaunch d w).program (k2Thread r.val pid.val t.val)).segment pc).reads s.mem)
          ((((k2CursorLaunch d w).program (k2Thread r.val pid.val t.val)).segment pc).writes s.mem)],
          K2HistOcc d init o) := by
      intro hR hW hRun
      rw [hRun] at success
      have hmeq : mem = s.mem := (Option.some.inj success).symm
      refine ⟨hmeq, fun o ho => ?_⟩
      simp only [List.mem_append, List.mem_singleton] at ho
      rcases ho with ho | rfl
      · exact inv.histOk o ho
      · exact ⟨hR, hW⟩
    by_cases hpd : pid.val < d
    · -- Active CTA thread `(r, pid, t)` taking a segment step
      have hpid2 : pid.val < 2 := by omega
      obtain ⟨pos, hmatch, hmemW, hsigW, harr, hiArr, hiWait, hnoErr⟩ := inv.activePos r pid hpd t
      -- Case-split on `pos` (only `.ready*` positions can take a segment step)
      cases pos with
      | waitLoad _ | waitStore _ _ | waitSyncArr | waitSyncWait | waitSt | finished =>
        simp only [MatchesActive] at hmatch
        first
        | (obtain ⟨_, hpc, _⟩ := hmatch; rw [hpc] at atPC; cases atPC)
        | (obtain ⟨_, _, hpc, _⟩ := hmatch; rw [hpc] at atPC; cases atPC)
        | (rw [hmatch] at atPC; cases atPC)
      | readyErr n hn msg =>
        obtain ⟨hsc, hpc⟩ := hmatch
        rw [hpc] at atPC; injection atPC with heq; injection heq with heq'
        subst heq'
        have hraw : (k2RawLaunch d w).program (k2Thread r.val pid.val t.val) =
            Nested.programWithPutBlock (k2Args r.val pid.val t.val).worker k2SigRegion := by
          rcases hd with rfl | rfl
          · exact k2RawLaunch_program_missingPeer w r pid t
          · exact k2RawLaunch_program_repaired w r pid t
        simp only [k2CursorLaunch, k2ScopeProg, ↓reduceIte, hraw, Nested.programWithPutBlock,
          Nested.programWith] at success
        cases success
      | readyInit =>
        obtain ⟨hsc, hpc⟩ := hmatch
        rw [hpc] at atPC; injection atPC with heq; injection heq with heq'
        subst heq'
        have hlift := k2CursorLaunch_step_emit hd w r pid t (k2InitCur d r.val pid.val t.val)
          (k2InitNames_scoped r.val pid.val t.val)
          (.access .load (agAddr r.val (r.val * 16 + t.val * 8)) .plain) .noValue
          (PutCut.loadResult fun val => k2PutCur r.val pid.val t.val 1 val)
          (k2PutLoad_cont_scoped r.val pid.val t.val 1)
          s.mem (k2_stage_init_active hd2 r pid t hpd s.mem)
        obtain ⟨rfl, hhist'⟩ := hstepMem hlift.1 hlift.2.1 hlift.2.2.1
        refine ⟨inv.noPending, ?_, ?_, ?_, hhist', inv.memSelf, ?_⟩
        · intro b hnot
          have hne : b ≠ k2Thread r.val pid.val t.val := hnot r.val pid.val t.val r.isLt pid.isLt t.isLt
          simp only [Function.update_of_ne hne]; exact inv.nonPartNone b hnot
        · intro r' pid' hpd' t'
          by_cases heqT : k2Thread r'.val pid'.val t'.val = k2Thread r.val pid.val t.val
          · rw [k2Thread_eq_iff] at heqT
            obtain ⟨hr', hp', ht'⟩ := heqT
            have : r' = r := Fin.ext hr'; have : pid' = pid := Fin.ext hp'; have : t' = t := Fin.ext ht'
            subst this; subst ‹pid' = pid›; subst ‹r' = r›
            refine ⟨.waitLoad ⟨0, by decide⟩, ?_, fun j hj => by simp [K2ActivePos.stepCount] at hj,
              fun _ h19 => by simp [K2ActivePos.stepCount] at h19, ?_,
              fun h17 => by simp [K2ActivePos.stepCount] at h17,
              fun h18 => by simp [K2ActivePos.stepCount] at h18,
              fun _ _ _ _ h => by cases h⟩
            · simp only [MatchesActive, Function.update_self, hlift.2.2.2, Next.cursor, Nat.add_zero]
              exact ⟨_, rfl, fun vs => ⟨rfl, rfl⟩⟩
            · rw [trace_append_seg]; exact harr
          · obtain ⟨pos', hm', hw', hs', ha', hia', hiw', hne'⟩ := inv.activePos r' pid' hpd' t'
            refine ⟨pos', by simp only [Function.update_of_ne heqT]; exact hm', ?_, hs',
              by rw [trace_append_seg]; exact ha', ?_, ?_, hne'⟩
            · intro j hj
              obtain ⟨hmc, i, hi⟩ := hw' j hj
              have hilt : i < s.history.length := (List.getElem?_eq_some_iff.mp hi).1
              exact ⟨hmc, i, by rw [List.getElem?_append_left hilt]; exact hi⟩
            · intro h17
              obtain ⟨iA, hiA, hsts⟩ := hia' h17
              have hilt : iA < s.history.length := (List.getElem?_eq_some_iff.mp hiA).1
              refine ⟨iA, by rw [List.getElem?_append_left hilt]; exact hiA, fun j => ?_⟩
              obtain ⟨iS, hlt, hiS⟩ := hsts j
              exact ⟨iS, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hilt)]; exact hiS⟩
            · intro h18
              obtain ⟨iW, hiW, hArrs⟩ := hiw' h18
              have hilt : iW < s.history.length := (List.getElem?_eq_some_iff.mp hiW).1
              refine ⟨iW, by rw [List.getElem?_append_left hilt]; exact hiW, fun t2 => ?_⟩
              obtain ⟨iA, hlt, hiA, hre⟩ := hArrs t2
              exact ⟨iA, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hilt)]; exact hiA,
                fun q => roundEdge_append (hre q) _⟩
        · intro r' pid' hpd' t'
          have hne : k2Thread r'.val pid'.val t'.val ≠ k2Thread r.val pid.val t.val := by
            intro h; rw [k2Thread_eq_iff] at h; omega
          simp only [Function.update_of_ne hne]; exact inv.inactivePos r' pid' hpd' t'
        · rw [trace_append_seg]; exact inv.rosterDisc
      | readyLoad j hj =>
        obtain ⟨hsc, hpc⟩ := hmatch
        rw [hpc] at atPC; injection atPC with heq; injection heq with heq'
        subst heq'
        have hlift := k2CursorLaunch_step_emit hd w r pid t
          (k2PutCur r.val pid.val t.val (2 * j.val) none)
          (k2PutCur_scoped r.val pid.val t.val (2 * j.val) none (fun _ h => by cases h))
          (.access .load (agAddr r.val (r.val * 16 + (t.val * 8 + j.val))) .plain) .noValue
          (PutCut.loadResult fun val => k2PutCur r.val pid.val t.val (2 * j.val + 1) val)
          (k2PutLoad_cont_scoped r.val pid.val t.val (2 * j.val + 1))
          s.mem (k2_stage_put_load r ⟨pid.val, hpid2⟩ t j s.mem)
        obtain ⟨rfl, hhist'⟩ := hstepMem hlift.1 hlift.2.1 hlift.2.2.1
        refine ⟨inv.noPending, ?_, ?_, ?_, hhist', inv.memSelf, ?_⟩
        · intro b hnot
          simp only [Function.update_of_ne (hnot r.val pid.val t.val r.isLt pid.isLt t.isLt)]
          exact inv.nonPartNone b hnot
        · intro r' pid' hpd' t'
          by_cases heqT : k2Thread r'.val pid'.val t'.val = k2Thread r.val pid.val t.val
          · rw [k2Thread_eq_iff] at heqT
            obtain ⟨hr', hp', ht'⟩ := heqT
            have : r' = r := Fin.ext hr'; have : pid' = pid := Fin.ext hp'; have : t' = t := Fin.ext ht'
            subst this; subst ‹pid' = pid›; subst ‹r' = r›
            refine ⟨.waitLoad j, ?_, ?_, fun _ h19 => by simp [K2ActivePos.stepCount] at h19; omega,
              by rw [trace_append_seg]; exact harr,
              fun h17 => by simp [K2ActivePos.stepCount] at h17; omega,
              fun h18 => by simp [K2ActivePos.stepCount] at h18; omega,
              fun _ _ _ _ h => by cases h⟩
            · simp only [MatchesActive, Function.update_self, hlift.2.2.2, Next.cursor]
              exact ⟨_, rfl, fun vs => ⟨rfl, rfl⟩⟩
            · intro j' hj'
              obtain ⟨hmc, i, hi⟩ := hmemW j' hj'
              have hilt : i < s.history.length := (List.getElem?_eq_some_iff.mp hi).1
              exact ⟨hmc, i, by rw [List.getElem?_append_left hilt]; exact hi⟩
          · obtain ⟨pos', hm', hw', hs', ha', hia', hiw', hne'⟩ := inv.activePos r' pid' hpd' t'
            refine ⟨pos', by simp only [Function.update_of_ne heqT]; exact hm', ?_, hs',
              by rw [trace_append_seg]; exact ha', ?_, ?_, hne'⟩
            · intro j' hj'
              obtain ⟨hmc, i, hi⟩ := hw' j' hj'
              have hilt : i < s.history.length := (List.getElem?_eq_some_iff.mp hi).1
              exact ⟨hmc, i, by rw [List.getElem?_append_left hilt]; exact hi⟩
            · intro h17
              obtain ⟨iA, hiA, hsts⟩ := hia' h17
              have hilt : iA < s.history.length := (List.getElem?_eq_some_iff.mp hiA).1
              refine ⟨iA, by rw [List.getElem?_append_left hilt]; exact hiA, fun j' => ?_⟩
              obtain ⟨iS, hlt, hiS⟩ := hsts j'
              exact ⟨iS, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hilt)]; exact hiS⟩
            · intro h18
              obtain ⟨iW, hiW, hArrs⟩ := hiw' h18
              have hilt : iW < s.history.length := (List.getElem?_eq_some_iff.mp hiW).1
              refine ⟨iW, by rw [List.getElem?_append_left hilt]; exact hiW, fun t2 => ?_⟩
              obtain ⟨iA, hlt, hiA, hre⟩ := hArrs t2
              exact ⟨iA, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hilt)]; exact hiA,
                fun q => roundEdge_append (hre q) _⟩
        · intro r' pid' hpd' t'
          have hne : k2Thread r'.val pid'.val t'.val ≠ k2Thread r.val pid.val t.val := by
            intro h; rw [k2Thread_eq_iff] at h; omega
          simp only [Function.update_of_ne hne]; exact inv.inactivePos r' pid' hpd' t'
        · rw [trace_append_seg]; exact inv.rosterDisc
      | readyStore j v c =>
        obtain ⟨hof, hcell, hsc, hpc⟩ := hmatch
        rw [hpc] at atPC; injection atPC with heq; injection heq with heq'
        subst heq'
        have hvNonReg : ∀ reg, some v ≠ some (.region reg) := by
          intro reg h; injection h with h'; subst h'; simp [PutCut.ofScalar] at hof
        have hlift := k2CursorLaunch_step_emit hd w r pid t
          (k2PutCur r.val pid.val t.val (2 * j.val + 1) (some v))
          (k2PutCur_scoped r.val pid.val t.val (2 * j.val + 1) (some v) hvNonReg)
          (.access .store (agAddr ((r.val + pid.val + 1) % 3) (r.val * 16 + (t.val * 8 + j.val))) .plain)
          (.store c)
          (fun _ => .ok (if j.val + 1 < 8 then k2PutCur r.val pid.val t.val (2 * j.val + 2) none
            else k2SyncArrCur r.val pid.val t.val))
          (fun _ q hq => by
            injection hq with hq'; subst hq'
            split
            · exact k2PutCur_scoped r.val pid.val t.val (2 * j.val + 2) none (fun _ h => by cases h)
            · exact k2ActiveNames_scoped r.val pid.val t.val)
          s.mem (k2_stage_put_store r ⟨pid.val, hpid2⟩ t j v c hof s.mem)
        obtain ⟨rfl, hhist'⟩ := hstepMem hlift.1 hlift.2.1 hlift.2.2.1
        refine ⟨inv.noPending, ?_, ?_, ?_, hhist', inv.memSelf, ?_⟩
        · intro b hnot
          simp only [Function.update_of_ne (hnot r.val pid.val t.val r.isLt pid.isLt t.isLt)]
          exact inv.nonPartNone b hnot
        · intro r' pid' hpd' t'
          by_cases heqT : k2Thread r'.val pid'.val t'.val = k2Thread r.val pid.val t.val
          · rw [k2Thread_eq_iff] at heqT
            obtain ⟨hr', hp', ht'⟩ := heqT
            have : r' = r := Fin.ext hr'; have : pid' = pid := Fin.ext hp'; have : t' = t := Fin.ext ht'
            subst this; subst ‹pid' = pid›; subst ‹r' = r›
            refine ⟨.waitStore j c, ?_, ?_, fun _ h19 => by simp [K2ActivePos.stepCount] at h19; omega,
              by rw [trace_append_seg]; exact harr,
              fun h17 => by simp [K2ActivePos.stepCount] at h17; omega,
              fun h18 => by simp [K2ActivePos.stepCount] at h18; omega,
              fun _ _ _ _ h => by cases h⟩
            · simp only [MatchesActive, Function.update_self, hlift.2.2.2, Next.cursor]
              exact ⟨hcell, _, rfl, fun _ => ⟨rfl, rfl⟩⟩
            · intro j' hj'
              obtain ⟨hmc, i, hi⟩ := hmemW j' hj'
              have hilt : i < s.history.length := (List.getElem?_eq_some_iff.mp hi).1
              exact ⟨hmc, i, by rw [List.getElem?_append_left hilt]; exact hi⟩
          · obtain ⟨pos', hm', hw', hs', ha', hia', hiw', hne'⟩ := inv.activePos r' pid' hpd' t'
            refine ⟨pos', by simp only [Function.update_of_ne heqT]; exact hm', ?_, hs',
              by rw [trace_append_seg]; exact ha', ?_, ?_, hne'⟩
            · intro j' hj'
              obtain ⟨hmc, i, hi⟩ := hw' j' hj'
              have hilt : i < s.history.length := (List.getElem?_eq_some_iff.mp hi).1
              exact ⟨hmc, i, by rw [List.getElem?_append_left hilt]; exact hi⟩
            · intro h17
              obtain ⟨iA, hiA, hsts⟩ := hia' h17
              have hilt : iA < s.history.length := (List.getElem?_eq_some_iff.mp hiA).1
              refine ⟨iA, by rw [List.getElem?_append_left hilt]; exact hiA, fun j' => ?_⟩
              obtain ⟨iS, hlt, hiS⟩ := hsts j'
              exact ⟨iS, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hilt)]; exact hiS⟩
            · intro h18
              obtain ⟨iW, hiW, hArrs⟩ := hiw' h18
              have hilt : iW < s.history.length := (List.getElem?_eq_some_iff.mp hiW).1
              refine ⟨iW, by rw [List.getElem?_append_left hilt]; exact hiW, fun t2 => ?_⟩
              obtain ⟨iA, hlt, hiA, hre⟩ := hArrs t2
              exact ⟨iA, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hilt)]; exact hiA,
                fun q => roundEdge_append (hre q) _⟩
        · intro r' pid' hpd' t'
          have hne : k2Thread r'.val pid'.val t'.val ≠ k2Thread r.val pid.val t.val := by
            intro h; rw [k2Thread_eq_iff] at h; omega
          simp only [Function.update_of_ne hne]; exact inv.inactivePos r' pid' hpd' t'
        · rw [trace_append_seg]; exact inv.rosterDisc
      | readySyncArr =>
        obtain ⟨hsc, hpc⟩ := hmatch
        rw [hpc] at atPC; injection atPC with heq; injection heq with heq'
        subst heq'
        have hlift := k2CursorLaunch_step_emit hd w r pid t
          (k2SyncArrCur r.val pid.val t.val) (k2ActiveNames_scoped r.val pid.val t.val)
          (.bump ⟨k2PhaseObj r.val pid.val, .add, 1, .atomic .cta .release⟩) .noValue
          (fun _ => .ok (k2SyncWaitCur r.val pid.val t.val))
          (fun _ q hq => by
            injection hq with hq'; subst hq'
            intro n reg hm; rcases List.mem_cons.mp hm with hm | hm
            · cases hm
            · exact k2ActiveNames_scoped r.val pid.val t.val n reg hm)
          s.mem (k2_stage_sync_arr r ⟨pid.val, hpid2⟩ t s.mem)
        obtain ⟨rfl, hhist'⟩ := hstepMem hlift.1 hlift.2.1 hlift.2.2.1
        refine ⟨inv.noPending, ?_, ?_, ?_, hhist', inv.memSelf, ?_⟩
        · intro b hnot
          simp only [Function.update_of_ne (hnot r.val pid.val t.val r.isLt pid.isLt t.isLt)]
          exact inv.nonPartNone b hnot
        · intro r' pid' hpd' t'
          by_cases heqT : k2Thread r'.val pid'.val t'.val = k2Thread r.val pid.val t.val
          · rw [k2Thread_eq_iff] at heqT
            obtain ⟨hr', hp', ht'⟩ := heqT
            have : r' = r := Fin.ext hr'; have : pid' = pid := Fin.ext hp'; have : t' = t := Fin.ext ht'
            subst this; subst ‹pid' = pid›; subst ‹r' = r›
            refine ⟨.waitSyncArr, ?_, ?_, fun _ h19 => by simp [K2ActivePos.stepCount] at h19,
              by rw [trace_append_seg]; exact harr,
              fun h17 => by simp [K2ActivePos.stepCount] at h17,
              fun h18 => by simp [K2ActivePos.stepCount] at h18,
              fun _ _ _ _ h => by cases h⟩
            · simp only [MatchesActive, Function.update_self, hlift.2.2.2, Next.cursor]
              exact ⟨_, rfl, fun _ => ⟨rfl, rfl⟩⟩
            · intro j' hj'
              obtain ⟨hmc, i, hi⟩ := hmemW j' hj'
              have hilt : i < s.history.length := (List.getElem?_eq_some_iff.mp hi).1
              exact ⟨hmc, i, by rw [List.getElem?_append_left hilt]; exact hi⟩
          · obtain ⟨pos', hm', hw', hs', ha', hia', hiw', hne'⟩ := inv.activePos r' pid' hpd' t'
            refine ⟨pos', by simp only [Function.update_of_ne heqT]; exact hm', ?_, hs',
              by rw [trace_append_seg]; exact ha', ?_, ?_, hne'⟩
            · intro j' hj'
              obtain ⟨hmc, i, hi⟩ := hw' j' hj'
              have hilt : i < s.history.length := (List.getElem?_eq_some_iff.mp hi).1
              exact ⟨hmc, i, by rw [List.getElem?_append_left hilt]; exact hi⟩
            · intro h17
              obtain ⟨iA, hiA, hsts⟩ := hia' h17
              have hilt : iA < s.history.length := (List.getElem?_eq_some_iff.mp hiA).1
              refine ⟨iA, by rw [List.getElem?_append_left hilt]; exact hiA, fun j' => ?_⟩
              obtain ⟨iS, hlt, hiS⟩ := hsts j'
              exact ⟨iS, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hilt)]; exact hiS⟩
            · intro h18
              obtain ⟨iW, hiW, hArrs⟩ := hiw' h18
              have hilt : iW < s.history.length := (List.getElem?_eq_some_iff.mp hiW).1
              refine ⟨iW, by rw [List.getElem?_append_left hilt]; exact hiW, fun t2 => ?_⟩
              obtain ⟨iA, hlt, hiA, hre⟩ := hArrs t2
              exact ⟨iA, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hilt)]; exact hiA,
                fun q => roundEdge_append (hre q) _⟩
        · intro r' pid' hpd' t'
          have hne : k2Thread r'.val pid'.val t'.val ≠ k2Thread r.val pid.val t.val := by
            intro h; rw [k2Thread_eq_iff] at h; omega
          simp only [Function.update_of_ne hne]; exact inv.inactivePos r' pid' hpd' t'
        · rw [trace_append_seg]; exact inv.rosterDisc
      | readySyncWait =>
        obtain ⟨hsc, hpc⟩ := hmatch
        rw [hpc] at atPC; injection atPC with heq; injection heq with heq'
        subst heq'
        have hlift := k2CursorLaunch_step_emit hd w r pid t
          (k2SyncWaitCur r.val pid.val t.val)
          (fun n reg hm => by
            rcases List.mem_cons.mp hm with hm | hm
            · cases hm
            · exact k2ActiveNames_scoped r.val pid.val t.val n reg hm)
          (.wait (k2PhaseObj r.val pid.val) .ge 2 (.atomic .cta .acquire)) .noValue
          (fun _ => .ok (k2AfterSyncCur r.val pid.val t.val))
          (fun _ q hq => by
            injection hq with hq'; subst hq'
            intro n reg hm
            rcases List.mem_cons.mp hm with hm | hm
            · cases hm
            · rcases List.mem_cons.mp hm with hm | hm
              · cases hm
              · exact k2ActiveNames_scoped r.val pid.val t.val n reg hm)
          s.mem (k2_stage_sync_wait r ⟨pid.val, hpid2⟩ t s.mem)
        obtain ⟨rfl, hhist'⟩ := hstepMem hlift.1 hlift.2.1 hlift.2.2.1
        refine ⟨inv.noPending, ?_, ?_, ?_, hhist', inv.memSelf, ?_⟩
        · intro b hnot
          simp only [Function.update_of_ne (hnot r.val pid.val t.val r.isLt pid.isLt t.isLt)]
          exact inv.nonPartNone b hnot
        · intro r' pid' hpd' t'
          by_cases heqT : k2Thread r'.val pid'.val t'.val = k2Thread r.val pid.val t.val
          · rw [k2Thread_eq_iff] at heqT
            obtain ⟨hr', hp', ht'⟩ := heqT
            have : r' = r := Fin.ext hr'; have : pid' = pid := Fin.ext hp'; have : t' = t := Fin.ext ht'
            subst this; subst ‹pid' = pid›; subst ‹r' = r›
            refine ⟨.waitSyncWait, ?_, ?_, fun _ h19 => by simp [K2ActivePos.stepCount] at h19,
              by rw [trace_append_seg]; exact harr, ?_,
              fun h18 => by simp [K2ActivePos.stepCount] at h18,
              fun _ _ _ _ h => by cases h⟩
            · simp only [MatchesActive, Function.update_self, hlift.2.2.2, Next.cursor]
              exact ⟨_, rfl, fun _ => ⟨rfl, rfl⟩⟩
            · intro j' hj'
              obtain ⟨hmc, i, hi⟩ := hmemW j' hj'
              have hilt : i < s.history.length := (List.getElem?_eq_some_iff.mp hi).1
              exact ⟨hmc, i, by rw [List.getElem?_append_left hilt]; exact hi⟩
            · intro h17
              obtain ⟨iA, hiA, hsts⟩ := hiArr h17
              have hilt : iA < s.history.length := (List.getElem?_eq_some_iff.mp hiA).1
              refine ⟨iA, by rw [List.getElem?_append_left hilt]; exact hiA, fun j' => ?_⟩
              obtain ⟨iS, hlt, hiS⟩ := hsts j'
              exact ⟨iS, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hilt)]; exact hiS⟩
          · obtain ⟨pos', hm', hw', hs', ha', hia', hiw', hne'⟩ := inv.activePos r' pid' hpd' t'
            refine ⟨pos', by simp only [Function.update_of_ne heqT]; exact hm', ?_, hs',
              by rw [trace_append_seg]; exact ha', ?_, ?_, hne'⟩
            · intro j' hj'
              obtain ⟨hmc, i, hi⟩ := hw' j' hj'
              have hilt : i < s.history.length := (List.getElem?_eq_some_iff.mp hi).1
              exact ⟨hmc, i, by rw [List.getElem?_append_left hilt]; exact hi⟩
            · intro h17
              obtain ⟨iA, hiA, hsts⟩ := hia' h17
              have hilt : iA < s.history.length := (List.getElem?_eq_some_iff.mp hiA).1
              refine ⟨iA, by rw [List.getElem?_append_left hilt]; exact hiA, fun j' => ?_⟩
              obtain ⟨iS, hlt, hiS⟩ := hsts j'
              exact ⟨iS, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hilt)]; exact hiS⟩
            · intro h18
              obtain ⟨iW, hiW, hArrs⟩ := hiw' h18
              have hilt : iW < s.history.length := (List.getElem?_eq_some_iff.mp hiW).1
              refine ⟨iW, by rw [List.getElem?_append_left hilt]; exact hiW, fun t2 => ?_⟩
              obtain ⟨iA, hlt, hiA, hre⟩ := hArrs t2
              exact ⟨iA, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hilt)]; exact hiA,
                fun q => roundEdge_append (hre q) _⟩
        · intro r' pid' hpd' t'
          have hne : k2Thread r'.val pid'.val t'.val ≠ k2Thread r.val pid.val t.val := by
            intro h; rw [k2Thread_eq_iff] at h; omega
          simp only [Function.update_of_ne hne]; exact inv.inactivePos r' pid' hpd' t'
        · rw [trace_append_seg]; exact inv.rosterDisc
      | readyAfterSync =>
        obtain ⟨hsc, hpc⟩ := hmatch
        rw [hpc] at atPC; injection atPC with heq; injection heq with heq'
        subst heq'
        have hscAS : Expr.Scoped (k2Thread r.val pid.val t.val) (k2AfterSyncCur r.val pid.val t.val).names := by
          intro n reg hm
          rcases List.mem_cons.mp hm with hm | hm
          · cases hm
          · rcases List.mem_cons.mp hm with hm | hm
            · cases hm
            · exact k2ActiveNames_scoped r.val pid.val t.val n reg hm
        fin_cases t
        · -- `t = 0`: emits `T.st`
          have hlift := k2CursorLaunch_step_emit hd w r pid ⟨0, by decide⟩
            (k2AfterSyncCur r.val pid.val 0) hscAS
            (.access .store (sigAddr ((r.val + pid.val + 1) % 3) r.val) (.atomic .sys .release))
            (.store (.of .nat 1))
            (fun _ => .ok (k2DoneCur r.val pid.val 0))
            (fun _ q hq => by injection hq with hq'; subst hq'; exact hscAS)
            s.mem (k2_stage_after_sync_t0 r ⟨pid.val, hpid2⟩ s.mem)
          obtain ⟨rfl, hhist'⟩ := hstepMem hlift.1 hlift.2.1 hlift.2.2.1
          refine ⟨inv.noPending, ?_, ?_, ?_, hhist', inv.memSelf, ?_⟩
          · intro b hnot
            simp only [Function.update_of_ne (hnot r.val pid.val 0 r.isLt pid.isLt (by decide))]
            exact inv.nonPartNone b hnot
          · intro r' pid' hpd' t'
            by_cases heqT : k2Thread r'.val pid'.val t'.val = k2Thread r.val pid.val 0
            · rw [k2Thread_eq_iff] at heqT
              obtain ⟨hr', hp', ht'⟩ := heqT
              have : r' = r := Fin.ext hr'; have : pid' = pid := Fin.ext hp'; have : t' = ⟨0, by decide⟩ := Fin.ext ht'
              subst this; subst ‹pid' = pid›; subst ‹r' = r›
              refine ⟨.waitSt, ?_, ?_, fun _ h19 => by simp [K2ActivePos.stepCount] at h19,
                by rw [trace_append_seg]; exact harr, ?_, ?_, fun _ _ _ _ h => by cases h⟩
              · simp only [MatchesActive, Function.update_self, hlift.2.2.2, Next.cursor]
                exact ⟨trivial, _, rfl, fun _ => ⟨rfl, rfl⟩⟩
              · intro j' hj'
                obtain ⟨hmc, i, hi⟩ := hmemW j' hj'
                have hilt : i < s.history.length := (List.getElem?_eq_some_iff.mp hi).1
                exact ⟨hmc, i, by rw [List.getElem?_append_left hilt]; exact hi⟩
              · intro h17
                obtain ⟨iA, hiA, hsts⟩ := hiArr h17
                have hilt : iA < s.history.length := (List.getElem?_eq_some_iff.mp hiA).1
                refine ⟨iA, by rw [List.getElem?_append_left hilt]; exact hiA, fun j' => ?_⟩
                obtain ⟨iS, hlt, hiS⟩ := hsts j'
                exact ⟨iS, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hilt)]; exact hiS⟩
              · intro h18
                obtain ⟨iW, hiW, hArrs⟩ := hiWait h18
                have hilt : iW < s.history.length := (List.getElem?_eq_some_iff.mp hiW).1
                refine ⟨iW, by rw [List.getElem?_append_left hilt]; exact hiW, fun t2 => ?_⟩
                obtain ⟨iA, hlt, hiA, hre⟩ := hArrs t2
                exact ⟨iA, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hilt)]; exact hiA,
                  fun q => roundEdge_append (hre q) _⟩
            · obtain ⟨pos', hm', hw', hs', ha', hia', hiw', hne'⟩ := inv.activePos r' pid' hpd' t'
              refine ⟨pos', by simp only [Function.update_of_ne heqT]; exact hm', ?_, hs',
                by rw [trace_append_seg]; exact ha', ?_, ?_, hne'⟩
              · intro j' hj'
                obtain ⟨hmc, i, hi⟩ := hw' j' hj'
                have hilt : i < s.history.length := (List.getElem?_eq_some_iff.mp hi).1
                exact ⟨hmc, i, by rw [List.getElem?_append_left hilt]; exact hi⟩
              · intro h17
                obtain ⟨iA, hiA, hsts⟩ := hia' h17
                have hilt : iA < s.history.length := (List.getElem?_eq_some_iff.mp hiA).1
                refine ⟨iA, by rw [List.getElem?_append_left hilt]; exact hiA, fun j' => ?_⟩
                obtain ⟨iS, hlt, hiS⟩ := hsts j'
                exact ⟨iS, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hilt)]; exact hiS⟩
              · intro h18
                obtain ⟨iW, hiW, hArrs⟩ := hiw' h18
                have hilt : iW < s.history.length := (List.getElem?_eq_some_iff.mp hiW).1
                refine ⟨iW, by rw [List.getElem?_append_left hilt]; exact hiW, fun t2 => ?_⟩
                obtain ⟨iA, hlt, hiA, hre⟩ := hArrs t2
                exact ⟨iA, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hilt)]; exact hiA,
                  fun q => roundEdge_append (hre q) _⟩
          · intro r' pid' hpd' t'
            have hne : k2Thread r'.val pid'.val t'.val ≠ k2Thread r.val pid.val 0 := by
              intro h; rw [k2Thread_eq_iff] at h; omega
            simp only [Function.update_of_ne hne]; exact inv.inactivePos r' pid' hpd' t'
          · rw [trace_append_seg]; exact inv.rosterDisc
        · -- `t = 1`: finishes!
          have hlift := k2CursorLaunch_step_finish hd w r pid ⟨1, by decide⟩
            (k2AfterSyncCur r.val pid.val 1) hscAS
            s.mem (k2_stage_after_sync_t1 r ⟨pid.val, hpid2⟩ s.mem)
          obtain ⟨rfl, hhist'⟩ := hstepMem hlift.1 hlift.2.1 hlift.2.2.1
          refine ⟨inv.noPending, ?_, ?_, ?_, hhist', inv.memSelf, ?_⟩
          · intro b hnot
            simp only [Function.update_of_ne (hnot r.val pid.val 1 r.isLt pid.isLt (by decide))]
            exact inv.nonPartNone b hnot
          · intro r' pid' hpd' t'
            by_cases heqT : k2Thread r'.val pid'.val t'.val = k2Thread r.val pid.val 1
            · rw [k2Thread_eq_iff] at heqT
              obtain ⟨hr', hp', ht'⟩ := heqT
              have : r' = r := Fin.ext hr'; have : pid' = pid := Fin.ext hp'; have : t' = ⟨1, by decide⟩ := Fin.ext ht'
              subst this; subst ‹pid' = pid›; subst ‹r' = r›
              refine ⟨.finished, ?_, ?_, fun h0 _ => by simp at h0,
                by rw [trace_append_seg]; exact harr, ?_, ?_, fun _ _ _ _ h => by cases h⟩
              · simp only [MatchesActive, Function.update_self, hlift.2.2.2, Next.cursor]
              · intro j' hj'
                obtain ⟨hmc, i, hi⟩ := hmemW j' hj'
                have hilt : i < s.history.length := (List.getElem?_eq_some_iff.mp hi).1
                exact ⟨hmc, i, by rw [List.getElem?_append_left hilt]; exact hi⟩
              · intro h17
                obtain ⟨iA, hiA, hsts⟩ := hiArr h17
                have hilt : iA < s.history.length := (List.getElem?_eq_some_iff.mp hiA).1
                refine ⟨iA, by rw [List.getElem?_append_left hilt]; exact hiA, fun j' => ?_⟩
                obtain ⟨iS, hlt, hiS⟩ := hsts j'
                exact ⟨iS, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hilt)]; exact hiS⟩
              · intro h18
                obtain ⟨iW, hiW, hArrs⟩ := hiWait h18
                have hilt : iW < s.history.length := (List.getElem?_eq_some_iff.mp hiW).1
                refine ⟨iW, by rw [List.getElem?_append_left hilt]; exact hiW, fun t2 => ?_⟩
                obtain ⟨iA, hlt, hiA, hre⟩ := hArrs t2
                exact ⟨iA, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hilt)]; exact hiA,
                  fun q => roundEdge_append (hre q) _⟩
            · obtain ⟨pos', hm', hw', hs', ha', hia', hiw', hne'⟩ := inv.activePos r' pid' hpd' t'
              refine ⟨pos', by simp only [Function.update_of_ne heqT]; exact hm', ?_, hs',
                by rw [trace_append_seg]; exact ha', ?_, ?_, hne'⟩
              · intro j' hj'
                obtain ⟨hmc, i, hi⟩ := hw' j' hj'
                have hilt : i < s.history.length := (List.getElem?_eq_some_iff.mp hi).1
                exact ⟨hmc, i, by rw [List.getElem?_append_left hilt]; exact hi⟩
              · intro h17
                obtain ⟨iA, hiA, hsts⟩ := hia' h17
                have hilt : iA < s.history.length := (List.getElem?_eq_some_iff.mp hiA).1
                refine ⟨iA, by rw [List.getElem?_append_left hilt]; exact hiA, fun j' => ?_⟩
                obtain ⟨iS, hlt, hiS⟩ := hsts j'
                exact ⟨iS, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hilt)]; exact hiS⟩
              · intro h18
                obtain ⟨iW, hiW, hArrs⟩ := hiw' h18
                have hilt : iW < s.history.length := (List.getElem?_eq_some_iff.mp hiW).1
                refine ⟨iW, by rw [List.getElem?_append_left hilt]; exact hiW, fun t2 => ?_⟩
                obtain ⟨iA, hlt, hiA, hre⟩ := hArrs t2
                exact ⟨iA, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hilt)]; exact hiA,
                  fun q => roundEdge_append (hre q) _⟩
          · intro r' pid' hpd' t'
            have hne : k2Thread r'.val pid'.val t'.val ≠ k2Thread r.val pid.val 1 := by
              intro h; rw [k2Thread_eq_iff] at h; omega
            simp only [Function.update_of_ne hne]; exact inv.inactivePos r' pid' hpd' t'
          · rw [trace_append_seg]; exact inv.rosterDisc
      | readyDone =>
        obtain ⟨ht0, hsc, hpc⟩ := hmatch
        have htZero : t = ⟨0, by decide⟩ := Fin.ext ht0
        subst htZero
        rw [hpc] at atPC; injection atPC with heq; injection heq with heq'
        subst heq'
        have hscD : Expr.Scoped (k2Thread r.val pid.val 0) (k2DoneCur r.val pid.val 0).names := by
          intro n reg hm
          rcases List.mem_cons.mp hm with hm | hm
          · cases hm
          · rcases List.mem_cons.mp hm with hm | hm
            · cases hm
            · exact k2ActiveNames_scoped r.val pid.val 0 n reg hm
        have hlift := k2CursorLaunch_step_finish hd w r pid ⟨0, by decide⟩
          (k2DoneCur r.val pid.val 0) hscD s.mem (k2_stage_done r ⟨pid.val, hpid2⟩ s.mem)
        obtain ⟨rfl, hhist'⟩ := hstepMem hlift.1 hlift.2.1 hlift.2.2.1
        refine ⟨inv.noPending, ?_, ?_, ?_, hhist', inv.memSelf, ?_⟩
        · intro b hnot
          simp only [Function.update_of_ne (hnot r.val pid.val 0 r.isLt pid.isLt (by decide))]
          exact inv.nonPartNone b hnot
        · intro r' pid' hpd' t'
          by_cases heqT : k2Thread r'.val pid'.val t'.val = k2Thread r.val pid.val 0
          · rw [k2Thread_eq_iff] at heqT
            obtain ⟨hr', hp', ht'⟩ := heqT
            have : r' = r := Fin.ext hr'; have : pid' = pid := Fin.ext hp'; have : t' = ⟨0, by decide⟩ := Fin.ext ht'
            subst this; subst ‹pid' = pid›; subst ‹r' = r›
            refine ⟨.finished, ?_, ?_, hsigW, by rw [trace_append_seg]; exact harr, ?_, ?_,
              fun _ _ _ _ h => by cases h⟩
            · simp only [MatchesActive, Function.update_self, hlift.2.2.2, Next.cursor]
            · intro j' hj'
              obtain ⟨hmc, i, hi⟩ := hmemW j' hj'
              have hilt : i < s.history.length := (List.getElem?_eq_some_iff.mp hi).1
              exact ⟨hmc, i, by rw [List.getElem?_append_left hilt]; exact hi⟩
            · intro h17
              obtain ⟨iA, hiA, hsts⟩ := hiArr h17
              have hilt : iA < s.history.length := (List.getElem?_eq_some_iff.mp hiA).1
              refine ⟨iA, by rw [List.getElem?_append_left hilt]; exact hiA, fun j' => ?_⟩
              obtain ⟨iS, hlt, hiS⟩ := hsts j'
              exact ⟨iS, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hilt)]; exact hiS⟩
            · intro h18
              obtain ⟨iW, hiW, hArrs⟩ := hiWait h18
              have hilt : iW < s.history.length := (List.getElem?_eq_some_iff.mp hiW).1
              refine ⟨iW, by rw [List.getElem?_append_left hilt]; exact hiW, fun t2 => ?_⟩
              obtain ⟨iA, hlt, hiA, hre⟩ := hArrs t2
              exact ⟨iA, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hilt)]; exact hiA,
                fun q => roundEdge_append (hre q) _⟩
          · obtain ⟨pos', hm', hw', hs', ha', hia', hiw', hne'⟩ := inv.activePos r' pid' hpd' t'
            refine ⟨pos', by simp only [Function.update_of_ne heqT]; exact hm', ?_, hs',
              by rw [trace_append_seg]; exact ha', ?_, ?_, hne'⟩
            · intro j' hj'
              obtain ⟨hmc, i, hi⟩ := hw' j' hj'
              have hilt : i < s.history.length := (List.getElem?_eq_some_iff.mp hi).1
              exact ⟨hmc, i, by rw [List.getElem?_append_left hilt]; exact hi⟩
            · intro h17
              obtain ⟨iA, hiA, hsts⟩ := hia' h17
              have hilt : iA < s.history.length := (List.getElem?_eq_some_iff.mp hiA).1
              refine ⟨iA, by rw [List.getElem?_append_left hilt]; exact hiA, fun j' => ?_⟩
              obtain ⟨iS, hlt, hiS⟩ := hsts j'
              exact ⟨iS, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hilt)]; exact hiS⟩
            · intro h18
              obtain ⟨iW, hiW, hArrs⟩ := hiw' h18
              have hilt : iW < s.history.length := (List.getElem?_eq_some_iff.mp hiW).1
              refine ⟨iW, by rw [List.getElem?_append_left hilt]; exact hiW, fun t2 => ?_⟩
              obtain ⟨iA, hlt, hiA, hre⟩ := hArrs t2
              exact ⟨iA, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hilt)]; exact hiA,
                fun q => roundEdge_append (hre q) _⟩
        · intro r' pid' hpd' t'
          have hne : k2Thread r'.val pid'.val t'.val ≠ k2Thread r.val pid.val 0 := by
            intro h; rw [k2Thread_eq_iff] at h; omega
          simp only [Function.update_of_ne hne]; exact inv.inactivePos r' pid' hpd' t'
        · rw [trace_append_seg]; exact inv.rosterDisc
    · -- Inactive CTA thread (`d ≤ pid`): finishes immediately
      have hge : d ≤ pid.val := Nat.le_of_not_lt hpd
      rcases inv.inactivePos r pid hge t with hnone | ⟨hsc, hpc⟩
      · rw [hnone] at atPC; cases atPC
      · rw [hpc] at atPC; injection atPC with heq; injection heq with heq'
        subst heq'
        have hlift := k2CursorLaunch_step_finish hd w r pid t
          (k2InitCur d r.val pid.val t.val) (k2InitNames_scoped r.val pid.val t.val)
          s.mem (k2_stage_init_inactive hd2 r pid t hge s.mem)
        obtain ⟨rfl, hhist'⟩ := hstepMem hlift.1 hlift.2.1 hlift.2.2.1
        refine ⟨inv.noPending, ?_, ?_, ?_, hhist', inv.memSelf, ?_⟩
        · intro b hnot
          simp only [Function.update_of_ne (hnot r.val pid.val t.val r.isLt pid.isLt t.isLt)]
          exact inv.nonPartNone b hnot
        · intro r' pid' hpd' t'
          have hne : k2Thread r'.val pid'.val t'.val ≠ k2Thread r.val pid.val t.val := by
            intro h; rw [k2Thread_eq_iff] at h; omega
          obtain ⟨pos', hm', hw', hs', ha', hia', hiw', hne'⟩ := inv.activePos r' pid' hpd' t'
          refine ⟨pos', by simp only [Function.update_of_ne hne]; exact hm', ?_, hs',
            by rw [trace_append_seg]; exact ha', ?_, ?_, hne'⟩
          · intro j' hj'
            obtain ⟨hmc, i, hi⟩ := hw' j' hj'
            have hilt : i < s.history.length := (List.getElem?_eq_some_iff.mp hi).1
            exact ⟨hmc, i, by rw [List.getElem?_append_left hilt]; exact hi⟩
          · intro h17
            obtain ⟨iA, hiA, hsts⟩ := hia' h17
            have hilt : iA < s.history.length := (List.getElem?_eq_some_iff.mp hiA).1
            refine ⟨iA, by rw [List.getElem?_append_left hilt]; exact hiA, fun j' => ?_⟩
            obtain ⟨iS, hlt, hiS⟩ := hsts j'
            exact ⟨iS, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hilt)]; exact hiS⟩
          · intro h18
            obtain ⟨iW, hiW, hArrs⟩ := hiw' h18
            have hilt : iW < s.history.length := (List.getElem?_eq_some_iff.mp hiW).1
            refine ⟨iW, by rw [List.getElem?_append_left hilt]; exact hiW, fun t2 => ?_⟩
            obtain ⟨iA, hlt, hiA, hre⟩ := hArrs t2
            exact ⟨iA, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hilt)]; exact hiA,
              fun q => roundEdge_append (hre q) _⟩
        · intro r' pid' hpd' t'
          by_cases heqT : k2Thread r'.val pid'.val t'.val = k2Thread r.val pid.val t.val
          · rw [heqT]; simp only [Function.update_self, hlift.2.2.2, Next.cursor]; exact Or.inl rfl
          · simp only [Function.update_of_ne heqT]; exact inv.inactivePos r' pid' hpd' t'
        · rw [trace_append_seg]; exact inv.rosterDisc
  | fire atPC owned events =>
    rename_i a h t_es k final values
    have haPart : ∃ r : Fin 3, ∃ pid : Fin 3, ∃ t : Fin 2, a = k2Thread r.val pid.val t.val := by
      by_contra hnone
      have hnot : ∀ r pid t, r < 3 → pid < 3 → t < 2 → a ≠ k2Thread r pid t := fun r pid t hr hp ht heq =>
        hnone ⟨⟨r, hr⟩, ⟨pid, hp⟩, ⟨t, ht⟩, heq⟩
      rw [inv.nonPartNone a hnot] at atPC
      cases atPC
    obtain ⟨r, pid, t, rfl⟩ := haPart
    by_cases hpd : pid.val < d
    · have hpid2 : pid.val < 2 := by omega
      obtain ⟨pos, hmatch, hmemW, hsigW, harr, hiArr, hiWait, hnoErr⟩ := inv.activePos r pid hpd t
      cases pos with
      | readyInit | readyStore _ _ _ | readyLoad _ _ | readyErr _ _ _
      | readySyncArr | readySyncWait | readyAfterSync | readyDone | finished =>
        simp only [MatchesActive] at hmatch
        first
        | (obtain ⟨_, hpc⟩ := hmatch; rw [hpc] at atPC; cases atPC)
        | (obtain ⟨_, _, _, hpc⟩ := hmatch; rw [hpc] at atPC; cases atPC)
        | (obtain ⟨_, _, hpc⟩ := hmatch; rw [hpc] at atPC; cases atPC)
        | (rw [hmatch] at atPC; cases atPC)
      | waitLoad j =>
        obtain ⟨k', hpc, hk'⟩ := hmatch
        rw [hpc] at atPC; injection atPC with heq; cases heq
        cases events with
        | cons _ _ _ hfire hrest =>
          cases hrest with
          | nil =>
            cases hfire with
            | load =>
              have hvalEq : s.mem.cell (agAddr r.val (r.val * 16 + (t.val * 8 + j.val))) =
                  init.cell (agAddr r.val (r.val * 16 + (t.val * 8 + j.val))) :=
                inv.memSelf.1 r ⟨t.val * 8 + j.val, by omega⟩
              have hEm : K2HistOcc d init (.issued (k2Thread r.val pid.val t.val)
                  ⟨k2Thread r.val pid.val t.val,
                   .access .load (agAddr r.val (r.val * 16 + (t.val * 8 + j.val))) .plain, .noValue⟩) :=
                ⟨rfl, r, pid, t, hpd, rfl, Or.inl ⟨j, rfl⟩⟩
              have hhist' : ∀ o ∈ s.history ++ [.issued (k2Thread r.val pid.val t.val)
                  ⟨k2Thread r.val pid.val t.val,
                   .access .load (agAddr r.val (r.val * 16 + (t.val * 8 + j.val))) .plain, .noValue⟩],
                  K2HistOcc d init o := by
                intro o ho; simp only [List.mem_append, List.mem_singleton] at ho
                rcases ho with ho | rfl; exact inv.histOk o ho; exact hEm
              have harrNoChg : ∀ r' pid' t',
                  Trace.arrivals (Machine.trace ⟨s.mem, s.history ++ [.issued (k2Thread r.val pid.val t.val)
                    ⟨k2Thread r.val pid.val t.val,
                     .access .load (agAddr r.val (r.val * 16 + (t.val * 8 + j.val))) .plain, .noValue⟩],
                    s.pending⟩) (k2Thread r' pid' t') (k2PhaseObj r' pid') =
                  Trace.arrivals s.trace (k2Thread r' pid' t') (k2PhaseObj r' pid') := by
                intro r' pid' t'; rw [trace_append_issued (m2 := s.mem), arrivals_append, arrivals_singleton]; simp [Event.bump?]
              have hros' : RosterDiscipline (k2CursorLaunch d w)
                  (Machine.trace ⟨s.mem, s.history ++ [.issued (k2Thread r.val pid.val t.val)
                    ⟨k2Thread r.val pid.val t.val,
                     .access .load (agAddr r.val (r.val * 16 + (t.val * 8 + j.val))) .plain, .noValue⟩],
                    s.pending⟩) := by
                rw [trace_append_issued]
                exact rosterDiscipline_append_nonBarrier inv.rosterDisc _
                  (fun _ hb => by simp [Event.bump?] at hb) (fun _ _ _ _ hw => by cases hw)
              refine ⟨inv.noPending, ?_, ?_, ?_, hhist', inv.memSelf, hros'⟩
              · intro b hnot
                simp only [Function.update_of_ne (hnot r.val pid.val t.val r.isLt pid.isLt t.isLt)]
                exact inv.nonPartNone b hnot
              · intro r' pid' hpd' t'
                by_cases heqT : k2Thread r'.val pid'.val t'.val = k2Thread r.val pid.val t.val
                · rw [k2Thread_eq_iff] at heqT
                  obtain ⟨hr', hp', ht'⟩ := heqT
                  have hrEq : r' = r := Fin.ext hr'; have hpEq : pid' = pid := Fin.ext hp'; have htEq : t' = t := Fin.ext ht'
                  subst r' pid' t'
                  have hkv := hk' [some (s.mem.cell (agAddr r.val (r.val * 16 + (t.val * 8 + j.val))))]
                  cases hts : PutCut.toScalar (init.cell (agAddr r.val (r.val * 16 + (t.val * 8 + j.val)))) with
                  | some v =>
                    have hpcV : ∃ hsc, k [some (s.mem.cell (agAddr r.val (r.val * 16 + (t.val * 8 + j.val))))] =
                        K2PC.mk (k2Thread r.val pid.val t.val)
                          (.ok (k2PutCur r.val pid.val t.val (2 * j.val + 1) (some v))) hsc := by
                      cases hkk : k [some (s.mem.cell (agAddr r.val (r.val * 16 + (t.val * 8 + j.val))))] with
                      | mk ow pc' sc' =>
                        simp only [hkk] at hkv
                        obtain ⟨rfl, hpc'⟩ := hkv
                        simp only [hvalEq, PutCut.loadResult, hts] at hpc'
                        subst hpc'; exact ⟨sc', rfl⟩
                    obtain ⟨hscV, hpcV⟩ := hpcV
                    refine ⟨.readyStore j v (init.cell (agAddr r.val (r.val * 16 + (t.val * 8 + j.val)))),
                      ?_, ?_, fun _ h19 => by simp [K2ActivePos.stepCount] at h19; omega,
                      by simp only [K2ActivePos.stepCount, show ¬ (17 ≤ 2 * j.val) by omega,
                          show ¬ (17 ≤ 2 * j.val + 1) by omega, ↓reduceIte] at harr ⊢; rw [harrNoChg]; exact harr,
                      fun h17 => by simp [K2ActivePos.stepCount] at h17; omega,
                      fun h18 => by simp [K2ActivePos.stepCount] at h18; omega,
                      fun _ _ _ _ h => by cases h⟩
                    · simp only [MatchesActive, Function.update_self, hpcV]
                      exact ⟨PutCut.ofScalar_toScalar hts, trivial, hscV, trivial⟩
                    · intro j' hj'
                      have hjlt : 2 * j'.val + 2 ≤ 2 * j.val := by simp [K2ActivePos.stepCount] at hj'; omega
                      obtain ⟨hmc, i, hi⟩ := hmemW j' hjlt
                      have hilt : i < s.history.length := (List.getElem?_eq_some_iff.mp hi).1
                      exact ⟨hmc, i, by rw [List.getElem?_append_left hilt]; exact hi⟩
                  | none =>
                    have hpcE : ∃ hsc, k [some (s.mem.cell (agAddr r.val (r.val * 16 + (t.val * 8 + j.val))))] =
                        K2PC.mk (k2Thread r.val pid.val t.val) (.error "unsupported put_warp cell") hsc := by
                      cases hkk : k [some (s.mem.cell (agAddr r.val (r.val * 16 + (t.val * 8 + j.val))))] with
                      | mk ow pc' sc' =>
                        simp only [hkk] at hkv
                        obtain ⟨rfl, hpc'⟩ := hkv
                        simp only [hvalEq, PutCut.loadResult, hts] at hpc'
                        subst hpc'; exact ⟨sc', rfl⟩
                    obtain ⟨hscE, hpcE⟩ := hpcE
                    refine ⟨.readyErr (2 * j.val + 1) (by omega) "unsupported put_warp cell",
                      ?_, ?_, fun _ h19 => by simp [K2ActivePos.stepCount] at h19; omega,
                      by simp only [K2ActivePos.stepCount, show ¬ (17 ≤ 2 * j.val) by omega,
                          show ¬ (17 ≤ 2 * j.val + 1) by omega, ↓reduceIte] at harr ⊢; rw [harrNoChg]; exact harr,
                      fun h17 => by simp [K2ActivePos.stepCount] at h17; omega,
                      fun h18 => by simp [K2ActivePos.stepCount] at h18; omega,
                      fun hall _ _ _ _ => by
                        have := hall r ⟨t.val * 8 + j.val, by omega⟩
                        simp [hts] at this⟩
                    · simp only [MatchesActive, Function.update_self, hpcE]; exact ⟨hscE, trivial⟩
                    · intro j' hj'
                      have hjlt : 2 * j'.val + 2 ≤ 2 * j.val := by simp [K2ActivePos.stepCount] at hj'; omega
                      obtain ⟨hmc, i, hi⟩ := hmemW j' hjlt
                      have hilt : i < s.history.length := (List.getElem?_eq_some_iff.mp hi).1
                      exact ⟨hmc, i, by rw [List.getElem?_append_left hilt]; exact hi⟩
                · obtain ⟨pos', hm', hw', hs', ha', hia', hiw', hne'⟩ := inv.activePos r' pid' hpd' t'
                  refine ⟨pos', by simp only [Function.update_of_ne heqT]; exact hm', ?_, hs',
                    by rw [harrNoChg]; exact ha', ?_, ?_, hne'⟩
                  · intro j' hj'
                    obtain ⟨hmc, i, hi⟩ := hw' j' hj'
                    have hilt : i < s.history.length := (List.getElem?_eq_some_iff.mp hi).1
                    exact ⟨hmc, i, by rw [List.getElem?_append_left hilt]; exact hi⟩
                  · intro h17
                    obtain ⟨iA, hiA, hsts⟩ := hia' h17
                    have hilt : iA < s.history.length := (List.getElem?_eq_some_iff.mp hiA).1
                    refine ⟨iA, by rw [List.getElem?_append_left hilt]; exact hiA, fun j' => ?_⟩
                    obtain ⟨iS, hlt, hiS⟩ := hsts j'
                    exact ⟨iS, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hilt)]; exact hiS⟩
                  · intro h18
                    obtain ⟨iW, hiW, hArrs⟩ := hiw' h18
                    have hilt : iW < s.history.length := (List.getElem?_eq_some_iff.mp hiW).1
                    refine ⟨iW, by rw [List.getElem?_append_left hilt]; exact hiW, fun t2 => ?_⟩
                    obtain ⟨iA, hlt, hiA, hre⟩ := hArrs t2
                    exact ⟨iA, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hilt)]; exact hiA,
                      fun q => roundEdge_append (hre q) _⟩
              · intro r' pid' hpd' t'
                have hne : k2Thread r'.val pid'.val t'.val ≠ k2Thread r.val pid.val t.val := by
                  intro h; rw [k2Thread_eq_iff] at h; omega
                simp only [Function.update_of_ne hne]; exact inv.inactivePos r' pid' hpd' t'
      | waitStore j c =>
        obtain ⟨hcell, k', hpc, hk'⟩ := hmatch
        rw [hpc] at atPC; injection atPC with heq; cases heq
        cases events with
        | cons _ _ _ hfire hrest =>
          cases hrest with
          | nil =>
            cases hfire with
            | store =>
              let dst := agAddr ((r.val + pid.val + 1) % 3) (r.val * 16 + (t.val * 8 + j.val))
              have hneSelf : ∀ r0 : Fin 3, ∀ k0 : Fin 16, agAddr r0.val (r0.val * 16 + k0.val) ≠ dst := by
                intro r0 k0 hEq
                rw [agAddr_eq_iff] at hEq
                have hrEq : r0.val = r.val := by omega
                have hpeerNe : (r.val + pid.val + 1) % 3 ≠ r.val := mod3_peer_ne r.isLt hpid2
                rw [hrEq] at hEq; exact hpeerNe hEq.1.symm
              have hEm : K2HistOcc d init (.issued (k2Thread r.val pid.val t.val)
                  ⟨k2Thread r.val pid.val t.val, .access .store dst .plain, .store c⟩) :=
                ⟨rfl, r, pid, t, hpd, rfl, Or.inr (Or.inl ⟨j, by rw [hcell]⟩)⟩
              have hhist' : ∀ o ∈ s.history ++ [.issued (k2Thread r.val pid.val t.val)
                  ⟨k2Thread r.val pid.val t.val, .access .store dst .plain, .store c⟩],
                  K2HistOcc d init o := by
                intro o ho; simp only [List.mem_append, List.mem_singleton] at ho
                rcases ho with ho | rfl; exact inv.histOk o ho; exact hEm
              have hmemSelf' :
                  (∀ r0 : Fin 3, ∀ k0 : Fin 16, (w.put s.mem dst c).cell (agAddr r0.val (r0.val * 16 + k0.val)) =
                    init.cell (agAddr r0.val (r0.val * 16 + k0.val))) ∧
                  (∀ r0 : Fin 3, (w.put s.mem dst c).cell (sigAddr r0.val r0.val) =
                    init.cell (sigAddr r0.val r0.val)) :=
                ⟨fun r0 k0 => by rw [w.read_other _ _ _ _ (hneSelf r0 k0)]; exact inv.memSelf.1 r0 k0,
                 fun r0 => by rw [w.read_other _ _ _ _ (agAddr_ne_sigAddr _ _ _ _).symm]; exact inv.memSelf.2 r0⟩
              have harrNoChg : ∀ m r' pid' t',
                  Trace.arrivals (Machine.trace ⟨m, s.history ++ [.issued (k2Thread r.val pid.val t.val)
                    ⟨k2Thread r.val pid.val t.val, .access .store dst .plain, .store c⟩],
                    s.pending⟩) (k2Thread r' pid' t') (k2PhaseObj r' pid') =
                  Trace.arrivals s.trace (k2Thread r' pid' t') (k2PhaseObj r' pid') := by
                intro m r' pid' t'; rw [trace_append_issued (m2 := s.mem), arrivals_append, arrivals_singleton]; simp [Event.bump?]
              have hros' : RosterDiscipline (k2CursorLaunch d w)
                  (Machine.trace ⟨(k2CursorLaunch d w).cells.put s.mem dst c, s.history ++ [.issued (k2Thread r.val pid.val t.val)
                    ⟨k2Thread r.val pid.val t.val, .access .store dst .plain, .store c⟩],
                    s.pending⟩) := by
                rw [trace_append_issued]
                exact rosterDiscipline_append_nonBarrier inv.rosterDisc _
                  (fun _ hb => by simp [Event.bump?] at hb) (fun _ _ _ _ hw => by cases hw)
              have hcellsEq : (k2CursorLaunch d w).cells = w := rfl
              refine ⟨inv.noPending, ?_, ?_, ?_, hhist', hmemSelf', hros'⟩
              · intro b hnot
                simp only [Function.update_of_ne (hnot r.val pid.val t.val r.isLt pid.isLt t.isLt)]
                exact inv.nonPartNone b hnot
              · intro r' pid' hpd' t'
                by_cases heqT : k2Thread r'.val pid'.val t'.val = k2Thread r.val pid.val t.val
                · rw [k2Thread_eq_iff] at heqT
                  obtain ⟨hr', hp', ht'⟩ := heqT
                  have hrEq : r' = r := Fin.ext hr'; have hpEq : pid' = pid := Fin.ext hp'; have htEq : t' = t := Fin.ext ht'
                  subst r' pid' t'
                  have hkv := hk' [none]
                  let nextPos : K2ActivePos :=
                    if hj1 : j.val + 1 < 8 then .readyLoad ⟨j.val + 1, hj1⟩ (Nat.succ_pos j.val) else .readySyncArr
                  have hj8 : j.val < 8 := j.isLt
                  have hnextIss : ∀ t', nextPos.stepCount t' = 2 * j.val + 2 := fun t' => by
                    dsimp only [nextPos]; split <;> simp [K2ActivePos.stepCount] <;> omega
                  refine ⟨nextPos, ?_, ?_, fun _ h19 => by rw [hnextIss] at h19; omega,
                    by simp only [K2ActivePos.stepCount, show ¬ (17 ≤ 2 * j.val + 1) by omega, ↓reduceIte] at harr
                       rw [harrNoChg]; simp only [hnextIss, show ¬ (17 ≤ 2 * j.val + 2) by omega, ↓reduceIte]; exact harr,
                    fun h17 => by rw [hnextIss] at h17; omega,
                    fun h18 => by rw [hnextIss] at h18; omega,
                    fun _ _ _ _ h => by dsimp only [nextPos] at h; split at h <;> cases h⟩
                  · dsimp only [nextPos]
                    cases hkk : k [none] with
                    | mk ow pc' sc' =>
                      simp only [hkk] at hkv
                      obtain ⟨rfl, hpc'⟩ := hkv
                      split
                      · rename_i hj1
                        simp only [hj1, ↓reduceIte] at hpc'; subst hpc'
                        simp only [MatchesActive, Function.update_self, Nat.mul_add]
                        exact ⟨sc', trivial⟩
                      · rename_i hj1
                        simp only [hj1, ↓reduceIte] at hpc'; subst hpc'
                        simp only [MatchesActive, Function.update_self]
                        exact ⟨sc', trivial⟩
                  · intro j' hj'
                    rw [hnextIss] at hj'
                    by_cases hjeq : j' = j
                    · subst hjeq
                      refine ⟨by simp only [hcellsEq, w.read_same]; exact hcell, s.history.length, ?_⟩
                      rw [List.getElem?_append_right (Nat.le_refl _)]
                      simp; exact hcell
                    · have hjlt : 2 * j'.val + 2 ≤ 2 * j.val + 1 := by omega
                      obtain ⟨hmc, i, hi⟩ := hmemW j' hjlt
                      have hilt : i < s.history.length := (List.getElem?_eq_some_iff.mp hi).1
                      have hneCell : agAddr ((r.val + pid.val + 1) % 3) (r.val * 16 + (t.val * 8 + j'.val)) ≠ dst := by
                        intro hEq
                        have := k2_cell_ne_of_diff_owner r.isLt hpid2 t.isLt j'.isLt
                          r.isLt hpid2 t.isLt j.isLt hEq
                        exact hjeq (Fin.ext this.2.2.2)
                      exact ⟨by simp only [hcellsEq]; rw [w.read_other _ _ _ _ hneCell]; exact hmc, i,
                        by rw [List.getElem?_append_left hilt]; exact hi⟩
                · obtain ⟨pos', hm', hw', hs', ha', hia', hiw', hne'⟩ := inv.activePos r' pid' hpd' t'
                  have hpid2' : pid'.val < 2 := by omega
                  refine ⟨pos', by simp only [Function.update_of_ne heqT]; exact hm', ?_, ?_,
                    by rw [harrNoChg]; exact ha', ?_, ?_, hne'⟩
                  · intro j' hj'
                    obtain ⟨hmc, i, hi⟩ := hw' j' hj'
                    have hilt : i < s.history.length := (List.getElem?_eq_some_iff.mp hi).1
                    have hneCell : agAddr ((r'.val + pid'.val + 1) % 3) (r'.val * 16 + (t'.val * 8 + j'.val)) ≠ dst := by
                      intro hEq
                      obtain ⟨hrr, hpp, htt, _⟩ := k2_cell_ne_of_diff_owner r'.isLt hpid2' t'.isLt j'.isLt
                        r.isLt hpid2 t.isLt j.isLt hEq
                      exact heqT (by rw [k2Thread_eq_iff]; exact ⟨hrr, hpp, htt⟩)
                    exact ⟨by simp only [hcellsEq]; rw [w.read_other _ _ _ _ hneCell]; exact hmc, i,
                      by rw [List.getElem?_append_left hilt]; exact hi⟩
                  · intro ht0 h19
                    simp only [hcellsEq]
                    rw [w.read_other _ _ _ _ (agAddr_ne_sigAddr _ _ _ _).symm]
                    exact hs' ht0 h19
                  · intro h17
                    obtain ⟨iA, hiA, hsts⟩ := hia' h17
                    have hilt : iA < s.history.length := (List.getElem?_eq_some_iff.mp hiA).1
                    refine ⟨iA, by rw [List.getElem?_append_left hilt]; exact hiA, fun j' => ?_⟩
                    obtain ⟨iS, hlt, hiS⟩ := hsts j'
                    exact ⟨iS, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hilt)]; exact hiS⟩
                  · intro h18
                    obtain ⟨iW, hiW, hArrs⟩ := hiw' h18
                    have hilt : iW < s.history.length := (List.getElem?_eq_some_iff.mp hiW).1
                    refine ⟨iW, by rw [List.getElem?_append_left hilt]; exact hiW, fun t2 => ?_⟩
                    obtain ⟨iA, hlt, hiA, hre⟩ := hArrs t2
                    exact ⟨iA, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hilt)]; exact hiA,
                      fun q => roundEdge_append (hre q) _⟩
              · intro r' pid' hpd' t'
                have hne : k2Thread r'.val pid'.val t'.val ≠ k2Thread r.val pid.val t.val := by
                  intro h; rw [k2Thread_eq_iff] at h; omega
                simp only [Function.update_of_ne hne]; exact inv.inactivePos r' pid' hpd' t'
      | waitSyncArr =>
        obtain ⟨k', hpc, hk'⟩ := hmatch
        rw [hpc] at atPC; injection atPC with heq; cases heq
        cases events with
        | cons _ _ _ hfire hrest =>
          cases hrest with
          | nil =>
            cases hfire with
            | bump =>
              let arrEm : Emission := ⟨k2Thread r.val pid.val t.val,
                .bump ⟨k2PhaseObj r.val pid.val, .add, 1, .atomic .cta .release⟩, .noValue⟩
              have hEm : K2HistOcc d init (.issued (k2Thread r.val pid.val t.val) arrEm) :=
                ⟨rfl, r, pid, t, hpd, rfl, Or.inr (Or.inr (Or.inl rfl))⟩
              have hhist' : ∀ o ∈ s.history ++ [.issued (k2Thread r.val pid.val t.val) arrEm],
                  K2HistOcc d init o := by
                intro o ho; simp only [List.mem_append, List.mem_singleton] at ho
                rcases ho with ho | rfl; exact inv.histOk o ho; exact hEm
              have hros' : ∀ m, RosterDiscipline (k2CursorLaunch d w)
                  (Machine.trace ⟨m, s.history ++ [.issued (k2Thread r.val pid.val t.val) arrEm], s.pending⟩) := by
                intro m
                rw [trace_append_issued (m2 := s.mem)]
                intro pre x post heq c hc
                cases post using List.reverseRecOn with
                | nil =>
                  have heq' : s.trace ++ [(arrEm.actor, arrEm.event)] = pre ++ [x] := by simpa using heq
                  have hpreEq : s.trace = pre := List.append_inj_left' heq' rfl
                  have hxEq : [(arrEm.actor, arrEm.event)] = [x] := List.append_inj_right' heq' rfl
                  injection hxEq with hxEq'; subst hxEq'; subst hpreEq
                  refine ⟨fun b hb hbc => ?_, fun _ _ _ _ hw => by cases hw⟩
                  simp only [arrEm, Event.bump?, Option.some.injEq] at hb
                  subst hb; subst hbc
                  refine ⟨[k2Thread r.val pid.val 0, k2Thread r.val pid.val 1], .atomic .cta .release,
                    ?_, ?_, rfl, ?_, rfl, Or.inl ?_⟩
                  · simp [k2CursorLaunch, k2Roster, k2PhaseObj, SyncCut.phaseObject, r.isLt, pid.isLt]
                  · simp [List.nodup_cons, k2Thread_eq_iff]
                  · fin_cases t <;> simp [arrEm]
                  · simp [K2ActivePos.stepCount] at harr; exact harr
                | append_singleton ps z =>
                  have heq' : s.trace ++ [(arrEm.actor, arrEm.event)] = (pre ++ x :: ps) ++ [z] := by
                    simpa [List.append_assoc] using heq
                  have htr : s.trace = pre ++ x :: ps := List.append_inj_left' heq' rfl
                  exact inv.rosterDisc pre x ps htr c hc
              refine ⟨inv.noPending, ?_, ?_, ?_, hhist', inv.memSelf, hros' _⟩
              · intro b hnot
                simp only [Function.update_of_ne (hnot r.val pid.val t.val r.isLt pid.isLt t.isLt)]
                exact inv.nonPartNone b hnot
              · intro r' pid' hpd' t'
                by_cases heqT : k2Thread r'.val pid'.val t'.val = k2Thread r.val pid.val t.val
                · rw [k2Thread_eq_iff] at heqT
                  obtain ⟨hr', hp', ht'⟩ := heqT
                  have hrEq : r' = r := Fin.ext hr'; have hpEq : pid' = pid := Fin.ext hp'; have htEq : t' = t := Fin.ext ht'
                  subst r' pid' t'
                  have hkv := hk' [none]
                  refine ⟨.readySyncWait, ?_, ?_, fun _ h19 => by simp [K2ActivePos.stepCount] at h19,
                    ?_, ?_, fun h18 => by simp [K2ActivePos.stepCount] at h18,
                    fun _ _ _ _ h => by cases h⟩
                  · cases hkk : k [none] with
                    | mk ow pc' sc' =>
                      simp only [hkk] at hkv; obtain ⟨rfl, hpc'⟩ := hkv; subst hpc'
                      dsimp only [k2PhaseObj, SyncCut.phaseObject]
                      simp only [↓reduceIte, MatchesActive, Function.update_self, hkk]; exact ⟨sc', trivial⟩
                  · intro j' hj'
                    obtain ⟨hmc, i, hi⟩ := hmemW j' (by simp [K2ActivePos.stepCount]; omega)
                    have hilt : i < s.history.length := (List.getElem?_eq_some_iff.mp hi).1
                    exact ⟨hmc, i, by rw [List.getElem?_append_left hilt]; exact hi⟩
                  · rw [trace_append_issued (m2 := s.mem), arrivals_append, arrivals_singleton]
                    simp [K2ActivePos.stepCount] at harr
                    simp [harr, K2ActivePos.stepCount, Event.bump?]
                  · intro _
                    refine ⟨s.history.length, ?_, fun j' => ?_⟩
                    · rw [List.getElem?_append_right (Nat.le_refl _)]; simp
                    · obtain ⟨_, i, hi⟩ := hmemW j' (by simp [K2ActivePos.stepCount]; omega)
                      have hilt : i < s.history.length := (List.getElem?_eq_some_iff.mp hi).1
                      exact ⟨i, hilt, by rw [List.getElem?_append_left hilt]; exact hi⟩
                · obtain ⟨pos', hm', hw', hs', ha', hia', hiw', hne'⟩ := inv.activePos r' pid' hpd' t'
                  have harrOther : ∀ m, Trace.arrivals (Machine.trace ⟨m,
                      s.history ++ [.issued (k2Thread r.val pid.val t.val) arrEm], s.pending⟩)
                      (k2Thread r'.val pid'.val t'.val) (k2PhaseObj r'.val pid'.val) =
                      Trace.arrivals s.trace (k2Thread r'.val pid'.val t'.val) (k2PhaseObj r'.val pid'.val) := by
                    intro m
                    rw [trace_append_issued (m2 := s.mem), arrivals_append, arrivals_singleton]
                    simp [arrEm, Event.bump?, Ne.symm heqT]
                  refine ⟨pos', by simp only [Function.update_of_ne heqT]; exact hm', ?_, hs',
                    by rw [harrOther]; exact ha', ?_, ?_, hne'⟩
                  · intro j' hj'
                    obtain ⟨hmc, i, hi⟩ := hw' j' hj'
                    have hilt : i < s.history.length := (List.getElem?_eq_some_iff.mp hi).1
                    exact ⟨hmc, i, by rw [List.getElem?_append_left hilt]; exact hi⟩
                  · intro h17
                    obtain ⟨iA, hiA, hsts⟩ := hia' h17
                    have hilt : iA < s.history.length := (List.getElem?_eq_some_iff.mp hiA).1
                    refine ⟨iA, by rw [List.getElem?_append_left hilt]; exact hiA, fun j' => ?_⟩
                    obtain ⟨iS, hlt, hiS⟩ := hsts j'
                    exact ⟨iS, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hilt)]; exact hiS⟩
                  · intro h18
                    obtain ⟨iW, hiW, hArrs⟩ := hiw' h18
                    have hilt : iW < s.history.length := (List.getElem?_eq_some_iff.mp hiW).1
                    refine ⟨iW, by rw [List.getElem?_append_left hilt]; exact hiW, fun t2 => ?_⟩
                    obtain ⟨iA, hlt, hiA, hre⟩ := hArrs t2
                    exact ⟨iA, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hilt)]; exact hiA,
                      fun q => roundEdge_append (hre q) _⟩
              · intro r' pid' hpd' t'
                have hne : k2Thread r'.val pid'.val t'.val ≠ k2Thread r.val pid.val t.val := by
                  intro h; rw [k2Thread_eq_iff] at h; omega
                simp only [Function.update_of_ne hne]; exact inv.inactivePos r' pid' hpd' t'
      | waitSyncWait =>
        obtain ⟨k', hpc, hk'⟩ := hmatch
        rw [hpc] at atPC; injection atPC with heq; cases heq
        cases events with
        | cons _ _ _ hfire hrest =>
          cases hrest with
          | nil =>
            cases hfire with
            | wait _ _ _ _ _ old hread henab =>
              -- Deduce BOTH `t' = 0` and `t' = 1` of CTA `(r, pid)` have already arrived (`arr = 1`)!
              have hvalSum : Counter.value (fun _ => 0) s.trace (k2PhaseObj r.val pid.val) =
                  Trace.arrivals s.trace (k2Thread r.val pid.val 0) (k2PhaseObj r.val pid.val) +
                  Trace.arrivals s.trace (k2Thread r.val pid.val 1) (k2PhaseObj r.val pid.val) := by
                refine counter_value_eq_sum_two (by intro h; rw [k2Thread_eq_iff] at h; omega) _ s.trace ?_
                intro x hx b hb hbc
                obtain ⟨r0, pid0, t0, _, hx1, rfl, _⟩ := k2_hist_bump_char inv.histOk hx hb
                rw [k2PhaseObj_eq_iff] at hbc
                obtain ⟨hr0, hp0⟩ := hbc
                rw [hr0, hp0] at hx1
                refine ⟨?_, rfl, rfl⟩
                fin_cases t0
                · exact Or.inl hx1
                · exact Or.inr hx1
              have hinitEq : (k2CursorLaunch d w).initialCount = fun _ => 0 := by
                funext c; cases c <;> rfl
              simp only [Machine.count?, hinitEq] at hread
              injection hread with hread'
              rw [← hread', hvalSum] at henab
              obtain ⟨pos0, _, _, _, harr0, hiArr0, _, _⟩ := inv.activePos r pid hpd ⟨0, by decide⟩
              obtain ⟨pos1, _, _, _, harr1, hiArr1, _, _⟩ := inv.activePos r pid hpd ⟨1, by decide⟩
              have hboth : 17 ≤ pos0.stepCount 0 ∧ 17 ≤ pos1.stepCount 1 := by
                rw [harr0, harr1] at henab
                change 2 ≤ (if 17 ≤ pos0.stepCount 0 then 1 else 0) + (if 17 ≤ pos1.stepCount 1 then 1 else 0) at henab
                split at henab <;> split at henab <;> omega
              let waitEm : Emission := ⟨k2Thread r.val pid.val t.val,
                .wait (k2PhaseObj r.val pid.val) .ge 2 (.atomic .cta .acquire), .noValue⟩
              have hEm : K2HistOcc d init (.issued (k2Thread r.val pid.val t.val) waitEm) :=
                ⟨rfl, r, pid, t, hpd, rfl, Or.inr (Or.inr (Or.inr (Or.inl rfl)))⟩
              have hhist' : ∀ o ∈ s.history ++ [.issued (k2Thread r.val pid.val t.val) waitEm],
                  K2HistOcc d init o := by
                intro o ho; simp only [List.mem_append, List.mem_singleton] at ho
                rcases ho with ho | rfl; exact inv.histOk o ho; exact hEm
              have harrNoChg : ∀ r' pid' t',
                  Trace.arrivals (Machine.trace ⟨s.mem, s.history ++ [.issued (k2Thread r.val pid.val t.val) waitEm],
                    s.pending⟩) (k2Thread r' pid' t') (k2PhaseObj r' pid') =
                  Trace.arrivals s.trace (k2Thread r' pid' t') (k2PhaseObj r' pid') := by
                intro r' pid' t'; rw [trace_append_issued (m2 := s.mem), arrivals_append, arrivals_singleton]; simp [waitEm, Event.bump?]
              have hros' : RosterDiscipline (k2CursorLaunch d w)
                  (Machine.trace ⟨s.mem, s.history ++ [.issued (k2Thread r.val pid.val t.val) waitEm], s.pending⟩) := by
                rw [trace_append_issued]
                intro pre x post heq c hc
                cases post using List.reverseRecOn with
                | nil =>
                  have heq' : s.trace ++ [(waitEm.actor, waitEm.event)] = pre ++ [x] := by simpa using heq
                  have hpreEq : s.trace = pre := List.append_inj_left' heq' rfl
                  have hxEq : [(waitEm.actor, waitEm.event)] = [x] := List.append_inj_right' heq' rfl
                  injection hxEq with hxEq'; subst hxEq'; subst hpreEq
                  refine ⟨fun _ hb _ => by simp [waitEm, Event.bump?] at hb, fun cmp n m members hw hros => ?_⟩
                  simp only [waitEm, Event.wait.injEq] at hw
                  obtain ⟨rfl, rfl, rfl, rfl⟩ := hw
                  have hmemEq : members = [k2Thread r.val pid.val 0, k2Thread r.val pid.val 1] := by
                    simp [k2CursorLaunch, k2Roster, k2PhaseObj, SyncCut.phaseObject, r.isLt, pid.isLt] at hros
                    exact hros.symm
                  subst hmemEq
                  simp [K2ActivePos.stepCount] at harr
                  refine ⟨by fin_cases t <;> simp [waitEm], rfl, by simp [waitEm, harr], by simp [waitEm, harr]⟩
                | append_singleton ps z =>
                  have heq' : s.trace ++ [(waitEm.actor, waitEm.event)] = (pre ++ x :: ps) ++ [z] := by
                    simpa [List.append_assoc] using heq
                  have htr : s.trace = pre ++ x :: ps := List.append_inj_left' heq' rfl
                  exact inv.rosterDisc pre x ps htr c hc
              -- Build `RoundEdge` from BOTH arrivals `t' ∈ {0, 1}` to `s.history.length`!
              have hRoundBoth : ∀ t2 : Fin 2, ∃ iArr, iArr < s.history.length ∧
                  (s.history ++ [.issued (k2Thread r.val pid.val t.val) waitEm])[iArr]? =
                    some (Occurrence.issued (k2Thread r.val pid.val t2.val)
                      ⟨k2Thread r.val pid.val t2.val,
                       .bump ⟨k2PhaseObj r.val pid.val, .add, 1, .atomic .cta .release⟩, .noValue⟩) ∧
                  ∀ q, RoundEdge (k2CursorLaunch d w)
                    (s.history ++ [.issued (k2Thread r.val pid.val t.val) waitEm]) q iArr s.history.length := by
                intro t2
                have hArrT2 : ∃ iA : Nat, s.history[iA]? = some (Occurrence.issued (k2Thread r.val pid.val t2.val)
                    ⟨k2Thread r.val pid.val t2.val,
                     .bump ⟨k2PhaseObj r.val pid.val, .add, 1, .atomic .cta .release⟩, .noValue⟩) := by
                  fin_cases t2
                  · obtain ⟨iA, hiA, _⟩ := hiArr0 hboth.1; exact ⟨iA, hiA⟩
                  · obtain ⟨iA, hiA, _⟩ := hiArr1 hboth.2; exact ⟨iA, hiA⟩
                obtain ⟨iA, hiA⟩ := hArrT2
                have hilt : iA < s.history.length := (List.getElem?_eq_some_iff.mp hiA).1
                refine ⟨iA, hilt, by rw [List.getElem?_append_left hilt]; exact hiA, fun q => ?_⟩
                let members := [k2Thread r.val pid.val 0, k2Thread r.val pid.val 1]
                refine ⟨k2PhaseObj r.val pid.val, k2Thread r.val pid.val t2.val, k2Thread r.val pid.val t.val,
                  .atomic .cta .release, .atomic .cta .acquire, members, 1, trivial,
                  by simp [k2CursorLaunch, k2Roster, k2PhaseObj, SyncCut.phaseObject, r.isLt, pid.isLt, members],
                  by simp [members, List.nodup_cons, k2Thread_eq_iff],
                  by fin_cases t2 <;> simp [members],
                  by fin_cases t <;> simp [members],
                  rfl, by decide, hilt, ?_, ?_, ?_, ?_, ?_⟩
                · rw [List.getElem?_append_left hilt, hiA]; rfl
                · rw [List.getElem?_append_right (Nat.le_refl _)]; simp [waitEm, Occurrence.event?, members]
                · rw [List.take_append_of_le_length (Nat.le_refl _), List.take_length]
                  intro x hx ae hae b hb hbc
                  have hmemTr : ae ∈ s.history.filterMap Occurrence.event? :=
                    List.mem_filterMap.mpr ⟨x, hx, hae⟩
                  obtain ⟨r0, pid0, t0, _, ha1, rfl, ha2⟩ := k2_hist_bump_char inv.histOk hmemTr hb
                  rw [k2PhaseObj_eq_iff] at hbc; obtain ⟨hr0, hp0⟩ := hbc
                  rw [hr0, hp0] at ha1 ha2
                  exact ⟨by rw [ha1]; fin_cases t0 <;> simp [members], ha2⟩
                · have htakeJ : (s.history ++ [Occurrence.issued (k2Thread r.val pid.val t.val) waitEm]).take s.history.length = s.history := by
                    rw [List.take_append_of_le_length (Nat.le_refl _), List.take_length]
                  have htakeI : (s.history ++ [Occurrence.issued (k2Thread r.val pid.val t.val) waitEm]).take (iA + 1) = s.history.take (iA + 1) :=
                    List.take_append_of_le_length (Nat.succ_le_of_lt hilt)
                  dsimp only
                  rw [htakeJ, htakeI]
                  have harrEq : ∀ who, ((s.history.filterMap Occurrence.event?).countP
                      (fun ae => decide (ae.1 = who ∧ ae.2.bump? = some ⟨k2PhaseObj r.val pid.val, .add, 1, .atomic .cta .release⟩))) =
                      Trace.arrivals s.trace who (k2PhaseObj r.val pid.val) := by
                    intro who
                    unfold Trace.arrivals Machine.trace
                    refine List.countP_congr fun x hx => ?_
                    by_cases h1 : x.1 = who
                    · subst h1
                      cases hbm : x.2.bump? with
                      | none => simp
                      | some b =>
                        by_cases hbc : b.counter = k2PhaseObj r.val pid.val
                        · obtain ⟨r0, pid0, _, _, _, rfl, _⟩ := k2_hist_bump_char inv.histOk hx hbm
                          rw [k2PhaseObj_eq_iff] at hbc; obtain ⟨hr0, hp0⟩ := hbc
                          simp [hr0, hp0]
                        · simp [hbc]
                          intro heq; subst heq; exact hbc rfl
                    · simp [h1]
                  have harrEqTake : ((s.history.take (iA + 1)).filterMap Occurrence.event?).countP
                      (fun ae => decide (ae.1 = k2Thread r.val pid.val t2.val ∧
                        ae.2.bump? = some ⟨k2PhaseObj r.val pid.val, .add, 1, .atomic .cta .release⟩)) = 1 := by
                    have hle : ((s.history.take (iA + 1)).filterMap Occurrence.event?).countP
                        (fun ae => decide (ae.1 = k2Thread r.val pid.val t2.val ∧
                          ae.2.bump? = some ⟨k2PhaseObj r.val pid.val, .add, 1, .atomic .cta .release⟩)) ≤
                        (s.history.filterMap Occurrence.event?).countP
                        (fun ae => decide (ae.1 = k2Thread r.val pid.val t2.val ∧
                          ae.2.bump? = some ⟨k2PhaseObj r.val pid.val, .add, 1, .atomic .cta .release⟩)) := by
                      have hsp : s.history = s.history.take (iA + 1) ++ s.history.drop (iA + 1) :=
                        (List.take_append_drop _ _).symm
                      conv_rhs => rw [hsp, List.filterMap_append, List.countP_append]
                      omega
                    have hge : 1 ≤ ((s.history.take (iA + 1)).filterMap Occurrence.event?).countP
                        (fun ae => decide (ae.1 = k2Thread r.val pid.val t2.val ∧
                          ae.2.bump? = some ⟨k2PhaseObj r.val pid.val, .add, 1, .atomic .cta .release⟩)) := by
                      have hmem : (k2Thread r.val pid.val t2.val,
                          Event.bump ⟨k2PhaseObj r.val pid.val, .add, 1, .atomic .cta .release⟩) ∈
                          (s.history.take (iA + 1)).filterMap Occurrence.event? := by
                        refine List.mem_filterMap.mpr ⟨.issued (k2Thread r.val pid.val t2.val)
                          ⟨k2Thread r.val pid.val t2.val,
                           .bump ⟨k2PhaseObj r.val pid.val, .add, 1, .atomic .cta .release⟩, .noValue⟩, ?_, rfl⟩
                        exact List.mem_of_getElem? (by rw [List.getElem?_take_of_lt (Nat.lt_succ_self iA)]; exact hiA)
                      have h1 : 0 < ((s.history.take (iA + 1)).filterMap Occurrence.event?).countP
                          (fun ae => decide (ae.1 = k2Thread r.val pid.val t2.val ∧
                            ae.2.bump? = some ⟨k2PhaseObj r.val pid.val, .add, 1, .atomic .cta .release⟩)) :=
                        List.countP_pos_iff.mpr ⟨_, hmem, by simp [Event.bump?]⟩
                      omega
                    rw [harrEq] at hle
                    have htot : Trace.arrivals s.trace (k2Thread r.val pid.val t2.val) (k2PhaseObj r.val pid.val) = 1 := by
                      fin_cases t2
                      · rw [harr0]; simp [hboth.1]
                      · rw [harr1]; simp [hboth.2]
                    omega
                  refine ⟨harrEqTake, fun who hwho => ?_⟩
                  rw [harrEq]
                  simp only [members, List.mem_cons, List.not_mem_nil, or_false] at hwho
                  rcases hwho with rfl | rfl
                  · rw [harr0]; simp [hboth.1]
                  · rw [harr1]; simp [hboth.2]
                · -- `Mode.Pairs .global q (k2Thread r pid t2) (k2Thread r pid t) (.atomic .cta .release) (.atomic .cta .acquire)`
                  simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, k2Thread, Agent.cta?]
              refine ⟨inv.noPending, ?_, ?_, ?_, hhist', inv.memSelf, hros'⟩
              · intro b hnot
                simp only [Function.update_of_ne (hnot r.val pid.val t.val r.isLt pid.isLt t.isLt)]
                exact inv.nonPartNone b hnot
              · intro r' pid' hpd' t'
                by_cases heqT : k2Thread r'.val pid'.val t'.val = k2Thread r.val pid.val t.val
                · rw [k2Thread_eq_iff] at heqT
                  obtain ⟨hr', hp', ht'⟩ := heqT
                  have hrEq : r' = r := Fin.ext hr'; have hpEq : pid' = pid := Fin.ext hp'; have htEq : t' = t := Fin.ext ht'
                  subst r' pid' t'
                  have hkv := hk' [none]
                  refine ⟨.readyAfterSync, ?_, ?_, fun _ h19 => by simp [K2ActivePos.stepCount] at h19,
                    by rw [harrNoChg]; exact harr, ?_, ?_, fun _ _ _ _ h => by cases h⟩
                  · cases hkk : k [none] with
                    | mk ow pc' sc' =>
                      simp only [hkk] at hkv; obtain ⟨rfl, hpc'⟩ := hkv; subst hpc'
                      dsimp only [k2PhaseObj, SyncCut.phaseObject]
                      simp only [MatchesActive, Function.update_self, hkk]; exact ⟨sc', trivial⟩
                  · intro j' hj'
                    obtain ⟨hmc, i, hi⟩ := hmemW j' (by simp [K2ActivePos.stepCount]; omega)
                    have hilt : i < s.history.length := (List.getElem?_eq_some_iff.mp hi).1
                    exact ⟨hmc, i, by rw [List.getElem?_append_left hilt]; exact hi⟩
                  · intro _
                    obtain ⟨iA, hiA, hsts⟩ := hiArr (by simp [K2ActivePos.stepCount])
                    have hilt : iA < s.history.length := (List.getElem?_eq_some_iff.mp hiA).1
                    refine ⟨iA, by rw [List.getElem?_append_left hilt]; exact hiA, fun j' => ?_⟩
                    obtain ⟨iS, hlt, hiS⟩ := hsts j'
                    exact ⟨iS, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hilt)]; exact hiS⟩
                  · intro _
                    refine ⟨s.history.length, ?_, hRoundBoth⟩
                    rw [List.getElem?_append_right (Nat.le_refl _)]; simp
                · obtain ⟨pos', hm', hw', hs', ha', hia', hiw', hne'⟩ := inv.activePos r' pid' hpd' t'
                  refine ⟨pos', by simp only [Function.update_of_ne heqT]; exact hm', ?_, hs',
                    by rw [harrNoChg]; exact ha', ?_, ?_, hne'⟩
                  · intro j' hj'
                    obtain ⟨hmc, i, hi⟩ := hw' j' hj'
                    have hilt : i < s.history.length := (List.getElem?_eq_some_iff.mp hi).1
                    exact ⟨hmc, i, by rw [List.getElem?_append_left hilt]; exact hi⟩
                  · intro h17
                    obtain ⟨iA, hiA, hsts⟩ := hia' h17
                    have hilt : iA < s.history.length := (List.getElem?_eq_some_iff.mp hiA).1
                    refine ⟨iA, by rw [List.getElem?_append_left hilt]; exact hiA, fun j' => ?_⟩
                    obtain ⟨iS, hlt, hiS⟩ := hsts j'
                    exact ⟨iS, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hilt)]; exact hiS⟩
                  · intro h18
                    obtain ⟨iW, hiW, hArrs⟩ := hiw' h18
                    have hilt : iW < s.history.length := (List.getElem?_eq_some_iff.mp hiW).1
                    refine ⟨iW, by rw [List.getElem?_append_left hilt]; exact hiW, fun t2 => ?_⟩
                    obtain ⟨iA, hlt, hiA, hre⟩ := hArrs t2
                    exact ⟨iA, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hilt)]; exact hiA,
                      fun q => roundEdge_append (hre q) _⟩
              · intro r' pid' hpd' t'
                have hne : k2Thread r'.val pid'.val t'.val ≠ k2Thread r.val pid.val t.val := by
                  intro h; rw [k2Thread_eq_iff] at h; omega
                simp only [Function.update_of_ne hne]; exact inv.inactivePos r' pid' hpd' t'
      | waitSt =>
        obtain ⟨ht0, k', hpc, hk'⟩ := hmatch
        have htZero : t = ⟨0, by decide⟩ := Fin.ext ht0
        subst htZero
        rw [hpc] at atPC; injection atPC with heq; cases heq
        cases events with
        | cons _ _ _ hfire hrest =>
          cases hrest with
          | nil =>
            cases hfire with
            | store =>
              let dstSig := sigAddr ((r.val + pid.val + 1) % 3) r.val
              have hpeerNe : (r.val + pid.val + 1) % 3 ≠ r.val := mod3_peer_ne r.isLt hpid2
              have hneSelfSig : ∀ r0 : Fin 3, sigAddr r0.val r0.val ≠ dstSig := by
                intro r0 hEq; rw [sigAddr_eq_iff] at hEq
                rw [hEq.2] at hEq; exact hpeerNe hEq.1.symm
              let stEm : Emission := ⟨k2Thread r.val pid.val 0,
                .access .store dstSig (.atomic .sys .release), .store (.of .nat 1)⟩
              have hEm : K2HistOcc d init (.issued (k2Thread r.val pid.val 0) stEm) := by
                have hTail : stEm = ⟨k2Thread r.val pid.val 0,
                      .wait (k2PhaseObj r.val pid.val) .ge 2 (.atomic .cta .acquire), .noValue⟩ ∨
                    (0 = 0 ∧ stEm = ⟨k2Thread r.val pid.val 0,
                      .access .store dstSig (.atomic .sys .release), .store (.of .nat 1)⟩) :=
                  Or.inr ⟨rfl, rfl⟩
                exact ⟨rfl, r, pid, ⟨0, by decide⟩, hpd, rfl, Or.inr (Or.inr (Or.inr hTail))⟩
              have hhist' : ∀ o ∈ s.history ++ [.issued (k2Thread r.val pid.val 0) stEm],
                  K2HistOcc d init o := by
                intro o ho; simp only [List.mem_append, List.mem_singleton] at ho
                rcases ho with ho | rfl; exact inv.histOk o ho; exact hEm
              have hmemSelf' :
                  (∀ r0 : Fin 3, ∀ k0 : Fin 16, (w.put s.mem dstSig (.of .nat 1)).cell (agAddr r0.val (r0.val * 16 + k0.val)) =
                    init.cell (agAddr r0.val (r0.val * 16 + k0.val))) ∧
                  (∀ r0 : Fin 3, (w.put s.mem dstSig (.of .nat 1)).cell (sigAddr r0.val r0.val) =
                    init.cell (sigAddr r0.val r0.val)) :=
                ⟨fun r0 k0 => by rw [w.read_other _ _ _ _ (agAddr_ne_sigAddr _ _ _ _)]; exact inv.memSelf.1 r0 k0,
                 fun r0 => by rw [w.read_other _ _ _ _ (hneSelfSig r0)]; exact inv.memSelf.2 r0⟩
              have harrNoChg : ∀ m r' pid' t',
                  Trace.arrivals (Machine.trace ⟨m,
                    s.history ++ [.issued (k2Thread r.val pid.val 0) stEm], s.pending⟩)
                    (k2Thread r' pid' t') (k2PhaseObj r' pid') =
                  Trace.arrivals s.trace (k2Thread r' pid' t') (k2PhaseObj r' pid') := by
                intro m r' pid' t'; rw [trace_append_issued (m2 := s.mem), arrivals_append, arrivals_singleton]; simp [stEm, Event.bump?]
              have hros' : RosterDiscipline (k2CursorLaunch d w)
                  (Machine.trace ⟨(k2CursorLaunch d w).cells.put s.mem dstSig (.of .nat 1),
                    s.history ++ [.issued (k2Thread r.val pid.val 0) stEm], s.pending⟩) := by
                rw [trace_append_issued]
                exact rosterDiscipline_append_nonBarrier inv.rosterDisc _
                  (fun _ hb => by simp [stEm, Event.bump?] at hb) (fun _ _ _ _ hw => by cases hw)
              have hcellsEq : (k2CursorLaunch d w).cells = w := rfl
              refine ⟨inv.noPending, ?_, ?_, ?_, hhist', hmemSelf', hros'⟩
              · intro b hnot
                simp only [Function.update_of_ne (hnot r.val pid.val 0 r.isLt pid.isLt (by decide))]
                exact inv.nonPartNone b hnot
              · intro r' pid' hpd' t'
                by_cases heqT : k2Thread r'.val pid'.val t'.val = k2Thread r.val pid.val 0
                · rw [k2Thread_eq_iff] at heqT
                  obtain ⟨hr', hp', ht'⟩ := heqT
                  have hrEq : r' = r := Fin.ext hr'; have hpEq : pid' = pid := Fin.ext hp'; have htEq : t' = ⟨0, by decide⟩ := Fin.ext ht'
                  subst r' pid' t'
                  have hkv := hk' [none]
                  refine ⟨.readyDone, ?_, ?_, fun _ _ => by simp only [hcellsEq]; exact w.read_same _ _ _,
                    by rw [harrNoChg]; exact harr, ?_, ?_, fun _ _ _ _ h => by cases h⟩
                  · cases hkk : k [none] with
                    | mk ow pc' sc' =>
                      simp only [hkk] at hkv; obtain ⟨rfl, hpc'⟩ := hkv; subst hpc'
                      simp only [MatchesActive, Function.update_self]; exact ⟨trivial, sc', trivial⟩
                  · intro j' hj'
                    obtain ⟨hmc, i, hi⟩ := hmemW j' (by simp [K2ActivePos.stepCount]; omega)
                    have hilt : i < s.history.length := (List.getElem?_eq_some_iff.mp hi).1
                    exact ⟨by simp only [hcellsEq]; rw [w.read_other _ _ _ _ (agAddr_ne_sigAddr _ _ _ _)]; exact hmc, i,
                      by rw [List.getElem?_append_left hilt]; exact hi⟩
                  · intro _
                    obtain ⟨iA, hiA, hsts⟩ := hiArr (by simp [K2ActivePos.stepCount])
                    have hilt : iA < s.history.length := (List.getElem?_eq_some_iff.mp hiA).1
                    refine ⟨iA, by rw [List.getElem?_append_left hilt]; exact hiA, fun j' => ?_⟩
                    obtain ⟨iS, hlt, hiS⟩ := hsts j'
                    exact ⟨iS, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hilt)]; exact hiS⟩
                  · intro _
                    obtain ⟨iW, hiW, hArrs⟩ := hiWait (by simp [K2ActivePos.stepCount])
                    have hilt : iW < s.history.length := (List.getElem?_eq_some_iff.mp hiW).1
                    refine ⟨iW, by rw [List.getElem?_append_left hilt]; exact hiW, fun t2 => ?_⟩
                    obtain ⟨iA, hlt, hiA, hre⟩ := hArrs t2
                    exact ⟨iA, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hilt)]; exact hiA,
                      fun q => roundEdge_append (hre q) _⟩
                · obtain ⟨pos', hm', hw', hs', ha', hia', hiw', hne'⟩ := inv.activePos r' pid' hpd' t'
                  have hpid2' : pid'.val < 2 := by omega
                  refine ⟨pos', by simp only [Function.update_of_ne heqT]; exact hm', ?_, ?_,
                    by rw [harrNoChg]; exact ha', ?_, ?_, hne'⟩
                  · intro j' hj'
                    obtain ⟨hmc, i, hi⟩ := hw' j' hj'
                    have hilt : i < s.history.length := (List.getElem?_eq_some_iff.mp hi).1
                    exact ⟨by simp only [hcellsEq]; rw [w.read_other _ _ _ _ (agAddr_ne_sigAddr _ _ _ _)]; exact hmc, i,
                      by rw [List.getElem?_append_left hilt]; exact hi⟩
                  · intro ht0' h19
                    have hneSig : sigAddr ((r'.val + pid'.val + 1) % 3) r'.val ≠ dstSig := by
                      intro hEq; rw [sigAddr_eq_iff] at hEq
                      obtain ⟨hsp, hrEq⟩ := hEq
                      have hpEq : pid'.val = pid.val := mod3_peer_inj r.isLt hpid2' hpid2 (hrEq ▸ hsp)
                      exact heqT (by rw [k2Thread_eq_iff]; exact ⟨hrEq, hpEq, ht0'⟩)
                    simp only [hcellsEq]; rw [w.read_other _ _ _ _ hneSig]; exact hs' ht0' h19
                  · intro h17
                    obtain ⟨iA, hiA, hsts⟩ := hia' h17
                    have hilt : iA < s.history.length := (List.getElem?_eq_some_iff.mp hiA).1
                    refine ⟨iA, by rw [List.getElem?_append_left hilt]; exact hiA, fun j' => ?_⟩
                    obtain ⟨iS, hlt, hiS⟩ := hsts j'
                    exact ⟨iS, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hilt)]; exact hiS⟩
                  · intro h18
                    obtain ⟨iW, hiW, hArrs⟩ := hiw' h18
                    have hilt : iW < s.history.length := (List.getElem?_eq_some_iff.mp hiW).1
                    refine ⟨iW, by rw [List.getElem?_append_left hilt]; exact hiW, fun t2 => ?_⟩
                    obtain ⟨iA, hlt, hiA, hre⟩ := hArrs t2
                    exact ⟨iA, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hilt)]; exact hiA,
                      fun q => roundEdge_append (hre q) _⟩
              · intro r' pid' hpd' t'
                have hne : k2Thread r'.val pid'.val t'.val ≠ k2Thread r.val pid.val 0 := by
                  intro h; rw [k2Thread_eq_iff] at h; omega
                simp only [Function.update_of_ne hne]; exact inv.inactivePos r' pid' hpd' t'
    · -- Inactive CTA thread never enters `.waiting`
      rcases inv.inactivePos r pid (Nat.le_of_not_lt hpd) t with hnone | ⟨_, hpc⟩
      · rw [hnone] at atPC; cases atPC
      · rw [hpc] at atPC; cases atPC

private theorem k2StateInv_run {d : Nat} (hd : d = 1 ∨ d = 2) (w : CellWrites) (init : DistState)
    {cs : Schedule} {f : Config K2PC}
    (run : Run (k2CursorLaunch d w) ((k2CursorLaunch d w).initial init) cs f) :
    K2StateInv d w init f := by
  suffices ∀ s, K2StateInv d w init s → ∀ {cs f}, Run (k2CursorLaunch d w) s cs f → K2StateInv d w init f from
    this _ (k2StateInv_initial hd w init) run
  intro s hs cs f run
  induction run with
  | nil => exact hs
  | cons st _ ih => exact ih (k2StateInv_step hd w init hs st)

/-! ## 6. Headline Positive S4 Theorems on `k2CursorLaunch` (`SoundLaunch`, `DRF`, `NoFault`, `Post`, `Completes`) -/

/-- Staged local FP16 input slices in `ag_buffer[r, r * 16 + k]` (`M_PER_RANK = 1, N = 16`). -/
def K2Inputs (x : RankTensor 3 (Fin 1 × Fin 16)) (s : DistState) : Prop :=
  ∀ r : Fin 3, ∀ k : Fin 16, s.cell (agAddr r.val (r.val * 16 + k.val)) = .of .fp16 (x r (0, k))

/-- Host precondition for repaired T02: each rank initializes its own ready word `signal_buffer[r] = 1`. -/
def K2HostSignals (s : DistState) : Prop :=
  ∀ r : Fin 3, s.cell (sigAddr r.val r.val) = .of .nat 1

/-- S7 AllGather postcondition across all 3 ranks × 3 source slices × 16 columns. -/
def K2Result (x : RankTensor 3 (Fin 1 × Fin 16)) (s : DistState) : Prop :=
  ∀ dst src : Fin 3, ∀ k : Fin 16,
    s.cell (agAddr dst.val (src.val * 16 + k.val)) =
      .of .fp16 (allGather x dst (finProdFinEquiv (src, (0 : Fin 1)), k))

/-- All 3 × 3 `signal_buffer` entries equal `SIGNAL_TARGET = 1`. -/
def K2Signals (s : DistState) : Prop :=
  ∀ dst src : Fin 3, s.cell (sigAddr dst.val src.val) = .of .nat 1

private theorem k2_inputs_supported {x : RankTensor 3 (Fin 1 × Fin 16)} {init : DistState}
    (hin : K2Inputs x init) :
    ∀ r : Fin 3, ∀ k : Fin 16, (PutCut.toScalar (init.cell (agAddr r.val (r.val * 16 + k.val)))).isSome := by
  intro r k; rw [hin r k]; rfl

/-- **`SoundLaunch` for the shared-frontend K2 launch (`DISPATCH_BLOCK_NUM ∈ {1, 2}`):**
unconditionally discharges all 7 `SoundLaunch` obligations including `RosterDiscipline` on the
rostered 2-thread `T.sync_threads()` CTA barriers. -/
theorem k2_soundLaunch_of {d : Nat} (hd : d = 1 ∨ d = 2) (w : CellWrites) :
    SoundLaunch (k2CursorLaunch d w) where
  localNext := k2CursorLaunch_localNext d w
  footprints := k2CursorLaunch_footprints hd w
  pidLength := k2CursorLaunch_pidLength hd w
  groups := k2CursorLaunch_groups d w
  nestedPath s sched f run x hx y hy a hxa hya := by
    have inv := k2StateInv_run hd w s run
    have hown : ∀ o ∈ f.history, o.program? = some a → o.owner = a := by
      intro o ho hpa
      cases o with
      | segment b _ _ => simp [Occurrence.program?] at hpa; exact hpa
      | issued b em =>
        simp [Occurrence.program?] at hpa; subst hpa
        exact (inv.histOk _ ho).1.symm
      | delivered _ _ _ => simp [Occurrence.program?] at hpa
    rw [hown x hx hxa, hown y hy hya]
    exact Or.inl (by cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf])
  uniqueThreadPath s sched f run x hx y hy c g t hxo hyo a b hxa hyb := by
    have inv := k2StateInv_run hd w s run
    have hown : ∀ o ∈ f.history, ∀ p, o.program? = some p → o.owner = p := by
      intro o ho p hpa
      cases o with
      | segment _ _ _ => simp [Occurrence.program?] at hpa; exact hpa
      | issued _ em => simp [Occurrence.program?] at hpa; subst hpa; exact (inv.histOk _ ho).1.symm
      | delivered _ _ _ => simp [Occurrence.program?] at hpa
    rw [← hown x hx a hxa, ← hown y hy b hyb, hxo, hyo]
  rosters s sched f run := (k2StateInv_run hd w s run).rosterDisc

theorem k2_soundLaunch (w : CellWrites) : SoundLaunch (k2CursorLaunch 2 w) :=
  k2_soundLaunch_of (Or.inr rfl) w

/-- **Repaired K2 is Data-Race-Free (`DRF`) across ALL schedules and ALL initial states.** -/
theorem k2_drf (w : CellWrites) (init : DistState) : DRF (k2CursorLaunch 2 w) init := by
  intro cs f run
  have inv := k2StateInv_run (Or.inr rfl) w init run
  rintro ⟨i, j, x, y, p, k1, k2, m1, m2, hij, hi, hj, hacc1, hacc2, hwr, _, hnhb⟩
  have hchar : ∀ {o : Occurrence} {k : AccessKind} {m : Dist.Mode},
      K2HistOcc 2 init o → o.access p k m →
      ∃ r : Fin 3, ∃ pid : Fin 2, ∃ t : Fin 2,
        o.program? = some (k2Thread r.val pid.val t.val) ∧
        ((k = .load ∧ ∃ j : Fin 8, p = agAddr r.val (r.val * 16 + (t.val * 8 + j.val))) ∨
         (k = .store ∧ ∃ j : Fin 8, p = agAddr ((r.val + pid.val + 1) % 3) (r.val * 16 + (t.val * 8 + j.val))) ∨
         (k = .store ∧ t.val = 0 ∧ p = sigAddr ((r.val + pid.val + 1) % 3) r.val)) := by
    intro o k m ho ha
    cases o with
    | segment _ rd wr =>
      obtain ⟨rfl, rfl⟩ := ho
      cases k <;> cases m <;> simp [Occurrence.access] at ha
    | delivered _ _ _ => exact ho.elim
    | issued prog em =>
      obtain ⟨hprog, r, pid, t, hpd, rfl, hvalid⟩ := ho
      simp only [Occurrence.access] at ha
      rcases hvalid with ⟨j, rfl⟩ | ⟨j, rfl⟩ | rfl | rfl | ⟨ht0, rfl⟩
      · simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at ha
        obtain ⟨rfl, rfl, _⟩ := ha
        exact ⟨r, ⟨pid.val, hpd⟩, t, rfl, Or.inl ⟨rfl, j, rfl⟩⟩
      · simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at ha
        obtain ⟨rfl, rfl, _⟩ := ha
        exact ⟨r, ⟨pid.val, hpd⟩, t, rfl, Or.inr (Or.inl ⟨rfl, j, rfl⟩)⟩
      · simp [Event.accesses, Bump.accesses, k2PhaseObj, SyncCut.phaseObject] at ha
      · simp [Event.accesses, k2PhaseObj, SyncCut.phaseObject] at ha
      · simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at ha
        obtain ⟨rfl, rfl, _⟩ := ha
        exact ⟨r, ⟨pid.val, hpd⟩, t, rfl, Or.inr (Or.inr ⟨rfl, ht0, rfl⟩)⟩
  obtain ⟨r1, pid1, t1, hp1, hc1⟩ := hchar (inv.histOk x (List.mem_of_getElem? hi)) hacc1
  obtain ⟨r2, pid2, t2, hp2, hc2⟩ := hchar (inv.histOk y (List.mem_of_getElem? hj)) hacc2
  have hsame : k2Thread r1.val pid1.val t1.val = k2Thread r2.val pid2.val t2.val := by
    rcases hc1 with ⟨rfl, j1, h1⟩ | ⟨rfl, j1, h1⟩ | ⟨rfl, ht1, h1⟩ <;>
    rcases hc2 with ⟨rfl, j2, h2⟩ | ⟨rfl, j2, h2⟩ | ⟨rfl, ht2, h2⟩
    · simp [AccessKind.writes] at hwr
    · rw [h1, agAddr_eq_iff] at h2
      have hrEq : r1.val = r2.val := by omega
      exact absurd (hrEq ▸ h2.1.symm) (mod3_peer_ne r2.isLt pid2.isLt)
    · rw [h1] at h2; exact absurd h2 (agAddr_ne_sigAddr _ _ _ _)
    · rw [h1, agAddr_eq_iff] at h2
      have hrEq : r1.val = r2.val := by omega
      exact absurd (hrEq ▸ h2.1) (mod3_peer_ne r1.isLt pid1.isLt)
    · rw [h1] at h2
      obtain ⟨hrr, hpp, htt, _⟩ := k2_cell_ne_of_diff_owner r1.isLt pid1.isLt t1.isLt j1.isLt
        r2.isLt pid2.isLt t2.isLt j2.isLt h2
      rw [k2Thread_eq_iff]; exact ⟨hrr, hpp, htt⟩
    · rw [h1] at h2; exact absurd h2 (agAddr_ne_sigAddr _ _ _ _)
    · rw [h1] at h2; exact absurd h2.symm (agAddr_ne_sigAddr _ _ _ _)
    · rw [h1] at h2; exact absurd h2.symm (agAddr_ne_sigAddr _ _ _ _)
    · rw [h1, sigAddr_eq_iff] at h2
      obtain ⟨hsp, hrEq⟩ := h2
      have hpp := mod3_peer_inj r2.isLt pid1.isLt pid2.isLt (hrEq ▸ hsp)
      rw [k2Thread_eq_iff]; exact ⟨hrEq, hpp, by omega⟩
  rw [hsame] at hp1
  exact hnhb (.single ⟨x, y, hi, hj, hij, Or.inl ⟨_, hp1, hp2⟩⟩)

/-- **Repaired K2 is Fault-Free (`¬ Fault`) on every reachable prefix from any staged FP16 input.** -/
theorem k2_no_fault (w : CellWrites) (init : DistState) (x : RankTensor 3 (Fin 1 × Fin 16))
    (hin : K2Inputs x init) {cs f}
    (run : Run (k2CursorLaunch 2 w) ((k2CursorLaunch 2 w).initial init) cs f) :
    ¬ Fault (k2CursorLaunch 2 w) f := by
  have inv := k2StateInv_run (Or.inr rfl) w init run
  rintro (⟨a, cur, hpc, hnoStep, hnotBlk⟩ | ⟨o, ho, _⟩)
  · have haPart : ∃ r : Fin 3, ∃ pid : Fin 3, ∃ t : Fin 2, a = k2Thread r.val pid.val t.val := by
      by_contra hnone
      rw [inv.nonPartNone a (fun r pid t hr hp ht heq => hnone ⟨⟨r, hr⟩, ⟨pid, hp⟩, ⟨t, ht⟩, heq⟩)] at hpc
      cases hpc
    obtain ⟨r, pid, t, rfl⟩ := haPart
    have hsegOwner : ∀ s : K2PC, s.owner = k2Thread r.val pid.val t.val →
        (((k2CursorLaunch 2 w).program (k2Thread r.val pid.val t.val)).segment s).agent =
          k2Thread r.val pid.val t.val := by
      intro s hs
      unfold k2CursorLaunch k2ScopeProg
      dsimp only
      rw [if_pos hs, k2RawLaunch_program_repaired w r pid t]
      cases s.pc with
      | error _ => exact k2Args_threadAgent r.val pid.val t
      | ok p => exact k2Args_threadAgent r.val pid.val t
    have hcanSeg : ∀ (p : Cursor) (hsc : _),
        cur = .ready (K2PC.mk (k2Thread r.val pid.val t.val) (.ok p) hsc) →
        ((((k2CursorLaunch 2 w).program (k2Thread r.val pid.val t.val)).segment
          (K2PC.mk (k2Thread r.val pid.val t.val) (.ok p) hsc)).reads f.mem = ∅ ∧
         (((k2CursorLaunch 2 w).program (k2Thread r.val pid.val t.val)).segment
          (K2PC.mk (k2Thread r.val pid.val t.val) (.ok p) hsc)).writes f.mem = ∅ ∧
         (((k2CursorLaunch 2 w).program (k2Thread r.val pid.val t.val)).segment
          (K2PC.mk (k2Thread r.val pid.val t.val) (.ok p) hsc)).run f.mem = some f.mem) → False := by
      intro p hsc hcur ⟨hR, hW, hRun⟩
      subst hcur
      apply hnoStep
      refine ⟨_, step.segment hpc rfl (hsegOwner _ rfl) ?_ hRun⟩
      intro q hq; rw [hR, hW] at hq; simp at hq
    have hnoInFlight : ∀ q, ¬ InFlight f.trace q := by
      intro q ⟨tr, hpos, _⟩
      simp only [Transfer.pending] at hpos
      have hpos' : 0 < List.countP (fun x => decide (x.2 = Event.initiate tr)) f.trace := by omega
      rw [List.countP_pos_iff] at hpos'
      obtain ⟨ae, hae, hinit⟩ := hpos'
      obtain ⟨o, ho, heo⟩ := List.mem_filterMap.mp hae
      have ho' := inv.histOk o ho
      cases o with
      | segment _ _ _ => simp [Occurrence.event?] at heo
      | delivered _ _ _ => exact ho'.elim
      | issued _ em =>
        simp only [Occurrence.event?, Option.some.injEq] at heo; subst heo
        obtain ⟨_, _, _, _, _, _, hv⟩ := ho'
        rcases hv with ⟨_, rfl⟩ | ⟨_, rfl⟩ | rfl | rfl | ⟨_, rfl⟩ <;> simp at hinit
    have hnoPendFence : ∀ em, ¬ PendingFence f.toMachine em := by
      intro em hpf
      rcases hpf with ⟨old, hold, _⟩ | ⟨_, old, hold, _⟩ <;> rw [inv.noPending] at hold <;> cases hold
    have hwithinSelf : (k2Thread r.val pid.val t.val).within (k2Thread r.val pid.val t.val) := by
      simp [k2Thread, Agent.within]
    by_cases hpd : pid.val < 2
    · obtain ⟨pos, hmatch, _, _, _, _, _, hnoErr⟩ := inv.activePos r pid hpd t
      cases pos with
      | finished => rw [hmatch] at hpc; cases hpc
      | readyErr n hn msg => exact hnoErr (k2_inputs_supported hin) n hn msg rfl
      | readyInit =>
        obtain ⟨hsc, hcur⟩ := hmatch; rw [hcur] at hpc; injection hpc with hcur'
        have hl := k2CursorLaunch_step_emit (Or.inr rfl) w r pid t (k2InitCur 2 r.val pid.val t.val)
          (k2InitNames_scoped r.val pid.val t.val) _ _ _ (k2PutLoad_cont_scoped r.val pid.val t.val 1)
          f.mem (k2_stage_init_active (Nat.le_refl 2) r pid t hpd f.mem)
        exact hcanSeg _ hsc hcur'.symm ⟨hl.1, hl.2.1, hl.2.2.1⟩
      | readyLoad j hj =>
        obtain ⟨hsc, hcur⟩ := hmatch; rw [hcur] at hpc; injection hpc with hcur'
        have hl := k2CursorLaunch_step_emit (Or.inr rfl) w r pid t
          (k2PutCur r.val pid.val t.val (2 * j.val) none)
          (k2PutCur_scoped r.val pid.val t.val (2 * j.val) none (fun _ h => by cases h)) _ _ _
          (k2PutLoad_cont_scoped r.val pid.val t.val (2 * j.val + 1))
          f.mem (k2_stage_put_load r ⟨pid.val, hpd⟩ t j f.mem)
        exact hcanSeg _ hsc hcur'.symm ⟨hl.1, hl.2.1, hl.2.2.1⟩
      | readyStore j v c =>
        obtain ⟨hof, _, hsc, hcur⟩ := hmatch; rw [hcur] at hpc; injection hpc with hcur'
        have hvNonReg : ∀ reg, some v ≠ some (.region reg) := by
          intro reg h; injection h with h'; subst h'; simp [PutCut.ofScalar] at hof
        have hl := k2CursorLaunch_step_emit (Or.inr rfl) w r pid t
          (k2PutCur r.val pid.val t.val (2 * j.val + 1) (some v))
          (k2PutCur_scoped r.val pid.val t.val (2 * j.val + 1) (some v) hvNonReg) _ _ _
          (fun _ q hq => by
            injection hq with hq'; subst hq'
            split
            · exact k2PutCur_scoped r.val pid.val t.val (2 * j.val + 2) none (fun _ h => by cases h)
            · exact k2ActiveNames_scoped r.val pid.val t.val)
          f.mem (k2_stage_put_store r ⟨pid.val, hpd⟩ t j v c hof f.mem)
        exact hcanSeg _ hsc hcur'.symm ⟨hl.1, hl.2.1, hl.2.2.1⟩
      | readySyncArr =>
        obtain ⟨hsc, hcur⟩ := hmatch; rw [hcur] at hpc; injection hpc with hcur'
        have hl := k2CursorLaunch_step_emit (Or.inr rfl) w r pid t
          (k2SyncArrCur r.val pid.val t.val) (k2ActiveNames_scoped r.val pid.val t.val) _ _ _
          (fun _ q hq => by
            injection hq with hq'; subst hq'
            intro n reg hm; rcases List.mem_cons.mp hm with hm | hm
            · cases hm
            · exact k2ActiveNames_scoped r.val pid.val t.val n reg hm)
          f.mem (k2_stage_sync_arr r ⟨pid.val, hpd⟩ t f.mem)
        exact hcanSeg _ hsc hcur'.symm ⟨hl.1, hl.2.1, hl.2.2.1⟩
      | readySyncWait =>
        obtain ⟨hsc, hcur⟩ := hmatch; rw [hcur] at hpc; injection hpc with hcur'
        have hl := k2CursorLaunch_step_emit (Or.inr rfl) w r pid t
          (k2SyncWaitCur r.val pid.val t.val)
          (fun n reg hm => by
            rcases List.mem_cons.mp hm with hm | hm
            · cases hm
            · exact k2ActiveNames_scoped r.val pid.val t.val n reg hm) _ _ _
          (fun _ q hq => by
            injection hq with hq'; subst hq'
            intro n reg hm; rcases List.mem_cons.mp hm with hm | hm
            · cases hm
            · rcases List.mem_cons.mp hm with hm | hm
              · cases hm
              · exact k2ActiveNames_scoped r.val pid.val t.val n reg hm)
          f.mem (k2_stage_sync_wait r ⟨pid.val, hpd⟩ t f.mem)
        exact hcanSeg _ hsc hcur'.symm ⟨hl.1, hl.2.1, hl.2.2.1⟩
      | readyAfterSync =>
        obtain ⟨hsc, hcur⟩ := hmatch; rw [hcur] at hpc; injection hpc with hcur'
        have hscAS : Expr.Scoped (k2Thread r.val pid.val t.val) (k2AfterSyncCur r.val pid.val t.val).names := by
          intro n reg hm; rcases List.mem_cons.mp hm with hm | hm
          · cases hm
          · rcases List.mem_cons.mp hm with hm | hm
            · cases hm
            · exact k2ActiveNames_scoped r.val pid.val t.val n reg hm
        fin_cases t
        · have hl := k2CursorLaunch_step_emit (Or.inr rfl) w r pid ⟨0, by decide⟩
            (k2AfterSyncCur r.val pid.val 0) hscAS _ _ _
            (fun _ q hq => by injection hq with hq'; subst hq'; exact hscAS)
            f.mem (k2_stage_after_sync_t0 r ⟨pid.val, hpd⟩ f.mem)
          exact hcanSeg _ hsc hcur'.symm ⟨hl.1, hl.2.1, hl.2.2.1⟩
        · have hl := k2CursorLaunch_step_finish (Or.inr rfl) w r pid ⟨1, by decide⟩
            (k2AfterSyncCur r.val pid.val 1) hscAS f.mem (k2_stage_after_sync_t1 r ⟨pid.val, hpd⟩ f.mem)
          exact hcanSeg _ hsc hcur'.symm ⟨hl.1, hl.2.1, hl.2.2.1⟩
      | readyDone =>
        obtain ⟨ht0, hsc, hcur⟩ := hmatch
        have htZero : t = ⟨0, by decide⟩ := Fin.ext ht0; subst htZero
        rw [hcur] at hpc; injection hpc with hcur'
        have hscD : Expr.Scoped (k2Thread r.val pid.val 0) (k2DoneCur r.val pid.val 0).names := by
          intro n reg hm; rcases List.mem_cons.mp hm with hm | hm
          · cases hm
          · rcases List.mem_cons.mp hm with hm | hm
            · cases hm
            · exact k2ActiveNames_scoped r.val pid.val 0 n reg hm
        have hl := k2CursorLaunch_step_finish (Or.inr rfl) w r pid ⟨0, by decide⟩
          (k2DoneCur r.val pid.val 0) hscD f.mem (k2_stage_done r ⟨pid.val, hpd⟩ f.mem)
        exact hcanSeg _ hsc hcur'.symm ⟨hl.1, hl.2.1, hl.2.2.1⟩
      | waitLoad j =>
        obtain ⟨k', hcur, _⟩ := hmatch; rw [hcur] at hpc; injection hpc with hcur'; subst hcur'
        apply hnoStep
        refine ⟨_, step.fire hcur (fun _ hx => by simp at hx; subst hx; exact hwithinSelf)
          (.cons (fun _ q _ hq => by simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩; exact k2_acc_ag _ _ _)
            (fun _ q _ _ => hnoInFlight q) (hnoPendFence _) (.load _ _ _) (.nil _))⟩
      | waitStore j c =>
        obtain ⟨_, k', hcur, _⟩ := hmatch; rw [hcur] at hpc; injection hpc with hcur'; subst hcur'
        apply hnoStep
        refine ⟨_, step.fire hcur (fun _ hx => by simp at hx; subst hx; exact hwithinSelf)
          (.cons (fun _ q _ hq => by simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩; exact k2_acc_ag _ _ _)
            (fun _ q _ _ => hnoInFlight q) (hnoPendFence _) (.store _ _ _ _) (.nil _))⟩
      | waitSyncArr =>
        obtain ⟨k', hcur, _⟩ := hmatch; rw [hcur] at hpc; injection hpc with hcur'; subst hcur'
        apply hnoStep
        refine ⟨_, step.fire hcur (fun _ hx => by simp at hx; subst hx; exact hwithinSelf)
          (.cons (fun _ _ _ hq => by simp [Event.accesses, Bump.accesses, k2PhaseObj, SyncCut.phaseObject] at hq)
            (fun _ q _ _ => hnoInFlight q) (hnoPendFence _)
            (.bump _ _ (Counter.value (k2CursorLaunch 2 w).initialCount f.trace (k2PhaseObj r.val pid.val))
              (fun _ => by simp [Machine.count?, k2PhaseObj, SyncCut.phaseObject])) (.nil _))⟩
      | waitSyncWait =>
        obtain ⟨k', hcur, _⟩ := hmatch; rw [hcur] at hpc; injection hpc with hcur'; subst hcur'
        let actual := Counter.value (k2CursorLaunch 2 w).initialCount f.trace (k2PhaseObj r.val pid.val)
        by_cases henab : Cmp.ge.holds actual 2
        · apply hnoStep
          refine ⟨_, step.fire hcur (fun _ hx => by simp at hx; subst hx; exact hwithinSelf)
            (.cons (fun _ _ _ hq => by simp [Event.accesses, k2PhaseObj, SyncCut.phaseObject] at hq)
              (fun _ q _ _ => hnoInFlight q) (hnoPendFence _)
              (.wait _ _ _ _ _ actual (by simp [Machine.count?, k2PhaseObj, SyncCut.phaseObject, actual]) henab) (.nil _))⟩
        · apply hnotBlk
          refine ⟨fun _ hx => by simp at hx; subst hx; exact hwithinSelf,
            [], _, [], f.toMachine, [], rfl, .nil _,
            fun _ _ _ hq => by simp [Event.accesses, k2PhaseObj, SyncCut.phaseObject] at hq,
            fun _ q _ _ => hnoInFlight q,
            Or.inr ⟨k2PhaseObj r.val pid.val, .ge, 2, .atomic .cta .acquire, actual, rfl, rfl,
              by simp [Machine.count?, k2PhaseObj, SyncCut.phaseObject, actual], henab⟩⟩
      | waitSt =>
        obtain ⟨_, k', hcur, _⟩ := hmatch; rw [hcur] at hpc; injection hpc with hcur'; subst hcur'
        apply hnoStep
        refine ⟨_, step.fire hcur (fun _ hx => by simp at hx; subst hx; exact hwithinSelf)
          (.cons (fun _ q _ hq => by simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩; exact k2_acc_sig _ _ _)
            (fun _ q _ _ => hnoInFlight q) (hnoPendFence _) (.store _ _ _ _) (.nil _))⟩
    · have hge : 2 ≤ pid.val := Nat.le_of_not_lt hpd
      rcases inv.inactivePos r pid hge t with hnone | ⟨hsc, hcur⟩
      · rw [hnone] at hpc; cases hpc
      · rw [hcur] at hpc; injection hpc with hcur'
        have hl := k2CursorLaunch_step_finish (Or.inr rfl) w r pid t
          (k2InitCur 2 r.val pid.val t.val) (k2InitNames_scoped r.val pid.val t.val)
          f.mem (k2_stage_init_inactive (Nat.le_refl 2) r pid t hge f.mem)
        exact hcanSeg _ hsc hcur'.symm ⟨hl.1, hl.2.1, hl.2.2.1⟩
  · rw [inv.noPending] at ho; cases ho

/-- **Every completed schedule of `k2CursorLaunch 2 w` produces the exact S7 `allGather` tensor
across all 3 ranks × 3 slices × 16 columns and sets every `signal_buffer[dst, src] = 1`.** -/
theorem k2_post (w : CellWrites) (init : DistState) (x : RankTensor 3 (Fin 1 × Fin 16))
    (hin : K2Inputs x init) (hsig : K2HostSignals init) {cs f}
    (run : Run (k2CursorLaunch 2 w) ((k2CursorLaunch 2 w).initial init) cs f)
    (done : Complete f) :
    K2Result x f.mem ∧ K2Signals f.mem := by
  have inv := k2StateInv_run (Or.inr rfl) w init run
  constructor
  · intro dst src k
    rw [allGather_apply]
    by_cases heq : dst = src
    · subst heq; rw [inv.memSelf.1 dst k]; exact hin dst k
    · let pid : Fin 3 := if dst.val = (src.val + 1) % 3 then ⟨0, by decide⟩ else ⟨1, by decide⟩
      have hpd : pid.val < 2 := by dsimp [pid]; split <;> decide
      have hpeer : (src.val + pid.val + 1) % 3 = dst.val := by
        dsimp [pid]; split <;> omega
      let t : Fin 2 := ⟨k.val / 8, by omega⟩
      let j : Fin 8 := ⟨k.val % 8, by omega⟩
      have hkEq : t.val * 8 + j.val = k.val := by dsimp [t, j]; omega
      obtain ⟨pos, hmatch, hmemW, _, _, _, _, _⟩ := inv.activePos src pid hpd t
      have hpcNone : f.pc (k2Thread src.val pid.val t.val) = none := done.1 _
      have hfin : pos = .finished := by
        cases pos with
        | finished => rfl
        | readyInit | readyLoad _ _ | readySyncArr | readySyncWait | readyAfterSync | readyErr _ _ _ =>
          obtain ⟨_, h⟩ := hmatch; rw [hpcNone] at h; cases h
        | readyDone =>
          obtain ⟨_, _, h⟩ := hmatch; rw [hpcNone] at h; cases h
        | readyStore _ _ _ =>
          obtain ⟨_, _, _, h⟩ := hmatch; rw [hpcNone] at h; cases h
        | waitLoad _ | waitSyncArr | waitSyncWait =>
          obtain ⟨_, h, _⟩ := hmatch; rw [hpcNone] at h; cases h
        | waitStore _ _ | waitSt =>
          obtain ⟨_, _, h, _⟩ := hmatch; rw [hpcNone] at h; cases h
      subst hfin
      have h2j : 2 * j.val + 2 ≤ K2ActivePos.finished.stepCount t.val := by
        simp [K2ActivePos.stepCount]; split <;> omega
      have hmc := (hmemW j h2j).1
      rw [hpeer, hkEq] at hmc
      rw [hmc]; exact hin src k
  · intro dst src
    by_cases heq : dst = src
    · subst heq; rw [inv.memSelf.2 dst]; exact hsig dst
    · let pid : Fin 3 := if dst.val = (src.val + 1) % 3 then ⟨0, by decide⟩ else ⟨1, by decide⟩
      have hpd : pid.val < 2 := by dsimp [pid]; split <;> decide
      have hpeer : (src.val + pid.val + 1) % 3 = dst.val := by
        dsimp [pid]; split <;> omega
      obtain ⟨pos, hmatch, _, hsigW, _, _, _, _⟩ := inv.activePos src pid hpd ⟨0, by decide⟩
      have hpcNone : f.pc (k2Thread src.val pid.val 0) = none := done.1 _
      have hfin : pos = .finished := by
        cases pos with
        | finished => rfl
        | readyInit | readyLoad _ _ | readySyncArr | readySyncWait | readyAfterSync | readyErr _ _ _ =>
          obtain ⟨_, h⟩ := hmatch; rw [hpcNone] at h; cases h
        | readyDone =>
          obtain ⟨_, _, h⟩ := hmatch; rw [hpcNone] at h; cases h
        | readyStore _ _ _ =>
          obtain ⟨_, _, _, h⟩ := hmatch; rw [hpcNone] at h; cases h
        | waitLoad _ | waitSyncArr | waitSyncWait =>
          obtain ⟨_, h, _⟩ := hmatch; rw [hpcNone] at h; cases h
        | waitStore _ _ | waitSt =>
          obtain ⟨_, _, h, _⟩ := hmatch; rw [hpcNone] at h; cases h
      subst hfin
      have hmc := hsigW rfl (by simp [K2ActivePos.stepCount])
      rwa [hpeer] at hmc

/-- **Multi-thread CTA barrier publication invariant (`k2_signal_publishes_payload`):**
In EVERY reachable run of `k2CursorLaunch 2 w` from any staged FP16 input, once thread `0` of
active CTA `(r, pid)` has issued its `T.st` release to `sigAddr peer r` (at `iSt`), ALL 16
payload cells `agAddr peer (r * 16 + k)` (`k : Fin 16`, spanning BOTH thread 0's `0..7` AND
thread 1's `8..15`!) are ALREADY written with `.of .fp16 (x r (0, k))`, AND every payload store
happens-before (`HB`) `iSt` (via PO for thread 0, and via `PO ; RoundEdge ; PO` across
`T.sync_threads()` for thread 1)! -/
theorem k2_signal_publishes_payload (w : CellWrites) (init : DistState)
    (x : RankTensor 3 (Fin 1 × Fin 16)) (hin : K2Inputs x init) {cs f}
    (run : Run (k2CursorLaunch 2 w) ((k2CursorLaunch 2 w).initial init) cs f)
    {r : Fin 3} {pid : Fin 2} {iSig : Nat}
    (hSig : f.history[iSig]? = some (Occurrence.issued (k2Thread r.val pid.val 0)
      ⟨k2Thread r.val pid.val 0,
       .access .store (sigAddr ((r.val + pid.val + 1) % 3) r.val) (.atomic .sys .release),
       .store (.of .nat 1)⟩)) :
    let peer := (r.val + pid.val + 1) % 3
    ∀ k : Fin 16,
      f.mem.cell (agAddr peer (r.val * 16 + k.val)) = .of .fp16 (x r (0, k)) ∧
      ∃ iPay, iPay < iSig ∧
        HB (k2CursorLaunch 2 w) f.history (agAddr peer (r.val * 16 + k.val)) iPay iSig := by
  intro peer k
  have inv := k2StateInv_run (Or.inr rfl) w init run
  have hpid3 : pid.val < 3 := by omega
  obtain ⟨pos0, _, _, _, _, _, hiWait0, _⟩ := inv.activePos r ⟨pid.val, hpid3⟩ pid.isLt ⟨0, by decide⟩
  -- Find the prefix configuration `s_pre` where `iSig` was appended
  have hfireGroupPref : ∀ {l : Launch K2PC} {a : Agent} {m1 m2 : Machine} {es : List Emission} {vs : List (Option MemCell)},
      FireGroup l a m1 es m2 vs → m1.history <+: m2.history := by
    intro l a m1 m2 es vs hg
    induction hg with
    | nil => exact List.prefix_rfl
    | cons _ _ _ hfire _ ih =>
      cases hfire <;> exact List.IsPrefix.trans ⟨[_], rfl⟩ ih
  have hstepPref : ∀ {s1 s2 : Config K2PC} {ch1}, step (k2CursorLaunch 2 w) s1 ch1 s2 →
      s1.history <+: s2.history := by
    intro s1 s2 ch1 st1
    cases st1 with
    | segment _ _ _ _ _ => exact ⟨[_], rfl⟩
    | fire _ _ ev => exact hfireGroupPref ev
    | deliver _ _ _ _ _ _ _ => exact ⟨[_], rfl⟩
  have hrunPref : ∀ {s1 s2 : Config K2PC} {cs1}, Run (k2CursorLaunch 2 w) s1 cs1 s2 →
      s1.history <+: s2.history := by
    intro s1 s2 cs1 r1
    induction r1 with
    | nil => exact List.prefix_rfl
    | cons st1 _ ih1 => exact List.IsPrefix.trans (hstepPref st1) ih1
  have hprefix : ∃ s_pre f_pre,
      step (k2CursorLaunch 2 w) s_pre (.agent (k2Thread r.val pid.val 0)) f_pre ∧
      s_pre.history.length = iSig ∧
      f_pre.history <+: f.history ∧
      K2StateInv 2 w init s_pre ∧
      (∃ pos0', MatchesActive 2 init r ⟨pid.val, hpid3⟩ ⟨0, by decide⟩ pos0'
        (s_pre.pc (k2Thread r.val pid.val 0)) ∧ pos0' = .waitSt) := by
    suffices ∀ {s : Config K2PC} {cs' : Schedule} {g : Config K2PC},
        K2StateInv 2 w init s →
        Run (k2CursorLaunch 2 w) s cs' g →
        s.history.length ≤ iSig →
        g.history[iSig]? = some (Occurrence.issued (k2Thread r.val pid.val 0)
          ⟨k2Thread r.val pid.val 0,
           .access .store (sigAddr peer r.val) (.atomic .sys .release),
           .store (.of .nat 1)⟩) →
        ∃ s_pre f_pre,
          step (k2CursorLaunch 2 w) s_pre (.agent (k2Thread r.val pid.val 0)) f_pre ∧
          s_pre.history.length = iSig ∧
          f_pre.history <+: g.history ∧
          K2StateInv 2 w init s_pre ∧
          (∃ pos0', MatchesActive 2 init r ⟨pid.val, hpid3⟩ ⟨0, by decide⟩ pos0'
            (s_pre.pc (k2Thread r.val pid.val 0)) ∧ pos0' = .waitSt) from
      this (k2StateInv_initial (Or.inr rfl) w init) run (Nat.zero_le _) hSig
    intro s cs' g hs hr hle hg
    induction hr with
    | @nil s0 =>
      have hlt : iSig < s0.history.length := (List.getElem?_eq_some_iff.mp hg).1
      omega
    | @cons s t u ch cs'' st rest ih =>
      have htInv := k2StateInv_step (Or.inr rfl) w init hs st
      by_cases hltT : t.history.length ≤ iSig
      · exact ih htInv hltT hg
      · -- `s.history.length ≤ iSig < t.history.length`: THIS step `st` appended `iSig`!
        have hprefTU : t.history <+: u.history := hrunPref rest
        have hgt : t.history[iSig]? = some (Occurrence.issued (k2Thread r.val pid.val 0)
            ⟨k2Thread r.val pid.val 0,
             .access .store (sigAddr peer r.val) (.atomic .sys .release),
             .store (.of .nat 1)⟩) := by
          obtain ⟨suff, hsuff⟩ := hprefTU
          rw [← hsuff, List.getElem?_append_left (Nat.lt_of_not_le hltT)] at hg
          exact hg
        cases st with
        | segment _ _ _ _ _ =>
          have heqLen : iSig = s.history.length := by simp at hltT; omega
          rw [heqLen, List.getElem?_append_right (Nat.le_refl _)] at hgt
          simp at hgt
        | deliver outstanding _ _ _ _ _ _ =>
          simp [hs.noPending] at outstanding
        | fire atPC owned ev =>
          rename_i a0 h0 t0 k0 fin0 vs0
          have ha0 : ∃ r0 : Fin 3, ∃ p0 : Fin 3, ∃ t0' : Fin 2, a0 = k2Thread r0.val p0.val t0'.val := by
            by_contra hnone
            rw [hs.nonPartNone a0 (fun r0 p0 t0' h1 h2 h3 he => hnone ⟨⟨r0, h1⟩, ⟨p0, h2⟩, ⟨t0', h3⟩, he⟩)] at atPC
            cases atPC
          obtain ⟨r0, p0, t0', rfl⟩ := ha0
          by_cases hp0 : p0.val < 2
          · obtain ⟨pos0, hm0, _, _, _, _, _, _⟩ := hs.activePos r0 p0 hp0 t0'
            cases pos0 with
            | readyInit | readyLoad _ _ | readyErr _ _ _ | readySyncArr | readySyncWait | readyAfterSync =>
              obtain ⟨_, hp⟩ := hm0; rw [hp] at atPC; cases atPC
            | readyDone =>
              obtain ⟨_, _, hp⟩ := hm0; rw [hp] at atPC; cases atPC
            | readyStore _ _ _ =>
              obtain ⟨_, _, _, hp⟩ := hm0; rw [hp] at atPC; cases atPC
            | finished =>
              rw [hm0] at atPC; cases atPC
            | waitLoad _ | waitSyncArr | waitSyncWait =>
              obtain ⟨_, hp, _⟩ := hm0; rw [hp] at atPC; injection atPC with h'; cases h'
              cases ev with
              | cons _ _ _ hfire hrest =>
                cases hrest with
                | nil =>
                  have heqLen : iSig = s.history.length := by cases hfire; simp at hltT; omega
                  cases hfire
                  rw [heqLen, List.getElem?_append_right (Nat.le_refl _)] at hgt
                  simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq,
                    Occurrence.issued.injEq, Emission.mk.injEq] at hgt
                  obtain ⟨-, -, hEv, -⟩ := hgt; cases hEv
            | waitStore _ _ =>
              obtain ⟨_, _, hp, _⟩ := hm0; rw [hp] at atPC; injection atPC with h'; cases h'
              cases ev with
              | cons _ _ _ hfire hrest =>
                cases hrest with
                | nil =>
                  have heqLen : iSig = s.history.length := by cases hfire; simp at hltT; omega
                  cases hfire with
                  | store =>
                    rw [heqLen, List.getElem?_append_right (Nat.le_refl _)] at hgt
                    simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq,
                      Occurrence.issued.injEq, Emission.mk.injEq] at hgt
                    obtain ⟨-, -, hEv, -⟩ := hgt
                    injection hEv with _ _ hM; cases hM
            | waitSt =>
              obtain ⟨ht0Eq, _, hp, hk0⟩ := hm0; rw [hp] at atPC; injection atPC with h'; cases h'
              cases ev with
              | cons hacc hnf hpf hfire hrest =>
                cases hrest with
                | nil =>
                  have heqLen : iSig = s.history.length := by cases hfire; simp at hltT; omega
                  cases hfire with
                  | store =>
                    rw [heqLen, List.getElem?_append_right (Nat.le_refl _)] at hgt
                    simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq,
                      Occurrence.issued.injEq, Emission.mk.injEq] at hgt
                    obtain ⟨hTh, -, -, -⟩ := hgt
                    rw [k2Thread_eq_iff] at hTh
                    obtain ⟨hrEq, hpEq, htEq⟩ := hTh
                    have : r0 = r := Fin.ext hrEq
                    have : p0 = ⟨pid.val, hpid3⟩ := Fin.ext hpEq
                    have : t0' = ⟨0, by decide⟩ := Fin.ext htEq
                    subst r0 p0 t0'
                    refine ⟨s, _, step.fire hp owned (.cons hacc hnf hpf (.store _ _ _ _) (.nil _)),
                      heqLen.symm, hprefTU, hs, .waitSt, ⟨rfl, _, hp, hk0⟩, rfl⟩
          · rcases hs.inactivePos r0 p0 (Nat.le_of_not_lt hp0) t0' with hnone | ⟨_, hp⟩
            · rw [hnone] at atPC; cases atPC
            · rw [hp] at atPC; cases atPC
  obtain ⟨sp, fp, hstp, hlenp, hpref, hinvp, _, hm0, rfl⟩ := hprefix
  -- From `hinvp` on `sp`, `t = 0` is at `waitSt` (`stepCount = 18`), so `hiWait` holds on `sp`!
  obtain ⟨pos0, hm0', _, _, _, _, hiWaitP, _⟩ := hinvp.activePos r ⟨pid.val, hpid3⟩ pid.isLt ⟨0, by decide⟩
  have hpos0Eq : pos0 = .waitSt := by
    obtain ⟨_, _, hp1, _⟩ := hm0
    cases pos0 with
    | waitSt => rfl
    | finished => rw [hp1] at hm0'; cases hm0'
    | readyInit | readyLoad _ _ | readyErr _ _ _ | readySyncArr | readySyncWait | readyAfterSync =>
      obtain ⟨_, h⟩ := hm0'; rw [hp1] at h; cases h
    | readyDone => obtain ⟨_, _, h⟩ := hm0'; rw [hp1] at h; cases h
    | readyStore _ _ _ => obtain ⟨_, _, _, h⟩ := hm0'; rw [hp1] at h; cases h
    | waitLoad _ | waitSyncArr | waitSyncWait =>
      obtain ⟨_, h, _⟩ := hm0'; rw [hp1] at h; injection h with h'; injection h' with h''; injection h'' with _ hEv _; cases hEv
    | waitStore _ _ =>
      obtain ⟨_, _, h, _⟩ := hm0'; rw [hp1] at h; injection h with h'; injection h' with h''; injection h'' with _ hEv _
      injection hEv with _ _ hM; cases hM
  subst hpos0Eq
  obtain ⟨iW, hiW, hArrs⟩ := hiWaitP (by simp [K2ActivePos.stepCount])
  have hiWlt : iW < iSig := by rw [← hlenp]; exact (List.getElem?_eq_some_iff.mp hiW).1
  let t : Fin 2 := ⟨k.val / 8, by omega⟩
  let j : Fin 8 := ⟨k.val % 8, by omega⟩
  have hkEq : t.val * 8 + j.val = k.val := by dsimp [t, j]; omega
  obtain ⟨iA, hiAlt, hiA, hre⟩ := hArrs t
  -- On `sp`, thread `t` has already arrived (`iA < iW`), so `posT.stepCount ≥ 17`, so all 8 stores of `t` precede `iA`!
  obtain ⟨posT, _, hmemWT, _, harrT, hiArrT, _, _⟩ := hinvp.activePos r ⟨pid.val, hpid3⟩ pid.isLt t
  have h17T : 17 ≤ posT.stepCount t.val := by
    have hge1 : 1 ≤ Trace.arrivals sp.trace (k2Thread r.val pid.val t.val) (k2PhaseObj r.val pid.val) :=
      arrivals_ge_one_of_mem (List.mem_filterMap.mpr ⟨_, List.mem_of_getElem? hiA, rfl⟩) rfl
    rw [harrT] at hge1
    split at hge1 <;> omega
  obtain ⟨iA', hiA', hsts⟩ := hiArrT h17T
  have hspPrefF : sp.history <+: f.history := List.IsPrefix.trans (hstepPref hstp) hpref
  have hmemF : f.mem.cell (agAddr peer (r.val * 16 + k.val)) = .of .fp16 (x r (0, k)) := by
    obtain ⟨posTf, _, hmemWTf, _, harrTf, _, _, _⟩ := inv.activePos r ⟨pid.val, hpid3⟩ pid.isLt t
    have hiAf : f.history[iA]? = some (Occurrence.issued (k2Thread r.val pid.val t.val)
        ⟨k2Thread r.val pid.val t.val, .bump ⟨k2PhaseObj r.val pid.val, .add, 1, .atomic .cta .release⟩, .noValue⟩) := by
      obtain ⟨suff, hsuff⟩ := hspPrefF
      rw [← hsuff, List.getElem?_append_left (Nat.lt_trans hiAlt (by rw [hlenp]; exact hiWlt))]
      exact hiA
    have hge1f : 1 ≤ Trace.arrivals f.trace (k2Thread r.val pid.val t.val) (k2PhaseObj r.val pid.val) :=
      arrivals_ge_one_of_mem (List.mem_filterMap.mpr ⟨_, List.mem_of_getElem? hiAf, rfl⟩) rfl
    rw [harrTf] at hge1f
    have h17Tf : 17 ≤ posTf.stepCount t.val := by split at hge1f <;> omega
    have hmc := (hmemWTf j (by omega)).1
    rw [hkEq] at hmc
    rw [hmc]; exact hin r k
  refine ⟨hmemF, ?_⟩
  -- Build `HB` from `iSt < iA' = iA < iW < iSig`!
  have hiAeq : iA' = iA := by
    by_contra hne
    have hlt1 : iA' < sp.history.length := (List.getElem?_eq_some_iff.mp hiA').1
    have hlt2 : iA < sp.history.length := (List.getElem?_eq_some_iff.mp hiA).1
    have hge2 : 2 ≤ Trace.arrivals sp.trace (k2Thread r.val pid.val t.val) (k2PhaseObj r.val pid.val) := by
      have hsub : ∀ {xs : List Occurrence} {a b : Nat},
          a < b →
          xs[a]? = some (Occurrence.issued (k2Thread r.val pid.val t.val)
            ⟨k2Thread r.val pid.val t.val,
             .bump ⟨k2PhaseObj r.val pid.val, .add, 1, .atomic .cta .release⟩, .noValue⟩) →
          xs[b]? = some (Occurrence.issued (k2Thread r.val pid.val t.val)
            ⟨k2Thread r.val pid.val t.val,
             .bump ⟨k2PhaseObj r.val pid.val, .add, 1, .atomic .cta .release⟩, .noValue⟩) →
          2 ≤ (xs.filterMap Occurrence.event?).countP
            (fun y => decide (y.1 = k2Thread r.val pid.val t.val ∧
              y.2.bump?.map Bump.counter = some (k2PhaseObj r.val pid.val))) := by
        intro xs a b hab ha hb
        have hsp : xs = xs.take (a + 1) ++ xs.drop (a + 1) := (List.take_append_drop _ _).symm
        rw [hsp, List.filterMap_append, List.countP_append]
        have hmem1 : (k2Thread r.val pid.val t.val,
            Event.bump ⟨k2PhaseObj r.val pid.val, .add, 1, .atomic .cta .release⟩) ∈
            (xs.take (a + 1)).filterMap Occurrence.event? := by
          refine List.mem_filterMap.mpr ⟨.issued (k2Thread r.val pid.val t.val)
            ⟨k2Thread r.val pid.val t.val,
             .bump ⟨k2PhaseObj r.val pid.val, .add, 1, .atomic .cta .release⟩, .noValue⟩, ?_, rfl⟩
          exact List.mem_of_getElem? (by rw [List.getElem?_take_of_lt (Nat.lt_succ_self a)]; exact ha)
        have hmem2 : (k2Thread r.val pid.val t.val,
            Event.bump ⟨k2PhaseObj r.val pid.val, .add, 1, .atomic .cta .release⟩) ∈
            (xs.drop (a + 1)).filterMap Occurrence.event? := by
          refine List.mem_filterMap.mpr ⟨.issued (k2Thread r.val pid.val t.val)
            ⟨k2Thread r.val pid.val t.val,
             .bump ⟨k2PhaseObj r.val pid.val, .add, 1, .atomic .cta .release⟩, .noValue⟩, ?_, rfl⟩
          exact List.mem_of_getElem? (by
            rw [List.getElem?_drop, show a + 1 + (b - (a + 1)) = b by omega]; exact hb)
        have h1 : 0 < ((xs.take (a + 1)).filterMap Occurrence.event?).countP
            (fun y => decide (y.1 = k2Thread r.val pid.val t.val ∧
              y.2.bump?.map Bump.counter = some (k2PhaseObj r.val pid.val))) :=
          List.countP_pos_iff.mpr ⟨_, hmem1, by simp [Event.bump?]⟩
        have h2 : 0 < ((xs.drop (a + 1)).filterMap Occurrence.event?).countP
            (fun y => decide (y.1 = k2Thread r.val pid.val t.val ∧
              y.2.bump?.map Bump.counter = some (k2PhaseObj r.val pid.val))) :=
          List.countP_pos_iff.mpr ⟨_, hmem2, by simp [Event.bump?]⟩
        omega
      rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
      · exact hsub hlt hiA' hiA
      · exact hsub hgt hiA hiA'
    rw [harrT] at hge2; split at hge2 <;> omega
  subst iA'
  obtain ⟨iSt, hiStlt, hiSt⟩ := hsts j
  obtain ⟨suff, hsuff⟩ := hspPrefF
  have hliftRE : ∀ {q}, RoundEdge (k2CursorLaunch 2 w) sp.history q iA iW →
      RoundEdge (k2CursorLaunch 2 w) f.history q iA iW := by
    intro q hre0
    have haux : ∀ xs, RoundEdge (k2CursorLaunch 2 w) (sp.history ++ xs) q iA iW := fun xs => by
      induction xs using List.reverseRecOn with
      | nil => simpa using hre0
      | append_singleton xs o ih =>
        rw [← List.append_assoc]; exact roundEdge_append ih o
    rw [← hsuff]; exact haux suff
  have hiStF : f.history[iSt]? = some (Occurrence.issued (k2Thread r.val pid.val t.val)
      ⟨k2Thread r.val pid.val t.val,
       .access .store (agAddr peer (r.val * 16 + (t.val * 8 + j.val))) .plain,
       .store (init.cell (agAddr r.val (r.val * 16 + (t.val * 8 + j.val))))⟩) := by
    rw [← hsuff, List.getElem?_append_left (Nat.lt_trans hiStlt (Nat.lt_trans hiAlt (by rw [hlenp]; exact hiWlt)))]
    exact hiSt
  have hiAF : f.history[iA]? = some (Occurrence.issued (k2Thread r.val pid.val t.val)
      ⟨k2Thread r.val pid.val t.val,
       .bump ⟨k2PhaseObj r.val pid.val, .add, 1, .atomic .cta .release⟩, .noValue⟩) := by
    rw [← hsuff, List.getElem?_append_left (Nat.lt_trans hiAlt (by rw [hlenp]; exact hiWlt))]
    exact hiA
  have hiWF : f.history[iW]? = some (Occurrence.issued (k2Thread r.val pid.val 0)
      ⟨k2Thread r.val pid.val 0,
       .wait (k2PhaseObj r.val pid.val) .ge 2 (.atomic .cta .acquire), .noValue⟩) := by
    rw [← hsuff, List.getElem?_append_left (by rw [hlenp]; exact hiWlt)]
    exact hiW
  refine ⟨iSt, Nat.lt_trans hiStlt (Nat.lt_trans hiAlt hiWlt), ?_⟩
  have h1 : HB (k2CursorLaunch 2 w) f.history (agAddr peer (r.val * 16 + k.val)) iSt iA :=
    .single ⟨_, _, hiStF, hiAF, hiStlt, Or.inl ⟨_, rfl, rfl⟩⟩
  have h2 : HB (k2CursorLaunch 2 w) f.history (agAddr peer (r.val * 16 + k.val)) iA iW :=
    .single ⟨_, _, hiAF, hiWF, hiAlt, Or.inr (Or.inl (hliftRE (hre _)))⟩
  have h3 : HB (k2CursorLaunch 2 w) f.history (agAddr peer (r.val * 16 + k.val)) iW iSig :=
    .single ⟨_, _, hiWF, hSig, hiWlt, Or.inl ⟨_, rfl, rfl⟩⟩
  exact Relation.TransGen.trans h1 (Relation.TransGen.trans h2 h3)

/-! ## 7. Constructive Completing Run (`Completes`), `ImplementsAll`, and Concrete Witness -/

private theorem run_trans {P : Type} {l : Launch P} {s t u : Config P} {cs1 cs2 : Schedule}
    (r1 : Run l s cs1 t) (r2 : Run l t cs2 u) : Run l s (cs1 ++ cs2) u := by
  induction r1 with
  | nil => exact r2
  | cons st _ ih => exact Run.cons st (ih r2)

private theorem k2_no_inFlight_of_inv {d : Nat} {w : CellWrites} {init : DistState} {s : Config K2PC}
    (inv : K2StateInv d w init s) (q : Addr) : ¬ InFlight s.trace q := by
  intro ⟨tr, hpos, _⟩
  simp only [Transfer.pending] at hpos
  have hpos' : 0 < List.countP (fun x => decide (x.2 = Event.initiate tr)) s.trace := by omega
  rw [List.countP_pos_iff] at hpos'
  obtain ⟨ae, hae, hinit⟩ := hpos'
  obtain ⟨o, ho, heo⟩ := List.mem_filterMap.mp hae
  have ho' := inv.histOk o ho
  cases o with
  | segment _ _ _ => simp [Occurrence.event?] at heo
  | delivered _ _ _ => exact ho'.elim
  | issued _ em =>
    simp only [Occurrence.event?, Option.some.injEq] at heo; subst heo
    obtain ⟨_, _, _, _, _, _, hv⟩ := ho'
    rcases hv with ⟨_, rfl⟩ | ⟨_, rfl⟩ | rfl | rfl | ⟨_, rfl⟩ <;> simp at hinit

private theorem k2_no_pendFence_of_inv {d : Nat} {w : CellWrites} {init : DistState} {s : Config K2PC}
    (inv : K2StateInv d w init s) (em : Emission) : ¬ PendingFence s.toMachine em := by
  intro hpf
  rcases hpf with ⟨old, hold, _⟩ | ⟨_, old, hold, _⟩ <;> rw [inv.noPending] at hold <;> cases hold

private theorem k2_seg_agent {d : Nat} (hd : d = 1 ∨ d = 2) (w : CellWrites)
    (r : Fin 3) (pid : Fin 3) (t : Fin 2) (pc : K2PC) (ho : pc.owner = k2Thread r.val pid.val t.val) :
    (((k2CursorLaunch d w).program (k2Thread r.val pid.val t.val)).segment pc).agent =
      k2Thread r.val pid.val t.val := by
  unfold k2CursorLaunch k2ScopeProg
  dsimp only
  rw [if_pos ho]
  have hraw : (k2RawLaunch d w).program (k2Thread r.val pid.val t.val) =
      Nested.programWithPutBlock (k2Args r.val pid.val t.val).worker k2SigRegion := by
    rcases hd with rfl | rfl
    · exact k2RawLaunch_program_missingPeer w r pid t
    · exact k2RawLaunch_program_repaired w r pid t
  rw [hraw]
  cases pc.pc <;> exact k2Args_threadAgent r.val pid.val t

/-- Execute one load-store pair `j` of `T.put_block` for active thread `(r, pid, t)`, stepping from
`readyInit` (when `j = 0`) or `readyLoad j` (when `j > 0`) to `readyLoad (j + 1)` (if `j + 1 < 8`)
or `readySyncArr` (if `j = 7`), preserving `K2StateInv` and all other agents' PCs. -/
private theorem k2_run_put_pair {d : Nat} (hd : d = 1 ∨ d = 2) (w : CellWrites) (init : DistState)
    (x : RankTensor 3 (Fin 1 × Fin 16)) (hin : K2Inputs x init)
    (r : Fin 3) (pid : Fin 3) (hpd : pid.val < d) (t : Fin 2) (j : Fin 8)
    {s : Config K2PC} (inv : K2StateInv d w init s)
    (hsc0 : _)
    (hpc : s.pc (k2Thread r.val pid.val t.val) = some (.ready
      (K2PC.mk (k2Thread r.val pid.val t.val)
        (.ok (if j.val = 0 then k2InitCur d r.val pid.val t.val
              else k2PutCur r.val pid.val t.val (2 * j.val) none)) hsc0))) :
    ∃ cs u, Run (k2CursorLaunch d w) s cs u ∧ K2StateInv d w init u ∧
      (∀ b, b ≠ k2Thread r.val pid.val t.val → u.pc b = s.pc b) ∧
      ∃ hsc', u.pc (k2Thread r.val pid.val t.val) = some (.ready
        (K2PC.mk (k2Thread r.val pid.val t.val)
          (.ok (if j.val + 1 < 8 then k2PutCur r.val pid.val t.val (2 * j.val + 2) none
                else k2SyncArrCur r.val pid.val t.val)) hsc')) := by
  have hd2 : d ≤ 2 := by omega
  have hpid2 : pid.val < 2 := by omega
  let a := k2Thread r.val pid.val t.val
  let peer := (r.val + pid.val + 1) % 3
  let srcAddr := agAddr r.val (r.val * 16 + (t.val * 8 + j.val))
  let dstAddr := agAddr peer (r.val * 16 + (t.val * 8 + j.val))
  have hwithin : a.within a := by simp [a, k2Thread, Agent.within]
  -- Step 1: Segment up to load of element `t*8 + j`
  have hliftL :
      (((k2CursorLaunch d w).program a).segment
        (K2PC.mk a (.ok (if j.val = 0 then k2InitCur d r.val pid.val t.val
          else k2PutCur r.val pid.val t.val (2 * j.val) none)) hsc0)).reads s.mem = ∅ ∧
      (((k2CursorLaunch d w).program a).segment
        (K2PC.mk a (.ok (if j.val = 0 then k2InitCur d r.val pid.val t.val
          else k2PutCur r.val pid.val t.val (2 * j.val) none)) hsc0)).writes s.mem = ∅ ∧
      (((k2CursorLaunch d w).program a).segment
        (K2PC.mk a (.ok (if j.val = 0 then k2InitCur d r.val pid.val t.val
          else k2PutCur r.val pid.val t.val (2 * j.val) none)) hsc0)).run s.mem = some s.mem ∧
      ((k2CursorLaunch d w).program a).next
        (K2PC.mk a (.ok (if j.val = 0 then k2InitCur d r.val pid.val t.val
          else k2PutCur r.val pid.val t.val (2 * j.val) none)) hsc0) s.mem =
        .emitGroup ⟨a, .access .load srcAddr .plain, .noValue⟩ []
          fun vs => K2PC.mk a (PutCut.loadResult (fun val => k2PutCur r.val pid.val t.val (2 * j.val + 1) val) vs)
            (k2PutLoad_cont_scoped r.val pid.val t.val (2 * j.val + 1) vs) := by
    by_cases hj0 : j.val = 0
    · simp only [hj0, ↓reduceIte, Nat.mul_zero]
      exact k2CursorLaunch_step_emit hd w r pid t (k2InitCur d r.val pid.val t.val)
        (k2InitNames_scoped r.val pid.val t.val) (.access .load srcAddr .plain) .noValue
        (PutCut.loadResult fun val => k2PutCur r.val pid.val t.val 1 val)
        (k2PutLoad_cont_scoped r.val pid.val t.val 1) s.mem
        (by simpa [srcAddr, hj0] using k2_stage_init_active hd2 r pid t hpd s.mem)
    · simp only [hj0, ↓reduceIte]
      exact k2CursorLaunch_step_emit hd w r pid t (k2PutCur r.val pid.val t.val (2 * j.val) none)
        (k2PutCur_scoped r.val pid.val t.val (2 * j.val) none (fun _ h => by cases h))
        (.access .load srcAddr .plain) .noValue
        (PutCut.loadResult fun val => k2PutCur r.val pid.val t.val (2 * j.val + 1) val)
        (k2PutLoad_cont_scoped r.val pid.val t.val (2 * j.val + 1)) s.mem
        (k2_stage_put_load r ⟨pid.val, hpid2⟩ t j s.mem)
  let pc0 : K2PC := K2PC.mk a (.ok (if j.val = 0 then k2InitCur d r.val pid.val t.val
    else k2PutCur r.val pid.val t.val (2 * j.val) none)) hsc0
  set s1 : Config K2PC := { s with
    mem := s.mem
    history := s.history ++ [Occurrence.segment a
      ((((k2CursorLaunch d w).program a).segment pc0).reads s.mem)
      ((((k2CursorLaunch d w).program a).segment pc0).writes s.mem)]
    pc := Function.update s.pc a (((k2CursorLaunch d w).program a).next pc0 s.mem).cursor }
  have st1 : step (k2CursorLaunch d w) s (.agent a) s1 :=
    step.segment hpc rfl (k2_seg_agent hd w r pid t pc0 rfl)
      (fun q hq => by rw [hliftL.1, hliftL.2.1] at hq; simp at hq) hliftL.2.2.1
  have inv1 : K2StateInv d w init s1 := k2StateInv_step hd w init inv st1
  -- Step 2: Fire load of `srcAddr`, which reads `.of .fp16 (x r (0, t*8+j))`
  have hpc1 : s1.pc a = some (.waiting ⟨a, .access .load srcAddr .plain, .noValue⟩ []
      fun vs => K2PC.mk a (PutCut.loadResult (fun val => k2PutCur r.val pid.val t.val (2 * j.val + 1) val) vs)
        (k2PutLoad_cont_scoped r.val pid.val t.val (2 * j.val + 1) vs)) := by
    dsimp only [s1, pc0]; rw [Function.update_self, hliftL.2.2.2]; rfl
  have hvalSrc : s1.mem.cell srcAddr = .of .fp16 (x r (0, ⟨t.val * 8 + j.val, by omega⟩)) := by
    have h1 := inv1.memSelf.1 r ⟨t.val * 8 + j.val, by omega⟩
    rw [h1]; exact hin r ⟨t.val * 8 + j.val, by omega⟩
  have st2 : step (k2CursorLaunch d w) s1 (.agent a) _ :=
    step.fire hpc1 (fun _ hx => by simp at hx; subst hx; exact hwithin)
      (.cons (fun _ q _ hq => by simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩; exact k2_acc_ag _ _ _)
        (fun _ q _ _ => k2_no_inFlight_of_inv inv1 q) (k2_no_pendFence_of_inv inv1 _)
        (.load a srcAddr .plain) (.nil _))
  set s2 : Config K2PC := {
    mem := s1.mem
    history := s1.history ++ [.issued a ⟨a, .access .load srcAddr .plain, .noValue⟩]
    pending := s1.pending
    pc := Function.update s1.pc a (some (.ready (K2PC.mk a
      (PutCut.loadResult (fun val => k2PutCur r.val pid.val t.val (2 * j.val + 1) val) [some (s1.mem.cell srcAddr)])
      (k2PutLoad_cont_scoped r.val pid.val t.val (2 * j.val + 1) [some (s1.mem.cell srcAddr)])))) }
  have inv2 : K2StateInv d w init s2 := k2StateInv_step hd w init inv1 st2
  let valSc : Expr.Scalar := .float .fp16 (x r (0, ⟨t.val * 8 + j.val, by omega⟩))
  let cellVal : MemCell := .of .fp16 (x r (0, ⟨t.val * 8 + j.val, by omega⟩))
  have hofSc : PutCut.ofScalar valSc = some cellVal := rfl
  have hloadRes : PutCut.loadResult (fun val => k2PutCur r.val pid.val t.val (2 * j.val + 1) val)
      [some (s1.mem.cell srcAddr)] = .ok (k2PutCur r.val pid.val t.val (2 * j.val + 1) (some valSc)) := by
    rw [hvalSrc]; rfl
  have hsc2 : ∀ p, (Except.ok (k2PutCur r.val pid.val t.val (2 * j.val + 1) (some valSc)) : Except String Cursor) = .ok p →
      Expr.Scoped a p.names := fun p hp => by
    cases hp; exact k2PutCur_scoped r.val pid.val t.val (2 * j.val + 1) (some valSc) (fun _ h => by dsimp [valSc] at h; cases h)
  have hpc2 : s2.pc a = some (.ready (K2PC.mk a
      (.ok (k2PutCur r.val pid.val t.val (2 * j.val + 1) (some valSc))) hsc2)) := by
    simp only [s2, Function.update_self, Option.some.injEq, Dist.Cursor.ready.injEq, K2PC.mk.injEq, true_and]
    exact hloadRes
  -- Step 3: Segment up to store of `cellVal` to `dstAddr`
  have hliftS := k2CursorLaunch_step_emit hd w r pid t
    (k2PutCur r.val pid.val t.val (2 * j.val + 1) (some valSc))
    (k2PutCur_scoped r.val pid.val t.val (2 * j.val + 1) (some valSc) (fun _ h => by dsimp [valSc] at h; cases h))
    (.access .store dstAddr .plain) (.store cellVal)
    (fun _ => .ok (if j.val + 1 < 8 then k2PutCur r.val pid.val t.val (2 * j.val + 2) none
      else k2SyncArrCur r.val pid.val t.val))
    (fun _ q hq => by
      injection hq with hq'; subst hq'
      split
      · exact k2PutCur_scoped r.val pid.val t.val (2 * j.val + 2) none (fun _ h => by cases h)
      · exact k2ActiveNames_scoped r.val pid.val t.val)
    s2.mem (k2_stage_put_store r ⟨pid.val, hpid2⟩ t j valSc cellVal hofSc s2.mem)
  let pc2 : K2PC := K2PC.mk a (.ok (k2PutCur r.val pid.val t.val (2 * j.val + 1) (some valSc))) hsc2
  set s3 : Config K2PC := { s2 with
    mem := s2.mem
    history := s2.history ++ [Occurrence.segment a
      ((((k2CursorLaunch d w).program a).segment pc2).reads s2.mem)
      ((((k2CursorLaunch d w).program a).segment pc2).writes s2.mem)]
    pc := Function.update s2.pc a (((k2CursorLaunch d w).program a).next pc2 s2.mem).cursor }
  have st3 : step (k2CursorLaunch d w) s2 (.agent a) s3 :=
    step.segment hpc2 rfl (k2_seg_agent hd w r pid t pc2 rfl)
      (fun q hq => by rw [hliftS.1, hliftS.2.1] at hq; simp at hq) hliftS.2.2.1
  have inv3 : K2StateInv d w init s3 := k2StateInv_step hd w init inv2 st3
  -- Step 4: Fire store of `cellVal` to `dstAddr`
  have hpc3 : s3.pc a = some (.waiting ⟨a, .access .store dstAddr .plain, .store cellVal⟩ []
      fun _ => K2PC.mk a (.ok (if j.val + 1 < 8 then k2PutCur r.val pid.val t.val (2 * j.val + 2) none
        else k2SyncArrCur r.val pid.val t.val))
        (fun q hq => by
          injection hq with hq'; subst hq'
          split
          · exact k2PutCur_scoped r.val pid.val t.val (2 * j.val + 2) none (fun _ h => by cases h)
          · exact k2ActiveNames_scoped r.val pid.val t.val)) := by
    dsimp only [s3, pc2]; rw [Function.update_self, hliftS.2.2.2]; rfl
  have st4 : step (k2CursorLaunch d w) s3 (.agent a) _ :=
    step.fire hpc3 (fun _ hx => by simp at hx; subst hx; exact hwithin)
      (.cons (fun _ q _ hq => by simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩; exact k2_acc_ag _ _ _)
        (fun _ q _ _ => k2_no_inFlight_of_inv inv3 q) (k2_no_pendFence_of_inv inv3 _)
        (.store a dstAddr .plain cellVal) (.nil _))
  have hsc4 : ∀ p, (Except.ok (if j.val + 1 < 8 then k2PutCur r.val pid.val t.val (2 * j.val + 2) none
      else k2SyncArrCur r.val pid.val t.val) : Except String Cursor) = .ok p → Expr.Scoped a p.names := by
    intro q hq
    injection hq with hq'; subst hq'
    split
    · exact k2PutCur_scoped r.val pid.val t.val (2 * j.val + 2) none (fun _ h => by cases h)
    · exact k2ActiveNames_scoped r.val pid.val t.val
  set s4 : Config K2PC := {
    mem := w.put s3.mem dstAddr cellVal
    history := s3.history ++ [.issued a ⟨a, .access .store dstAddr .plain, .store cellVal⟩]
    pending := s3.pending
    pc := Function.update s3.pc a (some (.ready (K2PC.mk a
      (.ok (if j.val + 1 < 8 then k2PutCur r.val pid.val t.val (2 * j.val + 2) none
        else k2SyncArrCur r.val pid.val t.val)) hsc4))) }
  have inv4 : K2StateInv d w init s4 := k2StateInv_step hd w init inv3 st4
  refine ⟨[.agent a, .agent a, .agent a, .agent a], s4,
    Run.cons st1 (Run.cons st2 (Run.cons st3 (Run.cons st4 (Run.nil _)))), inv4, ?_, hsc4, ?_⟩
  · intro b hb
    dsimp only [s4, s3, s2, s1]
    rw [Function.update_of_ne hb, Function.update_of_ne hb, Function.update_of_ne hb, Function.update_of_ne hb]
  · dsimp only [s4]
    rw [Function.update_self]

/-- Run all 8 `T.put_block` pairs and the `T.sync_threads()` arrival for one active thread `(r, pid, t)`. -/
private theorem k2_run_thread_to_barrier {d : Nat} (hd : d = 1 ∨ d = 2) (w : CellWrites)
    (init : DistState) (x : RankTensor 3 (Fin 1 × Fin 16)) (hin : K2Inputs x init)
    (r : Fin 3) (pid : Fin 3) (hpd : pid.val < d) (t : Fin 2)
    {s : Config K2PC} (inv : K2StateInv d w init s)
    (hsc0 : _)
    (hpc : s.pc (k2Thread r.val pid.val t.val) = some (.ready
      (K2PC.mk (k2Thread r.val pid.val t.val) (.ok (k2InitCur d r.val pid.val t.val)) hsc0))) :
    ∃ cs u, Run (k2CursorLaunch d w) s cs u ∧ K2StateInv d w init u ∧
      (∀ b, b ≠ k2Thread r.val pid.val t.val → u.pc b = s.pc b) ∧
      ∃ hsc', u.pc (k2Thread r.val pid.val t.val) = some (.ready
        (K2PC.mk (k2Thread r.val pid.val t.val) (.ok (k2SyncWaitCur r.val pid.val t.val)) hsc')) := by
  have hpid2 : pid.val < 2 := by omega
  let a := k2Thread r.val pid.val t.val
  have hwithin : a.within a := by simp [a, k2Thread, Agent.within]
  -- Loop over `rem = 8 - j`
  have hloop : ∀ (rem : Nat) (j : Nat) (hjr : j + rem = 8) {s0 : Config K2PC}
      (inv0 : K2StateInv d w init s0) (hsc : _)
      (hpc0 : s0.pc a = some (.ready (K2PC.mk a
        (.ok (if j = 0 then k2InitCur d r.val pid.val t.val
              else if j < 8 then k2PutCur r.val pid.val t.val (2 * j) none
              else k2SyncArrCur r.val pid.val t.val)) hsc))),
      ∃ cs u, Run (k2CursorLaunch d w) s0 cs u ∧ K2StateInv d w init u ∧
        (∀ b, b ≠ a → u.pc b = s0.pc b) ∧
        ∃ hsc', u.pc a = some (.ready (K2PC.mk a (.ok (k2SyncArrCur r.val pid.val t.val)) hsc')) := by
    intro rem
    induction rem with
    | zero =>
      intro j hjr s0 inv0 hsc hpc0
      have hj8 : j = 8 := by omega
      subst hj8
      simp only [show (8 : Nat) ≠ 0 by decide, show ¬ (8 : Nat) < 8 by decide, ↓reduceIte] at hpc0
      exact ⟨[], s0, .nil _, inv0, fun _ _ => rfl, hsc, hpc0⟩
    | succ rem' ih =>
      intro j hjr s0 inv0 hsc hpc0
      have hjlt : j < 8 := by omega
      have hsc0' : ∀ p, (Except.ok (if j = 0 then k2InitCur d r.val pid.val t.val
          else k2PutCur r.val pid.val t.val (2 * j) none) : Except String Cursor) = .ok p →
          Expr.Scoped a p.names := fun p hp => hsc p (by simpa [hjlt] using hp)
      have hpc0' : s0.pc a = some (.ready (K2PC.mk a
          (.ok (if j = 0 then k2InitCur d r.val pid.val t.val
                else k2PutCur r.val pid.val t.val (2 * j) none)) hsc0')) := by
        simpa [hjlt] using hpc0
      obtain ⟨cs1, s1, r1, inv1, hoth1, hsc1, hpc1⟩ :=
        k2_run_put_pair hd w init x hin r pid hpd t ⟨j, hjlt⟩ inv0 hsc0' hpc0'
      have hsc1' : ∀ p, (Except.ok (if j + 1 = 0 then k2InitCur d r.val pid.val t.val
            else if j + 1 < 8 then k2PutCur r.val pid.val t.val (2 * (j + 1)) none
            else k2SyncArrCur r.val pid.val t.val) : Except String Cursor) = .ok p →
          Expr.Scoped a p.names := fun p hp => hsc1 p (by simpa [Nat.mul_add] using hp)
      have hpc1' : s1.pc a = some (.ready (K2PC.mk a
          (.ok (if j + 1 = 0 then k2InitCur d r.val pid.val t.val
                else if j + 1 < 8 then k2PutCur r.val pid.val t.val (2 * (j + 1)) none
                else k2SyncArrCur r.val pid.val t.val)) hsc1')) := by
        simpa [Nat.mul_add] using hpc1
      obtain ⟨cs2, u, r2, inv2, hoth2, hsc2, hpc2⟩ :=
        ih (j + 1) (by omega) inv1 hsc1' hpc1'
      exact ⟨cs1 ++ cs2, u, run_trans r1 r2, inv2, fun b hb => (hoth2 b hb).trans (hoth1 b hb), hsc2, hpc2⟩
  obtain ⟨csP, sP, rP, invP, hothP, hscP, hpcP⟩ := hloop 8 0 rfl inv hsc0 (by simpa using hpc)
  -- Now run `syncArr` (segment + fire bump)
  have hliftA := k2CursorLaunch_step_emit hd w r pid t
    (k2SyncArrCur r.val pid.val t.val) (k2ActiveNames_scoped r.val pid.val t.val)
    (.bump ⟨k2PhaseObj r.val pid.val, .add, 1, .atomic .cta .release⟩) .noValue
    (fun _ => .ok (k2SyncWaitCur r.val pid.val t.val))
    (fun _ q hq => by
      injection hq with hq'; subst hq'
      intro n reg hm; rcases List.mem_cons.mp hm with hm | hm
      · cases hm
      · exact k2ActiveNames_scoped r.val pid.val t.val n reg hm)
    sP.mem (k2_stage_sync_arr r ⟨pid.val, hpid2⟩ t sP.mem)
  let pcP : K2PC := K2PC.mk a (.ok (k2SyncArrCur r.val pid.val t.val)) hscP
  set sA1 : Config K2PC := { sP with
    mem := sP.mem
    history := sP.history ++ [Occurrence.segment a
      ((((k2CursorLaunch d w).program a).segment pcP).reads sP.mem)
      ((((k2CursorLaunch d w).program a).segment pcP).writes sP.mem)]
    pc := Function.update sP.pc a (((k2CursorLaunch d w).program a).next pcP sP.mem).cursor }
  have st1 : step (k2CursorLaunch d w) sP (.agent a) sA1 :=
    step.segment hpcP rfl (k2_seg_agent hd w r pid t pcP rfl)
      (fun q hq => by rw [hliftA.1, hliftA.2.1] at hq; simp at hq) hliftA.2.2.1
  have invA1 : K2StateInv d w init sA1 := k2StateInv_step hd w init invP st1
  have hpcA1 : sA1.pc a = some (.waiting
      ⟨a, .bump ⟨k2PhaseObj r.val pid.val, .add, 1, .atomic .cta .release⟩, .noValue⟩ []
      fun _ => K2PC.mk a (.ok (k2SyncWaitCur r.val pid.val t.val))
        (fun q hq => by
          injection hq with hq'; subst hq'
          intro n reg hm; rcases List.mem_cons.mp hm with hm | hm
          · cases hm
          · exact k2ActiveNames_scoped r.val pid.val t.val n reg hm)) := by
    dsimp only [sA1, pcP]; rw [Function.update_self, hliftA.2.2.2]; rfl
  have st2 : step (k2CursorLaunch d w) sA1 (.agent a) _ :=
    step.fire hpcA1 (fun _ hx => by simp at hx; subst hx; exact hwithin)
      (.cons (fun _ _ _ hq => by simp [Event.accesses, Bump.accesses, k2PhaseObj, SyncCut.phaseObject] at hq)
        (fun _ q _ _ => k2_no_inFlight_of_inv invA1 q) (k2_no_pendFence_of_inv invA1 _)
        (.bump _ _ (Counter.value (k2CursorLaunch d w).initialCount sA1.trace (k2PhaseObj r.val pid.val))
          (fun _ => by simp [Machine.count?, k2PhaseObj, SyncCut.phaseObject])) (.nil _))
  have hscSWt : ∀ p, (Except.ok (k2SyncWaitCur r.val pid.val t.val) : Except String Cursor) = .ok p →
      Expr.Scoped a p.names := fun p hp => by
    injection hp with hp'; subst hp'
    intro n reg hm; rcases List.mem_cons.mp hm with hm | hm
    · cases hm
    · exact k2ActiveNames_scoped r.val pid.val t.val n reg hm
  set sA2 : Config K2PC := {
    mem := sA1.mem
    history := sA1.history ++ [.issued a ⟨a, .bump ⟨k2PhaseObj r.val pid.val, .add, 1, .atomic .cta .release⟩, .noValue⟩]
    pending := sA1.pending
    pc := Function.update sA1.pc a (some (.ready (K2PC.mk a (.ok (k2SyncWaitCur r.val pid.val t.val)) hscSWt))) }
  have invA2 : K2StateInv d w init sA2 := k2StateInv_step hd w init invA1 st2
  refine ⟨csP ++ [.agent a, .agent a], sA2,
    run_trans rP (Run.cons st1 (Run.cons st2 (Run.nil _))), invA2, ?_, hscSWt, ?_⟩
  · intro b hb
    dsimp only [sA2, sA1]
    rw [Function.update_of_ne hb, Function.update_of_ne hb, hothP b hb]
  · dsimp only [sA2]
    rw [Function.update_self]

/-- Complete both threads `t = 0` and `t = 1` of one active CTA `(r, pid)` (`pid < d`), synchronizing
them at `T.sync_threads()` (`arrivals = 2 ≥ 2`) and finishing `T.st` (for `t = 0`). -/
private theorem k2_run_active_cta {d : Nat} (hd : d = 1 ∨ d = 2) (w : CellWrites) (init : DistState)
    (x : RankTensor 3 (Fin 1 × Fin 16)) (hin : K2Inputs x init)
    (r : Fin 3) (pid : Fin 3) (hpd : pid.val < d)
    {s : Config K2PC} (inv : K2StateInv d w init s)
    (hsc0 : _) (hsc1 : _)
    (hpc0 : s.pc (k2Thread r.val pid.val 0) = some (.ready
      (K2PC.mk (k2Thread r.val pid.val 0) (.ok (k2InitCur d r.val pid.val 0)) hsc0)))
    (hpc1 : s.pc (k2Thread r.val pid.val 1) = some (.ready
      (K2PC.mk (k2Thread r.val pid.val 1) (.ok (k2InitCur d r.val pid.val 1)) hsc1))) :
    ∃ cs u, Run (k2CursorLaunch d w) s cs u ∧ K2StateInv d w init u ∧
      (∀ b, b ≠ k2Thread r.val pid.val 0 → b ≠ k2Thread r.val pid.val 1 → u.pc b = s.pc b) ∧
      u.pc (k2Thread r.val pid.val 0) = none ∧ u.pc (k2Thread r.val pid.val 1) = none := by
  have hpid2 : pid.val < 2 := by omega
  let a0 := k2Thread r.val pid.val 0
  let a1 := k2Thread r.val pid.val 1
  have hne01 : a0 ≠ a1 := by intro h; rw [k2Thread_eq_iff] at h; omega
  have hw0 : a0.within a0 := by simp [a0, k2Thread, Agent.within]
  have hw1 : a1.within a1 := by simp [a1, k2Thread, Agent.within]
  -- 1. Run `t = 0` to `readySyncWait`
  obtain ⟨cs1, s1, r1, inv1, hoth1, hscW0, hpcW0⟩ :=
    k2_run_thread_to_barrier hd w init x hin r pid hpd ⟨0, by decide⟩ inv hsc0 hpc0
  -- 2. Run `t = 1` to `readySyncWait`
  obtain ⟨cs2, s2, r2, inv2, hoth2, hscW1, hpcW1⟩ :=
    k2_run_thread_to_barrier hd w init x hin r pid hpd ⟨1, by decide⟩ inv1 hsc1
      (by rw [hoth1 a1 hne01.symm]; exact hpc1)
  -- Helper: in any state `s'` with `K2StateInv` where both `t=0` and `t=1` have arrived (`issued ≥ 17`),
  -- `Counter.value (initialCount) s'.trace (k2PhaseObj r pid) = 2 ≥ 2`!
  have hbarReady : ∀ {s' : Config K2PC}, K2StateInv d w init s' →
      (Trace.arrivals s'.trace a0 (k2PhaseObj r.val pid.val) = 1) →
      (Trace.arrivals s'.trace a1 (k2PhaseObj r.val pid.val) = 1) →
      Cmp.ge.holds (Counter.value (k2CursorLaunch d w).initialCount s'.trace (k2PhaseObj r.val pid.val)) 2 := by
    intro s' inv' ha0 ha1
    have hinitEq : (k2CursorLaunch d w).initialCount = fun _ => 0 := by funext c; cases c <;> rfl
    rw [hinitEq]
    have hsum := counter_value_eq_sum_two hne01 (k2PhaseObj r.val pid.val) s'.trace fun y hy b hb hbc => by
      obtain ⟨r0, p0, t0, _, hy1, rfl, _⟩ := k2_hist_bump_char inv'.histOk hy hb
      rw [k2PhaseObj_eq_iff] at hbc; obtain ⟨hr0, hp0⟩ := hbc; rw [hr0, hp0] at hy1
      refine ⟨?_, rfl, rfl⟩; fin_cases t0; exact Or.inl hy1; exact Or.inr hy1
    rw [hsum, ha0, ha1]; simp [Cmp.holds]
  have harr2_0 : Trace.arrivals s2.trace a0 (k2PhaseObj r.val pid.val) = 1 := by
    obtain ⟨pos0, hm0, _, _, ha0, _, _, _⟩ := inv2.activePos r pid hpd ⟨0, by decide⟩
    have hpcW0' : s2.pc a0 = some (.ready (K2PC.mk a0 (.ok (k2SyncWaitCur r.val pid.val 0)) hscW0)) := by
      rw [hoth2 a0 hne01]; exact hpcW0
    cases pos0 with
    | readySyncWait => simp [K2ActivePos.stepCount] at ha0; exact ha0
    | finished => rw [hpcW0'] at hm0; cases hm0
    | waitLoad _ | waitSyncArr | waitSyncWait => obtain ⟨_, h, _⟩ := hm0; rw [hpcW0'] at h; cases h
    | waitStore _ _ | waitSt => obtain ⟨_, _, h, _⟩ := hm0; rw [hpcW0'] at h; cases h
    | readyErr _ _ _ => obtain ⟨_, h⟩ := hm0; rw [hpcW0'] at h; injection h with h'; injection h' with h''; injection h'' with _ h'''; cases h'''
    | readyInit | readyLoad _ _ | readySyncArr | readyAfterSync =>
      obtain ⟨_, h⟩ := hm0; rw [hpcW0'] at h; simp [k2InitCur, k2PutCur, k2SyncArrCur, k2SyncWaitCur, k2AfterSyncCur] at h
    | readyDone =>
      obtain ⟨_, _, h⟩ := hm0; rw [hpcW0'] at h; simp [k2DoneCur, k2SyncWaitCur] at h
    | readyStore _ _ _ =>
      obtain ⟨_, _, _, h⟩ := hm0; rw [hpcW0'] at h; simp [k2PutCur, k2SyncWaitCur] at h
  have harr2_1 : Trace.arrivals s2.trace a1 (k2PhaseObj r.val pid.val) = 1 := by
    obtain ⟨pos1, hm1, _, _, ha1, _, _, _⟩ := inv2.activePos r pid hpd ⟨1, by decide⟩
    cases pos1 with
    | readySyncWait => simp [K2ActivePos.stepCount] at ha1; exact ha1
    | finished => rw [hpcW1] at hm1; cases hm1
    | waitLoad _ | waitSyncArr | waitSyncWait => obtain ⟨_, h, _⟩ := hm1; rw [hpcW1] at h; cases h
    | waitStore _ _ | waitSt => obtain ⟨_, _, h, _⟩ := hm1; rw [hpcW1] at h; cases h
    | readyErr _ _ _ => obtain ⟨_, h⟩ := hm1; rw [hpcW1] at h; injection h with h'; injection h' with h''; injection h'' with _ h'''; cases h'''
    | readyInit | readyLoad _ _ | readySyncArr | readyAfterSync =>
      obtain ⟨_, h⟩ := hm1; rw [hpcW1] at h; simp [k2InitCur, k2PutCur, k2SyncArrCur, k2SyncWaitCur, k2AfterSyncCur] at h
    | readyDone =>
      obtain ⟨_, _, h⟩ := hm1; rw [hpcW1] at h; simp [k2DoneCur, k2SyncWaitCur] at h
    | readyStore _ _ _ =>
      obtain ⟨_, _, _, h⟩ := hm1; rw [hpcW1] at h; simp [k2PutCur, k2SyncWaitCur] at h
  -- 3. Run `t = 0`: `syncWait` (seg + fire) → `afterSync` (`T.st` seg + fire) → `done` (seg → none)
  have hscSW : ∀ t' : Fin 2, Expr.Scoped (k2Thread r.val pid.val t'.val) (k2SyncWaitCur r.val pid.val t'.val).names := by
    intro t' n reg hm; rcases List.mem_cons.mp hm with hm | hm; cases hm
    exact k2ActiveNames_scoped r.val pid.val t'.val n reg hm
  have hscAS : ∀ t' : Fin 2, Expr.Scoped (k2Thread r.val pid.val t'.val) (k2AfterSyncCur r.val pid.val t'.val).names := by
    intro t' n reg hm; rcases List.mem_cons.mp hm with hm | hm; cases hm
    rcases List.mem_cons.mp hm with hm | hm; cases hm
    exact k2ActiveNames_scoped r.val pid.val t'.val n reg hm
  have hliftW0 := k2CursorLaunch_step_emit hd w r pid ⟨0, by decide⟩
    (k2SyncWaitCur r.val pid.val 0) (hscSW ⟨0, by decide⟩)
    (.wait (k2PhaseObj r.val pid.val) .ge 2 (.atomic .cta .acquire)) .noValue
    (fun _ => .ok (k2AfterSyncCur r.val pid.val 0))
    (fun _ q hq => by injection hq with hq'; subst hq'; exact hscAS ⟨0, by decide⟩)
    s2.mem (k2_stage_sync_wait r ⟨pid.val, hpid2⟩ ⟨0, by decide⟩ s2.mem)
  let pcW0 : K2PC := K2PC.mk a0 (.ok (k2SyncWaitCur r.val pid.val 0)) hscW0
  set s3 : Config K2PC := { s2 with
    mem := s2.mem
    history := s2.history ++ [Occurrence.segment a0
      ((((k2CursorLaunch d w).program a0).segment pcW0).reads s2.mem)
      ((((k2CursorLaunch d w).program a0).segment pcW0).writes s2.mem)]
    pc := Function.update s2.pc a0 (((k2CursorLaunch d w).program a0).next pcW0 s2.mem).cursor }
  have st3 : step (k2CursorLaunch d w) s2 (.agent a0) s3 :=
    step.segment (by rw [hoth2 a0 hne01]; exact hpcW0) rfl (k2_seg_agent hd w r pid ⟨0, by decide⟩ pcW0 rfl)
      (fun q hq => by rw [hliftW0.1, hliftW0.2.1] at hq; simp at hq) hliftW0.2.2.1
  have inv3 := k2StateInv_step hd w init inv2 st3
  have hpc3 : s3.pc a0 = some (.waiting ⟨a0, .wait (k2PhaseObj r.val pid.val) .ge 2 (.atomic .cta .acquire), .noValue⟩ []
      fun _ => K2PC.mk a0 (.ok (k2AfterSyncCur r.val pid.val 0))
        (fun _ hq => by injection hq with hq'; subst hq'; exact hscAS ⟨0, by decide⟩)) := by
    dsimp only [s3, pcW0]; rw [Function.update_self, hliftW0.2.2.2]; rfl
  have st4 : step (k2CursorLaunch d w) s3 (.agent a0) _ :=
    step.fire hpc3 (fun _ hx => by simp at hx; subst hx; exact hw0)
      (.cons (fun _ _ _ hq => by simp [Event.accesses, k2PhaseObj, SyncCut.phaseObject] at hq)
        (fun _ q _ _ => k2_no_inFlight_of_inv inv3 q) (k2_no_pendFence_of_inv inv3 _)
        (.wait a0 (k2PhaseObj r.val pid.val) .ge 2 (.atomic .cta .acquire) _
          (by simp [Machine.count?, k2PhaseObj, SyncCut.phaseObject])
          (hbarReady inv3 (by rw [trace_append_seg]; exact harr2_0) (by rw [trace_append_seg]; exact harr2_1)))
        (.nil _))
  set s4 : Config K2PC := {
    mem := s3.mem
    history := s3.history ++ [.issued a0 ⟨a0, .wait (k2PhaseObj r.val pid.val) .ge 2 (.atomic .cta .acquire), .noValue⟩]
    pending := s3.pending
    pc := Function.update s3.pc a0 (some (.ready (K2PC.mk a0 (.ok (k2AfterSyncCur r.val pid.val 0))
      (fun _ hq => by injection hq with hq'; subst hq'; exact hscAS ⟨0, by decide⟩)))) }
  have inv4 := k2StateInv_step hd w init inv3 st4
  have hliftSt := k2CursorLaunch_step_emit hd w r pid ⟨0, by decide⟩
    (k2AfterSyncCur r.val pid.val 0) (hscAS ⟨0, by decide⟩)
    (.access .store (sigAddr ((r.val + pid.val + 1) % 3) r.val) (.atomic .sys .release)) (.store (.of .nat 1))
    (fun _ => .ok (k2DoneCur r.val pid.val 0))
    (fun _ q hq => by injection hq with hq'; subst hq'; exact hscAS ⟨0, by decide⟩)
    s4.mem (k2_stage_after_sync_t0 r ⟨pid.val, hpid2⟩ s4.mem)
  let pcAS0 : K2PC := K2PC.mk a0 (.ok (k2AfterSyncCur r.val pid.val 0))
    (fun _ hq => by injection hq with hq'; subst hq'; exact hscAS ⟨0, by decide⟩)
  set s5 : Config K2PC := { s4 with
    mem := s4.mem
    history := s4.history ++ [Occurrence.segment a0
      ((((k2CursorLaunch d w).program a0).segment pcAS0).reads s4.mem)
      ((((k2CursorLaunch d w).program a0).segment pcAS0).writes s4.mem)]
    pc := Function.update s4.pc a0 (((k2CursorLaunch d w).program a0).next pcAS0 s4.mem).cursor }
  have st5 : step (k2CursorLaunch d w) s4 (.agent a0) s5 :=
    step.segment (by simp [s4, Function.update_self, pcAS0]) rfl (k2_seg_agent hd w r pid ⟨0, by decide⟩ pcAS0 rfl)
      (fun q hq => by rw [hliftSt.1, hliftSt.2.1] at hq; simp at hq) hliftSt.2.2.1
  have inv5 := k2StateInv_step hd w init inv4 st5
  have hpc5 : s5.pc a0 = some (.waiting
      ⟨a0, .access .store (sigAddr ((r.val + pid.val + 1) % 3) r.val) (.atomic .sys .release), .store (.of .nat 1)⟩ []
      fun _ => K2PC.mk a0 (.ok (k2DoneCur r.val pid.val 0))
        (fun _ hq => by injection hq with hq'; subst hq'; exact hscAS ⟨0, by decide⟩)) := by
    dsimp only [s5, pcAS0]; rw [Function.update_self, hliftSt.2.2.2]; rfl
  have st6 : step (k2CursorLaunch d w) s5 (.agent a0) _ :=
    step.fire hpc5 (fun _ hx => by simp at hx; subst hx; exact hw0)
      (.cons (fun _ q _ hq => by simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩; exact k2_acc_sig _ _ _)
        (fun _ q _ _ => k2_no_inFlight_of_inv inv5 q) (k2_no_pendFence_of_inv inv5 _)
        (.store a0 _ _ _) (.nil _))
  set s6 : Config K2PC := {
    mem := w.put s5.mem (sigAddr ((r.val + pid.val + 1) % 3) r.val) (.of .nat 1)
    history := s5.history ++ [.issued a0 ⟨a0, .access .store (sigAddr ((r.val + pid.val + 1) % 3) r.val) (.atomic .sys .release), .store (.of .nat 1)⟩]
    pending := s5.pending
    pc := Function.update s5.pc a0 (some (.ready (K2PC.mk a0 (.ok (k2DoneCur r.val pid.val 0))
      (fun _ hq => by injection hq with hq'; subst hq'; exact hscAS ⟨0, by decide⟩)))) }
  have inv6 := k2StateInv_step hd w init inv5 st6
  have hliftD0 := k2CursorLaunch_step_finish hd w r pid ⟨0, by decide⟩
    (k2DoneCur r.val pid.val 0) (hscAS ⟨0, by decide⟩) s6.mem (k2_stage_done r ⟨pid.val, hpid2⟩ s6.mem)
  let pcD0 : K2PC := K2PC.mk a0 (.ok (k2DoneCur r.val pid.val 0))
    (fun _ hq => by injection hq with hq'; subst hq'; exact hscAS ⟨0, by decide⟩)
  set s7 : Config K2PC := { s6 with
    mem := s6.mem
    history := s6.history ++ [Occurrence.segment a0
      ((((k2CursorLaunch d w).program a0).segment pcD0).reads s6.mem)
      ((((k2CursorLaunch d w).program a0).segment pcD0).writes s6.mem)]
    pc := Function.update s6.pc a0 (((k2CursorLaunch d w).program a0).next pcD0 s6.mem).cursor }
  have st7 : step (k2CursorLaunch d w) s6 (.agent a0) s7 :=
    step.segment (by simp [s6, Function.update_self, pcD0]) rfl (k2_seg_agent hd w r pid ⟨0, by decide⟩ pcD0 rfl)
      (fun q hq => by rw [hliftD0.1, hliftD0.2.1] at hq; simp at hq) hliftD0.2.2.1
  have inv7 := k2StateInv_step hd w init inv6 st7
  -- 4. Run `t = 1`: `syncWait` (seg + fire) → `afterSync` (seg → none)
  have hpc7_1 : s7.pc a1 = some (.ready (K2PC.mk a1 (.ok (k2SyncWaitCur r.val pid.val 1)) hscW1)) := by
    dsimp only [s7, s6, s5, s4, s3]
    rw [Function.update_of_ne hne01.symm, Function.update_of_ne hne01.symm,
      Function.update_of_ne hne01.symm, Function.update_of_ne hne01.symm,
      Function.update_of_ne hne01.symm]
    exact hpcW1
  have hliftW1 := k2CursorLaunch_step_emit hd w r pid ⟨1, by decide⟩
    (k2SyncWaitCur r.val pid.val 1) (hscSW ⟨1, by decide⟩)
    (.wait (k2PhaseObj r.val pid.val) .ge 2 (.atomic .cta .acquire)) .noValue
    (fun _ => .ok (k2AfterSyncCur r.val pid.val 1))
    (fun _ q hq => by injection hq with hq'; subst hq'; exact hscAS ⟨1, by decide⟩)
    s7.mem (k2_stage_sync_wait r ⟨pid.val, hpid2⟩ ⟨1, by decide⟩ s7.mem)
  let pcW1 : K2PC := K2PC.mk a1 (.ok (k2SyncWaitCur r.val pid.val 1)) hscW1
  set s8 : Config K2PC := { s7 with
    mem := s7.mem
    history := s7.history ++ [Occurrence.segment a1
      ((((k2CursorLaunch d w).program a1).segment pcW1).reads s7.mem)
      ((((k2CursorLaunch d w).program a1).segment pcW1).writes s7.mem)]
    pc := Function.update s7.pc a1 (((k2CursorLaunch d w).program a1).next pcW1 s7.mem).cursor }
  have st8 : step (k2CursorLaunch d w) s7 (.agent a1) s8 :=
    step.segment hpc7_1 rfl (k2_seg_agent hd w r pid ⟨1, by decide⟩ pcW1 rfl)
      (fun q hq => by rw [hliftW1.1, hliftW1.2.1] at hq; simp at hq) hliftW1.2.2.1
  have inv8 := k2StateInv_step hd w init inv7 st8
  have htr8 : s8.trace = s2.trace ++
      [(a0, .wait (k2PhaseObj r.val pid.val) .ge 2 (.atomic .cta .acquire)),
       (a0, .access .store (sigAddr ((r.val + pid.val + 1) % 3) r.val) (.atomic .sys .release))] := by
    simp [s8, s7, s6, s5, s4, s3, Machine.trace, List.filterMap_append, Occurrence.event?]
  have harr8_0 : Trace.arrivals s8.trace a0 (k2PhaseObj r.val pid.val) = 1 := by
    rw [htr8, arrivals_append, harr2_0]; simp [Trace.arrivals, Event.bump?]
  have harr8_1 : Trace.arrivals s8.trace a1 (k2PhaseObj r.val pid.val) = 1 := by
    rw [htr8, arrivals_append, harr2_1]; simp [Trace.arrivals, Event.bump?]
  have hpc8 : s8.pc a1 = some (.waiting ⟨a1, .wait (k2PhaseObj r.val pid.val) .ge 2 (.atomic .cta .acquire), .noValue⟩ []
      fun _ => K2PC.mk a1 (.ok (k2AfterSyncCur r.val pid.val 1))
        (fun _ hq => by injection hq with hq'; subst hq'; exact hscAS ⟨1, by decide⟩)) := by
    dsimp only [s8, pcW1]; rw [Function.update_self, hliftW1.2.2.2]; rfl
  have st9 : step (k2CursorLaunch d w) s8 (.agent a1) _ :=
    step.fire hpc8 (fun _ hx => by simp at hx; subst hx; exact hw1)
      (.cons (fun _ _ _ hq => by simp [Event.accesses, k2PhaseObj, SyncCut.phaseObject] at hq)
        (fun _ q _ _ => k2_no_inFlight_of_inv inv8 q) (k2_no_pendFence_of_inv inv8 _)
        (.wait a1 (k2PhaseObj r.val pid.val) .ge 2 (.atomic .cta .acquire) _
          (by simp [Machine.count?, k2PhaseObj, SyncCut.phaseObject]) (hbarReady inv8 harr8_0 harr8_1))
        (.nil _))
  set s9 : Config K2PC := {
    mem := s8.mem
    history := s8.history ++ [.issued a1 ⟨a1, .wait (k2PhaseObj r.val pid.val) .ge 2 (.atomic .cta .acquire), .noValue⟩]
    pending := s8.pending
    pc := Function.update s8.pc a1 (some (.ready (K2PC.mk a1 (.ok (k2AfterSyncCur r.val pid.val 1))
      (fun _ hq => by injection hq with hq'; subst hq'; exact hscAS ⟨1, by decide⟩)))) }
  have inv9 := k2StateInv_step hd w init inv8 st9
  have hliftD1 := k2CursorLaunch_step_finish hd w r pid ⟨1, by decide⟩
    (k2AfterSyncCur r.val pid.val 1) (hscAS ⟨1, by decide⟩) s9.mem (k2_stage_after_sync_t1 r ⟨pid.val, hpid2⟩ s9.mem)
  let pcD1 : K2PC := K2PC.mk a1 (.ok (k2AfterSyncCur r.val pid.val 1))
    (fun _ hq => by injection hq with hq'; subst hq'; exact hscAS ⟨1, by decide⟩)
  set s10 : Config K2PC := { s9 with
    mem := s9.mem
    history := s9.history ++ [Occurrence.segment a1
      ((((k2CursorLaunch d w).program a1).segment pcD1).reads s9.mem)
      ((((k2CursorLaunch d w).program a1).segment pcD1).writes s9.mem)]
    pc := Function.update s9.pc a1 (((k2CursorLaunch d w).program a1).next pcD1 s9.mem).cursor }
  have st10 : step (k2CursorLaunch d w) s9 (.agent a1) s10 :=
    step.segment (by simp [s9, Function.update_self, pcD1]) rfl (k2_seg_agent hd w r pid ⟨1, by decide⟩ pcD1 rfl)
      (fun q hq => by rw [hliftD1.1, hliftD1.2.1] at hq; simp at hq) hliftD1.2.2.1
  have inv10 := k2StateInv_step hd w init inv9 st10
  have rTail : Run (k2CursorLaunch d w) s2 _ s10 :=
    Run.cons st3 (Run.cons st4 (Run.cons st5 (Run.cons st6 (Run.cons st7
      (Run.cons st8 (Run.cons st9 (Run.cons st10 (Run.nil _))))))))
  refine ⟨_, s10, run_trans r1 (run_trans r2 rTail), inv10, ?_, ?_, ?_⟩
  · intro b hb0 hb1
    dsimp only [s10, s9, s8, s7, s6, s5, s4, s3]
    rw [Function.update_of_ne hb1, Function.update_of_ne hb1, Function.update_of_ne hb1,
      Function.update_of_ne hb0, Function.update_of_ne hb0, Function.update_of_ne hb0,
      Function.update_of_ne hb0, Function.update_of_ne hb0, hoth2 b hb1, hoth1 b hb0]
  · dsimp only [s10, s9, s8, s7, pcD0]
    rw [Function.update_of_ne hne01, Function.update_of_ne hne01, Function.update_of_ne hne01,
      Function.update_self, hliftD0.2.2.2]; rfl
  · dsimp only [s10, pcD1]; rw [Function.update_self, hliftD1.2.2.2]; rfl

/-- Complete both threads `t = 0` and `t = 1` of an inactive CTA `(r, pid)` (`d ≤ pid`). -/
private theorem k2_run_inactive_cta {d : Nat} (hd : d = 1 ∨ d = 2) (w : CellWrites) (init : DistState)
    (r : Fin 3) (pid : Fin 3) (hpd : d ≤ pid.val)
    {s : Config K2PC} (inv : K2StateInv d w init s)
    (hsc0 : _) (hsc1 : _)
    (hpc0 : s.pc (k2Thread r.val pid.val 0) = some (.ready
      (K2PC.mk (k2Thread r.val pid.val 0) (.ok (k2InitCur d r.val pid.val 0)) hsc0)))
    (hpc1 : s.pc (k2Thread r.val pid.val 1) = some (.ready
      (K2PC.mk (k2Thread r.val pid.val 1) (.ok (k2InitCur d r.val pid.val 1)) hsc1))) :
    ∃ cs u, Run (k2CursorLaunch d w) s cs u ∧ K2StateInv d w init u ∧
      (∀ b, b ≠ k2Thread r.val pid.val 0 → b ≠ k2Thread r.val pid.val 1 → u.pc b = s.pc b) ∧
      u.pc (k2Thread r.val pid.val 0) = none ∧ u.pc (k2Thread r.val pid.val 1) = none := by
  have hd2 : d ≤ 2 := by omega
  let a0 := k2Thread r.val pid.val 0
  let a1 := k2Thread r.val pid.val 1
  have hne01 : a0 ≠ a1 := by intro h; rw [k2Thread_eq_iff] at h; omega
  have hlift0 := k2CursorLaunch_step_finish hd w r pid ⟨0, by decide⟩
    (k2InitCur d r.val pid.val 0) (k2InitNames_scoped r.val pid.val 0)
    s.mem (k2_stage_init_inactive hd2 r pid ⟨0, by decide⟩ hpd s.mem)
  let pc0 : K2PC := K2PC.mk a0 (.ok (k2InitCur d r.val pid.val 0)) hsc0
  set s1 : Config K2PC := { s with
    mem := s.mem
    history := s.history ++ [Occurrence.segment a0
      ((((k2CursorLaunch d w).program a0).segment pc0).reads s.mem)
      ((((k2CursorLaunch d w).program a0).segment pc0).writes s.mem)]
    pc := Function.update s.pc a0 (((k2CursorLaunch d w).program a0).next pc0 s.mem).cursor }
  have st1 : step (k2CursorLaunch d w) s (.agent a0) s1 :=
    step.segment hpc0 rfl (k2_seg_agent hd w r pid ⟨0, by decide⟩ pc0 rfl)
      (fun q hq => by rw [hlift0.1, hlift0.2.1] at hq; simp at hq) hlift0.2.2.1
  have inv1 := k2StateInv_step hd w init inv st1
  have hlift1 := k2CursorLaunch_step_finish hd w r pid ⟨1, by decide⟩
    (k2InitCur d r.val pid.val 1) (k2InitNames_scoped r.val pid.val 1)
    s1.mem (k2_stage_init_inactive hd2 r pid ⟨1, by decide⟩ hpd s1.mem)
  let pc1 : K2PC := K2PC.mk a1 (.ok (k2InitCur d r.val pid.val 1)) hsc1
  set s2 : Config K2PC := { s1 with
    mem := s1.mem
    history := s1.history ++ [Occurrence.segment a1
      ((((k2CursorLaunch d w).program a1).segment pc1).reads s1.mem)
      ((((k2CursorLaunch d w).program a1).segment pc1).writes s1.mem)]
    pc := Function.update s1.pc a1 (((k2CursorLaunch d w).program a1).next pc1 s1.mem).cursor }
  have st2 : step (k2CursorLaunch d w) s1 (.agent a1) s2 :=
    step.segment (by simp only [s1, Function.update_of_ne hne01.symm]; exact hpc1) rfl
      (k2_seg_agent hd w r pid ⟨1, by decide⟩ pc1 rfl)
      (fun q hq => by rw [hlift1.1, hlift1.2.1] at hq; simp at hq) hlift1.2.2.1
  have inv2 := k2StateInv_step hd w init inv1 st2
  refine ⟨[.agent a0, .agent a1], s2, Run.cons st1 (Run.cons st2 (Run.nil _)), inv2, ?_, ?_, ?_⟩
  · intro b hb0 hb1
    dsimp only [s2, s1]
    rw [Function.update_of_ne hb1, Function.update_of_ne hb0]
  · dsimp only [s2, s1, pc0]
    rw [Function.update_of_ne hne01, Function.update_self, hlift0.2.2.2]; rfl
  · dsimp only [s2, pc1]; rw [Function.update_self, hlift1.2.2.2]; rfl

/-- Constructive completing run of `k2CursorLaunch d w` (`d ∈ {1, 2}`) from any staged FP16 input. -/
private theorem k2_exists_complete_run {d : Nat} (hd : d = 1 ∨ d = 2) (w : CellWrites)
    (init : DistState) (x : RankTensor 3 (Fin 1 × Fin 16)) (hin : K2Inputs x init) :
    ∃ cs f, Run (k2CursorLaunch d w) ((k2CursorLaunch d w).initial init) cs f ∧ Complete f := by
  -- Run CTAs `idx = 0..8` (`r = idx / 3`, `pid = idx % 3`) sequentially
  have hstepCta : ∀ (idx : Nat) (hidx : idx < 9) {s : Config K2PC} (inv : K2StateInv d w init s),
      (∀ k < idx, ∀ t : Fin 2, s.pc (k2Thread (k / 3) (k % 3) t.val) = none) →
      (∀ k, idx ≤ k → k < 9 → ∀ t : Fin 2, ∃ hsc, s.pc (k2Thread (k / 3) (k % 3) t.val) =
        some (.ready (K2PC.mk (k2Thread (k / 3) (k % 3) t.val)
          (.ok (k2InitCur d (k / 3) (k % 3) t.val)) hsc))) →
      ∃ cs u, Run (k2CursorLaunch d w) s cs u ∧ K2StateInv d w init u ∧
        (∀ k < idx + 1, ∀ t : Fin 2, u.pc (k2Thread (k / 3) (k % 3) t.val) = none) ∧
        (∀ k, idx + 1 ≤ k → k < 9 → ∀ t : Fin 2, ∃ hsc, u.pc (k2Thread (k / 3) (k % 3) t.val) =
          some (.ready (K2PC.mk (k2Thread (k / 3) (k % 3) t.val)
            (.ok (k2InitCur d (k / 3) (k % 3) t.val)) hsc))) := by
    intro idx hidx s inv hdone hrem
    let r : Fin 3 := ⟨idx / 3, by omega⟩
    let pid : Fin 3 := ⟨idx % 3, by omega⟩
    obtain ⟨hsc0, hpc0⟩ := hrem idx (Nat.le_refl _) hidx ⟨0, by decide⟩
    obtain ⟨hsc1, hpc1⟩ := hrem idx (Nat.le_refl _) hidx ⟨1, by decide⟩
    have hrunCta : ∃ cs u, Run (k2CursorLaunch d w) s cs u ∧ K2StateInv d w init u ∧
        (∀ b, b ≠ k2Thread r.val pid.val 0 → b ≠ k2Thread r.val pid.val 1 → u.pc b = s.pc b) ∧
        u.pc (k2Thread r.val pid.val 0) = none ∧ u.pc (k2Thread r.val pid.val 1) = none :=
      if hpd : pid.val < d then
        k2_run_active_cta hd w init x hin r pid hpd inv hsc0 hsc1 hpc0 hpc1
      else
        k2_run_inactive_cta hd w init r pid (Nat.le_of_not_lt hpd) inv hsc0 hsc1 hpc0 hpc1
    obtain ⟨cs, u, runC, invU, hoth, h0, h1⟩ := hrunCta
    refine ⟨cs, u, runC, invU, ?_, ?_⟩
    · intro k hk t
      by_cases hkeq : k = idx
      · subst hkeq; fin_cases t; exact h0; exact h1
      · have hne0 : k2Thread (k / 3) (k % 3) t.val ≠ k2Thread r.val pid.val 0 := by
          intro h; rw [k2Thread_eq_iff] at h; dsimp only [r, pid] at h; omega
        have hne1 : k2Thread (k / 3) (k % 3) t.val ≠ k2Thread r.val pid.val 1 := by
          intro h; rw [k2Thread_eq_iff] at h; dsimp only [r, pid] at h; omega
        rw [hoth _ hne0 hne1]; exact hdone k (by omega) t
    · intro k hk1 hk9 t
      have hne0 : k2Thread (k / 3) (k % 3) t.val ≠ k2Thread r.val pid.val 0 := by
        intro h; rw [k2Thread_eq_iff] at h; dsimp only [r, pid] at h; omega
      have hne1 : k2Thread (k / 3) (k % 3) t.val ≠ k2Thread r.val pid.val 1 := by
        intro h; rw [k2Thread_eq_iff] at h; dsimp only [r, pid] at h; omega
      rw [hoth _ hne0 hne1]; exact hrem k (by omega) hk9 t
  have hall : ∀ (n : Nat) (hn : n ≤ 9),
      ∃ cs f, Run (k2CursorLaunch d w) ((k2CursorLaunch d w).initial init) cs f ∧
        K2StateInv d w init f ∧
        (∀ k < n, ∀ t : Fin 2, f.pc (k2Thread (k / 3) (k % 3) t.val) = none) ∧
        (∀ k, n ≤ k → k < 9 → ∀ t : Fin 2, ∃ hsc, f.pc (k2Thread (k / 3) (k % 3) t.val) =
          some (.ready (K2PC.mk (k2Thread (k / 3) (k % 3) t.val)
            (.ok (k2InitCur d (k / 3) (k % 3) t.val)) hsc))) := by
    intro n
    induction n with
    | zero =>
      intro _
      refine ⟨[], _, .nil _, k2StateInv_initial hd w init, fun _ hk => by omega, fun k _ hk9 t => ?_⟩
      simp only [Launch.initial, k2CursorLaunch_start_eq hd w ⟨k / 3, by omega⟩ ⟨k % 3, by omega⟩ t,
        Option.map_some]
      exact ⟨fun p hp => by cases hp; exact k2InitNames_scoped (k / 3) (k % 3) t.val, trivial⟩
    | succ n' ih =>
      intro hn
      obtain ⟨cs1, s1, r1, inv1, hd1, hr1⟩ := ih (by omega)
      obtain ⟨cs2, s2, r2, inv2, hd2, hr2⟩ := hstepCta n' (by omega) inv1 hd1 hr1
      exact ⟨cs1 ++ cs2, s2, run_trans r1 r2, inv2, hd2, hr2⟩
  obtain ⟨cs, f, run, invF, hdone, _⟩ := hall 9 (Nat.le_refl 9)
  refine ⟨cs, f, run, ?_, by rw [invF.noPending]; intro _ h; cases h⟩
  intro a
  by_cases hpart : ∃ r pid t, r < 3 ∧ pid < 3 ∧ t < 2 ∧ a = k2Thread r pid t
  · obtain ⟨r, pid, t, hr, hp, ht, rfl⟩ := hpart
    have hidx : r * 3 + pid < 9 := by omega
    have h1 := hdone (r * 3 + pid) hidx ⟨t, ht⟩
    simpa [show (r * 3 + pid) / 3 = r by omega, show (r * 3 + pid) % 3 = pid by omega] using h1
  · exact invF.nonPartNone a fun r pid t hr hp ht heq => hpart ⟨r, pid, t, hr, hp, ht, heq⟩

/-- **Main K2 S4 Correctness Theorem (`k2_implementsAll_completes`):**
The shared-frontend repaired K2 launch (`k2CursorLaunch 2 w`, built directly from verbatim
`References.K2AllGather.program` via `Program.bind`, `ScaleArgs.ofProgram`, `Program.threadBody`,
and `Nested.threadLaunchWithPutBlock`) satisfies `ImplementsAll` against S7 `VeriTile.Dist.allGather`
+ `K2Signals` (including `SoundLaunch`, `DRF`, and `NoFault`) and `Completes` for every `CellWrites`
and every staged FP16 initial state. -/
theorem k2_implementsAll_completes (w : CellWrites) (init : DistState)
    (x : RankTensor 3 (Fin 1 × Fin 16)) (hin : K2Inputs x init) (hsig : K2HostSignals init) :
    ImplementsAll (k2CursorLaunch 2 w) init (fun f => K2Result x f.mem ∧ K2Signals f.mem) ∧
    Completes (k2CursorLaunch 2 w) init := by
  have hsound := k2_soundLaunch w
  have hdrf := k2_drf w init
  obtain ⟨cs, f, run, done⟩ := k2_exists_complete_run (Or.inr rfl) w init x hin
  exact ⟨⟨⟨hsound, hdrf, fun _ _ r => k2_no_fault w init x hin r⟩,
          fun _ _ r d => k2_post w init x hin hsig r d⟩,
         ⟨cs, f, run, done, hdrf cs f run⟩⟩

/-! ## 7.5. Exact Bisimulation and Direct Corollaries on Raw `Nested.threadLaunchWithPutBlock` (`k2RawLaunch`) -/

/-- Exact cursor-erasure relation between a `k2CursorLaunch` cursor (`K2PC`) and a `k2RawLaunch`
cursor (`Except String Cursor`): identical ready/waiting status, matching emitted group, `owner = a`,
and `K2PC.pc` projecting to the raw `Except String Cursor`. -/
def K2CursorRel (a : Agent) :
    Option (Dist.Cursor K2PC) → Option (Dist.Cursor (Except String Cursor)) → Prop
  | none, none => True
  | some (.ready kpc), some (.ready raw) => kpc.owner = a ∧ kpc.pc = raw
  | some (.waiting h t k), some (.waiting h' t' k') =>
    h = h' ∧ t = t' ∧ ∀ vs, (k vs).owner = a ∧ (k vs).pc = k' vs
  | _, _ => False

/-- Exact configuration relation between `k2CursorLaunch` (`s`) and `k2RawLaunch` (`g`):
identical memory, history, and pending transfers, plus `K2CursorRel`-matched cursors at every agent. -/
def K2CfgRel (s : Config K2PC) (g : Config (Except String Cursor)) : Prop :=
  s.mem = g.mem ∧ s.history = g.history ∧ s.pending = g.pending ∧
  ∀ a, K2CursorRel a (s.pc a) (g.pc a)

private theorem k2CfgRel_toMachine {s : Config K2PC} {g : Config (Except String Cursor)}
    (hr : K2CfgRel s g) : s.toMachine = g.toMachine := by
  cases s with | mk m1 _ =>
  cases g with | mk m2 _ =>
  cases m1; cases m2
  obtain ⟨rfl, rfl, rfl, _⟩ := hr
  rfl

private theorem k2CfgRel_complete_iff {s : Config K2PC} {g : Config (Except String Cursor)}
    (hr : K2CfgRel s g) : Complete s ↔ Complete g := by
  obtain ⟨_, _, hpend, hpc⟩ := hr
  have hnone : ∀ a, s.pc a = none ↔ g.pc a = none := by
    intro a
    have ha := hpc a
    cases hs : s.pc a <;> cases hg : g.pc a <;> simp [hs, hg, K2CursorRel] at ha ⊢
  constructor
  · intro ⟨h1, h2⟩; exact ⟨fun a => (hnone a).mp (h1 a), hpend ▸ h2⟩
  · intro ⟨h1, h2⟩; exact ⟨fun a => (hnone a).mpr (h1 a), hpend.symm ▸ h2⟩

private theorem k2RawLaunch_start_none {d : Nat} (hd : d = 1 ∨ d = 2) (w : CellWrites)
    {a : Agent} (hnot : ∀ r pid t, r < 3 → pid < 3 → t < 2 → a ≠ k2Thread r pid t) :
    (k2RawLaunch d w).start a = none := by
  unfold k2RawLaunch Nested.threadLaunchWithPutBlock Nested.threadLaunchWith Nested.threadLaunch
  have huni : Nested.uniformCheck (k2LaunchBody d) = .ok () := by
    rcases hd with rfl | rfl
    · exact k2ThreadBody_missingPeer.2
    · exact k2ThreadBody_repaired.2
  simp only [huni, Scale.threadLaunch, Option.map_eq_none_iff]
  cases hth : k2Threads d a with
  | none => rfl
  | some arg =>
    obtain ⟨r, pid, t, rfl, _⟩ := k2Threads_some_eq hd hth
    exact absurd rfl (hnot r.val pid.val t.val r.isLt pid.isLt t.isLt)

private theorem k2Raw_start_eq {d : Nat} (hd : d = 1 ∨ d = 2) (w : CellWrites)
    (r : Fin 3) (pid : Fin 3) (t : Fin 2) :
    (k2RawLaunch d w).start (k2Thread r.val pid.val t.val) =
      some (.ok (k2InitCur d r.val pid.val t.val)) := by
  rcases hd with rfl | rfl
  · exact k2Start_missingPeer w r pid t
  · exact k2Start_repaired w r pid t

private theorem k2CfgRel_of_initial {l₁ : Launch K2PC} {l₂ : Launch (Except String Cursor)}
    (init : DistState)
    (h : ∀ a, (l₁.start a = none ∧ l₂.start a = none) ∨
      ∃ kpc raw, l₁.start a = some kpc ∧ l₂.start a = some raw ∧ kpc.owner = a ∧ kpc.pc = raw) :
    K2CfgRel (l₁.initial init) (l₂.initial init) := by
  refine ⟨rfl, rfl, rfl, fun a => ?_⟩
  rcases h a with ⟨h1, h2⟩ | ⟨kpc, raw, h1, h2, ho, hp⟩
  · simp only [Launch.initial, h1, h2, Option.map_none, K2CursorRel]
  · simp only [Launch.initial, h1, h2, Option.map_some, K2CursorRel]
    exact ⟨ho, hp⟩

private theorem k2CfgRel_initial {d : Nat} (hd : d = 1 ∨ d = 2) (w : CellWrites) (init : DistState) :
    K2CfgRel ((k2CursorLaunch d w).initial init) ((k2RawLaunch d w).initial init) := by
  refine k2CfgRel_of_initial init fun a => ?_
  rcases Classical.em (∃ r pid t, r < 3 ∧ pid < 3 ∧ t < 2 ∧ a = k2Thread r pid t) with
    ⟨r, pid, t, hr, hp, ht, heq⟩ | hnot
  · have h1 := k2CursorLaunch_start_eq hd w ⟨r, hr⟩ ⟨pid, hp⟩ ⟨t, ht⟩
    have h2 := k2Raw_start_eq hd w ⟨r, hr⟩ ⟨pid, hp⟩ ⟨t, ht⟩
    dsimp only at h1 h2
    rw [heq]
    exact Or.inr ⟨_, _, h1, h2, rfl, rfl⟩
  · have hnot' : ∀ r pid t, r < 3 → pid < 3 → t < 2 → a ≠ k2Thread r pid t :=
      fun r pid t hr hp ht heq => hnot ⟨r, pid, t, hr, hp, ht, heq⟩
    exact Or.inl ⟨k2CursorLaunch_start_none hd w hnot', k2RawLaunch_start_none hd w hnot'⟩

private theorem k2Raw_initialCount_eq (d : Nat) (w : CellWrites) :
    (k2RawLaunch d w).initialCount = (k2CursorLaunch d w).initialCount := by
  funext c; cases c <;> rfl

private theorem k2Launch_fire_transport {P Q : Type} {l₁ : Launch P} {l₂ : Launch Q}
    (hcells : l₁.cells = l₂.cells) (hinit : l₁.initialCount = l₂.initialCount)
    {m : Machine} {em : Emission} {mem : DistState} {pend : List Outstanding} {v : Option MemCell}
    (hf : Fire l₁ m em mem pend v) : Fire l₂ m em mem pend v := by
  cases hf with
  | load a p md => exact .load a p md
  | store a p md val => rw [hcells]; exact .store a p md val
  | update a p md f => rw [hcells]; exact .update a p md f
  | fence a md => exact .fence a md
  | wait a c cmp n md old hr hen => exact .wait a c cmp n md old (hinit ▸ hr) hen
  | bump a b old hr => rw [hcells]; exact .bump a b old (fun h => hinit ▸ hr h)
  | discardAdd a p n md old hr => rw [hcells]; exact .discardAdd a p n md old (hinit ▸ hr)
  | initiate a t hs => exact .initiate a t hs

private theorem k2Launch_fireGroup_transport {P Q : Type} (l₁ : Launch P) (l₂ : Launch Q)
    (hsymm : l₁.symm = l₂.symm) (hcells : l₁.cells = l₂.cells)
    (hinit : l₁.initialCount = l₂.initialCount)
    {a : Agent} {m final : Machine} {es : List Emission} {vs : List (Option MemCell)}
    (hg : FireGroup l₁ a m es final vs) : FireGroup l₂ a m es final vs := by
  induction hg with
  | nil s => exact .nil s
  | cons acc av ord hf _ ih =>
    exact .cons (hsymm ▸ acc) av ord (k2Launch_fire_transport hcells hinit hf) ih

private theorem k2Launch_blockedGroup_transport {P Q : Type} (l₁ : Launch P) (l₂ : Launch Q)
    (hsymm : l₁.symm = l₂.symm) (hcells : l₁.cells = l₂.cells)
    (hinit : l₁.initialCount = l₂.initialCount)
    {a : Agent} {m : Machine} {es : List Emission}
    (hb : BlockedGroup l₁ a m es) : BlockedGroup l₂ a m es := by
  obtain ⟨pre, x, post, mid, vs, heq, hg, hacc, hav, hrest⟩ := hb
  refine ⟨pre, x, post, mid, vs, heq, k2Launch_fireGroup_transport l₁ l₂ hsymm hcells hinit hg,
    hsymm ▸ hacc, hav, ?_⟩
  rcases hrest with hpf | ⟨c, cmp, n, md, actual, hd, hev, hcnt, hnh⟩
  · exact Or.inl hpf
  · exact Or.inr ⟨c, cmp, n, md, actual, hd, hev, hinit ▸ hcnt, hnh⟩

private theorem k2Raw_directHB_eq (d : Nat) (w : CellWrites) (h : History) (p : Addr) (i j : Nat) :
    DirectHB (k2RawLaunch d w) h p i j = DirectHB (k2CursorLaunch d w) h p i j := by
  have hr : (k2RawLaunch d w).reach = (k2CursorLaunch d w).reach := rfl
  have hros : (k2RawLaunch d w).roster = (k2CursorLaunch d w).roster := rfl
  have hinit := k2Raw_initialCount_eq d w
  simp only [DirectHB, RoundEdge, CountingEdge, BarrierCompletionEdge, QuietCompletionEdge,
    hr, hros, hinit]

private theorem k2Raw_hb_eq (d : Nat) (w : CellWrites) (h : History) (p : Addr) (i j : Nat) :
    HB (k2RawLaunch d w) h p i j = HB (k2CursorLaunch d w) h p i j :=
  congrArg (fun R => Relation.TransGen R i j)
    (funext fun i' => funext fun j' => k2Raw_directHB_eq d w h p i' j')

private theorem k2Raw_dataRace_iff (d : Nat) (w : CellWrites) (h : History) :
    DataRace (k2RawLaunch d w) h ↔ DataRace (k2CursorLaunch d w) h := by
  unfold DataRace
  simp only [k2Raw_hb_eq]

/-- On every `K2StateInv` configuration, whenever a ready segment succeeds on `k2RawLaunch d w`
(equivalently `k2CursorLaunch d w`), `k2CursorLaunch` and `k2RawLaunch` agree on both `segment`
and `next` (yielding `K2CursorRel`-matched next cursors). -/
private theorem k2_next_rel_of_inv {d : Nat} (hd : d = 1 ∨ d = 2) (w : CellWrites) (init : DistState)
    {s : Config K2PC} (inv : K2StateInv d w init s) {a : Agent} {kpc : K2PC} {m' : DistState}
    (hpc : s.pc a = some (.ready kpc))
    (hsuc : (((k2RawLaunch d w).program a).segment kpc.pc).run s.mem = some m') :
    kpc.owner = a ∧
    K2CursorRel a
      (((k2CursorLaunch d w).program a).next kpc s.mem).cursor
      (((k2RawLaunch d w).program a).next kpc.pc s.mem).cursor := by
  have hpart : ∃ r pid t, r < 3 ∧ pid < 3 ∧ t < 2 ∧ a = k2Thread r pid t := by
    by_contra hnot
    have hnone := inv.nonPartNone a fun r pid t hr hp ht heq => hnot ⟨r, pid, t, hr, hp, ht, heq⟩
    rw [hnone] at hpc; cases hpc
  obtain ⟨rv, pidv, tv, hrv, hpidv, htv, rfl⟩ := hpart
  let r : Fin 3 := ⟨rv, hrv⟩
  let pid : Fin 3 := ⟨pidv, hpidv⟩
  let t : Fin 2 := ⟨tv, htv⟩
  have hd2 : d ≤ 2 := by omega
  have hprogRaw : (k2RawLaunch d w).program (k2Thread r.val pid.val t.val) =
      Nested.programWithPutBlock (k2Args r.val pid.val t.val).worker k2SigRegion := by
    rcases hd with rfl | rfl
    · exact k2RawLaunch_program_missingPeer w r pid t
    · exact k2RawLaunch_program_repaired w r pid t
  -- Helper: from `k2_stage_*` emitting a singleton group whose continuation is scoped, `K2CursorRel` holds
  have hEmitRel : ∀ (p : Cursor) (hpSc : Expr.Scoped (k2Thread r.val pid.val t.val) p.names)
      (e : Event) (data : AccessValue) (k : List (Option MemCell) → Except String Cursor)
      (hkSc : ∀ vs q, k vs = .ok q → Expr.Scoped (k2Thread r.val pid.val t.val) q.names),
      kpc = K2PC.mk (k2Thread r.val pid.val t.val) (.ok p) (fun _ h => by cases h; exact hpSc) →
      (let prog := Nested.programWithPutBlock (k2Args r.val pid.val t.val).worker k2SigRegion
       (prog.segment (.ok p)).reads s.mem = ∅ ∧
       (prog.segment (.ok p)).writes s.mem = ∅ ∧
       (prog.segment (.ok p)).run s.mem = some s.mem ∧
       prog.next (.ok p) s.mem = .emitGroup ⟨k2Thread r.val pid.val t.val, e, data⟩ [] k) →
      kpc.owner = k2Thread r.val pid.val t.val ∧
      K2CursorRel (k2Thread r.val pid.val t.val)
        (((k2CursorLaunch d w).program (k2Thread r.val pid.val t.val)).next kpc s.mem).cursor
        (((k2RawLaunch d w).program (k2Thread r.val pid.val t.val)).next kpc.pc s.mem).cursor := by
    intro p hpSc e data k hkSc hkEq hseg
    subst hkEq
    have hcur := (k2CursorLaunch_step_emit hd w r pid t p hpSc e data k hkSc s.mem hseg).2.2.2
    refine ⟨rfl, ?_⟩
    rw [hcur, hprogRaw, hseg.2.2.2]
    exact ⟨rfl, rfl, fun _ => ⟨rfl, rfl⟩⟩
  have hFinRel : ∀ (p : Cursor) (hpSc : Expr.Scoped (k2Thread r.val pid.val t.val) p.names),
      kpc = K2PC.mk (k2Thread r.val pid.val t.val) (.ok p) (fun _ h => by cases h; exact hpSc) →
      (let prog := Nested.programWithPutBlock (k2Args r.val pid.val t.val).worker k2SigRegion
       (prog.segment (.ok p)).reads s.mem = ∅ ∧
       (prog.segment (.ok p)).writes s.mem = ∅ ∧
       (prog.segment (.ok p)).run s.mem = some s.mem ∧
       prog.next (.ok p) s.mem = .finish) →
      kpc.owner = k2Thread r.val pid.val t.val ∧
      K2CursorRel (k2Thread r.val pid.val t.val)
        (((k2CursorLaunch d w).program (k2Thread r.val pid.val t.val)).next kpc s.mem).cursor
        (((k2RawLaunch d w).program (k2Thread r.val pid.val t.val)).next kpc.pc s.mem).cursor := by
    intro p hpSc hkEq hseg
    subst hkEq
    have hcur := (k2CursorLaunch_step_finish hd w r pid t p hpSc s.mem hseg).2.2.2
    refine ⟨rfl, ?_⟩
    rw [hcur, hprogRaw, hseg.2.2.2]
    trivial
  by_cases hpd : pid.val < d
  · have hpid2 : pid.val < 2 := by omega
    obtain ⟨pos, hmatch, _, _, _, _, _, _⟩ := inv.activePos r pid hpd t
    cases pos with
    | finished => rw [hmatch] at hpc; cases hpc
    | waitLoad _ | waitSyncArr | waitSyncWait =>
      obtain ⟨_, hcur, _⟩ := hmatch; rw [hcur] at hpc; cases hpc
    | waitStore _ _ | waitSt =>
      obtain ⟨_, _, hcur, _⟩ := hmatch; rw [hcur] at hpc; cases hpc
    | readyErr _ _ msg =>
      obtain ⟨_, hcur⟩ := hmatch
      rw [hcur] at hpc; injection hpc with hkEq; injection hkEq with hkEq'
      rw [← hkEq', hprogRaw] at hsuc
      cases hsuc
    | readyInit =>
      obtain ⟨_, hcur⟩ := hmatch
      rw [hcur] at hpc; injection hpc with hkEq; injection hkEq with hkEq'
      exact hEmitRel (k2InitCur d r.val pid.val t.val) (k2InitNames_scoped r.val pid.val t.val)
        _ _ _ (k2PutLoad_cont_scoped r.val pid.val t.val 1) hkEq'.symm
        (k2_stage_init_active hd2 r pid t hpd s.mem)
    | readyLoad j _ =>
      obtain ⟨_, hcur⟩ := hmatch
      rw [hcur] at hpc; injection hpc with hkEq; injection hkEq with hkEq'
      exact hEmitRel (k2PutCur r.val pid.val t.val (2 * j.val) none)
        (k2PutCur_scoped r.val pid.val t.val (2 * j.val) none (fun _ h => by cases h))
        _ _ _ (k2PutLoad_cont_scoped r.val pid.val t.val (2 * j.val + 1)) hkEq'.symm
        (k2_stage_put_load r ⟨pid.val, hpid2⟩ t j s.mem)
    | readyStore j v c =>
      obtain ⟨hof, _, _, hcur⟩ := hmatch
      rw [hcur] at hpc; injection hpc with hkEq; injection hkEq with hkEq'
      have hvNonReg : ∀ reg, some v ≠ some (.region reg) := by
        intro reg h; injection h with h'; subst h'; simp [PutCut.ofScalar] at hof
      exact hEmitRel (k2PutCur r.val pid.val t.val (2 * j.val + 1) (some v))
        (k2PutCur_scoped r.val pid.val t.val (2 * j.val + 1) (some v) hvNonReg)
        _ _ _ (fun _ q hq => by
          injection hq with hq'; subst hq'
          split
          · exact k2PutCur_scoped r.val pid.val t.val (2 * j.val + 2) none (fun _ h => by cases h)
          · exact k2ActiveNames_scoped r.val pid.val t.val)
        hkEq'.symm (k2_stage_put_store r ⟨pid.val, hpid2⟩ t j v c hof s.mem)
    | readySyncArr =>
      obtain ⟨_, hcur⟩ := hmatch
      rw [hcur] at hpc; injection hpc with hkEq; injection hkEq with hkEq'
      exact hEmitRel (k2SyncArrCur r.val pid.val t.val) (k2ActiveNames_scoped r.val pid.val t.val)
        _ _ _ (fun _ q hq => by
          injection hq with hq'; subst hq'
          intro n reg hm; rcases List.mem_cons.mp hm with hm | hm
          · cases hm
          · exact k2ActiveNames_scoped r.val pid.val t.val n reg hm)
        hkEq'.symm (k2_stage_sync_arr r ⟨pid.val, hpid2⟩ t s.mem)
    | readySyncWait =>
      obtain ⟨_, hcur⟩ := hmatch
      rw [hcur] at hpc; injection hpc with hkEq; injection hkEq with hkEq'
      exact hEmitRel (k2SyncWaitCur r.val pid.val t.val)
        (fun n reg hm => by
          rcases List.mem_cons.mp hm with hm | hm
          · cases hm
          · exact k2ActiveNames_scoped r.val pid.val t.val n reg hm)
        _ _ _ (fun _ q hq => by
          injection hq with hq'; subst hq'
          intro n reg hm; rcases List.mem_cons.mp hm with hm | hm
          · cases hm
          · rcases List.mem_cons.mp hm with hm | hm
            · cases hm
            · exact k2ActiveNames_scoped r.val pid.val t.val n reg hm)
        hkEq'.symm (k2_stage_sync_wait r ⟨pid.val, hpid2⟩ t s.mem)
    | readyAfterSync =>
      obtain ⟨_, hcur⟩ := hmatch
      rw [hcur] at hpc; injection hpc with hkEq; injection hkEq with hkEq'
      have hscAS : Expr.Scoped (k2Thread r.val pid.val t.val) (k2AfterSyncCur r.val pid.val t.val).names := by
        intro n reg hm; rcases List.mem_cons.mp hm with hm | hm
        · cases hm
        · rcases List.mem_cons.mp hm with hm | hm
          · cases hm
          · exact k2ActiveNames_scoped r.val pid.val t.val n reg hm
      have ht01 : tv = 0 ∨ tv = 1 := by omega
      rcases ht01 with rfl | rfl
      · exact hEmitRel (k2AfterSyncCur r.val pid.val 0) hscAS _ _ _
          (fun _ q hq => by injection hq with hq'; subst hq'; exact hscAS)
          hkEq'.symm (k2_stage_after_sync_t0 r ⟨pid.val, hpid2⟩ s.mem)
      · exact hFinRel (k2AfterSyncCur r.val pid.val 1) hscAS hkEq'.symm
          (k2_stage_after_sync_t1 r ⟨pid.val, hpid2⟩ s.mem)
    | readyDone =>
      obtain ⟨ht0, _, hcur⟩ := hmatch
      have htv0 : tv = 0 := ht0
      subst htv0
      rw [hcur] at hpc; injection hpc with hkEq; injection hkEq with hkEq'
      have hscD : Expr.Scoped (k2Thread r.val pid.val 0) (k2DoneCur r.val pid.val 0).names := by
        intro n reg hm; rcases List.mem_cons.mp hm with hm | hm
        · cases hm
        · rcases List.mem_cons.mp hm with hm | hm
          · cases hm
          · exact k2ActiveNames_scoped r.val pid.val 0 n reg hm
      exact hFinRel (k2DoneCur r.val pid.val 0) hscD hkEq'.symm
        (k2_stage_done r ⟨pid.val, hpid2⟩ s.mem)
  · have hge : d ≤ pid.val := Nat.le_of_not_lt hpd
    rcases inv.inactivePos r pid hge t with hnone | ⟨_, hcur⟩
    · rw [hnone] at hpc; cases hpc
    · rw [hcur] at hpc; injection hpc with hkEq; injection hkEq with hkEq'
      exact hFinRel (k2InitCur d r.val pid.val t.val) (k2InitNames_scoped r.val pid.val t.val)
        hkEq'.symm (k2_stage_init_inactive hd2 r pid t hge s.mem)

/-- Forward single-step simulation: every `k2RawLaunch` step from a `K2CfgRel`-matched state
simulates to an identical `k2CursorLaunch` step preserving `K2CfgRel`. -/
private theorem k2Raw_step_to_cursor {d : Nat} (hd : d = 1 ∨ d = 2) (w : CellWrites) (init : DistState)
    {s : Config K2PC} {g g' : Config (Except String Cursor)} {ch : Choice}
    (inv : K2StateInv d w init s) (hrel : K2CfgRel s g)
    (st : step (k2RawLaunch d w) g ch g') :
    ∃ s', step (k2CursorLaunch d w) s ch s' ∧ K2CfgRel s' g' := by
  have hmEq : s.toMachine = g.toMachine := k2CfgRel_toMachine hrel
  obtain ⟨hmem, hhist, hpend, hpcRel⟩ := hrel
  cases st with
  | @segment a raw seg mem atPC code owner access success =>
    have haRel := hpcRel a
    rw [atPC] at haRel
    cases hsPC : s.pc a with
    | none => simp [hsPC, K2CursorRel] at haRel
    | some curS =>
      cases curS with
      | waiting _ _ _ => simp [hsPC, K2CursorRel] at haRel
      | ready kpc =>
        simp only [hsPC, K2CursorRel] at haRel
        obtain ⟨hown, hrEq⟩ := haRel
        have hsegEq : ((k2CursorLaunch d w).program a).segment kpc = ((k2RawLaunch d w).program a).segment raw := by
          unfold k2CursorLaunch k2ScopeProg; dsimp only; rw [if_pos hown, hrEq]
        have hsucS : (((k2RawLaunch d w).program a).segment kpc.pc).run s.mem = some mem := by
          rw [hrEq, hmem, ← code]; exact success
        have hnextRel := (k2_next_rel_of_inv hd w init inv hsPC hsucS).2
        refine ⟨{ s with
          mem := mem
          history := s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)]
          pc := Function.update s.pc a (((k2CursorLaunch d w).program a).next kpc s.mem).cursor },
          step.segment hsPC (code.trans hsegEq.symm) owner
            (by rw [hmem, show s.trace = g.trace from congrArg Machine.trace hmEq]; exact access)
            (by rw [hmem]; exact success), ?_⟩
        refine ⟨rfl, by rw [hhist, hmem], hpend, fun b => ?_⟩
        by_cases hb : b = a
        · subst hb
          simp only [Function.update_self]
          rw [← hrEq, ← hmem]; exact hnextRel
        · simp only [Function.update_of_ne hb]; exact hpcRel b
  | @fire a h t k' final values atPC owned events =>
    have haRel := hpcRel a
    rw [atPC] at haRel
    cases hsPC : s.pc a with
    | none => simp [hsPC, K2CursorRel] at haRel
    | some curS =>
      cases curS with
      | ready _ => simp [hsPC, K2CursorRel] at haRel
      | waiting hS tS kS =>
        simp only [hsPC, K2CursorRel] at haRel
        obtain ⟨rfl, rfl, hkRel⟩ := haRel
        have hevS : FireGroup (k2CursorLaunch d w) a s.toMachine (hS :: tS) final values := by
          rw [hmEq]
          exact k2Launch_fireGroup_transport (k2RawLaunch d w) (k2CursorLaunch d w)
            rfl rfl (k2Raw_initialCount_eq d w) events
        refine ⟨{ final with pc := Function.update s.pc a (some (.ready (kS values))) },
          step.fire hsPC owned hevS, ⟨rfl, rfl, rfl, fun b => ?_⟩⟩
        by_cases hb : b = a
        · subst hb; simp only [Function.update_self, K2CursorRel]; exact hkRel values
        · simp only [Function.update_of_ne hb]; exact hpcRel b
  | @deliver pre post o b old outstanding =>
    rw [← hpend, inv.noPending] at outstanding
    cases pre <;> cases outstanding

/-- Backward single-step simulation: every `k2CursorLaunch` step from a `K2CfgRel`-matched state
simulates to an identical `k2RawLaunch` step preserving `K2CfgRel`. -/
private theorem k2Cursor_step_to_raw {d : Nat} (hd : d = 1 ∨ d = 2) (w : CellWrites) (init : DistState)
    {s s' : Config K2PC} {g : Config (Except String Cursor)} {ch : Choice}
    (inv : K2StateInv d w init s) (hrel : K2CfgRel s g)
    (st : step (k2CursorLaunch d w) s ch s') :
    ∃ g', step (k2RawLaunch d w) g ch g' ∧ K2CfgRel s' g' := by
  have hmEq : s.toMachine = g.toMachine := k2CfgRel_toMachine hrel
  obtain ⟨hmem, hhist, hpend, hpcRel⟩ := hrel
  cases st with
  | @segment a kpc seg mem atPC code owner access success =>
    have haRel := hpcRel a
    rw [atPC] at haRel
    cases hgPC : g.pc a with
    | none => simp [hgPC, K2CursorRel] at haRel
    | some curG =>
      cases curG with
      | waiting _ _ _ => simp [hgPC, K2CursorRel] at haRel
      | ready raw =>
        simp only [hgPC, K2CursorRel] at haRel
        obtain ⟨hown, hrEq⟩ := haRel
        have hsegEq : ((k2CursorLaunch d w).program a).segment kpc = ((k2RawLaunch d w).program a).segment raw := by
          unfold k2CursorLaunch k2ScopeProg; dsimp only; rw [if_pos hown, hrEq]
        have hsucS : (((k2RawLaunch d w).program a).segment kpc.pc).run s.mem = some mem := by
          rw [hrEq, ← hsegEq, ← code]; exact success
        have hnextRel := (k2_next_rel_of_inv hd w init inv atPC hsucS).2
        refine ⟨{ g with
          mem := mem
          history := g.history ++ [.segment a (seg.reads g.mem) (seg.writes g.mem)]
          pc := Function.update g.pc a (((k2RawLaunch d w).program a).next raw g.mem).cursor },
          step.segment hgPC (code.trans hsegEq) owner
            (by rw [← hmem, show g.trace = s.trace from (congrArg Machine.trace hmEq).symm]; exact access)
            (by rw [← hmem]; exact success), ?_⟩
        refine ⟨rfl, by rw [hhist, hmem], hpend, fun b => ?_⟩
        by_cases hb : b = a
        · subst hb
          simp only [Function.update_self]
          rw [← hrEq, ← hmem]; exact hnextRel
        · simp only [Function.update_of_ne hb]; exact hpcRel b
  | @fire a h t kS final values atPC owned events =>
    have haRel := hpcRel a
    rw [atPC] at haRel
    cases hgPC : g.pc a with
    | none => simp [hgPC, K2CursorRel] at haRel
    | some curG =>
      cases curG with
      | ready _ => simp [hgPC, K2CursorRel] at haRel
      | waiting hG tG kG =>
        simp only [hgPC, K2CursorRel] at haRel
        obtain ⟨rfl, rfl, hkRel⟩ := haRel
        have hevG : FireGroup (k2RawLaunch d w) a g.toMachine (h :: t) final values := by
          rw [← hmEq]
          exact k2Launch_fireGroup_transport (k2CursorLaunch d w) (k2RawLaunch d w)
            rfl rfl (k2Raw_initialCount_eq d w).symm events
        refine ⟨{ final with pc := Function.update g.pc a (some (.ready (kG values))) },
          step.fire hgPC owned hevG, ⟨rfl, rfl, rfl, fun b => ?_⟩⟩
        by_cases hb : b = a
        · subst hb; simp only [Function.update_self, K2CursorRel]; exact hkRel values
        · simp only [Function.update_of_ne hb]; exact hpcRel b
  | @deliver pre post o b old outstanding =>
    rw [inv.noPending] at outstanding
    cases pre <;> cases outstanding

/-- **Exact Fault Correspondence (`k2Raw_fault_iff`):**
On every reachable `K2CfgRel`-matched state pair `(s, g)` of `k2CursorLaunch` and `k2RawLaunch`
(`DISPATCH_BLOCK_NUM ∈ {1, 2}`), `g` faults in `k2RawLaunch` if and only if `s` faults in
`k2CursorLaunch`. In particular, wrapping `k2RawLaunch` in `k2CursorLaunch` cannot hide any stuck
PC, failed segment, invalid wait group, or pending fault. -/
theorem k2Raw_fault_iff {d : Nat} (hd : d = 1 ∨ d = 2) (w : CellWrites) (init : DistState)
    {cs : Schedule} {s : Config K2PC} {g : Config (Except String Cursor)}
    (run : Run (k2CursorLaunch d w) ((k2CursorLaunch d w).initial init) cs s)
    (hrel : K2CfgRel s g) :
    Fault (k2RawLaunch d w) g ↔ Fault (k2CursorLaunch d w) s := by
  have inv := k2StateInv_run hd w init run
  have hmEq : s.toMachine = g.toMachine := k2CfgRel_toMachine hrel
  have hpendG : g.pending = [] := hrel.2.2.1.symm.trans inv.noPending
  constructor
  · rintro (⟨a, curG, hgPC, hnoStepG, hnotBlkG⟩ | ⟨o, ho, _⟩)
    · have haRel := hrel.2.2.2 a
      rw [hgPC] at haRel
      cases hsPC : s.pc a with
      | none => simp [hsPC, K2CursorRel] at haRel
      | some curS =>
        refine Or.inl ⟨a, curS, hsPC, ?_, ?_⟩
        · rintro ⟨s', stS⟩
          obtain ⟨g', stG, _⟩ := k2Cursor_step_to_raw hd w init inv hrel stS
          exact hnoStepG ⟨g', stG⟩
        · cases curS with
          | ready _ => trivial
          | waiting hS tS kS =>
            cases curG with
            | ready _ => simp [hsPC, K2CursorRel] at haRel
            | waiting hG tG kG =>
              simp only [hsPC, K2CursorRel] at haRel
              obtain ⟨rfl, rfl, _⟩ := haRel
              intro ⟨hown, hblk⟩
              exact hnotBlkG ⟨hown, hmEq ▸ k2Launch_blockedGroup_transport (k2CursorLaunch d w) (k2RawLaunch d w)
                rfl rfl (k2Raw_initialCount_eq d w).symm hblk⟩
    · rw [hpendG] at ho; cases ho
  · rintro (⟨a, curS, hsPC, hnoStepS, hnotBlkS⟩ | ⟨o, ho, _⟩)
    · have haRel := hrel.2.2.2 a
      rw [hsPC] at haRel
      cases hgPC : g.pc a with
      | none => simp [hgPC, K2CursorRel] at haRel
      | some curG =>
        refine Or.inl ⟨a, curG, hgPC, ?_, ?_⟩
        · rintro ⟨g', stG⟩
          obtain ⟨s', stS, _⟩ := k2Raw_step_to_cursor hd w init inv hrel stG
          exact hnoStepS ⟨s', stS⟩
        · cases curG with
          | ready _ => trivial
          | waiting hG tG kG =>
            cases curS with
            | ready _ => simp [hgPC, K2CursorRel] at haRel
            | waiting hS tS kS =>
              simp only [hgPC, K2CursorRel] at haRel
              obtain ⟨rfl, rfl, _⟩ := haRel
              intro ⟨hown, hblk⟩
              exact hnotBlkS ⟨hown, hmEq.symm ▸ k2Launch_blockedGroup_transport (k2RawLaunch d w) (k2CursorLaunch d w)
                rfl rfl (k2Raw_initialCount_eq d w) hblk⟩
    · rw [inv.noPending] at ho; cases ho

/-- **Forward Run Simulation (`k2Raw_to_cursor_sim`):**
Every schedule run of the raw shared-frontend launch `k2RawLaunch d w` (`Nested.threadLaunchWithPutBlock`,
`d ∈ {1, 2}`) lifts to a run of `k2CursorLaunch d w` over the exact same schedule with identical
`mem`, `history`, and `pending`, exact `Complete` equivalence, and exact `Fault` equivalence. -/
theorem k2Raw_to_cursor_sim {d : Nat} (hd : d = 1 ∨ d = 2) (w : CellWrites) (init : DistState)
    {cs : Schedule} {g : Config (Except String Cursor)}
    (run : Run (k2RawLaunch d w) ((k2RawLaunch d w).initial init) cs g) :
    ∃ s, Run (k2CursorLaunch d w) ((k2CursorLaunch d w).initial init) cs s ∧
      K2CfgRel s g ∧ s.mem = g.mem ∧ s.history = g.history ∧ s.pending = g.pending ∧
      (Complete s ↔ Complete g) ∧
      (Fault (k2RawLaunch d w) g ↔ Fault (k2CursorLaunch d w) s) := by
  have hgo : ∀ {g0 g1 : Config (Except String Cursor)} {xs : Schedule},
      Run (k2RawLaunch d w) g0 xs g1 →
      ∀ {s0 : Config K2PC}, K2StateInv d w init s0 → K2CfgRel s0 g0 →
      ∃ s1, Run (k2CursorLaunch d w) s0 xs s1 ∧ K2CfgRel s1 g1 := by
    intro g0 g1 xs r
    induction r with
    | nil _ => intro s0 _ hrel; exact ⟨s0, .nil _, hrel⟩
    | cons st _ ih =>
      intro s0 inv0 hrel0
      obtain ⟨s1, stS, hrel1⟩ := k2Raw_step_to_cursor hd w init inv0 hrel0 st
      obtain ⟨s2, rS, hrel2⟩ := ih (k2StateInv_step hd w init inv0 stS) hrel1
      exact ⟨s2, .cons stS rS, hrel2⟩
  obtain ⟨s, runS, hrel⟩ := hgo run (k2StateInv_initial hd w init) (k2CfgRel_initial hd w init)
  exact ⟨s, runS, hrel, hrel.1, hrel.2.1, hrel.2.2.1,
    k2CfgRel_complete_iff hrel, k2Raw_fault_iff hd w init runS hrel⟩

/-- **Backward Run Simulation (`k2Cursor_to_raw_sim`):**
Every schedule run of `k2CursorLaunch d w` (`d ∈ {1, 2}`) projects back to a run of the raw
shared-frontend launch `k2RawLaunch d w` (`Nested.threadLaunchWithPutBlock`) over the exact same
schedule with identical `mem`, `history`, and `pending`, exact `Complete` equivalence, and exact
`Fault` equivalence. -/
theorem k2Cursor_to_raw_sim {d : Nat} (hd : d = 1 ∨ d = 2) (w : CellWrites) (init : DistState)
    {cs : Schedule} {s : Config K2PC}
    (run : Run (k2CursorLaunch d w) ((k2CursorLaunch d w).initial init) cs s) :
    ∃ g, Run (k2RawLaunch d w) ((k2RawLaunch d w).initial init) cs g ∧
      K2CfgRel s g ∧ s.mem = g.mem ∧ s.history = g.history ∧ s.pending = g.pending ∧
      (Complete s ↔ Complete g) ∧
      (Fault (k2RawLaunch d w) g ↔ Fault (k2CursorLaunch d w) s) := by
  have hgo : ∀ {s0 s1 : Config K2PC} {xs : Schedule},
      Run (k2CursorLaunch d w) s0 xs s1 →
      ∀ {g0 : Config (Except String Cursor)}, K2StateInv d w init s0 → K2CfgRel s0 g0 →
      ∃ g1, Run (k2RawLaunch d w) g0 xs g1 ∧ K2CfgRel s1 g1 := by
    intro s0 s1 xs r
    induction r with
    | nil _ => intro g0 _ hrel; exact ⟨g0, .nil _, hrel⟩
    | cons st _ ih =>
      intro g0 inv0 hrel0
      obtain ⟨g1, stG, hrel1⟩ := k2Cursor_step_to_raw hd w init inv0 hrel0 st
      obtain ⟨g2, rG, hrel2⟩ := ih (k2StateInv_step hd w init inv0 st) hrel1
      exact ⟨g2, .cons stG rG, hrel2⟩
  obtain ⟨g, runG, hrel⟩ := hgo run (k2StateInv_initial hd w init) (k2CfgRel_initial hd w init)
  exact ⟨g, runG, hrel, hrel.1, hrel.2.1, hrel.2.2.1,
    k2CfgRel_complete_iff hrel, k2Raw_fault_iff hd w init run hrel⟩

/-- **Direct `DRF` Corollary on Raw `k2RawLaunch 2 w` (`Nested.threadLaunchWithPutBlock`):**
Repaired K2 on the raw shared-frontend launch is data-race-free across all schedules and initial states. -/
theorem k2Raw_drf (w : CellWrites) (init : DistState) : DRF (k2RawLaunch 2 w) init := by
  intro cs g run
  obtain ⟨s, runS, _, _, hhist, _, _, _⟩ := k2Raw_to_cursor_sim (Or.inr rfl) w init run
  rw [k2Raw_dataRace_iff, ← hhist]
  exact k2_drf w init cs s runS

/-- **Direct `NoFault` Corollary on Raw `k2RawLaunch 2 w` (`Nested.threadLaunchWithPutBlock`):**
No reachable configuration of `k2RawLaunch 2 w` from any staged FP16 input (`K2Inputs`) faults. -/
theorem k2Raw_no_fault (w : CellWrites) (init : DistState) (x : RankTensor 3 (Fin 1 × Fin 16))
    (hin : K2Inputs x init) {cs g}
    (run : Run (k2RawLaunch 2 w) ((k2RawLaunch 2 w).initial init) cs g) :
    ¬ Fault (k2RawLaunch 2 w) g := by
  obtain ⟨s, runS, _, _, _, _, _, hfault⟩ := k2Raw_to_cursor_sim (Or.inr rfl) w init run
  rw [hfault]
  exact k2_no_fault w init x hin runS

/-- **Direct S7 Postcondition Corollary on Raw `k2RawLaunch 2 w` (`Nested.threadLaunchWithPutBlock`):**
Every completed run of `k2RawLaunch 2 w` produces the exact S7 `VeriTile.Dist.allGather` tensor
across all 3 ranks × 3 slices × 16 columns and sets every `signal_buffer[dst, src] = 1`. -/
theorem k2Raw_post (w : CellWrites) (init : DistState) (x : RankTensor 3 (Fin 1 × Fin 16))
    (hin : K2Inputs x init) (hsig : K2HostSignals init) {cs g}
    (run : Run (k2RawLaunch 2 w) ((k2RawLaunch 2 w).initial init) cs g)
    (done : Complete g) :
    K2Result x g.mem ∧ K2Signals g.mem := by
  obtain ⟨s, runS, _, hmem, _, _, hcomp, _⟩ := k2Raw_to_cursor_sim (Or.inr rfl) w init run
  rw [← hmem]
  exact k2_post w init x hin hsig runS (hcomp.mpr done)

/-- **Direct `Completes` Corollary on Raw `k2RawLaunch 2 w` (`Nested.threadLaunchWithPutBlock`):**
From every staged FP16 input, `k2RawLaunch 2 w` admits a race-free completing schedule. -/
theorem k2Raw_completes (w : CellWrites) (init : DistState) (x : RankTensor 3 (Fin 1 × Fin 16))
    (hin : K2Inputs x init) :
    Completes (k2RawLaunch 2 w) init := by
  obtain ⟨cs, s, runS, doneS⟩ := k2_exists_complete_run (Or.inr rfl) w init x hin
  obtain ⟨g, runG, _, _, _, _, hcomp, _⟩ := k2Cursor_to_raw_sim (Or.inr rfl) w init runS
  exact ⟨cs, g, runG, hcomp.mp doneS, k2Raw_drf w init cs g runG⟩

/-- **Direct Multi-Thread CTA Barrier Publication Invariant on Raw `k2RawLaunch 2 w`:**
In every reachable run of `k2RawLaunch 2 w` from any staged FP16 input, once thread `0` of active
CTA `(r, pid)` issues its system-scope release `T.st`, all 16 payload cells (spanning both thread 0
and thread 1) are already written and happen-before the signal store in `HB (k2RawLaunch 2 w)`. -/
theorem k2Raw_signal_publishes_payload (w : CellWrites) (init : DistState)
    (x : RankTensor 3 (Fin 1 × Fin 16)) (hin : K2Inputs x init) {cs g}
    (run : Run (k2RawLaunch 2 w) ((k2RawLaunch 2 w).initial init) cs g)
    {r : Fin 3} {pid : Fin 2} {iSig : Nat}
    (hSig : g.history[iSig]? = some (Occurrence.issued (k2Thread r.val pid.val 0)
      ⟨k2Thread r.val pid.val 0,
       .access .store (sigAddr ((r.val + pid.val + 1) % 3) r.val) (.atomic .sys .release),
       .store (.of .nat 1)⟩)) :
    let peer := (r.val + pid.val + 1) % 3
    ∀ k : Fin 16,
      g.mem.cell (agAddr peer (r.val * 16 + k.val)) = .of .fp16 (x r (0, k)) ∧
      ∃ iPay, iPay < iSig ∧
        HB (k2RawLaunch 2 w) g.history (agAddr peer (r.val * 16 + k.val)) iPay iSig := by
  obtain ⟨s, runS, _, hmem, hhist, _, _, _⟩ := k2Raw_to_cursor_sim (Or.inr rfl) w init run
  intro peer k
  obtain ⟨hm, iPay, hlt, hhb⟩ :=
    k2_signal_publishes_payload w init x hin runS (hhist.symm ▸ hSig) k
  refine ⟨hmem ▸ hm, iPay, hlt, ?_⟩
  rw [k2Raw_hb_eq, ← hhist]
  exact hhb

/-! ## 8. Concrete Non-Vacuity Witness (48 Distinct FP16 Inputs Across 3 Ranks × 16 Columns) -/

/-- 48 distinct FP16 inputs across 3 ranks × 16 columns (`1, 2, ..., 48`). -/
def witnessX : RankTensor 3 (Fin 1 × Fin 16) :=
  fun r k => ((r.val * 16 + k.2.val + 1 : Nat) : ℝ)

/-- Concrete 3-rank initial state: each rank stages its own 16-element slice; remote slices start at `0`. -/
noncomputable def witnessInit : DistState where
  numRanks := 3
  context := (DistState.single default).context
  cell p :=
    match p.space with
    | .global r =>
      if p.region = bufReg `ag_buffer then
        if p.offset / 16 = r then .of .fp16 ((p.offset + 1 : Nat) : WithBot ℝ)
        else .of .fp16 ((0 : ℝ) : WithBot ℝ)
      else if p.region = bufReg `signal_buffer then
        .of .nat (if p.offset = r then 1 else 0)
      else .of .nat 0
    | _ => .of .nat 0

theorem witness_initial_not_result : ¬ K2Result witnessX witnessInit := by
  intro h
  have h10 := h 1 0 ⟨0, by decide⟩
  rw [allGather_apply] at h10
  revert h10
  norm_num [Launch.initial, witnessInit, witnessX, agAddr, MemCell.of]

theorem witness_inputs : K2Inputs witnessX witnessInit := by
  intro r k
  have hdiv : (r.val * 16 + k.val) / 16 = r.val := by omega
  simp only [witnessInit, witnessX, agAddr, ↓reduceIte, hdiv]
  rfl

theorem witness_host_signals : K2HostSignals witnessInit := by
  intro r
  simp [witnessInit, sigAddr, ag_ne_sig.symm]

/-- Concrete non-vacuity witness on 48 distinct FP16 inputs across 3 ranks: initial state does not
satisfy `K2Result`, and the shared-frontend repaired launch completes race-free with exact readback. -/
theorem k2_concrete_witness :
    ¬ K2Result witnessX witnessInit ∧
    ∃ cs f, Run (k2CursorLaunch 2 k2Cells) ((k2CursorLaunch 2 k2Cells).initial witnessInit) cs f ∧
      Complete f ∧ ¬ DataRace (k2CursorLaunch 2 k2Cells) f.history ∧
      K2Result witnessX f.mem ∧ K2Signals f.mem := by
  obtain ⟨⟨_, hpost⟩, cs, f, run, done, hnr⟩ :=
    k2_implementsAll_completes k2Cells witnessInit witnessX witness_inputs witness_host_signals
  obtain ⟨hres, hsig⟩ := hpost cs f run done
  exact ⟨witness_initial_not_result, cs, f, run, done, hnr, hres, hsig⟩

/-! ## 9. Negative Controls 2, 3, and 4 on the Shared TileScale Front End -/

/-- **Negative Control 2 (Missing Peer Slice, `DISPATCH_BLOCK_NUM = 1`):**
Specializing verbatim `K2AllGather.program` with `DISPATCH_BLOCK_NUM = 1` (`WORLD_SIZE - 2`)
lowers through the shared front end and completes cleanly (`Complete f`), yet leaves rank 2's
slice of rank 0 untouched (`0 ≠ 1`), failing `K2Result`. -/
theorem k2_neg_missing_peer :
    ∃ cs f, Run (k2CursorLaunch 1 k2Cells) ((k2CursorLaunch 1 k2Cells).initial witnessInit) cs f ∧
      Complete f ∧ ¬ K2Result witnessX f.mem := by
  obtain ⟨cs, f, run, done⟩ := k2_exists_complete_run (Or.inl rfl) k2Cells witnessInit witnessX witness_inputs
  refine ⟨cs, f, run, done, ?_⟩
  -- Prove `f.mem.cell (agAddr 2 0) = witnessInit.cell (agAddr 2 0)` by induction on `run`!
  have huntouched : ∀ {s g : Config K2PC} {cs' : Schedule},
      K2StateInv 1 k2Cells witnessInit s →
      Run (k2CursorLaunch 1 k2Cells) s cs' g →
      g.mem.cell (agAddr 2 0) = s.mem.cell (agAddr 2 0) := by
    intro s g cs' hs hr
    induction hr with
    | nil => rfl
    | @cons s t u ch cs'' st rest ih =>
      have ht := k2StateInv_step (Or.inl rfl) k2Cells witnessInit hs st
      rw [ih ht]
      cases st with
      | deliver out _ _ _ _ _ _ => simp [hs.noPending] at out
      | @segment aSeg _ _ _ atPC code _ _ success =>
        subst code
        have hpart : ∃ r : Fin 3, ∃ pid : Fin 3, ∃ t : Fin 2, aSeg = k2Thread r.val pid.val t.val := by
          by_contra hn
          rw [hs.nonPartNone aSeg (fun r pid t h1 h2 h3 he => hn ⟨⟨r, h1⟩, ⟨pid, h2⟩, ⟨t, h3⟩, he⟩)] at atPC
          cases atPC
        obtain ⟨r, pid, t, hA⟩ := hpart
        -- Extract `mem = s.mem` directly by matching `s.pc` against `hs.activePos` / `hs.inactivePos`
        rw [hA] at atPC success
        by_cases hpd : pid.val < 1
        · obtain ⟨pos, hm, _, _, _, _, _, _⟩ := hs.activePos r pid hpd t
          cases pos with
          | waitLoad _ | waitSyncArr | waitSyncWait =>
            obtain ⟨_, hp, _⟩ := hm; rw [hp] at atPC; cases atPC
          | waitStore _ _ | waitSt =>
            obtain ⟨_, _, hp, _⟩ := hm; rw [hp] at atPC; cases atPC
          | finished =>
            rw [hm] at atPC; cases atPC
          | readyErr _ _ _ =>
            obtain ⟨_, hp⟩ := hm; rw [hp] at atPC; injection atPC with h'; injection h' with h''; subst h''
            simp [k2CursorLaunch, k2ScopeProg, k2RawLaunch_program_missingPeer,
              Nested.programWithPutBlock, Nested.programWith] at success
          | readyInit =>
            obtain ⟨_, hp⟩ := hm; rw [hp] at atPC; injection atPC with h'; injection h' with h''; subst h''
            have hl := k2CursorLaunch_step_emit (Or.inl rfl) k2Cells r pid t _ (k2InitNames_scoped r.val pid.val t.val)
              _ _ _ (k2PutLoad_cont_scoped r.val pid.val t.val 1) s.mem
              (k2_stage_init_active (by decide) r pid t hpd s.mem)
            rw [hl.2.2.1] at success; injection success with h'; rw [h']
          | readyLoad j _ =>
            obtain ⟨_, hp⟩ := hm; rw [hp] at atPC; injection atPC with h'; injection h' with h''; subst h''
            have hl := k2CursorLaunch_step_emit (Or.inl rfl) k2Cells r pid t _
              (k2PutCur_scoped r.val pid.val t.val (2 * j.val) none (fun _ h => by cases h))
              _ _ _ (k2PutLoad_cont_scoped r.val pid.val t.val (2 * j.val + 1)) s.mem
              (k2_stage_put_load r ⟨pid.val, by omega⟩ t j s.mem)
            rw [hl.2.2.1] at success; injection success with h'; rw [h']
          | readyStore j v c =>
            obtain ⟨hof, _, _, hp⟩ := hm; rw [hp] at atPC; injection atPC with h'; injection h' with h''; subst h''
            have hvNR : ∀ reg, some v ≠ some (.region reg) := fun reg h => by
              injection h with h'; subst h'; simp [PutCut.ofScalar] at hof
            have hl := k2CursorLaunch_step_emit (Or.inl rfl) k2Cells r pid t _
              (k2PutCur_scoped r.val pid.val t.val (2 * j.val + 1) (some v) hvNR) _ _ _
              (fun _ q hq => by
                injection hq with hq'; subst hq'; split
                · exact k2PutCur_scoped r.val pid.val t.val (2 * j.val + 2) none (fun _ h => by cases h)
                · exact k2ActiveNames_scoped r.val pid.val t.val)
              s.mem (k2_stage_put_store r ⟨pid.val, by omega⟩ t j v c hof s.mem)
            rw [hl.2.2.1] at success; injection success with h'; rw [h']
          | readySyncArr =>
            obtain ⟨_, hp⟩ := hm; rw [hp] at atPC; injection atPC with h'; injection h' with h''; subst h''
            have hl := k2CursorLaunch_step_emit (Or.inl rfl) k2Cells r pid t _ (k2ActiveNames_scoped r.val pid.val t.val)
              _ _ _ (fun _ q hq => by
                injection hq with hq'; subst hq'
                intro n reg hm'; rcases List.mem_cons.mp hm' with hm' | hm'
                · cases hm'
                · exact k2ActiveNames_scoped r.val pid.val t.val n reg hm')
              s.mem (k2_stage_sync_arr r ⟨pid.val, by omega⟩ t s.mem)
            rw [hl.2.2.1] at success; injection success with h'; rw [h']
          | readySyncWait =>
            obtain ⟨_, hp⟩ := hm; rw [hp] at atPC; injection atPC with h'; injection h' with h''; subst h''
            have hl := k2CursorLaunch_step_emit (Or.inl rfl) k2Cells r pid t _
              (fun n reg hm' => by
                rcases List.mem_cons.mp hm' with hm' | hm'
                · cases hm'
                · exact k2ActiveNames_scoped r.val pid.val t.val n reg hm')
              _ _ _ (fun _ q hq => by
                injection hq with hq'; subst hq'
                intro n reg hm'; rcases List.mem_cons.mp hm' with hm' | hm'
                · cases hm'
                · rcases List.mem_cons.mp hm' with hm' | hm'
                  · cases hm'
                  · exact k2ActiveNames_scoped r.val pid.val t.val n reg hm')
              s.mem (k2_stage_sync_wait r ⟨pid.val, by omega⟩ t s.mem)
            rw [hl.2.2.1] at success; injection success with h'; rw [h']
          | readyAfterSync =>
            obtain ⟨_, hp⟩ := hm; rw [hp] at atPC; injection atPC with h'; injection h' with h''; subst h''
            have hscAS : Expr.Scoped (k2Thread r.val pid.val t.val) (k2AfterSyncCur r.val pid.val t.val).names := by
              intro n reg hm'; rcases List.mem_cons.mp hm' with hm' | hm'
              · cases hm'
              · rcases List.mem_cons.mp hm' with hm' | hm'
                · cases hm'
                · exact k2ActiveNames_scoped r.val pid.val t.val n reg hm'
            fin_cases t
            · have hl := k2CursorLaunch_step_emit (Or.inl rfl) k2Cells r pid ⟨0, by decide⟩ _ hscAS _ _ _
                (fun _ q hq => by injection hq with hq'; subst hq'; exact hscAS)
                s.mem (k2_stage_after_sync_t0 r ⟨pid.val, by omega⟩ s.mem)
              rw [hl.2.2.1] at success; injection success with h'; rw [h']
            · have hl := k2CursorLaunch_step_finish (Or.inl rfl) k2Cells r pid ⟨1, by decide⟩ _ hscAS
                s.mem (k2_stage_after_sync_t1 r ⟨pid.val, by omega⟩ s.mem)
              rw [hl.2.2.1] at success; injection success with h'; rw [h']
          | readyDone =>
            obtain ⟨ht0, _, hp⟩ := hm; have : t = ⟨0, by decide⟩ := Fin.ext ht0; subst this
            rw [hp] at atPC; injection atPC with h'; injection h' with h''; subst h''
            have hscD : Expr.Scoped (k2Thread r.val pid.val 0) (k2DoneCur r.val pid.val 0).names := by
              intro n reg hm'; rcases List.mem_cons.mp hm' with hm' | hm'
              · cases hm'
              · rcases List.mem_cons.mp hm' with hm' | hm'
                · cases hm'
                · exact k2ActiveNames_scoped r.val pid.val 0 n reg hm'
            have hl := k2CursorLaunch_step_finish (Or.inl rfl) k2Cells r pid ⟨0, by decide⟩ _ hscD
              s.mem (k2_stage_done r ⟨pid.val, by omega⟩ s.mem)
            rw [hl.2.2.1] at success; injection success with h'; rw [h']
        · rcases hs.inactivePos r pid (Nat.le_of_not_lt hpd) t with hnone | ⟨_, hp⟩
          · rw [hnone] at atPC; cases atPC
          · rw [hp] at atPC; injection atPC with h'; injection h' with h''; subst h''
            have hl := k2CursorLaunch_step_finish (Or.inl rfl) k2Cells r pid t _
              (k2InitNames_scoped r.val pid.val t.val) s.mem
              (k2_stage_init_inactive (by decide) r pid t (Nat.le_of_not_lt hpd) s.mem)
            rw [hl.2.2.1] at success; injection success with h'; rw [h']
      | @fire aFire _ _ _ _ _ atPC _ ev =>
        have hpart : ∃ r : Fin 3, ∃ pid : Fin 3, ∃ t : Fin 2, aFire = k2Thread r.val pid.val t.val := by
          by_contra hn
          rw [hs.nonPartNone aFire (fun r pid t h1 h2 h3 he => hn ⟨⟨r, h1⟩, ⟨pid, h2⟩, ⟨t, h3⟩, he⟩)] at atPC
          cases atPC
        obtain ⟨r, pid, t, hA⟩ := hpart
        rw [hA] at atPC
        by_cases hpd : pid.val < 1
        · obtain ⟨pos, hm, _, _, _, _, _, _⟩ := hs.activePos r pid hpd t
          cases pos with
          | readyInit | readyLoad _ _ | readyErr _ _ _ | readySyncArr | readySyncWait | readyAfterSync =>
            obtain ⟨_, hp⟩ := hm; rw [hp] at atPC; cases atPC
          | readyDone =>
            obtain ⟨_, _, hp⟩ := hm; rw [hp] at atPC; cases atPC
          | readyStore _ _ _ =>
            obtain ⟨_, _, _, hp⟩ := hm; rw [hp] at atPC; cases atPC
          | finished =>
            rw [hm] at atPC; cases atPC
          | waitLoad _ | waitSyncArr | waitSyncWait =>
            obtain ⟨_, hp, _⟩ := hm; rw [hp] at atPC; injection atPC with h'; cases h'
            cases ev with
            | cons _ _ _ hfire hrest =>
              cases hrest with
              | nil => cases hfire; rfl
          | waitStore _ _ =>
            obtain ⟨_, _, hp, _⟩ := hm; rw [hp] at atPC; injection atPC with h'; cases h'
            cases ev with
            | cons _ _ _ hfire hrest =>
              cases hrest with
              | nil =>
                cases hfire with
                | store =>
                  refine k2Cells.read_other _ _ _ _ ?_
                  intro hEq; rw [agAddr_eq_iff] at hEq
                  have hr0 : r.val = 0 := by omega
                  have hp0 : pid.val = 0 := by omega
                  rw [hr0, hp0] at hEq; simp at hEq
          | waitSt =>
            obtain ⟨_, _, hp, _⟩ := hm; rw [hp] at atPC; injection atPC with h'; cases h'
            cases ev with
            | cons _ _ _ hfire hrest =>
              cases hrest with
              | nil =>
                cases hfire with
                | store => exact k2Cells.read_other _ _ _ _ (agAddr_ne_sigAddr _ _ _ _)
        · rcases hs.inactivePos r pid (Nat.le_of_not_lt hpd) t with hnone | ⟨_, hp⟩
          · rw [hnone] at atPC; cases atPC
          · rw [hp] at atPC; cases atPC
  intro hres
  have h20 := hres 2 0 ⟨0, by decide⟩
  rw [allGather_apply] at h20
  change f.mem.cell (agAddr 2 0) = .of .fp16 (witnessX 0 (0, ⟨0, by decide⟩)) at h20
  rw [huntouched (k2StateInv_initial (Or.inl rfl) k2Cells witnessInit) run] at h20
  revert h20
  norm_num [Launch.initial, witnessInit, witnessX, agAddr, MemCell.of]

/-- **Raw-Launch Corollary of Negative Control 2 (`k2RawLaunch 1 k2Cells`):**
Under `DISPATCH_BLOCK_NUM = 1`, the raw shared-frontend launch `k2RawLaunch 1 k2Cells` completes
cleanly and fails `K2Result witnessX` on every completed run. -/
theorem k2Raw_neg_missing_peer :
    ∃ cs g, Run (k2RawLaunch 1 k2Cells) ((k2RawLaunch 1 k2Cells).initial witnessInit) cs g ∧
      Complete g ∧ ¬ K2Result witnessX g.mem := by
  obtain ⟨cs, s, runS, doneS, hneg⟩ := k2_neg_missing_peer
  obtain ⟨g, runG, _, hmem, _, _, hcomp, _⟩ := k2Cursor_to_raw_sim (Or.inl rfl) k2Cells witnessInit runS
  exact ⟨cs, g, runG, hcomp.mp doneS, hmem ▸ hneg⟩

/-! ### Negative Control 3 (Semantic): Omitting `T.sync_threads()` passes shared-frontend lowering
but publishes `signal_buffer[1, 0] = 1` while thread 1's payload `ag_buffer[1, 8]` is still stale `0`! -/

mutual
private def dropSyncStmt : Statement → List Statement
  | .invoke `T.sync_threads [] => []
  | .branch c y n => [.branch c (dropSyncStmts y) (dropSyncStmts n)]
  | .kernel g bs b => [.kernel g bs (dropSyncStmts b)]
  | s => [s]

private def dropSyncStmts : List Statement → List Statement
  | [] => []
  | s :: ss => dropSyncStmt s ++ dropSyncStmts ss
end

/-- AST mutation of `K2AllGather.program` that deletes `T.sync_threads()`. -/
def k2NoSyncProgram : Program :=
  match K2AllGather.program.definition with
  | .factory f pre prim ret =>
    { K2AllGather.program with
      definition := .factory f pre { prim with body := dropSyncStmts prim.body } ret }
  | .direct fn =>
    { K2AllGather.program with
      definition := .direct { fn with body := dropSyncStmts fn.body } }

def k2NoSyncSpec? : Except String Program :=
  k2NoSyncProgram.bind
    [(`WORLD_SIZE, .integer 3), (`M_PER_RANK, .integer 1), (`N, .integer 16),
     (`DISPATCH_BLOCK_NUM, .integer 2), (`SIGNAL_TARGET, .integer 1),
     (`THREADS, .integer 2), (`dtype, .string "float16")]

def k2NoSyncSpec : Program := k2NoSyncSpec?.toOption.getD k2NoSyncProgram

def k2NoSyncBody : List Statement :=
  SyncCut.declareThreads 2 :: MemCut.declareRanks 3 ::
    (k2NoSyncSpec.threadBody.toOption.map (·.code)).getD []

def k2NoSyncThreads : Agent → Option ScaleArgs
  | .thread ⟨r, [pid]⟩ 0 t =>
    if r < 3 ∧ pid < 3 ∧ t < 2 then
      (ScaleArgs.ofProgram k2NoSyncSpec r 3 [pid] [t, 0, 0]
        k2Symm k2SigRegion .triv Ops.supportConservative).toOption
    else none
  | _ => none

/-- Shared-frontend launch of `k2NoSyncProgram` through `Nested.threadLaunchWithPutBlock`. -/
noncomputable def k2NoSyncLaunch (w : CellWrites) : Dist.Launch (Except String Cursor) :=
  Nested.threadLaunchWithPutBlock (k2Env w) k2StubState k2NoSyncThreads k2NoSyncBody [`signal_buffer]

theorem k2NoSync_frontend_ok :
    k2NoSyncSpec? = .ok k2NoSyncSpec ∧
    k2NoSyncSpec.accepted = Bool.true ∧
    k2NoSyncSpec.noncoherentLoadsAccepted = Bool.true ∧
    Nested.uniformCheck k2NoSyncBody = .ok () :=
  ⟨rfl, by decide +kernel, by decide +kernel, by decide +kernel⟩

private theorem k2NoSync_args_000 :
    ScaleArgs.ofProgram k2NoSyncSpec 0 3 [0] [0, 0, 0]
      k2Symm k2SigRegion .triv Ops.supportConservative = .ok (k2Args 0 0 0) := by
  unfold ScaleArgs.ofProgram ScaleArgs.ofProgramCore
  rw [k2NoSync_frontend_ok.2.1]; rfl'

private def k2NoSyncInitCur000 : Cursor :=
  { names := k2InitNames 0 0
    fixed := k2Fixed
    floats := none
    todo :=
      [SyncCut.declareThreads 2, MemCut.declareRanks 3,
       .assign (.variable `rank) (.integer 0),
       .assign (.variable `world_size) (.integer 3),
       .assign (.variable `tx) (.integer 0),
       .branch (.binary .lt (.ident `pid) (.integer 2))
         [.assign (.variable `peer)
            (.binary .mod (.binary .add (.binary .add (.ident `rank) (.ident `pid)) (.integer 1))
              (.ident `world_size)),
          k2PutStmt, k2StBranchStmt]
         []]
    signals := [`signal_buffer] }

private def k2NoSyncPutCur000 (k : Nat) (val : Option Expr.Scalar) : Cursor :=
  { names := PutCut.bind k val (k2ActiveNames 0 0 0)
    fixed := k2Fixed
    floats := none
    todo := [k2PutStmt, k2StBranchStmt]
    signals := [`signal_buffer] }

private def k2NoSyncAfterPutCur000 : Cursor :=
  { names := k2ActiveNames 0 0 0
    fixed := k2Fixed
    floats := none
    todo := [k2StBranchStmt]
    signals := [`signal_buffer] }

private def k2NoSyncDoneCur000 : Cursor :=
  { names := k2ActiveNames 0 0 0
    fixed := k2Fixed
    floats := none
    todo := []
    signals := [`signal_buffer] }

/-- **Negative Control 3 (Semantic — Deleted `T.sync_threads()` Premature Signal Release):**
Deleting `T.sync_threads()` from `K2AllGather.program` STILL passes full DSL admission,
`ScaleArgs.ofProgram`, `Program.threadBody`, `Nested.uniformCheck`, and `Nested.programWithPutBlock`
lowering — yet `k2NoSyncLaunch k2Cells` reaches a state `f` where thread `(0, 0, 0)` has ALREADY
emitted `T.st(signal_buffer[0], 1, scope="sys", sem="release", dst_pe=1)` (`f.mem.cell (sigAddr 1 0) = .of .nat 1`)
while thread 1's payload chunk `ag_buffer[1, 8]` STILL holds its stale initial value `0`
(`f.mem.cell (agAddr 1 8) ≠ .of .fp16 (witnessX 0 (0, ⟨8, by decide⟩))`), violating the exact
publication guarantee proved by `k2_signal_publishes_payload` on the unmodified kernel! -/
theorem k2_neg_no_sync_premature_signal :
    ∃ cs f, Run (k2NoSyncLaunch k2Cells) ((k2NoSyncLaunch k2Cells).initial witnessInit) cs f ∧
      f.mem.cell (sigAddr 1 0) = .of .nat 1 ∧
      f.mem.cell (agAddr 1 8) ≠ .of .fp16 (witnessX 0 (0, ⟨8, by decide⟩)) := by
  let L := k2NoSyncLaunch k2Cells
  let a := k2Thread 0 0 0
  have hwithin : a.within a := by simp [a, k2Thread, Agent.within]
  have hth0 : k2NoSyncThreads a = some (k2Args 0 0 0) := by
    simp only [k2NoSyncThreads, a, k2Thread, show (0 : Nat) < 3 ∧ (0 : Nat) < 3 ∧ (0 : Nat) < 2 by decide,
      k2NoSync_args_000]; rfl
  have hprog0 : L.program a = Nested.programWithPutBlock (k2Args 0 0 0).worker k2SigRegion := by
    unfold L k2NoSyncLaunch Nested.threadLaunchWithPutBlock Nested.threadLaunchWith
    simp only [hth0, k2Args_threadAgent 0 0 ⟨0, by decide⟩]; rfl
  have hstart0 : L.start a = some (.ok k2NoSyncInitCur000) := by
    unfold L k2NoSyncLaunch Nested.threadLaunchWithPutBlock Nested.threadLaunchWith Nested.threadLaunch
    simp only [k2NoSync_frontend_ok.2.2.2, Scale.threadLaunch, hth0,
      k2Args_threadAgent 0 0 ⟨0, by decide⟩, Option.map_some]
    congr 1; rfl'
  have hplan0 : k2NoSyncAfterPutCur000.putBlockPlan a (match k2PutStmt with | .invoke _ xs => xs | _ => []) =
      .ok (⟨agAddr 0 0, agAddr 1 0, 16⟩, 8) := by rfl'
  have hresolveLoad : ∀ (j : Fin 8) (q : Cursor),
      q.putDone = k2NoSyncAfterPutCur000 →
      SyncCut.threadsOf q.names = .ok 2 →
      PutCut.stepOf q.names = .ok (2 * j.val) →
      (∀ k v, q.putNext k2PutStmt k v = k2NoSyncPutCur000 k v) →
      q.resolveCutWithPutBlock k2PutStmt a k2SigRegion =
        .ok (.emitGroup ⟨a, .access .load (agAddr 0 j.val) .plain, .noValue⟩ []
          (PutCut.loadResult fun val => k2NoSyncPutCur000 (2 * j.val + 1) val)) := by
    intro j q hqD hth hst hnx
    unfold Cursor.resolveCutWithPutBlock Cursor.resolvePutBlock
    dsimp only [k2PutStmt, a, k2Thread, bind, Except.bind] at hplan0 ⊢
    rw [hth]
    simp only [show (0 : Nat) < 2 by decide, ↓reduceIte, hqD, hplan0, hst, Pure.pure, Except.pure]
    unfold PutBlockCut.step
    have hdiv : 2 * j.val / 2 = j.val := by omega
    have hmod : 2 * j.val % 2 = 0 := by omega
    rw [hdiv, k2_putBlock_elems_get ⟨0, by decide⟩ j]; dsimp only; rw [PutBlockCut.row_args]
    simp only [hmod, ↓reduceIte, PutCut.shift, agAddr, Nat.zero_mul, Nat.zero_add, Pure.pure, Except.pure]
    congr 1; congr 1; funext vs
    cases vs with
    | nil => simp [PutCut.loadResult]
    | cons x xs =>
      cases xs with
      | cons _ _ => simp [PutCut.loadResult]
      | nil =>
        cases x with
        | none => simp [PutCut.loadResult]
        | some c =>
          unfold PutCut.loadResult
          dsimp only
          cases PutCut.toScalar c with
          | none => rfl
          | some s =>
            dsimp only
            rw [show q.putNext (Statement.invoke `T.put_block _) (2 * j.val + 1) (some s) =
              k2NoSyncPutCur000 (2 * j.val + 1) (some s) from hnx (2 * j.val + 1) (some s)]
  have hresolveStore : ∀ (j : Fin 8) (v : Expr.Scalar) (c : MemCell), PutCut.ofScalar v = some c →
      ∀ (q : Cursor),
        q.putDone = k2NoSyncAfterPutCur000 →
        SyncCut.threadsOf q.names = .ok 2 →
        PutCut.stepOf q.names = .ok (2 * j.val + 1) →
        q.names.lookup PutCut.valueName = some v →
        q.putNext k2PutStmt (2 * j.val + 2) none = k2NoSyncPutCur000 (2 * j.val + 2) none →
      q.resolveCutWithPutBlock k2PutStmt a k2SigRegion =
        .ok (.emitGroup ⟨a, .access .store (agAddr 1 j.val) .plain, .store c⟩ []
          fun _ => .ok (if j.val + 1 < 8 then k2NoSyncPutCur000 (2 * j.val + 2) none else k2NoSyncAfterPutCur000)) := by
    intro j v c hc q hqD hth hst hv hnx
    unfold Cursor.resolveCutWithPutBlock Cursor.resolvePutBlock
    dsimp only [k2PutStmt, a, k2Thread, bind, Except.bind] at hplan0 hnx ⊢
    rw [hth]
    simp only [show (0 : Nat) < 2 by decide, ↓reduceIte, hqD, hplan0, hst, hv, Pure.pure, Except.pure]
    unfold PutBlockCut.step
    have hdiv : (2 * j.val + 1) / 2 = j.val := by omega
    have hmod : (2 * j.val + 1) % 2 = 1 := by omega
    rw [hdiv, k2_putBlock_elems_get ⟨0, by decide⟩ j]; dsimp only; rw [PutBlockCut.row_args]
    simp only [hmod, show (1 : Nat) ≠ 0 by decide, ↓reduceIte, hc, PutCut.shift, agAddr,
      Nat.zero_mul, Nat.zero_add, k2_putBlock_elems_len ⟨0, by decide⟩, Pure.pure, Except.pure,
      show 2 * j.val + 1 + 1 = 2 * j.val + 2 by omega, hnx]
  -- Stage 0 (init) of thread `(0,0,0)` on `k2NoSyncLaunch`
  have hstage0 : ∀ σ : DistState,
      ((L.program a).segment (.ok k2NoSyncInitCur000)).reads σ = ∅ ∧
      ((L.program a).segment (.ok k2NoSyncInitCur000)).writes σ = ∅ ∧
      ((L.program a).segment (.ok k2NoSyncInitCur000)).run σ = some σ ∧
      (L.program a).next (.ok k2NoSyncInitCur000) σ =
        .emitGroup ⟨a, .access .load (agAddr 0 0) .plain, .noValue⟩ []
          (PutCut.loadResult fun val => k2NoSyncPutCur000 1 val) := by
    intro σ; rw [hprog0]
    let ctx := (k2Args 0 0 0).worker
    let p := k2NoSyncInitCur000
    have hnested : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.true := rfl
    have hW : Nested.walkWithPutBlock ctx k2SigRegion p =
        .seq (LocalWord.writeback ctx none)
          (.seq (stmtFx ctx (.assign (.variable SyncCut.threadsName) (.integer 2)))
            (.seq (stmtFx ctx (.assign (.variable MemCut.ranksName) (.integer 3)))
              (.seq (stmtFx ctx (.assign (.variable `rank) (.integer 0)))
                (.seq (stmtFx ctx (.assign (.variable `world_size) (.integer 3)))
                  (.seq (stmtFx ctx (.assign (.variable `tx) (.integer 0)))
                    (.cond (Expr.eval · (.binary .lt (.ident `pid) (.integer 2)))
                      (Expr.evalReads · (.binary .lt (.ident `pid) (.integer 2)))
                      (fun
                        | .boolean Bool.true =>
                          .seq (stmtFx ctx (.assign (.variable `peer)
                            (.binary .mod (.binary .add (.binary .add (.ident `rank) (.ident `pid)) (.integer 1))
                              (.ident `world_size))))
                            (.leaf (Nested.checkWith Cursor.resolveCutWithPutBlock ctx k2SigRegion p
                              [k2PutStmt, k2StBranchStmt]) [k2PutStmt, k2StBranchStmt])
                        | .boolean Bool.false =>
                          .leaf (Nested.checkWith Cursor.resolveCutWithPutBlock ctx k2SigRegion p []) []
                        | _ => .fail "expected a boolean condition"))))))) := by
      unfold Nested.walkWithPutBlock Nested.walkWith; rw [hnested]; rfl
    have hres0 := hresolveLoad ⟨0, by decide⟩ k2NoSyncAfterPutCur000
      (by simp [Cursor.putDone, k2NoSyncAfterPutCur000, k2ActiveNames_clear]) rfl rfl
      (fun k v => by simp [Cursor.putNext, k2NoSyncAfterPutCur000, k2NoSyncPutCur000, k2ActiveNames_clear])
    let f0 := p.frame σ
    let f1 : Expr.Frame := { f0 with names := (SyncCut.threadsName, .integer 2) :: f0.names }
    let f2 : Expr.Frame := { f1 with names := (MemCut.ranksName, .integer 3) :: f1.names }
    let f3 : Expr.Frame := { f2 with names := (`rank, .integer 0) :: f2.names }
    let f4 : Expr.Frame := { f3 with names := (`world_size, .integer 3) :: f3.names }
    let f5 : Expr.Frame := { f4 with names := (`tx, .integer 0) :: f4.names }
    let f6 : Expr.Frame := k2NoSyncAfterPutCur000.frame σ
    have h0 := walk_seq_eval (A := LocalWord.writeback ctx none) (f := f0) (g := f0) rfl rfl rfl
    have hs1 := stmtFx_var_int (ctx := ctx) (f := f0) (n := SyncCut.threadsName) (v := .integer 2) (z := 2) (fun _ _ h => by cases h) (by rfl') rfl
    have hs2 := stmtFx_var_int (ctx := ctx) (f := f1) (n := MemCut.ranksName) (v := .integer 3) (z := 3) (fun _ _ h => by cases h) (by rfl') rfl
    have hs3 := stmtFx_var_int (ctx := ctx) (f := f2) (n := `rank) (v := .integer 0) (z := 0) (fun _ _ h => by cases h) (by rfl') rfl
    have hs4 := stmtFx_var_int (ctx := ctx) (f := f3) (n := `world_size) (v := .integer 3) (z := 3) (fun _ _ h => by cases h) (by rfl') rfl
    have hs5 := stmtFx_var_int (ctx := ctx) (f := f4) (n := `tx) (v := .integer 0) (z := 0) (fun _ _ h => by cases h) (by rfl') rfl
    have hs6 := stmtFx_var_int (ctx := ctx) (f := f5) (n := `peer)
      (v := .binary .mod (.binary .add (.binary .add (.ident `rank) (.ident `pid)) (.integer 1)) (.ident `world_size))
      (z := 1) (fun _ _ h => by cases h) (by rfl') (by simp [Expr.evalReads])
    have hc := walk_cond_eval (g := (Expr.eval · (.binary .lt (.ident `pid) (.integer 2))))
      (G := (Expr.evalReads · (.binary .lt (.ident `pid) (.integer 2)))) (f := f5) (v := Expr.Scalar.boolean Bool.true) (by rfl') (by simp [Expr.evalReads])
    have h1 := walk_seq_eval hs1.2.2 hs1.1 hs1.2.1
    have h2 := walk_seq_eval hs2.2.2 hs2.1 hs2.2.1
    have h3 := walk_seq_eval hs3.2.2 hs3.1 hs3.2.1
    have h4 := walk_seq_eval hs4.2.2 hs4.1 hs4.2.1
    have h5 := walk_seq_eval hs5.2.2 hs5.1 hs5.2.1
    have h6 := walk_seq_eval (g := f6) hs6.2.2 hs6.1 hs6.2.1
    have hl := walk_leaf_eval (chk := Nested.checkWith Cursor.resolveCutWithPutBlock ctx k2SigRegion p [k2PutStmt, k2StBranchStmt])
      (r := [k2PutStmt, k2StBranchStmt]) (f := f6)
    have hcut : (Nested.resume p [k2PutStmt, k2StBranchStmt]).cutAfterWithPutBlock ctx k2SigRegion f6 =
        .ok (.emitGroup ⟨a, .access .load (agAddr 0 0) .plain, .noValue⟩ []
          (PutCut.loadResult fun val => k2NoSyncPutCur000 1 val)) := by
      unfold Cursor.cutAfterWithPutBlock Cursor.cutAfterWith
      exact hres0
    have hrunW : (Nested.walkWithPutBlock ctx k2SigRegion p).run (p.frame σ) = .ok (f6, [k2PutStmt, k2StBranchStmt]) := by
      rw [hW, (h0 _).2.2, (h1 _).2.2, (h2 _).2.2, (h3 _).2.2, (h4 _).2.2, (h5 _).2.2, (hc _).2.2, (h6 _).2.2, hl.2.2]
      unfold Nested.checkWith
      change (fun _ => (f6, [k2PutStmt, k2StBranchStmt])) <$>
        ((fun _ => ()) <$> (Nested.resume p [k2PutStmt, k2StBranchStmt]).cutAfterWithPutBlock ctx k2SigRegion f6) = _
      rw [hcut]; rfl
    refine ⟨?_, ?_, ?_, ?_⟩
    · show (Nested.walkWithPutBlock ctx k2SigRegion p).reads (p.frame σ) = ∅
      rw [hW, (h0 _).1, (h1 _).1, (h2 _).1, (h3 _).1, (h4 _).1, (h5 _).1, (hc _).1, (h6 _).1, hl.1]
    · show (Nested.walkWithPutBlock ctx k2SigRegion p).writes (p.frame σ) = ∅
      rw [hW, (h0 _).2.1, (h1 _).2.1, (h2 _).2.1, (h3 _).2.1, (h4 _).2.1, (h5 _).2.1, (hc _).2.1, (h6 _).2.1, hl.2.1]
    · show (Prod.fst <$> (Nested.walkWithPutBlock ctx k2SigRegion p).run (p.frame σ)).toOption.map (·.memory) = some σ
      rw [hrunW]; rfl
    · show ((Nested.walkWithPutBlock ctx k2SigRegion p).run (p.frame σ) >>= fun fr =>
        (Nested.resume p fr.2).cutAfterWithPutBlock ctx k2SigRegion fr.1).toOption.getD .finish = _
      rw [hrunW]; dsimp only [Bind.bind, Except.bind]; rw [hcut]; rfl
  -- Stage afterPut (`if tx == 0: T.st(...)`) on `k2NoSyncLaunch`
  have hstageSt : ∀ σ : DistState,
      ((L.program a).segment (.ok k2NoSyncAfterPutCur000)).reads σ = ∅ ∧
      ((L.program a).segment (.ok k2NoSyncAfterPutCur000)).writes σ = ∅ ∧
      ((L.program a).segment (.ok k2NoSyncAfterPutCur000)).run σ = some σ ∧
      (L.program a).next (.ok k2NoSyncAfterPutCur000) σ =
        .emitGroup ⟨a, .access .store (sigAddr 1 0) (.atomic .sys .release), .store (.of .nat 1)⟩ []
          fun _ => .ok k2NoSyncDoneCur000 := by
    intro σ; rw [hprog0]
    let ctx := (k2Args 0 0 0).worker
    let p := k2NoSyncAfterPutCur000
    have hnested : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.true := rfl
    have hW : Nested.walkWithPutBlock ctx k2SigRegion p =
        .seq (LocalWord.writeback ctx none)
          (.cond (Expr.eval · (.binary .eq (.ident `tx) (.integer 0)))
            (Expr.evalReads · (.binary .eq (.ident `tx) (.integer 0)))
            (fun
              | .boolean Bool.true =>
                .leaf (Nested.checkWith Cursor.resolveCutWithPutBlock ctx k2SigRegion p [k2StStmt]) [k2StStmt]
              | .boolean Bool.false =>
                .leaf (Nested.checkWith Cursor.resolveCutWithPutBlock ctx k2SigRegion p []) []
              | _ => .fail "expected a boolean condition")) := by
      unfold Nested.walkWithPutBlock Nested.walkWith; rw [hnested]; rfl
    have hcut : (Nested.resume p [k2StStmt]).cutAfterWithPutBlock ctx k2SigRegion (p.frame σ) =
        .ok (.emitGroup ⟨a, .access .store (sigAddr 1 0) (.atomic .sys .release), .store (.of .nat 1)⟩ []
          fun _ => .ok k2NoSyncDoneCur000) := by rfl'
    have h0 := walk_seq_eval (A := LocalWord.writeback ctx none) (f := p.frame σ) (g := p.frame σ) rfl rfl rfl
    have hc := walk_cond_eval (g := (Expr.eval · (.binary .eq (.ident `tx) (.integer 0))))
      (G := (Expr.evalReads · (.binary .eq (.ident `tx) (.integer 0)))) (f := p.frame σ) (v := Expr.Scalar.boolean Bool.true) (by rfl') (by simp [Expr.evalReads])
    have hl := walk_leaf_eval (chk := Nested.checkWith Cursor.resolveCutWithPutBlock ctx k2SigRegion p [k2StStmt])
      (r := [k2StStmt]) (f := p.frame σ)
    have hrunW : (Nested.walkWithPutBlock ctx k2SigRegion p).run (p.frame σ) = .ok (p.frame σ, [k2StStmt]) := by
      rw [hW, (h0 _).2.2, (hc _).2.2, hl.2.2]; unfold Nested.checkWith
      change (fun _ => (p.frame σ, [k2StStmt])) <$>
        ((fun _ => ()) <$> (Nested.resume p [k2StStmt]).cutAfterWithPutBlock ctx k2SigRegion (p.frame σ)) = _
      rw [hcut]; rfl
    refine ⟨?_, ?_, ?_, ?_⟩
    · show (Nested.walkWithPutBlock ctx k2SigRegion p).reads (p.frame σ) = ∅
      rw [hW, (h0 _).1, (hc _).1, hl.1]
    · show (Nested.walkWithPutBlock ctx k2SigRegion p).writes (p.frame σ) = ∅
      rw [hW, (h0 _).2.1, (hc _).2.1, hl.2.1]
    · show (Prod.fst <$> (Nested.walkWithPutBlock ctx k2SigRegion p).run (p.frame σ)).toOption.map (·.memory) = some σ
      rw [hrunW]; rfl
    · show ((Nested.walkWithPutBlock ctx k2SigRegion p).run (p.frame σ) >>= fun fr =>
        (Nested.resume p fr.2).cutAfterWithPutBlock ctx k2SigRegion fr.1).toOption.getD .finish = _
      rw [hrunW]; dsimp only [Bind.bind, Except.bind]; rw [hcut]; rfl
  -- Loop thread `(0,0,0)` through its 8 `put_block` pairs (touching ONLY `agAddr 1 0..7`), keeping `agAddr 1 8` untouched!
  have hloop0 : ∀ (rem : Nat) (j : Nat) (hjr : j + rem = 8) {s0 : Config (Except String Cursor)},
      s0.pending = [] →
      (∀ x ∈ s0.trace, ∀ tr, x.2 ≠ .initiate tr) →
      (∀ k : Fin 8, s0.mem.cell (agAddr 0 k.val) = .of .fp16 (witnessX 0 (0, ⟨k.val, by omega⟩))) →
      s0.mem.cell (agAddr 1 8) = witnessInit.cell (agAddr 1 8) →
      s0.pc a = some (.ready (.ok (if j = 0 then k2NoSyncInitCur000
        else if j < 8 then k2NoSyncPutCur000 (2 * j) none else k2NoSyncAfterPutCur000))) →
      ∃ cs u, Run L s0 cs u ∧ u.pending = [] ∧
        (∀ x ∈ u.trace, ∀ tr, x.2 ≠ .initiate tr) ∧
        u.mem.cell (agAddr 1 8) = witnessInit.cell (agAddr 1 8) ∧
        u.pc a = some (.ready (.ok k2NoSyncAfterPutCur000)) := by
    intro rem
    induction rem with
    | zero =>
      intro j hjr s0 hp0 hcl0 _ h8 hpc0
      have hj8 : j = 8 := by omega
      subst hj8
      simp only [show (8 : Nat) ≠ 0 by decide, show ¬ (8 : Nat) < 8 by decide, ↓reduceIte] at hpc0
      exact ⟨[], s0, .nil _, hp0, hcl0, h8, hpc0⟩
    | succ rem' ih =>
      intro j hjr s0 hp0 hcl0 hsrc0 h8 hpc0
      have hjlt : j < 8 := by omega
      have hsegL :
          ((L.program a).segment (.ok (if j = 0 then k2NoSyncInitCur000 else k2NoSyncPutCur000 (2 * j) none))).reads s0.mem = ∅ ∧
          ((L.program a).segment (.ok (if j = 0 then k2NoSyncInitCur000 else k2NoSyncPutCur000 (2 * j) none))).writes s0.mem = ∅ ∧
          ((L.program a).segment (.ok (if j = 0 then k2NoSyncInitCur000 else k2NoSyncPutCur000 (2 * j) none))).run s0.mem = some s0.mem ∧
          (L.program a).next (.ok (if j = 0 then k2NoSyncInitCur000 else k2NoSyncPutCur000 (2 * j) none)) s0.mem =
            .emitGroup ⟨a, .access .load (agAddr 0 j) .plain, .noValue⟩ []
              (PutCut.loadResult fun val => k2NoSyncPutCur000 (2 * j + 1) val) := by
        by_cases hj0 : j = 0
        · subst hj0; simpa using hstage0 s0.mem
        · simp only [hj0, ↓reduceIte]; rw [hprog0]
          refine nested_flat_empty_step rfl rfl ?_ s0.mem
          unfold Cursor.cutAfterWithPutBlock Cursor.cutAfterWith
          exact hresolveLoad ⟨j, hjlt⟩ { k2NoSyncPutCur000 (2 * j) none with todo := [k2StBranchStmt] }
            (by simp [Cursor.putDone, k2NoSyncPutCur000, PutCut.clear_bind, k2ActiveNames_clear, k2NoSyncAfterPutCur000])
            (by simp only [k2NoSyncPutCur000, PutCut.bind, SyncCut.threadsOf, List.lookup]
                have : (SyncCut.threadsName == PutCut.stepName) = Bool.false := by decide
                rw [this]; rfl)
            (PutCut.stepOf_bind (2 * j) none (k2ActiveNames 0 0 0))
            (fun k v => by simp [Cursor.putNext, k2NoSyncPutCur000, PutCut.clear_bind, k2ActiveNames_clear])
      have hpc0' : s0.pc a = some (.ready (.ok (if j = 0 then k2NoSyncInitCur000 else k2NoSyncPutCur000 (2 * j) none))) := by
        simpa [hjlt] using hpc0
      have hownSeg : ∀ c, ((L.program a).segment (.ok c)).agent = a := fun _ => by rw [hprog0]; rfl
      have hnoIF : ∀ {s' : Config (Except String Cursor)}, (∀ x ∈ s'.trace, ∀ tr, x.2 ≠ .initiate tr) →
          ∀ q, ¬ InFlight s'.trace q := fun {s'} hcl q ⟨tr, hpos, _⟩ => by
        simp only [Transfer.pending] at hpos
        have hpos' : 0 < List.countP (fun x => decide (x.2 = Event.initiate tr)) s'.trace := by omega
        rw [List.countP_pos_iff] at hpos'
        obtain ⟨x, hx, he⟩ := hpos'; exact hcl x hx tr (by simpa using he)
      have hnoPF : ∀ {s' : Config (Except String Cursor)}, s'.pending = [] →
          ∀ em, ¬ PendingFence s'.toMachine em := fun {s'} hp em hpf => by
        rcases hpf with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> rw [hp] at ho <;> cases ho
      have st1 := step.segment hpc0' rfl (hownSeg _)
        (fun q hq => by rw [hsegL.1, hsegL.2.1] at hq; simp at hq) hsegL.2.2.1
      set s1 : Config (Except String Cursor) := { s0 with
        mem := s0.mem
        history := s0.history ++ [Occurrence.segment a _ _]
        pc := Function.update s0.pc a (((L.program a).next _ s0.mem).cursor) }
      have hcl1 : ∀ x ∈ s1.trace, ∀ tr, x.2 ≠ .initiate tr := by
        simpa [s1, trace_append_seg] using hcl0
      have st2 := step.fire (l := L) (s := s1) (a := a)
        (k := PutCut.loadResult fun val => k2NoSyncPutCur000 (2 * j + 1) val)
        (by simp [s1, Function.update_self, hsegL.2.2.2, Next.cursor])
        (fun _ hx => by simp at hx; subst hx; exact hwithin)
        (.cons (fun _ q _ hq => by simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩; exact k2_acc_ag _ _ _)
          (fun _ q _ _ => hnoIF hcl1 q) (hnoPF (s' := s1) hp0 _) (.load a (agAddr 0 j) .plain) (.nil _))
      let valSc : Expr.Scalar := .float .fp16 (witnessX 0 (0, ⟨j, by omega⟩))
      let cellVal : MemCell := .of .fp16 (witnessX 0 (0, ⟨j, by omega⟩))
      have hlr : PutCut.loadResult (fun val => k2NoSyncPutCur000 (2 * j + 1) val) [some (s1.mem.cell (agAddr 0 j))] =
          .ok (k2NoSyncPutCur000 (2 * j + 1) (some valSc)) := by
        change PutCut.loadResult _ [some (s0.mem.cell (agAddr 0 j))] = _
        rw [hsrc0 ⟨j, hjlt⟩]; rfl
      set s2 : Config (Except String Cursor) := {
        mem := s1.mem
        history := s1.history ++ [.issued a ⟨a, .access .load (agAddr 0 j) .plain, .noValue⟩]
        pending := s1.pending
        pc := Function.update s1.pc a (some (.ready (PutCut.loadResult (fun val => k2NoSyncPutCur000 (2 * j + 1) val) [some (s1.mem.cell (agAddr 0 j))]))) }
      have hcl2 : ∀ x ∈ s2.trace, ∀ tr, x.2 ≠ .initiate tr := by
        intro x hx tr; rw [show s2.trace = s1.trace ++ _ from trace_append_issued _ _ _] at hx
        simp only [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl; exact hcl1 x hx tr; intro h; cases h
      have hsegS :
          ((L.program a).segment (.ok (k2NoSyncPutCur000 (2 * j + 1) (some valSc)))).reads s2.mem = ∅ ∧
          ((L.program a).segment (.ok (k2NoSyncPutCur000 (2 * j + 1) (some valSc)))).writes s2.mem = ∅ ∧
          ((L.program a).segment (.ok (k2NoSyncPutCur000 (2 * j + 1) (some valSc)))).run s2.mem = some s2.mem ∧
          (L.program a).next (.ok (k2NoSyncPutCur000 (2 * j + 1) (some valSc))) s2.mem =
            .emitGroup ⟨a, .access .store (agAddr 1 j) .plain, .store cellVal⟩ []
              fun _ => .ok (if j + 1 < 8 then k2NoSyncPutCur000 (2 * j + 2) none else k2NoSyncAfterPutCur000) := by
        rw [hprog0]
        refine nested_flat_empty_step rfl rfl ?_ s2.mem
        unfold Cursor.cutAfterWithPutBlock Cursor.cutAfterWith
        exact hresolveStore ⟨j, hjlt⟩ valSc cellVal rfl
          { k2NoSyncPutCur000 (2 * j + 1) (some valSc) with todo := [k2StBranchStmt] }
          (by simp [Cursor.putDone, k2NoSyncPutCur000, PutCut.clear_bind, k2ActiveNames_clear, k2NoSyncAfterPutCur000])
          (by
            simp only [k2NoSyncPutCur000, PutCut.bind, SyncCut.threadsOf, List.lookup]
            have h1 : (SyncCut.threadsName == PutCut.stepName) = Bool.false := by decide
            have h2 : (SyncCut.threadsName == PutCut.valueName) = Bool.false := by decide
            rw [h1, h2]; rfl)
          (PutCut.stepOf_bind (2 * j + 1) (some valSc) (k2ActiveNames 0 0 0))
          (PutCut.lookup_value_bind (2 * j + 1) valSc (k2ActiveNames 0 0 0))
          (by simp [Cursor.putNext, k2NoSyncPutCur000, PutCut.clear_bind, k2ActiveNames_clear])
      have st3 := step.segment (l := L) (s := s2) (a := a)
        (by simp [s2, Function.update_self, hlr]) rfl (hownSeg _)
        (fun q hq => by rw [hsegS.1, hsegS.2.1] at hq; simp at hq) hsegS.2.2.1
      set s3 : Config (Except String Cursor) := { s2 with
        mem := s2.mem
        history := s2.history ++ [Occurrence.segment a _ _]
        pc := Function.update s2.pc a (((L.program a).next _ s2.mem).cursor) }
      have hcl3 : ∀ x ∈ s3.trace, ∀ tr, x.2 ≠ .initiate tr := by simpa [s3, trace_append_seg] using hcl2
      have st4 := step.fire (l := L) (s := s3) (a := a)
        (k := fun _ => .ok (if j + 1 < 8 then k2NoSyncPutCur000 (2 * j + 2) none else k2NoSyncAfterPutCur000))
        (by simp [s3, Function.update_self, hsegS.2.2.2, Next.cursor])
        (fun _ hx => by simp at hx; subst hx; exact hwithin)
        (.cons (fun _ q _ hq => by simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩; exact k2_acc_ag _ _ _)
          (fun _ q _ _ => hnoIF hcl3 q) (hnoPF (s' := s3) hp0 _) (.store a (agAddr 1 j) .plain cellVal) (.nil _))
      set s4 : Config (Except String Cursor) := {
        mem := k2Cells.put s3.mem (agAddr 1 j) cellVal
        history := s3.history ++ [.issued a ⟨a, .access .store (agAddr 1 j) .plain, .store cellVal⟩]
        pending := s3.pending
        pc := Function.update s3.pc a (some (.ready (.ok (if j + 1 < 8 then k2NoSyncPutCur000 (2 * j + 2) none else k2NoSyncAfterPutCur000)))) }
      have hcl4 : ∀ x ∈ s4.trace, ∀ tr, x.2 ≠ .initiate tr := by
        intro x hx tr; rw [show s4.trace = s3.trace ++ _ from trace_append_issued _ _ _] at hx
        simp only [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl; exact hcl3 x hx tr; intro h; cases h
      have hsrc4 : ∀ k : Fin 8, s4.mem.cell (agAddr 0 k.val) = .of .fp16 (witnessX 0 (0, ⟨k.val, by omega⟩)) := fun k => by
        have hne : agAddr 0 k.val ≠ agAddr 1 j := by intro h; rw [agAddr_eq_iff] at h; omega
        exact (k2Cells.read_other _ _ _ _ hne).trans (hsrc0 k)
      have h8_4 : s4.mem.cell (agAddr 1 8) = witnessInit.cell (agAddr 1 8) := by
        have hne : agAddr 1 8 ≠ agAddr 1 j := by intro h; rw [agAddr_eq_iff] at h; omega
        exact (k2Cells.read_other _ _ _ _ hne).trans h8
      obtain ⟨csR, u, rR, hpU, hclU, h8U, hpcU⟩ := ih (j + 1) (by omega) (s0 := s4) hp0 hcl4 hsrc4 h8_4
        (by simp [s4, Nat.mul_add])
      exact ⟨[.agent a, .agent a, .agent a, .agent a] ++ csR, u,
        run_trans (Run.cons st1 (Run.cons st2 (Run.cons st3 (Run.cons st4 (Run.nil _))))) rR,
        hpU, hclU, h8U, hpcU⟩
  -- Run the 8 pairs of thread `(0,0,0)` from `L.initial witnessInit`
  obtain ⟨csP, sP, rP, hpP, hclP, h8P, hpcP⟩ := hloop0 8 0 rfl (s0 := L.initial witnessInit) rfl
    (by simp [Launch.initial, Machine.trace])
    (fun k => by simpa [Launch.initial, Nat.zero_mul, Nat.zero_add] using witness_inputs 0 ⟨k.val, by omega⟩) rfl
    (by simp [Launch.initial, hstart0])
  -- Immediately fire `T.st(signal_buffer[0], 1, scope="sys", sem="release", dst_pe=1)`!
  have hst := hstageSt sP.mem
  have stSeg := step.segment (l := L) (s := sP) (a := a) hpcP rfl (by rw [hprog0]; rfl)
    (fun q hq => by rw [hst.1, hst.2.1] at hq; simp at hq) hst.2.2.1
  set sS1 : Config (Except String Cursor) := { sP with
    mem := sP.mem
    history := sP.history ++ [Occurrence.segment a _ _]
    pc := Function.update sP.pc a (((L.program a).next _ sP.mem).cursor) }
  have hclS1 : ∀ x ∈ sS1.trace, ∀ tr, x.2 ≠ .initiate tr := by simpa [sS1, trace_append_seg] using hclP
  have hnoIF1 : ∀ q, ¬ InFlight sS1.trace q := fun q ⟨tr, hpos, _⟩ => by
    simp only [Transfer.pending] at hpos
    have hpos' : 0 < List.countP (fun x => decide (x.2 = .initiate tr)) sS1.trace := by omega
    rw [List.countP_pos_iff] at hpos'
    obtain ⟨x, hx, he⟩ := hpos'; exact hclS1 x hx tr (by simpa using he)
  have hnoPF1 : ∀ em, ¬ PendingFence sS1.toMachine em := fun em hpf => by
    rcases hpf with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> rw [hpP] at ho <;> cases ho
  have stFire := step.fire (l := L) (s := sS1) (a := a)
    (k := fun _ => .ok k2NoSyncDoneCur000)
    (by simp [sS1, Function.update_self, hst.2.2.2, Next.cursor])
    (fun _ hx => by simp at hx; subst hx; exact hwithin)
    (.cons (fun _ q _ hq => by simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩; exact k2_acc_sig _ _ _)
      (fun _ q _ _ => hnoIF1 q) (hnoPF1 _) (.store a (sigAddr 1 0) (.atomic .sys .release) (.of .nat 1)) (.nil _))
  set f : Config (Except String Cursor) := {
    mem := k2Cells.put sS1.mem (sigAddr 1 0) (.of .nat 1)
    history := sS1.history ++ [.issued a ⟨a, .access .store (sigAddr 1 0) (.atomic .sys .release), .store (.of .nat 1)⟩]
    pending := sS1.pending
    pc := Function.update sS1.pc a (some (.ready (.ok k2NoSyncDoneCur000))) }
  refine ⟨csP ++ [.agent a, .agent a], f,
    run_trans rP (Run.cons stSeg (Run.cons stFire (Run.nil _))),
    k2Cells.read_same _ _ _, ?_⟩
  have h8F : f.mem.cell (agAddr 1 8) = witnessInit.cell (agAddr 1 8) :=
    (k2Cells.read_other _ _ _ _ (agAddr_ne_sigAddr _ _ _ _)).trans h8P
  rw [h8F]
  norm_num [Launch.initial, witnessInit, witnessX, agAddr, MemCell.of]

/-! ### Negative Control 4 (Semantic): Weakening `scope="sys"` → `scope="gpu"` on `T.st`
passes shared-frontend lowering (`Nested.programWithPutBlock` succeeds!), yet fails cross-rank
`SyncEdge` against every peer-rank acquire (whereas unmodified `k2CursorLaunch` satisfies it). -/

private def weakenScopeArg : Argument → Argument
  | .keyword `scope (.string "sys") => .keyword `scope (.string "gpu")
  | a => a

mutual
private def weakenScopeStmt : Statement → Statement
  | .invoke `T.st args => .invoke `T.st (args.map weakenScopeArg)
  | .branch c y n => .branch c (weakenScopeStmts y) (weakenScopeStmts n)
  | .kernel g bs b => .kernel g bs (weakenScopeStmts b)
  | s => s

private def weakenScopeStmts : List Statement → List Statement
  | [] => []
  | s :: ss => weakenScopeStmt s :: weakenScopeStmts ss
end

/-- AST mutation of `K2AllGather.program` replacing `scope="sys"` with `scope="gpu"` on `T.st`. -/
def k2GpuScopeProgram : Program :=
  match K2AllGather.program.definition with
  | .factory f pre prim ret =>
    { K2AllGather.program with
      definition := .factory f pre { prim with body := weakenScopeStmts prim.body } ret }
  | .direct fn =>
    { K2AllGather.program with
      definition := .direct { fn with body := weakenScopeStmts fn.body } }

def k2GpuScopeSpec? : Except String Program :=
  k2GpuScopeProgram.bind
    [(`WORLD_SIZE, .integer 3), (`M_PER_RANK, .integer 1), (`N, .integer 16),
     (`DISPATCH_BLOCK_NUM, .integer 2), (`SIGNAL_TARGET, .integer 1),
     (`THREADS, .integer 2), (`dtype, .string "float16")]

def k2GpuScopeSpec : Program := k2GpuScopeSpec?.toOption.getD k2GpuScopeProgram

def k2GpuScopeBody : List Statement :=
  SyncCut.declareThreads 2 :: MemCut.declareRanks 3 ::
    (k2GpuScopeSpec.threadBody.toOption.map (·.code)).getD []

def k2GpuScopeThreads : Agent → Option ScaleArgs
  | .thread ⟨r, [pid]⟩ 0 t =>
    if r < 3 ∧ pid < 3 ∧ t < 2 then
      (ScaleArgs.ofProgram k2GpuScopeSpec r 3 [pid] [t, 0, 0]
        k2Symm k2SigRegion .triv Ops.supportConservative).toOption
    else none
  | _ => none

noncomputable def k2GpuScopeLaunch (w : CellWrites) : Dist.Launch (Except String Cursor) :=
  Nested.threadLaunchWithPutBlock (k2Env w) k2StubState k2GpuScopeThreads k2GpuScopeBody [`signal_buffer]

theorem k2GpuScope_frontend_ok :
    k2GpuScopeSpec? = .ok k2GpuScopeSpec ∧
    k2GpuScopeSpec.accepted = Bool.true ∧
    k2GpuScopeSpec.noncoherentLoadsAccepted = Bool.true ∧
    Nested.uniformCheck k2GpuScopeBody = .ok () :=
  ⟨rfl, by decide +kernel, by decide +kernel, by decide +kernel⟩

private def k2GpuStBranchStmt : Statement :=
  .branch (.binary .eq (.ident `tx) (.integer 0))
    [.invoke `T.st
      [.pos (.index `signal_buffer [.atIndex (.ident `rank)]),
       .pos (.integer 1),
       .keyword `scope (.string "gpu"),
       .keyword `sem (.string "release"),
       .keyword `dst_pe (.ident `peer)]]
    []

private def k2GpuStStmt : Statement :=
  .invoke `T.st
    [.pos (.index `signal_buffer [.atIndex (.ident `rank)]),
     .pos (.integer 1),
     .keyword `scope (.string "gpu"),
     .keyword `sem (.string "release"),
     .keyword `dst_pe (.ident `peer)]

private def k2GpuInitCur (r pid t : Nat) : Cursor :=
  { names := k2InitNames r pid
    fixed := k2Fixed
    floats := none
    todo :=
      [SyncCut.declareThreads 2, MemCut.declareRanks 3,
       .assign (.variable `rank) (.integer r),
       .assign (.variable `world_size) (.integer 3),
       .assign (.variable `tx) (.integer t),
       .branch (.binary .lt (.ident `pid) (.integer 2))
         [.assign (.variable `peer)
            (.binary .mod (.binary .add (.binary .add (.ident `rank) (.ident `pid)) (.integer 1))
              (.ident `world_size)),
          k2PutStmt, k2SyncStmt, k2GpuStBranchStmt]
         []]
    signals := [`signal_buffer] }

private def k2GpuAfterSyncCur (r pid t : Nat) : Cursor :=
  { names := (SyncCut.phaseName, .integer 2) :: (SyncCut.phaseName, .integer 1) :: k2ActiveNames r pid t
    fixed := k2Fixed
    floats := none
    todo := [k2GpuStBranchStmt]
    signals := [`signal_buffer] }

/-- **Negative Control 4 (Semantic — `scope="sys"` → `scope="gpu"` Cross-Rank Sync Failure):**
1. Mutating `scope="sys"` to `scope="gpu"` on `T.st` in `K2AllGather.program` STILL passes full DSL
   admission, `ScaleArgs.ofProgram`, `Program.threadBody`, `Nested.uniformCheck`, and starts every
   active CTA's thread 0 at `k2GpuInitCur` (carrying the mutated `scope="gpu"` `T.st` branch) and
   lowers cleanly through `Nested.programWithPutBlock` to `.access .store (sigAddr peer r) (.atomic .gpu .release)`.
2. For EVERY active CTA `(r, pid)` (`pid < 2`, `peer = (r + pid + 1) % 3 ≠ r`), EVERY address `q`,
   EVERY peer-rank actor `peerActor` with `peerActor.rankOf = peer`, and EVERY acquire event `acqEv`,
   the lowered GPU-scope release CANNOT form a cross-rank `SyncEdge .global`!
3. Conversely, the unmodified `k2CursorLaunch` release (`.atomic .sys .release`) DOES satisfy
   `SyncEdge .global` with any peer-rank `.atomic .sys .acquire` wait on `sigAddr peer r`. -/
theorem k2_neg_gpu_scope_no_cross_rank_sync (w : CellWrites) (r : Fin 3) (pid : Fin 2) (σ : DistState) :
    let a := k2Thread r.val pid.val 0
    let peer := (r.val + pid.val + 1) % 3
    let gpuStEv := Event.access .store (sigAddr peer r.val) (.atomic .gpu .release)
    let sysStEv := Event.access .store (sigAddr peer r.val) (.atomic .sys .release)
    -- 0. Shared front end starts thread 0 at the exact mutated AST (`scope="gpu"`)
    (k2GpuScopeLaunch w).start a = some (.ok (k2GpuInitCur r.val pid.val 0)) ∧
    -- 1. Shared front end succeeds and emits `gpuStEv`
    ((k2GpuScopeLaunch w).program a).next (.ok (k2GpuAfterSyncCur r.val pid.val 0)) σ =
      .emitGroup ⟨a, gpuStEv, .store (.of .nat 1)⟩ [] (fun _ => .ok (k2DoneCur r.val pid.val 0)) ∧
    -- 2. `gpuStEv` fails `SyncEdge` against EVERY peer-rank acquire
    (∀ (q : Addr) (peerActor : Agent) (acqEv : Event),
      peerActor.rankOf = peer → ¬ SyncEdge .global q (a, gpuStEv) (peerActor, acqEv)) ∧
    -- 3. Unmodified `sysStEv` satisfies `SyncEdge` with peer-rank `.atomic .sys .acquire` wait
    (∀ (q : Addr) (peerActor : Agent),
      SyncEdge .global q (a, sysStEv)
        (peerActor, .wait (.word (sigAddr peer r.val)) .eq 1 (.atomic .sys .acquire))) := by
  dsimp only
  have hargs : ScaleArgs.ofProgram k2GpuScopeSpec r.val 3 [pid.val] [0, 0, 0]
      k2Symm k2SigRegion .triv Ops.supportConservative = .ok (k2Args r.val pid.val 0) := by
    unfold ScaleArgs.ofProgram ScaleArgs.ofProgramCore
    rw [k2GpuScope_frontend_ok.2.1]
    fin_cases r <;> fin_cases pid <;> rfl'
  have hth : k2GpuScopeThreads (k2Thread r.val pid.val 0) = some (k2Args r.val pid.val 0) := by
    simp only [k2GpuScopeThreads, k2Thread, r.isLt, show pid.val < 3 by omega,
      show (0 : Nat) < 2 by decide, and_self, ↓reduceIte, hargs]; rfl
  have hprog : (k2GpuScopeLaunch w).program (k2Thread r.val pid.val 0) =
      Nested.programWithPutBlock (k2Args r.val pid.val 0).worker k2SigRegion := by
    unfold k2GpuScopeLaunch Nested.threadLaunchWithPutBlock Nested.threadLaunchWith
    simp only [hth, k2Args_threadAgent r.val pid.val ⟨0, by decide⟩, ↓reduceIte]; rfl
  refine ⟨?_, ?_, ?_, ?_⟩
  · unfold k2GpuScopeLaunch Nested.threadLaunchWithPutBlock Nested.threadLaunchWith Nested.threadLaunch
    simp only [k2GpuScope_frontend_ok.2.2.2, Scale.threadLaunch, hth,
      k2Args_threadAgent r.val pid.val ⟨0, by decide⟩, ↓reduceIte, Option.map_some]
    congr 1; fin_cases r <;> fin_cases pid <;> rfl'
  · rw [hprog]
    let ctx := (k2Args r.val pid.val 0).worker
    let p := k2GpuAfterSyncCur r.val pid.val 0
    have hnested : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.true := rfl
    have hW : Nested.walkWithPutBlock ctx k2SigRegion p =
        .seq (LocalWord.writeback ctx none)
          (.cond (Expr.eval · (.binary .eq (.ident `tx) (.integer 0)))
            (Expr.evalReads · (.binary .eq (.ident `tx) (.integer 0)))
            (fun
              | .boolean Bool.true =>
                .leaf (Nested.checkWith Cursor.resolveCutWithPutBlock ctx k2SigRegion p [k2GpuStStmt]) [k2GpuStStmt]
              | .boolean Bool.false =>
                .leaf (Nested.checkWith Cursor.resolveCutWithPutBlock ctx k2SigRegion p []) []
              | _ => .fail "expected a boolean condition")) := by
      unfold Nested.walkWithPutBlock Nested.walkWith; rw [hnested]; rfl
    have hbr : Expr.eval (p.frame σ) (.binary .eq (.ident `tx) (.integer 0)) = .ok (.boolean Bool.true) := by
      fin_cases r <;> fin_cases pid <;> rfl'
    have hbrR : Expr.evalReads (p.frame σ) (.binary .eq (.ident `tx) (.integer 0)) = ∅ := by
      simp [Expr.evalReads]
    have hcut : (Nested.resume p [k2GpuStStmt]).cutAfterWithPutBlock ctx k2SigRegion (p.frame σ) =
        .ok (.emitGroup
          ⟨k2Thread r.val pid.val 0,
           .access .store (sigAddr ((r.val + pid.val + 1) % 3) r.val) (.atomic .gpu .release),
           .store (.of .nat 1)⟩ []
          fun _ => .ok (k2DoneCur r.val pid.val 0)) := by
      fin_cases r <;> fin_cases pid <;> rfl'
    have h0 := walk_seq_eval (A := LocalWord.writeback ctx none) (f := p.frame σ) (g := p.frame σ) rfl rfl rfl
    have hc := walk_cond_eval (g := (Expr.eval · (.binary .eq (.ident `tx) (.integer 0))))
      (G := (Expr.evalReads · (.binary .eq (.ident `tx) (.integer 0)))) hbr hbrR
    have hl := walk_leaf_eval (chk := Nested.checkWith Cursor.resolveCutWithPutBlock ctx k2SigRegion p [k2GpuStStmt])
      (r := [k2GpuStStmt]) (f := p.frame σ)
    have hrun : (Nested.walkWithPutBlock ctx k2SigRegion p).run (p.frame σ) = .ok (p.frame σ, [k2GpuStStmt]) := by
      rw [hW, (h0 _).2.2, (hc _).2.2, hl.2.2]; unfold Nested.checkWith
      change (fun _ => (p.frame σ, [k2GpuStStmt])) <$>
        ((fun _ => ()) <$> (Nested.resume p [k2GpuStStmt]).cutAfterWithPutBlock ctx k2SigRegion (p.frame σ)) = _
      rw [hcut]; rfl
    show ((Nested.walkWithPutBlock ctx k2SigRegion p).run (p.frame σ) >>= fun fr =>
      (Nested.resume p fr.2).cutAfterWithPutBlock ctx k2SigRegion fr.1).toOption.getD .finish = _
    rw [hrun]; dsimp only [Bind.bind, Except.bind]; rw [hcut]; rfl
  · intro q peerActor acqEv hrank ⟨c, m1, m2, hrel, hacq, hpairs⟩
    simp only [Event.releaseOf?] at hrel
    obtain ⟨rfl, rfl⟩ := hrel
    cases m2 with
    | plain | shmem _ => simp [Mode.Pairs] at hpairs
    | atomic sc2 ord2 =>
      simp only [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, k2Thread, Agent.rankOf] at hpairs
      have hsame : (r.val + pid.val + 1) % 3 = r.val := by rw [← hrank]; exact hpairs.2.2.1.symm
      exact mod3_peer_ne r.isLt pid.isLt hsame
  · intro q peerActor
    refine ⟨.word (sigAddr ((r.val + pid.val + 1) % 3) r.val),
      .atomic .sys .release, .atomic .sys .acquire, rfl, rfl, ?_⟩
    simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers]

/-! ## 10. Axiom Hygiene and Trust Assumption Audit -/

#axiomsClean k2Spec_repaired_valid
#axiomsClean k2ThreadBody_repaired
#axiomsClean k2Args_ofProgram_repaired
#axiomsClean k2_putBlock_elems
#axiomsClean k2_soundLaunch
#axiomsClean k2_drf
#axiomsClean k2_no_fault
#axiomsClean k2_post
#axiomsClean k2_signal_publishes_payload
#axiomsClean k2_implementsAll_completes
#axiomsClean k2Raw_to_cursor_sim
#axiomsClean k2Cursor_to_raw_sim
#axiomsClean k2Raw_fault_iff
#axiomsClean k2Raw_drf
#axiomsClean k2Raw_no_fault
#axiomsClean k2Raw_post
#axiomsClean k2Raw_completes
#axiomsClean k2Raw_signal_publishes_payload
#axiomsClean k2_concrete_witness
#axiomsClean k2_neg_self_put_refused
#axiomsClean k2_neg_missing_peer
#axiomsClean k2Raw_neg_missing_peer
#axiomsClean k2NoSync_frontend_ok
#axiomsClean k2_neg_no_sync_premature_signal
#axiomsClean k2GpuScope_frontend_ok
#axiomsClean k2_neg_gpu_scope_no_cross_rank_sync

/--
info: Trust assumptions used by k2_implementsAll_completes:
  none
-/
#guard_msgs in #print_trust_assumptions k2_implementsAll_completes
/--
info: Trust assumptions used by k2Raw_to_cursor_sim:
  none
-/
#guard_msgs in #print_trust_assumptions k2Raw_to_cursor_sim
/--
info: Trust assumptions used by k2Raw_fault_iff:
  none
-/
#guard_msgs in #print_trust_assumptions k2Raw_fault_iff
/--
info: Trust assumptions used by k2Raw_drf:
  none
-/
#guard_msgs in #print_trust_assumptions k2Raw_drf
/--
info: Trust assumptions used by k2Raw_no_fault:
  none
-/
#guard_msgs in #print_trust_assumptions k2Raw_no_fault
/--
info: Trust assumptions used by k2Raw_post:
  none
-/
#guard_msgs in #print_trust_assumptions k2Raw_post
/--
info: Trust assumptions used by k2Raw_completes:
  none
-/
#guard_msgs in #print_trust_assumptions k2Raw_completes
/--
info: Trust assumptions used by k2Raw_signal_publishes_payload:
  none
-/
#guard_msgs in #print_trust_assumptions k2Raw_signal_publishes_payload
/--
info: Trust assumptions used by k2Raw_neg_missing_peer:
  none
-/
#guard_msgs in #print_trust_assumptions k2Raw_neg_missing_peer
/--
info: Trust assumptions used by k2_signal_publishes_payload:
  none
-/
#guard_msgs in #print_trust_assumptions k2_signal_publishes_payload
/--
info: Trust assumptions used by k2_concrete_witness:
  none
-/
#guard_msgs in #print_trust_assumptions k2_concrete_witness
/--
info: Trust assumptions used by k2_neg_self_put_refused:
  none
-/
#guard_msgs in #print_trust_assumptions k2_neg_self_put_refused
/--
info: Trust assumptions used by k2_neg_missing_peer:
  none
-/
#guard_msgs in #print_trust_assumptions k2_neg_missing_peer
/--
info: Trust assumptions used by k2_neg_no_sync_premature_signal:
  none
-/
#guard_msgs in #print_trust_assumptions k2_neg_no_sync_premature_signal
/--
info: Trust assumptions used by k2_neg_gpu_scope_no_cross_rank_sync:
  none
-/
#guard_msgs in #print_trust_assumptions k2_neg_gpu_scope_no_cross_rank_sync

end VeriTile.Bench.TileScaleTutorials.T02.Correct
