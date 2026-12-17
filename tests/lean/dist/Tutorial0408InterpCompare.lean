/- Interpreter and S4 schedule-explorer harness for `tutorial-04-08` (#1889 / #279).

Runs the actual VeriTile sequential interpreter (`VeriTile.Interp`) and distributed S4
explorer (`VeriTile.Dist.Explore`) on the Tutorial 04 (K7 `calc_gather_index._kernel` +
K6 `all_to_all_kernel` communication projection) and Tutorial 08 (K19 `ProducerMath.sourceMath`
GEMM tile + K21 `add_continuous_kernel` + `CombinedHandoff` publication/wait S4 launch)
kernels, exporting JSON results for comparison against the independent Python model in
`experiments/interp_gpu/batches/tutorial-04-08/judge.py`.

Scope notes:
- T04 K7 (`VeriTile.Bench.T04._kernel`) and T08 K21 (`VeriTile.Bench.T08.K21.addContinuous`)
  are reflected verbatim via `reflect_kernel` and executed through `VeriTile.Interp.Run.runGrid`.
- T08 K19's inner GEMM contraction executes the exact 3 statements of
  `VeriTile.Bench.T08.ProducerMath.sourceMath` (proved equal to the K19 source slice by
  `ProducerMath.source_math`), wrapped in a K-tile loop plus K19's BF16 epilogue cast/store.
- T04 K6 (`GridCompleted.Params`) is executed in `VeriTile.Dist.Explore` (`Exhaustive.explore`
  for cutoff measurement and delivery-only 4!=24 verification, and `Sample.samples` for sound
  seeded schedules across all 3 double-buffered rounds, both `withQuiet = false` and `true`).
- T08's 4-actor single-PE handoff (`CombinedHandoff`) and stale-flag negative control are
  explored exhaustively with `VeriTile.Dist.Explore.explore`. -/
import Lean.Data.Json
import VeriTile.Interp.Reflect
import VeriTile.Interp.Carrier.Float
import VeriTile.Interp.Carrier.FPValue
import VeriTile.Interp.Run.Grid
import VeriTile.Dist.Explore.Exhaustive
import VeriTile.Dist.Explore.Sample
import VeriTile.Dist.Explore.Reduce
import VeriTile.Meta.StatementAudit
import bench.dist.tutorials.T04.Kernels
import bench.dist.tutorials.T04.Proofs.GridCompleted
import bench.dist.tutorials.T04.Proofs.HostReturnGrid
import bench.dist.tutorials.T08.K21
import bench.dist.tutorials.T08.Proofs.ProducerMath

namespace VeriTile.Tests.Tutorial0408InterpCompare
open VeriTile VeriTile.Triton VeriTile.Triton.FP
open VeriTile.Interp VeriTile.Interp.Run VeriTile.Interp.Binary64
open VeriTile.Dist VeriTile.Dist.Explore

/-! ## 1. Tutorial 04 K7 (`calc_gather_index._kernel`) via `VeriTile.Interp` -/

/-- Wrapper of verbatim `VeriTile.Bench.T04._kernel` for reflection. -/
def t04K7 (blockSize : Nat) : ComputeKernel :=
  VeriTile.Bench.T04._kernel "scatter_index" "gather_index" blockSize

reflect_kernel t04K7

#axiomsClean t04K7.toReal_mirror

/-- Execute reflected T04 K7 through `VeriTile.Interp.Run.runGrid Binary64.algebra`. -/
def runT04K7 (scatterIdx : Array Int) (ntokens topk rowStart rowEnd blockSize : Nat) :
    Except String (Array Int) := do
  let total := ntokens * topk
  if scatterIdx.size != total then
    throw s!"scatter_index length {scatterIdx.size} != ntokens * topk ({total})"
  let outLen := rowEnd - rowStart
  let grid := [(total + blockSize - 1) / blockSize]
  let initMem : RegionName → Nat → Structural.Cell Float := fun reg off =>
    if reg == "scatter_index" then
      if h : off < scatterIdx.size then .mk .int scatterIdx[off] else .mk .int (-1)
    else if reg == "gather_index" then
      .mk .int 0
    else
      .mk .int 0
  let s0 : State Float := {
    init := initMem
    pids := fun _ => 0
    numPids := fun _ => 1
    undef := fun d _ _ => Structural.defaultValue d
  }
  let s0 := (((s0.setReg "ntokens" .int [] (fun _ => (ntokens : Int)))
    |>.setReg "topk" .int [] (fun _ => (topk : Int)))
    |>.setReg "row_start" .int [] (fun _ => (rowStart : Int)))
    |>.setReg "row_end" .int [] (fun _ => (rowEnd : Int))
  let some sf := runGrid Binary64.algebra (t04K7.mirror blockSize) grid s0
    | throw "T04 K7 kernel execution failed"
  let mut out : Array Int := Array.mkEmpty outLen
  for i in [:outLen] do
    let v : Int := (sf.read "gather_index" i).read .int
    out := out.push v
  return out

-- Quick self-check on a small K7 instance.
#guard match runT04K7 #[1, 0, 3, 2] 2 2 0 4 16 with
  | .ok arr => arr == #[0, 0, 1, 1]
  | .error _ => Bool.false

/-! ## 2. Tutorial 04 K6 (`all_to_all_kernel`) via `VeriTile.Dist.Explore` -/

/-- Canonical computable `CellWrites` backed by `DistState.putCell`. -/
def writes : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other s _ _ v h := DistState.cell_putCell_ne s h v
  local_frame s p v a := by
    unfold DistState.SameLocal DistState.view
    cases a <;> rfl
  commute s _ _ u v h := DistState.putCell_commute s h u v

/-- Computable initial `DistState` with `numRanks := W` and a cell function. -/
def mkDistState (W : Nat) (cellFn : Addr → MemCell) : DistState where
  numRanks := W
  cell := cellFn
  context _ := ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩

/-- Computable copies of `GridSignals` words and emissions (definitionally equal to
`GridSignals.word`, `elected`, `notify`, `waitFor`). -/
def t04FlagWord {W : Nat} (bank : Nat) (s p : Fin W) : Addr :=
  ⟨.global p.val, "flag", bank * W + s.val⟩

def t04Elected {W : Nat} (s p : Fin W) : Agent :=
  Agent.thread ⟨s.val, [p.val]⟩ 0 0

def t04Notify {W : Nat} (bank count : Nat) (s p : Fin W) : Emission :=
  ⟨t04Elected s p, .bump ⟨.word (t04FlagWord bank s p), .set, count, .shmem .release⟩, .noValue⟩

def t04WaitFor {W : Nat} (bank count : Nat) (s p : Fin W) : Emission :=
  ⟨t04Elected s p, .wait (.word (t04FlagWord bank p s)) .eq count (.shmem .acquire), .noValue⟩

/-- Computable parameters matching `Bench.T04.GridCompleted.Params`. -/
structure T04PhaseParams where
  combine : Bool
  withQuiet : Bool
  W : Nat
  e : Nat
  M : Nat
  H : Nat
  bank : Nat
  roundCount : Nat
  count : Nat → Nat → Nat

namespace T04PhaseParams

def toGridParams (p : T04PhaseParams) : VeriTile.Bench.T04.GridCompleted.Params :=
  ⟨p.combine, p.withQuiet, p.W, p.e, p.M, p.H, p.bank, p.roundCount, p.count⟩

def layout (p : T04PhaseParams) : AllToAllLayout p.W :=
  if p.combine then (VeriTile.Bench.T04.HostLayout.slotted p.W p.e p.M p.count).transpose
  else VeriTile.Bench.T04.HostLayout.slotted p.W p.e p.M p.count

def srcBase (p : T04PhaseParams) : Nat := if p.combine then p.bank * p.W * p.M else 0
def dstBase (p : T04PhaseParams) : Nat := if p.combine then 0 else p.bank * p.W * p.M
def putsThreshold (p : T04PhaseParams) : Nat := if p.combine then 1 else 2

def dataTx (p : T04PhaseParams) (q : Fin p.W × Fin p.W) : Transfer :=
  VeriTile.Bench.T04.Delivered.transfer VeriTile.Bench.T04.Delivered.payload p.layout p.H p.srcBase p.dstBase q

def headerTx (p : T04PhaseParams) (q : Fin p.W × Fin p.W) : Transfer :=
  VeriTile.Bench.T04.Delivered.transfer VeriTile.Bench.T04.Delivered.headers
    (VeriTile.Bench.T04.Delivered.headerLayout p.W p.e) 1 0 (p.bank * (p.W * p.e + p.W)) q

def owner {W : Nat} (q : Fin W × Fin W) : Agent := .cta ⟨q.1.val, [q.2.val]⟩
def ctaOf {W : Nat} (q : Fin W × Fin W) : Cta := ⟨q.1.val, [q.2.val]⟩
def phaseOf {W : Nat} (q : Fin W × Fin W) : Counter := .phase (ctaOf q) 0

def arrive {W : Nat} (q : Fin W × Fin W) : Emission :=
  ⟨owner q, .bump ⟨phaseOf q, .add, 1, .atomic .cta .release⟩, .noValue⟩

def atPhase {W : Nat} (q : Fin W × Fin W) (n : Nat) : Emission :=
  ⟨owner q, .wait (phaseOf q) .ge n (.atomic .cta .acquire), .noValue⟩

def issue {W : Nat} (q : Fin W × Fin W) (t : Transfer) : Emission :=
  ⟨owner q, .initiate t, .noValue⟩

def fence {W : Nat} (q : Fin W × Fin W) : Emission :=
  ⟨owner q, .fence (.shmem .release), .noValue⟩

def quietWait (p : T04PhaseParams) (q : Fin p.W × Fin p.W) : Emission :=
  ⟨t04Elected q.1 q.2,
    .wait (.delivered (owner q)) .ge p.putsThreshold (.shmem .acquire), .noValue⟩

def ctaCode (p : T04PhaseParams) (q : Fin p.W × Fin p.W) : List Emission :=
  [arrive q, atPhase q 1, issue q (p.dataTx q)] ++
  (if p.combine then [] else [issue q (p.headerTx q)]) ++
  [fence q] ++
  (if p.withQuiet then [p.quietWait q] else []) ++
  [arrive q, atPhase q 2, t04Notify p.bank p.roundCount q.1 q.2, t04WaitFor p.bank p.roundCount q.1 q.2]

def agentRoute (W : Nat) : Agent → Option (Fin W × Fin W)
  | .cta ⟨r, [k]⟩ => if h : r < W ∧ k < W then some (⟨r, h.1⟩, ⟨k, h.2⟩) else none
  | _ => none

def plan (p : T04PhaseParams) (a : Agent) : List Emission :=
  match agentRoute p.W a with
  | some q => p.ctaCode q
  | none => []

def symmRegion (r : RegionName) : Bool :=
  ["src", "dst", "splits_src", "splits_dst", "flag"].contains r.name

def launch (p : T04PhaseParams) : Launch Nat where
  program a :=
    ⟨fun _ => ⟨a, some, fun _ => ∅, fun _ => ∅⟩,
     fun pc _ =>
       match (p.plan a)[pc]? with
       | some e => .emitGroup e [] (fun _ => pc + 1)
       | none => .finish⟩
  start a := if (agentRoute p.W a).isSome then some 0 else none
  symm := symmRegion
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster
    | .phase c 0 => some [.cta c]
    | _ => none
  cells := writes

/-- Exact definitional correspondence with the proved `Bench.T04.GridCompleted.Params.launch`. -/
theorem launch_eq_gridCompleted (p : T04PhaseParams) :
    p.launch = p.toGridParams.launch writes := by
  have hRoute : ∀ a, agentRoute p.W a = VeriTile.Bench.T04.GridCompleted.Params.agentRoute p.W a := by
    intro a; cases a <;> rfl
  have hCode : ∀ q, p.ctaCode q = p.toGridParams.ctaCode q := by
    intro q
    simp [ctaCode, VeriTile.Bench.T04.GridCompleted.Params.ctaCode, toGridParams,
      arrive, VeriTile.Bench.T04.GridCompleted.Params.arrive,
      atPhase, VeriTile.Bench.T04.GridCompleted.Params.atPhase,
      issue, VeriTile.Bench.T04.GridCompleted.Params.issue,
      fence, VeriTile.Bench.T04.GridCompleted.Params.fence,
      quietWait, VeriTile.Bench.T04.GridCompleted.Params.quietWait,
      VeriTile.Bench.T04.GridCompleted.Params.notify, VeriTile.Bench.T04.GridCompleted.Params.waitFor,
      t04Notify, t04WaitFor, t04Elected, t04FlagWord,
      VeriTile.Bench.T04.GridSignals.notify, VeriTile.Bench.T04.GridSignals.waitFor,
      VeriTile.Bench.T04.GridSignals.elected, VeriTile.Bench.T04.GridSignals.word,
      dataTx, VeriTile.Bench.T04.GridCompleted.Params.dataTx,
      headerTx, VeriTile.Bench.T04.GridCompleted.Params.headerTx,
      layout, VeriTile.Bench.T04.GridCompleted.Params.layout,
      srcBase, VeriTile.Bench.T04.GridCompleted.Params.srcBase,
      dstBase, VeriTile.Bench.T04.GridCompleted.Params.dstBase,
      putsThreshold, VeriTile.Bench.T04.GridCompleted.Params.putsThreshold,
      phaseOf, VeriTile.Bench.T04.GridCompleted.Params.phaseOf,
      ctaOf, VeriTile.Bench.T04.GridCompleted.Params.ctaOf,
      owner, VeriTile.Bench.T04.Delivered.owner]
    rfl
  have hPlan : ∀ a, p.plan a = p.toGridParams.plan a := by
    intro a
    simp only [plan, VeriTile.Bench.T04.GridCompleted.Params.plan, toGridParams, hRoute a]
    cases VeriTile.Bench.T04.GridCompleted.Params.agentRoute p.W a with
    | none => rfl
    | some q => exact hCode q
  unfold launch VeriTile.Bench.T04.GridCompleted.Params.launch
  have h1 : (fun a => (⟨fun _ => ⟨a, some, fun _ => ∅, fun _ => ∅⟩,
      fun pc _ => match (p.plan a)[pc]? with | some e => .emitGroup e [] (fun _ => pc + 1) | none => .finish⟩ : AgentProgram Nat)) =
    (fun a => (⟨fun _ => ⟨a, some, fun _ => ∅, fun _ => ∅⟩,
      fun pc _ => match (p.toGridParams.plan a)[pc]? with | some e => .emitGroup e [] (fun _ => pc + 1) | none => .finish⟩ : AgentProgram Nat)) := by
    funext a; simp only [hPlan a]
  have h2 : (fun a => if (agentRoute p.W a).isSome then some 0 else none) =
    (fun a => if (VeriTile.Bench.T04.GridCompleted.Params.agentRoute p.toGridParams.W a).isSome then some 0 else none) := by
    funext a; simp only [toGridParams, hRoute a]; rfl
  have h3 : symmRegion = VeriTile.Bench.T04.GridCompleted.Params.symmRegion := rfl
  simp only [h1, h2, h3]
  rfl

def agents (W : Nat) : List Agent :=
  (List.finRange W).flatMap fun s => (List.finRange W).map fun d => owner (s, d)

def explorable (p : T04PhaseParams) : Explorable p.launch where
  agents := agents p.W
  starts a h := by
    simp only [launch] at h
    cases hr : agentRoute p.W a with
    | none => simp [hr] at h
    | some q =>
      rcases q with ⟨s, d⟩
      have ha : a = owner (s, d) := by
        cases a with
        | cta c =>
          rcases c with ⟨r, pids⟩
          cases pids with
          | nil => simp [agentRoute] at hr
          | cons k rest =>
            cases rest with
            | nil =>
              simp only [agentRoute] at hr
              split at hr
              · cases hr; rfl
              · cases hr
            | cons _ _ => simp [agentRoute] at hr
        | _ => simp [agentRoute] at hr
      subst ha
      simp only [agents, List.mem_flatMap, List.mem_map]
      exact ⟨s, List.mem_finRange s, d, List.mem_finRange d, rfl⟩
  footprint _ _ _ := []
  footprint_iff _ _ _ _ := by simp [launch]

/-- Reduced delivery-level S4 launch (each CTA issues only its data transfer) for exhaustive
`4! = 24` delivery-schedule verification inside `VeriTile.Dist.Explore.explore`. -/
def deliveryOnlyLaunch (p : T04PhaseParams) : Launch Nat where
  program a :=
    ⟨fun _ => ⟨a, some, fun _ => ∅, fun _ => ∅⟩,
     fun pc _ =>
       if pc == 0 then
         match agentRoute p.W a with
         | some q => .emitGroup (issue q (p.dataTx q)) [] (fun _ => 1)
         | none => .finish
       else .finish⟩
  start a := if (agentRoute p.W a).isSome then some 0 else none
  symm := symmRegion
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := writes

def deliveryOnlyExplorable (p : T04PhaseParams) : Explorable p.deliveryOnlyLaunch where
  agents := agents p.W
  starts a h := (p.explorable).starts a h
  footprint _ _ _ := []
  footprint_iff _ _ _ _ := by simp [deliveryOnlyLaunch]

end T04PhaseParams

#axiomsClean T04PhaseParams.launch_eq_gridCompleted

/-- Deterministically step CTA moves before any delivery (up to `fuel` steps).
Returns `(allCtasDone, pendingCount)` at the first configuration where no CTA move is enabled.
On `withQuiet = false` (unmodified T04), all 4 CTAs finish `waitFor` while all 8 NBI
transfers remain pending; on `withQuiet = true` (repaired T04), every CTA blocks at
`quietWait` with 0 CTAs finished until deliveries run. -/
def ctaFirstProbe (p : T04PhaseParams) (σ : DistState) (fuel : Nat) : Bool × Nat :=
  let X := p.explorable
  let rec go (n : Nat) (s : Config Nat) : Bool × Nat :=
    match n with
    | 0 => (X.agents.all (fun a => (s.pc a).isNone), s.pending.length)
    | k + 1 =>
      match (X.moves s).find? (fun ct => match ct.1 with | .agent _ => Bool.true | .delivery _ => Bool.false) with
      | some (_, next) => go k next
      | none => (X.agents.all (fun a => (s.pc a).isNone), s.pending.length)
  go fuel (p.launch.initial σ)

/-! ## 3. Tutorial 08 K19 (`ProducerMath.sourceMath` + epilogue) & K21 via `VeriTile.Interp` -/

/-- GEMM tile kernel executing the exact 3 statements of `VeriTile.Bench.T08.ProducerMath.sourceMath`
(T08:241-243: `a_desc.load`, `b_desc.load`, `tl.dot(a, b.T, accumulator)`) across all
`k_tiles = cdiv(K, BLOCK_K)` tiles, followed by K19's BF16 epilogue cast and descriptor store. -/
def t08K19TileKernel (m n k bm bn bk : Nat) : ComputeKernel :=
  let kTiles := (k + bk - 1) / bk
  let descA : ComputeStmt := .alg (.assign .blockPtr [bm, bk] "a_desc"
    (@Op.makeBlockPtr .bf16 (.cast ("a_ptr" : RegionName)) 0 [m, k] [bm, bk] [k, 1] [0, 0]))
  let descB : ComputeStmt := .alg (.assign .blockPtr [bn, bk] "b_desc"
    (@Op.makeBlockPtr .bf16 (.cast ("b_ptr" : RegionName)) 0 [n, k] [bn, bk] [k, 1] [0, 0]))
  let descC : ComputeStmt := .alg (.assign .blockPtr [bm, bn] "c_desc"
    (@Op.makeBlockPtr .bf16 (.cast ("c_ptr" : RegionName)) 0 [m, n] [bm, bn] [n, 1] [0, 0]))
  let initAcc : ComputeStmt := .alg (.assign .real [bm, bn] "accumulator" (.full [bm, bn] (.const 0)))
  let setOffsAm : ComputeStmt := .alg (.assign .int [] "offs_am"
    (.mul .int .nil (.castNatToInt (.programId 0)) (.castNatToInt (.constNat bm))))
  let setOffsBn : ComputeStmt := .alg (.assign .int [] "offs_bn"
    (.mul .int .nil (.castNatToInt (.programId 1)) (.castNatToInt (.constNat bn))))
  let setOffsK : ComputeStmt := .alg (.assign .int [] "offs_k"
    (.mul .int .nil (.castNatToInt (.ref .nat [] "ki")) (.castNatToInt (.constNat bk))))
  let kLoop : ComputeStmt := .forLoop "ki" kTiles
    [setOffsK,
     .alg (VeriTile.Bench.T08.ProducerMath.readA bm bk),
     .alg (VeriTile.Bench.T08.ProducerMath.readB bn bk),
     .alg (VeriTile.Bench.T08.ProducerMath.contractStmt bm bn bk)]
  let castC : ComputeStmt := .alg (.assign .bf16 [bm, bn] "c"
    (.castFloat .real .bf16 (.ref .real [bm, bn] "accumulator")))
  let storeC : ComputeStmt := .alg (.store .bf16 [bm, bn]
    (.blockPtr (.advanceBlockPtrDyn (.ref .blockPtr [bm, bn] "c_desc")
      [.ref .int [] "offs_am", .ref .int [] "offs_bn"]) [0, 1])
    (.ref .bf16 [bm, bn] "c") .none)
  .mk ["a_ptr", "b_ptr"] ["c_ptr"]
    [descA, descB, descC, initAcc, setOffsAm, setOffsBn, kLoop, castC, storeC]

theorem t08K19_inner_eq_sourceMath (m n k bm bn bk : Nat) :
    [VeriTile.Bench.T08.ProducerMath.readA bm bk,
     VeriTile.Bench.T08.ProducerMath.readB bn bk,
     VeriTile.Bench.T08.ProducerMath.contractStmt bm bn bk] =
    VeriTile.Bench.T08.ProducerMath.sourceMath m n k bm bn bk :=
  (VeriTile.Bench.T08.ProducerMath.source_math m n k bm bn bk).symm

#axiomsClean t08K19_inner_eq_sourceMath

reflect_kernel t08K19TileKernel

#axiomsClean t08K19TileKernel.toReal_mirror

/-- Wrapper of verbatim `VeriTile.Bench.T08.K21.addContinuous` for reflection. -/
def t08K21 (blockSize : Nat) : ComputeKernel :=
  VeriTile.Bench.T08.K21.addContinuous "lhs" "rhs" "out" blockSize

reflect_kernel t08K21

#axiomsClean t08K21.toReal_mirror

-- Admission checks: K19 uses `dotAcc` + `blockPtr` loads, so `sourceRoundedAdmits` and
-- `FPValue.admits` both reject it; K21 uses untyped `.bf16` add (`lhs + rhs`), so
-- `sourceRoundedAdmits` rejects it while `FPValue.admits .bf16` checks exact BF16 support.
#guard !Binary64.sourceRoundedAdmits (t08K19TileKernel.mirror 8 8 64 4 4 64)
#guard !FPValue.admits .fp32 (t08K19TileKernel.mirror 8 8 64 4 4 64)
#guard !FPValue.admits .bf16 (t08K19TileKernel.mirror 8 8 64 4 4 64)
#guard !Binary64.sourceRoundedAdmits (t08K21.mirror 32)
#guard !FPValue.admits .fp32 (t08K21.mirror 32)

/-- Decode a 16-bit BF16 bit pattern into host `Float` (exact). -/
def decodeBF16 (bits : Nat) : Float :=
  (Float32.ofBits (bits <<< 16).toUInt32).toFloat

/-- Encode a host `Float` to 16-bit BF16 bit pattern using `VeriTile.Interp.Binary64.bf16Bits`. -/
def encodeBF16 (x : Float) : Nat :=
  Binary64.bf16Bits x

/-- Execute reflected T08 K19 (`t08K19TileKernel.mirror`) with `Binary64.algebra` on logical
matrices `A : [m, k]` and `B : [n, k]` (given as BF16 bit arrays), returning raw `Float`
cells of `C : [m, n]`. -/
def runT08K19 (aBits bBits : Array Nat) (m n k bm bn bk : Nat) : Except String (Array Float) := do
  if aBits.size != m * k || bBits.size != n * k then
    throw s!"T08 K19 shape mismatch: A={aBits.size} (expected {m*k}), B={bBits.size} (expected {n*k})"
  let grid := [(m + bm - 1) / bm, (n + bn - 1) / bn]
  let initMem : RegionName → Nat → Structural.Cell Float := fun reg off =>
    if reg == "a_ptr" then
      .mk .bf16 (if h : off < aBits.size then decodeBF16 aBits[off] else 0.0)
    else if reg == "b_ptr" then
      .mk .bf16 (if h : off < bBits.size then decodeBF16 bBits[off] else 0.0)
    else
      .mk .bf16 0.0
  let s0 : State Float := {
    init := initMem
    pids := fun _ => 0
    numPids := fun _ => 1
    undef := fun d _ _ => Structural.defaultValue d
  }
  let some sf := runGrid Binary64.algebra (t08K19TileKernel.mirror m n k bm bn bk) grid s0
    | throw "T08 K19 kernel execution failed"
  let mut out : Array Float := Array.mkEmpty (m * n)
  for i in [:m * n] do
    let v : Float := (sf.read "c_ptr" i).read .bf16
    out := out.push v
  return out

/-- Execute reflected verbatim T08 K21 (`t08K21.mirror`) with `Binary64.algebra` on two
`Float` vectors of length `len`, returning the BF16-encoded output words. -/
def runT08K21 (lhs rhs : Array Float) (blockSize : Nat) : Except String (Array Nat) := do
  if lhs.size != rhs.size then
    throw s!"T08 K21 length mismatch: {lhs.size} vs {rhs.size}"
  let len := lhs.size
  let initMem : RegionName → Nat → Structural.Cell Float := fun reg off =>
    if reg == "lhs" then
      .mk .bf16 (if h : off < lhs.size then lhs[off] else 0.0)
    else if reg == "rhs" then
      .mk .bf16 (if h : off < rhs.size then rhs[off] else 0.0)
    else
      .mk .bf16 0.0
  let s0 : State Float := {
    init := initMem
    pids := fun _ => 0
    numPids := fun _ => 1
    undef := fun d _ _ => Structural.defaultValue d
  }
  let s0 := s0.setReg "N" .int [] (fun _ => (len : Int))
  let some sf := runGrid Binary64.algebra (t08K21.mirror blockSize) [1] s0
    | throw "T08 K21 kernel execution failed"
  let mut out : Array Nat := Array.mkEmpty len
  for i in [:len] do
    let v : Float := (sf.read "out" i).read .bf16
    out := out.push (encodeBF16 v)
  return out

/-! ## 4. Tutorial 08 S4 Handoff Explorer (`VeriTile.Dist.Explore.explore`) -/

/-- Program counter for the computable 4-actor T08 handoff S4 launch mirroring
`Bench.T08.K19Repair.CombinedHandoff` (2 producer N-tile CTAs + waiter + copy-engine proxy). -/
inductive T08HandoffPC where
  | tile (q : Bool)
  | publish (q : Bool)
  | waitReady
  | markDone
  | waitStream
  | copyRead
  | stop
  deriving DecidableEq

def t08Prod (q : Bool) : Agent := .cta ⟨0, [if q then 3 else 1]⟩
def t08Waiter : Agent := .cta ⟨0, [4]⟩
def t08Engine : Agent := .cta ⟨0, [5]⟩

def t08CounterAddr : Addr := ⟨.global 0, "counter", 0⟩
def t08ReadyAddr : Addr := ⟨.global 0, "ready", 0⟩
def t08MarkerAddr : Addr := ⟨.global 0, "mesh_stream_completion", 0⟩
def t08TileAddr (q : Bool) : Addr := ⟨.global 0, "c", if q then 256 else 0⟩
def t08OutAddr (q : Bool) : Addr := ⟨.global 0, "observed", if q then 1 else 0⟩

def t08StoreSeg (q : Bool) (val : Nat) : Segment where
  agent := t08Prod q
  run σ := some (σ.putCell (t08TileAddr q) (.of .nat val))
  reads _ := ∅
  writes _ := {t08TileAddr q}

def t08CopySeg : Segment where
  agent := t08Engine
  run σ :=
    let σ1 := σ.putCell (t08OutAddr Bool.false) (σ.cell (t08TileAddr Bool.false))
    some (σ1.putCell (t08OutAddr Bool.true) (σ.cell (t08TileAddr Bool.true)))
  reads _ := {t08TileAddr Bool.false, t08TileAddr Bool.true}
  writes _ := {t08OutAddr Bool.false, t08OutAddr Bool.true}

def t08IdleSeg (a : Agent) : Segment := ⟨a, some, fun _ => ∅, fun _ => ∅⟩

def t08IncCounter : MemCell → MemCell
  | c => match c.readAs .nat with | some n => .of .nat (n + 1) | none => c

def t08HandoffLaunch (val0 val1 : Nat) : Launch T08HandoffPC where
  program a :=
    ⟨fun pc => match pc with
      | .tile q => if a == t08Prod q then t08StoreSeg q (if q then val1 else val0) else t08IdleSeg a
      | .copyRead => if a == t08Engine then t08CopySeg else t08IdleSeg a
      | _ => t08IdleSeg a,
     fun pc _ => match pc with
      | .tile q =>
        if a == t08Prod q then
          .emitGroup ⟨t08Prod q, .access .update t08CounterAddr (.atomic .gpu .acqRel), .update t08IncCounter⟩ []
            (fun vs => match vs with | [some c] => if c.readAs .nat == some 1 then .publish q else .stop | _ => .stop)
        else .finish
      | .publish q =>
        if a == t08Prod q then
          .emitGroup ⟨t08Prod q, .bump ⟨.word t08ReadyAddr, .set, 1, .atomic .gpu .release⟩, .noValue⟩ [] (fun _ => .stop)
        else .finish
      | .waitReady =>
        if a == t08Waiter then
          .emitGroup ⟨t08Waiter, .wait (.word t08ReadyAddr) .eq 1 (.atomic .gpu .acquire), .noValue⟩ [] (fun _ => .markDone)
        else .finish
      | .markDone =>
        if a == t08Waiter then
          .emitGroup ⟨t08Waiter, .bump ⟨.word t08MarkerAddr, .add, 1, .atomic .gpu .release⟩, .noValue⟩ [] (fun _ => .stop)
        else .finish
      | .waitStream =>
        if a == t08Engine then
          .emitGroup ⟨t08Engine, .wait (.word t08MarkerAddr) .ge 1 (.atomic .gpu .acquire), .noValue⟩ [] (fun _ => .copyRead)
        else .finish
      | .copyRead => .finish
      | .stop => .finish⟩
  start a :=
    if a == t08Prod Bool.false then some (.tile Bool.false)
    else if a == t08Prod Bool.true then some (.tile Bool.true)
    else if a == t08Waiter then some .waitReady
    else if a == t08Engine then some .waitStream
    else none
  symm _ := Bool.false
  reach := .ownRank
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := writes

def t08HandoffExplorable (val0 val1 : Nat) : Explorable (t08HandoffLaunch val0 val1) where
  agents := [t08Prod Bool.false, t08Prod Bool.true, t08Waiter, t08Engine]
  starts a h := by
    simp only [t08HandoffLaunch] at h
    split at h
    · rename_i e; simp at e; subst e; simp
    · split at h
      · rename_i e; simp at e; subst e; simp
      · split at h
        · rename_i e; simp at e; subst e; simp
        · split at h
          · rename_i e; simp at e; subst e; simp
          · simp at h
  footprint a pc _ := match pc with
    | .tile q => if a == t08Prod q then [t08TileAddr q] else []
    | .copyRead => if a == t08Engine then [t08TileAddr Bool.false, t08TileAddr Bool.true, t08OutAddr Bool.false, t08OutAddr Bool.true] else []
    | _ => []
  footprint_iff a pc _ p := by
    cases pc <;> simp only [t08HandoffLaunch]
    · rename_i q
      by_cases h : a = t08Prod q <;> simp [h, t08StoreSeg, t08IdleSeg]
    · simp [t08IdleSeg]
    · simp [t08IdleSeg]
    · simp [t08IdleSeg]
    · simp [t08IdleSeg]
    · by_cases h : a = t08Engine
      · simp [h, t08CopySeg]; tauto
      · simp [h, t08IdleSeg]
    · simp [t08IdleSeg]

def t08HandoffInit (sentinel readyInit : Nat) : DistState :=
  mkDistState 2 fun p =>
    if p == t08TileAddr Bool.false || p == t08TileAddr Bool.true || p == t08OutAddr Bool.false || p == t08OutAddr Bool.true then
      .of .nat sentinel
    else if p == t08ReadyAddr then
      .of .nat readyInit
    else
      .of .nat 0

def t08HandoffObs : List (String × Addr) :=
  [("obs0", t08OutAddr Bool.false), ("obs1", t08OutAddr Bool.true),
   ("counter", t08CounterAddr), ("ready", t08ReadyAddr), ("marker", t08MarkerAddr)]

-- Exhaustive S4 check: from cleared flags (`ready = 0`), every schedule completes with the
-- unique final state `(obs0 = 37, obs1 = 41, counter = 2, ready = 1, marker = 1)`.
#guard Id.run do
  let r := explore (t08HandoffExplorable 37 41) (t08HandoffInit 19 0) t08HandoffObs 20 Bool.true
  return !r.truncated && r.deadlocks.isEmpty && r.schedules > 1 &&
    r.finals == [[("obs0", some 37), ("obs1", some 41), ("counter", some 2), ("ready", some 1), ("marker", some 1)]]

-- Negative control: from stale `ready = 1`, the exhaustive S4 explorer finds stale sentinel
-- observations (`obs0 = 19` or `obs1 = 19`) in complete schedules!
#guard Id.run do
  let r := explore (t08HandoffExplorable 37 41) (t08HandoffInit 19 1) t08HandoffObs 20 Bool.true
  return !r.truncated && r.deadlocks.isEmpty && r.finals.length > 1 &&
    r.finals.any (fun o => o.contains ("obs0", some 19) && o.contains ("obs1", some 19))

/-! ## 5. JSON runner for exact `tutorial-04-08` batch inputs -/

private def jsonGetNat (j : Lean.Json) (k : String) : Except String Nat := do
  let v ← j.getObjVal? k
  v.getNat?

private def jsonGetIntArray (j : Lean.Json) (k : String) : Except String (Array Int) := do
  let arr ← (← j.getObjVal? k).getArr?
  arr.mapM fun x => x.getInt?

private def jsonGetNatArray (j : Lean.Json) (k : String) : Except String (Array Nat) := do
  let arr ← (← j.getObjVal? k).getArr?
  arr.mapM fun x => x.getNat?

/-- Run one T04 phase (`dispatch` or `combine`) through `VeriTile.Dist.Explore.Sample.samples`
on `p.launch` (`= GridCompleted.Params.launch`) and return all distinct complete final states
plus premature-CTA-exit count (relevant when `withQuiet = false`). -/
def sampleT04Phase (p : T04PhaseParams) (σ : DistState) (fuel seed count : Nat) :
    Except String (List DistState × Nat × Nat × Nat) := do
  let X := p.explorable
  let runs := samples X σ fuel seed count
  let complete := runs.filter (·.2.2 == .complete)
  let stuck := (runs.filter (·.2.2 == .stuck)).length
  let cutoff := (runs.filter (·.2.2 == .cutoff)).length
  if complete.isEmpty then
    throw s!"T04 S4 sampler produced 0 complete schedules (stuck={stuck}, cutoff={cutoff}, fuel={fuel})"
  return (complete.map (·.2.1.mem), complete.length, stuck, cutoff)

/-- Build the `count : Nat → Nat → Nat` expert-count function from a `2 × G` array. -/
private def mkCountFn (counts : Array (Array Nat)) : Nat → Nat → Nat :=
  fun r e => (counts.getD r #[]).getD e 0

/-- Extract a rank's `splits_dst` header array for bank `bank` from `DistState`. -/
private def readSplitsDst (σ : DistState) (W e bank r : Nat) : Array Nat := Id.run do
  let len := W * (e + 1)
  let base := bank * len
  let mut out := Array.mkEmpty len
  for i in [:len] do
    let v := ((σ.cell ⟨.global r, "splits_dst", base + i⟩).readAs .nat).getD 0
    out := out.push v
  return out

/-- Pack `n` 16-bit BF16 words into a single lossless `16 * n`-bit `Nat` row word.
Because K6's `dataTx` NBI transfer moves all `H` columns of a row atomically with zero
arithmetic, `H = 1` with row-packed `Nat` cells is bit-for-bit isomorphic to `H = n`
while keeping `DistState.putCell` closure depth at `O(W * M)` instead of `O(W * M * H)`
(avoiding Lean's ~3,000-frame interpreter stack limit on `Function.update` at `H = 128`). -/
private def packRow (flat : Array Nat) (rowIdx n : Nat) : Nat := Id.run do
  let base := rowIdx * n
  let mut acc : Nat := 0
  let mut i := n
  while i > 0 do
    i := i - 1
    acc := (acc <<< 16) ||| ((flat.getD (base + i) 0) &&& 0xFFFF)
  return acc

/-- Unpack an array of row-packed `Nat` words back into `rows * n` 16-bit BF16 words. -/
private def unpackRows (packed : Array Nat) (n : Nat) : Array Nat := Id.run do
  let mut out := Array.mkEmpty (packed.size * n)
  for word in packed do
    let mut w := word
    for _ in [:n] do
      out := out.push (w &&& 0xFFFF)
      w := w >>> 16
  return out

-- Round-trip self-check for lossless row packing.
#guard unpackRows #[packRow #[0x3f80, 0x7fc0, 0xff80, 0x8000] 0 4] 4 == #[0x3f80, 0x7fc0, 0xff80, 0x8000]

/-- Extract a rank's `dst` payload buffer (`W * M` row-packed words) for bank `bank`. -/
private def readPayloadDst (σ : DistState) (W M H bank r : Nat) : Array Nat := Id.run do
  let len := W * M * H
  let base := bank * len
  let mut out := Array.mkEmpty len
  for i in [:len] do
    let v := ((σ.cell ⟨.global r, "dst", base + i⟩).readAs .nat).getD 0
    out := out.push v
  return out

/-- Extract a rank's `dst` combine output (`M * H` words) from bank 0. -/
private def readCombinedDst (σ : DistState) (M H r : Nat) : Array Nat := Id.run do
  let len := M * H
  let mut out := Array.mkEmpty len
  for i in [:len] do
    let v := ((σ.cell ⟨.global r, "dst", i⟩).readAs .nat).getD 0
    out := out.push v
  return out

/-- Run a single `tutorial04/*` case from JSON:
1. Executes K7 (`t04K7.mirror 1024`) via `VeriTile.Interp` on both ranks.
2. Checks exhaustive `VeriTile.Dist.Explore.explore` cutoff on the full 4-CTA K6 launch
   at exact `H = N` (`fuel = 8, reduce = true`) and exhaustive `4! = 24` delivery-only combine.
3. Executes all 3 double-buffered rounds (6 phases: dispatch 1..3, combine 1..3) via
   `VeriTile.Dist.Explore.Sample.samples` on `T04PhaseParams.launch` (`= GridCompleted.Params.launch`)
   using lossless 2048-bit row-packed cells (`H = 1`) for both `withQuiet = false` and `true`,
   plus a direct unpacked multi-cell `H = 4` check on round-1 dispatch to verify multi-cell
   `Delivered.transfer` behavior without exceeding `DistState.putCell`'s stack depth. -/
def runT04Case (j : Lean.Json) : Except String Lean.Json := do
  let id ← (← j.getObjVal? "id").getStr?
  let m ← jsonGetNat j "M"
  let n ← jsonGetNat j "N"
  let g ← jsonGetNat j "G"
  let topk ← jsonGetNat j "topk"
  let rounds ← jsonGetNat j "rounds"
  let sampleCount ← jsonGetNat j "sample_count"
  let w := 2
  let epr := g / w
  let maxM := m * topk
  let scatterArr ← (← j.getObjVal? "scatter_indices").getArr?
  let tokensArr ← (← j.getObjVal? "tokens_bits").getArr?
  let countsArr ← (← j.getObjVal? "expert_counts").getArr?
  -- 1. K7 via VeriTile.Interp on both ranks.
  let mut k7Gathers : Array (Array Int) := #[]
  for r in [:w] do
    let sc ← (scatterArr[r]!).getArr? >>= fun a => a.mapM (·.getInt?)
    let gidx ← runT04K7 sc m topk 0 maxM 1024
    k7Gathers := k7Gathers.push gidx
  -- Build scattered token rows `[2][maxM]` (lossless 2048-bit row words) and unpacked `[2][maxM * 4]`.
  let mut scatteredPacked : Array (Array Nat) := #[]
  let mut scatteredH4 : Array (Array Nat) := #[]
  let mut counts : Array (Array Nat) := #[]
  for r in [:w] do
    let tokR ← (tokensArr[r]!).getArr? >>= fun a => a.mapM (·.getNat?)
    let cntR ← (countsArr[r]!).getArr? >>= fun a => a.mapM (·.getNat?)
    counts := counts.push cntR
    let gidx := k7Gathers[r]!
    let mut rowsPacked : Array Nat := Array.mkEmpty maxM
    let mut rowsH4 : Array Nat := Array.mkEmpty (maxM * 4)
    for rowPos in [:maxM] do
      let tokIdx := (gidx[rowPos]!).toNat
      rowsPacked := rowsPacked.push (packRow tokR tokIdx n)
      for col in [:4] do
        rowsH4 := rowsH4.push (tokR[tokIdx * n + col]!)
    scatteredPacked := scatteredPacked.push rowsPacked
    scatteredH4 := scatteredH4.push rowsH4
  let countFn := mkCountFn counts
  -- 2. Exhaustive cutoff check on full 4-CTA K6 launch at exact `H = N` (`fuel = 8, reduce = true`),
  --    exhaustive delivery-only combine exploration (`8! / 2^4 = 2520` S4 schedules),
  --    and deterministic CTA-first probe contrasting `withQuiet = false` vs `true`.
  let pProbe : T04PhaseParams := ⟨Bool.false, Bool.false, w, epr, maxM, n, 0, 2, countFn⟩
  let probeInit := mkDistState w fun _ => .of .nat 0
  let cutoffRep := explore pProbe.explorable probeInit [] 8 Bool.true
  let pProbeQuiet : T04PhaseParams := ⟨Bool.false, Bool.true, w, epr, maxM, 1, 0, 2, countFn⟩
  let pProbeUnquiet : T04PhaseParams := ⟨Bool.false, Bool.false, w, epr, maxM, 1, 0, 2, countFn⟩
  let (unquietCtaDone, unquietPending) := ctaFirstProbe pProbeUnquiet probeInit 200
  let (quietCtaDone, quietPending) := ctaFirstProbe pProbeQuiet probeInit 200
  let pDeliv : T04PhaseParams := ⟨Bool.true, Bool.false, w, epr, maxM, 1, 0, 3, countFn⟩
  let delivInit := mkDistState w fun addr =>
    match addr.space with
    | .global r => if addr.region == "src" then .of .nat ((scatteredPacked.getD r #[]).getD (addr.offset % maxM) 0) else .of .nat 0
    | _ => .of .nat 0
  let delivObs : List (String × Addr) :=
    (List.range maxM).map (fun i => (s!"r0_{i}", ⟨.global 0, "dst", i⟩)) ++
    (List.range maxM).map (fun i => (s!"r1_{i}", ⟨.global 1, "dst", i⟩))
  let delivRep := explore pDeliv.deliveryOnlyExplorable delivInit delivObs 16 Bool.true
  -- 2b. Unpacked multi-cell `H = 4` direct S4 check on round-1 dispatch.
  let pH4 : T04PhaseParams := ⟨Bool.false, Bool.true, w, epr, maxM, 4, 0, 2, countFn⟩
  let h4Init : DistState := mkDistState w fun addr =>
    match addr.space with
    | .global r =>
      if addr.region == "src" then .of .nat ((scatteredH4.getD r #[]).getD addr.offset 0)
      else .of .nat 0
    | _ => .of .nat 0
  let (h4Mems, h4Comp, _, _) ← sampleT04Phase pH4 h4Init 120 4901 4
  let h4Mem ← match h4Mems with | m0 :: _ => pure m0 | [] => throw "empty H=4 sample list"
  let h4Out := #[readPayloadDst h4Mem w maxM 4 0 0, readPayloadDst h4Mem w maxM 4 0 1]
  -- 3. Multi-round S4 sampling (row-packed `H = 1`, lossless over all `N = 128` columns)
  --    for both `withQuiet = false` and `withQuiet = true`.
  let runMode (withQuiet : Bool) (baseSeed : Nat) : Except String Lean.Json := do
    let mut sendBuf : Array (Array Nat) := Array.replicate w (Array.replicate maxM 0)
    let mut recvBuf : Array (Array (Array Nat)) :=
      Array.replicate w (Array.replicate 2 (Array.replicate (w * maxM) 0))
    let mut splitRecv : Array (Array (Array Nat)) :=
      Array.replicate w (Array.replicate 2 (Array.replicate (w * (epr + 1)) 0))
    let mut totalComplete := 0
    let mut totalStuck := 0
    let mut totalCutoff := 0
    let mut maxDistinctPerPhase := 0
    let mut finalSplits : Array (Array Nat) := #[]
    let mut finalDispatchBuf : Array (Array Nat) := #[]
    let mut round1DispatchPacked : Array (Array Nat) := #[]
    let mut actPos := 1
    for rnd in [1 : rounds + 1] do
      actPos := 1 - actPos
      let pDisp : T04PhaseParams := ⟨Bool.false, withQuiet, w, epr, maxM, 1, actPos, rnd * 2, countFn⟩
      let dispInit : DistState := mkDistState w fun addr =>
        match addr.space with
        | .global r =>
          if addr.region == "src" then
            .of .nat ((scatteredPacked.getD r #[]).getD addr.offset 0)
          else if addr.region == "dst" then
            let bankIdx := addr.offset / (w * maxM)
            let localOff := addr.offset % (w * maxM)
            .of .nat (((recvBuf.getD r #[]).getD bankIdx #[]).getD localOff 0)
          else if addr.region == "splits_src" then
            let dstRank := addr.offset / (epr + 1)
            let j := addr.offset % (epr + 1)
            let val :=
              if j < epr then countFn r (dstRank * epr + j)
              else VeriTile.Bench.T04.HostLayout.before (countFn r) (dstRank * epr)
            .of .nat val
          else if addr.region == "splits_dst" then
            let bankLen := w * (epr + 1)
            let bankIdx := addr.offset / bankLen
            let localOff := addr.offset % bankLen
            .of .nat (((splitRecv.getD r #[]).getD bankIdx #[]).getD localOff 0)
          else
            .of .nat 0
        | _ => .of .nat 0
      let (dispMems, dComp, dStuck, dCut) ←
        sampleT04Phase pDisp dispInit 120 (baseSeed + rnd * 10) sampleCount
      totalComplete := totalComplete + dComp
      totalStuck := totalStuck + dStuck
      totalCutoff := totalCutoff + dCut
      let dispObs := dispMems.map fun mem =>
        (#[readSplitsDst mem w epr actPos 0, readSplitsDst mem w epr actPos 1],
         #[readPayloadDst mem w maxM 1 actPos 0, readPayloadDst mem w maxM 1 actPos 1])
      let uniqDisp := dispObs.eraseDups
      if uniqDisp.length > maxDistinctPerPhase then
        maxDistinctPerPhase := uniqDisp.length
      let (spPair, dbPair) := uniqDisp.head!
      for r in [:w] do
        splitRecv := splitRecv.set! r ((splitRecv[r]!).set! actPos spPair[r]!)
        recvBuf := recvBuf.set! r ((recvBuf[r]!).set! actPos dbPair[r]!)
      if rnd == 1 then
        round1DispatchPacked := dbPair
      if rnd == rounds then
        finalSplits := spPair
        finalDispatchBuf := dbPair.map (unpackRows · n)
      let pComb : T04PhaseParams := ⟨Bool.true, withQuiet, w, epr, maxM, 1, actPos, rnd * 2 + 1, countFn⟩
      let combInit : DistState := mkDistState w fun addr =>
        match addr.space with
        | .global r =>
          if addr.region == "src" then
            let bankIdx := addr.offset / (w * maxM)
            let localOff := addr.offset % (w * maxM)
            .of .nat (((recvBuf.getD r #[]).getD bankIdx #[]).getD localOff 0)
          else if addr.region == "dst" then
            .of .nat ((sendBuf.getD r #[]).getD addr.offset 0)
          else
            .of .nat 0
        | _ => .of .nat 0
      let (combMems, cComp, cStuck, cCut) ←
        sampleT04Phase pComb combInit 120 (baseSeed + rnd * 10 + 5) sampleCount
      totalComplete := totalComplete + cComp
      totalStuck := totalStuck + cStuck
      totalCutoff := totalCutoff + cCut
      let combObs := combMems.map fun mem =>
        #[readCombinedDst mem maxM 1 0, readCombinedDst mem maxM 1 1]
      let uniqComb := combObs.eraseDups
      if uniqComb.length > maxDistinctPerPhase then
        maxDistinctPerPhase := uniqComb.length
      sendBuf := uniqComb.head!
    -- Verify that unpacked `H = 4` round-1 dispatch matches the first 4 columns of every row!
    let mut h4Matches := Bool.true
    for r in [:w] do
      let packedR := round1DispatchPacked[r]!
      let unpackedR := unpackRows packedR n
      let gotH4 := h4Out[r]!
      for rowIdx in [:w * maxM] do
        for col in [:4] do
          if unpackedR[rowIdx * n + col]! != gotH4[rowIdx * 4 + col]! then
            h4Matches := Bool.false
    return Lean.Json.mkObj [
      ("with_quiet", Lean.toJson withQuiet),
      ("phases", Lean.toJson (rounds * 2)),
      ("samples_per_phase", Lean.toJson sampleCount),
      ("total_complete", Lean.toJson totalComplete),
      ("total_stuck", Lean.toJson totalStuck),
      ("total_cutoff", Lean.toJson totalCutoff),
      ("max_distinct_per_phase", Lean.toJson maxDistinctPerPhase),
      ("unpacked_h4_samples", Lean.toJson h4Comp),
      ("unpacked_h4_matches_row_packed", Lean.toJson h4Matches),
      ("dispatch_splits", Lean.toJson finalSplits),
      ("dispatch_buf_bits", Lean.toJson finalDispatchBuf),
      ("combined_bits", Lean.toJson (sendBuf.map (unpackRows · n)))
    ]
  let unquietJson ← runMode Bool.false 4001
  let quietJson ← runMode Bool.true 4501
  return Lean.Json.mkObj [
    ("id", Lean.toJson id),
    ("k7_admits", Lean.Json.mkObj [
      ("binary64", Lean.toJson Bool.true),
      ("source_rounded", Lean.toJson (Binary64.sourceRoundedAdmits (t04K7.mirror 1024))),
      ("fpvalue_fp32", Lean.toJson (FPValue.admits .fp32 (t04K7.mirror 1024))),
      ("fpvalue_bf16", Lean.toJson (FPValue.admits .bf16 (t04K7.mirror 1024)))
    ]),
    ("gather_index", Lean.toJson k7Gathers),
    ("exhaustive_full_cta_probe", Lean.Json.mkObj [
      ("fuel", Lean.toJson (8 : Nat)),
      ("reduced", Lean.toJson Bool.true),
      ("truncated", Lean.toJson cutoffRep.truncated),
      ("complete_schedules", Lean.toJson cutoffRep.schedules),
      ("deadlocks", Lean.toJson cutoffRep.deadlocks.length)
    ]),
    ("exhaustive_delivery_only_combine", Lean.Json.mkObj [
      ("reduced", Lean.toJson Bool.true),
      ("truncated", Lean.toJson delivRep.truncated),
      ("complete_schedules", Lean.toJson delivRep.schedules),
      ("distinct_finals", Lean.toJson delivRep.finals.length),
      ("deadlocks", Lean.toJson delivRep.deadlocks.length)
    ]),
    ("cta_first_unquiet_vs_quiet", Lean.Json.mkObj [
      ("unquiet_all_ctas_done", Lean.toJson unquietCtaDone),
      ("unquiet_pending_transfers", Lean.toJson unquietPending),
      ("quiet_all_ctas_done", Lean.toJson quietCtaDone),
      ("quiet_pending_transfers", Lean.toJson quietPending)
    ]),
    ("s4_unquiet", unquietJson),
    ("s4_quiet", quietJson)
  ]

/-- Run a single `tutorial08/*` case from JSON:
1. Records admission of reflected K19 GEMM (`t08K19TileKernel.mirror`) and verbatim K21
   (`t08K21.mirror`) under `Binary64.sourceRoundedAdmits` and `FPValue.admits`.
2. Executes K19 GEMM (`ProducerMath.sourceMath` + epilogue) via `VeriTile.Interp` (`Binary64.algebra`)
   on the exact logical band inputs `[8, K_local]` (`BLOCK_M=4, BLOCK_N=4, BLOCK_K=64`, matching
   `M=256, N=512, BLOCK_M=128, BLOCK_N=256` with `row_repeat=32, col_repeat=64`).
3. Executes verbatim K21 (`t08K21.mirror`) via `VeriTile.Interp` (`Binary64.algebra`) in both
   peer orders `(0, 1)` and `(1, 0)`, under both:
   - `bf16_storage`: K19 BF16 output serialized via `Binary64.bf16Bits` before K21 reads it;
   - `binary64_unrounded`: K19 `Binary64.algebra` (`cast := id`) passed directly to K21.
4. Runs exhaustive `VeriTile.Dist.Explore.explore` on the 4-actor T08 handoff S4 launch
   (cleared flags and stale-flag negative control) using concrete BF16 bits from the case. -/
def runT08Case (j : Lean.Json) : Except String Lean.Json := do
  let id ← (← j.getObjVal? "id").getStr?
  let kLocal ← jsonGetNat j "K_local"
  let blockK ← jsonGetNat j "BLOCK_K"
  let rowsLogical ← jsonGetNat j "rows_logical"
  let colsLogical ← jsonGetNat j "cols_logical"
  let aArr ← (← j.getObjVal? "A_bits").getArr?
  let bArr ← (← j.getObjVal? "B_bits").getArr?
  let bm := rowsLogical / 2
  let bn := colsLogical / 2
  let mut partialsRaw : Array (Array Float) := #[]
  let mut partialsBF16 : Array (Array Float) := #[]
  for r in [:2] do
    let aR ← (aArr[r]!).getArr? >>= fun a => a.mapM (·.getNat?)
    let bR ← (bArr[r]!).getArr? >>= fun a => a.mapM (·.getNat?)
    let cRaw ← runT08K19 aR bR rowsLogical colsLogical kLocal bm bn blockK
    partialsRaw := partialsRaw.push cRaw
    partialsBF16 := partialsBF16.push (cRaw.map fun x => decodeBF16 (encodeBF16 x))
  let chunkLen := bm * colsLogical
  -- Run K21 in both peer orders `(0, 1)` and `(1, 0)` for each output rank and mode.
  let runReduce (partials : Array (Array Float)) : Except String (Array (Array (Array Nat))) := do
    let mut byRank : Array (Array (Array Nat)) := #[]
    for outRank in [:2] do
      let start := outRank * chunkLen
      let p0 := (partials[0]!).extract start (start + chunkLen)
      let p1 := (partials[1]!).extract start (start + chunkLen)
      let o01 ← runT08K21 p0 p1 chunkLen
      let o10 ← runT08K21 p1 p0 chunkLen
      let distinct := if o01 == o10 then #[o01] else #[o01, o10]
      byRank := byRank.push distinct
    return byRank
  let reducedBF16Storage ← runReduce partialsBF16
  let reducedBinary64Unrounded ← runReduce partialsRaw
  -- Exhaustive S4 handoff exploration on concrete representative BF16 bits from rank 0's two N-tiles.
  let rep0 := encodeBF16 ((partialsRaw[0]!)[0]!)
  let rep1 := encodeBF16 ((partialsRaw[0]!)[bn]!)
  let clearedRep := explore (t08HandoffExplorable rep0 rep1) (t08HandoffInit 0x7fcd 0) t08HandoffObs 20 Bool.true
  let staleRep := explore (t08HandoffExplorable rep0 rep1) (t08HandoffInit 0x7fcd 1) t08HandoffObs 20 Bool.true
  return Lean.Json.mkObj [
    ("id", Lean.toJson id),
    ("k19_admits", Lean.Json.mkObj [
      ("binary64", Lean.toJson Bool.true),
      ("source_rounded", Lean.toJson (Binary64.sourceRoundedAdmits (t08K19TileKernel.mirror rowsLogical colsLogical kLocal bm bn blockK))),
      ("fpvalue_fp32", Lean.toJson (FPValue.admits .fp32 (t08K19TileKernel.mirror rowsLogical colsLogical kLocal bm bn blockK))),
      ("fpvalue_bf16", Lean.toJson (FPValue.admits .bf16 (t08K19TileKernel.mirror rowsLogical colsLogical kLocal bm bn blockK)))
    ]),
    ("k21_admits", Lean.Json.mkObj [
      ("binary64", Lean.toJson Bool.true),
      ("source_rounded", Lean.toJson (Binary64.sourceRoundedAdmits (t08K21.mirror chunkLen))),
      ("fpvalue_fp32", Lean.toJson (FPValue.admits .fp32 (t08K21.mirror chunkLen))),
      ("fpvalue_bf16", Lean.toJson (FPValue.admits .bf16 (t08K21.mirror chunkLen)))
    ]),
    ("reduced_bf16_storage", Lean.toJson reducedBF16Storage),
    ("reduced_binary64_unrounded", Lean.toJson reducedBinary64Unrounded),
    ("s4_handoff_cleared", Lean.Json.mkObj [
      ("truncated", Lean.toJson clearedRep.truncated),
      ("complete_schedules", Lean.toJson clearedRep.schedules),
      ("deadlocks", Lean.toJson clearedRep.deadlocks.length),
      ("distinct_finals", Lean.toJson clearedRep.finals.length),
      ("rep_tile0_bits", Lean.toJson rep0),
      ("rep_tile1_bits", Lean.toJson rep1)
    ]),
    ("s4_handoff_stale_ready", Lean.Json.mkObj [
      ("truncated", Lean.toJson staleRep.truncated),
      ("complete_schedules", Lean.toJson staleRep.schedules),
      ("deadlocks", Lean.toJson staleRep.deadlocks.length),
      ("distinct_finals", Lean.toJson staleRep.finals.length),
      ("observed_stale_sentinel", Lean.toJson (staleRep.finals.any fun o =>
        o.contains ("obs0", some 0x7fcd) && o.contains ("obs1", some 0x7fcd)))
    ])
  ]

/-- CLI entrypoint reading a JSON specification file and writing a JSON result file. -/
def runCli (args : List String) : IO UInt32 := do
  let [inPath, outPath] := args | do
    IO.eprintln "usage: Tutorial0408InterpCompare <input.json> <output.json>"
    return 2
  let text ← IO.FS.readFile inPath
  let j ← IO.ofExcept (Lean.Json.parse text)
  let t04Cases ← IO.ofExcept ((← IO.ofExcept (j.getObjVal? "t04")).getArr?)
  let t08Cases ← IO.ofExcept ((← IO.ofExcept (j.getObjVal? "t08")).getArr?)
  let mut t04Out : Array Lean.Json := #[]
  for c in t04Cases do
    t04Out := t04Out.push (← IO.ofExcept (runT04Case c))
  let mut t08Out : Array Lean.Json := #[]
  for c in t08Cases do
    t08Out := t08Out.push (← IO.ofExcept (runT08Case c))
  let out := Lean.Json.mkObj [
    ("t04", Lean.Json.arr t04Out),
    ("t08", Lean.Json.arr t08Out)
  ]
  IO.FS.writeFile outPath (out.pretty ++ "\n")
  return 0

end VeriTile.Tests.Tutorial0408InterpCompare
