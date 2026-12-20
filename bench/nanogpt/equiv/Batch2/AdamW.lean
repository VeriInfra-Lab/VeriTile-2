import bench.nanogpt.equiv.Batch2.Common
import bench.nanogpt.adamw.triton.RealCorrect
import bench.nanogpt.adamw.tilelang.Correct

/-!
# Batch 2 Family 3: nanoGPT AdamW Cross-Frontend Equivalence (Triton ≡ TileLang, #223)

Proves V2.1 frozen `CrossFrontendEquiv` between:
- **Triton (`bench/nanogpt/adamw/triton/`):** `VeriTile.NanoGPT.AdamW.launchKernel o step rank`,
  projected through the public `VeriTile.Equiv.CrossFrontend.tritonProjection` (`ComputeKernel.toAlgorithm?`),
  reusing `launch_correct`, `launch_frame`, and `tensor_launch`.
- **TileLang (`bench/nanogpt/adamw/tilelang/`):** quoted `adamwKernel` / `adamwBound n`,
  executed directly through `Program.evalFloatThread .triv` on the quoted `Program` AST
  (zero tag dispatch in `tilelangAdamWFrontend.run`) and projected through an AST-driven
  `tilelangAdamWProjection` with universal `Projection.adequate` proved against `adamw_eval`.

Also proves:
- Whole-tensor multi-CTA equivalence (`adamw_tensor_grid_equiv`) linking Triton's
  `tensor_launch` (`GridLaunchedOrdinary`) to TileLang's `adamw_grid_schedule`
  (`runAdamWSchedule` over arbitrary `Nodup` covering schedules).
- Universal (`∀ P₂`) cross-frontend refutation (`adamw_coupledL2_not_crossFrontend`) on the
  landed coupled-L2 negative control `coupledL2Bound 4` executing through `Program.evalFloatThread`,
  paired with a passing positive witness (`adamw_negInit_positive`) on the exact same `adamwNegInit`.

Model boundary: exact real arithmetic (`RoundingModel.triv`), no IEEE-754 rounding claim
(see `#1677`–`#1691`), no GPU execution. Zero `open private`, zero `native_decide`, zero `sorry`.
-/

namespace VeriTile.Bench.NanoGPT.Equiv.Batch2.AdamW

open VeriTile.Triton VeriTile.Dist VeriTile.Equiv VeriTile.Equiv.CrossFrontend
open VeriTile.TileLang
open VeriTile.NanoGPT.AdamW
open VeriTile.Bench.NanoGPT.AdamW.TileLang

noncomputable section

set_option maxRecDepth 16384
set_option maxHeartbeats 4000000

/-! ## Section 1: Triton `launchKernel` exact `execR` & public `tritonProjection` -/

/-- Exact canonical 3-cell update produced by one AdamW CTA at `i = s.pids 0`. -/
def adamwBlockResult (o : Options) (step rank : Nat) (s : BlockState) : BlockState :=
  let i := s.pids 0
  let c := update o step rank (readCell s i) (s.readMem "gradient" i)
  ((s.writeMem "theta" i c.parameter).writeMem "first" i c.first).writeMem "second" i c.second

/-- `launchKernel o step rank` projects cleanly through `ComputeKernel.toAlgorithm?`. -/
theorem launchKernel_projects (o : Options) (step rank : Nat) :
    (launchKernel o step rank).toAlgorithm? = .ok (launchKernel o step rank).toAlgKernel := by
  with_unfolding_all rfl

/-- `tritonProjection.lower` on `launchKernel o step rank`. -/
theorem tritonProjection_launchKernel (o : Options) (step rank : Nat) :
    tritonProjection.lower (launchKernel o step rank) =
      some (launchKernel o step rank).toAlgKernel := by
  change (launchKernel o step rank).toAlgorithm?.toOption = _
  rw [launchKernel_projects]
  rfl

attribute [local simp] ComputeExpr.toAlgorithm? ComputeOp.toAlgorithm? ComputeDType.eraseDType

/-- `launchKernel` has `.real`-only ops and stores, so `execR R` agrees with `exec`
for every `RoundingModel R` and writes `adamwBlockResult o step rank s` to memory. -/
theorem launchKernel_execR_mem (R : RoundingModel) (o : Options) (step rank : Nat)
    (s : BlockState) :
    ∃ f, execR R (launchKernel o step rank).toAlgKernel s = some f ∧
      f.mem = (adamwBlockResult o step rank s).mem := by
  have h10 : (1.0 : ℝ) = 1 := by norm_num
  simp [-Tile.scalar_eta, execR, launchKernel, VeriTile.NanoGPT.AdamW.adamwKernel,
    stepStmtsR, stepStmtR, evalOpR,
    Tile.bop, Tile.uop, NumericDType.add, NumericDType.mul, NumericDType.sub,
    NumericDType.div, WithBot.realDiv, WithBot.realSqrt,
    TileShape.allIndices, h10]
  refine ⟨_, rfl, ?_⟩
  funext r off
  simp only [adamwBlockResult, BlockState.writeMem, readCell, BlockState.readMem, update,
    groupDecay, pow_two]
  have hring : ∀ (p lr dec : ℝ), p * (1 - lr * dec) = p - lr * dec * p := fun _ _ _ => by ring
  rw [hring]
  rfl

/-- On `RoundingModel.triv`, `launchKernel_execR_mem` also matches `launch_correct` and
`launch_frame` from `bench/nanogpt/adamw/triton/RealCorrect.lean`. -/
theorem launchKernel_triv_matches_landed (o : Options) (step rank : Nat) (s : BlockState) :
    ∃ f, exec (launchKernel o step rank) s = some f ∧
      f.mem = (adamwBlockResult o step rank s).mem ∧
      readCell f (s.pids 0) = update o step rank (readCell s (s.pids 0)) (s.readMem "gradient" (s.pids 0)) := by
  obtain ⟨f, hfR, hmem⟩ := launchKernel_execR_mem .triv o step rank s
  have hf : exec (launchKernel o step rank) s = some f := by
    rw [← execR_triv]; exact hfR
  have hcorr := launch_correct o step rank s
  rw [hf, Option.map_some, Option.some.injEq] at hcorr
  exact ⟨f, hf, hmem, hcorr⟩

/-! ## Section 2: AST-Driven TileLang AdamW Frontend & `Projection` -/

private theorem name_ne_P_in_G : (`P_in).toString ≠ (`G).toString := DSL.atomicName_toString_ne
private theorem name_ne_P_in_M : (`P_in).toString ≠ (`M).toString := DSL.atomicName_toString_ne
private theorem name_ne_P_in_V : (`P_in).toString ≠ (`V).toString := DSL.atomicName_toString_ne
private theorem name_ne_P_in_Cfg : (`P_in).toString ≠ (`Cfg).toString := DSL.atomicName_toString_ne
private theorem name_ne_G_M : (`G).toString ≠ (`M).toString := DSL.atomicName_toString_ne
private theorem name_ne_G_V : (`G).toString ≠ (`V).toString := DSL.atomicName_toString_ne
private theorem name_ne_G_Cfg : (`G).toString ≠ (`Cfg).toString := DSL.atomicName_toString_ne
private theorem name_ne_M_V : (`M).toString ≠ (`V).toString := DSL.atomicName_toString_ne
private theorem name_ne_M_Cfg : (`M).toString ≠ (`Cfg).toString := DSL.atomicName_toString_ne
private theorem name_ne_V_Cfg : (`V).toString ≠ (`Cfg).toString := DSL.atomicName_toString_ne

/-- Bench-local canonical serialization from Triton `BlockState` into TileLang `DistState`:
binds `P_in[off] ← theta[off]`, `G[off] ← gradient[off]`, `M[off] ← first[off]`,
`V[off] ← second[off]`, and `Cfg[0..6] ← [lr, decay, beta1, beta2, corr1, corr2, eps]`
as exact `.fp32` cells on rank 0. -/
def adamwBlockToDist (o : Options) (step rank : Nat) (s : BlockState) : DistState :=
  { DistState.single s with
    cell := fun a =>
      if a.space = .global 0 then
        if a.region = ⟨(`P_in).toString⟩ then .of .fp32 (some (s.readMem "theta" a.offset))
        else if a.region = ⟨(`G).toString⟩ then .of .fp32 (some (s.readMem "gradient" a.offset))
        else if a.region = ⟨(`M).toString⟩ then .of .fp32 (some (s.readMem "first" a.offset))
        else if a.region = ⟨(`V).toString⟩ then .of .fp32 (some (s.readMem "second" a.offset))
        else if a.region = ⟨(`Cfg).toString⟩ then
          match a.offset with
          | 0 => .of .fp32 (some o.lr)
          | 1 => .of .fp32 (some (groupDecay o rank))
          | 2 => .of .fp32 (some o.beta1)
          | 3 => .of .fp32 (some o.beta2)
          | 4 => .of .fp32 (some (1 - o.beta1 ^ step))
          | 5 => .of .fp32 (some (1 - o.beta2 ^ step))
          | 6 => .of .fp32 (some o.eps)
          | _ => .of .fp32 (some 0)
        else s.mem a.region a.offset
      else .of .fp32 (some 0) }

private theorem adamwBlockToDist_numRanks (o : Options) (step rank : Nat) (s : BlockState) :
    0 < (adamwBlockToDist o step rank s).numRanks := by
  simp [adamwBlockToDist, DistState.single]

private theorem adamwBlockToDist_P_in (o : Options) (step rank : Nat) (s : BlockState) (off : Nat) :
    (adamwBlockToDist o step rank s).cell (addr `P_in off) = .of .fp32 (some (s.readMem "theta" off)) := by
  simp [adamwBlockToDist, addr]

private theorem adamwBlockToDist_G (o : Options) (step rank : Nat) (s : BlockState) (off : Nat) :
    (adamwBlockToDist o step rank s).cell (addr `G off) = .of .fp32 (some (s.readMem "gradient" off)) := by
  have h1 : (⟨(`G).toString⟩ : RegionName) ≠ ⟨(`P_in).toString⟩ := fun h =>
    name_ne_P_in_G (congrArg (fun r => r.name) h).symm
  simp [adamwBlockToDist, addr, h1]

private theorem adamwBlockToDist_M (o : Options) (step rank : Nat) (s : BlockState) (off : Nat) :
    (adamwBlockToDist o step rank s).cell (addr `M off) = .of .fp32 (some (s.readMem "first" off)) := by
  have h1 : (⟨(`M).toString⟩ : RegionName) ≠ ⟨(`P_in).toString⟩ := fun h =>
    name_ne_P_in_M (congrArg (fun r => r.name) h).symm
  have h2 : (⟨(`M).toString⟩ : RegionName) ≠ ⟨(`G).toString⟩ := fun h =>
    name_ne_G_M (congrArg (fun r => r.name) h).symm
  simp [adamwBlockToDist, addr, h1, h2]

private theorem adamwBlockToDist_V (o : Options) (step rank : Nat) (s : BlockState) (off : Nat) :
    (adamwBlockToDist o step rank s).cell (addr `V off) = .of .fp32 (some (s.readMem "second" off)) := by
  have h1 : (⟨(`V).toString⟩ : RegionName) ≠ ⟨(`P_in).toString⟩ := fun h =>
    name_ne_P_in_V (congrArg (fun r => r.name) h).symm
  have h2 : (⟨(`V).toString⟩ : RegionName) ≠ ⟨(`G).toString⟩ := fun h =>
    name_ne_G_V (congrArg (fun r => r.name) h).symm
  have h3 : (⟨(`V).toString⟩ : RegionName) ≠ ⟨(`M).toString⟩ := fun h =>
    name_ne_M_V (congrArg (fun r => r.name) h).symm
  simp [adamwBlockToDist, addr, h1, h2, h3]

private theorem adamwBlockToDist_Cfg (o : Options) (step rank : Nat) (s : BlockState) :
    CfgMatches (adamwBlockToDist o step rank s) o step rank := by
  have h1 : (⟨(`Cfg).toString⟩ : RegionName) ≠ ⟨(`P_in).toString⟩ := fun h =>
    name_ne_P_in_Cfg (congrArg (fun r => r.name) h).symm
  have h2 : (⟨(`Cfg).toString⟩ : RegionName) ≠ ⟨(`G).toString⟩ := fun h =>
    name_ne_G_Cfg (congrArg (fun r => r.name) h).symm
  have h3 : (⟨(`Cfg).toString⟩ : RegionName) ≠ ⟨(`M).toString⟩ := fun h =>
    name_ne_M_Cfg (congrArg (fun r => r.name) h).symm
  have h4 : (⟨(`Cfg).toString⟩ : RegionName) ≠ ⟨(`V).toString⟩ := fun h =>
    name_ne_V_Cfg (congrArg (fun r => r.name) h).symm
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
    simp [adamwBlockToDist, addr, h1, h2, h3, h4]

/-- Bench-local canonical readback from TileLang `DistState` back into `BlockState` at CTA `pid`:
copies `P[pid] → theta[pid]`, `M[pid] → first[pid]`, `V[pid] → second[pid]` as exact `MemCell.real`
and preserves every other cell of `s`. -/
def adamwDistToBlock (s : BlockState) (pid : Nat) (σ : DistState) : BlockState :=
  let pVal := (TileLang.Ops.readFloat .fp32 (σ.cell (addr `P pid))).unbotD 0
  let mVal := (TileLang.Ops.readFloat .fp32 (σ.cell (addr `M pid))).unbotD 0
  let vVal := (TileLang.Ops.readFloat .fp32 (σ.cell (addr `V pid))).unbotD 0
  ((s.writeMem "theta" pid pVal).writeMem "first" pid mVal).writeMem "second" pid vVal

/-- AST-driven TileLang AdamW `FrontendSemantics` over arbitrary `TileLang.Program` (ZERO tag dispatch!):
extracts the 1D grid extent from `p.kernelContext`, enforces `s.pids 0 < extent ∧ extent ≤ 2^31`,
and executes `p.evalFloatThread .triv ⟨0, [s.pids 0]⟩ 0` directly on `p`. -/
def tilelangAdamWFrontend (o : Options) (step rank : Nat) : FrontendSemantics TileLang.Program where
  inputs _ := ["theta", "gradient", "first", "second"]
  outputs _ := ["theta", "first", "second"]
  run p _ s :=
    match p.kernelContext with
    | .ok ctx =>
      match ctx.grid with
      | [.integer extent] =>
        if s.pids 0 < extent ∧ extent ≤ 2 ^ 31 then
          match p.evalFloatThread .triv ⟨0, [s.pids 0]⟩ 0 (adamwBlockToDist o step rank s) with
          | .ok σ' => some (adamwDistToBlock s (s.pids 0) σ')
          | .error _ => none
        else none
      | _ => none
    | .error _ => none

/-- Exhaustive AST parser for specialized `adamwBound n` programs (`n ≤ 2^31`):
extracts `n` directly from the `.annotate` / `.kernel` AST nodes and verifies every field
of the `Program` matches `adamwBound n`. Any mutation to a store, expression, or header in
`adamwKernel` causes `parseAdamWBound` to return `none`. -/
def parseAdamWBound (p : TileLang.Program) : Option Nat :=
  match p.definition with
  | .direct proc =>
    match proc.body with
    | .annotate `P_in (.list [.integer n]) (.ident `T.float32) :: _ =>
      open Classical in
      if n ≤ 2 ^ 31 ∧ p = adamwBound n then some n else none
    | _ => none
  | _ => none

theorem parseAdamWBound_adamwBound {n : Nat} (hn : n ≤ 2 ^ 31) :
    parseAdamWBound (adamwBound n) = some n := by
  simp [parseAdamWBound, adamwBound]
  exact hn

theorem parseAdamWBound_eq_some_iff (p : TileLang.Program) (n : Nat) :
    parseAdamWBound p = some n ↔ n ≤ 2 ^ 31 ∧ p = adamwBound n := by
  constructor
  · intro h
    unfold parseAdamWBound at h
    cases hd : p.definition with
    | factory _ _ _ _ => simp [hd] at h
    | direct proc =>
      simp only [hd] at h
      cases hb : proc.body with
      | nil => simp [hb] at h
      | cons st rest =>
        simp only [hb] at h
        cases st with
        | annotate nm sh dt =>
          cases nm with
          | str pre s =>
            by_cases hs : pre = .anonymous ∧ s = "P_in"
            · rcases hs with ⟨rfl, rfl⟩
              cases sh with
              | list xs =>
                cases xs with
                | cons v tl =>
                  cases tl with
                  | nil =>
                    cases v with
                    | integer m =>
                      cases dt with
                      | ident dnm =>
                        by_cases hdnm : dnm = `T.float32
                        · subst hdnm
                          simp only at h
                          split_ifs at h with hc
                          cases Option.some.inj h; exact hc
                        · simp [hdnm] at h
                      | _ => simp at h
                    | _ => simp at h
                  | cons _ _ => simp at h
                | nil => simp at h
              | _ => simp at h
            · simp [hs] at h
          | _ => simp at h
        | _ => simp at h
  · rintro ⟨hn, rfl⟩
    exact parseAdamWBound_adamwBound hn

/-- Guarded lowered `AlgKernel` for `adamwBound n`: executes the exact real AdamW update when
`programId 0 < n`, and fails via `failStmt` out of bounds (matching `tilelangAdamWFrontend`). -/
def adamwGuardedAlg (o : Options) (step rank n : Nat) : AlgKernel :=
  ⟨["theta", "gradient", "first", "second"], ["theta", "first", "second"],
    [.ifThenElse (.lt .nat .nil (.programId 0) (.constNat n))
      (launchKernel o step rank).toAlgKernel.body
      [failStmt]]⟩

private theorem adamwDistToBlock_writeCell (o : Options) (step rank : Nat)
    (s : BlockState) (pid : Nat) (c : Cell) :
    adamwDistToBlock s pid (writeCell .triv (adamwBlockToDist o step rank s) pid c) =
      ((s.writeMem "theta" pid c.parameter).writeMem "first" pid c.first).writeMem "second" pid c.second := by
  have hPV : addr `P pid ≠ addr `V pid := fun h =>
    (DSL.atomicName_toString_ne : (`P).toString ≠ (`V).toString) (congrArg (fun a => a.region.name) h)
  have hPM : addr `P pid ≠ addr `M pid := fun h =>
    (DSL.atomicName_toString_ne : (`P).toString ≠ (`M).toString) (congrArg (fun a => a.region.name) h)
  have hMV : addr `M pid ≠ addr `V pid := fun h =>
    (DSL.atomicName_toString_ne : (`M).toString ≠ (`V).toString) (congrArg (fun a => a.region.name) h)
  have hP : (writeCell .triv (adamwBlockToDist o step rank s) pid c).cell (addr `P pid) =
      .of .fp32 (some c.parameter) := by
    simp [writeCell, DistState.putCell, Function.update_of_ne hPV, Function.update_of_ne hPM,
      Function.update_self, Expr.storeCell, RoundingModel.triv]
    rfl
  have hM : (writeCell .triv (adamwBlockToDist o step rank s) pid c).cell (addr `M pid) =
      .of .fp32 (some c.first) := by
    simp [writeCell, DistState.putCell, Function.update_of_ne hMV, Function.update_self,
      Expr.storeCell, RoundingModel.triv]
    rfl
  have hV : (writeCell .triv (adamwBlockToDist o step rank s) pid c).cell (addr `V pid) =
      .of .fp32 (some c.second) := by
    simp [writeCell, DistState.putCell, Function.update_self, Expr.storeCell, RoundingModel.triv]
    rfl
  unfold adamwDistToBlock
  rw [hP, hM, hV]
  rfl

/-- Genuine non-vacuous `Projection` for TileLang AdamW onto `AlgKernel`, with `adequate`
proved for every `p`, `k`, `R`, and `s` by directly invoking `adamw_eval`. -/
def tilelangAdamWProjection (o : Options) (step rank : Nat) :
    Projection (tilelangAdamWFrontend o step rank) where
  lower p := (parseAdamWBound p).map (adamwGuardedAlg o step rank)
  ports p k h := by
    cases hp : parseAdamWBound p with
    | none => simp [hp] at h
    | some n =>
      simp only [hp, Option.map_some, Option.some.injEq] at h
      subst h
      exact ⟨rfl, rfl⟩
  adequate p k h R s := by
    cases hp : parseAdamWBound p with
    | none => simp [hp] at h
    | some n =>
      simp only [hp, Option.map_some, Option.some.injEq] at h
      subst h
      obtain ⟨hn, rfl⟩ := (parseAdamWBound_eq_some_iff p n).mp hp
      have hctx : (adamwBound n).kernelContext =
          .ok ⟨[.integer n], [`i], [.integer 1, .integer 1, .integer 1]⟩ := rfl
      by_cases hlt : s.pids 0 < n
      · obtain ⟨f, hf, hmem⟩ := launchKernel_execR_mem R o step rank s
        have hguard : execR R (adamwGuardedAlg o step rank n) s = some f := by
          simp only [execR, adamwGuardedAlg, stepStmtsR, stepStmtR, evalOpR,
            Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex,
            Tile.scalar, bind, pure, Option.bind, decide_eq_true_eq, hlt, ↓reduceIte]
          change (match execR R (launchKernel o step rank).toAlgKernel s with
            | some s' => some s' | none => none) = some f
          rw [hf]
        have heval := adamw_eval .triv n hn (adamwBlockToDist o step rank s)
          (adamwBlockToDist_numRanks o step rank s) ⟨s.pids 0, hlt⟩ o step rank
          (readCell s (s.pids 0)) (s.readMem "gradient" (s.pids 0))
          (adamwBlockToDist_P_in o step rank s (s.pids 0))
          (adamwBlockToDist_G o step rank s (s.pids 0))
          (adamwBlockToDist_M o step rank s (s.pids 0))
          (adamwBlockToDist_V o step rank s (s.pids 0))
          (adamwBlockToDist_Cfg o step rank s)
        rw [hguard]
        simp only [tilelangAdamWFrontend, hctx, hlt, hn, and_self, ↓reduceIte, heval,
          Option.map_some, Option.some.injEq]
        rw [hmem, adamwDistToBlock_writeCell]
        rfl
      · have hguard : execR R (adamwGuardedAlg o step rank n) s = none := by
          simp only [execR, adamwGuardedAlg, stepStmtsR, stepStmtR, evalOpR,
            Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex,
            Tile.scalar, bind, pure, Option.bind, decide_eq_true_eq, hlt, ↓reduceIte,
            stepStmtsR_failStmt]
        rw [hguard]
        simp [tilelangAdamWFrontend, hctx, hlt]

/-! ## Section 3: Headline Cross-Frontend Equivalence Theorems -/

/-- **V2.1 Headline Theorem (AdamW, Frozen `CrossFrontendEquiv`):**
For any optimizer `Options`, step, tensor rank, vector length `n ≤ 2^31`, and any
`BlockState s` with `s.pids 0 < n`, the landed Triton kernel `launchKernel o step rank`
(via public `tritonProjection`) and the landed TileLang kernel `adamwBound n`
(via AST-driven `tilelangAdamWProjection` executing `Program.evalFloatThread`) satisfy
frozen `VeriTile.Equiv.CrossFrontendEquiv` under `RoundingModel.triv`. -/
theorem adamw_crossFrontend_equiv (o : Options) (step rank n : Nat) (hn : n ≤ 2 ^ 31)
    (s : BlockState) (hlt : s.pids 0 < n) :
    CrossFrontendEquiv tritonProjection (tilelangAdamWProjection o step rank)
      (launchKernel o step rank) (adamwBound n) .triv s := by
  have hT_low := tritonProjection_launchKernel o step rank
  have hL_low : (tilelangAdamWProjection o step rank).lower (adamwBound n) =
      some (adamwGuardedAlg o step rank n) := by
    simp [tilelangAdamWProjection, parseAdamWBound_adamwBound hn]
  obtain ⟨f, hf, hmem⟩ := launchKernel_execR_mem .triv o step rank s
  have hfL : execR .triv (adamwGuardedAlg o step rank n) s = some f := by
    simp only [execR, adamwGuardedAlg, stepStmtsR, stepStmtR, evalOpR,
      Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex,
      Tile.scalar, bind, pure, Option.bind, decide_eq_true_eq, hlt, ↓reduceIte]
    change (match execR .triv (launchKernel o step rank).toAlgKernel s with
      | some s' => some s' | none => none) = some f
    rw [hf]
  have hrunT : tritonFrontend.run (launchKernel o step rank) .triv s = some f := by
    change (launchKernel o step rank).toAlgorithm?.toOption.bind (fun k => execR .triv k s) = some f
    rw [launchKernel_projects]; exact hf
  have hrunL : ∃ v, (tilelangAdamWFrontend o step rank).run (adamwBound n) .triv s = some v := by
    have had := (tilelangAdamWProjection o step rank).adequate _ _ hL_low .triv s
    rw [hfL] at had
    cases hv : (tilelangAdamWFrontend o step rank).run (adamwBound n) .triv s with
    | none => simp [hv] at had
    | some v => exact ⟨v, rfl⟩
  refine ⟨(launchKernel o step rank).toAlgKernel, adamwGuardedAlg o step rank n,
    hT_low, hL_low, ?_, ?_, ⟨f, hrunT⟩, hrunL, ?_⟩
  · exact (tritonProjection.ports _ _ hT_low).1.symm.trans
      ((tilelangAdamWProjection o step rank).ports _ _ hL_low).1
  · exact (tritonProjection.ports _ _ hT_low).2.symm.trans
      ((tilelangAdamWProjection o step rank).ports _ _ hL_low).2
  · intro out
    rw [ambientOutput, ambientOutput, hf, hfL]

/-- Direct corollary from the parameterized `adamwKernel` quotation via `adamwKernel_bind`. -/
theorem adamw_crossFrontend_equiv_of_bind (o : Options) (step rank n : Nat) (hn : n ≤ 2 ^ 31)
    (s : BlockState) (hlt : s.pids 0 < n) :
    ∃ p, adamwKernel.bind [(`N, .integer n)] = .ok p ∧
      CrossFrontendEquiv tritonProjection (tilelangAdamWProjection o step rank)
        (launchKernel o step rank) p .triv s :=
  ⟨adamwBound n, adamwKernel_bind n, adamw_crossFrontend_equiv o step rank n hn s hlt⟩

/-- **Whole-Tensor Multi-CTA Equivalence (AdamW):**
Triton's whole-grid `tensor_launch` (`GridLaunchedOrdinary` over `[n]`) and TileLang's
`adamw_grid_schedule` (`runAdamWSchedule` over any `Nodup` covering CTA schedule) produce
exact identical parameter, first-moment, and second-moment cells for every `j : Fin n`. -/
theorem adamw_tensor_grid_equiv (o : Options) (step rank n : Nat) (hn : n ≤ 2 ^ 31)
    (sched : List (Fin n)) (hnd : sched.Nodup) (hcov : ∀ j : Fin n, j ∈ sched)
    (s : BlockState) :
    ∃ fT sL,
      Nonempty (Kernel.GridLaunchedOrdinary (launchKernel o step rank) ⟨[n]⟩ s fT) ∧
      runAdamWSchedule .triv n sched (adamwBlockToDist o step rank s) = .ok sL ∧
      ∀ j : Fin n,
        sL.cell (addr `P j.val) = .of .fp32 (some (fT.readMem "theta" j.val)) ∧
        sL.cell (addr `M j.val) = .of .fp32 (some (fT.readMem "first" j.val)) ∧
        sL.cell (addr `V j.val) = .of .fp32 (some (fT.readMem "second" j.val)) := by
  obtain ⟨fT, hGridT, hReadT⟩ := tensor_launch o step rank n s
  obtain ⟨sL, hRunL, hOutL, _⟩ := adamw_grid_schedule .triv n hn sched hnd hcov
    (adamwBlockToDist o step rank s) (adamwBlockToDist_numRanks o step rank s)
    o step rank (fun j => readCell s j.val) (fun j => s.readMem "gradient" j.val)
    (fun j => adamwBlockToDist_P_in o step rank s j.val)
    (fun j => adamwBlockToDist_G o step rank s j.val)
    (fun j => adamwBlockToDist_M o step rank s j.val)
    (fun j => adamwBlockToDist_V o step rank s j.val)
    (adamwBlockToDist_Cfg o step rank s)
  refine ⟨fT, sL, hGridT, hRunL, fun j => ?_⟩
  have hT := hReadT j
  have hL := hOutL j
  have hP : fT.readMem "theta" j.val = (tensorStep o step rank (fun k : Fin n => readCell s k.val)
      (fun k : Fin n => s.readMem "gradient" k.val) j).parameter := congrArg Cell.parameter hT
  have hM : fT.readMem "first" j.val = (tensorStep o step rank (fun k : Fin n => readCell s k.val)
      (fun k : Fin n => s.readMem "gradient" k.val) j).first := congrArg Cell.first hT
  have hV : fT.readMem "second" j.val = (tensorStep o step rank (fun k : Fin n => readCell s k.val)
      (fun k : Fin n => s.readMem "gradient" k.val) j).second := congrArg Cell.second hT
  rw [hP, hM, hV]
  simpa [Expr.storeCell, RoundingModel.triv] using hL

/-! ## Section 4: Universal (`∀ P₂`) Discriminating Negative Control & Same-State Positive -/

/-- Decayed matrix optimizer options (`lr = 0.1, beta1 = 0.9, beta2 = 0.999, eps = 1e-8, wd = 0.1`). -/
def adamwNegOpts : Options :=
  ⟨1 / 10, 9 / 10, 999 / 1000, 1 / 100000000, 1 / 10⟩

/-- Shared discriminating initial state (`theta[0] = 2`, `gradient[0] = first[0] = second[0] = 0`):
- Decoupled AdamW (`launchKernel` and `adamwBound 4`) keeps `first[0] = 0` and decays `theta[0] = 1.98`.
- Coupled L2 (`coupledL2Bound 4`) injects `wd * p = 0.2` into the gradient, writing `first[0] = 0.02 ≠ 0`. -/
def adamwNegInit : BlockState :=
  { (default : BlockState) with
    mem := fun r o => MemCell.real (if r = "theta" ∧ o = 0 then 2 else 0) }

private theorem adamwNegInit_pids0 : adamwNegInit.pids 0 = 0 := rfl

private theorem adamwNegInit_readCell :
    readCell adamwNegInit 0 = ⟨2, 0, 0⟩ := by
  simp [readCell, adamwNegInit, BlockState.readMem]

private theorem adamwNegInit_grad :
    adamwNegInit.readMem "gradient" 0 = 0 := by
  simp [adamwNegInit, BlockState.readMem]

/-- Concrete AST execution witness: `coupledL2Bound 4` SUCCEEDS through `Program.evalFloatThread`
on `adamwNegInit` and writes `first[0] = 1/50 ≠ 0`. -/
theorem adamw_coupledL2_runs_on_negInit :
    ∃ v, (tilelangAdamWFrontend adamwNegOpts 1 2).run (coupledL2Bound 4) .triv adamwNegInit = some v ∧
      v.mem "first" 0 = MemCell.real (1 / 50) := by
  have hctx : (coupledL2Bound 4).kernelContext =
      .ok ⟨[.integer 4], [`i], [.integer 1, .integer 1, .integer 1]⟩ := rfl
  have heval := coupledL2_eval .triv 4 (by decide) (adamwBlockToDist adamwNegOpts 1 2 adamwNegInit)
    (adamwBlockToDist_numRanks adamwNegOpts 1 2 adamwNegInit) ⟨0, by decide⟩ adamwNegOpts 1 2
    (readCell adamwNegInit 0) (adamwNegInit.readMem "gradient" 0)
    (adamwBlockToDist_P_in adamwNegOpts 1 2 adamwNegInit 0)
    (adamwBlockToDist_G adamwNegOpts 1 2 adamwNegInit 0)
    (adamwBlockToDist_M adamwNegOpts 1 2 adamwNegInit 0)
    (adamwBlockToDist_V adamwNegOpts 1 2 adamwNegInit 0)
    (adamwBlockToDist_Cfg adamwNegOpts 1 2 adamwNegInit)
  refine ⟨adamwDistToBlock adamwNegInit 0
    (writeCell .triv (adamwBlockToDist adamwNegOpts 1 2 adamwNegInit) 0
      (coupledL2Update adamwNegOpts 1 2 (readCell adamwNegInit 0) (adamwNegInit.readMem "gradient" 0))),
    ?_, ?_⟩
  · simp only [tilelangAdamWFrontend, hctx, adamwNegInit_pids0,
      show (0 : Nat) < 4 ∧ (4 : Nat) ≤ 2 ^ 31 by decide]
    simpa using congrArg (fun x => match x with | .ok σ' => some (adamwDistToBlock adamwNegInit 0 σ') | .error _ => none) heval
  · rw [adamwDistToBlock_writeCell]
    have hfirst : (coupledL2Update adamwNegOpts 1 2 (readCell adamwNegInit 0)
        (adamwNegInit.readMem "gradient" 0)).first = 1 / 50 := by
      rw [adamwNegInit_readCell, adamwNegInit_grad]
      simp [coupledL2Update, adamwNegOpts, groupDecay]
      norm_num
    simp [BlockState.writeMem, hfirst]

/-- **Universal (`∀ P₂`) Cross-Frontend Refutation (AdamW Coupled-L2 vs Decoupled AdamW):**
For **every** `Projection P₂` of `tilelangAdamWFrontend adamwNegOpts 1 2`, the landed TileLang
coupled-L2 kernel `coupledL2Bound 4` is NOT `CrossFrontendEquiv` to Triton's `launchKernel`
on `adamwNegInit` (`first[0] = 0` vs `1/50`). -/
theorem adamw_coupledL2_not_crossFrontend
    (P₂ : Projection (tilelangAdamWFrontend adamwNegOpts 1 2)) :
    ¬ CrossFrontendEquiv tritonProjection P₂
      (launchKernel adamwNegOpts 1 2) (coupledL2Bound 4) .triv adamwNegInit := by
  intro heq
  obtain ⟨fT, hfT, hmemT⟩ := launchKernel_execR_mem .triv adamwNegOpts 1 2 adamwNegInit
  have hrunT : tritonFrontend.run (launchKernel adamwNegOpts 1 2) .triv adamwNegInit = some fT := by
    change (launchKernel adamwNegOpts 1 2).toAlgorithm?.toOption.bind
      (fun k => execR .triv k adamwNegInit) = some fT
    rw [launchKernel_projects]; exact hfT
  obtain ⟨v, hv, hvFirst⟩ := adamw_coupledL2_runs_on_negInit
  have hOutEq := crossFrontend_outputs_agree_of_run heq hrunT hv ⟨1, by decide⟩ 0
  have hPort1 : (tritonFrontend.outputs (launchKernel adamwNegOpts 1 2)).get ⟨1, by decide⟩ =
      "first" := by with_unfolding_all rfl
  rw [hPort1, hvFirst, hmemT] at hOutEq
  have hTFirst : (adamwBlockResult adamwNegOpts 1 2 adamwNegInit).mem "first" 0 = MemCell.real 0 := by
    simp only [adamwBlockResult, adamwNegInit_pids0, adamwNegInit_readCell, adamwNegInit_grad,
      update, adamwNegOpts, BlockState.writeMem]
    norm_num
  rw [hTFirst] at hOutEq
  exact memCell_real_ne (by norm_num) hOutEq

/-- **Same-State Positive Witness (AdamW):**
On the exact same `adamwNegInit` state where `coupledL2Bound 4` fails for every `P₂`,
the genuine decoupled `adamwBound 4` PASSES frozen `CrossFrontendEquiv`! -/
theorem adamw_negInit_positive :
    CrossFrontendEquiv tritonProjection (tilelangAdamWProjection adamwNegOpts 1 2)
      (launchKernel adamwNegOpts 1 2) (adamwBound 4) .triv adamwNegInit :=
  adamw_crossFrontend_equiv adamwNegOpts 1 2 4 (by decide) adamwNegInit (by decide)

/-! ## Section 5: Axiom and Trust-Assumption Audits -/

#axiomsClean adamw_crossFrontend_equiv
#axiomsClean adamw_crossFrontend_equiv_of_bind
#axiomsClean adamw_tensor_grid_equiv
#axiomsClean adamw_coupledL2_runs_on_negInit
#axiomsClean adamw_coupledL2_not_crossFrontend
#axiomsClean adamw_negInit_positive

#print_trust_assumptions adamw_crossFrontend_equiv
#print_trust_assumptions adamw_tensor_grid_equiv
#print_trust_assumptions adamw_coupledL2_not_crossFrontend
#print_trust_assumptions adamw_negInit_positive

end
end VeriTile.Bench.NanoGPT.Equiv.Batch2.AdamW
