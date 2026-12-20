import VeriTile.Meta.StatementAudit
import VeriTile.Examples.ApproxGeLU.Elementary
import bench.equiv.nanogpt_fusion.Kernels
import bench.nanogpt.linear.triton.Correct
import bench.nanogpt.gelu.triton.Kernels
import VeriTile.Triton.Semantics
import VeriTile.Triton.Float.StepR
import VeriTile.Triton.Semantics.MaskedReduction
import Mathlib.Tactic

/-!
# Per-Block Real Semantics for nanoGPT Fusion Kernels (V3.9 / #257)

Establishes exact closed-form single-block execution (`exec` and `execR .triv`)
for every pass, fused kernel, and negative-control kernel in
`bench/equiv/nanogpt_fusion/Kernels.lean`, together with the mathematical
specifications combining `VeriTile.NanoGPT.Linear.forward` and
`VeriTile.Bench.NanoGPT.GELU.forward`.
-/

namespace VeriTile.Bench.Equiv.NanoGPTFusion

open VeriTile.Triton
open VeriTile.NanoGPT.Linear
open VeriTile.Bench.NanoGPT.GELU

noncomputable section

/-- Negative control 1B uses the two assigned ratios rounded to FP32 before
the real arithmetic of the fused expression. -/
def roundedTanhGelu (x : ℝ) := tanhApprox (6693141/8388608) (12003091/268435456) x

private theorem roundedTanhGelu_eq (x : ℝ) : 0.5 * x * 2 * Real.sigmoid (2 *
    (0.79788458347320556640625 * (x + 447149984538555145263671875e-28 * (x*x) * x))) =
    roundedTanhGelu x := by
  unfold roundedTanhGelu tanhApprox
  rw [← VeriTile.Examples.two_sigmoid_two_sub_one_eq_tanh]
  norm_num
  ring_nf

/-- Raw physical memory map carried by `BlockState.mem`. -/
abbrev Mem := RegionName → Nat → MemCell

/-! ## Mathematical specifications -/

/-- Combined Pair 1 specification: nanoGPT `Linear.forward` followed by exact-erf
`GELU.forward` (`MLP.c_fc` → `nn.GELU()`). -/
def linearGeluSpec {rows inputs outputs : Nat}
    (x : Matrix rows inputs) (w : Matrix outputs inputs)
    (bias : Option (Fin outputs → ℝ)) (r : Fin rows) (o : Fin outputs) : ℝ :=
  VeriTile.Bench.NanoGPT.GELU.forward (VeriTile.NanoGPT.Linear.forward x w bias r o)

/-- Negative-control specification for Pair 1: `Linear.forward` followed by the
cubic-tanh GELU approximation `roundedTanhGelu`. -/
def linearTanhGeluSpec {rows inputs outputs : Nat}
    (x : Matrix rows inputs) (w : Matrix outputs inputs)
    (bias : Option (Fin outputs → ℝ)) (r : Fin rows) (o : Fin outputs) : ℝ :=
  roundedTanhGelu (VeriTile.NanoGPT.Linear.forward x w bias r o)

/-- Pair 2 pass-2 specification: residual addition at `dropout = 0.0`
(`Block.forward`: `x + sublayer(x)`). -/
def residualAddSpec {rows outputs : Nat}
    (res z : Matrix rows outputs) (r : Fin rows) (o : Fin outputs) : ℝ :=
  res r o + z r o

/-- Combined Pair 2 specification: nanoGPT `Linear.forward` followed by residual
addition at `dropout = 0.0` (`res + Linear.forward x w bias`). -/
def linearResidualSpec {rows inputs outputs : Nat}
    (res : Matrix rows outputs) (x : Matrix rows inputs) (w : Matrix outputs inputs)
    (bias : Option (Fin outputs → ℝ)) (r : Fin rows) (o : Fin outputs) : ℝ :=
  res r o + VeriTile.NanoGPT.Linear.forward x w bias r o

/-! ## Memory-level closed forms -/

/-- Exact real readback of a cell in raw `Mem` (equals `s.readMem reg off` by `rfl`). -/
def readCell (mem : Mem) (reg : RegionName) (off : Nat) : ℝ :=
  ({ (default : BlockState) with mem := mem } : BlockState).readMem reg off

@[simp] theorem readCell_eq_readMem (s : BlockState) (reg : RegionName) (off : Nat) :
    readCell s.mem reg off = s.readMem reg off := rfl

/-- Masked dot product at row `r` and column `c` directly from memory `"x"` and `"w"`. -/
def dotSumMem (mem : Mem) (inputs block r c : Nat) : ℝ :=
  ∑ k : Fin block, if k.val < inputs then
    readCell mem ⟨"x"⟩ (r * inputs + k.val) * readCell mem ⟨"w"⟩ (c * inputs + k.val)
  else 0

/-- Linear pre-activation at `(r, c)` directly from memory `"x"`, `"w"`, and optional `"b"`. -/
def linearVal (mem : Mem) (inputs block : Nat) (addBias : Bool) (r c : Nat) : ℝ :=
  dotSumMem mem inputs block r c + if addBias then readCell mem ⟨"b"⟩ c else 0

/-- Exact single-cell write characterization of one block execution: the block
terminates and its final memory equals `s.writeMem out off v` everywhere. -/
def ExecWrites (k : AlgKernel) (s : BlockState) (out : RegionName) (off : Nat) (v : ℝ) : Prop :=
  ∃ t, exec k s = some t ∧ t.mem = (s.writeMem out off v).mem

theorem execWrites_execR_triv {k : AlgKernel} {s : BlockState} {out : RegionName}
    {off : Nat} {v : ℝ} (h : ExecWrites k s out off v) :
    ∃ t, execR .triv k s = some t ∧ t.mem = (s.writeMem out off v).mem := by
  simpa only [execR_triv] using h

theorem writeMem_mem_eq_writeMemTyped (s : BlockState) (out : RegionName) (off : Nat) (v : ℝ) :
    (s.writeMem out off v).mem = (s.writeMemTyped .real out off (some v)).mem := by
  funext r i
  simp [BlockState.writeMem, BlockState.writeMemTyped, BlockState.writeMemAs, MemCell.of, MemCell.real]

private theorem unpad {n block : Nat} (cover : n ≤ block) (g : Nat → ℝ)
    (f : Fin n → ℝ) (value : ∀ i : Fin n, g i.val = f i) :
    (∑ k : Fin block, if k.val < n then g k.val else 0) = ∑ i, f i := by
  induction block, cover using Nat.le_induction with
  | base => exact Finset.sum_congr rfl fun i _ => by simp [i.isLt, value i]
  | succ k hk ih =>
    rw [Fin.sum_univ_castSucc]
    simpa [Fin.val_last, Nat.not_lt.mpr hk] using ih

/-- Under `Loaded` and `inputs ≤ block`, `linearVal` equals `VeriTile.NanoGPT.Linear.forward`. -/
theorem linearVal_eq_forward {rows inputs outputs : Nat}
    (s : BlockState) (x : Matrix rows inputs) (w : Matrix outputs inputs)
    (bias : Option (Fin outputs → ℝ)) (block : Nat) (cover : inputs ≤ block)
    (hx : VeriTile.NanoGPT.Linear.Triton.Loaded s ⟨"x"⟩ x)
    (hw : VeriTile.NanoGPT.Linear.Triton.Loaded s ⟨"w"⟩ w)
    (hb : VeriTile.NanoGPT.Linear.Triton.BiasLoaded s bias)
    (r : Fin rows) (o : Fin outputs) :
    linearVal s.mem inputs block bias.isSome r.val o.val =
      VeriTile.NanoGPT.Linear.forward x w bias r o := by
  have hsum : dotSumMem s.mem inputs block r.val o.val = ∑ k : Fin inputs, x r k * w o k := by
    unfold dotSumMem
    exact unpad cover
      (fun k => readCell s.mem ⟨"x"⟩ (r.val * inputs + k) * readCell s.mem ⟨"w"⟩ (o.val * inputs + k))
      (fun k => x r k * w o k)
      (fun k => by simp [readCell_eq_readMem, hx r k, hw o k])
  cases bias with
  | none =>
    simp [linearVal, hsum, VeriTile.NanoGPT.Linear.forward]
  | some b =>
    simp [linearVal, hsum, VeriTile.NanoGPT.Linear.forward, hb b rfl o]

/-- `linearVal` depends only on `"x"` row `r`, `"w"` row `c`, and (if `addBias`) `"b"[c]`. -/
theorem linearVal_congr {m₁ m₂ : Mem} {inputs block : Nat} {addBias : Bool} {r c : Nat}
    (hx : ∀ k < inputs, m₁ ⟨"x"⟩ (r * inputs + k) = m₂ ⟨"x"⟩ (r * inputs + k))
    (hw : ∀ k < inputs, m₁ ⟨"w"⟩ (c * inputs + k) = m₂ ⟨"w"⟩ (c * inputs + k))
    (hb : addBias = Bool.true → m₁ ⟨"b"⟩ c = m₂ ⟨"b"⟩ c) :
    linearVal m₁ inputs block addBias r c = linearVal m₂ inputs block addBias r c := by
  have hread : ∀ reg off, m₁ reg off = m₂ reg off → readCell m₁ reg off = readCell m₂ reg off := by
    intro reg off h
    simp [readCell, BlockState.readMem, h]
  unfold linearVal dotSumMem
  congr 1
  · apply Finset.sum_congr rfl
    intro k _
    split_ifs with hk
    · rw [hread _ _ (hx k.val hk), hread _ _ (hw k.val hk)]
    · rfl
  · cases addBias
    · rfl
    · simp [hread _ _ (hb rfl)]

/-! ## Local simplification helpers for Triton AST execution -/

attribute [local simp] ComputeKernel.eraseDType ComputeKernel.toAlgorithm?
  ComputeKernel.toAlgKernel ComputeKernel.fromKernelBody ComputeStmt.listToAlgorithm?
  ComputeStmt.toAlgorithm? ComputeExpr.toAlgorithm? ComputeOp.toAlgorithm?
  VeriTile.Triton.Kernel.eraseDType Stmt.eraseDTypeList Stmt.eraseDType Op.eraseDType.eq_def
  MemAccess.eraseDType.eq_def MaskOpt.eraseDType.eq_def VeriTile.Triton.eraseDType
  NumericDType.eraseDType ComparableDType.eraseDType IntegralDType.eraseDType ComputeDType.eraseDType

@[local simp] private theorem wide_input (r stride k : Nat) :
    ((r : Int) * stride + (k : Int)).toNat = r * stride + k := by
  exact_mod_cast (Int.toNat_natCast (r * stride + k))

@[local simp] private theorem wide_input_one (r stride k : Nat) :
    ((r : Int) * stride + (k : Int) * (1 : Nat)).toNat = r * stride + k := by
  have : ((r : Int) * stride + (k : Int) * (1 : Nat)) = ((r * stride + k : Nat) : Int) := by
    push_cast; ring
  rw [this, Int.toNat_natCast]

@[local simp] private theorem wide_output (r stride c : Nat) :
    ((r : Int) * stride + c).toNat = r * stride + c := by
  exact_mod_cast (Int.toNat_natCast (r * stride + c))

@[local simp] private theorem wide_id (i : Nat) :
    ((i : Int)).toNat = i := by
  exact_mod_cast (Int.toNat_natCast i)

private theorem mem_eq_writeMem_of_writes {s t : BlockState} {out : RegionName}
    {off : Nat} {v : ℝ}
    (hval : t.mem out off = MemCell.real v)
    (hframe : ∀ r i, (r ≠ out ∨ i ≠ off) → t.mem r i = s.mem r i) :
    t.mem = (s.writeMem out off v).mem := by
  funext r i
  by_cases h : r = out ∧ i = off
  · rcases h with ⟨rfl, rfl⟩
    rw [hval, BlockState.writeMem_mem, if_pos ⟨rfl, rfl⟩]
  · have hne : r ≠ out ∨ i ≠ off := not_and_or.mp h
    rw [hframe r i hne, BlockState.writeMem_mem, if_neg h]

private theorem dotSum_withBot (s : BlockState) (inputs block : Nat) :
    (Finset.univ.sum (M := WithBot ℝ) fun x : Fin block =>
      Option.bind
        (if x.val < inputs then Option.some (s.readMem ⟨"x"⟩ (s.pids 0 * inputs + x.val)) else Option.some (0.0 : ℝ))
        fun a =>
        Option.map (fun x2 => a * x2)
          (if x.val < inputs then Option.some (s.readMem ⟨"w"⟩ (s.pids 1 * inputs + x.val)) else Option.some (0.0 : ℝ))) =
    (Option.some (dotSumMem s.mem inputs block (s.pids 0) (s.pids 1)) : WithBot ℝ) := by
  unfold dotSumMem
  apply MaskedReduction.sum_guarded_eq_coe
  intro i
  split_ifs <;> norm_num [readCell_eq_readMem]

/-! ## Per-block execution theorems for all 7 kernels -/

/-- Pass 1 (`linearToScratch`): writes `linearVal` to `"z"[r * outputs + c]` and
preserves every other cell. -/
theorem linearToScratch_exec (inputs outputs block : Nat) (addBias : Bool) (s : BlockState) :
    ExecWrites (linearToScratchAlg inputs outputs block addBias) s ⟨"z"⟩
      (s.pids 0 * outputs + s.pids 1)
      (linearVal s.mem inputs block addBias (s.pids 0) (s.pids 1)) := by
  cases addBias <;>
    simp [ExecWrites, linearToScratchAlg, linearToScratch, VeriTile.NanoGPT.Linear.Triton.dot,
      VeriTile.NanoGPT.Linear.Triton.sourceDot, exec, stepStmts, stepStmt, evalOp.eq_def,
      Tile.bop, NumericDType.add, NumericDType.mul, Tile.reduceSum, Tile.reduceSumDrop,
      TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex, Option.map₂]
  · refine mem_eq_writeMem_of_writes ?_ (fun r i h => by
      rw [BlockState.writeMem_mem, if_neg (not_and_or.mpr h)]; rfl)
    rw [BlockState.writeMem_mem, if_pos ⟨rfl, rfl⟩]
    congr 1
    erw [dotSum_withBot]
    simp [linearVal]
  · refine mem_eq_writeMem_of_writes ?_ (fun r i h => by
      rw [BlockState.writeMem_mem, if_neg (not_and_or.mpr h)]; rfl)
    rw [BlockState.writeMem_mem, if_pos ⟨rfl, rfl⟩]
    congr 1
    erw [dotSum_withBot]
    simp [linearVal]

/-- Negative control (`fusedLinearNoGelu` / `fusedLinearNoResidual`): writes
`linearVal` directly to `"y"[r * outputs + c]` without any epilogue. -/
theorem fusedLinearNoGelu_exec (inputs outputs block : Nat) (addBias : Bool) (s : BlockState) :
    ExecWrites (fusedLinearNoGeluAlg inputs outputs block addBias) s ⟨"y"⟩
      (s.pids 0 * outputs + s.pids 1)
      (linearVal s.mem inputs block addBias (s.pids 0) (s.pids 1)) := by
  cases addBias <;>
    simp [ExecWrites, fusedLinearNoGeluAlg, fusedLinearNoGelu,
      VeriTile.NanoGPT.Linear.Triton.Kernel.forward, VeriTile.NanoGPT.Linear.Triton.dot,
      VeriTile.NanoGPT.Linear.Triton.sourceDot, exec, stepStmts, stepStmt, evalOp.eq_def,
      Tile.bop, NumericDType.add, NumericDType.mul, Tile.reduceSum, Tile.reduceSumDrop,
      TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex, Option.map₂]
  · refine mem_eq_writeMem_of_writes ?_ (fun r i h => by
      rw [BlockState.writeMem_mem, if_neg (not_and_or.mpr h)]; rfl)
    rw [BlockState.writeMem_mem, if_pos ⟨rfl, rfl⟩]
    congr 1
    erw [dotSum_withBot]
    simp [linearVal]
  · refine mem_eq_writeMem_of_writes ?_ (fun r i h => by
      rw [BlockState.writeMem_mem, if_neg (not_and_or.mpr h)]; rfl)
    rw [BlockState.writeMem_mem, if_pos ⟨rfl, rfl⟩]
    congr 1
    erw [dotSum_withBot]
    simp [linearVal]

/-- Pass 2 of Pair 1 (`geluPass`): directly reuses
`VeriTile.Bench.NanoGPT.GELU.Triton.forward_exec`, writing exact-erf GELU of
`"z"[pid 0]` to `"y"[pid 0]` and preserving every other cell. -/
theorem geluPass_exec (s : BlockState) :
    ExecWrites geluPassAlg s ⟨"y"⟩ (s.pids 0)
      (VeriTile.Bench.NanoGPT.GELU.forward (readCell s.mem ⟨"z"⟩ (s.pids 0))) := by
  have hx : s.readMemValue .real ⟨"z"⟩ (s.pids 0) = some (readCell s.mem ⟨"z"⟩ (s.pids 0)) := by
    simp [BlockState.readMemValue_real, readCell_eq_readMem]
  obtain ⟨t, ht, hmem⟩ :=
    VeriTile.Bench.NanoGPT.GELU.Triton.forward_exec ⟨"z"⟩ ⟨"y"⟩ s
      (readCell s.mem ⟨"z"⟩ (s.pids 0)) hx
  exact ⟨t, ht, hmem.trans (writeMem_mem_eq_writeMemTyped s ⟨"y"⟩ (s.pids 0) _).symm⟩

set_option maxHeartbeats 800000 in
/-- Fused Pair 1 kernel (`fusedLinearGelu`): writes
`GELU.forward (linearVal ...)` directly to `"y"[r * outputs + c]` and preserves
every other cell (including scratch `"z"`). -/
theorem fusedLinearGelu_exec (inputs outputs block : Nat) (addBias : Bool) (s : BlockState) :
    ExecWrites (fusedLinearGeluAlg inputs outputs block addBias) s ⟨"y"⟩
      (s.pids 0 * outputs + s.pids 1)
      (VeriTile.Bench.NanoGPT.GELU.forward
        (linearVal s.mem inputs block addBias (s.pids 0) (s.pids 1))) := by
  cases addBias <;>
    simp [ExecWrites, fusedLinearGeluAlg, fusedLinearGelu, sourceFusedLinearGelu,
      exec, stepStmts, stepStmt, evalOp.eq_def,
      Tile.bop, Tile.uop, NumericDType.add, NumericDType.mul, NumericDType.div,
      Tile.reduceSum, Tile.reduceSumDrop,
      TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex,
      WithBot.realSqrt, WithBot.realErf, Option.map₂,
      show (1.0 : ℝ) = 1 by norm_num, show (2.0 : ℝ) = 2 by norm_num]
  · refine mem_eq_writeMem_of_writes ?_ (fun r i h => by
      rw [BlockState.writeMem_mem, if_neg (not_and_or.mpr h)]; rfl)
    rw [BlockState.writeMem_mem, if_pos ⟨rfl, rfl⟩]
    congr 1
    erw [dotSum_withBot]
    simp [linearVal, VeriTile.Bench.NanoGPT.GELU.forward_eq,
      VeriTile.Bench.NanoGPT.GELU.normalCdf]
  · refine mem_eq_writeMem_of_writes ?_ (fun r i h => by
      rw [BlockState.writeMem_mem, if_neg (not_and_or.mpr h)]; rfl)
    rw [BlockState.writeMem_mem, if_pos ⟨rfl, rfl⟩]
    congr 1
    erw [dotSum_withBot]
    simp [linearVal, VeriTile.Bench.NanoGPT.GELU.forward_eq,
      VeriTile.Bench.NanoGPT.GELU.normalCdf]

set_option maxHeartbeats 1200000 in
/-- Negative control 1B (`fusedLinearTanhGelu`): writes
`roundedTanhGelu (linearVal ...)` directly to `"y"[r * outputs + c]`. -/
theorem fusedLinearTanhGelu_exec (inputs outputs block : Nat) (addBias : Bool) (s : BlockState) :
    ExecWrites (fusedLinearTanhGeluAlg inputs outputs block addBias) s ⟨"y"⟩
      (s.pids 0 * outputs + s.pids 1)
      (roundedTanhGelu
        (linearVal s.mem inputs block addBias (s.pids 0) (s.pids 1))) := by
  cases addBias <;>
    simp [ExecWrites, fusedLinearTanhGeluAlg, fusedLinearTanhGelu, sourceFusedLinearTanhGelu,
      exec, stepStmts, stepStmt, evalOp.eq_def,
      Tile.bop, Tile.uop, NumericDType.add, NumericDType.sub, NumericDType.mul,
      Tile.reduceSum, Tile.reduceSumDrop,
      TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex,
      WithBot.realSigmoid, Option.map₂,
      show (1.0 : ℝ) = 1 by norm_num, show (2.0 : ℝ) = 2 by norm_num]
  · refine mem_eq_writeMem_of_writes ?_ (fun r i h => by
      rw [BlockState.writeMem_mem, if_neg (not_and_or.mpr h)]; rfl)
    rw [BlockState.writeMem_mem, if_pos ⟨rfl, rfl⟩]
    congr 1
    erw [dotSum_withBot]
    simp [linearVal]
    exact roundedTanhGelu_eq _
  · refine mem_eq_writeMem_of_writes ?_ (fun r i h => by
      rw [BlockState.writeMem_mem, if_neg (not_and_or.mpr h)]; rfl)
    rw [BlockState.writeMem_mem, if_pos ⟨rfl, rfl⟩]
    congr 1
    erw [dotSum_withBot]
    simp [linearVal]
    rw [← mul_assoc (447149984538555145263671875e-28 : ℝ) (_ * _) _]
    exact roundedTanhGelu_eq _

/-- Pass 2 of Pair 2 (`residualAddPass`): writes `"res"[pid 0] + "z"[pid 0]` to
`"y"[pid 0]` and preserves every other cell. -/
theorem residualAddPass_exec (s : BlockState) :
    ExecWrites residualAddPassAlg s ⟨"y"⟩ (s.pids 0)
      (readCell s.mem ⟨"res"⟩ (s.pids 0) + readCell s.mem ⟨"z"⟩ (s.pids 0)) := by
  simp [ExecWrites, residualAddPassAlg, residualAddPass, sourceResidualAdd,
    exec, stepStmts, stepStmt, evalOp.eq_def, Tile.bop, NumericDType.add, Option.map₂]
  refine mem_eq_writeMem_of_writes (by rw [BlockState.writeMem_mem, if_pos ⟨rfl, rfl⟩])
    (fun r i h => by rw [BlockState.writeMem_mem, if_neg (not_and_or.mpr h)]; rfl)

set_option maxHeartbeats 800000 in
/-- Fused Pair 2 kernel (`fusedLinearResidual`): writes
`"res"[r * outputs + c] + linearVal ...` directly to `"y"[r * outputs + c]` and
preserves every other cell (including scratch `"z"`). -/
theorem fusedLinearResidual_exec (inputs outputs block : Nat) (addBias : Bool) (s : BlockState) :
    ExecWrites (fusedLinearResidualAlg inputs outputs block addBias) s ⟨"y"⟩
      (s.pids 0 * outputs + s.pids 1)
      (readCell s.mem ⟨"res"⟩ (s.pids 0 * outputs + s.pids 1) +
        linearVal s.mem inputs block addBias (s.pids 0) (s.pids 1)) := by
  cases addBias <;>
    simp [ExecWrites, fusedLinearResidualAlg, fusedLinearResidual, sourceFusedLinearResidual,
      exec, stepStmts, stepStmt, evalOp.eq_def,
      Tile.bop, NumericDType.add, NumericDType.mul,
      Tile.reduceSum, Tile.reduceSumDrop,
      TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex, Option.map₂]
  · refine mem_eq_writeMem_of_writes ?_ (fun r i h => by
      rw [BlockState.writeMem_mem, if_neg (not_and_or.mpr h)]; rfl)
    rw [BlockState.writeMem_mem, if_pos ⟨rfl, rfl⟩]
    congr 1
    erw [dotSum_withBot]
    simp [linearVal]
  · refine mem_eq_writeMem_of_writes ?_ (fun r i h => by
      rw [BlockState.writeMem_mem, if_neg (not_and_or.mpr h)]; rfl)
    rw [BlockState.writeMem_mem, if_pos ⟨rfl, rfl⟩]
    congr 1
    erw [dotSum_withBot]
    simp [linearVal]

#axiomsClean linearVal_eq_forward
#axiomsClean linearToScratch_exec
#axiomsClean fusedLinearNoGelu_exec
#axiomsClean geluPass_exec
#axiomsClean fusedLinearGelu_exec
#axiomsClean fusedLinearTanhGelu_exec
#axiomsClean residualAddPass_exec
#axiomsClean fusedLinearResidual_exec

end
end VeriTile.Bench.Equiv.NanoGPTFusion
