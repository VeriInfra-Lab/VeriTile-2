import bench.nanogpt.residual.Spec
import bench.examples.VectorAdd.Kernels
import bench.examples.VectorAdd.IO
import bench.examples.VectorAdd.Proofs.Real
import bench.examples.VectorAdd.RealCorrect
import VeriTile.Triton
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Triton front end for nanoGPT residual add (K-N.15, #212).

Directly reuses the published `VectorAdd` kernel
(`VeriTile.Bench.Examples.VectorAdd.Kernels.add_kernel` and `originalKernel` / `addIO`)
without re-implementing it, and proves single-block execution, `KernelIO₂` contract,
trace safety, flattening, and dropout-at-`p = 0` equivalence against the shared
specification in `bench/nanogpt/residual/Spec.lean`.

Claim boundary: real-arithmetic semantics; IEEE-754 floating-point rounding bounds
are tracked separately (#1677–#1691). -/
namespace VeriTile.Bench.NanoGPT.Residual.Triton

open VeriTile VeriTile.Triton
open VeriTile.Bench.NanoGPT.Residual
open VeriTile.Bench.Examples.VectorAdd
open VeriTile.Bench.Examples.VectorAdd.Kernels
open VeriTile.Examples
open scoped VeriTile.Triton.KernelIO₂

attribute [local simp] VeriTile.Triton.ComputeExpr.toAlgorithm?
  VeriTile.Triton.ComputeOp.toAlgorithm? VeriTile.Triton.ComputeDType.eraseDType

/-- Direct alias for the reused `VectorAdd` Triton kernel (`bench/examples/VectorAdd/Kernels.lean`). -/
abbrev residualKernel : RegionName → RegionName → RegionName → Nat → ComputeKernel :=
  VeriTile.Bench.Examples.VectorAdd.Kernels.add_kernel

/-- Direct alias for the reused default-region `VectorAdd` kernel (`"x"`, `"y"`, `"out"`). -/
abbrev residualOriginalKernel : Nat → ComputeKernel :=
  VeriTile.Bench.Examples.VectorAdd.Kernels.originalKernel

/-- The reused `VectorAdd` kernel satisfies the `KernelIO₂` contract for `Spec.residualAdd`
(transporting `VeriTile.Bench.Examples.VectorAdd.add_kernel_correctness`). -/
theorem residual_io_correct (B : Nat) (hB : 0 < B) :
    Spec.Real (addIO B ⊨ fun xs ys i => residualAdd xs ys i) := by
  simpa [residualAdd, residualAddScalar] using add_kernel_correctness B hB

/-- Reused `VectorAdd` also implements `x + dropout(y, p = 0)` under `KernelIO₂`, since
dropout at `train.py`'s default `p = 0` is the identity. -/
theorem residual_dropout_zero_io_correct (B : Nat) (hB : 0 < B)
    (training : Bool) (u : Fin B → ℝ) (hu : ∀ i : Fin B, 0 ≤ u i) :
    Spec.Real (addIO B ⊨ fun xs ys i =>
      residualAdd xs
        (dropout training trainDefaultDropoutP
          (fun j => bernoulliKeep trainDefaultDropoutP (u j)) ys) i) := by
  convert residual_io_correct B hB using 2
  funext xs ys i
  exact congrFun (residualAdd_dropout_zero training u hu xs ys) i

/-- Reused trace safety of `add_kernel` for arbitrary region names. -/
theorem residual_block_traceSafe (xReg yReg outReg : RegionName)
    (B : Nat) (bounds : RegionBounds) (s : BlockState)
    (hx : s.pid * B + B ≤ bounds xReg) (hy : s.pid * B + B ≤ bounds yReg)
    (hout : s.pid * B + B ≤ bounds outReg) :
    Kernel.TraceSafe bounds ((residualKernel xReg yReg outReg B).toAlgKernel) s :=
  addKernel_traceSafe xReg yReg outReg B bounds s hx hy hout

/-- Reused flattening admission of `add_kernel` for arbitrary region names. -/
theorem residual_block_flattenOk (xReg yReg outReg : RegionName) (B : Nat) :
    ((residualKernel xReg yReg outReg B).toAlgKernel).FlattenOk :=
  addKernel_flattenOk xReg yReg outReg B

/-- Cell-level scatter-store preservation for untouched cells. -/
private theorem foldl_store_preserve_cell {α : Type} {region : RegionName}
    (offsetFn : α → Nat) (valueFn : α → ℝ)
    (r : RegionName) (o : Nat) (l : List α) (s : BlockState)
    (hnot : ∀ k ∈ l, ¬(region = r ∧ offsetFn k = o)) :
    (l.foldl (fun acc k =>
        acc.writeMem region (offsetFn k) (valueFn k)) s).mem r o
      = s.mem r o := by
  induction l generalizing s with
  | nil => rfl
  | cons hd tl ih =>
      rw [List.foldl_cons,
        ih _ (fun k hk => hnot k (List.mem_cons_of_mem hd hk)),
        BlockState.writeMem_mem]
      exact if_neg (fun hc =>
        hnot hd List.mem_cons_self ⟨hc.1.symm, hc.2.symm⟩)

/-- Cell-level scatter-store readback for an injective offset map, returning the exact
tagged `MemCell.of .real (some (valueFn a))` cell. -/
private theorem foldl_store_readback_cell {α : Type} {region : RegionName}
    (offsetFn : α → Nat) (valueFn : α → ℝ)
    (hInj : Function.Injective offsetFn)
    (l : List α) (s : BlockState) (a : α) (hmem : a ∈ l) (hnodup : l.Nodup) :
    (l.foldl (fun acc k =>
        acc.writeMem region (offsetFn k) (valueFn k)) s).mem region (offsetFn a)
      = MemCell.of .real (some (valueFn a)) := by
  induction l generalizing s with
  | nil => cases hmem
  | cons hd tl ih =>
      rw [List.foldl_cons]
      rcases List.nodup_cons.mp hnodup with ⟨hnotmem, hnodup_tl⟩
      rcases List.mem_cons.mp hmem with rfl | htail
      · rw [foldl_store_preserve_cell offsetFn valueFn region (offsetFn a) tl _
          (fun k hk hc => hnotmem ((hInj hc.2) ▸ hk))]
        simp [BlockState.writeMem, MemCell.real]
      · exact ih _ htail hnodup_tl

/-- Single-block execution of the reused `VectorAdd` kernel (`add_kernel xReg yReg outReg B`)
against `Spec.residualAdd`: terminates, stores exact tagged real cells
`MemCell.of .real (some (residualAdd xs ys j))` across the program's tile
`[s.pid * B, s.pid * B + B)`, and preserves every memory cell outside that tile. -/
theorem residual_block_run (xReg yReg outReg : RegionName)
    (B : Nat) (_hB : 0 < B) (s : BlockState) (xs ys : Fin B → ℝ)
    (hx : ∀ j : Fin B, s.readMem xReg (s.pid * B + j.val) = xs j)
    (hy : ∀ j : Fin B, s.readMem yReg (s.pid * B + j.val) = ys j) :
    ∃ s1, exec ((residualKernel xReg yReg outReg B).toAlgKernel) s = some s1 ∧
      (∀ j : Fin B, s1.mem outReg (s.pid * B + j.val) =
        MemCell.of .real (some (residualAdd xs ys j))) ∧
      (∀ j : Fin B, s1.readMem outReg (s.pid * B + j.val) = residualAdd xs ys j) ∧
      (∀ r o, (r ≠ outReg ∨ ∀ j : Fin B, o ≠ s.pid * B + j.val) →
        s1.mem r o = s.mem r o) := by
  have h_inj : Function.Injective
      (fun idx : TileIndex [B] => s.pid * B + idx.1.val) := by
    rintro ⟨a, _⟩ ⟨b, _⟩ hab
    obtain rfl : a = b := Fin.ext (Nat.add_left_cancel hab)
    rfl
  set valFn : TileIndex [B] → ℝ :=
    fun idx => s.readMem xReg (s.pid * B + idx.1.val) + s.readMem yReg (s.pid * B + idx.1.val)
  set sRegs : BlockState :=
    ((((s.setReg "pid" .nat [] (Tile.scalar (s.pids 0))).setReg "offsets" .nat [B]
          { data := fun i => s.pids 0 * B + i.1.val }).setReg
        "x" .real [B] { data := fun i => some (s.readMem xReg (s.pids 0 * B + i.1.val)) }).setReg
      "y" .real [B] { data := fun i => some (s.readMem yReg (s.pids 0 * B + i.1.val)) }).setReg
      "output" .real [B]
      { data := fun i => some (s.readMem xReg (s.pids 0 * B + i.1.val) + s.readMem yReg (s.pids 0 * B + i.1.val)) }
  set s1 : BlockState :=
    (TileShape.allIndices [B]).foldl
      (fun acc k => acc.writeMem outReg (s.pid * B + k.1.val) (valFn k)) sRegs
  have hexec : exec ((residualKernel xReg yReg outReg B).toAlgKernel) s = some s1 := by
    simp [s1, sRegs, valFn, residualKernel, add_kernel, ComputeKernel.toAlgKernel,
      exec, stepStmts, stepStmt, Tile.bop, NumericDType.add, NumericDType.mul]
  have hmem : ∀ j : Fin B, s1.mem outReg (s.pid * B + j.val) =
      MemCell.of .real (some (residualAdd xs ys j)) := by
    intro j
    have hflat : ∀ l : List (Fin B),
        l.flatMap (fun i => [(i, PUnit.unit)]) = l.map (fun i => (i, PUnit.unit)) := by
      intro l
      induction l with
      | nil => rfl
      | cons a tl ih => simp [ih]
    have hall : TileShape.allIndices [B] = (List.finRange B).map (fun i => (i, PUnit.unit)) := by
      simpa [TileShape.allIndices] using hflat (List.finRange B)
    have hnd : (TileShape.allIndices [B]).Nodup := by
      rw [hall]
      exact (List.nodup_finRange B).map (fun _ _ h => (Prod.mk.inj h).1)
    have hmem_idx : (j, PUnit.unit) ∈ TileShape.allIndices [B] :=
      TileShape.mem_allIndices [B] (j, PUnit.unit)
    have hrb := foldl_store_readback_cell
      (region := outReg) (fun idx : TileIndex [B] => s.pid * B + idx.1.val) valFn
      h_inj (TileShape.allIndices [B]) sRegs (j, PUnit.unit) hmem_idx hnd
    simpa [s1, valFn, residualAdd, residualAddScalar, hx j, hy j] using hrb
  refine ⟨s1, hexec, hmem, ?_, ?_⟩
  · intro j
    unfold BlockState.readMem
    rw [hmem j]
    simp [MemCell.readAs, MemCell.of]
  · intro r o hcond
    refine (foldl_store_preserve_cell
      (region := outReg) (fun idx : TileIndex [B] => s.pid * B + idx.1.val) valFn
      r o (TileShape.allIndices [B]) sRegs ?_).trans rfl
    intro k _ ⟨hr, ho⟩
    rcases hcond with hne | hno
    · exact hne hr.symm
    · exact hno k.1 ho.symm

#axiomsClean residual_io_correct
#axiomsClean residual_dropout_zero_io_correct
#axiomsClean residual_block_traceSafe
#axiomsClean residual_block_flattenOk
#axiomsClean residual_block_run
#print_trust_assumptions residual_io_correct
#print_trust_assumptions residual_block_run

end VeriTile.Bench.NanoGPT.Residual.Triton
