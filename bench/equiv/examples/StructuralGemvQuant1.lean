import VeriTile.Triton
import VeriTile.Triton.Semantics.Integer
import VeriTile.Triton.Float.SignedCast
import VeriTile.Triton.Float.UnsignedCast
import VeriTile.Triton.Memory.Locality
import VeriTile.Triton.Memory.TraceProofs
import VeriTile.Triton.KernelLemmas
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import bench.tritonbench_g.batched_vecmat_mult.Kernels
import bench.tritonbench_g.bgmv_shrink_kernel.Kernels
import bench.tritonbench_g.dequantize_rowwise.Kernels
import bench.tritonbench_g.fp4_to_bf16.Kernels
import bench.tritonbench_g.iv_dependent_matmul.Kernels
import bench.tritonbench_g.lora_expand_gemv.Kernels
import bench.tritonbench_g.matmul_dequantize_int4.Kernels
import bench.tritonbench_g.matrix_vector_multip.Kernels
import bench.tritonbench_g.rms_rbe_matmul.Kernels
import bench.tritonbench_g.sgmv_expand_slice.Kernels

/-! # Issue #2694 (Batch 6): GEMV / LoRA / Quantized-Matmul Structural Opaque-FP Triton Proofs

Purely structural (opaque floating-point payload) verification directly on the quoted
`ComputeKernel` definitions of the 10 Batch 6 GEMV / LoRA / quantized-matmul Triton rows
in `bench/tritonbench_g/`:

1. `batched_vecmat_mult` (`BatchedVecmatMult.sourceKernel` / `source`) — accepted (`GridStructural`)
2. `bgmv_shrink_kernel` (`BgmvShrinkKernelPhysical.Kernels.source`) — refused for `GridLaunchedOrdinary`
   (host launch fixes `SPLIT_K = 64` and executes cross-program `tl.atomic_add`; exact impossibility proved)
3. `dequantize_rowwise` (`DequantizeRowwise.bodyKernel`) — accepted (`GridStructural`)
4. `fp4_to_bf16` (`Fp4ToBf16.Pasted.originalKernel` / `Kernels.source`) — refused by `toAlgorithm?`
   (`"non-scalar runtime bitcast"`; exact refusal theorem proved)
5. `iv_dependent_matmul` (`IvDependentMatmulDotShape.Kernel.originalKernel` / `quotation`, all 5 schedules) — accepted (`GridStructural`)
6. `lora_expand_gemv` (`LoraExpandGemv.Pasted.originalKernel` / `Branches.source`) — accepted (`GridStructural`)
7. `matmul_dequantize_int4` (`MatmulDequantizeInt4.Source.originalKernel`) — accepted (`GridStructural`)
8. `matrix_vector_multip` (`MatrixVectorMultip.Kernels.bodyKernel` / `fromParameters`) — accepted (`GridStructural`)
9. `rms_rbe_matmul` (`RmsRbeMatmul.TypedSource.rbeKernel`) — accepted (`GridStructural`)
10. `sgmv_expand_slice` (`SgmvExpandSlice.Pasted.originalKernel` / `SgmvExpandSlice.kernel`) — accepted (`GridStructural`)

For every accepted row, this module proves directly on the quoted `ComputeKernel`:
- exact algorithm-layer projection (`ComputeKernel.toAlgorithm? = Except.ok ck.toAlgKernel`),
- ordinary whole-grid launch existence (`∃ F, Nonempty (Kernel.GridLaunchedOrdinary ...)`),
- pairwise cross-program write-footprint disjointness (`WriteFootprint.disjoint`),
- universal exterior write-frame preservation (`∀ F, ... → F.mem r o = s.mem r o`), and
- tight per-program read-domain locality (`∀ m F₁ F₂, ... → F₂.mem r o = F₁.mem r o` on
  `writes idx` whenever `m` agrees with `s.mem` on exact per-program `readDom idx`).

For the 2 refused rows (`bgmv_shrink_kernel` host `SPLIT_K = 64` atomic path, and
`fp4_to_bf16` non-scalar runtime bitcast), exact refusal / impossibility theorems are proved
directly on the quoted kernels. Zero floating-point value, rounding, NaN, or tie claims are made.
-/
namespace VeriTile.Bench.Equiv.Examples.StructuralGemvQuant1

open VeriTile.Triton

noncomputable section

set_option maxRecDepth 4096
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false
attribute [-simp] Tile.scalar_eta

@[simp] private theorem evalOp_withPrecision_gen (dtype : FloatDType) (prec : IndexComputePrecision)
    {shape : TileShape} (a : Op dtype.toTileDType shape) (s : BlockState) :
    evalOp (dtype := dtype.toTileDType) (Op.withPrecision dtype prec a) s = evalOp a s := by
  conv_lhs => unfold evalOp

@[simp] private theorem evalOp_withPrecision_real (prec : IndexComputePrecision) {shape : TileShape}
    (a : Op .real shape) (s : BlockState) :
    evalOp (dtype := .real) (Op.withPrecision .real prec a) s = evalOp a s :=
  evalOp_withPrecision_gen .real prec a s

@[simp] private theorem evalOp_withPrecision_fp16 (prec : IndexComputePrecision) {shape : TileShape}
    (a : Op .fp16 shape) (s : BlockState) :
    evalOp (dtype := .fp16) (Op.withPrecision .fp16 prec a) s = evalOp a s :=
  evalOp_withPrecision_gen .fp16 prec a s

@[simp] private theorem evalOp_withPrecision_fp32 (prec : IndexComputePrecision) {shape : TileShape}
    (a : Op .fp32 shape) (s : BlockState) :
    evalOp (dtype := .fp32) (Op.withPrecision .fp32 prec a) s = evalOp a s :=
  evalOp_withPrecision_gen .fp32 prec a s

@[simp] private theorem evalOp_withPrecision_bf16 (prec : IndexComputePrecision) {shape : TileShape}
    (a : Op .bf16 shape) (s : BlockState) :
    evalOp (dtype := .bf16) (Op.withPrecision .bf16 prec a) s = evalOp a s :=
  evalOp_withPrecision_gen .bf16 prec a s

@[simp] private theorem evalOp_withPrecision_f8e4 (prec : IndexComputePrecision) {shape : TileShape}
    (a : Op .f8e4 shape) (s : BlockState) :
    evalOp (dtype := .f8e4) (Op.withPrecision .f8e4 prec a) s = evalOp a s :=
  evalOp_withPrecision_gen .f8e4 prec a s

@[simp] private theorem evalOp_withPrecision_f8e5 (prec : IndexComputePrecision) {shape : TileShape}
    (a : Op .f8e5 shape) (s : BlockState) :
    evalOp (dtype := .f8e5) (Op.withPrecision .f8e5 prec a) s = evalOp a s :=
  evalOp_withPrecision_gen .f8e5 prec a s

@[simp] private theorem safeAt_withPrecision_gen (dtype : FloatDType) (prec : IndexComputePrecision)
    {shape : TileShape} (bounds : RegionBounds) (s : BlockState) (a : Op dtype.toTileDType shape) :
    Op.SafeAt bounds s (Op.withPrecision dtype prec a) ↔ Op.SafeAt bounds s a := by
  conv_lhs => unfold Op.SafeAt

@[simp] private theorem safeAt_withPrecision_real (prec : IndexComputePrecision) {shape : TileShape}
    (bounds : RegionBounds) (s : BlockState) (a : Op .real shape) :
    Op.SafeAt (dtype := .real) bounds s (Op.withPrecision .real prec a) ↔ Op.SafeAt bounds s a :=
  safeAt_withPrecision_gen .real prec bounds s a

@[simp] private theorem safeAt_withPrecision_fp16 (prec : IndexComputePrecision) {shape : TileShape}
    (bounds : RegionBounds) (s : BlockState) (a : Op .fp16 shape) :
    Op.SafeAt (dtype := .fp16) bounds s (Op.withPrecision .fp16 prec a) ↔ Op.SafeAt bounds s a :=
  safeAt_withPrecision_gen .fp16 prec bounds s a

@[simp] private theorem safeAt_withPrecision_fp32 (prec : IndexComputePrecision) {shape : TileShape}
    (bounds : RegionBounds) (s : BlockState) (a : Op .fp32 shape) :
    Op.SafeAt (dtype := .fp32) bounds s (Op.withPrecision .fp32 prec a) ↔ Op.SafeAt bounds s a :=
  safeAt_withPrecision_gen .fp32 prec bounds s a

@[simp] private theorem safeAt_withPrecision_bf16 (prec : IndexComputePrecision) {shape : TileShape}
    (bounds : RegionBounds) (s : BlockState) (a : Op .bf16 shape) :
    Op.SafeAt (dtype := .bf16) bounds s (Op.withPrecision .bf16 prec a) ↔ Op.SafeAt bounds s a :=
  safeAt_withPrecision_gen .bf16 prec bounds s a

@[simp] private theorem safeAt_withPrecision_f8e4 (prec : IndexComputePrecision) {shape : TileShape}
    (bounds : RegionBounds) (s : BlockState) (a : Op .f8e4 shape) :
    Op.SafeAt (dtype := .f8e4) bounds s (Op.withPrecision .f8e4 prec a) ↔ Op.SafeAt bounds s a :=
  safeAt_withPrecision_gen .f8e4 prec bounds s a

@[simp] private theorem safeAt_withPrecision_f8e5 (prec : IndexComputePrecision) {shape : TileShape}
    (bounds : RegionBounds) (s : BlockState) (a : Op .f8e5 shape) :
    Op.SafeAt (dtype := .f8e5) bounds s (Op.withPrecision .f8e5 prec a) ↔ Op.SafeAt bounds s a :=
  safeAt_withPrecision_gen .f8e5 prec bounds s a

@[simp] private theorem dropInsertedIndex_1D_0_ofNat (n : Nat) (i : TileIndex [1, n]) :
    TileShape.dropInsertedIndex [n] (0 : Fin ([n].length + 1)) 1 i = (i.2.1, PUnit.unit) := rfl

@[simp] private theorem dropInsertedIndex_1D_1_ofNat (n : Nat) (i : TileIndex [n, 1]) :
    TileShape.dropInsertedIndex [n] (1 : Fin ([n].length + 1)) 1 i = (i.1, PUnit.unit) := rfl

@[simp] private theorem dropInsertedIndex_1D_0_mk (n : Nat) (h : 0 < [n].length + 1) (i : TileIndex [1, n]) :
    TileShape.dropInsertedIndex [n] ⟨0, h⟩ 1 i = (i.2.1, PUnit.unit) := rfl

@[simp] private theorem dropInsertedIndex_1D_1_mk (n : Nat) (h : 1 < [n].length + 1) (i : TileIndex [n, 1]) :
    TileShape.dropInsertedIndex [n] ⟨1, h⟩ 1 i = (i.1, PUnit.unit) := rfl

@[simp] private theorem dropInsertedIndex_2D_0_ofNat (a b : Nat) (i : TileIndex [1, a, b]) :
    TileShape.dropInsertedIndex [a, b] (0 : Fin ([a, b].length + 1)) 1 i = (i.2.1, i.2.2.1, PUnit.unit) := rfl

@[simp] private theorem dropInsertedIndex_2D_2_mk (a b : Nat) (h : 2 < [a, b].length + 1) (i : TileIndex [a, b, 1]) :
    TileShape.dropInsertedIndex [a, b] ⟨2, h⟩ 1 i = (i.1, i.2.1, PUnit.unit) := rfl

@[simp] private theorem opt_some_bind {α β : Type _} (x : α) (f : α → Option β) :
    (some x).bind f = f x := rfl

private theorem setReg_mem (s : BlockState) (n : RegName) (dt : TileDType) (sh : TileShape)
    (v : Tile dt sh) : (s.setReg n dt sh v).mem = s.mem := rfl

@[simp] private theorem evalOp_castIntToNat_all {sh : TileShape} (a : Op .int sh) (s : BlockState) :
    evalOp (Op.castIntToNat a) s = (evalOp a s).bind (fun v => some ⟨fun i => (v.data i).toNat⟩) := by
  conv_lhs => unfold evalOp
  rfl

@[simp] private theorem evalOp_broadcast_all {d : TileDType} (sh : TileShape) (a : Op d []) (s : BlockState) :
    evalOp (Op.broadcast a sh) s = (evalOp a s).bind (fun v => some ⟨fun _ => v.data PUnit.unit⟩) := by
  conv_lhs => unfold evalOp
  rfl

@[simp] private theorem evalOp_broadcast_fp16 (sh : TileShape) (a : Op .fp16 []) (s : BlockState) :
    @evalOp .fp16 sh (@Op.broadcast .fp16 a sh) s =
      (evalOp a s).bind (fun v => some ⟨fun _ => v.data PUnit.unit⟩) :=
  evalOp_broadcast_all sh a s

@[simp] private theorem evalOp_broadcast_float (fd : FloatDType) (sh : TileShape)
    (a : Op fd.toTileDType []) (s : BlockState) :
    @evalOp fd.toTileDType sh (@Op.broadcast fd.toTileDType a sh) s =
      (evalOp a s).bind (fun v => some ⟨fun _ => v.data PUnit.unit⟩) :=
  evalOp_broadcast_all sh a s

@[simp] private theorem evalOp_dotTyped_all (da db dc : FloatDType) {m k n : Nat}
    (a : Op da.toTileDType [m, k]) (b : Op db.toTileDType [k, n]) (opts : DotOptions) (s : BlockState) :
    @evalOp dc.toTileDType [m, n] (Op.dotTyped (batch := []) da db dc a b opts) s =
      (evalOp a s).bind (fun va => (evalOp b s).bind (fun vb =>
        let product := Tile.dot [] (M := m) (K := k) (N := n)
          ⟨fun i => FloatDType.cast da .real (va.data i)⟩
          ⟨fun i => FloatDType.cast db .real (vb.data i)⟩
        some ⟨fun i => FloatDType.cast .real dc (product.data i)⟩)) := by
  change evalOp (Op.dotTyped (batch := []) da db dc a b opts) s = _
  conv_lhs => unfold evalOp
  rfl

@[simp] private theorem evalOp_dotTyped_fp32 (da db : FloatDType) {m k n : Nat}
    (a : Op da.toTileDType [m, k]) (b : Op db.toTileDType [k, n]) (opts : DotOptions) (s : BlockState) :
    @evalOp .fp32 [m, n] (Op.dotTyped (batch := []) da db .fp32 a b opts) s =
      (evalOp a s).bind (fun va => (evalOp b s).bind (fun vb =>
        let product := Tile.dot [] (M := m) (K := k) (N := n)
          ⟨fun i => FloatDType.cast da .real (va.data i)⟩
          ⟨fun i => FloatDType.cast db .real (vb.data i)⟩
        some ⟨fun i => FloatDType.cast .real .fp32 (product.data i)⟩)) :=
  evalOp_dotTyped_all da db .fp32 a b opts s

@[simp] private theorem safeAt_dotTyped_all (da db dc : FloatDType) {m k n : Nat}
    (bounds : RegionBounds) (s : BlockState)
    (a : Op da.toTileDType [m, k]) (b : Op db.toTileDType [k, n]) (opts : DotOptions) :
    @Op.SafeAt dc.toTileDType [m, n] bounds s (Op.dotTyped (batch := []) da db dc a b opts) ↔
      Op.SafeAt bounds s a ∧ Op.SafeAt bounds s b := by
  change Op.SafeAt bounds s (Op.dotTyped (batch := []) da db dc a b opts) ↔ _
  conv_lhs => unfold Op.SafeAt
  exact Iff.rfl

@[simp] private theorem safeAt_dotTyped_fp32 (da db : FloatDType) {m k n : Nat}
    (bounds : RegionBounds) (s : BlockState)
    (a : Op da.toTileDType [m, k]) (b : Op db.toTileDType [k, n]) (opts : DotOptions) :
    @Op.SafeAt .fp32 [m, n] bounds s (Op.dotTyped (batch := []) da db .fp32 a b opts) ↔
      Op.SafeAt bounds s a ∧ Op.SafeAt bounds s b :=
  safeAt_dotTyped_all da db .fp32 bounds s a b opts

@[simp] private theorem evalOp_dotAcc_real (da db : FloatDType) {m k n : Nat}
    (a : Op da.toTileDType [m, k]) (b : Op db.toTileDType [k, n]) (acc : Op .real [m, n])
    (opts : DotOptions) (s : BlockState) :
    evalOp (dtype := .real) (Op.dotAcc (batch := []) da db .real a b acc opts) s =
      (evalOp a s).bind (fun va => (evalOp b s).bind (fun vb => (evalOp acc s).bind (fun vc =>
        let product := Tile.dot [] (M := m) (K := k) (N := n)
          ⟨fun i => FloatDType.cast da .real (va.data i)⟩
          ⟨fun i => FloatDType.cast db .real (vb.data i)⟩
        some ⟨fun i => FloatDType.cast .real .real
          (WithBot.realAdd (product.data i) (FloatDType.cast .real .real (vc.data i)))⟩))) := by
  conv_lhs => unfold evalOp
  rfl

@[simp] private theorem evalOp_dotAcc_fp16_real {m k n : Nat}
    (a : Op .fp16 [m, k]) (b : Op .fp16 [k, n]) (acc : Op .real [m, n])
    (opts : DotOptions) (s : BlockState) :
    @evalOp .real [m, n] (Op.dotAcc (batch := []) .fp16 .fp16 .real a b acc opts) s =
      (evalOp a s).bind (fun va => (evalOp b s).bind (fun vb => (evalOp acc s).bind (fun vc =>
        let product := Tile.dot [] (M := m) (K := k) (N := n)
          ⟨fun i => FloatDType.cast .fp16 .real (va.data i)⟩
          ⟨fun i => FloatDType.cast .fp16 .real (vb.data i)⟩
        some ⟨fun i => FloatDType.cast .real .real
          (WithBot.realAdd (product.data i) (FloatDType.cast .real .real (vc.data i)))⟩))) :=
  evalOp_dotAcc_real .fp16 .fp16 a b acc opts s

@[simp] private theorem evalOp_dotAcc_bf16_real {m k n : Nat}
    (a : Op .bf16 [m, k]) (b : Op .bf16 [k, n]) (acc : Op .real [m, n])
    (opts : DotOptions) (s : BlockState) :
    @evalOp .real [m, n] (Op.dotAcc (batch := []) .bf16 .bf16 .real a b acc opts) s =
      (evalOp a s).bind (fun va => (evalOp b s).bind (fun vb => (evalOp acc s).bind (fun vc =>
        let product := Tile.dot [] (M := m) (K := k) (N := n)
          ⟨fun i => FloatDType.cast .bf16 .real (va.data i)⟩
          ⟨fun i => FloatDType.cast .bf16 .real (vb.data i)⟩
        some ⟨fun i => FloatDType.cast .real .real
          (WithBot.realAdd (product.data i) (FloatDType.cast .real .real (vc.data i)))⟩))) :=
  evalOp_dotAcc_real .bf16 .bf16 a b acc opts s

@[simp] private theorem safeAt_dotAcc_all (da db dc : FloatDType) {m k n : Nat}
    (bounds : RegionBounds) (s : BlockState)
    (a : Op da.toTileDType [m, k]) (b : Op db.toTileDType [k, n]) (acc : Op dc.toTileDType [m, n])
    (opts : DotOptions) :
    Op.SafeAt (dtype := dc.toTileDType) bounds s (Op.dotAcc (batch := []) da db dc a b acc opts) ↔
      Op.SafeAt bounds s a ∧ Op.SafeAt bounds s b ∧ Op.SafeAt bounds s acc := by
  conv_lhs => unfold Op.SafeAt
  exact Iff.rfl

@[simp] private theorem safeAt_dotAcc_real (da db : FloatDType) {m k n : Nat}
    (bounds : RegionBounds) (s : BlockState)
    (a : Op da.toTileDType [m, k]) (b : Op db.toTileDType [k, n]) (acc : Op .real [m, n])
    (opts : DotOptions) :
    Op.SafeAt (dtype := .real) bounds s (Op.dotAcc (batch := []) da db .real a b acc opts) ↔
      Op.SafeAt bounds s a ∧ Op.SafeAt bounds s b ∧ Op.SafeAt bounds s acc :=
  safeAt_dotAcc_all da db .real bounds s a b acc opts

@[simp] private theorem safeAt_dotAcc_fp16_real {m k n : Nat}
    (bounds : RegionBounds) (s : BlockState)
    (a : Op .fp16 [m, k]) (b : Op .fp16 [k, n]) (acc : Op .real [m, n])
    (opts : DotOptions) :
    @Op.SafeAt .real [m, n] bounds s (Op.dotAcc (batch := []) .fp16 .fp16 .real a b acc opts) ↔
      Op.SafeAt bounds s a ∧ Op.SafeAt bounds s b ∧ Op.SafeAt bounds s acc :=
  safeAt_dotAcc_real .fp16 .fp16 bounds s a b acc opts

@[simp] private theorem safeAt_dotAcc_bf16_real {m k n : Nat}
    (bounds : RegionBounds) (s : BlockState)
    (a : Op .bf16 [m, k]) (b : Op .bf16 [k, n]) (acc : Op .real [m, n])
    (opts : DotOptions) :
    @Op.SafeAt .real [m, n] bounds s (Op.dotAcc (batch := []) .bf16 .bf16 .real a b acc opts) ↔
      Op.SafeAt bounds s a ∧ Op.SafeAt bounds s b ∧ Op.SafeAt bounds s acc :=
  safeAt_dotAcc_real .bf16 .bf16 bounds s a b acc opts

@[simp] private theorem eval_ed1D_0_ofNat {d : TileDType} {n : Nat} (a : Op d [n]) (s : BlockState) :
    @evalOp d [1, n] (@Op.expandDim d [n] (0 : Fin ([n].length + 1)) a) s =
      (evalOp a s).bind (fun v => some (Tile.expandDim (shape := [n]) (0 : Fin ([n].length + 1)) v : Tile d [1, n])) := by
  change evalOp (.expandDim (0 : Fin ([n].length + 1)) a) s = _; simp [evalOp]

@[simp] private theorem eval_ed1D_1_ofNat {d : TileDType} {n : Nat} (a : Op d [n]) (s : BlockState) :
    @evalOp d [n, 1] (@Op.expandDim d [n] (1 : Fin ([n].length + 1)) a) s =
      (evalOp a s).bind (fun v => some (Tile.expandDim (shape := [n]) (1 : Fin ([n].length + 1)) v : Tile d [n, 1])) := by
  change evalOp (.expandDim (1 : Fin ([n].length + 1)) a) s = _; simp [evalOp]

@[simp] private theorem eval_ed1D_0_fin2 {d : TileDType} {n : Nat} (a : Op d [n]) (s : BlockState) :
    @evalOp d [1, n] (@Op.expandDim d [n] (0 : Fin 2) a) s =
      (evalOp a s).bind (fun v => some (Tile.expandDim (shape := [n]) (0 : Fin 2) v : Tile d [1, n])) :=
  eval_ed1D_0_ofNat a s

@[simp] private theorem eval_ed1D_1_fin2 {d : TileDType} {n : Nat} (a : Op d [n]) (s : BlockState) :
    @evalOp d [n, 1] (@Op.expandDim d [n] (1 : Fin 2) a) s =
      (evalOp a s).bind (fun v => some (Tile.expandDim (shape := [n]) (1 : Fin 2) v : Tile d [n, 1])) :=
  eval_ed1D_1_ofNat a s

@[simp] private theorem eval_ed1D_0_mk {d : TileDType} {n : Nat} (h : 0 < [n].length + 1)
    (a : Op d [n]) (s : BlockState) :
    @evalOp d [1, n] (@Op.expandDim d [n] ⟨0, h⟩ a) s =
      (evalOp a s).bind (fun v => some (Tile.expandDim (shape := [n]) ⟨0, h⟩ v : Tile d [1, n])) := by
  change evalOp (.expandDim ⟨0, h⟩ a) s = _; simp [evalOp]

@[simp] private theorem eval_ed1D_1_mk {d : TileDType} {n : Nat} (h : 1 < [n].length + 1)
    (a : Op d [n]) (s : BlockState) :
    @evalOp d [n, 1] (@Op.expandDim d [n] ⟨1, h⟩ a) s =
      (evalOp a s).bind (fun v => some (Tile.expandDim (shape := [n]) ⟨1, h⟩ v : Tile d [n, 1])) := by
  change evalOp (.expandDim ⟨1, h⟩ a) s = _; simp [evalOp]

@[simp] private theorem eval_ed2D_0_ofNat {d : TileDType} {a b : Nat} (e : Op d [a, b]) (s : BlockState) :
    @evalOp d [1, a, b] (@Op.expandDim d [a, b] (0 : Fin ([a, b].length + 1)) e) s =
      (evalOp e s).bind (fun v => some (Tile.expandDim (shape := [a, b]) (0 : Fin ([a, b].length + 1)) v : Tile d [1, a, b])) := by
  change evalOp (.expandDim (0 : Fin ([a, b].length + 1)) e) s = _; simp [evalOp]

@[simp] private theorem eval_ed2D_2_mk {d : TileDType} {a b : Nat} (h : 2 < [a, b].length + 1)
    (e : Op d [a, b]) (s : BlockState) :
    @evalOp d [a, b, 1] (@Op.expandDim d [a, b] ⟨2, h⟩ e) s =
      (evalOp e s).bind (fun v => some (Tile.expandDim (shape := [a, b]) ⟨2, h⟩ v : Tile d [a, b, 1])) := by
  change evalOp (.expandDim ⟨2, h⟩ e) s = _; simp [evalOp]

@[simp] private theorem eval_ed2D_2_mk_ins0 {d : TileDType} {n : Nat}
    (h : 2 < (TileShape.insertAxis [n] (0 : Fin ([n].length + 1)) 1).length + 1)
    (e : Op d (TileShape.insertAxis [n] (0 : Fin ([n].length + 1)) 1)) (s : BlockState) :
    @evalOp d [1, n, 1] (@Op.expandDim d (TileShape.insertAxis [n] (0 : Fin ([n].length + 1)) 1) ⟨2, h⟩ e) s =
      (evalOp e s).bind (fun v => some (Tile.expandDim (shape := [1, n]) ⟨2, by simp⟩ v : Tile d [1, n, 1])) := by
  change evalOp (.expandDim ⟨2, h⟩ e) s = _; simp [evalOp]; rfl

@[simp] private theorem eval_ed2D_2_mk_ins1 {d : TileDType} {n : Nat}
    (h : 2 < (TileShape.insertAxis [n] (1 : Fin ([n].length + 1)) 1).length + 1)
    (e : Op d (TileShape.insertAxis [n] (1 : Fin ([n].length + 1)) 1)) (s : BlockState) :
    @evalOp d [n, 1, 1] (@Op.expandDim d (TileShape.insertAxis [n] (1 : Fin ([n].length + 1)) 1) ⟨2, h⟩ e) s =
      (evalOp e s).bind (fun v => some (Tile.expandDim (shape := [n, 1]) ⟨2, by simp⟩ v : Tile d [n, 1, 1])) := by
  change evalOp (.expandDim ⟨2, h⟩ e) s = _; simp [evalOp]; rfl

@[simp] private theorem eval_ed2D_0_ofNat_ins0 {d : TileDType} {n : Nat}
    (e : Op d (TileShape.insertAxis [n] (0 : Fin ([n].length + 1)) 1)) (s : BlockState) :
    @evalOp d [1, 1, n] (@Op.expandDim d (TileShape.insertAxis [n] (0 : Fin ([n].length + 1)) 1) (0 : Fin ((TileShape.insertAxis [n] (0 : Fin ([n].length + 1)) 1).length + 1)) e) s =
      (evalOp e s).bind (fun v => some (Tile.expandDim (shape := [1, n]) (0 : Fin ([1, n].length + 1)) v : Tile d [1, 1, n])) := by
  change evalOp (.expandDim (0 : Fin ([1, n].length + 1)) e) s = _; simp [evalOp]; rfl

@[simp] private theorem safe_ed1D_0_ofNat {d : TileDType} {n : Nat} (bounds : RegionBounds) (s : BlockState) (a : Op d [n]) :
    @Op.SafeAt d [1, n] bounds s (@Op.expandDim d [n] (0 : Fin ([n].length + 1)) a) ↔ Op.SafeAt bounds s a := by
  change Op.SafeAt bounds s (.expandDim (0 : Fin ([n].length + 1)) a) ↔ _; conv_lhs => unfold Op.SafeAt

@[simp] private theorem safe_ed1D_1_ofNat {d : TileDType} {n : Nat} (bounds : RegionBounds) (s : BlockState) (a : Op d [n]) :
    @Op.SafeAt d [n, 1] bounds s (@Op.expandDim d [n] (1 : Fin ([n].length + 1)) a) ↔ Op.SafeAt bounds s a := by
  change Op.SafeAt bounds s (.expandDim (1 : Fin ([n].length + 1)) a) ↔ _; conv_lhs => unfold Op.SafeAt

@[simp] private theorem safe_ed1D_0_mk {d : TileDType} {n : Nat} (h : 0 < [n].length + 1)
    (bounds : RegionBounds) (s : BlockState) (a : Op d [n]) :
    @Op.SafeAt d [1, n] bounds s (@Op.expandDim d [n] ⟨0, h⟩ a) ↔ Op.SafeAt bounds s a := by
  change Op.SafeAt bounds s (.expandDim ⟨0, h⟩ a) ↔ _; conv_lhs => unfold Op.SafeAt

@[simp] private theorem safe_ed1D_1_mk {d : TileDType} {n : Nat} (h : 1 < [n].length + 1)
    (bounds : RegionBounds) (s : BlockState) (a : Op d [n]) :
    @Op.SafeAt d [n, 1] bounds s (@Op.expandDim d [n] ⟨1, h⟩ a) ↔ Op.SafeAt bounds s a := by
  change Op.SafeAt bounds s (.expandDim ⟨1, h⟩ a) ↔ _; conv_lhs => unfold Op.SafeAt

@[simp] private theorem safe_ed2D_0_ofNat {d : TileDType} {a b : Nat} (bounds : RegionBounds) (s : BlockState) (e : Op d [a, b]) :
    @Op.SafeAt d [1, a, b] bounds s (@Op.expandDim d [a, b] (0 : Fin ([a, b].length + 1)) e) ↔ Op.SafeAt bounds s e := by
  change Op.SafeAt bounds s (.expandDim (0 : Fin ([a, b].length + 1)) e) ↔ _; conv_lhs => unfold Op.SafeAt

@[simp] private theorem safe_ed2D_2_mk {d : TileDType} {a b : Nat} (h : 2 < [a, b].length + 1)
    (bounds : RegionBounds) (s : BlockState) (e : Op d [a, b]) :
    @Op.SafeAt d [a, b, 1] bounds s (@Op.expandDim d [a, b] ⟨2, h⟩ e) ↔ Op.SafeAt bounds s e := by
  change Op.SafeAt bounds s (.expandDim ⟨2, h⟩ e) ↔ _; conv_lhs => unfold Op.SafeAt

@[simp] private theorem safe_ed2D_2_mk_ins0 {d : TileDType} {n : Nat}
    (h : 2 < (TileShape.insertAxis [n] (0 : Fin ([n].length + 1)) 1).length + 1)
    (bounds : RegionBounds) (s : BlockState)
    (e : Op d (TileShape.insertAxis [n] (0 : Fin ([n].length + 1)) 1)) :
    @Op.SafeAt d [1, n, 1] bounds s (@Op.expandDim d (TileShape.insertAxis [n] (0 : Fin ([n].length + 1)) 1) ⟨2, h⟩ e) ↔
      Op.SafeAt bounds s e := by
  change Op.SafeAt bounds s (.expandDim ⟨2, h⟩ e) ↔ _; conv_lhs => unfold Op.SafeAt

@[simp] private theorem safe_ed2D_2_mk_ins1 {d : TileDType} {n : Nat}
    (h : 2 < (TileShape.insertAxis [n] (1 : Fin ([n].length + 1)) 1).length + 1)
    (bounds : RegionBounds) (s : BlockState)
    (e : Op d (TileShape.insertAxis [n] (1 : Fin ([n].length + 1)) 1)) :
    @Op.SafeAt d [n, 1, 1] bounds s (@Op.expandDim d (TileShape.insertAxis [n] (1 : Fin ([n].length + 1)) 1) ⟨2, h⟩ e) ↔
      Op.SafeAt bounds s e := by
  change Op.SafeAt bounds s (.expandDim ⟨2, h⟩ e) ↔ _; conv_lhs => unfold Op.SafeAt

@[simp] private theorem safe_ed2D_0_ofNat_ins0 {d : TileDType} {n : Nat}
    (bounds : RegionBounds) (s : BlockState)
    (e : Op d (TileShape.insertAxis [n] (0 : Fin ([n].length + 1)) 1)) :
    @Op.SafeAt d [1, 1, n] bounds s
      (@Op.expandDim d (TileShape.insertAxis [n] (0 : Fin ([n].length + 1)) 1)
        (0 : Fin ((TileShape.insertAxis [n] (0 : Fin ([n].length + 1)) 1).length + 1)) e) ↔
      Op.SafeAt bounds s e := by
  change Op.SafeAt bounds s (.expandDim (0 : Fin ([1, n].length + 1)) e) ↔ _; conv_lhs => unfold Op.SafeAt
  exact Iff.rfl

@[simp] private theorem eval_rsum_2D_1_ofNat {a b : Nat} (e : Op .real [a, b]) (s : BlockState) :
    @evalOp .real [a] (@Op.reduceSum [a, b] (1 : Fin ([a, b].length)) Bool.false e) s =
      (evalOp e s).bind (fun v => some (Tile.reduceSum (shape := [a, b]) (1 : Fin ([a, b].length)) Bool.false v : Tile .real [a])) := by
  change evalOp (.reduceSum (1 : Fin ([a, b].length)) Bool.false e) s = _; conv_lhs => unfold evalOp
  rfl

@[simp] private theorem eval_rsum_2D_1_mk {a b : Nat} (h : 1 < [a, b].length) (e : Op .real [a, b]) (s : BlockState) :
    @evalOp .real [a] (@Op.reduceSum [a, b] ⟨1, h⟩ Bool.false e) s =
      (evalOp e s).bind (fun v => some (Tile.reduceSum (shape := [a, b]) ⟨1, h⟩ Bool.false v : Tile .real [a])) := by
  change evalOp (.reduceSum ⟨1, h⟩ Bool.false e) s = _; conv_lhs => unfold evalOp
  rfl

@[simp] private theorem safe_rsum_2D_1_ofNat {a b : Nat} (bounds : RegionBounds) (s : BlockState) (e : Op .real [a, b]) :
    @Op.SafeAt .real [a] bounds s (@Op.reduceSum [a, b] (1 : Fin ([a, b].length)) Bool.false e) ↔ Op.SafeAt bounds s e := by
  change Op.SafeAt bounds s (.reduceSum (1 : Fin ([a, b].length)) Bool.false e) ↔ _; conv_lhs => unfold Op.SafeAt

@[simp] private theorem safe_rsum_2D_1_mk {a b : Nat} (h : 1 < [a, b].length) (bounds : RegionBounds) (s : BlockState) (e : Op .real [a, b]) :
    @Op.SafeAt .real [a] bounds s (@Op.reduceSum [a, b] ⟨1, h⟩ Bool.false e) ↔ Op.SafeAt bounds s e := by
  change Op.SafeAt bounds s (.reduceSum ⟨1, h⟩ Bool.false e) ↔ _; conv_lhs => unfold Op.SafeAt

@[simp] private theorem eval_rsumT_3D_2_ofNat (dtype : FloatDType) {a b c : Nat}
    (e : Op dtype.toTileDType [a, b, c]) (s : BlockState) :
    @evalOp dtype.toTileDType [a, b] (@Op.reduceSumTyped [a, b, c] dtype (2 : Fin ([a, b, c].length)) Bool.false e) s =
      (evalOp e s).bind (fun v => some (Tile.reduceSumTyped dtype (shape := [a, b, c]) (2 : Fin ([a, b, c].length)) Bool.false v : Tile dtype.toTileDType [a, b])) := by
  change evalOp (.reduceSumTyped dtype (2 : Fin ([a, b, c].length)) Bool.false e) s = _; conv_lhs => unfold evalOp
  rfl

@[simp] private theorem safe_rsumT_3D_2_ofNat (dtype : FloatDType) {a b c : Nat}
    (bounds : RegionBounds) (s : BlockState) (e : Op dtype.toTileDType [a, b, c]) :
    @Op.SafeAt dtype.toTileDType [a, b] bounds s (@Op.reduceSumTyped [a, b, c] dtype (2 : Fin ([a, b, c].length)) Bool.false e) ↔ Op.SafeAt bounds s e := by
  change Op.SafeAt bounds s (.reduceSumTyped dtype (2 : Fin ([a, b, c].length)) Bool.false e) ↔ _; conv_lhs => unfold Op.SafeAt

@[simp] private theorem eval_rsumT_2D_1_mk (dtype : FloatDType) {a b : Nat} (h : 1 < [a, b].length)
    (e : Op dtype.toTileDType [a, b]) (s : BlockState) :
    @evalOp dtype.toTileDType [a] (@Op.reduceSumTyped [a, b] dtype ⟨1, h⟩ Bool.false e) s =
      (evalOp e s).bind (fun v => some (Tile.reduceSumTyped dtype (shape := [a, b]) ⟨1, h⟩ Bool.false v : Tile dtype.toTileDType [a])) := by
  change evalOp (.reduceSumTyped dtype ⟨1, h⟩ Bool.false e) s = _; conv_lhs => unfold evalOp
  rfl

@[simp] private theorem safe_rsumT_2D_1_mk (dtype : FloatDType) {a b : Nat} (h : 1 < [a, b].length)
    (bounds : RegionBounds) (s : BlockState) (e : Op dtype.toTileDType [a, b]) :
    @Op.SafeAt dtype.toTileDType [a] bounds s (@Op.reduceSumTyped [a, b] dtype ⟨1, h⟩ Bool.false e) ↔ Op.SafeAt bounds s e := by
  change Op.SafeAt bounds s (.reduceSumTyped dtype ⟨1, h⟩ Bool.false e) ↔ _; conv_lhs => unfold Op.SafeAt

@[simp] private theorem eval_rsumT_3D_2_fp32 {a b c : Nat}
    (e : Op .fp32 [a, b, c]) (s : BlockState) :
    @evalOp .fp32 [a, b] (@Op.reduceSumTyped [a, b, c] .fp32 (2 : Fin ([a, b, c].length)) Bool.false e) s =
      (evalOp e s).bind (fun v => some (Tile.reduceSumTyped .fp32 (shape := [a, b, c]) (2 : Fin ([a, b, c].length)) Bool.false v : Tile .fp32 [a, b])) :=
  eval_rsumT_3D_2_ofNat .fp32 e s

@[simp] private theorem safe_rsumT_3D_2_fp32 {a b c : Nat}
    (bounds : RegionBounds) (s : BlockState) (e : Op .fp32 [a, b, c]) :
    @Op.SafeAt .fp32 [a, b] bounds s (@Op.reduceSumTyped [a, b, c] .fp32 (2 : Fin ([a, b, c].length)) Bool.false e) ↔ Op.SafeAt bounds s e :=
  safe_rsumT_3D_2_ofNat .fp32 bounds s e

@[simp] private theorem eval_rsumT_2D_1_ofNat (dtype : FloatDType) {a b : Nat}
    (e : Op dtype.toTileDType [a, b]) (s : BlockState) :
    @evalOp dtype.toTileDType [a] (@Op.reduceSumTyped [a, b] dtype (1 : Fin ([a, b].length)) Bool.false e) s =
      (evalOp e s).bind (fun v => some (Tile.reduceSumTyped dtype (shape := [a, b]) (1 : Fin ([a, b].length)) Bool.false v : Tile dtype.toTileDType [a])) := by
  change evalOp (.reduceSumTyped dtype (1 : Fin ([a, b].length)) Bool.false e) s = _; conv_lhs => unfold evalOp
  rfl

@[simp] private theorem eval_rsumT_2D_1_ofNat_fp16 {a b : Nat} (e : Op .fp16 [a, b]) (s : BlockState) :
    @evalOp .fp16 [a] (@Op.reduceSumTyped [a, b] .fp16 (1 : Fin ([a, b].length)) Bool.false e) s =
      (evalOp e s).bind (fun v => some (Tile.reduceSumTyped .fp16 (shape := [a, b]) (1 : Fin ([a, b].length)) Bool.false v : Tile .fp16 [a])) :=
  eval_rsumT_2D_1_ofNat .fp16 e s

@[simp] private theorem eval_rsumT_2D_1_ofNat_bf16 {a b : Nat} (e : Op .bf16 [a, b]) (s : BlockState) :
    @evalOp .bf16 [a] (@Op.reduceSumTyped [a, b] .bf16 (1 : Fin ([a, b].length)) Bool.false e) s =
      (evalOp e s).bind (fun v => some (Tile.reduceSumTyped .bf16 (shape := [a, b]) (1 : Fin ([a, b].length)) Bool.false v : Tile .bf16 [a])) :=
  eval_rsumT_2D_1_ofNat .bf16 e s

@[simp] private theorem eval_rsumT_2D_1_ofNat_fp32 {a b : Nat} (e : Op .fp32 [a, b]) (s : BlockState) :
    @evalOp .fp32 [a] (@Op.reduceSumTyped [a, b] .fp32 (1 : Fin ([a, b].length)) Bool.false e) s =
      (evalOp e s).bind (fun v => some (Tile.reduceSumTyped .fp32 (shape := [a, b]) (1 : Fin ([a, b].length)) Bool.false v : Tile .fp32 [a])) :=
  eval_rsumT_2D_1_ofNat .fp32 e s

@[simp] private theorem eval_rsumT_2D_1_ofNat_real {a b : Nat} (e : Op .real [a, b]) (s : BlockState) :
    @evalOp .real [a] (@Op.reduceSumTyped [a, b] .real (1 : Fin ([a, b].length)) Bool.false e) s =
      (evalOp e s).bind (fun v => some (Tile.reduceSumTyped .real (shape := [a, b]) (1 : Fin ([a, b].length)) Bool.false v : Tile .real [a])) :=
  eval_rsumT_2D_1_ofNat .real e s

@[simp] private theorem eval_rsumT_2D_1_fin2_fp16 {a b : Nat} (e : Op .fp16 [a, b]) (s : BlockState) :
    @evalOp .fp16 [a] (@Op.reduceSumTyped [a, b] .fp16 (1 : Fin 2) Bool.false e) s =
      (evalOp e s).bind (fun v => some (Tile.reduceSumTyped .fp16 (shape := [a, b]) (1 : Fin 2) Bool.false v : Tile .fp16 [a])) :=
  eval_rsumT_2D_1_ofNat .fp16 e s

@[simp] private theorem eval_rsumT_2D_1_fin2_bf16 {a b : Nat} (e : Op .bf16 [a, b]) (s : BlockState) :
    @evalOp .bf16 [a] (@Op.reduceSumTyped [a, b] .bf16 (1 : Fin 2) Bool.false e) s =
      (evalOp e s).bind (fun v => some (Tile.reduceSumTyped .bf16 (shape := [a, b]) (1 : Fin 2) Bool.false v : Tile .bf16 [a])) :=
  eval_rsumT_2D_1_ofNat .bf16 e s

@[simp] private theorem eval_rsumT_2D_1_fin2_fp32 {a b : Nat} (e : Op .fp32 [a, b]) (s : BlockState) :
    @evalOp .fp32 [a] (@Op.reduceSumTyped [a, b] .fp32 (1 : Fin 2) Bool.false e) s =
      (evalOp e s).bind (fun v => some (Tile.reduceSumTyped .fp32 (shape := [a, b]) (1 : Fin 2) Bool.false v : Tile .fp32 [a])) :=
  eval_rsumT_2D_1_ofNat .fp32 e s

@[simp] private theorem eval_rsumT_2D_1_fin2_real {a b : Nat} (e : Op .real [a, b]) (s : BlockState) :
    @evalOp .real [a] (@Op.reduceSumTyped [a, b] .real (1 : Fin 2) Bool.false e) s =
      (evalOp e s).bind (fun v => some (Tile.reduceSumTyped .real (shape := [a, b]) (1 : Fin 2) Bool.false v : Tile .real [a])) :=
  eval_rsumT_2D_1_ofNat .real e s

@[simp] private theorem eval_rsumT_2D_1_mk_fp16 {a b : Nat} (h : 1 < [a, b].length) (e : Op .fp16 [a, b]) (s : BlockState) :
    @evalOp .fp16 [a] (@Op.reduceSumTyped [a, b] .fp16 ⟨1, h⟩ Bool.false e) s =
      (evalOp e s).bind (fun v => some (Tile.reduceSumTyped .fp16 (shape := [a, b]) ⟨1, h⟩ Bool.false v : Tile .fp16 [a])) :=
  eval_rsumT_2D_1_mk .fp16 h e s

@[simp] private theorem eval_rsumT_2D_1_mk_bf16 {a b : Nat} (h : 1 < [a, b].length) (e : Op .bf16 [a, b]) (s : BlockState) :
    @evalOp .bf16 [a] (@Op.reduceSumTyped [a, b] .bf16 ⟨1, h⟩ Bool.false e) s =
      (evalOp e s).bind (fun v => some (Tile.reduceSumTyped .bf16 (shape := [a, b]) ⟨1, h⟩ Bool.false v : Tile .bf16 [a])) :=
  eval_rsumT_2D_1_mk .bf16 h e s

@[simp] private theorem safe_rsumT_2D_1_ofNat (dtype : FloatDType) {a b : Nat}
    (bounds : RegionBounds) (s : BlockState) (e : Op dtype.toTileDType [a, b]) :
    @Op.SafeAt dtype.toTileDType [a] bounds s (@Op.reduceSumTyped [a, b] dtype (1 : Fin ([a, b].length)) Bool.false e) ↔ Op.SafeAt bounds s e := by
  change Op.SafeAt bounds s (.reduceSumTyped dtype (1 : Fin ([a, b].length)) Bool.false e) ↔ _; conv_lhs => unfold Op.SafeAt

@[simp] private theorem safe_rsumT_2D_1_ofNat_fp16 {a b : Nat} (bounds : RegionBounds) (s : BlockState) (e : Op .fp16 [a, b]) :
    @Op.SafeAt .fp16 [a] bounds s (@Op.reduceSumTyped [a, b] .fp16 (1 : Fin ([a, b].length)) Bool.false e) ↔ Op.SafeAt bounds s e :=
  safe_rsumT_2D_1_ofNat .fp16 bounds s e

@[simp] private theorem safe_rsumT_2D_1_ofNat_bf16 {a b : Nat} (bounds : RegionBounds) (s : BlockState) (e : Op .bf16 [a, b]) :
    @Op.SafeAt .bf16 [a] bounds s (@Op.reduceSumTyped [a, b] .bf16 (1 : Fin ([a, b].length)) Bool.false e) ↔ Op.SafeAt bounds s e :=
  safe_rsumT_2D_1_ofNat .bf16 bounds s e

@[simp] private theorem safe_rsumT_2D_1_ofNat_fp32 {a b : Nat} (bounds : RegionBounds) (s : BlockState) (e : Op .fp32 [a, b]) :
    @Op.SafeAt .fp32 [a] bounds s (@Op.reduceSumTyped [a, b] .fp32 (1 : Fin ([a, b].length)) Bool.false e) ↔ Op.SafeAt bounds s e :=
  safe_rsumT_2D_1_ofNat .fp32 bounds s e

@[simp] private theorem safe_rsumT_2D_1_ofNat_real {a b : Nat} (bounds : RegionBounds) (s : BlockState) (e : Op .real [a, b]) :
    @Op.SafeAt .real [a] bounds s (@Op.reduceSumTyped [a, b] .real (1 : Fin ([a, b].length)) Bool.false e) ↔ Op.SafeAt bounds s e :=
  safe_rsumT_2D_1_ofNat .real bounds s e

@[simp] private theorem safe_rsumT_2D_1_fin2_fp16 {a b : Nat} (bounds : RegionBounds) (s : BlockState) (e : Op .fp16 [a, b]) :
    @Op.SafeAt .fp16 [a] bounds s (@Op.reduceSumTyped [a, b] .fp16 (1 : Fin 2) Bool.false e) ↔ Op.SafeAt bounds s e :=
  safe_rsumT_2D_1_ofNat .fp16 bounds s e

@[simp] private theorem safe_rsumT_2D_1_fin2_bf16 {a b : Nat} (bounds : RegionBounds) (s : BlockState) (e : Op .bf16 [a, b]) :
    @Op.SafeAt .bf16 [a] bounds s (@Op.reduceSumTyped [a, b] .bf16 (1 : Fin 2) Bool.false e) ↔ Op.SafeAt bounds s e :=
  safe_rsumT_2D_1_ofNat .bf16 bounds s e

@[simp] private theorem safe_rsumT_2D_1_fin2_fp32 {a b : Nat} (bounds : RegionBounds) (s : BlockState) (e : Op .fp32 [a, b]) :
    @Op.SafeAt .fp32 [a] bounds s (@Op.reduceSumTyped [a, b] .fp32 (1 : Fin 2) Bool.false e) ↔ Op.SafeAt bounds s e :=
  safe_rsumT_2D_1_ofNat .fp32 bounds s e

@[simp] private theorem safe_rsumT_2D_1_fin2_real {a b : Nat} (bounds : RegionBounds) (s : BlockState) (e : Op .real [a, b]) :
    @Op.SafeAt .real [a] bounds s (@Op.reduceSumTyped [a, b] .real (1 : Fin 2) Bool.false e) ↔ Op.SafeAt bounds s e :=
  safe_rsumT_2D_1_ofNat .real bounds s e

@[simp] private theorem safe_rsumT_2D_1_mk_fp16 {a b : Nat} (h : 1 < [a, b].length) (bounds : RegionBounds) (s : BlockState) (e : Op .fp16 [a, b]) :
    @Op.SafeAt .fp16 [a] bounds s (@Op.reduceSumTyped [a, b] .fp16 ⟨1, h⟩ Bool.false e) ↔ Op.SafeAt bounds s e :=
  safe_rsumT_2D_1_mk .fp16 h bounds s e

@[simp] private theorem safe_rsumT_2D_1_mk_bf16 {a b : Nat} (h : 1 < [a, b].length) (bounds : RegionBounds) (s : BlockState) (e : Op .bf16 [a, b]) :
    @Op.SafeAt .bf16 [a] bounds s (@Op.reduceSumTyped [a, b] .bf16 ⟨1, h⟩ Bool.false e) ↔ Op.SafeAt bounds s e :=
  safe_rsumT_2D_1_mk .bf16 h bounds s e

@[simp] private theorem evalOp_expandDim_all {dtype : TileDType} {shape : TileShape}
    (ax : Fin (shape.length + 1)) (a : Op dtype shape) (s : BlockState) :
    evalOp (Op.expandDim ax a) s =
      (evalOp a s).bind (fun v => some (Tile.expandDim ax v)) := by
  conv_lhs => unfold evalOp
  rfl

@[simp] private theorem safeAt_expandDim_all {dtype : TileDType} {shape : TileShape}
    (bounds : RegionBounds) (s : BlockState) (ax : Fin (shape.length + 1)) (a : Op dtype shape) :
    Op.SafeAt bounds s (Op.expandDim ax a) ↔ Op.SafeAt bounds s a := by
  conv_lhs => unfold Op.SafeAt

@[simp] private theorem evalOp_reduceSum_all {shape : TileShape}
    (ax : Fin shape.length) (keepDims : Bool) (e : Op .real shape) (s : BlockState) :
    evalOp (Op.reduceSum ax keepDims e) s =
      (evalOp e s).bind (fun v => some (Tile.reduceSum ax keepDims v)) := by
  conv_lhs => unfold evalOp
  rfl

@[simp] private theorem safeAt_reduceSum_all {shape : TileShape}
    (bounds : RegionBounds) (s : BlockState) (ax : Fin shape.length) (keepDims : Bool)
    (e : Op .real shape) :
    Op.SafeAt bounds s (Op.reduceSum ax keepDims e) ↔ Op.SafeAt bounds s e := by
  conv_lhs => unfold Op.SafeAt

@[simp] private theorem evalOp_reduceSumTyped_all (dtype : FloatDType) {shape : TileShape}
    (ax : Fin shape.length) (keepDims : Bool) (e : Op dtype.toTileDType shape) (s : BlockState) :
    evalOp (Op.reduceSumTyped dtype ax keepDims e) s =
      (evalOp e s).bind (fun v => some (Tile.reduceSumTyped dtype ax keepDims v)) := by
  conv_lhs => unfold evalOp
  rfl

@[simp] private theorem safeAt_reduceSumTyped_all (dtype : FloatDType) {shape : TileShape}
    (bounds : RegionBounds) (s : BlockState) (ax : Fin shape.length) (keepDims : Bool)
    (e : Op dtype.toTileDType shape) :
    Op.SafeAt bounds s (Op.reduceSumTyped dtype ax keepDims e) ↔ Op.SafeAt bounds s e := by
  conv_lhs => unfold Op.SafeAt

@[simp] private theorem evalOp_expandDim_1D_1 {dtype : TileDType} {n : Nat}
    (a : Op dtype [n]) (s : BlockState) :
    evalOp (shape := [n, 1]) (Op.expandDim (shape := [n]) (1 : Fin 2) a) s =
      (evalOp a s).bind (fun v => some (Tile.expandDim (shape := [n]) (1 : Fin 2) v)) := by
  conv_lhs => unfold evalOp
  rfl

@[simp] private theorem evalOp_expandDim_1D_0 {dtype : TileDType} {n : Nat}
    (a : Op dtype [n]) (s : BlockState) :
    evalOp (shape := [1, n]) (Op.expandDim (shape := [n]) (0 : Fin 2) a) s =
      (evalOp a s).bind (fun v => some (Tile.expandDim (shape := [n]) (0 : Fin 2) v)) := by
  conv_lhs => unfold evalOp
  rfl

@[simp] private theorem evalOp_expandDim_2D_0 {dtype : TileDType} {a b : Nat}
    (e : Op dtype [a, b]) (s : BlockState) :
    evalOp (shape := [1, a, b]) (Op.expandDim (shape := [a, b]) (0 : Fin 3) e) s =
      (evalOp e s).bind (fun v => some (Tile.expandDim (shape := [a, b]) (0 : Fin 3) v)) := by
  conv_lhs => unfold evalOp
  rfl

@[simp] private theorem evalOp_expandDim_2D_2 {dtype : TileDType} {a b : Nat}
    (e : Op dtype [a, b]) (s : BlockState) :
    evalOp (shape := [a, b, 1]) (Op.expandDim (shape := [a, b]) (2 : Fin 3) e) s =
      (evalOp e s).bind (fun v => some (Tile.expandDim (shape := [a, b]) (2 : Fin 3) v)) := by
  conv_lhs => unfold evalOp
  rfl

@[simp] private theorem safeAt_expandDim_1D_1 {dtype : TileDType} {n : Nat}
    (bounds : RegionBounds) (s : BlockState) (a : Op dtype [n]) :
    Op.SafeAt (shape := [n, 1]) bounds s (Op.expandDim (shape := [n]) (1 : Fin 2) a) ↔ Op.SafeAt bounds s a := by
  conv_lhs => unfold Op.SafeAt

@[simp] private theorem safeAt_expandDim_1D_0 {dtype : TileDType} {n : Nat}
    (bounds : RegionBounds) (s : BlockState) (a : Op dtype [n]) :
    Op.SafeAt (shape := [1, n]) bounds s (Op.expandDim (shape := [n]) (0 : Fin 2) a) ↔ Op.SafeAt bounds s a := by
  conv_lhs => unfold Op.SafeAt

@[simp] private theorem safeAt_expandDim_2D_0 {dtype : TileDType} {a b : Nat}
    (bounds : RegionBounds) (s : BlockState) (e : Op dtype [a, b]) :
    Op.SafeAt (shape := [1, a, b]) bounds s (Op.expandDim (shape := [a, b]) (0 : Fin 3) e) ↔ Op.SafeAt bounds s e := by
  conv_lhs => unfold Op.SafeAt

@[simp] private theorem safeAt_expandDim_2D_2 {dtype : TileDType} {a b : Nat}
    (bounds : RegionBounds) (s : BlockState) (e : Op dtype [a, b]) :
    Op.SafeAt (shape := [a, b, 1]) bounds s (Op.expandDim (shape := [a, b]) (2 : Fin 3) e) ↔ Op.SafeAt bounds s e := by
  conv_lhs => unfold Op.SafeAt

@[simp] private theorem evalOp_transpose_2D {dtype : TileDType} {m n : Nat}
    (e : Op dtype [m, n]) (s : BlockState) :
    evalOp (shape := [n, m]) (Op.transpose (batch := []) e) s =
      (evalOp e s).bind (fun v => some (Tile.transpose (batch := []) v)) := by
  conv_lhs => unfold evalOp
  rfl

@[simp] private theorem safeAt_transpose_2D {dtype : TileDType} {m n : Nat}
    (bounds : RegionBounds) (s : BlockState) (e : Op dtype [m, n]) :
    Op.SafeAt (shape := [n, m]) bounds s (Op.transpose (batch := []) e) ↔ Op.SafeAt bounds s e := by
  conv_lhs => unfold Op.SafeAt
  exact Iff.rfl

@[simp] private theorem evalOp_reduceSumTyped_3D_2 {a b c : Nat} (dtype : FloatDType)
    (e : Op dtype.toTileDType [a, b, c]) (s : BlockState) :
    evalOp (dtype := dtype.toTileDType) (shape := [a, b])
      (Op.reduceSumTyped dtype (shape := [a, b, c]) (2 : Fin 3) Bool.false e) s =
      (evalOp e s).bind (fun v => some (Tile.reduceSumTyped dtype (shape := [a, b, c]) (2 : Fin 3) Bool.false v)) := by
  conv_lhs => unfold evalOp
  rfl

@[simp] private theorem safeAt_reduceSumTyped_3D_2 {a b c : Nat} (dtype : FloatDType)
    (bounds : RegionBounds) (s : BlockState) (e : Op dtype.toTileDType [a, b, c]) :
    Op.SafeAt (dtype := dtype.toTileDType) (shape := [a, b]) bounds s
      (Op.reduceSumTyped dtype (shape := [a, b, c]) (2 : Fin 3) Bool.false e) ↔ Op.SafeAt bounds s e := by
  conv_lhs => unfold Op.SafeAt

@[simp] private theorem evalOp_expandDim_1D_1' {dtype : TileDType} {n : Nat}
    (a : Op dtype [n]) (s : BlockState) :
    evalOp (shape := [n, 1]) (Op.expandDim (shape := [n]) 1 a) s =
      (evalOp a s).bind (fun v => some (Tile.expandDim (shape := [n]) 1 v)) := by
  conv_lhs => unfold evalOp
  rfl

@[simp] private theorem evalOp_expandDim_1D_0' {dtype : TileDType} {n : Nat}
    (a : Op dtype [n]) (s : BlockState) :
    evalOp (shape := [1, n]) (Op.expandDim (shape := [n]) 0 a) s =
      (evalOp a s).bind (fun v => some (Tile.expandDim (shape := [n]) 0 v)) := by
  conv_lhs => unfold evalOp
  rfl

@[simp] private theorem evalOp_expandDim_2D_0' {dtype : TileDType} {a b : Nat}
    (e : Op dtype [a, b]) (s : BlockState) :
    evalOp (shape := [1, a, b]) (Op.expandDim (shape := [a, b]) 0 e) s =
      (evalOp e s).bind (fun v => some (Tile.expandDim (shape := [a, b]) 0 v)) := by
  conv_lhs => unfold evalOp
  rfl

@[simp] private theorem evalOp_expandDim_2D_2' {dtype : TileDType} {a b : Nat}
    (e : Op dtype [a, b]) (s : BlockState) :
    evalOp (shape := [a, b, 1]) (Op.expandDim (shape := [a, b]) ⟨2, by simp⟩ e) s =
      (evalOp e s).bind (fun v => some (Tile.expandDim (shape := [a, b]) ⟨2, by simp⟩ v)) := by
  conv_lhs => unfold evalOp
  rfl

@[simp] private theorem safeAt_expandDim_1D_1' {dtype : TileDType} {n : Nat}
    (bounds : RegionBounds) (s : BlockState) (a : Op dtype [n]) :
    Op.SafeAt (shape := [n, 1]) bounds s (Op.expandDim (shape := [n]) 1 a) ↔ Op.SafeAt bounds s a := by
  conv_lhs => unfold Op.SafeAt

@[simp] private theorem safeAt_expandDim_1D_0' {dtype : TileDType} {n : Nat}
    (bounds : RegionBounds) (s : BlockState) (a : Op dtype [n]) :
    Op.SafeAt (shape := [1, n]) bounds s (Op.expandDim (shape := [n]) 0 a) ↔ Op.SafeAt bounds s a := by
  conv_lhs => unfold Op.SafeAt

@[simp] private theorem safeAt_expandDim_2D_0' {dtype : TileDType} {a b : Nat}
    (bounds : RegionBounds) (s : BlockState) (e : Op dtype [a, b]) :
    Op.SafeAt (shape := [1, a, b]) bounds s (Op.expandDim (shape := [a, b]) 0 e) ↔ Op.SafeAt bounds s e := by
  conv_lhs => unfold Op.SafeAt

@[simp] private theorem safeAt_expandDim_2D_2' {dtype : TileDType} {a b : Nat}
    (bounds : RegionBounds) (s : BlockState) (e : Op dtype [a, b]) :
    Op.SafeAt (shape := [a, b, 1]) bounds s (Op.expandDim (shape := [a, b]) ⟨2, by simp⟩ e) ↔ Op.SafeAt bounds s e := by
  conv_lhs => unfold Op.SafeAt

@[simp] private theorem evalOp_reduceSumTyped_3D_2' {a b c : Nat} (dtype : FloatDType)
    (e : Op dtype.toTileDType [a, b, c]) (s : BlockState) :
    evalOp (dtype := dtype.toTileDType) (shape := [a, b])
      (Op.reduceSumTyped dtype (shape := [a, b, c]) ⟨2, by simp⟩ Bool.false e) s =
      (evalOp e s).bind (fun v => some (Tile.reduceSumTyped dtype (shape := [a, b, c]) ⟨2, by simp⟩ Bool.false v)) := by
  conv_lhs => unfold evalOp
  rfl

@[simp] private theorem safeAt_reduceSumTyped_3D_2' {a b c : Nat} (dtype : FloatDType)
    (bounds : RegionBounds) (s : BlockState) (e : Op dtype.toTileDType [a, b, c]) :
    Op.SafeAt (dtype := dtype.toTileDType) (shape := [a, b]) bounds s
      (Op.reduceSumTyped dtype (shape := [a, b, c]) ⟨2, by simp⟩ Bool.false e) ↔ Op.SafeAt bounds s e := by
  conv_lhs => unfold Op.SafeAt

@[simp] private theorem evalOp_reduceSum_2D_1 {a b : Nat}
    (e : Op .real [a, b]) (s : BlockState) :
    evalOp (shape := [a]) (Op.reduceSum (shape := [a, b]) (1 : Fin 2) Bool.false e) s =
      (evalOp e s).bind (fun v => some (Tile.reduceSum (shape := [a, b]) (1 : Fin 2) Bool.false v)) := by
  conv_lhs => unfold evalOp
  rfl

@[simp] private theorem evalOp_reduceSum_2D_1' {a b : Nat}
    (e : Op .real [a, b]) (s : BlockState) :
    evalOp (shape := [a]) (Op.reduceSum (shape := [a, b]) ⟨1, by simp⟩ Bool.false e) s =
      (evalOp e s).bind (fun v => some (Tile.reduceSum (shape := [a, b]) ⟨1, by simp⟩ Bool.false v)) := by
  conv_lhs => unfold evalOp
  rfl

@[simp] private theorem safeAt_reduceSum_2D_1 {a b : Nat}
    (bounds : RegionBounds) (s : BlockState) (e : Op .real [a, b]) :
    Op.SafeAt (shape := [a]) bounds s (Op.reduceSum (shape := [a, b]) (1 : Fin 2) Bool.false e) ↔ Op.SafeAt bounds s e := by
  conv_lhs => unfold Op.SafeAt

@[simp] private theorem safeAt_reduceSum_2D_1' {a b : Nat}
    (bounds : RegionBounds) (s : BlockState) (e : Op .real [a, b]) :
    Op.SafeAt (shape := [a]) bounds s (Op.reduceSum (shape := [a, b]) ⟨1, by simp⟩ Bool.false e) ↔ Op.SafeAt bounds s e := by
  conv_lhs => unfold Op.SafeAt

@[simp] private theorem evalOp_reduceSumTyped_2D_1 {a b : Nat} (dtype : FloatDType)
    (e : Op dtype.toTileDType [a, b]) (s : BlockState) :
    evalOp (dtype := dtype.toTileDType) (shape := [a])
      (Op.reduceSumTyped dtype (shape := [a, b]) (1 : Fin 2) Bool.false e) s =
      (evalOp e s).bind (fun v => some (Tile.reduceSumTyped dtype (shape := [a, b]) (1 : Fin 2) Bool.false v)) := by
  conv_lhs => unfold evalOp
  rfl

@[simp] private theorem evalOp_reduceSumTyped_2D_1' {a b : Nat} (dtype : FloatDType)
    (e : Op dtype.toTileDType [a, b]) (s : BlockState) :
    evalOp (dtype := dtype.toTileDType) (shape := [a])
      (Op.reduceSumTyped dtype (shape := [a, b]) ⟨1, by simp⟩ Bool.false e) s =
      (evalOp e s).bind (fun v => some (Tile.reduceSumTyped dtype (shape := [a, b]) ⟨1, by simp⟩ Bool.false v)) := by
  conv_lhs => unfold evalOp
  rfl

@[simp] private theorem safeAt_reduceSumTyped_2D_1 {a b : Nat} (dtype : FloatDType)
    (bounds : RegionBounds) (s : BlockState) (e : Op dtype.toTileDType [a, b]) :
    Op.SafeAt (dtype := dtype.toTileDType) (shape := [a]) bounds s
      (Op.reduceSumTyped dtype (shape := [a, b]) (1 : Fin 2) Bool.false e) ↔ Op.SafeAt bounds s e := by
  conv_lhs => unfold Op.SafeAt

@[simp] private theorem safeAt_reduceSumTyped_2D_1' {a b : Nat} (dtype : FloatDType)
    (bounds : RegionBounds) (s : BlockState) (e : Op dtype.toTileDType [a, b]) :
    Op.SafeAt (dtype := dtype.toTileDType) (shape := [a]) bounds s
      (Op.reduceSumTyped dtype (shape := [a, b]) ⟨1, by simp⟩ Bool.false e) ↔ Op.SafeAt bounds s e := by
  conv_lhs => unfold Op.SafeAt

@[simp] private theorem evalOp_castFloat_gen (src dst : FloatDType) {shape : TileShape}
    (a : Op src.toTileDType shape) (s : BlockState) :
    evalOp (dtype := dst.toTileDType) (Op.castFloat src dst a) s =
      (evalOp a s).bind (fun va => some ⟨fun i => src.cast dst (va.data i)⟩) := by
  conv_lhs => unfold evalOp
  rfl

@[simp] private theorem evalOp_castFloat_fp16 (src : FloatDType) {shape : TileShape}
    (a : Op src.toTileDType shape) (s : BlockState) :
    evalOp (dtype := .fp16) (Op.castFloat src .fp16 a) s =
      (evalOp a s).bind (fun va => some ⟨fun i => src.cast .fp16 (va.data i)⟩) :=
  evalOp_castFloat_gen src .fp16 a s

@[simp] private theorem evalOp_castFloat_fp32 (src : FloatDType) {shape : TileShape}
    (a : Op src.toTileDType shape) (s : BlockState) :
    evalOp (dtype := .fp32) (Op.castFloat src .fp32 a) s =
      (evalOp a s).bind (fun va => some ⟨fun i => src.cast .fp32 (va.data i)⟩) :=
  evalOp_castFloat_gen src .fp32 a s

@[simp] private theorem evalOp_castFloat_bf16 (src : FloatDType) {shape : TileShape}
    (a : Op src.toTileDType shape) (s : BlockState) :
    evalOp (dtype := .bf16) (Op.castFloat src .bf16 a) s =
      (evalOp a s).bind (fun va => some ⟨fun i => src.cast .bf16 (va.data i)⟩) :=
  evalOp_castFloat_gen src .bf16 a s

@[simp] private theorem evalOp_castFloat_real (src : FloatDType) {shape : TileShape}
    (a : Op src.toTileDType shape) (s : BlockState) :
    evalOp (dtype := .real) (Op.castFloat src .real a) s =
      (evalOp a s).bind (fun va => some ⟨fun i => src.cast .real (va.data i)⟩) :=
  evalOp_castFloat_gen src .real a s

@[simp] private theorem evalOp_castFloat_f8e4 (src : FloatDType) {shape : TileShape}
    (a : Op src.toTileDType shape) (s : BlockState) :
    evalOp (dtype := .f8e4) (Op.castFloat src .f8e4 a) s =
      (evalOp a s).bind (fun va => some ⟨fun i => src.cast .f8e4 (va.data i)⟩) :=
  evalOp_castFloat_gen src .f8e4 a s

@[simp] private theorem evalOp_castFloat_f8e5 (src : FloatDType) {shape : TileShape}
    (a : Op src.toTileDType shape) (s : BlockState) :
    evalOp (dtype := .f8e5) (Op.castFloat src .f8e5 a) s =
      (evalOp a s).bind (fun va => some ⟨fun i => src.cast .f8e5 (va.data i)⟩) :=
  evalOp_castFloat_gen src .f8e5 a s

@[simp] private theorem safeAt_castFloat_gen (src dst : FloatDType) {shape : TileShape}
    (bounds : RegionBounds) (s : BlockState) (a : Op src.toTileDType shape) :
    Op.SafeAt (dtype := dst.toTileDType) bounds s (Op.castFloat src dst a) ↔ Op.SafeAt bounds s a := by
  conv_lhs => unfold Op.SafeAt

@[simp] private theorem safeAt_castFloat_fp16 (src : FloatDType) {shape : TileShape}
    (bounds : RegionBounds) (s : BlockState) (a : Op src.toTileDType shape) :
    Op.SafeAt (dtype := .fp16) bounds s (Op.castFloat src .fp16 a) ↔ Op.SafeAt bounds s a :=
  safeAt_castFloat_gen src .fp16 bounds s a

@[simp] private theorem safeAt_castFloat_fp32 (src : FloatDType) {shape : TileShape}
    (bounds : RegionBounds) (s : BlockState) (a : Op src.toTileDType shape) :
    Op.SafeAt (dtype := .fp32) bounds s (Op.castFloat src .fp32 a) ↔ Op.SafeAt bounds s a :=
  safeAt_castFloat_gen src .fp32 bounds s a

@[simp] private theorem safeAt_castFloat_bf16 (src : FloatDType) {shape : TileShape}
    (bounds : RegionBounds) (s : BlockState) (a : Op src.toTileDType shape) :
    Op.SafeAt (dtype := .bf16) bounds s (Op.castFloat src .bf16 a) ↔ Op.SafeAt bounds s a :=
  safeAt_castFloat_gen src .bf16 bounds s a

@[simp] private theorem safeAt_castFloat_real (src : FloatDType) {shape : TileShape}
    (bounds : RegionBounds) (s : BlockState) (a : Op src.toTileDType shape) :
    Op.SafeAt (dtype := .real) bounds s (Op.castFloat src .real a) ↔ Op.SafeAt bounds s a :=
  safeAt_castFloat_gen src .real bounds s a

@[simp] private theorem safeAt_castFloat_f8e4 (src : FloatDType) {shape : TileShape}
    (bounds : RegionBounds) (s : BlockState) (a : Op src.toTileDType shape) :
    Op.SafeAt (dtype := .f8e4) bounds s (Op.castFloat src .f8e4 a) ↔ Op.SafeAt bounds s a :=
  safeAt_castFloat_gen src .f8e4 bounds s a

@[simp] private theorem safeAt_castFloat_f8e5 (src : FloatDType) {shape : TileShape}
    (bounds : RegionBounds) (s : BlockState) (a : Op src.toTileDType shape) :
    Op.SafeAt (dtype := .f8e5) bounds s (Op.castFloat src .f8e5 a) ↔ Op.SafeAt bounds s a :=
  safeAt_castFloat_gen src .f8e5 bounds s a

private theorem evalOp_tritonDiv_int_scalar {s : BlockState} {a b : Op .int []} {x y : Int}
    (ha : evalOp a s = some (Tile.scalar x)) (hb : evalOp b s = some (Tile.scalar y)) :
    evalOp (Op.tritonDiv IntegralDType.int Broadcast.nil a b) s =
      some (Tile.scalar (Int.tdiv x y)) := by
  rw [Op.tritonDiv, eval_truncDiv_of_eq Broadcast.nil a b s (Tile.scalar x) (Tile.scalar y) ha hb]
  rfl

private theorem evalOp_tritonMod_int_scalar {s : BlockState} {a b : Op .int []} {x y : Int}
    (ha : evalOp a s = some (Tile.scalar x)) (hb : evalOp b s = some (Tile.scalar y)) :
    evalOp (Op.tritonMod IntegralDType.int Broadcast.nil a b) s =
      some (Tile.scalar (Int.tmod x y)) := by
  rw [Op.tritonMod, eval_truncMod_of_eq Broadcast.nil a b s (Tile.scalar x) (Tile.scalar y) ha hb]
  rfl

private theorem evalOp_tritonMod_int_vec {s : BlockState} {n : Nat}
    {a : Op .int [n]} {b : Op .int []} {x : Tile .int [n]} {y : Int}
    (ha : evalOp a s = some x) (hb : evalOp b s = some (Tile.scalar y)) :
    evalOp (Op.tritonMod IntegralDType.int Broadcast.scalarR a b) s =
      some ⟨fun i => Int.tmod (x.data i) y⟩ := by
  rw [Op.tritonMod, eval_truncMod_of_eq Broadcast.scalarR a b s x (Tile.scalar y) ha hb]
  rfl

/-! ## Section 0: Shared Structural Contract and Symbolic Stepping Framework -/

/-- Purely structural (opaque-FP) whole-grid contract for a Triton `ComputeKernel`.
    Exposes the exact per-program owned output footprint `writes` and tight per-program
    read domain `readDom` in the theorem statement.
    Makes zero floating-point value, rounding, NaN, or tie claims. -/
structure GridStructural (ck : ComputeKernel) (g : Grid) (s : BlockState)
    (writes readDom : GridIndex g → WriteFootprint) : Prop where
  /-- Exact algorithm-layer projection (`ComputeKernel.toAlgorithm?`). -/
  alg_ok : ck.toAlgorithm? = Except.ok ck.toAlgKernel
  /-- An ordinary disjoint-write whole-grid launch exists. -/
  launch_exists : ∃ F, Nonempty (Kernel.GridLaunchedOrdinary ck.toAlgKernel g s F)
  /-- Cross-program pairwise disjoint write footprints. -/
  writes_disjoint : ∀ i j : GridIndex g, i ≠ j → WriteFootprint.disjoint (writes i) (writes j)
  /-- Every ordinary launch preserves every cell outside the union of active owned outputs. -/
  frame : ∀ F, Kernel.GridLaunchedOrdinary ck.toAlgKernel g s F →
    ∀ r o, (∀ idx : GridIndex g, ¬ writes idx (r, o)) → F.mem r o = s.mem r o
  /-- Every ordinary launch's output in `writes idx` depends only on initial memory inside `readDom idx`. -/
  read_locality : ∀ m F₁ F₂,
    Kernel.GridLaunchedOrdinary ck.toAlgKernel g s F₁ →
    Kernel.GridLaunchedOrdinary ck.toAlgKernel g { s with mem := m } F₂ →
    ∀ idx : GridIndex g, (∀ r o, readDom idx (r, o) → m r o = s.mem r o) →
      ∀ r o, writes idx (r, o) → F₂.mem r o = F₁.mem r o

/-- Single-program structural contract: execution succeeds, writes stay inside `own`, and
    any alternative memory agreeing on `readDom` produces the identical final cell on `own`. -/
private def ProgramStructural (k : Kernel) (own readDom : WriteFootprint) (s : BlockState) : Prop :=
  ∃ F, exec k s = some F ∧
    BlockState.WriteWithin own s F ∧
    ∀ m, (∀ r o, readDom (r, o) → m r o = s.mem r o) →
      ∃ F', exec k { s with mem := m } = some F' ∧
        ∀ r o, own (r, o) → F'.mem r o = F.mem r o

/-- Master grid-lifting theorem for state-independent write footprints. -/
private theorem GridStructural.ofProgram {ck : ComputeKernel} {g : Grid}
    {writes readDom : GridIndex g → WriteFootprint} {s : BlockState}
    (halg : ck.toAlgorithm? = Except.ok ck.toAlgKernel)
    (hProg : ∀ (st : BlockState) (idx : GridIndex g),
      st.regs = s.regs → st.undef = s.undef →
      ProgramStructural ck.toAlgKernel (writes idx) (readDom idx) (st.withGridIndex idx))
    (hDisj : ∀ idx₁ idx₂ : GridIndex g, idx₁ ≠ idx₂ →
      WriteFootprint.disjoint (writes idx₁) (writes idx₂)) :
    GridStructural ck g s writes readDom := by
  let k := ck.toAlgKernel
  have hBase : ∀ idx : GridIndex g, ProgramStructural k (writes idx) (readDom idx) (s.withGridIndex idx) :=
    fun idx => hProg s idx rfl rfl
  let frames : Kernel.GridFrames k g s := fun idx =>
    { final := (hBase idx).choose
      writes := writes idx
      h_exec := (hBase idx).choose_spec.1
      h_writeWithin := fun r o hnot =>
        (hBase idx).choose_spec.2.1 r o hnot }
  have hFramesDisj : Kernel.GridWritesDisjoint frames := hDisj
  have hObserve : ∀ (st : BlockState) (hregs : st.regs = s.regs) (hundef : st.undef = s.undef)
      (F : BlockState) (hL : Kernel.GridLaunchedOrdinary k g st F)
      (idx : GridIndex g) (r : RegionName) (o : Nat),
      writes idx (r, o) →
      F.mem r o = (hProg st idx hregs hundef).choose.mem r o := by
    intro st hregs hundef F hL idx r o hown
    have hExecIdx : exec k (st.withGridIndex idx) = some (hProg st idx hregs hundef).choose :=
      (hProg st idx hregs hundef).choose_spec.1
    have hEqFinal : (hL.frames idx).final = (hProg st idx hregs hundef).choose :=
      Option.some.inj ((hL.frames idx).h_exec.symm.trans hExecIdx)
    by_cases hw : (hL.frames idx).writes (r, o)
    · rw [hL.observeOrdinaryCell idx r o hw, hEqFinal]
    · have hInit : st.mem r o = (hProg st idx hregs hundef).choose.mem r o := by
        rw [← hEqFinal]
        exact (Kernel.execFrame_mem_eq_initial_of_not_writes idx (hL.frames idx) r o hw).symm
      by_cases hfp : Kernel.GridWriteFootprint hL.frames (r, o)
      · obtain ⟨j, hj⟩ := hfp
        have hji : j ≠ idx := fun heq => hw (heq ▸ hj)
        have hExecJ := (hProg st j hregs hundef).choose_spec.1
        have hFrameJ := (hProg st j hregs hundef).choose_spec.2.1
        have hEqJ : (hL.frames j).final = (hProg st j hregs hundef).choose :=
          Option.some.inj ((hL.frames j).h_exec.symm.trans hExecJ)
        have hNotOwnJ : ¬ writes j (r, o) := fun hownJ => hDisj j idx hji (r, o) hownJ hown
        rw [hL.observeOrdinaryCell j r o hj, hEqJ, ← hFrameJ r o hNotOwnJ, BlockState.withGridIndex_mem, hInit]
      · rw [hL.observeUnwrittenCell r o hfp, hInit]
  refine ⟨halg, ⟨Kernel.mergeFrames g s frames, ⟨⟨frames, hFramesDisj, rfl⟩⟩⟩, hDisj, ?_, ?_⟩
  · intro F hL r o hall
    by_cases hfp : Kernel.GridWriteFootprint hL.frames (r, o)
    · obtain ⟨j, hj⟩ := hfp
      have hExecJ := (hBase j).choose_spec.1
      have hFrameJ := (hBase j).choose_spec.2.1
      have hEqJ : (hL.frames j).final = (hBase j).choose :=
        Option.some.inj ((hL.frames j).h_exec.symm.trans hExecJ)
      rw [hL.observeOrdinaryCell j r o hj, hEqJ, ← hFrameJ r o (hall j), BlockState.withGridIndex_mem]
    · exact hL.observeUnwrittenCell r o hfp
  · intro m F₁ F₂ hL₁ hL₂ idx hAgree r o hown
    rw [hObserve { s with mem := m } rfl rfl F₂ hL₂ idx r o hown,
        hObserve s rfl rfl F₁ hL₁ idx r o hown]
    have hLoc := (hProg s idx rfl rfl).choose_spec.2.2 m (by simpa using hAgree)
    obtain ⟨F', hExec', hEq'⟩ := hLoc
    have hSameSt : ({ s with mem := m } : BlockState).withGridIndex idx =
        { s.withGridIndex idx with mem := m } := rfl
    have hExec2 : exec k ({ s.withGridIndex idx with mem := m }) =
        some (hProg { s with mem := m } idx rfl rfl).choose := by
      rw [← hSameSt]
      exact (hProg { s with mem := m } idx rfl rfl).choose_spec.1
    have hF' : (hProg { s with mem := m } idx rfl rfl).choose = F' :=
      Option.some.inj (hExec2.symm.trans hExec')
    rw [hF']
    exact hEq' r o hown

/-- Generalized grid-lifting theorem for state-aware active write footprints `writes`
    bounded by a disjoint static write envelope `staticWrites`. Supports data-dependent
    early returns (such as `lora_index == -1` or `M <= 0`) with zero extra hypotheses on `m`. -/
private theorem GridStructural.ofProgramStatic {ck : ComputeKernel} {g : Grid}
    {writes staticWrites readDom : GridIndex g → WriteFootprint} {s : BlockState}
    (halg : ck.toAlgorithm? = Except.ok ck.toAlgKernel)
    (hSub : ∀ idx a, writes idx a → staticWrites idx a)
    (hBase : ∀ idx : GridIndex g,
      ProgramStructural ck.toAlgKernel (writes idx) (readDom idx) (s.withGridIndex idx))
    (hStatic : ∀ (m : RegionName → Nat → MemCell) (idx j : GridIndex g),
      (∀ r o, readDom idx (r, o) → m r o = s.mem r o) →
      (∃ a, writes idx a) →
      j ≠ idx →
      ∀ F_j, exec ck.toAlgKernel ({ s with mem := m }.withGridIndex j) = some F_j →
        BlockState.WriteWithin (staticWrites j) ({ s with mem := m }.withGridIndex j) F_j)
    (hDisj : ∀ idx₁ idx₂ : GridIndex g, idx₁ ≠ idx₂ →
      WriteFootprint.disjoint (staticWrites idx₁) (staticWrites idx₂)) :
    GridStructural ck g s writes readDom := by
  let k := ck.toAlgKernel
  let frames : Kernel.GridFrames k g s := fun idx =>
    { final := (hBase idx).choose
      writes := writes idx
      h_exec := (hBase idx).choose_spec.1
      h_writeWithin := fun r o hnot =>
        (hBase idx).choose_spec.2.1 r o hnot }
  have hWritesDisj : ∀ idx₁ idx₂ : GridIndex g, idx₁ ≠ idx₂ →
      WriteFootprint.disjoint (writes idx₁) (writes idx₂) := fun i j hne a hi hj =>
    hDisj i j hne a (hSub i a hi) (hSub j a hj)
  have hObserveS : ∀ (F : BlockState) (hL : Kernel.GridLaunchedOrdinary k g s F)
      (idx : GridIndex g) (r : RegionName) (o : Nat),
      writes idx (r, o) →
      F.mem r o = (hBase idx).choose.mem r o := by
    intro F hL idx r o hown
    have hExecIdx := (hBase idx).choose_spec.1
    have hEqFinal : (hL.frames idx).final = (hBase idx).choose :=
      Option.some.inj ((hL.frames idx).h_exec.symm.trans hExecIdx)
    by_cases hw : (hL.frames idx).writes (r, o)
    · rw [hL.observeOrdinaryCell idx r o hw, hEqFinal]
    · have hInit : s.mem r o = (hBase idx).choose.mem r o := by
        rw [← hEqFinal]
        exact (Kernel.execFrame_mem_eq_initial_of_not_writes idx (hL.frames idx) r o hw).symm
      by_cases hfp : Kernel.GridWriteFootprint hL.frames (r, o)
      · obtain ⟨j, hj⟩ := hfp
        have hji : j ≠ idx := fun heq => hw (heq ▸ hj)
        have hExecJ := (hBase j).choose_spec.1
        have hFrameJ := (hBase j).choose_spec.2.1
        have hEqJ : (hL.frames j).final = (hBase j).choose :=
          Option.some.inj ((hL.frames j).h_exec.symm.trans hExecJ)
        have hNotOwnJ : ¬ writes j (r, o) := fun hownJ => hWritesDisj j idx hji (r, o) hownJ hown
        rw [hL.observeOrdinaryCell j r o hj, hEqJ, ← hFrameJ r o hNotOwnJ, BlockState.withGridIndex_mem, hInit]
      · rw [hL.observeUnwrittenCell r o hfp, hInit]
  refine ⟨halg, ⟨Kernel.mergeFrames g s frames, ⟨⟨frames, hWritesDisj, rfl⟩⟩⟩, hWritesDisj, ?_, ?_⟩
  · intro F hL r o hall
    by_cases hfp : Kernel.GridWriteFootprint hL.frames (r, o)
    · obtain ⟨j, hj⟩ := hfp
      have hExecJ := (hBase j).choose_spec.1
      have hFrameJ := (hBase j).choose_spec.2.1
      have hEqJ : (hL.frames j).final = (hBase j).choose :=
        Option.some.inj ((hL.frames j).h_exec.symm.trans hExecJ)
      rw [hL.observeOrdinaryCell j r o hj, hEqJ, ← hFrameJ r o (hall j), BlockState.withGridIndex_mem]
    · exact hL.observeUnwrittenCell r o hfp
  · intro m F₁ F₂ hL₁ hL₂ idx hAgree r o hown
    rw [hObserveS F₁ hL₁ idx r o hown]
    obtain ⟨F', hExec', hEq'⟩ := (hBase idx).choose_spec.2.2 m (by simpa using hAgree)
    have hSameSt : ({ s with mem := m } : BlockState).withGridIndex idx =
        { s.withGridIndex idx with mem := m } := rfl
    have hEqIdx : (hL₂.frames idx).final = F' :=
      Option.some.inj ((hL₂.frames idx).h_exec.symm.trans (by rw [hSameSt]; exact hExec'))
    by_cases hw : (hL₂.frames idx).writes (r, o)
    · rw [hL₂.observeOrdinaryCell idx r o hw, hEqIdx]
      exact hEq' r o hown
    · have hInit : m r o = F'.mem r o := by
        rw [← hEqIdx]
        exact (Kernel.execFrame_mem_eq_initial_of_not_writes idx (hL₂.frames idx) r o hw).symm
      by_cases hfp : Kernel.GridWriteFootprint hL₂.frames (r, o)
      · obtain ⟨j, hj⟩ := hfp
        have hji : j ≠ idx := fun heq => hw (heq ▸ hj)
        have hFrameJ := hStatic m idx j hAgree ⟨(r, o), hown⟩ hji (hL₂.frames j).final (hL₂.frames j).h_exec
        have hNotStaticJ : ¬ staticWrites j (r, o) :=
          fun hsj => hDisj j idx hji (r, o) hsj (hSub idx (r, o) hown)
        have hEqJ := hL₂.observeOrdinaryCell j r o hj
        rw [hEqJ, ← hFrameJ r o hNotStaticJ, BlockState.withGridIndex_mem]
        change m r o = _
        rw [hInit]
        exact hEq' r o hown
      · have hEqU := hL₂.observeUnwrittenCell r o hfp
        rw [hEqU]
        change m r o = _
        rw [hInit]
        exact hEq' r o hown

/-! ### Compositional per-program read/write structural stepping (`StmtsStruct`) -/

private abbrev HasEval {d : TileDType} {sh : TileShape} (e : Op d sh) (s : BlockState) : Prop :=
  ∃ v, evalOp e s = some v

private theorem hasEval_load_ptr_maskOther {d : TileDType} {sh : TileShape}
    {ptrOp : Op .ptr sh} {maskOp : Op .bool sh} {otherOp : Op d sh} {s : BlockState}
    (hp : HasEval ptrOp s) (hm : HasEval maskOp s) (ho : HasEval otherOp s) :
    HasEval (Op.load d (MemAccess.ptr ptrOp) (MaskOpt.maskOther maskOp otherOp)) s := by
  rcases hp with ⟨vp, hvp⟩; rcases hm with ⟨vm, hvm⟩; rcases ho with ⟨vo, hvo⟩
  exact ⟨_, by simp [evalOp, hvp, hvm, hvo]; rfl⟩

private abbrev HasReg (s : BlockState) (d : TileDType) (sh : TileShape) (nm : RegName) : Prop :=
  ∃ v, s.regs d sh nm = some v

private def _root_.VeriTile.Triton.Op.ReadsWithin (R : WriteFootprint) {d : TileDType} {sh : TileShape}
    (e : Op d sh) (s : BlockState) : Prop :=
  ∀ s₂ : BlockState, s.AgreeOn (fun r o => R (r, o)) s₂ → evalOp e s₂ = evalOp e s

private theorem agreeOn_mono {P Q : RegionName → Nat → Prop} {s₁ s₂ : BlockState}
    (h : ∀ a : RegionName × Nat, P a.1 a.2 → Q a.1 a.2) (hag : s₁.AgreeOn Q s₂) :
    s₁.AgreeOn P s₂ :=
  ⟨fun r o hp => hag.mem (h (r, o) hp), hag.regs, hag.pids, hag.undef, hag.numPids⟩

private theorem agreeOn_setReg {P : WriteFootprint} {s₁ s₂ : BlockState}
    (hag : s₁.AgreeOn (fun r o => P (r, o)) s₂)
    (nm : RegName) (d : TileDType) (sh : TileShape) (v : Tile d sh) :
    (s₁.setReg nm d sh v).AgreeOn (fun r o => P (r, o)) (s₂.setReg nm d sh v) := by
  refine ⟨fun _ _ hp => hag.mem hp, ?_, hag.pids, hag.undef, hag.numPids⟩
  simp only [BlockState.setReg, hag.regs]

private theorem readMemValue_eq_of_agreeOn {P : WriteFootprint} {s₁ s₂ : BlockState}
    (hag : s₁.AgreeOn (fun r o => P (r, o)) s₂)
    (d : TileDType) (r : RegionName) (o : Nat) (h : P (r, o)) :
    s₂.readMemValue d r o = s₁.readMemValue d r o := by
  have hmem : s₁.mem r o = s₂.mem r o := hag.mem h
  simp only [BlockState.readMemValue, BlockState.readMemTyped, BlockState.readMemAs, hmem]

/-- Any load-free expression (`Op.SafeAt (fun _ => 0) s`) trivially satisfies `ReadsWithin R s`. -/
private theorem op_readsWithin_of_safeAt_zero {R : WriteFootprint}
    {d : TileDType} {sh : TileShape} {e : Op d sh} {s : BlockState}
    (hs : e.SafeAt (fun _ => 0) s) :
    e.ReadsWithin R s :=
  fun s₂ hag =>
    (evalOp_agreeOn (fun _ => 0) e s s₂
      ⟨fun _ _ h => absurd h (Nat.not_lt_zero _), hag.regs, hag.pids, hag.undef, hag.numPids⟩
      hs).symm

private theorem op_readsWithin_load_ptr_maskOther {R : WriteFootprint} {s : BlockState}
    {d : TileDType} {sh : TileShape} {ptr : Op .ptr sh} {m : Op .bool sh}
    {other : Op d sh} {pad : PaddingOption}
    (hp : ptr.ReadsWithin R s) (hm : m.ReadsWithin R s) (ho : other.ReadsWithin R s)
    (haddr : ∀ ptrs, evalOp ptr s = some ptrs → ∀ i, (MaskOpt.maskOther m other).Active s i →
      R (ptrs.data i)) :
    (Op.load d (.ptr ptr) (.maskOther m other) pad).ReadsWithin R s := by
  intro s₂ hag
  simp only [evalOp, hp s₂ hag, hm s₂ hag, ho s₂ hag]
  cases hptrs : evalOp ptr s with
  | none => rfl
  | some ptrs =>
    cases hmasks : evalOp m s with
    | none => simp only [Option.bind_eq_bind, Option.bind_some, Option.bind_none]
    | some masks =>
      cases hoth : evalOp other s with
      | none => simp only [Option.bind_eq_bind, Option.bind_some, Option.bind_none]
      | some others =>
        simp only [Option.bind_eq_bind, Option.bind_some, ↓reduceIte]
        apply congrArg some; apply Tile.ext; intro i
        by_cases hmi : masks.data i = Bool.true
        · simp only [hmi, ↓reduceIte]
          exact readMemValue_eq_of_agreeOn hag d (ptrs.data i).1 (ptrs.data i).2
            (haddr ptrs hptrs i ⟨masks, hmasks, hmi⟩)
        · simp only [hmi, Bool.false_eq_true, ↓reduceIte]

private theorem op_readsWithin_load_ptr_mask {R : WriteFootprint} {s : BlockState}
    {d : TileDType} {sh : TileShape} {ptr : Op .ptr sh} {m : Op .bool sh}
    {pad : PaddingOption}
    (hp : ptr.ReadsWithin R s) (hm : m.ReadsWithin R s)
    (haddr : ∀ ptrs, evalOp ptr s = some ptrs → ∀ i, (MaskOpt.mask (dtype := d) m).Active s i →
      R (ptrs.data i)) :
    (Op.load d (.ptr ptr) (.mask m) pad).ReadsWithin R s := by
  intro s₂ hag
  simp only [evalOp, hp s₂ hag, hm s₂ hag]
  cases hptrs : evalOp ptr s with
  | none => rfl
  | some ptrs =>
    cases hmasks : evalOp m s with
    | none => simp only [Option.bind_eq_bind, Option.bind_some, Option.bind_none]
    | some masks =>
      simp only [Option.bind_eq_bind, Option.bind_some, ↓reduceIte]
      apply congrArg some; apply Tile.ext; intro i
      by_cases hmi : masks.data i = Bool.true
      · simp only [hmi, ↓reduceIte]
        exact readMemValue_eq_of_agreeOn hag d (ptrs.data i).1 (ptrs.data i).2
          (haddr ptrs hptrs i ⟨masks, hmasks, hmi⟩)
      · simp only [hmi, Bool.false_eq_true, ↓reduceIte, hag.undef]

private theorem op_readsWithin_load_ptr_none {R : WriteFootprint} {s : BlockState}
    {d : TileDType} {sh : TileShape} {ptr : Op .ptr sh} {pad : PaddingOption}
    (hp : ptr.ReadsWithin R s)
    (haddr : ∀ ptrs, evalOp ptr s = some ptrs → ∀ i, R (ptrs.data i)) :
    (Op.load d (.ptr ptr) .none pad).ReadsWithin R s := by
  intro s₂ hag
  simp only [evalOp, hp s₂ hag]
  cases hptrs : evalOp ptr s with
  | none => rfl
  | some ptrs =>
    simp only [Option.bind_eq_bind, Option.bind_some, ↓reduceIte]
    apply congrArg some; apply Tile.ext; intro i
    exact readMemValue_eq_of_agreeOn hag d (ptrs.data i).1 (ptrs.data i).2
      (haddr ptrs hptrs i)

private theorem op_readsWithin_load_region_maskOther {R : WriteFootprint} {s : BlockState}
    {d : TileDType} {sh : TileShape} {reg : Region d} {off : Op .nat sh} {m : Op .bool sh}
    {other : Op d sh} {pad : PaddingOption}
    (ho : off.ReadsWithin R s) (hm : m.ReadsWithin R s) (hot : other.ReadsWithin R s)
    (haddr : ∀ offs, evalOp off s = some offs → ∀ i, (MaskOpt.maskOther m other).Active s i →
      R (Region.cast reg, offs.data i)) :
    (Op.load d (.region reg off) (.maskOther m other) pad).ReadsWithin R s := by
  intro s₂ hag
  simp only [evalOp, ho s₂ hag, hm s₂ hag, hot s₂ hag]
  cases hoffs : evalOp off s with
  | none => rfl
  | some offs =>
    cases hmasks : evalOp m s with
    | none => simp only [Option.bind_eq_bind, Option.bind_some, Option.bind_none]
    | some masks =>
      cases hoth : evalOp other s with
      | none => simp only [Option.bind_eq_bind, Option.bind_some, Option.bind_none]
      | some others =>
        simp only [Option.bind_eq_bind, Option.bind_some, ↓reduceIte]
        apply congrArg some; apply Tile.ext; intro i
        by_cases hmi : masks.data i = Bool.true
        · simp only [hmi, ↓reduceIte]
          exact readMemValue_eq_of_agreeOn hag d (Region.cast reg) (offs.data i)
            (haddr offs hoffs i ⟨masks, hmasks, hmi⟩)
        · simp only [hmi, Bool.false_eq_true, ↓reduceIte]

private theorem op_readsWithin_load_region_mask {R : WriteFootprint} {s : BlockState}
    {d : TileDType} {sh : TileShape} {reg : Region d} {off : Op .nat sh} {m : Op .bool sh}
    {pad : PaddingOption}
    (ho : off.ReadsWithin R s) (hm : m.ReadsWithin R s)
    (haddr : ∀ offs, evalOp off s = some offs → ∀ i, (MaskOpt.mask (dtype := d) m).Active s i →
      R (Region.cast reg, offs.data i)) :
    (Op.load d (.region reg off) (.mask m) pad).ReadsWithin R s := by
  intro s₂ hag
  simp only [evalOp, ho s₂ hag, hm s₂ hag]
  cases hoffs : evalOp off s with
  | none => rfl
  | some offs =>
    cases hmasks : evalOp m s with
    | none => simp only [Option.bind_eq_bind, Option.bind_some, Option.bind_none]
    | some masks =>
      simp only [Option.bind_eq_bind, Option.bind_some, ↓reduceIte]
      apply congrArg some; apply Tile.ext; intro i
      by_cases hmi : masks.data i = Bool.true
      · simp only [hmi, ↓reduceIte]
        exact readMemValue_eq_of_agreeOn hag d (Region.cast reg) (offs.data i)
          (haddr offs hoffs i ⟨masks, hmasks, hmi⟩)
      · simp only [hmi, Bool.false_eq_true, ↓reduceIte, hag.undef]

private theorem op_readsWithin_load_region_none {R : WriteFootprint} {s : BlockState}
    {d : TileDType} {sh : TileShape} {reg : Region d} {off : Op .nat sh} {pad : PaddingOption}
    (ho : off.ReadsWithin R s)
    (haddr : ∀ offs, evalOp off s = some offs → ∀ i, R (Region.cast reg, (offs.data i : Nat))) :
    (Op.load d (.region reg off) .none pad).ReadsWithin R s := by
  intro s₂ hag
  simp only [evalOp, ho s₂ hag]
  cases hoffs : evalOp off s with
  | none => rfl
  | some offs =>
    simp only [Option.bind_eq_bind, Option.bind_some, ↓reduceIte]
    apply congrArg some; apply Tile.ext; intro i
    exact readMemValue_eq_of_agreeOn hag d (Region.cast reg) (offs.data i)
      (haddr offs hoffs i)

private theorem toAlgorithm?_eq_ok_toAlgKernel {ck : ComputeKernel}
    (h : ∃ k, ck.toAlgorithm? = Except.ok k) : ck.toAlgorithm? = Except.ok ck.toAlgKernel := by
  rcases h with ⟨k, hk⟩
  simp only [ComputeKernel.toAlgKernel, hk]

private def StmtsStruct (R W Hit : WriteFootprint) (body : List Stmt)
    (s : BlockState) (Q : BlockState → Prop) : Prop :=
  ∃ t, stepStmts body s = some t ∧
    BlockState.WriteWithin W s t ∧
    t.pids = s.pids ∧ t.numPids = s.numPids ∧ t.undef = s.undef ∧
    Q t ∧
    ∀ (P : WriteFootprint) (s₂ : BlockState),
      (∀ a, R a → P a) →
      s.AgreeOn (fun r o => P (r, o)) s₂ →
      ∃ t₂, stepStmts body s₂ = some t₂ ∧
        t.AgreeOn (fun r o => P (r, o) ∨ Hit (r, o)) t₂

private theorem StmtsStruct.nil {R W : WriteFootprint}
    {s : BlockState} {Q : BlockState → Prop} (hQ : Q s) :
    StmtsStruct R W (fun _ => False) [] s Q :=
  ⟨s, stepStmts.nil, BlockState.writeWithin_refl W s, rfl, rfl, rfl, hQ,
    fun _ s₂ _ hag => ⟨s₂, stepStmts.nil, agreeOn_mono (fun _ h => Or.elim h id False.elim) hag⟩⟩

private theorem StmtsStruct.nil_hit {R W Hit : WriteFootprint}
    {s : BlockState} {Q : BlockState → Prop}
    (hHit : ∀ a, Hit a → False) (hQ : Q s) :
    StmtsStruct R W Hit [] s Q :=
  ⟨s, stepStmts.nil, BlockState.writeWithin_refl W s, rfl, rfl, rfl, hQ,
    fun _ s₂ _ hag => ⟨s₂, stepStmts.nil,
      agreeOn_mono (fun a h => Or.elim h id (fun hh => False.elim (hHit a hh))) hag⟩⟩

private theorem StmtsStruct.assign_opaque {R W Hit : WriteFootprint}
    {d : TileDType} {sh : TileShape} {name : RegName} {e : Op d sh}
    {rest : List Stmt} {s : BlockState} {Q : BlockState → Prop}
    (he : HasEval e s)
    (hread : e.ReadsWithin R s)
    (hrest : ∀ v, StmtsStruct R W Hit rest (s.setReg name d sh v) Q) :
    StmtsStruct R W Hit (.assign d sh name e :: rest) s Q := by
  rcases he with ⟨v, hv⟩
  obtain ⟨t, ht, hw, hp, hnp, hu, hQ, hloc⟩ := hrest v
  have hstep : stepStmt (.assign d sh name e) s = some (s.setReg name d sh v) := by
    simp only [stepStmt, hv, Option.bind_eq_bind, Option.bind_some]
  refine ⟨t, (stepStmts.cons_some hstep).trans ht, hw, hp, hnp, hu, hQ, ?_⟩
  intro P s₂ hRP hag
  have hv₂ : evalOp e s₂ = some v := (hread s₂ (agreeOn_mono hRP hag)).trans hv
  have hstep₂ : stepStmt (.assign d sh name e) s₂ = some (s₂.setReg name d sh v) := by
    simp only [stepStmt, hv₂, Option.bind_eq_bind, Option.bind_some]
  obtain ⟨t₂, ht₂, hag₂⟩ := hloc P (s₂.setReg name d sh v) hRP (agreeOn_setReg hag name d sh v)
  exact ⟨t₂, (stepStmts.cons_some hstep₂).trans ht₂, hag₂⟩

private theorem StmtsStruct.assign_exact {R W Hit : WriteFootprint}
    {d : TileDType} {sh : TileShape} {name : RegName} {e : Op d sh} {v : Tile d sh}
    {rest : List Stmt} {s : BlockState} {Q : BlockState → Prop}
    (he : evalOp e s = some v)
    (hread : e.ReadsWithin R s)
    (hrest : StmtsStruct R W Hit rest (s.setReg name d sh v) Q) :
    StmtsStruct R W Hit (.assign d sh name e :: rest) s Q := by
  obtain ⟨t, ht, hw, hp, hnp, hu, hQ, hloc⟩ := hrest
  have hstep : stepStmt (.assign d sh name e) s = some (s.setReg name d sh v) := by
    simp only [stepStmt, he, Option.bind_eq_bind, Option.bind_some]
  refine ⟨t, (stepStmts.cons_some hstep).trans ht, hw, hp, hnp, hu, hQ, ?_⟩
  intro P s₂ hRP hag
  have hv₂ : evalOp e s₂ = some v := (hread s₂ (agreeOn_mono hRP hag)).trans he
  have hstep₂ : stepStmt (.assign d sh name e) s₂ = some (s₂.setReg name d sh v) := by
    simp only [stepStmt, hv₂, Option.bind_eq_bind, Option.bind_some]
  obtain ⟨t₂, ht₂, hag₂⟩ := hloc P (s₂.setReg name d sh v) hRP (agreeOn_setReg hag name d sh v)
  exact ⟨t₂, (stepStmts.cons_some hstep₂).trans ht₂, hag₂⟩

private theorem StmtsStruct.debug_barrier {R W Hit : WriteFootprint}
    {rest : List Stmt} {s : BlockState} {Q : BlockState → Prop}
    (hrest : StmtsStruct R W Hit rest s Q) :
    StmtsStruct R W Hit (.ifThen (.constBool Bool.false) [] :: rest) s Q := by
  obtain ⟨t, ht, hw, hp, hnp, hu, hQ, hloc⟩ := hrest
  have hstep : ∀ st : BlockState, stepStmt (.ifThen (.constBool Bool.false) []) st = some st := fun st => by
    simp only [stepStmt, evalOp, Option.bind_eq_bind, Option.bind_some, Tile.scalar,
      Bool.false_eq_true, ↓reduceIte]
  refine ⟨t, (stepStmts.cons_some (hstep s)).trans ht, hw, hp, hnp, hu, hQ, ?_⟩
  intro P s₂ hRP hag
  obtain ⟨t₂, ht₂, hag₂⟩ := hloc P s₂ hRP hag
  exact ⟨t₂, (stepStmts.cons_some (hstep s₂)).trans ht₂, hag₂⟩

private theorem foldl_writeMemTyped_control {α : Type} (dtype : TileDType)
    (regionFn : α → RegionName) (offsetFn : α → Nat)
    (valueFn : α → TileCarrier dtype) (active : α → Bool) :
    ∀ (l : List α) (s : BlockState),
      let t := l.foldl (fun acc i =>
        if active i then acc.writeMemTyped dtype (regionFn i) (offsetFn i) (valueFn i) else acc) s
      t.regs = s.regs ∧ t.pids = s.pids ∧ t.numPids = s.numPids ∧ t.undef = s.undef
  | [], s => ⟨rfl, rfl, rfl, rfl⟩
  | hd :: tl, s => by
      dsimp only
      rw [List.foldl_cons]
      by_cases ha : active hd = Bool.true
      · simp only [ha, ↓reduceIte]
        have ih := foldl_writeMemTyped_control dtype regionFn offsetFn valueFn active tl
          (s.writeMemTyped dtype (regionFn hd) (offsetFn hd) (valueFn hd))
        refine ⟨?_, ?_, ?_, ?_⟩
        · funext d sh nm
          rw [congrFun (congrFun (congrFun ih.1 d) sh) nm, BlockState.writeMemTyped_regs]
        · rw [ih.2.1, BlockState.writeMemTyped_pids]
        · rw [ih.2.2.1, BlockState.writeMemTyped_numPids]
        · funext r o
          rw [congrFun (congrFun ih.2.2.2 r) o, BlockState.writeMemTyped_undef]
      · simp only [ha, Bool.false_eq_true, ↓reduceIte]
        exact foldl_writeMemTyped_control dtype regionFn offsetFn valueFn active tl s

private theorem foldl_writeMemTyped_hit_congr {α : Type} (dtype : TileDType)
    (regionFn : α → RegionName) (offsetFn : α → Nat)
    (valueFn : α → TileCarrier dtype) (active : α → Bool) :
    ∀ (l : List α) (s₁ s₂ : BlockState) (r : RegionName) (o : Nat),
      (∃ i ∈ l, active i = Bool.true ∧ regionFn i = r ∧ offsetFn i = o) →
      (l.foldl (fun acc i =>
          if active i then acc.writeMemTyped dtype (regionFn i) (offsetFn i) (valueFn i)
          else acc) s₁).mem r o =
      (l.foldl (fun acc i =>
          if active i then acc.writeMemTyped dtype (regionFn i) (offsetFn i) (valueFn i)
          else acc) s₂).mem r o
  | [], _, _, _, _, ⟨_, hmem, _⟩ => by cases hmem
  | hd :: tl, s₁, s₂, r, o, hhit => by
      rw [List.foldl_cons, List.foldl_cons]
      by_cases htl : ∃ i ∈ tl, active i = Bool.true ∧ regionFn i = r ∧ offsetFn i = o
      · exact foldl_writeMemTyped_hit_congr dtype regionFn offsetFn valueFn active tl _ _ r o htl
      · rcases hhit with ⟨i, hi, hact, hreg, hoff⟩
        have hihd : i = hd := (List.mem_cons.mp hi).resolve_right
          (fun hmem => htl ⟨i, hmem, hact, hreg, hoff⟩)
        subst hihd; subst hreg; subst hoff
        rw [if_pos hact, if_pos hact]
        have hPres : ∀ (s : BlockState),
            (tl.foldl (fun acc k =>
                if active k then acc.writeMemTyped dtype (regionFn k) (offsetFn k) (valueFn k)
                else acc) s).mem (regionFn i) (offsetFn i) = s.mem (regionFn i) (offsetFn i) := by
          intro s
          have hw := BlockState.foldl_writeMemTypedAt_masked_writeWithin
            (P := fun a => a ≠ (regionFn i, offsetFn i))
            dtype regionFn offsetFn valueFn active tl s
            (fun k hk hka heq => htl ⟨k, hk, hka, congrArg Prod.fst heq, congrArg Prod.snd heq⟩)
          exact (hw (regionFn i) (offsetFn i) (fun h => h rfl)).symm
        rw [hPres, hPres]
        cases dtype <;> simp [BlockState.writeMemTyped, BlockState.writeMemAs]

private theorem foldl_writeMemTyped_agreeOn_union {α : Type} {P : WriteFootprint}
    (dtype : TileDType) (regionFn : α → RegionName) (offsetFn : α → Nat)
    (valueFn : α → TileCarrier dtype) (active : α → Bool)
    (l : List α) {s₁ s₂ : BlockState}
    (hag : s₁.AgreeOn (fun r o => P (r, o)) s₂) :
    let step := fun (s : BlockState) => l.foldl (fun acc i =>
      if active i then acc.writeMemTyped dtype (regionFn i) (offsetFn i) (valueFn i) else acc) s
    let S : WriteFootprint := fun a => ∃ i ∈ l, active i = Bool.true ∧ (regionFn i, offsetFn i) = a
    (step s₁).AgreeOn (fun r o => P (r, o) ∨ S (r, o)) (step s₂) := by
  intro step S
  have hc₁ := foldl_writeMemTyped_control dtype regionFn offsetFn valueFn active l s₁
  have hc₂ := foldl_writeMemTyped_control dtype regionFn offsetFn valueFn active l s₂
  refine ⟨?_, hc₁.1.trans (hag.regs.trans hc₂.1.symm), hc₁.2.1.trans (hag.pids.trans hc₂.2.1.symm),
    hc₁.2.2.2.trans (hag.undef.trans hc₂.2.2.2.symm), hc₁.2.2.1.trans (hag.numPids.trans hc₂.2.2.1.symm)⟩
  intro r o hPS
  by_cases hS : S (r, o)
  · rcases hS with ⟨i, hi, hact, heq⟩
    exact foldl_writeMemTyped_hit_congr dtype regionFn offsetFn valueFn active l s₁ s₂ r o
      ⟨i, hi, hact, congrArg Prod.fst heq, congrArg Prod.snd heq⟩
  · have hP : P (r, o) := hPS.resolve_right hS
    have hw₁ := BlockState.foldl_writeMemTypedAt_masked_writeWithin (P := S)
      dtype regionFn offsetFn valueFn active l s₁ (fun i hi hact => ⟨i, hi, hact, rfl⟩)
    have hw₂ := BlockState.foldl_writeMemTypedAt_masked_writeWithin (P := S)
      dtype regionFn offsetFn valueFn active l s₂ (fun i hi hact => ⟨i, hi, hact, rfl⟩)
    rw [← hw₁ r o hS, ← hw₂ r o hS]
    exact hag.mem hP

private theorem StmtsStruct.store_ptr_mask {R W Hit : WriteFootprint}
    {d : TileDType} {sh : TileShape} {ptr : Op .ptr sh} {val : Op d sh} {maskOp : Op .bool sh}
    {ptrs : Tile .ptr sh} {masks : Tile .bool sh}
    {rest : List Stmt} {s : BlockState} {Q : BlockState → Prop}
    (hval : ∃ v, evalOp val s = some v)
    (hvalRead : val.ReadsWithin R s)
    (hmask : evalOp maskOp s = some masks)
    (hmaskRead : maskOp.ReadsWithin R s)
    (hptr : evalOp ptr s = some ptrs)
    (hptrRead : ptr.ReadsWithin R s)
    (hW : ∀ i, masks.data i = Bool.true → W (ptrs.data i))
    (hrest : ∀ s', s'.regs = s.regs → s'.pids = s.pids → s'.numPids = s.numPids →
      s'.undef = s.undef →
      (∀ r o, (∀ i : TileIndex sh, masks.data i = Bool.true → ptrs.data i ≠ (r, o)) → s'.mem r o = s.mem r o) →
      StmtsStruct R W (fun a => Hit a ∧ ¬ (∃ i : TileIndex sh, masks.data i = Bool.true ∧ ptrs.data i = a)) rest s' Q) :
    StmtsStruct R W Hit (.store d sh (.ptr ptr) val (.mask maskOp) :: rest) s Q := by
  rcases hval with ⟨values, hvalEq⟩
  let sMid := (TileShape.allIndices sh).foldl
    (fun acc i => if masks.data i then acc.writeMemTyped d (ptrs.data i).1 (ptrs.data i).2 (values.data i) else acc) s
  have hstep : stepStmt (.store d sh (.ptr ptr) val (.mask maskOp)) s = some sMid := by
    simp only [stepStmt, hvalEq, hmask, hptr, Option.bind_eq_bind, Option.bind_some, Option.map_some, sMid]
  have hctrl := foldl_writeMemTyped_control d (fun i => (ptrs.data i).1) (fun i => (ptrs.data i).2)
    (fun i => values.data i) (fun i => masks.data i) (TileShape.allIndices sh) s
  have hwMid : BlockState.WriteWithin W s sMid :=
    BlockState.foldl_writeMemTypedAt_masked_writeWithin d (fun i => (ptrs.data i).1)
      (fun i => (ptrs.data i).2) (fun i => values.data i) (fun i => masks.data i)
      (TileShape.allIndices sh) s (fun i _ hm => hW i hm)
  have hPres : ∀ r o, (∀ i : TileIndex sh, masks.data i = Bool.true → ptrs.data i ≠ (r, o)) → sMid.mem r o = s.mem r o := by
    intro r o hne
    have hw := BlockState.foldl_writeMemTypedAt_masked_writeWithin
      (P := fun a => a ≠ (r, o)) d (fun i => (ptrs.data i).1) (fun i => (ptrs.data i).2)
      (fun i => values.data i) (fun i => masks.data i) (TileShape.allIndices sh) s
      (fun i _ hm => hne i hm)
    exact (hw r o (fun h => h rfl)).symm
  obtain ⟨t, ht, hwRest, hp, hnp, hu, hQ, hloc⟩ := hrest sMid hctrl.1 hctrl.2.1 hctrl.2.2.1 hctrl.2.2.2 hPres
  refine ⟨t, (stepStmts.cons_some hstep).trans ht, BlockState.writeWithin_trans hwMid hwRest,
    hp.trans hctrl.2.1, hnp.trans hctrl.2.2.1, hu.trans hctrl.2.2.2, hQ, ?_⟩
  intro P s₂ hRP hag
  have hagR : s.AgreeOn (fun r o => R (r, o)) s₂ := agreeOn_mono hRP hag
  have hval₂ : evalOp val s₂ = some values := (hvalRead s₂ hagR).trans hvalEq
  have hmask₂ : evalOp maskOp s₂ = some masks := (hmaskRead s₂ hagR).trans hmask
  have hptr₂ : evalOp ptr s₂ = some ptrs := (hptrRead s₂ hagR).trans hptr
  let sMid₂ := (TileShape.allIndices sh).foldl
    (fun acc i => if masks.data i then acc.writeMemTyped d (ptrs.data i).1 (ptrs.data i).2 (values.data i) else acc) s₂
  have hstep₂ : stepStmt (.store d sh (.ptr ptr) val (.mask maskOp)) s₂ = some sMid₂ := by
    simp only [stepStmt, hval₂, hmask₂, hptr₂, Option.bind_eq_bind, Option.bind_some, Option.map_some, sMid₂]
  have hagMid := foldl_writeMemTyped_agreeOn_union d (fun i => (ptrs.data i).1) (fun i => (ptrs.data i).2)
    (fun i => values.data i) (fun i => masks.data i) (TileShape.allIndices sh) hag
  let S : WriteFootprint := fun a => ∃ i : TileIndex sh, masks.data i = Bool.true ∧ ptrs.data i = a
  have hagMid' : sMid.AgreeOn (fun r o => P (r, o) ∨ S (r, o)) sMid₂ :=
    agreeOn_mono (fun _ h => Or.elim h Or.inl (fun ⟨i, hm, heq⟩ => Or.inr ⟨i, TileShape.mem_allIndices sh i, hm, heq⟩)) hagMid
  obtain ⟨t₂, ht₂, hagFin⟩ := hloc (fun a => P a ∨ S a) sMid₂ (fun a ha => Or.inl (hRP a ha)) hagMid'
  refine ⟨t₂, (stepStmts.cons_some hstep₂).trans ht₂, agreeOn_mono ?_ hagFin⟩
  intro a h
  rcases h with hP | hHit
  · exact Or.inl (Or.inl hP)
  · by_cases hSa : S a
    · exact Or.inl (Or.inr hSa)
    · exact Or.inr ⟨hHit, hSa⟩

private theorem StmtsStruct.store_region_mask {R W Hit : WriteFootprint}
    {d : TileDType} {sh : TileShape} {reg : Region d} {off : Op .nat sh}
    {val : Op d sh} {maskOp : Op .bool sh}
    {offs : Tile .nat sh} {masks : Tile .bool sh}
    {rest : List Stmt} {s : BlockState} {Q : BlockState → Prop}
    (hval : ∃ v, evalOp val s = some v)
    (hvalRead : val.ReadsWithin R s)
    (hmask : evalOp maskOp s = some masks)
    (hmaskRead : maskOp.ReadsWithin R s)
    (hoff : evalOp off s = some offs)
    (hoffRead : off.ReadsWithin R s)
    (hW : ∀ i, masks.data i = Bool.true → W (Region.cast reg, offs.data i))
    (hrest : ∀ s', s'.regs = s.regs → s'.pids = s.pids → s'.numPids = s.numPids →
      s'.undef = s.undef →
      StmtsStruct R W (fun a => Hit a ∧ ¬ (∃ i : TileIndex sh, masks.data i = Bool.true ∧ (Region.cast reg, offs.data i) = a)) rest s' Q) :
    StmtsStruct R W Hit (.store d sh (.region reg off) val (.mask maskOp) :: rest) s Q := by
  rcases hval with ⟨values, hvalEq⟩
  let sMid := (TileShape.allIndices sh).foldl
    (fun acc i => if masks.data i then acc.writeMemTyped d (Region.cast reg) (offs.data i) (values.data i) else acc) s
  have hstep : stepStmt (.store d sh (.region reg off) val (.mask maskOp)) s = some sMid := by
    simp only [stepStmt, hvalEq, hmask, hoff, Option.bind_eq_bind, Option.bind_some, Option.map_some, sMid]
  have hctrl := foldl_writeMemTyped_control d (fun _ => Region.cast reg) (fun i => offs.data i)
    (fun i => values.data i) (fun i => masks.data i) (TileShape.allIndices sh) s
  have hwMid : BlockState.WriteWithin W s sMid :=
    BlockState.foldl_writeMemTypedAt_masked_writeWithin d (fun _ => Region.cast reg)
      (fun i => offs.data i) (fun i => values.data i) (fun i => masks.data i)
      (TileShape.allIndices sh) s (fun i _ hm => hW i hm)
  obtain ⟨t, ht, hwRest, hp, hnp, hu, hQ, hloc⟩ := hrest sMid hctrl.1 hctrl.2.1 hctrl.2.2.1 hctrl.2.2.2
  refine ⟨t, (stepStmts.cons_some hstep).trans ht, BlockState.writeWithin_trans hwMid hwRest,
    hp.trans hctrl.2.1, hnp.trans hctrl.2.2.1, hu.trans hctrl.2.2.2, hQ, ?_⟩
  intro P s₂ hRP hag
  have hagR : s.AgreeOn (fun r o => R (r, o)) s₂ := agreeOn_mono hRP hag
  have hval₂ : evalOp val s₂ = some values := (hvalRead s₂ hagR).trans hvalEq
  have hmask₂ : evalOp maskOp s₂ = some masks := (hmaskRead s₂ hagR).trans hmask
  have hoff₂ : evalOp off s₂ = some offs := (hoffRead s₂ hagR).trans hoff
  let sMid₂ := (TileShape.allIndices sh).foldl
    (fun acc i => if masks.data i then acc.writeMemTyped d (Region.cast reg) (offs.data i) (values.data i) else acc) s₂
  have hstep₂ : stepStmt (.store d sh (.region reg off) val (.mask maskOp)) s₂ = some sMid₂ := by
    simp only [stepStmt, hval₂, hmask₂, hoff₂, Option.bind_eq_bind, Option.bind_some, Option.map_some, sMid₂]
  have hagMid := foldl_writeMemTyped_agreeOn_union d (fun _ => Region.cast reg) (fun i => offs.data i)
    (fun i => values.data i) (fun i => masks.data i) (TileShape.allIndices sh) hag
  let S : WriteFootprint := fun a => ∃ i : TileIndex sh, masks.data i = Bool.true ∧ (Region.cast reg, offs.data i) = a
  have hagMid' : sMid.AgreeOn (fun r o => P (r, o) ∨ S (r, o)) sMid₂ :=
    agreeOn_mono (fun _ h => Or.elim h Or.inl (fun ⟨i, hm, heq⟩ => Or.inr ⟨i, TileShape.mem_allIndices sh i, hm, heq⟩)) hagMid
  obtain ⟨t₂, ht₂, hagFin⟩ := hloc (fun a => P a ∨ S a) sMid₂ (fun a ha => Or.inl (hRP a ha)) hagMid'
  refine ⟨t₂, (stepStmts.cons_some hstep₂).trans ht₂, agreeOn_mono ?_ hagFin⟩
  intro a h
  rcases h with hP | hHit
  · exact Or.inl (Or.inl hP)
  · by_cases hSa : S a
    · exact Or.inl (Or.inr hSa)
    · exact Or.inr ⟨hHit, hSa⟩

private theorem StmtsStruct.store_region_none {R W Hit : WriteFootprint}
    {d : TileDType} {sh : TileShape} {reg : Region d} {off : Op .nat sh}
    {val : Op d sh} {offs : Tile .nat sh}
    {rest : List Stmt} {s : BlockState} {Q : BlockState → Prop}
    (hval : ∃ v, evalOp val s = some v)
    (hvalRead : val.ReadsWithin R s)
    (hoff : evalOp off s = some offs)
    (hoffRead : off.ReadsWithin R s)
    (hW : ∀ i, W (Region.cast reg, offs.data i))
    (hrest : ∀ s', s'.regs = s.regs → s'.pids = s.pids → s'.numPids = s.numPids →
      s'.undef = s.undef →
      StmtsStruct R W (fun a => Hit a ∧ ¬ (∃ i : TileIndex sh, (Region.cast reg, offs.data i) = a)) rest s' Q) :
    StmtsStruct R W Hit (.store d sh (.region reg off) val .none :: rest) s Q := by
  rcases hval with ⟨values, hvalEq⟩
  let sMid := (TileShape.allIndices sh).foldl
    (fun acc i => if Bool.true then acc.writeMemTyped d (Region.cast reg) (offs.data i) (values.data i) else acc) s
  have hstep : stepStmt (.store d sh (.region reg off) val .none) s = some sMid := by
    simp only [stepStmt, hvalEq, hoff, Option.bind_eq_bind, Option.bind_some, sMid]
  have hctrl := foldl_writeMemTyped_control d (fun _ => Region.cast reg) (fun i => offs.data i)
    (fun i => values.data i) (fun _ => Bool.true) (TileShape.allIndices sh) s
  have hwMid : BlockState.WriteWithin W s sMid :=
    BlockState.foldl_writeMemTypedAt_masked_writeWithin d (fun _ => Region.cast reg)
      (fun i => offs.data i) (fun i => values.data i) (fun _ => Bool.true)
      (TileShape.allIndices sh) s (fun i _ _ => hW i)
  obtain ⟨t, ht, hwRest, hp, hnp, hu, hQ, hloc⟩ := hrest sMid hctrl.1 hctrl.2.1 hctrl.2.2.1 hctrl.2.2.2
  refine ⟨t, (stepStmts.cons_some hstep).trans ht, BlockState.writeWithin_trans hwMid hwRest,
    hp.trans hctrl.2.1, hnp.trans hctrl.2.2.1, hu.trans hctrl.2.2.2, hQ, ?_⟩
  intro P s₂ hRP hag
  have hagR : s.AgreeOn (fun r o => R (r, o)) s₂ := agreeOn_mono hRP hag
  have hval₂ : evalOp val s₂ = some values := (hvalRead s₂ hagR).trans hvalEq
  have hoff₂ : evalOp off s₂ = some offs := (hoffRead s₂ hagR).trans hoff
  let sMid₂ := (TileShape.allIndices sh).foldl
    (fun acc i => if Bool.true then acc.writeMemTyped d (Region.cast reg) (offs.data i) (values.data i) else acc) s₂
  have hstep₂ : stepStmt (.store d sh (.region reg off) val .none) s₂ = some sMid₂ := by
    simp only [stepStmt, hval₂, hoff₂, Option.bind_eq_bind, Option.bind_some, sMid₂]
  have hagMid := foldl_writeMemTyped_agreeOn_union d (fun _ => Region.cast reg) (fun i => offs.data i)
    (fun i => values.data i) (fun _ => Bool.true) (TileShape.allIndices sh) hag
  let S : WriteFootprint := fun a => ∃ i : TileIndex sh, (Region.cast reg, offs.data i) = a
  have hagMid' : sMid.AgreeOn (fun r o => P (r, o) ∨ S (r, o)) sMid₂ :=
    agreeOn_mono (fun _ h => Or.elim h Or.inl (fun ⟨i, heq⟩ => Or.inr ⟨i, TileShape.mem_allIndices sh i, rfl, heq⟩)) hagMid
  obtain ⟨t₂, ht₂, hagFin⟩ := hloc (fun a => P a ∨ S a) sMid₂ (fun a ha => Or.inl (hRP a ha)) hagMid'
  refine ⟨t₂, (stepStmts.cons_some hstep₂).trans ht₂, agreeOn_mono ?_ hagFin⟩
  intro a h
  rcases h with hP | hHit
  · exact Or.inl (Or.inl hP)
  · by_cases hSa : S a
    · exact Or.inl (Or.inr hSa)
    · exact Or.inr ⟨hHit, hSa⟩

private theorem forRangeAux_struct {R W : WriteFootprint}
    {idx : RegName} {stop step : Nat} {body : List Stmt}
    {StepHit : Nat → WriteFootprint} {Pinv : Nat → BlockState → Prop}
    (hstep : step ≠ 0)
    (hbody : ∀ cur u, cur < stop → Pinv cur u →
      StmtsStruct R W (StepHit cur) body (u.setReg idx .nat [] (Tile.scalar cur))
        (fun u' => Pinv (cur + step) u')) :
    ∀ cur u, Pinv cur u →
      ∃ final u_end,
        stepForRangeAux idx cur stop step body u = some u_end ∧
        BlockState.WriteWithin W u u_end ∧
        u_end.pids = u.pids ∧ u_end.numPids = u.numPids ∧ u_end.undef = u.undef ∧
        stop ≤ final ∧ Pinv final u_end ∧
        ∀ (P : WriteFootprint) (u₂ : BlockState),
          (∀ a, R a → P a) →
          u.AgreeOn (fun r o => P (r, o)) u₂ →
          ∃ u_end₂, stepForRangeAux idx cur stop step body u₂ = some u_end₂ ∧
            u_end.AgreeOn (fun r o => P (r, o) ∨
              ∃ k : Nat, cur + k * step < stop ∧ StepHit (cur + k * step) (r, o)) u_end₂ := by
  have hpos : 0 < step := Nat.pos_of_ne_zero hstep
  have key : ∀ m cur u, stop - cur = m → Pinv cur u →
      ∃ final u_end,
        stepForRangeAux idx cur stop step body u = some u_end ∧
        BlockState.WriteWithin W u u_end ∧
        u_end.pids = u.pids ∧ u_end.numPids = u.numPids ∧ u_end.undef = u.undef ∧
        stop ≤ final ∧ Pinv final u_end ∧
        ∀ (P : WriteFootprint) (u₂ : BlockState),
          (∀ a, R a → P a) →
          u.AgreeOn (fun r o => P (r, o)) u₂ →
          ∃ u_end₂, stepForRangeAux idx cur stop step body u₂ = some u_end₂ ∧
            u_end.AgreeOn (fun r o => P (r, o) ∨
              ∃ k : Nat, cur + k * step < stop ∧ StepHit (cur + k * step) (r, o)) u_end₂ := by
    intro m
    induction m using Nat.strong_induction_on with
    | h m ih =>
      intro cur u hm hP
      by_cases hdone : stop ≤ cur
      · refine ⟨cur, u, stepForRangeAux.step_ge hstep hdone, BlockState.writeWithin_refl W u,
          rfl, rfl, rfl, hdone, hP, ?_⟩
        intro P u₂ _ hag
        refine ⟨u₂, stepForRangeAux.step_ge hstep hdone, agreeOn_mono ?_ hag⟩
        intro a h
        rcases h with hPa | ⟨k, hklt, _⟩
        · exact hPa
        · omega
      · have hlt : cur < stop := Nat.lt_of_not_ge hdone
        obtain ⟨u', hstepB, hwB, hpB, hnpB, huB, hP', hlocB⟩ := hbody cur u hlt hP
        obtain ⟨final, u_end, haux, hwE, hpE, hnpE, huE, hfin, hPfin, hlocE⟩ :=
          ih (stop - (cur + step)) (by omega) (cur + step) u' rfl hP'
        refine ⟨final, u_end, ?_, BlockState.writeWithin_trans hwB hwE,
          hpE.trans hpB, hnpE.trans hnpB, huE.trans huB, hfin, hPfin, ?_⟩
        · rw [stepForRangeAux.step_lt hstep hlt, hstepB]; exact haux
        · intro P u₂ hRP hag
          obtain ⟨u₂', hstepB₂, hag'⟩ := hlocB P (u₂.setReg idx .nat [] (Tile.scalar cur))
            hRP (agreeOn_setReg hag idx .nat [] (Tile.scalar cur))
          obtain ⟨u_end₂, haux₂, hagE⟩ := hlocE (fun a => P a ∨ StepHit cur a) u₂'
            (fun a ha => Or.inl (hRP a ha)) hag'
          refine ⟨u_end₂, ?_, agreeOn_mono ?_ hagE⟩
          · rw [stepForRangeAux.step_lt hstep hlt, hstepB₂]; exact haux₂
          · intro a h
            rcases h with hPa | ⟨k, hklt, hkHit⟩
            · exact Or.inl (Or.inl hPa)
            · cases k with
              | zero =>
                simp only [Nat.zero_mul, Nat.add_zero] at hkHit
                exact Or.inl (Or.inr hkHit)
              | succ k' =>
                have heq : cur + (k' + 1) * step = cur + step + k' * step := by
                  rw [Nat.add_mul, Nat.one_mul, Nat.add_comm (k' * step) step, Nat.add_assoc]
                rw [heq] at hklt hkHit
                exact Or.inr ⟨k', hklt, hkHit⟩
  intro cur u hP
  exact key (stop - cur) cur u rfl hP

private theorem forRangeIntAux_struct {R W : WriteFootprint}
    {idx : RegName} {stop : Int} {step : Nat} {body : List Stmt}
    {StepHit : Int → WriteFootprint} {Pinv : Int → BlockState → Prop}
    (hstep : step ≠ 0)
    (hbody : ∀ cur u, cur < stop → Pinv cur u →
      StmtsStruct R W (StepHit cur) body (u.setReg idx .int [] (Tile.scalar cur))
        (fun u' => Pinv (cur + step) u')) :
    ∀ cur u, Pinv cur u →
      ∃ final u_end,
        stepForRangeIntAux idx cur stop step body u = some u_end ∧
        BlockState.WriteWithin W u u_end ∧
        u_end.pids = u.pids ∧ u_end.numPids = u.numPids ∧ u_end.undef = u.undef ∧
        stop ≤ final ∧ Pinv final u_end ∧
        ∀ (P : WriteFootprint) (u₂ : BlockState),
          (∀ a, R a → P a) →
          u.AgreeOn (fun r o => P (r, o)) u₂ →
          ∃ u_end₂, stepForRangeIntAux idx cur stop step body u₂ = some u_end₂ ∧
            u_end.AgreeOn (fun r o => P (r, o) ∨
              ∃ k : Nat, cur + (k * step : Nat) < stop ∧ StepHit (cur + (k * step : Nat)) (r, o)) u_end₂ := by
  have hpos : 0 < step := Nat.pos_of_ne_zero hstep
  have key : ∀ m cur u, (stop - cur).toNat = m → Pinv cur u →
      ∃ final u_end,
        stepForRangeIntAux idx cur stop step body u = some u_end ∧
        BlockState.WriteWithin W u u_end ∧
        u_end.pids = u.pids ∧ u_end.numPids = u.numPids ∧ u_end.undef = u.undef ∧
        stop ≤ final ∧ Pinv final u_end ∧
        ∀ (P : WriteFootprint) (u₂ : BlockState),
          (∀ a, R a → P a) →
          u.AgreeOn (fun r o => P (r, o)) u₂ →
          ∃ u_end₂, stepForRangeIntAux idx cur stop step body u₂ = some u_end₂ ∧
            u_end.AgreeOn (fun r o => P (r, o) ∨
              ∃ k : Nat, cur + (k * step : Nat) < stop ∧ StepHit (cur + (k * step : Nat)) (r, o)) u_end₂ := by
    intro m
    induction m using Nat.strong_induction_on with
    | h m ih =>
      intro cur u hm hP
      by_cases hdone : stop ≤ cur
      · refine ⟨cur, u, stepForRangeIntAux.step_ge hstep hdone, BlockState.writeWithin_refl W u,
          rfl, rfl, rfl, hdone, hP, ?_⟩
        intro P u₂ _ hag
        refine ⟨u₂, stepForRangeIntAux.step_ge hstep hdone, agreeOn_mono ?_ hag⟩
        intro a h
        rcases h with hPa | ⟨k, hklt, _⟩
        · exact hPa
        · omega
      · have hlt : cur < stop := Int.lt_of_not_ge hdone
        obtain ⟨u', hstepB, hwB, hpB, hnpB, huB, hP', hlocB⟩ := hbody cur u hlt hP
        obtain ⟨final, u_end, haux, hwE, hpE, hnpE, huE, hfin, hPfin, hlocE⟩ :=
          ih (stop - (cur + step)).toNat (by omega) (cur + step) u' rfl hP'
        refine ⟨final, u_end, ?_, BlockState.writeWithin_trans hwB hwE,
          hpE.trans hpB, hnpE.trans hnpB, huE.trans huB, hfin, hPfin, ?_⟩
        · rw [stepForRangeIntAux.step_lt hstep hlt, hstepB]; exact haux
        · intro P u₂ hRP hag
          obtain ⟨u₂', hstepB₂, hag'⟩ := hlocB P (u₂.setReg idx .int [] (Tile.scalar cur))
            hRP (agreeOn_setReg hag idx .int [] (Tile.scalar cur))
          obtain ⟨u_end₂, haux₂, hagE⟩ := hlocE (fun a => P a ∨ StepHit cur a) u₂'
            (fun a ha => Or.inl (hRP a ha)) hag'
          refine ⟨u_end₂, ?_, agreeOn_mono ?_ hagE⟩
          · rw [stepForRangeIntAux.step_lt hstep hlt, hstepB₂]; exact haux₂
          · intro a h
            rcases h with hPa | ⟨k, hklt, hkHit⟩
            · exact Or.inl (Or.inl hPa)
            · cases k with
              | zero =>
                simp only [Nat.zero_mul, Nat.cast_zero, Int.add_zero] at hkHit
                exact Or.inl (Or.inr hkHit)
              | succ k' =>
                have heq : cur + (((k' + 1) * step : Nat) : Int) = cur + (step : Int) + ((k' * step : Nat) : Int) := by
                  have hnat : (k' + 1) * step = step + k' * step := by
                    rw [Nat.add_mul, Nat.one_mul, Nat.add_comm]
                  rw [hnat, Nat.cast_add, Int.add_assoc]
                rw [heq] at hklt hkHit
                exact Or.inr ⟨k', hklt, hkHit⟩
  intro cur u hP
  exact key (stop - cur).toNat cur u rfl hP

private theorem StmtsStruct.forRangeDyn_cons {R W Hit : WriteFootprint}
    {idx : RegName} {startOp stopOp stepOp : Op .nat []} {body rest : List Stmt}
    {sv ev stv : Tile .nat []} {s : BlockState} {Q : BlockState → Prop}
    (hstart : evalOp startOp s = some sv) (hstartRead : startOp.ReadsWithin R s)
    (hstop : evalOp stopOp s = some ev) (hstopRead : stopOp.ReadsWithin R s)
    (hstep : evalOp stepOp s = some stv) (hstepRead : stepOp.ReadsWithin R s)
    (hstepPos : (stv.data PUnit.unit : Nat) ≠ 0)
    (Pinv : Nat → BlockState → Prop)
    (hinit : Pinv (sv.data PUnit.unit) s)
    (hbody : ∀ (cur : Nat) u, cur < (ev.data PUnit.unit : Nat) → Pinv cur u →
      StmtsStruct R W (fun _ => False) body (u.setReg idx .nat [] (Tile.scalar cur))
        (fun u' => Pinv (cur + (stv.data PUnit.unit : Nat)) u'))
    (hrest : ∀ (final : Nat) u, (ev.data PUnit.unit : Nat) ≤ final → Pinv final u →
      u.pids = s.pids → u.numPids = s.numPids → u.undef = s.undef →
      StmtsStruct R W Hit rest u Q) :
    StmtsStruct R W Hit (.forRangeDyn idx startOp stopOp stepOp body :: rest) s Q := by
  obtain ⟨final, u, hloop, hwL, hpL, hnpL, huL, hfin, hPfin, hlocL⟩ :=
    forRangeAux_struct (StepHit := fun _ _ => False) hstepPos hbody (sv.data PUnit.unit) s hinit
  obtain ⟨t, ht, hwR, hpR, hnpR, huR, hQ, hlocR⟩ := hrest final u hfin hPfin hpL hnpL huL
  have hstepStmt : stepStmt (.forRangeDyn idx startOp stopOp stepOp body) s = some u := by
    simp only [stepStmt, hstart, hstop, hstep, Option.bind_eq_bind, Option.bind_some]
    exact hloop
  refine ⟨t, (stepStmts.cons_some hstepStmt).trans ht, BlockState.writeWithin_trans hwL hwR,
    hpR.trans hpL, hnpR.trans hnpL, huR.trans huL, hQ, ?_⟩
  intro P s₂ hRP hag
  have hagR : s.AgreeOn (fun r o => R (r, o)) s₂ := agreeOn_mono hRP hag
  have hs₂ : evalOp startOp s₂ = some sv := (hstartRead s₂ hagR).trans hstart
  have he₂ : evalOp stopOp s₂ = some ev := (hstopRead s₂ hagR).trans hstop
  have hst₂ : evalOp stepOp s₂ = some stv := (hstepRead s₂ hagR).trans hstep
  obtain ⟨u₂, hloop₂, hagU⟩ := hlocL P s₂ hRP hag
  have hagU' : u.AgreeOn (fun r o => P (r, o)) u₂ := agreeOn_mono (fun _ h => Or.inl h) hagU
  obtain ⟨t₂, ht₂, hagT⟩ := hlocR P u₂ hRP hagU'
  have hstepStmt₂ : stepStmt (.forRangeDyn idx startOp stopOp stepOp body) s₂ = some u₂ := by
    simp only [stepStmt, hs₂, he₂, hst₂, Option.bind_eq_bind, Option.bind_some]
    exact hloop₂
  exact ⟨t₂, (stepStmts.cons_some hstepStmt₂).trans ht₂, hagT⟩

private theorem StmtsStruct.forRangeDyn_cons_hit {R W Hit : WriteFootprint}
    {idx : RegName} {startOp stopOp stepOp : Op .nat []} {body rest : List Stmt}
    {sv ev stv : Tile .nat []} {s : BlockState} {Q : BlockState → Prop}
    (hstart : evalOp startOp s = some sv) (hstartRead : startOp.ReadsWithin R s)
    (hstop : evalOp stopOp s = some ev) (hstopRead : stopOp.ReadsWithin R s)
    (hstep : evalOp stepOp s = some stv) (hstepRead : stepOp.ReadsWithin R s)
    (hstepPos : (stv.data PUnit.unit : Nat) ≠ 0)
    (StepHit : Nat → WriteFootprint)
    (Pinv : Nat → BlockState → Prop)
    (hinit : Pinv (sv.data PUnit.unit) s)
    (hbody : ∀ (cur : Nat) u, cur < (ev.data PUnit.unit : Nat) → Pinv cur u →
      StmtsStruct R W (StepHit cur) body (u.setReg idx .nat [] (Tile.scalar cur))
        (fun u' => Pinv (cur + (stv.data PUnit.unit : Nat)) u'))
    (hrest : ∀ (final : Nat) u, (ev.data PUnit.unit : Nat) ≤ final → Pinv final u →
      u.pids = s.pids → u.numPids = s.numPids → u.undef = s.undef →
      StmtsStruct R W
        (fun a => Hit a ∧ ¬ ∃ k : Nat,
          (sv.data PUnit.unit : Nat) + k * (stv.data PUnit.unit : Nat) < (ev.data PUnit.unit : Nat) ∧
          StepHit ((sv.data PUnit.unit : Nat) + k * (stv.data PUnit.unit : Nat)) a)
        rest u Q) :
    StmtsStruct R W Hit (.forRangeDyn idx startOp stopOp stepOp body :: rest) s Q := by
  obtain ⟨final, u, hloop, hwL, hpL, hnpL, huL, hfin, hPfin, hlocL⟩ :=
    forRangeAux_struct (StepHit := StepHit) hstepPos hbody (sv.data PUnit.unit) s hinit
  obtain ⟨t, ht, hwR, hpR, hnpR, huR, hQ, hlocR⟩ := hrest final u hfin hPfin hpL hnpL huL
  have hstepStmt : stepStmt (.forRangeDyn idx startOp stopOp stepOp body) s = some u := by
    simp only [stepStmt, hstart, hstop, hstep, Option.bind_eq_bind, Option.bind_some]
    exact hloop
  refine ⟨t, (stepStmts.cons_some hstepStmt).trans ht, BlockState.writeWithin_trans hwL hwR,
    hpR.trans hpL, hnpR.trans hnpL, huR.trans huL, hQ, ?_⟩
  intro P s₂ hRP hag
  have hagR : s.AgreeOn (fun r o => R (r, o)) s₂ := agreeOn_mono hRP hag
  have hs₂ : evalOp startOp s₂ = some sv := (hstartRead s₂ hagR).trans hstart
  have he₂ : evalOp stopOp s₂ = some ev := (hstopRead s₂ hagR).trans hstop
  have hst₂ : evalOp stepOp s₂ = some stv := (hstepRead s₂ hagR).trans hstep
  let LoopHit : WriteFootprint := fun a =>
    ∃ k : Nat, (sv.data PUnit.unit : Nat) + k * (stv.data PUnit.unit : Nat) < (ev.data PUnit.unit : Nat) ∧
      StepHit ((sv.data PUnit.unit : Nat) + k * (stv.data PUnit.unit : Nat)) a
  obtain ⟨u₂, hloop₂, hagU⟩ := hlocL P s₂ hRP hag
  obtain ⟨t₂, ht₂, hagT⟩ := hlocR (fun a => P a ∨ LoopHit a) u₂ (fun a ha => Or.inl (hRP a ha)) hagU
  have hstepStmt₂ : stepStmt (.forRangeDyn idx startOp stopOp stepOp body) s₂ = some u₂ := by
    simp only [stepStmt, hs₂, he₂, hst₂, Option.bind_eq_bind, Option.bind_some]
    exact hloop₂
  refine ⟨t₂, (stepStmts.cons_some hstepStmt₂).trans ht₂, agreeOn_mono ?_ hagT⟩
  intro a h
  rcases h with hPa | hHit
  · exact Or.inl (Or.inl hPa)
  · by_cases hL : LoopHit a
    · exact Or.inl (Or.inr hL)
    · exact Or.inr ⟨hHit, hL⟩

private theorem StmtsStruct.forRangeInt_cons {R W Hit : WriteFootprint}
    {idx : RegName} {startOp stopOp : Op .int []} {stepOp : Op .nat []} {body rest : List Stmt}
    {sv ev : Tile .int []} {stv : Tile .nat []} {s : BlockState} {Q : BlockState → Prop}
    (hstart : evalOp startOp s = some sv) (hstartRead : startOp.ReadsWithin R s)
    (hstop : evalOp stopOp s = some ev) (hstopRead : stopOp.ReadsWithin R s)
    (hstep : evalOp stepOp s = some stv) (hstepRead : stepOp.ReadsWithin R s)
    (hstepPos : (stv.data PUnit.unit : Nat) ≠ 0)
    (Pinv : Int → BlockState → Prop)
    (hinit : Pinv (sv.data PUnit.unit) s)
    (hbody : ∀ (cur : Int) u, cur < (ev.data PUnit.unit : Int) → Pinv cur u →
      StmtsStruct R W (fun _ => False) body (u.setReg idx .int [] (Tile.scalar cur))
        (fun u' => Pinv (cur + (stv.data PUnit.unit : Nat)) u'))
    (hrest : ∀ (final : Int) u, (ev.data PUnit.unit : Int) ≤ final → Pinv final u →
      u.pids = s.pids → u.numPids = s.numPids → u.undef = s.undef →
      StmtsStruct R W Hit rest u Q) :
    StmtsStruct R W Hit (.forRangeInt idx startOp stopOp stepOp body :: rest) s Q := by
  obtain ⟨final, u, hloop, hwL, hpL, hnpL, huL, hfin, hPfin, hlocL⟩ :=
    forRangeIntAux_struct (StepHit := fun _ _ => False) hstepPos hbody (sv.data PUnit.unit) s hinit
  obtain ⟨t, ht, hwR, hpR, hnpR, huR, hQ, hlocR⟩ := hrest final u hfin hPfin hpL hnpL huL
  have hstepStmt : stepStmt (.forRangeInt idx startOp stopOp stepOp body) s = some u := by
    simp only [stepForRangeIntAux.forRangeInt_unfold, hstart, hstop, hstep, Option.bind_some]
    exact hloop
  refine ⟨t, (stepStmts.cons_some hstepStmt).trans ht, BlockState.writeWithin_trans hwL hwR,
    hpR.trans hpL, hnpR.trans hnpL, huR.trans huL, hQ, ?_⟩
  intro P s₂ hRP hag
  have hagR : s.AgreeOn (fun r o => R (r, o)) s₂ := agreeOn_mono hRP hag
  have hs₂ : evalOp startOp s₂ = some sv := (hstartRead s₂ hagR).trans hstart
  have he₂ : evalOp stopOp s₂ = some ev := (hstopRead s₂ hagR).trans hstop
  have hst₂ : evalOp stepOp s₂ = some stv := (hstepRead s₂ hagR).trans hstep
  obtain ⟨u₂, hloop₂, hagU⟩ := hlocL P s₂ hRP hag
  have hagU' : u.AgreeOn (fun r o => P (r, o)) u₂ := agreeOn_mono (fun _ h => Or.inl h) hagU
  obtain ⟨t₂, ht₂, hagT⟩ := hlocR P u₂ hRP hagU'
  have hstepStmt₂ : stepStmt (.forRangeInt idx startOp stopOp stepOp body) s₂ = some u₂ := by
    simp only [stepForRangeIntAux.forRangeInt_unfold, hs₂, he₂, hst₂, Option.bind_some]
    exact hloop₂
  exact ⟨t₂, (stepStmts.cons_some hstepStmt₂).trans ht₂, hagT⟩

private theorem StmtsStruct.ifThen_constBool {R W Hit : WriteFootprint}
    {flag : Bool} {body rest : List Stmt} {s : BlockState} {Q Inv : BlockState → Prop}
    (hthen : flag = Bool.true → StmtsStruct R W (fun _ => False) body s Inv)
    (helse : flag = Bool.false → Inv s)
    (hrest : ∀ u, Inv u → u.pids = s.pids → u.numPids = s.numPids → u.undef = s.undef →
      StmtsStruct R W Hit rest u Q) :
    StmtsStruct R W Hit (.ifThen (.constBool flag) body :: rest) s Q := by
  cases flag
  · obtain ⟨t, ht, hwR, hpR, hnpR, huR, hQ, hlocR⟩ := hrest s (helse rfl) rfl rfl rfl
    have hstep : ∀ st : BlockState, stepStmt (.ifThen (.constBool Bool.false) body) st = some st := fun st => by
      simp only [stepStmt, evalOp, Option.bind_eq_bind, Option.bind_some, Tile.scalar,
        Bool.false_eq_true, ↓reduceIte]
    refine ⟨t, (stepStmts.cons_some (hstep s)).trans ht, hwR, hpR, hnpR, huR, hQ, ?_⟩
    intro P s₂ hRP hag
    obtain ⟨t₂, ht₂, hagT⟩ := hlocR P s₂ hRP hag
    exact ⟨t₂, (stepStmts.cons_some (hstep s₂)).trans ht₂, hagT⟩
  · obtain ⟨u, hu, hwB, hpB, hnpB, huB, hInv, hlocB⟩ := hthen rfl
    obtain ⟨t, ht, hwR, hpR, hnpR, huR, hQ, hlocR⟩ := hrest u hInv hpB hnpB huB
    have hstep : stepStmt (.ifThen (.constBool Bool.true) body) s = some u := by
      simp only [stepStmt, evalOp, Option.bind_eq_bind, Option.bind_some, Tile.scalar, ↓reduceIte]
      exact hu
    refine ⟨t, (stepStmts.cons_some hstep).trans ht, BlockState.writeWithin_trans hwB hwR,
      hpR.trans hpB, hnpR.trans hnpB, huR.trans huB, hQ, ?_⟩
    intro P s₂ hRP hag
    obtain ⟨u₂, hu₂, hagU⟩ := hlocB P s₂ hRP hag
    obtain ⟨t₂, ht₂, hagT⟩ := hlocR P u₂ hRP (agreeOn_mono (fun _ h => Or.inl h) hagU)
    have hstep₂ : stepStmt (.ifThen (.constBool Bool.true) body) s₂ = some u₂ := by
      simp only [stepStmt, evalOp, Option.bind_eq_bind, Option.bind_some, Tile.scalar, ↓reduceIte]
      exact hu₂
    exact ⟨t₂, (stepStmts.cons_some hstep₂).trans ht₂, hagT⟩

private theorem StmtsStruct.ifThen_cond_hit {R W Hit : WriteFootprint}
    {cond : Op .bool []} {vc : Tile .bool []} {body rest : List Stmt}
    {s : BlockState} {Q Inv : BlockState → Prop}
    (hc : evalOp cond s = some vc) (hcRead : cond.ReadsWithin R s)
    (HitBranch : WriteFootprint)
    (hthen : vc.data PUnit.unit = Bool.true → StmtsStruct R W HitBranch body s Inv)
    (helse : vc.data PUnit.unit = Bool.false → Inv s)
    (hrest : ∀ u, Inv u → u.pids = s.pids → u.numPids = s.numPids → u.undef = s.undef →
      StmtsStruct R W (fun a => Hit a ∧ ¬ (vc.data PUnit.unit = Bool.true ∧ HitBranch a)) rest u Q) :
    StmtsStruct R W Hit (.ifThen cond body :: rest) s Q := by
  cases hb : vc.data PUnit.unit
  · obtain ⟨t, ht, hwR, hpR, hnpR, huR, hQ, hlocR⟩ := hrest s (helse hb) rfl rfl rfl
    have hstep : stepStmt (.ifThen cond body) s = some s := by
      simp only [stepStmt, hc, Option.bind_eq_bind, Option.bind_some, hb, Bool.false_eq_true, ↓reduceIte]
    refine ⟨t, (stepStmts.cons_some hstep).trans ht, hwR, hpR, hnpR, huR, hQ, ?_⟩
    intro P s₂ hRP hag
    have hc₂ : evalOp cond s₂ = some vc := (hcRead s₂ (agreeOn_mono hRP hag)).trans hc
    have hstep₂ : stepStmt (.ifThen cond body) s₂ = some s₂ := by
      simp only [stepStmt, hc₂, Option.bind_eq_bind, Option.bind_some, hb, Bool.false_eq_true, ↓reduceIte]
    obtain ⟨t₂, ht₂, hagT⟩ := hlocR P s₂ hRP hag
    refine ⟨t₂, (stepStmts.cons_some hstep₂).trans ht₂, agreeOn_mono ?_ hagT⟩
    intro a h
    rcases h with hPa | hHit
    · exact Or.inl hPa
    · exact Or.inr ⟨hHit, fun ⟨hft, _⟩ => by rw [hb] at hft; cases hft⟩
  · obtain ⟨u, hu, hwB, hpB, hnpB, huB, hInv, hlocB⟩ := hthen hb
    obtain ⟨t, ht, hwR, hpR, hnpR, huR, hQ, hlocR⟩ := hrest u hInv hpB hnpB huB
    have hstep : stepStmt (.ifThen cond body) s = some u := by
      simp only [stepStmt, hc, Option.bind_eq_bind, Option.bind_some, hb, ↓reduceIte]
      exact hu
    refine ⟨t, (stepStmts.cons_some hstep).trans ht, BlockState.writeWithin_trans hwB hwR,
      hpR.trans hpB, hnpR.trans hnpB, huR.trans huB, hQ, ?_⟩
    intro P s₂ hRP hag
    have hc₂ : evalOp cond s₂ = some vc := (hcRead s₂ (agreeOn_mono hRP hag)).trans hc
    obtain ⟨u₂, hu₂, hagU⟩ := hlocB P s₂ hRP hag
    obtain ⟨t₂, ht₂, hagT⟩ := hlocR (fun a => P a ∨ HitBranch a) u₂ (fun a ha => Or.inl (hRP a ha)) hagU
    have hstep₂ : stepStmt (.ifThen cond body) s₂ = some u₂ := by
      simp only [stepStmt, hc₂, Option.bind_eq_bind, Option.bind_some, hb, ↓reduceIte]
      exact hu₂
    refine ⟨t₂, (stepStmts.cons_some hstep₂).trans ht₂, agreeOn_mono ?_ hagT⟩
    intro a h
    rcases h with hPa | hHit
    · exact Or.inl (Or.inl hPa)
    · by_cases hB : HitBranch a
      · exact Or.inl (Or.inr hB)
      · exact Or.inr ⟨hHit, fun ⟨_, hb'⟩ => hB hb'⟩

private theorem StmtsStruct.ifThenElse_constBool_hit {R W Hit : WriteFootprint}
    {flag : Bool} {thenB elseB rest : List Stmt} {s : BlockState} {Q Inv : BlockState → Prop}
    (HitBranch : WriteFootprint)
    (hthen : flag = Bool.true → StmtsStruct R W HitBranch thenB s Inv)
    (helse : flag = Bool.false → StmtsStruct R W HitBranch elseB s Inv)
    (hrest : ∀ u, Inv u → u.pids = s.pids → u.numPids = s.numPids → u.undef = s.undef →
      StmtsStruct R W (fun a => Hit a ∧ ¬ HitBranch a) rest u Q) :
    StmtsStruct R W Hit (.ifThenElse (.constBool flag) thenB elseB :: rest) s Q := by
  cases flag
  · obtain ⟨u, hu, hwB, hpB, hnpB, huB, hInv, hlocB⟩ := helse rfl
    obtain ⟨t, ht, hwR, hpR, hnpR, huR, hQ, hlocR⟩ := hrest u hInv hpB hnpB huB
    have hstep : stepStmt (.ifThenElse (.constBool Bool.false) thenB elseB) s = some u := by
      simp only [stepStmt, evalOp, Option.bind_eq_bind, Option.bind_some, Tile.scalar,
        Bool.false_eq_true, ↓reduceIte]
      exact hu
    refine ⟨t, (stepStmts.cons_some hstep).trans ht, BlockState.writeWithin_trans hwB hwR,
      hpR.trans hpB, hnpR.trans hnpB, huR.trans huB, hQ, ?_⟩
    intro P s₂ hRP hag
    obtain ⟨u₂, hu₂, hagU⟩ := hlocB P s₂ hRP hag
    obtain ⟨t₂, ht₂, hagT⟩ := hlocR (fun a => P a ∨ HitBranch a) u₂ (fun a ha => Or.inl (hRP a ha)) hagU
    have hstep₂ : stepStmt (.ifThenElse (.constBool Bool.false) thenB elseB) s₂ = some u₂ := by
      simp only [stepStmt, evalOp, Option.bind_eq_bind, Option.bind_some, Tile.scalar,
        Bool.false_eq_true, ↓reduceIte]
      exact hu₂
    refine ⟨t₂, (stepStmts.cons_some hstep₂).trans ht₂, agreeOn_mono ?_ hagT⟩
    intro a h
    rcases h with hPa | hHit
    · exact Or.inl (Or.inl hPa)
    · by_cases hB : HitBranch a
      · exact Or.inl (Or.inr hB)
      · exact Or.inr ⟨hHit, hB⟩
  · obtain ⟨u, hu, hwB, hpB, hnpB, huB, hInv, hlocB⟩ := hthen rfl
    obtain ⟨t, ht, hwR, hpR, hnpR, huR, hQ, hlocR⟩ := hrest u hInv hpB hnpB huB
    have hstep : stepStmt (.ifThenElse (.constBool Bool.true) thenB elseB) s = some u := by
      simp only [stepStmt, evalOp, Option.bind_eq_bind, Option.bind_some, Tile.scalar, ↓reduceIte]
      exact hu
    refine ⟨t, (stepStmts.cons_some hstep).trans ht, BlockState.writeWithin_trans hwB hwR,
      hpR.trans hpB, hnpR.trans hnpB, huR.trans huB, hQ, ?_⟩
    intro P s₂ hRP hag
    obtain ⟨u₂, hu₂, hagU⟩ := hlocB P s₂ hRP hag
    obtain ⟨t₂, ht₂, hagT⟩ := hlocR (fun a => P a ∨ HitBranch a) u₂ (fun a ha => Or.inl (hRP a ha)) hagU
    have hstep₂ : stepStmt (.ifThenElse (.constBool Bool.true) thenB elseB) s₂ = some u₂ := by
      simp only [stepStmt, evalOp, Option.bind_eq_bind, Option.bind_some, Tile.scalar, ↓reduceIte]
      exact hu₂
    refine ⟨t₂, (stepStmts.cons_some hstep₂).trans ht₂, agreeOn_mono ?_ hagT⟩
    intro a h
    rcases h with hPa | hHit
    · exact Or.inl (Or.inl hPa)
    · by_cases hB : HitBranch a
      · exact Or.inl (Or.inr hB)
      · exact Or.inr ⟨hHit, hB⟩

private theorem StmtsStruct.weaken_Q {R W Hit : WriteFootprint} {body : List Stmt}
    {s : BlockState} {Q₁ Q₂ : BlockState → Prop}
    (h : StmtsStruct R W Hit body s Q₁) (himp : ∀ u, Q₁ u → Q₂ u) :
    StmtsStruct R W Hit body s Q₂ := by
  obtain ⟨t, ht, hw, hp, hnp, hu, hQ, hloc⟩ := h
  exact ⟨t, ht, hw, hp, hnp, hu, himp t hQ, hloc⟩

private theorem StmtsStruct.toProgramStructural {k : Kernel} {R W : WriteFootprint} {s : BlockState}
    (h : StmtsStruct R W W k.body s (fun _ => True)) :
    ProgramStructural k W R s := by
  obtain ⟨F, hExec, hWrite, _, _, _, _, hLoc⟩ := h
  refine ⟨F, hExec, hWrite, fun m hAgree => ?_⟩
  let s₂ : BlockState := { s with mem := m }
  have hag : s.AgreeOn (fun r o => R (r, o)) s₂ :=
    ⟨fun r o hr => (hAgree r o hr).symm, rfl, rfl, rfl, rfl⟩
  obtain ⟨F', hExec', hAgreeF⟩ := hLoc R s₂ (fun _ h => h) hag
  exact ⟨F', hExec', fun r o hown => (hAgreeF.mem (Or.inr hown)).symm⟩

private theorem mkGridStructural
    (ck : ComputeKernel) (g : Grid) (s : BlockState)
    (halg : ck.toAlgorithm? = Except.ok ck.toAlgKernel)
    (writes readDom : GridIndex g → WriteFootprint)
    (hprog : ∀ (st : BlockState) (idx : GridIndex g),
      st.regs = s.regs → st.undef = s.undef →
      StmtsStruct (readDom idx) (writes idx) (writes idx)
        ck.toAlgKernel.body (st.withGridIndex idx) (fun _ => True))
    (hdisj : ∀ i j : GridIndex g, i ≠ j → WriteFootprint.disjoint (writes i) (writes j)) :
    GridStructural ck g s writes readDom := by
  refine GridStructural.ofProgram halg (fun st idx hregs hundef => ?_) hdisj
  obtain ⟨F, hExec, hWrite, _, _, _, _, hLoc⟩ := hprog st idx hregs hundef
  refine ⟨F, hExec, hWrite, fun m hAgree => ?_⟩
  let s₂ : BlockState := { st.withGridIndex idx with mem := m }
  have hag : (st.withGridIndex idx).AgreeOn (fun r o => readDom idx (r, o)) s₂ :=
    ⟨fun r o hr => (hAgree r o hr).symm, rfl, rfl, rfl, rfl⟩
  obtain ⟨F', hExec', hAgreeF⟩ := hLoc (readDom idx) s₂ (fun _ h => h) hag
  exact ⟨F', hExec', fun r o hown => (hAgreeF.mem (Or.inr hown)).symm⟩

/-! ### Stride, grid, and arithmetic helpers -/

private theorem row_col_injective {r₁ r₂ c₁ c₂ stride : Nat}
    (hc₁ : c₁ < stride) (hc₂ : c₂ < stride)
    (heq : r₁ * stride + c₁ = r₂ * stride + c₂) : r₁ = r₂ := by
  have hpos : 0 < stride := by omega
  have hdiv : (r₁ * stride + c₁) / stride = (r₂ * stride + c₂) / stride :=
    congrArg (· / stride) heq
  rw [Nat.mul_comm r₁ stride, Nat.mul_comm r₂ stride,
    Nat.mul_add_div hpos, Nat.mul_add_div hpos,
    Nat.div_eq_of_lt hc₁, Nat.div_eq_of_lt hc₂, Nat.add_zero, Nat.add_zero] at hdiv
  exact hdiv

private theorem row_col_lt_mul {r M c stride : Nat}
    (hr : r < M) (hc : c < stride) : r * stride + c < M * stride := by
  have h := Nat.mul_le_mul_right stride hr
  rw [Nat.succ_mul] at h
  omega

private theorem gridIndex1D_ne_pid0 {M : Nat} {i j : GridIndex ⟨[M]⟩} (hne : i ≠ j) :
    i.toPids 0 ≠ j.toPids 0 := by
  intro heq
  apply hne
  funext ax
  have hr : ({ dims := [M] } : Grid).rank = 1 := rfl
  have hlt : ax.val < 1 := by simpa only [hr] using ax.isLt
  have hax : ax = ⟨0, Nat.zero_lt_one⟩ := Fin.ext (by omega)
  subst hax
  have h1 : i.toPids 0 = (i ⟨0, Nat.zero_lt_one⟩).val :=
    GridIndex.toPids_in_rank i ⟨0, Nat.zero_lt_one⟩
  have h2 : j.toPids 0 = (j ⟨0, Nat.zero_lt_one⟩).val :=
    GridIndex.toPids_in_rank j ⟨0, Nat.zero_lt_one⟩
  exact Fin.ext (by omega)

private theorem gridIndex1D_pid0_lt {M : Nat} (i : GridIndex ⟨[M]⟩) :
    i.toPids 0 < M := by
  have h : i.toPids 0 = (i ⟨0, Nat.zero_lt_one⟩).val :=
    GridIndex.toPids_in_rank i ⟨0, Nat.zero_lt_one⟩
  have hlt : (i ⟨0, Nat.zero_lt_one⟩).val < M := (i ⟨0, Nat.zero_lt_one⟩).isLt
  omega

private theorem gridIndex2D_ne_pids {S H : Nat} {i j : GridIndex ⟨[S, H]⟩} (hne : i ≠ j) :
    i.toPids 0 ≠ j.toPids 0 ∨ i.toPids 1 ≠ j.toPids 1 := by
  by_contra h
  push Not at h
  apply hne
  funext ax
  have hr : ({ dims := [S, H] } : Grid).rank = 2 := rfl
  rcases ax with ⟨v, hv⟩
  have hlt : v < 2 := by simpa only [hr] using hv
  have h0 : v = 0 ∨ v = 1 := by omega
  rcases h0 with rfl | rfl
  · have h1 : i.toPids 0 = (i ⟨0, by rw [hr]; omega⟩).val :=
      GridIndex.toPids_in_rank i ⟨0, by rw [hr]; omega⟩
    have h2 : j.toPids 0 = (j ⟨0, by rw [hr]; omega⟩).val :=
      GridIndex.toPids_in_rank j ⟨0, by rw [hr]; omega⟩
    exact Fin.ext (by omega)
  · have h1 : i.toPids 1 = (i ⟨1, by rw [hr]; omega⟩).val :=
      GridIndex.toPids_in_rank i ⟨1, by rw [hr]; omega⟩
    have h2 : j.toPids 1 = (j ⟨1, by rw [hr]; omega⟩).val :=
      GridIndex.toPids_in_rank j ⟨1, by rw [hr]; omega⟩
    exact Fin.ext (by omega)

private theorem gridIndex2D_pid0_lt {S H : Nat} (i : GridIndex ⟨[S, H]⟩) :
    i.toPids 0 < S := by
  have hr : ({ dims := [S, H] } : Grid).rank = 2 := rfl
  have h : i.toPids 0 = (i ⟨0, by rw [hr]; omega⟩).val :=
    GridIndex.toPids_in_rank i ⟨0, by rw [hr]; omega⟩
  have hlt : (i ⟨0, by rw [hr]; omega⟩).val < S := (i ⟨0, by rw [hr]; omega⟩).isLt
  omega

private theorem gridIndex2D_pid1_lt {S H : Nat} (i : GridIndex ⟨[S, H]⟩) :
    i.toPids 1 < H := by
  have hr : ({ dims := [S, H] } : Grid).rank = 2 := rfl
  have h : i.toPids 1 = (i ⟨1, by rw [hr]; omega⟩).val :=
    GridIndex.toPids_in_rank i ⟨1, by rw [hr]; omega⟩
  have hlt : (i ⟨1, by rw [hr]; omega⟩).val < H := (i ⟨1, by rw [hr]; omega⟩).isLt
  omega

private theorem cdiv_pos {n b : Nat} (hn : 0 < n) (hb : 0 < b) : 0 < (n + b - 1) / b := by
  have hle : b ≤ n + b - 1 := by omega
  exact Nat.div_pos hle hb

private theorem int_natCast_mul_add_toNat (a b c : Nat) :
    ((a : Int) * (b : Int) + (c : Int)).toNat = a * b + c := by
  rw [← Int.natCast_mul, ← Int.natCast_add, Int.toNat_natCast]

private theorem int_natCast_tdiv (a b : Nat) :
    Int.tdiv (a : Int) (b : Int) = ((a / b : Nat) : Int) := by
  rfl

private theorem nat_div_mod_inj {a b d : Nat} (_hd : 0 < d)
    (hq : a / d = b / d) (hr : a % d = b % d) : a = b := by
  have h1 := Nat.div_add_mod a d
  have h2 := Nat.div_add_mod b d
  rw [hq, hr] at h1
  exact h1.symm.trans h2

/-- Concrete zero-binder initial state for non-vacuity witnesses. -/
private def witnessInitState : BlockState :=
  { mem := fun _ _ => MemCell.of .real (some 0)
    regs := fun _ _ _ => none
    pids := fun _ => 0
    undef := fun _ _ => 0
    numPids := fun _ => 1 }

/-- Concrete `GridIndex` constructor for a 1D grid `⟨[M]⟩`. -/
private def mkIdx1D {M : Nat} (r : Nat) (hr : r < M) : GridIndex ⟨[M]⟩ :=
  fun ax =>
    let hax : ax.val < 1 := ax.isLt
    ⟨r, by
      have h0 : ax.val = 0 := by omega
      simpa only [Grid.dim, h0] using hr⟩

private theorem mkIdx1D_toPids0 {M : Nat} (r : Nat) (hr : r < M) :
    (mkIdx1D r hr).toPids 0 = r := by
  have h := GridIndex.toPids_in_rank (mkIdx1D r hr) ⟨0, Nat.zero_lt_one⟩
  simpa [mkIdx1D] using h

/-- Concrete `GridIndex` constructor for a 2D grid `⟨[S, H]⟩`. -/
private def mkIdx2D {S H : Nat} (r c : Nat) (hr : r < S) (hc : c < H) : GridIndex ⟨[S, H]⟩ :=
  fun ax =>
    if h0 : ax.val = 0 then
      ⟨r, by simpa only [Grid.dim, h0] using hr⟩
    else
      ⟨c, by
        have hax : ax.val < 2 := ax.isLt
        have h1 : ax.val = 1 := by omega
        simpa only [Grid.dim, h1] using hc⟩

private theorem mkIdx2D_toPids0 {S H : Nat} (r c : Nat) (hr : r < S) (hc : c < H) :
    (mkIdx2D r c hr hc).toPids 0 = r := by
  have h := GridIndex.toPids_in_rank (mkIdx2D r c hr hc) ⟨0, Nat.zero_lt_succ 1⟩
  simpa [mkIdx2D] using h

private theorem mkIdx2D_toPids1 {S H : Nat} (r c : Nat) (hr : r < S) (hc : c < H) :
    (mkIdx2D r c hr hc).toPids 1 = c := by
  have h := GridIndex.toPids_in_rank (mkIdx2D r c hr hc) ⟨1, Nat.lt_succ_self 1⟩
  simpa [mkIdx2D] using h

/-- Bijectivity of Triton's L2-grouped 1D-to-2D swizzle `(pid_m, pid_n)` for all positive
    `num_pid_m`, `num_pid_n`, `group_m` (including trailing partial groups where
    `group_size_m < group_m` and `group_size_m` does not divide `group_m * num_pid_n`). -/
private theorem swizzle_inj {num_m num_n group_m pid₁ pid₂ : Nat}
    (hgm : 0 < group_m) (hnn : 0 < num_n)
    (hp₁ : pid₁ < num_m * num_n) (hp₂ : pid₂ < num_m * num_n) :
    let npg := group_m * num_n
    let gid₁ := pid₁ / npg
    let gid₂ := pid₂ / npg
    let fm₁ := gid₁ * group_m
    let fm₂ := gid₂ * group_m
    let gs₁ := min (num_m - fm₁) group_m
    let gs₂ := min (num_m - fm₂) group_m
    let pm₁ := fm₁ + pid₁ % gs₁
    let pm₂ := fm₂ + pid₂ % gs₂
    let pn₁ := (pid₁ % npg) / gs₁
    let pn₂ := (pid₂ % npg) / gs₂
    pm₁ = pm₂ → pn₁ = pn₂ → pid₁ = pid₂ := by
  intro npg gid₁ gid₂ fm₁ fm₂ gs₁ gs₂ pm₁ pm₂ pn₁ pn₂ hpm hpn
  have hnpg : 0 < npg := Nat.mul_pos hgm hnn
  have hfm₁_lt : fm₁ < num_m := by
    have hmul : gid₁ * npg ≤ pid₁ := Nat.div_mul_le_self pid₁ npg
    have hlt : gid₁ * group_m * num_n < num_m * num_n := by
      calc gid₁ * group_m * num_n = gid₁ * (group_m * num_n) := Nat.mul_assoc _ _ _
        _ ≤ pid₁ := hmul
        _ < num_m * num_n := hp₁
    exact Nat.lt_of_mul_lt_mul_right hlt
  have hfm₂_lt : fm₂ < num_m := by
    have hmul : gid₂ * npg ≤ pid₂ := Nat.div_mul_le_self pid₂ npg
    have hlt : gid₂ * group_m * num_n < num_m * num_n := by
      calc gid₂ * group_m * num_n = gid₂ * (group_m * num_n) := Nat.mul_assoc _ _ _
        _ ≤ pid₂ := hmul
        _ < num_m * num_n := hp₂
    exact Nat.lt_of_mul_lt_mul_right hlt
  have hgs₁_pos : 0 < gs₁ := Nat.lt_min.mpr ⟨by omega, hgm⟩
  have hgs₂_pos : 0 < gs₂ := Nat.lt_min.mpr ⟨by omega, hgm⟩
  have hrem₁_lt : pid₁ % gs₁ < group_m := lt_of_lt_of_le (Nat.mod_lt pid₁ hgs₁_pos) (Nat.min_le_right _ _)
  have hrem₂_lt : pid₂ % gs₂ < group_m := lt_of_lt_of_le (Nat.mod_lt pid₂ hgs₂_pos) (Nat.min_le_right _ _)
  have hgid : gid₁ = gid₂ := row_col_injective hrem₁_lt hrem₂_lt hpm
  have hfm : fm₁ = fm₂ := congrArg (· * group_m) hgid
  have hgs : gs₁ = gs₂ := by dsimp only [gs₁, gs₂]; rw [hfm]
  have hmod_gs : pid₁ % gs₁ = pid₂ % gs₁ := by
    have : fm₁ + pid₁ % gs₁ = fm₁ + pid₂ % gs₁ := by simpa [pm₁, pm₂, hfm, hgs] using hpm
    omega
  have hdiv_gs : (pid₁ % npg) / gs₁ = (pid₂ % npg) / gs₁ := by
    simpa [pn₁, pn₂, hgs] using hpn
  have hr₁_eq : pid₁ = gid₁ * npg + pid₁ % npg := by
    have := Nat.div_add_mod pid₁ npg
    rw [Nat.mul_comm] at this
    exact this.symm
  have hr₂_eq : pid₂ = gid₁ * npg + pid₂ % npg := by
    have := Nat.div_add_mod pid₂ npg
    rw [Nat.mul_comm] at this
    change pid₂ / npg * npg + pid₂ % npg = pid₂ at this
    change gid₁ = pid₂ / npg at hgid
    rw [← hgid] at this
    exact this.symm
  set r₁ := pid₁ % npg
  set r₂ := pid₂ % npg
  set q := r₁ / gs₁
  have hr₁_decomp : r₁ = q * gs₁ + r₁ % gs₁ := by
    have := Nat.div_add_mod r₁ gs₁
    rw [Nat.mul_comm] at this
    exact this.symm
  have hr₂_decomp : r₂ = q * gs₁ + r₂ % gs₁ := by
    have := Nat.div_add_mod r₂ gs₁
    rw [Nat.mul_comm, ← hdiv_gs] at this
    exact this.symm
  have hmod_r : r₁ % gs₁ = r₂ % gs₁ := by
    have h1 : (gid₁ * npg + r₁ % gs₁) % gs₁ = pid₁ % gs₁ := by
      have hp1 : pid₁ = (gid₁ * npg + r₁ % gs₁) + q * gs₁ := by omega
      rw [hp1, Nat.add_mul_mod_self_right]
    have h2 : (gid₁ * npg + r₂ % gs₁) % gs₁ = pid₂ % gs₁ := by
      have hp2 : pid₂ = (gid₁ * npg + r₂ % gs₁) + q * gs₁ := by omega
      rw [hp2, Nat.add_mul_mod_self_right]
    have hmeq : (gid₁ * npg + r₁ % gs₁) % gs₁ = (gid₁ * npg + r₂ % gs₁) % gs₁ :=
      h1.trans (hmod_gs.trans h2.symm)
    have ha := Nat.mod_lt r₁ hgs₁_pos
    have hb := Nat.mod_lt r₂ hgs₁_pos
    have hdm1 := Nat.div_add_mod (gid₁ * npg + r₁ % gs₁) gs₁
    have hdm2 := Nat.div_add_mod (gid₁ * npg + r₂ % gs₁) gs₁
    set q1 := (gid₁ * npg + r₁ % gs₁) / gs₁
    set q2 := (gid₁ * npg + r₂ % gs₁) / gs₁
    by_contra hne
    rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
    · have hqle : q1 = q2 ∨ q1 + 1 ≤ q2 := by
        by_cases he : q1 = q2
        · exact Or.inl he
        · have hle : q1 ≤ q2 := Nat.div_le_div_right (by omega)
          exact Or.inr (by omega)
      rcases hqle with heq | hle
      · rw [heq, hmeq] at hdm1; omega
      · have hmul : gs₁ * (q1 + 1) ≤ gs₁ * q2 := Nat.mul_le_mul_left gs₁ hle
        rw [Nat.mul_add, Nat.mul_one] at hmul
        omega
    · have hqle : q2 = q1 ∨ q2 + 1 ≤ q1 := by
        by_cases he : q2 = q1
        · exact Or.inl he
        · have hle : q2 ≤ q1 := Nat.div_le_div_right (by omega)
          exact Or.inr (by omega)
      rcases hqle with heq | hle
      · rw [heq, ← hmeq] at hdm2; omega
      · have hmul : gs₁ * (q2 + 1) ≤ gs₁ * q1 := Nat.mul_le_mul_left gs₁ hle
        rw [Nat.mul_add, Nat.mul_one] at hmul
        omega
  have hr : r₁ = r₂ := by omega
  omega

/-! ## Row 1: `batched_vecmat_mult` (`BatchedVecmatMult.sourceKernel` / `source`) -/

/-- Exact `toAlgorithm?` projection for `BatchedVecmatMult.sourceKernel`. -/
theorem batchedVecmatMult_toAlgorithm_ok
    (A B output : RegionName) (dim_m dim_n dim_k BLOCK_M BLOCK_N BLOCK_K : Nat) :
    (VeriTile.Bench.Repairs.BatchedVecmatMult.sourceKernel A B output
      dim_m dim_n dim_k BLOCK_M BLOCK_N BLOCK_K).toAlgorithm? =
    Except.ok (VeriTile.Bench.Repairs.BatchedVecmatMult.sourceKernel A B output
      dim_m dim_n dim_k BLOCK_M BLOCK_N BLOCK_K).toAlgKernel :=
  toAlgorithm?_eq_ok_toAlgKernel ⟨_, rfl⟩

/-- Owned output write footprint for `batched_vecmat_mult` on 2D grid `⟨[G_m, G_n]⟩`. -/
def batchedVecmatMultWrites (output : RegionName) (dim_n BLOCK_M BLOCK_N G_m G_n : Nat)
    (idx : GridIndex ⟨[G_m, G_n]⟩) : WriteFootprint :=
  fun a =>
    a.1 = output ∧
      ∃ (mi : Fin BLOCK_M) (ni : Fin BLOCK_N),
        a.2 = (idx.toPids 0 * BLOCK_M + mi.val) * dim_n + (idx.toPids 1 * BLOCK_N + ni.val)

/-- Tight per-program read domain for `batched_vecmat_mult` on 2D grid `⟨[G_m, G_n]⟩`:
    exact `A` rows `(pid0 * BM + mi, k_blk * BK + ki)` and exact `B` slices
    `(pid0 * BM + mi, pid1 * BN + ni, k_blk * BK + ki)` across `k_blk < dim_k / BK`. -/
def batchedVecmatMultReadDom (A B : RegionName) (dim_n dim_k BLOCK_M BLOCK_N BLOCK_K G_m G_n : Nat)
    (idx : GridIndex ⟨[G_m, G_n]⟩) : WriteFootprint :=
  fun a =>
    (a.1 = A ∧
      ∃ (mi : Fin BLOCK_M) (kblk : Nat) (ki : Fin BLOCK_K),
        kblk < dim_k / BLOCK_K ∧
        a.2 = (idx.toPids 0 * BLOCK_M + mi.val) * dim_k + (kblk * BLOCK_K + ki.val)) ∨
    (a.1 = B ∧
      ∃ (mi : Fin BLOCK_M) (ni : Fin BLOCK_N) (kblk : Nat) (ki : Fin BLOCK_K),
        kblk < dim_k / BLOCK_K ∧
        a.2 = (idx.toPids 0 * BLOCK_M + mi.val) * dim_n * dim_k +
              (idx.toPids 1 * BLOCK_N + ni.val) * dim_k +
              (kblk * BLOCK_K + ki.val))

/-- Per-kernel in-bounds write theorem for `batched_vecmat_mult`:
    every written cell lies inside the wrapper-allocated `(dim_m, dim_n)` output tensor
    (`offset < dim_m * dim_n`) under bounded grid extents `G_m * BLOCK_M ≤ dim_m` and
    `G_n * BLOCK_N ≤ dim_n` (matching `batched_vecmat_mult.py:52-56`). -/
theorem batchedVecmatMult_foot_inBounds
    (output : RegionName) (dim_m dim_n BLOCK_M BLOCK_N G_m G_n : Nat)
    (hGm : G_m * BLOCK_M ≤ dim_m) (hGn : G_n * BLOCK_N ≤ dim_n)
    (idx : GridIndex ⟨[G_m, G_n]⟩) (a : RegionName × Nat)
    (h : batchedVecmatMultWrites output dim_n BLOCK_M BLOCK_N G_m G_n idx a) :
    a.1 = output ∧ a.2 < dim_m * dim_n := by
  rcases h with ⟨hr, mi, ni, ho⟩
  refine ⟨hr, ?_⟩
  rw [ho]
  have hrow : idx.toPids 0 * BLOCK_M + mi.val < dim_m :=
    lt_of_lt_of_le (row_col_lt_mul (gridIndex2D_pid0_lt idx) mi.isLt) hGm
  have hcol : idx.toPids 1 * BLOCK_N + ni.val < dim_n :=
    lt_of_lt_of_le (row_col_lt_mul (gridIndex2D_pid1_lt idx) ni.isLt) hGn
  exact row_col_lt_mul hrow hcol

/-- Structural opaque-FP whole-grid theorem for `batched_vecmat_mult`
    (`BatchedVecmatMult.sourceKernel`).
    Host launcher (`batched_vecmat_mult.py:52-56`) asserts `K % block_k == 0`,
    `M % block_m == 0`, `N % block_n == 0` and launches `(M // block_m, N // block_n)`,
    which satisfies `G_m * BLOCK_M ≤ dim_m`, `G_n * BLOCK_N ≤ dim_n`, and `0 < BLOCK_M, BLOCK_N`. -/
theorem batchedVecmatMult_structural
    (A B output : RegionName) (dim_m dim_n dim_k BLOCK_M BLOCK_N BLOCK_K G_m G_n : Nat)
    (hBM : 0 < BLOCK_M) (hBN : 0 < BLOCK_N)
    (hGm : G_m * BLOCK_M ≤ dim_m) (hGn : G_n * BLOCK_N ≤ dim_n)
    (s : BlockState) :
    GridStructural
      (VeriTile.Bench.Repairs.BatchedVecmatMult.sourceKernel A B output
        dim_m dim_n dim_k BLOCK_M BLOCK_N BLOCK_K)
      ⟨[G_m, G_n]⟩ s
      (batchedVecmatMultWrites output dim_n BLOCK_M BLOCK_N G_m G_n)
      (batchedVecmatMultReadDom A B dim_n dim_k BLOCK_M BLOCK_N BLOCK_K G_m G_n) ∧
    (∀ idx a, batchedVecmatMultWrites output dim_n BLOCK_M BLOCK_N G_m G_n idx a →
      a.1 = output ∧ a.2 < dim_m * dim_n) := by
  have _ := hBM
  have _ := hBN
  refine ⟨?_, batchedVecmatMult_foot_inBounds output dim_m dim_n BLOCK_M BLOCK_N G_m G_n hGm hGn⟩
  have halg := batchedVecmatMult_toAlgorithm_ok A B output dim_m dim_n dim_k BLOCK_M BLOCK_N BLOCK_K
  apply mkGridStructural _ ⟨[G_m, G_n]⟩ s halg
  · intro st idx _ _
    set R := batchedVecmatMultReadDom A B dim_n dim_k BLOCK_M BLOCK_N BLOCK_K G_m G_n idx
    set W := batchedVecmatMultWrites output dim_n BLOCK_M BLOCK_N G_m G_n idx
    set s0 := st.withGridIndex idx
    have hpid0 : s0.pids 0 = idx.toPids 0 := rfl
    have hpid1 : s0.pids 1 = idx.toPids 1 := rfl
    have hbody : (VeriTile.Bench.Repairs.BatchedVecmatMult.sourceKernel A B output
        dim_m dim_n dim_k BLOCK_M BLOCK_N BLOCK_K).toAlgKernel.body =
        [Stmt.assign .int [] "dim_n" (Op.constNat dim_n).castNatToInt,
         Stmt.assign .int [] "dim_k" (Op.constNat dim_k).castNatToInt,
         Stmt.assign .int [] "m_index" (Op.programId 0).castNatToInt,
         Stmt.assign .int [] "n_index" (Op.programId 1).castNatToInt,
         Stmt.assign .int [BLOCK_M, BLOCK_N] "output_tile"
           (Op.add NumericDType.int Broadcast.nil.consL.consR
             (Op.mul NumericDType.int Broadcast.scalarR
               (Op.expandDim 1
                 (Op.add NumericDType.int Broadcast.scalarL
                   (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "m_index")
                     (Op.constNat BLOCK_M).castNatToInt)
                   (Op.arange BLOCK_M).castNatToInt))
               (Op.constNat dim_n).castNatToInt)
             (Op.expandDim 0
               (Op.add NumericDType.int Broadcast.scalarL
                 (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "n_index")
                   (Op.constNat BLOCK_N).castNatToInt)
                 (Op.arange BLOCK_N).castNatToInt))),
         Stmt.assign .real [BLOCK_M, BLOCK_N] "vecmat" (Op.full [BLOCK_M, BLOCK_N] (Op.const 0)),
         Stmt.assign .int [] "k_blocks"
           (Op.tritonDiv IntegralDType.int Broadcast.nil (Op.constNat dim_k).castNatToInt (Op.constNat BLOCK_K).castNatToInt),
         Stmt.forRangeInt "k_index" (Op.constInt 0) (Op.ref .int [] "k_blocks") (Op.constNat 1)
           [Stmt.assign .int [BLOCK_M, BLOCK_K] "a_tile"
              (Op.add NumericDType.int Broadcast.nil.consL.consR
                (Op.mul NumericDType.int Broadcast.scalarR
                  (Op.expandDim 1
                    (Op.add NumericDType.int Broadcast.scalarL
                      (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "m_index")
                        (Op.constNat BLOCK_M).castNatToInt)
                      (Op.arange BLOCK_M).castNatToInt))
                  (Op.constNat dim_k).castNatToInt)
                (Op.expandDim 0
                  (Op.add NumericDType.int Broadcast.scalarL
                    (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "k_index")
                      (Op.constNat BLOCK_K).castNatToInt)
                    (Op.arange BLOCK_K).castNatToInt))),
            Stmt.assign .fp32 [BLOCK_M, BLOCK_K] "a"
              (Op.load .fp32 (MemAccess.region (Region.cast A) (Op.ref .int [BLOCK_M, BLOCK_K] "a_tile").castIntToNat) MaskOpt.none),
            Stmt.assign .int [BLOCK_N, BLOCK_M, BLOCK_K] "b_tile"
              (Op.add NumericDType.int Broadcast.nil.consL.consR.consR
                (Op.add NumericDType.int Broadcast.nil.consSame.consR.consL
                  (Op.mul NumericDType.int Broadcast.scalarR
                    (Op.mul NumericDType.int Broadcast.scalarR
                      (Op.expandDim ⟨2, by simp [TileShape.insertAxis]⟩
                        (Op.expandDim 0
                          (Op.add NumericDType.int Broadcast.scalarL
                            (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "m_index")
                              (Op.constNat BLOCK_M).castNatToInt)
                            (Op.arange BLOCK_M).castNatToInt)))
                      (Op.constNat dim_n).castNatToInt)
                    (Op.constNat dim_k).castNatToInt)
                  (Op.mul NumericDType.int Broadcast.scalarR
                    (Op.expandDim ⟨2, by simp [TileShape.insertAxis]⟩
                      (Op.expandDim 1
                        (Op.add NumericDType.int Broadcast.scalarL
                          (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "n_index")
                            (Op.constNat BLOCK_N).castNatToInt)
                          (Op.arange BLOCK_N).castNatToInt)))
                    (Op.constNat dim_k).castNatToInt))
                (Op.expandDim 0
                  (Op.expandDim 0
                    (Op.add NumericDType.int Broadcast.scalarL
                      (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "k_index")
                        (Op.constNat BLOCK_K).castNatToInt)
                      (Op.arange BLOCK_K).castNatToInt)))),
            Stmt.assign .fp32 [BLOCK_N, BLOCK_M, BLOCK_K] "b"
              (Op.load .fp32 (MemAccess.region (Region.cast B) (Op.ref .int [BLOCK_N, BLOCK_M, BLOCK_K] "b_tile").castIntToNat) MaskOpt.none),
            Stmt.ifThen (Op.constBool Bool.true)
              [Stmt.assign .fp32 [1, BLOCK_M, BLOCK_K] "expanded_a" (Op.expandDim 0 (Op.ref .fp32 [BLOCK_M, BLOCK_K] "a")),
               Stmt.assign .fp32 [BLOCK_N, BLOCK_M, BLOCK_K] "_" (Op.ref .fp32 [BLOCK_N, BLOCK_M, BLOCK_K] "b")],
            Stmt.assign .real [BLOCK_M, BLOCK_N] "vecmat"
              (Op.add NumericDType.real Broadcast.nil.consSame.consSame
                (Op.withPrecision FloatDType.real IndexComputePrecision.fp32 (Op.ref .real [BLOCK_M, BLOCK_N] "vecmat"))
                (Op.withPrecision FloatDType.real IndexComputePrecision.fp32
                  (Op.castFloat FloatDType.fp32 FloatDType.real
                    (Op.transpose (batch := [])
                      (Op.reduceSumTyped FloatDType.fp32 2 Bool.false
                        (Op.mul FloatDType.fp32.numericDType Broadcast.nil.consSame.consSame.consL
                          (Op.ref .fp32 [1, BLOCK_M, BLOCK_K] "expanded_a")
                          (Op.ref .fp32 [BLOCK_N, BLOCK_M, BLOCK_K] "b")))))))],
         Stmt.store .fp32 [BLOCK_M, BLOCK_N]
           (MemAccess.region (Region.cast output) (Op.ref .int [BLOCK_M, BLOCK_N] "output_tile").castIntToNat)
           (Op.castFloat FloatDType.real FloatDType.fp32
             (Op.withPrecision FloatDType.real IndexComputePrecision.fp32 (Op.ref .real [BLOCK_M, BLOCK_N] "vecmat")))
           MaskOpt.none] := by
      rfl
    rw [hbody]
    -- dim_n, dim_k, m_index, n_index
    apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp]; rfl⟩
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    intro _
    apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp]; rfl⟩
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    intro _
    apply StmtsStruct.assign_exact (v := Tile.scalar (idx.toPids 0 : Int))
      (by simp [evalOp, BlockState.setReg, Tile.scalar, hpid0])
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    apply StmtsStruct.assign_exact (v := Tile.scalar (idx.toPids 1 : Int))
      (by simp [evalOp, BlockState.setReg, Tile.scalar, hpid1])
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    -- output_tile
    let outTile : Tile .int [BLOCK_M, BLOCK_N] :=
      ⟨fun i => (((idx.toPids 0 * BLOCK_M + i.1.val) * dim_n + (idx.toPids 1 * BLOCK_N + i.2.1.val) : Nat) : Int)⟩
    apply StmtsStruct.assign_exact (v := outTile)
      (by
        simp only [evalOp, eval_ed1D_0_ofNat, eval_ed1D_1_ofNat, eval_ed1D_0_mk, eval_ed1D_1_mk,
          BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq,
          Option.bind_eq_bind, Option.bind_some, Tile.scalar, Tile.vec, Tile.bop, Tile.expandDim,
          NumericDType.add, NumericDType.mul, dropInsertedIndex_1D_0_ofNat, dropInsertedIndex_1D_1_ofNat,
          Broadcast.leftIndex, Broadcast.rightIndex, castTile_self, outTile]
        apply congrArg some; apply Tile.ext; intro ⟨mi, ni, _⟩
        dsimp only; simp only [Int.ofNat_eq_natCast]; push_cast; ring)
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    -- vecmat
    apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    intro vVecmat0
    -- k_blocks
    apply StmtsStruct.assign_exact (v := Tile.scalar ((dim_k / BLOCK_K : Nat) : Int))
      (by
        exact evalOp_tritonDiv_int_scalar (x := (dim_k : Int)) (y := (BLOCK_K : Int))
          (by simp [evalOp, Tile.scalar]) (by simp [evalOp, Tile.scalar]))
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    -- forRangeInt k_index
    let Pinv : Int → BlockState → Prop := fun cur u =>
      0 ≤ cur ∧
      u.regs .int [] "m_index" = some (Tile.scalar (idx.toPids 0 : Int)) ∧
      u.regs .int [] "n_index" = some (Tile.scalar (idx.toPids 1 : Int)) ∧
      u.regs .int [BLOCK_M, BLOCK_N] "output_tile" = some outTile ∧
      HasReg u .real [BLOCK_M, BLOCK_N] "vecmat"
    apply StmtsStruct.forRangeInt_cons
      (sv := Tile.scalar 0) (ev := Tile.scalar ((dim_k / BLOCK_K : Nat) : Int)) (stv := Tile.scalar 1)
      (by simp [evalOp]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      (by simp [evalOp, BlockState.setReg]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      (by simp [evalOp]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      (by decide) Pinv
    · exact ⟨le_refl 0, by simp [BlockState.setReg], by simp [BlockState.setReg],
        by simp [BlockState.setReg], ⟨vVecmat0, by simp [BlockState.setReg]⟩⟩
    · intro cur u hcur hInv
      obtain ⟨hcurNN, hmReg, hnReg, houtReg, ⟨vVec, hvecReg⟩⟩ := hInv
      have hkLt : cur.toNat < dim_k / BLOCK_K := by simp only [Tile.scalar] at hcur; omega
      have hcurEq : (cur.toNat : Int) = cur := Int.toNat_of_nonneg hcurNN
      -- a_tile
      let aTile : Tile .int [BLOCK_M, BLOCK_K] :=
        ⟨fun i => (((idx.toPids 0 * BLOCK_M + i.1.val) * dim_k + (cur.toNat * BLOCK_K + i.2.1.val) : Nat) : Int)⟩
      apply StmtsStruct.assign_exact (v := aTile)
        (by
          simp only [evalOp, eval_ed1D_0_ofNat, eval_ed1D_1_ofNat, eval_ed1D_0_mk, eval_ed1D_1_mk,
            BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq,
            hmReg, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Tile.vec, Tile.bop, Tile.expandDim,
            NumericDType.add, NumericDType.mul, dropInsertedIndex_1D_0_ofNat, dropInsertedIndex_1D_1_ofNat,
            Broadcast.leftIndex, Broadcast.rightIndex, castTile_self, aTile]
          apply congrArg some; apply Tile.ext; intro ⟨mi, ki, _⟩
          dsimp only; rw [← hcurEq]; simp only [Int.ofNat_eq_natCast, Int.toNat_natCast]; push_cast; ring)
        (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      -- load a
      apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg]; rfl⟩
        (by
          apply op_readsWithin_load_region_none (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
          intro offs hoffs ⟨mi, ki, _⟩
          have hEq : offs = ⟨fun i => (aTile.data i).toNat⟩ :=
            Option.some.inj (hoffs.symm.trans (by simp [evalOp, BlockState.setReg]))
          subst hEq
          exact Or.inl ⟨rfl, mi, cur.toNat, ki, hkLt, by dsimp only [aTile]; exact Int.toNat_natCast _⟩)
      intro vA
      -- b_tile
      let bTile : Tile .int [BLOCK_N, BLOCK_M, BLOCK_K] :=
        ⟨fun i => (((idx.toPids 0 * BLOCK_M + i.2.1.val) * dim_n * dim_k +
                    (idx.toPids 1 * BLOCK_N + i.1.val) * dim_k +
                    (cur.toNat * BLOCK_K + i.2.2.1.val) : Nat) : Int)⟩
      apply StmtsStruct.assign_exact (v := bTile)
        (by
          simp only [evalOp, eval_ed1D_0_ofNat, eval_ed1D_1_ofNat, eval_ed1D_0_mk, eval_ed1D_1_mk,
            eval_ed2D_0_ofNat, eval_ed2D_2_mk, eval_ed2D_2_mk_ins0, eval_ed2D_2_mk_ins1, eval_ed2D_0_ofNat_ins0,
            BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq,
            hmReg, hnReg, Option.bind_eq_bind, Option.bind_some, opt_some_bind, Tile.scalar, Tile.vec, Tile.bop,
            Tile.expandDim, NumericDType.add, NumericDType.mul,
            dropInsertedIndex_1D_0_ofNat, dropInsertedIndex_1D_1_ofNat,
            dropInsertedIndex_2D_0_ofNat, dropInsertedIndex_2D_2_mk,
            Broadcast.leftIndex, Broadcast.rightIndex, castTile_self, bTile]
          apply congrArg some; apply Tile.ext; intro ⟨ni, mi, ki, _⟩
          dsimp only; rw [← hcurEq]; simp only [Int.ofNat_eq_natCast, Int.toNat_natCast]; push_cast; ring)
        (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      -- load b
      apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg]; rfl⟩
        (by
          apply op_readsWithin_load_region_none (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
          intro offs hoffs ⟨ni, mi, ki, _⟩
          have hEq : offs = ⟨fun i => (bTile.data i).toNat⟩ :=
            Option.some.inj (hoffs.symm.trans (by simp [evalOp, BlockState.setReg]))
          subst hEq
          exact Or.inr ⟨rfl, mi, ni, cur.toNat, ki, hkLt, by dsimp only [bTile]; exact Int.toNat_natCast _⟩)
      intro vB
      -- ifThen true [expanded_a, _]
      apply StmtsStruct.ifThen_constBool
        (Inv := fun s' =>
          s'.regs .int [] "m_index" = some (Tile.scalar (idx.toPids 0 : Int)) ∧
          s'.regs .int [] "n_index" = some (Tile.scalar (idx.toPids 1 : Int)) ∧
          s'.regs .int [BLOCK_M, BLOCK_N] "output_tile" = some outTile ∧
          s'.regs .real [BLOCK_M, BLOCK_N] "vecmat" = some vVec ∧
          HasReg s' .fp32 [1, BLOCK_M, BLOCK_K] "expanded_a" ∧
          HasReg s' .fp32 [BLOCK_N, BLOCK_M, BLOCK_K] "b")
      · intro _
        apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg]; rfl⟩
          (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
        intro vEA
        apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg]; rfl⟩
          (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
        intro _
        exact StmtsStruct.nil ⟨by simp [BlockState.setReg, hmReg], by simp [BlockState.setReg, hnReg],
          by simp [BlockState.setReg, houtReg], by simp [BlockState.setReg, hvecReg],
          ⟨vEA, by simp [BlockState.setReg]⟩, ⟨vB, by simp [BlockState.setReg]⟩⟩
      · intro h; cases h
      · intro u' ⟨hm', hn', hout', hvec', ⟨vEA, hea'⟩, ⟨vB', hb'⟩⟩ _ _ _
        -- vecmat += ...
        apply StmtsStruct.assign_opaque
          ⟨_, by simp [evalOp, hvec', hea', hb']; rfl⟩
          (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
        intro vVec'
        exact StmtsStruct.nil ⟨by omega, by simp [BlockState.setReg, hm'],
          by simp [BlockState.setReg, hn'], by simp [BlockState.setReg, hout'],
          ⟨vVec', by simp [BlockState.setReg]⟩⟩
    · intro _ u _ ⟨_, _, _, houtReg, ⟨vVec, hvecReg⟩⟩ _ _ _
      -- final store to output
      have hoffEval : evalOp (Op.ref .int [BLOCK_M, BLOCK_N] "output_tile").castIntToNat u =
          some ⟨fun i => (outTile.data i).toNat⟩ := by
        simp [evalOp, houtReg]
      apply StmtsStruct.store_region_none
        ⟨_, by simp [evalOp, hvecReg]; rfl⟩
        (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
        hoffEval
        (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      · intro ⟨mi, ni, _⟩
        exact ⟨rfl, mi, ni, by dsimp only [outTile]; exact Int.toNat_natCast _⟩
      · intro s' _ _ _ _
        apply StmtsStruct.nil_hit
        · intro a ⟨hW, hNotHit⟩
          rcases hW with ⟨hr, mi, ni, ho⟩
          apply hNotHit
          refine ⟨(mi, ni, PUnit.unit), ?_⟩
          apply Prod.ext
          · exact hr.symm
          · dsimp only [outTile]; rw [Int.toNat_natCast]; exact ho.symm
        · trivial
  · intro i j hne a ⟨hr1, mi1, ni1, ho1⟩ ⟨hr2, mi2, ni2, ho2⟩
    have hEq : (i.toPids 0 * BLOCK_M + mi1.val) * dim_n + (i.toPids 1 * BLOCK_N + ni1.val) =
        (j.toPids 0 * BLOCK_M + mi2.val) * dim_n + (j.toPids 1 * BLOCK_N + ni2.val) := ho1.symm.trans ho2
    have hc1 : i.toPids 1 * BLOCK_N + ni1.val < dim_n :=
      lt_of_lt_of_le (row_col_lt_mul (gridIndex2D_pid1_lt i) ni1.isLt) hGn
    have hc2 : j.toPids 1 * BLOCK_N + ni2.val < dim_n :=
      lt_of_lt_of_le (row_col_lt_mul (gridIndex2D_pid1_lt j) ni2.isLt) hGn
    have hrow : i.toPids 0 * BLOCK_M + mi1.val = j.toPids 0 * BLOCK_M + mi2.val :=
      row_col_injective hc1 hc2 hEq
    have hcol : i.toPids 1 * BLOCK_N + ni1.val = j.toPids 1 * BLOCK_N + ni2.val := by
      rw [hrow] at hEq; omega
    have hp0 : i.toPids 0 = j.toPids 0 := row_col_injective mi1.isLt mi2.isLt hrow
    have hp1 : i.toPids 1 = j.toPids 1 := row_col_injective ni1.isLt ni2.isLt hcol
    rcases gridIndex2D_ne_pids hne with h0 | h1
    · exact h0 hp0
    · exact h1 hp1

/-- Convenience corollary on `BatchedVecmatMult.source p`. -/
theorem batchedVecmatMult_source_structural
    (p : VeriTile.Bench.Repairs.BatchedVecmatMult.Parameters)
    (G_m G_n : Nat) (hBM : 0 < p.BM) (hBN : 0 < p.BN)
    (hGm : G_m * p.BM ≤ p.M) (hGn : G_n * p.BN ≤ p.N)
    (s : BlockState) :
    GridStructural
      (VeriTile.Bench.Repairs.BatchedVecmatMult.source p)
      ⟨[G_m, G_n]⟩ s
      (batchedVecmatMultWrites p.output p.N p.BM p.BN G_m G_n)
      (batchedVecmatMultReadDom p.A p.B p.N p.K p.BM p.BN p.BK G_m G_n) ∧
    (∀ idx a, batchedVecmatMultWrites p.output p.N p.BM p.BN G_m G_n idx a →
      a.1 = p.output ∧ a.2 < p.M * p.N) :=
  batchedVecmatMult_structural p.A p.B p.output p.M p.N p.K p.BM p.BN p.BK G_m G_n hBM hBN hGm hGn s

/-! ## Row 2: `bgmv_shrink_kernel` (Refusal for `GridLaunchedOrdinary`: host `SPLIT_K = 64` uses cross-program `tl.atomic_add`) -/

/-- `BgmvShrinkKernelPhysical.Kernels.source h` projects via `toAlgorithm?` to an algorithm kernel
    containing `Stmt.atomicAdd` (because the host wrapper `bgmv_shrink_kernel.py:131-135`
    and `Kernels.source` fix `SPLIT_K = 64 ≠ 1`). -/
theorem bgmvShrinkKernel_toAlgorithm_ok
    (h : VeriTile.Bench.Repairs.BgmvShrinkKernelPhysical.Call) :
    (VeriTile.Bench.Repairs.BgmvShrinkKernelPhysical.Kernels.source h).toAlgorithm? =
    Except.ok (VeriTile.Bench.Repairs.BgmvShrinkKernelPhysical.Kernels.source h).toAlgKernel := by
  apply toAlgorithm?_eq_ok_toAlgKernel
  cases hst : h.storage <;>
    exact ⟨_, by simp only [VeriTile.Bench.Repairs.BgmvShrinkKernelPhysical.Kernels.source, hst]; rfl⟩

/-- Exact refusal / impossibility theorem for `bgmv_shrink_kernel` (`Kernels.source`):
    under the host `SPLIT_K = 64` launch grid `⟨[64, 1]⟩` (`bgmv_shrink_kernel.py:131-135`),
    programs `(pid_sk = 0, cur_batch = 0)` and `(pid_sk = 1, cur_batch = 0)` execute
    `tl.atomic_add` to the same output cell `("Y", 0)` and both strictly change its value
    from `0` to `256` (summing 256 unit FP16 products with `scaling = 1`). Therefore no ordinary
    disjoint-write whole-grid launch (`Kernel.GridLaunchedOrdinary`) can exist for this active
    host configuration. -/
theorem bgmvShrinkKernel_ordinary_grid_refusal :
    let h : VeriTile.Bench.Repairs.BgmvShrinkKernelPhysical.Call :=
      { batches := 1, adapters := 1, N := 1, K := 512, BN := 1, columns := 1,
        blockPositive := by decide, rowsCovered := by decide, outputCovered := by decide,
        storage := .fp16, outputType := .real, scaling := 1 }
    let initMem : RegionName → Nat → MemCell := fun r _ =>
      if r = "Indices" then MemCell.of .int 0
      else if r = "Y" then MemCell.of .real (some 0)
      else MemCell.of .fp16 (FloatDType.fp16.ofReal 1)
    let s : BlockState :=
      ({ witnessInitState with mem := initMem }).setReg "scaling" .real [] (Tile.scalar (some 1))
    ∀ F : BlockState,
      ¬ Nonempty (Kernel.GridLaunchedOrdinary
        (VeriTile.Bench.Repairs.BgmvShrinkKernelPhysical.Kernels.source h).toAlgKernel
        ⟨[64, 1]⟩ s F) := by
  intro h initMem s F ⟨hL⟩
  let idx0 : GridIndex ⟨[64, 1]⟩ := mkIdx2D 0 0 (by decide) (by decide)
  let idx1 : GridIndex ⟨[64, 1]⟩ := mkIdx2D 1 0 (by decide) (by decide)
  have hne : idx0 ≠ idx1 := by
    intro heq
    have h0 := congrFun heq ⟨0, by decide⟩
    simp only [idx0, idx1, mkIdx2D, ↓reduceDIte, Fin.mk.injEq] at h0
    omega
  have hExecVal : ∀ (idx : GridIndex ⟨[64, 1]⟩),
      idx.toPids 0 = 0 ∨ idx.toPids 0 = 1 → idx.toPids 1 = 0 →
      ∀ Fp, exec (VeriTile.Bench.Repairs.BgmvShrinkKernelPhysical.Kernels.source h).toAlgKernel
        (s.withGridIndex idx) = some Fp →
        Fp.mem "Y" 0 ≠ s.mem "Y" 0 := by
    intro idx hp0 hp1 Fp hEx
    have hbody : (VeriTile.Bench.Repairs.BgmvShrinkKernelPhysical.Kernels.source h).toAlgKernel.body =
        [Stmt.assign .int [] "pid_sk" (Op.programId 0).castNatToInt,
         Stmt.assign .int [] "cur_batch" (Op.programId 1).castNatToInt,
         Stmt.assign .int [] "lora_index"
           (Op.load .int (MemAccess.region (Region.cast ("Indices" : RegionName)) (Op.ref .int [] "cur_batch").castIntToNat) MaskOpt.none),
         Stmt.ifThen (Op.eq ComparableDType.int Broadcast.nil (Op.ref .int [] "lora_index") (Op.constInt (-1))).boolNot
           [Stmt.assign .int [1] "offset_n" (Op.arange 1).castNatToInt,
            Stmt.assign .int [256] "offset_k"
              (Op.add NumericDType.int Broadcast.scalarR (Op.arange 256).castNatToInt
                (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "pid_sk") (Op.constInt 256))),
            Stmt.assign .ptr [] "a_ptr"
              (Op.ptrAdd Broadcast.nil (Op.ptrBase ("X" : RegionName))
                (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "cur_batch") (Op.constNat 512).castNatToInt).castIntToNat),
            Stmt.assign .ptr [] "b_ptr"
              (Op.ptrAdd Broadcast.nil (Op.ptrBase ("W" : RegionName))
                (Op.mul NumericDType.int Broadcast.nil (Op.constNat 512).castNatToInt (Op.ref .int [] "lora_index")).castIntToNat),
            Stmt.assign .real [1] "accumulator" (Op.full [1] (Op.const 0)),
            Stmt.forRangeInt "k" (Op.constNat 0).castNatToInt (Op.constNat 512).castNatToInt
              (Op.mul NumericDType.nat Broadcast.nil (Op.constNat 256) (Op.constNat 64))
              [Stmt.assign .int [256] "current_k"
                 (Op.add NumericDType.int Broadcast.scalarL (Op.ref .int [] "k") (Op.ref .int [256] "offset_k")),
               Stmt.assign .int [256] "current_k_c" (Op.ref .int [256] "current_k"),
               Stmt.assign .fp16 [256] "tiled_a"
                 (Op.load .fp16 (MemAccess.ptr (Op.ptrAdd Broadcast.scalarL (Op.ref .ptr [] "a_ptr") (Op.ref .int [256] "current_k_c").castIntToNat))
                   (MaskOpt.maskOther (Op.lt ComparableDType.int Broadcast.scalarR (Op.ref .int [256] "current_k") (Op.constNat 512).castNatToInt)
                     ((Op.castFloat FloatDType.real FloatDType.fp16 (Op.const 0.0)).broadcast [256]))),
               Stmt.assign .bool [1, 256] "b_ptr_mask"
                 (Op.boolAnd Broadcast.nil.consL.consR
                   (Op.lt ComparableDType.int Broadcast.scalarR (Op.expandDim 1 (Op.ref .int [1] "offset_n")) (Op.constNat 1).castNatToInt)
                   (Op.lt ComparableDType.int Broadcast.scalarR (Op.expandDim 0 (Op.ref .int [256] "current_k")) (Op.constNat 512).castNatToInt)),
               Stmt.assign .fp16 [1, 256] "tiled_b"
                 (Op.load .fp16
                   (MemAccess.ptr
                     (Op.ptrAdd Broadcast.nil.consL.consR
                       (Op.ptrAdd Broadcast.scalarL (Op.ref .ptr [] "b_ptr")
                         (Op.mul NumericDType.int Broadcast.scalarR (Op.expandDim 1 (Op.ref .int [1] "offset_n")) (Op.constNat 512).castNatToInt).castIntToNat)
                       (Op.mul NumericDType.int Broadcast.scalarR (Op.expandDim 0 (Op.ref .int [256] "current_k")) (Op.constNat 1).castNatToInt).castIntToNat))
                   (MaskOpt.maskOther (Op.ref .bool [1, 256] "b_ptr_mask")
                     ((Op.castFloat FloatDType.real FloatDType.fp16 (Op.const 0.0)).broadcast [1, 256]))),
               Stmt.assign .real [1] "accumulator"
                 (Op.add NumericDType.real Broadcast.nil.consSame (Op.ref .real [1] "accumulator")
                   (Op.castFloat FloatDType.fp16 FloatDType.real
                     (Op.reduceSumTyped FloatDType.fp16 1 Bool.false
                       (Op.mul FloatDType.fp16.numericDType Broadcast.nil.consSame.leadL
                         (Op.ref .fp16 [256] "tiled_a") (Op.ref .fp16 [1, 256] "tiled_b")))))],
            Stmt.assign .real [1] "accumulator"
              (Op.mul NumericDType.real Broadcast.scalarR (Op.ref .real [1] "accumulator")
                (Op.ref .real [] "scaling")),
            Stmt.assign .int [1] "offset_cn" (Op.arange 1).castNatToInt,
            Stmt.assign .ptr [1] "c_ptr"
              (Op.ptrAdd Broadcast.scalarL (Op.ptrBase ("Y" : RegionName))
                (Op.add NumericDType.int Broadcast.scalarL
                  (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "cur_batch") (Op.constNat 1).castNatToInt)
                  (Op.mul NumericDType.int Broadcast.scalarR (Op.ref .int [1] "offset_cn") (Op.constNat 1).castNatToInt)).castIntToNat),
            Stmt.assign .bool [1] "c_mask"
              (Op.lt ComparableDType.int Broadcast.scalarR (Op.ref .int [1] "offset_cn") (Op.constNat 1).castNatToInt),
            Stmt.ifThenElse (Op.eq ComparableDType.nat Broadcast.nil (Op.constNat 64) (Op.constNat 1))
              [Stmt.store .real [1] (MemAccess.ptr (Op.ref .ptr [1] "c_ptr"))
                 (Op.castFloat FloatDType.real FloatDType.real
                   (Op.withPrecision FloatDType.real IndexComputePrecision.fp32 (Op.ref .real [1] "accumulator")))
                 (MaskOpt.mask (Op.ref .bool [1] "c_mask"))]
              [Stmt.atomicAdd NumericDType.real [1] (MemAccess.ptr (Op.ref .ptr [1] "c_ptr"))
                 (Op.castFloat FloatDType.real FloatDType.real
                   (Op.withPrecision FloatDType.real IndexComputePrecision.fp32 (Op.ref .real [1] "accumulator")))
                 (MaskOpt.mask (Op.ref .bool [1] "c_mask"))]]] := by
      simp only [h, VeriTile.Bench.Repairs.BgmvShrinkKernelPhysical.Kernels.source,
        VeriTile.Bench.Repairs.BgmvShrinkKernelPhysical.Kernels.originalFP16,
        VeriTile.Bench.Repairs.BgmvShrinkKernelPhysical.Pasted.originalKernel,
        ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
        ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
        ComputeDType.eraseDType, ComputeKernel.withScalarArguments, ScalarArgument.statement,
        ScalarArgument.integer, ComputeKernel.inputs, ComputeKernel.outputs,
        ComputeKernel.surfaceBody, Except.bind, bind]
      rfl
    unfold exec at hEx
    rw [hbody] at hEx
    have hs0_pids0 : (s.withGridIndex idx).pids 0 = idx.toPids 0 := rfl
    have hs0_pids1 : (s.withGridIndex idx).pids 1 = 0 := hp1
    have hreadIdx : (s.withGridIndex idx).readMemValue .int "Indices" 0 = 0 := by
      simp [s, initMem, BlockState.readMemValue, BlockState.readMemTyped, BlockState.readMemAs,
        BlockState.withGridIndex, BlockState.setReg, MemCell.of, MemCell.readAs]
    have hreadXW : ∀ (r : RegionName) (o : Nat), r ≠ "Indices" → r ≠ "Y" →
        (s.withGridIndex idx).readMemValue .fp16 r o = FloatDType.fp16.ofReal 1 := by
      intro r o hrI hrY
      have hmem : (s.withGridIndex idx).mem r o = MemCell.of .fp16 (FloatDType.fp16.ofReal 1) := by
        show initMem r o = _
        dsimp only [initMem]
        rw [if_neg hrI, if_neg hrY]
      simp only [BlockState.readMemValue, BlockState.readMemTyped, BlockState.readMemAs, hmem]
      rfl
    have hreadY : (s.withGridIndex idx).readMemValue .real "Y" 0 = some 0 := by
      simp [s, initMem, BlockState.readMemValue, BlockState.readMemTyped, BlockState.readMemAs,
        BlockState.withGridIndex, BlockState.setReg, MemCell.of, MemCell.readAs]
    have hfp16Mul1 : FloatDType.fp16.toWithBot
        (FloatDType.fp16.numericDType.mul (FloatDType.fp16.ofReal 1) (FloatDType.fp16.ofReal 1)) =
        some (1 : ℝ) := by
      simp [FloatDType.numericDType, NumericDType.mul, FloatDType.ofReal, FloatDType.toWithBot,
        FloatDType.ofWithBot, WithBot.realMul]
    have hlt_k : ∀ (p : Nat), p = 0 ∨ p = 1 → ∀ j : Fin 256, (j.val : Int) + (p : Int) * 256 < 512 := by
      intro p hp j; rcases hp with rfl | rfl <;> omega
    have hreadMem_setReg : ∀ (st : BlockState) (n : RegName) (dt : TileDType) (sh : TileShape)
        (v : Tile dt sh) (dt' : TileDType) (r : RegionName) (o : Nat),
        (st.setReg n dt sh v).readMemValue dt' r o = st.readMemValue dt' r o := by
      intros; rfl
    have hpids_setReg : ∀ (st : BlockState) (n : RegName) (dt : TileDType) (sh : TileShape)
        (v : Tile dt sh) (ax : Nat),
        (st.setReg n dt sh v).pids ax = st.pids ax := by
      intros; rfl
    have hstepOne : ∀ (p : Nat), idx.toPids 0 = p → p = 0 ∨ p = 1 →
        Fp.mem "Y" 0 = MemCell.of .real (some (256 : ℝ)) := by
      intro p hpEq hp01
      have htoNat0 : (Int.ofNat 0).toNat = 0 := rfl
      have htoNat0' : (0 : Int).toNat = 0 := rfl
      have h0eq : (!decide ((0 : Int) = -1)) = Bool.true := rfl
      have hInt0 : Int.ofNat 0 = (0 : Int) := rfl
      have hInt512 : Int.ofNat 512 = (512 : Int) := rfl
      have hStep16384 : (256 : Nat) * 64 = 16384 := rfl
      simp only [stepStmts, stepStmt, evalOp, eval_ed1D_0_ofNat, eval_ed1D_1_ofNat,
        eval_ed1D_0_mk, eval_ed1D_1_mk, evalOp_broadcast_all, evalOp_broadcast_fp16,
        evalOp_broadcast_float, evalOp_castFloat_fp16, evalOp_castFloat_real, FloatDType.toTileDType,
        Option.bind_eq_bind, Option.bind_some, Option.bind, pure, Option.pure_def,
        hpids_setReg, hs0_pids0, hpEq, hs0_pids1, Tile.scalar, Tile.vec, Tile.bop,
        Tile.uop, Tile.cop, Tile.expandDim, Tile.ptrAdd, NumericDType.add, NumericDType.mul,
        ComparableDType.eq, ComparableDType.lt,
        dropInsertedIndex_1D_0_ofNat, dropInsertedIndex_1D_1_ofNat,
        dropInsertedIndex_1D_0_mk, dropInsertedIndex_1D_1_mk,
        Broadcast.leftIndex, Broadcast.rightIndex, Region.cast, castTile_self,
        htoNat0, htoNat0', h0eq, hInt0, hInt512, hStep16384,
        stepForRangeIntAux.forRangeInt_unfold, hreadMem_setReg, hreadIdx,
        decide_false, Bool.not_false, ↓reduceIte,
        BlockState.setReg_same, BlockState.setReg_ne_name,
        String.reduceEq, not_false_eq_true, ne_eq] at hEx
      rw [stepForRangeIntAux.step_lt (by decide : (16384 : Nat) ≠ 0) (by decide : (0 : Int) < 512)] at hEx
      simp only [stepStmts, stepStmt, evalOp, evalOp_castIntToNat_all, eval_ed1D_0_ofNat, eval_ed1D_1_ofNat,
        eval_ed1D_0_fin2, eval_ed1D_1_fin2, eval_ed1D_0_mk, eval_ed1D_1_mk, TileShape.insertAxis,
        eval_rsumT_2D_1_mk_fp16, eval_rsumT_2D_1_ofNat_fp16,
        eval_rsumT_2D_1_fin2_fp16, evalOp_broadcast_all, evalOp_broadcast_fp16,
        evalOp_broadcast_float, evalOp_castFloat_fp16, evalOp_castFloat_real, FloatDType.toTileDType,
        Option.bind_eq_bind, Option.bind_some, Option.bind, pure, Option.pure_def,
        Tile.scalar, Tile.vec, Tile.bop, Tile.cop, Tile.expandDim, Tile.ptrAdd,
        NumericDType.add, NumericDType.mul, ComparableDType.lt,
        dropInsertedIndex_1D_0_ofNat, dropInsertedIndex_1D_1_ofNat,
        dropInsertedIndex_1D_0_mk, dropInsertedIndex_1D_1_mk,
        Broadcast.leftIndex, Broadcast.rightIndex, Region.cast, castTile_self,
        Nat.cast_zero, Int.ofNat_zero, Int.zero_add, Int.mul_zero, Int.add_zero,
        hlt_k p hp01, decide_true, Bool.and_self, ↓reduceIte, hreadMem_setReg,
        hreadXW "X" _ (by decide) (by decide), hreadXW "W" _ (by decide) (by decide),
        BlockState.setReg_same, BlockState.setReg_ne_name,
        String.reduceEq, not_false_eq_true, ne_eq] at hEx
      rw [stepForRangeIntAux.step_ge (by decide : (16384 : Nat) ≠ 0) (by decide : (512 : Int) ≤ (16384 : Nat))] at hEx
      have h64ne1 : decide ((64 : Nat) = 1) = Bool.false := rfl
      simp only [Option.bind_some, Option.bind, stepStmts, stepStmt, evalOp,
        evalOp_withPrecision_real, evalOp_withPrecision_gen,
        s, witnessInitState, BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids,
        Tile.scalar, Tile.vec, Tile.bop, Tile.cop, Tile.ptrAdd, NumericDType.add, NumericDType.mul,
        ComparableDType.lt, ComparableDType.eq, h64ne1, decide_false, Bool.false_eq_true, ↓reduceIte,
        TileShape.allIndices, List.foldl_cons, List.foldl_nil, Option.map_some, Option.some.injEq,
        BlockState.setReg_same, BlockState.setReg_ne_name,
        String.reduceEq, not_false_eq_true, ne_eq] at hEx
      subst hEx
      have hfr1 : List.finRange 1 = [⟨0, by decide⟩] := rfl
      have h0lt1 : decide ((0 : Int) < Int.ofNat 1) = Bool.true := rfl
      have hzeroNat : Int.toNat ((0 : Int) * Int.ofNat 1 + (0 : Int) * Int.ofNat 1) = 0 := rfl
      have h0eq0 : Int.ofNat 0 = (0 : Int) := rfl
      have hreadYRec : ∀ r p u np,
          ({ mem := initMem, regs := r, pids := p, undef := u, numPids := np } : BlockState).readMemValue .real "Y" 0 =
            some (0 : ℝ) := by
        intro r p u np
        simp [BlockState.readMemValue, BlockState.readMemTyped, BlockState.readMemAs, initMem, MemCell.of, MemCell.readAs]
      have hins_val1 : ∀ (outIdx : TileIndex (TileShape.eraseAxis [1, 256] (1 : Fin [1, 256].length)))
          (x : Fin (TileShape.axisDim [1, 256] (1 : Fin [1, 256].length))),
          (TileShape.insertAxisIndex [1, 256] (1 : Fin [1, 256].length) outIdx x).2.1.val = x.val :=
        fun _ _ => rfl
      have hins_val2 : ∀ (outIdx : TileIndex (TileShape.eraseAxis [1, 256] (1 : Fin (0 + 2))))
          (x : Fin (TileShape.axisDim [1, 256] (1 : Fin (0 + 2)))),
          (TileShape.insertAxisIndex [1, 256] (1 : Fin (0 + 2)) outIdx x).2.1.val = x.val :=
        fun _ _ => rfl
      have hlt_k_dec1 : ∀ (x : Fin (TileShape.axisDim [1, 256] (1 : Fin [1, 256].length))),
          decide (Int.ofNat x.val + Int.ofNat p * 256 < Int.ofNat 512) = Bool.true := fun x =>
        decide_eq_true (by
          have hx : x.val < 256 := x.isLt
          simp only [Int.ofNat_eq_natCast]
          rcases hp01 with rfl | rfl <;> omega)
      have hlt_k_dec2 : ∀ (x : Fin (TileShape.axisDim [1, 256] (1 : Fin (0 + 2)))),
          decide (Int.ofNat x.val + Int.ofNat p * 256 < Int.ofNat 512) = Bool.true := hlt_k_dec1
      have hsum256_gen : ∀ {n : Nat}, n = 256 →
          @Finset.sum (Fin n) (WithBot ℝ) _ Finset.univ (fun _ => (some (1 : ℝ) : WithBot ℝ)) =
            (some (256 : ℝ) : WithBot ℝ) := by
        intro n hn; subst hn
        change @Finset.sum (Fin 256) (WithBot ℝ) _ Finset.univ (fun _ => ((1 : ℝ) : WithBot ℝ)) = ((256 : ℝ) : WithBot ℝ)
        rw [← WithBot.coe_sum]
        congr 1
        simp [Finset.sum_const, Finset.card_fin]
      have hsum256_1 := hsum256_gen (n := TileShape.axisDim [1, 256] (1 : Fin [1, 256].length)) rfl
      have hsum256_2 := hsum256_gen (n := TileShape.axisDim [1, 256] (1 : Fin (0 + 2))) rfl
      have hsum256_3 := hsum256_gen (n := 256) rfl
      simp only [hfr1, List.flatMap_cons, List.flatMap_nil, List.map_cons, List.map_nil, List.append_nil,
        List.foldl_cons, List.foldl_nil, h0lt1, hzeroNat, hins_val1, hins_val2, Fin.val_eq_zero,
        hlt_k_dec1, hlt_k_dec2, decide_true, and_self, Bool.and_self, Bool.true_and, ↓reduceIte,
        setReg_mem, BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids,
        BlockState.writeMemTyped, BlockState.writeMemAs, Function.update_self,
        Tile.reduceSumTyped, Tile.reduceSum, Tile.reduceSumDrop,
        FloatDType.numericDType, FloatDType.cast, FloatDType.ofWithBot,
        FloatDType.toWithBot, FloatDType.storeValue, FloatDType.ofReal, FloatDType.toTileDType,
        WithBot.realAdd, WithBot.realMul, Option.map₂, hfp16Mul1, hreadMem_setReg, hreadY, hreadYRec,
        MemCell.of, Fin.val_zero, Nat.mul_zero, Nat.add_zero, Nat.zero_add,
        h0eq0, Int.zero_add, Int.mul_zero, Int.add_zero,
        BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq,
        Option.bind, Option.map_some, WithBot.unbotD, WithBot.recBotCoe, id_eq,
        mul_one, add_zero, zero_add, hsum256_1, hsum256_2, hsum256_3]
    rcases hp0 with hp0_val | hp0_val
    · rw [hstepOne 0 hp0_val (Or.inl rfl)]
      intro heq
      have hval := congrArg (fun c => MemCell.readAs c .real) heq
      simp [s, initMem, MemCell.of, MemCell.readAs] at hval
      have hval' := Option.some.inj hval
      norm_num at hval'
    · rw [hstepOne 1 hp0_val (Or.inr rfl)]
      intro heq
      have hval := congrArg (fun c => MemCell.readAs c .real) heq
      simp [s, initMem, MemCell.of, MemCell.readAs] at hval
      have hval' := Option.some.inj hval
      norm_num at hval'
  have hw0 : (hL.frames idx0).writes ("Y", 0) := by
    by_contra hnot
    have heq := Kernel.execFrame_mem_eq_initial_of_not_writes idx0 (hL.frames idx0) "Y" 0 hnot
    exact hExecVal idx0 (Or.inl (mkIdx2D_toPids0 0 0 _ _)) (mkIdx2D_toPids1 0 0 _ _)
      (hL.frames idx0).final (hL.frames idx0).h_exec heq
  have hw1 : (hL.frames idx1).writes ("Y", 0) := by
    by_contra hnot
    have heq := Kernel.execFrame_mem_eq_initial_of_not_writes idx1 (hL.frames idx1) "Y" 0 hnot
    exact hExecVal idx1 (Or.inr (mkIdx2D_toPids0 1 0 _ _)) (mkIdx2D_toPids1 1 0 _ _)
      (hL.frames idx1).final (hL.frames idx1).h_exec heq
  exact hL.h_disjoint idx0 idx1 hne ("Y", 0) hw0 hw1

/-! ## Row 3: `dequantize_rowwise` (`DequantizeRowwise.bodyKernel`) -/

/-- Exact `toAlgorithm?` projection for `DequantizeRowwise.bodyKernel`. -/
theorem dequantizeRowwise_toAlgorithm_ok
    (x_ptr state_x output_ptr : RegionName) (BLOCK_SIZE P2 : Nat) :
    (VeriTile.Bench.Repairs.DequantizeRowwise.bodyKernel x_ptr state_x output_ptr BLOCK_SIZE P2).toAlgorithm? =
    Except.ok (VeriTile.Bench.Repairs.DequantizeRowwise.bodyKernel x_ptr state_x output_ptr BLOCK_SIZE P2).toAlgKernel :=
  toAlgorithm?_eq_ok_toAlgKernel ⟨_, rfl⟩

/-- Owned output write footprint for `dequantize_rowwise` on 1D grid `⟨[Rows]⟩`. -/
def dequantizeRowwiseWrites (output_ptr : RegionName) (BLOCK_SIZE P2 Rows : Nat)
    (idx : GridIndex ⟨[Rows]⟩) : WriteFootprint :=
  fun a =>
    a.1 = output_ptr ∧
      ∃ (li : Fin P2), li.val < BLOCK_SIZE ∧ a.2 = idx.toPids 0 * BLOCK_SIZE + li.val

/-- Tight per-program read domain for `dequantize_rowwise` on 1D grid `⟨[Rows]⟩`:
    row `pid` of `x_ptr` (masked by `< BLOCK_SIZE`) and scalar scale `state_x[pid]`. -/
def dequantizeRowwiseReadDom (x_ptr state_x : RegionName) (BLOCK_SIZE P2 Rows : Nat)
    (idx : GridIndex ⟨[Rows]⟩) : WriteFootprint :=
  fun a =>
    (a.1 = x_ptr ∧
      ∃ (li : Fin P2), li.val < BLOCK_SIZE ∧ a.2 = idx.toPids 0 * BLOCK_SIZE + li.val) ∨
    (a.1 = state_x ∧ a.2 = idx.toPids 0)

/-- Per-kernel in-bounds write theorem for `dequantize_rowwise`:
    every written cell lies inside the wrapper-allocated `(Rows, BLOCK_SIZE)` output tensor
    (`offset < Rows * BLOCK_SIZE`, matching `dequantize_rowwise.py:59-64`). -/
theorem dequantizeRowwise_foot_inBounds
    (output_ptr : RegionName) (BLOCK_SIZE P2 Rows : Nat)
    (idx : GridIndex ⟨[Rows]⟩) (a : RegionName × Nat)
    (h : dequantizeRowwiseWrites output_ptr BLOCK_SIZE P2 Rows idx a) :
    a.1 = output_ptr ∧ a.2 < Rows * BLOCK_SIZE := by
  rcases h with ⟨hr, li, hlt, ho⟩
  refine ⟨hr, ?_⟩
  rw [ho]
  exact row_col_lt_mul (gridIndex1D_pid0_lt idx) hlt

/-- Structural opaque-FP whole-grid theorem for `dequantize_rowwise`
    (`DequantizeRowwise.bodyKernel`).
    Host launcher (`dequantize_rowwise.py:62-66`) launches `(x.shape[0],)` with
    `BLOCK_SIZE = x.shape[1]`, `P2 = triton.next_power_of_2(x.shape[1])`, and binds
    scalar `inv_127 = 1.0 / 127` in registers. -/
theorem dequantizeRowwise_structural
    (x_ptr state_x output_ptr : RegionName) (BLOCK_SIZE P2 Rows : Nat)
    (s : BlockState) (hinv : HasReg s .real [] "inv_127") :
    GridStructural
      (VeriTile.Bench.Repairs.DequantizeRowwise.bodyKernel x_ptr state_x output_ptr BLOCK_SIZE P2)
      ⟨[Rows]⟩ s
      (dequantizeRowwiseWrites output_ptr BLOCK_SIZE P2 Rows)
      (dequantizeRowwiseReadDom x_ptr state_x BLOCK_SIZE P2 Rows) ∧
    (∀ idx a, dequantizeRowwiseWrites output_ptr BLOCK_SIZE P2 Rows idx a →
      a.1 = output_ptr ∧ a.2 < Rows * BLOCK_SIZE) := by
  refine ⟨?_, dequantizeRowwise_foot_inBounds output_ptr BLOCK_SIZE P2 Rows⟩
  have halg := dequantizeRowwise_toAlgorithm_ok x_ptr state_x output_ptr BLOCK_SIZE P2
  apply mkGridStructural _ ⟨[Rows]⟩ s halg
  · intro st idx hregs _
    set R := dequantizeRowwiseReadDom x_ptr state_x BLOCK_SIZE P2 Rows idx
    set W := dequantizeRowwiseWrites output_ptr BLOCK_SIZE P2 Rows idx
    set s0 := st.withGridIndex idx
    have hpid0 : s0.pids 0 = idx.toPids 0 := rfl
    have hinvSt : HasReg s0 .real [] "inv_127" := by
      rcases hinv with ⟨v, hv⟩
      exact ⟨v, by simpa [s0, BlockState.withGridIndex, hregs] using hv⟩
    have hbody : (VeriTile.Bench.Repairs.DequantizeRowwise.bodyKernel x_ptr state_x output_ptr BLOCK_SIZE P2).toAlgKernel.body =
        [Stmt.assign .int [] "pid" (Op.programId 0).castNatToInt,
         Stmt.assign .int [] "block_start"
           (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "pid") (Op.constInt (BLOCK_SIZE : Int))),
         Stmt.assign .int [P2] "arange" (Op.arange P2).castNatToInt,
         Stmt.assign .int [P2] "offsets"
           (Op.add NumericDType.int Broadcast.scalarL (Op.ref .int [] "block_start") (Op.ref .int [P2] "arange")),
         Stmt.assign .bool [P2] "row_mask"
           (Op.lt ComparableDType.int Broadcast.scalarR (Op.ref .int [P2] "arange") (Op.constNat BLOCK_SIZE).castNatToInt),
         Stmt.assign .int [P2] "x"
           (Op.load .int (MemAccess.region (Region.cast x_ptr) (Op.ref .int [P2] "offsets").castIntToNat)
             (MaskOpt.mask (Op.ref .bool [P2] "row_mask"))),
         Stmt.assign .real [] "max_val"
           (Op.load .real (MemAccess.region state_x (Op.ref .int [] "pid").castIntToNat) MaskOpt.none),
         Stmt.assign .real [P2] "output"
           (Op.mul NumericDType.real Broadcast.scalarR
             (Op.mul NumericDType.real Broadcast.scalarL (Op.ref .real [] "max_val")
               (Op.ref .int [P2] "x").intToReal)
             (Op.ref .real [] "inv_127")),
         Stmt.store .fp16 [P2]
           (MemAccess.region (Region.cast output_ptr) (Op.ref .int [P2] "offsets").castIntToNat)
           (Op.castFloat FloatDType.real FloatDType.fp16
             (Op.withPrecision FloatDType.real IndexComputePrecision.fp32 (Op.ref .real [P2] "output")))
           (MaskOpt.mask (Op.ref .bool [P2] "row_mask"))] := by
      simp only [VeriTile.Bench.Repairs.DequantizeRowwise.bodyKernel,
        ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
        ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, Except.bind, bind]
      rfl
    rw [hbody]
    apply StmtsStruct.assign_exact (v := Tile.scalar (idx.toPids 0 : Int))
      (by simp [evalOp, Tile.scalar, hpid0])
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    apply StmtsStruct.assign_exact (v := Tile.scalar ((idx.toPids 0 * BLOCK_SIZE : Nat) : Int))
      (by simp [evalOp, BlockState.setReg, Tile.scalar, Tile.bop, NumericDType.mul, Nat.cast_mul])
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    let arTile : Tile .int [P2] := ⟨fun i => (i.1.val : Int)⟩
    apply StmtsStruct.assign_exact (v := arTile)
      (by simp [evalOp, Tile.vec, arTile])
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    let offTile : Tile .int [P2] := ⟨fun i => ((idx.toPids 0 * BLOCK_SIZE + i.1.val : Nat) : Int)⟩
    apply StmtsStruct.assign_exact (v := offTile)
      (by
        simp only [evalOp, BlockState.setReg, Option.bind_eq_bind, Tile.scalar,
          Tile.bop, NumericDType.add, arTile, offTile]
        apply congrArg some; apply Tile.ext; intro ⟨li, _⟩; push_cast; rfl)
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    let maskTile : Tile .bool [P2] := ⟨fun i => decide (i.1.val < BLOCK_SIZE)⟩
    apply StmtsStruct.assign_exact (v := maskTile)
      (by
        simp only [evalOp, BlockState.setReg, Option.bind_eq_bind, Option.bind_some, Tile.scalar,
          Tile.cop, ComparableDType.lt, arTile, maskTile]
        apply congrArg some; apply Tile.ext; intro ⟨li, _⟩
        change decide ((li.val : Int) < (BLOCK_SIZE : Int)) = decide (li.val < BLOCK_SIZE)
        simp only [Int.ofNat_lt])
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    -- load x
    apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg]; rfl⟩
      (by
        apply op_readsWithin_load_region_mask
          (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
          (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
        intro offs hoffs ⟨li, _⟩ ⟨ms, hms, hact⟩
        have hO : offs = ⟨fun i => (offTile.data i).toNat⟩ :=
          Option.some.inj (hoffs.symm.trans (by simp [evalOp, BlockState.setReg]))
        have hM : ms = maskTile :=
          Option.some.inj (hms.symm.trans (by simp [evalOp, BlockState.setReg]))
        subst hO; subst hM
        have hlt : li.val < BLOCK_SIZE := of_decide_eq_true hact
        exact Or.inl ⟨rfl, li, hlt, by dsimp only [offTile]; exact Int.toNat_natCast _⟩)
    intro vX
    -- load max_val
    apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg]; rfl⟩
      (by
        apply op_readsWithin_load_region_none (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
        intro offs hoffs _
        have hO : offs = Tile.scalar (idx.toPids 0) :=
          Option.some.inj (hoffs.symm.trans (by simp [evalOp, BlockState.setReg, Tile.scalar]))
        subst hO
        exact Or.inr ⟨rfl, rfl⟩)
    intro vMax
    -- output = max_val * x * inv_127
    rcases hinvSt with ⟨vInv, hvInv⟩
    apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg, hvInv]; rfl⟩
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    intro vOut
    -- store output
    apply StmtsStruct.store_region_mask
      ⟨_, by simp [evalOp, BlockState.setReg]; rfl⟩
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      (masks := maskTile) (by simp [evalOp, BlockState.setReg])
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      (offs := ⟨fun i => (offTile.data i).toNat⟩) (by simp [evalOp, BlockState.setReg])
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    · intro ⟨li, _⟩ hact
      exact ⟨rfl, li, of_decide_eq_true hact, by dsimp only [offTile]; exact Int.toNat_natCast _⟩
    · intro s' _ _ _ _
      apply StmtsStruct.nil_hit
      · intro a ⟨⟨hr, li, hlt, ho⟩, hNotHit⟩
        apply hNotHit
        refine ⟨(li, PUnit.unit), decide_eq_true hlt, ?_⟩
        apply Prod.ext
        · exact hr.symm
        · dsimp only [offTile]; rw [Int.toNat_natCast]; exact ho.symm
      · trivial
  · intro i j hne a ⟨_, li1, hlt1, ho1⟩ ⟨_, li2, hlt2, ho2⟩
    have hEq : i.toPids 0 * BLOCK_SIZE + li1.val = j.toPids 0 * BLOCK_SIZE + li2.val :=
      ho1.symm.trans ho2
    exact gridIndex1D_ne_pid0 hne (row_col_injective hlt1 hlt2 hEq)

/-! ## Row 4: `fp4_to_bf16` (Exact `toAlgorithm?` refusal on non-scalar runtime bitcast) -/

/-- Exact front-end refusal for `Fp4ToBf16.Pasted.originalKernel`:
    the inlined helper `_fp4_packed_to_bf16` (`fp4_to_bf16.py:79`) performs
    `result.to(tl.float32, bitcast=True)` on a 1D tile of shape `[BLOCK_SIZE_IN * 2]`,
    which `ComputeOp.toAlgorithm?` explicitly refuses with
    `EraseDTypeError.requiresComputeSemantics "non-scalar runtime bitcast"`. -/
theorem fp4ToBf16_toAlgorithm_refusal (x_ptr output_ptr : RegionName) (n_elements_in BLOCK_SIZE_IN : Nat) :
    (VeriTile.Bench.Repairs.Fp4ToBf16.Pasted.originalKernel x_ptr output_ptr n_elements_in BLOCK_SIZE_IN).toAlgorithm? =
      Except.error (.requiresComputeSemantics "non-scalar runtime bitcast") := by
  simp only [VeriTile.Bench.Repairs.Fp4ToBf16.Pasted.originalKernel,
    ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
    ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType,
    Except.bind, bind]

/-- Convenience refusal corollary on `Fp4ToBf16.Kernels.source p`. -/
theorem fp4ToBf16_source_toAlgorithm_refusal
    (p : VeriTile.Bench.TritonBenchG.Fp4ToBf16.FPValue.Parameters) :
    (VeriTile.Bench.Repairs.Fp4ToBf16.Kernels.source p).toAlgorithm? =
      Except.error (.requiresComputeSemantics "non-scalar runtime bitcast") :=
  fp4ToBf16_toAlgorithm_refusal p.input p.output p.count p.block

/-! ## Row 5: `iv_dependent_matmul` (`IvDependentMatmulDotShape.Kernel.originalKernel` / `quotation`, all 5 schedules) -/

/-- Exact `toAlgorithm?` projection for `IvDependentMatmulDotShape.Kernel.originalKernel`
    across all 5 pointer schedules (`pre_load`, `post_load`, `post_pre_mixed`,
    `post_load_two_iters`, `post_load_three_iters`). -/
theorem ivDependentMatmul_toAlgorithm_ok
    (dtype : FloatDType) (a_ptr b_ptr c_ptr : RegionName)
    (M N K stride_am stride_ak stride_bk stride_bn stride_cm stride_cn
      BLOCK_SIZE_M BLOCK_SIZE_N BLOCK_SIZE_K : Nat)
    (sch : VeriTile.Bench.TritonBenchG.IvDependentMatmul.Kernels.Schedule) :
    (VeriTile.Bench.Repairs.IvDependentMatmulDotShape.Kernel.originalKernel dtype a_ptr b_ptr c_ptr
      M N K stride_am stride_ak stride_bk stride_bn stride_cm stride_cn
      BLOCK_SIZE_M BLOCK_SIZE_N BLOCK_SIZE_K sch.name).toAlgorithm? =
    Except.ok (VeriTile.Bench.Repairs.IvDependentMatmulDotShape.Kernel.originalKernel dtype a_ptr b_ptr c_ptr
      M N K stride_am stride_ak stride_bk stride_bn stride_cm stride_cn
      BLOCK_SIZE_M BLOCK_SIZE_N BLOCK_SIZE_K sch.name).toAlgKernel := by
  apply toAlgorithm?_eq_ok_toAlgKernel
  cases sch <;> exact ⟨_, rfl⟩

/-- Owned output write footprint for `iv_dependent_matmul` on 1D grid `⟨[G]⟩`. -/
def ivDependentMatmulWrites (c_ptr : RegionName)
    (M N stride_cm stride_cn BLOCK_SIZE_M BLOCK_SIZE_N G : Nat)
    (idx : GridIndex ⟨[G]⟩) : WriteFootprint :=
  let num_pid_n := (N + BLOCK_SIZE_N - 1) / BLOCK_SIZE_N
  let pid_m := idx.toPids 0 / num_pid_n
  let pid_n := idx.toPids 0 % num_pid_n
  fun a =>
    a.1 = c_ptr ∧
      ∃ (mi : Fin BLOCK_SIZE_M) (ni : Fin BLOCK_SIZE_N),
        pid_m * BLOCK_SIZE_M + mi.val < M ∧
        pid_n * BLOCK_SIZE_N + ni.val < N ∧
        a.2 = stride_cm * (pid_m * BLOCK_SIZE_M + mi.val) +
              stride_cn * (pid_n * BLOCK_SIZE_N + ni.val)

/-- Tight per-program read domain for `iv_dependent_matmul` on 1D grid `⟨[G]⟩`:
    wrapped row indices `((pid_m * BM + mi) % M)` of `a_ptr` and wrapped column indices
    `((pid_n * BN + ni) % N)` of `b_ptr` across all active `k < K` tiles. -/
def ivDependentMatmulReadDom (a_ptr b_ptr : RegionName)
    (M N K stride_am stride_ak stride_bk stride_bn BLOCK_SIZE_M BLOCK_SIZE_N BLOCK_SIZE_K G : Nat)
    (idx : GridIndex ⟨[G]⟩) : WriteFootprint :=
  let num_pid_n := (N + BLOCK_SIZE_N - 1) / BLOCK_SIZE_N
  let pid_m := idx.toPids 0 / num_pid_n
  let pid_n := idx.toPids 0 % num_pid_n
  fun a =>
    (a.1 = a_ptr ∧
      ∃ (mi : Fin BLOCK_SIZE_M) (kblk : Nat) (ki : Fin BLOCK_SIZE_K),
        kblk < (K + BLOCK_SIZE_K - 1) / BLOCK_SIZE_K ∧
        ki.val + kblk * BLOCK_SIZE_K < K ∧
        a.2 = ((pid_m * BLOCK_SIZE_M + mi.val) % M) * stride_am +
              (ki.val + kblk * BLOCK_SIZE_K) * stride_ak) ∨
    (a.1 = b_ptr ∧
      ∃ (ni : Fin BLOCK_SIZE_N) (kblk : Nat) (ki : Fin BLOCK_SIZE_K),
        kblk < (K + BLOCK_SIZE_K - 1) / BLOCK_SIZE_K ∧
        ki.val + kblk * BLOCK_SIZE_K < K ∧
        a.2 = (ki.val + kblk * BLOCK_SIZE_K) * stride_bk +
              ((pid_n * BLOCK_SIZE_N + ni.val) % N) * stride_bn)

/-- Shared loop-body + post-loop epilogue helper for all 5 `iv_dependent_matmul` schedules. -/
private theorem ivDependentMatmul_after_ptrs
    (dtype : FloatDType) (a_ptr b_ptr c_ptr : RegionName)
    (M N K sam sak sbk sbn scm scn BM BN BK G : Nat)
    (_hM : 0 < M) (_hN : 0 < N) (_hBM : 0 < BM) (_hBN : 0 < BN) (hBK : 0 < BK)
    (idx : GridIndex ⟨[G]⟩)
    (sch : VeriTile.Bench.TritonBenchG.IvDependentMatmul.Kernels.Schedule)
    (s : BlockState) :
    let num_pid_n := (N + BN - 1) / BN
    let pid_m := idx.toPids 0 / num_pid_n
    let pid_n := idx.toPids 0 % num_pid_n
    let aBase : Tile .ptr [BM, BK] :=
      ⟨fun i => (a_ptr, ((pid_m * BM + i.1.val) % M) * sam + i.2.1.val * sak)⟩
    let bBase : Tile .ptr [BK, BN] :=
      ⟨fun i => (b_ptr, i.1.val * sbk + ((pid_n * BN + i.2.1.val) % N) * sbn)⟩
    let aAt : Nat → Tile .ptr [BM, BK] := fun k =>
      ⟨fun i => (a_ptr, ((pid_m * BM + i.1.val) % M) * sam + (i.2.1.val + k * BK) * sak)⟩
    let bAt : Nat → Tile .ptr [BK, BN] := fun k =>
      ⟨fun i => (b_ptr, (i.1.val + k * BK) * sbk + ((pid_n * BN + i.2.1.val) % N) * sbn)⟩
    let offsK : Tile .int [BK] := ⟨fun i => (i.1.val : Int)⟩
    s.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) →
    s.regs .int [] "pid_n" = some (Tile.scalar (pid_n : Int)) →
    s.regs .int [BK] "offs_k" = some offsK →
    s.regs .ptr [BM, BK] "a_ptr" = some aBase →
    s.regs .ptr [BK, BN] "b_ptr" = some bBase →
    s.regs .ptr [BM, BK] "a_ptrs" = some (aAt 0) →
    s.regs .ptr [BK, BN] "b_ptrs" = some (bAt 0) →
    (sch = .two ∨ sch = .three →
      s.regs .ptr [BM, BK] "a_ptrs_next" = some (aAt 1) ∧
      s.regs .ptr [BK, BN] "b_ptrs_next" = some (bAt 1)) →
    (sch = .three →
      s.regs .ptr [BM, BK] "a_ptrs_next_next" = some (aAt 2) ∧
      s.regs .ptr [BK, BN] "b_ptrs_next_next" = some (bAt 2)) →
    let preStmts : List Stmt := match sch with
      | .preLoad =>
        [Stmt.assign .ptr [BM, BK] "a_ptrs"
           (Op.ptrAdd Broadcast.scalarR (Op.ref .ptr [BM, BK] "a_ptr")
             (Op.mul NumericDType.int Broadcast.nil
               (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "k64") (Op.constNat BK).castNatToInt)
               (Op.constNat sak).castNatToInt).castIntToNat),
         Stmt.assign .ptr [BK, BN] "b_ptrs"
           (Op.ptrAdd Broadcast.scalarR (Op.ref .ptr [BK, BN] "b_ptr")
             (Op.mul NumericDType.int Broadcast.nil
               (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "k64") (Op.constNat BK).castNatToInt)
               (Op.constNat sbk).castNatToInt).castIntToNat)]
      | .mixed =>
        [Stmt.assign .ptr [BM, BK] "a_ptrs"
           (Op.ptrAdd Broadcast.scalarR (Op.ref .ptr [BM, BK] "a_ptr")
             (Op.mul NumericDType.int Broadcast.nil
               (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "k64") (Op.constNat BK).castNatToInt)
               (Op.constNat sak).castNatToInt).castIntToNat)]
      | _ => []
    let postStmts : List Stmt := match sch with
      | .postLoad =>
        [Stmt.assign .ptr [BM, BK] "a_ptrs"
           (Op.ptrAdd Broadcast.scalarR (Op.ref .ptr [BM, BK] "a_ptr")
             (Op.mul NumericDType.int Broadcast.nil
               (Op.mul NumericDType.int Broadcast.nil
                 (Op.add NumericDType.int Broadcast.nil (Op.ref .int [] "k64") (Op.constInt 1))
                 (Op.constNat BK).castNatToInt)
               (Op.constNat sak).castNatToInt).castIntToNat),
         Stmt.assign .ptr [BK, BN] "b_ptrs"
           (Op.ptrAdd Broadcast.scalarR (Op.ref .ptr [BK, BN] "b_ptr")
             (Op.mul NumericDType.int Broadcast.nil
               (Op.mul NumericDType.int Broadcast.nil
                 (Op.add NumericDType.int Broadcast.nil (Op.ref .int [] "k64") (Op.constInt 1))
                 (Op.constNat BK).castNatToInt)
               (Op.constNat sbk).castNatToInt).castIntToNat)]
      | .mixed =>
        [Stmt.assign .ptr [BK, BN] "b_ptrs"
           (Op.ptrAdd Broadcast.scalarR (Op.ref .ptr [BK, BN] "b_ptr")
             (Op.mul NumericDType.int Broadcast.nil
               (Op.mul NumericDType.int Broadcast.nil
                 (Op.add NumericDType.int Broadcast.nil (Op.ref .int [] "k64") (Op.constInt 1))
                 (Op.constNat BK).castNatToInt)
               (Op.constNat sbk).castNatToInt).castIntToNat)]
      | .two =>
        [Stmt.assign .ptr [BM, BK] "a_ptrs" (Op.ref .ptr [BM, BK] "a_ptrs_next"),
         Stmt.assign .ptr [BK, BN] "b_ptrs" (Op.ref .ptr [BK, BN] "b_ptrs_next"),
         Stmt.assign .ptr [BM, BK] "a_ptrs_next"
           (Op.ptrAdd Broadcast.scalarR (Op.ref .ptr [BM, BK] "a_ptr")
             (Op.mul NumericDType.int Broadcast.nil
               (Op.mul NumericDType.int Broadcast.nil
                 (Op.add NumericDType.int Broadcast.nil (Op.ref .int [] "k64") (Op.constInt 2))
                 (Op.constNat BK).castNatToInt)
               (Op.constNat sak).castNatToInt).castIntToNat),
         Stmt.assign .ptr [BK, BN] "b_ptrs_next"
           (Op.ptrAdd Broadcast.scalarR (Op.ref .ptr [BK, BN] "b_ptr")
             (Op.mul NumericDType.int Broadcast.nil
               (Op.mul NumericDType.int Broadcast.nil
                 (Op.add NumericDType.int Broadcast.nil (Op.ref .int [] "k64") (Op.constInt 2))
                 (Op.constNat BK).castNatToInt)
               (Op.constNat sbk).castNatToInt).castIntToNat)]
      | .three =>
        [Stmt.assign .ptr [BM, BK] "a_ptrs" (Op.ref .ptr [BM, BK] "a_ptrs_next"),
         Stmt.assign .ptr [BK, BN] "b_ptrs" (Op.ref .ptr [BK, BN] "b_ptrs_next"),
         Stmt.assign .ptr [BM, BK] "a_ptrs_next" (Op.ref .ptr [BM, BK] "a_ptrs_next_next"),
         Stmt.assign .ptr [BK, BN] "b_ptrs_next" (Op.ref .ptr [BK, BN] "b_ptrs_next_next"),
         Stmt.assign .ptr [BM, BK] "a_ptrs_next_next"
           (Op.ptrAdd Broadcast.scalarR (Op.ref .ptr [BM, BK] "a_ptr")
             (Op.mul NumericDType.int Broadcast.nil
               (Op.mul NumericDType.int Broadcast.nil
                 (Op.add NumericDType.int Broadcast.nil (Op.ref .int [] "k64") (Op.constInt 3))
                 (Op.constNat BK).castNatToInt)
               (Op.constNat sak).castNatToInt).castIntToNat),
         Stmt.assign .ptr [BK, BN] "b_ptrs_next_next"
           (Op.ptrAdd Broadcast.scalarR (Op.ref .ptr [BK, BN] "b_ptr")
             (Op.mul NumericDType.int Broadcast.nil
               (Op.mul NumericDType.int Broadcast.nil
                 (Op.add NumericDType.int Broadcast.nil (Op.ref .int [] "k64") (Op.constInt 3))
                 (Op.constNat BK).castNatToInt)
               (Op.constNat sbk).castNatToInt).castIntToNat)]
      | .preLoad => []
    let coreStmts : List Stmt :=
      [Stmt.assign dtype.toTileDType [BM, BK] "a"
         (Op.load dtype.toTileDType (MemAccess.ptr (Op.ref .ptr [BM, BK] "a_ptrs"))
           (MaskOpt.maskOther
             (Op.remap [BM, BK] Broadcast.nil.consSame.consL.leftIndex
               (Op.lt ComparableDType.int Broadcast.scalarR
                 (Op.expandDim 0 (Op.ref .int [BK] "offs_k"))
                 (Op.sub NumericDType.int Broadcast.nil (Op.constNat K).castNatToInt
                   (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "k64") (Op.constNat BK).castNatToInt))))
             ((Op.castFloat FloatDType.real dtype (Op.const 0.0)).broadcast [BM, BK]))),
       Stmt.assign dtype.toTileDType [BK, BN] "b"
         (Op.load dtype.toTileDType (MemAccess.ptr (Op.ref .ptr [BK, BN] "b_ptrs"))
           (MaskOpt.maskOther
             (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
               (Op.lt ComparableDType.int Broadcast.scalarR
                 (Op.expandDim 1 (Op.ref .int [BK] "offs_k"))
                 (Op.sub NumericDType.int Broadcast.nil (Op.constNat K).castNatToInt
                   (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "k64") (Op.constNat BK).castNatToInt))))
             ((Op.castFloat FloatDType.real dtype (Op.const 0.0)).broadcast [BK, BN]))),
       Stmt.assign .real [BM, BN] "accumulator"
         (Op.add NumericDType.real Broadcast.nil.consSame.consSame
           (Op.ref .real [BM, BN] "accumulator")
           (Op.castFloat FloatDType.fp32 FloatDType.real
             (Op.dotTyped (batch := []) dtype dtype FloatDType.fp32
               (Op.ref dtype.toTileDType [BM, BK] "a")
               (Op.ref dtype.toTileDType [BK, BN] "b"))))]
    StmtsStruct
      (ivDependentMatmulReadDom a_ptr b_ptr M N K sam sak sbk sbn BM BN BK G idx)
      (ivDependentMatmulWrites c_ptr M N scm scn BM BN G idx)
      (ivDependentMatmulWrites c_ptr M N scm scn BM BN G idx)
      ([Stmt.assign .real [BM, BN] "accumulator" (Op.full [BM, BN] (Op.const 0)),
        Stmt.forRangeInt "k" (Op.constInt 0)
          (Op.tritonDiv IntegralDType.int Broadcast.nil
            (Op.add NumericDType.int Broadcast.nil (Op.constNat K).castNatToInt
              (Op.sub NumericDType.int Broadcast.nil (Op.constNat BK).castNatToInt (Op.constInt 1)))
            (Op.constNat BK).castNatToInt)
          (Op.constNat 1)
          (Stmt.assign .int [] "k64" (Op.ref .int [] "k") :: (preStmts ++ coreStmts ++ postStmts)),
        Stmt.assign .fp16 [BM, BN] "c"
          (Op.castFloat FloatDType.real FloatDType.fp16
            (Op.withPrecision FloatDType.real IndexComputePrecision.fp32 (Op.ref .real [BM, BN] "accumulator"))),
        Stmt.assign .int [BM] "offs_cm"
          (Op.add NumericDType.int Broadcast.scalarL
            (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "pid_m") (Op.constNat BM).castNatToInt)
            (Op.arange BM).castNatToInt),
        Stmt.assign .int [BN] "offs_cn"
          (Op.add NumericDType.int Broadcast.scalarL
            (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "pid_n") (Op.constNat BN).castNatToInt)
            (Op.arange BN).castNatToInt),
        Stmt.assign .ptr [BM, BN] "c_ptrs"
          (Op.ptrAdd Broadcast.scalarL (Op.ptrBase c_ptr)
            (Op.add NumericDType.int Broadcast.nil.consL.consR
              (Op.mul NumericDType.int Broadcast.scalarL (Op.constNat scm).castNatToInt
                (Op.expandDim 1 (Op.ref .int [BM] "offs_cm")))
              (Op.mul NumericDType.int Broadcast.scalarL (Op.constNat scn).castNatToInt
                (Op.expandDim 0 (Op.ref .int [BN] "offs_cn")))).castIntToNat),
        Stmt.assign .bool [BM, BN] "c_mask"
          (Op.boolAnd Broadcast.nil.consL.consR
            (Op.lt ComparableDType.int Broadcast.scalarR (Op.expandDim 1 (Op.ref .int [BM] "offs_cm")) (Op.constNat M).castNatToInt)
            (Op.lt ComparableDType.int Broadcast.scalarR (Op.expandDim 0 (Op.ref .int [BN] "offs_cn")) (Op.constNat N).castNatToInt)),
        Stmt.store dtype.toTileDType [BM, BN] (MemAccess.ptr (Op.ref .ptr [BM, BN] "c_ptrs"))
          (Op.castFloat FloatDType.fp16 dtype
            (Op.withPrecision FloatDType.fp16 IndexComputePrecision.fp32 (Op.ref .fp16 [BM, BN] "c")))
          (MaskOpt.mask (Op.ref .bool [BM, BN] "c_mask"))])
      s (fun _ => True) := by
  intro num_pid_n pid_m pid_n aBase bBase aAt bAt offsK
    hpm hpn hoffK haBase hbBase haPtrs hbPtrs hNext hNext2
    preStmts postStmts coreStmts
  set R := ivDependentMatmulReadDom a_ptr b_ptr M N K sam sak sbk sbn BM BN BK G idx
  set W := ivDependentMatmulWrites c_ptr M N scm scn BM BN G idx
  have hStopEq : ((K : Int) + ((BK : Int) - 1)).tdiv (BK : Int) = (((K + BK - 1) / BK : Nat) : Int) := by
    have h1 : (K : Int) + ((BK : Int) - 1) = ((K + BK - 1 : Nat) : Int) := by omega
    rw [h1]; rfl
  -- accumulator = zeros
  apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
  intro vAcc0
  -- forRangeInt k
  let Pinv : Int → BlockState → Prop := fun cur u =>
    0 ≤ cur ∧
    u.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) ∧
    u.regs .int [] "pid_n" = some (Tile.scalar (pid_n : Int)) ∧
    u.regs .int [BK] "offs_k" = some offsK ∧
    u.regs .ptr [BM, BK] "a_ptr" = some aBase ∧
    u.regs .ptr [BK, BN] "b_ptr" = some bBase ∧
    (sch ≠ .preLoad ∧ sch ≠ .mixed → u.regs .ptr [BM, BK] "a_ptrs" = some (aAt cur.toNat)) ∧
    (sch ≠ .preLoad → u.regs .ptr [BK, BN] "b_ptrs" = some (bAt cur.toNat)) ∧
    (sch = .two ∨ sch = .three →
      u.regs .ptr [BM, BK] "a_ptrs_next" = some (aAt (cur.toNat + 1)) ∧
      u.regs .ptr [BK, BN] "b_ptrs_next" = some (bAt (cur.toNat + 1))) ∧
    (sch = .three →
      u.regs .ptr [BM, BK] "a_ptrs_next_next" = some (aAt (cur.toNat + 2)) ∧
      u.regs .ptr [BK, BN] "b_ptrs_next_next" = some (bAt (cur.toNat + 2))) ∧
    HasReg u .real [BM, BN] "accumulator"
  apply StmtsStruct.forRangeInt_cons
    (sv := Tile.scalar 0) (ev := Tile.scalar (((K + BK - 1) / BK : Nat) : Int)) (stv := Tile.scalar 1)
    (by simp [evalOp]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    (by
      rw [evalOp_tritonDiv_int_scalar (x := (K : Int) + ((BK : Int) - 1)) (y := (BK : Int))
        (by simp [evalOp, Tile.scalar, Tile.bop, NumericDType.add, NumericDType.sub])
        (by simp [evalOp, Tile.scalar])]
      exact congrArg (fun z => some (Tile.scalar z)) hStopEq)
    (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    (by simp [evalOp]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    (by decide) Pinv
  · refine ⟨le_refl 0, by simp [BlockState.setReg, hpm], by simp [BlockState.setReg, hpn],
      by simp [BlockState.setReg, hoffK], by simp [BlockState.setReg, haBase],
      by simp [BlockState.setReg, hbBase],
      fun _ => by simp [BlockState.setReg, haPtrs],
      fun _ => by simp [BlockState.setReg, hbPtrs],
      fun h23 => ⟨by simp [BlockState.setReg, (hNext h23).1], by simp [BlockState.setReg, (hNext h23).2]⟩,
      fun h3 => ⟨by simp [BlockState.setReg, (hNext2 h3).1], by simp [BlockState.setReg, (hNext2 h3).2]⟩,
      ⟨vAcc0, by simp [BlockState.setReg]⟩⟩
  · intro cur u hcur hInv
    obtain ⟨hcurNN, hpmU, hpnU, hoffKU, haBaseU, hbBaseU, haPtrsU, hbPtrsU, hNextU, hNext2U, ⟨vAcc, hAccU⟩⟩ := hInv
    have hkLt : cur.toNat < (K + BK - 1) / BK := by
      simp only [Tile.scalar] at hcur; omega
    have hcurEq : (cur.toNat : Int) = cur := Int.toNat_of_nonneg hcurNN
    -- k64 = k
    apply StmtsStruct.assign_exact (v := Tile.scalar cur)
      (by simp [evalOp, BlockState.setReg]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    -- Helper: ptrAdd on aBase / bBase by ((cur + delta) * BK * stride)
    have hAddA : ∀ (delta : Nat),
        Tile.ptrAdd Broadcast.scalarR aBase (Tile.scalar (((cur + (delta : Int)) * (BK : Int) * (sam * 0 + sak : Int)).toNat)) =
        aAt (cur.toNat + delta) := by
      intro delta
      apply Tile.ext; intro ⟨mi, ki, _⟩
      simp only [Tile.ptrAdd, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex, aBase, aAt]
      refine Prod.ext rfl ?_
      have : ((cur + (delta : Int)) * (BK : Int) * ((sam : Int) * 0 + (sak : Int))).toNat = (cur.toNat + delta) * BK * sak := by
        rw [← hcurEq, Int.mul_zero, Int.zero_add, ← Int.natCast_add, ← Int.natCast_mul, ← Int.natCast_mul, Int.toNat_natCast, Int.toNat_natCast]
      rw [this]; ring
    have hAddB : ∀ (delta : Nat),
        Tile.ptrAdd Broadcast.scalarR bBase (Tile.scalar (((cur + (delta : Int)) * (BK : Int) * (sbk : Int)).toNat)) =
        bAt (cur.toNat + delta) := by
      intro delta
      apply Tile.ext; intro ⟨ki, ni, _⟩
      simp only [Tile.ptrAdd, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex, bBase, bAt]
      refine Prod.ext rfl ?_
      have : ((cur + (delta : Int)) * (BK : Int) * (sbk : Int)).toNat = (cur.toNat + delta) * BK * sbk := by
        rw [← hcurEq, ← Int.natCast_add, ← Int.natCast_mul, ← Int.natCast_mul, Int.toNat_natCast, Int.toNat_natCast]
      rw [this]; ring
    -- Helper stepping coreStmts + postStmts once a_ptrs = aAt cur.toNat and b_ptrs = bAt cur.toNat
    have hCorePost : ∀ (u1 : BlockState),
        u1.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) →
        u1.regs .int [] "pid_n" = some (Tile.scalar (pid_n : Int)) →
        u1.regs .int [] "k64" = some (Tile.scalar cur) →
        u1.regs .int [BK] "offs_k" = some offsK →
        u1.regs .ptr [BM, BK] "a_ptr" = some aBase →
        u1.regs .ptr [BK, BN] "b_ptr" = some bBase →
        u1.regs .ptr [BM, BK] "a_ptrs" = some (aAt cur.toNat) →
        u1.regs .ptr [BK, BN] "b_ptrs" = some (bAt cur.toNat) →
        (sch = .two ∨ sch = .three →
          u1.regs .ptr [BM, BK] "a_ptrs_next" = some (aAt (cur.toNat + 1)) ∧
          u1.regs .ptr [BK, BN] "b_ptrs_next" = some (bAt (cur.toNat + 1))) →
        (sch = .three →
          u1.regs .ptr [BM, BK] "a_ptrs_next_next" = some (aAt (cur.toNat + 2)) ∧
          u1.regs .ptr [BK, BN] "b_ptrs_next_next" = some (bAt (cur.toNat + 2))) →
        u1.regs .real [BM, BN] "accumulator" = some vAcc →
        StmtsStruct R W (fun _ => False) (coreStmts ++ postStmts) u1 (fun u' => Pinv (cur + 1) u') := by
      intro u1 hpm1 hpn1 hk641 hoffK1 haB1 hbB1 haP1 hbP1 hN1 hN21 hAcc1
      dsimp only [coreStmts]
      rw [List.cons_append, List.cons_append, List.cons_append, List.nil_append]
      -- load a
      have haRead : (Op.load dtype.toTileDType (MemAccess.ptr (Op.ref .ptr [BM, BK] "a_ptrs"))
          (MaskOpt.maskOther
            (Op.remap [BM, BK] Broadcast.nil.consSame.consL.leftIndex
              (Op.lt ComparableDType.int Broadcast.scalarR
                (Op.expandDim 0 (Op.ref .int [BK] "offs_k"))
                (Op.sub NumericDType.int Broadcast.nil (Op.constNat K).castNatToInt
                  (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "k64") (Op.constNat BK).castNatToInt))))
            ((Op.castFloat FloatDType.real dtype (Op.const 0.0)).broadcast [BM, BK]))).ReadsWithin R u1 := by
        apply op_readsWithin_load_ptr_maskOther
          (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
          (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
          (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
        intro ptrs hptrs ⟨mi, ki, _⟩ ⟨ms, hms, hact⟩
        have hP : ptrs = aAt cur.toNat := Option.some.inj (hptrs.symm.trans (by simp [evalOp, haP1]))
        have hM : ms.data (mi, ki, PUnit.unit) = decide ((ki.val : Int) < (K : Int) - cur * (BK : Int)) := by
          have : evalOp
              (Op.remap [BM, BK] Broadcast.nil.consSame.consL.leftIndex
                (Op.lt ComparableDType.int Broadcast.scalarR
                  (Op.expandDim 0 (Op.ref .int [BK] "offs_k"))
                  (Op.sub NumericDType.int Broadcast.nil (Op.constNat K).castNatToInt
                    (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "k64") (Op.constNat BK).castNatToInt))))
              u1 = some ⟨fun j => decide ((j.2.1.val : Int) < (K : Int) - cur * (BK : Int))⟩ := by
            simp only [evalOp, eval_ed1D_0_ofNat, eval_ed1D_0_mk, hoffK1, hk641, Option.bind_eq_bind, Option.bind_some, Tile.remap,
              Tile.cop, Tile.expandDim, Tile.bop, Tile.scalar, ComparableDType.lt, NumericDType.sub,
              NumericDType.mul, TileShape.dropInsertedIndex, Broadcast.leftIndex, Broadcast.rightIndex, castTile_self, offsK]
            apply congrArg some; apply Tile.ext; intro ⟨_, _, _⟩; rfl
          have hEq := Option.some.inj (hms.symm.trans this)
          rw [hEq]
        subst hP
        rw [hM] at hact
        have hltI : (ki.val : Int) < (K : Int) - cur * (BK : Int) := of_decide_eq_true hact
        have hltN : ki.val + cur.toNat * BK < K := by
          rw [← hcurEq] at hltI; omega
        exact Or.inl ⟨rfl, mi, cur.toNat, ki, hkLt, hltN, rfl⟩
      apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, haP1, hoffK1, hk641, Option.bind_some]; rfl⟩ haRead
      intro vA
      -- load b
      apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg, hbP1, hoffK1, hk641, Option.bind_some]; rfl⟩
        (by
          apply op_readsWithin_load_ptr_maskOther
            (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
            (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
            (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
          intro ptrs hptrs ⟨ki, ni, _⟩ ⟨ms, hms, hact⟩
          have hP : ptrs = bAt cur.toNat :=
            Option.some.inj (hptrs.symm.trans (by simp [evalOp, BlockState.setReg, hbP1]))
          have hM : ms.data (ki, ni, PUnit.unit) = decide ((ki.val : Int) < (K : Int) - cur * (BK : Int)) := by
            have : evalOp
                (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
                  (Op.lt ComparableDType.int Broadcast.scalarR
                    (Op.expandDim 1 (Op.ref .int [BK] "offs_k"))
                    (Op.sub NumericDType.int Broadcast.nil (Op.constNat K).castNatToInt
                      (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "k64") (Op.constNat BK).castNatToInt))))
                (u1.setReg "a" dtype.toTileDType [BM, BK] vA) =
                some ⟨fun j => decide ((j.1.val : Int) < (K : Int) - cur * (BK : Int))⟩ := by
              simp only [evalOp, eval_ed1D_1_ofNat, eval_ed1D_1_mk, BlockState.setReg, hoffK1, hk641, Option.bind_eq_bind,
                Option.bind_some, Tile.remap, Tile.cop, Tile.expandDim, Tile.bop, Tile.scalar,
                ComparableDType.lt, NumericDType.sub, NumericDType.mul, TileShape.dropInsertedIndex,
                Broadcast.leftIndex, Broadcast.rightIndex, castTile_self, offsK]
              apply congrArg some; apply Tile.ext; intro ⟨_, _, _⟩; rfl
            have hEq := Option.some.inj (hms.symm.trans this)
            rw [hEq]
          subst hP
          rw [hM] at hact
          have hltI : (ki.val : Int) < (K : Int) - cur * (BK : Int) := of_decide_eq_true hact
          have hltN : ki.val + cur.toNat * BK < K := by
            rw [← hcurEq] at hltI; omega
          exact Or.inr ⟨rfl, ni, cur.toNat, ki, hkLt, hltN, rfl⟩)
      intro vB
      -- accumulator += dot(a, b)
      apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg, hAcc1]; rfl⟩
        (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      intro vAcc'
      have hToNatSucc : (cur + 1).toNat = cur.toNat + 1 := by omega
      -- Now dispatch postStmts by schedule
      cases sch with
      | preLoad =>
        exact StmtsStruct.nil ⟨by omega, by simp [BlockState.setReg, hpm1],
          by simp [BlockState.setReg, hpn1], by simp [BlockState.setReg, hoffK1],
          by simp [BlockState.setReg, haB1], by simp [BlockState.setReg, hbB1],
          fun h => absurd rfl h.1, fun h => absurd rfl h,
          (by intro h; rcases h with h1 | h1 <;> cases h1), (by intro h; cases h),
          ⟨vAcc', by simp [BlockState.setReg]⟩⟩
      | postLoad =>
        dsimp only [postStmts]
        apply StmtsStruct.assign_exact (v := aAt (cur.toNat + 1))
          (by
            simp only [evalOp, BlockState.setReg, haB1, hk641, Option.bind_eq_bind, Option.bind_some,
              Tile.scalar, Tile.bop, NumericDType.add, NumericDType.mul]
            exact congrArg some (by simpa using hAddA 1))
          (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
        apply StmtsStruct.assign_exact (v := bAt (cur.toNat + 1))
          (by
            simp only [evalOp, BlockState.setReg, hbB1, hk641, Option.bind_eq_bind, Option.bind_some,
              Tile.scalar, Tile.bop, NumericDType.add, NumericDType.mul]
            exact congrArg some (by simpa using hAddB 1))
          (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
        exact StmtsStruct.nil ⟨by omega, by simp [BlockState.setReg, hpm1],
          by simp [BlockState.setReg, hpn1], by simp [BlockState.setReg, hoffK1],
          by simp [BlockState.setReg, haB1], by simp [BlockState.setReg, hbB1],
          fun _ => by rw [hToNatSucc]; simp [BlockState.setReg],
          fun _ => by rw [hToNatSucc]; simp [BlockState.setReg],
          (by intro h; rcases h with h | h <;> cases h), (by intro h; cases h),
          ⟨vAcc', by simp [BlockState.setReg]⟩⟩
      | mixed =>
        dsimp only [postStmts]
        apply StmtsStruct.assign_exact (v := bAt (cur.toNat + 1))
          (by
            simp only [evalOp, BlockState.setReg, hbB1, hk641, Option.bind_eq_bind, Option.bind_some,
              Tile.scalar, Tile.bop, NumericDType.add, NumericDType.mul]
            exact congrArg some (by simpa using hAddB 1))
          (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
        exact StmtsStruct.nil ⟨by omega, by simp [BlockState.setReg, hpm1],
          by simp [BlockState.setReg, hpn1], by simp [BlockState.setReg, hoffK1],
          by simp [BlockState.setReg, haB1], by simp [BlockState.setReg, hbB1],
          fun h => absurd rfl h.2,
          fun _ => by rw [hToNatSucc]; simp [BlockState.setReg],
          (by intro h; rcases h with h | h <;> cases h), (by intro h; cases h),
          ⟨vAcc', by simp [BlockState.setReg]⟩⟩
      | two =>
        dsimp only [postStmts]
        have ⟨hAN, hBN⟩ := hN1 (Or.inl rfl)
        apply StmtsStruct.assign_exact (v := aAt (cur.toNat + 1))
          (by simp [evalOp, BlockState.setReg, hAN]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
        apply StmtsStruct.assign_exact (v := bAt (cur.toNat + 1))
          (by simp [evalOp, BlockState.setReg, hBN]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
        apply StmtsStruct.assign_exact (v := aAt (cur.toNat + 2))
          (by
            simp only [evalOp, BlockState.setReg, haB1, hk641, Option.bind_eq_bind, Option.bind_some,
              Tile.scalar, Tile.bop, NumericDType.add, NumericDType.mul]
            exact congrArg some (by simpa using hAddA 2))
          (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
        apply StmtsStruct.assign_exact (v := bAt (cur.toNat + 2))
          (by
            simp only [evalOp, BlockState.setReg, hbB1, hk641, Option.bind_eq_bind, Option.bind_some,
              Tile.scalar, Tile.bop, NumericDType.add, NumericDType.mul]
            exact congrArg some (by simpa using hAddB 2))
          (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
        exact StmtsStruct.nil ⟨by omega, by simp [BlockState.setReg, hpm1],
          by simp [BlockState.setReg, hpn1], by simp [BlockState.setReg, hoffK1],
          by simp [BlockState.setReg, haB1], by simp [BlockState.setReg, hbB1],
          fun _ => by rw [hToNatSucc]; simp [BlockState.setReg],
          fun _ => by rw [hToNatSucc]; simp [BlockState.setReg],
          fun _ => ⟨by rw [hToNatSucc]; simp [BlockState.setReg], by rw [hToNatSucc]; simp [BlockState.setReg]⟩,
          (by intro h; cases h),
          ⟨vAcc', by simp [BlockState.setReg]⟩⟩
      | three =>
        dsimp only [postStmts]
        have ⟨hAN, hBN⟩ := hN1 (Or.inr rfl)
        have ⟨hAN2, hBN2⟩ := hN21 rfl
        apply StmtsStruct.assign_exact (v := aAt (cur.toNat + 1))
          (by simp [evalOp, BlockState.setReg, hAN]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
        apply StmtsStruct.assign_exact (v := bAt (cur.toNat + 1))
          (by simp [evalOp, BlockState.setReg, hBN]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
        apply StmtsStruct.assign_exact (v := aAt (cur.toNat + 2))
          (by simp [evalOp, BlockState.setReg, hAN2]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
        apply StmtsStruct.assign_exact (v := bAt (cur.toNat + 2))
          (by simp [evalOp, BlockState.setReg, hBN2]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
        apply StmtsStruct.assign_exact (v := aAt (cur.toNat + 3))
          (by
            simp only [evalOp, BlockState.setReg, haB1, hk641, Option.bind_eq_bind, Option.bind_some,
              Tile.scalar, Tile.bop, NumericDType.add, NumericDType.mul]
            exact congrArg some (by simpa using hAddA 3))
          (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
        apply StmtsStruct.assign_exact (v := bAt (cur.toNat + 3))
          (by
            simp only [evalOp, BlockState.setReg, hbB1, hk641, Option.bind_eq_bind, Option.bind_some,
              Tile.scalar, Tile.bop, NumericDType.add, NumericDType.mul]
            exact congrArg some (by simpa using hAddB 3))
          (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
        exact StmtsStruct.nil ⟨by omega, by simp [BlockState.setReg, hpm1],
          by simp [BlockState.setReg, hpn1], by simp [BlockState.setReg, hoffK1],
          by simp [BlockState.setReg, haB1], by simp [BlockState.setReg, hbB1],
          fun _ => by rw [hToNatSucc]; simp [BlockState.setReg],
          fun _ => by rw [hToNatSucc]; simp [BlockState.setReg],
          fun _ => ⟨by rw [hToNatSucc]; simp [BlockState.setReg], by rw [hToNatSucc]; simp [BlockState.setReg]⟩,
          fun _ => ⟨by rw [hToNatSucc]; simp [BlockState.setReg], by rw [hToNatSucc]; simp [BlockState.setReg]⟩,
          ⟨vAcc', by simp [BlockState.setReg]⟩⟩
    -- Dispatch preStmts by schedule
    cases sch with
    | preLoad =>
      dsimp only [preStmts]
      simp only [List.cons_append, List.nil_append]
      apply StmtsStruct.assign_exact (v := aAt cur.toNat)
        (by
          simp only [evalOp, BlockState.setReg, haBaseU, Option.bind_eq_bind, Option.bind_some,
            Tile.scalar, Tile.bop, NumericDType.mul]
          exact congrArg some (by simpa using hAddA 0))
        (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      apply StmtsStruct.assign_exact (v := bAt cur.toNat)
        (by
          simp only [evalOp, BlockState.setReg, hbBaseU, Option.bind_eq_bind, Option.bind_some,
            Tile.scalar, Tile.bop, NumericDType.mul]
          exact congrArg some (by simpa using hAddB 0))
        (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      exact hCorePost _ (by simp [BlockState.setReg, hpmU]) (by simp [BlockState.setReg, hpnU])
        (by simp [BlockState.setReg]) (by simp [BlockState.setReg, hoffKU])
        (by simp [BlockState.setReg, haBaseU]) (by simp [BlockState.setReg, hbBaseU])
        (by simp [BlockState.setReg]) (by simp [BlockState.setReg])
        (by intro h; rcases h with h | h <;> cases h) (by intro h; cases h)
        (by simp [BlockState.setReg, hAccU])
    | mixed =>
      dsimp only [preStmts]
      rw [List.cons_append, List.nil_append]
      apply StmtsStruct.assign_exact (v := aAt cur.toNat)
        (by
          simp only [evalOp, BlockState.setReg, haBaseU, Option.bind_eq_bind, Option.bind_some,
            Tile.scalar, Tile.bop, NumericDType.mul]
          exact congrArg some (by simpa using hAddA 0))
        (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      exact hCorePost _ (by simp [BlockState.setReg, hpmU]) (by simp [BlockState.setReg, hpnU])
        (by simp [BlockState.setReg]) (by simp [BlockState.setReg, hoffKU])
        (by simp [BlockState.setReg, haBaseU]) (by simp [BlockState.setReg, hbBaseU])
        (by simp [BlockState.setReg]) (by simp [BlockState.setReg, hbPtrsU (by decide)])
        (by intro h; rcases h with h | h <;> cases h) (by intro h; cases h)
        (by simp [BlockState.setReg, hAccU])
    | postLoad =>
      dsimp only [preStmts]; rw [List.nil_append]
      exact hCorePost _ (by simp [BlockState.setReg, hpmU]) (by simp [BlockState.setReg, hpnU])
        (by simp [BlockState.setReg]) (by simp [BlockState.setReg, hoffKU])
        (by simp [BlockState.setReg, haBaseU]) (by simp [BlockState.setReg, hbBaseU])
        (by simp [BlockState.setReg, haPtrsU ⟨by decide, by decide⟩])
        (by simp [BlockState.setReg, hbPtrsU (by decide)])
        (fun h => by rcases h with h | h <;> cases h) (fun h => by cases h)
        (by simp [BlockState.setReg, hAccU])
    | two =>
      dsimp only [preStmts]; rw [List.nil_append]
      exact hCorePost _ (by simp [BlockState.setReg, hpmU]) (by simp [BlockState.setReg, hpnU])
        (by simp [BlockState.setReg]) (by simp [BlockState.setReg, hoffKU])
        (by simp [BlockState.setReg, haBaseU]) (by simp [BlockState.setReg, hbBaseU])
        (by simp [BlockState.setReg, haPtrsU ⟨by decide, by decide⟩])
        (by simp [BlockState.setReg, hbPtrsU (by decide)])
        (fun _ => ⟨by simp [BlockState.setReg, (hNextU (Or.inl rfl)).1],
                   by simp [BlockState.setReg, (hNextU (Or.inl rfl)).2]⟩)
        (fun h => by cases h)
        (by simp [BlockState.setReg, hAccU])
    | three =>
      dsimp only [preStmts]; rw [List.nil_append]
      exact hCorePost _ (by simp [BlockState.setReg, hpmU]) (by simp [BlockState.setReg, hpnU])
        (by simp [BlockState.setReg]) (by simp [BlockState.setReg, hoffKU])
        (by simp [BlockState.setReg, haBaseU]) (by simp [BlockState.setReg, hbBaseU])
        (by simp [BlockState.setReg, haPtrsU ⟨by decide, by decide⟩])
        (by simp [BlockState.setReg, hbPtrsU (by decide)])
        (fun _ => ⟨by simp [BlockState.setReg, (hNextU (Or.inr rfl)).1],
                   by simp [BlockState.setReg, (hNextU (Or.inr rfl)).2]⟩)
        (fun _ => ⟨by simp [BlockState.setReg, (hNext2U rfl).1],
                   by simp [BlockState.setReg, (hNext2U rfl).2]⟩)
        (by simp [BlockState.setReg, hAccU])
  · -- Post-loop epilogue: c, offs_cm, offs_cn, c_ptrs, c_mask, store
    intro _ u _ ⟨_, hpmU, hpnU, _, _, _, _, _, _, _, ⟨vAcc, hAccU⟩⟩ _ _ _
    apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, hAccU]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    intro vC
    let cmTile : Tile .int [BM] := ⟨fun i => ((pid_m * BM + i.1.val : Nat) : Int)⟩
    apply StmtsStruct.assign_exact (v := cmTile)
      (by
        simp only [evalOp, BlockState.setReg, hpmU, Option.bind_eq_bind, Option.bind_some,
          Tile.scalar, Tile.vec, Tile.bop, NumericDType.add, NumericDType.mul, cmTile]
        apply congrArg some; apply Tile.ext; intro ⟨mi, _⟩; push_cast; rfl)
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    let cnTile : Tile .int [BN] := ⟨fun i => ((pid_n * BN + i.1.val : Nat) : Int)⟩
    apply StmtsStruct.assign_exact (v := cnTile)
      (by
        simp only [evalOp, BlockState.setReg, hpnU, Option.bind_eq_bind, Option.bind_some,
          Tile.scalar, Tile.vec, Tile.bop, NumericDType.add, NumericDType.mul, cnTile]
        apply congrArg some; apply Tile.ext; intro ⟨ni, _⟩; push_cast; rfl)
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    let cPtrsTile : Tile .ptr [BM, BN] :=
      ⟨fun i => (c_ptr, scm * (pid_m * BM + i.1.val) + scn * (pid_n * BN + i.2.1.val))⟩
    apply StmtsStruct.assign_exact (v := cPtrsTile)
      (by
        simp only [evalOp, eval_ed1D_0_ofNat, eval_ed1D_1_ofNat, eval_ed1D_0_mk, eval_ed1D_1_mk, BlockState.setReg,
          Option.bind_eq_bind, Option.bind_some, Tile.scalar, Tile.bop, Tile.expandDim, Tile.ptrAdd,
          NumericDType.add, NumericDType.mul, dropInsertedIndex_1D_0_ofNat, dropInsertedIndex_1D_1_ofNat,
          Broadcast.leftIndex, Broadcast.rightIndex, castTile_self, cmTile, cnTile, cPtrsTile]
        apply congrArg some; apply Tile.ext; intro ⟨mi, ni, _⟩
        dsimp only; refine Prod.ext rfl ?_
        simp only [Nat.zero_add, Int.ofNat_eq_natCast]
        rw [← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_add, Int.toNat_natCast])
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    let cMaskTile : Tile .bool [BM, BN] :=
      ⟨fun i => decide (pid_m * BM + i.1.val < M) && decide (pid_n * BN + i.2.1.val < N)⟩
    apply StmtsStruct.assign_exact (v := cMaskTile)
      (by
        simp only [evalOp, eval_ed1D_0_ofNat, eval_ed1D_1_ofNat, eval_ed1D_0_mk, eval_ed1D_1_mk, BlockState.setReg,
          Option.bind_eq_bind, Option.bind_some, Tile.scalar, Tile.bop, Tile.cop, Tile.expandDim,
          ComparableDType.lt, dropInsertedIndex_1D_0_ofNat, dropInsertedIndex_1D_1_ofNat,
          Broadcast.leftIndex, Broadcast.rightIndex, castTile_self, cmTile, cnTile, cMaskTile]
        apply congrArg some; apply Tile.ext; intro ⟨mi, ni, _⟩
        dsimp only; congr 1 <;> exact decide_eq_decide.mpr (by
          simp only [Int.ofNat_eq_natCast, ← Int.natCast_mul, ← Int.natCast_add]; exact Int.ofNat_lt))
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    apply StmtsStruct.store_ptr_mask
      ⟨_, by simp [evalOp, BlockState.setReg]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      (masks := cMaskTile) (by simp [evalOp, BlockState.setReg]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      (ptrs := cPtrsTile) (by simp [evalOp, BlockState.setReg]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    · intro ⟨mi, ni, _⟩ hact
      simp only [cMaskTile, Bool.and_eq_true] at hact
      exact ⟨rfl, mi, ni, of_decide_eq_true hact.1, of_decide_eq_true hact.2, rfl⟩
    · intro s' _ _ _ _ _
      apply StmtsStruct.nil_hit
      · intro a ⟨⟨hr, mi, ni, hm, hn, ho⟩, hNotHit⟩
        apply hNotHit
        refine ⟨(mi, ni, PUnit.unit), ?_, ?_⟩
        · simp [cMaskTile, hm, hn]
          exact ⟨hm, hn⟩
        · exact Prod.ext hr.symm ho.symm
      · trivial

/-- Per-kernel in-bounds write theorem for `iv_dependent_matmul`:
    every written cell lies inside the wrapper-allocated `(M, N)` output tensor extent
    `M * scm` (for contiguous row-major host output `scm = N, scn = 1`, `M * scm = M * N`,
    matching `iv_dependent_matmul.py:140-147`). -/
theorem ivDependentMatmul_foot_inBounds
    (c_ptr : RegionName) (M N scm scn BM BN G : Nat)
    (hscn : 0 < scn) (hscm : N * scn ≤ scm)
    (idx : GridIndex ⟨[G]⟩) (a : RegionName × Nat)
    (h : ivDependentMatmulWrites c_ptr M N scm scn BM BN G idx a) :
    a.1 = c_ptr ∧ a.2 < M * scm := by
  rcases h with ⟨hr, mi, ni, hm, hn, ho⟩
  refine ⟨hr, ?_⟩
  rw [ho]
  have hcol : scn * ((idx.toPids 0 % ((N + BN - 1) / BN)) * BN + ni.val) < scm := by
    have h1 : scn * ((idx.toPids 0 % ((N + BN - 1) / BN)) * BN + ni.val) < scn * N :=
      Nat.mul_lt_mul_of_pos_left hn hscn
    rw [Nat.mul_comm scn N] at h1
    exact lt_of_lt_of_le h1 hscm
  have hlt := row_col_lt_mul hm hcol
  simpa [Nat.mul_comm scm] using hlt

/-- Structural opaque-FP whole-grid theorem for `iv_dependent_matmul`
    (`IvDependentMatmulDotShape.Kernel.originalKernel`), covering all 5 pointer schedules
    (`pre_load`, `post_load`, `post_pre_mixed`, `post_load_two_iters`, `post_load_three_iters`).
    Host launcher (`iv_dependent_matmul.py:131-148`) returns early when `M == 0 or N == 0`,
    uses positive power-of-two blocks, launches `(cdiv(M, BM) * cdiv(N, BN),)`, and passes
    row-major contiguous strides `stride_cm = N`, `stride_cn = 1` (which satisfy `0 < stride_cn`
    and `N * stride_cn ≤ stride_cm`). -/
theorem ivDependentMatmul_structural
    (dtype : FloatDType) (a_ptr b_ptr c_ptr : RegionName)
    (M N K sam sak sbk sbn scm scn BM BN BK G : Nat)
    (sch : VeriTile.Bench.TritonBenchG.IvDependentMatmul.Kernels.Schedule)
    (hM : 0 < M) (hN : 0 < N) (hBM : 0 < BM) (hBN : 0 < BN) (hBK : 0 < BK)
    (hscn : 0 < scn) (hscm : N * scn ≤ scm)
    (s : BlockState) :
    GridStructural
      (VeriTile.Bench.Repairs.IvDependentMatmulDotShape.Kernel.originalKernel dtype a_ptr b_ptr c_ptr
        M N K sam sak sbk sbn scm scn BM BN BK sch.name)
      ⟨[G]⟩ s
      (ivDependentMatmulWrites c_ptr M N scm scn BM BN G)
      (ivDependentMatmulReadDom a_ptr b_ptr M N K sam sak sbk sbn BM BN BK G) ∧
    (∀ idx a, ivDependentMatmulWrites c_ptr M N scm scn BM BN G idx a →
      a.1 = c_ptr ∧ a.2 < M * scm) := by
  refine ⟨?_, ivDependentMatmul_foot_inBounds c_ptr M N scm scn BM BN G hscn hscm⟩
  have halg := ivDependentMatmul_toAlgorithm_ok dtype a_ptr b_ptr c_ptr
    M N K sam sak sbk sbn scm scn BM BN BK sch
  have hNumNPos : 0 < (N + BN - 1) / BN := cdiv_pos hN hBN
  apply mkGridStructural _ ⟨[G]⟩ s halg
  · intro st idx _ _
    set R := ivDependentMatmulReadDom a_ptr b_ptr M N K sam sak sbk sbn BM BN BK G idx
    set W := ivDependentMatmulWrites c_ptr M N scm scn BM BN G idx
    set s0 := st.withGridIndex idx
    set num_pid_n := (N + BN - 1) / BN
    set pid_m := idx.toPids 0 / num_pid_n
    set pid_n := idx.toPids 0 % num_pid_n
    have hNumNEq : ((N : Int) + ((BN : Int) - 1)).tdiv (BN : Int) = (num_pid_n : Int) := by
      have h1 : (N : Int) + ((BN : Int) - 1) = ((N + BN - 1 : Nat) : Int) := by omega
      rw [h1]; rfl
    have hpid0 : s0.pids 0 = idx.toPids 0 := rfl
    -- Step the shared preamble (M .. b_ptrs) and optional lookahead init, then delegate to ivDependentMatmul_after_ptrs
    let aBase : Tile .ptr [BM, BK] :=
      ⟨fun i => (a_ptr, ((pid_m * BM + i.1.val) % M) * sam + i.2.1.val * sak)⟩
    let bBase : Tile .ptr [BK, BN] :=
      ⟨fun i => (b_ptr, i.1.val * sbk + ((pid_n * BN + i.2.1.val) % N) * sbn)⟩
    let aAt : Nat → Tile .ptr [BM, BK] := fun k =>
      ⟨fun i => (a_ptr, ((pid_m * BM + i.1.val) % M) * sam + (i.2.1.val + k * BK) * sak)⟩
    let bAt : Nat → Tile .ptr [BK, BN] := fun k =>
      ⟨fun i => (b_ptr, (i.1.val + k * BK) * sbk + ((pid_n * BN + i.2.1.val) % N) * sbn)⟩
    let offsK : Tile .int [BK] := ⟨fun i => (i.1.val : Int)⟩
    have hPreamble : ∀ (tail : List Stmt),
        (∀ u,
          u.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) →
          u.regs .int [] "pid_n" = some (Tile.scalar (pid_n : Int)) →
          u.regs .int [BK] "offs_k" = some offsK →
          u.regs .ptr [BM, BK] "a_ptr" = some aBase →
          u.regs .ptr [BK, BN] "b_ptr" = some bBase →
          u.regs .ptr [BM, BK] "a_ptrs" = some (aAt 0) →
          u.regs .ptr [BK, BN] "b_ptrs" = some (bAt 0) →
          StmtsStruct R W W tail u (fun _ => True)) →
        StmtsStruct R W W
          ([Stmt.assign .int [] "M" (Op.constNat M).castNatToInt,
            Stmt.assign .int [] "N" (Op.constNat N).castNatToInt,
            Stmt.assign .int [] "K" (Op.constNat K).castNatToInt,
            Stmt.assign .int [] "stride_am" (Op.constNat sam).castNatToInt,
            Stmt.assign .int [] "stride_ak" (Op.constNat sak).castNatToInt,
            Stmt.assign .int [] "stride_bk" (Op.constNat sbk).castNatToInt,
            Stmt.assign .int [] "stride_bn" (Op.constNat sbn).castNatToInt,
            Stmt.assign .int [] "stride_cm" (Op.constNat scm).castNatToInt,
            Stmt.assign .int [] "stride_cn" (Op.constNat scn).castNatToInt,
            Stmt.assign .int [] "pid" (Op.programId 0).castNatToInt,
            Stmt.assign .int [] "num_pid_n"
              (Op.tritonDiv IntegralDType.int Broadcast.nil
                (Op.add NumericDType.int Broadcast.nil (Op.constNat N).castNatToInt
                  (Op.sub NumericDType.int Broadcast.nil (Op.constNat BN).castNatToInt (Op.constInt 1)))
                (Op.constNat BN).castNatToInt),
            Stmt.assign .int [] "pid_m"
              (Op.tritonDiv IntegralDType.int Broadcast.nil (Op.ref .int [] "pid")
                ((Op.ne ComparableDType.int Broadcast.nil (Op.ref .int [] "num_pid_n") (Op.constInt 0)).intRequire
                  (Op.ref .int [] "num_pid_n"))),
            Stmt.assign .int [] "pid_n"
              (Op.tritonMod IntegralDType.int Broadcast.nil (Op.ref .int [] "pid")
                ((Op.ne ComparableDType.int Broadcast.nil (Op.ref .int [] "num_pid_n") (Op.constInt 0)).intRequire
                  (Op.ref .int [] "num_pid_n"))),
            Stmt.assign .int [BM] "offs_am"
              (Op.tritonMod IntegralDType.int Broadcast.scalarR
                (Op.add NumericDType.int Broadcast.scalarL
                  (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "pid_m") (Op.constNat BM).castNatToInt)
                  (Op.arange BM).castNatToInt)
                ((Op.ne ComparableDType.int Broadcast.nil (Op.constNat M).castNatToInt (Op.constInt 0)).intRequire
                  (Op.constNat M).castNatToInt)),
            Stmt.assign .int [BN] "offs_bn"
              (Op.tritonMod IntegralDType.int Broadcast.scalarR
                (Op.add NumericDType.int Broadcast.scalarL
                  (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "pid_n") (Op.constNat BN).castNatToInt)
                  (Op.arange BN).castNatToInt)
                ((Op.ne ComparableDType.int Broadcast.nil (Op.constNat N).castNatToInt (Op.constInt 0)).intRequire
                  (Op.constNat N).castNatToInt)),
            Stmt.assign .int [BK] "offs_k" (Op.arange BK).castNatToInt,
            Stmt.assign .ptr [BM, BK] "a_ptr"
              (Op.ptrAdd Broadcast.scalarL (Op.ptrBase a_ptr)
                (Op.add NumericDType.int Broadcast.nil.consL.consR
                  (Op.mul NumericDType.int Broadcast.scalarR (Op.expandDim 1 (Op.ref .int [BM] "offs_am")) (Op.constNat sam).castNatToInt)
                  (Op.mul NumericDType.int Broadcast.scalarR (Op.expandDim 0 (Op.ref .int [BK] "offs_k")) (Op.constNat sak).castNatToInt)).castIntToNat),
            Stmt.assign .ptr [BK, BN] "b_ptr"
              (Op.ptrAdd Broadcast.scalarL (Op.ptrBase b_ptr)
                (Op.add NumericDType.int Broadcast.nil.consL.consR
                  (Op.mul NumericDType.int Broadcast.scalarR (Op.expandDim 1 (Op.ref .int [BK] "offs_k")) (Op.constNat sbk).castNatToInt)
                  (Op.mul NumericDType.int Broadcast.scalarR (Op.expandDim 0 (Op.ref .int [BN] "offs_bn")) (Op.constNat sbn).castNatToInt)).castIntToNat),
            Stmt.assign .ptr [BM, BK] "a_ptrs" (Op.ref .ptr [BM, BK] "a_ptr"),
            Stmt.assign .ptr [BK, BN] "b_ptrs" (Op.ref .ptr [BK, BN] "b_ptr")] ++ tail)
          s0 (fun _ => True) := by
      intro tail htail
      simp only [List.cons_append, List.nil_append]
      -- M .. stride_cn (9 opaque assignments)
      apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt])); intro _
      apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt])); intro _
      apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt])); intro _
      apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt])); intro _
      apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt])); intro _
      apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt])); intro _
      apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt])); intro _
      apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt])); intro _
      apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt])); intro _
      -- pid
      apply StmtsStruct.assign_exact (v := Tile.scalar (idx.toPids 0 : Int))
        (by simp [evalOp, BlockState.setReg, Tile.scalar, hpid0])
        (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      -- num_pid_n
      apply StmtsStruct.assign_exact (v := Tile.scalar (num_pid_n : Int))
        (by
          rw [evalOp_tritonDiv_int_scalar (x := (N : Int) + ((BN : Int) - 1)) (y := (BN : Int))
            (by simp [evalOp, Tile.scalar, Tile.bop, NumericDType.add, NumericDType.sub])
            (by simp [evalOp, Tile.scalar])]
          exact congrArg (fun z => some (Tile.scalar z)) hNumNEq)
        (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      have hNumNNe : num_pid_n ≠ 0 := by omega
      -- pid_m
      apply StmtsStruct.assign_exact (v := Tile.scalar (pid_m : Int))
        (by
          rw [evalOp_tritonDiv_int_scalar (x := (idx.toPids 0 : Int)) (y := (num_pid_n : Int))
            (by simp [evalOp, BlockState.setReg, Tile.scalar])
            (by simp [evalOp, BlockState.setReg, Tile.scalar, Tile.cop, ComparableDType.ne,
                  TileShape.allIndices, hNumNNe])]
          rfl)
        (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      -- pid_n
      apply StmtsStruct.assign_exact (v := Tile.scalar (pid_n : Int))
        (by
          rw [evalOp_tritonMod_int_scalar (x := (idx.toPids 0 : Int)) (y := (num_pid_n : Int))
            (by simp [evalOp, BlockState.setReg, Tile.scalar])
            (by simp [evalOp, BlockState.setReg, Tile.scalar, Tile.cop, ComparableDType.ne,
                  TileShape.allIndices, hNumNNe])]
          rfl)
        (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      -- offs_am
      have hMNe : M ≠ 0 := by omega
      let amTile : Tile .int [BM] := ⟨fun i => (((pid_m * BM + i.1.val) % M : Nat) : Int)⟩
      apply StmtsStruct.assign_exact (v := amTile)
        (by
          rw [evalOp_tritonMod_int_vec
            (x := ⟨fun i => ((pid_m * BM + i.1.val : Nat) : Int)⟩) (y := (M : Int))
            (by
              simp only [evalOp, BlockState.setReg, Option.bind_eq_bind, Option.bind_some,
                Tile.scalar, Tile.vec, Tile.bop, NumericDType.add, NumericDType.mul]
              apply congrArg some; apply Tile.ext; intro ⟨mi, _⟩; push_cast; rfl)
            (by simp [evalOp, BlockState.setReg, Tile.scalar, Tile.cop, ComparableDType.ne,
                  TileShape.allIndices, hMNe])]
          rfl)
        (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      -- offs_bn
      have hNNe : N ≠ 0 := by omega
      let bnTile : Tile .int [BN] := ⟨fun i => (((pid_n * BN + i.1.val) % N : Nat) : Int)⟩
      apply StmtsStruct.assign_exact (v := bnTile)
        (by
          rw [evalOp_tritonMod_int_vec
            (x := ⟨fun i => ((pid_n * BN + i.1.val : Nat) : Int)⟩) (y := (N : Int))
            (by
              simp only [evalOp, BlockState.setReg, Option.bind_eq_bind, Option.bind_some,
                Tile.scalar, Tile.vec, Tile.bop, NumericDType.add, NumericDType.mul]
              apply congrArg some; apply Tile.ext; intro ⟨ni, _⟩; push_cast; rfl)
            (by simp [evalOp, BlockState.setReg, Tile.scalar, Tile.cop, ComparableDType.ne,
                  TileShape.allIndices, hNNe])]
          rfl)
        (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      -- offs_k
      apply StmtsStruct.assign_exact (v := offsK)
        (by simp [evalOp, Tile.vec, offsK]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      -- a_ptr
      apply StmtsStruct.assign_exact (v := aBase)
        (by
          simp only [evalOp, eval_ed1D_0_ofNat, eval_ed1D_1_ofNat, eval_ed1D_0_mk, eval_ed1D_1_mk, BlockState.setReg,
            Option.bind_eq_bind, Option.bind_some, Tile.scalar, Tile.bop, Tile.expandDim, Tile.ptrAdd,
            NumericDType.add, NumericDType.mul, dropInsertedIndex_1D_0_ofNat, dropInsertedIndex_1D_1_ofNat,
            Broadcast.leftIndex, Broadcast.rightIndex, castTile_self, amTile, offsK, aBase]
          apply congrArg some; apply Tile.ext; intro ⟨mi, ki, _⟩
          dsimp only; refine Prod.ext rfl ?_
          simp only [Nat.zero_add, Int.ofNat_eq_natCast]
          rw [← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_add, Int.toNat_natCast])
        (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      -- b_ptr
      apply StmtsStruct.assign_exact (v := bBase)
        (by
          simp only [evalOp, eval_ed1D_0_ofNat, eval_ed1D_1_ofNat, eval_ed1D_0_mk, eval_ed1D_1_mk, BlockState.setReg,
            Option.bind_eq_bind, Option.bind_some, Tile.scalar, Tile.bop, Tile.expandDim, Tile.ptrAdd,
            NumericDType.add, NumericDType.mul, dropInsertedIndex_1D_0_ofNat, dropInsertedIndex_1D_1_ofNat,
            Broadcast.leftIndex, Broadcast.rightIndex, castTile_self, bnTile, offsK, bBase]
          apply congrArg some; apply Tile.ext; intro ⟨ki, ni, _⟩
          dsimp only; refine Prod.ext rfl ?_
          simp only [Nat.zero_add, Int.ofNat_eq_natCast]
          rw [← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_add, Int.toNat_natCast])
        (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      -- a_ptrs, b_ptrs
      have ha0 : aBase = aAt 0 := by
        apply Tile.ext; intro ⟨mi, ki, _⟩; simp [aBase, aAt]
      have hb0 : bBase = bAt 0 := by
        apply Tile.ext; intro ⟨ki, ni, _⟩; simp [bBase, bAt]
      apply StmtsStruct.assign_exact (v := aAt 0)
        (by rw [← ha0]; simp [evalOp, BlockState.setReg]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      apply StmtsStruct.assign_exact (v := bAt 0)
        (by rw [← hb0]; simp [evalOp, BlockState.setReg]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      exact htail _ (by simp [BlockState.setReg]) (by simp [BlockState.setReg])
        (by simp [BlockState.setReg]) (by simp [BlockState.setReg])
        (by simp [BlockState.setReg]) (by simp [BlockState.setReg]) (by simp [BlockState.setReg])
    -- Dispatch each of the 5 schedules
    cases sch with
    | preLoad =>
      simp only [VeriTile.Bench.TritonBenchG.IvDependentMatmul.Kernels.Schedule.name,
        VeriTile.Bench.Repairs.IvDependentMatmulDotShape.Kernel.originalKernel,
        ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
        ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
        ComputeDType.eraseDType, Except.bind, bind, beq_iff_eq, String.reduceEq, ↓reduceIte]
      apply hPreamble
      intro u hpmU hpnU hoffKU haBU hbBU haPU hbPU
      exact ivDependentMatmul_after_ptrs dtype a_ptr b_ptr c_ptr M N K sam sak sbk sbn scm scn
        BM BN BK G hM hN hBM hBN hBK idx .preLoad u hpmU hpnU hoffKU haBU hbBU haPU hbPU
        (fun h => by rcases h with h | h <;> cases h) (fun h => by cases h)
    | postLoad =>
      simp only [VeriTile.Bench.TritonBenchG.IvDependentMatmul.Kernels.Schedule.name,
        VeriTile.Bench.Repairs.IvDependentMatmulDotShape.Kernel.originalKernel,
        ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
        ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
        ComputeDType.eraseDType, Except.bind, bind, beq_iff_eq, String.reduceEq, ↓reduceIte]
      apply hPreamble
      intro u hpmU hpnU hoffKU haBU hbBU haPU hbPU
      exact ivDependentMatmul_after_ptrs dtype a_ptr b_ptr c_ptr M N K sam sak sbk sbn scm scn
        BM BN BK G hM hN hBM hBN hBK idx .postLoad u hpmU hpnU hoffKU haBU hbBU haPU hbPU
        (fun h => by rcases h with h | h <;> cases h) (fun h => by cases h)
    | mixed =>
      simp only [VeriTile.Bench.TritonBenchG.IvDependentMatmul.Kernels.Schedule.name,
        VeriTile.Bench.Repairs.IvDependentMatmulDotShape.Kernel.originalKernel,
        ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
        ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
        ComputeDType.eraseDType, Except.bind, bind, beq_iff_eq, String.reduceEq, ↓reduceIte]
      apply hPreamble
      intro u hpmU hpnU hoffKU haBU hbBU haPU hbPU
      exact ivDependentMatmul_after_ptrs dtype a_ptr b_ptr c_ptr M N K sam sak sbk sbn scm scn
        BM BN BK G hM hN hBM hBN hBK idx .mixed u hpmU hpnU hoffKU haBU hbBU haPU hbPU
        (fun h => by rcases h with h | h <;> cases h) (fun h => by cases h)
    | two =>
      simp only [VeriTile.Bench.TritonBenchG.IvDependentMatmul.Kernels.Schedule.name,
        VeriTile.Bench.Repairs.IvDependentMatmulDotShape.Kernel.originalKernel,
        ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
        ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
        ComputeDType.eraseDType, Except.bind, bind, beq_iff_eq, String.reduceEq, ↓reduceIte]
      apply hPreamble
      intro u hpmU hpnU hoffKU haBU hbBU haPU hbPU
      have heA1 : evalOp (Op.ptrAdd Broadcast.scalarR (Op.ref .ptr [BM, BK] "a_ptr")
          (Op.mul NumericDType.nat Broadcast.nil (Op.constNat BK) (Op.constNat sak))) u = some (aAt 1) := by
        simp only [evalOp, haBU, Option.bind_eq_bind, Option.bind_some, Tile.ptrAdd, Tile.scalar,
          Tile.bop, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, aBase, aAt]
        apply congrArg some; apply Tile.ext; intro ⟨mi, ki, _⟩; dsimp only; exact Prod.ext rfl (by ring)
      apply StmtsStruct.assign_exact heA1 (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      apply StmtsStruct.assign_exact (v := bAt 1)
        (by
          simp only [evalOp, BlockState.setReg, hbBU, Option.bind_eq_bind, Option.bind_some,
            Tile.ptrAdd, Tile.scalar, Tile.bop, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex,
            bBase, bAt]
          apply congrArg some; apply Tile.ext; intro ⟨ki, ni, _⟩; dsimp only; exact Prod.ext rfl (by ring))
        (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      exact ivDependentMatmul_after_ptrs dtype a_ptr b_ptr c_ptr M N K sam sak sbk sbn scm scn
        BM BN BK G hM hN hBM hBN hBK idx .two _
        (by simp only [BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq, hpmU]; rfl)
        (by simp only [BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq, hpnU]; rfl)
        (by simp only [BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq, hoffKU]; rfl)
        (by simp only [BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq, haBU]; rfl)
        (by simp only [BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq, hbBU]; rfl)
        (by simp only [BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq, haPU]; rfl)
        (by simp only [BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq, hbPU]; rfl)
        (fun _ => ⟨by simp only [BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]; rfl,
          by simp only [BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]; rfl⟩)
        (fun h => by cases h)
    | three =>
      simp only [VeriTile.Bench.TritonBenchG.IvDependentMatmul.Kernels.Schedule.name,
        VeriTile.Bench.Repairs.IvDependentMatmulDotShape.Kernel.originalKernel,
        ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
        ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
        ComputeDType.eraseDType, Except.bind, bind, beq_iff_eq, String.reduceEq, ↓reduceIte]
      apply hPreamble
      intro u hpmU hpnU hoffKU haBU hbBU haPU hbPU
      have heA1 : evalOp (Op.ptrAdd Broadcast.scalarR (Op.ref .ptr [BM, BK] "a_ptr")
          (Op.mul NumericDType.nat Broadcast.nil (Op.constNat BK) (Op.constNat sak))) u = some (aAt 1) := by
        simp only [evalOp, haBU, Option.bind_eq_bind, Option.bind_some, Tile.ptrAdd, Tile.scalar,
          Tile.bop, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, aBase, aAt]
        apply congrArg some; apply Tile.ext; intro ⟨mi, ki, _⟩
        dsimp only; exact Prod.ext rfl (by ring)
      apply StmtsStruct.assign_exact heA1 (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      apply StmtsStruct.assign_exact (v := bAt 1)
        (by
          simp only [evalOp, BlockState.setReg, hbBU, Option.bind_eq_bind, Option.bind_some,
            Tile.ptrAdd, Tile.scalar, Tile.bop, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex,
            bBase, bAt]
          apply congrArg some; apply Tile.ext; intro ⟨ki, ni, _⟩
          dsimp only; exact Prod.ext rfl (by ring))
        (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      apply StmtsStruct.assign_exact (v := aAt 2)
        (by
          simp only [evalOp, BlockState.setReg, haBU, Option.bind_eq_bind, Option.bind_some,
            Tile.ptrAdd, Tile.scalar, Tile.bop, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex,
            aBase, aAt]
          apply congrArg some; apply Tile.ext; intro ⟨mi, ki, _⟩
          dsimp only; exact Prod.ext rfl (by ring))
        (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      apply StmtsStruct.assign_exact (v := bAt 2)
        (by
          simp only [evalOp, BlockState.setReg, hbBU, Option.bind_eq_bind, Option.bind_some,
            Tile.ptrAdd, Tile.scalar, Tile.bop, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex,
            bBase, bAt]
          apply congrArg some; apply Tile.ext; intro ⟨ki, ni, _⟩
          dsimp only; exact Prod.ext rfl (by ring))
        (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      exact ivDependentMatmul_after_ptrs dtype a_ptr b_ptr c_ptr M N K sam sak sbk sbn scm scn
        BM BN BK G hM hN hBM hBN hBK idx .three _
        (by simp only [BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq, hpmU]; rfl)
        (by simp only [BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq, hpnU]; rfl)
        (by simp only [BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq, hoffKU]; rfl)
        (by simp only [BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq, haBU]; rfl)
        (by simp only [BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq, hbBU]; rfl)
        (by simp only [BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq, haPU]; rfl)
        (by simp only [BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq, hbPU]; rfl)
        (fun _ => ⟨by simp only [BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]; rfl,
          by simp only [BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]; rfl⟩)
        (fun _ => ⟨by simp only [BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]; rfl,
          by simp only [BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]; rfl⟩)
  · intro i j hne a ⟨_, mi1, ni1, hm1, hn1, ho1⟩ ⟨_, mi2, ni2, hm2, hn2, ho2⟩
    set num_pid_n := (N + BN - 1) / BN
    have hEq : scm * (i.toPids 0 / num_pid_n * BM + mi1.val) + scn * (i.toPids 0 % num_pid_n * BN + ni1.val) =
        scm * (j.toPids 0 / num_pid_n * BM + mi2.val) + scn * (j.toPids 0 % num_pid_n * BN + ni2.val) :=
      ho1.symm.trans ho2
    have hc1 : scn * (i.toPids 0 % num_pid_n * BN + ni1.val) < scm := by
      have : scn * (i.toPids 0 % num_pid_n * BN + ni1.val) < scn * N := Nat.mul_lt_mul_of_pos_left hn1 hscn
      rw [Nat.mul_comm scn N] at this; exact lt_of_lt_of_le this hscm
    have hc2 : scn * (j.toPids 0 % num_pid_n * BN + ni2.val) < scm := by
      have : scn * (j.toPids 0 % num_pid_n * BN + ni2.val) < scn * N := Nat.mul_lt_mul_of_pos_left hn2 hscn
      rw [Nat.mul_comm scn N] at this; exact lt_of_lt_of_le this hscm
    have hEq' : (i.toPids 0 / num_pid_n * BM + mi1.val) * scm + scn * (i.toPids 0 % num_pid_n * BN + ni1.val) =
        (j.toPids 0 / num_pid_n * BM + mi2.val) * scm + scn * (j.toPids 0 % num_pid_n * BN + ni2.val) := by
      simpa [Nat.mul_comm scm] using hEq
    have hrow : i.toPids 0 / num_pid_n * BM + mi1.val = j.toPids 0 / num_pid_n * BM + mi2.val :=
      row_col_injective hc1 hc2 hEq'
    have hcolMul : scn * (i.toPids 0 % num_pid_n * BN + ni1.val) = scn * (j.toPids 0 % num_pid_n * BN + ni2.val) := by
      rw [hrow] at hEq; omega
    have hcol : i.toPids 0 % num_pid_n * BN + ni1.val = j.toPids 0 % num_pid_n * BN + ni2.val :=
      Nat.eq_of_mul_eq_mul_left hscn hcolMul
    have hq : i.toPids 0 / num_pid_n = j.toPids 0 / num_pid_n := row_col_injective mi1.isLt mi2.isLt hrow
    have hr : i.toPids 0 % num_pid_n = j.toPids 0 % num_pid_n := row_col_injective ni1.isLt ni2.isLt hcol
    exact gridIndex1D_ne_pid0 hne (nat_div_mod_inj hNumNPos hq hr)

/-- Convenience corollary on `IvDependentMatmulDotShape.Kernel.quotation sch .source p`. -/
theorem ivDependentMatmul_quotation_structural
    (sch : VeriTile.Bench.TritonBenchG.IvDependentMatmul.Kernels.Schedule)
    (p : VeriTile.Bench.TritonBenchG.IvDependentMatmul.FPValue.Parameters) (G : Nat)
    (hM : 0 < p.rows) (hN : 0 < p.columns) (hBM : 0 < p.blockRows)
    (hBN : 0 < p.blockColumns) (hBK : 0 < p.blockInner)
    (hscn : 0 < p.outputColumnStride) (hscm : p.columns * p.outputColumnStride ≤ p.outputRowStride)
    (s : BlockState) :
    GridStructural
      (VeriTile.Bench.Repairs.IvDependentMatmulDotShape.Kernel.quotation sch .source p)
      ⟨[G]⟩ s
      (ivDependentMatmulWrites p.output p.rows p.columns p.outputRowStride p.outputColumnStride
        p.blockRows p.blockColumns G)
      (ivDependentMatmulReadDom p.input p.weight p.rows p.columns p.inner p.inputRowStride
        p.inputInnerStride p.weightInnerStride p.weightColumnStride p.blockRows p.blockColumns
        p.blockInner G) ∧
    (∀ idx a, ivDependentMatmulWrites p.output p.rows p.columns p.outputRowStride p.outputColumnStride
        p.blockRows p.blockColumns G idx a →
      a.1 = p.output ∧ a.2 < p.rows * p.outputRowStride) :=
  ivDependentMatmul_structural .fp32 p.input p.weight p.output p.rows p.columns p.inner
    p.inputRowStride p.inputInnerStride p.weightInnerStride p.weightColumnStride
    p.outputRowStride p.outputColumnStride p.blockRows p.blockColumns p.blockInner G sch
    hM hN hBM hBN hBK hscn hscm s

/-! ## Row 7: `matmul_dequantize_int4` (`MatmulDequantizeInt4.Source.originalKernel`) -/

/-- Exact `toAlgorithm?` projection for `MatmulDequantizeInt4.Source.originalKernel`
    for both `NO_GROUPS = true` and `NO_GROUPS = false`. -/
theorem matmulDequantizeInt4_toAlgorithm_ok
    (dtype : FloatDType) (a_ptr b_ptr c_ptr scales_ptr zeros_ptr : RegionName)
    (M N K sam sak sbk sbn scm scn ssg ssn szg szn gs BM BN BK GSM : Nat) (NO_GROUPS : Bool) :
    (VeriTile.Bench.TritonBenchG.MatmulDequantizeInt4.Source.originalKernel dtype
      a_ptr b_ptr c_ptr scales_ptr zeros_ptr
      M N K sam sak sbk sbn scm scn ssg ssn szg szn gs BM BN BK GSM NO_GROUPS).toAlgorithm? =
    Except.ok (VeriTile.Bench.TritonBenchG.MatmulDequantizeInt4.Source.originalKernel dtype
      a_ptr b_ptr c_ptr scales_ptr zeros_ptr
      M N K sam sak sbk sbn scm scn ssg ssn szg szn gs BM BN BK GSM NO_GROUPS).toAlgKernel :=
  toAlgorithm?_eq_ok_toAlgKernel ⟨_, rfl⟩

/-- Swizzled `(pid_m, pid_n)` coordinates for `matmul_dequantize_int4`. -/
def matmulInt4PidMN (M N BM BN GSM pid : Nat) : Nat × Nat :=
  let num_m := (M + BM - 1) / BM
  let num_n := (N + BN - 1) / BN
  let npg := GSM * num_n
  let gid := pid / npg
  let fm := gid * GSM
  let gs := min (num_m - fm) GSM
  (fm + pid % gs, (pid % npg) / gs)

/-- Owned output write footprint for `matmul_dequantize_int4` on its L2-swizzled 1D grid. -/
def matmulDequantizeInt4Writes (c_ptr : RegionName)
    (M N scm scn BM BN GSM : Nat)
    (idx : GridIndex ⟨[((M + BM - 1) / BM) * ((N + BN - 1) / BN)]⟩) : WriteFootprint :=
  let pm := (matmulInt4PidMN M N BM BN GSM (idx.toPids 0)).1
  let pn := (matmulInt4PidMN M N BM BN GSM (idx.toPids 0)).2
  fun a =>
    a.1 = c_ptr ∧
      ∃ (mi : Fin BM) (ni : Fin BN),
        pm * BM + mi.val < M ∧ pn * BN + ni.val < N ∧
        a.2 = scm * (pm * BM + mi.val) + scn * (pn * BN + ni.val)

/-- Tight per-program read domain for `matmul_dequantize_int4` (balanced binary `Or`-tree across
    its 4 input regions `a_ptr`, `b_ptr`, `scales_ptr`, `zeros_ptr`). -/
def matmulDequantizeInt4ReadDom (a_ptr b_ptr scales_ptr zeros_ptr : RegionName)
    (M N K sam sak sbk sbn ssg ssn szg szn gs BM BN BK GSM : Nat) (NO_GROUPS : Bool)
    (idx : GridIndex ⟨[((M + BM - 1) / BM) * ((N + BN - 1) / BN)]⟩) : WriteFootprint :=
  let pm := (matmulInt4PidMN M N BM BN GSM (idx.toPids 0)).1
  let pn := (matmulInt4PidMN M N BM BN GSM (idx.toPids 0)).2
  let num_k := (K + BK - 1) / BK
  fun a =>
    ((a.1 = a_ptr ∧
      ∃ (k : Nat) (mi : Fin BM) (ki : Fin BK),
        k < num_k ∧ pm * BM + mi.val < M ∧
        a.2 = (pm * BM + mi.val) * sam + ki.val * sak + k * (BK * sak)) ∨
     (a.1 = b_ptr ∧
      ∃ (k : Nat) (ki : Fin BK) (ni : Fin BN),
        k < num_k ∧
        a.2 = (ki.val / 8) * sbk + (pn * BN + ni.val) * sbn + k * ((BK / 8) * sbk))) ∨
    ((a.1 = scales_ptr ∧
      ∃ (ni : Fin BN),
        (NO_GROUPS = Bool.true ∧ a.2 = (pn * BN + ni.val) * ssn) ∨
        (NO_GROUPS = Bool.false ∧ ∃ k : Nat, k < num_k ∧
          a.2 = (pn * BN + ni.val) * ssn + (k / (gs / BK)) * ssg)) ∨
     (a.1 = zeros_ptr ∧
      ∃ (ni : Fin BN),
        (NO_GROUPS = Bool.true ∧ a.2 = ((pn * BN + ni.val) / 8) * szn) ∨
        (NO_GROUPS = Bool.false ∧ ∃ k : Nat, k < num_k ∧
          a.2 = ((pn * BN + ni.val) / 8) * szn + (k / (gs / BK)) * szg)))

/-- Per-kernel in-bounds write theorem for `matmul_dequantize_int4`:
    every written cell lies inside the wrapper-allocated `(M, N)` output tensor extent `M * scm`
    (for default row-major output `scm = N, scn = 1`, `M * scm = M * N`,
    matching `matmul_dequantize_int4.py:49-91`). -/
theorem matmulDequantizeInt4_foot_inBounds
    (c_ptr : RegionName) (M N scm scn BM BN GSM : Nat)
    (hscn : 0 < scn) (hscm : N * scn ≤ scm)
    (idx : GridIndex ⟨[((M + BM - 1) / BM) * ((N + BN - 1) / BN)]⟩) (a : RegionName × Nat)
    (h : matmulDequantizeInt4Writes c_ptr M N scm scn BM BN GSM idx a) :
    a.1 = c_ptr ∧ a.2 < M * scm := by
  rcases h with ⟨hr, mi, ni, hm, hn, ho⟩
  refine ⟨hr, ?_⟩
  rw [ho]
  have hcol : scn * ((matmulInt4PidMN M N BM BN GSM (idx.toPids 0)).2 * BN + ni.val) < scm := by
    have h1 : scn * ((matmulInt4PidMN M N BM BN GSM (idx.toPids 0)).2 * BN + ni.val) < scn * N :=
      Nat.mul_lt_mul_of_pos_left hn hscn
    rw [Nat.mul_comm scn N] at h1
    exact lt_of_lt_of_le h1 hscm
  have hlt := row_col_lt_mul hm hcol
  simpa [Nat.mul_comm scm] using hlt

/-- Structural opaque-FP whole-grid theorem for `matmul_dequantize_int4`
    (`MatmulDequantizeInt4.Source.originalKernel`), covering both `NO_GROUPS = true` and
    `NO_GROUPS = false` on the L2-swizzled 1D grid `⟨[cdiv(M, BM) * cdiv(N, BN)]⟩`.
    Host validator `_check_matmul` (`matmul_dequantize_int4.py:49-91`) enforces positive
    dimensions/strides, `group_size % 128 == 0` (so `BK ≤ gs` for all 17 autotune configs
    with `BK ∈ {32, 64, 128}`), and separated output strides (`N * scn ≤ scm` on default
    row-major output `scm = N, scn = 1`). -/
theorem matmulDequantizeInt4_structural
    (dtype : FloatDType) (a_ptr b_ptr c_ptr scales_ptr zeros_ptr : RegionName)
    (M N K sam sak sbk sbn scm scn ssg ssn szg szn gs BM BN BK GSM : Nat) (NO_GROUPS : Bool)
    (hM : 0 < M) (hN : 0 < N) (hBM : 0 < BM) (hBN : 0 < BN) (hBK : 0 < BK) (hGSM : 0 < GSM)
    (hgs : NO_GROUPS = Bool.false → BK ≤ gs)
    (hscn : 0 < scn) (hscm : N * scn ≤ scm)
    (s : BlockState) :
    GridStructural
      (VeriTile.Bench.TritonBenchG.MatmulDequantizeInt4.Source.originalKernel dtype
        a_ptr b_ptr c_ptr scales_ptr zeros_ptr
        M N K sam sak sbk sbn scm scn ssg ssn szg szn gs BM BN BK GSM NO_GROUPS)
      ⟨[((M + BM - 1) / BM) * ((N + BN - 1) / BN)]⟩ s
      (matmulDequantizeInt4Writes c_ptr M N scm scn BM BN GSM)
      (matmulDequantizeInt4ReadDom a_ptr b_ptr scales_ptr zeros_ptr
        M N K sam sak sbk sbn ssg ssn szg szn gs BM BN BK GSM NO_GROUPS) ∧
    (∀ idx a, matmulDequantizeInt4Writes c_ptr M N scm scn BM BN GSM idx a →
      a.1 = c_ptr ∧ a.2 < M * scm) := by
  refine ⟨?_, matmulDequantizeInt4_foot_inBounds c_ptr M N scm scn BM BN GSM hscn hscm⟩
  have halg := matmulDequantizeInt4_toAlgorithm_ok dtype a_ptr b_ptr c_ptr scales_ptr zeros_ptr
    M N K sam sak sbk sbn scm scn ssg ssn szg szn gs BM BN BK GSM NO_GROUPS
  have hNumMPos : 0 < (M + BM - 1) / BM := cdiv_pos hM hBM
  have hNumNPos : 0 < (N + BN - 1) / BN := cdiv_pos hN hBN
  apply mkGridStructural _ ⟨[((M + BM - 1) / BM) * ((N + BN - 1) / BN)]⟩ s halg
  · intro st idx _ _
    let num_m := (M + BM - 1) / BM
    let num_n := (N + BN - 1) / BN
    let num_k := (K + BK - 1) / BK
    let npg := GSM * num_n
    let pid := idx.toPids 0
    let gid := pid / npg
    let fm := gid * GSM
    let gs_m := min (num_m - fm) GSM
    let pm := fm + pid % gs_m
    let pn := (pid % npg) / gs_m
    set R := matmulDequantizeInt4ReadDom a_ptr b_ptr scales_ptr zeros_ptr
      M N K sam sak sbk sbn ssg ssn szg szn gs BM BN BK GSM NO_GROUPS idx
    set W := matmulDequantizeInt4Writes c_ptr M N scm scn BM BN GSM idx
    set s0 := st.withGridIndex idx
    have hpidLt : pid < num_m * num_n := gridIndex1D_pid0_lt idx
    have hnpgPos : 0 < npg := Nat.mul_pos hGSM hNumNPos
    have hfmLt : fm < num_m := by
      have hmul : gid * npg ≤ pid := Nat.div_mul_le_self pid npg
      have hlt : gid * GSM * num_n < num_m * num_n := by
        calc gid * GSM * num_n = gid * (GSM * num_n) := Nat.mul_assoc _ _ _
          _ ≤ pid := hmul
          _ < num_m * num_n := hpidLt
      exact Nat.lt_of_mul_lt_mul_right hlt
    have hfmLe : fm ≤ num_m := Nat.le_of_lt hfmLt
    have hgsmPos : 0 < gs_m := Nat.lt_min.mpr ⟨by omega, hGSM⟩
    dsimp only [VeriTile.Bench.TritonBenchG.MatmulDequantizeInt4.Source.originalKernel,
      ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
      ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
      ComputeDType.eraseDType, Except.bind, bind]
    -- bits = 4, infearure_per_bits = 8, pid, num_pid_m, num_pid_n, num_pid_k
    apply StmtsStruct.assign_exact (v := Tile.scalar 4) (by simp [evalOp]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    apply StmtsStruct.assign_exact (v := Tile.scalar 8) (by simp [evalOp]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    apply StmtsStruct.assign_exact (v := Tile.scalar pid)
      (by simp [evalOp, BlockState.setReg, s0, pid, GridIndex.toPids]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    apply StmtsStruct.assign_exact (v := Tile.scalar num_m)
      (by simp [evalOp, Tile.scalar, Tile.bop, NumericDType.div, NumericDType.sub, NumericDType.add, num_m])
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    apply StmtsStruct.assign_exact (v := Tile.scalar num_n)
      (by simp [evalOp, Tile.scalar, Tile.bop, NumericDType.div, NumericDType.sub, NumericDType.add, num_n])
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    apply StmtsStruct.assign_exact (v := Tile.scalar num_k)
      (by simp [evalOp, Tile.scalar, Tile.bop, NumericDType.div, NumericDType.sub, NumericDType.add, num_k])
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    -- num_pid_in_group
    apply StmtsStruct.assign_exact (v := Tile.scalar npg)
      (by simp [evalOp, BlockState.setReg, Tile.scalar, Tile.bop, NumericDType.mul, npg])
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    -- group_id
    have hnpgNe : npg ≠ 0 := by omega
    apply StmtsStruct.assign_exact (v := Tile.scalar gid)
      (by
        simp [evalOp, BlockState.setReg, Tile.scalar, Tile.cop, Tile.bop,
          ComparableDType.ne, IntegralDType.floorDiv, TileShape.allIndices,
          hnpgNe, gid])
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    -- first_pid_m
    apply StmtsStruct.assign_exact (v := Tile.scalar fm)
      (by simp [evalOp, BlockState.setReg, Tile.scalar, Tile.bop, NumericDType.mul, fm])
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    -- group_size_m
    apply StmtsStruct.assign_exact (v := Tile.scalar gs_m)
      (by
        simp [evalOp, BlockState.setReg, Tile.scalar, Tile.cop, Tile.bop, Tile.select,
          ComparableDType.lt, ComparableDType.ge, NumericDType.sub, TileShape.allIndices,
          decide_eq_true hfmLe, gs_m]
        funext _
        by_cases hlt : num_m - fm < GSM
        · simp [hlt, Nat.min_eq_left (Nat.le_of_lt hlt)]
        · simp [hlt, Nat.min_eq_right (Nat.le_of_not_lt hlt)])
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    -- pid_m, pid_n
    have hgsmNe : gs_m ≠ 0 := by omega
    apply StmtsStruct.assign_exact (v := Tile.scalar pm)
      (by
        simp [evalOp, BlockState.setReg, Tile.scalar, Tile.cop, Tile.bop,
          ComparableDType.ne, NumericDType.add, IntegralDType.mod, TileShape.allIndices,
          hgsmNe, pm])
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    apply StmtsStruct.assign_exact (v := Tile.scalar pn)
      (by
        simp [evalOp, BlockState.setReg, Tile.scalar, Tile.cop, Tile.bop,
          ComparableDType.ne, IntegralDType.floorDiv, IntegralDType.mod, TileShape.allIndices,
          hnpgNe, hgsmNe, pn])
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    -- offs_am, offs_bn, offs_k
    let amTile : Tile .nat [BM] := ⟨fun i => pm * BM + i.1.val⟩
    let bnTile : Tile .nat [BN] := ⟨fun i => pn * BN + i.1.val⟩
    let kTile : Tile .nat [BK] := ⟨fun i => i.1.val⟩
    apply StmtsStruct.assign_exact (v := amTile)
      (by simp [evalOp, BlockState.setReg, Tile.scalar, Tile.vec, Tile.bop, NumericDType.add, NumericDType.mul, amTile])
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    apply StmtsStruct.assign_exact (v := bnTile)
      (by simp [evalOp, BlockState.setReg, Tile.scalar, Tile.vec, Tile.bop, NumericDType.add, NumericDType.mul, bnTile])
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    apply StmtsStruct.assign_exact (v := kTile)
      (by simp [evalOp, Tile.vec, kTile]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    -- a_ptrs, a_mask, b_ptrs, scales_ptrs, zeros_ptrs, shifter, zeros_shifter
    let aPtrsAt : Nat → Tile .ptr [BM, BK] := fun k =>
      ⟨fun i => (a_ptr, (pm * BM + i.1.val) * sam + i.2.1.val * sak + k * (BK * sak))⟩
    let aMaskTile : Tile .bool [BM, 1] := ⟨fun i => decide (pm * BM + i.1.val < M)⟩
    let bPtrsAt : Nat → Tile .ptr [BK, BN] := fun k =>
      ⟨fun i => (b_ptr, (i.1.val / 8) * sbk + (pn * BN + i.2.1.val) * sbn + k * ((BK / 8) * sbk))⟩
    let sPtrsTile : Tile .ptr [BN] := ⟨fun i => (scales_ptr, (pn * BN + i.1.val) * ssn)⟩
    let zPtrsTile : Tile .ptr [BN] := ⟨fun i => (zeros_ptr, ((pn * BN + i.1.val) / 8) * szn)⟩
    let shTile : Tile .nat [BK] := ⟨fun i => (i.1.val % 8) * 4⟩
    let zshTile : Tile .nat [BN] := ⟨fun i => ((pn * BN + i.1.val) % 8) * 4⟩
    apply StmtsStruct.assign_exact (v := aPtrsAt 0)
      (by
        simp [evalOp, BlockState.setReg, Option.bind_eq_bind, Option.bind_some, Option.bind,
          pure, Option.pure_def, Tile.scalar, Tile.bop, Tile.expandDim, Tile.ptrAdd,
          NumericDType.add, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex,
          Region.cast, amTile, kTile, aPtrsAt])
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    apply StmtsStruct.assign_exact (v := aMaskTile)
      (by
        simp [evalOp, BlockState.setReg, Option.bind_eq_bind, Option.bind_some, Option.bind,
          pure, Option.pure_def, Tile.scalar, Tile.cop, Tile.expandDim, ComparableDType.lt,
          Broadcast.leftIndex, Broadcast.rightIndex, amTile, aMaskTile]; rfl)
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    apply StmtsStruct.assign_exact (v := bPtrsAt 0)
      (by
        simp [evalOp, BlockState.setReg, Option.bind_eq_bind, Option.bind_some, Option.bind,
          pure, Option.pure_def, Tile.scalar, Tile.bop, Tile.cop, Tile.expandDim, Tile.ptrAdd,
          NumericDType.add, NumericDType.mul, ComparableDType.ne, IntegralDType.floorDiv,
          Broadcast.leftIndex, Broadcast.rightIndex, TileShape.allIndices, Region.cast, bnTile, kTile, bPtrsAt])
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    apply StmtsStruct.assign_exact (v := sPtrsTile)
      (by
        simp [evalOp, BlockState.setReg, Tile.scalar, Tile.bop, Tile.ptrAdd, NumericDType.mul,
          Broadcast.leftIndex, Broadcast.rightIndex, bnTile, sPtrsTile, Region.cast])
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    apply StmtsStruct.assign_exact (v := zPtrsTile)
      (by
        simp [evalOp, BlockState.setReg, Tile.scalar, Tile.bop, Tile.cop, Tile.ptrAdd,
          NumericDType.mul, ComparableDType.ne, IntegralDType.floorDiv, TileShape.allIndices,
          Broadcast.leftIndex, Broadcast.rightIndex, bnTile, zPtrsTile, Region.cast])
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    apply StmtsStruct.assign_exact (v := shTile)
      (by
        simp [evalOp, BlockState.setReg, Tile.scalar, Tile.bop, Tile.cop, NumericDType.mul,
          ComparableDType.ne, IntegralDType.mod, TileShape.allIndices,
          Broadcast.leftIndex, Broadcast.rightIndex, kTile, shTile])
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    apply StmtsStruct.assign_exact (v := zshTile)
      (by
        simp [evalOp, BlockState.setReg, Tile.scalar, Tile.bop, Tile.cop, NumericDType.mul,
          ComparableDType.ne, IntegralDType.mod, TileShape.allIndices,
          Broadcast.leftIndex, Broadcast.rightIndex, bnTile, zshTile])
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    have hZshLt32 : (TileShape.allIndices [BN]).all (fun i => decide (zshTile.data i < 32)) = Bool.true := by
      rw [List.all_eq_true]
      intro ⟨ni, _⟩ _
      rw [decide_eq_true_eq]
      change ((pn * BN + ni.val) % 8) * 4 < 32
      omega
    -- Optional if NO_GROUPS block
    let InvPre : BlockState → Prop := fun u =>
      u.regs .nat [] "infearure_per_bits" = some (Tile.scalar 8) ∧
      u.regs .nat [] "num_pid_k" = some (Tile.scalar num_k) ∧
      u.regs .nat [] "pid_m" = some (Tile.scalar pm) ∧
      u.regs .nat [] "pid_n" = some (Tile.scalar pn) ∧
      u.regs .ptr [BM, BK] "a_ptrs" = some (aPtrsAt 0) ∧
      u.regs .bool [BM, 1] "a_mask" = some aMaskTile ∧
      u.regs .ptr [BK, BN] "b_ptrs" = some (bPtrsAt 0) ∧
      u.regs .ptr [BN] "scales_ptrs" = some sPtrsTile ∧
      u.regs .ptr [BN] "zeros_ptrs" = some zPtrsTile ∧
      u.regs .nat [BK] "shifter" = some shTile ∧
      u.regs .nat [BN] "zeros_shifter" = some zshTile ∧
      (NO_GROUPS = Bool.true → HasReg u dtype.toTileDType [BN] "scales" ∧ HasReg u dtype.toTileDType [BN] "zeros")
    apply StmtsStruct.ifThen_constBool (Inv := InvPre)
    · intro hNG
      apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg]; rfl⟩
        (by
          apply op_readsWithin_load_ptr_none (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
          intro ptrs hptrs ⟨ni, _⟩
          have hP : ptrs = sPtrsTile := Option.some.inj (hptrs.symm.trans (by simp [evalOp, BlockState.setReg]))
          subst hP
          exact Or.inr (Or.inl ⟨rfl, ni, Or.inl ⟨hNG, rfl⟩⟩))
      intro vS
      apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg]; rfl⟩
        (by
          apply op_readsWithin_load_ptr_none (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
          intro ptrs hptrs ⟨ni, _⟩
          have hP : ptrs = zPtrsTile := Option.some.inj (hptrs.symm.trans (by simp [evalOp, BlockState.setReg]))
          subst hP
          exact Or.inr (Or.inr ⟨rfl, ni, Or.inl ⟨hNG, rfl⟩⟩))
      intro vZ
      have hZshLt32' : ∀ x : Fin BN, zshTile.data (x, PUnit.unit) < 32 := fun x =>
        Nat.mul_lt_mul_of_pos_right (Nat.mod_lt (pn * BN + x.val) (by decide : 0 < 8)) (by decide : 0 < 4)
      apply StmtsStruct.assign_opaque
        ⟨_, by
          simp [evalOp, BlockState.setReg, Tile.scalar, Tile.cop, ComparableDType.lt, hZshLt32,
            hZshLt32', TileShape.allIndices]; rfl⟩
        (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      intro vZ2
      apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg]; rfl⟩
        (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      intro vZ3
      exact StmtsStruct.nil ⟨by simp [BlockState.setReg], by simp [BlockState.setReg],
        by simp [BlockState.setReg], by simp [BlockState.setReg], by simp [BlockState.setReg],
        by simp [BlockState.setReg], by simp [BlockState.setReg], by simp [BlockState.setReg],
        by simp [BlockState.setReg], by simp [BlockState.setReg], by simp [BlockState.setReg],
        fun _ => ⟨⟨vS, by simp [BlockState.setReg]⟩, ⟨vZ3, by simp [BlockState.setReg]⟩⟩⟩
    · intro hNG
      exact ⟨by simp [BlockState.setReg], by simp [BlockState.setReg],
        by simp [BlockState.setReg], by simp [BlockState.setReg], by simp [BlockState.setReg],
        by simp [BlockState.setReg], by simp [BlockState.setReg], by simp [BlockState.setReg],
        by simp [BlockState.setReg], by simp [BlockState.setReg], by simp [BlockState.setReg],
        fun ht => by rw [hNG] at ht; cases ht⟩
    · intro uPre ⟨h8, hNK, hpmU, hpnU, haP0, haMU, hbP0, hsPU, hzPU, hshU, hzshU, hSZPre⟩ _ _ _
      -- accumulator = zeros
      apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      intro vAcc0
      -- forRangeDyn k 0 num_pid_k 1
      let Pinv : Nat → BlockState → Prop := fun cur u =>
        u.regs .nat [] "infearure_per_bits" = some (Tile.scalar 8) ∧
        u.regs .nat [] "pid_m" = some (Tile.scalar pm) ∧
        u.regs .nat [] "pid_n" = some (Tile.scalar pn) ∧
        u.regs .ptr [BM, BK] "a_ptrs" = some (aPtrsAt cur) ∧
        u.regs .bool [BM, 1] "a_mask" = some aMaskTile ∧
        u.regs .ptr [BK, BN] "b_ptrs" = some (bPtrsAt cur) ∧
        u.regs .ptr [BN] "scales_ptrs" = some sPtrsTile ∧
        u.regs .ptr [BN] "zeros_ptrs" = some zPtrsTile ∧
        u.regs .nat [BK] "shifter" = some shTile ∧
        u.regs .nat [BN] "zeros_shifter" = some zshTile ∧
        (NO_GROUPS = Bool.true → HasReg u dtype.toTileDType [BN] "scales" ∧ HasReg u dtype.toTileDType [BN] "zeros") ∧
        HasReg u .real [BM, BN] "accumulator"
      apply StmtsStruct.forRangeDyn_cons
        (sv := Tile.scalar 0) (ev := Tile.scalar num_k) (stv := Tile.scalar 1)
        (by simp [evalOp]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
        (by simp [evalOp, BlockState.setReg, hNK]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
        (by simp [evalOp]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
        (by decide) Pinv
      · refine ⟨by simp [BlockState.setReg, h8], by simp [BlockState.setReg, hpmU],
          by simp [BlockState.setReg, hpnU], by simp [BlockState.setReg, haP0],
          by simp [BlockState.setReg, haMU], by simp [BlockState.setReg, hbP0],
          by simp [BlockState.setReg, hsPU], by simp [BlockState.setReg, hzPU],
          by simp [BlockState.setReg, hshU], by simp [BlockState.setReg, hzshU],
          fun ht => ⟨by rcases (hSZPre ht).1 with ⟨v, hv⟩; exact ⟨v, by simp [BlockState.setReg, hv]⟩,
                     by rcases (hSZPre ht).2 with ⟨v, hv⟩; exact ⟨v, by simp [BlockState.setReg, hv]⟩⟩,
          ⟨vAcc0, by simp [BlockState.setReg]⟩⟩
      · intro cur u hcur ⟨h8U, hpmL, hpnL, haPL, haML, hbPL, hsPL, hzPL, hshL, hzshL, hSZL, ⟨vAcc, hAccL⟩⟩
        -- load a
        apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg, haPL, haML]; rfl⟩
          (by
            apply op_readsWithin_load_ptr_maskOther
              (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
              (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
              (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
            intro ptrs hptrs ⟨mi, ki, _⟩ ⟨ms, hms, hact⟩
            have hP : ptrs = aPtrsAt cur := Option.some.inj (hptrs.symm.trans (by simp [evalOp, BlockState.setReg, haPL]))
            have hM : ms = ⟨fun j => aMaskTile.data (j.1, ⟨0, by decide⟩, PUnit.unit)⟩ :=
              Option.some.inj (hms.symm.trans (by
                simp only [evalOp, BlockState.setReg, haML, Option.bind_eq_bind, Option.bind_some, Tile.remap]
                apply congrArg some; apply Tile.ext; intro ⟨_, _, _⟩; rfl))
            subst hP; subst hM
            exact Or.inl (Or.inl ⟨rfl, cur, mi, ki, hcur, of_decide_eq_true hact, rfl⟩))
        intro vA
        -- load b
        apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg, hbPL]; rfl⟩
          (by
            apply op_readsWithin_load_ptr_none (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
            intro ptrs hptrs ⟨ki, ni, _⟩
            have hP : ptrs = bPtrsAt cur := Option.some.inj (hptrs.symm.trans (by simp [evalOp, BlockState.setReg, hbPL]))
            subst hP
            exact Or.inl (Or.inr ⟨rfl, cur, ki, ni, hcur, rfl⟩))
        intro vB
        -- if not NO_GROUPS: load scales & zeros for g_id = cur / (gs / BK)
        have hifNot : ∀ (body rest : List Stmt) (st1 : BlockState) (Inv : BlockState → Prop),
            (NO_GROUPS = Bool.false → StmtsStruct R W (fun _ => False) body st1 Inv) →
            (NO_GROUPS = Bool.true → Inv st1) →
            (∀ u', Inv u' → u'.pids = st1.pids → u'.numPids = st1.numPids → u'.undef = st1.undef →
              StmtsStruct R W (fun _ => False) rest u' (fun u'' => Pinv (cur + 1) u'')) →
            StmtsStruct R W (fun _ => False) (Stmt.ifThen (Op.constBool NO_GROUPS).boolNot body :: rest) st1
              (fun u'' => Pinv (cur + 1) u'') := by
          intro body rest st1 Inv ht hf hr
          cases hNG : NO_GROUPS
          · have hstep0 : Stmt.ifThen (Op.constBool Bool.false).boolNot body :: rest =
                Stmt.ifThen (Op.constBool Bool.false).boolNot body :: rest := rfl
            apply StmtsStruct.ifThen_cond_hit
              (vc := Tile.scalar Bool.true) (by simp [evalOp, Tile.uop, Tile.scalar])
              (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
              (fun _ => False) (fun _ => ht hNG) (fun h => by cases h)
            intro u' hInv' hp' hnp' hu'
            obtain ⟨t, ht', hw', hp'', hnp'', hu'', hQ', hloc'⟩ := hr u' hInv' hp' hnp' hu'
            exact ⟨t, ht', hw', hp'', hnp'', hu'', hQ', fun P s₂ hRP hag => by
              obtain ⟨t₂, ht₂, hagT⟩ := hloc' P s₂ hRP hag
              exact ⟨t₂, ht₂, agreeOn_mono (fun _ h => Or.elim h Or.inl (fun hh => Or.inr hh.1)) hagT⟩⟩
          · apply StmtsStruct.ifThen_cond_hit
              (vc := Tile.scalar Bool.false) (by simp [evalOp, Tile.uop, Tile.scalar])
              (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
              (fun _ => False) (fun h => by cases h) (fun _ => hf hNG)
            intro u' hInv' hp' hnp' hu'
            obtain ⟨t, ht', hw', hp'', hnp'', hu'', hQ', hloc'⟩ := hr u' hInv' hp' hnp' hu'
            exact ⟨t, ht', hw', hp'', hnp'', hu'', hQ', fun P s₂ hRP hag => by
              obtain ⟨t₂, ht₂, hagT⟩ := hloc' P s₂ hRP hag
              exact ⟨t₂, ht₂, agreeOn_mono (fun _ h => Or.elim h Or.inl (fun hh => Or.inr hh.1)) hagT⟩⟩
        let InvMid : BlockState → Prop := fun u' =>
          u'.regs .nat [] "infearure_per_bits" = some (Tile.scalar 8) ∧
          u'.regs .nat [] "pid_m" = some (Tile.scalar pm) ∧
          u'.regs .nat [] "pid_n" = some (Tile.scalar pn) ∧
          u'.regs .ptr [BM, BK] "a_ptrs" = some (aPtrsAt cur) ∧
          u'.regs .bool [BM, 1] "a_mask" = some aMaskTile ∧
          u'.regs .ptr [BK, BN] "b_ptrs" = some (bPtrsAt cur) ∧
          u'.regs .ptr [BN] "scales_ptrs" = some sPtrsTile ∧
          u'.regs .ptr [BN] "zeros_ptrs" = some zPtrsTile ∧
          u'.regs .nat [BK] "shifter" = some shTile ∧
          u'.regs .nat [BN] "zeros_shifter" = some zshTile ∧
          u'.regs dtype.toTileDType [BM, BK] "a" = some vA ∧
          u'.regs .int [BK, BN] "b" = some vB ∧
          u'.regs .real [BM, BN] "accumulator" = some vAcc ∧
          HasReg u' dtype.toTileDType [BN] "scales" ∧
          HasReg u' dtype.toTileDType [BN] "zeros"
        apply hifNot _ _ _ InvMid
        · intro hNG
          have hGsDivPos : 0 < gs / BK := Nat.div_pos (hgs hNG) hBK
          have hGsDivNe : gs / BK ≠ 0 := by omega
          apply StmtsStruct.assign_exact (v := Tile.scalar (cur / (gs / BK)))
            (by
              simp only [evalOp, BlockState.setReg, Option.bind_eq_bind, Option.bind_some,
                Tile.scalar, Tile.cop, Tile.bop, ComparableDType.ne, IntegralDType.floorDiv,
                TileShape.allIndices, List.all_cons, List.all_nil, Bool.and_true,
                decide_eq_true hGsDivNe, ↓reduceIte]
              rfl)
            (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
          let sPtrG : Tile .ptr [BN] := ⟨fun i => (scales_ptr, (pn * BN + i.1.val) * ssn + (cur / (gs / BK)) * ssg)⟩
          apply StmtsStruct.assign_exact (v := sPtrG)
            (by
              simp only [evalOp, BlockState.setReg, hsPL, Option.bind_eq_bind, Option.bind_some,
                Tile.scalar, Tile.bop, Tile.ptrAdd, NumericDType.mul, sPtrsTile, sPtrG]
              rfl)
            (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
          apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg]; rfl⟩
            (by
              apply op_readsWithin_load_ptr_none (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
              intro ptrs hptrs ⟨ni, _⟩
              have hP : ptrs = sPtrG := Option.some.inj (hptrs.symm.trans (by simp [evalOp, BlockState.setReg]))
              subst hP
              exact Or.inr (Or.inl ⟨rfl, ni, Or.inr ⟨hNG, cur, hcur, rfl⟩⟩))
          intro vSG
          let zPtrG : Tile .ptr [BN] := ⟨fun i => (zeros_ptr, ((pn * BN + i.1.val) / 8) * szn + (cur / (gs / BK)) * szg)⟩
          apply StmtsStruct.assign_exact (v := zPtrG)
            (by
              simp only [evalOp, BlockState.setReg, hzPL, Option.bind_eq_bind, Option.bind_some,
                Tile.scalar, Tile.bop, Tile.ptrAdd, NumericDType.mul, zPtrsTile, zPtrG]
              rfl)
            (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
          apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg]; rfl⟩
            (by
              apply op_readsWithin_load_ptr_none (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
              intro ptrs hptrs ⟨ni, _⟩
              have hP : ptrs = zPtrG := Option.some.inj (hptrs.symm.trans (by simp [evalOp, BlockState.setReg]))
              subst hP
              exact Or.inr (Or.inr ⟨rfl, ni, Or.inr ⟨hNG, cur, hcur, rfl⟩⟩))
          intro vZG
          have hZshLt32G : ∀ x : Fin BN, zshTile.data (x, PUnit.unit) < 32 := fun x =>
            Nat.mul_lt_mul_of_pos_right (Nat.mod_lt (pn * BN + x.val) (by decide : 0 < 8)) (by decide : 0 < 4)
          apply StmtsStruct.assign_opaque
            ⟨_, by
              simp [evalOp, BlockState.setReg, hzshL, Tile.scalar, Tile.cop, ComparableDType.lt,
                hZshLt32, hZshLt32G, TileShape.allIndices]; rfl⟩
            (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
          intro vZG2
          apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg]; rfl⟩
            (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
          intro vZG3
          exact StmtsStruct.nil ⟨by simp [BlockState.setReg, h8U], by simp [BlockState.setReg, hpmL],
            by simp [BlockState.setReg, hpnL], by simp [BlockState.setReg, haPL],
            by simp [BlockState.setReg, haML], by simp [BlockState.setReg, hbPL],
            by simp [BlockState.setReg, hsPL], by simp [BlockState.setReg, hzPL],
            by simp [BlockState.setReg, hshL], by simp [BlockState.setReg, hzshL],
            by simp [BlockState.setReg], by simp [BlockState.setReg],
            by simp [BlockState.setReg, hAccL],
            ⟨vSG, by simp [BlockState.setReg]⟩, ⟨vZG3, by simp [BlockState.setReg]⟩⟩
        · intro hNG
          exact ⟨by simp [BlockState.setReg, h8U], by simp [BlockState.setReg, hpmL],
            by simp [BlockState.setReg, hpnL], by simp [BlockState.setReg, haPL],
            by simp [BlockState.setReg, haML], by simp [BlockState.setReg, hbPL],
            by simp [BlockState.setReg, hsPL], by simp [BlockState.setReg, hzPL],
            by simp [BlockState.setReg, hshL], by simp [BlockState.setReg, hzshL],
            by simp [BlockState.setReg], by simp [BlockState.setReg],
            by simp [BlockState.setReg, hAccL],
            by rcases (hSZL hNG).1 with ⟨v, hv⟩; exact ⟨v, by simp [BlockState.setReg, hv]⟩,
            by rcases (hSZL hNG).2 with ⟨v, hv⟩; exact ⟨v, by simp [BlockState.setReg, hv]⟩⟩
        · intro uM ⟨h8M, hpmM, hpnM, haPM, haMM, hbPM, hsPM, hzPM, hshM, hzshM, haM, hbM, hAccM, ⟨vS, hvS⟩, ⟨vZ, hvZ⟩⟩ _ _ _
          -- unpack b (int), scale/shift b (dtype), accumulator += dot, advance a_ptrs & b_ptrs
          have hShLt32' : ∀ x : Fin BK, shTile.data (x, PUnit.unit) < 32 := fun x =>
            Nat.mul_lt_mul_of_pos_right (Nat.mod_lt x.val (by decide : 0 < 8)) (by decide : 0 < 4)
          have hAllTrue : ∀ (α : Type) (l : List α), (l.all fun _ => Bool.true) = Bool.true := by
            intro α l; simp
          apply StmtsStruct.assign_opaque
            ⟨_, by
              simp only [evalOp, eval_ed1D_1_mk, eval_ed1D_1_ofNat, eval_ed1D_1_fin2,
                hbM, hshM, Option.bind_eq_bind, Option.bind_some, Option.bind, pure, Option.pure_def,
                Tile.scalar, Tile.cop, Tile.expandDim, ComparableDType.lt,
                dropInsertedIndex_1D_1_mk, dropInsertedIndex_1D_1_ofNat,
                Broadcast.leftIndex, Broadcast.rightIndex, hShLt32', decide_true, hAllTrue, ↓reduceIte]
              rfl⟩
            (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
          intro vBUnp
          apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg, hvS, hvZ, Option.bind]; rfl⟩
            (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
          intro vBF
          apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg, hAccM, haM]; rfl⟩
            (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
          intro vAcc'
          apply StmtsStruct.assign_exact (v := aPtrsAt (cur + 1))
            (by
              simp only [evalOp, BlockState.setReg, haPM, Option.bind_eq_bind, Option.bind_some,
                Tile.scalar, Tile.bop, Tile.ptrAdd, NumericDType.mul,
                Broadcast.leftIndex, Broadcast.rightIndex, aPtrsAt]
              apply congrArg some; apply Tile.ext; intro ⟨mi, ki, _⟩
              dsimp only; exact Prod.ext rfl (by ring))
            (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
          apply StmtsStruct.assign_exact (v := bPtrsAt (cur + 1))
            (by
              simp only [evalOp, BlockState.setReg, hbPM, h8M, Option.bind_eq_bind, Option.bind_some,
                Tile.scalar, Tile.bop, Tile.cop, Tile.ptrAdd, NumericDType.mul, ComparableDType.ne,
                IntegralDType.floorDiv, TileShape.allIndices, List.all_cons, List.all_nil,
                Broadcast.leftIndex, Broadcast.rightIndex,
                Bool.and_true, show decide ((8 : Nat) ≠ 0) = Bool.true from rfl, ↓reduceIte, bPtrsAt]
              apply congrArg some; apply Tile.ext; intro ⟨ki, ni, _⟩
              dsimp only; exact Prod.ext rfl (by ring))
            (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
          exact StmtsStruct.nil ⟨by simp [BlockState.setReg, h8M], by simp [BlockState.setReg, hpmM],
            by simp [BlockState.setReg, hpnM], by simp [BlockState.setReg],
            by simp [BlockState.setReg, haMM], by simp [BlockState.setReg],
            by simp [BlockState.setReg, hsPM], by simp [BlockState.setReg, hzPM],
            by simp [BlockState.setReg, hshM], by simp [BlockState.setReg, hzshM],
            fun _ => ⟨⟨vS, by simp [BlockState.setReg, hvS]⟩, ⟨vZ, by simp [BlockState.setReg, hvZ]⟩⟩,
            ⟨vAcc', by simp [BlockState.setReg]⟩⟩
      · -- Post-loop epilogue: c, offs_cm, offs_cn, c_ptrs, c_mask, store
        intro _ u _ ⟨_, hpmF, hpnF, _, _, _, _, _, _, _, _, ⟨vAcc, hAccF⟩⟩ _ _ _
        apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, hAccF]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
        intro _
        let cmTile : Tile .nat [BM] := ⟨fun i => pm * BM + i.1.val⟩
        let cnTile : Tile .nat [BN] := ⟨fun i => pn * BN + i.1.val⟩
        apply StmtsStruct.assign_exact (v := cmTile)
          (by simp [evalOp, BlockState.setReg, hpmF, Tile.scalar, Tile.vec, Tile.bop, NumericDType.add, NumericDType.mul, cmTile])
          (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
        apply StmtsStruct.assign_exact (v := cnTile)
          (by simp [evalOp, BlockState.setReg, hpnF, Tile.scalar, Tile.vec, Tile.bop, NumericDType.add, NumericDType.mul, cnTile])
          (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
        let cPtrsTile : Tile .ptr [BM, BN] :=
          ⟨fun i => (c_ptr, scm * (pm * BM + i.1.val) + scn * (pn * BN + i.2.1.val))⟩
        apply StmtsStruct.assign_exact (v := cPtrsTile)
          (by
            simp [evalOp, BlockState.setReg, Option.bind_eq_bind, Option.bind_some, Option.bind,
              pure, Option.pure_def, Tile.scalar, Tile.bop, Tile.expandDim, Tile.ptrAdd,
              NumericDType.add, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex,
              cmTile, cnTile, cPtrsTile, Region.cast])
          (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
        let cMaskTile : Tile .bool [BM, BN] :=
          ⟨fun i => decide (pm * BM + i.1.val < M) && decide (pn * BN + i.2.1.val < N)⟩
        apply StmtsStruct.assign_exact (v := cMaskTile)
          (by
            simp [evalOp, BlockState.setReg, Option.bind_eq_bind, Option.bind_some, Option.bind,
              pure, Option.pure_def, Tile.scalar, Tile.bop, Tile.cop, Tile.expandDim,
              ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex,
              cmTile, cnTile, cMaskTile]; rfl)
          (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
        apply StmtsStruct.store_ptr_mask
          ⟨_, by simp [evalOp, BlockState.setReg, hAccF]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
          (masks := cMaskTile) (by simp [evalOp, BlockState.setReg]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
          (ptrs := cPtrsTile) (by simp [evalOp, BlockState.setReg]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
        · intro ⟨mi, ni, _⟩ hact
          simp only [cMaskTile, Bool.and_eq_true] at hact
          exact ⟨rfl, mi, ni, of_decide_eq_true hact.1, of_decide_eq_true hact.2, rfl⟩
        · intro s' _ _ _ _ _
          apply StmtsStruct.nil_hit
          · intro a ⟨⟨hr, mi, ni, hm, hn, ho⟩, hNotHit⟩
            apply hNotHit
            refine ⟨(mi, ni, PUnit.unit), ?_, ?_⟩
            · simp [cMaskTile, hm, hn]
              exact ⟨hm, hn⟩
            · exact Prod.ext hr.symm ho.symm
          · trivial
  · intro i j hne a ⟨_, mi1, ni1, hm1, hn1, ho1⟩ ⟨_, mi2, ni2, hm2, hn2, ho2⟩
    set pm1 := (matmulInt4PidMN M N BM BN GSM (i.toPids 0)).1
    set pn1 := (matmulInt4PidMN M N BM BN GSM (i.toPids 0)).2
    set pm2 := (matmulInt4PidMN M N BM BN GSM (j.toPids 0)).1
    set pn2 := (matmulInt4PidMN M N BM BN GSM (j.toPids 0)).2
    have hEq : scm * (pm1 * BM + mi1.val) + scn * (pn1 * BN + ni1.val) =
        scm * (pm2 * BM + mi2.val) + scn * (pn2 * BN + ni2.val) := ho1.symm.trans ho2
    have hc1 : scn * (pn1 * BN + ni1.val) < scm := by
      have : scn * (pn1 * BN + ni1.val) < scn * N := Nat.mul_lt_mul_of_pos_left hn1 hscn
      rw [Nat.mul_comm scn N] at this; exact lt_of_lt_of_le this hscm
    have hc2 : scn * (pn2 * BN + ni2.val) < scm := by
      have : scn * (pn2 * BN + ni2.val) < scn * N := Nat.mul_lt_mul_of_pos_left hn2 hscn
      rw [Nat.mul_comm scn N] at this; exact lt_of_lt_of_le this hscm
    have hEq' : (pm1 * BM + mi1.val) * scm + scn * (pn1 * BN + ni1.val) =
        (pm2 * BM + mi2.val) * scm + scn * (pn2 * BN + ni2.val) := by
      simpa [Nat.mul_comm scm] using hEq
    have hrow : pm1 * BM + mi1.val = pm2 * BM + mi2.val := row_col_injective hc1 hc2 hEq'
    have hcolMul : scn * (pn1 * BN + ni1.val) = scn * (pn2 * BN + ni2.val) := by
      rw [hrow] at hEq; omega
    have hcol : pn1 * BN + ni1.val = pn2 * BN + ni2.val := Nat.eq_of_mul_eq_mul_left hscn hcolMul
    have hpm : pm1 = pm2 := row_col_injective mi1.isLt mi2.isLt hrow
    have hpn : pn1 = pn2 := row_col_injective ni1.isLt ni2.isLt hcol
    have hp := swizzle_inj hGSM hNumNPos (gridIndex1D_pid0_lt i) (gridIndex1D_pid0_lt j) hpm hpn
    exact gridIndex1D_ne_pid0 hne hp

/-! ## Row 8: `matrix_vector_multip` (`MatrixVectorMultip.Kernels.bodyKernel` / `fromParameters` / `source`) -/

/-- Modulus `2^64` used by `tl.uint64` arithmetic in `matrix_vector_multip`. -/
private abbrev u64Mod : Nat := 18446744073709551616

private theorem intToUnsigned64_ofNat {x : Nat} (hx : x < u64Mod) :
    ((x : Int) % (18446744073709551616 : Int)).toNat = x := by
  have hpow : (18446744073709551616 : Int) = (u64Mod : Int) := rfl
  rw [hpow, ← Int.natCast_emod, Nat.mod_eq_of_lt hx, Int.toNat_natCast]

/-- Exact `toAlgorithm?` projection for `MatrixVectorMultip.Kernels.bodyKernel`. -/
theorem matrixVectorMultip_toAlgorithm_ok
    (A B C : RegionName) (BN BM : Nat) :
    (VeriTile.Bench.Repairs.MatrixVectorMultip.Kernels.bodyKernel A B C BN BM).toAlgorithm? =
    Except.ok (VeriTile.Bench.Repairs.MatrixVectorMultip.Kernels.bodyKernel A B C BN BM).toAlgKernel :=
  toAlgorithm?_eq_ok_toAlgKernel ⟨_, rfl⟩

/-- Exact `toAlgorithm?` projection for `MatrixVectorMultip.Kernels.fromParameters`. -/
theorem matrixVectorMultip_fromParameters_toAlgorithm_ok
    (p : VeriTile.Bench.TritonBenchG.MatrixVectorMultip.Typed.Parameters) :
    (VeriTile.Bench.Repairs.MatrixVectorMultip.Kernels.fromParameters p).toAlgorithm? =
    Except.ok (VeriTile.Bench.Repairs.MatrixVectorMultip.Kernels.fromParameters p).toAlgKernel :=
  toAlgorithm?_eq_ok_toAlgKernel ⟨_, rfl⟩

/-- Owned output write footprint for `matrix_vector_multip` on 1D grid `⟨[G]⟩`. -/
def matrixVectorMultipWrites (C : RegionName) (N scn BN G : Nat)
    (idx : GridIndex ⟨[G]⟩) : WriteFootprint :=
  fun a =>
    a.1 = C ∧
      ∃ (ni : Fin BN), idx.toPids 0 * BN + ni.val < N ∧
        a.2 = (idx.toPids 0 * BN + ni.val) * scn

/-- Tight per-program read domain for `matrix_vector_multip` on 1D grid `⟨[G]⟩`:
    active rows `pid * BN + ni < N` of `A` across `m < M` (in `BM`-wide strips) and
    vector entries `m < M` of `B`. -/
def matrixVectorMultipReadDom (A B : RegionName) (N M san sam sbm BN BM G : Nat)
    (idx : GridIndex ⟨[G]⟩) : WriteFootprint :=
  fun a =>
    (a.1 = A ∧
      ∃ (ni : Fin BN) (k : Nat) (mi : Fin BM),
        idx.toPids 0 * BN + ni.val < N ∧ k * BM + mi.val < M ∧
        a.2 = (idx.toPids 0 * BN + ni.val) * san + mi.val * sam + k * (BM * sam)) ∨
    (a.1 = B ∧
      ∃ (k : Nat) (mi : Fin BM),
        k * BM + mi.val < M ∧
        a.2 = mi.val * sbm + k * (BM * sbm))

/-- Per-kernel in-bounds write theorem for `matrix_vector_multip`:
    every written cell lies inside the wrapper-allocated `(N,)` output tensor extent
    `N * scn` (host allocates `torch.empty((N,))` with `stride_cn = 1`,
    matching `matrix_vector_multip.py:141, 153`). -/
theorem matrixVectorMultip_foot_inBounds
    (C : RegionName) (N scn BN G : Nat) (hscn : 0 < scn)
    (idx : GridIndex ⟨[G]⟩) (a : RegionName × Nat)
    (h : matrixVectorMultipWrites C N scn BN G idx a) :
    a.1 = C ∧ a.2 < N * scn := by
  rcases h with ⟨hr, ni, hlt, ho⟩
  refine ⟨hr, ?_⟩
  rw [ho]
  exact Nat.mul_lt_mul_of_pos_right hlt hscn

private theorem matrixVectorMultip_stmtsStruct
    (A B C : RegionName) (N M san sam sbm scn BN BM G : Nat)
    (_hBN : 0 < BN) (hBM : 0 < BM) (hscn : 0 < scn)
    (hN64 : N < u64Mod) (hM64 : M + BM ≤ u64Mod) (hG64 : G ≤ u64Mod)
    (hBN64 : BN ≤ u64Mod) (hBM64 : BM ≤ u64Mod)
    (hsan64 : san < u64Mod) (hsam64 : sam < u64Mod) (hsbm64 : sbm < u64Mod) (hscn64 : scn < u64Mod)
    (hArow64 : N * san ≤ u64Mod) (hAcol64 : BM * sam < u64Mod)
    (hBcol64 : BM * sbm < u64Mod) (hC64 : N * scn ≤ u64Mod)
    (idx : GridIndex ⟨[G]⟩) (s0 : BlockState)
    (hpid0 : s0.pids 0 = idx.toPids 0)
    (hrN0 : s0.regs .int [] "N" = some (Tile.scalar (N : Int)))
    (hrM0 : s0.regs .int [] "M" = some (Tile.scalar (M : Int)))
    (hrSan0 : s0.regs .int [] "stride_an" = some (Tile.scalar (san : Int)))
    (hrSam0 : s0.regs .int [] "stride_am" = some (Tile.scalar (sam : Int)))
    (hrSbm0 : s0.regs .int [] "stride_bm" = some (Tile.scalar (sbm : Int)))
    (hrScn0 : s0.regs .int [] "stride_cn" = some (Tile.scalar (scn : Int))) :
    StmtsStruct
      (matrixVectorMultipReadDom A B N M san sam sbm BN BM G idx)
      (matrixVectorMultipWrites C N scn BN G idx)
      (matrixVectorMultipWrites C N scn BN G idx)
      (VeriTile.Bench.Repairs.MatrixVectorMultip.Kernels.bodyKernel A B C BN BM).toAlgKernel.body
      s0 (fun _ => True) := by
    set R := matrixVectorMultipReadDom A B N M san sam sbm BN BM G idx
    set W := matrixVectorMultipWrites C N scn BN G idx
    let pid := idx.toPids 0
    have hpidLt : pid < G := gridIndex1D_pid0_lt idx
    have hpid64 : pid < u64Mod := lt_of_lt_of_le hpidLt hG64
    have hM64' : M < u64Mod := by omega
    simp only [VeriTile.Bench.Repairs.MatrixVectorMultip.Kernels.bodyKernel,
      ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
      ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
      ComputeDType.eraseDType, Except.bind, bind]
    -- 6 intToUnsigned 64 casts: N, M, stride_an, stride_am, stride_bm, stride_cn
    apply StmtsStruct.assign_exact (v := Tile.scalar N)
      (by rw [eval_intToUnsigned]; simp [evalOp, hrN0, Tile.scalar, intToUnsigned64_ofNat hN64])
      (op_readsWithin_of_safeAt_zero (by simp [Op.intToUnsigned, Op.SafeAt]))
    apply StmtsStruct.assign_exact (v := Tile.scalar M)
      (by rw [eval_intToUnsigned]; simp [evalOp, BlockState.setReg, hrM0, Tile.scalar, intToUnsigned64_ofNat hM64'])
      (op_readsWithin_of_safeAt_zero (by simp [Op.intToUnsigned, Op.SafeAt]))
    apply StmtsStruct.assign_exact (v := Tile.scalar san)
      (by rw [eval_intToUnsigned]; simp [evalOp, BlockState.setReg, hrSan0, Tile.scalar, intToUnsigned64_ofNat hsan64])
      (op_readsWithin_of_safeAt_zero (by simp [Op.intToUnsigned, Op.SafeAt]))
    apply StmtsStruct.assign_exact (v := Tile.scalar sam)
      (by rw [eval_intToUnsigned]; simp [evalOp, BlockState.setReg, hrSam0, Tile.scalar, intToUnsigned64_ofNat hsam64])
      (op_readsWithin_of_safeAt_zero (by simp [Op.intToUnsigned, Op.SafeAt]))
    apply StmtsStruct.assign_exact (v := Tile.scalar sbm)
      (by rw [eval_intToUnsigned]; simp [evalOp, BlockState.setReg, hrSbm0, Tile.scalar, intToUnsigned64_ofNat hsbm64])
      (op_readsWithin_of_safeAt_zero (by simp [Op.intToUnsigned, Op.SafeAt]))
    apply StmtsStruct.assign_exact (v := Tile.scalar scn)
      (by rw [eval_intToUnsigned]; simp [evalOp, BlockState.setReg, hrScn0, Tile.scalar, intToUnsigned64_ofNat hscn64])
      (op_readsWithin_of_safeAt_zero (by simp [Op.intToUnsigned, Op.SafeAt]))
    -- pid
    apply StmtsStruct.assign_exact (v := Tile.scalar pid)
      (by
        rw [eval_natToUnsigned]
        simp only [evalOp, BlockState.setReg, Option.bind_eq_bind, Option.bind_some, pure, Option.pure_def,
          Tile.scalar, hpid0, pid]
        apply congrArg some; apply Tile.ext; intro _
        exact Nat.mod_eq_of_lt hpid64)
      (op_readsWithin_of_safeAt_zero (by simp [Op.natToUnsigned, Op.SafeAt]))
    -- offset_n : [BN, 1]
    let offNTile : Tile .nat [BN, 1] := ⟨fun i => pid * BN + i.1.val⟩
    apply StmtsStruct.assign_exact (v := offNTile)
      (by
        simp only [evalOp, eval_ed1D_1_ofNat, eval_ed1D_1_mk, eval_natToUnsigned,
          BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq,
          Option.bind_eq_bind, Option.bind_some, pure, Option.pure_def,
          Tile.scalar, Tile.vec, Tile.bop, Tile.expandDim, NumericDType.add, NumericDType.mul,
          dropInsertedIndex_1D_1_ofNat, dropInsertedIndex_1D_1_mk,
          Broadcast.leftIndex, Broadcast.rightIndex, castTile_self, offNTile]
        apply congrArg some; apply Tile.ext; intro ⟨ni, _, _⟩
        dsimp only
        have hlt2 : ni.val < 2 ^ 64 := lt_of_lt_of_le ni.isLt hBN64
        rw [Nat.mod_eq_of_lt hlt2])
      (op_readsWithin_of_safeAt_zero (by simp [Op.natToUnsigned, Op.SafeAt]))
    -- offset_m : [1, BM]
    let offMTile : Tile .nat [1, BM] := ⟨fun i => i.2.1.val⟩
    apply StmtsStruct.assign_exact (v := offMTile)
      (by
        simp only [evalOp, eval_ed1D_0_ofNat, eval_ed1D_0_mk, eval_natToUnsigned,
          Option.bind_eq_bind, Option.bind_some, pure, Option.pure_def,
          Tile.vec, Tile.expandDim, dropInsertedIndex_1D_0_ofNat, dropInsertedIndex_1D_0_mk,
          castTile_self, offMTile]
        apply congrArg some; apply Tile.ext; intro ⟨_, mi, _⟩
        dsimp only
        have hlt2 : mi.val < 2 ^ 64 := lt_of_lt_of_le mi.isLt hBM64
        exact Nat.mod_eq_of_lt hlt2)
      (op_readsWithin_of_safeAt_zero (by simp [Op.natToUnsigned, Op.SafeAt]))
    -- n_mask : [BN, 1]
    let nMaskTile : Tile .bool [BN, 1] := ⟨fun i => decide (pid * BN + i.1.val < N)⟩
    apply StmtsStruct.assign_exact (v := nMaskTile)
      (by
        simp only [evalOp, BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq,
          not_false_eq_true, ne_eq, Option.bind_eq_bind, Option.bind_some,
          Tile.scalar, Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex,
          offNTile, nMaskTile]
        rfl)
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    -- A_ptrs : [BN, BM] and B_ptrs : [1, BM]
    let aPtrsAt : Nat → Tile .ptr [BN, BM] := fun k =>
      ⟨fun i => (A, ((pid * BN + i.1.val) * san) % u64Mod + i.2.1.val * sam + k * (BM * sam))⟩
    let bPtrsAt : Nat → Tile .ptr [1, BM] := fun k =>
      ⟨fun i => (B, i.2.1.val * sbm + k * (BM * sbm))⟩
    have hmiSam : ∀ mi : Fin BM, mi.val * sam < u64Mod := fun mi =>
      lt_of_le_of_lt (Nat.mul_le_mul_right sam (Nat.le_of_lt mi.isLt)) hAcol64
    have hmiSbm : ∀ mi : Fin BM, mi.val * sbm < u64Mod := fun mi =>
      lt_of_le_of_lt (Nat.mul_le_mul_right sbm (Nat.le_of_lt mi.isLt)) hBcol64
    apply StmtsStruct.assign_exact (v := aPtrsAt 0)
      (by
        simp only [evalOp, BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq,
          not_false_eq_true, ne_eq, Option.bind_eq_bind, Option.bind_some,
          Tile.scalar, Tile.bop, Tile.ptrAdd, NumericDType.add, NumericDType.mul, IntegralDType.mod,
          Broadcast.leftIndex, Broadcast.rightIndex, offNTile, offMTile, aPtrsAt]
        apply congrArg some; apply Tile.ext; intro ⟨ni, mi, _⟩
        dsimp only; refine Prod.ext rfl ?_
        rw [Nat.mod_eq_of_lt (hmiSam mi)]; ring)
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    apply StmtsStruct.assign_exact (v := bPtrsAt 0)
      (by
        simp only [evalOp, BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq,
          not_false_eq_true, ne_eq, Option.bind_eq_bind, Option.bind_some,
          Tile.scalar, Tile.bop, Tile.ptrAdd, NumericDType.mul, IntegralDType.mod,
          Broadcast.leftIndex, Broadcast.rightIndex, offMTile, bPtrsAt]
        apply congrArg some; apply Tile.ext; intro ⟨_, mi, _⟩
        dsimp only; refine Prod.ext rfl ?_
        rw [Nat.mod_eq_of_lt (hmiSbm mi)]; ring)
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    -- acc = zeros, m = 0
    apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp]; rfl⟩
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    intro vAcc0
    apply StmtsStruct.assign_exact (v := Tile.scalar 0)
      (by rw [evalOp_full]; rw [eval_natToUnsigned]; simp [evalOp, Tile.scalar])
      (op_readsWithin_of_safeAt_zero (by simp [Op.natToUnsigned, Op.SafeAt]))
    -- forRangeDyn "m" m M BM
    let Pinv : Nat → BlockState → Prop := fun cur u =>
      (∃ k : Nat, cur = k * BM) ∧
      u.regs .nat [] "M" = some (Tile.scalar M) ∧
      u.regs .nat [] "stride_am" = some (Tile.scalar sam) ∧
      u.regs .nat [] "stride_bm" = some (Tile.scalar sbm) ∧
      u.regs .nat [] "stride_cn" = some (Tile.scalar scn) ∧
      u.regs .nat [BN, 1] "offset_n" = some offNTile ∧
      u.regs .nat [1, BM] "offset_m" = some offMTile ∧
      u.regs .bool [BN, 1] "n_mask" = some nMaskTile ∧
      u.regs .ptr [BN, BM] "A_ptrs" = some (aPtrsAt (cur / BM)) ∧
      u.regs .ptr [1, BM] "B_ptrs" = some (bPtrsAt (cur / BM)) ∧
      HasReg u .real [BN, BM] "acc"
    apply StmtsStruct.forRangeDyn_cons
      (sv := Tile.scalar 0) (ev := Tile.scalar M) (stv := Tile.scalar BM)
      (by simp [evalOp, BlockState.setReg]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      (by simp [evalOp, BlockState.setReg]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      (by simp [evalOp]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      (by omega : BM ≠ 0) Pinv
    · refine ⟨⟨0, by simp⟩, by simp [BlockState.setReg], by simp [BlockState.setReg],
        by simp [BlockState.setReg], by simp [BlockState.setReg], by simp [BlockState.setReg],
        by simp [BlockState.setReg], by simp [BlockState.setReg],
        by simp [BlockState.setReg], by simp [BlockState.setReg],
        ⟨vAcc0, by simp [BlockState.setReg]⟩⟩
    · intro cur u hcur ⟨⟨k, hcurEq⟩, hMU, hSamU, hSbmU, hScnU, hoffNU, hoffMU, hnMU, haPU, hbPU, ⟨vAcc, hAccU⟩⟩
      have hcurLt : cur < M := by simpa [Tile.scalar] using hcur
      have hkDiv : cur / BM = k := by rw [hcurEq, Nat.mul_div_cancel k hBM]
      have hkDivNext : (cur + BM) / BM = k + 1 := by
        rw [hcurEq, show k * BM + BM = (k + 1) * BM by ring, Nat.mul_div_cancel (k + 1) hBM]
      -- m_mask
      let mMaskTile : Tile .bool [1, BM] := ⟨fun i => decide (cur + i.2.1.val < M)⟩
      apply StmtsStruct.assign_exact (v := mMaskTile)
        (by
          simp only [evalOp, BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq,
            not_false_eq_true, ne_eq, hMU, hoffMU, Option.bind_eq_bind, Option.bind_some,
            Tile.scalar, Tile.bop, Tile.cop, NumericDType.add, IntegralDType.mod, ComparableDType.lt,
            Broadcast.leftIndex, Broadcast.rightIndex, offMTile, mMaskTile]
          apply congrArg some; apply Tile.ext; intro ⟨_, mi, _⟩
          dsimp only
          have hlt64 : cur + mi.val < u64Mod := by have := mi.isLt; omega
          simp only [Nat.mod_eq_of_lt hlt64])
        (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      -- load A (__veritile_load_0)
      apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg, haPU, hnMU]; rfl⟩
        (by
          apply op_readsWithin_load_ptr_maskOther
            (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
            (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
            (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
          intro ptrs hptrs ⟨ni, mi, _⟩ ⟨ms, hms, hact⟩
          have hP : ptrs = aPtrsAt (cur / BM) :=
            Option.some.inj (hptrs.symm.trans (by simp [evalOp, BlockState.setReg, haPU]))
          have hM : ms.data (ni, mi, PUnit.unit) =
              (decide (pid * BN + ni.val < N) && decide (cur + mi.val < M)) := by
            simp only [evalOp, BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq,
              not_false_eq_true, ne_eq, hnMU, Option.bind_eq_bind, Option.bind_some, Tile.bop,
              Broadcast.leftIndex, Broadcast.rightIndex, nMaskTile, mMaskTile, Option.some.injEq] at hms
            rw [← hms]
          subst hP
          rw [hM, Bool.and_eq_true] at hact
          have hniLt : pid * BN + ni.val < N := of_decide_eq_true hact.1
          have hmiLt : cur + mi.val < M := of_decide_eq_true hact.2
          have hrow64 : (pid * BN + ni.val) * san < u64Mod := by
            by_cases hsan : san = 0
            · rw [hsan, Nat.mul_zero]; decide
            · exact lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hniLt (Nat.pos_of_ne_zero hsan)) hArow64
          refine Or.inl ⟨rfl, ni, k, mi, hniLt, by rw [← hcurEq]; exact hmiLt, ?_⟩
          dsimp only [aPtrsAt]
          rw [hkDiv, Nat.mod_eq_of_lt hrow64])
      intro vLoadA
      -- a = castFloat __veritile_load_0
      apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg]; rfl⟩
        (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      intro vA
      -- load B (__veritile_load_1)
      apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg, hbPU]; rfl⟩
        (by
          apply op_readsWithin_load_ptr_maskOther
            (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
            (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
            (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
          intro ptrs hptrs ⟨_, mi, _⟩ ⟨ms, hms, hact⟩
          have hP : ptrs = bPtrsAt (cur / BM) :=
            Option.some.inj (hptrs.symm.trans (by simp [evalOp, BlockState.setReg, hbPU]))
          have hM : ms = mMaskTile :=
            Option.some.inj (hms.symm.trans (by simp [evalOp, BlockState.setReg]))
          subst hP; subst hM
          have hmiLt : cur + mi.val < M := of_decide_eq_true hact
          refine Or.inr ⟨rfl, k, mi, by rw [← hcurEq]; exact hmiLt, ?_⟩
          dsimp only [bPtrsAt]; rw [hkDiv])
      intro vLoadB
      -- b = castFloat __veritile_load_1
      apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg]; rfl⟩
        (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      intro vB
      -- acc += a * b
      apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg, hAccU]; rfl⟩
        (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      intro vAcc'
      -- A_ptrs += (BM * stride_am) % u64Mod
      apply StmtsStruct.assign_exact (v := aPtrsAt ((cur + BM) / BM))
        (by
          simp only [evalOp, BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq,
            not_false_eq_true, ne_eq, haPU, hSamU, Option.bind_eq_bind, Option.bind_some,
            Tile.scalar, Tile.bop, Tile.ptrAdd, NumericDType.mul, IntegralDType.mod,
            Broadcast.leftIndex, Broadcast.rightIndex, aPtrsAt]
          apply congrArg some; apply Tile.ext; intro ⟨ni, mi, _⟩
          dsimp only; refine Prod.ext rfl ?_
          rw [Nat.mod_eq_of_lt hAcol64, hkDiv, hkDivNext]; ring)
        (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      -- B_ptrs += (BM * stride_bm) % u64Mod
      apply StmtsStruct.assign_exact (v := bPtrsAt ((cur + BM) / BM))
        (by
          simp only [evalOp, BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq,
            not_false_eq_true, ne_eq, hbPU, hSbmU, Option.bind_eq_bind, Option.bind_some,
            Tile.scalar, Tile.bop, Tile.ptrAdd, NumericDType.mul, IntegralDType.mod,
            Broadcast.leftIndex, Broadcast.rightIndex, bPtrsAt]
          apply congrArg some; apply Tile.ext; intro ⟨_, mi, _⟩
          dsimp only; refine Prod.ext rfl ?_
          rw [Nat.mod_eq_of_lt hBcol64, hkDiv, hkDivNext]; ring)
        (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      -- m += BM (loop counter updated by forRangeDyn)
      apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg]; rfl⟩
        (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      intro _
      exact StmtsStruct.nil ⟨⟨k + 1, by dsimp only [Tile.scalar]; rw [hcurEq]; ring⟩,
        by simp [BlockState.setReg, hMU], by simp [BlockState.setReg, hSamU],
        by simp [BlockState.setReg, hSbmU], by simp [BlockState.setReg, hScnU],
        by simp [BlockState.setReg, hoffNU], by simp [BlockState.setReg, hoffMU],
        by simp [BlockState.setReg, hnMU], by simp [BlockState.setReg],
        by simp [BlockState.setReg], ⟨vAcc', by simp [BlockState.setReg]⟩⟩
    · -- Post-loop epilogue: acc = sum(acc, 1), C_ptrs, store
      intro _ u _ ⟨_, _, _, _, hScnF, hoffNF, _, hnMF, _, _, ⟨vAcc, hAccF⟩⟩ _ _ _
      apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, hAccF]; rfl⟩
        (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      intro vAccSum
      let cPtrsTile : Tile .ptr [BN, 1] :=
        ⟨fun i => (C, ((pid * BN + i.1.val) * scn) % u64Mod)⟩
      apply StmtsStruct.assign_exact (v := cPtrsTile)
        (by
          simp only [evalOp, BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq,
            not_false_eq_true, ne_eq, hoffNF, hScnF, Option.bind_eq_bind, Option.bind_some,
            Tile.scalar, Tile.bop, Tile.ptrAdd, NumericDType.mul, IntegralDType.mod,
            Broadcast.leftIndex, Broadcast.rightIndex, Region.cast, Nat.zero_add, offNTile, cPtrsTile])
        (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      apply StmtsStruct.store_ptr_mask
        ⟨_, by simp [evalOp, BlockState.setReg]; rfl⟩
        (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
        (masks := nMaskTile) (by simp [evalOp, BlockState.setReg, hnMF])
        (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
        (ptrs := cPtrsTile) (by simp [evalOp, BlockState.setReg])
        (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      · intro ⟨ni, _, _⟩ hact
        have hlt : pid * BN + ni.val < N := of_decide_eq_true hact
        have hlt64 : (pid * BN + ni.val) * scn < u64Mod :=
          lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hlt hscn) hC64
        exact ⟨rfl, ni, hlt, by dsimp only [cPtrsTile]; exact Nat.mod_eq_of_lt hlt64⟩
      · intro s' _ _ _ _ _
        apply StmtsStruct.nil_hit
        · intro a ⟨⟨hr, ni, hlt, ho⟩, hNotHit⟩
          apply hNotHit
          have hlt64 : (pid * BN + ni.val) * scn < u64Mod :=
            lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hlt hscn) hC64
          refine ⟨(ni, ⟨0, by decide⟩, PUnit.unit), decide_eq_true hlt, ?_⟩
          dsimp only [cPtrsTile]
          rw [Nat.mod_eq_of_lt hlt64]
          exact Prod.ext hr.symm ho.symm
        · trivial

/-- Structural opaque-FP whole-grid theorem for `matrix_vector_multip`
    (`MatrixVectorMultip.Kernels.bodyKernel`).
    Host launcher `mv` (`matrix_vector_multip.py:136-154`) checks `N < 2^63` and `M < 2^63`,
    allocates `out = torch.empty((N,))`, launches `(triton.cdiv(N, BLOCK_N),)`, and passes
    `stride_an = M`, `stride_am = 1`, `stride_bm = 1`, `stride_cn = 1`.
    The theorem states the explicit `uint64` non-wrapping bounds required for active address
    formation (`N, san, sam, sbm, scn < 2^64`, `M + BM ≤ 2^64`, `G, BN, BM ≤ 2^64`,
    `N * san ≤ 2^64`, `BM * sam < 2^64`, `BM * sbm < 2^64`, `N * scn ≤ 2^64`) and requires
    `0 < BN`, `0 < BM`, `0 < scn` plus initial scalar registers `"N"`, `"M"`, `"stride_an"`,
    `"stride_am"`, `"stride_bm"`, `"stride_cn"`. -/
theorem matrixVectorMultip_structural
    (A B C : RegionName) (N M san sam sbm scn BN BM G : Nat)
    (hBN : 0 < BN) (hBM : 0 < BM) (hscn : 0 < scn)
    (hN64 : N < u64Mod) (hM64 : M + BM ≤ u64Mod)
    (hG64 : G ≤ u64Mod) (hBN64 : BN ≤ u64Mod) (hBM64 : BM ≤ u64Mod)
    (hsan64 : san < u64Mod) (hsam64 : sam < u64Mod) (hsbm64 : sbm < u64Mod) (hscn64 : scn < u64Mod)
    (hArow64 : N * san ≤ u64Mod) (hAcol64 : BM * sam < u64Mod)
    (hBcol64 : BM * sbm < u64Mod) (hC64 : N * scn ≤ u64Mod)
    (s : BlockState)
    (hrN : s.regs .int [] "N" = some (Tile.scalar (N : Int)))
    (hrM : s.regs .int [] "M" = some (Tile.scalar (M : Int)))
    (hrSan : s.regs .int [] "stride_an" = some (Tile.scalar (san : Int)))
    (hrSam : s.regs .int [] "stride_am" = some (Tile.scalar (sam : Int)))
    (hrSbm : s.regs .int [] "stride_bm" = some (Tile.scalar (sbm : Int)))
    (hrScn : s.regs .int [] "stride_cn" = some (Tile.scalar (scn : Int))) :
    GridStructural
      (VeriTile.Bench.Repairs.MatrixVectorMultip.Kernels.bodyKernel A B C BN BM)
      ⟨[G]⟩ s
      (matrixVectorMultipWrites C N scn BN G)
      (matrixVectorMultipReadDom A B N M san sam sbm BN BM G) ∧
    (∀ idx a, matrixVectorMultipWrites C N scn BN G idx a → a.1 = C ∧ a.2 < N * scn) := by
  refine ⟨?_, matrixVectorMultip_foot_inBounds C N scn BN G hscn⟩
  have halg := matrixVectorMultip_toAlgorithm_ok A B C BN BM
  apply mkGridStructural _ ⟨[G]⟩ s halg
  · intro st idx hregs _
    have hReg0 : ∀ nm (v : Tile .int []), s.regs .int [] nm = some v →
        (st.withGridIndex idx).regs .int [] nm = some v := by
      intro nm v hv; simpa [BlockState.withGridIndex, hregs] using hv
    exact matrixVectorMultip_stmtsStruct A B C N M san sam sbm scn BN BM G
      hBN hBM hscn hN64 hM64 hG64 hBN64 hBM64 hsan64 hsam64 hsbm64 hscn64
      hArow64 hAcol64 hBcol64 hC64 idx (st.withGridIndex idx) rfl
      (hReg0 "N" _ hrN) (hReg0 "M" _ hrM) (hReg0 "stride_an" _ hrSan)
      (hReg0 "stride_am" _ hrSam) (hReg0 "stride_bm" _ hrSbm) (hReg0 "stride_cn" _ hrScn)
  · intro i j hne a ⟨_, ni1, _, ho1⟩ ⟨_, ni2, _, ho2⟩
    have hEq : (i.toPids 0 * BN + ni1.val) * scn = (j.toPids 0 * BN + ni2.val) * scn :=
      ho1.symm.trans ho2
    have hrow : i.toPids 0 * BN + ni1.val = j.toPids 0 * BN + ni2.val :=
      Nat.eq_of_mul_eq_mul_right hscn hEq
    exact gridIndex1D_ne_pid0 hne (row_col_injective ni1.isLt ni2.isLt hrow)

/-- Structural opaque-FP whole-grid theorem for `MatrixVectorMultip.Kernels.fromParameters p`
    (no pre-bound scalar register hypotheses on `s` needed: `withScalarArguments` binds all 6). -/
theorem matrixVectorMultip_fromParameters_structural
    (p : VeriTile.Bench.TritonBenchG.MatrixVectorMultip.Typed.Parameters) (G : Nat)
    (hBN : 0 < p.blockRows) (hBM : 0 < p.blockColumns) (hscn : 0 < p.strideOut)
    (hN64 : p.rows < u64Mod) (hM64 : p.columns + p.blockColumns ≤ u64Mod)
    (hG64 : G ≤ u64Mod) (hBN64 : p.blockRows ≤ u64Mod) (hBM64 : p.blockColumns ≤ u64Mod)
    (hsan64 : p.strideRow < u64Mod) (hsam64 : p.strideColumn < u64Mod)
    (hsbm64 : p.strideVector < u64Mod) (hscn64 : p.strideOut < u64Mod)
    (hArow64 : p.rows * p.strideRow ≤ u64Mod) (hAcol64 : p.blockColumns * p.strideColumn < u64Mod)
    (hBcol64 : p.blockColumns * p.strideVector < u64Mod) (hC64 : p.rows * p.strideOut ≤ u64Mod)
    (s : BlockState) :
    GridStructural
      (VeriTile.Bench.Repairs.MatrixVectorMultip.Kernels.fromParameters p)
      ⟨[G]⟩ s
      (matrixVectorMultipWrites p.out p.rows p.strideOut p.blockRows G)
      (matrixVectorMultipReadDom p.a p.b p.rows p.columns p.strideRow p.strideColumn p.strideVector
        p.blockRows p.blockColumns G) ∧
    (∀ idx a, matrixVectorMultipWrites p.out p.rows p.strideOut p.blockRows G idx a →
      a.1 = p.out ∧ a.2 < p.rows * p.strideOut) := by
  refine ⟨?_, matrixVectorMultip_foot_inBounds p.out p.rows p.strideOut p.blockRows G hscn⟩
  have halg := matrixVectorMultip_fromParameters_toAlgorithm_ok p
  apply mkGridStructural _ ⟨[G]⟩ s halg
  · intro st idx _ _
    have hBodyEq : (VeriTile.Bench.Repairs.MatrixVectorMultip.Kernels.fromParameters p).toAlgKernel.body =
        [Stmt.assign .int [] "N" (.constInt p.rows),
         Stmt.assign .int [] "M" (.constInt p.columns),
         Stmt.assign .int [] "stride_an" (.constInt p.strideRow),
         Stmt.assign .int [] "stride_am" (.constInt p.strideColumn),
         Stmt.assign .int [] "stride_bm" (.constInt p.strideVector),
         Stmt.assign .int [] "stride_cn" (.constInt p.strideOut)] ++
        (VeriTile.Bench.Repairs.MatrixVectorMultip.Kernels.bodyKernel p.a p.b p.out
          p.blockRows p.blockColumns).toAlgKernel.body := rfl
    rw [hBodyEq]
    apply StmtsStruct.assign_exact (v := Tile.scalar (p.rows : Int))
      (by simp [evalOp, Tile.scalar]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    apply StmtsStruct.assign_exact (v := Tile.scalar (p.columns : Int))
      (by simp [evalOp, Tile.scalar]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    apply StmtsStruct.assign_exact (v := Tile.scalar (p.strideRow : Int))
      (by simp [evalOp, Tile.scalar]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    apply StmtsStruct.assign_exact (v := Tile.scalar (p.strideColumn : Int))
      (by simp [evalOp, Tile.scalar]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    apply StmtsStruct.assign_exact (v := Tile.scalar (p.strideVector : Int))
      (by simp [evalOp, Tile.scalar]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    apply StmtsStruct.assign_exact (v := Tile.scalar (p.strideOut : Int))
      (by simp [evalOp, Tile.scalar]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    exact matrixVectorMultip_stmtsStruct p.a p.b p.out p.rows p.columns p.strideRow
      p.strideColumn p.strideVector p.strideOut p.blockRows p.blockColumns G
      hBN hBM hscn hN64 hM64 hG64 hBN64 hBM64 hsan64 hsam64 hsbm64 hscn64
      hArow64 hAcol64 hBcol64 hC64 idx _ rfl
      (by simp [BlockState.setReg]) (by simp [BlockState.setReg])
      (by simp [BlockState.setReg]) (by simp [BlockState.setReg])
      (by simp [BlockState.setReg]) (by simp [BlockState.setReg])
  · intro i j hne a ⟨_, ni1, _, ho1⟩ ⟨_, ni2, _, ho2⟩
    have hEq : (i.toPids 0 * p.blockRows + ni1.val) * p.strideOut =
        (j.toPids 0 * p.blockRows + ni2.val) * p.strideOut := ho1.symm.trans ho2
    have hrow : i.toPids 0 * p.blockRows + ni1.val = j.toPids 0 * p.blockRows + ni2.val :=
      Nat.eq_of_mul_eq_mul_right hscn hEq
    exact gridIndex1D_ne_pid0 hne (row_col_injective ni1.isLt ni2.isLt hrow)

/-- Structural opaque-FP whole-grid corollary for `MatrixVectorMultip.Kernels.source`. -/
theorem matrixVectorMultip_source_structural
    (N M BN BM G : Nat)
    (hBN : 0 < BN) (hBM : 0 < BM)
    (hN64 : N < u64Mod) (hM64 : M + BM ≤ u64Mod)
    (hG64 : G ≤ u64Mod) (hBN64 : BN ≤ u64Mod) (hBM64 : BM < u64Mod)
    (hNM64 : N * M ≤ u64Mod) (s : BlockState) :
    GridStructural
      (VeriTile.Bench.Repairs.MatrixVectorMultip.Kernels.source N M BN BM)
      ⟨[G]⟩ s
      (matrixVectorMultipWrites "C" N 1 BN G)
      (matrixVectorMultipReadDom "A" "B" N M M 1 1 BN BM G) ∧
    (∀ idx a, matrixVectorMultipWrites "C" N 1 BN G idx a → a.1 = "C" ∧ a.2 < N * 1) :=
  matrixVectorMultip_fromParameters_structural
    (VeriTile.Bench.Repairs.MatrixVectorMultip.Kernels.parameters N M BN BM) G
    hBN hBM Nat.zero_lt_one hN64 hM64 hG64 hBN64 (Nat.le_of_lt hBM64)
    (show M < u64Mod by omega) (show 1 < u64Mod by decide) (show 1 < u64Mod by decide)
    (show 1 < u64Mod by decide) hNM64 (show BM * 1 < u64Mod by simpa using hBM64)
    (show BM * 1 < u64Mod by simpa using hBM64) (show N * 1 ≤ u64Mod by simpa using Nat.le_of_lt hN64) s

/-! ## Row 9: `rms_rbe_matmul` (`RmsRbeMatmul.TypedSource.rbeKernel`) -/

/-- Number of K-blocks `K // BK + (K % BK != 0) = cdiv(K, BK)` in `rms_rbe_matmul`. -/
def rbeNumN (K BK : Nat) : Nat := (K + BK - 1) / BK

private theorem rbeNumN_eq {K BK : Nat} (hBK : 0 < BK) :
    K / BK + (if K % BK ≠ 0 then 1 else 0) = rbeNumN K BK := by
  dsimp only [rbeNumN]
  by_cases hmod : K % BK = 0
  · rw [if_neg (not_not.mpr hmod), Nat.add_zero]
    have hdiv := Nat.div_add_mod K BK
    rw [hmod, Nat.add_zero] at hdiv
    by_cases hK : K = 0
    · subst hK
      rw [Nat.zero_div, Nat.zero_add, Nat.div_eq_of_lt (by omega : BK - 1 < BK)]
    · have hq : 0 < K / BK := by
        by_contra h0; simp only [Nat.not_lt, Nat.le_zero] at h0; rw [h0, Nat.mul_zero] at hdiv; exact hK hdiv.symm
      have hKge : BK ≤ K := by
        have := Nat.mul_le_mul_left BK hq
        rw [Nat.mul_one, hdiv] at this; exact this
      have h1 : K + BK - 1 = BK * (K / BK) + (BK - 1) := by omega
      rw [h1, Nat.mul_add_div hBK, Nat.div_eq_of_lt (by omega : BK - 1 < BK), Nat.add_zero]
  · rw [if_pos hmod]
    have hdiv := Nat.div_add_mod K BK
    have hlt := Nat.mod_lt K hBK
    have h1 : K + BK - 1 = BK * (K / BK + 1) + (K % BK - 1) := by
      rw [Nat.mul_add, Nat.mul_one]; omega
    rw [h1, Nat.mul_add_div hBK, Nat.div_eq_of_lt (by omega : K % BK - 1 < BK), Nat.add_zero]

/-- Exact `toAlgorithm?` projection for `RmsRbeMatmul.TypedSource.rbeKernel`
    (erases both `tl.debug_barrier()` markers to no-op `Stmt.ifThen (Op.constBool false) []`). -/
theorem rmsRbeMatmul_toAlgorithm_ok
    (dtype : FloatDType) (x_ptr out_ptr : RegionName)
    (M K sxb sxm sxn sob som son : Nat) (stp : Int) (theta : ℝ) (BM BK : Nat) :
    (VeriTile.Bench.Repairs.RmsRbeMatmul.TypedSource.rbeKernel dtype x_ptr out_ptr
      M K sxb sxm sxn sob som son stp theta BM BK).toAlgorithm? =
    Except.ok (VeriTile.Bench.Repairs.RmsRbeMatmul.TypedSource.rbeKernel dtype x_ptr out_ptr
      M K sxb sxm sxn sob som son stp theta BM BK).toAlgKernel := by
  apply toAlgorithm?_eq_ok_toAlgKernel
  exact ⟨_, by
    simp only [VeriTile.Bench.Repairs.RmsRbeMatmul.TypedSource.rbeKernel,
      ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
      ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType,
      Except.bind, bind, ↓reduceIte]; rfl⟩

/-- Owned output write footprint for `rms_rbe_matmul` on 2D grid `⟨[B, G1]⟩`:
    both even (`out_real`) and odd (`out_imag`) rotary output lanes in `out_ptr`. -/
def rmsRbeMatmulWrites (out_ptr : RegionName)
    (M K sob som son BM BK B G1 : Nat) (idx : GridIndex ⟨[B, G1]⟩) : WriteFootprint :=
  let numN := rbeNumN K BK
  let pb := idx.toPids 0
  let pm := idx.toPids 1 / numN
  let pn := idx.toPids 1 % numN
  fun a =>
    a.1 = out_ptr ∧
      ∃ (mi : Fin BM) (ni : Fin (BK / 2)),
        pm * BM + mi.val < M ∧
        ((pn * BK + ni.val * 2 < K ∧
          a.2 = pb * sob + som * (pm * BM + mi.val) + son * (pn * BK + ni.val * 2)) ∨
         (1 + (pn * BK + ni.val * 2) < K ∧
          a.2 = pb * sob + som * (pm * BM + mi.val) + son * (pn * BK + ni.val * 2) + son))

/-- Tight per-program read domain for `rms_rbe_matmul` on 2D grid `⟨[B, G1]⟩`:
    exact even (`real`) and odd (`imag`) input lanes in `x_ptr` for this `(pid_batch, pid_m, pid_n)` tile. -/
def rmsRbeMatmulReadDom (x_ptr : RegionName)
    (M K sxb sxm sxn BM BK B G1 : Nat) (idx : GridIndex ⟨[B, G1]⟩) : WriteFootprint :=
  let numN := rbeNumN K BK
  let pb := idx.toPids 0
  let pm := idx.toPids 1 / numN
  let pn := idx.toPids 1 % numN
  fun a =>
    a.1 = x_ptr ∧
      ∃ (mi : Fin BM) (ni : Fin (BK / 2)),
        pm * BM + mi.val < M ∧
        ((pn * BK + ni.val * 2 < K ∧
          a.2 = pb * sxb + sxm * (pm * BM + mi.val) + sxn * (pn * BK + ni.val * 2)) ∨
         (1 + (pn * BK + ni.val * 2) < K ∧
          a.2 = pb * sxb + sxm * (pm * BM + mi.val) + sxn * (pn * BK + ni.val * 2) + sxn))

/-- Per-kernel in-bounds write theorem for `rms_rbe_matmul`:
    every written cell lies inside the wrapper-allocated `(B, M, K)` output tensor extent
    `B * sob` under stride separation `0 < son`, `K * son ≤ som`, `M * som ≤ sob`. -/
theorem rmsRbeMatmul_foot_inBounds
    (out_ptr : RegionName) (M K sob som son BM BK B G1 : Nat)
    (hson : 0 < son) (hsom : K * son ≤ som) (hsob : M * som ≤ sob)
    (idx : GridIndex ⟨[B, G1]⟩) (a : RegionName × Nat)
    (h : rmsRbeMatmulWrites out_ptr M K sob som son BM BK B G1 idx a) :
    a.1 = out_ptr ∧ a.2 < B * sob := by
  rcases h with ⟨hr, mi, ni, hm, hcol⟩
  refine ⟨hr, ?_⟩
  have hpb : idx.toPids 0 < B := gridIndex2D_pid0_lt idx
  rcases hcol with ⟨hk, ho⟩ | ⟨hk, ho⟩
  · rw [ho]
    have hc : son * ((idx.toPids 1 % rbeNumN K BK) * BK + ni.val * 2) < som := by
      have h1 := Nat.mul_lt_mul_of_pos_left hk hson
      rw [Nat.mul_comm son K] at h1
      exact lt_of_lt_of_le h1 hsom
    have hrm : som * ((idx.toPids 1 / rbeNumN K BK) * BM + mi.val) +
        son * ((idx.toPids 1 % rbeNumN K BK) * BK + ni.val * 2) < sob := by
      have hlt := row_col_lt_mul hm hc
      rw [Nat.mul_comm _ som] at hlt
      exact lt_of_lt_of_le hlt hsob
    rw [Nat.add_assoc]
    exact row_col_lt_mul hpb hrm
  · rw [ho]
    have hcolEq : son * ((idx.toPids 1 % rbeNumN K BK) * BK + ni.val * 2) + son =
        son * (1 + ((idx.toPids 1 % rbeNumN K BK) * BK + ni.val * 2)) := by ring
    have hc : son * ((idx.toPids 1 % rbeNumN K BK) * BK + ni.val * 2) + son < som := by
      rw [hcolEq]
      have h1 := Nat.mul_lt_mul_of_pos_left hk hson
      rw [Nat.mul_comm son K] at h1
      exact lt_of_lt_of_le h1 hsom
    have hrm : som * ((idx.toPids 1 / rbeNumN K BK) * BM + mi.val) +
        (son * ((idx.toPids 1 % rbeNumN K BK) * BK + ni.val * 2) + son) < sob := by
      have hlt := row_col_lt_mul hm hc
      rw [Nat.mul_comm _ som] at hlt
      exact lt_of_lt_of_le hlt hsob
    have hassoc : idx.toPids 0 * sob + som * ((idx.toPids 1 / rbeNumN K BK) * BM + mi.val) +
        son * ((idx.toPids 1 % rbeNumN K BK) * BK + ni.val * 2) + son =
        idx.toPids 0 * sob + (som * ((idx.toPids 1 / rbeNumN K BK) * BM + mi.val) +
        (son * ((idx.toPids 1 % rbeNumN K BK) * BK + ni.val * 2) + son)) := by ring
    rw [hassoc]
    exact row_col_lt_mul hpb hrm

/-- Structural opaque-FP whole-grid theorem for `rms_rbe_matmul`
    (`RmsRbeMatmul.TypedSource.rbeKernel`), covering arbitrary `dtype : FloatDType`,
    both `tl.debug_barrier()` markers, and the inlined `get_freq_multi_tokens` helper.
    Requires positive dimensions/blocks (`0 < M, K, BM, BK`), even `BLOCK_SIZE_K`
    (`BK % 2 = 0`, matching power-of-two Triton block sizes so `2 * ni + 1 < BK`),
    and separated 3D output strides (`0 < son`, `K * son ≤ som`, `M * som ≤ sob`,
    satisfied by contiguous `(B, M, K)` tensors with `sob = M * K, som = K, son = 1`).
    Region-model note: `x_ptr` and `out_ptr` are separate `RegionName` parameters;
    in-place aliasing (`x_ptr = out_ptr`) is not excluded by `rbeKernel` itself and
    still preserves disjointness across distinct `(pid_batch, pid)` programs. -/
theorem rmsRbeMatmul_structural
    (dtype : FloatDType) (x_ptr out_ptr : RegionName)
    (M K sxb sxm sxn sob som son : Nat) (stp : Int) (theta : ℝ) (BM BK B G1 : Nat)
    (hM : 0 < M) (hK : 0 < K) (hBM : 0 < BM) (hBK : 0 < BK) (hBKEven : BK % 2 = 0)
    (hson : 0 < son) (hsom : K * son ≤ som) (hsob : M * som ≤ sob)
    (s : BlockState) :
    GridStructural
      (VeriTile.Bench.Repairs.RmsRbeMatmul.TypedSource.rbeKernel dtype x_ptr out_ptr
        M K sxb sxm sxn sob som son stp theta BM BK)
      ⟨[B, G1]⟩ s
      (rmsRbeMatmulWrites out_ptr M K sob som son BM BK B G1)
      (rmsRbeMatmulReadDom x_ptr M K sxb sxm sxn BM BK B G1) ∧
    (∀ idx a, rmsRbeMatmulWrites out_ptr M K sob som son BM BK B G1 idx a →
      a.1 = out_ptr ∧ a.2 < B * sob) := by
  have _ := hM
  have _ := hBM
  refine ⟨?_, rmsRbeMatmul_foot_inBounds out_ptr M K sob som son BM BK B G1 hson hsom hsob⟩
  have halg := rmsRbeMatmul_toAlgorithm_ok dtype x_ptr out_ptr M K sxb sxm sxn sob som son stp theta BM BK
  have hNumNPos : 0 < rbeNumN K BK := cdiv_pos hK hBK
  have hNumNNe : rbeNumN K BK ≠ 0 := by omega
  apply mkGridStructural _ ⟨[B, G1]⟩ s halg
  · intro st idx _ _
    set R := rmsRbeMatmulReadDom x_ptr M K sxb sxm sxn BM BK B G1 idx
    set W := rmsRbeMatmulWrites out_ptr M K sob som son BM BK B G1 idx
    set s0 := st.withGridIndex idx
    let numN := rbeNumN K BK
    let pb := idx.toPids 0
    let pid := idx.toPids 1
    let pm := pid / numN
    let pn := pid % numN
    have hpid0 : s0.pids 0 = pb := rfl
    have hpid1 : s0.pids 1 = pid := rfl
    simp only [VeriTile.Bench.Repairs.RmsRbeMatmul.TypedSource.rbeKernel,
      ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
      ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
      ComputeDType.eraseDType, Except.bind, bind, ↓reduceIte]
    -- 9 scalar casts: M, K, sxb, sxm, sxn, sob, som, son, start_token_position
    apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt])); intro _
    apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt])); intro _
    apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt])); intro _
    apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt])); intro _
    apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt])); intro _
    apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt])); intro _
    apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt])); intro _
    apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt])); intro _
    apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt])); intro _
    -- pid_batch, pid
    apply StmtsStruct.assign_exact (v := Tile.scalar (pb : Int))
      (by simp [evalOp, BlockState.setReg, Tile.scalar, hpid0])
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    apply StmtsStruct.assign_exact (v := Tile.scalar (pid : Int))
      (by simp [evalOp, BlockState.setReg, Tile.scalar, hpid1])
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    -- Helper: divisor expression evaluates to numN
    let divOp : Op .int [] :=
      Op.add NumericDType.int Broadcast.nil
        (Op.truncDiv Broadcast.nil (Op.constNat K).castNatToInt (Op.constInt (Int.ofNat BK)))
        (Op.ne ComparableDType.int Broadcast.nil
          (Op.tritonMod IntegralDType.int Broadcast.nil
            (Op.constNat K).castNatToInt (Op.constNat BK).castNatToInt)
          (Op.constInt 0)).boolToInt
    have hDivEval : ∀ u : BlockState, evalOp divOp u = some (Tile.scalar (numN : Int)) := by
      intro u
      have hq : evalOp (Op.truncDiv Broadcast.nil (Op.constNat K).castNatToInt (Op.constInt (Int.ofNat BK))) u =
          some (Tile.scalar ((K / BK : Nat) : Int)) := by
        rw [eval_truncDiv_of_eq Broadcast.nil _ _ u (Tile.scalar (K : Int)) (Tile.scalar (BK : Int))
          (by simp [evalOp, Tile.scalar]) (by simp [evalOp, Tile.scalar])]
        rfl
      have hr : evalOp (Op.tritonMod IntegralDType.int Broadcast.nil
            (Op.constNat K).castNatToInt (Op.constNat BK).castNatToInt) u =
          some (Tile.scalar ((K % BK : Nat) : Int)) :=
        evalOp_tritonMod_int_scalar (x := (K : Int)) (y := (BK : Int))
          (by simp [evalOp, Tile.scalar]) (by simp [evalOp, Tile.scalar])
      have hne : evalOp (Op.ne ComparableDType.int Broadcast.nil
            (Op.tritonMod IntegralDType.int Broadcast.nil
              (Op.constNat K).castNatToInt (Op.constNat BK).castNatToInt)
            (Op.constInt 0)).boolToInt u =
          some (Tile.scalar (if K % BK ≠ 0 then (1 : Int) else 0)) := by
        rw [eval_boolToInt]
        simp only [evalOp, hr, Option.bind_eq_bind, Option.bind_some, pure, Option.pure_def,
          Tile.scalar, Tile.cop, ComparableDType.ne]
        apply congrArg some; apply Tile.ext; intro _
        by_cases hm : K % BK = 0
        · simp [hm]
        · have hneI : ((K % BK : Nat) : Int) ≠ 0 := by omega
          simp only [hm, ne_eq, not_false_eq_true, ↓reduceIte, Int.ofNat_eq_natCast, hneI, decide_true]
      simp only [divOp, evalOp, hq, hne, Option.bind_eq_bind, Option.bind_some,
        Tile.scalar, Tile.bop, NumericDType.add]
      apply congrArg some; apply Tile.ext; intro _
      dsimp only
      have heq := rbeNumN_eq (K := K) hBK
      by_cases hm : K % BK = 0
      · simp only [hm, ne_eq, not_true_eq_false, ↓reduceIte, Int.add_zero] at heq ⊢
        exact congrArg Int.ofNat heq
      · simp only [hm, ne_eq, not_false_eq_true, ↓reduceIte] at heq ⊢
        dsimp only [numN]
        rw [← Int.natCast_one, ← Int.natCast_add]
        exact congrArg Int.ofNat heq
    have hDivReq : ∀ u : BlockState,
        evalOp ((Op.ne ComparableDType.int Broadcast.nil divOp (Op.constInt 0)).intRequire divOp) u =
        some (Tile.scalar (numN : Int)) := by
      intro u
      simp only [evalOp, hDivEval u, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Tile.cop,
        ComparableDType.ne, TileShape.allIndices, List.all_cons, List.all_nil, Bool.and_true,
        Int.ofNat_eq_natCast]
      simp [numN, hNumNNe]
    have hDivSafe : ∀ u : BlockState, Op.SafeAt (fun _ => 0) u divOp := by
      intro u; simp [divOp, Op.tritonMod, Op.truncMod, Op.truncDiv, Op.boolToInt, Op.SafeAt]
    -- pid_m, pid_n
    apply StmtsStruct.assign_exact (v := Tile.scalar (pm : Int))
      (by
        rw [eval_truncDiv_of_eq Broadcast.nil _ _ _ (Tile.scalar (pid : Int)) (Tile.scalar (numN : Int))
          (by simp [evalOp, BlockState.setReg, Tile.scalar]) (hDivReq _)]
        rfl)
      (op_readsWithin_of_safeAt_zero (by simp [Op.truncDiv, Op.SafeAt, hDivSafe]))
    apply StmtsStruct.assign_exact (v := Tile.scalar (pn : Int))
      (by
        rw [eval_truncMod_of_eq Broadcast.nil _ _ _ (Tile.scalar (pid : Int)) (Tile.scalar (numN : Int))
          (by simp [evalOp, BlockState.setReg, Tile.scalar]) (hDivReq _)]
        rfl)
      (op_readsWithin_of_safeAt_zero (by simp [Op.truncMod, Op.truncDiv, Op.SafeAt, hDivSafe]))
    -- offs_m, offs_n
    let omTile : Tile .int [BM] := ⟨fun i => ((pm * BM + i.1.val : Nat) : Int)⟩
    let onTile : Tile .int [BK / 2] := ⟨fun i => ((pn * BK + i.1.val * 2 : Nat) : Int)⟩
    apply StmtsStruct.assign_exact (v := omTile)
      (by
        simp only [evalOp, BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq,
          not_false_eq_true, ne_eq, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Tile.vec,
          Tile.bop, NumericDType.add, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, omTile]
        apply congrArg some; apply Tile.ext; intro ⟨mi, _⟩; dsimp only; simp only [Int.ofNat_eq_natCast]; push_cast; ring)
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    apply StmtsStruct.assign_exact (v := onTile)
      (by
        simp only [evalOp, BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq,
          not_false_eq_true, ne_eq, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Tile.vec,
          Tile.bop, NumericDType.add, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, onTile]
        apply congrArg some; apply Tile.ext; intro ⟨ni, _⟩; dsimp only; simp only [Int.ofNat_eq_natCast]; push_cast; ring)
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    -- x_ptrs
    let xPtrsTile : Tile .ptr [BM, BK / 2] :=
      ⟨fun i => (x_ptr, pb * sxb + sxm * (pm * BM + i.1.val) + sxn * (pn * BK + i.2.1.val * 2))⟩
    apply StmtsStruct.assign_exact (v := xPtrsTile)
      (by
        simp only [evalOp, eval_ed1D_0_ofNat, eval_ed1D_1_ofNat, eval_ed1D_0_mk, eval_ed1D_1_mk,
          BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq,
          Option.bind_eq_bind, Option.bind_some, Tile.scalar, Tile.bop, Tile.expandDim, Tile.ptrAdd,
          NumericDType.add, NumericDType.mul, dropInsertedIndex_1D_0_mk, dropInsertedIndex_1D_1_mk,
          Broadcast.leftIndex, Broadcast.rightIndex, castTile_self, omTile, onTile, xPtrsTile]
        apply congrArg some; apply Tile.ext; intro ⟨mi, ni, _⟩
        dsimp only; refine Prod.ext rfl ?_
        simp only [Nat.zero_add, Int.ofNat_eq_natCast]
        rw [← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_mul,
            ← Int.natCast_add, ← Int.natCast_add, Int.toNat_natCast])
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    -- x_real_mask, load real
    let realMaskTile : Tile .bool [BM, BK / 2] :=
      ⟨fun i => decide (pm * BM + i.1.val < M) && decide (pn * BK + i.2.1.val * 2 < K)⟩
    apply StmtsStruct.assign_exact (v := realMaskTile)
      (by
        simp only [evalOp, eval_ed1D_0_ofNat, eval_ed1D_1_ofNat, eval_ed1D_0_mk, eval_ed1D_1_mk,
          BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq,
          Option.bind_eq_bind, Option.bind_some, Tile.scalar, Tile.bop, Tile.cop, Tile.expandDim,
          ComparableDType.lt, dropInsertedIndex_1D_0_mk, dropInsertedIndex_1D_1_mk,
          Broadcast.leftIndex, Broadcast.rightIndex, castTile_self, omTile, onTile, realMaskTile]
        apply congrArg some; apply Tile.ext; intro ⟨mi, ni, _⟩
        dsimp only; congr 1 <;> exact decide_eq_decide.mpr (by
          simp only [Int.ofNat_eq_natCast, ← Int.natCast_mul, ← Int.natCast_add]; exact Int.ofNat_lt))
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg]; rfl⟩
      (by
        apply op_readsWithin_load_ptr_maskOther
          (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
          (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
          (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
        intro ptrs hptrs ⟨mi, ni, _⟩ ⟨ms, hms, hact⟩
        have hP : ptrs = xPtrsTile :=
          Option.some.inj (hptrs.symm.trans (by simp [evalOp, BlockState.setReg]))
        have hM : ms = realMaskTile :=
          Option.some.inj (hms.symm.trans (by simp [evalOp, BlockState.setReg]))
        subst hP; subst hM
        simp only [realMaskTile, Bool.and_eq_true] at hact
        exact ⟨rfl, mi, ni, of_decide_eq_true hact.1, Or.inl ⟨of_decide_eq_true hact.2, rfl⟩⟩)
    intro vReal
    -- x_imag_mask, load imag
    let imagMaskTile : Tile .bool [BM, BK / 2] :=
      ⟨fun i => decide (pm * BM + i.1.val < M) && decide (1 + (pn * BK + i.2.1.val * 2) < K)⟩
    apply StmtsStruct.assign_exact (v := imagMaskTile)
      (by
        simp only [evalOp, eval_ed1D_0_ofNat, eval_ed1D_1_ofNat, eval_ed1D_0_mk, eval_ed1D_1_mk,
          BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq,
          Option.bind_eq_bind, Option.bind_some, Tile.scalar, Tile.bop, Tile.cop, Tile.expandDim,
          NumericDType.add, ComparableDType.lt, dropInsertedIndex_1D_0_mk, dropInsertedIndex_1D_1_mk,
          Broadcast.leftIndex, Broadcast.rightIndex, castTile_self, omTile, onTile, imagMaskTile]
        apply congrArg some; apply Tile.ext; intro ⟨mi, ni, _⟩
        dsimp only; congr 1
        · exact decide_eq_decide.mpr (by
            simp only [Int.ofNat_eq_natCast, ← Int.natCast_mul, ← Int.natCast_add]; exact Int.ofNat_lt)
        · exact decide_eq_decide.mpr (by
            simp only [Int.ofNat_eq_natCast, ← Int.natCast_mul, ← Int.natCast_add]; exact Int.ofNat_lt))
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg]; rfl⟩
      (by
        apply op_readsWithin_load_ptr_maskOther
          (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
          (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
          (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
        intro ptrs hptrs ⟨mi, ni, _⟩ ⟨ms, hms, hact⟩
        have hP : ptrs = ⟨fun i => (x_ptr, (xPtrsTile.data i).2 + sxn)⟩ :=
          Option.some.inj (hptrs.symm.trans (by
            simp [evalOp, BlockState.setReg, Tile.ptrAdd, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex, xPtrsTile]))
        have hM : ms = imagMaskTile :=
          Option.some.inj (hms.symm.trans (by simp [evalOp, BlockState.setReg]))
        subst hP; subst hM
        simp only [imagMaskTile, Bool.and_eq_true] at hact
        exact ⟨rfl, mi, ni, of_decide_eq_true hact.1, Or.inr ⟨of_decide_eq_true hact.2, rfl⟩⟩)
    intro vImag
    -- debug_barrier 1
    apply StmtsStruct.debug_barrier
    -- start_block, __veritile_statement_jit_0, __veritile_statement_jit_1
    apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt])); intro _
    apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt])); intro vJ0
    apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt])); intro vJ1
    -- jit_3 = jit_0 % 128
    apply StmtsStruct.assign_opaque
      ⟨_, by
        rw [eval_truncMod_of_eq Broadcast.scalarR _ _ _ vJ0 (Tile.scalar (128 : Int))
          (by simp [evalOp, BlockState.setReg])
          (by simp [evalOp, Tile.scalar, Tile.cop, ComparableDType.ne, TileShape.allIndices])]⟩
      (op_readsWithin_of_safeAt_zero (by simp [Op.truncMod, Op.truncDiv, Op.SafeAt]))
    intro _
    -- jit_3 = jit_3 / 128.0, pow, div, cos, sin, cos, sin, out_real, out_imag
    apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt])); intro _
    apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt])); intro _
    apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg, Option.bind_some]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt])); intro _
    apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt])); intro _
    apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt])); intro _
    apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt])); intro _
    apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt])); intro _
    apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt])); intro _
    apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt])); intro _
    -- debug_barrier 2
    apply StmtsStruct.debug_barrier
    -- out_ptrs
    let outPtrsTile : Tile .ptr [BM, BK / 2] :=
      ⟨fun i => (out_ptr, pb * sob + som * (pm * BM + i.1.val) + son * (pn * BK + i.2.1.val * 2))⟩
    apply StmtsStruct.assign_exact (v := outPtrsTile)
      (by
        simp only [evalOp, eval_ed1D_0_ofNat, eval_ed1D_1_ofNat, eval_ed1D_0_mk, eval_ed1D_1_mk,
          BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq,
          Option.bind_eq_bind, Option.bind_some, Tile.scalar, Tile.bop, Tile.expandDim, Tile.ptrAdd,
          NumericDType.add, NumericDType.mul, dropInsertedIndex_1D_0_mk, dropInsertedIndex_1D_1_mk,
          Broadcast.leftIndex, Broadcast.rightIndex, castTile_self, omTile, onTile, outPtrsTile]
        apply congrArg some; apply Tile.ext; intro ⟨mi, ni, _⟩
        dsimp only; refine Prod.ext rfl ?_
        simp only [Nat.zero_add, Int.ofNat_eq_natCast]
        rw [← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_mul,
            ← Int.natCast_add, ← Int.natCast_add, Int.toNat_natCast])
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    -- out_real_mask, store out_real
    apply StmtsStruct.assign_exact (v := realMaskTile)
      (by
        simp only [evalOp, eval_ed1D_0_ofNat, eval_ed1D_1_ofNat, eval_ed1D_0_mk, eval_ed1D_1_mk,
          BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq,
          Option.bind_eq_bind, Option.bind_some, Tile.scalar, Tile.bop, Tile.cop, Tile.expandDim,
          ComparableDType.lt, dropInsertedIndex_1D_0_mk, dropInsertedIndex_1D_1_mk,
          Broadcast.leftIndex, Broadcast.rightIndex, castTile_self, omTile, onTile, realMaskTile]
        apply congrArg some; apply Tile.ext; intro ⟨mi, ni, _⟩
        dsimp only; congr 1 <;> exact decide_eq_decide.mpr (by
          simp only [Int.ofNat_eq_natCast, ← Int.natCast_mul, ← Int.natCast_add]; exact Int.ofNat_lt))
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    apply StmtsStruct.store_ptr_mask
      ⟨_, by simp [evalOp, BlockState.setReg]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      (masks := realMaskTile) (by simp [evalOp, BlockState.setReg]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      (ptrs := outPtrsTile) (by simp [evalOp, BlockState.setReg]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    · intro ⟨mi, ni, _⟩ hact
      simp only [realMaskTile, Bool.and_eq_true] at hact
      exact ⟨rfl, mi, ni, of_decide_eq_true hact.1, Or.inl ⟨of_decide_eq_true hact.2, rfl⟩⟩
    · intro s1 hregs1 _ _ _ _
      -- out_imag_mask, store out_imag
      apply StmtsStruct.assign_exact (v := imagMaskTile)
        (by
          simp only [evalOp, eval_ed1D_0_ofNat, eval_ed1D_1_ofNat, eval_ed1D_0_mk, eval_ed1D_1_mk, hregs1,
            BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq,
            Option.bind_eq_bind, Option.bind_some, Tile.scalar, Tile.bop, Tile.cop, Tile.expandDim,
            NumericDType.add, ComparableDType.lt, dropInsertedIndex_1D_0_mk, dropInsertedIndex_1D_1_mk,
            Broadcast.leftIndex, Broadcast.rightIndex, castTile_self, omTile, onTile, imagMaskTile]
          apply congrArg some; apply Tile.ext; intro ⟨mi, ni, _⟩
          dsimp only; congr 1
          · exact decide_eq_decide.mpr (by
              simp only [Int.ofNat_eq_natCast, ← Int.natCast_mul, ← Int.natCast_add]; exact Int.ofNat_lt)
          · exact decide_eq_decide.mpr (by
              simp only [Int.ofNat_eq_natCast, ← Int.natCast_mul, ← Int.natCast_add]; exact Int.ofNat_lt))
        (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      let outImagPtrs : Tile .ptr [BM, BK / 2] :=
        ⟨fun i => (out_ptr, pb * sob + som * (pm * BM + i.1.val) + son * (pn * BK + i.2.1.val * 2) + son)⟩
      apply StmtsStruct.store_ptr_mask
        ⟨_, by simp [evalOp, BlockState.setReg, hregs1]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
        (masks := imagMaskTile) (by simp [evalOp, BlockState.setReg]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
        (ptrs := outImagPtrs) (by
          simp [evalOp, BlockState.setReg, hregs1, Tile.ptrAdd, Tile.scalar,
            Broadcast.leftIndex, Broadcast.rightIndex, outPtrsTile, outImagPtrs])
        (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      · intro ⟨mi, ni, _⟩ hact
        simp only [imagMaskTile, Bool.and_eq_true] at hact
        exact ⟨rfl, mi, ni, of_decide_eq_true hact.1, Or.inr ⟨of_decide_eq_true hact.2, rfl⟩⟩
      · intro s2 _ _ _ _ _
        apply StmtsStruct.nil_hit
        · intro a ⟨⟨⟨hr, mi, ni, hm, hlane⟩, hNotReal⟩, hNotImag⟩
          rcases hlane with ⟨hk, ho⟩ | ⟨hk, ho⟩
          · exact hNotReal ⟨(mi, ni, PUnit.unit), by simp [realMaskTile, hm, hk]; exact ⟨hm, hk⟩,
              Prod.ext hr.symm ho.symm⟩
          · exact hNotImag ⟨(mi, ni, PUnit.unit), by simp [imagMaskTile, hm, hk]; exact ⟨hm, hk⟩,
              Prod.ext hr.symm ho.symm⟩
        · trivial
  · intro i j hne a ⟨_, mi1, ni1, hm1, hlane1⟩ ⟨_, mi2, ni2, hm2, hlane2⟩
    let numN := rbeNumN K BK
    set pb1 := i.toPids 0; set pm1 := i.toPids 1 / numN; set pn1 := i.toPids 1 % numN
    set pb2 := j.toPids 0; set pm2 := j.toPids 1 / numN; set pn2 := j.toPids 1 % numN
    -- Normalize both lanes to (row, col) with row < M, col < K, and col = pn * BK + off with off < BK
    have hNorm : ∀ (pb pm pn : Nat) (mi : Fin BM) (ni : Fin (BK / 2)) (o : Nat),
        pm * BM + mi.val < M →
        ((pn * BK + ni.val * 2 < K ∧ o = pb * sob + som * (pm * BM + mi.val) + son * (pn * BK + ni.val * 2)) ∨
         (1 + (pn * BK + ni.val * 2) < K ∧ o = pb * sob + som * (pm * BM + mi.val) + son * (pn * BK + ni.val * 2) + son)) →
        ∃ (col off : Nat), col < K ∧ off < BK ∧ col = pn * BK + off ∧
          o = pb * sob + (som * (pm * BM + mi.val) + son * col) := by
      intro pb pm pn mi ni o _ hlane
      rcases hlane with ⟨hk, ho⟩ | ⟨hk, ho⟩
      · exact ⟨pn * BK + ni.val * 2, ni.val * 2, hk, by have := ni.isLt; omega, rfl, by rw [ho]; ring⟩
      · exact ⟨1 + (pn * BK + ni.val * 2), ni.val * 2 + 1, hk, by have := ni.isLt; omega, by omega, by rw [ho]; ring⟩
    obtain ⟨col1, off1, hcol1Lt, hoff1Lt, hcol1Eq, ho1⟩ := hNorm pb1 pm1 pn1 mi1 ni1 a.2 hm1 hlane1
    obtain ⟨col2, off2, hcol2Lt, hoff2Lt, hcol2Eq, ho2⟩ := hNorm pb2 pm2 pn2 mi2 ni2 a.2 hm2 hlane2
    have hEq : pb1 * sob + (som * (pm1 * BM + mi1.val) + son * col1) =
        pb2 * sob + (som * (pm2 * BM + mi2.val) + son * col2) := ho1.symm.trans ho2
    have hrem1 : som * (pm1 * BM + mi1.val) + son * col1 < sob := by
      have hc : son * col1 < som := by
        have h1 := Nat.mul_lt_mul_of_pos_left hcol1Lt hson; rw [Nat.mul_comm son K] at h1; exact lt_of_lt_of_le h1 hsom
      have hlt := row_col_lt_mul hm1 hc; rw [Nat.mul_comm _ som] at hlt; exact lt_of_lt_of_le hlt hsob
    have hrem2 : som * (pm2 * BM + mi2.val) + son * col2 < sob := by
      have hc : son * col2 < som := by
        have h1 := Nat.mul_lt_mul_of_pos_left hcol2Lt hson; rw [Nat.mul_comm son K] at h1; exact lt_of_lt_of_le h1 hsom
      have hlt := row_col_lt_mul hm2 hc; rw [Nat.mul_comm _ som] at hlt; exact lt_of_lt_of_le hlt hsob
    have hpb : pb1 = pb2 := row_col_injective hrem1 hrem2 hEq
    have hEq2 : (pm1 * BM + mi1.val) * som + son * col1 = (pm2 * BM + mi2.val) * som + son * col2 := by
      rw [hpb] at hEq; have : som * (pm1 * BM + mi1.val) + son * col1 = som * (pm2 * BM + mi2.val) + son * col2 := by omega
      simpa [Nat.mul_comm som] using this
    have hc1 : son * col1 < som := by
      have h1 := Nat.mul_lt_mul_of_pos_left hcol1Lt hson; rw [Nat.mul_comm son K] at h1; exact lt_of_lt_of_le h1 hsom
    have hc2 : son * col2 < som := by
      have h1 := Nat.mul_lt_mul_of_pos_left hcol2Lt hson; rw [Nat.mul_comm son K] at h1; exact lt_of_lt_of_le h1 hsom
    have hrow : pm1 * BM + mi1.val = pm2 * BM + mi2.val := row_col_injective hc1 hc2 hEq2
    have hcolMul : son * col1 = son * col2 := by rw [hrow] at hEq2; omega
    have hcol : col1 = col2 := Nat.eq_of_mul_eq_mul_left hson hcolMul
    have hpm : pm1 = pm2 := row_col_injective mi1.isLt mi2.isLt hrow
    have hpn : pn1 = pn2 := row_col_injective hoff1Lt hoff2Lt (hcol1Eq.symm.trans (hcol.trans hcol2Eq))
    have hpid1 : i.toPids 1 = j.toPids 1 := nat_div_mod_inj hNumNPos hpm hpn
    rcases gridIndex2D_ne_pids hne with h0 | h1
    · exact h0 hpb
    · exact h1 hpid1

/-! ## Row 6: `lora_expand_gemv` (`LoraExpandGemv.Pasted.originalKernel` / `Branches.source`) -/

/-- Exact `toAlgorithm?` projection for `LoraExpandGemv.Pasted.originalKernel` across all
    `(input_format, weight_format, output_format, index_storage)` profiles and boolean flags. -/
theorem loraExpandGemv_toAlgorithm_ok
    (ifmt wfmt ofmt : VeriTile.Bench.TritonBenchG.LoraExpandGemv.FPValue.OutputFormat)
    (ix : VeriTile.Bench.Repairs.LoraExpandGemv.Pasted.IndexStorage)
    (inp lora out idxR : RegionName)
    (N K xm xk l0 lk ln cm cn BN BK SN : Nat) (EVEN_K ADD_INPUTS CAST_TYPE : Bool) :
    (VeriTile.Bench.Repairs.LoraExpandGemv.Pasted.originalKernel ifmt wfmt ofmt ix
      inp lora out idxR N K xm xk l0 lk ln cm cn BN BK SN EVEN_K ADD_INPUTS CAST_TYPE).toAlgorithm? =
    Except.ok (VeriTile.Bench.Repairs.LoraExpandGemv.Pasted.originalKernel ifmt wfmt ofmt ix
      inp lora out idxR N K xm xk l0 lk ln cm cn BN BK SN EVEN_K ADD_INPUTS CAST_TYPE).toAlgKernel := by
  apply toAlgorithm?_eq_ok_toAlgKernel
  cases ifmt <;> cases wfmt <;> cases ofmt <;> cases ix <;>
    exact ⟨_, by
      simp only [VeriTile.Bench.Repairs.LoraExpandGemv.Pasted.originalKernel,
        VeriTile.Bench.Repairs.LoraExpandGemv.Pasted.callSignature,
        ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
        ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType,
        Except.bind, bind]; rfl⟩

private theorem loraExpandGemv_toAlgKernel_idx_eq
    (ifmt wfmt ofmt : VeriTile.Bench.TritonBenchG.LoraExpandGemv.FPValue.OutputFormat)
    (ix : VeriTile.Bench.Repairs.LoraExpandGemv.Pasted.IndexStorage)
    (inp lora out idxR : RegionName)
    (N K xm xk l0 lk ln cm cn BN BK SN : Nat) (EVEN_K ADD_INPUTS CAST_TYPE : Bool) :
    (VeriTile.Bench.Repairs.LoraExpandGemv.Pasted.originalKernel ifmt wfmt ofmt ix
      inp lora out idxR N K xm xk l0 lk ln cm cn BN BK SN EVEN_K ADD_INPUTS CAST_TYPE).toAlgKernel =
    (VeriTile.Bench.Repairs.LoraExpandGemv.Pasted.originalKernel ifmt wfmt ofmt .i64
      inp lora out idxR N K xm xk l0 lk ln cm cn BN BK SN EVEN_K ADD_INPUTS CAST_TYPE).toAlgKernel := by
  cases ix
  · cases ifmt <;> cases wfmt <;> cases ofmt <;>
      simp only [VeriTile.Bench.Repairs.LoraExpandGemv.Pasted.originalKernel,
        VeriTile.Bench.Repairs.LoraExpandGemv.Pasted.callSignature,
        ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
        ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
        ComputeDType.eraseDType, Except.bind, bind]
  · rfl

/-- State-aware active write footprint for `lora_expand_gemv` on 2D grid `⟨[SN, B]⟩`:
    empty when `lora_indices[cur_batch] == -1`, and otherwise the slice
    `[pid_sn * splitLen, (pid_sn + 1) * splitLen)` of row `cur_batch` in `out_ptr`. -/
def loraExpandGemvWrites (out_ptr lora_indices : RegionName)
    (N cm cn SN B : Nat) (s : BlockState)
    (idx : GridIndex ⟨[SN, B]⟩) : WriteFootprint :=
  let pid_sn := idx.toPids 0
  let cur_batch := idx.toPids 1
  let splitLen := (N + SN - 1) / SN
  fun a =>
    s.readMemValue .int lora_indices cur_batch ≠ -1 ∧
    a.1 = out_ptr ∧
    ∃ nOff : Nat, nOff < splitLen ∧
      a.2 = cur_batch * cm + pid_sn * splitLen + nOff * cn

/-- State-independent static write envelope for `lora_expand_gemv` on `⟨[SN, B]⟩`. -/
def loraExpandGemvStaticWrites (out_ptr : RegionName)
    (N cm cn SN B : Nat) (idx : GridIndex ⟨[SN, B]⟩) : WriteFootprint :=
  let pid_sn := idx.toPids 0
  let cur_batch := idx.toPids 1
  let splitLen := (N + SN - 1) / SN
  fun a =>
    a.1 = out_ptr ∧
    ∃ nOff : Nat, nOff < splitLen ∧
      a.2 = cur_batch * cm + pid_sn * splitLen + nOff * cn

/-- Tight per-program read domain for `lora_expand_gemv` on `⟨[SN, B]⟩` (balanced 4-way Or-tree):
    reads `(lora_indices, cur_batch)`, and when active (`lora_index ≠ -1`) reads row `cur_batch`
    of `input_ptr`, slice `(lora_index, pid_sn)` of `lora_ptr`, and (when `ADD_INPUTS = true`)
    the owned slice of `out_ptr`. -/
def loraExpandGemvReadDom (inp lora out idxR : RegionName)
    (N K xm xk l0 lk ln cm cn BK SN B : Nat) (EVEN_K ADD_INPUTS : Bool)
    (s : BlockState) (idx : GridIndex ⟨[SN, B]⟩) : WriteFootprint :=
  let pid_sn := idx.toPids 0
  let cur_batch := idx.toPids 1
  let splitLen := (N + SN - 1) / SN
  let loraIdx := s.readMemValue .int idxR cur_batch
  fun a =>
    ((a = (idxR, cur_batch)) ∨
     (loraIdx ≠ -1 ∧ a.1 = inp ∧
       ∃ ki : Fin BK, (EVEN_K = Bool.true ∨ ki.val < K) ∧
         a.2 = cur_batch * xm + ki.val * xk)) ∨
    ((loraIdx ≠ -1 ∧ a.1 = lora ∧
       ∃ (nOff : Nat) (ki : Fin BK), nOff < splitLen ∧ ki.val < K ∧
         a.2 = l0 * loraIdx.toNat + pid_sn * splitLen * lk + nOff * lk + ki.val * ln) ∨
     (loraIdx ≠ -1 ∧ ADD_INPUTS = Bool.true ∧ a.1 = out ∧
       ∃ nOff : Nat, nOff < splitLen ∧
         a.2 = cur_batch * cm + pid_sn * splitLen + nOff * cn))

/-- Per-kernel in-bounds write theorem for `lora_expand_gemv`:
    every written cell lies inside the wrapper-allocated `(B, cm)` output extent `B * cm`
    under `cn = 1` and `SN * cdiv(N, SN) ≤ cm` (matching host `lora_expand_gemv.py:109, 136-139`
    where `SPLIT_N = N`, `cdiv(N, N) = 1`, `cm = C ≥ N`, `cn = 1`). -/
theorem loraExpandGemv_foot_inBounds
    (out_ptr lora_indices : RegionName) (N cm cn SN B : Nat)
    (hcn : cn = 1) (hcm : SN * ((N + SN - 1) / SN) ≤ cm)
    (s : BlockState) (idx : GridIndex ⟨[SN, B]⟩) (a : RegionName × Nat)
    (h : loraExpandGemvWrites out_ptr lora_indices N cm cn SN B s idx a) :
    a.1 = out_ptr ∧ a.2 < B * cm := by
  rcases h with ⟨_, hr, nOff, hnLt, ho⟩
  refine ⟨hr, ?_⟩
  rw [ho, hcn, Nat.mul_one]
  have hpid0 : idx.toPids 0 < SN := gridIndex2D_pid0_lt idx
  have hpid1 : idx.toPids 1 < B := gridIndex2D_pid1_lt idx
  have hcol : idx.toPids 0 * ((N + SN - 1) / SN) + nOff < cm :=
    lt_of_lt_of_le (row_col_lt_mul hpid0 hnLt) hcm
  rw [Nat.add_assoc]
  exact row_col_lt_mul hpid1 hcol

private theorem loraExpandGemv_staticWrites_disjoint
    (out_ptr : RegionName) (N cm cn SN B : Nat)
    (hcn : cn = 1) (hcm : SN * ((N + SN - 1) / SN) ≤ cm) :
    ∀ i j : GridIndex ⟨[SN, B]⟩, i ≠ j →
      WriteFootprint.disjoint
        (loraExpandGemvStaticWrites out_ptr N cm cn SN B i)
        (loraExpandGemvStaticWrites out_ptr N cm cn SN B j) := by
  intro i j hne a ⟨_, n1, hn1, ho1⟩ ⟨_, n2, hn2, ho2⟩
  rw [hcn, Nat.mul_one] at ho1 ho2
  have hEq : i.toPids 1 * cm + (i.toPids 0 * ((N + SN - 1) / SN) + n1) =
      j.toPids 1 * cm + (j.toPids 0 * ((N + SN - 1) / SN) + n2) := by
    have := ho1.symm.trans ho2; omega
  have hc1 : i.toPids 0 * ((N + SN - 1) / SN) + n1 < cm :=
    lt_of_lt_of_le (row_col_lt_mul (gridIndex2D_pid0_lt i) hn1) hcm
  have hc2 : j.toPids 0 * ((N + SN - 1) / SN) + n2 < cm :=
    lt_of_lt_of_le (row_col_lt_mul (gridIndex2D_pid0_lt j) hn2) hcm
  have hb : i.toPids 1 = j.toPids 1 := row_col_injective hc1 hc2 hEq
  have hEq2 : i.toPids 0 * ((N + SN - 1) / SN) + n1 = j.toPids 0 * ((N + SN - 1) / SN) + n2 := by
    rw [hb] at hEq; omega
  have hsn : i.toPids 0 = j.toPids 0 := row_col_injective hn1 hn2 hEq2
  rcases gridIndex2D_ne_pids hne with h0 | h1
  · exact h0 hsn
  · exact h1 hb

private theorem loraExpandGemv_loop_stmts
    {dA dW : TileDType}
    (lora out : RegionName) (N K l0 lk ln cm cn BN BK SN B : Nat)
    (hBN : 0 < BN) (_hSN : 0 < SN)
    (idx : GridIndex ⟨[SN, B]⟩) (loraIdx : Int)
    (R W : WriteFootprint)
    (hRlora : ∀ (nOff : Nat) (ki : Fin BK), nOff < (N + SN - 1) / SN → ki.val < K →
      R (lora, ((l0 : Int) * loraIdx + ((idx.toPids 0 * ((N + SN - 1) / SN) * lk : Nat) : Int)).toNat +
        nOff * lk + ki.val * ln))
    (hWonly : ∀ a, W a → a.1 = out ∧ ∃ nOff : Nat, nOff < (N + SN - 1) / SN ∧
      a.2 = idx.toPids 1 * cm + idx.toPids 0 * ((N + SN - 1) / SN) + nOff * cn)
    (zeroW : Op dW [BN, BK])
    (hzeroW : ∀ u, HasEval zeroW u ∧ zeroW.SafeAt (fun _ => 0) u)
    (loopTail : List Stmt)
    (hLoopTail : ∀ (u : BlockState) (cur : Nat),
      HasReg u dA [BK] "tiled_a" → HasReg u dW [BN, BK] "tiled_b" →
      u.regs .ptr [] "b_ptr" = some (Tile.scalar (lora, ((l0 : Int) * loraIdx + ((idx.toPids 0 * ((N + SN - 1) / SN) * lk : Nat) : Int)).toNat)) →
      u.regs .ptr [] "c_ptr" = some (Tile.scalar (out, idx.toPids 1 * cm + idx.toPids 0 * ((N + SN - 1) / SN))) →
      u.regs .nat [] "split_n_length" = some (Tile.scalar ((N + SN - 1) / SN)) →
      u.regs .nat [BN] "offset_n" = some ⟨fun i => i.1.val⟩ →
      u.regs .nat [BK] "offset_k" = some ⟨fun i => i.1.val⟩ →
      u.regs .nat [BN] "current_n" = some ⟨fun i => cur + i.1.val⟩ →
      u.regs .bool [BN] "c_mask" = some ⟨fun i => decide (cur + i.1.val < (N + SN - 1) / SN)⟩ →
      StmtsStruct R W
        (fun a => ∃ ni : Fin BN, cur + ni.val < (N + SN - 1) / SN ∧
          a = (out, idx.toPids 1 * cm + idx.toPids 0 * ((N + SN - 1) / SN) + (cur + ni.val) * cn))
        loopTail u (fun u' =>
          u'.regs .ptr [] "b_ptr" = some (Tile.scalar (lora, ((l0 : Int) * loraIdx + ((idx.toPids 0 * ((N + SN - 1) / SN) * lk : Nat) : Int)).toNat)) ∧
          u'.regs .ptr [] "c_ptr" = some (Tile.scalar (out, idx.toPids 1 * cm + idx.toPids 0 * ((N + SN - 1) / SN))) ∧
          u'.regs .nat [] "split_n_length" = some (Tile.scalar ((N + SN - 1) / SN)) ∧
          u'.regs .nat [BN] "offset_n" = some ⟨fun i => i.1.val⟩ ∧
          u'.regs .nat [BK] "offset_k" = some ⟨fun i => i.1.val⟩ ∧
          HasReg u' dA [BK] "tiled_a"))
    (u0 : BlockState)
    (hPidSn : u0.regs .nat [] "pid_sn" = some (Tile.scalar (idx.toPids 0)))
    (hCurB : u0.regs .nat [] "cur_batch" = some (Tile.scalar (idx.toPids 1)))
    (hLoraIdx : u0.regs .int [] "lora_index" = some (Tile.scalar loraIdx))
    (hOffK : u0.regs .nat [BK] "offset_k" = some ⟨fun i => i.1.val⟩)
    (hOffN : u0.regs .nat [BN] "offset_n" = some ⟨fun i => i.1.val⟩)
    (hSplit : u0.regs .nat [] "split_n_length" = some (Tile.scalar ((N + SN - 1) / SN)))
    (hTiledA : HasReg u0 dA [BK] "tiled_a") :
    StmtsStruct R W W
      [Stmt.assign .ptr [] "b_ptr"
          (Op.ptrAdd Broadcast.nil (Op.ptrBase lora)
            (Op.add NumericDType.int Broadcast.nil
              (Op.mul NumericDType.int Broadcast.nil (Op.constNat l0).castNatToInt
                (Op.ref .int [] "lora_index"))
              (Op.mul NumericDType.nat Broadcast.nil
                (Op.mul NumericDType.nat Broadcast.nil (Op.ref .nat [] "pid_sn")
                  (Op.ref .nat [] "split_n_length"))
                (Op.constNat lk)).castNatToInt).castIntToNat),
       Stmt.assign .ptr [] "c_ptr"
          (Op.ptrAdd Broadcast.nil (Op.ptrBase out)
            (Op.add NumericDType.nat Broadcast.nil
              (Op.mul NumericDType.nat Broadcast.nil (Op.ref .nat [] "cur_batch") (Op.constNat cm))
              (Op.mul NumericDType.nat Broadcast.nil (Op.ref .nat [] "pid_sn")
                (Op.ref .nat [] "split_n_length")))),
       Stmt.forRangeDyn "n" (Op.constNat 0) (Op.ref .nat [] "split_n_length") (Op.constNat BN)
          ([Stmt.assign .nat [BN] "current_n"
              (Op.add NumericDType.nat Broadcast.scalarL (Op.ref .nat [] "n")
                (Op.ref .nat [BN] "offset_n")),
            Stmt.assign .nat [BN] "current_n_c" (Op.ref .nat [BN] "current_n"),
            Stmt.assign .bool [BN, BK] "b_ptr_mask"
              (Op.boolAnd Broadcast.nil.consL.consR
                (Op.lt ComparableDType.nat Broadcast.scalarR
                  (Op.expandDim (shape := [BN]) ⟨1, by simp⟩ (Op.ref .nat [BN] "current_n"))
                  (Op.ref .nat [] "split_n_length"))
                (Op.lt ComparableDType.nat Broadcast.scalarR
                  (Op.expandDim (shape := [BK]) ⟨0, by simp⟩ (Op.ref .nat [BK] "offset_k"))
                  (Op.constNat K))),
            Stmt.assign .bool [BN] "c_mask"
              (Op.lt ComparableDType.nat Broadcast.scalarR (Op.ref .nat [BN] "current_n")
                (Op.ref .nat [] "split_n_length")),
            Stmt.assign dW [BN, BK] "tiled_b"
              (Op.load dW
                (MemAccess.ptr
                  (Op.ptrAdd Broadcast.nil.consL.consR
                    (Op.ptrAdd Broadcast.scalarL (Op.ref .ptr [] "b_ptr")
                      (Op.mul NumericDType.nat Broadcast.scalarR
                        (Op.expandDim (shape := [BN]) ⟨1, by simp⟩ (Op.ref .nat [BN] "current_n_c"))
                        (Op.constNat lk)))
                    (Op.mul NumericDType.nat Broadcast.scalarR
                      (Op.expandDim (shape := [BK]) ⟨0, by simp⟩ (Op.ref .nat [BK] "offset_k"))
                      (Op.constNat ln))))
                (MaskOpt.maskOther (Op.ref .bool [BN, BK] "b_ptr_mask") zeroW))] ++ loopTail)]
      u0 (fun _ => True) := by
  let splitLen := (N + SN - 1) / SN
  let pid_sn := idx.toPids 0
  let cur_batch := idx.toPids 1
  let bBase : Nat := ((l0 : Int) * loraIdx + ((pid_sn * splitLen * lk : Nat) : Int)).toNat
  let cBase : Nat := cur_batch * cm + pid_sn * splitLen
  -- b_ptr
  apply StmtsStruct.assign_exact (v := Tile.scalar (lora, bBase))
    (by
      simp only [evalOp, hPidSn, hLoraIdx, hSplit, Option.bind_eq_bind, Option.bind_some,
        Tile.scalar, Tile.bop, Tile.ptrAdd, NumericDType.add, NumericDType.mul,
        Broadcast.leftIndex, Broadcast.rightIndex, Region.cast, Nat.zero_add, bBase, pid_sn, splitLen]
      rfl)
    (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
  -- c_ptr
  apply StmtsStruct.assign_exact (v := Tile.scalar (out, cBase))
    (by
      simp only [evalOp, BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq,
        not_false_eq_true, ne_eq, hPidSn, hCurB, hSplit, Option.bind_eq_bind, Option.bind_some,
        Tile.scalar, Tile.bop, Tile.ptrAdd, NumericDType.add, NumericDType.mul,
        Broadcast.leftIndex, Broadcast.rightIndex, Region.cast, Nat.zero_add, cBase, pid_sn, cur_batch, splitLen])
    (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
  -- forRangeDyn "n" 0 splitLen BN
  let StepHit : Nat → WriteFootprint := fun cur a =>
    ∃ ni : Fin BN, cur + ni.val < splitLen ∧ a = (out, cBase + (cur + ni.val) * cn)
  let Pinv : Nat → BlockState → Prop := fun _ u =>
    u.regs .ptr [] "b_ptr" = some (Tile.scalar (lora, bBase)) ∧
    u.regs .ptr [] "c_ptr" = some (Tile.scalar (out, cBase)) ∧
    u.regs .nat [] "split_n_length" = some (Tile.scalar splitLen) ∧
    u.regs .nat [BN] "offset_n" = some ⟨fun i => i.1.val⟩ ∧
    u.regs .nat [BK] "offset_k" = some ⟨fun i => i.1.val⟩ ∧
    HasReg u dA [BK] "tiled_a"
  have hBNne : BN ≠ 0 := by omega
  apply StmtsStruct.forRangeDyn_cons_hit
    (sv := Tile.scalar 0) (ev := Tile.scalar splitLen) (stv := Tile.scalar BN)
    (by simp [evalOp, Tile.scalar]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    (by simp [evalOp, BlockState.setReg, hSplit, splitLen]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    (by simp [evalOp, Tile.scalar]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    hBNne StepHit Pinv
  · refine ⟨by simp [BlockState.setReg], by simp [BlockState.setReg],
      by simp [BlockState.setReg, hSplit, splitLen], by simp [BlockState.setReg, hOffN],
      by simp [BlockState.setReg, hOffK], ?_⟩
    rcases hTiledA with ⟨vA, hvA⟩
    exact ⟨vA, by simp [BlockState.setReg, hvA]⟩
  · intro cur u _ ⟨hbP, hcP, hSp, hON, hOK, hTA⟩
    simp only [List.cons_append, List.nil_append]
    let curNTile : Tile .nat [BN] := ⟨fun i => cur + i.1.val⟩
    let bMaskTile : Tile .bool [BN, BK] :=
      ⟨fun i => decide (cur + i.1.val < splitLen) && decide (i.2.1.val < K)⟩
    let cMaskTile : Tile .bool [BN] := ⟨fun i => decide (cur + i.1.val < splitLen)⟩
    -- current_n
    apply StmtsStruct.assign_exact (v := curNTile)
      (by
        simp only [evalOp, BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq,
          not_false_eq_true, ne_eq, hON, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Tile.bop,
          NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex, curNTile])
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    -- current_n_c
    apply StmtsStruct.assign_exact (v := curNTile)
      (by simp [evalOp, BlockState.setReg])
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    -- b_ptr_mask
    apply StmtsStruct.assign_exact (v := bMaskTile)
      (by
        simp only [evalOp, eval_ed1D_0_ofNat, eval_ed1D_1_ofNat, eval_ed1D_0_mk, eval_ed1D_1_mk,
          BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq,
          hSp, hOK, Option.bind_eq_bind, Option.bind_some, opt_some_bind, pure, Option.pure_def,
          Tile.scalar, Tile.bop, Tile.cop, Tile.expandDim, ComparableDType.lt,
          dropInsertedIndex_1D_0_mk, dropInsertedIndex_1D_1_mk,
          Broadcast.leftIndex, Broadcast.rightIndex, castTile_self, curNTile, bMaskTile]; rfl)
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    -- c_mask
    apply StmtsStruct.assign_exact (v := cMaskTile)
      (by
        simp only [evalOp, BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq,
          not_false_eq_true, ne_eq, hSp, Option.bind_eq_bind, Option.bind_some, opt_some_bind, pure, Option.pure_def,
          Tile.scalar, Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex, curNTile, cMaskTile]; rfl)
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    -- tiled_b
    apply StmtsStruct.assign_opaque
      (hasEval_load_ptr_maskOther
        ⟨_, by
          simp only [evalOp, eval_ed1D_0_ofNat, eval_ed1D_1_ofNat, eval_ed1D_0_mk, eval_ed1D_1_mk,
            BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq,
            hbP, hOK, Option.bind_eq_bind, Option.bind_some, Option.bind, pure, Option.pure_def,
            Tile.scalar, Tile.bop, Tile.ptrAdd, Tile.expandDim, NumericDType.mul,
            dropInsertedIndex_1D_0_mk, dropInsertedIndex_1D_1_mk,
            Broadcast.leftIndex, Broadcast.rightIndex, castTile_self, curNTile]; rfl⟩
        ⟨_, by simp [evalOp, BlockState.setReg]; rfl⟩
        (hzeroW _).1)
      (by
        apply op_readsWithin_load_ptr_maskOther
          (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
          (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
          (op_readsWithin_of_safeAt_zero (hzeroW _).2)
        intro ptrs hptrs ⟨ni, ki, _⟩ ⟨ms, hms, hact⟩
        have hP : ptrs = ⟨fun i => (lora, bBase + (cur + i.1.val) * lk + i.2.1.val * ln)⟩ :=
          Option.some.inj (hptrs.symm.trans (by
            simp only [evalOp, eval_ed1D_0_ofNat, eval_ed1D_1_ofNat, eval_ed1D_0_mk, eval_ed1D_1_mk,
              BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq,
              hbP, hOK, Option.bind_eq_bind, Option.bind_some, Option.bind, pure, Option.pure_def,
              Tile.scalar, Tile.bop, Tile.ptrAdd, Tile.expandDim, NumericDType.mul,
              dropInsertedIndex_1D_0_mk, dropInsertedIndex_1D_1_mk,
              Broadcast.leftIndex, Broadcast.rightIndex, castTile_self, curNTile]))
        have hM : ms = bMaskTile := Option.some.inj (hms.symm.trans (by simp [evalOp, BlockState.setReg]))
        subst hP; subst hM
        simp only [bMaskTile, Bool.and_eq_true] at hact
        exact hRlora (cur + ni.val) ki (of_decide_eq_true hact.1) (of_decide_eq_true hact.2))
    intro vB
    exact hLoopTail _ cur
      (by rcases hTA with ⟨vA, hvA⟩; exact ⟨vA, by simp [BlockState.setReg, hvA]⟩)
      ⟨vB, by simp [BlockState.setReg]⟩
      (by simpa [BlockState.setReg, bBase, pid_sn, splitLen] using hbP)
      (by simpa [BlockState.setReg, cBase, pid_sn, cur_batch, splitLen] using hcP)
      (by simpa [BlockState.setReg, splitLen] using hSp)
      (by simp [BlockState.setReg, hON])
      (by simp [BlockState.setReg, hOK])
      (by simp [BlockState.setReg, curNTile])
      (by simp [BlockState.setReg, cMaskTile, splitLen])
  · intro _ _ _ _ _ _ _
    apply StmtsStruct.nil_hit
    · intro a ⟨hWa, hNotLoop⟩
      rcases hWonly a hWa with ⟨hr, nOff, hnLt, ho⟩
      apply hNotLoop
      refine ⟨nOff / BN, ?_, ⟨nOff % BN, Nat.mod_lt nOff hBN⟩, ?_, ?_⟩
      · dsimp only [Tile.scalar, splitLen]
        rw [Nat.zero_add, Nat.mul_comm]
        exact Nat.lt_of_le_of_lt (Nat.mul_div_le nOff BN) hnLt
      · dsimp only [Tile.scalar, splitLen]
        have hdiv := Nat.div_add_mod nOff BN
        rw [Nat.mul_comm] at hdiv
        rw [Nat.zero_add, hdiv]
        exact hnLt
      · dsimp only [Tile.scalar]
        have hdiv := Nat.div_add_mod nOff BN
        rw [Nat.mul_comm] at hdiv
        have hEqN : 0 + nOff / BN * BN + nOff % BN = nOff := by omega
        rw [hEqN]; exact Prod.ext hr ho
    · trivial

private theorem loraExpandGemv_stmtsStruct_gen
    (ifmt wfmt ofmt : VeriTile.Bench.TritonBenchG.LoraExpandGemv.FPValue.OutputFormat)
    (ix : VeriTile.Bench.Repairs.LoraExpandGemv.Pasted.IndexStorage)
    (inp lora out idxR : RegionName)
    (N K xm xk l0 lk ln cm cn BN BK SN B : Nat) (EVEN_K ADD_INPUTS CAST_TYPE : Bool)
    (hBN : 0 < BN) (hSN : 0 < SN)
    (idx : GridIndex ⟨[SN, B]⟩) (s0 : BlockState)
    (hpid0 : s0.pids 0 = idx.toPids 0) (hpid1 : s0.pids 1 = idx.toPids 1)
    (R W : WriteFootprint)
    (hRidx : R (idxR, idx.toPids 1))
    (hRinp : s0.readMemValue .int idxR (idx.toPids 1) ≠ -1 →
      ∀ ki : Fin BK, (EVEN_K = Bool.true ∨ ki.val < K) → R (inp, idx.toPids 1 * xm + ki.val * xk))
    (hRlora : s0.readMemValue .int idxR (idx.toPids 1) ≠ -1 →
      ∀ (nOff : Nat) (ki : Fin BK), nOff < (N + SN - 1) / SN → ki.val < K →
        R (lora, ((l0 : Int) * s0.readMemValue .int idxR (idx.toPids 1) +
          ((idx.toPids 0 * ((N + SN - 1) / SN) * lk : Nat) : Int)).toNat + nOff * lk + ki.val * ln))
    (hRout : s0.readMemValue .int idxR (idx.toPids 1) ≠ -1 → ADD_INPUTS = Bool.true →
      ∀ nOff : Nat, nOff < (N + SN - 1) / SN →
        R (out, idx.toPids 1 * cm + idx.toPids 0 * ((N + SN - 1) / SN) + nOff * cn))
    (hWout : s0.readMemValue .int idxR (idx.toPids 1) ≠ -1 →
      ∀ nOff : Nat, nOff < (N + SN - 1) / SN →
        W (out, idx.toPids 1 * cm + idx.toPids 0 * ((N + SN - 1) / SN) + nOff * cn))
    (hWonly : ∀ a, W a → s0.readMemValue .int idxR (idx.toPids 1) ≠ -1 ∧
      a.1 = out ∧ ∃ nOff : Nat, nOff < (N + SN - 1) / SN ∧
        a.2 = idx.toPids 1 * cm + idx.toPids 0 * ((N + SN - 1) / SN) + nOff * cn) :
    StmtsStruct R W W
      (VeriTile.Bench.Repairs.LoraExpandGemv.Pasted.originalKernel ifmt wfmt ofmt ix
        inp lora out idxR N K xm xk l0 lk ln cm cn BN BK SN EVEN_K ADD_INPUTS CAST_TYPE).toAlgKernel.body
      s0 (fun _ => True) := by
  rw [loraExpandGemv_toAlgKernel_idx_eq]
  let pid_sn := idx.toPids 0
  let cur_batch := idx.toPids 1
  let splitLen := (N + SN - 1) / SN
  let loraIdx := s0.readMemValue .int idxR cur_batch
  -- Handle each (ifmt, wfmt, ofmt) uniformly via helper; all pointer/loop arithmetic is factored into loraExpandGemv_loop_stmts.
  cases ifmt <;> cases wfmt <;> cases ofmt <;> (
    simp only [VeriTile.Bench.Repairs.LoraExpandGemv.Pasted.originalKernel,
      VeriTile.Bench.Repairs.LoraExpandGemv.Pasted.callSignature,
      ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
      ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
      ComputeDType.eraseDType, Except.bind, bind]
    -- pid_sn, cur_batch
    apply StmtsStruct.assign_exact (v := Tile.scalar pid_sn)
      (by simp [evalOp, hpid0, Tile.scalar, pid_sn])
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    apply StmtsStruct.assign_exact (v := Tile.scalar cur_batch)
      (by simp [evalOp, BlockState.setReg, hpid1, Tile.scalar, cur_batch])
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    -- lora_index
    apply StmtsStruct.assign_exact (v := Tile.scalar loraIdx)
      (by simp [evalOp, BlockState.setReg, Tile.scalar, BlockState.readMemValue, BlockState.readMemTyped, BlockState.readMemAs, loraIdx])
      (by
        apply op_readsWithin_load_region_none (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
        intro offs hoffs _
        have hO : offs = Tile.scalar cur_batch := Option.some.inj (hoffs.symm.trans (by simp [evalOp, BlockState.setReg]))
        subst hO; exact hRidx)
    -- ifThen (lora_index == -1).boolNot
    apply StmtsStruct.ifThen_cond_hit
      (vc := Tile.scalar (decide (loraIdx ≠ -1)))
      (by
        simp only [evalOp, BlockState.setReg, Option.bind_eq_bind, Option.bind_some, Tile.scalar,
          Tile.cop, ComparableDType.eq]
        apply congrArg some; apply Tile.ext; intro _
        by_cases h : loraIdx = -1 <;> simp [h])
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      (HitBranch := W) (Inv := fun _ => True)
    · intro hActiveB
      have hActive : loraIdx ≠ -1 := of_decide_eq_true hActiveB
      -- offset_k, offset_n
      apply StmtsStruct.assign_exact (v := (⟨fun i => i.1.val⟩ : Tile .nat [BK]))
        (by simp [evalOp, Tile.vec]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      apply StmtsStruct.assign_exact (v := (⟨fun i => i.1.val⟩ : Tile .nat [BN]))
        (by simp [evalOp, Tile.vec]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      -- ifThenElse EVEN_K (load tiled_a)
      apply StmtsStruct.ifThenElse_constBool_hit (HitBranch := fun _ => False)
        (Inv := fun u =>
          u.regs .nat [] "pid_sn" = some (Tile.scalar pid_sn) ∧
          u.regs .nat [] "cur_batch" = some (Tile.scalar cur_batch) ∧
          u.regs .int [] "lora_index" = some (Tile.scalar loraIdx) ∧
          u.regs .nat [BK] "offset_k" = some ⟨fun i => i.1.val⟩ ∧
          u.regs .nat [BN] "offset_n" = some ⟨fun i => i.1.val⟩ ∧
          HasReg u _ [BK] "tiled_a")
      · intro hEvenT
        apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg]; rfl⟩
          (by
            apply op_readsWithin_load_region_none (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
            intro offs hoffs ⟨ki, _⟩
            have hO : offs = ⟨fun i => cur_batch * xm + i.1.val * xk⟩ :=
              Option.some.inj (hoffs.symm.trans (by
                simp only [evalOp, BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq,
                  not_false_eq_true, ne_eq, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Tile.bop,
                  NumericDType.add, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex]))
            subst hO; exact hRinp hActive ki (Or.inl hEvenT))
        intro vA
        exact StmtsStruct.nil ⟨by simp [BlockState.setReg], by simp [BlockState.setReg],
          by simp [BlockState.setReg], by simp [BlockState.setReg],
          by simp [BlockState.setReg], ⟨vA, by simp [BlockState.setReg]⟩⟩
      · intro _
        apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg]; rfl⟩
          (by
            apply op_readsWithin_load_region_maskOther
              (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
              (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
              (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
            intro offs hoffs ⟨ki, _⟩ ⟨ms, hms, hact⟩
            have hO : offs = ⟨fun i => cur_batch * xm + i.1.val * xk⟩ :=
              Option.some.inj (hoffs.symm.trans (by
                simp only [evalOp, BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq,
                  not_false_eq_true, ne_eq, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Tile.bop,
                  NumericDType.add, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex]))
            have hM : ms = ⟨fun i => decide (i.1.val < K)⟩ :=
              Option.some.inj (hms.symm.trans (by
                simp only [evalOp, BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq,
                  not_false_eq_true, ne_eq, Option.bind_eq_bind, Option.bind_some, pure, Option.pure_def,
                  Tile.scalar, Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex]; rfl))
            subst hO; subst hM
            exact hRinp hActive ki (Or.inr (of_decide_eq_true hact)))
        intro vA
        exact StmtsStruct.nil ⟨by simp [BlockState.setReg], by simp [BlockState.setReg],
          by simp [BlockState.setReg], by simp [BlockState.setReg],
          by simp [BlockState.setReg], ⟨vA, by simp [BlockState.setReg]⟩⟩
      · intro u1 ⟨hP1, hB1, hL1, hOK1, hON1, hTA1⟩ _ _ _
        -- split_n_length
        apply StmtsStruct.assign_exact (v := Tile.scalar splitLen)
          (by simp [evalOp, NumericDType.add, NumericDType.sub, NumericDType.div, Tile.scalar, Tile.bop, splitLen])
          (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
        -- Normalize Hit from (fun a => W a ∧ ¬False) back to W via weaken_Hit? No, both branches match Hit directly!
        -- Helper tactic for the loop tail (handles both store-inside-ifThenElse and store-after-ifThenElse)
        have hRunLoop : ∀ {dA dW : TileDType} (uL : BlockState) (zeroW : Op dW [BN, BK])
            (loopTail : List Stmt),
            (∀ u, HasEval zeroW u ∧ zeroW.SafeAt (fun _ => 0) u) →
            uL.regs .nat [] "pid_sn" = some (Tile.scalar pid_sn) →
            uL.regs .nat [] "cur_batch" = some (Tile.scalar cur_batch) →
            uL.regs .int [] "lora_index" = some (Tile.scalar loraIdx) →
            uL.regs .nat [BK] "offset_k" = some ⟨fun i => i.1.val⟩ →
            uL.regs .nat [BN] "offset_n" = some ⟨fun i => i.1.val⟩ →
            uL.regs .nat [] "split_n_length" = some (Tile.scalar splitLen) →
            HasReg uL dA [BK] "tiled_a" →
            (∀ (u : BlockState) (cur : Nat),
              HasReg u dA [BK] "tiled_a" → HasReg u dW [BN, BK] "tiled_b" →
              u.regs .ptr [] "b_ptr" = some (Tile.scalar (lora, ((l0 : Int) * loraIdx + ((pid_sn * splitLen * lk : Nat) : Int)).toNat)) →
              u.regs .ptr [] "c_ptr" = some (Tile.scalar (out, cur_batch * cm + pid_sn * splitLen)) →
              u.regs .nat [] "split_n_length" = some (Tile.scalar splitLen) →
              u.regs .nat [BN] "offset_n" = some ⟨fun i => i.1.val⟩ →
              u.regs .nat [BK] "offset_k" = some ⟨fun i => i.1.val⟩ →
              u.regs .nat [BN] "current_n" = some ⟨fun i => cur + i.1.val⟩ →
              u.regs .bool [BN] "c_mask" = some ⟨fun i => decide (cur + i.1.val < splitLen)⟩ →
              StmtsStruct R W
                (fun a => ∃ ni : Fin BN, cur + ni.val < splitLen ∧
                  a = (out, cur_batch * cm + pid_sn * splitLen + (cur + ni.val) * cn))
                loopTail u (fun u' =>
                  u'.regs .ptr [] "b_ptr" = some (Tile.scalar (lora, ((l0 : Int) * loraIdx + ((pid_sn * splitLen * lk : Nat) : Int)).toNat)) ∧
                  u'.regs .ptr [] "c_ptr" = some (Tile.scalar (out, cur_batch * cm + pid_sn * splitLen)) ∧
                  u'.regs .nat [] "split_n_length" = some (Tile.scalar splitLen) ∧
                  u'.regs .nat [BN] "offset_n" = some ⟨fun i => i.1.val⟩ ∧
                  u'.regs .nat [BK] "offset_k" = some ⟨fun i => i.1.val⟩ ∧
                  HasReg u' dA [BK] "tiled_a")) →
            StmtsStruct R W (fun a => W a ∧ ¬False)
              [Stmt.assign .ptr [] "b_ptr"
                  (Op.ptrAdd Broadcast.nil (Op.ptrBase lora)
                    (Op.add NumericDType.int Broadcast.nil
                      (Op.mul NumericDType.int Broadcast.nil (Op.constNat l0).castNatToInt
                        (Op.ref .int [] "lora_index"))
                      (Op.mul NumericDType.nat Broadcast.nil
                        (Op.mul NumericDType.nat Broadcast.nil (Op.ref .nat [] "pid_sn")
                          (Op.ref .nat [] "split_n_length"))
                        (Op.constNat lk)).castNatToInt).castIntToNat),
               Stmt.assign .ptr [] "c_ptr"
                  (Op.ptrAdd Broadcast.nil (Op.ptrBase out)
                    (Op.add NumericDType.nat Broadcast.nil
                      (Op.mul NumericDType.nat Broadcast.nil (Op.ref .nat [] "cur_batch") (Op.constNat cm))
                      (Op.mul NumericDType.nat Broadcast.nil (Op.ref .nat [] "pid_sn")
                        (Op.ref .nat [] "split_n_length")))),
               Stmt.forRangeDyn "n" (Op.constNat 0) (Op.ref .nat [] "split_n_length") (Op.constNat BN)
                  ([Stmt.assign .nat [BN] "current_n"
                      (Op.add NumericDType.nat Broadcast.scalarL (Op.ref .nat [] "n")
                        (Op.ref .nat [BN] "offset_n")),
                    Stmt.assign .nat [BN] "current_n_c" (Op.ref .nat [BN] "current_n"),
                    Stmt.assign .bool [BN, BK] "b_ptr_mask"
                      (Op.boolAnd Broadcast.nil.consL.consR
                        (Op.lt ComparableDType.nat Broadcast.scalarR
                          (Op.expandDim (shape := [BN]) ⟨1, by simp⟩ (Op.ref .nat [BN] "current_n"))
                          (Op.ref .nat [] "split_n_length"))
                        (Op.lt ComparableDType.nat Broadcast.scalarR
                          (Op.expandDim (shape := [BK]) ⟨0, by simp⟩ (Op.ref .nat [BK] "offset_k"))
                          (Op.constNat K))),
                    Stmt.assign .bool [BN] "c_mask"
                      (Op.lt ComparableDType.nat Broadcast.scalarR (Op.ref .nat [BN] "current_n")
                        (Op.ref .nat [] "split_n_length")),
                    Stmt.assign dW [BN, BK] "tiled_b"
                      (Op.load dW
                        (MemAccess.ptr
                          (Op.ptrAdd Broadcast.nil.consL.consR
                            (Op.ptrAdd Broadcast.scalarL (Op.ref .ptr [] "b_ptr")
                              (Op.mul NumericDType.nat Broadcast.scalarR
                                (Op.expandDim (shape := [BN]) ⟨1, by simp⟩ (Op.ref .nat [BN] "current_n_c"))
                                (Op.constNat lk)))
                            (Op.mul NumericDType.nat Broadcast.scalarR
                              (Op.expandDim (shape := [BK]) ⟨0, by simp⟩ (Op.ref .nat [BK] "offset_k"))
                              (Op.constNat ln))))
                        (MaskOpt.maskOther (Op.ref .bool [BN, BK] "b_ptr_mask") zeroW))] ++ loopTail)]
              uL (fun _ => True) := by
          intro dA dW uL zeroW loopTail hZ hP hB hL hOK hON hSp hTA hTail
          obtain ⟨t, ht, hw, hp, hnp, hu, hQ, hloc⟩ :=
            loraExpandGemv_loop_stmts lora out N K l0 lk ln cm cn BN BK SN B hBN hSN
              idx loraIdx R W (hRlora hActive) (fun a h => (hWonly a h).2) zeroW hZ loopTail hTail
              uL hP hB hL hOK hON hSp hTA
          exact ⟨t, ht, hw, hp, hnp, hu, hQ, fun P s₂ hRP hag => by
            obtain ⟨t₂, ht₂, hag₂⟩ := hloc P s₂ hRP hag
            exact ⟨t₂, ht₂, agreeOn_mono (fun a h => Or.elim h Or.inl (fun ⟨hW, _⟩ => Or.inr hW)) hag₂⟩⟩
        -- Handle CAST_TYPE: `ifThen` when input_format = weight_format, `ifThenElse` when they differ
        first
        | (apply StmtsStruct.ifThen_constBool
            (Inv := fun u =>
              u.regs .nat [] "pid_sn" = some (Tile.scalar pid_sn) ∧
              u.regs .nat [] "cur_batch" = some (Tile.scalar cur_batch) ∧
              u.regs .int [] "lora_index" = some (Tile.scalar loraIdx) ∧
              u.regs .nat [BK] "offset_k" = some ⟨fun i => i.1.val⟩ ∧
              u.regs .nat [BN] "offset_n" = some ⟨fun i => i.1.val⟩ ∧
              u.regs .nat [] "split_n_length" = some (Tile.scalar splitLen) ∧
              HasReg u _ [BK] "tiled_a")
           · intro _
             apply StmtsStruct.assign_opaque
               (by rcases hTA1 with ⟨vA, hvA⟩; exact ⟨_, by simp [evalOp, BlockState.setReg, hvA]; rfl⟩)
               (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
             intro vACast
             exact StmtsStruct.nil ⟨by simp [BlockState.setReg, hP1], by simp [BlockState.setReg, hB1],
               by simp [BlockState.setReg, hL1], by simp [BlockState.setReg, hOK1],
               by simp [BlockState.setReg, hON1], by simp [BlockState.setReg],
               ⟨vACast, by simp [BlockState.setReg]⟩⟩
           · intro _
             exact ⟨by simp [BlockState.setReg, hP1], by simp [BlockState.setReg, hB1],
               by simp [BlockState.setReg, hL1], by simp [BlockState.setReg, hOK1],
               by simp [BlockState.setReg, hON1], by simp [BlockState.setReg],
               by rcases hTA1 with ⟨vA, hvA⟩; exact ⟨vA, by simp [BlockState.setReg, hvA]⟩⟩
           · intro u2 ⟨hP2, hB2, hL2, hOK2, hON2, hSp2, hTA2⟩ _ _ _
             apply hRunLoop u2 _ _ (fun _ => ⟨⟨_, by simp [evalOp]; rfl⟩, by simp [Op.SafeAt]⟩)
               hP2 hB2 hL2 hOK2 hON2 hSp2 hTA2
             intro u cur ⟨vA, hvA⟩ ⟨vB, hvB⟩ hbP hcP hSp hON hOK hCurN hCMask
             let cPtrsTile : Tile .ptr [BN] := ⟨fun i => (out, cur_batch * cm + pid_sn * splitLen + (cur + i.1.val) * cn)⟩
             let cMaskTile : Tile .bool [BN] := ⟨fun i => decide (cur + i.1.val < splitLen)⟩
             first
             | (-- Store inside ifThenElse ADD_INPUTS
                apply StmtsStruct.ifThenElse_constBool_hit
                  (HitBranch := fun a => ∃ ni : Fin BN, cur + ni.val < splitLen ∧
                    a = (out, cur_batch * cm + pid_sn * splitLen + (cur + ni.val) * cn))
                  (Inv := fun u' =>
                    u'.regs .ptr [] "b_ptr" = some (Tile.scalar (lora, ((l0 : Int) * loraIdx + ((pid_sn * splitLen * lk : Nat) : Int)).toNat)) ∧
                    u'.regs .ptr [] "c_ptr" = some (Tile.scalar (out, cur_batch * cm + pid_sn * splitLen)) ∧
                    u'.regs .nat [] "split_n_length" = some (Tile.scalar splitLen) ∧
                    u'.regs .nat [BN] "offset_n" = some ⟨fun i => i.1.val⟩ ∧
                    u'.regs .nat [BK] "offset_k" = some ⟨fun i => i.1.val⟩ ∧
                    HasReg u' _ [BK] "tiled_a")
                · intro hAddT
                  apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, hcP, hCurN, hCMask]; rfl⟩
                    (by
                      apply op_readsWithin_load_ptr_mask
                        (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                        (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                      intro ptrs hptrs ⟨ni, _⟩ ⟨ms, hms, hact⟩
                      have hP : ptrs = cPtrsTile := Option.some.inj (hptrs.symm.trans (by
                        simp only [evalOp, hcP, hCurN, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Tile.bop,
                          Tile.ptrAdd, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, cPtrsTile]))
                      have hM : ms = cMaskTile := Option.some.inj (hms.symm.trans (by simp [evalOp, hCMask, cMaskTile]))
                      subst hP; subst hM
                      exact hRout hActive hAddT (cur + ni.val) (of_decide_eq_true hact))
                  intro vOut
                  apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg, hvA, hvB]; rfl⟩
                    (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                  intro vAcc
                  apply StmtsStruct.store_ptr_mask
                    ⟨_, by simp [evalOp, BlockState.setReg]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                    (masks := cMaskTile) (by simp [evalOp, BlockState.setReg, hCMask, cMaskTile]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                    (ptrs := cPtrsTile) (by
                      simp only [evalOp, BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq,
                        not_false_eq_true, ne_eq, hcP, hCurN, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Tile.bop,
                        Tile.ptrAdd, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, cPtrsTile])
                    (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                  · intro ⟨ni, _⟩ hact; exact hWout hActive (cur + ni.val) (of_decide_eq_true hact)
                  · intro u3 hregs3 _ _ _ _
                    apply StmtsStruct.nil_hit
                    · intro a ⟨⟨ni, hlt, haEq⟩, hNotHit⟩
                      exact hNotHit ⟨(ni, PUnit.unit), decide_eq_true hlt, haEq.symm⟩
                    · exact ⟨by simp [hregs3, BlockState.setReg, hbP], by simp [hregs3, BlockState.setReg, hcP],
                        by simp [hregs3, BlockState.setReg, hSp], by simp [hregs3, BlockState.setReg, hON],
                        by simp [hregs3, BlockState.setReg, hOK], ⟨vA, by simp [hregs3, BlockState.setReg, hvA]⟩⟩
                · intro _
                  apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg, hvA, hvB]; rfl⟩
                    (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                  intro vAcc
                  apply StmtsStruct.store_ptr_mask
                    ⟨_, by simp [evalOp, BlockState.setReg]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                    (masks := cMaskTile) (by simp [evalOp, BlockState.setReg, hCMask, cMaskTile]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                    (ptrs := cPtrsTile) (by
                      simp only [evalOp, BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq,
                        not_false_eq_true, ne_eq, hcP, hCurN, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Tile.bop,
                        Tile.ptrAdd, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, cPtrsTile])
                    (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                  · intro ⟨ni, _⟩ hact; exact hWout hActive (cur + ni.val) (of_decide_eq_true hact)
                  · intro u3 hregs3 _ _ _ _
                    apply StmtsStruct.nil_hit
                    · intro a ⟨⟨ni, hlt, haEq⟩, hNotHit⟩
                      exact hNotHit ⟨(ni, PUnit.unit), decide_eq_true hlt, haEq.symm⟩
                    · exact ⟨by simp [hregs3, BlockState.setReg, hbP], by simp [hregs3, BlockState.setReg, hcP],
                        by simp [hregs3, BlockState.setReg, hSp], by simp [hregs3, BlockState.setReg, hON],
                        by simp [hregs3, BlockState.setReg, hOK], ⟨vA, by simp [hregs3, BlockState.setReg, hvA]⟩⟩
                · intro u3 hInv3 _ _ _
                  exact StmtsStruct.nil_hit (fun _ ⟨h1, h2⟩ => h2 h1) hInv3)
             | (-- Store after ifThenElse ADD_INPUTS
                apply StmtsStruct.ifThenElse_constBool_hit (HitBranch := fun _ => False)
                  (Inv := fun u' =>
                    u'.regs .ptr [] "b_ptr" = some (Tile.scalar (lora, ((l0 : Int) * loraIdx + ((pid_sn * splitLen * lk : Nat) : Int)).toNat)) ∧
                    u'.regs .ptr [] "c_ptr" = some (Tile.scalar (out, cur_batch * cm + pid_sn * splitLen)) ∧
                    u'.regs .nat [] "split_n_length" = some (Tile.scalar splitLen) ∧
                    u'.regs .nat [BN] "offset_n" = some ⟨fun i => i.1.val⟩ ∧
                    u'.regs .nat [BK] "offset_k" = some ⟨fun i => i.1.val⟩ ∧
                    u'.regs .nat [BN] "current_n" = some ⟨fun i => cur + i.1.val⟩ ∧
                    u'.regs .bool [BN] "c_mask" = some cMaskTile ∧
                    HasReg u' _ [BK] "tiled_a" ∧ HasReg u' _ [BN] "accumulator")
                · intro hAddT
                  apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, hcP, hCurN, hCMask]; rfl⟩
                    (by
                      apply op_readsWithin_load_ptr_mask
                        (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                        (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                      intro ptrs hptrs ⟨ni, _⟩ ⟨ms, hms, hact⟩
                      have hP : ptrs = cPtrsTile := Option.some.inj (hptrs.symm.trans (by
                        simp only [evalOp, hcP, hCurN, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Tile.bop,
                          Tile.ptrAdd, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, cPtrsTile]))
                      have hM : ms = cMaskTile := Option.some.inj (hms.symm.trans (by simp [evalOp, hCMask, cMaskTile]))
                      subst hP; subst hM
                      exact hRout hActive hAddT (cur + ni.val) (of_decide_eq_true hact))
                  intro vOut
                  apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg, hvA, hvB]; rfl⟩
                    (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                  intro vAcc
                  exact StmtsStruct.nil ⟨by simp [BlockState.setReg, hbP], by simp [BlockState.setReg, hcP],
                    by simp [BlockState.setReg, hSp], by simp [BlockState.setReg, hON],
                    by simp [BlockState.setReg, hOK], by simp [BlockState.setReg, hCurN],
                    by simp [BlockState.setReg, hCMask, cMaskTile],
                    ⟨vA, by simp [BlockState.setReg, hvA]⟩, ⟨vAcc, by simp [BlockState.setReg]⟩⟩
                · intro _
                  apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg, hvA, hvB]; rfl⟩
                    (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                  intro vAcc
                  exact StmtsStruct.nil ⟨by simp [BlockState.setReg, hbP], by simp [BlockState.setReg, hcP],
                    by simp [BlockState.setReg, hSp], by simp [BlockState.setReg, hON],
                    by simp [BlockState.setReg, hOK], by simp [BlockState.setReg, hCurN],
                    by simp [BlockState.setReg, hCMask, cMaskTile],
                    ⟨vA, by simp [BlockState.setReg, hvA]⟩, ⟨vAcc, by simp [BlockState.setReg]⟩⟩
                · intro u3 ⟨hbP3, hcP3, hSp3, hON3, hOK3, hCurN3, hCMask3, ⟨vA3, hvA3⟩, ⟨vAcc3, hvAcc3⟩⟩ _ _ _
                  apply StmtsStruct.store_ptr_mask
                    ⟨_, by simp [evalOp, hvAcc3]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                    (masks := cMaskTile) (by simp [evalOp, hCMask3]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                    (ptrs := cPtrsTile) (by
                      simp only [evalOp, hcP3, hCurN3, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Tile.bop,
                        Tile.ptrAdd, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, cPtrsTile])
                    (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                  · intro ⟨ni, _⟩ hact; exact hWout hActive (cur + ni.val) (of_decide_eq_true hact)
                  · intro u4 hregs4 _ _ _ _
                    apply StmtsStruct.nil_hit
                    · intro a ⟨⟨⟨ni, hlt, haEq⟩, _⟩, hNotHit⟩
                      exact hNotHit ⟨(ni, PUnit.unit), decide_eq_true hlt, haEq.symm⟩
                    · exact ⟨by simpa [hregs4] using hbP3, by simpa [hregs4] using hcP3,
                        by simpa [hregs4] using hSp3, by simpa [hregs4] using hON3,
                        by simpa [hregs4] using hOK3, ⟨vA3, by simpa [hregs4] using hvA3⟩⟩))
        | (apply StmtsStruct.ifThenElse_constBool_hit (HitBranch := fun a => W a ∧ ¬False) (Inv := fun _ => True)
           · intro _
             apply StmtsStruct.assign_opaque
               (by rcases hTA1 with ⟨vA, hvA⟩; exact ⟨_, by simp [evalOp, BlockState.setReg, hvA]; rfl⟩)
               (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
             intro vACast
             apply hRunLoop _ _ _ (fun _ => ⟨⟨_, by simp [evalOp]; rfl⟩, by simp [Op.SafeAt]⟩)
               (by simp [BlockState.setReg, hP1]) (by simp [BlockState.setReg, hB1])
               (by simp [BlockState.setReg, hL1]) (by simp [BlockState.setReg, hOK1])
               (by simp [BlockState.setReg, hON1]) (by simp [BlockState.setReg])
               ⟨vACast, by simp [BlockState.setReg]⟩
             intro u cur ⟨vA, hvA⟩ ⟨vB, hvB⟩ hbP hcP hSp hON hOK hCurN hCMask
             let cPtrsTile : Tile .ptr [BN] := ⟨fun i => (out, cur_batch * cm + pid_sn * splitLen + (cur + i.1.val) * cn)⟩
             let cMaskTile : Tile .bool [BN] := ⟨fun i => decide (cur + i.1.val < splitLen)⟩
             first
             | (apply StmtsStruct.ifThenElse_constBool_hit
                  (HitBranch := fun a => ∃ ni : Fin BN, cur + ni.val < splitLen ∧
                    a = (out, cur_batch * cm + pid_sn * splitLen + (cur + ni.val) * cn))
                  (Inv := fun u' =>
                    u'.regs .ptr [] "b_ptr" = some (Tile.scalar (lora, ((l0 : Int) * loraIdx + ((pid_sn * splitLen * lk : Nat) : Int)).toNat)) ∧
                    u'.regs .ptr [] "c_ptr" = some (Tile.scalar (out, cur_batch * cm + pid_sn * splitLen)) ∧
                    u'.regs .nat [] "split_n_length" = some (Tile.scalar splitLen) ∧
                    u'.regs .nat [BN] "offset_n" = some ⟨fun i => i.1.val⟩ ∧
                    u'.regs .nat [BK] "offset_k" = some ⟨fun i => i.1.val⟩ ∧
                    HasReg u' _ [BK] "tiled_a")
                · intro hAddT
                  apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, hcP, hCurN, hCMask]; rfl⟩
                    (by
                      apply op_readsWithin_load_ptr_mask
                        (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                        (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                      intro ptrs hptrs ⟨ni, _⟩ ⟨ms, hms, hact⟩
                      have hP : ptrs = cPtrsTile := Option.some.inj (hptrs.symm.trans (by
                        simp only [evalOp, hcP, hCurN, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Tile.bop,
                          Tile.ptrAdd, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, cPtrsTile]))
                      have hM : ms = cMaskTile := Option.some.inj (hms.symm.trans (by simp [evalOp, hCMask, cMaskTile]))
                      subst hP; subst hM
                      exact hRout hActive hAddT (cur + ni.val) (of_decide_eq_true hact))
                  intro vOut
                  apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg, hvA, hvB]; rfl⟩
                    (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                  intro vAcc
                  apply StmtsStruct.store_ptr_mask
                    ⟨_, by simp [evalOp, BlockState.setReg]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                    (masks := cMaskTile) (by simp [evalOp, BlockState.setReg, hCMask, cMaskTile]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                    (ptrs := cPtrsTile) (by
                      simp only [evalOp, BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq,
                        not_false_eq_true, ne_eq, hcP, hCurN, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Tile.bop,
                        Tile.ptrAdd, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, cPtrsTile])
                    (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                  · intro ⟨ni, _⟩ hact; exact hWout hActive (cur + ni.val) (of_decide_eq_true hact)
                  · intro u3 hregs3 _ _ _ _
                    apply StmtsStruct.nil_hit
                    · intro a ⟨⟨ni, hlt, haEq⟩, hNotHit⟩
                      exact hNotHit ⟨(ni, PUnit.unit), decide_eq_true hlt, haEq.symm⟩
                    · exact ⟨by simp [hregs3, BlockState.setReg, hbP], by simp [hregs3, BlockState.setReg, hcP],
                        by simp [hregs3, BlockState.setReg, hSp], by simp [hregs3, BlockState.setReg, hON],
                        by simp [hregs3, BlockState.setReg, hOK], ⟨vA, by simp [hregs3, BlockState.setReg, hvA]⟩⟩
                · intro _
                  apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg, hvA, hvB]; rfl⟩
                    (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                  intro vAcc
                  apply StmtsStruct.store_ptr_mask
                    ⟨_, by simp [evalOp, BlockState.setReg]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                    (masks := cMaskTile) (by simp [evalOp, BlockState.setReg, hCMask, cMaskTile]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                    (ptrs := cPtrsTile) (by
                      simp only [evalOp, BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq,
                        not_false_eq_true, ne_eq, hcP, hCurN, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Tile.bop,
                        Tile.ptrAdd, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, cPtrsTile])
                    (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                  · intro ⟨ni, _⟩ hact; exact hWout hActive (cur + ni.val) (of_decide_eq_true hact)
                  · intro u3 hregs3 _ _ _ _
                    apply StmtsStruct.nil_hit
                    · intro a ⟨⟨ni, hlt, haEq⟩, hNotHit⟩
                      exact hNotHit ⟨(ni, PUnit.unit), decide_eq_true hlt, haEq.symm⟩
                    · exact ⟨by simp [hregs3, BlockState.setReg, hbP], by simp [hregs3, BlockState.setReg, hcP],
                        by simp [hregs3, BlockState.setReg, hSp], by simp [hregs3, BlockState.setReg, hON],
                        by simp [hregs3, BlockState.setReg, hOK], ⟨vA, by simp [hregs3, BlockState.setReg, hvA]⟩⟩
                · intro u3 hInv3 _ _ _
                  exact StmtsStruct.nil_hit (fun _ ⟨h1, h2⟩ => h2 h1) hInv3)
             | (apply StmtsStruct.ifThenElse_constBool_hit (HitBranch := fun _ => False)
                  (Inv := fun u' =>
                    u'.regs .ptr [] "b_ptr" = some (Tile.scalar (lora, ((l0 : Int) * loraIdx + ((pid_sn * splitLen * lk : Nat) : Int)).toNat)) ∧
                    u'.regs .ptr [] "c_ptr" = some (Tile.scalar (out, cur_batch * cm + pid_sn * splitLen)) ∧
                    u'.regs .nat [] "split_n_length" = some (Tile.scalar splitLen) ∧
                    u'.regs .nat [BN] "offset_n" = some ⟨fun i => i.1.val⟩ ∧
                    u'.regs .nat [BK] "offset_k" = some ⟨fun i => i.1.val⟩ ∧
                    u'.regs .nat [BN] "current_n" = some ⟨fun i => cur + i.1.val⟩ ∧
                    u'.regs .bool [BN] "c_mask" = some cMaskTile ∧
                    HasReg u' _ [BK] "tiled_a" ∧ HasReg u' _ [BN] "accumulator")
                · intro hAddT
                  apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, hcP, hCurN, hCMask]; rfl⟩
                    (by
                      apply op_readsWithin_load_ptr_mask
                        (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                        (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                      intro ptrs hptrs ⟨ni, _⟩ ⟨ms, hms, hact⟩
                      have hP : ptrs = cPtrsTile := Option.some.inj (hptrs.symm.trans (by
                        simp only [evalOp, hcP, hCurN, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Tile.bop,
                          Tile.ptrAdd, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, cPtrsTile]))
                      have hM : ms = cMaskTile := Option.some.inj (hms.symm.trans (by simp [evalOp, hCMask, cMaskTile]))
                      subst hP; subst hM
                      exact hRout hActive hAddT (cur + ni.val) (of_decide_eq_true hact))
                  intro vOut
                  apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg, hvA, hvB]; rfl⟩
                    (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                  intro vAcc
                  exact StmtsStruct.nil ⟨by simp [BlockState.setReg, hbP], by simp [BlockState.setReg, hcP],
                    by simp [BlockState.setReg, hSp], by simp [BlockState.setReg, hON],
                    by simp [BlockState.setReg, hOK], by simp [BlockState.setReg, hCurN],
                    by simp [BlockState.setReg, hCMask, cMaskTile],
                    ⟨vA, by simp [BlockState.setReg, hvA]⟩, ⟨vAcc, by simp [BlockState.setReg]⟩⟩
                · intro _
                  apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg, hvA, hvB]; rfl⟩
                    (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                  intro vAcc
                  exact StmtsStruct.nil ⟨by simp [BlockState.setReg, hbP], by simp [BlockState.setReg, hcP],
                    by simp [BlockState.setReg, hSp], by simp [BlockState.setReg, hON],
                    by simp [BlockState.setReg, hOK], by simp [BlockState.setReg, hCurN],
                    by simp [BlockState.setReg, hCMask, cMaskTile],
                    ⟨vA, by simp [BlockState.setReg, hvA]⟩, ⟨vAcc, by simp [BlockState.setReg]⟩⟩
                · intro u3 ⟨hbP3, hcP3, hSp3, hON3, hOK3, hCurN3, hCMask3, ⟨vA3, hvA3⟩, ⟨vAcc3, hvAcc3⟩⟩ _ _ _
                  apply StmtsStruct.store_ptr_mask
                    ⟨_, by simp [evalOp, hvAcc3]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                    (masks := cMaskTile) (by simp [evalOp, hCMask3]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                    (ptrs := cPtrsTile) (by
                      simp only [evalOp, hcP3, hCurN3, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Tile.bop,
                        Tile.ptrAdd, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, cPtrsTile])
                    (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                  · intro ⟨ni, _⟩ hact; exact hWout hActive (cur + ni.val) (of_decide_eq_true hact)
                  · intro u4 hregs4 _ _ _ _
                    apply StmtsStruct.nil_hit
                    · intro a ⟨⟨⟨ni, hlt, haEq⟩, _⟩, hNotHit⟩
                      exact hNotHit ⟨(ni, PUnit.unit), decide_eq_true hlt, haEq.symm⟩
                    · exact ⟨by simpa [hregs4] using hbP3, by simpa [hregs4] using hcP3,
                        by simpa [hregs4] using hSp3, by simpa [hregs4] using hON3,
                        by simpa [hregs4] using hOK3, ⟨vA3, by simpa [hregs4] using hvA3⟩⟩)
           · intro _
             apply hRunLoop _ _ _ (fun _ => ⟨⟨_, by simp [evalOp]; rfl⟩, by simp [Op.SafeAt]⟩)
               (by simp [BlockState.setReg, hP1]) (by simp [BlockState.setReg, hB1])
               (by simp [BlockState.setReg, hL1]) (by simp [BlockState.setReg, hOK1])
               (by simp [BlockState.setReg, hON1]) (by simp [BlockState.setReg])
               (by rcases hTA1 with ⟨vA, hvA⟩; exact ⟨vA, by simp [BlockState.setReg, hvA]⟩)
             intro u cur ⟨vA, hvA⟩ ⟨vB, hvB⟩ hbP hcP hSp hON hOK hCurN hCMask
             let cPtrsTile : Tile .ptr [BN] := ⟨fun i => (out, cur_batch * cm + pid_sn * splitLen + (cur + i.1.val) * cn)⟩
             let cMaskTile : Tile .bool [BN] := ⟨fun i => decide (cur + i.1.val < splitLen)⟩
             first
             | (apply StmtsStruct.ifThenElse_constBool_hit
                  (HitBranch := fun a => ∃ ni : Fin BN, cur + ni.val < splitLen ∧
                    a = (out, cur_batch * cm + pid_sn * splitLen + (cur + ni.val) * cn))
                  (Inv := fun u' =>
                    u'.regs .ptr [] "b_ptr" = some (Tile.scalar (lora, ((l0 : Int) * loraIdx + ((pid_sn * splitLen * lk : Nat) : Int)).toNat)) ∧
                    u'.regs .ptr [] "c_ptr" = some (Tile.scalar (out, cur_batch * cm + pid_sn * splitLen)) ∧
                    u'.regs .nat [] "split_n_length" = some (Tile.scalar splitLen) ∧
                    u'.regs .nat [BN] "offset_n" = some ⟨fun i => i.1.val⟩ ∧
                    u'.regs .nat [BK] "offset_k" = some ⟨fun i => i.1.val⟩ ∧
                    HasReg u' _ [BK] "tiled_a")
                · intro hAddT
                  apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, hcP, hCurN, hCMask]; rfl⟩
                    (by
                      apply op_readsWithin_load_ptr_mask
                        (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                        (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                      intro ptrs hptrs ⟨ni, _⟩ ⟨ms, hms, hact⟩
                      have hP : ptrs = cPtrsTile := Option.some.inj (hptrs.symm.trans (by
                        simp only [evalOp, hcP, hCurN, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Tile.bop,
                          Tile.ptrAdd, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, cPtrsTile]))
                      have hM : ms = cMaskTile := Option.some.inj (hms.symm.trans (by simp [evalOp, hCMask, cMaskTile]))
                      subst hP; subst hM
                      exact hRout hActive hAddT (cur + ni.val) (of_decide_eq_true hact))
                  intro vOut
                  apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg, hvA, hvB]; rfl⟩
                    (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                  intro vAcc
                  apply StmtsStruct.store_ptr_mask
                    ⟨_, by simp [evalOp, BlockState.setReg]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                    (masks := cMaskTile) (by simp [evalOp, BlockState.setReg, hCMask, cMaskTile]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                    (ptrs := cPtrsTile) (by
                      simp only [evalOp, BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq,
                        not_false_eq_true, ne_eq, hcP, hCurN, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Tile.bop,
                        Tile.ptrAdd, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, cPtrsTile])
                    (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                  · intro ⟨ni, _⟩ hact; exact hWout hActive (cur + ni.val) (of_decide_eq_true hact)
                  · intro u3 hregs3 _ _ _ _
                    apply StmtsStruct.nil_hit
                    · intro a ⟨⟨ni, hlt, haEq⟩, hNotHit⟩
                      exact hNotHit ⟨(ni, PUnit.unit), decide_eq_true hlt, haEq.symm⟩
                    · exact ⟨by simp [hregs3, BlockState.setReg, hbP], by simp [hregs3, BlockState.setReg, hcP],
                        by simp [hregs3, BlockState.setReg, hSp], by simp [hregs3, BlockState.setReg, hON],
                        by simp [hregs3, BlockState.setReg, hOK], ⟨vA, by simp [hregs3, BlockState.setReg, hvA]⟩⟩
                · intro _
                  apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg, hvA, hvB]; rfl⟩
                    (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                  intro vAcc
                  apply StmtsStruct.store_ptr_mask
                    ⟨_, by simp [evalOp, BlockState.setReg]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                    (masks := cMaskTile) (by simp [evalOp, BlockState.setReg, hCMask, cMaskTile]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                    (ptrs := cPtrsTile) (by
                      simp only [evalOp, BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq,
                        not_false_eq_true, ne_eq, hcP, hCurN, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Tile.bop,
                        Tile.ptrAdd, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, cPtrsTile])
                    (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                  · intro ⟨ni, _⟩ hact; exact hWout hActive (cur + ni.val) (of_decide_eq_true hact)
                  · intro u3 hregs3 _ _ _ _
                    apply StmtsStruct.nil_hit
                    · intro a ⟨⟨ni, hlt, haEq⟩, hNotHit⟩
                      exact hNotHit ⟨(ni, PUnit.unit), decide_eq_true hlt, haEq.symm⟩
                    · exact ⟨by simp [hregs3, BlockState.setReg, hbP], by simp [hregs3, BlockState.setReg, hcP],
                        by simp [hregs3, BlockState.setReg, hSp], by simp [hregs3, BlockState.setReg, hON],
                        by simp [hregs3, BlockState.setReg, hOK], ⟨vA, by simp [hregs3, BlockState.setReg, hvA]⟩⟩
                · intro u3 hInv3 _ _ _
                  exact StmtsStruct.nil_hit (fun _ ⟨h1, h2⟩ => h2 h1) hInv3)
             | (apply StmtsStruct.ifThenElse_constBool_hit (HitBranch := fun _ => False)
                  (Inv := fun u' =>
                    u'.regs .ptr [] "b_ptr" = some (Tile.scalar (lora, ((l0 : Int) * loraIdx + ((pid_sn * splitLen * lk : Nat) : Int)).toNat)) ∧
                    u'.regs .ptr [] "c_ptr" = some (Tile.scalar (out, cur_batch * cm + pid_sn * splitLen)) ∧
                    u'.regs .nat [] "split_n_length" = some (Tile.scalar splitLen) ∧
                    u'.regs .nat [BN] "offset_n" = some ⟨fun i => i.1.val⟩ ∧
                    u'.regs .nat [BK] "offset_k" = some ⟨fun i => i.1.val⟩ ∧
                    u'.regs .nat [BN] "current_n" = some ⟨fun i => cur + i.1.val⟩ ∧
                    u'.regs .bool [BN] "c_mask" = some cMaskTile ∧
                    HasReg u' _ [BK] "tiled_a" ∧ HasReg u' _ [BN] "accumulator")
                · intro hAddT
                  apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, hcP, hCurN, hCMask]; rfl⟩
                    (by
                      apply op_readsWithin_load_ptr_mask
                        (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                        (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                      intro ptrs hptrs ⟨ni, _⟩ ⟨ms, hms, hact⟩
                      have hP : ptrs = cPtrsTile := Option.some.inj (hptrs.symm.trans (by
                        simp only [evalOp, hcP, hCurN, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Tile.bop,
                          Tile.ptrAdd, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, cPtrsTile]))
                      have hM : ms = cMaskTile := Option.some.inj (hms.symm.trans (by simp [evalOp, hCMask, cMaskTile]))
                      subst hP; subst hM
                      exact hRout hActive hAddT (cur + ni.val) (of_decide_eq_true hact))
                  intro vOut
                  apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg, hvA, hvB]; rfl⟩
                    (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                  intro vAcc
                  exact StmtsStruct.nil ⟨by simp [BlockState.setReg, hbP], by simp [BlockState.setReg, hcP],
                    by simp [BlockState.setReg, hSp], by simp [BlockState.setReg, hON],
                    by simp [BlockState.setReg, hOK], by simp [BlockState.setReg, hCurN],
                    by simp [BlockState.setReg, hCMask, cMaskTile],
                    ⟨vA, by simp [BlockState.setReg, hvA]⟩, ⟨vAcc, by simp [BlockState.setReg]⟩⟩
                · intro _
                  apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg, hvA, hvB]; rfl⟩
                    (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                  intro vAcc
                  exact StmtsStruct.nil ⟨by simp [BlockState.setReg, hbP], by simp [BlockState.setReg, hcP],
                    by simp [BlockState.setReg, hSp], by simp [BlockState.setReg, hON],
                    by simp [BlockState.setReg, hOK], by simp [BlockState.setReg, hCurN],
                    by simp [BlockState.setReg, hCMask, cMaskTile],
                    ⟨vA, by simp [BlockState.setReg, hvA]⟩, ⟨vAcc, by simp [BlockState.setReg]⟩⟩
                · intro u3 ⟨hbP3, hcP3, hSp3, hON3, hOK3, hCurN3, hCMask3, ⟨vA3, hvA3⟩, ⟨vAcc3, hvAcc3⟩⟩ _ _ _
                  apply StmtsStruct.store_ptr_mask
                    ⟨_, by simp [evalOp, hvAcc3]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                    (masks := cMaskTile) (by simp [evalOp, hCMask3]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                    (ptrs := cPtrsTile) (by
                      simp only [evalOp, hcP3, hCurN3, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Tile.bop,
                        Tile.ptrAdd, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, cPtrsTile])
                    (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                  · intro ⟨ni, _⟩ hact; exact hWout hActive (cur + ni.val) (of_decide_eq_true hact)
                  · intro u4 hregs4 _ _ _ _
                    apply StmtsStruct.nil_hit
                    · intro a ⟨⟨⟨ni, hlt, haEq⟩, _⟩, hNotHit⟩
                      exact hNotHit ⟨(ni, PUnit.unit), decide_eq_true hlt, haEq.symm⟩
                    · exact ⟨by simpa [hregs4] using hbP3, by simpa [hregs4] using hcP3,
                        by simpa [hregs4] using hSp3, by simpa [hregs4] using hON3,
                        by simpa [hregs4] using hOK3, ⟨vA3, by simpa [hregs4] using hvA3⟩⟩)
           · intro _ _ _ _ _
             exact StmtsStruct.nil_hit (fun _ ⟨h1, h2⟩ => h2 h1) trivial)
    · intro _; trivial
    · intro _ _ _ _ _
      apply StmtsStruct.nil_hit
      · intro a ⟨hWa, hNotB⟩
        exact hNotB ⟨decide_eq_true (hWonly a hWa).1, hWa⟩
      · trivial)

/-- Structural opaque-FP whole-grid theorem for `lora_expand_gemv`
    (`LoraExpandGemv.Pasted.originalKernel`), covering ALL `(input_format, weight_format,
    output_format, index_storage)` profiles and ALL `(EVEN_K, ADD_INPUTS, CAST_TYPE)` flags.
    Host launcher `_bgmv_expand` (`lora_expand_gemv.py:109-141`) checks `B > 0`, `N > 0`, `N ≤ C`,
    nonnegative adapter indices (`lora_index = -1 ∨ 0 ≤ lora_index < L`, line 130), separate
    backing storage between output and read operands (lines 116-124), and launches `(N, B)` with
    `SPLIT_N = N`, `cm_stride = C`, `cn_stride = 1`.
    The theorem requires `0 < BN`, `0 < SN`, `cn = 1`, `SN * cdiv(N, SN) ≤ cm`, and
    `lora_index = -1 ∨ 0 ≤ lora_index` for each batch row `cur_batch < B` (no region-distinctness
    premise is required beyond the layout bounds). -/
theorem loraExpandGemv_structural
    (ifmt wfmt ofmt : VeriTile.Bench.TritonBenchG.LoraExpandGemv.FPValue.OutputFormat)
    (ix : VeriTile.Bench.Repairs.LoraExpandGemv.Pasted.IndexStorage)
    (inp lora out idxR : RegionName)
    (N K xm xk l0 lk ln cm cn BN BK SN B : Nat) (EVEN_K ADD_INPUTS CAST_TYPE : Bool)
    (hBN : 0 < BN) (hSN : 0 < SN) (hcn : cn = 1)
    (hcm : SN * ((N + SN - 1) / SN) ≤ cm)
    (s : BlockState)
    (hLoraIdx : ∀ b : Nat, b < B →
      s.readMemValue .int idxR b = -1 ∨ 0 ≤ s.readMemValue .int idxR b) :
    GridStructural
      (VeriTile.Bench.Repairs.LoraExpandGemv.Pasted.originalKernel ifmt wfmt ofmt ix
        inp lora out idxR N K xm xk l0 lk ln cm cn BN BK SN EVEN_K ADD_INPUTS CAST_TYPE)
      ⟨[SN, B]⟩ s
      (loraExpandGemvWrites out idxR N cm cn SN B s)
      (loraExpandGemvReadDom inp lora out idxR N K xm xk l0 lk ln cm cn BK SN B EVEN_K ADD_INPUTS s) ∧
    (∀ idx a, loraExpandGemvWrites out idxR N cm cn SN B s idx a → a.1 = out ∧ a.2 < B * cm) := by
  refine ⟨?_, loraExpandGemv_foot_inBounds out idxR N cm cn SN B hcn hcm s⟩
  have halg := loraExpandGemv_toAlgorithm_ok ifmt wfmt ofmt ix inp lora out idxR
    N K xm xk l0 lk ln cm cn BN BK SN EVEN_K ADD_INPUTS CAST_TYPE
  apply GridStructural.ofProgramStatic halg
    (staticWrites := loraExpandGemvStaticWrites out N cm cn SN B)
  · intro idx a ⟨_, hr, nOff, hnLt, ho⟩; exact ⟨hr, nOff, hnLt, ho⟩
  · intro idx
    apply StmtsStruct.toProgramStructural
    have hNonneg : s.readMemValue .int idxR (idx.toPids 1) ≠ -1 →
        0 ≤ s.readMemValue .int idxR (idx.toPids 1) := by
      intro hne
      rcases hLoraIdx (idx.toPids 1) (gridIndex2D_pid1_lt idx) with hm1 | hge
      · exact absurd hm1 hne
      · exact hge
    exact loraExpandGemv_stmtsStruct_gen ifmt wfmt ofmt ix inp lora out idxR
      N K xm xk l0 lk ln cm cn BN BK SN B EVEN_K ADD_INPUTS CAST_TYPE hBN hSN
      idx (s.withGridIndex idx) rfl rfl
      (loraExpandGemvReadDom inp lora out idxR N K xm xk l0 lk ln cm cn BK SN B EVEN_K ADD_INPUTS s idx)
      (loraExpandGemvWrites out idxR N cm cn SN B s idx)
      (Or.inl (Or.inl rfl))
      (fun hAct ki hK => Or.inl (Or.inr ⟨hAct, rfl, ki, hK, rfl⟩))
      (fun hAct nOff ki hnLt hkiLt => by
        refine Or.inr (Or.inl ⟨hAct, rfl, nOff, ki, hnLt, hkiLt, ?_⟩)
        have hge : 0 ≤ s.readMemValue .int idxR (idx.toPids 1) := hNonneg hAct
        have hEq : ((l0 : Int) * s.readMemValue .int idxR (idx.toPids 1) +
            ((idx.toPids 0 * ((N + SN - 1) / SN) * lk : Nat) : Int)).toNat =
            l0 * (s.readMemValue .int idxR (idx.toPids 1)).toNat +
              idx.toPids 0 * ((N + SN - 1) / SN) * lk := by
          have hl : s.readMemValue .int idxR (idx.toPids 1) =
              ((s.readMemValue .int idxR (idx.toPids 1)).toNat : Int) :=
            (Int.toNat_of_nonneg hge).symm
          conv_lhs => rw [hl]
          rw [← Int.natCast_mul, ← Int.natCast_add, Int.toNat_natCast]
        dsimp only [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids,
          BlockState.readMemValue, BlockState.readMemTyped, BlockState.readMemAs] at hEq ⊢
        rw [hEq])
      (fun hAct hAddT nOff hnLt => Or.inr (Or.inr ⟨hAct, hAddT, rfl, nOff, hnLt, rfl⟩))
      (fun hAct nOff hnLt => ⟨hAct, rfl, nOff, hnLt, rfl⟩)
      (fun _ h => h)
  · intro m _ j _ _ _ F_j hExecJ
    let stJ := ({ s with mem := m } : BlockState).withGridIndex j
    have hSt := loraExpandGemv_stmtsStruct_gen ifmt wfmt ofmt ix inp lora out idxR
      N K xm xk l0 lk ln cm cn BN BK SN B EVEN_K ADD_INPUTS CAST_TYPE hBN hSN
      j stJ rfl rfl
      (fun _ => True)
      (fun a => stJ.readMemValue .int idxR (j.toPids 1) ≠ -1 ∧ loraExpandGemvStaticWrites out N cm cn SN B j a)
      trivial (fun _ _ _ => trivial) (fun _ _ _ _ _ => trivial) (fun _ _ _ _ => trivial)
      (fun hAct nOff hnLt => ⟨hAct, rfl, nOff, hnLt, rfl⟩)
      (fun _ ⟨hAct, hr, nOff, hnLt, ho⟩ => ⟨hAct, hr, nOff, hnLt, ho⟩)
    obtain ⟨F0, hExec0, hWrite0, _, _, _, _, _⟩ := hSt
    have hEqF : F_j = F0 := Option.some.inj (hExecJ.symm.trans hExec0)
    rw [hEqF]
    intro r o hNotStatic
    exact hWrite0 r o (fun ⟨_, hs⟩ => hNotStatic hs)
  · exact loraExpandGemv_staticWrites_disjoint out N cm cn SN B hcn hcm

/-- Structural opaque-FP whole-grid corollary for `LoraExpandGemv.Branches.source`
    (also covers `ByteSeparated.source`, which is definitionally equal). -/
theorem loraExpandGemv_branches_source_structural
    (profile : VeriTile.Bench.TritonBenchG.LoraExpandGemv.Branches.InputProfile)
    (outFmt : VeriTile.Bench.TritonBenchG.LoraExpandGemv.FPValue.OutputFormat)
    (p : VeriTile.Bench.TritonBenchG.LoraExpandGemv.Branches.Parameters) (B : Nat)
    (hBN : 0 < p.blockRows) (hSN : 0 < p.splits) (hcn : p.outputStride = 1)
    (hcm : p.splits * ((p.outputSize + p.splits - 1) / p.splits) ≤ p.outputBatchStride)
    (s : BlockState)
    (hLoraIdx : ∀ b : Nat, b < B →
      s.readMemValue .int p.indices.cast b = -1 ∨ 0 ≤ s.readMemValue .int p.indices.cast b) :
    GridStructural
      (VeriTile.Bench.TritonBenchG.LoraExpandGemv.Branches.source profile outFmt p)
      ⟨[p.splits, B]⟩ s
      (loraExpandGemvWrites p.output p.indices.cast p.outputSize p.outputBatchStride p.outputStride p.splits B s)
      (loraExpandGemvReadDom p.input p.weight p.output p.indices.cast p.outputSize p.inner
        p.inputBatchStride p.inputInnerStride p.loraStride p.weightRowStride p.weightInnerStride
        p.outputBatchStride p.outputStride p.blockInner p.splits B p.evenK p.addInputs s) ∧
    (∀ idx a, loraExpandGemvWrites p.output p.indices.cast p.outputSize p.outputBatchStride p.outputStride p.splits B s idx a →
      a.1 = p.output ∧ a.2 < B * p.outputBatchStride) :=
  loraExpandGemv_structural
    (VeriTile.Bench.TritonBenchG.LoraExpandGemv.Branches.inputFormat profile)
    (VeriTile.Bench.TritonBenchG.LoraExpandGemv.Branches.weightFormat profile)
    outFmt .i64 p.input p.weight p.output p.indices.cast p.outputSize p.inner
    p.inputBatchStride p.inputInnerStride p.loraStride p.weightRowStride p.weightInnerStride
    p.outputBatchStride p.outputStride p.blockRows p.blockInner p.splits B
    p.evenK p.addInputs p.castType hBN hSN hcn hcm s hLoraIdx

/-- Structural opaque-FP whole-grid corollary for `LoraExpandGemv.ByteSeparated.fullSource`. -/
theorem loraExpandGemv_fullSource_structural
    (p : VeriTile.Bench.TritonBenchG.LoraExpandGemv.Branches.Parameters) (B : Nat)
    (hBN : 0 < p.blockRows) (hSN : 0 < p.splits) (hcn : p.outputStride = 1)
    (hcm : p.splits * ((p.outputSize + p.splits - 1) / p.splits) ≤ p.outputBatchStride)
    (s : BlockState)
    (hLoraIdx : ∀ b : Nat, b < B →
      s.readMemValue .int p.indices.cast b = -1 ∨ 0 ≤ s.readMemValue .int p.indices.cast b) :
    GridStructural
      (VeriTile.Bench.Repairs.LoraExpandGemv.ByteSeparated.fullSource p)
      ⟨[p.splits, B]⟩ s
      (loraExpandGemvWrites p.output p.indices.cast p.outputSize p.outputBatchStride p.outputStride p.splits B s)
      (loraExpandGemvReadDom p.input p.weight p.output p.indices.cast p.outputSize p.inner
        p.inputBatchStride p.inputInnerStride p.loraStride p.weightRowStride p.weightInnerStride
        p.outputBatchStride p.outputStride p.blockInner p.splits B p.evenK p.addInputs s) ∧
    (∀ idx a, loraExpandGemvWrites p.output p.indices.cast p.outputSize p.outputBatchStride p.outputStride p.splits B s idx a →
      a.1 = p.output ∧ a.2 < B * p.outputBatchStride) :=
  loraExpandGemv_branches_source_structural .singleHalf .single p B hBN hSN hcn hcm s hLoraIdx

/-! ## Row 10: `sgmv_expand_slice` (`SgmvExpandSlice.Pasted.originalKernel` / `SgmvExpandSlice.kernel`) -/

/-- Exact `toAlgorithm?` projection for `SgmvExpandSlice.Pasted.originalKernel` across all
    `(input_dtype, weight_format, output_format, starts_width, lengths_width, adapters_width)`
    profiles and boolean flags. -/
theorem sgmvExpandSlice_toAlgorithm_ok
    (inDtype : FloatDType)
    (wfmt : VeriTile.Bench.Repairs.SgmvExpandSlice.LowFormat)
    (ofmt : VeriTile.Bench.Repairs.SgmvExpandSlice.ScalarFormat)
    (sw lw aw : VeriTile.Bench.Repairs.SgmvExpandSlice.MetadataWidth)
    (inp lora out starts lens adaps : RegionName)
    (N K xm xk l0 lk ln cm cn so batch BM BN BK : Nat) (EVEN_K ADD_INPUTS : Bool) :
    (VeriTile.Bench.Repairs.SgmvExpandSlice.Pasted.originalKernel inDtype wfmt ofmt sw lw aw
      inp lora out starts lens adaps N K xm xk l0 lk ln cm cn so batch BM BN BK EVEN_K ADD_INPUTS).toAlgorithm? =
    Except.ok (VeriTile.Bench.Repairs.SgmvExpandSlice.Pasted.originalKernel inDtype wfmt ofmt sw lw aw
      inp lora out starts lens adaps N K xm xk l0 lk ln cm cn so batch BM BN BK EVEN_K ADD_INPUTS).toAlgKernel := by
  apply toAlgorithm?_eq_ok_toAlgKernel
  cases inDtype <;> cases wfmt <;> cases ofmt <;> cases sw <;> cases lw <;> cases aw <;>
    exact ⟨_, by
      simp only [VeriTile.Bench.Repairs.SgmvExpandSlice.Pasted.originalKernel,
        VeriTile.Bench.Repairs.SgmvExpandSlice.Pasted.callSignature,
        VeriTile.Bench.Repairs.SgmvExpandSlice.LowFormat.scalar,
        VeriTile.Bench.Repairs.SgmvExpandSlice.ScalarFormat.dtype,
        ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
        ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType,
        Except.bind, bind, ↓reduceIte]; rfl⟩

private theorem sgmvExpandSlice_toAlgKernel_meta_eq
    (inDtype : FloatDType)
    (wfmt : VeriTile.Bench.Repairs.SgmvExpandSlice.LowFormat)
    (ofmt : VeriTile.Bench.Repairs.SgmvExpandSlice.ScalarFormat)
    (sw lw aw : VeriTile.Bench.Repairs.SgmvExpandSlice.MetadataWidth)
    (inp lora out starts lens adaps : RegionName)
    (N K xm xk l0 lk ln cm cn so batch BM BN BK : Nat) (EVEN_K ADD_INPUTS : Bool) :
    (VeriTile.Bench.Repairs.SgmvExpandSlice.Pasted.originalKernel inDtype wfmt ofmt sw lw aw
      inp lora out starts lens adaps N K xm xk l0 lk ln cm cn so batch BM BN BK EVEN_K ADD_INPUTS).toAlgKernel =
    (VeriTile.Bench.Repairs.SgmvExpandSlice.Pasted.originalKernel inDtype wfmt ofmt .w32 .w32 .w32
      inp lora out starts lens adaps N K xm xk l0 lk ln cm cn so batch BM BN BK EVEN_K ADD_INPUTS).toAlgKernel := by
  cases inDtype <;> cases wfmt <;> cases ofmt <;> cases sw <;> cases lw <;> cases aw <;>
    simp only [VeriTile.Bench.Repairs.SgmvExpandSlice.Pasted.originalKernel,
      VeriTile.Bench.Repairs.SgmvExpandSlice.Pasted.callSignature,
      VeriTile.Bench.Repairs.SgmvExpandSlice.LowFormat.scalar,
      VeriTile.Bench.Repairs.SgmvExpandSlice.ScalarFormat.dtype,
      ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
      ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
      ComputeDType.eraseDType, Except.bind, bind, ↓reduceIte]

/-- State-aware owned output write footprint for `sgmv_expand_slice` on 1D grid `⟨[G]⟩`:
    empty when `M ≤ 0`, `pid_m * BM ≥ M`, or `lora_index == -1`; otherwise the exact
    `(BM, BN)` output tile shifted by `(cur_seq_start, slice_offset)` clamped to `(M, N)`. -/
def sgmvExpandSliceWrites (out starts lens adaps : RegionName)
    (N cm cn so batch BM BN G : Nat) (s : BlockState)
    (idx : GridIndex ⟨[G]⟩) : WriteFootprint :=
  let ctaN := (N + BN - 1) / BN
  let pm := idx.toPids 0 / ctaN
  let pn := idx.toPids 0 % ctaN
  let M := s.readMemValue .int lens batch
  let loraIdx := s.readMemValue .int adaps batch
  let seqStart := s.readMemValue .int starts batch
  fun a =>
    0 < M ∧ ((pm * BM : Nat) : Int) < M ∧ loraIdx ≠ -1 ∧
    a.1 = out ∧
    ∃ (mi : Fin BM) (ni : Fin BN),
      pm * BM + mi.val < M.toNat ∧ pn * BN + ni.val < N ∧
      a.2 = (seqStart.toNat + pm * BM + mi.val) * cm + (so + pn * BN + ni.val) * cn

/-- Tight per-program read domain for `sgmv_expand_slice` on 1D grid `⟨[G]⟩`
    (balanced 6-way binary Or-tree, max nesting depth 2):
    reads `(seq_lens, batch)`, conditionally `(lora_indices, batch)` and `(b_seq_start_loc, batch)`,
    and when active reads only this tile's `(input_ptr, lora_ptr)` K-strips plus (when `ADD_INPUTS`)
    its owned output tile in `out_ptr`. -/
def sgmvExpandSliceReadDom (inp lora out starts lens adaps : RegionName)
    (N K xm xk l0 lk ln cm cn so batch BM BN BK G : Nat) (EVEN_K ADD_INPUTS : Bool)
    (s : BlockState) (idx : GridIndex ⟨[G]⟩) : WriteFootprint :=
  let ctaN := (N + BN - 1) / BN
  let pm := idx.toPids 0 / ctaN
  let pn := idx.toPids 0 % ctaN
  let M := s.readMemValue .int lens batch
  let loraIdx := s.readMemValue .int adaps batch
  let seqStart := s.readMemValue .int starts batch
  fun a =>
    (((a = (lens, batch)) ∨
      (0 < M ∧ ((pm * BM : Nat) : Int) < M ∧ a = (adaps, batch))) ∨
     (0 < M ∧ ((pm * BM : Nat) : Int) < M ∧ loraIdx ≠ -1 ∧ a = (starts, batch))) ∨
    (((0 < M ∧ ((pm * BM : Nat) : Int) < M ∧ loraIdx ≠ -1 ∧ a.1 = inp ∧
       ∃ (mi : Fin BM) (kStep : Nat) (ki : Fin BK),
         kStep < (K + BK - 1) / BK ∧ (EVEN_K = Bool.true ∨ kStep * BK + ki.val < K) ∧
         a.2 = seqStart.toNat * xm + ((pm * BM + mi.val) % M.toNat) * xm +
           (if kStep * BK + ki.val < K then kStep * BK + ki.val else 0) * xk) ∨
      (0 < M ∧ ((pm * BM : Nat) : Int) < M ∧ loraIdx ≠ -1 ∧ a.1 = lora ∧
       ∃ (ni : Fin BN) (kStep : Nat) (ki : Fin BK),
         kStep < (K + BK - 1) / BK ∧ (EVEN_K = Bool.true ∨ kStep * BK + ki.val < K) ∧
         a.2 = l0 * loraIdx.toNat +
           (if kStep * BK + ki.val < K then kStep * BK + ki.val else 0) * ln +
           ((pn * BN + ni.val) % N) * lk)) ∨
     (0 < M ∧ ((pm * BM : Nat) : Int) < M ∧ loraIdx ≠ -1 ∧ ADD_INPUTS = Bool.true ∧ a.1 = out ∧
      ∃ (mi : Fin BM) (ni : Fin BN),
        pm * BM + mi.val < M.toNat ∧ pn * BN + ni.val < N ∧
        a.2 = (seqStart.toNat + pm * BM + mi.val) * cm + (so + pn * BN + ni.val) * cn))

/-- Per-kernel in-bounds write theorem for `sgmv_expand_slice`:
    every written cell lies inside the wrapper-allocated `(outRows, cm)` output extent `outRows * cm`
    under `0 < cn`, `(so + N) * cn ≤ cm`, and active segment fit `seqStart.toNat + M.toNat ≤ outRows`
    (matching host `sgmv_expand_slice.py:131, 161`). -/
theorem sgmvExpandSlice_foot_inBounds
    (out starts lens adaps : RegionName) (N cm cn so batch BM BN G outRows : Nat)
    (hcn : 0 < cn) (hcm : (so + N) * cn ≤ cm) (s : BlockState)
    (hSegFit : 0 < s.readMemValue .int lens batch → s.readMemValue .int adaps batch ≠ -1 →
      (s.readMemValue .int starts batch).toNat + (s.readMemValue .int lens batch).toNat ≤ outRows)
    (idx : GridIndex ⟨[G]⟩) (a : RegionName × Nat)
    (h : sgmvExpandSliceWrites out starts lens adaps N cm cn so batch BM BN G s idx a) :
    a.1 = out ∧ a.2 < outRows * cm := by
  rcases h with ⟨hM, _, hLora, hr, mi, ni, hmLt, hnLt, ho⟩
  refine ⟨hr, ?_⟩
  rw [ho]
  have hfit := hSegFit hM hLora
  have hrow : (s.readMemValue .int starts batch).toNat +
      idx.toPids 0 / ((N + BN - 1) / BN) * BM + mi.val < outRows := by omega
  have hcol : (so + (idx.toPids 0 % ((N + BN - 1) / BN) * BN + ni.val)) * cn < cm := by
    have hlt : so + (idx.toPids 0 % ((N + BN - 1) / BN) * BN + ni.val) < so + N := by omega
    exact lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hlt hcn) hcm
  have hcol' : (so + idx.toPids 0 % ((N + BN - 1) / BN) * BN + ni.val) * cn < cm := by
    simpa [Nat.add_assoc] using hcol
  exact row_col_lt_mul hrow hcol'

private theorem sgmvExpandSlice_writes_disjoint
    (out starts lens adaps : RegionName) (N cm cn so batch BM BN G : Nat)
    (hN : 0 < N) (hBN : 0 < BN) (hcn : 0 < cn) (hcm : (so + N) * cn ≤ cm) (s : BlockState) :
    ∀ i j : GridIndex ⟨[G]⟩, i ≠ j →
      WriteFootprint.disjoint
        (sgmvExpandSliceWrites out starts lens adaps N cm cn so batch BM BN G s i)
        (sgmvExpandSliceWrites out starts lens adaps N cm cn so batch BM BN G s j) := by
  intro i j hne a ⟨_, _, _, _, mi1, ni1, _, hn1, ho1⟩ ⟨_, _, _, _, mi2, ni2, _, hn2, ho2⟩
  set ctaN := (N + BN - 1) / BN
  have hCtaPos : 0 < ctaN := cdiv_pos hN hBN
  have hc1 : (so + i.toPids 0 % ctaN * BN + ni1.val) * cn < cm :=
    lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right (by omega : so + i.toPids 0 % ctaN * BN + ni1.val < so + N) hcn) hcm
  have hc2 : (so + j.toPids 0 % ctaN * BN + ni2.val) * cn < cm :=
    lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right (by omega : so + j.toPids 0 % ctaN * BN + ni2.val < so + N) hcn) hcm
  have hEq : ((s.readMemValue .int starts batch).toNat + i.toPids 0 / ctaN * BM + mi1.val) * cm +
        (so + i.toPids 0 % ctaN * BN + ni1.val) * cn =
      ((s.readMemValue .int starts batch).toNat + j.toPids 0 / ctaN * BM + mi2.val) * cm +
        (so + j.toPids 0 % ctaN * BN + ni2.val) * cn := ho1.symm.trans ho2
  have hrowS := row_col_injective hc1 hc2 hEq
  have hrow : i.toPids 0 / ctaN * BM + mi1.val = j.toPids 0 / ctaN * BM + mi2.val := by omega
  have hpm : i.toPids 0 / ctaN = j.toPids 0 / ctaN := row_col_injective mi1.isLt mi2.isLt hrow
  have hcolMul : (so + i.toPids 0 % ctaN * BN + ni1.val) * cn =
      (so + j.toPids 0 % ctaN * BN + ni2.val) * cn := by rw [hrowS] at hEq; omega
  have hcolS : so + i.toPids 0 % ctaN * BN + ni1.val = so + j.toPids 0 % ctaN * BN + ni2.val :=
    Nat.eq_of_mul_eq_mul_right hcn hcolMul
  have hcol : i.toPids 0 % ctaN * BN + ni1.val = j.toPids 0 % ctaN * BN + ni2.val := by omega
  have hpn : i.toPids 0 % ctaN = j.toPids 0 % ctaN := row_col_injective ni1.isLt ni2.isLt hcol
  exact gridIndex1D_ne_pid0 hne (nat_div_mod_inj hCtaPos hpm hpn)

private theorem sgmvExpandSlice_body_stmts
    {dIn dW : TileDType}
    (inp lora out starts lens adaps : RegionName)
    (N K xm xk l0 lk ln cm cn so batch BM BN BK G : Nat) (EVEN_K ADD_INPUTS : Bool)
    (hN : 0 < N) (_hBM : 0 < BM) (hBN : 0 < BN) (hBK : 0 < BK)
    (idx : GridIndex ⟨[G]⟩) (s0 : BlockState)
    (hpid0 : s0.pids 0 = idx.toPids 0)
    (hMetaNonneg : 0 < s0.readMemValue .int lens batch → s0.readMemValue .int adaps batch ≠ -1 →
      0 ≤ s0.readMemValue .int starts batch ∧ 0 ≤ s0.readMemValue .int adaps batch)
    (R W : WriteFootprint)
    (hRlens : R (lens, batch))
    (hRadaps : 0 < s0.readMemValue .int lens batch →
      ((idx.toPids 0 / ((N + BN - 1) / BN) * BM : Nat) : Int) < s0.readMemValue .int lens batch →
      R (adaps, batch))
    (hRstarts : 0 < s0.readMemValue .int lens batch →
      ((idx.toPids 0 / ((N + BN - 1) / BN) * BM : Nat) : Int) < s0.readMemValue .int lens batch →
      s0.readMemValue .int adaps batch ≠ -1 → R (starts, batch))
    (hRinp : 0 < s0.readMemValue .int lens batch →
      ((idx.toPids 0 / ((N + BN - 1) / BN) * BM : Nat) : Int) < s0.readMemValue .int lens batch →
      s0.readMemValue .int adaps batch ≠ -1 →
      ∀ (mi : Fin BM) (kStep : Nat) (ki : Fin BK),
        kStep < (K + BK - 1) / BK → (EVEN_K = Bool.true ∨ kStep * BK + ki.val < K) →
        R (inp, (s0.readMemValue .int starts batch).toNat * xm +
          ((idx.toPids 0 / ((N + BN - 1) / BN) * BM + mi.val) % (s0.readMemValue .int lens batch).toNat) * xm +
          (if kStep * BK + ki.val < K then kStep * BK + ki.val else 0) * xk))
    (hRlora : 0 < s0.readMemValue .int lens batch →
      ((idx.toPids 0 / ((N + BN - 1) / BN) * BM : Nat) : Int) < s0.readMemValue .int lens batch →
      s0.readMemValue .int adaps batch ≠ -1 →
      ∀ (ni : Fin BN) (kStep : Nat) (ki : Fin BK),
        kStep < (K + BK - 1) / BK → (EVEN_K = Bool.true ∨ kStep * BK + ki.val < K) →
        R (lora, l0 * (s0.readMemValue .int adaps batch).toNat +
          (if kStep * BK + ki.val < K then kStep * BK + ki.val else 0) * ln +
          ((idx.toPids 0 % ((N + BN - 1) / BN) * BN + ni.val) % N) * lk))
    (_hRout : 0 < s0.readMemValue .int lens batch →
      ((idx.toPids 0 / ((N + BN - 1) / BN) * BM : Nat) : Int) < s0.readMemValue .int lens batch →
      s0.readMemValue .int adaps batch ≠ -1 → ADD_INPUTS = Bool.true →
      ∀ (mi : Fin BM) (ni : Fin BN),
        idx.toPids 0 / ((N + BN - 1) / BN) * BM + mi.val < (s0.readMemValue .int lens batch).toNat →
        idx.toPids 0 % ((N + BN - 1) / BN) * BN + ni.val < N →
        R (out, ((s0.readMemValue .int starts batch).toNat +
          idx.toPids 0 / ((N + BN - 1) / BN) * BM + mi.val) * cm +
          (so + idx.toPids 0 % ((N + BN - 1) / BN) * BN + ni.val) * cn))
    (_hWout : 0 < s0.readMemValue .int lens batch →
      ((idx.toPids 0 / ((N + BN - 1) / BN) * BM : Nat) : Int) < s0.readMemValue .int lens batch →
      s0.readMemValue .int adaps batch ≠ -1 →
      ∀ (mi : Fin BM) (ni : Fin BN),
        idx.toPids 0 / ((N + BN - 1) / BN) * BM + mi.val < (s0.readMemValue .int lens batch).toNat →
        idx.toPids 0 % ((N + BN - 1) / BN) * BN + ni.val < N →
        W (out, ((s0.readMemValue .int starts batch).toNat +
          idx.toPids 0 / ((N + BN - 1) / BN) * BM + mi.val) * cm +
          (so + idx.toPids 0 % ((N + BN - 1) / BN) * BN + ni.val) * cn))
    (hWonly : ∀ a, W a →
      0 < s0.readMemValue .int lens batch ∧
      ((idx.toPids 0 / ((N + BN - 1) / BN) * BM : Nat) : Int) < s0.readMemValue .int lens batch ∧
      s0.readMemValue .int adaps batch ≠ -1 ∧ a.1 = out ∧
      ∃ (mi : Fin BM) (ni : Fin BN),
        idx.toPids 0 / ((N + BN - 1) / BN) * BM + mi.val < (s0.readMemValue .int lens batch).toNat ∧
        idx.toPids 0 % ((N + BN - 1) / BN) * BN + ni.val < N ∧
        a.2 = ((s0.readMemValue .int starts batch).toNat +
          idx.toPids 0 / ((N + BN - 1) / BN) * BM + mi.val) * cm +
          (so + idx.toPids 0 % ((N + BN - 1) / BN) * BN + ni.val) * cn)
    (zeroIn : Op dIn [BM, BK]) (zeroW : Op dW [BK, BN])
    (hZeroIn : ∀ u, HasEval zeroIn u ∧ zeroIn.SafeAt (fun _ => 0) u)
    (hZeroW : ∀ u, HasEval zeroW u ∧ zeroW.SafeAt (fun _ => 0) u)
    (dotTail : List Stmt)
    (hDotTail : ∀ u, HasReg u dIn [BM, BK] "tiled_a" → HasReg u dW [BK, BN] "tiled_b" →
      HasReg u .real [BM, BN] "accumulator" →
      StmtsStruct R W (fun _ => False) dotTail u (fun u' =>
        HasReg u' .real [BM, BN] "accumulator" ∧
        u'.mem = u.mem ∧
        u'.regs .int [] "cur_batch" = u.regs .int [] "cur_batch" ∧
        u'.regs .int [] "pid_m" = u.regs .int [] "pid_m" ∧
        u'.regs .int [] "pid_n" = u.regs .int [] "pid_n" ∧
        u'.regs .int [] "M" = u.regs .int [] "M" ∧
        u'.regs .int [] "lora_index" = u.regs .int [] "lora_index" ∧
        u'.regs .int [] "cur_seq_start" = u.regs .int [] "cur_seq_start" ∧
        u'.regs .int [BK] "offset_k" = u.regs .int [BK] "offset_k" ∧
        u'.regs .int [BM] "ram" = u.regs .int [BM] "ram" ∧
        u'.regs .int [BN] "rbn" = u.regs .int [BN] "rbn"))
    (tiledCOp : Op dW [BM, BN])
    (hTiledCOp : ∀ u, HasReg u .real [BM, BN] "accumulator" → HasEval tiledCOp u ∧ tiledCOp.SafeAt (fun _ => 0) u)
    (epilogueStmts : List Stmt)
    (hEpilogue : 0 < s0.readMemValue .int lens batch →
      ((idx.toPids 0 / ((N + BN - 1) / BN) * BM : Nat) : Int) < s0.readMemValue .int lens batch →
      s0.readMemValue .int adaps batch ≠ -1 →
      ∀ (u : BlockState) (cPtrs : Tile .ptr [BM, BN]) (cMask : Tile .bool [BM, BN]),
        HasReg u dW [BM, BN] "tiled_c" →
        u.regs .ptr [BM, BN] "c_ptr" = some cPtrs →
        u.regs .bool [BM, BN] "c_mask" = some cMask →
        (∀ (mi : Fin BM) (ni : Fin BN),
          cMask.data (mi, ni, PUnit.unit) =
            (decide (idx.toPids 0 / ((N + BN - 1) / BN) * BM + mi.val < (s0.readMemValue .int lens batch).toNat) &&
             decide (idx.toPids 0 % ((N + BN - 1) / BN) * BN + ni.val < N))) →
        (∀ (mi : Fin BM) (ni : Fin BN),
          idx.toPids 0 / ((N + BN - 1) / BN) * BM + mi.val < (s0.readMemValue .int lens batch).toNat →
          idx.toPids 0 % ((N + BN - 1) / BN) * BN + ni.val < N →
          cPtrs.data (mi, ni, PUnit.unit) =
            (out, ((s0.readMemValue .int starts batch).toNat +
              idx.toPids 0 / ((N + BN - 1) / BN) * BM + mi.val) * cm +
              (so + idx.toPids 0 % ((N + BN - 1) / BN) * BN + ni.val) * cn)) →
        StmtsStruct R W W epilogueStmts u (fun _ => True)) :
    StmtsStruct R W W
      [Stmt.assign .int [] "pid" (Op.programId 0).castNatToInt,
       Stmt.assign .int [] "cur_batch" (Op.constNat batch).castNatToInt,
       Stmt.assign .int [] "N" (Op.constNat N).castNatToInt,
       Stmt.assign .int [] "K" (Op.constNat K).castNatToInt,
       Stmt.assign .int [] "xm_stride" (Op.constNat xm).castNatToInt,
       Stmt.assign .int [] "xk_stride" (Op.constNat xk).castNatToInt,
       Stmt.assign .int [] "l0_stride" (Op.constNat l0).castNatToInt,
       Stmt.assign .int [] "lora_k_stride" (Op.constNat lk).castNatToInt,
       Stmt.assign .int [] "lora_n_stride" (Op.constNat ln).castNatToInt,
       Stmt.assign .int [] "cm_stride" (Op.constNat cm).castNatToInt,
       Stmt.assign .int [] "cn_stride" (Op.constNat cn).castNatToInt,
       Stmt.assign .int [] "slice_offset" (Op.constNat so).castNatToInt,
       Stmt.assign .int [] "cta_n_num"
         (Op.tritonDiv IntegralDType.int Broadcast.nil
           (Op.sub NumericDType.int Broadcast.nil
             (Op.add NumericDType.int Broadcast.nil (Op.constNat N).castNatToInt (Op.constNat BN).castNatToInt)
             (Op.constInt 1))
           (Op.constNat BN).castNatToInt),
       Stmt.assign .int [] "pid_m"
         (Op.truncDiv Broadcast.nil (Op.ref .int [] "pid")
           ((Op.ne ComparableDType.int Broadcast.nil (Op.ref .int [] "cta_n_num") (Op.constInt 0)).intRequire
             (Op.ref .int [] "cta_n_num"))),
       Stmt.assign .int [] "pid_n"
         (Op.truncMod Broadcast.nil (Op.ref .int [] "pid")
           ((Op.ne ComparableDType.int Broadcast.nil (Op.ref .int [] "cta_n_num") (Op.constInt 0)).intRequire
             (Op.ref .int [] "cta_n_num"))),
       Stmt.assign .int [] "M"
         (Op.load .int (MemAccess.region (Region.cast lens) (Op.ref .int [] "cur_batch").castIntToNat) MaskOpt.none),
       Stmt.ifThen (Op.le ComparableDType.int Broadcast.nil (Op.ref .int [] "M") (Op.constInt 0)).boolNot
         [Stmt.ifThen
            (Op.ge ComparableDType.int Broadcast.nil
              (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "pid_m") (Op.constNat BM).castNatToInt)
              (Op.ref .int [] "M")).boolNot
            [Stmt.assign .int [] "lora_index"
               (Op.load .int (MemAccess.region (Region.cast adaps) (Op.ref .int [] "cur_batch").castIntToNat) MaskOpt.none),
             Stmt.ifThen (Op.eq ComparableDType.int Broadcast.nil (Op.ref .int [] "lora_index") (Op.constInt (-1))).boolNot
               ([Stmt.assign .int [] "cur_seq_start"
                  (Op.load .int (MemAccess.region (Region.cast starts) (Op.ref .int [] "cur_batch").castIntToNat) MaskOpt.none),
                Stmt.assign .int [BM] "offset_m"
                  (Op.add NumericDType.int Broadcast.scalarR (Op.arange BM).castNatToInt
                    (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "pid_m") (Op.constInt (Int.ofNat BM)))),
                Stmt.assign .int [BN] "offset_n"
                  (Op.add NumericDType.int Broadcast.scalarR (Op.arange BN).castNatToInt
                    (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "pid_n") (Op.constInt (Int.ofNat BN)))),
                Stmt.assign .int [BK] "offset_k" (Op.arange BK).castNatToInt,
                Stmt.assign .int [BM] "ram"
                  (Op.truncMod Broadcast.scalarR (Op.ref .int [BM] "offset_m")
                    ((Op.ne ComparableDType.int Broadcast.nil (Op.ref .int [] "M") (Op.constInt 0)).intRequire
                      (Op.ref .int [] "M"))),
                Stmt.assign .int [BN] "rbn"
                  (Op.truncMod Broadcast.scalarR (Op.ref .int [BN] "offset_n")
                    ((Op.ne ComparableDType.int Broadcast.nil (Op.constNat N).castNatToInt (Op.constInt 0)).intRequire
                      (Op.constNat N).castNatToInt)),
                Stmt.assign .real [BM, BN] "accumulator" (Op.full [BM, BN] (Op.const 0)),
                Stmt.forRangeInt "k" (Op.constNat 0).castNatToInt
                  (Op.truncDiv Broadcast.nil
                    (Op.sub NumericDType.int Broadcast.nil
                      (Op.add NumericDType.int Broadcast.nil (Op.constNat K).castNatToInt (Op.constInt (Int.ofNat BK)))
                      (Op.constInt 1))
                    (Op.constInt (Int.ofNat BK)))
                  (Op.constNat 1)
                  ([Stmt.assign .int [BK] "global_k"
                      (Op.add NumericDType.int Broadcast.scalarL
                        (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "k") (Op.constNat BK).castNatToInt)
                        (Op.ref .int [BK] "offset_k")),
                    Stmt.assign .int [BK] "safe_k"
                      ((Op.lt ComparableDType.int Broadcast.scalarR (Op.ref .int [BK] "global_k")
                          (Op.constNat K).castNatToInt).where
                        (Op.ref .int [BK] "global_k") ((Op.constInt 0).broadcast [BK])),
                    Stmt.assign .ptr [BM, BK] "a_ptr"
                      (Op.ptrAdd Broadcast.scalarL (Op.ptrBase inp)
                        (Op.add NumericDType.int Broadcast.nil.consL.consR
                          (Op.add NumericDType.int Broadcast.scalarL
                            (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "cur_seq_start")
                              (Op.constNat xm).castNatToInt)
                            (Op.mul NumericDType.int Broadcast.scalarR
                              (Op.expandDim (shape := [BM]) ⟨1, by simp⟩ (Op.ref .int [BM] "ram"))
                              (Op.constNat xm).castNatToInt))
                          (Op.mul NumericDType.int Broadcast.scalarR
                            (Op.expandDim (shape := [BK]) ⟨0, by simp⟩ (Op.ref .int [BK] "safe_k"))
                            (Op.constNat xk).castNatToInt)).castIntToNat),
                    Stmt.assign .ptr [BK, BN] "b_ptr"
                      (Op.ptrAdd Broadcast.scalarL (Op.ptrBase lora)
                        (Op.add NumericDType.int Broadcast.nil.consL.consR
                          (Op.add NumericDType.int Broadcast.scalarL
                            (Op.mul NumericDType.int Broadcast.nil (Op.constNat l0).castNatToInt
                              (Op.ref .int [] "lora_index"))
                            (Op.mul NumericDType.int Broadcast.scalarR
                              (Op.expandDim (shape := [BK]) ⟨1, by simp⟩ (Op.ref .int [BK] "safe_k"))
                              (Op.constNat ln).castNatToInt))
                          (Op.mul NumericDType.int Broadcast.scalarR
                            (Op.expandDim (shape := [BN]) ⟨0, by simp⟩ (Op.ref .int [BN] "rbn"))
                            (Op.constNat lk).castNatToInt)).castIntToNat),
                    Stmt.ifThenElse (Op.constBool EVEN_K)
                      [Stmt.assign dIn [BM, BK] "tiled_a"
                         (Op.load dIn (MemAccess.ptr (Op.ref .ptr [BM, BK] "a_ptr")) MaskOpt.none),
                       Stmt.assign dW [BK, BN] "tiled_b"
                         (Op.load dW (MemAccess.ptr (Op.ref .ptr [BK, BN] "b_ptr")) MaskOpt.none)]
                      [Stmt.assign dIn [BM, BK] "tiled_a"
                         (Op.load dIn (MemAccess.ptr (Op.ref .ptr [BM, BK] "a_ptr"))
                           (MaskOpt.maskOther
                             (Op.remap [BM, BK] Broadcast.nil.consSame.consL.leftIndex
                               (Op.lt ComparableDType.int Broadcast.scalarR
                                 (Op.expandDim (shape := [BK]) ⟨0, by simp⟩ (Op.ref .int [BK] "global_k"))
                                 (Op.constNat K).castNatToInt))
                             zeroIn)),
                       Stmt.assign dW [BK, BN] "tiled_b"
                         (Op.load dW (MemAccess.ptr (Op.ref .ptr [BK, BN] "b_ptr"))
                           (MaskOpt.maskOther
                             (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
                               (Op.lt ComparableDType.int Broadcast.scalarR
                                 (Op.expandDim (shape := [BK]) ⟨1, by simp⟩ (Op.ref .int [BK] "global_k"))
                                 (Op.constNat K).castNatToInt))
                             zeroW))]] ++ dotTail),
                Stmt.assign dW [BM, BN] "tiled_c" tiledCOp,
                Stmt.assign .int [BM] "offset_cm"
                  (Op.add NumericDType.int Broadcast.scalarR
                    (Op.add NumericDType.int Broadcast.scalarL (Op.ref .int [] "cur_seq_start")
                      (Op.arange BM).castNatToInt)
                    (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "pid_m") (Op.constInt (Int.ofNat BM)))),
                Stmt.assign .int [BN] "offset_cn"
                  (Op.add NumericDType.int Broadcast.scalarR
                    (Op.add NumericDType.int Broadcast.scalarR (Op.arange BN).castNatToInt
                      (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "pid_n") (Op.constInt (Int.ofNat BN))))
                    (Op.constNat so).castNatToInt),
                Stmt.assign .int [BM] "safe_cm"
                  ((Op.lt ComparableDType.int Broadcast.scalarR (Op.ref .int [BM] "offset_cm")
                      (Op.add NumericDType.int Broadcast.nil (Op.ref .int [] "cur_seq_start")
                        (Op.ref .int [] "M"))).where
                    (Op.ref .int [BM] "offset_cm") ((Op.constInt 0).broadcast [BM])),
                Stmt.assign .int [BN] "safe_cn"
                  ((Op.lt ComparableDType.int Broadcast.scalarR (Op.ref .int [BN] "offset_cn")
                      (Op.add NumericDType.int Broadcast.nil (Op.constNat so).castNatToInt
                        (Op.constNat N).castNatToInt)).where
                    (Op.ref .int [BN] "offset_cn") ((Op.constNat so).castNatToInt.broadcast [BN])),
                Stmt.assign .ptr [BM, BN] "c_ptr"
                  (Op.ptrAdd Broadcast.scalarL (Op.ptrBase out)
                    (Op.add NumericDType.int Broadcast.nil.consL.consR
                      (Op.mul NumericDType.int Broadcast.scalarR
                        (Op.expandDim (shape := [BM]) ⟨1, by simp⟩ (Op.ref .int [BM] "safe_cm"))
                        (Op.constNat cm).castNatToInt)
                      (Op.mul NumericDType.int Broadcast.scalarR
                        (Op.expandDim (shape := [BN]) ⟨0, by simp⟩ (Op.ref .int [BN] "safe_cn"))
                        (Op.constNat cn).castNatToInt)).castIntToNat),
                Stmt.assign .int [] "M"
                  (Op.load .int (MemAccess.region (Region.cast lens) (Op.ref .int [] "cur_batch").castIntToNat) MaskOpt.none),
                Stmt.assign .bool [BM, BN] "c_mask"
                  (Op.boolAnd Broadcast.nil.consL.consR
                    (Op.lt ComparableDType.int Broadcast.scalarR
                      (Op.expandDim (shape := [BM]) ⟨1, by simp⟩ (Op.ref .int [BM] "offset_cm"))
                      (Op.add NumericDType.int Broadcast.nil (Op.ref .int [] "cur_seq_start")
                        (Op.ref .int [] "M")))
                    (Op.lt ComparableDType.int Broadcast.scalarR
                      (Op.expandDim (shape := [BN]) ⟨0, by simp⟩ (Op.ref .int [BN] "offset_cn"))
                      (Op.add NumericDType.int Broadcast.nil (Op.constNat so).castNatToInt
                        (Op.constNat N).castNatToInt)))] ++ epilogueStmts)]]]
      s0 (fun _ => True) := by
  let pid := idx.toPids 0
  let ctaN := (N + BN - 1) / BN
  let pm := pid / ctaN
  let pn := pid % ctaN
  let M := s0.readMemValue .int lens batch
  let loraIdx := s0.readMemValue .int adaps batch
  let seqStart := s0.readMemValue .int starts batch
  have hCtaPos : 0 < ctaN := cdiv_pos hN hBN
  -- pid, cur_batch, 10 scalar casts
  apply StmtsStruct.assign_exact (v := Tile.scalar (pid : Int))
    (by simp [evalOp, hpid0, Tile.scalar, pid]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
  apply StmtsStruct.assign_exact (v := Tile.scalar (batch : Int))
    (by simp [evalOp, Tile.scalar]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
  apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt])); intro _
  apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt])); intro _
  apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt])); intro _
  apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt])); intro _
  apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt])); intro _
  apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt])); intro _
  apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt])); intro _
  apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt])); intro _
  apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt])); intro _
  apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt])); intro _
  -- cta_n_num
  apply StmtsStruct.assign_exact (v := Tile.scalar (ctaN : Int))
    (by
      have hnum : ∀ st : BlockState, evalOp (Op.sub NumericDType.int Broadcast.nil
            (Op.add NumericDType.int Broadcast.nil (Op.constNat N).castNatToInt (Op.constNat BN).castNatToInt)
            (Op.constInt 1)) st = some (Tile.scalar ((N + BN - 1 : Nat) : Int)) := by
        intro st
        simp only [evalOp, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Tile.bop,
          NumericDType.add, NumericDType.sub]
        apply congrArg some; apply Tile.ext; intro _; dsimp only
        have hge : 1 ≤ N + BN := by omega
        simp only [Int.ofNat_eq_natCast, Nat.cast_sub hge, Nat.cast_add, Nat.cast_one]
      exact evalOp_tritonDiv_int_scalar (x := ((N + BN - 1 : Nat) : Int)) (y := (BN : Int))
        (hnum _) (by simp [evalOp, Tile.scalar]))
    (op_readsWithin_of_safeAt_zero (by simp [Op.tritonDiv, Op.truncDiv, Op.SafeAt]))
  -- pid_m, pid_n
  have hCtaReq : ∀ u : BlockState, u.regs .int [] "cta_n_num" = some (Tile.scalar (ctaN : Int)) →
      evalOp ((Op.ne ComparableDType.int Broadcast.nil (Op.ref .int [] "cta_n_num") (Op.constInt 0)).intRequire
        (Op.ref .int [] "cta_n_num")) u = some (Tile.scalar (ctaN : Int)) := by
    intro u hu
    simp only [evalOp, hu, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Tile.cop,
      ComparableDType.ne, TileShape.allIndices, List.all_cons, List.all_nil, Bool.and_true]
    simp [Nat.ne_of_gt hCtaPos]
  apply StmtsStruct.assign_exact (v := Tile.scalar (pm : Int))
    (by
      rw [eval_truncDiv_of_eq Broadcast.nil _ _ _ (Tile.scalar (pid : Int)) (Tile.scalar (ctaN : Int))
        (by simp only [evalOp, BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (hCtaReq _ (by simp only [BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))]
      rfl)
    (op_readsWithin_of_safeAt_zero (by simp [Op.truncDiv, Op.SafeAt]))
  apply StmtsStruct.assign_exact (v := Tile.scalar (pn : Int))
    (by
      rw [eval_truncMod_of_eq Broadcast.nil _ _ _ (Tile.scalar (pid : Int)) (Tile.scalar (ctaN : Int))
        (by simp only [evalOp, BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (hCtaReq _ (by simp only [BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))]
      rfl)
    (op_readsWithin_of_safeAt_zero (by simp [Op.truncMod, Op.truncDiv, Op.SafeAt]))
  -- M = load seq_lens cur_batch
  apply StmtsStruct.assign_exact (v := Tile.scalar M)
    (by
      simp only [evalOp, BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq,
        Option.bind_eq_bind, Option.bind_some, Tile.scalar, Region.cast, BlockState.readMemValue,
        BlockState.readMemTyped, BlockState.readMemAs, M]
      rfl)
    (by
      apply op_readsWithin_load_region_none (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      intro offs hoffs _
      have hO : offs = Tile.scalar batch := Option.some.inj (hoffs.symm.trans (by
        simp only [evalOp, BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq,
          Option.bind_eq_bind, Option.bind_some, Tile.scalar]; rfl))
      subst hO; exact hRlens)
  -- ifThen (M <= 0).boolNot
  apply StmtsStruct.ifThen_cond_hit
    (vc := Tile.scalar (decide (0 < M)))
    (by
      simp only [evalOp, BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq,
        Option.bind_eq_bind, Option.bind_some, Tile.scalar, Tile.uop, Tile.cop, ComparableDType.le]
      apply congrArg some; apply Tile.ext; intro _
      dsimp only
      by_cases h : M ≤ 0
      · have hnot : ¬ (0 < M) := Int.not_lt.mpr h
        simp [h, hnot]
      · have hpos : 0 < M := Int.lt_of_not_ge h
        simp [h, hpos])
    (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
    (HitBranch := W) (Inv := fun _ => True)
  · intro hMB
    have hMPos : 0 < M := of_decide_eq_true hMB
    -- ifThen (pid_m * BM >= M).boolNot
    apply StmtsStruct.ifThen_cond_hit
      (vc := Tile.scalar (decide (((pm * BM : Nat) : Int) < M)))
      (by
        simp only [evalOp, BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq,
          not_false_eq_true, ne_eq, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Tile.uop, Tile.bop,
          Tile.cop, NumericDType.mul, ComparableDType.ge, Int.ofNat_eq_natCast]
        apply congrArg some; apply Tile.ext; intro _
        dsimp only
        have hmul : (pm : Int) * (BM : Int) = ((pm * BM : Nat) : Int) := by push_cast; rfl
        rw [hmul]
        by_cases h : ((pm * BM : Nat) : Int) < M
        · have hnotle : ¬ (M ≤ ((pm * BM : Nat) : Int)) := Int.not_le.mpr h
          simp only [h, hnotle, decide_true, decide_false, Bool.not_true, Bool.not_false]
        · have hle : M ≤ ((pm * BM : Nat) : Int) := Int.not_lt.mp h
          simp only [h, hle, decide_true, decide_false, Bool.not_true, Bool.not_false])
      (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
      (HitBranch := W) (Inv := fun _ => True)
    · intro hPmB
      have hPmLt : ((pm * BM : Nat) : Int) < M := of_decide_eq_true hPmB
      -- lora_index = load lora_indices cur_batch
      apply StmtsStruct.assign_exact (v := Tile.scalar loraIdx)
        (by
          simp only [evalOp, BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq,
            Option.bind_eq_bind, Option.bind_some, Tile.scalar, Region.cast, BlockState.readMemValue,
            BlockState.readMemTyped, BlockState.readMemAs, loraIdx]
          rfl)
        (by
          apply op_readsWithin_load_region_none (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
          intro offs hoffs _
          have hO : offs = Tile.scalar batch := Option.some.inj (hoffs.symm.trans (by
            simp only [evalOp, BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq,
              Option.bind_eq_bind, Option.bind_some, Tile.scalar]; rfl))
          subst hO; exact hRadaps hMPos hPmLt)
      -- ifThen (lora_index == -1).boolNot
      apply StmtsStruct.ifThen_cond_hit
        (vc := Tile.scalar (decide (loraIdx ≠ -1)))
        (by
          simp only [evalOp, BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq,
            Option.bind_eq_bind, Option.bind_some, Tile.scalar, Tile.uop, Tile.cop, ComparableDType.eq]
          apply congrArg some; apply Tile.ext; intro _
          dsimp only
          by_cases h : loraIdx = -1 <;> simp [h])
        (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
        (HitBranch := W) (Inv := fun _ => True)
      · intro hLoraB
        have hLoraNe : loraIdx ≠ -1 := of_decide_eq_true hLoraB
        have ⟨hStartNonneg, hLoraNonneg⟩ := hMetaNonneg hMPos hLoraNe
        have hMEq : M = (M.toNat : Int) := (Int.toNat_of_nonneg (by omega)).symm
        have hStartEq : seqStart = (seqStart.toNat : Int) := (Int.toNat_of_nonneg hStartNonneg).symm
        have hLoraEq : loraIdx = (loraIdx.toNat : Int) := (Int.toNat_of_nonneg hLoraNonneg).symm
        simp only [List.cons_append]
        -- cur_seq_start = load b_seq_start_loc cur_batch
        apply StmtsStruct.assign_exact (v := Tile.scalar seqStart)
          (by
            simp only [evalOp, BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq,
              Option.bind_eq_bind, Option.bind_some, Tile.scalar, Region.cast, BlockState.readMemValue,
              BlockState.readMemTyped, BlockState.readMemAs, seqStart]
            rfl)
          (by
            apply op_readsWithin_load_region_none (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
            intro offs hoffs _
            have hO : offs = Tile.scalar batch := Option.some.inj (hoffs.symm.trans (by
              simp only [evalOp, BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq,
                Option.bind_eq_bind, Option.bind_some, Tile.scalar]; rfl))
            subst hO; exact hRstarts hMPos hPmLt hLoraNe)
        -- offset_m, offset_n, offset_k
        let offMTile : Tile .int [BM] := ⟨fun i => ((pm * BM + i.1.val : Nat) : Int)⟩
        let offNTile : Tile .int [BN] := ⟨fun i => ((pn * BN + i.1.val : Nat) : Int)⟩
        let offKTile : Tile .int [BK] := ⟨fun i => (i.1.val : Int)⟩
        apply StmtsStruct.assign_exact (v := offMTile)
          (by
            simp only [evalOp, BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq,
              not_false_eq_true, ne_eq, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Tile.vec,
              Tile.bop, NumericDType.add, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex,
              Int.ofNat_eq_natCast, offMTile]
            apply congrArg some; apply Tile.ext; intro ⟨mi, _⟩; dsimp only; push_cast; ring)
          (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
        apply StmtsStruct.assign_exact (v := offNTile)
          (by
            simp only [evalOp, BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq,
              not_false_eq_true, ne_eq, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Tile.vec,
              Tile.bop, NumericDType.add, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex,
              Int.ofNat_eq_natCast, offNTile]
            apply congrArg some; apply Tile.ext; intro ⟨ni, _⟩; dsimp only; push_cast; ring)
          (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
        apply StmtsStruct.assign_exact (v := offKTile)
          (by simp [evalOp, Tile.vec, offKTile])
          (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
        -- ram, rbn
        let ramTile : Tile .int [BM] := ⟨fun i => (((pm * BM + i.1.val) % M.toNat : Nat) : Int)⟩
        let rbnTile : Tile .int [BN] := ⟨fun i => (((pn * BN + i.1.val) % N : Nat) : Int)⟩
        apply StmtsStruct.assign_exact (v := ramTile)
          (by
            rw [eval_truncMod_of_eq Broadcast.scalarR _ _ _ offMTile (Tile.scalar M)
              (by simp only [evalOp, BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
              (by
                simp only [evalOp, BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq,
                  not_false_eq_true, ne_eq, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Tile.cop,
                  ComparableDType.ne, TileShape.allIndices, List.all_cons, List.all_nil, Bool.and_true]
                have hne : M ≠ 0 := Int.ne_of_gt hMPos
                simp [hne])]
            apply congrArg some; apply Tile.ext; intro ⟨mi, _⟩
            dsimp only [offMTile, ramTile]; rw [hMEq]; rfl)
          (op_readsWithin_of_safeAt_zero (by simp [Op.truncMod, Op.truncDiv, Op.SafeAt]))
        apply StmtsStruct.assign_exact (v := rbnTile)
          (by
            rw [eval_truncMod_of_eq Broadcast.scalarR _ _ _ offNTile (Tile.scalar (N : Int))
              (by simp only [evalOp, BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
              (by
                simp only [evalOp, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Tile.cop,
                  ComparableDType.ne, TileShape.allIndices, List.all_cons, List.all_nil, Bool.and_true]
                simp [Nat.ne_of_gt hN])]
            apply congrArg some; apply Tile.ext; intro ⟨ni, _⟩
            dsimp only [offNTile, rbnTile]; rfl)
          (op_readsWithin_of_safeAt_zero (by simp [Op.truncMod, Op.truncDiv, Op.SafeAt]))
        -- accumulator = full 0
        apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp]; rfl⟩
          (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
        intro vAcc0
        -- forRangeInt "k" 0 ((K + BK - 1) // BK) 1
        let kStop : Nat := (K + BK - 1) / BK
        let Pinv : Int → BlockState → Prop := fun cur u =>
          0 ≤ cur ∧
          u.mem = s0.mem ∧
          u.regs .int [] "cur_batch" = some (Tile.scalar (batch : Int)) ∧
          u.regs .int [] "pid_m" = some (Tile.scalar (pm : Int)) ∧
          u.regs .int [] "pid_n" = some (Tile.scalar (pn : Int)) ∧
          u.regs .int [] "M" = some (Tile.scalar M) ∧
          u.regs .int [] "lora_index" = some (Tile.scalar loraIdx) ∧
          u.regs .int [] "cur_seq_start" = some (Tile.scalar seqStart) ∧
          u.regs .int [BK] "offset_k" = some offKTile ∧
          u.regs .int [BM] "ram" = some ramTile ∧
          u.regs .int [BN] "rbn" = some rbnTile ∧
          HasReg u .real [BM, BN] "accumulator"
        apply StmtsStruct.forRangeInt_cons
          (sv := Tile.scalar (0 : Int)) (ev := Tile.scalar (kStop : Int)) (stv := Tile.scalar 1)
          (by simp [evalOp, Tile.scalar]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
          (by
            have hnum : ∀ st : BlockState, evalOp (Op.sub NumericDType.int Broadcast.nil
                  (Op.add NumericDType.int Broadcast.nil (Op.constNat K).castNatToInt (Op.constInt (Int.ofNat BK)))
                  (Op.constInt 1)) st = some (Tile.scalar ((K + BK - 1 : Nat) : Int)) := by
              intro st
              simp only [evalOp, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Tile.bop,
                NumericDType.add, NumericDType.sub]
              apply congrArg some; apply Tile.ext; intro _; dsimp only
              have hge : 1 ≤ K + BK := by omega
              simp only [Int.ofNat_eq_natCast, Nat.cast_sub hge, Nat.cast_add, Nat.cast_one]
            rw [eval_truncDiv_of_eq Broadcast.nil _ _ _ (Tile.scalar ((K + BK - 1 : Nat) : Int)) (Tile.scalar (BK : Int))
              (hnum _) (by simp [evalOp, Tile.scalar])]
            rfl)
          (op_readsWithin_of_safeAt_zero (by simp [Op.truncDiv, Op.SafeAt]))
          (by simp [evalOp, Tile.scalar]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
          (by decide) Pinv
        · exact ⟨le_refl 0, by simp only [setReg_mem],
            by simp only [BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq],
            by simp only [BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq],
            by simp only [BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq],
            by simp only [BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq],
            by simp only [BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq],
            by simp only [BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq],
            by simp only [BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq],
            by simp only [BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq],
            by simp only [BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq],
            ⟨vAcc0, by simp only [BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]⟩⟩
        · intro cur u hcurLt ⟨hCurNonneg, hMemU, hCB, hPM, hPN, hMU, hLU, hSU, hOKU, hRamU, hRbnU, hAccU⟩
          have hCurEq : cur = (cur.toNat : Int) := (Int.toNat_of_nonneg hCurNonneg).symm
          have hkStepLt : cur.toNat < kStop := by
            have h1 : cur < (kStop : Int) := by simpa [Tile.scalar] using hcurLt
            omega
          let globalKTile : Tile .int [BK] := ⟨fun i => ((cur.toNat * BK + i.1.val : Nat) : Int)⟩
          let safeKTile : Tile .int [BK] :=
            ⟨fun i => ((if cur.toNat * BK + i.1.val < K then cur.toNat * BK + i.1.val else 0 : Nat) : Int)⟩
          -- global_k
          apply StmtsStruct.assign_exact (v := globalKTile)
            (by
              simp only [evalOp, BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq,
                not_false_eq_true, ne_eq, hOKU, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Tile.bop,
                NumericDType.add, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex,
                offKTile, globalKTile]
              apply congrArg some; apply Tile.ext; intro ⟨ki, _⟩; dsimp only
              (conv_lhs => rw [hCurEq])
              simp only [Int.ofNat_eq_natCast]; push_cast; ring)
            (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
          -- safe_k
          apply StmtsStruct.assign_exact (v := safeKTile)
            (by
              simp only [evalOp, BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq,
                not_false_eq_true, ne_eq, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Tile.cop,
                Tile.select, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex, globalKTile, safeKTile]
              apply congrArg some; apply Tile.ext; intro ⟨ki, _⟩; dsimp only
              simp only [Int.ofNat_eq_natCast, Int.ofNat_lt]
              by_cases hlt : cur.toNat * BK + ki.val < K
              · simp only [hlt, decide_true, ↓reduceIte]
              · simp only [hlt, decide_false, Bool.false_eq_true, ↓reduceIte]; rfl)
            (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
          -- a_ptr
          let aPtrTile : Tile .ptr [BM, BK] :=
            ⟨fun i => (inp, seqStart.toNat * xm + ((pm * BM + i.1.val) % M.toNat) * xm +
              (if cur.toNat * BK + i.2.1.val < K then cur.toNat * BK + i.2.1.val else 0) * xk)⟩
          apply StmtsStruct.assign_exact (v := aPtrTile)
            (by
              simp only [evalOp, eval_ed1D_0_ofNat, eval_ed1D_1_ofNat, eval_ed1D_0_mk, eval_ed1D_1_mk,
                BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq,
                hSU, hRamU, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Tile.bop, Tile.ptrAdd,
                Tile.expandDim, NumericDType.add, NumericDType.mul,
                dropInsertedIndex_1D_0_mk, dropInsertedIndex_1D_1_mk,
                Broadcast.leftIndex, Broadcast.rightIndex, Region.cast, castTile_self, ramTile, safeKTile, aPtrTile]
              apply congrArg some; apply Tile.ext; intro ⟨mi, ki, _⟩
              dsimp only; refine Prod.ext rfl ?_
              simp only [Nat.zero_add, Int.ofNat_eq_natCast]
              conv_lhs => rw [hStartEq]
              rw [← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_mul,
                  ← Int.natCast_add, ← Int.natCast_add, Int.toNat_natCast])
            (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
          -- b_ptr
          let bPtrTile : Tile .ptr [BK, BN] :=
            ⟨fun i => (lora, l0 * loraIdx.toNat +
              (if cur.toNat * BK + i.1.val < K then cur.toNat * BK + i.1.val else 0) * ln +
              ((pn * BN + i.2.1.val) % N) * lk)⟩
          apply StmtsStruct.assign_exact (v := bPtrTile)
            (by
              simp only [evalOp, eval_ed1D_0_ofNat, eval_ed1D_1_ofNat, eval_ed1D_0_mk, eval_ed1D_1_mk,
                BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq,
                hLU, hRbnU, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Tile.bop, Tile.ptrAdd,
                Tile.expandDim, NumericDType.add, NumericDType.mul,
                dropInsertedIndex_1D_0_mk, dropInsertedIndex_1D_1_mk,
                Broadcast.leftIndex, Broadcast.rightIndex, Region.cast, castTile_self, rbnTile, safeKTile, bPtrTile]
              apply congrArg some; apply Tile.ext; intro ⟨ki, ni, _⟩
              dsimp only; refine Prod.ext rfl ?_
              simp only [Nat.zero_add, Int.ofNat_eq_natCast]
              conv_lhs => rw [hLoraEq]
              rw [← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_mul,
                  ← Int.natCast_add, ← Int.natCast_add, Int.toNat_natCast])
            (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
          -- ifThenElse EVEN_K (load tiled_a, tiled_b)
          apply StmtsStruct.ifThenElse_constBool_hit (HitBranch := fun _ => False)
            (Inv := fun u' =>
              HasReg u' dIn [BM, BK] "tiled_a" ∧ HasReg u' dW [BK, BN] "tiled_b" ∧
              HasReg u' .real [BM, BN] "accumulator" ∧
              u'.mem = s0.mem ∧
              u'.regs .int [] "cur_batch" = some (Tile.scalar (batch : Int)) ∧
              u'.regs .int [] "pid_m" = some (Tile.scalar (pm : Int)) ∧
              u'.regs .int [] "pid_n" = some (Tile.scalar (pn : Int)) ∧
              u'.regs .int [] "M" = some (Tile.scalar M) ∧
              u'.regs .int [] "lora_index" = some (Tile.scalar loraIdx) ∧
              u'.regs .int [] "cur_seq_start" = some (Tile.scalar seqStart) ∧
              u'.regs .int [BK] "offset_k" = some offKTile ∧
              u'.regs .int [BM] "ram" = some ramTile ∧
              u'.regs .int [BN] "rbn" = some rbnTile)
          · intro hEvenT
            apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg]; rfl⟩
              (by
                apply op_readsWithin_load_ptr_none (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                intro ptrs hptrs ⟨mi, ki, _⟩
                have hP : ptrs = aPtrTile := Option.some.inj (hptrs.symm.trans (by simp [evalOp, BlockState.setReg]))
                subst hP; exact hRinp hMPos hPmLt hLoraNe mi cur.toNat ki hkStepLt (Or.inl hEvenT))
            intro vA
            apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg]; rfl⟩
              (by
                apply op_readsWithin_load_ptr_none (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                intro ptrs hptrs ⟨ki, ni, _⟩
                have hP : ptrs = bPtrTile := Option.some.inj (hptrs.symm.trans (by simp [evalOp, BlockState.setReg]))
                subst hP; exact hRlora hMPos hPmLt hLoraNe ni cur.toNat ki hkStepLt (Or.inl hEvenT))
            intro vB
            exact StmtsStruct.nil ⟨⟨vA, by simp [BlockState.setReg]⟩, ⟨vB, by simp [BlockState.setReg]⟩,
              by rcases hAccU with ⟨vAcc, hvAcc⟩; exact ⟨vAcc, by simp [BlockState.setReg, hvAcc]⟩,
              hMemU,
              by simp [BlockState.setReg, hCB], by simp [BlockState.setReg, hPM],
              by simp [BlockState.setReg, hPN], by simp [BlockState.setReg, hMU],
              by simp [BlockState.setReg, hLU], by simp [BlockState.setReg, hSU],
              by simp [BlockState.setReg, hOKU], by simp [BlockState.setReg, hRamU],
              by simp [BlockState.setReg, hRbnU]⟩
          · intro _
            apply StmtsStruct.assign_opaque
              (hasEval_load_ptr_maskOther
                ⟨_, by simp [evalOp, BlockState.setReg]; rfl⟩
                ⟨_, by
                  simp only [evalOp, eval_ed1D_0_ofNat, eval_ed1D_0_mk,
                    BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq,
                    not_false_eq_true, ne_eq, Option.bind_eq_bind, Option.bind_some, Option.bind,
                    pure, Option.pure_def, Tile.scalar, Tile.remap, Tile.cop, Tile.expandDim, ComparableDType.lt,
                    dropInsertedIndex_1D_0_mk, dropInsertedIndex_1D_1_mk,
                    Broadcast.leftIndex, Broadcast.rightIndex, castTile_self, globalKTile]; rfl⟩
                (hZeroIn _).1)
              (by
                apply op_readsWithin_load_ptr_maskOther
                  (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                  (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                  (op_readsWithin_of_safeAt_zero (hZeroIn _).2)
                intro ptrs hptrs ⟨mi, ki, _⟩ ⟨ms, hms, hact⟩
                have hP : ptrs = aPtrTile := Option.some.inj (hptrs.symm.trans (by simp [evalOp, BlockState.setReg]))
                have hM : ms.data (mi, ki, PUnit.unit) = decide (cur.toNat * BK + ki.val < K) := by
                  simp only [evalOp, eval_ed1D_0_ofNat, eval_ed1D_0_mk,
                    BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq,
                    not_false_eq_true, ne_eq, Option.bind_eq_bind, Option.bind_some, Option.bind,
                    pure, Option.pure_def, Tile.scalar,
                    Tile.remap, Tile.cop, Tile.expandDim, ComparableDType.lt, dropInsertedIndex_1D_0_mk, dropInsertedIndex_1D_1_mk,
                    Broadcast.leftIndex, Broadcast.rightIndex, castTile_self, globalKTile, Option.some.injEq] at hms
                  rw [← hms]
                  exact decide_eq_decide.mpr (by simp only [Int.ofNat_eq_natCast]; exact Int.ofNat_lt)
                subst hP; rw [hM] at hact
                exact hRinp hMPos hPmLt hLoraNe mi cur.toNat ki hkStepLt (Or.inr (of_decide_eq_true hact)))
            intro vA
            apply StmtsStruct.assign_opaque
              (hasEval_load_ptr_maskOther
                ⟨_, by simp [evalOp, BlockState.setReg]; rfl⟩
                ⟨_, by
                  simp only [evalOp, eval_ed1D_1_ofNat, eval_ed1D_1_mk,
                    BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq,
                    not_false_eq_true, ne_eq, Option.bind_eq_bind, Option.bind_some, Option.bind,
                    pure, Option.pure_def, Tile.scalar, Tile.remap, Tile.cop, Tile.expandDim, ComparableDType.lt,
                    dropInsertedIndex_1D_0_mk, dropInsertedIndex_1D_1_mk,
                    Broadcast.leftIndex, Broadcast.rightIndex, castTile_self, globalKTile]; rfl⟩
                (hZeroW _).1)
              (by
                apply op_readsWithin_load_ptr_maskOther
                  (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                  (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                  (op_readsWithin_of_safeAt_zero (hZeroW _).2)
                intro ptrs hptrs ⟨ki, ni, _⟩ ⟨ms, hms, hact⟩
                have hP : ptrs = bPtrTile := Option.some.inj (hptrs.symm.trans (by simp [evalOp, BlockState.setReg]))
                have hM : ms.data (ki, ni, PUnit.unit) = decide (cur.toNat * BK + ki.val < K) := by
                  simp only [evalOp, eval_ed1D_1_ofNat, eval_ed1D_1_mk,
                    BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq,
                    not_false_eq_true, ne_eq, Option.bind_eq_bind, Option.bind_some, Option.bind,
                    pure, Option.pure_def, Tile.scalar,
                    Tile.remap, Tile.cop, Tile.expandDim, ComparableDType.lt, dropInsertedIndex_1D_0_mk, dropInsertedIndex_1D_1_mk,
                    Broadcast.leftIndex, Broadcast.rightIndex, castTile_self, globalKTile, Option.some.injEq] at hms
                  rw [← hms]
                  exact decide_eq_decide.mpr (by simp only [Int.ofNat_eq_natCast]; exact Int.ofNat_lt)
                subst hP; rw [hM] at hact
                exact hRlora hMPos hPmLt hLoraNe ni cur.toNat ki hkStepLt (Or.inr (of_decide_eq_true hact)))
            intro vB
            exact StmtsStruct.nil ⟨⟨vA, by simp [BlockState.setReg]⟩, ⟨vB, by simp [BlockState.setReg]⟩,
              by rcases hAccU with ⟨vAcc, hvAcc⟩; exact ⟨vAcc, by simp [BlockState.setReg, hvAcc]⟩,
              hMemU,
              by simp [BlockState.setReg, hCB], by simp [BlockState.setReg, hPM],
              by simp [BlockState.setReg, hPN], by simp [BlockState.setReg, hMU],
              by simp [BlockState.setReg, hLU], by simp [BlockState.setReg, hSU],
              by simp [BlockState.setReg, hOKU], by simp [BlockState.setReg, hRamU],
              by simp [BlockState.setReg, hRbnU]⟩
          · intro u1 ⟨hA1, hB1, hAcc1, hMem1, hCB1, hPM1, hPN1, hM1, hL1, hS1, hOK1, hRam1, hRbn1⟩ _ _ _
            have hEqHit : (fun (a : MemCellAddr) => (fun (_ : MemCellAddr) => False) a ∧ ¬ (fun (_ : MemCellAddr) => False) a) =
                (fun (_ : MemCellAddr) => False) :=
              funext fun _ => propext ⟨fun h => h.1, fun h => h.elim⟩
            rw [hEqHit]
            exact StmtsStruct.weaken_Q (hDotTail u1 hA1 hB1 hAcc1)
              (fun _ ⟨hAcc2, eMem, eCB, ePM, ePN, eM, eL, eS, eOK, eRam, eRbn⟩ =>
                ⟨by omega, eMem.trans hMem1, eCB.trans hCB1, ePM.trans hPM1, ePN.trans hPN1, eM.trans hM1,
                 eL.trans hL1, eS.trans hS1, eOK.trans hOK1, eRam.trans hRam1, eRbn.trans hRbn1, hAcc2⟩)
        · -- Post-loop epilogue
          intro _ uF _ ⟨_, hMemF, hCBF, hPMF, hPNF, hMF, _, hSF, _, _, _, hAccF⟩ _ _ _
          -- tiled_c
          apply StmtsStruct.assign_opaque (hTiledCOp uF hAccF).1
            (op_readsWithin_of_safeAt_zero (hTiledCOp uF hAccF).2)
          intro vTiledC
          -- offset_cm, offset_cn, safe_cm, safe_cn
          let offCMTile : Tile .int [BM] := ⟨fun i => ((seqStart.toNat + pm * BM + i.1.val : Nat) : Int)⟩
          let offCNTile : Tile .int [BN] := ⟨fun i => ((so + pn * BN + i.1.val : Nat) : Int)⟩
          let safeCMTile : Tile .int [BM] :=
            ⟨fun i => if pm * BM + i.1.val < M.toNat then ((seqStart.toNat + pm * BM + i.1.val : Nat) : Int) else 0⟩
          let safeCNTile : Tile .int [BN] :=
            ⟨fun i => if pn * BN + i.1.val < N then ((so + pn * BN + i.1.val : Nat) : Int) else (so : Int)⟩
          apply StmtsStruct.assign_exact (v := offCMTile)
            (by
              simp only [evalOp, BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq,
                not_false_eq_true, ne_eq, hSF, hPMF, Option.bind_eq_bind, Option.bind_some, Tile.scalar,
                Tile.vec, Tile.bop, NumericDType.add, NumericDType.mul, Broadcast.leftIndex,
                Broadcast.rightIndex, offCMTile]
              apply congrArg some; apply Tile.ext; intro ⟨mi, _⟩; dsimp only
              (conv_lhs => rw [hStartEq])
              simp only [Int.ofNat_eq_natCast]; push_cast; ring)
            (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
          apply StmtsStruct.assign_exact (v := offCNTile)
            (by
              simp only [evalOp, BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq,
                not_false_eq_true, ne_eq, hPNF, Option.bind_eq_bind, Option.bind_some, Tile.scalar,
                Tile.vec, Tile.bop, NumericDType.add, NumericDType.mul, Broadcast.leftIndex,
                Broadcast.rightIndex, offCNTile]
              apply congrArg some; apply Tile.ext; intro ⟨ni, _⟩; dsimp only; simp only [Int.ofNat_eq_natCast]; push_cast; ring)
            (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
          apply StmtsStruct.assign_exact (v := safeCMTile)
            (by
              simp only [evalOp, BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq,
                not_false_eq_true, ne_eq, hSF, hMF, Option.bind_eq_bind, Option.bind_some, Tile.scalar,
                Tile.bop, Tile.cop, Tile.select, NumericDType.add, ComparableDType.lt, Broadcast.leftIndex,
                Broadcast.rightIndex, offCMTile, safeCMTile]
              apply congrArg some; apply Tile.ext; intro ⟨mi, _⟩; dsimp only
              have hiff : ((seqStart.toNat + pm * BM + mi.val : Nat) : Int) < seqStart + M ↔
                  pm * BM + mi.val < M.toNat := by
                rw [hStartEq, hMEq]; simp only [Int.ofNat_eq_natCast, ← Int.natCast_add, Int.ofNat_lt]
                constructor <;> omega
              by_cases h : pm * BM + mi.val < M.toNat
              · simp only [hiff.mpr h, h, decide_true, ↓reduceIte]
              · simp only [show ¬ (((seqStart.toNat + pm * BM + mi.val : Nat) : Int) < seqStart + M) from fun h' => h (hiff.mp h'),
                  h, decide_false, Bool.false_eq_true, ↓reduceIte])
            (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
          apply StmtsStruct.assign_exact (v := safeCNTile)
            (by
              simp only [evalOp, BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq,
                not_false_eq_true, ne_eq, Option.bind_eq_bind, Option.bind_some, Tile.scalar,
                Tile.bop, Tile.cop, Tile.select, NumericDType.add, ComparableDType.lt, Broadcast.leftIndex,
                Broadcast.rightIndex, offCNTile, safeCNTile]
              apply congrArg some; apply Tile.ext; intro ⟨ni, _⟩; dsimp only
              simp only [Int.ofNat_eq_natCast]
              have hiff : ((so + pn * BN + ni.val : Nat) : Int) < (so : Int) + (N : Int) ↔
                  pn * BN + ni.val < N := by
                rw [← Int.natCast_add, Int.ofNat_lt]; constructor <;> omega
              by_cases h : pn * BN + ni.val < N
              · simp only [hiff.mpr h, h, decide_true, ↓reduceIte]
              · simp only [show ¬ (((so + pn * BN + ni.val : Nat) : Int) < (so : Int) + (N : Int)) from fun h' => h (hiff.mp h'),
                  h, decide_false, Bool.false_eq_true, ↓reduceIte])
            (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
          -- c_ptr
          let cPtrTile : Tile .ptr [BM, BN] :=
            ⟨fun i => (out, (safeCMTile.data (i.1, PUnit.unit) * (cm : Int) +
              safeCNTile.data (i.2.1, PUnit.unit) * (cn : Int)).toNat)⟩
          apply StmtsStruct.assign_exact (v := cPtrTile)
            (by
              simp only [evalOp, eval_ed1D_0_ofNat, eval_ed1D_1_ofNat, eval_ed1D_0_mk, eval_ed1D_1_mk,
                BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq,
                Option.bind_eq_bind, Option.bind_some, Tile.scalar, Tile.bop, Tile.ptrAdd, Tile.expandDim,
                NumericDType.add, NumericDType.mul, dropInsertedIndex_1D_0_mk, dropInsertedIndex_1D_1_mk,
                Broadcast.leftIndex, Broadcast.rightIndex, Region.cast, castTile_self, safeCMTile, safeCNTile, cPtrTile]
              apply congrArg some; apply Tile.ext; intro ⟨mi, ni, _⟩
              dsimp only; simp only [Nat.zero_add, Int.ofNat_eq_natCast])
            (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
          -- M = load seq_lens cur_batch (uF.mem = s0.mem, so evaluates to the exact same M)
          apply StmtsStruct.assign_exact (v := Tile.scalar M)
            (by
              simp only [evalOp, BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq,
                not_false_eq_true, ne_eq, hCBF, Option.bind_eq_bind, Option.bind_some, Tile.scalar,
                Region.cast, setReg_mem, BlockState.readMemTyped, BlockState.readMemAs, hMemF, M,
                BlockState.readMemValue, Int.toNat_natCast]
              rfl)
            (by
              apply op_readsWithin_load_region_none (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
              intro offs hoffs _
              have hO : offs = Tile.scalar batch :=
                Option.some.inj (hoffs.symm.trans (by
                  simp only [evalOp, BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq,
                    not_false_eq_true, ne_eq, hCBF, Option.bind_eq_bind, Option.bind_some, Tile.scalar]; rfl))
              subst hO; exact hRlens)
          -- c_mask
          let cMaskTile : Tile .bool [BM, BN] :=
            ⟨fun i => decide (pm * BM + i.1.val < M.toNat) && decide (pn * BN + i.2.1.val < N)⟩
          apply StmtsStruct.assign_exact (v := cMaskTile)
            (by
              simp only [evalOp, eval_ed1D_0_ofNat, eval_ed1D_1_ofNat, eval_ed1D_0_mk, eval_ed1D_1_mk,
                BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq,
                hSF, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Tile.bop, Tile.cop, Tile.expandDim,
                NumericDType.add, ComparableDType.lt, dropInsertedIndex_1D_0_mk, dropInsertedIndex_1D_1_mk,
                Broadcast.leftIndex, Broadcast.rightIndex, castTile_self, offCMTile, offCNTile, cMaskTile]
              apply congrArg some; apply Tile.ext; intro ⟨mi, ni, _⟩; dsimp only
              congr 1
              · exact decide_eq_decide.mpr (by
                  rw [hStartEq, hMEq]; simp only [Int.ofNat_eq_natCast, ← Int.natCast_add, Int.ofNat_lt]
                  constructor <;> omega)
              · exact decide_eq_decide.mpr (by
                  simp only [Int.ofNat_eq_natCast, ← Int.natCast_add, Int.ofNat_lt]
                  constructor <;> omega))
            (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
          have hcPtrActive : ∀ (mi : Fin BM) (ni : Fin BN),
              pm * BM + mi.val < M.toNat → pn * BN + ni.val < N →
              cPtrTile.data (mi, ni, PUnit.unit) =
                (out, (seqStart.toNat + pm * BM + mi.val) * cm + (so + pn * BN + ni.val) * cn) := by
            intro mi ni hmLt hnLt
            dsimp only [cPtrTile, safeCMTile, safeCNTile]
            simp only [hmLt, hnLt, ↓reduceIte]
            refine Prod.ext rfl ?_
            rw [← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_add, Int.toNat_natCast]
          exact hEpilogue hMPos hPmLt hLoraNe _ cPtrTile cMaskTile
            ⟨vTiledC, by simp only [BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]⟩
            (by simp only [BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
            (by simp only [BlockState.setReg_same, BlockState.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
            (fun _ _ => rfl) hcPtrActive
      · intro _; trivial
      · intro _ _ _ _ _
        apply StmtsStruct.nil_hit
        · intro a ⟨hWa, hNotB⟩
          exact hNotB ⟨decide_eq_true (hWonly a hWa).2.2.1, hWa⟩
        · trivial
    · intro _; trivial
    · intro _ _ _ _ _
      apply StmtsStruct.nil_hit
      · intro a ⟨hWa, hNotB⟩
        exact hNotB ⟨decide_eq_true (hWonly a hWa).2.1, hWa⟩
      · trivial
  · intro _; trivial
  · intro _ _ _ _ _
    apply StmtsStruct.nil_hit
    · intro a ⟨hWa, hNotB⟩
      exact hNotB ⟨decide_eq_true (hWonly a hWa).1, hWa⟩
    · trivial

private theorem sgmvExpandSlice_stmtsStruct_gen
    (inDtype : FloatDType)
    (wfmt : VeriTile.Bench.Repairs.SgmvExpandSlice.LowFormat)
    (ofmt : VeriTile.Bench.Repairs.SgmvExpandSlice.ScalarFormat)
    (sw lw aw : VeriTile.Bench.Repairs.SgmvExpandSlice.MetadataWidth)
    (inp lora out starts lens adaps : RegionName)
    (N K xm xk l0 lk ln cm cn so batch BM BN BK G : Nat) (EVEN_K ADD_INPUTS : Bool)
    (hN : 0 < N) (hBM : 0 < BM) (hBN : 0 < BN) (hBK : 0 < BK)
    (idx : GridIndex ⟨[G]⟩) (s0 : BlockState)
    (hpid0 : s0.pids 0 = idx.toPids 0)
    (hMetaNonneg : 0 < s0.readMemValue .int lens batch → s0.readMemValue .int adaps batch ≠ -1 →
      0 ≤ s0.readMemValue .int starts batch ∧ 0 ≤ s0.readMemValue .int adaps batch)
    (R W : WriteFootprint)
    (hRlens : R (lens, batch))
    (hRadaps : 0 < s0.readMemValue .int lens batch →
      ((idx.toPids 0 / ((N + BN - 1) / BN) * BM : Nat) : Int) < s0.readMemValue .int lens batch →
      R (adaps, batch))
    (hRstarts : 0 < s0.readMemValue .int lens batch →
      ((idx.toPids 0 / ((N + BN - 1) / BN) * BM : Nat) : Int) < s0.readMemValue .int lens batch →
      s0.readMemValue .int adaps batch ≠ -1 → R (starts, batch))
    (hRinp : 0 < s0.readMemValue .int lens batch →
      ((idx.toPids 0 / ((N + BN - 1) / BN) * BM : Nat) : Int) < s0.readMemValue .int lens batch →
      s0.readMemValue .int adaps batch ≠ -1 →
      ∀ (mi : Fin BM) (kStep : Nat) (ki : Fin BK),
        kStep < (K + BK - 1) / BK → (EVEN_K = Bool.true ∨ kStep * BK + ki.val < K) →
        R (inp, (s0.readMemValue .int starts batch).toNat * xm +
          ((idx.toPids 0 / ((N + BN - 1) / BN) * BM + mi.val) % (s0.readMemValue .int lens batch).toNat) * xm +
          (if kStep * BK + ki.val < K then kStep * BK + ki.val else 0) * xk))
    (hRlora : 0 < s0.readMemValue .int lens batch →
      ((idx.toPids 0 / ((N + BN - 1) / BN) * BM : Nat) : Int) < s0.readMemValue .int lens batch →
      s0.readMemValue .int adaps batch ≠ -1 →
      ∀ (ni : Fin BN) (kStep : Nat) (ki : Fin BK),
        kStep < (K + BK - 1) / BK → (EVEN_K = Bool.true ∨ kStep * BK + ki.val < K) →
        R (lora, l0 * (s0.readMemValue .int adaps batch).toNat +
          (if kStep * BK + ki.val < K then kStep * BK + ki.val else 0) * ln +
          ((idx.toPids 0 % ((N + BN - 1) / BN) * BN + ni.val) % N) * lk))
    (hRout : 0 < s0.readMemValue .int lens batch →
      ((idx.toPids 0 / ((N + BN - 1) / BN) * BM : Nat) : Int) < s0.readMemValue .int lens batch →
      s0.readMemValue .int adaps batch ≠ -1 → ADD_INPUTS = Bool.true →
      ∀ (mi : Fin BM) (ni : Fin BN),
        idx.toPids 0 / ((N + BN - 1) / BN) * BM + mi.val < (s0.readMemValue .int lens batch).toNat →
        idx.toPids 0 % ((N + BN - 1) / BN) * BN + ni.val < N →
        R (out, ((s0.readMemValue .int starts batch).toNat +
          idx.toPids 0 / ((N + BN - 1) / BN) * BM + mi.val) * cm +
          (so + idx.toPids 0 % ((N + BN - 1) / BN) * BN + ni.val) * cn))
    (hWout : 0 < s0.readMemValue .int lens batch →
      ((idx.toPids 0 / ((N + BN - 1) / BN) * BM : Nat) : Int) < s0.readMemValue .int lens batch →
      s0.readMemValue .int adaps batch ≠ -1 →
      ∀ (mi : Fin BM) (ni : Fin BN),
        idx.toPids 0 / ((N + BN - 1) / BN) * BM + mi.val < (s0.readMemValue .int lens batch).toNat →
        idx.toPids 0 % ((N + BN - 1) / BN) * BN + ni.val < N →
        W (out, ((s0.readMemValue .int starts batch).toNat +
          idx.toPids 0 / ((N + BN - 1) / BN) * BM + mi.val) * cm +
          (so + idx.toPids 0 % ((N + BN - 1) / BN) * BN + ni.val) * cn))
    (hWonly : ∀ a, W a →
      0 < s0.readMemValue .int lens batch ∧
      ((idx.toPids 0 / ((N + BN - 1) / BN) * BM : Nat) : Int) < s0.readMemValue .int lens batch ∧
      s0.readMemValue .int adaps batch ≠ -1 ∧ a.1 = out ∧
      ∃ (mi : Fin BM) (ni : Fin BN),
        idx.toPids 0 / ((N + BN - 1) / BN) * BM + mi.val < (s0.readMemValue .int lens batch).toNat ∧
        idx.toPids 0 % ((N + BN - 1) / BN) * BN + ni.val < N ∧
        a.2 = ((s0.readMemValue .int starts batch).toNat +
          idx.toPids 0 / ((N + BN - 1) / BN) * BM + mi.val) * cm +
          (so + idx.toPids 0 % ((N + BN - 1) / BN) * BN + ni.val) * cn) :
    StmtsStruct R W W
      (VeriTile.Bench.Repairs.SgmvExpandSlice.Pasted.originalKernel inDtype wfmt ofmt sw lw aw
        inp lora out starts lens adaps N K xm xk l0 lk ln cm cn so batch BM BN BK EVEN_K ADD_INPUTS).toAlgKernel.body
      s0 (fun _ => True) := by
  rw [sgmvExpandSlice_toAlgKernel_meta_eq]
  cases inDtype <;> cases wfmt <;> cases ofmt <;> (
    simp only [VeriTile.Bench.Repairs.SgmvExpandSlice.Pasted.originalKernel,
      VeriTile.Bench.Repairs.SgmvExpandSlice.Pasted.callSignature,
      VeriTile.Bench.Repairs.SgmvExpandSlice.LowFormat.scalar,
      VeriTile.Bench.Repairs.SgmvExpandSlice.ScalarFormat.dtype,
      ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
      ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
      ComputeDType.eraseDType, Except.bind, bind, ↓reduceIte]
    apply sgmvExpandSlice_body_stmts inp lora out starts lens adaps
      N K xm xk l0 lk ln cm cn so batch BM BN BK G EVEN_K ADD_INPUTS
      hN hBM hBN hBK idx s0 hpid0 hMetaNonneg R W
      hRlens hRadaps hRstarts hRinp hRlora hRout hWout hWonly
      _ _ (fun _ => ⟨⟨_, by simp [evalOp]; rfl⟩, by simp [Op.SafeAt]⟩)
      (fun _ => ⟨⟨_, by simp [evalOp]; rfl⟩, by simp [Op.SafeAt]⟩)
      _ (fun u ⟨vA, hvA⟩ ⟨vB, hvB⟩ ⟨vAcc, hvAcc⟩ => by
        try dsimp only [FloatDType.toTileDType] at hvA hvB
        first
        | (apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, hvA]; rfl⟩
             (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
           intro vACast
           apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg, hvB, hvAcc]; rfl⟩
             (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
           intro vAcc'
           exact StmtsStruct.nil ⟨⟨vAcc', by simp [BlockState.setReg]⟩, rfl,
             by simp [BlockState.setReg], by simp [BlockState.setReg], by simp [BlockState.setReg],
             by simp [BlockState.setReg], by simp [BlockState.setReg], by simp [BlockState.setReg],
             by simp [BlockState.setReg], by simp [BlockState.setReg], by simp [BlockState.setReg]⟩)
        | (apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, hvA, hvB, hvAcc]; rfl⟩
             (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
           intro vAcc'
           exact StmtsStruct.nil ⟨⟨vAcc', by simp [BlockState.setReg]⟩, rfl,
             by simp [BlockState.setReg], by simp [BlockState.setReg], by simp [BlockState.setReg],
             by simp [BlockState.setReg], by simp [BlockState.setReg], by simp [BlockState.setReg],
             by simp [BlockState.setReg], by simp [BlockState.setReg], by simp [BlockState.setReg]⟩))
      _ (fun u ⟨vAcc, hvAcc⟩ => ⟨⟨_, by simp [evalOp, hvAcc]; rfl⟩, by simp [Op.SafeAt]⟩)
      _ (fun hMPos hPmLt hLoraNe u cPtrs cMask ⟨vC, hvC⟩ hcP hcM hMaskEq hPtrActive => by
        first
        | (apply StmtsStruct.ifThenElse_constBool_hit (HitBranch := W) (Inv := fun _ => True)
           · intro hAddT
             apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, hcP, hcM]; rfl⟩
               (by
                 apply op_readsWithin_load_ptr_mask
                   (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                   (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                 intro ptrs hptrs ⟨mi, ni, _⟩ ⟨ms, hms, hact⟩
                 have hP : ptrs = cPtrs := Option.some.inj (hptrs.symm.trans (by simp [evalOp, hcP]))
                 have hM : ms = cMask := Option.some.inj (hms.symm.trans (by simp [evalOp, hcM]))
                 subst hP; subst hM
                 rw [hMaskEq mi ni, Bool.and_eq_true] at hact
                 have hmLt := of_decide_eq_true hact.1
                 have hnLt := of_decide_eq_true hact.2
                 rw [hPtrActive mi ni hmLt hnLt]
                 exact hRout hMPos hPmLt hLoraNe hAddT mi ni hmLt hnLt)
             intro vOut
             apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg, hvC]; rfl⟩
               (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
             intro vC'
             apply StmtsStruct.store_ptr_mask
               ⟨_, by simp [evalOp, BlockState.setReg]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
               (masks := cMask) (by simp [evalOp, BlockState.setReg, hcM]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
               (ptrs := cPtrs) (by simp [evalOp, BlockState.setReg, hcP]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
             · intro ⟨mi, ni, _⟩ hact
               rw [hMaskEq mi ni, Bool.and_eq_true] at hact
               have hmLt := of_decide_eq_true hact.1
               have hnLt := of_decide_eq_true hact.2
               rw [hPtrActive mi ni hmLt hnLt]
               exact hWout hMPos hPmLt hLoraNe mi ni hmLt hnLt
             · intro _ _ _ _ _ _
               apply StmtsStruct.nil_hit
               · intro a ⟨hWa, hNotHit⟩
                 rcases hWonly a hWa with ⟨_, _, _, hr, mi, ni, hmLt, hnLt, ho⟩
                 apply hNotHit
                 refine ⟨(mi, ni, PUnit.unit), by rw [hMaskEq mi ni]; simp [hmLt, hnLt], ?_⟩
                 rw [hPtrActive mi ni hmLt hnLt]
                 exact Prod.ext hr.symm ho.symm
               · trivial
           · intro _
             apply StmtsStruct.store_ptr_mask
               ⟨_, by simp [evalOp, hvC]; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
               (masks := cMask) (by simp [evalOp, hcM]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
               (ptrs := cPtrs) (by simp [evalOp, hcP]) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
             · intro ⟨mi, ni, _⟩ hact
               rw [hMaskEq mi ni, Bool.and_eq_true] at hact
               have hmLt := of_decide_eq_true hact.1
               have hnLt := of_decide_eq_true hact.2
               rw [hPtrActive mi ni hmLt hnLt]
               exact hWout hMPos hPmLt hLoraNe mi ni hmLt hnLt
             · intro _ _ _ _ _ _
               apply StmtsStruct.nil_hit
               · intro a ⟨hWa, hNotHit⟩
                 rcases hWonly a hWa with ⟨_, _, _, hr, mi, ni, hmLt, hnLt, ho⟩
                 apply hNotHit
                 refine ⟨(mi, ni, PUnit.unit), by rw [hMaskEq mi ni]; simp [hmLt, hnLt], ?_⟩
                 rw [hPtrActive mi ni hmLt hnLt]
                 exact Prod.ext hr.symm ho.symm
               · trivial
           · intro _ _ _ _ _
             exact StmtsStruct.nil_hit (fun _ ⟨h1, h2⟩ => h2 h1) trivial)
        | (apply StmtsStruct.ifThen_constBool
             (Inv := fun u' =>
               HasReg u' _ [BM, BN] "tiled_c" ∧
               u'.regs .ptr [BM, BN] "c_ptr" = some cPtrs ∧
               u'.regs .bool [BM, BN] "c_mask" = some cMask)
           · intro hAddT
             apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, hcP, hcM]; rfl⟩
               (by
                 apply op_readsWithin_load_ptr_mask
                   (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                   (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
                 intro ptrs hptrs ⟨mi, ni, _⟩ ⟨ms, hms, hact⟩
                 have hP : ptrs = cPtrs := Option.some.inj (hptrs.symm.trans (by simp [evalOp, hcP]))
                 have hM : ms = cMask := Option.some.inj (hms.symm.trans (by simp [evalOp, hcM]))
                 subst hP; subst hM
                 rw [hMaskEq mi ni, Bool.and_eq_true] at hact
                 have hmLt := of_decide_eq_true hact.1
                 have hnLt := of_decide_eq_true hact.2
                 rw [hPtrActive mi ni hmLt hnLt]
                 exact hRout hMPos hPmLt hLoraNe hAddT mi ni hmLt hnLt)
             intro vOut
             apply StmtsStruct.assign_opaque ⟨_, by simp [evalOp, BlockState.setReg, hvC]; rfl⟩
               (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
             intro vC'
             exact StmtsStruct.nil ⟨⟨vC', by simp [BlockState.setReg]⟩,
               by simp [BlockState.setReg, hcP], by simp [BlockState.setReg, hcM]⟩
           · intro _; exact ⟨⟨vC, hvC⟩, hcP, hcM⟩
           · intro u' ⟨⟨vC', hvC'⟩, hcP', hcM'⟩ _ _ _
             apply StmtsStruct.store_ptr_mask
               ⟨_, by simp [evalOp, hvC']; rfl⟩ (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
               (masks := cMask) (by simp [evalOp, hcM']) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
               (ptrs := cPtrs) (by simp [evalOp, hcP']) (op_readsWithin_of_safeAt_zero (by simp [Op.SafeAt]))
             · intro ⟨mi, ni, _⟩ hact
               rw [hMaskEq mi ni, Bool.and_eq_true] at hact
               have hmLt := of_decide_eq_true hact.1
               have hnLt := of_decide_eq_true hact.2
               rw [hPtrActive mi ni hmLt hnLt]
               exact hWout hMPos hPmLt hLoraNe mi ni hmLt hnLt
             · intro _ _ _ _ _ _
               apply StmtsStruct.nil_hit
               · intro a ⟨hWa, hNotHit⟩
                 rcases hWonly a hWa with ⟨_, _, _, hr, mi, ni, hmLt, hnLt, ho⟩
                 apply hNotHit
                 refine ⟨(mi, ni, PUnit.unit), by rw [hMaskEq mi ni]; simp [hmLt, hnLt], ?_⟩
                 rw [hPtrActive mi ni hmLt hnLt]
                 exact Prod.ext hr.symm ho.symm
               · trivial)))

/-- Structural opaque-FP whole-grid theorem for `sgmv_expand_slice`
    (`SgmvExpandSlice.Pasted.originalKernel`), covering ALL `(input_dtype, weight_format,
    output_format, starts_width, lengths_width, adapters_width)` profiles and ALL
    `(EVEN_K, ADD_INPUTS)` flags on 1D grid `⟨[G]⟩`.
    Host launcher `_sgmv_expand_slice_repaired` (`sgmv_expand_slice.py:131-178`) checks
    `slice_offset + N ≤ C` (line 131), separate backing storage between output and read operands
    (lines 139-147), nonnegative `start` and `start + length ≤ min(token_nums, output_tensor.shape[0])`
    and `0 ≤ adapter < L` for active segments (lines 160-162), and launches per-batch 1D grids
    `(cdiv(length, 32) * cdiv(N, 32),)` with `cm_stride = C`, `cn_stride = 1`.
    The theorem requires `0 < N, BM, BN, BK, cn`, `(so + N) * cn ≤ cm`, and (when active:
    `0 < M ∧ lora_index ≠ -1`) nonnegative `cur_seq_start` and `lora_index` plus output-row
    fit `cur_seq_start.toNat + M.toNat ≤ outRows`. -/
theorem sgmvExpandSlice_structural
    (inDtype : FloatDType)
    (wfmt : VeriTile.Bench.Repairs.SgmvExpandSlice.LowFormat)
    (ofmt : VeriTile.Bench.Repairs.SgmvExpandSlice.ScalarFormat)
    (sw lw aw : VeriTile.Bench.Repairs.SgmvExpandSlice.MetadataWidth)
    (inp lora out starts lens adaps : RegionName)
    (N K xm xk l0 lk ln cm cn so batch BM BN BK G outRows : Nat) (EVEN_K ADD_INPUTS : Bool)
    (hN : 0 < N) (hBM : 0 < BM) (hBN : 0 < BN) (hBK : 0 < BK)
    (hcn : 0 < cn) (hcm : (so + N) * cn ≤ cm)
    (s : BlockState)
    (hMeta : 0 < s.readMemValue .int lens batch → s.readMemValue .int adaps batch ≠ -1 →
      0 ≤ s.readMemValue .int starts batch ∧ 0 ≤ s.readMemValue .int adaps batch ∧
      (s.readMemValue .int starts batch).toNat + (s.readMemValue .int lens batch).toNat ≤ outRows) :
    GridStructural
      (VeriTile.Bench.Repairs.SgmvExpandSlice.Pasted.originalKernel inDtype wfmt ofmt sw lw aw
        inp lora out starts lens adaps N K xm xk l0 lk ln cm cn so batch BM BN BK EVEN_K ADD_INPUTS)
      ⟨[G]⟩ s
      (sgmvExpandSliceWrites out starts lens adaps N cm cn so batch BM BN G s)
      (sgmvExpandSliceReadDom inp lora out starts lens adaps N K xm xk l0 lk ln cm cn so batch BM BN BK G EVEN_K ADD_INPUTS s) ∧
    (∀ idx a, sgmvExpandSliceWrites out starts lens adaps N cm cn so batch BM BN G s idx a →
      a.1 = out ∧ a.2 < outRows * cm) := by
  refine ⟨?_, sgmvExpandSlice_foot_inBounds out starts lens adaps N cm cn so batch BM BN G outRows
    hcn hcm s (fun hM hL => (hMeta hM hL).2.2)⟩
  have halg := sgmvExpandSlice_toAlgorithm_ok inDtype wfmt ofmt sw lw aw
    inp lora out starts lens adaps N K xm xk l0 lk ln cm cn so batch BM BN BK EVEN_K ADD_INPUTS
  apply GridStructural.ofProgramStatic halg
    (staticWrites := sgmvExpandSliceWrites out starts lens adaps N cm cn so batch BM BN G s)
  · intro _ _ h; exact h
  · intro idx
    apply StmtsStruct.toProgramStructural
    exact sgmvExpandSlice_stmtsStruct_gen inDtype wfmt ofmt sw lw aw
      inp lora out starts lens adaps N K xm xk l0 lk ln cm cn so batch BM BN BK G EVEN_K ADD_INPUTS
      hN hBM hBN hBK idx (s.withGridIndex idx) rfl
      (fun hM hL => ⟨(hMeta hM hL).1, (hMeta hM hL).2.1⟩)
      (sgmvExpandSliceReadDom inp lora out starts lens adaps N K xm xk l0 lk ln cm cn so batch BM BN BK G EVEN_K ADD_INPUTS s idx)
      (sgmvExpandSliceWrites out starts lens adaps N cm cn so batch BM BN G s idx)
      (Or.inl (Or.inl (Or.inl rfl)))
      (fun hM hPm => Or.inl (Or.inl (Or.inr ⟨hM, hPm, rfl⟩)))
      (fun hM hPm hL => Or.inl (Or.inr ⟨hM, hPm, hL, rfl⟩))
      (fun hM hPm hL mi kStep ki hkLt hEv => Or.inr (Or.inl (Or.inl ⟨hM, hPm, hL, rfl, mi, kStep, ki, hkLt, hEv, rfl⟩)))
      (fun hM hPm hL ni kStep ki hkLt hEv => Or.inr (Or.inl (Or.inr ⟨hM, hPm, hL, rfl, ni, kStep, ki, hkLt, hEv, rfl⟩)))
      (fun hM hPm hL hAdd mi ni hmLt hnLt => Or.inr (Or.inr ⟨hM, hPm, hL, hAdd, rfl, mi, ni, hmLt, hnLt, rfl⟩))
      (fun hM hPm hL mi ni hmLt hnLt => ⟨hM, hPm, hL, rfl, mi, ni, hmLt, hnLt, rfl⟩)
      (fun _ h => h)
  · intro m idx j hAgree ⟨a0, hM0, hPm0, hL0, _⟩ _ F_j hExecJ
    -- Active `idx` has all 3 metadata cells `(lens, batch)`, `(adaps, batch)`, `(starts, batch)`
    -- in `readDom idx`, so `m` agrees with `s.mem` on all 3 metadata cells for every program `j`.
    have hmLens : m lens batch = s.mem lens batch := hAgree lens batch (Or.inl (Or.inl (Or.inl rfl)))
    have hmAdaps : m adaps batch = s.mem adaps batch := hAgree adaps batch (Or.inl (Or.inl (Or.inr ⟨hM0, hPm0, rfl⟩)))
    have hmStarts : m starts batch = s.mem starts batch := hAgree starts batch (Or.inl (Or.inr ⟨hM0, hPm0, hL0, rfl⟩))
    let stJ := ({ s with mem := m } : BlockState).withGridIndex j
    have hRdLens : stJ.readMemValue .int lens batch = s.readMemValue .int lens batch := by
      simp only [stJ, BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids,
        BlockState.readMemValue, BlockState.readMemTyped, BlockState.readMemAs, hmLens]
    have hRdAdaps : stJ.readMemValue .int adaps batch = s.readMemValue .int adaps batch := by
      simp only [stJ, BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids,
        BlockState.readMemValue, BlockState.readMemTyped, BlockState.readMemAs, hmAdaps]
    have hRdStarts : stJ.readMemValue .int starts batch = s.readMemValue .int starts batch := by
      simp only [stJ, BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids,
        BlockState.readMemValue, BlockState.readMemTyped, BlockState.readMemAs, hmStarts]
    have hSt := sgmvExpandSlice_stmtsStruct_gen inDtype wfmt ofmt sw lw aw
      inp lora out starts lens adaps N K xm xk l0 lk ln cm cn so batch BM BN BK G EVEN_K ADD_INPUTS
      hN hBM hBN hBK j stJ rfl
      (by rw [hRdLens, hRdAdaps, hRdStarts]; exact fun hM hL => ⟨(hMeta hM hL).1, (hMeta hM hL).2.1⟩)
      (fun _ => True)
      (sgmvExpandSliceWrites out starts lens adaps N cm cn so batch BM BN G s j)
      trivial (fun _ _ => trivial) (fun _ _ _ => trivial)
      (fun _ _ _ _ _ _ _ _ => trivial) (fun _ _ _ _ _ _ _ _ => trivial)
      (fun _ _ _ _ _ _ _ _ => trivial)
      (by rw [hRdLens, hRdAdaps, hRdStarts]; exact fun hM hPm hL mi ni hmLt hnLt => ⟨hM, hPm, hL, rfl, mi, ni, hmLt, hnLt, rfl⟩)
      (by rw [hRdLens, hRdAdaps, hRdStarts]; exact fun _ h => h)
    obtain ⟨F0, hExec0, hWrite0, _, _, _, _, _⟩ := hSt
    have hEqF : F_j = F0 := Option.some.inj (hExecJ.symm.trans hExec0)
    rw [hEqF]
    exact hWrite0
  · exact sgmvExpandSlice_writes_disjoint out starts lens adaps N cm cn so batch BM BN G hN hBN hcn hcm s

/-- Structural opaque-FP whole-grid corollary for `SgmvExpandSlice.kernel`
    (also covers `ByteSeparated.source` and all 48 `sourceFace` instantiations). -/
theorem sgmvExpandSlice_kernel_structural
    (abi : VeriTile.Bench.Repairs.SgmvExpandSlice.SourceABI)
    (p : VeriTile.Bench.Repairs.SgmvExpandSlice.KernelArgs) (G outRows : Nat)
    (hN : 0 < p.columns) (hcn : 0 < p.outputColumnStride)
    (hcm : (p.slice + p.columns) * p.outputColumnStride ≤ p.outputRowStride)
    (s : BlockState)
    (hMeta : 0 < s.readMemValue .int p.lengths p.batch → s.readMemValue .int p.adapters p.batch ≠ -1 →
      0 ≤ s.readMemValue .int p.starts p.batch ∧ 0 ≤ s.readMemValue .int p.adapters p.batch ∧
      (s.readMemValue .int p.starts p.batch).toNat + (s.readMemValue .int p.lengths p.batch).toNat ≤ outRows) :
    GridStructural
      (VeriTile.Bench.Repairs.SgmvExpandSlice.kernel abi p)
      ⟨[G]⟩ s
      (sgmvExpandSliceWrites p.output p.starts p.lengths p.adapters
        p.columns p.outputRowStride p.outputColumnStride p.slice p.batch 32 32 G s)
      (sgmvExpandSliceReadDom p.input p.weight p.output p.starts p.lengths p.adapters
        p.columns p.inner p.inputRowStride p.inputInnerStride p.adapterStride
        p.weightColumnStride p.weightInnerStride p.outputRowStride p.outputColumnStride
        p.slice p.batch 32 32 16 G (p.inner % 16 == 0) abi.addInputs s) ∧
    (∀ idx a, sgmvExpandSliceWrites p.output p.starts p.lengths p.adapters
        p.columns p.outputRowStride p.outputColumnStride p.slice p.batch 32 32 G s idx a →
      a.1 = p.output ∧ a.2 < outRows * p.outputRowStride) := by
  have hKernelEq : VeriTile.Bench.Repairs.SgmvExpandSlice.kernel abi p =
      VeriTile.Bench.Repairs.SgmvExpandSlice.Pasted.originalKernel
        abi.input.dtype abi.weight abi.output abi.startsWidth abi.lengthsWidth abi.adaptersWidth
        p.input p.weight p.output p.starts p.lengths p.adapters
        p.columns p.inner p.inputRowStride p.inputInnerStride p.adapterStride
        p.weightColumnStride p.weightInnerStride p.outputRowStride p.outputColumnStride
        p.slice p.batch 32 32 16 (p.inner % 16 == 0) abi.addInputs := by
    cases abi with
    | mk inp w out sw lw aw addIn =>
      cases w <;> cases out <;> cases sw <;> cases lw <;> cases aw <;> rfl
  rw [hKernelEq]
  exact sgmvExpandSlice_structural
    abi.input.dtype abi.weight abi.output abi.startsWidth abi.lengthsWidth abi.adaptersWidth
    p.input p.weight p.output p.starts p.lengths p.adapters
    p.columns p.inner p.inputRowStride p.inputInnerStride p.adapterStride
    p.weightColumnStride p.weightInnerStride p.outputRowStride p.outputColumnStride
    p.slice p.batch 32 32 16 G outRows (p.inner % 16 == 0) abi.addInputs
    hN (by decide) (by decide) (by decide) hcn hcm s hMeta

/-! ## Section 11: Concrete Zero-Binder Non-Vacuity Witnesses (8/8 Accepted Rows)

All 8 accepted rows in Batch 6 have zero-binder concrete witnesses below that discharge
every premise of the corresponding structural theorem and exercise all five properties:
(1) ordinary whole-grid launch existence, (2) exterior write-frame preservation,
(3) cross-program `read_locality` under a perturbed memory cell outside program 0's `readDom`,
(4) pairwise cross-program `WriteFootprint.disjoint`, and (5) in-bounds output extent.
The 2 refused rows (`bgmv_shrink_kernel` and `fp4_to_bf16`) are audited directly via their
refusal theorems in Section 12. -/

/-- Concrete zero-binder witness 1 (`batched_vecmat_mult`, 2D grid `⟨[2, 2]⟩`, `4 × 4 × 4`,
    block `2 × 2 × 2`): proves ordinary launch existence, exterior preservation at `("O", 16)` and
    `("A", 0)`, cross-program `read_locality` (perturbing row-2 input `("A", 8)` preserves
    program `(0, 0)`'s output `("O", 0)`), pairwise write-disjointness, and output extent `< 16`. -/
theorem witness_batchedVecmatMult_4x4x4 :
    let mPerturbed : RegionName → Nat → MemCell :=
      fun r o => if r = "A" ∧ o = 8 then MemCell.of .fp32 (some 99) else witnessInitState.mem r o
    (∃ F : BlockState,
      Nonempty (Kernel.GridLaunchedOrdinary
        (VeriTile.Bench.Repairs.BatchedVecmatMult.sourceKernel "A" "B" "O" 4 4 4 2 2 2).toAlgKernel
        ⟨[2, 2]⟩ witnessInitState F) ∧
      F.mem "O" 16 = witnessInitState.mem "O" 16 ∧
      F.mem "A" 0 = witnessInitState.mem "A" 0) ∧
    (∀ F₁ F₂ : BlockState,
      Kernel.GridLaunchedOrdinary
        (VeriTile.Bench.Repairs.BatchedVecmatMult.sourceKernel "A" "B" "O" 4 4 4 2 2 2).toAlgKernel
        ⟨[2, 2]⟩ witnessInitState F₁ →
      Kernel.GridLaunchedOrdinary
        (VeriTile.Bench.Repairs.BatchedVecmatMult.sourceKernel "A" "B" "O" 4 4 4 2 2 2).toAlgKernel
        ⟨[2, 2]⟩ { witnessInitState with mem := mPerturbed } F₂ →
      F₂.mem "O" 0 = F₁.mem "O" 0) ∧
    WriteFootprint.disjoint
      (batchedVecmatMultWrites "O" 4 2 2 2 2 (mkIdx2D (S := 2) (H := 2) 0 0 (by decide) (by decide)))
      (batchedVecmatMultWrites "O" 4 2 2 2 2 (mkIdx2D (S := 2) (H := 2) 0 1 (by decide) (by decide))) ∧
    WriteFootprint.disjoint
      (batchedVecmatMultWrites "O" 4 2 2 2 2 (mkIdx2D (S := 2) (H := 2) 0 0 (by decide) (by decide)))
      (batchedVecmatMultWrites "O" 4 2 2 2 2 (mkIdx2D (S := 2) (H := 2) 1 0 (by decide) (by decide))) ∧
    (∀ idx a, batchedVecmatMultWrites "O" 4 2 2 2 2 idx a → a.1 = "O" ∧ a.2 < 16) := by
  intro mPerturbed
  obtain ⟨hS, hBnd⟩ := batchedVecmatMult_structural "A" "B" "O" 4 4 4 2 2 2 2 2
    (by decide) (by decide) (by decide) (by decide) witnessInitState
  obtain ⟨F, ⟨hL⟩⟩ := hS.launch_exists
  refine ⟨⟨F, ⟨hL⟩, ?_, ?_⟩, ?_, hS.writes_disjoint _ _ (by
    intro heq; have h1 := congrFun heq ⟨1, by decide⟩
    simp only [mkIdx2D, Nat.one_ne_zero, ↓reduceDIte, Fin.mk.injEq] at h1; omega),
    hS.writes_disjoint _ _ (by
    intro heq; have h0 := congrFun heq ⟨0, by decide⟩
    simp only [mkIdx2D, ↓reduceDIte, Fin.mk.injEq] at h0; omega),
    hBnd⟩
  · apply hS.frame F hL
    intro idx hW
    have ⟨_, hlt⟩ := hBnd idx ("O", 16) hW
    omega
  · apply hS.frame F hL
    intro idx hW
    have ⟨hEq, _⟩ := hBnd idx ("A", 0) hW
    exact (by decide : ("A" : RegionName) ≠ "O") hEq
  · intro F₁ F₂ hL₁ hL₂
    refine hS.read_locality mPerturbed F₁ F₂ hL₁ hL₂
      (mkIdx2D (S := 2) (H := 2) 0 0 (by decide) (by decide)) ?_ "O" 0 ?_
    · intro r o hdom
      dsimp only [mPerturbed]
      split
      · next h =>
        rcases h with ⟨rfl, rfl⟩
        rcases hdom with ⟨_, mi, kstep, ki, hkLt, ho⟩ | ⟨hAB, _⟩
        · simp only [mkIdx2D_toPids0] at ho
          have := mi.isLt; have := ki.isLt; omega
        · exact absurd hAB (by decide)
      · rfl
    · exact ⟨rfl, ⟨0, by decide⟩, ⟨0, by decide⟩, by simp [mkIdx2D_toPids0, mkIdx2D_toPids1]⟩

/-- Concrete zero-binder witness 2 (`dequantize_rowwise`, 1D grid `⟨[2]⟩`, `BLOCK_SIZE = 4`, `P2 = 4`):
    proves ordinary launch existence, exterior preservation at `("Y", 8)` and `("X", 0)`,
    cross-program `read_locality` (perturbing row-1 input `("X", 4)` preserves row-0 output `("Y", 0)`),
    pairwise write-disjointness, and output extent `< 8`. -/
theorem witness_dequantizeRowwise_2x4 :
    let s0 : BlockState := witnessInitState.setReg "inv_127" .real [] (Tile.scalar (some (1 / 127 : ℝ)))
    let mPerturbed : RegionName → Nat → MemCell :=
      fun r o => if r = "X" ∧ o = 4 then MemCell.of .int 42 else s0.mem r o
    (∃ F : BlockState,
      Nonempty (Kernel.GridLaunchedOrdinary
        (VeriTile.Bench.Repairs.DequantizeRowwise.bodyKernel "X" "S" "Y" 4 4).toAlgKernel
        ⟨[2]⟩ s0 F) ∧
      F.mem "Y" 8 = s0.mem "Y" 8 ∧
      F.mem "X" 0 = s0.mem "X" 0) ∧
    (∀ F₁ F₂ : BlockState,
      Kernel.GridLaunchedOrdinary
        (VeriTile.Bench.Repairs.DequantizeRowwise.bodyKernel "X" "S" "Y" 4 4).toAlgKernel
        ⟨[2]⟩ s0 F₁ →
      Kernel.GridLaunchedOrdinary
        (VeriTile.Bench.Repairs.DequantizeRowwise.bodyKernel "X" "S" "Y" 4 4).toAlgKernel
        ⟨[2]⟩ { s0 with mem := mPerturbed } F₂ →
      F₂.mem "Y" 0 = F₁.mem "Y" 0) ∧
    WriteFootprint.disjoint
      (dequantizeRowwiseWrites "Y" 4 4 2 (mkIdx1D (M := 2) 0 (by decide)))
      (dequantizeRowwiseWrites "Y" 4 4 2 (mkIdx1D (M := 2) 1 (by decide))) ∧
    (∀ idx a, dequantizeRowwiseWrites "Y" 4 4 2 idx a → a.1 = "Y" ∧ a.2 < 8) := by
  intro s0 mPerturbed
  obtain ⟨hS, hBnd⟩ := dequantizeRowwise_structural "X" "S" "Y" 4 4 2 s0
    ⟨Tile.scalar (some (1 / 127 : ℝ)), BlockState.setReg_same _ _ _ _ _⟩
  obtain ⟨F, ⟨hL⟩⟩ := hS.launch_exists
  refine ⟨⟨F, ⟨hL⟩, ?_, ?_⟩, ?_, hS.writes_disjoint _ _ (by
    intro heq; have h0 := congrFun heq ⟨0, by decide⟩
    simp only [mkIdx1D, Fin.mk.injEq] at h0; omega), hBnd⟩
  · apply hS.frame F hL
    intro idx hW
    have ⟨_, hlt⟩ := hBnd idx ("Y", 8) hW; omega
  · apply hS.frame F hL
    intro idx hW
    have ⟨hEq, _⟩ := hBnd idx ("X", 0) hW
    exact (by decide : ("X" : RegionName) ≠ "Y") hEq
  · intro F₁ F₂ hL₁ hL₂
    refine hS.read_locality mPerturbed F₁ F₂ hL₁ hL₂ (mkIdx1D (M := 2) 0 (by decide)) ?_ "Y" 0 ?_
    · intro r o hdom
      dsimp only [mPerturbed]
      split
      · next h =>
        rcases h with ⟨rfl, rfl⟩
        rcases hdom with ⟨_, c, hc, ho⟩ | hXS
        · rw [mkIdx1D_toPids0] at ho; omega
        · exact absurd hXS.1 (by decide)
      · rfl
    · exact ⟨rfl, 0, by decide, by simp [mkIdx1D_toPids0]⟩

/-- Concrete zero-binder witness 3 (`iv_dependent_matmul`, schedule `.two`, `dtype = .fp16`,
    1D grid `⟨[4]⟩`, `4 × 4 × 4`, block `2 × 2 × 2`): proves ordinary launch existence, exterior
    preservation at `("C", 16)` and `("A", 0)`, cross-program `read_locality` (perturbing row-2 input
    `("A", 8)` preserves program `0`'s output `("C", 0)`), pairwise write-disjointness, and output
    extent `< 16`. -/
theorem witness_ivDependentMatmul_4x4x4 :
    let mPerturbed : RegionName → Nat → MemCell :=
      fun r o => if r = "A" ∧ o = 8 then MemCell.of .fp16 (FloatDType.fp16.ofReal 7) else witnessInitState.mem r o
    (∃ F : BlockState,
      Nonempty (Kernel.GridLaunchedOrdinary
        (VeriTile.Bench.Repairs.IvDependentMatmulDotShape.Kernel.originalKernel .fp16
          "A" "B" "C" 4 4 4 4 1 4 1 4 1 2 2 2
          VeriTile.Bench.TritonBenchG.IvDependentMatmul.Kernels.Schedule.two.name).toAlgKernel
        ⟨[4]⟩ witnessInitState F) ∧
      F.mem "C" 16 = witnessInitState.mem "C" 16 ∧
      F.mem "A" 0 = witnessInitState.mem "A" 0) ∧
    (∀ F₁ F₂ : BlockState,
      Kernel.GridLaunchedOrdinary
        (VeriTile.Bench.Repairs.IvDependentMatmulDotShape.Kernel.originalKernel .fp16
          "A" "B" "C" 4 4 4 4 1 4 1 4 1 2 2 2
          VeriTile.Bench.TritonBenchG.IvDependentMatmul.Kernels.Schedule.two.name).toAlgKernel
        ⟨[4]⟩ witnessInitState F₁ →
      Kernel.GridLaunchedOrdinary
        (VeriTile.Bench.Repairs.IvDependentMatmulDotShape.Kernel.originalKernel .fp16
          "A" "B" "C" 4 4 4 4 1 4 1 4 1 2 2 2
          VeriTile.Bench.TritonBenchG.IvDependentMatmul.Kernels.Schedule.two.name).toAlgKernel
        ⟨[4]⟩ { witnessInitState with mem := mPerturbed } F₂ →
      F₂.mem "C" 0 = F₁.mem "C" 0) ∧
    WriteFootprint.disjoint
      (ivDependentMatmulWrites "C" 4 4 4 1 2 2 4 (mkIdx1D (M := 4) 0 (by decide)))
      (ivDependentMatmulWrites "C" 4 4 4 1 2 2 4 (mkIdx1D (M := 4) 1 (by decide))) ∧
    WriteFootprint.disjoint
      (ivDependentMatmulWrites "C" 4 4 4 1 2 2 4 (mkIdx1D (M := 4) 0 (by decide)))
      (ivDependentMatmulWrites "C" 4 4 4 1 2 2 4 (mkIdx1D (M := 4) 2 (by decide))) ∧
    (∀ idx a, ivDependentMatmulWrites "C" 4 4 4 1 2 2 4 idx a → a.1 = "C" ∧ a.2 < 16) := by
  intro mPerturbed
  obtain ⟨hS, hBnd⟩ := ivDependentMatmul_structural .fp16 "A" "B" "C" 4 4 4 4 1 4 1 4 1 2 2 2 4 .two
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) witnessInitState
  obtain ⟨F, ⟨hL⟩⟩ := hS.launch_exists
  refine ⟨⟨F, ⟨hL⟩, ?_, ?_⟩, ?_, hS.writes_disjoint _ _ (by
    intro heq; have h0 := congrFun heq ⟨0, by decide⟩; simp only [mkIdx1D, Fin.mk.injEq] at h0; omega),
    hS.writes_disjoint _ _ (by
    intro heq; have h0 := congrFun heq ⟨0, by decide⟩; simp only [mkIdx1D, Fin.mk.injEq] at h0; omega),
    hBnd⟩
  · apply hS.frame F hL
    intro idx hW; have ⟨_, hlt⟩ := hBnd idx ("C", 16) hW; omega
  · apply hS.frame F hL
    intro idx hW; have ⟨hEq, _⟩ := hBnd idx ("A", 0) hW
    exact (by decide : ("A" : RegionName) ≠ "C") hEq
  · intro F₁ F₂ hL₁ hL₂
    refine hS.read_locality mPerturbed F₁ F₂ hL₁ hL₂ (mkIdx1D (M := 4) 0 (by decide)) ?_ "C" 0 ?_
    · intro r o hdom
      dsimp only [mPerturbed]
      split
      · next h =>
        rcases h with ⟨rfl, rfl⟩
        rcases hdom with ⟨_, mi, kblk, ki, _, hkiLt, ho⟩ | ⟨hAB, _⟩
        · simp only [mkIdx1D_toPids0] at ho
          have := mi.isLt; omega
        · exact absurd hAB (by decide)
      · rfl
    · exact ⟨rfl, ⟨0, by decide⟩, ⟨0, by decide⟩, by simp [mkIdx1D_toPids0], by simp [mkIdx1D_toPids0],
        by simp [mkIdx1D_toPids0]⟩

/-- Concrete zero-binder witness 4 (`matmul_dequantize_int4`, `NO_GROUPS = false`, `dtype = .fp16`,
    1D swizzled grid `⟨[4]⟩`, `4 × 16 × 16`, block `2 × 8 × 8`, `gs = 8`, `GSM = 2`):
    proves ordinary launch existence, exterior preservation at `("C", 64)` and `("A", 0)`,
    cross-program `read_locality` (perturbing row-2 input `("A", 32)` preserves program `0`'s
    output `("C", 0)`), pairwise write-disjointness, and output extent `< 64`. -/
theorem witness_matmulDequantizeInt4_4x16x16 :
    let mPerturbed : RegionName → Nat → MemCell :=
      fun r o => if r = "A" ∧ o = 32 then MemCell.of .fp16 (FloatDType.fp16.ofReal 5) else witnessInitState.mem r o
    (∃ F : BlockState,
      Nonempty (Kernel.GridLaunchedOrdinary
        (VeriTile.Bench.TritonBenchG.MatmulDequantizeInt4.Source.originalKernel .fp16
          "A" "B" "C" "Sc" "Zr" 4 16 16 16 1 16 1 16 1 16 1 2 1 8 2 8 8 2 Bool.false).toAlgKernel
        ⟨[((4 + 2 - 1) / 2) * ((16 + 8 - 1) / 8)]⟩ witnessInitState F) ∧
      F.mem "C" 64 = witnessInitState.mem "C" 64 ∧
      F.mem "A" 0 = witnessInitState.mem "A" 0) ∧
    (∀ F₁ F₂ : BlockState,
      Kernel.GridLaunchedOrdinary
        (VeriTile.Bench.TritonBenchG.MatmulDequantizeInt4.Source.originalKernel .fp16
          "A" "B" "C" "Sc" "Zr" 4 16 16 16 1 16 1 16 1 16 1 2 1 8 2 8 8 2 Bool.false).toAlgKernel
        ⟨[((4 + 2 - 1) / 2) * ((16 + 8 - 1) / 8)]⟩ witnessInitState F₁ →
      Kernel.GridLaunchedOrdinary
        (VeriTile.Bench.TritonBenchG.MatmulDequantizeInt4.Source.originalKernel .fp16
          "A" "B" "C" "Sc" "Zr" 4 16 16 16 1 16 1 16 1 16 1 2 1 8 2 8 8 2 Bool.false).toAlgKernel
        ⟨[((4 + 2 - 1) / 2) * ((16 + 8 - 1) / 8)]⟩ { witnessInitState with mem := mPerturbed } F₂ →
      F₂.mem "C" 0 = F₁.mem "C" 0) ∧
    WriteFootprint.disjoint
      (matmulDequantizeInt4Writes "C" 4 16 16 1 2 8 2 (mkIdx1D (M := ((4 + 2 - 1) / 2) * ((16 + 8 - 1) / 8)) 0 (by decide)))
      (matmulDequantizeInt4Writes "C" 4 16 16 1 2 8 2 (mkIdx1D (M := ((4 + 2 - 1) / 2) * ((16 + 8 - 1) / 8)) 1 (by decide))) ∧
    (∀ idx a, matmulDequantizeInt4Writes "C" 4 16 16 1 2 8 2 idx a → a.1 = "C" ∧ a.2 < 64) := by
  intro mPerturbed
  obtain ⟨hS, hBnd⟩ := matmulDequantizeInt4_structural .fp16
    "A" "B" "C" "Sc" "Zr" 4 16 16 16 1 16 1 16 1 16 1 2 1 8 2 8 8 2 Bool.false
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
    (fun _ => by decide) (by decide) (by decide) witnessInitState
  obtain ⟨F, ⟨hL⟩⟩ := hS.launch_exists
  refine ⟨⟨F, ⟨hL⟩, ?_, ?_⟩, ?_, hS.writes_disjoint _ _ (by
    intro heq; have h0 := congrFun heq ⟨0, by decide⟩; simp only [mkIdx1D, Fin.mk.injEq] at h0; omega),
    hBnd⟩
  · apply hS.frame F hL
    intro idx hW; have ⟨_, hlt⟩ := hBnd idx ("C", 64) hW; omega
  · apply hS.frame F hL
    intro idx hW; have ⟨hEq, _⟩ := hBnd idx ("A", 0) hW
    exact (by decide : ("A" : RegionName) ≠ "C") hEq
  · intro F₁ F₂ hL₁ hL₂
    refine hS.read_locality mPerturbed F₁ F₂ hL₁ hL₂
      (mkIdx1D (M := ((4 + 2 - 1) / 2) * ((16 + 8 - 1) / 8)) 0 (by decide)) ?_ "C" 0 ?_
    · intro r o hdom
      dsimp only [mPerturbed]
      split
      · next h =>
        rcases h with ⟨rfl, rfl⟩
        rcases hdom with (⟨_, kstep, mi, ki, hkLt, _, ho⟩ | ⟨hAB, _⟩) | (⟨hAS, _⟩ | ⟨hAZ, _⟩)
        · have hpid0 : (matmulInt4PidMN 4 16 2 8 2 ((mkIdx1D (M := ((4 + 2 - 1) / 2) * ((16 + 8 - 1) / 8)) 0 (by decide)).toPids 0)).1 = 0 := by
            rw [mkIdx1D_toPids0]; decide
          rw [hpid0] at ho
          have := mi.isLt; have := ki.isLt; omega
        · exact absurd hAB (by decide)
        · exact absurd hAS (by decide)
        · exact absurd hAZ (by decide)
      · rfl
    · exact ⟨rfl, ⟨0, by decide⟩, ⟨0, by decide⟩,
        by simp [mkIdx1D_toPids0, matmulInt4PidMN],
        by simp [mkIdx1D_toPids0, matmulInt4PidMN],
        by simp [mkIdx1D_toPids0, matmulInt4PidMN]⟩

/-- Concrete zero-binder witness 5 (`matrix_vector_multip`, `Kernels.source`, 1D grid `⟨[2]⟩`,
    `N = 4`, `M = 4`, `BN = 2`, `BM = 2`): proves ordinary launch existence, exterior preservation at
    `("C", 4)` and `("A", 0)`, cross-program `read_locality` (perturbing row-2 input `("A", 8)`
    preserves program `0`'s output `("C", 0)`), pairwise write-disjointness, and output extent `< 4`. -/
theorem witness_matrixVectorMultip_4x4 :
    let mPerturbed : RegionName → Nat → MemCell :=
      fun r o => if r = "A" ∧ o = 8 then MemCell.of .fp16 (FloatDType.fp16.ofReal 3) else witnessInitState.mem r o
    (∃ F : BlockState,
      Nonempty (Kernel.GridLaunchedOrdinary
        (VeriTile.Bench.Repairs.MatrixVectorMultip.Kernels.source 4 4 2 2).toAlgKernel
        ⟨[2]⟩ witnessInitState F) ∧
      F.mem "C" 4 = witnessInitState.mem "C" 4 ∧
      F.mem "A" 0 = witnessInitState.mem "A" 0) ∧
    (∀ F₁ F₂ : BlockState,
      Kernel.GridLaunchedOrdinary
        (VeriTile.Bench.Repairs.MatrixVectorMultip.Kernels.source 4 4 2 2).toAlgKernel
        ⟨[2]⟩ witnessInitState F₁ →
      Kernel.GridLaunchedOrdinary
        (VeriTile.Bench.Repairs.MatrixVectorMultip.Kernels.source 4 4 2 2).toAlgKernel
        ⟨[2]⟩ { witnessInitState with mem := mPerturbed } F₂ →
      F₂.mem "C" 0 = F₁.mem "C" 0) ∧
    WriteFootprint.disjoint
      (matrixVectorMultipWrites "C" 4 1 2 2 (mkIdx1D (M := 2) 0 (by decide)))
      (matrixVectorMultipWrites "C" 4 1 2 2 (mkIdx1D (M := 2) 1 (by decide))) ∧
    (∀ idx a, matrixVectorMultipWrites "C" 4 1 2 2 idx a → a.1 = "C" ∧ a.2 < 4) := by
  intro mPerturbed
  obtain ⟨hS, hBnd⟩ := matrixVectorMultip_source_structural 4 4 2 2 2
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
    witnessInitState
  obtain ⟨F, ⟨hL⟩⟩ := hS.launch_exists
  refine ⟨⟨F, ⟨hL⟩, ?_, ?_⟩, ?_, hS.writes_disjoint _ _ (by
    intro heq; have h0 := congrFun heq ⟨0, by decide⟩; simp only [mkIdx1D, Fin.mk.injEq] at h0; omega),
    by intro idx a hW; simpa using hBnd idx a hW⟩
  · apply hS.frame F hL
    intro idx hW; have ⟨_, hlt⟩ := hBnd idx ("C", 4) hW; omega
  · apply hS.frame F hL
    intro idx hW; have ⟨hEq, _⟩ := hBnd idx ("A", 0) hW
    exact (by decide : ("A" : RegionName) ≠ "C") hEq
  · intro F₁ F₂ hL₁ hL₂
    refine hS.read_locality mPerturbed F₁ F₂ hL₁ hL₂ (mkIdx1D (M := 2) 0 (by decide)) ?_ "C" 0 ?_
    · intro r o hdom
      dsimp only [mPerturbed]
      split
      · next h =>
        rcases h with ⟨rfl, rfl⟩
        rcases hdom with ⟨_, ni, k, mi, _, hmiLt, ho⟩ | ⟨hAB, _⟩
        · rw [mkIdx1D_toPids0] at ho
          have := ni.isLt; omega
        · exact absurd hAB (by decide)
      · rfl
    · exact ⟨rfl, ⟨0, by decide⟩, by simp [mkIdx1D_toPids0], by simp [mkIdx1D_toPids0]⟩

/-- Concrete zero-binder witness 6 (`rms_rbe_matmul`, `dtype = .fp16`, 2D grid `⟨[2, 4]⟩`,
    `M = 4`, `K = 4`, `BM = 2`, `BK = 2`): proves ordinary launch existence, exterior preservation
    at `("O", 32)` and `("X", 0)`, cross-program `read_locality` (perturbing batch-1 input
    `("X", 16)` preserves program `(0, 0)`'s output `("O", 0)`), pairwise write-disjointness,
    and output extent `< 32`. -/
theorem witness_rmsRbeMatmul_2x4x4 :
    let mPerturbed : RegionName → Nat → MemCell :=
      fun r o => if r = "X" ∧ o = 16 then MemCell.of .fp16 (FloatDType.fp16.ofReal 9) else witnessInitState.mem r o
    (∃ F : BlockState,
      Nonempty (Kernel.GridLaunchedOrdinary
        (VeriTile.Bench.Repairs.RmsRbeMatmul.TypedSource.rbeKernel .fp16
          "X" "O" 4 4 16 4 1 16 4 1 0 10000 2 2).toAlgKernel
        ⟨[2, 4]⟩ witnessInitState F) ∧
      F.mem "O" 32 = witnessInitState.mem "O" 32 ∧
      F.mem "X" 0 = witnessInitState.mem "X" 0) ∧
    (∀ F₁ F₂ : BlockState,
      Kernel.GridLaunchedOrdinary
        (VeriTile.Bench.Repairs.RmsRbeMatmul.TypedSource.rbeKernel .fp16
          "X" "O" 4 4 16 4 1 16 4 1 0 10000 2 2).toAlgKernel
        ⟨[2, 4]⟩ witnessInitState F₁ →
      Kernel.GridLaunchedOrdinary
        (VeriTile.Bench.Repairs.RmsRbeMatmul.TypedSource.rbeKernel .fp16
          "X" "O" 4 4 16 4 1 16 4 1 0 10000 2 2).toAlgKernel
        ⟨[2, 4]⟩ { witnessInitState with mem := mPerturbed } F₂ →
      F₂.mem "O" 0 = F₁.mem "O" 0) ∧
    WriteFootprint.disjoint
      (rmsRbeMatmulWrites "O" 4 4 16 4 1 2 2 2 4 (mkIdx2D (S := 2) (H := 4) 0 0 (by decide) (by decide)))
      (rmsRbeMatmulWrites "O" 4 4 16 4 1 2 2 2 4 (mkIdx2D (S := 2) (H := 4) 1 0 (by decide) (by decide))) ∧
    WriteFootprint.disjoint
      (rmsRbeMatmulWrites "O" 4 4 16 4 1 2 2 2 4 (mkIdx2D (S := 2) (H := 4) 0 0 (by decide) (by decide)))
      (rmsRbeMatmulWrites "O" 4 4 16 4 1 2 2 2 4 (mkIdx2D (S := 2) (H := 4) 0 1 (by decide) (by decide))) ∧
    (∀ idx a, rmsRbeMatmulWrites "O" 4 4 16 4 1 2 2 2 4 idx a → a.1 = "O" ∧ a.2 < 32) := by
  intro mPerturbed
  obtain ⟨hS, hBnd⟩ := rmsRbeMatmul_structural .fp16 "X" "O" 4 4 16 4 1 16 4 1 0 10000 2 2 2 4
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
    witnessInitState
  obtain ⟨F, ⟨hL⟩⟩ := hS.launch_exists
  refine ⟨⟨F, ⟨hL⟩, ?_, ?_⟩, ?_, hS.writes_disjoint _ _ (by
    intro heq; have h0 := congrFun heq ⟨0, by decide⟩; simp only [mkIdx2D, ↓reduceDIte, Fin.mk.injEq] at h0; omega),
    hS.writes_disjoint _ _ (by
    intro heq; have h1 := congrFun heq ⟨1, by decide⟩
    simp only [mkIdx2D, Nat.one_ne_zero, ↓reduceDIte, Fin.mk.injEq] at h1; omega),
    hBnd⟩
  · apply hS.frame F hL
    intro idx hW; have ⟨_, hlt⟩ := hBnd idx ("O", 32) hW; omega
  · apply hS.frame F hL
    intro idx hW; have ⟨hEq, _⟩ := hBnd idx ("X", 0) hW
    exact (by decide : ("X" : RegionName) ≠ "O") hEq
  · intro F₁ F₂ hL₁ hL₂
    refine hS.read_locality mPerturbed F₁ F₂ hL₁ hL₂
      (mkIdx2D (S := 2) (H := 4) 0 0 (by decide) (by decide)) ?_ "O" 0 ?_
    · intro r o hdom
      dsimp only [mPerturbed]
      split
      · next h =>
        rcases h with ⟨rfl, rfl⟩
        rcases hdom with ⟨_, mi, ni, hmLt, ⟨hkLt, ho⟩ | ⟨hkLt, ho⟩⟩
        · simp only [mkIdx2D_toPids0, mkIdx2D_toPids1, rbeNumN] at hmLt hkLt ho; omega
        · simp only [mkIdx2D_toPids0, mkIdx2D_toPids1, rbeNumN] at hmLt hkLt ho; omega
      · rfl
    · exact ⟨rfl, ⟨0, by decide⟩, ⟨0, by decide⟩,
        by simp [mkIdx2D_toPids1, rbeNumN],
        Or.inl ⟨by simp [mkIdx2D_toPids1, rbeNumN], by simp [mkIdx2D_toPids0, mkIdx2D_toPids1, rbeNumN]⟩⟩

/-- Concrete zero-binder witness 7 (`lora_expand_gemv`, `ifmt = wfmt = ofmt = .half`, `ix = .i64`,
    `EVEN_K = true`, `ADD_INPUTS = true`, `CAST_TYPE = false`, 2D grid `⟨[2, 2]⟩`, `N = 4`, `K = 2`,
    `BN = 2`, `BK = 2`, `SN = 2`, `B = 2`; batch `0` active with `lora_index = 0`, batch `1` inactive
    with `lora_index = -1`): proves ordinary launch existence, exterior preservation at inactive
    batch-1 cell `("Y", 4)` and out-of-bounds `("Y", 8)`, cross-program `read_locality` (perturbing
    split-1 weight `("L", 4)` preserves split-0 output `("Y", 0)`), pairwise write-disjointness,
    and output extent `< 8`. -/
theorem witness_loraExpandGemv_2x2 :
    let initMem : RegionName → Nat → MemCell := fun r o =>
      if r = "Idx" ∧ o = 0 then MemCell.of .int 0
      else if r = "Idx" ∧ o = 1 then MemCell.of .int (-1)
      else witnessInitState.mem r o
    let s0 : BlockState := { witnessInitState with mem := initMem }
    let mPerturbed : RegionName → Nat → MemCell :=
      fun r o => if r = "L" ∧ o = 4 then MemCell.of .fp16 (FloatDType.fp16.ofReal 11) else s0.mem r o
    (∃ F : BlockState,
      Nonempty (Kernel.GridLaunchedOrdinary
        (VeriTile.Bench.Repairs.LoraExpandGemv.Pasted.originalKernel .half .half .half .i64
          "X" "L" "Y" "Idx" 4 2 2 1 8 2 1 4 1 2 2 2 Bool.true Bool.true Bool.false).toAlgKernel
        ⟨[2, 2]⟩ s0 F) ∧
      F.mem "Y" 4 = s0.mem "Y" 4 ∧
      F.mem "Y" 8 = s0.mem "Y" 8) ∧
    (∀ F₁ F₂ : BlockState,
      Kernel.GridLaunchedOrdinary
        (VeriTile.Bench.Repairs.LoraExpandGemv.Pasted.originalKernel .half .half .half .i64
          "X" "L" "Y" "Idx" 4 2 2 1 8 2 1 4 1 2 2 2 Bool.true Bool.true Bool.false).toAlgKernel
        ⟨[2, 2]⟩ s0 F₁ →
      Kernel.GridLaunchedOrdinary
        (VeriTile.Bench.Repairs.LoraExpandGemv.Pasted.originalKernel .half .half .half .i64
          "X" "L" "Y" "Idx" 4 2 2 1 8 2 1 4 1 2 2 2 Bool.true Bool.true Bool.false).toAlgKernel
        ⟨[2, 2]⟩ { s0 with mem := mPerturbed } F₂ →
      F₂.mem "Y" 0 = F₁.mem "Y" 0) ∧
    WriteFootprint.disjoint
      (loraExpandGemvWrites "Y" "Idx" 4 4 1 2 2 s0 (mkIdx2D (S := 2) (H := 2) 0 0 (by decide) (by decide)))
      (loraExpandGemvWrites "Y" "Idx" 4 4 1 2 2 s0 (mkIdx2D (S := 2) (H := 2) 1 0 (by decide) (by decide))) ∧
    (∀ idx a, loraExpandGemvWrites "Y" "Idx" 4 4 1 2 2 s0 idx a → a.1 = "Y" ∧ a.2 < 8) := by
  intro initMem s0 mPerturbed
  have hIdx0 : s0.readMemValue .int "Idx" 0 = 0 := by
    simp [s0, initMem, BlockState.readMemValue, BlockState.readMemTyped, BlockState.readMemAs,
      MemCell.of, MemCell.readAs]
  have hIdx1 : s0.readMemValue .int "Idx" 1 = -1 := by
    simp [s0, initMem, BlockState.readMemValue, BlockState.readMemTyped, BlockState.readMemAs,
      MemCell.of, MemCell.readAs]
  obtain ⟨hS, hBnd⟩ := loraExpandGemv_structural .half .half .half .i64
    "X" "L" "Y" "Idx" 4 2 2 1 8 2 1 4 1 2 2 2 2 Bool.true Bool.true Bool.false
    (by decide) (by decide) rfl (by decide) s0
    (by
      intro b hb
      have hb01 : b = 0 ∨ b = 1 := by omega
      rcases hb01 with rfl | rfl
      · exact Or.inr (by rw [hIdx0])
      · exact Or.inl hIdx1)
  obtain ⟨F, ⟨hL⟩⟩ := hS.launch_exists
  refine ⟨⟨F, ⟨hL⟩, ?_, ?_⟩, ?_, hS.writes_disjoint _ _ (by
    intro heq; have h0 := congrFun heq ⟨0, by decide⟩; simp only [mkIdx2D, ↓reduceDIte, Fin.mk.injEq] at h0; omega),
    hBnd⟩
  · apply hS.frame F hL
    intro idx ⟨hAct, _, nOff, hnLt, ho⟩
    have h0 := gridIndex2D_pid0_lt idx
    have h1 := gridIndex2D_pid1_lt idx
    have hb01 : idx.toPids 1 = 0 ∨ idx.toPids 1 = 1 := by omega
    rcases hb01 with hb0 | hb1
    · rw [hb0] at ho; omega
    · rw [hb1, hIdx1] at hAct; exact hAct rfl
  · apply hS.frame F hL
    intro idx hW; have ⟨_, hlt⟩ := hBnd idx ("Y", 8) hW; omega
  · intro F₁ F₂ hL₁ hL₂
    refine hS.read_locality mPerturbed F₁ F₂ hL₁ hL₂
      (mkIdx2D (S := 2) (H := 2) 0 0 (by decide) (by decide)) ?_ "Y" 0 ?_
    · intro r o hdom
      dsimp only [mPerturbed]
      split
      · next h =>
        rcases h with ⟨rfl, rfl⟩
        rcases hdom with (hIdx | ⟨_, hLX, _⟩) | (⟨_, _, nOff, ki, hnLt, _, ho⟩ | ⟨_, _, hLY, _⟩)
        · exact absurd (congrArg Prod.fst hIdx) (by decide)
        · exact absurd hLX (by decide)
        · simp only [mkIdx2D_toPids0, mkIdx2D_toPids1, hIdx0] at ho
          have := ki.isLt; omega
        · exact absurd hLY (by decide)
      · rfl
    · exact ⟨by simp [mkIdx2D_toPids1, hIdx0], rfl, 0, by decide, by simp [mkIdx2D_toPids0, mkIdx2D_toPids1]⟩

/-- Concrete zero-binder witness 8 (`sgmv_expand_slice`, `inDtype = .fp16`, `wfmt = .half`,
    `ofmt = .half`, `sw = lw = aw = .w32`, `EVEN_K = true`, `ADD_INPUTS = true`, 1D grid `⟨[4]⟩`,
    `N = 4`, `K = 2`, `so = 2`, `cm = 6`, `cn = 1`, `BM = BN = BK = 2`, `outRows = 6`,
    `cur_seq_start = 1`, `M = 4`, `lora_index = 0`): proves ordinary launch existence, exterior
    preservation at pre-segment `("Y", 0)`, pre-slice `("Y", 6)`, and out-of-bounds `("Y", 36)`,
    cross-program `read_locality` (perturbing row-3 input `("X", 6)` preserves program `0`'s
    output `("Y", 8)`), pairwise write-disjointness, and output extent `< 36`. -/
theorem witness_sgmvExpandSlice_4x4 :
    let initMem : RegionName → Nat → MemCell := fun r o =>
      if r = "St" ∧ o = 0 then MemCell.of .int 1
      else if r = "Ln" ∧ o = 0 then MemCell.of .int 4
      else if r = "Ad" ∧ o = 0 then MemCell.of .int 0
      else witnessInitState.mem r o
    let s0 : BlockState := { witnessInitState with mem := initMem }
    let mPerturbed : RegionName → Nat → MemCell :=
      fun r o => if r = "X" ∧ o = 6 then MemCell.of .fp16 (FloatDType.fp16.ofReal 13) else s0.mem r o
    (∃ F : BlockState,
      Nonempty (Kernel.GridLaunchedOrdinary
        (VeriTile.Bench.Repairs.SgmvExpandSlice.Pasted.originalKernel .fp16 .half .half .w32 .w32 .w32
          "X" "L" "Y" "St" "Ln" "Ad" 4 2 2 1 8 2 1 6 1 2 0 2 2 2 Bool.true Bool.true).toAlgKernel
        ⟨[4]⟩ s0 F) ∧
      F.mem "Y" 0 = s0.mem "Y" 0 ∧
      F.mem "Y" 6 = s0.mem "Y" 6 ∧
      F.mem "Y" 36 = s0.mem "Y" 36) ∧
    (∀ F₁ F₂ : BlockState,
      Kernel.GridLaunchedOrdinary
        (VeriTile.Bench.Repairs.SgmvExpandSlice.Pasted.originalKernel .fp16 .half .half .w32 .w32 .w32
          "X" "L" "Y" "St" "Ln" "Ad" 4 2 2 1 8 2 1 6 1 2 0 2 2 2 Bool.true Bool.true).toAlgKernel
        ⟨[4]⟩ s0 F₁ →
      Kernel.GridLaunchedOrdinary
        (VeriTile.Bench.Repairs.SgmvExpandSlice.Pasted.originalKernel .fp16 .half .half .w32 .w32 .w32
          "X" "L" "Y" "St" "Ln" "Ad" 4 2 2 1 8 2 1 6 1 2 0 2 2 2 Bool.true Bool.true).toAlgKernel
        ⟨[4]⟩ { s0 with mem := mPerturbed } F₂ →
      F₂.mem "Y" 8 = F₁.mem "Y" 8) ∧
    WriteFootprint.disjoint
      (sgmvExpandSliceWrites "Y" "St" "Ln" "Ad" 4 6 1 2 0 2 2 4 s0 (mkIdx1D (M := 4) 0 (by decide)))
      (sgmvExpandSliceWrites "Y" "St" "Ln" "Ad" 4 6 1 2 0 2 2 4 s0 (mkIdx1D (M := 4) 1 (by decide))) ∧
    WriteFootprint.disjoint
      (sgmvExpandSliceWrites "Y" "St" "Ln" "Ad" 4 6 1 2 0 2 2 4 s0 (mkIdx1D (M := 4) 0 (by decide)))
      (sgmvExpandSliceWrites "Y" "St" "Ln" "Ad" 4 6 1 2 0 2 2 4 s0 (mkIdx1D (M := 4) 2 (by decide))) ∧
    (∀ idx a, sgmvExpandSliceWrites "Y" "St" "Ln" "Ad" 4 6 1 2 0 2 2 4 s0 idx a → a.1 = "Y" ∧ a.2 < 36) := by
  intro initMem s0 mPerturbed
  have hSt : s0.readMemValue .int "St" 0 = 1 := by
    simp [s0, initMem, BlockState.readMemValue, BlockState.readMemTyped, BlockState.readMemAs,
      MemCell.of, MemCell.readAs]
  have hLn : s0.readMemValue .int "Ln" 0 = 4 := by
    simp [s0, initMem, BlockState.readMemValue, BlockState.readMemTyped, BlockState.readMemAs,
      MemCell.of, MemCell.readAs]
  have hAd : s0.readMemValue .int "Ad" 0 = 0 := by
    simp [s0, initMem, BlockState.readMemValue, BlockState.readMemTyped, BlockState.readMemAs,
      MemCell.of, MemCell.readAs]
  obtain ⟨hS, hBnd⟩ := sgmvExpandSlice_structural .fp16 .half .half .w32 .w32 .w32
    "X" "L" "Y" "St" "Ln" "Ad" 4 2 2 1 8 2 1 6 1 2 0 2 2 2 4 6 Bool.true Bool.true
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) s0
    (fun _ _ => ⟨by rw [hSt]; decide, by rw [hAd], by rw [hSt, hLn]; decide⟩)
  obtain ⟨F, ⟨hL⟩⟩ := hS.launch_exists
  refine ⟨⟨F, ⟨hL⟩, ?_, ?_, ?_⟩, ?_, hS.writes_disjoint _ _ (by
    intro heq; have h0 := congrFun heq ⟨0, by decide⟩; simp only [mkIdx1D, Fin.mk.injEq] at h0; omega),
    hS.writes_disjoint _ _ (by
    intro heq; have h0 := congrFun heq ⟨0, by decide⟩; simp only [mkIdx1D, Fin.mk.injEq] at h0; omega),
    hBnd⟩
  · apply hS.frame F hL
    intro idx ⟨_, _, _, _, mi, ni, _, _, ho⟩
    rw [hSt] at ho; omega
  · apply hS.frame F hL
    intro idx ⟨_, _, _, _, mi, ni, _, _, ho⟩
    rw [hSt] at ho; omega
  · apply hS.frame F hL
    intro idx hW; have ⟨_, hlt⟩ := hBnd idx ("Y", 36) hW; omega
  · intro F₁ F₂ hL₁ hL₂
    refine hS.read_locality mPerturbed F₁ F₂ hL₁ hL₂ (mkIdx1D (M := 4) 0 (by decide)) ?_ "Y" 8 ?_
    · intro r o hdom
      dsimp only [mPerturbed]
      split
      · next h =>
        rcases h with ⟨rfl, rfl⟩
        rcases hdom with ((h1 | ⟨_, _, h2⟩) | ⟨_, _, _, h3⟩) | ((⟨_, _, _, _, mi, kStep, ki, _, _, ho⟩ | ⟨_, _, _, hXL, _⟩) | ⟨_, _, _, _, hXY, _⟩)
        · exact absurd (congrArg Prod.fst h1) (by decide)
        · exact absurd (congrArg Prod.fst h2) (by decide)
        · exact absurd (congrArg Prod.fst h3) (by decide)
        · simp only [mkIdx1D_toPids0, hSt, hLn,
            show (1 : Int).toNat = 1 from rfl, show (4 : Int).toNat = 4 from rfl] at ho
          have := mi.isLt; have := ki.isLt
          split_ifs at ho <;> omega
        · exact absurd hXL (by decide)
        · exact absurd hXY (by decide)
      · rfl
    · exact ⟨by rw [hLn]; decide, by simp [mkIdx1D_toPids0, hLn], by rw [hAd]; decide, rfl,
        ⟨0, by decide⟩, ⟨0, by decide⟩,
        by simp [mkIdx1D_toPids0, hLn], by simp [mkIdx1D_toPids0],
        by simp [mkIdx1D_toPids0, hSt]⟩

/-! ## Section 12: Axiom and Trust-Assumption Audits (All 44 Public Theorems) -/

#axiomsClean batchedVecmatMult_toAlgorithm_ok
/--
info: Trust assumptions used by batchedVecmatMult_toAlgorithm_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions batchedVecmatMult_toAlgorithm_ok

#axiomsClean batchedVecmatMult_foot_inBounds
/--
info: Trust assumptions used by batchedVecmatMult_foot_inBounds:
  none
-/
#guard_msgs in
#print_trust_assumptions batchedVecmatMult_foot_inBounds

#axiomsClean batchedVecmatMult_structural
/--
info: Trust assumptions used by batchedVecmatMult_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions batchedVecmatMult_structural

#axiomsClean batchedVecmatMult_source_structural
/--
info: Trust assumptions used by batchedVecmatMult_source_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions batchedVecmatMult_source_structural

#axiomsClean bgmvShrinkKernel_toAlgorithm_ok
/--
info: Trust assumptions used by bgmvShrinkKernel_toAlgorithm_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions bgmvShrinkKernel_toAlgorithm_ok

#axiomsClean bgmvShrinkKernel_ordinary_grid_refusal
/--
info: Trust assumptions used by bgmvShrinkKernel_ordinary_grid_refusal:
  none
-/
#guard_msgs in
#print_trust_assumptions bgmvShrinkKernel_ordinary_grid_refusal

#axiomsClean dequantizeRowwise_toAlgorithm_ok
/--
info: Trust assumptions used by dequantizeRowwise_toAlgorithm_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions dequantizeRowwise_toAlgorithm_ok

#axiomsClean dequantizeRowwise_foot_inBounds
/--
info: Trust assumptions used by dequantizeRowwise_foot_inBounds:
  none
-/
#guard_msgs in
#print_trust_assumptions dequantizeRowwise_foot_inBounds

#axiomsClean dequantizeRowwise_structural
/--
info: Trust assumptions used by dequantizeRowwise_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions dequantizeRowwise_structural

#axiomsClean fp4ToBf16_toAlgorithm_refusal
/--
info: Trust assumptions used by fp4ToBf16_toAlgorithm_refusal:
  none
-/
#guard_msgs in
#print_trust_assumptions fp4ToBf16_toAlgorithm_refusal

#axiomsClean fp4ToBf16_source_toAlgorithm_refusal
/--
info: Trust assumptions used by fp4ToBf16_source_toAlgorithm_refusal:
  none
-/
#guard_msgs in
#print_trust_assumptions fp4ToBf16_source_toAlgorithm_refusal

#axiomsClean ivDependentMatmul_toAlgorithm_ok
/--
info: Trust assumptions used by ivDependentMatmul_toAlgorithm_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions ivDependentMatmul_toAlgorithm_ok

#axiomsClean ivDependentMatmul_foot_inBounds
/--
info: Trust assumptions used by ivDependentMatmul_foot_inBounds:
  none
-/
#guard_msgs in
#print_trust_assumptions ivDependentMatmul_foot_inBounds

#axiomsClean ivDependentMatmul_structural
/--
info: Trust assumptions used by ivDependentMatmul_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions ivDependentMatmul_structural

#axiomsClean ivDependentMatmul_quotation_structural
/--
info: Trust assumptions used by ivDependentMatmul_quotation_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions ivDependentMatmul_quotation_structural

#axiomsClean matmulDequantizeInt4_toAlgorithm_ok
/--
info: Trust assumptions used by matmulDequantizeInt4_toAlgorithm_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions matmulDequantizeInt4_toAlgorithm_ok

#axiomsClean matmulDequantizeInt4_foot_inBounds
/--
info: Trust assumptions used by matmulDequantizeInt4_foot_inBounds:
  none
-/
#guard_msgs in
#print_trust_assumptions matmulDequantizeInt4_foot_inBounds

#axiomsClean matmulDequantizeInt4_structural
/--
info: Trust assumptions used by matmulDequantizeInt4_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions matmulDequantizeInt4_structural

#axiomsClean matrixVectorMultip_toAlgorithm_ok
/--
info: Trust assumptions used by matrixVectorMultip_toAlgorithm_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions matrixVectorMultip_toAlgorithm_ok

#axiomsClean matrixVectorMultip_fromParameters_toAlgorithm_ok
/--
info: Trust assumptions used by matrixVectorMultip_fromParameters_toAlgorithm_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions matrixVectorMultip_fromParameters_toAlgorithm_ok

#axiomsClean matrixVectorMultip_foot_inBounds
/--
info: Trust assumptions used by matrixVectorMultip_foot_inBounds:
  none
-/
#guard_msgs in
#print_trust_assumptions matrixVectorMultip_foot_inBounds

#axiomsClean matrixVectorMultip_structural
/--
info: Trust assumptions used by matrixVectorMultip_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions matrixVectorMultip_structural

#axiomsClean matrixVectorMultip_fromParameters_structural
/--
info: Trust assumptions used by matrixVectorMultip_fromParameters_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions matrixVectorMultip_fromParameters_structural

#axiomsClean matrixVectorMultip_source_structural
/--
info: Trust assumptions used by matrixVectorMultip_source_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions matrixVectorMultip_source_structural

#axiomsClean rmsRbeMatmul_toAlgorithm_ok
/--
info: Trust assumptions used by rmsRbeMatmul_toAlgorithm_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions rmsRbeMatmul_toAlgorithm_ok

#axiomsClean rmsRbeMatmul_foot_inBounds
/--
info: Trust assumptions used by rmsRbeMatmul_foot_inBounds:
  none
-/
#guard_msgs in
#print_trust_assumptions rmsRbeMatmul_foot_inBounds

#axiomsClean rmsRbeMatmul_structural
/--
info: Trust assumptions used by rmsRbeMatmul_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions rmsRbeMatmul_structural

#axiomsClean loraExpandGemv_toAlgorithm_ok
/--
info: Trust assumptions used by loraExpandGemv_toAlgorithm_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions loraExpandGemv_toAlgorithm_ok

#axiomsClean loraExpandGemv_foot_inBounds
/--
info: Trust assumptions used by loraExpandGemv_foot_inBounds:
  none
-/
#guard_msgs in
#print_trust_assumptions loraExpandGemv_foot_inBounds

#axiomsClean loraExpandGemv_structural
/--
info: Trust assumptions used by loraExpandGemv_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions loraExpandGemv_structural

#axiomsClean loraExpandGemv_branches_source_structural
/--
info: Trust assumptions used by loraExpandGemv_branches_source_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions loraExpandGemv_branches_source_structural

#axiomsClean loraExpandGemv_fullSource_structural
/--
info: Trust assumptions used by loraExpandGemv_fullSource_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions loraExpandGemv_fullSource_structural

#axiomsClean sgmvExpandSlice_toAlgorithm_ok
/--
info: Trust assumptions used by sgmvExpandSlice_toAlgorithm_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions sgmvExpandSlice_toAlgorithm_ok

#axiomsClean sgmvExpandSlice_foot_inBounds
/--
info: Trust assumptions used by sgmvExpandSlice_foot_inBounds:
  none
-/
#guard_msgs in
#print_trust_assumptions sgmvExpandSlice_foot_inBounds

#axiomsClean sgmvExpandSlice_structural
/--
info: Trust assumptions used by sgmvExpandSlice_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions sgmvExpandSlice_structural

#axiomsClean sgmvExpandSlice_kernel_structural
/--
info: Trust assumptions used by sgmvExpandSlice_kernel_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions sgmvExpandSlice_kernel_structural

#axiomsClean witness_batchedVecmatMult_4x4x4
/--
info: Trust assumptions used by witness_batchedVecmatMult_4x4x4:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_batchedVecmatMult_4x4x4

#axiomsClean witness_dequantizeRowwise_2x4
/--
info: Trust assumptions used by witness_dequantizeRowwise_2x4:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_dequantizeRowwise_2x4

#axiomsClean witness_ivDependentMatmul_4x4x4
/--
info: Trust assumptions used by witness_ivDependentMatmul_4x4x4:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_ivDependentMatmul_4x4x4

#axiomsClean witness_matmulDequantizeInt4_4x16x16
/--
info: Trust assumptions used by witness_matmulDequantizeInt4_4x16x16:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_matmulDequantizeInt4_4x16x16

#axiomsClean witness_matrixVectorMultip_4x4
/--
info: Trust assumptions used by witness_matrixVectorMultip_4x4:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_matrixVectorMultip_4x4

#axiomsClean witness_rmsRbeMatmul_2x4x4
/--
info: Trust assumptions used by witness_rmsRbeMatmul_2x4x4:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_rmsRbeMatmul_2x4x4

#axiomsClean witness_loraExpandGemv_2x2
/--
info: Trust assumptions used by witness_loraExpandGemv_2x2:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_loraExpandGemv_2x2

#axiomsClean witness_sgmvExpandSlice_4x4
/--
info: Trust assumptions used by witness_sgmvExpandSlice_4x4:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_sgmvExpandSlice_4x4

end
end VeriTile.Bench.Equiv.Examples.StructuralGemvQuant1
