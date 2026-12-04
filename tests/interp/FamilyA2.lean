import bench.tritonbench_g.triton_softmax.Kernels
import bench.tritonbench_g.softmax_triton3.Kernels
import bench.tritonbench_g.log_softmax.Kernels
import bench.tritonbench_g.logsumexp_fwd.Kernels
import bench.tritonbench_g.mean_reduction.Kernels
import bench.tritonbench_g.ksoftmax_triton.Kernels
import bench.tritonbench_g.token_softmax_llama.Kernels
import bench.tritonbench_g.token_softmax_bloom.Kernels
import bench.tritonbench_g.l2_norm_triton1.Kernels
import bench.tritonbench_g.l2_norm_triton2.Kernels
import bench.tritonbench_g.l2_norm_bwd.Kernels
import bench.tritonbench_g.rms_norm_triton.Kernels
import bench.tritonbench_g.rmsnorm_fused.Kernels
import bench.tritonbench_g.rmsnorm_fused_llama.Kernels
import bench.tritonbench_g.rmsnorm_implementation.Kernels
import bench.tritonbench_g.fast_rms_layernorm.Kernels
import bench.tritonbench_g.fast_layernorm.Kernels
import bench.tritonbench_g.layer_norm_triton.Kernels
import bench.tritonbench_g.layer_norm_liger.Kernels
import bench.tritonbench_g.layer_norm_ops.Kernels
import bench.tritonbench_g.layer_norm_fwd.Kernels
import bench.tritonbench_g.layernorm_fwd_triton.Kernels
import bench.tritonbench_g.fused_layernorm_triton.Kernels
import bench.tritonbench_g.layer_norm_welfold.Kernels
import bench.tritonbench_g.cross_entropy1.Kernels
import bench.tritonbench_g.cross_entropy2.Kernels
import bench.tritonbench_g.cross_entropy_ops.Kernels
import bench.tritonbench_g.fast_ce_loss.Kernels
import bench.tritonbench_g.kldiv_compute.Kernels
import bench.tritonbench_g.kldiv_ops.Kernels
import bench.tritonbench_g.kldiv_triton.Kernels
import bench.tritonbench_g.max_reduction.Kernels
import bench.tritonbench_g.softmax_flaggems.Kernels
import bench.tritonbench_g.softmax_optimize.Kernels
import VeriTile.Interp.Reflect
import VeriTile.Interp.Run.FileProgram
import bench.tritonbench_g.matrix_reduction.Kernels
import bench.tritonbench_g.softmax_triton1.Kernels
import bench.tritonbench_g.softmax_triton2.Kernels

namespace VeriTile.Interp.Run.FamilyA2

open VeriTile.Triton
open VeriTile.Bench.TritonBenchG.MatrixReduction

def matrixReduction (rowStride rows columns : Nat) : ComputeKernel :=
  TypedSource.originalForKernel .fp32 "x_ptr" "y_ptr" rowStride 1 1 rows columns

reflect_kernel matrixReduction

private def matrixReductionEntry : FileEntry where
  inputs := ["x_ptr"]
  outputs := ["y_ptr"]
  carrier := "binary64"
  run cfg dims ts := do
    cfg.check ["BLOCK_M", "BLOCK_N"] ["stride_xm", "stride_xn", "stride_y"]
    let rows ← naturalSetting cfg.constants "BLOCK_M"
    let columns ← naturalSetting cfg.constants "BLOCK_N"
    let rowStride ← naturalSetting cfg.scalars "stride_xm"
    let colStride ← naturalSetting cfg.scalars "stride_xn"
    let outStride ← naturalSetting cfg.scalars "stride_y"
    unless dims == [1] && rows > 0 && columns > 0 &&
      rowStride ≥ columns && colStride == 1 && outStride == 1 do
      throw "matrix_reduction expects one program, positive extents and unit inner and output strides"
    let [input] := ts | throw "matrix_reduction expects one input matrix"
    checkInput input .fp32 [rows, rowStride]
    runBinary64Files dims (matrixReduction.mirror rowStride rows columns)
      [("x_ptr", input)] [⟨"y_ptr", .fp32, [rows], none⟩]

def softmaxTriton1 (columns block : Nat) : ComputeKernel :=
  VeriTile.Bench.Repairs.SoftmaxTriton1.softmax_kernel
    "output_ptr" "input_ptr" 0 0 columns 1 columns 1 columns block

reflect_kernel softmaxTriton1

def softmaxTriton2 (columns block : Nat) : ComputeKernel :=
  VeriTile.Bench.Repairs.SoftmaxTriton2.softmax_kernel
    "output_ptr" "input_ptr" 0 0 columns 1 columns 1 columns block

reflect_kernel softmaxTriton2

private def softmaxEntry (kernel : Nat → Nat → QKernel) : FileEntry where
  inputs := ["input_ptr"]
  outputs := ["output_ptr"]
  carrier := "binary64"
  run cfg dims ts := do
    cfg.check ["BLOCK_SIZE"]
      ["input_row_stride", "input_col_stride", "output_row_stride", "output_col_stride", "n_cols"]
    let [rows] := dims | throw "row softmax expects a one-dimensional grid"
    let columns ← naturalSetting cfg.scalars "n_cols"
    let block ← naturalSetting cfg.constants "BLOCK_SIZE"
    let inputRow ← naturalSetting cfg.scalars "input_row_stride"
    let inputColumn ← naturalSetting cfg.scalars "input_col_stride"
    let outputRow ← naturalSetting cfg.scalars "output_row_stride"
    let outputColumn ← naturalSetting cfg.scalars "output_col_stride"
    unless rows > 0 && columns > 0 && columns ≤ block &&
        inputRow == columns && outputRow == columns && inputColumn == 1 && outputColumn == 1 do
      throw "row softmax expects contiguous nonempty rows contained in one block"
    let [input] := ts | throw "row softmax expects one input matrix"
    checkInput input .fp32 [rows, columns]
    runBinary64Files dims (kernel columns block)
      [("input_ptr", input)] [⟨"output_ptr", .fp32, [rows, columns], none⟩]

/-- Bind the call's runtime scalar registers before the reflected source body. -/
private def bindScalars : QKernel → List (RegName × Int) → List (RegName × ℚ) → QKernel
  | .mk inputs outputs body, integers, fp32 =>
    let intArgs := integers.map fun (name, value) => QStmt.assign .int [] name (.alg (.constInt value))
    let floatArgs := fp32.map fun (name, value) =>
      QStmt.assign .real [] name (.compute (.alg .fp32 (.const value)))
    .mk inputs outputs (intArgs ++ floatArgs ++ body)

/-- Register one concrete launch of a pinned benchmark. Shape and parameter
checks keep a manifest from silently replaying a different specialization. -/
private def fixedEntry (k : QKernel) (dims : List Nat) (settings : Settings)
    (inputs outputs : List Port) : FileEntry :=
  let rounded := Binary64.sourceRoundedAdmits k
  { inputs := inputs.map (·.name)
    outputs := outputs.map (·.name)
    carrier := if rounded then "source-rounded" else "binary64"
    sourceRoundedProbe := if rounded then some k else none
    run := fun actual grid ts => do
      actual.check (settings.constants.map Prod.fst) (settings.scalars.map Prod.fst)
      unless grid == dims &&
          settings.constants.all (fun (key, value) => actual.constants.lookup key == some value) &&
          settings.scalars.all (fun (key, value) => actual.scalars.lookup key == some value) do
        throw "grid or launch parameters do not match the registered specialization"
      unless ts.length == inputs.length do throw "unexpected input count"
      for (port, t) in inputs.zip ts do checkInput t port.dtype port.shape
      let tensors := inputs.map (·.name) |>.zip ts
      if rounded then runSourceRoundedFiles dims k tensors outputs
      else runBinary64Files dims k tensors outputs }

def tritonSoftmax (columns block : Nat) : ComputeKernel :=
  VeriTile.Bench.Repairs.TritonSoftmax.softmax_kernel
    "output_ptr" "input_ptr" 0 0 columns 1 columns 1 columns block

reflect_kernel tritonSoftmax

def maskedSoftmax : ComputeKernel :=
  VeriTile.Bench.Repairs.SoftmaxTriton3.softmax_kernel
    "output_ptr" "input_ptr" "mask_ptr" 3 3 4 Bool.true

reflect_kernel maskedSoftmax

def logSoftmax : ComputeKernel :=
  VeriTile.Bench.Repairs.LogSoftmax.Source.forwardKernel "output_ptr" "input_ptr" 3 3 2 2 4

reflect_kernel logSoftmax

def logsumexp : ComputeKernel :=
  VeriTile.Bench.Repairs.LogsumexpFwd.rowBlockKernel "x" "z" 3 4 Bool.false

reflect_kernel logsumexp

def meanReduction : ComputeKernel :=
  VeriTile.Bench.Repairs.MeanReduction.sourceKernel "X" "Mean" 3 5 2 4

reflect_kernel meanReduction

def ksoftmax : ComputeKernel :=
  VeriTile.Bench.Repairs.Ksoftmax.forwardKernel "Y" "X" "M" 6 3 6 3 3 3 4
    Bool.false (some "qk") Bool.false Bool.false

reflect_kernel ksoftmax

def tokenSoftmax : ComputeKernel :=
  VeriTile.Bench.Repairs.TokenSoftmaxLlama.Strided.sourceKernel .fp32
    "Logics" "B_Start_Loc" "B_Seqlen" "Prob_Out" 1 1 5 1 5 1 4

reflect_kernel tokenSoftmax

private def maskedSoftmaxEntry := fixedEntry maskedSoftmax.mirror [2]
  { constants := [("BLOCK_SIZE", 4)], scalars := [("row_stride", 3), ("n_cols", 3)] }
  [⟨"input_ptr", .fp32, [2, 3], none⟩, ⟨"mask_ptr", .fp32, [2, 3], none⟩]
  [⟨"output_ptr", .fp32, [2, 3], none⟩]

private def logSoftmaxEntry := fixedEntry logSoftmax.mirror [2, 2]
  { constants := [("BLOCK_M", 2), ("BLOCK_N", 4)], scalars := [("M", 3), ("N", 3), ("K", 2)] }
  [⟨"input_ptr", .fp32, [3, 3, 2], none⟩] [⟨"output_ptr", .fp32, [3, 3, 2], none⟩]

private def logsumexpEntry := fixedEntry logsumexp.mirror [2, 1]
  { constants := [("D", 3), ("B", 4), ("HAS_SCALE", 0)], scalars := [("scale", 0)] }
  [⟨"x", .fp32, [2, 3], none⟩] [⟨"z", .fp32, [2, 1], none⟩]

private def meanReductionEntry := fixedEntry meanReduction.mirror [2]
  { constants := [("BLOCK_M", 2), ("BLOCK_N", 4)], scalars := [("M", 3), ("N", 5)] }
  [⟨"X", .fp32, [3, 5], none⟩] [⟨"Mean", .fp32, [3], none⟩]

private def ksoftmaxEntry := fixedEntry ksoftmax.mirror [2, 2]
  { constants := [("LOG", 0), ("MASK_TYPE", 1), ("CAUSAL", 0), ("DEPTH", 4), ("IS_FP16", 0)]
    scalars := [("stride_ym", 6), ("stride_yn", 3), ("stride_xm", 6), ("stride_xn", 3),
      ("stride_m", 3), ("K", 3)] }
  [⟨"X", .fp32, [2, 2, 3], none⟩, ⟨"M", .fp32, [2, 3], none⟩]
  [⟨"Y", .fp32, [2, 2, 3], none⟩]

private def tokenSoftmaxEntry := fixedEntry tokenSoftmax.mirror [2, 2]
  { constants := [("BLOCK_SIZE", 4)]
    scalars := [("stride_start", 1), ("stride_length", 1), ("stride_logic_h", 5),
      ("stride_logic_bs", 1), ("stride_prob_h", 5), ("stride_prob_bs", 1)] }
  [⟨"Logics", .fp32, [2, 5], none⟩, ⟨"B_Start_Loc", .int32, [2], none⟩,
    ⟨"B_Seqlen", .int32, [2], none⟩] [⟨"Prob_Out", .fp32, [2, 5], none⟩]

noncomputable def l2Forward : ComputeKernel :=
  VeriTile.Bench.Repairs.L2NormTriton1.templateKernel "X" "Y" 3 4

reflect_kernel l2Forward

private def l2ForwardEntry := fixedEntry (bindScalars l2Forward.mirror [] [("eps", 1)]) [2]
  { constants := [("BLOCK_N", 4)]
    scalars := [("N", 3), ("eps", 1)] }
  [⟨"X", .fp32, [2, 3], none⟩]
  [⟨"Y", .fp32, [2, 3], none⟩]

noncomputable def l2Backward : ComputeKernel :=
  VeriTile.Bench.Repairs.L2NormBwd.sourceKernel "X" "DY" "DX" ⟨3, 1, 3, 1, 3, 1⟩ 3 4

reflect_kernel l2Backward

private def l2BackwardEntry := fixedEntry (bindScalars l2Backward.mirror [] [("eps", 1)]) [2]
  { constants := [("BLOCK_N", 4)]
    scalars := [("stride_x_row", 3), ("stride_x_col", 1), ("stride_dy_row", 3), ("stride_dy_col", 1), ("stride_dx_row", 3), ("stride_dx_col", 1), ("N", 3), ("eps", 1)] }
  [⟨"X", .fp32, [2, 3], none⟩, ⟨"DY", .fp32, [2, 3], none⟩]
  [⟨"DX", .fp32, [2, 3], none⟩]

noncomputable def rmsNorm : ComputeKernel :=
  VeriTile.Bench.TritonBenchG.RmsNormTriton.rawKernel "Y" "X" "W" 3 1 3 1 3 4

reflect_kernel rmsNorm

private def rmsNormEntry := fixedEntry (bindScalars rmsNorm.mirror [] [("eps", 1)]) [2]
  { constants := [("BLOCK_SIZE", 4)]
    scalars := [("y_stride_r", 3), ("y_stride_c", 1), ("x_stride_r", 3), ("x_stride_c", 1), ("N", 3), ("eps", 1)] }
  [⟨"X", .fp32, [2, 3], none⟩, ⟨"W", .fp32, [3], none⟩]
  [⟨"Y", .fp32, [2, 3], none⟩]

noncomputable def rmsFused : ComputeKernel :=
  VeriTile.Bench.Repairs.RmsnormFused.sourceKernel "X" "Y" "W" 5 4

reflect_kernel rmsFused

private def rmsFusedEntry := fixedEntry (bindScalars rmsFused.mirror [] [("eps", 1)]) [2]
  { constants := [("BLOCK_SIZE", 4)]
    scalars := [("stride", 5), ("N", 5), ("eps", 1)] }
  [⟨"X", .fp32, [2, 5], none⟩, ⟨"W", .fp32, [5], none⟩]
  [⟨"Y", .fp32, [2, 5], none⟩]

noncomputable def rmsFusedLlama : ComputeKernel :=
  VeriTile.Bench.Repairs.RmsnormFusedLlama.runtimeKernel "X" "Y" "W" 5 4

reflect_kernel rmsFusedLlama

private def rmsFusedLlamaEntry := fixedEntry (bindScalars rmsFusedLlama.mirror [] [("eps", 1)]) [2]
  { constants := [("BLOCK_SIZE", 4)]
    scalars := [("stride", 5), ("N", 5), ("eps", 1)] }
  [⟨"X", .fp32, [2, 5], none⟩, ⟨"W", .fp32, [5], none⟩]
  [⟨"Y", .fp32, [2, 5], none⟩]

noncomputable def rmsImplementation : ComputeKernel :=
  VeriTile.Bench.Repairs.RmsnormImplementation.originalForKernel .fp32 .fp32 .fp32
    "x_ptr" "rms_w_ptr" "out_ptr" 10 5 1 1 10 5 1 5 4 1

reflect_kernel rmsImplementation

private def rmsImplementationEntry := fixedEntry rmsImplementation.mirror [2, 2]
  { constants := [("N_SIZE", 5), ("eps", 1), ("BLOCK_N_SIZE", 4)]
    scalars := [("stride_x_batch", 10), ("stride_x_m", 5), ("stride_x_k", 1), ("stride_rms_w", 1), ("stride_out_batch", 10), ("stride_out_m", 5), ("stride_out_k", 1)] }
  [⟨"x_ptr", .fp32, [2, 2, 5], none⟩, ⟨"rms_w_ptr", .fp32, [5], none⟩]
  [⟨"out_ptr", .fp32, [2, 2, 5], none⟩]

noncomputable def fastRms : ComputeKernel :=
  VeriTile.Bench.Repairs.FastRmsLayernorm.Kernels.regularRuntimeKernel "Y" "X" "W" "r" 3 3 1 1 3 4

reflect_kernel fastRms

private def fastRmsEntry := fixedEntry (bindScalars fastRms.mirror [] [("eps", 1)]) [2]
  { constants := [("BLOCK_SIZE", 4)]
    scalars := [("Y_row_stride", 3), ("X_row_stride", 3), ("W_row_stride", 1), ("r_row_stride", 1), ("n_cols", 3), ("eps", 1)] }
  [⟨"X", .fp32, [2, 3], none⟩, ⟨"W", .fp32, [3], none⟩]
  [⟨"Y", .fp32, [2, 3], none⟩, ⟨"r", .fp32, [2], none⟩]

private def pairTree : DSL.WelfordSource.Tree 4 :=
  .node (.node (.leaf 0) (.leaf 1)) (.node (.leaf 2) (.leaf 3))

noncomputable def fastLayerNorm : ComputeKernel :=
  VeriTile.Bench.Repairs.FastLayernorm.forwardBodyPastedKernel "Y" "X" "W" "b" "r" "mu" 8 Bool.true

reflect_kernel fastLayerNorm

private def fastLayerNormEntry := fixedEntry
  (bindScalars fastLayerNorm.mirror [("Y_row_stride", 5), ("X_row_stride", 5), ("n_cols", 5)] [("eps", 1)]) [2]
  { constants := [("BLOCK_SIZE", 8), ("HAS_BIAS", 1)]
    scalars := [("Y_row_stride", 5), ("X_row_stride", 5), ("n_cols", 5), ("eps", 1)] }
  [⟨"X", .fp32, [2, 5], none⟩, ⟨"W", .fp32, [5], none⟩, ⟨"b", .fp32, [5], none⟩]
  [⟨"Y", .fp32, [2, 5], none⟩, ⟨"r", .fp32, [2], none⟩, ⟨"mu", .fp32, [2], none⟩]

noncomputable def tritonLayerNorm : ComputeKernel :=
  VeriTile.Bench.Repairs.LayerNormTriton.forwardKernel "X" "Y" "W" "B" "Mean" "Rstd" 5 5 4 1

reflect_kernel tritonLayerNorm

private def tritonLayerNormEntry := fixedEntry tritonLayerNorm.mirror [2]
  { constants := [("BLOCK_SIZE", 4)]
    scalars := [("stride", 5), ("N", 5), ("eps", 1)] }
  [⟨"X", .fp32, [2, 5], none⟩, ⟨"W", .fp32, [5], none⟩, ⟨"B", .fp32, [5], none⟩]
  [⟨"Y", .fp32, [2, 5], none⟩, ⟨"Mean", .fp32, [2], none⟩, ⟨"Rstd", .fp32, [2], none⟩]

noncomputable def ligerLayerNorm : ComputeKernel :=
  VeriTile.Bench.Repairs.LayerNormLiger.Forward.sourceKernel
    "Y_ptr" 5 "X_ptr" 5 "W_ptr" 1 "B_ptr" 1 "Mean_ptr" 1 "RSTD_ptr" 1 5 1 8

reflect_kernel ligerLayerNorm

private def ligerLayerNormEntry := fixedEntry ligerLayerNorm.mirror [2]
  { constants := [("BLOCK_SIZE", 8)]
    scalars := [("Y_row_stride", 5), ("X_row_stride", 5), ("W_row_stride", 1), ("B_row_stride", 1), ("Mean_row_stride", 1), ("RSTD_row_stride", 1), ("n_cols", 5), ("eps", 1)] }
  [⟨"X_ptr", .fp32, [2, 5], none⟩, ⟨"W_ptr", .fp32, [5], none⟩, ⟨"B_ptr", .fp32, [5], none⟩]
  [⟨"Y_ptr", .fp32, [2, 5], none⟩, ⟨"Mean_ptr", .fp32, [2], none⟩, ⟨"RSTD_ptr", .fp32, [2], none⟩]

noncomputable def layerNormOps : ComputeKernel :=
  VeriTile.Bench.Repairs.LayerNormOps.forwardSourcePastedKernel .fp32
    "X" "Y" "W" "B" "RESIDUAL" "RESIDUAL_OUT" "Mean" "Rstd" 5 5 5 5 5 8 1 Bool.false Bool.true Bool.true Bool.true

reflect_kernel layerNormOps

private def layerNormOpsEntry := fixedEntry layerNormOps.mirror [2]
  { constants := [("IS_RMS_NORM", 0), ("BLOCK_N", 8), ("HAS_RESIDUAL", 1), ("STORE_RESIDUAL_OUT", 1), ("HAS_BIAS", 1)]
    scalars := [("stride_x_row", 5), ("stride_y_row", 5), ("stride_res_row", 5), ("stride_res_out_row", 5), ("N", 5), ("eps", 1)] }
  [⟨"X", .fp32, [2, 5], none⟩, ⟨"W", .fp32, [5], none⟩, ⟨"B", .fp32, [5], none⟩, ⟨"RESIDUAL", .fp32, [2, 5], none⟩]
  [⟨"Y", .fp32, [2, 5], none⟩, ⟨"RESIDUAL_OUT", .fp32, [2, 5], none⟩, ⟨"Mean", .fp32, [2], none⟩, ⟨"Rstd", .fp32, [2], none⟩]

noncomputable def layerNormFwd : ComputeKernel :=
  VeriTile.Bench.Repairs.LayerNormFwdSelectedSource.originalKernel
    "X" "Y" "W" "B" "RESIDUAL" "X1" "W1" "B1" "Y1" "RESIDUAL_OUT" "ROWSCALE"
    "SEEDS" "DROPOUT_MASK" "Mean" "Rstd" 5 5 5 5 5 5 2 5 1 0 Bool.false 8
    ⟨by decide, by decide, 3, by decide⟩ Bool.true Bool.true Bool.true Bool.false Bool.false Bool.true Bool.true Bool.true Bool.true

reflect_kernel layerNormFwd

private def layerNormFwdEntry := fixedEntry layerNormFwd.mirror [2]
  { constants := [("IS_RMS_NORM", 0), ("BLOCK_N", 8), ("HAS_RESIDUAL", 1), ("STORE_RESIDUAL_OUT", 1), ("HAS_BIAS", 1), ("HAS_DROPOUT", 0), ("STORE_DROPOUT_MASK", 0), ("HAS_ROWSCALE", 1), ("HAS_X1", 1), ("HAS_W1", 1), ("HAS_B1", 1)]
    scalars := [("SEEDS", 0), ("DROPOUT_MASK", 0), ("stride_x_row", 5), ("stride_y_row", 5), ("stride_res_row", 5), ("stride_res_out_row", 5), ("stride_x1_row", 5), ("stride_y1_row", 5), ("M", 2), ("N", 5), ("eps", 1), ("dropout_p", 0)] }
  [⟨"X", .fp32, [2, 5], none⟩, ⟨"W", .fp32, [5], none⟩, ⟨"B", .fp32, [5], none⟩, ⟨"RESIDUAL", .fp32, [2, 5], none⟩, ⟨"X1", .fp32, [2, 5], none⟩, ⟨"W1", .fp32, [5], none⟩, ⟨"B1", .fp32, [5], none⟩, ⟨"ROWSCALE", .fp32, [4], none⟩]
  [⟨"Y", .fp32, [2, 5], none⟩, ⟨"Y1", .fp32, [2, 5], none⟩, ⟨"RESIDUAL_OUT", .fp32, [2, 5], none⟩, ⟨"Mean", .fp32, [2], none⟩, ⟨"Rstd", .fp32, [2], none⟩]

noncomputable def headLayerNorm : ComputeKernel :=
  VeriTile.Bench.Repairs.LayernormFwdTriton.runtimeKernel .fp32 "X" "W" "Y"
    10 5 1 10 5 1 5 1 5 4

reflect_kernel headLayerNorm

private def headLayerNormEntry := fixedEntry (bindScalars headLayerNorm.mirror [] [("eps", 1)]) [2, 2]
  { constants := [("BLOCK_SIZE", 4)]
    scalars := [("stride_x_N", 10), ("stride_x_hn", 5), ("stride_x_hd", 1), ("stride_y_N", 10), ("stride_y_hn", 5), ("stride_y_hd", 1), ("stride_w_hn", 5), ("stride_w_hd", 1), ("N", 5), ("eps", 1)] }
  [⟨"X", .fp32, [2, 2, 5], none⟩, ⟨"W", .fp32, [2, 5], none⟩]
  [⟨"Y", .fp32, [2, 2, 5], none⟩]

noncomputable def welfordLayerNorm : ComputeKernel :=
  VeriTile.Bench.Repairs.FusedLayernormTriton.Pasted.originalKernel
    "in_out_ptr0" "in_ptr0" "in_ptr1" "in_ptr2" "out_ptr0" "out_ptr1" 2 4 4 pairTree

reflect_kernel welfordLayerNorm

private def welfordLayerNormEntry := fixedEntry welfordLayerNorm.mirror [2]
  { constants := [("XBLOCK", 1), ("RBLOCK", 4)]
    scalars := [("xnumel", 2), ("rnumel", 4)] }
  [⟨"in_ptr0", .fp32, [2, 4], none⟩, ⟨"in_ptr1", .fp32, [4], none⟩, ⟨"in_ptr2", .fp32, [4], none⟩]
  [⟨"out_ptr0", .fp32, [2], none⟩, ⟨"in_out_ptr0", .fp32, [2], none⟩, ⟨"out_ptr1", .bf16, [2, 4], none⟩]

noncomputable def orderedLayerNorm : ComputeKernel :=
  VeriTile.Bench.Repairs.LayerNormWelfold.SourceCode.sourceKernel
    "in_out_ptr0" "in_out_ptr1" "in_ptr0" "in_ptr1" "in_ptr2" "out_ptr0" 2 4 4 pairTree

reflect_kernel orderedLayerNorm

private def orderedLayerNormEntry := fixedEntry orderedLayerNorm.mirror [2]
  { constants := [("XBLOCK", 1), ("RBLOCK", 4)]
    scalars := [("xnumel", 2), ("rnumel", 4)] }
  [⟨"in_ptr0", .fp32, [2, 4], none⟩, ⟨"in_ptr1", .fp32, [4], none⟩, ⟨"in_ptr2", .fp32, [4], none⟩]
  [⟨"in_out_ptr0", .fp32, [2], none⟩, ⟨"in_out_ptr1", .fp32, [2], none⟩, ⟨"out_ptr0", .bf16, [2, 4], none⟩]

private noncomputable def ceParams : VeriTile.Bench.Repairs.CrossEntropy1.Parameters where
  loss := "loss_ptr"
  lse := "lse_ptr"
  logits := "logits_ptr"
  gradient := "unused_gradient"
  upstream := "unused_upstream"
  labels := "labels_ptr"
  rows := 2
  cols := 3
  totalClasses := 3
  classStart := 2
  ignored := -100
  logitsStride := 3
  gradientStride := 3
  upstreamStride := 1
  block := 4
  smoothing := 1 / 4
  squareScale := 1 / 8
  hasSmoothing := Bool.true
  split := Bool.false

private def ceIntegers : List (RegName × Int) :=
  [("ignored_index", -100), ("total_classes", 3), ("class_start_idx", 2),
   ("n_cols", 3), ("n_rows", 2), ("logits_row_stride", 3)]

private def ceFloats : List (RegName × ℚ) :=
  [("smoothing", 1 / 4), ("lse_square_scale", 1 / 8)]

noncomputable def crossEntropy1 : ComputeKernel :=
  VeriTile.Bench.Repairs.CrossEntropy1.forwardKernel ceParams

reflect_kernel crossEntropy1

private def crossEntropy1Entry := fixedEntry (bindScalars crossEntropy1.mirror ceIntegers ceFloats) [2, 1]
  { constants := [("BLOCK_SIZE", 4), ("HAS_SMOOTHING", 1), ("SPLIT", 0)]
    scalars := [("smoothing", 0.25), ("lse_square_scale", 0.125), ("ignored_index", -100), ("total_classes", 3), ("class_start_idx", 2), ("n_cols", 3), ("n_rows", 2), ("logits_row_stride", 3)] }
  [⟨"logits_ptr", .fp32, [2, 3], none⟩, ⟨"labels_ptr", .int64, [2], none⟩]
  [⟨"loss_ptr", .fp32, [2], none⟩, ⟨"lse_ptr", .fp32, [2], none⟩]

noncomputable def crossEntropy2 : ComputeKernel :=
  VeriTile.Bench.Repairs.CrossEntropy2.forwardKernel
    { toParameters := ceParams, zLoss := "z_loss_ptr", logitScale := 2 }

reflect_kernel crossEntropy2

private def crossEntropy2Entry := fixedEntry (bindScalars crossEntropy2.mirror ceIntegers (ceFloats ++ [("logit_scale", 2)])) [2, 1]
  { constants := [("BLOCK_SIZE", 4), ("HAS_SMOOTHING", 1), ("SPLIT", 0)]
    scalars := [("smoothing", 0.25), ("logit_scale", 2), ("lse_square_scale", 0.125), ("ignored_index", -100), ("total_classes", 3), ("class_start_idx", 2), ("n_cols", 3), ("n_rows", 2), ("logits_row_stride", 3)] }
  [⟨"logits_ptr", .fp32, [2, 3], none⟩, ⟨"labels_ptr", .int32, [2], none⟩]
  [⟨"loss_ptr", .fp32, [2], none⟩, ⟨"lse_ptr", .fp32, [2], none⟩, ⟨"z_loss_ptr", .fp32, [2], none⟩]

noncomputable def crossEntropyOps : ComputeKernel :=
  VeriTile.Bench.Repairs.CrossEntropyOps.forwardKernel
    { toParameters := ceParams, zloss := "z_loss_ptr", logitScale := 2 }

reflect_kernel crossEntropyOps

private def crossEntropyOpsEntry := fixedEntry (bindScalars crossEntropyOps.mirror ceIntegers (ceFloats ++ [("logit_scale", 2)])) [2, 1]
  { constants := [("BLOCK_SIZE", 4), ("HAS_SMOOTHING", 1), ("SPLIT", 0)]
    scalars := [("smoothing", 0.25), ("logit_scale", 2), ("lse_square_scale", 0.125), ("ignored_index", -100), ("total_classes", 3), ("class_start_idx", 2), ("n_cols", 3), ("n_rows", 2), ("logits_row_stride", 3)] }
  [⟨"logits_ptr", .fp32, [2, 3], none⟩, ⟨"labels_ptr", .int64, [2], none⟩]
  [⟨"loss_ptr", .fp32, [2], none⟩, ⟨"lse_ptr", .fp32, [2], none⟩, ⟨"z_loss_ptr", .fp32, [2], none⟩]

noncomputable def fastCrossEntropy : ComputeKernel :=
  VeriTile.Bench.Repairs.FastCeLoss.TypedSource.forwardKernel Bool.false Bool.true
    "logits_ptr" "loss_ptr" "logsumexp_ptr" "labels_ptr" 3 3 4 1 2

reflect_kernel fastCrossEntropy

private def fastCrossEntropyEntry := fixedEntry fastCrossEntropy.mirror [2]
  { constants := [("VOCAB_SIZE", 3), ("BLOCK_SIZE", 4), ("DO_SOFTCAPPING", 0), ("SOFTCAP", 1), ("DO_LOGIT_SCALING", 1), ("LOGIT_SCALE", 2)]
    scalars := [("logits_row_stride", 3)] }
  [⟨"logits_ptr", .fp32, [2, 3], none⟩, ⟨"labels_ptr", .int64, [2], none⟩]
  [⟨"loss_ptr", .fp32, [2], none⟩, ⟨"logsumexp_ptr", .fp32, [2], none⟩]

noncomputable def klCompute : ComputeKernel :=
  VeriTile.Bench.Repairs.KldivCompute.KernelDSL.originalForKernel .fp32 .fp32 .fp32
    "x_ptr" "y_ptr" "output_ptr" 5 4

reflect_kernel klCompute

private def klComputeEntry := fixedEntry klCompute.mirror [2]
  { constants := [("BLOCK_SIZE", 4)]
    scalars := [("n_elements", 5)] }
  [⟨"x_ptr", .fp32, [5], none⟩, ⟨"y_ptr", .fp32, [5], none⟩]
  [⟨"output_ptr", .fp32, [5], none⟩]

noncomputable def klOps : ComputeKernel :=
  VeriTile.Bench.Repairs.KldivOps.forwardKernel "y_ptr" "gt_ptr" "loss_ptr" 5 5 1 5 4
    Bool.false 1

reflect_kernel klOps

private def klOpsEntry := fixedEntry (bindScalars klOps.mirror [] [("eps", 1 / 4)]) [2]
  { constants := [("BLOCK_SIZE", 4), ("log_target", 0), ("reduction", 1)]
    scalars := [("y_stride", 5), ("gt_stride", 5), ("loss_stride", 1), ("n_cols", 5), ("eps", 0.25)] }
  [⟨"y_ptr", .fp32, [2, 5], none⟩, ⟨"gt_ptr", .fp32, [2, 5], none⟩]
  [⟨"loss_ptr", .fp32, [2], none⟩]

noncomputable def klTriton : ComputeKernel :=
  VeriTile.Bench.Repairs.KldivTriton.forwardTemplateKernel "y_ptr" "gt_ptr" "loss_ptr" 5 5 5 5 4
    Bool.false 0

reflect_kernel klTriton

private def klTritonEntry := fixedEntry klTriton.mirror [2]
  { constants := [("BLOCK_SIZE", 4), ("log_target", 0), ("reduction", 0)]
    scalars := [("y_stride", 5), ("gt_stride", 5), ("loss_stride", 5), ("n_cols", 5)] }
  [⟨"y_ptr", .fp32, [2, 5], none⟩, ⟨"gt_ptr", .fp32, [2, 5], none⟩]
  [⟨"loss_ptr", .fp32, [2, 5], none⟩]

noncomputable def maxReduction : ComputeKernel :=
  VeriTile.Bench.Repairs.MaxReduction.stage1Kernel "inp" "mid" 5 4

reflect_kernel maxReduction

-- The primary spec covers the original scalar path's first-stage block maxima.
private def maxReductionEntry := fixedEntry maxReduction.mirror [2]
  { constants := [("BLOCK_SIZE", 4)], scalars := [("M", 5)] }
  [⟨"inp", .fp32, [5], none⟩] [⟨"mid", .fp32, [2], none⟩]

noncomputable def maxReductionStage2 : ComputeKernel :=
  VeriTile.Bench.Repairs.MaxReduction.stage2Kernel "mid" "out" 3 4

reflect_kernel maxReductionStage2

-- Secondary entrypoint: scalar path's second-stage reduction across block maxima.
private def maxReductionStage2Entry := fixedEntry maxReductionStage2.mirror [1]
  { constants := [("BLOCK_MID", 4)], scalars := [("mid_size", 3)] }
  [⟨"mid", .fp32, [3], none⟩] [⟨"out", .fp32, [], none⟩]

noncomputable def flagGemsSoftmax : ComputeKernel :=
  VeriTile.Bench.Repairs.SoftmaxFlaggemsFiniteSeedV2.forward_inner_kernel "output_ptr" "input_ptr"
    2 3 4 Bool.true

reflect_kernel flagGemsSoftmax

private def flagGemsSoftmaxEntry := fixedEntry flagGemsSoftmax.mirror [2]
  { constants := [("TILE_N", 4), ("ONE_TILE_PER_CTA", 1)]
    scalars := [("M", 2), ("N", 3)] }
  [⟨"input_ptr", .fp32, [2, 3], none⟩]
  [⟨"output_ptr", .fp32, [2, 3], none⟩]

noncomputable def onlineSoftmax : ComputeKernel :=
  VeriTile.Bench.Repairs.SoftmaxOptimize.sourceKernel "output_ptr" "input_ptr" 2 5 4

reflect_kernel onlineSoftmax

private def onlineSoftmaxEntry := fixedEntry onlineSoftmax.mirror [2]
  { constants := [("TILE_N", 4)]
    scalars := [("M", 2), ("N", 5)] }
  [⟨"input_ptr", .fp32, [2, 5], none⟩]
  [⟨"output_ptr", .fp32, [2, 5], none⟩]

def entries : List (String × String × FileEntry) :=
  [("matrix_reduction", "VeriTile.Bench.TritonBenchG.MatrixReduction.TypedSource.originalForKernel",
    matrixReductionEntry),
   ("softmax_triton1", "VeriTile.Bench.Repairs.SoftmaxTriton1.softmax_kernel",
    softmaxEntry softmaxTriton1.mirror),
   ("softmax_triton2", "VeriTile.Bench.Repairs.SoftmaxTriton2.softmax_kernel",
    softmaxEntry softmaxTriton2.mirror),
   ("triton_softmax", "VeriTile.Bench.Repairs.TritonSoftmax.softmax_kernel",
    softmaxEntry tritonSoftmax.mirror),
   ("softmax_triton3", "VeriTile.Bench.Repairs.SoftmaxTriton3.softmax_kernel", maskedSoftmaxEntry),
   ("log_softmax", "VeriTile.Bench.Repairs.LogSoftmax.Source.forwardKernel", logSoftmaxEntry),
   ("logsumexp_fwd", "VeriTile.Bench.Repairs.LogsumexpFwd.rowBlockKernel", logsumexpEntry),
   ("mean_reduction", "VeriTile.Bench.Repairs.MeanReduction.sourceKernel", meanReductionEntry),
   ("ksoftmax_triton", "VeriTile.Bench.Repairs.Ksoftmax.forwardKernel", ksoftmaxEntry),
   ("token_softmax_llama", "VeriTile.Bench.Repairs.TokenSoftmaxLlama.Strided.sourceKernel",
    tokenSoftmaxEntry),
   ("token_softmax_bloom", "VeriTile.Bench.Repairs.TokenSoftmaxLlama.Strided.sourceKernel",
    tokenSoftmaxEntry),
   ("l2_norm_triton1", "VeriTile.Bench.Repairs.L2NormTriton1.templateKernel", l2ForwardEntry),
   ("l2_norm_triton2", "VeriTile.Bench.Repairs.L2NormTriton1.templateKernel", l2ForwardEntry),
   ("l2_norm_bwd", "VeriTile.Bench.Repairs.L2NormBwd.sourceKernel", l2BackwardEntry),
   ("rms_norm_triton", "VeriTile.Bench.TritonBenchG.RmsNormTriton.rawKernel", rmsNormEntry),
   ("rmsnorm_fused", "VeriTile.Bench.Repairs.RmsnormFused.sourceKernel", rmsFusedEntry),
   ("rmsnorm_fused_llama", "VeriTile.Bench.Repairs.RmsnormFusedLlama.runtimeKernel", rmsFusedLlamaEntry),
   ("rmsnorm_implementation", "VeriTile.Bench.Repairs.RmsnormImplementation.originalForKernel", rmsImplementationEntry),
   ("fast_rms_layernorm", "VeriTile.Bench.Repairs.FastRmsLayernorm.Kernels.regularRuntimeKernel", fastRmsEntry),
   ("fast_layernorm", "VeriTile.Bench.Repairs.FastLayernorm.forwardBodyPastedKernel", fastLayerNormEntry),
   ("layer_norm_triton", "VeriTile.Bench.Repairs.LayerNormTriton.forwardKernel", tritonLayerNormEntry),
   ("layer_norm_liger", "VeriTile.Bench.Repairs.LayerNormLiger.Forward.sourceKernel", ligerLayerNormEntry),
   ("layer_norm_ops", "VeriTile.Bench.Repairs.LayerNormOps.forwardSourcePastedKernel", layerNormOpsEntry),
   ("layer_norm_fwd", "VeriTile.Bench.Repairs.LayerNormFwdSelectedSource.originalKernel", layerNormFwdEntry),
   ("layernorm_fwd_triton", "VeriTile.Bench.Repairs.LayernormFwdTriton.runtimeKernel", headLayerNormEntry),
   ("fused_layernorm_triton", "VeriTile.Bench.Repairs.FusedLayernormTriton.Pasted.originalKernel", welfordLayerNormEntry),
   ("layer_norm_welfold", "VeriTile.Bench.Repairs.LayerNormWelfold.SourceCode.sourceKernel", orderedLayerNormEntry),
   ("cross_entropy1", "VeriTile.Bench.Repairs.CrossEntropy1.forwardKernel", crossEntropy1Entry),
   ("cross_entropy2", "VeriTile.Bench.Repairs.CrossEntropy2.forwardKernel", crossEntropy2Entry),
   ("cross_entropy_ops", "VeriTile.Bench.Repairs.CrossEntropyOps.forwardKernel", crossEntropyOpsEntry),
   ("fast_ce_loss", "VeriTile.Bench.Repairs.FastCeLoss.TypedSource.forwardKernel", fastCrossEntropyEntry),
   ("kldiv_compute", "VeriTile.Bench.Repairs.KldivCompute.KernelDSL.originalForKernel", klComputeEntry),
   ("kldiv_ops", "VeriTile.Bench.Repairs.KldivOps.forwardKernel", klOpsEntry),
   ("kldiv_triton", "VeriTile.Bench.Repairs.KldivTriton.forwardTemplateKernel", klTritonEntry),
   ("max_reduction", "VeriTile.Bench.Repairs.MaxReduction.stage1Kernel", maxReductionEntry),
   ("max_reduction_stage2", "VeriTile.Bench.Repairs.MaxReduction.stage2Kernel", maxReductionStage2Entry),
   ("softmax_flaggems", "VeriTile.Bench.Repairs.SoftmaxFlaggemsFiniteSeedV2.forward_inner_kernel", flagGemsSoftmaxEntry),
   ("softmax_optimize", "VeriTile.Bench.Repairs.SoftmaxOptimize.sourceKernel", onlineSoftmaxEntry)]

#guard !VeriTile.Interp.Binary64.sourceRoundedAdmits (matrixReduction.mirror 6 2 4)

#guard !VeriTile.Interp.Binary64.sourceRoundedAdmits (softmaxTriton1.mirror 3 4)

#guard !VeriTile.Interp.Binary64.sourceRoundedAdmits (softmaxTriton2.mirror 3 4)

#guard !VeriTile.Interp.Binary64.sourceRoundedAdmits (tritonSoftmax.mirror 3 4)

end VeriTile.Interp.Run.FamilyA2
