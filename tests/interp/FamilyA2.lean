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

def entries : List (String × String × FileEntry) :=
  [("matrix_reduction", "VeriTile.Bench.TritonBenchG.MatrixReduction.TypedSource.originalForKernel",
    matrixReductionEntry),
   ("softmax_triton1", "VeriTile.Bench.Repairs.SoftmaxTriton1.softmax_kernel",
    softmaxEntry softmaxTriton1.mirror),
   ("softmax_triton2", "VeriTile.Bench.Repairs.SoftmaxTriton2.softmax_kernel",
    softmaxEntry softmaxTriton2.mirror)]

#guard !VeriTile.Interp.Binary64.sourceRoundedAdmits (matrixReduction.mirror 6 2 4)

#guard !VeriTile.Interp.Binary64.sourceRoundedAdmits (softmaxTriton1.mirror 3 4)

#guard !VeriTile.Interp.Binary64.sourceRoundedAdmits (softmaxTriton2.mirror 3 4)

end VeriTile.Interp.Run.FamilyA2
