import VeriTile.Interp.Reflect
import VeriTile.Interp.Run.FileProgram
import bench.tritonbench_g.matrix_reduction.Kernels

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

def entries : List (String × String × FileEntry) :=
  [("matrix_reduction", "VeriTile.Bench.TritonBenchG.MatrixReduction.TypedSource.originalForKernel",
    matrixReductionEntry)]

#guard !VeriTile.Interp.Binary64.sourceRoundedAdmits (matrixReduction.mirror 6 2 4)

end VeriTile.Interp.Run.FamilyA2
