-- Source: triton-lang/triton@0add68262ab0a2e33b84524346cb27cbb2787356 python/tutorials/01-vector-add.py:29-53
-- Licence: MIT
-- Changes: transcribed to Lean; quote the full-tile Python example and its commuted variant with explicit FP32 bindings
import VeriTile.Triton.DSL.CallSignature

namespace VeriTile.Bench.Examples.VectorAdd.Kernels
open VeriTile Triton

def callSignature : CallSignature where
  pointers := [("x_ptr",.fp32),("y_ptr",.fp32),("out_ptr",.fp32)]
  scalars := []
  constexpr := ["BLOCK_SIZE"]

def add_kernel (xReg yReg outReg : RegionName) (blockSize : Nat) : ComputeKernel :=
  let x_ptr := xReg
  let y_ptr := yReg
  let out_ptr := outReg
  let BLOCK_SIZE := blockSize
  with_triton_signature callSignature in triton {
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offsets)
    y = tl.load(y_ptr + offsets)
    output = x + y
    tl.store(out_ptr + offsets, output)
  }

def add_commuted_kernel (xReg yReg outReg : RegionName) (blockSize : Nat) : ComputeKernel :=
  let x_ptr := xReg
  let y_ptr := yReg
  let out_ptr := outReg
  let BLOCK_SIZE := blockSize
  with_triton_signature callSignature in triton {
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offsets)
    y = tl.load(y_ptr + offsets)
    output = y + x
    tl.store(out_ptr + offsets, output)
  }

def originalKernel (blockSize : Nat) : ComputeKernel :=
  add_kernel "x" "y" "out" blockSize

def optimizedKernel (blockSize : Nat) : ComputeKernel :=
  add_commuted_kernel "x" "y" "out" blockSize

end VeriTile.Bench.Examples.VectorAdd.Kernels
