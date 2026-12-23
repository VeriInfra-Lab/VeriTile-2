-- Source: tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc examples/elementwise/example_elementwise_add.py:11-32; tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc testing/python/math/test_math_fast_math.py:69-76,309-331
-- Licence: MIT
-- Changes: transcribed to Lean, binding the unary callable inside a JIT factory
import tests.lean.TileLangPinnedRoots
import bench.equiv.gemm_warp_specialized.Sequential
import VeriTile.TileLang.Exec.Cta
import VeriTile.Meta.StatementAudit

/-! UNSIGNED (#2687). Check the pinned TileLang entries themselves. A shared
shape or operator does not establish equivalence to any Triton wrapper. -/
namespace VeriTile.Bench.Equiv.GemmWarpSpecialized
open VeriTile.TileLang
set_option maxHeartbeats 8000000
set_option maxRecDepth 16384

/-- The independent transcriber recovers exactly the quotation used by the
sequential GEMM model. This does not derive the model's launch from the AST. -/
theorem exact_root : PinnedRoots.programs[7]? = some root8Program := by rfl'
#axiomsClean exact_root

-- The host's block sizes alone do not supply the T.const dimensions.
private def rootRun : Except String Exec.Launch := do
  let q ← root8Program.bind [(`block_M, .integer 128), (`block_N, .integer 128), (`block_K, .integer 32)]
  Exec.prepare q 0

#guard match rootRun with
  | .error e => e == "dimension N is not bound"
  | _ => Bool.false

end VeriTile.Bench.Equiv.GemmWarpSpecialized

namespace VeriTile.Bench.Equiv.TileAdd
open VeriTile.TileLang
set_option maxHeartbeats 4000000
set_option maxRecDepth 16384
def pinned : Program := tilelang {
  @tilelang.jit def elementwise_add(A, B, block_M, block_N, in_dtype, out_dtype, threads): {
    M, N = T.const("M, N");
    A: T.Tensor((M, N), in_dtype);
    B: T.Tensor((M, N), in_dtype);
    C = T.empty((M, N), out_dtype);
    with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (bx, by): {
      A_shared = T.alloc_shared((block_M, block_N), in_dtype);
      B_shared = T.alloc_shared((block_M, block_N), in_dtype);
      C_local = T.alloc_fragment((block_M, block_N), out_dtype);
      C_shared = T.alloc_shared((block_M, block_N), out_dtype);
      T.copy(A[by * block_M, bx * block_N], A_shared);
      T.copy(B[by * block_M, bx * block_N], B_shared);
      for local_y, local_x in T.Parallel(block_M, block_N): {
        C_local[local_y, local_x] = A_shared[local_y, local_x] + B_shared[local_y, local_x]
      };
      T.copy(C_local, C_shared);
      T.copy(C_shared, C[by * block_M, bx * block_N])
    };
    return C
  }
}

example : pinned.accepted = Bool.true := by decide +kernel

private def prepare : Except String Exec.Launch := do
  let q ← pinned.bind [(`block_M, .integer 32), (`block_N, .integer 32), (`threads, .integer 128),
    (`in_dtype, .ident `T.float32), (`out_dtype, .ident `T.float32)]
  Exec.prepare q 0

#guard match prepare with
  | .error e => e == "dimension N is not bound"
  | _ => Bool.false
end VeriTile.Bench.Equiv.TileAdd

namespace VeriTile.Bench.Equiv.MathPorts
open VeriTile.TileLang

-- The pinned test passes T.sin or T.cos as mathop_func. Keep the same
-- prim_func body in each specialization. T.exp2 controls for the wrapper.

def sinKernel : Program := tilelang {
  @tilelang.jit(out_idx=[1], pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def unary(M, N, block_M, block_N, dtype): {
    @T.prim_func def main(A: T.Tensor((M, N), dtype), B: T.Tensor((M, N), dtype)): {
      with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by): {
        for i, j in T.Parallel(block_M, block_N): {
          B[by * block_M + i, bx * block_N + j] = T.sin(A[by * block_M + i, bx * block_N + j])
        }
      }
    };
    return main
  }
}

example : sinKernel.accepted = Bool.false := by decide +kernel

def cosKernel : Program := tilelang {
  @tilelang.jit(out_idx=[1], pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def unary(M, N, block_M, block_N, dtype): {
    @T.prim_func def main(A: T.Tensor((M, N), dtype), B: T.Tensor((M, N), dtype)): {
      with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by): {
        for i, j in T.Parallel(block_M, block_N): {
          B[by * block_M + i, bx * block_N + j] = T.cos(A[by * block_M + i, bx * block_N + j])
        }
      }
    };
    return main
  }
}

example : cosKernel.accepted = Bool.false := by decide +kernel

def exp2Kernel : Program := tilelang {
  @tilelang.jit(out_idx=[1], pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def unary(M, N, block_M, block_N, dtype): {
    @T.prim_func def main(A: T.Tensor((M, N), dtype), B: T.Tensor((M, N), dtype)): {
      with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by): {
        for i, j in T.Parallel(block_M, block_N): {
          B[by * block_M + i, bx * block_N + j] = T.exp2(A[by * block_M + i, bx * block_N + j])
        }
      }
    };
    return main
  }
}

example : exp2Kernel.accepted = Bool.true := by decide +kernel

end VeriTile.Bench.Equiv.MathPorts
