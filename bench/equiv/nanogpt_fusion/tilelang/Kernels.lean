import VeriTile.TileLang

/-! Native TileLang quotations of the two project-written (项目自写) fused nanoGPT kernels in
`kernels.py` (#2673). They are not upstream TileLang kernels: TileLang `35850c06` has no
fused linear+GELU or linear+residual entry. `check_source.py` compares these quotations
with the Python source. One thread per output cell `(r, c)`, a serial K loop into a one-cell
local accumulator, and an exact-erf GELU or residual epilogue. -/
namespace VeriTile.Bench.Equiv.NanoGPTFusion.TileLang
open VeriTile.TileLang

def fusedLinearGelu : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def fused_linear_gelu(X, W, Bias, M, N, K): {
    X: T.Tensor([M, K], T.float32);
    W: T.Tensor([N, K], T.float32);
    Bias: T.Tensor([N], T.float32);
    Y = T.empty([M, N], T.float32);
    with T.Kernel(N, M, threads=1) as (c, r): {
      Acc = T.alloc_local([1], T.float32);
      Acc[0] = 0.0;
      for k in T.serial(K): {
        Acc[0] = Acc[0] + X[r, k] * W[c, k]
      };
      z = Acc[0] + Bias[c];
      Y[r, c] = z * ((1.0 + T.erf(z / (2.0 ** 0.5))) / 2.0)
    };
    return Y
  }
}

def fusedLinearResidual : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def fused_linear_residual(X, W, Bias, Res, M, N, K): {
    X: T.Tensor([M, K], T.float32);
    W: T.Tensor([N, K], T.float32);
    Bias: T.Tensor([N], T.float32);
    Res: T.Tensor([M, N], T.float32);
    Y = T.empty([M, N], T.float32);
    with T.Kernel(N, M, threads=1) as (c, r): {
      Acc = T.alloc_local([1], T.float32);
      Acc[0] = 0.0;
      for k in T.serial(K): {
        Acc[0] = Acc[0] + X[r, k] * W[c, k]
      };
      Y[r, c] = Res[r, c] + (Acc[0] + Bias[c])
    };
    return Y
  }
}

theorem fusedLinearGelu_accepted : fusedLinearGelu.accepted = true := by decide +kernel
theorem fusedLinearResidual_accepted : fusedLinearResidual.accepted = true := by decide +kernel
theorem fusedLinearGelu_fastMath : fusedLinearGelu.fastMath = some false := by decide +kernel
theorem fusedLinearResidual_fastMath : fusedLinearResidual.fastMath = some false := by decide +kernel

end VeriTile.Bench.Equiv.NanoGPTFusion.TileLang
