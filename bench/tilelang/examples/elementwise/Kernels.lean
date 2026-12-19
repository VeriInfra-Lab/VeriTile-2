import VeriTile.TileLang
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Native TileLang quotations for the K-L.2 element-wise worked examples (#229):
VectorAdd, FusedSiLU, and FusedSwiglu, matching
`bench/tilelang/examples/elementwise/kernels.py` and `bench/tilelang/examples/SELECTION.md`.

Covers all three families (original, comparison variants, and negative controls):
1. **VectorAdd** (`vectorAddKernel`, `vectorAddCommutedKernel`, `vectorAddTiledKernel`,
   `vectorAddTiledCommutedKernel`, `vectorSubKernel`): 1-D FP32 tiles, both operand orders,
   shared/fragment `T.copy` + `T.Parallel` tiled staging, and subtraction negative control.
2. **FusedSiLU** (`fusedSiLUKernel`, `siluGateKernel`, `siluActivationKernel`,
   `siluResidualKernel`, `fusedSiLUNoResidualKernel`): single-launch fused and 3-launch
   unfused pipeline, plus dropped-residual negative control. Because `T.float64` is outside
   the admitted 6-dtype TileLang DSL subset (`VeriTile/TileLang/DSL/Accepted.lean`), inputs
   and multi-launch scratch use `T.float32` and `Out` uses `T.bfloat16`; `Consts[0]` holds
   `log₂(e) = 1 / Real.log 2` for exact sigmoid via `T.exp2`.
3. **FusedSwiglu** (`fusedSwigluKernel`, `swigluSiluStepKernel`, `swigluMulStepKernel`,
   `fusedSwigluUnmaskedKernel`): single-launch fused kernel with `T.alloc_fragment([1], T.bfloat16)`
   intermediate rounding and `i < N` boundary mask, 2-launch unfused comparison pipeline with
   BF16 global scratch `S`, plus unmasked-store negative control.

Every kernel disables fast math (`TL_ENABLE_FAST_MATH: False`), satisfies `accepted = true`,
specializes symbolically via `Program.bind`, and passes A3.3 `allocations`, A3.5 `loops`,
and A3.6 `tileOps` checks. -/
namespace VeriTile.Bench.TileLang.Examples.Elementwise
open VeriTile.TileLang

/-! ### Family 1: VectorAdd -/

def vectorAddKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def vector_add(X, Y, N): {
    X: T.Tensor([N], T.float32);
    Y: T.Tensor([N], T.float32);
    Out = T.empty([N], T.float32);
    with T.Kernel(N, threads=1) as i: {
      x = X[i];
      y = Y[i];
      Out[i] = x + y
    };
    return Out
  }
}

def vectorAddCommutedKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def vector_add_commuted(X, Y, N): {
    X: T.Tensor([N], T.float32);
    Y: T.Tensor([N], T.float32);
    Out = T.empty([N], T.float32);
    with T.Kernel(N, threads=1) as i: {
      x = X[i];
      y = Y[i];
      Out[i] = y + x
    };
    return Out
  }
}

def vectorAddTiledKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def vector_add_tiled(X, Y, N, BLOCK): {
    X: T.Tensor([N], T.float32);
    Y: T.Tensor([N], T.float32);
    Out = T.empty([N], T.float32);
    with T.Kernel(T.ceildiv(N, BLOCK), threads=128) as bx: {
      A_shared = T.alloc_shared([BLOCK], T.float32);
      B_shared = T.alloc_shared([BLOCK], T.float32);
      C_local = T.alloc_fragment([BLOCK], T.float32);
      C_shared = T.alloc_shared([BLOCK], T.float32);
      T.copy(X[bx * BLOCK:(bx + 1) * BLOCK], A_shared);
      T.copy(Y[bx * BLOCK:(bx + 1) * BLOCK], B_shared);
      for j in T.Parallel(BLOCK): {
        C_local[j] = A_shared[j] + B_shared[j]
      };
      T.copy(C_local, C_shared);
      T.copy(C_shared, Out[bx * BLOCK:(bx + 1) * BLOCK])
    };
    return Out
  }
}

def vectorAddTiledCommutedKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def vector_add_tiled_commuted(X, Y, N, BLOCK): {
    X: T.Tensor([N], T.float32);
    Y: T.Tensor([N], T.float32);
    Out = T.empty([N], T.float32);
    with T.Kernel(T.ceildiv(N, BLOCK), threads=128) as bx: {
      A_shared = T.alloc_shared([BLOCK], T.float32);
      B_shared = T.alloc_shared([BLOCK], T.float32);
      C_local = T.alloc_fragment([BLOCK], T.float32);
      C_shared = T.alloc_shared([BLOCK], T.float32);
      T.copy(X[bx * BLOCK:(bx + 1) * BLOCK], A_shared);
      T.copy(Y[bx * BLOCK:(bx + 1) * BLOCK], B_shared);
      for j in T.Parallel(BLOCK): {
        C_local[j] = B_shared[j] + A_shared[j]
      };
      T.copy(C_local, C_shared);
      T.copy(C_shared, Out[bx * BLOCK:(bx + 1) * BLOCK])
    };
    return Out
  }
}

def vectorSubKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def vector_sub(X, Y, N): {
    X: T.Tensor([N], T.float32);
    Y: T.Tensor([N], T.float32);
    Out = T.empty([N], T.float32);
    with T.Kernel(N, threads=1) as i: {
      x = X[i];
      y = Y[i];
      Out[i] = x - y
    };
    return Out
  }
}

/-! ### Family 2: FusedSiLU -/

def fusedSiLUKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def fused_silu(X, Gate, Residual, Consts, N): {
    X: T.Tensor([N], T.float32);
    Gate: T.Tensor([N], T.float32);
    Residual: T.Tensor([N], T.float32);
    Consts: T.Tensor([1], T.float32);
    Out = T.empty([N], T.bfloat16);
    with T.Kernel(N, threads=1) as i: {
      x = X[i];
      gate = Gate[i];
      residual = Residual[i];
      z = x * gate;
      sig = 1.0 / (1.0 + T.exp2((-z) * Consts[0]));
      silu = z * sig;
      Out[i] = residual + silu
    };
    return Out
  }
}

def siluGateKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def silu_gate(X, Gate, N): {
    X: T.Tensor([N], T.float32);
    Gate: T.Tensor([N], T.float32);
    Z = T.empty([N], T.float32);
    with T.Kernel(N, threads=1) as i: {
      x = X[i];
      gate = Gate[i];
      Z[i] = x * gate
    };
    return Z
  }
}

def siluActivationKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def silu_activation(Z, Consts, N): {
    Z: T.Tensor([N], T.float32);
    Consts: T.Tensor([1], T.float32);
    Silu = T.empty([N], T.float32);
    with T.Kernel(N, threads=1) as i: {
      z = Z[i];
      sig = 1.0 / (1.0 + T.exp2((-z) * Consts[0]));
      Silu[i] = z * sig
    };
    return Silu
  }
}

def siluResidualKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def silu_residual(Silu, Residual, N): {
    Silu: T.Tensor([N], T.float32);
    Residual: T.Tensor([N], T.float32);
    Out = T.empty([N], T.bfloat16);
    with T.Kernel(N, threads=1) as i: {
      silu = Silu[i];
      residual = Residual[i];
      Out[i] = residual + silu
    };
    return Out
  }
}

def fusedSiLUNoResidualKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def fused_silu_no_residual(X, Gate, Residual, Consts, N): {
    X: T.Tensor([N], T.float32);
    Gate: T.Tensor([N], T.float32);
    Residual: T.Tensor([N], T.float32);
    Consts: T.Tensor([1], T.float32);
    Out = T.empty([N], T.bfloat16);
    with T.Kernel(N, threads=1) as i: {
      x = X[i];
      gate = Gate[i];
      residual = Residual[i];
      z = x * gate;
      sig = 1.0 / (1.0 + T.exp2((-z) * Consts[0]));
      silu = z * sig;
      Out[i] = silu
    };
    return Out
  }
}

/-! ### Family 3: FusedSwiglu -/

def fusedSwigluKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def fused_swiglu(X, Y, Consts, M, N): {
    X: T.Tensor([N], T.float32);
    Y: T.Tensor([N], T.float32);
    Consts: T.Tensor([1], T.float32);
    Out = T.empty([M], T.bfloat16);
    with T.Kernel(M, threads=1) as i: {
      sil_bf16 = T.alloc_fragment([1], T.bfloat16);
      x = T.if_then_else(i < N, X[i], 0.0);
      y = T.if_then_else(i < N, Y[i], 0.0);
      sig = 1.0 / (1.0 + T.exp2((-x) * Consts[0]));
      sil_bf16[0] = x * sig;
      Out[i] = T.if_then_else(i < N, sil_bf16[0] * y, Out[i])
    };
    return Out
  }
}

def swigluSiluStepKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def swiglu_silu_step(X, Consts, M, N): {
    X: T.Tensor([N], T.float32);
    Consts: T.Tensor([1], T.float32);
    S = T.empty([M], T.bfloat16);
    with T.Kernel(M, threads=1) as i: {
      x = T.if_then_else(i < N, X[i], 0.0);
      sig = 1.0 / (1.0 + T.exp2((-x) * Consts[0]));
      S[i] = T.if_then_else(i < N, x * sig, S[i])
    };
    return S
  }
}

def swigluMulStepKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def swiglu_mul_step(S, Y, M, N): {
    S: T.Tensor([M], T.bfloat16);
    Y: T.Tensor([N], T.float32);
    Out = T.empty([M], T.bfloat16);
    with T.Kernel(M, threads=1) as i: {
      z = T.if_then_else(i < N, S[i], 0.0);
      y = T.if_then_else(i < N, Y[i], 0.0);
      Out[i] = T.if_then_else(i < N, z * y, Out[i])
    };
    return Out
  }
}

def fusedSwigluUnmaskedKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def fused_swiglu_unmasked(X, Y, Consts, M, N): {
    X: T.Tensor([N], T.float32);
    Y: T.Tensor([N], T.float32);
    Consts: T.Tensor([1], T.float32);
    Out = T.empty([M], T.bfloat16);
    with T.Kernel(M, threads=1) as i: {
      sil_bf16 = T.alloc_fragment([1], T.bfloat16);
      x = T.if_then_else(i < N, X[i], 0.0);
      y = T.if_then_else(i < N, Y[i], 0.0);
      sig = 1.0 / (1.0 + T.exp2((-x) * Consts[0]));
      sil_bf16[0] = x * sig;
      Out[i] = sil_bf16[0] * y
    };
    return Out
  }
}

/-! ### Explicit device bodies and bound programs -/

def sigmoidExpr (v : Lean.Name) : Value :=
  .binary .div (.decimal "1.0")
    (.binary .add (.decimal "1.0")
      (.call `T.exp2 [.pos (.binary .mul (.neg (.ident v))
        (.index `Consts [.atIndex (.integer 0)]))]))

def vectorAddBody : List Statement :=
  [.assign (.variable `x) (.index `X [.atIndex (.ident `i)]),
   .assign (.variable `y) (.index `Y [.atIndex (.ident `i)]),
   .assign (.index `Out [.atIndex (.ident `i)]) (.binary .add (.ident `x) (.ident `y))]

def vectorAddCommutedBody : List Statement :=
  [.assign (.variable `x) (.index `X [.atIndex (.ident `i)]),
   .assign (.variable `y) (.index `Y [.atIndex (.ident `i)]),
   .assign (.index `Out [.atIndex (.ident `i)]) (.binary .add (.ident `y) (.ident `x))]

def vectorSubBody : List Statement :=
  [.assign (.variable `x) (.index `X [.atIndex (.ident `i)]),
   .assign (.variable `y) (.index `Y [.atIndex (.ident `i)]),
   .assign (.index `Out [.atIndex (.ident `i)]) (.binary .sub (.ident `x) (.ident `y))]

def vectorAddTiledBody (block : Nat) (commuted : Bool := false) : List Statement :=
  let sumExpr : Value :=
    if commuted then
      .binary .add (.index `B_shared [.atIndex (.ident `j)]) (.index `A_shared [.atIndex (.ident `j)])
    else
      .binary .add (.index `A_shared [.atIndex (.ident `j)]) (.index `B_shared [.atIndex (.ident `j)])
  let sl : Index :=
    .slice
      (some (.binary .mul (.ident `bx) (.integer block)))
      (some (.binary .mul (.binary .add (.ident `bx) (.integer 1)) (.integer block)))
  [.assign (.variable `A_shared) (.call `T.alloc_shared [.pos (.list [.integer block]), .pos (.ident `T.float32)]),
   .assign (.variable `B_shared) (.call `T.alloc_shared [.pos (.list [.integer block]), .pos (.ident `T.float32)]),
   .assign (.variable `C_local) (.call `T.alloc_fragment [.pos (.list [.integer block]), .pos (.ident `T.float32)]),
   .assign (.variable `C_shared) (.call `T.alloc_shared [.pos (.list [.integer block]), .pos (.ident `T.float32)]),
   .invoke `T.copy [.pos (.index `X [sl]), .pos (.ident `A_shared)],
   .invoke `T.copy [.pos (.index `Y [sl]), .pos (.ident `B_shared)],
   .loop [`j] `T.Parallel [.pos (.integer block)]
     [.assign (.index `C_local [.atIndex (.ident `j)]) sumExpr],
   .invoke `T.copy [.pos (.ident `C_local), .pos (.ident `C_shared)],
   .invoke `T.copy [.pos (.ident `C_shared), .pos (.index `Out [sl])]]

def fusedSiLUBody : List Statement :=
  [.assign (.variable `x) (.index `X [.atIndex (.ident `i)]),
   .assign (.variable `gate) (.index `Gate [.atIndex (.ident `i)]),
   .assign (.variable `residual) (.index `Residual [.atIndex (.ident `i)]),
   .assign (.variable `z) (.binary .mul (.ident `x) (.ident `gate)),
   .assign (.variable `sig) (sigmoidExpr `z),
   .assign (.variable `silu) (.binary .mul (.ident `z) (.ident `sig)),
   .assign (.index `Out [.atIndex (.ident `i)]) (.binary .add (.ident `residual) (.ident `silu))]

def siluGateBody : List Statement :=
  [.assign (.variable `x) (.index `X [.atIndex (.ident `i)]),
   .assign (.variable `gate) (.index `Gate [.atIndex (.ident `i)]),
   .assign (.index `Z [.atIndex (.ident `i)]) (.binary .mul (.ident `x) (.ident `gate))]

def siluActivationBody : List Statement :=
  [.assign (.variable `z) (.index `Z [.atIndex (.ident `i)]),
   .assign (.variable `sig) (sigmoidExpr `z),
   .assign (.index `Silu [.atIndex (.ident `i)]) (.binary .mul (.ident `z) (.ident `sig))]

def siluResidualBody : List Statement :=
  [.assign (.variable `silu) (.index `Silu [.atIndex (.ident `i)]),
   .assign (.variable `residual) (.index `Residual [.atIndex (.ident `i)]),
   .assign (.index `Out [.atIndex (.ident `i)]) (.binary .add (.ident `residual) (.ident `silu))]

def fusedSiLUNoResidualBody : List Statement :=
  [.assign (.variable `x) (.index `X [.atIndex (.ident `i)]),
   .assign (.variable `gate) (.index `Gate [.atIndex (.ident `i)]),
   .assign (.variable `residual) (.index `Residual [.atIndex (.ident `i)]),
   .assign (.variable `z) (.binary .mul (.ident `x) (.ident `gate)),
   .assign (.variable `sig) (sigmoidExpr `z),
   .assign (.variable `silu) (.binary .mul (.ident `z) (.ident `sig)),
   .assign (.index `Out [.atIndex (.ident `i)]) (.ident `silu)]

def fusedSwigluBody (n : Nat) : List Statement :=
  let cond : Value := .binary .lt (.ident `i) (.integer n)
  [.assign (.variable `sil_bf16) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.bfloat16)]),
   .assign (.variable `x) (.call `T.if_then_else [.pos cond, .pos (.index `X [.atIndex (.ident `i)]), .pos (.decimal "0.0")]),
   .assign (.variable `y) (.call `T.if_then_else [.pos cond, .pos (.index `Y [.atIndex (.ident `i)]), .pos (.decimal "0.0")]),
   .assign (.variable `sig) (sigmoidExpr `x),
   .assign (.index `sil_bf16 [.atIndex (.integer 0)]) (.binary .mul (.ident `x) (.ident `sig)),
   .assign (.index `Out [.atIndex (.ident `i)])
     (.call `T.if_then_else [.pos cond,
       .pos (.binary .mul (.index `sil_bf16 [.atIndex (.integer 0)]) (.ident `y)),
       .pos (.index `Out [.atIndex (.ident `i)])])]

def swigluSiluStepBody (n : Nat) : List Statement :=
  let cond : Value := .binary .lt (.ident `i) (.integer n)
  [.assign (.variable `x) (.call `T.if_then_else [.pos cond, .pos (.index `X [.atIndex (.ident `i)]), .pos (.decimal "0.0")]),
   .assign (.variable `sig) (sigmoidExpr `x),
   .assign (.index `S [.atIndex (.ident `i)])
     (.call `T.if_then_else [.pos cond,
       .pos (.binary .mul (.ident `x) (.ident `sig)),
       .pos (.index `S [.atIndex (.ident `i)])])]

def swigluMulStepBody (n : Nat) : List Statement :=
  let cond : Value := .binary .lt (.ident `i) (.integer n)
  [.assign (.variable `z) (.call `T.if_then_else [.pos cond, .pos (.index `S [.atIndex (.ident `i)]), .pos (.decimal "0.0")]),
   .assign (.variable `y) (.call `T.if_then_else [.pos cond, .pos (.index `Y [.atIndex (.ident `i)]), .pos (.decimal "0.0")]),
   .assign (.index `Out [.atIndex (.ident `i)])
     (.call `T.if_then_else [.pos cond,
       .pos (.binary .mul (.ident `z) (.ident `y)),
       .pos (.index `Out [.atIndex (.ident `i)])])]

def fusedSwigluUnmaskedBody (n : Nat) : List Statement :=
  let cond : Value := .binary .lt (.ident `i) (.integer n)
  [.assign (.variable `sil_bf16) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.bfloat16)]),
   .assign (.variable `x) (.call `T.if_then_else [.pos cond, .pos (.index `X [.atIndex (.ident `i)]), .pos (.decimal "0.0")]),
   .assign (.variable `y) (.call `T.if_then_else [.pos cond, .pos (.index `Y [.atIndex (.ident `i)]), .pos (.decimal "0.0")]),
   .assign (.variable `sig) (sigmoidExpr `x),
   .assign (.index `sil_bf16 [.atIndex (.integer 0)]) (.binary .mul (.ident `x) (.ident `sig)),
   .assign (.index `Out [.atIndex (.ident `i)])
     (.binary .mul (.index `sil_bf16 [.atIndex (.integer 0)]) (.ident `y))]

/-! ### Specialized bound programs (`Program.bind`) -/

def vectorAddBound (n : Nat) : Program :=
  { vectorAddKernel with
    definition := .direct {
      name := `vector_add
      params := [.required `X, .required `Y]
      body := [
        .annotate `X (.list [.integer n]) (.ident `T.float32),
        .annotate `Y (.list [.integer n]) (.ident `T.float32),
        .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer n]), .pos (.ident `T.float32)]),
        .kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`i] vectorAddBody,
        .ret (.ident `Out)
      ]
    } }

def vectorAddCommutedBound (n : Nat) : Program :=
  { vectorAddCommutedKernel with
    definition := .direct {
      name := `vector_add_commuted
      params := [.required `X, .required `Y]
      body := [
        .annotate `X (.list [.integer n]) (.ident `T.float32),
        .annotate `Y (.list [.integer n]) (.ident `T.float32),
        .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer n]), .pos (.ident `T.float32)]),
        .kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`i] vectorAddCommutedBody,
        .ret (.ident `Out)
      ]
    } }

def vectorAddTiledBound (n block : Nat) : Program :=
  { vectorAddTiledKernel with
    definition := .direct {
      name := `vector_add_tiled
      params := [.required `X, .required `Y]
      body := [
        .annotate `X (.list [.integer n]) (.ident `T.float32),
        .annotate `Y (.list [.integer n]) (.ident `T.float32),
        .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer n]), .pos (.ident `T.float32)]),
        .kernel [.pos (.call `T.ceildiv [.pos (.integer n), .pos (.integer block)]), .keyword `threads (.integer 128)]
          [`bx] (vectorAddTiledBody block false),
        .ret (.ident `Out)
      ]
    } }

def vectorAddTiledCommutedBound (n block : Nat) : Program :=
  { vectorAddTiledCommutedKernel with
    definition := .direct {
      name := `vector_add_tiled_commuted
      params := [.required `X, .required `Y]
      body := [
        .annotate `X (.list [.integer n]) (.ident `T.float32),
        .annotate `Y (.list [.integer n]) (.ident `T.float32),
        .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer n]), .pos (.ident `T.float32)]),
        .kernel [.pos (.call `T.ceildiv [.pos (.integer n), .pos (.integer block)]), .keyword `threads (.integer 128)]
          [`bx] (vectorAddTiledBody block true),
        .ret (.ident `Out)
      ]
    } }

def vectorSubBound (n : Nat) : Program :=
  { vectorSubKernel with
    definition := .direct {
      name := `vector_sub
      params := [.required `X, .required `Y]
      body := [
        .annotate `X (.list [.integer n]) (.ident `T.float32),
        .annotate `Y (.list [.integer n]) (.ident `T.float32),
        .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer n]), .pos (.ident `T.float32)]),
        .kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`i] vectorSubBody,
        .ret (.ident `Out)
      ]
    } }

def fusedSiLUBound (n : Nat) : Program :=
  { fusedSiLUKernel with
    definition := .direct {
      name := `fused_silu
      params := [.required `X, .required `Gate, .required `Residual, .required `Consts]
      body := [
        .annotate `X (.list [.integer n]) (.ident `T.float32),
        .annotate `Gate (.list [.integer n]) (.ident `T.float32),
        .annotate `Residual (.list [.integer n]) (.ident `T.float32),
        .annotate `Consts (.list [.integer 1]) (.ident `T.float32),
        .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer n]), .pos (.ident `T.bfloat16)]),
        .kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`i] fusedSiLUBody,
        .ret (.ident `Out)
      ]
    } }

def siluGateBound (n : Nat) : Program :=
  { siluGateKernel with
    definition := .direct {
      name := `silu_gate
      params := [.required `X, .required `Gate]
      body := [
        .annotate `X (.list [.integer n]) (.ident `T.float32),
        .annotate `Gate (.list [.integer n]) (.ident `T.float32),
        .assign (.variable `Z) (.call `T.empty [.pos (.list [.integer n]), .pos (.ident `T.float32)]),
        .kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`i] siluGateBody,
        .ret (.ident `Z)
      ]
    } }

def siluActivationBound (n : Nat) : Program :=
  { siluActivationKernel with
    definition := .direct {
      name := `silu_activation
      params := [.required `Z, .required `Consts]
      body := [
        .annotate `Z (.list [.integer n]) (.ident `T.float32),
        .annotate `Consts (.list [.integer 1]) (.ident `T.float32),
        .assign (.variable `Silu) (.call `T.empty [.pos (.list [.integer n]), .pos (.ident `T.float32)]),
        .kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`i] siluActivationBody,
        .ret (.ident `Silu)
      ]
    } }

def siluResidualBound (n : Nat) : Program :=
  { siluResidualKernel with
    definition := .direct {
      name := `silu_residual
      params := [.required `Silu, .required `Residual]
      body := [
        .annotate `Silu (.list [.integer n]) (.ident `T.float32),
        .annotate `Residual (.list [.integer n]) (.ident `T.float32),
        .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer n]), .pos (.ident `T.bfloat16)]),
        .kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`i] siluResidualBody,
        .ret (.ident `Out)
      ]
    } }

def fusedSiLUNoResidualBound (n : Nat) : Program :=
  { fusedSiLUNoResidualKernel with
    definition := .direct {
      name := `fused_silu_no_residual
      params := [.required `X, .required `Gate, .required `Residual, .required `Consts]
      body := [
        .annotate `X (.list [.integer n]) (.ident `T.float32),
        .annotate `Gate (.list [.integer n]) (.ident `T.float32),
        .annotate `Residual (.list [.integer n]) (.ident `T.float32),
        .annotate `Consts (.list [.integer 1]) (.ident `T.float32),
        .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer n]), .pos (.ident `T.bfloat16)]),
        .kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`i] fusedSiLUNoResidualBody,
        .ret (.ident `Out)
      ]
    } }

def fusedSwigluBound (m n : Nat) : Program :=
  { fusedSwigluKernel with
    definition := .direct {
      name := `fused_swiglu
      params := [.required `X, .required `Y, .required `Consts]
      body := [
        .annotate `X (.list [.integer n]) (.ident `T.float32),
        .annotate `Y (.list [.integer n]) (.ident `T.float32),
        .annotate `Consts (.list [.integer 1]) (.ident `T.float32),
        .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer m]), .pos (.ident `T.bfloat16)]),
        .kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i] (fusedSwigluBody n),
        .ret (.ident `Out)
      ]
    } }

def swigluSiluStepBound (m n : Nat) : Program :=
  { swigluSiluStepKernel with
    definition := .direct {
      name := `swiglu_silu_step
      params := [.required `X, .required `Consts]
      body := [
        .annotate `X (.list [.integer n]) (.ident `T.float32),
        .annotate `Consts (.list [.integer 1]) (.ident `T.float32),
        .assign (.variable `S) (.call `T.empty [.pos (.list [.integer m]), .pos (.ident `T.bfloat16)]),
        .kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i] (swigluSiluStepBody n),
        .ret (.ident `S)
      ]
    } }

def swigluMulStepBound (m n : Nat) : Program :=
  { swigluMulStepKernel with
    definition := .direct {
      name := `swiglu_mul_step
      params := [.required `S, .required `Y]
      body := [
        .annotate `S (.list [.integer m]) (.ident `T.bfloat16),
        .annotate `Y (.list [.integer n]) (.ident `T.float32),
        .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer m]), .pos (.ident `T.bfloat16)]),
        .kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i] (swigluMulStepBody n),
        .ret (.ident `Out)
      ]
    } }

def fusedSwigluUnmaskedBound (m n : Nat) : Program :=
  { fusedSwigluUnmaskedKernel with
    definition := .direct {
      name := `fused_swiglu_unmasked
      params := [.required `X, .required `Y, .required `Consts]
      body := [
        .annotate `X (.list [.integer n]) (.ident `T.float32),
        .annotate `Y (.list [.integer n]) (.ident `T.float32),
        .annotate `Consts (.list [.integer 1]) (.ident `T.float32),
        .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer m]), .pos (.ident `T.bfloat16)]),
        .kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i] (fusedSwigluUnmaskedBody n),
        .ret (.ident `Out)
      ]
    } }

/-! ### Structural `Program.bind` theorems -/

theorem vectorAddKernel_bind (n : Nat) :
    vectorAddKernel.bind [(`N, .integer n)] = .ok (vectorAddBound n) := rfl

theorem vectorAddCommutedKernel_bind (n : Nat) :
    vectorAddCommutedKernel.bind [(`N, .integer n)] = .ok (vectorAddCommutedBound n) := rfl

theorem vectorAddTiledKernel_bind (n block : Nat) :
    vectorAddTiledKernel.bind [(`N, .integer n), (`BLOCK, .integer block)] =
      .ok (vectorAddTiledBound n block) := rfl

theorem vectorAddTiledCommutedKernel_bind (n block : Nat) :
    vectorAddTiledCommutedKernel.bind [(`N, .integer n), (`BLOCK, .integer block)] =
      .ok (vectorAddTiledCommutedBound n block) := rfl

theorem vectorSubKernel_bind (n : Nat) :
    vectorSubKernel.bind [(`N, .integer n)] = .ok (vectorSubBound n) := rfl

theorem fusedSiLUKernel_bind (n : Nat) :
    fusedSiLUKernel.bind [(`N, .integer n)] = .ok (fusedSiLUBound n) := rfl

theorem siluGateKernel_bind (n : Nat) :
    siluGateKernel.bind [(`N, .integer n)] = .ok (siluGateBound n) := rfl

theorem siluActivationKernel_bind (n : Nat) :
    siluActivationKernel.bind [(`N, .integer n)] = .ok (siluActivationBound n) := rfl

theorem siluResidualKernel_bind (n : Nat) :
    siluResidualKernel.bind [(`N, .integer n)] = .ok (siluResidualBound n) := rfl

theorem fusedSiLUNoResidualKernel_bind (n : Nat) :
    fusedSiLUNoResidualKernel.bind [(`N, .integer n)] = .ok (fusedSiLUNoResidualBound n) := rfl

theorem fusedSwigluKernel_bind (m n : Nat) :
    fusedSwigluKernel.bind [(`M, .integer m), (`N, .integer n)] = .ok (fusedSwigluBound m n) := rfl

theorem swigluSiluStepKernel_bind (m n : Nat) :
    swigluSiluStepKernel.bind [(`M, .integer m), (`N, .integer n)] = .ok (swigluSiluStepBound m n) := rfl

theorem swigluMulStepKernel_bind (m n : Nat) :
    swigluMulStepKernel.bind [(`M, .integer m), (`N, .integer n)] = .ok (swigluMulStepBound m n) := rfl

theorem fusedSwigluUnmaskedKernel_bind (m n : Nat) :
    fusedSwigluUnmaskedKernel.bind [(`M, .integer m), (`N, .integer n)] = .ok (fusedSwigluUnmaskedBound m n) := rfl

/-! ### `fastMath = some false` theorems -/

theorem vectorAddBound_fastMath (n : Nat) : (vectorAddBound n).fastMath = some false := rfl
theorem vectorAddCommutedBound_fastMath (n : Nat) : (vectorAddCommutedBound n).fastMath = some false := rfl
theorem vectorAddTiledBound_fastMath (n block : Nat) : (vectorAddTiledBound n block).fastMath = some false := rfl
theorem vectorAddTiledCommutedBound_fastMath (n block : Nat) : (vectorAddTiledCommutedBound n block).fastMath = some false := rfl
theorem vectorSubBound_fastMath (n : Nat) : (vectorSubBound n).fastMath = some false := rfl
theorem fusedSiLUBound_fastMath (n : Nat) : (fusedSiLUBound n).fastMath = some false := rfl
theorem siluGateBound_fastMath (n : Nat) : (siluGateBound n).fastMath = some false := rfl
theorem siluActivationBound_fastMath (n : Nat) : (siluActivationBound n).fastMath = some false := rfl
theorem siluResidualBound_fastMath (n : Nat) : (siluResidualBound n).fastMath = some false := rfl
theorem fusedSiLUNoResidualBound_fastMath (n : Nat) : (fusedSiLUNoResidualBound n).fastMath = some false := rfl
theorem fusedSwigluBound_fastMath (m n : Nat) : (fusedSwigluBound m n).fastMath = some false := rfl
theorem swigluSiluStepBound_fastMath (m n : Nat) : (swigluSiluStepBound m n).fastMath = some false := rfl
theorem swigluMulStepBound_fastMath (m n : Nat) : (swigluMulStepBound m n).fastMath = some false := rfl
theorem fusedSwigluUnmaskedBound_fastMath (m n : Nat) : (fusedSwigluUnmaskedBound m n).fastMath = some false := rfl

/-! ### Symbolic `accepted = true` proofs for all bound kernels -/

set_option maxRecDepth 32768

section AcceptedProofs
open private Context Context.prelude Context.expression Context.statement Context.iterator
    callAllowed fits directOK launchOK staticOK statementOK topAllocationOK placeOK valueOK
    argOK indexOK stmtCallsEmpty callsEmpty argCallsEmpty indexCallsEmpty optionsOK parametersOK
    from VeriTile.TileLang.DSL.Accepted
open private checkProcedure hasCopy from VeriTile.TileLang.DSL.Transfer

private theorem callAllowed_empty_fp32 (n : Nat) :
    callAllowed .tileLang Context.prelude [] `T.empty
      [.pos (.list [.integer n]), .pos (.ident `T.float32)] = true := rfl

private theorem callAllowed_empty_bf16 (n : Nat) :
    callAllowed .tileLang Context.prelude [] `T.empty
      [.pos (.list [.integer n]), .pos (.ident `T.bfloat16)] = true := rfl

private theorem fits_grid1 (v : Value) (t : Nat) :
    fits [.pos v, .keyword `threads (.integer t)] 1 [`threads] = true := rfl

private theorem tma_direct_of_no_copy (p : Program) (f : Procedure)
    (hm : p.mode = .tileLang) (hd : p.definition = .direct f)
    (hno : f.body.any hasCopy = false) :
    p.tmaSourcesAccepted = true := by
  unfold Program.tmaSourcesAccepted
  rw [hm, hd]
  simp [checkProcedure, hno]

theorem vectorAddBound_accepted (n : Nat) : (vectorAddBound n).accepted = true := by
  have htma : (vectorAddBound n).tmaSourcesAccepted = true := by
    apply tma_direct_of_no_copy _ _ rfl rfl; simp [vectorAddBody, hasCopy]
  have hnc : (vectorAddBound n).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have h1 : launchOK .tileLang []
      (.kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`i] vectorAddBody) = true := by
    simp only [launchOK, valueOK, argOK, List.all, Bool.and_true, List.length_singleton, fits_grid1,
      Bool.or_true]
    with_unfolding_all rfl
  unfold Program.accepted
  rw [htma, hnc]
  simp only [vectorAddBound, vectorAddKernel, optionsOK, parametersOK, directOK, staticOK, valueOK,
    argOK, callAllowed_empty_fp32, stmtCallsEmpty, callsEmpty, argCallsEmpty, List.takeWhile,
    List.length, List.drop, List.all, List.any, List.attach, List.attachWith, List.pmap,
    List.filterMap, List.flatMap, List.map, List.flatten, List.mapM, assignedNames,
    Bool.and_true, Bool.true_and, Bool.false_or, Bool.or_false, Bool.not_false, Id.run, Pure.pure,
    show sourceIdentifier `X = true from rfl, show sourceIdentifier `Y = true from rfl,
    show sourceIdentifier `Out = true from rfl, show sourceValueName `T.float32 = true from rfl, h1]
  with_unfolding_all rfl

theorem vectorAddCommutedBound_accepted (n : Nat) : (vectorAddCommutedBound n).accepted = true := by
  have htma : (vectorAddCommutedBound n).tmaSourcesAccepted = true := by
    apply tma_direct_of_no_copy _ _ rfl rfl; simp [vectorAddCommutedBody, hasCopy]
  have hnc : (vectorAddCommutedBound n).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have h1 : launchOK .tileLang []
      (.kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`i] vectorAddCommutedBody) = true := by
    simp only [launchOK, valueOK, argOK, List.all, Bool.and_true, List.length_singleton, fits_grid1,
      Bool.or_true]
    with_unfolding_all rfl
  unfold Program.accepted
  rw [htma, hnc]
  simp only [vectorAddCommutedBound, vectorAddCommutedKernel, optionsOK, parametersOK, directOK,
    staticOK, valueOK, argOK, callAllowed_empty_fp32, stmtCallsEmpty, callsEmpty, argCallsEmpty,
    List.takeWhile, List.length, List.drop, List.all, List.any, List.attach, List.attachWith,
    List.pmap, List.filterMap, List.flatMap, List.map, List.flatten, List.mapM, assignedNames,
    Bool.and_true, Bool.true_and, Bool.false_or, Bool.or_false, Bool.not_false, Id.run, Pure.pure,
    show sourceIdentifier `X = true from rfl, show sourceIdentifier `Y = true from rfl,
    show sourceIdentifier `Out = true from rfl, show sourceValueName `T.float32 = true from rfl, h1]
  with_unfolding_all rfl

theorem vectorSubBound_accepted (n : Nat) : (vectorSubBound n).accepted = true := by
  have htma : (vectorSubBound n).tmaSourcesAccepted = true := by
    apply tma_direct_of_no_copy _ _ rfl rfl; simp [vectorSubBody, hasCopy]
  have hnc : (vectorSubBound n).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have h1 : launchOK .tileLang []
      (.kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`i] vectorSubBody) = true := by
    simp only [launchOK, valueOK, argOK, List.all, Bool.and_true, List.length_singleton, fits_grid1,
      Bool.or_true]
    with_unfolding_all rfl
  unfold Program.accepted
  rw [htma, hnc]
  simp only [vectorSubBound, vectorSubKernel, optionsOK, parametersOK, directOK, staticOK, valueOK,
    argOK, callAllowed_empty_fp32, stmtCallsEmpty, callsEmpty, argCallsEmpty, List.takeWhile,
    List.length, List.drop, List.all, List.any, List.attach, List.attachWith, List.pmap,
    List.filterMap, List.flatMap, List.map, List.flatten, List.mapM, assignedNames,
    Bool.and_true, Bool.true_and, Bool.false_or, Bool.or_false, Bool.not_false, Id.run, Pure.pure,
    show sourceIdentifier `X = true from rfl, show sourceIdentifier `Y = true from rfl,
    show sourceIdentifier `Out = true from rfl, show sourceValueName `T.float32 = true from rfl, h1]
  with_unfolding_all rfl

private theorem vectorAddTiledBody_accepted (n block : Nat) (commuted : Bool) :
    launchOK .tileLang []
      (.kernel [.pos (.call `T.ceildiv [.pos (.integer n), .pos (.integer block)]),
        .keyword `threads (.integer 128)] [`bx] (vectorAddTiledBody block commuted)) = true := by
  have hgrid : valueOK .tileLang Context.expression []
      (.call `T.ceildiv [.pos (.integer n), .pos (.integer block)]) = true := by
    have hc : callAllowed .tileLang Context.expression [] `T.ceildiv
        [.pos (.integer n), .pos (.integer block)] = true := rfl
    simp [valueOK, argOK, hc]
  have halloc_s : callAllowed .tileLang Context.expression [] `T.alloc_shared
      [.pos (.list [.integer block]), .pos (.ident `T.float32)] = true := rfl
  have halloc_f : callAllowed .tileLang Context.expression [] `T.alloc_fragment
      [.pos (.list [.integer block]), .pos (.ident `T.float32)] = true := rfl
  have hcopy_x : callAllowed .tileLang Context.statement [] `T.copy
      [.pos (.index `X [.slice (some (.binary .mul (.ident `bx) (.integer block)))
        (some (.binary .mul (.binary .add (.ident `bx) (.integer 1)) (.integer block)))]),
       .pos (.ident `A_shared)] = true := rfl
  have hcopy_y : callAllowed .tileLang Context.statement [] `T.copy
      [.pos (.index `Y [.slice (some (.binary .mul (.ident `bx) (.integer block)))
        (some (.binary .mul (.binary .add (.ident `bx) (.integer 1)) (.integer block)))]),
       .pos (.ident `B_shared)] = true := rfl
  have hcopy_c1 : callAllowed .tileLang Context.statement [] `T.copy
      [.pos (.ident `C_local), .pos (.ident `C_shared)] = true := rfl
  have hcopy_c2 : callAllowed .tileLang Context.statement [] `T.copy
      [.pos (.ident `C_shared),
       .pos (.index `Out [.slice (some (.binary .mul (.ident `bx) (.integer block)))
        (some (.binary .mul (.binary .add (.ident `bx) (.integer 1)) (.integer block)))])] = true := rfl
  have hpar : callAllowed .tileLang Context.iterator [] `T.Parallel [.pos (.integer block)] = true := rfl
  have hloop : loopBinders `T.Parallel [.pos (.integer block)] = 1 := rfl
  cases commuted <;> (
    simp only [vectorAddTiledBody, launchOK, statementOK, topAllocationOK, placeOK, valueOK, argOK,
      indexOK, hgrid, halloc_s, halloc_f, hcopy_x, hcopy_y, hcopy_c1, hcopy_c2,
      hpar, hloop, List.length, List.all, List.attach, List.attachWith, List.pmap,
      Bool.and_true, Bool.true_and, Bool.false_or]
    with_unfolding_all rfl)

private theorem vectorAddTiledKernel_stmtEmpty (n block : Nat) (commuted : Bool) :
    stmtCallsEmpty
      (.kernel [.pos (.call `T.ceildiv [.pos (.integer n), .pos (.integer block)]),
        .keyword `threads (.integer 128)] [`bx] (vectorAddTiledBody block commuted)) = false := by
  cases commuted <;>
    simp [vectorAddTiledBody, stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty]

private theorem vectorAddTiledKernel_assigned (n block : Nat) (commuted : Bool) :
    assignedNames
      (.kernel [.pos (.call `T.ceildiv [.pos (.integer n), .pos (.integer block)]),
        .keyword `threads (.integer 128)] [`bx] (vectorAddTiledBody block commuted)) =
      [`bx, `A_shared, `B_shared, `C_local, `C_shared, `j] := by
  cases commuted <;> simp [vectorAddTiledBody, assignedNames]

theorem vectorAddTiledBound_accepted (n block : Nat) :
    (vectorAddTiledBound n block).accepted = true := by
  have htma : (vectorAddTiledBound n block).tmaSourcesAccepted = true := by
    apply tma_direct_of_no_copy _ _ rfl rfl
    simp [vectorAddTiledBody, hasCopy]
  have hnc : (vectorAddTiledBound n block).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have h1 := vectorAddTiledBody_accepted n block false
  have hno := vectorAddTiledKernel_stmtEmpty n block false
  have hasg := vectorAddTiledKernel_assigned n block false
  unfold Program.accepted
  rw [htma, hnc]
  simp only [vectorAddTiledBound, vectorAddTiledKernel, optionsOK, parametersOK, directOK, staticOK,
    valueOK, argOK, callAllowed_empty_fp32, h1, hno, hasg, stmtCallsEmpty, callsEmpty,
    argCallsEmpty, List.takeWhile, List.length, List.drop, List.all, List.any, List.attach,
    List.attachWith, List.pmap, List.filterMap, List.flatMap, List.map, List.flatten, List.mapM,
    assignedNames, Bool.and_true, Bool.true_and, Bool.or_false, Bool.not_false,
    Id.run, Pure.pure, show sourceIdentifier `X = true from rfl,
    show sourceIdentifier `Y = true from rfl, show sourceIdentifier `Out = true from rfl,
    show sourceValueName `T.float32 = true from rfl]
  with_unfolding_all rfl

theorem vectorAddTiledCommutedBound_accepted (n block : Nat) :
    (vectorAddTiledCommutedBound n block).accepted = true := by
  have htma : (vectorAddTiledCommutedBound n block).tmaSourcesAccepted = true := by
    apply tma_direct_of_no_copy _ _ rfl rfl
    simp [vectorAddTiledBody, hasCopy]
  have hnc : (vectorAddTiledCommutedBound n block).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have h1 := vectorAddTiledBody_accepted n block true
  have hno := vectorAddTiledKernel_stmtEmpty n block true
  have hasg := vectorAddTiledKernel_assigned n block true
  unfold Program.accepted
  rw [htma, hnc]
  simp only [vectorAddTiledCommutedBound, vectorAddTiledCommutedKernel, optionsOK, parametersOK,
    directOK, staticOK, valueOK, argOK, callAllowed_empty_fp32, h1, hno, hasg, stmtCallsEmpty,
    callsEmpty, argCallsEmpty, List.takeWhile, List.length, List.drop, List.all, List.any,
    List.attach, List.attachWith, List.pmap, List.filterMap, List.flatMap, List.map, List.flatten,
    List.mapM, assignedNames, Bool.and_true, Bool.true_and, Bool.or_false,
    Bool.not_false, Id.run, Pure.pure, show sourceIdentifier `X = true from rfl,
    show sourceIdentifier `Y = true from rfl, show sourceIdentifier `Out = true from rfl,
    show sourceValueName `T.float32 = true from rfl]
  with_unfolding_all rfl

theorem fusedSiLUBound_accepted (n : Nat) : (fusedSiLUBound n).accepted = true := by
  have htma : (fusedSiLUBound n).tmaSourcesAccepted = true := by
    apply tma_direct_of_no_copy _ _ rfl rfl; simp [fusedSiLUBody, hasCopy]
  have hnc : (fusedSiLUBound n).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have h1 : launchOK .tileLang []
      (.kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`i] fusedSiLUBody) = true := by
    simp only [launchOK, valueOK, argOK, List.all, Bool.and_true, List.length_singleton, fits_grid1,
      Bool.or_true]
    with_unfolding_all rfl
  unfold Program.accepted
  rw [htma, hnc]
  simp only [fusedSiLUBound, fusedSiLUKernel, optionsOK, parametersOK, directOK, staticOK, valueOK,
    argOK, callAllowed_empty_bf16, stmtCallsEmpty, callsEmpty, argCallsEmpty, List.takeWhile,
    List.length, List.drop, List.all, List.any, List.attach, List.attachWith, List.pmap,
    List.filterMap, List.flatMap, List.map, List.flatten, List.mapM, assignedNames,
    Bool.and_true, Bool.true_and, Bool.false_or, Bool.or_false, Bool.not_false, Id.run, Pure.pure,
    show sourceIdentifier `X = true from rfl, show sourceIdentifier `Gate = true from rfl,
    show sourceIdentifier `Residual = true from rfl, show sourceIdentifier `Consts = true from rfl,
    show sourceIdentifier `Out = true from rfl, show sourceValueName `T.float32 = true from rfl,
    show sourceValueName `T.bfloat16 = true from rfl, h1]
  with_unfolding_all rfl

theorem siluGateBound_accepted (n : Nat) : (siluGateBound n).accepted = true := by
  have htma : (siluGateBound n).tmaSourcesAccepted = true := by
    apply tma_direct_of_no_copy _ _ rfl rfl; simp [siluGateBody, hasCopy]
  have hnc : (siluGateBound n).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have h1 : launchOK .tileLang []
      (.kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`i] siluGateBody) = true := by
    simp only [launchOK, valueOK, argOK, List.all, Bool.and_true, List.length_singleton, fits_grid1,
      Bool.or_true]
    with_unfolding_all rfl
  unfold Program.accepted
  rw [htma, hnc]
  simp only [siluGateBound, siluGateKernel, optionsOK, parametersOK, directOK, staticOK, valueOK,
    argOK, callAllowed_empty_fp32, stmtCallsEmpty, callsEmpty, argCallsEmpty, List.takeWhile,
    List.length, List.drop, List.all, List.any, List.attach, List.attachWith, List.pmap,
    List.filterMap, List.flatMap, List.map, List.flatten, List.mapM, assignedNames,
    Bool.and_true, Bool.true_and, Bool.false_or, Bool.or_false, Bool.not_false, Id.run, Pure.pure,
    show sourceIdentifier `X = true from rfl, show sourceIdentifier `Gate = true from rfl,
    show sourceIdentifier `Z = true from rfl, show sourceValueName `T.float32 = true from rfl, h1]
  with_unfolding_all rfl

theorem siluActivationBound_accepted (n : Nat) : (siluActivationBound n).accepted = true := by
  have htma : (siluActivationBound n).tmaSourcesAccepted = true := by
    apply tma_direct_of_no_copy _ _ rfl rfl; simp [siluActivationBody, hasCopy]
  have hnc : (siluActivationBound n).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have h1 : launchOK .tileLang []
      (.kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`i] siluActivationBody) = true := by
    simp only [launchOK, valueOK, argOK, List.all, Bool.and_true, List.length_singleton, fits_grid1,
      Bool.or_true]
    with_unfolding_all rfl
  unfold Program.accepted
  rw [htma, hnc]
  simp only [siluActivationBound, siluActivationKernel, optionsOK, parametersOK, directOK, staticOK,
    valueOK, argOK, callAllowed_empty_fp32, stmtCallsEmpty, callsEmpty, argCallsEmpty,
    List.takeWhile, List.length, List.drop, List.all, List.any, List.attach, List.attachWith,
    List.pmap, List.filterMap, List.flatMap, List.map, List.flatten, List.mapM, assignedNames,
    Bool.and_true, Bool.true_and, Bool.false_or, Bool.or_false, Bool.not_false, Id.run, Pure.pure,
    show sourceIdentifier `Z = true from rfl, show sourceIdentifier `Consts = true from rfl,
    show sourceIdentifier `Silu = true from rfl, show sourceValueName `T.float32 = true from rfl, h1]
  with_unfolding_all rfl

theorem siluResidualBound_accepted (n : Nat) : (siluResidualBound n).accepted = true := by
  have htma : (siluResidualBound n).tmaSourcesAccepted = true := by
    apply tma_direct_of_no_copy _ _ rfl rfl; simp [siluResidualBody, hasCopy]
  have hnc : (siluResidualBound n).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have h1 : launchOK .tileLang []
      (.kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`i] siluResidualBody) = true := by
    simp only [launchOK, valueOK, argOK, List.all, Bool.and_true, List.length_singleton, fits_grid1,
      Bool.or_true]
    with_unfolding_all rfl
  unfold Program.accepted
  rw [htma, hnc]
  simp only [siluResidualBound, siluResidualKernel, optionsOK, parametersOK, directOK, staticOK,
    valueOK, argOK, callAllowed_empty_bf16, stmtCallsEmpty, callsEmpty, argCallsEmpty,
    List.takeWhile, List.length, List.drop, List.all, List.any, List.attach, List.attachWith,
    List.pmap, List.filterMap, List.flatMap, List.map, List.flatten, List.mapM, assignedNames,
    Bool.and_true, Bool.true_and, Bool.false_or, Bool.or_false, Bool.not_false, Id.run, Pure.pure,
    show sourceIdentifier `Silu = true from rfl, show sourceIdentifier `Residual = true from rfl,
    show sourceIdentifier `Out = true from rfl, show sourceValueName `T.float32 = true from rfl,
    show sourceValueName `T.bfloat16 = true from rfl, h1]
  with_unfolding_all rfl

theorem fusedSiLUNoResidualBound_accepted (n : Nat) :
    (fusedSiLUNoResidualBound n).accepted = true := by
  have htma : (fusedSiLUNoResidualBound n).tmaSourcesAccepted = true := by
    apply tma_direct_of_no_copy _ _ rfl rfl; simp [fusedSiLUNoResidualBody, hasCopy]
  have hnc : (fusedSiLUNoResidualBound n).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have h1 : launchOK .tileLang []
      (.kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`i] fusedSiLUNoResidualBody) = true := by
    simp only [launchOK, valueOK, argOK, List.all, Bool.and_true, List.length_singleton, fits_grid1,
      Bool.or_true]
    with_unfolding_all rfl
  unfold Program.accepted
  rw [htma, hnc]
  simp only [fusedSiLUNoResidualBound, fusedSiLUNoResidualKernel, optionsOK, parametersOK, directOK,
    staticOK, valueOK, argOK, callAllowed_empty_bf16, stmtCallsEmpty, callsEmpty, argCallsEmpty,
    List.takeWhile, List.length, List.drop, List.all, List.any, List.attach, List.attachWith,
    List.pmap, List.filterMap, List.flatMap, List.map, List.flatten, List.mapM, assignedNames,
    Bool.and_true, Bool.true_and, Bool.false_or, Bool.or_false, Bool.not_false, Id.run, Pure.pure,
    show sourceIdentifier `X = true from rfl, show sourceIdentifier `Gate = true from rfl,
    show sourceIdentifier `Residual = true from rfl, show sourceIdentifier `Consts = true from rfl,
    show sourceIdentifier `Out = true from rfl, show sourceValueName `T.float32 = true from rfl,
    show sourceValueName `T.bfloat16 = true from rfl, h1]
  with_unfolding_all rfl

private theorem callAllowed_ite3 (a b c : Value) :
    callAllowed .tileLang Context.expression [] `T.if_then_else [.pos a, .pos b, .pos c] = true := rfl

private theorem valueOK_cond_lt (n : Nat) :
    valueOK .tileLang Context.expression [] (.binary .lt (.ident `i) (.integer n)) = true := by
  simp [valueOK]; decide

theorem fusedSwigluBound_accepted (m n : Nat) : (fusedSwigluBound m n).accepted = true := by
  have htma : (fusedSwigluBound m n).tmaSourcesAccepted = true := by
    apply tma_direct_of_no_copy _ _ rfl rfl; simp [fusedSwigluBody, hasCopy]
  have hnc : (fusedSwigluBound m n).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have h1 : launchOK .tileLang []
      (.kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i] (fusedSwigluBody n)) = true := by
    simp only [fusedSwigluBody, launchOK, statementOK, topAllocationOK, placeOK, valueOK, argOK,
      callAllowed_ite3, valueOK_cond_lt, List.length, List.all, List.attach,
      List.attachWith, List.pmap, Bool.and_true, Bool.true_and]
    with_unfolding_all rfl
  have hno : stmtCallsEmpty
      (.kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i] (fusedSwigluBody n)) = false := by
    simp [fusedSwigluBody, sigmoidExpr, stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty]
  have hasg : assignedNames
      (.kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i] (fusedSwigluBody n)) =
      [`i, `sil_bf16, `x, `y, `sig] := by
    simp [fusedSwigluBody, assignedNames]
  unfold Program.accepted
  rw [htma, hnc]
  simp only [fusedSwigluBound, fusedSwigluKernel, optionsOK, parametersOK, directOK, staticOK,
    valueOK, argOK, callAllowed_empty_bf16, h1, hno, hasg, stmtCallsEmpty, callsEmpty,
    argCallsEmpty, List.takeWhile, List.length, List.drop, List.all, List.any, List.attach,
    List.attachWith, List.pmap, List.filterMap, List.flatMap, List.map, List.flatten, List.mapM,
    assignedNames, Bool.and_true, Bool.true_and, Bool.or_false, Bool.not_false,
    Id.run, Pure.pure, show sourceIdentifier `X = true from rfl,
    show sourceIdentifier `Y = true from rfl, show sourceIdentifier `Consts = true from rfl,
    show sourceIdentifier `Out = true from rfl, show sourceValueName `T.float32 = true from rfl,
    show sourceValueName `T.bfloat16 = true from rfl]
  with_unfolding_all rfl

theorem swigluSiluStepBound_accepted (m n : Nat) : (swigluSiluStepBound m n).accepted = true := by
  have htma : (swigluSiluStepBound m n).tmaSourcesAccepted = true := by
    apply tma_direct_of_no_copy _ _ rfl rfl; simp [swigluSiluStepBody, hasCopy]
  have hnc : (swigluSiluStepBound m n).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have h1 : launchOK .tileLang []
      (.kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i] (swigluSiluStepBody n)) = true := by
    simp only [swigluSiluStepBody, launchOK, statementOK, topAllocationOK, placeOK, valueOK, argOK,
      callAllowed_ite3, valueOK_cond_lt, List.length, List.all, List.attach,
      List.attachWith, List.pmap, Bool.and_true, Bool.true_and]
    with_unfolding_all rfl
  have hno : stmtCallsEmpty
      (.kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i] (swigluSiluStepBody n)) = false := by
    simp [swigluSiluStepBody, sigmoidExpr, stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty]
  have hasg : assignedNames
      (.kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i] (swigluSiluStepBody n)) =
      [`i, `x, `sig] := by
    simp [swigluSiluStepBody, assignedNames]
  unfold Program.accepted
  rw [htma, hnc]
  simp only [swigluSiluStepBound, swigluSiluStepKernel, optionsOK, parametersOK, directOK, staticOK,
    valueOK, argOK, callAllowed_empty_bf16, h1, hno, hasg, stmtCallsEmpty, callsEmpty,
    argCallsEmpty, List.takeWhile, List.length, List.drop, List.all, List.any, List.attach,
    List.attachWith, List.pmap, List.filterMap, List.flatMap, List.map, List.flatten, List.mapM,
    assignedNames, Bool.and_true, Bool.true_and, Bool.or_false, Bool.not_false,
    Id.run, Pure.pure, show sourceIdentifier `X = true from rfl,
    show sourceIdentifier `Consts = true from rfl, show sourceIdentifier `S = true from rfl,
    show sourceValueName `T.float32 = true from rfl, show sourceValueName `T.bfloat16 = true from rfl]
  with_unfolding_all rfl

theorem swigluMulStepBound_accepted (m n : Nat) : (swigluMulStepBound m n).accepted = true := by
  have htma : (swigluMulStepBound m n).tmaSourcesAccepted = true := by
    apply tma_direct_of_no_copy _ _ rfl rfl; simp [swigluMulStepBody, hasCopy]
  have hnc : (swigluMulStepBound m n).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have h1 : launchOK .tileLang []
      (.kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i] (swigluMulStepBody n)) = true := by
    simp only [swigluMulStepBody, launchOK, statementOK, topAllocationOK, placeOK, valueOK, argOK,
      callAllowed_ite3, valueOK_cond_lt, List.length, List.all, List.attach,
      List.attachWith, List.pmap, Bool.and_true, Bool.true_and]
    with_unfolding_all rfl
  have hno : stmtCallsEmpty
      (.kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i] (swigluMulStepBody n)) = false := by
    simp [swigluMulStepBody, stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty]
  have hasg : assignedNames
      (.kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i] (swigluMulStepBody n)) =
      [`i, `z, `y] := by
    simp [swigluMulStepBody, assignedNames]
  unfold Program.accepted
  rw [htma, hnc]
  simp only [swigluMulStepBound, swigluMulStepKernel, optionsOK, parametersOK, directOK, staticOK,
    valueOK, argOK, callAllowed_empty_bf16, h1, hno, hasg, stmtCallsEmpty, callsEmpty,
    argCallsEmpty, List.takeWhile, List.length, List.drop, List.all, List.any, List.attach,
    List.attachWith, List.pmap, List.filterMap, List.flatMap, List.map, List.flatten, List.mapM,
    assignedNames, Bool.and_true, Bool.true_and, Bool.or_false, Bool.not_false,
    Id.run, Pure.pure, show sourceIdentifier `S = true from rfl,
    show sourceIdentifier `Y = true from rfl, show sourceIdentifier `Out = true from rfl,
    show sourceValueName `T.float32 = true from rfl, show sourceValueName `T.bfloat16 = true from rfl]
  with_unfolding_all rfl

theorem fusedSwigluUnmaskedBound_accepted (m n : Nat) :
    (fusedSwigluUnmaskedBound m n).accepted = true := by
  have htma : (fusedSwigluUnmaskedBound m n).tmaSourcesAccepted = true := by
    apply tma_direct_of_no_copy _ _ rfl rfl; simp [fusedSwigluUnmaskedBody, hasCopy]
  have hnc : (fusedSwigluUnmaskedBound m n).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have h1 : launchOK .tileLang []
      (.kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i] (fusedSwigluUnmaskedBody n)) = true := by
    simp only [fusedSwigluUnmaskedBody, launchOK, statementOK, topAllocationOK, placeOK, valueOK,
      argOK, callAllowed_ite3, valueOK_cond_lt, List.length, List.all,
      List.attach, List.attachWith, List.pmap, Bool.and_true, Bool.true_and]
    with_unfolding_all rfl
  have hno : stmtCallsEmpty
      (.kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i] (fusedSwigluUnmaskedBody n)) = false := by
    simp [fusedSwigluUnmaskedBody, sigmoidExpr, stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty]
  have hasg : assignedNames
      (.kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i] (fusedSwigluUnmaskedBody n)) =
      [`i, `sil_bf16, `x, `y, `sig] := by
    simp [fusedSwigluUnmaskedBody, assignedNames]
  unfold Program.accepted
  rw [htma, hnc]
  simp only [fusedSwigluUnmaskedBound, fusedSwigluUnmaskedKernel, optionsOK, parametersOK, directOK,
    staticOK, valueOK, argOK, callAllowed_empty_bf16, h1, hno, hasg, stmtCallsEmpty, callsEmpty,
    argCallsEmpty, List.takeWhile, List.length, List.drop, List.all, List.any, List.attach,
    List.attachWith, List.pmap, List.filterMap, List.flatMap, List.map, List.flatten, List.mapM,
    assignedNames, Bool.and_true, Bool.true_and, Bool.or_false, Bool.not_false,
    Id.run, Pure.pure, show sourceIdentifier `X = true from rfl,
    show sourceIdentifier `Y = true from rfl, show sourceIdentifier `Consts = true from rfl,
    show sourceIdentifier `Out = true from rfl, show sourceValueName `T.float32 = true from rfl,
    show sourceValueName `T.bfloat16 = true from rfl]
  with_unfolding_all rfl

end AcceptedProofs

/-! ### A3.6 `tileOps` and A3.5 `loops` checks for tiled VectorAdd -/

private theorem tileOp_copy (src dst : Value) :
    Statement.tileOp (.invoke `T.copy [.pos src, .pos dst]) =
      .ok ⟨`T.copy, [(`src, some src), (`dst, some dst)]⟩ := rfl

private theorem loopForm_parallel (block : Nat) (body : List Statement) :
    Statement.loopForm (.loop [`j] `T.Parallel [.pos (.integer block)] body) =
      .ok ⟨.parallel, [⟨`j, .integer 0, .integer block, .integer 1⟩], body⟩ := rfl

theorem vectorAddTiledBound_tileOps (n block : Nat) :
    (vectorAddTiledBound n block).tileOps =
      let sl : Index :=
        .slice
          (some (.binary .mul (.ident `bx) (.integer block)))
          (some (.binary .mul (.binary .add (.ident `bx) (.integer 1)) (.integer block)))
      .ok [
        ⟨`T.copy, [(`src, some (.index `X [sl])), (`dst, some (.ident `A_shared))]⟩,
        ⟨`T.copy, [(`src, some (.index `Y [sl])), (`dst, some (.ident `B_shared))]⟩,
        ⟨`T.copy, [(`src, some (.ident `C_local)), (`dst, some (.ident `C_shared))]⟩,
        ⟨`T.copy, [(`src, some (.ident `C_shared)), (`dst, some (.index `Out [sl]))]⟩
      ] := by
  unfold Program.tileOps
  rw [vectorAddTiledBound_accepted n block]
  simp [vectorAddTiledBound, vectorAddTiledKernel, vectorAddTiledBody, Statement.tileOps,
    tileSignature?, tileOp_copy]
  rfl

theorem vectorAddTiledCommutedBound_tileOps (n block : Nat) :
    (vectorAddTiledCommutedBound n block).tileOps =
      let sl : Index :=
        .slice
          (some (.binary .mul (.ident `bx) (.integer block)))
          (some (.binary .mul (.binary .add (.ident `bx) (.integer 1)) (.integer block)))
      .ok [
        ⟨`T.copy, [(`src, some (.index `X [sl])), (`dst, some (.ident `A_shared))]⟩,
        ⟨`T.copy, [(`src, some (.index `Y [sl])), (`dst, some (.ident `B_shared))]⟩,
        ⟨`T.copy, [(`src, some (.ident `C_local)), (`dst, some (.ident `C_shared))]⟩,
        ⟨`T.copy, [(`src, some (.ident `C_shared)), (`dst, some (.index `Out [sl]))]⟩
      ] := by
  unfold Program.tileOps
  rw [vectorAddTiledCommutedBound_accepted n block]
  simp [vectorAddTiledCommutedBound, vectorAddTiledCommutedKernel, vectorAddTiledBody,
    Statement.tileOps, tileSignature?, tileOp_copy]
  rfl

def vectorAddTiledParallelHook (block : Nat) (commuted : Bool := false) : ParallelObligation :=
  let sumExpr : Value :=
    if commuted then
      .binary .add (.index `B_shared [.atIndex (.ident `j)]) (.index `A_shared [.atIndex (.ident `j)])
    else
      .binary .add (.index `A_shared [.atIndex (.ident `j)]) (.index `B_shared [.atIndex (.ident `j)])
  ⟨[⟨`j, .integer 0, .integer block, .integer 1⟩],
   [.assign (.index `C_local [.atIndex (.ident `j)]) sumExpr]⟩

theorem vectorAddTiledBound_loops (n block : Nat) :
    ((vectorAddTiledBound n block).loops.map fun ls => ls.map (·.parallelObligation?)) =
      .ok [some (vectorAddTiledParallelHook block false)] := by
  unfold Program.loops
  rw [vectorAddTiledBound_accepted n block]
  simp [vectorAddTiledBound, vectorAddTiledKernel, vectorAddTiledBody, Statement.loops,
    loopForm_parallel, LoopForm.parallelObligation?, vectorAddTiledParallelHook]
  rfl

theorem vectorAddTiledCommutedBound_loops (n block : Nat) :
    ((vectorAddTiledCommutedBound n block).loops.map fun ls => ls.map (·.parallelObligation?)) =
      .ok [some (vectorAddTiledParallelHook block true)] := by
  unfold Program.loops
  rw [vectorAddTiledCommutedBound_accepted n block]
  simp [vectorAddTiledCommutedBound, vectorAddTiledCommutedKernel, vectorAddTiledBody,
    Statement.loops, loopForm_parallel, LoopForm.parallelObligation?, vectorAddTiledParallelHook]
  rfl

/-! ### Top-level `#guard` checks and trust audit -/

#guard vectorAddKernel.accepted
#guard vectorAddCommutedKernel.accepted
#guard vectorAddTiledKernel.accepted
#guard vectorAddTiledCommutedKernel.accepted
#guard vectorSubKernel.accepted
#guard fusedSiLUKernel.accepted
#guard siluGateKernel.accepted
#guard siluActivationKernel.accepted
#guard siluResidualKernel.accepted
#guard fusedSiLUNoResidualKernel.accepted
#guard fusedSwigluKernel.accepted
#guard swigluSiluStepKernel.accepted
#guard swigluMulStepKernel.accepted
#guard fusedSwigluUnmaskedKernel.accepted

#guard vectorAddKernel.fastMath == some false
#guard vectorAddCommutedKernel.fastMath == some false
#guard vectorAddTiledKernel.fastMath == some false
#guard vectorAddTiledCommutedKernel.fastMath == some false
#guard vectorSubKernel.fastMath == some false
#guard fusedSiLUKernel.fastMath == some false
#guard siluGateKernel.fastMath == some false
#guard siluActivationKernel.fastMath == some false
#guard siluResidualKernel.fastMath == some false
#guard fusedSiLUNoResidualKernel.fastMath == some false
#guard fusedSwigluKernel.fastMath == some false
#guard swigluSiluStepKernel.fastMath == some false
#guard swigluMulStepKernel.fastMath == some false
#guard fusedSwigluUnmaskedKernel.fastMath == some false

#guard ((vectorAddBound 4).tileOps.map List.length).toOption == some 0
#guard ((fusedSiLUBound 4).tileOps.map List.length).toOption == some 0
#guard ((fusedSwigluBound 4 3).tileOps.map List.length).toOption == some 0
#guard ((vectorAddTiledBound 16 4).tileOps.map List.length).toOption == some 4
#guard ((vectorAddTiledCommutedBound 16 4).tileOps.map List.length).toOption == some 4

#axiomsClean vectorAddKernel_bind
#axiomsClean vectorAddCommutedKernel_bind
#axiomsClean vectorAddTiledKernel_bind
#axiomsClean vectorAddTiledCommutedKernel_bind
#axiomsClean vectorSubKernel_bind
#axiomsClean fusedSiLUKernel_bind
#axiomsClean siluGateKernel_bind
#axiomsClean siluActivationKernel_bind
#axiomsClean siluResidualKernel_bind
#axiomsClean fusedSiLUNoResidualKernel_bind
#axiomsClean fusedSwigluKernel_bind
#axiomsClean swigluSiluStepKernel_bind
#axiomsClean swigluMulStepKernel_bind
#axiomsClean fusedSwigluUnmaskedKernel_bind

#axiomsClean vectorAddBound_accepted
#axiomsClean vectorAddCommutedBound_accepted
#axiomsClean vectorAddTiledBound_accepted
#axiomsClean vectorAddTiledCommutedBound_accepted
#axiomsClean vectorSubBound_accepted
#axiomsClean fusedSiLUBound_accepted
#axiomsClean siluGateBound_accepted
#axiomsClean siluActivationBound_accepted
#axiomsClean siluResidualBound_accepted
#axiomsClean fusedSiLUNoResidualBound_accepted
#axiomsClean fusedSwigluBound_accepted
#axiomsClean swigluSiluStepBound_accepted
#axiomsClean swigluMulStepBound_accepted
#axiomsClean fusedSwigluUnmaskedBound_accepted

#axiomsClean vectorAddTiledBound_tileOps
#axiomsClean vectorAddTiledCommutedBound_tileOps
#axiomsClean vectorAddTiledBound_loops
#axiomsClean vectorAddTiledCommutedBound_loops

#print_trust_assumptions vectorAddBound_accepted
#print_trust_assumptions vectorAddTiledBound_tileOps
#print_trust_assumptions fusedSiLUBound_accepted
#print_trust_assumptions fusedSwigluBound_accepted

end VeriTile.Bench.TileLang.Examples.Elementwise
