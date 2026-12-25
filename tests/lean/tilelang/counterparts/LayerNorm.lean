-- Source: tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc examples/norm/layernorm.py:6-58,61-130
-- Licence: MIT
-- Changes: transcribed to Lean; pinned texts kept as source strings where the TileLang parser refuses them, with controls that change only the named constructs
import VeriTile.TileLang
import VeriTile.Meta.StatementAudit

/-! UNSIGNED (#2687, matched batch 3). Check the two pinned TileLang LayerNorm
factories at the census pin, `_layernorm_fwd` and `_layernorm_bwd` of
`examples/norm/layernorm.py`. `scripts/test_tilelang_counterparts3.py` compares
each pinned text here with the AST of the verified upstream blob, and each
derived text with its pinned text after the listed replacements. A refusal is a
front-end diagnostic for the pinned text. A control is not upstream source and
carries no claim about the kernel; it only locates the refusal. Each `Keep`
text restores one named construct in the control and is refused, so each
construct is refused on its own. The front end admits neither pinned text, so
no final-memory theorem is stated. No numerical, GPU or cross-language claim,
and no Triton counterpart is asserted to be equivalent. -/
namespace VeriTile.Bench.TileLangCounterparts.Batch3
open Lean VeriTile.TileLang
set_option maxHeartbeats 16000000
set_option maxRecDepth 16384

/-- The parser's diagnostic for a quoted source, or `none` when it parses. -/
def parseError (env : Environment) (src : String) : Option String :=
  match Parser.runParserCategory env `term src with
  | .ok _ => none
  | .error e => some e

/-- Fail unless the parser refuses `src` with exactly `expected`. -/
def expectRefusal (src expected : String) : Elab.Command.CommandElabM Unit := do
  let got := parseError (← getEnv) src
  unless got == some expected do throwError "expected the refusal {expected}, got {got}"

/-! ### Forward factory (fast_layernorm, fused_layernorm_triton, layer_norm_fwd, layer_norm_liger, layer_norm_ops, layer_norm_triton, layer_norm_welfold, layernorm_fwd_triton)
`examples/norm/layernorm.py:6-58`. One parser refusal and two admission
refusals.
- Parser: `out_idx=[-3, -2, -1]` counts from the end of the parameter list,
  and the parser takes only non-negative numerals. With the same outputs as
  absolute positions, `out_idx=[3, 4, 5]` for six parameters, the text parses.
- Admission: the expression calls `T.Cast` and `T.float32` are outside the
  admitted call set. The control replaces each, and `T.rsqrt`, by its
  parenthesized operand (dropping the dtype operand of `T.Cast`) and is
  admitted. Restoring `T.Cast` or `T.float32` is refused; restoring `T.rsqrt`,
  admitted since #2782, is admitted (`fwdKeepRsqrt`). -/

def fwdPinned : String := r#"tilelang {
  @tilelang.jit(out_idx=[-3, -2, -1]) def _layernorm_fwd(N, D, eps=1e-5, blk_m=1, threads=256, in_dtype="bfloat16", out_dtype="bfloat16"): {
    accum_dtype = "float";
    @T.prim_func def main(X: T.Tensor((N, D), in_dtype), gamma: T.Tensor((D,), in_dtype), beta: T.Tensor((D,), in_dtype), Y: T.Tensor((N, D), out_dtype), Mean: T.Tensor((N,), accum_dtype), Rstd: T.Tensor((N,), accum_dtype)): {
      with T.Kernel(T.ceildiv(N, blk_m), threads=threads) as bx: {
        X_smem = T.alloc_shared((blk_m, D), in_dtype);
        G_smem = T.alloc_shared((D,), in_dtype);
        B_smem = T.alloc_shared((D,), in_dtype);
        X_local = T.alloc_fragment((blk_m, D), accum_dtype);
        X_sq_local = T.alloc_fragment((blk_m, D), accum_dtype);
        sum_row = T.alloc_fragment((blk_m,), accum_dtype);
        sumsq_row = T.alloc_fragment((blk_m,), accum_dtype);
        mean_row = T.alloc_fragment((blk_m,), accum_dtype);
        rstd_row = T.alloc_fragment((blk_m,), accum_dtype);
        T.copy(X[bx * blk_m, 0], X_smem);
        T.copy(gamma, G_smem);
        T.copy(beta, B_smem);
        for i, j in T.Parallel(blk_m, D): {
          X_local[i, j] = T.Cast(accum_dtype, X_smem[i, j])
        };
        for i, j in T.Parallel(blk_m, D): {
          X_sq_local[i, j] = X_local[i, j] * X_local[i, j]
        };
        T.reduce_sum(X_local, sum_row, dim=1);
        T.reduce_sum(X_sq_local, sumsq_row, dim=1);
        inv_D = T.float32(1.0) / T.Cast(accum_dtype, D);
        for i in T.Parallel(blk_m): {
          mean_row[i] = sum_row[i] * inv_D;
          rstd_row[i] = T.rsqrt(sumsq_row[i] * inv_D - mean_row[i] * mean_row[i] + T.Cast(accum_dtype, eps));
          Mean[bx * blk_m + i] = mean_row[i];
          Rstd[bx * blk_m + i] = rstd_row[i]
        };
        for i, j in T.Parallel(blk_m, D): {
          norm = (X_local[i, j] - mean_row[i]) * rstd_row[i];
          X_smem[i, j] = T.Cast(out_dtype, norm * T.Cast(accum_dtype, G_smem[j]) + T.Cast(accum_dtype, B_smem[j]))
        };
        T.copy(X_smem, Y[bx * blk_m, 0])
      }
    };
    return main
  }
}"#

run_cmd expectRefusal fwdPinned "<input>:2:25: expected numeral"

def fwdAbsolute : Program := tilelang {
  @tilelang.jit(out_idx=[3, 4, 5]) def _layernorm_fwd(N, D, eps=1e-5, blk_m=1, threads=256, in_dtype="bfloat16", out_dtype="bfloat16"): {
    accum_dtype = "float";
    @T.prim_func def main(X: T.Tensor((N, D), in_dtype), gamma: T.Tensor((D,), in_dtype), beta: T.Tensor((D,), in_dtype), Y: T.Tensor((N, D), out_dtype), Mean: T.Tensor((N,), accum_dtype), Rstd: T.Tensor((N,), accum_dtype)): {
      with T.Kernel(T.ceildiv(N, blk_m), threads=threads) as bx: {
        X_smem = T.alloc_shared((blk_m, D), in_dtype);
        G_smem = T.alloc_shared((D,), in_dtype);
        B_smem = T.alloc_shared((D,), in_dtype);
        X_local = T.alloc_fragment((blk_m, D), accum_dtype);
        X_sq_local = T.alloc_fragment((blk_m, D), accum_dtype);
        sum_row = T.alloc_fragment((blk_m,), accum_dtype);
        sumsq_row = T.alloc_fragment((blk_m,), accum_dtype);
        mean_row = T.alloc_fragment((blk_m,), accum_dtype);
        rstd_row = T.alloc_fragment((blk_m,), accum_dtype);
        T.copy(X[bx * blk_m, 0], X_smem);
        T.copy(gamma, G_smem);
        T.copy(beta, B_smem);
        for i, j in T.Parallel(blk_m, D): {
          X_local[i, j] = T.Cast(accum_dtype, X_smem[i, j])
        };
        for i, j in T.Parallel(blk_m, D): {
          X_sq_local[i, j] = X_local[i, j] * X_local[i, j]
        };
        T.reduce_sum(X_local, sum_row, dim=1);
        T.reduce_sum(X_sq_local, sumsq_row, dim=1);
        inv_D = T.float32(1.0) / T.Cast(accum_dtype, D);
        for i in T.Parallel(blk_m): {
          mean_row[i] = sum_row[i] * inv_D;
          rstd_row[i] = T.rsqrt(sumsq_row[i] * inv_D - mean_row[i] * mean_row[i] + T.Cast(accum_dtype, eps));
          Mean[bx * blk_m + i] = mean_row[i];
          Rstd[bx * blk_m + i] = rstd_row[i]
        };
        for i, j in T.Parallel(blk_m, D): {
          norm = (X_local[i, j] - mean_row[i]) * rstd_row[i];
          X_smem[i, j] = T.Cast(out_dtype, norm * T.Cast(accum_dtype, G_smem[j]) + T.Cast(accum_dtype, B_smem[j]))
        };
        T.copy(X_smem, Y[bx * blk_m, 0])
      }
    };
    return main
  }
}

theorem fwdAbsolute_refused : fwdAbsolute.accepted = false := by decide +kernel

def fwdKeepCast : Program := tilelang {
  @tilelang.jit(out_idx=[3, 4, 5]) def _layernorm_fwd(N, D, eps=1e-5, blk_m=1, threads=256, in_dtype="bfloat16", out_dtype="bfloat16"): {
    accum_dtype = "float";
    @T.prim_func def main(X: T.Tensor((N, D), in_dtype), gamma: T.Tensor((D,), in_dtype), beta: T.Tensor((D,), in_dtype), Y: T.Tensor((N, D), out_dtype), Mean: T.Tensor((N,), accum_dtype), Rstd: T.Tensor((N,), accum_dtype)): {
      with T.Kernel(T.ceildiv(N, blk_m), threads=threads) as bx: {
        X_smem = T.alloc_shared((blk_m, D), in_dtype);
        G_smem = T.alloc_shared((D,), in_dtype);
        B_smem = T.alloc_shared((D,), in_dtype);
        X_local = T.alloc_fragment((blk_m, D), accum_dtype);
        X_sq_local = T.alloc_fragment((blk_m, D), accum_dtype);
        sum_row = T.alloc_fragment((blk_m,), accum_dtype);
        sumsq_row = T.alloc_fragment((blk_m,), accum_dtype);
        mean_row = T.alloc_fragment((blk_m,), accum_dtype);
        rstd_row = T.alloc_fragment((blk_m,), accum_dtype);
        T.copy(X[bx * blk_m, 0], X_smem);
        T.copy(gamma, G_smem);
        T.copy(beta, B_smem);
        for i, j in T.Parallel(blk_m, D): {
          X_local[i, j] = T.Cast(accum_dtype, X_smem[i, j])
        };
        for i, j in T.Parallel(blk_m, D): {
          X_sq_local[i, j] = X_local[i, j] * X_local[i, j]
        };
        T.reduce_sum(X_local, sum_row, dim=1);
        T.reduce_sum(X_sq_local, sumsq_row, dim=1);
        inv_D = (1.0) / T.Cast(accum_dtype, D);
        for i in T.Parallel(blk_m): {
          mean_row[i] = sum_row[i] * inv_D;
          rstd_row[i] = (sumsq_row[i] * inv_D - mean_row[i] * mean_row[i] + T.Cast(accum_dtype, eps));
          Mean[bx * blk_m + i] = mean_row[i];
          Rstd[bx * blk_m + i] = rstd_row[i]
        };
        for i, j in T.Parallel(blk_m, D): {
          norm = (X_local[i, j] - mean_row[i]) * rstd_row[i];
          X_smem[i, j] = T.Cast(out_dtype, norm * T.Cast(accum_dtype, G_smem[j]) + T.Cast(accum_dtype, B_smem[j]))
        };
        T.copy(X_smem, Y[bx * blk_m, 0])
      }
    };
    return main
  }
}

theorem fwdKeepCast_refused : fwdKeepCast.accepted = false := by decide +kernel

def fwdKeepRsqrt : Program := tilelang {
  @tilelang.jit(out_idx=[3, 4, 5]) def _layernorm_fwd(N, D, eps=1e-5, blk_m=1, threads=256, in_dtype="bfloat16", out_dtype="bfloat16"): {
    accum_dtype = "float";
    @T.prim_func def main(X: T.Tensor((N, D), in_dtype), gamma: T.Tensor((D,), in_dtype), beta: T.Tensor((D,), in_dtype), Y: T.Tensor((N, D), out_dtype), Mean: T.Tensor((N,), accum_dtype), Rstd: T.Tensor((N,), accum_dtype)): {
      with T.Kernel(T.ceildiv(N, blk_m), threads=threads) as bx: {
        X_smem = T.alloc_shared((blk_m, D), in_dtype);
        G_smem = T.alloc_shared((D,), in_dtype);
        B_smem = T.alloc_shared((D,), in_dtype);
        X_local = T.alloc_fragment((blk_m, D), accum_dtype);
        X_sq_local = T.alloc_fragment((blk_m, D), accum_dtype);
        sum_row = T.alloc_fragment((blk_m,), accum_dtype);
        sumsq_row = T.alloc_fragment((blk_m,), accum_dtype);
        mean_row = T.alloc_fragment((blk_m,), accum_dtype);
        rstd_row = T.alloc_fragment((blk_m,), accum_dtype);
        T.copy(X[bx * blk_m, 0], X_smem);
        T.copy(gamma, G_smem);
        T.copy(beta, B_smem);
        for i, j in T.Parallel(blk_m, D): {
          X_local[i, j] = (X_smem[i, j])
        };
        for i, j in T.Parallel(blk_m, D): {
          X_sq_local[i, j] = X_local[i, j] * X_local[i, j]
        };
        T.reduce_sum(X_local, sum_row, dim=1);
        T.reduce_sum(X_sq_local, sumsq_row, dim=1);
        inv_D = (1.0) / (D);
        for i in T.Parallel(blk_m): {
          mean_row[i] = sum_row[i] * inv_D;
          rstd_row[i] = T.rsqrt(sumsq_row[i] * inv_D - mean_row[i] * mean_row[i] + (eps));
          Mean[bx * blk_m + i] = mean_row[i];
          Rstd[bx * blk_m + i] = rstd_row[i]
        };
        for i, j in T.Parallel(blk_m, D): {
          norm = (X_local[i, j] - mean_row[i]) * rstd_row[i];
          X_smem[i, j] = (norm * (G_smem[j]) + (B_smem[j]))
        };
        T.copy(X_smem, Y[bx * blk_m, 0])
      }
    };
    return main
  }
}

theorem fwdKeepRsqrt_accepted : fwdKeepRsqrt.accepted = true := by decide +kernel
#axiomsClean fwdKeepRsqrt_accepted

def fwdKeepFloat32 : Program := tilelang {
  @tilelang.jit(out_idx=[3, 4, 5]) def _layernorm_fwd(N, D, eps=1e-5, blk_m=1, threads=256, in_dtype="bfloat16", out_dtype="bfloat16"): {
    accum_dtype = "float";
    @T.prim_func def main(X: T.Tensor((N, D), in_dtype), gamma: T.Tensor((D,), in_dtype), beta: T.Tensor((D,), in_dtype), Y: T.Tensor((N, D), out_dtype), Mean: T.Tensor((N,), accum_dtype), Rstd: T.Tensor((N,), accum_dtype)): {
      with T.Kernel(T.ceildiv(N, blk_m), threads=threads) as bx: {
        X_smem = T.alloc_shared((blk_m, D), in_dtype);
        G_smem = T.alloc_shared((D,), in_dtype);
        B_smem = T.alloc_shared((D,), in_dtype);
        X_local = T.alloc_fragment((blk_m, D), accum_dtype);
        X_sq_local = T.alloc_fragment((blk_m, D), accum_dtype);
        sum_row = T.alloc_fragment((blk_m,), accum_dtype);
        sumsq_row = T.alloc_fragment((blk_m,), accum_dtype);
        mean_row = T.alloc_fragment((blk_m,), accum_dtype);
        rstd_row = T.alloc_fragment((blk_m,), accum_dtype);
        T.copy(X[bx * blk_m, 0], X_smem);
        T.copy(gamma, G_smem);
        T.copy(beta, B_smem);
        for i, j in T.Parallel(blk_m, D): {
          X_local[i, j] = (X_smem[i, j])
        };
        for i, j in T.Parallel(blk_m, D): {
          X_sq_local[i, j] = X_local[i, j] * X_local[i, j]
        };
        T.reduce_sum(X_local, sum_row, dim=1);
        T.reduce_sum(X_sq_local, sumsq_row, dim=1);
        inv_D = T.float32(1.0) / (D);
        for i in T.Parallel(blk_m): {
          mean_row[i] = sum_row[i] * inv_D;
          rstd_row[i] = (sumsq_row[i] * inv_D - mean_row[i] * mean_row[i] + (eps));
          Mean[bx * blk_m + i] = mean_row[i];
          Rstd[bx * blk_m + i] = rstd_row[i]
        };
        for i, j in T.Parallel(blk_m, D): {
          norm = (X_local[i, j] - mean_row[i]) * rstd_row[i];
          X_smem[i, j] = (norm * (G_smem[j]) + (B_smem[j]))
        };
        T.copy(X_smem, Y[bx * blk_m, 0])
      }
    };
    return main
  }
}

theorem fwdKeepFloat32_refused : fwdKeepFloat32.accepted = false := by decide +kernel

def fwdControl : Program := tilelang {
  @tilelang.jit(out_idx=[3, 4, 5]) def _layernorm_fwd(N, D, eps=1e-5, blk_m=1, threads=256, in_dtype="bfloat16", out_dtype="bfloat16"): {
    accum_dtype = "float";
    @T.prim_func def main(X: T.Tensor((N, D), in_dtype), gamma: T.Tensor((D,), in_dtype), beta: T.Tensor((D,), in_dtype), Y: T.Tensor((N, D), out_dtype), Mean: T.Tensor((N,), accum_dtype), Rstd: T.Tensor((N,), accum_dtype)): {
      with T.Kernel(T.ceildiv(N, blk_m), threads=threads) as bx: {
        X_smem = T.alloc_shared((blk_m, D), in_dtype);
        G_smem = T.alloc_shared((D,), in_dtype);
        B_smem = T.alloc_shared((D,), in_dtype);
        X_local = T.alloc_fragment((blk_m, D), accum_dtype);
        X_sq_local = T.alloc_fragment((blk_m, D), accum_dtype);
        sum_row = T.alloc_fragment((blk_m,), accum_dtype);
        sumsq_row = T.alloc_fragment((blk_m,), accum_dtype);
        mean_row = T.alloc_fragment((blk_m,), accum_dtype);
        rstd_row = T.alloc_fragment((blk_m,), accum_dtype);
        T.copy(X[bx * blk_m, 0], X_smem);
        T.copy(gamma, G_smem);
        T.copy(beta, B_smem);
        for i, j in T.Parallel(blk_m, D): {
          X_local[i, j] = (X_smem[i, j])
        };
        for i, j in T.Parallel(blk_m, D): {
          X_sq_local[i, j] = X_local[i, j] * X_local[i, j]
        };
        T.reduce_sum(X_local, sum_row, dim=1);
        T.reduce_sum(X_sq_local, sumsq_row, dim=1);
        inv_D = (1.0) / (D);
        for i in T.Parallel(blk_m): {
          mean_row[i] = sum_row[i] * inv_D;
          rstd_row[i] = (sumsq_row[i] * inv_D - mean_row[i] * mean_row[i] + (eps));
          Mean[bx * blk_m + i] = mean_row[i];
          Rstd[bx * blk_m + i] = rstd_row[i]
        };
        for i, j in T.Parallel(blk_m, D): {
          norm = (X_local[i, j] - mean_row[i]) * rstd_row[i];
          X_smem[i, j] = (norm * (G_smem[j]) + (B_smem[j]))
        };
        T.copy(X_smem, Y[bx * blk_m, 0])
      }
    };
    return main
  }
}

theorem fwdControl_accepted : fwdControl.accepted = true := by decide +kernel
#axiomsClean fwdControl_accepted

/-! ### Backward factory (fast_layernorm, layer_norm_liger, layer_norm_ops, layer_norm_triton)
`examples/norm/layernorm.py:61-130`. Two parser refusals and three admission
refusals.
- Parser: `out_idx=[-3]`, as above; the absolute position is `[5]` for eight
  parameters. Then the f-string message of the factory `assert`, which the
  parser refuses where it expects a string literal. With the `f` prefix
  dropped, the text parses.
- Admission: the expression calls `T.Cast` and `T.float32`, and the
  `memory_order="relaxed"` keyword of `T.atomic_add`, which admits only its
  two operands. The control replaces each call by its parenthesized operand
  and drops the keyword, and is admitted. Restoring any one of the three is
  refused. -/

def bwdPinned : String := r#"tilelang {
  @tilelang.jit(out_idx=[-3]) def _layernorm_bwd(N, D, blk_m=32, threads=256, in_dtype="bfloat16"): {
    assert N % blk_m == 0, f"N={N} must be a multiple of blk_m={blk_m}";
    accum_dtype = "float";
    @T.prim_func def main(DY: T.Tensor((N, D), in_dtype), X: T.Tensor((N, D), in_dtype), gamma: T.Tensor((D,), in_dtype), Mean: T.Tensor((N,), accum_dtype), Rstd: T.Tensor((N,), accum_dtype), DX: T.Tensor((N, D), in_dtype), DGamma: T.Tensor((D,), accum_dtype), DBeta: T.Tensor((D,), accum_dtype)): {
      with T.Kernel(T.ceildiv(N, blk_m), threads=threads) as bx: {
        DY_smem = T.alloc_shared((1, D), in_dtype);
        X_smem = T.alloc_shared((1, D), in_dtype);
        G_smem = T.alloc_shared((D,), in_dtype);
        DX_smem = T.alloc_shared((1, D), in_dtype);
        x_hat = T.alloc_fragment((1, D), accum_dtype);
        dx_hat = T.alloc_fragment((1, D), accum_dtype);
        dx_hat_x_hat = T.alloc_fragment((1, D), accum_dtype);
        sum_dx_hat = T.alloc_fragment((1,), accum_dtype);
        sum_dx_hat_x_hat = T.alloc_fragment((1,), accum_dtype);
        dgamma_acc = T.alloc_fragment((D,), accum_dtype);
        dbeta_acc = T.alloc_fragment((D,), accum_dtype);
        T.copy(gamma, G_smem);
        T.clear(dgamma_acc);
        T.clear(dbeta_acc);
        inv_D = T.float32(1.0) / T.Cast(accum_dtype, D);
        for k in T.serial(blk_m): {
          row = bx * blk_m + k;
          T.copy(DY[row, 0], DY_smem);
          T.copy(X[row, 0], X_smem);
          m_v = Mean[row];
          r_v = Rstd[row];
          for i, j in T.Parallel(1, D): {
            xv = T.Cast(accum_dtype, X_smem[i, j]);
            dy_v = T.Cast(accum_dtype, DY_smem[i, j]);
            g_v = T.Cast(accum_dtype, G_smem[j]);
            x_hat[i, j] = (xv - m_v) * r_v;
            dx_hat[i, j] = dy_v * g_v;
            dx_hat_x_hat[i, j] = dx_hat[i, j] * x_hat[i, j]
          };
          T.reduce_sum(dx_hat, sum_dx_hat, dim=1);
          T.reduce_sum(dx_hat_x_hat, sum_dx_hat_x_hat, dim=1);
          for i, j in T.Parallel(1, D): {
            c1 = sum_dx_hat_x_hat[0] * inv_D;
            c2 = sum_dx_hat[0] * inv_D;
            dx_v = r_v * (dx_hat[i, j] - c2 - x_hat[i, j] * c1);
            DX_smem[i, j] = T.Cast(in_dtype, dx_v);
            dy_v = T.Cast(accum_dtype, DY_smem[i, j]);
            dgamma_acc[j] += dy_v * x_hat[i, j];
            dbeta_acc[j] += dy_v
          };
          T.copy(DX_smem, DX[row, 0])
        };
        for j in T.Parallel(D): {
          T.atomic_add(DGamma[j], dgamma_acc[j], memory_order="relaxed");
          T.atomic_add(DBeta[j], dbeta_acc[j], memory_order="relaxed")
        }
      }
    };
    return main
  }
}"#

run_cmd expectRefusal bwdPinned "<input>:2:25: expected numeral"

def bwdAbsolute : String := r#"tilelang {
  @tilelang.jit(out_idx=[5]) def _layernorm_bwd(N, D, blk_m=32, threads=256, in_dtype="bfloat16"): {
    assert N % blk_m == 0, f"N={N} must be a multiple of blk_m={blk_m}";
    accum_dtype = "float";
    @T.prim_func def main(DY: T.Tensor((N, D), in_dtype), X: T.Tensor((N, D), in_dtype), gamma: T.Tensor((D,), in_dtype), Mean: T.Tensor((N,), accum_dtype), Rstd: T.Tensor((N,), accum_dtype), DX: T.Tensor((N, D), in_dtype), DGamma: T.Tensor((D,), accum_dtype), DBeta: T.Tensor((D,), accum_dtype)): {
      with T.Kernel(T.ceildiv(N, blk_m), threads=threads) as bx: {
        DY_smem = T.alloc_shared((1, D), in_dtype);
        X_smem = T.alloc_shared((1, D), in_dtype);
        G_smem = T.alloc_shared((D,), in_dtype);
        DX_smem = T.alloc_shared((1, D), in_dtype);
        x_hat = T.alloc_fragment((1, D), accum_dtype);
        dx_hat = T.alloc_fragment((1, D), accum_dtype);
        dx_hat_x_hat = T.alloc_fragment((1, D), accum_dtype);
        sum_dx_hat = T.alloc_fragment((1,), accum_dtype);
        sum_dx_hat_x_hat = T.alloc_fragment((1,), accum_dtype);
        dgamma_acc = T.alloc_fragment((D,), accum_dtype);
        dbeta_acc = T.alloc_fragment((D,), accum_dtype);
        T.copy(gamma, G_smem);
        T.clear(dgamma_acc);
        T.clear(dbeta_acc);
        inv_D = T.float32(1.0) / T.Cast(accum_dtype, D);
        for k in T.serial(blk_m): {
          row = bx * blk_m + k;
          T.copy(DY[row, 0], DY_smem);
          T.copy(X[row, 0], X_smem);
          m_v = Mean[row];
          r_v = Rstd[row];
          for i, j in T.Parallel(1, D): {
            xv = T.Cast(accum_dtype, X_smem[i, j]);
            dy_v = T.Cast(accum_dtype, DY_smem[i, j]);
            g_v = T.Cast(accum_dtype, G_smem[j]);
            x_hat[i, j] = (xv - m_v) * r_v;
            dx_hat[i, j] = dy_v * g_v;
            dx_hat_x_hat[i, j] = dx_hat[i, j] * x_hat[i, j]
          };
          T.reduce_sum(dx_hat, sum_dx_hat, dim=1);
          T.reduce_sum(dx_hat_x_hat, sum_dx_hat_x_hat, dim=1);
          for i, j in T.Parallel(1, D): {
            c1 = sum_dx_hat_x_hat[0] * inv_D;
            c2 = sum_dx_hat[0] * inv_D;
            dx_v = r_v * (dx_hat[i, j] - c2 - x_hat[i, j] * c1);
            DX_smem[i, j] = T.Cast(in_dtype, dx_v);
            dy_v = T.Cast(accum_dtype, DY_smem[i, j]);
            dgamma_acc[j] += dy_v * x_hat[i, j];
            dbeta_acc[j] += dy_v
          };
          T.copy(DX_smem, DX[row, 0])
        };
        for j in T.Parallel(D): {
          T.atomic_add(DGamma[j], dgamma_acc[j], memory_order="relaxed");
          T.atomic_add(DBeta[j], dbeta_acc[j], memory_order="relaxed")
        }
      }
    };
    return main
  }
}"#

run_cmd expectRefusal bwdAbsolute "<input>:3:27: expected string literal"

def bwdPlainMessage : Program := tilelang {
  @tilelang.jit(out_idx=[5]) def _layernorm_bwd(N, D, blk_m=32, threads=256, in_dtype="bfloat16"): {
    assert N % blk_m == 0, "N={N} must be a multiple of blk_m={blk_m}";
    accum_dtype = "float";
    @T.prim_func def main(DY: T.Tensor((N, D), in_dtype), X: T.Tensor((N, D), in_dtype), gamma: T.Tensor((D,), in_dtype), Mean: T.Tensor((N,), accum_dtype), Rstd: T.Tensor((N,), accum_dtype), DX: T.Tensor((N, D), in_dtype), DGamma: T.Tensor((D,), accum_dtype), DBeta: T.Tensor((D,), accum_dtype)): {
      with T.Kernel(T.ceildiv(N, blk_m), threads=threads) as bx: {
        DY_smem = T.alloc_shared((1, D), in_dtype);
        X_smem = T.alloc_shared((1, D), in_dtype);
        G_smem = T.alloc_shared((D,), in_dtype);
        DX_smem = T.alloc_shared((1, D), in_dtype);
        x_hat = T.alloc_fragment((1, D), accum_dtype);
        dx_hat = T.alloc_fragment((1, D), accum_dtype);
        dx_hat_x_hat = T.alloc_fragment((1, D), accum_dtype);
        sum_dx_hat = T.alloc_fragment((1,), accum_dtype);
        sum_dx_hat_x_hat = T.alloc_fragment((1,), accum_dtype);
        dgamma_acc = T.alloc_fragment((D,), accum_dtype);
        dbeta_acc = T.alloc_fragment((D,), accum_dtype);
        T.copy(gamma, G_smem);
        T.clear(dgamma_acc);
        T.clear(dbeta_acc);
        inv_D = T.float32(1.0) / T.Cast(accum_dtype, D);
        for k in T.serial(blk_m): {
          row = bx * blk_m + k;
          T.copy(DY[row, 0], DY_smem);
          T.copy(X[row, 0], X_smem);
          m_v = Mean[row];
          r_v = Rstd[row];
          for i, j in T.Parallel(1, D): {
            xv = T.Cast(accum_dtype, X_smem[i, j]);
            dy_v = T.Cast(accum_dtype, DY_smem[i, j]);
            g_v = T.Cast(accum_dtype, G_smem[j]);
            x_hat[i, j] = (xv - m_v) * r_v;
            dx_hat[i, j] = dy_v * g_v;
            dx_hat_x_hat[i, j] = dx_hat[i, j] * x_hat[i, j]
          };
          T.reduce_sum(dx_hat, sum_dx_hat, dim=1);
          T.reduce_sum(dx_hat_x_hat, sum_dx_hat_x_hat, dim=1);
          for i, j in T.Parallel(1, D): {
            c1 = sum_dx_hat_x_hat[0] * inv_D;
            c2 = sum_dx_hat[0] * inv_D;
            dx_v = r_v * (dx_hat[i, j] - c2 - x_hat[i, j] * c1);
            DX_smem[i, j] = T.Cast(in_dtype, dx_v);
            dy_v = T.Cast(accum_dtype, DY_smem[i, j]);
            dgamma_acc[j] += dy_v * x_hat[i, j];
            dbeta_acc[j] += dy_v
          };
          T.copy(DX_smem, DX[row, 0])
        };
        for j in T.Parallel(D): {
          T.atomic_add(DGamma[j], dgamma_acc[j], memory_order="relaxed");
          T.atomic_add(DBeta[j], dbeta_acc[j], memory_order="relaxed")
        }
      }
    };
    return main
  }
}

theorem bwdPlainMessage_refused : bwdPlainMessage.accepted = false := by decide +kernel

def bwdKeepCast : Program := tilelang {
  @tilelang.jit(out_idx=[5]) def _layernorm_bwd(N, D, blk_m=32, threads=256, in_dtype="bfloat16"): {
    assert N % blk_m == 0, "N={N} must be a multiple of blk_m={blk_m}";
    accum_dtype = "float";
    @T.prim_func def main(DY: T.Tensor((N, D), in_dtype), X: T.Tensor((N, D), in_dtype), gamma: T.Tensor((D,), in_dtype), Mean: T.Tensor((N,), accum_dtype), Rstd: T.Tensor((N,), accum_dtype), DX: T.Tensor((N, D), in_dtype), DGamma: T.Tensor((D,), accum_dtype), DBeta: T.Tensor((D,), accum_dtype)): {
      with T.Kernel(T.ceildiv(N, blk_m), threads=threads) as bx: {
        DY_smem = T.alloc_shared((1, D), in_dtype);
        X_smem = T.alloc_shared((1, D), in_dtype);
        G_smem = T.alloc_shared((D,), in_dtype);
        DX_smem = T.alloc_shared((1, D), in_dtype);
        x_hat = T.alloc_fragment((1, D), accum_dtype);
        dx_hat = T.alloc_fragment((1, D), accum_dtype);
        dx_hat_x_hat = T.alloc_fragment((1, D), accum_dtype);
        sum_dx_hat = T.alloc_fragment((1,), accum_dtype);
        sum_dx_hat_x_hat = T.alloc_fragment((1,), accum_dtype);
        dgamma_acc = T.alloc_fragment((D,), accum_dtype);
        dbeta_acc = T.alloc_fragment((D,), accum_dtype);
        T.copy(gamma, G_smem);
        T.clear(dgamma_acc);
        T.clear(dbeta_acc);
        inv_D = (1.0) / T.Cast(accum_dtype, D);
        for k in T.serial(blk_m): {
          row = bx * blk_m + k;
          T.copy(DY[row, 0], DY_smem);
          T.copy(X[row, 0], X_smem);
          m_v = Mean[row];
          r_v = Rstd[row];
          for i, j in T.Parallel(1, D): {
            xv = T.Cast(accum_dtype, X_smem[i, j]);
            dy_v = T.Cast(accum_dtype, DY_smem[i, j]);
            g_v = T.Cast(accum_dtype, G_smem[j]);
            x_hat[i, j] = (xv - m_v) * r_v;
            dx_hat[i, j] = dy_v * g_v;
            dx_hat_x_hat[i, j] = dx_hat[i, j] * x_hat[i, j]
          };
          T.reduce_sum(dx_hat, sum_dx_hat, dim=1);
          T.reduce_sum(dx_hat_x_hat, sum_dx_hat_x_hat, dim=1);
          for i, j in T.Parallel(1, D): {
            c1 = sum_dx_hat_x_hat[0] * inv_D;
            c2 = sum_dx_hat[0] * inv_D;
            dx_v = r_v * (dx_hat[i, j] - c2 - x_hat[i, j] * c1);
            DX_smem[i, j] = T.Cast(in_dtype, dx_v);
            dy_v = T.Cast(accum_dtype, DY_smem[i, j]);
            dgamma_acc[j] += dy_v * x_hat[i, j];
            dbeta_acc[j] += dy_v
          };
          T.copy(DX_smem, DX[row, 0])
        };
        for j in T.Parallel(D): {
          T.atomic_add(DGamma[j], dgamma_acc[j]);
          T.atomic_add(DBeta[j], dbeta_acc[j])
        }
      }
    };
    return main
  }
}

theorem bwdKeepCast_refused : bwdKeepCast.accepted = false := by decide +kernel

def bwdKeepFloat32 : Program := tilelang {
  @tilelang.jit(out_idx=[5]) def _layernorm_bwd(N, D, blk_m=32, threads=256, in_dtype="bfloat16"): {
    assert N % blk_m == 0, "N={N} must be a multiple of blk_m={blk_m}";
    accum_dtype = "float";
    @T.prim_func def main(DY: T.Tensor((N, D), in_dtype), X: T.Tensor((N, D), in_dtype), gamma: T.Tensor((D,), in_dtype), Mean: T.Tensor((N,), accum_dtype), Rstd: T.Tensor((N,), accum_dtype), DX: T.Tensor((N, D), in_dtype), DGamma: T.Tensor((D,), accum_dtype), DBeta: T.Tensor((D,), accum_dtype)): {
      with T.Kernel(T.ceildiv(N, blk_m), threads=threads) as bx: {
        DY_smem = T.alloc_shared((1, D), in_dtype);
        X_smem = T.alloc_shared((1, D), in_dtype);
        G_smem = T.alloc_shared((D,), in_dtype);
        DX_smem = T.alloc_shared((1, D), in_dtype);
        x_hat = T.alloc_fragment((1, D), accum_dtype);
        dx_hat = T.alloc_fragment((1, D), accum_dtype);
        dx_hat_x_hat = T.alloc_fragment((1, D), accum_dtype);
        sum_dx_hat = T.alloc_fragment((1,), accum_dtype);
        sum_dx_hat_x_hat = T.alloc_fragment((1,), accum_dtype);
        dgamma_acc = T.alloc_fragment((D,), accum_dtype);
        dbeta_acc = T.alloc_fragment((D,), accum_dtype);
        T.copy(gamma, G_smem);
        T.clear(dgamma_acc);
        T.clear(dbeta_acc);
        inv_D = T.float32(1.0) / (D);
        for k in T.serial(blk_m): {
          row = bx * blk_m + k;
          T.copy(DY[row, 0], DY_smem);
          T.copy(X[row, 0], X_smem);
          m_v = Mean[row];
          r_v = Rstd[row];
          for i, j in T.Parallel(1, D): {
            xv = (X_smem[i, j]);
            dy_v = (DY_smem[i, j]);
            g_v = (G_smem[j]);
            x_hat[i, j] = (xv - m_v) * r_v;
            dx_hat[i, j] = dy_v * g_v;
            dx_hat_x_hat[i, j] = dx_hat[i, j] * x_hat[i, j]
          };
          T.reduce_sum(dx_hat, sum_dx_hat, dim=1);
          T.reduce_sum(dx_hat_x_hat, sum_dx_hat_x_hat, dim=1);
          for i, j in T.Parallel(1, D): {
            c1 = sum_dx_hat_x_hat[0] * inv_D;
            c2 = sum_dx_hat[0] * inv_D;
            dx_v = r_v * (dx_hat[i, j] - c2 - x_hat[i, j] * c1);
            DX_smem[i, j] = (dx_v);
            dy_v = (DY_smem[i, j]);
            dgamma_acc[j] += dy_v * x_hat[i, j];
            dbeta_acc[j] += dy_v
          };
          T.copy(DX_smem, DX[row, 0])
        };
        for j in T.Parallel(D): {
          T.atomic_add(DGamma[j], dgamma_acc[j]);
          T.atomic_add(DBeta[j], dbeta_acc[j])
        }
      }
    };
    return main
  }
}

theorem bwdKeepFloat32_refused : bwdKeepFloat32.accepted = false := by decide +kernel

def bwdKeepOrder : Program := tilelang {
  @tilelang.jit(out_idx=[5]) def _layernorm_bwd(N, D, blk_m=32, threads=256, in_dtype="bfloat16"): {
    assert N % blk_m == 0, "N={N} must be a multiple of blk_m={blk_m}";
    accum_dtype = "float";
    @T.prim_func def main(DY: T.Tensor((N, D), in_dtype), X: T.Tensor((N, D), in_dtype), gamma: T.Tensor((D,), in_dtype), Mean: T.Tensor((N,), accum_dtype), Rstd: T.Tensor((N,), accum_dtype), DX: T.Tensor((N, D), in_dtype), DGamma: T.Tensor((D,), accum_dtype), DBeta: T.Tensor((D,), accum_dtype)): {
      with T.Kernel(T.ceildiv(N, blk_m), threads=threads) as bx: {
        DY_smem = T.alloc_shared((1, D), in_dtype);
        X_smem = T.alloc_shared((1, D), in_dtype);
        G_smem = T.alloc_shared((D,), in_dtype);
        DX_smem = T.alloc_shared((1, D), in_dtype);
        x_hat = T.alloc_fragment((1, D), accum_dtype);
        dx_hat = T.alloc_fragment((1, D), accum_dtype);
        dx_hat_x_hat = T.alloc_fragment((1, D), accum_dtype);
        sum_dx_hat = T.alloc_fragment((1,), accum_dtype);
        sum_dx_hat_x_hat = T.alloc_fragment((1,), accum_dtype);
        dgamma_acc = T.alloc_fragment((D,), accum_dtype);
        dbeta_acc = T.alloc_fragment((D,), accum_dtype);
        T.copy(gamma, G_smem);
        T.clear(dgamma_acc);
        T.clear(dbeta_acc);
        inv_D = (1.0) / (D);
        for k in T.serial(blk_m): {
          row = bx * blk_m + k;
          T.copy(DY[row, 0], DY_smem);
          T.copy(X[row, 0], X_smem);
          m_v = Mean[row];
          r_v = Rstd[row];
          for i, j in T.Parallel(1, D): {
            xv = (X_smem[i, j]);
            dy_v = (DY_smem[i, j]);
            g_v = (G_smem[j]);
            x_hat[i, j] = (xv - m_v) * r_v;
            dx_hat[i, j] = dy_v * g_v;
            dx_hat_x_hat[i, j] = dx_hat[i, j] * x_hat[i, j]
          };
          T.reduce_sum(dx_hat, sum_dx_hat, dim=1);
          T.reduce_sum(dx_hat_x_hat, sum_dx_hat_x_hat, dim=1);
          for i, j in T.Parallel(1, D): {
            c1 = sum_dx_hat_x_hat[0] * inv_D;
            c2 = sum_dx_hat[0] * inv_D;
            dx_v = r_v * (dx_hat[i, j] - c2 - x_hat[i, j] * c1);
            DX_smem[i, j] = (dx_v);
            dy_v = (DY_smem[i, j]);
            dgamma_acc[j] += dy_v * x_hat[i, j];
            dbeta_acc[j] += dy_v
          };
          T.copy(DX_smem, DX[row, 0])
        };
        for j in T.Parallel(D): {
          T.atomic_add(DGamma[j], dgamma_acc[j], memory_order="relaxed");
          T.atomic_add(DBeta[j], dbeta_acc[j], memory_order="relaxed")
        }
      }
    };
    return main
  }
}

theorem bwdKeepOrder_refused : bwdKeepOrder.accepted = false := by decide +kernel

def bwdControl : Program := tilelang {
  @tilelang.jit(out_idx=[5]) def _layernorm_bwd(N, D, blk_m=32, threads=256, in_dtype="bfloat16"): {
    assert N % blk_m == 0, "N={N} must be a multiple of blk_m={blk_m}";
    accum_dtype = "float";
    @T.prim_func def main(DY: T.Tensor((N, D), in_dtype), X: T.Tensor((N, D), in_dtype), gamma: T.Tensor((D,), in_dtype), Mean: T.Tensor((N,), accum_dtype), Rstd: T.Tensor((N,), accum_dtype), DX: T.Tensor((N, D), in_dtype), DGamma: T.Tensor((D,), accum_dtype), DBeta: T.Tensor((D,), accum_dtype)): {
      with T.Kernel(T.ceildiv(N, blk_m), threads=threads) as bx: {
        DY_smem = T.alloc_shared((1, D), in_dtype);
        X_smem = T.alloc_shared((1, D), in_dtype);
        G_smem = T.alloc_shared((D,), in_dtype);
        DX_smem = T.alloc_shared((1, D), in_dtype);
        x_hat = T.alloc_fragment((1, D), accum_dtype);
        dx_hat = T.alloc_fragment((1, D), accum_dtype);
        dx_hat_x_hat = T.alloc_fragment((1, D), accum_dtype);
        sum_dx_hat = T.alloc_fragment((1,), accum_dtype);
        sum_dx_hat_x_hat = T.alloc_fragment((1,), accum_dtype);
        dgamma_acc = T.alloc_fragment((D,), accum_dtype);
        dbeta_acc = T.alloc_fragment((D,), accum_dtype);
        T.copy(gamma, G_smem);
        T.clear(dgamma_acc);
        T.clear(dbeta_acc);
        inv_D = (1.0) / (D);
        for k in T.serial(blk_m): {
          row = bx * blk_m + k;
          T.copy(DY[row, 0], DY_smem);
          T.copy(X[row, 0], X_smem);
          m_v = Mean[row];
          r_v = Rstd[row];
          for i, j in T.Parallel(1, D): {
            xv = (X_smem[i, j]);
            dy_v = (DY_smem[i, j]);
            g_v = (G_smem[j]);
            x_hat[i, j] = (xv - m_v) * r_v;
            dx_hat[i, j] = dy_v * g_v;
            dx_hat_x_hat[i, j] = dx_hat[i, j] * x_hat[i, j]
          };
          T.reduce_sum(dx_hat, sum_dx_hat, dim=1);
          T.reduce_sum(dx_hat_x_hat, sum_dx_hat_x_hat, dim=1);
          for i, j in T.Parallel(1, D): {
            c1 = sum_dx_hat_x_hat[0] * inv_D;
            c2 = sum_dx_hat[0] * inv_D;
            dx_v = r_v * (dx_hat[i, j] - c2 - x_hat[i, j] * c1);
            DX_smem[i, j] = (dx_v);
            dy_v = (DY_smem[i, j]);
            dgamma_acc[j] += dy_v * x_hat[i, j];
            dbeta_acc[j] += dy_v
          };
          T.copy(DX_smem, DX[row, 0])
        };
        for j in T.Parallel(D): {
          T.atomic_add(DGamma[j], dgamma_acc[j]);
          T.atomic_add(DBeta[j], dbeta_acc[j])
        }
      }
    };
    return main
  }
}

theorem bwdControl_accepted : bwdControl.accepted = true := by decide +kernel
#axiomsClean bwdControl_accepted

end VeriTile.Bench.TileLangCounterparts.Batch3
