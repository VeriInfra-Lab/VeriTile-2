-- Source: tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc examples/norm/layernorm.py:6-58,61-130
-- Licence: MIT
-- Changes: transcribed both factories, retaining the assert with a constant diagnostic
import VeriTile.TileLang
open Lean VeriTile.TileLang

/-! UNSIGNED (#2687). The pinned JIT output indices are relative to the end of
the parameter list. The parser requires numerals. The control substitutes the
same absolute positions for six forward and eight backward parameters. Parsing
then succeeds, but neither normalized program passes Program.accepted. -/
namespace PinnedLayerNorm

private def fwd := r#"tilelang {
  @tilelang.jit(out_idx=[-3, -2, -1]) def _layernorm_fwd(N, D, eps=1e-05, blk_m=1, threads=256, in_dtype="bfloat16", out_dtype="bfloat16"): {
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

private def bwd := r#"tilelang {
  @tilelang.jit(out_idx=[-3]) def _layernorm_bwd(N, D, blk_m=32, threads=256, in_dtype="bfloat16"): {
    assert N % blk_m == 0, "N must be a multiple of blk_m";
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

private def checkOutput (src outputs absolute : String) : Elab.Command.CommandElabM Unit := do
  let env ← getEnv
  match Parser.runParserCategory env `term src with
  | .ok _ => throwError "negative out_idx unexpectedly admitted"
  | .error e => unless e.contains "expected numeral" do throwError "different refusal: {e}"
  let translated := src.replace outputs absolute
  match Parser.runParserCategory env `term translated with
  | .ok _ =>
    let assertion := "#guard (" ++ translated ++ ").accepted == false"
    let .ok cmd := Parser.runParserCategory env `command assertion
      | throwError "could not build admission control"
    Elab.Command.elabCommand cmd
  | .error e => throwError "positive control failed: {e}"

run_cmd checkOutput fwd "[-3, -2, -1]" "[3, 4, 5]"
run_cmd checkOutput bwd "[-3]" "[5]"
end PinnedLayerNorm
