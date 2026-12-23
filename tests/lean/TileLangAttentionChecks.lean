-- Source: tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc examples/online_softmax/online_softmax.py:7-45
-- Licence: MIT
-- Changes: transcribed the typed scalar parameter and complete softmax factory
import tests.lean.TileLangPinnedRoots
import VeriTile.TileLang.Exec.Cta
import VeriTile.Meta.StatementAudit

/-! UNSIGNED (#2687). Check the geometry recovered by binding the actual
factories. These are syntactic contexts. The launch check below also expands
each body and distinguishes refusal from success for concrete shapes. -/
namespace TileLangAttentionChecks
open Lean VeriTile.TileLang
set_option maxHeartbeats 8000000
set_option maxRecDepth 16000

private def bound (root b h q kv d m n : Nat) (causal : Bool) :=
  let dims := [(`batch, Value.integer b),(`heads, .integer h),(`dim, .integer d)]
  let seq := if root == 5 then [(`seq_q, Value.integer q),(`seq_kv,.integer kv)]
    else [(`seq_len, Value.integer q)]
  let knobs := if root == 2 || root == 3 then []
    else [(`is_causal,Value.boolean causal),(`block_M,.integer m),(`block_N,.integer n)]
  (PinnedRoots.programs.getD (root - 1) default).bind (dims ++ seq ++ knobs)

private def profile (n : Nat) (causal : Bool) : Except String (List Nat × Nat × Nat) := do
  let p ← bound n 2 3 128 192 64 32 64 causal
  let expanded ← p.expand
  let l ← Exec.prepare expanded 0
  return (l.grid,l.tensors.length,l.allocs.length)

theorem forward_geometry (b h q kv d m n : Nat) (causal : Bool) :
    (bound 1 b h q kv d m n causal).bind Program.kernelContext =
      .ok ⟨[.call `T.ceildiv [.pos (.integer q), .pos (.integer m)], .integer h, .integer b], [`bx,`by,`bz],
        [.integer 128, .integer 1, .integer 1]⟩ := by rfl'

theorem preprocess_geometry (b h q kv d m n : Nat) (causal : Bool) :
    (bound 2 b h q kv d m n causal).bind Program.kernelContext =
      .ok ⟨[.integer h, .call `T.ceildiv [.pos (.integer q), .pos (.integer 32)], .integer b], [`bx,`by,`bz],
        [.integer 128, .integer 1, .integer 1]⟩ := by rfl'

theorem postprocess_geometry (b h q kv d m n : Nat) (causal : Bool) :
    (bound 3 b h q kv d m n causal).bind Program.kernelContext =
      .ok ⟨[.call `T.ceildiv [.pos (.integer q), .pos (.integer 64)], .integer h, .integer b], [`bx,`by,`bz],
        [.integer 128, .integer 1, .integer 1]⟩ := by rfl'

theorem backward_geometry (b h q kv d m n : Nat) (causal : Bool) :
    (bound 4 b h q kv d m n causal).bind Program.kernelContext =
      .ok ⟨[.integer h, .call `T.ceildiv [.pos (.integer q), .pos (.integer m)], .integer b], [`bx,`by,`bz],
        [.integer 128, .integer 1, .integer 1]⟩ := by rfl'

theorem cached_forward_geometry (b h q kv d m n : Nat) (causal : Bool) :
    (bound 5 b h q kv d m n causal).bind Program.kernelContext =
      .ok ⟨[.call `T.ceildiv [.pos (.integer q), .pos (.integer m)], .integer h, .integer b], [`bx,`by,`bz],
        [.integer 128, .integer 1, .integer 1]⟩ := by rfl'

#axiomsClean forward_geometry
#axiomsClean preprocess_geometry
#axiomsClean postprocess_geometry
#axiomsClean backward_geometry
#axiomsClean cached_forward_geometry

-- Both causal settings. Five is the separate forward factory with a
-- retained static assertion. Its specialised header is not an executable launch.
#guard [1,2,3,4,5].all fun i => [Bool.true,Bool.false].all fun causal =>
  match profile i causal with
  | .ok v => some v == [([4,3,2],5,11),([3,4,2],3,4),([2,3,2],2,0),([3,4,2],9,16)][i-1]?
  | .error e => i == 5 && e == "specialize the kernel factory first"
end TileLangAttentionChecks

namespace TileLangSoftmaxChecks
open Lean VeriTile.TileLang
set_option maxHeartbeats 4000000
set_option maxRecDepth 16000

-- The source annotation is a scalar dtype, not a tensor. Check the full
-- source, then drop only the annotation to isolate the later prelude refusal.
private def softmaxSrc := r#"tilelang {
  @tilelang.jit def softmax_kernel(X, BLOCK_M=1, BLOCK_N=8192, dtype: T.dtype=T.float16): {
    X: T.Tensor([M, N], dtype);
    Y = T.empty([M, N], dtype);
    accum_dtype = T.float32;
    scale = 1.44269504;
    with T.Kernel(T.ceildiv(M, BLOCK_M), threads=128) as i_m: {
      x = T.alloc_fragment([BLOCK_M, BLOCK_N], dtype);
      y = T.alloc_fragment([BLOCK_M, BLOCK_N], dtype);
      lse = T.alloc_fragment([BLOCK_M], accum_dtype);
      max_x = T.alloc_fragment([BLOCK_M], dtype);
      exp_x = T.alloc_fragment([BLOCK_M, BLOCK_N], accum_dtype);
      sum_exp_x = T.alloc_fragment([BLOCK_M], accum_dtype);
      T.fill(lse, -T.infinity(accum_dtype));
      for i_n in T.Pipelined(T.ceildiv(N, BLOCK_N)): {
        T.copy(X[i_m * BLOCK_M, i_n * BLOCK_N], x);
        T.reduce_max(x, max_x, dim=1, clear=True);
        for i, j in T.Parallel(BLOCK_M, BLOCK_N): {
          exp_x[i, j] = T.exp2(x[i, j] * scale - max_x[i] * scale)
        };
        T.reduce_sum(exp_x, sum_exp_x, dim=1, clear=True);
        for i in T.Parallel(BLOCK_M): {
          lse[i] = max_x[i] * scale + T.log2(T.exp2(lse[i] - max_x[i] * scale) + sum_exp_x[i])
        }
      };
      for i_n in T.Pipelined(T.ceildiv(N, BLOCK_N)): {
        T.copy(X[i_m * BLOCK_M, i_n * BLOCK_N], x);
        for i, j in T.Parallel(BLOCK_M, BLOCK_N): {
          y[i, j] = T.exp2(x[i, j] * scale - lse[i])
        };
        T.copy(y, Y[i_m * BLOCK_M, i_n * BLOCK_N])
      }
    };
    return Y
  }
}"#

run_cmd do
  let env ← getEnv
  match Parser.runParserCategory env `term softmaxSrc with
  | .ok _ => throwError "typed scalar default unexpectedly accepted"
  | .error e => unless e.contains "expected 'T.Tensor'" do throwError "different refusal: {e}"
  let bare := softmaxSrc.replace "dtype: T.dtype=" "dtype="
  let expected := "#guard match (" ++ bare ++ ").bind [] with " ++
    "| .error e => e == \"prelude assignment to Y reads undefined name M\" | _ => Bool.false"
  let .ok cmd := Parser.runParserCategory env `command expected
    | throwError "annotation-only control did not parse"
  Elab.Command.elabCommand cmd

end TileLangSoftmaxChecks
