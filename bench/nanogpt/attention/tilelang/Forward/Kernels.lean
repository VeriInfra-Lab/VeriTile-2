-- Source: tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc examples/flash_attention/example_mha_fwd_bhsd.py:17-102
-- Git blob: 4007365418b58f7c435244939025cc91a33d1c9f (pinned fixture: scripts/fixtures/tilelang_roots/example_mha_fwd_bhsd.py.txt)
-- Licence: MIT
-- Changes: transcribed verbatim to Lean `tilelang { ... }` quotation (matching census root 5)
import VeriTile.TileLang
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Pinned TileLang causal multi-head attention forward quotation (`example_mha_fwd_bhsd.py`,
#208, census root 5) together with admission (`Program.accepted`), fast-math flag
(`Program.fastMath`), A3.6 tile-operator extraction (`Program.tileOps`), and concrete
parameter binding, static-branch expansion, signature, and allocation checks (`Program.bind`,
`Program.expand`, `Program.signature`, `Program.allocations`).

Model-boundary note: upstream `example_mha_fwd_bhsd.py` sets `TL_ENABLE_FAST_MATH: True`
(`flashattnProgram_fastMath`) and writes `scale = (1.0 / dim) ** 0.5 * 1.44269504`.
`Correct.lean` documents this exact-real constant boundary explicitly. -/
namespace VeriTile.Bench.NanoGPT.Attention.TileLang.Forward
open Lean VeriTile.TileLang

set_option maxRecDepth 16384
set_option maxHeartbeats 16000000

/-- Verbatim transcription of `examples/flash_attention/example_mha_fwd_bhsd.py:17-102`
(`flashattn`, census root 5, Git blob `4007365418b58f7c435244939025cc91a33d1c9f`). -/
def flashattnProgram : Program := tilelang {
  @tilelang.jit(out_idx=[3], pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True}) def flashattn(batch, heads, seq_q, seq_kv, dim, is_causal, block_M=64, block_N=64, num_stages=1, threads=128): {
    scale = (1.0 / dim) ** 0.5 * 1.44269504;
    q_shape = [batch, heads, seq_q, dim];
    kv_shape = [batch, heads, seq_kv, dim];
    dtype = T.float16;
    accum_dtype = T.float32;
    past_len = seq_kv - seq_q;
    assert past_len >= 0, "seq_kv must be greater than or equal to seq_q";
    @T.prim_func def main(Q: T.Tensor(q_shape, dtype), K: T.Tensor(kv_shape, dtype), V: T.Tensor(kv_shape, dtype), Output: T.Tensor(q_shape, dtype)): {
      with T.Kernel(T.ceildiv(seq_q, block_M), heads, batch, threads=threads) as (bx, by, bz): {
        Q_shared = T.alloc_shared([block_M, dim], dtype);
        K_shared = T.alloc_shared([block_N, dim], dtype);
        V_shared = T.alloc_shared([block_N, dim], dtype);
        O_shared = T.alloc_shared([block_M, dim], dtype);
        acc_s = T.alloc_fragment([block_M, block_N], accum_dtype);
        acc_s_cast = T.alloc_fragment([block_M, block_N], dtype);
        acc_o = T.alloc_fragment([block_M, dim], accum_dtype);
        scores_max = T.alloc_fragment([block_M], accum_dtype);
        scores_max_prev = T.alloc_fragment([block_M], accum_dtype);
        scores_scale = T.alloc_fragment([block_M], accum_dtype);
        scores_sum = T.alloc_fragment([block_M], accum_dtype);
        logsum = T.alloc_fragment([block_M], accum_dtype);
        T.copy(Q[bz, by, bx * block_M:(bx + 1) * block_M, :], Q_shared);
        T.fill(acc_o, 0);
        T.fill(logsum, 0);
        T.fill(scores_max, -T.infinity(accum_dtype));
        loop_range = T.min(T.ceildiv(seq_kv, block_N), T.ceildiv((bx + 1) * block_M + past_len, block_N)) if is_causal else T.ceildiv(seq_kv, block_N);
        for k in T.Pipelined(loop_range, num_stages=num_stages): {
          T.copy(K[bz, by, k * block_N:(k + 1) * block_N, :], K_shared);
          if is_causal: {
            for i, j in T.Parallel(block_M, block_N): {
              q_idx = bx * block_M + i + past_len;
              k_idx = k * block_N + j;
              acc_s[i, j] = T.if_then_else(q_idx >= k_idx, 0, -T.infinity(acc_s.dtype))
            }
          } else: {
            for i, j in T.Parallel(block_M, block_N): {
              acc_s[i, j] = T.if_then_else(k * block_N + j >= seq_kv, -T.infinity(acc_s.dtype), 0)
            }
          };
          T.gemm(Q_shared, K_shared, acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow);
          T.copy(scores_max, scores_max_prev);
          T.fill(scores_max, -T.infinity(accum_dtype));
          T.reduce_max(acc_s, scores_max, dim=1, clear=False);
          for i in T.Parallel(block_M): {
            scores_max[i] = T.max(scores_max[i], scores_max_prev[i])
          };
          for i in T.Parallel(block_M): {
            scores_scale[i] = T.exp2(scores_max_prev[i] * scale - scores_max[i] * scale)
          };
          for i, j in T.Parallel(block_M, block_N): {
            acc_s[i, j] = T.exp2(acc_s[i, j] * scale - scores_max[i] * scale)
          };
          T.reduce_sum(acc_s, scores_sum, dim=1);
          for i in T.Parallel(block_M): {
            logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]
          };
          T.copy(acc_s, acc_s_cast);
          for i, j in T.Parallel(block_M, dim): {
            acc_o[i, j] *= scores_scale[i]
          };
          T.copy(V[bz, by, k * block_N:(k + 1) * block_N, :], V_shared);
          T.gemm(acc_s_cast, V_shared, acc_o, policy=T.GemmWarpPolicy.FullRow)
        };
        for i, j in T.Parallel(block_M, dim): {
          acc_o[i, j] /= logsum[i]
        };
        T.copy(acc_o, O_shared);
        T.copy(O_shared, Output[bz, by, bx * block_M:(bx + 1) * block_M, :])
      }
    };
    return main
  }
}

/-- The pinned `example_mha_fwd_bhsd.py` program is admitted by the TileLang frontend. -/
theorem flashattnProgram_accepted : flashattnProgram.accepted = true := by
  decide +kernel

/-- Upstream `example_mha_fwd_bhsd.py` sets `TL_ENABLE_FAST_MATH: True`. -/
theorem flashattnProgram_fastMath : flashattnProgram.fastMath = some true := rfl

/-- Ordered list of the 15 A3.6 tile-operator contract names extracted from `flashattnProgram`. -/
def expectedTileOpNames : List Name :=
  [`T.copy, `T.fill, `T.fill, `T.fill,
   `T.copy, `T.gemm, `T.copy, `T.fill, `T.reduce_max, `T.reduce_sum,
   `T.copy, `T.copy, `T.gemm,
   `T.copy, `T.copy]

/-- A3.6 `Program.tileOps` succeeds on `flashattnProgram` and extracts the exact 15 tile-operator
calls in source order (`T.copy`, `T.fill`, `T.gemm`, `T.reduce_max`, `T.reduce_sum`), none erasable. -/
theorem flashattnProgram_tileOps_names :
    flashattnProgram.tileOps.map (·.map (·.contract)) = .ok expectedTileOpNames := by
  decide +kernel

/-- None of the 15 extracted tile-operator calls in `flashattnProgram` is an erasable annotation. -/
theorem flashattnProgram_tileOps_nonErasable :
    flashattnProgram.tileOps.map (·.all (!·.erasable)) = .ok true := by
  decide +kernel

/-- Concrete parameter bindings for a square multi-tile nanoGPT-style attention instance
(`B, H, T, D, blockM, blockN, numStages, threads`) with selectable `isCausal`. -/
def bindArgs (B H T D blockM blockN numStages threads : Nat) (isCausal : Bool) : Bindings :=
  [(`batch, .integer B), (`heads, .integer H), (`seq_q, .integer T), (`seq_kv, .integer T),
   (`dim, .integer D), (`is_causal, .boolean isCausal),
   (`block_M, .integer blockM), (`block_N, .integer blockN),
   (`num_stages, .integer numStages), (`threads, .integer threads)]

/-- Concrete multi-tile witness geometry `(B=1, H=1, T=4, D=2, blockM=2, blockN=2)` bound via
`Program.bind` for causal (`is_causal=True`) and non-causal (`is_causal=False`) runs. -/
def flashattnBoundSample (isCausal : Bool) : Except String Program :=
  flashattnProgram.bind (bindArgs 1 1 4 2 2 2 1 128 isCausal)

/-- Static-branch expansion (`Program.expand`) of `flashattnBoundSample`, verified by
`check_correspondence.py --typed` (uses `Name.toString` inside `Macro.pythonNames`, so
checked via compiled `--run` driver rather than kernel reduction). -/
def flashattnExpandedSample (isCausal : Bool) : Except String Program := do
  let bound ← flashattnBoundSample isCausal
  bound.expand

/-- Extract the bound `is_causal` boolean from the `loop_range` conditional inside the `prim_func`. -/
private def boundCausalFlag? (p : Program) : Option Bool :=
  match p.definition with
  | .factory _ _ prim _ =>
    prim.body.findSome? fun
      | .kernel _ _ body => body.findSome? fun
        | .assign (.variable `loop_range) (.conditional _ (.boolean b) _) => some b
        | _ => none
      | _ => none
  | _ => none

/-- Expected `Program.signature` of `flashattnBoundSample` on `(B=1, H=1, T=4, D=2)`. -/
def expectedSampleSignature : Signature :=
  { entry := `main
    dims := []
    params :=
      [⟨`Q, [Dim.static 1, .static 1, .static 4, .static 2], .float16⟩,
       ⟨`K, [Dim.static 1, .static 1, .static 4, .static 2], .float16⟩,
       ⟨`V, [Dim.static 1, .static 1, .static 4, .static 2], .float16⟩,
       ⟨`Output, [Dim.static 1, .static 1, .static 4, .static 2], .float16⟩]
    created := [] }

/-- Binding `flashattnProgram` on `(1, 1, 4, 2, 2, 2, is_causal=True)` succeeds in-kernel,
remains admitted, yields the exact four `[1, 1, 4, 2]` `float16` global tensors `[Q, K, V, Output]`,
allocates the 12 expected CTA buffers (4 shared, 8 fragment), and preserves all 15 A3.6 tileOps. -/
theorem flashattnBoundSample_causal_ok :
    (flashattnBoundSample true).map Program.accepted = .ok true ∧
    ((flashattnBoundSample true) >>= Program.signature) = .ok expectedSampleSignature ∧
    ((flashattnBoundSample true) >>= Program.allocations).map (·.map Allocation.name) =
      .ok [`Q_shared, `K_shared, `V_shared, `O_shared,
           `acc_s, `acc_s_cast, `acc_o,
           `scores_max, `scores_max_prev, `scores_scale, `scores_sum, `logsum] ∧
    ((flashattnBoundSample true) >>= Program.tileOps).map (·.map TileOpCall.contract) =
      .ok expectedTileOpNames := by
  refine ⟨by decide +kernel, rfl, by decide +kernel, by decide +kernel⟩

/-- Non-causal specialization (`is_causal=False`) on the same multi-tile geometry also binds
cleanly in-kernel and preserves the exact same signature, allocations, and 15 tile-op contracts. -/
theorem flashattnBoundSample_noncausal_ok :
    (flashattnBoundSample false).map Program.accepted = .ok true ∧
    ((flashattnBoundSample false) >>= Program.signature) = .ok expectedSampleSignature ∧
    ((flashattnBoundSample false) >>= Program.allocations).map (·.map Allocation.name) =
      .ok [`Q_shared, `K_shared, `V_shared, `O_shared,
           `acc_s, `acc_s_cast, `acc_o,
           `scores_max, `scores_max_prev, `scores_scale, `scores_sum, `logsum] ∧
    ((flashattnBoundSample false) >>= Program.tileOps).map (·.map TileOpCall.contract) =
      .ok expectedTileOpNames := by
  refine ⟨by decide +kernel, rfl, by decide +kernel, by decide +kernel⟩

/-- Causal vs non-causal `Program.bind` produces strictly distinct bound programs (the `loop_range`
condition is bound to `true` vs `false`). -/
theorem flashattnBoundSample_causal_ne_noncausal :
    flashattnBoundSample true ≠ flashattnBoundSample false := by
  intro heq
  have h1 : (flashattnBoundSample true).map boundCausalFlag? = .ok (some true) := by decide +kernel
  have h2 : (flashattnBoundSample false).map boundCausalFlag? = .ok (some false) := by decide +kernel
  rw [heq] at h1
  rw [h1] at h2
  cases h2

#axiomsClean flashattnProgram_accepted
#axiomsClean flashattnProgram_fastMath
#axiomsClean flashattnProgram_tileOps_names
#axiomsClean flashattnProgram_tileOps_nonErasable
#axiomsClean flashattnBoundSample_causal_ok
#axiomsClean flashattnBoundSample_noncausal_ok
#axiomsClean flashattnBoundSample_causal_ne_noncausal

#print_trust_assumptions flashattnProgram_accepted
#print_trust_assumptions flashattnProgram_fastMath
#print_trust_assumptions flashattnProgram_tileOps_names
#print_trust_assumptions flashattnProgram_tileOps_nonErasable
#print_trust_assumptions flashattnBoundSample_causal_ok
#print_trust_assumptions flashattnBoundSample_noncausal_ok
#print_trust_assumptions flashattnBoundSample_causal_ne_noncausal

end VeriTile.Bench.NanoGPT.Attention.TileLang.Forward
