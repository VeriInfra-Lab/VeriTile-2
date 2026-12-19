-- Source: tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc examples/flash_attention/example_mha_bwd_bhsd.py:86-118,121-123,126-150,153-244
-- Git blob: 34e8fefc51bbcf64dc05d9d6e47f6e3ee3381102 (pinned fixture: scripts/fixtures/tilelang_roots/example_mha_bwd_bhsd.py.txt)
-- Licence: MIT
-- Changes: transcribed verbatim to Lean `tilelang { ... }` quotations (matching census roots 2, 3, and 4)
import VeriTile.TileLang
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Pinned TileLang causal multi-head attention backward quotations (`example_mha_bwd_bhsd.py`,
#209, census roots 2, 3, and 4: `flashattn_bwd_preprocess`, `flashattn_bwd_postprocess`, and
`flashattn_bwd`) together with frontend admission (`Program.accepted`), fast-math flags
(`Program.fastMath`), A3.6 tile-operator extraction (`Program.tileOps`), and concrete parameter
binding, static-branch expansion, signature, and allocation checks (`Program.bind`,
`Program.expand`, `Program.signature`, `Program.allocations`).

Model-boundary notes:
1. Upstream `example_mha_bwd_bhsd.py` sets `TL_ENABLE_FAST_MATH: True` on all three backward
   kernels (`*_fastMath`) and writes `scale = (1.0 / dim) ** 0.5 * 1.44269504` in `flashattn_bwd`.
   `Correct.lean` documents this exact-real constant boundary explicitly.
2. `flashattn_bwd` and `flashattn_bwd_postprocess` include `T.annotate_layout({dQ: make_dq_layout(dQ)})`,
   which A3.6 `Program.tileOps` marks `erasable = true` (erased in the value model). -/
namespace VeriTile.Bench.NanoGPT.Attention.TileLang.Backward
open Lean VeriTile.TileLang

set_option maxRecDepth 16384
set_option maxHeartbeats 16000000

/-- Verbatim transcription of `examples/flash_attention/example_mha_bwd_bhsd.py:86-118`
(`flashattn_bwd_preprocess`, census root 2, Git blob `34e8fefc51bbcf64dc05d9d6e47f6e3ee3381102`). -/
def flashattnBwdPreprocessProgram : Program := tilelang {
  @tilelang.jit(out_idx=[2], pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True}) def flashattn_bwd_preprocess(batch, heads, seq_len, dim): {
    dtype = T.float16;
    accum_dtype = T.float32;
    shape = [batch, heads, seq_len, dim];
    blk = 32;
    @T.prim_func def flash_bwd_prep(O: T.Tensor(shape, dtype), dO: T.Tensor(shape, dtype), Delta: T.Tensor([batch, heads, seq_len], accum_dtype)): {
      with T.Kernel(heads, T.ceildiv(seq_len, blk), batch) as (bx, by, bz): {
        o = T.alloc_fragment([blk, blk], dtype);
        do = T.alloc_fragment([blk, blk], dtype);
        acc = T.alloc_fragment([blk, blk], accum_dtype);
        delta = T.alloc_fragment([blk], accum_dtype);
        T.clear(acc);
        for k in range(T.ceildiv(dim, blk)): {
          T.copy(O[bz, bx, by * blk:(by + 1) * blk, k * blk:(k + 1) * blk], o);
          T.copy(dO[bz, bx, by * blk:(by + 1) * blk, k * blk:(k + 1) * blk], do);
          for i, j in T.Parallel(blk, blk): {
            acc[i, j] += o[i, j] * do[i, j]
          }
        };
        T.reduce_sum(acc, delta, 1);
        T.copy(delta, Delta[bz, bx, by * blk:(by + 1) * blk])
      }
    };
    return flash_bwd_prep
  }
}

/-- Verbatim transcription of `examples/flash_attention/example_mha_bwd_bhsd.py:121-123,126-150`
(`make_dq_layout` + `flashattn_bwd_postprocess`, census root 3, Git blob
`34e8fefc51bbcf64dc05d9d6e47f6e3ee3381102`). -/
def flashattnBwdPostprocessProgram : Program := tilelang {
  def make_dq_layout(dQ): {
    return T.Layout(dQ.shape, lambda b, h, l, d: [b, h, l // 8, d // 8, d % 2, 4 * (l % 8) + d % 8 // 2])
  };
  @tilelang.jit(out_idx=[1], pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True}) def flashattn_bwd_postprocess(batch, heads, seq_len, dim): {
    dtype = T.float16;
    accum_dtype = T.float32;
    shape = [batch, heads, seq_len, dim];
    blk = 64;
    @T.prim_func def flash_bwd_post(dQ: T.Tensor(shape, accum_dtype), dQ_out: T.Tensor(shape, dtype)): {
      with T.Kernel(T.ceildiv(seq_len, blk), heads, batch, threads=128) as (bx, by, bz): {
        T.annotate_layout({dQ: make_dq_layout(dQ)});
        T.copy(dQ[bz, by, bx * blk:(bx + 1) * blk, :], dQ_out[bz, by, bx * blk:(bx + 1) * blk, :])
      }
    };
    return flash_bwd_post
  }
}

/-- Verbatim transcription of `examples/flash_attention/example_mha_bwd_bhsd.py:121-123,153-244`
(`make_dq_layout` + `flashattn_bwd`, census root 4, Git blob
`34e8fefc51bbcf64dc05d9d6e47f6e3ee3381102`). -/
def flashattnBwdProgram : Program := tilelang {
  def make_dq_layout(dQ): {
    return T.Layout(dQ.shape, lambda b, h, l, d: [b, h, l // 8, d // 8, d % 2, 4 * (l % 8) + d % 8 // 2])
  };
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True}) def flashattn_bwd(batch, heads, seq_len, dim, is_causal, block_M, block_N): {
    sm_scale = (1.0 / dim) ** 0.5;
    scale = (1.0 / dim) ** 0.5 * 1.44269504;
    shape = [batch, heads, seq_len, dim];
    dtype = T.float16;
    accum_dtype = T.float32;
    @T.prim_func def flash_bwd(Q: T.Tensor(shape, dtype), K: T.Tensor(shape, dtype), V: T.Tensor(shape, dtype), dO: T.Tensor(shape, dtype), lse: T.Tensor([batch, heads, seq_len], accum_dtype), Delta: T.Tensor([batch, heads, seq_len], accum_dtype), dQ: T.Tensor(shape, accum_dtype), dK: T.Tensor(shape, dtype), dV: T.Tensor(shape, dtype)): {
      with T.Kernel(heads, T.ceildiv(seq_len, block_M), batch, threads=128) as (bx, by, bz): {
        K_shared = T.alloc_shared([block_M, dim], dtype);
        dsT_shared = T.alloc_shared([block_M, block_N], dtype);
        q = T.alloc_shared([block_N, dim], dtype);
        V_shared = T.alloc_shared([block_M, dim], dtype);
        qkT = T.alloc_fragment([block_M, block_N], accum_dtype);
        dsT = T.alloc_fragment([block_M, block_N], accum_dtype);
        qkT_cast = T.alloc_fragment([block_M, block_N], dtype);
        dsT_cast = T.alloc_fragment([block_M, block_N], dtype);
        lse_shared = T.alloc_shared([block_N], accum_dtype);
        delta = T.alloc_shared([block_N], accum_dtype);
        do = T.alloc_shared([block_N, dim], dtype);
        dv = T.alloc_fragment([block_M, dim], accum_dtype);
        dk = T.alloc_fragment([block_M, dim], accum_dtype);
        dq = T.alloc_fragment([block_N, dim], accum_dtype);
        dv_shared = T.alloc_shared([block_M, dim], dtype);
        dk_shared = T.alloc_shared([block_M, dim], dtype);
        T.annotate_layout({dQ: make_dq_layout(dQ)});
        T.copy(K[bz, bx, by * block_M:(by + 1) * block_M, :], K_shared);
        T.copy(V[bz, bx, by * block_M:(by + 1) * block_M, :], V_shared);
        T.clear(dv);
        T.clear(dk);
        loop_st = T.floordiv(by * block_M, block_N) if is_causal else 0;
        loop_ed = T.ceildiv(seq_len, block_N);
        for k in T.Pipelined(loop_st, loop_ed, num_stages=2): {
          T.copy(Q[bz, bx, k * block_N:(k + 1) * block_N, :], q);
          T.clear(qkT);
          T.gemm(K_shared, q, qkT, transpose_B=True, policy=T.GemmWarpPolicy.FullRow);
          T.copy(lse[bz, bx, k * block_N:(k + 1) * block_N], lse_shared);
          for i, j in T.Parallel(block_M, block_N): {
            qkT[i, j] = T.exp2(qkT[i, j] * scale - lse_shared[j])
          };
          if is_causal: {
            for i, j in T.Parallel(block_M, block_N): {
              qkT[i, j] = T.if_then_else(by * block_M + i <= k * block_N + j, qkT[i, j], 0)
            }
          };
          T.copy(dO[bz, bx, k * block_N:(k + 1) * block_N, :], do);
          T.clear(dsT);
          T.gemm(V_shared, do, dsT, transpose_B=True, policy=T.GemmWarpPolicy.FullRow);
          T.copy(qkT, qkT_cast);
          T.gemm(qkT_cast, do, dv, policy=T.GemmWarpPolicy.FullRow);
          T.copy(Delta[bz, bx, k * block_N:(k + 1) * block_N], delta);
          for i, j in T.Parallel(block_M, block_N): {
            dsT_cast[i, j] = qkT[i, j] * (dsT[i, j] - delta[j]) * sm_scale
          };
          T.gemm(dsT_cast, q, dk, policy=T.GemmWarpPolicy.FullRow);
          T.copy(dsT_cast, dsT_shared);
          T.clear(dq);
          T.gemm(dsT_shared, K_shared, dq, transpose_A=True);
          for i, j in T.Parallel(block_N, dim): {
            T.atomic_add(dQ[bz, bx, k * block_N + i, j], dq[i, j])
          }
        };
        T.copy(dv, dv_shared);
        T.copy(dk, dk_shared);
        T.copy(dv_shared, dV[bz, bx, by * block_M:(by + 1) * block_M, :]);
        T.copy(dk_shared, dK[bz, bx, by * block_M:(by + 1) * block_M, :])
      }
    };
    return flash_bwd
  }
}

/-! ### Frontend Admission & Fast-Math Flags -/

theorem flashattnBwdPreprocessProgram_accepted : flashattnBwdPreprocessProgram.accepted = true := by
  decide +kernel

theorem flashattnBwdPostprocessProgram_accepted : flashattnBwdPostprocessProgram.accepted = true := by
  decide +kernel

theorem flashattnBwdProgram_accepted : flashattnBwdProgram.accepted = true := by
  decide +kernel

theorem flashattnBwdPreprocessProgram_fastMath : flashattnBwdPreprocessProgram.fastMath = some true := rfl

theorem flashattnBwdPostprocessProgram_fastMath : flashattnBwdPostprocessProgram.fastMath = some true := rfl

theorem flashattnBwdProgram_fastMath : flashattnBwdProgram.fastMath = some true := rfl

/-! ### A3.6 `Program.tileOps` Extraction & Erasability -/

def expectedPrepTileOps : List (Name × Bool) :=
  [(`T.clear, false), (`T.copy, false), (`T.copy, false), (`T.reduce_sum, false), (`T.copy, false)]

def expectedPostTileOps : List (Name × Bool) :=
  [(`T.annotate_layout, true), (`T.copy, false)]

def expectedBwdTileOps : List (Name × Bool) :=
  [(`T.annotate_layout, true),
   (`T.copy, false), (`T.copy, false), (`T.clear, false), (`T.clear, false),
   (`T.copy, false), (`T.clear, false), (`T.gemm, false), (`T.copy, false),
   (`T.copy, false), (`T.clear, false), (`T.gemm, false),
   (`T.copy, false), (`T.gemm, false), (`T.copy, false),
   (`T.gemm, false), (`T.copy, false), (`T.clear, false), (`T.gemm, false),
   (`T.atomic_add, false),
   (`T.copy, false), (`T.copy, false), (`T.copy, false), (`T.copy, false)]

theorem flashattnBwdPreprocessProgram_tileOps :
    flashattnBwdPreprocessProgram.tileOps.map (·.map fun c => (c.contract, c.erasable)) =
      .ok expectedPrepTileOps := by
  decide +kernel

theorem flashattnBwdPostprocessProgram_tileOps :
    flashattnBwdPostprocessProgram.tileOps.map (·.map fun c => (c.contract, c.erasable)) =
      .ok expectedPostTileOps := by
  decide +kernel

theorem flashattnBwdProgram_tileOps :
    flashattnBwdProgram.tileOps.map (·.map fun c => (c.contract, c.erasable)) =
      .ok expectedBwdTileOps := by
  decide +kernel

/-! ### Concrete Parameter Binding, Signature, Allocations, and Causal vs Non-Causal Distinction -/

def bindPrepPostArgs (B H T D : Nat) : Bindings :=
  [(`batch, .integer B), (`heads, .integer H), (`seq_len, .integer T), (`dim, .integer D)]

def bindBwdArgs (B H T D blockM blockN : Nat) (isCausal : Bool) : Bindings :=
  [(`batch, .integer B), (`heads, .integer H), (`seq_len, .integer T),
   (`dim, .integer D), (`is_causal, .boolean isCausal),
   (`block_M, .integer blockM), (`block_N, .integer blockN)]

def flashattnBwdPrepBoundSample : Except String Program :=
  flashattnBwdPreprocessProgram.bind (bindPrepPostArgs 1 1 32 32)

def flashattnBwdPostBoundSample : Except String Program :=
  flashattnBwdPostprocessProgram.bind (bindPrepPostArgs 1 1 64 64)

def flashattnBwdBoundSample (isCausal : Bool) : Except String Program :=
  flashattnBwdProgram.bind (bindBwdArgs 1 1 4 2 2 2 isCausal)

/-- Static-branch expansion (`Program.expand`) of `flashattnBwdBoundSample`, checked by
`check_correspondence.py --typed`. -/
def flashattnBwdExpandedSample (isCausal : Bool) : Except String Program := do
  let bound ← flashattnBwdBoundSample isCausal
  bound.expand

private def boundBwdCausalFlag? (p : Program) : Option Bool :=
  match p.definition with
  | .factory _ _ prim _ =>
    prim.body.findSome? fun
      | .kernel _ _ body => body.findSome? fun
        | .assign (.variable `loop_st) (.conditional _ (.boolean b) _) => some b
        | _ => none
      | _ => none
  | _ => none

def expectedPrepSampleSignature : Signature :=
  { entry := `flash_bwd_prep
    dims := []
    params :=
      [⟨`O, [Dim.static 1, .static 1, .static 32, .static 32], .float16⟩,
       ⟨`dO, [Dim.static 1, .static 1, .static 32, .static 32], .float16⟩,
       ⟨`Delta, [Dim.static 1, .static 1, .static 32], .float32⟩]
    created := [] }

def expectedPostSampleSignature : Signature :=
  { entry := `flash_bwd_post
    dims := []
    params :=
      [⟨`dQ, [Dim.static 1, .static 1, .static 64, .static 64], .float32⟩,
       ⟨`dQ_out, [Dim.static 1, .static 1, .static 64, .static 64], .float16⟩]
    created := [] }

def expectedBwdSampleSignature : Signature :=
  { entry := `flash_bwd
    dims := []
    params :=
      [⟨`Q, [Dim.static 1, .static 1, .static 4, .static 2], .float16⟩,
       ⟨`K, [Dim.static 1, .static 1, .static 4, .static 2], .float16⟩,
       ⟨`V, [Dim.static 1, .static 1, .static 4, .static 2], .float16⟩,
       ⟨`dO, [Dim.static 1, .static 1, .static 4, .static 2], .float16⟩,
       ⟨`lse, [Dim.static 1, .static 1, .static 4], .float32⟩,
       ⟨`Delta, [Dim.static 1, .static 1, .static 4], .float32⟩,
       ⟨`dQ, [Dim.static 1, .static 1, .static 4, .static 2], .float32⟩,
       ⟨`dK, [Dim.static 1, .static 1, .static 4, .static 2], .float16⟩,
       ⟨`dV, [Dim.static 1, .static 1, .static 4, .static 2], .float16⟩]
    created := [] }

def expectedBwdAllocationNames : List Name :=
  [`K_shared, `dsT_shared, `q, `V_shared,
   `qkT, `dsT, `qkT_cast, `dsT_cast,
   `lse_shared, `delta, `do,
   `dv, `dk, `dq,
   `dv_shared, `dk_shared]

theorem flashattnBwdPrepBoundSample_ok :
    flashattnBwdPrepBoundSample.map Program.accepted = .ok true ∧
    (flashattnBwdPrepBoundSample >>= Program.signature) = .ok expectedPrepSampleSignature ∧
    (flashattnBwdPrepBoundSample >>= Program.allocations).map (·.map Allocation.name) =
      .ok [`o, `do, `acc, `delta] ∧
    (flashattnBwdPrepBoundSample >>= Program.tileOps).map (·.map fun c => (c.contract, c.erasable)) =
      .ok expectedPrepTileOps := by
  refine ⟨by decide +kernel, rfl, by decide +kernel, by decide +kernel⟩

theorem flashattnBwdPostBoundSample_ok :
    flashattnBwdPostBoundSample.map Program.accepted = .ok true ∧
    (flashattnBwdPostBoundSample >>= Program.signature) = .ok expectedPostSampleSignature ∧
    (flashattnBwdPostBoundSample >>= Program.allocations).map (·.map Allocation.name) = .ok [] ∧
    (flashattnBwdPostBoundSample >>= Program.tileOps).map (·.map fun c => (c.contract, c.erasable)) =
      .ok expectedPostTileOps := by
  refine ⟨by decide +kernel, rfl, by decide +kernel, by decide +kernel⟩

theorem flashattnBwdBoundSample_causal_ok :
    (flashattnBwdBoundSample true).map Program.accepted = .ok true ∧
    ((flashattnBwdBoundSample true) >>= Program.signature) = .ok expectedBwdSampleSignature ∧
    ((flashattnBwdBoundSample true) >>= Program.allocations).map (·.map Allocation.name) =
      .ok expectedBwdAllocationNames ∧
    ((flashattnBwdBoundSample true) >>= Program.tileOps).map (·.map fun c => (c.contract, c.erasable)) =
      .ok expectedBwdTileOps := by
  refine ⟨by decide +kernel, rfl, by decide +kernel, by decide +kernel⟩

theorem flashattnBwdBoundSample_noncausal_ok :
    (flashattnBwdBoundSample false).map Program.accepted = .ok true ∧
    ((flashattnBwdBoundSample false) >>= Program.signature) = .ok expectedBwdSampleSignature ∧
    ((flashattnBwdBoundSample false) >>= Program.allocations).map (·.map Allocation.name) =
      .ok expectedBwdAllocationNames ∧
    ((flashattnBwdBoundSample false) >>= Program.tileOps).map (·.map fun c => (c.contract, c.erasable)) =
      .ok expectedBwdTileOps := by
  refine ⟨by decide +kernel, rfl, by decide +kernel, by decide +kernel⟩

theorem flashattnBwdBoundSample_causal_ne_noncausal :
    flashattnBwdBoundSample true ≠ flashattnBwdBoundSample false := by
  intro heq
  have h1 : (flashattnBwdBoundSample true).map boundBwdCausalFlag? = .ok (some true) := by decide +kernel
  have h2 : (flashattnBwdBoundSample false).map boundBwdCausalFlag? = .ok (some false) := by decide +kernel
  rw [heq] at h1
  rw [h1] at h2
  cases h2

#axiomsClean flashattnBwdPreprocessProgram_accepted
#axiomsClean flashattnBwdPostprocessProgram_accepted
#axiomsClean flashattnBwdProgram_accepted
#axiomsClean flashattnBwdPreprocessProgram_fastMath
#axiomsClean flashattnBwdPostprocessProgram_fastMath
#axiomsClean flashattnBwdProgram_fastMath
#axiomsClean flashattnBwdPreprocessProgram_tileOps
#axiomsClean flashattnBwdPostprocessProgram_tileOps
#axiomsClean flashattnBwdProgram_tileOps
#axiomsClean flashattnBwdPrepBoundSample_ok
#axiomsClean flashattnBwdPostBoundSample_ok
#axiomsClean flashattnBwdBoundSample_causal_ok
#axiomsClean flashattnBwdBoundSample_noncausal_ok
#axiomsClean flashattnBwdBoundSample_causal_ne_noncausal

#print_trust_assumptions flashattnBwdPreprocessProgram_accepted
#print_trust_assumptions flashattnBwdPostprocessProgram_accepted
#print_trust_assumptions flashattnBwdProgram_accepted
#print_trust_assumptions flashattnBwdPreprocessProgram_fastMath
#print_trust_assumptions flashattnBwdPostprocessProgram_fastMath
#print_trust_assumptions flashattnBwdProgram_fastMath
#print_trust_assumptions flashattnBwdPreprocessProgram_tileOps
#print_trust_assumptions flashattnBwdPostprocessProgram_tileOps
#print_trust_assumptions flashattnBwdProgram_tileOps
#print_trust_assumptions flashattnBwdPrepBoundSample_ok
#print_trust_assumptions flashattnBwdPostBoundSample_ok
#print_trust_assumptions flashattnBwdBoundSample_causal_ok
#print_trust_assumptions flashattnBwdBoundSample_noncausal_ok
#print_trust_assumptions flashattnBwdBoundSample_causal_ne_noncausal

end VeriTile.Bench.NanoGPT.Attention.TileLang.Backward
