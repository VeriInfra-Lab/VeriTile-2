-- Source: tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc examples/fusedmoe/example_fusedmoe_tilelang.py:11-225
-- Licence: MIT
-- Changes: transcribed to Lean; verbatim two-launch roots plus admitted single-launch stage decompositions

import VeriTile.TileLang
import VeriTile.Meta.KernelRfl
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! K-M.12 (`#191`): TileLang fused MoE transcription (`example_fusedmoe_tilelang.py`,
`tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc`, Git blob
`a8c78c7674b78a6589daf1c90b6c99dca4c61792`).

This module provides:
1. **Verbatim two-launch transcriptions** (`moeForwardSharedProgram`, `moeForwardRoutedProgram`)
   with all outer parameters kept free, matching pinned roots 6 and 7 (`TileLangPinnedRoots.lean`).
   Both parse into typed `Program`s, bind outer parameters via `Program.bind` (including `#1297`
   `M = math.ceil(group_sum / block_token) + group_count`), extract full tensor signatures via
   `Program.signature` (6 tensors for shared, 11 tensors for routed), and are explicitly rejected
   by `Program.accepted = false` under subset rule T1 (two top-level `with T.Kernel` launches per
   function; see `documents/TileLangSubset.md`).
2. **Admitted single-launch stage transcriptions** (`moeForwardSharedStage1Program`,
   `moeForwardSharedStage2Program`, `moeForwardRoutedStage1Program`,
   `moeForwardRoutedStage2Program`) — one `@T.prim_func` factory per top-level launch, with outer
   parameters kept free and launch bodies identical to the four launches of
   `example_fusedmoe_tilelang.py` (L45–73, L75–88, L145–190, L193–225). Every stage passes
   `Program.accepted = true`, `Program.bind`, `Program.signature`, `Program.kernelContext`,
   `Program.allocations`, `Program.tileOps` (A3.6), `Program.loops` (A3.5), and
   `UseSwizzle.SwizzleConfig.ofCall?` admission for `T.use_swizzle(10)`, preparing the exact
   transcription boundary for `#192`.
3. **Negative control theorems**: zero `block_token` in `math.ceil(group_sum / block_token)` fails
   `Program.signature` with `"integer division by zero"`, zero `threads` fails
   `Program.kernelContext`, and mismatched `T.const` binder arity fails `Program.signature`.

**Honest boundaries:**
- No correctness or equivalence proof is claimed here (`#192` is open).
- Verbatim two-launch functions remain excluded by rule T1 (`accepted = false`, `"a second launch"`).
- No exported TVM TIR correspondence is run on this CPU host (`tvm`/`tilelang` are absent).
- Zero `sorry`, `admit`, `axiom`, `native_decide`, `open private`, or staging imports. -/
namespace VeriTile.Bench.TileLang.FusedMoE
open Lean VeriTile.TileLang VeriTile.TileLang.UseSwizzle VeriTile.Dist

/-! ## 1. Verbatim Two-Launch Transcriptions (Pinned Roots 6 and 7) -/

/-- Verbatim `tilelang { ... }` transcription of `moe_forward_tilelang_shared`
(`example_fusedmoe_tilelang.py` L11–88, pinned root 6), with all outer parameters free. -/
def moeForwardSharedProgram : Program := tilelang {
  @tilelang.jit(pass_configs={"tl.disable_warp_specialized": True}) def moe_forward_tilelang_shared(input, shared_W_gate, shared_W_up, shared_W_down, up_logits, output, dtype, block_token=128, block_dhidden=128, block_dexpert=128, threads=256, num_stages=1): {
    dhidden, dexpert, num_tokens = T.const("dhidden, dexpert, num_tokens");
    scale = 1.44269504;
    input_shape = (num_tokens, dhidden);
    shared_W_gate_shape = (dexpert, dhidden);
    shared_W_up_shape = (dexpert, dhidden);
    shared_W_down_shape = (dhidden, dexpert);
    accum_type = T.float32;
    input: T.Tensor(input_shape, dtype);
    shared_W_gate: T.Tensor(shared_W_gate_shape, dtype);
    shared_W_up: T.Tensor(shared_W_up_shape, dtype);
    shared_W_down: T.Tensor(shared_W_down_shape, dtype);
    up_logits: T.Tensor((num_tokens, dexpert), dtype);
    output: T.Tensor(input_shape, dtype);
    with T.Kernel(T.ceildiv(num_tokens, block_token), T.ceildiv(dexpert, block_dexpert), threads=threads) as (bx, by): {
      input_shared = T.alloc_fragment((block_token, block_dhidden), dtype=dtype);
      W_gate_shared = T.alloc_shared((block_dexpert, block_dhidden), dtype=dtype);
      W_up_shared = T.alloc_shared((block_dexpert, block_dhidden), dtype=dtype);
      gate_logits_local = T.alloc_fragment((block_token, block_dexpert), dtype=accum_type);
      up_logits_local = T.alloc_fragment((block_token, block_dexpert), dtype=accum_type);
      T.use_swizzle(10);
      T.clear(gate_logits_local);
      T.clear(up_logits_local);
      for k in T.Pipelined(T.ceildiv(dhidden, block_dhidden), num_stages=num_stages): {
        T.copy(input[bx * block_token, k * block_dhidden], input_shared);
        T.copy(shared_W_gate[by * block_dexpert, k * block_dhidden], W_gate_shared);
        T.copy(shared_W_up[by * block_dexpert, k * block_dhidden], W_up_shared);
        T.gemm(input_shared, W_gate_shared, gate_logits_local, transpose_B=True);
        T.gemm(input_shared, W_up_shared, up_logits_local, transpose_B=True)
      };
      for i, j in T.Parallel(block_token, block_dexpert): {
        gate_logits_local[i, j] = gate_logits_local[i, j] * (1.0 / (1.0 + T.exp2(-gate_logits_local[i, j] * scale)));
        up_logits_local[i, j] = up_logits_local[i, j] * gate_logits_local[i, j]
      };
      T.copy(up_logits_local, up_logits[bx * block_token, by * block_dexpert])
    };
    with T.Kernel(T.ceildiv(num_tokens, block_token), T.ceildiv(dhidden, block_dhidden), threads=threads) as (bx, by): {
      up_logits_shared = T.alloc_fragment((block_token, block_dexpert), dtype=dtype);
      W_down_shared = T.alloc_shared((block_dhidden, block_dexpert), dtype=dtype);
      output_local = T.alloc_fragment((block_token, block_dhidden), dtype=accum_type);
      T.use_swizzle(10);
      T.clear(output_local);
      for k in T.Pipelined(T.ceildiv(dexpert, block_dexpert), num_stages=num_stages): {
        T.copy(up_logits[bx * block_token, k * block_dexpert], up_logits_shared);
        T.copy(shared_W_down[by * block_dhidden, k * block_dexpert], W_down_shared);
        T.gemm(up_logits_shared, W_down_shared, output_local, transpose_B=True)
      };
      T.copy(output_local, output[bx * block_token, by * block_dhidden])
    }
  }
}

/-- Verbatim `tilelang { ... }` transcription of `moe_forward_tilelang_routed`
(`example_fusedmoe_tilelang.py` L91–225, pinned root 7), with all outer parameters free. -/
def moeForwardRoutedProgram : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}) def moe_forward_tilelang_routed(input, routed_expert_gate, routed_expert_up, routed_expert_down, routed_expert_weights, group_sizes, group_offsets, group_padded_offsets, group_idx_for_bx, up_logits, output, dtype, group_sum, group_count, block_token=128, block_dhidden=128, block_dexpert=128, threads=256, num_stages=1): {
    dhidden, dexpert, n_routed_experts = T.const("dhidden, dexpert, n_routed_experts");
    scale = 1.44269504;
    M = math.ceil(group_sum / block_token) + group_count;
    accum_dtype = T.float32;
    input_shape = (group_sum, dhidden);
    intermediate_shape = (group_sum, dexpert);
    routed_expert_gate_shape = (n_routed_experts, dexpert, dhidden);
    routed_expert_up_shape = (n_routed_experts, dexpert, dhidden);
    routed_expert_down_shape = (n_routed_experts, dhidden, dexpert);
    routed_expert_weights_shape = group_sum;
    group_sizes_shape = n_routed_experts;
    input: T.Tensor(input_shape, dtype);
    routed_expert_gate: T.Tensor(routed_expert_gate_shape, dtype);
    routed_expert_up: T.Tensor(routed_expert_up_shape, dtype);
    routed_expert_down: T.Tensor(routed_expert_down_shape, dtype);
    routed_expert_weights: T.Tensor(routed_expert_weights_shape, dtype);
    group_sizes: T.Tensor(group_sizes_shape, T.int32);
    group_offsets: T.Tensor(group_sizes_shape, T.int32);
    group_padded_offsets: T.Tensor(group_sizes_shape, T.int32);
    group_idx_for_bx: T.Tensor((M,), T.int32);
    up_logits: T.Tensor(intermediate_shape, dtype);
    output: T.Tensor(input_shape, dtype);
    with T.Kernel(M, T.ceildiv(dexpert, block_dexpert), threads=threads) as (bx, by): {
      input_shared = T.alloc_fragment((block_token, block_dhidden), dtype=dtype);
      routed_expert_gate_shared = T.alloc_shared((block_dexpert, block_dhidden), dtype=dtype);
      routed_expert_up_shared = T.alloc_shared((block_dexpert, block_dhidden), dtype=dtype);
      gate_logits_local = T.alloc_fragment((block_token, block_dexpert), dtype=accum_dtype);
      up_logits_local = T.alloc_fragment((block_token, block_dexpert), dtype=accum_dtype);
      T.use_swizzle(10);
      m_start_padded = bx * block_token;
      cur_group_idx = group_idx_for_bx[bx];
      cur_group_size = group_sizes[cur_group_idx];
      m_start = m_start_padded - group_padded_offsets[cur_group_idx] + group_offsets[cur_group_idx];
      actual_rows = T.max(0, T.min(block_token, cur_group_size - (m_start_padded - group_padded_offsets[cur_group_idx])));
      T.clear(gate_logits_local);
      T.clear(up_logits_local);
      for k in T.Pipelined(T.ceildiv(dhidden, block_dhidden), num_stages=num_stages): {
        T.copy(input[m_start:m_start + block_token, k * block_dhidden:(k + 1) * block_dhidden], input_shared);
        T.copy(routed_expert_gate[cur_group_idx, by * block_dexpert:(by + 1) * block_dexpert, k * block_dhidden:(k + 1) * block_dhidden], routed_expert_gate_shared);
        T.gemm(input_shared, routed_expert_gate_shared, gate_logits_local, transpose_B=True);
        T.copy(routed_expert_up[cur_group_idx, by * block_dexpert:(by + 1) * block_dexpert, k * block_dhidden:(k + 1) * block_dhidden], routed_expert_up_shared);
        T.gemm(input_shared, routed_expert_up_shared, up_logits_local, transpose_B=True)
      };
      for i, j in T.Parallel(block_token, block_dexpert): {
        gate_logits_local[i, j] = gate_logits_local[i, j] * (1.0 / (1.0 + T.exp2(-gate_logits_local[i, j] * scale)));
        up_logits_local[i, j] = up_logits_local[i, j] * gate_logits_local[i, j]
      };
      for i, j in T.Parallel(block_token, block_dexpert): {
        if i < actual_rows: {
          up_logits[m_start + i, by * block_dexpert + j] = up_logits_local[i, j]
        }
      }
    };
    with T.Kernel(M, T.ceildiv(dhidden, block_dhidden), threads=threads) as (bx, by): {
      up_logits_shared = T.alloc_fragment((block_token, block_dexpert), dtype=dtype);
      routed_expert_down_shared = T.alloc_shared((block_dhidden, block_dexpert), dtype=dtype);
      output_local = T.alloc_fragment((block_token, block_dhidden), dtype=accum_dtype);
      T.use_swizzle(10);
      m_start_padded = bx * block_token;
      cur_group_idx = group_idx_for_bx[bx];
      cur_group_size = group_sizes[cur_group_idx];
      m_start = m_start_padded - group_padded_offsets[cur_group_idx] + group_offsets[cur_group_idx];
      actual_rows = T.max(0, T.min(block_token, cur_group_size - (m_start_padded - group_padded_offsets[cur_group_idx])));
      T.clear(output_local);
      for k in T.Pipelined(T.ceildiv(dexpert, block_dexpert), num_stages=num_stages): {
        T.copy(up_logits[m_start:m_start + block_token, k * block_dexpert:(k + 1) * block_dexpert], up_logits_shared);
        T.copy(routed_expert_down[cur_group_idx, by * block_dhidden:(by + 1) * block_dhidden, k * block_dexpert:(k + 1) * block_dexpert], routed_expert_down_shared);
        T.gemm(up_logits_shared, routed_expert_down_shared, output_local, transpose_B=True)
      };
      for i, j in T.Parallel(block_token, block_dhidden): {
        if i < actual_rows: {
          output[m_start + i, by * block_dhidden + j] = output_local[i, j] * routed_expert_weights[m_start + i]
        }
      }
    }
  }
}

/-! ### Structural properties of the verbatim two-launch roots -/

/-- Default concrete outer-parameter bindings for `moe_forward_tilelang_shared` (`dtype=T.float16`). -/
def sharedDefaultBindings : Bindings := [(`dtype, .ident `T.float16)]

/-- Symbolic outer-parameter bindings for `moe_forward_tilelang_shared`. -/
def sharedSymbolicBindings (bt bdh bde th ns : Nat) : Bindings :=
  [(`dtype, .ident `T.float16),
   (`block_token, .integer bt),
   (`block_dhidden, .integer bdh),
   (`block_dexpert, .integer bde),
   (`threads, .integer th),
   (`num_stages, .integer ns)]

/-- Concrete sample outer-parameter bindings for `moe_forward_tilelang_routed`
(`group_sum=1000`, `group_count=3`, `block_token=128`, yielding `M = ceil(1000/128) + 3 = 11`). -/
def routedSampleBindings (group_sum group_count : Nat) : Bindings :=
  [(`dtype, .ident `T.float16),
   (`group_sum, .integer group_sum),
   (`group_count, .integer group_count)]

/-- Symbolic outer-parameter bindings for `moe_forward_tilelang_routed`. -/
def routedSymbolicBindings (gs gc bt bdh bde th ns : Nat) : Bindings :=
  [(`dtype, .ident `T.float16),
   (`group_sum, .integer gs),
   (`group_count, .integer gc),
   (`block_token, .integer bt),
   (`block_dhidden, .integer bdh),
   (`block_dexpert, .integer bde),
   (`threads, .integer th),
   (`num_stages, .integer ns)]

/-- Expected signature of `moe_forward_tilelang_shared` with `dtype = T.float16`:
three `T.const` dimensions and all six tensor parameters. -/
def expectedSharedSignature : Signature :=
  { entry := `moe_forward_tilelang_shared
    dims := [(`dhidden, .int32), (`dexpert, .int32), (`num_tokens, .int32)]
    params := [
      ⟨`input, [.dynamic `num_tokens, .dynamic `dhidden], .float16⟩,
      ⟨`shared_W_gate, [.dynamic `dexpert, .dynamic `dhidden], .float16⟩,
      ⟨`shared_W_up, [.dynamic `dexpert, .dynamic `dhidden], .float16⟩,
      ⟨`shared_W_down, [.dynamic `dhidden, .dynamic `dexpert], .float16⟩,
      ⟨`up_logits, [.dynamic `num_tokens, .dynamic `dexpert], .float16⟩,
      ⟨`output, [.dynamic `num_tokens, .dynamic `dhidden], .float16⟩
    ]
    created := [] }

/-- Expected signature of `moe_forward_tilelang_routed` for concrete `group_sum` and `mVal`
(`M = ceil(group_sum / block_token) + group_count`, `#1297`), with `dtype = T.float16`:
three `T.const` dimensions and all eleven tensor parameters. -/
def expectedRoutedSignature (group_sum mVal : Nat) : Signature :=
  { entry := `moe_forward_tilelang_routed
    dims := [(`dhidden, .int32), (`dexpert, .int32), (`n_routed_experts, .int32)]
    params := [
      ⟨`input, [.static group_sum, .dynamic `dhidden], .float16⟩,
      ⟨`routed_expert_gate, [.dynamic `n_routed_experts, .dynamic `dexpert, .dynamic `dhidden], .float16⟩,
      ⟨`routed_expert_up, [.dynamic `n_routed_experts, .dynamic `dexpert, .dynamic `dhidden], .float16⟩,
      ⟨`routed_expert_down, [.dynamic `n_routed_experts, .dynamic `dhidden, .dynamic `dexpert], .float16⟩,
      ⟨`routed_expert_weights, [.static group_sum], .float16⟩,
      ⟨`group_sizes, [.dynamic `n_routed_experts], .int32⟩,
      ⟨`group_offsets, [.dynamic `n_routed_experts], .int32⟩,
      ⟨`group_padded_offsets, [.dynamic `n_routed_experts], .int32⟩,
      ⟨`group_idx_for_bx, [.static mVal], .int32⟩,
      ⟨`up_logits, [.static group_sum, .dynamic `dexpert], .float16⟩,
      ⟨`output, [.static group_sum, .dynamic `dhidden], .float16⟩
    ]
    created := [] }

/-- Rule T1 exclusion (`documents/TileLangSubset.md` L351): `moe_forward_tilelang_shared` has two
top-level `with T.Kernel` launches and is rejected by `Program.accepted`. -/
theorem moeForwardSharedProgram_t1_rejected :
    moeForwardSharedProgram.accepted = false := by
  decide +kernel

/-- Rule T1 exclusion (`documents/TileLangSubset.md` L351): `moe_forward_tilelang_routed` has two
top-level `with T.Kernel` launches and is rejected by `Program.accepted`. -/
theorem moeForwardRoutedProgram_t1_rejected :
    moeForwardRoutedProgram.accepted = false := by
  decide +kernel

/-- Both `Program.allocations` and `Program.kernelContext` fail with `"a second launch"` on the
bound two-launch shared root. -/
theorem moeForwardSharedProgram_second_launch_error :
    (moeForwardSharedProgram.bind sharedDefaultBindings >>= Program.allocations) =
      .error "a second launch" ∧
    (moeForwardSharedProgram.bind sharedDefaultBindings >>= Program.kernelContext) =
      .error "a second launch" :=
  ⟨by kernel_rfl, by kernel_rfl⟩

/-- Both `Program.allocations` and `Program.kernelContext` fail with `"a second launch"` on the
bound two-launch routed root. -/
theorem moeForwardRoutedProgram_second_launch_error :
    (moeForwardRoutedProgram.bind (routedSampleBindings 1000 3) >>= Program.allocations) =
      .error "a second launch" ∧
    (moeForwardRoutedProgram.bind (routedSampleBindings 1000 3) >>= Program.kernelContext) =
      .error "a second launch" :=
  ⟨by kernel_rfl, by kernel_rfl⟩

/-- Binding arbitrary symbolic outer parameters on `moeForwardSharedProgram` succeeds structurally
in the Lean kernel. -/
theorem moeForwardSharedProgram_bind (bt bdh bde th ns : Nat) :
    (moeForwardSharedProgram.bind (sharedSymbolicBindings bt bdh bde th ns)).toOption.isSome =
      true := by
  kernel_rfl

/-- Binding arbitrary symbolic outer parameters on `moeForwardRoutedProgram` succeeds structurally
in the Lean kernel. -/
theorem moeForwardRoutedProgram_bind (gs gc bt bdh bde th ns : Nat) :
    (moeForwardRoutedProgram.bind (routedSymbolicBindings gs gc bt bdh bde th ns)).toOption.isSome =
      true := by
  kernel_rfl

/-- Extracting the full 6-tensor signature of `moeForwardSharedProgram` succeeds for all symbolic
tile/thread/stage parameters. -/
theorem moeForwardSharedProgram_signature (bt bdh bde th ns : Nat) :
    (moeForwardSharedProgram.bind (sharedSymbolicBindings bt bdh bde th ns) >>= Program.signature) =
      .ok expectedSharedSignature := by
  kernel_rfl

/-- Extracting the full 11-tensor signature of `moeForwardRoutedProgram` on `group_sum = 1000`,
`group_count = 3`, `block_token = 128` evaluates `#1297` `M = math.ceil(1000 / 128) + 3 = 11`. -/
theorem moeForwardRoutedProgram_signature :
    (moeForwardRoutedProgram.bind (routedSampleBindings 1000 3) >>= Program.signature) =
      .ok (expectedRoutedSignature 1000 11) := by
  decide +kernel

/-- Exact-multiple and zero-token boundary checks for `#1297` `M = math.ceil(group_sum / block_token) + group_count`. -/
theorem moeForwardRoutedProgram_signature_boundaries :
    (moeForwardRoutedProgram.bind (routedSampleBindings 1024 3) >>= Program.signature) =
      .ok (expectedRoutedSignature 1024 11) ∧
    (moeForwardRoutedProgram.bind (routedSampleBindings 0 0) >>= Program.signature) =
      .ok (expectedRoutedSignature 0 0) := by
  decide +kernel

/-! ## 2. Admitted Single-Launch Stage Transcriptions (All 4 Launches) -/

/-- Shared MoE Stage 1 (`example_fusedmoe_tilelang.py` L45–73): gate + up GEMM, SiLU activation,
elementwise product, and store to `up_logits`. Single top-level launch (`@T.prim_func` factory)
with all outer parameters free. -/
def moeForwardSharedStage1Program : Program := tilelang {
  @tilelang.jit(pass_configs={"tl.disable_warp_specialized": True}) def moe_forward_tilelang_shared_stage1(dtype, block_token=128, block_dhidden=128, block_dexpert=128, threads=256, num_stages=1): {
    dhidden, dexpert, num_tokens = T.const("dhidden, dexpert, num_tokens");
    scale = 1.44269504;
    input_shape = (num_tokens, dhidden);
    shared_W_gate_shape = (dexpert, dhidden);
    shared_W_up_shape = (dexpert, dhidden);
    accum_type = T.float32;
    @T.prim_func def main(input: T.Tensor(input_shape, dtype), shared_W_gate: T.Tensor(shared_W_gate_shape, dtype), shared_W_up: T.Tensor(shared_W_up_shape, dtype), up_logits: T.Tensor((num_tokens, dexpert), dtype)): {
      with T.Kernel(T.ceildiv(num_tokens, block_token), T.ceildiv(dexpert, block_dexpert), threads=threads) as (bx, by): {
        input_shared = T.alloc_fragment((block_token, block_dhidden), dtype=dtype);
        W_gate_shared = T.alloc_shared((block_dexpert, block_dhidden), dtype=dtype);
        W_up_shared = T.alloc_shared((block_dexpert, block_dhidden), dtype=dtype);
        gate_logits_local = T.alloc_fragment((block_token, block_dexpert), dtype=accum_type);
        up_logits_local = T.alloc_fragment((block_token, block_dexpert), dtype=accum_type);
        T.use_swizzle(10);
        T.clear(gate_logits_local);
        T.clear(up_logits_local);
        for k in T.Pipelined(T.ceildiv(dhidden, block_dhidden), num_stages=num_stages): {
          T.copy(input[bx * block_token, k * block_dhidden], input_shared);
          T.copy(shared_W_gate[by * block_dexpert, k * block_dhidden], W_gate_shared);
          T.copy(shared_W_up[by * block_dexpert, k * block_dhidden], W_up_shared);
          T.gemm(input_shared, W_gate_shared, gate_logits_local, transpose_B=True);
          T.gemm(input_shared, W_up_shared, up_logits_local, transpose_B=True)
        };
        for i, j in T.Parallel(block_token, block_dexpert): {
          gate_logits_local[i, j] = gate_logits_local[i, j] * (1.0 / (1.0 + T.exp2(-gate_logits_local[i, j] * scale)));
          up_logits_local[i, j] = up_logits_local[i, j] * gate_logits_local[i, j]
        };
        T.copy(up_logits_local, up_logits[bx * block_token, by * block_dexpert])
      }
    };
    return main
  }
}

/-- Shared MoE Stage 2 (`example_fusedmoe_tilelang.py` L75–88): down-projection GEMM and store
to `output`. Single top-level launch (`@T.prim_func` factory) with all outer parameters free. -/
def moeForwardSharedStage2Program : Program := tilelang {
  @tilelang.jit(pass_configs={"tl.disable_warp_specialized": True}) def moe_forward_tilelang_shared_stage2(dtype, block_token=128, block_dhidden=128, block_dexpert=128, threads=256, num_stages=1): {
    dhidden, dexpert, num_tokens = T.const("dhidden, dexpert, num_tokens");
    input_shape = (num_tokens, dhidden);
    shared_W_down_shape = (dhidden, dexpert);
    accum_type = T.float32;
    @T.prim_func def main(up_logits: T.Tensor((num_tokens, dexpert), dtype), shared_W_down: T.Tensor(shared_W_down_shape, dtype), output: T.Tensor(input_shape, dtype)): {
      with T.Kernel(T.ceildiv(num_tokens, block_token), T.ceildiv(dhidden, block_dhidden), threads=threads) as (bx, by): {
        up_logits_shared = T.alloc_fragment((block_token, block_dexpert), dtype=dtype);
        W_down_shared = T.alloc_shared((block_dhidden, block_dexpert), dtype=dtype);
        output_local = T.alloc_fragment((block_token, block_dhidden), dtype=accum_type);
        T.use_swizzle(10);
        T.clear(output_local);
        for k in T.Pipelined(T.ceildiv(dexpert, block_dexpert), num_stages=num_stages): {
          T.copy(up_logits[bx * block_token, k * block_dexpert], up_logits_shared);
          T.copy(shared_W_down[by * block_dhidden, k * block_dexpert], W_down_shared);
          T.gemm(up_logits_shared, W_down_shared, output_local, transpose_B=True)
        };
        T.copy(output_local, output[bx * block_token, by * block_dhidden])
      }
    };
    return main
  }
}

/-- Routed MoE Stage 1 (`example_fusedmoe_tilelang.py` L145–190): grouped gate + up GEMM, SiLU
activation, elementwise product, and row-guarded store to `up_logits`. Single top-level launch
(`@T.prim_func` factory) with all outer parameters free. -/
def moeForwardRoutedStage1Program : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}) def moe_forward_tilelang_routed_stage1(dtype, group_sum, group_count, block_token=128, block_dhidden=128, block_dexpert=128, threads=256, num_stages=1): {
    dhidden, dexpert, n_routed_experts = T.const("dhidden, dexpert, n_routed_experts");
    scale = 1.44269504;
    M = math.ceil(group_sum / block_token) + group_count;
    accum_dtype = T.float32;
    input_shape = (group_sum, dhidden);
    intermediate_shape = (group_sum, dexpert);
    routed_expert_gate_shape = (n_routed_experts, dexpert, dhidden);
    routed_expert_up_shape = (n_routed_experts, dexpert, dhidden);
    group_sizes_shape = n_routed_experts;
    @T.prim_func def main(input: T.Tensor(input_shape, dtype), routed_expert_gate: T.Tensor(routed_expert_gate_shape, dtype), routed_expert_up: T.Tensor(routed_expert_up_shape, dtype), group_sizes: T.Tensor(group_sizes_shape, T.int32), group_offsets: T.Tensor(group_sizes_shape, T.int32), group_padded_offsets: T.Tensor(group_sizes_shape, T.int32), group_idx_for_bx: T.Tensor((M,), T.int32), up_logits: T.Tensor(intermediate_shape, dtype)): {
      with T.Kernel(M, T.ceildiv(dexpert, block_dexpert), threads=threads) as (bx, by): {
        input_shared = T.alloc_fragment((block_token, block_dhidden), dtype=dtype);
        routed_expert_gate_shared = T.alloc_shared((block_dexpert, block_dhidden), dtype=dtype);
        routed_expert_up_shared = T.alloc_shared((block_dexpert, block_dhidden), dtype=dtype);
        gate_logits_local = T.alloc_fragment((block_token, block_dexpert), dtype=accum_dtype);
        up_logits_local = T.alloc_fragment((block_token, block_dexpert), dtype=accum_dtype);
        T.use_swizzle(10);
        m_start_padded = bx * block_token;
        cur_group_idx = group_idx_for_bx[bx];
        cur_group_size = group_sizes[cur_group_idx];
        m_start = m_start_padded - group_padded_offsets[cur_group_idx] + group_offsets[cur_group_idx];
        actual_rows = T.max(0, T.min(block_token, cur_group_size - (m_start_padded - group_padded_offsets[cur_group_idx])));
        T.clear(gate_logits_local);
        T.clear(up_logits_local);
        for k in T.Pipelined(T.ceildiv(dhidden, block_dhidden), num_stages=num_stages): {
          T.copy(input[m_start:m_start + block_token, k * block_dhidden:(k + 1) * block_dhidden], input_shared);
          T.copy(routed_expert_gate[cur_group_idx, by * block_dexpert:(by + 1) * block_dexpert, k * block_dhidden:(k + 1) * block_dhidden], routed_expert_gate_shared);
          T.gemm(input_shared, routed_expert_gate_shared, gate_logits_local, transpose_B=True);
          T.copy(routed_expert_up[cur_group_idx, by * block_dexpert:(by + 1) * block_dexpert, k * block_dhidden:(k + 1) * block_dhidden], routed_expert_up_shared);
          T.gemm(input_shared, routed_expert_up_shared, up_logits_local, transpose_B=True)
        };
        for i, j in T.Parallel(block_token, block_dexpert): {
          gate_logits_local[i, j] = gate_logits_local[i, j] * (1.0 / (1.0 + T.exp2(-gate_logits_local[i, j] * scale)));
          up_logits_local[i, j] = up_logits_local[i, j] * gate_logits_local[i, j]
        };
        for i, j in T.Parallel(block_token, block_dexpert): {
          if i < actual_rows: {
            up_logits[m_start + i, by * block_dexpert + j] = up_logits_local[i, j]
          }
        }
      }
    };
    return main
  }
}

/-- Routed MoE Stage 2 (`example_fusedmoe_tilelang.py` L193–225): grouped down-projection GEMM
and row-guarded weight-scaled store to `output`. Single top-level launch (`@T.prim_func` factory)
with all outer parameters free. -/
def moeForwardRoutedStage2Program : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}) def moe_forward_tilelang_routed_stage2(dtype, group_sum, group_count, block_token=128, block_dhidden=128, block_dexpert=128, threads=256, num_stages=1): {
    dhidden, dexpert, n_routed_experts = T.const("dhidden, dexpert, n_routed_experts");
    M = math.ceil(group_sum / block_token) + group_count;
    accum_dtype = T.float32;
    input_shape = (group_sum, dhidden);
    intermediate_shape = (group_sum, dexpert);
    routed_expert_down_shape = (n_routed_experts, dhidden, dexpert);
    routed_expert_weights_shape = group_sum;
    group_sizes_shape = n_routed_experts;
    @T.prim_func def main(up_logits: T.Tensor(intermediate_shape, dtype), routed_expert_down: T.Tensor(routed_expert_down_shape, dtype), routed_expert_weights: T.Tensor(routed_expert_weights_shape, dtype), group_sizes: T.Tensor(group_sizes_shape, T.int32), group_offsets: T.Tensor(group_sizes_shape, T.int32), group_padded_offsets: T.Tensor(group_sizes_shape, T.int32), group_idx_for_bx: T.Tensor((M,), T.int32), output: T.Tensor(input_shape, dtype)): {
      with T.Kernel(M, T.ceildiv(dhidden, block_dhidden), threads=threads) as (bx, by): {
        up_logits_shared = T.alloc_fragment((block_token, block_dexpert), dtype=dtype);
        routed_expert_down_shared = T.alloc_shared((block_dhidden, block_dexpert), dtype=dtype);
        output_local = T.alloc_fragment((block_token, block_dhidden), dtype=accum_dtype);
        T.use_swizzle(10);
        m_start_padded = bx * block_token;
        cur_group_idx = group_idx_for_bx[bx];
        cur_group_size = group_sizes[cur_group_idx];
        m_start = m_start_padded - group_padded_offsets[cur_group_idx] + group_offsets[cur_group_idx];
        actual_rows = T.max(0, T.min(block_token, cur_group_size - (m_start_padded - group_padded_offsets[cur_group_idx])));
        T.clear(output_local);
        for k in T.Pipelined(T.ceildiv(dexpert, block_dexpert), num_stages=num_stages): {
          T.copy(up_logits[m_start:m_start + block_token, k * block_dexpert:(k + 1) * block_dexpert], up_logits_shared);
          T.copy(routed_expert_down[cur_group_idx, by * block_dhidden:(by + 1) * block_dhidden, k * block_dexpert:(k + 1) * block_dexpert], routed_expert_down_shared);
          T.gemm(up_logits_shared, routed_expert_down_shared, output_local, transpose_B=True)
        };
        for i, j in T.Parallel(block_token, block_dhidden): {
          if i < actual_rows: {
            output[m_start + i, by * block_dhidden + j] = output_local[i, j] * routed_expert_weights[m_start + i]
          }
        }
      }
    };
    return main
  }
}

/-! ### Admission proofs for all 4 single-launch stage transcriptions -/

theorem moeForwardSharedStage1Program_accepted :
    moeForwardSharedStage1Program.accepted = true := by
  decide +kernel

theorem moeForwardSharedStage2Program_accepted :
    moeForwardSharedStage2Program.accepted = true := by
  decide +kernel

theorem moeForwardRoutedStage1Program_accepted :
    moeForwardRoutedStage1Program.accepted = true := by
  decide +kernel

theorem moeForwardRoutedStage2Program_accepted :
    moeForwardRoutedStage2Program.accepted = true := by
  decide +kernel

/-! ### Binding proofs (symbolic outer parameters) for all 4 stages -/

theorem moeForwardSharedStage1Program_bind (bt bdh bde th ns : Nat) :
    (moeForwardSharedStage1Program.bind (sharedSymbolicBindings bt bdh bde th ns)).toOption.isSome =
      true :=
  rfl

theorem moeForwardSharedStage2Program_bind (bt bdh bde th ns : Nat) :
    (moeForwardSharedStage2Program.bind (sharedSymbolicBindings bt bdh bde th ns)).toOption.isSome =
      true :=
  rfl

theorem moeForwardRoutedStage1Program_bind (gs gc bt bdh bde th ns : Nat) :
    (moeForwardRoutedStage1Program.bind (routedSymbolicBindings gs gc bt bdh bde th ns)).toOption.isSome =
      true :=
  rfl

theorem moeForwardRoutedStage2Program_bind (gs gc bt bdh bde th ns : Nat) :
    (moeForwardRoutedStage2Program.bind (routedSymbolicBindings gs gc bt bdh bde th ns)).toOption.isSome =
      true :=
  rfl

/-! ### Signature, kernelContext, and S1 allocation proofs for all 4 stages -/

private def iv (n : Nat) : Value := .integer n
private def idv (n : Name) : Value := .ident n

def expectedSharedStage1Signature : Signature :=
  { entry := `main
    dims := [(`dhidden, .int32), (`dexpert, .int32), (`num_tokens, .int32)]
    params := [
      ⟨`input, [.dynamic `num_tokens, .dynamic `dhidden], .float16⟩,
      ⟨`shared_W_gate, [.dynamic `dexpert, .dynamic `dhidden], .float16⟩,
      ⟨`shared_W_up, [.dynamic `dexpert, .dynamic `dhidden], .float16⟩,
      ⟨`up_logits, [.dynamic `num_tokens, .dynamic `dexpert], .float16⟩
    ]
    created := [] }

def expectedSharedStage2Signature : Signature :=
  { entry := `main
    dims := [(`dhidden, .int32), (`dexpert, .int32), (`num_tokens, .int32)]
    params := [
      ⟨`up_logits, [.dynamic `num_tokens, .dynamic `dexpert], .float16⟩,
      ⟨`shared_W_down, [.dynamic `dhidden, .dynamic `dexpert], .float16⟩,
      ⟨`output, [.dynamic `num_tokens, .dynamic `dhidden], .float16⟩
    ]
    created := [] }

def expectedRoutedStage1Signature (group_sum mVal : Nat) : Signature :=
  { entry := `main
    dims := [(`dhidden, .int32), (`dexpert, .int32), (`n_routed_experts, .int32)]
    params := [
      ⟨`input, [.static group_sum, .dynamic `dhidden], .float16⟩,
      ⟨`routed_expert_gate, [.dynamic `n_routed_experts, .dynamic `dexpert, .dynamic `dhidden], .float16⟩,
      ⟨`routed_expert_up, [.dynamic `n_routed_experts, .dynamic `dexpert, .dynamic `dhidden], .float16⟩,
      ⟨`group_sizes, [.dynamic `n_routed_experts], .int32⟩,
      ⟨`group_offsets, [.dynamic `n_routed_experts], .int32⟩,
      ⟨`group_padded_offsets, [.dynamic `n_routed_experts], .int32⟩,
      ⟨`group_idx_for_bx, [.static mVal], .int32⟩,
      ⟨`up_logits, [.static group_sum, .dynamic `dexpert], .float16⟩
    ]
    created := [] }

def expectedRoutedStage2Signature (group_sum mVal : Nat) : Signature :=
  { entry := `main
    dims := [(`dhidden, .int32), (`dexpert, .int32), (`n_routed_experts, .int32)]
    params := [
      ⟨`up_logits, [.static group_sum, .dynamic `dexpert], .float16⟩,
      ⟨`routed_expert_down, [.dynamic `n_routed_experts, .dynamic `dhidden, .dynamic `dexpert], .float16⟩,
      ⟨`routed_expert_weights, [.static group_sum], .float16⟩,
      ⟨`group_sizes, [.dynamic `n_routed_experts], .int32⟩,
      ⟨`group_offsets, [.dynamic `n_routed_experts], .int32⟩,
      ⟨`group_padded_offsets, [.dynamic `n_routed_experts], .int32⟩,
      ⟨`group_idx_for_bx, [.static mVal], .int32⟩,
      ⟨`output, [.static group_sum, .dynamic `dhidden], .float16⟩
    ]
    created := [] }

theorem moeForwardSharedStage1Program_signature (bt bdh bde th ns : Nat) :
    (moeForwardSharedStage1Program.bind (sharedSymbolicBindings bt bdh bde th ns) >>= Program.signature) =
      .ok expectedSharedStage1Signature :=
  rfl

theorem moeForwardSharedStage2Program_signature (bt bdh bde th ns : Nat) :
    (moeForwardSharedStage2Program.bind (sharedSymbolicBindings bt bdh bde th ns) >>= Program.signature) =
      .ok expectedSharedStage2Signature :=
  rfl

theorem moeForwardRoutedStage1Program_signature :
    (moeForwardRoutedStage1Program.bind (routedSampleBindings 1000 3) >>= Program.signature) =
      .ok (expectedRoutedStage1Signature 1000 11) := by
  decide +kernel

theorem moeForwardRoutedStage2Program_signature :
    (moeForwardRoutedStage2Program.bind (routedSampleBindings 1000 3) >>= Program.signature) =
      .ok (expectedRoutedStage2Signature 1000 11) := by
  decide +kernel

theorem moeForwardSharedStage1Program_kernelContext (bt bdh bde th ns : Nat) :
    (moeForwardSharedStage1Program.bind (sharedSymbolicBindings bt bdh bde (th + 1) ns) >>= Program.kernelContext) =
      .ok ⟨[.call `T.ceildiv [.pos (idv `num_tokens), .pos (iv bt)],
            .call `T.ceildiv [.pos (idv `dexpert), .pos (iv bde)]],
           [`bx, `by], [iv (th + 1), iv 1, iv 1]⟩ :=
  rfl

theorem moeForwardSharedStage2Program_kernelContext (bt bdh bde th ns : Nat) :
    (moeForwardSharedStage2Program.bind (sharedSymbolicBindings bt bdh bde (th + 1) ns) >>= Program.kernelContext) =
      .ok ⟨[.call `T.ceildiv [.pos (idv `num_tokens), .pos (iv bt)],
            .call `T.ceildiv [.pos (idv `dhidden), .pos (iv bdh)]],
           [`bx, `by], [iv (th + 1), iv 1, iv 1]⟩ :=
  rfl

theorem moeForwardRoutedStage1Program_kernelContext (gs gc bt bdh bde th ns : Nat) :
    (moeForwardRoutedStage1Program.bind (routedSymbolicBindings gs gc bt bdh bde (th + 1) ns) >>= Program.kernelContext) =
      .ok ⟨[.binary .add (.call `math.ceil [.pos (.binary .div (iv gs) (iv bt))]) (iv gc),
            .call `T.ceildiv [.pos (idv `dexpert), .pos (iv bde)]],
           [`bx, `by], [iv (th + 1), iv 1, iv 1]⟩ :=
  rfl

theorem moeForwardRoutedStage2Program_kernelContext (gs gc bt bdh bde th ns : Nat) :
    (moeForwardRoutedStage2Program.bind (routedSymbolicBindings gs gc bt bdh bde (th + 1) ns) >>= Program.kernelContext) =
      .ok ⟨[.binary .add (.call `math.ceil [.pos (.binary .div (iv gs) (iv bt))]) (iv gc),
            .call `T.ceildiv [.pos (idv `dhidden), .pos (iv bdh)]],
           [`bx, `by], [iv (th + 1), iv 1, iv 1]⟩ :=
  rfl

theorem moeForwardSharedStage1Program_allocations (bt bdh bde th ns : Nat) :
    (moeForwardSharedStage1Program.bind (sharedSymbolicBindings bt bdh bde th ns) >>= Program.allocations) =
      .ok [
        ⟨`input_shared, .fragment (.tuple [iv bt, iv bdh]) (idv `T.float16)⟩,
        ⟨`W_gate_shared, .shared (.tuple [iv bde, iv bdh]) (idv `T.float16)⟩,
        ⟨`W_up_shared, .shared (.tuple [iv bde, iv bdh]) (idv `T.float16)⟩,
        ⟨`gate_logits_local, .fragment (.tuple [iv bt, iv bde]) (idv `T.float32)⟩,
        ⟨`up_logits_local, .fragment (.tuple [iv bt, iv bde]) (idv `T.float32)⟩
      ] := by
  kernel_rfl

theorem moeForwardSharedStage2Program_allocations (bt bdh bde th ns : Nat) :
    (moeForwardSharedStage2Program.bind (sharedSymbolicBindings bt bdh bde th ns) >>= Program.allocations) =
      .ok [
        ⟨`up_logits_shared, .fragment (.tuple [iv bt, iv bde]) (idv `T.float16)⟩,
        ⟨`W_down_shared, .shared (.tuple [iv bdh, iv bde]) (idv `T.float16)⟩,
        ⟨`output_local, .fragment (.tuple [iv bt, iv bdh]) (idv `T.float32)⟩
      ] := by
  kernel_rfl

theorem moeForwardRoutedStage1Program_allocations (gs gc bt bdh bde th ns : Nat) :
    (moeForwardRoutedStage1Program.bind (routedSymbolicBindings gs gc bt bdh bde th ns) >>= Program.allocations) =
      .ok [
        ⟨`input_shared, .fragment (.tuple [iv bt, iv bdh]) (idv `T.float16)⟩,
        ⟨`routed_expert_gate_shared, .shared (.tuple [iv bde, iv bdh]) (idv `T.float16)⟩,
        ⟨`routed_expert_up_shared, .shared (.tuple [iv bde, iv bdh]) (idv `T.float16)⟩,
        ⟨`gate_logits_local, .fragment (.tuple [iv bt, iv bde]) (idv `T.float32)⟩,
        ⟨`up_logits_local, .fragment (.tuple [iv bt, iv bde]) (idv `T.float32)⟩
      ] := by
  kernel_rfl

theorem moeForwardRoutedStage2Program_allocations (gs gc bt bdh bde th ns : Nat) :
    (moeForwardRoutedStage2Program.bind (routedSymbolicBindings gs gc bt bdh bde th ns) >>= Program.allocations) =
      .ok [
        ⟨`up_logits_shared, .fragment (.tuple [iv bt, iv bde]) (idv `T.float16)⟩,
        ⟨`routed_expert_down_shared, .shared (.tuple [iv bdh, iv bde]) (idv `T.float16)⟩,
        ⟨`output_local, .fragment (.tuple [iv bt, iv bdh]) (idv `T.float32)⟩
      ] := by
  kernel_rfl

/-! ### A3.6 `Program.tileOps` and `T.use_swizzle(10)` admission proofs for all 4 stages -/

/-- Canonical `T.use_swizzle(10)` contract call appearing at the head of all 4 MoE launches. -/
def swizzle10Call : TileOpCall :=
  ⟨`T.use_swizzle, [(`panel_size, some (.integer 10)), (`order, none), (`enable, none)]⟩

private def clearCall (buf : Name) : TileOpCall :=
  ⟨`T.clear, [(`buffer, some (idv buf))]⟩

private def copyCall (src dst : Value) : TileOpCall :=
  ⟨`T.copy, [(`src, some src), (`dst, some dst)]⟩

private def gemmTB (a b c : Name) : TileOpCall :=
  ⟨`T.gemm, [(`A, some (idv a)), (`B, some (idv b)), (`C, some (idv c)),
    (`transpose_A, none), (`transpose_B, some (.boolean true)), (`policy, none), (`clear_accum, none)]⟩

private def mulv (a b : Name) : Value := .binary .mul (idv a) (idv b)
private def addv (a b : Value) : Value := .binary .add a b

def expectedSharedStage1TileOps : List TileOpCall :=
  [swizzle10Call,
   clearCall `gate_logits_local,
   clearCall `up_logits_local,
   copyCall (.index `input [.atIndex (mulv `bx `block_token), .atIndex (mulv `k `block_dhidden)]) (idv `input_shared),
   copyCall (.index `shared_W_gate [.atIndex (mulv `by `block_dexpert), .atIndex (mulv `k `block_dhidden)]) (idv `W_gate_shared),
   copyCall (.index `shared_W_up [.atIndex (mulv `by `block_dexpert), .atIndex (mulv `k `block_dhidden)]) (idv `W_up_shared),
   gemmTB `input_shared `W_gate_shared `gate_logits_local,
   gemmTB `input_shared `W_up_shared `up_logits_local,
   copyCall (idv `up_logits_local) (.index `up_logits [.atIndex (mulv `bx `block_token), .atIndex (mulv `by `block_dexpert)])]

def expectedSharedStage2TileOps : List TileOpCall :=
  [swizzle10Call,
   clearCall `output_local,
   copyCall (.index `up_logits [.atIndex (mulv `bx `block_token), .atIndex (mulv `k `block_dexpert)]) (idv `up_logits_shared),
   copyCall (.index `shared_W_down [.atIndex (mulv `by `block_dhidden), .atIndex (mulv `k `block_dexpert)]) (idv `W_down_shared),
   gemmTB `up_logits_shared `W_down_shared `output_local,
   copyCall (idv `output_local) (.index `output [.atIndex (mulv `bx `block_token), .atIndex (mulv `by `block_dhidden)])]

private def sliceTile (idx step : Name) : Index :=
  .slice (some (mulv idx step)) (some (.binary .mul (addv (idv idx) (iv 1)) (idv step)))

private def sliceStart (base step : Name) : Index :=
  .slice (some (idv base)) (some (addv (idv base) (idv step)))

def expectedRoutedStage1TileOps : List TileOpCall :=
  [swizzle10Call,
   clearCall `gate_logits_local,
   clearCall `up_logits_local,
   copyCall (.index `input [sliceStart `m_start `block_token, sliceTile `k `block_dhidden]) (idv `input_shared),
   copyCall (.index `routed_expert_gate [.atIndex (idv `cur_group_idx), sliceTile `by `block_dexpert, sliceTile `k `block_dhidden]) (idv `routed_expert_gate_shared),
   gemmTB `input_shared `routed_expert_gate_shared `gate_logits_local,
   copyCall (.index `routed_expert_up [.atIndex (idv `cur_group_idx), sliceTile `by `block_dexpert, sliceTile `k `block_dhidden]) (idv `routed_expert_up_shared),
   gemmTB `input_shared `routed_expert_up_shared `up_logits_local]

def expectedRoutedStage2TileOps : List TileOpCall :=
  [swizzle10Call,
   clearCall `output_local,
   copyCall (.index `up_logits [sliceStart `m_start `block_token, sliceTile `k `block_dexpert]) (idv `up_logits_shared),
   copyCall (.index `routed_expert_down [.atIndex (idv `cur_group_idx), sliceTile `by `block_dhidden, sliceTile `k `block_dexpert]) (idv `routed_expert_down_shared),
   gemmTB `up_logits_shared `routed_expert_down_shared `output_local]

theorem moeForwardSharedStage1Program_tileOps :
    moeForwardSharedStage1Program.tileOps = .ok expectedSharedStage1TileOps := by
  unfold Program.tileOps
  rw [moeForwardSharedStage1Program_accepted]
  kernel_rfl

theorem moeForwardSharedStage2Program_tileOps :
    moeForwardSharedStage2Program.tileOps = .ok expectedSharedStage2TileOps := by
  unfold Program.tileOps
  rw [moeForwardSharedStage2Program_accepted]
  kernel_rfl

theorem moeForwardRoutedStage1Program_tileOps :
    moeForwardRoutedStage1Program.tileOps = .ok expectedRoutedStage1TileOps := by
  unfold Program.tileOps
  rw [moeForwardRoutedStage1Program_accepted]
  kernel_rfl

theorem moeForwardRoutedStage2Program_tileOps :
    moeForwardRoutedStage2Program.tileOps = .ok expectedRoutedStage2TileOps := by
  unfold Program.tileOps
  rw [moeForwardRoutedStage2Program_accepted]
  kernel_rfl

/-- All four single-launch stages decode their leading `T.use_swizzle(10)` call to valid
row-major swizzle config `⟨10, .row, true⟩` (`panelSize = 10 > 0`), and `eraseUseSwizzle`
drops only the leading swizzle call, preserving the exact ordered `T.clear` / `T.copy` / `T.gemm`
contracts. -/
theorem moeForward_all_stages_useSwizzle :
    SwizzleConfig.ofCall? swizzle10Call = some ⟨10, .row, true⟩ ∧
    (⟨10, .row, true⟩ : SwizzleConfig).Valid ∧
    (moeForwardSharedStage1Program.tileOps.map (·.head?.bind SwizzleConfig.ofCall?)) =
      .ok (some ⟨10, .row, true⟩) ∧
    (moeForwardSharedStage2Program.tileOps.map (·.head?.bind SwizzleConfig.ofCall?)) =
      .ok (some ⟨10, .row, true⟩) ∧
    (moeForwardRoutedStage1Program.tileOps.map (·.head?.bind SwizzleConfig.ofCall?)) =
      .ok (some ⟨10, .row, true⟩) ∧
    (moeForwardRoutedStage2Program.tileOps.map (·.head?.bind SwizzleConfig.ofCall?)) =
      .ok (some ⟨10, .row, true⟩) ∧
    eraseUseSwizzle expectedSharedStage1TileOps = expectedSharedStage1TileOps.tail ∧
    eraseUseSwizzle expectedSharedStage2TileOps = expectedSharedStage2TileOps.tail ∧
    eraseUseSwizzle expectedRoutedStage1TileOps = expectedRoutedStage1TileOps.tail ∧
    eraseUseSwizzle expectedRoutedStage2TileOps = expectedRoutedStage2TileOps.tail := by
  refine ⟨rfl, Or.inr (by decide), ?_, ?_, ?_, ?_, rfl, rfl, rfl, rfl⟩
  · rw [moeForwardSharedStage1Program_tileOps]; rfl
  · rw [moeForwardSharedStage2Program_tileOps]; rfl
  · rw [moeForwardRoutedStage1Program_tileOps]; rfl
  · rw [moeForwardRoutedStage2Program_tileOps]; rfl

/-! ### A3.5 `Program.loops` proofs for all 4 stages -/

private def upTo (binder : Name) (stop : Value) : LoopRange :=
  ⟨binder, .integer 0, stop, .integer 1⟩

private def ceildivV (a b : Name) : Value :=
  .call `T.ceildiv [.pos (idv a), .pos (idv b)]

theorem moeForwardSharedStage1Program_loops :
    (moeForwardSharedStage1Program.loops.map (·.map fun l => (l.schedule, l.ranges, l.parallelObligation?.isSome))) =
      .ok [
        (.pipelined (idv `num_stages), [upTo `k (ceildivV `dhidden `block_dhidden)], false),
        (.parallel, [upTo `i (idv `block_token), upTo `j (idv `block_dexpert)], true)
      ] := by
  unfold Program.loops
  rw [moeForwardSharedStage1Program_accepted]
  kernel_rfl

theorem moeForwardSharedStage2Program_loops :
    (moeForwardSharedStage2Program.loops.map (·.map fun l => (l.schedule, l.ranges, l.parallelObligation?.isSome))) =
      .ok [
        (.pipelined (idv `num_stages), [upTo `k (ceildivV `dexpert `block_dexpert)], false)
      ] := by
  unfold Program.loops
  rw [moeForwardSharedStage2Program_accepted]
  kernel_rfl

theorem moeForwardRoutedStage1Program_loops :
    (moeForwardRoutedStage1Program.loops.map (·.map fun l => (l.schedule, l.ranges, l.parallelObligation?.isSome))) =
      .ok [
        (.pipelined (idv `num_stages), [upTo `k (ceildivV `dhidden `block_dhidden)], false),
        (.parallel, [upTo `i (idv `block_token), upTo `j (idv `block_dexpert)], true),
        (.parallel, [upTo `i (idv `block_token), upTo `j (idv `block_dexpert)], true)
      ] := by
  unfold Program.loops
  rw [moeForwardRoutedStage1Program_accepted]
  kernel_rfl

theorem moeForwardRoutedStage2Program_loops :
    (moeForwardRoutedStage2Program.loops.map (·.map fun l => (l.schedule, l.ranges, l.parallelObligation?.isSome))) =
      .ok [
        (.pipelined (idv `num_stages), [upTo `k (ceildivV `dexpert `block_dexpert)], false),
        (.parallel, [upTo `i (idv `block_token), upTo `j (idv `block_dhidden)], true)
      ] := by
  unfold Program.loops
  rw [moeForwardRoutedStage2Program_accepted]
  kernel_rfl

/-- Erasing `T.Pipelined` via `LoopForm.erasePipelining` lowers every stage's K-loop to `.serial`
while keeping every `T.Parallel` loop intact. -/
theorem moeForward_all_stages_erasePipelining :
    (moeForwardSharedStage1Program.loops.map (·.map (·.erasePipelining.schedule))) =
      .ok [.serial, .parallel] ∧
    (moeForwardSharedStage2Program.loops.map (·.map (·.erasePipelining.schedule))) =
      .ok [.serial] ∧
    (moeForwardRoutedStage1Program.loops.map (·.map (·.erasePipelining.schedule))) =
      .ok [.serial, .parallel, .parallel] ∧
    (moeForwardRoutedStage2Program.loops.map (·.map (·.erasePipelining.schedule))) =
      .ok [.serial, .parallel] := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · unfold Program.loops; rw [moeForwardSharedStage1Program_accepted]; kernel_rfl
  · unfold Program.loops; rw [moeForwardSharedStage2Program_accepted]; kernel_rfl
  · unfold Program.loops; rw [moeForwardRoutedStage1Program_accepted]; kernel_rfl
  · unfold Program.loops; rw [moeForwardRoutedStage2Program_accepted]; kernel_rfl

/-! ## 3. Negative Control Theorems -/

/-- Negative control 1: binding `block_token := 0` in `math.ceil(group_sum / block_token)` fails
`Program.signature` with `"integer division by zero"` on the verbatim routed root and both
routed stages. -/
theorem moeForwardRouted_zero_block_token_error :
    (moeForwardRoutedProgram.bind (routedSymbolicBindings 1000 3 0 128 128 256 1) >>= Program.signature) =
      .error "integer division by zero" ∧
    (moeForwardRoutedStage1Program.bind (routedSymbolicBindings 1000 3 0 128 128 256 1) >>= Program.signature) =
      .error "integer division by zero" ∧
    (moeForwardRoutedStage2Program.bind (routedSymbolicBindings 1000 3 0 128 128 256 1) >>= Program.signature) =
      .error "integer division by zero" := by
  decide +kernel

/-- Negative control 2: binding `threads := 0` fails `Program.kernelContext` with the positive
thread-extent diagnostic on both shared and routed stages. -/
theorem moeForwardStage_zero_threads_error :
    (moeForwardSharedStage1Program.bind (sharedSymbolicBindings 128 128 128 0 1) >>= Program.kernelContext) =
      .error "a thread extent must be a positive literal; bind the program first" ∧
    (moeForwardRoutedStage1Program.bind (routedSymbolicBindings 1000 3 128 128 128 0 1) >>= Program.kernelContext) =
      .error "a thread extent must be a positive literal; bind the program first" :=
  ⟨by kernel_rfl, by kernel_rfl⟩

/-- Negative control 3: a mismatched `T.const` declaration (2 names for 3 binders) fails
`Program.signature` with the binder-count mismatch error. -/
private def mismatchedConstStage : Program := tilelang {
  @tilelang.jit(pass_configs={"tl.disable_warp_specialized": True}) def moe_bad_const(dtype): {
    dhidden, dexpert, num_tokens = T.const("dhidden, dexpert");
    @T.prim_func def main(input: T.Tensor((num_tokens, dhidden), dtype)): {
      with T.Kernel(1, threads=128) as bx: {
        T.clear(input)
      }
    };
    return main
  }
}

theorem moeForwardShared_mismatched_const_error :
    (mismatchedConstStage.bind [(`dtype, .ident `T.float16)] >>= Program.signature) =
      .error "the number of declared dimensions differs from the number of binders" := by
  decide +kernel

/-! ## 4. Axiom and Trust-Assumption Audits -/

#axiomsClean moeForwardSharedProgram_t1_rejected
#axiomsClean moeForwardRoutedProgram_t1_rejected
#axiomsClean moeForwardSharedProgram_second_launch_error
#axiomsClean moeForwardRoutedProgram_second_launch_error
#axiomsClean moeForwardSharedProgram_bind
#axiomsClean moeForwardRoutedProgram_bind
#axiomsClean moeForwardSharedProgram_signature
#axiomsClean moeForwardRoutedProgram_signature
#axiomsClean moeForwardRoutedProgram_signature_boundaries
#axiomsClean moeForwardSharedStage1Program_accepted
#axiomsClean moeForwardSharedStage2Program_accepted
#axiomsClean moeForwardRoutedStage1Program_accepted
#axiomsClean moeForwardRoutedStage2Program_accepted
#axiomsClean moeForwardSharedStage1Program_bind
#axiomsClean moeForwardSharedStage2Program_bind
#axiomsClean moeForwardRoutedStage1Program_bind
#axiomsClean moeForwardRoutedStage2Program_bind
#axiomsClean moeForwardSharedStage1Program_signature
#axiomsClean moeForwardSharedStage2Program_signature
#axiomsClean moeForwardRoutedStage1Program_signature
#axiomsClean moeForwardRoutedStage2Program_signature
#axiomsClean moeForwardSharedStage1Program_kernelContext
#axiomsClean moeForwardSharedStage2Program_kernelContext
#axiomsClean moeForwardRoutedStage1Program_kernelContext
#axiomsClean moeForwardRoutedStage2Program_kernelContext
#axiomsClean moeForwardSharedStage1Program_allocations
#axiomsClean moeForwardSharedStage2Program_allocations
#axiomsClean moeForwardRoutedStage1Program_allocations
#axiomsClean moeForwardRoutedStage2Program_allocations
#axiomsClean moeForwardSharedStage1Program_tileOps
#axiomsClean moeForwardSharedStage2Program_tileOps
#axiomsClean moeForwardRoutedStage1Program_tileOps
#axiomsClean moeForwardRoutedStage2Program_tileOps
#axiomsClean moeForward_all_stages_useSwizzle
#axiomsClean moeForwardSharedStage1Program_loops
#axiomsClean moeForwardSharedStage2Program_loops
#axiomsClean moeForwardRoutedStage1Program_loops
#axiomsClean moeForwardRoutedStage2Program_loops
#axiomsClean moeForward_all_stages_erasePipelining
#axiomsClean moeForwardRouted_zero_block_token_error
#axiomsClean moeForwardStage_zero_threads_error
#axiomsClean moeForwardShared_mismatched_const_error

#print_trust_assumptions moeForwardSharedProgram_t1_rejected
#print_trust_assumptions moeForwardRoutedProgram_t1_rejected
#print_trust_assumptions moeForwardSharedProgram_bind
#print_trust_assumptions moeForwardRoutedProgram_bind
#print_trust_assumptions moeForwardSharedProgram_signature
#print_trust_assumptions moeForwardRoutedProgram_signature
#print_trust_assumptions moeForwardSharedStage1Program_accepted
#print_trust_assumptions moeForwardSharedStage2Program_accepted
#print_trust_assumptions moeForwardRoutedStage1Program_accepted
#print_trust_assumptions moeForwardRoutedStage2Program_accepted
#print_trust_assumptions moeForwardSharedStage1Program_bind
#print_trust_assumptions moeForwardSharedStage2Program_bind
#print_trust_assumptions moeForwardRoutedStage1Program_bind
#print_trust_assumptions moeForwardRoutedStage2Program_bind
#print_trust_assumptions moeForwardSharedStage1Program_signature
#print_trust_assumptions moeForwardSharedStage2Program_signature
#print_trust_assumptions moeForwardRoutedStage1Program_signature
#print_trust_assumptions moeForwardRoutedStage2Program_signature
#print_trust_assumptions moeForwardSharedStage1Program_allocations
#print_trust_assumptions moeForwardSharedStage2Program_allocations
#print_trust_assumptions moeForwardRoutedStage1Program_allocations
#print_trust_assumptions moeForwardRoutedStage2Program_allocations
#print_trust_assumptions moeForwardSharedStage1Program_tileOps
#print_trust_assumptions moeForwardSharedStage2Program_tileOps
#print_trust_assumptions moeForwardRoutedStage1Program_tileOps
#print_trust_assumptions moeForwardRoutedStage2Program_tileOps
#print_trust_assumptions moeForward_all_stages_useSwizzle
#print_trust_assumptions moeForwardSharedStage1Program_loops
#print_trust_assumptions moeForwardSharedStage2Program_loops
#print_trust_assumptions moeForwardRoutedStage1Program_loops
#print_trust_assumptions moeForwardRoutedStage2Program_loops
#print_trust_assumptions moeForward_all_stages_erasePipelining
#print_trust_assumptions moeForwardRouted_zero_block_token_error
#print_trust_assumptions moeForwardStage_zero_threads_error
#print_trust_assumptions moeForwardShared_mismatched_const_error

end VeriTile.Bench.TileLang.FusedMoE
