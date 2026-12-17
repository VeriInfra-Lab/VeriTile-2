# Family C1 unsupported tasks

The primary launch is selected from the Python and Lean sources pinned by
the C1 rows of [ASSIGNMENT.tsv](../ASSIGNMENT.tsv).

The [additional C1 launches](../../fixture_specs/C1) run in the file interface tests.
They are outside the fixed GPU inventory for `seq-full-001`.

## FP16 launch coverage (#1430)

The five FP16-output launches round each binary64 result once at file
output, as described in
[InterpInterface.md §5](../../../../documents/InterpInterface.md#5-agreement-reporting-boundary-fp-06-and-fp16-output-codec-1430).
Each uses three live rows and checks every output cell against a CPU reference.

- [attention_kernel](../../fixture_specs/C1/attention_kernel.json) and
  [attention_kernel_aligned](../../fixture_specs/C1/attention_kernel_aligned.json) use FP16 with
  a 128-column relative bias. Only the first kernel scales the bias by
  log₂(e). Both specialize the dtype constexpr to FP16. The BF16 variants
  remain outside these launches.
- [attention_llama](../../fixture_specs/C1/attention_llama.json) takes causal FP16 K and V at start
  position zero. The FP8 byte variant remains outside this launch.
- [attention_forward_triton](../../fixture_specs/C1/attention_forward_triton.json) and
  [attn_fwd_causal](../../fixture_specs/C1/attn_fwd_causal.json) use FP32 inputs, FP16 output and
  head widths 96 and 128 respectively. The second launch applies a causal mask.

All five exercise 16 × 16 kernel tiles. The last three specialize the JIT
entry independently of the wrappers' larger blocks. These interpreter checks
establish no GPU launch or hardware rounding claim.

## Backward launch coverage (#900)

The two parallel kernels in each family call JIT procedures within the launch.
The four specs check all three gradient buffers, including a partial second chunk.

- [Rebased](parallel_attention_bwd.json) calls `_parallel_rebased_bwd_dq` and
  `_parallel_rebased_bwd_dkv`. Its [fused version](parallel_attention_bwd_fused.json)
  replaces the query procedure with `_parallel_rebased_bwd_dq_fused`.
- [Retention](parallel_retention_attention_bwd.json) calls `_parallel_retention_bwd_dq`
  and `_parallel_retention_bwd_dkv`. Its [fused version](parallel_retention_attention_bwd_fused.json)
  uses `_parallel_retention_bwd_dq_fused` and the same key/value procedure.
- The Lightning intra and inter specs and their candidate copies each launch separately.
  Inter consumes the intra gradient buffers in place and checks also the rows it leaves untouched.
- [Triton backward](triton_attention_bwd.json) takes pre-scaled DO and zero-initialized DQ.
  Its two key blocks exercise accumulation. As in the forward spec, expected values follow
  the interpreter's binary64 carrier with FP32 storage. This checks the kernel entry with
  supplied intermediate buffers, without calling the autograd wrapper.
