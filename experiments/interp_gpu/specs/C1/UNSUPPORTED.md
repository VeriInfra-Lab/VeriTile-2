# Family C1 unsupported tasks

The primary launch is selected from the Python and Lean sources pinned by
the C1 rows of [ASSIGNMENT.tsv](../ASSIGNMENT.tsv).

Note (2026-12-14): Owner question `#1430` has since been answered as **mixed**
(softmax/attention/similar kernels use a rounding FP16 encoder, documented as
RNE of a binary64 result; see
[InterpInterface.md §5](../../../../documents/InterpInterface.md#5-agreement-reporting-boundary-fp-06-and-fp16-output-codec-1430)),
with implementation deferred to the next interpreter batch.

| Task | Reason |
| --- | --- |
| `attention_kernel` | Both pinned entrypoints take FP16 or BF16 `Q`, `K`, `V` and output storage (`Storage.fp16`/`Storage.bf16` in the Lean signature; the Python wrapper rejects any other dtype). Since #1391 the shared file codec in `VeriTile/Interp/Run/FileProgram.lean` decodes FP16 and BF16 inputs and encodes BF16 outputs, but it copies FP16 outputs only when they are exact, so the FP16 instantiation needs FP16 rounding. Whether the shared codec should round FP16 outputs is open owner question #1430. The BF16 instantiation is within the codec but has not been registered or run. |
| `attention_kernel_aligned` | `_fwd_kernel_aligned_fp16` and `_fwd_kernel_aligned_bf16` take FP16 or BF16 `Q`, `K`, `V`, `B0` and `Out`. The shared file codec decodes both since #1391, but the FP16 kernel's computed `Out` needs FP16 rounding. Whether the shared codec should round FP16 outputs is open owner question #1430. The BF16 kernel is within the codec but has not been registered or run. |
| `attention_llama` | The pinned kernel takes FP16 `Q`, `K`, `V` and `Out` (the Python wrapper also accepts int8 `K`/`V` bytes). The shared file codec decodes FP16 and int8 inputs since #1391, but the computed FP16 `Out` needs FP16 rounding. Whether the shared codec should round FP16 outputs is open owner question #1430. |
| `attention_forward_triton` | The primary `originalKernel` stores `acc.to(Out.type.element_ty)` into FP16 `Out` storage (`("Out",.fp16)` in the Lean signature), and the shared file codec (`resultTensor` in `VeriTile/Interp/Run/FileProgram.lean`) copies FP16 outputs only when they are exact, so the computed `Out` needs FP16 rounding. Whether the shared codec should round FP16 outputs is open owner question #1430. Its `tl.dot(p, v, out_dtype=tl.float16)` is no longer a blocker: the binary64 carrier accepts an `out_dtype` naming the result channel since #1384. No launch was registered, so the kernel was not run. |
| `attn_fwd_causal` | The primary `repairedKernel` stores computed values into FP16 `Out` storage, which need FP16 rounding (see `attention_forward_triton`). Its `tl.dot(p, v, out_dtype=tl.float16)` is no longer a blocker: the binary64 carrier accepts an `out_dtype` naming the result channel since #1384. No launch was registered, so the kernel was not run. |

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
