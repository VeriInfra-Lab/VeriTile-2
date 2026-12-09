# Family C1 unsupported tasks

The primary launch is selected from the Python and Lean sources pinned by
the C1 rows of [ASSIGNMENT.tsv](../ASSIGNMENT.tsv).

| Task | Reason |
| --- | --- |
| `attention_kernel` | Both pinned entrypoints take FP16 or BF16 `Q`, `K`, `V` and output storage (`Storage.fp16`/`Storage.bf16` in the Lean signature; the Python wrapper rejects any other dtype). The `veritile-run` file executor in `VeriTile/Interp/Run/FileProgram.lean` decodes only FP32, FP64, int32 and int64 inputs (`inputSupported`) and has no FP16 result encoder (`resultTensor`). |
| `attention_kernel_aligned` | `_fwd_kernel_aligned_fp16` and `_fwd_kernel_aligned_bf16` take FP16 or BF16 `Q`, `K`, `V`, `B0` and `Out`, which the file executor cannot decode (`inputSupported`), and it has no FP16 result encoder. |
| `attention_llama` | The pinned kernel takes FP16 `Q`, `K`, `V` and `Out` (the Python wrapper also accepts int8 `K`/`V` bytes). The file executor decodes neither FP16 nor int8 inputs and has no FP16 result encoder. |
| `attention_forward_triton` | The primary `originalKernel` inlines `_attn_fwd_inner`, which computes `acc += tl.dot(p, v, out_dtype=tl.float16)`. The DSL keeps `outDType := some fp16` in the dot options, and the binary64 carrier's dot (`ieeeDot` in `VeriTile/Interp/Carrier/Float.lean`) accepts only options without `out_dtype`; the source-rounded carrier has no dot. `Out` is also FP16 storage, which `resultTensor` cannot encode. |
| `attention_fwd_triton2` | The primary `originalKernel` inlines `_attn_fwd_inner`, which computes `acc += tl.dot(p, v, out_dtype=tl.float16)`; the binary64 carrier rejects a dot with `out_dtype` (see `attention_forward_triton`). |
| `attn_fwd_causal` | The primary `repairedKernel` inlines `_attn_fwd_inner`, which computes `acc += tl.dot(p, v, out_dtype=tl.float16)`; the binary64 carrier rejects a dot with `out_dtype` (see `attention_forward_triton`). `Out` is also FP16 storage, which `resultTensor` cannot encode. |
| `attn_fwd_triton` | The primary `originalKernel` inlines `_attn_fwd_inner_repaired`, which computes `acc += tl.dot(p, v.to(tl.float16), out_dtype=tl.float16)`; the binary64 carrier rejects a dot with `out_dtype` (see `attention_forward_triton`). |
| `mixed_sparse_attention` | The primary `MixedSparseAttention.Whole002.TypedSource.FP16.sourceKernel` (and every other pinned declaration) reads `seqlens`, `block_count`, `block_offset`, `column_count` and `column_index` through `with_triton_natural_reads`, so those loads have tile dtype `nat`. `resolveInputTags` in `VeriTile/Interp/Run/FileProgram.lean` accepts int32 or int64 file storage only for `int` loads; a registered launch was rejected with `input seqlens has int32 storage, but kernel loads nat`. |
