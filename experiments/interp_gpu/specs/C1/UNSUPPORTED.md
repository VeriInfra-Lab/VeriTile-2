# Family C1 unsupported tasks

The primary launch is selected from the Python and Lean sources pinned by
the C1 rows of [ASSIGNMENT.tsv](../ASSIGNMENT.tsv).

| Task | Reason |
| --- | --- |
| `attention_kernel` | Both pinned entrypoints take FP16 or BF16 `Q`, `K`, `V` and output storage (`Storage.fp16`/`Storage.bf16` in the Lean signature; the Python wrapper rejects any other dtype). The `veritile-run` file executor in `VeriTile/Interp/Run/FileProgram.lean` decodes only FP32, FP64, int32 and int64 inputs (`inputSupported`) and has no FP16 result encoder (`resultTensor`). |
| `attention_kernel_aligned` | `_fwd_kernel_aligned_fp16` and `_fwd_kernel_aligned_bf16` take FP16 or BF16 `Q`, `K`, `V`, `B0` and `Out`, which the file executor cannot decode (`inputSupported`), and it has no FP16 result encoder. |
| `attention_llama` | The pinned kernel takes FP16 `Q`, `K`, `V` and `Out` (the Python wrapper also accepts int8 `K`/`V` bytes). The file executor decodes neither FP16 nor int8 inputs and has no FP16 result encoder. |
| `attention_forward_triton` | The primary `originalKernel` stores `acc.to(Out.type.element_ty)` into FP16 `Out` storage (`("Out",.fp16)` in the Lean signature), and the file executor's `resultTensor` in `VeriTile/Interp/Run/FileProgram.lean` has no FP16 encoder. Its `tl.dot(p, v, out_dtype=tl.float16)` is no longer a blocker: the binary64 carrier accepts an `out_dtype` naming the result channel since #1384. No launch was registered, so the kernel was not run. |
| `attn_fwd_causal` | The primary `repairedKernel` stores into FP16 `Out` storage, which `resultTensor` cannot encode (see `attention_forward_triton`). Its `tl.dot(p, v, out_dtype=tl.float16)` is no longer a blocker: the binary64 carrier accepts an `out_dtype` naming the result channel since #1384. No launch was registered, so the kernel was not run. |
