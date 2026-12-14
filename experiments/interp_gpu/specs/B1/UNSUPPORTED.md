# Family B1 unsupported tasks

The primary launch is selected from the Python and Lean sources pinned by
the B1 rows of [ASSIGNMENT.tsv](../ASSIGNMENT.tsv), at
`VeriInfra-Lab/VeriTileBench@39f6669cd2d714c31940256a326b8b0373f5bb7f`.
The tasks below are not vendored, unless another task imports their files.

Since #1391, the shared file codec of `veritile-run`
(`VeriTile/Interp/Run/FileProgram.lean`) decodes FP32, FP64, FP16, BF16, int8,
int32, int64, uint8 and bool inputs. It encodes FP32, FP64 and BF16 outputs,
and it copies FP16 and integer outputs exactly. A value that the output type
cannot hold fails instead of being rounded. It has no F8 decoder or encoder.
Each row below names the remaining limit of the primary launch. That limit is
either the shared codec (F8 storage, or computed FP16 outputs; owner question
`#1430` was answered as **mixed** on 2026-12-14 — matmul-class keeps exact
fixture-backed copies, softmax/attention/similar uses a rounding encoder —
with implementation deferred to the next interpreter batch, see
[InterpInterface.md §5](../../../../documents/InterpInterface.md#5-agreement-reporting-boundary-fp-06-and-fp16-output-codec-1430))
or the interpreter. The binary64 fallback of decision 2a changes the
arithmetic, not this ABI, and an FP32 buffer in place of the source storage
would not exercise the source entry.

| Task | Reason |
| --- | --- |
| `dequantize_rowwise` | `_dequantize_rowwise_repaired` reads int8 `x_ptr`, which the codec decodes, but writes computed FP16 values to `output_ptr`. They need FP16 rounding, and the codec only copies exact FP16 values. Whether the shared codec should round FP16 outputs is open owner question #1430. |
| `f8_conversion_utils` | `kernel_f8_to_f16` reads F8 (E4M3 or E5M2) `X`, and the shared codec has no F8 decoder. Its FP16 `Y` output would be an exact copy. |
| `int8_dequant_matmul` | `_int8_matmul_rowwise_dequantize` writes computed FP16 values to `C`, which need FP16 rounding. Whether the shared codec should round FP16 outputs is open owner question #1430. Its int8 `tl.dot` also needs `CAlgebra.integerDot`, which the binary64 carrier does not provide. |
| `int8_matmul_kernel` | The codec decodes uint8 `b_ptr` and encodes int32 `c_ptr`, but the interpreter does not run the body. `.to(tl.int8)` of FP32 `a` needs `CAlgebra.floatToInt`, and the int8 `tl.dot` needs `CAlgebra.integerDot`; the binary64 carrier provides neither. A probe that supplied both still failed, so a further unidentified limit remains. |
| `int8_matmul_quantization` | `quantize_int8_perrow_kernel` writes int8 `a_ptr` from `.to(tl.int8)` of FP32 values, which needs `CAlgebra.floatToInt` (absent from the binary64 carrier). It also writes computed FP16 scales to `as_ptr`, which need FP16 rounding. Whether the shared codec should round FP16 outputs is open owner question #1430. |
| `int8_quantization` | The codec encodes int8 `X_int8`, but `reflect_kernel` rejects the source constexpr `C**-0.5 * 1.44269504` (`ConstexprFloat.eval`, a non-rational literal), even with `IS_Q = False`. `.to(tl.int8)` of FP32 values would also need `CAlgebra.floatToInt`, which the binary64 carrier does not provide. |
| `int_scaled_matmul` | The codec decodes int8 `a_ptr` and `b_ptr` and encodes int32 `c_ptr`, but the int8 `tl.dot` needs `CAlgebra.integerDot`, which the binary64 carrier does not provide. A probe that supplied it ran the launch. |
| `matmul_dequant_int4` | `matmul4_kernel` reads FP16 `a_ptr` and `scales_ptr` and writes FP16 `c_ptr`; the host requires FP16 for these tensors. The codec decodes FP16 inputs, but the computed FP16 `c_ptr` values need FP16 rounding. Whether the shared codec should round FP16 outputs is open owner question #1430. The secondary [`dequantize_kernel`](matmul_dequant_int4_unpack.json) runs with FP32 storage and int32 packed weights. |
| `matmul_dequantize` | `matmul4_kernel` reads FP16 `a_ptr` and writes FP16 `c_ptr`; the host requires FP16 for both. The computed FP16 `c_ptr` values need FP16 rounding. Whether the shared codec should round FP16 outputs is open owner question #1430. The secondary [`dequantize_kernel`](matmul_dequantize_unpack.json) runs with FP32 storage and int32 packed weights. |
| `matmul_dequantize_int4` | `matmul4_kernel` reads FP16 `a_ptr` and `scales_ptr` and writes FP16 `c_ptr`; the host requires FP16 for these tensors. The computed FP16 `c_ptr` values need FP16 rounding. Whether the shared codec should round FP16 outputs is open owner question #1430. |
| `matmul_leakyrelu` | `matmul_kernel` writes computed FP16 values to `c_ptr` in every storage instantiation. They need FP16 rounding. Whether the shared codec should round FP16 outputs is open owner question #1430. |
| `matmul_leakyrelu_fp8` | `matmul_kernel` writes computed FP16 values to `c_ptr`, which need FP16 rounding. Whether the shared codec should round FP16 outputs is open owner question #1430. |
| `matmul_persistent_triton` | `matmul_kernel_persistent` is kept only at FP16 or F8E4 storage for `a_ptr`, `b_ptr` and `c_ptr`. The FP16 instantiation writes computed FP16 values, which need FP16 rounding (open owner question #1430), and the shared codec has no F8 decoder. |
| `matmul_triton_autotune` | `matmul_kernel` writes computed FP16 values to `c_ptr` in every storage instantiation. They need FP16 rounding. Whether the shared codec should round FP16 outputs is open owner question #1430. |
| `quant_transpose_kernel` | The codec encodes int8 `B`, but `_quantize_global_transpose` computes it with `libdevice.llrint`, and `QExpr.llrint` has no evaluator in `VeriTile/Interp/EvalOp.lean`. |
| `quantize_copy_kv` | `_fwd_kernel_destindex_copy_quantize_kv` writes int8 `Out` from `.to(tl.int8)` of FP32 values, which needs `CAlgebra.floatToInt` (absent from the binary64 carrier). It also writes computed FP16 values to `Out_scale`, which need FP16 rounding. Whether the shared codec should round FP16 outputs is open owner question #1430. |
| `quantize_global` | The codec encodes int8 `output_ptr`, but `_quantize_global_repaired` computes it with `libdevice.llrint`, and `QExpr.llrint` has no evaluator in `VeriTile/Interp/EvalOp.lean`. |
| `quantize_kv_copy` | The codec decodes int32 `Dest_loc` and encodes int8 `Out`. But `Out` comes from `.to(tl.int8)` of FP32 values, which needs `CAlgebra.floatToInt`, and the binary64 carrier does not provide it. A probe that supplied a truncating `floatToInt` ran the launch. |
| `quantize_kv_transform` | The codec decodes int32 `Dest_loc` and encodes int8 `Out`. But `Out` comes from `.to(tl.int8)` of FP32 values, which needs `CAlgebra.floatToInt`, and the binary64 carrier does not provide it. A probe that supplied a truncating `floatToInt` ran the launch. |
| `rms_matmul_rbe` | `rms_matmul_rbe` is kept only with FP16 or int8 `w_ptr` and `rms_w_ptr`, and with an FP16 or F8E5 `out_ptr`. The codec decodes those weights, but the computed FP16 output needs FP16 rounding (open owner question #1430), and the shared codec has no F8 encoder. |
| `rms_rbe_matmul` | `rms_matmul_rbe` instantiates the same signature as `rms_matmul_rbe`, with FP16 or int8 weights and an FP16 or F8E5 output (`RmsRbeMatmul.TypedSource.source`). The computed FP16 output needs FP16 rounding (open owner question #1430), and the shared codec has no F8 encoder. |
| `rowwise_quantization_triton` | `_quantize_rowwise` computes int8 `output_ptr` with `libdevice.llrint`, which has no evaluator (`QExpr.llrint` in `VeriTile/Interp/EvalOp.lean`), and writes computed FP16 values to `output_maxs`, which need FP16 rounding. Whether the shared codec should round FP16 outputs is open owner question #1430. |
| `triton_linear_activation` | `kernel_fma` binds the source constants `sqrt2pi` and `sqrt2` to `math.sqrt(2.0 / math.pi)` and `math.sqrt(2.0)` (`TritonLinearActivation.signature`). For an FP32 launch with `ACTIVATION = "relu"`, `reflect_kernel` rejects the specialization with `reflect_kernel: non-rational literal √2.0`, because `VeriTile.Interp.Reflect` accepts only literals built from numerals, rational casts, `-`, `+`, `*` and `/`. The task's FP32 storage is otherwise inside the file ABI. |
| `triton_matmul` | `matmul_kernel_repaired` is kept only at FP16 or F8E4 storage (`TritonMatmul.FPValue.Storage`). The FP16 instantiation writes computed FP16 values, which need FP16 rounding (open owner question #1430), and the shared codec has no F8 decoder. |

## Secondary launches from #1386

The primary-task counts above stay separate from the additional launches in
[#900](https://github.com/VeriInfra-Lab/VeriTile-2/issues/900). Source line
numbers below refer to the same VeriTileBench pin as the primary table.

| Task and entry | Coverage or exact limit |
| --- | --- |
| `bmm_chunk_fwd._clear_causal_upper` | [In-place launch](bmm_chunk_fwd_clear_upper.json) with distinct nonzero inputs above and below the diagonal. |
| `matmul_dequant_int4.dequantize_kernel` and `matmul_dequantize.dequantize_kernel` | [First](matmul_dequant_int4_unpack.json) and [second](matmul_dequantize_unpack.json) FP32 launches share the same body, checked by AST. Both support the selected 64×32 specialization. The former file has no separate `matmul_kernel` declaration. |
| `matmul_dequantize.matmul_kernel` | The S2 wrapper requires FP16 output even on the FP32 input route (lines 156–162 and 379–389). The computed dot product needs output rounding, pending #1430. |
| `int8_matmul_quantization.matmul_kernel` | Both inputs to the dot at line 279 use int8. The binary64 carrier lacks `CAlgebra.integerDot`, including on the caller-provided FP32 output path. The default output also requires FP16 rounding (#1430). |
| `rms_matmul_rbe.rms_matmul_rbe_qkv` | The wrapper allocates Q in FP16 at line 408. The three projections compute new values, so exact FP16 copying cannot satisfy the Q output contract (#1430). |
| `rms_rbe_matmul.rbe_triton` and `get_freq_multi_tokens` | The [rotary launch](rms_rbe_matmul_rotary.json) calls the frequency helper at line 47. The helper returns two tensors to its caller and has no separate grid or output pointer. |

The scope here follows the original-entry convention. Comparison copies
such as `dequantize_kernel_unit_stride`, `dequantize_kernel_scalar_address`
and `batched_vecmat_block_first` have no independent registration in this batch.
