# Family B1 unsupported tasks

The primary launch is selected from the Python and Lean sources pinned by
the B1 rows of [ASSIGNMENT.tsv](../ASSIGNMENT.tsv), at
`VeriInfra-Lab/VeriTileBench@39f6669cd2d714c31940256a326b8b0373f5bb7f`.
The tasks below are not vendored.

Except for `triton_linear_activation`, every reason is the file ABI of `veritile-run`. In
`VeriTile/Interp/Run/FileProgram.lean`, `runFiles` decodes only FP32, FP64,
int32 and int64 input tensors, and `resultTensor` encodes only FP32, FP64 and
BF16 outputs. Each listed launch reads or writes a port of another storage
type in every source instantiation the pinned Lean keeps, or the host
wrapper requires one. The binary64 fallback of decision 2a changes the
arithmetic, not this ABI, and an FP32 buffer in place of the source storage
would not exercise the source entry.

| Task | Reason |
| --- | --- |
| `bgmv_expand_slice` | `_bgmv_expand_slice_kernel` reads FP16 `lora_ptr` (`BgmvExpandSlicePhysicalTileChecked.Pasted.callSignature`). |
| `bgmv_shrink_kernel` | `_bgmv_shrink_kernel` is kept only at FP16 and BF16 `input_ptr` and `lora_ptr` (`BgmvShrinkKernelPhysical.Kernels.originalFP16`, `originalBF16`). |
| `dequantize_matmul` | `dequantize_kernel` reads int8 `b_ptr`. |
| `dequantize_rowwise` | `_dequantize_rowwise_repaired` reads int8 `x_ptr` and writes FP16 `output_ptr`. |
| `f8_conversion_utils` | `kernel_f8_to_f16` reads F8 (E4M3 or E5M2) `X` and writes FP16 `Y`. |
| `fp4_to_bf16` | `triton_f4_to_bf16_kernel_repaired` reads uint8 packed FP4 `x_ptr`. Its BF16 output is encodable. |
| `int8_dequant_matmul` | `_int8_matmul_rowwise_dequantize` reads int8 `A` and `B` and writes FP16 `C`. |
| `int8_matmul_kernel` | `matmul_kernel` reads uint8 `b_ptr` and writes int32 `c_ptr`. |
| `int8_matmul_quantization` | `quantize_int8_perrow_kernel` writes int8 `a_ptr` and FP16 `as_ptr`. |
| `int8_quantization` | `_per_block_int8_repaired` writes int8 `X_int8`. |
| `int_scaled_matmul` | `matmul_kernel_with_block_pointers` reads int8 `a_ptr` and `b_ptr` and writes int32 `c_ptr`. |
| `lora_expand_gemv` | `_bgmv_expand_kernel` reads FP16 or BF16 `lora_ptr` in every kept profile (`LoraExpandGemv.Branches.weightFormat`); the host requires FP16 weights. |
| `matmul_dequant_int4` | `matmul4_kernel` reads FP16 `a_ptr` and `scales_ptr` and writes FP16 `c_ptr`; the host requires FP16 for these tensors. The secondary `dequantize_kernel` (FP32 storage, int32 packed weights) is inside the ABI; it is a secondary entrypoint and is deferred to #900 under convention 3a. |
| `matmul_dequantize` | `matmul4_kernel` reads FP16 `a_ptr` and writes FP16 `c_ptr`; the host requires FP16 for both. The secondary `dequantize_kernel` (FP32 storage, int32 packed weights) is inside the ABI; it is a secondary entrypoint and is deferred to #900 under convention 3a. |
| `matmul_dequantize_int4` | `matmul4_kernel` reads FP16 `a_ptr` and `scales_ptr` and writes FP16 `c_ptr`; the host requires FP16 for these tensors. |
| `matmul_leakyrelu` | `matmul_kernel` writes FP16 `c_ptr` in every storage instantiation. |
| `matmul_leakyrelu_fp8` | `matmul_kernel` writes FP16 `c_ptr`. |
| `matmul_persistent_triton` | `matmul_kernel_persistent` is kept only at FP16 or F8E4 storage for `a_ptr`, `b_ptr` and `c_ptr`. |
| `matmul_tma` | `matmul_tma_load_store` is instantiated with FP16 `a_ptr` and `b_ptr` (`MatmulTma.FPValue.source`). |
| `matmul_triton_autotune` | `matmul_kernel` writes FP16 `c_ptr` in every storage instantiation. |
| `quant_transpose_kernel` | `_quantize_global_transpose` writes int8 `B`. |
| `quantize_copy_kv` | `_fwd_kernel_destindex_copy_quantize_kv` writes int8 `Out` and FP16 `Out_scale`. |
| `quantize_global` | `_quantize_global_repaired` writes int8 `output_ptr`. |
| `quantize_kv_copy` | `_fwd_kernel_destindex_copy_quantize_kv` writes int8 `Out`. |
| `quantize_kv_transform` | `_fwd_kernel_destindex_copy_quantize_kv` writes int8 `Out`. |
| `rms_matmul_rbe` | `rms_matmul_rbe` is kept only with FP16 or int8 `w_ptr` and `rms_w_ptr`, and FP16 or F8E5 `out_ptr`. |
| `rms_rbe_matmul` | `rms_matmul_rbe` instantiates the same signature as `rms_matmul_rbe`, with FP16 or int8 weights and an FP16 or F8E5 output (`RmsRbeMatmul.TypedSource.source`). |
| `rowwise_quantization_triton` | `_quantize_rowwise` writes int8 `output_ptr` and FP16 `output_maxs`. |
| `sgmv_expand_slice` | `_sgmv_expand_slice_kernel_repaired` reads FP16 or BF16 `lora_ptr` in every kept instantiation. |
| `triton_linear_activation` | `kernel_fma` binds the source constants `sqrt2pi` and `sqrt2` to `math.sqrt(2.0 / math.pi)` and `math.sqrt(2.0)` (`TritonLinearActivation.signature`). For an FP32 launch with `ACTIVATION = "relu"`, `reflect_kernel` rejects the specialization with `reflect_kernel: non-rational literal √2.0`, because `VeriTile.Interp.Reflect` accepts only literals built from numerals, rational casts, `-`, `+`, `*` and `/`. The task's FP32 storage is otherwise inside the file ABI. |
| `triton_matmul` | `matmul_kernel_repaired` is kept only at FP16 or F8E4 storage (`TritonMatmul.FPValue.Storage`). |
