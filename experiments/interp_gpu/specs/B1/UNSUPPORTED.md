# Family B1 unsupported tasks

The primary launch is selected from the Python and Lean sources pinned by
the B1 rows of [ASSIGNMENT.tsv](../ASSIGNMENT.tsv), at
`VeriInfra-Lab/VeriTileBench@39f6669cd2d714c31940256a326b8b0373f5bb7f`.

The [additional B1 launches](../../fixture_specs/B1) run in the file interface tests.
They are outside the fixed GPU inventory for `seq-full-001`.

Under [#1430](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1430),
matmul launches keep the exact FP16 file encoder. The
[generator](../../../../tests/interp/fixtures/family_b1/generate.py) checks the
independent GEMM result against an FP16 round trip before writing the expected
tensor. The [file test](../../../../tests/interp/check_family_b1.py) also submits
an inexact product to the registered GEMM and checks that it is rejected.

The elementwise [rowwise dequantization](../../fixture_specs/B1/dequantize_rowwise.json) opts into
direct binary64-to-FP16 rounding under [#2072](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2072).
The host passes 1/127 as FP32. For input 127 and scale 1 + 3 × 2⁻¹¹, the
binary64 result rounds to `0x3c01`. An intermediate FP32 conversion would
land on a midpoint and produce `0x3c02`.

The new fixtures cover specific JIT specializations in the binary64 carrier.
They do not establish arbitrary-input agreement, autotuner choices or GPU
execution. The three kernels with optional Leaky ReLU use positive dot products
and the default no-activation branch. Their numeric `ACTIVATION = 0` selects
the same branch as the empty string in the typed source. The packed int4 launches use two groups and dyadic
scales. The two shared `matmul4_kernel` bodies are compared by AST.

Remaining limits include the F8 storage ABI and missing evaluator operations.
Exact FP16 copying does not supply any of these operations.

| Task | Reason |
| --- | --- |
| `f8_conversion_utils` | `kernel_f8_to_f16` reads F8 (E4M3 or E5M2) `X`, and the shared codec has no F8 decoder. Its FP16 `Y` output would be an exact copy. |
| `int8_dequant_matmul` | The int8 dot in `_int8_matmul_rowwise_dequantize` needs `CAlgebra.integerDot`, unavailable on the binary64 carrier before the FP16 store to `C`. |
| `int8_matmul_kernel` | The codec decodes uint8 `b_ptr` and encodes int32 `c_ptr`, but the interpreter does not run the body. `.to(tl.int8)` of FP32 `a` needs `CAlgebra.floatToInt`, and the int8 `tl.dot` needs `CAlgebra.integerDot`; the binary64 carrier provides neither. A probe that supplied both still failed, so a further unidentified limit remains. |
| `int8_matmul_quantization` | `quantize_int8_perrow_kernel` needs `CAlgebra.floatToInt` to convert FP32 values into int8 `a_ptr`. The binary64 carrier lacks it, independently of the FP16 scale output. |
| `int8_quantization` | The codec encodes int8 `X_int8`, but `reflect_kernel` rejects the source constexpr `C**-0.5 * 1.44269504` (`ConstexprFloat.eval`, a non-rational literal), even with `IS_Q = False`. `.to(tl.int8)` of FP32 values would also need `CAlgebra.floatToInt`, which the binary64 carrier does not provide. |
| `int_scaled_matmul` | The codec decodes int8 `a_ptr` and `b_ptr` and encodes int32 `c_ptr`, but the int8 `tl.dot` needs `CAlgebra.integerDot`, which the binary64 carrier does not provide. A probe that supplied it ran the launch. |
| `quant_transpose_kernel` | The codec encodes int8 `B`, but `_quantize_global_transpose` computes it with `libdevice.llrint`, and `QExpr.llrint` has no evaluator in `VeriTile/Interp/EvalOp.lean`. |
| `quantize_copy_kv` | `_fwd_kernel_destindex_copy_quantize_kv` converts FP32 to int8 `Out` using `.to(tl.int8)`. The binary64 carrier lacks `CAlgebra.floatToInt`, independently of the FP16 scale output. |
| `quantize_global` | The codec encodes int8 `output_ptr`, but `_quantize_global_repaired` computes it with `libdevice.llrint`, and `QExpr.llrint` has no evaluator in `VeriTile/Interp/EvalOp.lean`. |
| `quantize_kv_copy` | The codec decodes int32 `Dest_loc` and encodes int8 `Out`. But `Out` comes from `.to(tl.int8)` of FP32 values, which needs `CAlgebra.floatToInt`, and the binary64 carrier does not provide it. A probe that supplied a truncating `floatToInt` ran the launch. |
| `quantize_kv_transform` | The codec decodes int32 `Dest_loc` and encodes int8 `Out`. But `Out` comes from `.to(tl.int8)` of FP32 values, which needs `CAlgebra.floatToInt`, and the binary64 carrier does not provide it. A probe that supplied a truncating `floatToInt` ran the launch. |
| `rms_matmul_rbe` | The RMS sum of squares calls `tl.extra.cuda.libdevice.pow(x.to(tl.float32), 2)`. The binary64 carrier does not implement `CAlgebra.libdevicePowi`. See the controlled probe below. |
| `rms_rbe_matmul` | The shared RMS callee needs the same missing `CAlgebra.libdevicePowi` for exponent 2. The standalone rotary kernel remains registered separately. |
| `rowwise_quantization_triton` | `_quantize_rowwise` uses `libdevice.llrint` to compute int8 `output_ptr`. `QExpr.llrint` has no evaluator in `VeriTile/Interp/EvalOp.lean`, independently of the FP16 scale output. |
| `triton_linear_activation` | `kernel_fma` binds the source constants `sqrt2pi` and `sqrt2` to `math.sqrt(2.0 / math.pi)` and `math.sqrt(2.0)` (`TritonLinearActivation.signature`). For an FP32 launch with `ACTIVATION = "relu"`, `reflect_kernel` rejects the specialization with `reflect_kernel: non-rational literal √2.0`, because `VeriTile.Interp.Reflect` accepts only literals built from numerals, rational casts, `-`, `+`, `*` and `/`. The task's FP32 storage is otherwise inside the file ABI. |

The three RMS probes used one token at position zero, FP16 weights, a mean
square of 1, EPS = 3 and THETA = 10000. After exposing the fixed HEAD_DIM
numeral and argument projections by definitional reduction, all three
mirrors reflected. Each standard binary64 execution failed before file
output. In a diagnostic carrier providing only the missing square for
exponent 2, the two single outputs and all three QKV outputs matched the
independent FP16 values exactly. This diagnostic carrier is unregistered.

## Secondary launches from #1386

The primary-task counts above stay separate from the additional launches in
[#900](https://github.com/VeriInfra-Lab/VeriTile-2/issues/900). Source line
numbers below refer to the same VeriTileBench pin as the primary table.

| Task and entry | Coverage or exact limit |
| --- | --- |
| `bmm_chunk_fwd._clear_causal_upper` | [In-place launch](bmm_chunk_fwd_clear_upper.json) with distinct nonzero inputs above and below the diagonal. |
| `matmul_dequant_int4.dequantize_kernel` and `matmul_dequantize.dequantize_kernel` | [First](matmul_dequant_int4_unpack.json) and [second](matmul_dequantize_unpack.json) FP32 launches share the same body, checked by AST. Both support the selected 64×32 specialization. The former file has no separate `matmul_kernel` declaration. |
| `matmul_dequantize.matmul_kernel` | The [S2 launch](../../fixture_specs/B1/matmul_dequantize_s2.json) checks the direct store with `SPLIT_K = 1`. The atomic branch has no fixture here. |
| `int8_matmul_quantization.matmul_kernel` | Both dot operands are int8. The binary64 carrier lacks `CAlgebra.integerDot` even for caller-provided FP32 output. |
| `rms_matmul_rbe.rms_matmul_rbe_qkv` | All three projections call the RMS callee and need the missing `CAlgebra.libdevicePowi` operation. |
| `rms_rbe_matmul.rbe_triton` and `get_freq_multi_tokens` | The [rotary launch](rms_rbe_matmul_rotary.json) calls the frequency helper at line 47. The helper returns two tensors to its caller and has no separate grid or output pointer. |

The scope here follows the original-entry convention. Comparison copies
such as `dequantize_kernel_unit_stride`, `dequantize_kernel_scalar_address`
and `batched_vecmat_block_first` have no independent registration in this batch.
