# Sequential comparison on the registered launch shapes

[Issue #138](https://github.com/VeriInfra-Lab/VeriTile-2/issues/138) · [Request](../batches/seq-full-001/batch.json) · [Per-spec review](../batches/seq-full-001/bindings.json) · [Reference hashes](../batches/seq-full-001/references.json)

**The batch failed.** Of 506 cases, 471 passed all required checks, 32 had
numerical mismatches and three did not compile. Of 733 requested tensors,
730 came back: **252 were bit-identical** (exact raw bytes), **438 passed
within tolerance** (passing all required checks without byte equality,
including 52 `/special` tensors with `max_ulp == 0` that differed only in
NaN payload or zero sign), and **43 failed** (40 numerical mismatches plus 3
missing tensors from the three `B1/rms_rbe_matmul_rotary` compilation errors).
All measured write footprints and exact integer comparisons matched. There were
1,995 disagreements on NaN or signed infinity and 20 finite errors over the
gate. The stricter FP32 diagnostic flagged 4,252 cells in 28 tensors, 19 of
which passed the required checks. No threshold was changed.

**Claim boundary (FP-06):** The executable reference computes in binary64 and
rounds at the output (with supported FP32/BF16 kernels using the source-rounded
carrier where admitted). Agreement with the GPU is reported at a
relative-and-absolute tolerance of `1e-2` (`|gpu − ref| ≤ 1e-2 + 1e-2 × |ref|`),
on registered inputs, for 471 of 506 cases; 252 of 733 tensors were
bit-identical. **This is a measurement, not a theorem.**

| Family | Cases | Expected tensors | Bit-identical | Within-tolerance | Failed |
| --- | ---: | ---: | ---: | ---: | ---: |
| A1 | 84 | 96 | 45 | 49 | 2 |
| A2 | 114 | 186 | 57 | 127 | 2 |
| B1 | 34 | 34 | 12 | 17 | 5 |
| B2 | 54 | 72 | 54 | 18 | 0 |
| C1 | 24 | 30 | 0 | 27 | 3 |
| C2 | 118 | 219 | 11 | 177 | 31 |
| Examples | 78 | 96 | 73 | 23 | 0 |
| Total | 506 | 733 | 252 | 438 | 43 |

`Failed` combines numerical mismatches (40 tensors) and missing outputs from
compilation errors (3 tensors in `B1`, all from `B1/rms_rbe_matmul_rotary`).
The three columns `Bit-identical`, `Within-tolerance`, and `Failed` are
mutually exclusive and sum to `Expected tensors` in every row (`252 + 438 + 43 = 733`).

The [GPU return](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1597#issuecomment-7693205123)
ran the [request revision](https://github.com/VeriInfra-Lab/VeriTile-2/commit/c815bc453bb082c202161a453b1fd506ed17ea15)
on one H800 PCIe (sm_90) on 2026-12-14 with driver 565.57.01, CUDA 12.6,
PyTorch 2.9.1+cu126 and Triton 3.5.1. The
[raw bundle](https://github.com/VeriInfra-Lab/VeriTile-2/tree/abcd7c26db5e0516fa748fe4754fcfa16750102f/results/seq-full-001)
was read unchanged. All 2,251 files matched their Git blobs. The manifest
SHA-256 was `5bdd94ba469ffba68b4f15e1f1a1836975d0c9c502aa5966ea8525a57a931e44`.
The development-side replay regenerated 667 reference cases and 1,003
tensors including CPU-only cases. The request, input hashes including the
three failed launches, output hashes, dtypes, shapes and reference hashes
were checked. CPU-only cases contribute no GPU evidence.

## Coverage

The [183-task assignment](../specs/ASSIGNMENT.tsv) has 146 primary specs.
The other registered benchmark specs are 22 secondary entries and 27 C2 schedules.
The 30 example specs include different specializations and compositions.
The CPU counts below include the unbound specs. Replaying a reference is never
evidence of GPU agreement.

| Family | Primary tasks | Specs | CPU cases | CPU tensors | Bound specs | GPU cases | GPU outputs requested |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | 24/26 | 28 | 84 | 96 | 28 | 84 | 96 |
| A2 | 37/40 | 38 | 114 | 186 | 38 | 114 | 186 |
| B1 | 18/42 | 22 | 64 | 64 | 12 | 34 | 34 |
| B2 | 18/21 | 20 | 60 | 78 | 18 | 54 | 72 |
| C1 | 23/28 | 34 | 102 | 180 | 8 | 24 | 30 |
| C2 | 26/26 | 53 | 153 | 285 | 40 | 118 | 219 |
| Examples | — | 30 | 90 | 114 | 26 | 78 | 96 |
| Total | 146/183 | 225 | 667 | 1,003 | 170 | 506 | 733 |

### Registered but unbound

The per-spec review gives the reason in `why` and lists the applicable
classes in `gpu_cases`. An empty list excludes the spec from submission.

- 53 specs have a dot reduction dimension below 16. The pinned Triton
  [shape check](https://github.com/triton-lang/triton/blob/0add68262ab0a2e33b84524346cb27cbb2787356/python/triton/language/semantic.py#L1517-L1521)
  uses [minimum K of 16 or 32](https://github.com/triton-lang/triton/blob/0add68262ab0a2e33b84524346cb27cbb2787356/third_party/nvidia/backend/compiler.py#L19-L31).
  Changing the reduction tile would change the registered instance.
- The two additional spinning-lock schedules overlap the two phases at
  event granularity. Serial launches cannot reproduce those interleavings.
  The sequential schedule is in the request.

### Tasks without a primary spec

A primary spec has the assigned task's filename. Of the 37 missing primaries,
`matmul_dequant_int4`, `matmul_dequantize` and `rms_rbe_matmul` have secondary
coverage only. The remaining 34 have no registered launch. The linked notes
explain each omission. A missing primary carries no empirical verdict.

| Family notes | Missing primary |
| --- | --- |
| [A1](../specs/A1/UNSUPPORTED.md) | `mul_exponent_compensator`, `multinomial_sampling` |
| [A2](../specs/A2/UNSUPPORTED.md) | `llama_ff_triton`, `rmsnorm_triton`, `triton_argmax` |
| [B1](../specs/B1/UNSUPPORTED.md) | `dequantize_rowwise`, `f8_conversion_utils`, `int8_dequant_matmul`, `int8_matmul_kernel`, `int8_matmul_quantization`, `int8_quantization`, `int_scaled_matmul`, `matmul_dequant_int4`, `matmul_dequantize`, `matmul_dequantize_int4`, `matmul_leakyrelu`, `matmul_leakyrelu_fp8`, `matmul_persistent_triton`, `matmul_triton_autotune`, `quant_transpose_kernel`, `quantize_copy_kv`, `quantize_global`, `quantize_kv_copy`, `quantize_kv_transform`, `rms_matmul_rbe`, `rms_rbe_matmul`, `rowwise_quantization_triton`, `triton_linear_activation`, `triton_matmul` |
| [B2](../specs/B2/UNSUPPORTED.md) | `chunk_cumsum_kernel`, `chunked_cumsum_fwd`, `reversed_cumsum_scalar` |
| [C1](../specs/C1/UNSUPPORTED.md) | `attention_forward_triton`, `attention_kernel`, `attention_kernel_aligned`, `attention_llama`, `attn_fwd_causal` |

#### FP16 output codec policy (#1430)

Owner decision on [#1430](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1430#issuecomment-7703921581)
(2026-12-14): **mixed.** The shared interpreter file codec
(`VeriTile/Interp/Run/FileProgram.lean`) handles FP16 output as follows:

- **Matmul-class kernels** use **(B)**, an exact copy that relies on the
  fixture producing representable FP16 values.
- **Softmax, attention, and similar kernels** use **(A)**, a rounding encoder
  as for BF16, documented explicitly as *"RNE of a binary64 result, may differ
  by 1 ULP from fp32-intermediate hardware results"*.

This affects about 21 unregistered I10-family rows (`B1`: 15, `A2`: 1, `C1`: 5)
listed in the unsupported tables above. Implementation is deferred to the next
interpreter batch; see
[InterpInterface.md §5](../../../documents/InterpInterface.md#5-agreement-reporting-boundary-fp-06-and-fp16-output-codec-1430).

## Inputs and source binding

The [generator](../batches/seq-full-001/matrix.py) replays the registered grid,
carrier and arguments. The first fixture supplies the layouts, structural
indices, masks, initial states and other buffers listed under `fixed`. The
request records their file hashes under `launch.initial`. Both sides read
those exact files from the pinned checkout. The other ports are generated from
the spec path, port and input class. The special stream selects a special
first element even on a one-element port.

- 167 specs take normal and special inputs. For 123 with a partial tile,
  the third input is boundary. The other 44 use a second normal seed at their
  fixed shape (`normal2`). Each `tail` note explains the choice.
- `uniform_sampling` has no tensor input. It varies the Philox seed (42–44).
- `bmm_chunk_fwd_clear_upper` and the sequential `spinning_lock_reduction`
  have only pinned initial state. Each has one boundary case. The two excluded
  spinning-lock schedules likewise have only one CPU case. Repeating fixed
  state would overstate coverage.

The [adapter](../batches/seq-full-001/launch.py) checks the spec and kernel
digests, selects the original JIT functions and their dependencies, and binds
the specialization by name. It omits host drivers, import-time tests, outer
autotuning and heuristic selection. The claim concerns the selected JIT launches.
It excludes those host policies. For instance:

- The two-phase reduction shares its original locks and the StreamK run issues
  the wave, reduction and full tiles in order. The unfused examples likewise
  retain their intermediate buffers between calls.
- FusedLayerNorm checks the padding of two stride-five rows before packing
  four values per row. The Boolean output of `isfinite_kernel` uses a bool
  view of a uint8 shadow. The CPU reference uses the same bytes with the
  uint8 tag so the comparator can distinguish unwritten bytes from false.
- In-place outputs start with the input bytes. Comparison checks final state
  there. Writing back the same value cannot be distinguished from leaving it
  untouched. For integer outputs the selected reference values avoid the
  sentinel. This is a check for the submitted inputs only.

## Diagnosis

The [batch bindings](../batches/seq-full-001/bindings.json) pin the source
and spec digests. Each [spec](../specs/) names the function, grid, carrier,
arguments and port shapes. All 40 mismatched tensors used the
[binary64 carrier](../../../VeriTile/Interp/Carrier/Float.lean#L90-L129).
It widens operations and treats casts as identity. These diagnoses compare
the submitted arithmetic on the actual inputs. They do not establish how
a compiler lowered a particular expression. The GPU evidence does not
define the semantics.

### Three compilation errors

All three classes of `B1/rms_rbe_matmul_rotary` exited 3 with no tensor.
Their stderr files were byte-identical (SHA-256
`75278fe15493704f43b6d3d4d7824322e3f2e2be7d20ed71b50512a0fc411728`).
The [spec](../specs/B1/rms_rbe_matmul_rotary.json#L16) supplies the JSON
integer `THETA = 10000`. The [launcher](../batches/seq-full-001/launch.py#L101-L111)
forwards it through [the launch](../batches/seq-full-001/launch.py#L233-L238).
The [rotary helper](../../../bench/tritonbench_g/rms_rbe_matmul/rms_rbe_matmul.py#L13-L15)
uses a float32 exponent. Triton rejected `libdevice.pow(int32, float32)`.
This is one specialization error. Test an explicit floating argument in a
new request before drawing any numerical conclusion about this helper.

### Finite errors on normal and boundary inputs

**T — tolerance, five tensors.** For
[`chunk_bwd_dqkg`](../../../bench/tritonbench_g/chunk_bwd_dqkg/chunk_bwd_dqkg.py#L74-L90),
CPU replay of the registered binary64 expressions reproduced the 2,904
normal and boundary output elements after storage rounding. FP32 intermediate
rounding alone produced zero gate errors against the reference. Also clearing
the low 13 fraction bits of each FP32 operand of the five dots reproduced
precisely the 12 failing indices. Across those indices the maximum absolute
residual against the GPU fell from 0.156228 to less than 0.000008. Rounding
to nearest at the same precision did not reproduce that set. The 12 cells
still fail the specified threshold.

### Special inputs

**I — interpreter gap, 35 tensors.** Here the carrier misses an intermediate
overflow, conversion or exceptional value. These are 1,995 exceptional-value
differences and eight finite errors. The following scalar controls reproduced
the failing positions with wider intermediates on the reference side and
finite-width intermediates on the GPU side. NaNs are compared by class,
infinities by sign. Each control is an explanation consistent with this
input, without identifying a unique implementation.

| Source group | Failing cells | Distinguishing computation |
| --- | ---: | --- |
| A1 fifth-order harmonics and GEGLU backward | 11 | Powers of the largest finite FP32 input overflow before cancellation. In GEGLU a zero derivative multiplies an overflowed quadratic, or the upstream product overflows before derivative scaling. |
| A2 layer normalization and fused RMS normalization | 12 | Squaring values near the FP32 limit gives infinite variance and zero reciprocal scale. The wider variance stays finite. This accounts for all eight finite errors here and four exceptional differences. |
| B1 shrink and LoRA expand | 6 | Products of −65504 by 1.2734375 or 1.515625 overflow FP16 before scaling by 0.5. In expand, converting the negative FP32 limit to half gives negative infinity before multiplication. |
| C1 token attention and both preprocessing layouts | 18 | A product near −4.80e38 overflows before scaling. In preprocessing, FP32 division overflows before the Delta reduction. All 34 associated NewDO elements reproduce the division bitwise. |
| C2 chunk backward | 2 | Rounding just the last diagonal dot (about −6.04435e38) to FP32 before scaling by 0.4375 reproduces both differing dk entries. All other nonfinite classes are preserved. |
| C2 gate recurrence and recurrent HGRN | 1,836 | A single FP32 fused multiply-add per recurrence step reproduced all 24,896 output cells across O, o and ht. Binary64 recurrence with only final FP32 encoding matched the references. For O the first divergent element is 8194. |
| C2 delta, linear attention, retention and retention ops | 24 | Round the ascending dot accumulator to FP32 after each multiply-add. Delta subtracts the dot from the value. The other three carry the updated state across the 64-row boundary. Retention weights each value by the row decay before the dot. |
| C2 gated attention, recurrent retention and RWKV6 | 63 | FP32 accumulation of the triangular dot, rounding the decayed state and key-value products, and rounding the RWKV6 exponential, state updates and output reduction reproduce the respective exceptional classes. |
| C2 rotary variants and their backward schedules | 8 | For split halves, round the sine product first in the first half and the cosine product first in the second, then use a fused multiply-add. For interleaved OUT[99], separate products near +4.226e38 and −5.996e38 become opposing infinities. |
| C2 split GLA and recurrent delta backward | 3 | GLA A[10] combines opposite overflows at q[20:22]. In delta, an initial state update near −8.999e38 reaches negative infinity and meets positive infinity in the reverse computation. |
| C2 real and complex SSM schedules | 19 | Replay a fused product plus accumulator for real state, and a fused product plus a rounded second product for each signed complex pair. The forward y[489] product by 1.2358093 overflows before subtraction. |
| C2 StreamK | 1 | At C[16], A[53] is negative infinity and B[124] is 2⁻¹⁴⁹. Zeroing subnormal inputs changes the product to NaN. This reproduces the whole affected 16-cell tile. Ordinary FP32 and binary64 retain negative infinity there. |

No discrepancy was assigned to unspecified execution order. No successful
comparison waives a failing output from the same case.

### Mismatched tensors

The first index is the zero-based row-major position of the first required
check failure. The next two columns are the encoded words there. Error
maxima use jointly written finite elements across the entire tensor, with
zero references excluded for relative error. A zero maximum can coexist
with a failed exceptional-value check.

| Case | Output | Class | NaN/Inf | Gate | Index | H800 | Reference | Max abs | Max rel | Max ULP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `A1/fifth_order_sph_harmonics/special` | `output_ptr` | I | 9 | 0 | 0 | `0x7fffffff` | `0x7f800000` | 1.52588e-05 | 1.32184e-07 | 2 |
| `A1/geglu_tanh_triton_bwd/special` | `a` | I | 2 | 0 | 1 | `0x7fffffff` | `0x80000000` | 0 | 0 | 0 |
| `A2/layernorm_fwd_triton/special` | `Y` | I | 2 | 6 | 0 | `0x7fffffff` | `0x7f800000` | 1.01412e+31 | 1 | 1069066752 |
| `A2/rmsnorm_fused_llama/special` | `Y` | I | 2 | 2 | 0 | `0x80000000` | `0xff800000` | 1.05696 | 1 | 1065831029 |
| `B1/bgmv_shrink_kernel/special` | `out_ptr` | I | 2 | 0 | 2 | `0xff800000` | `0xc722ee17` | 3.38379 | 0.000270895 | 3465 |
| `B1/lora_expand_gemv/special` | `out_ptr` | I | 4 | 0 | 1 | `0x7f800000` | `0x7f6e1fff` | 0.000459492 | 0.00133092 | 15418 |
| `C1/token_attn_llama2/special` | `Att_Out` | I | 1 | 0 | 1 | `0xff800000` | `0xff0ec97f` | 1.02445e-08 | 9.0033e-07 | 11 |
| `C1/triton_attention_bwd_preprocess/special` | `Delta` | I | 10 | 0 | 9 | `0x7fffffff` | `0x7f800000` | 2.02824e+31 | 5.88405e-06 | 92 |
| `C1/triton_attention_bwd_preprocess_shifted/special` | `Delta` | I | 7 | 0 | 100 | `0x7f800000` | `0x4ac8ba00` | 2.02824e+31 | 1.4399e-06 | 13 |
| `C2/chunk_bwd_dqkg/normal` | `dq` | T | 0 | 3 | 189 | `0x3fbe3100` | `0x3fd23046` | 0.614014 | 0.184459 | 2565611 |
| `C2/chunk_bwd_dqkg/normal` | `dk` | T | 0 | 4 | 104 | `0x3f31af6a` | `0x3f392fb4` | 0.495026 | 0.171373 | 2742153 |
| `C2/chunk_bwd_dqkg/normal` | `dg` | T | 0 | 1 | 15 | `0xc0b75f52` | `0xc0bac9ca` | 1.04462 | 0.0182875 | 223864 |
| `C2/chunk_bwd_dqkg/boundary` | `dq` | T | 0 | 2 | 161 | `0x3e20b018` | `0x3e12b2c2` | 0.354172 | 0.095363 | 1002819 |
| `C2/chunk_bwd_dqkg/boundary` | `dk` | T | 0 | 2 | 223 | `0x3fcda610` | `0x3fd44dc6` | 0.333725 | 0.132 | 1830243 |
| `C2/chunk_bwd_dqkg/special` | `dk` | I | 2 | 0 | 656 | `0xff800000` | `0xfe12dd18` | 0 | 0 | 0 |
| `C2/chunk_delta_fwd/special` | `corrected` | I | 17 | 0 | 52 | `0x7f800000` | `0x7e61673f` | 1.26765e+30 | 9.39926e-07 | 9 |
| `C2/chunk_gate_recurrence/special` | `O` | I | 1829 | 0 | 8194 | `0x7f800000` | `0x7f09a175` | 2.02824e+31 | 7.91241e-06 | 80 |
| `C2/chunk_gated_attention/special` | `o` | I | 1 | 0 | 1011 | `0x7fffffff` | `0x7f800000` | 0 | 0 | 0 |
| `C2/chunk_linear_attn/special` | `history` | I | 2 | 0 | 5535 | `0x7fffffff` | `0xff800000` | 0 | 0 | 0 |
| `C2/chunk_retention/special` | `h` | I | 3 | 0 | 6008 | `0x7fffffff` | `0x7f800000` | 0 | 0 | 0 |
| `C2/chunk_retention/special` | `final_state` | I | 1 | 0 | 3871 | `0x7fffffff` | `0xff800000` | 0 | 0 | 0 |
| `C2/chunk_retention_ops/special` | `h` | I | 1 | 0 | 6313 | `0x7fffffff` | `0x7f800000` | 0 | 0 | 0 |
| `C2/fused_recurrent_hgrn/special` | `o` | I | 4 | 0 | 55 | `0xff800000` | `0xff458971` | 4.76837e-07 | 2.3778e-07 | 2 |
| `C2/fused_recurrent_hgrn/special` | `ht` | I | 3 | 0 | 6 | `0xff800000` | `0xff1c5401` | 4.76837e-07 | 2.3778e-07 | 2 |
| `C2/fused_recurrent_retention/special` | `o` | I | 8 | 0 | 0 | `0x7fffffff` | `0x7f800000` | 3.80295e+30 | 2.33234e-06 | 30 |
| `C2/fused_rwkv6_kernel/special` | `o` | I | 42 | 0 | 0 | `0x7fffffff` | `0xff800000` | 5.0706e+30 | 1.09115e-07 | 1 |
| `C2/fused_rwkv6_kernel/special` | `ht` | I | 12 | 0 | 0 | `0x7fffffff` | `0xff800000` | 1.01412e+31 | 1.14497e-06 | 14 |
| `C2/rope_embedding/special` | `Q` | I | 1 | 0 | 103 | `0x7fffffff` | `0x7f800000` | 5.96046e-08 | 2.24749e-07 | 2 |
| `C2/rope_transform/special` | `q_ptr` | I | 1 | 0 | 101 | `0x7fffffff` | `0xff800000` | 1.19209e-07 | 1.4708e-07 | 2 |
| `C2/rotary_transform_ops/special` | `OUT` | I | 1 | 0 | 99 | `0x7fffffff` | `0xff0535ff` | 5.0706e+30 | 9.24202e-07 | 12 |
| `C2/schedules/chunk_gla_fwd_split/special` | `A` | I | 1 | 0 | 10 | `0x7fffffff` | `0x7f800000` | 0 | 0 | 0 |
| `C2/schedules/diag_ssm_triton_backward/special` | `grad_lambda_ptr` | I | 3 | 0 | 40 | `0x7fffffff` | `0x7f800000` | 1.01412e+31 | 2.65323e-06 | 38 |
| `C2/schedules/diag_ssm_triton_backward_complex/special` | `grad_s_ptr` | I | 3 | 0 | 79 | `0x7fffffff` | `0xff800000` | 2.02824e+31 | 0.5 | 21 |
| `C2/schedules/diag_ssm_triton_backward_complex/special` | `grad_x_ptr` | I | 1 | 0 | 79 | `0x7fffffff` | `0x7f800000` | 2.02824e+31 | 0.5 | 8 |
| `C2/schedules/diag_ssm_triton_backward_complex/special` | `grad_lambda_ptr` | I | 5 | 0 | 107 | `0x7fffffff` | `0x7f800000` | 1.01412e+31 | 5.23545e-06 | 75 |
| `C2/schedules/diag_ssm_triton_forward_complex/special` | `y_ptr` | I | 7 | 0 | 489 | `0x7f800000` | `0x7e7177ff` | 2.02824e+31 | 7.08461e-06 | 104 |
| `C2/schedules/fast_rope_embedding_backward/special` | `Q` | I | 4 | 0 | 12 | `0x7f800000` | `0x00000000` | 7.45058e-09 | 1 | 1 |
| `C2/schedules/fused_recurrent_delta_backward/special` | `dq` | I | 2 | 0 | 9 | `0xff800000` | `0x7e6c68c9` | 1.19209e-07 | 9.28942e-08 | 1 |
| `C2/schedules/rope_transform_backward/special` | `k_ptr` | I | 1 | 0 | 26 | `0x7fffffff` | `0xff800000` | 0 | 0 | 0 |
| `C2/streamk_matmul/special` | `C` | I | 1 | 0 | 16 | `0x7fffffff` | `0xff800000` | 0 | 0 | 0 |

### Source-rounded carrier check on the 40 failing tensors

Every failing tensor above used `VeriTile.Interp.Binary64.algebra` (`binary64`)
because `Binary64.sourceRoundedAdmits` currently admits **0 of the 30 kernels**
(all 30 use pointer/block-pointer accesses, `expandDim`, integer/index ops,
`dot`/`dotTyped`, `atomicAdd`, `.fp16`, or untyped constants outside the
syntactic admission predicate). To measure how many of the 40 failing tensors
the source-rounded carrier (`VeriTile/Interp/Carrier/Float.lean`,
`sourceRoundedAlgebra` with `cast := roundSource`, `binary := sourceBinary`,
and `unary := roundSource ∘ unary`, supporting FP32 and BF16 only) resolves on
its own, [`source_rounded_probe.lean`](../batches/seq-full-001/source_rounded_probe.lean)
runs `sourceRoundedAlgebra` directly on the 31 `QKernel` failing cases (39
tensors; `C2/streamk_matmul/special` runs through a custom `StreamK`
control-source executor rather than `CAlgebra`), and
[`source_rounded_residual.py`](../batches/seq-full-001/source_rounded_residual.py)
scores all 40 tensors (plus sibling outputs of every executed case) against the
published H800 bundle. The 18/22 `sourceRoundedAlgebra` residual table below is
a one-off diagnostic measurement from `source_rounded_probe.lean`, not a gated
CI check:

| Family | Binary64 failed | Executed | Bit-identical | Within-tolerance | Failed | Unsupported / unexecuted | Residual total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | 2 | 2 | 0 | 1 | 1 | 0 | 1 |
| A2 | 2 | 2 | 1 | 1 | 0 | 0 | 0 |
| B1 | 2 | 1 | 0 | 0 | 1 | 1 | 2 |
| C1 | 3 | 3 | 0 | 3 | 0 | 0 | 0 |
| C2 | 31 | 18 | 0 | 12 | 6 | 13 | 19 |
| Total | 40 | 26 | 1 | 17 | 8 | 14 | 22 |

**Exact residual counts:**

- **Across all 40 binary64-failing tensors:** **18 resolved** (1 bit-identical:
  `A2/rmsnorm_fused_llama/special` `Y`; 17 within-tolerance) and **22 residual**
  (8 executed failures + 14 unsupported/unexecuted), with **0 sibling regressions**
  on the other outputs of the 24 executed cases.
- **Restricted to the 25 executed tensors in `sourceRoundedAlgebra`'s supported
  FP32/BF16 dtype fragment** (excluding both FP16 `B1` tensors, the 12 `dot` /
  `dotTyped` tensors, and `C2/streamk_matmul/special`): **18 resolved** (1
  bit-identical, 17 within-tolerance) and **7 residual** — all 7 are attributed
  to GPU FMA vs separate FP32 multiply-then-add overflow differences (inferred,
  not checked against PTX/SASS).
  (`A2/rmsnorm_fused_llama/special` contains an intermediate `y.to(tl.float16)`
  cast treated as identity by `sourceFormat`, which does not affect the
  special-case output because FP32 variance overflow yields `rstd = 0` and exact
  zero/NaN outputs.)

**Resolved tensors (18):** `A1/geglu_tanh_triton_bwd/special` (`a`),
`A2/layernorm_fwd_triton/special` (`Y`), `A2/rmsnorm_fused_llama/special` (`Y`,
bit-identical), `C1/token_attn_llama2/special` (`Att_Out`),
`C1/triton_attention_bwd_preprocess/special` (`Delta`),
`C1/triton_attention_bwd_preprocess_shifted/special` (`Delta`),
`C2/fused_recurrent_hgrn/special` (`ht`), `C2/fused_recurrent_retention/special`
(`o`), `C2/fused_rwkv6_kernel/special` (`o`, `ht`), `C2/rope_embedding/special`
(`Q`), `C2/rope_transform/special` (`q_ptr`), `C2/rotary_transform_ops/special`
(`OUT`), `C2/schedules/chunk_gla_fwd_split/special` (`A`),
`C2/schedules/diag_ssm_triton_backward/special` (`grad_lambda_ptr`),
`C2/schedules/diag_ssm_triton_backward_complex/special` (`grad_lambda_ptr`),
`C2/schedules/fused_recurrent_delta_backward/special` (`dq`), and
`C2/schedules/rope_transform_backward/special` (`k_ptr`).

**Residual tensors (22 = 8 executed failed + 14 unsupported/unexecuted):**

| Case | Output | Status under `sourceRoundedAlgebra` | Binary64 → SR failing cells | Reason |
| --- | --- | --- | --- | --- |
| `A1/fifth_order_sph_harmonics/special` | `output_ptr` | Failed (executed) | 9 → 1 (`nan_inf`) | Observed `gpu=-inf`, `sr=NaN` at index 3; GPU FMA vs separate FP32 `mul`+`add` (inferred, not checked against PTX/SASS) |
| `B1/bgmv_shrink_kernel/special` | `out_ptr` | Unsupported (unexecuted) | 2 → n/a | `.fp16` outside `sourceFormat` and `atomicAdd = none` in `sourceRoundedAlgebra` |
| `B1/lora_expand_gemv/special` | `out_ptr` | Failed (executed, FP16 unrounded) | 4 → 4 (`nan_inf`) | `.fp16` outside `sourceFormat` (`roundSource` is identity on `.fp16`) |
| `C2/chunk_bwd_dqkg/normal` | `dq`, `dk`, `dg` (3) | Unsupported (unexecuted) | 3, 4, 1 → n/a | `dotTyped = none` in `sourceRoundedAlgebra`; GPU TF32 rounding (inferred, not checked against PTX/SASS) |
| `C2/chunk_bwd_dqkg/boundary` | `dq`, `dk` (2) | Unsupported (unexecuted) | 2, 2 → n/a | `dotTyped = none` in `sourceRoundedAlgebra`; GPU TF32 rounding (inferred, not checked against PTX/SASS) |
| `C2/chunk_bwd_dqkg/special` | `dk` | Unsupported (unexecuted) | 2 → n/a | `dotTyped = none` in `sourceRoundedAlgebra` |
| `C2/chunk_delta_fwd/special` | `corrected` | Unsupported (unexecuted) | 17 → n/a | `dot = none` in `sourceRoundedAlgebra` |
| `C2/chunk_gate_recurrence/special` | `O` | Failed (executed) | 1,829 → 192 (`nan_inf`) | GPU FMA vs separate FP32 `mul`+`add` in recurrence (inferred, not checked against PTX/SASS) |
| `C2/chunk_gated_attention/special` | `o` | Unsupported (unexecuted) | 1 → n/a | `dot = none` in `sourceRoundedAlgebra` |
| `C2/chunk_linear_attn/special` | `history` | Unsupported (unexecuted) | 2 → n/a | `dot = none` in `sourceRoundedAlgebra` |
| `C2/chunk_retention/special` | `h`, `final_state` (2) | Unsupported (unexecuted) | 3, 1 → n/a | `dot = none` in `sourceRoundedAlgebra` |
| `C2/chunk_retention_ops/special` | `h` | Unsupported (unexecuted) | 1 → n/a | `dot = none` in `sourceRoundedAlgebra` |
| `C2/fused_recurrent_hgrn/special` | `o` | Failed (executed) | 4 → 1 (`nan_inf`) | GPU FMA vs separate FP32 `mul`+`add` in recurrence (inferred, not checked against PTX/SASS) |
| `C2/schedules/diag_ssm_triton_backward_complex/special` | `grad_s_ptr`, `grad_x_ptr` (2) | Failed (executed) | 3 → 2, 1 → 1 (`nan_inf`) | GPU FMA vs separate FP32 `mul`+`add` in complex pair (inferred, not checked against PTX/SASS) |
| `C2/schedules/diag_ssm_triton_forward_complex/special` | `y_ptr` | Failed (executed) | 7 → 5 (`nan_inf`) | GPU FMA vs separate FP32 `mul`+`add` in complex pair (inferred, not checked against PTX/SASS) |
| `C2/schedules/fast_rope_embedding_backward/special` | `Q` | Failed (executed) | 4 → 1 (`nan_inf`) | GPU FMA vs separate FP32 `mul`+`add` (inferred, not checked against PTX/SASS) |
| `C2/streamk_matmul/special` | `C` | Unsupported (custom executor) | 1 → n/a | Custom `StreamK` executor (not a `QKernel`); `C[16]` attributed to GPU FTZ on subnormal `2⁻¹⁴⁹` (inferred, not checked against PTX/SASS) |

To reproduce the source-rounded carrier check after running `matrix.py "$work"`
and extracting `"$bundle/results/seq-full-001"` (see Replay and judgment below):

```sh
sr_out=$(mktemp -d)
lake env lean --run "$batch/source_rounded_probe.lean" "$work" "$sr_out"
PYTHONPATH=scripts python3 -B "$batch/source_rounded_residual.py" \
  "$sr_out" "$bundle/results/seq-full-001"
```

## Verdict by task and example

Group registered specifications by the task source path in the assignment,
including secondary entries and schedules. Treat each example specification
as its own row. A **mismatch** means at least one measured output failed.
It identifies a failing specialization, even if another specialization was
unavailable. **Agree** requires a primary and passing results for every
applicable case of every registered specification in the row. **Incomplete**
covers all other rows, including absent primaries, partial bindings and
compilation failures. It gives no positive or negative numerical verdict for
the missing cases.

Among 183 tasks, 91 agree, 26 have a mismatch and 66 are incomplete.
Among 30 examples, 26 agree and four are incomplete. The case columns count
passes, numerical mismatches and compilation errors. The binding fraction
counts submitted specifications out of all registered for that row.
The per-spec review above gives each omission. Auxiliary coverage alone
cannot certify a primary launch.

### Tasks

| Task | Bound | Pass | Mismatch | Compile error | Verdict |
| --- | --- | --- | --- | --- | --- |
| `adam_update_triton` | 1/1 | 3 | 0 | 0 | agree |
| `add_example` | 1/1 | 3 | 0 | 0 | agree |
| `add_value` | 1/1 | 3 | 0 | 0 | agree |
| `apply_penalty` | 1/1 | 3 | 0 | 0 | agree |
| `attention_forward_triton` | 0/0 | 0 | 0 | 0 | incomplete |
| `attention_fwd_triton1` | 0/1 | 0 | 0 | 0 | incomplete |
| `attention_fwd_triton2` | 0/1 | 0 | 0 | 0 | incomplete |
| `attention_fwd_triton3` | 0/1 | 0 | 0 | 0 | incomplete |
| `attention_kernel` | 0/0 | 0 | 0 | 0 | incomplete |
| `attention_kernel_aligned` | 0/0 | 0 | 0 | 0 | incomplete |
| `attention_llama` | 0/0 | 0 | 0 | 0 | incomplete |
| `attention_score` | 0/1 | 0 | 0 | 0 | incomplete |
| `attn_fwd_causal` | 0/0 | 0 | 0 | 0 | incomplete |
| `attn_fwd_triton` | 0/1 | 0 | 0 | 0 | incomplete |
| `batched_vecmat_mult` | 1/1 | 3 | 0 | 0 | agree |
| `bgmv_expand_slice` | 1/1 | 3 | 0 | 0 | agree |
| `bgmv_shrink_kernel` | 1/1 | 2 | 1 | 0 | mismatch |
| `block_sparse_attn` | 0/1 | 0 | 0 | 0 | incomplete |
| `bmm_chunk_bwd` | 0/1 | 0 | 0 | 0 | incomplete |
| `bmm_chunk_fwd` | 1/2 | 1 | 0 | 0 | incomplete |
| `bmm_optimized` | 0/1 | 0 | 0 | 0 | incomplete |
| `cache_transform_triton` | 1/1 | 3 | 0 | 0 | agree |
| `chunk_bwd_dqkg` | 1/1 | 0 | 3 | 0 | mismatch |
| `chunk_cumsum_kernel` | 0/0 | 0 | 0 | 0 | incomplete |
| `chunk_cumsum_vector` | 0/1 | 0 | 0 | 0 | incomplete |
| `chunk_delta_fwd` | 1/1 | 2 | 1 | 0 | mismatch |
| `chunk_gate_recurrence` | 1/1 | 2 | 1 | 0 | mismatch |
| `chunk_gated_attention` | 1/2 | 2 | 1 | 0 | mismatch |
| `chunk_gla_fwd` | 4/5 | 11 | 1 | 0 | mismatch |
| `chunk_gla_simple` | 1/1 | 3 | 0 | 0 | agree |
| `chunk_linear_attn` | 1/4 | 2 | 1 | 0 | mismatch |
| `chunk_retention` | 1/4 | 2 | 1 | 0 | mismatch |
| `chunk_retention_ops` | 1/4 | 2 | 1 | 0 | mismatch |
| `chunked_cumsum_fwd` | 0/0 | 0 | 0 | 0 | incomplete |
| `context_attn_bloom` | 0/1 | 0 | 0 | 0 | incomplete |
| `context_attn_fwd` | 0/1 | 0 | 0 | 0 | incomplete |
| `context_attn_llama` | 0/1 | 0 | 0 | 0 | incomplete |
| `context_attn_mistral` | 0/1 | 0 | 0 | 0 | incomplete |
| `context_attn_nopad` | 0/1 | 0 | 0 | 0 | incomplete |
| `cosine_compute` | 1/1 | 3 | 0 | 0 | agree |
| `cross_entropy1` | 1/1 | 3 | 0 | 0 | agree |
| `cross_entropy2` | 1/1 | 3 | 0 | 0 | agree |
| `cross_entropy_ops` | 1/1 | 3 | 0 | 0 | agree |
| `decay_cumsum` | 3/3 | 9 | 0 | 0 | agree |
| `dequantize_matmul` | 1/1 | 3 | 0 | 0 | agree |
| `dequantize_rowwise` | 0/0 | 0 | 0 | 0 | incomplete |
| `destindex_copy` | 1/1 | 3 | 0 | 0 | agree |
| `destindex_copy_kv1` | 1/1 | 3 | 0 | 0 | agree |
| `destindex_copy_kv2` | 1/1 | 3 | 0 | 0 | agree |
| `diag_ssm_triton` | 4/4 | 9 | 3 | 0 | mismatch |
| `dropout_triton` | 1/1 | 3 | 0 | 0 | agree |
| `embedding_triton_kernel` | 1/1 | 3 | 0 | 0 | agree |
| `f8_conversion_utils` | 0/0 | 0 | 0 | 0 | incomplete |
| `fast_ce_loss` | 1/1 | 3 | 0 | 0 | agree |
| `fast_layernorm` | 1/1 | 3 | 0 | 0 | agree |
| `fast_rms_layernorm` | 1/1 | 3 | 0 | 0 | agree |
| `fast_rope_embedding` | 2/2 | 5 | 1 | 0 | mismatch |
| `fifth_order_sph_harmonics` | 2/2 | 5 | 1 | 0 | mismatch |
| `flash_attn` | 0/1 | 0 | 0 | 0 | incomplete |
| `flash_decode2_llama` | 1/1 | 3 | 0 | 0 | agree |
| `flash_decode2_phi` | 1/1 | 3 | 0 | 0 | agree |
| `fp4_to_bf16` | 1/1 | 3 | 0 | 0 | agree |
| `fused_activation` | 1/1 | 3 | 0 | 0 | agree |
| `fused_layernorm_triton` | 1/1 | 3 | 0 | 0 | agree |
| `fused_recurrent_delta` | 2/2 | 5 | 1 | 0 | mismatch |
| `fused_recurrent_hgrn` | 2/2 | 5 | 1 | 0 | mismatch |
| `fused_recurrent_retention` | 2/2 | 5 | 1 | 0 | mismatch |
| `fused_rotary_embedding` | 1/1 | 3 | 0 | 0 | agree |
| `fused_rwkv6_kernel` | 1/1 | 2 | 1 | 0 | mismatch |
| `geglu_tanh_triton` | 2/2 | 5 | 1 | 0 | mismatch |
| `index_select_bwd` | 1/1 | 3 | 0 | 0 | agree |
| `index_select_cat` | 1/1 | 3 | 0 | 0 | agree |
| `int4_matmul` | 0/1 | 0 | 0 | 0 | incomplete |
| `int8_dequant_matmul` | 0/0 | 0 | 0 | 0 | incomplete |
| `int8_matmul_kernel` | 0/0 | 0 | 0 | 0 | incomplete |
| `int8_matmul_quantization` | 0/0 | 0 | 0 | 0 | incomplete |
| `int8_quantization` | 0/0 | 0 | 0 | 0 | incomplete |
| `int_scaled_matmul` | 0/0 | 0 | 0 | 0 | incomplete |
| `isfinite_kernel` | 1/1 | 3 | 0 | 0 | agree |
| `iv_dependent_matmul` | 0/1 | 0 | 0 | 0 | incomplete |
| `kcache_copy_triton` | 1/1 | 3 | 0 | 0 | agree |
| `kldiv_compute` | 1/1 | 3 | 0 | 0 | agree |
| `kldiv_ops` | 1/1 | 3 | 0 | 0 | agree |
| `kldiv_triton` | 1/1 | 3 | 0 | 0 | agree |
| `ksoftmax_triton` | 1/1 | 3 | 0 | 0 | agree |
| `kv_cache_copy` | 1/1 | 3 | 0 | 0 | agree |
| `kv_cache_filling` | 1/1 | 3 | 0 | 0 | agree |
| `l2_norm_bwd` | 1/1 | 3 | 0 | 0 | agree |
| `l2_norm_triton1` | 1/1 | 3 | 0 | 0 | agree |
| `l2_norm_triton2` | 1/1 | 3 | 0 | 0 | agree |
| `layer_norm_fwd` | 1/1 | 3 | 0 | 0 | agree |
| `layer_norm_liger` | 1/1 | 3 | 0 | 0 | agree |
| `layer_norm_ops` | 1/1 | 3 | 0 | 0 | agree |
| `layer_norm_triton` | 1/1 | 3 | 0 | 0 | agree |
| `layer_norm_welfold` | 1/1 | 3 | 0 | 0 | agree |
| `layernorm_fwd_triton` | 1/1 | 2 | 1 | 0 | mismatch |
| `lightning_attention` | 0/5 | 0 | 0 | 0 | incomplete |
| `llama_ff_triton` | 0/0 | 0 | 0 | 0 | incomplete |
| `log_softmax` | 1/1 | 3 | 0 | 0 | agree |
| `logsumexp_fwd` | 1/1 | 3 | 0 | 0 | agree |
| `lora_expand_gemv` | 1/1 | 2 | 1 | 0 | mismatch |
| `masked_add_cuda` | 1/1 | 3 | 0 | 0 | agree |
| `masked_select` | 1/1 | 3 | 0 | 0 | agree |
| `matmul_dequant_int4` | 1/1 | 3 | 0 | 0 | incomplete |
| `matmul_dequantize` | 1/1 | 3 | 0 | 0 | incomplete |
| `matmul_dequantize_int4` | 0/0 | 0 | 0 | 0 | incomplete |
| `matmul_kernel` | 0/1 | 0 | 0 | 0 | incomplete |
| `matmul_leakyrelu` | 0/0 | 0 | 0 | 0 | incomplete |
| `matmul_leakyrelu_fp8` | 0/0 | 0 | 0 | 0 | incomplete |
| `matmul_persistent_triton` | 0/0 | 0 | 0 | 0 | incomplete |
| `matmul_tma` | 0/1 | 0 | 0 | 0 | incomplete |
| `matmul_triton1` | 0/1 | 0 | 0 | 0 | incomplete |
| `matmul_triton2` | 0/1 | 0 | 0 | 0 | incomplete |
| `matmul_triton_autotune` | 0/0 | 0 | 0 | 0 | incomplete |
| `matrix_reduction` | 1/1 | 3 | 0 | 0 | agree |
| `matrix_transpose` | 1/1 | 3 | 0 | 0 | agree |
| `matrix_vector_multip` | 1/1 | 3 | 0 | 0 | agree |
| `max_reduction` | 2/2 | 6 | 0 | 0 | agree |
| `mean_reduction` | 1/1 | 3 | 0 | 0 | agree |
| `mixed_sparse_attention` | 0/1 | 0 | 0 | 0 | incomplete |
| `mul_exponent_compensator` | 0/0 | 0 | 0 | 0 | incomplete |
| `multinomial_sampling` | 0/0 | 0 | 0 | 0 | incomplete |
| `nested_loops_processing` | 1/1 | 3 | 0 | 0 | agree |
| `parallel_attention` | 0/3 | 0 | 0 | 0 | incomplete |
| `parallel_retention_attention` | 0/3 | 0 | 0 | 0 | incomplete |
| `pow_scalar_tensor` | 1/1 | 3 | 0 | 0 | agree |
| `quant_transpose_kernel` | 0/0 | 0 | 0 | 0 | incomplete |
| `quantize_copy_kv` | 0/0 | 0 | 0 | 0 | incomplete |
| `quantize_global` | 0/0 | 0 | 0 | 0 | incomplete |
| `quantize_kv_copy` | 0/0 | 0 | 0 | 0 | incomplete |
| `quantize_kv_transform` | 0/0 | 0 | 0 | 0 | incomplete |
| `rbe_triton_transform` | 1/1 | 3 | 0 | 0 | agree |
| `relu_strided_buffer` | 1/1 | 3 | 0 | 0 | agree |
| `relu_triton_kernel` | 1/1 | 3 | 0 | 0 | agree |
| `reversed_cumsum` | 0/1 | 0 | 0 | 0 | incomplete |
| `reversed_cumsum_scalar` | 0/0 | 0 | 0 | 0 | incomplete |
| `rms_matmul_rbe` | 0/0 | 0 | 0 | 0 | incomplete |
| `rms_norm_triton` | 1/1 | 3 | 0 | 0 | agree |
| `rms_rbe_matmul` | 1/1 | 0 | 0 | 3 | incomplete |
| `rmsnorm_fused` | 1/1 | 3 | 0 | 0 | agree |
| `rmsnorm_fused_llama` | 1/1 | 2 | 1 | 0 | mismatch |
| `rmsnorm_implementation` | 1/1 | 3 | 0 | 0 | agree |
| `rmsnorm_triton` | 0/0 | 0 | 0 | 0 | incomplete |
| `rope_backward_transform` | 2/2 | 6 | 0 | 0 | agree |
| `rope_embedding` | 2/2 | 5 | 1 | 0 | mismatch |
| `rope_transform` | 2/2 | 4 | 2 | 0 | mismatch |
| `rotary_emb` | 1/1 | 3 | 0 | 0 | agree |
| `rotary_emb_nopad` | 2/2 | 6 | 0 | 0 | agree |
| `rotary_transform` | 1/1 | 3 | 0 | 0 | agree |
| `rotary_transform_ops` | 1/1 | 2 | 1 | 0 | mismatch |
| `rowwise_quantization_triton` | 0/0 | 0 | 0 | 0 | incomplete |
| `seeded_dropout` | 1/1 | 3 | 0 | 0 | agree |
| `sgmv_expand_slice` | 1/1 | 3 | 0 | 0 | agree |
| `sin_computation` | 1/1 | 3 | 0 | 0 | agree |
| `sin_kernel` | 1/1 | 3 | 0 | 0 | agree |
| `softmax_flaggems` | 1/1 | 3 | 0 | 0 | agree |
| `softmax_optimize` | 1/1 | 3 | 0 | 0 | agree |
| `softmax_reducev` | 1/1 | 3 | 0 | 0 | agree |
| `softmax_triton1` | 1/1 | 3 | 0 | 0 | agree |
| `softmax_triton2` | 1/1 | 3 | 0 | 0 | agree |
| `softmax_triton3` | 1/1 | 3 | 0 | 0 | agree |
| `spinning_lock_reduction` | 1/3 | 1 | 0 | 0 | incomplete |
| `square_matrix` | 1/1 | 3 | 0 | 0 | agree |
| `streamk_matmul` | 1/1 | 2 | 1 | 0 | mismatch |
| `swiglu_backward` | 1/1 | 3 | 0 | 0 | agree |
| `swiglu_fwd` | 1/1 | 3 | 0 | 0 | agree |
| `swiglu_triton` | 2/2 | 6 | 0 | 0 | agree |
| `token_attn_llama2` | 1/1 | 2 | 1 | 0 | mismatch |
| `token_attn_mistral` | 1/1 | 3 | 0 | 0 | agree |
| `token_attn_reduceV` | 1/1 | 3 | 0 | 0 | agree |
| `token_softmax_bloom` | 1/1 | 3 | 0 | 0 | agree |
| `token_softmax_llama` | 1/1 | 3 | 0 | 0 | agree |
| `triton_argmax` | 0/0 | 0 | 0 | 0 | incomplete |
| `triton_attention` | 2/4 | 4 | 2 | 0 | mismatch |
| `triton_conv2d_fwd` | 0/1 | 0 | 0 | 0 | incomplete |
| `triton_linear_activation` | 0/0 | 0 | 0 | 0 | incomplete |
| `triton_matmul` | 0/0 | 0 | 0 | 0 | incomplete |
| `triton_mul2` | 2/2 | 6 | 0 | 0 | agree |
| `triton_softmax` | 1/1 | 3 | 0 | 0 | agree |
| `uniform_sampling` | 1/1 | 3 | 0 | 0 | agree |
| `var_len_copy` | 1/1 | 3 | 0 | 0 | agree |
| `vector_addition` | 1/1 | 3 | 0 | 0 | agree |
| `vector_addition_custom` | 1/1 | 3 | 0 | 0 | agree |

### Examples

| Example | Bound | Pass | Mismatch | Compile error | Verdict |
| --- | --- | --- | --- | --- | --- |
| `AdamUpdateGridLaunch` | 1/1 | 3 | 0 | 0 | agree |
| `FlatVectorAdd` | 1/1 | 3 | 0 | 0 | agree |
| `FloatDTypeAdd` | 1/1 | 3 | 0 | 0 | agree |
| `FloatDTypeSoftmax` | 1/1 | 3 | 0 | 0 | agree |
| `FusedLayerNorm` | 1/1 | 3 | 0 | 0 | agree |
| `FusedSiLU` | 1/1 | 3 | 0 | 0 | agree |
| `FusedSiLUActivation` | 1/1 | 3 | 0 | 0 | agree |
| `FusedSiLUGate` | 1/1 | 3 | 0 | 0 | agree |
| `FusedSiLUResidual` | 1/1 | 3 | 0 | 0 | agree |
| `FusedSiLUUnfused` | 1/1 | 3 | 0 | 0 | agree |
| `FusedSwiglu` | 1/1 | 3 | 0 | 0 | agree |
| `FusedSwigluUnfused` | 1/1 | 3 | 0 | 0 | agree |
| `HyperConnectionsDepth` | 0/1 | 0 | 0 | 0 | incomplete |
| `HyperConnectionsDepthDispatch` | 0/1 | 0 | 0 | 0 | incomplete |
| `HyperConnectionsDepthDispatchScalar` | 1/1 | 3 | 0 | 0 | agree |
| `HyperConnectionsDepthScalar` | 1/1 | 3 | 0 | 0 | agree |
| `HyperConnectionsWidth` | 0/1 | 0 | 0 | 0 | incomplete |
| `HyperConnectionsWidthDispatch` | 0/1 | 0 | 0 | 0 | incomplete |
| `HyperConnectionsWidthDispatchScalar` | 1/1 | 3 | 0 | 0 | agree |
| `LogExp` | 1/1 | 3 | 0 | 0 | agree |
| `LogExpOptimized` | 1/1 | 3 | 0 | 0 | agree |
| `OnlineSoftmax` | 1/1 | 3 | 0 | 0 | agree |
| `RowWiseMax` | 1/1 | 3 | 0 | 0 | agree |
| `RowWiseSum` | 1/1 | 3 | 0 | 0 | agree |
| `SoftmaxReciprocal` | 1/1 | 3 | 0 | 0 | agree |
| `SoftmaxReciprocalOriginal` | 1/1 | 3 | 0 | 0 | agree |
| `SoftmaxStable` | 1/1 | 3 | 0 | 0 | agree |
| `StableLogSumExp` | 1/1 | 3 | 0 | 0 | agree |
| `VectorAdd` | 1/1 | 3 | 0 | 0 | agree |
| `Welford` | 1/1 | 3 | 0 | 0 | agree |

## Replay and judgment

This pre-DL-03 bundle lacks platform evidence, so replay it with the tools
at request commit `c815bc453bb082c202161a453b1fd506ed17ea15`.

At that revision, run from the repository root with a fresh
working directory. The first command after the build regenerates the entire
request and all reference hashes in memory, checking both against the committed
files. Use `--write` only to prepare a revised request. The last command needs
the raw bundle from the published result commit. Fetch the fork’s
`gpu-results` branch so that Git can read the indicated object. The expected
exit code of the last command is **1**, reflecting the observed failures.

```sh
bundle=$(mktemp -d)
git archive abcd7c26db5e0516fa748fe4754fcfa16750102f results/seq-full-001 | tar -x -C "$bundle"
lake build veritile-run
batch=experiments/interp_gpu/batches/seq-full-001
work=$(mktemp -d)
python3 -B "$batch/matrix.py" "$work"
python3 -B tests/interp/test_seq_full.py
python3 -B "$batch/judge.py" "$work" "$bundle/results/seq-full-001"
```

The [judge](../batches/seq-full-001/judge.py) verifies the request revision,
environment, test inventory, regenerated inputs and raw output digests.
It checks CPU readbacks against the reference hashes. Missing or invalid
evidence precludes a verdict. Compilation, execution and timeout statuses are
reported separately. The [comparison rules](../../../documents/GpuExchangeProtocol.md#7-judging-dev-side-only)
check write masks, exact integers and NaN or signed infinity positions. For
finite floats the gate is `0.01 + 0.01 × abs(reference)` and the FP32 diagnostic
is `0.00001 + 0.0001 × abs(reference)`.

To reproduce the first failing word in each row, keep the replay directories
and use the comparator on scalar slices of the same tensors. Reversing the
little-endian element bytes below prints the most significant byte first.

```sh
PYTHONPATH=scripts python3 -B - "$batch" "$work" "$bundle/results/seq-full-001" <<'PY'
import json
from pathlib import Path
import sys
from interp.compare import compare
from interp.tensorfile import Tensor, count, read

batch, work, raw = map(Path, sys.argv[1:])
manifest = json.loads((raw / "manifest.json").read_bytes())
for test in json.loads((batch / "batch.json").read_bytes())["tests"]:
    key = test["id"]
    if manifest["tests"][key] != "ok":
        continue
    for output in test["outputs"]:
        file = key + "/out/" + output["name"] + ".tensor"
        pair = [read(parent / file) for parent in (raw, work)]
        if compare(*pair, output.get("sentinel"))["passed"]:
            continue
        for i in range(count(pair[0].shape)):
            words = [Tensor(t.dtype, (1,), t.element(i)) for t in pair]
            if not compare(*words, output.get("sentinel"))["passed"]:
                print(key, output["name"], i, *("0x" + w.data[::-1].hex() for w in words))
                break
PY
```
