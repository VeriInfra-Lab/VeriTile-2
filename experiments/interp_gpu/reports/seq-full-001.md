# Sequential comparison on the registered launch shapes

[Issue #138](https://github.com/VeriInfra-Lab/VeriTile-2/issues/138) · [Request](../batches/seq-full-001/batch.json) · [Per-spec review](../batches/seq-full-001/bindings.json) · [Reference hashes](../batches/seq-full-001/references.json)

**Awaiting GPU results.** The request covers 506 cases across 170 of 225
registered specs. It asks for 733 output tensors. No GPU verdict or measured
mismatch is available yet. The coordinator announces the request once it is on
main. The verdict change follows the return of the raw bundle.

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

## Replay and judgment

At the announced request commit, run from the repository root with a fresh
working directory. The first command after the build regenerates the entire
request and all reference hashes in memory, checking both against the committed
files. Use `--write` only to prepare a revised request. The last command needs
the raw bundle from the published result commit.

```sh
lake build veritile-run
batch=experiments/interp_gpu/batches/seq-full-001
work=$(mktemp -d)
python3 -B "$batch/matrix.py" "$work"
python3 -B tests/interp/test_seq_full.py
python3 -B "$batch/judge.py" "$work" results/seq-full-001
```

The [judge](../batches/seq-full-001/judge.py) verifies the request revision,
environment, test inventory, regenerated inputs and raw output digests.
It checks CPU readbacks against the reference hashes. Missing or invalid
evidence precludes a verdict. Compilation, execution and timeout statuses are
reported separately. The [comparison rules](../../../documents/GpuExchangeProtocol.md#7-judging-dev-side-only)
check write masks, exact integers and NaN or signed infinity positions. For
finite floats the gate is `0.01 + 0.01 × abs(reference)` and the FP32 diagnostic
is `0.00001 + 0.0001 × abs(reference)`.

For each mismatch record the test ID, output, first differing index, bit patterns,
error maxima and classification. Check the binding and layout for a spec error,
then check the interpreter's operation coverage for a gap. Attribute a difference
to unspecified order only with an allowed reordering that reproduces it.
Use tolerance only with a precision explanation. Keep any unexplained discrepancy
as a suspected semantic difference for review.
