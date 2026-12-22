# List 71 TileLang examples GPU compare batch (`tilelang-examples-l71-001`, Refs #2585)

This Protocol 1 `compare` request runs all five newly authored List 71 Item 10.3a
TileLang worked-example sources on one visible sm_90 GPU in the pinned `tilelang`
environment (`35850c06875bcc84751417982bf7b4d662bafdbc`). No GPU request issue is
opened here; no GPU result is attached.

## Scope (25 cases: 10 positive + 10 variant + 5 negative controls)

1. **`FlatVectorAdd`** ([flat_vector_add/kernels.py](../../../../bench/tilelang/examples/flat_vector_add/kernels.py)):
   - `flat_vector_add` (`normal` `M=256, N=256`; `boundary` `M=128, N=100`),
   - `flat_vector_add_commuted` (`normal`, `boundary`),
   - Negative control `flat_vector_sub` (`normal`; expected active-lane `x - y != x + y` disagreement).
2. **`FloatDTypeAdd`** ([float_dtype_add/kernels.py](../../../../bench/tilelang/examples/float_dtype_add/kernels.py)):
   - `float_add` (`normal` `N=256`; `special` `N=256`, FP32 input and FP32 output),
   - `float_add_commuted` (`normal`, `special`),
   - Negative control `float_sub` (`normal`; expected `x - y != x + y` disagreement).
3. **`AdamUpdateGridLaunch`** ([adam_update/kernels.py](../../../../bench/tilelang/examples/adam_update/kernels.py)):
   - `adam_update` (`normal` `M=256, N=256`; `boundary` `M=128, N=100`; in-place `P` and `ExpAvg`),
   - `adam_update_commuted` (`normal`, `boundary`),
   - Negative control `adam_update_wrong_sign` (`normal`; flips sign step so `p_out` disagrees by `2 * lr = 0.5` while `exp_avg_out` matches the mutated formula).
4. **`FloatDTypeSoftmax`** ([float_dtype_softmax/kernels.py](../../../../bench/tilelang/examples/float_dtype_softmax/kernels.py)):
   - `stable_softmax_fp32` (`normal` `[4, 64]`; `single_row` `[1, 32]`),
   - `reciprocal_softmax_fp32` (`normal`, `single_row`),
   - Negative control `unnormalized_softmax_fp32` (`normal`; omits sum normalization).
5. **`FusedLayerNorm`** ([fused_layernorm/kernels.py](../../../../bench/tilelang/examples/fused_layernorm/kernels.py)):
   - `two_pass_layernorm` (`normal` `[4, 64]` `S=64`; `boundary` `[4, 32]` strided `S=48`, BF16 output),
   - `fused_layernorm` (`normal`, `boundary`),
   - Negative control `layernorm_no_beta` (`normal`; omits `+ Beta[j]`).

## Companion Triton batch for cross-front-end agreement

Per [GpuExchangeProtocol.md](../../../../documents/GpuExchangeProtocol.md#9-hardware-and-environments),
`triton` (`3.5.1`) and `tilelang` (`35850c0`) live in separate Python environments.
The companion batch [tilelang-examples-l71-triton-001](../tilelang-examples-l71-triton-001/README.md)
(`mode: "compare"`, `env: "triton"`) runs all 20 positive/variant Triton counterparts
on **byte-identical inputs** (matching SHA-256 digests) and scores offline cross-front-end
TileLang-vs-Triton agreement via its `judge.py`.

## Reference status and Lean value ties

`cases.torch_reference` and `cases.negative_expected_tensors` in [cases.py](cases.py)
are **PyTorch/Python re-implementations of each kernel's specification**; they are
**not** mechanically derived from Lean.

Committed CPU unit tests in [test_tilelang_examples_l71.py](test_tilelang_examples_l71.py)
numerically check `cases.torch_reference` and `cases.negative_expected_values` against
the closed concrete Lean output-value witnesses in each example's `Check.lean`:

| Family | Concrete Lean output-value witness (`file:line`) | Tied status in `test_tilelang_examples_l71.py` |
| --- | --- | --- |
| `FlatVectorAdd` | [flat_vector_add/Check.lean](../../../../bench/tilelang/examples/flat_vector_add/Check.lean)`#L89-L103` (`[10, 1, -4] + [5, 3, 4] = [15, 4, 0]`, tail `Out[3] = 99`), `L138-L141` (`flat_vector_sub`: `1 - 3 = -2 != 4`) | Concrete Lean witness checked |
| `FloatDTypeAdd` | [float_dtype_add/Check.lean](../../../../bench/tilelang/examples/float_dtype_add/Check.lean)`#L72-L84` (`[10, 1, -4] + [5, 3, 4] = [15, 4, 0]`), `L106-L109` (`float_sub`: `1 - 3 = -2 != 4`) | Concrete Lean witness checked |
| `AdamUpdateGridLaunch` | [adam_update/Check.lean](../../../../bench/tilelang/examples/adam_update/Check.lean)`#L128-L144` (`M=4, N=3`, `P=[3/2, 15/4, 7, 99]`, `ExpAvg=[2, -3, 0, -55]`), `L191-L194` (`adam_update_wrong_sign`: `P[0] = 2 != 3/2`) | Concrete Lean witness checked |
| `FloatDTypeSoftmax` | [float_dtype_softmax/Check.lean](../../../../bench/tilelang/examples/float_dtype_softmax/Check.lean)`#L79-L90` (`[0, 0] -> [1/2, 1/2]`, `[0, ln 3] -> [1/4, 3/4]`), `L114-L117` (`unnormalized_softmax_fp32`: `Out[0, 0] = 1 != 1/2`) | Concrete Lean witness checked |
| `FusedLayerNorm` | [fused_layernorm/Check.lean](../../../../bench/tilelang/examples/fused_layernorm/Check.lean)`#L133-L145` (`M=2, N=2, S=4, eps=3`, `Y=[4, 1]` and `[6, -3]`), `L170-L173` (`layernorm_no_beta`: `Y[0] = -1 != 4`) | Concrete Lean witness checked |

## Model boundaries and harness notes

- **Fast math disabled:** every TileLang kernel disables fast math
  (`TL_ENABLE_FAST_MATH: False`), echoed in `launch.compile_options`
  (`{"tl.enable_fast_math": false}`) for DL-03 metadata.
- **Compile vs launch separation:** compilation failures are wrapped in
  `TileLangCompileError`, which `gpurun.child_main` maps to `compile_error`
  (exit code 3) and [judge.py](judge.py) classifies as `compile_rejected` without
  stopping the batch.
- **Tail-handling contract (`FlatVectorAdd`, `FusedLayerNorm`):**
  - `flat_vector_add` allocates `Out = T.empty([M], T.float32)`, leaving inactive tail
    indices `N..M-1` uninitialized in TileLang's eager output buffer. On boundary runs
    (`M=128, N=100`), the harness launches all `M=128` CTAs (exercising `i < N` false
    branches) and copies the active slice `Out[:N]` into the `[100]` protocol buffer.
    The GPU negative control is `flat_vector_sub` (deterministic active-lane
    disagreement `x - y != x + y` without relying on uninitialized tail bytes);
    `flat_vector_add_unmasked` is witnessed in `Check.lean` against pre-populated
    `Out[3] = 99`.
  - Similarly, `two_pass_layernorm`, `fused_layernorm`, and `layernorm_no_beta`
    allocate `Y = T.empty([M, S], T.bfloat16)` and write columns `0..N-1`; on the
    strided boundary case (`M=4, N=32, S=48`), the harness copies the active slice
    `Y[:, :N]` into the `[4, 32]` BF16 protocol buffer.
- **In-place buffer cloning (`AdamUpdateGridLaunch`):** `adam_update` modifies `P` and
  `ExpAvg` in place, so the harness clones `inputs["p"]` and `inputs["exp_avg"]`
  before launching the kernel. Both active prefix `[0:N]` and preserved tail `[N:M]`
  are captured in `p_out` and `exp_avg_out`. The GPU negative control is
  `adam_update_wrong_sign`; `adam_update_unmasked` is witnessed in `Check.lean`.
- **FP64 vs FP32 internal working precision (`FloatDTypeSoftmax`):** Triton's
  `stable_softmax_fp64` / `reciprocal_softmax_fp64` widen internally to `tl.float64`
  and narrow to `tl.float32`, whereas TileLang computes in `T.float32` because
  `T.float64` is outside the admitted TileLang subset. Both emit FP32 outputs and are
  compared under Protocol 1 tolerances (`1e-2` gate, `1e-5 + 1e-4*|ref|` strict column).
- **Negative-control dual scoring:** for all 5 negative controls, `reference` emits
  the **positive** specification output, and [judge.py](judge.py) passes a negative
  control (`expected_negative_disagreement`) only when every `must_disagree_outputs`
  entry fails the positive-spec comparison AND every output matches
  `cases.negative_expected_tensors`.

## Reproduction and offline judging

Run from the repository root (CPU-only, no GPU required):

```sh
B=experiments/interp_gpu/batches/tilelang-examples-l71-001
python3 -B "$B/runner.py" --check
python3 -B -m unittest discover -s "$B" -p 'test_*.py'
```

After a GPU result bundle is returned on `gpu-results`, judge it on the development host:

```sh
PYTHONPATH=scripts python3 -m gpurun check-platform "$B" "$BUNDLE" &&
python3 -B "$B/judge.py" "$BUNDLE" --request-commit "$REQUEST_COMMIT" --format markdown
```
