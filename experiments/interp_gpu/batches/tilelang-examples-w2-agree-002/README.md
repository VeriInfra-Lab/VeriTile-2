# K-L TileLang examples Wave 2 native `agree` batch (`tilelang-examples-w2-agree-002`, Refs #235, #2372)

This Protocol 1 `agree` request compares all **13** same-environment **Wave 2**
TileLang original vs comparison-variant kernel pairs across K-L.3 (`reduce`),
K-L.4 (`softmax`), and K-L.5 (`logsumexp`, `welford`) on one visible `sm_90` GPU
in the pinned `tilelang` environment (`35850c06875bcc84751417982bf7b4d662bafdbc`).
No GPU request issue is opened here; no GPU result is attached.

## Supersedes `tilelang-examples-w2-agree-001` (`#2369`, `#2372`)

This batch supersedes `tilelang-examples-w2-agree-001` (judged in
[#2369](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2369#issuecomment-7880306184),
`gpu-results` `e533bc08e` at `c195008fd`). Inputs, quoted source files, and source
SHA-256 pins are **unchanged**. Per `#2372`, `judge.py` wraps `interp.compare_pair.build`
and reports the two `welford/online_vs_twopass/{single_row, multi_row}` TileLang
layout-inference compile refusals apart from agree and disagree as `compile_refusal`
(`#1709` candidate) only when `stderr.log` carries both `TileLangCompileError` and
the pinned `ones_f` LayoutInference signature. Every other pair is unchanged; any
disagreement or unexpected compile failure on any other entry still fails.

## Pairs covered (13 pairs)

All pairs share byte-identical inputs with
[tilelang-examples-w2-002](../tilelang-examples-w2-002/README.md) and execute with
`TL_ENABLE_FAST_MATH: False`:

| Pair ID | Wave | Original | Candidate | Input class / shape / outputs |
| --- | --- | --- | --- | --- |
| `reduce/row_wise_sum_vs_reversed/normal` | K-L.3 | `row_wise_sum` | `row_wise_sum_reversed` | `normal`, `fp32 [4, 32]` -> `fp32 [4]` |
| `reduce/row_wise_sum_vs_reversed/boundary` | K-L.3 | `row_wise_sum` | `row_wise_sum_reversed` | `boundary` strided `B=32 < N=48`, `fp32 [4, 48]` -> `fp32 [4]` |
| `reduce/row_wise_max_vs_inlined/normal` | K-L.3 | `row_wise_max` | `row_wise_max_inlined` | `normal`, `fp32 [4, 32]` -> `fp32 [4]` |
| `reduce/row_wise_max_vs_inlined/boundary` | K-L.3 | `row_wise_max` | `row_wise_max_inlined` | `boundary` strided `B=32 < N=48`, `fp32 [4, 48]` -> `fp32 [4]` |
| `softmax/naive_vs_stable/normal` | K-L.4 | `naive_softmax` | `stable_softmax` | `normal`, `fp32 [4, 32]` -> `bf16 [4, 32]` |
| `softmax/naive_vs_stable/boundary` | K-L.4 | `naive_softmax` | `stable_softmax` | `boundary`, `fp32 [3, 16]` -> `bf16 [3, 16]` |
| `softmax/batch_vs_online/normal` | K-L.4 | `stableSoftmaxKernel` | `onlineSoftmaxKernel` | `normal`, `fp32 [4, 32]` -> `fp32 [4, 32]` |
| `softmax/batch_vs_online/boundary` | K-L.4 | `stableSoftmaxKernel` | `onlineSoftmaxKernel` | `boundary`, `fp32 [3, 16]` -> `fp32 [3, 16]` |
| `logsumexp/direct_vs_stable/normal` | K-L.5 | `direct_logsumexp` | `stable_logsumexp` | `normal`, `fp32 [4, 128]` -> `bf16 [4]` |
| `logsumexp/stable_vs_guarded/normal` | K-L.5 | `stable_logsumexp` | `guarded_logsumexp` | `normal`, `fp32 [4, 128]` -> `bf16 [4]` |
| `logsumexp/stable_vs_guarded/boundary` | K-L.5 | `stable_logsumexp` | `guarded_logsumexp` | `boundary` (hits `keep`/`simplify`/`fallback`), `fp32 [8, 4]` -> `bf16 [8]` |
| `welford/online_vs_twopass/single_row` | K-L.5 | `welford_online` | `welford_twopass` | `normal`, `fp32 [1, 128]` -> `mean` `bf16 [1]`, `m2` `fp32 [1]`, `var` `bf16 [1]` |
| `welford/online_vs_twopass/multi_row` | K-L.5 | `welford_online` | `welford_twopass` | `normal`, `fp32 [4, 128]` -> `mean` `bf16 [4]`, `m2` `fp32 [4]`, `var` `bf16 [4]` |

Cross-front-end Triton <-> TileLang pairs cannot share one Protocol 1 environment
([GpuExchangeProtocol.md](../../../../documents/GpuExchangeProtocol.md#9-hardware-and-environments))
and are judged offline across
[tilelang-examples-w2-002](../tilelang-examples-w2-002/README.md) and
[tilelang-examples-w2-triton-002](../tilelang-examples-w2-triton-002/README.md).

## Reference status and Lean value ties

This `mode: "agree"` batch compares TileLang original and candidate kernels directly on
device without invoking a Torch reference during GPU execution. Whenever a Python/PyTorch
reference is used in the companion compare batches
([tilelang-examples-w2-002](../tilelang-examples-w2-002/README.md) and
[tilelang-examples-w2-triton-002](../tilelang-examples-w2-triton-002/README.md)) or
offline judges via `cases.torch_reference` in
[cases.py](../tilelang-examples-w2-002/cases.py), that reference is a
**Python/PyTorch re-implementation of each kernel's specification** and is **not**
mechanically derived from Lean.

Every Wave 2 pair family in this batch has concrete closed Lean output-value witnesses
verified in committed CPU unit tests
([test_tilelang_examples_w2_agree.py](test_tilelang_examples_w2_agree.py) and
[test_tilelang_examples_w2.py](../tilelang-examples-w2-002/test_tilelang_examples_w2.py)):

- **K-L.3 `RowWiseSum` (`row_wise_sum` vs `row_wise_sum_reversed`):**
  [reduce/Check.lean](../../../../bench/tilelang/examples/reduce/Check.lean)`#L9-L15,L28-L29,L41-L48`
  (`[-3, -1, -5]` -> `-9`) and [equiv/Check.lean](../../../../bench/equiv/examples/Check.lean)`#L291-L315,L346-L354`
  (`[5, 6, 7, 8]` -> `26`); symbolic spec [reduce/RealCorrect.lean](../../../../bench/tilelang/examples/reduce/RealCorrect.lean)`#L11,L16`.
- **K-L.3 `RowWiseMax` (`row_wise_max` vs `row_wise_max_inlined`):**
  [reduce/Check.lean](../../../../bench/tilelang/examples/reduce/Check.lean)`#L9-L15,L31-L37,L41-L48`
  (`[-3, -1, -5]` -> `-1`) and [equiv/Check.lean](../../../../bench/equiv/examples/Check.lean)`#L360-L383,L421-L439`
  (`[5, 12, 7, 8]` -> `12`); symbolic spec [reduce/RealCorrect.lean](../../../../bench/tilelang/examples/reduce/RealCorrect.lean)`#L21,L26`.
- **K-L.4 `SoftmaxStable` (`naive_softmax` vs `stable_softmax`) and `OnlineSoftmax` (`stableSoftmaxKernel` vs `onlineSoftmaxKernel`):**
  [equiv/Check.lean](../../../../bench/equiv/examples/Check.lean)`#L445-L470,L533-L577`
  (`[0, ln 3]` -> `[1/4, 3/4]`) and [softmax/Check.lean](../../../../bench/tilelang/examples/softmax/Check.lean)`#L10-L37`
  (`[0, 1]`); symbolic spec [softmax/RealCorrect.lean](../../../../bench/tilelang/examples/softmax/RealCorrect.lean)`#L12,L17,L23,L30`.
- **K-L.5 `StableLogSumExp` (`direct_logsumexp` vs `stable_logsumexp` vs `guarded_logsumexp`):**
  [logsumexp/Check.lean](../../../../bench/tilelang/examples/logsumexp/Check.lean)`#L44-L60,L86-L121,L147-L182`
  (`[0, 0, 0]` -> `ln 3`, `[2, 2, 2]` -> `2 + ln 3`, `[0]` -> `0`); symbolic spec
  [logsumexp/Correct.lean](../../../../bench/tilelang/examples/logsumexp/Correct.lean)`#L1748,L1765,L1782`.
- **K-L.5 `Welford` (`welford_online` vs `welford_twopass`):**
  [welford/Check.lean](../../../../bench/tilelang/examples/welford/Check.lean)`#L42-L63,L86-L137`
  (`[1, 3, 5, 7]` -> `Mean=4, M2=20, Var=5`; `[2, 2, 6, 10]` -> `Mean=5, M2=44, Var=11`);
  symbolic spec [welford/Correct.lean](../../../../bench/tilelang/examples/welford/Correct.lean)`#L1907,L1924`.

## Reproduction and offline judging

Run from the repository root (CPU-only, no GPU required):

```sh
B=experiments/interp_gpu/batches/tilelang-examples-w2-agree-002
PYTHONPATH=scripts python3 -B "$B/runner.py" --check
python3 -B -m unittest discover -s "$B" -p 'test_*.py'
```

After a GPU result bundle is returned on `gpu-results`, judge it offline via the
batch-local `judge.py` (which validates platform facts, calls `interp.compare_pair.build`,
and classifies the stated `welford/online_vs_twopass/*` compile refusals apart from
agree and disagree):

```sh
PYTHONPATH=scripts python3 -m gpurun check-platform "$B" "$BUNDLE" &&
python3 -B "$B/judge.py" "$BUNDLE" --request-commit "$REQUEST_COMMIT" --format markdown
```
