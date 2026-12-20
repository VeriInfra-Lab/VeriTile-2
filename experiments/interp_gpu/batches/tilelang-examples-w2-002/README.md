# K-L TileLang examples Wave 2 GPU compare batch (`tilelang-examples-w2-002`, Refs #235, #2372)

This Protocol 1 `compare` request runs every landed **Wave 2** K-L TileLang kernel
(K-L.3, K-L.4, and K-L.5) on one visible `sm_90` GPU in the pinned `tilelang`
environment (`35850c06875bcc84751417982bf7b4d662bafdbc`). No GPU request issue is
opened here; no GPU result is attached.

## Supersedes `tilelang-examples-w2-001` (`#2368`, `#2372`)

This batch supersedes `tilelang-examples-w2-001` (judged in
[#2368](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2368#issuecomment-7880305545),
`gpu-results` `ae278c2c8` at `c195008fd`). Inputs, quoted source files, source
SHA-256 pins, and the PyTorch reference are **unchanged**. Per the `#2372`
tier-A coordinator decision, `judge.py` reports two stated boundaries apart from
agree and disagree while leaving every other entry's scoring unchanged:

1. **`out_of_model_scope` (`reduce/row_wise_max/special`, `#2372` candidate A):**
   NaN inputs lie outside the real-valued Lean model (`reduce/RealCorrect.lean`).
   The PyTorch reference is kept unchanged; `judge.py` still rejects footprint
   violations or any mismatch on non-NaN reference elements and classifies the
   entry as `out_of_model_scope` only when all non-NaN reference cells agree.
2. **`compile_refusal` (`welford/welford_twopass/{single_row, single_row_boundary, multi_row}`, `#2372` candidate B):**
   TileLang `35850c06875bcc84751417982bf7b4d662bafdbc` refuses compilation during
   `LayoutInference` (`The layout for fragment ones_f can not be inferred correctly`
   at `bench/tilelang/examples/welford/kernels.py:93`). The quoted source is kept
   unchanged; `judge.py` classifies these entries as `compile_refusal` (`#1709`
   candidate) only when `stderr.log` carries both `TileLangCompileError` and the
   exact `ones_f` layout-inference refusal signature. Any other compile failure
   or any disagreement on any other entry still fails.

## Wave 2 scope

Covers all **18** landed Wave 2 `@tilelang.jit` kernels across **35** tests
(30 positive/variant cases + 5 negative controls):

- **K-L.3 ([#230](https://github.com/VeriInfra-Lab/VeriTile-2/issues/230)):** all 5
  kernels in [reduce/kernels.py](../../../../bench/tilelang/examples/reduce/kernels.py)
  (11 tests covering `row_wise_sum`, `row_wise_sum_reversed`, `row_wise_max`,
  `row_wise_max_inlined` across `normal`, strided `boundary`, and `special` inputs,
  plus the `row_wise_sum_wrong_axis` negative control).
- **K-L.4 ([#231](https://github.com/VeriInfra-Lab/VeriTile-2/issues/231)):** all 4
  kernels in [softmax/kernels.py](../../../../bench/tilelang/examples/softmax/kernels.py)
  (8 tests covering `naive_softmax` and `stable_softmax` in BF16, plus
  `stableSoftmaxKernel` and `onlineSoftmaxKernel` in FP32 across `normal` and
  `boundary` inputs).
- **K-L.5 ([#232](https://github.com/VeriInfra-Lab/VeriTile-2/issues/232)):**
  - All 5 kernels in [logsumexp/kernels.py](../../../../bench/tilelang/examples/logsumexp/kernels.py)
    (8 tests covering `direct_logsumexp`, `stable_logsumexp`, `guarded_logsumexp` across
    `normal` `[4, 128]` and 3-branch `boundary` `[8, 4]` hitting `keep`, `simplify`,
    and `fallback`, plus `logsumexp_missing_max` and `logsumexp_wrong_reduce` negative
    controls).
  - All 4 kernels in [welford/kernels.py](../../../../bench/tilelang/examples/welford/kernels.py)
    (8 multi-output tests emitting `mean` BF16, `m2` FP32, and `var` BF16 across
    single-row `[1, 128]` / `[1, 32]` and multi-row `[4, 128]` for `welford_online` and
    `welford_twopass`, plus `welford_online_sq_delta` and `welford_online_reset_in_loop`
    negative controls on `[4, 16]`).

Wave 1 (`tilelang-examples-001`, `-triton-001`, `-agree-001`) already covers K-L.2
(`#229` elementwise) and K-L.6 (`#233` families), including K-L.7 Pairs 1-3.

## Companion batches for agreement

Per [GpuExchangeProtocol.md](../../../../documents/GpuExchangeProtocol.md#9-hardware-and-environments),
a single Protocol 1 batch uses one Python environment, and `triton` (`3.5.1`) cannot
share an environment with `tilelang` (`35850c0`):

- [tilelang-examples-w2-triton-002](../tilelang-examples-w2-triton-002/README.md)
  (`mode: "compare"`, `env: "triton"`): runs all **28** Triton counterparts on
  byte-identical inputs (covering all 4 Wave 2 K-L.7 `#234` pairs plus K-L.5
  `StableLogSumExp` and `Welford` counterparts) and pairs with this batch for offline
  cross-front-end Triton <-> TileLang agreement judging.
- [tilelang-examples-w2-agree-002](../tilelang-examples-w2-agree-002/README.md)
  (`mode: "agree"`, `env: "tilelang"`): runs native Protocol 1 `agree` for all **13**
  same-environment Wave 2 TileLang original vs comparison-variant pairs.

## Reference status and Lean value ties

`cases.torch_reference` and `cases.negative_expected_values` in [cases.py](cases.py)
(and every PyTorch/Python reference evaluator used in this batch and its companion
judges) are **Python/PyTorch re-implementations of each kernel's specification**; they
are **not** mechanically derived from Lean.

To tie these Python/PyTorch re-implementations to the landed Lean proofs,
[test_tilelang_examples_w2.py](test_tilelang_examples_w2.py) runs committed hand-checked
CPU unit tests executing `cases.torch_reference` and `cases.negative_expected_values`
numerically against concrete closed Lean output-value witnesses for **every** kernel in
K-L.3, K-L.4, K-L.5, and K-L.7:

| Kernel / Family | Concrete Lean output-value witness (`file:line`) | Symbolic Lean spec theorem (`file:line`) | Tied status in `test_tilelang_examples_w2.py` |
| --- | --- | --- | --- |
| K-L.3 `RowWiseSum` (`row_wise_sum`, `row_wise_sum_reversed`, `row_wise_sum_wrong_axis`) | [reduce/Check.lean](../../../../bench/tilelang/examples/reduce/Check.lean)`#L9-L15,L28-L29,L41-L48` (`four_runs`: `[-3, -1, -5]` -> `-9`), `L51-L52` (`wrong_axis_fails`); [equiv/Check.lean](../../../../bench/equiv/examples/Check.lean)`#L291-L315,L346-L354` (`client_pair4_rowWiseSum_variants`: `[5, 6, 7, 8]` -> `26`) | [reduce/RealCorrect.lean](../../../../bench/tilelang/examples/reduce/RealCorrect.lean)`#L11,L16,L32`; [equiv/Reduce.lean](../../../../bench/equiv/examples/Reduce.lean)`#L516,L537,L560` | Concrete Lean witness checked (positive + variant + wrong-axis negative) |
| K-L.3 `RowWiseMax` (`row_wise_max`, `row_wise_max_inlined`) | [reduce/Check.lean](../../../../bench/tilelang/examples/reduce/Check.lean)`#L9-L15,L31-L37,L41-L48` (`four_runs`: `[-3, -1, -5]` -> `-1`); [equiv/Check.lean](../../../../bench/equiv/examples/Check.lean)`#L360-L383,L421-L439` (`client_pair5_rowWiseMax_variants`: `[5, 12, 7, 8]` -> `12`) | [reduce/RealCorrect.lean](../../../../bench/tilelang/examples/reduce/RealCorrect.lean)`#L21,L26`; [equiv/Reduce.lean](../../../../bench/equiv/examples/Reduce.lean)`#L584,L605` | Concrete Lean witness checked (positive + inlined variant) |
| K-L.4 `SoftmaxStable` (`naive_softmax`, `stable_softmax`) | [equiv/Check.lean](../../../../bench/equiv/examples/Check.lean)`#L445-L470,L533-L554` (`client_pair6_softmaxStable_and_naive`: `[0, ln 3]` -> `[1/4, 3/4]`); [softmax/Check.lean](../../../../bench/tilelang/examples/softmax/Check.lean)`#L10-L37` (`all_four`: `[0, 1]` -> `[1/(1+e), e/(1+e)]`) | [softmax/RealCorrect.lean](../../../../bench/tilelang/examples/softmax/RealCorrect.lean)`#L12,L17`; [equiv/Softmax.lean](../../../../bench/equiv/examples/Softmax.lean)`#L535,L560` | Concrete Lean witness checked (exact BF16 `[0.25, 0.75]` + `[0, 1]` row) |
| K-L.4 `OnlineSoftmax` (`stableSoftmaxKernel`, `onlineSoftmaxKernel`) | [equiv/Check.lean](../../../../bench/equiv/examples/Check.lean)`#L445-L470,L556-L577` (`client_pair7_onlineSoftmax_and_batch`: `[0, ln 3]` -> `[1/4, 3/4]`); [softmax/Check.lean](../../../../bench/tilelang/examples/softmax/Check.lean)`#L10-L37` (`all_four`: `[0, 1]`) | [softmax/RealCorrect.lean](../../../../bench/tilelang/examples/softmax/RealCorrect.lean)`#L23,L30`; [equiv/Softmax.lean](../../../../bench/equiv/examples/Softmax.lean)`#L583,L611` | Concrete Lean witness checked (FP32 `[0.25, 0.75]` + `[0, 1]` row) |
| K-L.5 `StableLogSumExp` (`direct_logsumexp`, `stable_logsumexp`, `guarded_logsumexp`, `logsumexp_missing_max`, `logsumexp_wrong_reduce`) | [logsumexp/Check.lean](../../../../bench/tilelang/examples/logsumexp/Check.lean)`#L44-L60,L86-L121` (`witness_logsumexp_reversed`: `[0, 0, 0]` -> `ln 3`, `[2, 2, 2]` -> `2 + ln 3`), `L147-L182` (`witness_guarded_keep_branch`: `[0]` -> `0`), `L198-L204` (`witness_shift_invariance`: `[5, 5, 5]` -> `5 + ln 3`), `L234-L238` (`witness_missing_max_negative`: `[2, 2, 2]` -> `ln 3 != 2 + ln 3`), `L252-L256` (`witness_wrong_reduce_negative`: `[2, 2, 2]` -> `2 != 2 + ln 3`) | [logsumexp/Correct.lean](../../../../bench/tilelang/examples/logsumexp/Correct.lean)`#L1748,L1765,L1782,L1887,L1920,L1974` | Concrete Lean witness checked (all 3 positive variants + both negatives) |
| K-L.5 `Welford` (`welford_online`, `welford_twopass`, `welford_online_sq_delta`, `welford_online_reset_in_loop`) | [welford/Check.lean](../../../../bench/tilelang/examples/welford/Check.lean)`#L42-L63,L86-L137` (`witness_welford_reversed`: `[1, 3, 5, 7]` -> `Mean=4, M2=20, Var=5`; `[2, 2, 6, 10]` -> `Mean=5, M2=44, Var=11`), `L181-L188` (`witness_welford_single_row_triton_spec`), `L232-L238` (`witness_sq_delta_negative`: `M2=30 != 20, Var=7.5 != 5`), `L259-L265` (`witness_reset_in_loop_negative`: `M2=12 != 20, Var=3 != 5`) | [welford/Correct.lean](../../../../bench/tilelang/examples/welford/Correct.lean)`#L1907,L1924,L1967,L2103,L2231` | Concrete Lean witness checked (online + two-pass + both negatives across `mean`, `m2`, `var`) |

## Reproduction and offline judging

Run from the repository root (CPU-only, no GPU required):

```sh
B=experiments/interp_gpu/batches/tilelang-examples-w2-002
PYTHONPATH=scripts python3 -B "$B/runner.py" --check
python3 -B -m unittest discover -s "$B" -p 'test_*.py'
```

After a GPU result bundle is returned on `gpu-results`, judge it offline:

```sh
PYTHONPATH=scripts python3 -m gpurun check-platform "$B" "$BUNDLE" &&
python3 -B "$B/judge.py" "$BUNDLE" --request-commit "$REQUEST_COMMIT" --format markdown
```
