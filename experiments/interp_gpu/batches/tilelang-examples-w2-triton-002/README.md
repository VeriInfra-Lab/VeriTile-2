# K-L Triton counterpart Wave 2 GPU compare batch (`tilelang-examples-w2-triton-002`, Refs #235, #2372)

This Protocol 1 `compare` request runs all **28** Wave 2 Triton `3.5.1` counterpart
cases on one visible `sm_90` GPU using **byte-identical inputs** to
[tilelang-examples-w2-002](../tilelang-examples-w2-002/README.md), enabling offline
cross-front-end Triton <-> TileLang agreement judging. No GPU request issue is opened
here; no GPU result is attached.

## Supersedes `tilelang-examples-w2-triton-001` (`#2370`, `#2372`)

This batch supersedes `tilelang-examples-w2-triton-001` (judged in
[#2370](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2370#issuecomment-7880306896),
`gpu-results` `44b2ba3e9` at `c195008fd`). Inputs, quoted source files, source
SHA-256 pins, and the PyTorch reference are **unchanged**. Per `#2372`:

- In standalone and cross-front-end modes, `reduce/row_wise_max/special` is
  classified apart from agree and disagree as `out_of_model_scope` (NaN lies
  outside the real-valued Lean model) only when footprint is clean, every non-NaN
  reference cell matches, and (in cross-front-end mode) Triton and TileLang agree
  with each other.
- In cross-front-end mode with `tilelang-examples-w2-002`, `welford/welford_twopass/*`
  entries where Triton passes and TileLang fails compilation with both
  `TileLangCompileError` and the pinned `ones_f` LayoutInference signature are
  classified apart from agree and disagree as `compile_refusal` (`#1709` candidate).
- Every other entry is scored identically to `-001`; any real disagreement on any
  other entry still fails.

## Scope (28 paired cases)

- **K-L.3 / K-L.7 Pairs 4-5 (10 tests):**
  - `RowWiseSum` ([RowWiseSum.py](../../../../bench/examples/RowWiseSum/RowWiseSum.py)):
    `row_wise_sum` (`normal`, strided `boundary`, `special`) and `row_wise_sum_reversed`
    (`normal`, strided `boundary`).
  - `RowWiseMax` ([RowWiseMax.py](../../../../bench/examples/RowWiseMax/RowWiseMax.py)):
    `row_wise_max` (`normal`, strided `boundary`, `special`) and `row_wise_max_inlined`
    (`normal`, strided `boundary`).
- **K-L.4 / K-L.7 Pairs 6-7 (8 tests):**
  - `SoftmaxStable` ([SoftmaxStable.py](../../../../bench/examples/SoftmaxStable/SoftmaxStable.py)):
    `naive_softmax` and `stable_softmax` (BF16, `normal` and `boundary`).
  - `OnlineSoftmax` ([OnlineSoftmax.py](../../../../bench/examples/OnlineSoftmax/OnlineSoftmax.py)):
    `stableSoftmaxKernel` and `onlineSoftmaxKernel` (FP32, `normal` and `boundary`,
    `enable_fp_fusion=False`).
- **K-L.5 Triton counterparts (10 tests):**
  - `StableLogSumExp` ([StableLogSumExp.py](../../../../bench/examples/StableLogSumExp/StableLogSumExp.py)):
    `direct_log_sum_exp` (paired with TileLang `direct_logsumexp`) and `guarded_log_sum_exp`
    (paired with TileLang `stable_logsumexp` and `guarded_logsumexp`) across `normal`
    `[4, 128]` and 3-branch `boundary` `[8, 4]`.
  - `Welford` ([Welford.py](../../../../bench/examples/Welford/Welford.py)):
    `onlineWelfordKernel` and `twopassWelfordKernel` (`M = 1` per-program contract,
    `enable_fp_fusion=False`, `normal` `[1, 128]` and `boundary` `[1, 32]`), paired on
    both shared outputs (`mean` BF16 `[1]` and `var` BF16 `[1]`) with TileLang
    `welford_online` and `welford_twopass`.

Together with Wave 1's `tilelang-examples-triton-001` (Wave 1 PR `#2319`)
(K-L.7 Pairs 1-3: `VectorAdd`, `FusedSiLU`, `FusedSwiglu`), all 7 landed K-L.7 (`#234`)
Triton <-> TileLang pairs plus K-L.5 counterparts are covered on byte-identical inputs.

## Reference status and Lean value ties

`cases.torch_reference` in [cases.py](../tilelang-examples-w2-002/cases.py) (used by
`runner.py::reference` and both standalone and cross-front-end judges) is a
**Python/PyTorch re-implementation of each kernel's specification**; it is **not**
mechanically derived from Lean.

Every paired kernel family is tied in committed CPU unit tests
([test_tilelang_examples_w2_triton.py](test_tilelang_examples_w2_triton.py) and
[test_tilelang_examples_w2.py](../tilelang-examples-w2-002/test_tilelang_examples_w2.py))
to concrete closed Lean output-value witnesses:

| Paired Family | Concrete Lean output-value witness (`file:line`) | Symbolic Lean spec theorem (`file:line`) |
| --- | --- | --- |
| K-L.3 / K-L.7 Pair 4 `RowWiseSum` | [equiv/Check.lean](../../../../bench/equiv/examples/Check.lean)`#L291-L315,L346-L354` (`[5, 6, 7, 8]` -> `26`); [reduce/Check.lean](../../../../bench/tilelang/examples/reduce/Check.lean)`#L9-L15,L28-L29,L41-L48` (`[-3, -1, -5]` -> `-9`) | [equiv/Reduce.lean](../../../../bench/equiv/examples/Reduce.lean)`#L516,L537,L560` |
| K-L.3 / K-L.7 Pair 5 `RowWiseMax` | [equiv/Check.lean](../../../../bench/equiv/examples/Check.lean)`#L360-L383,L421-L439` (`[5, 12, 7, 8]` -> `12`); [reduce/Check.lean](../../../../bench/tilelang/examples/reduce/Check.lean)`#L9-L15,L31-L37,L41-L48` (`[-3, -1, -5]` -> `-1`) | [equiv/Reduce.lean](../../../../bench/equiv/examples/Reduce.lean)`#L584,L605` |
| K-L.4 / K-L.7 Pair 6 `SoftmaxStable` | [equiv/Check.lean](../../../../bench/equiv/examples/Check.lean)`#L445-L470,L533-L554` (`[0, ln 3]` -> `[1/4, 3/4]`); [softmax/Check.lean](../../../../bench/tilelang/examples/softmax/Check.lean)`#L10-L37` (`[0, 1]`) | [equiv/Softmax.lean](../../../../bench/equiv/examples/Softmax.lean)`#L535,L560` |
| K-L.4 / K-L.7 Pair 7 `OnlineSoftmax` | [equiv/Check.lean](../../../../bench/equiv/examples/Check.lean)`#L445-L470,L556-L577` (`[0, ln 3]` -> `[1/4, 3/4]`); [softmax/Check.lean](../../../../bench/tilelang/examples/softmax/Check.lean)`#L10-L37` (`[0, 1]`) | [equiv/Softmax.lean](../../../../bench/equiv/examples/Softmax.lean)`#L583,L611` |
| K-L.5 `StableLogSumExp` | [logsumexp/Check.lean](../../../../bench/tilelang/examples/logsumexp/Check.lean)`#L44-L60,L86-L121` (`[0, 0, 0]` -> `ln 3`, `[2, 2, 2]` -> `2 + ln 3`), `L147-L182` (`[0]` -> `0`) | [logsumexp/Correct.lean](../../../../bench/tilelang/examples/logsumexp/Correct.lean)`#L1748,L1765,L1782,L1887` |
| K-L.5 `Welford` | [welford/Check.lean](../../../../bench/tilelang/examples/welford/Check.lean)`#L181-L188` (`[1, 3, 5, 7]` -> `Mean=4, Var=5`), `L42-L63,L86-L137` (`[2, 2, 6, 10]` -> `Mean=5, M2=44, Var=11`) | [welford/Correct.lean](../../../../bench/tilelang/examples/welford/Correct.lean)`#L1907,L1924,L1967` |

## Reproduction and offline judging

Run from the repository root (CPU-only, no GPU required):

```sh
B=experiments/interp_gpu/batches/tilelang-examples-w2-triton-002
PYTHONPATH=scripts python3 -B "$B/runner.py" --check
python3 -B -m unittest discover -s "$B" -p 'test_*.py'
```

After both raw GPU bundles are returned on `gpu-results`, judge standalone Triton
and cross-front-end Triton <-> TileLang agreement offline:

```sh
python3 -B "$B/judge.py" "$TRITON_BUNDLE" --request-commit "$TRITON_COMMIT" --format markdown
python3 -B "$B/judge.py" "$TRITON_BUNDLE" --request-commit "$TRITON_COMMIT" \
  --tilelang-bundle "$TILELANG_BUNDLE" --tilelang-request-commit "$TILELANG_COMMIT" \
  --format markdown
```
