# Four paired single-GPU examples

These are project-authored TileLang sources for [#2586](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2586).
Each directory contains its own Python entries, Lean quotations and proofs.
The names below refer to the final theorems in each proof file. They compare
one complete input window on the two front ends. The Triton execution must
succeed and all corresponding output cells must agree in the stated model.

| Example | TileLang source and reference | Proof | Floating-point boundary |
| --- | --- | --- | --- |
| HyperConnectionsDepth | [Python](hyperconnectionsdepth/kernels.py) / [Lean](hyperconnectionsdepth/Kernels.lean) | [tilelang_scalar, scalar_cross_frontend, scalar_wrong_base, tilelang_matrix and matrix_cross_frontend](hyperconnectionsdepth/Correct.lean) | The [Triton rewrite](../../examples/HyperConnectionsDepth/FPEquiv.lean) commutes the final sum with finite operands. Serial dot accumulation here can differ from the Triton dot. |
| HyperConnectionsWidth | [Python](hyperconnectionswidth/kernels.py) / [Lean](hyperconnectionswidth/Kernels.lean) | [tilelang_scalar, scalar_cross_frontend, scalar_wrong_base and matrix_cross_frontend](hyperconnectionswidth/Correct.lean) | The [Triton rewrite](../../examples/HyperConnectionsWidth/FPEquiv.lean) requires finite operands for scalar multiplication and a profiled reciprocal rule at both matrix sites. The intermediate changes only the first site. |
| LogExp | [Python](logexp/kernels.py) / [Lean](logexp/Kernels.lean) | [tilelang_row, cross_frontend and wrong_base](logexp/Correct.lean) | The [finite-input Triton rule](../../examples/LogExp/FPEquiv.lean) applies to libdevice. Both candidates retain the guard `0.5 < abs(x) <= 80` and the masked fallback. TileLang uses base-two operations. |
| SoftmaxReciprocal | [Python](softmaxreciprocal/kernels.py) / [Lean](softmaxreciprocal/Kernels.lean) | [same_execution and cross_frontend](softmaxreciprocal/Correct.lean) | The [Triton contract](../../examples/SoftmaxReciprocal/Contract.lean) needs finite numerators, a finite nonzero denominator and a reciprocal rule. The real proof compares both shifted reductions and the BF16 store with abstract rounding. |

The matrix endpoint of HyperConnectionsWidth counts as **proof on hand
model**. Its `matrixRow` checks the AST against a pattern and then returns a
tile formula. This endpoint remains a coverage gap pending migration to the
[TileLang executor](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2594).
The executor refuses the Width matrix source as written: its output shape
`[M, S + N, D]` is not a list of specialized integers. LogExp, both scalar
HyperConnections endpoints and the Depth matrix endpoint run on that executor:
`tilelang_row`, each `tilelang_scalar` and `tilelang_matrix` evaluate the bound
program with `Program.execCta` for arbitrary shapes, rounding models and host
constants, and `wrong_base` and each `scalar_wrong_base` state the GPU control.
`matrix_cross_frontend` of Depth matches every output cell of the executor run
with the Triton recurrence when `Consts` holds log2(e) and ln(2). SoftmaxReciprocal uses the K-L.4 `runCTA` with A5.5 tile dispatch.
For all four examples, **FP: waits for upstream**. The exact-real results
below do not settle the floating-point comparison.

## What is checked

- [Source comparison](check_paired_sources.py) reconstructs each Python function from its quotation and checks the AST including decorators. One changed scale index per entry must fail. Both front ends disable their indicated fast-math or fusion option in the requests.
- Softmax uses the K-L.4 readback and frame model with the two A5.5 reductions. The reciprocal version changes the last loop and stores to the same BF16 cells. LogExp executes the serial loop, the scalar assignments, `T.exp2`, `T.log2`, `T.if_then_else` and the FP32 store of the bound source. Each scalar HyperConnections kernel executes its point reads, the division by `Tau[0]`, `T.exp2`, the products, the Depth sum and the FP32 stores of the bound source. The Depth matrix kernel executes the four local allocations, the serial row and column updates for any iteration count, the in-place weight loop, the `Mix` reduction and the FP32 output stores of the bound source.
- The [shared HyperConnections model](hyperconnectionsdepth/Sinkhorn.lean) matches the Width matrix program to a serial loop pattern. It interprets local buffers as tiles, a complete sum as a reduction, and the final products as dot operations. It follows every row update with the column update on the new row values, for arbitrary finite iteration counts. Width packs the two results on axis 1, residual first. Its proof observes the two logical slices. Shape and stride validity, disjoint buffers, positive dimensions and a positive finite temperature are launch requirements.
- The model supplies exact log2(e) and ln(2). The device receives FP32 approximations. These are exact-real results under the stated interpretations. The correspondence between a matched pattern and its formula is a modeling assumption. No general TileLang lowering, TIR correspondence, cross-front-end FP equality, or transfer of a guarded Triton rule to different TileLang instructions is established. The FP limits registry is unchanged.

## Reproduction

From the repository root run the following commands.

```sh
lake build TileLangPairedExamples
python3 -B bench/tilelang/examples/check_paired_sources.py
python3 -B bench/tilelang/examples/paired_gpu.py
python3 -B bench/tilelang/examples/test_paired_gpu.py
```

The [batch harness](paired_gpu.py) checks eight manifests, one per example and
environment, and writes them only with `--write`. The [CPU tests](test_paired_gpu.py)
exercise the serial Python bodies with scalar stand-ins and synthetic protocol
bundles. These tests do not run a GPU compiler.

## GPU hand-off

Use the [GPU exchange protocol](../../../documents/GpuExchangeProtocol.md) on a
single H800 per request. Each untimed run can share a GPU. Reserve 4 GiB free
per GPU for the context and compiler, well above the small tensor payload.
Announce each directory separately on the same merged main commit with
`gpu:request` at creation. For each stem in the table, the two directories are
`experiments/interp_gpu/batches/paired-<stem>-tilelang-001` and
`experiments/interp_gpu/batches/paired-<stem>-triton-001`.

| Family | Stem | Positive cases per environment | Required disagreement |
| --- | --- | ---: | --- |
| HyperConnectionsDepth | hyperconnectionsdepth | 4 | scalar original with zero exponential scale |
| HyperConnectionsWidth | hyperconnectionswidth | 6 | scalar original with zero exponential scale |
| LogExp | logexp | 2 | direct identity with zero exponential scale |
| SoftmaxReciprocal | softmaxreciprocal | 2 | direct softmax with zero exponential scale |

The inputs have two samples, row width 32 or matrix dimensions 16 × 16 × 16,
two normalization rounds for matrices and temperature 1.25. The two pinned
environments use identical generated tensors. On the control, Triton repeats
its original and TileLang receives zero in place of log2(e). A missing write,
an exception or an arbitrary mismatch cannot satisfy this control. The
[judge](judge_paired.py) also compares each output with an independent CPU
formula, including the predicted wrong-base result. It uses the standard
footprint and floating tolerance checks and reports the stricter FP32 counts.
Report failed compilation and environment errors separately.

```sh
python3 -B bench/tilelang/examples/judge_paired.py FAMILY TILELANG_BUNDLE TRITON_BUNDLE MAIN_SHA --sharing "observations from both GPU receipts"
```

All four pairs passed on 2026-12-23: HyperConnectionsDepth (#2713, #2714),
HyperConnectionsWidth (#2715, #2716), LogExp (#2717, #2718) and
SoftmaxReciprocal (#2725, #2726). Each wrong-base control disagreed as
predicted. A pass covers the listed fixtures only.
