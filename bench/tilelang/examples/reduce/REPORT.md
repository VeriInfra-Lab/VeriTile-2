# K-L.3 · FP32 row reductions

The four project-authored [TileLang kernels](kernels.py) implement the [selected](../SELECTION.md)
[RowWiseSum](https://github.com/VeriInfra-Lab/VeriTile/blob/3a0d07615a31b28e46ceff9660ce44351c425a73/bench/examples/RowWiseSum/RowWiseSum.py#L12-L27)
and [RowWiseMax](https://github.com/VeriInfra-Lab/VeriTile/blob/3a0d07615a31b28e46ceff9660ce44351c425a73/bench/examples/RowWiseMax/RowWiseMax.py#L12-L25)
examples and their comparisons. The reference IO and real statements use row
stride `N = nCol`, width `B = blockSize` and one output cell at the program ID.
These examples use the [pinned TileLang reduction API](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/tilelang/language/reduce_op.py#L64-L84).

## Entry points and scope

[RealCorrect.lean](RealCorrect.lean) proves successful execution for each CTA
`i < M ≤ 2^31` on live rank zero, with `0 < B ≤ N < 2^31`. Each of the B input
cells at `X[i*N + j]` must hold the supplied real in FP32 storage. The full tile
fits in the row, without masks. A5.5 requires a positive reduced extent even
for sum. No precondition constrains the old accumulator, padding or output.
Each successful CTA writes its scalar to `Out[i]` and preserves all other
rank-zero global cells. Fast math is disabled.

| Lean theorem | Input order in the fold | Real output |
| --- | --- | --- |
| `row_wise_sum` | 0 through B−1 | `TiledReduction.tileSum xs` |
| `row_wise_sum_reversed` | B−1 through 0 | the same sum by the finite reversal permutation |
| `row_wise_max` | 0 through B−1 | `TiledReduction.tileMax h xs` |
| `row_wise_max_inlined` | 0 through B−1 | the same maximum, accumulator read inlined |

[Source.lean](Proofs/Source.lean) checks specialization of the complete
[quotations](Kernels.lean) at symbolic sizes. Before executing, `runCTA` requires the
bound program to match the staging loop and either the direct store or the
two-statement alias store. The `doubled_store_fails` control keeps the same
tile call and changes just the output to `Acc[0] * 2.0`. It is admitted but
the CTA refuses it. This is a specialized interpreter for these forms.
The TileLang operator writes
a buffer, so both max forms allocate a fragment for the result. One reads it
through a scalar alias and the other directly in the store.

[runCTA](IO.lean) is a local composition for these five source forms. It reads
the serial load direction from `Program.loops`, stages one element at a time
and executes the actual `Program.tileOps` call through `TileOpCall.run` and
`reduceLibrary`. The loop interpretation and scalar alias elimination are
specific to the checked source forms. This proof does not establish a general
interpreter for mixed loops and tile operators. The one-thread CTA avoids
parallel staging assumptions. The store uses `Expr.storeCell` with trivial
rounding. There is no grid schedule, IEEE equivalence, compiler or GPU claim.

[fragment_run](Proofs/Fragment.lean) takes arbitrary fragment names, CTA and
width. In the signed A5.5 contract, axis 1 of `[1,B]` is consumed in increasing
index order, starting with lane zero and folding left with `clear=True`.
[Fold.lean](Proofs/Fold.lean) identifies the exact-real results with the
reference functions. The FP rules and intermediate guards of the Triton
reversal proof do not justify an unconditional floating-point reassociation.

**NaN boundary (`#2372` tier-A decision, Candidate A under `#1709`):** Because
the Lean semantics in `RealCorrect.lean` and `Fold.lean` is real-valued, NaN
inputs lie **outside the model**. In the Wave 2 H800 (`sm_90`) GPU runs at
request commit `c195008fd8e71f34cdd78a41799f289c05064163` (evidence only, with
no ledger row change), every finite and Lean-tied entry matched:

- **TileLang compare ([`#2368`](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2368#issuecomment-7880305545), `gpu-results` [`ae278c2c8`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/ae278c2c86069d7b804d0e471e9b9c75cade6c08/results/tilelang-examples-w2-001), TileLang `35850c06875bcc84751417982bf7b4d662bafdbc`):** 10/11 `reduce` entries agreed (`9 match_bit_identical`, `1 expected_compile_rejected` on `row_wise_sum_wrong_axis`; batch total 31/35 agree, 0 forbidden outcomes). On `reduce/row_wise_max/special`, row 3 of the `[8, 4]` FP32 input contains a NaN: TileLang dropped the NaN and returned `1.395751953125` (output SHA-256 `176fe2f53246a8964a89f429a00f0fa51582de4d168cf4030d2a0c89209720aa`), while the PyTorch reference propagated NaN (reference SHA-256 `06d79b805af89be0b44690aa37520c7daa17559503f240fc66510832bfe1ec0f`), with `max_abs = 0` on every other row.
- **Triton compare and cross-front-end pairing ([`#2370`](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2370#issuecomment-7880306896), `gpu-results` [`44b2ba3e9`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/44b2ba3e96905b866e40fd6fcfb41bfb6970c97a/results/tilelang-examples-w2-triton-001), Triton `3.5.1`):** 9/10 `reduce` entries agreed bit-for-bit (batch total 27/28 agree, 0 value disagreements between front ends). On `reduce/row_wise_max/special`, Triton produced a byte-identical output to TileLang (same SHA-256 `176fe2f53246a8964a89f429a00f0fa51582de4d168cf4030d2a0c89209720aa`).
- **TileLang variant agreement ([`#2369`](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2369#issuecomment-7880306184), `gpu-results` [`e533bc08e`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/e533bc08e539b018f514d5b9406f71c632cd307d/results/tilelang-examples-w2-agree-001)):** all 4/4 `reduce` variant pairs (`row_wise_sum_vs_reversed` and `row_wise_max_vs_inlined`, `normal` and `boundary`) agreed bit-for-bit (batch total 11/13 agree).

Per `#2372`, the PyTorch reference is kept unchanged and the superseding `-002`
batches (`tilelang-examples-w2-002`, `tilelang-examples-w2-triton-002`) classify
`reduce/row_wise_max/special` apart from agree and disagree as
`out_of_model_scope` (while still rejecting any non-NaN mismatch or footprint
violation).

## Controls

[Check.lean](Check.lean) uses row 1 of a two-row input with stride 5, width 3
and values `[-3, -1, -5]`. The four executions produce −9 and −1 with 47 in
the old accumulator. Changing only the sum axis to 0 in the admitted control
forces shape rejection for every B > 1. The two possible shapes are `[B]` and
`[1,B]`, while the destination has shape `[1]`. At B = 1 this argument would
fail. At B = 0 the normal axis is empty, and all four entries fail under
A5.5. The file also checks axioms and prints trust dependencies.

Run `python3 -B bench/tilelang/examples/reduce/check_correspondence.py` to
compare every complete Python function AST to its quotation and exercise
six mutations covering the axis, clear flag, order, row, store and operator.
This check parses the files without importing TileLang.
