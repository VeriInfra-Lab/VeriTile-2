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
