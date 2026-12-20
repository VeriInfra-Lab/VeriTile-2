# Arbitrary rank counts in the S4 receiver projection

[Symbolic.lean](Symbolic.lean) checks the fixed pull variant for each destination
`r : Fin (n + 2)` separately. The rank count is arbitrary and at least two.
Each rank owns a 1 × 2 real row of A and a 2 × 1 real column of B.
The input values are unrestricted. The result is the full column of
[allGatherGemm](../../../../VeriTile/Dist/Spec/ReduceScatter.lean#L61-L78)
on that destination.

## What runs

The fixed variant [pulls in cyclic order and publishes each remote chunk](../allgather_gemm/example_allgather_gemm_overlapped_fixed.py#L55-L70).
The projection uses the same order on `Fin (n + 2)`, skipping the local rank.
`source_cell` identifies each payload word with its immutable input cell.
[MultiLayout](../../../../VeriTile/Equiv/ChunkedMulti.lean#L40-L146) runs one
publisher and one eager receiver CTA on the destination. There are two plain
stores per remote chunk and a system-release SET of that chunk's flag to 1.
The receiver waits for EQ 1 with system acquire, then multiplies the two
published cells by the destination's B cells before the next wait. The local
row uses its bootstrap cells in the first compute segment. No flag is emitted
or waited on for the local row.

## Checked claims

- `receiver_correct` proves `ImplementsAll` and `Completes`. It discharges
  the layout conditions of [eager_correct](../../../../VeriTile/Equiv/ChunkedMulti.lean#L2215-L2224),
  then evaluates the canonical memory by induction on the list of chunks.
  The proof needs no input hypothesis about safety, timing or the final product.
- `waits_fire` checks that each remote wait appears as an issued acquire
  in the history of every completed run.
- `early_races` shows that removing the first wait admits a data race for
  every input. `early_wrong` exhibits a complete run of that mutant for
  A entries 3 and B entries 1. The two old words 99 give 198 instead of 6.

## Limits

This is a separate S4 launch for each destination. It does not prove a
projection from one simultaneous all-rank launch. Source reads are immutable
snapshots. The library represents publication by a release SET bump, while
[the original K-S.2 launch](../allgather_gemm/Contract.lean#L148-L229)
uses a release store. No equivalence of those traces is presumed. Note: the
waited flag is local to the destination and written by its own pull CTA; the
model does not need `scope="sys"` (a `.gpu` pair also pairs). The receiver
serializes the [fixed GEMM tiles](../allgather_gemm/example_allgather_gemm_overlapped_fixed.py#L126-L141),
and the local row may be delayed until the first remote chunk. The result does
not establish CTA swizzling, arbitrary shard sizes, BF16 rounding, multiple
calls, device termination or GPU behavior. For the six-CTA launch and the
arbitrary-shape timing theorem, see [the main report](REPORT.md).
