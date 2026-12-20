# K-S.3 (#292) · Allgather, then GEMM

The target is the [fixed overlapping variant](../allgather_gemm/example_allgather_gemm_overlapped_fixed.py#L55-L70)
of the [pinned TileScale example](../allgather_gemm/REPORT.md), at the CTA granularity of
[the K-S.2 contract](../allgather_gemm/Contract.lean#L148-L255). The public theorems are in
[RealCorrect.lean](RealCorrect.lean), namespace `VeriTile.Bench.TileScale.AllGatherGemm.Proof`.

## Universal judgment for the launch

`twoRank_correct` proves `RankJob 2`, `ImplementsAll`, `Completes` and
`CanCompleteFromEveryPrefix` for a single call with six CTAs, one row per rank,
two inner products of length two per rank and one local output column. Every
complete schedule gives the entire [signed real output](../../../../VeriTile/Dist/Spec/ReduceScatter.lean#L61-L78)
with the destination's own B, the gathered A cells and the remote flags.
`remote_wait_fired` tracks both remote cursors to an issued system acquire in
the committed history. A cursor merely parked on the wait does not count.

[Ranked.lean](Ranked.lean) corrects one metadata field in the input. K-S.2
initializes both ranks' cells on [DistState.single](../../../../VeriTile/Dist/State.lean#L241-L246),
which advertises one rank. `twoRankInit` advertises two. Swapping the counts
preserves runs in both directions, including blocked waits, since these programs
do not query that field. `fixed_correct` also checks the original K-S.2 initial state.

**Removing the wait.** `early_load` checks the zero flag disables the acquire
and exhibits a two-step execution of the mutant reading 99 while the flag is
still zero. Separately, `early_gemm_fails` transports the
[K-S.2 complete counterexample](../allgather_gemm/Contract.lean#L3725-L3754)
to the same two-rank initialization. The corrupt cell holds 1188 instead of
43. This refutes the output conjunct of `ImplementsAll` directly.

## Arbitrary rank count at one destination

For every R ≥ 2, [the receiver projection](Symbolic.md) proves the S4
judgment for one destination, including the actual acquire for each of its
remote rows. Each shard has shape 1 × 2. The result holds for arbitrary
real data. Removing the first wait admits both a race and a wrong output.
This separate launch uses immutable source snapshots and release SET.
It does not establish the projection of a simultaneous R-rank run.

## Arbitrary shapes at the tensor level

`owner_covered` checks the inclusive owner interval used in
[both fixed loops](../allgather_gemm/example_allgather_gemm_overlapped_fixed.py#L127-L190).
For any positive row block size, arbitrary rank count, shard height, inner
dimension, local width and real inputs, `overlap_eq_allGatherGemm` proves
equality for every timing satisfying `Ordered`. Each remote pull finishes
before publication. Each required wait observes that publication before
its tile reads. The read model selects between arbitrary old data and the
new shard per cell. Local rows are available at bootstrap. `ordered_exists`
supplies a schedule of times for every shape. `crossing_fails` checks that
testing only the first owner admits a stale read on row 129 of the tile
[128,255] with 129 rows per shard.

The arbitrary-shape timing model
assumes one successful publication per remote chunk and a zeroed flag on entry.
It does not derive these timings, grid coverage or floating-point rounding
from arbitrary-size S4 executions. Note: the waited flag is local to the
destination and written by its own pull CTA; the model does not need
`scope="sys"` (a `.gpu` pair also pairs). The [K-S.2 source and precision limits](../allgather_gemm/REPORT.md#L75)
still apply. No GPU, compiler or hardware ordering claim is made.
