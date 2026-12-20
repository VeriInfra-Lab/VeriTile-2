# GEMM followed by reduce-scatter (#294)

[Correct.lean](Correct.lean) proves a two-phase, exact-real model. The
[transcription report](../gemm_reducescatter/REPORT.md) explains where the
pinned overlapping implementations leave this model's domain.

## Statement

For any rank count `n` and inner dimension `k`, each source rank holds
an `n × k` matrix A and a `k × 1` matrix B. Each destination has one
output cell. `initialData` relates these tensors to typed global memory.
The two launches use one CTA per rank, symmetric global regions and
synchronous memory segments.

1. `stage` reads each source's own A and B, computes their row dot products
   and writes destination `r`'s value into slot `q` at rank `r` for source
   `q`. Distinct sources write distinct slots. No read aliases a write.
2. After completion of the entire first launch, `job` reads its local slots.
   [T6 lines 187–196](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/examples/distributed/gemm_reducescatter/reduce_scatter_utils.py#L187-L196)
   start at `(r + 1) % n` and add the remaining slots in cyclic order.
   The model reuses [ringOrder](../../../nanogpt/allreduce/triton_dist/Contract.lean),
   a left-associated tree with no leading zero. At four ranks, destination
   two visits `[3,0,1,2]`. `ringOrder_covers` proves every source occurs once.

`after_scatter` proves `ImplementsAll` and `Completes` from a snapshot of
the scattered products. `two_phase` establishes that snapshot from the input
matrices for every completed first launch. Its nested `ImplementsAll` gives
safety at both phases and the signed `gemmReduceScatter` result at every
completed second launch. `Completes` provides a race-free completion per
phase. There is no fairness or physical termination claim.

`two_rank_run` exhibits completed runs with inner dimension one, different
rank contributions (one and two) and both outputs changing from minus seven
to three. `shared_counter_scope` moves rank 0's local T4 counter to rank 1
so that both ranks update the same word. It lowers both ADDs with
`Mem.lower .tileScale71e7145 .atomAdd "gpu" "release"`. The signed
`scopeConsistent` check rejects the cross-rank reliance. The check rejects every
release-only pair, including T4's unmodified local pair, because neither
ADD acquires. The separate scope control gives the reader `acq_rel` and fixes
the counter on rank 0. With two distinct CTAs, only the reader rank changes.
`local_counter_acq_rel` checks that the pair passes on rank 0.
`cross_rank_counter_acq_rel` checks that it fails with the reader on rank 1.
Both ADDs lower successfully in both tests. This control does not change T4.

## Limit of correspondence

The completion boundary in `two_phase` is a condition on how the model runs.
The T4 last producer has only a release increment. T6's collective barrier
at line 329 is commented out, and the destination's local stream join gives
no proof that all remote writes have arrived. The two-phase proof therefore
does not justify the original overlap. It also does not cover T5's peer
atomics, the full tile geometry, reduced-precision arithmetic, or a lowering
from the TileScale syntax to these launches. No source repair is assumed.

## Replay

Run `lake env lean bench/tilelang/overlap/gemm_reducescatter_proof/Correct.lean`
with its imports built. The file checks the axioms of the scope test and the
three result theorems, and prints the trust assumptions of the latter.
For negative controls, change the first `sharedCounter .gpu` to
`sharedCounter .sys`, the four-rank list to `[2,3,0,1]`, or the final value
in `two_rank_run` to two. Each corresponding obligation must fail.
