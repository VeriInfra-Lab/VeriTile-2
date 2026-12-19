# Two-rank allgather and grouped GEMM

[K-M.23](https://github.com/VeriInfra-Lab/VeriTile-2/issues/288) uses an
[original TileScale factory](allgather_group_gemm.py). Each rank contributes
one two-element int32 row, gathers both rows, and produces one output column.
Expert 0 consumes token 1, expert 1 consumes token 0. Each product has shape
(1×2) × (2×1). Both groups write in token order.

| Rank | Local token | Weights for experts 0 and 1 | Local outputs for tokens 0 and 1 |
| --- | --- | --- | --- |
| 0 | (1, 2) | (2, 1), (3, 2) | 7, 10 |
| 1 | (3, 4) | (1, 4), (2, 5) | 12, 19 |

Use fresh symmetric G and Ready on both ranks, with Ready initially zero.
One CTA copies its row locally and to its peer. A CTA barrier precedes the
leader's system release to the peer. Its system acquire waits for the other
row before the second barrier and the two products. See the
[copy](../../../../VeriTile/TileLang/Scale/Comm.lean) and
[memory](../../../../VeriTile/TileLang/Scale/Mem.lean) models.

[The source check](check_sources.py) compares the complete factory AST to the
quotation. [The S4 client](Kernels.lean) is a separate hand transcription
at CTA boundaries. It groups the two copies into one segment per rank, keeps
the remote release and local acquire as separate events, and reads the
gathered cells and rank-local weights for the products. The fixture uses
natural numbers for nonnegative, in-range int32 operands and intermediates.
The unreduced explorer checks both outputs on each rank and both flags.
Relaxing either the flag store or the wait still gives the same final values.
The explorer checks that the wait is present. It does not check release/acquire
ordering or data-race freedom.

Dropping the peer wait permits a stale result. Selecting the other expert
changes the products. This checks one fixture, with no proof of general
lowering, lane interleavings, repeated launches, or GPU execution.

From the repository root run `python3 -B bench/tilelang/moe/allgather_group_gemm/check_sources.py`
and `lake env lean bench/tilelang/moe/allgather_group_gemm/Kernels.lean`.
