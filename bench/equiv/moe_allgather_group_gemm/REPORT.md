# Two-rank grouped GEMM output comparison

[#289](https://github.com/VeriInfra-Lab/VeriTile-2/issues/289) compares the
[TileScale CTA model](../../tilelang/moe/allgather_group_gemm/Kernels.lean)
with the [fixed D6 consumer](../../dist/moe/allgather_group_gemm/Proofs/Launch.lean)
using one initial state. X and W carry the TileScale operands. The D6 buffers
a and b hold the gathered rows and rank-local weights. Both programs write Y.
The comparison decodes the nonnegative integer fixture and the FP16-tagged
real values into optional reals. Missing values stay distinct from zero.

[Correct.lean](../../tilelang/moe/allgather_group_gemm_proof/Correct.lean)
checks the unreduced schedule tree in Lean. Five moves per rank suffice,
including the peer wait. The tree has complete runs, no cutoff and no
deadlock. Every completed run gives (7, 10) and (12, 19) with both flags set.
Removing the peer wait admits a complete run with (7, 0) and (12, 19), even
though both flags are set by the end.

[Equiv.lean](Equiv.lean) proves the following results.

- `tile_meets_spec` proves all four output values against D6's S7 allgather
  and expert product for two rows, K = 2, TOP_K = 1 and expert 1 − token.
- `rank_equiv` proves V0.1 `DistEquiv` for each rank's pair of decoded outputs.
  Both sides have complete runs. `missing_wait_not_equiv` refutes that
  equivalence at rank 0 without the wait.

D6 launches one rank at a time from a gathered operand. The fixture discharges
`Gathered` and `RoutingTables`. The D6 launch theorem retains the registered
A20 assumption. This comparison covers neither a concurrent Triton gather
implementation nor the equivalence of synchronization traces. The TileScale
proof concerns output values and completion, with no claim of race freedom,
general shape coverage, hardware arithmetic or GPU execution.
