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

## Symbolic cross-frontend equivalence (Part of #2601, unsigned)

[ParametricEquiv.lean](ParametricEquiv.lean) generalizes `Equiv.lean` from the fixed
two-rank fixture to a **symbolic** equivalence between signed Triton-distributed D6
`Consumer.consumerLaunch` and symbolic TileScale D6 `Parametric.parametricLaunch` for
arbitrary `W`, `rows`, `K`, `N`, `E`, `topk`, `bk`, `expertOf`, rank `r : Fin W`,
`CellWrites`, and shared initial state satisfying `SharedPre`:

- `parametric_rank_cell_equiv` proves cell-for-cell `MemCell` equality on every
  `⟨.global r.val, "Y", t.val * N + n.val⟩` across all complete schedules of both
  launches, equating both to `MemCell.of .fp16 (some (MoeAGGroupGemm.expected ...))`.
- `parametric_rank_distEquiv`, `parametric_rank_crossFrontendEquiv`, and
  `parametric_rank_equiv_bundle` prove signed V0.1 `DistEquiv` and V2.2
  `DistCrossFrontendEquiv` on `rankOutputAddrs p r`, together with `Safe`,
  `CanCompleteFromEveryPrefix`, and `Completes` on both sides.
- `parametric_droppedWait_not_equiv` refutes both `DistEquiv` and
  `DistCrossFrontendEquiv` when peer waits are dropped.
- Concrete non-vacuity witnesses instantiate `parametric_rank_equiv_bundle` at both
  `W = 2` (`equiv_witness_2rank`, recovering `#288`/`#289`) and `W = 3, N = 2, E = 3`
  (`equiv_witness_3rank`).
- **Fixed in this model / scope disclosure:** no TileScale source program exists for `W > 2`
  (the quoted `allgather_group_gemm.py` hard-codes two ranks; at `W = 2`,
  `Parametric.parametric_fixture2_matches_kernels_launch` bridges `parametricLaunch` to
  `Kernels.launch true false`); no proved link to pinned TileScale source or `#1606`;
  adequacy by construction on the two S4 launches; D6 consumer launches one rank at a time
  from pre-gathered `"a"` (`Gathered` + registered §7 A20 `d6_fixed_allgather_gathered`, the
  sole trust assumption reported by `#print_trust_assumptions`); **carrier change (`int32` →
  exact real in `.fp16` cells):** the TileScale source uses `int32` tensors (`Kernels.lean`
  uses `.nat` cells), whereas `Parametric.lean` stores `MemCell.of .fp16 (some x)` with exact
  `ℝ` sums so that cross-frontend equivalence with `MoeAGGroupGemm.expected` type-checks
  (`int32` overflow and wrap are not modelled on the TileScale side, and hardware FP16
  rounding on the Triton-distributed side waits for upstream); equivalence compares final
  `"Y"` outputs per rank, not synchronization traces.
