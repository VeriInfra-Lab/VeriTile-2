/-
VeriTile.Staging.Dist.SpecLibSpec

S7.1 records the signatures for the collective specification library.
`moeCombine_of_moeDispatch`, signed on 2026-11-12 with its dependencies,
now lives in `VeriTile.Dist.Spec.MoE`. The unsigned S7.5 attention merge
declarations now live in `VeriTile/Dist/Spec/AttentionMerge.lean`
(`VeriTile.Dist.Spec.AttentionMerge`) and remain unsigned pending
ledger-kernel use (owner list ay / bw).

The all-to-all (S7.4) declarations signed on 2026-11-24 (#66, #69)
now live in `VeriTile/Dist/Spec/AllToAll.lean`. The seven signed statements
are `allToAll_apply`, `allToAll_involutive`,
`AllToAllLayout.receives_iff`, `allToAllV_recv_eq_of_receives`,
`allToAllV_exists_of_wellFormed`, `AllToAllLayout.fixedSize_wellFormed` and
`allToAllV_fixedSize_iff`, which freeze `allToAll`, `AllToAllLayout`,
`AllToAllLayout.Receives`, `AllToAllLayout.WellFormed`, `AllToAllV` and
`AllToAllLayout.fixedSize`. The additional step-2 lemmas live in the same
module and remain unsigned.

The 2026-11-11 statements `allGather_apply` and `allReduce_eq_of_leaves_perm`
now live in `VeriTile/Dist/Spec/AllGather.lean` and
`VeriTile/Dist/Spec/AllReduce.lean`, respectively.

The declarations signed on 2026-11-23 (#66) moved to `VeriTile/Dist/Spec/` in #500.
- `RankTensor.lean` contains `ReduceOrder.CoversOn`, `ReduceOrder.Covers`,
  `ReduceOrder.eval_eq_sum_of_coversOn` and `ReduceOrder.eval_eq_sum_of_covers`.
  `ReduceOrder.ofList` and the coverage helpers also live there and remain unsigned.
- `AllReduce.lean` contains `allReduce_eq_sum_of_covers`.
- `ReduceScatter.lean` contains `reduceScatter_eq_sum_of_covers`,
  `gemmReduceScatter_eq_sum_of_covers`, `reduceScatter_twoRanks`, `gemm_apply`,
  `allGatherGemm_eq`, `allGatherGemm_apply` and `gemmReduceScatter_apply`, with
  their frozen definitions `reduceScatter`, `gemm`, `allGatherGemm` and
  `gemmReduceScatter`.

The library states what a collective computes, as a mathematical function or
relation over one tensor per rank. It is independent of any front end and of
any schedule. Tickets S7.2–S7.5 move each declaration to `VeriTile/Dist/Spec/`
under the same name and type, prove the theorems and delete the stubs here.

Ranks. A rank is an element of `Fin numRanks` for a parameter `numRanks : Nat`.
The location model (`VeriTile/Staging/Dist/LocationSpec.lean`, ticket S1.1)
keeps `Rank := Nat`. The bridge between the two is `Fin.val`. This file does
not import the location model.

Arithmetic. Collective values are real numbers. No floating-point type and
no rounding appears. `ReduceOrder.eval` is generic in the carrier and
requires only zero and addition.

Reduction order. A sum over ranks is the value of a `ReduceOrder`: a tree that
fixes which operands are added and in what nesting. The specifications use no
associativity or commutativity; `allReduce_eq_of_leaves_perm` is the only
statement that relates two orders, and it is a statement over `ℝ`. The
signed `ReduceOrder.CoversOn` contract requires exactly one leaf per
operand in a specified finite set. `ReduceOrder.Covers` specializes it to
the whole index type. The collective sum lemmas use these contracts over `ℝ`.

MoE source. The MoE declarations follow the deduplicated layout
(`do_expand=False`) of the DeepEP port in TileScale, branch
`deepep-v2-intranode` at commit `c0f80cc5a5e386ae77075af9574701d3e0a99b00`,
directory `examples/distributed/deepep_v2/`.

Layout. An axis that holds one chunk of `n` rows per rank has `numRanks * n`
rows, and row `q * n + i` is row `i` of the chunk of rank `q`
(`finProdFinEquiv (q, i)`).

Decisions that the tickets left open:
 1. `RankTensor numRanks ι` is `Fin numRanks → ι → ℝ` for any index type `ι`;
    `TileIndex shape` of the Triton core is one instance.
 2. Issue #17: the reduction order is the tree with `zero`, `input` and `add`;
    a left fold over a list of operands is `ReduceOrder.ofList`.
    `ReduceOrder.eval` is generic in the carrier of the sum.
 3. The order of a reduction may differ per destination rank and per element.
 4. Every reduction is a sum.
 5. `ReduceOrder` belongs to S7.2, the first ticket that needs it in a main
    target, not to S7.3.
 6. Chunks have the same number of rows on every rank.
 7. `allGatherGemm` and `gemmReduceScatter` take the upstream `gemmSum` as the
    matrix product, whose inner sum has no order, as S7.2 asks; the sum over
    ranks in `gemmReduceScatter` keeps its order.
 8. In `allGatherGemm` the left operand is gathered and the right operand is
    local to each rank; in `gemmReduceScatter` both operands are local.
 9. Variable-length all-to-all, MoE dispatch and MoE store-back are relations
    between buffers, because they do not fix every row. Their buffers are
    indexed by a row in `Nat`; capacity is left to the kernel contract.
10. `AllToAllLayout.WellFormed` asks only that no receive row gets rows from
    two sources.
11. An MoE routing table gives each token a set of destination ranks, which
    may be empty, and one weight per destination. A token is sent once to each
    destination, also when it selects several experts there.
12. The row that a token gets at a destination is not in the routing table,
    because it depends on the schedule. A row assignment `MoERows` says which
    token each receive row holds; `MoERouting.Assigns` says which assignments
    a table allows; `MoEDispatch` takes the assignment as an argument.
    Which rows of a buffer are used, and their grouping by source rank, are
    not specified.
13. MoE combine is two steps: the relation `MoEStoreBack` and the sum
    `moeCombine`. Neither applies a weight; the weight is applied by the
    expert step, between dispatch and combine. The expanded layout, the bias
    of the combine and the gate weights that a dispatch delivers next to a
    row are not specified.
14. Ranks are `Fin numRanks` here and `Nat` in the location model.
15. An attention partial result is the softmax denominator and the normalized
    output of one query row, with the denominator not in logarithmic form.
16. Negative examples are concrete instances; S7.2–S7.5 choose them.
-/
import VeriTile.Dist.Spec.MoE
import VeriTile.Dist.Spec.AttentionMerge
