# Four full-cell judgments for V1.1

The user signed these four statements on 2026-12-03 (see [Signature](#signature)).
The user selected them for the [list aq
round](https://github.com/VeriInfra-Lab/VeriTile-2/issues/237#issuecomment-7318904835).
They are declared in [CellJudgment.lean](../VeriTile/Staging/Equiv/CellJudgment.lean),
in namespace `VeriTile.Equiv`. The proposed observation compares the entire
stored cell at each output offset, including its type tag. Both executions
must succeed and preserve memory outside the output and their own private
scratch. The distributed launch starts one actor, executes one segment
and finishes. The coordinator retains the signing record.

| Candidate | Proposition |
| --- | --- |
| `grid_single_io_cell` | For every admissible input case, the two framed single-block grid runs have equal complete output windows exactly when `CellEquiv a b R` holds. |
| `dist_single_io_cell` | The same equivalence for complete observations of the canonical single-actor launches. |
| `grid_single_rules_cell` | Rule soundness on the stated fragment and a derivation for two members imply the grid whole-cell judgment. |
| `dist_single_rules_cell` | The same hypotheses imply the distributed whole-cell judgment. |

## Parameters and boundaries

| Parameter | Meaning and checked range |
| --- | --- |
| `a, b : KernelIO₁` | All four roots. Both actual flattened kernels run. The left IO interface selects the regions and windows; each side has its own scratch frame. The kernels may differ. |
| `R : RoundingModel` | All four roots use the supplied execution semantics. The raw-real store example holds for every model. The different fp32 constants are checked under `.triv`. |
| `F, rules` | The rules roots take a kernel fragment and a list of upstream compute-statement rules. The positive test uses a two-kernel fragment and a nonempty rule list. |
| `sound, ha, hb, derivation` | The rules roots require `RulesSoundC F rules R`, actual memberships and a derivation. The positive witness uses a structural derivation. Its proof supplies all four premises; accepting an experimental rule would separately require validated evidence. |
| Interface sizes and scratch | The definitions allow zero output cells, which makes the pointwise output check empty while both successful framed executions are still required. The positive case has one actual output cell, empty scratch and an unread input. |

The two distributed candidates have no free writer. Their one-segment
launch uses the canonical physical cell store. For any two alternative
writers the committed `writer_independent` theorem in the [public tests](../tests/lean/equiv/CellJudgment.lean) proves that the complete output of a successful such launch is identical.
The existing signed `dist_single_io` and `dist_single_rules` still accept
the caller’s writer and retain the real-only observation. The projection
`dist_blind_of_cell` compares the two complete raw windows using the fixed
writer, projects each cell through `realView`, and obtains the same real
window with the caller’s writer. `signed_dist_rules_of_cell` then provides
the rules corollary. Equality of the projected windows alone need not
imply equality of the original cells.

## Witness and refutation

The [public tests](../tests/lean/equiv/CellJudgment.lean) exercise the public
writer on two ranks. `canonical_writer_readback` replaces rank zero’s real 7
with a natural 1 and reads back rank one’s real 7 at the same offset. They also include
`instance_distinct` and `window_is_7`. On an inhabited, fitting allocation,
one kernel stores 7, the other stores 0 then 7, and both final memories
contain a raw real 7 in the output cell. `oneCellIntro` proves their
whole-cell equivalence through the introduction API. `good_rule_clients`
uses both candidate rules roots. `signed_io_client` and `signed_rules_client`
exercise both projections for arbitrary writers.

The [#866 independent review](https://github.com/VeriInfra-Lab/VeriTile-2/pull/866#issuecomment-7313899887)
examined raw-cell observation, the #837 counterexample pairs, rule soundness
and the positive instance. The committed controls reject different natural
outputs (0 and 1). In particular, `signed_not_converse` proves that these two outputs pass the old signed distributed observation for every writer but fail the new writer-free observation. The suite also rejects different fp32 outputs under `.triv`, equal numerical
zeros with different tags, and a no-op versus a read/write that changes a
tag. A wrong natural-number rule is unsound conditional on its atom
being accepted.
The [nanoGPT ledger](TargetLedger.md#4-nanogpt) states the scope of
zero-valued real-only observations for its own rows.

Reproduce with `lake build tests.lean.equiv.CellJudgment` and
`python3 scripts/check_test_sorry.py --compiled tests.lean.equiv.CellJudgment`.

## Candidate definition fingerprints

The four candidate statement roots introduce the following eleven definition
rows relative to the recorded definitions. `DistSingleC` now uses the fixed
writer. Both distributed roots reach the writer, its proof field and the four
main-library cell-store constants. The canonical writer has the public name
`VeriTile.Equiv.singleCellWrites`. The coordinator recomputes
these unsigned fingerprints at the signing revision.

| Definition | Candidate SHA-256 |
| --- | --- |
| `VeriTile.Dist.DistState.cell_putCell` | `af0d0b8654c2c1506a64a20a3903af0817645d6c95f4ea73fa1831dc65bc0b9f` |
| `VeriTile.Dist.DistState.cell_putCell_ne` | `019bbc1f3eb68d18dc9f52b20f12c8a43515f010f9196a35393fec94e797bfd5` |
| `VeriTile.Dist.DistState.putCell` | `a3a04c41b138e14cca6dfe9fcfdcd1f0b30f90ba2461398efa72a11909567f0c` |
| `VeriTile.Dist.DistState.putCell_commute` | `1c61e02b32b5a0ee85abbc080044d5c102bec7d90361ebe42168455430b8b975` |
| `VeriTile.Equiv.CellEquiv` | `f84e25680bcf14acd05bf6c9576e00184ee079867d78d17f36bdf91d02b6e71f` |
| `VeriTile.Equiv.DistSingleC` | `7b86f76891ca3383895d4c7273d06b2fdcce6d0585956e955dc4dbe192602c28` |
| `VeriTile.Equiv.GridSingleC` | `793b94d6e410203f53f8026d60a6c18f607968825a5320808d4eb0e208dd5ef9` |
| `VeriTile.Equiv.RulesSoundC` | `52a7b7fa2fefa0072596dd9c611900cdd04a04c495bd831fe09301c76e1cfde6` |
| `VeriTile.Equiv.cellWindow` | `0d2da151f4c2555d6c4d7e1ee79f3da6e6a887910dd695d9db0f155c417b7b4e` |
| `VeriTile.Equiv.singleCellWrites` | `0012419049531dec17cb617dec68ac2e67a18420acc49d0d536805c1aac7eeb1` |
| `VeriTile.Equiv.singleCellWrites._proof_1` | `cdc9405d64673128931b2b9f375bbd97e916705db17866a56e74d72aad138023` |

## Signature

The user signed the four statement rows and their eleven definition rows on
2026-12-03, in decision list bl. The `signed` column of
[FrozenStatements.tsv](dist/FrozenStatements.tsv) records the signed text:
"approved by the user, 2026-12-03, decision list bl; the two distributed rows
are equivalent to the two grid rows on the single launch". The coordinator
recomputed all fifteen rows at the signing revision; they match the
fingerprints above and these statement fingerprints.

| Statement | SHA-256 |
| --- | --- |
| `VeriTile.Equiv.grid_single_io_cell` | `380951b26ce1313f4caadeaffa3ce14399c032b634369ee7cdb787e4d2453d3e` |
| `VeriTile.Equiv.dist_single_io_cell` | `2573a4020adad94769d05479cb22dbc7e63eed080d7dd48707fb05b6b0fbca8c` |
| `VeriTile.Equiv.grid_single_rules_cell` | `b95f11be39debd64307f6ac9d6f287a3aed6352922d60d77f3f52f8241a72b4a` |
| `VeriTile.Equiv.dist_single_rules_cell` | `134e2748319ee351589c053f5ec80ec958d860c43f9ff9c6c54b54b1232e843e` |
