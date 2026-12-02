# Four full-cell candidates for V1.1

The user selected these four unsigned statements for the [list aq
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
writers the complete output of a successful such launch is identical.
The existing signed `dist_single_io` and `dist_single_rules` still accept
the caller’s writer and retain the real-only observation. The projection
`dist_blind_of_cell` compares the two complete raw windows using the fixed
writer, projects each cell through `realView`, and obtains the same real
window with the caller’s writer. `signed_dist_rules_of_cell` then provides
the rules corollary. Equality of the projected windows alone need not
imply equality of the original cells.

## Witness and refutation

The [public tests](../tests/lean/equiv/CellJudgment.lean) include
`instance_distinct` and `window_is_7`. On an inhabited, fitting allocation,
one kernel stores 7, the other stores 0 then 7, and both final memories
contain a raw real 7 in the output cell. `oneCellIntro` proves their
whole-cell equivalence through the introduction API. `good_rule_clients`
uses both candidate rules roots. `signed_io_client` and `signed_rules_client`
exercise both projections for arbitrary writers.

The [independent review](https://github.com/VeriInfra-Lab/VeriTile-2/pull/866#issuecomment-7313899887)
tried to recover an equality between different raw cells, admit a
fragment containing every kernel, and distinguish two writers on the
same successful launch. The committed controls reject different natural
outputs (0 and 1). In particular, `signed_not_converse` proves that these two outputs pass the old signed distributed observation for every writer but fail the new writer-free observation. The suite also rejects different fp32 outputs under `.triv`, equal numerical
zeros with different tags, and a no-op versus a read/write that changes a
tag. A wrong natural-number rule is unsound conditional on its atom
being accepted. A rounding model that actually collapses two values
can produce equal stored cells. This is equality in that model.
The [nanoGPT ledger](TargetLedger.md#4-nanogpt) states the scope of
zero-valued real-only observations for its own rows.

Reproduce with `lake build tests.lean.equiv.CellJudgment` and
`python3 scripts/check_test_sorry.py --compiled tests.lean.equiv.CellJudgment`.
