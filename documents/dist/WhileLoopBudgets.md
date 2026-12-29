# What bounds a TileScale while loop today?

Unsigned follow-up to [the design note](WhileLoopProgressFeasibility.md) for #2879.
Source locations below use VeriTile-2 `575eaf53e` and its DeepEP pin `9ba8a605`.

**Yes for control flow.** A shared walker can interpret the loops without a handwritten
counter rewrite per kernel or a change to a signed definition. It already exists for
site-bearing loops. A bound on that walker alone cannot establish termination, warp
agreement, or completion of any of these generated launches.

## Which bound applies?

| Pinned locations in `bench/tilelang/deepep_v1/intranode/` | Remaining obligation |
|---|---|
| `dispatch.py` 332/343 and 601/612, `combine.py` 171 | Show progress on every token path, including a skipped token. Budget for nesting and consecutive iterations without a communication site. |
| `dispatch.py` 451 and 693 | Show that each receiver round consumes tokens under its actual inputs. The nested polls consume another level of local fuel. |
| `dispatch.py` 452/694 and `combine.py` 242/285 | Keep the effects of each poll. A26 restricts runs to ones where the required store is observed within the first N rounds. It supplies no extra ordering or platform progress guarantee. At 285 the vote also needs the participating lanes' values. |

These are eight dispatch loops plus three combine loops. K27 contributes no while loop.
See [A26](PrimitiveSources.md#a26-deepep_v1_poll_loop_bounded) for the four polls.
A3 is unchanged.

## Implementation and probe

In `VeriTile/TileLang/Scale/CursorWhile.lean`, `walkSWith` (262–264) selects
`walkWhile` (292–305) for a body with a stop or control transfer. At zero fuel a
false guard still exits, while a true guard refuses. A communication cut retains
the remainder and loop in the cursor. The next segment gets the walk budget again.
`elimBreakL` (226) handles breaks across cuts. The F7d checks in
`Scale/Scoped.lean` 206–216 and 295–300 still enforce iteration scope and
allow zero trips. Purely local loops still use `Exec.stmtFx` and its counter
rule (`Exec/Footprint.lean` 1114, 1189). A local non-counter loop would need
a separate decreasing variant or a refusal. No row of `FrozenDefinitions.tsv`
needs to change.

The generated path is `UnifiedLaunch.lean`'s `walkWith`,
`programWith`, `generatedStartAt` and `rewrittenLaunchAt` (490, 500, 615, 708).
`WarpShuffle.lean` 915–918 reads a supplied vote. The shared exchange candidate
[#3024](https://github.com/VeriInfra-Lab/VeriTile-2/blob/c1b4c6ba0/VeriTile/TileLang/Scale/WarpShuffleShared.lean#L352-L361)
instead inserts a write, warp barrier and vote-dependent exit. Its ordering and
convergence are separate proof obligations.

The new [probe](../../tests/lean/TileScaleCursorWhile.lean) invokes `.segment` and `.next`
on the result of `CursorWhile.program`. One unit of local fuel suffices to
return two barrier pairs with thresholds 32 and 64. Starting at the second token
leaves only threshold 32. A true guard at zero fuel gives a failed segment,
even though `.next` alone defaults to finish. The probe supplies responses
directly. The trace demonstrates resumption. A scheduled run and an A26
witness remain outside the probe.

## Cost

The original 27–43 agent-hours estimated a new walker and its checks. Do not
charge that again. I estimate 4–8 agent-hours to connect kernel-specific local
budgets and refusal controls to the three entry points, then 12–24 for
source-level progress and A26 links, assuming the exchange and K28 allocation
prerequisites land. This estimate excludes exchange-cell soundness, end-to-end
simulation and sign-off. No frozen row needs editing for this probe.
