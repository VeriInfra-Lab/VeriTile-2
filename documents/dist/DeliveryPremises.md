# Delivery premises and the judgment

`step.deliver` ([`Exec.lean`](../../VeriTile/Dist/Exec.lean)) delivers a pending
transfer only when six premises hold. When one of them fails, that delivery cannot
happen at that point. This page says, for each premise, what catches the failure in
the judgment of [`Judgment.lean`](../../VeriTile/Dist/Judgment.lean) (`Fault`, `Safe`,
`DRF`, `ImplementsAll`, `Completes`, `CanCompleteFromEveryPrefix`), and whether the
failure can be permanent. It records decision list ce (owner, 2026-12-05). A
refutation of the judgment takes this table as known: what it lists is not a new
finding.

Recall that `ImplementsAll` says nothing about runs that never complete (a deadlock
leaves its postcondition vacuous), and `Completes` is existential. A failure that
only blocks delivery is therefore invisible to `Safe` and `ImplementsAll` unless it
is a `Fault`; `CanCompleteFromEveryPrefix` is the judgment that rules out a stuck
bound transfer.

## Premise table

| Premise | What it requires | When it fails | Caught by | Evidence |
| --- | --- | --- | --- | --- |
| `counter` | An `add` completion reads its counter: `count?` is `some` (for a memory word: the cell reads as a natural number). | The signal word does not hold a natural number. Other counters always read. | `Fault`: `PendingFault` case 3, on every configuration where the transfer is pending and the word does not read, as the same `add` by the agent is a `Fault`. | `tests/lean/dist/FaultPendingLifetime.lean`, `signalAdd` |
| `ordered` | No other pending transfer is `FencedBefore` it (both blocking puts, a covering `fence` between their initiations, the same destination rank). | Temporary while the earlier put is bound and deliverable: the engine delivers it first. **Permanent** when the earlier put is unbound, since an unbound transfer is never delivered. | Permanent case (`ordered` on an unbound earlier put): `CanCompleteFromEveryPrefix`, and `Completes` when every schedule reaches it. Not `Fault`, not `ImplementsAll`. An earlier bound put that is itself stuck reduces to its own row. | `Run.ordered_after_unbound`, `CanCompleteFromEveryPrefix.no_ordered_after_unbound` |
| `disjointSignal` | A word signal does not lie in the transfer's own destination. | Static: fixed by the transfer, so permanent. | `Fault`: `PendingFault` case 4. | `FaultPendingLifetime.lean`, `signalInDst` |
| `access` | The owner may make every access of `Event.complete` (destination, NBI source, signal word). | Static: the owner and `symm` are fixed, so permanent. | `Fault`: `PendingFault` case 1 (decision list cc). | `tests/lean/dist/FaultPendingAccess.lean` |
| `free` | No access of the completion touches a cell in the destination of another pending transfer. | Temporary while the other transfer is bound and can be delivered first. **Permanent** when the waits-for relation among pending transfers (`free` and `ordered` edges, defined after the table) from this transfer reaches an unbound transfer or a cycle. The shapes proved by name are the other transfer being unbound, and two transfers each touching the other's destination; longer cycles through `free` (three or more puts, each signal word in the next put's destination) and mixed cycles (a `FencedBefore` pair whose earlier put waits on `free` for the later one) are permanent in the same way (I). | Other transfer unbound (`free` on an unbound transfer): `CanCompleteFromEveryPrefix`, and `Completes` when unavoidable; the cell is a W5 destination, in flight forever. Every permanent case, including longer and mixed cycles: `CanCompleteFromEveryPrefix` through `not_stuck` (`Completes` when unavoidable). Two transfers blocking each other: in addition DRF on another schedule (I): the scheduler can deliver the first transfer right after its initiation, before the second exists, and the two unordered deliveries to the same cell then race. Not `Fault`. | `Run.free_blocked_by_unbound`, `Run.free_mutual`, `CanCompleteFromEveryPrefix.no_free_blocked_by_unbound`, `CanCompleteFromEveryPrefix.no_free_mutual` |
| `bound` | The transfer has a completion. | An unbound transfer (completion `none`), permanently. | The W5 design: `Complete` admits it pending (and case 2 of `PendingFault` still applies to it after its owner returns, since the hardware performs the copy even though the model never delivers it); its destinations stay in flight (`InFlight`), so a later agent access to them has no step and is a `Fault`. | `Run.unbound_stays` |

(I) marks an inference that is not proved in Lean. The DRF entry for `free` needs a
schedule on which the first transfer is delivered before the second is initiated; when
the program orders them (for example by `quiet` between the initiations), they are
never pending together and the permanent case cannot arise.

The general form behind the `CanCompleteFromEveryPrefix` entries is
`CanCompleteFromEveryPrefix.not_stuck`: a reachable bound transfer that stays pending on
every continuation contradicts `CanCompleteFromEveryPrefix`, since a `Complete`
configuration has no bound pending transfer.

The waits-for relation: a pending transfer `t` waits for a pending transfer `u` when
`u` blocks `t`'s `free` premise (an access of `t`'s completion touches `u`'s destination)
or `u` blocks `t`'s `ordered` premise (`u` is `FencedBefore` `t`). A bound transfer whose
waits-for path reaches an unbound transfer, or a cycle, never becomes deliverable, so it
stays pending on every continuation and `not_stuck` rules it out. This covers every
permanent `free` and `ordered` failure, including cycles of three or more transfers and
cycles that mix the two edges; the named theorems in the last column prove the unbound
and two-transfer shapes, and the longer and mixed cycles rest on `not_stuck` alone.

## Liveness is not a premise

`step.deliver` has no liveness premise. A pending transfer whose completion touches a
space that is no longer live (`Space.live` of `Config.Running`) is a `Fault`
(`PendingFault` case 2), on every configuration where it is pending, whatever the
schedule. Before decision list ce, a CTA could get into its own shared memory, return
without `quiet`, and have the delivery write the dead shared memory with `Safe`,
`ImplementsAll`, `Completes` and `CanCompleteFromEveryPrefix` all holding
(`FaultPendingLifetime.lean`, `deadShared`, now not `Safe`).

Until M6 (#1091) enters `step`, the PE barrier does not wait for the caller's transfers.
So a program that relies on `barrier_all_block` (or another PE barrier) to complete an
NBI transfer and then returns is reported as a `Fault` (`PendingFault` case 2) whenever
the transfer touches a space that stops being live when the caller returns: any such
space, not only shared memory. These are the spaces of the caller's CTA (`.shared c`,
`.fragment c`, `.barrier c`, `.tmem c`), dead once no thread of the CTA runs, and the
local memory `.local c t` of one of its threads, dead once that thread no longer runs.
The report is a false positive only when the same agent issues the transfer and calls the
barrier: M6 completes only the transfers issued by the agent that calls the barrier (D7),
so a transfer issued by another block or warp has no documented completion guarantee
(D7), and its `Fault` stands. The judgment is conservative here: it rejects a correct
program, and the rejection goes away with M6. `BarrierDrainFalsePositive.lean` proves the
current rejection and must fail once M6 lands.

An agent with a cursor reaches only live spaces (`Config.live_of_accessible`): whatever
an actor inside it may access is live, so the accesses that `step.segment` and
`step.fire` check need no liveness premise (#799).

`Config.Running` reads the running threads off the cursors. Thread `t` of CTA `c` runs
while an agent that contains it has a cursor: its rank, its CTA, a group of its CTA, or
the thread itself.

- A rank program can issue events as any CTA of its rank, so it keeps every CTA of its
  rank running. A transfer that a running `.rank r` program issued as `.cta c` into
  `.shared c` is therefore not a `Fault` while the rank program runs, even if `.cta c`
  never has a cursor (`FaultPendingLifetime.lean`, `rankIssued`). The pre-review's trial
  definition counted only agents inside the CTA and reported this shape as a `Fault`.
- The model does not record which thread ids a CTA or group program covers, or when one
  of them returns. So `.local c t` stays live after thread `t` has returned while its CTA,
  a group of its CTA or its rank still runs. Liveness is over-approximated: a dead access
  may be missed, but a live space is never reported dead.

## Free parameters

None of `Fault`, `Safe`, `DRF`, `ImplementsAll`, `Completes` and
`CanCompleteFromEveryPrefix` reads `DistState.numRanks`. A launch may touch ranks at or
above `numRanks`, even on a state with zero ranks; `LaunchValid` (`State.lean`), which
bounds ranks, is not part of `SoundLaunch`. The TritonDist frontend checks
`pe < ctx.peCount` itself.
