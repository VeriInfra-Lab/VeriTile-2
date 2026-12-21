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
bound transfer. **Claim boundary (DL-41, [#275](https://github.com/VeriInfra-Lab/VeriTile-2/issues/275), [#276](https://github.com/VeriInfra-Lab/VeriTile-2/issues/276)):** On rows whose theorems establish only `ImplementsAll` and `Completes` without `CanCompleteFromEveryPrefix` (K10, K11 and the K12–K14 staged and stream judgments; the T06 full-host launch of K12–K14 does prove `CanCompleteFromEveryPrefix` in `FullHost.full_deadlock_free`), correctness is proved only for runs that complete and at least one completing run is shown to exist, leaving non-completing schedules and deadlock freedom outside the claim. For repaired K2, [the prefix theorem](../../bench/dist/tutorials/T02/Proofs/Completion.lean) and [its dispatch corollary](../../bench/dist/tutorials/T02/Dispatch.lean) give a completing continuation from each reachable prefix of the device phase. They make no claim about GPU scheduling.

**Claim boundary (DL-43, [#270](https://github.com/VeriInfra-Lab/VeriTile-2/issues/270)).** Every claim of correctness "over all schedules" quantifies only over complete interleavings of the signed event model at CTA granularity (or the coarser agent granularity stated in the row, owner list 39 decision 4), and does not cover interleavings finer than the granularity stated in that row, compiler instruction reordering, or microarchitectural execution outside the event model.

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

M6 (#1091; owner's decision of 2026-12-06: option P2, recognition (i), merged into
`PendingFence`) holds a PE-barrier (rendezvous) arrival back while its caller has a bound
transfer pending (`PendingArrival`, a case of `PendingFence`). CTA phase counters and
`__syncthreads` are not PE barriers and are not held back. So a program that relies on
`barrier_all_block` to complete its own transfer before it returns delivers the transfer
first, and the false positive of decision list cp (a′)
is gone: `BarrierDrainFalsePositive.lean` now proves that its former `Fault` schedule is
no longer a run and that the drained schedule completes with nothing pending. Two cases
remain a `Fault` (`PendingFault` case 2) after M6, both as documented: a transfer issued
by another block or warp than the one that calls the barrier (D7 gives no completion
guarantee), and an unbound transfer (W5), which no barrier waits for since the engine
never delivers it.

**Limitation: a held-back arrival is a deadlock, not a `Fault`.** M6 only removes
transitions, so every `Fault` after M6 was one before (`M6Carryover.fault_toOld`), but
not the converse. When the caller's own bound transfer can never be delivered (its `free`
or `ordered` premise waits on an unbound transfer, or on a cycle, as in the table above),
the caller's arrival is held back forever. Before M6 the caller passed the barrier and
returned, and the pending transfer became a `Fault` (`PendingFault` case 2) once its space
died; after M6 the run stops silently at the arrival, which is a `BlockedMember`. `Safe`
and `ImplementsAll` do not see a deadlock (`ImplementsAll` is vacuous on runs that never
complete), so only `CanCompleteFromEveryPrefix` detects these programs.
`tests/lean/dist/M6SilentDeadlock.lean` proves one: an unbound put and a bound put to
the same cell, then `barrier_all_block`; `old_fault` is the `Fault` before M6,
`arrival_held` the stop after it (the arrival is blocked on every continuation),
`stuck_no_fault` that the configuration where the program stops is not a `Fault`, and
`not_live` the failure of `CanCompleteFromEveryPrefix`. Conversely (I; an inference, not a Lean result): a transfer that a run before M6 delivers
after the arrival can be delivered before it, because `step.deliver` waits for no agent,
so M6 does not stall a run whose transfers are deliverable; the exceptions are a word
signal's `counter` read and an NBI source read at delivery, which the move can change.

**Claim boundary (DL-42, [#275](https://github.com/VeriInfra-Lab/VeriTile-2/issues/275), [#276](https://github.com/VeriInfra-Lab/VeriTile-2/issues/276)).** Even where `CanCompleteFromEveryPrefix` is proved, it establishes only that every reachable finite prefix admits a completing continuation in the event model with abstracted spin loops (A3), and proves no scheduler fairness, no termination of every schedule, and no execution-time bound.

For non-monotone waits, the [reset client](../../tests/lean/Dist/Deadlock.lean)
covers the three-stage RingQueue instance only. Its consumer reuses slot zero
for items 0, 3, 6 and 9. In every reachable state with no enabled agent or
delivery, `wrapTerminal` proves completion and reads back the four successful
acquire-wait thresholds `0, 1, 0, 1` from the history. `wrapTerminal_reached`
exhibits such a state with output 19 for item nine. This result assumes no
scheduler or hardware forward progress and makes no physical termination claim.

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
