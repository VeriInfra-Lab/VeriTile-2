# Tutorial 01 scope report

The producer on rank 0 and the consumer on rank 1 reuse one queue slot on rank 1. Both access its signal word. A scope check for the **payload cell** must cover the two ranks on both the full and the empty handoff. The two original `dl.wait` calls fail that check. The Appendix A `sys` waits pass for both `eq` and `ge` under the registered notify and system-atomic assumptions. [Original at `7908e4e`](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/01-distributed-notify-wait.py#L85-L146) · [Appendix A source on main](https://github.com/VeriInfra-Lab/VeriTile-2/blob/b3acc75897e945fdc3a6fb5cd5eb012ab0022af0/bench/dist/tutorials/T01/01-distributed-notify-wait-fixed.py#L111-L176) · [Primitive assumptions](PrimitiveSources.md)

| Missing edge for the queue cell | Concrete interleaving in the original | Scope change in Appendix A |
| --- | --- | --- |
| Full slot, producer → consumer | Starting from signal 0, the producer passes its initial wait, stores the first tile (lines 102–104), performs its CTA barrier and communication fence, then publishes 1 (109–116). The consumer reads 1 at its `gpu` wait (126–133, scope on 130) and loads the tile (135). The system release and the device acquire cannot pair across ranks. The published `Tutorial01.prefixRuns` and `queue_unordered` also witness this ordering in the scheduler. | The consumer wait uses `sys` at line 158. The release of 1 and the acquire of 1 now cover both agents. |
| Empty slot, consumer → next producer | Continuing the same interleaving, the consumer completes its local barrier and fence and publishes 2 (139–146). The producer passes its next `gpu` wait (88–96, scope on 92) and overwrites the slot (102–104). The consumer's release of 2 and the producer's acquire of 2 lack the cross-rank edge needed for reuse. | The producer wait uses `sys` at line 115. Its initial wait on 0 reads initialization. Its **second** wait reads the consumer's publication of 2. |

## Reproducing the check

From the repository root, build `tests.lean.dist.Tutorial01` and `VeriTile.Dist.ScopeCheck`, then run `lake env lean tests/lean/dist/ScopeCheckTutorial01.lean`. The client interleaves the existing producer and consumer event lists in program order for two rounds, with the same ranks, CTA IDs and single slot as the scheduler model. It replays every wait against `Counter.value` of the preceding trace, including the CTA phases. For each word wait it takes the most recent writer of that word. This produces three handoffs at values 1, 2 and 3. The final publication of 4 has no subsequent reader. Removing the empty publication makes replay reject the schedule. Repairing only one wait leaves the other direction failing. [Scope client](../../tests/lean/dist/ScopeCheckTutorial01.lean) · [Scheduler client](../../tests/lean/dist/Tutorial01.lean)

Appendix A also inserts `__fence("acq_rel", "sys")` before each notify (lines 135 and 168) and makes the producer's destination address depend on the token (124–130). W2 gives the helper a plain fence event. The token alters an address dependency within a segment. Neither change supplies a release/acquire pair to the scope checker. Its positive result covers the three observed word handoffs for this cell label. Whole-program race freedom, hardware visibility and liveness need separate evidence. [Source and defect inventory on main](https://github.com/VeriInfra-Lab/VeriTile-2/blob/b3acc75897e945fdc3a6fb5cd5eb012ab0022af0/bench/dist/tutorials/T01/REPORT.md) · [Scope checker](../../VeriTile/Dist/ScopeCheck.lean)

## Scope of sign-off

The four proposed statement rows in `VeriTile.Tests.ScopeCheckTutorial01` are
`original_handoffs`, `appendix_handoffs`, `original_scope_inconsistent` and
`appendix_scope_consistent`. The first two quantify over `eq` and `ge`; the last
two fix `eq`. The report and scope-client definitions are read together with
[the event definitions in Tutorial01.lean, lines 66–92](../../tests/lean/dist/Tutorial01.lean#L66-L92):
the actors, signal and queue addresses, memory modes, and the order of the six-event
producer and consumer lists in each round determine the results. The coordinator computes the four new
rows and their definition closure before the owner's single sign-off. The
[owner's decision](https://github.com/VeriInfra-Lab/VeriTile-2/issues/59#issuecomment-7353415315)
places these rows before the #669 re-sign.

For either comparison, `all_cross_agent_word_pairs` tests all eight cross-agent
combinations of a word notify and a word wait. Each pair fails individually in
the original trace and passes individually in the hand-modelled Appendix A
variant. These eight comparisons include events in different rounds and events
in reverse chronological order. The concrete replay above separately checks
the **three** handoffs that occur after an enabled wait observes a publication.
Removing publication 1, 2 or 3 individually blocks replay in each variant for
both comparisons.

The queue payload cell is a **scope label**. The inquiry tests whether the word
modes cover the two actors at that label. Removing all four payload access
events preserves all three observed handoffs and every scope result. The
result establishes neither a payload write nor its ordering or value.
Appendix A is modelled by hand. The pinned fixed JIT listing and its typed
body have source checks, but there is no checked link from that fixed kernel
to this scope client's transformed trace. Establishing the link is an acceptance
item of [#149](https://github.com/VeriInfra-Lab/VeriTile-2/issues/149).
