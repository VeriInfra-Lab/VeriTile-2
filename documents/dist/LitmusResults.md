# Litmus results (S8.2)

The [33 questions and their readings](LitmusTable.md#4-summary) come from
VeriInfra-Lab/VeriTile-2 at `ce488eaf168d9e27ba3f6dda07c05b2c0477ed46`,
`documents/dist/LitmusTable.md` lines 290–1149. The row IDs also identify
the [minimal source examples](../../tests/dist_litmus/README.md). Run
`lake build tests.lean.Dist.Litmus` to check the
[event cuts, outcomes and proofs](../../tests/lean/Dist/Litmus.lean).
These are manual transcriptions at the event boundary. There is no claim
of source lowering, GPU execution or progress of a spinning loop here.
**Claim boundary (DL-55, [#72](https://github.com/VeriInfra-Lab/VeriTile-2/issues/72), [#145](https://github.com/VeriInfra-Lab/VeriTile-2/issues/145), [#146](https://github.com/VeriInfra-Lab/VeriTile-2/issues/146), [#277](https://github.com/VeriInfra-Lab/VeriTile-2/issues/277), [#281](https://github.com/VeriInfra-Lab/VeriTile-2/issues/281)):** The 33 litmus rows validate only hand-transcribed event-level cuts against the model's documented readings; none of them has been checked through front-end lowering or executed on a GPU.

**31 rows agree with the selected readings.** Two discrepancies are recorded.
Decision F2 excludes LIT-c03 from the accepted race-free scope. The model
gives an undocumented guarantee to a third rank in LIT-c10. Neither discrepancy is
waived by the test.

## Results

Each row compares the entire outcome set for the question asked. A race
gives UB even if the step relation executes only a single raw value. Raw
values next to UB are diagnostics, never a restriction on UB. A number
alone means an ordered result or atomic accesses with no detected race.
Counts are complete leaves after reduction, per indicated case. There
were no stuck or truncated leaves. D2 uses `ownRank` unless specified.
“Gap” labels an undecided documentation question evaluated at the weakest
reading in the table. Assumption IDs use the table's register.

| LIT | Expected under the indicated reading | Model and raw observations | Leaves | Equal? |
| --- | --- | --- | ---: | --- |
| a01 | 42, D5 | 42 | 1 | Yes |
| a02 | UB, A1(a) | UB, 42 | 1 | Yes |
| a03 | 42, D5 and A8 (P-ATOM) | 42 | 1 | Yes |
| a04 | UB, D5 | UB, 42 | 1 | Yes |
| a05 | Old values 0 and 1 in either order, counter 2, one notify | Both permutations, final 2, signal 1 and exactly one notify | 8 | Yes |
| a06 | Peer value, A1(b), A3 and A8 | 43 on rank 0 and 42 on rank 1 | 120 | Yes |
| a07 | 42, A1(c) and A8 | 42 | 1 | Yes |
| a08 | Entire payload, A1(c), D8 and A8 | 42 + i for every i in 0–31 | 1,376 per element | Yes |
| a09 | UB | UB, 0 or 42 | 3 | Yes |
| a10 | UB, gap W6 | UB, 42 | 1 | Yes |
| b01 | 42, A2 and A8 | 42 | 1 | Yes |
| b02 | UB, D5 | UB, 42 | 1 | Yes |
| b03 | Tile, D7, D8, A2 and A8 | 42 + i for every i in 0–31 | 24 per element | Yes |
| b04 | UB without the token dependency | Early load races, 0 or 42. Original order as b01 | 3 early, 1 ordered | Yes |
| b05 | 2 | Wait returns 2, signal ends at 2 | 2 | Yes |
| b06 | UB | UB, 42 | 1 | Yes |
| b07 | UB, D5 | UB, 42 | 1 | Yes |
| b08 | UB, gap W2 | UB, 0 or 42 | 5 | Yes |
| b09 | UB, gap W6 | UB, 0 or 42 | 5 | Yes |
| b10 | All peers seen before done | Both waits precede the store of 1 | 60 | Yes |
| b11 | UB | UB, 42 | 12 | Yes |
| b12 | UB at pin and port, 7 with system repair under A8 | Plain and GPU loads race, raw 7. System load gives 7 | 1 each | Yes |
| b13 | Target 42, third rank UB under ownRank or 42 under global | Both read 42, only rank 2 races under ownRank, neither under global | 1,680 each | Yes |
| c01 | Payload | 42 | 1 | Yes |
| c02 | UB | UB, 42 | 4 | Yes |
| c03 | Payload | 42, but UB in the race check | 3 | **No, registered decision F2** |
| c04 | UB | UB, 42 | 3 | Yes |
| c05 | UB, D1 | UB, 42 | 4 | Yes |
| c06 | Payload | 42 | 1 | Yes |
| c07 | Remote value | 42 | 1 | Yes |
| c08 | Third rank UB under ownRank or 42 under global | Raw 42, race only under ownRank | 1 each | Yes |
| c09 | UB, gap W6 | UB, 42 | 1 | Yes |
| c10 | Relay 42 as c06, third rank UB under ownRank | Get copies 42 without a race under either reach | 392 each | **No, model bug ML1** |

### Why the discrepancies matter

* **c03**. The fence orders deliveries to the same destination. It does
  not give a happens-before edge from the first delivery to the load.
  The value agrees with the documentation. Under decision F2 the
  race excludes this case from the accepted scope of DRF. See the
  [reachable race proof](../../tests/lean/dist/LitC03.lean).
* **c10**. The quiet completes the issuer's transfer. The relay acquires
  on the destination rank, satisfying `ownRank`. The system-scope CUDA
  handshake carries that order to the third rank without a further
  shmem reach test. This is [ML1](ModelLimitations.md#ml1-a-system-scope-cuda-atomic-edge-carries-an-nvshmem-delivery-to-a-third-rank).
  The documentation gap on a mixed fabric calls for the weakest reading.
  The `global` run is a control excluded on that fabric. The relay's
  hypothetical local read is the c06 question, absent from c10's code.

## Coverage and limits

* The signed execution explorer's `leaves` follows all enabled choices
  modulo its invisible-step reduction. The bound is 48 moves. Each script
  has one identity segment before each group and at termination. The
  `reduction` theorem supplies the hypotheses of
  `explore_reduce_complete` for final states. The additional trace checks
  rely on these particular scripts. Empty segments neither access cells
  nor change the relative order of events. An early fence with no pending
  transfer here can commute only past unrelated work. The shmem fences
  between a put and a publication still branch while a transfer is pending.
  None of the fences supplies an HB edge of its own. The raw result includes
  the later ranks of unordered conflicts so the target and third-rank
  cases cannot be confused.
* Polls stand for their successful observation, including b06's plain
  read. Each successful CAS is one indivisible wait/set group. Failed
  polls and retries are elided. The a05 branch uses the actual old update
  value. The b04 early order saves the loaded value across the wait.
  The b08/b09 weak readings allow the copy to run independently from the
  rank agent's plain signal. The b12 word is encoded modulo 2³².
* The tile cases enumerate each of 32 independent cells with a distinct
  writer and publisher. The mirrored copy also separates waiter and
  reader. For one cell, project each local phase onto those two agents
  and reduce its threshold to two. The other lanes touch disjoint cells
  and cannot unblock the retained wait before both retained arrivals.
  Conversely their independent pre-barrier actions and arrivals can be
  inserted before the first successful wait, with remaining actions after.
  This is a per-cell argument, not an enumeration of the Cartesian product
  of lane histories. The same projection uses two peers for b10 and one
  representative per CTA for block collectives. We do not infer a
  general-size theorem from these finite checks.
* The c rows use one-cell transfers. The blocking get in c10 reads at
  initiation. In-flight destinations cannot be read, which explains why
  missing ordering can leave the raw result at 42. The c09 cut starts
  with a prepared source and uses a plain completion count and wait,
  exposing no remote synchronization from the TMA store wait. This tests
  the W6 publication boundary only.
* `races` is a test-side specialization of
  [DataRace](../../VeriTile/Dist/HB.lean) on these histories. It uses
  actual accesses, atomic compatibility and `scopeConsistent`, closing
  direct edges forward for each conflicting cell. The only rounds are
  one-shot with zero initial counts. Non-barrier counts have only adds,
  transfer payloads never alias signal words, and no PE barrier shares a
  cut with a transfer. The quiet path checks the issuer, destination and
  observer. Every prefix extends to a leaf here and a later event cannot
  order an earlier pair. There is no general checker correctness theorem.
* `b03_chain` and `a08_chain` prove the actual `HB` propositions on
  concrete store-to-load histories. The event projections occur in
  complete leaves. Both proofs use a roster-backed `RoundEdge`, program
  order and a system release/acquire link with reads-from. The second
  also uses a receiving round. Removing the producer roster in b03 or
  the receiving roster in a08 leaves the raw payload intact and exposes
  a race. These proofs do not assume a GPU-scope cross-rank edge.
