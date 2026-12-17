# T06 inter-node reduce-scatter

The pinned BF16 tutorial contains one distributed JIT function, K12. Its blocking put sends one node's reduced chunk to the peer with the same local rank. Both Python variants use the same complete kernel and the same launch signature. The host repair selects the current rank's local signal tensor before initialization. [Pinned tutorial](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/06-inter-node-reduce-scatter.py#L170-L261)

## K12 source emission at runtime shapes

For each of the four ranks in the two-node context, [`Shard.emitted_general`](Proofs/ShardEmission.lean) evaluates the first communication cut of the pinned K12 BF16 quotation with offset zero. For `S = M_per_rank * N`, the cut emits a blocking put of `2*S` bytes. It copies the other node's `S` words in the local `rs_per_node` allocation into the sender node's slice of the peer's `p2p` allocation, preserving each element's offset. Runtime shape products use mathematical signed integers in the source interpreter. The explicit signed 32-bit conversion binds the constant element width of two bytes. The result establishes the modeled cut under successful context construction. Device allocation limits and finite-width GPU arithmetic remain outside this theorem.

The [client](../../../../tests/lean/dist/Tutorial06Shard.lean) checks that PE1's physical source offset 41 reaches PE3's destination offset 20 for a 3×7 shard; offset 21 keeps its sentinel. With zero rows the quote still emits a put with empty source and destination lists. Its signed delivery records the event, clears the ticket and leaves every physical word unchanged.

## Synchronization and scope

T06 denotes the pinned tutorial above. CO denotes the [pinned barrier helper](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/common_ops.py#L154-L263). [PrimitiveSources §7](../../../../documents/dist/PrimitiveSources.md) registers two user-approved B3(b) source assumptions. `same_rank_stream_join_order` covers the source prefix and the **first** later action on the waiting stream at 346, 376, 390 and 424. It is a registered source assumption outside the frozen rows. `same_rank_current_stream_order` covers the subsequent same-stream steps, including 333–338 → 344, 349 → 359–363 or 366–374, and 398 → 405–406. Each dynamic join requires its own initially zero private word. Line 346 executes once per node iteration.

D2 (E-NV2, E-NV13, E-NV15) distinguishes an NVLink-only system, where visibility after the collective is global, from a mixed fabric, where the guarantee covers the destination PE's own objects. The verdicts assume the relevant PEs reach the same collective and their preceding work has been submitted on the indicated streams. These are source-level edge checks.

| Pinned site | Operation and scope | Verdict or unresolved condition |
| --- | --- | --- |
| T06:188–205, 451–456 | Four symmetric allocations precede selection at 202. The selected local signal is zeroed and an all-PE stream barrier follows at 205. Process CUDA synchronization at setup applies to the current device. | **Problem:** the original selector can raise before barrier 205 on nonlocal indices. **Inference:** other ranks can reach 205 and wait. After repair, D2 covers local initialization at its owner; visibility of an arbitrary peer's initialization to a remote reader still needs the NVLink-only premise or a separate handoff. Device synchronization alone supplies no inter-PE edge. |
| T06:223; CO:238–243 | `BarrierAllContext(True)` allocates and zero-fills this node team's int32 barrier flags, then enqueues an all-PE barrier on the current stream. These are the K11 CAS/K15 non-atomic workspace flags. | **Conditional:** the constructor establishes zero at each destination owner under D2. A claim that an arbitrary remote PE already observes zero needs the stronger topology guarantee or a separate synchronization argument. |
| T06:275–294, 466 | In the optional GEMM-overlap mode, the scatter stream waits for the value 1 at the destination-specific flag before submitting the copy. | **Problem for overlap:** the CUDA host helper has the weak W1 reading; producer publication and its order still need evidence. No issue on this path in main's configuration because line 466 disables it. |
| T06:333–346; CO:154–196, 250–262 | The scatter stream submits the barrier after the scatter. The context set at 223 chooses a native system-scope CAS rendezvous when available or the fallback system release/acquire flag protocol. The non-atomic block executes its once-block twice (CO:194,196). The reduction stream joins the scatter prefix at 346. | **Conditional:** native peer atomics need A8, and participation and CTA barriers must match the selected helper. For a global context (CO:254–255), D2 covers scattered data observed by its destination PE; arbitrary third-PE observation on mixed fabric remains open. This global variant belongs to the harness. |
| T06:349–376, 234–261 | The local reduction precedes the same-stream local copy (359–363) or K12 (366–374). K12's blocking collective put snapshots the source chunk for the remote node and targets the sender-node slice of the peer with the same local rank. Line 376 joins the reduction prefix back into the caller stream. | **No issue found for source reuse** after the blocking put returns (E-NV4). Return alone does not establish remote observation. The destination read is covered below. The join uses the registered first-successor rule; subsequent caller work needs ordinary same-stream order. |
| T06:390 | The P2P stream joins the caller prefix. No later payload action is submitted there in this invocation; K12 executes on the reduction stream. | **No issue found:** the first-successor set is empty, so this call contributes no incoming payload edge. |
| T06:397–406 | After the join at 376, all PEs enter the caller-stream NVSHMEM barrier at 398. The local reduction at 405–406 reads its own `p2p_buf`, including the slice put there by a peer. | **No D2 visibility gap for this reader:** on mixed fabric it is the destination PE reading its own symmetric object. On NVLink-only fabric the visibility guarantee is stronger. This reasoning needs the covering K12 puts and matching collective on all PEs; it gives no mixed-fabric guarantee for a third PE reading another destination. |
| T06:424–432, 131 | At 424 the reduction stream joins the caller's preceding work. The caller submits the previous-iteration all-PE barrier at 426 afterwards. The later 346 join covers the new scatter/barrier prefix. The local reset at 131 is called after the operation. | **Conditional:** D2 at 426 covers earlier writes at the destination; it does not provide arbitrary third-PE visibility. **Inference:** the local reset alone cannot publish a payload to another rank. No separate ordering edge from 426 to an earlier cut at 424 is used. |
| T06:444, 472, 474–491; 124–128 | The torch reference uses its own process-group reduce-scatter. The driver then enqueues all-PE stream barriers at 474 and 479 around the test. Local device synchronizations precede comparison and teardown, followed by freeing the symmetric allocations. | **No issue found for the local comparison:** 474 and 479 use D2 at each destination; 480 and 488 wait for local device work. **Inference:** neither the process-local synchronization nor the separate reference collective supplies the algorithm's inter-PE payload ordering. |

## Constructor failure and repair

`nvshmem_create_tensors` returns a list indexed by local rank. For two nodes with two local ranks, `signal_bufs[rank]` at 202 attempts indices 2 and 3 into two elements. Inference from lines 202–205: ranks with valid indices can reach the barrier while the other ranks fail. The repaired constructor selects `rank % local_world_size`; for ranks 0–3 the indices are 0, 1, 0, 1. The original and fixed kernel bodies are identical. The repair leaves the original intra-node barrier selection intact. The [four-rank GPU result](../../../../documents/GpuInterNodeRuns.md#the-requests-with-two-logical-nodes-of-two-ranks) used a harness-built context and a global NVSHMEM barrier; it does not validate that barrier choice on the original physical topology.

## Reproduction and proof scope

Run `python3 bench/dist/tutorials/T06/check_sources.py` and `lake build bench.dist.tutorials.T06.Kernels`. The checker pins the original file by digest, checks the exact one-expression repair, finds every distributed JIT and compares both complete bodies and their pointer/scalar ABI through the shared correspondence entry. The input and output pointers use the BF16 dtype selected by the tutorial main.

K11 comes from the imported barrier helper. K13 and K14 are imported ring-reduction kernels. Their implementations are outside the tutorial-local JIT set. The [existing delivery client](../../../../tests/lean/dist/Tutorial06Put.lean) assumes a constructed context. The [order client](../../../../tests/lean/dist/Tutorial06Order.lean) checks the cyclic real fold. General source-to-launch correspondence for those helpers, BF16 arithmetic, and the multi-stream complete-schedule theorem remain with [#721](https://github.com/VeriInfra-Lab/VeriTile-2/issues/721).

[StreamJoins.lean](StreamJoins.lean) keys each private word by rank, invocation
and host submission position. Distinct dynamic calls have distinct words even
at the same source line. Initializing the selected words preserves every source
cell under the stated separation premise. The registered source assumption
yields the release/acquire plan for that call. The two-node client checks two
different executions of line 346, the empty successor at line 390 and the
actual first successor at line 376. This is a component of #721. The composed
K11/K12/K13 schedule and the final reduce-scatter result on the one-word
geometry are `FullHost.full_judgment` and `FullHost.full_s7` (signed, #160).

## Physical completion and the reduction result

At rank 3, row 0 in a four-rank, two-node world, the complete
[K12 quotation](Kernels.lean) with one BF16 element per chunk issues a
blocking put from rank 1’s `rs_per_node[1]` to rank 3’s `p2p[0]`.
[TransferHandoff.lean](TransferHandoff.lean) checks this emission through
the public cursor, including the two-byte range. After that cut, the
client supplies a counted wait for one delivery and a two-cell reduction
tile by hand. The source operations at these points are the world barrier
on line 398 and K13/K14 on line 405. Seven scheduler steps in this
residual launch deliver the snapshot, fire the wait and read both partials.
HB orders the delivery before the read at the shared address. Given the
already-computed partials, the complete state contains the signed S7
value at rank 3's output row 0. With partials 3 and 7 the client reads
back 10. Removing the handwritten wait admits a four-step race in this
launch. Removing the synchronization from the same T06 transcription,
as required by #721 step 4(b), is `FullHostNegative` (signed negatives, #160).

[K11Offset.lean](K11Offset.lean) interprets the native K11 source under
the same premises as T05. A3 (`spin_wait_one_blocking_event`) abstracts the
spin loop to a single blocking wait. A8 (`p2p_native_atomic_supported`)
requires native system-scope peer atomics on the platform. Lean's residual
execution takes lowered groups as input, so its trust query does not list
these source premises. The matching groups are PE 2 lane 1's release and
PE 3 lane 0's acquire/reset on PE 3's physical `flag[0]`. Lane 127 projects
to the full CTA phase groups. Only the matching lanes execute in the
residual launch; the phase waits have no execution here. Both K11 variants
finish from the same initial zero. Keeping the group clears the flag to
zero; deleting the entire group leaves one because the deleted reset
would have written zero. The single-deletion control below retains that reset. `actual_round_orders` would derive a direct HB edge
given a `WordRound` on this history. Neither run constructs that premise
for `word 1 0`; no K11 HB edge is established on those runs. K15/K16's
non-atomic fallback is outside this client.

[CompletionIdentity.lean](CompletionIdentity.lean) gives the outstanding
source-to-launch obligation at line 398. In a three-node case one K12 CTA
submits two distinct transfers. Five scheduler steps deliver the second
to PE 5 while the first remains pending and the original PE 3 payload is
unchanged. A one-delivery wait would be enabled in that state. The
counterexample has no reader program and schedules no wait. Both host
barrier clients use `Agent.rank`. The SHMEM return predicate can hold for
a completed host-issued operation even with a pending operation issued by
a CTA on the same PE. The two ordinary team-rendezvous events represent
arrival and return. The existing B3(b) stream join orders the submitted
prefix but supplies no remote delivery coverage by itself.

The remaining whole-launch proof must associate **each covered K12
submission** in the earlier joined stream with its actual destination
delivery before the reader on line 405. That proof also needs the K11 and
K13/K14 source-to-launch links, matching collective participation, and
all-schedule soundness, race freedom, fault freedom, completion and S7.
BF16 refinement remains open. D2's destination-owner guarantee retains
its topology conditions. The public client and its prerequisites build
with `lake build tests.lean.dist.Tutorial06Handoff`.

## Counter-runs for the physical handoff

**K11 single deletion.** Both runs in `erase_acquire_keep_reset` start with
zero on PE 3's `flag[0]` and execute the same source-derived PE 2 send.
With the acquire present, the sender's wait for zero and receiver's wait
for one both fire and the receiver resets the word to zero. In the mutant,
only the head compare/wait-for-one emission of the receiving group is
removed. The receiver executes the original reset first, the sender's wait
for zero fires, and the sender sets the word to one. Both lanes terminate.
`kept_acquire_blocks_early_reset` rules out this receiving group at the same
initial zero. This tests deleting the waiting operation; the separate
question of weakening only its memory-order argument is outside step 4(a).
The projected word does not execute the 128-thread CTA phase or the full
T06 host. A3/A8 govern the source interpretation. [K11 control](K11Offset.lean)

**K12 issuer and counter.** The checked constructor sets one P2P CTA.
Each host rank `s` calls K12 once on the reduction stream in every
nonlocal iteration, with physical issuer `cta ⟨s,[0]⟩`. The final iteration
copies locally. With a valid initialized context, positive node count and
only these completions contributing to the issuer counter, its target
after all this invocation's puts is its previous value plus `nnodes - 1`.
After any `k` of the actual delivery events the increment is `k`,
independently of their offsets or order. On six PEs, PE 5's payload changes
from 23 to 19. A wait for count one would already be enabled while PE 3's
older transfer is still pending. That wait is not scheduled in this
five-step prefix. [Source check](check_sources.py) · [Lean proof](CounterRuns.lean)

**Line 398 and availability.** For every prefix reachable from a signed
launch's initial state and every exact transfer descriptor, the number of
initiations equals completed events plus still-outstanding tokens. Thus a
K12 token in the pending list blocks both a segment and an emitted load
from reading any of its destination cells. This holds even after unrelated
deliveries, intervening host barriers or earlier transfers with the same
descriptor. In the four-PE witness the uncovered reader is ready, PE 1
has actually issued K12, and PE 3's ready reader has no step. This is a reachable signed
`Fault`, so `Safe` fails for that uncovered residual launch
(`uncovered_fault`). If PE 3 runs first, before PE 1 issues, its physical
read instead succeeds and the zero destination plus local seven produces
seven (`read_before_issue`). A different fixture issues two K12 puts and
delivers only the second. Its issuer-count GE1 can fire as a one-member
group, while the same group extended by a PE3 load as its second member
is refused atomically (`satisfied_prefix_then_pending_load`).

Availability does not give a happens-before edge. If the actual delivery
occurs before a conflicting physical read and the intervening history
contains no event acquiring K12's issuer counter (and, with M6 #1091, no
PE-barrier arrival by the issuer), `race_after_unobserved_delivery`
proves a data race. The public client instantiates this condition on the
four-step residual execution. In the six-choice control
`rendezvous_without_coverage`, PE 1 delivers at history index 2, PE 3
raises the rendezvous counter to one at 4, then reads at 5 and writes ten.
This rendezvous uses a different counter, so the data race remains.
With an acquire of the issuer's delivered counter at 4 instead,
`coveredReduction` proves HB from 2 to 5. The repaired launch and its
four covered readers are proved separately in [FourJudgment](Proofs/FourJudgment.lean). [Counter-runs](CounterRuns.lean) · [Client](../../../../tests/lean/dist/Tutorial06Handoff.lean)

**Final read on both source branches.** The pinned host passes its P2P
result, node ID and node count to the final ring reduction. The complete
non-TMA K14 runs through the public quotation and interpreter with the
original ABI, block width 32,768 and 16 CTAs (only CTA zero has a tile).
K13's original runtime-shaped descriptor is rejected at RS:678. Binding
its dimensions and initial node lets the public descriptor frontend run
the same source loop. The source check verifies every statement against the
pinned K13 AST after those bindings. The default K13 block is 256 by 64.
With two nodes and three elements per chunk, both readers produce
`[9,11,13]`. Raising the first or second chunk independently by 10 or 20
changes the whole result to `[19,21,23]` or `[29,31,33]`; the next output
cell stays 19. These are exact-value binary64 checks of the programs'
addresses, control and output. The checked BF16 carrier declines both.
For both branches, `final_cursor` is conditional. With PE3 CTA0 and the
four-rank state, a successful interpreter execution of the lowered algorithm
is equivalent to a distributed step returning that memory and finishing.
The caller supplies the scalar bindings and success of `exec`. The separate
[composed launch](Proofs/FourJudgment.lean) covers the physical reads for the
accepted repaired one-word geometry. [Public kernels and controls](FinalRead.lean) · [Pinned RS excerpt](reduce_scatter_final.py)

## Scheduling the final PE3 CTA

After a completed four-rank K12 and host-barrier run, the next launch activates PE3's PID 0 and keeps the distributed memory, pending queue and complete occurrence history. Every transfer is drained at this boundary. The selected K13 or K14 segment executes its full quoted BF16 body on the two physical node words and writes PE3 output[0]. Its footprint records the two reads and the one active write. Every completing final schedule appends exactly that occurrence, preserves every other cell, and writes the word returned by the quoted reader.

The executable client carries the two distributed runs as its certificate. Its first history includes four GE4 returns and four delivery/acquire edges. For inputs 1, 2, 3 and 4, the final CTA writes 10. Starting it before delivery reads 7. Seeding the physical neighbouring word with 23 verifies that it survives the write independently of the interpreter fixture. The bound descriptor uses 256×64, and the flat kernel uses PID 0 with width 32,768 and a declared grid of 16. The following four-rank launch extends this witness to every destination. [S4 segment and handoff](Proofs/FinalSchedule.lean) · [Public client](../../../../tests/lean/dist/Tutorial06FinalSchedule.lean)

## Scheduling the final CTA on each destination

For every completed K12 and GE4 barrier run, each PE’s two input slots hold its local partial and the word supplied by its peer on the opposite node. The four final CTAs share that memory and retain the earlier history. Each CTA starts the bound K13 or complete K14 body at its own node (0, 0, 1, 1 for PE 0 through 3). Every permutation of these CTAs is a complete S4 run. Each appends its two physical reads and one write, and leaves all cells outside the four rank-local outputs unchanged. The preceding run has a witness with all four GE4 waits and delivery-to-acquire edges.

The public client seeds rank-local partials 1, 2, 3 and 4 and sends 10, 20, 30 and 40. Both paths write 31, 42, 13 and 24 on the four PEs. Raising PE0’s local word to 9 and PE1’s outbound word to 25 changes the four outputs to 39, 42, 13 and 29. A malformed outbound word rejects the whole certificate. This covers PID 0 for one word on each PE, using a host phase boundary after the completed barrier. Earlier rank-local overlap, inactive K14 PIDs, arbitrary dimensions, a general BF16 sum equation and the complete host schedule remain separate. [Four-rank schedule](Proofs/FinalFour.lean) · [Executable client](../../../../tests/lean/dist/Tutorial06FourFinal.lean)

## Signed S7 for every completed four-PE final schedule

For either source dispatch, the two local iterations consume the 16 original BF16 words (four senders by four destinations). The remote partial traverses K12 and the local partial stays in its rank’s physical P2P slot. After any completed K12/barrier run, every completed four-CTA successor run writes the source-ordered reduction of those words at each destination. Every completed successor schedule is exactly a permutation of the four CTAs. Its history appends the corresponding occurrences and every non-output cell retains its prior value. A separate construction completes every permutation and includes an actual four-GE4 prefix for every input.

If each input decodes to a finite rational and every local and inter-node intermediate sum is exactly representable in BF16, the physical words decode to the signed S7 reduce-scatter tensor. The executable fixture returns 10, 20, 30 and 40. Changing PE3’s input to destination zero changes only the first output to 16. A second fixture violates local exactness: both real branches write 1 where the signed rational reduction is 2. The staged host model calls the local kernels with the pinned bindings and starts the four final PIDs on the completed barrier state. Native host ordering, arbitrary shapes and enclosing these phases in one host launch remain separate. [Theorems](Proofs/SignedOutputs.lean) · [Public client](../../../../tests/lean/dist/Tutorial06SignedOutputs.lean)

## Source-ordered four-PE staged execution

[The staged execution](Proofs/SourceStages.lean) starts from an admitted two-node, two-local-rank context with sixteen BF16 inputs and eight zeroed physical K11 flags. The pinned original constructor rejects ranks 2 and 3 at T06:202. The local-index repair supplies this geometry. The main stream may finish both scatter/barrier rounds before the reduction stream executes. Each round performs the eight source-swizzled copy-engine writes, then runs a complete native two-CTA barrier at each node. The same eight flag addresses reset to zero. Both quoted reducer dispatches read the returned physical scatter slots. The earlier placement adapter is the identity on these states.

Four actual K12 puts deliver the first partials before the last local reducer stores and host copies. The last writes commute with the four deliveries at the level of whole scheduler configurations. The GE4 suffix starts from the updated memory with the saved cursors, history and pending queue. Every ordering of the four final PID-0 CTAs writes the corresponding raw source fold. Finite decoding and exact local and node prefixes identify those bits with signed S7. The single-word geometry executes only the flat PID owning a valid output. The host timeline is pinned to the committed source replay; the CE writes use the T06-local successful-copy semantics.

[The public client](../../../../tests/lean/dist/Tutorial06SourceStages.lean) runs this geometry on sixteen nonzero inputs. [The overlap counterexample](../../../../tests/lean/dist/Tutorial06ScatterCut.lean) exhibits a second-round native release with a zero physical scatter slot where the source has already copied nine. Both quoted readers observe the difference. [The four-reader schedule](Proofs/FourStream.lean) has a single run in which PE3 writes while PE0’s proxy is at PC 5 before issuing its GE4, then PE0, PE1 and PE2 write. Its input is the normalized K12 memory of the source stages. The four late reducer stores and four local host copies reach exactly the normalized four-PUT configuration before the proxy suffix. The shared-scheduler embedding of K11 remains open in #721 under #160. The roster obligation from #818 was signed separately.

## Final readers on arbitrary shard shapes

For a constructed two-node, two-local-rank context, `ShardReaders.delivered_reader` starts at a PE’s outbound partials and the receiver’s own partials. The signed blocking model packet `Shard.packet` (defined using `Tests.T06Put.k12`) captures and delivers the whole remote slice. The merged `Shard.emitted_general` proves the K12 source-cut correspondence for all row and column counts. Here the final CTA starts directly on the delivered memory. The pinned host orders the handoff with its on-stream world barrier at T06:398 (PrimitiveSources §5.9). This theorem does not prove that barrier transition; `ShardBarrier` below does, per chosen reader CTA. Every valid coordinate of its output tile decodes to the ordered BF16 sum of the remote and local words. The CTA preserves every address outside its active output set. The conservative input footprint contains both complete slices, including rows that a final K13 edge descriptor may read from the following split. [Source and scheduler proof](Proofs/ShardReaders.lean)

K13 uses the descriptor-bound quotation with the default 256×64 tile and one CTA per tile. K14 uses the 32768-element flat source with 16 CTAs, its original grid stride and tail mask. The scheduler stores the source result’s actual BF16 bits using the existing checked payload format. The given inputs are node partials. Composition of all CTAs in a shared multi-rank launch, the host/barrier transition and the upstream four-source S7 result retain their previously proved one-word scope. At zero extent the arbitrary-coordinate theorem has an empty domain. [Grid-stride source proof](Proofs/FlatShard.lean) · [Public client](../../../../tests/lean/dist/Tutorial06ShardReaders.lean)


## Removing the final world barrier

The [host replay](check_world_deletion.py) checks the repaired four-rank host with just T06:398 removed. For each sender and either final kernel, the receiver can submit its own K12, the sender can submit the matching K12, and the receiver can submit its final kernel before either other rank submits K12. These constraints have a full stream order after deletion and cycle with the barrier present. This replay orders host submissions.

[ErasedWorld.read_after_delivery](Proofs/ErasedWorld.lean) checks the corresponding device suffix for one BF16 word per shard. The receiver's own K12 issues and delivers. The sender's K12 then issues and delivers into the receiver's actual input, immediately followed by its quoted K13 or K14 segment. These adjacent occurrences access the same word and satisfy signed `DataRace`: the physical write has happened, but no happens-before edge orders the read. The [public client](../../../../tests/lean/dist/Tutorial06ErasedWorld.lean) consumes the returned race certificate on all four routes with both final kernels. It checks the physical output and rejects a malformed payload.

The four-rank suffix starts at K12 with caller-supplied local partials. The host replay and the signed suffix are checked separately. Connecting the preceding K11 invocations and every host operation to one signed schedule remains open. In the intact one-word `FourStream.launch`, the `WorldBarrier` proxies implement the §5.9 lowering. Under the existing fresh-marker and well-formed-input contract, `ErasedWorld.intact_excludes` excludes this same seven-occurrence history from every schedule of that closed launch. The theorem neither assumes nor discharges `Call.RunAdmitted`. The erased race uses neither the §5.9 lowering nor an admission premise.

## Host-barrier admission in the intact four-rank suffix

[FourStream.reachable_admission](Proofs/ReachableAdmission.lean) derives the host-barrier admission (`Call.RunAdmitted`, §5.9) on the actual history of every reachable prefix for either final reader, with one BF16 word per shard. Each proxy follows the prescribed issuer waits and arrives at most once. The `.ownRank` reach, the roster and event ownership come from the launch. Host-side ordering relies on the registered same-rank stream joins. [WorldBarrier.reachable_admission](Proofs/ReachableAdmission.lean) and [ReturnToReader.reachable_admission](Proofs/ReachableAdmission.lean) derive the same admission on every reachable run of the phase launch `WorldBarrier.launch`, the launch of the cited `BarrierOrder`, `BarrierSweep` and `WorldRun` results, and of the PE3 return-to-reader launch `ReturnToReader.launch` (§5.9 sign package, Q3 (a)). `ReturnToReader.reachable_admission` covers `StreamJudgment.stream_drf` and `StreamCompletion.all_complete_reads` directly. `ReturnToReader.delivery_before_publication`, `ordered_read` and `StreamCompletion.after_publication` take a phase run of `WorldBarrier.launch` plus a suffix through the publication step, not a run of `ReturnToReader.launch`: their phase part is covered by `WorldBarrier.reachable_admission`, and their full history only when it is reached through `phase_prefix` and `publish_step`. All three proofs share one argument: each launch extends the phase launch by quiet events only, has `.ownRank` reach, and its proxies' segments access no cell; the registered trust assumption `same_rank_stream_join_order` supplies the recorded same-rank stream joins.

The [public client](../../../../tests/lean/dist/Tutorial06ReachableAdmission.lean) exhibits the four GE4 firings and the four physical outputs in one completed run, and rejects a reordered first wait and a repeated arrival. The GE1 waits observe modeled K12 NVSHMEM completions. This history starts after T06’s earlier host copies. It makes no claim that a copy-engine write is ordered by a delivery wait, the route excluded from the pending §5.9 signing package by cu(v) (#1183). Connecting the earlier K11 calls and an arbitrary-shard suffix in one history remains open.

## K15/K16 fallback barrier under the documented `2n`-word precondition

When `supports_p2p_native_atomic()` is false, T06's barrier context dispatches K15 (`CO:184`, inlining K16 at `CO:172` twice over banks `[0, n)` and `[n, 2n)`). The pinned T06 host (`T06:223`, `CO:238-243`) allocates only `n` int32 flag words, so the second K16 bank `[n, 2n)` falls outside the host allocation (finding recorded above and proved by [`Fallback.host_extent_client`](Proofs/Fallback.lean) and `k15Round_bank1_oob_host_n`).

Under K15's documented precondition of at least `2n` zero-initialized int32 flag words (`FlagsInitZero`), [FallbackBarrier.lean](Proofs/FallbackBarrier.lean) proves the barrier happens-before property for the unrepaired quoted `k15Body` executed directly via `agentProgramLocal`:

1. **Single round on `#1066`'s `k15CursorLaunch` (`k15CursorLaunch_barrier_hb`):** on every complete run from zeroed `2n = 4` flags (with unconditional `SoundLaunch` from `#1066`'s `k15CursorLaunch_sound`), every lane completes all 8 K15/K16 groups in strict history order (`pos r l`), all 4 flag words on both ranks finish at `1`, and every lane occurrence at or before bank-0 arrival (`pos r₁ t₁ 2`) happens-before (`HB`) every peer lane occurrence at or after bank-1 CTA wait (`pos r₂ t₂ 7`) for every address `p`.
2. **Two sequential rounds (`k15TwoRound_barrier_hb`, with unconditional `SoundLaunch` via `k15TwoRoundLaunch_sound`):** two consecutive K15 calls (`target = 1` on epoch-0 CTA phase counter, then `target = 2` on epoch-1 CTA phase counter, sharing the same `2n = 4` flags, with both ranks' CTA phase rosters derived from `k15Programs` matching `#1066`'s `k15CursorLaunch`) flanked by arbitrary `FootprintSound` non-flag caller segments (`preSeg`, `midSeg`, `postSeg`). `k15TwoRoundLaunch_sound` proves unconditional `SoundLaunch (k15TwoRoundLaunch w segs)` for arbitrary `CellWrites` and `K15CallerSegments`, including `FootprintSound` of `seqCallerAndEntry` (proved from read-free and write-free `k15Body` entry segments) and two-epoch `RosterDiscipline` (`#818 B`) from any initial `DistState`. On every complete run from `FlagsInitZero`, all 4 flag words finish at `2`, history-tied round-1 and round-2 issued positions (`pos1`, `pos2`) are strictly monotone with `pos1 r l 7 < pos2 r l 0`, bank-1 issued accesses alternate without overtaking across rounds (`pos1 l r 4 < pos1 r l 5 < pos2 l r 4 < pos2 r l 5`), `.segment` occurrences `prePos`/`midPos`/`postPos` satisfy `SegmentAt` (tying the logged `(reads cPre.mem, writes cPre.mem)` footprints to the actual prefix configuration `cPre` and memory `cPre.mem` along `sched`, and tying `cPost.mem` cell-for-cell to `callerSeg.run cPre.mem`), bracketed by rounds 1 and 2 (`prePos < pos1 0`, `pos1 7 < midPos < pos2 0`, `pos2 7 < postPos`), and universal `HB` holds across both rounds (`iBefore ≤ pos1 r₁ t₁ 2` to `pos1 r₂ t₂ 7 ≤ iAfter`, and `iBefore ≤ pos2 r₁ t₁ 2` to `pos2 r₂ t₂ 7 ≤ iAfter`) for every address `p`.
3. **Extent check and host `n`-word negative check:** every flag access across both rounds passes `Fallback.checkedWord 4` (`k15Round_flags_within_2n`), while bank-1 accesses fail `Fallback.checkedWord 2` (`k15Round_bank1_oob_host_n`).

The [public client](../../../../tests/lean/dist/Tutorial06FallbackBarrier.lean) instantiates `SoundLaunch` (`k15_twoRound_sound`), both HB theorems on concrete payload segments (`k15_oneRound_concrete_hb`, `k15_twoRound_concrete_hb`, tying `pos1`/`pos2` to `.issued` and `prePos`/`midPos`/`postPos` via `SegmentAt` to the concrete `payloadSegs` `.segment` footprints), proves end-to-end two-round payload data-flow (`k15_twoRound_payload_dataflow`, with concrete non-vacuity corollary `k15_twoRound_payload_dataflow_concrete`: on every complete run from `FlagsInitZero`, every lane's `midPayloadSeg` observes peer `(l, r)`'s `prePayloadSeg` value `10*l + r + 1` in `cMid.mem` and writes it to `payload2 r l`, `final.mem` holds all `payload1`/`payload2` values, and every lane's `postPayloadSeg` observes peer `(l, r)`'s copied `payload2` value in `cPost.mem`), exhibits explicit completing runs for both launches as non-vacuity witnesses (`k15_oneRound_completes_concrete`, `k15_twoRound_completes_concrete`), and proves that every complete run reaches the out-of-allocation bank-1 accesses under the T06 host's `n = 2`-word allocation (`k15_host_n_word_allocation_oob`). Kept scope limits from `#1066`: 2 ranks, 1 CTA per rank (`gridRank = 1`), 2 active lanes per CTA (`threadCount := 2`; higher lanes unlaunched), single node (`local_rank = rank`), reachable-cursor wrapper over the unsigned staging `agentProgramLocal` (`#1047`), epoch-1 CTA phase qualification on round 2, caller segments and launch arguments bound by hand, and integer flag words only (no floating-point claim).

`k15CursorLaunch_barrier_hb`, `k15TwoRound_barrier_hb` and `k15TwoRoundLaunch_sound` are signed (owner, 2026-12-10, K-T06 follow-up, [#1208](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1208)/[#1259](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1259); witnesses `k15_oneRound_completes_concrete`, `k15_twoRound_completes_concrete`, `k15_twoRound_sound`). The two barrier statements speak only about complete runs, and the documented `2n`-word precondition appears in them only as four zeroed flag cells per rank (`FlagsInitZero`); the model does not check allocation extent. The host `n`-word allocation finding (item 3 above) and the public client stay gate-checked.

## All final CTAs at one BF16 word per shard (#1536, stage 1, unsigned)

The [source checker](check_sources.py) records the calls made by the pinned
final dispatch and its two wrappers at source shape `(2, 1)` and destination
shape `(1, 1)`, for both node offsets. K13 launches one 256×64 tile and K14
launches sixteen CTAs. The checker substitutes a launch recorder for the GPU
and rejects a doubled TMA grid and a one-CTA fallback.

[FullHost.Expanded.launch](Proofs/FullHostMasked.lean) retains the four active
PID-0 paths of `FullHost.launch false` and adds PIDs 1–15 on each rank, with
scheduler tags 19–33 to avoid the K11 threads and control agents. Every new
CTA acquires its rank's stream marker before running the same quoted K14
program at its source PID. The loop has zero iterations, so we use an empty
read footprint. `flat_idle` and `masked_run` prove unchanged memory for every
input, and `masked_writes` proves the empty write set. K13 continues to use
`FullHost.launch true`.

[FullHostGrid](Proofs/FullHostGrid.lean) proves `full_judgment` and `full_s7`
for the extended final K14 launch. The two local K14 reductions still execute
only PID 0 of their respective 15- and 16-CTA grids. All prefixes are race-free and fault-free and
can complete. Every completion writes the four BF16 results and resets all
eight reused flags. Exact S7 requires finite decoding and exact local and
node prefixes. Projection drops only the new CTA choices, reindexes transfer
tickets and preserves happens-before. Lifting a completion then draining
the remaining readers gives a completion from each prefix. `all_fired`
locates each added acquire and its subsequent segment in every completed
history. These results retain the fixed two-node, two-ranks-per-node model
and its synthetic stream markers. Arbitrary shards from host start remain
stage 2.

The [client](../../../../tests/lean/dist/Tutorial06FullHostGrid.lean)
checks all nonzero PIDs, a completion with physical output ten on each
rank, and a control where replacing PID 15 by PID 0 exposes a write.
`#axiomsClean` passes and `#print_trust_assumptions` reports `none` for
`full_sound`, `full_drf`, `full_no_fault`, `full_deadlock_free`,
`full_completes`, `full_judgment`, `full_s7`, `all_fired` and all three
client theorems.

## Single-scheduler full-host proof and full-transcription negative counterexamples (#160)

To discharge the two stronger obligations moved from `#721` into `#160`, [FullHost.lean](Proofs/FullHost.lean), [FullHostInv.lean](Proofs/FullHostInv.lean), [FullHostStep.lean](Proofs/FullHostStep.lean), and [FullHostDRF.lean](Proofs/FullHostDRF.lean) place the entire four-PE, one-word-per-shard T06 execution into one `Launch Nat` (`FullHost.launch tma w`) over arbitrary scheduler interleavings:

- **Unified roster and source links:** four `mainHost` agents (both physical scatter rounds), 1,024 native K11 thread agents (4 ranks × 2 epochs × 128 lanes, proved equal to retargeted pinned `NativeBank.issuedGroups` by `k11_matches_source`), four `reduceStream` agents (both quoted K13/K14 local reductions and the iteration-1 local copy), four `issuer` CTAs (quoted K12 blocking put and quoted final K13/K14 reader), and four `proxy` agents (the §5.9 world-barrier lowering). Same-rank stream ordering uses private B3(b) markers (`k11Start`, `k11Done`, `k12Start`, `k12Issued`, `redDone`, `FourStream.marker`).
- **All-interleavings judgment:** `full_sound` proves unconditional `SoundLaunch`; `full_drf` proves `DRF` across every finite prefix of every interleaving (including cross-node scatter/K11/K12/final-reader overlap, with zero `CountingEdge`s in the K11/stream path); `full_no_fault` proves `NoFault`; `full_post` proves that every completed schedule writes `SignedOutputs.result x r` at all four `FinalFour.output r` cells and resets all eight persistent K11 flags to zero (`SerialCopy.flagsZero`); `full_deadlock_free` proves `CanCompleteFromEveryPrefix` (every reachable prefix continues to completion); `full_completes` proves `Completes`; `full_judgment` bundles `ImplementsAll ∧ CanCompleteFromEveryPrefix ∧ Completes`; and `full_s7` derives exact signed S7 equality at all four outputs under finite inputs and exact local/inter-node prefixes. Every theorem passes `#axiomsClean` with `Trust assumptions: none`.

[FullHostNegative.lean](Proofs/FullHostNegative.lean) constructs two single-synchronization-deletion counterexamples directly on the full host transcription `FullHost.launch` (both `tma = false` and `tma = true`, `#axiomsClean`, `Trust assumptions: none`):

1. **Removing one K11 acquire wait (`eraseK11Acquire`):** deletes only the round-0 acquire wait on `k11Lane 1 0 0` (`flag 0 1 0 == 1`). `eraseK11Acquire_race` exhibits a reachable `DataRace` on `scatter[1, 1, 0]` for arbitrary inputs `x`, refuting `DRF` (`eraseK11Acquire_not_drf`) and `ImplementsAll` (`eraseK11Acquire_not_implementsAll`), while `intact_excludes_k11_race` shows intact `FullHost.launch` excludes it.
2. **Removing the T06:398 world barrier (`eraseWorldBarrier`):** deletes only T06:398 (`nvshmem_barrier_all_on_stream`, omitting `waitFor 0..3`, `arrive`, and `waitAll` from `proxy r`). `eraseWorldBarrier_hb_same_node` proves that no `HB` edge can cross between Node 0 and Node 1 in `eraseWorldBarrier`. `eraseWorldBarrier_complete_counterexample`, `eraseWorldBarrier_race`, and `eraseWorldBarrier_wrong_output` construct one `Complete` run on the full host transcription that simultaneously exhibits a `DataRace` on `p2p[3, 0]` (`dstOf 1`) and writes the wrong final output `7` instead of exact S7 `10` at `FinalFour.output 3` on concrete inputs `[1, 2, 3, 4]`, refuting `DRF` (`eraseWorldBarrier_not_drf`) and `ImplementsAll` (`eraseWorldBarrier_not_implementsAll`), while `intact_excludes_world_race` excludes it on intact `FullHost.launch`.

The [public client](../../../../tests/lean/dist/Tutorial06FullHost.lean) instantiates `full_s7` on `[1, 2, 3, 4]` (`[10, 10, 10, 10]`) and a perturbed input (`[16, 10, 10, 10]`) for both dispatches, checks `k11_matches_source`, executes a concrete cross-node interleaved prefix (`mainHost 0` then `mainHost 2`) and extends it to race-free S7 completion via `full_deadlock_free`, and exercises both full-host negative counterexamples. Kept scope limits: fixed 2-node × 2-local-rank, 1-BF16-word-per-shard geometry; repaired host constructor (`rank % local_world_size` at T06:202); PID 0 for K14; B3(b) stream markers; A3/A8 native K11 views; §5.9 world-barrier lowering; finite inputs and exact local/inter-node prefixes for S7; unsigned theorems. The `#1093` arbitrary-shard handoff through T06:398 §5.9 is closed by the single-launch suffix theorem below, for one chosen reader CTA per rank.

## Arbitrary-shard K12 → T06:398 (§5.9 HostBarrier) → K13/K14 handoff (#160 / #1093)

To close the arbitrary-shard handoff moved from `#1093` into `#160`, [ShardBarrier.lean](Proofs/ShardBarrier.lean) places all four K12 sender CTAs (`Shard.sender r`, issuing `Shard.packet r (rows * cols)`), all four §5.9 `HostBarrier` proxy CTAs (`proxy r pid`, executing `Call.plan` for `T06:398`: `waitFor 0..3` on `.delivered (Shard.sender k)`, M2 rendezvous `arrive` + `waitAll` on `.rendezvous 1`, and B3(b) stream marker release), and one chosen final K13/K14 reader CTA per rank (`ShardReaders.actor r pid`, the same `pid` on all four ranks, executing B3(b) stream marker acquire and `ShardReaders.segment`) into **one `Dist.Launch`** (`ShardBarrier.launch tma rows cols pid w`) under strict `.ownRank` reach for arbitrary dispatch `tma : Bool`, arbitrary runtime shape `rows cols : Nat`, arbitrary reader `pid : Nat` (e.g., `ShardReaders.owner tma u` for any valid `u : Coordinate rows cols`), and arbitrary `w : CellWrites`. Using `proxyPid pid := if pid < 16 then 16 else pid + 1` keeps the barrier proxy disjoint from both `Shard.sender r` (`pid = 0`) and `ShardReaders.actor r pid` for every `pid`, while `sender_script_head` matches `Shard.emitted_general` directly.

For every reachable run `Run launch (launch.initial init) cs f` on arbitrary `rows cols : Nat`:

- **§5.9 HostBarrier admission (`reachable_admission`):** proves `(call pid r.val).RunAdmitted (world pid) WorldBarrier.issued WorldBarrier.round launch f.history` for all four ranks `r : Fin 4` under `same_rank_stream_join_order` (`T06:376→398`).
- **Delivery-to-reader HB within one launch through §5.9 (`delivery_hb_reader` and `ShardBarrierAdmitted.delivery_hb_reader_runAdmitted`):** whenever a final K13/K14 reader segment executes at `readIdx`, `ShardBarrier.delivery_hb_reader` (Route 2, T06-S3 (a)) proves `Call.RunAdmitted`, M2 `RoundEdge` from all four ranks' `arrive` to `waitAll`, `CurrentStreamOrder.sourceCompletion` (`T06:398 → 405–406`), `HB ge4Idx acqIdx`, and full `HB launch f.history p delIdx readIdx` from the peer's K12 `.delivered (Shard.sender (peer r)) (Shard.packet (peer r) (rows * cols)) start` to the destination reader segment, introducing zero new `CountingEdge`s (`Trust assumptions: same_rank_current_stream_order, same_rank_stream_join_order`). Companion module [ShardBarrierAdmitted.lean](Proofs/ShardBarrierAdmitted.lean) proves `delivery_hb_reader_runAdmitted` (Route 1, T06-S3 (d)): the same `Call.RunAdmitted`, 7-position chain, four `RoundEdge`s, `HB ge4Idx acqIdx` (via PO + signed `SyncEdge.hb_of_readsFrom` on the encoded marker, zero new `CountingEdge`s), and `HB delIdx readIdx` under `same_rank_stream_join_order` alone (no `same_rank_current_stream_order`). `delivery_hb_reader_unconditional` proves the same `HB` chain unconditionally (`Trust assumptions: none`); it is the signed row (owner answer T06-S3 (b)), neither assuming nor proving `Call.RunAdmitted`, with `T06:398 → 405–406` encoded in the launch. `delivery_hb_reader_runAdmitted` (Route 1) is signed (#1434, owner decision of 2026-12-11); `delivery_hb_reader` (Route 2) is not signed.
- **S4 judgment over the signed S4 predicates (`shard_sound`, `shard_drf`, `shard_no_fault`, `shard_can_complete`, `shard_completes`, and the signed `shard_implements_all`):** proves unconditional `SoundLaunch` (including M2 `RosterDiscipline` and `FootprintSound`), all-interleavings `DRF`, `¬ Fault`, `CanCompleteFromEveryPrefix`, `Completes`, and `ImplementsAll` (every completed schedule writes `addWords [srcWords (peer r) (index v), ownWords r (index v)]` to `output r (offset v)` for every coordinate `v` owned by `owner tma u` on all four ranks, and frames all non-written cells), all `#axiomsClean` with `Trust assumptions: none`.
- **Negative control on the exact same arbitrary-shard launch (`erased_world_barrier_race`, `erased_not_drf`, `intact_excludes_erased_race`):** `erasedLaunch` deletes only `T06:398` (`waitFor 0..3`, `arrive`, `waitAll`) while preserving all four K12 senders, the chosen K13/K14 reader CTA on each rank, and the B3(b) stream marker handoff. For every `tma`, `rows`, `cols`, valid `u : Coordinate rows cols`, and rank `r : Fin 4`, `erased_world_barrier_race` constructs a reachable `DataRace` between the peer's K12 delivery and the destination's K13/K14 reader (`¬ DRF`), whereas `intact_excludes_erased_race` proves intact `ShardBarrier.launch` excludes that adjacent delivery/reader history (`Trust assumptions: none`).

The [public client](../../../../tests/lean/dist/Tutorial06ShardBarrier.lean) (zero `open private`) ties `Shard.emitted_general` to `ShardBarrier.script` (`k12_source_matches_shard_barrier`), instantiates `shard_implements_all`, `delivery_hb_reader`, and the barrier-deletion negative control on the concrete non-1-word `2 × 3` (6 BF16 words/rank) geometry for both K14 (`tma = false`) and K13 (`tma = true`) with concrete rational readbacks at all 6 coordinates on all 4 ranks plus `output r 6` framing, and exercises a multi-tile TMA shard (`2 × 65`, `u = (0, 64)`, `pid = 1 ≠ 0`) with three distinct CTAs per rank (`sender = 0`, `reader = 1`, `proxy = 16`). Companion client [Tutorial06ShardBarrierAdmitted.lean](../../../../tests/lean/dist/Tutorial06ShardBarrierAdmitted.lean) (zero `open private`, #1434) closes the Gap A bridge (`t06_shard_barrier_to_reduce_checked`, tying `ShardBarrier.barrierToReduceUse` by `rfl` to the registered CTA-level `CurrentStreamOrder.t06BarrierProxyToReaderCta_checked`), closes the Gap B bridge (`t06_shard_world_joins_checked`, proving `Tests.StreamJoinOrder.Checked u` for every `k ∈ ShardBarrier.world pid` and `u ∈ k.joins` via `t06_376`, `t06_424`, and `t06_346`), and exhibits strengthened full-conclusion `2 × 3` witnesses for both Route 2 (`two_by_three_completed_hb_admitted_full`) and Route 1 (`two_by_three_completed_hb_runAdmitted`) with `Call.RunAdmitted`, the 7-position chain, all four `RoundEdge`s, `HB ge4Idx acqIdx`, and `HB delIdx readIdx`. Kept scope limits: 2-node × 2-local-rank K12 → `T06:398` → K13/K14 suffix starting from caller-supplied node partials (no native K11 or upstream scatter embedding inside this arbitrary-shard suffix); one chosen reader CTA per rank (the same PID on all four ranks): the rest of the K13 tile grid and the K14 16-CTA grid are not in the launch; the whole grid in one K12-to-reader suffix schedule, and S7 over it through the `WordOutput` premise, is the signed `WholeGrid` rows (#1435, Option A); constructor repair at `T06:202` still required; B3(b) same-rank stream marker for `T06:398 → 405–406`, encoded in the launch; signed rows (K-T06.2, #160): `shard_implements_all`, `delivery_hb_reader_unconditional` and `erased_not_drf`, over the separately signed §5.9 `HostBarrier` interface.

## Whole-grid K12 → T06:398 (§5.9 HostBarrier) → K13/K14 schedule and S7 composition (#1435, Option A)

To discharge `#1435` (T06-S4 (c)) under Option A (suffix-only whole-grid launch; intra-node stages enter only through the `WordOutput` postcondition of the signed `T05.BF16.source_ordered_launch`, taken as a premise, rather than run in the same schedule), [WholeGrid.lean](Proofs/WholeGrid.lean) places the entire arbitrary-shard inter-node suffix into **one `Dist.Launch Nat`** (`WholeGrid.launch tma rows cols w`) under strict `.ownRank` reach for arbitrary dispatch `tma : Bool`, arbitrary shard dimensions `rows cols : Nat`, and arbitrary `w : CellWrites`:

- **Whole grid on all four ranks simultaneously:** all four K12 sender CTAs (`Shard.sender r = .cta ⟨r, [0]⟩`, emitting `Shard.packet r (rows * cols)` matching `Shard.emitted_general` via `sender_script_head`), all four §5.9 `HostBarrier` proxy CTAs (`proxy tma rows cols r.val` at `proxyPid := max 16 (numReaders tma rows cols)`, provably disjoint from every sender and every reader CTA via `proxy_ne_sender` and `proxy_ne_reader`), and **all** `numReaders tma rows cols := if tma then Whole.tiles rows cols else 16` final reader CTAs per rank simultaneously (every K13 tile CTA when `tma = true`, and all 16 K14 CTAs including idle CTAs owning zero coordinates via `k14_idle_execute` when `tma = false`), with pairwise disjoint reader output write sets (`reader_writes_disjoint`).
- **Whole-grid S4 judgment and unconditional delivery-to-reader HB (`Trust assumptions: none`, zero new `CountingEdge`s, zero `open private`):** `whole_grid_sound` (`SoundLaunch` including M2 `RosterDiscipline`), `whole_grid_delivery_hb_reader` (unconditional delivery-to-reader `HB` from peer K12 delivery to any reader CTA `pid < numReaders` through `RoundEdge` and signed `SyncEdge.hb_of_readsFrom`), `whole_grid_drf`, `whole_grid_no_fault`, `whole_grid_can_complete`, `whole_grid_completes`, and `whole_grid_implements_all` (`ImplementsAll ∧ CanCompleteFromEveryPrefix ∧ Completes`, proving that every completed schedule writes `addWords [srcWords (peer r) (index v), ownWords r (index v)]` at `output r (offset v)` for every rank `r : Fin 4` and every coordinate `v : Coordinate rows cols`, and frames all non-written cells). `whole_grid_reachable_admission` proves §5.9 `Call.RunAdmitted` for `world tma rows cols` under existing `same_rank_stream_join_order`.
- **S7 composition via verbatim signed intra-node postconditions (`whole_grid_s7`):** composes `whole_grid_implements_all` with `ComposedIntraNode`, whose premise is the verbatim postcondition `VeriTile.Bench.T05.BF16.WordOutput (intraNodeSlice x n t) (intraMem n t)` of the signed intra-node theorem `VeriTile.Bench.T05.BF16.source_ordered_launch` (`FrozenStatements.tsv` row 166); the signed K11 barrier theorems (`T05.BarrierSpec.k11BarrierLaunch_correct` and `FullHost.k11_matches_source`) are not consumed by `whole_grid_s7`. `whole_grid_s7` itself has `Trust assumptions: none` only because `WordOutput` is a premise; discharging that premise through `source_ordered_launch` brings in its four trust assumptions (`spin_wait_one_blocking_event`, `p2p_native_atomic_supported`, `t05_current_stream_order`, `t05_host_scatter_copy`), as `end_to_end_composed_with_signed_t05` shows. The intra-node stages are **not** run in the same schedule (Option B remains deferred): each `(node, target node)` slice is an arbitrary state `intraMem n t` satisfying `WordOutput` (it need not be a reachable state of `source_ordered_launch`; `end_to_end_composed_with_signed_t05` shows that the four completed `source_ordered_launch` states qualify, with that theorem's four trust assumptions), tied to `init` only through `srcFromIntra`/`ownFromIntra`, so the physical order "intra-node stage writes `rs_per_node`/`p2p`, then K12" is not modelled. Under finite inputs and exact local/inter-node BF16 prefixes (`LocalExact`, `NodeExact`), every completed schedule of `WholeGrid.launch` writes the exact signed S7 reduce-scatter tensor at every rank `r : Fin 4` and every coordinate `u : Coordinate rows cols`, and frames all non-written cells.
- **Two must-fail negative controls ([WholeGridNegative.lean](Proofs/WholeGridNegative.lean), zero `open private`, `Trust assumptions: none`):**
  1. *World-barrier deletion (`erasedLaunch`):* deletes only `T06:398` (`waitFor 0..3`, `arrive`, `waitAll`) while preserving all 4 K12 senders, all `numReaders` reader CTAs per rank, and the B3(b) marker handoff. `erased_world_barrier_race` and `erased_not_drf` refute `DRF` for every `tma`, `rows`, `cols`, valid `u`, and `r : Fin 4`; `intact_excludes_erased_race` shows intact `WholeGrid.launch` forbids that adjacent race.
  2. *Overlapping `owner` sets (`overlapLaunch`):* keeps the intact §5.9 world barrier and B3(b) marker handoff, but augments a distinct reader CTA `pid₂ ≠ owner tma u` on rank `r` with an overlapping write to `output r (offset u)`. `overlap_sound` proves `SoundLaunch`, while `overlap_owner_race` and `overlap_owner_not_drf` exhibit a reachable post-barrier `DataRace` on `output r (offset u)` and refute `DRF`.

The [public client](../../../../tests/lean/dist/Tutorial06WholeGrid.lean) (zero `open private`) checks `k12_source_matches_whole_grid` and `whole_grid_proxy_distinct`, instantiates the K14 all-16-CTAs S4, S7, and completed-run delivery-to-reader HB witnesses on `2 × 3` (`k14_all16_two_by_three_s4_s7`, `k14_all16_two_by_three_implements_all`, `k14_2x3_completed_hb_unconditional`; in K14 `2 × 3`, every coordinate is owned by CTA 0 via `offset / 32768 % 16` so CTAs 1–15 are idle, while the general theorem covers K14 sizes above 32768), instantiates the multi-tile K13 S4, S7, and completed-run delivery-to-reader HB witnesses on `257 × 65` (`Whole.tiles 257 65 = 4` CTAs/rank, `proxyPid = 16`, distinct corner tile owners `0..3` with distinct rational S7 readbacks on all 4 ranks in `k13_multi_tile_257x65_s4_s7`, and non-sender reader CTAs `pid ∈ 1..3` alongside `pid = 0` in `k13_257x65_completed_hb_unconditional` — the concrete multi-active-reader witness), runs a live end-to-end composition witness (`end_to_end_composed_with_signed_t05`) that invokes signed `VeriTile.Bench.T05.BF16.source_ordered_launch` for all four `(n, t)` intra-node pairs and feeds their completed states directly into `whole_grid_s7` (carrying `source_ordered_launch`'s four existing trust assumptions), and instantiates both negative controls on both `2 × 3` K14 and `257 × 65` K13 (`k14_two_by_three_negatives`, `k13_257x65_negatives`). Signed (owner, 2026-12-12, #1435): `whole_grid_implements_all`, `whole_grid_s7`, `whole_grid_delivery_hb_reader`, `WholeGridNegative.erased_not_drf` and `WholeGridNegative.overlap_owner_not_drf`; `whole_grid_reachable_admission` is not signed. Kept scope limits: Option A suffix-only schedule (intra-node partials are composed through signed `T05.BF16.source_ordered_launch`'s `WordOutput` postcondition via `srcFromIntra`/`ownFromIntra`, not run in the same schedule, and the K11 theorems are not consumed by `whole_grid_s7`); constructor repair at `T06:202` still required; B3(b) stream marker for `T06:398 → 405–406` encoded in the launch; finite inputs and exact local/inter-node BF16 prefixes for S7.

## Host-started arbitrary-shard S7 (#1536 stage 2, unsigned)

[HostShard.Shape.host_s7](Proofs/HostShardResult.lean) takes BF16 inputs
for four ranks on two nodes, finite decoding and exact local and node
prefixes. It constructs a single launch and a completing run from those
inputs. Neither node partials nor a T05 `WordOutput` postcondition are
inputs to this theorem.

- The [prefix](Proofs/HostShardPrefix.lean) has the exact history
  `localHistory`. Both scatters run in target order, each followed by a
  [native K11 sweep](Proofs/HostShardNative.lean) on each node. This
  executes two rounds of 4 ranks × 128 lanes with reused flags. The
  first [quoted local reduction](Proofs/HostShardData.lean) then writes
  the outbound slice.
- [Four K12 submissions](Proofs/HostShardIssue.lean) capture the outbound
  snapshots before the second local reduction and own-slice copy. The
  same launch continues with the WholeGrid programs. The
  [two-way simulation](Proofs/HostShardMatch.lean) accounts for shifted
  transfer tickets and preserves physical memory. Every continuation of
  this prefix can complete. In every completed continuation, all four
  sends, the world proxy waits and all final reader acquires
  [fire in the launch history](Proofs/HostShardFiring.lean), and every
  output decodes to the S7 reference.
- Scope follows the repaired host, without GEMM overlap, using
  `ctx.num_reduction_sms = -1` for the uncapped first local dispatch
  (T06:181,305,356–357). The second already uses `-1`. The launch
  represents the four memory sweeps by rank-labelled schedule slots.
  Each scatter copies all ranks' data. Each local reduction evaluates the
  owner tile's K13 or K14 quotation on the reindexed two-sender slice
  at each coordinate. The model aggregates each such sweep into a
  single segment. The theorem fixes their order through the second local copy.
  The launch encodes no host stream order. All four sweeps and the K12
  senders start ready. A sender can snapshot before the first reduction,
  or the second reduction and own-slice copy can run first. These are
  reachable runs of this launch outside the S7 theorem. Covering every
  completed run would first require stream-order synchronization in
  the launch. The result also excludes local tile interleavings, the
  default cap of 15, and full-launch DRF and fault freedom.
  The signed suffix judgments retain their original scope.

[The public client](../../../../tests/lean/dist/Tutorial06HostShard.lean)
checks K14 at 2 × 3 (16 CTAs/rank) and K13 at 257 × 65 (4 CTAs/rank),
including complete histories and coordinate-dependent outputs 10 and 14.
Replacing proxy zero's wait-all with an early finish fails `proxy_wait`.
`proxy_mutation` checks its negation on that mutant. The recorded
`#axiomsClean` footprint is within the standard base and
`#print_trust_assumptions` reports `none` for `native_source`,
`Bank.run`, `decode`, `valid`, `before`, `project`, `lift`, `fired`,
`host_s7`, `flat`, `tiled`, `proxy_wait` and `proxy_mutation`.

## Ordered host paths and a counterexample to unrestricted S7 (#1612, unsigned)

The [orders proof](Proofs/HostShardOrders.lean) keeps the #1536 local
prefix. `Shape.all_submissions` covers all 24 K12 rank permutations,
followed by the own-slice copy and arbitrary continuations. Each continuation
can finish. On completion all the sends and final proxy and reader waits
fire, and all coordinates have the S7 result under the same finite and
exact-prefix hypotheses. There is no `WordOutput` hypothesis.

The unrestricted claim for the **old** `Shape.launch` is false.
[Shape.stale_output](Proofs/HostShardStale.lean) runs the outbound
reduction before either scatter, then performs both native K11 rounds,
all four K12 submissions, the local copy and the whole final grid.
This consumes old zero scatter data. The adjacent reduction and scatter
are also a signed `DataRace` on every nonempty shard
(`Shape.unguarded_not_drf`). These are model counterexamples.
They do not describe the pinned host stream order.

[Stream.launch](Proofs/HostShardStream.lean) gives each rank a distinct
scatter and reduction program above the final grid's dynamic proxy PID.
It retains one local reduction segment per rank and round and combines
the last reduction with its own-slice copy. Private zeroed stream markers
encode the following edges in the [pinned host](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/06-inter-node-reduce-scatter.py#L326-L406).

- T06:333–338 → 344 releases each scatter to all 128 K11 lanes. The
  next scatter waits for the previous local K11 round.
- T06:346 → 349 waits for the same 128 returns on the reduction stream.
  The first reduction releases K12 at 366–374. That submission and the
  second 346 join precede the last reduction and 359–363 copy.
- T06:376 → 398 orders the local copy before the world proxy.
  T06:398 → 405–406 retains the WholeGrid handoff to every reader.

`Stream.trace_of_path` checks the per-program event prefix on every run.
On completed runs the scatter, K11, reduction, K12 and world-proxy event
order and each reader acquire are checked in the actual history.
`Stream.waiting_pair` runs two distinct senders before their producers,
with no pending transfer and both blocked on their K12 marker.

[Stream.sound](Proofs/HostShardStreamSound.lean) proves unconditional
`SoundLaunch` for every shard geometry and either dispatch path. It checks
the read and write footprints of the actual per-rank segments, instruction
ownership and the actor rosters on every prefix from any initial memory.
The 128 K11 lanes of each CTA and the four world proxies use distinct
rosters. A K13 reader above PID 16 is also exercised by the client.

[Producer](Proofs/HostShardMarkers.lean) identifies every writer of each
private stream marker. These words start at zero, and every write to them
extends the corresponding release sequence. [Stream.handoff](Proofs/HostShardHandoff.lean)
checks the cross-program edge in every prefix. For each actual local
marker acquire at its specified threshold, each required producer has
an earlier release with signed HB to the acquire for every payload cell.
For the K11 joins, the count in the memory word equals the number of
logged releases. No lane can publish twice, so a wait at 128 covers all
128 distinct participants. This uses release sequences under the signed
reads-from rule. It adds no counting rule.

[Stream.payload_hb](Proofs/HostShardDelivery.lean) connects a peer K12
delivery to a finished K13/K14 reader, even if other CTAs are still running.
The theorem checks a plain store and a plain load of the same destination
word in the actual logged footprints. The proxy wait needs a real completion
on that sender's counter. The proof picks the last matching bump, then uses
the signed shmem edge, program order at the proxy, the private reader
marker, and program order at the reader. The scope is the destination PE's
global memory. The reader footprint includes its entire input allocation.
This is an ordering theorem, without a claim that every word contributes
to that CTA's output. `Stream.no_pending_fault` excludes all four pending
transfer fault cases on every prefix.

[Stream.scatter_inv](Proofs/HostShardScatter.lean) tracks the exact scatter
inputs and each rank's writes as soon as the corresponding segment runs.
[Stream.recv_from and second_round](Proofs/HostShardFlags.lean) follow the
physical K11 flag across both rounds. Each receive has a release from the
specified sender. The first receive only needs some such release after the
first scatter. The second must use the second release, because the first
receive resets the flag and each send site runs at most once.

[Stream.cross_rank](Proofs/HostShardLocal.lean) gives signed HB from each
peer's scatter publication to the actual reduction join. The reduction
only needs the two senders on its node. `Stream.outgoing` and
`Stream.copied_local` prove the BF16 words computed by the two segments,
including the own-slice copy, with arbitrary input words. `Stream.resident`
proves that each K12 source word and each own-slice word stays correct
from its producing segment onward, including after packet deliveries.
These statements concern the source and local partial sums, before the
final reduction over nodes.

The new launch inherits WholeGrid's `.ownRank` reach. K11 system-scope
atomics coordinate the local scatter. Each delivered K12 payload is read
at its destination PE. No claim relies on a third PE reading delivered
data via CUDA atomics. The mathematical checks report no trust assumptions.
Source interpretation still relies on the existing B3(b)
`same_rank_current_stream_order` and `same_rank_stream_join_order`
clauses, K11's native atomic and wait model, blocking K12 and the §5.9
world barrier. The markers encode those edges directly. These results
do not establish source admission. The repaired constructor, no GEMM
overlap and uncapped reduction settings from #1536 still apply.

The [client](../../../../tests/lean/dist/Tutorial06HostStream.lean) uses
K14 at 2 × 3 and K13 at 257 × 65. With contributions 1, 2, 3 and 4
and reverse K12 order, it checks the old launch's completed observations
10 and 7 at rank 3, as well as the new launch's early two-sender prefix.
On the ordered launch the client also schedules lane 127 before its
scatter producer. Its wait actually fires after the producer publishes,
with HB from history index 2 to index 3. Changing the K12 threshold from
1 to 0 breaks the first-cut check. Lowering the K11 return threshold
from 128 to 127 breaks the all-participants result.
The client checks the last scatter word in that four-step run and both
partial sums after rank 3 finishes its reduction. Switching the scatter
round or the K12 source rank breaks these checks.
Run `lake build tests.lean.dist.Tutorial06HostStream`.

[Stream.all_completed_s7](Proofs/HostShardEnd.lean) proves the S7 result
at every rank and output coordinate on **every completed run** of the
ordered launch. The only numeric hypotheses are finite inputs and exact
local and inter-node BF16 prefixes. The proof uses no `WordOutput` premise.
`Stream.snapshot` follows the blocking K12 payload in each outstanding
packet. `Stream.delivered` tracks those words at the peer's offsets.
`Stream.slices` combines the delivery and the local copy at the actual
reader acquire. `Stream.read_succeeds` checks the final grid computation,
including idle K14 CTAs. `Stream.output_written` proves that later steps
preserve the result once its owning CTA finishes.

[Stream.ordered](Proofs/HostShardOrdered.lean) combines
`CanCompleteFromEveryPrefix` with `ImplementsAll` for the original
`Shape.Output`. It uses the stream-ordered launch and its zeroed markers.
[Stream.ordered_drf](Proofs/HostShardDRF.lean) orders conflicting
accesses on every reachable prefix. [Ready cursors](Proofs/HostShardReady.lean)
can take a step. [Stream.no_fault](Proofs/HostShardSafety.lean) checks
the waiting cursors and pending transfers as well. Safety and progress
do not require the numeric hypotheses.

[Stream.flag_balance](Proofs/HostShardBalance.lean) counts the publications
and resets of each reused K11 word. Their difference is its current value,
either zero or one. [Stream.can_complete](Proofs/HostShardProgress.lean)
first reaches a stopped configuration by decreasing the remaining script
work and then outstanding transfers. It discharges every possible wait
through both K11 rounds, both reductions, the K12 deliveries, the world
rendezvous and the final readers. This proves existence of a completing
continuation. It makes no fairness or time guarantee.

[Stream.all_fired and native_fired](Proofs/HostShardFired.lean) locate
the reader and world waits, K12 sends and K11 waits in actual completed
histories. For both shapes the client extends the early lane-127 prefix
to a completion with both K11 phase waits for all 128 lanes of rank 3
and observes 10 at rank 3. Substituting the stale value 7 fails.
[Stream.stale_done_race](Proofs/HostShardStaleDone.lean) changes only
rank 0's first join marker from 0 to 128. On any nonempty shard, the
real join fires before scatter and the reduction read races the scatter
write. Initializing it to 127 instead blocks that witness.
No signed result or ledger classification changes.

## Native K11 through the last reader on one grid (#1531, unsigned)

[Stream.native_grid](Proofs/HostShardNativeGrid.lean) uses the #1612
launch and host order above. For two nodes with two ranks each, any
shard dimensions and either dispatch, it gives prefix extension, an
actual race-free completion, safety and the S7 output at every coordinate
of every rank on every completion. The numeric premises are finite BF16
inputs and exact local and inter-node prefixes. No intra-node output or
prescribed completion order is supplied. The theorem checks every K11
start and phase wait in both rounds, the sending and receiving lanes'
word waits, the K12 sends, the four world joins and all reader acquires.

[The frame](Proofs/HostShardFrame.lean) compares every prefix with the
initialized state. It excludes only the stream markers, native flags,
scatter and reduction cells, own and delivered slices and reader outputs.
The outer launch retains one step per local dispatch. At each reachable
scatter or reduction PC, [the thread refinement](Proofs/HostShardThreadRun.lean)
instantiates a [separate sweep launch](Proofs/HostShardSweep.lean) with
`k + 1` threads. A worker owns a contiguous range of flat indices.
[The range proof](Proofs/HostShardRanges.lean) couples the two input words,
result and optional own-slice copy at each reduction index. [Dispatch
matching](Proofs/HostShardDispatch.lean) uses the native join to identify
those values with the quoted reader at that step.

`Sweep.threaded_grid` retains the native safety, completion, prefix extension
and frame results under projection. Every sweep admits a completion.
All its thread schedules are race free, every prefix preserves untouched
cells and every completion gives exactly the projected next memory.
The [2×3 client](../../../../tests/lean/dist/Tutorial06NativeGrid.lean)
uses two nonempty ranges per sweep and reads 10 after the waits.
[Duplicating the first range](Proofs/HostShardOverlap.lean) lets two
different threads race on the first scatter word. The refinement allows
arbitrary thread order within a dispatch. It excludes interleaving an
outside step with an unfinished sweep. It gives no physical tile schedule,
hardware termination or whole-grid call admission.

Two independent changes to that same launch have checked consequences.

- [Remove the first-round receive wait](Proofs/HostShardDropAcquire.lean)
  in rank 1 lane 0, retaining its reset. On a nonempty shard the local
  reduction can race rank 0's scatter.
- [Delete the world join](Proofs/HostShardDropWorld.lean) from every
  proxy, retaining the local copy wait and reader release. On a nonempty
  shard with at least two reader CTAs per rank, a prefix can submit all
  four transfers without delivering any. Rank 0's second reader passes
  its marker and reaches a ready-segment fault on an in-flight address.
  The signed semantics permits no read of that address at this point.

[Closed clients](../../../../tests/lean/dist/Tutorial06NativeGrid.lean)
exercise both deletions and a completing intact run on a 257 × 65 TMA
grid and a 2 × 3 flat grid. Both read back 10 in rank 3's final cell.
