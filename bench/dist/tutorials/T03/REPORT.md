# Tutorial 03 — inter-node allgather (`K3`, `K4`)

Tutorial 03 defines two push-based all-gather kernels over NVSHMEM symmetric memory: K3 (`all_gather_push_1d_kernel`, direct all-to-all push) and K4 (`all_gather_push_2d_kernel`, two-stage cross-node NBI push followed by intra-node relay). [Pinned tutorial](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/03-inter-node-allgather.py) · [Compiled bodies](Kernels.lean) · [Verbatim signature-wrapped kernels](SourceCases.lean) · [Source check](check_sources.py)

## Synchronization inventory

Line numbers refer to the unmodified pinned file (`47541ed88b9e47eff3140b65b2ab1fb96b635b2f80a2c786d3fda26f941f9311`). Primitive references (D2, E-NV8/12/16, A13, A14) refer to the [reviewed primitive sources](../../../../documents/dist/PrimitiveSources.md) and [PointerCasts.md](../../../../documents/dist/PointerCasts.md).

| Source | Kernel / phase | Operation, participants and actual scope | Verdict / notes |
| --- | --- | --- | --- |
| `T03:67-78` | K3 (`pid == rank`) | Waiting CTA: each thread `peer = thread_idx` with `peer < WORLD_SIZE` and `peer != rank` calls `libshmem_device.signal_wait_until(symm_flag + peer, NVSHMEM_CMP_EQ, signal_value)`, followed by CTA `__syncthreads()` (`T03:78`). | **Conditional coverage bound (I):** waits on peer `p` only if `p < num_threads` (default `num_warps=4` → 128 threads at `T03:100`, so `WORLD_SIZE > 128` skips waits for peers `≥ 128`). Uses NVSHMEM acquire semantics on `symm_flag[peer]` matching the peer's `putmem_signal_block` (E-NV8/12); `__syncthreads()` closes the SIMT waiting region (A14). |
| `T03:79-95` | K3 (`pid != rank`) | Sender CTAs (`WORLD_SIZE - 1` CTAs): whole-CTA `libshmem_device.putmem_signal_block` copies local `symm_ptr[rank * bytes_per_rank ..]` to remote `peer = pid` and sets remote `symm_flag[rank] = signal_value` (`NVSHMEM_SIGNAL_SET`). | **No device-edge issue found under E-NV8/12/16** for a single valid round (`WORLD_SIZE ≤ num_threads`, valid signal allocation): `putmem_signal_block` orders its own payload delivery before its signal update and executes collectively across the CTA (E-NV16). Signal pointer dtype is `int64`; `#898`/`#935` refuted a compile-time failure for this spelling ([PointerCasts.md](../../../../documents/dist/PointerCasts.md)). |
| `T03:134-147` | K4 (`peer_local_rank == local_rank`, `peer_rank != rank`) | Cross-node sender CTAs: whole-CTA `libshmem_device.putmem_signal_nbi_block` pushes local segment `rank` to remote PE `peer = (peer_node_id, local_rank)` and sets remote `symm_flag[rank] = signal_value`. | **Local-completion bound (I):** `nbi` returns before local source completion is guaranteed; in `perf_ag`'s benchmark loop (`T03:240-246`) no host write touches the rank's own source segment, so no source-reuse race arises in the pinned host loop (a caller that overwrites its own segment before remote completion would need an explicit completion). Remote payload-before-signal ordering follows E-NV8/12. |
| `T03:148-155` | K4 (`peer_rank == rank`) | Waiting CTA: each thread `thread_idx < WORLD_SIZE` with `thread_idx != rank` calls `libshmem_device.signal_wait_until(symm_flag + thread_idx, NVSHMEM_CMP_EQ, signal_value)`, followed by CTA `__syncthreads()` (`T03:155`). | **Conditional coverage bound (I):** launched with `num_warps=32` (1024 threads, `T03:190`), so `WORLD_SIZE > 1024` skips waits for peers `≥ 1024`. Same NVSHMEM acquire + A14 region exit as K3. |
| `T03:156-177` | K4 (`peer_local_rank != local_rank`) | Intra-node sender/relay CTAs: if `peer_node_id != node_id`, thread 0 executes `libshmem_device.signal_wait_until(symm_flag + segment, NVSHMEM_CMP_EQ, signal_value)` (`T03:161-166`), followed by CTA `__syncthreads()` (`T03:167`); all threads then execute `libshmem_device.putmem_signal_block` forwarding `segment = (peer_node_id, local_rank)` to intra-node `peer = (node_id, peer_local_rank)` with `symm_flag[segment] = signal_value` (`T03:169-177`). | **Whole-CTA + barrier obligation required for A13** (detailed below; coordinator note on `#153`). When `peer_node_id == node_id`, the CTA skips the wait and directly forwards local segment `rank` to intra-node `peer`. |
| `T03:203-220` | Host `perf_ag` (correctness call) | `torch.distributed.broadcast(ref_tensor, src=0)` (`T03:203`), local slice `ag_buffer[index_start:index_end].copy_(...)` (`T03:210`), then `_run_all_gather_triton()` (`T03:220`) with no intervening `nvshmem_barrier_all_on_stream`. | **No issue found on `ag_buffer` copy vs remote puts:** `T03:210` writes only the rank's own segment `[RANK]`, whereas every remote put in K3 and K4 writes the sender's segment (never the receiver's own segment); `nvshmem_create_tensor` (via `nvshmem_malloc`) is collective; flags are written only remotely and waits are `NVSHMEM_CMP_EQ`. However, see the uninitialized `symm_signals` finding at `T03:268-279` below. |
| `T03:240-246` | Host `perf_ag` (benchmark loop) | One `nvshmem_barrier_all_on_stream(torch.cuda.current_stream())` (`T03:240`), then `perf_func(_run_all_gather_triton, warmup_iters=5, iters=10)` alternating two buffer/signal slots (`ctx.signal_value % 2`) with no cross-round barrier. | **No issue found (double-buffer slot reuse):** a rank finishes kernel `u + 1` only after observing signal `u + 1` for every segment; each signal comes from the segment owner's kernel `u + 1` (forwarded via an intra-node relay in K4), which starts only after that owner's kernel `u` completes on its stream. Consequently no rank can enter kernel `u + 2` (reusing the slot of round `u`) while any peer is still in round `u`; the skew is at most one round and two slots cover it. The host performs its single reference copy and comparison on bank 0. The bank-1 timing calls use the existing owner bytes in bank 1 and receive no equivalent reference check. |
| `T03:268-279` | Host allocation | `symm_ag_buffer = nvshmem_create_tensor((2, nbytes), torch.int8)` (`T03:268`); `symm_signals = [nvshmem_create_tensor((1, ), NVSHMEM_SIGNAL_DTYPE) for _ in range(2)]` (`T03:276-278`). | **(1) Confirmed out-of-bounds defect (observed from source; also recorded in [GpuInterNodeRuns.md](../../../../documents/GpuInterNodeRuns.md)):** each signal buffer allocates **1** int64 word, whereas both K3 (`T03:73,91`) and K4 (`T03:143,151,163,173`) index `symm_flag + k` for every `0 ≤ k < WORLD_SIZE`. Any `WORLD_SIZE > 1` reads and writes past the end of `symm_signals[slot]`. **(2) Uninitialized signal words (I):** `T03:265` notes `nvshmem_create_tensor` wraps `nvshmem_malloc` (`nvshmem.core.tensor`), and [NVSHMEM 3.6.5 Memory Management](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/api/memory.html) documents zero initialization only for `nvshmem_calloc` ("The space is initialized to all bits zero."); the `nvshmem_malloc` description gives no initialization guarantee. Because `T03:276-278` never zero-initializes `symm_signals`, a first-round `NVSHMEM_CMP_EQ` wait can fire prematurely if an uninitialized word happens to equal `signal_value`. Fixed variant allocates `(WORLD_SIZE, )`, zero-initializes both signal buffers, and runs `nvshmem_barrier_all_on_stream(torch.cuda.current_stream())` before launching `perf_ag` (ordering every PE's flag zeroing before any peer's first remote put-signal, as in T02). |
| `T03:295-299` | Host cleanup | `nvshmem_free_tensor_sync` on `symm_ag_buffer`, `ctx.symm_signals[0]`, `ctx.symm_signals[1]`, then `finalize_distributed()`. | Standard synchronized teardown (same utility as T02). |

## K4 intra-node relay (`T03:156-177`): per-kernel whole-CTA argument and A13 barrier obligation

Coordinator follow-up on `#153` (from the `#845` review): under A13, the frontend projects K4's intra-node relay CTA (`peer_local_rank != local_rank`, `peer_node_id != node_id`) as a single CTA program emitting:
1. thread 0's `signal_wait_until(symm_flag + segment, NVSHMEM_CMP_EQ, signal_value)` (`actor = .thread c 0 0`),
2. the CTA phase barrier pair (`__syncthreads()` at `T03:167`),
3. the CTA's `putmem_signal_block` (`actor = .cta c`).

**Why a per-kernel argument and explicit barrier obligation are required for K4 under A13:**
- **Whole-CTA participation (observed from source):** Every branch condition enclosing `T03:167` and `T03:169-177` (`peer_local_rank == local_rank` at `T03:134`, `peer_node_id != node_id` at `T03:160`) depends solely on launch constants (`pid`, `rank`, `WORLD_SIZE`, `NNODES`), so all threads of CTA `c` follow the same outer branch and reach `__syncthreads()` (`T03:167`) and `putmem_signal_block` (`T03:169`) uniformly (satisfying E-NV16). The only lane-divergent guard is `if thread_idx == 0:` (`T03:161`), which encloses exclusively the scalar wait (`T03:162-166`) and reconverges before `__syncthreads()` (`T03:167`).
- **Barrier obligation (model limitation):** In the A13 single-CTA projection, program order already places the thread-0 wait before the CTA put even if `__syncthreads()` at `T03:167` were deleted; the model's program-order edge does not by itself prove that threads `1..num_threads-1` observed thread 0's wait. On hardware, threads `1..num_threads-1` can enter `putmem_signal_block` before thread 0's `signal_wait_until` completes unless `__syncthreads()` at `T03:167` synchronizes all threads of the CTA after thread 0's wait. Therefore, any future K4 proof (`#154`) that uses A13 must retain the source barrier obligation (checked syntactically by `#912`/`Segments.lean`'s thread-0 wait barrier check and explicitly witnessed in `k4_intranode_relay_emits_wait_barrier_put`). The owner settled the open question on 2026-12-01 (option (a′)): A13's registered reading covers a CTA emitting thread-0-actor events, with the front end checking the barrier (#860 / PR #872). Adding that coverage sentence to the A13 entry and listing K4 under its affected kernels is left to a separate registry change (sign package T03, question S5 (a)).

## Typed source and region boundary

[SourceCases.lean](SourceCases.lean) exposes both complete pinned bodies through `with_triton_signature`. The CTA and lane each receive the same ABI declarations. A load before the lane branch whose result supplies the lane's wait operand still fails the region-input check. K4's line 132 uses the declared int8 buffer's byte view. Its subsequent SHMEM transfers keep the base address and byte displacement separate at the layout callback. A self-cast of an int32 buffer is outside this rule.

[Kernels.lean](Kernels.lean) checks three event sequences from the public typed bodies with runtime scalar bindings. For four ranks and two-byte segments, K3 sends to rank 1, K4 initiates an NBI send to rank 2, and its intra-node relay waits on flag 2 before the CTA barrier and forwards bytes 4–5 to rank 1. These projections use a byte-range resolver requiring an explicit byte offset. The complete launch and wait scheduling obligations belong to [#154](https://github.com/VeriInfra-Lab/VeriTile-2/issues/154).

## Fixed variant (`03-inter-node-allgather-fixed.py`)

[03-inter-node-allgather-fixed.py](03-inter-node-allgather-fixed.py) keeps K3 and K4 byte-identical to the pinned source and applies two host-only repairs:
1. Changes `nvshmem_create_tensor((1, ), NVSHMEM_SIGNAL_DTYPE)` to `nvshmem_create_tensor((WORLD_SIZE, ), NVSHMEM_SIGNAL_DTYPE).zero_()` (`T03:277`), fixing the OOB allocation and zero-initializing both signal buffers.
2. Inserts `nvshmem_barrier_all_on_stream(torch.cuda.current_stream())` immediately after `ctx = AllGatherContext(...)` before calling `perf_ag`, ordering every PE's signal zero-initialization before any peer launches `putmem_signal_block` (as in T02).

The `WORLD_SIZE > num_threads` waiting-thread coverage bounds are documented above and left outside this minimal host repair; the single-round 4-rank × 2-byte full-grid device proofs below assume the repaired host's valid initialized signal arrays (`InitK3`/`InitK4`).

For four PEs the [initialization schedule](Proofs/HostInit.lean) gives each rank a stream proxy. Its local segment models the two host fills at their declared extent (four signed int64 words per bank, read through the NVSHMEM signal view). The four proxies issue the initial host barrier’s release ADDs and GE4 acquires and retire in 20 S4 choices. After three arrivals PE0 can park at GE4 and cannot fire. At completion all 32 signal words are zero and every other physical cell retains its initial value. The [public client](../../../../tests/lean/dist/T03Initialization.lean) starts with stale EQ11 values and payload sentinels, stages PE0’s two source bytes after the barrier, and exercises PE1’s K3 wait and delivery. The remaining K3/K4 CTAs, all schedules and later rounds are outside this initialization result. The [host test](check_host_banks.py) executes the repaired context construction and first K3 caller with recording bindings for two and four PEs. Native collective execution is outside that test.

## All sixteen K3 calls at the two-role cut

At four ranks and two bytes per rank, the [public client](../../../../tests/lean/dist/Tutorial03AllCalls.lean) follows PE0’s PID1 blocking send and PE1’s non-self lane-0 wait. It uses the complete quoted K3 body to extract both selected events at each of the sixteen host values, EQ11 through EQ26. On **every completed two-role schedule** the [memory theorem](Proofs/AllSchedules.lean) gives the two destination bytes, the matching signal, and the frame for every other physical cell. If the input flag differs from the expected count, `publication_before_poll` splits every returned history at the matching PE0 combined delivery and the subsequent PE1 EQ (unique per call in `launch q w`). The public client instantiates this order for EQ26 after arbitrary first-fifteen completed calls. Its pre-set flag control also checks that an EQ can fire on empty history when the input already matches. As a completed-schedule negative control (`unordered_completed_poll_before_delivery` in [AllSchedules.lean](Proofs/AllSchedules.lean), instantiated at EQ11 in `first_unordered_negative` and at post-15-call EQ26 in `last_unordered_negative` in [Tutorial03AllCalls.lean](../../../../tests/lean/dist/Tutorial03AllCalls.lean)), replacing the combined put-signal with a plain blocking `putmem` (no signal attached) plus a separate unordered `SET` admits a completed S4 schedule from a stale flag where PE1’s EQ fires at index 5 while the plain put is still pending and PE1’s destination bytes still hold their stale pre-put values (90 vs PE0’s 1, 2 at EQ11), strictly before plain delivery at index 6 (`PollBeforePlainDelivery`, `¬ PublicationBeforePoll`, `¬ PlainDeliveryBeforePoll`); attempting PE1’s post-EQ read before delivery cannot step in S4 (in-flight destination), and executing that read after delivery produces a signed `DataRace`. The two signed S7 coordinates use the owner bytes in the bank selected for that call.

The proof composes the sixteen calls sequentially, starting each call from the previous two-role run’s completed memory. The host has no barrier between timing calls (T03:240–246), and this sequential argument does not cover cross-PE overlap. The separate grid extension below covers two adjacent timed calls. In the fixture both destination banks initially contain 90. After all sixteen calls PE1’s selected bytes are 1, 2 in buf0 and −79, −79 in buf1. Its two flag slots retain 25 and 26. The untouched adjacent owner byte is 3. After arbitrary first-fifteen completions, the slot for the final call holds 24; that value cannot fire EQ26. A completed sequence exists, with an actual delivery followed by the peer EQ on each call. The recording Python test checks the real host’s one owner copy, one reference comparison and 15 timed calls. Earlier two-role, host-round, waiting-lane, and two-CTA relay foundations are archived in [Correct.lean](Correct.lean) (two-byte communication projection), [Tutorial03Publication.lean](../../../../tests/lean/dist/Tutorial03Publication.lean) (original put-split negative example), [HostSignals.lean](Proofs/HostSignals.lean) (first K3 host admission), [HostRounds.lean](Proofs/HostRounds.lean) and [Tutorial03HostRounds.lean](../../../../tests/lean/dist/Tutorial03HostRounds.lean) (epochs 11–13 repeated runs), [Waiting.lean](Proofs/Waiting.lean) (K3/K4 typed waiting lanes including K4 PE3 lane 1023), and [Relay.lean](Proofs/Relay.lean) / [Tutorial03Relay.lean](../../../../tests/lean/dist/Tutorial03Relay.lean) (two-CTA K4 relay run). The single-round 4-rank K3 and K4 CTA grids, global S7, all rank pairs, and arbitrary-prefix progress are proved below; arbitrary sizes and cross-PE overlap remain open.

## Joining the K3 waiting CTA

For four ranks and 128 threads, the [quoted K3 client](Proofs/WaitingCta.lean) reaches one A14 entry and the GE128 exit in each rank’s self CTA. It also extracts all 128 PE0/PID0 lane programs. Lanes 1, 2 and 3 each wait on their matching PE0 flag slot at EQ11. All 128 lanes contribute to the same private exit word.

The [signed scheduling client](../../../../tests/lean/dist/T03WaitingCta.lean) executes the extracted groups. Its fixture sets the three peer words to 11 and the shared entry and exit words to zero. It produces 261 issued events, including all three acquires. The parent cannot return after 127 lane arrivals and returns after the 128th. A schedule retires all 129 actors, and each actor’s complete source-derived event sequence occurs in every completed schedule of this launch. The [distributed client](../../../../tests/lean/dist/T03DistributedCta.lean) starts the same three flag slots at zero. It extracts the blocking put from each source PE’s PID0 CTA and delivers all three before running PE0’s waiting CTA. A single completed schedule retires all 132 actors. Its trace contains six sender events (three initiations and three completions) followed by the 261 waiting-CTA events. The client reads back distinct payload bytes 3–8 at PE0 and the final join count of 128. This is one feasible schedule for the PE0 destination at EQ11.

## Full 4-rank K3 grid and global S7

[K3Grid.lean](Proofs/K3Grid.lean) assembles the entire 4-rank K3 launch (`k3Launch numThreads reach w`) in one `Dist.Launch`: all 12 peer sender CTAs (`senderCta src dst`, `src ≠ dst`), all 4 waiting parent CTAs (`waitCta r`), and all `4 * numThreads` waiting lanes (`waitLane r t`) for any `4 ≤ numThreads` and either NVSHMEM visibility (`reach = .global` or `.ownRank`), parameterized by any signed `CellWrites`.

- **Source connection:** Machine-checked extraction (`#axiomsClean`) from the complete quoted K3 body `SourceCases.all_gather_push_1d_kernel "buf" "flag" 4` covers all 32/32 active actors at `numThreads = 4` (`source_k3_every_actor_4`: 12 senders, 4 waiting parents, 16 waiting lanes). At K3's pinned `numThreads = 128` (`num_warps = 4`, 528 actors in `k3Launch 128`), extraction covers 156/528 actors: all 12 senders (`source_k3_senders_128`), all 4 waiting parents (`source_k3_wait_parents_128`), lanes `0..3` (`t : Fin 4` only) on every rank (`source_k3_wait_lanes_128`), and PE0's lanes `4..127` via [WaitingCta.lean](Proofs/WaitingCta.lean) (`WaitingCta.source_lanes`); lanes `4..127` on PEs 1–3 are not extracted.
- **All-schedules safety, global S7, and progress:** From any valid initialized state `InitK3 init` (peer flags ≠ 11, A14 entry/exit words = 0; an abstract-cell precondition argued to correspond to the repaired host's post-initialization state, not machine-checked against `HostInit.lean`) and any signed 8-byte inputs `Inputs x init`, [K3Grid.lean](Proofs/K3Grid.lean) proves (`#axiomsClean`, `Trust assumptions: none`):
  - `k3_soundLaunch` (`SoundLaunch`), `k3_drf` (`DRF`), `k3_noFault` (no `Fault` on any reachable prefix);
  - `k3_all_completed` and `k3_implementsAll` (`ImplementsAll`): on **every** completed schedule, all 4 ranks hold all 4 segments (`Result x f.mem`, 32 signed S7 byte coordinates), all 12 peer flags equal 11, all 4 waiting CTAs complete (`entry = 1`, `exit = numThreads`), every cell outside `WrittenByK3` preserves `init.cell p`, and `K3GlobalHB` supplies a signed `HB` chain (via `ReadsFrom` + `SyncEdge`, zero `CountingEdge`s) from every sender delivery through the receiver peer lane's `EQ 11` and `threadExit` to the waiting CTA's `ctaExit`;
  - `k3_canCompleteFromEveryPrefix` (`CanCompleteFromEveryPrefix`, deadlock freedom from every reachable prefix) and `k3_completes` (`Completes`).
- **Concrete client:** [Tutorial03K3Grid.lean](../../../../tests/lean/dist/Tutorial03K3Grid.lean) instantiates 8 distinct signed bytes (`-128, -7, 42, 127, -1, 55, -42, 19`), stale remote sentinel `90`, untouched neighbor `byteAt 0 8 = 77`, and non-11 flags (`0` and stale `24`), proving `fixture_not_result`, `k3_grid_4_global`, `k3_grid_128_ownRank` (528 actors under `.ownRank`), and `k3_grid_concrete_readback` (all 32 byte coordinates, frame on `byteAt 0 8 = 77`, and PE2→PE0 delivery→EQ11→CTA-exit `HB`).

## Full 4-rank K4 grid and global S7

[K4Grid.lean](Proofs/K4Grid.lean) assembles the entire 4-rank (2 nodes × 2 local ranks: node 0 `{0, 1}`, node 1 `{2, 3}`) K4 launch (`k4Launch numThreads reach w`) in one `Dist.Launch`: all 4 cross-node NBI push CTAs (`nbiCta r`), all 4 intra-node direct blocking put CTAs (`directCta r`), all 4 intra-node relay CTAs (`relayCta r`, retaining thread 0's `EQ 11` wait on `signalAt r (otherNode r)`, the CTA `__syncthreads()` phase barrier on `relayPhase r` with roster `[relayCta r]`, and the CTA blocking put `k4RelayPut r`), all 4 waiting parent CTAs (`waitCta r`), and all `4 * numThreads` waiting lanes (`waitLane r t`) for any `4 ≤ numThreads` and either `.global` or `.ownRank`.

- **Source connection:** Machine-checked extraction (`#axiomsClean`) from the complete quoted K4 body `SourceCases.all_gather_push_2d_kernel "buf" "flag" 2 4` covers all 32/32 active actors at `numThreads = 4` (`source_k4_every_actor_4`: 4 cross-node NBI CTAs, 4 direct CTAs, 4 relay CTAs with each relay's `[thread-0 EQ11, phase arrive, phase wait, blocking put]` sequence via `collectEmissions`, 4 waiting parents, and 16 waiting lanes). At K4's pinned `numThreads = 1024` (`num_warps = 32`, 4112 actors in `k4Launch 1024`), extraction covers 33/4112 actors: all 16 CTAs (`source_k4_crossnode_1024`, `source_k4_direct_1024`, `source_k4_relay_1024`, `source_k4_wait_parents_1024`), lanes `0..3` (`t : Fin 4` only) on every rank (`source_k4_wait_lanes_1024`), and PE3 lane 1023 via [Waiting.lean](Proofs/Waiting.lean) (`Waiting.k4_high_lane`); the remaining high lanes (`4..1023` on PEs 0–2 and `4..1022` on PE3) are not extracted.
- **All-schedules safety, global S7, 2-hop relay HB, and progress:** From any valid initialized state `InitK4 init` and `Inputs x init`, [K4Grid.lean](Proofs/K4Grid.lean) proves (`#axiomsClean`, `Trust assumptions: none`):
  - `k4_soundLaunch` (`SoundLaunch`, including `nestedPath` for thread 0 within each relay CTA, `uniqueThreadPath`, and `RosterDiscipline` on all 4 relay `__syncthreads()` phase barriers);
  - `k4_drf` (`DRF`, including the plain write/read pair on each intermediate relay payload cell `byteAt r ((otherNode r)*2+b)` ordered via `iNbiDeliv → iRelayWait → iRelayInit` under both `.global` and `.ownRank`) and `k4_noFault` (no `Fault` on any reachable prefix, showing `k4RelayPut r`'s source is never in flight when initiated);
  - `k4_all_completed` and `k4_implementsAll` (`ImplementsAll`): on **every** completed schedule, all 4 ranks hold all 4 segments (`Result x f.mem`, including all four 2-hop relayed segments), all 12 peer flags equal 11, all 4 waiting CTAs complete (`entry = 1`, `exit = numThreads`), all 4 relay phase counters equal 1, every cell outside `WrittenByK4` preserves `init.cell p`, and `K4GlobalHB` witnesses both (a) issue→delivery→EQ11→lane-exit→CTA-exit `HB` for all 12 remote pairs and (b) the full 10-event 2-hop relay chain `iNbiInit < iNbiDeliv < iRelayWait < iRelayArr < iRelayBar < iRelayInit < iRelayDeliv < iRecvPoll < iRecvLexit < iRecvCexit` for every relay rank `r`, with Hop 1 `HB` on `byteAt r ((otherNode r)*2+b)` including an explicit `RoundEdge` on `relayPhase r` (`__syncthreads()`) joined at `iRelayInit` with Hop 2 `HB` on `byteAt (intraPeer r) ((otherNode r)*2+b)`;
  - `k4_canCompleteFromEveryPrefix` (`CanCompleteFromEveryPrefix`) and `k4_completes` (`Completes`).
- **Concrete client:** [Tutorial03K4Grid.lean](../../../../tests/lean/dist/Tutorial03K4Grid.lean) instantiates 8 distinct signed bytes (`-128, -9, 37, 127, -1, 64, -56, 23`), stale remote sentinel `88`, untouched neighbor `byteAt 1 8 = 61`, and non-11 flags (`0` and stale `30`), proving `fixture_not_result`, `k4_grid_4_global`, `k4_grid_1024_ownRank` (4112 actors under `.ownRank`), and `k4_grid_concrete_readback` (all 32 byte coordinates, frame on `byteAt 1 8 = 61`, and the 10-event 2-hop relay `HB` + `RoundEdge` chain for segment 2 via `PE2 → PE0 → PE1`).

### Explicit scope limits

**Signed** (K-T03.2, [#154](https://github.com/VeriInfra-Lab/VeriTile-2/issues/154), 2026-12-10): `k3_implementsAll`, `k3_completes`, `k3_canCompleteFromEveryPrefix`, `k4_implementsAll`, `k4_completes` and `k4_canCompleteFromEveryPrefix`, on the hand-written `k3Launch`/`k4Launch`. The source-extraction theorems, the other K3Grid/K4Grid theorems and the acceptance negative `unordered_completed_poll_before_delivery` are not signed rows. The limits below are retained limitations of the signed rows; arbitrary sizes and cross-PE round overlap are deferred to [#1433](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1433).

- **Geometry and round structure:** `K3Grid` and `K4Grid` prove a single round (`signal_value = 11`) on the 4-rank (2 nodes × 2 local ranks for K4), 2-byte-per-rank (`int8`, no floating-point claim) geometry starting from `InitK3`/`InitK4`. Arbitrary `WORLD_SIZE`, arbitrary `bytes_per_rank`, and concurrent cross-PE overlap of adjacent rounds in the 16-call double-buffered host loop (`T03:240-246`) remain outside these single-round full-grid theorems.
- **Waiting-thread bound:** Both proofs require `4 ≤ numThreads` (the 4-rank instance of the general `WORLD_SIZE ≤ num_threads` coverage bound noted above).
- **Host repair dependency and abstract-cell precondition:** `InitK3` and `InitK4` are premises on the abstract `flag` / `buf` cells (`signalAt rank owner = ⟨.global rank, "flag", owner⟩` read as `.nat`, and `byteAt … "buf"`). The composition with the host's physical signed signal words (bank/slot layout in [HostInit.lean](Proofs/HostInit.lean)) is not machine-checked (`K3Grid` and `K4Grid` do not import `HostInit`). Applying these theorems to the repaired host in `03-inter-node-allgather-fixed.py` (rather than the unmodified pinned host's `(1,)` OOB / uninitialized `symm_signals` allocation at `T03:277`) is therefore argued, not proved.
- **K4 A13 projection and NBI local-completion note:** `K4Grid` retains the source `__syncthreads()` phase barrier (`relayPhase r`) and witnesses its `RoundEdge` on every relay CTA, while remaining subject to the A13 CTA/thread-0 projection scope documented above and the `putmem_signal_nbi_block` local-completion bound (no concurrent overwrite of a rank's own segment).

## Adjacent timed calls on the K3 and K4 grids

[Unsigned extension #1433](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1433).
The [grid](Proofs/HostOverlapLaunch.lean) uses `n` nodes, `l` local ranks,
`W = n*l` and any byte width. It models the first one or two **timed**
calls (SET12 on flag0 with buf1, then SET13 on flag1 with buf0).
One sender CTA issues each packet and one parent CTA per PE joins its
waiting lanes. K4 includes the NBI first hop and the relay's thread-zero
wait, singleton phase and blocking put. The local stream counter counts
the parent and the W−1 issuers. A PE can start its next call without
waiting for other PEs or for delivery of all its outgoing packets.
The call offset in a logical PID separates the two incarnations of a CTA.

### Proposed signature for the extension

In `VeriTile.Bench.T03.RoundOrder.Grid`, the three candidate declarations
in [HostOverlapResult.lean](Proofs/HostOverlapResult.lean) each quantify
over K3 (`k4 = false`) and K4 (`k4 = true`), either reach and any
`CellWrites`. None replaces a signed #154 declaration.

| Declaration | Claim |
| --- | --- |
| `grid_implementsAll` | The launch is sound, race-free and fault-free on every reachable prefix. Every completion gives the S7 all-gather value of every signed byte in every call, including the local slice. |
| `grid_completes` | There is a race-free complete run. |
| `grid_canCompleteFromEveryPrefix` | Every finite prefix admits a finite completing extension. This gives no fairness or bound on scheduling time. |

All three require at most two calls, `W ≤ threads`, [zeroed control
markers](Proofs/HostOverlapMarkers.lean) and [readable old signal
words](Proofs/HostOverlapStop.lean) unequal to their own call's count.
`grid_prefixes` uses coverage for closure of the projected communication
actions. The byte result additionally requires [Sources](Proofs/HostPacketValues.lean),
the owner's input slice already present at each selected physical bank.
NBI source stability follows within this grid. There is no concurrent
host writer. The model does not derive the initial state from host
allocation, prove address arithmetic for arbitrary machine integers,
or model data overwrite after the grid. The launch is hand-built.
The local stream words, CTA handoff and singleton phase are explicit
model choices. The source comparisons below check selected paths,
without a general lowering or SIMT correspondence theorem.

### Evidence and boundaries

- [overlap](Proofs/HostOverlapWitness.lean) delays the
  initial poll lane of any ordered pair, including a K4 second hop.
  Both publications have occurred with distinct readable words 12 and
  13 before the old poll fires. A continuation fires it and completes.
  With one signal bank, [the earlier two-PE control](../../../../tests/lean/dist/T03OverlapSigned.lean)
  shows SET13 disabling the delayed EQ12.
- [T03HostDomain](../../../../tests/lean/dist/T03HostDomain.lean) exercises
  three bytes on 2 × 2 and 1 × 3 grids at 128 K3 and 1024 K4 threads.
  It compares selected signature-wrapped senders and poll lanes with
  their scripts, checks all peer waits in completed runs and exhibits
  the PE 0 → 2 → 3 relay with −109 and 19 readable before the old poll.
- **Waiting-thread finding.** [off_roster](../../../../tests/lean/dist/T03Overlap.lean)
  extracts an actual send from PE 128 (K3, W = 129) or PE 1024 (K4,
  W = 1025) to PE 0, which lacks a matching lane. This is a coverage
  failure. [#1643](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1643)
  tracks the source repair.
- **Third-call limit ([#1648](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1648)).**
  The positive result covers at most two timed calls. At `.ownRank`,
  [`reuse_race`](Proofs/HostRaceReuse.lean#L185) gives a write race
  if deliveries in two distinct calls on the same remote route write
  the same byte in a reused payload bank.
  Ordering for a reused byte cannot return from the destination to its
  issuer. With positive width and a remote route, any completion of
  three or more calls would include both writes. Consequently
  [`reuse_not_completes`](Proofs/HostRaceReuse.lean#L207) rules out
  a race-free complete run. [T03HostReuse](../../../../tests/lean/dist/T03HostReuse.lean)
  checks buf1 offsets 0–3 at PE 1 for SET12 and SET14 in both kernels.
  This does not exhibit a three-call run, decide the `.global` case,
  or establish a hardware race.
  A possible follow-up would check a concrete three-call prefix with
  both deliveries. A protocol repair would need to order reuse after
  consumption, for example by acknowledging each reused byte back to
  its next issuer, including the K4 relay. Neither is proved here.

## Polling repair for wider worlds (#1643)

The [chunked variant](03-inter-node-allgather-chunked.py) derives from
the fixed wrapper above. The [#1433 finding](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1433)
still applies to that wrapper. In its self CTA one thread polls at most
one peer. At W = 129 for K3 or 1,025 for K4, PE 0 receives a publication
for which no lane polls.

The repair sets four warps explicitly for K3 and retains 32 for K4.
With T = 128 or 1,024 threads, every self-CTA lane executes ceil(W/T)
iterations. Lane t in chunk j polls jT + t when in range and distinct
from its own rank. Each poll uses the original EQ, signal bank and count.
Every lane has one final CTA join after the loop. Senders and K4 relay
waits are unchanged.

[unique_poll](Proofs/ChunkedPolling.lean) proves unique coverage of the
source segment of every ordered pair at any positive thread count using
the quotient and remainder. [valid](Proofs/ChunkedPolling.lean) excludes
self and padding. The [Lean client](../../../../tests/lean/dist/T03ChunkedPolling.lean)
pairs the original off-roster results with the new second chunk.
The [CPU replay](test_chunked_polling.py) checks the source delta and
calls both wrappers with recording primitives. On the 5 × 205 grid it
checks the send from PE 1,024 through PE 204 to PE 0 and the poll for
segment 1,024.

Coverage uses natural-number indices. The replay uses four bytes per
rank and records calls without simulating completion. It does not run the
fixed-size benchmark, JIT or GPU. No S4 lowering, liveness, payload result
or signed claim is extended to this variant. The adjacent-call results
above retain W ≤ threads.

## Mechanized findings for `(1,)` signal allocation (N1) and under-threaded waiting CTAs (N5)

[HostFindings.lean](Proofs/HostFindings.lean) and its zero-`open private` client [T03HostFindings.lean](../../../../tests/lean/dist/T03HostFindings.lean) prove two `model counterexample` (1b) findings in the Lean model of the pinned T03 K3/K4 source (`#axiomsClean`, `Trust assumptions: none`; unsigned, no signed T03 rows modified); these are model-level results and not hardware observations.

- **N1 — `model counterexample` (1b): Host `(1,)` signal buffer OOB (`T03:277`; depends on no registered reading — address/allocation bound only, no scope reading needed):** models the pinned host allocation via the hand-bound constant `hostSignalAllocWords = 1` (`8` bytes for one `int64` word) against the signal accesses emitted by K3 and K4 through `VeriTile.Dist.Frontend.TritonExt.PointerCasts.project` (in the style of `k15_host_n_word_allocation_oob`; classed 1b because the host allocation size is hand-bound rather than extracted from Python by the front end).
  - **Source connection (verbatim `SourceCases` bodies):** `t03_source_host_signal_oob` proves that the verbatim `SourceCases` K3 and K4 bodies at `WORLD_SIZE = 2` (and `4`, including K4's cross-node NBI put and intra-node relay wait/put) emit `symm_flag[peer]` accesses at word index `peer ≥ 1 = hostSignalAllocWords` whose checked projection returns `.error` under the 1-word host allocation, while the repaired `(WORLD_SIZE,)` allocation returns `.ok`.
  - **Model launches (1b):** `t03_grid_host_signal_oob` proves for every `WORLD_SIZE ≥ 2` and every complete run of the hand-written `RoundOrder.Grid.launch` (both K3 and K4) that the run executes an OOB signal access (`peer ≥ 1`, failing checked projection under 1 word and passing under `WORLD_SIZE` words), paired with an explicit non-vacuous completing witness (`t03_grid_host_signal_oob_witness`, `WORLD_SIZE = 2`). `k3_host_signal_oob` and `k4_host_signal_oob` prove the same all-completions OOB + positive-contrast + non-vacuity result on the signed 4-rank launches `K3Grid.k3Launch` and `K4Grid.k4Launch` (including K4's relay wait and put on `flag[2]`).
- **N5 — `model counterexample` (1b): Under-threaded waiting CTA (`WORLD_SIZE > threads`; depends on no registered reading — lane-coverage and double-buffering protocol property on `RoundOrder.Grid.launch`):** extends `#1643`'s arithmetic coverage bound (`wait_coverage_iff` / `T03Overlap.off_roster`) to execution in the hand-written `RoundOrder.Grid.launch` model (both K3 and K4, zero new `reach :=` launch literals). The violating runs below are exhibited on the **scaled-down launch `WORLD_SIZE = 3, threads = 2`** (whereas the pinned kernels launch `128` threads for K3 via Triton's default 4 warps (`T03:99–107`) and `1024` threads for K4 via `num_warps=32` (`T03:190`), so reaching the pinned failure requires `WORLD_SIZE ≥ 129` for K3 or `≥ 1025` for K4, at which scale only the coverage bound `T03Overlap.off_roster` is proved, not a run).
  - **Source connection (verbatim `SourceCases` bodies):** `t03_source_underthreaded_pe0` shows at `WORLD_SIZE = 3, threads = 2` that the verbatim `SourceCases` bodies emit PE 2's send of `flag[2]` to PE 0 while PE 0's launched waiting lanes (`0` and `1`) never poll `flag[2]` (paired in [T03HostFindings.lean](../../../../tests/lean/dist/T03HostFindings.lean) with `T03Overlap.off_roster` at `129/128` for K3 and `1025/1024` for K4).
  - **N5a (1b, single-round stale early return at PE 0 on scaled-down `WORLD_SIZE = 3, threads = 2`):** Because PE 0's self CTA skips peers `≥ threads` (`T03:67-78`, `T03:148-155`), PE 0 does not deadlock in 1 round in the model; instead `t03_underthreaded_pe0_early_return` exhibits a complete 1-round run of `RoundOrder.Grid.launch` (`WORLD_SIZE = 3, threads = 2`) where PE 0 returns early with stale pre-kernel data in PE 2's slice, violating `RoundOrder.Grid.Result 1 x f`.
  - **N5b (1b, double-buffered permanent stuck run & `¬ CanCompleteFromEveryPrefix` on scaled-down `WORLD_SIZE = 3, threads = 2`):** In 3 double-buffered rounds (`rounds = 3`, `WORLD_SIZE = 3, threads = 2`) on `RoundOrder.Grid.launch`, because PE 0 and PE 1 retire Calls 0 and 1 without waiting for PE 2, PE 0 laps PE 2 by two calls and writes Call 2's `SET 14` onto PE 2's `flag0[0]` slot while PE 2's Call 0 waiting lane 0 is parked at `EQ 12`. `t03_underthreaded_doublebuf_stuck` constructs this reachable stuck prefix `g` and proves that on every continuation from `g`, PE 2's Call 0 lane 0 can never step (`¬ step L g' (.agent lane0) u`) and no continuation completes (`¬ Complete g'`), yielding `t03_underthreaded_not_canCompleteFromEveryPrefix` (`¬ CanCompleteFromEveryPrefix`) for both K3 and K4.
  - **N5c (positive contrast):** `t03_covered_threads_positive` contrasts `threads = 3 ≥ WORLD_SIZE = 3` (2 double-buffered calls), recovering `ImplementsAll`, `CanCompleteFromEveryPrefix`, `Completes`, and verifying PE 0 polls PE 2 on every complete run.

## Reproduction and scope

From the repository root run:

```bash
python3 -B bench/dist/tutorials/T03/check_sources.py
python3 -B bench/dist/tutorials/T03/check_host_banks.py
python3 -B bench/dist/tutorials/T03/test_chunked_polling.py
lake build tests.lean.dist.T03ChunkedPolling
lake build bench.dist.tutorials.T03.Proofs.HostFindings tests.lean.dist.T03HostFindings
lake build bench.dist.tutorials.T03.Kernels tests.lean.dist.T03Initialization tests.lean.dist.Tutorial03AllCalls tests.lean.dist.T03WaitingCta tests.lean.dist.T03DistributedCta bench.dist.tutorials.T03.Proofs.K3Grid tests.lean.dist.Tutorial03K3Grid bench.dist.tutorials.T03.Proofs.K4Grid tests.lean.dist.Tutorial03K4Grid
lake build tests.lean.dist.T03HostDomain tests.lean.dist.T03HostReuse
python3 -B scripts/check_docs.py
```

`check_sources.py` verifies the pinned SHA-256, both verbatim bodies and signatures, both existing bare-body ASTs, the four-operand cast-inlining derivation, and the exact repaired host delta. It elaborates both original typed roots and checks that CTA data sent into a lane and a wide-pointer self-cast receive their specific diagnostics. Single-round 4-rank × 2-byte full-grid K3 and K4 correctness is proved in [K3Grid.lean](Proofs/K3Grid.lean) and [K4Grid.lean](Proofs/K4Grid.lean); arbitrary sizes and concurrent multi-round overlap remain outside scope ([#154](https://github.com/VeriInfra-Lab/VeriTile-2/issues/154)).

## Reader side of `signal_wait_until` (decision D9)

The signed rows `k3_implementsAll`, `k4_implementsAll` and `k4_completes` order the delivered payload before the wait's return and the end of the waiting CTA (`k3_implementsAll`, `k4_implementsAll`) or before the relay read after the wait (`k4_completes`). That order is decision D9 of [PrimitiveSources.md](../../../../documents/dist/PrimitiveSources.md), section 6 (owner, 2026-12-14; census [#1583](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1583)): the NVSHMEM 3.6.5 documentation does not name `signal_wait_until` in its Data Consistency passage, and D9 reads it as a wait call there. D9 is not a named assumption, so the trust prints do not show it; they are pinned in [SignalWaitD9Trust.lean](../../../../tests/lean/dist/SignalWaitD9Trust.lean). The installed NVSHMEM implementation was not checked (PrimitiveSources.md, section 10, item 3).
