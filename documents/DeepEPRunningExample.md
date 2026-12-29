# DeepEP running example (material for the paper)

Status: working material for owner list 83 item 7, written 2026-12-25 against `fork/main` `d20bb43da` and the candidate heads listed in section 6, read at 12-25 08:11 UTC (revised after the fact review in PR #2924, comment 8060598900). It is not a claim. Nothing here is signed: no FrozenStatements row, ledger result value or limits-table state changes with this file. It is updated when the end-to-end theorem of [#2600](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2600) lands on the generated launches (#2597).

Vocabulary:

- "Bug" is used only for a finding classified as `model counterexample` or `observed failure` under [#1709](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1709). No DeepEP finding has either class today, so below "bug" appears only to say that no DeepEP finding is one. Every other problem is a "candidate", except the one counted `undocumented reliance` (K23 `DD:70`), which is named by its class.
- "Hand model" is a hand-written S4 launch in Lean.
- "Generated launch" is the per-thread launch that the TileScale front end builds from the quoted source (#2804, #2597).
- "Unsigned" means a theorem in the repository that no FrozenStatements row pins.

Source abbreviations follow [EventControlFlow.md](dist/EventControlFlow.md) section 2. All are pinned at TileScale `9ba8a605d347f600a95d0275e2639cb00122c084` (branch `wt/deepep-internode`):

| Abbreviation | Full path at the pin | Vendored, byte-identical copy |
| --- | --- | --- |
| DL | `examples/distributed/deepseek_deepep/intranode/get_dispatch_layout.py` | [get_dispatch_layout.py](../bench/tilelang/deepep_v1/intranode/get_dispatch_layout.py) |
| DD | `examples/distributed/deepseek_deepep/intranode/dispatch.py` | [dispatch.py](../bench/tilelang/deepep_v1/intranode/dispatch.py) |
| DC | `examples/distributed/deepseek_deepep/intranode/combine.py` | [combine.py](../bench/tilelang/deepep_v1/intranode/combine.py) |
| DB | `examples/distributed/deepseek_deepep/buffer.py` | not vendored |

The three vendored files have the SHA-256 values of the `original` entry of [source-sha256.json](../experiments/interp_gpu/deepep_v1/source-sha256.json): `dfc27ef2…`, `39d35f64…` and `3b8c8125…`. This was rechecked for this file.

## 1. Chain (item a)

```text
            topk_idx
               |
  K22  get_dispatch_layout_main           DL:78-153   (host call DL:50-56)
               |  num_tokens_per_rank, num_tokens_per_expert, is_token_in_rank
       +-------+---------------------------------------------+
       | first call                                          | cached call (handle of the first)
  K23  notify_dispatch_main  DD:37-119 (host DD:167)    K24  cached_notify_dispatch_main  DD:192-209 (host DD:230)
       |  rank/channel prefix matrices, cleared             |  four channel tensors cleared
       |  channel_{start,end}_offset, channel_{head,tail}   |
  K25  dispatch_main  DD:270-515 (host DD:857)          K26  cached_dispatch_main  DD:547-746 (host DD:894)
       |  recv_x, recv_src_idx, recv_topk_*, send_head      |  recv_x, recv_src_idx
       +-------------------------+---------------------------+
                                 |
  expert  (no kernel in the port; a parameter of the theorem; GPU harness: harness.py:113)
                                 |
  K27  cached_notify_combine_main   DC:25-70   (host DC:87)
                                 |  channel_{head,tail}_idx cleared, send_head rewritten
  K28  combine_main                  DC:120-351 (host DC:397)
                                 |
                        combined_x, combined_topk_weights
```

| Step | Kernel (pinned name) | Kernel lines | Host launch | Grid and block (source) |
| --- | --- | --- | --- | --- |
| K22 | `get_dispatch_layout_main` | DL:78–153 | DL:50–56 | `num_sms` blocks, 256 threads (DL:84) |
| K23 | `notify_dispatch_main` | DD:37–119 | DD:152, DD:167 | `num_ranks + 1` blocks, 128 threads (DD:55) |
| K24 | `cached_notify_dispatch_main` | DD:192–209 | DD:227, DD:230 | 1 block, 128 threads (DD:200) |
| K25 | `dispatch_main` | DD:270–515 | DD:845, DD:857 | `num_sms` blocks, 768 threads (DD:300) |
| K26 | `cached_dispatch_main` | DD:547–746 | DD:883, DD:894 | as K25 (DD:571) |
| expert | none | none | none | Lean: the parameter `expert` / `expertFn`; GPU: `returned = recv_x * scale[rank]` ([harness.py](../experiments/interp_gpu/deepep_v1/harness.py) line 113) |
| K27 | `cached_notify_combine_main` | DC:25–70 | DC:84, DC:87 | `num_channels + 1` blocks, `max(128, 32 * num_ranks)` threads (DC:32) |
| K28 | `combine_main` | DC:120–351 | DC:386, DC:397 | `num_sms` blocks, 768 threads (DC:141) |

The interface table of #2600 (owner list 83 item 6) lists, for each arrow, what the previous conclusion gives and what the next premise needs. It is [#2600 comment 8059652563](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2600#issuecomment-8059652563) (07:23 UTC, links L0–L8). Its "Match now" column is summarized in section 6.

## 2. The kernels (item b)

For each kernel the table gives the following:

- the quoted Lean reference (the quotation term);
- the generated launch;
- the hand model and its specification;
- the theorem names;
- one plain-English sentence.

Main-branch files are linked. Files that exist only on a candidate branch are named with their PR.

### K22 `get_dispatch_layout_main`

```python
# DL:95-108
if expert_begin_idx < expert_end_idx:
    for i in T.serial(tx, num_tokens, threads):
        for j in T.serial(num_topk):
            expert_idx = T.alloc_var("int32")
            expert_idx = topk_idx[i, j]
            if expert_begin_idx <= expert_idx and expert_idx < expert_end_idx:
                tokens_per_expert_per_thread[tx, expert_idx - expert_begin_idx] += 1

    if expert_begin_idx + tx < expert_end_idx:
        sum = T.alloc_var("int32")
        sum = 0
        for i in T.serial(threads):
            sum += tokens_per_expert_per_thread[i, tx]
        num_tokens_per_expert[expert_begin_idx + tx] = sum
```

| Item | Value |
| --- | --- |
| Quotation term | `VeriTile.Bench.References.GetDispatchLayout.program` ([GetDispatchLayout.lean](../bench/tilelang/deepep_v1/intranode/References/GetDispatchLayout.lean) line 11). It quotes the unpatched source and contains no `T.sync_threads` (`k22_quoted_reference_no_explicit_sync_threads`). |
| Generated launch | `genLaunch` / `genLaunchC` in `bench/tilelang/deepep_v1/GeneratedLayoutLaunch.lean` (#2833, head `0fca32c93`). It is `Nested.threadLaunchAtCells` on `genProgram cfg`, the quoted program with the F12 insertion of the two DL-85 barriers. `genLaunchC` adds the clear barrier between DL:120 and DL:143 (the named premise `RankClearBarrier`). DRF ingredients are in `GeneratedK22Drf.lean` (#2915, head `5947bb733`). |
| Hand model | `k22Launch L rank cfg` ([GetDispatchLayoutContract.lean](../bench/tilelang/deepep_v1/GetDispatchLayoutContract.lean)); concurrent all-rank form `k22MultiRankLaunch` ([EndToEndMultiChannelChain.lean](../bench/tilelang/deepep_v1_combine/EndToEndMultiChannelChain.lean)) |
| Specification | `K22LayoutPost L rank σ₀`: the exact `num_tokens_per_expert`, `num_tokens_per_rank` and `is_token_in_rank`. |
| Theorems (hand model, main, unsigned) | `k22_correct` (line 6052), `k22_correct_for_dispatchParams` (line 6076); controls `neg_k22_droppedExpertBarrier_not_drf` (line 6285), `neg_k22_droppedRankBarrier_not_drf` (line 6961). Multi-rank: `k22MultiRank_correct` (EndToEndMultiChannelChain.lean line 2053). |
| Theorems (generated, candidate) | `genLaunch_start`, `genLaunchC_start`, `genK22_dl95_splice`, `genK22_dl118_splice`, `genK22_rankClear_beforeBarrier`, `genK22C_rank_barrier_events`, `genK22C_rankSeg`, and the start check `genK22_lowHead3_ok` (GeneratedLayoutLaunch.lean line 6206 at `0fca32c93`, with `genK22_dl88_ok` and `genK22_dl128_ok`): on the lowered start body every thread runs through `DL:88`. The head as stated, with the unlowered `T.get_thread_binding()`, is refused (`genK22_txStmt_refused`, `genK22C_head_refused`, lines 5977 and 5987), so the run-level and DRF results are vacuous until that head is restated on the lowered body. `DL:88` admission comes from #2922 (open, merged into this branch). `GenK22Correct` is stated, not proved (#2833). DRF: `genK22C_rankSeg_disjoint`, `K22RankRound.hb` and `genK22C_rankRound_noRace` (#2915). |
| In plain English | Under the compiler-inserted CTA barriers, every rank's layout kernel writes exactly the per-expert counts, the per-rank counts and the token-to-rank mask of its `topk_idx`, with no data race, on every schedule. |

### K23 `notify_dispatch_main`

```python
# DD:59-70
if bx == 0:
    # Barrier first
    T.sync_blocks(barrier_signal)

    # `per_rank_buffer[rank][i, j]` means the number of tokens from rank i to rank j
    # `per_expert_buffer[rank][i, j]` means the number of tokens from rank i to local expert j
    if tx < num_ranks:
        T.st(per_rank_buffer[rank, tx], num_tokens_per_rank[tx], dst_pe=tx)
        for i in T.serial(num_local_experts):
            T.st(per_expert_buffer[rank, i], num_tokens_per_expert[tx * num_local_experts + i], dst_pe=tx)

    T.barrier_blocks(barrier_signal)
```

| Item | Value |
| --- | --- |
| Quotation term | Repaired: `References.NotifyDispatchPatched.programP1` ([NotifyDispatchPatched.lean](../bench/tilelang/deepep_v1/intranode/References/NotifyDispatchPatched.lean) line 140, rewrite P1). Unpatched: [NotifyDispatch.lean](../bench/tilelang/deepep_v1/intranode/References/NotifyDispatch.lean), which stops at the scalar `rank: T.int32` (DL-150). |
| Generated launch | `genK23Launch` and the wrapper `k23WrapLaunch` in `bench/tilelang/deepep_v1/GeneratedK23Launch.lean` (#2918, head `787dd8f9f`), with P1′ (`rank = T.get_rank()`, DL-166) applied at the launch. |
| Hand model | `repairedK23Launch numRanks numTokens R repairedNotifyVariant` ([NotifyRepairContract.lean](../bench/tilelang/deepep_v1/NotifyRepairContract.lean)); multi-channel `repairedExtK23Launch` ([EndToEndMultiChannelChain.lean](../bench/tilelang/deepep_v1_combine/EndToEndMultiChannelChain.lean)) |
| Specification | `AfterNotifyDispatchState numRanks numTokens R`: the prefix matrices, the receive counters and the four cleared channel tensors. |
| Theorems (hand model, main, unsigned) | `repairedK23_correct` (line 3813); control `neg_k23_droppedExitAcquire_not_drf` (line 3834). Multi-channel: `repairedExtK23_drf` (line 3312), `repairedExtK23_implementsAll` (line 4693), `neg_extK23_droppedExitAcquire_not_drf` (line 4740). |
| Theorems (generated, candidate) | `genK23_program`, `genK23_start`, `genK23_uniform`, `genK23_localNext`, `genK23_pidLength`, `k23Wrap_soundLaunch`, `k23Wrap_implementsAll`. All wrapper theorems are vacuous until the #2804 K23 steps land: `genK23_start_stuck` and `genK23_initial_fault` show that `DD:57` is refused in every CTA. |
| In plain English | With an acquire after each `barrier_blocks` exit, the notify kernel leaves every rank with the correct rank and expert prefix sums and cleared channel queues, with no data race. The hand model with a plain exit at `DD:70` has a data race (a negative control, `neg_k23_droppedExitAcquire_not_drf`); K23's own GPU geometry showed 0 stale reads (#2204). |

### K24 `cached_notify_dispatch_main`

```python
# DD:200-208
with T.Kernel(1, threads=128):
    T.sync_blocks(barrier_signal)

    T.clear(channel_start_offset)
    T.clear(channel_end_offset)
    T.clear(channel_head_idx)
    T.clear(channel_tail_idx)

    T.barrier_blocks(barrier_signal)
```

| Item | Value |
| --- | --- |
| Quotation term | Repaired: `References.CachedNotifyDispatchPatched.program` ([CachedNotifyDispatchPatched.lean](../bench/tilelang/deepep_v1/intranode/References/CachedNotifyDispatchPatched.lean) line 62). Unpatched: `References.CachedNotifyDispatch.program` ([CachedNotifyDispatch.lean](../bench/tilelang/deepep_v1/intranode/References/CachedNotifyDispatch.lean) line 11). |
| Generated launch | `genK24PLaunch` (patched) and `genK24Launch` (unpatched) in `GeneratedK24Patched.lean` and `GeneratedK24Launch.lean`. The wrapper `k24WrapLaunch` is in `GeneratedK24Sim.lean` (#2834, head `6d4ec26cc`). |
| Hand model | `repairedK24Launch numRanks repairedNotifyVariant` ([NotifyRepairContract.lean](../bench/tilelang/deepep_v1/NotifyRepairContract.lean)); multi-channel `repairedExtK24Launch` |
| Specification | Hand: `AfterNotifyCachedDispatchState … ∧ AfterNotifyCachedDispatchFrame numRanks σ`. Generated candidate: `AfterNotifyCachedDispatchFrame N σ (ctrlNat N f.mem) ∧ K24ExtraCleared C N f.mem`. **Read through `ctrlNat`**: the control words are compared after the map `ctrlNat`, which turns the int32 zero into `.nat 0`. The companion `k24_wrap_claim_upToZero` (GeneratedK24Sim.lean line 9082, proved from `k24_wrap_claim` with the same premises) states the memory directly; which of the two posts is signed is an open owner decision (interface table gap 1). |
| Theorems (hand model, main, unsigned) | `repairedK24_correct` (line 5449); control `neg_k24_droppedExitAcquire_not_drf` (line 5501); `repairedExtK24_drf`, `repairedExtK24_implementsAll`. |
| Theorems (generated, candidate) | `k24_wrap_claim` (proposed row, fingerprint `6fc0f10b…`) and `k24Gen_to_wrap_sim` (`4fb2c8b5…`); `genK24P_drf`, `genK24P_completes`, `genK24P_frame`, `k24_wrap_claim_witness`. Premises: `K24SignalSymm`, `K24GridRank`, `K24Roster`, `NumRanksCells` (draft rows DL-168 to DL-171), and `K24CounterInit`, `K24WordInitCounting`, `K24WordInitBound` (DL-167). |
| In plain English | Every run of the wrapper `k24WrapLaunch` of the cached-notify generated launch (all 128 threads of every rank, `N ≤ 128`) is race-free and fault-free; every complete run leaves the four channel tensors cleared when read through `ctrlNat`; and some run completes (`Completes`; `CanCompleteFromEveryPrefix` is not proved). Generated runs map to wrapper runs by `k24Gen_to_wrap_sim`. This holds under seven named premises on its environment and start state. |

### K25 `dispatch_main`

```python
# DD:451-461 (receiver) and DD:509-511
while num_tokens_to_recv > 0:
    while recv_thread_id_in_rank == 0:
        T.ld(channel_tail_idx[responsible_channel, responsible_rank], cached_channel_tail_idx, sem="acquire", scope="sys")

        # read to copy
        if cached_channel_head_idx != cached_channel_tail_idx:
            shared_channel_tail_idx[responsible_rank] = cached_channel_tail_idx
            break

    # sync queue tail
    T.sync_threads(responsible_rank, num_threads_per_rank)
    ...
    T.sync_threads(responsible_rank, num_threads_per_rank)
    if recv_warp_id_in_rank == num_warps_per_rank - 1 and T.shuffle_elect(32):
        T.st(channel_head_idx[responsible_channel, responsible_rank], cached_channel_head_idx, scope="sys", sem="relaxed")
```

| Item | Value |
| --- | --- |
| Quotation term | Repaired: `References.DispatchPatched.programP1P2` ([DispatchPatched.lean](../bench/tilelang/deepep_v1/intranode/References/DispatchPatched.lean) line 211, rewrites P1 and P2). Unpatched: `NcAdmission.k25Original` ([NcAdmission.lean](../bench/tilelang/deepep_v1/intranode/NcAdmission.lean) line 65). |
| Generated launch | None yet. #2916 (head `72c218a96`) has candidate theorems, pending #3031, for the token loops `DD:332` and `DD:343` and the rewrite into the executor's counter form: `k25_outer_progress`, `k25_outer_counting` and `k25_to_rewritten` (to `k25Rewritten`). The receiver loop `DD:451` has candidate preparation, pending #3031, in `TokenLoopReceiver.lean` (`tail_ahead`, `k25_single_writer`) and `TokenLoopReceiverRound.lean` (`k25_recv_progress`, `k26_recv_progress`). |
| Hand model | `parametricDispatchLaunch P repairedRingVariant` ([ParametricDispatchContract.lean](../bench/tilelang/deepep_v1/ParametricDispatchContract.lean)) and `k25SendHeadLaunch`; multi-channel `extendedDispatchLaunch E` ([ParametricDispatchLink.lean](../bench/tilelang/deepep_v1/ParametricDispatchLink.lean)) |
| Specification | `K25DispatchPost P σ₀`: the received rows, source indices and top-k fields of every rank, as `MoEDispatch` gives them. |
| Theorems (hand model, main, unsigned) | `parametricDispatch_correct` (line 383); controls `neg_k25_unrepairedHeadMode_not_drf` (line 454) and `neg_k25_unmodifiedOffsetLd_not_drf` (line 464); `extendedDispatch_correct` (ParametricDispatchLink.lean line 6996); `k25SendHead_drf` (NotifyRepairContract.lean line 6197). |
| In plain English | In the repaired variant (release head store, system-scope offset loads), dispatch delivers every routed token's row, index and top-k fields to the right slot of the receiving rank, on every schedule and without a data race. |

### K26 `cached_dispatch_main`

```python
# DD:601-608 and DD:738-740
while token_idx < token_end_idx:
    if T.shuffle_elect(32):
        T.wait_ge(
            channel_head_idx[responsible_channel, rank],
            num_max_send_tokens + cached_channel_tail_idx - num_recv_buffer_tokens,
            responsible_rank,
        )
    T.sync_warp()
    ...
    T.sync_threads(responsible_rank, num_threads_per_rank)
    if T.shuffle_elect(96):
        T.st(channel_head_idx[responsible_channel, responsible_rank], cached_channel_head_idx, scope="sys", sem="relaxed")
```

| Item | Value |
| --- | --- |
| Quotation term | Repaired: `References.CachedDispatchPatched.programP1` ([CachedDispatchPatched.lean](../bench/tilelang/deepep_v1/intranode/References/CachedDispatchPatched.lean) line 175). Unpatched: `NcAdmission.k26Original` (NcAdmission.lean line 67). |
| Generated launch | None yet. #2916 has candidate theorems, pending #3031, for the token loops `DD:601` and `DD:612`: `k26_to_rewritten`, `k26_round_grows` and `k26_two_writers`. |
| Hand model | `parametricCachedDispatchLaunch P repairedRingVariant` ([CachedDispatchContract.lean](../bench/tilelang/deepep_v1/CachedDispatchContract.lean)); multi-channel `extendedCachedDispatchLaunch` |
| Specification | `K26CachedDispatchPost P σ₀` |
| Theorems (hand model, main, unsigned) | `parametricCachedDispatch_correct` (line 432); controls `neg_k26_unrepairedHeadMode_not_drf` (line 499) and `neg_k26_unmodifiedOffsetLd_not_drf` (line 508); `extendedCachedDispatch_correct` (ParametricDispatchLink.lean line 7305). |
| In plain English | With the handle of an earlier dispatch, the repaired cached dispatch delivers the same rows to the same slots without recomputing the layout, with no data race. |

### K27 `cached_notify_combine_main`

```python
# DC:35-45
if bx == 0:  # clearing channel_head/tail_idx buffers
    T.sync_blocks(barrier_signal)
    T.clear(channel_head_idx)
    T.clear(channel_tail_idx)
    T.barrier_blocks(barrier_signal)
else:  # calculate send_head
    channel_id = bx - 1
    rank_id = tx // 32
    lane_id = tx % 32
    if rank_id >= num_ranks:
        T.thread_return()
```

| Item | Value |
| --- | --- |
| Quotation term | Repaired: `References.CachedNotifyCombinePatched.program` ([CachedNotifyCombinePatched.lean](../bench/tilelang/deepep_v1/intranode/References/CachedNotifyCombinePatched.lean) line 98). Unpatched: `References.CachedNotifyCombine.program` ([CachedNotifyCombine.lean](../bench/tilelang/deepep_v1/intranode/References/CachedNotifyCombine.lean) line 11). |
| Generated launch | `genK27Launch` and the wrapper `k27WrapLaunch` in `GeneratedK27Launch.lean` and `GeneratedK27Wrap.lean` (#2917, head `fb2bb5e04`). |
| Hand model | `repairedK27Launch numRanks numTokens repairedK27Variant` ([NotifyCombineContract.lean](../bench/tilelang/deepep_v1_combine/NotifyCombineContract.lean)); multi-channel `repairedExtK27Launch` |
| Specification | `AfterNotifyCombineState … ∧ AfterNotifyCombine R (combineNotifyViewOfState …)`: cleared queues and the rewritten `send_head`. |
| Theorems (hand model, main, unsigned) | `repairedK27_correct` (line 2404); `k27BackwardScan_correct` (line 277); control `neg_k27_droppedExitAcquire_not_drf` (line 2506); `repairedExtK27_drf` (EndToEndMultiChannelChain.lean line 7169). |
| Theorems (generated, candidate) | `genK27_uniform`, `genK27_program`, `genK27_start`, `k27Wrap_run_rev_initial`, `k27Wrap_run_sim`; the first blocker is `genK27_dc52_refused` (DL-121). |
| In plain English | The repaired combine-notify kernel clears the queue words on every rank and rewrites `send_head` so that each unsent token points to the next sent one, with no data race. |

### K28 `combine_main`

```python
# DC:251-265 (warp 0 of a receiver block)
# Update queue tail
new_tail = T.alloc_var("int32")
T.ld(channel_tail_idx[responsible_channel, lane_id], new_tail, sem="acquire", scope="sys")
# Use release semantics to ensure receiver warps see the update
T.st(shared_channel_tail_idx[lane_id], new_tail, sem="release", scope="cta")  # todo: weaker sem pair

# Update minimum head
min_head = T.alloc_var("int32")
min_head = 2**31 - 1  # int32 max
for i in T.serial(1, warps):
    if not warp_retired[i]:
        min_head = T.min(min_head, warp_channel_head_idx[i, lane_id])
if min_head != 2**31 - 1 and min_head > last_head:
    last_head = min_head
    T.st(channel_head_idx[responsible_channel, lane_id], min_head, sem="relaxed", scope="sys")
```

| Item | Value |
| --- | --- |
| Quotation term | Repaired: `References.CombinePatched.programP1` ([CombinePatched.lean](../bench/tilelang/deepep_v1/intranode/References/CombinePatched.lean) line 255). Unpatched: `NcAdmission.k28Original` (NcAdmission.lean line 69). |
| Generated launch | None yet. #2916 has candidate theorems, pending #3031, for the sender token loop `DC:171`: `k28_to_rewritten` and `k28_fresh_checks`. |
| Hand model | `parametricCombineS4Launch n T cap hcap R off` ([ParametricS4.lean](../bench/tilelang/deepep_v1_combine/ParametricS4.lean)); extended `extendedCombineS4Launch E` ([ParametricS4Extended.lean](../bench/tilelang/deepep_v1_combine/ParametricS4Extended.lean)); algebra in [Parametric.lean](../bench/tilelang/deepep_v1_combine/Parametric.lean). |
| Specification | For every reduction order covering the destinations, `combineOfS4State … = moeCombine order back` (in `parametricCombineS4_implementsAll`); extended: `ExtCombineS4Post E back`. |
| Theorems (hand model, main, unsigned) | `parametricCombineS4_drf` (line 6791) and `parametricCombineS4_implementsAll` (line 6872); controls `parametricCombineS4_relaxedHead_not_drf` (line 7431), `parametricCombineS4_ctaSharedPlain_not_drf` (line 7623) and `parametricCombineS4_twoFlag_not_drf` (line 7641); extended `extendedCombineS4_drf` (line 7697) and `extendedCombineS4_implementsAll` (line 7779); `parametricCombine_correct` (Parametric.lean line 597). |
| In plain English | In the repaired variant (release head store, CTA-scope release/acquire on the three shared arrays), combine returns to each source rank the reduction over its destinations of the rows the experts sent back, under the coordinator schedule of DC:239–265 (DL-97). |

### End-to-end (#2600)

| Item | Value |
| --- | --- |
| Composition lemma | `moeCombine_of_moeDispatch_general` ([EndToEnd.lean](../bench/tilelang/deepep_v1_combine/EndToEnd.lean) line 162). For any per-token expert, combine after dispatch equals the reduction of the expert outputs over the destinations. |
| Single channel | `deepep_end_to_end_repaired_general` (EndToEnd.lean line 741) and `deepep_cached_end_to_end_repaired_general` (line 1108). With K22: `deepep_k22_end_to_end_repaired` ([EndToEndK22Extended.lean](../bench/tilelang/deepep_v1_combine/EndToEndK22Extended.lean) line 602) and `deepep_k22_cached_end_to_end_repaired` (line 756). |
| Multi-channel state chain | `deepep_multichannel_state_chain_repaired` (EndToEndMultiChannelChain.lean line 8508), `deepep_multichannel_cached_state_chain_repaired` (line 8802), and their `_completes` forms. |
| Witnesses | `deepep_end_to_end_repaired_concrete_witness`, `deepep_k22_full_chain_concrete_witness` and `deepep_multichannel_state_chain_concrete_witness`, plus the three-rank witnesses. |
| In plain English | The output of the repaired pipeline, with any expert function, equals `moeCombine` applied to the expert outputs, for every schedule of the hand models, under the DL-97 boundaries. The values are exact reals: the expert is a pure function over ℝ and floating point waits for upstream (#1677–#1691), so the theorem does not cover the BF16 GPU run of section 5. |

All of these theorems compose hand models. None is on a generated launch.

## 3. Assumptions and limits (item c)

Registered assumptions ([PrimitiveSources.md](dist/PrimitiveSources.md) section 7):

| Entry | State | Where DeepEP uses it |
| --- | --- | --- |
| A3 `spin_wait_one_blocking_event` | registered (2026-11-13) | **Not used.** Its Affected kernels cell says "DeepEP version 1 port: none". The DeepEP poll loops have bodies, so they are outside A3. A26 covers them. |
| A26 `deepep_v1_poll_loop_bounded` | unsigned draft, [#2882](https://github.com/VeriInfra-Lab/VeriTile-2/pull/2882) (head `5a983bf3b`), Statement SHA-256 `9f41b713…384b` | Restricts runs to those in which four poll loops leave within `N` rounds: K25 `DD:452–458`, K26 `DD:694–700`, K28 `DC:285–287` and `DC:242–265`. It gives no deadlock-freedom claim. The token loops `DD:332`, `DD:343`, `DD:451`, `DD:601`, `DD:612`, `DD:693` and `DC:171` are not covered; their progress is proved from the body (#2916). |
| A4 `sync_threads_group_barrier` | registered (2026-11-13) | the group barrier `T.sync_threads(id, count)`: `DD:410`, `DD:461`, `DD:509` (K25), `DD:652`, `DD:703`, `DD:738` (K26), `DC:216` (K28) |
| A5 `tilescale_barrier_orders_memory` | registered (2026-11-13, extended 2026-11-21). Clause (a) is widened to K22/K24/K27 by [#2881](https://github.com/VeriInfra-Lab/VeriTile-2/pull/2881), which is open and unsigned. | (a) `T.sync_threads()`: K23 `DD:87`, `DD:114`; K28 `DC:237`. (b) the group barrier. (c) `T.sync_warp()`: K25 `DD:317`, `DD:339`; K26 `DD:587`, `DD:608`; K28 `DC:180`, `DC:289`, `DC:348`. |
| Named barrier `T.sync_threads(id, n)` (#1557) | unsigned sign package, [#2887](https://github.com/VeriInfra-Lab/VeriTile-2/pull/2887) (head `baaf1ba81`): 12 candidate rows. Owner decisions (b) and (c): `id = 0` shares the counter of plain `T.sync_threads()`. | K25/K26/K28 group barriers. The K25, K26 and K28 rows are signed only after this reading is signed. GPU batch `deepep-namedbar-id-001` ([#2919](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2919), PR #2920) is on hold until the batch lands on main. |
| A6, A7, A8, A10, A11 | registered | A6: wait scope and order (K25, K26, K28). A7: volatile offset loads (K25, K26). A8: native P2P atomics on the run's platform. A10: `9ba8a605` calls read by the `71e7145` rows (K23–K28). A11: `cta` scope is block scope (K28). |

Limits rows that apply to K22–K28, from [LimitsRegister.md](LimitsRegister.md) unless marked "#1 only":

| Rows | Kernels | Content, in one line |
| --- | --- | --- |
| DL-24 (#1 only, resolved) | K22–K28 | the registered K22–K28 assumptions that no main row uses |
| DL-48 (#1 only) | K22–K28 | the seven kernels are stated boundaries; K23 `DD:70` is class 甲 (#1709 `undocumented reliance`) |
| DL-60 (#1 only, resolved) | K25–K28 | the #1709 classification of findings |
| DL-83 (#1 only) | DeepEP | DeepEP exists only as a TileScale version |
| DL-85 | K22 | the original K22 relies on compiler-inserted CTA barriers (`DL85CompilerBarrier`, `DL85ClearOrdering`) |
| DL-86 | K25–K28 | `nc=True` loads are read as ordinary loads |
| DL-92 | K25, K26, K28 | S4-to-S2 site linking boundaries (call site, receiver slot) |
| DL-97 | K22–K28 | the end-to-end composition boundaries: routing as a parameter, `channel_prefix_matrix` not modelled, K28 coordinator schedule with `retireWH`, `hCap`/`hSentinel`, pure expert and K28 reset |
| DL-110 | K25, K26, K28 | the cursor refuses the named barrier `T.sync_threads(id, n)` |
| DL-111, DL-112, DL-113, DL-155, DL-156, DL-157 | K23–K28 (per site) | `T.ld`/`T.st`, `T.wait_*` and `T.put_warp` cut arms: int32 cells only, hoisted thresholds, the per-thread `cp_warp` model |
| DL-120, DL-121 | K22–K28 | CTA-uniformity of collective sites; sites nested in loops are refused |
| DL-122 | K23, K25–K28 | loop sites only in `T.serial` around one site (literal bounds, or a header evaluated at entry since #2804 P5) |
| DL-123 | K23 | unit-iteration resolution |
| DL-130 | K22, K24, K28 | per-thread `T.fill`/`T.clear` partition |
| DL-131 | K28 | fragment fills and `T.copy` in thread semantics |
| DL-132 (resolved by DL-135), DL-135 | K22, K24 | footprint soundness of the combined per-thread launch |
| DL-134 | K23 | per-thread `T.copy` partition (`DD:91`) |
| DL-140 | K23, K24, K27 | `T.barrier_blocks` lowering premise; the device template's restore is not read |
| DL-141 | K23, K25, K26, K27 | `T.alloc_var` without an initializer |
| DL-150, DL-166 | K23, K25, K26, K28 | the scalar `rank` parameter: parse refusal (P1), then the rewrite P1′ with a host premise (`DB:53`, `DD:168`) |
| DL-151 | K25 | the comparison chain at `DD:385` |
| DL-152 | K23, K25, K26, K28 | `T.shuffle_elect(n)` read as lane 0 of each `n/32` warps |
| DL-153, DL-158, DL-159 | K25–K28 | warp shuffles: refused, then read with a syntactic convergence check |
| DL-154 | K27 | `T.thread_return()` by source transformation |
| DL-160 | K22, K24, K25/K26, K28 | the Scoped rewrite of `Program.threadBody` |
| DL-161, DL-162, DL-165 | K22 | int32 scalars, `T.alloc_local` in a loop, and the cell-aware uniformity check |
| DL-164 | K24, K28 | `T.clear`/`T.fill` of signal buffers |
| DL-167 | K24 | `K24WordInit` and `K24CounterInit` as launch premises (`DB:81`–`DB:82`, `DB:93`) |

The draft rows DL-168 to DL-171 (K24 environment premises) are in the K24 sign package (#2834) and not on main.

## 4. Problems found and fixed (item d)

No DeepEP item is a bug in the #1709 sense: none is classified `model counterexample` or `observed failure`. One is a counted finding of class `undocumented reliance`. The rest are candidates or source-model limitations. A "before" run on the unpatched port and an "after" run on the patched variant are listed when they exist. Equal outputs on the GPU are execution evidence. They do not show the race either way, except for the litmus batch #2149.

| # | Site | Problem | #1709 class | Lean | Fix (patch) | GPU before | GPU after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | K23 `DD:70` | The plain `barrier_blocks` exit has no acquire before the peer loads `DD:75–84` | `undocumented reliance` (counted; owner list 48 item 2; not in the bug table) | no counterexample: `neg_k23_droppedExitAcquire_not_drf` is a negative control on the hand model, and [FindingRecords F34](dist/FindingRecords.md#f34) records no negative theorem on the source, hence `undocumented reliance` and not `model counterexample`; the LIT-b11 litmus model races in 12 of 12 schedules | [notify-barrier-acquire.patch](../bench/tilelang/deepep_v1/notify-barrier-acquire.patch) | `deepep-barrier-exit-acquire-litmus-001`, [#2149](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2149): judge `observed_inconsistent` (exit 1): a litmus reproduction of the weak outcome, not an observed failure of DeepEP. 40,319 of 49,152 stale trials for the plain exit under L1 stress. `deepep-k23-barrier-exit-acquire-001`, [#2204](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2204): `observed_consistent`, 0 stale in K23's own geometry, controls also 0 (weak evidence) | #2149 acquire-exit control: 0 of 49,152 stale. `deepep-v1-variant-intranode-005`, [#2758](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2758): PASS, all four tests `equal` |
| 2 | K23 `DD:99`, K24 `DD:208` | the same exit shape before K25/K26 read the cleared words | candidate (stated boundary, DL-48) | `neg_k24_droppedExitAcquire_not_drf`; `genK24_dd208_exit_eq_unrepaired` (#2834) | notify-barrier-acquire.patch | none separate (the -005 `original` control was `equal`) | -005, #2758: PASS |
| 3 | K27 `DC:39` | the same exit shape before K28 | candidate | `neg_k27_droppedExitAcquire_not_drf` | [notify-combine-barrier-acquire.patch](../bench/tilelang/deepep_v1_combine/notify-combine-barrier-acquire.patch) | as row 2 | -005, #2758: PASS |
| 4 | K25 `DD:511`, K26 `DD:740` | relaxed head store; the sender reuses slots after reading it (G2) | candidate | `neg_k25_unrepairedHeadMode_not_drf`, `neg_k26_unrepairedHeadMode_not_drf` | [dispatch-release.patch](../experiments/interp_gpu/deepep_v1/dispatch-release.patch) | `deepep-v1-intranode-002`, [#457](https://github.com/VeriInfra-Lab/VeriTile-2/issues/457): PASS (the unmodified port's outputs equal the reference) | `deepep-v1-variant-intranode-001`, [#711](https://github.com/VeriInfra-Lab/VeriTile-2/issues/711): PASS; `-003`, [#717](https://github.com/VeriInfra-Lab/VeriTile-2/issues/717): PASS on a small ring where the head waits block; -005: PASS |
| 5 | K25 `DD:432`/`DD:434`, K26 `DD:674`/`DD:676` | volatile offset loads without a scope (ML2) | source-model limitation (A7), candidate | `neg_k25_unmodifiedOffsetLd_not_drf`, `neg_k26_unmodifiedOffsetLd_not_drf` | dispatch-release.patch (system scope) | #457 | #711, -005 |
| 6 | K28 `DC:265` | relaxed head store (G2) | candidate | `unrepairedHeadMode_not_drf`, `parametricCombineS4_relaxedHead_not_drf` | dispatch-release.patch | #457 | #711, `-002` [#716](https://github.com/VeriInfra-Lab/VeriTile-2/issues/716): PASS; -005 |
| 7 | K28 `DC:228–265`, `DC:343–350` | plain accesses to the CTA-shared `warp_channel_head_idx` and `warp_retired` (G3) | candidate; ParametricS4.lean groups rows 6 and 7 as one candidate of class "undocumented reliance (E-CU2, E-CU3)", which is not counted in the ledger (K28 Findings `none`) | `unrepairedCtaSharedMode_not_drf`, `parametricCombineS4_ctaSharedPlain_not_drf`, `parametricCombineS4_twoFlag_not_drf` | [combine-cta.patch](../experiments/interp_gpu/deepep_v1/combine-cta.patch) | #457 | -002, #716: PASS; `-004`, [#2751](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2751): PASS; -005 |
| 8 | K25/K26 lane-0 broadcast through `T.shuffle_elect` | depends on `elect.sync` electing lane 0, which the documentation does not promise | candidate dependence on observed behaviour (DL-152); no fix | `helect` hypothesis in `TokenLoopReceiver.lean` (#2916) | none | `deepep-elect-lane-litmus-001`, [#2903](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2903): judged, 0 problems; always the lowest lane of the mask (lane 0 for full masks) | none |
| 9 | K22 `DL:101`→`DL:107`, `DL:143`→`DL:151`, clear `DL:120` | the reduction relies on compiler-inserted barriers | not a finding (owner list 73); limits row DL-85 | four `neg_k22_dropped*` controls | none: the claim names the barrier-inserted version | `deepep-v1-intranode-001` generated CUDA, `gpu-results` `3c42cd52` | `deepep-k22-clear-barrier-001`, [#2902](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2902): PASS, `barrier-present` in all five geometries (compile only) |

`deepep-v1-intranode-001` ([#427](https://github.com/VeriInfra-Lab/VeriTile-2/issues/427)) did not run: `runtime_error` while compiling K22. No verdict on the port. The Triton-distributed ports by this project (`td-deepep-dispatch-001`, [#2891](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2891): PASS; `deepep-td-k26-k28-002`, [#2888](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2888): PASS) are not the TileScale port. Their `-001` FAIL ([#2864](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2864)) was a signed-zero byte mismatch in the judge's reference model: a candidate defect of the judge, not of a kernel.

## 5. End-to-end GPU run (item e)

There is no GPU run of the configuration that a Lean end-to-end witness instantiates. The closest run is **`deepep-v1-variant-intranode-005`** ([#2758](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2758), [RepairedPipeline.md](../experiments/interp_gpu/deepep_v1/RepairedPipeline.md)). It runs the repaired source variant (all four patches of section 4) of the whole pipeline on each rank, in the harness order: K22, K23, K25, then the cached dispatch K24 and K26, then the expert on the cached rows (`returned = recv_x * scale[rank]`, [harness.py](../experiments/interp_gpu/deepep_v1/harness.py) lines 107–113), then K27 and K28. The Lean chain instead applies the expert after K25 (or after K26 on the cached path).

- **Configuration:**
  - 2 ranks on one H800 NVLink pair (SM 90), environment `tilescale-deepep`;
  - 40 tokens per rank, hidden 64, top-k 2, 8 experts, BF16 `x`;
  - expert = row times `scale[d]` with `scale = [1, -0.5]`;
  - a cached second dispatch with the handle of the first.
- **Tests:**
  - `repaired/rank_weighted` (default ring: 20 SMs, 10 channels, 256 receive slots);
  - `repaired/rank_weighted_ring24` (2 SMs, one channel, 24 receive slots, 8-row combine rounds). This one has the one-channel shape of the K23, K24 and K27 models;
  - two `original/*` controls on the unpatched port.
- **Verdict:**
  - judged PASS on 2026-12-23: all four tests `equal (GPU status ok)`;
  - request commit `bdb22dba4f6011728599a7cfbab4a2cb4ddb1314`; results `gpu-results` `137453cc1a6d7b6d92b54d4cd9802c12daf564d6`, `results/deepep-v1-variant-intranode-005/`, 95 files.
- **Limit:** equal outputs do not observe the races that the repairs remove, and the controls are `equal` too.

Reproduction, from a detached checkout of the request commit on a node with the `tilescale-deepep` environment (protocol: [GpuExchangeProtocol.md](GpuExchangeProtocol.md)):

```sh
git checkout --detach bdb22dba4f6011728599a7cfbab4a2cb4ddb1314
# make exactly one NVLink pair visible
CUDA_VISIBLE_DEVICES=<pair> PYTHONPATH=scripts python -m gpurun run \
  experiments/interp_gpu/batches/deepep-v1-variant-intranode-005 --out <result-dir>
# judge (CPU only)
PYTHONPATH=scripts python3 -m gpurun check-platform \
  experiments/interp_gpu/batches/deepep-v1-variant-intranode-005 <result-dir>
python3 -B -m unittest discover -s experiments/interp_gpu/deepep_v1 -p test_repaired_pipeline.py
python3 experiments/interp_gpu/deepep_v1/judge_repaired.py <result-dir>
```

Other close runs:

- `-004` (#2751): the K28 CTA-scope combine on the small ring;
- `-003` (#717): the dispatch-release variant on the small ring;
- `deepep-v1-intranode-002` (#457): the unmodified port, layout, dispatch and combine.

When the end-to-end theorem lands on the generated launches, the paper needs one batch whose configuration equals a closed Lean instance. That batch does not exist yet.

## 6. Status per kernel (item f)

No DeepEP row is signed. The ledger rows are [TargetLedger.md](TargetLedger.md) section 2, the K22–K28 table: K22, K23, K24 and K27 are `not started`, and K25, K26 and K28 are `findings only`, all stated boundaries (DL-48). The proposed FrozenStatements rows 461–492 (the K22, K23/K24/K27, K25/K26 and K28 packages) are unsigned. Per owner list 77 item 8 and list 78 item 5a, they sign only after #2597's statements settle. The main result counts 26 of 33 rows. The seven DeepEP rows are the missing ones.

The "starts" column is the non-empty check of owner list 83 item 4d: can every thread class leave its start state on the generated launch?

| Kernel | Hand model (main, unsigned) | Generated launch (candidate, unsigned) | Starts | Signature |
| --- | --- | --- | --- | --- |
| K22 | `k22_correct` under DL-85 (#2680, landed via #2746); `k22MultiRank_correct` (#2895) | #2833 (writer 1, head `0fca32c93`) and #2915 (writer 2, DRF, head `5947bb733`), both on the barrier-inserted version under `RankClearBarrier`; no `SoundLaunch` claim; the correctness statement `GenK22Correct` is stated, not proved, so no generated K22 correctness theorem exists yet | **Partly.** On the lowered start body every thread runs through `DL:88` (`genK22_lowHead3_ok`, owner list 83 item 4d). The head as stated, with the unlowered `T.get_thread_binding()`, is refused (`genK22_txStmt_refused`, `genK22C_head_refused`), so the run-level and DRF results are vacuous until that head is restated on the lowered body. `DL:88` admission comes from #2922 (open, merged into this branch) | none; package with the K22 rows of 461–492 |
| K23 | `repairedK23_correct` (#2640); multi-channel `repairedExtK23_*` (#2895) | #2918 (round 3, head `787dd8f9f`): launch, uniformity, `localNext`, `pidLength`, wrapper; CTA 0 stage analysis under the named premise `K23ScalarPin`, which the current front end refutes (docstring line 1108) | **No.** `DD:57` refuses in every CTA (`genK23_start_stuck`); `DD:85`, `DD:103`, `DD:111` and `DD:112` also refuse; every wrapper theorem is vacuous until the #2804 K23 scalar step lands; round 3 does not change this, because it reaches `DD:61` only under `K23ScalarPin`. Since #2804 P14 the start of `Nested.threadLaunchAtCells`, the launch #2918 uses, reads `DD:111` from the thread's exchange cell (DL-172), so #2918's `genK23_start` and the start statements built on it need restating to `WarpShuffle.generatedStart` | none |
| K24 | `repairedK24_correct` (#2640) | #2834 (round 20, head `6d4ec26cc`): `k24_wrap_claim` (read through `ctrlNat`) and `k24Gen_to_wrap_sim`, proposed as two rows, both about the wrapper `k24WrapLaunch`; `Completes` (some run completes) only, `CanCompleteFromEveryPrefix` not proved; K26's premise is met by `ctrlNat N f.mem`, not by `f.mem`, and multi-channel does not match (interface table L3) | **Yes.** `k24_wrap_claim_witness` (2 ranks, 2 channels) | sign package prepared; pre-review pending; signing order #1557 first, then K24 |
| K25 | `parametricDispatch_correct` (#2613); `extendedDispatch_correct` (#2775) | none; token loops and receiver progress in #2916 (head `72c218a96`) | not applicable (no generated launch); the #2804 refusal inventory (owner list 83 item 4a) starts with K25, K26 and K28 | none; after #1557 is signed |
| K26 | `parametricCachedDispatch_correct` (#2613); `extendedCachedDispatch_correct` (#2775) | none; token loops in #2916 | not applicable | none; after #1557 |
| K27 | `repairedK27_correct` (#2640); `repairedExtK27_drf` (#2895) | #2917 (round 2, head `fb2bb5e04`): launch, uniformity, start, wrapper simulations | **Partly.** CTA 0 starts. The scan CTAs refuse at `DC:52` (`genK27_dc52_refused`, #2917); since #2804 P5b the generated launch walks `DC:52` in the iteration's scope, so that theorem needs restating, and the next refusal was `DC:62` `T.tvm_warp_shuffle` (P4/P6, #2934). Since #2804 P12 the start reads `DC:62` from the thread's exchange cell (DL-158) and every thread of both CTAs starts (`TileScaleWarpShuffle`); the next step, the `DC:56` load cut, is not evaluated. No clear-arm event past the start is proved | none |
| K28 | `parametricCombineS4_implementsAll` (#2670), `extendedCombineS4_implementsAll` (#2780), `parametricCombine_correct` (#2607) | none; the sender token loop in #2916 | not applicable | none; after #1557 |
| End-to-end | `deepep_end_to_end_repaired_general` (#2662, via #2760); K22 chain (#2799, via #2808); multi-channel state chain (#2895) | none | not applicable | none; the composition rows are proposed after #2597 (#2600 comment of 12-24 04:44) |

Interface between the steps, from the "Match now" column of the [#2600 comment 8059652563](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2600#issuecomment-8059652563) (H = hand chain on main, G = generated launches on the drafts):

| Link | H | G |
| --- | --- | --- |
| L0 host → K22 | yes | no |
| L1 K22 → K23 | yes (functional routing, DL-97 item 3) | no |
| L2 K23 → K25 | yes | no (G K23 does not run) |
| L3 K24 → K26 (cached) | yes | partly: single channel only, and only on `ctrlNat N f.mem`, not on `f.mem`; multi-channel does not match |
| L4 K25/K26 → expert | yes (by definition) | not applicable |
| L5 expert → K27 | yes | no |
| L6 K27 → K28 | yes | no |
| L7 K28 → spec | yes | no G launch |
| L8 K28 (iteration 1) → K24 (iteration 2) | yes (the shared reset is disclosed) | no |

All end-to-end conclusions are on the hand models. The only generated-launch conclusion that is complete (`ImplementsAll` and `Completes`, with named premises) is K24's. It holds for the wrapper launch `k24WrapLaunch` of the generated launch, `Completes` means only that some run completes, and the post is read through `ctrlNat`.
