# Tutorial 04 — DeepEP-like all-to-all

Each rank sorts its `M·topk` token copies by expert. K6 (`all_to_all_kernel`) runs one CTA per destination rank. In dispatch mode it copies the CTA's rows into the symmetric send buffer, puts them and a split header into the destination's receive buffers, sets the destination's signal word and waits for the matching signal from that rank. Combine mode returns the rows to their original positions. The script runs three rounds with double-buffered receive and signal buffers, without a host barrier between kernels. K7 builds the gather index, and K8 and K9 are the FP8 quantizer and dequantizer. [Pinned tutorial](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/04-deepseek-infer-all2all.py) · [Local byte-identical copy](04-deepseek-infer-all2all.py)

`T04:n` is line n of the pinned file. **(I)** marks an inference; the primitive IDs (D1, E-NV…, LIT-…) are those of [PrimitiveSources.md](../../../../documents/dist/PrimitiveSources.md) and [LitmusTable.md](../../../../documents/dist/LitmusTable.md). This report records findings. It repairs two sites of K6, by the user's decisions (see [Rejected release sites and the repaired variant](#rejected-release-sites-and-the-repaired-variant)); other repairs and all proofs belong to [#156](https://github.com/VeriInfra-Lab/VeriTile-2/issues/156).

## Transcription status

| Kernel | Pinned lines | Typed, elaborated ([Kernels.lean](Kernels.lean)) | Complete body ([SourceCases.lean.in](SourceCases.lean.in)) and first frontend rejection |
| --- | --- | --- | --- |
| K5 `ceil_div` | 77–79 | Complete. `ceil_div_is_local_helper` proves it equal to the helper that `with_local_jit_helpers` expands at K6's loop bounds; [LocalHelpers.lean](Proofs/LocalHelpers.lean) proves `k5_ceil_div_int_correct` / `k5_ceil_div_nat_correct` (#1207). | — |
| K6 `all_to_all_kernel` | 89–276 | Two complete folded launches, `ONLINE_QUANT_FP8=False`, **repaired**: `all_to_all_dispatch_repaired` (`MODE=0`) and `all_to_all_combine_repaired` (`MODE=1`). Each adds two `__syncthreads()`: one before the block put at T04:233 and one after the fence at T04:261. | The verbatim folded launches `all_to_all_kernel_dispatch` and `all_to_all_kernel_combine` are rejected source programs; see below. Complete body: T04:192, `tl.cast` to `tl.pointer_type(tl.float8e4nv)` (`expected tritonDType`). |
| K7 `calc_gather_index._kernel` | 295–313 | Complete. The store address at T04:311 subtracts from a pointer (#993); [LocalHelpers.lean](Proofs/LocalHelpers.lean) proves grid-level correctness `k7_grid_correct` / `k7_host_launch_correct` (#1207). | — |
| K8 `_quant_kernel` | 335–371 | — | T04:344, `tl.constexpr(1 / 448.)` as a call. |
| K9 `_dequant_kernel` | 374–407 | — | T04:387, `tl.cast` to `tl.pointer_type(tl.float8e4nv)`. |

The frontend reports only its first error per definition. [#993](https://github.com/VeriInfra-Lab/VeriTile-2/issues/993) accepted the three forms that blocked the default path: the constexpr sum as a factor (T04:157, 245), pointer names in the combine copy loop (T04:177–229) and pointer minus scalar (T04:311). The rest stay refused, with reasons in [TritonDistSubset.md](../../../../documents/dist/TritonDistSubset.md): the FP8 pointer cast (T04:192, 350, 387), `tl.constexpr(...)` as a call (T04:344), three-argument `tl.static_range` (T04:200, 354, 392) and a positional `other` in `tl.load` (T04:358, 397, 399). All of them are on the FP8 path.

**Folding.** In each folded launch, the `if` statements and conditional expressions whose tests are closed under the launch's `MODE` and `ONLINE_QUANT_FP8` are resolved, as Triton resolves constexpr branches at compile time. Nothing else changes. Both launches in the script use `ONLINE_QUANT_FP8=False` unless `--online_quant_fp8` is passed (T04:449, 539–540). The elaborated dispatch body includes the split header's destination and put, so the variable-length metadata transfer (T04:156–166, 242–247) is typed.

**Checks.** [check_sources.py](check_sources.py) verifies the SHA-256 of the pinned copy and then performs these checks:

- It runs the shared correspondence checker on the four complete bodies at their reviewed ABIs, and on the compiled K7. The pinned K7 is nested in a host wrapper, so the checker lifts it unchanged except for the two `torch.Tensor` pointer annotations, which must be exactly these.
- It re-derives both folded launches from the pinned body. Each must match the verbatim rejected launch in the fixture. With one `__syncthreads()` inserted directly before the block put at T04:233, which must follow the copy loop and every store, and one directly after the fence at T04:261, which must be the statement before the thread-0 branch, each must match the compiled repaired definition.
- It checks K5 against the compiled helper.
- It checks the five host launches: every parameter is bound once by a positional argument, keyword, the literal `kwargs` dictionary, the autotune `BM` or a default. It also checks `MODE`, `recv_offset`, the default-off FP8 flag, and the autotune configuration `BM=16`, 16 warps.
- It requires five diagnostics, in order, from an isolated `lake env lean --stdin` run on the fixture: the three above and, for each folded launch, the release refusal of #912.
- Seven rejection controls must fail: a changed operand in the K6 body, a compiled dispatch launch without the T04:242 put, an int32 signal ABI, a compiled dispatch launch without the exit barrier, a compiled dispatch launch and a compiled combine launch each without the entry barrier, and a fixture combine launch with the exit barrier.

ABIs: K6 sends and receives BF16 data, FP32 scales, int32 splits and offsets, an int64 signal (`NVSHMEM_SIGNAL_DTYPE`, T04:74, 527–528) and integer `rank`, `call_count`, `act_pos`. K7 uses int32 indices (T04:315–320); K8 and K9 use BF16 storage, FP32 scales and an integer `m` (T04:410–428). The dispatch launch passes `recv_offset=None` (T04:562); its body never reads it. **(I)** Triton then specializes that argument; the int32 pointer in the ABI is the combine binding (T04:582–583, 617–618).

## Synchronization inventory

| Source lines | Operation, participants and scope | Verdict |
| --- | --- | --- |
| T04:458; utils 339–372, 232–236 | `initialize_distributed` creates the process group, runs a Torch barrier and initializes NVSHMEM after a broadcast and barrier. | All ranks must reach it. No issue found. |
| T04:515–528; utils 244–254 | Seven symmetric allocations, each between two device synchronizations. The tutorial never initializes the signal words. **unverified**: whether `nvshmem.core.tensor` zero-fills memory or ends with a barrier; both are outside the pinned repository. | Open. The first EQ wait compares against 2 (T04:564), so an uninitialized word equal to 2 or 3 would pass early. |
| T04:148–149, 162–166 | Each CTA loads its row range `[m_st, m_ed)` from the cumulative sum and stores its header into `split_send_buf[pid·(EPR+1) …]`. Headers of different CTAs are disjoint and fit the `G+W` entries. | Local and disjoint. See the next row for the put. |
| T04:198–216, 223–229 | The copy, or FP8 quantization, writes this CTA's rows of the local send buffer. Different CTAs write disjoint row ranges. | Local and disjoint. |
| T04:164–166, 208–229 → 233–258 | All threads of the CTA store the header and rows that the block puts then read as their source. The source has no CTA barrier between them. E-NV16 requires every thread of the block to call the `_block` routine with the same arguments. It does not say that the call orders the other threads' prior stores before the transfer reads them. | **Issue (I):** the intra-CTA store-to-put dependency rests on undocumented behaviour of the block routine. The repaired variants add a CTA `__syncthreads()` before T04:233 (next section). |
| T04:233–239 | `putmem_nbi_block` of the data to PE `pid`. Dispatch: our send rows `[m_st, m_ed)` go to slot `rank` of `pid`'s receive buffer half `act_pos`, at 2 B per element (1 B with FP8). Combine: our receive slot `pid` goes to rows `recv_offset[pid]…` of `pid`'s send buffer. Non-blocking, CTA scope (E-NV16). | Completion is unordered without `quiet` (LIT-c04). |
| T04:240–247 | Dispatch only: `putmem_nbi_block` of the `EPR+1` int32 header to `split_recv_buf[act_pos][rank]` on `pid`. | As the data put. |
| T04:249–258 | FP8 only, in both modes: `putmem_signal_nbi_block` of the scales, with `SET call_count` on `pid`'s `signal[act_pos][rank]`. It is issued **before** the fence. | **Issue:** the signal can become visible before the data and header puts (LIT-c02, LIT-c04 shape). Undefined behaviour under both readings. |
| T04:261 | `fence`, by every thread. Orders delivery to one PE (E-NV1, E-NV28). Decision D1 does not apply it to non-blocking puts. | See the next row. |
| T04:262–270 | Without FP8: thread 0 alone runs `signal_op(SET call_count)` on `pid`'s `signal[act_pos][rank]`. No CTA `__syncthreads()` separates it from the other threads' block put and fence. | **Issue:** non-blocking put, fence, signal is LIT-c05, undefined behaviour under D1. Ordered only under the fenced-delivery premise proposed in #859. **Rejected source program** (next section): the release has no documented CTA rendezvous. |
| T04:271–276 | Thread 0 waits until its local `signal[act_pos][pid] == call_count` (`NVSHMEM_CMP_EQ`). The other threads finish without waiting. The kernel ends when thread 0 returns. | Consumer side of the previous rows. Liveness issue in the next paragraph. |
| T04:572–599 | After dispatch the host slices the receive halves and calls `.tolist()` (T04:587), which synchronizes with the dispatch kernel. Its reads of peer-written headers and rows rely on the thread-0 waits. | Ordered only under the same premise as T04:262–270. |
| T04:607–633 | The combine kernel runs on the same stream. The host then reads `send_buf[:M·topk]`, filled by the peers' combine puts, and compares it in `assert_close`. | As above. |
| T04:637–651 | `dist_print` without `need_sync` (no barrier). Synchronized frees call `torch.cuda.synchronize` around `free_tensor` (utils 275–278), then NVSHMEM finalizes and the process group is destroyed. | **unverified**: whether `free_tensor` is collective. |

**EQ wait can miss its value (I).** In round r both kernels use the same slot `signal[act_pos][rank]` on each peer: dispatch sets `2r` and combine sets `2r+1` (T04:153, 564–566, 620–621). Peer p's dispatch kernel needs only the other ranks' **signals** to finish, not their observations. Peer p can therefore finish its dispatch, run the host post-processing (T04:572–606) and launch combine. Its combine CTA for our rank then overwrites our `signal[act_pos][p]` with `2r+1` (T04:265, with no preceding wait). Suppose our CTA `p`'s thread 0 is delayed between its `signal_op` and its first poll. It then never sees `2r`, our dispatch kernel never ends, and every peer's combine waits for us. With the source's EQ wait this schedule hangs. Values in one slot only increase (2, 3, then 6, 7 in slot 0; 4, 5 in slot 1), so an at-least comparison could not miss them. This is a liveness hazard, not a data race. Its window is the peer's host round trip.

**Buffer reuse (I).** No barrier separates rounds. Three reuses rely on the signals:
- A peer's combine writes into our send buffer at T04:233. These are the rows that we put to it during dispatch.
- Our next dispatch overwrites the send buffer at T04:226.
- Round r+2 reuses half `act_pos` of each receive and signal buffer.

Each reuse is ordered after the earlier transfer's delivery only through the chain "put delivered before its fenced signal; signal observed; kernel completed; host launches the next kernel". This holds under the #859 premise and not under D1.

## Rejected release sites and the repaired variant

**Decision of record** (decision list bm, option (B), the user, 2026-12-04, recorded on [#912](https://github.com/VeriInfra-Lab/VeriTile-2/pull/912) and [#840](https://github.com/VeriInfra-Lab/VeriTile-2/issues/840)). The two block-put exit sites of K6, in dispatch and in combine, are rejected source programs. At both, every thread of the CTA calls `putmem_nbi_block` (T04:233–239) and `fence` (T04:261), and thread 0 then issues the release (T04:262–270) with no CTA `__syncthreads()` in between:

```python
libshmem_device.putmem_nbi_block(data_dst_ptr, data_src_ptr, num_rows_cur_block * HIDDEN * 2, pid)
libshmem_device.fence()
if threadidx == 0:
    libshmem_device.signal_op(signal_ptr, call_count, libshmem_device.NVSHMEM_SIGNAL_SET, pid)
```

**Finding.** "At the pinned implementation this site is correct, but the documentation does not guarantee it; the NVIDIA manual's form has one more `__syncthreads()`."

- **At the pinned implementation (evidence, not a definition; ContributorGuide rule 3).** NVSHMEM v3.6.5-0 executes a CTA barrier before and after the block-scoped put, so thread 0 has joined the issuing block when it returns ([#912 hand-back](https://github.com/VeriInfra-Lab/VeriTile-2/pull/912#issuecomment-7377342130), with source permalinks).
- **Documentation.** The registered quotation for block routines, E-NV16, states only that every thread of the block calls them with the same arguments; it states no ordering on return. The newer manual's ordering note, E-NV22 (`latest only`), describes this pattern with one more barrier: "after a block-scoped Put operation returns and all threads in the CTA synchronize with `__syncthreads`, a single thread in the CTA may call `nvshmem_fence` before issuing a signal". E-NV22 is absent from the 3.6.5 manual and is not relied on (D7).
- **Front end.** The Q5(d) release check of #912 (decision on #840) refuses a thread-0 release after a CTA event or memory access without an intervening `__syncthreads()`. The implementation-only exemption for `putmem_nbi_block` was not accepted (option (B)); registering it as a named assumption (option (D)) is reconsidered only if the original T04 is to be proved later.

**Where each form lives.** [SourceCases.lean.in](SourceCases.lean.in) quotes the verbatim folded launches `all_to_all_kernel_dispatch` and `all_to_all_kernel_combine`; they are not compiled. The front end refuses both with the release refusal of #912, and the source check requires both refusals.

**Put entry** (put-entry question, option (b), the user, 2026-12-04). In both folded launches every thread stores the puts' sources (the rows at T04:226–227 and, in dispatch, the split header at T04:164–166) and then calls the block puts from T04:233 on, with no CTA `__syncthreads()` in between. The signed mapping of `putmem_nbi_block` ([TritonDistSubset.md](../../../../documents/dist/TritonDistSubset.md), M1) has no CTA join at entry, so the order of the other threads' stores before the transfer rests on the same undocumented implementation behaviour as the exit (NVSHMEM v3.6.5-0 also executes the entry barrier). Following option (B), the repaired variant does not rely on it either. The front end does not require this entry barrier (rule (d), a general rule for `_block` routines after CTA stores, was not adopted); `check_sources.py` enforces it for T04 only, whereas the front end does refuse a missing exit barrier (the #912 release refusal).

**Repaired variant: K6's proof target.** [Kernels.lean](Kernels.lean) compiles `all_to_all_dispatch_repaired` and `all_to_all_combine_repaired`: the same launches with exactly two added statements, each a CTA `__syncthreads()`, one directly before the block put at T04:233 and one directly after the fence at T04:261. The source check derives both from the pinned body (see Checks). The entry barrier orders every thread's stores before the puts; D8 then orders every thread's put and fence before thread 0's release; the variant does not rely on E-NV22. It is not pinned source and nothing about it is proved here; the proof is [#156](https://github.com/VeriInfra-Lab/VeriTile-2/issues/156). The FP8 path keeps its own finding at T04:249–258. The store-to-block-put row above still holds for the verbatim launches and the FP8 path; the repaired variants no longer have it.

## Variable-length bookkeeping

- **Host routing.** Each token picks `topk` distinct experts (T04:431–437). `splits = bincount(exp_indices, minlength=G)` in int32 (T04:480–481) gives per-expert counts; `splits_to_cumsum` prepends 0 (T04:279–285, 482). K7 receives `scatter_index`, the rank of each (token, k) pair in the stable expert sort (T04:315–316). It writes `gather_index[pos - row_start] = token` for positions in `[row_start, row_end)`. Masked lanes read −1 and do not store, and positions are a permutation, so no two lanes write one cell (T04:305–313). The host then gathers the input rows into expert order (T04:485–494).
- **Dispatch header.** CTA `pid` owns experts `[pid·EPR, (pid+1)·EPR)` with `EPR = G / W` (T04:143, 456–457) and rows `[cumsum[exp_st], cumsum[exp_ed])`. Its header holds the `EPR` per-expert counts followed by `m_st` (T04:160–166). It lands at `split_recv_buf[act_pos·(G+W) + rank·(EPR+1)]` on `pid` (T04:157, 242–247). The data lands at receive row `act_pos·W·MAX_M + rank·MAX_M` (T04:170–172).
- **Capacity.** `MAX_M = M·topk` (T04:460, 545). The splits sum to `num_tokens·topk = M·topk` (T04:473), so one source sends at most `MAX_M` rows to any destination, which fits its `MAX_M`-row slot. The receive buffers hold `2·W·MAX_M` rows (T04:517–522). The commented-out random `num_tokens ≤ M` (T04:472) would keep this bound.
- **Host unpacking.** From the received half the host takes:
  - `combine_offset`, the last header entry of each source, which is that source's `m_st` (T04:582–583);
  - `combine_send_splits`, the counts, as `W·EPR` entries (T04:584–585);
  - `ntk`, the per-source row totals (T04:586–587).

  It then concatenates `ntk` rows from each `MAX_M` slot (T04:588–599). With FP8 the slot holds `HIDDEN` bytes per row, so the BF16 view is reshaped to `N/2` columns and indexed at `2·off` (T04:592–593). Scales are indexed per row (T04:594).
- **Combine.** The cumulative sum of `combine_send_splits` (T04:606) gives CTA `pid` exactly the rows received from `pid`. The CTA copies them into its own receive slot `pid` (T04:177, 179, 223–229). It then puts `rows·HIDDEN·2` bytes to `pid`'s send buffer at `recv_offset[pid]`, the row where `pid` had sent them (T04:178, 180, 233–239). Every row therefore returns to its original expert-sorted position, which is what T04:626–636 checks.

## FP8 path and typed views

The FP8 path writes quantized values through an FP8 pointer cast of the BF16 send buffer (T04:192). It transports `HIDDEN` bytes per row (T04:237). The host slices the packed bytes as BF16 elements and the dequantizer reads them through an FP8 pointer (T04:387). The bytes are transported and sliced unchanged. The only arithmetic on them is the FP8 → FP32 → BF16 conversion in K9. The twelve cast and offset sites, their byte displacements and their FP8-width divisibility are in [PointerCasts.md](../../../../documents/dist/PointerCasts.md). That census assigns the FP8/BF16 payload interpretation of its pointer roots 70, 72 and 73 (K6, K8 and K9) to #155. It remains open: this paragraph describes the byte layout, but no typed object of the FP8 casts exists until [#993](https://github.com/VeriInfra-Lab/VeriTile-2/issues/993) admits them. Two further findings:

- **K6 assumes `HIDDEN % 512 == 0` (I).** The FP8 loop handles four 128-wide groups per step without a column mask (T04:189–213). Its pointer arithmetic returns to the next row block only if `NUM_GROUPS` is a multiple of 4 (T04:211–216). The host asserts only `N % 128 == 0` (T04:464). Otherwise the last step reads and writes the next row's groups and later blocks start at shifted rows. The default `N = 7168` (56 groups) satisfies the condition.
- **K8's scale mask lacks a row bound.** The data mask bounds rows by `m` (T04:355). The scale mask at T04:357 bounds only the group index. When `m` is not a multiple of `BM = 16`, the last program stores scale rows `m … ⌈m/16⌉·16 − 1` past the `m`-row `out_scale` allocation (T04:415–418). **(I)** The masked load supplies 0, so the stored scales are 0. K9 bounds both masks (T04:393–396). The tutorial's only call site (T04:629–630) uses `m = M·topk = 64` by default, a multiple of 16.

## Supported scope and open items

Under the default flags (`ONLINE_QUANT_FP8` off, `N = 7168`, `M·topk` a multiple of 16), the typed objects are:

- K5;
- K7;
- the complete repaired K6 dispatch and combine launches.

These cover the copy loops, the data and split-header puts, fence, the two added CTA barriers, thread-0 signal and EQ wait. The verbatim launches are rejected source programs. GPU execution was not run. The transcription alone establishes the typed sites. The following sections state the proved data and race properties; general DRF and liveness remain open. The issues above, the FP8 signal ordering and the refused FP8-path forms listed under the transcription table remain open for #156 and frontend work.

## Delivered regions in repaired default BF16 dispatch and combine

For any number of ranks, the [routed launch](Proofs/RoutedLaunch.lean) indexes one CTA for every peer on each rank. [Delivered](Proofs/Delivered.lean) applies the signed S4 NBI delivery update to each selected address range. A selected payload route reproduces its staged source words; a missing route retains the initial destination cells. The forward proof requires enough slot capacity for each sender. The reverse proof obtains the occupied row count, packed sending offset, and original return offset from delivered int32 headers, with positive experts per rank. Both directions require positive payload width. Source-side staged counts and offsets are explicit input data. A compact row needs all earlier senders' counts at its receiver; the trailing offset belongs only to its own route.

The [three-rank client](../../../../tests/lean/dist/Tutorial04Delivered.lean) mixes independent payload and header deliveries, including a repeated payload, and reads 29 and 30 in compact PE1 row 2. Combine returns them to PE2 row 3. An omitted active route retains 7, and an omitted early header retains 99. The proofs apply to the stated delivery effects. They leave open when all needed effects occur in the repaired program. In pinned T04 the split-header gather starts at 582–583, the row count is consumed at 584–587, and the BF16 payload concatenation reads at 598 after the slice at 596. After combine, the slice at 626 precedes the FP32 read at 633. The source inserts no remote-completion operation at these host sites. Their relationship to signed S4 completion remains with the owner on [#156](https://github.com/VeriInfra-Lab/VeriTile-2/issues/156).

## Interleaved deliveries and staging

The [per-cell interval](Proofs/Selected.lean) permits other scheduler steps to write to the four K6 buffers when the source and destination cells of the selected transfers are preserved. The proof samples each nonblocking source at delivery. In the [two-rank client](../../../../tests/lean/dist/Tutorial04CellInterval.lean), a sibling CTA loads 41 from local input and stages it in a disjoint source cell after data delivery and before header delivery. That same source cell previously held 7. The selected data reaches PE1 as 9, and the received header still records return row one.

A second client applies the slotted dispatch and transposed combine readback theorems with two PEs, one expert per PE and two BF16 words per row. Each launch posts its own transfers. The combine quotation uses the dispatch's actual received offset and a separately staged PE1 payload of 19. Both destination cells start at 7.

## Host read and delivery on the repaired BF16 route

The [two-rank client](../../../../tests/lean/dist/Tutorial04HostRead.lean) exercises the PE0-to-PE1 dispatch and combine route at global reach. Dispatch reads the return offset at T04:582, the count at 586–587, and the selected BF16 data when concat materializes the view at 598. In combine the slice at 626 becomes a BF16 input to the conversion at 633. The combine client requires that the host slice contain row 3. Both clients start with a signal different from the current round value.

| Source variant | Signed observations on this fixture |
| --- | --- |
| Issuer quiet before the exit barrier | All 512 callers wait on the issuing CTA's delivered counter. The exit barrier and SET fire, then the same proxy thread polls EQ2 and reads the word. `protected_run` proves a physical host read of each selected word and absence of `DataRace` in that run's full history. The observed BF16 values are 9 and 11; the two dispatch header fields both contain 1. |
| Same route with issuer quiet removed | The K6 reader CTA returns from EQ2 before the selected delivery. Immediately after the delivery a separate proxy thread legally reads the same BF16 value. `unprotected_host` proves a `DataRace` between the delivery write and that read. Their order in the recorded history supplies no happens-before edge. |

The signed execution rule prohibits reading an in-flight address. Once the transfer has issued, [every successful read](Proofs/HostReadPoint.lean) of the selected destination returns its matching source word. A value-only theorem therefore cannot detect the missing quiet. The [race judgment](Proofs/HostRace.lean) distinguishes the variants. The fence check covers its position in the pinned transcription.

The [protected history proof](Proofs/QuietRaceFree.lean) covers the exercised schedule of each route. The adjacent delivery and proxy read in the no-quiet history are reachable after EQ2. On the quiet route, once all 512 issuer quiets fire, the [exit invariant](Proofs/QuietHost.lean) preserves an empty pending queue through every reachable exit suffix. A delivery after EQ2 is then impossible. The [separate width-128 source client](Proofs/HostGeometry.lean) checks the two corresponding physical columns and first-round dispatch SET2 and combine SET3/EQ3. The S4 fixture has two columns and uses EQ2 in both modes. A whole-grid DRF theorem, the full 128-column host run and the FP8 branch remain open.

## Local helper and gather-index correctness (K5 and K7)

[LocalHelpers.lean](Proofs/LocalHelpers.lean) proves the two event-free local kernels over their complete quoted bodies in [Kernels.lean](Kernels.lean), under real (dtype-erased) integer semantics (no floating-point claim; [#1207](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1207)):

- **K5 (`ceil_div`, T04:78–79):** `ceil_div_is_local_helper` identifies K5 with the helper expanded by `with_local_jit_helpers`. `k5_ceil_div_int_correct` and `k5_ceil_div_nat_correct` prove that for every `a ≥ 0` and `b > 0` (covering K6's `ceil_div(num_rows_cur_block, BM)` loop bounds at `T04:198, 223`; K7's host grid uses `triton.cdiv` at `T04:321`, covered separately by `cdiv_covers`), executing the expanded helper produces `(a + b - 1) / b`. In [Tutorial04LocalHelpers.lean](../../../../tests/lean/dist/Tutorial04LocalHelpers.lean), `k5_concrete_client` instantiates this at K6's default `BM = 16`, and `k5_mutated_refuted` proves that a 1-token mutation `(a + b - 0) // b` fails at `a = 16, b = 16` (`2 ≠ 1`).
- **K7 (`calc_gather_index._kernel`, T04:296–313):** `gatherIndexSpec` specifies the host's expected gather index directly from the host sort (`exp_indices.flatten().argsort(stable=True)`, T04:315–316, 485–494): position `row_start + j` receives `(sortedPos (row_start + j)) / topk`. Under the host launch premises (`0 < topk`, `0 < BLOCK_SIZE`, `row_end ≤ ntokens * topk`, `ntokens ≤ 2^31`, `ntokens * topk ≤ gridSize * BLOCK_SIZE`, distinct `scatter_index`/`gather_index` regions `_hDistinct`, and `scatter_index` holding `sortedPos.symm`), `k7_grid_correct` and `k7_host_launch_correct` prove that an ordinary disjoint grid launch (`Kernel.GridLaunchedOrdinary`) exists and that every complete launch writes `gatherIndexSpec` to `gather_index[0 .. row_end - row_start)` while preserving every other memory cell. `_hDistinct : scatter_index ≠ gather_index` is not used by the proof: ordinary launches run every program on the initial memory and do not track reads, so the statement excludes aliased buffers, for which a real launch races (K7 programs store into cells other programs load; e.g., at `ntokens = 3, topk = 1, BLOCK_SIZE = 1, sortedPos = [2, 0, 1]`, sequential execution `p0; p1; p2` on one aliased buffer produces `[2, 0, 0] ≠ [2, 0, 1]`). Other fixed-width signed overflow (`offset`, `ntokens * topk`, `scatter_idx - row_start`, and the host `.int()` of `scatter_index`) is outside the erased integer carrier; `ntokens ≤ 2^31` only keeps the int32 store narrowing exact. In [Tutorial04LocalHelpers.lean](../../../../tests/lean/dist/Tutorial04LocalHelpers.lean), `k7_concrete_client` runs a 2-program launch (`ntokens = 3, topk = 2, BLOCK_SIZE = 4`, exercising masked tail lanes) and `k7_mutated_refuted` refutes a 1-token off-by-one store address mutation (`gather_index + scatter_idx - row_start + 1`, leaving `gather_index[0] = 0 ≠ 2`).

## Reproduction

Run from the repository root with the pinned Lean toolchain:

```sh
python3 bench/dist/tutorials/T04/check_sources.py
lake build bench.dist.tutorials.T04.Kernels tests.lean.dist.Tutorial04HostRead
python3 scripts/check_docs.py
```

## Delivery of a full BF16 row at host geometry

At `BM=16`, `BN=HIDDEN=128` and `act_pos=0`, the first dispatch and combine source cursors both issue a nonblocking transfer for one whole row. The [delivery theorem](Proofs/HostRow.lean) applies to either reciprocal CTA on two ranks. At any signed S4 delivery with the identified pending NBI and no issue-time snapshot, all 128 destination cells equal their corresponding source cells immediately before delivery. Every address outside that destination row keeps its previous value. The S4 delivery rule is independent of launch reach. The separate host-observation race result uses global reach.

The [public client](../../../../tests/lean/dist/Tutorial04HostRow.lean) takes the staged source cells from the compiled kernel prefix and initializes the peer destination to BF16 seven. It executes the selected issue and delivery. PE0/PID1 sends 9, 11 and 17 at columns 0, 1 and 127. PE1/PID0 sends 5, 13 and 17 at those columns. The next row's first cell remains seven in every case. The client also exercises `delivery_values` directly on two reciprocal 128-word dispatch tickets. After the second signed initiation, delivering ticket 1 leaves ticket 2 pending, copies the final word 17, and preserves 7 in the neighboring cell. This run starts at the transfer projection and ends at its delivery. The [first-combine quiet projection](Proofs/HostRowQuiet.lean) connects PE0/PID1's 128-word issue and matching delivery to all 512 issuer quiets on that CTA at global reach. Each physical caller and its GE1 threshold match the quoted b1 wait. The group parks with completion count zero, then fires after ticket 1 delivers. The final column still contains 17 and its untouched neighbor contains 7. More generally, the signed delivery and the immediately following quiet group preserve the sampled row and all cells outside it, even if other tickets remain pending. The 128-word dispatch and its header, the subsequent SET3/EQ3, host observation and whole-grid completion remain open at this width.
