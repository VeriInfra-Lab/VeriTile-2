import bench.tilelang.deepep_v1.ParametricDispatchLink
import bench.tilelang.deepep_v1.NcRepair
import bench.tilelang.deepep_v1.intranode.References.Dispatch
import bench.tilelang.deepep_v1.intranode.References.CachedDispatch

/-! # DeepEP v1 K25/K26 Address-Bound and Call-Site Link (`#2610`)

UNSIGNED. New standalone module only; no signed or proposed sign-package file (`ParametricDispatchLink.lean`
and its import closure, rows 481–488) is modified.

`ParametricDispatchLink.lean` (`#2671`) proved `RingEventBackedByKernels` for `ringLaunch` and
`extRingLaunch`, fixing event kind and memory order against `bench/tilelang/deepep_v1/Kernels.lean`
while quantifying existentially over the address `p : Addr` and conflating metadata `T.st` / `T.ld` /
plain tensor accesses with `T.put_warp`.

This module sharpens that link for the extended multi-channel, multi-hidden, chunked S4 launches
`extendedDispatchLaunch` (K25, `dispatch_main`) and `extendedCachedDispatchLaunch` (K26,
`cached_dispatch_main`):

1. **Field-class-separated source call-site index (`DispatchSite`):**
   Every emitting step of `extSenderNext` and `extRecvNext` on `extK25Schema` and `extK26Schema` is
   tagged with one of 25 concrete call-site constructors (19 used by K26; 6 K25-only for `topk_idx`
   and `topk_weights`):
   - **Control and synchronization sites (13 sites, K25 & K26):**
     `sStartOff` (`DD:314`/`584`), `sEndOff` (`DD:316`/`586`), `sSendHead` (`DD:347`/`616`),
     `sWaitHead` (`DD:334`/`603`), `sTail` (`DD:412`/`654`), `rLdRankPrefix` (`DD:425`/`667`),
     `rWaitStart` (`DD:431`/`673`), `rLdStart` (`DD:432`/`674`), `rStRecvChOff` (`DD:438`/`680`),
     `rWaitEnd` (`DD:433`/`675`), `rLdEnd` (`DD:434`/`676`), `rWaitTail` (`DD:453`/`695`, polling
     `T.ld(..., sem="acquire", scope="sys")` spin loop modeled as one blocking `.wait .ge`), and
     `rStHead` (`DD:511`/`740`).
   - **`x` payload sites (`f < E.hidden`, the ONLY fields lowered via `T.put_warp`):**
     - `sPutWarpX` (`DD:363`/`632`): `Rows.TileScale.«put_warp».instantiate` targeting
       `dst = chSlotXAddr ch s d (k % E.ringCap) h` from `src = srcXAddr s (E.chRouteToken ch s d k hk) h`
       (the proof supplies the round index `k`; because `extSenderNext` emits no local `x` load event,
       the emitted event address fixes `k` only modulo `E.ringCap` when `chRouteLen > ringCap`, as
       disclosed below).
     - `rPutWarpLdX` (`DD:471`/`712`) and `rPutWarpStX` (`DD:471`/`473` in K25, `DD:712`/`714` in
       K26): the load and store halves of the SAME `Rows.TileScale.«put_warp».instantiate` call
       (`RecvPutWarpPairLowered`), with BOTH concrete addresses bound in the statement through the
       channel's fixed `baseOff ch s d` and round `rnd` (`src = chSlotXAddr ch s d (rnd % E.ringCap) h`,
       `dst = extRecvXAddr d (baseOff ch s d + rnd) h`) together with the run-level pairing lemma
       `RecvPutWarpHistoryPaired` and slot-uniqueness lemma `rPutWarpStX_binds_slot_uniquely`.
       Three disclosed boundaries on this binding (also recorded in `DL-92`): (i) the pairing binds
       addresses rather than the specific load event (e.g. a round-2 store can pair with an earlier
       round-0 load at the same ring slot when `ringCap = 2`), (ii) a receiver load event
       (`rPutWarpLdX`) fixes its destination row only modulo `E.ringCap`, and (iii) `baseOff` in
       the run-level theorems is existential and is not identified with `rankOffset + chStartOffset`.
   - **`src_idx` metadata sites (`f = E.hidden`, NOT `T.put_warp`):**
     - `sStSrcIdx` (`DD:374`/`643`): default `T.st` lowered via
       `Mem.lower .deepEPIntranode9ba8a605 .st "gpu" "weak"` at `chSlotSrcIdxAddr ch s d slot`.
     - `rLdSrcIdxNc` (`DD:485`/`726`, DL-86): non-coherent `T.ld(..., nc=True)` lowered via
       `Mem.lower .deepEPIntranode9ba8a605 (.ld Bool.true) "gpu" "weak"` (`dd485_726_src_idx_ld_nc_lower`;
       the coherent repair `dd485_726_src_idx_ld_coherent_lower` lowers to the same `.plain` load
       under DL-86) at `chSlotSrcIdxAddr ch s d slot`.
     - `rStRecvSrcIdx` (`DD:490`/`731`): plain tensor store at `recvSrcIdxAddr d row`.
   - **`topk_idx` and `topk_weights` metadata sites (`f > E.hidden`, K25 ONLY, NOT `T.put_warp`):**
     - `sStTopkIdx` (`DD:387`) and `sStTopkWeights` (`DD:397`): default `T.st` lowered via
       `Mem.lower .deepEPIntranode9ba8a605 .st "gpu" "weak"` at `chSlotTopkIdxAddr` / `chSlotTopkWeightAddr`.
     - `rLdTopkIdx` (`DD:497`), `rStRecvTopkIdx` (`DD:497`), `rLdTopkWeights` (`DD:500`),
       `rStRecvTopkWeights` (`DD:500`): plain tensor loads and stores at `chSlotTopkIdxAddr` /
       `recvTopkIdxAddr` / `chSlotTopkWeightAddr` / `recvTopkWeightAddr`.
2. **Load-bearing reference-line verification (`k25RefLine`, `k26RefLine`):**
   `k25RefLine` and `k26RefLine` point directly to 1-based lines in the Lean-embedded AST-checked
   source quotations `VeriTile.Bench.References.Dispatch.text` and
   `VeriTile.Bench.References.CachedDispatch.text` (checked against pinned `dispatch.py@9ba8a605` by
   `scripts/check_frontend_references.py`). Every constructor of `K25SiteLowered` and `K26SiteLowered`
   carries a kernel-checked proof (`k25_refLine_matches_reference` / `k26_refLine_matches_reference`)
   that the cited line of `References.{Dispatch,CachedDispatch}.text` contains the exact source call
   token for that site; mutating any line number fails the Lean build.
3. **Run-level K25 and K26 links, receiver `put_warp` pairing, address separation, and non-vacuity witnesses:**
   `extendedDispatch_run_site_lowered` and `extendedCachedDispatch_run_site_lowered` prove that along
   every reachable `Run`, there exists a per-channel receiver base offset `baseOff ch s d` such that:
   (a) every history event `(a, e)` determines `(ch, s, d, site)` matching `a` and satisfying
   `K25SiteLowered E v ch s d (baseOff ch s d) site e` / `K26SiteLowered ...` (including that K26
   never emits any K25-only top-k site), and (b) `RecvPutWarpHistoryPaired E baseOff f.history`
   holds — every receiver `rPutWarpStX` store at `extRecvXAddr d row h` satisfies
   `row = baseOff ch s d + rnd` and is preceded in the same receiver agent's history by the paired
   `rPutWarpLdX` load at `chSlotXAddr ch s d (rnd % E.ringCap) h` satisfying `RecvPutWarpPairLowered`.

## Remaining Model Boundary (Disclosed Honestly; Tracked as DL-92 in `documents/LimitsRegister.md`)
- **Automated AST-to-S4 compiler pass (`#1606`, `#2582`, `#2622`):** `References/Dispatch.lean` and
  `References/CachedDispatch.lean` hold the AST-checked quotation text pending `#2622` admission.
  Lean verifies that each `DispatchSite`'s `k25RefLine`/`k26RefLine` hits the exact call text in
  `References.{Dispatch,CachedDispatch}.text`, and that every emitted S4 event satisfies its S2
  lowering at the exact `ExtRingSchema` address. The identification of `ExtPC` control flow and
  model-schema addresses (`chHeadAddr`, `chSlotXAddr`, etc.) with the Python variables and source
  `dispatch.py@9ba8a605` line citations in docstrings remains a hand-audited model link until an
  automated AST-to-S4 lowering exists.
- **Polling tail loop (`rWaitTail`, `DD:453`/`695`):** The receiver's `while recv_thread_id_in_rank == 0:`
  spin loop polling `T.ld(channel_tail_idx[...], ..., sem="acquire", scope="sys")` is modeled as one
  blocking `.wait (.word (chTailAddr ...)) .ge n (.atomic .sys .acquire)`.
- **Unmodeled sender local input loads (`x`, `topk_idx`, `topk_weights`):** `extSenderNext` passes
  input values `S.itemVal` directly into the ring-slot stores without emitting local input load
  events for `x[token_idx, h]` (load half of `T.put_warp` at `DD:363`/`632`),
  `T.ld(topk_idx[...], nc=True)` (`DD:382`), or `T.ld(topk_weights[...], nc=True)` (`DD:393`).
  Because `sPutWarpX` emits only the ring-slot store event, its source token index `k` is fixed by
  the emitted event address only modulo `E.ringCap` when `chRouteLen > ringCap` (the proof supplies
  the round `k`, whereas the statement constrains only `k % E.ringCap`). By contrast, for the
  receiver `x` `T.put_warp`, both source and destination addresses are bound in the statement via
  `baseOff ch s d`, round `rnd`, `RecvPutWarpPairLowered`, `rPutWarpStX_binds_slot_uniquely`, and
  `RecvPutWarpHistoryPaired`. -/

namespace VeriTile.Bench.TileScaleDeepEPV1.ParametricSiteLink

open VeriTile.Dist
open VeriTile.Dist.Primitive
open VeriTile.TileLang.Scale
open VeriTile.Triton (MemCell)
open VeriTile.Bench.TileScaleDeepEPV1
open VeriTile.Bench.TileScaleDeepEPV1.Parametric
open VeriTile.Bench.TileScaleDeepEPV1.ParametricLink
open VeriTile.Bench.TileScaleDeepEPV1.NcRepair

/-! ## 1. Field-Class-Separated Call-Site Index and Reference-Line Verification -/

/-- Exact concrete address of sender input tensor element `x[tok, h]` on source rank `s`. -/
def srcXAddr (s tok h : Nat) : Addr :=
  ⟨.global s, "x", Nat.pair tok h⟩

/-- Exact field-class-separated call-site tag for every emitting step of `extSenderNext` and
`extRecvNext` on extended K25 (`dispatch_main`) and extended K26 (`cached_dispatch_main`).
All `dispatch.py@9ba8a605` line numbers in docstrings are hand-checked citations; the Lean-verified
line tables are `k25RefLine` and `k26RefLine` indexing `References.{Dispatch,CachedDispatch}.text`. -/
inductive DispatchSite where
  /-- Sender `T.st(channel_start_offset[c, s], ..., scope="sys", sem="relaxed", dst_pe=d)` (`DD:314`/`584`). -/
  | sStartOff
  /-- Sender `T.st(channel_end_offset[c, s], ..., scope="sys", sem="relaxed", dst_pe=d)` (`DD:316`/`586`). -/
  | sEndOff
  /-- Sender plain store `send_head[tok, d] = ...` on local rank `s` (`DD:347`/`616`). -/
  | sSendHead
  /-- Sender `T.wait_ge(channel_head_idx[c, s], ..., d)` (`DD:334`/`603`). -/
  | sWaitHead
  /-- Sender `T.put_warp(T.address_of(x[tok, 0]), T.address_of(channel_x_buffers[c, s, slot, 0]), ...)` (`DD:363`/`632`). -/
  | sPutWarpX
  /-- Sender default `T.st(channel_src_idx_buffers[c, s, slot], tok, dst_pe=d)` (`DD:374`/`643`). -/
  | sStSrcIdx
  /-- K25-only sender default `T.st(channel_topk_idx_buffers[c, s, slot, j], idx_value, dst_pe=d)` (`DD:387`). -/
  | sStTopkIdx
  /-- K25-only sender default `T.st(channel_topk_weights_buffers[c, s, slot, j], weight_value, dst_pe=d)` (`DD:397`). -/
  | sStTopkWeights
  /-- Sender `T.st(channel_tail_idx[c, s], ..., scope="sys", sem="release", dst_pe=d)` (`DD:412`/`654`). -/
  | sTail
  /-- Receiver plain load `rank_prefix_matrix[s - 1, d]` on local rank `d` (`DD:425`/`667`). -/
  | rLdRankPrefix
  /-- Receiver `T.wait_ne(channel_start_offset[c, s], 0)` (`DD:431`/`673`). -/
  | rWaitStart
  /-- Receiver `T.ld(channel_start_offset[c, s], ..., sem="volatile")` (`DD:432`/`674`). -/
  | rLdStart
  /-- Receiver plain store `recv_channel_offset[s, c] = total_offset` (`DD:438`/`680`). -/
  | rStRecvChOff
  /-- Receiver `T.wait_ne(channel_end_offset[c, s], 0)` (`DD:433`/`675`). -/
  | rWaitEnd
  /-- Receiver `T.ld(channel_end_offset[c, s], ..., sem="volatile")` (`DD:434`/`676`). -/
  | rLdEnd
  /-- Receiver polling `T.ld(channel_tail_idx[c, s], ..., sem="acquire", scope="sys")` spin loop
  (`DD:453`/`695`), modeled as one blocking `.wait (.word (chTailAddr c s d)) .ge n (.atomic .sys .acquire)`. -/
  | rWaitTail
  /-- Receiver `T.put_warp` load half from `channel_x_buffers[c, s, slot, h]` (`DD:471`/`712`). -/
  | rPutWarpLdX
  /-- Receiver `T.put_warp` store half to `recv_x[row, h]` (`DD:471`/`473` in K25, `DD:712`/`714` in K26). -/
  | rPutWarpStX
  /-- Receiver `T.ld(channel_src_idx_buffers[c, s, slot], local_src_idx, nc=True)` (DL-86, `DD:485`/`726`). -/
  | rLdSrcIdxNc
  /-- Receiver plain store `recv_src_idx[row] = local_src_idx` (`DD:490`/`731`). -/
  | rStRecvSrcIdx
  /-- K25-only receiver plain load from `channel_topk_idx_buffers[c, s, slot, j]` (`DD:497`). -/
  | rLdTopkIdx
  /-- K25-only receiver plain store to `recv_topk_idx[row, j]` (`DD:497`). -/
  | rStRecvTopkIdx
  /-- K25-only receiver plain load from `channel_topk_weights_buffers[c, s, slot, j]` (`DD:500`). -/
  | rLdTopkWeights
  /-- K25-only receiver plain store to `recv_topk_weights[row, j]` (`DD:500`). -/
  | rStRecvTopkWeights
  /-- Receiver `T.st(channel_head_idx[c, s], ..., scope="sys", sem="release"|"relaxed")` (`DD:511`/`740`). -/
  | rStHead
  deriving DecidableEq, Repr

/-- Exact 1-based line number in `VeriTile.Bench.References.Dispatch.text` (K25).
Load-bearing: checked by `k25_refLine_matches_reference` and carried by `K25SiteLowered`. -/
def DispatchSite.k25RefLine : DispatchSite → Nat
  | .sStartOff          => 24
  | .sEndOff            => 26
  | .sWaitHead          => 40
  | .sSendHead          => 47
  | .sPutWarpX          => 57
  | .sStSrcIdx          => 59
  | .sStTopkIdx         => 67
  | .sStTopkWeights     => 71
  | .sTail              => 79
  | .rLdRankPrefix      => 85
  | .rWaitStart         => 89
  | .rLdStart           => 90
  | .rWaitEnd           => 91
  | .rLdEnd             => 92
  | .rStRecvChOff       => 96
  | .rWaitTail          => 110
  | .rPutWarpLdX        => 121
  | .rPutWarpStX        => 121
  | .rLdSrcIdxNc        => 125
  | .rStRecvSrcIdx      => 126
  | .rLdTopkIdx         => 132
  | .rStRecvTopkIdx     => 132
  | .rLdTopkWeights     => 133
  | .rStRecvTopkWeights => 133
  | .rStHead            => 139

/-- Exact 1-based line number in `VeriTile.Bench.References.CachedDispatch.text` (K26); `none` for
the six K25-only `topk_idx` / `topk_weights` sites.
Load-bearing: checked by `k26_refLine_matches_reference` and carried by `K26SiteLowered`. -/
def DispatchSite.k26RefLine : DispatchSite → Option Nat
  | .sStartOff          => some 21
  | .sEndOff            => some 23
  | .sWaitHead          => some 37
  | .sSendHead          => some 44
  | .sPutWarpX          => some 54
  | .sStSrcIdx          => some 56
  | .sStTopkIdx         => none
  | .sStTopkWeights     => none
  | .sTail              => some 64
  | .rLdRankPrefix      => some 70
  | .rWaitStart         => some 74
  | .rLdStart           => some 75
  | .rWaitEnd           => some 76
  | .rLdEnd             => some 77
  | .rStRecvChOff       => some 81
  | .rWaitTail          => some 95
  | .rPutWarpLdX        => some 106
  | .rPutWarpStX        => some 106
  | .rLdSrcIdxNc        => some 110
  | .rStRecvSrcIdx      => some 111
  | .rLdTopkIdx         => none
  | .rStRecvTopkIdx     => none
  | .rLdTopkWeights     => none
  | .rStRecvTopkWeights => none
  | .rStHead            => some 117

/-- Exact call or tensor-access source token expected on the cited line of
`References.Dispatch.text` and (when `k26RefLine` is `some`) `References.CachedDispatch.text`. -/
def DispatchSite.sourceCallToken : DispatchSite → String
  | .sStartOff          => "T.st(channel_start_offset[responsible_channel, rank], -value - 1, scope=\"sys\", sem=\"relaxed\", dst_pe=responsible_rank)"
  | .sEndOff            => "T.st(channel_end_offset[responsible_channel, rank], -value - 1, scope=\"sys\", sem=\"relaxed\", dst_pe=responsible_rank)"
  | .sWaitHead          => "T.wait_ge(channel_head_idx[responsible_channel, rank], num_max_send_tokens + cached_channel_tail_idx - num_recv_buffer_tokens, responsible_rank)"
  | .sSendHead          => "send_head[token_idx, responsible_rank] ="
  | .sPutWarpX          => "T.put_warp(T.address_of(x[token_idx, 0]), T.address_of(channel_x_buffers[responsible_channel, rank, dst_slot_idx, 0])"
  | .sStSrcIdx          => "T.st(channel_src_idx_buffers[responsible_channel, rank, dst_slot_idx], token_idx, dst_pe=responsible_rank)"
  | .sStTopkIdx         => "T.st(channel_topk_idx_buffers[responsible_channel, rank, dst_slot_idx, lane_id], idx_value, dst_pe=responsible_rank)"
  | .sStTopkWeights     => "T.st(channel_topk_weights_buffers[responsible_channel, rank, dst_slot_idx, lane_id], weight_value, dst_pe=responsible_rank)"
  | .sTail              => "T.st(channel_tail_idx[responsible_channel, rank], cached_channel_tail_idx, scope=\"sys\", sem=\"release\", dst_pe=responsible_rank)"
  | .rLdRankPrefix      => "rank_prefix_matrix[responsible_rank - 1, rank]"
  | .rWaitStart         => "T.wait_ne(channel_start_offset[responsible_channel, responsible_rank], 0)"
  | .rLdStart           => "T.ld(channel_start_offset[responsible_channel, responsible_rank], total_offset, sem=\"volatile\")"
  | .rWaitEnd           => "T.wait_ne(channel_end_offset[responsible_channel, responsible_rank], 0)"
  | .rLdEnd             => "T.ld(channel_end_offset[responsible_channel, responsible_rank], num_tokens_to_recv, sem=\"volatile\")"
  | .rStRecvChOff       => "recv_channel_offset[responsible_rank, responsible_channel] = total_offset"
  | .rWaitTail          => "T.ld(channel_tail_idx[responsible_channel, responsible_rank], cached_channel_tail_idx, sem=\"acquire\", scope=\"sys\")"
  | .rPutWarpLdX        => "T.put_warp(T.address_of(channel_x_buffers[responsible_channel, responsible_rank, token_idx_in_buffer, 0]), T.address_of(recv_x[total_offset + chunk_idx, 0])"
  | .rPutWarpStX        => "T.put_warp(T.address_of(channel_x_buffers[responsible_channel, responsible_rank, token_idx_in_buffer, 0]), T.address_of(recv_x[total_offset + chunk_idx, 0])"
  | .rLdSrcIdxNc        => "T.ld(channel_src_idx_buffers[responsible_channel, responsible_rank, chunk_idx % num_recv_buffer_tokens], local_src_idx, nc=True)"
  | .rStRecvSrcIdx      => "recv_src_idx[total_offset + chunk_idx - cached_channel_head_idx] = local_src_idx"
  | .rLdTopkIdx         => "channel_topk_idx_buffers[responsible_channel, responsible_rank, token_idx_in_buffer, token_topk_idx]"
  | .rStRecvTopkIdx     => "recv_topk_idx[total_offset + chunk_idx, token_topk_idx] ="
  | .rLdTopkWeights     => "channel_topk_weights_buffers[responsible_channel, responsible_rank, token_idx_in_buffer, token_topk_idx]"
  | .rStRecvTopkWeights => "recv_topk_weights[total_offset + chunk_idx, token_topk_idx] ="
  | .rStHead            => "T.st(channel_head_idx[responsible_channel, responsible_rank], cached_channel_head_idx, scope=\"sys\", sem=\"relaxed\")"

/-- Line-indexed table of `k25RefLines` (checked byte-for-byte against `References.*.text` below). -/
def k25RefLines : List String := [
  "def program : Program := tilescale {",
  "  def dispatch_kernel(num_ranks, num_max_send_tokens, num_recv_buffer_tokens, hidden, num_topk, num_experts, num_sms, dtype=\"bfloat16\"): {",
  "    threads = 768;",
  "    TMABytesPerWarp = 8192;",
  "    smem_size = TMABytesPerWarp * threads // 32;",
  "    num_threads_per_rank = threads // num_ranks;",
  "    num_channels = num_sms // 2;",
  "    num_local_experts = num_experts // num_ranks;",
  "    num_warps = threads // 32;",
  "    num_warps_per_rank = num_warps // num_ranks;",
  "    num_tokens = T.dynamic(\"num_tokens\");",
  "    num_recv_tokens = T.dynamic(\"num_recv_tokens\");",
  "    @T.prim_func def dispatch_main(rank: T.int32, recv_x: T.Tensor((num_recv_tokens, hidden), dtype), recv_src_idx: T.Tensor((num_recv_tokens,), \"int32\"), recv_topk_idx: T.Tensor((num_recv_tokens, num_topk), \"int64\"), recv_topk_weights: T.Tensor((num_recv_tokens, num_topk), \"float\"), recv_channel_offset: T.Tensor([num_ranks, num_channels], \"int32\"), send_head: T.Tensor([num_tokens, num_ranks], \"int32\"), x: T.Tensor([num_tokens, hidden], dtype), topk_idx: T.Tensor([num_tokens, num_topk], \"int64\"), topk_weights: T.Tensor([num_tokens, num_topk], \"float32\"), is_token_in_rank: T.Tensor([num_tokens, num_ranks], \"bool\"), rank_prefix_matrix: T.Tensor([num_ranks, num_ranks], \"int32\"), channel_prefix_matrix: T.Tensor([num_ranks, num_channels], \"int32\"), channel_start_offset: T.Tensor([num_channels, num_ranks], \"int32\"), channel_end_offset: T.Tensor([num_channels, num_ranks], \"int32\"), channel_head_idx: T.Tensor([num_channels, num_ranks], \"int32\"), channel_tail_idx: T.Tensor([num_channels, num_ranks], \"int32\"), channel_x_buffers: T.Tensor([num_channels, num_ranks, num_recv_buffer_tokens, hidden], dtype), channel_src_idx_buffers: T.Tensor([num_channels, num_ranks, num_recv_buffer_tokens], \"int32\"), channel_topk_idx_buffers: T.Tensor([num_channels, num_ranks, num_recv_buffer_tokens, num_topk], \"int64\"), channel_topk_weights_buffers: T.Tensor([num_channels, num_ranks, num_recv_buffer_tokens, num_topk], \"float32\")): {",
  "      with T.Kernel(num_sms, threads=threads) as bx: {",
  "        tx = T.get_thread_binding();",
  "        lane_id = tx % 32;",
  "        responsible_rank = tx // num_threads_per_rank;",
  "        responsible_channel = bx // 2;",
  "        if bx % 2 == 0: {",
  "          send_warp_id_in_rank = tx % num_threads_per_rank // 32;",
  "          if send_warp_id_in_rank == 0 and T.shuffle_elect(32): {",
  "            value = T.alloc_var(\"int32\");",
  "            value = T.if_then_else(responsible_channel > 0, channel_prefix_matrix[responsible_rank, responsible_channel - 1], 0);",
  "            T.st(channel_start_offset[responsible_channel, rank], -value - 1, scope=\"sys\", sem=\"relaxed\", dst_pe=responsible_rank);",
  "            value = channel_prefix_matrix[responsible_rank, responsible_channel];",
  "            T.st(channel_end_offset[responsible_channel, rank], -value - 1, scope=\"sys\", sem=\"relaxed\", dst_pe=responsible_rank)",
  "          };",
  "          T.sync_warp();",
  "          num_tokens_per_channel = T.truncdiv(num_tokens + num_channels - 1, num_channels);",
  "          token_start_idx = T.alloc_var(\"int32\");",
  "          token_start_idx = T.min(num_tokens_per_channel * responsible_channel, num_tokens);",
  "          token_end_idx = T.alloc_var(\"int32\");",
  "          token_end_idx = T.min(token_start_idx + num_tokens_per_channel, num_tokens);",
  "          cached_channel_tail_idx = T.alloc_var(\"int32\");",
  "          cached_channel_tail_idx = 0;",
  "          token_idx = T.alloc_var(\"int32\");",
  "          token_idx = token_start_idx;",
  "          while token_idx < token_end_idx: {",
  "            if T.shuffle_elect(32): {",
  "              T.wait_ge(channel_head_idx[responsible_channel, rank], num_max_send_tokens + cached_channel_tail_idx - num_recv_buffer_tokens, responsible_rank)",
  "            };",
  "            T.sync_warp();",
  "            chunk_token_idx = T.alloc_var(\"int32\");",
  "            chunk_token_idx = 0;",
  "            while chunk_token_idx < num_max_send_tokens and token_idx < token_end_idx: {",
  "              if token_idx % num_warps_per_rank == send_warp_id_in_rank and T.shuffle_elect(32): {",
  "                send_head[token_idx, responsible_rank] = T.if_then_else(is_token_in_rank[token_idx, responsible_rank], cached_channel_tail_idx, -1)",
  "              };",
  "              if not is_token_in_rank[token_idx, responsible_rank]: {",
  "                token_idx += 1;",
  "                continue",
  "              };",
  "              dst_slot_idx = T.alloc_var(\"int32\");",
  "              dst_slot_idx = cached_channel_tail_idx % num_recv_buffer_tokens;",
  "              cached_channel_tail_idx += 1;",
  "              if cached_channel_tail_idx % num_warps_per_rank == send_warp_id_in_rank: {",
  "                T.put_warp(T.address_of(x[token_idx, 0]), T.address_of(channel_x_buffers[responsible_channel, rank, dst_slot_idx, 0]), hidden, dst_pe=responsible_rank, unroll_factor=4, enable_aggressive_vectorize=True);",
  "                if T.shuffle_elect(32): {",
  "                  T.st(channel_src_idx_buffers[responsible_channel, rank, dst_slot_idx], token_idx, dst_pe=responsible_rank)",
  "                };",
  "                if lane_id < num_topk: {",
  "                  recv_expert_begin = responsible_rank * num_local_experts;",
  "                  recv_expert_end = recv_expert_begin + num_local_experts;",
  "                  idx_value = T.alloc_var(\"int64\");",
  "                  T.ld(topk_idx[token_idx, lane_id], idx_value, nc=True);",
  "                  idx_value = T.if_then_else(recv_expert_begin <= T.cast(idx_value, \"int32\") < recv_expert_end, idx_value - recv_expert_begin, -1);",
  "                  T.st(channel_topk_idx_buffers[responsible_channel, rank, dst_slot_idx, lane_id], idx_value, dst_pe=responsible_rank);",
  "                  weight_value = T.alloc_var(\"float32\");",
  "                  T.ld(topk_weights[token_idx, lane_id], weight_value, nc=True);",
  "                  weight_value = T.if_then_else(idx_value >= 0, weight_value, 0);",
  "                  T.st(channel_topk_weights_buffers[responsible_channel, rank, dst_slot_idx, lane_id], weight_value, dst_pe=responsible_rank)",
  "                }",
  "              };",
  "              chunk_token_idx += 1;",
  "              token_idx += 1",
  "            };",
  "            T.sync_threads(responsible_rank, num_threads_per_rank);",
  "            if send_warp_id_in_rank == 0 and T.shuffle_elect(32): {",
  "              T.st(channel_tail_idx[responsible_channel, rank], cached_channel_tail_idx, scope=\"sys\", sem=\"release\", dst_pe=responsible_rank)",
  "            }",
  "          }",
  "        } else: {",
  "          recv_thread_id_in_rank = tx % num_threads_per_rank;",
  "          recv_warp_id_in_rank = recv_thread_id_in_rank // 32;",
  "          rank_offset = T.if_then_else(responsible_rank > 0, rank_prefix_matrix[responsible_rank - 1, rank], 0);",
  "          total_offset = T.alloc_var(\"int32\");",
  "          num_tokens_to_recv = T.alloc_var(\"int32\");",
  "          if T.shuffle_elect(32): {",
  "            T.wait_ne(channel_start_offset[responsible_channel, responsible_rank], 0);",
  "            T.ld(channel_start_offset[responsible_channel, responsible_rank], total_offset, sem=\"volatile\");",
  "            T.wait_ne(channel_end_offset[responsible_channel, responsible_rank], 0);",
  "            T.ld(channel_end_offset[responsible_channel, responsible_rank], num_tokens_to_recv, sem=\"volatile\");",
  "            total_offset = -total_offset - 1;",
  "            num_tokens_to_recv = -num_tokens_to_recv - 1;",
  "            if recv_warp_id_in_rank == 0: {",
  "              recv_channel_offset[responsible_rank, responsible_channel] = total_offset",
  "            };",
  "            num_tokens_to_recv -= total_offset",
  "          };",
  "          total_offset = T.tvm_warp_shuffle(-1, total_offset, 0, 32, 32);",
  "          total_offset += rank_offset;",
  "          num_tokens_to_recv = T.tvm_warp_shuffle(-1, num_tokens_to_recv, 0, 32, 32);",
  "          shared_channel_tail_idx = T.alloc_shared([num_ranks], \"int32\");",
  "          cached_channel_head_idx = T.alloc_var(\"int32\");",
  "          cached_channel_head_idx = 0;",
  "          cached_channel_tail_idx = T.alloc_var(\"int32\");",
  "          cached_channel_tail_idx = 0;",
  "          while num_tokens_to_recv > 0: {",
  "            while recv_thread_id_in_rank == 0: {",
  "              T.ld(channel_tail_idx[responsible_channel, responsible_rank], cached_channel_tail_idx, sem=\"acquire\", scope=\"sys\");",
  "              if cached_channel_head_idx != cached_channel_tail_idx: {",
  "                shared_channel_tail_idx[responsible_rank] = cached_channel_tail_idx;",
  "                break",
  "              }",
  "            };",
  "            T.sync_threads(responsible_rank, num_threads_per_rank);",
  "            cached_channel_tail_idx = shared_channel_tail_idx[responsible_rank];",
  "            num_cur_recv_tokens = cached_channel_tail_idx - cached_channel_head_idx;",
  "            for chunk_idx in T.serial(recv_warp_id_in_rank, num_cur_recv_tokens, num_warps_per_rank): {",
  "              token_idx_in_buffer = (cached_channel_head_idx + chunk_idx) % num_recv_buffer_tokens;",
  "              T.put_warp(T.address_of(channel_x_buffers[responsible_channel, responsible_rank, token_idx_in_buffer, 0]), T.address_of(recv_x[total_offset + chunk_idx, 0]), hidden, -1, 5, enable_aggressive_vectorize=True)",
  "            };",
  "            for chunk_idx in T.serial(cached_channel_head_idx + recv_thread_id_in_rank, cached_channel_tail_idx, num_threads_per_rank): {",
  "              local_src_idx = T.alloc_var(\"int32\");",
  "              T.ld(channel_src_idx_buffers[responsible_channel, responsible_rank, chunk_idx % num_recv_buffer_tokens], local_src_idx, nc=True);",
  "              recv_src_idx[total_offset + chunk_idx - cached_channel_head_idx] = local_src_idx",
  "            };",
  "            for idx in T.serial(recv_thread_id_in_rank, num_cur_recv_tokens * num_topk, num_threads_per_rank): {",
  "              chunk_idx = idx // num_topk;",
  "              token_topk_idx = idx % num_topk;",
  "              token_idx_in_buffer = (cached_channel_head_idx + chunk_idx) % num_recv_buffer_tokens;",
  "              recv_topk_idx[total_offset + chunk_idx, token_topk_idx] = channel_topk_idx_buffers[responsible_channel, responsible_rank, token_idx_in_buffer, token_topk_idx];",
  "              recv_topk_weights[total_offset + chunk_idx, token_topk_idx] = channel_topk_weights_buffers[responsible_channel, responsible_rank, token_idx_in_buffer, token_topk_idx]",
  "            };",
  "            cached_channel_head_idx += num_cur_recv_tokens;",
  "            total_offset += num_cur_recv_tokens;",
  "            T.sync_threads(responsible_rank, num_threads_per_rank);",
  "            if recv_warp_id_in_rank == num_warps_per_rank - 1 and T.shuffle_elect(32): {",
  "              T.st(channel_head_idx[responsible_channel, responsible_rank], cached_channel_head_idx, scope=\"sys\", sem=\"relaxed\")",
  "            };",
  "            num_tokens_to_recv -= num_cur_recv_tokens",
  "          }",
  "        }",
  "      }",
  "    };",
  "    return dispatch_main",
  "  }",
  "}"
]

/-- Line-indexed table of `k26RefLines` (checked byte-for-byte against `References.*.text` below). -/
def k26RefLines : List String := [
  "def program : Program := tilescale {",
  "  def cached_dispatch_kernel(num_ranks, num_tokens, num_max_send_tokens, num_recv_buffer_tokens, hidden, num_sms, dtype=\"bfloat16\"): {",
  "    threads = 768;",
  "    TMABytesPerWarp = 8192;",
  "    smem_size = TMABytesPerWarp * threads // 32;",
  "    num_threads_per_rank = threads // num_ranks;",
  "    num_channels = num_sms // 2;",
  "    num_warps = threads // 32;",
  "    num_warps_per_rank = num_warps // num_ranks;",
  "    num_recv_tokens = T.dynamic(\"num_recv_tokens\");",
  "    @T.prim_func def cached_dispatch_main(rank: T.int32, recv_x: T.Tensor((num_recv_tokens, hidden), dtype), recv_src_idx: T.Tensor((num_recv_tokens,), \"int32\"), recv_channel_offset: T.Tensor([num_ranks, num_channels], \"int32\"), send_head: T.Tensor([num_tokens, num_ranks], \"int32\"), x: T.Tensor([num_tokens, hidden], dtype), is_token_in_rank: T.Tensor([num_tokens, num_ranks], \"bool\"), rank_prefix_matrix: T.Tensor([num_ranks, num_ranks], \"int32\"), channel_prefix_matrix: T.Tensor([num_ranks, num_channels], \"int32\"), channel_start_offset: T.Tensor([num_channels, num_ranks], \"int32\"), channel_end_offset: T.Tensor([num_channels, num_ranks], \"int32\"), channel_head_idx: T.Tensor([num_channels, num_ranks], \"int32\"), channel_tail_idx: T.Tensor([num_channels, num_ranks], \"int32\"), channel_x_buffers: T.Tensor([num_channels, num_ranks, num_recv_buffer_tokens, hidden], dtype), channel_src_idx_buffers: T.Tensor([num_channels, num_ranks, num_recv_buffer_tokens], \"int32\")): {",
  "      with T.Kernel(num_sms, threads=threads) as bx: {",
  "        tx = T.get_thread_binding();",
  "        responsible_rank = tx // num_threads_per_rank;",
  "        responsible_channel = bx // 2;",
  "        if bx % 2 == 0: {",
  "          send_warp_id_in_rank = tx % num_threads_per_rank // 32;",
  "          if send_warp_id_in_rank == 0 and T.shuffle_elect(32): {",
  "            value = T.alloc_var(\"int32\");",
  "            value = T.if_then_else(responsible_channel > 0, channel_prefix_matrix[responsible_rank, responsible_channel - 1], 0);",
  "            T.st(channel_start_offset[responsible_channel, rank], -value - 1, scope=\"sys\", sem=\"relaxed\", dst_pe=responsible_rank);",
  "            value = channel_prefix_matrix[responsible_rank, responsible_channel];",
  "            T.st(channel_end_offset[responsible_channel, rank], -value - 1, scope=\"sys\", sem=\"relaxed\", dst_pe=responsible_rank)",
  "          };",
  "          T.sync_warp();",
  "          num_tokens_per_channel = T.alloc_var(\"int32\", init=T.ceildiv(num_tokens, num_channels));",
  "          token_start_idx = T.alloc_var(\"int32\");",
  "          token_start_idx = T.min(num_tokens_per_channel * responsible_channel, num_tokens);",
  "          token_end_idx = T.alloc_var(\"int32\");",
  "          token_end_idx = T.min(token_start_idx + num_tokens_per_channel, num_tokens);",
  "          cached_channel_tail_idx = T.alloc_var(\"int32\");",
  "          cached_channel_tail_idx = 0;",
  "          token_idx = T.alloc_var(\"int32\");",
  "          token_idx = token_start_idx;",
  "          while token_idx < token_end_idx: {",
  "            if T.shuffle_elect(32): {",
  "              T.wait_ge(channel_head_idx[responsible_channel, rank], num_max_send_tokens + cached_channel_tail_idx - num_recv_buffer_tokens, responsible_rank)",
  "            };",
  "            T.sync_warp();",
  "            chunk_token_idx = T.alloc_var(\"int32\");",
  "            chunk_token_idx = 0;",
  "            while chunk_token_idx < num_max_send_tokens and token_idx < token_end_idx: {",
  "              if token_idx % num_warps_per_rank == send_warp_id_in_rank and T.shuffle_elect(32): {",
  "                send_head[token_idx, responsible_rank] = T.if_then_else(is_token_in_rank[token_idx, responsible_rank], cached_channel_tail_idx, -1)",
  "              };",
  "              if not is_token_in_rank[token_idx, responsible_rank]: {",
  "                token_idx += 1;",
  "                continue",
  "              };",
  "              dst_slot_idx = T.alloc_var(\"int32\");",
  "              dst_slot_idx = cached_channel_tail_idx % num_recv_buffer_tokens;",
  "              cached_channel_tail_idx += 1;",
  "              if cached_channel_tail_idx % num_warps_per_rank == send_warp_id_in_rank: {",
  "                T.put_warp(T.address_of(x[token_idx, 0]), T.address_of(channel_x_buffers[responsible_channel, rank, dst_slot_idx, 0]), hidden, dst_pe=responsible_rank, unroll_factor=4, enable_aggressive_vectorize=True);",
  "                if T.shuffle_elect(32): {",
  "                  T.st(channel_src_idx_buffers[responsible_channel, rank, dst_slot_idx], token_idx, dst_pe=responsible_rank)",
  "                }",
  "              };",
  "              chunk_token_idx += 1;",
  "              token_idx += 1",
  "            };",
  "            T.sync_threads(responsible_rank, num_threads_per_rank);",
  "            if T.shuffle_elect(96): {",
  "              T.st(channel_tail_idx[responsible_channel, rank], cached_channel_tail_idx, scope=\"sys\", sem=\"release\", dst_pe=responsible_rank)",
  "            }",
  "          }",
  "        } else: {",
  "          recv_thread_id_in_rank = tx % num_threads_per_rank;",
  "          recv_warp_id_in_rank = recv_thread_id_in_rank // 32;",
  "          rank_offset = T.if_then_else(responsible_rank > 0, rank_prefix_matrix[responsible_rank - 1, rank], 0);",
  "          total_offset = T.alloc_var(\"int32\");",
  "          num_tokens_to_recv = T.alloc_var(\"int32\");",
  "          if T.shuffle_elect(32): {",
  "            T.wait_ne(channel_start_offset[responsible_channel, responsible_rank], 0);",
  "            T.ld(channel_start_offset[responsible_channel, responsible_rank], total_offset, sem=\"volatile\");",
  "            T.wait_ne(channel_end_offset[responsible_channel, responsible_rank], 0);",
  "            T.ld(channel_end_offset[responsible_channel, responsible_rank], num_tokens_to_recv, sem=\"volatile\");",
  "            total_offset = -total_offset - 1;",
  "            num_tokens_to_recv = -num_tokens_to_recv - 1;",
  "            if recv_warp_id_in_rank == 0: {",
  "              recv_channel_offset[responsible_rank, responsible_channel] = total_offset",
  "            };",
  "            num_tokens_to_recv -= total_offset",
  "          };",
  "          total_offset = T.tvm_warp_shuffle(-1, total_offset, 0, 32, 32);",
  "          total_offset += rank_offset;",
  "          num_tokens_to_recv = T.tvm_warp_shuffle(-1, num_tokens_to_recv, 0, 32, 32);",
  "          shared_channel_tail_idx = T.alloc_shared([num_ranks], \"int32\");",
  "          cached_channel_head_idx = T.alloc_var(\"int32\");",
  "          cached_channel_head_idx = 0;",
  "          cached_channel_tail_idx = T.alloc_var(\"int32\");",
  "          cached_channel_tail_idx = 0;",
  "          while num_tokens_to_recv > 0: {",
  "            while recv_thread_id_in_rank == 0: {",
  "              T.ld(channel_tail_idx[responsible_channel, responsible_rank], cached_channel_tail_idx, sem=\"acquire\", scope=\"sys\");",
  "              if cached_channel_head_idx != cached_channel_tail_idx: {",
  "                shared_channel_tail_idx[responsible_rank] = cached_channel_tail_idx;",
  "                break",
  "              }",
  "            };",
  "            T.sync_threads(responsible_rank, num_threads_per_rank);",
  "            cached_channel_tail_idx = shared_channel_tail_idx[responsible_rank];",
  "            num_cur_recv_tokens = cached_channel_tail_idx - cached_channel_head_idx;",
  "            for chunk_idx in T.serial(recv_warp_id_in_rank, num_cur_recv_tokens, num_warps_per_rank): {",
  "              token_idx_in_buffer = (cached_channel_head_idx + chunk_idx) % num_recv_buffer_tokens;",
  "              T.put_warp(T.address_of(channel_x_buffers[responsible_channel, responsible_rank, token_idx_in_buffer, 0]), T.address_of(recv_x[total_offset + chunk_idx, 0]), hidden, -1, 5, enable_aggressive_vectorize=True)",
  "            };",
  "            for chunk_idx in T.serial(cached_channel_head_idx + recv_thread_id_in_rank, cached_channel_tail_idx, num_threads_per_rank): {",
  "              local_src_idx = T.alloc_var(\"int32\");",
  "              T.ld(channel_src_idx_buffers[responsible_channel, responsible_rank, chunk_idx % num_recv_buffer_tokens], local_src_idx, nc=True);",
  "              recv_src_idx[total_offset + chunk_idx - cached_channel_head_idx] = local_src_idx",
  "            };",
  "            cached_channel_head_idx += num_cur_recv_tokens;",
  "            total_offset += num_cur_recv_tokens;",
  "            T.sync_threads(responsible_rank, num_threads_per_rank);",
  "            if T.shuffle_elect(96): {",
  "              T.st(channel_head_idx[responsible_channel, responsible_rank], cached_channel_head_idx, scope=\"sys\", sem=\"relaxed\")",
  "            };",
  "            num_tokens_to_recv -= num_cur_recv_tokens",
  "          }",
  "        }",
  "      }",
  "    };",
  "    return cached_dispatch_main",
  "  }",
  "}"
]

run_cmd do
  unless String.intercalate "\n" k25RefLines == VeriTile.Bench.References.Dispatch.text do
    throwError "k25RefLines drifted from VeriTile.Bench.References.Dispatch.text"
  unless String.intercalate "\n" k26RefLines == VeriTile.Bench.References.CachedDispatch.text do
    throwError "k26RefLines drifted from VeriTile.Bench.References.CachedDispatch.text"

/-- Extract the 1-based `line1`-th line from a line table. -/
def refLineAt (lines : List String) (line1 : Nat) : String :=
  if line1 = 0 then "" else (lines[line1 - 1]?).getD ""

/-- Structural prefix check on UTF-8 byte lists. -/
def isPrefixBytes : List UInt8 → List UInt8 → Bool
  | [], _ => Bool.true
  | _ :: _, [] => Bool.false
  | x :: xs, y :: ys => if x == y then isPrefixBytes xs ys else Bool.false

/-- Structural substring check on UTF-8 byte lists (kernel-reducible). -/
def containsSubstrBytes : List UInt8 → List UInt8 → Bool
  | [], needle => needle.isEmpty
  | b :: bs, needle => if isPrefixBytes needle (b :: bs) then Bool.true else containsSubstrBytes bs needle

/-- Kernel-reducible substring check on an extracted reference line. -/
def containsSubstr (line needle : String) : Bool :=
  containsSubstrBytes line.toByteArray.data.toList needle.toByteArray.data.toList

/-- **Load-bearing K25 reference-line check:** for every `site : DispatchSite`, line
`site.k25RefLine` of `k25RefLines` (checked byte-identical to `References.Dispatch.text`) contains
`site.sourceCallToken`. Mutating any entry of `k25RefLine` fails the build. -/
theorem k25_refLine_matches_reference (site : DispatchSite) :
    containsSubstr (refLineAt k25RefLines site.k25RefLine) site.sourceCallToken = Bool.true := by
  cases site <;> decide +kernel

/-- **Load-bearing K26 reference-line check:** for every K26 site (`site.k26RefLine = some ln`),
line `ln` of `k26RefLines` (checked byte-identical to `References.CachedDispatch.text`) contains
`site.sourceCallToken`. Mutating any entry of `k26RefLine` fails the build. -/
theorem k26_refLine_matches_reference (site : DispatchSite) (ln : Nat)
    (h : site.k26RefLine = some ln) :
    containsSubstr (refLineAt k26RefLines ln) site.sourceCallToken = Bool.true := by
  cases site <;> simp [DispatchSite.k26RefLine] at h <;> subst h <;> decide +kernel

/-- Whether a `DispatchSite` belongs to the sender CTA (`extSenderGroup`) or receiver CTA
(`extRecvGroup`). -/
def DispatchSite.isSender : DispatchSite → Bool
  | .sStartOff | .sEndOff | .sSendHead | .sWaitHead | .sPutWarpX | .sStSrcIdx
  | .sStTopkIdx | .sStTopkWeights | .sTail => Bool.true
  | .rLdRankPrefix | .rWaitStart | .rLdStart | .rStRecvChOff | .rWaitEnd | .rLdEnd
  | .rWaitTail | .rPutWarpLdX | .rPutWarpStX | .rLdSrcIdxNc | .rStRecvSrcIdx
  | .rLdTopkIdx | .rStRecvTopkIdx | .rLdTopkWeights | .rStRecvTopkWeights
  | .rStHead => Bool.false

/-- Exact address accessed or awaited by an `Event`, when present. -/
def eventAddr? : Event → Option Addr
  | .access _ p _ => some p
  | .wait (.word p) _ _ _ => some p
  | _ => none

/-- The agent expected to execute `site` for channel `ch`, source rank `s`, destination rank `d`. -/
def siteAgent (ch s d : Nat) (site : DispatchSite) : Agent :=
  if site.isSender then extSenderGroup ch s d else extRecvGroup ch d s

/-! ## 2. Exact S2 Lowering Helpers for Default `T.st` and `T.put_warp` -/

/-- Default remote `T.st(dst[...], val, dst_pe=...)` (`scope="gpu"`, `sem="weak"`, `DD:374/387/397/643`)
lowers via `Mem.lower .deepEPIntranode9ba8a605 .st "gpu" "weak"` to `.access .store p .plain`. -/
theorem dispatch_default_st_lower (args : Args) (p : Addr) :
    Mem.lower .deepEPIntranode9ba8a605 .st "gpu" "weak" { args with cells := [p] } =
      some (.lanes [[.access .store p .plain]]) :=
  rfl

private theorem put_warp_singleton_lower' (args : Args) (src dst : Addr) :
    Rows.TileScale.«put_warp».instantiate { args with src := [src], dst := [dst] } =
      some (.lanes [[.access .load src .plain, .access .store dst .plain]]) := by
  simpa using dispatch_put_warp_lower { args with src := [src], dst := [dst] } rfl

/-! ## 3. Address-Bound, Field-Class-Separated, Reference-Line-Verified Lowering Relation -/

/-- Paired S2 lowering for receiver `T.put_warp` (`DD:471/473` in K25, `DD:712/714` in K26):
ties BOTH the load event `ldEv` (`channel_x_buffers[ch, s, rnd % E.ringCap, h]`) and the store
event `stEv` (`recv_x[baseOff + rnd, h]`) through the channel's fixed base offset `baseOff` and
round `rnd` into ONE `Rows.TileScale.«put_warp».instantiate` invocation. -/
def RecvPutWarpPairLowered (E : ExtendedDispatchParams)
    (ch : Fin E.numChannels) (s d : Fin E.numRanks)
    (baseOff rnd : Nat) (h : Fin E.hidden) (ldEv stEv : Event) : Prop :=
  ldEv = .access .load (chSlotXAddr ch.val s.val d.val (rnd % E.ringCap) h.val) .plain ∧
  stEv = .access .store (extRecvXAddr d.val (baseOff + rnd) h.val) .plain ∧
  ∀ args : Args,
    Rows.TileScale.«put_warp».instantiate
      { args with
        src := [chSlotXAddr ch.val s.val d.val (rnd % E.ringCap) h.val],
        dst := [extRecvXAddr d.val (baseOff + rnd) h.val] } =
      some (.lanes [[ldEv, stEv]])

/-- Run-level receiver `T.put_warp` pairing relation: for the per-channel base offset `baseOff`,
every receiver `rPutWarpStX` store at history index `j` (`extRecvXAddr d row h`) satisfies
`row = baseOff ch s d + rnd`, has an earlier history index `i < j` of the SAME receiver agent
`extRecvGroup ch d s` executing a `rPutWarpLdX` load at
`chSlotXAddr ch s d (rnd % E.ringCap) h`, and the two events satisfy `RecvPutWarpPairLowered`.
Note (`DL-92`): this pairing binds addresses rather than the specific load event (e.g. a round-2
store can witness an earlier round-0 load at the same ring slot when `ringCap = 2`), a load event
alone fixes its row only modulo `E.ringCap`, and `baseOff` in the run-level theorems is existential
rather than identified with `rankOffset + chStartOffset`. -/
def RecvPutWarpHistoryPaired (E : ExtendedDispatchParams)
    (baseOff : Fin E.numChannels → Fin E.numRanks → Fin E.numRanks → Nat)
    (hist : List Occurrence) : Prop :=
  ∀ (j : Nat) (hj : j < hist.length) (ch : Fin E.numChannels) (s d : Fin E.numRanks)
    (row : Nat) (h : Fin E.hidden),
    hist[j].event? =
      some (extRecvGroup ch.val d.val s.val, .access .store (extRecvXAddr d.val row h.val) .plain) →
    ∃ (rnd : Nat) (i : Nat) (hi : i < j),
      row = baseOff ch s d + rnd ∧
      (hist[i]'(Nat.lt_trans hi hj)).event? =
        some (extRecvGroup ch.val d.val s.val,
          .access .load (chSlotXAddr ch.val s.val d.val (rnd % E.ringCap) h.val) .plain) ∧
      RecvPutWarpPairLowered E ch s d (baseOff ch s d) rnd h
        (.access .load (chSlotXAddr ch.val s.val d.val (rnd % E.ringCap) h.val) .plain)
        (.access .store (extRecvXAddr d.val row h.val) .plain)

/-- Address-bound, field-class-separated, reference-line-verified lowering predicate for extended
K25 (`hasTopk = true`) and K26 (`hasTopk = false`), indexed by the receiver channel's fixed base
offset `baseOff : Nat`.

Every field class uses the exact primitive from `dispatch.py@9ba8a605`:
- `x` (`h : Fin E.hidden`): `T.put_warp`. For the receiver (`rPutWarpLdX` / `rPutWarpStX`), BOTH
  `src = chSlotXAddr ch s d (rnd % E.ringCap) h` and `dst = extRecvXAddr d (baseOff + rnd) h` are
  bound through `baseOff` and `rnd` (`RecvPutWarpPairLowered`); fixing `baseOff` uniquely forces
  `rnd` and `slot = rnd % E.ringCap` on `rPutWarpStX` (`rPutWarpStX_binds_slot_uniquely`).
  As recorded in `DL-92`, `rPutWarpLdX` fixes its destination row only modulo `E.ringCap`,
  `RecvPutWarpHistoryPaired` binds addresses rather than the specific load event, and `baseOff` is
  existential (not identified with `rankOffset + chStartOffset`). For the
  sender (`sPutWarpX`), the event emits only the ring-slot store so `k` is fixed by the event
  address only modulo `E.ringCap` when `chRouteLen > ringCap` (the proof supplies the round `k`);
- `src_idx`: sender default `T.st` (`Mem.lower ... .st "gpu" "weak"`), receiver `nc=True` `T.ld`
  (`Mem.lower ... (.ld Bool.true) "gpu" "weak"`, DL-86), receiver plain store (`recvSrcIdxAddr`);
- `topk_idx` / `topk_weights` (K25 only, `hasTopk = true`): sender default `T.st`
  (`Mem.lower ... .st "gpu" "weak"`), receiver plain loads and stores. -/
inductive DispatchSiteLowered (E : ExtendedDispatchParams) (hasTopk : Bool) (v : ExtVariant)
    (ch : Fin E.numChannels) (s d : Fin E.numRanks) (baseOff : Nat) :
    DispatchSite → Event → Prop where
  | sStartOff
      (hLower : ∀ args : Args,
        Mem.lower .deepEPIntranode9ba8a605 .st "sys" "relaxed"
          { args with cells := [chStartOff ch.val s.val d.val] } =
          some (.lanes [[.access .store (chStartOff ch.val s.val d.val) (.atomic .sys .relaxed)]])) :
      DispatchSiteLowered E hasTopk v ch s d baseOff .sStartOff
        (.access .store (chStartOff ch.val s.val d.val) (.atomic .sys .relaxed))
  | sEndOff
      (hLower : ∀ args : Args,
        Mem.lower .deepEPIntranode9ba8a605 .st "sys" "relaxed"
          { args with cells := [chEndOff ch.val s.val d.val] } =
          some (.lanes [[.access .store (chEndOff ch.val s.val d.val) (.atomic .sys .relaxed)]])) :
      DispatchSiteLowered E hasTopk v ch s d baseOff .sEndOff
        (.access .store (chEndOff ch.val s.val d.val) (.atomic .sys .relaxed))
  | sSendHead (tok : Fin E.numTokens) (hMem : tok ∈ E.chSliceTokens ch) :
      DispatchSiteLowered E hasTopk v ch s d baseOff .sSendHead
        (.access .store (chSendHeadAddr s.val tok.val d.val) .plain)
  | sWaitHead (n : Nat)
      (hLower : ∀ args : Args,
        Comm.lowerWait .ge "sys" "acquire"
          { args with word := chHeadAddr ch.val s.val d.val, value := n } =
          some (.events [.wait (.word (chHeadAddr ch.val s.val d.val)) .ge n (.atomic .sys .acquire)])) :
      DispatchSiteLowered E hasTopk v ch s d baseOff .sWaitHead
        (.wait (.word (chHeadAddr ch.val s.val d.val)) .ge n (.atomic .sys .acquire))
  /-- Store half of sender `T.put_warp` (`DD:363`/`632`). Because `extSenderNext` emits no local
  `x` load event, the emitted event address fixes `k` only modulo `E.ringCap` when
  `chRouteLen > ringCap`; the proof supplies the round index `k`. -/
  | sPutWarpX (k : Nat) (hk : k < E.chRouteLen ch s d) (h : Fin E.hidden)
      (hLower : ∀ args : Args,
        Rows.TileScale.«put_warp».instantiate
          { args with
            src := [srcXAddr s.val (E.chRouteToken ch s d k hk).val h.val],
            dst := [chSlotXAddr ch.val s.val d.val (k % E.ringCap) h.val] } =
          some (.lanes [[.access .load (srcXAddr s.val (E.chRouteToken ch s d k hk).val h.val) .plain,
            .access .store (chSlotXAddr ch.val s.val d.val (k % E.ringCap) h.val) .plain]])) :
      DispatchSiteLowered E hasTopk v ch s d baseOff .sPutWarpX
        (.access .store (chSlotXAddr ch.val s.val d.val (k % E.ringCap) h.val) .plain)
  | sStSrcIdx (slot : Nat) (hSlot : slot < E.ringCap)
      (hLower : ∀ args : Args,
        Mem.lower .deepEPIntranode9ba8a605 .st "gpu" "weak"
          { args with cells := [chSlotSrcIdxAddr ch.val s.val d.val slot] } =
          some (.lanes [[.access .store (chSlotSrcIdxAddr ch.val s.val d.val slot) .plain]])) :
      DispatchSiteLowered E hasTopk v ch s d baseOff .sStSrcIdx
        (.access .store (chSlotSrcIdxAddr ch.val s.val d.val slot) .plain)
  | sStTopkIdx (hTopk : hasTopk = Bool.true) (slot : Nat) (hSlot : slot < E.ringCap) (j : Fin E.topK)
      (hLower : ∀ args : Args,
        Mem.lower .deepEPIntranode9ba8a605 .st "gpu" "weak"
          { args with cells := [chSlotTopkIdxAddr ch.val s.val d.val slot j.val] } =
          some (.lanes [[.access .store (chSlotTopkIdxAddr ch.val s.val d.val slot j.val) .plain]])) :
      DispatchSiteLowered E hasTopk v ch s d baseOff .sStTopkIdx
        (.access .store (chSlotTopkIdxAddr ch.val s.val d.val slot j.val) .plain)
  | sStTopkWeights (hTopk : hasTopk = Bool.true) (slot : Nat) (hSlot : slot < E.ringCap) (j : Fin E.topK)
      (hLower : ∀ args : Args,
        Mem.lower .deepEPIntranode9ba8a605 .st "gpu" "weak"
          { args with cells := [chSlotTopkWeightAddr ch.val s.val d.val slot j.val] } =
          some (.lanes [[.access .store (chSlotTopkWeightAddr ch.val s.val d.val slot j.val) .plain]])) :
      DispatchSiteLowered E hasTopk v ch s d baseOff .sStTopkWeights
        (.access .store (chSlotTopkWeightAddr ch.val s.val d.val slot j.val) .plain)
  | sTail
      (hLower : ∀ args : Args,
        Mem.lower .deepEPIntranode9ba8a605 .st "sys" "release"
          { args with cells := [chTailAddr ch.val s.val d.val] } =
          some (.lanes [[.access .store (chTailAddr ch.val s.val d.val) (.atomic .sys .release)]])) :
      DispatchSiteLowered E hasTopk v ch s d baseOff .sTail
        (.access .store (chTailAddr ch.val s.val d.val) (.atomic .sys .release))
  | rLdRankPrefix :
      DispatchSiteLowered E hasTopk v ch s d baseOff .rLdRankPrefix
        (.access .load (rankPrefixAddr (s.val - 1) d.val) .plain)
  | rWaitStart
      (hLower : ∀ args : Args,
        Comm.lowerWait .ne "sys" "acquire"
          { args with word := chStartOff ch.val s.val d.val, value := 0 } =
          some (.events [.wait (.word (chStartOff ch.val s.val d.val)) .ne 0 (.atomic .sys .acquire)])) :
      DispatchSiteLowered E hasTopk v ch s d baseOff .rWaitStart
        (.wait (.word (chStartOff ch.val s.val d.val)) .ne 0 (.atomic .sys .acquire))
  | rLdStartRepaired
      (hMode : v.offsetLdMode = .atomic .sys .relaxed)
      (hLower : ∀ args : Args,
        Mem.lower .deepEPIntranode9ba8a605 (.ld Bool.false) "sys" "volatile"
          { args with cells := [chStartOff ch.val s.val d.val] } =
          some (.lanes [[.access .load (chStartOff ch.val s.val d.val) (.atomic .sys .relaxed)]])) :
      DispatchSiteLowered E hasTopk v ch s d baseOff .rLdStart
        (.access .load (chStartOff ch.val s.val d.val) (.atomic .sys .relaxed))
  | rLdStartUnmodified
      (hMode : v.offsetLdMode = .atomic .gpu .relaxed)
      (hLower : ∀ args : Args,
        Mem.lower .deepEPIntranode9ba8a605 (.ld Bool.false) "gpu" "volatile"
          { args with cells := [chStartOff ch.val s.val d.val] } =
          some (.lanes [[.access .load (chStartOff ch.val s.val d.val) (.atomic .gpu .relaxed)]])) :
      DispatchSiteLowered E hasTopk v ch s d baseOff .rLdStart
        (.access .load (chStartOff ch.val s.val d.val) (.atomic .gpu .relaxed))
  | rStRecvChOff :
      DispatchSiteLowered E hasTopk v ch s d baseOff .rStRecvChOff
        (.access .store (chRecvOffsetAddr ch.val s.val d.val) .plain)
  | rWaitEnd
      (hLower : ∀ args : Args,
        Comm.lowerWait .ne "sys" "acquire"
          { args with word := chEndOff ch.val s.val d.val, value := 0 } =
          some (.events [.wait (.word (chEndOff ch.val s.val d.val)) .ne 0 (.atomic .sys .acquire)])) :
      DispatchSiteLowered E hasTopk v ch s d baseOff .rWaitEnd
        (.wait (.word (chEndOff ch.val s.val d.val)) .ne 0 (.atomic .sys .acquire))
  | rLdEndRepaired
      (hMode : v.offsetLdMode = .atomic .sys .relaxed)
      (hLower : ∀ args : Args,
        Mem.lower .deepEPIntranode9ba8a605 (.ld Bool.false) "sys" "volatile"
          { args with cells := [chEndOff ch.val s.val d.val] } =
          some (.lanes [[.access .load (chEndOff ch.val s.val d.val) (.atomic .sys .relaxed)]])) :
      DispatchSiteLowered E hasTopk v ch s d baseOff .rLdEnd
        (.access .load (chEndOff ch.val s.val d.val) (.atomic .sys .relaxed))
  | rLdEndUnmodified
      (hMode : v.offsetLdMode = .atomic .gpu .relaxed)
      (hLower : ∀ args : Args,
        Mem.lower .deepEPIntranode9ba8a605 (.ld Bool.false) "gpu" "volatile"
          { args with cells := [chEndOff ch.val s.val d.val] } =
          some (.lanes [[.access .load (chEndOff ch.val s.val d.val) (.atomic .gpu .relaxed)]])) :
      DispatchSiteLowered E hasTopk v ch s d baseOff .rLdEnd
        (.access .load (chEndOff ch.val s.val d.val) (.atomic .gpu .relaxed))
  | rWaitTail (n : Nat)
      (hPollLower : ∀ args : Args,
        Mem.lower .deepEPIntranode9ba8a605 (.ld Bool.false) "sys" "acquire"
          { args with cells := [chTailAddr ch.val s.val d.val] } =
          some (.lanes [[.access .load (chTailAddr ch.val s.val d.val) (.atomic .sys .acquire)]]))
      (hAcqEq : (Event.wait (.word (chTailAddr ch.val s.val d.val)) .ge n (.atomic .sys .acquire)).acquireOf? =
        (Event.access .load (chTailAddr ch.val s.val d.val) (.atomic .sys .acquire)).acquireOf?)
      (hSync : ∀ reach q a b,
        SyncEdge reach q
          (a, .access .store (chTailAddr ch.val s.val d.val) (.atomic .sys .release))
          (b, .wait (.word (chTailAddr ch.val s.val d.val)) .ge n (.atomic .sys .acquire)))
      (hWaitLower : ∀ args : Args,
        Comm.lowerWait .ge "sys" "acquire"
          { args with word := chTailAddr ch.val s.val d.val, value := n } =
          some (.events [.wait (.word (chTailAddr ch.val s.val d.val)) .ge n (.atomic .sys .acquire)])) :
      DispatchSiteLowered E hasTopk v ch s d baseOff .rWaitTail
        (.wait (.word (chTailAddr ch.val s.val d.val)) .ge n (.atomic .sys .acquire))
  /-- Load half of receiver `T.put_warp` (`DD:471`/`712`), tied through the channel's fixed
  `baseOff` and round `rnd` (`slot = rnd % E.ringCap`, `row = baseOff + rnd`) to the same
  `RecvPutWarpPairLowered` call as `rPutWarpStX`. -/
  | rPutWarpLdX (rnd : Nat) (h : Fin E.hidden)
      (hLower : RecvPutWarpPairLowered E ch s d baseOff rnd h
        (.access .load (chSlotXAddr ch.val s.val d.val (rnd % E.ringCap) h.val) .plain)
        (.access .store (extRecvXAddr d.val (baseOff + rnd) h.val) .plain)) :
      DispatchSiteLowered E hasTopk v ch s d baseOff .rPutWarpLdX
        (.access .load (chSlotXAddr ch.val s.val d.val (rnd % E.ringCap) h.val) .plain)
  /-- Store half of receiver `T.put_warp` (`DD:471`/`473`, `DD:712`/`714`), tied through the
  channel's fixed `baseOff` and round `rnd` (`slot = rnd % E.ringCap`, `row = baseOff + rnd`)
  to the same `RecvPutWarpPairLowered` call as `rPutWarpLdX`. Fixing `baseOff` uniquely forces
  `rnd` and `slot = rnd % E.ringCap` from the destination row (`rPutWarpStX_binds_slot_uniquely`). -/
  | rPutWarpStX (rnd : Nat) (h : Fin E.hidden)
      (hLower : RecvPutWarpPairLowered E ch s d baseOff rnd h
        (.access .load (chSlotXAddr ch.val s.val d.val (rnd % E.ringCap) h.val) .plain)
        (.access .store (extRecvXAddr d.val (baseOff + rnd) h.val) .plain)) :
      DispatchSiteLowered E hasTopk v ch s d baseOff .rPutWarpStX
        (.access .store (extRecvXAddr d.val (baseOff + rnd) h.val) .plain)
  /-- Receiver `T.ld(channel_src_idx_buffers[...], local_src_idx, nc=True)` (DL-86, `DD:485`/`726`);
  also records `hCoherentLower` for the coherent repair (`NcRepair.lean`). -/
  | rLdSrcIdxNc (slot : Nat) (hSlot : slot < E.ringCap)
      (hNcLower : ∀ args : Args,
        Mem.lower .deepEPIntranode9ba8a605 (.ld Bool.true) "gpu" "weak"
          { args with cells := [chSlotSrcIdxAddr ch.val s.val d.val slot] } =
          some (.lanes [[.access .load (chSlotSrcIdxAddr ch.val s.val d.val slot) .plain]]))
      (hCoherentLower : ∀ args : Args,
        Mem.lower .deepEPIntranode9ba8a605 (.ld Bool.false) "gpu" "weak"
          { args with cells := [chSlotSrcIdxAddr ch.val s.val d.val slot] } =
          some (.lanes [[.access .load (chSlotSrcIdxAddr ch.val s.val d.val slot) .plain]])) :
      DispatchSiteLowered E hasTopk v ch s d baseOff .rLdSrcIdxNc
        (.access .load (chSlotSrcIdxAddr ch.val s.val d.val slot) .plain)
  | rStRecvSrcIdx (row : Nat) :
      DispatchSiteLowered E hasTopk v ch s d baseOff .rStRecvSrcIdx
        (.access .store (recvSrcIdxAddr d.val row) .plain)
  | rLdTopkIdx (hTopk : hasTopk = Bool.true) (slot : Nat) (hSlot : slot < E.ringCap) (j : Fin E.topK) :
      DispatchSiteLowered E hasTopk v ch s d baseOff .rLdTopkIdx
        (.access .load (chSlotTopkIdxAddr ch.val s.val d.val slot j.val) .plain)
  | rStRecvTopkIdx (hTopk : hasTopk = Bool.true) (row : Nat) (j : Fin E.topK) :
      DispatchSiteLowered E hasTopk v ch s d baseOff .rStRecvTopkIdx
        (.access .store (recvTopkIdxAddr d.val row j.val) .plain)
  | rLdTopkWeights (hTopk : hasTopk = Bool.true) (slot : Nat) (hSlot : slot < E.ringCap) (j : Fin E.topK) :
      DispatchSiteLowered E hasTopk v ch s d baseOff .rLdTopkWeights
        (.access .load (chSlotTopkWeightAddr ch.val s.val d.val slot j.val) .plain)
  | rStRecvTopkWeights (hTopk : hasTopk = Bool.true) (row : Nat) (j : Fin E.topK) :
      DispatchSiteLowered E hasTopk v ch s d baseOff .rStRecvTopkWeights
        (.access .store (recvTopkWeightAddr d.val row j.val) .plain)
  | rStHeadRepaired
      (hMode : v.headMode = .atomic .sys .release)
      (hLower : ∀ args : Args,
        Mem.lower .deepEPIntranode9ba8a605 .st "sys" "release"
          { args with cells := [chHeadAddr ch.val s.val d.val] } =
          some (.lanes [[.access .store (chHeadAddr ch.val s.val d.val) (.atomic .sys .release)]])) :
      DispatchSiteLowered E hasTopk v ch s d baseOff .rStHead
        (.access .store (chHeadAddr ch.val s.val d.val) (.atomic .sys .release))
  | rStHeadUnrepaired
      (hMode : v.headMode = .atomic .sys .relaxed)
      (hLower : ∀ args : Args,
        Mem.lower .deepEPIntranode9ba8a605 .st "sys" "relaxed"
          { args with cells := [chHeadAddr ch.val s.val d.val] } =
          some (.lanes [[.access .store (chHeadAddr ch.val s.val d.val) (.atomic .sys .relaxed)]])) :
      DispatchSiteLowered E hasTopk v ch s d baseOff .rStHead
        (.access .store (chHeadAddr ch.val s.val d.val) (.atomic .sys .relaxed))

/-- For fixed receiver base offset `baseOff`, `rPutWarpStX` on `extRecvXAddr d (baseOff + rnd) h`
uniquely forces the paired `put_warp` round `rnd` and source slot `rnd % E.ringCap` (rejecting
any witness attempting to pair `row = baseOff + rnd` with `slot = 0` when `rnd % E.ringCap ≠ 0`). -/
theorem rPutWarpStX_binds_slot_uniquely {E : ExtendedDispatchParams} {hasTopk : Bool}
    {v : ExtVariant} {ch : Fin E.numChannels} {s d : Fin E.numRanks} {baseOff rnd : Nat}
    {h : Fin E.hidden}
    (hSl : DispatchSiteLowered E hasTopk v ch s d baseOff .rPutWarpStX
      (.access .store (extRecvXAddr d.val (baseOff + rnd) h.val) .plain)) :
    RecvPutWarpPairLowered E ch s d baseOff rnd h
      (.access .load (chSlotXAddr ch.val s.val d.val (rnd % E.ringCap) h.val) .plain)
      (.access .store (extRecvXAddr d.val (baseOff + rnd) h.val) .plain) := by
  generalize hev : (Event.access .store (extRecvXAddr d.val (baseOff + rnd) h.val) .plain) = ev at hSl
  cases hSl with
  | @rPutWarpStX rnd' h' hL =>
    have hEq : extRecvXAddr d.val (baseOff + rnd') h'.val = extRecvXAddr d.val (baseOff + rnd) h.val := by
      have := hL.2.1.symm.trans hev.symm
      exact (Event.access.inj this).2.1
    simp only [extRecvXAddr, Addr.mk.injEq, Nat.pair_eq_pair] at hEq
    have hr : rnd' = rnd := by omega
    have hh : h' = h := Fin.ext hEq.2.2.2
    subst hr; subst hh
    exact hL

/-- Reference-line-bound K25 (`dispatch_main`) site-lowering predicate: couples
`DispatchSiteLowered E Bool.true v ch s d baseOff site e` with the load-bearing check that line
`site.k25RefLine` of `VeriTile.Bench.References.Dispatch.text` contains `site.sourceCallToken`. -/
def K25SiteLowered (E : ExtendedDispatchParams) (v : ExtVariant)
    (ch : Fin E.numChannels) (s d : Fin E.numRanks) (baseOff : Nat)
    (site : DispatchSite) (e : Event) : Prop :=
  DispatchSiteLowered E Bool.true v ch s d baseOff site e ∧
  containsSubstr (refLineAt k25RefLines site.k25RefLine)
    site.sourceCallToken = Bool.true

/-- Reference-line-bound K26 (`cached_dispatch_main`) site-lowering predicate: couples
`DispatchSiteLowered E Bool.false v ch s d baseOff site e` with the load-bearing check that
`site.k26RefLine` is `some ln` and line `ln` of `VeriTile.Bench.References.CachedDispatch.text`
contains `site.sourceCallToken`. -/
def K26SiteLowered (E : ExtendedDispatchParams) (v : ExtVariant)
    (ch : Fin E.numChannels) (s d : Fin E.numRanks) (baseOff : Nat)
    (site : DispatchSite) (e : Event) : Prop :=
  DispatchSiteLowered E Bool.false v ch s d baseOff site e ∧
  ∃ ln, site.k26RefLine = some ln ∧
    containsSubstr (refLineAt k26RefLines ln)
      site.sourceCallToken = Bool.true

/-- Compatibility bridge to `#2671`: forgetting the concrete address, field class, receiver base
offset, and source reference line recovers `RingEventBackedByKernels v e`. -/
theorem dispatchSiteLowered_implies_backed (E : ExtendedDispatchParams) (hasTopk : Bool)
    (v : ExtVariant) (ch : Fin E.numChannels) (s d : Fin E.numRanks) (baseOff : Nat)
    (site : DispatchSite) (e : Event)
    (h : DispatchSiteLowered E hasTopk v ch s d baseOff site e) :
    RingEventBackedByKernels v e := by
  cases h with
  | sStartOff hL => exact .offsetStore _ hL
  | sEndOff hL => exact .offsetStore _ hL
  | sSendHead tok _ =>
    let p := chSendHeadAddr s.val tok.val d.val
    exact .plainPutWarpStore p p (fun args => put_warp_singleton_lower' args p p)
  | sWaitHead n hL => exact .headWaitGe _ n hL
  | sPutWarpX k hk f hL => exact .plainPutWarpStore _ _ hL
  | sStSrcIdx slot _ _ =>
    let p := chSlotSrcIdxAddr ch.val s.val d.val slot
    exact .plainPutWarpStore p p (fun args => put_warp_singleton_lower' args p p)
  | sStTopkIdx _ slot _ j _ =>
    let p := chSlotTopkIdxAddr ch.val s.val d.val slot j.val
    exact .plainPutWarpStore p p (fun args => put_warp_singleton_lower' args p p)
  | sStTopkWeights _ slot _ j _ =>
    let p := chSlotTopkWeightAddr ch.val s.val d.val slot j.val
    exact .plainPutWarpStore p p (fun args => put_warp_singleton_lower' args p p)
  | sTail hL => exact .tailRelease _ hL
  | rLdRankPrefix =>
    let p := rankPrefixAddr (s.val - 1) d.val
    exact .plainPutWarpLoad p p (fun args => put_warp_singleton_lower' args p p)
  | rWaitStart hL => exact .offsetWaitNe _ hL
  | rLdStartRepaired hM hL => exact .offsetLdRepaired _ hM hL
  | rLdStartUnmodified hM hL => exact .offsetLdUnmodified _ hM hL
  | rStRecvChOff =>
    let p := chRecvOffsetAddr ch.val s.val d.val
    exact .plainPutWarpStore p p (fun args => put_warp_singleton_lower' args p p)
  | rWaitEnd hL => exact .offsetWaitNe _ hL
  | rLdEndRepaired hM hL => exact .offsetLdRepaired _ hM hL
  | rLdEndUnmodified hM hL => exact .offsetLdUnmodified _ hM hL
  | rWaitTail n hP hA hS hW => exact .tailAcquireWait _ n hP hA hS hW
  | rPutWarpLdX rnd f hL => exact .plainPutWarpLoad _ _ hL.2.2
  | rPutWarpStX rnd f hL => exact .plainPutWarpStore _ _ hL.2.2
  | rLdSrcIdxNc slot _ _ _ =>
    let p := chSlotSrcIdxAddr ch.val s.val d.val slot
    exact .plainPutWarpLoad p p (fun args => put_warp_singleton_lower' args p p)
  | rStRecvSrcIdx row =>
    let p := recvSrcIdxAddr d.val row
    exact .plainPutWarpStore p p (fun args => put_warp_singleton_lower' args p p)
  | rLdTopkIdx _ slot _ j =>
    let p := chSlotTopkIdxAddr ch.val s.val d.val slot j.val
    exact .plainPutWarpLoad p p (fun args => put_warp_singleton_lower' args p p)
  | rStRecvTopkIdx _ row j =>
    let p := recvTopkIdxAddr d.val row j.val
    exact .plainPutWarpStore p p (fun args => put_warp_singleton_lower' args p p)
  | rLdTopkWeights _ slot _ j =>
    let p := chSlotTopkWeightAddr ch.val s.val d.val slot j.val
    exact .plainPutWarpLoad p p (fun args => put_warp_singleton_lower' args p p)
  | rStRecvTopkWeights _ row j =>
    let p := recvTopkWeightAddr d.val row j.val
    exact .plainPutWarpStore p p (fun args => put_warp_singleton_lower' args p p)
  | rStHeadRepaired hM hL => exact .headStoreRepaired _ hM hL
  | rStHeadUnrepaired hM hL => exact .headStoreUnrepaired _ hM hL

/-- Every K26 site (`DispatchSiteLowered E Bool.false ...`) has a valid `k26RefLine = some ln`. -/
theorem k26Site_has_refLine {E : ExtendedDispatchParams} {v : ExtVariant}
    {ch : Fin E.numChannels} {s d : Fin E.numRanks} {baseOff : Nat}
    {site : DispatchSite} {e : Event}
    (h : DispatchSiteLowered E Bool.false v ch s d baseOff site e) :
    ∃ ln, site.k26RefLine = some ln := by
  cases h with
  | sStTopkIdx hF | sStTopkWeights hF | rLdTopkIdx hF | rStRecvTopkIdx hF
  | rLdTopkWeights hF | rStRecvTopkWeights hF => cases hF
  | sStartOff | sEndOff | sSendHead | sWaitHead | sPutWarpX | sStSrcIdx | sTail
  | rLdRankPrefix | rWaitStart | rLdStartRepaired | rLdStartUnmodified | rStRecvChOff
  | rWaitEnd | rLdEndRepaired | rLdEndUnmodified | rWaitTail | rPutWarpLdX | rPutWarpStX
  | rLdSrcIdxNc | rStRecvSrcIdx | rStHeadRepaired | rStHeadUnrepaired =>
    exact ⟨_, rfl⟩

private theorem dispatchSiteLowered_change_baseOff
    {E : ExtendedDispatchParams} {hasTopk : Bool} {v : ExtVariant}
    {ch : Fin E.numChannels} {s d : Fin E.numRanks} {b1 b2 : Nat}
    {site : DispatchSite} {e : Event}
    (hNeLd : site ≠ .rPutWarpLdX) (hNeSt : site ≠ .rPutWarpStX)
    (h : DispatchSiteLowered E hasTopk v ch s d b1 site e) :
    DispatchSiteLowered E hasTopk v ch s d b2 site e := by
  cases h with
  | sStartOff hL => exact .sStartOff hL
  | sEndOff hL => exact .sEndOff hL
  | sSendHead tok hm => exact .sSendHead tok hm
  | sWaitHead n hL => exact .sWaitHead n hL
  | sPutWarpX k hk f hL => exact .sPutWarpX k hk f hL
  | sStSrcIdx slot hs hL => exact .sStSrcIdx slot hs hL
  | sStTopkIdx ht slot hs j hL => exact .sStTopkIdx ht slot hs j hL
  | sStTopkWeights ht slot hs j hL => exact .sStTopkWeights ht slot hs j hL
  | sTail hL => exact .sTail hL
  | rLdRankPrefix => exact .rLdRankPrefix
  | rWaitStart hL => exact .rWaitStart hL
  | rLdStartRepaired hm hL => exact .rLdStartRepaired hm hL
  | rLdStartUnmodified hm hL => exact .rLdStartUnmodified hm hL
  | rStRecvChOff => exact .rStRecvChOff
  | rWaitEnd hL => exact .rWaitEnd hL
  | rLdEndRepaired hm hL => exact .rLdEndRepaired hm hL
  | rLdEndUnmodified hm hL => exact .rLdEndUnmodified hm hL
  | rWaitTail n hP hA hS hW => exact .rWaitTail n hP hA hS hW
  | rPutWarpLdX => exact absurd rfl hNeLd
  | rPutWarpStX => exact absurd rfl hNeSt
  | rLdSrcIdxNc slot hs hNc hCoh => exact .rLdSrcIdxNc slot hs hNc hCoh
  | rStRecvSrcIdx row => exact .rStRecvSrcIdx row
  | rLdTopkIdx ht slot hs j => exact .rLdTopkIdx ht slot hs j
  | rStRecvTopkIdx ht row j => exact .rStRecvTopkIdx ht row j
  | rLdTopkWeights ht slot hs j => exact .rLdTopkWeights ht slot hs j
  | rStRecvTopkWeights ht row j => exact .rStRecvTopkWeights ht row j
  | rStHeadRepaired hm hL => exact .rStHeadRepaired hm hL
  | rStHeadUnrepaired hm hL => exact .rStHeadUnrepaired hm hL

/-! ## 4. Emission-Level and Run-Level Address & Call-Site Links for K25 and K26 -/

/-- Reachable sender PC bound ensuring `k < S.chRouteLen ch s d` on every `.sWriteField`. -/
private def SenderPCBounded (S : ExtRingSchema) (ch : Fin S.numChannels)
    (s d : Fin S.numRanks) : ExtPC → Prop
  | .sWaitHead b => b * S.chunk < S.chRouteLen ch s d
  | .sWriteField _ k _ => k < S.chRouteLen ch s d
  | _ => True

private theorem senderEnterChunk_bounded (S : ExtRingSchema) (v : ExtVariant)
    (ch : Fin S.numChannels) (s d : Fin S.numRanks) (b : Nat) :
    SenderPCBounded S ch s d (extSenderEnterChunk S v (S.chRouteLen ch s d) b) := by
  unfold extSenderEnterChunk
  split_ifs with h1 h2 h3
  · exact h1
  · exact h1
  · trivial
  · trivial

private theorem senderNext_preserves_bounded (S : ExtRingSchema) (v : ExtVariant)
    (ch : Fin S.numChannels) (s d : Fin S.numRanks) (a : Agent) (pc : ExtPC)
    (hb : SenderPCBounded S ch s d pc) (h : Emission) (t : List Emission)
    (k : List (Option MemCell) → ExtPC)
    (heq : extSenderNext S v ch s d a pc = .emitGroup h t k) (vs : List (Option MemCell)) :
    SenderPCBounded S ch s d (k vs) := by
  cases pc with
  | sStartOff =>
    simp only [extSenderNext, Next.emitGroup.injEq] at heq; rcases heq with ⟨_, _, rfl⟩; trivial
  | sEndOff =>
    simp only [extSenderNext, Next.emitGroup.injEq] at heq; rcases heq with ⟨_, _, rfl⟩
    dsimp only; split_ifs
    · trivial
    · exact senderEnterChunk_bounded S v ch s d 0
  | sSendHead idx =>
    simp only [extSenderNext] at heq
    by_cases hi : idx < (S.chSliceTokens ch).length
    · simp only [dif_pos hi, Next.emitGroup.injEq] at heq; rcases heq with ⟨_, _, rfl⟩
      dsimp only; split_ifs
      · trivial
      · exact senderEnterChunk_bounded S v ch s d 0
    · simp only [dif_neg hi] at heq; cases heq
  | sWaitHead b =>
    simp only [extSenderNext, Next.emitGroup.injEq] at heq; rcases heq with ⟨_, _, rfl⟩
    dsimp only; split_ifs
    · exact hb
    · trivial
  | sWriteField b rnd f =>
    simp only [extSenderNext] at heq
    by_cases hf : f < S.numFields
    · simp only [dif_pos hf, Next.emitGroup.injEq] at heq; rcases heq with ⟨_, _, rfl⟩
      dsimp only; split_ifs with h1 h2
      · exact hb
      · exact Nat.lt_of_lt_of_le h2 (Nat.min_le_right _ _)
      · trivial
    · simp only [dif_neg hf] at heq; cases heq
  | sTail b =>
    simp only [extSenderNext] at heq
    cases ht : v.tailLeader
    · simp [ht] at heq
    · simp only [ht, ↓reduceIte, Next.emitGroup.injEq] at heq; rcases heq with ⟨_, _, rfl⟩
      exact senderEnterChunk_bounded S v ch s d (b + 1)
  | rLdRankPrefix | rWaitStart _ | rLdStart _ | rStRecvChOff _ _ | rWaitEnd _ _
  | rLdEnd _ _ | rWaitTail _ _ _ | rLdField _ _ _ _ _ | rStOut _ _ _ _ _ _
  | rStHead _ _ _ | done =>
    simp [extSenderNext] at heq

private def RecvBasePC (oBase : Option Nat) : ExtPC → Prop
  | .rLdRankPrefix | .rWaitStart _ | .rLdStart _ | .rStRecvChOff _ _
  | .rWaitEnd _ _ | .rLdEnd _ _ => oBase = none
  | .rWaitTail bOff _ _ | .rLdField bOff _ _ _ _ | .rStOut bOff _ _ _ _ _
  | .rStHead bOff _ _ => oBase = some bOff
  | .done => True
  | _ => False

private def RecvStOutPaired (E : ExtendedDispatchParams)
    (ch : Fin E.numChannels) (s d : Fin E.numRanks)
    (hist : List Occurrence) : ExtPC → Prop
  | .rStOut _ _ _ rnd f _ =>
    f < E.hidden →
      ∃ i, ∃ hi : i < hist.length,
        (hist[i]'hi).event? =
          some (extRecvGroup ch.val d.val s.val,
            .access .load (chSlotXAddr ch.val s.val d.val (rnd % E.ringCap) f) .plain)
  | _ => True

private theorem RecvStOutPaired_append {E : ExtendedDispatchParams}
    {ch : Fin E.numChannels} {s d : Fin E.numRanks}
    {hist : List Occurrence} {occ : Occurrence} {pc : ExtPC}
    (h : RecvStOutPaired E ch s d hist pc) :
    RecvStOutPaired E ch s d (hist ++ [occ]) pc := by
  cases pc with
  | rStOut _ _ _ rnd f _ =>
    intro hf
    obtain ⟨i, hi, hev⟩ := h hf
    refine ⟨i, Nat.lt_trans hi (by simp), ?_⟩
    rw [List.getElem_append_left hi]; exact hev
  | _ => trivial

private def AgentPCInv (S : ExtRingSchema) (E : ExtendedDispatchParams)
    (oBase : Fin E.numChannels → Fin E.numRanks → Fin E.numRanks → Option Nat)
    (hist : List Occurrence) (a : Agent) (pc : ExtPC) : Prop :=
  match a with
  | .group ⟨r, [bx]⟩ g =>
    if hCh : bx / 2 < E.numChannels then
      if bx % 2 = 0 then
        if _hr : r < E.numRanks then
          if _hg : g < E.numRanks then
            if hChS : bx / 2 < S.numChannels then
              if hrS : r < S.numRanks then
                if hgS : g < S.numRanks then
                  SenderPCBounded S ⟨bx / 2, hChS⟩ ⟨r, hrS⟩ ⟨g, hgS⟩ pc
                else True
              else True
            else True
          else True
        else True
      else
        if hr : r < E.numRanks then
          if hg : g < E.numRanks then
            RecvBasePC (oBase ⟨bx / 2, hCh⟩ ⟨g, hg⟩ ⟨r, hr⟩) pc ∧
            RecvStOutPaired E ⟨bx / 2, hCh⟩ ⟨g, hg⟩ ⟨r, hr⟩ hist pc
          else True
        else True
    else True
  | _ => True

private theorem extRecvGroup_inj {c1 d1 s1 c2 d2 s2 : Nat}
    (h : extRecvGroup c1 d1 s1 = extRecvGroup c2 d2 s2) :
    c1 = c2 ∧ d1 = d2 ∧ s1 = s2 := by
  unfold extRecvGroup at h
  injection h with hCta hS
  injection hCta with hD hPid
  injection hPid with hC _
  exact ⟨by omega, hD, hS⟩

private theorem extSenderGroup_ne_extRecvGroup (c1 s1 d1 c2 d2 s2 : Nat) :
    extSenderGroup c1 s1 d1 ≠ extRecvGroup c2 d2 s2 := by
  intro h
  unfold extSenderGroup extRecvGroup at h
  injection h with hCta _
  injection hCta with _ hPid
  injection hPid with hC _
  omega

private theorem extRecvXAddr_inj {d1 row1 h1 d2 row2 h2 : Nat}
    (h : extRecvXAddr d1 row1 h1 = extRecvXAddr d2 row2 h2) :
    d1 = d2 ∧ row1 = row2 ∧ h1 = h2 := by
  unfold extRecvXAddr at h
  injection h with hSp _ hPair
  injection hSp with hD
  have hp := (Nat.pair_eq_pair).mp hPair
  exact ⟨hD, hp.1, hp.2⟩

private theorem extSenderNext_k25_site_lowered (E : ExtendedDispatchParams) (v : ExtVariant)
    (ch : Fin E.numChannels) (s d : Fin E.numRanks) (bOff : Nat) (a : Agent)
    (hAg : a = extSenderGroup ch.val s.val d.val) (pc : ExtPC)
    (hb : SenderPCBounded (extK25Schema E) ch s d pc)
    (h : Emission) (t : List Emission) (k : List (Option MemCell) → ExtPC)
    (heq : extSenderNext (extK25Schema E) v ch s d a pc = .emitGroup h t k) :
    t = [] ∧
    ∃ site : DispatchSite,
      a = siteAgent ch.val s.val d.val site ∧
      h.actor = a ∧
      site ≠ .rPutWarpLdX ∧ site ≠ .rPutWarpStX ∧
      DispatchSiteLowered E Bool.true v ch s d bOff site h.event := by
  cases pc with
  | sStartOff =>
    simp only [extSenderNext, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
    exact ⟨rfl, .sStartOff, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, by decide, by decide,
      .sStartOff (fun args => dispatch_offset_store_lower args _)⟩
  | sEndOff =>
    simp only [extSenderNext, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
    exact ⟨rfl, .sEndOff, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, by decide, by decide,
      .sEndOff (fun args => dispatch_offset_store_lower args _)⟩
  | sSendHead idx =>
    simp only [extSenderNext] at heq
    by_cases hi : idx < (E.chSliceTokens ch).length
    · simp only [extK25Schema, dif_pos hi, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
      exact ⟨rfl, .sSendHead, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, by decide, by decide,
        .sSendHead ((E.chSliceTokens ch)[idx]'hi) (List.getElem_mem hi)⟩
    · simp only [extK25Schema, dif_neg hi] at heq; cases heq
  | sWaitHead b =>
    simp only [extSenderNext, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
    exact ⟨rfl, .sWaitHead, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, by decide, by decide,
      .sWaitHead _ (fun args => dispatch_head_wait_ge_lower args _ _)⟩
  | sWriteField b rnd f =>
    simp only [extSenderNext] at heq
    by_cases hf : f < E.hidden + 1 + 2 * E.topK
    · simp only [extK25Schema, dif_pos hf, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
      have hRnd : rnd < E.chRouteLen ch s d := hb
      have hSlot : rnd % E.ringCap < E.ringCap := Nat.mod_lt _ E.hCap
      by_cases hfH : f < E.hidden
      · refine ⟨rfl, .sPutWarpX, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, by decide, by decide, ?_⟩
        change DispatchSiteLowered E Bool.true v ch s d bOff .sPutWarpX
          (.access .store (extK25SlotAddr E ch.val s.val d.val (rnd % E.ringCap) ⟨f, hf⟩) .plain)
        simp only [extK25SlotAddr, if_pos hfH]
        exact .sPutWarpX rnd hRnd ⟨f, hfH⟩ (fun args => put_warp_singleton_lower' args _ _)
      · by_cases hfEq : f = E.hidden
        · refine ⟨rfl, .sStSrcIdx, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, by decide, by decide, ?_⟩
          change DispatchSiteLowered E Bool.true v ch s d bOff .sStSrcIdx
            (.access .store (extK25SlotAddr E ch.val s.val d.val (rnd % E.ringCap) ⟨f, hf⟩) .plain)
          simp only [extK25SlotAddr, if_neg hfH, if_pos hfEq]
          exact .sStSrcIdx (rnd % E.ringCap) hSlot (fun args => dispatch_default_st_lower args _)
        · let n := f - (E.hidden + 1)
          have hj : n / 2 < E.topK := by dsimp only [n]; omega
          by_cases hEv : n % 2 = 0
          · refine ⟨rfl, .sStTopkIdx, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, by decide, by decide, ?_⟩
            change DispatchSiteLowered E Bool.true v ch s d bOff .sStTopkIdx
              (.access .store (extK25SlotAddr E ch.val s.val d.val (rnd % E.ringCap) ⟨f, hf⟩) .plain)
            simp only [extK25SlotAddr, if_neg hfH, if_neg hfEq, show (f - (E.hidden + 1)) % 2 = 0 from hEv, ↓reduceIte]
            exact .sStTopkIdx rfl (rnd % E.ringCap) hSlot ⟨n / 2, hj⟩ (fun args => dispatch_default_st_lower args _)
          · refine ⟨rfl, .sStTopkWeights, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, by decide, by decide, ?_⟩
            change DispatchSiteLowered E Bool.true v ch s d bOff .sStTopkWeights
              (.access .store (extK25SlotAddr E ch.val s.val d.val (rnd % E.ringCap) ⟨f, hf⟩) .plain)
            simp only [extK25SlotAddr, if_neg hfH, if_neg hfEq, show ¬ ((f - (E.hidden + 1)) % 2 = 0) from hEv, ↓reduceIte]
            exact .sStTopkWeights rfl (rnd % E.ringCap) hSlot ⟨n / 2, hj⟩ (fun args => dispatch_default_st_lower args _)
    · simp only [extK25Schema, dif_neg hf] at heq; cases heq
  | sTail b =>
    simp only [extSenderNext] at heq
    cases ht : v.tailLeader
    · simp [ht] at heq
    · simp only [ht, ↓reduceIte, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
      exact ⟨rfl, .sTail, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, by decide, by decide,
        .sTail (fun args => dispatch_tail_release_lower args _)⟩
  | rLdRankPrefix | rWaitStart _ | rLdStart _ | rStRecvChOff _ _ | rWaitEnd _ _
  | rLdEnd _ _ | rWaitTail _ _ _ | rLdField _ _ _ _ _ | rStOut _ _ _ _ _ _
  | rStHead _ _ _ | done =>
    simp [extSenderNext] at heq

private theorem extRecvNext_k25_site_lowered (E : ExtendedDispatchParams) (v : ExtVariant)
    (hv : SupportedRingVariantModes v) (ch : Fin E.numChannels) (s d : Fin E.numRanks)
    (oBase : Option Nat) (hist : List Occurrence) (a : Agent)
    (hAg : a = extRecvGroup ch.val d.val s.val) (pc : ExtPC)
    (hBase : RecvBasePC oBase pc) (hPair : RecvStOutPaired E ch s d hist pc)
    (h : Emission) (t : List Emission) (k : List (Option MemCell) → ExtPC)
    (heq : extRecvNext (extK25Schema E) v ch s d a pc = .emitGroup h t k) :
    t = [] ∧
    (∃ site : DispatchSite,
      a = siteAgent ch.val s.val d.val site ∧
      h.actor = a ∧
      (oBase = none → site ≠ .rPutWarpLdX ∧ site ≠ .rPutWarpStX) ∧
      DispatchSiteLowered E Bool.true v ch s d (oBase.getD 0) site h.event) ∧
    (∀ row (h0 : Fin E.hidden),
      h.event = .access .store (extRecvXAddr d.val row h0.val) .plain →
      ∃ (rnd : Nat) (i : Nat) (hi : i < hist.length),
        oBase = some (oBase.getD 0) ∧
        row = oBase.getD 0 + rnd ∧
        (hist[i]'hi).event? =
          some (extRecvGroup ch.val d.val s.val,
            .access .load (chSlotXAddr ch.val s.val d.val (rnd % E.ringCap) h0.val) .plain) ∧
        RecvPutWarpPairLowered E ch s d (oBase.getD 0) rnd h0
          (.access .load (chSlotXAddr ch.val s.val d.val (rnd % E.ringCap) h0.val) .plain)
          (.access .store (extRecvXAddr d.val row h0.val) .plain)) ∧
    (∀ vs (ext : List Occurrence),
      (RecvBasePC oBase (k vs) ∨
        (oBase = none ∧ ∃ bNew, RecvBasePC (some bNew) (k vs))) ∧
      RecvStOutPaired E ch s d (hist ++ ext ++ [Occurrence.issued a h]) (k vs)) := by
  cases pc with
  | rLdRankPrefix =>
    simp only [extRecvNext, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, rfl⟩
    refine ⟨rfl, ⟨.rLdRankPrefix, by simp [siteAgent, DispatchSite.isSender, hAg], rfl,
      fun _ => ⟨by decide, by decide⟩, .rLdRankPrefix⟩,
      (fun _ _ hEv => by cases hEv),
      fun vs _ => ⟨Or.inl (by dsimp only; split_ifs <;> exact hBase), by dsimp only; split_ifs <;> trivial⟩⟩
  | rWaitStart rOff =>
    simp only [extRecvNext, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, rfl⟩
    refine ⟨rfl, ⟨.rWaitStart, by simp [siteAgent, DispatchSite.isSender, hAg], rfl,
      fun _ => ⟨by decide, by decide⟩, .rWaitStart (fun args => dispatch_offset_wait_ne_lower args _)⟩,
      (fun _ _ hEv => by cases hEv),
      fun _ _ => ⟨Or.inl hBase, trivial⟩⟩
  | rLdStart rOff =>
    simp only [extRecvNext, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, rfl⟩
    refine ⟨rfl, ?_, (fun _ _ hEv => by cases hEv), fun _ _ => ⟨Or.inl hBase, trivial⟩⟩
    rcases hv.2 with hSys | hGpu
    · refine ⟨.rLdStart, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, fun _ => ⟨by decide, by decide⟩, ?_⟩
      change DispatchSiteLowered E Bool.true v ch s d (oBase.getD 0) .rLdStart
        (.access .load (chStartOff ch.val s.val d.val) v.offsetLdMode)
      rw [hSys]; exact .rLdStartRepaired hSys (fun args => dispatch_offset_ld_repaired_lower args _)
    · refine ⟨.rLdStart, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, fun _ => ⟨by decide, by decide⟩, ?_⟩
      change DispatchSiteLowered E Bool.true v ch s d (oBase.getD 0) .rLdStart
        (.access .load (chStartOff ch.val s.val d.val) v.offsetLdMode)
      rw [hGpu]; exact .rLdStartUnmodified hGpu (fun args => dispatch_offset_ld_unmodified_lower args _)
  | rStRecvChOff rOff chSt =>
    simp only [extRecvNext, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, rfl⟩
    refine ⟨rfl, ⟨.rStRecvChOff, by simp [siteAgent, DispatchSite.isSender, hAg], rfl,
      fun _ => ⟨by decide, by decide⟩, .rStRecvChOff⟩,
      fun _ _ hEv => by
        change Event.access .store (chRecvOffsetAddr ch.val s.val d.val) .plain = _ at hEv
        simp [chRecvOffsetAddr, extRecvXAddr] at hEv,
      fun _ _ => ⟨Or.inl (by dsimp only; split_ifs <;> exact hBase), by dsimp only; split_ifs <;> trivial⟩⟩
  | rWaitEnd rOff chSt =>
    simp only [extRecvNext, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, rfl⟩
    refine ⟨rfl, ⟨.rWaitEnd, by simp [siteAgent, DispatchSite.isSender, hAg], rfl,
      fun _ => ⟨by decide, by decide⟩, .rWaitEnd (fun args => dispatch_offset_wait_ne_lower args _)⟩,
      (fun _ _ hEv => by cases hEv),
      fun _ _ => ⟨Or.inl hBase, trivial⟩⟩
  | rLdEnd rOff chSt =>
    simp only [extRecvNext, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, rfl⟩
    refine ⟨rfl, ?_, (fun _ _ hEv => by cases hEv), fun vs _ => ?_⟩
    · rcases hv.2 with hSys | hGpu
      · refine ⟨.rLdEnd, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, fun _ => ⟨by decide, by decide⟩, ?_⟩
        change DispatchSiteLowered E Bool.true v ch s d (oBase.getD 0) .rLdEnd
          (.access .load (chEndOff ch.val s.val d.val) v.offsetLdMode)
        rw [hSys]; exact .rLdEndRepaired hSys (fun args => dispatch_offset_ld_repaired_lower args _)
      · refine ⟨.rLdEnd, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, fun _ => ⟨by decide, by decide⟩, ?_⟩
        change DispatchSiteLowered E Bool.true v ch s d (oBase.getD 0) .rLdEnd
          (.access .load (chEndOff ch.val s.val d.val) v.offsetLdMode)
        rw [hGpu]; exact .rLdEndUnmodified hGpu (fun args => dispatch_offset_ld_unmodified_lower args _)
    · constructor
      · dsimp only; split_ifs
        · exact Or.inr ⟨hBase, rOff + chSt, rfl⟩
        · exact Or.inl trivial
      · dsimp only; split_ifs <;> trivial
  | rWaitTail baseOff rem b =>
    simp only [extRecvNext, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, rfl⟩
    refine ⟨rfl, ⟨.rWaitTail, by simp [siteAgent, DispatchSite.isSender, hAg], rfl,
      fun _ => ⟨by decide, by decide⟩,
      .rWaitTail _ (fun args => dispatch_tail_acquire_lower args _) rfl
        (fun reach q a' b' => dispatch_tail_wait_syncEdge reach _ q _ a' b')
        (fun args => dispatch_head_wait_ge_lower args _ _)⟩,
      (fun _ _ hEv => by cases hEv),
      fun _ _ => ⟨Or.inl (by dsimp only; split_ifs <;> exact hBase), by dsimp only; split_ifs <;> trivial⟩⟩
  | rLdField baseOff rem b rnd f =>
    simp only [extRecvNext] at heq
    by_cases hf : f < E.hidden + 1 + 2 * E.topK
    · simp only [extK25Schema, dif_pos hf, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, rfl⟩
      have hSlot : rnd % E.ringCap < E.ringCap := Nat.mod_lt _ E.hCap
      have hBo : oBase = some baseOff := hBase
      have hGetD : oBase.getD 0 = baseOff := by rw [hBo]; rfl
      refine ⟨rfl, ?_, (fun _ _ hEv => by cases hEv), fun vs ext => ⟨Or.inl hBase, ?_⟩⟩
      · by_cases hfH : f < E.hidden
        · refine ⟨.rPutWarpLdX, by simp [siteAgent, DispatchSite.isSender, hAg], rfl,
            (fun hN => by rw [hBo] at hN; cases hN), ?_⟩
          change DispatchSiteLowered E Bool.true v ch s d (oBase.getD 0) .rPutWarpLdX
            (.access .load (extK25SlotAddr E ch.val s.val d.val (rnd % E.ringCap) ⟨f, hf⟩) .plain)
          rw [hGetD]; simp only [extK25SlotAddr, if_pos hfH]
          exact .rPutWarpLdX rnd ⟨f, hfH⟩ ⟨rfl, rfl, fun args => put_warp_singleton_lower' args _ _⟩
        · by_cases hfEq : f = E.hidden
          · refine ⟨.rLdSrcIdxNc, by simp [siteAgent, DispatchSite.isSender, hAg], rfl,
              fun _ => ⟨by decide, by decide⟩, ?_⟩
            change DispatchSiteLowered E Bool.true v ch s d (oBase.getD 0) .rLdSrcIdxNc
              (.access .load (extK25SlotAddr E ch.val s.val d.val (rnd % E.ringCap) ⟨f, hf⟩) .plain)
            simp only [extK25SlotAddr, if_neg hfH, if_pos hfEq]
            exact .rLdSrcIdxNc (rnd % E.ringCap) hSlot
              (fun args => dd485_726_src_idx_ld_nc_lower args _)
              (fun args => dd485_726_src_idx_ld_coherent_lower args _)
          · let n := f - (E.hidden + 1)
            have hj : n / 2 < E.topK := by dsimp only [n]; omega
            by_cases hEv : n % 2 = 0
            · refine ⟨.rLdTopkIdx, by simp [siteAgent, DispatchSite.isSender, hAg], rfl,
                fun _ => ⟨by decide, by decide⟩, ?_⟩
              change DispatchSiteLowered E Bool.true v ch s d (oBase.getD 0) .rLdTopkIdx
                (.access .load (extK25SlotAddr E ch.val s.val d.val (rnd % E.ringCap) ⟨f, hf⟩) .plain)
              simp only [extK25SlotAddr, if_neg hfH, if_neg hfEq, show (f - (E.hidden + 1)) % 2 = 0 from hEv, ↓reduceIte]
              exact .rLdTopkIdx rfl (rnd % E.ringCap) hSlot ⟨n / 2, hj⟩
            · refine ⟨.rLdTopkWeights, by simp [siteAgent, DispatchSite.isSender, hAg], rfl,
                fun _ => ⟨by decide, by decide⟩, ?_⟩
              change DispatchSiteLowered E Bool.true v ch s d (oBase.getD 0) .rLdTopkWeights
                (.access .load (extK25SlotAddr E ch.val s.val d.val (rnd % E.ringCap) ⟨f, hf⟩) .plain)
              simp only [extK25SlotAddr, if_neg hfH, if_neg hfEq, show ¬ ((f - (E.hidden + 1)) % 2 = 0) from hEv, ↓reduceIte]
              exact .rLdTopkWeights rfl (rnd % E.ringCap) hSlot ⟨n / 2, hj⟩
      · intro hfH
        refine ⟨(hist ++ ext).length, by simp, ?_⟩
        rw [List.getElem_append_right (le_refl _)]
        simp only [Nat.sub_self, List.getElem_cons_zero, Occurrence.event?]
        change some (a, Event.access .load (extK25SlotAddr E ch.val s.val d.val (rnd % E.ringCap) ⟨f, hf⟩) .plain) = _
        simp [hAg, extK25SlotAddr, hfH]
    · simp only [extK25Schema, dif_neg hf] at heq; cases heq
  | rStOut baseOff rem b rnd f val =>
    simp only [extRecvNext] at heq
    by_cases hf : f < E.hidden + 1 + 2 * E.topK
    · simp only [extK25Schema, dif_pos hf, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, rfl⟩
      have hBo : oBase = some baseOff := hBase
      have hGetD : oBase.getD 0 = baseOff := by rw [hBo]; rfl
      refine ⟨rfl, ?_, ?_, fun _ _ => ⟨Or.inl (by dsimp only; split_ifs <;> exact hBase),
        by dsimp only; split_ifs <;> trivial⟩⟩
      · by_cases hfH : f < E.hidden
        · refine ⟨.rPutWarpStX, by simp [siteAgent, DispatchSite.isSender, hAg], rfl,
            (fun hN => by rw [hBo] at hN; cases hN), ?_⟩
          change DispatchSiteLowered E Bool.true v ch s d (oBase.getD 0) .rPutWarpStX
            (.access .store (extK25OutAddr E d.val (baseOff + rnd) ⟨f, hf⟩) .plain)
          rw [hGetD]; simp only [extK25OutAddr, if_pos hfH]
          exact .rPutWarpStX rnd ⟨f, hfH⟩ ⟨rfl, rfl, fun args => put_warp_singleton_lower' args _ _⟩
        · by_cases hfEq : f = E.hidden
          · refine ⟨.rStRecvSrcIdx, by simp [siteAgent, DispatchSite.isSender, hAg], rfl,
              fun _ => ⟨by decide, by decide⟩, ?_⟩
            change DispatchSiteLowered E Bool.true v ch s d (oBase.getD 0) .rStRecvSrcIdx
              (.access .store (extK25OutAddr E d.val (baseOff + rnd) ⟨f, hf⟩) .plain)
            simp only [extK25OutAddr, if_neg hfH, if_pos hfEq]
            exact .rStRecvSrcIdx (baseOff + rnd)
          · let n := f - (E.hidden + 1)
            have hj : n / 2 < E.topK := by dsimp only [n]; omega
            by_cases hEv : n % 2 = 0
            · refine ⟨.rStRecvTopkIdx, by simp [siteAgent, DispatchSite.isSender, hAg], rfl,
                fun _ => ⟨by decide, by decide⟩, ?_⟩
              change DispatchSiteLowered E Bool.true v ch s d (oBase.getD 0) .rStRecvTopkIdx
                (.access .store (extK25OutAddr E d.val (baseOff + rnd) ⟨f, hf⟩) .plain)
              simp only [extK25OutAddr, if_neg hfH, if_neg hfEq, show (f - (E.hidden + 1)) % 2 = 0 from hEv, ↓reduceIte]
              exact .rStRecvTopkIdx rfl (baseOff + rnd) ⟨n / 2, hj⟩
            · refine ⟨.rStRecvTopkWeights, by simp [siteAgent, DispatchSite.isSender, hAg], rfl,
                fun _ => ⟨by decide, by decide⟩, ?_⟩
              change DispatchSiteLowered E Bool.true v ch s d (oBase.getD 0) .rStRecvTopkWeights
                (.access .store (extK25OutAddr E d.val (baseOff + rnd) ⟨f, hf⟩) .plain)
              simp only [extK25OutAddr, if_neg hfH, if_neg hfEq, show ¬ ((f - (E.hidden + 1)) % 2 = 0) from hEv, ↓reduceIte]
              exact .rStRecvTopkWeights rfl (baseOff + rnd) ⟨n / 2, hj⟩
      · intro row h0 hEv
        change Event.access .store (extK25OutAddr E d.val (baseOff + rnd) ⟨f, hf⟩) .plain = _ at hEv
        simp only [Event.access.injEq, true_and, and_true] at hEv
        by_cases hfH : f < E.hidden
        · simp only [extK25OutAddr, if_pos hfH] at hEv
          have ⟨_, hRow, hF⟩ := extRecvXAddr_inj hEv
          obtain ⟨i, hi, hLd⟩ := hPair hfH
          refine ⟨rnd, i, hi, (by rw [hGetD]; exact hBo), (by rw [hGetD, ← hRow]), ?_, ?_⟩
          · rw [← hF]; exact hLd
          · rw [hGetD, ← hRow]
            exact ⟨rfl, rfl, fun args => put_warp_singleton_lower' args _ _⟩
        · by_cases hfEq : f = E.hidden
          · simp [extK25OutAddr, hfEq, recvSrcIdxAddr, extRecvXAddr] at hEv
          · by_cases hEvP : (f - (E.hidden + 1)) % 2 = 0
            · simp [extK25OutAddr, hfH, hfEq, hEvP, recvTopkIdxAddr, extRecvXAddr] at hEv
            · simp [extK25OutAddr, hfH, hfEq, hEvP, recvTopkWeightAddr, extRecvXAddr] at hEv
    · simp only [extK25Schema, dif_neg hf] at heq; cases heq
  | rStHead baseOff rem b =>
    simp only [extRecvNext, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, rfl⟩
    refine ⟨rfl, ?_, fun _ _ hEv => by
        change Event.access .store (chHeadAddr ch.val s.val d.val) v.headMode = _ at hEv
        simp [chHeadAddr, extRecvXAddr] at hEv,
      fun _ _ => ⟨Or.inl (by dsimp only; split_ifs; exact hBase; trivial), by dsimp only; split_ifs <;> trivial⟩⟩
    rcases hv.1 with hRel | hRlx
    · refine ⟨.rStHead, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, fun _ => ⟨by decide, by decide⟩, ?_⟩
      change DispatchSiteLowered E Bool.true v ch s d (oBase.getD 0) .rStHead
        (.access .store (chHeadAddr ch.val s.val d.val) v.headMode)
      rw [hRel]; exact .rStHeadRepaired hRel (fun args => dispatch_head_store_repaired_lower args _)
    · refine ⟨.rStHead, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, fun _ => ⟨by decide, by decide⟩, ?_⟩
      change DispatchSiteLowered E Bool.true v ch s d (oBase.getD 0) .rStHead
        (.access .store (chHeadAddr ch.val s.val d.val) v.headMode)
      rw [hRlx]; exact .rStHeadUnrepaired hRlx (fun args => dispatch_head_store_unrepaired_lower args _)
  | sStartOff | sEndOff | sSendHead _ | sWaitHead _ | sWriteField _ _ _ | sTail _ | done =>
    simp [extRecvNext] at heq

private theorem extSenderNext_k26_site_lowered (E : ExtendedDispatchParams) (v : ExtVariant)
    (ch : Fin E.numChannels) (s d : Fin E.numRanks) (bOff : Nat) (a : Agent)
    (hAg : a = extSenderGroup ch.val s.val d.val) (pc : ExtPC)
    (hb : SenderPCBounded (extK26Schema E) ch s d pc)
    (h : Emission) (t : List Emission) (k : List (Option MemCell) → ExtPC)
    (heq : extSenderNext (extK26Schema E) v ch s d a pc = .emitGroup h t k) :
    t = [] ∧
    ∃ site : DispatchSite,
      a = siteAgent ch.val s.val d.val site ∧
      h.actor = a ∧
      site ≠ .rPutWarpLdX ∧ site ≠ .rPutWarpStX ∧
      DispatchSiteLowered E Bool.false v ch s d bOff site h.event := by
  cases pc with
  | sStartOff =>
    simp only [extSenderNext, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
    exact ⟨rfl, .sStartOff, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, by decide, by decide,
      .sStartOff (fun args => dispatch_offset_store_lower args _)⟩
  | sEndOff =>
    simp only [extSenderNext, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
    exact ⟨rfl, .sEndOff, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, by decide, by decide,
      .sEndOff (fun args => dispatch_offset_store_lower args _)⟩
  | sSendHead idx =>
    simp only [extSenderNext] at heq
    by_cases hi : idx < (E.chSliceTokens ch).length
    · simp only [extK26Schema, dif_pos hi, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
      exact ⟨rfl, .sSendHead, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, by decide, by decide,
        .sSendHead ((E.chSliceTokens ch)[idx]'hi) (List.getElem_mem hi)⟩
    · simp only [extK26Schema, dif_neg hi] at heq; cases heq
  | sWaitHead b =>
    simp only [extSenderNext, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
    exact ⟨rfl, .sWaitHead, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, by decide, by decide,
      .sWaitHead _ (fun args => dispatch_head_wait_ge_lower args _ _)⟩
  | sWriteField b rnd f =>
    simp only [extSenderNext] at heq
    by_cases hf : f < E.hidden + 1
    · simp only [extK26Schema, dif_pos hf, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
      have hRnd : rnd < E.chRouteLen ch s d := hb
      have hSlot : rnd % E.ringCap < E.ringCap := Nat.mod_lt _ E.hCap
      by_cases hfH : f < E.hidden
      · refine ⟨rfl, .sPutWarpX, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, by decide, by decide, ?_⟩
        change DispatchSiteLowered E Bool.false v ch s d bOff .sPutWarpX
          (.access .store (extK26SlotAddr E ch.val s.val d.val (rnd % E.ringCap) ⟨f, hf⟩) .plain)
        simp only [extK26SlotAddr, if_pos hfH]
        exact .sPutWarpX rnd hRnd ⟨f, hfH⟩ (fun args => put_warp_singleton_lower' args _ _)
      · refine ⟨rfl, .sStSrcIdx, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, by decide, by decide, ?_⟩
        change DispatchSiteLowered E Bool.false v ch s d bOff .sStSrcIdx
          (.access .store (extK26SlotAddr E ch.val s.val d.val (rnd % E.ringCap) ⟨f, hf⟩) .plain)
        simp only [extK26SlotAddr, if_neg hfH]
        exact .sStSrcIdx (rnd % E.ringCap) hSlot (fun args => dispatch_default_st_lower args _)
    · simp only [extK26Schema, dif_neg hf] at heq; cases heq
  | sTail b =>
    simp only [extSenderNext] at heq
    cases ht : v.tailLeader
    · simp [ht] at heq
    · simp only [ht, ↓reduceIte, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
      exact ⟨rfl, .sTail, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, by decide, by decide,
        .sTail (fun args => dispatch_tail_release_lower args _)⟩
  | rLdRankPrefix | rWaitStart _ | rLdStart _ | rStRecvChOff _ _ | rWaitEnd _ _
  | rLdEnd _ _ | rWaitTail _ _ _ | rLdField _ _ _ _ _ | rStOut _ _ _ _ _ _
  | rStHead _ _ _ | done =>
    simp [extSenderNext] at heq

private theorem extRecvNext_k26_site_lowered (E : ExtendedDispatchParams) (v : ExtVariant)
    (hv : SupportedRingVariantModes v) (ch : Fin E.numChannels) (s d : Fin E.numRanks)
    (oBase : Option Nat) (hist : List Occurrence) (a : Agent)
    (hAg : a = extRecvGroup ch.val d.val s.val) (pc : ExtPC)
    (hBase : RecvBasePC oBase pc) (hPair : RecvStOutPaired E ch s d hist pc)
    (h : Emission) (t : List Emission) (k : List (Option MemCell) → ExtPC)
    (heq : extRecvNext (extK26Schema E) v ch s d a pc = .emitGroup h t k) :
    t = [] ∧
    (∃ site : DispatchSite,
      a = siteAgent ch.val s.val d.val site ∧
      h.actor = a ∧
      (oBase = none → site ≠ .rPutWarpLdX ∧ site ≠ .rPutWarpStX) ∧
      DispatchSiteLowered E Bool.false v ch s d (oBase.getD 0) site h.event) ∧
    (∀ row (h0 : Fin E.hidden),
      h.event = .access .store (extRecvXAddr d.val row h0.val) .plain →
      ∃ (rnd : Nat) (i : Nat) (hi : i < hist.length),
        oBase = some (oBase.getD 0) ∧
        row = oBase.getD 0 + rnd ∧
        (hist[i]'hi).event? =
          some (extRecvGroup ch.val d.val s.val,
            .access .load (chSlotXAddr ch.val s.val d.val (rnd % E.ringCap) h0.val) .plain) ∧
        RecvPutWarpPairLowered E ch s d (oBase.getD 0) rnd h0
          (.access .load (chSlotXAddr ch.val s.val d.val (rnd % E.ringCap) h0.val) .plain)
          (.access .store (extRecvXAddr d.val row h0.val) .plain)) ∧
    (∀ vs (ext : List Occurrence),
      (RecvBasePC oBase (k vs) ∨
        (oBase = none ∧ ∃ bNew, RecvBasePC (some bNew) (k vs))) ∧
      RecvStOutPaired E ch s d (hist ++ ext ++ [Occurrence.issued a h]) (k vs)) := by
  cases pc with
  | rLdRankPrefix =>
    simp only [extRecvNext, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, rfl⟩
    refine ⟨rfl, ⟨.rLdRankPrefix, by simp [siteAgent, DispatchSite.isSender, hAg], rfl,
      fun _ => ⟨by decide, by decide⟩, .rLdRankPrefix⟩,
      (fun _ _ hEv => by cases hEv),
      fun vs _ => ⟨Or.inl (by dsimp only; split_ifs <;> exact hBase), by dsimp only; split_ifs <;> trivial⟩⟩
  | rWaitStart rOff =>
    simp only [extRecvNext, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, rfl⟩
    refine ⟨rfl, ⟨.rWaitStart, by simp [siteAgent, DispatchSite.isSender, hAg], rfl,
      fun _ => ⟨by decide, by decide⟩, .rWaitStart (fun args => dispatch_offset_wait_ne_lower args _)⟩,
      (fun _ _ hEv => by cases hEv),
      fun _ _ => ⟨Or.inl hBase, trivial⟩⟩
  | rLdStart rOff =>
    simp only [extRecvNext, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, rfl⟩
    refine ⟨rfl, ?_, (fun _ _ hEv => by cases hEv), fun _ _ => ⟨Or.inl hBase, trivial⟩⟩
    rcases hv.2 with hSys | hGpu
    · refine ⟨.rLdStart, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, fun _ => ⟨by decide, by decide⟩, ?_⟩
      change DispatchSiteLowered E Bool.false v ch s d (oBase.getD 0) .rLdStart
        (.access .load (chStartOff ch.val s.val d.val) v.offsetLdMode)
      rw [hSys]; exact .rLdStartRepaired hSys (fun args => dispatch_offset_ld_repaired_lower args _)
    · refine ⟨.rLdStart, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, fun _ => ⟨by decide, by decide⟩, ?_⟩
      change DispatchSiteLowered E Bool.false v ch s d (oBase.getD 0) .rLdStart
        (.access .load (chStartOff ch.val s.val d.val) v.offsetLdMode)
      rw [hGpu]; exact .rLdStartUnmodified hGpu (fun args => dispatch_offset_ld_unmodified_lower args _)
  | rStRecvChOff rOff chSt =>
    simp only [extRecvNext, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, rfl⟩
    refine ⟨rfl, ⟨.rStRecvChOff, by simp [siteAgent, DispatchSite.isSender, hAg], rfl,
      fun _ => ⟨by decide, by decide⟩, .rStRecvChOff⟩,
      fun _ _ hEv => by
        change Event.access .store (chRecvOffsetAddr ch.val s.val d.val) .plain = _ at hEv
        simp [chRecvOffsetAddr, extRecvXAddr] at hEv,
      fun _ _ => ⟨Or.inl (by dsimp only; split_ifs <;> exact hBase), by dsimp only; split_ifs <;> trivial⟩⟩
  | rWaitEnd rOff chSt =>
    simp only [extRecvNext, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, rfl⟩
    refine ⟨rfl, ⟨.rWaitEnd, by simp [siteAgent, DispatchSite.isSender, hAg], rfl,
      fun _ => ⟨by decide, by decide⟩, .rWaitEnd (fun args => dispatch_offset_wait_ne_lower args _)⟩,
      (fun _ _ hEv => by cases hEv),
      fun _ _ => ⟨Or.inl hBase, trivial⟩⟩
  | rLdEnd rOff chSt =>
    simp only [extRecvNext, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, rfl⟩
    refine ⟨rfl, ?_, (fun _ _ hEv => by cases hEv), fun vs _ => ?_⟩
    · rcases hv.2 with hSys | hGpu
      · refine ⟨.rLdEnd, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, fun _ => ⟨by decide, by decide⟩, ?_⟩
        change DispatchSiteLowered E Bool.false v ch s d (oBase.getD 0) .rLdEnd
          (.access .load (chEndOff ch.val s.val d.val) v.offsetLdMode)
        rw [hSys]; exact .rLdEndRepaired hSys (fun args => dispatch_offset_ld_repaired_lower args _)
      · refine ⟨.rLdEnd, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, fun _ => ⟨by decide, by decide⟩, ?_⟩
        change DispatchSiteLowered E Bool.false v ch s d (oBase.getD 0) .rLdEnd
          (.access .load (chEndOff ch.val s.val d.val) v.offsetLdMode)
        rw [hGpu]; exact .rLdEndUnmodified hGpu (fun args => dispatch_offset_ld_unmodified_lower args _)
    · constructor
      · dsimp only; split_ifs
        · exact Or.inr ⟨hBase, rOff + chSt, rfl⟩
        · exact Or.inl trivial
      · dsimp only; split_ifs <;> trivial
  | rWaitTail baseOff rem b =>
    simp only [extRecvNext, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, rfl⟩
    refine ⟨rfl, ⟨.rWaitTail, by simp [siteAgent, DispatchSite.isSender, hAg], rfl,
      fun _ => ⟨by decide, by decide⟩,
      .rWaitTail _ (fun args => dispatch_tail_acquire_lower args _) rfl
        (fun reach q a' b' => dispatch_tail_wait_syncEdge reach _ q _ a' b')
        (fun args => dispatch_head_wait_ge_lower args _ _)⟩,
      (fun _ _ hEv => by cases hEv),
      fun _ _ => ⟨Or.inl (by dsimp only; split_ifs <;> exact hBase), by dsimp only; split_ifs <;> trivial⟩⟩
  | rLdField baseOff rem b rnd f =>
    simp only [extRecvNext] at heq
    by_cases hf : f < E.hidden + 1
    · simp only [extK26Schema, dif_pos hf, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, rfl⟩
      have hSlot : rnd % E.ringCap < E.ringCap := Nat.mod_lt _ E.hCap
      have hBo : oBase = some baseOff := hBase
      have hGetD : oBase.getD 0 = baseOff := by rw [hBo]; rfl
      refine ⟨rfl, ?_, (fun _ _ hEv => by cases hEv), fun vs ext => ⟨Or.inl hBase, ?_⟩⟩
      · by_cases hfH : f < E.hidden
        · refine ⟨.rPutWarpLdX, by simp [siteAgent, DispatchSite.isSender, hAg], rfl,
            (fun hN => by rw [hBo] at hN; cases hN), ?_⟩
          change DispatchSiteLowered E Bool.false v ch s d (oBase.getD 0) .rPutWarpLdX
            (.access .load (extK26SlotAddr E ch.val s.val d.val (rnd % E.ringCap) ⟨f, hf⟩) .plain)
          rw [hGetD]; simp only [extK26SlotAddr, if_pos hfH]
          exact .rPutWarpLdX rnd ⟨f, hfH⟩ ⟨rfl, rfl, fun args => put_warp_singleton_lower' args _ _⟩
        · refine ⟨.rLdSrcIdxNc, by simp [siteAgent, DispatchSite.isSender, hAg], rfl,
            fun _ => ⟨by decide, by decide⟩, ?_⟩
          change DispatchSiteLowered E Bool.false v ch s d (oBase.getD 0) .rLdSrcIdxNc
            (.access .load (extK26SlotAddr E ch.val s.val d.val (rnd % E.ringCap) ⟨f, hf⟩) .plain)
          simp only [extK26SlotAddr, if_neg hfH]
          exact .rLdSrcIdxNc (rnd % E.ringCap) hSlot
            (fun args => dd485_726_src_idx_ld_nc_lower args _)
            (fun args => dd485_726_src_idx_ld_coherent_lower args _)
      · intro hfH
        refine ⟨(hist ++ ext).length, by simp, ?_⟩
        rw [List.getElem_append_right (le_refl _)]
        simp only [Nat.sub_self, List.getElem_cons_zero, Occurrence.event?]
        change some (a, Event.access .load (extK26SlotAddr E ch.val s.val d.val (rnd % E.ringCap) ⟨f, hf⟩) .plain) = _
        simp [hAg, extK26SlotAddr, hfH]
    · simp only [extK26Schema, dif_neg hf] at heq; cases heq
  | rStOut baseOff rem b rnd f val =>
    simp only [extRecvNext] at heq
    by_cases hf : f < E.hidden + 1
    · simp only [extK26Schema, dif_pos hf, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, rfl⟩
      have hBo : oBase = some baseOff := hBase
      have hGetD : oBase.getD 0 = baseOff := by rw [hBo]; rfl
      refine ⟨rfl, ?_, ?_, fun _ _ => ⟨Or.inl (by dsimp only; split_ifs <;> exact hBase),
        by dsimp only; split_ifs <;> trivial⟩⟩
      · by_cases hfH : f < E.hidden
        · refine ⟨.rPutWarpStX, by simp [siteAgent, DispatchSite.isSender, hAg], rfl,
            (fun hN => by rw [hBo] at hN; cases hN), ?_⟩
          change DispatchSiteLowered E Bool.false v ch s d (oBase.getD 0) .rPutWarpStX
            (.access .store (extK26OutAddr E d.val (baseOff + rnd) ⟨f, hf⟩) .plain)
          rw [hGetD]; simp only [extK26OutAddr, if_pos hfH]
          exact .rPutWarpStX rnd ⟨f, hfH⟩ ⟨rfl, rfl, fun args => put_warp_singleton_lower' args _ _⟩
        · refine ⟨.rStRecvSrcIdx, by simp [siteAgent, DispatchSite.isSender, hAg], rfl,
            fun _ => ⟨by decide, by decide⟩, ?_⟩
          change DispatchSiteLowered E Bool.false v ch s d (oBase.getD 0) .rStRecvSrcIdx
            (.access .store (extK26OutAddr E d.val (baseOff + rnd) ⟨f, hf⟩) .plain)
          simp only [extK26OutAddr, if_neg hfH]
          exact .rStRecvSrcIdx (baseOff + rnd)
      · intro row h0 hEv
        change Event.access .store (extK26OutAddr E d.val (baseOff + rnd) ⟨f, hf⟩) .plain = _ at hEv
        simp only [Event.access.injEq, true_and, and_true] at hEv
        by_cases hfH : f < E.hidden
        · simp only [extK26OutAddr, if_pos hfH] at hEv
          have ⟨_, hRow, hF⟩ := extRecvXAddr_inj hEv
          obtain ⟨i, hi, hLd⟩ := hPair hfH
          refine ⟨rnd, i, hi, (by rw [hGetD]; exact hBo), (by rw [hGetD, ← hRow]), ?_, ?_⟩
          · rw [← hF]; exact hLd
          · rw [hGetD, ← hRow]
            exact ⟨rfl, rfl, fun args => put_warp_singleton_lower' args _ _⟩
        · simp [extK26OutAddr, hfH, recvSrcIdxAddr, extRecvXAddr] at hEv
    · simp only [extK26Schema, dif_neg hf] at heq; cases heq
  | rStHead baseOff rem b =>
    simp only [extRecvNext, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, rfl⟩
    refine ⟨rfl, ?_, fun _ _ hEv => by
        change Event.access .store (chHeadAddr ch.val s.val d.val) v.headMode = _ at hEv
        simp [chHeadAddr, extRecvXAddr] at hEv,
      fun _ _ => ⟨Or.inl (by dsimp only; split_ifs; exact hBase; trivial), by dsimp only; split_ifs <;> trivial⟩⟩
    rcases hv.1 with hRel | hRlx
    · refine ⟨.rStHead, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, fun _ => ⟨by decide, by decide⟩, ?_⟩
      change DispatchSiteLowered E Bool.false v ch s d (oBase.getD 0) .rStHead
        (.access .store (chHeadAddr ch.val s.val d.val) v.headMode)
      rw [hRel]; exact .rStHeadRepaired hRel (fun args => dispatch_head_store_repaired_lower args _)
    · refine ⟨.rStHead, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, fun _ => ⟨by decide, by decide⟩, ?_⟩
      change DispatchSiteLowered E Bool.false v ch s d (oBase.getD 0) .rStHead
        (.access .store (chHeadAddr ch.val s.val d.val) v.headMode)
      rw [hRlx]; exact .rStHeadUnrepaired hRlx (fun args => dispatch_head_store_unrepaired_lower args _)
  | sStartOff | sEndOff | sSendHead _ | sWaitHead _ | sWriteField _ _ _ | sTail _ | done =>
    simp [extRecvNext] at heq

private def updOBase {E : ExtendedDispatchParams}
    (oBase : Fin E.numChannels → Fin E.numRanks → Fin E.numRanks → Option Nat)
    (ch0 : Fin E.numChannels) (s0 d0 : Fin E.numRanks) (ob : Option Nat) :
    Fin E.numChannels → Fin E.numRanks → Fin E.numRanks → Option Nat :=
  fun ch s d => if ch = ch0 ∧ s = s0 ∧ d = d0 then ob else oBase ch s d

private theorem extRingLaunch_run_dispatch_site_lowered
    (E : ExtendedDispatchParams) (hasTopk : Bool) (S : ExtRingSchema) (v : ExtVariant)
    (_hChEq : S.numChannels = E.numChannels) (_hRkEq : S.numRanks = E.numRanks)
    (hEmit : ∀ oBase hist a pc σ h t k,
      AgentPCInv S E oBase hist a pc →
      ((extRingLaunch S v).program a).next pc σ = .emitGroup h t k →
      t = [] ∧
      ∃ (ch : Fin E.numChannels) (s d : Fin E.numRanks) (site : DispatchSite),
        a = siteAgent ch.val s.val d.val site ∧
        h.actor = a ∧
        (oBase ch s d = none → site ≠ .rPutWarpLdX ∧ site ≠ .rPutWarpStX) ∧
        DispatchSiteLowered E hasTopk v ch s d ((oBase ch s d).getD 0) site h.event ∧
        (∀ row (h0 : Fin E.hidden),
          h.actor = extRecvGroup ch.val d.val s.val →
          h.event = .access .store (extRecvXAddr d.val row h0.val) .plain →
          ∃ (rnd : Nat) (i : Nat) (hi : i < hist.length),
            oBase ch s d = some ((oBase ch s d).getD 0) ∧
            row = (oBase ch s d).getD 0 + rnd ∧
            (hist[i]'hi).event? =
              some (extRecvGroup ch.val d.val s.val,
                .access .load (chSlotXAddr ch.val s.val d.val (rnd % E.ringCap) h0.val) .plain) ∧
            RecvPutWarpPairLowered E ch s d ((oBase ch s d).getD 0) rnd h0
              (.access .load (chSlotXAddr ch.val s.val d.val (rnd % E.ringCap) h0.val) .plain)
              (.access .store (extRecvXAddr d.val row h0.val) .plain)) ∧
        (∀ vs (ext : List Occurrence),
          (AgentPCInv S E oBase (hist ++ ext ++ [Occurrence.issued a h]) a (k vs)) ∨
          (oBase ch s d = none ∧ a = extRecvGroup ch.val d.val s.val ∧
            ∃ bNew, AgentPCInv S E (updOBase oBase ch s d (some bNew))
              (hist ++ ext ++ [Occurrence.issued a h]) a (k vs))))
    (σ₀ : DistState) (sched : Schedule) (f : Config ExtPC)
    (hRun : Run (extRingLaunch S v) ((extRingLaunch S v).initial σ₀) sched f) :
    ∃ baseOff : Fin E.numChannels → Fin E.numRanks → Fin E.numRanks → Nat,
      (∀ x ∈ f.history, ∀ a e, x.event? = some (a, e) →
        ∃ (ch : Fin E.numChannels) (s d : Fin E.numRanks) (site : DispatchSite),
          a = siteAgent ch.val s.val d.val site ∧
          DispatchSiteLowered E hasTopk v ch s d (baseOff ch s d) site e) ∧
      RecvPutWarpHistoryPaired E baseOff f.history := by
  let Inv (c : Config ExtPC) : Prop :=
    ∃ oBase : Fin E.numChannels → Fin E.numRanks → Fin E.numRanks → Option Nat,
      c.pending = [] ∧
      (∀ b pc, c.pc b = some (.ready pc) → AgentPCInv S E oBase c.history b pc) ∧
      (∀ b h t k, c.pc b = some (.waiting h t k) →
        t = [] ∧
        ∃ (ch : Fin E.numChannels) (s d : Fin E.numRanks) (site : DispatchSite),
          b = siteAgent ch.val s.val d.val site ∧
          h.actor = b ∧
          (oBase ch s d = none → site ≠ .rPutWarpLdX ∧ site ≠ .rPutWarpStX) ∧
          DispatchSiteLowered E hasTopk v ch s d ((oBase ch s d).getD 0) site h.event ∧
          (∀ row (h0 : Fin E.hidden),
            h.actor = extRecvGroup ch.val d.val s.val →
            h.event = .access .store (extRecvXAddr d.val row h0.val) .plain →
            ∃ (rnd : Nat) (i : Nat) (hi : i < c.history.length),
              oBase ch s d = some ((oBase ch s d).getD 0) ∧
              row = (oBase ch s d).getD 0 + rnd ∧
              (c.history[i]'hi).event? =
                some (extRecvGroup ch.val d.val s.val,
                  .access .load (chSlotXAddr ch.val s.val d.val (rnd % E.ringCap) h0.val) .plain) ∧
              RecvPutWarpPairLowered E ch s d ((oBase ch s d).getD 0) rnd h0
                (.access .load (chSlotXAddr ch.val s.val d.val (rnd % E.ringCap) h0.val) .plain)
                (.access .store (extRecvXAddr d.val row h0.val) .plain)) ∧
          (∀ vs (ext : List Occurrence),
            (AgentPCInv S E oBase (c.history ++ ext ++ [Occurrence.issued b h]) b (k vs)) ∨
            (oBase ch s d = none ∧ b = extRecvGroup ch.val d.val s.val ∧
              ∃ bNew, AgentPCInv S E (updOBase oBase ch s d (some bNew))
                (c.history ++ ext ++ [Occurrence.issued b h]) b (k vs)))) ∧
      (∀ x ∈ c.history, ∀ a e, x.event? = some (a, e) →
        ∃ (ch : Fin E.numChannels) (s d : Fin E.numRanks) (site : DispatchSite),
          a = siteAgent ch.val s.val d.val site ∧
          (oBase ch s d = none → site ≠ .rPutWarpLdX ∧ site ≠ .rPutWarpStX) ∧
          DispatchSiteLowered E hasTopk v ch s d ((oBase ch s d).getD 0) site e) ∧
      (∀ (j : Nat) (hj : j < c.history.length) (ch : Fin E.numChannels) (s d : Fin E.numRanks)
        (row : Nat) (h0 : Fin E.hidden),
        (c.history[j]'hj).event? =
          some (extRecvGroup ch.val d.val s.val, .access .store (extRecvXAddr d.val row h0.val) .plain) →
        ∃ (rnd : Nat) (i : Nat) (hi : i < j),
          oBase ch s d = some ((oBase ch s d).getD 0) ∧
          row = (oBase ch s d).getD 0 + rnd ∧
          (c.history[i]'(Nat.lt_trans hi hj)).event? =
            some (extRecvGroup ch.val d.val s.val,
              .access .load (chSlotXAddr ch.val s.val d.val (rnd % E.ringCap) h0.val) .plain) ∧
          RecvPutWarpPairLowered E ch s d ((oBase ch s d).getD 0) rnd h0
            (.access .load (chSlotXAddr ch.val s.val d.val (rnd % E.ringCap) h0.val) .plain)
            (.access .store (extRecvXAddr d.val row h0.val) .plain))
  have hAgentPCInv_append : ∀ {oBase hist a pc} (occ : Occurrence),
      AgentPCInv S E oBase hist a pc → AgentPCInv S E oBase (hist ++ [occ]) a pc := by
    intro oBase hist a pc occ hA
    cases a with
    | rank _ | cta _ | thread _ _ _ => trivial
    | group ct g =>
      rcases ct with ⟨r, pid⟩
      cases pid with
      | nil => trivial
      | cons bx xs =>
        cases xs with
        | cons _ _ => trivial
        | nil =>
          dsimp only [AgentPCInv] at hA ⊢
          split_ifs at hA ⊢ <;> first | exact hA | exact ⟨hA.1, RecvStOutPaired_append hA.2⟩
  have hAgentPCInv_append_list : ∀ {oBase hist a pc} (ext : List Occurrence),
      AgentPCInv S E oBase hist a pc → AgentPCInv S E oBase (hist ++ ext) a pc := by
    intro oBase hist a pc ext hA
    induction ext generalizing hist with
    | nil => simpa using hA
    | cons x xs ih =>
      have h1 := hAgentPCInv_append x hA
      have h2 := ih h1
      simpa [List.append_assoc] using h2
  have hAgentPCInv_updBase_ne : ∀ {oBase ch0 s0 d0 bNew hist a pc},
      a ≠ extRecvGroup ch0.val d0.val s0.val →
      AgentPCInv S E oBase hist a pc →
      AgentPCInv S E (updOBase oBase ch0 s0 d0 (some bNew)) hist a pc := by
    intro oBase ch0 s0 d0 bNew hist a pc hNe hA
    cases a with
    | rank _ | cta _ | thread _ _ _ => trivial
    | group ct g =>
      rcases ct with ⟨r, pid⟩
      cases pid with
      | nil => trivial
      | cons bx xs =>
        cases xs with
        | cons _ _ => trivial
        | nil =>
          dsimp only [AgentPCInv] at hA ⊢
          split_ifs at hA ⊢
          all_goals
            try exact hA
            try trivial
          rename_i hCh hOdd hr hg
          have hNotEq : ¬ (⟨bx / 2, hCh⟩ = ch0 ∧ ⟨g, hg⟩ = s0 ∧ ⟨r, hr⟩ = d0) := by
            rintro ⟨h1, h2, h3⟩
            apply hNe
            have hBx : 2 * ch0.val + 1 = bx := by
              have := congrArg Fin.val h1; dsimp only at this; omega
            have hR : d0.val = r := congrArg Fin.val h3 |>.symm
            have hG : s0.val = g := congrArg Fin.val h2 |>.symm
            simp [extRecvGroup, hBx, hR, hG]
          simpa [updOBase, hNotEq] using hA
  have hInit : Inv ((extRingLaunch S v).initial σ₀) := by
    refine ⟨fun _ _ _ => none, rfl, ?_, ?_, (fun x hx => by cases hx), (fun j hj => by cases hj)⟩
    · intro b pc hp
      simp only [Launch.initial, extRingLaunch] at hp
      cases b with
      | rank _ | cta _ | thread _ _ _ => simp at hp
      | group ct g =>
        rcases ct with ⟨r, pid⟩
        cases pid with
        | nil => simp at hp
        | cons bx xs =>
          cases xs with
          | cons _ _ => simp at hp
          | nil =>
            dsimp only at hp
            by_cases hCond : bx / 2 < S.numChannels ∧ r < S.numRanks ∧ g < S.numRanks
            · simp only [if_pos hCond] at hp
              by_cases hEven : bx % 2 = 0
              · simp only [if_pos hEven, Option.map_some, Option.some.injEq, Cursor.ready.injEq] at hp
                subst hp
                dsimp only [AgentPCInv]
                split_ifs; simp [SenderPCBounded]
              · simp only [if_neg hEven, Option.map_some, Option.some.injEq, Cursor.ready.injEq] at hp
                subst hp
                dsimp only [AgentPCInv]
                split_ifs <;> simp [RecvBasePC, RecvStOutPaired]
            · simp only [if_neg hCond, Option.map_none] at hp; cases hp
    · intro b h t k hp
      simp only [Launch.initial, extRingLaunch] at hp
      cases b with
      | rank _ | cta _ | thread _ _ _ => simp at hp
      | group ct g =>
        rcases ct with ⟨r, pid⟩
        cases pid with
        | nil => simp at hp
        | cons bx xs =>
          cases xs with
          | cons _ _ => simp at hp
          | nil =>
            dsimp only at hp
            split_ifs at hp <;> simp at hp
  have hStep : ∀ {u w : Config ExtPC} {ch : Choice},
      Inv u → step (extRingLaunch S v) u ch w → Inv w := by
    intro u w ch ⟨oBase, hPend, hReady, hWait, hHist, hPaired⟩ hst
    cases hst with
    | @segment a pc seg mem atPC =>
      refine ⟨oBase, hPend, ?_, ?_, ?_, ?_⟩
      · intro b pc' hp
        by_cases hb : b = a
        · subst hb
          simp only [Function.update_self] at hp
          cases hn : ((extRingLaunch S v).program b).next pc u.mem <;> simp [hn, Next.cursor] at hp
        · simp only [Function.update_of_ne hb] at hp
          exact hAgentPCInv_append _ (hReady b pc' hp)
      · intro b h t k hp
        by_cases hb : b = a
        · subst hb
          simp only [Function.update_self] at hp
          cases hn : ((extRingLaunch S v).program b).next pc u.mem with
          | finish => simp [hn, Next.cursor] at hp
          | emitGroup h' t' k' =>
            simp [hn, Next.cursor] at hp
            rcases hp with ⟨rfl, rfl, rfl⟩
            obtain ⟨ht, ch0, s0, d0, site0, hAg0, hAct0, hNoPW0, hSl0, hPair0, hK0⟩ :=
              hEmit oBase u.history b pc u.mem h' t' k' (hReady b pc atPC) hn
            refine ⟨ht, ch0, s0, d0, site0, hAg0, hAct0, hNoPW0, hSl0, ?_, ?_⟩
            · intro row h0 hActR hEvR
              obtain ⟨rnd, i, hi, hBo, hRow, hLd, hPl⟩ := hPair0 row h0 hActR hEvR
              refine ⟨rnd, i, Nat.lt_trans hi (by simp), hBo, hRow, ?_, hPl⟩
              rw [List.getElem_append_left hi]; exact hLd
            · intro vs ext
              simpa [List.append_assoc] using hK0 vs (Occurrence.segment b (seg.reads u.mem) (seg.writes u.mem) :: ext)
        · simp only [Function.update_of_ne hb] at hp
          obtain ⟨ht, ch0, s0, d0, site0, hAg0, hAct0, hNoPW0, hSl0, hPair0, hK0⟩ := hWait b h t k hp
          refine ⟨ht, ch0, s0, d0, site0, hAg0, hAct0, hNoPW0, hSl0, ?_, ?_⟩
          · intro row h0 hActR hEvR
            obtain ⟨rnd, i, hi, hBo, hRow, hLd, hPl⟩ := hPair0 row h0 hActR hEvR
            refine ⟨rnd, i, Nat.lt_trans hi (by simp), hBo, hRow, ?_, hPl⟩
            rw [List.getElem_append_left hi]; exact hLd
          · intro vs ext
            simpa [List.append_assoc] using hK0 vs (Occurrence.segment a (seg.reads u.mem) (seg.writes u.mem) :: ext)
      · intro x hx a' e' he
        rw [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact hHist x hx a' e' he
        · cases he
      · intro j hj ch0 s0 d0 row h0 hEv
        by_cases hj' : j < u.history.length
        · rw [List.getElem_append_left hj'] at hEv
          obtain ⟨rnd, i, hi, hBo, hRow, hLd, hPl⟩ := hPaired j hj' ch0 s0 d0 row h0 hEv
          refine ⟨rnd, i, hi, hBo, hRow, ?_, hPl⟩
          rw [List.getElem_append_left (Nat.lt_trans hi hj')]; exact hLd
        · have hjEq : j = u.history.length := by simp at hj; omega
          subst hjEq
          simp [List.getElem_append_right, Occurrence.event?] at hEv
    | @fire a h t k final values atPC owned events =>
      obtain ⟨rfl, ch0, s0, d0, site0, hAg0, hAct0, hNoPW0, hSl0, hPair0, hK0⟩ := hWait a h t k atPC
      cases events with
      | @cons _ _ mem pend _ _ _ _ _ _ _ f1 frest =>
        cases frest
        have hPend' : pend = [] := by
          cases f1 with
          | initiate _ _ _ => cases hSl0
          | _ => exact hPend
        rcases hK0 _ [] with hKSame | ⟨hBaseNone, hIsRecv, bNew, hKUpd⟩
        · simp only [List.append_nil] at hKSame
          refine ⟨oBase, hPend', ?_, ?_, ?_, ?_⟩
          · intro b pc' hp
            by_cases hb : b = a
            · subst hb
              simp only [Function.update_self, Option.some.injEq, Cursor.ready.injEq] at hp
              subst hp; exact hKSame
            · simp only [Function.update_of_ne hb] at hp
              exact hAgentPCInv_append _ (hReady b pc' hp)
          · intro b h' t' k' hp
            by_cases hb : b = a
            · subst hb; simp at hp
            · simp only [Function.update_of_ne hb] at hp
              obtain ⟨ht, ch1, s1, d1, site1, hAg1, hAct1, hNoPW1, hSl1, hPair1, hK1⟩ := hWait b h' t' k' hp
              refine ⟨ht, ch1, s1, d1, site1, hAg1, hAct1, hNoPW1, hSl1, ?_, ?_⟩
              · intro row h0 hActR hEvR
                obtain ⟨rnd, i, hi, hBo, hRow, hLd, hPl⟩ := hPair1 row h0 hActR hEvR
                refine ⟨rnd, i, Nat.lt_trans hi (by simp), hBo, hRow, ?_, hPl⟩
                rw [List.getElem_append_left hi]; exact hLd
              · intro vs ext
                simpa [List.append_assoc] using hK1 vs (Occurrence.issued a h :: ext)
          · intro x hx a' e' he
            rw [List.mem_append, List.mem_singleton] at hx
            rcases hx with hx | rfl
            · exact hHist x hx a' e' he
            · simp [Occurrence.event?] at he
              rcases he with ⟨rfl, rfl⟩
              exact ⟨ch0, s0, d0, site0, hAct0.trans hAg0, hNoPW0, hSl0⟩
          · intro j hj ch1 s1 d1 row h0 hEv
            by_cases hj' : j < u.history.length
            · rw [List.getElem_append_left hj'] at hEv
              obtain ⟨rnd, i, hi, hBo, hRow, hLd, hPl⟩ := hPaired j hj' ch1 s1 d1 row h0 hEv
              refine ⟨rnd, i, hi, hBo, hRow, ?_, hPl⟩
              rw [List.getElem_append_left (Nat.lt_trans hi hj')]; exact hLd
            · have hjEq : j = u.history.length := by simp at hj; omega
              subst hjEq
              simp only [List.getElem_append_right (le_refl _), Nat.sub_self, List.getElem_cons_zero,
                Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hEv
              rcases hEv with ⟨hActEq, hEvEq⟩
              have hEqA : extRecvGroup ch1.val d1.val s1.val = extRecvGroup ch0.val d0.val s0.val := by
                have hA1 : a = extRecvGroup ch1.val d1.val s1.val := hAct0.symm.trans hActEq
                rw [← hA1, hAg0]
                by_cases hIs : site0.isSender = Bool.true
                · simp only [siteAgent, hIs, ↓reduceIte] at hAg0
                  exact absurd (hA1.symm.trans hAg0) (extSenderGroup_ne_extRecvGroup _ _ _ _ _ _).symm
                · simp [siteAgent, hIs]
              have ⟨hC, hD, hS⟩ := extRecvGroup_inj hEqA
              have hCh1 : ch1 = ch0 := Fin.ext hC
              have hS1 : s1 = s0 := Fin.ext hS
              have hD1 : d1 = d0 := Fin.ext hD
              subst hCh1; subst hS1; subst hD1
              obtain ⟨rnd, i, hi, hBo, hRow, hLd, hPl⟩ := hPair0 row h0 hActEq hEvEq
              refine ⟨rnd, i, hi, hBo, hRow, ?_, hPl⟩
              rw [List.getElem_append_left hi]; exact hLd
        · simp only [List.append_nil] at hKUpd
          let oBase' := updOBase oBase ch0 s0 d0 (some bNew)
          have hUpdSame : oBase' ch0 s0 d0 = some bNew := by simp [oBase', updOBase]
          have hUpdNe : ∀ ch1 s1 d1, ¬ (ch1 = ch0 ∧ s1 = s0 ∧ d1 = d0) → oBase' ch1 s1 d1 = oBase ch1 s1 d1 := by
            intro ch1 s1 d1 hN; simp [oBase', updOBase, hN]
          refine ⟨oBase', hPend', ?_, ?_, ?_, ?_⟩
          · intro b pc' hp
            by_cases hb : b = a
            · subst hb
              simp only [Function.update_self, Option.some.injEq, Cursor.ready.injEq] at hp
              subst hp; exact hKUpd
            · simp only [Function.update_of_ne hb] at hp
              exact hAgentPCInv_updBase_ne (by rw [← hIsRecv]; exact hb)
                (hAgentPCInv_append _ (hReady b pc' hp))
          · intro b h' t' k' hp
            by_cases hb : b = a
            · subst hb; simp at hp
            · simp only [Function.update_of_ne hb] at hp
              obtain ⟨ht, ch1, s1, d1, site1, hAg1, hAct1, hNoPW1, hSl1, hPair1, hK1⟩ := hWait b h' t' k' hp
              by_cases hSameTriple : ch1 = ch0 ∧ s1 = s0 ∧ d1 = d0
              · rcases hSameTriple with ⟨rfl, rfl, rfl⟩
                have hNoPW1' := hNoPW1 hBaseNone
                refine ⟨ht, ch1, s1, d1, site1, hAg1, hAct1,
                  (fun hN => by rw [hUpdSame] at hN; cases hN),
                  dispatchSiteLowered_change_baseOff hNoPW1'.1 hNoPW1'.2 hSl1, ?_, ?_⟩
                · intro row h0 hActR hEvR
                  obtain ⟨_, _, _, hBo, _⟩ := hPair1 row h0 hActR hEvR
                  rw [hBaseNone] at hBo; cases hBo
                · intro vs ext
                  rcases hK1 vs (Occurrence.issued a h :: ext) with hK | ⟨_, hR, _, _⟩
                  · left
                    have hNeB : b ≠ extRecvGroup ch1.val d1.val s1.val := by rw [← hIsRecv]; exact hb
                    simpa [List.append_assoc] using hAgentPCInv_updBase_ne hNeB hK
                  · exact absurd (hR.trans hIsRecv.symm) hb
              · have hEqO : oBase' ch1 s1 d1 = oBase ch1 s1 d1 := hUpdNe ch1 s1 d1 hSameTriple
                refine ⟨ht, ch1, s1, d1, site1, hAg1, hAct1,
                  by rw [hEqO]; exact hNoPW1,
                  by rw [hEqO]; exact hSl1, ?_, ?_⟩
                · intro row h0 hActR hEvR
                  rw [hEqO]
                  obtain ⟨rnd, i, hi, hBo, hRow, hLd, hPl⟩ := hPair1 row h0 hActR hEvR
                  refine ⟨rnd, i, Nat.lt_trans hi (by simp), hBo, hRow, ?_, hPl⟩
                  rw [List.getElem_append_left hi]; exact hLd
                · intro vs ext
                  have hNeB : b ≠ extRecvGroup ch0.val d0.val s0.val := by rw [← hIsRecv]; exact hb
                  rcases hK1 vs (Occurrence.issued a h :: ext) with hK | ⟨hN1, hR1, bNew1, hK⟩
                  · left; simpa [List.append_assoc] using hAgentPCInv_updBase_ne hNeB hK
                  · right
                    refine ⟨by rw [hEqO]; exact hN1, hR1, bNew1, ?_⟩
                    have hComm : updOBase oBase' ch1 s1 d1 (some bNew1) =
                        updOBase (updOBase oBase ch1 s1 d1 (some bNew1)) ch0 s0 d0 (some bNew) := by
                      funext cx sx dx
                      simp only [oBase', updOBase]
                      by_cases h1 : cx = ch1 ∧ sx = s1 ∧ dx = d1
                      · rcases h1 with ⟨rfl, rfl, rfl⟩
                        simp [hSameTriple]
                      · simp [h1]
                    rw [hComm]
                    simpa [List.append_assoc] using hAgentPCInv_updBase_ne hNeB hK
          · intro x hx a' e' he
            rw [List.mem_append, List.mem_singleton] at hx
            rcases hx with hx | rfl
            · obtain ⟨ch1, s1, d1, site1, hAg1, hNoPW1, hSl1⟩ := hHist x hx a' e' he
              by_cases hSameTriple : ch1 = ch0 ∧ s1 = s0 ∧ d1 = d0
              · rcases hSameTriple with ⟨rfl, rfl, rfl⟩
                have hNoPW1' := hNoPW1 hBaseNone
                exact ⟨ch1, s1, d1, site1, hAg1,
                  (fun hN => by rw [hUpdSame] at hN; cases hN),
                  dispatchSiteLowered_change_baseOff hNoPW1'.1 hNoPW1'.2 hSl1⟩
              · have hEqO := hUpdNe ch1 s1 d1 hSameTriple
                exact ⟨ch1, s1, d1, site1, hAg1, by rw [hEqO]; exact hNoPW1, by rw [hEqO]; exact hSl1⟩
            · simp [Occurrence.event?] at he
              rcases he with ⟨rfl, rfl⟩
              have hNoPW0' := hNoPW0 hBaseNone
              exact ⟨ch0, s0, d0, site0, hAct0.trans hAg0,
                (fun hN => by rw [hUpdSame] at hN; cases hN),
                dispatchSiteLowered_change_baseOff hNoPW0'.1 hNoPW0'.2 hSl0⟩
          · intro j hj ch1 s1 d1 row h0 hEv
            by_cases hj' : j < u.history.length
            · rw [List.getElem_append_left hj'] at hEv
              obtain ⟨rnd, i, hi, hBo, hRow, hLd, hPl⟩ := hPaired j hj' ch1 s1 d1 row h0 hEv
              have hNeTriple : ¬ (ch1 = ch0 ∧ s1 = s0 ∧ d1 = d0) := by
                rintro ⟨rfl, rfl, rfl⟩; rw [hBaseNone] at hBo; cases hBo
              have hEqO := hUpdNe ch1 s1 d1 hNeTriple
              rw [hEqO]
              refine ⟨rnd, i, hi, hBo, hRow, ?_, hPl⟩
              rw [List.getElem_append_left (Nat.lt_trans hi hj')]; exact hLd
            · have hjEq : j = u.history.length := by simp at hj; omega
              subst hjEq
              simp only [List.getElem_append_right (le_refl _), Nat.sub_self, List.getElem_cons_zero,
                Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hEv
              rcases hEv with ⟨hActEq, hEvEq⟩
              have hEqA : extRecvGroup ch1.val d1.val s1.val = extRecvGroup ch0.val d0.val s0.val := by
                have hA1 : a = extRecvGroup ch1.val d1.val s1.val := hAct0.symm.trans hActEq
                rw [← hA1, hIsRecv]
              have ⟨hC, hD, hS⟩ := extRecvGroup_inj hEqA
              have hCh1 : ch1 = ch0 := Fin.ext hC
              have hS1 : s1 = s0 := Fin.ext hS
              have hD1 : d1 = d0 := Fin.ext hD
              subst hCh1; subst hS1; subst hD1
              obtain ⟨_, _, _, hBo, _⟩ := hPair0 row h0 hActEq hEvEq
              rw [hBaseNone] at hBo; cases hBo
    | @deliver pre post o _ _ hEq =>
      rw [hPend] at hEq; cases pre <;> cases hEq
  have hReach : ∀ {u w : Config ExtPC} {sc : Schedule},
      Inv u → Run (extRingLaunch S v) u sc w → Inv w := by
    intro u w sc hu hr
    induction hr with
    | nil => exact hu
    | cons hst _ ih => exact ih (hStep hu hst)
  obtain ⟨oBase, _, _, _, hHist, hPaired⟩ := hReach hInit hRun
  refine ⟨fun ch s d => (oBase ch s d).getD 0, ?_, ?_⟩
  · intro x hx a e he
    obtain ⟨ch, s, d, site, hAg, _, hSl⟩ := hHist x hx a e he
    exact ⟨ch, s, d, site, hAg, hSl⟩
  · intro j hj ch s d row h0 hEv
    obtain ⟨rnd, i, hi, _, hRow, hLd, hPl⟩ := hPaired j hj ch s d row h0 hEv
    exact ⟨rnd, i, hi, hRow, hLd, hPl⟩

/-- **K25 (`dispatch_main`) run-level address, field-class, receiver `put_warp` pairing, and
reference-line link** for any `ExtendedDispatchParams` and any supported variant
(`repairedExtVariant`, `unrepairedHeadModeExtVariant`, `unmodifiedOffsetLdRingVariant`). -/
theorem extendedDispatch_run_site_lowered (E : ExtendedDispatchParams) (v : ExtVariant)
    (hv : SupportedRingVariantModes v) (σ₀ : DistState) (sched : Schedule) (f : Config ExtPC)
    (hRun : Run (extendedDispatchLaunch E v) ((extendedDispatchLaunch E v).initial σ₀) sched f) :
    ∃ baseOff : Fin E.numChannels → Fin E.numRanks → Fin E.numRanks → Nat,
      (∀ x ∈ f.history, ∀ a e, x.event? = some (a, e) →
        ∃ (ch : Fin E.numChannels) (s d : Fin E.numRanks) (site : DispatchSite),
          a = siteAgent ch.val s.val d.val site ∧
          K25SiteLowered E v ch s d (baseOff ch s d) site e) ∧
      RecvPutWarpHistoryPaired E baseOff f.history := by
  have hBase := extRingLaunch_run_dispatch_site_lowered E Bool.true (extK25Schema E) v rfl rfl (by
    intro oBase hist a pc σ h t k hb heq
    dsimp [extRingLaunch, extRingProgram] at heq
    cases a with
    | rank _ | cta _ | thread _ _ _ => simp at heq
    | group ct g =>
      rcases ct with ⟨r, pid⟩
      cases pid with
      | nil => simp at heq
      | cons bx xs =>
        cases xs with
        | cons _ _ => simp at heq
        | nil =>
          dsimp only at heq
          by_cases hCh : bx / 2 < (extK25Schema E).numChannels
          · simp only [dif_pos hCh] at heq
            by_cases hEven : bx % 2 = 0
            · simp only [if_pos hEven] at heq
              by_cases hr : r < (extK25Schema E).numRanks
              · simp only [dif_pos hr] at heq
                by_cases hg : g < (extK25Schema E).numRanks
                · simp only [dif_pos hg] at heq
                  have hBx : 2 * (bx / 2) = bx := by omega
                  have hb' : SenderPCBounded (extK25Schema E) ⟨bx / 2, hCh⟩ ⟨r, hr⟩ ⟨g, hg⟩ pc := by
                    dsimp only [AgentPCInv] at hb
                    have hChE : bx / 2 < E.numChannels := hCh
                    have hrE : r < E.numRanks := hr
                    have hgE : g < E.numRanks := hg
                    simp only [dif_pos hChE, if_pos hEven, dif_pos hrE, dif_pos hgE, dif_pos hCh, dif_pos hr, dif_pos hg] at hb
                    exact hb
                  obtain ⟨ht, site, hAg, hAct, hNoLd, hNoSt, hSl⟩ := extSenderNext_k25_site_lowered E v
                    ⟨bx / 2, hCh⟩ ⟨r, hr⟩ ⟨g, hg⟩ ((oBase ⟨bx / 2, hCh⟩ ⟨r, hr⟩ ⟨g, hg⟩).getD 0)
                    _ (by simp [extSenderGroup, hBx]) pc hb' h t k heq
                  refine ⟨ht, ⟨bx / 2, hCh⟩, ⟨r, hr⟩, ⟨g, hg⟩, site, hAg, hAct,
                    fun _ => ⟨hNoLd, hNoSt⟩, hSl, ?_, ?_⟩
                  · intro row h0 hActR _
                    have : extSenderGroup (bx / 2) r g = extRecvGroup (bx / 2) g r := by
                      simpa [extSenderGroup, hBx] using hAct.symm.trans hActR
                    exact absurd this (extSenderGroup_ne_extRecvGroup _ _ _ _ _ _)
                  · intro vs ext
                    left
                    dsimp only [AgentPCInv]
                    have hChE : bx / 2 < E.numChannels := hCh
                    have hrE : r < E.numRanks := hr
                    have hgE : g < E.numRanks := hg
                    simp only [dif_pos hChE, if_pos hEven, dif_pos hrE, dif_pos hgE, dif_pos hCh, dif_pos hr, dif_pos hg]
                    exact senderNext_preserves_bounded (extK25Schema E) v ⟨bx / 2, hCh⟩ ⟨r, hr⟩ ⟨g, hg⟩ _ pc hb' h t k heq vs
                · simp only [dif_neg hg] at heq; cases heq
              · simp only [dif_neg hr] at heq; cases heq
            · simp only [if_neg hEven] at heq
              by_cases hr : r < (extK25Schema E).numRanks
              · simp only [dif_pos hr] at heq
                by_cases hg : g < (extK25Schema E).numRanks
                · simp only [dif_pos hg] at heq
                  have hBx : 2 * (bx / 2) + 1 = bx := by omega
                  have hb' : RecvBasePC (oBase ⟨bx / 2, hCh⟩ ⟨g, hg⟩ ⟨r, hr⟩) pc ∧
                      RecvStOutPaired E ⟨bx / 2, hCh⟩ ⟨g, hg⟩ ⟨r, hr⟩ hist pc := by
                    dsimp only [AgentPCInv] at hb
                    have hChE : bx / 2 < E.numChannels := hCh
                    have hrE : r < E.numRanks := hr
                    have hgE : g < E.numRanks := hg
                    simp only [dif_pos hChE, if_neg hEven, dif_pos hrE, dif_pos hgE] at hb
                    exact hb
                  obtain ⟨ht, ⟨site, hAg, hAct, hNoPW, hSl⟩, hPair, hNext⟩ :=
                    extRecvNext_k25_site_lowered E v hv ⟨bx / 2, hCh⟩ ⟨g, hg⟩ ⟨r, hr⟩
                      (oBase ⟨bx / 2, hCh⟩ ⟨g, hg⟩ ⟨r, hr⟩) hist _
                      (by simp [extRecvGroup, hBx]) pc hb'.1 hb'.2 h t k heq
                  refine ⟨ht, ⟨bx / 2, hCh⟩, ⟨g, hg⟩, ⟨r, hr⟩, site, hAg, hAct, hNoPW, hSl,
                    fun row h0 _ hEv => hPair row h0 hEv, ?_⟩
                  intro vs ext
                  obtain ⟨hBNext, hPNext⟩ := hNext vs ext
                  have hChE : bx / 2 < E.numChannels := hCh
                  have hrE : r < E.numRanks := hr
                  have hgE : g < E.numRanks := hg
                  rcases hBNext with hSame | ⟨hNone, bNew, hNew⟩
                  · left
                    dsimp only [AgentPCInv]
                    simp only [dif_pos hChE, if_neg hEven, dif_pos hrE, dif_pos hgE]
                    exact And.intro hSame hPNext
                  · right
                    refine ⟨hNone, by simp [extRecvGroup, hBx], bNew, ?_⟩
                    dsimp only [AgentPCInv]
                    simp only [dif_pos hChE, if_neg hEven, dif_pos hrE, dif_pos hgE, updOBase, and_self, ↓reduceIte]
                    exact And.intro hNew hPNext
                · simp only [dif_neg hg] at heq; cases heq
              · simp only [dif_neg hr] at heq; cases heq
          · simp only [dif_neg hCh] at heq; cases heq) σ₀ sched f hRun
  obtain ⟨baseOff, hHist, hPaired⟩ := hBase
  refine ⟨baseOff, ?_, hPaired⟩
  intro x hx a e he
  obtain ⟨ch, s, d, site, hAg, hSl⟩ := hHist x hx a e he
  exact ⟨ch, s, d, site, hAg, hSl, k25_refLine_matches_reference site⟩

/-- **K26 (`cached_dispatch_main`) run-level address, field-class, receiver `put_warp` pairing,
and reference-line link** for any `ExtendedDispatchParams` and any supported variant. Every emitted
site has `site.k26RefLine = some ln` (no K25-only `topk_idx`/`topk_weights` site can occur)
matching `References.CachedDispatch.text`. -/
theorem extendedCachedDispatch_run_site_lowered (E : ExtendedDispatchParams) (v : ExtVariant)
    (hv : SupportedRingVariantModes v) (σ₀ : DistState) (sched : Schedule) (f : Config ExtPC)
    (hRun : Run (extendedCachedDispatchLaunch E v)
      ((extendedCachedDispatchLaunch E v).initial σ₀) sched f) :
    ∃ baseOff : Fin E.numChannels → Fin E.numRanks → Fin E.numRanks → Nat,
      (∀ x ∈ f.history, ∀ a e, x.event? = some (a, e) →
        ∃ (ch : Fin E.numChannels) (s d : Fin E.numRanks) (site : DispatchSite),
          a = siteAgent ch.val s.val d.val site ∧
          K26SiteLowered E v ch s d (baseOff ch s d) site e) ∧
      RecvPutWarpHistoryPaired E baseOff f.history := by
  have hBase := extRingLaunch_run_dispatch_site_lowered E Bool.false (extK26Schema E) v rfl rfl (by
    intro oBase hist a pc σ h t k hb heq
    dsimp [extRingLaunch, extRingProgram] at heq
    cases a with
    | rank _ | cta _ | thread _ _ _ => simp at heq
    | group ct g =>
      rcases ct with ⟨r, pid⟩
      cases pid with
      | nil => simp at heq
      | cons bx xs =>
        cases xs with
        | cons _ _ => simp at heq
        | nil =>
          dsimp only at heq
          by_cases hCh : bx / 2 < (extK26Schema E).numChannels
          · simp only [dif_pos hCh] at heq
            by_cases hEven : bx % 2 = 0
            · simp only [if_pos hEven] at heq
              by_cases hr : r < (extK26Schema E).numRanks
              · simp only [dif_pos hr] at heq
                by_cases hg : g < (extK26Schema E).numRanks
                · simp only [dif_pos hg] at heq
                  have hBx : 2 * (bx / 2) = bx := by omega
                  have hb' : SenderPCBounded (extK26Schema E) ⟨bx / 2, hCh⟩ ⟨r, hr⟩ ⟨g, hg⟩ pc := by
                    dsimp only [AgentPCInv] at hb
                    have hChE : bx / 2 < E.numChannels := hCh
                    have hrE : r < E.numRanks := hr
                    have hgE : g < E.numRanks := hg
                    simp only [dif_pos hChE, if_pos hEven, dif_pos hrE, dif_pos hgE, dif_pos hCh, dif_pos hr, dif_pos hg] at hb
                    exact hb
                  obtain ⟨ht, site, hAg, hAct, hNoLd, hNoSt, hSl⟩ := extSenderNext_k26_site_lowered E v
                    ⟨bx / 2, hCh⟩ ⟨r, hr⟩ ⟨g, hg⟩ ((oBase ⟨bx / 2, hCh⟩ ⟨r, hr⟩ ⟨g, hg⟩).getD 0)
                    _ (by simp [extSenderGroup, hBx]) pc hb' h t k heq
                  refine ⟨ht, ⟨bx / 2, hCh⟩, ⟨r, hr⟩, ⟨g, hg⟩, site, hAg, hAct,
                    fun _ => ⟨hNoLd, hNoSt⟩, hSl, ?_, ?_⟩
                  · intro row h0 hActR _
                    have : extSenderGroup (bx / 2) r g = extRecvGroup (bx / 2) g r := by
                      simpa [extSenderGroup, hBx] using hAct.symm.trans hActR
                    exact absurd this (extSenderGroup_ne_extRecvGroup _ _ _ _ _ _)
                  · intro vs ext
                    left
                    dsimp only [AgentPCInv]
                    have hChE : bx / 2 < E.numChannels := hCh
                    have hrE : r < E.numRanks := hr
                    have hgE : g < E.numRanks := hg
                    simp only [dif_pos hChE, if_pos hEven, dif_pos hrE, dif_pos hgE, dif_pos hCh, dif_pos hr, dif_pos hg]
                    exact senderNext_preserves_bounded (extK26Schema E) v ⟨bx / 2, hCh⟩ ⟨r, hr⟩ ⟨g, hg⟩ _ pc hb' h t k heq vs
                · simp only [dif_neg hg] at heq; cases heq
              · simp only [dif_neg hr] at heq; cases heq
            · simp only [if_neg hEven] at heq
              by_cases hr : r < (extK26Schema E).numRanks
              · simp only [dif_pos hr] at heq
                by_cases hg : g < (extK26Schema E).numRanks
                · simp only [dif_pos hg] at heq
                  have hBx : 2 * (bx / 2) + 1 = bx := by omega
                  have hb' : RecvBasePC (oBase ⟨bx / 2, hCh⟩ ⟨g, hg⟩ ⟨r, hr⟩) pc ∧
                      RecvStOutPaired E ⟨bx / 2, hCh⟩ ⟨g, hg⟩ ⟨r, hr⟩ hist pc := by
                    dsimp only [AgentPCInv] at hb
                    have hChE : bx / 2 < E.numChannels := hCh
                    have hrE : r < E.numRanks := hr
                    have hgE : g < E.numRanks := hg
                    simp only [dif_pos hChE, if_neg hEven, dif_pos hrE, dif_pos hgE] at hb
                    exact hb
                  obtain ⟨ht, ⟨site, hAg, hAct, hNoPW, hSl⟩, hPair, hNext⟩ :=
                    extRecvNext_k26_site_lowered E v hv ⟨bx / 2, hCh⟩ ⟨g, hg⟩ ⟨r, hr⟩
                      (oBase ⟨bx / 2, hCh⟩ ⟨g, hg⟩ ⟨r, hr⟩) hist _
                      (by simp [extRecvGroup, hBx]) pc hb'.1 hb'.2 h t k heq
                  refine ⟨ht, ⟨bx / 2, hCh⟩, ⟨g, hg⟩, ⟨r, hr⟩, site, hAg, hAct, hNoPW, hSl,
                    fun row h0 _ hEv => hPair row h0 hEv, ?_⟩
                  intro vs ext
                  obtain ⟨hBNext, hPNext⟩ := hNext vs ext
                  have hChE : bx / 2 < E.numChannels := hCh
                  have hrE : r < E.numRanks := hr
                  have hgE : g < E.numRanks := hg
                  rcases hBNext with hSame | ⟨hNone, bNew, hNew⟩
                  · left
                    dsimp only [AgentPCInv]
                    simp only [dif_pos hChE, if_neg hEven, dif_pos hrE, dif_pos hgE]
                    exact And.intro hSame hPNext
                  · right
                    refine ⟨hNone, by simp [extRecvGroup, hBx], bNew, ?_⟩
                    dsimp only [AgentPCInv]
                    simp only [dif_pos hChE, if_neg hEven, dif_pos hrE, dif_pos hgE, updOBase, and_self, ↓reduceIte]
                    exact And.intro hNew hPNext
                · simp only [dif_neg hg] at heq; cases heq
              · simp only [dif_neg hr] at heq; cases heq
          · simp only [dif_neg hCh] at heq; cases heq) σ₀ sched f hRun
  obtain ⟨baseOff, hHist, hPaired⟩ := hBase
  refine ⟨baseOff, ?_, hPaired⟩
  intro x hx a e he
  obtain ⟨ch, s, d, site, hAg, hSl⟩ := hHist x hx a e he
  obtain ⟨ln, hLn⟩ := k26Site_has_refLine hSl
  exact ⟨ch, s, d, site, hAg, hSl, ln, hLn, k26_refLine_matches_reference site ln hLn⟩

/-! ## 5. Model-Address Region Classification & Concrete Non-Vacuity Witnesses -/

/-- Model-schema region name targeted by each `DispatchSite`. (Model-consistency check on the
schema's chosen region names, not independent proof of Python buffer layout.) -/
def siteModelRegion : DispatchSite → String
  | .sStartOff | .rWaitStart | .rLdStart => "channel_start_offset"
  | .sEndOff | .rWaitEnd | .rLdEnd       => "channel_end_offset"
  | .sSendHead                           => "send_head"
  | .sWaitHead | .rStHead                => "channel_head_idx"
  | .sTail | .rWaitTail                  => "channel_tail_idx"
  | .rLdRankPrefix                       => "rank_prefix_matrix"
  | .rStRecvChOff                        => "recv_channel_offset"
  | .sPutWarpX | .rPutWarpLdX            => "channel_x_buffers"
  | .rPutWarpStX                         => "recv_x"
  | .sStSrcIdx | .rLdSrcIdxNc            => "channel_src_idx_buffers"
  | .rStRecvSrcIdx                       => "recv_src_idx"
  | .sStTopkIdx | .rLdTopkIdx            => "channel_topk_idx_buffers"
  | .rStRecvTopkIdx                      => "recv_topk_idx"
  | .sStTopkWeights | .rLdTopkWeights    => "channel_topk_weights_buffers"
  | .rStRecvTopkWeights                  => "recv_topk_weights"

/-- Every event satisfying `DispatchSiteLowered` targets the exact model-schema region named by
`siteModelRegion site`. -/
theorem dispatchSiteLowered_addr_region (E : ExtendedDispatchParams) (hasTopk : Bool)
    (v : ExtVariant) (ch : Fin E.numChannels) (s d : Fin E.numRanks) (baseOff : Nat)
    (site : DispatchSite) (e : Event)
    (h : DispatchSiteLowered E hasTopk v ch s d baseOff site e) :
    match eventAddr? e with
    | some p => p.region.name = siteModelRegion site
    | none => True := by
  cases h <;> rfl

/-- Zero-binder concrete witness for **K25 address, field-class, receiver `put_warp` pairing, and
reference-line link** at `numRanks = 2, numChannels = 2, hidden = 2, chunk = 2, ringCap = 2`. -/
theorem concreteExtSiteLink_k25_nonVacuous (σ' : DistState) :
    ∃ sched f baseOff,
      Run (extendedDispatchLaunch concreteExtWitnessParams repairedExtVariant)
        ((extendedDispatchLaunch concreteExtWitnessParams repairedExtVariant).initial
          (witnessExtDispatchState concreteExtWitnessParams σ')) sched f ∧
      Complete f ∧
      ¬ DataRace (extendedDispatchLaunch concreteExtWitnessParams repairedExtVariant) f.history ∧
      (∀ x ∈ f.history, ∀ a e, x.event? = some (a, e) →
        ∃ (ch : Fin concreteExtWitnessParams.numChannels)
          (s d : Fin concreteExtWitnessParams.numRanks) (site : DispatchSite),
          a = siteAgent ch.val s.val d.val site ∧
          K25SiteLowered concreteExtWitnessParams repairedExtVariant ch s d (baseOff ch s d) site e) ∧
      RecvPutWarpHistoryPaired concreteExtWitnessParams baseOff f.history := by
  obtain ⟨_, sched, f, hRun, hDone, hNoRace, _⟩ := concreteExtWitness_k25_nonVacuous σ'
  obtain ⟨baseOff, hHist, hPaired⟩ :=
    extendedDispatch_run_site_lowered concreteExtWitnessParams repairedExtVariant
      repairedRingVariant_supported _ sched f hRun
  exact ⟨sched, f, baseOff, hRun, hDone, hNoRace, hHist, hPaired⟩

/-- Zero-binder concrete witness for **K26 address, field-class, receiver `put_warp` pairing, and
reference-line link** at `numRanks = 2, numChannels = 2, hidden = 2, chunk = 2, ringCap = 2`. -/
theorem concreteExtSiteLink_k26_nonVacuous (σ' : DistState) :
    ∃ sched f baseOff,
      Run (extendedCachedDispatchLaunch concreteExtWitnessParams repairedExtVariant)
        ((extendedCachedDispatchLaunch concreteExtWitnessParams repairedExtVariant).initial
          (witnessExtCachedDispatchState concreteExtWitnessParams σ')) sched f ∧
      Complete f ∧
      ¬ DataRace (extendedCachedDispatchLaunch concreteExtWitnessParams repairedExtVariant) f.history ∧
      (∀ x ∈ f.history, ∀ a e, x.event? = some (a, e) →
        ∃ (ch : Fin concreteExtWitnessParams.numChannels)
          (s d : Fin concreteExtWitnessParams.numRanks) (site : DispatchSite),
          a = siteAgent ch.val s.val d.val site ∧
          K26SiteLowered concreteExtWitnessParams repairedExtVariant ch s d (baseOff ch s d) site e) ∧
      RecvPutWarpHistoryPaired concreteExtWitnessParams baseOff f.history := by
  obtain ⟨_, sched, f, hRun, hDone, hNoRace, _⟩ := concreteExtWitness_k26_nonVacuous σ'
  obtain ⟨baseOff, hHist, hPaired⟩ :=
    extendedCachedDispatch_run_site_lowered concreteExtWitnessParams repairedExtVariant
      repairedRingVariant_supported _ sched f hRun
  exact ⟨sched, f, baseOff, hRun, hDone, hNoRace, hHist, hPaired⟩

/-! ## 6. Axiom and Trust Audits -/

#axiomsClean k25_refLine_matches_reference
#axiomsClean k26_refLine_matches_reference
#axiomsClean dispatch_default_st_lower
#axiomsClean rPutWarpStX_binds_slot_uniquely
#axiomsClean dispatchSiteLowered_implies_backed
#axiomsClean k26Site_has_refLine
#axiomsClean extendedDispatch_run_site_lowered
#axiomsClean extendedCachedDispatch_run_site_lowered
#axiomsClean dispatchSiteLowered_addr_region
#axiomsClean concreteExtSiteLink_k25_nonVacuous
#axiomsClean concreteExtSiteLink_k26_nonVacuous

/--
info: Trust assumptions used by k25_refLine_matches_reference:
  none
-/
#guard_msgs in #print_trust_assumptions k25_refLine_matches_reference

/--
info: Trust assumptions used by k26_refLine_matches_reference:
  none
-/
#guard_msgs in #print_trust_assumptions k26_refLine_matches_reference

/--
info: Trust assumptions used by dispatch_default_st_lower:
  none
-/
#guard_msgs in #print_trust_assumptions dispatch_default_st_lower

/--
info: Trust assumptions used by rPutWarpStX_binds_slot_uniquely:
  none
-/
#guard_msgs in #print_trust_assumptions rPutWarpStX_binds_slot_uniquely

/--
info: Trust assumptions used by dispatchSiteLowered_implies_backed:
  none
-/
#guard_msgs in #print_trust_assumptions dispatchSiteLowered_implies_backed

/--
info: Trust assumptions used by extendedDispatch_run_site_lowered:
  none
-/
#guard_msgs in #print_trust_assumptions extendedDispatch_run_site_lowered

/--
info: Trust assumptions used by extendedCachedDispatch_run_site_lowered:
  none
-/
#guard_msgs in #print_trust_assumptions extendedCachedDispatch_run_site_lowered

/--
info: Trust assumptions used by dispatchSiteLowered_addr_region:
  none
-/
#guard_msgs in #print_trust_assumptions dispatchSiteLowered_addr_region

/--
info: Trust assumptions used by concreteExtSiteLink_k25_nonVacuous:
  none
-/
#guard_msgs in #print_trust_assumptions concreteExtSiteLink_k25_nonVacuous

/--
info: Trust assumptions used by concreteExtSiteLink_k26_nonVacuous:
  none
-/
#guard_msgs in #print_trust_assumptions concreteExtSiteLink_k26_nonVacuous

end VeriTile.Bench.TileScaleDeepEPV1.ParametricSiteLink
