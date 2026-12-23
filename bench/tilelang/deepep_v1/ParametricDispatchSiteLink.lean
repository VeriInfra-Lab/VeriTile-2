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
     - `sPutWarpX` (`DD:363`/`632`): `Rows.TileScale.«put_warp».instantiate` with BOTH concrete
       addresses bound: `src = srcXAddr s tok h` and `dst = chSlotXAddr ch s d slot h`.
     - `rPutWarpLdX` (`DD:471`/`712`) and `rPutWarpStX` (`DD:471`/`473` in K25, `DD:712`/`714` in
       K26): the load and store halves of the SAME `Rows.TileScale.«put_warp».instantiate` call with
       BOTH concrete addresses bound: `src = chSlotXAddr ch s d slot h` and `dst = extRecvXAddr d row h`.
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
3. **Run-level K25 and K26 links, address separation, and non-vacuity witnesses:**
   `extendedDispatch_run_site_lowered` and `extendedCachedDispatch_run_site_lowered` prove that along
   every reachable `Run`, every history event `(a, e)` determines `(ch, s, d, site)` matching `a` and
   satisfying `K25SiteLowered` / `K26SiteLowered` (including that K26 never emits any K25-only top-k
   site and that every `sPutWarpX` binds the exact routed source token `E.chRouteToken ch s d k hk`).

## Remaining Model Boundary (Disclosed Honestly; Tracked in `documents/LimitsRegister.md`)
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
- **Sender `T.put_warp` load half:** `extSenderNext` passes the input value `S.itemVal` directly to
  the ring-slot write without emitting a separate local load event from `x[token_idx, h]`; `sPutWarpX`
  binds the full `Rows.TileScale.«put_warp».instantiate` pair `(srcXAddr s tok h, chSlotXAddr ch s d slot h)`
  for the emitted `.store` half. -/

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

/-- Address-bound, field-class-separated, reference-line-verified lowering predicate for extended
K25 (`hasTopk = true`) and K26 (`hasTopk = false`).

Every field class uses the exact primitive from `dispatch.py@9ba8a605`:
- `x` (`h : Fin E.hidden`): `T.put_warp` with BOTH `src` and `dst` addresses explicitly bound
  (`sPutWarpX` binds `(srcXAddr s tok h, chSlotXAddr ch s d slot h)`; `rPutWarpLdX` and
  `rPutWarpStX` bind the load and store halves of the SAME `(chSlotXAddr ch s d slot h, extRecvXAddr d row h)`
  `T.put_warp` call);
- `src_idx`: sender default `T.st` (`Mem.lower ... .st "gpu" "weak"`), receiver `nc=True` `T.ld`
  (`Mem.lower ... (.ld Bool.true) "gpu" "weak"`, DL-86), receiver plain store (`recvSrcIdxAddr`);
- `topk_idx` / `topk_weights` (K25 only, `hasTopk = true`): sender default `T.st`
  (`Mem.lower ... .st "gpu" "weak"`), receiver plain loads and stores.

Every constructor also carries the load-bearing reference-line witness matching `k25RefLine` (or
`k26RefLine`) against `References.{Dispatch,CachedDispatch}.text`. -/
inductive DispatchSiteLowered (E : ExtendedDispatchParams) (hasTopk : Bool) (v : ExtVariant)
    (ch : Fin E.numChannels) (s d : Fin E.numRanks) : DispatchSite → Event → Prop where
  | sStartOff
      (hLower : ∀ args : Args,
        Mem.lower .deepEPIntranode9ba8a605 .st "sys" "relaxed"
          { args with cells := [chStartOff ch.val s.val d.val] } =
          some (.lanes [[.access .store (chStartOff ch.val s.val d.val) (.atomic .sys .relaxed)]])) :
      DispatchSiteLowered E hasTopk v ch s d .sStartOff
        (.access .store (chStartOff ch.val s.val d.val) (.atomic .sys .relaxed))
  | sEndOff
      (hLower : ∀ args : Args,
        Mem.lower .deepEPIntranode9ba8a605 .st "sys" "relaxed"
          { args with cells := [chEndOff ch.val s.val d.val] } =
          some (.lanes [[.access .store (chEndOff ch.val s.val d.val) (.atomic .sys .relaxed)]])) :
      DispatchSiteLowered E hasTopk v ch s d .sEndOff
        (.access .store (chEndOff ch.val s.val d.val) (.atomic .sys .relaxed))
  | sSendHead (tok : Fin E.numTokens) (hMem : tok ∈ E.chSliceTokens ch) :
      DispatchSiteLowered E hasTopk v ch s d .sSendHead
        (.access .store (chSendHeadAddr s.val tok.val d.val) .plain)
  | sWaitHead (n : Nat)
      (hLower : ∀ args : Args,
        Comm.lowerWait .ge "sys" "acquire"
          { args with word := chHeadAddr ch.val s.val d.val, value := n } =
          some (.events [.wait (.word (chHeadAddr ch.val s.val d.val)) .ge n (.atomic .sys .acquire)])) :
      DispatchSiteLowered E hasTopk v ch s d .sWaitHead
        (.wait (.word (chHeadAddr ch.val s.val d.val)) .ge n (.atomic .sys .acquire))
  | sPutWarpX (k : Nat) (hk : k < E.chRouteLen ch s d) (h : Fin E.hidden)
      (hLower : ∀ args : Args,
        Rows.TileScale.«put_warp».instantiate
          { args with
            src := [srcXAddr s.val (E.chRouteToken ch s d k hk).val h.val],
            dst := [chSlotXAddr ch.val s.val d.val (k % E.ringCap) h.val] } =
          some (.lanes [[.access .load (srcXAddr s.val (E.chRouteToken ch s d k hk).val h.val) .plain,
            .access .store (chSlotXAddr ch.val s.val d.val (k % E.ringCap) h.val) .plain]])) :
      DispatchSiteLowered E hasTopk v ch s d .sPutWarpX
        (.access .store (chSlotXAddr ch.val s.val d.val (k % E.ringCap) h.val) .plain)
  | sStSrcIdx (slot : Nat) (hSlot : slot < E.ringCap)
      (hLower : ∀ args : Args,
        Mem.lower .deepEPIntranode9ba8a605 .st "gpu" "weak"
          { args with cells := [chSlotSrcIdxAddr ch.val s.val d.val slot] } =
          some (.lanes [[.access .store (chSlotSrcIdxAddr ch.val s.val d.val slot) .plain]])) :
      DispatchSiteLowered E hasTopk v ch s d .sStSrcIdx
        (.access .store (chSlotSrcIdxAddr ch.val s.val d.val slot) .plain)
  | sStTopkIdx (hTopk : hasTopk = Bool.true) (slot : Nat) (hSlot : slot < E.ringCap) (j : Fin E.topK)
      (hLower : ∀ args : Args,
        Mem.lower .deepEPIntranode9ba8a605 .st "gpu" "weak"
          { args with cells := [chSlotTopkIdxAddr ch.val s.val d.val slot j.val] } =
          some (.lanes [[.access .store (chSlotTopkIdxAddr ch.val s.val d.val slot j.val) .plain]])) :
      DispatchSiteLowered E hasTopk v ch s d .sStTopkIdx
        (.access .store (chSlotTopkIdxAddr ch.val s.val d.val slot j.val) .plain)
  | sStTopkWeights (hTopk : hasTopk = Bool.true) (slot : Nat) (hSlot : slot < E.ringCap) (j : Fin E.topK)
      (hLower : ∀ args : Args,
        Mem.lower .deepEPIntranode9ba8a605 .st "gpu" "weak"
          { args with cells := [chSlotTopkWeightAddr ch.val s.val d.val slot j.val] } =
          some (.lanes [[.access .store (chSlotTopkWeightAddr ch.val s.val d.val slot j.val) .plain]])) :
      DispatchSiteLowered E hasTopk v ch s d .sStTopkWeights
        (.access .store (chSlotTopkWeightAddr ch.val s.val d.val slot j.val) .plain)
  | sTail
      (hLower : ∀ args : Args,
        Mem.lower .deepEPIntranode9ba8a605 .st "sys" "release"
          { args with cells := [chTailAddr ch.val s.val d.val] } =
          some (.lanes [[.access .store (chTailAddr ch.val s.val d.val) (.atomic .sys .release)]])) :
      DispatchSiteLowered E hasTopk v ch s d .sTail
        (.access .store (chTailAddr ch.val s.val d.val) (.atomic .sys .release))
  | rLdRankPrefix :
      DispatchSiteLowered E hasTopk v ch s d .rLdRankPrefix
        (.access .load (rankPrefixAddr (s.val - 1) d.val) .plain)
  | rWaitStart
      (hLower : ∀ args : Args,
        Comm.lowerWait .ne "sys" "acquire"
          { args with word := chStartOff ch.val s.val d.val, value := 0 } =
          some (.events [.wait (.word (chStartOff ch.val s.val d.val)) .ne 0 (.atomic .sys .acquire)])) :
      DispatchSiteLowered E hasTopk v ch s d .rWaitStart
        (.wait (.word (chStartOff ch.val s.val d.val)) .ne 0 (.atomic .sys .acquire))
  | rLdStartRepaired
      (hMode : v.offsetLdMode = .atomic .sys .relaxed)
      (hLower : ∀ args : Args,
        Mem.lower .deepEPIntranode9ba8a605 (.ld Bool.false) "sys" "volatile"
          { args with cells := [chStartOff ch.val s.val d.val] } =
          some (.lanes [[.access .load (chStartOff ch.val s.val d.val) (.atomic .sys .relaxed)]])) :
      DispatchSiteLowered E hasTopk v ch s d .rLdStart
        (.access .load (chStartOff ch.val s.val d.val) (.atomic .sys .relaxed))
  | rLdStartUnmodified
      (hMode : v.offsetLdMode = .atomic .gpu .relaxed)
      (hLower : ∀ args : Args,
        Mem.lower .deepEPIntranode9ba8a605 (.ld Bool.false) "gpu" "volatile"
          { args with cells := [chStartOff ch.val s.val d.val] } =
          some (.lanes [[.access .load (chStartOff ch.val s.val d.val) (.atomic .gpu .relaxed)]])) :
      DispatchSiteLowered E hasTopk v ch s d .rLdStart
        (.access .load (chStartOff ch.val s.val d.val) (.atomic .gpu .relaxed))
  | rStRecvChOff :
      DispatchSiteLowered E hasTopk v ch s d .rStRecvChOff
        (.access .store (chRecvOffsetAddr ch.val s.val d.val) .plain)
  | rWaitEnd
      (hLower : ∀ args : Args,
        Comm.lowerWait .ne "sys" "acquire"
          { args with word := chEndOff ch.val s.val d.val, value := 0 } =
          some (.events [.wait (.word (chEndOff ch.val s.val d.val)) .ne 0 (.atomic .sys .acquire)])) :
      DispatchSiteLowered E hasTopk v ch s d .rWaitEnd
        (.wait (.word (chEndOff ch.val s.val d.val)) .ne 0 (.atomic .sys .acquire))
  | rLdEndRepaired
      (hMode : v.offsetLdMode = .atomic .sys .relaxed)
      (hLower : ∀ args : Args,
        Mem.lower .deepEPIntranode9ba8a605 (.ld Bool.false) "sys" "volatile"
          { args with cells := [chEndOff ch.val s.val d.val] } =
          some (.lanes [[.access .load (chEndOff ch.val s.val d.val) (.atomic .sys .relaxed)]])) :
      DispatchSiteLowered E hasTopk v ch s d .rLdEnd
        (.access .load (chEndOff ch.val s.val d.val) (.atomic .sys .relaxed))
  | rLdEndUnmodified
      (hMode : v.offsetLdMode = .atomic .gpu .relaxed)
      (hLower : ∀ args : Args,
        Mem.lower .deepEPIntranode9ba8a605 (.ld Bool.false) "gpu" "volatile"
          { args with cells := [chEndOff ch.val s.val d.val] } =
          some (.lanes [[.access .load (chEndOff ch.val s.val d.val) (.atomic .gpu .relaxed)]])) :
      DispatchSiteLowered E hasTopk v ch s d .rLdEnd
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
      DispatchSiteLowered E hasTopk v ch s d .rWaitTail
        (.wait (.word (chTailAddr ch.val s.val d.val)) .ge n (.atomic .sys .acquire))
  /-- Load half of receiver `T.put_warp` (`DD:471`/`712`), with BOTH `src = chSlotXAddr` and
  `dst = extRecvXAddr` explicitly bound in the same `Rows.TileScale.«put_warp».instantiate` call. -/
  | rPutWarpLdX (slot row : Nat) (hSlot : slot < E.ringCap) (h : Fin E.hidden)
      (hLower : ∀ args : Args,
        Rows.TileScale.«put_warp».instantiate
          { args with
            src := [chSlotXAddr ch.val s.val d.val slot h.val],
            dst := [extRecvXAddr d.val row h.val] } =
          some (.lanes [[.access .load (chSlotXAddr ch.val s.val d.val slot h.val) .plain,
            .access .store (extRecvXAddr d.val row h.val) .plain]])) :
      DispatchSiteLowered E hasTopk v ch s d .rPutWarpLdX
        (.access .load (chSlotXAddr ch.val s.val d.val slot h.val) .plain)
  /-- Store half of receiver `T.put_warp` (`DD:471`/`473`, `DD:712`/`714`), with BOTH
  `src = chSlotXAddr` and `dst = extRecvXAddr` explicitly bound in the same `put_warp` call. -/
  | rPutWarpStX (slot row : Nat) (hSlot : slot < E.ringCap) (h : Fin E.hidden)
      (hLower : ∀ args : Args,
        Rows.TileScale.«put_warp».instantiate
          { args with
            src := [chSlotXAddr ch.val s.val d.val slot h.val],
            dst := [extRecvXAddr d.val row h.val] } =
          some (.lanes [[.access .load (chSlotXAddr ch.val s.val d.val slot h.val) .plain,
            .access .store (extRecvXAddr d.val row h.val) .plain]])) :
      DispatchSiteLowered E hasTopk v ch s d .rPutWarpStX
        (.access .store (extRecvXAddr d.val row h.val) .plain)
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
      DispatchSiteLowered E hasTopk v ch s d .rLdSrcIdxNc
        (.access .load (chSlotSrcIdxAddr ch.val s.val d.val slot) .plain)
  | rStRecvSrcIdx (row : Nat) :
      DispatchSiteLowered E hasTopk v ch s d .rStRecvSrcIdx
        (.access .store (recvSrcIdxAddr d.val row) .plain)
  | rLdTopkIdx (hTopk : hasTopk = Bool.true) (slot : Nat) (hSlot : slot < E.ringCap) (j : Fin E.topK) :
      DispatchSiteLowered E hasTopk v ch s d .rLdTopkIdx
        (.access .load (chSlotTopkIdxAddr ch.val s.val d.val slot j.val) .plain)
  | rStRecvTopkIdx (hTopk : hasTopk = Bool.true) (row : Nat) (j : Fin E.topK) :
      DispatchSiteLowered E hasTopk v ch s d .rStRecvTopkIdx
        (.access .store (recvTopkIdxAddr d.val row j.val) .plain)
  | rLdTopkWeights (hTopk : hasTopk = Bool.true) (slot : Nat) (hSlot : slot < E.ringCap) (j : Fin E.topK) :
      DispatchSiteLowered E hasTopk v ch s d .rLdTopkWeights
        (.access .load (chSlotTopkWeightAddr ch.val s.val d.val slot j.val) .plain)
  | rStRecvTopkWeights (hTopk : hasTopk = Bool.true) (row : Nat) (j : Fin E.topK) :
      DispatchSiteLowered E hasTopk v ch s d .rStRecvTopkWeights
        (.access .store (recvTopkWeightAddr d.val row j.val) .plain)
  | rStHeadRepaired
      (hMode : v.headMode = .atomic .sys .release)
      (hLower : ∀ args : Args,
        Mem.lower .deepEPIntranode9ba8a605 .st "sys" "release"
          { args with cells := [chHeadAddr ch.val s.val d.val] } =
          some (.lanes [[.access .store (chHeadAddr ch.val s.val d.val) (.atomic .sys .release)]])) :
      DispatchSiteLowered E hasTopk v ch s d .rStHead
        (.access .store (chHeadAddr ch.val s.val d.val) (.atomic .sys .release))
  | rStHeadUnrepaired
      (hMode : v.headMode = .atomic .sys .relaxed)
      (hLower : ∀ args : Args,
        Mem.lower .deepEPIntranode9ba8a605 .st "sys" "relaxed"
          { args with cells := [chHeadAddr ch.val s.val d.val] } =
          some (.lanes [[.access .store (chHeadAddr ch.val s.val d.val) (.atomic .sys .relaxed)]])) :
      DispatchSiteLowered E hasTopk v ch s d .rStHead
        (.access .store (chHeadAddr ch.val s.val d.val) (.atomic .sys .relaxed))

/-- Reference-line-bound K25 (`dispatch_main`) site-lowering predicate: couples
`DispatchSiteLowered E Bool.true v ch s d site e` with the load-bearing check that line
`site.k25RefLine` of `VeriTile.Bench.References.Dispatch.text` contains `site.sourceCallToken`. -/
def K25SiteLowered (E : ExtendedDispatchParams) (v : ExtVariant)
    (ch : Fin E.numChannels) (s d : Fin E.numRanks) (site : DispatchSite) (e : Event) : Prop :=
  DispatchSiteLowered E Bool.true v ch s d site e ∧
  containsSubstr (refLineAt k25RefLines site.k25RefLine)
    site.sourceCallToken = Bool.true

/-- Reference-line-bound K26 (`cached_dispatch_main`) site-lowering predicate: couples
`DispatchSiteLowered E Bool.false v ch s d site e` with the load-bearing check that `site.k26RefLine` is
`some ln` and line `ln` of `VeriTile.Bench.References.CachedDispatch.text` contains
`site.sourceCallToken`. -/
def K26SiteLowered (E : ExtendedDispatchParams) (v : ExtVariant)
    (ch : Fin E.numChannels) (s d : Fin E.numRanks) (site : DispatchSite) (e : Event) : Prop :=
  DispatchSiteLowered E Bool.false v ch s d site e ∧
  ∃ ln, site.k26RefLine = some ln ∧
    containsSubstr (refLineAt k26RefLines ln)
      site.sourceCallToken = Bool.true

/-- Compatibility bridge to `#2671`: forgetting the concrete address, field class, and source
reference line recovers `RingEventBackedByKernels v e`. -/
theorem dispatchSiteLowered_implies_backed (E : ExtendedDispatchParams) (hasTopk : Bool)
    (v : ExtVariant) (ch : Fin E.numChannels) (s d : Fin E.numRanks) (site : DispatchSite)
    (e : Event) (h : DispatchSiteLowered E hasTopk v ch s d site e) :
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
  | rPutWarpLdX slot row _ f hL => exact .plainPutWarpLoad _ _ hL
  | rPutWarpStX slot row _ f hL => exact .plainPutWarpStore _ _ hL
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
    {ch : Fin E.numChannels} {s d : Fin E.numRanks} {site : DispatchSite} {e : Event}
    (h : DispatchSiteLowered E Bool.false v ch s d site e) :
    ∃ ln, site.k26RefLine = some ln := by
  cases h with
  | sStTopkIdx hF | sStTopkWeights hF | rLdTopkIdx hF | rStRecvTopkIdx hF
  | rLdTopkWeights hF | rStRecvTopkWeights hF => cases hF
  | sStartOff | sEndOff | sSendHead | sWaitHead | sPutWarpX | sStSrcIdx | sTail
  | rLdRankPrefix | rWaitStart | rLdStartRepaired | rLdStartUnmodified | rStRecvChOff
  | rWaitEnd | rLdEndRepaired | rLdEndUnmodified | rWaitTail | rPutWarpLdX | rPutWarpStX
  | rLdSrcIdxNc | rStRecvSrcIdx | rStHeadRepaired | rStHeadUnrepaired =>
    exact ⟨_, rfl⟩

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

private def AgentPCBounded (S : ExtRingSchema) (a : Agent) (pc : ExtPC) : Prop :=
  match a with
  | .group ⟨r, [bx]⟩ g =>
    if hCh : bx / 2 < S.numChannels then
      if bx % 2 = 0 then
        if hr : r < S.numRanks then
          if hg : g < S.numRanks then SenderPCBounded S ⟨bx / 2, hCh⟩ ⟨r, hr⟩ ⟨g, hg⟩ pc
          else True
        else True
      else True
    else True
  | _ => True

private theorem extSenderNext_k25_site_lowered (E : ExtendedDispatchParams) (v : ExtVariant)
    (ch : Fin E.numChannels) (s d : Fin E.numRanks) (a : Agent)
    (hAg : a = extSenderGroup ch.val s.val d.val) (pc : ExtPC)
    (hb : SenderPCBounded (extK25Schema E) ch s d pc)
    (h : Emission) (t : List Emission) (k : List (Option MemCell) → ExtPC)
    (heq : extSenderNext (extK25Schema E) v ch s d a pc = .emitGroup h t k) :
    t = [] ∧
    ∃ site : DispatchSite,
      a = siteAgent ch.val s.val d.val site ∧
      h.actor = a ∧
      DispatchSiteLowered E Bool.true v ch s d site h.event := by
  cases pc with
  | sStartOff =>
    simp only [extSenderNext, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
    exact ⟨rfl, .sStartOff, by simp [siteAgent, DispatchSite.isSender, hAg], rfl,
      .sStartOff (fun args => dispatch_offset_store_lower args _)⟩
  | sEndOff =>
    simp only [extSenderNext, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
    exact ⟨rfl, .sEndOff, by simp [siteAgent, DispatchSite.isSender, hAg], rfl,
      .sEndOff (fun args => dispatch_offset_store_lower args _)⟩
  | sSendHead idx =>
    simp only [extSenderNext] at heq
    by_cases hi : idx < (E.chSliceTokens ch).length
    · simp only [extK25Schema, dif_pos hi, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
      exact ⟨rfl, .sSendHead, by simp [siteAgent, DispatchSite.isSender, hAg], rfl,
        .sSendHead ((E.chSliceTokens ch)[idx]'hi) (List.getElem_mem hi)⟩
    · simp only [extK25Schema, dif_neg hi] at heq; cases heq
  | sWaitHead b =>
    simp only [extSenderNext, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
    exact ⟨rfl, .sWaitHead, by simp [siteAgent, DispatchSite.isSender, hAg], rfl,
      .sWaitHead _ (fun args => dispatch_head_wait_ge_lower args _ _)⟩
  | sWriteField b rnd f =>
    simp only [extSenderNext] at heq
    by_cases hf : f < E.hidden + 1 + 2 * E.topK
    · simp only [extK25Schema, dif_pos hf, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
      have hRnd : rnd < E.chRouteLen ch s d := hb
      have hSlot : rnd % E.ringCap < E.ringCap := Nat.mod_lt _ E.hCap
      by_cases hfH : f < E.hidden
      · refine ⟨rfl, .sPutWarpX, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, ?_⟩
        change DispatchSiteLowered E Bool.true v ch s d .sPutWarpX
          (.access .store (extK25SlotAddr E ch.val s.val d.val (rnd % E.ringCap) ⟨f, hf⟩) .plain)
        simp only [extK25SlotAddr, if_pos hfH]
        exact .sPutWarpX rnd hRnd ⟨f, hfH⟩ (fun args => put_warp_singleton_lower' args _ _)
      · by_cases hfEq : f = E.hidden
        · refine ⟨rfl, .sStSrcIdx, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, ?_⟩
          change DispatchSiteLowered E Bool.true v ch s d .sStSrcIdx
            (.access .store (extK25SlotAddr E ch.val s.val d.val (rnd % E.ringCap) ⟨f, hf⟩) .plain)
          simp only [extK25SlotAddr, if_neg hfH, if_pos hfEq]
          exact .sStSrcIdx (rnd % E.ringCap) hSlot (fun args => dispatch_default_st_lower args _)
        · let n := f - (E.hidden + 1)
          have hj : n / 2 < E.topK := by dsimp only [n]; omega
          by_cases hEv : n % 2 = 0
          · refine ⟨rfl, .sStTopkIdx, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, ?_⟩
            change DispatchSiteLowered E Bool.true v ch s d .sStTopkIdx
              (.access .store (extK25SlotAddr E ch.val s.val d.val (rnd % E.ringCap) ⟨f, hf⟩) .plain)
            simp only [extK25SlotAddr, if_neg hfH, if_neg hfEq, show (f - (E.hidden + 1)) % 2 = 0 from hEv, ↓reduceIte]
            exact .sStTopkIdx rfl (rnd % E.ringCap) hSlot ⟨n / 2, hj⟩ (fun args => dispatch_default_st_lower args _)
          · refine ⟨rfl, .sStTopkWeights, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, ?_⟩
            change DispatchSiteLowered E Bool.true v ch s d .sStTopkWeights
              (.access .store (extK25SlotAddr E ch.val s.val d.val (rnd % E.ringCap) ⟨f, hf⟩) .plain)
            simp only [extK25SlotAddr, if_neg hfH, if_neg hfEq, show ¬ ((f - (E.hidden + 1)) % 2 = 0) from hEv, ↓reduceIte]
            exact .sStTopkWeights rfl (rnd % E.ringCap) hSlot ⟨n / 2, hj⟩ (fun args => dispatch_default_st_lower args _)
    · simp only [extK25Schema, dif_neg hf] at heq; cases heq
  | sTail b =>
    simp only [extSenderNext] at heq
    cases ht : v.tailLeader
    · simp [ht] at heq
    · simp only [ht, ↓reduceIte, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
      exact ⟨rfl, .sTail, by simp [siteAgent, DispatchSite.isSender, hAg], rfl,
        .sTail (fun args => dispatch_tail_release_lower args _)⟩
  | rLdRankPrefix | rWaitStart _ | rLdStart _ | rStRecvChOff _ _ | rWaitEnd _ _
  | rLdEnd _ _ | rWaitTail _ _ _ | rLdField _ _ _ _ _ | rStOut _ _ _ _ _ _
  | rStHead _ _ _ | done =>
    simp [extSenderNext] at heq

private theorem extRecvNext_k25_site_lowered (E : ExtendedDispatchParams) (v : ExtVariant)
    (hv : SupportedRingVariantModes v) (ch : Fin E.numChannels) (s d : Fin E.numRanks) (a : Agent)
    (hAg : a = extRecvGroup ch.val d.val s.val) (pc : ExtPC)
    (h : Emission) (t : List Emission) (k : List (Option MemCell) → ExtPC)
    (heq : extRecvNext (extK25Schema E) v ch s d a pc = .emitGroup h t k) :
    t = [] ∧
    ∃ site : DispatchSite,
      a = siteAgent ch.val s.val d.val site ∧
      h.actor = a ∧
      DispatchSiteLowered E Bool.true v ch s d site h.event := by
  cases pc with
  | rLdRankPrefix =>
    simp only [extRecvNext, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
    exact ⟨rfl, .rLdRankPrefix, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, .rLdRankPrefix⟩
  | rWaitStart rOff =>
    simp only [extRecvNext, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
    exact ⟨rfl, .rWaitStart, by simp [siteAgent, DispatchSite.isSender, hAg], rfl,
      .rWaitStart (fun args => dispatch_offset_wait_ne_lower args _)⟩
  | rLdStart rOff =>
    simp only [extRecvNext, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
    rcases hv.2 with hSys | hGpu
    · refine ⟨rfl, .rLdStart, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, ?_⟩
      change DispatchSiteLowered E Bool.true v ch s d .rLdStart
        (.access .load (chStartOff ch.val s.val d.val) v.offsetLdMode)
      rw [hSys]
      exact .rLdStartRepaired hSys (fun args => dispatch_offset_ld_repaired_lower args _)
    · refine ⟨rfl, .rLdStart, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, ?_⟩
      change DispatchSiteLowered E Bool.true v ch s d .rLdStart
        (.access .load (chStartOff ch.val s.val d.val) v.offsetLdMode)
      rw [hGpu]
      exact .rLdStartUnmodified hGpu (fun args => dispatch_offset_ld_unmodified_lower args _)
  | rStRecvChOff rOff chSt =>
    simp only [extRecvNext, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
    exact ⟨rfl, .rStRecvChOff, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, .rStRecvChOff⟩
  | rWaitEnd rOff chSt =>
    simp only [extRecvNext, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
    exact ⟨rfl, .rWaitEnd, by simp [siteAgent, DispatchSite.isSender, hAg], rfl,
      .rWaitEnd (fun args => dispatch_offset_wait_ne_lower args _)⟩
  | rLdEnd rOff chSt =>
    simp only [extRecvNext, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
    rcases hv.2 with hSys | hGpu
    · refine ⟨rfl, .rLdEnd, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, ?_⟩
      change DispatchSiteLowered E Bool.true v ch s d .rLdEnd
        (.access .load (chEndOff ch.val s.val d.val) v.offsetLdMode)
      rw [hSys]
      exact .rLdEndRepaired hSys (fun args => dispatch_offset_ld_repaired_lower args _)
    · refine ⟨rfl, .rLdEnd, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, ?_⟩
      change DispatchSiteLowered E Bool.true v ch s d .rLdEnd
        (.access .load (chEndOff ch.val s.val d.val) v.offsetLdMode)
      rw [hGpu]
      exact .rLdEndUnmodified hGpu (fun args => dispatch_offset_ld_unmodified_lower args _)
  | rWaitTail baseOff rem b =>
    simp only [extRecvNext, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
    exact ⟨rfl, .rWaitTail, by simp [siteAgent, DispatchSite.isSender, hAg], rfl,
      .rWaitTail _ (fun args => dispatch_tail_acquire_lower args _) rfl
        (fun reach q a' b' => dispatch_tail_wait_syncEdge reach _ q _ a' b')
        (fun args => dispatch_head_wait_ge_lower args _ _)⟩
  | rLdField baseOff rem b rnd f =>
    simp only [extRecvNext] at heq
    by_cases hf : f < E.hidden + 1 + 2 * E.topK
    · simp only [extK25Schema, dif_pos hf, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
      have hSlot : rnd % E.ringCap < E.ringCap := Nat.mod_lt _ E.hCap
      by_cases hfH : f < E.hidden
      · refine ⟨rfl, .rPutWarpLdX, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, ?_⟩
        change DispatchSiteLowered E Bool.true v ch s d .rPutWarpLdX
          (.access .load (extK25SlotAddr E ch.val s.val d.val (rnd % E.ringCap) ⟨f, hf⟩) .plain)
        simp only [extK25SlotAddr, if_pos hfH]
        exact .rPutWarpLdX (rnd % E.ringCap) (baseOff + rnd) hSlot ⟨f, hfH⟩
          (fun args => put_warp_singleton_lower' args _ _)
      · by_cases hfEq : f = E.hidden
        · refine ⟨rfl, .rLdSrcIdxNc, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, ?_⟩
          change DispatchSiteLowered E Bool.true v ch s d .rLdSrcIdxNc
            (.access .load (extK25SlotAddr E ch.val s.val d.val (rnd % E.ringCap) ⟨f, hf⟩) .plain)
          simp only [extK25SlotAddr, if_neg hfH, if_pos hfEq]
          exact .rLdSrcIdxNc (rnd % E.ringCap) hSlot
            (fun args => dd485_726_src_idx_ld_nc_lower args _)
            (fun args => dd485_726_src_idx_ld_coherent_lower args _)
        · let n := f - (E.hidden + 1)
          have hj : n / 2 < E.topK := by dsimp only [n]; omega
          by_cases hEv : n % 2 = 0
          · refine ⟨rfl, .rLdTopkIdx, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, ?_⟩
            change DispatchSiteLowered E Bool.true v ch s d .rLdTopkIdx
              (.access .load (extK25SlotAddr E ch.val s.val d.val (rnd % E.ringCap) ⟨f, hf⟩) .plain)
            simp only [extK25SlotAddr, if_neg hfH, if_neg hfEq, show (f - (E.hidden + 1)) % 2 = 0 from hEv, ↓reduceIte]
            exact .rLdTopkIdx rfl (rnd % E.ringCap) hSlot ⟨n / 2, hj⟩
          · refine ⟨rfl, .rLdTopkWeights, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, ?_⟩
            change DispatchSiteLowered E Bool.true v ch s d .rLdTopkWeights
              (.access .load (extK25SlotAddr E ch.val s.val d.val (rnd % E.ringCap) ⟨f, hf⟩) .plain)
            simp only [extK25SlotAddr, if_neg hfH, if_neg hfEq, show ¬ ((f - (E.hidden + 1)) % 2 = 0) from hEv, ↓reduceIte]
            exact .rLdTopkWeights rfl (rnd % E.ringCap) hSlot ⟨n / 2, hj⟩
    · simp only [extK25Schema, dif_neg hf] at heq; cases heq
  | rStOut baseOff rem b rnd f val =>
    simp only [extRecvNext] at heq
    by_cases hf : f < E.hidden + 1 + 2 * E.topK
    · simp only [extK25Schema, dif_pos hf, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
      have hSlot : rnd % E.ringCap < E.ringCap := Nat.mod_lt _ E.hCap
      by_cases hfH : f < E.hidden
      · refine ⟨rfl, .rPutWarpStX, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, ?_⟩
        change DispatchSiteLowered E Bool.true v ch s d .rPutWarpStX
          (.access .store (extK25OutAddr E d.val (baseOff + rnd) ⟨f, hf⟩) .plain)
        simp only [extK25OutAddr, if_pos hfH]
        exact .rPutWarpStX (rnd % E.ringCap) (baseOff + rnd) hSlot ⟨f, hfH⟩
          (fun args => put_warp_singleton_lower' args _ _)
      · by_cases hfEq : f = E.hidden
        · refine ⟨rfl, .rStRecvSrcIdx, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, ?_⟩
          change DispatchSiteLowered E Bool.true v ch s d .rStRecvSrcIdx
            (.access .store (extK25OutAddr E d.val (baseOff + rnd) ⟨f, hf⟩) .plain)
          simp only [extK25OutAddr, if_neg hfH, if_pos hfEq]
          exact .rStRecvSrcIdx (baseOff + rnd)
        · let n := f - (E.hidden + 1)
          have hj : n / 2 < E.topK := by dsimp only [n]; omega
          by_cases hEv : n % 2 = 0
          · refine ⟨rfl, .rStRecvTopkIdx, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, ?_⟩
            change DispatchSiteLowered E Bool.true v ch s d .rStRecvTopkIdx
              (.access .store (extK25OutAddr E d.val (baseOff + rnd) ⟨f, hf⟩) .plain)
            simp only [extK25OutAddr, if_neg hfH, if_neg hfEq, show (f - (E.hidden + 1)) % 2 = 0 from hEv, ↓reduceIte]
            exact .rStRecvTopkIdx rfl (baseOff + rnd) ⟨n / 2, hj⟩
          · refine ⟨rfl, .rStRecvTopkWeights, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, ?_⟩
            change DispatchSiteLowered E Bool.true v ch s d .rStRecvTopkWeights
              (.access .store (extK25OutAddr E d.val (baseOff + rnd) ⟨f, hf⟩) .plain)
            simp only [extK25OutAddr, if_neg hfH, if_neg hfEq, show ¬ ((f - (E.hidden + 1)) % 2 = 0) from hEv, ↓reduceIte]
            exact .rStRecvTopkWeights rfl (baseOff + rnd) ⟨n / 2, hj⟩
    · simp only [extK25Schema, dif_neg hf] at heq; cases heq
  | rStHead baseOff rem b =>
    simp only [extRecvNext, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
    rcases hv.1 with hRel | hRlx
    · refine ⟨rfl, .rStHead, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, ?_⟩
      change DispatchSiteLowered E Bool.true v ch s d .rStHead
        (.access .store (chHeadAddr ch.val s.val d.val) v.headMode)
      rw [hRel]
      exact .rStHeadRepaired hRel (fun args => dispatch_head_store_repaired_lower args _)
    · refine ⟨rfl, .rStHead, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, ?_⟩
      change DispatchSiteLowered E Bool.true v ch s d .rStHead
        (.access .store (chHeadAddr ch.val s.val d.val) v.headMode)
      rw [hRlx]
      exact .rStHeadUnrepaired hRlx (fun args => dispatch_head_store_unrepaired_lower args _)
  | sStartOff | sEndOff | sSendHead _ | sWaitHead _ | sWriteField _ _ _ | sTail _ | done =>
    simp [extRecvNext] at heq

private theorem extSenderNext_k26_site_lowered (E : ExtendedDispatchParams) (v : ExtVariant)
    (ch : Fin E.numChannels) (s d : Fin E.numRanks) (a : Agent)
    (hAg : a = extSenderGroup ch.val s.val d.val) (pc : ExtPC)
    (hb : SenderPCBounded (extK26Schema E) ch s d pc)
    (h : Emission) (t : List Emission) (k : List (Option MemCell) → ExtPC)
    (heq : extSenderNext (extK26Schema E) v ch s d a pc = .emitGroup h t k) :
    t = [] ∧
    ∃ site : DispatchSite,
      a = siteAgent ch.val s.val d.val site ∧
      h.actor = a ∧
      DispatchSiteLowered E Bool.false v ch s d site h.event := by
  cases pc with
  | sStartOff =>
    simp only [extSenderNext, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
    exact ⟨rfl, .sStartOff, by simp [siteAgent, DispatchSite.isSender, hAg], rfl,
      .sStartOff (fun args => dispatch_offset_store_lower args _)⟩
  | sEndOff =>
    simp only [extSenderNext, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
    exact ⟨rfl, .sEndOff, by simp [siteAgent, DispatchSite.isSender, hAg], rfl,
      .sEndOff (fun args => dispatch_offset_store_lower args _)⟩
  | sSendHead idx =>
    simp only [extSenderNext] at heq
    by_cases hi : idx < (E.chSliceTokens ch).length
    · simp only [extK26Schema, dif_pos hi, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
      exact ⟨rfl, .sSendHead, by simp [siteAgent, DispatchSite.isSender, hAg], rfl,
        .sSendHead ((E.chSliceTokens ch)[idx]'hi) (List.getElem_mem hi)⟩
    · simp only [extK26Schema, dif_neg hi] at heq; cases heq
  | sWaitHead b =>
    simp only [extSenderNext, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
    exact ⟨rfl, .sWaitHead, by simp [siteAgent, DispatchSite.isSender, hAg], rfl,
      .sWaitHead _ (fun args => dispatch_head_wait_ge_lower args _ _)⟩
  | sWriteField b rnd f =>
    simp only [extSenderNext] at heq
    by_cases hf : f < E.hidden + 1
    · simp only [extK26Schema, dif_pos hf, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
      have hRnd : rnd < E.chRouteLen ch s d := hb
      have hSlot : rnd % E.ringCap < E.ringCap := Nat.mod_lt _ E.hCap
      by_cases hfH : f < E.hidden
      · refine ⟨rfl, .sPutWarpX, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, ?_⟩
        change DispatchSiteLowered E Bool.false v ch s d .sPutWarpX
          (.access .store (extK26SlotAddr E ch.val s.val d.val (rnd % E.ringCap) ⟨f, hf⟩) .plain)
        simp only [extK26SlotAddr, if_pos hfH]
        exact .sPutWarpX rnd hRnd ⟨f, hfH⟩ (fun args => put_warp_singleton_lower' args _ _)
      · refine ⟨rfl, .sStSrcIdx, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, ?_⟩
        change DispatchSiteLowered E Bool.false v ch s d .sStSrcIdx
          (.access .store (extK26SlotAddr E ch.val s.val d.val (rnd % E.ringCap) ⟨f, hf⟩) .plain)
        simp only [extK26SlotAddr, if_neg hfH]
        exact .sStSrcIdx (rnd % E.ringCap) hSlot (fun args => dispatch_default_st_lower args _)
    · simp only [extK26Schema, dif_neg hf] at heq; cases heq
  | sTail b =>
    simp only [extSenderNext] at heq
    cases ht : v.tailLeader
    · simp [ht] at heq
    · simp only [ht, ↓reduceIte, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
      exact ⟨rfl, .sTail, by simp [siteAgent, DispatchSite.isSender, hAg], rfl,
        .sTail (fun args => dispatch_tail_release_lower args _)⟩
  | rLdRankPrefix | rWaitStart _ | rLdStart _ | rStRecvChOff _ _ | rWaitEnd _ _
  | rLdEnd _ _ | rWaitTail _ _ _ | rLdField _ _ _ _ _ | rStOut _ _ _ _ _ _
  | rStHead _ _ _ | done =>
    simp [extSenderNext] at heq

private theorem extRecvNext_k26_site_lowered (E : ExtendedDispatchParams) (v : ExtVariant)
    (hv : SupportedRingVariantModes v) (ch : Fin E.numChannels) (s d : Fin E.numRanks) (a : Agent)
    (hAg : a = extRecvGroup ch.val d.val s.val) (pc : ExtPC)
    (h : Emission) (t : List Emission) (k : List (Option MemCell) → ExtPC)
    (heq : extRecvNext (extK26Schema E) v ch s d a pc = .emitGroup h t k) :
    t = [] ∧
    ∃ site : DispatchSite,
      a = siteAgent ch.val s.val d.val site ∧
      h.actor = a ∧
      DispatchSiteLowered E Bool.false v ch s d site h.event := by
  cases pc with
  | rLdRankPrefix =>
    simp only [extRecvNext, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
    exact ⟨rfl, .rLdRankPrefix, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, .rLdRankPrefix⟩
  | rWaitStart rOff =>
    simp only [extRecvNext, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
    exact ⟨rfl, .rWaitStart, by simp [siteAgent, DispatchSite.isSender, hAg], rfl,
      .rWaitStart (fun args => dispatch_offset_wait_ne_lower args _)⟩
  | rLdStart rOff =>
    simp only [extRecvNext, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
    rcases hv.2 with hSys | hGpu
    · refine ⟨rfl, .rLdStart, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, ?_⟩
      change DispatchSiteLowered E Bool.false v ch s d .rLdStart
        (.access .load (chStartOff ch.val s.val d.val) v.offsetLdMode)
      rw [hSys]
      exact .rLdStartRepaired hSys (fun args => dispatch_offset_ld_repaired_lower args _)
    · refine ⟨rfl, .rLdStart, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, ?_⟩
      change DispatchSiteLowered E Bool.false v ch s d .rLdStart
        (.access .load (chStartOff ch.val s.val d.val) v.offsetLdMode)
      rw [hGpu]
      exact .rLdStartUnmodified hGpu (fun args => dispatch_offset_ld_unmodified_lower args _)
  | rStRecvChOff rOff chSt =>
    simp only [extRecvNext, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
    exact ⟨rfl, .rStRecvChOff, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, .rStRecvChOff⟩
  | rWaitEnd rOff chSt =>
    simp only [extRecvNext, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
    exact ⟨rfl, .rWaitEnd, by simp [siteAgent, DispatchSite.isSender, hAg], rfl,
      .rWaitEnd (fun args => dispatch_offset_wait_ne_lower args _)⟩
  | rLdEnd rOff chSt =>
    simp only [extRecvNext, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
    rcases hv.2 with hSys | hGpu
    · refine ⟨rfl, .rLdEnd, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, ?_⟩
      change DispatchSiteLowered E Bool.false v ch s d .rLdEnd
        (.access .load (chEndOff ch.val s.val d.val) v.offsetLdMode)
      rw [hSys]
      exact .rLdEndRepaired hSys (fun args => dispatch_offset_ld_repaired_lower args _)
    · refine ⟨rfl, .rLdEnd, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, ?_⟩
      change DispatchSiteLowered E Bool.false v ch s d .rLdEnd
        (.access .load (chEndOff ch.val s.val d.val) v.offsetLdMode)
      rw [hGpu]
      exact .rLdEndUnmodified hGpu (fun args => dispatch_offset_ld_unmodified_lower args _)
  | rWaitTail baseOff rem b =>
    simp only [extRecvNext, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
    exact ⟨rfl, .rWaitTail, by simp [siteAgent, DispatchSite.isSender, hAg], rfl,
      .rWaitTail _ (fun args => dispatch_tail_acquire_lower args _) rfl
        (fun reach q a' b' => dispatch_tail_wait_syncEdge reach _ q _ a' b')
        (fun args => dispatch_head_wait_ge_lower args _ _)⟩
  | rLdField baseOff rem b rnd f =>
    simp only [extRecvNext] at heq
    by_cases hf : f < E.hidden + 1
    · simp only [extK26Schema, dif_pos hf, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
      have hSlot : rnd % E.ringCap < E.ringCap := Nat.mod_lt _ E.hCap
      by_cases hfH : f < E.hidden
      · refine ⟨rfl, .rPutWarpLdX, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, ?_⟩
        change DispatchSiteLowered E Bool.false v ch s d .rPutWarpLdX
          (.access .load (extK26SlotAddr E ch.val s.val d.val (rnd % E.ringCap) ⟨f, hf⟩) .plain)
        simp only [extK26SlotAddr, if_pos hfH]
        exact .rPutWarpLdX (rnd % E.ringCap) (baseOff + rnd) hSlot ⟨f, hfH⟩
          (fun args => put_warp_singleton_lower' args _ _)
      · refine ⟨rfl, .rLdSrcIdxNc, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, ?_⟩
        change DispatchSiteLowered E Bool.false v ch s d .rLdSrcIdxNc
          (.access .load (extK26SlotAddr E ch.val s.val d.val (rnd % E.ringCap) ⟨f, hf⟩) .plain)
        simp only [extK26SlotAddr, if_neg hfH]
        exact .rLdSrcIdxNc (rnd % E.ringCap) hSlot
          (fun args => dd485_726_src_idx_ld_nc_lower args _)
          (fun args => dd485_726_src_idx_ld_coherent_lower args _)
    · simp only [extK26Schema, dif_neg hf] at heq; cases heq
  | rStOut baseOff rem b rnd f val =>
    simp only [extRecvNext] at heq
    by_cases hf : f < E.hidden + 1
    · simp only [extK26Schema, dif_pos hf, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
      have hSlot : rnd % E.ringCap < E.ringCap := Nat.mod_lt _ E.hCap
      by_cases hfH : f < E.hidden
      · refine ⟨rfl, .rPutWarpStX, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, ?_⟩
        change DispatchSiteLowered E Bool.false v ch s d .rPutWarpStX
          (.access .store (extK26OutAddr E d.val (baseOff + rnd) ⟨f, hf⟩) .plain)
        simp only [extK26OutAddr, if_pos hfH]
        exact .rPutWarpStX (rnd % E.ringCap) (baseOff + rnd) hSlot ⟨f, hfH⟩
          (fun args => put_warp_singleton_lower' args _ _)
      · refine ⟨rfl, .rStRecvSrcIdx, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, ?_⟩
        change DispatchSiteLowered E Bool.false v ch s d .rStRecvSrcIdx
          (.access .store (extK26OutAddr E d.val (baseOff + rnd) ⟨f, hf⟩) .plain)
        simp only [extK26OutAddr, if_neg hfH]
        exact .rStRecvSrcIdx (baseOff + rnd)
    · simp only [extK26Schema, dif_neg hf] at heq; cases heq
  | rStHead baseOff rem b =>
    simp only [extRecvNext, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
    rcases hv.1 with hRel | hRlx
    · refine ⟨rfl, .rStHead, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, ?_⟩
      change DispatchSiteLowered E Bool.false v ch s d .rStHead
        (.access .store (chHeadAddr ch.val s.val d.val) v.headMode)
      rw [hRel]
      exact .rStHeadRepaired hRel (fun args => dispatch_head_store_repaired_lower args _)
    · refine ⟨rfl, .rStHead, by simp [siteAgent, DispatchSite.isSender, hAg], rfl, ?_⟩
      change DispatchSiteLowered E Bool.false v ch s d .rStHead
        (.access .store (chHeadAddr ch.val s.val d.val) v.headMode)
      rw [hRlx]
      exact .rStHeadUnrepaired hRlx (fun args => dispatch_head_store_unrepaired_lower args _)
  | sStartOff | sEndOff | sSendHead _ | sWaitHead _ | sWriteField _ _ _ | sTail _ | done =>
    simp [extRecvNext] at heq

private theorem extRingLaunch_run_dispatch_site_lowered
    (E : ExtendedDispatchParams) (hasTopk : Bool) (S : ExtRingSchema) (v : ExtVariant)
    (hEmit : ∀ a pc σ h t k,
      AgentPCBounded S a pc →
      ((extRingLaunch S v).program a).next pc σ = .emitGroup h t k →
      t = [] ∧
      (∀ vs, AgentPCBounded S a (k vs)) ∧
      ∃ (ch : Fin E.numChannels) (s d : Fin E.numRanks) (site : DispatchSite),
        a = siteAgent ch.val s.val d.val site ∧
        h.actor = a ∧
        DispatchSiteLowered E hasTopk v ch s d site h.event)
    (σ₀ : DistState) (sched : Schedule) (f : Config ExtPC)
    (hRun : Run (extRingLaunch S v) ((extRingLaunch S v).initial σ₀) sched f) :
    ∀ x ∈ f.history, ∀ a e, x.event? = some (a, e) →
      ∃ (ch : Fin E.numChannels) (s d : Fin E.numRanks) (site : DispatchSite),
        a = siteAgent ch.val s.val d.val site ∧
        DispatchSiteLowered E hasTopk v ch s d site e := by
  let Inv (c : Config ExtPC) : Prop :=
    c.pending = [] ∧
    (∀ b pc, c.pc b = some (.ready pc) → AgentPCBounded S b pc) ∧
    (∀ b h t k, c.pc b = some (.waiting h t k) →
      t = [] ∧
      (∀ vs, AgentPCBounded S b (k vs)) ∧
      ∃ (ch : Fin E.numChannels) (s d : Fin E.numRanks) (site : DispatchSite),
        b = siteAgent ch.val s.val d.val site ∧
        h.actor = b ∧
        DispatchSiteLowered E hasTopk v ch s d site h.event) ∧
    (∀ x ∈ c.history, ∀ a e, x.event? = some (a, e) →
      ∃ (ch : Fin E.numChannels) (s d : Fin E.numRanks) (site : DispatchSite),
        a = siteAgent ch.val s.val d.val site ∧
        DispatchSiteLowered E hasTopk v ch s d site e)
  have hInit : Inv ((extRingLaunch S v).initial σ₀) := by
    refine ⟨rfl, ?_, ?_, fun x hx => by cases hx⟩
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
                subst hp; simp [AgentPCBounded, SenderPCBounded]
              · simp only [if_neg hEven, Option.map_some, Option.some.injEq, Cursor.ready.injEq] at hp
                subst hp; simp [AgentPCBounded, hEven]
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
    intro u w ch ⟨hPend, hReady, hWait, hHist⟩ hst
    cases hst with
    | @segment a pc seg mem atPC =>
      refine ⟨hPend, ?_, ?_, ?_⟩
      · intro b pc' hp
        by_cases hb : b = a
        · subst hb
          simp only [Function.update_self] at hp
          cases hn : ((extRingLaunch S v).program b).next pc u.mem <;> simp [hn, Next.cursor] at hp
        · simp only [Function.update_of_ne hb] at hp
          exact hReady b pc' hp
      · intro b h t k hp
        by_cases hb : b = a
        · subst hb
          simp only [Function.update_self] at hp
          cases hn : ((extRingLaunch S v).program b).next pc u.mem with
          | finish => simp [hn, Next.cursor] at hp
          | emitGroup h' t' k' =>
            simp [hn, Next.cursor] at hp
            rcases hp with ⟨rfl, rfl, rfl⟩
            exact hEmit b pc u.mem h' t' k' (hReady b pc atPC) hn
        · simp only [Function.update_of_ne hb] at hp
          exact hWait b h t k hp
      · intro x hx a' e' he
        rw [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact hHist x hx a' e' he
        · cases he
    | @fire a h t k final values atPC owned events =>
      obtain ⟨rfl, hKBound, ch0, s0, d0, site0, hAg0, hHAg0, hSite0⟩ := hWait a h t k atPC
      cases events with
      | @cons _ _ mem pend _ _ _ _ _ _ _ f1 frest =>
        cases frest
        have hPend' : pend = [] := by
          cases f1 with
          | initiate _ _ _ => cases hSite0
          | _ => exact hPend
        refine ⟨hPend', ?_, ?_, ?_⟩
        · intro b pc' hp
          by_cases hb : b = a
          · subst hb
            simp only [Function.update_self, Option.some.injEq, Cursor.ready.injEq] at hp
            subst hp; exact hKBound _
          · simp only [Function.update_of_ne hb] at hp
            exact hReady b pc' hp
        · intro b h' t' k' hp
          by_cases hb : b = a
          · subst hb; simp at hp
          · simp only [Function.update_of_ne hb] at hp
            exact hWait b h' t' k' hp
        · intro x hx a' e' he
          rw [List.mem_append, List.mem_singleton] at hx
          rcases hx with hx | rfl
          · exact hHist x hx a' e' he
          · simp [Occurrence.event?] at he
            rcases he with ⟨rfl, rfl⟩
            exact ⟨ch0, s0, d0, site0, hHAg0.trans hAg0, hSite0⟩
    | @deliver pre post o _ _ hEq =>
      rw [hPend] at hEq; cases pre <;> cases hEq
  have hReach : ∀ {u w : Config ExtPC} {sc : Schedule},
      Inv u → Run (extRingLaunch S v) u sc w → Inv w := by
    intro u w sc hu hr
    induction hr with
    | nil => exact hu
    | cons hst _ ih => exact ih (hStep hu hst)
  exact (hReach hInit hRun).2.2.2

/-- **K25 (`dispatch_main`) run-level address, field-class, and reference-line link** for any
`ExtendedDispatchParams` and any supported variant (`repairedExtVariant`,
`unrepairedHeadModeExtVariant`, `unmodifiedOffsetLdRingVariant`). -/
theorem extendedDispatch_run_site_lowered (E : ExtendedDispatchParams) (v : ExtVariant)
    (hv : SupportedRingVariantModes v) (σ₀ : DistState) (sched : Schedule) (f : Config ExtPC)
    (hRun : Run (extendedDispatchLaunch E v) ((extendedDispatchLaunch E v).initial σ₀) sched f) :
    ∀ x ∈ f.history, ∀ a e, x.event? = some (a, e) →
      ∃ (ch : Fin E.numChannels) (s d : Fin E.numRanks) (site : DispatchSite),
        a = siteAgent ch.val s.val d.val site ∧
        K25SiteLowered E v ch s d site e := by
  have hBase := extRingLaunch_run_dispatch_site_lowered E Bool.true (extK25Schema E) v (by
    intro a pc σ h t k hb heq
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
                    simpa [AgentPCBounded, hCh, hEven, hr, hg] using hb
                  obtain ⟨ht, site, hAg, hAct, hSl⟩ := extSenderNext_k25_site_lowered E v
                    ⟨bx / 2, hCh⟩ ⟨r, hr⟩ ⟨g, hg⟩ _ (by simp [extSenderGroup, hBx]) pc hb' h t k heq
                  refine ⟨ht, fun vs => ?_, ⟨bx / 2, hCh⟩, ⟨r, hr⟩, ⟨g, hg⟩, site, hAg, hAct, hSl⟩
                  simpa [AgentPCBounded, hCh, hEven, hr, hg] using
                    senderNext_preserves_bounded (extK25Schema E) v ⟨bx / 2, hCh⟩ ⟨r, hr⟩ ⟨g, hg⟩ _ pc hb' h t k heq vs
                · simp only [dif_neg hg] at heq; cases heq
              · simp only [dif_neg hr] at heq; cases heq
            · simp only [if_neg hEven] at heq
              by_cases hr : r < (extK25Schema E).numRanks
              · simp only [dif_pos hr] at heq
                by_cases hg : g < (extK25Schema E).numRanks
                · simp only [dif_pos hg] at heq
                  have hBx : 2 * (bx / 2) + 1 = bx := by omega
                  obtain ⟨ht, site, hAg, hAct, hSl⟩ := extRecvNext_k25_site_lowered E v hv
                    ⟨bx / 2, hCh⟩ ⟨g, hg⟩ ⟨r, hr⟩ _ (by simp [extRecvGroup, hBx]) pc h t k heq
                  refine ⟨ht, fun _ => by simp [AgentPCBounded, hCh, hEven],
                    ⟨bx / 2, hCh⟩, ⟨g, hg⟩, ⟨r, hr⟩, site, hAg, hAct, hSl⟩
                · simp only [dif_neg hg] at heq; cases heq
              · simp only [dif_neg hr] at heq; cases heq
          · simp only [dif_neg hCh] at heq; cases heq) σ₀ sched f hRun
  intro x hx a e he
  obtain ⟨ch, s, d, site, hAg, hSl⟩ := hBase x hx a e he
  exact ⟨ch, s, d, site, hAg, hSl, k25_refLine_matches_reference site⟩

/-- **K26 (`cached_dispatch_main`) run-level address, field-class, and reference-line link** for any
`ExtendedDispatchParams` and any supported variant. Every emitted site has `site.k26RefLine = some ln`
(no K25-only `topk_idx`/`topk_weights` site can occur) matching `References.CachedDispatch.text`. -/
theorem extendedCachedDispatch_run_site_lowered (E : ExtendedDispatchParams) (v : ExtVariant)
    (hv : SupportedRingVariantModes v) (σ₀ : DistState) (sched : Schedule) (f : Config ExtPC)
    (hRun : Run (extendedCachedDispatchLaunch E v)
      ((extendedCachedDispatchLaunch E v).initial σ₀) sched f) :
    ∀ x ∈ f.history, ∀ a e, x.event? = some (a, e) →
      ∃ (ch : Fin E.numChannels) (s d : Fin E.numRanks) (site : DispatchSite),
        a = siteAgent ch.val s.val d.val site ∧
        K26SiteLowered E v ch s d site e := by
  have hBase := extRingLaunch_run_dispatch_site_lowered E Bool.false (extK26Schema E) v (by
    intro a pc σ h t k hb heq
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
                    simpa [AgentPCBounded, hCh, hEven, hr, hg] using hb
                  obtain ⟨ht, site, hAg, hAct, hSl⟩ := extSenderNext_k26_site_lowered E v
                    ⟨bx / 2, hCh⟩ ⟨r, hr⟩ ⟨g, hg⟩ _ (by simp [extSenderGroup, hBx]) pc hb' h t k heq
                  refine ⟨ht, fun vs => ?_, ⟨bx / 2, hCh⟩, ⟨r, hr⟩, ⟨g, hg⟩, site, hAg, hAct, hSl⟩
                  simpa [AgentPCBounded, hCh, hEven, hr, hg] using
                    senderNext_preserves_bounded (extK26Schema E) v ⟨bx / 2, hCh⟩ ⟨r, hr⟩ ⟨g, hg⟩ _ pc hb' h t k heq vs
                · simp only [dif_neg hg] at heq; cases heq
              · simp only [dif_neg hr] at heq; cases heq
            · simp only [if_neg hEven] at heq
              by_cases hr : r < (extK26Schema E).numRanks
              · simp only [dif_pos hr] at heq
                by_cases hg : g < (extK26Schema E).numRanks
                · simp only [dif_pos hg] at heq
                  have hBx : 2 * (bx / 2) + 1 = bx := by omega
                  obtain ⟨ht, site, hAg, hAct, hSl⟩ := extRecvNext_k26_site_lowered E v hv
                    ⟨bx / 2, hCh⟩ ⟨g, hg⟩ ⟨r, hr⟩ _ (by simp [extRecvGroup, hBx]) pc h t k heq
                  refine ⟨ht, fun _ => by simp [AgentPCBounded, hCh, hEven],
                    ⟨bx / 2, hCh⟩, ⟨g, hg⟩, ⟨r, hr⟩, site, hAg, hAct, hSl⟩
                · simp only [dif_neg hg] at heq; cases heq
              · simp only [dif_neg hr] at heq; cases heq
          · simp only [dif_neg hCh] at heq; cases heq) σ₀ sched f hRun
  intro x hx a e he
  obtain ⟨ch, s, d, site, hAg, hSl⟩ := hBase x hx a e he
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
    (v : ExtVariant) (ch : Fin E.numChannels) (s d : Fin E.numRanks) (site : DispatchSite)
    (e : Event) (h : DispatchSiteLowered E hasTopk v ch s d site e) :
    match eventAddr? e with
    | some p => p.region.name = siteModelRegion site
    | none => True := by
  cases h <;> rfl

/-- Zero-binder concrete witness for **K25 address, field-class, and reference-line link** at
`numRanks = 2, numChannels = 2, hidden = 2, chunk = 2, ringCap = 2`: exhibits a complete,
race-free K25 run whose every history event satisfies `K25SiteLowered` (exact model-schema
address, exact S2 field-class lowering, and verified `References.Dispatch.text` line match). -/
theorem concreteExtSiteLink_k25_nonVacuous (σ' : DistState) :
    ∃ sched f,
      Run (extendedDispatchLaunch concreteExtWitnessParams repairedExtVariant)
        ((extendedDispatchLaunch concreteExtWitnessParams repairedExtVariant).initial
          (witnessExtDispatchState concreteExtWitnessParams σ')) sched f ∧
      Complete f ∧
      ¬ DataRace (extendedDispatchLaunch concreteExtWitnessParams repairedExtVariant) f.history ∧
      (∀ x ∈ f.history, ∀ a e, x.event? = some (a, e) →
        ∃ (ch : Fin concreteExtWitnessParams.numChannels)
          (s d : Fin concreteExtWitnessParams.numRanks) (site : DispatchSite),
          a = siteAgent ch.val s.val d.val site ∧
          K25SiteLowered concreteExtWitnessParams repairedExtVariant ch s d site e) := by
  obtain ⟨_, sched, f, hRun, hDone, hNoRace, _⟩ := concreteExtWitness_k25_nonVacuous σ'
  exact ⟨sched, f, hRun, hDone, hNoRace,
    extendedDispatch_run_site_lowered concreteExtWitnessParams repairedExtVariant
      repairedRingVariant_supported _ sched f hRun⟩

/-- Zero-binder concrete witness for **K26 address, field-class, and reference-line link** at
`numRanks = 2, numChannels = 2, hidden = 2, chunk = 2, ringCap = 2`: exhibits a complete,
race-free K26 run whose every history event satisfies `K26SiteLowered` (exact model-schema
address, exact S2 field-class lowering, and verified `References.CachedDispatch.text` line match). -/
theorem concreteExtSiteLink_k26_nonVacuous (σ' : DistState) :
    ∃ sched f,
      Run (extendedCachedDispatchLaunch concreteExtWitnessParams repairedExtVariant)
        ((extendedCachedDispatchLaunch concreteExtWitnessParams repairedExtVariant).initial
          (witnessExtCachedDispatchState concreteExtWitnessParams σ')) sched f ∧
      Complete f ∧
      ¬ DataRace (extendedCachedDispatchLaunch concreteExtWitnessParams repairedExtVariant) f.history ∧
      (∀ x ∈ f.history, ∀ a e, x.event? = some (a, e) →
        ∃ (ch : Fin concreteExtWitnessParams.numChannels)
          (s d : Fin concreteExtWitnessParams.numRanks) (site : DispatchSite),
          a = siteAgent ch.val s.val d.val site ∧
          K26SiteLowered concreteExtWitnessParams repairedExtVariant ch s d site e) := by
  obtain ⟨_, sched, f, hRun, hDone, hNoRace, _⟩ := concreteExtWitness_k26_nonVacuous σ'
  exact ⟨sched, f, hRun, hDone, hNoRace,
    extendedCachedDispatch_run_site_lowered concreteExtWitnessParams repairedExtVariant
      repairedRingVariant_supported _ sched f hRun⟩

/-! ## 6. Axiom and Trust Audits -/

#axiomsClean k25_refLine_matches_reference
#axiomsClean k26_refLine_matches_reference
#axiomsClean dispatch_default_st_lower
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
