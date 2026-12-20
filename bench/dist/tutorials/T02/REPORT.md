# Tutorial 02 — intra-node allgather

The original launches one transfer to **itself** per rank. The repaired launch keeps the grid size, disables that transfer and initializes its own ready flag before the device-phase barrier. The host pull phase already skips self. The source asserts a single node and uses FP16 payloads and 64-bit signal storage. The two versions share one complete typed device body in [Kernels.lean](Kernels.lean). [Pinned tutorial](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/02-intra-node-allgather.py)

## Synchronization inventory

Line numbers refer to the pinned source before the attribution header. D2, E-NV8/12/16, W2, I6 and the same-rank stream-order conditions come from the [reviewed primitive sources](../../../../documents/dist/PrimitiveSources.md). The source has **one** device synchronization call, with no kernel wait or fence in either phase.

| Source | Operation, participants and actual scope |
| --- | --- |
| 135–157 | Each PE initializes the group and symmetric buffers. The Torch all-gather through the group constructs the reference result. This is a separate collective. |
| 161–168 | Each rank initializes its local slice and zeros all its flags on its current stream. All PEs participate in the NVSHMEM stream barrier before any peer pulls. Under D2, on an NVLink-only system the pulling PE sees the peer’s prior initialization: no issue found on this edge. Otherwise D2 covers only each PE’s own objects, so visibility to a peer copy engine is an issue. The single-node assertion does not establish NVLink-only connectivity. |
| 70–100, 169–172 | Inside the actual current stream, destination rank `r` copies a remote rank `s`'s own initialized slice into local slice `s`. For every `s ≠ r`, the host then enqueues a **32-bit** driver write of 1 at local flag `[r][s]`, whose full 64-bit storage was zeroed. The driver call has no release/peer acquire guarantee in the approved sources (the same boundary as W2/I6). The original and fixed programs never use this word as a payload-visibility wait. A caller supplying another stream separately owes the required dependencies. |
| 175–184, 210–219 | Each `dist_print(..., need_sync=True)` calls a Torch distributed barrier for each allowed rank before printing. Flags are printed. The two assertions compare payloads with the reference. Neither is a flag wait. |
| 188–195 | Reset and initialize local input/signal state on the current stream, then barrier across all PEs (D2). In the fixed variant the local rank sets its own ready flag to 1 before this barrier. The same D2 split applies at line 195: no issue found for visibility of a peer’s initialization on an NVLink-only system; otherwise the barrier alone leaves that visibility an issue. This second barrier precedes the device push phase. Section 10 item 4 of PrimitiveSources records the conflicting release note, so an unconditional global guarantee remains open. |
| 107–131, 196–205 | CTA `p` of rank `r` dispatches to PE `(r+p+1)%n`. The symmetric source operand refers to the caller; the equal-looking destination operand refers to the selected PE. The operation transfers exactly `elem_per_rank * size_per_elem` bytes, then signals `[destination][r]` with SET 1. The NVSHMEM put-with-signal orders its **own** transfer with its signal update (E-NV8/12); all threads of that block participate (E-NV16). No CUDA-family acquire is inferred. |
| 207, 221–224 | The current stream issues a final all-PE barrier before device-path observations. Each synchronized free calls device synchronize before and after freeing the local symmetric allocation. Finalization destroys the distributed runtime/group. |

The utility implementations are at [allocation and cleanup](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/utils.py#L257-L279), [stream barrier](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/utils.py#L304-L312) and [rank-ordered printing](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/utils.py#L441-L471). The example passes its actual current stream. Any later proof using #729 must instantiate its same-rank, same-stream premises for this tutorial. T02 has no dedicated row in the current table.

## Self-transfer and repair

For positive `n`, CTA `p=n−1` selects `(r+n)%n=r`. Source and destination are then the very same bytes of slice `r`. When `n≥2` other CTAs can independently read them to send elsewhere. For example, on rank 0 with two ranks, CTA 0 reads local slice 0 for PE 1 and CTA 1 writes those same local bytes. The source supplies no inter-CTA order here. For every `n ≥ 2` and positive width, the [original dispatch proof](OriginalRace.lean) constructs a reachable write/read race on cell zero in the model. The [host instance](../../../../tests/lean/dist/Tutorial02SourceBridge.lean) specializes the width to `(8192 / n) * 12288` when `2 ≤ n ≤ 8192`, so each rank has at least one row. With dispatch bound `n−1`, active CTAs cover every remote peer exactly once; at `n=1` the valid grid executes no transfer. The original's self flag reaches 1 from its self-put; the fix preserves it without that write to the payload.

## Reproduction and scope

From the repository root run:

```bash
python3 bench/dist/tutorials/T02/check_sources.py
lake build bench.dist.tutorials.T02.Kernels
python3 scripts/check_docs.py
```

The static client checks the upstream SHA-256 below the header, discovers the real distributed JIT in both files, compares every body statement and operand with the quotation, checks the exact two host edits, and exercises the singleton and four multi-rank sizes. The Lean scalar parameters are modeled as integers; Triton specializes the actual host values, all of which fit in 32 bits here. The fixed file also replaces the upstream comment at line 194. The pinned bytes hash to `803f0cbbefe90d695b808cc88802fe0f807663e6e64125b87cf25eb761a72757`. Changing the quoted peer calculation or the fixed host dispatch bound makes the client fail.

The registered source check calls the shared JIT correspondence checker on both live Python files. Each matches both device statements and the same typed launch signature, including the FP16 payload and int64 signal pointers, the five integer scalars, and the dispatch constexpr. The [device-phase proof](Correct.lean) gives race freedom on every reachable prefix, the physical allgather on every complete run, and one complete run. The [prefix proof](Proofs/Completion.lean) shows that every finite prefix admits a completing suffix. [Dispatch](Dispatch.lean) carries that result to the repaired source launch. This is a possibility in the model, without a physical termination guarantee. The [signature scope and concrete instances](Proofs/README.md) delimit the result under [#152](https://github.com/VeriInfra-Lab/VeriTile-2/issues/152). GPU execution and the host pull phase remain outside that proof.
