# MoE D1 — `all_to_all_single_2d`

D1 (`python/triton_dist/kernels/nvidia/all_to_all_single_2d.py`) implements a two-kernel all-to-all exchange over symmetric BF16 buffers: `all_to_all_single_2d_kernel` pushes variable-length row slices with non-blocking NVSHMEM puts, and `cp_from_recv_buf` unpacks received slices into a contiguous output tensor. [Pinned source](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/all_to_all_single_2d.py) · [Compiled bodies](Kernels.lean) · [Typed signature fixture](SourceCases.lean.in) · [Source check](check_sources.py)

## Synchronization inventory

Line numbers refer to the unmodified pinned file (`a8fd95c2e19825c694aec4eed9a621b216f340f3e7d2d1418331e7d9c345b7c6`). Primitive references (D2, E-NV16, A3, A8, `host_barrier_on_stream`) refer to the [reviewed primitive sources](../../../../documents/dist/PrimitiveSources.md).

| Source | Kernel / phase | Operation, participants and actual scope | Verdict / notes |
| --- | --- | --- | --- |
| `D1:36-39` | `get_element_at` (`@triton.jit`) | Local scalar element extraction via `tl.sum(tl.where(tl.arange(0, size) == idx, tensor, 0))`. | No synchronization event; covered by `with_local_jit_helpers` (`VeriTile/Dist/Frontend/TritonExt/SourceHelpers.lean`). |
| `D1:43-72` | `all_to_all_single_2d_kernel` | Grid `(num_sm,)`, `num_warps=32` (`D1:176-179`). Loops `tgt_rank` over `range(pid, WORLD_SIZE, npid)` and issues whole-CTA `libshmem_device.putmem_nbi_block(dst_ptr, src_ptr, data_size, tgt_rank)` (`D1:67-72`). No `nvshmem_quiet`, `fence`, or signal update. | **(I), unverified (`#664` risk R4, conditional on open list-bh NVLink-path decision):** non-blocking `putmem_nbi_block` returns without an explicit in-kernel NVSHMEM completion; whether the kernel boundary completes NBI puts on `NVSHMEMI_JOB_GPU_LDST` (NVLink direct load/store) runs is an open owner decision in `PrimitiveSources.md` (`host_barrier_on_stream`, NVLink direct load/store path). Where kernel-boundary completion does not hold, an explicit NVSHMEM completion/barrier is required before any peer reads `recv_buf` or the sender overwrites `send_buf`. Also note `output_split_ptr` (`D1:47`) is passed at `D1:177` and unused in the kernel. |
| `D1:91-94`, `D1:180-204` | `cp_from_recv_buf` (intra-node path, `ctx.world_size <= ctx.local_world_size`) | `if not is_intra_node: nvshmem_barrier_all_on_stream()` (`D1:184-185`) is **skipped**. `cp_from_recv_buf` launches on `(ctx.world_size,)` CTAs (`D1:188-189`), and each CTA `pid` calls `barrier_all_intra_node_atomic_cas_block(ctx.rank, ctx.rank, ctx.world_size, intra_node_sync_buf + pid * world_size)` (`D1:93-94`) before reading `recv_buf[pid * MAX_M * HIDDEN_DIM ..]` (`D1:108`). | **(I), unverified (`#664` risk R4, conditional on open list-bh NVLink-path decision):** (1) On `NVSHMEMI_JOB_GPU_LDST` runs, whether stream-ordered kernel exit completes `putmem_nbi_block` stores before `cp_from_recv_buf`'s `sys`-scope CAS barrier is undecided (`PrimitiveSources.md`, `host_barrier_on_stream`, list bh); if kernel exit does not complete those NBI puts, stream order plus the CUDA CAS barrier does not complete them and `cp_from_recv_buf` (`D1:108`) can read stale/partial `recv_buf` data. (2) `cp_from_recv_buf` passes `(ctx.rank, ctx.rank, ctx.world_size)` rather than `(local_rank, ctx.rank, ctx.local_world_size)` (safe only on a single node where `local_rank == rank` and `world_size <= local_world_size`). |
| `D1:184-185`, `D1:189-204` | `cp_from_recv_buf` (inter-node path, `ctx.world_size > ctx.local_world_size`) | Calls `nvshmem_barrier_all_on_stream()` (`D1:185`), then launches `cp_from_recv_buf` with `IS_INTRA_NODE=False` (skipping the K11 CAS barrier and executing the pure masked copy loop `D1:95-112`). | Under D2, `nvshmem_barrier_all_on_stream()` synchronizes PEs and completes prior NVSHMEM operations on the current stream (subject to the D2 / `PrimitiveSources.md` §10 item 4 note). No device-level cross-family gap on a single isolated call. |
| `D1:126-137` | `AllToAllSingle2DContext.__init__` | Allocates `send_buf`, `recv_buf`, and `intra_node_sync_buf` (zeroed at `D1:129`), then calls `nvshmem_barrier_all_on_stream()` (`D1:137`). | Initializes symmetric buffers before first use (same D2 scope as above). `create_all_to_all_single_2d_context` (`D1:145-158`) omits `local_world_size`, hardcoding the default `8`. |
| `D1:174-205` | Host `all_to_all_single_2d` (repeated calls) | Copies `input_tensor` into `ctx.send_buf` (`D1:174`), launches send and copy kernels, and returns `output_tensor` (`D1:205`) with **no** trailing barrier and **no** entry barrier. | **(I) Repeated-call reuse race** (under the caller assumption of two consecutive calls on one `AllToAllSingle2DContext` with no collective barrier between them): a faster rank can start the next `all_to_all_single_2d_kernel` and overwrite a peer's `recv_buf` while the peer's `cp_from_recv_buf` is still reading it; **(I), unverified (conditional on list bh):** on the intra-node path, if kernel exit does not complete `putmem_nbi_block`, the next call at `D1:174` can also overwrite `send_buf` before a prior unquieted put completes. |
| `D1:139-142` | `AllToAllSingle2DContext.finalize` | Calls `nvshmem_free_tensor_sync` on `send_buf`, `recv_buf`, `intra_node_sync_buf`. | Synchronized teardown (same utility as T02/T03). |

## Verdict

**`findings only`** for the pinned repeated-call host wrapper, plus a conditional intra-node risk:
1. **(I), unverified — intra-node uncompleted NBI puts (`D1:67, 93-94, 180-194`, `#664` risk R4):** `all_to_all_single_2d_kernel` issues `putmem_nbi_block` without `nvshmem_quiet` or signal completion, `all_to_all_single_2d` skips `nvshmem_barrier_all_on_stream()` when `world_size <= local_world_size`, and `cp_from_recv_buf` synchronizes with `barrier_all_intra_node_atomic_cas_block`. Whether kernel-boundary exit completes those NBI puts on `NVSHMEMI_JOB_GPU_LDST` (NVLink direct load/store) runs is an open owner decision in `PrimitiveSources.md` (`host_barrier_on_stream`, list bh); this finding is conditional on that decision.
2. **(I) Repeated-call `recv_buf` overwrite race (`D1:174-205`):** under two consecutive calls on one `AllToAllSingle2DContext` with no collective barrier between them, no barrier separates a faster rank's next `all_to_all_single_2d_kernel` write to a peer's `recv_buf` from the peer's in-progress `cp_from_recv_buf` read (and **(I), unverified, conditional on list bh:** the intra-node `send_buf` reuse at `D1:174`).

## Frontend limits recorded in `SourceCases.lean.in`

`Kernels.lean` compiles the verbatim distributed `all_to_all_single_2d_kernel` (`D1:43-72`, elaborated under guarded strided-loop subtraction in [#1094](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1094)), the complete folded inter-node `cp_from_recv_buf_inter` (`IS_INTRA_NODE=False`) as a typed `ComputeKernel` via `with_local_jit_helpers in with_triton_call` (proving `cp_from_recv_buf_inter_projects` and `cp_from_recv_buf_inter_outputs`), and the `IS_INTRA_NODE=True` K11 barrier prefix (`cp_from_recv_buf_barrier`, `D1:91-94`) as a distributed `Body` under `#912`. One frontend limit currently rejects the remaining verbatim distributed root (`cp_from_recv_buf`, two diagnostics in [SourceCases.lean.in](SourceCases.lean.in), tracked in [#1095](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1095)):
1. **`cp_from_recv_buf` (`D1:76-112`, verbatim and `IS_INTRA_NODE=True` folded):** `SignedSum.lower` rejects `get_element_at(output_splits_cumsum, pid - 1)` at `D1:101` with `get_element_at index must be scalar` when `barrier_all_intra_node_atomic_cas_block` precedes it in the same body.

## Fixed variant (`all_to_all_single_2d_fixed.py`)

[all_to_all_single_2d_fixed.py](all_to_all_single_2d_fixed.py) keeps `get_element_at`, `all_to_all_single_2d_kernel`, and `cp_from_recv_buf` byte-identical in AST and repairs the host wrapper `all_to_all_single_2d`:
1. Always issues `nvshmem_barrier_all_on_stream()` between `all_to_all_single_2d_kernel` and `cp_from_recv_buf` and sets `is_intra_node = False` (**`(I), unverified`**, conditional on the open `host_barrier_on_stream` NVLink-path decision in `PrimitiveSources.md`, list bh: intended to unify intra- and inter-node completion under D2 where `host_barrier_on_stream` applies).
2. Adds a trailing `nvshmem_barrier_all_on_stream()` after `cp_from_recv_buf` before returning so consecutive calls cannot race on `recv_buf` or `send_buf`.

Neither the original nor the repaired variant is proved here; whole-launch verification belongs to [#182](https://github.com/VeriInfra-Lab/VeriTile-2/issues/182).

## Reproduction and scope

From the repository root run:

```bash
python3 -B bench/dist/moe/all_to_all_single_2d/check_sources.py
lake build bench.dist.moe.all_to_all_single_2d.Kernels
python3 -B scripts/check_docs.py
```

`check_sources.py` verifies the pinned SHA-256, checks both verbatim kernels and their typed `CallSignature` contracts against `SourceCases.lean.in` via `scripts/bench/jit_correspondence.py`, checks the compiled verbatim `all_to_all_single_2d_kernel` and folded `IS_INTRA_NODE=False` body against `Kernels.lean`, checks the barrier prefix and `get_element_at` helper, checks the exact host delta of `all_to_all_single_2d_fixed.py`, runs four rejection controls, and runs `lake env lean --stdin` on `SourceCases.lean.in` to confirm the two remaining frontend diagnostics.
