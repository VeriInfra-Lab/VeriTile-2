# MoE D1 — `all_to_all_single_2d`

D1 (`python/triton_dist/kernels/nvidia/all_to_all_single_2d.py`) implements a two-kernel all-to-all exchange over symmetric BF16 buffers: `all_to_all_single_2d_kernel` pushes variable-length row slices with non-blocking NVSHMEM puts, and `cp_from_recv_buf` unpacks received slices into a contiguous output tensor. [Pinned source](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/all_to_all_single_2d.py) · [Compiled bodies](Kernels.lean) · [Typed signature fixture](SourceCases.lean.in) · [Source check](check_sources.py)

## Synchronization inventory

Line numbers refer to the unmodified pinned file (`a8fd95c2e19825c694aec4eed9a621b216f340f3e7d2d1418331e7d9c345b7c6`). Primitive references (D2, E-NV16, A3, A8, LIT-b07) refer to the [reviewed primitive sources](../../../../documents/dist/PrimitiveSources.md) and [LitmusTable.md](../../../../documents/dist/LitmusTable.md).

| Source | Kernel / phase | Operation, participants and actual scope | Verdict / notes |
| --- | --- | --- | --- |
| `D1:36-39` | `get_element_at` (`@triton.jit`) | Local scalar element extraction via `tl.sum(tl.where(tl.arange(0, size) == idx, tensor, 0))`. | No synchronization event; covered by `with_local_jit_helpers` (`VeriTile/Dist/Frontend/TritonExt/SourceHelpers.lean`). |
| `D1:43-72` | `all_to_all_single_2d_kernel` | Grid `(num_sm,)`, `num_warps=32` (`D1:176-179`). Loops `tgt_rank` over `range(pid, WORLD_SIZE, npid)` and issues whole-CTA `libshmem_device.putmem_nbi_block(dst_ptr, src_ptr, data_size, tgt_rank)` (`D1:67-72`). No `nvshmem_quiet`, `fence`, or signal update. | **Confirmed finding (observed from source; `#664` risk R4):** non-blocking `putmem_nbi_block` returns without completing remote delivery or guaranteeing local source completion; requires an NVSHMEM completion/barrier before any peer reads `recv_buf` or the sender overwrites `send_buf`. Also note `output_split_ptr` (`D1:47`) is passed at `D1:177` and unused in the kernel. |
| `D1:91-94`, `D1:180-204` | `cp_from_recv_buf` (intra-node path, `ctx.world_size <= ctx.local_world_size`) | `if not is_intra_node: nvshmem_barrier_all_on_stream()` (`D1:184-185`) is **skipped**. `cp_from_recv_buf` launches on `(ctx.world_size,)` CTAs (`D1:188-189`), and each CTA `pid` calls `barrier_all_intra_node_atomic_cas_block(ctx.rank, ctx.rank, ctx.world_size, intra_node_sync_buf + pid * world_size)` (`D1:93-94`) before reading `recv_buf[pid * MAX_M * HIDDEN_DIM ..]` (`D1:108`). | **Confirmed finding (observed from source; R4 + LIT-b07 cross-family gap):** (1) Neither CUDA same-stream kernel ordering nor the CUDA `sys`-scope atomic CAS barrier completes prior NVSHMEM `putmem_nbi_block` transfers from `all_to_all_single_2d_kernel` (`D1:67`), so `cp_from_recv_buf` (`D1:108`) can read stale/partial `recv_buf` data on intra-node launches. (2) `cp_from_recv_buf` passes `(ctx.rank, ctx.rank, ctx.world_size)` rather than `(local_rank, ctx.rank, ctx.local_world_size)` (safe only on a single node where `local_rank == rank` and `world_size <= local_world_size`). |
| `D1:184-185`, `D1:189-204` | `cp_from_recv_buf` (inter-node path, `ctx.world_size > ctx.local_world_size`) | Calls `nvshmem_barrier_all_on_stream()` (`D1:185`), then launches `cp_from_recv_buf` with `IS_INTRA_NODE=False` (skipping the K11 CAS barrier and executing the pure masked copy loop `D1:95-112`). | Under D2, `nvshmem_barrier_all_on_stream()` synchronizes PEs and completes prior NVSHMEM operations on the current stream (subject to the D2 / `PrimitiveSources.md` §10 item 4 note). No device-level cross-family gap on a single isolated call. |
| `D1:126-137` | `AllToAllSingle2DContext.__init__` | Allocates `send_buf`, `recv_buf`, and `intra_node_sync_buf` (zeroed at `D1:129`), then calls `nvshmem_barrier_all_on_stream()` (`D1:137`). | Initializes symmetric buffers before first use (same D2 scope as above). `create_all_to_all_single_2d_context` (`D1:145-158`) omits `local_world_size`, hardcoding the default `8`. |
| `D1:174-205` | Host `all_to_all_single_2d` (repeated calls) | Copies `input_tensor` into `ctx.send_buf` (`D1:174`), launches send and copy kernels, and returns `output_tensor` (`D1:205`) with **no** trailing barrier and **no** entry barrier. | **Confirmed cross-call race (observed from source):** across two consecutive calls on the same `AllToAllSingle2DContext`, a faster rank can start the next `all_to_all_single_2d_kernel` and overwrite a peer's `recv_buf` while the peer's `cp_from_recv_buf` is still reading it (and on the intra-node path can overwrite its own `send_buf` at `D1:174` before a prior unquieted `putmem_nbi_block` completes). |
| `D1:139-142` | `AllToAllSingle2DContext.finalize` | Calls `nvshmem_free_tensor_sync` on `send_buf`, `recv_buf`, `intra_node_sync_buf`. | Synchronized teardown (same utility as T02/T03). |

## Verdict

**`findings only`** for the pinned intra-node path and repeated-call host wrapper:
1. **Intra-node uncompleted NBI puts + cross-family barrier (`D1:67, 93-94, 180-194`):** `all_to_all_single_2d_kernel` issues `putmem_nbi_block` without `nvshmem_quiet` or signal completion, `all_to_all_single_2d` skips `nvshmem_barrier_all_on_stream()` when `world_size <= local_world_size`, and `cp_from_recv_buf` synchronizes only with CUDA `sys`-scope CAS (`barrier_all_intra_node_atomic_cas_block`), which does not complete or order NVSHMEM NBI transfers (`#664` risk R4 + LIT-b07).
2. **Repeated-call `recv_buf`/`send_buf` overwrite race (`D1:174-205`):** no barrier separates consecutive calls reusing `ctx.send_buf` and `ctx.recv_buf`.

## Frontend limits recorded in `SourceCases.lean.in`

`Kernels.lean` compiles the complete folded inter-node `cp_from_recv_buf_inter` (`IS_INTRA_NODE=False`) as a typed `ComputeKernel` via `with_local_jit_helpers in with_triton_call` (proving `cp_from_recv_buf_inter_projects` and `cp_from_recv_buf_inter_outputs`), and compiles the `IS_INTRA_NODE=True` K11 barrier prefix (`cp_from_recv_buf_barrier`, `D1:91-94`) as a distributed `Body` under `#912`. Two frontend limits currently reject the verbatim distributed roots, both regression-tested in [SourceCases.lean.in](SourceCases.lean.in):
1. **`all_to_all_single_2d_kernel` (`D1:43-72`):** `tgt_rank - 1` at `D1:62` inside `for tgt_rank in range(pid, WORLD_SIZE, npid):` is rejected in distributed `Body` elaboration by `SignedIntegers.rejectNaturalSub` (`TritonDist: natural-number subtraction in distributed code can truncate negative results; use explicit signed operands`).
2. **`cp_from_recv_buf` (`D1:76-112`, verbatim and `IS_INTRA_NODE=True` folded):** `SignedSum.lower` rejects `get_element_at(output_splits_cumsum, pid - 1)` at `D1:101` with `get_element_at index must be scalar` when `barrier_all_intra_node_atomic_cas_block` precedes it in the same body.

## Fixed variant (`all_to_all_single_2d_fixed.py`)

[all_to_all_single_2d_fixed.py](all_to_all_single_2d_fixed.py) keeps `get_element_at`, `all_to_all_single_2d_kernel`, and `cp_from_recv_buf` byte-identical in AST and repairs the host wrapper `all_to_all_single_2d`:
1. Always issues `nvshmem_barrier_all_on_stream()` between `all_to_all_single_2d_kernel` and `cp_from_recv_buf` and sets `is_intra_node = False` (replacing the uncoupled CUDA CAS barrier after NBI puts with the NVSHMEM stream barrier that completes prior NBI puts under D2).
2. Adds a trailing `nvshmem_barrier_all_on_stream()` after `cp_from_recv_buf` before returning so consecutive calls cannot race on `recv_buf` or `send_buf`.

Neither the original nor the repaired variant is proved here; whole-launch verification belongs to [#182](https://github.com/VeriInfra-Lab/VeriTile-2/issues/182).

## Reproduction and scope

From the repository root run:

```bash
python3 -B bench/dist/moe/all_to_all_single_2d/check_sources.py
lake build bench.dist.moe.all_to_all_single_2d.Kernels
python3 -B scripts/check_docs.py
```

`check_sources.py` verifies the pinned SHA-256, checks both verbatim kernels and their typed `CallSignature` contracts against `SourceCases.lean.in` via `scripts/bench/jit_correspondence.py`, checks the folded `IS_INTRA_NODE=False` body against `Kernels.lean`, checks the barrier prefix and `get_element_at` helper, checks the exact host delta of `all_to_all_single_2d_fixed.py`, runs four rejection controls, and runs `lake env lean --stdin` on `SourceCases.lean.in` to confirm all three frontend diagnostics.
