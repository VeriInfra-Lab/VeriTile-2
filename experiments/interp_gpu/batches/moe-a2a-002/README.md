# `moe-a2a-002` — D1 Original/Repaired & D2 Original/Aligned Functional GPU Batch

Protocol-1 distributed GPU batch for Issue `#1976` (supersedes `moe-a2a-001` from
`#1942` / `#1961`; owner list 40 item 16, owner list 39 decision 6, DL-52 in
`#1929`; Refs `#1942`, `#1961`, `#1929`, `#1922`). Measurements are pending; only
a GPU result bundle at the merged request commit supplies empirical evidence. No
existing GPU batch is modified.

## Why `moe-a2a-002` Supersedes `moe-a2a-001`

In `#1961`, all 4 `d1/original/*` tests of `moe-a2a-001` stopped inside
`harness.py` before NVSHMEM or the kernel started with
`AttributeError: 'function' object has no attribute '__file__'`, because
`import triton_dist.kernels.nvidia.all_to_all_single_2d as installed_d1` resolved
the function attribute exported on `triton_dist.kernels.nvidia` instead of the
submodule. `moe-a2a-002` fixes only installed-submodule loading in `harness.py`
by importing all installed `triton_dist` submodules through
`importlib.import_module` and verifying `isinstance(mod, types.ModuleType)` and
`__file__`. All 12 tests, inputs, shapes, pinned source SHA-256 hashes, timeout,
repeats, judge rules, and predicted verdicts remain unchanged from `moe-a2a-001`.

> **Important:** **Matching repeats do not show race freedom.** Observing
> bit-identical passing repeats on one NVLink pair exercises only the schedules
> realized on that hardware and does not rule out missing completion edges,
> cross-round buffer overwrite races, or out-of-bounds accesses absorbed into
> CUDA allocator slabs.

## Hardware, Environment, and Payload Scope

- **Platform:** one NVLink pair (`sm_90`, `gpus=2`, `nodes=1`, `env="triton-dist"`
  at pinned Triton-distributed `7908e4ea9010bb2238f9f05b28c904fd4b71c60a`),
  `supersedes: "moe-a2a-001"`.
- **Repeats and context reuse:** every test runs **3 fresh repeats** and **2
  consecutive rounds per repeat** reusing a single context (`AllToAllSingle2DContext`
  for D1; `AllToAllContext` for D2) with no harness-inserted cross-rank barrier
  between rounds.
- **Exact integer payloads (no floating-point claim):** inputs are pinned `int8`
  tensors (`[1, 63]` for round 0 and `[-63, -1]` for round 1, disjoint from each
  other, from `0.0` padding, and from the `0x7fcd` sentinel) cast to `bfloat16`
  with zero rounding. Both D1 and D2 perform copy/unpack without floating-point
  arithmetic; floating-point validation belongs to `#1677-#1691`.
- **Launch mode recording:** every test records the 10-element `int32`
  `launch_mode` vector matching `moe-coop-launch-002` (D1 also records
  `copy_launch_mode` for `cp_from_recv_buf` and `d1_path` for observed
  `IS_INTRA_NODE` and host barrier counts; D2 also records `d2_meta` including
  `partial_sum_buf.numel()`).

## Pinned Source Files and Repaired Line Ranges

`harness.py` verifies every SHA-256 below before kernel launch:

| File | Role | Pinned SHA-256 | Repaired line ranges vs pinned original |
| --- | --- | --- | --- |
| [all_to_all_single_2d.py](../../../../bench/dist/moe/all_to_all_single_2d/all_to_all_single_2d.py) | D1 original (also verified against installed `triton_dist`) | `a8fd95c2e19825c694aec4eed9a621b216f340f3e7d2d1418331e7d9c345b7c6` | — |
| [all_to_all_single_2d_fixed.py](../../../../bench/dist/moe/all_to_all_single_2d/all_to_all_single_2d_fixed.py) | D1 host-only repair | `6086aa3f8bc769e0df0fbced7c5c623a872ec28ae4215cfcc0ae97d3ed06e7b4` | L1–3 (header), L183–184 (replaces original L180–185: unconditional `is_intra_node = False` and `nvshmem_barrier_all_on_stream()`), L204 (added trailing `nvshmem_barrier_all_on_stream()` before `return output_tensor`) |
| [all_to_all_vdev_2d_offset.py](../../../../bench/dist/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset.py) | D2 original (also verified against installed `triton_dist`) | `9dd3118ad52069791b1ba7915660fc1cc378fa21f787ab70f6ed10affe0a02d8` | — |
| [all_to_all_vdev_2d_offset_aligned.py](../../../../bench/dist/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset_aligned.py) | D2 aligned-scan repair (`#1627`) | `0a9e69837bd27a18a77c9aaa345815cdb705e1cf888df793e9d3c655451314c2` | L1–3 (header), L142 (replaces original L139: `if is_valid_tile and lane_id < valid_len:`), L533–556 (new `_scan_workspace_elems` capacity & signed-int32 bounds check), L572 & L593 (replaces original L563–564: allocates `partial_sum_buf` with `partial_elems` entries) |
| `triton_dist/utils.py` | Installed `7908e4ea` runtime module | `d2b8db838d277ad29c0c6634300e856570899f91481a7f0974630a40e54d85ba` | — |
| `triton_dist/kernels/nvidia/common_ops.py` | Installed `7908e4ea` runtime module | `a75b45bc36093bdb477259c160fd2845bf7b128c6c05ac1f16357ccd35307979` | — |

## D1 `IS_INTRA_NODE=False` and Logical-Node Scope

- In original `all_to_all_single_2d.py` (`D1:180–185`), the host chooses
  `is_intra_node = (ctx.world_size <= ctx.local_world_size)`. Because the
  convenience helper `create_all_to_all_single_2d_context` (`D1:145–158`) omits
  `local_world_size` and hardcodes `8`, the harness instantiates
  `AllToAllSingle2DContext(..., local_world_size=LOCAL_WORLD_SIZE)` directly.
- Under `triton-dist` (`LOCAL_WORLD_SIZE=2`), original D1 executes
  `IS_INTRA_NODE=True` (skipping `nvshmem_barrier_all_on_stream()`, calling K11
  `barrier_all_intra_node_atomic_cas_block` under A8, and omitting the trailing
  barrier), whereas repaired D1 unconditionally executes `IS_INTRA_NODE=False`
  with both mid and trailing barriers.
- Under `triton-dist-logical-nodes` (`logical_nodes=2`, `LOCAL_WORLD_SIZE=1`),
  both original and repaired D1 execute `IS_INTRA_NODE=False` (`d1_path` records
  `[0, 0, 1, 1]` for original — mid barrier only — and `[0, 0, 2, 2]` for fixed
  — mid plus trailing barrier).
- **What cannot run on one NVLink pair:** logical nodes on a single host provide
  control-flow coverage only and never count as physical multi-node runs (see
  [GpuInterNodeRuns.md](../../../../documents/GpuInterNodeRuns.md)). NVSHMEM
  assigns both processes the same host hash and still transfers over local P2P /
  NVLink rather than an inter-host NIC/RDMA/IBGDA fabric. In addition, under the
  2026-12-04 owner decision (list `bh` option (ii);
  [PrimitiveSources.md](../../../../documents/dist/PrimitiveSources.md),
  `host_barrier_on_stream`), the signed model makes no source-level claim for
  `NVSHMEMI_JOB_GPU_LDST` or `NVSHMEMI_JOB_GPU_LDST_ATOMICS` direct load/store
  runs.

## Cases and Predicted Verdicts

References point to [TargetLedger.md](../../../../documents/TargetLedger.md)
(D1 and D2 rows), [D1 REPORT.md](../../../../bench/dist/moe/all_to_all_single_2d/REPORT.md),
and [D2 REPORT.md](../../../../bench/dist/moe/all_to_all_vdev_2d_offset/REPORT.md).

| Test ID | Launcher / Topology | Shape & Key Parameters | Predicted Verdict | Ledger / Lean Reference & Notes |
| --- | --- | --- | --- | --- |
| `d1/original/one_node/normal` | `triton-dist` (`IS_INTRA_NODE=True`, A8) | `hidden_dim=64`, `num_sm=2`, `splits=[[3,5],[5,3]]` then `[[6,2],[2,6]]` | pass or mismatch (`flaky`/payload) | TargetLedger D1; D1 REPORT findings 1 & 2 (`D1:67, 93–94, 174–205`); `Proofs/Negatives.lean` (`missing_trailing_barrier_defects`, `NoTrail.missing_trailing_barrier_not_drf`); K11 reused across 2 rounds under A8; `#664` risk R4 |
| `d1/original/one_node/boundary` | `triton-dist` (`IS_INTRA_NODE=True`, A8) | `hidden_dim=48` (masked), `num_sm=1 < W`, `splits=[[0,5],[3,2]]` then `[[4,1],[2,3]]` | pass or mismatch (`flaky`/payload) | TargetLedger D1; D1 REPORT findings 1 & 2 (`D1:67, 93–94, 174–205`); `Proofs/Negatives.lean` (`missing_trailing_barrier_defects`); zero split + narrow grid + column tail mask |
| `d1/original/logical_nodes/normal` | `triton-dist-logical-nodes` (`logical_nodes=2`, `IS_INTRA_NODE=False`) | `hidden_dim=64`, `num_sm=2`, `splits=[[3,5],[5,3]]` then `[[6,2],[2,6]]` | pass or mismatch (`flaky`/payload) | TargetLedger D1; D1 REPORT finding 2 (`D1:174–205`); `Proofs/Negatives.lean` (`missing_trailing_barrier_defects`): mid barrier `D1:185` executes (skipping K11), trailing barrier still absent |
| `d1/original/logical_nodes/boundary` | `triton-dist-logical-nodes` (`logical_nodes=2`, `IS_INTRA_NODE=False`) | `hidden_dim=48`, `num_sm=1 < W`, `splits=[[0,5],[3,2]]` then `[[4,1],[2,3]]` | pass or mismatch (`flaky`/payload) | TargetLedger D1; D1 REPORT finding 2 (`D1:174–205`); `Proofs/Negatives.lean` (`missing_trailing_barrier_defects`): `IS_INTRA_NODE=False` without trailing barrier on narrow grid + zero split |
| `d1/fixed/one_node/normal` | `triton-dist` (`IS_INTRA_NODE=False`) | `hidden_dim=64`, `num_sm=2`, 2 rounds | pass | TargetLedger D1 (`all_to_all_single_2d_fixed.py` L183–184, L204; signed `Contract.single_call_correct`, unsigned model-level `Contract.two_call_reuse_correct`); list `bh` option (ii) caveat applies on direct load/store runs |
| `d1/fixed/one_node/boundary` | `triton-dist` (`IS_INTRA_NODE=False`) | `hidden_dim=48`, `num_sm=1 < W`, zero split, 2 rounds | pass | TargetLedger D1 (`all_to_all_single_2d_fixed.py` L183–184, L204; unsigned `#1472` `Grid.post` / `D1GridOutput` narrow-grid evidence) |
| `d1/fixed/logical_nodes/normal` | `triton-dist-logical-nodes` (`logical_nodes=2`, `IS_INTRA_NODE=False`) | `hidden_dim=64`, `num_sm=2`, 2 rounds | pass | TargetLedger D1 (signed `Contract.single_call_correct`); single-host logical-node control flow (`d1_path=[0,0,2,2]`) |
| `d1/fixed/logical_nodes/boundary` | `triton-dist-logical-nodes` (`logical_nodes=2`, `IS_INTRA_NODE=False`) | `hidden_dim=48`, `num_sm=1 < W`, zero split, 2 rounds | pass | TargetLedger D1 (`#1472` narrow-grid evidence); single-host logical-node control flow (`d1_path=[0,0,2,2]`) |
| `d2/original/normal` | `triton-dist` (A8 + A9 coop) | `ne=2`, `MAJOR_ALIGN=1` (flat), `grid_size=2`, `token_len=64`, 2 rounds | pass | TargetLedger D2 (signed flat-scan domain `v1_executed_scan_allToAllV`, `perThread_headline`; undocumented reliance E-NV6/D7 missing `quiet` after `D2:291`; unproved inter-round `send_data` retention) |
| `d2/original/boundary` | `triton-dist` (A8 + A9 coop) | `ne=3`, `MAJOR_ALIGN=4` (aligned, empty expert row), `grid_size=2`, `token_len=64`, 2 rounds | `runtime_error` or slab-absorbed pass | TargetLedger D2 & `Separate D2 aligned-scan variant (#1627)`; `Proofs/AlignedLaunch.lean` & `check_aligned_indices.py` (`#1530`): `partial_sum_buf[2]` < `total_tiles=3` (warp 2 writes index 2 out-of-bounds) and idle warps 3..31 lack `is_valid_tile` at `D2:139` (out-of-bounds `partial_sum_ptr[2..30]` reads & `local_offset_buf[6..63]` writes; 512-byte CUDA slabs may silently absorb writes without `compute-sanitizer`) |
| `d2/aligned/normal` | `triton-dist` (A8 + A9 coop) | `ne=2`, `MAJOR_ALIGN=1`, `grid_size=2`, `token_len=64`, 2 rounds | pass | TargetLedger D2 & `#1627` (`all_to_all_vdev_2d_offset_aligned.py`: flat arm byte-identical; `_scan_workspace_elems(2,2)=2`; unsigned index-safety repair only) |
| `d2/aligned/boundary` | `triton-dist` (A8 + A9 coop) | `ne=3`, `MAJOR_ALIGN=4` (empty expert row), `grid_size=2`, `token_len=64`, 2 rounds | pass | TargetLedger D2 & `#1627` (`all_to_all_vdev_2d_offset_aligned.py` L142 `is_valid_tile` guard, L533–556 `_scan_workspace_elems(2,3)=3`, L572/L593 `partial_sum_buf[3]`; D2 REPORT `#1627` section; unsigned index-safety repair only; missing `quiet` after `D2:291` unchanged) |

## Offline Judging and Self-Test

```sh
env -u PYTHONPATH python3 -B -m unittest discover -s experiments/interp_gpu/batches/moe-a2a-002 -p 'test_*.py' -v
PYTHONPATH=scripts python3 experiments/interp_gpu/batches/moe-a2a-002/judge.py \
    <bundle-dir> --request-commit <40-hex>
```

See [GpuExchangeProtocol.md](../../../../documents/GpuExchangeProtocol.md) for
protocol-1 execution, DL-03 platform evidence, and A8 judging rules.
