# `moe-a2a-inter-node-001` — D3 Original and Repaired Logical-Nodes GPU Batch

Protocol-1 distributed GPU batch for Issue `#2497` (owner list 63 items 5 and 7,
owner list 39 decision 6, DL-52 in
[TargetLedger.md](../../../../documents/TargetLedger.md)). Measurements are
pending; only a judged GPU result bundle at the merged request commit supplies
empirical evidence. No report is created under `experiments/interp_gpu/reports/`
until a judged result bundle exists, and no existing GPU batch or `bench/` file
is modified.

> **Important:** **Matching repeats do not show race freedom.** Observing
> bit-identical passing repeats on one NVLink pair exercises only the schedules
> realized on that hardware and does not rule out missing completion edges,
> cross-round signal or buffer races, or inter-node fabric reordering.

## Hardware, Environment, and Payload Scope

- **Platform:** one H800 NVLink pair (`sm_90`, `gpus=2`, `nodes=1`,
  `env="triton-dist"` at pinned Triton-distributed
  `7908e4ea9010bb2238f9f05b28c904fd4b71c60a`), `supersedes: null`.
- **Launcher and logical-nodes topology:** `triton-dist-logical-nodes` with
  `ranks=2`, `logical_nodes=2`, `local_ranks=1` (`LOCAL_WORLD_SIZE=1`,
  `nnodes=2`, `meta.json` `topology="logical-nodes"`), following
  [tutorial-03-06](../tutorial-03-06/batch.json) and
  [GpuInterNodeRuns.md](../../../../documents/GpuInterNodeRuns.md).
- **Exclusive pair:** **no** (no timing, small tensors, NVSHMEM heap ~1 GB per
  rank; may run on a partially occupied NVLink pair per owner list 63 item 5).
- **Repeats and context reuse:** every test runs **10 fresh repeats** and **2
  consecutive rounds per repeat** reusing one `AllToAllContext`
  (`all_to_all_vdev_2d`, `rank_in_row=True`, `has_input_offset=False`,
  `major_align=1`) with no harness-inserted cross-rank barrier between rounds,
  exercising C8 signal-pad reset and pinned `send_recv_num_tokens` ring stages.
- **Exact integer payloads (no floating-point claim):** inputs are pinned `int8`
  tensors (`[1, 63]` for round 0 and `[-63, -1]` for round 1, disjoint from each
  other, from `0.0` trailing padding, and from the `0x7fcd` sentinel) cast to
  `bfloat16` with zero rounding. D3 performs copy/routing without floating-point
  arithmetic.
- **DL-03 and launch mode recording:** every test records DL-03 platform facts
  (`gpurun.platform_facts.require_platform`) and the 10-element `int32`
  `launch_mode` vector matching `moe-coop-launch-002` and `moe-a2a-002`.

## Logical-Nodes Scope Boundary

Running 2 ranks as 2 logical nodes of 1 rank each on a single physical host
exercises `nnodes = 2` branches, per-node offset tables, cross-node relay signal
words, and the repaired relay-forwarding path (`fwd_buffer` / `fwd_signal`),
while preserving the explicit boundary of
[GpuInterNodeRuns.md](../../../../documents/GpuInterNodeRuns.md):

- Single-host logical-nodes coverage (`logical_nodes_single_host`) never counts
  as a physical multi-node NIC/RDMA/IBGDA run; NVSHMEM still transfers over
  local P2P/NVLink on one host.
- With `local_world_size = 1`, each node has a single local rank (`local_rank =
  0`), so same-node third-rank pulls (`LIT-c08` / `LIT-c10`) and multi-rank
  intra-node K11 CAS contention (`localWorldSize >= 2` in
  `Proofs/K11FlagReuseOwnRank.lean`) are not exercised at 2 ranks.

## Pinned Source Files

`harness.py` verifies every SHA-256 below before kernel launch. Every imported
installed `triton_dist` submodule is loaded via `importlib.import_module` and
verified immediately through `verify_pinned_module`.

| File | Role | Pinned SHA-256 | Notes |
| --- | --- | --- | --- |
| [all_to_all_vdev_2d_offset_inter_node.py](../../../../bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node.py) | D3 original (vendored with 3-line attribution header) | `3935f9471df2d6364b7b985be41ddbe24e9768bbde6650be77700dacf43594d5` | Stripped upstream body SHA-256: `d66f08375db9bc2fcf109c118c9820fb68d0279a91cfb907616ca0c6b2ff7d4b` (also verified against installed `triton_dist.kernels.nvidia.all_to_all_vdev_2d_offset_inter_node`) |
| [all_to_all_vdev_2d_offset_inter_node_fixed.py](../../../../bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node_fixed.py) | D3 repaired (`#185` P4: C1–C16, H1–H2) | `87d8a638884095be2e201e72a4017e9883a98fe4e42219c5a7c804991d05d766` | C8 NVSHMEM `signal_op SET 0` + `quiet`, C1/C5/C7 pre-grid-barrier `quiet`, C2 Hop-1 `quiet` before `per_node_data_signal` ADD, C3/C4/C12/C14 `signal_wait_until`, C9–C11/C13 relay forwarding into `fwd_buffer`, C15 K11 CAS barrier deleted |
| `triton_dist/utils.py` | Installed `7908e4ea` runtime module | `d2b8db838d277ad29c0c6634300e856570899f91481a7f0974630a40e54d85ba` | Verified via `verify_pinned_module` |
| `triton_dist/kernels/nvidia/common_ops.py` | Installed `7908e4ea` runtime module | `a75b45bc36093bdb477259c160fd2845bf7b128c6c05ac1f16357ccd35307979` | Verified via `verify_pinned_module` |
| `triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset.py` | Installed `7908e4ea` scan helper dependency | `9dd3118ad52069791b1ba7915660fc1cc378fa21f787ab70f6ed10affe0a02d8` | Supplies `single_block_prefix_sum_kernel_scan_scan`; verified via `verify_pinned_module` |

## Cases and Pre-Run Predicted Verdicts

References point to row **D3** and **DL-52** in
[TargetLedger.md](../../../../documents/TargetLedger.md) and the D3 findings in
[D3 REPORT.md](../../../../bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/REPORT.md).

| Test ID | Launcher / Topology | Shape & Key Parameters | Predicted Verdict | Ledger / D3 Findings & Notes |
| --- | --- | --- | --- | --- |
| `d3/original/normal` | `triton-dist-logical-nodes` (`logical_nodes=2`, `local_ranks=1`) | `ne=2`, `token_len=64`, `grid_size=2` (1 push CTA), `MAJOR_ALIGN=1`, positive splits `r0=[[2,1],[3,2]] / [[1,3],[2,2]]`, `r1=[[1,2],[2,3]] / [[3,1],[1,3]]`, 10 repeats × 2 rounds | pass or mismatch (`flaky`/payload/liveness) | [TargetLedger D3](../../../../documents/TargetLedger.md) & [D3 REPORT](../../../../bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/REPORT.md): missing Hop-1 completion edge before `per_node_data_signal` ADD (`D3:215–231`, `LIT-c05`, D1/D7); `ld_acquire` waits on NVSHMEM-written `exchange_meta_signal` (`D3:183–202`, `D3:236`) and `per_node_data_signal` (`D3:289–292`, `LIT-b07`, E-NV12); omitted same-node relay wait (`D3:288`, `Proofs/OriginalRace.lean`); plain `D3:139` `tl.store` signal zeroing (`Proofs/K11FlagReuseOwnRank.lean`); `LIT-c08`/`LIT-c10` third-rank pull reliance; 1-CTA source-read defect (`D3:203–231`, `D3:528–529`) avoided by `grid_size=2` |
| `d3/original/boundary` | `triton-dist-logical-nodes` (`logical_nodes=2`, `local_ranks=1`) | `ne=4`, `token_len=48`, `grid_size=3` (2 push CTAs, strided 3-CTA pull), `MAJOR_ALIGN=1`, pure cross-node `r0` with empty experts & leading/trailing zeros, asymmetric `r1` (`12` vs `6` recv), 10 repeats × 2 rounds | pass or mismatch (`flaky`/payload/liveness) | Same D3 findings as `d3/original/normal`; multi-CTA pushing (`num_push_pids=2`) updates `per_node_data_signal` without `quiet()`, with zero splits, empty expert rows, and asymmetric receive counts across 2 reused rounds |
| `d3/fixed/normal` | `triton-dist-logical-nodes` (`logical_nodes=2`, `local_ranks=1`) | `ne=2`, `token_len=64`, `grid_size=2`, `MAJOR_ALIGN=1`, 10 repeats × 2 rounds | **pass** (exact rows & metadata, zero flakiness) | [TargetLedger D3 & DL-52](../../../../documents/TargetLedger.md); `all_to_all_vdev_2d_offset_inter_node_fixed.py` C1–C16, H1–H2; `Proofs/Routing.lean` (`twoHop_allToAllV`), `Proofs/ForwardingModel.lean`, `Proofs/ForwardingNoIntraBar.lean`, `Proofs/RepairedLoweredSim.lean` (R1–R4); single-host logical-nodes control flow only |
| `d3/fixed/boundary` | `triton-dist-logical-nodes` (`logical_nodes=2`, `local_ranks=1`) | `ne=4`, `token_len=48`, `grid_size=3` (2 push CTAs), `MAJOR_ALIGN=1`, zero splits, empty experts, pure cross-node `r0`, asymmetric `r1`, 10 repeats × 2 rounds | **pass** (exact rows & metadata, zero flakiness) | Same D3 repaired sources and models as `d3/fixed/normal`, exercising `num_push_pids=2` (`per_node_data_signal >= 2`), strided 3-CTA pull, zero splits, empty expert rows, and C8 signal-pad reuse across 2 rounds |

## Offline Judging and Self-Test

```sh
env -u PYTHONPATH python3 -B -m unittest discover -s experiments/interp_gpu/batches/moe-a2a-inter-node-001 -p 'test_*.py' -v
PYTHONPATH=scripts python3 experiments/interp_gpu/batches/moe-a2a-inter-node-001/judge.py \
    <bundle-dir> --request-commit <40-hex>
```

See [GpuExchangeProtocol.md](../../../../documents/GpuExchangeProtocol.md) for
protocol-1 execution and DL-03 platform evidence requirements.
