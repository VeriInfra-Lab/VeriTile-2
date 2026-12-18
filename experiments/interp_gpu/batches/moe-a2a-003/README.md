# `moe-a2a-003` — D1 10-Repeat Original, Trailing-Barrier-Only, and Fixed Control Batch

Protocol-1 distributed GPU batch for Issue `#2076` (follow-up to `moe-a2a-002` /
`#2014`; owner list 44 item 10, Refs `#2014`). Measurements are pending; only a
GPU result bundle at the merged request commit supplies empirical evidence. No
existing GPU batch (`moe-a2a-001` or `moe-a2a-002`) is modified, and this batch
does not write or update any finding table.

## Setup

One physical host, one idle NVLink pair of two H800 GPUs (sm_90), with **two logical nodes** (launcher `triton-dist-logical-nodes`, `logical_nodes` 2, `local_ranks` 1, context built with `local_world_size = 1`). There is no physical inter-node run, and the batch claims no inter-node coverage. Environment `triton-dist` at `7908e4ea`, as pinned in `moe-a2a-002`.

> **Important:** **Matching repeats do not show race freedom.** Observing
> bit-identical passing repeats on one NVLink pair exercises only the schedules
> realized on that hardware and does not rule out missing completion edges or
> cross-round buffer overwrite races.

## Purpose and Scope

In `moe-a2a-002` (`#2014`), the pinned original D1 wrapper
(`all_to_all_single_2d.py` at `7908e4ea`) returned wrong round-0 output (`out_r0`)
on the `IS_INTRA_NODE=False` path in 6 of 6 repeats across
`d1/original/logical_nodes/{normal,boundary}` (one rank per repeat), where every
wrong row held the peer rank's round-1 `tokens_r1` slice, while
`all_to_all_single_2d_fixed.py` passed the same inputs.

`moe-a2a-003` preserves the exact D1 inputs, shapes, splits, seeds, pinned
sources, DL-03 platform checks, and judge rules from `moe-a2a-002`, and:

1. Reruns `d1/original/{one_node,logical_nodes}/{normal,boundary}` (4 tests) with
   **10 fresh repeats** (up from 3) of 2 context-reused rounds per repeat.
2. Adds the minimal fix variant
   `d1/trailing_only/{one_node,logical_nodes}/{normal,boundary}` (4 tests, 10
   repeats each): the pinned original D1 wrapper with **only the trailing
   `nvshmem_barrier_all_on_stream()` added before `return output_tensor`**,
   leaving the intra-node branch (`if ctx.world_size <= ctx.local_world_size:`)
   and mid-barrier conditional (`if not is_intra_node:`) unchanged.
3. Keeps `d1/fixed/logical_nodes/{normal,boundary}` (2 tests, 10 repeats each) as
   the full host-only repair control.

- **Exact integer payloads (no floating-point claim):** inputs are pinned `int8`
  tensors (`[1, 63]` for round 0 and `[-63, -1]` for round 1, disjoint from each
  other, from `0.0` padding, and from the `0x7fcd` sentinel) cast to `bfloat16`
  with zero rounding.
- **Launch mode and path recording:** every test records the 10-element `int32`
  `launch_mode` vector matching `moe-coop-launch-002`, `copy_launch_mode` for
  `cp_from_recv_buf`, and `d1_path = [is_intra_r0, is_intra_r1, barriers_r0, barriers_r1]`.

## Pinned Source Files and Minimal `trailing_only` Diff

`harness.py` verifies every SHA-256 below before kernel launch:

| File | Role | Pinned SHA-256 | Diff vs pinned original |
| --- | --- | --- | --- |
| [all_to_all_single_2d.py](../../../../bench/dist/moe/all_to_all_single_2d/all_to_all_single_2d.py) | D1 original (also verified against installed `triton_dist`) | `a8fd95c2e19825c694aec4eed9a621b216f340f3e7d2d1418331e7d9c345b7c6` | — |
| [all_to_all_single_2d_trailing_only.py](../../../../bench/dist/moe/all_to_all_single_2d/all_to_all_single_2d_trailing_only.py) | D1 minimal trailing-barrier-only variant | `9ec8dc0a2152987e0ac23df8b66439e898ec40469bfb70171fce8af30e604dae` | L1–3 (3-line provenance header), L208 (added `nvshmem_barrier_all_on_stream()` immediately before `return output_tensor`); intra-node branch and mid barrier unchanged |
| [all_to_all_single_2d_trailing_only.patch](all_to_all_single_2d_trailing_only.patch) | Unified diff from pinned original to `trailing_only` | `1e23b4389b23a555776319f2d725e045c173857730a48f1933721e008e576723` | Verified by `git apply --no-index` in `test_moe_a2a_003.py` |
| [all_to_all_single_2d_fixed.py](../../../../bench/dist/moe/all_to_all_single_2d/all_to_all_single_2d_fixed.py) | D1 full host-only repair control | `6086aa3f8bc769e0df0fbced7c5c623a872ec28ae4215cfcc0ae97d3ed06e7b4` | L1–3 (header), L183–184 (unconditional `is_intra_node = False` and mid barrier), L204 (trailing barrier) |
| `triton_dist/utils.py` | Installed `7908e4ea` runtime module | `d2b8db838d277ad29c0c6634300e856570899f91481a7f0974630a40e54d85ba` | — |
| `triton_dist/kernels/nvidia/common_ops.py` | Installed `7908e4ea` runtime module | `a75b45bc36093bdb477259c160fd2845bf7b128c6c05ac1f16357ccd35307979` | — |

## Variant Paths and Logical-Node Scope

- Under `triton-dist` (`LOCAL_WORLD_SIZE=2`):
  - `original` executes `IS_INTRA_NODE=True` (K11 under A8, no host barrier;
    `d1_path = [1, 1, 0, 0]`).
  - `trailing_only` keeps `IS_INTRA_NODE=True` (K11 under A8) and adds only the
    trailing `nvshmem_barrier_all_on_stream()` (`d1_path = [1, 1, 1, 1]`).
- Under `triton-dist-logical-nodes` (`logical_nodes=2`, `LOCAL_WORLD_SIZE=1`):
  - `original` executes `IS_INTRA_NODE=False` with mid barrier only
    (`d1_path = [0, 0, 1, 1]`).
  - `trailing_only` and `fixed` both execute `IS_INTRA_NODE=False` with mid and
    trailing barriers (`d1_path = [0, 0, 2, 2]`).
- Logical nodes on a single physical host provide control-flow coverage only and
  never count as physical multi-node runs
  ([GpuInterNodeRuns.md](../../../../documents/GpuInterNodeRuns.md)). Under the
  2026-12-04 owner decision (list `bh` option (ii);
  [PrimitiveSources.md](../../../../documents/dist/PrimitiveSources.md),
  `host_barrier_on_stream`), the signed model makes no source-level claim for
  `NVSHMEMI_JOB_GPU_LDST` or `NVSHMEMI_JOB_GPU_LDST_ATOMICS` direct load/store
  runs.

## Cases and Predicted Verdicts

References point to [TargetLedger.md](../../../../documents/TargetLedger.md)
(D1 row), [D1 REPORT.md](../../../../bench/dist/moe/all_to_all_single_2d/REPORT.md),
and [moe-a2a-002 report](../../reports/moe-a2a-002.md).

| Test ID | Launcher / Topology | Expected `d1_path` | Repeats | Predicted Verdict | Notes |
| --- | --- | --- | --- | --- | --- |
| `d1/original/one_node/normal` | `triton-dist` (`IS_INTRA_NODE=True`, A8) | `[1, 1, 0, 0]` | 10 | pass or mismatch (`flaky`/payload) | `hidden_dim=64`, `num_sm=2`; K11 under A8; `#664` risk R4; passed 3/3 in `moe-a2a-002` |
| `d1/original/one_node/boundary` | `triton-dist` (`IS_INTRA_NODE=True`, A8) | `[1, 1, 0, 0]` | 10 | pass or mismatch (`flaky`/payload) | `hidden_dim=48` (masked), `num_sm=1 < W`, zero split; K11 under A8; passed 3/3 in `moe-a2a-002` |
| `d1/original/logical_nodes/normal` | `triton-dist-logical-nodes` (`logical_nodes=2`, `IS_INTRA_NODE=False`) | `[0, 0, 1, 1]` | 10 | mismatch (`round1_payload_signature`) | D1 REPORT finding 2 (`D1:174–205`), `Proofs/Negatives.lean` (`NoTrail.missing_trailing_barrier_not_drf`); wrong `out_r0` rows match peer `tokens_r1` slice |
| `d1/original/logical_nodes/boundary` | `triton-dist-logical-nodes` (`logical_nodes=2`, `IS_INTRA_NODE=False`) | `[0, 0, 1, 1]` | 10 | mismatch (`round1_payload_signature`) | Narrow grid `num_sm=1`, `hidden_dim=48`, zero split; wrong `out_r0` rows match peer `tokens_r1` slice |
| `d1/trailing_only/one_node/normal` | `triton-dist` (`IS_INTRA_NODE=True`, A8) | `[1, 1, 1, 1]` | 10 | pass | Minimal trailing-barrier-only variant; keeps K11 under A8; matching repeats do not show race freedom |
| `d1/trailing_only/one_node/boundary` | `triton-dist` (`IS_INTRA_NODE=True`, A8) | `[1, 1, 1, 1]` | 10 | pass | Minimal trailing-barrier-only variant on narrow grid + zero split + column mask; keeps K11 under A8 |
| `d1/trailing_only/logical_nodes/normal` | `triton-dist-logical-nodes` (`logical_nodes=2`, `IS_INTRA_NODE=False`) | `[0, 0, 2, 2]` | 10 | pass | Isolates the trailing barrier alone against `d1/original/logical_nodes/normal` |
| `d1/trailing_only/logical_nodes/boundary` | `triton-dist-logical-nodes` (`logical_nodes=2`, `IS_INTRA_NODE=False`) | `[0, 0, 2, 2]` | 10 | pass | Isolates the trailing barrier alone against `d1/original/logical_nodes/boundary` |
| `d1/fixed/logical_nodes/normal` | `triton-dist-logical-nodes` (`logical_nodes=2`, `IS_INTRA_NODE=False`) | `[0, 0, 2, 2]` | 10 | pass | Control (`all_to_all_single_2d_fixed.py`); signed `Contract.single_call_correct` |
| `d1/fixed/logical_nodes/boundary` | `triton-dist-logical-nodes` (`logical_nodes=2`, `IS_INTRA_NODE=False`) | `[0, 0, 2, 2]` | 10 | pass | Control (`all_to_all_single_2d_fixed.py`, unsigned `#1472` narrow-grid evidence) |

## Offline Judging and Self-Test

```sh
env -u PYTHONPATH python3 -B -m unittest discover -s experiments/interp_gpu/batches/moe-a2a-003 -p 'test_*.py' -v
PYTHONPATH=scripts python3 experiments/interp_gpu/batches/moe-a2a-003/judge.py \
    <bundle-dir> --request-commit <40-hex>
```

See [GpuExchangeProtocol.md](../../../../documents/GpuExchangeProtocol.md) for
protocol-1 execution, DL-03 platform evidence, and A8 judging rules.
