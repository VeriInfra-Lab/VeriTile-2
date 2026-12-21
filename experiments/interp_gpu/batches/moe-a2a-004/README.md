# `moe-a2a-004` — D2 Repaired Dispatch (`_fixed.py`), Normal and Boundary Splits

Protocol-1 distributed GPU batch for Issue `#2498` (owner list 63 item 7; Refs
`#1955`, `#1976`, `#2014`, `#1922`, `#184`, `#1702`). Measurements are pending;
only a GPU result bundle at the merged request commit supplies empirical
evidence. No existing GPU batch (`moe-a2a-001`, `moe-a2a-002`, `moe-a2a-003`, or
`moe-coop-launch-003`), `bench/` file, or ledger file is modified by this batch
authoring change.

> **Important:** **Matching repeats do not show race freedom.** Observing
> bit-identical passing repeats on one NVLink pair exercises only the schedules
> realized on that hardware and does not rule out missing completion edges or
> cross-round buffer overwrite races.

## Why This Batch Exists (Prior Narrow Coverage in `#1955` and DL-52)

- In [TargetLedger.md](../../../../documents/TargetLedger.md), the **D2 row**
  tracks `all_to_all_v_2d_kernel` (`all_to_all_vdev_2d_offset_fixed.py`, V1 cw
  split-loop repair), while **DL-52** still lists
  `all_to_all_vdev_2d_offset_fixed.py` as having no accepted GPU run recorded on
  `main`.
- Prior GPU batch `moe-coop-launch-003` (`#1955`,
  [moe-coop-launch-003 report](../../reports/moe-coop-launch-003.md)) ran
  `all_to_all_vdev_2d_offset_fixed.py` with an exact check, but on **one uniform
  `[8, 64]` case (`ne=2`, `tokens_per_split=2`, `major_align=1`) for 2 repeats
  only**.
- `moe-a2a-004` widens D2 `_fixed.py` dispatch coverage to **normal and boundary
  splits at the `moe-a2a-002` D2 geometry** with **10 fresh repeats** per test
  (2 context-reused rounds per repeat) and a pure-Python bit-exact / 0-ULP
  row-level judge. `supersedes` is `null` because `moe-coop-launch-003` remains
  valid for its narrower launch-selection probe.
- **DL-52 update timing:** DL-52 in
  [TargetLedger.md](../../../../documents/TargetLedger.md) (and the `#1` limits
  row) is updated **only after this batch's judged GPU result** is recorded.

## Hardware, Environment, and Scheduling

- **Platform:** single physical host, one NVLink pair of 2× H800 GPUs
  (`sm_90`, `gpus=2`, `nodes=1`, `ranks=2`, `launcher="triton-dist"`,
  `env="triton-dist"` at pinned Triton-distributed
  `7908e4ea9010bb2238f9f05b28c904fd4b71c60a`), `supersedes: null`.
- **Exclusive pair:** **`no`** — no timing measurements and small tensors; per
  owner list 63 item 5 this batch may run on a partially occupied NVLink pair.
- **Repeats and context reuse:** **10 fresh repeats** per test, **2 consecutive
  rounds per repeat** reusing one `AllToAllContext` with no harness-inserted
  cross-rank barrier between rounds.
- **Exact integer payloads (no floating-point claim):** inputs are the exact
  pinned `int8` tensors from `moe-a2a-002` (`[1, 63]` for round 0 and
  `[-63, -1]` for round 1, disjoint from each other, from `0.0` padding, and
  from the `0x7fcd` sentinel) cast to `bfloat16` with zero rounding. D2 performs
  copy/exchange without floating-point arithmetic.
- **Launch mode and write-back recording:** every test records the 10-element
  `int32` cooperative `launch_mode` vector matching `moe-coop-launch-002` /
  `moe-coop-launch-003`, `d2_meta` (`[partial_sum_buf.numel(), ntok_r0, ntok_r1,
  num_launches]`), `offsets_r0`/`offsets_r1` (`ctx.local_offset_buf`), and
  `source_offset_r0`/`source_offset_r1` (`ctx.combine_splits_offsets[nsplits:]`,
  verifying the repaired L293–L295 write-back loop directly).

## Pinned Source Files

`harness.py` verifies every SHA-256 below before any attribute access or kernel
launch (loading installed `triton_dist` submodules via `importlib.import_module`
and verifying immediately via `verify_pinned_module`):

| File | Role | Pinned SHA-256 | Diff vs pinned original |
| --- | --- | --- | --- |
| [all_to_all_vdev_2d_offset_fixed.py](../../../../bench/dist/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset_fixed.py) | D2 V1 cw split-loop repair | `56ab86f4de8e5fe4c4617816705a572a67a6bd78ba3ea74ca95ac02702ebc6f1` | L292–295 (replaces original L292 in-loop store with post-get `barrier_on_this_grid(grid_barrier, launch_cooperative_grid)` + separate `source_offset` write-back loop) |
| `triton_dist/utils.py` | Installed `7908e4ea` runtime module | `d2b8db838d277ad29c0c6634300e856570899f91481a7f0974630a40e54d85ba` | — |
| `triton_dist/kernels/nvidia/common_ops.py` | Installed `7908e4ea` runtime module | `a75b45bc36093bdb477259c160fd2845bf7b128c6c05ac1f16357ccd35307979` | — |

## Cases, Scope Boundary, and Pre-Run Predictions

References point to [TargetLedger.md](../../../../documents/TargetLedger.md)
(D2 row and DL-52),
[D2 REPORT.md](../../../../bench/dist/moe/all_to_all_vdev_2d_offset/REPORT.md),
[moe-coop-launch-003 report](../../reports/moe-coop-launch-003.md), and
[moe-a2a-002 report](../../reports/moe-a2a-002.md).

- **`d2/fixed/normal`** matches `moe-a2a-002`'s `d2/*/normal` geometry verbatim
  (`ne=2`, `k=4`, `token_len=64`, `major_align=1`, `grid_size=2`,
  `overflow_factor=2`, `max_out_tokens=12`, seeds `2101`/`2102`, 2 rounds).
- **`d2/fixed/boundary`** matches `moe-a2a-002`'s `d2/*/boundary` split
  matrices, seeds `2111`/`2112`, `ne=3`, `k=4`, `token_len=64`, `grid_size=2`,
  `overflow_factor=2`, `max_out_tokens=16`, and 2 rounds (empty expert rows
  `[0, 0]` on rank 0 in round 0 and rank 1 in round 1, zero-length splits,
  trailing zero split `out_splits[-1] == 0` on rank 1 in round 0, and
  `nsplits=6 > grid_size=2` giving 3 iterations per CTA across the repaired L292
  `barrier_on_this_grid`), with **`major_align=1`** so both cases stay strictly
  within `_fixed.py`'s signed `MAJOR_ALIGN <= 1` flat-scan scope
  (`FinalMemory.headline`, `perThread_headline`, `v1_executed_scan_allToAllV`).
  The separate `MAJOR_ALIGN > 1` aligned-scan repair (`#1627`) lives in
  `all_to_all_vdev_2d_offset_aligned.py` and was already accepted in
  `moe-a2a-002` (`#2014`).

| Test ID | Shape & Key Parameters | Repeats | Pre-Run Predicted Verdict | Ledger / Lean Reference & Notes |
| --- | --- | --- | --- | --- |
| `d2/fixed/normal` | `ne=2`, `MAJOR_ALIGN=1`, `grid_size=2`, `token_len=64`, `max_out_tokens=12`, `splits_r0=[[[2,1],[3,2]],[[1,3],[2,2]]]`, `splits_r1=[[[1,2],[2,3]],[[3,1],[1,3]]]`, 2 rounds | 10 | **pass** (exact 0-ULP row match on all 10 repeats, zero flakiness) | TargetLedger D2 row & DL-52 (`all_to_all_vdev_2d_offset_fixed.py` L292–295; signed `FinalMemory.headline`, `perThread_headline`, `v1_executed_scan_allToAllV`; A8 K11, A9 cooperative `grid_size=2`; undocumented E-NV6/D7 missing `quiet` after `D2:291` and inter-round `send_data` retention remain unproved) |
| `d2/fixed/boundary` | `ne=3`, `MAJOR_ALIGN=1`, `grid_size=2`, `token_len=64`, `max_out_tokens=16`, `splits_r0=[[[0,1,2],[1,0,2]],[[0,2,1],[2,1,0]]]`, `splits_r1=[[[2,1,0],[0,2,1]],[[1,0,2],[0,1,2]]]`, 2 rounds | 10 | **pass** (exact 0-ULP row match on all 10 repeats, zero flakiness) | TargetLedger D2 row & DL-52 (`all_to_all_vdev_2d_offset_fixed.py` L292–295; signed flat-scan domain `MAJOR_ALIGN <= 1`; empty expert rows `[0, 0]`, zero splits, trailing zero split, 3 iterations/CTA across L292 grid barrier; matching repeats do not show race freedom) |

## Offline Judging and Self-Test

```sh
python3 -B -m unittest discover -s experiments/interp_gpu/batches/moe-a2a-004 -p 'test_*.py' -v
PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/moe-a2a-004/judge.py \
    <bundle-dir> --request-commit <40-hex>
```

See [GpuExchangeProtocol.md](../../../../documents/GpuExchangeProtocol.md) for
protocol-1 execution, DL-03 platform evidence, and A8 judging rules.
