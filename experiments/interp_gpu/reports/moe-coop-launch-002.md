# MoE cooperative-launch probe on sm_90 (`moe-coop-launch-002`)

[Issue #1698](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1698) · [GPU issue #1909](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1909) · [Batch manifest](../batches/moe-coop-launch-002/batch.json) · [Harness](../batches/moe-coop-launch-002/harness.py) · [Judge](../batches/moe-coop-launch-002/judge.py) · [Unit tests](../batches/moe-coop-launch-002/test_moe_coop_launch_002.py) · [Repaired-files report (`moe-coop-launch-003`)](moe-coop-launch-003.md) · [MoE cooperative-launch evidence](../../../documents/dist/MoECooperativeLaunch.md)

**Judged: accepted as a GPU result. Both tests pass under the batch judge** ([GPU issue #1909](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1909#issuecomment-7786027667), coordinator GPU judgement (delegated), 2026-12-16). The judge reports `OK` for `d2_v1/coop_launch` and `d6_copy_barrier/coop_launch`, lists no errors, and exits 0; the `--json` run also exits 0 with `ok: true` and an empty `errors` list. Every test's `meta.json` has status `ok` and carries the DL-03 platform record, and `gpurun check-platform` passes (exit 0). Every repeat on both ranks exited 0 (2 of 2). On every rank of every repeat, the recorded launch-mode vector shows a **cooperative launch** for both binding patterns, and the compiled kernel's cooperative flag is `1`.

**Scope and limits.** This bundle covers 2 of the 6 MoE kernels that call `common_ops.barrier_on_this_grid`: the D2 V1 kernel (`all_to_all_v_2d_kernel`) and the D6 copy-and-barrier kernel (`_copy_and_reset_and_barrier_all_kernel`). It runs the unmodified pinned sources only, not the repaired files (the repaired D2 `_fixed` and D6 `_fixed` variants subsequently ran and were judged PASS in [#1955](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1955); see [moe-coop-launch-003.md](moe-coop-launch-003.md)). It does not measure residency or co-residency of blocks. It does not test whether the grid barrier orders memory (A9's rendezvous meaning). Two matching repeats do not show race freedom. Nothing in this bundle is called a bug.

**Superseded voided bundle (`moe-coop-launch-001`, #1861).** The earlier run `moe-coop-launch-001` ([#1861](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1861), `gpu-results` commit `8efd058a`) was voided and judged FAILED ([coordinator judgement](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1861#issuecomment-7779325402)) because the DL-03 platform record was missing from every `meta.json` (both tests had status `runtime_error` and `gpurun check-platform` exited 2). Batch `moe-coop-launch-002` supersedes `moe-coop-launch-001`: the missing-platform-record failure does not recur, and the same raw launch-mode vectors and exact functional outputs are recorded under status `ok` with a valid DL-03 platform record.

## `moe-coop-launch-002` GPU result and protocol checks

- **Result bundle:** [`results/moe-coop-launch-002`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/2bcfe1502527a2a52b7f2e975efe7d885a607ae9/results/moe-coop-launch-002) on `gpu-results` commit `2bcfe1502527a2a52b7f2e975efe7d885a607ae9` (parent `1fe83d66a`): 19 files, 113,584 bytes, `DONE` present. All 10 tensor file names equal the SHA-256 of their contents (re-hashed on the development side). On publication, 20 IP addresses in 2 logs were replaced with `<ip>`; the judge does not read the logs.
- **Manifest:** SHA-256 `0062b1ca273c7e5455a10ba8d19000ebaed3cb80c0989651e1fa0b2f4d8d1c00`; `batch_id` `moe-coop-launch-002`, `protocol` 1, `mode` `dist`, `request_commit` `419ebb0bd71ceacf7ac9c7c6110fb0b7390de932`, `env_mismatch` `[]`, `limits_exceeded` `[]`, both tests `ok`.
- **Request:** commit `419ebb0bd71ceacf7ac9c7c6110fb0b7390de932` (`419ebb0bd`). The issue body carries the three machine-read lines (`protocol: 1`, `commit`, `batch`). The batch directory, `scripts/gpurun/`, and `scripts/interp/` are unchanged between `419ebb0bd` and the `main` commit on which this report was written. The batch's 9 offline unit tests (`test_moe_coop_launch_002.py`) pass. Against `moe-coop-launch-001`, the batch changes 15 lines in 4 files: the batch id, `supersedes`, the self-test, and the docstring paths.
- **Run and timing:** 2026-12-16, `20:57:33` to `20:58:34` UTC; 2 of 2 required tests present, each with `meta.json`, both logs, and outputs for both ranks; `ranks` 2, 2 of 2 repeats each (matching `repeats: 2`). Each repeat took 14.7 s to 15.2 s against `timeout_s` 600, with no timeout or hang. Stderr contains a torch `UserWarning` about the device id, NCCL device-mapping warnings, and NVSHMEM informational lines (no IB device, GDRCopy not found); on stdout, the two ranks' D6 `launch_mode` lines run together without a newline, while the output tensors carry the exact values.
- **Environment (`env.json`):** 2 visible GPUs, `NVIDIA H800 PCIe` (`sm_90`), `nodes` 1, OS Ubuntu 20.04.6 LTS, kernel `5.15.0-70-generic`, CUDA `12.6`, driver `565.57.01`, Python `3.11.17`, torch `2.8.0+cu126`, Triton `3.7.1`, `triton_dist` `3.7.1+git7908e4ea` (pin `7908e4ea`), NVSHMEM library `3.6.5`, NVSHMEM bindings `0.3.0`.
- **Inputs and pinned source verification:** Both tests declare `inputs: []`; the harness constructs inputs from the rank number and the judge checks outputs against exact closed-form values. Before launching, each rank hashes the installed `triton_dist/utils.py` (`d2b8db838d277ad29c0c6634300e856570899f91481a7f0974630a40e54d85ba`), `common_ops.py` (`a75b45bc36093bdb477259c160fd2845bf7b128c6c05ac1f16357ccd35307979`), and the D2 (`9dd3118ad52069791b1ba7915660fc1cc378fa21f787ab70f6ed10affe0a02d8`) or D6 (`b8e743943486dd1b73f5eeec599d1242510ec29ea95e9ace13233cf9af963b3a`) module against its Triton-distributed `7908e4ea` pins and raises on mismatch; every repeat exited 0. On the development side, the vendored [D2 copy](../../../bench/dist/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset.py) hashes to `9dd3118a…`, the vendored [D6 copy](../../../bench/dist/moe/allgather_group_gemm/allgather_group_gemm.py) without its 3-line attribution header hashes to `b8e74394…`, and the `utils.py` and `common_ops.py` pins match [MoECooperativeLaunch.md](../../../documents/dist/MoECooperativeLaunch.md).
- **DL-03 platform record (`meta.json.platform`):** Present in both tests with no `platform_error`. `devices` `[0, 1]`; `cudaDevP2PAttrNativeAtomicSupported` is `true` for `0->1` and `1->0`; `nvlink` is `8` for `0->1` and `1->0`; `nvshmem_transport` has one P2P record per rank per repeat. `gpurun check-platform` passes (exit 0, no output). Neither test cites A8, so the judge's A8 link check has nothing to enforce; both links report native peer atomics anyway.
- **Physical GPU pair:** GPUs 4 and 5 (`CUDA_VISIBLE_DEVICES=4,5`, the same physical pair as [#1894](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1894)). The bundle records only the CUDA-visible indices `[0, 1]`. The GPU side reported no compute processes on either GPU at launch. The NVLink link count, which `#1861` could not show, is recorded in the bundle as `8` in each direction.

## Per-test judge verdicts

Command: `PYTHONPATH=scripts python3 experiments/interp_gpu/batches/moe-coop-launch-002/judge.py <bundle>`, exit 0 (also exit 0 with `--json`, `ok: true`, `errors: []`). The judge checks the status and A8 links of each test, the rank status of each repeat, the launch-mode vector on every rank and repeat, and the functional outputs against exact expected values.

**`launch_mode` vector field legend (10-element `int32` tensor):**

```text
[rank, ranks, triton_major, triton_minor,
 support_launch_cooperative_grid,
 options carry launch_cooperative_grid=True,
 observed kwarg launch_cooperative_grid,
 observed kwarg use_cooperative,
 observed grid[0],
 compiled metadata.launch_cooperative_grid]
```

For the observed kwargs (`[6]`, `[7]`) and the compiled cooperative flag (`[9]`), `-1` means absent/unavailable, `0` means `False`, and `1` means `True`.

| Test | Pattern and kernel | Recorded `launch_mode` (all 4 rank-repeats) | Launch mode shown | Functional outputs (each rank, 2 of 2 repeats) | Judge verdict |
| --- | --- | --- | --- | --- | --- |
| `d2_v1/coop_launch` | Pattern A: `all_to_all_v_2d_kernel` via `all_to_all_v_offset_op`, host `**launch_cooperative_grid_options()`, grid 2 (`num_pid != 1`, so the barrier at `L273` is on the path) | `[r, 2, 3, 7, 1, 1, 1, -1, 2, 1]` | **cooperative**: Triton 3.7 >= 3.3, the helper reports support, the options carry `launch_cooperative_grid=True`, the launch received `launch_cooperative_grid=True`, and the compiled kernel's cooperative flag is `True`. `use_cooperative` is absent (`-1`), which is what Pattern A expects. | `exchanged` bf16 `[8, 64]` equals the exact expected rows on both ranks. 1 distinct value per rank across the 2 repeats. | **pass** |
| `d6_copy_barrier/coop_launch` | Pattern B: `_copy_and_reset_and_barrier_all_kernel` via `copy_and_reset_and_barrier_all_triton`, host `use_cooperative=True` and `**launch_cooperative_grid_options()`, grid 16 (barriers at `L62` and `L82`) | `[r, 2, 3, 7, 1, 1, 1, 1, 16, 1]` | **cooperative**: as for D2, and the launch also received `use_cooperative=True`, so the kernel's constexpr selects the cooperative barrier. | `copied` fp16 `[8, 64]` is exact on both ranks. `barrier` int64 is the one-hot of the own rank (`[1, 0]` and `[0, 1]`). 1 distinct value per rank across the 2 repeats. | **pass** |

The raw vector and output values match those seen in the voided `moe-coop-launch-001` bundle ([#1861](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1861)), now recorded from tests with status `ok` and a valid DL-03 platform record.

## What the vector does and does not show

| Claim | What the bundle shows |
| --- | --- |
| Cooperative launch is selected on this platform | Yes, for both patterns, on all 8 rank-repeats: Triton 3.7.1, support `1`, options `True`, observed kwarg `True`, compiled flag `True`. |
| The kernel takes the cooperative barrier path (`cooperative_barrier_on_this_grid`, not `unsafe_barrier_on_this_grid`) | For D6, the `use_cooperative=True` constexpr is observed. For D2 the constexpr is the kernel's own `launch_cooperative_grid` parameter, which was observed as `True`. That the barrier then takes the cooperative branch is read from `common_ops.py:138–142`. It is not measured on the device. |
| The driver launched with the cooperative attribute | The compiled flag is what Triton's launcher reads to choose a cooperative launch. The bundle does not record the CUDA launch attribute itself. This is an inference from the launcher, not an observation. |
| The grid barrier completes | Every repeat exited 0 within the time limit with no hang, and the outputs written after the barrier are exact. |
| The grid barrier orders memory (A9's rendezvous meaning) | Not tested. Exact outputs over 2 repeats are consistent with it but do not show it. |
| All blocks are co-resident | Not measured. No occupancy or co-residency probe exists in the harness or the judge. |
| D2 V2, D3, D4, D5 | Not launched. Their cooperative selection uses the same helper, as [MoECooperativeLaunch.md](../../../documents/dist/MoECooperativeLaunch.md) records from the sources. That is a reading of the sources, not GPU evidence. |
| Repaired variants | Not run in this batch. The repaired D2 ([`all_to_all_vdev_2d_offset_fixed.py`](../../../bench/dist/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset_fixed.py)) and D6 ([`allgather_group_gemm_fixed.py`](../../../bench/dist/moe/allgather_group_gemm/allgather_group_gemm_fixed.py)) keep the same host launch lines, according to [MoECooperativeLaunch.md](../../../documents/dist/MoECooperativeLaunch.md). Owner list 40 item 16 ("run both original and repaired") is therefore not met for D2 and D6 by this batch alone; the repaired `_fixed` files subsequently ran and passed in `moe-coop-launch-003` ([#1955](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1955); see [moe-coop-launch-003.md](moe-coop-launch-003.md), noting launch-selection-only scope for D6). |

## Validation and replay

Verify the batch manifest, harness/judge unit tests offline (no GPU required):

```sh
python3 -B -m unittest discover -s experiments/interp_gpu/batches/moe-coop-launch-002 -p 'test_*.py'
```

To replay the judgement of `moe-coop-launch-002` ([#1909](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1909)), extract `results/moe-coop-launch-002` from `gpu-results` commit `2bcfe1502527a2a52b7f2e975efe7d885a607ae9` at request commit `419ebb0bd71ceacf7ac9c7c6110fb0b7390de932` (or any revision with an unchanged batch and `scripts/gpurun/`) and run:

```sh
PYTHONPATH=scripts python3 -m gpurun check-platform \
  experiments/interp_gpu/batches/moe-coop-launch-002 <path-to-results/moe-coop-launch-002>
PYTHONPATH=scripts python3 experiments/interp_gpu/batches/moe-coop-launch-002/judge.py \
  <path-to-results/moe-coop-launch-002>
```
