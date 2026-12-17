# MoE cooperative-launch probe on sm_90 — repaired files (`moe-coop-launch-003`)

[Issue #1698](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1698) · [Issue #1922](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1922) · [Issue #1973](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1973) · [GPU issue #1955](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1955) · [Batch manifest](../batches/moe-coop-launch-003/batch.json) · [Harness](../batches/moe-coop-launch-003/harness.py) · [Judge](../batches/moe-coop-launch-003/judge.py) · [Unit tests](../batches/moe-coop-launch-003/test_moe_coop_launch_003.py) · [Original-source report (`moe-coop-launch-002`)](moe-coop-launch-002.md) · [MoE cooperative-launch evidence](../../../documents/dist/MoECooperativeLaunch.md)

**Judged: PASS. Accepted as a GPU result. Both tests pass under the batch judge** ([GPU issue #1955](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1955#issuecomment-7792347753), coordinator GPU judgement (delegated), 2026-12-17). The judge reports `OK` for `d2_v1/coop_launch` and `d6_copy_barrier/coop_launch`, lists no errors, and exits 0; the `--json` run also exits 0 with `ok: true` and an empty `errors` list. Every test's `meta.json` has status `ok` and carries the DL-03 platform record, and `gpurun check-platform` passes (exit 0). Every repeat on both ranks exited 0 (2 of 2). On every rank of every repeat, the recorded launch-mode vector shows a **cooperative launch** for both binding patterns, and the compiled kernel's cooperative flag is `1`.

**Which repaired files ran (correction to `_aligned` naming).** The harness loads, by path and after a SHA-256 check, [`all_to_all_vdev_2d_offset_fixed.py`](../../../bench/dist/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset_fixed.py) (`56ab86f4de8e5fe4c4617816705a572a67a6bd78ba3ea74ca95ac02702ebc6f1`) for D2 and [`allgather_group_gemm_fixed.py`](../../../bench/dist/moe/allgather_group_gemm/allgather_group_gemm_fixed.py) (`221cad86eed14aace295b8e360bee8a232aa524daa1f44875c973a54f120f935`) for D6. The GPU-run announcement calls the D2 file "D2 V1 `_aligned`". That name is wrong: the batch, its PR ([#1930](https://github.com/VeriInfra-Lab/VeriTile-2/pull/1930)), and [#1922](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1922) all use the `_fixed` file (the V1 grid-barrier and write-back repair, SHA-256 `56ab86f4…`). The aligned-scan repair [`all_to_all_vdev_2d_offset_aligned.py`](../../../bench/dist/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset_aligned.py) ([#1627](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1627), SHA-256 `0a9e69837bd27a18a77c9aaa345815cdb705e1cf888df793e9d3c655451314c2`) is a different file and does not run in this batch; its launch selection is recorded separately by `moe-a2a-001` ([#1961](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1961), `d2/aligned/*`).

**D6 scope caveat: launch selection from the repaired file only.** The D6 repair changes only the GEMM path. `_copy_and_reset_and_barrier_all_kernel` (`L49–85`) and `copy_and_reset_and_barrier_all_triton` (`L332–348`) are byte-identical (textually identical) in [`allgather_group_gemm.py`](../../../bench/dist/moe/allgather_group_gemm/allgather_group_gemm.py) and [`allgather_group_gemm_fixed.py`](../../../bench/dist/moe/allgather_group_gemm/allgather_group_gemm_fixed.py). The repaired lines (`gather_input`, the dispatcher at `L440–441`, and `kernel_ag_group_gemm` at `L581–586`) are not called by this test. Every D6 output of this bundle is also byte-identical to its counterpart in [`moe-coop-launch-002`](moe-coop-launch-002.md). Accordingly, the D6 test records launch selection from the repaired file only, not the behaviour of the repaired GEMM lines.

**Scope, limits, and DL-13 status.** This bundle is the repaired-file counterpart to [`moe-coop-launch-002`](moe-coop-launch-002.md) ([#1909](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1909)), which stays valid for the unmodified pinned Triton-distributed sources (`supersedes: null`). It does not measure residency or co-residency of blocks. It does not test whether the grid barrier orders memory (A9's rendezvous meaning). Two matching repeats do not show race freedom (including whether the added D2 V1 grid barrier closes the race it was added for). Nothing in this bundle is called a bug. This report does not change DL-13 or [MoECooperativeLaunch.md](../../../documents/dist/MoECooperativeLaunch.md). The owner chose to declare DL-13 as a boundary (list 43 item 13, on [#1698](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1698)), and the coordinator applies that wording separately.

## `moe-coop-launch-003` GPU result and protocol checks

- **Result bundle:** [`results/moe-coop-launch-003`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/eb2914f8e57b185ad21d2e39147ebf9d86e94bca/results/moe-coop-launch-003) on `gpu-results` commit `eb2914f8e57b185ad21d2e39147ebf9d86e94bca` (parent `2bcfe1502`, the `moe-coop-launch-002` publication): 19 files, 113,536 bytes, `DONE` present. All 10 tensor files are named by the SHA-256 of their contents (re-hashed on the development side), and each equals the single value recorded in `meta.json`. On publication, 20 IP addresses in 2 logs were replaced with `<ip>`; the judge does not read the logs.
- **Manifest:** SHA-256 `d247739f65a95cab8c8208cd4fc9f5d1dbfbe1cac7622f7ab6a966e4fface77b`; `batch_id` `moe-coop-launch-003`, `protocol` 1, `mode` `dist`, `supersedes` `null`, `request_commit` `ef57246111c0e4f774746bae43a150be4096f49a`, `env_mismatch` `[]`, `limits_exceeded` `[]`, both tests `ok`.
- **Request:** commit `ef57246111c0e4f774746bae43a150be4096f49a` (`ef5724611`, merge of [#1930](https://github.com/VeriInfra-Lab/VeriTile-2/pull/1930)), reachable from `main`. The issue body carries the three machine-read lines (`protocol: 1`, `commit`, `batch`) and has never been edited. The batch directory, `scripts/gpurun/`, and `scripts/interp/` are byte-identical between `ef5724611` and the `main` commit on which this report was written. The batch's 12 offline unit tests (`test_moe_coop_launch_003.py`) pass.
- **Run and timing:** 2026-12-17, `00:08:35` to `00:09:45` UTC; 2 of 2 required cases present, each with `meta.json`, both logs, and outputs for both ranks; `ranks` 2, 2 of 2 repeats each (matching `repeats: 2`). Each repeat took 14.6 s to 19.9 s against `timeout_s` 600, with no timeout or hang. The only stderr warning is a torch `UserWarning` about the device id (8 occurrences), plus NCCL and NVSHMEM informational lines.
- **Environment (`env.json`):** 2 visible GPUs, `NVIDIA H800 PCIe` (`sm_90`), `nodes` 1, CUDA `12.6`, driver `565.57.01`, torch `2.8.0+cu126`, Triton `3.7.1`, `triton_dist` `3.7.1+git7908e4ea` (pin `7908e4ea`), NVSHMEM library `3.6.5`, NVSHMEM bindings `0.3.0`.
- **Inputs and pinned source verification:** Both tests declare `inputs: []`; the harness builds its inputs from the rank number and the judge checks outputs against exact closed-form values. Before loading, each rank hashes the repaired D2 or D6 file and the installed `triton_dist/utils.py` (`d2b8db838d277ad29c0c6634300e856570899f91481a7f0974630a40e54d85ba`) and `triton_dist/kernels/nvidia/common_ops.py` (`a75b45bc36093bdb477259c160fd2845bf7b128c6c05ac1f16357ccd35307979`) against its pins and raises on mismatch; every repeat exited 0 (runtime pin match inferred from exit 0). On the development side, the repository copies at `ef5724611` (and current `main`) hash to the harness pins: D2 `_fixed` ([`all_to_all_vdev_2d_offset_fixed.py`](../../../bench/dist/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset_fixed.py)) `56ab86f4de8e5fe4c4617816705a572a67a6bd78ba3ea74ca95ac02702ebc6f1` and D6 `_fixed` ([`allgather_group_gemm_fixed.py`](../../../bench/dist/moe/allgather_group_gemm/allgather_group_gemm_fixed.py)) `221cad86eed14aace295b8e360bee8a232aa524daa1f44875c973a54f120f935`. The `utils.py` and `common_ops.py` pins are the same as in [`moe-coop-launch-002`](moe-coop-launch-002.md); no local copy of those 2 installed files was re-hashed on the development side.
- **DL-03 platform record (`meta.json.platform`):** Present in both tests with no `platform_error`. `devices` `[0, 1]`; `cudaDevP2PAttrNativeAtomicSupported` is `true` for `0->1` and `1->0`; `nvlink` is `8` for `0->1` and `1->0`; `nvshmem_transport` has one P2P record per rank per repeat. `gpurun check-platform` passes (exit 0, no output). Neither test cites A8, so the judge's A8 link check has nothing to enforce; both links report native peer atomics anyway.
- **Physical GPU pair:** GPUs 4 and 5 (`CUDA_VISIBLE_DEVICES=4,5`, the same physical pair as [#1894](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1894) and [#1909](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1909)). The bundle records only the CUDA-visible indices `[0, 1]`. The GPU side reported no compute processes on either GPU at launch.

## Per-test judge verdicts

Command: `PYTHONPATH=scripts python3 experiments/interp_gpu/batches/moe-coop-launch-003/judge.py <bundle>`, exit 0 (also exit 0 with `--json`, `ok: true`, `errors: []`). On the development side the judge ran under `python3 -I`, which ignores `PYTHONPATH`; the judge adds `scripts/` to its own path. The judge checks the status and A8 links of each test, the rank status of each repeat, the launch-mode vector on every rank and repeat, and the functional outputs against exact expected values.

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

| Test | Pattern, file, and kernel | Recorded `launch_mode` (all 4 rank-repeats) | Launch mode shown | Functional outputs (each rank, 2 of 2 repeats) | Judge verdict |
| --- | --- | --- | --- | --- | --- |
| `d2_v1/coop_launch` | Pattern A: `all_to_all_v_2d_kernel` via `all_to_all_v_offset_op` in [`all_to_all_vdev_2d_offset_fixed.py`](../../../bench/dist/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset_fixed.py), host `**launch_cooperative_grid_options()` at `L696`, grid 2 (`num_pid != 1`, executing `L273` and the repaired unconditional `barrier_on_this_grid` at `L292` before the `L293–295` write-back loop) | `[r, 2, 3, 7, 1, 1, 1, -1, 2, 1]` | **cooperative**: Triton 3.7 >= 3.3, the helper reports support, the options carry `launch_cooperative_grid=True`, the launch received `launch_cooperative_grid=True`, and the compiled kernel's cooperative flag is `True`. `use_cooperative` is absent (`-1`), which is what Pattern A expects. | `exchanged` bf16 `[8, 64]` equals the exact expected rows on both ranks. 1 distinct value per rank across the 2 repeats, byte-identical to `moe-coop-launch-002`. | **pass** |
| `d6_copy_barrier/coop_launch` | Pattern B: `_copy_and_reset_and_barrier_all_kernel` (`L49–85`, barriers at `L65` and `L85`) via `copy_and_reset_and_barrier_all_triton` (`L332–348`) in [`allgather_group_gemm_fixed.py`](../../../bench/dist/moe/allgather_group_gemm/allgather_group_gemm_fixed.py), host `use_cooperative=True` (`L345`) and `**launch_cooperative_grid_options()` (`L346`), grid 16 (kernel and launch are byte-identical to original `allgather_group_gemm.py`) | `[r, 2, 3, 7, 1, 1, 1, 1, 16, 1]` | **cooperative**: as for D2, and the launch also received `use_cooperative=True`, so the kernel's constexpr selects the cooperative barrier. | `copied` fp16 `[8, 64]` is exact on both ranks. `barrier` int64 is the one-hot of the own rank (`[1, 0]` and `[0, 1]`). 1 distinct value per rank across the 2 repeats, byte-identical to `moe-coop-launch-002`. | **pass** |

**Bit-identity, sentinels, and predictions.** Every output has exactly 1 distinct value across the 2 repeats on each rank. This judge has no separate sentinel or NaN/Inf check; its exact closed-form comparison rejects both because every expected value is a finite, written value. [#1930](https://github.com/VeriInfra-Lab/VeriTile-2/pull/1930) has no per-test prediction table, but its judge requires cooperative selection on every rank and repeat with the `moe-coop-launch-002` vectors (`use_cooperative == 1` for D6) and exact closed-form outputs; both tests meet that implied prediction, so no result is unexpected and no `#1709` classification is needed.

## What the vector does and does not show

| Claim | What the bundle shows |
| --- | --- |
| Cooperative launch is selected for the repaired D2 V1 (`_fixed`) and D6 (`_fixed`) files on this platform | Yes, for both patterns, on all 8 rank-repeats: Triton 3.7.1, support `1`, options `True`, observed kwarg `True`, compiled flag `True`. |
| The repaired D2 V1 lines run | Yes. The repaired `all_to_all_v_2d_kernel` runs at grid 2. Its added grid barrier (`L292`) is unconditional in the kernel body, and the separate write-back loop (`L293–295`) follows it. The outputs are exact. Whether the barrier closes the race it was added for is not shown by 2 matching repeats. |
| The repaired D6 GEMM lines run | **No.** Only the copy-and-barrier kernel runs, and both `_copy_and_reset_and_barrier_all_kernel` (`L49–85`) and `copy_and_reset_and_barrier_all_triton` (`L332–348`) are byte-identical to the original [`allgather_group_gemm.py`](../../../bench/dist/moe/allgather_group_gemm/allgather_group_gemm.py). This test records launch selection from the repaired file only, not the behaviour of the repaired GEMM lines. |
| The driver launched with the cooperative attribute | The compiled flag is what Triton's launcher reads to choose a cooperative launch. The bundle does not record the CUDA launch attribute itself. This is an inference from the launcher, not an observation. |
| The grid barrier completes | Every repeat exited 0 within the time limit with no hang, and the outputs written after the barrier are exact. |
| The grid barrier orders memory (A9's rendezvous meaning) | Not tested. |
| Race freedom | Not shown. Two matching repeats do not prove race freedom for either kernel. |
| All blocks are co-resident | Not measured. |
| The aligned-scan D2 repair (`all_to_all_vdev_2d_offset_aligned.py`) | Not run here. Its launch selection is recorded separately in `moe-a2a-001` ([#1961](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1961), `d2/aligned/*`). |
| DL-13 wording and `#1698` closure | This report does not change DL-13. The owner chose to declare DL-13 as a boundary (list 43 item 13, on [#1698](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1698)), and the coordinator applies that wording separately. |

## Validation and replay

Verify the batch manifest, pinned-file hashes, and harness/judge unit tests offline (no GPU required):

```sh
python3 -B -m unittest discover -s experiments/interp_gpu/batches/moe-coop-launch-003 -p 'test_*.py'
```

To replay the judgement of `moe-coop-launch-003` ([#1955](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1955)), extract `results/moe-coop-launch-003` from `gpu-results` commit `eb2914f8e57b185ad21d2e39147ebf9d86e94bca` at request commit `ef57246111c0e4f774746bae43a150be4096f49a` (or any revision with an unchanged batch, `scripts/gpurun/`, and `scripts/interp/`) and run:

```sh
PYTHONPATH=scripts python3 -m gpurun check-platform \
  experiments/interp_gpu/batches/moe-coop-launch-003 <path-to-results/moe-coop-launch-003>
PYTHONPATH=scripts python3 experiments/interp_gpu/batches/moe-coop-launch-003/judge.py \
  <path-to-results/moe-coop-launch-003>
```
