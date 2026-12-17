# MoE Reduce-Scatter (D4) and All-Reduce (D5) on sm_90 (`moe-reduce-001`)

[GPU Issue #1962](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1962) · [Batch Issue #1923](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1923) · [Batch PR #1932](https://github.com/VeriInfra-Lab/VeriTile-2/pull/1932) · [Batch manifest](../batches/moe-reduce-001/batch.json) · [Batch README](../batches/moe-reduce-001/README.md) · [Harness](../batches/moe-reduce-001/harness.py) · [Judge](../batches/moe-reduce-001/judge.py) · [Unit tests](../batches/moe-reduce-001/test_moe_reduce_001.py)

GPU results are empirical evidence only and never define semantics ([GpuExchangeProtocol.md](../../../documents/GpuExchangeProtocol.md)).

**Judged: PASS. Accepted as a GPU result; all 12 tests pass under the batch judge, with no mismatch classes** ([GPU issue #1962](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1962#issuecomment-7792349952), coordinator GPU judgement (delegated), 2026-12-17). The bundle [`results/moe-reduce-001`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/c4d74135258f45decaf3c456405902231b12cd70/results/moe-reduce-001) is on `gpu-results` commit `c4d74135258f45decaf3c456405902231b12cd70`, request commit `375e8d908b64b151f728b689393660bc0966cbe3` (`375e8d908`). The judge reports `pass` for the groups `D4/original`, `D4/fixed`, `D5/original`, and `D5/fixed` and for every test, finds no mismatch classes, and exits `0` (`--json` also exits `0` with `passed: true` and `repaired_passed: true`). Every test's `meta.json` carries the DL-03 platform record, and `gpurun check-platform` passes (exit `0`). Every repeat on both ranks of every test exited `0` (3 of 3, with 2 context-reused rounds per repeat). Each output has 1 distinct value across the 3 repeats and is bit-identical to the judge's sequential-FP32 host reference: `0 ULP` and `max_abs` `0` everywhere, with no sentinel footprint and no NaN or Inf. **No test reports a `tolerance_discrepancy`**, so nothing is referred to `#1677–#1691`. The 6 original tests pass on these runs; that does not refute the signed model counterexamples **F07** and **F08** (D4) or **F09** (D5), or the undocumented reliance **F10** (D5). Under `#1709`, "not provable" means the documentation does not guarantee the behaviour the kernel relies on, not that the kernel must misbehave on current hardware. Matching repeats do not show race freedom. Nothing in this bundle is called a bug.

## `moe-reduce-001` GPU result

- **Result bundle:** [`results/moe-reduce-001`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/c4d74135258f45decaf3c456405902231b12cd70/results/moe-reduce-001) on `gpu-results` commit `c4d74135258f45decaf3c456405902231b12cd70` (parent `a0f8f4ac0`, the `moe-a2a-001` publication): 87 files, 4,665,736 bytes, `DONE` present, manifest SHA-256 `d8ad5007fa8dd16dd8c26f3e41ada9d6fac3327749bc5c7186f122ab8ba22dae`. All 48 tensor file names equal the SHA-256 of their contents (re-hashed on the development side), and each equals the single value recorded in `meta.json`. Per the GPU-side publication comment, 180 IP addresses in 12 logs were replaced with `<ip>`; the judge does not read the logs.
- **Request:** commit `375e8d908b64b151f728b689393660bc0966cbe3` (`375e8d908`), reachable from fork `main` (which contains the batch from `#1932`). The issue body carries the three machine-read lines and has never been edited. `batches/moe-reduce-001/`, `scripts/gpurun/`, `scripts/interp/`, and all 5 vendored D4/D5 source files are byte-identical at `375e8d908` and on the `main` commit where this report was written. The judge, platform check, and batch self-test (`test_moe_reduce_001.py`, 12 unit tests) ran from a checkout of `375e8d908` and pass.
- **Run and timing:** 2026-12-17, `01:31:39` to `01:41:12` UTC; `protocol: 1`, `mode: "dist"`, `ranks: 2`, 3 fresh repeats per test with 2 context-reused rounds per repeat, on one NVLink pair of one physical node. 12 of 12 required cases are present, each with `meta.json`, both logs, and outputs for both ranks; all 12 tests are `ok`, with `env_mismatch: []` and `limits_exceeded: []`. Each repeat took `13.9 s` to `19.7 s` against `timeout_s: 600`, with no timeout or hang. The only stderr warning is the torch `UserWarning` about the device id (72 occurrences), plus NCCL and NVSHMEM informational lines.
- **Environment (`env.json`):** 2 visible GPUs, `NVIDIA H800 PCIe` (`sm_90`), `nodes` 1, CUDA `12.6`, driver `565.57.01`, torch `2.8.0+cu126`, Triton `3.7.1`, `triton_dist` `3.7.1+git7908e4ea` (pin `7908e4ea`), NVSHMEM library `3.6.5`, NVSHMEM bindings `0.3.0`.
- **Platform record (DL-03, `meta.json.platform`) and A8:** present in all 12 tests, no `platform_error`. `devices` `[0, 1]`, `cudaDevP2PAttrNativeAtomicSupported` is `true` for `0->1` and `1->0`, `nvlink` is `8` for `0->1` and `1->0`, and `nvshmem_transport` has one P2P record per rank per repeat (3 per test). `gpurun check-platform` passes (**exit 0**, no output). Both D4 and D5 cite A8; the judge enforces native peer atomics on both links (`a8_link_failures`), which both links satisfy in every test.
- **Physical GPU pair:** physical GPUs 4 and 5 (`CUDA_VISIBLE_DEVICES=4,5`, the same pair as `#1955` and `#1961`; no compute processes on either GPU at launch). The bundle records only CUDA-visible indices `[0, 1]`.
- **Pinned inputs:** `meta.json.inputs` reports `match: true` for every input of every test; the judge regenerates the inputs and checks them against the batch pins.
- **Judge:** `PYTHONPATH=scripts python3 experiments/interp_gpu/batches/moe-reduce-001/judge.py <bundle> --request-commit 375e8d908b64b151f728b689393660bc0966cbe3` exits **0** (also with `--json`, `passed: true`, `repaired_passed: true`). Before judging, the judge runs `require_platform` and the A8 link check. The comparator reports `bit_identical` true for every `reduced` output, and every `launch_mode` output also has 1 distinct value over the 3 repeats. The `tolerance_discrepancy` path was not taken anywhere; every output matches the sequential-FP32 host reference exactly (`max_ulp` `0`, `max_abs` `0`, `gate` `0`), although `#1932` did not predict the tolerance outcome. The inputs lie on the `2^-16` grid, which plausibly makes these sums exact in both orders (inferred); this is not a floating-point accuracy claim (`#1677–#1691`).

## Per-test verdicts

Before judging, [judge.py](../batches/moe-reduce-001/judge.py) runs `require_platform` and the A8 link check. Launch-mode vector fields match `#1909`: `[rank, ranks, triton_major, triton_minor, support, options True, kwarg launch_cooperative_grid, kwarg use_cooperative, grid[0], compiled cooperative flag]`; fields `[2:]` are shown and are identical on both ranks and all repeats. Numerical columns are the comparator's figures for `reduced` on each rank.

| Test | Coverage class | `launch_mode[2:]` | Launch mode shown | `reduced`: distinct values over 3 repeats | Footprint / NaN-Inf | `max_ulp` / `max_abs` / `gate` | `tolerance_discrepancy` | Judge verdict | Predicted (#1932) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `d4/original/a2a/normal` | single-node | `[3, 7, 1, 1, 1, 1, 16, 1]` | cooperative, `use_cooperative` 1, grid 16 | 1 per rank | 0 / 0 | 0 / 0 / 0 | no | **pass** | pass or fail (schedule-dependent, F08/F07) |
| `d4/original/a2a/boundary` | single-node | `[3, 7, 1, 1, 1, 1, 16, 1]` | cooperative, `use_cooperative` 1, grid 16 | 1 per rank | 0 / 0 | 0 / 0 / 0 | no | **pass** | pass or fail (F08/F07) |
| `d4/fixed/a2a/normal` | single-node | `[3, 7, 1, 1, 1, 1, 16, 1]` | cooperative, `use_cooperative` 1, grid 16 | 1 per rank | 0 / 0 | 0 / 0 / 0 | no | **pass** | pass on exact checks |
| `d4/fixed/a2a/boundary` | single-node | `[3, 7, 1, 1, 1, 1, 16, 1]` | cooperative, `use_cooperative` 1, grid 16 | 1 per rank | 0 / 0 | 0 / 0 / 0 | no | **pass** | pass on exact checks |
| `d4/original/ring/normal` | single-node | `[3, 7, 1, 1, 1, -1, 6, 1]` | cooperative, `use_cooperative` absent, grid 6 | 1 per rank | 0 / 0 | 0 / 0 / 0 | no | **pass** | pass or fail (F08, ring counter/fence gap) |
| `d4/original/ring/boundary` | single-node | `[3, 7, 1, 1, 1, -1, 6, 1]` | cooperative, `use_cooperative` absent, grid 6 | 1 per rank | 0 / 0 | 0 / 0 / 0 | no | **pass** | pass or fail (F08, ring counter/fence gap) |
| `d4/fixed/ring/normal` | single-node | `[3, 7, 1, 1, 1, -1, 6, 1]` | cooperative, `use_cooperative` absent, grid 6 | 1 per rank | 0 / 0 | 0 / 0 / 0 | no | **pass** | pass on exact checks |
| `d4/fixed/ring/boundary` | single-node | `[3, 7, 1, 1, 1, -1, 6, 1]` | cooperative, `use_cooperative` absent, grid 6 | 1 per rank | 0 / 0 | 0 / 0 / 0 | no | **pass** | pass on exact checks |
| `d5/original/allreduce/normal` | single-node | `[3, 7, 1, 1, 1, 1, 32, 1]` | cooperative, `use_cooperative` 1, grid 32 | 1 per rank | 0 / 0 | 0 / 0 / 0 | no | **pass** | pass or fail (schedule-dependent, F09) |
| `d5/original/allreduce/boundary` | single-node | `[3, 7, 1, 1, 1, 1, 32, 1]` | cooperative, `use_cooperative` 1, grid 32 | 1 per rank | 0 / 0 | 0 / 0 / 0 | no | **pass** | pass or fail (F09) |
| `d5/fixed/allreduce/normal` | single-node | `[3, 7, 1, 1, 1, 1, 32, 1]` | cooperative, `use_cooperative` 1, grid 32 | 1 per rank | 0 / 0 | 0 / 0 / 0 | no | **pass** | pass on exact checks |
| `d5/fixed/allreduce/boundary` | single-node | `[3, 7, 1, 1, 1, 1, 32, 1]` | cooperative, `use_cooperative` 1, grid 32 | 1 per rank | 0 / 0 | 0 / 0 / 0 | no | **pass** | pass on exact checks |

## Pinned sources

Before loading, [harness.py](../batches/moe-reduce-001/harness.py) hashes the 5 vendored repository files and 3 installed `triton_dist` `7908e4ea` modules against its 8 pins and raises on mismatch. Because every repeat exited 0, all 8 pins matched at run time (inferred from the exit codes). On the development side, all 5 repository copies at `375e8d908` (and on current `main`) hash to these exact digests; the 3 installed-module pins were verified on the GPU host at runtime and not re-hashed locally.

| Row | Role | Source | SHA-256 |
| --- | --- | --- | --- |
| D4 | Original (vendored) | [`moe_reduce_rs.py`](../../../bench/dist/moe/moe_reduce_rs/moe_reduce_rs.py) | `7b85b48a923a55ca2215c253833969dd139fa019831adc6ffa4705124eae7333` |
| D4 | Repaired (vendored) | [`moe_reduce_rs_fixed.py`](../../../bench/dist/moe/moe_reduce_rs/moe_reduce_rs_fixed.py) | `50b26519e1fc042b02df69b9f79e99977c92cc2071c9c13bb9b21a88733efa79` |
| D4 | Routing/topk helper (vendored) | [`moe_utils.py`](../../../bench/dist/moe/moe_reduce_rs/moe_utils.py) | `d493cce28c3df4d50935f932b3cd799a9d5a867ebf6457a1e2ade4645c4d7d4b` |
| D5 | Original (vendored) | [`moe_reduce_ar.py`](../../../bench/dist/moe/moe_reduce_ar/moe_reduce_ar.py) | `eb6db5e0dde75a6aa4fa90c838c392bc7ee6828382869144570d54558c5bb488` |
| D5 | Repaired (vendored) | [`moe_reduce_ar_fixed.py`](../../../bench/dist/moe/moe_reduce_ar/moe_reduce_ar_fixed.py) | `503ebdbe02cde28dd06a8b1cd4673717694dd7df09e3aea07839b499e2772a79` |
| Runtime | Installed `triton_dist/utils.py` (`7908e4ea`) | installed on GPU host | `d2b8db838d277ad29c0c6634300e856570899f91481a7f0974630a40e54d85ba` |
| Runtime | Installed `triton_dist/kernels/nvidia/common_ops.py` (`7908e4ea`) | installed on GPU host | `a75b45bc36093bdb477259c160fd2845bf7b128c6c05ac1f16357ccd35307979` |
| Runtime | Installed `triton_dist/kernels/nvidia/moe_utils.py` (`7908e4ea`) | installed on GPU host | `889221ccb732ea9e34992cc65aabe28251f3cec0c8eb46d8023291b9652d450d` |

## What this means

- **D4 original vs repaired (`moe_reduce_rs.py` vs `moe_reduce_rs_fixed.py`, `a2a` and `ring`):** All 4 repaired tests passed exact batch checks with the predicted cooperative launch vectors (`grid_x = 16`, `use_cooperative = 1` for `a2a`; `grid_x = 6`, `use_cooperative = -1` absent for `ring`). All 4 original tests took the predicted pass branch across 3 repeats × 2 context-reused rounds: findings **F08** (`model counterexample`, `stale_flag_allows_early_scatter`, call-2 context reuse), **F07** (`model counterexample`, `original_release_counter_not_drf`), and the D4 ring counter/fence gap (`D4:723`, `D4:725`) were not observed. They remain model counterexamples (not observed failures, and not refuted).
- **D5 original vs repaired (`moe_reduce_ar.py` vs `moe_reduce_ar_fixed.py`):** Both repaired tests passed exact batch checks with the predicted cooperative launch vector (`grid_x = 32`, `use_cooperative = 1`). Both original tests took the predicted pass branch across 3 repeats × 2 context-reused rounds: finding **F09** (`model counterexample`, `source_missing_grid_barrier_race`) and **F10** (`undocumented reliance`, release-only producer tile counters) were not observed, and remain model counterexample / undocumented reliance (not observed failures, and not refuted).
- **Owner list 40 items 14(b) and 16, DL-52, DL-13, `#1677–#1691`:**
  - **Items 14(b) and 16:** **met** for D4 (both `a2a` and `ring`) and D5. Each now has an accepted, judged GPU run of both its original and its repaired file on one physical host.
  - **DL-52:** `moe_reduce_rs_fixed.py` (D4) and `moe_reduce_ar_fixed.py` (D5) move from the unrun list to the judged-pass repaired-files list.
  - **DL-13:** Cooperative launch selection for D4 (`a2a` and `ring`) and D5 — original and repaired — is now recorded on the GPU on every rank and repeat, extending the launch-mode record of `moe-coop-launch-002` ([moe-coop-launch-002.md](moe-coop-launch-002.md), `#1909`, D2 V1 and D6) beyond source reading.
  - **`#1677–#1691`:** Nothing to refer (zero `tolerance_discrepancy` outcomes).

## What is not shown

| Claim | What the bundle shows |
| --- | --- |
| Original and repaired D4 (`a2a` and `ring`) and D5 produce the reference result on this platform | Yes, on these inputs, in 3 of 3 repeats with 2 context-reused rounds each, bit-identical to the sequential-FP32 host reference (`0 ULP`, `max_abs` `0`). |
| Cooperative launch is selected for D4 and D5 | Yes, for all 3 paths (`a2a`, `ring`, `allreduce`), original and repaired, on every rank and repeat. |
| The original kernels are race-free | **Not shown.** The pass branch was predicted as possible; F07, F08, F09, F10, and the D4 ring counter/fence gap are not refuted. |
| The repaired kernels are race-free | **Not shown by the runs.** Matching outputs across 3 repeats do not show race freedom; any race-freedom claim rests on the signed Lean theorems cited in `#1932`, [D4 REPORT.md](../../../bench/dist/moe/moe_reduce_rs/REPORT.md), and [D5 REPORT.md](../../../bench/dist/moe/moe_reduce_ar/REPORT.md). |
| Floating-point rounding or accuracy | **Not claimed.** No `tolerance_discrepancy` arose; FP accuracy stays with `#1677–#1691`. |
| Physical multi-node | **Not covered.** One physical node, one NVLink pair (`CUDA_VISIBLE_DEVICES=4,5`). |

## Validation and replay

```sh
# CPU-only validation of manifest, harness mocks, and judge (12 unit tests):
python3 -B -m unittest discover -s experiments/interp_gpu/batches/moe-reduce-001 -p 'test_*.py'

# Replay the judgement of moe-reduce-001 (#1962): check out request commit 375e8d908,
# extract results/moe-reduce-001 from gpu-results commit c4d741352, then (both exit 0):
PYTHONPATH=scripts python3 -m gpurun check-platform \
  experiments/interp_gpu/batches/moe-reduce-001 <path-to-results/moe-reduce-001>
PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/moe-reduce-001/judge.py \
  <path-to-results/moe-reduce-001> --request-commit 375e8d908b64b151f728b689393660bc0966cbe3
```
