# MoE All-to-All D1 and D2 on sm_90 (`moe-a2a-002`)

[GPU Issue #2014](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2014) · [Batch Issue #1976](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1976) · [Batch PR #1990](https://github.com/VeriInfra-Lab/VeriTile-2/pull/1990) · [Supersedes `moe-a2a-001`](moe-a2a-001.md) ([GPU Issue #1961](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1961)) · [Followed by `moe-a2a-003`](moe-a2a-003.md) ([GPU Issue #2213](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2213)) · [Batch manifest](../batches/moe-a2a-002/batch.json) · [Batch README](../batches/moe-a2a-002/README.md) · [Harness](../batches/moe-a2a-002/harness.py) · [Judge](../batches/moe-a2a-002/judge.py) · [Unit tests](../batches/moe-a2a-002/test_moe_a2a_002.py)

GPU results are empirical evidence only and never define semantics ([GpuExchangeProtocol.md](../../../documents/GpuExchangeProtocol.md)).

**Judged: PASS against the predictions. Accepted as a GPU result. All 12 test verdicts fall inside the predicted verdicts** ([GPU issue #2014](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2014#issuecomment-7797760047), coordinator GPU judgement (delegated), 2026-12-17). The bundle [`results/moe-a2a-002`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/1d581612b31671204fbe9406d7c86b36271b7a45/results/moe-a2a-002) is on `gpu-results` commit `1d581612b31671204fbe9406d7c86b36271b7a45`, request commit `9841961a8bcc535a46089753900f2829e4227537` (`9841961a8`). The batch judge accepts the bundle and gives a verdict for every test: 10 `pass` and 2 `mismatch`. The 2 mismatches are `d1/original/logical_nodes/normal` (`flaky`, `value_mismatch`) and `d1/original/logical_nodes/boundary` (`value_mismatch`); both take the predicted "mismatch (`flaky`/payload)" branch. The judge exits `1` (and also exits `1` with `--json`) because row D1 contains a mismatch. `gpurun check-platform` passes (`exit 0`). Every test's `meta.json` carries the DL-03 platform record, and every repeat on both ranks of every test exited `0` (3 of 3). **The 4 repaired D1 tests and the 2 repaired D2 tests pass with exact bytes** (1 distinct value across the 3 repeats for every output). **Original D1 on the `IS_INTRA_NODE=False` path returns wrong round-0 output** in all 6 repeats of the 2 logical-node tests (on one rank per repeat), where the corrupted rows contain round-1 data from the peer rank — observed under the two-logical-node configuration on one host (`local_world_size = 1`), consistent with D1 finding 2 (the missing trailing barrier); no physical inter-node run was made. Under `#1709`, this is an **observed failure** of the pinned original wrapper in that single-host two-logical-node configuration; this report records draft text only and does not classify it for the finding table or add it to the upstream package, as placement remains the owner's decision under the paper-scope rule. `d2/original/boundary` reports `pass` with **no sanitizer** (`compute-sanitizer` did not run); a hardware pass without a sanitizer does not discharge race freedom or out-of-bounds / finding claims. Matching repeats do not show race freedom for any passing test.

## `moe-a2a-002` GPU result

- **Result bundle:** [`results/moe-a2a-002`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/1d581612b31671204fbe9406d7c86b36271b7a45/results/moe-a2a-002) on `gpu-results` commit `1d581612b31671204fbe9406d7c86b36271b7a45` (parent `782590b36`, the `d1-receiver-wrap-001` publication): 193 files, 1,084,661 bytes, `DONE` present, manifest SHA-256 `bab7eb7c56a3671dfafd71cb4ea0ca81091c655179ec9ba2c1f2986296ea7019`. All 154 tensor files are named by the SHA-256 of their contents (re-hashed on the development side, 0 mismatches). Per the GPU-side publication comment, 180 IP address occurrences in 12 logs were replaced with `<ip>` for publication only; all other files are unchanged, and the judge does not read the logs.
- **Request:** commit `9841961a8bcc535a46089753900f2829e4227537` (`9841961a8`, fork `main` containing PR `#1990`). The issue body carries the three machine-read lines and has never been edited. The judge, the platform check, and the batch self-test (`test_moe_a2a_002.py`, 21 unit tests, all pass) ran from a source export of `9841961a8`.
- **Run and timing:** 2026-12-17, `06:21:03` to `06:30:18` UTC; `protocol: 1`, `mode: "dist"`, `ranks: 2`, 3 of 3 repeats per test with 2 context-reused rounds per repeat, `env_mismatch: []`, `limits_exceeded: []`, all 12 of 12 required cases `ok` (each with `meta.json`, both logs, and outputs for both ranks). Each repeat took `14.0 s` to `24.3 s` against `timeout_s: 900`, with no timeout or hang. Stderr has only the torch device-id warnings (`UserWarning` and the `ProcessGroupNCCL` device notice), plus NCCL and NVSHMEM informational lines.
- **Environment (`env.json`):** 2 visible GPUs, `NVIDIA H800 PCIe` (`sm_90`), `nodes` 1, CUDA `12.6`, driver `565.57.01`, torch `2.8.0+cu126`, Triton `3.7.1`, `triton_dist` `3.7.1+git7908e4ea` (pin `7908e4ea`), NVSHMEM library `3.6.5`, NVSHMEM bindings `0.3.0`.
- **Platform record (DL-03, `meta.json.platform`) and A8:** **present in all 12 tests**, no `platform_error`. `devices` `[0, 1]`, `cudaDevP2PAttrNativeAtomicSupported` is `true` for `0->1` and `1->0` (A8 satisfied on both links in every test), `nvlink` is `8` for `0->1` and `1->0`, and `nvshmem_transport` has 3 repeats × 2 ranks of records in every test, all `P2P`. `gpurun check-platform` passes (**exit 0**, no output).
- **Physical GPU pair:** physical GPUs 2 and 3 (`CUDA_VISIBLE_DEVICES=2,3`, `GPURUN_NODES=1`, `NCCL_SOCKET_IFNAME=enp34s0f0`; differs from the 4/5 pair of `#1955`, `#1961`, and `#1962`; no compute processes on either GPU at launch). The bundle records only CUDA-visible indices `[0, 1]`.
- **Pinned inputs and topology labels:** `meta.json.inputs` reports `match: true` for every input of every test; the judge regenerates the inputs and checks them against the batch pins. The 4 `*/logical_nodes/*` tests ran under launcher `triton-dist-logical-nodes` (`logical_nodes: 2`, `local_ranks: 1`); the other 8 ran under `triton-dist`.
- **Judge:** `PYTHONPATH=scripts python3 experiments/interp_gpu/batches/moe-a2a-002/judge.py <bundle> --request-commit 9841961a8bcc535a46089753900f2829e4227537` exits `1` (row D1 `mismatch`), and also exits `1` with `--json`. On the development side it ran under `python3 -I` (the judge adds `scripts/` to its own path). The judge compares every output by exact bytes.

## Per-test verdicts (per repeat and rank)

`launch_mode[2:]` uses the field order of `#1909` (`[triton_major, triton_minor, support, options True, kwarg launch_cooperative_grid, kwarg use_cooperative, grid[0], compiled cooperative flag]`) and is identical on both ranks and all repeats. `d1_path` is `[IS_INTRA_NODE rank 0, rank 1, host barriers round 0, round 1]`. `d2_meta` is `[partial_sum_buf.numel(), tokens r0, tokens r1, launches]`. In the repeat columns, `ok` means every output of that rank in that repeat equals the reference.

| Test | `launch_mode[2:]` | path / meta | rep 0 r0 / r1 | rep 1 r0 / r1 | rep 2 r0 / r1 | Judge verdict | Predicted (`#1976`) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `d1/original/one_node/normal` | `[3, 7, 1, 1, -1, -1, 2, 0]` (not cooperative, as expected for D1) | `d1_path [1, 1, 0, 0]` | ok / ok | ok / ok | ok / ok | **pass** | pass or mismatch (`flaky`/payload) |
| `d1/original/one_node/boundary` | `[3, 7, 1, 1, -1, -1, 1, 0]` | `[1, 1, 0, 0]` | ok / ok | ok / ok | ok / ok | **pass** | pass or mismatch |
| `d1/original/logical_nodes/normal` | `[3, 7, 1, 1, -1, -1, 2, 0]` | `[0, 0, 1, 1]` | ok / **`out_r0` wrong** | ok / **`out_r0` wrong** | **`out_r0` wrong** / ok | **mismatch** (`flaky`, `value_mismatch`) | pass or mismatch |
| `d1/original/logical_nodes/boundary` | `[3, 7, 1, 1, -1, -1, 1, 0]` | `[0, 0, 1, 1]` | **`out_r0` wrong** / ok | **`out_r0` wrong** / ok | **`out_r0` wrong** / ok | **mismatch** (`value_mismatch`) | pass or mismatch |
| `d1/fixed/one_node/normal` | `[3, 7, 1, 1, -1, -1, 2, 0]` | `[0, 0, 2, 2]` | ok / ok | ok / ok | ok / ok | **pass** | pass |
| `d1/fixed/one_node/boundary` | `[3, 7, 1, 1, -1, -1, 1, 0]` | `[0, 0, 2, 2]` | ok / ok | ok / ok | ok / ok | **pass** | pass |
| `d1/fixed/logical_nodes/normal` | `[3, 7, 1, 1, -1, -1, 2, 0]` | `[0, 0, 2, 2]` | ok / ok | ok / ok | ok / ok | **pass** | pass |
| `d1/fixed/logical_nodes/boundary` | `[3, 7, 1, 1, -1, -1, 1, 0]` | `[0, 0, 2, 2]` | ok / ok | ok / ok | ok / ok | **pass** | pass |
| `d2/original/normal` | `[3, 7, 1, 1, 1, -1, 2, 1]` (cooperative, grid 2) | `d2_meta [2, 7\|9, 7\|9, 2]` | ok / ok | ok / ok | ok / ok | **pass** | pass |
| `d2/original/boundary` | `[3, 7, 1, 1, 1, -1, 2, 1]` | `[2, 11\|10, 10\|11, 2]` | ok / ok | ok / ok | ok / ok | **pass** | `runtime_error` or slab-absorbed pass |
| `d2/aligned/normal` | `[3, 7, 1, 1, 1, -1, 2, 1]` | `[2, 7\|9, 7\|9, 2]` | ok / ok | ok / ok | ok / ok | **pass** | pass |
| `d2/aligned/boundary` | `[3, 7, 1, 1, 1, -1, 2, 1]` | `[3, 11\|10, 10\|11, 2]` | ok / ok | ok / ok | ok / ok | **pass** | pass |

In every other output (`out_r1`, `topology`, `d1_path`, `launch_mode`, `copy_launch_mode`, and D2 `offsets_r*` / `d2_meta`), every test has exactly 1 distinct value per rank across the 3 repeats, equal to the reference. No output holds the unfilled sentinel.

## D1 original, logical nodes: row provenance of the wrong `out_r0` values

The inputs are built so that the two rounds can be told apart: round 0 uses integers in `[1, 63]` and round 1 uses integers in `[-63, -1]`. A development-side comparison of each wrong `out_r0` against the regenerated inputs gives the following:

| Test, rank (repeats) | Wrong rows of `out_r0` | What they hold |
| --- | --- | --- |
| `normal`, rank 0 (1 of 3) | rows 3–4 of 8, the first 2 of the 5 rows rank 1 sends in round 0 | rank 1's round-1 `tokens_r1` rows 0–1, which is the 2-row round-1 block rank 1 sends rank 0 (`splits_r1[1][0] = 2`) |
| `normal`, rank 1 (2 of 3) | rows 0–1 of 8, the first 2 of the 5 rows rank 0 sends in round 0 | rank 0's round-1 `tokens_r1` rows 6–7, which is the 2-row round-1 block rank 0 sends rank 1 (`splits_r1[0][1] = 2`) |
| `boundary`, rank 0 (3 of 3) | rows 0–1 of 8 (3 filled), the first 2 of the 3 rows rank 1 sends in round 0 | rank 1's round-1 `tokens_r1` rows 0–1, which is the 2-row round-1 block rank 1 sends rank 0 (`splits_r1[1][0] = 2`) |

Every wrong value is a round-1 value; no wrong value is zero, a sentinel, or a round-0 value. The harness writes round 0 and round 1 into separate output buffers (`out_r0_buf`, `out_r1_buf`), so the harness does not overwrite round-0 output itself. In each case, the peer's whole round-1 put has landed at the start of the receiving rank's slot for that peer before the rank finished its round-0 copy. With `IS_INTRA_NODE=False`, the original wrapper issues the mid barrier (`D1:185`, 1 host barrier per round in `d1_path`) but no trailing barrier (`D1:174–205`), so a faster rank can start its next call and write into the peer's `recv_buf` while the peer's `cp_from_recv_buf` is still reading. This is the order described by D1 [REPORT.md](../../../bench/dist/moe/all_to_all_single_2d/REPORT.md) finding 2 and `Proofs/Negatives.lean` (`NoTrail.missing_trailing_barrier_not_drf`). That this interleaving caused the observed rows is an inference from the data; the run does not observe the interleaving itself. The repaired wrapper adds the trailing barrier and passes the same inputs on the same path (`d1_path = [0, 0, 2, 2]`).

## Pinned sources

Before launch, [harness.py](../batches/moe-a2a-002/harness.py) hashes the 4 vendored repository files and the installed `triton_dist` `7908e4ea` modules against its pins and raises on mismatch. It loads the installed submodules through `importlib.import_module` and checks `ModuleType` and `__file__` (the `#1961` fix). Every repeat exited `0` with no traceback in any log, so all pins matched at run time (inferred from the exit codes). On the development side, all 4 repository copies at `9841961a8` hash to these exact digests; the 2 installed-module pins matched at run time (inferred from the exit codes) and were not re-hashed locally.

| Row | Role | Source | SHA-256 |
| --- | --- | --- | --- |
| D1 | Original (vendored) | [`all_to_all_single_2d.py`](../../../bench/dist/moe/all_to_all_single_2d/all_to_all_single_2d.py) | `a8fd95c2e19825c694aec4eed9a621b216f340f3e7d2d1418331e7d9c345b7c6` |
| D1 | Repaired (host-only repair) | [`all_to_all_single_2d_fixed.py`](../../../bench/dist/moe/all_to_all_single_2d/all_to_all_single_2d_fixed.py) | `6086aa3f8bc769e0df0fbced7c5c623a872ec28ae4215cfcc0ae97d3ed06e7b4` |
| D2 | Original (vendored) | [`all_to_all_vdev_2d_offset.py`](../../../bench/dist/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset.py) | `9dd3118ad52069791b1ba7915660fc1cc378fa21f787ab70f6ed10affe0a02d8` |
| D2 | Repaired aligned-scan (`#1627`) | [`all_to_all_vdev_2d_offset_aligned.py`](../../../bench/dist/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset_aligned.py) | `0a9e69837bd27a18a77c9aaa345815cdb705e1cf888df793e9d3c655451314c2` |
| Runtime | Installed `triton_dist/utils.py` (`7908e4ea`) | installed on GPU host | `d2b8db838d277ad29c0c6634300e856570899f91481a7f0974630a40e54d85ba` |
| Runtime | Installed `triton_dist/kernels/nvidia/common_ops.py` (`7908e4ea`) | installed on GPU host | `a75b45bc36093bdb477259c160fd2845bf7b128c6c05ac1f16357ccd35307979` |

## What this means

- **Owner list 40 item 16 for D1 and D2:** **met on one host.** D1 original and `_fixed`, and D2 original and `_aligned`, each now have a run accepted by the judge. This supersedes the refused `moe-a2a-001` (`#1961`, [moe-a2a-001.md](moe-a2a-001.md)).
- **D1 original (`one_node` vs `logical_nodes`) and draft ledger text for finding 2:**
  - On `d1/original/one_node/*`, both tests took the predicted pass branch with `d1_path = [1, 1, 0, 0]` (the K11 intra-node path, no host barrier). Finding 1 (uncompleted NBI puts on the intra-node path, `#664` R4) and finding 2 were not observed on this path in 3 repeats.
  - On `d1/original/logical_nodes/*`, both tests took the predicted mismatch branch (`value_mismatch`, and `flaky` on `normal`), with the round-1 payload signature above. Because this falls inside the prediction of `#1976`, no `#1709` classification of an unexpected result is needed.
  - **Draft text only for the owner / `#1709` column** (not applied to any finding table or upstream package here; placement remains the owner's decision under the paper-scope rule): *"model counterexample; observed on GPU at `IS_INTRA_NODE=False` with two logical nodes on one host (`moe-a2a-002`, `#2014`); not observed on the intra-node path; no physical inter-node run"*. The upstream benchmark makes consecutive calls on one context (D1 [REPORT.md](../../../bench/dist/moe/all_to_all_single_2d/REPORT.md), `#1472` section), which is the pattern this test uses.
- **D2 (`d2/original/boundary` vs `d2/aligned/*`):** The aligned-scan repair (`#1627`, `all_to_all_vdev_2d_offset_aligned.py`) has an accepted passing GPU run (`partial_sum_buf.numel() = 3`). `d2/original/boundary` passed with `partial_sum_buf.numel() = 2` against `total_tiles = 3` (`#1530` / `#1627`), with no trap and exact outputs, **without a sanitizer** (`compute-sanitizer` did not run). The bundle therefore gives no observed failure for `#1530`, cannot show whether out-of-bounds accesses happened and were absorbed, and does not discharge race freedom or out-of-bounds / finding claims. The `quiet` reliance after `D2:291` is unchanged. `all_to_all_vdev_2d_offset_fixed.py` (V1 `quiet` / split-loop repair) is separate from `_aligned` and is not part of `moe-a2a-002`.
- **DL-52:** `all_to_all_single_2d_fixed.py` (D1) and `all_to_all_vdev_2d_offset_aligned.py` (D2) move into the accepted-run list in [TargetLedger.md](../../../documents/TargetLedger.md).
- **`#1677–#1691`:** Nothing to refer (payloads are exact integers cast to BF16; no floating-point tolerance claim).

## What is not shown

| Claim | What the bundle shows |
| --- | --- |
| Repaired D1 (`_fixed`) produces the reference on both the intra-node and the `IS_INTRA_NODE=False` launcher | Yes, on these inputs, 3 of 3 repeats × 2 context-reused rounds, exact bytes. |
| Original D1 without a trailing barrier returns wrong output under consecutive calls on one context | **Yes, on the `IS_INTRA_NODE=False` path with two logical nodes on one host**, in 6 of 6 repeats (one rank per repeat). Not observed on the intra-node K11 path. |
| The same on physical multi-node | **Not covered.** NVSHMEM used P2P over NVLink on one host (`CUDA_VISIBLE_DEVICES=2,3`). |
| D2 `_aligned` produces the reference with the empty-expert boundary | Yes, with `partial_sum_buf` of 3 entries. |
| D2 original boundary has no out-of-bounds access | **Not shown.** No sanitizer ran. The pass is the slab-absorbed branch, or an access that had no visible effect; it does not discharge out-of-bounds or finding claims. |
| Any kernel is race-free | **Not shown.** Matching outputs across repeats do not establish race freedom; any race-freedom claim rests on the Lean proofs cited in [D1 REPORT.md](../../../bench/dist/moe/all_to_all_single_2d/REPORT.md) and [D2 REPORT.md](../../../bench/dist/moe/all_to_all_vdev_2d_offset/REPORT.md). |
| FP accuracy | **Not claimed.** Payloads are exact integers. |
| D2 `_fixed` (`all_to_all_vdev_2d_offset_fixed.py`) | **Not run in this batch.** `moe-a2a-002` exercises `_aligned` (`#1627`) only. |

## Validation and replay

```sh
# CPU-only validation of manifest, harness mocks, and judge (21 unit tests):
env -u PYTHONPATH python3 -B -m unittest discover -s experiments/interp_gpu/batches/moe-a2a-002 -p 'test_*.py'

# Replay the judgement of moe-a2a-002 (#2014): check out request commit 9841961a8,
# extract results/moe-a2a-002 from gpu-results commit 1d581612b, then
# (check-platform exits 0; judge.py exits 1 because row D1 contains the 2 predicted mismatches):
PYTHONPATH=scripts python3 -m gpurun check-platform \
  experiments/interp_gpu/batches/moe-a2a-002 <path-to-results/moe-a2a-002>
PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/moe-a2a-002/judge.py \
  <path-to-results/moe-a2a-002> --request-commit 9841961a8bcc535a46089753900f2829e4227537
```
