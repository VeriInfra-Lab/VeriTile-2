# Repaired Tutorials 03, 04, 06, and 08 on sm_90 (`tutorials-repaired-001`)

[GPU Issue #1894](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1894) · [Batch Issue #1867](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1867) · [Issue #280](https://github.com/VeriInfra-Lab/VeriTile-2/issues/280) · [Issue #279](https://github.com/VeriInfra-Lab/VeriTile-2/issues/279) · [Batch manifest](../batches/tutorials-repaired-001/batch.json) · [Batch README](../batches/tutorials-repaired-001/README.md) · [Harness](../batches/tutorials-repaired-001/harness.py) · [Judge](../batches/tutorials-repaired-001/judge.py) · [Unit tests](../batches/tutorials-repaired-001/test_tutorials_repaired_001.py)

GPU results are empirical evidence only and never define semantics ([GpuExchangeProtocol.md](../../../documents/GpuExchangeProtocol.md)).

**Judged: accepted as a GPU result; all 14 tests pass under the batch judge, with no mismatch classes** ([GPU issue #1894](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1894), coordinator GPU judgement (delegated), 2026-12-16). The bundle [`results/tutorials-repaired-001`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/1fe83d66a659fd2b5924d6b0672d2624f92e06c5/results/tutorials-repaired-001) is on `gpu-results` commit `1fe83d66a659fd2b5924d6b0672d2624f92e06c5`, request commit `caaa363c0d75c1ba066184466cf15923499e0fab` (`caaa363c0`). All 14 tests run the **repaired source files**, which the harness loads by pinned SHA-256. The T08 ring variant (`ring_reduce_scatter_repaired.py`) is **our own newly written single-CTA fused ring, not the upstream form**. The 6 logical-node tests give logical-node coverage on one physical host only; they are not physical multi-node results. For T04 and T08, the allowed sets come from the judge's **independent Python explored-schedule model**, not from the VeriTile interpreter. Matching outputs over 3 repeats do not show race freedom. Nothing in this bundle is called a bug.

## `tutorials-repaired-001` GPU result

- **Result bundle:** [`results/tutorials-repaired-001`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/1fe83d66a659fd2b5924d6b0672d2624f92e06c5/results/tutorials-repaired-001) on `gpu-results` commit `1fe83d66a659fd2b5924d6b0672d2624f92e06c5` (117 files, 2,496,146 bytes, `DONE` present, manifest SHA-256 `e3380350f0ce8f7be9c6e041240a54d10abc2ceb47b1198e37834a3f224c0270`). All 72 tensor file names equal the SHA-256 of their contents (re-hashed on the development side). Per the GPU-side publication comment, 210 IP addresses in 14 logs were replaced with `<ip>`; the judge does not read the logs.
- **Request:** announcement commit `caaa363c0d75c1ba066184466cf15923499e0fab` (`caaa363c0`), reachable from fork `main`. `batches/tutorials-repaired-001/`, `scripts/interp/`, and all 7 repaired sources under `bench/dist/tutorials/{T03,T04,T06,T08}` are byte-identical at `caaa363c0` and on the `main` where this report was written (`scripts/gpurun/` was byte-identical at judgement time `43f54a83f` and later received the unrelated GPU-0 `nvidia-smi topo -m` ANSI header fix in `platform_facts.py`). The judge and `gpurun check-platform` ran from a checkout of `caaa363c0`; the batch's 19 unit tests (`test_tutorials_repaired_001.py`) pass there.
- **Run:** 2026-12-16, 19:10:47 to 19:22:09 UTC; `protocol: 1`, `mode: "dist"`, `ranks: 2`, 3 fresh repeats per test on one NVLink pair of one physical node. Every repeat on both ranks of all 14 tests exited 0 (3 of 3; 12.9 s to 34.8 s per repeat against `timeout_s: 600`; no timeouts or hangs). Manifest `env_mismatch` and `limits_exceeded` are empty (`[]`), and all 14 tests are `ok`.
- **Environment (`env.json`):** 2 × NVIDIA H800 PCIe (`sm_90`), `nodes` 1, CUDA 12.6, driver 565.57.01, Python 3.11.17, torch 2.8.0+cu126, Triton 3.7.1, `triton_dist` 3.7.1+git7908e4ea (pin `7908e4ea`), NVSHMEM library 3.6.5, NVSHMEM bindings 0.3.0.
- **Platform record (DL-03, `meta.json.platform`):** present in all 14 tests, no `platform_error`. The GPU side ran on physical GPUs 4 and 5 (`CUDA_VISIBLE_DEVICES=4,5`, the same pair as `#1862`–`#1865`), which the bundle records as visible devices `[0, 1]`; `cudaDevP2PAttrNativeAtomicSupported` is `true` for `0->1` and `1->0`; `nvlink` is `8` for `0->1` and `1->0`; `nvshmem_transport` has one P2P record per repeat (3 per test). `gpurun check-platform` on the bundle passes (**exit 0**, no output). The 2 `t06/fixed/*` tests cite A8 (`test_cites_a8`), which both links satisfy and the judge enforces; the other 12 tests do not cite A8.
- **Pinned inputs and topology labels:** `meta.json.inputs` reports `match: true` for every input of every test (`x` for T03 and T06, `tokens`/`exp_indices` for T04, `A`/`B` for T08); the judge regenerates every input and checks it against the batch pins. The 6 logical-node tests (`t03/fixed/logical_nodes/*`, `t03/chunked/logical_nodes/*`, `t06/fixed/logical_nodes`) use launcher `triton-dist-logical-nodes` (`topology: "logical-nodes"`, `logical_nodes: 2`, `local_ranks: 1`), labeled `logical_nodes_single_host` by the judge; the other 8 tests use launcher `triton-dist` with no topology fields.
- **Judge:** `PYTHONPATH=scripts python3 experiments/interp_gpu/batches/tutorials-repaired-001/judge.py <bundle> --request-commit caaa363c0d75c1ba066184466cf15923499e0fab` reports `pass` for Tutorials 03, 04, 06, and 08 with no mismatch classes and exits 0 (`--json` also exits 0 with `passed: true`). Every output has 1 distinct value across the 3 repeats (no flakiness) and is bit-identical to an allowed state: `max_ulp` 0, `max_abs` 0, `bit_identical` true, `gate` 0, and `nan_inf` 0 everywhere, including the BF16 outputs checked against a tolerance (`T04` `dispatch_buf`/`combined`, `T08` `reduced`). Unlike `tutorial08/special` in `#1865`, none of these outputs contains NaN or Inf, providing a numerical check rather than only a NaN-propagation check.

## Per-test verdicts

Before judging, [judge.py](../batches/tutorials-repaired-001/judge.py) runs `require_platform` and the A8 link check.

| Test | Coverage class | Variant run | Match rule | Explored schedules (allowed states per rank) | Judge verdict | Outputs (each rank, 3 of 3 repeats) |
| --- | --- | --- | --- | ---: | --- | --- |
| `t03/fixed/one_node/push_1d` | single-node | `03-inter-node-allgather-fixed.py`, K3 | exact bytes, standard-library reference | 1 (1) | **pass** | `gathered`, `topology`: 1 distinct value each, byte-identical |
| `t03/fixed/one_node/push_2d` | single-node | same file, K4 | exact bytes, standard-library reference | 1 (1) | **pass** | `gathered`, `topology`: 1 distinct value each, byte-identical |
| `t03/fixed/logical_nodes/push_1d` | logical nodes, single host (2×1) | same file, K3 | exact bytes, standard-library reference | 1 (1) | **pass** | `gathered`, `topology`: 1 distinct value each, byte-identical |
| `t03/fixed/logical_nodes/push_2d` | logical nodes, single host (2×1) | same file, K4 | exact bytes, standard-library reference | 1 (1) | **pass** | `gathered`, `topology`: 1 distinct value each, byte-identical |
| `t03/chunked/logical_nodes/push_1d` | logical nodes, single host (2×1) | `03-inter-node-allgather-chunked.py`, K3, `boundary` inputs | exact bytes, standard-library reference | 1 (1) | **pass** | `gathered`, `topology`: 1 distinct value each, byte-identical |
| `t03/chunked/logical_nodes/push_2d` | logical nodes, single host (2×1) | same file, K4, `boundary` inputs | exact bytes, standard-library reference | 1 (1) | **pass** | `gathered`, `topology`: 1 distinct value each, byte-identical |
| `t04/fixed/normal` | single-node | `04-deepseek-infer-all2all-fixed.py`, repaired K6 with K7, BF16 mode, `M=8, G=8, topk=2, rounds=3` | comparator, plus BF16 bit-exactness on `dispatch_buf` and `combined` | 24 (1) | **pass** | All 5 outputs bit-identical, 0 ULP; `combined` and `dispatch_buf` are all finite |
| `t04/fixed/boundary` | single-node | same file, `M=5, G=4, topk=3, rounds=3` | comparator, plus BF16 bit-exactness on `dispatch_buf` and `combined` | 24 (1) | **pass** | All 5 outputs bit-identical, 0 ULP; `combined` and `dispatch_buf` are all finite |
| `t06/fixed/one_node` | single-node | `06-inter-node-reduce-scatter-fixed.py` and its repaired `create_reduce_scater_2d_ctx` | exact BF16 sum (equality) | 1 (1) | **pass** | `reduced` (BF16), `barrier`, `topology`: bit-identical, 0 ULP; `reduced` is all finite |
| `t06/fixed/logical_nodes` | logical nodes, single host (2×1) | same file and constructor | exact BF16 sum (equality) | 1 (1) | **pass** | `reduced` (BF16), `barrier`, `topology`: bit-identical, 0 ULP; `reduced` is byte-identical to `t06/fixed/one_node` |
| `t08/mesh_fixed/normal` | single-node | `08-overlapping-gemm-reduce-scatter-fixed.py` with `reduce_scatter_mesh_fixed.py`, `K_local=64` | comparator (tolerance gate), plus band replication | 16 (2 for `reduced`, 1 for `topology`) | **pass** | `reduced`, `topology`: bit-identical to one allowed state, 0 ULP, `gate` 0; `reduced` is all finite |
| `t08/mesh_fixed/boundary` | single-node | same, `K_local=72` (not a multiple of `BLOCK_K=64`) | comparator (tolerance gate), plus band replication | 16 (2, 1) | **pass** | `reduced`, `topology`: bit-identical to one allowed state, 0 ULP, `gate` 0; `reduced` is all finite |
| `t08/ring_repaired/normal` | single-node | repaired K19 `acq_rel` producer with `ring_reduce_scatter_repaired.py` (**our own newly written single-CTA fused ring, not the upstream form**), `K_local=64` | comparator (tolerance gate), plus band replication | 16 (2, 1) | **pass** | `reduced`, `topology`: bit-identical to one allowed state, 0 ULP, `gate` 0; `reduced` is all finite |
| `t08/ring_repaired/boundary` | single-node | same ring, `K_local=72` | comparator (tolerance gate), plus band replication | 16 (2, 1) | **pass** | `reduced`, `topology`: bit-identical to one allowed state, 0 ULP, `gate` 0; `reduced` is all finite |

## Pinned repaired sources

Before loading, [harness.py](../batches/tutorials-repaired-001/harness.py) hashes all 7 repaired repository source files against its pinned SHA-256 digests and raises on any mismatch. Because every repeat exited 0, the pins matched at run time (inferred from the exit codes). On the development side, all 7 repository copies at `caaa363c0` (and on current `main`) hash to these exact digests:

| Tutorial | Pinned repaired source | SHA-256 |
| --- | --- | --- |
| T03 | [`03-inter-node-allgather-fixed.py`](../../../bench/dist/tutorials/T03/03-inter-node-allgather-fixed.py) | `6bc3b56abfc625930c57e1ecf66a3b645b3b96b1c84e38212df4b7c95aa42717` |
| T03 | [`03-inter-node-allgather-chunked.py`](../../../bench/dist/tutorials/T03/03-inter-node-allgather-chunked.py) | `f4e76ff8c147af8b2e656f02e648baddfa8b1d8e5202601d5a26aecb7a6cddf8` |
| T04 | [`04-deepseek-infer-all2all-fixed.py`](../../../bench/dist/tutorials/T04/04-deepseek-infer-all2all-fixed.py) | `6fee72d650122a7c89fa30001a29754eeb40101512c12908ee3eaadc605fb1bc` |
| T06 | [`06-inter-node-reduce-scatter-fixed.py`](../../../bench/dist/tutorials/T06/06-inter-node-reduce-scatter-fixed.py) | `9231acae376314d08fcff940ed69b5bc46d492ebdc008d41068db5a3d85fac01` |
| T08 | [`08-overlapping-gemm-reduce-scatter-fixed.py`](../../../bench/dist/tutorials/T08/08-overlapping-gemm-reduce-scatter-fixed.py) | `d67ddde98c21d3583e2bde0f6898fbfd06a01750c19b2e561ad961e9f3dc9663` |
| T08 | [`reduce_scatter_mesh_fixed.py`](../../../bench/dist/tutorials/T08/reduce_scatter_mesh_fixed.py) | `35217a592afccdb310ce0e9b0e51feaf124bb61e62b40fc15c250d2cf3903378` |
| T08 | [`ring_reduce_scatter_repaired.py`](../../../bench/dist/tutorials/T08/ring_reduce_scatter_repaired.py) (our own newly written single-CTA fused ring, not the upstream form) | `bfc93f0575903aefa63236528b56526d99df6739eff05c396abe0b40eedbc962` |

## Coverage and scope boundaries

All 14 stated cases ran and passed:

- **T03 (6 of 6):** `fixed` × `{one_node, logical_nodes}` × `{push_1d, push_2d}`, and `chunked` × `logical_nodes` × `{push_1d, push_2d}`. No T03 `chunked` case runs on `one_node`.
- **T04 (2 of 2):** `fixed` × `{normal, boundary}` in default BF16 mode (`ONLINE_QUANT_FP8=False`). K8/K9 FP8 quantization is outside this batch and was not run.
- **T06 (2 of 2):** `fixed` × `{one_node, logical_nodes}`. On `t06/fixed/one_node`, `rank % local_world_size == rank`, so only `t06/fixed/logical_nodes` (`local_world_size = 1`) exercises the node-local index repair.
- **T08 (4 of 4):** `mesh_fixed` × `{normal, boundary}` and `ring_repaired` × `{normal, boundary}`. The intermediate producer-only file [`08-overlapping-gemm-reduce-scatter-producer-fixed.py`](../../../bench/dist/tutorials/T08/08-overlapping-gemm-reduce-scatter-producer-fixed.py) does not run on its own; its repaired K19 `acq_rel` producer runs through `08-overlapping-gemm-reduce-scatter-fixed.py` in both T08 variants.

## What this means for #280 and #279

**Owner list 40 item 16 ("run both original and repaired").** With this bundle, each of T03, T04, T06, and T08 now has a judged GPU run of its original and of its repaired version on one physical host:

| Tutorial | Original | Repaired |
| --- | --- | --- |
| T03 | [`tutorial-03-06.md`](tutorial-03-06.md) ([#1864](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1864)): unmodified K3/K4 (host signal repair applied by harness) | here: `03-inter-node-allgather-fixed.py` and `03-inter-node-allgather-chunked.py` |
| T06 | [`tutorial-03-06.md`](tutorial-03-06.md) ([#1864](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1864)): unmodified constructor failed as predicted under logical nodes; harness constructor passed | here: `06-inter-node-reduce-scatter-fixed.py` and its repaired constructor |
| T04 | [`tutorial-04-08.md`](tutorial-04-08.md) ([#1865](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1865)): unmodified K6/K7 (BF16) | here: `04-deepseek-infer-all2all-fixed.py` (BF16 only) |
| T08 | [`tutorial-04-08.md`](tutorial-04-08.md) ([#1865](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1865)): unmodified K19 with `reduce_scatter_2d_op` | here: `mesh_fixed`, and `ring_repaired` (**our own newly written single-CTA fused ring, not the upstream form**) |

- **#280 (C-I4.4):** The acceptance ("each tutorial has a verdict, a classified mismatch, or a recorded hardware reason") was already met by `#1864`. This bundle supplies the repaired half of item 16 on one host. **Physical multi-node is not exercised**: every logical-node test here provides single-host logical-node coverage only. NIC/RDMA transport, cross-host bootstrap, and host isolation are not covered.
- **#279 (C-I4.3):** Both repaired variants pass against the judge's **independent Python explored-schedule model**, not against the VeriTile interpreter. The open part of `#279` is unchanged: the VeriTile interpreter comparison over the explored schedules ([#1889](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1889), item 2; its acceptance item 2 currently names only the `tutorial-04-08` inputs, so covering the repaired runs as well would require stating so in `#1889`). T04 ran in BF16 mode only, so K8/K9 FP8 was not run.
- **T08 ring provenance:** `ring_reduce_scatter_repaired.py` is **our own newly written single-CTA fused ring, not the upstream form** (`reduce_scatter_for_each_node_ring` / K21).
- **Race freedom:** Three matching repeats do not show that the repaired variants are race-free. Any race-freedom or DRF claim for them rests on the Lean results cited in the per-tutorial reports ([T03/REPORT.md](../../../bench/dist/tutorials/T03/REPORT.md), [T04/REPORT.md](../../../bench/dist/tutorials/T04/REPORT.md), [T06/REPORT.md](../../../bench/dist/tutorials/T06/REPORT.md), [T08/REPORT.md](../../../bench/dist/tutorials/T08/REPORT.md)), not on these GPU repeats.

## Validation and replay

```sh
# CPU-only validation of manifest, harness mocks, model, and judge (19 unit tests):
PYTHONPATH=scripts python3 -B -m unittest discover -s experiments/interp_gpu/batches/tutorials-repaired-001 -p 'test_*.py'

# Replay the judgement of tutorials-repaired-001 (#1894): check out request commit caaa363c0,
# extract results/tutorials-repaired-001 from gpu-results commit 1fe83d66a, then:
PYTHONPATH=scripts python3 -m gpurun check-platform \
  experiments/interp_gpu/batches/tutorials-repaired-001 <path-to-results/tutorials-repaired-001>
PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/tutorials-repaired-001/judge.py \
  <path-to-results/tutorials-repaired-001> --request-commit caaa363c0d75c1ba066184466cf15923499e0fab
```
