# GPU report: `signal-wait-nvshmem-380-002` (NVSHMEM 3.8.0 vs 3.6.5 pair)

**Judged GPU report for #1797 item 17 and #2193** (superseding `#2167`, which was set `gpu:failed` before the `triton-dist-nvshmem-380` environment was installed). This report records the NVSHMEM 3.8.0 half of the T03 signal-wait comparison pair alongside its NVSHMEM 3.6.5 counterpart (`signal-wait-nvshmem-365-002`, #2028).

**Verdict: OBSERVED, all equal — no failure observed on 3.6.5 or 3.8.0.** All 6 tests (`original/push_1d`, `original/push_2d`, `fixed/push_1d`, `fixed/push_2d`, `chunked/push_1d`, `chunked/push_2d`) exited 0 and judged `equal` on all 4 ranks; all 48 output tensors are byte-identical to the 3.6.5 bundle (`b6db17306`). This is a hardware observation only, with **no class change** (the signal-wait reading remains `undocumented reliance` for 3.6.5) and **#1709 classification: none**.

## Provenance and environment

- **3.8.0 request (#2193):** commit `4acd1512e52429dc22b330a727339ea240130e90`, [`experiments/interp_gpu/batches/signal-wait-nvshmem-380-002/batch.json`](../batches/signal-wait-nvshmem-380-002/batch.json).
- **3.8.0 result:** `gpu-results` commit `fa3a2be0bee3e91986e738b298f77a484e5ece94` (parent `245e577f0`), `results/signal-wait-nvshmem-380-002/` (69 files, `DONE` present, 48 tensors; run 2026-12-18 17:11:20 to 17:13:54 UTC).
- **3.8.0 digests:** `manifest.json` SHA-256 `08d822033ad14185b8a05413ef7bce355ffcc7ceb3ddb1733312c6344f930c31`; `env.json` SHA-256 `d707d7eb6822ac0603832862a4639898e31c995b5cc96acc96c81d374a10150d`.
- **3.6.5 pair (#2028):** request commit `02977399e976ad2f9830a6bc998f353f10423ca4`, [`experiments/interp_gpu/batches/signal-wait-nvshmem-365-002/batch.json`](../batches/signal-wait-nvshmem-365-002/batch.json); `gpu-results` commit `b6db17306da1014fbed87c7b4a19bf09157247c1`, `results/signal-wait-nvshmem-365-002/` (69 files, 48 tensors, `manifest.json` SHA-256 `091e97f9eac7bfb48cf80b019e368624ae9470b85109699c2e5674f0ac147cc1`).
- **Hardware and topology (DL-03):** 1 physical node, 4× NVIDIA H800 PCIe (`sm_90`), 2 logical nodes of 2 ranks in pair order (`devices: [0, 1, 2, 3]`, `nvlink: 8` and `cudaDevP2PAttrNativeAtomicSupported: true` within `0↔1` and `2↔3`, `0`/`false` across pairs; NVSHMEM transport `P2P` on all 4 ranks).
- **Software (`triton-dist-nvshmem-380` `env.json`):** CUDA `12.6`, driver `565.57.01`, Python `3.11.17`, Ubuntu `20.04.6 LTS`, kernel `5.15.0-70-generic`, PyTorch `2.8.0+cu126`, Triton `3.7.1`, `triton_dist` `3.7.1+git7908e4ea`, NVSHMEM library `3.8.0`, NVSHMEM bindings `0.3.0`.

## Packaging caveat

The pinned upstream `python/setup.py` of Triton-distributed `7908e4ea9` declares `nvidia-nvshmem-cu12==3.6.5`. The isolated `triton-dist-nvshmem-380` environment was built editable with `--no-deps` over preinstalled NVSHMEM `3.8.0` (its only `pip check` conflict; no upstream requirement file was edited). Accordingly, this 3.8.0 run is a **library-swap comparison, not an upstream-supported configuration**, and a normal dependency sync could revert NVSHMEM to 3.6.5.

As reported by the GPU operator on `#2193` and `#2167` (outside the bundle and not re-verified on the development host): 24 of 24 rank processes mapped only the isolated 3.8.0 host library, the 4 newly compiled SM90 all-gather cubins resolved to the 3.8.0 `libnvshmem_device_sm_90.bc` (through a local `libnvshmem_device.bc` alias), and headers and libraries matched the wheel `RECORD`. On the development side, `env.json`, `manifest.json`, DL-03 platform records, input hashes, and all 48 output tensor hashes were verified directly.

## Per-test results

Both `PYTHONPATH=scripts python3 -B -m gpurun check-platform experiments/interp_gpu/batches/signal-wait-nvshmem-380-002 <bundle>` and `python3 -B experiments/interp_gpu/internode_logical/judge.py <bundle> signal-wait-nvshmem-380-002` exit `0` on `fa3a2be0b`.

| Test (T03, 4 ranks, 2 logical nodes of 2, 1 repeat) | GPU status | Wall time (s) | Judge verdict (`internode_logical/judge.py`) | Comparison vs 3.6.5 (`b6db17306`) |
| --- | --- | ---: | --- | --- |
| `original/push_1d` | `ok` (exit 0) | 27.616 | `equal` on all 4 ranks | byte-identical (8/8 tensors) |
| `original/push_2d` | `ok` (exit 0) | 29.416 | `equal` on all 4 ranks | byte-identical (8/8 tensors) |
| `fixed/push_1d` | `ok` (exit 0) | 20.351 | `equal` on all 4 ranks | byte-identical (8/8 tensors) |
| `fixed/push_2d` | `ok` (exit 0) | 19.951 | `equal` on all 4 ranks | byte-identical (8/8 tensors) |
| `chunked/push_1d` | `ok` (exit 0) | 27.312 | `equal` on all 4 ranks | byte-identical (8/8 tensors) |
| `chunked/push_2d` | `ok` (exit 0) | 28.817 | `equal` on all 4 ranks | byte-identical (8/8 tensors) |

## Scope and interpretation

- **Non-discriminating observation (I):** "3.8.0 fixed memory visibility after device-side signal waits" (`E-NV25`) is a documentation and source statement, not a predicted output difference on this workload. Because both 3.6.5 (`b6db17306`, #2028) and 3.8.0 (`fa3a2be0b`, #2193) produced byte-identical, correct outputs across all 48 tensors, this pair supports only **"no failure observed on 3.6.5 or 3.8.0"** and nothing stronger.
- **No class change and #1709 classification `none`:** A passing run cannot refute a guarantee the 3.6.5 manual does not state, and 1 repeat per test rules out nothing about other schedules. The signal-wait reading stays `undocumented reliance` for 3.6.5 (DL-02 / DL-70); nothing here is a finding against NVSHMEM, Triton-distributed, or any kernel.
- **Safe host setup:** All three variants use four zeroed signal words per bank; the original one-word host allocation (K3/K4 finding N1, `model counterexample`) is excluded, so this pair says nothing about N1.
- **No inter-host coverage:** Both logical nodes ran on one physical H800 host using NVSHMEM `P2P` transport; no NIC, RDMA, or inter-host transport was exercised.
