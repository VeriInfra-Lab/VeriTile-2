# Documentation of record, source pins, and GPU host environment

This document is the single authoritative version table for the VeriTile-2
fork ([limits DL-06, `#1696`](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1696)).
It collects every documentation source of record, every pinned upstream
commit, every version installed on the GPU host (re-verified across all 25
`env.json` bundles on `fork/gpu-results`) and CPU verification host, and the
one-line consequence of every mismatch.

> **Claim boundary.** Semantics are read from NVSHMEM 3.6.5, the CUDA C++ memory model pages as accessed, and the docstrings at the pinned commits; other versions are outside the claim.

Empirical GPU runs provide evidence only for the environment recorded in each
bundle's `env.json`; they never define or strengthen formal semantics
([GpuExchangeProtocol.md](../GpuExchangeProtocol.md)).

## Status legend

| Status | Meaning |
| --- | --- |
| `match` | The GPU host installation agrees with the version of record / pinned commit. |
| `mismatch` | The version of record, an inspected source/header, or a bundled dependency differs from another pinned source or from the GPU host installation. Every `mismatch` row states a one-line consequence. |
| `unpinned` | Recorded in `env.json` per bundle, not pinned by [`scripts/gpurun/env.py`](../../scripts/gpurun/env.py), and not a semantic source of record. |
| `cpu-only` | Verification toolchain on the CPU development host only; not installed on the GPU host. |

## Version table

| Source | Version of record / pinned commit | Installed on GPU host | Status | Consequence of mismatch (or boundary) |
| --- | --- | --- | --- | --- |
| NVSHMEM manual (API & memory model) | `3.6.5` frozen archive (`NV-MM`–`NV-USE`, [PrimitiveSources §3](PrimitiveSources.md#3-sources); tag `v3.6.5-0`, commit `6e53a40d9db16df170b3b0057e94c340d72f77eb` in [GpuInterNodeRuns.md](../GpuInterNodeRuns.md)) | `3.6.5` (`triton-dist` env `nvshmem_library`) | `match` | Semantics follow the frozen 3.6.5 manual; the internal D2 conflict between 3.6.5 manual passages and 3.6.5 release notes stays open ([PrimitiveSources §10 item 4](PrimitiveSources.md#10-still-open)). |
| NVSHMEM `latest` manual & release notes | `3.8.0` (`NV-LATEST`, comparison only) and `3.6.5`–`3.8.0` (`NV-REL`, dating only; [PrimitiveSources §3](PrimitiveSources.md#3-sources), [LitmusTable §8](LitmusTable.md#8-findings-that-concern-other-documents)) | `3.6.5` (`triton-dist` env `nvshmem_library`) | `mismatch` | Items absent from 3.6.5 or dated after 3.6.5 (E-NV22 GPU-thread notes, E-NV23 flush routines, E-NV24 counted signals, E-NV25 3.8.0 signal-wait fix) are excluded by D7 and outside the claim. |
| NVSHMEM library (`nvidia-nvshmem-cu12`, non-`triton-dist` envs) | `3.6.5` (version of record; unused outside `triton-dist`) | `3.3.20` (`triton`, `tilelang`, `tilescale`, `tilescale-deepep` envs; `null` in early `env-check-triton-001`) | `mismatch` | `3.3.20` is present only as a PyTorch dependency in non-NVSHMEM environments (TileScale DeepEP uses P2P without NVSHMEM); it is outside the NVSHMEM 3.6.5 claim and must not be used for NVSHMEM runs. |
| NVSHMEM Python bindings (`nvshmem4py-cu12`) | Unpinned (only host stream barrier in [PrimitiveSources §5.9](PrimitiveSources.md#59-nvshmem-host-on-stream); `v3.6.5-0` `nvshmem.pyx` inspected for `putmem_on_stream` arity in [GpuInterNodeRuns.md](../GpuInterNodeRuns.md)) | `0.3.0` (`triton-dist` env `nvshmem_bindings`; `null` in other envs) | `unpinned` | Unrelated numbering from library `3.6.5` and unpinned by `gpurun`; host-side bindings outside PS §5.9 are outside the proof claim, and `reduce_scatter.py`'s 4-vs-5 argument call to `putmem_on_stream` is unexercised. |
| NVSHMEM device headers (implementation inspection) | `3.7.2` headers inspected (`nvshmem_defines.h`, `nvshmemi_wait_until_apis.cuh`, `nvshmemi_common_device.cuh`; [PrimitiveSources §7 A21–A22 and §10 item 3](PrimitiveSources.md#10-still-open)) | `3.6.5` library (`triton-dist` env; 3.6.5 archive headers compared with 3.7.2 and 3.8.0 in PrimitiveSources §10 item 3, #1694) | `mismatch` | Proofs reading payload after `signal_wait_until` (T03, T04, T07 under D9; D4 under A22; D3/V3.7) rest on the documented 3.6.5 contract, not on the 3.7.2 polling loop or 3.6.5 runtime; neither the 3.6.5 nor the 3.7.2 source has a visibility call after the wait; applicability to a project run: cannot tell (owner list 38, (a), #1694). |
| Triton-distributed | `7908e4ea9010bb2238f9f05b28c904fd4b71c60a` (`7908e4e`, `ByteDance-Seed/Triton-distributed`; [PrimitiveSources §1](PrimitiveSources.md#1-rules), [TritonDistSubset.md](TritonDistSubset.md), [targets.tsv](../../scripts/census/targets.tsv)) | `3.7.1+git7908e4ea` (`triton-dist` env; `null` elsewhere) | `match` | Pinned by [`scripts/gpurun/env.py`](../../scripts/gpurun/env.py) (`git7908e4e`); docstrings and bindings at `7908e4ea` govern Triton-distributed primitives. |
| Triton (base pin, `triton` env) | `v3.5.1`, commit `0add68262ab0a2e33b84524346cb27cbb2787356` (`triton-lang/triton`; [PrimitiveSources §1 & §3](PrimitiveSources.md#1-rules), [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md), [seq-full-001.md](../../experiments/interp_gpu/reports/seq-full-001.md)) | `3.5.1` (`triton`, `tilelang`, `tilescale`, `tilescale-deepep` envs) | `match` | Exact pin in [`scripts/gpurun/env.py`](../../scripts/gpurun/env.py) (`3.5.1`); governs sequential Triton benchmarks and base-Triton semantic readings (`TR-API` links to `main` docs only as a rendered reference). |
| Triton (bundled in Triton-distributed / `triton-dist` env) | Base-atomic inventory & `TR-CORE`/`TR-SEM` read at `v3.5.1` (`0add6826`); Triton-distributed `7908e4ea` bundles commit `f797708c0626e5f9840ca5b0a98790e2c7cb09ad` (`f797708`; [PrimitiveSources §1 & §10 item 5](PrimitiveSources.md#10-still-open), [PointerCasts.md](PointerCasts.md)) | `3.7.1` (patched bundled Triton in `triton-dist` env; [dist-tutorials-001.md](../../experiments/interp_gpu/reports/dist-tutorials-001.md), [GpuExchangeProtocol.md §9](../GpuExchangeProtocol.md#9-hardware-and-environments)) | `mismatch` | Only `tl.atomic_add` (E-TR1) was verified identical between `v3.5.1` and `f797708` (plus `cast`/`extern`/`static_assert` checked at `f797708` in `PointerCasts.md`); other base-Triton docstrings and GPU `3.7.1` runtime behavior were not compared against `v3.5.1` and are outside the claim. |
| TileLang (with bundled TVM & CUTLASS gitlinks) | `35850c06875bcc84751417982bf7b4d662bafdbc` (`35850c06`, `tile-ai/tilelang`), TVM `0215a96cba91eabac903afa4ec1e42c99257e4c3` (`0215a96c`), CUTLASS `b2dd65dc` (exclusion scan only; [TileLangSubset.md](../TileLangSubset.md), [TirCorrespondenceSignoff.md](../TirCorrespondenceSignoff.md), [PrimitiveSources §3](PrimitiveSources.md#3-sources)) | `0.1.15+cuda.git35850c06` (`tilelang` env; [tilelang-gemm-sm90.md](../../experiments/interp_gpu/reports/tilelang-gemm-sm90.md); TVM/CUTLASS not separately reported in `env.json`) | `match` | Pinned by [`scripts/gpurun/env.py`](../../scripts/gpurun/env.py) (`git35850c0`); TIR correspondence is checked on CPU against TVM `0215a96c` while GPU `env.json` records only the outer TileLang commit. |
| TileScale (API pin) | `71e71457d40ed6e6a2dad297936bfdbff21d104b` (`71e7145`, `tile-ai/tilescale`; [PrimitiveSources §1 & §5.5–5.6](PrimitiveSources.md#1-rules), [TileScaleSubset.md](TileScaleSubset.md)) | `0.0.2+cuda.git71e71457` (`tilescale` env) | `match` | Pinned by [`scripts/gpurun/env.py`](../../scripts/gpurun/env.py) (`git71e7145`); governs PS §5.5–5.6 primitive rows and K-S / K-N allreduce sources. |
| TileScale (DeepEP v1 port pin vs API pin) | DeepEP v1 port `9ba8a605d347f600a95d0275e2639cb00122c084` (`9ba8a605`, branch `wt/deepep-internode`), read through PS §5.5 rows from `71e71457` ([PrimitiveSources §1](PrimitiveSources.md#1-rules), [TileScaleSubset.md](TileScaleSubset.md), [targets.tsv](../../scripts/census/targets.tsv)) | `0.1.7.post1+cuda.git9ba8a605` (`tilescale-deepep` env) | `mismatch` | Applying `71e71457` primitive rows to `9ba8a605` DeepEP calls requires explicit assumption A10 (and port assumptions A4–A8, A11); API differences between `71e71457` and `9ba8a605` outside A10 (and census-only DeepEP v2 `c0f80cc5`) are outside the claim. |
| CUDA C++ memory model / libcu++ (`CU-MM`, `CU-AT`, `CU-FE`) | `unstable` web pages (`nvidia.github.io/cccl/unstable/libcudacxx/extended_api/...`) as accessed 2026-11-11 and 2026-11-13 ([PrimitiveSources §3](PrimitiveSources.md#3-sources), [LitmusTable §10](LitmusTable.md#10-not-checked); `NVIDIA/cccl@5d63af4077b8ae9c569d55428cb2cdc8ebbc31a5` in [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md) for litmus attribution) | CUDA `12.6` toolkit / CCCL headers (exact libcu++ version not reported in `env.json`) | `mismatch` | No versioned libcu++ web archive was found (unversioned path returned 404); claims rest strictly on the `unstable` pages as accessed, and later upstream edits or CUDA 12.6 header differences are outside the claim. |
| CUDA Programming Guide (`CU-PG`) | `v13.5`, C++ language-level sections §5.4.4, §§5.4.6.5–5.4.6.6, §§1.2.2.2, 2.3.2, 3.2.2.2 as accessed 2026-11-21 and 2026-12-05 ([PrimitiveSources §3](PrimitiveSources.md#3-sources)) | CUDA `12.6` (`env.json` across all 25 bundles) | `mismatch` | Claims citing `CU-PG` (D8 `__syncthreads`, A16 warp shuffles and warp geometry) follow the `v13.5` C++ language-level sentences as accessed, not a CUDA 12.6 manual or instruction-level behavior. |
| PTX ISA | Excluded as a semantic source ([PrimitiveSources §1](PrimitiveSources.md#1-rules), [LitmusTable §1](LitmusTable.md#1-rules)); unversioned online page read 2026-12-11 solely as informal cumulativity rationale in A21 | CUDA `12.6` / driver `565.57.01` PTX compiler (unrecorded; `.ptx` banned in bundles by [GpuExchangeProtocol §6](../GpuExchangeProtocol.md#6-result-bundle-format)) | `mismatch` | No primitive row or theorem rests on PTX ISA guarantees; PTX-wrapper and cumulativity bridges are isolated as explicit named assumptions (A16, A21). |
| CUDA toolkit & GPU driver | Unpinned by dev side ([GpuExchangeProtocol §9](../GpuExchangeProtocol.md#9-hardware-and-environments)) | CUDA `12.6`, driver `565.57.01` (all 25 `env.json` bundles) | `unpinned` | Empirical GPU runs are evidence only for CUDA 12.6 / driver 565.57.01 and neither define semantics nor generalize automatically to other toolkits or drivers. |
| PyTorch (and NCCL) | Unpinned by dev side ([GpuExchangeProtocol §9](../GpuExchangeProtocol.md#9-hardware-and-environments); `pytorch@v2.8.0` `ba56102387ef21a3b04b357e5b183d48f0afefc7` & `nccl@v2.27.3-1` `72d2432094d6ae36abd6e511c3a16a2d052dbf94` inspected for launch/transport expectation only in [GpuInterNodeRuns.md](../GpuInterNodeRuns.md)) | `2.8.0+cu126` (`triton-dist` env) vs `2.9.1+cu126` (`triton`, `tilelang`, `tilescale`, `tilescale-deepep` envs); NCCL unrecorded in `env.json` | `mismatch` | Two unpinned PyTorch builds run across GPU environments and NCCL is unrecorded; PyTorch supplies harness and reference tensors only (never kernel semantics), and empirical verdicts apply only to each bundle's `env.json`. |
| Python & host OS / kernel | Unpinned on GPU host ([GpuExchangeProtocol §9](../GpuExchangeProtocol.md#9-hardware-and-environments); dev gate uses Python 3.11+ for `tomllib`/`uv`) | Python `3.11.17`, `Ubuntu 20.04.6 LTS`, kernel `5.15.0-70-generic` (all 25 `env.json` bundles) | `unpinned` | Recorded per bundle in `env.json` for reproducibility; host Python and OS versions do not enter formal kernel semantics. |
| GPU hardware & interconnect topology | Formal model abstracts ranks and scopes (`ShmemReach` `.global` vs `.ownRank` under D2; cross-GPU system atomics require A8 / P-ATOM; NIC/RDMA/IBGDA excluded) | 1 physical node (`nodes: 1`), 6 × `NVIDIA H800 PCIe` (`sm_90`), NVLink pairs `0–1`, `2–3`, `4–5`, PCIe between pairs (1, 2, or 4 visible GPUs per bundle; [GpuExchangeProtocol §9](../GpuExchangeProtocol.md#9-hardware-and-environments), [GpuInterNodeRuns.md](../GpuInterNodeRuns.md)) | `mismatch` | Inter-node kernels run only as single-host logical nodes (no NIC, RDMA/IBGDA, or physical node isolation), 4-GPU runs span PCIe between pairs, and neither NVLink-only global visibility (D2) nor P2P native-atomic support (A8) is attested by `env.json`. |
| Lean, Mathlib & proof-checking tools | Lean `leanprover/lean4:v4.29.0` ([lean-toolchain](../../lean-toolchain)), Mathlib `v4.29.0` (`8a178386ffc0f5fef0b77738bb5449d50efeea95`, [lake-manifest.json](../../lake-manifest.json)), comparator `2a00b30df5e9173e70c4e4ec669fdf03da3163b9` (backport `94e0a0e4f6f4c3fa207aa7738fdd198067b4b3de`), landrun `5283024a2f49b28046c3b4a06d7d775c058d4d80` ([setup-comparator.sh](../../scripts/setup-comparator.sh), [Baseline.md](Baseline.md)) | Not installed (CPU development host only) | `cpu-only` | Proof builds and comparator replay run exclusively on the CPU development host; the GPU host never executes Lean or judges bundles. |

## GPU environments observed on `fork/gpu-results`

All 25 `env.json` bundles on `fork/gpu-results` share `NVIDIA H800 PCIe`
(`sm_90`), `nodes: 1` (omitted in the 5 earliest pre-node-field bundles),
CUDA `12.6`, driver `565.57.01`, Python `3.11.17`, `Ubuntu 20.04.6 LTS`, and
kernel `5.15.0-70-generic`. They cover six of the seven named environments
in [GpuExchangeProtocol §9](../GpuExchangeProtocol.md#9-hardware-and-environments)
(the 25 baseline bundles plus the 1 `triton-dist-nvshmem-380` comparison bundle):

| Environment | `gpurun` pin | `torch` | `triton` | `triton_dist` | `tilelang` | `nvshmem_library` | `nvshmem_bindings` | Bundles (`fork/gpu-results`) |
| --- | --- | --- | --- | --- | --- | --- | --- | ---: |
| `triton` | `triton == 3.5.1` | `2.9.1+cu126` | `3.5.1` | `null` | `null` | `3.3.20` (early `env-check-triton-001`: `null`) | `null` | 6 |
| `triton-3.7.1` | `triton == 3.7.1` (standalone, one GPU) | unobserved | unobserved | unobserved | unobserved | unobserved | unobserved | 0 |
| `triton-dist` | `triton_dist` contains `git7908e4e` | `2.8.0+cu126` | `3.7.1` | `3.7.1+git7908e4ea` | `null` | `3.6.5` (early `env-check-triton-dist-001`: legacy `nvshmem: "0.3.0"`) | `0.3.0` | 10 |
| `triton-dist-nvshmem-380` | `triton_dist` contains `git7908e4e` and `nvshmem_library == 3.8.0` | `2.8.0+cu126` | `3.7.1` | `3.7.1+git7908e4ea` | `null` | `3.8.0` | `0.3.0` | 1 |
| `tilelang` | `tilelang` contains `git35850c0` | `2.9.1+cu126` | `3.5.1` | `null` | `0.1.15+cuda.git35850c06` | `3.3.20` | `null` | 2 |
| `tilescale` | `tilelang` contains `git71e7145` | `2.9.1+cu126` | `3.5.1` | `null` | `0.0.2+cuda.git71e71457` | `3.3.20` | `null` | 1 |
| `tilescale-deepep` | `tilelang` contains `git9ba8a60` | `2.9.1+cu126` | `3.5.1` | `null` | `0.1.7.post1+cuda.git9ba8a605` | `3.3.20` | `null` | 6 |

The one remaining zero-bundle row (`triton-3.7.1`) is a requested environment outside this observation set. The `triton-dist-nvshmem-380` row records [the 3.8.0 comparison](../../experiments/interp_gpu/reports/signal-wait-nvshmem-380-002.md) (`signal-wait-nvshmem-380-002`, `fa3a2be0b`, #2193; request [`batch.json`](../../experiments/interp_gpu/batches/signal-wait-nvshmem-380-002/batch.json)); upstream Triton-distributed `7908e4ea9` pins `nvidia-nvshmem-cu12==3.6.5` in `python/setup.py`, so `triton-dist-nvshmem-380` was built editable with `--no-deps` (a library-swap comparison, not an upstream-supported configuration). The [3.6.5 rerun](../../experiments/interp_gpu/batches/signal-wait-nvshmem-365-002/batch.json) (`b6db17306`, #2028) uses the existing `triton-dist` build. Both require independent header, device-code and host-library evidence under the [GPU setup instructions](../GpuRemoteAgentInstructions.md#one-time-setup).

## Declared limit: two TileScale pins (#2602)

Per owner list 72 item 3.5 and the coordinator's tier-A decision on `#2602`
(keeping both pins rather than unifying), this repository retains exactly two
pinned `tile-ai/tilescale` commits: `71e71457d40ed6e6a2dad297936bfdbff21d104b`
(`71e71457`) and `9ba8a605d347f600a95d0275e2639cb00122c084` (`9ba8a605`).

| ID | Limitation | Class | Rows | State |
| --- | --- | --- | --- | --- |
| DL-87 | Two distinct `tile-ai/tilescale` pins are retained (`71e71457` on `main` for the `0.0.2` API reference, `PrimitiveSources.md` §§5.5–5.6 rows, `#1606`/`#2595` front-end admissions, `allgather_gemm`, `gemm_reducescatter`, `allreduce`/multimem DDP, authored MoE ports D1–D6, and `env=tilescale` GPU batches; `9ba8a605` on `wt/deepep-internode` for the unmodified upstream DeepEP v1 intranode normal-mode port K22–K28 and `env=tilescale-deepep` GPU batches). The two commits sit on diverged upstream branches from merge base `7771e606`: DeepEP v1 normal mode is absent from `main` (`71e71457`), while `9ba8a605` predates TileScale `0.0.2` (`docs/distributed_api_reference.md`, `T.wait_*` `scope`/`semantics` kwargs, and the `0.0.2` examples). Applying `71e71457` primitive rows to `9ba8a605` DeepEP calls stays isolated under assumption `A10`. A third TileScale commit, `c0f80cc5a5e386ae77075af9574701d3e0a99b00` (`c0f80cc5`, DeepEP v2), appears only as an excluded comparison commit and is neither a proof pin nor a GPU pin; no third TileScale pin is permitted (`scripts/check_tilescale_pins.py`). | B (stated) | K22–K28; K-S; K-M (D1–D6); K-N.24; TileScale front end | declared, #2602 |

### Artefact-to-pin mapping

| TileScale pin | Upstream branch & build | GPU env (`scripts/gpurun/env.py`) | Artefacts governed by this pin |
| --- | --- | --- | --- |
| `71e71457d40ed6e6a2dad297936bfdbff21d104b` (`71e71457`) | `main` (`tilescale 0.0.2`, TVM `ec7f7bd9`) | `tilescale` (`git71e7145`) | `docs/distributed_api_reference.md` (`TS-API`), `PrimitiveSources.md` §§5.5–5.6, `TileScaleSubset.md`, `VeriTile/TileLang/Scale/*`, `bench/tilelang/overlap/` (`allgather_gemm`, `gemm_reducescatter`), `bench/nanogpt/allreduce/tilescale/`, authored MoE ports D1–D6 (`bench/tilelang/moe/`), and `env=tilescale` GPU batches |
| `9ba8a605d347f600a95d0275e2639cb00122c084` (`9ba8a605`) | `wt/deepep-internode` (`tilelang 0.1.7.post1`, TVM `23bce012`) | `tilescale-deepep` (`git9ba8a60`) | Unmodified upstream DeepEP v1 intranode normal-mode port K22–K28 (`bench/tilelang/deepep_v1/`, `bench/tilelang/deepep_v1_combine/`, `documents/dist/DeepEPInventory.md`, `experiments/interp_gpu/deepep_v1/source-sha256.json`) and `env=tilescale-deepep` GPU batches |

*Note:* `c0f80cc5a5e386ae77075af9574701d3e0a99b00` (`c0f80cc5`, `deepep-v2-intranode`)
appears only as excluded comparison evidence for the out-of-scope DeepEP v2 port
([`scripts/census/targets.tsv`](../../scripts/census/targets.tsv) rows 30–31,
[`documents/census/MinimalSyntax.md`](../census/MinimalSyntax.md),
[`documents/dist/DeepEPInventory.md`](DeepEPInventory.md) §4.3,
[`documents/dist/PrimitiveSources.md`](PrimitiveSources.md),
[`VeriTile/Staging/Dist/SpecLibSpec.lean`](../../VeriTile/Staging/Dist/SpecLibSpec.lean),
and this table) and is neither a proof pin nor a GPU environment pin.

## Verification

[`scripts/check_version_table.py`](../../scripts/check_version_table.py) and
[`scripts/check_tilescale_pins.py`](../../scripts/check_tilescale_pins.py) (both
run by `scripts/local_gate.sh`) verify that this table exists, states the claim
boundary, gives every `mismatch` row a non-empty consequence, agrees with the
cited repository sources (`PrimitiveSources.md`, `LitmusTable.md`,
`TileLangSubset.md`, `GpuExchangeProtocol.md`, `scripts/gpurun/env.py`,
`lean-toolchain`, `lake-manifest.json`, `scripts/setup-comparator.sh`, and
`experiments/interp_gpu/reports/*.md`), links cleanly from
[PrimitiveSources §10 item 5](PrimitiveSources.md#10-still-open), records the
two-pin TileScale declared limit (`#2602`), and rejects any third
`tile-ai/tilescale` pin across the repository.
