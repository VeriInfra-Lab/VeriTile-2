# `t06-ring-nontma-002` — K14 `kernel_ring_reduce_non_tma` Forced on `sm_90`

Protocol-1 distributed GPU batch superseding `t06-ring-nontma-001` for Issue `#2533` (judgement `7910214583`; original Issue `#2495`, owner list 63 item 7),
covering row **K14** (`RS:639`, `kernel_ring_reduce_non_tma`) in
[TargetLedger.md](../../../../documents/TargetLedger.md#1-triton-distributed-tutorials-0108).
Measurements are pending; only a judged GPU result bundle at the merged request
commit supplies empirical evidence. Identical to `t06-ring-nontma-001` except per-test `timeout_s: 900` (batch `timeout_s: 1800`) because at `300 s` repeat 10 of `boundary` reached the cumulative per-test deadline after ~30 s per launch × 10. `t06-ring-nontma-001` is left untouched.

## Why K14 Is Forced Directly on `sm_90`

In [reduce_scatter_final.py](../../../../bench/dist/tutorials/T06/reduce_scatter_final.py)
(unmodified excerpt of `ByteDance-Seed/Triton-distributed@7908e4ea`
`python/triton_dist/kernels/nvidia/reduce_scatter.py:638-790`), `ring_reduce`
dispatches on `has_tma()`:

- On H800 (`sm_90`), `has_tma()` is `True`, so calling `ring_reduce` always
  executes K13 (`kernel_ring_reduce_tma`), leaving K14
  (`kernel_ring_reduce_non_tma`) without a GPU run.
- [harness.py](harness.py) stages the 2-rank intra-node scatter on the Tutorial
  06 repaired host
  ([06-inter-node-reduce-scatter-fixed.py](../../../../bench/dist/tutorials/T06/06-inter-node-reduce-scatter-fixed.py))
  and calls `ring_reduce_non_tma(..., num_sms=16)` directly (`RS:713` /
  [reduce_scatter_final.py](../../../../bench/dist/tutorials/T06/reduce_scatter_final.py)#L76).

## Coverage Class, Platform, Exclusive Pair, and Timeout

- **Coverage class:** `single_node` on two H800 (`sm_90`) GPUs (`gpus=2`,
  `nodes=1`, `env="triton-dist"` at pinned Triton-distributed commit
  `7908e4ea9010bb2238f9f05b28c904fd4b71c60a`, `launcher="triton-dist"`),
  `supersedes: "t06-ring-nontma-001"`.
- **Exclusive pair: no, no timing** (`<1 GiB` per GPU; may run on a partially
  occupied NVLink pair per owner list 63 item 5).
- **Repeats and grid:** 2 ranks, **10 fresh repeats** per test, `num_sms = 16`,
  `num_warps = 32`, `BLOCK_SIZE = 32 * 32 * 8 * 4 = 32,768`.
- **Timeout:** per-test `timeout_s: 900`, batch `timeout_s: 1800`.
- **DL-03 and A8 enforcement:** [judge.py](judge.py) enforces
  `platform_facts.require_platform` (DL-03 platform record validation, H800
  `sm_90` and software version checks) and `platform_facts.a8_link_failures`
  (A8 `cudaDevP2PAttrNativeAtomicSupported` on both `0->1` and `1->0` links).

## Pinned Source Files and Installed Modules (SHA-256)

[harness.py](harness.py) imports every `triton_dist` module via
`importlib.import_module` and verifies every SHA-256 digest below through
`verify_pinned_module` / `verify_pinned_file` before any attribute lookup or
kernel launch:

| File / module | Role | Pinned SHA-256 |
| --- | --- | --- |
| [06-inter-node-reduce-scatter-fixed.py](../../../../bench/dist/tutorials/T06/06-inter-node-reduce-scatter-fixed.py) | Repaired T06 host (`create_reduce_scater_2d_ctx`, `intra_node_scatter`) | `9231acae376314d08fcff940ed69b5bc46d492ebdc008d41068db5a3d85fac01` |
| [reduce_scatter_final.py](../../../../bench/dist/tutorials/T06/reduce_scatter_final.py) | Vendored excerpt of `kernel_ring_reduce_non_tma` and `ring_reduce_non_tma` | `495d4abe6df9a3e07e79ec7a1f4649ef6a473fc548f271c35f590194634a069c` |
| `triton_dist/utils.py` | Installed `7908e4ea` runtime module | `d2b8db838d277ad29c0c6634300e856570899f91481a7f0974630a40e54d85ba` |
| `triton_dist/kernels/nvidia/common_ops.py` | Installed `7908e4ea` barrier helper (`BarrierAllContext`, `barrier_all_on_stream`) | `a75b45bc36093bdb477259c160fd2845bf7b128c6c05ac1f16357ccd35307979` |
| `triton_dist/kernels/nvidia/reduce_scatter.py` | Installed `7908e4ea` K14 implementation (`ring_reduce_non_tma`, `kernel_ring_reduce_non_tma`) | `3704556b50fe5341945b02b1ff28735fdea13e15f08c53f45d647ae9b89ee423` |

## Tests, Shapes, and Guard Region

`kernel_ring_reduce_non_tma` flattens the per-rank output `[M_per_rank, N]` to
`elems_per_rank = M_per_rank * N` and loops `for n in range(pid, num_blocks, 16)`
with `BLOCK_SIZE = 32,768` and `num_blocks = cdiv(elems_per_rank, 32768)`.

| Test ID | Shape `[M, N]` | `elems_per_rank` | Blocks (`num_sms = 16`) | Tail masking (`BLOCK_SIZE = 32,768`) | Guard region | Repeats |
| --- | --- | --- | --- | --- | --- | --- |
| `t06_ring_nontma/normal` | `[576, 2048]` (`M_per_rank = 288`) | `589,824` (`18 * 32,768`) | `18` (all 16 SMs active; SMs 0–1 run 2 iterations) | `0` masked tail lanes | `32,768` BF16 elems (`992.0` / `0x4478`) | `10` |
| `t06_ring_nontma/boundary` | `[526, 2050]` (`M_per_rank = 263`) | `539,150` (`16 * 32,768 + 14,862`) | `17` (all 16 SMs active; SM 0 runs masked final block `n = 16`) | `14,862` active + `17,906` masked tail lanes | `32,768` BF16 elems (`992.0` / `0x4478`) | `10` |

### Guard-Region Probe

1. [harness.py](harness.py) allocates one contiguous 1D BF16 backing buffer of
   length `elems_per_rank + 32,768`.
2. The leading `elems_per_rank` elements are initialized with the unfilled
   output sentinel (`0x7fcd`) and reshaped as the contiguous `[M_per_rank, N]`
   view `out_view` passed to `ring_reduce_non_tma`.
3. The trailing `32,768` elements (one full `BLOCK_SIZE`) lie immediately after
   `out_view` in device memory and are filled with the guard canary `992.0`
   (`0x4478`, distinct from `0.0`, every valid sum in `[-194, +194]`, and the
   `0x7fcd` sentinel).
4. After `ring_reduce_non_tma` completes and synchronizes, both `output` and
   `guard` (plus `topology`) are copied out. [judge.py](judge.py) checks every
   guard element bit-for-bit against `0x4478` and fails with explicit class
   `guard_overwritten` if even one element changes (or `sentinel` if unfilled).

## Exact BF16 Sum Reference

- Each rank expands the pinned `int8` band tensor `x_band` (`[2, 32, N]`,
  values in `[-90, 90]`) to `[M, N]` by adding a deterministic per-band
  rank-dependent shift `((band_idx * 3 + rank * 5) % 15) - 7` in `[-7, +7]`.
  Every rank element lies in `[-97, +97]` and every 2-rank sum lies in
  `[-194, +194]`, which is representable bit-for-bit in BF16 with zero rounding.
- [judge.py](judge.py) uses only the Python standard library (no PyTorch or
  NumPy on the development side) to compute the exact BF16 sum for every output
  element and enforces:
  1. Exact byte equality (`gpu.data == ref.data`) on `output` and `topology`.
  2. Unfilled sentinel rejection (`0x7fcd` / `0x80000000`).
  3. Complete guard-region integrity (`guard_overwritten` on any modified cell).
  4. Full 10 repeats (`short_repeats` fails) and repeat bit-identity across all
     10 repeats (`flaky` fails).
  5. DL-03 platform record and A8 native P2P atomic checks.

## Pre-Run Predictions

Predicted outcomes (stated before any GPU run):

- **`t06_ring_nontma/normal`:** **`pass`** — exact BF16 sums on all `288 x 2048` output elements per rank, all `32,768` trailing guard elements unchanged (`0x4478`), and `10/10` bit-identical repeats. Reason: `18` full `BLOCK_SIZE = 32,768` blocks cover `elems_per_rank = 589,824` exactly, and the Tutorial 06 repaired host synchronizes `intra_node_scatter` via `barrier_all_on_stream` before launching `ring_reduce_non_tma` (`RS:639` / `reduce_scatter_final.py:76`).
- **`t06_ring_nontma/boundary`:** **`pass`** — exact BF16 sums on all `263 x 2050` output elements per rank, all `32,768` trailing guard elements unchanged (`0x4478`), and `10/10` bit-identical repeats. Reason: K14's load/store mask `BLOCK_SIZE * n + i < elems_per_rank` (`RS:639`, `kernel_ring_reduce_non_tma`) keeps the `17,906` masked tail lanes of block `n = 16` from writing past `elems_per_rank = 539,150` into the adjacent guard region.

## What a Pass Does and Does Not Show

- **What a pass shows:** functional execution of K14
  (`kernel_ring_reduce_non_tma`) forced directly on `sm_90` with `num_sms = 16`
  over 10 fresh 2-rank repeats on both an exact-multiple shape (`18` blocks)
  and a masked-tail boundary shape (`16` full blocks + `1` masked tail block),
  producing exact BF16 sums and leaving all `32,768` trailing guard elements
  unchanged.
- **What a pass does NOT show:**
  1. No proof of race freedom or hardware memory ordering beyond the schedules
     observed on this NVLink pair.
  2. No multi-node or RDMA/IBGDA coverage (`nodes = 1`).
  3. No general floating-point rounding or accuracy claim (exact integer BF16
     sums only).

## Offline Judging and Self-Test

```sh
python3 -B -m unittest discover -s experiments/interp_gpu/batches/t06-ring-nontma-002 -p 'test_*.py' -v
PYTHONPATH=scripts python3 experiments/interp_gpu/batches/t06-ring-nontma-002/judge.py \
    <bundle-dir> --request-commit <40-hex>
```

See [GpuExchangeProtocol.md](../../../../documents/GpuExchangeProtocol.md) for
protocol-1 execution and DL-03 platform evidence rules, and
[T06 REPORT.md](../../../../bench/dist/tutorials/T06/REPORT.md) for the K12–K14
analysis.
