# `moe-reduce-002` — D5 (`moe_reduce_ar`) K-Tail Masked Loads Without `other=`

Protocol-1 single-node distributed GPU batch for Issue `#2085` (candidate from `#2073`;
Refs `#1517`, `moe-reduce-001`). Measurements are pending; only a GPU result bundle
at the merged request commit supplies empirical evidence. No existing GPU batch
(including `moe-reduce-001`) is modified.

## Purpose and Interpretation Boundary

In both the pinned original [moe_reduce_ar.py](../../../../bench/dist/moe/moe_reduce_ar/moe_reduce_ar.py)
and pinned repaired [moe_reduce_ar_fixed.py](../../../../bench/dist/moe/moe_reduce_ar/moe_reduce_ar_fixed.py),
`get_auto_triton_config` sets `BLOCK_SIZE_K = 64` (line 209) and the nonpersistent
grouped-GEMM producer `moe_gather_ar_grouped_gemm_kernel` (`persistent=False`,
lines 381–388) performs masked K-loop loads without `other=0.0`:

```python
a = tl.load(a_ptrs, mask=token_mask[:, None] & (offs_k[None, :] < K - k * BLOCK_SIZE_K))
b = tl.load(b_ptrs, mask=(offs_k[:, None] < K - k * BLOCK_SIZE_K))
```

In Lean ([CompiledGemmProducer.lean](../../../../bench/dist/moe/moe_reduce_ar/Proofs/CompiledGemmProducer.lean),
[CompiledGemmLaunch.lean](../../../../bench/dist/moe/moe_reduce_ar/Proofs/CompiledGemmLaunch.lean)),
`compiledGemm_implements_all` assumes `BLOCK_SIZE_K | K`, and the negative control
`compiledGemm_kTail_corrupts_output` shows that non-zero undefined masked-off K-tail
lanes alter `symm_output_buffer` when `¬ (BLOCK_SIZE_K | K)`.

This batch empirically observes whether D5 (`original` and `fixed`) matches an
independent pure-Python zero-filled K-tail reference on one idle NVLink pair of
two H800 GPUs (`sm_90`, `gpus=2`, `nodes=1`, `env="triton-dist"` at pinned commit
`7908e4ea9010bb2238f9f05b28c904fd4b71c60a`):

- **`observed_inconsistent`**: a variant's `K = 64` control passes cleanly
  (`observed_consistent`) and at least one of its `K % 64 != 0` cases differs
  from the exact zero-filled K-tail reference.
- **`observed_consistent`**: every `K = 64` control and every `K % 64 != 0` case
  passes cleanly and matches the exact zero-filled K-tail reference bit-for-bit
  across all 3 repeats and both ranks.
- **`unavailable`**: GPU/runtime unavailable (`skipped_env`), platform/A8/
  `launch_mode`/sentinel/error failure, or a `K = 64` control fails to match
  cleanly (with no variant showing clean control + K-tail inconsistency).

Empirical GPU observations on one H800 / Triton build never define semantics and
never discharge the Lean `BLOCK_SIZE_K | K` precondition across other compiler
builds, schedules, or hardware.

## Pinned Source Files (SHA-256)

[harness.py](harness.py) imports every installed `triton_dist` module via
`importlib.import_module` and verifies every pinned file and installed runtime
module by exact SHA-256 through `verify_pinned_file` / `verify_pinned_module`
before any attribute lookup or kernel launch:

| File / module | Role | Pinned SHA-256 |
| --- | --- | --- |
| [moe_reduce_ar.py](../../../../bench/dist/moe/moe_reduce_ar/moe_reduce_ar.py) | D5 original (`7908e4ea`) | `eb6db5e0dde75a6aa4fa90c838c392bc7ee6828382869144570d54558c5bb488` |
| [moe_reduce_ar_fixed.py](../../../../bench/dist/moe/moe_reduce_ar/moe_reduce_ar_fixed.py) | D5 repaired (`7908e4ea` + `acq_rel` + grid barrier) | `503ebdbe02cde28dd06a8b1cd4673717694dd7df09e3aea07839b499e2772a79` |
| `triton_dist/utils.py` | Installed `7908e4ea` runtime | `d2b8db838d277ad29c0c6634300e856570899f91481a7f0974630a40e54d85ba` |
| `triton_dist/kernels/nvidia/common_ops.py` | Installed `7908e4ea` runtime | `a75b45bc36093bdb477259c160fd2845bf7b128c6c05ac1f16357ccd35307979` |
| `triton_dist/kernels/nvidia/moe_utils.py` | Installed `7908e4ea` runtime | `889221ccb732ea9e34992cc65aabe28251f3cec0c8eb46d8023291b9652d450d` |

## Exact Integer BF16 Inputs (Zero Rounding Ambiguity)

Every test uses deterministic exact `{-1.0, +1.0}` BF16 values constructed from
pinned `{0, 1}` `int8` codes (`x_codes`, `w_codes`) and `expert_weight = 1.0`:

- `k in [0, 8)` and `k in [64, K)`: `2 * code - 1` in `{-1.0, +1.0}` (varying per
  rank, token, slot, expert, and logical column).
- `k in [8, 48)`: `x = +1.0`, `w = +1.0` (40 lanes contributing `+40`).
- `k in [48, 64)`: `x = -1.0`, `w = +1.0` (16 lanes contributing `-16`).

Over `k in [0, 64)`, every dot product is an exact integer in `[16, 32]`; across
`K in {64, 65, 72}`, every per-slot GEMM result (`[8, 40]`), local top-k sum
(`topk = 2`, `[16, 80]`), and 2-rank allreduce output (`[32, 160]`) is an exact
integer in `[-256, 256]`, which is representable bit-for-bit in `bfloat16` with
zero rounding ambiguity. Every lane in `[0, K)` is non-zero (`±1.0`), and lanes
`[8, 64)` carry a net `+24` constructive bias per slot so stale `k = 0` lane reuse
in `k = 1` produces a deterministic non-zero shift (`+96` in the 2-rank sum for
`K = 72`).

## Tests and Geometries

All 6 tests run under protocol 1 on one idle NVLink pair (`sm_90`, `gpus=2`,
`nodes=1`, `env="triton-dist"`, `repeats=3`, `rounds=2`, `timeout_s=300` per test,
`timeout_s=600` batch) with `ntokens=32`, `topk=2` (`M=64`), `num_experts=4`,
`N=512`, `n_chunks=2`, `persistent=False`. At `ntokens=32` and `N_per_chunk=256`,
`reduce_topk_allreduce_kernel` selects `block_size_m=32` and `block_size_n=256`
(1 local-reduction tile on CTA 0), isolating K-tail masked-load behavior cleanly
on both `original` and `fixed`.

| Test ID | Variant | Role | `K` | `K % 64` | Row alignment (`A`) | Masked-off K-tail lanes |
| --- | --- | --- | --- | --- | --- | --- |
| `d5/original/control_k64` | `original` | `control` | `64` | `0` | 128 B (16 B aligned) | `0` |
| `d5/original/ktail_k72` | `original` | `ktail` | `72` | `8` | 144 B (16 B aligned) | `56` |
| `d5/original/ktail_k65` | `original` | `ktail` | `65` | `1` | 130 B (2 B aligned) | `63` |
| `d5/fixed/control_k64` | `fixed` | `control` | `64` | `0` | 128 B (16 B aligned) | `0` |
| `d5/fixed/ktail_k72` | `fixed` | `ktail` | `72` | `8` | 144 B (16 B aligned) | `56` |
| `d5/fixed/ktail_k65` | `fixed` | `ktail` | `65` | `1` | 130 B (2 B aligned) | `63` |

## Predicted Verdicts (Written Before the Run)

| Test | Predicted verdict | Expected judge exit |
| --- | --- | --- |
| `d5/original/control_k64`, `d5/fixed/control_k64` | `observed_consistent` (bit-exact against the zero-filled reference) | `0` |
| `d5/original/ktail_k72`, `d5/fixed/ktail_k72`, `d5/original/ktail_k65`, `d5/fixed/ktail_k65` | Not determined by anything read: `observed_consistent` is likely, because Triton often yields zeros for masked lanes; `observed_inconsistent` is possible if masked-off K-tail lanes read non-zero values | `0` if `observed_consistent`; `1` if `observed_inconsistent` |
| Overall batch | `observed_consistent` (judge exit `0`) is likely; `observed_inconsistent` (judge exit `1`) would make the `#2073` candidate a `#1709` finding. `unavailable` is not predicted. | `0` (likely) / `1` (if inconsistent) |

## Offline Judging and CPU Self-Test

```sh
python3 -B -m unittest discover -s experiments/interp_gpu/batches/moe-reduce-002 -p 'test_*.py' -v
PYTHONPATH=scripts python3 experiments/interp_gpu/batches/moe-reduce-002/judge.py \
    <bundle-dir> --request-commit <40-hex>
```

See [GpuExchangeProtocol.md](../../../../documents/GpuExchangeProtocol.md) for
protocol-1 execution, DL-03 platform evidence, and A8 judging rules, and
[D5 REPORT.md](../../../../bench/dist/moe/moe_reduce_ar/REPORT.md) for the D5
source inventory and proofs.
