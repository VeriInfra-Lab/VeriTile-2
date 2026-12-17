# `t04-fp8-001` — Tutorial 04 FP8 Mode (Original & Repaired) with K8 Row-Bound Guard Check

Protocol-1 distributed GPU batch for Issue `#1965` (owner list 40 item 16).
Measurements are pending; only a GPU result bundle at the merged request commit
supplies empirical evidence. No existing GPU batch is modified.

## Coverage Class, Platform, and Timeout

- **Coverage class:** `single_node` on one idle NVLink pair of two H800 GPUs
  (`sm_90`, `gpus=2`, `nodes=1`, `env="triton-dist"` at pinned Triton-distributed
  commit `7908e4ea9010bb2238f9f05b28c904fd4b71c60a`), `supersedes: null`.
- **Repeats and rounds:** 2 ranks, **3 fresh repeats** per test, and **3
  double-buffered dispatch/combine rounds** per repeat (with `ONLINE_QUANT_FP8=True`).
- **Per-launch timeout:** every test carries an explicit `timeout_s: 300` (batch
  wall ceiling `timeout_s: 600`). Under `scripts/gpurun/dist.py`, a launch that
  exceeds its timeout is terminated (launcher process group and descendants) and
  recorded as `status: "timeout"` (`verdict: "mismatch"`, `classes: ["liveness"]`)
  rather than waited on indefinitely.
- **DL-03 platform record check:** `judge.py` enforces `require_platform` on
  every result bundle (rejecting missing or inconsistent DL-03 platform records
  and missing H800 `sm_90` / software version evidence with exit code `2`).

## Pinned Source Files (SHA-256)

[harness.py](harness.py) verifies every SHA-256 digest below before loading or
launching kernels:

| File / module | Role | Pinned SHA-256 |
| --- | --- | --- |
| [04-deepseek-infer-all2all.py](../../../../bench/dist/tutorials/T04/04-deepseek-infer-all2all.py) | Pinned T04 original (control) | `8b644b8256ff5c669c6b30d56b21f6eed6edab424fd28ea0b7a67d725ccd2b6e` |
| [04-deepseek-infer-all2all-fixed.py](../../../../bench/dist/tutorials/T04/04-deepseek-infer-all2all-fixed.py) | Repaired T04 variant (`__syncthreads` / `quiet` in K6; row bound `off_m[:, None] < m` in K8 `scale_mask`) | `6fee72d650122a7c89fa30001a29754eeb40101512c12908ee3eaadc605fb1bc` |
| `triton_dist/utils.py` | Installed `7908e4ea` runtime module | `d2b8db838d277ad29c0c6634300e856570899f91481a7f0974630a40e54d85ba` |

## Comparison Rule (Exact Bit-for-Bit, No Floating-Point Accuracy Claim)

Floating-point rounding and accuracy belong to `#1677–#1691`; this batch makes
**no floating-point accuracy claim** and uses **no tolerance band**.

- **Input construction:** each test takes pinned `int8` `token_codes` in `[1, 15]`
  and maps them deterministically to exact FP8-representable `bfloat16` tokens
  with `N = 512` (`FP8_GSIZE = 128`, `NUM_GROUPS = 4`, matching `UNROLL_FACTOR = 4`
  in K6/K8/K9):
  - Per-group scale for `(rank, token_row, group)` is
    `scale = GROUP_SCALES[(rank + token_row + group) % 4]` from
    `{0.125, 0.25, 0.5, 1.0}` (exact powers of two).
  - Column `0` of every 128-element group is anchored to `±448.0 * scale`
    (`±56.0, ±112.0, ±224.0, ±448.0`), so the group max-abs is always
    `448.0 * scale` and `float32(448.0 * scale) * float32(1 / 448.0) == scale`
    exactly in IEEE-754 binary32.
  - Columns `1..127` of each group hold `±code * scale` with `code` in `1..15`,
    so every quotient `val / scale` is an exact finite `float8_e4m3fn` integer
    (`±448` or `±1..±15`) and dequantization `(q.float() * scale).bfloat16()`
    reproduces the input bit-for-bit.
- **PyTorch reference and exact check:** inside each rank, [harness.py](harness.py)
  computes its own PyTorch `torch.float8_e4m3fn` quantize -> dispatch transfer ->
  dequantize -> combine transfer reference (`pytorch_ref`) without calling any
  Triton kernel from T04. [judge.py](judge.py) enforces **exact byte equality**
  (`gpu.data == ref.data`) for:
  - `combined` (distributed K6 dispatch with `ONLINE_QUANT_FP8=True` -> K9
    `_dequant_kernel` -> K6 combine) against both `pytorch_ref` from the same
    repeat and the offline exact reference;
  - `quant_dequant` (K8 `_quant_kernel` -> K9 `_dequant_kernel`) against both
    `pytorch_ref` and the offline exact reference;
  - `pytorch_ref`, `quant_scales`, `gather_index`, `dispatch_splits`, and
    `topology` against their exact offline references;
  - repeat bit-identity (`len(distinct) == 1`) across all 3 repeats.

## K8 Guard-Region Check (`quant_host_stores_past_out_scale`)

To test whether K8 (`_quant_kernel`) writes past its `m`-row `out_scale`
allocation when `m % 16 != 0`:

1. [harness.py](harness.py) allocates one contiguous float32 backing tensor
   `scale_backing` of shape `[m + 16, 4]` filled with non-zero sentinel `999.0`
   (`0x4479c000`), passes the leading contiguous `m`-row view
   `scale_backing[:m]` as `out_scale` to `mod._quant_kernel[(cdiv(m, 16),)]`,
   and copies the trailing 16 guard rows `scale_backing[m:]` to output
   `quant_scale_guard`.
2. **Strict check on `fixed` (and `original/normal`):** [judge.py](judge.py)
   requires every element of `quant_scale_guard` to equal `999.0` (`0x4479c000`)
   bit-for-bit. Any changed element fails the test with mismatch class
   `guard_overwritten` (and sets `repaired_passed: false` on `fixed/*`).
3. **Control recording on `original/boundary` (`m = 18`):** at `m = 18`
   (`m % 16 == 2 != 0`), `cdiv(18, 16) = 2` CTAs run and the pinned original
   K8's `scale_mask` (T04:357, lacking `off_m[:, None] < m`) stores `0.0` to
   rows `18..31` (14 tail rows = guard rows `0..13`, starting at linear index
   `out_scale[18 * 4] = out_scale[72]`, matching Lean theorem
   `quant_host_stores_past_out_scale`). Because `guard_rows = 16 > 14`, all
   stores past the `m`-row view remain inside `scale_backing`, so the control
   run completes cleanly without heap corruption and [judge.py](judge.py)
   records the exact guard observation (`changed_elements`, `changed_rows`,
   `first_changed_out_scale_index`, `overwritten_all_zero`, and `observation`).

## Tests and Predicted Verdicts

| Test ID | Source file | Geometry (`ONLINE_QUANT_FP8=True`) | Guard region (`16 x 4` tail) | Predicted verdict | Ledger / Lean reference |
| --- | --- | --- | --- | --- | --- |
| `t04_fp8/fixed/normal` | `04-deepseek-infer-all2all-fixed.py` | `M=8, topk=2 -> m=16` (`m % 16 == 0`), `N=512, G=4, rounds=3` | Must be unchanged (`999.0`) | `pass` | TargetLedger K8 (`quant_fixed_launch_final_memory`, `quant_fixed_host_launch_final_memory`, `quant_fixed_launch_sound`) |
| `t04_fp8/fixed/boundary` | `04-deepseek-infer-all2all-fixed.py` | `M=9, topk=2 -> m=18` (`m % 16 == 2`), `N=512, G=4, rounds=3` | Must be unchanged (`999.0`) | `pass` | TargetLedger K8 (`T04:360-361` `off_m[:, None] < m` row bound in `scale_mask`; `quant_fixed_host_launch_final_memory`) |
| `t04_fp8/original/normal` | `04-deepseek-infer-all2all.py` (control) | `M=8, topk=2 -> m=16` (`m % 16 == 0`), `N=512, G=4, rounds=3` | Unchanged (`m % 16 == 0`, 0 tail rows) | `pass` or K6 race mismatch | Pinned T04 original control; K6 lacks entry `__syncthreads()`, `quiet()`, and exit `__syncthreads()` |
| `t04_fp8/original/boundary` | `04-deepseek-infer-all2all.py` (control) | `M=9, topk=2 -> m=18` (`m % 16 == 2`), `N=512, G=4, rounds=3` | Records overwrite of rows `0..13` (`out_scale[72..127]`) to `0.0` | `mismatch` (`guard_overwritten`, `overwritten_as_modeled`) | Finding F04 (`quant_host_stores_past_out_scale`, `quant_pinned_launch_clobbers_oob`) |

## What a Pass Does and Does Not Show

- **What a pass on `t04_fp8/fixed/*` shows:**
  1. Functional end-to-end FP8 round-trip agreement (`all_to_all_kernel` with
     `ONLINE_QUANT_FP8=True` -> `_dequant_kernel` -> combine, and
     `_quant_kernel` -> `_dequant_kernel`) against both the harness's PyTorch
     `float8_e4m3fn` reference and the exact offline reference on one NVLink
     pair of H800 GPUs across 3 repeats of 3 rounds each.
  2. Guard-region integrity immediately after the `m`-row `out_scale` view for
     repaired K8 at both `m = 16` (`m % 16 == 0`) and `m = 18` (`m % 16 != 0`).
- **What a pass does NOT show:**
  1. **No race-freedom claim:** passing, bit-identical repeats on one NVLink
     pair exercise only the schedules realized on that hardware and do not prove
     absence of data races or discharge distributed synchronization obligations
     (for instance, in `ONLINE_QUANT_FP8=True`, K6 issues `putmem_signal_nbi_block`
     before `fence()`/`quiet()`).
  2. **No multi-node claim:** all 4 tests run on a single host over one NVLink
     pair (`nodes=1`), not across physical nodes or RDMA/IBGDA links.
  3. **No floating-point accuracy claim:** inputs are specifically restricted to
     exact FP8-representable values with exact power-of-two group scales so
     round-trip checking is bit-exact; general floating-point rounding and
     accuracy are outside this batch (`#1677–#1691`).

## Offline Judging and Self-Test

```sh
python3 -B -m unittest discover -s experiments/interp_gpu/batches/t04-fp8-001 -v
PYTHONPATH=scripts python3 experiments/interp_gpu/batches/t04-fp8-001/judge.py \
    <bundle-dir> --request-commit <40-hex>
```

See [GpuExchangeProtocol.md](../../../../documents/GpuExchangeProtocol.md) for
protocol-1 execution and DL-03 platform evidence rules, and
[T04 REPORT.md](../../../../bench/dist/tutorials/T04/REPORT.md) for the K6–K9
findings and proofs.
