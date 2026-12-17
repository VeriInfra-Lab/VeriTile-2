# `t08-producer-fixed-001` — Tutorial 08 Producer-Only Repaired File on Its Own

Protocol-1 distributed GPU batch for Issue `#1966` (owner list 40 item 16).
Measurements are pending; only a GPU result bundle at the merged request commit
supplies empirical evidence. Existing GPU batches (including
[`tutorials-repaired-001`](../tutorials-repaired-001/README.md),
[`tutorial-04-08`](../tutorial-04-08/batch.json), and
[`t08-path-001`](../t08-path-001/batch.json)) are left unmodified.

## Purpose and cases included

[`tutorials-repaired-001`](../tutorials-repaired-001/README.md) tested the full
repaired Tutorial 08 files (`08-overlapping-gemm-reduce-scatter-fixed.py` +
`reduce_scatter_mesh_fixed.py`, and the repaired K19 producer paired with
[`ring_reduce_scatter_repaired.py`](../../../../bench/dist/tutorials/T08/ring_reduce_scatter_repaired.py),
which is **our own newly written single-CTA fused ring, not the upstream form**),
but did not run the intermediate producer-only repaired file on its own.

This batch runs all 4 tests under protocol 1 on **one NVLink pair** (`sm_90`,
`gpus=2`, `nodes=1`, `env="triton-dist"` at pinned commit `7908e4ea`), with
`ranks=2`, `launcher="triton-dist"`, `repeats=3` fresh 2-rank launches per test,
and an explicit **per-test timeout** `timeout_s=240` (overriding the batch-level
default per-test timeout `timeout_s=600`, since `timeout_s` bounds all repeats of
a single test per [`GpuExchangeProtocol.md`](../../../../documents/GpuExchangeProtocol.md))
so a hang is killed by `gpurun` and recorded as `status="timeout"` (`liveness`)
rather than waited on:

| Test ID | Source file run | Geometry & inputs | Timeout / repeats |
| --- | --- | --- | --- |
| `t08/producer_fixed/normal` | [`08-overlapping-gemm-reduce-scatter-producer-fixed.py`](../../../../bench/dist/tutorials/T08/08-overlapping-gemm-reduce-scatter-producer-fixed.py) | `M=256, N=512, K_local=64`, `BLOCK_M=128, BLOCK_N=256, BLOCK_K=64`, `normal` BF16 seeds `8110/8120` | `240 s` / 3 |
| `t08/producer_fixed/boundary` | [`08-overlapping-gemm-reduce-scatter-producer-fixed.py`](../../../../bench/dist/tutorials/T08/08-overlapping-gemm-reduce-scatter-producer-fixed.py) | `M=256, N=512, K_local=72` (non-multiple of `BLOCK_K=64`), `boundary` BF16 seeds `8111/8121` | `240 s` / 3 |
| `t08/original/normal` | [`08-overlapping-gemm-reduce-scatter.py`](../../../../bench/dist/tutorials/T08/08-overlapping-gemm-reduce-scatter.py) (control) | Exact same `M=256, N=512, K_local=64` and `normal` inputs as `t08/producer_fixed/normal` | `240 s` / 3 |
| `t08/original/boundary` | [`08-overlapping-gemm-reduce-scatter.py`](../../../../bench/dist/tutorials/T08/08-overlapping-gemm-reduce-scatter.py) (control) | Exact same `M=256, N=512, K_local=72` and `boundary` inputs as `t08/producer_fixed/boundary` | `240 s` / 3 |

The `M=256, N=512, BLOCK_M=128, BLOCK_N=256` geometry gives `M_per_rank=128`
(`tiled_m_size=1`) and `tiled_n=2`, so **two producer CTAs** update each rank
chunk's `workspace` last-arriver counter (`val == 0` vs `val == 1`)—the exact
K19 multi-CTA boundary where `producer-fixed.py` changes `tl.atomic_add` from
`sem="release"` to `sem="acq_rel"`.

## Predicted Verdicts & References

| Test ID | Predicted verdict | Lean / ledger references & caveats |
| --- | --- | --- |
| `t08/producer_fixed/normal` | **`pass`** | [`TargetLedger.md`](../../../../documents/TargetLedger.md) **K19** row (repaired `sem="acq_rel"` last-arriver counter at [`08-overlapping-gemm-reduce-scatter-producer-fixed.py`](../../../../bench/dist/tutorials/T08/08-overlapping-gemm-reduce-scatter-producer-fixed.py) line 279; single-call cleared-flag scope, owner Q6(a), [`T08/REPORT.md`](../../../../bench/dist/tutorials/T08/REPORT.md)) and **K13** / **K21** consumer rows for the unmodified upstream `reduce_scatter_for_each_node` consumer path (`nnodes=1`, `has_fullmesh_nvlink()=True`, `kernel_ring_reduce_tma` K13). A `pass` on hardware does **not** discharge the open upstream consumer W1/E-TD17 host-driver wait (`RS:566–579`) or peer-memory DMA visibility edge (`RS:573–579` → `RS:608` → `RS:612`), nor prove race freedom. |
| `t08/producer_fixed/boundary` | **`pass`** | Same **K19** (repaired `acq_rel` counter at `08-overlapping-gemm-reduce-scatter-producer-fixed.py:279`) and **K13** / **K21** consumer rows in [`TargetLedger.md`](../../../../documents/TargetLedger.md) and [`T08/REPORT.md`](../../../../bench/dist/tutorials/T08/REPORT.md) for the unmodified upstream `reduce_scatter_for_each_node` consumer path (`nnodes=1`, `has_fullmesh_nvlink()=True`), exercising `K_local=72` (non-multiple of `BLOCK_K=64`) and `boundary` BF16 inputs. Same W1/DMA and race-freedom caveats apply. |
| `t08/original/normal` | **`pass`** (as in [`tutorial-04-08`](../tutorial-04-08/batch.json), `#1865`) | [`TargetLedger.md`](../../../../documents/TargetLedger.md) **K19** row (`undocumented reliance`, release-only counter `tl.atomic_add` at `T08:277–280` with `sem="release"` at `T08:279` in [`08-overlapping-gemm-reduce-scatter.py`](../../../../bench/dist/tutorials/T08/08-overlapping-gemm-reduce-scatter.py)) and **K13** / **K21** consumer rows (`reduce_scatter_for_each_node`, `nnodes=1`, `has_fullmesh_nvlink()=True`). Explicitly: a `pass` on hardware does **not** discharge the K19 `undocumented reliance` or W1/DMA consumer gaps (`sm_90` L2/NVLink ordering commonly masks both). |
| `t08/original/boundary` | **`pass`** (as in [`tutorial-04-08`](../tutorial-04-08/batch.json), `#1865`) | Same **K19** (`undocumented reliance`, release-only counter `tl.atomic_add` at `T08:277–280`, `sem="release"` at `T08:279`) and **K13** / **K21** consumer rows in [`TargetLedger.md`](../../../../documents/TargetLedger.md) and [`T08/REPORT.md`](../../../../bench/dist/tutorials/T08/REPORT.md) on `K_local=72` (`boundary` BF16 inputs). Explicitly: a `pass` on hardware does **not** discharge the K19 `undocumented reliance` or W1/DMA consumer gaps. |

## Consumer path executed by `producer-fixed.py`

[`08-overlapping-gemm-reduce-scatter-producer-fixed.py`](../../../../bench/dist/tutorials/T08/08-overlapping-gemm-reduce-scatter-producer-fixed.py)
changes only one line of the K19 producer (`sem="release"` → `sem="acq_rel"` at
line 279) and **keeps the unmodified upstream consumer** imported from
`triton_dist.kernels.nvidia.reduce_scatter` (`create_reduce_scater_2d_ctx`,
`reduce_scatter_2d_op`). It does **not** import
[`reduce_scatter_mesh_fixed.py`](../../../../bench/dist/tutorials/T08/reduce_scatter_mesh_fixed.py)
or
[`ring_reduce_scatter_repaired.py`](../../../../bench/dist/tutorials/T08/ring_reduce_scatter_repaired.py)
(**our own newly written single-CTA fused ring, not the upstream form**). The
harness verifies at runtime that both loaded modules bind the exact SHA-256-pinned
upstream `triton_dist.kernels.nvidia.reduce_scatter` functions.

Inside upstream `reduce_scatter_2d_op` → `reduce_scatter_multi_node` (`RS:807`),
dispatch branches on `has_fullmesh_nvlink()`:

- On **one NVLink pair of two H800 GPUs (`nnodes=1`, `ranks=2`, `local_world_size=2`)**,
  `has_fullmesh_nvlink()` is `True`, so both `producer_fixed` and `original` enter
  the **upstream full-mesh path** `reduce_scatter_for_each_node` (`RS:583–636`)
  with `nnodes=1`:
  1. `intra_node_scatter` (`RS:550–580`) waits on `scatter_signal_buf` with
     upstream host-driver `_wait_eq_cuda` (`cuStreamWaitValue64`, W1/E-TD17 —
     not `wait_for_gemm_shard` device acquire) and submits `cudaMemcpyAsync` peer
     DMA (`RS:573–579`).
  2. `nvshmem_barrier_all_on_stream` (`RS:608`) precedes `ring_reduce` (`RS:612`),
     which on `sm_90` (`has_tma() == True`) launches `kernel_ring_reduce_tma` (K13)
     writing directly to `output` (`nnodes == 1`).
  3. Because `nnodes == 1`, the `if nnodes > 1:` inter-node P2P branch (`RS:616–631`)
     and the second-stage inter-node barrier/reduction (`RS:815–819`) are skipped.
  4. `ctx.reset_barriers()` (`RS:830` / `RS:105–106`) clears the local signal words.
- If `has_fullmesh_nvlink()` were `False`, upstream `reduce_scatter_multi_node`
  would enter `reduce_scatter_for_each_node_ring` (`RS:493–550`) with upstream
  CUDA stream waits/writes + CE copies + K21 (`add_continuous_kernel`, `RS:182–191`).
  Every rank logs `has_fullmesh_nvlink()` and the corresponding consumer branch.

## Known original host defects avoided by single-node (`nnodes = 1`) and setup

Citing [`bench/dist/tutorials/T08/REPORT.md`](../../../../bench/dist/tutorials/T08/REPORT.md)
and [`documents/TargetLedger.md`](../../../../documents/TargetLedger.md):

1. **Multi-node ring `AttributeError` at `RS:540` (`observed failure` in `t08-path-001`, `TargetLedger.md` K21 row, `REPORT.md`):**
   When `nnodes > 1`, `reduce_scatter_multi_node` passes `out_each_node = None`
   (`RS:806`) into `reduce_scatter_for_each_node_ring`, leaving `scatter_buf = None`
   and raising `AttributeError: 'NoneType' object has no attribute 'data_ptr'` at
   `RS:540` on every rank. Setting `nnodes = 1` avoids the `if nnodes > 1:` branch
   at `RS:530` (and on one NVLink pair `has_fullmesh_nvlink() == True` selects the
   full-mesh arm rather than the ring arm).
2. **Unreached inter-node P2P path — K20 (`TargetLedger.md` K20 row, DL-49):**
   K20 (`kernel_inter_node_p2p_for_same_local_rank`, `RS:472`, launched at `RS:622`)
   and the inter-node barrier/second reduction (`RS:815–819`) run only when
   `nnodes > 1`. Setting `nnodes = 1` never enters K20 (which is `not started` and
   outside the 26-row main distributed claim under DL-49).
3. **Six-GPU shape assertion (`source-read defect` N3, `TargetLedger.md` K19 row, `REPORT.md` "Launch as written on six GPUs"):**
   The tutorial's default `__main__` launch (`M = 16384` on a 6-GPU node) raises
   `AssertionError` on `assert max_M % world_size == 0` (`RS:157`, `16384 % 6 = 4`).
   Running with `ranks = 2` and `M = 256` (`256 % 2 == 0`) avoids N3.
4. **Missing first-use signal zero fill (`candidate finding` N4, `TargetLedger.md` K19 row, `REPORT.md` lines 10, 30):**
   Upstream `create_reduce_scater_2d_ctx` (`RS:163–167`) contains no explicit
   first-use zero fill on `signal_bufs`. Matching owner Q6(a) ("single call from
   cleared flags") and [`tutorial-04-08`](../tutorial-04-08/batch.json), the
   harness explicitly calls `ctx.rs_ctx.reset_barriers()` followed by
   `nvshmem_barrier_all_on_stream(stream)` before `gemm_rs_multi_node`, so N4 is
   bypassed by harness setup rather than tested as a failure mode.

Original findings **not** repaired by `08-overlapping-gemm-reduce-scatter-producer-fixed.py`
remain active on its consumer path: the upstream host-driver wait W1/E-TD17
(`cuStreamWaitValue64` at `RS:566–579`, no device acquire guarantee) and the open
peer-memory DMA visibility edge (`RS:573–579` → `RS:608` → `RS:612`). On the
`original` control, the K19 release-only counter update (`T08:277–280`, `sem="release"` at `T08:279`,
`undocumented reliance` under the CUDA memory model) also remains active.

## Pinned source SHA-256 digests

[`harness.py`](harness.py) verifies these exact SHA-256 digests before importing
or executing any kernel:

| Source file | Role | SHA-256 |
| --- | --- | --- |
| [`bench/dist/tutorials/T08/08-overlapping-gemm-reduce-scatter-producer-fixed.py`](../../../../bench/dist/tutorials/T08/08-overlapping-gemm-reduce-scatter-producer-fixed.py) | Producer-only repaired tutorial (`t08/producer_fixed/*`) | `80ecffb1e890c95aaf52b8b7301ebe1e1944fefe7f6623c914df33a5a0ae35b2` |
| [`bench/dist/tutorials/T08/08-overlapping-gemm-reduce-scatter.py`](../../../../bench/dist/tutorials/T08/08-overlapping-gemm-reduce-scatter.py) | Pinned original tutorial (`t08/original/*`, body below 3-line header matches `a15ec72d...`) | `af627854762a23bc2e6e07dc88d5370efc45c5c905d5c50d63f500f8ffc2b896` |
| Installed `triton_dist/kernels/nvidia/reduce_scatter.py` (`7908e4ea`) | Unmodified upstream consumer used by both variants | `3704556b50fe5341945b02b1ff28735fdea13e15f08c53f45d647ae9b89ee423` |

## Judging and comparison rule

[`judge.py`](judge.py) uses the exact same T08 comparison model and rules as
[`tutorials-repaired-001`](../tutorials-repaired-001/judge.py):

- **Platform check (DL-03):** `gpurun.platform_facts.require_platform` is
  enforced before any test is judged; missing or invalid platform records raise
  `BundleError` (exit `2`).
- **Reference model:** `_explore_t08_schedules` is an independent Python
  explored-schedule model (16 schedules: 2 producer tile orders × 2 peer
  reduction orders × 2 K-chunking modes `{None, BLOCK_K}` × 2 intermediate BF16
  storage rounding modes `{True, False}`), not generated by the Lean interpreter.
- **`topology` (`int32[6]`):** exact integer equality (`footprint == 0`,
  `exact == 0`); any mismatch is classified as `environment`.
- **`reduced` (`bf16[128, 512]`):** must pass both exact `32 × 64` band
  replication (`_check_t08_band_replication`; any intra-band tear is classified
  as `semantics` with `extra_violation="band_replication"`) and
  `interp.compare.compare(gpu, ref, sentinel="0x7fcd")` (`footprint == 0`,
  `nan_inf == 0`, and `gate == 0` where `|gpu - ref| <= 1e-2 + 1e-2 * |ref|`)
  against at least one allowed reference state, with bit-identical repeats
  (`len(distinct) == 1` across all 3 repeats; `> 1` adds `flaky`).
- **Mismatch & non-ok classification:** failing `gate > 0` with finite
  `max_abs <= 0.1 + 0.05 * max|ref|` (`TOLERANCE_BAND`) is classified as
  `tolerance`; larger/non-finite `gate > 0`, sentinel footprint, or `nan_inf`
  violations are classified as `semantics`; `timeout` → `liveness`;
  `input_mismatch` → `environment`; `runtime_error` / `compile_error` → `runtime`.

## Coverage class and what a pass does and does not show

- **Coverage class:** `single_node` — 1 physical node (`nnodes = 1`), 2 ranks on
  one `sm_90` NVLink pair, 3 fresh single-call repeats per test, `timeout_s = 240`
  per test.
- **What a pass shows:** on this single-node 2-rank NVLink pair, starting from
  cleared flags for one call per repeat, both
  `08-overlapping-gemm-reduce-scatter-producer-fixed.py` and the paired original
  control loaded their exact SHA-256-pinned sources and upstream consumer, met
  DL-03 platform recording requirements, completed within the 240 s timeout across
  3 fresh repeats with bit-identical repeat digests, preserved exact `32 × 64`
  band replication, and matched the independent Python explored-schedule
  reference within the protocol `1e-2 + 1e-2 * |ref|` comparator gate.
- **What a pass does NOT show:**
  - **No multi-node coverage:** neither physical multi-node nor logical-node
    (`nnodes > 1`) paths are executed; K20 and multi-node ring `RS:540` are never
    entered.
  - **No race-freedom proof:** 3 matching repeats on hardware do not prove race
    freedom (sm_90 L2/NVLink ordering commonly masks release-only counter and
    host-wait W1 gaps); race-freedom claims rest solely on the Lean proofs and
    their stated assumptions in [`T08/REPORT.md`](../../../../bench/dist/tutorials/T08/REPORT.md).
  - **No floating-point accuracy claim:** inputs are normal/boundary BF16 values
    compared under the `1e-2 + 1e-2 * |ref|` gate against an independent Python
    model, not an FP accuracy proof or Lean interpreter comparison.
  - **No repeated-call / flag-reuse proof:** each fresh repeat runs one call from
    cleared flags (owner Q6(a)); multi-call flag reuse (`#1274`, DL-28) is out of
    scope.

## Offline judging and self-test

```sh
PYTHONPATH=scripts python3 experiments/interp_gpu/batches/t08-producer-fixed-001/judge.py \
    <bundle-dir> --request-commit <40-hex>
python3 -B -m unittest discover -s experiments/interp_gpu/batches/t08-producer-fixed-001 -p 'test_*.py' -v
```

See [`GpuExchangeProtocol.md`](../../../../documents/GpuExchangeProtocol.md) for
protocol-1 execution and DL-03 platform evidence rules.
