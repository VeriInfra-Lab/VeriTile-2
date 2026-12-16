# `d4-ring-a21-a22-litmus-001` — D4 Ring A21/A22 GPU Litmus Batch

Protocol-1 distributed GPU litmus batch for Issue `#1590` (Part 1).
Measurements are pending; only a completed GPU result bundle at the merged
request commit supplies empirical hardware observations.

## Claim boundary

Empirical GPU litmus observations only:

- **Zero stale observations (`observed_consistent`)** cannot prove hardware
  ordering and **cannot discharge or narrow A21 or A22** without an explicit
  owner decision.
- **Non-zero stale observations (`observed_reordering`)** refute the tested
  ordering assumption on the recorded GPU, driver, and NVSHMEM version, with
  exact trial counts, cell counts, and first-witness values recorded by the
  offline judge.
- This batch does not alter A21, A22, Lean proofs, `PrimitiveSources.md`,
  `SourceTrust.tsv`, `TargetLedger.md`, or any existing GPU batch.

## Pinned D4 source references

Before any GPU work runs, [`harness.py`](harness.py) verifies the SHA-256
digests of the three repository D4 source files:

| File | Pinned SHA-256 | Relevant sites |
| --- | --- | --- |
| [`moe_reduce_rs_fixed.py`](../../../../bench/dist/moe/moe_reduce_rs/moe_reduce_rs_fixed.py) | `50b26519e1fc042b02df69b9f79e99977c92cc2071c9c13bb9b21a88733efa79` | Reader wait `L688-691` (`signal_wait_until` + `__syncthreads()`); writer tail `L724-731` (`__syncthreads()` + `atomic_add(..., scope="sys", semantic="acq_rel")` + last-arriver `libshmem_device.fence()` + `signal_op`) |
| [`moe_reduce_rs.py`](../../../../bench/dist/moe/moe_reduce_rs/moe_reduce_rs.py) | `7b85b48a923a55ca2215c253833969dd139fa019831adc6ffa4705124eae7333` | Pinned original writer tail `L724-730` (`semantic="release"` counter and no writer-side `fence()`) |
| [`moe_utils.py`](../../../../bench/dist/moe/moe_reduce_rs/moe_utils.py) | `d493cce28c3df4d50935f932b3cd799a9d5a867ebf6457a1e2ade4645c4d7d4b` | `reduce_topk_non_tma_kernel` bias load `L435` and peer P2P store `L438` |

See [`PrimitiveSources.md`](../../../../documents/dist/PrimitiveSources.md) §7
for the signed statements of A21 (`d4_ring_signal_fence_cumulative`) and A22
(`d4_ring_signal_wait_acquire`), and [`LitmusResults.md`](../../../../documents/dist/LitmusResults.md)
for the event-level litmus suite.

## Test matrix

All 5 tests run under protocol 1 on one idle NVLink pair (`sm_90`, `gpus=2`,
`nodes=1`, `env="triton-dist"` at `7908e4ea`), with `3` fresh 2-rank repeats
each. Each repeat executes `4` alternating-direction rounds (`0->1` on even
rounds, `1->0` on odd rounds) of `1024` fresh non-reused slots (`4096` handoff
trials per repeat; `12,288` trials across 3 repeats). Each trial performs a
race-free pre-trial reader L1 cache-warming handshake (`symm_ready_ptr`) before
the writer issues P2P stores (`dl.symm_at` + `tl.store`) and signals
(`libshmem_device.signal_op(..., NVSHMEM_SIGNAL_SET, peer)`).

| Test ID | Role | Assumptions | Writer CTAs / counter / fence | Reader CTAs / post-wait fence | Purpose |
| --- | --- | --- | --- | --- | --- |
| `a21_cumulative_fence/fixed` | `assumption_under_test` | A21 | `6` / `sys acq_rel` / last-arriver `libshmem_device.fence()` | `1` / explicit `__fence("acq_rel", "sys")` | Isolates A21 writer-side cross-CTA cumulativity against a strong reader |
| `a21_cumulative_fence/no_fence_control` | `negative_control` | A21 | `6` / `sys release` / no writer fence | `1` / explicit `__fence("acq_rel", "sys")` | Negative control matching pinned original `moe_reduce_rs.py:724-730` |
| `a22_signal_wait_acquire/no_post_wait_fence` | `assumption_under_test` | A22 | `1` / `sys acq_rel` / `fence()` + `__fence("acq_rel", "sys")` | `1` / none (`signal_wait_until` + `__syncthreads()`) | Isolates A22 reader-side acquire visibility against a strong single-CTA writer |
| `a22_signal_wait_acquire/with_post_wait_fence_control` | `strong_control` | A22 | `1` / `sys acq_rel` / `fence()` + `__fence("acq_rel", "sys")` | `1` / explicit `__fence("acq_rel", "sys")` | Strong-reader control for A22 |
| `a21_a22_combined_ring/fixed` | `assumption_under_test` | A21, A22 | `6` / `sys acq_rel` / last-arriver `libshmem_device.fence()` | `6` / none (`signal_wait_until` + `__syncthreads()`) | Combined D4 ring pattern directly mirroring `moe_reduce_rs_fixed.py:688-731` |

## Offline judging and self-test

```sh
PYTHONPATH=scripts python3 experiments/interp_gpu/batches/d4-ring-a21-a22-litmus-001/judge.py \
    <bundle-dir> --request-commit <40-hex>
env -u PYTHONPATH python3 -B -m unittest discover \
    -s experiments/interp_gpu/batches/d4-ring-a21-a22-litmus-001 -p 'test_*.py' -v
```

See [`GpuExchangeProtocol.md`](../../../../documents/GpuExchangeProtocol.md) for
protocol-1 execution and DL-03 platform metadata requirements.
