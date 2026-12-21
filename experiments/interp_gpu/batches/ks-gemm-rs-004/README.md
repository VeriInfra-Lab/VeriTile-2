# TileScale `gemm_reducescatter` confirmation GPU batch (`ks-gemm-rs-004`)

Protocol-1 distributed GPU confirmation batch for [#2483](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2483), [K-S.8 (#297)](https://github.com/VeriInfra-Lab/VeriTile-2/issues/297), [#2391](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2391), and [#2395](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2395), covering the overlapped race candidate observed in [ks-gemm-rs-002](../ks-gemm-rs-002/README.md) on pinned `tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b` ([REPORT.md](../../../../bench/tilelang/overlap/gemm_reducescatter/REPORT.md)).

## Why `ks-gemm-rs-004` exists (`ks-gemm-rs-003` superseded)

**This batch supersedes [ks-gemm-rs-003](../ks-gemm-rs-003/README.md) (`"supersedes": "ks-gemm-rs-003"`).**

`ks-gemm-rs-003` ([#2460](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2460)) was judged `inconclusive` (comment `7894680386`) for two reasons:

1. **Environment contamination:** two foreign compute processes (~80,280 MiB each) started on the GPU pair mid-run during `gemm_rs/overlapped/boundary` repeat 14, causing NCCL CUDA out-of-memory (`runtime_error`) on four of five entries; neither barrier-restored entry nor the control ever ran.
2. **Boundary bit-exactness visibility:** 10 of the 13 completed `gemm_rs/overlapped/boundary` repeats before the OOM were non-bit-exact (`max_abs` up to `40.0`) when compared outside the judge, because `-003`'s judge skipped partial completed repeats of incomplete entries and did not surface boundary bit-exactness explicitly in candidate summaries.

`ks-gemm-rs-004` keeps the exact same five kernels, geometries, seeds, and input tensors as `-003`, adds exclusive GPU-pair reservation requirements plus start/end GPU compute-process recording on every repeat, and enforces boundary bit-exactness in [judge.py](judge.py) across both completed and partial runs.

## Judging policy after owner list 67 (2026-12-21)

Owner list 67 items 4 and 8 change how [judge.py](judge.py) treats other processes on the GPU pair. For judging, they supersede the per-batch exclusivity rule of owner list 63 item 5 and the reserved-pair wording below and in `batch.json` `notes`, which stay as the request text the GPU side ran at `9304c8a64`.

- **Disclosed, not decisive:** foreign compute processes on their own no longer change the verdict. The judge still records them per entry and lists them in `foreign_gpu_process_entries`, a closing `disclosed, not decisive` reason, and the top-level `foreign_gpu_process_disclosure` (per entry: `foreign_detected`, `max_foreign_count`, `max_foreign_mem_mib`).
- **Kept:** a failed or blind probe, and a missing, errored (including out-of-memory and allocation-failure `runtime_error`), timed-out or short entry still make the verdict inconclusive. When any of these occurs together with a foreign process, the foreign process remains decisive and the verdict is `inconclusive (environment)`, as in `ks-gemm-rs-003`. Every boundary bit-exactness check, the repeat counts, the restored-barrier control and the two-phase control are unchanged.
- **Both readings:** `candidate` is the revised reading. `candidate_pinned` is the reading of the judge at request commit `9304c8a64` (any foreign process gives `inconclusive (environment)`), so a conclusion can report both. The per-test rows in `tests` are unchanged.

## Scope, reserved-pair requirement, and hardware setup

- **Reserved GPU pair requirement (request text at `9304c8a64`; for judging, see the policy above):** run on **one dedicated H800 NVLink pair (`sm_90`, `gpus: 2`, `nodes: 1`) reserved exclusively for the entire duration of the batch**, with **zero foreign compute processes on either GPU at launch or at any point during execution until `DONE`**. Before launching, confirm `nvidia-smi --query-compute-apps=gpu_uuid,pid,used_gpu_memory --format=csv` reports no compute processes on the target pair, and run a one-time probe check on a live CUDA process on the reserved pair to verify `nvidia-smi` sees the rank's own host PID (catching blind PID-namespace probes or PID-namespace mismatches before spending the run).
- **Start/end GPU process recording:** on every repeat, [harness.py](harness.py) queries `nvidia-smi` for compute processes on the visible GPU pair at **start** (before distributed initialization or allocation, after `gpurun` has placed input/output tensors on CUDA) and at **end** (inside a `finally` block so crashed repeats still record telemetry), excluding only the repeat's own launcher/rank process tree. Because the rank holds a CUDA context at both probe points, observing `own_count == 0` indicates a blind probe (e.g., an isolated PID namespace) and is recorded as a probe failure (`query_ok = False`). Each repeat writes the start/end sanitized counts into the `gpu_processes` output tensor (`[start_ok, start_foreign_count, start_foreign_mem_mib, end_ok, end_foreign_count, end_foreign_mem_mib]`) and flushes sanitized `KS_GEMM_RS_004_GPU_PROCS {...}` JSON lines to `stdout.log`. A failed probe makes [judge.py](judge.py) classify the batch as **`inconclusive (environment)`**; a foreign compute process does so only under the conditions in [the judging policy](#judging-policy-after-owner-list-67-2026-12-21).
- **Environment:** `tilescale` (`tilelang` containing `git71e7145`), editable checkout containing `examples/distributed/gemm_reducescatter/`, `launcher: "tilescale"`, no NVSHMEM.
- **Pinned sources:** all 16 installed `tilelang.*` modules in [modules.json](modules.json) plus `example_gemm_rs_overlapped.py` (T4, Git blob `0094e2ec…`) and `reduce_scatter_utils.py` (T6, Git blob `df941fff…`) verified by SHA-256 and Git blob SHA-1 before launch.
- **Isolated barrier restoration:** the pinned TileScale checkout is never edited. For `barrier_mode: "restored"`, [harness.py](harness.py) verifies the pinned `reduce_scatter_utils.py` bytes first, then writes a temporary copy inside `tempfile.TemporaryDirectory` with only line 329 (`# nvshmem_barrier_all_on_stream(stream)`) in `reduce_scatter_for_each_node` replaced by `stream.synchronize(); dist.barrier(); stream.synchronize()`.

## Tests and expectations

| Test ID | Repeats | Geometry | Inputs | Path | Gate / Expectation |
| --- | --- | --- | --- | --- | --- |
| `gemm_rs/overlapped/normal` | 20 | `M=256, N=512, K=128` | `fp16` normal (seeds 29721/29722, byte-identical to `-002`/`-003`) | Upstream `gemm_rs_op` (`barrier_mode="upstream"`) | Observational (`\|gpu - ref\| <= 1e-2 + 1e-2 * \|ref\|`); records failure rates and per-run max abs error. |
| `gemm_rs/overlapped/boundary` | 20 | `M=384, N=512, K=256` | `int8 ∈ [-1, 1]` cast to `fp16` (seeds 29731/29732, exact integer sums in `[-256, 256]`) | Upstream `gemm_rs_op` (`barrier_mode="upstream"`) | **Bit-exactness checked (`bit_identical == True`, `gpu.data == ref.data`)** on both full and partial completed repeats; any non-bit-exact repeat is flagged. |
| `gemm_rs/overlapped_barrier_restored/normal` | 20 | `M=256, N=512, K=128` | Identical to `gemm_rs/overlapped/normal` | `gemm_rs_op` with line 329 barrier restored (`barrier_mode="restored"`) | Expected `pass` on all 20 repeats (within FP16 gate `1e-2 + 1e-2 * \|ref\|` and zero run-to-run flakiness). |
| `gemm_rs/overlapped_barrier_restored/boundary` | 20 | `M=384, N=512, K=256` | Identical to `gemm_rs/overlapped/boundary` | `gemm_rs_op` with line 329 barrier restored (`barrier_mode="restored"`) | Expected **bit-exact `pass` (`bit_identical == True`)** on all 20 repeats; any non-bit-exact repeat prevents `confirmed`/`withdrawn`. |
| `gemm_rs/two_phase_control/exact` | 5 | `M=256, N=512, K=128` | `int8 ∈ [-2, 2]` cast to `fp16` (seeds 29711/29712, exact integer outputs) | Synchronous two-phase control (`mode="two_phase"`, `barrier_mode="upstream"`) | Expected **bit-exact `pass`** across all 5 repeats, matching `#2290`'s proved two-phase model. |

## Candidate verdict rules (`judge.py`)

[judge.py](judge.py) records per-entry repeat failure rate, rank-repeat failure rate, non-bit-exact repeat counts, overall `max_abs`, `max_abs_per_run`, and start/end `gpu_processes` status, and classifies the `#2391` overlapped race candidate into one of four batch-level verdicts:

- **`inconclusive (environment)`:** any failed GPU-process probe (`query_ok == False`, or `own_count == 0`), or a foreign compute process detected at start or end of any repeat (from either `gpu_processes` tensors or `stdout.log`) while any required entry is missing, errored or short. In `candidate_pinned`, any foreign compute process alone.
- **`confirmed`:** working probes, at least one failure in `gemm_rs/overlapped/normal` and/or at least one non-bit-exact repeat in `gemm_rs/overlapped/boundary`, zero failures and zero flakiness in both `gemm_rs/overlapped_barrier_restored/{normal,boundary}` (with bit-exact `boundary`, `N >= 20` repeats each), and bit-exact passing `gemm_rs/two_phase_control/exact`. A `confirmed` verdict means the [#1709](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1709) **observed-failure** class is supported for the `#2391` overlapped race candidate, and nothing beyond it.
- **`withdrawn`:** working probes, zero failures, bit-exact boundary outputs, and zero flakiness across both upstream and barrier-restored overlapped entries (`N >= 20` repeats each), with bit-exact passing `gemm_rs/two_phase_control/exact`.
- **`inconclusive`:** working probes, but any failure, non-bit-exact boundary output, or flakiness with the barrier restored, any failure in `gemm_rs/two_phase_control/exact`, any compile/runtime/timeout/skipped/input-mismatch error, short repeat counts (`< 20` on overlapped or `< 5` on control), or run-to-run variance without gate failure. When an incomplete `boundary` entry has completed prefix repeats with non-bit-exact outputs, `judge.py` evaluates those prefix repeats and reports the non-bit-exact count and `max_abs` explicitly in both the per-test row and `candidate.reasons`.

## Judge reference provenance

`reference_outputs` in [judge.py](judge.py) is a **pure-Python re-implementation of the kernel specification** (not derived mechanically from Lean). Its exact outputs are tied by committed unit test (`test_reference_matches_lean_witnesses` in [test_ks_gemm_rs_004.py](test_ks_gemm_rs_004.py)) to two concrete Lean theorem instances:

- [Correct.lean](../../../../bench/tilelang/overlap/gemm_reducescatter_proof/Correct.lean#L330-L352) (`fixture` at lines 330–335, `two_rank_run` at lines 337–352): two-rank exact output `3` on ranks 0 and 1.
- [Concrete.lean](../../../../bench/equiv/gemm_rs_overlap/Concrete.lean#L44-L54) and [Concrete.lean](../../../../bench/equiv/gemm_rs_overlap/Concrete.lean#L130-L176) (`concreteA`/`concreteB` at lines 44–54, `concrete_expected_outputs` at lines 130–145, `concrete_gemm_rs_equiv` at lines 153–176): four-rank exact outputs `(98, 126)`, `(122, 158)`, `(146, 190)`, `(170, 222)`.

## Validation and offline judging

```sh
# CPU-only batch self-tests:
python3 -B -m unittest discover -s experiments/interp_gpu/batches/ks-gemm-rs-004 -p 'test_*.py'

# Offline dev-side judgement:
PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/ks-gemm-rs-004/judge.py \
  <path-to-results/ks-gemm-rs-004> --request-commit <40-hex-commit>
```
