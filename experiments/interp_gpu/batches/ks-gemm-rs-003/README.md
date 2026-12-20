# TileScale `gemm_reducescatter` confirmation GPU batch (`ks-gemm-rs-003`)

Protocol-1 distributed GPU confirmation batch for [K-S.8 (#297)](https://github.com/VeriInfra-Lab/VeriTile-2/issues/297), [#2391](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2391), and [#2395](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2395) covering the overlapped race candidate observed in [ks-gemm-rs-002](../ks-gemm-rs-002/README.md) on pinned `tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b` ([REPORT.md](../../../../bench/tilelang/overlap/gemm_reducescatter/REPORT.md)).

## Scope and hardware requirements

- **Environment:** `tilescale` (`tilelang` containing `git71e7145`), editable checkout containing `examples/distributed/gemm_reducescatter/`.
- **Hardware:** one idle NVLink pair of two H800 GPUs (`sm_90`, `gpus: 2`, `nodes: 1`), `launcher: "tilescale"`, no NVSHMEM.
- **Pinned sources:** all 16 installed `tilelang.*` modules in [modules.json](modules.json) plus `example_gemm_rs_overlapped.py` (T4, Git blob `0094e2ec…`) and `reduce_scatter_utils.py` (T6, Git blob `df941fff…`) verified by SHA-256 and Git blob SHA-1 before launch.
- **Isolated barrier restoration:** the pinned TileScale checkout is never edited. For `barrier_mode: "restored"`, [harness.py](harness.py) verifies the pinned `reduce_scatter_utils.py` bytes first, then writes a temporary copy inside `tempfile.TemporaryDirectory` with only line 329 (`# nvshmem_barrier_all_on_stream(stream)`) in `reduce_scatter_for_each_node` replaced by `stream.synchronize(); dist.barrier(); stream.synchronize()` (using `dist` already imported in `reduce_scatter_utils.py`, since `tilescale` runs without NVSHMEM). GEMM/scatter overlap on `gemm_stream` and `rs_stream` is left unchanged.

## Tests and expectations

| Test ID | Repeats | Geometry | Inputs | Path | Gate / Expectation |
| --- | --- | --- | --- | --- | --- |
| `gemm_rs/overlapped/normal` | 20 | `M=256, N=512, K=128` | `fp16` normal (seeds 29721/29722, byte-identical to `-002`) | Upstream `gemm_rs_op` (`barrier_mode="upstream"`) | Observational (`\|gpu - ref\| <= 1e-2 + 1e-2 * \|ref\|`); records failure rates and per-run max abs error. |
| `gemm_rs/overlapped/boundary` | 20 | `M=384, N=512, K=256` | `int8 ∈ [-1, 1]` cast to `fp16` (seeds 29731/29732, exact integer outputs, byte-identical to `-002`) | Upstream `gemm_rs_op` (`barrier_mode="upstream"`) | Observational (bit-exact); records failure rates and per-run max abs error. |
| `gemm_rs/overlapped_barrier_restored/normal` | 20 | `M=256, N=512, K=128` | Identical to `gemm_rs/overlapped/normal` | `gemm_rs_op` with line 329 barrier restored (`barrier_mode="restored"`) | Expected `pass` on all 20 repeats (within FP16 gate `1e-2 + 1e-2 * \|ref\|` and zero run-to-run flakiness). |
| `gemm_rs/overlapped_barrier_restored/boundary` | 20 | `M=384, N=512, K=256` | Identical to `gemm_rs/overlapped/boundary` | `gemm_rs_op` with line 329 barrier restored (`barrier_mode="restored"`) | Expected `pass` bit-for-bit (`max_abs == 0.0`) on all 20 repeats. |
| `gemm_rs/two_phase_control/exact` | 5 | `M=256, N=512, K=128` | `int8 ∈ [-2, 2]` cast to `fp16` (seeds 29711/29712, exact integer outputs, byte-identical to `-002`) | Synchronous two-phase control (`mode="two_phase"`, `barrier_mode="upstream"`) | Expected `pass` bit-for-bit across all 5 repeats, matching `#2290`'s proved two-phase model. |

## Candidate verdict rules (`judge.py`)

[judge.py](judge.py) records per-entry repeat failure rate, rank-repeat failure rate, overall `max_abs`, and `max_abs_per_run`, and classifies the `#2391` overlapped race candidate into one of three batch-level verdicts:

- **`confirmed`:** at least one failure in `gemm_rs/overlapped/normal` and/or `gemm_rs/overlapped/boundary`, zero failures and zero flakiness in both `gemm_rs/overlapped_barrier_restored/{normal,boundary}` (`N >= 20` repeats each), and bit-exact passing `gemm_rs/two_phase_control/exact`.
- **`withdrawn`:** zero failures and zero flakiness across both upstream and barrier-restored overlapped entries (`N >= 20` repeats each), with bit-exact passing `gemm_rs/two_phase_control/exact`.
- **`inconclusive`:** any failure or flakiness with the barrier restored, any failure in `gemm_rs/two_phase_control/exact`, any compile/runtime/timeout/skipped/input-mismatch error, short repeat counts (`< 20` on overlapped or `< 5` on control), or run-to-run variance without gate failure.

## Judge reference provenance

`reference_outputs` in [judge.py](judge.py) is a **pure-Python re-implementation of the kernel specification** (not derived mechanically from Lean). Its exact outputs are tied by committed unit test (`test_reference_matches_lean_witnesses` in [test_ks_gemm_rs_003.py](test_ks_gemm_rs_003.py)) to two concrete Lean theorem instances:

- [Correct.lean](../../../../bench/tilelang/overlap/gemm_reducescatter_proof/Correct.lean#L330-L352) (`fixture` at lines 330–335, `two_rank_run` at lines 337–352): two-rank exact output `3` on ranks 0 and 1.
- [Concrete.lean](../../../../bench/equiv/gemm_rs_overlap/Concrete.lean#L44-L54) and [Concrete.lean](../../../../bench/equiv/gemm_rs_overlap/Concrete.lean#L130-L176) (`concreteA`/`concreteB` at lines 44–54, `concrete_expected_outputs` at lines 130–145, `concrete_gemm_rs_equiv` at lines 153–176): four-rank exact outputs `(98, 126)`, `(122, 158)`, `(146, 190)`, `(170, 222)`.

## Validation and offline judging

```sh
# CPU-only batch self-tests:
python3 -B -m unittest discover -s experiments/interp_gpu/batches/ks-gemm-rs-003 -p 'test_*.py'

# Offline dev-side judgement:
PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/ks-gemm-rs-003/judge.py \
  <path-to-results/ks-gemm-rs-003> --request-commit <40-hex-commit>
```
