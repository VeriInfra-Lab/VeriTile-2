# TileScale `gemm_reducescatter` GPU batch (`ks-gemm-rs-001`)

Protocol-1 distributed GPU request for [K-S.8 (#297)](https://github.com/VeriInfra-Lab/VeriTile-2/issues/297) covering the landed TileScale `gemm_reducescatter` kernels ([K-S.4 #293](https://github.com/VeriInfra-Lab/VeriTile-2/issues/293), [K-S.5 #294](https://github.com/VeriInfra-Lab/VeriTile-2/issues/294), [REPORT.md](../../../../bench/tilelang/overlap/gemm_reducescatter/REPORT.md)) at pinned `tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`.

## Scope and hardware requirements

- **Environment:** `tilescale` (`tilelang` containing `git71e7145`), editable checkout containing `examples/distributed/gemm_reducescatter/`.
- **Hardware:** one idle NVLink pair of two H800 GPUs (`sm_90`, `gpus: 2`, `nodes: 1`), `launcher: "tilescale"`, no NVSHMEM.
- **Pinned sources:** all 16 installed `tilelang.*` modules in [modules.json](modules.json) plus `example_gemm_rs_overlapped.py` (T4, Git blob `0094e2ec…`) and `reduce_scatter_utils.py` (T6, Git blob `df941fff…`) verified by SHA-256 and Git blob SHA-1 before launch.
- **Excluded variant:** T5 (`example_gemm_rs_specialized.py`) asserts `num_local_ranks == 8` at line 177 ("remote TMA descriptor selection is currently specialized for 8 local ranks") and cannot run unchanged on a two-GPU H800 pair.

## Tests and predictions

| Test ID | Geometry | Inputs | Path | Prediction |
| --- | --- | --- | --- | --- |
| `gemm_rs/overlapped/exact` | `M=256, N=512, K=128` | `int8 ∈ [-2, 2]` cast to `fp16` (exact; shared with `ks-xfe-gemm-rs-t08-001`) | Upstream `gemm_rs_op` (`overlap_with_gemm=True`) | Observational: upstream `reduce_scatter_utils.py:329` comments out the inter-rank barrier before `ring_reduce` and T4 uses GPU-scope release-only counter updates, so stale/flaky reads are possible. Passing repeats do not establish race freedom. |
| `gemm_rs/overlapped/normal` | `M=256, N=512, K=128` | `fp16` normal (shared with `ks-xfe-gemm-rs-t08-001`) | Upstream `gemm_rs_op` (`overlap_with_gemm=True`) | Observational: gate `\|gpu - ref\| <= 1e-2 + 1e-2 * \|ref\|` plus cross-front-end comparison against T08. |
| `gemm_rs/overlapped/boundary` | `M=384, N=512, K=256` | `int8 ∈ [-1, 1]` cast to `fp16` (exact; `M_per_rank=192`, straddling tile 1 with `segment_start < segment_end`, 2 K-stages) | Upstream `gemm_rs_op` (`overlap_with_gemm=True`) | Observational: exercises multi-CTA counter increments and straddling M-tiles. |
| `gemm_rs/two_phase_control/exact` | `M=256, N=512, K=128` | Identical to `gemm_rs/overlapped/exact` | Synchronous two-phase control (`gemm_kernel` -> sync + barrier -> `intra_node_scatter(..., overlap_with_gemm=False)` -> sync + barrier -> `ring_reduce`) | Expected `pass` (bit-for-bit exact across 5 repeats), matching `#2290`'s proved two-phase model and isolating any overlap/barrier defect in `overlapped/exact`. |

## Validation and offline judging

```sh
# CPU-only batch self-tests:
python3 -B -m unittest discover -s experiments/interp_gpu/batches/ks-gemm-rs-001 -p 'test_*.py'

# Offline dev-side judgement (standalone):
PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/ks-gemm-rs-001/judge.py \
  <path-to-results/ks-gemm-rs-001> --request-commit <40-hex-commit>

# Offline cross-front-end pair judgement against ks-xfe-gemm-rs-t08-001:
PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/ks-gemm-rs-001/judge.py \
  <path-to-results/ks-gemm-rs-001> --request-commit <ts-commit> \
  --t08-bundle <path-to-results/ks-xfe-gemm-rs-t08-001> --t08-request-commit <t08-commit>
```
