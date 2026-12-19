# Cross-front-end T08 counterpart for TileScale `gemm_reducescatter` (`ks-xfe-gemm-rs-t08-001`)

Protocol-1 distributed GPU request for [K-S.8 (#297)](https://github.com/VeriInfra-Lab/VeriTile-2/issues/297) and [K-S.6 (#295)](https://github.com/VeriInfra-Lab/VeriTile-2/issues/295) providing the Triton-distributed T08 side (`bench/dist/tutorials/T08/08-overlapping-gemm-reduce-scatter-fixed.py` + `reduce_scatter_mesh_fixed.py`) for cross-front-end comparison against [ks-gemm-rs-001](../ks-gemm-rs-001/README.md).

Because `triton-dist` and `tilescale` cannot share one Python environment ([GpuExchangeProtocol.md §9](../../../../documents/GpuExchangeProtocol.md#9-hardware-and-environments)), each front end runs in its own `dist` batch on **byte-identical inputs** (`A`, `B`, seeds `29711`/`29712` and `29721`/`29722`), and the dev-side judge compares both GPU bundles against each other and against the mathematical reference.

## Tests and predictions

| Test ID | Paired TileScale test(s) | Inputs | Prediction |
| --- | --- | --- | --- |
| `xfe_t08/exact` | `gemm_rs/overlapped/exact`, `gemm_rs/two_phase_control/exact` | `M=256, N=512, K=128`, `int8 ∈ [-2, 2]` cast to `fp16` | Expected `pass` (exact bit-for-bit across 5 repeats) and `agree` bit-for-bit with `two_phase_control/exact` (and with `overlapped/exact` unless TileScale's upstream missing barrier races). |
| `xfe_t08/normal` | `gemm_rs/overlapped/normal` | `M=256, N=512, K=128`, `fp16` normal | Expected `pass` and `agree` within protocol FP16 gate `\|a - b\| <= 1e-2 + 1e-2 * \|b\|`. |

## Validation and offline judging

```sh
python3 -B -m unittest discover -s experiments/interp_gpu/batches/ks-xfe-gemm-rs-t08-001 -p 'test_*.py'
PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/ks-xfe-gemm-rs-t08-001/judge.py \
  <path-to-results/ks-xfe-gemm-rs-t08-001> --request-commit <td-commit> \
  --tilescale-bundle <path-to-results/ks-gemm-rs-001> --tilescale-request-commit <ts-commit>
```
