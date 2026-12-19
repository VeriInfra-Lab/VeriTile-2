# Cross-front-end T07 counterpart for TileScale `allgather_gemm` (`ks-xfe-ag-gemm-t07-001`)

Protocol-1 distributed GPU request for [K-S.8 (#297)](https://github.com/VeriInfra-Lab/VeriTile-2/issues/297) and [K-S.2 (#291)](https://github.com/VeriInfra-Lab/VeriTile-2/issues/291) providing the Triton-distributed T07 side (`bench/dist/tutorials/T07/07-overlapping-allgather-gemm-fixed.py`) for cross-front-end comparison against [ks-allgather-gemm-001](../ks-allgather-gemm-001/README.md).

Because `triton-dist` and `tilescale` cannot share one Python environment ([GpuExchangeProtocol.md §9](../../../../documents/GpuExchangeProtocol.md#9-hardware-and-environments)), each front end runs in its own `dist` batch on **byte-identical inputs** (`A`, `B`, seeds `29771`/`29772` and `29781`/`29782`), and the dev-side judge compares both GPU bundles against each other and against the mathematical BF16 reference. Inside the T07 harness, `B[rank]` (`[K, N_per_rank]`) is transposed to `[N_per_rank, K]` so T07's `tl.dot(a, b.T, acc)` computes the exact same mathematical product `allgather(A) @ B_r` as TileScale `allgather_gemm`.

## Tests and predictions

| Test ID | Paired TileScale test(s) | Inputs | Prediction |
| --- | --- | --- | --- |
| `xfe_t07/exact` | `ag_gemm/fixed/exact`, `ag_gemm/original/exact` | `M=256, N=512, K=128`, `int8 ∈ [-1, 1]` cast to `bf16` | Expected `pass` (exact bit-for-bit across 5 repeats) and `agree` bit-for-bit with `ag_gemm/fixed/exact` (and with `ag_gemm/original/exact` on hardware). |
| `xfe_t07/normal` | `ag_gemm/fixed/normal` | `M=256, N=512, K=128`, `bf16` normal | Expected `pass` and `agree` within protocol BF16 gate `\|a - b\| <= 1e-2 + 1e-2 * \|b\|`. |

## Validation and offline judging

```sh
python3 -B -m unittest discover -s experiments/interp_gpu/batches/ks-xfe-ag-gemm-t07-001 -p 'test_*.py'
PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/ks-xfe-ag-gemm-t07-001/judge.py \
  <path-to-results/ks-xfe-ag-gemm-t07-001> --request-commit <td-commit> \
  --tilescale-bundle <path-to-results/ks-allgather-gemm-001> --tilescale-request-commit <ts-commit>
```
