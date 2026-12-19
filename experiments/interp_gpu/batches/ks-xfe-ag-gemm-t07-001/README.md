# Cross-front-end T07 counterpart for TileScale `allgather_gemm` (`ks-xfe-ag-gemm-t07-001`)

Protocol-1 distributed GPU request for [K-S.8 (#297)](https://github.com/VeriInfra-Lab/VeriTile-2/issues/297) and [K-S.2 (#291)](https://github.com/VeriInfra-Lab/VeriTile-2/issues/291) providing the Triton-distributed T07 side (`bench/dist/tutorials/T07/07-overlapping-allgather-gemm-fixed.py`) for cross-front-end comparison against [ks-allgather-gemm-001](../ks-allgather-gemm-001/README.md).

Because `triton-dist` and `tilescale` cannot share one Python environment ([GpuExchangeProtocol.md §9](../../../../documents/GpuExchangeProtocol.md#9-hardware-and-environments)), each front end runs in its own `dist` batch on **byte-identical inputs** (`A`, `B`, seeds `29771`/`29772` and `29781`/`29782`), and the dev-side judge compares both GPU bundles against each other and against the mathematical BF16 reference. Inside the T07 harness, `B[rank]` (`[K, N_per_rank]`) is transposed to `[N_per_rank, K]` so T07's `tl.dot(a, b.T, acc)` computes the exact same mathematical product `allgather(A) @ B_r` as TileScale `allgather_gemm`.

## Tests and predictions

| Test ID | Paired TileScale test(s) | Inputs | Prediction |
| --- | --- | --- | --- |
| `xfe_t07/exact` | `ag_gemm/fixed/exact`, `ag_gemm/original/exact` | `M=256, N=512, K=128`, `int8 ∈ [-1, 1]` cast to `bf16` | Expected `pass` (exact bit-for-bit across 5 repeats) and `agree` bit-for-bit with `ag_gemm/fixed/exact` (and with `ag_gemm/original/exact` on hardware). |
| `xfe_t07/normal` | `ag_gemm/fixed/normal` | `M=256, N=512, K=128`, `bf16` normal | Expected `pass` and `agree` within protocol BF16 gate `\|a - b\| <= 1e-2 + 1e-2 * \|b\|`. |

## Judge reference provenance

The mathematical reference used by [judge.py](judge.py) (`ts_reference_outputs`, loaded from [ks-allgather-gemm-001/judge.py](../ks-allgather-gemm-001/judge.py)`::reference_outputs`) is a **pure-Python re-implementation of the kernel specification** (`allgather(A) @ B_r`, not derived mechanically from Lean). Its exact outputs (both the `int8 -> bf16` cast path and the direct `bf16` input path) are tied by committed unit test (`test_reference_matches_t07_lean_witnesses` in [test_ks_xfe_ag_gemm_t07_001.py](test_ks_xfe_ag_gemm_t07_001.py)) to concrete T07 Lean theorem and `#guard` instances instantiating [T07/FP16Exact.lean](../../../../bench/dist/tutorials/T07/FP16Exact.lean#L876-L903) (`t07_implementsAll_fp16_exact`) and [T07/Correct.lean](../../../../bench/dist/tutorials/T07/Correct.lean#L72-L81) (`t07_implementsAll`):

- [T07FP16Exact.lean](../../../../tests/lean/dist/T07FP16Exact.lean#L528-L563), [T07FP16Exact.lean](../../../../tests/lean/dist/T07FP16Exact.lean#L636-L644), and [T07FP16Exact.lean](../../../../tests/lean/dist/T07FP16Exact.lean#L673-L676) (`closedShape` at lines 528–549, `closedAVal`/`closedBVal` at lines 559–560, `closed_run_two_orders` at lines 636–644, and `#guard` readbacks at lines 673–676): 2-rank single-node whole-launch T07 instance (`M=256, N_per_rank=128, K=65`) yielding exact cell `C[1][128, 5] = 132` (and quadrant values `65, 66, 130, 132`).
- [T07FP16Exact.lean](../../../../tests/lean/dist/T07FP16Exact.lean#L319-L335) (`fracAVal`/`fracBVal` at lines 319–327, `frac_dot_exact_two_orders` at lines 332–335): fractional-dyadic dot product `[1/2, 1/4, 1/2] · [1/2, 1, 1/4] = 5/8` (`0.625`) exercising non-constant `B` along `K` on the direct `bf16` path.

## Validation and offline judging

```sh
python3 -B -m unittest discover -s experiments/interp_gpu/batches/ks-xfe-ag-gemm-t07-001 -p 'test_*.py'
PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/ks-xfe-ag-gemm-t07-001/judge.py \
  <path-to-results/ks-xfe-ag-gemm-t07-001> --request-commit <td-commit> \
  --tilescale-bundle <path-to-results/ks-allgather-gemm-001> --tilescale-request-commit <ts-commit>
```
