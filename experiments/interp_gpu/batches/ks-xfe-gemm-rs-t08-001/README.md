# Cross-front-end T08 counterpart for TileScale `gemm_reducescatter` (`ks-xfe-gemm-rs-t08-001`)

Protocol-1 distributed GPU request for [K-S.8 (#297)](https://github.com/VeriInfra-Lab/VeriTile-2/issues/297) and [K-S.6 (#295)](https://github.com/VeriInfra-Lab/VeriTile-2/issues/295) providing the Triton-distributed T08 side (`bench/dist/tutorials/T08/08-overlapping-gemm-reduce-scatter-fixed.py` + `reduce_scatter_mesh_fixed.py`) for cross-front-end comparison against [ks-gemm-rs-001](../ks-gemm-rs-001/README.md).

Because `triton-dist` and `tilescale` cannot share one Python environment ([GpuExchangeProtocol.md §9](../../../../documents/GpuExchangeProtocol.md#9-hardware-and-environments)), each front end runs in its own `dist` batch on **byte-identical inputs** (`A`, `B`, seeds `29711`/`29712` and `29721`/`29722`), and the dev-side judge compares both GPU bundles against each other and against the mathematical reference.

## Tests and predictions

| Test ID | Paired TileScale test(s) | Inputs | Prediction |
| --- | --- | --- | --- |
| `xfe_t08/exact` | `gemm_rs/overlapped/exact`, `gemm_rs/two_phase_control/exact` | `M=256, N=512, K=128`, `int8 ∈ [-2, 2]` cast to `fp16` | Expected `pass` (exact bit-for-bit across 5 repeats) and `agree` bit-for-bit with `two_phase_control/exact` (and with `overlapped/exact` unless TileScale's upstream missing barrier races). |
| `xfe_t08/normal` | `gemm_rs/overlapped/normal` | `M=256, N=512, K=128`, `fp16` normal | Expected `pass` and `agree` within protocol FP16 gate `\|a - b\| <= 1e-2 + 1e-2 * \|b\|`. |

## Judge reference provenance

The mathematical reference used by [judge.py](judge.py) (`ts_reference_outputs`, loaded from [ks-gemm-rs-001/judge.py](../ks-gemm-rs-001/judge.py)`::reference_outputs`) is a **pure-Python re-implementation of the kernel specification** (not derived mechanically from Lean). Its exact outputs are tied by committed unit test (`test_reference_matches_t08_lean_witnesses` in [test_ks_xfe_gemm_rs_t08_001.py](test_ks_xfe_gemm_rs_t08_001.py)) to two concrete T08 Lean theorem instances:

- [Concrete.lean](../../../../bench/equiv/gemm_rs_overlap/Concrete.lean#L44-L54) and [Concrete.lean](../../../../bench/equiv/gemm_rs_overlap/Concrete.lean#L130-L176) (`concreteA`/`concreteB` at lines 44–54, `concrete_expected_outputs` at lines 130–145, `concrete_gemm_rs_equiv` for `RingHandoff.launch` at lines 153–176): four-rank exact outputs `(98, 126)`, `(122, 158)`, `(146, 190)`, `(170, 222)`.
- [Concrete.lean](../../../../bench/equiv/gemm_rs_overlap/Concrete.lean#L202-L224) (`concreteA_rat`/`concreteB_rat` at lines 202–207, `concrete_t08_correct_match` for `T08.Overlap.tree` / `gemmReduceScatter` at lines 211–224): four-rank exact outputs `38`, `50`, `62`, `74`.

## Validation and offline judging

```sh
python3 -B -m unittest discover -s experiments/interp_gpu/batches/ks-xfe-gemm-rs-t08-001 -p 'test_*.py'
PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/ks-xfe-gemm-rs-t08-001/judge.py \
  <path-to-results/ks-xfe-gemm-rs-t08-001> --request-commit <td-commit> \
  --tilescale-bundle <path-to-results/ks-gemm-rs-001> --tilescale-request-commit <ts-commit>
```
