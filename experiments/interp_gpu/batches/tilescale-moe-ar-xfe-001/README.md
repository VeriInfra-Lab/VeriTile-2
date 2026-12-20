# Cross-front-end Triton-distributed D5 `moe_reduce_ar` counterpart (`tilescale-moe-ar-xfe-001`)

Protocol-1 distributed GPU batch for [K-M.22 (#287)](https://github.com/VeriInfra-Lab/VeriTile-2/issues/287) (Refs [#197](https://github.com/VeriInfra-Lab/VeriTile-2/issues/197)) providing the Triton-distributed (`env: triton-dist` at `7908e4ea`, `launcher: triton-dist`, `gpus: 2`, `nodes: 1`, `sm: 90`, `repeats: 5`, `rounds: 2`) counterpart to [tilescale-moe-ar-001](../tilescale-moe-ar-001/README.md), exercising repaired D5 [moe_reduce_ar_fixed.py](../../../../bench/dist/moe/moe_reduce_ar/moe_reduce_ar_fixed.py).

Because `triton-dist` (`7908e4ea`) and `tilescale` (`71e71457`) cannot share one Python environment ([GpuExchangeProtocol.md §9](../../../../documents/GpuExchangeProtocol.md#9-hardware-and-environments)) and protocol-1 `mode: "agree"` is single-GPU only ([scripts/gpurun/agree.py](../../../../scripts/gpurun/agree.py)), each front end runs in its own 2-GPU `dist` batch on **byte-identical inputs** and matching output shapes/dtypes/sentinels (`output: bf16 [512, 128]`, sentinel `0x7fcd`; `topology: int32 [4]`, sentinel `0x80000000`). Both bundles are judged offline by [tilescale-moe-ar-001/judge.py](../tilescale-moe-ar-001/judge.py) with `--triton-dist-bundle`.

## Pin table

| Component | Path / Module | Pin / SHA-256 |
| --- | --- | --- |
| Triton-distributed | `ByteDance-Seed/Triton-distributed` | `7908e4ea9010bb2238f9f05b28c904fd4b71c60a` |
| Repaired D5 source | [moe_reduce_ar_fixed.py](../../../../bench/dist/moe/moe_reduce_ar/moe_reduce_ar_fixed.py) | `503ebdbe02cde28dd06a8b1cd4673717694dd7df09e3aea07839b499e2772a79` |
| Installed `triton_dist.utils` | `triton_dist/utils.py` | `d2b8db838d277ad29c0c6634300e856570899f91481a7f0974630a40e54d85ba` |
| Installed `triton_dist.kernels.nvidia.common_ops` | `triton_dist/kernels/nvidia/common_ops.py` | `a75b45bc36093bdb477259c160fd2845bf7b128c6c05ac1f16357ccd35307979` |
| Installed `triton_dist.kernels.nvidia.moe_utils` | `triton_dist/kernels/nvidia/moe_utils.py` | `889221ccb732ea9e34992cc65aabe28251f3cec0c8eb46d8023291b9652d450d` |

## Paired tests

| Triton-dist Test ID | Paired TileScale Test ID | Comparison Mode | Expected Relation |
| --- | --- | --- | --- |
| `d5_moe_reduce_ar/exact` | `moe_reduce_ar/exact` | `exact` (bit-identical, `0 ULP`) | `agree` |
| `d5_moe_reduce_ar/normal` | `moe_reduce_ar/normal` | `bf16-ulp` (protocol gate + `max_ulp <= 2`) | `agree` |
| `d5_moe_reduce_ar/exact` | `moe_reduce_ar/negative_wrong_expert` | `exact` | `expected_mismatch` |

## Validation and offline judging

```sh
# CPU-only self-tests (covering both tilescale-moe-ar-001 and tilescale-moe-ar-xfe-001):
python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilescale-moe-ar-001 -p 'test_*.py' -v

# Offline paired cross-front-end judgement:
PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/tilescale-moe-ar-001/judge.py \
  <path-to-results/tilescale-moe-ar-001> --request-commit <ts-commit> \
  --triton-dist-bundle <path-to-results/tilescale-moe-ar-xfe-001> --triton-dist-request-commit <td-commit>
```
