# Cross-front-end Triton-distributed MoE counterpart (`tilescale-moe-xfe-001`)

Protocol-1 distributed GPU request for [K-M.18 (#197)](https://github.com/VeriInfra-Lab/VeriTile-2/issues/197) providing the Triton-distributed (`env: triton-dist` at `7908e4ea`, `launcher: triton-dist`, `gpus: 2`, `nodes: 1`, `sm: 90`, `repeats: 5`) counterpart to [tilescale-moe-001](../tilescale-moe-001/README.md):

1. **D1 `all_to_all_single_2d`**: [all_to_all_single_2d_fixed.py](../../../../bench/dist/moe/all_to_all_single_2d/all_to_all_single_2d_fixed.py)
2. **D4 `moe_reduce_rs` (`a2a` path)**: [moe_reduce_rs_fixed.py](../../../../bench/dist/moe/moe_reduce_rs/moe_reduce_rs_fixed.py)
3. **D2 `all_to_all_vdev_2d_offset`**: [all_to_all_vdev_2d_offset_fixed.py](../../../../bench/dist/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset_fixed.py)

Because `triton-dist` and `tilescale` cannot share one Python environment ([GpuExchangeProtocol.md §9](../../../../documents/GpuExchangeProtocol.md#9-hardware-and-environments)) and protocol-1 `mode: "agree"` is single-GPU only ([scripts/gpurun/agree.py](../../../../scripts/gpurun/agree.py)), each front end runs in its own 2-GPU `dist` batch on **byte-identical inputs** and identical output shapes/dtypes/sentinels. The offline dev-side judge ([judge.py](judge.py)) compares both bundles against the pure-Python references and against each other, verifies deterministic negative-control mismatches, enforces DL-03 platform + A8 (`p2p_native_atomic_supported`) rules, and renders JSON and Markdown verdict reports.

## Paired tests

| Triton-dist Test ID | Paired TileScale Test ID | Comparison Mode | Expected Relation |
| --- | --- | --- | --- |
| `d1_all_to_all_single_2d/exact` | `all_to_all_single_2d/exact` | `exact` (bit-identical, `0 ULP`) | `agree` |
| `d1_all_to_all_single_2d/normal_zero_split` | `all_to_all_single_2d/normal_zero_split` | `exact` (bit-identical, `0 ULP`) | `agree` |
| `d4_moe_reduce_rs/exact` | `moe_reduce_rs/exact` | `exact` (bit-identical, `0 ULP`) | `agree` |
| `d4_moe_reduce_rs/normal` | `moe_reduce_rs/normal` | `bf16-ulp` (protocol gate + `max_ulp <= 2`) | `agree` |
| `d2_all_to_all_vdev_2d_offset/exact_flat` | `all_to_all_vdev_2d_offset/exact_flat` | `exact` (bit-identical, `0 ULP`) | `agree` |
| `d2_all_to_all_vdev_2d_offset/aligned4_normal` | `all_to_all_vdev_2d_offset/aligned4_normal` | `exact` (bit-identical, `0 ULP`) | `agree` |
| `d1_all_to_all_single_2d/exact` | `all_to_all_single_2d/negative_wrong_slot` | `exact` | `expected_mismatch` |
| `d4_moe_reduce_rs/exact` | `moe_reduce_rs/negative_wrong_expert` | `exact` | `expected_mismatch` |
| `d2_all_to_all_vdev_2d_offset/exact_flat` | `all_to_all_vdev_2d_offset/negative_wrong_splits` | `exact` | `expected_mismatch` |

## Validation and offline judging

```sh
python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilescale-moe-xfe-001 -p 'test_*.py'

# JSON verdict table:
PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/tilescale-moe-xfe-001/judge.py \
  <path-to-results/tilescale-moe-xfe-001> --request-commit <td-commit> \
  --tilescale-bundle <path-to-results/tilescale-moe-001> --tilescale-request-commit <ts-commit>

# Markdown verdict report:
PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/tilescale-moe-xfe-001/judge.py \
  <path-to-results/tilescale-moe-xfe-001> --request-commit <td-commit> \
  --tilescale-bundle <path-to-results/tilescale-moe-001> --tilescale-request-commit <ts-commit> \
  --format markdown
```
