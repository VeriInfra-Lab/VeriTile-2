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

## Judge reference provenance

The mathematical reference used by [judge.py](judge.py) for the Triton-distributed side and paired checks (`reference_outputs`, loaded via [tilescale-moe-001/judge.py](../tilescale-moe-001/judge.py)`::classify_test`) is a **pure-Python re-implementation of the three kernel specifications** (not derived mechanically from Lean). Its exact outputs for all three kernels are tied by committed unit tests (`test_reference_matches_lean_witnesses` in [test_tilescale_moe_batches.py](test_tilescale_moe_batches.py)) to concrete Lean theorem instances and `#guard` witnesses:

1. **`all_to_all_single_2d` (D1)**: [Proofs.lean](../../../../bench/tilelang/moe/all_to_all_single_2d/Proofs.lean#L2188-L2223) (`twoRankCounts` `[[1, 2], [3, 0]]` at lines 2188–2192, `twoRankParams` `W = 2, M = 3, H = 2` at line 2194, `twoRankInit` payloads at lines 2202–2223), [TileScaleAllToAllSingle2D.lean](../../../../tests/lean/tilelang/TileScaleAllToAllSingle2D.lean#L115-L151) (`twoRank_asymmetric_witness` exact compact BF16 outputs `[11, 13], [31, 37], [41, 43], [47, 53]` on rank 0 and `[17, 19], [23, 29]` + unused tail `0` on rank 1 at lines 126–138, 151), and cross-front-end [Check.lean](../../../../bench/equiv/moe_all_to_all/Check.lean#L35-L59) (`twoRank_triton_tilescale_equiv` at lines 48–55).
2. **`moe_reduce_rs` (D4)**: [Kernels.lean](../../../../bench/tilelang/moe/moe_reduce_rs/Kernels.lean#L219-L243) (`fixtureRows` at lines 219–235, `fixtureExpected` `[[13, 19], [17, 21]]` at lines 239–243), `#guard runTwoRankTileInterp == some #[#[13.0, 19.0], #[17.0, 21.0]]` at [Kernels.lean:295](../../../../bench/tilelang/moe/moe_reduce_rs/Kernels.lean#L295), `fixture_matches_reference` and `fixture_bf16_exact` at [Kernels.lean:299-322](../../../../bench/tilelang/moe/moe_reduce_rs/Kernels.lean#L299-L322), and cross-front-end [Check.lean](../../../../bench/equiv/moe_reduce_rs/Check.lean#L56-L74) (`check_tritonDist_equiv_tileScale_fixture` at lines 70–74).
3. **`all_to_all_vdev_2d_offset` (D2)**: [Kernels.lean](../../../../bench/tilelang/moe/all_to_all_vdev_2d_offset/Kernels.lean#L211-L269) (`fixtureInSplits` `[[1, 2, 0, 1], [2, 0, 1, 1]]` at lines 219–220, `fixtureSendData` at lines 223–225, `expectedOutSplits` `[[1, 2, 2, 0], [0, 1, 1, 1]]` at lines 230–231, `expectedLocalOffsets` `[[0, 1, 3, 5], [0, 0, 1, 2]]` at lines 236–237, `expectedLocalOffsetsAlign4` `[[0, 1, 4, 6], [0, 0, 4, 5]]` at lines 239–240, `expectedRecvData` at lines 244–246, theorems `ref_outSplits_eq` / `ref_localOffsets_eq` / `ref_localOffsets_align4_eq` / `ref_empty_row_align4` at lines 251–269) and `ref_recvData_eq` + interpreter `#guard` readbacks at [Kernels.lean:474-492](../../../../bench/tilelang/moe/all_to_all_vdev_2d_offset/Kernels.lean#L474-L492).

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
