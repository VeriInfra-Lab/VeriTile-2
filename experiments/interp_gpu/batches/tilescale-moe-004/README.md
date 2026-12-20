# TileScale MoE GPU comparison batch (`tilescale-moe-004`)

Protocol-1 distributed GPU request for [K-M.18 (#197)](https://github.com/VeriInfra-Lab/VeriTile-2/issues/197), [#2362](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2362), [#2396](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2396), and [#2413](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2413) exercising the three landed TileScale MoE kernels on one H800 NVLink pair (`sm_90`, `gpus: 2`, `nodes: 1`, `env: tilescale` at `tile-ai/tilescale@71e71457`, `launcher: tilescale`, `repeats: 5` fresh launches per test):

1. **K-M.14 / K-M.15 `all_to_all_single_2d`**: [all_to_all_single_2d_tilescale.py](../../../../bench/tilelang/moe/all_to_all_single_2d/all_to_all_single_2d_tilescale.py) (paired with Triton-distributed D1).
2. **K-M.16 / K-M.17 `moe_reduce_rs`**: [moe_reduce_rs.py](../../../../bench/tilelang/moe/moe_reduce_rs/moe_reduce_rs.py) (paired with Triton-distributed D4).
3. **K-M.19 / K-M.20 `all_to_all_vdev_2d_offset` (`#285`)**: [all_to_all_vdev_2d_offset.py](../../../../bench/tilelang/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset.py) (paired with Triton-distributed D2).

**Supersedes:** [tilescale-moe-002](../tilescale-moe-002/README.md) (`#2393`). `tilescale-moe-003` (`#2396`, PR `#2403`) was never requested on GPU and `tilescale-moe-004` replaces it. In `#2413`, all four project-written TileScale MoE ports under `bench/tilelang/moe/` were fixed directly in place (preserving exact line counts and `REPORT.md` line citations):

1. **Direct D2 & D3 source fix (no harness adapter):** [all_to_all_vdev_2d_offset.py](../../../../bench/tilelang/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset.py) (line 35) and [all_to_all_vdev_2d_offset_inter_node.py](../../../../bench/tilelang/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node.py) (line 47) replace `from __future__ import annotations` with a 1-line comment so `T.Tensor(...)` parameter annotations evaluate eagerly in the enclosing factory frame before `@T.prim_func` runs. [harness.py](harness.py) verifies the updated pinned SHA-256 and loads [all_to_all_vdev_2d_offset.py](../../../../bench/tilelang/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset.py) directly with zero source adaptation.
2. **Direct D4 & D5 source fix (no harness adapter):** [moe_reduce_rs.py](../../../../bench/tilelang/moe/moe_reduce_rs/moe_reduce_rs.py) (lines 128 and 221) and [moe_reduce_ar.py](../../../../bench/tilelang/moe/moe_reduce_ar/moe_reduce_ar.py) (lines 141 and 236) replace each inner `@tilelang.jit` stacked above `@T.prim_func` with a 1-line comment so every factory returns its `PrimFunc` directly for `tilelang.compile(..., compile_once=True, compile_group=group)` + `.initialize(allocator=allocator)`. [harness.py](harness.py) verifies the updated pinned SHA-256 and loads [moe_reduce_rs.py](../../../../bench/tilelang/moe/moe_reduce_rs/moe_reduce_rs.py) directly with zero source adaptation.
3. **Deterministic `all_to_all_single_2d/negative_wrong_slot`:** In `tilescale-moe-002`, `wrong_slot` changed `recv_buf[pid * MAX_M + row]` to `recv_buf[(1 - pid) * MAX_M + row]` while still waiting only on `sync_flags[pid]`, racing with the peer's `T.put_block` into `recv_buf[(1 - rank) * MAX_M + row]`. `tilescale-moe-004` retains the synchronized mutation swapping both `sync_flags[pid]` → `sync_flags[1 - pid]` and `recv_buf[pid * MAX_M + row]` → `recv_buf[(1 - pid) * MAX_M + row]`, so every CTA acquires the swapped producer rank's release before reading its slot and produces a 100% deterministic mismatch across all repeats.
4. **Judge instability rejection:** [judge.py](judge.py) rejects any repeat-varying (`flaky`) deterministic negative control or cross-front-end pair with `status: "flaky_mismatch"`, `classification: "flaky"`, `passed: False` so an unstable mutant is never counted as killed (`expected_mismatch`) or `agree`.

## Why paired `mode: dist` batches instead of `mode: agree`

Protocol-1 `mode: "agree"` ([scripts/gpurun/agree.py](../../../../scripts/gpurun/agree.py), [GpuExchangeProtocol.md §5](../../../../documents/GpuExchangeProtocol.md#agreement-requests-and-results)) executes both kernels sequentially inside one single-GPU process (`torch.cuda.set_device(0)`), refuses `ranks` and `launcher`, and requires one Python environment. Because these MoE kernels are multi-rank (`ranks: 2`) and `tilescale` (`71e71457`) and `triton-dist` (`7908e4ea`) cannot share one Python environment ([GpuExchangeProtocol.md §9](../../../../documents/GpuExchangeProtocol.md#9-hardware-and-environments)), cross-front-end agreement follows the validated paired-`dist`-batch + offline judge protocol:

- **TileScale side:** `tilescale-moe-004` (this directory)
- **Triton-distributed counterpart:** [tilescale-moe-xfe-001](../tilescale-moe-xfe-001/README.md) (`#2355`, already completed on GPU) on **byte-identical inputs** and matching output shapes/dtypes/sentinels
- **Offline cross-front-end judge:** [judge.py](judge.py) with `--triton-dist-bundle` and `--triton-dist-request-commit` (the announced [tilescale-moe-xfe-001/judge.py](../tilescale-moe-xfe-001/judge.py) is immutable and hardcodes `tilescale-moe-001`, so paired judging with `#2355` runs through this batch's [judge.py](judge.py) without re-running Triton-distributed)

## Runtime adapter notes

- Every installed `tilelang.*` module is verified against [modules.json](modules.json) (`71e71457`), and every repository kernel source (and explicit negative control mutation) is verified by exact SHA-256 before loading or launch.
- For `moe_reduce_rs`, [harness.py](harness.py) verifies and loads [moe_reduce_rs.py](../../../../bench/tilelang/moe/moe_reduce_rs/moe_reduce_rs.py) directly (zero source adapter), allocates symmetric buffers with TileScale `71e71457`'s `tilelang.tensor(..., allocator=allocator)` in identical order across ranks, compiles via `tilelang.compile(..., compile_once=True, compile_group=group)` + `.initialize(allocator=allocator)`, and preserves the repaired host reset order (`gemm_done_flag.zero_()` before `reduce_stream.wait_stream(current_stream)`) across 2 context-reused rounds.
- For `all_to_all_vdev_2d_offset`, [harness.py](harness.py) verifies and loads [all_to_all_vdev_2d_offset.py](../../../../bench/tilelang/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset.py) directly (zero source adapter) before invoking `all_to_all_vdev_2d_offset_kernel(...)`.
- All TileScale MoE kernels rely on cross-GPU system-scope `T.st` / `T.wait_eq` on peer-visible symmetric memory and therefore declare `"assumptions": ["A8"]`; [judge.py](judge.py) enforces DL-03 platform evidence and `platform_facts.a8_link_failures` (`p2p_native_atomic_supported`).

## Tests and predictions

| Test ID | Paired XFE test | Mode | Inputs / Role | Prediction |
| --- | --- | --- | --- | --- |
| `all_to_all_single_2d/exact` | `d1_all_to_all_single_2d/exact` | `exact` | `MAX_M=8, H=128`, splits `[[2,5],[3,1]]`, `int8 ∈ [-64,64]` → `bf16` (seed `19701`) | Expected `pass` bit-for-bit (`0 ULP`) and `agree` with D1. |
| `all_to_all_single_2d/normal_zero_split` | `d1_all_to_all_single_2d/normal_zero_split` | `exact` | `MAX_M=8, H=128`, splits `[[1,4],[6,0]]`, `bf16` normal (seed `19702`) | Expected `pass` bit-for-bit (`0 ULP`, zero-split route) and `agree` with D1. |
| `all_to_all_single_2d/negative_wrong_slot` | `d1_all_to_all_single_2d/exact` (mismatch control) | `exact` | Swaps `sync_flags[pid]` → `sync_flags[1-pid]` and `recv_buf[pid*MAX_M+row]` → `recv_buf[(1-pid)*MAX_M+row]` | Deterministic negative control (race-free): expected `expected_mismatch` against reference & D1 on 100% of repeats. |
| `all_to_all_single_2d/negative_drop_wait` | — | `exact` | Drops `T.wait_eq(sync_flags[pid], 1, ...)` | Observational sync negative control: `expected_mismatch` or `no_trigger` (0/5 does not prove race freedom). |
| `moe_reduce_rs/exact` | `d4_moe_reduce_rs/exact` | `exact` | `M=1024, ntokens=512, topk=2, E=4, K=64, N=128`, `int8 ∈ [-1,1]` → `bf16` (seeds `19711`/`19712`), 2 rounds | Expected `pass` bit-for-bit (every sum in `[-256, 256]`) and `agree` with D4. |
| `moe_reduce_rs/normal` | `d4_moe_reduce_rs/normal` | `bf16-ulp` | Same shape, `bf16` normal × `0.125` (seeds `19713`/`19714`), 2 rounds | Expected `pass` and `agree` within protocol gate & BF16 ULP bound (`<= 2 ULP`). |
| `moe_reduce_rs/negative_wrong_expert` | `d4_moe_reduce_rs/exact` (mismatch control) | `exact` | Shifts `expert_index` by `(e + 1) % 4` | Deterministic negative control: expected `expected_mismatch` against reference & D4. |
| `moe_reduce_rs/negative_drop_peer_wait` | — | `exact` | Drops `T.wait_eq(symm_ready[rank, src_rank], 1, ...)` | Observational sync negative control: `expected_mismatch` or `no_trigger`. |
| `all_to_all_vdev_2d_offset/exact_flat` | `d2_all_to_all_vdev_2d_offset/exact_flat` | `exact` | `ne=2, stride=64, major_align=1`, splits `[[1,2,0,1],[2,0,1,1]]`, `int8 ∈ [-64,64]` → `bf16` (seed `19721`) | Expected `pass` bit-for-bit on `recv_data`, `local_split_offset`, `out_splits` and `agree` with D2. |
| `all_to_all_vdev_2d_offset/aligned4_normal` | `d2_all_to_all_vdev_2d_offset/aligned4_normal` | `exact` | Same splits, `major_align=4`, `bf16` normal (seed `19722`) | Expected `pass` bit-for-bit (aligned offsets `[0,1,4,6]` / `[0,0,4,5]`) and `agree` with D2. |
| `all_to_all_vdev_2d_offset/negative_wrong_splits` | `d2_all_to_all_vdev_2d_offset/exact_flat` (mismatch control) | `exact` | Permuted splits `[[2,1,1,0],[0,2,1,1]]` | Deterministic negative control: expected `expected_mismatch` against reference & D2. |

## Judge reference provenance

`reference_outputs` in [judge.py](judge.py) is a **pure-Python re-implementation of the three kernel specifications** (not derived mechanically from Lean). Its exact outputs for all three kernels are tied by committed unit tests (`test_reference_matches_lean_witnesses` in [test_tilescale_moe_004.py](test_tilescale_moe_004.py)) to concrete Lean theorem instances and `#guard` witnesses:

1. **`all_to_all_single_2d`**: [Proofs.lean](../../../../bench/tilelang/moe/all_to_all_single_2d/Proofs.lean#L2188-L2223) (`twoRankCounts` `[[1, 2], [3, 0]]` at lines 2188–2192, `twoRankParams` `W = 2, M = 3, H = 2` at line 2194, `twoRankInit` payloads at lines 2202–2223), [TileScaleAllToAllSingle2D.lean](../../../../tests/lean/tilelang/TileScaleAllToAllSingle2D.lean#L115-L151) (`twoRank_asymmetric_witness` exact compact BF16 outputs `[11, 13], [31, 37], [41, 43], [47, 53]` on rank 0 and `[17, 19], [23, 29]` + unused tail `0` on rank 1 at lines 126–138, 151), and cross-front-end [Check.lean](../../../../bench/equiv/moe_all_to_all/Check.lean#L35-L59) (`twoRank_triton_tilescale_equiv` at lines 48–55).
2. **`moe_reduce_rs`**: [Kernels.lean](../../../../bench/tilelang/moe/moe_reduce_rs/Kernels.lean#L219-L243) (`fixtureRows` at lines 219–235, `fixtureExpected` `[[13, 19], [17, 21]]` at lines 239–243), `#guard runTwoRankTileInterp == some #[#[13.0, 19.0], #[17.0, 21.0]]` at [Kernels.lean:295](../../../../bench/tilelang/moe/moe_reduce_rs/Kernels.lean#L295), `fixture_matches_reference` and `fixture_bf16_exact` at [Kernels.lean:299-322](../../../../bench/tilelang/moe/moe_reduce_rs/Kernels.lean#L299-L322), and cross-front-end [Check.lean](../../../../bench/equiv/moe_reduce_rs/Check.lean#L56-L74) (`check_tritonDist_equiv_tileScale_fixture` at lines 70–74).
3. **`all_to_all_vdev_2d_offset`**: [Kernels.lean](../../../../bench/tilelang/moe/all_to_all_vdev_2d_offset/Kernels.lean#L211-L269) (`fixtureInSplits` `[[1, 2, 0, 1], [2, 0, 1, 1]]` at lines 219–220, `fixtureSendData` at lines 223–225, `expectedOutSplits` `[[1, 2, 2, 0], [0, 1, 1, 1]]` at lines 230–231, `expectedLocalOffsets` `[[0, 1, 3, 5], [0, 0, 1, 2]]` at lines 236–237, `expectedLocalOffsetsAlign4` `[[0, 1, 4, 6], [0, 0, 4, 5]]` at lines 239–240, `expectedRecvData` at lines 244–246, theorems `ref_outSplits_eq` / `ref_localOffsets_eq` / `ref_localOffsets_align4_eq` / `ref_empty_row_align4` at lines 251–269) and `ref_recvData_eq` + interpreter `#guard` readbacks at [Kernels.lean:474-492](../../../../bench/tilelang/moe/all_to_all_vdev_2d_offset/Kernels.lean#L474-L492).

## Validation and offline judging

```sh
# CPU-only batch self-tests (including all-four-port decorator-order tests, adapter-free harness build, and paired judging):
python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilescale-moe-004 -p 'test_*.py'

# Offline dev-side judgement (standalone):
PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/tilescale-moe-004/judge.py \
  <path-to-results/tilescale-moe-004> --request-commit <ts-commit>

# Offline cross-front-end pair judgement against completed tilescale-moe-xfe-001 (#2355):
PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/tilescale-moe-004/judge.py \
  <path-to-results/tilescale-moe-004> --request-commit <ts-commit> \
  --triton-dist-bundle <path-to-results/tilescale-moe-xfe-001> --triton-dist-request-commit <td-commit>
```

## Superseded and retired gate suites

Following review `7885118257` item 7, the superseded TileScale MoE batch self-tests were removed from [scripts/local_gate.sh](../../../../scripts/local_gate.sh) rather than re-pinned:

- [tilescale-moe-xfe-001/test_tilescale_moe_batches.py](../tilescale-moe-xfe-001/test_tilescale_moe_batches.py) (`#2355`, pinning pre-`#2413` `tilescale-moe-001` source SHAs), [tilescale-moe-002/test_tilescale_moe_002.py](../tilescale-moe-002/test_tilescale_moe_002.py) (`#2393`, pinning pre-`#2413` source SHAs), and retired never-requested [tilescale-moe-003/test_tilescale_moe_003.py](../tilescale-moe-003/test_tilescale_moe_003.py) (`#2396`) cannot be re-pinned in place: published GPU batch directories (`tilescale-moe-001`, `tilescale-moe-xfe-001`, `tilescale-moe-002`) are immutable after GPU publication, and `tilescale-moe-003` was retired before any GPU request (decision `7886117070`).
- [test_tilescale_moe_004.py](test_tilescale_moe_004.py) replaces those three gate entries and preserves their coverage: it verifies all four `#2413` fixed ports (including decorator-order and pre-fix failure proofs), checks `F2 (tilescale-moe-xfe-001)` row/input/output parity (`test_byte_identical_input_and_output_alignment`, `test_triton_dist_harness_mock_execution_and_tamper_rejection`, and `test_judge_rejects_forbidden_outcome_for_every_xfe_row_and_output`), and exercises paired cross-front-end judging against `tilescale-moe-xfe-001` (`test_judge_standalone_paired_cli_and_markdown_report`).
