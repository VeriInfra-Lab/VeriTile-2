# TileScale MoE GPU comparison batch (`tilescale-moe-003`)

Retired, never requested; superseded by tilescale-moe-004 (#2413).

Protocol-1 distributed GPU request for [K-M.18 (#197)](https://github.com/VeriInfra-Lab/VeriTile-2/issues/197), [#2362](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2362), and [#2396](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2396) exercising the three landed TileScale MoE kernels on one H800 NVLink pair (`sm_90`, `gpus: 2`, `nodes: 1`, `env: tilescale` at `tile-ai/tilescale@71e71457`, `launcher: tilescale`, `repeats: 5` fresh launches per test):

1. **K-M.14 / K-M.15 `all_to_all_single_2d`**: [all_to_all_single_2d_tilescale.py](../../../../bench/tilelang/moe/all_to_all_single_2d/all_to_all_single_2d_tilescale.py) (paired with Triton-distributed D1).
2. **K-M.16 / K-M.17 `moe_reduce_rs`**: [moe_reduce_rs.py](../../../../bench/tilelang/moe/moe_reduce_rs/moe_reduce_rs.py) (paired with Triton-distributed D4).
3. **K-M.19 / K-M.20 `all_to_all_vdev_2d_offset` (`#285`)**: [all_to_all_vdev_2d_offset.py](../../../../bench/tilelang/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset.py) (paired with Triton-distributed D2).

**Supersedes:** [tilescale-moe-002](../tilescale-moe-002/README.md) (`#2393`), where all D2 (`all_to_all_vdev_2d_offset/*`) tests failed with `NameError: name 'max_tokens' is not defined`, all D4 (`moe_reduce_rs/*`) tests failed with `TypeError: ... is not a callable object` inside `tilelang.jit`, and `all_to_all_single_2d/negative_wrong_slot` was flaky on 1/10 rank-repeats. All pinned repository sources under `bench/tilelang/moe/` remain unmodified; all three repairs live solely in this batch's [harness.py](harness.py) and [judge.py](judge.py):

1. **D2 harness load adapter (`_adapt_vdev_source`):** [all_to_all_vdev_2d_offset.py](../../../../bench/tilelang/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset.py) enables `from __future__ import annotations` (PEP 563), turning `send_data: T.Tensor((max_tokens, token_stride), dtype)` and `recv_data: T.Tensor((max_tokens, token_stride), dtype)` into deferred string annotations. Because `max_tokens` and `dtype` are not referenced in `main`'s body, Python omits them from `main.__closure__`, and TileScale's `@T.prim_func` raises `NameError: name 'max_tokens' is not defined`. After verifying the unmodified pinned source SHA-256, [harness.py](harness.py) replaces that single future-import line with a comment in the temporary load copy so annotations evaluate eagerly in the enclosing factory frame (matching `all_to_all_single_2d_tilescale.py` and `example_allgather_gemm_overlapped_fixed.py`).
2. **D4 harness load adapter (`_adapt_rs_source`):** [moe_reduce_rs.py](../../../../bench/tilelang/moe/moe_reduce_rs/moe_reduce_rs.py) stacks `@tilelang.jit` directly above `@T.prim_func` inside both `moe_gather_rs_grouped_gemm_kernel` and `reduce_topk_reduce_scatter_a2a_kernel`. `@T.prim_func` returns a non-callable `tvm.tir.PrimFunc`, causing `tilelang.jit`'s `inspect.signature(...)` to raise `TypeError: ... is not a callable object`. After verifying the unmodified pinned source SHA-256, [harness.py](harness.py) comments out those two inner `@tilelang.jit` decorator lines in the temporary load copy so both factories return their `PrimFunc` directly to `tilelang.compile(..., compile_once=True, compile_group=group)` + `.initialize(allocator=allocator)`.
3. **Deterministic `all_to_all_single_2d/negative_wrong_slot`:** In `tilescale-moe-002`, `wrong_slot` changed `recv_buf[pid * MAX_M + row]` to `recv_buf[(1 - pid) * MAX_M + row]` while still waiting only on `sync_flags[pid]`. When CTA `pid == rank` passed its local `sync_flags[rank]` wait before the remote peer finished `T.put_block` into `recv_buf[(1 - rank) * MAX_M + row]`, it raced with the remote write. `tilescale-moe-003` swaps both `sync_flags[pid]` → `sync_flags[1 - pid]` and `recv_buf[pid * MAX_M + row]` → `recv_buf[(1 - pid) * MAX_M + row]`, so every CTA acquires the swapped producer rank's release before reading its slot and produces a 100% deterministic mismatch across all repeats.
4. **Judge instability rejection:** [judge.py](judge.py) rejects any repeat-varying (`flaky`) deterministic negative control or cross-front-end pair with `status: "flaky_mismatch"`, `classification: "flaky"`, `passed: False` so an unstable mutant is never counted as killed (`expected_mismatch`) or `agree`.

## Why paired `mode: dist` batches instead of `mode: agree`

Protocol-1 `mode: "agree"` ([scripts/gpurun/agree.py](../../../../scripts/gpurun/agree.py), [GpuExchangeProtocol.md §5](../../../../documents/GpuExchangeProtocol.md#agreement-requests-and-results)) executes both kernels sequentially inside one single-GPU process (`torch.cuda.set_device(0)`), refuses `ranks` and `launcher`, and requires one Python environment. Because these MoE kernels are multi-rank (`ranks: 2`) and `tilescale` (`71e71457`) and `triton-dist` (`7908e4ea`) cannot share one Python environment ([GpuExchangeProtocol.md §9](../../../../documents/GpuExchangeProtocol.md#9-hardware-and-environments)), cross-front-end agreement follows the validated paired-`dist`-batch + offline judge protocol:

- **TileScale side:** `tilescale-moe-003` (this directory)
- **Triton-distributed counterpart:** [tilescale-moe-xfe-001](../tilescale-moe-xfe-001/README.md) (`#2355`, already completed on GPU) on **byte-identical inputs** and matching output shapes/dtypes/sentinels
- **Offline cross-front-end judge:** [judge.py](judge.py) with `--triton-dist-bundle` and `--triton-dist-request-commit` (the announced [tilescale-moe-xfe-001/judge.py](../tilescale-moe-xfe-001/judge.py) is immutable and hardcodes `tilescale-moe-001`, so paired judging with `#2355` runs through this batch's [judge.py](judge.py) without re-running Triton-distributed)

## Runtime adapter notes

- Every installed `tilelang.*` module is verified against [modules.json](modules.json) (`71e71457`), and every repository kernel source (and explicit negative control mutation) is verified by exact SHA-256 before any temporary-copy adaptation or launch.
- For `moe_reduce_rs`, [harness.py](harness.py) verifies [moe_reduce_rs.py](../../../../bench/tilelang/moe/moe_reduce_rs/moe_reduce_rs.py) unmodified, applies `_adapt_rs_source` only in the temporary load directory, allocates symmetric buffers with TileScale `71e71457`'s `tilelang.tensor(..., allocator=allocator)` in identical order across ranks, compiles via `tilelang.compile(..., compile_once=True, compile_group=group)` + `.initialize(allocator=allocator)`, and preserves the repaired host reset order (`gemm_done_flag.zero_()` before `reduce_stream.wait_stream(current_stream)`) across 2 context-reused rounds.
- For `all_to_all_vdev_2d_offset`, [harness.py](harness.py) verifies [all_to_all_vdev_2d_offset.py](../../../../bench/tilelang/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset.py) unmodified and applies `_adapt_vdev_source` only in the temporary load directory before invoking `all_to_all_vdev_2d_offset_kernel(...)`.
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

`reference_outputs` in [judge.py](judge.py) is a **pure-Python re-implementation of the three kernel specifications** (not derived mechanically from Lean). Its exact outputs for all three kernels are tied by committed unit tests (`test_reference_matches_lean_witnesses` in [test_tilescale_moe_003.py](test_tilescale_moe_003.py)) to concrete Lean theorem instances and `#guard` witnesses:

1. **`all_to_all_single_2d`**: [Proofs.lean](../../../../bench/tilelang/moe/all_to_all_single_2d/Proofs.lean#L2188-L2223) (`twoRankCounts` `[[1, 2], [3, 0]]` at lines 2188–2192, `twoRankParams` `W = 2, M = 3, H = 2` at line 2194, `twoRankInit` payloads at lines 2202–2223), [TileScaleAllToAllSingle2D.lean](../../../../tests/lean/tilelang/TileScaleAllToAllSingle2D.lean#L115-L151) (`twoRank_asymmetric_witness` exact compact BF16 outputs `[11, 13], [31, 37], [41, 43], [47, 53]` on rank 0 and `[17, 19], [23, 29]` + unused tail `0` on rank 1 at lines 126–138, 151), and cross-front-end [Check.lean](../../../../bench/equiv/moe_all_to_all/Check.lean#L35-L59) (`twoRank_triton_tilescale_equiv` at lines 48–55).
2. **`moe_reduce_rs`**: [Kernels.lean](../../../../bench/tilelang/moe/moe_reduce_rs/Kernels.lean#L219-L243) (`fixtureRows` at lines 219–235, `fixtureExpected` `[[13, 19], [17, 21]]` at lines 239–243), `#guard runTwoRankTileInterp == some #[#[13.0, 19.0], #[17.0, 21.0]]` at [Kernels.lean:295](../../../../bench/tilelang/moe/moe_reduce_rs/Kernels.lean#L295), `fixture_matches_reference` and `fixture_bf16_exact` at [Kernels.lean:299-322](../../../../bench/tilelang/moe/moe_reduce_rs/Kernels.lean#L299-L322), and cross-front-end [Check.lean](../../../../bench/equiv/moe_reduce_rs/Check.lean#L56-L74) (`check_tritonDist_equiv_tileScale_fixture` at lines 70–74).
3. **`all_to_all_vdev_2d_offset`**: [Kernels.lean](../../../../bench/tilelang/moe/all_to_all_vdev_2d_offset/Kernels.lean#L211-L269) (`fixtureInSplits` `[[1, 2, 0, 1], [2, 0, 1, 1]]` at lines 219–220, `fixtureSendData` at lines 223–225, `expectedOutSplits` `[[1, 2, 2, 0], [0, 1, 1, 1]]` at lines 230–231, `expectedLocalOffsets` `[[0, 1, 3, 5], [0, 0, 1, 2]]` at lines 236–237, `expectedLocalOffsetsAlign4` `[[0, 1, 4, 6], [0, 0, 4, 5]]` at lines 239–240, `expectedRecvData` at lines 244–246, theorems `ref_outSplits_eq` / `ref_localOffsets_eq` / `ref_localOffsets_align4_eq` / `ref_empty_row_align4` at lines 251–269) and `ref_recvData_eq` + interpreter `#guard` readbacks at [Kernels.lean:474-492](../../../../bench/tilelang/moe/all_to_all_vdev_2d_offset/Kernels.lean#L474-L492).

## Validation and offline judging

```sh
# CPU-only batch self-tests (including faithful TileScale factory construction tests and paired judging):
python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilescale-moe-003 -p 'test_*.py'

# Offline dev-side judgement (standalone):
PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/tilescale-moe-003/judge.py \
  <path-to-results/tilescale-moe-003> --request-commit <ts-commit>

# Offline cross-front-end pair judgement against completed tilescale-moe-xfe-001 (#2355):
PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/tilescale-moe-003/judge.py \
  <path-to-results/tilescale-moe-003> --request-commit <ts-commit> \
  --triton-dist-bundle <path-to-results/tilescale-moe-xfe-001> --triton-dist-request-commit <td-commit>
```
