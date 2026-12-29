# TileScale D1 Standalone GPU Re-Batch (`tilescale-d1-all2all-001`)

Protocol-1 distributed GPU request for [#2601](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2601) (K-M.14 / K-M.15, [#197](https://github.com/VeriInfra-Lab/VeriTile-2/issues/197), [#193](https://github.com/VeriInfra-Lab/VeriTile-2/issues/193)) exercising ONLY the 4 D1 (`all_to_all_single_2d`) entries of [all_to_all_single_2d_tilescale.py](../../../../bench/tilelang/moe/all_to_all_single_2d/all_to_all_single_2d_tilescale.py) on one H800 NVLink pair (`sm_90`, `gpus: 2`, `nodes: 1`, `env: tilescale` at `tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`, `launcher: tilescale`, `repeats: 5` fresh launches per test, `free_memory_per_gpu_gib: 8`; **Exclusive pair: no**).

No GPU request issue is opened here and no GPU result is attached.

## Why this standalone D1-only re-batch is authored

In the combined MoE batch [tilescale-moe-004](../tilescale-moe-004/README.md) ([#2481](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2481), results commit `fd60c3896`), all 4 D1 (`all_to_all_single_2d_tilescale.py`) entries passed 5/5 repeats bit-identically and agreed with Triton-distributed D1 ([tilescale-moe-xfe-001](../tilescale-moe-xfe-001/README.md), [#2355](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2355)). However, the `tilescale-moe-004` batch judge of record exited 1 (`FAIL`) because the 7 D2 (`all_to_all_vdev_2d_offset`) and D4 (`moe_reduce_rs`) entries in the same batch hit `compile_error` (subsequently fixed and rerun in [tilescale-moe-005](../tilescale-moe-005/README.md), [#2544](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2544)).

This batch (`"supersedes": "tilescale-moe-004"`) carries forward ONLY the 4 D1 entries with their exact inputs, geometries, sentinels, and negative controls so D1 can obtain a clean exit-0 standalone and cross-front-end batch judge verdict without modifying the immutable published `tilescale-moe-004` directory.

## Held Invariants

1. **Pinned repository source (`source_sha256`):** [harness.py](harness.py) and [judge.py](judge.py) both verify the exact SHA-256 (`5e172ed470124f946b2dd64072346b953c7604d25028433b4ae56fde4e6ce9ca`) of [all_to_all_single_2d_tilescale.py](../../../../bench/tilelang/moe/all_to_all_single_2d/all_to_all_single_2d_tilescale.py) plus the exact mutated digests of `wrong_slot` and `drop_wait`; positive cases load the repository source with zero source adapters.
2. **Pinned TileScale `71e71457` runtime modules:** every installed `tilelang.*` module (15 modules in [modules.json](modules.json), SHA-256 `ee862060cd2ecb53e00826dc9f35a6955cfb02abf92353643a3ed537097f324a`) is imported via `importlib.import_module` and verified byte-for-byte before launch; neither `harness.py` nor `judge.py` has top-level GPU/ML imports (`torch`, `triton`, `triton_dist`, `tilelang`).
3. **DL-03 platform & A8 enforcement:** all 4 tests declare `"assumptions": ["A8"]`. [judge.py](judge.py) enforces `gpurun.platform_facts.require_platform` (exiting 2 on missing or invalid DL-03 metadata) and rejects any test whose `platform_facts.a8_link_failures` reports missing or false `cudaDevP2PAttrNativeAtomicSupported` (`status: "a8_violation"`, `passed: False`).
4. **Independent dev-side recomputation (`reference.kind: "none"`):** [judge.py](judge.py) regenerates `gen` inputs on the dev side, verifies `meta.json` input SHA-256s, and recomputes expected outputs independently in pure Python without trusting any GPU-side verdict.
5. **Zero sentinel residue on every output:** every rank and repeat of all 4 tests must overwrite every element of `output` (sentinel `0x7fcd`) and `topology` (sentinel `0x80000000`); any untouched sentinel fails with `status: "sentinel_untouched"`, `passed: False`.
6. **Repeat stability (5/5 fresh launches):** all positive tests and deterministic negative controls must produce identical digests across all 5 repeats (`len(distinct[key]) == 1` for every rank and output). Any repeat-varying run is rejected as `flaky` / `flaky_mismatch` (`passed: False`) and never counted as `pass`, `agree`, or `expected_mismatch`.
7. **Race-free deterministic `negative_wrong_slot`:** swaps BOTH `sync_flags[pid]` -> `sync_flags[1 - pid]` and `recv_buf[pid * MAX_M + row, 0]` -> `recv_buf[(1 - pid) * MAX_M + row, 0]` so every CTA acquires the swapped producer rank's release before reading its slot, yielding a 100% deterministic mismatch across all 5 repeats.
8. **Shared execution (`Exclusive pair: no`, `free_memory_per_gpu_gib: 8`):** no timing is measured; the 64 MiB symmetric allocator plus CUDA/TileScale/NCCL runtime context fits comfortably within 8 GiB per H800 while avoiding low-memory NCCL startup failures on partially occupied pairs.

## 4-Case Scope and Per-Case / Per-Output Pass Rules

Every test runs 2 ranks on 1 node (`ranks: 2`, `launcher: "tilescale"`, `repeats: 5`, `timeout_s: 240`, `assumptions: ["A8"]`) and produces two outputs per rank:
- `output`: `bf16 [16, 128]`, sentinel `0x7fcd`
- `topology`: `int32 [4]`, sentinel `0x80000000`, required to equal `[rank, 2, fullmesh_nvlink ∈ {0, 1}, variant_code]` (`1` = `control`, `2` = `wrong_slot`, `3` = `drop_wait`) with zero sentinel residue.

No floating-point arithmetic is performed by `all_to_all_single_2d` (pure BF16 row copy), so **every positive case and every cross-front-end `agree` pair is judged strictly bit-identical (`0 ULP`, zero tolerance)** on every element of `output` across both ranks and all 5 repeats:

| Test ID | Paired XFE test (`tilescale-moe-xfe-001`) | Inputs & Splits | `output` (`bf16[16, 128]`, `0x7fcd`) pass rule | `topology` (`int32[4]`, `0x80000000`) pass rule | Repeat & Verdict rule |
| --- | --- | --- | --- | --- | --- |
| `all_to_all_single_2d/exact` | `d1_all_to_all_single_2d/exact` | `tokens: int8[2, 8, 128]`, `seed=19701`, `[-64, 64]` -> `bf16`; splits `[[2, 5], [3, 1]]` | Strictly bit-identical (`0 ULP`, `max_abs == 0`, zero sentinel residue) vs dev reference and vs D1 XFE on ranks 0 & 1 | Zero sentinel residue; exact `[rank, 2, fullmesh ∈ {0, 1}, 1]` | `5/5` identical repeats; standalone `pass`, paired `agree` |
| `all_to_all_single_2d/normal_zero_split` | `d1_all_to_all_single_2d/normal_zero_split` | `tokens: bf16[2, 8, 128]`, `seed=19702`; splits `[[1, 4], [6, 0]]` (zero-split route) | Strictly bit-identical (`0 ULP`, `max_abs == 0`, zero sentinel residue) vs dev reference and vs D1 XFE on ranks 0 & 1 | Zero sentinel residue; exact `[rank, 2, fullmesh ∈ {0, 1}, 1]` | `5/5` identical repeats; standalone `pass`, paired `agree` |
| `all_to_all_single_2d/negative_wrong_slot` | `d1_all_to_all_single_2d/exact` (mismatch control) | Same `tokens` & splits as `exact`; synchronized `wrong_slot` source mutant | Zero sentinel residue; must mismatch positive reference (and D1 XFE) AND match mutated `wrong_slot` reference bit-identically (`0 ULP`) on both ranks | Zero sentinel residue; exact `[rank, 2, fullmesh ∈ {0, 1}, 2]` | `5/5` identical repeats (flaky rejected); standalone & paired `expected_mismatch` |
| `all_to_all_single_2d/negative_drop_wait` | — | Same `tokens` & splits as `exact`; `drop_wait` mutant removing `T.wait_eq(sync_flags[pid], 1, ...)` | Zero sentinel residue; observational sync control (`expected_mismatch` if any repeat mismatches positive reference, or `no_trigger` if 5/5 match; `0/5` does not prove race freedom) | Zero sentinel residue; exact `[rank, 2, fullmesh ∈ {0, 1}, 3]` | A8 and sentinel checks enforced; `expected_mismatch` or `no_trigger` both pass |

## Why paired `mode: dist` batches instead of `mode: agree`

Protocol-1 `mode: "agree"` ([scripts/gpurun/agree.py](../../../../scripts/gpurun/agree.py), [GpuExchangeProtocol.md §5](../../../../documents/GpuExchangeProtocol.md#agreement-requests-and-results)) executes both kernels sequentially inside one single-GPU process, refuses `ranks` and `launcher`, and requires one Python environment. Because D1 is multi-rank (`ranks: 2`) and `tilescale` (`71e71457`) and `triton-dist` (`7908e4ea`) cannot share one environment ([GpuExchangeProtocol.md §9](../../../../documents/GpuExchangeProtocol.md#9-hardware-and-environments)), cross-front-end agreement pairs this batch offline via [judge.py](judge.py) (`--triton-dist-bundle`) with the completed Triton-distributed D1 results in [tilescale-moe-xfe-001](../tilescale-moe-xfe-001/README.md) (`#2355`) on byte-identical inputs.

## Lean Theorems vs GPU Test Geometry

- **Source status:** Pinned TileScale (`71e71457`) has no `all_to_all_single_2d` kernel; [all_to_all_single_2d_tilescale.py](../../../../bench/tilelang/moe/all_to_all_single_2d/all_to_all_single_2d_tilescale.py) is a project-authored TileScale port matching repaired Triton-distributed D1 (`all_to_all_single_2d_fixed.py`).
- **Lean theorems on `main`:**
  - [Proofs.lean](../../../../bench/tilelang/moe/all_to_all_single_2d/Proofs.lean): parametric S4 + S7 correctness (`launch_correct`) for arbitrary `p : Params` (`p.FitsCapacity`, `0 < p.H`) and cleared flags (`FreshFlags`), plus negative theorems `noWait_dataRace_and_wrong_output` and `gpuScope_no_syncEdge_and_dataRace`.
  - [TileScaleAllToAllSingle2D.lean](../../../../tests/lean/tilelang/TileScaleAllToAllSingle2D.lean#L115-L151): concrete two-rank asymmetric witness `twoRank_asymmetric_witness` (`W = 2, M = 3, H = 2`, splits `[[1, 2], [3, 0]]`, exact BF16 outputs `[11, 13], [31, 37], [41, 43], [47, 53]` on rank 0 and `[17, 19], [23, 29]` + zero tail on rank 1).
  - [Check.lean](../../../../bench/equiv/moe_all_to_all/Check.lean#L35-L59): cross-front-end equivalence witness `twoRank_triton_tilescale_equiv`.
- **Transcription and geometry boundary:**
  - The S4 `Dist.Launch` in `bench/tilelang/moe/all_to_all_single_2d/Kernels.lean` is a hand-written transcription paired with verbatim `tilescale { ... }` quotations checked by `check_sources.py` (`#1606` automated lowering to `Dist.Launch` is not implemented).
  - The concrete Lean witness `twoRank_asymmetric_witness` uses `W = 2, M = 3, H = 2` (`splits = [[1, 2], [3, 0]]`), whereas this GPU batch runs larger geometries `W = 2, MAX_M = 8, HIDDEN_DIM = 128` (`splits = [[2, 5], [3, 1]]` and `[[1, 4], [6, 0]]`) on 2 H800 GPUs. Both GPU geometries satisfy `p.FitsCapacity` (`sum(splits[r]) <= MAX_M`, `0 < HIDDEN_DIM`).
  - `negative_drop_wait` directly mirrors `noWait_dataRace_and_wrong_output` (removing `T.wait_eq(sync_flags[pid], 1, ...)`). `negative_wrong_slot` is a deterministic data-routing mutant (swapping both `sync_flags[pid]` and `recv_buf[pid * MAX_M + row]`) rather than a data-race mutant.

## Judge Reference Provenance

`reference_outputs` in [judge.py](judge.py) is a **pure-Python re-implementation of the D1 two-phase specification** (not mechanically extracted from Lean). Its exact outputs are tied by committed CPU unit tests (`test_reference_matches_lean_witness_and_source_reference` in [test_tilescale_d1_all2all_001.py](test_tilescale_d1_all2all_001.py)) to both `twoRank_asymmetric_witness` in [TileScaleAllToAllSingle2D.lean](../../../../tests/lean/tilelang/TileScaleAllToAllSingle2D.lean#L115-L151) and `reference_all_to_all_single_2d` in [all_to_all_single_2d_tilescale.py](../../../../bench/tilelang/moe/all_to_all_single_2d/all_to_all_single_2d_tilescale.py).

## Offline Reproduction and Judging

```sh
B=experiments/interp_gpu/batches/tilescale-d1-all2all-001

# 1. Verify batch.json pins, source SHA-256, modules.json pin, and gpurun dist schema:
python3 -B "$B/harness.py" --check

# 2. CPU-only unit tests (harness shims, pin checks, Lean witness tie, synthetic bundle judging):
python3 -B -m unittest discover -s "$B" -p 'test_*.py' -v

# 3. After the GPU bundle lands on gpu-results, verify DL-03 platform metadata and judge standalone:
PYTHONPATH=scripts python3 -B -m gpurun check-platform "$B" <path-to-results/tilescale-d1-all2all-001> &&
PYTHONPATH=scripts python3 -B "$B/judge.py" <path-to-results/tilescale-d1-all2all-001> \
  --request-commit <40-hex-ts-commit> --format markdown

# 4. Offline cross-front-end pair judgement against completed tilescale-moe-xfe-001 (#2355):
PYTHONPATH=scripts python3 -B "$B/judge.py" <path-to-results/tilescale-d1-all2all-001> \
  --request-commit <40-hex-ts-commit> \
  --triton-dist-bundle <path-to-results/tilescale-moe-xfe-001> \
  --triton-dist-request-commit <40-hex-td-commit> --format markdown
```
