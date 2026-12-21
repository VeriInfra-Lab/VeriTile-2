# TileScale D5 `moe_reduce_ar` GPU comparison batch (`tilescale-moe-ar-002`)

Protocol-1 distributed GPU batch for [K-M.18 (#197)](https://github.com/VeriInfra-Lab/VeriTile-2/issues/197) and [K-M.22 (#287)](https://github.com/VeriInfra-Lab/VeriTile-2/issues/287), superseding [tilescale-moe-ar-001](../tilescale-moe-ar-001/README.md) ([#2486](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2486)), exercising the repaired TileScale D5 `moe_reduce_ar` port [moe_reduce_ar.py](../../../../bench/tilelang/moe/moe_reduce_ar/moe_reduce_ar.py) directly with zero source adapters on one H800 NVLink pair (`sm_90`, `gpus: 2`, `nodes: 1`, `env: tilescale` at `tile-ai/tilescale@71e71457`, `launcher: tilescale`, `repeats: 5` fresh launches per test, `rounds: 2` context-reused rounds per repeat).

- **Supersedes:** `tilescale-moe-ar-001` (`#2486`, judgment `7901921374`, results `8e35d0f5` on `fork/gpu-results`).
- **Exclusive pair: no** (no timing measured, small tensors; may share a partially occupied NVLink pair per owner list 63 item 5).
- **Triton-distributed counterpart (`#2487`):** [tilescale-moe-ar-xfe-001](../tilescale-moe-ar-xfe-001/README.md) (results `ffd7a1a0`, **PASSED** `5/5` bit-identical, `0 ULP`) does **not** need to rerun; `tilescale-moe-ar-002` keeps exact byte-identical inputs and matching output shapes/dtypes/sentinels for offline paired judging via [judge.py](judge.py).

## Why `tilescale-moe-ar-002` supersedes `tilescale-moe-ar-001` (`#2486`)

In `#2486`, all four rows of `tilescale-moe-ar-001` failed with `compile_error` inside `moe_gather_ar_grouped_gemm_kernel`:
`tvm.error.InternalError: Check failed: (it != map_.end()) is false: Cannot find role for stmt: tirx.Bind` at `src/cuda/transform/multi_version_buffer_rewriter.cc:144` (`WarpSpecializedRoleMarker_::GetRole`).

Two TileScale `71e71457` compilation fixes were applied directly in [moe_reduce_ar.py](../../../../bench/tilelang/moe/moe_reduce_ar/moe_reduce_ar.py) (preserving its exact 469-line count and all `check_sources.py --self-test` correspondence anchors) and in [harness.py](harness.py):

1. **No `tirx.Bind` inside `T.Pipelined` / `T.Parallel` + disable warp specialization:** Inlined `gather_index[pid_m * BLOCK_M + i]` inside `moe_gather_ar_grouped_gemm_kernel` (lines 170–171 and 180–181) so no `tirx.Bind` is emitted inside the pipelined loop, and updated [harness.py](harness.py) to compile both kernels with `pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}` (matching pinned TileScale `71e71457` `src/cuda/transform/producer_consumer_ws.cc:3008-3011` and `examples/fusedmoe/example_fusedmoe_tilelang.py:11,91`).
2. **`uint32` `gemm_counter` for `T.atom_add`:** Changed `gemm_counter` from `"int32"` / `torch.int32` to `"uint32"` / `torch.uint32` in [moe_reduce_ar.py](../../../../bench/tilelang/moe/moe_reduce_ar/moe_reduce_ar.py) (lines 92 and 149) and [harness.py](harness.py), and cast the `uint32` return of `T.atom_add` via `T.cast(old_cnt, "int32") == tiles_per_group - 1` (line 192), matching `tilelang/language/distributed/comm.py:122-126`, `src/tl_templates/cuda/distributed/atomic.h:29-36`, and `src/cuda/codegen/codegen_cuda.cc:2678-2686` (while `T.st` in `ldst.h:198-212` accepts separate `P`/`T`).

## Why paired `mode: dist` batches instead of `mode: agree`

Protocol-1 `mode: "agree"` ([scripts/gpurun/agree.py](../../../../scripts/gpurun/agree.py), [GpuExchangeProtocol.md §5](../../../../documents/GpuExchangeProtocol.md#agreement-requests-and-results)) executes both kernels sequentially inside one single-GPU process, refuses `ranks` and `launcher`, and requires one Python environment. Because D5 `moe_reduce_ar` is multi-rank (`ranks: 2`) and `tilescale` (`71e71457`) and `triton-dist` (`7908e4ea`) cannot share one Python environment ([GpuExchangeProtocol.md §9](../../../../documents/GpuExchangeProtocol.md#9-hardware-and-environments)), cross-front-end agreement runs as two paired `dist` batches on **byte-identical inputs** and matching output shapes/dtypes/sentinels:

- **TileScale side:** `tilescale-moe-ar-002` (this directory)
- **Triton-distributed counterpart:** [tilescale-moe-ar-xfe-001](../tilescale-moe-ar-xfe-001/README.md) (`#2487`, already completed and passed) running pinned repaired D5 [moe_reduce_ar_fixed.py](../../../../bench/dist/moe/moe_reduce_ar/moe_reduce_ar_fixed.py)
- **Offline cross-front-end judge:** [judge.py](judge.py) with `--triton-dist-bundle` and `--triton-dist-request-commit`

## Pin table

| Component | Path / Module | Pin / SHA-256 |
| --- | --- | --- |
| TileScale runtime | `tile-ai/tilescale` ([modules.json](modules.json)) | `71e71457d40ed6e6a2dad297936bfdbff21d104b` (`modules.json` SHA-256 `ee862060cd2ecb53e00826dc9f35a6955cfb02abf92353643a3ed537097f324a`) |
| TileScale D5 port | [moe_reduce_ar.py](../../../../bench/tilelang/moe/moe_reduce_ar/moe_reduce_ar.py) | `26d0507e15f16ce99631b1f6a3639bd7e822ceb9e06e12d960b6dee4a1ff96d1` |
| Triton-dist D5 counterpart | [moe_reduce_ar_fixed.py](../../../../bench/dist/moe/moe_reduce_ar/moe_reduce_ar_fixed.py) | `503ebdbe02cde28dd06a8b1cd4673717694dd7df09e3aea07839b499e2772a79` |

## Runtime notes

- Every installed `tilelang.*` module is imported via `importlib.import_module` and verified against [modules.json](modules.json) via `verify_pinned_module` before any launch.
- For `control` and `wrong_expert`, [harness.py](harness.py) verifies the pinned SHA-256 of [moe_reduce_ar.py](../../../../bench/tilelang/moe/moe_reduce_ar/moe_reduce_ar.py) and loads it directly from disk with zero source adapters. For `drop_peer_wait`, [harness.py](harness.py) verifies the unmodified source SHA-256, verifies the single `T.wait_eq(topk_done_flag[rank, src_rank], 1, ...)` anchor, and executes the mutated source from an isolated temporary directory without touching any repository file.
- Both kernels compile via `tilelang.compile(..., compile_once=True, compile_group=group, pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True})` + `.initialize(allocator=allocator)`.
- Symmetric buffers (`topk_done_flag`, `symm_reduce_buffer`, `symm_output_buffer`) are allocated in identical order across both ranks via `tilelang.tensor(..., allocator=allocator)`. `gemm_counter` is allocated as `torch.uint32`.
- Host orchestration preserves the repaired D5 reset order across `rounds = 2` context-reused rounds: `gemm_counter`, `gemm_done_flag`, and `topk_done_flag` are zeroed, synchronized, and barriered across ranks before `reduce_stream.wait_stream(current_stream)`.
- All tests declare `"assumptions": ["A8"]` for cross-GPU system-scope `T.st` / `T.wait_eq` on `topk_done_flag`; [judge.py](judge.py) enforces DL-03 platform metadata and `platform_facts.a8_link_failures` (`p2p_native_atomic_supported`).

## Tests and pre-run predictions

| Test ID | Paired XFE test | Mode | Inputs / Role | Prediction |
| --- | --- | --- | --- | --- |
| `moe_reduce_ar/exact` | `d5_moe_reduce_ar/exact` | `exact` | `M=1024, ntokens=512, topk=2, E=4, K=64, N=128`, `int8 ∈ [-1, 1]` → `bf16` (seeds `19731`/`19732`), 2 rounds | Expected `pass` bit-for-bit (`0 ULP`; every intermediate and output integer lies in `[-256, 256]`) and `agree` with D5. |
| `moe_reduce_ar/normal` | `d5_moe_reduce_ar/normal` | `bf16-ulp` | Same shape, `bf16` normal × `0.125` (seeds `19733`/`19734`), 2 rounds | Expected `pass` and `agree` within protocol gate & BF16 ULP bound (`<= 2 ULP`). |
| `moe_reduce_ar/negative_wrong_expert` | `d5_moe_reduce_ar/exact` (mismatch control) | `exact` | Permutes `expert_index` by `(e + 1) % 4` | Deterministic negative control: expected `expected_mismatch` across all 5 repeats (`flaky` rejected). |
| `moe_reduce_ar/negative_drop_peer_wait` | — | `exact` | Drops `T.wait_eq(topk_done_flag[rank, src_rank], 1, ...)` in memory/temp copy | Observational sync negative control: `expected_mismatch` or `no_trigger` (`0/5` does not prove race freedom). |

## Judge reference provenance

`reference_outputs` in [judge.py](judge.py) is a **pure-Python reference implementation** of the `moe_reduce_ar` specification (it does NOT invoke Lean at judge runtime). Its exact post-GEMM reduction and all-reduce outputs are tied by committed CPU unit tests (`test_reference_matches_python_ref_and_lean_witnesses` in [test_tilescale_moe_ar_002.py](test_tilescale_moe_ar_002.py)) to **both**:

1. **`moe_reduce_ar_python_ref`** imported directly from [moe_reduce_ar.py](../../../../bench/tilelang/moe/moe_reduce_ar/moe_reduce_ar.py#L425-L469) (`TWO_RANK_AR_FIXTURE` → `TWO_RANK_AR_EXPECTED = [[13, 19], [13, 19]]`), and
2. **Committed Lean witnesses** in [Kernels.lean](../../../../bench/tilelang/moe/moe_reduce_ar/Kernels.lean#L224-L312) (`fixtureRows`, `fixtureExpected`, `#guard runTwoRankTileInterp == some #[#[13.0, 19.0], #[13.0, 19.0]]`, `fixture_matches_reference`, `fixture_bf16_exact`) and cross-front-end [Check.lean](../../../../bench/equiv/moe_reduce_ar/Check.lean#L72-L160) (`check_tritonDist_unified_equiv_tileScale_fixture`, `check_tritonDist_repaired8_agree_tileScale_fixture`).

## Validation and offline judging

```sh
# CPU-only batch self-tests:
python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilescale-moe-ar-002 -p 'test_*.py' -v

# Offline dev-side judgement (standalone):
PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/tilescale-moe-ar-002/judge.py \
  <path-to-results/tilescale-moe-ar-002> --request-commit <ts-commit>

# Offline cross-front-end pair judgement against already-passed tilescale-moe-ar-xfe-001 (#2487):
PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/tilescale-moe-ar-002/judge.py \
  <path-to-results/tilescale-moe-ar-002> --request-commit <ts-commit> \
  --triton-dist-bundle <path-to-results/tilescale-moe-ar-xfe-001> --triton-dist-request-commit <td-commit>
```

## Superseded gate suite (`#2413` precedent)

Following the [#2413](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2413) precedent (`tilescale-moe-004` replacing superseded `tilescale-moe-002` in [scripts/local_gate.sh](../../../../scripts/local_gate.sh)), the superseded [tilescale-moe-ar-001/test_tilescale_moe_ar_001.py](../tilescale-moe-ar-001/test_tilescale_moe_ar_001.py) gate entry is replaced by [test_tilescale_moe_ar_002.py](test_tilescale_moe_ar_002.py) rather than re-pinned in place: `tilescale-moe-ar-001/` is immutable after GPU publication (`#2486`) and pins the pre-fix `moe_reduce_ar.py` SHA-256 (`50a42e55…`). [test_tilescale_moe_ar_002.py](test_tilescale_moe_ar_002.py) preserves all coverage of `tilescale-moe-ar-xfe-001`, paired cross-front-end judging, `#2490` mutation guards, and adds independent `#2486` regression tests.
