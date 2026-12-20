# TileScale D5 `moe_reduce_ar` GPU comparison batch (`tilescale-moe-ar-001`)

Protocol-1 distributed GPU batch for [K-M.22 (#287)](https://github.com/VeriInfra-Lab/VeriTile-2/issues/287) (Refs [#197](https://github.com/VeriInfra-Lab/VeriTile-2/issues/197)) exercising the fixed TileScale D5 `moe_reduce_ar` port [moe_reduce_ar.py](../../../../bench/tilelang/moe/moe_reduce_ar/moe_reduce_ar.py) directly with zero source adapters on one H800 NVLink pair (`sm_90`, `gpus: 2`, `nodes: 1`, `env: tilescale` at `tile-ai/tilescale@71e71457`, `launcher: tilescale`, `repeats: 5` fresh launches per test, `rounds: 2` context-reused rounds per repeat).

## Why paired `mode: dist` batches instead of `mode: agree`

Protocol-1 `mode: "agree"` ([scripts/gpurun/agree.py](../../../../scripts/gpurun/agree.py), [GpuExchangeProtocol.md §5](../../../../documents/GpuExchangeProtocol.md#agreement-requests-and-results)) executes both kernels sequentially inside one single-GPU process, refuses `ranks` and `launcher`, and requires one Python environment. Because D5 `moe_reduce_ar` is multi-rank (`ranks: 2`) and `tilescale` (`71e71457`) and `triton-dist` (`7908e4ea`) cannot share one Python environment ([GpuExchangeProtocol.md §9](../../../../documents/GpuExchangeProtocol.md#9-hardware-and-environments)), cross-front-end agreement runs as two paired `dist` batches on **byte-identical inputs** and matching output shapes/dtypes/sentinels:

- **TileScale side:** `tilescale-moe-ar-001` (this directory)
- **Triton-distributed counterpart:** [tilescale-moe-ar-xfe-001](../tilescale-moe-ar-xfe-001/README.md) running pinned repaired D5 [moe_reduce_ar_fixed.py](../../../../bench/dist/moe/moe_reduce_ar/moe_reduce_ar_fixed.py)
- **Offline cross-front-end judge:** [judge.py](judge.py) with `--triton-dist-bundle` and `--triton-dist-request-commit`

## Pin table

| Component | Path / Module | Pin / SHA-256 |
| --- | --- | --- |
| TileScale runtime | `tile-ai/tilescale` ([modules.json](modules.json)) | `71e71457d40ed6e6a2dad297936bfdbff21d104b` (`modules.json` SHA-256 `ee862060cd2ecb53e00826dc9f35a6955cfb02abf92353643a3ed537097f324a`) |
| TileScale D5 port | [moe_reduce_ar.py](../../../../bench/tilelang/moe/moe_reduce_ar/moe_reduce_ar.py) | `50a42e55e9f4607873f11e2c446464cde0d87bbe542d25fb334f30fdd9daacc4` |
| Triton-dist D5 counterpart | [moe_reduce_ar_fixed.py](../../../../bench/dist/moe/moe_reduce_ar/moe_reduce_ar_fixed.py) | `503ebdbe02cde28dd06a8b1cd4673717694dd7df09e3aea07839b499e2772a79` |

## Runtime notes

- Every installed `tilelang.*` module is imported via `importlib.import_module` and verified against [modules.json](modules.json) via `verify_pinned_module` before any launch.
- For `control` and `wrong_expert`, [harness.py](harness.py) verifies the pinned SHA-256 of [moe_reduce_ar.py](../../../../bench/tilelang/moe/moe_reduce_ar/moe_reduce_ar.py) and loads it directly from disk with zero source adapters. For `drop_peer_wait`, [harness.py](harness.py) verifies the unmodified source SHA-256, verifies the single `T.wait_eq(topk_done_flag[rank, src_rank], 1, ...)` anchor, and executes the mutated source from an isolated temporary directory without touching any repository file.
- Symmetric buffers (`topk_done_flag`, `symm_reduce_buffer`, `symm_output_buffer`) are allocated in identical order across both ranks via `tilelang.tensor(..., allocator=allocator)`.
- Host orchestration preserves the repaired D5 reset order across `rounds = 2` context-reused rounds: `gemm_counter`, `gemm_done_flag`, and `topk_done_flag` are zeroed, synchronized, and barriered across ranks before `reduce_stream.wait_stream(current_stream)`.
- All tests declare `"assumptions": ["A8"]` for cross-GPU system-scope `T.st` / `T.wait_eq` on `topk_done_flag`; [judge.py](judge.py) enforces DL-03 platform metadata and `platform_facts.a8_link_failures` (`p2p_native_atomic_supported`).

## Tests and predictions

| Test ID | Paired XFE test | Mode | Inputs / Role | Prediction |
| --- | --- | --- | --- | --- |
| `moe_reduce_ar/exact` | `d5_moe_reduce_ar/exact` | `exact` | `M=1024, ntokens=512, topk=2, E=4, K=64, N=128`, `int8 ∈ [-1, 1]` → `bf16` (seeds `19731`/`19732`), 2 rounds | Expected `pass` bit-for-bit (`0 ULP`; every intermediate and output integer lies in `[-256, 256]`) and `agree` with D5. |
| `moe_reduce_ar/normal` | `d5_moe_reduce_ar/normal` | `bf16-ulp` | Same shape, `bf16` normal × `0.125` (seeds `19733`/`19734`), 2 rounds | Expected `pass` and `agree` within protocol gate & BF16 ULP bound (`<= 2 ULP`). |
| `moe_reduce_ar/negative_wrong_expert` | `d5_moe_reduce_ar/exact` (mismatch control) | `exact` | Permutes `expert_index` by `(e + 1) % 4` | Deterministic negative control: expected `expected_mismatch` across all 5 repeats (`flaky` rejected). |
| `moe_reduce_ar/negative_drop_peer_wait` | — | `exact` | Drops `T.wait_eq(topk_done_flag[rank, src_rank], 1, ...)` in memory/temp copy | Observational sync negative control: `expected_mismatch` or `no_trigger` (`0/5` does not prove race freedom). |

## Judge reference provenance

`reference_outputs` in [judge.py](judge.py) is a **pure-Python reference implementation** of the `moe_reduce_ar` specification (it does NOT invoke Lean at judge runtime). Its exact post-GEMM reduction and all-reduce outputs are tied by committed CPU unit tests (`test_reference_matches_python_ref_and_lean_witnesses` in [test_tilescale_moe_ar_001.py](test_tilescale_moe_ar_001.py)) to **both**:

1. **`moe_reduce_ar_python_ref`** imported directly from [moe_reduce_ar.py](../../../../bench/tilelang/moe/moe_reduce_ar/moe_reduce_ar.py#L425-L469) (`TWO_RANK_AR_FIXTURE` → `TWO_RANK_AR_EXPECTED = [[13, 19], [13, 19]]`), and
2. **Committed Lean witnesses** in [Kernels.lean](../../../../bench/tilelang/moe/moe_reduce_ar/Kernels.lean#L224-L312) (`fixtureRows`, `fixtureExpected`, `#guard runTwoRankTileInterp == some #[#[13.0, 19.0], #[13.0, 19.0]]`, `fixture_matches_reference`, `fixture_bf16_exact`) and cross-front-end [Check.lean](../../../../bench/equiv/moe_reduce_ar/Check.lean#L72-L160) (`check_tritonDist_unified_equiv_tileScale_fixture`, `check_tritonDist_repaired8_agree_tileScale_fixture`).

## Validation and offline judging

```sh
# CPU-only batch self-tests:
python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilescale-moe-ar-001 -p 'test_*.py' -v

# Offline dev-side judgement (standalone):
PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/tilescale-moe-ar-001/judge.py \
  <path-to-results/tilescale-moe-ar-001> --request-commit <ts-commit>

# Offline cross-front-end pair judgement against tilescale-moe-ar-xfe-001:
PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/tilescale-moe-ar-001/judge.py \
  <path-to-results/tilescale-moe-ar-001> --request-commit <ts-commit> \
  --triton-dist-bundle <path-to-results/tilescale-moe-ar-xfe-001> --triton-dist-request-commit <td-commit>
```
