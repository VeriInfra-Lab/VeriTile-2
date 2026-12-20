# TileScale `allgather_gemm` GPU batch (`ks-allgather-gemm-002`)

Protocol-1 distributed GPU request for [K-S.8 (#297)](https://github.com/VeriInfra-Lab/VeriTile-2/issues/297) and [#2362](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2362) covering the landed TileScale `allgather_gemm` kernels ([K-S.2 #291](https://github.com/VeriInfra-Lab/VeriTile-2/issues/291), PR `#2298`, [REPORT.md](../../../../bench/tilelang/overlap/allgather_gemm/REPORT.md)) at pinned `tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`.

**Supersedes:** [ks-allgather-gemm-001](../ks-allgather-gemm-001/README.md) (`#2352`), which failed with `runtime_error` because four `tilelang.distributed.*` module digests in its frozen `modules.json` (`host`, `shared_memory`, `tensor`, `topology`) had transcription defects. This batch corrects [modules.json](modules.json) against `tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b` and leaves all tests, inputs, predictions, and Lean-tied references unchanged.

## Scope and hardware requirements

- **Environment:** `tilescale` (`tilelang` containing `git71e7145`).
- **Hardware:** one idle NVLink pair of two H800 GPUs (`sm_90`, `gpus: 2`, `nodes: 1`), `launcher: "tilescale"`, no NVSHMEM.
- **Pinned sources:** all 16 installed `tilelang.*` modules in [modules.json](modules.json) plus repo-vendored `bench/tilelang/overlap/allgather_gemm/example_allgather_gemm_overlapped.py` (verbatim upstream `71e71457`, Git blob `dadb503c…`) and `example_allgather_gemm_overlapped_fixed.py` (repaired O1/O3/O4 variant, Git blob `6f75e93c…`) verified by exact SHA-256 and Git blob SHA-1 before launch.
- **Excluded variant:** `example_allgather_gemm_specialized.py` is out of the proof table per [PrimitiveSources.md §9 item 9](../../../../documents/dist/PrimitiveSources.md) and is not launched here.

## Tests and predictions

| Test ID | Geometry | Inputs | Path | Prediction |
| --- | --- | --- | --- | --- |
| `ag_gemm/fixed/exact` | `M=256, N=512, K=128` (`persistent=False`) | `int8 ∈ [-1, 1]` cast to `bf16` (exact; shared with `ks-xfe-ag-gemm-t07-001`) | Repaired `example_allgather_gemm_overlapped_fixed.py` (`allgather_pull_producer_kernel` + `gemm_kernel`) | Expected `pass` (bit-for-bit exact across 5 repeats) and `agree` bit-for-bit with `ks-xfe-ag-gemm-t07-001` `xfe_t07/exact`. |
| `ag_gemm/fixed/normal` | `M=256, N=512, K=128` (`persistent=False`) | `bf16` normal (shared with `ks-xfe-ag-gemm-t07-001`) | Repaired `example_allgather_gemm_overlapped_fixed.py` | Expected `pass` within protocol BF16 gate `\|gpu - ref\| <= 1e-2 + 1e-2 * \|ref\|` and `agree` with `ks-xfe-ag-gemm-t07-001` `xfe_t07/normal`. |
| `ag_gemm/fixed/boundary` | `M=384, N=512, K=128` (`persistent=True`, `M_per_rank=192`, `total_tiles=3 < sm_num`) | `int8 ∈ [-1, 1]` cast to `bf16` (exact) | Repaired `example_allgather_gemm_overlapped_fixed.py` (exercises O1 device pull producer, O3 straddling tile `pid_m=1`, and O4 persistent bounds guard) | Expected `pass` (bit-for-bit exact across 5 repeats). |
| `ag_gemm/original/exact` | `M=256, N=512, K=128` (`persistent=False`) | Identical to `ag_gemm/fixed/exact` | Upstream `example_allgather_gemm_overlapped.py` (`cp_engine_producer_all_gather_full_mesh_pull` with `cuStreamWriteValue32`) | Observational control for O1 (`W6` model counterexample, not a claimed hardware bug per `#291` REPORT.md). Expected to match on hardware; passing repeats do not overturn the `W6` model finding. |
| `ag_gemm/original/boundary` | `M=384, N=512, K=128` (`persistent=False`) | Identical to `ag_gemm/fixed/boundary` | Upstream `example_allgather_gemm_overlapped.py` (`persistent=False` avoids O4 zero-divisor in idle CTAs while exposing O3 on straddling tile `pid_m=1`) | Observational control for O3 (rank 0 tile `pid_m=1` skips `T.wait_eq(signal_buffer[1], 1)`): stale/flaky reads are possible; passing repeats do not establish race freedom. |

## Judge reference provenance

`reference_outputs` in [judge.py](judge.py) is a **pure-Python re-implementation of the kernel specification** (`allgather(A) @ B_r`, not derived mechanically from Lean). Its exact BF16 outputs (both the `int8 -> bf16` cast path and the direct `bf16` input path) are tied by committed unit test (`test_reference_matches_lean_witness` in [test_ks_allgather_gemm_002.py](test_ks_allgather_gemm_002.py)) to the concrete 2-rank Lean witness:

- [Client.lean](../../../../bench/tilelang/overlap/allgather_gemm/Client.lean#L33) (`#guard runTwoRankGemmInterp == some #[#[19.0, 43.0], #[14.0, 30.0]]` at line 33) and [Kernels.lean](../../../../bench/tilelang/overlap/allgather_gemm/Kernels.lean#L369-L430) / [Kernels.lean](../../../../bench/tilelang/overlap/allgather_gemm/Kernels.lean#L493-L497) (`fixtureA` at lines 369–374, `fixtureB` at lines 378–383, `fixtureExpected` at lines 388–393, `fixture_matches_allGatherGemm` at lines 405–411, `fixture_bf16_exact` at lines 423–430, and `runTwoRankGemmInterp` at lines 493–497): `A[0] = [[1, 2]]`, `A[1] = [[3, 4]]`, `B[0] = [[5], [7]]`, `B[1] = [[2], [6]]` yield exact outputs `[19.0, 43.0]` on rank 0 and `[14.0, 30.0]` on rank 1.

## Cross-front-end pairing with `#2359` (`ks-xfe-ag-gemm-t07-001`)

The announced [ks-xfe-ag-gemm-t07-001/judge.py](../ks-xfe-ag-gemm-t07-001/judge.py) is immutable and pins its `--tilescale-bundle` check to `ks-allgather-gemm-001`. Because `ks-xfe-ag-gemm-t07-001` (`#2359`) has already passed on GPU, judge the cross-front-end pair directly with this batch's [judge.py](judge.py) using `--t07-bundle` and `--t07-request-commit` (no Triton-distributed re-run required).

## Validation and offline judging

```sh
# CPU-only batch self-tests:
python3 -B -m unittest discover -s experiments/interp_gpu/batches/ks-allgather-gemm-002 -p 'test_*.py'

# Offline dev-side judgement (standalone):
PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/ks-allgather-gemm-002/judge.py \
  <path-to-results/ks-allgather-gemm-002> --request-commit <40-hex-commit>

# Offline cross-front-end pair judgement against completed ks-xfe-ag-gemm-t07-001 (#2359):
PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/ks-allgather-gemm-002/judge.py \
  <path-to-results/ks-allgather-gemm-002> --request-commit <ts-commit> \
  --t07-bundle <path-to-results/ks-xfe-ag-gemm-t07-001> --t07-request-commit <t07-commit>
```
