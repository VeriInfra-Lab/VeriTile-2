# TileScale `allgather_group_gemm` GPU batch (`ks-ag-group-gemm-002`)

Protocol-1 distributed GPU request for [K-S.8 (#297)](https://github.com/VeriInfra-Lab/VeriTile-2/issues/297) and [#2362](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2362) covering the landed two-rank TileScale grouped-GEMM kernel [allgather_group_gemm.py](../../../../bench/tilelang/moe/allgather_group_gemm/allgather_group_gemm.py) ([REPORT.md](../../../../bench/tilelang/moe/allgather_group_gemm/REPORT.md), [#288](https://github.com/VeriInfra-Lab/VeriTile-2/issues/288)) at pinned `tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`.

**Supersedes:** [ks-ag-group-gemm-001](../ks-ag-group-gemm-001/README.md) (`#2360`), which failed with `runtime_error` because four `tilelang.distributed.*` module digests in its frozen `modules.json` (`host`, `shared_memory`, `tensor`, `topology`) had transcription defects. This batch corrects [modules.json](modules.json) against `tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b` and leaves all tests, inputs, predictions, and Lean-tied references unchanged.

## Scope and hardware requirements

- **Environment:** `tilescale` (`tilelang` containing `git71e7145`), verified against all 15 installed `tilelang.*` module digests in [modules.json](modules.json).
- **Hardware:** one idle NVLink pair of two H800 GPUs (`sm_90`, `gpus: 2`, `nodes: 1`), `launcher: "tilescale"`, no NVSHMEM.

## Tests and predictions

| Test ID | Variant | Inputs | Prediction |
| --- | --- | --- | --- |
| `ag_group_gemm/fixture` | `control` | Exact `#288` fixture (`X=[[1,2],[3,4]]`, `W=[[[2,1],[3,2]],[[1,4],[2,5]]]`) | Expected `pass`: `G=[[1,2],[3,4]]`, `Ready` `[0,1]` / `[1,0]`, `Y` `[7,10]` (rank 0) and `[12,19]` (rank 1) across 5 repeats. |
| `ag_group_gemm/normal` | `control` | `int32` normal in `[-100, 100]` | Expected `pass` (exact int32 match on `G`, `Ready`, `Y` across 5 repeats). |
| `ag_group_gemm/boundary` | `control` | `int32` boundary in `[-1000, 1000]` | Expected `pass` (exact int32 match on `G`, `Ready`, `Y` across 5 repeats). |
| `ag_group_gemm/negative_drop_wait` | `drop_wait` (removes `T.wait_eq`) | `#288` fixture | Observational negative control: stale remote read possible (`numerical_trigger`); `0/5` (`no_trigger`) does not establish race freedom. |
| `ag_group_gemm/negative_swap_experts` | `swap_experts` (`token = expert`) | `#288` fixture | Expected `pass` on exact swapped reference: `Y` `[4,17]` (rank 0) and `[9,26]` (rank 1), verifying sensitivity to expert routing. |

## Judge reference provenance

`expected_values` in [judge.py](judge.py) is a **pure-Python re-implementation of the kernel specification** (not derived mechanically from Lean). Its exact fixture outputs are tied by committed unit test (`test_reference_matches_lean_witness` in [test_ks_ag_group_gemm_002.py](test_ks_ag_group_gemm_002.py)) to the Lean witness in [Kernels.lean](../../../../bench/tilelang/moe/allgather_group_gemm/Kernels.lean#L113-L137) (`initial` at lines 113–121, `expected` `y00=7, y01=10, y10=12, y11=19, ready0=1, ready1=1` at lines 129–131, `#guard` at lines 133–135, and negative `#guard`s at lines 136–137).

## Validation and offline judging

```sh
python3 -B -m unittest discover -s experiments/interp_gpu/batches/ks-ag-group-gemm-002 -p 'test_*.py'
PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/ks-ag-group-gemm-002/judge.py \
  <path-to-results/ks-ag-group-gemm-002> --request-commit <40-hex-commit>
```
