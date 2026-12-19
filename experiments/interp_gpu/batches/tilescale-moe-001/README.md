# TileScale MoE GPU comparison batch (`tilescale-moe-001`)

Protocol-1 distributed GPU request for [K-M.18 (#197)](https://github.com/VeriInfra-Lab/VeriTile-2/issues/197) exercising the three landed TileScale MoE kernels on one H800 NVLink pair (`sm_90`, `gpus: 2`, `nodes: 1`, `env: tilescale` at `tile-ai/tilescale@71e71457`, `launcher: tilescale`, `repeats: 5` fresh launches per test):

1. **K-M.14 / K-M.15 `all_to_all_single_2d`**: [all_to_all_single_2d_tilescale.py](../../../../bench/tilelang/moe/all_to_all_single_2d/all_to_all_single_2d_tilescale.py) (paired with Triton-distributed D1).
2. **K-M.16 / K-M.17 `moe_reduce_rs`**: [moe_reduce_rs.py](../../../../bench/tilelang/moe/moe_reduce_rs/moe_reduce_rs.py) (paired with Triton-distributed D4).
3. **K-M.19 / K-M.20 `all_to_all_vdev_2d_offset` (`#285`)**: [all_to_all_vdev_2d_offset.py](../../../../bench/tilelang/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset.py) (paired with Triton-distributed D2).

## Why paired `mode: dist` batches instead of `mode: agree`

Protocol-1 `mode: "agree"` ([scripts/gpurun/agree.py](../../../../scripts/gpurun/agree.py), [GpuExchangeProtocol.md §5](../../../../documents/GpuExchangeProtocol.md#agreement-requests-and-results)) executes both kernels sequentially inside one single-GPU process (`torch.cuda.set_device(0)`), refuses `ranks` and `launcher`, and requires one Python environment. Because these MoE kernels are multi-rank (`ranks: 2`) and `tilescale` (`71e71457`) and `triton-dist` (`7908e4ea`) cannot share one Python environment ([GpuExchangeProtocol.md §9](../../../../documents/GpuExchangeProtocol.md#9-hardware-and-environments)), cross-front-end agreement follows the validated paired-`dist`-batch + offline judge protocol:

- **TileScale side:** `tilescale-moe-001` (this directory)
- **Triton-distributed counterpart:** [tilescale-moe-xfe-001](../tilescale-moe-xfe-001/README.md) on **byte-identical inputs** and matching output shapes/dtypes/sentinels
- **Offline cross-front-end judge:** [tilescale-moe-xfe-001/judge.py](../tilescale-moe-xfe-001/judge.py)

## Runtime adapter notes

- Every installed `tilelang.*` module is verified against [modules.json](modules.json) (`71e71457`), and every repository kernel source (and single-line negative control mutation) is verified by exact SHA-256 before launch.
- For `moe_reduce_rs`, [harness.py](harness.py) loads [moe_reduce_rs.py](../../../../bench/tilelang/moe/moe_reduce_rs/moe_reduce_rs.py) unmodified, allocates symmetric buffers with TileScale `71e71457`'s `tilelang.tensor(..., allocator=allocator)` in identical order across ranks, calls `.initialize(allocator=allocator)` on the compiled producer/consumer kernels, and preserves the repaired host reset order (`gemm_done_flag.zero_()` before `reduce_stream.wait_stream(current_stream)`) across 2 context-reused rounds.
- All TileScale MoE kernels rely on cross-GPU system-scope `T.st` / `T.wait_eq` on peer-visible symmetric memory and therefore declare `"assumptions": ["A8"]`; [judge.py](judge.py) enforces DL-03 platform evidence and `platform_facts.a8_link_failures` (`p2p_native_atomic_supported`).

## Tests and predictions

| Test ID | Paired XFE test | Mode | Inputs / Role | Prediction |
| --- | --- | --- | --- | --- |
| `all_to_all_single_2d/exact` | `d1_all_to_all_single_2d/exact` | `exact` | `MAX_M=8, H=128`, splits `[[2,5],[3,1]]`, `int8 ∈ [-64,64]` → `bf16` (seed `19701`) | Expected `pass` bit-for-bit (`0 ULP`) and `agree` with D1. |
| `all_to_all_single_2d/normal_zero_split` | `d1_all_to_all_single_2d/normal_zero_split` | `exact` | `MAX_M=8, H=128`, splits `[[1,4],[6,0]]`, `bf16` normal (seed `19702`) | Expected `pass` bit-for-bit (`0 ULP`, zero-split route) and `agree` with D1. |
| `all_to_all_single_2d/negative_wrong_slot` | `d1_all_to_all_single_2d/exact` (mismatch control) | `exact` | Swaps `recv_buf[pid*MAX_M+row]` → `recv_buf[(1-pid)*MAX_M+row]` | Deterministic negative control: expected `expected_mismatch` against reference & D1. |
| `all_to_all_single_2d/negative_drop_wait` | — | `exact` | Drops `T.wait_eq(sync_flags[pid], 1, ...)` | Observational sync negative control: `expected_mismatch` or `no_trigger` (0/5 does not prove race freedom). |
| `moe_reduce_rs/exact` | `d4_moe_reduce_rs/exact` | `exact` | `M=1024, ntokens=512, topk=2, E=4, K=64, N=128`, `int8 ∈ [-1,1]` → `bf16` (seeds `19711`/`19712`), 2 rounds | Expected `pass` bit-for-bit (every sum in `[-256, 256]`) and `agree` with D4. |
| `moe_reduce_rs/normal` | `d4_moe_reduce_rs/normal` | `bf16-ulp` | Same shape, `bf16` normal × `0.125` (seeds `19713`/`19714`), 2 rounds | Expected `pass` and `agree` within protocol gate & BF16 ULP bound (`<= 2 ULP`). |
| `moe_reduce_rs/negative_wrong_expert` | `d4_moe_reduce_rs/exact` (mismatch control) | `exact` | Shifts `expert_index` by `(e + 1) % 4` | Deterministic negative control: expected `expected_mismatch` against reference & D4. |
| `moe_reduce_rs/negative_drop_peer_wait` | — | `exact` | Drops `T.wait_eq(symm_ready[rank, src_rank], 1, ...)` | Observational sync negative control: `expected_mismatch` or `no_trigger`. |
| `all_to_all_vdev_2d_offset/exact_flat` | `d2_all_to_all_vdev_2d_offset/exact_flat` | `exact` | `ne=2, stride=64, major_align=1`, splits `[[1,2,0,1],[2,0,1,1]]`, `int8 ∈ [-64,64]` → `bf16` (seed `19721`) | Expected `pass` bit-for-bit on `recv_data`, `local_split_offset`, `out_splits` and `agree` with D2. |
| `all_to_all_vdev_2d_offset/aligned4_normal` | `d2_all_to_all_vdev_2d_offset/aligned4_normal` | `exact` | Same splits, `major_align=4`, `bf16` normal (seed `19722`) | Expected `pass` bit-for-bit (aligned offsets `[0,1,4,6]` / `[0,0,4,5]`) and `agree` with D2. |
| `all_to_all_vdev_2d_offset/negative_wrong_splits` | `d2_all_to_all_vdev_2d_offset/exact_flat` (mismatch control) | `exact` | Permuted splits `[[2,1,1,0],[0,2,1,1]]` | Deterministic negative control: expected `expected_mismatch` against reference & D2. |

## Validation and offline judging

```sh
python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilescale-moe-xfe-001 -p 'test_*.py'
PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/tilescale-moe-001/judge.py \
  <path-to-results/tilescale-moe-001> --request-commit <ts-commit>
```
