# Repaired T08 K20 NVSHMEM-put scatter GPU batch (`t08-k20-put-scatter-002`)

Protocol-1 distributed GPU batch for Issue `#2621` (owner list 73 item 5, option (ii)) exercising the 3-change repaired Tutorial 08 full-mesh variant ([08-overlapping-gemm-reduce-scatter-put-fixed.py](../../../../bench/dist/tutorials/T08/08-overlapping-gemm-reduce-scatter-put-fixed.py) + [reduce_scatter_mesh_put_fixed.py](../../../../bench/dist/tutorials/T08/reduce_scatter_mesh_put_fixed.py)), where peer `cudaMemcpyAsync` at `RS:573–579` is replaced by same-stream NVSHMEM `kernel_intra_node_p2p_put` (`libshmem_device.putmem_block`).

**Result:** judged PASS in [#2906](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2906#issuecomment-8049165364) (exact and normal mode pass on 3/3 repeats; the negative control fails as expected).

**TMA dispatch:** `ring_reduce` in [reduce_scatter_mesh_put_fixed.py](../../../../bench/dist/tutorials/T08/reduce_scatter_mesh_put_fixed.py) (line 816) calls `ring_reduce_tma` when `has_tma()` is true, which it is on `sm_90`. This batch therefore runs the TMA kernel (K13) only. The non-TMA kernel (K14) is run directly by [t06-ring-nontma-002](../t06-ring-nontma-002/README.md).

## Why -002 exists (#2708)

`t08-k20-put-scatter-001` normal mode failed in its judge, not in the kernel ([analysis on #2708](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2708#issuecomment-8045138399)). The kernel rounds each fp32 GEMM partial `P_r` to BF16 (T08 put-fixed `:259`), adds the two local ranks of each logical node (`node = rank // 2`) in BF16 (`RS:641`, `RS:683–691`), then adds the two node results in BF16 (`RS:847`). The -001 judge summed the four partials in double and rounded once, so near-cancelling elements failed the `1e-2 + 1e-2·|ref|` gate.

The -002 judge computes the normal-mode reference in the kernel's order, `bf16(bf16(bf16(P0)+bf16(P1)) + bf16(bf16(P2)+bf16(P3)))`. The tolerance gate, exact mode (BF16-exact either way), the negative control, inputs, runner and kernel are unchanged. The judge reports `mismatched_tensors` (failing `(repeat, rank)` output tensors) and `gate_failing_elements` (elements over the gate, summed over those tensors).

## Execution geometry

- `mode = "dist"`, `requires = {sm: 90, gpus: 4, nodes: 1, env: "triton-dist"}`.
- `launcher = "triton-dist-logical-nodes"`, `logical_nodes = 2`, `ranks = 4` (2 logical nodes × 2 local ranks, one NVLink pair per logical node).
- Every rank enters `reduce_scatter_for_each_node` with `has_fullmesh_nvlink() == True` and `nnodes == 2`, exercising both the repaired intra-node scatter put (`RS:573–579 → RS:608 → RS:612`) and the inter-node K20 suffix (`RS:622 → RS:632 → RS:815 → RS:818`).

## Pinned sources

| File | SHA-256 |
| --- | --- |
| [`bench/dist/tutorials/T08/08-overlapping-gemm-reduce-scatter-put-fixed.py`](../../../../bench/dist/tutorials/T08/08-overlapping-gemm-reduce-scatter-put-fixed.py) | `52c463f41b7cfde0aa68753ee2ae6ce6a2dd1731c81eab34b4d5ddd5d4abc062` |
| [`bench/dist/tutorials/T08/reduce_scatter_mesh_put_fixed.py`](../../../../bench/dist/tutorials/T08/reduce_scatter_mesh_put_fixed.py) | `6c049594010c32cb1da9f4d1d5e3d17701343002b2c7fd1c7dacd599c9ec5521` |
| Installed `triton_dist.utils` (`7908e4ea`) | `d2b8db838d277ad29c0c6634300e856570899f91481a7f0974630a40e54d85ba` |
| Installed `triton_dist.kernels.nvidia.common_ops` (`7908e4ea`) | `a75b45bc36093bdb477259c160fd2845bf7b128c6c05ac1f16357ccd35307979` |

## Tests and predictions

| Test ID | Inputs (`M=512, N=256, K=256`, `K_local=64`) | Mode | Predicted outcome |
| --- | --- | --- | --- |
| `k20_put_scatter/exact` | `int8 ∈ [-1, 1]` cast to `bf16` (seeds `26211`/`26212`; every intermediate and final sum lies in `[-256, 256]`, BF16-exact) | `repaired` (`intra_put_count == 2` per rank) | Expected **`pass`** (bit-for-bit across 3 repeats against `reduce_scatter(A_r @ B_r)`). |
| `k20_put_scatter/normal` | `bf16` normal (seeds `26221`/`26222`) | `repaired` (`intra_put_count == 2` per rank) | Expected **`pass`** within the protocol BF16 gate across 3 repeats. |
| `k20_put_scatter/neg_skip_intra_put` | Same `int8 ∈ [-1, 1]` cast to `bf16` | `neg_skip_intra_put` (replaces peer `kernel_intra_node_p2p_put` with a no-op on zeroed `scatter_bufs`; `intra_put_count == 0`, no hang) | **Negative control expected to fail** (`value_mismatch`, judged as `expected_fail_observed`). |

## Validation and offline judging

```sh
python3 -B experiments/interp_gpu/batches/t08-k20-put-scatter-002/runner.py --check
python3 -B -m unittest discover -s experiments/interp_gpu/batches/t08-k20-put-scatter-002 -p 'test_*.py' -v
PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/t08-k20-put-scatter-002/judge.py \
  <path-to-results/t08-k20-put-scatter-002> --request-commit <merged-commit>
```
