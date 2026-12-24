# Third-party notices

The tables use litmus filename prefixes and full paths for other files. Each identifier occurs once, under the SPDX expression in its subsection heading. We checked the pinned source paths against upstream Git trees on 2026-11-24. The offline gate checks each file against its row. The first three comments record source, licence and changes. Frozen fixtures and generated JSON carry the same three fields in adjacent `.attribution` files to preserve their byte bindings or file format.

The holder-neutral [MIT text](licenses/MIT.txt) follows [SPDX v3.26.0](https://github.com/spdx/license-list-data/blob/v3.26.0/text/MIT.txt). This repository also distributes [Apache-2.0](licenses/Apache-2.0.txt), [Apache-2.0 with LLVM exception](licenses/Apache-2.0-WITH-LLVM-exception.txt), and the BSD-3-Clause texts for [TorchAO](licenses/BSD-3-Clause-TorchAO.txt), [FlashAttention](licenses/BSD-3-Clause-FlashAttention.txt) [Random123](licenses/BSD-3-Clause-Random123.txt) and [SageAttention](licenses/BSD-3-Clause-SageAttention.txt). Each source retains its applicable copyright notice.

## Triton-distributed

[Source and licence at `7908e4ea9010bb2238f9f05b28c904fd4b71c60a`](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/LICENSE). MIT. Mixed-source litmus files appear in the joint-source section.

```text
/*
* Copyright 2025 ByteDance Ltd. and/or its affiliates
*
* Permission is hereby granted, free of charge, to any person obtaining
* a copy of this software and associated documentation files
* (the "Software"), to deal in the Software without restriction,
* including without limitation the rights to use, copy, modify, merge,
* publish, distribute, sublicense, and/or sell copies of the Software,
* and to permit persons to whom the Software is furnished to do so,
* subject to the following conditions:
*
* The above copyright notice and this permission notice shall be
* included in all copies or substantial portions of the Software.
*
* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
* EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
* MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
* IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
* CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
* TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
* SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
*/
```

### Sources under `MIT`

| File identifiers | Pinned source files |
| --- | --- |
| `bench/dist/tutorials/T02/02-intra-node-allgather.py`, `bench/dist/tutorials/T02/02-intra-node-allgather-fixed.py`, `bench/dist/tutorials/T02/Kernels.lean` | [02-intra-node-allgather.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/02-intra-node-allgather.py) |
| `bench/dist/moe/ControlKernels.lean` | [moe_reduce_rs.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/moe_reduce_rs.py) · [allgather_group_gemm.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/allgather_group_gemm.py) |
| `tests/lean/dist/MoeCdiv.lean` | [moe_reduce_rs.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/moe_reduce_rs.py) |
| `VeriTile/Dist/Frontend/TritonExt/SourceHelpers.lean` | [allgather_group_gemm.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/allgather_group_gemm.py) · [moe_reduce_ar.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/moe_reduce_ar.py) · [moe_reduce_rs.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/moe_reduce_rs.py) · [04-deepseek-infer-all2all.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/04-deepseek-infer-all2all.py) · [common_ops.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/common_ops.py) · [all_to_all_single_2d.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/all_to_all_single_2d.py) |
| `VeriTile/Dist/Frontend/TritonExt/WarpPrefix.lean` | [gemm_rs_threadblock_swizzle.py:43–51](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/gemm_rs_threadblock_swizzle.py#L43-L51) · [language_extra.py:492–504](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/language/extra/cuda/language_extra.py#L492-L504) |
| `tests/lean/dist/WarpPrefixSource.lean` | [gemm_rs_threadblock_swizzle.py:43–51](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/gemm_rs_threadblock_swizzle.py#L43-L51) |
| `VeriTile/Dist/Frontend/TritonExt/SignedSum.lean` | [all_to_all_single_2d.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/all_to_all_single_2d.py) |
| `tests/lean/dist/SourceHelpers.lean` | [allgather_group_gemm.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/allgather_group_gemm.py) · [moe_reduce_ar.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/moe_reduce_ar.py) · [moe_reduce_rs.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/moe_reduce_rs.py) · [04-deepseek-infer-all2all.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/04-deepseek-infer-all2all.py) · [common_ops.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/common_ops.py) · [ep_all2all_fused.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/ep_all2all_fused.py) · [low_latency_all_to_all_v2.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/low_latency_all_to_all_v2.py) |
| `VeriTile/Dist/Frontend/TritonExt/ProcedureHelpers.lean`, `tests/lean/dist/ProcedureHelpers.lean` | [all_to_all_vdev_2d_offset_inter_node.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py) · [reduce_scatter.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py) |
| `tests/lean/dist/MulticastWordView.lean` | [common_ops.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/common_ops.py) · [allreduce.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/allreduce.py) |
| `bench/dist/tutorials/T06/K11Offset.lean` | [common_ops.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/common_ops.py#L154-L168) |
| `tests/lean/dist/Tutorial06Put.lean` | [06-inter-node-reduce-scatter.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/06-inter-node-reduce-scatter.py) |
| `bench/dist/tutorials/T03/03-inter-node-allgather.py`, `bench/dist/tutorials/T03/03-inter-node-allgather-fixed.py`, `bench/dist/tutorials/T03/03-inter-node-allgather-chunked.py`, `bench/dist/tutorials/T03/Kernels.lean`, `bench/dist/tutorials/T03/SourceCases.lean` | [03-inter-node-allgather.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/03-inter-node-allgather.py) |
| `bench/dist/tutorials/T04/04-deepseek-infer-all2all.py`, `bench/dist/tutorials/T04/04-deepseek-infer-all2all-fixed.py`, `bench/dist/tutorials/T04/Kernels.lean`, `bench/dist/tutorials/T04/SourceCases.lean.in`, `bench/dist/tutorials/T04/Proofs/HostLayout.lean`, `bench/dist/tutorials/T04/Proofs/Delivered.lean`, `bench/dist/tutorials/T04/Proofs/RoutedLaunch.lean`, `bench/dist/tutorials/T04/check_sources.py` | [04-deepseek-infer-all2all.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/04-deepseek-infer-all2all.py) |
| `bench/dist/tutorials/T05/05-intra-node-reduce-scatter.py`, `bench/dist/tutorials/T05/05-intra-node-reduce-scatter-fixed.py` | [05-intra-node-reduce-scatter.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/05-intra-node-reduce-scatter.py) |
| `bench/dist/tutorials/T05/common_ops_k11.py` | [common_ops.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/common_ops.py#L145-L168) |
| `bench/dist/tutorials/T05/Kernels.lean`, `bench/dist/tutorials/T05/SourceCases.lean.in` | [05-intra-node-reduce-scatter.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/05-intra-node-reduce-scatter.py) · [common_ops.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/common_ops.py#L145-L168) |
| `bench/dist/tutorials/T06/06-inter-node-reduce-scatter-fixed.py`, `bench/dist/tutorials/T06/06-inter-node-reduce-scatter.py`, `bench/dist/tutorials/T06/Kernels.lean` | [06-inter-node-reduce-scatter.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/06-inter-node-reduce-scatter.py) |
| `bench/dist/tutorials/T06/common_ops_fallback.py` | [common_ops.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/common_ops.py#L171-L262) |
| `bench/dist/tutorials/T06/reduce_scatter_final.py`, `bench/dist/tutorials/T06/FinalRead.lean` | [reduce_scatter.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py#L638-L790) |
| `tests/lean/dist/Tutorial06Order.lean` | [06-inter-node-reduce-scatter.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/06-inter-node-reduce-scatter.py) · [reduce_scatter.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py) |
| `bench/dist/p2p/p2p.py.txt`, `bench/dist/p2p/Kernels.lean`, `bench/dist/p2p/Partition.lean` | [p2p.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/p2p.py#L65-L85) |
| `tests/lean/dist/P2PTransferViews.lean` | [p2p.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/p2p.py) |
| `tests/lean/dist/ElementHelper.lean` | [all_to_all_single_2d.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/all_to_all_single_2d.py) |
| `a05` | [08-overlapping-gemm-reduce-scatter.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/08-overlapping-gemm-reduce-scatter.py) |
| `tests/lean/dist/TritonDistSignedIntegers.lean` | [01-distributed-notify-wait.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/01-distributed-notify-wait.py) · [07-overlapping-allgather-gemm.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/07-overlapping-allgather-gemm.py) · [08-overlapping-gemm-reduce-scatter.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/08-overlapping-gemm-reduce-scatter.py) |
| `tests/lean/dist/TritonDistAtomicBridge.lean` | [08-overlapping-gemm-reduce-scatter.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/08-overlapping-gemm-reduce-scatter.py) · [allgather_group_gemm.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/allgather_group_gemm.py) |
| `VeriTile/Dist/Frontend/TritonDist/Segments.lean` | [K11 helper in common_ops.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/common_ops.py#L154-L168) |
| `tests/lean/dist/TritonDistRegions.lean` | [K15 and K16 in common_ops.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/common_ops.py#L171-L196) · [K3 in 03-inter-node-allgather.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/03-inter-node-allgather.py#L61-L95) · [D1 region call in all_to_all_single_2d.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/all_to_all_single_2d.py#L91-L95) · [K4 in 03-inter-node-allgather.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/03-inter-node-allgather.py#L111-L177) |
| `a06` | [common_ops.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/common_ops.py) |
| `b01`, `b04` | [triton-dist.semantics.rst](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/docs/python-api/triton-dist.semantics.rst) |
| `experiments/interp_gpu/litmus/triton_dist/Kernels.lean` | [triton-dist.semantics.rst](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/docs/python-api/triton-dist.semantics.rst), [01-distributed-notify-wait.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/01-distributed-notify-wait.py) |
| `bench/dist/moe/all_to_all_single_2d/all_to_all_single_2d.py`, `bench/dist/moe/all_to_all_single_2d/all_to_all_single_2d_fixed.py`, `bench/dist/moe/all_to_all_single_2d/all_to_all_single_2d_trailing_only.py`, `bench/dist/moe/all_to_all_single_2d/Kernels.lean`, `experiments/interp_gpu/batches/moe-a2a-003/all_to_all_single_2d_trailing_only.patch` | [all_to_all_single_2d.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/all_to_all_single_2d.py) |
| `bench/dist/moe/moe_reduce_rs/moe_reduce_rs.py`, `bench/dist/moe/moe_reduce_rs/moe_reduce_rs_fixed.py`, `bench/dist/moe/moe_reduce_rs/Kernels.lean` | [moe_reduce_rs.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/moe_reduce_rs.py) |
| `bench/dist/moe/moe_reduce_ar/moe_reduce_ar.py`, `bench/dist/moe/moe_reduce_ar/Kernels.lean`, `bench/dist/moe/moe_reduce_ar/SourceCases.lean.in` | [moe_reduce_ar.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/moe_reduce_ar.py) |
| `bench/nanogpt/allreduce/triton_dist/allreduce.py` | [allreduce.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/allreduce.py) |
| `bench/nanogpt/allreduce/triton_dist/References/OneShot.lean`, `bench/nanogpt/allreduce/triton_dist/References/OneShotRepaired.lean`, `bench/nanogpt/allreduce/triton_dist/References/OneShotTMA.lean`, `bench/nanogpt/allreduce/triton_dist/References/OneShotTMARepaired.lean` | [allreduce.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/allreduce.py) |
| `bench/nanogpt/allreduce/triton_dist/Contract.lean` | [reduce_scatter.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py) · [allreduce.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/allreduce.py) |
| `c10`, `bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node.py`, `bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node_fixed.py`, `bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/Kernels.lean`, `bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/SourceCases.lean.in`, `bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/SourceCasesFixed.lean.in`, `bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/SourceCasesFixed.lean` | [all_to_all_vdev_2d_offset_inter_node.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py) |
| `bench/dist/moe/allgather_group_gemm/allgather_group_gemm.py`, `bench/dist/moe/allgather_group_gemm/allgather_group_gemm_fixed.py`, `bench/dist/moe/allgather_group_gemm/Kernels.lean`, `bench/dist/moe/allgather_group_gemm/FixedConsumer.lean`, `bench/dist/moe/allgather_group_gemm/RoutingSources.lean` | [allgather_group_gemm.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/allgather_group_gemm.py) |
| `bench/dist/moe/allgather_group_gemm/threadblock_swizzle_ag_moe_triton.py`, `bench/dist/moe/allgather_group_gemm/SwizzleSources.lean` | [threadblock_swizzle_ag_moe_triton.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/threadblock_swizzle_ag_moe_triton.py) |
| `bench/dist/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset.py`, `bench/dist/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset_fixed.py`, `bench/dist/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset_aligned.py`, `bench/dist/moe/all_to_all_vdev_2d_offset/SourceCases.lean.in`, `bench/dist/moe/all_to_all_vdev_2d_offset/Sources.lean`, `bench/dist/moe/all_to_all_vdev_2d_offset/V1.lean`, `bench/dist/moe/all_to_all_vdev_2d_offset/RepairedCw.lean` | [all_to_all_vdev_2d_offset.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset.py) |
| `bench/dist/tutorials/T08/08-overlapping-gemm-reduce-scatter.py`, `bench/dist/tutorials/T08/Kernels.lean`, `bench/dist/tutorials/T08/K19.lean`, `bench/dist/tutorials/T08/K19Repair.lean`, `bench/dist/tutorials/T08/08-overlapping-gemm-reduce-scatter-producer-fixed.py`, `bench/dist/tutorials/T08/08-overlapping-gemm-reduce-scatter-fixed.py`, `bench/dist/tutorials/T08/08-overlapping-gemm-reduce-scatter-put-fixed.py` | [08-overlapping-gemm-reduce-scatter.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/08-overlapping-gemm-reduce-scatter.py) |
| `bench/dist/tutorials/T08/reduce_scatter_mesh_fixed.py`, `bench/dist/tutorials/T08/reduce_scatter_mesh_put_fixed.py`, `bench/dist/tutorials/T08/ring_reduce_scatter_repaired.py` | [reduce_scatter.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py) |
| `b02`, `b03`, `b13`, `tests/lean/dist/TritonDistFrontend.lean`, `bench/dist/tutorials/T01/01-distributed-notify-wait.py`, `bench/dist/tutorials/T01/01-distributed-notify-wait-fixed.py`, `bench/dist/tutorials/T01/Kernels.lean` | [01-distributed-notify-wait.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/01-distributed-notify-wait.py) |
| `b07`, `b08` | [07-overlapping-allgather-gemm.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/07-overlapping-allgather-gemm.py) |
| `b10`, `c01` | [03-inter-node-allgather.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/03-inter-node-allgather.py) |
| `bench/dist/tutorials/T07/07-overlapping-allgather-gemm.py`, `bench/dist/tutorials/T07/07-overlapping-allgather-gemm-fixed.py`, `bench/dist/tutorials/T07/Kernels.lean`, `bench/dist/tutorials/T07/K17.lean` | [07-overlapping-allgather-gemm.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/07-overlapping-allgather-gemm.py) |
| `c05`, `scripts/census/fixtures/04-deepseek-infer-all2all.py.txt` | [04-deepseek-infer-all2all.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/04-deepseek-infer-all2all.py) |
| `scripts/fixtures/triton_dist_jit/02-intra-node-allgather.py.txt`, `scripts/fixtures/triton_dist_jit/02-intra-node-allgather-fixed.py.txt`, `scripts/fixtures/triton_dist_jit/Kernels.lean.txt` | [02-intra-node-allgather.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/02-intra-node-allgather.py) |

## TileScale

[Source and licence at `71e71457d40ed6e6a2dad297936bfdbff21d104b`](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/LICENSE). MIT. The version 1 files use [the second pin](https://github.com/tile-ai/tilescale/blob/9ba8a605d347f600a95d0275e2639cb00122c084/LICENSE), which has the same licence text.

The [DeepEP v1 intranode kernels](bench/tilelang/deepep_v1/intranode) and
[GEMM reduce-scatter factories](bench/tilelang/overlap/gemm_reducescatter)
below are unmodified TileScale sources. The former cover the layout, dispatch and
combine files for K22–K28. The latter cover T4–T6, including the ring helper.
This source inventory excludes upstream test drivers and the inter-node port.
The adjacent `.attribution` files give line spans. Check the intranode bytes
against the [original SHA-256 entries](experiments/interp_gpu/deepep_v1/source-sha256.json)
and the three factory blobs with
`python3 bench/tilelang/overlap/gemm_reducescatter/check_sources.py --sources bench/tilelang/overlap/gemm_reducescatter`.

```text
    MIT License

    Copyright (c) Tile-AI.
    **During the period from December 1, 2024, to Mar 14, 2025, this project is
    subject to additional collaboration terms with Microsoft Corporation.**

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE
```

### Sources under `MIT`

| File identifiers | Pinned source files |
| --- | --- |
| `a07` | [deepep.md](https://github.com/tile-ai/tilescale/blob/9ba8a605d347f600a95d0275e2639cb00122c084/examples/distributed/deepseek_deepep/deepep.md) |
| `a08`, `b12` | [dispatch.py](https://github.com/tile-ai/tilescale/blob/9ba8a605d347f600a95d0275e2639cb00122c084/examples/distributed/deepseek_deepep/intranode/dispatch.py) |
| `a09` | [comm.py](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/tilelang/language/distributed/comm.py) |
| `b09` | [example_allgather_gemm_overlapped.py](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/examples/distributed/allgather_gemm/example_allgather_gemm_overlapped.py) |
| `bench/tilelang/overlap/allgather_gemm/example_allgather_gemm_overlapped.py`, `bench/tilelang/overlap/allgather_gemm/example_allgather_gemm_overlapped_fixed.py`, `bench/tilelang/overlap/allgather_gemm/Kernels.lean`, `bench/tilelang/overlap/allgather_gemm/Contract.lean` | [example_allgather_gemm_overlapped.py](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/examples/distributed/allgather_gemm/example_allgather_gemm_overlapped.py) |
| `bench/tilelang/overlap/allgather_gemm/References/AGGemm.lean`, `bench/tilelang/overlap/allgather_gemm/References/AGPersistent.lean`, `bench/tilelang/overlap/allgather_gemm/References/AGReset.lean`, `bench/tilelang/overlap/allgather_gemm/References/FixedAGGemm.lean`, `bench/tilelang/overlap/allgather_gemm/References/FixedAGPersistent.lean`, `bench/tilelang/overlap/allgather_gemm/References/FixedAGPull.lean`, `bench/tilelang/overlap/allgather_gemm/References/FixedAGReset.lean` | [example_allgather_gemm_overlapped.py](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/examples/distributed/allgather_gemm/example_allgather_gemm_overlapped.py) |
| `bench/tilelang/k17_ag_gemm/gemm_kernel.py`, `bench/tilelang/k17_ag_gemm/References.lean` | [example_allgather_gemm_overlapped.py](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/examples/distributed/allgather_gemm/example_allgather_gemm_overlapped.py) |
| `b11` | [sync.py](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/tilelang/language/distributed/sync.py) |
| `bench/tilelang/deepep_v1/intranode/get_dispatch_layout.py` | [get_dispatch_layout.py](https://github.com/tile-ai/tilescale/blob/9ba8a605d347f600a95d0275e2639cb00122c084/examples/distributed/deepseek_deepep/intranode/get_dispatch_layout.py) |
| `bench/tilelang/deepep_v1/intranode/References/GetDispatchLayout.lean` | [get_dispatch_layout.py](https://github.com/tile-ai/tilescale/blob/9ba8a605d347f600a95d0275e2639cb00122c084/examples/distributed/deepseek_deepep/intranode/get_dispatch_layout.py) |
| `bench/tilelang/deepep_v1/intranode/dispatch.py` | [dispatch.py](https://github.com/tile-ai/tilescale/blob/9ba8a605d347f600a95d0275e2639cb00122c084/examples/distributed/deepseek_deepep/intranode/dispatch.py) |
| `bench/tilelang/deepep_v1/intranode/References/NotifyDispatch.lean`, `bench/tilelang/deepep_v1/intranode/References/NotifyDispatchPatched.lean`, `bench/tilelang/deepep_v1/intranode/References/CachedNotifyDispatch.lean`, `bench/tilelang/deepep_v1/intranode/References/CachedNotifyDispatchPatched.lean`, `bench/tilelang/deepep_v1/intranode/References/Dispatch.lean`, `bench/tilelang/deepep_v1/intranode/References/DispatchPatched.lean`, `bench/tilelang/deepep_v1/intranode/References/CachedDispatch.lean`, `bench/tilelang/deepep_v1/intranode/References/CachedDispatchPatched.lean` | [dispatch.py](https://github.com/tile-ai/tilescale/blob/9ba8a605d347f600a95d0275e2639cb00122c084/examples/distributed/deepseek_deepep/intranode/dispatch.py) |
| `bench/tilelang/deepep_v1/intranode/combine.py` | [combine.py](https://github.com/tile-ai/tilescale/blob/9ba8a605d347f600a95d0275e2639cb00122c084/examples/distributed/deepseek_deepep/intranode/combine.py) |
| `bench/tilelang/deepep_v1/intranode/References/CachedNotifyCombine.lean`, `bench/tilelang/deepep_v1/intranode/References/CachedNotifyCombinePatched.lean`, `bench/tilelang/deepep_v1/intranode/References/Combine.lean`, `bench/tilelang/deepep_v1/intranode/References/CombinePatched.lean` | [combine.py](https://github.com/tile-ai/tilescale/blob/9ba8a605d347f600a95d0275e2639cb00122c084/examples/distributed/deepseek_deepep/intranode/combine.py) |
| `bench/tilelang/deepep_v1/notify-barrier-acquire.patch` | [dispatch.py](https://github.com/tile-ai/tilescale/blob/9ba8a605d347f600a95d0275e2639cb00122c084/examples/distributed/deepseek_deepep/intranode/dispatch.py) |
| `bench/tilelang/deepep_v1_combine/notify-combine-barrier-acquire.patch` | [combine.py](https://github.com/tile-ai/tilescale/blob/9ba8a605d347f600a95d0275e2639cb00122c084/examples/distributed/deepseek_deepep/intranode/combine.py) |
| `bench/tilelang/deepep_v1_combine/layout-explicit-barriers.patch` | [get_dispatch_layout.py](https://github.com/tile-ai/tilescale/blob/9ba8a605d347f600a95d0275e2639cb00122c084/examples/distributed/deepseek_deepep/intranode/get_dispatch_layout.py) |
| `bench/tilelang/overlap/gemm_reducescatter/example_gemm_rs_overlapped.py` | [example_gemm_rs_overlapped.py](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/examples/distributed/gemm_reducescatter/example_gemm_rs_overlapped.py) |
| `bench/tilelang/overlap/gemm_reducescatter/example_gemm_rs_specialized.py` | [example_gemm_rs_specialized.py](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/examples/distributed/gemm_reducescatter/example_gemm_rs_specialized.py) |
| `bench/tilelang/overlap/gemm_reducescatter/reduce_scatter_utils.py` | [reduce_scatter_utils.py](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/examples/distributed/gemm_reducescatter/reduce_scatter_utils.py) |
| `bench/tilelang/overlap/gemm_reducescatter/Kernels.lean` | [example_gemm_rs_overlapped.py](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/examples/distributed/gemm_reducescatter/example_gemm_rs_overlapped.py), [example_gemm_rs_specialized.py](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/examples/distributed/gemm_reducescatter/example_gemm_rs_specialized.py), [reduce_scatter_utils.py](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/examples/distributed/gemm_reducescatter/reduce_scatter_utils.py) |
| `bench/tilelang/k13_ring_reduce_tma/kernel_ring_reduce_tma.py`, `bench/tilelang/k13_ring_reduce_tma/References.lean` | [reduce_scatter_utils.py](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/examples/distributed/gemm_reducescatter/reduce_scatter_utils.py) |
| `bench/tilelang/k19_gemm_rs/gemm_rs_producer.py`, `bench/tilelang/k19_gemm_rs/References.lean` | [example_gemm_rs_overlapped.py](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/examples/distributed/gemm_reducescatter/example_gemm_rs_overlapped.py) |
| `experiments/interp_gpu/deepep_v1/dispatch-release.patch` | [dispatch.py](https://github.com/tile-ai/tilescale/blob/9ba8a605d347f600a95d0275e2639cb00122c084/examples/distributed/deepseek_deepep/intranode/dispatch.py), [combine.py](https://github.com/tile-ai/tilescale/blob/9ba8a605d347f600a95d0275e2639cb00122c084/examples/distributed/deepseek_deepep/intranode/combine.py) |
| `experiments/interp_gpu/deepep_v1/combine-cta.patch`, `experiments/interp_gpu/deepep_v1/combine-cta.cu` | [combine.py](https://github.com/tile-ai/tilescale/blob/9ba8a605d347f600a95d0275e2639cb00122c084/examples/distributed/deepseek_deepep/intranode/combine.py) |
| `bench/tilelang/p2p/test_put_get.py` | [test_put_get.py](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/testing/python/distributed/primitives/comm/test_put_get.py) |
| `bench/tilelang/p2p/References/P2PGetBlock.lean` | [test_put_get.py](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/testing/python/distributed/primitives/comm/test_put_get.py) |

## TileLang

[Source and licence at `35850c06875bcc84751417982bf7b4d662bafdbc`](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/LICENSE). MIT. The A3.1 parser tests transcribe the nine selected JIT roots from five byte-identical Python fixtures.

```text
    MIT License

    Copyright (c) Tile-AI.
    **During the period from December 1, 2024, to Mar 14, 2025, this project is
    subject to additional collaboration terms with Microsoft Corporation.**

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE
```

### Sources under `MIT`

| File identifiers | Pinned source files |
| --- | --- |
| `scripts/fixtures/tilelang_counterparts/online_softmax.py.txt` | [online_softmax.py](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/examples/online_softmax/online_softmax.py) |
| `scripts/fixtures/tilelang_counterparts/example_gemm_persistent.py.txt` | [example_gemm_persistent.py](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/examples/gemm/example_gemm_persistent.py) |
| `scripts/fixtures/tilelang_counterparts/example_convolution.py.txt` | [example_convolution.py](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/examples/convolution/example_convolution.py) |
| `scripts/fixtures/tilelang_counterparts/example_tilelang_gemm_streamk.py.txt` | [example_tilelang_gemm_streamk.py](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/examples/gemm_streamk/example_tilelang_gemm_streamk.py) |
| `scripts/fixtures/tilelang_counterparts/test_tilelang_language_reduce.py.txt` | [test_tilelang_language_reduce.py](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/testing/python/language/test_tilelang_language_reduce.py) |
| `tests/lean/tilelang/PinnedCounterparts2.lean` | [online_softmax.py](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/examples/online_softmax/online_softmax.py) · [example_gemm_persistent.py](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/examples/gemm/example_gemm_persistent.py) · [example_convolution.py](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/examples/convolution/example_convolution.py) · [example_tilelang_gemm_streamk.py](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/examples/gemm_streamk/example_tilelang_gemm_streamk.py) · [test_tilelang_language_reduce.py](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/testing/python/language/test_tilelang_language_reduce.py) |
| `scripts/fixtures/tilelang_roots/example_mha_bwd_bhsd.py.txt` | [example_mha_bwd_bhsd.py](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/examples/flash_attention/example_mha_bwd_bhsd.py) |
| `scripts/fixtures/tilelang_roots/example_mha_fwd_bhsd.py.txt` | [example_mha_fwd_bhsd.py](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/examples/flash_attention/example_mha_fwd_bhsd.py) |
| `scripts/fixtures/tilelang_roots/example_fusedmoe_tilelang.py.txt` | [example_fusedmoe_tilelang.py](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/examples/fusedmoe/example_fusedmoe_tilelang.py) |
| `scripts/fixtures/tilelang_roots/layernorm.py.txt` | [layernorm.py](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/examples/norm/layernorm.py) |
| `tests/lean/tilelang/counterparts/LayerNorm.lean` | [layernorm.py](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/examples/norm/layernorm.py) |
| `scripts/fixtures/tilelang_roots/example_gemm.py.txt` | [example_gemm.py](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/examples/gemm/example_gemm.py) |
| `scripts/fixtures/tilelang_roots/example_warp_specialize_gemm_barrierpipe_stage2.py.txt` | [example_warp_specialize_gemm_barrierpipe_stage2.py](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/examples/warp_specialize/example_warp_specialize_gemm_barrierpipe_stage2.py) |
| `scripts/fixtures/tilelang_roots/example_elementwise_add.py.txt` | [example_elementwise_add.py](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/examples/elementwise/example_elementwise_add.py) |
| `scripts/fixtures/tilelang_roots/test_math_fast_math.py.txt` | [test_math_fast_math.py](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/testing/python/math/test_math_fast_math.py) |
| `tests/lean/TileLangCounterparts.lean` | [example_elementwise_add.py](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/examples/elementwise/example_elementwise_add.py) · [test_math_fast_math.py](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/testing/python/math/test_math_fast_math.py) |
| `tests/lean/TileLangPinnedRoots.lean` | [example_mha_bwd_bhsd.py](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/examples/flash_attention/example_mha_bwd_bhsd.py) · [example_mha_fwd_bhsd.py](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/examples/flash_attention/example_mha_fwd_bhsd.py) · [example_fusedmoe_tilelang.py](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/examples/fusedmoe/example_fusedmoe_tilelang.py) · [example_gemm.py](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/examples/gemm/example_gemm.py) · [example_warp_specialize_gemm_barrierpipe_stage2.py](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/examples/warp_specialize/example_warp_specialize_gemm_barrierpipe_stage2.py) |
| `scripts/fixtures/tilelang_batch4/example_vertical_slash_sparse_attn.py.txt` | [example_vertical_slash_sparse_attn.py](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/examples/minference/example_vertical_slash_sparse_attn.py) |
| `scripts/fixtures/tilelang_batch4/example_linear_attn_fwd.py.txt` | [example_linear_attn_fwd.py](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/examples/linear_attention/example_linear_attn_fwd.py) |
| `scripts/fixtures/tilelang_batch4/example_linear_attn_bwd.py.txt` | [example_linear_attn_bwd.py](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/examples/linear_attention/example_linear_attn_bwd.py) |
| `scripts/fixtures/tilelang_batch4/kernel_zoo.py.txt` | [kernel_zoo.py](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/benchmark/compile_speed/kernel_zoo.py) |
| `tests/lean/counterparts/TileLangBatch4.lean` | [example_vertical_slash_sparse_attn.py](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/examples/minference/example_vertical_slash_sparse_attn.py) · [example_linear_attn_fwd.py](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/examples/linear_attention/example_linear_attn_fwd.py) · [example_linear_attn_bwd.py](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/examples/linear_attention/example_linear_attn_bwd.py) · [kernel_zoo.py](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/benchmark/compile_speed/kernel_zoo.py) |

## Triton

[Source and licence at `0add68262ab0a2e33b84524346cb27cbb2787356`](https://github.com/triton-lang/triton/blob/0add68262ab0a2e33b84524346cb27cbb2787356/LICENSE). MIT. The swizzle expansion and its arithmetic specification follow the pinned implementation. Conservatively credited vector-add examples are described in the inventory.

```text
/*
* Copyright 2018-2020 Philippe Tillet
* Copyright 2020-2022 OpenAI
*
* Permission is hereby granted, free of charge, to any person obtaining
* a copy of this software and associated documentation files
* (the "Software"), to deal in the Software without restriction,
* including without limitation the rights to use, copy, modify, merge,
* publish, distribute, sublicense, and/or sell copies of the Software,
* and to permit persons to whom the Software is furnished to do so,
* subject to the following conditions:
*
* The above copyright notice and this permission notice shall be
* included in all copies or substantial portions of the Software.
*
* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
* EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
* MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
* IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
* CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
* TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
* SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
*/
```

### Sources under `MIT`

| File identifiers | Pinned source files |
| --- | --- |
| `README.md`, `bench/examples/VectorAdd/Kernels.lean`, `bench/examples/VectorAdd/VectorAdd.py`, `experiments/interp_gpu/smoke/kernels.py` | [01-vector-add.py](https://github.com/triton-lang/triton/blob/0add68262ab0a2e33b84524346cb27cbb2787356/python/tutorials/01-vector-add.py) |
| `VeriTile/Dist/Frontend/TritonExt/Swizzle.lean`, `tests/lean/dist/SwizzleSource.lean` | [standard.py](https://github.com/triton-lang/triton/blob/0add68262ab0a2e33b84524346cb27cbb2787356/python/triton/language/standard.py) |

## DeepEP

[Source and licence at `b57e5e212ab75350f53c72064333e4fe1076b1da`](https://github.com/deepseek-ai/DeepEP/blob/b57e5e212ab75350f53c72064333e4fe1076b1da/LICENSE). MIT. Reference pin. No litmus implementation was derived from this repository.

```text
MIT License

Copyright (c) 2025 DeepSeek

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## NVIDIA CCCL (libcu++)

NVIDIA Corporation is identified as the documentation copyright holder. The `docs/` tree at this pin has no separate grant for that tree. For the libcu++ examples we infer `Apache-2.0 WITH LLVM-exception` from the libcu++ entry in the root `LICENSE` and the component text. [Root licence, lines 1–4](https://github.com/NVIDIA/cccl/blob/5d63af4077b8ae9c569d55428cb2cdc8ebbc31a5/LICENSE#L1-L4) · [libcu++ licence](https://github.com/NVIDIA/cccl/blob/5d63af4077b8ae9c569d55428cb2cdc8ebbc31a5/libcudacxx/LICENSE.TXT) · [Component licence overview](https://github.com/NVIDIA/cccl/blob/5d63af4077b8ae9c569d55428cb2cdc8ebbc31a5/docs/contributors/license.rst) · [Documentation copyright](https://github.com/NVIDIA/cccl/blob/5d63af4077b8ae9c569d55428cb2cdc8ebbc31a5/docs/conf.py#L25).

### Sources under `Apache-2.0 WITH LLVM-exception`

| File identifiers | Pinned source files |
| --- | --- |
| `a01`, `a02` | [memory_model.rst](https://github.com/NVIDIA/cccl/blob/5d63af4077b8ae9c569d55428cb2cdc8ebbc31a5/docs/libcudacxx/extended_api/memory_model.rst) |

## Locally authored litmus designs

These files implement the project’s original litmus specifications at [the S8.1 revision](https://github.com/VeriInfra-Lab/VeriTile-2/blob/51419efee8944c00d6d6a8296bf708ad2956b1d7/documents/dist/LitmusTable.md). Their MIT identifier applies to the project implementation. The NVIDIA NVSHMEM 3.6.5 manual supplies the API requirements cited in the table.

### Sources under `MIT`

| File identifiers | Pinned source files |
| --- | --- |
| `b05`, `b06`, `c02`, `c03`, `c04`, `c06`, `c07`, `c08` | [LitmusTable.md](https://github.com/VeriInfra-Lab/VeriTile-2/blob/51419efee8944c00d6d6a8296bf708ad2956b1d7/documents/dist/LitmusTable.md) |

## Jointly attributed litmus sources

These files combine the libcu++ examples and MIT material from the separately named repositories. Their expressions preserve the order in the existing mixed-source headers.

### Sources under `(Apache-2.0 WITH LLVM-exception) AND MIT`

| File identifiers | Pinned source files |
| --- | --- |
| `a03` | [memory_model.rst](https://github.com/NVIDIA/cccl/blob/5d63af4077b8ae9c569d55428cb2cdc8ebbc31a5/docs/libcudacxx/extended_api/memory_model.rst) · [common_ops.py](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/common_ops.py) |
| `a10` | [atomic_thread_fence.rst](https://github.com/NVIDIA/cccl/blob/5d63af4077b8ae9c569d55428cb2cdc8ebbc31a5/docs/libcudacxx/extended_api/synchronization_primitives/atomic/atomic_thread_fence.rst) · [builtin.py](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/tilelang/language/builtin.py) |

### Sources under `MIT AND (Apache-2.0 WITH LLVM-exception)`

| File identifiers | Pinned source files |
| --- | --- |
| `a04` | [triton-dist.semantics.rst](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/docs/python-api/triton-dist.semantics.rst) · [memory_model.rst](https://github.com/NVIDIA/cccl/blob/5d63af4077b8ae9c569d55428cb2cdc8ebbc31a5/docs/libcudacxx/extended_api/memory_model.rst) |

### Sources under `MIT`

| File identifiers | Pinned source files |
| --- | --- |
| `c09` | [copy_op.py](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/tilelang/language/copy_op.py) · [builtin.py](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/tilelang/language/builtin.py) |

## TritonBench-G and TorchAO

The redistributed FP4 snapshot comes from the [Apache-2.0 TritonBench corpus](https://github.com/thunlp/TritonBench/blob/603e28a5050e8c268f6883a69709d477a272d49a/LICENSE). Its [task metadata](https://github.com/thunlp/TritonBench/blob/603e28a5050e8c268f6883a69709d477a272d49a/data/TritonBench_G_v1.json) identifies `pytorch/ao`. The original TorchAO file says “Copyright (c) Meta Platforms, Inc. and affiliates.” Its [BSD-3-Clause licence](https://github.com/pytorch/ao/blob/52b6f4d9f9e8dbd5c2e96582f0b39354bfc823b6/LICENSE) says “Copyright 2023 Meta”. Both notices accompany the fixtures. The table records the matched historical source revision; the corpus does not pin its TorchAO revision.

### Sources under `Apache-2.0 AND BSD-3-Clause`

| File identifiers | Pinned source files |
| --- | --- |
| `experiments/floating_point/value_validation/fp4_unscaled/reference/original.py`, `experiments/floating_point/value_validation/fp4_unscaled/reference/original_jit.py` | [fp4_to_bf16.py](https://github.com/thunlp/TritonBench/blob/603e28a5050e8c268f6883a69709d477a272d49a/data/TritonBench_G_v1/fp4_to_bf16.py) · [custom_cast.py](https://github.com/pytorch/ao/blob/52b6f4d9f9e8dbd5c2e96582f0b39354bfc823b6/torchao/prototype/mx_formats/custom_cast.py) |

## VeriTile FA-1 forward

The project-authored FP32 Triton port and its Lean quotation derive from the existing FA-1 forward. Its source is distributed under the [project MIT license](LICENSE), Copyright (c) 2026 Zenan Li.

### Sources under `MIT`

| File identifiers | Pinned source files |
| --- | --- |
| `bench/nanogpt/attention/triton/Forward/kernels.py`, `bench/nanogpt/attention/triton/Forward/Kernels.lean` | [FA-1 strided causal boundary kernel](https://github.com/VeriInfra-Lab/VeriTile-2/blob/d211322c0963df6b23bf000550fb2447aedacf65/VeriTile/Examples/FlashAttention1/Common/Kernels.lean#L433-L498) |

## Historical kernel fixtures and derived code

The three intact Python test fixtures match TritonBench Git blobs at its pinned revision. The [corpus metadata](https://github.com/thunlp/TritonBench/blob/603e28a5050e8c268f6883a69709d477a272d49a/data/TritonBench_G_v1.json) attributes them to Triton, ThunderKittens and FlagGems. The original repositories below establish the underlying sources. The historical revisions are comparable sources. The corpus did not identify the exact revisions it imported.

- Seeded dropout matches Triton's tutorial, under the Triton MIT notice above. The frontend's Philox model uses the [Triton v3.7.1 MIT licence](https://github.com/triton-lang/triton/blob/f797708c0626e5f9840ca5b0a98790e2c7cb09ad/LICENSE).
- Layer normalization includes the one-pass kernel and wrapper from ThunderKittens, which retain “Copyright (c) 2024, Tri Dao.” and credit Triton's layer-normalization tutorial. The corresponding FlashAttention implementation carries the same notice. Retain the [HazyResearch MIT notice](https://github.com/HazyResearch/ThunderKittens/blob/cdfce886b2660a0345a20bc5c7d52efd0db95fc0/LICENSE) (Copyright (c) 2024 HazyResearch, with the MIT permission text above) and [FlashAttention BSD-3-Clause notice](licenses/BSD-3-Clause-FlashAttention.txt) (Copyright (c) 2022, the respective contributors, as shown by the [AUTHORS file](https://github.com/Dao-AILab/flash-attention/blob/0dfb28174333d9eefb7c1dd4292690a8458d1e89/AUTHORS)).
- Uniform sampling combines FlagGems' generator and random helpers, including a fallback explicitly copied from Triton. FlagGems' [Apache-2.0 licence](https://github.com/FlagOpen/FlagGems/blob/72331cfb52c0f9e4fc12146803843b5a13b41c81/LICENSE) says “Copyright © 2024 BAAI. All rights reserved.” The Lean kernel calls the helper, whereas the Python fixture and frontend canonical string reproduce its implementation.
- The Random123 test data carries its [distribution notice](https://github.com/DEShawResearch/random123/blob/726a093cd9a73f3ec3c8d7a70ff10ed8efec8d13/LICENSE), Copyright 2010-2012, D. E. Shaw Research.

- The attention quotation copies the [MIT-licensed historical Lean port](https://github.com/VeriInfra-Lab/VeriTile-2/blob/f71dffb1dc5bcf20f6680f318a83d852dd1e921f/LICENSE), Copyright (c) 2026 Zenan Li. The Python corpus file preserves the two JIT functions from the pinned historical SageAttention source. That revision uses its [BSD-3-Clause licence](licenses/BSD-3-Clause-SageAttention.txt), Copyright (c) 2024, Jintao Zhang. The local closed-form proof applies to this quoted surface kernel.

### Sources under `Apache-2.0 AND BSD-3-Clause AND MIT`

| File identifiers | Pinned source files |
| --- | --- |
| `VeriTile/Examples/AttentionForwardClosedForm.lean` | [data/TritonBench_G_v1/attention_forward_triton.py](https://github.com/thunlp/TritonBench/blob/603e28a5050e8c268f6883a69709d477a272d49a/data/TritonBench_G_v1/attention_forward_triton.py) · [sageattention/attn_qk_int8_per_block_h96.py](https://github.com/thu-ml/SageAttention/blob/1d8f5314f0a6ec6d5f9a63bf0e60a0b55da80dac/sageattention/attn_qk_int8_per_block_h96.py) · [bench/tritonbench_g/attention_forward_triton/AttentionForwardTriton.lean](https://github.com/VeriInfra-Lab/VeriTile-2/blob/f71dffb1dc5bcf20f6680f318a83d852dd1e921f/bench/tritonbench_g/attention_forward_triton/AttentionForwardTriton.lean) |

### Sources under `Apache-2.0 AND MIT`

| File identifiers | Pinned source files |
| --- | --- |
| `scripts/fixtures/source_materializations/seeded_dropout.py.txt` | [data/TritonBench_G_v1/seeded_dropout.py](https://github.com/thunlp/TritonBench/blob/603e28a5050e8c268f6883a69709d477a272d49a/data/TritonBench_G_v1/seeded_dropout.py) · [python/tutorials/04-low-memory-dropout.py](https://github.com/triton-lang/triton/blob/0add68262ab0a2e33b84524346cb27cbb2787356/python/tutorials/04-low-memory-dropout.py) |
| `scripts/fixtures/source_materializations/Kernels.lean.txt` | [data/TritonBench_G_v1/seeded_dropout.py](https://github.com/thunlp/TritonBench/blob/603e28a5050e8c268f6883a69709d477a272d49a/data/TritonBench_G_v1/seeded_dropout.py) · [python/tutorials/04-low-memory-dropout.py](https://github.com/triton-lang/triton/blob/0add68262ab0a2e33b84524346cb27cbb2787356/python/tutorials/04-low-memory-dropout.py) |
| `scripts/fixtures/source_uniform_materializations/uniform_sampling.py.txt` | [data/TritonBench_G_v1/uniform_sampling.py](https://github.com/thunlp/TritonBench/blob/603e28a5050e8c268f6883a69709d477a272d49a/data/TritonBench_G_v1/uniform_sampling.py) · [src/flag_gems/ops/uniform.py](https://github.com/FlagOpen/FlagGems/blob/72331cfb52c0f9e4fc12146803843b5a13b41c81/src/flag_gems/ops/uniform.py) · [src/flag_gems/utils/random_utils.py](https://github.com/FlagOpen/FlagGems/blob/72331cfb52c0f9e4fc12146803843b5a13b41c81/src/flag_gems/utils/random_utils.py) · [python/triton/language/random.py](https://github.com/triton-lang/triton/blob/0add68262ab0a2e33b84524346cb27cbb2787356/python/triton/language/random.py) |
| `VeriTile/Triton/DSL/UniformJitFunctions.lean` | [data/TritonBench_G_v1/uniform_sampling.py](https://github.com/thunlp/TritonBench/blob/603e28a5050e8c268f6883a69709d477a272d49a/data/TritonBench_G_v1/uniform_sampling.py) · [src/flag_gems/utils/random_utils.py](https://github.com/FlagOpen/FlagGems/blob/72331cfb52c0f9e4fc12146803843b5a13b41c81/src/flag_gems/utils/random_utils.py) · [python/triton/language/random.py](https://github.com/triton-lang/triton/blob/0add68262ab0a2e33b84524346cb27cbb2787356/python/triton/language/random.py) |

### Sources under `Apache-2.0 AND MIT AND BSD-3-Clause`

| File identifiers | Pinned source files |
| --- | --- |
| `scripts/fixtures/source_control_materializations/layer_norm_fwd.py.txt` | [data/TritonBench_G_v1/layer_norm_fwd.py](https://github.com/thunlp/TritonBench/blob/603e28a5050e8c268f6883a69709d477a272d49a/data/TritonBench_G_v1/layer_norm_fwd.py) · [tests/python/layernorm/baselines/layer_norm_triton.py](https://github.com/HazyResearch/ThunderKittens/blob/cdfce886b2660a0345a20bc5c7d52efd0db95fc0/tests/python/layernorm/baselines/layer_norm_triton.py) · [flash_attn/ops/triton/layer_norm.py](https://github.com/Dao-AILab/flash-attention/blob/0dfb28174333d9eefb7c1dd4292690a8458d1e89/flash_attn/ops/triton/layer_norm.py) · [python/tutorials/05-layer-norm.py](https://github.com/triton-lang/triton/blob/0add68262ab0a2e33b84524346cb27cbb2787356/python/tutorials/05-layer-norm.py) |
| `scripts/fixtures/source_control_materializations/Kernels.lean.txt` | [data/TritonBench_G_v1/layer_norm_fwd.py](https://github.com/thunlp/TritonBench/blob/603e28a5050e8c268f6883a69709d477a272d49a/data/TritonBench_G_v1/layer_norm_fwd.py) · [tests/python/layernorm/baselines/layer_norm_triton.py](https://github.com/HazyResearch/ThunderKittens/blob/cdfce886b2660a0345a20bc5c7d52efd0db95fc0/tests/python/layernorm/baselines/layer_norm_triton.py) · [flash_attn/ops/triton/layer_norm.py](https://github.com/Dao-AILab/flash-attention/blob/0dfb28174333d9eefb7c1dd4292690a8458d1e89/flash_attn/ops/triton/layer_norm.py) · [python/tutorials/05-layer-norm.py](https://github.com/triton-lang/triton/blob/0add68262ab0a2e33b84524346cb27cbb2787356/python/tutorials/05-layer-norm.py) |

### Sources under `Apache-2.0`

| File identifiers | Pinned source files |
| --- | --- |
| `scripts/fixtures/source_uniform_materializations/Kernels.lean.txt` | [data/TritonBench_G_v1/uniform_sampling.py](https://github.com/thunlp/TritonBench/blob/603e28a5050e8c268f6883a69709d477a272d49a/data/TritonBench_G_v1/uniform_sampling.py) · [src/flag_gems/ops/uniform.py](https://github.com/FlagOpen/FlagGems/blob/72331cfb52c0f9e4fc12146803843b5a13b41c81/src/flag_gems/ops/uniform.py) |

### Sources under `MIT`

| File identifiers | Pinned source files |
| --- | --- |
| `VeriTile/Triton/Random/Philox.lean` | [python/triton/language/random.py](https://github.com/triton-lang/triton/blob/f797708c0626e5f9840ca5b0a98790e2c7cb09ad/python/triton/language/random.py) |
| `site/src/lib/vector-add-record.json` | [python/tutorials/01-vector-add.py](https://github.com/triton-lang/triton/blob/0add68262ab0a2e33b84524346cb27cbb2787356/python/tutorials/01-vector-add.py) |

### Sources under `BSD-3-Clause`

| File identifiers | Pinned source files |
| --- | --- |
| `tests/lean/PhiloxRandom.lean` | [tests/kat_vectors](https://github.com/DEShawResearch/random123/blob/726a093cd9a73f3ec3c8d7a70ff10ed8efec8d13/tests/kat_vectors) |

## Inventory outside the litmus suite

Audited the tracked source tree at `813b9fb5c` on 2026-11-24, including the bench provenance map, kernel quotations, frontend adapters, test formulas, experiment reference snapshots, and the repository history of the vector-add example. Comparing every tracked blob at that revision to all 184 upstream Python blob IDs found four exact copies: FP4, seeded dropout, layer normalization and uniform sampling. Line ranges for these and the translated excerpts are in the headers or adjacent records. The remaining random-profile and proof snapshots in the three fixture directories preserve local adapters, index-domain definitions and proofs. The [TileLang selection](bench/tilelang/examples/SELECTION.md) records proposed source choices; its directory contains a plan and no kernel implementation at this revision.

| Repository candidate | Classification and evidence |
| --- | --- |
| `VeriTile/Dist/Frontend/TritonExt/Swizzle.lean` | Derived. The expansion follows Triton's linear index, group, shortened last group, remainder and final coordinates in order. It adds local validation and fresh registers. [Triton v3.5.1, lines 77–114](https://github.com/triton-lang/triton/blob/0add68262ab0a2e33b84524346cb27cbb2787356/python/triton/language/standard.py#L77-L114) |
| `tests/lean/dist/SwizzleSource.lean` | Derived formula in `result_formula`; the public kernel execution and proof are local. |
| `VeriTile/Dist/Frontend/TritonExt/Constexpr.lean` | Local implementation of documented operations. It checks static shape, bindings and bounds; integer specialization calls Lean's `Nat.nextPowerOfTwo`. The pinned inputs supply call spellings and the specification. [Distributed helper](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/common_ops.py#L270-L272) |
| `bench/examples/VectorAdd/VectorAdd.py` | Conservatively attributed adaptation. The [retained project source](https://github.com/VeriInfra-Lab/VeriTile/blob/3dda9e5a5dfbc7f77f82509f044eb5a8afe7345e/bench/examples/VectorAdd/vector_add.py) matches the load, addition and store sequence of the [Triton tutorial](https://github.com/triton-lang/triton/blob/0add68262ab0a2e33b84524346cb27cbb2787356/python/tutorials/01-vector-add.py#L29-L53) with the mask removed. The historical record does not identify the exact external revision used by the author. |
| `bench/examples/VectorAdd/Kernels.lean` | Derived through that Python body. The two quotations preserve the full tile and its commuted addition. |
| `README.md` | Derived excerpt. The quick start reproduces the six-line body of this vector-add quotation and links its Python source. |
| `experiments/interp_gpu/smoke/kernels.py` | Conservatively attributed masked tutorial-style add; the GPU launch, sentinel check and Torch harness functions are local. |
| `experiments/floating_point/value_validation/fp4_unscaled/reference/original.py` | Derived. Byte-identical to the fixed TritonBench-G source (SHA-256 `8571cb56ce932af6a7dd68e4047ee0863984812ac303d0d2959fc544a65e9958`). The corpus identifies TorchAO, whose historical kernel has an identical Python AST and whose helper uses the same bit unpack, special cases and conversion. |
| `experiments/floating_point/value_validation/fp4_unscaled/reference/original_jit.py` | Derived. The [experiment's extraction and digest record](experiments/floating_point/value_validation/fp4_unscaled/reference/reference.json) binds its exact two decorated functions from the preceding file. These two frozen payloads keep byte-identical source and nearby three-line attribution sidecars; prepending comments would invalidate their accepted source, line and extraction receipts. A proposal to embed the headers must version and regenerate the reference and revalidate the experiment before replacing those bytes. |
| `scripts/fixtures/source_materializations/seeded_dropout.py.txt` | Derived. The complete Python fixture has the same Git blob ID as its pinned corpus file. |
| `scripts/fixtures/source_materializations/Kernels.lean.txt` | Derived. This frozen Lean fixture transcribes the two-variant seeded dropout kernel. Its fixture README records the SHA-256. |
| `scripts/fixtures/source_control_materializations/layer_norm_fwd.py.txt` | Derived. The complete Python fixture has the same Git blob ID as its pinned corpus file. |
| `scripts/fixtures/source_control_materializations/Kernels.lean.txt` | Derived. This frozen Lean fixture transcribes the one-pass layer-normalization kernel with residual and dropout branches. Its fixture README records the SHA-256. |
| `scripts/fixtures/source_uniform_materializations/uniform_sampling.py.txt` | Derived. The complete Python fixture has the same Git blob ID as its pinned corpus file. |
| `scripts/fixtures/source_uniform_materializations/Kernels.lean.txt` | Derived. This frozen Lean fixture transcribes the four-result uniform generator kernel. Its fixture README records the SHA-256. |
| `VeriTile/Triton/DSL/UniformJitFunctions.lean` | Derived. Its canonical string embeds the copied FlagGems/Triton dtype-dispatch fallback body. |
| `VeriTile/Triton/Random/Philox.lean` | Conservatively attributed. The 32-bit round and key-update expressions and uniform conversion reproduce the named Triton 3.7.1 algorithm. |
| `tests/lean/PhiloxRandom.lean` | Derived data. The six independent test vectors are transcribed from Random123. Local rounding and decoder checks follow. |
| `site/src/lib/vector-add-record.json` | Derived quotation. The generated homepage proof record embeds the six-line add body and its mutation. It uses a sidecar because its JSON format has no comments. |
| `VeriTile/Examples/AttentionForwardClosedForm.lean` | Derived surface quotation. All 61 lines of the surface kernel match the historical Lean port. Its two fixed Python JIT functions match the historical SageAttention functions by AST. The closed-form proofs are local. |
| Remaining 17 local bench Python examples and their Lean quotations | Locally authored from independent specifications; the [per-example provenance table](bench/examples/SOURCE_PROVENANCE.md) identifies each file. The separately hosted `TritonBenchVectorAddition` example belongs to the external corpus review below. |
| `bench/tritonbench_g/*/*.py` | Moved out of this repository. The inventory above covers the retained corpus payloads, quotations and frozen translations in other directories. A fix in the owning repository is still required. |

### TritonBench-G redistribution handoff

[Issue #4](https://github.com/VeriInfra-Lab/VeriTile-2/issues/4) recorded 173 copied Python sources with added annotations. At the pinned revisions there are **184** one-task Python files in [VeriTileBench's corpus](https://github.com/VeriInfra-Lab/VeriTileBench/tree/38f575bf4a08c91ab36df2393e42a895adc50d06/bench/tritonbench_g) and 184 in [TritonBench's corpus](https://github.com/thunlp/TritonBench/tree/603e28a5050e8c268f6883a69709d477a272d49a/data/TritonBench_G_v1). Pair `bench/tritonbench_g/<task>/<task>.py` with `data/TritonBench_G_v1/<task>.py`. All 184 basenames match; all paired Git blob IDs differ. A differing blob identifies a file for inspection, not the nature of the edit.

The follow-up belongs in **VeriInfra-Lab/VeriTileBench**. Its deliverable is a 184-row manifest plus the [separate example](https://github.com/VeriInfra-Lab/VeriTileBench/blob/38f575bf4a08c91ab36df2393e42a895adc50d06/bench/examples/TritonBenchVectorAddition/TritonBenchVectorAddition.py) and corresponding Lean translations. For each task, use the [dataset's `file` and `repo` fields](https://github.com/thunlp/TritonBench/blob/603e28a5050e8c268f6883a69709d477a272d49a/data/TritonBench_G_v1.json) to trace file-level notices, holders and licence texts in the original repository as well as the Apache-2.0 corpus. Review the diff, identify modifications explicitly, retain applicable notices and place the licence texts with the distribution. Flag unresolved or restricted origins for review before redistribution. Acceptance is a one-to-one source/translation inventory, checked headers and real pins/paths, the four attribution mutations, and the owning repository's source-correspondence and receipt checks for changed bytes. Neither pinned corpus tree contains a root `NOTICE` file.

## VeriTileBench interpreter fixtures

The Lean and Python bodies below are the fixed VeriTileBench versions.
Retain the [VeriTileBench MIT notice](licenses/MIT-VeriTileBench.txt)
from [the pinned licence](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/LICENSE).

The TritonBench-G corpus identifies the matrix reduction source as
[jeromeku/triton-aot](https://github.com/jeromeku/triton-aot/blob/a1bd0204795c5bddff8ae86d2fdbc4ebadbc3af7/LICENSE)
(MIT, copyright Philippe Tillet and OpenAI). The corpus distribution is
[Apache-2.0](licenses/Apache-2.0.txt). The corpus does not pin the exact
Triton-AOT source revision.

The corpus attributes the softmax fixture to pytorch-labs/triton-cpu, now
[meta-pytorch/triton-cpu](https://github.com/meta-pytorch/triton-cpu/blob/845bd196c47b04c149e82afecc6f01a1735693fa/LICENSE)
(MIT). Its historical revision is unspecified. The table pins the actual copied files.

The corpus attributes `softmax_triton2` to
[microsoft/triton-shared](https://github.com/microsoft/triton-shared/blob/050b93ae9c737111f1ca425d793419b32427a971/LICENSE)
(MIT). The table pins the redistributed Python and Lean files.

The Family C2 files (recurrent, chunked-sequence, rotary and concurrent tasks) are
listed in the same table. Tracing each task to its upstream repository and licence is
the VeriTileBench manifest follow-up described above.

### Sources under `MIT`

| File identifiers | Pinned source files |
| --- | --- |
| `bench/tritonbench_g/matrix_reduction/Kernels.lean` | [Lean mirror](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/matrix_reduction/Kernels.lean) |
| `bench/tritonbench_g/matrix_reduction/matrix_reduction.py` | [Python source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/matrix_reduction/matrix_reduction.py) |
| `bench/tritonbench_g/softmax_triton1/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/softmax_triton1/Kernels.lean) |
| `bench/tritonbench_g/softmax_triton1/softmax_triton1.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/softmax_triton1/softmax_triton1.py) |
| `bench/tritonbench_g/softmax_triton2/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/softmax_triton2/Kernels.lean) |
| `bench/tritonbench_g/softmax_triton2/softmax_triton2.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/softmax_triton2/softmax_triton2.py) |
| `bench/tritonbench_g/triton_softmax/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/triton_softmax/Kernels.lean) |
| `bench/tritonbench_g/triton_softmax/triton_softmax.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/triton_softmax/triton_softmax.py) |
| `bench/tritonbench_g/softmax_triton3/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/softmax_triton3/Kernels.lean) |
| `bench/tritonbench_g/softmax_triton3/softmax_triton3.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/softmax_triton3/softmax_triton3.py) |
| `bench/tritonbench_g/log_softmax/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/log_softmax/Kernels.lean) |
| `bench/tritonbench_g/log_softmax/log_softmax.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/log_softmax/log_softmax.py) |
| `bench/tritonbench_g/logsumexp_fwd/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/logsumexp_fwd/Kernels.lean) |
| `bench/tritonbench_g/logsumexp_fwd/logsumexp_fwd.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/logsumexp_fwd/logsumexp_fwd.py) |
| `bench/tritonbench_g/mean_reduction/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/mean_reduction/Kernels.lean) |
| `bench/tritonbench_g/mean_reduction/mean_reduction.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/mean_reduction/mean_reduction.py) |
| `bench/tritonbench_g/ksoftmax_triton/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/ksoftmax_triton/Kernels.lean) |
| `bench/tritonbench_g/ksoftmax_triton/ksoftmax_triton.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/ksoftmax_triton/ksoftmax_triton.py) |
| `bench/tritonbench_g/token_softmax_llama/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/token_softmax_llama/Kernels.lean) |
| `bench/tritonbench_g/token_softmax_llama/token_softmax_llama.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/token_softmax_llama/token_softmax_llama.py) |
| `bench/tritonbench_g/token_softmax_bloom/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/token_softmax_bloom/Kernels.lean) |
| `bench/tritonbench_g/token_softmax_bloom/token_softmax_bloom.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/token_softmax_bloom/token_softmax_bloom.py) |
| `bench/tritonbench_g/l2_norm_triton1/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/l2_norm_triton1/Kernels.lean) |
| `bench/tritonbench_g/l2_norm_triton1/l2_norm_triton1.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/l2_norm_triton1/l2_norm_triton1.py) |
| `bench/tritonbench_g/l2_norm_triton2/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/l2_norm_triton2/Kernels.lean) |
| `bench/tritonbench_g/l2_norm_triton2/l2_norm_triton2.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/l2_norm_triton2/l2_norm_triton2.py) |
| `bench/tritonbench_g/l2_norm_bwd/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/l2_norm_bwd/Kernels.lean) |
| `bench/tritonbench_g/l2_norm_bwd/l2_norm_bwd.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/l2_norm_bwd/l2_norm_bwd.py) |
| `bench/tritonbench_g/rms_norm_triton/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/rms_norm_triton/Kernels.lean) |
| `bench/tritonbench_g/rms_norm_triton/rms_norm_triton.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/rms_norm_triton/rms_norm_triton.py) |
| `bench/tritonbench_g/rmsnorm_fused/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/rmsnorm_fused/Kernels.lean) |
| `bench/tritonbench_g/rmsnorm_fused/rmsnorm_fused.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/rmsnorm_fused/rmsnorm_fused.py) |
| `bench/tritonbench_g/rmsnorm_fused_llama/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/rmsnorm_fused_llama/Kernels.lean) |
| `bench/tritonbench_g/rmsnorm_fused_llama/rmsnorm_fused_llama.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/rmsnorm_fused_llama/rmsnorm_fused_llama.py) |
| `bench/tritonbench_g/rmsnorm_implementation/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/rmsnorm_implementation/Kernels.lean) |
| `bench/tritonbench_g/rmsnorm_implementation/rmsnorm_implementation.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/rmsnorm_implementation/rmsnorm_implementation.py) |
| `bench/tritonbench_g/rmsnorm_implementation/Proofs/Sources/Parameters.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/rmsnorm_implementation/Proofs/Sources/Parameters.lean) |
| `bench/tritonbench_g/fast_rms_layernorm/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/fast_rms_layernorm/Kernels.lean) |
| `bench/tritonbench_g/fast_rms_layernorm/fast_rms_layernorm.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/fast_rms_layernorm/fast_rms_layernorm.py) |
| `bench/tritonbench_g/fast_layernorm/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/fast_layernorm/Kernels.lean) |
| `bench/tritonbench_g/fast_layernorm/fast_layernorm.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/fast_layernorm/fast_layernorm.py) |
| `bench/tritonbench_g/layer_norm_triton/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/layer_norm_triton/Kernels.lean) |
| `bench/tritonbench_g/layer_norm_triton/layer_norm_triton.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/layer_norm_triton/layer_norm_triton.py) |
| `bench/tritonbench_g/layer_norm_liger/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/layer_norm_liger/Kernels.lean) |
| `bench/tritonbench_g/layer_norm_liger/layer_norm_liger.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/layer_norm_liger/layer_norm_liger.py) |
| `bench/tritonbench_g/layer_norm_ops/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/layer_norm_ops/Kernels.lean) |
| `bench/tritonbench_g/layer_norm_ops/layer_norm_ops.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/layer_norm_ops/layer_norm_ops.py) |
| `bench/tritonbench_g/layer_norm_fwd/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/layer_norm_fwd/Kernels.lean) |
| `bench/tritonbench_g/layer_norm_fwd/layer_norm_fwd.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/layer_norm_fwd/layer_norm_fwd.py) |
| `bench/tritonbench_g/layernorm_fwd_triton/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/layernorm_fwd_triton/Kernels.lean) |
| `bench/tritonbench_g/layernorm_fwd_triton/layernorm_fwd_triton.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/layernorm_fwd_triton/layernorm_fwd_triton.py) |
| `bench/tritonbench_g/fused_layernorm_triton/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/fused_layernorm_triton/Kernels.lean) |
| `bench/tritonbench_g/fused_layernorm_triton/fused_layernorm_triton.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/fused_layernorm_triton/fused_layernorm_triton.py) |
| `bench/tritonbench_g/fused_layernorm_triton/Proofs/Support/SourceTypes.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/fused_layernorm_triton/Proofs/Support/SourceTypes.lean) |
| `bench/tritonbench_g/layer_norm_welfold/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/layer_norm_welfold/Kernels.lean) |
| `bench/tritonbench_g/layer_norm_welfold/layer_norm_welfold.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/layer_norm_welfold/layer_norm_welfold.py) |
| `bench/tritonbench_g/vector_addition/Proofs/Support/Parameters.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/vector_addition/Proofs/Support/Parameters.lean) |
| `bench/tritonbench_g/cross_entropy1/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/cross_entropy1/Kernels.lean) |
| `bench/tritonbench_g/cross_entropy1/cross_entropy1.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/cross_entropy1/cross_entropy1.py) |
| `bench/tritonbench_g/cross_entropy2/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/cross_entropy2/Kernels.lean) |
| `bench/tritonbench_g/cross_entropy2/cross_entropy2.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/cross_entropy2/cross_entropy2.py) |
| `bench/tritonbench_g/cross_entropy_ops/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/cross_entropy_ops/Kernels.lean) |
| `bench/tritonbench_g/cross_entropy_ops/cross_entropy_ops.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/cross_entropy_ops/cross_entropy_ops.py) |
| `bench/tritonbench_g/fast_ce_loss/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/fast_ce_loss/Kernels.lean) |
| `bench/tritonbench_g/fast_ce_loss/fast_ce_loss.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/fast_ce_loss/fast_ce_loss.py) |
| `bench/tritonbench_g/kldiv_compute/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/kldiv_compute/Kernels.lean) |
| `bench/tritonbench_g/kldiv_compute/kldiv_compute.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/kldiv_compute/kldiv_compute.py) |
| `bench/tritonbench_g/kldiv_compute/Proofs/Support/Parameters.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/kldiv_compute/Proofs/Support/Parameters.lean) |
| `bench/tritonbench_g/kldiv_ops/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/kldiv_ops/Kernels.lean) |
| `bench/tritonbench_g/kldiv_ops/kldiv_ops.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/kldiv_ops/kldiv_ops.py) |
| `bench/tritonbench_g/kldiv_ops/Proofs/Sources/Parameters.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/kldiv_ops/Proofs/Sources/Parameters.lean) |
| `bench/tritonbench_g/kldiv_triton/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/kldiv_triton/Kernels.lean) |
| `bench/tritonbench_g/kldiv_triton/kldiv_triton.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/kldiv_triton/kldiv_triton.py) |
| `bench/tritonbench_g/max_reduction/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/max_reduction/Kernels.lean) |
| `bench/tritonbench_g/max_reduction/max_reduction.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/max_reduction/max_reduction.py) |
| `bench/tritonbench_g/softmax_flaggems/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/softmax_flaggems/Kernels.lean) |
| `bench/tritonbench_g/softmax_flaggems/softmax_flaggems.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/softmax_flaggems/softmax_flaggems.py) |
| `bench/tritonbench_g/softmax_optimize/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/softmax_optimize/Kernels.lean) |
| `bench/tritonbench_g/softmax_optimize/softmax_optimize.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/softmax_optimize/softmax_optimize.py) |
| `bench/tritonbench_g/batched_vecmat_mult/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/batched_vecmat_mult/Kernels.lean) |
| `bench/tritonbench_g/batched_vecmat_mult/Proofs/Sources/Parameters.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/batched_vecmat_mult/Proofs/Sources/Parameters.lean) |
| `bench/tritonbench_g/batched_vecmat_mult/batched_vecmat_mult.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/batched_vecmat_mult/batched_vecmat_mult.py) |
| `bench/tritonbench_g/bmm_chunk_bwd/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/bmm_chunk_bwd/Kernels.lean) |
| `bench/tritonbench_g/bmm_chunk_bwd/Proofs/Sources/Mathematical_RealMath.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/bmm_chunk_bwd/Proofs/Sources/Mathematical_RealMath.lean) |
| `bench/tritonbench_g/bmm_chunk_bwd/Proofs/Support/Parameters.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/bmm_chunk_bwd/Proofs/Support/Parameters.lean) |
| `bench/tritonbench_g/bmm_chunk_bwd/bmm_chunk_bwd.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/bmm_chunk_bwd/bmm_chunk_bwd.py) |
| `bench/tritonbench_g/bmm_chunk_fwd/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/bmm_chunk_fwd/Kernels.lean) |
| `bench/tritonbench_g/bmm_chunk_fwd/Proofs/Sources/DTypes.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/bmm_chunk_fwd/Proofs/Sources/DTypes.lean) |
| `bench/tritonbench_g/bmm_chunk_fwd/bmm_chunk_fwd.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/bmm_chunk_fwd/bmm_chunk_fwd.py) |
| `bench/tritonbench_g/bmm_optimized/Contract.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/bmm_optimized/Contract.lean) |
| `bench/tritonbench_g/bmm_optimized/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/bmm_optimized/Kernels.lean) |
| `bench/tritonbench_g/bmm_optimized/Proofs/Sources/Arithmetic.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/bmm_optimized/Proofs/Sources/Arithmetic.lean) |
| `bench/tritonbench_g/bmm_optimized/Proofs/Sources/Bounds.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/bmm_optimized/Proofs/Sources/Bounds.lean) |
| `bench/tritonbench_g/bmm_optimized/Proofs/Sources/Contract.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/bmm_optimized/Proofs/Sources/Contract.lean) |
| `bench/tritonbench_g/bmm_optimized/Proofs/Sources/Grid.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/bmm_optimized/Proofs/Sources/Grid.lean) |
| `bench/tritonbench_g/bmm_optimized/Proofs/Sources/Host.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/bmm_optimized/Proofs/Sources/Host.lean) |
| `bench/tritonbench_g/bmm_optimized/Proofs/Sources/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/bmm_optimized/Proofs/Sources/Kernels.lean) |
| `bench/tritonbench_g/bmm_optimized/Proofs/Sources/Mathematical_RealGrid.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/bmm_optimized/Proofs/Sources/Mathematical_RealGrid.lean) |
| `bench/tritonbench_g/bmm_optimized/Proofs/Sources/Mathematical_RealMath.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/bmm_optimized/Proofs/Sources/Mathematical_RealMath.lean) |
| `bench/tritonbench_g/bmm_optimized/Proofs/Sources/Memory.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/bmm_optimized/Proofs/Sources/Memory.lean) |
| `bench/tritonbench_g/bmm_optimized/Proofs/Sources/Native.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/bmm_optimized/Proofs/Sources/Native.lean) |
| `bench/tritonbench_g/bmm_optimized/Proofs/Sources/Scatter.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/bmm_optimized/Proofs/Sources/Scatter.lean) |
| `bench/tritonbench_g/bmm_optimized/Proofs/Sources/SourceIndex.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/bmm_optimized/Proofs/Sources/SourceIndex.lean) |
| `bench/tritonbench_g/bmm_optimized/Proofs/Sources/Spec.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/bmm_optimized/Proofs/Sources/Spec.lean) |
| `bench/tritonbench_g/bmm_optimized/Proofs/Sources/Whole.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/bmm_optimized/Proofs/Sources/Whole.lean) |
| `bench/tritonbench_g/bmm_optimized/bmm_optimized.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/bmm_optimized/bmm_optimized.py) |
| `bench/tritonbench_g/int4_matmul/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/int4_matmul/Kernels.lean) |
| `bench/tritonbench_g/int4_matmul/int4_matmul.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/int4_matmul/int4_matmul.py) |
| `bench/tritonbench_g/iv_dependent_matmul/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/iv_dependent_matmul/Kernels.lean) |
| `bench/tritonbench_g/iv_dependent_matmul/Proofs/Support/SourceTypes.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/iv_dependent_matmul/Proofs/Support/SourceTypes.lean) |
| `bench/tritonbench_g/iv_dependent_matmul/iv_dependent_matmul.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/iv_dependent_matmul/iv_dependent_matmul.py) |
| `bench/tritonbench_g/matmul_dequant_int4/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/matmul_dequant_int4/Kernels.lean) |
| `bench/tritonbench_g/matmul_dequant_int4/matmul_dequant_int4.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/matmul_dequant_int4/matmul_dequant_int4.py) |
| `bench/tritonbench_g/matmul_dequantize/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/matmul_dequantize/Kernels.lean) |
| `bench/tritonbench_g/matmul_dequantize/matmul_dequantize.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/matmul_dequantize/matmul_dequantize.py) |
| `bench/tritonbench_g/matmul_kernel/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/matmul_kernel/Kernels.lean) |
| `bench/tritonbench_g/matmul_kernel/Proofs/HostKernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/matmul_kernel/Proofs/HostKernels.lean) |
| `bench/tritonbench_g/matmul_kernel/matmul_kernel.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/matmul_kernel/matmul_kernel.py) |
| `bench/tritonbench_g/matmul_triton1/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/matmul_triton1/Kernels.lean) |
| `bench/tritonbench_g/matmul_triton1/Proofs/Sources/Parameters.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/matmul_triton1/Proofs/Sources/Parameters.lean) |
| `bench/tritonbench_g/matmul_triton1/matmul_triton1.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/matmul_triton1/matmul_triton1.py) |
| `bench/tritonbench_g/matmul_triton2/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/matmul_triton2/Kernels.lean) |
| `bench/tritonbench_g/matmul_triton2/Proofs/Sources/Parameters.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/matmul_triton2/Proofs/Sources/Parameters.lean) |
| `bench/tritonbench_g/matmul_triton2/matmul_triton2.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/matmul_triton2/matmul_triton2.py) |
| `bench/tritonbench_g/matrix_vector_multip/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/matrix_vector_multip/Kernels.lean) |
| `bench/tritonbench_g/matrix_vector_multip/Proofs/Sources/Parameters.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/matrix_vector_multip/Proofs/Sources/Parameters.lean) |
| `bench/tritonbench_g/matrix_vector_multip/matrix_vector_multip.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/matrix_vector_multip/matrix_vector_multip.py) |
| `bench/tritonbench_g/triton_conv2d_fwd/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/triton_conv2d_fwd/Kernels.lean) |
| `bench/tritonbench_g/triton_conv2d_fwd/Proofs/Support/Model.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/triton_conv2d_fwd/Proofs/Support/Model.lean) |
| `bench/tritonbench_g/triton_conv2d_fwd/triton_conv2d_fwd.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/triton_conv2d_fwd/triton_conv2d_fwd.py) |
| `bench/tritonbench_g/bgmv_expand_slice/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/bgmv_expand_slice/Kernels.lean) |
| `bench/tritonbench_g/bgmv_expand_slice/Proofs/Sources/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/bgmv_expand_slice/Proofs/Sources/Kernels.lean) |
| `bench/tritonbench_g/bgmv_expand_slice/Proofs/Sources/Mathematical_Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/bgmv_expand_slice/Proofs/Sources/Mathematical_Kernels.lean) |
| `bench/tritonbench_g/bgmv_expand_slice/Proofs/Support/Definitions.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/bgmv_expand_slice/Proofs/Support/Definitions.lean) |
| `bench/tritonbench_g/bgmv_expand_slice/bgmv_expand_slice.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/bgmv_expand_slice/bgmv_expand_slice.py) |
| `bench/tritonbench_g/bgmv_shrink_kernel/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/bgmv_shrink_kernel/Kernels.lean) |
| `bench/tritonbench_g/bgmv_shrink_kernel/Proofs/Sources/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/bgmv_shrink_kernel/Proofs/Sources/Kernels.lean) |
| `bench/tritonbench_g/bgmv_shrink_kernel/Proofs/Sources/Mathematical_Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/bgmv_shrink_kernel/Proofs/Sources/Mathematical_Kernels.lean) |
| `bench/tritonbench_g/bgmv_shrink_kernel/Proofs/Support/Types.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/bgmv_shrink_kernel/Proofs/Support/Types.lean) |
| `bench/tritonbench_g/bgmv_shrink_kernel/bgmv_shrink_kernel.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/bgmv_shrink_kernel/bgmv_shrink_kernel.py) |
| `bench/tritonbench_g/dequantize_matmul/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/dequantize_matmul/Kernels.lean) |
| `bench/tritonbench_g/dequantize_matmul/dequantize_matmul.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/dequantize_matmul/dequantize_matmul.py) |
| `bench/tritonbench_g/dequantize_rowwise/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/dequantize_rowwise/Kernels.lean) |
| `bench/tritonbench_g/dequantize_rowwise/dequantize_rowwise.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/dequantize_rowwise/dequantize_rowwise.py) |
| `bench/tritonbench_g/fp4_to_bf16/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/fp4_to_bf16/Kernels.lean) |
| `bench/tritonbench_g/fp4_to_bf16/Proofs/Support/SourceTypes.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/fp4_to_bf16/Proofs/Support/SourceTypes.lean) |
| `bench/tritonbench_g/fp4_to_bf16/fp4_to_bf16.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/fp4_to_bf16/fp4_to_bf16.py) |
| `bench/tritonbench_g/kcache_copy_triton/Proofs/Sources/Mathematical_KcacheCopyTriton.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/kcache_copy_triton/Proofs/Sources/Mathematical_KcacheCopyTriton.lean) |
| `bench/tritonbench_g/kcache_copy_triton/Proofs/Sources/Mathematical_TypedCopy.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/kcache_copy_triton/Proofs/Sources/Mathematical_TypedCopy.lean) |
| `bench/tritonbench_g/lora_expand_gemv/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/lora_expand_gemv/Kernels.lean) |
| `bench/tritonbench_g/lora_expand_gemv/Proofs/Sources/Mathematical_FPTypedSource.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/lora_expand_gemv/Proofs/Sources/Mathematical_FPTypedSource.lean) |
| `bench/tritonbench_g/lora_expand_gemv/Proofs/Sources/Parameters.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/lora_expand_gemv/Proofs/Sources/Parameters.lean) |
| `bench/tritonbench_g/lora_expand_gemv/Proofs/Support/SourceTypes.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/lora_expand_gemv/Proofs/Support/SourceTypes.lean) |
| `bench/tritonbench_g/lora_expand_gemv/lora_expand_gemv.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/lora_expand_gemv/lora_expand_gemv.py) |
| `bench/tritonbench_g/matmul_dequant_int4/Proofs/Sources/Mathematical_Binary16.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/matmul_dequant_int4/Proofs/Sources/Mathematical_Binary16.lean) |
| `bench/tritonbench_g/matmul_tma/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/matmul_tma/Kernels.lean) |
| `bench/tritonbench_g/matmul_tma/Proofs/Sources/Parameters.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/matmul_tma/Proofs/Sources/Parameters.lean) |
| `bench/tritonbench_g/matmul_tma/matmul_tma.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/matmul_tma/matmul_tma.py) |
| `bench/tritonbench_g/matrix_reduction/Proofs/BinaryConversion.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/matrix_reduction/Proofs/BinaryConversion.lean) |
| `bench/tritonbench_g/matrix_reduction/Proofs/BitEncoding.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/matrix_reduction/Proofs/BitEncoding.lean) |
| `bench/tritonbench_g/matrix_reduction/Proofs/MachineMax.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/matrix_reduction/Proofs/MachineMax.lean) |
| `bench/tritonbench_g/matrix_reduction/Proofs/OrderKey.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/matrix_reduction/Proofs/OrderKey.lean) |
| `bench/tritonbench_g/matrix_reduction/Proofs/TypedSource.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/matrix_reduction/Proofs/TypedSource.lean) |
| `bench/tritonbench_g/quantize_kv_copy/Proofs/Sources/Mathematical_FP32Profile.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/quantize_kv_copy/Proofs/Sources/Mathematical_FP32Profile.lean) |
| `bench/tritonbench_g/quantize_kv_transform/Proofs/Sources/Mathematical_MixedBits.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/quantize_kv_transform/Proofs/Sources/Mathematical_MixedBits.lean) |
| `bench/tritonbench_g/sgmv_expand_slice/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/sgmv_expand_slice/Kernels.lean) |
| `bench/tritonbench_g/sgmv_expand_slice/Proofs/Support/SourceTypes.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/sgmv_expand_slice/Proofs/Support/SourceTypes.lean) |
| `bench/tritonbench_g/sgmv_expand_slice/sgmv_expand_slice.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/sgmv_expand_slice/sgmv_expand_slice.py) |
| `bench/tritonbench_g/adam_update_triton/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/adam_update_triton/Kernels.lean) |
| `bench/tritonbench_g/adam_update_triton/adam_update_triton.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/adam_update_triton/adam_update_triton.py) |
| `bench/tritonbench_g/cache_transform_triton/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/cache_transform_triton/Kernels.lean) |
| `bench/tritonbench_g/cache_transform_triton/cache_transform_triton.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/cache_transform_triton/cache_transform_triton.py) |
| `bench/tritonbench_g/chunk_cumsum_vector/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/chunk_cumsum_vector/Kernels.lean) |
| `bench/tritonbench_g/chunk_cumsum_vector/chunk_cumsum_vector.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/chunk_cumsum_vector/chunk_cumsum_vector.py) |
| `bench/tritonbench_g/decay_cumsum/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/decay_cumsum/Kernels.lean) |
| `bench/tritonbench_g/decay_cumsum/Proofs/Sources/Parameters.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/decay_cumsum/Proofs/Sources/Parameters.lean) |
| `bench/tritonbench_g/decay_cumsum/decay_cumsum.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/decay_cumsum/decay_cumsum.py) |
| `bench/tritonbench_g/destindex_copy/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/destindex_copy/Kernels.lean) |
| `bench/tritonbench_g/destindex_copy/destindex_copy.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/destindex_copy/destindex_copy.py) |
| `bench/tritonbench_g/destindex_copy_kv1/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/destindex_copy_kv1/Kernels.lean) |
| `bench/tritonbench_g/destindex_copy_kv1/destindex_copy_kv1.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/destindex_copy_kv1/destindex_copy_kv1.py) |
| `bench/tritonbench_g/destindex_copy_kv2/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/destindex_copy_kv2/Kernels.lean) |
| `bench/tritonbench_g/destindex_copy_kv2/destindex_copy_kv2.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/destindex_copy_kv2/destindex_copy_kv2.py) |
| `bench/tritonbench_g/embedding_triton_kernel/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/embedding_triton_kernel/Kernels.lean) |
| `bench/tritonbench_g/embedding_triton_kernel/embedding_triton_kernel.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/embedding_triton_kernel/embedding_triton_kernel.py) |
| `bench/tritonbench_g/index_select_bwd/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/index_select_bwd/Kernels.lean) |
| `bench/tritonbench_g/index_select_bwd/index_select_bwd.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/index_select_bwd/index_select_bwd.py) |
| `bench/tritonbench_g/index_select_cat/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/index_select_cat/Kernels.lean) |
| `bench/tritonbench_g/index_select_cat/index_select_cat.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/index_select_cat/index_select_cat.py) |
| `bench/tritonbench_g/kcache_copy_triton/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/kcache_copy_triton/Kernels.lean) |
| `bench/tritonbench_g/kcache_copy_triton/kcache_copy_triton.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/kcache_copy_triton/kcache_copy_triton.py) |
| `bench/tritonbench_g/kv_cache_copy/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/kv_cache_copy/Kernels.lean) |
| `bench/tritonbench_g/kv_cache_copy/Proofs/Sources/Parameters.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/kv_cache_copy/Proofs/Sources/Parameters.lean) |
| `bench/tritonbench_g/kv_cache_copy/kv_cache_copy.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/kv_cache_copy/kv_cache_copy.py) |
| `bench/tritonbench_g/kv_cache_filling/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/kv_cache_filling/Kernels.lean) |
| `bench/tritonbench_g/kv_cache_filling/kv_cache_filling.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/kv_cache_filling/kv_cache_filling.py) |
| `bench/tritonbench_g/masked_select/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/masked_select/Kernels.lean) |
| `bench/tritonbench_g/masked_select/Proofs/Sources/Parameters.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/masked_select/Proofs/Sources/Parameters.lean) |
| `bench/tritonbench_g/masked_select/masked_select.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/masked_select/masked_select.py) |
| `bench/tritonbench_g/matrix_transpose/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/matrix_transpose/Kernels.lean) |
| `bench/tritonbench_g/matrix_transpose/matrix_transpose.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/matrix_transpose/matrix_transpose.py) |
| `bench/tritonbench_g/nested_loops_processing/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/nested_loops_processing/Kernels.lean) |
| `bench/tritonbench_g/nested_loops_processing/nested_loops_processing.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/nested_loops_processing/nested_loops_processing.py) |
| `bench/tritonbench_g/reversed_cumsum/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/reversed_cumsum/Kernels.lean) |
| `bench/tritonbench_g/reversed_cumsum/reversed_cumsum.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/reversed_cumsum/reversed_cumsum.py) |
| `bench/tritonbench_g/reversed_cumsum_scalar/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/reversed_cumsum_scalar/Kernels.lean) |
| `bench/tritonbench_g/var_len_copy/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/var_len_copy/Kernels.lean) |
| `bench/tritonbench_g/var_len_copy/var_len_copy.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/var_len_copy/var_len_copy.py) |
| `bench/tritonbench_g/chunk_bwd_dqkg/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/chunk_bwd_dqkg/Kernels.lean) |
| `bench/tritonbench_g/chunk_bwd_dqkg/chunk_bwd_dqkg.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/chunk_bwd_dqkg/chunk_bwd_dqkg.py) |
| `bench/tritonbench_g/chunk_delta_fwd/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/chunk_delta_fwd/Kernels.lean) |
| `bench/tritonbench_g/chunk_delta_fwd/Proofs/Sources/Parameters.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/chunk_delta_fwd/Proofs/Sources/Parameters.lean) |
| `bench/tritonbench_g/chunk_delta_fwd/chunk_delta_fwd.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/chunk_delta_fwd/chunk_delta_fwd.py) |
| `bench/tritonbench_g/chunk_gate_recurrence/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/chunk_gate_recurrence/Kernels.lean) |
| `bench/tritonbench_g/chunk_gate_recurrence/Proofs/Support/SourceTypes.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/chunk_gate_recurrence/Proofs/Support/SourceTypes.lean) |
| `bench/tritonbench_g/chunk_gate_recurrence/chunk_gate_recurrence.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/chunk_gate_recurrence/chunk_gate_recurrence.py) |
| `bench/tritonbench_g/chunk_gated_attention/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/chunk_gated_attention/Kernels.lean) |
| `bench/tritonbench_g/chunk_gated_attention/chunk_gated_attention.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/chunk_gated_attention/chunk_gated_attention.py) |
| `bench/tritonbench_g/chunk_gla_fwd/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/chunk_gla_fwd/Kernels.lean) |
| `bench/tritonbench_g/chunk_gla_fwd/chunk_gla_fwd.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/chunk_gla_fwd/chunk_gla_fwd.py) |
| `bench/tritonbench_g/chunk_gla_simple/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/chunk_gla_simple/Kernels.lean) |
| `bench/tritonbench_g/chunk_gla_simple/Proofs/Support/SourceTypes.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/chunk_gla_simple/Proofs/Support/SourceTypes.lean) |
| `bench/tritonbench_g/chunk_gla_simple/chunk_gla_simple.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/chunk_gla_simple/chunk_gla_simple.py) |
| `bench/tritonbench_g/chunk_linear_attn/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/chunk_linear_attn/Kernels.lean) |
| `bench/tritonbench_g/chunk_linear_attn/chunk_linear_attn.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/chunk_linear_attn/chunk_linear_attn.py) |
| `bench/tritonbench_g/chunk_retention/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/chunk_retention/Kernels.lean) |
| `bench/tritonbench_g/chunk_retention/chunk_retention.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/chunk_retention/chunk_retention.py) |
| `bench/tritonbench_g/chunk_retention_ops/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/chunk_retention_ops/Kernels.lean) |
| `bench/tritonbench_g/chunk_retention_ops/chunk_retention_ops.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/chunk_retention_ops/chunk_retention_ops.py) |
| `bench/tritonbench_g/diag_ssm_triton/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/diag_ssm_triton/Kernels.lean) |
| `bench/tritonbench_g/diag_ssm_triton/diag_ssm_triton.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/diag_ssm_triton/diag_ssm_triton.py) |
| `bench/tritonbench_g/fast_rope_embedding/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/fast_rope_embedding/Kernels.lean) |
| `bench/tritonbench_g/fast_rope_embedding/fast_rope_embedding.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/fast_rope_embedding/fast_rope_embedding.py) |
| `bench/tritonbench_g/fused_recurrent_delta/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/fused_recurrent_delta/Kernels.lean) |
| `bench/tritonbench_g/fused_recurrent_delta/fused_recurrent_delta.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/fused_recurrent_delta/fused_recurrent_delta.py) |
| `bench/tritonbench_g/fused_recurrent_hgrn/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/fused_recurrent_hgrn/Kernels.lean) |
| `bench/tritonbench_g/fused_recurrent_hgrn/fused_recurrent_hgrn.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/fused_recurrent_hgrn/fused_recurrent_hgrn.py) |
| `bench/tritonbench_g/fused_recurrent_retention/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/fused_recurrent_retention/Kernels.lean) |
| `bench/tritonbench_g/fused_recurrent_retention/Proofs/Support/SourceTypes.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/fused_recurrent_retention/Proofs/Support/SourceTypes.lean) |
| `bench/tritonbench_g/fused_recurrent_retention/fused_recurrent_retention.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/fused_recurrent_retention/fused_recurrent_retention.py) |
| `bench/tritonbench_g/fused_rotary_embedding/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/fused_rotary_embedding/Kernels.lean) |
| `bench/tritonbench_g/fused_rotary_embedding/fused_rotary_embedding.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/fused_rotary_embedding/fused_rotary_embedding.py) |
| `bench/tritonbench_g/fused_rwkv6_kernel/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/fused_rwkv6_kernel/Kernels.lean) |
| `bench/tritonbench_g/fused_rwkv6_kernel/Proofs/Sources/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/fused_rwkv6_kernel/Proofs/Sources/Kernels.lean) |
| `bench/tritonbench_g/fused_rwkv6_kernel/fused_rwkv6_kernel.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/fused_rwkv6_kernel/fused_rwkv6_kernel.py) |
| `bench/tritonbench_g/rbe_triton_transform/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/rbe_triton_transform/Kernels.lean) |
| `bench/tritonbench_g/rbe_triton_transform/Proofs/Sources/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/rbe_triton_transform/Proofs/Sources/Kernels.lean) |
| `bench/tritonbench_g/rbe_triton_transform/rbe_triton_transform.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/rbe_triton_transform/rbe_triton_transform.py) |
| `bench/tritonbench_g/rms_rbe_matmul/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/rms_rbe_matmul/Kernels.lean) |
| `bench/tritonbench_g/rms_rbe_matmul/rms_rbe_matmul.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/rms_rbe_matmul/rms_rbe_matmul.py) |
| `bench/tritonbench_g/rope_backward_transform/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/rope_backward_transform/Kernels.lean) |
| `bench/tritonbench_g/rope_backward_transform/rope_backward_transform.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/rope_backward_transform/rope_backward_transform.py) |
| `bench/tritonbench_g/rope_embedding/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/rope_embedding/Kernels.lean) |
| `bench/tritonbench_g/rope_embedding/rope_embedding.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/rope_embedding/rope_embedding.py) |
| `bench/tritonbench_g/rope_transform/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/rope_transform/Kernels.lean) |
| `bench/tritonbench_g/rope_transform/rope_transform.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/rope_transform/rope_transform.py) |
| `bench/tritonbench_g/rotary_emb/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/rotary_emb/Kernels.lean) |
| `bench/tritonbench_g/rotary_emb/rotary_emb.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/rotary_emb/rotary_emb.py) |
| `bench/tritonbench_g/rotary_emb_nopad/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/rotary_emb_nopad/Kernels.lean) |
| `bench/tritonbench_g/rotary_emb_nopad/rotary_emb_nopad.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/rotary_emb_nopad/rotary_emb_nopad.py) |
| `bench/tritonbench_g/rotary_transform/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/rotary_transform/Kernels.lean) |
| `bench/tritonbench_g/rotary_transform/rotary_transform.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/rotary_transform/rotary_transform.py) |
| `bench/tritonbench_g/rotary_transform_ops/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/rotary_transform_ops/Kernels.lean) |
| `bench/tritonbench_g/rotary_transform_ops/Proofs/Support/Model.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/rotary_transform_ops/Proofs/Support/Model.lean) |
| `bench/tritonbench_g/rotary_transform_ops/rotary_transform_ops.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/rotary_transform_ops/rotary_transform_ops.py) |
| `bench/tritonbench_g/spinning_lock_reduction/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/spinning_lock_reduction/Kernels.lean) |
| `bench/tritonbench_g/spinning_lock_reduction/Proofs/Sources/Mathematical_HostSource.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/spinning_lock_reduction/Proofs/Sources/Mathematical_HostSource.lean) |
| `bench/tritonbench_g/spinning_lock_reduction/Proofs/Sources/Mathematical_Source.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/spinning_lock_reduction/Proofs/Sources/Mathematical_Source.lean) |
| `bench/tritonbench_g/spinning_lock_reduction/Proofs/Support/Controller.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/spinning_lock_reduction/Proofs/Support/Controller.lean) |
| `bench/tritonbench_g/spinning_lock_reduction/Proofs/Support/SourceAdapter.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/spinning_lock_reduction/Proofs/Support/SourceAdapter.lean) |
| `bench/tritonbench_g/spinning_lock_reduction/Proofs/Support/SourceReader.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/spinning_lock_reduction/Proofs/Support/SourceReader.lean) |
| `bench/tritonbench_g/spinning_lock_reduction/spinning_lock_reduction.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/spinning_lock_reduction/spinning_lock_reduction.py) |
| `bench/tritonbench_g/streamk_matmul/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/streamk_matmul/Kernels.lean) |
| `bench/tritonbench_g/streamk_matmul/Proofs/Sources/Foundation.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/streamk_matmul/Proofs/Sources/Foundation.lean) |
| `bench/tritonbench_g/streamk_matmul/Proofs/Sources/Mathematical_HostDefinitions.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/streamk_matmul/Proofs/Sources/Mathematical_HostDefinitions.lean) |
| `bench/tritonbench_g/streamk_matmul/Proofs/Sources/SourceDefinitions.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/streamk_matmul/Proofs/Sources/SourceDefinitions.lean) |
| `bench/tritonbench_g/streamk_matmul/Proofs/Support/SourceAdapter.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/streamk_matmul/Proofs/Support/SourceAdapter.lean) |
| `bench/tritonbench_g/streamk_matmul/Proofs/Support/SourceReader.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/streamk_matmul/Proofs/Support/SourceReader.lean) |
| `bench/tritonbench_g/streamk_matmul/streamk_matmul.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/streamk_matmul/streamk_matmul.py) |
| `bench/tritonbench_g/flash_decode2_llama/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/flash_decode2_llama/Kernels.lean) |
| `bench/tritonbench_g/flash_decode2_llama/flash_decode2_llama.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/flash_decode2_llama/flash_decode2_llama.py) |
| `bench/tritonbench_g/flash_decode2_phi/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/flash_decode2_phi/Kernels.lean) |
| `bench/tritonbench_g/flash_decode2_phi/flash_decode2_phi.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/flash_decode2_phi/flash_decode2_phi.py) |
| `bench/tritonbench_g/token_attn_llama2/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/token_attn_llama2/Kernels.lean) |
| `bench/tritonbench_g/token_attn_llama2/token_attn_llama2.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/token_attn_llama2/token_attn_llama2.py) |
| `bench/tritonbench_g/token_attn_llama2/Proofs/Sources/Parameters.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/token_attn_llama2/Proofs/Sources/Parameters.lean) |
| `bench/tritonbench_g/token_attn_mistral/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/token_attn_mistral/Kernels.lean) |
| `bench/tritonbench_g/token_attn_mistral/token_attn_mistral.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/token_attn_mistral/token_attn_mistral.py) |
| `bench/tritonbench_g/token_attn_mistral/Proofs/Sources/Parameters.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/token_attn_mistral/Proofs/Sources/Parameters.lean) |
| `bench/tritonbench_g/token_attn_reduceV/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/token_attn_reduceV/Kernels.lean) |
| `bench/tritonbench_g/token_attn_reduceV/token_attn_reduceV.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/token_attn_reduceV/token_attn_reduceV.py) |
| `bench/tritonbench_g/token_attn_reduceV/Proofs/Sources/Parameters.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/token_attn_reduceV/Proofs/Sources/Parameters.lean) |
| `bench/tritonbench_g/softmax_reducev/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/softmax_reducev/Kernels.lean) |
| `bench/tritonbench_g/softmax_reducev/softmax_reducev.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/softmax_reducev/softmax_reducev.py) |
| `bench/tritonbench_g/softmax_reducev/Proofs/Sources/Parameters.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/softmax_reducev/Proofs/Sources/Parameters.lean) |
| `bench/tritonbench_g/context_attn_nopad/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/context_attn_nopad/Kernels.lean) |
| `bench/tritonbench_g/context_attn_nopad/context_attn_nopad.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/context_attn_nopad/context_attn_nopad.py) |
| `bench/tritonbench_g/context_attn_nopad/Proofs/Sources/DTypes.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/context_attn_nopad/Proofs/Sources/DTypes.lean) |
| `bench/tritonbench_g/context_attn_bloom/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/context_attn_bloom/Kernels.lean) |
| `bench/tritonbench_g/context_attn_bloom/context_attn_bloom.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/context_attn_bloom/context_attn_bloom.py) |
| `bench/tritonbench_g/context_attn_bloom/Proofs/Sources/DTypes.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/context_attn_bloom/Proofs/Sources/DTypes.lean) |
| `bench/tritonbench_g/context_attn_fwd/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/context_attn_fwd/Kernels.lean) |
| `bench/tritonbench_g/context_attn_fwd/context_attn_fwd.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/context_attn_fwd/context_attn_fwd.py) |
| `bench/tritonbench_g/context_attn_fwd/Proofs/Sources/DTypes.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/context_attn_fwd/Proofs/Sources/DTypes.lean) |
| `bench/tritonbench_g/context_attn_llama/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/context_attn_llama/Kernels.lean) |
| `bench/tritonbench_g/context_attn_llama/context_attn_llama.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/context_attn_llama/context_attn_llama.py) |
| `bench/tritonbench_g/context_attn_llama/Proofs/Sources/DTypes.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/context_attn_llama/Proofs/Sources/DTypes.lean) |
| `bench/tritonbench_g/context_attn_mistral/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/context_attn_mistral/Kernels.lean) |
| `bench/tritonbench_g/context_attn_mistral/context_attn_mistral.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/context_attn_mistral/context_attn_mistral.py) |
| `bench/tritonbench_g/context_attn_mistral/Proofs/Sources/DTypes.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/context_attn_mistral/Proofs/Sources/DTypes.lean) |
| `bench/tritonbench_g/attention_fwd_triton1/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/attention_fwd_triton1/Kernels.lean) |
| `bench/tritonbench_g/attention_fwd_triton1/attention_fwd_triton1.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/attention_fwd_triton1/attention_fwd_triton1.py) |
| `bench/tritonbench_g/attention_score/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/attention_score/Kernels.lean) |
| `bench/tritonbench_g/attention_score/attention_score.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/attention_score/attention_score.py) |
| `bench/tritonbench_g/flash_attn/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/flash_attn/Kernels.lean) |
| `bench/tritonbench_g/flash_attn/flash_attn.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/flash_attn/flash_attn.py) |
| `bench/tritonbench_g/triton_attention/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/triton_attention/Kernels.lean) |
| `bench/tritonbench_g/triton_attention/triton_attention.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/triton_attention/triton_attention.py) |
| `bench/tritonbench_g/attention_fwd_triton3/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/attention_fwd_triton3/Kernels.lean) |
| `bench/tritonbench_g/attention_fwd_triton3/attention_fwd_triton3.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/attention_fwd_triton3/attention_fwd_triton3.py) |
| `bench/tritonbench_g/block_sparse_attn/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/block_sparse_attn/Kernels.lean) |
| `bench/tritonbench_g/block_sparse_attn/block_sparse_attn.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/block_sparse_attn/block_sparse_attn.py) |
| `bench/tritonbench_g/lightning_attention/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/lightning_attention/Kernels.lean) |
| `bench/tritonbench_g/lightning_attention/lightning_attention.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/lightning_attention/lightning_attention.py) |
| `bench/tritonbench_g/lightning_attention/Proofs/Sources/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/lightning_attention/Proofs/Sources/Kernels.lean) |
| `bench/tritonbench_g/parallel_attention/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/parallel_attention/Kernels.lean) |
| `bench/tritonbench_g/parallel_attention/parallel_attention.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/parallel_attention/parallel_attention.py) |
| `bench/tritonbench_g/parallel_retention_attention/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/parallel_retention_attention/Kernels.lean) |
| `bench/tritonbench_g/parallel_retention_attention/parallel_retention_attention.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/parallel_retention_attention/parallel_retention_attention.py) |
| `bench/tritonbench_g/attention_fwd_triton2/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/attention_fwd_triton2/Kernels.lean) |
| `bench/tritonbench_g/attention_fwd_triton2/attention_fwd_triton2.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/attention_fwd_triton2/attention_fwd_triton2.py) |
| `bench/tritonbench_g/attn_fwd_triton/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/attn_fwd_triton/Kernels.lean) |
| `bench/tritonbench_g/attn_fwd_triton/attn_fwd_triton.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/attn_fwd_triton/attn_fwd_triton.py) |
| `bench/tritonbench_g/mixed_sparse_attention/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/mixed_sparse_attention/Kernels.lean) |
| `bench/tritonbench_g/mixed_sparse_attention/mixed_sparse_attention.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/mixed_sparse_attention/mixed_sparse_attention.py) |
| `bench/tritonbench_g/attention_forward_triton/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/attention_forward_triton/Kernels.lean) |
| `bench/tritonbench_g/attention_forward_triton/attention_forward_triton.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/attention_forward_triton/attention_forward_triton.py) |
| `bench/tritonbench_g/attention_kernel/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/attention_kernel/Kernels.lean) |
| `bench/tritonbench_g/attention_kernel/Proofs/Support/SourceTypes.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/attention_kernel/Proofs/Support/SourceTypes.lean) |
| `bench/tritonbench_g/attention_kernel/attention_kernel.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/attention_kernel/attention_kernel.py) |
| `bench/tritonbench_g/attention_kernel_aligned/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/attention_kernel_aligned/Kernels.lean) |
| `bench/tritonbench_g/attention_kernel_aligned/Proofs/Support/SourceTypes.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/attention_kernel_aligned/Proofs/Support/SourceTypes.lean) |
| `bench/tritonbench_g/attention_kernel_aligned/attention_kernel_aligned.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/attention_kernel_aligned/attention_kernel_aligned.py) |
| `bench/tritonbench_g/attention_llama/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/attention_llama/Kernels.lean) |
| `bench/tritonbench_g/attention_llama/attention_llama.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/attention_llama/attention_llama.py) |
| `bench/tritonbench_g/attn_fwd_causal/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/attn_fwd_causal/Kernels.lean) |
| `bench/tritonbench_g/attn_fwd_causal/attn_fwd_causal.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/attn_fwd_causal/attn_fwd_causal.py) |
| `bench/tritonbench_g/matmul_dequantize_int4/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/matmul_dequantize_int4/Kernels.lean) |
| `bench/tritonbench_g/matmul_dequantize_int4/matmul_dequantize_int4.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/matmul_dequantize_int4/matmul_dequantize_int4.py) |
| `bench/tritonbench_g/matmul_leakyrelu/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/matmul_leakyrelu/Kernels.lean) |
| `bench/tritonbench_g/matmul_leakyrelu/matmul_leakyrelu.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/matmul_leakyrelu/matmul_leakyrelu.py) |
| `bench/tritonbench_g/matmul_leakyrelu_fp8/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/matmul_leakyrelu_fp8/Kernels.lean) |
| `bench/tritonbench_g/matmul_leakyrelu_fp8/matmul_leakyrelu_fp8.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/matmul_leakyrelu_fp8/matmul_leakyrelu_fp8.py) |
| `bench/tritonbench_g/matmul_persistent_triton/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/matmul_persistent_triton/Kernels.lean) |
| `bench/tritonbench_g/matmul_persistent_triton/Proofs/Sources/Mathematical_Source.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/matmul_persistent_triton/Proofs/Sources/Mathematical_Source.lean) |
| `bench/tritonbench_g/matmul_persistent_triton/matmul_persistent_triton.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/matmul_persistent_triton/matmul_persistent_triton.py) |
| `bench/tritonbench_g/matmul_triton_autotune/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/matmul_triton_autotune/Kernels.lean) |
| `bench/tritonbench_g/matmul_triton_autotune/matmul_triton_autotune.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/matmul_triton_autotune/matmul_triton_autotune.py) |
| `bench/tritonbench_g/triton_matmul/Kernels.lean` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/triton_matmul/Kernels.lean) |
| `bench/tritonbench_g/triton_matmul/triton_matmul.py` | [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/triton_matmul/triton_matmul.py) |

## TileLang task-family specifications (#233)

The offline references retain the [VeriTileBench MIT notice](licenses/MIT-VeriTileBench.txt).
The first row lists the six sources of the restated Lean results. Each
fixture below it has three attribution lines before the byte-identical source.

### Sources under `MIT`

| File identifiers | Pinned source files |
| --- | --- |
| `bench/tilelang/examples/families/Bindings.lean` | [attention_fwd_triton2/RealCorrect.lean](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/attention_fwd_triton2/RealCorrect.lean), [matmul_triton1/RealCorrect.lean](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/matmul_triton1/RealCorrect.lean), [matrix_transpose/RealCorrect.lean](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/matrix_transpose/RealCorrect.lean), [rotary_transform/RealCorrect.lean](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/rotary_transform/RealCorrect.lean), [softmax_triton3/RealCorrect.lean](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/softmax_triton3/RealCorrect.lean), [vector_addition/RealCorrect.lean](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/vector_addition/RealCorrect.lean) |
| `bench/tilelang/examples/families/reference/attention_fwd_triton2/IO.lean.in` | [attention_fwd_triton2/IO.lean](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/attention_fwd_triton2/IO.lean) |
| `bench/tilelang/examples/families/reference/attention_fwd_triton2/RealCorrect.lean.in` | [attention_fwd_triton2/RealCorrect.lean](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/attention_fwd_triton2/RealCorrect.lean) |
| `bench/tilelang/examples/families/reference/matmul_triton1/IO.lean.in` | [matmul_triton1/IO.lean](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/matmul_triton1/IO.lean) |
| `bench/tilelang/examples/families/reference/matmul_triton1/RealCorrect.lean.in` | [matmul_triton1/RealCorrect.lean](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/matmul_triton1/RealCorrect.lean) |
| `bench/tilelang/examples/families/reference/matrix_transpose/IO.lean.in` | [matrix_transpose/IO.lean](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/matrix_transpose/IO.lean) |
| `bench/tilelang/examples/families/reference/matrix_transpose/RealCorrect.lean.in` | [matrix_transpose/RealCorrect.lean](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/matrix_transpose/RealCorrect.lean) |
| `bench/tilelang/examples/families/reference/rotary_transform/IO.lean.in` | [rotary_transform/IO.lean](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/rotary_transform/IO.lean) |
| `bench/tilelang/examples/families/reference/rotary_transform/RealCorrect.lean.in` | [rotary_transform/RealCorrect.lean](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/rotary_transform/RealCorrect.lean) |
| `bench/tilelang/examples/families/reference/softmax_triton3/IO.lean.in` | [softmax_triton3/IO.lean](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/softmax_triton3/IO.lean) |
| `bench/tilelang/examples/families/reference/softmax_triton3/RealCorrect.lean.in` | [softmax_triton3/RealCorrect.lean](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/softmax_triton3/RealCorrect.lean) |
| `bench/tilelang/examples/families/reference/vector_addition/IO.lean.in` | [vector_addition/IO.lean](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/vector_addition/IO.lean) |
| `bench/tilelang/examples/families/reference/vector_addition/RealCorrect.lean.in` | [vector_addition/RealCorrect.lean](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/vector_addition/RealCorrect.lean) |
