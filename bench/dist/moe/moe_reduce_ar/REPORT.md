# D5 MoE reduce and allreduce

Source lines below refer to [moe_reduce_ar.py at 7908e4e](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/moe_reduce_ar.py).
The offline checker compares the vendored Git blob and every computational statement and parameter of the six JIT functions against SourceCases.lean.in. The helper's leading Python docstring is omitted. These full quotations are source fixtures. Their signatures are parameters and whole-body elaboration remains unchecked.

## Publication and consumption

The swizzle helper (47) maps work to M and N tiles. The two plain grouped GEMMs (60, 130) have no publication step. Both gather variants (323, 405) store the GEMM tile, synchronize the CTA and elect thread zero. Its GPU-scope release increment counts tiles. The last tile issues a system-scope release increment to the chunk flag and resets the count. The reducer's GPU-scope acquire wait (591) guards the two token-dependent pointers (593–594). The relation between the counter release sequence and the final publisher needs a proof for both launch variants. See the [primitive registry](../../../../documents/dist/PrimitiveSources.md).

Each reducer CTA sums its assigned top-k tiles in FP32 and stores them into the local symmetric buffer (597–614). CTA zero releases the chunk flag and polls every peer flag with system-scope acquire (616–622). The cooperative grid barrier follows the polling loop (624). Each CTA then loads its tile from every rank in rank order and stores the sum (625–642). The host launches 32 reducer CTAs, resets the flags before joining the compute stream, and joins the reduce stream before returning (671–692).

## Negative example and proof boundary

Consider two ranks A and B with at least two active tile owners on A. Delay A's CTA 1 before its local store. A's CTA 0 finishes its own tile and publishes. After both leaders observe both flags, B can complete its local grid barrier and read CTA 1's tile on A. A's CTA 1 can then store and reach A's grid barrier. The acquire on B observes A's leader, whose release precedes A's grid barrier. A's delayed store has no publication edge through that release. The Nat witness in Kernels.lean illustrates these order constraints. This is a source-level finding pending an execution witness in the distributed semantics. A candidate repair is a cooperative grid barrier on each rank before its leader publishes, retaining the existing barrier after polling.

The mathematical proof depends on the shared reduce segment in [#187](https://github.com/VeriInfra-Lab/VeriTile-2/issues/187). A BF16 exact-sum statement needs explicit representability of every intermediate sum and a witness with two nonzero rank contributions to one element (for example 1 and 1 summing to 2). Neither the synchronization repair nor kernel correctness has been proved here.
