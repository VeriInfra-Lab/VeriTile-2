import bench.tilelang.moe.moe_reduce_rs.References.D4Gather
import bench.tilelang.moe.moe_reduce_rs.References.D4Reduce

/-! #2582. Source references only. No execution or equivalence claim.
The outer annotations and JIT settings are host metadata. As in GEMM reduce-scatter,
atom_add stands for T.atom_add. The AST check retains each scope and memory order.
-/
