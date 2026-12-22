import bench.tilelang.overlap.allgather_gemm.References.AGReset
import bench.tilelang.overlap.allgather_gemm.References.AGGemm
import bench.tilelang.overlap.allgather_gemm.References.AGPersistent
import bench.tilelang.overlap.allgather_gemm.References.FixedAGReset
import bench.tilelang.overlap.allgather_gemm.References.FixedAGPull
import bench.tilelang.overlap.allgather_gemm.References.FixedAGGemm
import bench.tilelang.overlap.allgather_gemm.References.FixedAGPersistent

/-! #2582. Source references only. No execution or equivalence claim.
AG and FixedAG separate the original and repaired factories. Each GEMM factory
has two possible returns. Check each prim_func with the same outer bindings.
The pull producer's scalar signal_target is refused by the tensor-only parameter
grammar. Its tensor control is only a parser test. The reset kernel has an unused
index for its single block. get_num_sms stands for driver.get_num_sms.
-/
