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
Under owner list 85 option (b) (`DL-176`), `FixedAGPull.program` lifts the
scalar `signal_target: T.uint32` prim_func parameter to a factory parameter
under a declared host premise (`signal_target = 1`), while keeping the live
parser-refusal regression check for raw `signal_target: T.uint32` against
signed row 85 (`VeriTile.TileLang.Parameter`). The reset kernel has an unused
index for its single block. `get_num_sms` stands for `driver.get_num_sms`.
-/
