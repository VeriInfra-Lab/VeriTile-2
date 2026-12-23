import bench.tilelang.deepep_v1.intranode.References.CachedNotifyCombine
import bench.tilelang.deepep_v1.intranode.References.Combine
import bench.tilelang.deepep_v1.intranode.References.NotifyDispatch
import bench.tilelang.deepep_v1.intranode.References.CachedNotifyDispatch
import bench.tilelang.deepep_v1.intranode.References.Dispatch
import bench.tilelang.deepep_v1.intranode.References.CachedDispatch
import bench.tilelang.deepep_v1.intranode.References.GetDispatchLayout

/-! #2582. Intranode factory projections. The comparison retains each device body
and tensor annotation. Host decorators and outer parameter annotations are outside
the projection. Cached notify dispatch names its unused block index. K23, K25, K26
and K28 check the refusal of scalar rank in the tensor-only parameter grammar.
These are source checks, with no execution or equivalence claim. -/
