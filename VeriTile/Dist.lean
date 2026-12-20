/-
VeriTile.Dist

Root module of the lake target `VeriTileDist`: the location and agent model,
events, schedules and the judgments over every complete schedule for
Triton-distributed and TileScale kernels. Its modules live under
`VeriTile/Dist/` and are imported here.

This target contains no `sorry` and imports nothing from `VeriTile/Staging/`.
-/
import VeriTile.Dist.Space
import VeriTile.Dist.Agent
import VeriTile.Dist.Access
import VeriTile.Dist.SymmHeap
import VeriTile.Dist.Event
import VeriTile.Dist.Event.Access
import VeriTile.Dist.Event.Counter
import VeriTile.Dist.Event.Transfer
import VeriTile.Dist.Spec.AllReduce
import VeriTile.Dist.Spec.AllGather
import VeriTile.Dist.State
import VeriTile.Dist.ThreadGuard
import VeriTile.Dist.Spec.ReduceScatter
import VeriTile.Dist.Spec.AllToAll
import VeriTile.Dist.Spec.MoE
import VeriTile.Dist.Spec.AttentionMerge
import VeriTile.Dist.Segment
import VeriTile.Dist.Footprint.Stmt
import VeriTile.Dist.Exec
import VeriTile.Dist.WaitMonotone
import VeriTile.Dist.HB
import VeriTile.Dist.Judgment
import VeriTile.Dist.Roster
import VeriTile.Dist.Slice
import VeriTile.Dist.SegmentBridge
import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Dist.Assumptions
import VeriTile.Dist.CurrentStreamOrder.Source
import VeriTile.Dist.StreamJoinOrder.Source
import VeriTile.Dist.HostBarrier
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Dist.ScopeCheck
import VeriTile.Dist.MbarrierRing
import VeriTile.Dist.MbarrierRingS2
import VeriTile.Dist.Event.TileLangNamedBarrier
