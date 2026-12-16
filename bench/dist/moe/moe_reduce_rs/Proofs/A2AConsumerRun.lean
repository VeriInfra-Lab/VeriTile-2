-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/moe_reduce_rs.py:573-619
-- Licence: MIT
-- Changes: run the compiled a2a consumer's thread lanes through the K11 barrier at pin 619
import bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumer
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Second part of the source-level D4 consumer obligations (#187): the
thread lanes of the compiled complete consumer (`A2AConsumer.consumer`), run
through the region handoff and the K11 barrier
`barrier_all_intra_node_atomic_cas_block` (pin 619).

- `k11_lane_trace`: on the 2-rank launch with one CTA of two threads per rank,
  every lane `t` of rank `r` emits exactly six groups and then finishes: the
  handoff entry; the CAS that waits for `0` and sets `1` with system release on
  peer `t`'s `symm_barrier[r]`; the CAS that waits for `1` with system acquire
  and resets its own `symm_barrier[t]` to `0`; the `__syncthreads` arrival and
  wait for both threads; and the handoff exit.

Scope: the lanes are projected one at a time from the compiled body; this is
not a launch run. The CTA side after the chunk-ready wait (top-k sum and peer
stores, pin 595-614, and the grid barrier, pin 617) is not executed here: its
masked pointer store and its `range(1, TOPK)` loop leave the frontend's
reducible statement fast path, so the cursor does not reduce by `rfl'`. -/

namespace VeriTile.Bench.MoeReduceRS.A2AConsumerRun
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.RegionHandoff
open VeriTile.Bench.MoeReduceRS.A2AConsumer
noncomputable section
set_option maxRecDepth 30000

/-- The consumer launch of `A2AConsumer.consumerArgs` with the region handoff
words and two threads per CTA, as the K11 SIMT region needs. -/
def runArgs (r : Nat) : LaunchArgs :=
  { consumerArgs r with handoffWords := some ⟨perCta, perCta_separated⟩, threadCount := 2 }

/-- Thread `t` of rank `r`'s consumer CTA. -/
def laneArgs (r t : Nat) : LaunchArgs :=
  { runArgs r with agent := .thread ⟨r, [0]⟩ 0 t, wholeCta := Bool.false }

/-- Every group a cursor emits until it finishes, resuming each without a read
result. `none` when the fuel runs out or a preparation fails. -/
def traceAll (args : LaunchArgs) (pc : Cursor) (s : BlockState) : Nat → Option (List SiteGroup)
  | 0 => none
  | fuel+1 => do
    let cut ← pc.prepare args s
    let some (g, k) := cut.next | return []
    return g :: (← traceAll args (k.resume g [none]) cut.evaluated.state fuel)

/-- The events of each group a lane emits. -/
def laneTrace (r t : Nat) : Option (List (Event × List Event)) :=
  (traceAll (laneArgs r t) consumer.start (consumerRegs r) 8).map
    (·.map fun g => (g.head.event, g.tail.map (·.event)))

def symmBarrier (q i : Nat) : Addr := ⟨.global q, "symm_barrier", i⟩

def sysMode (o : MemOrder) : Mode := .atomic .sys o

/-- The six groups of lane `t` on rank `r`. -/
def k11Groups (r t : Nat) : List (Event × List Event) :=
  let c : Cta := ⟨r, [0]⟩
  [(threadEntry perCta c 1, []),
   (.wait (.word (symmBarrier t r)) .eq 0 (sysMode .relaxed),
     [.bump ⟨.word (symmBarrier t r), .set, 1, sysMode .release⟩]),
   (.wait (.word (symmBarrier r t)) .eq 1 (sysMode .acquire),
     [.bump ⟨.word (symmBarrier r t), .set, 0, sysMode .relaxed⟩]),
   (.bump ⟨.phase c 0, .add, 1, .atomic .cta .release⟩, []),
   (.wait (.phase c 0) .ge 2 (.atomic .cta .acquire), []),
   (threadExit perCta c, [])]

theorem k11_lane_trace (r t : Fin 2) : laneTrace r t = some (k11Groups r t) := by
  fin_cases r <;> fin_cases t <;> rfl'

/-- Non-vacuous instance: lane 1 of rank 0 signals rank 1's word `0` and then
waits on its own word `1`. -/
example : (laneTrace 0 1).map (·.length) = some 6 := by rfl'

#axiomsClean k11_lane_trace
#print_trust_assumptions k11_lane_trace

end
end VeriTile.Bench.MoeReduceRS.A2AConsumerRun
