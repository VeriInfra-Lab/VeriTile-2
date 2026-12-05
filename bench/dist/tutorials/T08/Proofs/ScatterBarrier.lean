import VeriTile.Dist.HostBarrier
import VeriTile.Meta.StatementAudit

namespace VeriTile.Bench.T08.MeshScatterBarrier
open VeriTile.Dist VeriTile.Dist.HostBarrier
open VeriTile.Dist.CurrentStreamOrder (Action StreamId)
open VeriTile.Dist.StreamJoinOrder (HostStep)
open VeriTile.Dist.Frontend.TritonDist.Shmem (TeamRound)

/-! First RS:608, on four PEs with two local PEs per node. At RS:569-579 the
RS stream visits two segments. Each device acquire is followed by the CUDA
copy on the same stream. Neither operation issues a device SHMEM put. -/
private def action (r : Nat) (site : String) (n : Nat) : Action :=
  ⟨.cta ⟨r, [0]⟩, site, n⟩

private def call (r : Nat) : Call :=
  let stream : StreamId := ⟨r, 0⟩
  let step_ := fun a : Action => (⟨[(stream, a)], none⟩ : HostStep)
  let history := ([0, 1] : List Nat).flatMap fun i =>
    [step_ (action r "RS:570.acquire" i), step_ (action r "RS:573.cudaMemcpyAsync" i)]
  ⟨r, stream, "RS:608", history ++ [step_ (action r "RS:608.barrier" 0)], 4, .cta ⟨r, [1]⟩⟩

private def team := [call 0, call 1, call 2, call 3]

/-- The first PE0 barrier covers both actual copy submissions. Its device-transfer
counts are zero, and its signed interface emits the four-PE rendezvous alone.
Treating the covered host copies as device puts would change this plan. -/
theorem first_scatter_barrier :
    action 0 "RS:573.cudaMemcpyAsync" 0 ∈ (call 0).covered ∧
    action 0 "RS:573.cudaMemcpyAsync" 1 ∈ (call 0).covered ∧
    (team.flatMap fun c => c.waits (fun _ => [])) = [] ∧
    (call 0).plan team (fun _ => []) ⟨0, 1⟩ =
      [.bump ⟨.rendezvous 1, .add, 1, .shmem .release⟩,
       .wait (.rendezvous 1) .ge 4 (.shmem .acquire)] := by decide

#axiomsClean first_scatter_barrier
end VeriTile.Bench.T08.MeshScatterBarrier
