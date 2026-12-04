import bench.dist.tutorials.T02.Dispatch

/-! The T02 signing row is stated on the hand-written `RouteB.launch` (decision
list cb, option B). The step "the pinned source, evaluated by the front end,
gives this launch" stays outside the signature and rests on the two bridge
equations below. This file pins their statements, and the definition chain from
`sourceLaunch` to the front-end evaluation of the quoted kernel, so that
weakening or deleting either bridge, or cutting `sourceLaunch` loose from the
source, breaks the build. -/
namespace VeriTile.Tests.Tutorial02SourceBridge
open VeriTile.Dist VeriTile.Bench.T02 VeriTile.Bench.T02.RouteB VeriTile.Dist.Frontend.TritonDist
open private srcBody actualEvent actualEvent_eq from bench.dist.tutorials.T02.Proofs.SourceTrace

example (n width : Nat) (w : CellWrites) : sourceLaunch n width w = launch n width w :=
  sourceLaunch_eq n width w

example (w : CellWrites) (n width : Nat) (property : (P : Type) → Launch P → Prop)
    (holds : property _ (sourceLaunch n width w)) : property _ (Dispatch.launch n width (n-1) w) :=
  Dispatch.of_repaired_source w n width property holds

/-! Definition chain: each CTA's event is the one the front end produces when it
runs the quoted kernel `nvshmem_device_producer_all_gather_2d_put_block_kernel`. -/

example (n width : Nat) (w : CellWrites) : sourceLaunch n width w =
    { launch n width w with
      program a := ⟨fun _ => idle a, fun pc _ => match pc with
        | none => .finish
        | some j => if j.owner = a then
            .emitGroup ⟨j.owner, jobEvent j width, .noValue⟩ [] (fun _ => none) else .finish⟩ } := rfl

example (n width : Nat) (j : Job n) :
    jobEvent j width = (actualEvent j width).get (by simp [actualEvent_eq]) := rfl

example (n width : Nat) (j : Job n) : actualEvent j width = (do
    let [.mk e none] ← sourceTrace n j.src (ctaFor n j.src j.dst) width (n-1) | none
    return e) := rfl

example (n r p w b : Nat) : sourceTrace n r p w b = (do
    let args := sourceArgs n r p w
    let cut ← (srcBody b).start.prepare args (sourceState n r p w)
    let some (group, pc) := cut.next | return []
    guard (group.tail.isEmpty && group.readLane.isNone)
    let rest ← (pc.resume group [none]).prepare args cut.evaluated.state
    guard rest.next.isNone
    return [group.head]) := rfl

example (b : Nat) : srcBody b = nvshmem_device_producer_all_gather_2d_put_block_kernel "payload" "ready" b :=
  rfl

end VeriTile.Tests.Tutorial02SourceBridge
