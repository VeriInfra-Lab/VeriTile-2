import bench.dist.tutorials.T02.OriginalRace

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

/-! #1735. Exercise both bounds through the quoted dispatch. -/

/-- At the pinned host dimensions each rank owns ⌊8192/n⌋ rows of 12288
elements. Nonempty local data is essential to the race on payload cell zero. -/
theorem host_bounds {n : Nat} (hn : 2 ≤ n) (live : n ≤ 8192) (w : CellWrites) (s : DistState) :
    let width := 8192 / n * 12288
    ¬ DRF (Dispatch.launch n width n w) s ∧
      DRF (Dispatch.launch n width (n-1) w) s ∧
      CanCompleteFromEveryPrefix (Dispatch.launch n width (n-1) w) s := by
  have hw : 0 < 8192 / n * 12288 :=
    Nat.mul_pos (Nat.div_pos live (by omega)) (by decide)
  exact ⟨Dispatch.original_not_drf_of_two_le w s hn hw, Dispatch.repaired_drf w s n _,
    Dispatch.repaired_canCompleteFromEveryPrefix w s n _⟩

/-- Start from a real incomplete prefix with a stale remote cell, then extend
that very prefix to completion. The device issues a put and has no wait. -/
theorem finish_in_flight :
    let l := sourceLaunch 2 2 Example.writer
    ∃ cs mid rest final, Run l (l.initial Example.initial) cs mid ∧ ¬ Complete mid ∧
      mid.mem.cell (payload 1 0) ≠ .of .fp16 (Example.values 0 (0,())) ∧
      Run l mid rest final ∧ Complete final := by
  obtain ⟨cs, mid, run, incomplete, stale, _⟩ := Example.missingWait
  have progress : CanCompleteFromEveryPrefix (sourceLaunch 2 2 Example.writer) Example.initial := by
    rw [sourceLaunch_eq]
    exact launch_canCompleteFromEveryPrefix _ _ _ _
  obtain ⟨rest, final, suffix, done⟩ := progress cs mid run
  exact ⟨cs, mid, rest, final, run, incomplete, stale, suffix, done⟩

#axiomsClean host_bounds
#print_trust_assumptions host_bounds
#axiomsClean finish_in_flight
#print_trust_assumptions finish_in_flight

end VeriTile.Tests.Tutorial02SourceBridge
