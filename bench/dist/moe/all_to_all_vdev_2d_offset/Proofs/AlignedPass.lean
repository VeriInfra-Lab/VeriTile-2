import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedBatch
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedSegment
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedFire

/-! D2 (#1530). A lane parked at the first barrier can pass its pending
acquire after all 1024 arrivals. The wait cannot fire below the threshold.
The proof stops at the cursor preceding the phase-two code. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
open VeriTile VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Triton hiding cdiv
open AlignedLaunch (cta lane)
open AlignedEntry (args)
open AlignedArrival (pending)

set_option maxRecDepth 16000

/-- Remove exactly the wait emission at the head of the work stack. -/
def released (A : Nat) : Cursor := { barrier A with work := (barrier A).work.tail }

/-- No choice of returned value, memory or pending list lets this wait
fire before the CTA counter reaches its threshold. -/
theorem early_wait {l : Launch Cursor} {s : Config Cursor} {j t : Nat}
    {m : DistState} {pend : List Outstanding} {v : Option MemCell}
    (clean : AlignedFire.Clean l s j) (lt : j < 1024) :
    ¬ Fire l s.toMachine ((pending cta).head.emission (lane t)) m pend v := by
  intro fire
  cases fire with
  | wait _ _ _ _ _ old read enabled =>
    have eq : old = j := (Option.some.inj read).symm.trans clean.2.2
    change 1024 ≤ old at enabled
    omega

set_option maxHeartbeats 1400000 in
/-- At the threshold, issue and fire the actual acquire for this lane.
The counter and data stay unchanged. Other lanes retain their cursors. -/
theorem pass {A : Nat} {x : Input}
    [reading : AlignedOracle.Reading Bool.false A x] {cells : CellWrites} {s : Config Cursor} {t : Nat}
    (ht : t < 1024) (pc : s.pc (lane t) = some (.ready (barrier A)))
    (clean : AlignedFire.Clean (kernel A x cells) s 1024) :
    ∃ f rs ws, Run (kernel A x cells) s [.agent (lane t), .agent (lane t)] f ∧
      f.history = s.history ++ [.segment (lane t) rs ws,
        .issued (lane t) ((pending cta).head.emission (lane t))] ∧
      AlignedFire.Clean (kernel A x cells) f 1024 ∧ f.mem.cell = s.mem.cell ∧
      (f.mem.view (lane t)).regs = (s.mem.view (lane t)).regs ∧
      Others t s f ∧ f.pc (lane t) = some (.ready (released A)) := by
  let l := kernel A x cells
  let o := reading.values
  let e := (pending cta).head.emission (lane t)
  have prog : l.program (lane t) = agentProgramLocal (args cta 2 o t) := rfl
  have cut : (barrier A).prepare (args cta 2 o t) (s.mem.view (lane t)) =
      some ⟨⟨s.mem.view (lane t), []⟩, some (pending cta, released A)⟩ := by
    simp [Cursor.prepare, args, Agent.cta?, Agent.rankOf, cta, ht]
    rfl
  obtain ⟨mid, rs, ws, first, h1, pend, waiting, mem, view, others⟩ :=
    AlignedSegment.issue prog (fun _ => rfl) pc clean.2.1 (.inl rfl) rfl cut rfl
  have tr : mid.trace = s.trace := by simp [Machine.trace, h1, Occurrence.event?]
  have fire : Fire l mid.toMachine e mid.mem mid.pending none := by
    have read : mid.count? l.initialCount (.phase cta 0) = some 1024 := by
      change some (Counter.value l.initialCount mid.trace (.phase cta 0)) = _
      rw [tr, clean.2.2]
    exact .wait (lane t) (.phase cta 0) .ge 1024 (.atomic .cta .acquire) 1024 read le_rfl
  have access : e.event.AccessibleBy l.symm e.actor := by
    intro _ _ _ hit
    contradiction
  obtain ⟨f, second, h2, empty, next, same, other⟩ :=
    AlignedFire.one waiting rfl (pend.trans clean.1) (by rw [tr]; exact clean.2.1) access fire
  have hist : f.history = s.history ++ [.segment (lane t) rs ws, .issued (lane t) e] := by
    rw [h2, h1, List.append_assoc]
    rfl
  refine ⟨f, rs, ws, .cons first (.cons second (.nil _)), hist,
    AlignedFire.advance clean hist empty .wait, ?_, ?_, ?_, next⟩
  · rw [same, mem]
  · rw [same, view]
  · intro i ne
    refine ⟨(other i ne).trans (others i ne).1, ?_⟩
    rw [same, (others i ne).2]

#axiomsClean early_wait
/--
info: Trust assumptions used by early_wait:
  none
-/
#guard_msgs in
#print_trust_assumptions early_wait

#axiomsClean pass
/--
info: Trust assumptions used by pass:
  none
-/
#guard_msgs in
#print_trust_assumptions pass

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
