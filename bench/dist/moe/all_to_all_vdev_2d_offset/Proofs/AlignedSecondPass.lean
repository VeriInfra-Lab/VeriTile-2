import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedSecondLoad

/-! D2 (#1530). The second CTA wait reuses the phase-zero counter at
threshold 2048. Passing this wait preserves the shuffle cursor selected
by the lane's path through the second scan. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
open VeriTile VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Triton hiding cdiv
open AlignedLaunch (cta lane)
open AlignedEntry (args)

set_option maxRecDepth 16000

/-- Warp zero ran the row-total scan. The other warps skipped it. -/
def barrier2 (A : Nat) (t : Nat) : Cursor :=
  { secondBarrier A with warpStep := if t < 32 then 43 else 6 }

/-- Only the pending wait is removed before phase three. -/
def released2 (A : Nat) (t : Nat) : Cursor :=
  { barrier2 A t with work := (barrier2 A t).work.tail }

/-- No choice of returned value, memory or pending list lets this wait
fire before the CTA counter reaches its threshold. -/
theorem early_wait2 {l : Launch Cursor} {s : Config Cursor} {j t : Nat}
    {m : DistState} {pend : List Outstanding} {v : Option MemCell}
    (clean : AlignedFire.Clean l s j) (lt : j < 2048) :
    ¬ Fire l s.toMachine (secondPending.head.emission (lane t)) m pend v := by
  intro fire
  cases fire with
  | wait _ _ _ _ _ old read enabled =>
    have eq : old = j := (Option.some.inj read).symm.trans clean.2.2
    change 2048 ≤ old at enabled
    omega

set_option maxHeartbeats 1400000 in
/-- At the threshold, issue and fire the actual acquire for this lane.
The counter and data stay unchanged. Other lanes retain their cursors. -/
theorem pass2 {A : Nat} {x : Input}
    [reading : AlignedOracle.Reading Bool.false A x] {cells : CellWrites} {s : Config Cursor} {t : Nat}
    (ht : t < 1024) (pc : s.pc (lane t) = some (.ready (barrier2 A t)))
    (clean : AlignedFire.Clean (kernel A x cells) s 2048) :
    ∃ f rs ws, Run (kernel A x cells) s [.agent (lane t), .agent (lane t)] f ∧
      f.history = s.history ++ [.segment (lane t) rs ws,
        .issued (lane t) (secondPending.head.emission (lane t))] ∧
      AlignedFire.Clean (kernel A x cells) f 2048 ∧ f.mem.cell = s.mem.cell ∧
      (f.mem.view (lane t)).regs = (s.mem.view (lane t)).regs ∧
      Others t s f ∧ f.pc (lane t) = some (.ready (released2 A t)) := by
  let l := kernel A x cells
  let o := reading.values
  let e := secondPending.head.emission (lane t)
  have prog : l.program (lane t) = agentProgramLocal (args cta 2 o t) := rfl
  have cut : (barrier2 A t).prepare (args cta 2 o t) (s.mem.view (lane t)) =
      some ⟨⟨s.mem.view (lane t), []⟩, some (secondPending, released2 A t)⟩ := by
    simp [Cursor.prepare, args, Agent.cta?, Agent.rankOf, cta, ht]
    rfl
  obtain ⟨mid, rs, ws, first, h1, pend, waiting, mem, view, others⟩ :=
    AlignedSegment.issue prog (fun _ => rfl) pc clean.2.1 (.inl rfl) rfl cut rfl
  have tr : mid.trace = s.trace := by simp [Machine.trace, h1, Occurrence.event?]
  have fire : Fire l mid.toMachine e mid.mem mid.pending none := by
    have read : mid.count? l.initialCount (.phase cta 0) = some 2048 := by
      change some (Counter.value l.initialCount mid.trace (.phase cta 0)) = _
      rw [tr, clean.2.2]
    exact .wait (lane t) (.phase cta 0) .ge 2048 (.atomic .cta .acquire) 2048 read le_rfl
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


#axiomsClean early_wait2
/--
info: Trust assumptions used by early_wait2:
  none
-/
#guard_msgs in
#print_trust_assumptions early_wait2

#axiomsClean pass2
/--
info: Trust assumptions used by pass2:
  none
-/
#guard_msgs in
#print_trust_assumptions pass2

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
