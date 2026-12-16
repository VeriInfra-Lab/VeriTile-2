import bench.dist.tutorials.T05.Proofs.K10Progress
import bench.dist.tutorials.T05.Proofs.K11Progress
import tests.lean.dist.Tutorial05

/-! #1786. Two-rank clients of the K10 source launch and K11 quoted barrier.
The witness for each is a completed run in which rank zero's lane one
actually fires the acquire wait on the flag sent by rank one. -/

namespace VeriTile.Tests.FiniteT05
open VeriTile.Bench.T05 VeriTile.Dist VeriTile.Tests.T05Pilot.Whole
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open VeriTile.Tests.E2ReadsFromDetermined VeriTile.Tests.T05Pilot
open private finished_log seen_iff seen from bench.dist.tutorials.T05.Proofs.K10Progress
open private k11BarrierInv_run lane_complete_issued
  from bench.dist.tutorials.T05.Proofs.BarrierSpec

private noncomputable def src := SourceSegment.sourceLaunch 2 128 1 1 putCellWrites
private noncomputable def barrier := BarrierSpec.k11BarrierLaunch 2 putCellWrites

/-- K10 runs both ranks with 128 lanes and one tile each. The physical
history retains the peer wait witnessed in the pilot projection. -/
theorem k10_peer_wait :
    CanCompleteFromEveryPrefix src TwoRank128.initial ∧
    (∀ cs f, Run src (src.initial TwoRank128.initial) cs f →
      cs.length ≤ 2332 ∧ ((∀ c g, ¬ step src f c g) → Complete f)) ∧
    ∃ cs f, Run src (src.initial TwoRank128.initial) cs f ∧ Complete f ∧
      cs.length ≤ 2332 ∧ Occurrence.issued (Stream.lane 0 1) (w1 0 1) ∈ f.history := by
  have p : CanCompleteFromEveryPrefix src TwoRank128.initial :=
    K10.source_can_complete_from_every_prefix TwoRank128.initial_data (by decide : 2 ≤ 128)
  have short {cs f} (run : Run src (src.initial TwoRank128.initial) cs f) : cs.length ≤ 2332 :=
    K10.source_steps (by decide : 2 ≤ 128) (n := 2) (rows := 1) (cols := 1)
      (w := putCellWrites) (init := TwoRank128.initial) run
  obtain ⟨cs, f, r, done⟩ := p _ _ (.nil _)
  refine ⟨p, fun _ _ run => ⟨short run, p.complete_of_no_step run⟩,
    cs, f, r, done, short r, ?_⟩
  unfold src at r
  rw [SourceSegment.sourceLaunch_eq] at r
  obtain ⟨g, pr, h⟩ := Aligned.Physical.run_to_pilot r
  have log := finished_log (reachableShape pr) (.lane 0 1) ((h.complete_iff.mpr done).1 _)
  have issued : Occurrence.issued (Stream.lane 0 1) (w1 0 1) ∈ g.history := by
    apply (seen_iff _ _ _).mpr
    simp only [Role.owner, Fin.val_zero, Fin.val_one] at log
    rw [log]
    simp [fullLog, logUpTo, groupLog, Role.groups]
  have lift {u v : History} (hist : List.Forall₂ (Aligned.Physical.Pair 2 1 1) u v)
      (member : Occurrence.issued (Stream.lane 0 1) (w1 0 1) ∈ u) :
      Occurrence.issued (Stream.lane 0 1) (w1 0 1) ∈ v := by
    induction hist with
    | nil => cases member
    | cons eq _ ih =>
      rcases List.mem_cons.mp member with he | hm
      · cases eq <;> cases he; exact List.mem_cons_self
      · exact List.mem_cons_of_mem _ (ih hm)
  exact lift h.hist issued

/-- K11 uses the same two-rank initialization. The witness
locates the peer acquire in the quoted barrier launch's own history. -/
theorem k11_peer_wait :
    CanCompleteFromEveryPrefix barrier TwoRank128.initial ∧
    (∀ cs f, Run barrier (barrier.initial TwoRank128.initial) cs f →
      cs.length ≤ 4386 ∧ ((∀ c g, ¬ step barrier f c g) → Complete f)) ∧
    ∃ cs f, Run barrier (barrier.initial TwoRank128.initial) cs f ∧ Complete f ∧
      cs.length ≤ 4386 ∧ Occurrence.issued (Stream.lane 0 1) (w1 0 1) ∈ f.history := by
  have init : BarrierSpec.K11Initial 2 TwoRank128.initial :=
    ⟨TwoRank128.initial_data.flags, TwoRank128.initial_data.milestones⟩
  have p : CanCompleteFromEveryPrefix barrier TwoRank128.initial :=
    BarrierSpec.k11BarrierLaunch_progress 2 (by decide) putCellWrites init
  have short {cs f} (run : Run barrier (barrier.initial TwoRank128.initial) cs f) :
      cs.length ≤ 4386 :=
    BarrierSpec.k11BarrierLaunch_step_bound 2 putCellWrites TwoRank128.initial run
  obtain ⟨cs, f, run, done⟩ := p _ _ (.nil _)
  refine ⟨p, fun _ _ r => ⟨short r, p.complete_of_no_step r⟩,
    cs, f, run, done, short run, ?_⟩
  obtain ⟨_, atWait, _⟩ := lane_complete_issued (k11BarrierInv_run run) done
    0 1 (k := 3) (e := w1 0 1) rfl rfl rfl
  exact List.mem_of_getElem? atWait

#axiomsClean k10_peer_wait
#print_trust_assumptions k10_peer_wait
#axiomsClean k11_peer_wait
#print_trust_assumptions k11_peer_wait
end VeriTile.Tests.FiniteT05
