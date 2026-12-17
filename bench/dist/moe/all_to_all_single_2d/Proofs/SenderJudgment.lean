import bench.dist.moe.all_to_all_single_2d.Proofs.SenderRoutes
import bench.dist.moe.all_to_all_single_2d.Proofs.GridJudgment
import bench.dist.moe.all_to_all_single_2d.Proofs.Staging

/-! #1472. Single repaired D1 call with a table computed from all
compiled sender routes. The copy agent is still the aggregate segment. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Sender
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open HostBarrier (midCall midTeam midRound trailCall trailTeam trailRound)

theorem compiled_correct (p : Params) (sms : Nat) (pos : 0 < sms)
    (small : p.W ≤ 2^31) (fit : ∀ s, p.totalSend s < 2^31)
    (cap : p.FitsCapacity) (width : 0 < p.H) (w : CellWrites) (init : DistState)
    (fresh : FreshMidMarkers p.W init)
    (order : ∀ r : Fin p.W, Assumption.same_rank_current_stream_order (HostBarrier.midStreamUse r.val)) :
    let l := Sender.launch p sms w (ready_all p sms small fit)
    l.reach = .ownRank ∧ SoundLaunch l ∧ DRF l init ∧
    (∀ sched f, Run l (l.initial init) sched f → ¬ Fault l f) ∧
    (∀ sched f, Run l (l.initial init) sched f → ∀ r : Fin p.W,
      (midCall r 0).RunAdmitted (midTeam p.W 0) (Grid.issued p.W sms) midRound l f.history ∧
      (trailCall r 0).RunAdmitted (trailTeam p.W 0) (Grid.issued p.W sms) trailRound l f.history) ∧
    CanCompleteFromEveryPrefix l init ∧ Completes l init ∧ ImplementsAll l init (Post p init) := by
  rw [launch_all p sms w pos small fit]
  exact Grid.grid_correct p sms pos cap width w init fresh order

/-- Stage the inputs before the launch. This statement does not add
the staging actions to its distributed history. -/
theorem compiled_staged (p : Params) (sms : Nat) (pos : 0 < sms)
    (small : p.W ≤ 2^31) (fit : ∀ s, p.totalSend s < 2^31)
    (cap : p.FitsCapacity) (width : 0 < p.H) (w : CellWrites) (m : DistState)
    (fresh : FreshMidMarkers p.W m)
    (order : ∀ r : Fin p.W, Assumption.same_rank_current_stream_order (HostBarrier.midStreamUse r.val)) :
    let l := Sender.launch p sms w (ready_all p sms small fit)
    CanCompleteFromEveryPrefix l (Staging.ready p m) ∧ Completes l (Staging.ready p m) ∧
    ImplementsAll l (Staging.ready p m) (fun f =>
      AllToAllV p.compactLayout (tensor (H := p.H) m "input_tensor") (tensor f.mem "output") ∧
      AllToAllV p.slottedLayout (tensor (H := p.H) m "input_tensor") (tensor f.mem "recv_buf")) := by
  have hf : FreshMidMarkers p.W (Staging.ready p m) := by
    intro r
    unfold Staging.ready
    rw [Staging.frame]
    · exact fresh r
    · rintro i _ ⟨k, _, he⟩
      have := congrArg Addr.region he
      simp [HostBarrier.midMarker, sendAddr] at this
  obtain ⟨_,_,_,_,_,extend,done,imp⟩ :=
    compiled_correct p sms pos small fit cap width w (Staging.ready p m) hf order
  exact ⟨extend,done,imp.1,fun cs f run complete => Staging.post p m f (imp.2 cs f run complete)⟩

#axiomsClean compiled_correct
/--
info: Trust assumptions used by compiled_correct:
  same_rank_current_stream_order (semantic source)
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions compiled_correct

#axiomsClean compiled_staged
/--
info: Trust assumptions used by compiled_staged:
  same_rank_current_stream_order (semantic source)
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions compiled_staged

end VeriTile.Bench.MoeAllToAllSingle2D.Sender
