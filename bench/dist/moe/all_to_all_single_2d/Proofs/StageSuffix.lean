import bench.dist.moe.all_to_all_single_2d.Proofs.StageReflect
import bench.dist.moe.all_to_all_single_2d.Proofs.StageExecution

/-! D1 #1472. Quantification over all suffix schedules at the
constructed staging cut. No serialization of an arbitrary prefix is
assumed or proved. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open Staging (book)

theorem ticket_lower {n j : Nat} {xs : Schedule}
    (hit : Choice.delivery j ∈ xs.map (shiftChoice n)) : n ≤ j := by
  obtain ⟨c,_,eq⟩ := List.mem_map.mp hit
  cases c with
  | agent => contradiction
  | delivery i =>
    have := Choice.delivery.inj eq
    omega

/-- At the post-staging configuration, every finite continuation
extends to completion. Every completed continuation returns both
layouts and witnesses the two delivery waits for every active sender.
This is an existence-of-extension statement, with no fairness premise. -/
theorem all_suffixes (p : Params) (sms : Nat) (w : CellWrites)
    (pos : 0 < sms) (small : p.W ≤ 2^31) (fit : ∀ s, p.totalSend s < 2^31)
    (cap : p.FitsCapacity) (width : 0 < p.H)
    (m : DistState) (fresh : ∀ r : Fin p.W, (m.cell (book r).word).readAs .nat = some 0)
    (mid : FreshMidMarkers p.W m)
    (rs : List (Fin p.W)) (nd : rs.Nodup) (all : ∀ r, r ∈ rs) :
    let l := prepend p (Sender.launch p sms w (Sender.ready_all p sms small fit))
    ∃ cut, Run l (l.initial m) (rs.flatMap (rankChoices sms)) cut ∧
      cut.history = rs.flatMap (rankHistory p sms) ∧
      ∀ ys f, Run l cut ys f →
        (∀ j, Choice.delivery j ∈ ys → cut.history.length ≤ j) ∧
        (∃ zs g, Run l f zs g ∧ Complete g) ∧
        (Complete f →
          AllToAllV p.compactLayout (tensor (H := p.H) m "input_tensor") (tensor f.mem "output") ∧
          AllToAllV p.slottedLayout (tensor (H := p.H) m "input_tensor") (tensor f.mem "recv_buf") ∧
          ∀ s pid d : Fin p.W, pid.val < sms →
            Grid.Covered p sms s pid f.history (midProxyOf d) ∧
            Grid.Covered p sms s pid f.history (trailProxyOf d)) := by
  rw [Sender.launch_all p sms w pos small fit]
  let base := Grid.launch p sms w
  obtain ⟨cut,start,hist,empty,_,pc,_,input,frame⟩ := grid_entry p sms w pos m fresh rs nd all
  have clear : FreshMidMarkers p.W cut.mem := by
    intro r
    rw [frame _ (by simp [HostBarrier.midMarker,book]),Staging.frame]
    · exact mid r
    · simp [Params.stageSendWrites,sendAddr,HostBarrier.midMarker]
  refine ⟨cut,start,hist,?_⟩
  intro ys f suffix
  have pre := markers (p := p) rs sms
  have entry := resumed_entry (l := base) hist empty pc
  rw [← entry] at suffix
  obtain ⟨cs,u,run,rfl,rfl⟩ := suffix_back pre (.nil _) suffix
  refine ⟨?_,?_,?_⟩
  · rw [hist]
    exact fun _ hit => ticket_lower hit
  · obtain ⟨zs,g,more,done⟩ := Grid.can_complete cap clear cs u run
    exact ⟨_,_,suffix_shift pre run more,complete_shift _ done⟩
  · intro done
    have baseDone := complete_back done
    obtain ⟨compact,slotted⟩ := input_post input (Grid.post cap width pos run clear baseDone)
    refine ⟨compact,slotted,?_⟩
    intro s pid d active
    obtain ⟨one,two⟩ := Grid.completed_waits run baseDone s pid d active
    exact ⟨covered_shift pre one,covered_shift pre two⟩

#axiomsClean ticket_lower
/--
info: Trust assumptions used by ticket_lower:
  none
-/
#guard_msgs in
#print_trust_assumptions ticket_lower

#axiomsClean all_suffixes
/--
info: Trust assumptions used by all_suffixes:
  none
-/
#guard_msgs in
#print_trust_assumptions all_suffixes

end VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
