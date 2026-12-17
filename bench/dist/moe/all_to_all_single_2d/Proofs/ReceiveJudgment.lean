import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveRace

/-! #1472. Unsigned S4/S7 judgments for a single staged-input D1 grid.
The real stream interpretation remains an explicit B3(b) premise. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open HostBarrier (midBook midMarker)
open VeriTile.Dist.HostBarrier (agentEvents)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}
variable {init : DistState} {cs : Schedule} {f g : Config PC}

/-- Rank, sites and submission order in the lowerer's stream use.
This check alone cannot give the opaque stream-order interpretation. -/
theorem admitted {W : Nat} (d s : Fin W) : (midUse d s).Admitted := by
  exact ⟨rfl,rfl,by simp [midUse],rfl,by simp [midUse]⟩

/-- Safety, non-vacuity, progress and both results for one call.
Each receiving CTA uses the same rank-local middle completion marker.
The transposed split table is immutable and the input is already staged. -/
theorem correct (p : Params) (sms rows cols : Nat) (active : 0 < sms)
    (small : p.W ≤ 2^31) (fit : ∀ s, p.totalSend s < 2^31)
    (cap : p.FitsCapacity) (width : 0 < p.H) (pos : 0 < rows) (wide : p.H ≤ cols)
    (limit : (p.W*p.M + rows - 1) * p.H < 2^31)
    (w : CellWrites) (m : DistState) (fresh : FreshMidMarkers p.W m)
    (order : ∀ d s : Fin p.W, Assumption.same_rank_current_stream_order (midUse d s)) :
    let l := plug p rows cols (Sender.launch p sms w (Sender.ready_all p sms small fit))
    l.reach = .ownRank ∧ CanCompleteFromEveryPrefix l (Staging.ready p m) ∧
      Completes l (Staging.ready p m) ∧
      ImplementsAll l (Staging.ready p m) (fun g => Output p m g.mem) := by
  obtain ⟨sound,⟨cs,g,run,done⟩,post⟩ :=
    compiled p sms rows cols active small fit cap width pos wide limit w m fresh
  obtain ⟨can,ok⟩ := extend p sms rows cols active small fit cap width pos wide limit w m fresh
  have hf : FreshMidMarkers p.W (Staging.ready p m) := by
    intro r
    unfold Staging.ready
    rw [Staging.frame]
    · exact fresh r
    · rintro i _ ⟨k,_,he⟩
      have := congrArg Addr.region he
      simp [midMarker,sendAddr] at this
  have race := drf (w := w) (shapes pos width wide small cap limit) active cap width hf order
  rw [← Sender.launch_all p sms w active small fit (Sender.ready_all p sms small fit)] at race
  exact ⟨rfl,can,⟨cs,g,run,done,race cs g run⟩,
    ⟨sound,race,fun xs f path => (ok xs f path).1⟩,post⟩


#axiomsClean admitted
/--
info: Trust assumptions used by admitted:
  none
-/
#guard_msgs in
#print_trust_assumptions admitted

#axiomsClean correct
/--
info: Trust assumptions used by correct:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions correct

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
