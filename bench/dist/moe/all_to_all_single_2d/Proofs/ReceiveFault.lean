import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveProgress
import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveControlFault
import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveWorkerFault

/-! #1472. Reachable network, receiver and delivery configurations have
no execution faults. This leaves race freedom as a separate safety question. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open HostBarrier (midBook midMarker)
open VeriTile.Dist.HostBarrier (agentEvents)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}
variable {init : DistState} {cs : Schedule} {f g : Config PC}

theorem no_fault (pos : 0 < sms) (safe : ∀ d s, Shape p d s rows cols)
    (fresh : FreshMidMarkers p.W init)
    (run : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial init) cs f) :
    ¬ Fault (plug p rows cols (Grid.launch p sms w)) f := by
  obtain ⟨ys,z,reach,rel⟩ := project safe run
  rintro (⟨a,cur,pc,disabled,bad⟩ | ⟨o,ho,fault⟩)
  · rcases active run pc with ctrl | ⟨d,s,rfl⟩
    · have ok := control_ok pos reach rel fresh ctrl pc disabled
      cases cur
      · exact ok
      · exact bad ok
    · have ok := worker_ok pos run safe fresh d s pc disabled
      cases cur
      · exact ok
      · exact bad ok
  · exact pending_ok (rows := rows) (cols := cols) reach rel o ho fault

/-- Every reachable prefix of the compiled receiver launch is free
of execution faults and admits a finite continuation to the specified
outputs. No assumption about physical scheduling or fairness. -/
theorem extend (p : Params) (sms rows cols : Nat) (active : 0 < sms)
    (small : p.W ≤ 2^31) (fit : ∀ s, p.totalSend s < 2^31)
    (cap : p.FitsCapacity) (width : 0 < p.H) (pos : 0 < rows) (wide : p.H ≤ cols)
    (limit : (p.W*p.M + rows - 1) * p.H < 2^31)
    (w : CellWrites) (m : DistState) (fresh : FreshMidMarkers p.W m) :
    let l := plug p rows cols (Sender.launch p sms w (Sender.ready_all p sms small fit))
    CanCompleteFromEveryPrefix l (Staging.ready p m) ∧
      ∀ cs f, Run l (l.initial (Staging.ready p m)) cs f →
        ¬ Fault l f ∧ ∃ ys g, Run l f ys g ∧ Complete g ∧ Output p m g.mem := by
  have post := (compiled p sms rows cols active small fit cap width pos wide limit w m fresh).2.2
  have hf : FreshMidMarkers p.W (Staging.ready p m) := by
    intro r
    unfold Staging.ready
    rw [Staging.frame]
    · exact fresh r
    · rintro i _ ⟨k, _, he⟩
      have := congrArg Addr.region he
      simp [midMarker, sendAddr] at this
  have safe := shapes pos width wide small cap limit
  rw [Sender.launch_all p sms w active small fit] at post ⊢
  have can := progress (sms := sms) (w := w) cap safe hf
  refine ⟨can,?_⟩
  intro cs f run
  obtain ⟨ys,g,rest,done⟩ := can cs f run
  exact ⟨no_fault active safe hf run,ys,g,rest,done,post _ _ (chain run rest) done⟩


#axiomsClean no_fault
/--
info: Trust assumptions used by no_fault:
  none
-/
#guard_msgs in
#print_trust_assumptions no_fault

#axiomsClean extend
/--
info: Trust assumptions used by extend:
  none
-/
#guard_msgs in
#print_trust_assumptions extend

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
