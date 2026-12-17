import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveLift

/-! #1472. From any prefix, finish the remaining puts and middle proxies,
retire outstanding receive workers, and run the trailing proxies to completion. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open HostBarrier (midBook midMarker)
open VeriTile.Dist.HostBarrier (agentEvents)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}
variable {init : DistState} {cs : Schedule} {f g : Config PC}

open private stays_finished from bench.dist.moe.all_to_all_single_2d.Proofs.GridIssue

private theorem network_control {ys : Schedule} (ok : Network p.W ys) :
    ∀ a, Choice.agent a ∈ ys → control p.W a = true := by
  intro a h
  have hit := ok a h
  unfold net at hit
  unfold control
  cases e : roleOf p.W a with
  | none => simp [e] at hit
  | some r => cases r <;> simp [e] at hit ⊢

theorem progress (cap : p.FitsCapacity) (safe : ∀ d s, Shape p d s rows cols)
    (fresh : FreshMidMarkers p.W init) :
    CanCompleteFromEveryPrefix (plug p rows cols (Grid.launch p sms w)) init := by
  intro cs f run
  obtain ⟨xs,g,reach,rel⟩ := project safe run
  obtain ⟨is,u,drain,ni,sent⟩ := issue_packets cap reach
  have sentRun := chain reach drain
  obtain ⟨ms,v,mid,nm,halted⟩ := run_proxies sentRun sent fresh
  have pre := chain drain mid
  obtain ⟨before,m,left,shadow⟩ := lift_run (rows := rows) (cols := cols) reach rel pre
    (network_control (p := p) (ni.join nm))
  have midRun := chain reach pre
  have stable := sent.stable sentRun mid
  obtain ⟨jobs,n,copy,same,retired⟩ :=
    finish_receivers (chain run left) safe midRun shadow fresh stable.1 halted
  obtain ⟨ts,z,trail,only,done⟩ := trail_finish midRun stable fresh
  have ok : ∀ a, Choice.agent a ∈ ts → control p.W a = true := by
    intro a h
    obtain ⟨b,eq,yes⟩ := only _ h
    rw [Choice.agent.inj eq]
    exact yes
  obtain ⟨after,t,right,last⟩ := lift_run (rows := rows) (cols := cols) midRun same trail ok
  have final := stable.stable midRun trail
  have empty : t.pending = [] := by
    have h := last.pending
    rw [final.1,List.map_nil] at h
    exact List.map_eq_nil_iff.mp h
  have ext := chain left (chain copy right)
  refine ⟨_,t,ext,?_,by simp [empty]⟩
  intro a
  cases eq : t.pc a with
  | none => rfl
  | some cur =>
    suffices t.pc a = none by rw [eq] at this; contradiction
    rcases active (chain run ext) eq with ctrl | ⟨d,s,rfl⟩
    · rw [last.pc a ctrl]
      rcases roleOf_cases (W := p.W) a with ⟨s,i,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | hn
      · exact (final.2 s i).1
      · exact stays_finished trail (halted r)
      · simp [control,roleOf_copy] at ctrl
      · exact done r
      · simp [control,hn] at ctrl
    · exact stays_finished right (retired d s)


#axiomsClean network_control
/--
info: Trust assumptions used by network_control:
  none
-/
#guard_msgs in
#print_trust_assumptions network_control

#axiomsClean progress
/--
info: Trust assumptions used by progress:
  none
-/
#guard_msgs in
#print_trust_assumptions progress

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
