import bench.dist.moe.all_to_all_single_2d.Proofs.CombinedLaunch

/-! #1472. After each staging release there is one empty retirement
segment. It contributes to the length used to shift delivery tickets. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined
open VeriTile.Dist VeriTile.Triton Layout SingleCall StagedPrefix
open HostBarrier (midBook midMarker)
open Staging (book)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}
variable {init : DistState} {cs : Schedule} {f g : Config PC}

def exits {W : Nat} (rs : List (Fin W)) : Schedule :=
  rs.map (fun r => .agent (copyAgentOf r))

def retirements {W : Nat} (rs : List (Fin W)) : History :=
  rs.map (fun r => .segment (copyAgentOf r) ∅ ∅)

def entryHistory (p : Params) (sms : Nat) (rs : List (Fin p.W)) : History :=
  rs.flatMap (rankHistory p sms) ++ retirements rs

theorem prefix_markers (p : Params) (sms : Nat) (rs : List (Fin p.W)) :
    Markers (entryHistory p sms rs) := by
  intro x hx
  rcases List.mem_append.mp hx with prior | endStep
  · exact markers rs sms x prior
  · obtain ⟨_,_,rfl⟩ := List.mem_map.mp endStep
    exact Or.inl rfl

theorem retire (rs : List (Fin p.W)) (nd : rs.Nodup)
    (ready : ∀ r ∈ rs, f.pc (copyAgentOf r) = some (.ready .copyAcquire)) :
    ∃ g, Run (launch p rows cols (Grid.launch p sms w)) f (exits rs) g ∧
      g.history = f.history ++ retirements rs ∧ g.mem = f.mem ∧ g.pending = f.pending ∧
      (∀ r ∈ rs, g.pc (copyAgentOf r) = none) ∧
      ∀ a, (∀ r ∈ rs, a ≠ copyAgentOf r) → g.pc a = f.pc a := by
  induction rs generalizing f with
  | nil => exact ⟨f,.nil _,by simp [retirements],rfl,rfl,by simp,fun _ _ => rfl⟩
  | cons d ds ih =>
    obtain ⟨absent,tail⟩ := List.nodup_cons.mp nd
    let l := launch p rows cols (Grid.launch p sms w)
    let a := copyAgentOf d
    let u : Config PC := { f with
      history := f.history ++ [.segment a ∅ ∅]
      pc := Function.update f.pc a none }
    have move : step l f (.agent a) u := by
      have code : idleSeg a = (l.program a).segment .copyAcquire := by
        simp only [a,l,launch,decode_none (roleOf_copy d),prepend,roleOf_copy,Grid.launch,
          Grid.withRoutes,Grid.program,launch_program_copy]
        rfl
      have endPC : (l.program a).next .copyAcquire f.mem = .finish := by
        simp only [a,l,launch,decode_none (roleOf_copy d),roleOf_copy]
      have st := step.segment (l := l) (s := f) (a := a) (mem := f.mem)
        (ready d List.mem_cons_self) code rfl (fun _ h => by simp [idleSeg] at h) rfl
      rw [endPC] at st
      exact st
    have ne : ∀ r ∈ ds, copyAgentOf r ≠ a := by
      intro r hr eq
      have same : r = d := Fin.ext (congrArg Agent.rankOf eq)
      exact absent (same ▸ hr)
    have live : ∀ r ∈ ds, u.pc (copyAgentOf r) = some (.ready .copyAcquire) := by
      intro r hr
      exact (Function.update_of_ne (ne r hr) _ _).trans (ready r (List.mem_cons_of_mem _ hr))
    obtain ⟨g,path,hist,mem,pend,off,other⟩ := ih tail live
    refine ⟨g,.cons move path,?_,mem,pend,?_,?_⟩
    · simp [hist,u,a,retirements]
    · intro r hr
      rcases List.mem_cons.mp hr with rfl | h
      · rw [other _ (fun r hr => (ne r hr).symm)]
        exact Function.update_self _ _ _
      · exact off r h
    · intro b outside
      rw [other b (fun r hr => outside r (List.mem_cons_of_mem _ hr))]
      exact Function.update_of_ne (outside d List.mem_cons_self) _ _


#axiomsClean prefix_markers
/--
info: Trust assumptions used by prefix_markers:
  none
-/
#guard_msgs in
#print_trust_assumptions prefix_markers

#axiomsClean retire
/--
info: Trust assumptions used by retire:
  none
-/
#guard_msgs in
#print_trust_assumptions retire

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined
