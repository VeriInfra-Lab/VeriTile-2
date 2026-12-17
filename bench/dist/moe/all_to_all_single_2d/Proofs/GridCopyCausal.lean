import bench.dist.moe.all_to_all_single_2d.Proofs.GridCopyFinish
import bench.dist.moe.all_to_all_single_2d.Proofs.GridProxyPlan
import bench.dist.moe.all_to_all_single_2d.Proofs.GridFrame

/-! #1472. Locate the actual release and acquire in the D1 grid
history before each nonempty data copy, without assuming completion. -/
namespace VeriTile.Bench.MoeAllToAllSingle2D.Grid
open VeriTile.Dist Layout SingleCall
open VeriTile.Dist.HostBarrier (agentEvents)
open HostBarrier (midBook midMarker)
open private append_step from bench.dist.moe.all_to_all_single_2d.Proofs.GridMarkers
open private hist_getElem?_append_cases hist_getElem?_append_left
  from bench.dist.moe.all_to_all_single_2d.Proofs.SingleCall

variable {p : Params} {sms : Nat} {w : CellWrites} {init : DistState}
  {cs : Schedule} {f : Config PC}

private def Ordered {W : Nat} (d : Fin W) (h : History) (limit : Nat) : Prop :=
  ∃ irel iacq : Nat, irel < iacq ∧ iacq < limit ∧
    h[irel]? = some (.issued (midProxyOf d) ⟨midProxyOf d, (midBook d.val).release, .noValue⟩) ∧
    h[iacq]? = some (.issued (copyAgentOf d) ⟨copyAgentOf d, (midBook d.val).acquire, .noValue⟩)

private theorem ordered_append {W : Nat} {d : Fin W} {h more : History} {i j : Nat}
    (past : Ordered d h i) (le : i ≤ j) : Ordered d (h ++ more) j := by
  obtain ⟨r,a,ra,ai,hr,ha⟩ := past
  refine ⟨r,a,ra,lt_of_lt_of_le ai le,?_,?_⟩
  · rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hr).1]
    exact hr
  · rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp ha).1]
    exact ha

private theorem copy_ready_ordered
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (fresh : FreshMidMarkers p.W init) (d : Fin p.W)
    (ready : f.pc (copyAgentOf d) = some (.ready .copyAll)) :
    Ordered d f.history f.history.length := by
  let l := launch p sms w
  let ok := fun (u : Config PC) => u.pc (copyAgentOf d) = some (.ready .copyAll) →
    Ordered d u.history u.history.length
  have one {u v xs c} (pre : Run l (l.initial init) xs u) (mv : step l u c v) (old : ok u) :
      ok v := by
    intro pc
    by_cases before : u.pc (copyAgentOf d) = some (.ready .copyAll)
    · obtain ⟨ext,hist⟩ := (Run.cons mv (.nil _)).history_ext
      rw [hist]
      exact ordered_append (old before) (by simp)
    cases mv with
    | @segment a code seg mem hp =>
      by_cases same : copyAgentOf d = a
      · subst same
        dsimp only at pc
        rw [Function.update_self] at pc
        cases he : (l.program (copyAgentOf d)).next code u.mem <;> simp [he, Next.cursor] at pc
      · exact (before (by simpa only [Function.update_of_ne same] using pc)).elim
    | @fire a h tail k finish vs hp _ grp =>
      by_cases same : copyAgentOf d = a
      · subst a
        obtain ⟨n,hn,pos⟩ := copy_cursor pre d
        rw [pos] at hp
        rcases (show n = 0 ∨ n = 1 ∨ n = 2 ∨ n = 3 by omega) with rfl | rfl | rfl | rfl <;>
          simp [copyCursor] at hp
        obtain ⟨rfl,rfl,rfl⟩ := hp
        cases grp with
        | cons _ _ _ fire rest =>
          cases rest
          cases fire with
          | wait _ _ _ _ _ value read enabled =>
            have released : (midBook d).release ∈ agentEvents (midProxyOf d) u.history := by
              by_contra absent
              have zero : u.count? l.initialCount (.word (midMarker d)) = some 0 :=
                marker_fresh pre fresh d absent
              have eq := Option.some.inj (read.symm.trans zero)
              change 1 ≤ value at enabled
              omega
            obtain ⟨start,prog,noPut⟩ := observer_plan p sms w Bool.false d
            have occurred := (proxy_state pre start prog noPut).issued _ released
            obtain ⟨r,hit⟩ := List.mem_iff_getElem?.mp occurred
            refine ⟨r,u.history.length,(List.getElem?_eq_some_iff.mp hit).1,by simp,?_,?_⟩
            · exact hist_getElem?_append_left hit
            · simp
      · exact (before (by simpa only [Function.update_of_ne same] using pc)).elim
    | deliver => exact (before pc).elim
  have go {u v xs ys} (steps : Run l u ys v) (past : Run l (l.initial init) xs u) :
      ok u → ok v := by
    induction steps generalizing xs with
    | nil => exact id
    | cons mv _ ih => exact fun old => ih (append_step past mv) (one past mv old)
  exact go run (.nil _) (by simp [ok,Launch.initial,launch,withRoutes,start,
    roleOf_copy,launch_start_copy]) ready

/-- The nonempty read footprint rules out the copy agent's initial
empty segment. Both synchronization events precede the given copy
in the same history, with the release strictly before the acquire. -/
theorem copy_causal
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (fresh : FreshMidMarkers p.W init) (d : Fin p.W) (icopy : Nat)
    (reads : (p.copyAllReads d).Nonempty)
    (hcopy : f.history[icopy]? = some (.segment (copyAgentOf d) (p.copyAllReads d)
      (p.copyAllWrites d "output"))) :
    ∃ irel iacq : Nat, irel < iacq ∧ iacq < icopy ∧
      f.history[irel]? = some (.issued (midProxyOf d) ⟨midProxyOf d, (midBook d.val).release, .noValue⟩) ∧
      f.history[iacq]? = some (.issued (copyAgentOf d) ⟨copyAgentOf d, (midBook d.val).acquire, .noValue⟩) := by
  let l := launch p sms w
  let copy := Occurrence.segment (copyAgentOf d) (p.copyAllReads d) (p.copyAllWrites d "output")
  let ok := fun (u : Config PC) => u.history[icopy]? = some copy → Ordered d u.history icopy
  have one {u v xs c} (pre : Run l (l.initial init) xs u) (mv : step l u c v) (old : ok u) :
      ok v := by
    intro hit
    cases mv with
    | @segment a pc seg mem atPC code =>
      rcases hist_getElem?_append_cases hit with ⟨_,earlier⟩ | ⟨idx,last⟩
      · exact ordered_append (old earlier) le_rfl
      obtain ⟨same,foot,_⟩ := Occurrence.segment.inj last
      rw [← same] at atPC code
      have prog : l.program (copyAgentOf d) = copyProgram p d := by
        simp only [l, launch, withRoutes, program, roleOf_copy, launch_program_copy]
      rw [code, prog] at foot
      have data : pc = .copyAll := by
        cases pc <;> try exact (reads.ne_empty foot).elim
        rfl
      subst pc
      exact ordered_append (copy_ready_ordered pre fresh d atPC) (le_of_eq idx.symm)
    | @fire a h t k final vs pc _ grp =>
      obtain ⟨_,_,rfl,_⟩ := waiting_kind pre pc
      cases grp with
      | cons _ _ _ _ rest =>
        cases rest
        rcases hist_getElem?_append_cases hit with ⟨_,earlier⟩ | ⟨_,last⟩
        · exact ordered_append (old earlier) le_rfl
        · simp [copy] at last
    | deliver =>
      rcases hist_getElem?_append_cases hit with ⟨_,earlier⟩ | ⟨_,last⟩
      · exact ordered_append (old earlier) le_rfl
      · simp [copy] at last
  have go {u v xs ys} (steps : Run l u ys v) (past : Run l (l.initial init) xs u) :
      ok u → ok v := by
    induction steps generalizing xs with
    | nil => exact id
    | cons mv _ ih => exact fun old => ih (append_step past mv) (one past mv old)
  exact go run (.nil _) (by simp [ok,Launch.initial]) hcopy

#axiomsClean ordered_append
/--
info: Trust assumptions used by ordered_append:
  none
-/
#guard_msgs in
#print_trust_assumptions ordered_append

#axiomsClean copy_ready_ordered
/--
info: Trust assumptions used by copy_ready_ordered:
  none
-/
#guard_msgs in
#print_trust_assumptions copy_ready_ordered

#axiomsClean copy_causal
/--
info: Trust assumptions used by copy_causal:
  none
-/
#guard_msgs in
#print_trust_assumptions copy_causal

end VeriTile.Bench.MoeAllToAllSingle2D.Grid
