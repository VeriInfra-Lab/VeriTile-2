import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ComposedLaunch

/-! Completed runs actually visit the scan and every get site. Record the
prefix before the cut, its step, and the remaining schedule. -/
namespace VeriTile.Bench.AllToAllVdev2DOffset.Composed
open VeriTile.Dist VeriTile.Triton PlanLaunch OffsetLayout LaunchModel FixedPart Collapsed
open PerThreadModel PerThreadBehaves PerThreadHeadline FinalMemory
noncomputable section

variable {P : Params} {T : Nat} {hT : 2 ≤ T} {reach : ShmemReach} {w : CellWrites}
  {init : DistState} {r pid : Fin 2} {pc k : Nat} {sc : Schedule} {f : Config Nat}

private def pendingSite (i : Nat) : Option (Cursor Nat) → Prop
  | some (.ready j) => j ≤ i
  | some (.waiting _ _ cont) => ∀ vs, cont vs ≤ i
  | none => False

private theorem cross {s u : Config Nat} {ch : Choice}
    (st : step (base T hT P reach w) s ch u)
    (bound : pc < (ctaSteps P (perThreadComp T hT P) r pid).length)
    (before : pendingSite pc (s.pc (cta r pid))) (after : ¬pendingSite pc (u.pc (cta r pid))) :
    s.pc (cta r pid) = some (.ready pc) ∧ ch = .agent (cta r pid) := by
  cases st with
  | @segment a i sg mem atPC code owner access success =>
    by_cases h : cta r pid = a
    · subst h
      rw [atPC] at before
      change i ≤ pc at before
      by_cases hi : i = pc
      · subst i; exact ⟨atPC,rfl⟩
      exfalso
      apply after
      simp only [Function.update_self, base, pt_cursor_cta]
      rw [List.getElem?_eq_getElem (by omega : i < (ctaSteps P (perThreadComp T hT P) r pid).length)]
      exact fun _ => Nat.lt_of_le_of_ne before hi
    · exact (after (by simpa only [Function.update_of_ne h] using before)).elim
  | @fire a head tail cont final vs atPC owned events =>
    exfalso
    apply after
    by_cases h : cta r pid = a
    · subst a
      rw [atPC] at before
      simp only [Function.update_self]
      exact before vs
    · simpa only [Function.update_of_ne h] using before
  | deliver => exact (after before).elim

def Visits (l : Launch Nat) (s : Config Nat) (xs : Schedule) (u : Config Nat)
    (a : Agent) (i : Nat) : Prop :=
  ∃ left right mid next, xs = left ++ .agent a :: right ∧
    Run l s left mid ∧ mid.pc a = some (.ready i) ∧
    step l mid (.agent a) next ∧ Run l next right u

private theorem visit_aux {s : Config Nat}
    (bound : pc < (ctaSteps P (perThreadComp T hT P) r pid).length)
    (run : Run (base T hT P reach w) s sc f)
    (start : pendingSite pc (s.pc (cta r pid))) (done : Complete f) :
    Visits (base T hT P reach w) s sc f (cta r pid) pc := by
  induction run with
  | nil s =>
    rw [done.1] at start
    exact False.elim start
  | @cons s u z ch ys first rest ih =>
    by_cases more : pendingSite pc (u.pc (cta r pid))
    · obtain ⟨xs,tail,mid,next,eq,path,atPC,st,suffix⟩ := ih more done
      exact ⟨ch :: xs,tail,mid,next,by rw [eq]; rfl,.cons first path,atPC,st,suffix⟩
    · obtain ⟨here,rfl⟩ := cross first bound start more
      exact ⟨[],ys,s,u,rfl,.nil _,here,first,rest⟩

theorem visits (port : ScanPort P) (precondition : D2Pre P init)
    (bound : pc < (ctaSteps P (perThreadComp T hT P) r pid).length)
    (run : Run (launch port T hT reach w) ((launch port T hT reach w).initial init) sc f)
    (done : Complete f) :
    Visits (launch port T hT reach w) ((launch port T hT reach w).initial init) sc f (cta r pid) pc := by
  have dom := enabled (T := T) (hT := hT) (reach := reach) (w := w) port precondition
  have start : pendingSite pc (((base T hT P reach w).initial init).pc (cta r pid)) := by
    simp [base, Launch.initial, d2Launch, planLaunch, plan_cta, pendingSite]
  obtain ⟨xs,ys,s,u,eq,path,atPC,st,suffix⟩ :=
    visit_aux bound ((runs_iff port precondition _ _).mp run) start done
  exact ⟨xs,ys,s,u,eq,new_run _ dom (.nil _) path,atPC,new_step _ dom path st,
    new_run _ dom (run_append path (.cons st (.nil _))) suffix⟩

#axiomsClean visits
end
end VeriTile.Bench.AllToAllVdev2DOffset.Composed
