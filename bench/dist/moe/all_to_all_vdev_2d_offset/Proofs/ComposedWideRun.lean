import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ComposedWide

/-! Widening segment footprints preserves the schedule and memory.
The reverse simulation uses the original program's transfer invariant to
establish availability of the newly declared scratch cells. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.Composed
open VeriTile.Dist VeriTile.Triton
noncomputable section

variable {l : Launch Nat} {s f : Config Nat} {init : DistState} {sc : Schedule}

private theorem lift_count (m : Machine) (c : Counter) :
    (liftMachine m).count? (wide l).initialCount c = m.count? l.initialCount c := by
  cases c <;> simp only [Machine.count?, lift_trace] <;> rfl

private theorem lift_eventAt (m : Machine) (i : Nat) :
    ((liftMachine m).history[i]? >>= Occurrence.event?) = (m.history[i]? >>= Occurrence.event?) := by
  simp only [liftMachine,List.getElem?_map]
  cases m.history[i]? <;> simp

private theorem lift_fence (m : Machine) (x : Emission) :
    PendingFence (liftMachine m) x ↔ PendingFence m x := by
  simp only [PendingFence,lift_eventAt]
  rfl

private theorem lift_order (m : Machine) (x y : Outstanding) :
    FencedBefore (liftMachine m) x y ↔ FencedBefore m x y := by
  simp only [FencedBefore,lift_eventAt]

private theorem lift_fire {m : Machine} {x : Emission} {u p v} :
    Fire (wide l) (liftMachine m) x u p v ↔ Fire l m x u p v := by
  constructor
  · intro fire
    cases fire with
    | initiate a t sizes =>
      change Fire _ _ _ _ (⟨_,_,(m.history.map widen).length,_⟩ :: _) _
      rw [List.length_map]
      exact .initiate a t sizes
    | wait a c cmp n mode old read enabled => exact .wait a c cmp n mode old (by rwa [lift_count] at read) enabled
    | bump a b old read => exact .bump a b old (by rwa [lift_count] at read)
    | discardAdd a q n mode old read => exact .discardAdd a q n mode old (by rwa [lift_count] at read)
    | _ => constructor
  · intro fire
    cases fire with
    | initiate a t sizes =>
      have h : (liftMachine m).history.length = m.history.length := List.length_map widen
      rw [← h]
      exact .initiate a t sizes
    | wait a c cmp n mode old read enabled => exact .wait a c cmp n mode old (by rwa [lift_count]) enabled
    | bump a b old read => exact .bump a b old (by rwa [lift_count])
    | discardAdd a q n mode old read => exact .discardAdd a q n mode old (by rwa [lift_count])
    | _ => constructor

private theorem lift_issue (m : Machine) (a : Agent) (x : Emission) (mem : DistState) (p) :
    liftMachine ⟨mem,m.history ++ [.issued a x],p⟩ =
      ⟨mem,(liftMachine m).history ++ [.issued a x],p⟩ := by
  simp [liftMachine,widen]

private theorem wide_group {a m xs u vs} (group : FireGroup l a m xs u vs) :
    FireGroup (wide l) a (liftMachine m) xs (liftMachine u) vs := by
  induction group with
  | nil => exact .nil _
  | cons acc avail ordered fire _ ih =>
    rw [lift_issue] at ih
    exact .cons acc (by rwa [lift_trace]) (by rwa [lift_fence]) (lift_fire.mpr fire) ih

private theorem thin_group {a m xs u vs} (group : FireGroup (wide l) a (liftMachine m) xs u vs) :
    ∃ t, FireGroup l a m xs t vs ∧ u = liftMachine t := by
  induction xs generalizing m vs with
  | nil => cases group; exact ⟨_,.nil _,rfl⟩
  | cons x xs ih =>
    cases group with
    | cons acc avail ordered fire rest =>
      rw [← lift_issue] at rest
      obtain ⟨t,g,eq⟩ := ih rest
      exact ⟨t,.cons acc (by rwa [lift_trace] at avail) (by rwa [lift_fence] at ordered)
        (lift_fire.mp fire) g,eq⟩

private theorem lift_trace_cfg (s : Config Nat) : (liftCfg s).trace = s.trace :=
  lift_trace s.toMachine

private theorem thin_step {ch : Choice} (st : step (wide l) (liftCfg s) ch f) :
    ∃ t, step l s ch t ∧ f = liftCfg t := by
  cases st with
  | @segment a pc seg mem atPC code owner access success =>
    subst seg
    have avail : ∀ p, p ∈ ((l.program a).segment pc).reads s.mem ∪
        ((l.program a).segment pc).writes s.mem → AccessibleAt l.symm a p ∧ ¬ InFlight s.trace p := by
      intro p h
      rw [← lift_trace_cfg s]
      exact access p (h.imp Or.inl Or.inl)
    refine ⟨_, .segment atPC rfl owner avail success, ?_⟩
    simp only [liftCfg,List.map_append,List.map_singleton,widen]
    rfl
  | fire atPC owned events =>
    obtain ⟨t,g,rfl⟩ := thin_group (m := s.toMachine) events
    exact ⟨_, .fire atPC owned g, rfl⟩
  | @deliver pre post o b old out bound counter ordered dis acc free =>
    have cnt : b.op = .add → s.count? l.initialCount b.counter = some old := by
      rw [← lift_count (l := l)]
      exact counter
    have ord : ∀ z ∈ pre ++ post, ¬ FencedBefore s.toMachine z o := by
      intro z hz h
      exact ordered z hz ((lift_order _ _ _).mpr h)
    refine ⟨_, .deliver out bound cnt ord dis acc free, ?_⟩
    simp only [liftCfg,List.map_append,List.map_singleton,widen]
    rfl

theorem thin_run (path : Run (wide l) (liftCfg s) sc f) :
    ∃ t, Run l s sc t ∧ f = liftCfg t := by
  induction sc generalizing s with
  | nil => cases path; exact ⟨_,.nil _,rfl⟩
  | cons ch xs ih =>
    cases path with
    | cons first rest =>
      obtain ⟨mid,st,rfl⟩ := thin_step first
      obtain ⟨t,tail,eq⟩ := ih rest
      exact ⟨t,.cons st tail,eq⟩

theorem wide_step (free : FlightFree l) {xs : Schedule} {ch : Choice}
    (pre : Run l (l.initial init) xs s) (st : step l s ch f) :
    step (wide l) (liftCfg s) ch (liftCfg f) := by
  cases st with
  | @segment a pc seg mem atPC code owner access success =>
    subst seg
    have avail : ∀ p, p ∈ (((wide l).program a).segment pc).reads (liftCfg s).mem ∪
        (((wide l).program a).segment pc).writes (liftCfg s).mem →
        AccessibleAt (wide l).symm a p ∧ ¬ InFlight (liftCfg s).trace p := by
      intro p h
      rw [lift_trace_cfg]
      have extra (scratch : p ∈ reserve a) : AccessibleAt (wide l).symm a p ∧ ¬ InFlight s.trace p := by
        obtain ⟨region,r,rfl,space⟩ := scratch
        exact ⟨by rw [AccessibleAt,space]; exact ⟨trivial,Or.inl rfl⟩, free _ _ _ pre p region⟩
      rcases h with (h|h)|(h|h)
      · exact access p (.inl h)
      · exact extra h
      · exact access p (.inr h)
      · exact extra h
    simp only [liftCfg,List.map_append,List.map_singleton,widen]
    exact .segment (seg := ((wide l).program a).segment pc) atPC rfl owner avail success
  | fire atPC owned events =>
    exact .fire atPC owned (wide_group events)
  | @deliver before after o b old out bound counter ordered dis acc avail =>
    have cnt : b.op = .add → (liftMachine s.toMachine).count? (wide l).initialCount b.counter = some old := by
      rwa [lift_count]
    have ord : ∀ z ∈ before ++ after, ¬ FencedBefore (liftMachine s.toMachine) z o := by
      intro z hz h
      exact ordered z hz ((lift_order _ _ _).mp h)
    simp only [liftCfg,List.map_append,List.map_singleton,widen]
    exact .deliver out bound cnt ord dis acc avail

private theorem run_snoc {s t u : Config Nat} {ch} (path : Run l s sc t) (st : step l t ch u) :
    Run l s (sc ++ [ch]) u := by
  induction path with
  | nil => exact .cons st (.nil _)
  | cons h _ ih => exact .cons h (ih st)

theorem wide_run (free : FlightFree l) {xs : Schedule}
    (pre : Run l (l.initial init) xs s) (path : Run l s sc f) :
    Run (wide l) (liftCfg s) sc (liftCfg f) := by
  induction path generalizing xs with
  | nil => exact .nil _
  | cons st _ ih => exact .cons (wide_step free pre st) (ih (run_snoc pre st))

private theorem wide_blocked {m : Machine} {x : Emission} (bad : BlockedMember l m x) :
    BlockedMember (wide l) (liftMachine m) x := by
  obtain ⟨access,available,why⟩ := bad
  refine ⟨access,by rwa [lift_trace],?_⟩
  rcases why with fence | ⟨c,cmp,n,mode,actual,data,ev,read,blocked⟩
  · exact .inl ((lift_fence _ _).mpr fence)
  · exact .inr ⟨c,cmp,n,mode,actual,data,ev,by rwa [lift_count],blocked⟩

theorem wide_noFault (free : FlightFree l) (path : Run l (l.initial init) sc f)
    (ok : ¬ Fault l f) : ¬ Fault (wide l) (liftCfg f) := by
  intro fault
  apply ok
  rcases fault with ⟨a,cur,pc,stuck,bad⟩ | ⟨o,ho,pending⟩
  · refine .inl ⟨a,cur,pc,fun ⟨t,st⟩ => stuck ⟨_,wide_step free path st⟩,?_⟩
    cases cur with
    | ready => trivial
    | waiting =>
      rintro ⟨own,xs,x,ys,mid,vs,eq,group,blocked⟩
      exact bad ⟨own,xs,x,ys,_,vs,eq,wide_group group,wide_blocked blocked⟩
  · refine .inr ⟨o,ho,?_⟩
    rcases pending with acc | dead | ⟨b,bound,add,missing⟩ | dis
    · exact .inl acc
    · exact .inr (.inl dead)
    · exact .inr (.inr (.inl ⟨b,bound,add,by rw [← lift_count (l := l)]; exact missing⟩))
    · exact .inr (.inr (.inr dis))

#axiomsClean thin_run
#axiomsClean wide_step
#axiomsClean wide_run
#axiomsClean wide_noFault

end
end VeriTile.Bench.AllToAllVdev2DOffset.Composed
