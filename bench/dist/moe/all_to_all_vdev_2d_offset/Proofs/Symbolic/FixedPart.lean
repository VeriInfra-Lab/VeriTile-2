import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.Symbolic.FixedPartRace
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.FixedPart

/-! # D2 (#1812). Completion of every prefix for any number of ranks. -/
namespace VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.FixedPart
open VeriTile.Dist VeriTile.Triton PlanLaunch OffsetLayout LaunchModel
attribute [local instance] Classical.propDecidable
variable {W : Nat}

export VeriTile.Bench.AllToAllVdev2DOffset.FixedPart
  (value_countP CountInv trace_countP flat_singletons run_append step_shape)
open private mem_flat step_single or_last countP_add_le countP_le_filterMap mem_trace noFence_of
  from bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.FixedPart

/-! ## 13. The fixed emissions by position -/

theorem main_flat (P : Params W) (r : Fin W) (pid : Fin 2) (fs : Segment) :
    flat (mainSteps P r pid fs) = (mainSteps P r pid fs).map Step.head :=
  flat_singletons fun _ hst => (mainSteps_group P r pid fs hst).1

/-- The fixed emission at position `j` of a CTA's fixed part. -/
theorem main_cases (P : Params W) (r : Fin W) (pid : Fin 2) (fs : Segment) {j : Nat} {x : Emission}
    (h : (flat (mainSteps P r pid fs))[j]? = some x) :
    (x = emitE (cta r pid) (.bump (gridArrive r)) ∧ (j = 0 ∨ j = (P.tasks r pid).length + 3)) ∨
    (x = emitE (cta r pid) (.wait (gridBar r) .ge 2 (.atomic .gpu .acquire)) ∧ j = 1) ∨
    (∃ t, x = emitE (cta r pid) (.initiate (getT P r pid t))) ∨
    (x = emitE (cta r pid) (.wait (.delivered (cta r pid)) .ge (P.tasks r pid).length (.shmem .acquire)) ∧
      j = (P.tasks r pid).length + 2) ∨
    (x = emitE (cta r pid) (.wait (gridBar r) .ge 4 (.atomic .gpu .acquire)) ∧
      j = (P.tasks r pid).length + 4) := by
  rw [flat_main] at h
  match j, h with
  | 0, h => simp only [List.getElem?_cons_zero, Option.some.injEq] at h; exact .inl ⟨h.symm, .inl rfl⟩
  | 1, h => simp at h; exact .inr (.inl ⟨h.symm, rfl⟩)
  | j + 2, h =>
    simp only [List.getElem?_cons_succ] at h
    by_cases hj : j < (P.tasks r pid).length
    · rw [List.getElem?_append_left (by simpa using hj), List.getElem?_map,
        List.getElem?_eq_getElem hj] at h
      simp only [Option.map_some, Option.some.injEq] at h
      exact .inr (.inr (.inl ⟨_, h.symm⟩))
    · rw [List.getElem?_append_right (by simpa using hj)] at h
      simp only [List.length_map] at h
      obtain ⟨u, hu⟩ : ∃ u, j - (P.tasks r pid).length = u := ⟨_, rfl⟩
      rw [hu] at h
      match u, h with
      | 0, h => simp at h; exact .inr (.inr (.inr (.inl ⟨h.symm, by omega⟩)))
      | 1, h => simp at h; exact .inl ⟨h.symm, .inr (by omega)⟩
      | 2, h => simp at h; exact or_last ⟨h.symm, by omega⟩
      | _ + 3, h => simp at h

/-- Grid arrivals and gets in prefixes of a CTA's fixed emissions. -/
theorem main_counts (P : Params W) (r : Fin W) (pid : Fin 2) (fs : Segment) :
    ((flat (mainSteps P r pid fs)).take 1).countP (fun x => decide (x.event = .bump (gridArrive r))) = 1 ∧
    ((flat (mainSteps P r pid fs)).take ((P.tasks r pid).length + 4)).countP
      (fun x => decide (x.event = .bump (gridArrive r))) = 2 ∧
    (flat (mainSteps P r pid fs)).countP (fun x => decide (x.event = .bump (gridArrive r))) = 2 ∧
    ((flat (mainSteps P r pid fs)).take ((P.tasks r pid).length + 2)).countP
      (fun x => decide (∃ t, x.event = .initiate t)) = (P.tasks r pid).length := by
  rw [flat_main]
  refine ⟨by simp [emitE], ?_, ?_, ?_⟩
  · simp [List.take_append, emitE, gridArrive]
    intro a ha
    obtain ⟨k, -, rfl⟩ := List.mem_map.mp (List.mem_of_mem_take ha)
    simp
  · simp [emitE, List.countP_map, gridArrive]
  · simp [emitE, List.countP_map]

/-! ## 14. Counter values -/

/-- A CTA's grid arrivals so far. -/
noncomputable def arrs (h : History) (r : Fin W) (pid : Fin 2) : Nat :=
  (progEmits h (cta r pid)).countP (fun x => decide (x.event = .bump (gridArrive r)))

/-- A CTA's gets started so far. -/
noncomputable def inits (h : History) (r : Fin W) (pid : Fin 2) : Nat :=
  (progEmits h (cta r pid)).countP (fun x => decide (∃ t, x.event = .initiate t))

/-- The grid counter counts both CTAs' arrivals. -/
theorem gridValue {P : Params W} {m : Meta W} {reach : ShmemReach} {w : CellWrites}
    (hb : m.Structural) {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f) (r : Fin W) :
    arrs f.history r 0 + arrs f.history r 1 ≤
      Counter.value (d2Launch P m reach w).initialCount f.trace (gridBar r) := by
  have inv := plan_inv (plan_ok P m hb.sound) run
  have own : ∀ o ∈ f.history, ∀ b x, o = .issued b x → x.actor = b := fun o ho b x hox => by
    subst hox; exact inv.owner _ ho b rfl
  rw [value_countP (fun x hx b hbx hbc => by
    obtain ⟨i, hi⟩ := mem_trace hx
    obtain ⟨pid, rfl⟩ := gridBump_classify hb run hi hbx hbc
    simp only [Event.bump?, Option.some.injEq] at hbx; subst hbx; exact ⟨rfl, rfl⟩)]
  have key : ∀ pid : Fin 2, arrs f.history r pid = f.trace.countP
      (fun ae => decide (ae.1 = cta r pid ∧ ae.2 = .bump (gridArrive r))) := fun pid => by
    have := (trace_countP (a := cta r pid) (fun e => e = .bump (gridArrive r)) own
      (fun _ _ _ _ _ h => by cases h)).symm
    unfold arrs
    exact (List.countP_congr (fun x _ => by simp)).trans (this.trans (List.countP_congr (fun x _ => by simp)))
  rw [key 0, key 1]
  refine le_trans (countP_add_le (fun x _ hx => ?_) (fun x _ hx => ?_) (fun x _ hx => ?_)) (Nat.le_add_left _ _)
  · simp only [decide_eq_true_eq] at hx ⊢; rw [hx.2]; rfl
  · simp only [decide_eq_true_eq] at hx ⊢; rw [hx.2]; rfl
  · simp only [decide_eq_true_eq] at hx; exact absurd (hx.1.1.symm.trans hx.2.1) (by simp [cta])


/-- Every write of a CTA's delivery counter is the completion of one of its gets. -/
theorem plan_no_delivered_bump {P : Params W} {m : Meta W}
    (hb : m.Structural) {b : Agent} {pl : Plan} (hpl : plan P m b = some pl) {x : Emission}
    (hx : x ∈ flat pl.steps) {bb : Bump} (hbb : x.event.bump? = some bb) (r : Fin W) (pid : Fin 2) :
    bb.counter ≠ .delivered (cta r pid) := by
  cases hrole : ctaOf W b with
  | none =>
    rw [plan_lane hrole] at hpl
    obtain ⟨st, hst, hxs⟩ := mem_flat hx
    exact ((hb.sound.lanes b pl hrole hpl).2 st hst x hxs).2.1 bb hbb r pid
  | some rp =>
    obtain ⟨r', pid'⟩ := rp
    have := ctaOf_eq_some hrole; subst this
    rw [plan_cta] at hpl; cases hpl
    have hxm : x ∈ flat (ctaSteps P m r' pid') := hx
    simp only [ctaSteps, flat, List.flatMap_append, List.mem_append] at hxm
    rcases hxm with hxm | hxm
    · exact (pre_emits hb.sound (by simpa [flat] using hxm)).1.2.1 bb hbb r pid
    · rcases (main_emit (by simpa [flat] using hxm)).2 with h | ⟨c, n, mo, h, -⟩ | ⟨k, -, h⟩ <;>
        rw [h] at hbb
      · simp only [Event.bump?, Option.some.injEq] at hbb; subst hbb; simp [gridArrive, gridBar]
      · simp [Event.bump?] at hbb
      · simp [Event.bump?] at hbb

/-- With nothing pending, a CTA's delivery counter has counted all its gets. -/
theorem deliveredValue {P : Params W} {m : Meta W} {reach : ShmemReach} {w : CellWrites}
    (hb : m.Structural) {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f)
    (r : Fin W) (pid : Fin 2) (hp : f.pending = []) :
    inits f.history r pid ≤
      Counter.value (d2Launch P m reach w).initialCount f.trace (.delivered (cta r pid)) := by
  have inv := plan_inv (plan_ok P m hb.sound) run
  have own : ∀ o ∈ f.history, ∀ b x, o = .issued b x → x.actor = b := fun o ho b x hox => by
    subst hox; exact inv.owner _ ho b rfl
  have adds : ∀ x ∈ f.trace, ∀ b, x.2.bump? = some b → b.counter = .delivered (cta r pid) →
      b.op = .add ∧ b.amount = 1 := by
    intro x hx b hbx hbc
    obtain ⟨i, hi⟩ := mem_trace hx
    obtain ⟨o, ho, hoe⟩ := Option.bind_eq_some_iff.mp hi
    cases o with
    | segment => simp [Occurrence.event?] at hoe
    | delivered a t s =>
      simp only [Occurrence.event?, Option.some.injEq] at hoe; subst hoe
      obtain ⟨r', pid', k, x', -, -, rfl, -⟩ := delivered_classify hb run ho
      simp only [Event.bump?, getT, Option.some.injEq] at hbx; subst hbx; exact ⟨rfl, rfl⟩
    | issued b' x' =>
      exfalso
      simp only [Occurrence.event?, Option.some.injEq] at hoe; subst hoe
      obtain ⟨pl, hpl, hxf⟩ := issued_mem_flat inv ho
      exact plan_no_delivered_bump hb hpl hxf hbx r pid hbc
  rw [value_countP adds]
  have hci := (VeriTile.Bench.AllToAllVdev2DOffset.FixedPart.CountInv.run run) (cta r pid)
  rw [hp] at hci
  simp only [List.countP_nil, Nat.add_zero] at hci
  have hinit : inits f.history r pid =
      f.trace.countP (fun ae => decide (ae.1 = cta r pid ∧ ∃ t, ae.2 = .initiate t)) :=
    (trace_countP (a := cta r pid) (fun e => ∃ t, e = .initiate t) own (fun _ _ _ _ _ ⟨_, h⟩ => by cases h)).symm
  rw [hinit, ← hci]
  refine le_trans (countP_le_filterMap (f := Occurrence.event?) (fun o ho hd => ?_)) (Nat.le_add_left _ _)
  simp only [decide_eq_true_eq] at hd
  obtain ⟨t, st, rfl⟩ := hd
  obtain ⟨i, hi, hoi⟩ := List.getElem_of_mem ho
  have hδ : f.history[i]? = some (.delivered (cta r pid) t st) := by rw [List.getElem?_eq_getElem hi, hoi]
  obtain ⟨r', pid', k, x, ha, -, rfl, -⟩ := delivered_classify hb run hδ
  refine ⟨_, rfl, ?_⟩
  simp [Event.bump?, getT, ha]

/-! ## 15. Where a CTA can be -/

/-- The component is done: every extra agent has returned, and CTA 0 of each rank has made its
first grid arrival. -/
theorem notInComp {P : Params W} {m : Meta W} {l : Launch Nat} {s : Config Nat}
    (inv : Inv (plan P m) l s) (hd : CompDone m s) (r : Fin W) (pid : Fin 2) : ¬ InComponent m s (cta r pid) := by
  rintro (h | ⟨r', he, hm⟩)
  · simp at h
  · have := congrArg (ctaOf W) he
    simp only [ctaOf_cta, Option.some.injEq, Prod.mk.injEq] at this
    obtain ⟨rfl, rfl⟩ := this
    have h2 := hd.2 r
    have hc := inv.cursor (cta r 0)
    cases hpc : s.pc (cta r 0) with
    | none => rw [hpc] at hm; exact hm
    | some cur =>
      rw [hpc] at hm hc
      cases cur with
      | ready k =>
        obtain ⟨pl, hpl, -, hpe⟩ := hc
        rw [plan_cta] at hpl; cases hpl
        have hle : (progEmits s.history (cta r 0)).length ≤ (flat (m.cta0 r)).length := by
          rw [hpe]
          simp only [pre, if_true, List.take_append_of_le_length hm]
          exact ((List.take_prefix _ _).flatMap Step.emits).length_le
        omega
      | waiting => omega

/-- **Where a CTA can be.** Outside the component, a CTA has returned (after both grid
arrivals), can step, or waits at one of its three waits, which is then unsatisfied. -/
theorem cta_cases {P : Params W} {m : Meta W} {reach : ShmemReach} {w : CellWrites}
    (hb : m.Structural) {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f)
    (hd : CompDone m f) (r : Fin W) (pid : Fin 2) :
    (f.pc (cta r pid) = none ∧ 2 ≤ arrs f.history r pid) ∨
    (∃ u, step (d2Launch P m reach w) f (.agent (cta r pid)) u) ∨
    (1 ≤ arrs f.history r pid ∧
      Counter.value (d2Launch P m reach w).initialCount f.trace (gridBar r) < 2) ∨
    ((P.tasks r pid).length ≤ inits f.history r pid ∧
      Counter.value (d2Launch P m reach w).initialCount f.trace (.delivered (cta r pid)) <
        (P.tasks r pid).length) ∨
    (2 ≤ arrs f.history r pid ∧
      Counter.value (d2Launch P m reach w).initialCount f.trace (gridBar r) < 4) := by
  have inv := plan_inv (plan_ok P m hb.sound) run
  have hnc := notInComp inv hd r pid
  have hpre0 : (flat (pre m r pid)).countP (fun x => decide (x.event = .bump (gridArrive r))) = 0 := by
    rw [List.countP_eq_zero]; intro x hx he
    simp only [decide_eq_true_eq] at he
    exact (pre_emits hb.sound hx).1.1 r (.inl (by rw [he]; rfl))
  have hpreI : (flat (pre m r pid)).countP (fun x => decide (∃ t, x.event = .initiate t)) = 0 := by
    rw [List.countP_eq_zero]; intro x hx he
    simp only [decide_eq_true_eq] at he
    obtain ⟨t, ht⟩ := he; exact (pre_emits hb.sound hx).2 t ht
  have hflat : flat (ctaSteps P m r pid) = flat (pre m r pid) ++ flat (mainSteps P r pid (first m r pid)) := by
    simp [ctaSteps, flat]
  obtain ⟨c1, c2, c3, c4⟩ := main_counts P r pid (first m r pid)
  have hc := inv.cursor (cta r pid)
  cases hpc : f.pc (cta r pid) with
  | none =>
    rw [hpc] at hc
    rcases hc with ⟨hnone, -⟩ | ⟨pl, hpl, hpe⟩
    · rw [plan_cta] at hnone; cases hnone
    · rw [plan_cta] at hpl; cases hpl
      refine .inl ⟨rfl, ?_⟩
      have : (flat (ctaSteps P m r pid)).countP (fun x => decide (x.event = .bump (gridArrive r))) = 2 := by
        rw [hflat, List.countP_append, hpre0, c3]
      unfold arrs; rw [hpe]; exact this.ge
  | some cur =>
    cases cur with
    | ready k =>
      refine .inr (.inl ?_)
      by_contra hns
      exact fixed_not_faulty hb run r pid hnc ⟨_, hpc, hns, trivial⟩
    | waiting h t cont =>
      rw [hpc] at hc
      obtain ⟨pl, k, st, hpl, hget, rfl, rfl, rfl, hpref⟩ := hc
      rw [plan_cta] at hpl; cases hpl
      have hk : (pre m r pid).length ≤ k := by
        by_contra hlt
        by_cases h0 : pid = 0
        · subst h0
          have hlt' : k ≤ (m.cta0 r).length := by simp only [pre, if_true] at hlt; omega
          have hle : (progEmits f.history (cta r 0)).length ≤ (flat (m.cta0 r)).length := by
            rw [hpref]
            simp only [pre, if_true, List.take_append_of_le_length hlt']
            exact ((List.take_prefix _ _).flatMap Step.emits).length_le
          have := hd.2 r; omega
        · simp [pre, h0] at hlt
      dsimp only at hget
      rw [List.getElem?_append_right hk] at hget
      obtain ⟨htail, -⟩ := mainSteps_group P r pid _ (List.mem_of_getElem? hget)
      have hE : (flat (mainSteps P r pid (first m r pid)))[k - (pre m r pid).length]? = some st.head := by
        rw [main_flat, List.getElem?_map, hget]; rfl
      have hft : flat ((mainSteps P r pid (first m r pid)).take (k - (pre m r pid).length)) =
          (flat (mainSteps P r pid (first m r pid))).take (k - (pre m r pid).length) := by
        rw [main_flat, flat_singletons (fun s hs => (mainSteps_group P r pid _ (List.mem_of_mem_take hs)).1),
          List.map_take]
      have hpe : progEmits f.history (cta r pid) =
          flat (pre m r pid) ++ (flat (mainSteps P r pid (first m r pid))).take (k - (pre m r pid).length) := by
        rw [hpref, ← hft]
        show flat ((pre m r pid ++ mainSteps P r pid (first m r pid)).take k) = _
        rw [List.take_append, List.take_of_length_le hk]
        simp [flat, List.flatMap_append]
      rw [htail] at hpc
      have hwait : ∀ (c : Counter) (n : Nat) (mo : Mode), (∀ p, c ≠ .word p) →
          st.head = emitE (cta r pid) (.wait c .ge n mo) →
          n ≤ Counter.value (d2Launch P m reach w).initialCount f.trace c →
          ∃ u, step (d2Launch P m reach w) f (.agent (cta r pid)) u := by
        intro c n mo hc hh hv
        rw [hh] at hpc
        have hacc : (Event.wait c .ge n mo).accesses = [] := by
          cases c with
          | word p => exact absurd rfl (hc p)
          | _ => rfl
        have hread : f.toMachine.count? (d2Launch P m reach w).initialCount c =
            some (Counter.value (d2Launch P m reach w).initialCount f.trace c) := by
          cases c with
          | word p => exact absurd rfl (hc p)
          | _ => rfl
        exact step_single hpc rfl (by intro _ _ _ h; simp [emitE, hacc] at h)
          (by intro _ _ _ h; simp [emitE, hacc] at h)
          (noFence_of (fun b hb' => by simp [emitE] at hb'))
          (.wait _ c .ge n mo _ hread hv)
      rcases main_cases P r pid (first m r pid) hE with ⟨hh, -⟩ | ⟨hh, hj⟩ | ⟨t, hh⟩ | ⟨hh, hj⟩ | ⟨hh, hj⟩
      · refine .inr (.inl ?_)
        rw [hh] at hpc
        exact step_single hpc rfl
          (by intro _ _ _ hm; simp [emitE, Event.accesses, Bump.accesses, gridArrive, gridBar] at hm)
          (by intro _ _ _ hm; simp [emitE, Event.accesses, Bump.accesses, gridArrive, gridBar] at hm)
          (noFence_of (fun b hb' => by
            simp only [emitE, Event.bump.injEq] at hb'; subst hb'
            exact ⟨fun p => by simp [gridArrive, gridBar], fun n o h => by simp [gridArrive] at h⟩))
          (.bump _ _ (Counter.value (d2Launch P m reach w).initialCount f.trace (gridBar r)) (fun _ => rfl))
      · by_cases hv : 2 ≤ Counter.value (d2Launch P m reach w).initialCount f.trace (gridBar r)
        · exact .inr (.inl (hwait _ _ _ (fun p => by simp [gridBar]) hh hv))
        · refine .inr (.inr (.inl ⟨?_, by omega⟩))
          unfold arrs; rw [hpe, List.countP_append, hpre0, hj, c1]
      · refine .inr (.inl ?_)
        rw [hh] at hpc
        exact step_single hpc rfl (by intro _ _ _ hm; simp [emitE, Event.accesses, getT] at hm)
          (by intro _ _ _ hm; simp [emitE, Event.accesses, getT] at hm)
          (noFence_of (fun b hb' => by simp [emitE] at hb'))
          (.initiate _ _ (by simp [getT]))
      · by_cases hv : (P.tasks r pid).length ≤
            Counter.value (d2Launch P m reach w).initialCount f.trace (.delivered (cta r pid))
        · exact .inr (.inl (hwait _ _ _ (fun p => by simp) hh hv))
        · refine .inr (.inr (.inr (.inl ⟨?_, by omega⟩)))
          unfold inits; rw [hpe, List.countP_append, hpreI, hj, c4, Nat.zero_add]
      · by_cases hv : 4 ≤ Counter.value (d2Launch P m reach w).initialCount f.trace (gridBar r)
        · exact .inr (.inl (hwait _ _ _ (fun p => by simp [gridBar]) hh hv))
        · refine or_last ⟨?_, by omega⟩
          unfold arrs; rw [hpe, List.countP_append, hpre0, hj, c2]

/-- **No deadlock.** A reachable configuration in which the component is done and that is not
complete has a step. -/
theorem exists_step {P : Params W} {m : Meta W} {reach : ShmemReach} {w : CellWrites}
    (hb : m.Structural) {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f)
    (hd : CompDone m f) (hnc : ¬ Complete f) :
    ∃ c u, step (d2Launch P m reach w) f c u := by
  by_cases hp : f.pending = []
  · have : ∃ (r : Fin W) (pid : Fin 2), f.pc (cta r pid) ≠ none := by
      by_contra hall
      push Not at hall
      apply hnc
      refine ⟨fun a => ?_, by simp [hp]⟩
      cases hrole : ctaOf W a with
      | none => exact hd.1 a hrole
      | some rp => obtain ⟨r, pid⟩ := rp; rw [ctaOf_eq_some hrole]; exact hall r pid
    obtain ⟨r, pid, hact⟩ := this
    by_contra hns
    have nostep : ∀ pid', ¬ ∃ u, step (d2Launch P m reach w) f (.agent (cta r pid')) u :=
      fun pid' ⟨u, hu⟩ => hns ⟨_, u, hu⟩
    have hq : ∀ pid' : Fin 2, ¬ ((P.tasks r pid').length ≤ inits f.history r pid' ∧
        Counter.value (d2Launch P m reach w).initialCount f.trace (.delivered (cta r pid')) <
          (P.tasks r pid').length) := fun pid' ⟨h1, h2⟩ => by
      have := deliveredValue hb run r pid' hp; omega
    have hg := gridValue hb run r
    have k0 := cta_cases hb run hd r 0
    have k1 := cta_cases hb run hd r 1
    fin_cases pid <;>
      rcases k0 with ⟨hn0, a0⟩ | hs0 | ⟨a0, v0⟩ | hq0 | ⟨a0, v0⟩ <;>
      rcases k1 with ⟨hn1, a1⟩ | hs1 | ⟨a1, v1⟩ | hq1 | ⟨a1, v1⟩ <;>
      first
      | omega
      | exact nostep 0 hs0
      | exact nostep 1 hs1
      | exact hq 0 hq0
      | exact hq 1 hq1
      | exact hact hn0
      | exact hact hn1
  · obtain ⟨o, ho⟩ := List.exists_mem_of_ne_nil _ hp
    obtain ⟨u, hu⟩ := deliver_enabled hb run ho
    exact ⟨_, u, hu⟩


/-! ## 16. Termination and completion -/

/-- The number of half-steps a CTA's program has. -/
def bnd (P : Params W) (m : Meta W) (r : Fin W) (pid : Fin 2) : Nat := 2 * (flat (ctaSteps P m r pid)).length + 2

/-- How far a CTA's program has got, in half-steps. -/
def pos (P : Params W) (m : Meta W) (s : Config Nat) (r : Fin W) (pid : Fin 2) : Nat :=
  match s.pc (cta r pid) with
  | none => bnd P m r pid
  | some (.ready _) => 2 * (progEmits s.history (cta r pid)).length
  | some (.waiting ..) => 2 * (progEmits s.history (cta r pid)).length + 1

/-- The termination measure: the CTAs' remaining half-steps (weighted) plus the pending gets. -/
def meas (P : Params W) (m : Meta W) (s : Config Nat) : Nat :=
  3 * (∑ rp : Fin W × Fin 2, (bnd P m rp.1 rp.2 - pos P m s rp.1 rp.2)) + s.pending.length

/-- A running CTA has at least one half-step left. -/
theorem pos_lt {P : Params W} {m : Meta W} {l : Launch Nat} {s : Config Nat} (inv : Inv (plan P m) l s)
    (r : Fin W) (pid : Fin 2) (h : s.pc (cta r pid) ≠ none) : pos P m s r pid + 2 ≤ bnd P m r pid := by
  have hc := inv.cursor (cta r pid)
  unfold pos bnd
  cases hpc : s.pc (cta r pid) with
  | none => exact absurd hpc h
  | some cur =>
    rw [hpc] at hc
    cases cur with
    | ready k =>
      obtain ⟨pl, hpl, -, hpe⟩ := hc
      rw [plan_cta] at hpl; cases hpl
      have : (progEmits s.history (cta r pid)).length ≤ (flat (ctaSteps P m r pid)).length := by
        rw [hpe]; exact ((List.take_prefix _ _).flatMap Step.emits).length_le
      dsimp only; omega
    | waiting =>
      obtain ⟨pl, k, st, hpl, hget, -, -, -, hpe⟩ := hc
      rw [plan_cta] at hpl; cases hpl
      replace hpe : progEmits s.history (cta r pid) = flat ((ctaSteps P m r pid).take k) := hpe
      have h1 : flat ((ctaSteps P m r pid).take (k + 1)) = flat ((ctaSteps P m r pid).take k) ++ st.emits := by
        rw [List.take_add_one]; simp only at hget; rw [hget]; simp [flat]
      have h2 : (flat ((ctaSteps P m r pid).take (k + 1))).length ≤ (flat (ctaSteps P m r pid)).length :=
        ((List.take_prefix _ _).flatMap Step.emits).length_le
      rw [h1] at h2
      have : (progEmits s.history (cta r pid)).length + 1 ≤ (flat (ctaSteps P m r pid)).length := by
        rw [hpe]; simp only [List.length_append, Step.emits, List.length_cons] at h2; omega
      dsimp only; omega

theorem pos_le {P : Params W} {m : Meta W} {l : Launch Nat} {s : Config Nat} (inv : Inv (plan P m) l s)
    (r : Fin W) (pid : Fin 2) : pos P m s r pid ≤ bnd P m r pid := by
  by_cases h : s.pc (cta r pid) = none
  · unfold pos; rw [h]
  · have := pos_lt inv r pid h; omega

/-- A single CTA advancing by `L` accounts for at least `L` units of
decrease in the total remaining work, regardless of the rank count. -/
private theorem sum_remaining {f u b : Fin W → Fin 2 → Nat} (hm : ∀ r pid, f r pid ≤ u r pid)
    (hb : ∀ r pid, u r pid ≤ b r pid) {r0 : Fin W} {pid0 : Fin 2} {L : Nat}
    (ha : f r0 pid0 + L ≤ u r0 pid0) :
    (∑ rp : Fin W × Fin 2, (b rp.1 rp.2 - u rp.1 rp.2)) + L ≤
    (∑ rp : Fin W × Fin 2, (b rp.1 rp.2 - f rp.1 rp.2)) := by
  have decr : (∑ rp : Fin W × Fin 2, (b rp.1 rp.2 - u rp.1 rp.2 +
        if rp = (r0, pid0) then L else 0)) ≤
      ∑ rp : Fin W × Fin 2, (b rp.1 rp.2 - f rp.1 rp.2) := by
    apply Finset.sum_le_sum
    rintro ⟨r, pid⟩ _
    simp only [Prod.mk.injEq]
    split
    · rename_i h
      rcases h with ⟨rfl, rfl⟩
      have := hb r pid
      omega
    · have := hm r pid; omega
  simpa [Finset.sum_add_distrib] using decr

/-- **Every step shrinks the measure** once the component is done, and keeps it done. -/
theorem step_measure {P : Params W} {m : Meta W} {reach : ShmemReach} {w : CellWrites}
    (hb : m.Structural) {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f)
    (hd : CompDone m f) {c : Choice} {u : Config Nat} (mv : step (d2Launch P m reach w) f c u) :
    meas P m u < meas P m f ∧ CompDone m u := by
  have inv := plan_inv (plan_ok P m hb.sound) run
  have inv' := plan_inv (plan_ok P m hb.sound) (run_snoc run mv)
  have isCta : ∀ a, f.pc a ≠ none → ∃ (r : Fin W) (pid : Fin 2), a = cta r pid := by
    intro a ha
    cases hrole : ctaOf W a with
    | none => exact absurd (hd.1 a hrole) ha
    | some rp => exact ⟨rp.1, rp.2, ctaOf_eq_some hrole⟩
  have ne_of : ∀ {r : Fin W} {pid : Fin 2} {r0 : Fin W} {pid0 : Fin 2}, ¬ (r = r0 ∧ pid = pid0) → cta r pid ≠ cta r0 pid0 :=
    fun hne h => hne (by have := congrArg (ctaOf W) h; simpa using this)
  -- one CTA advances by `L` half-steps, the others stay, and at most `L` gets start
  have acct : ∀ (L r0 pid0 : Nat) (r0' : Fin W) (pid0' : Fin 2), (∀ r pid, pos P m f r pid ≤ pos P m u r pid) →
      pos P m f r0' pid0' + L ≤ pos P m u r0' pid0' → u.pending.length ≤ f.pending.length + L →
      0 < L → meas P m u < meas P m f := by
    intro L _ _ r0 pid0 hmono hadv hpend hL
    have := sum_remaining (f := pos P m f) (u := pos P m u) (b := bnd P m) hmono (fun r pid => pos_le inv' r pid) hadv
    unfold meas; omega
  rcases step_shape mv with ⟨a, pc, atPC, hpe, hpend, hpcu⟩ | ⟨a, h, t, k, values, atPC, hpe, hpend, hpcu⟩ |
    ⟨hpe, hpend, hpcu⟩
  · obtain ⟨r0, pid0, rfl⟩ := isCta a (by rw [atPC]; simp)
    have same : ∀ r pid, ¬ (r = r0 ∧ pid = pid0) → pos P m u r pid = pos P m f r pid := by
      intro r pid hne
      unfold pos; rw [hpcu, Function.update_of_ne (ne_of hne), hpe]
    have adv : pos P m f r0 pid0 + 1 ≤ pos P m u r0 pid0 := by
      have hlt := pos_lt inv r0 pid0 (by rw [atPC]; simp)
      unfold pos at hlt ⊢
      rw [atPC] at hlt ⊢
      rw [hpcu, Function.update_self, hpe]
      dsimp only at hlt ⊢
      cases ((d2Launch P m reach w).program (cta r0 pid0)).next pc f.mem with
      | finish => simp only [Next.cursor]; omega
      | emitGroup h t k => simp only [Next.cursor]; omega
    refine ⟨acct 1 0 0 r0 pid0 (fun r pid => ?_) adv (by rw [hpend]; omega) one_pos, fun b hb' => ?_,
      fun r => ?_⟩
    · by_cases he : r = r0 ∧ pid = pid0
      · obtain ⟨rfl, rfl⟩ := he; omega
      · rw [same r pid he]
    · have hne : b ≠ cta r0 pid0 := by rintro rfl; simp at hb'
      rw [hpcu, Function.update_of_ne hne]; exact hd.1 b hb'
    · rw [hpe]; exact hd.2 r
  · obtain ⟨r0, pid0, rfl⟩ := isCta a (by rw [atPC]; simp)
    have same : ∀ r pid, ¬ (r = r0 ∧ pid = pid0) → pos P m u r pid = pos P m f r pid := by
      intro r pid hne
      unfold pos
      rw [hpcu, Function.update_of_ne (ne_of hne), hpe, if_neg (Ne.symm (ne_of hne)), List.append_nil]
    have adv : pos P m f r0 pid0 + (h :: t).length ≤ pos P m u r0 pid0 := by
      unfold pos
      rw [atPC, hpcu, Function.update_self, hpe, if_pos rfl]
      simp only [List.length_append, List.length_cons]
      omega
    refine ⟨acct (h :: t).length 0 0 r0 pid0 (fun r pid => ?_) adv hpend (by simp), fun b hb' => ?_,
      fun r => ?_⟩
    · by_cases he : r = r0 ∧ pid = pid0
      · obtain ⟨rfl, rfl⟩ := he; omega
      · rw [same r pid he]
    · have hne : b ≠ cta r0 pid0 := by rintro rfl; simp at hb'
      rw [hpcu, Function.update_of_ne hne]; exact hd.1 b hb'
    · have := hd.2 r
      rw [hpe, List.length_append]; omega
  · have same : ∀ r pid, pos P m u r pid = pos P m f r pid := by
      intro r pid; unfold pos; rw [hpcu, hpe]
    refine ⟨?_, fun b hb' => by rw [hpcu]; exact hd.1 b hb', fun r => by rw [hpe]; exact hd.2 r⟩
    unfold meas
    simp only [same]
    omega

/-- **Completion of the fixed part.** From every reachable configuration in which the component
is done, some continuation completes. -/
theorem fixed_completes {P : Params W} {m : Meta W} {reach : ShmemReach} {w : CellWrites}
    (hb : m.Structural) {init : DistState} :
    ∀ {sched : Schedule} {f : Config Nat},
      Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f → CompDone m f →
      ∃ rest g, Run (d2Launch P m reach w) f rest g ∧ Complete g := by
  suffices H : ∀ n, ∀ {sched : Schedule} {f : Config Nat}, meas P m f ≤ n →
      Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f → CompDone m f →
      ∃ rest g, Run (d2Launch P m reach w) f rest g ∧ Complete g by
    intro sched f run hd; exact H _ le_rfl run hd
  intro n
  induction n with
  | zero =>
    intro sched f hle run hd
    by_cases hc : Complete f
    · exact ⟨[], f, .nil _, hc⟩
    · obtain ⟨c, u, hu⟩ := exists_step hb run hd hc
      have := (step_measure hb run hd hu).1; omega
  | succ n ih =>
    intro sched f hle run hd
    by_cases hc : Complete f
    · exact ⟨[], f, .nil _, hc⟩
    · obtain ⟨c, u, hu⟩ := exists_step hb run hd hc
      obtain ⟨hlt, hdu⟩ := step_measure hb run hd hu
      obtain ⟨rest, g, hr, hg⟩ := ih (by omega) (run_snoc run hu) hdu
      exact ⟨c :: rest, g, .cons hu hr, hg⟩

/-- **`d2_canComplete`.** For every component with `Meta.Behaves`, every reachable prefix of
the D2 launch from a `D2Pre` state can be completed. -/
theorem d2_canComplete {P : Params W} {m : Meta W} {reach : ShmemReach} {w : CellWrites}
    (hb : m.Behaves P reach w) (init : DistState) (hpre : D2Pre P init) :
    CanCompleteFromEveryPrefix (d2Launch P m reach w) init := by
  intro sched f run
  obtain ⟨rest, g, hr, hg⟩ := hb.progress init hpre sched f run
  obtain ⟨rest', g', hr', hc⟩ := fixed_completes hb.toStructural (run_append run hr) hg
  exact ⟨rest ++ rest', g', run_append hr hr', hc⟩

/-- **`d2_completes`.** For every component with `Meta.Behaves`, the D2 launch completes from
every `D2Pre` state, on a race-free run. -/
theorem d2_completes {P : Params W} {m : Meta W} {reach : ShmemReach} {w : CellWrites}
    (hb : m.Behaves P reach w) (init : DistState) (hpre : D2Pre P init) :
    Completes (d2Launch P m reach w) init := by
  obtain ⟨rest, g, hr, hc⟩ := d2_canComplete hb init hpre [] _ (.nil _)
  exact ⟨rest, g, hr, hc, d2_drf hb init hpre rest g hr⟩

#axiomsClean main_flat
/--
info: Trust assumptions used by main_flat:
  none
-/
#guard_msgs in
#print_trust_assumptions main_flat
#axiomsClean main_cases
/--
info: Trust assumptions used by main_cases:
  none
-/
#guard_msgs in
#print_trust_assumptions main_cases
#axiomsClean main_counts
/--
info: Trust assumptions used by main_counts:
  none
-/
#guard_msgs in
#print_trust_assumptions main_counts
#axiomsClean gridValue
/--
info: Trust assumptions used by gridValue:
  none
-/
#guard_msgs in
#print_trust_assumptions gridValue
#axiomsClean plan_no_delivered_bump
/--
info: Trust assumptions used by plan_no_delivered_bump:
  none
-/
#guard_msgs in
#print_trust_assumptions plan_no_delivered_bump
#axiomsClean deliveredValue
/--
info: Trust assumptions used by deliveredValue:
  none
-/
#guard_msgs in
#print_trust_assumptions deliveredValue
#axiomsClean notInComp
/--
info: Trust assumptions used by notInComp:
  none
-/
#guard_msgs in
#print_trust_assumptions notInComp
#axiomsClean cta_cases
/--
info: Trust assumptions used by cta_cases:
  none
-/
#guard_msgs in
#print_trust_assumptions cta_cases
#axiomsClean exists_step
/--
info: Trust assumptions used by exists_step:
  none
-/
#guard_msgs in
#print_trust_assumptions exists_step
#axiomsClean pos_lt
/--
info: Trust assumptions used by pos_lt:
  none
-/
#guard_msgs in
#print_trust_assumptions pos_lt
#axiomsClean pos_le
/--
info: Trust assumptions used by pos_le:
  none
-/
#guard_msgs in
#print_trust_assumptions pos_le
#axiomsClean sum_remaining
/--
info: Trust assumptions used by sum_remaining:
  none
-/
#guard_msgs in
#print_trust_assumptions sum_remaining
#axiomsClean step_measure
/--
info: Trust assumptions used by step_measure:
  none
-/
#guard_msgs in
#print_trust_assumptions step_measure
#axiomsClean fixed_completes
/--
info: Trust assumptions used by fixed_completes:
  none
-/
#guard_msgs in
#print_trust_assumptions fixed_completes
#axiomsClean d2_canComplete
/--
info: Trust assumptions used by d2_canComplete:
  none
-/
#guard_msgs in
#print_trust_assumptions d2_canComplete
#axiomsClean d2_completes
/--
info: Trust assumptions used by d2_completes:
  none
-/
#guard_msgs in
#print_trust_assumptions d2_completes

end VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.FixedPart
