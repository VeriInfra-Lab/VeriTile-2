import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.Symbolic.PerThreadBehavesState
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.Symbolic.FixedPart

/-! D2 per-thread fault freedom and classification of blocked calls. -/
namespace VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.PerThreadBehaves
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.RegionHandoff
open PlanLaunch OffsetLayout Symbolic.LaunchModel Symbolic.FixedPart Symbolic.Collapsed Symbolic.PerThreadModel
attribute [local instance] Classical.propDecidable
variable {W : Nat}

open private noFence_nonShmem step_single_pt waitNonWord_fires_or_blocked from bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.PerThreadBehaves

/-! ## 5. `perThread_noFault` -/

section noFault
variable {T : Nat} {hT : W ≤ T} {P : Params W} {reach : ShmemReach} {w : CellWrites}

theorem pt_thr_seg_steps {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    {r : Fin W} {t : Fin T} {k : Nat} (hpc : f.pc (thr r t.val) = some (.ready k)) :
    ∃ next, step (d2Launch P (perThreadComp T hT P) reach w) f (.agent (thr r t.val)) next := by
  have hseg : ((d2Launch P (perThreadComp T hT P) reach w).program (thr r t.val)).segment k =
      idleSeg (thr r t.val) ∨
      ((d2Launch P (perThreadComp T hT P) reach w).program (thr r t.val)).segment k =
      exchThreadSeg T P r t.val := by
    rw [seg_eq, plan_thr r t.isLt]; dsimp only [threadPlan]
    cases hget : (threadSteps T P r t.val)[k]? with
    | none => exact .inl rfl
    | some st => exact (mem_threadSteps (List.mem_of_getElem? hget)).1
  rcases hseg with h | h
  · exact ⟨_, step.segment hpc h.symm rfl (fun p hp => by simp [idleSeg] at hp) rfl⟩
  · refine ⟨_, step.segment hpc h.symm rfl (fun p hp => ?_) rfl⟩
    simp only [exchThreadSeg, copySegThread, Set.mem_union, Set.mem_image] at hp
    rcases hp with ⟨q, -, rfl⟩ | hq
    · refine ⟨⟨accessible_global _ _, .inl rfl⟩, not_inFlight (perThread_structural T hT P) run ?_⟩
      simp only [exSrc]; split <;> simp
    · obtain ⟨idx, -, -, rfl | rfl⟩ := hq
      · exact ⟨⟨accessible_global _ _, .inr rfl⟩,
          not_inFlight (perThread_structural T hT P) run (by simp [outSplitsCell])⟩
      · exact ⟨⟨accessible_global _ _, .inr rfl⟩,
          not_inFlight (perThread_structural T hT P) run (by simp [srcOffCell])⟩

theorem pt_cta0_seg_steps {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    {r : Fin W} {k : Nat} (hk : k ≤ 6) (hpc : f.pc (cta r 0) = some (.ready k)) :
    ∃ next, step (d2Launch P (perThreadComp T hT P) reach w) f (.agent (cta r 0)) next := by
  have hseg : ((d2Launch P (perThreadComp T hT P) reach w).program (cta r 0)).segment k =
      idleSeg (cta r 0) ∨
      ((d2Launch P (perThreadComp T hT P) reach w).program (cta r 0)).segment k = scanSeg P r := by
    rw [seg_eq, plan_cta]; dsimp only
    rcases Nat.lt_or_eq_of_le hk with hlt | rfl
    · have hlt' : k < (pre (perThreadComp T hT P) r 0).length := hlt
      rw [List.getElem?_append_left hlt']
      obtain ⟨st, hst⟩ : ∃ st, (pre (perThreadComp T hT P) r 0)[k]? = some st :=
        ⟨_, List.getElem?_eq_getElem hlt'⟩
      rw [hst]; dsimp only
      have hmem : st ∈ perThreadCta0 T r := by simpa [pre, perThreadComp] using List.mem_of_getElem? hst
      simp only [perThreadCta0, List.mem_cons, List.not_mem_nil, or_false] at hmem
      rcases hmem with rfl | rfl | rfl | rfl | rfl | rfl <;> exact .inl rfl
    · have hlen6 : (pre (perThreadComp T hT P) r 0).length = 6 := rfl
      rw [List.getElem?_append_right (by omega), hlen6, Nat.sub_self]
      right; simp [mainSteps, first, perThreadComp]
  rcases hseg with h | h
  · exact ⟨_, step.segment hpc h.symm rfl (fun p hp => by simp [idleSeg] at hp) rfl⟩
  · refine ⟨_, step.segment hpc h.symm rfl (fun p hp => ?_) rfl⟩
    simp only [scanSeg, calcSeg, Set.mem_union, scanR, scanW, Set.mem_setOf_eq] at hp
    rcases hp with ⟨j, -, rfl⟩ | ⟨j, -, rfl⟩
    · exact ⟨⟨accessible_global _ _, .inl rfl⟩,
        not_inFlight (perThread_structural T hT P) run (by simp [outSplitsCell])⟩
    · exact ⟨⟨accessible_global _ _, .inl rfl⟩,
        not_inFlight (perThread_structural T hT P) run (by simp [localOffCell])⟩

/-- **`noFault`** for `perThreadComp`. -/
theorem perThread_noFault {init : DistState} (hpre : D2Pre P init) {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    (a : Agent) (hc : InComponent (perThreadComp T hT P) f a) :
    ¬ FaultyAt (d2Launch P (perThreadComp T hT P) reach w) f a := by
  have inv := plan_inv (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P)) run
  have si := stateInv_run hpre run
  have hflag : ∀ (b : Agent) (d s : Fin W), AccessibleAt (d2Launch P (perThreadComp T hT P) reach w).symm b (flag d s) ∧
      ¬ InFlight f.trace (flag d s) := fun b d s =>
    ⟨⟨accessible_global _ _, .inr rfl⟩, not_inFlight (perThread_structural T hT P) run (by simp [flag])⟩
  have hnf_ent : ∀ r : Fin W, ¬ InFlight f.trace (entW r) := fun r =>
    not_inFlight (perThread_structural T hT P) run (by simp [entW, perCta])
  have hnf_ext : ∀ r : Fin W, ¬ InFlight f.trace (extW r) := fun r =>
    not_inFlight (perThread_structural T hT P) run (by simp [extW, perCta])
  rintro ⟨cur, hpc, hns, hmatch⟩
  rcases hc with hl | ⟨r, rfl, hm⟩
  · -- thread agent (`ctaOf W a = none`)
    cases hth : thrOf W T a with
    | none =>
      have hcur := inv.cursor a; rw [hpc] at hcur
      cases cur <;> simp [plan_other hl hth] at hcur
    | some rt =>
      obtain ⟨r, t⟩ := rt
      obtain rfl := thrOf_eq_some hth
      cases cur with
      | ready k => exact hns (pt_thr_seg_steps run hpc)
      | waiting h tl cont =>
        have hcur := inv.cursor (thr r t.val); rw [hpc] at hcur
        obtain ⟨pl, idx, st, hpl, hget, rfl, rfl, rfl, -⟩ := hcur
        rw [plan_thr r t.isLt] at hpl; cases hpl
        obtain ⟨-, hgrp⟩ := mem_threadSteps (List.mem_of_getElem? hget)
        rcases hgrp with (⟨rnd, hh, ht⟩ | ⟨hh, ht⟩ | ⟨ht2, hh, ht⟩) | (⟨ht2, hh, ht⟩ | ⟨hh, ht⟩ | ⟨n, hh, ht⟩) <;>
          rw [hh, ht] at hpc hmatch
        · rcases waitWord_fires_or_blocked hpc (accessibleAt_entW_thr r t.val) (hnf_ent r) (si.entVal r) with h | h
          · exact hns h
          · exact hmatch ⟨by simp [emitE, within_refl], h⟩
        · exact hns (bumpWord_fires hpc (accessibleAt_extW_thr r t.val) (hnf_ext r)
            (fun o h => by cases h) (si.extVal r))
        · rcases cas_fires_or_blocked hpc (hflag (thr r t.val) ⟨t.val, ht2⟩ r).1 (hflag (thr r t.val) ⟨t.val, ht2⟩ r).2
            (fun o h => by cases h) (si.padVal ⟨t.val, ht2⟩ r) with h | h
          · exact hns h
          · exact hmatch ⟨by simp [pubE_thr, pubS_thr, emitE, within_refl], h⟩
        · rcases cas_fires_or_blocked hpc (hflag (thr r t.val) r ⟨t.val, ht2⟩).1 (hflag (thr r t.val) r ⟨t.val, ht2⟩).2
            (fun o h => by cases h) (si.padVal r ⟨t.val, ht2⟩) with h | h
          · exact hns h
          · exact hmatch ⟨by simp [conE_thr, conS_thr, emitE, within_refl], h⟩
        · exact hns (step_single_pt hpc rfl
            (by intro _ _ _ h; simp [ctaBarBump, emitE, Event.accesses, Bump.accesses, ctaBar] at h)
            (by intro _ _ _ h; simp [ctaBarBump, emitE, Event.accesses, Bump.accesses, ctaBar] at h)
            (noFence_nonShmem fun b hb o h => by simp only [ctaBarBump, emitE, Event.bump.injEq] at hb; subst hb; cases h)
            (.bump _ _ (Counter.value (d2Launch P (perThreadComp T hT P) reach w).initialCount f.trace (ctaBar r))
              (fun _ => rfl)))
        · rcases waitNonWord_fires_or_blocked (fun p => by simp [ctaBar]) hpc with h | h
          · exact hns h
          · exact hmatch ⟨by simp [ctaBarWait, emitE, within_refl], h⟩
  · -- CTA 0 in component
    rw [hpc] at hm
    cases cur with
    | ready k => exact hns (pt_cta0_seg_steps run (by simpa [perThreadComp, len_perThreadCta0] using hm) hpc)
    | waiting h tl cont =>
      have hcur := inv.cursor (cta r 0); rw [hpc] at hcur
      obtain ⟨pl, idx, st, hpl, hget, rfl, rfl, rfl, hpref⟩ := hcur
      rw [plan_cta] at hpl; cases hpl
      simp only [perThreadComp, flat_cta0_eq, len_cta0EmList] at hm
      have hk : idx < 6 := by
        by_contra hge
        have := flat_take_mono (ctaSteps P (perThreadComp T hT P) r 0) (a := 6) (b := idx) (by omega)
        rw [flat_perThread_take6] at this
        rw [hpref] at hm
        change (flat ((ctaSteps P (perThreadComp T hT P) r 0).take idx)).length < 6 at hm
        omega
      have hst : st ∈ perThreadCta0 T r := by
        rw [List.getElem?_append_left (by simp [pre, perThreadComp, len_perThreadCta0]; exact hk)] at hget
        simpa [pre, perThreadComp] using List.mem_of_getElem? hget
      simp only [perThreadCta0, List.mem_cons, List.not_mem_nil, or_false] at hst
      rcases hst with rfl | rfl | rfl | rfl | rfl | rfl
      · exact hns (bumpWord_fires hpc (accessibleAt_entW_cta r) (hnf_ent r)
          (fun o h => by cases h) (si.entVal r))
      · rcases waitWord_fires_or_blocked hpc (accessibleAt_extW_cta r) (hnf_ext r) (si.extVal r) with h | h
        · exact hns h
        · exact hmatch ⟨by simp [ev, emitE, within_refl], h⟩
      · exact hns (bumpWord_fires hpc (accessibleAt_entW_cta r) (hnf_ent r)
          (fun o h => by cases h) (si.entVal r))
      · rcases waitWord_fires_or_blocked hpc (accessibleAt_extW_cta r) (hnf_ext r) (si.extVal r) with h | h
        · exact hns h
        · exact hmatch ⟨by simp [ev, emitE, within_refl], h⟩
      · exact hns (bumpWord_fires hpc (accessibleAt_entW_cta r) (hnf_ent r)
          (fun o h => by cases h) (si.entVal r))
      · rcases waitWord_fires_or_blocked hpc (accessibleAt_extW_cta r) (hnf_ext r) (si.extVal r) with h | h
        · exact hns h
        · exact hmatch ⟨by simp [ev, emitE, within_refl], h⟩

end noFault

/-! ## 6. `perThread_progress` -/

section progress
variable {T : Nat} {hT : W ≤ T} {P : Params W} {reach : ShmemReach} {w : CellWrites}

/-- Total barrier arrivals at `ctaBar r` across all `T` threads on rank `r`. -/
noncomputable def ctaBarSum (T : Nat) (h : History) (r : Fin W) : Nat :=
  ((List.finRange T).map (fun t => thrBarBumps h r t.val)).sum

/-- The `ctaBar r` counter value is at least `ctaBarSum T f.history r`. -/
theorem ctaBar_value_ge {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f) (r : Fin W) :
    ctaBarSum T f.history r ≤
      Counter.value (d2Launch P (perThreadComp T hT P) reach w).initialCount f.trace (ctaBar r) := by
  have inv := plan_inv (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P)) run
  have hbar : (ctaBar r).IsBarrier := trivial
  rw [value_countP (fun x hx b hb hbc => by
    obtain ⟨pre, post, hsplit⟩ := List.append_of_mem hx
    obtain ⟨members, m, -, -, -, -, hbeq, -⟩ := (inv.rosters pre x post hsplit _ hbar).1 b hb hbc
    subst hbeq; exact ⟨rfl, rfl⟩)]
  -- Each thread `t : Fin T` contributes `thrBarBumps f.history r t.val` distinct bumps in `f.trace`.
  have htr_ge : ∀ (L : List (Fin T)), L.Nodup →
      (L.map (fun t => thrBarBumps f.history r t.val)).sum ≤
        f.trace.countP (fun x => decide ((∃ t ∈ L, x.1 = thr r t.val) ∧
          x.2.bump?.map Bump.counter = some (ctaBar r))) := by
    intro L hnd
    induction L with
    | nil => simp
    | cons t0 ts ih =>
      obtain ⟨hnot, hnd'⟩ := List.nodup_cons.mp hnd
      simp only [List.map_cons, List.sum_cons]
      have h1 : thrBarBumps f.history r t0.val ≤
          f.trace.countP (fun x => decide (x.1 = thr r t0.val ∧
            x.2.bump?.map Bump.counter = some (ctaBar r))) := by
        -- Every `ctaBarBump r t0.val` in `progEmits` is an arrival at `ctaBar r` in `f.trace`.
        have hown := inv.owner
        have hdel := inv.delivered
        clear hnd hnd' ih hnot inv run
        unfold thrBarBumps Machine.trace progEmits
        generalize f.history = hist at hown hdel ⊢
        induction hist with
        | nil => simp
        | cons o os ihh =>
          specialize ihh (fun o' ho' => hown o' (List.mem_cons_of_mem _ ho'))
            (fun o' ho' => hdel o' (List.mem_cons_of_mem _ ho'))
          cases o with
          | segment => simpa [Occurrence.event?] using ihh
          | delivered =>
            simp only [List.filterMap_cons, Occurrence.event?, List.countP_cons]
            split
            · exact le_trans ihh (Nat.le_succ _)
            · exact ihh
          | issued prog e =>
            have heq := hown _ List.mem_cons_self prog rfl
            by_cases hp : prog = thr r t0.val
            · subst hp
              simp only [List.filterMap_cons, Occurrence.event?, ↓reduceIte, List.countP_cons]
              by_cases hb : e = ctaBarBump r t0.val
              · subst hb
                simp only [ctaBarBump, emitE, Event.bump?, Option.map_some, and_self,
                  decide_true, ↓reduceIte]
                exact Nat.add_le_add_right ihh 1
              · simp only [hb, decide_false, Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
                split
                · exact le_trans ihh (Nat.le_succ _)
                · exact ihh
            · simp only [List.filterMap_cons, Occurrence.event?, hp, ↓reduceIte, List.countP_cons]
              change e.actor = prog at heq
              rw [heq]
              simp only [hp, false_and, decide_false, Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
              exact ihh
      have hdisj : ∀ (tr : Trace),
          tr.countP (fun x => decide (x.1 = thr r t0.val ∧ x.2.bump?.map Bump.counter = some (ctaBar r))) +
          tr.countP (fun x => decide ((∃ t ∈ ts, x.1 = thr r t.val) ∧ x.2.bump?.map Bump.counter = some (ctaBar r))) =
          tr.countP (fun x => decide ((∃ t ∈ t0 :: ts, x.1 = thr r t.val) ∧ x.2.bump?.map Bump.counter = some (ctaBar r))) := by
        intro tr
        induction tr with
        | nil => simp
        | cons x xs ixt =>
          simp only [List.countP_cons]
          by_cases hc : x.2.bump?.map Bump.counter = some (ctaBar r)
          · by_cases h0 : x.1 = thr r t0.val
            · have hnts : ¬ ∃ t ∈ ts, x.1 = thr r t.val := by
                rintro ⟨t, ht, hxt⟩; rw [h0] at hxt
                exact hnot (Fin.ext (thr_inj.mp hxt).2 ▸ ht)
              have hin : ∃ t ∈ t0 :: ts, x.1 = thr r t.val := ⟨t0, List.mem_cons_self .., h0⟩
              have e1 : decide (x.1 = thr r t0.val ∧ x.2.bump?.map Bump.counter = some (ctaBar r)) = Bool.true :=
                decide_eq_true ⟨h0, hc⟩
              have e2 : decide ((∃ t ∈ ts, x.1 = thr r t.val) ∧ x.2.bump?.map Bump.counter = some (ctaBar r)) = Bool.false :=
                decide_eq_false (fun h => hnts h.1)
              have e3 : decide ((∃ t ∈ t0 :: ts, x.1 = thr r t.val) ∧ x.2.bump?.map Bump.counter = some (ctaBar r)) = Bool.true :=
                decide_eq_true ⟨hin, hc⟩
              rw [e1, e2, e3]; simp only [↓reduceIte, Bool.false_eq_true, Nat.add_zero]
              rw [← ixt]; omega
            · by_cases hts : ∃ t ∈ ts, x.1 = thr r t.val
              · obtain ⟨t, ht, hxt⟩ := hts
                have hin : ∃ t ∈ t0 :: ts, x.1 = thr r t.val := ⟨t, List.mem_cons_of_mem _ ht, hxt⟩
                have hts' : ∃ t ∈ ts, x.1 = thr r t.val := ⟨t, ht, hxt⟩
                have e1 : decide (x.1 = thr r t0.val ∧ x.2.bump?.map Bump.counter = some (ctaBar r)) = Bool.false :=
                  decide_eq_false (fun h => h0 h.1)
                have e2 : decide ((∃ t ∈ ts, x.1 = thr r t.val) ∧ x.2.bump?.map Bump.counter = some (ctaBar r)) = Bool.true :=
                  decide_eq_true ⟨hts', hc⟩
                have e3 : decide ((∃ t ∈ t0 :: ts, x.1 = thr r t.val) ∧ x.2.bump?.map Bump.counter = some (ctaBar r)) = Bool.true :=
                  decide_eq_true ⟨hin, hc⟩
                rw [e1, e2, e3]; simp only [↓reduceIte, Bool.false_eq_true, Nat.add_zero]
                rw [← ixt]; omega
              · have hnin : ¬ ∃ t ∈ t0 :: ts, x.1 = thr r t.val := by
                  rintro ⟨t, ht, hxt⟩; rcases List.mem_cons.mp ht with rfl | ht'
                  · exact h0 hxt
                  · exact hts ⟨t, ht', hxt⟩
                simp only [hc, h0, hts, hnin, false_and, decide_false, Bool.false_eq_true, ↓reduceIte,
                  Nat.add_zero]
                exact ixt
          · simp only [hc, and_false, decide_false, Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
            exact ixt
      have h2 := ih hnd'
      have h3 := hdisj f.trace
      omega
  have hall := htr_ge (List.finRange T) (List.nodup_finRange T)
  have hmono := List.countP_mono_left (l := f.trace)
    (p := fun x => decide ((∃ t ∈ List.finRange T, x.1 = thr r t.val) ∧
      x.2.bump?.map Bump.counter = some (ctaBar r)))
    (q := fun x => decide (x.2.bump?.map Bump.counter = some (ctaBar r)))
    (fun x _ hx => by simp only [decide_eq_true_eq] at hx ⊢; exact hx.2)
  unfold ctaBarSum; omega

/-- If `cta r 0` has `< 7` emissions and cannot step, it must be blocked at `ctaExit k T` with
`extCount < k * T` and `entCount = k`. -/
theorem pt_cta0_blocked {init : DistState} (hpre : D2Pre P init) {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    (r : Fin W) (hlen : (progEmits f.history (cta r 0)).length ≤ 6)
    (hns : ¬ ∃ u, step (d2Launch P (perThreadComp T hT P) reach w) f (.agent (cta r 0)) u) :
    ∃ rnd : Nat, (rnd = 1 ∨ rnd = 2 ∨ rnd = 3) ∧
      (progEmits f.history (cta r 0)).length = 2 * rnd - 1 ∧
      extCount T f.history r < rnd * T := by
  have inv := plan_inv (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P)) run
  have si := stateInv_run hpre run
  have hnf_ent : ¬ InFlight f.trace (entW r) :=
    not_inFlight (perThread_structural T hT P) run (by simp [entW, perCta])
  have hnf_ext : ¬ InFlight f.trace (extW r) :=
    not_inFlight (perThread_structural T hT P) run (by simp [extW, perCta])
  have hc := inv.cursor (cta r 0)
  cases hpc : f.pc (cta r 0) with
  | none =>
    rw [hpc] at hc
    rcases hc with ⟨h0, -⟩ | ⟨pl, hpl, hpe⟩
    · rw [plan_cta] at h0; cases h0
    · rw [plan_cta] at hpl; cases hpl; rw [hpe] at hlen
      change (flat (ctaSteps P (perThreadComp T hT P) r 0)).length ≤ 6 at hlen
      have h7 := flat_perThread_take7 (T := T) (hT := hT) (P := P) r
      have hle := ((List.take_prefix 7 (ctaSteps P (perThreadComp T hT P) r 0)).flatMap Step.emits).length_le
      simp only [flat] at h7 hle hlen; omega
  | some cur =>
    rw [hpc] at hc
    cases cur with
    | ready k =>
      obtain ⟨pl, hpl, -, hpe⟩ := hc
      rw [plan_cta] at hpl; cases hpl
      have hk : k ≤ 6 := by
        by_contra hgt
        have := flat_take_mono (ctaSteps P (perThreadComp T hT P) r 0) (a := 7) (b := k) (by omega)
        rw [flat_perThread_take7] at this
        rw [hpe] at hlen
        change (flat ((ctaSteps P (perThreadComp T hT P) r 0).take k)).length ≤ 6 at hlen
        omega
      exact absurd (pt_cta0_seg_steps run hk hpc) hns
    | waiting h tl cont =>
      obtain ⟨pl, k, st, hpl, hget, rfl, rfl, rfl, hpe⟩ := hc
      rw [plan_cta] at hpl; cases hpl
      dsimp only at hget hpe
      have hk : k ≤ 6 := by
        by_contra hgt
        have := flat_take_mono (ctaSteps P (perThreadComp T hT P) r 0) (a := 7) (b := k) (by omega)
        rw [flat_perThread_take7] at this
        rw [hpe] at hlen
        change (flat ((ctaSteps P (perThreadComp T hT P) r 0).take k)).length ≤ 6 at hlen
        omega
      rcases Nat.lt_or_eq_of_le hk with hk6 | rfl
      · interval_cases k <;>
          simp [pre, perThreadComp, perThreadCta0, mainSteps, flat, Step.emits, ev] at hget hpe <;>
          subst hget <;> rw [hpe]
        · exact absurd (bumpWord_fires hpc (accessibleAt_entW_cta r) hnf_ent (fun o h => by cases h) (si.entVal r)) hns
        · refine ⟨1, .inl rfl, rfl, ?_⟩
          by_contra hge; push Not at hge
          apply hns
          exact step_single_pt hpc rfl
            (by intro _ _ _ hm; simp [emitE, ctaExit, Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm; exact accessibleAt_extW_cta r)
            (by intro _ _ _ hm; simp [emitE, ctaExit, Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm; exact hnf_ext)
            (noFence_nonShmem fun b hb => by cases hb)
            (.wait _ _ _ _ _ _ (si.extVal r) hge)
        · exact absurd (bumpWord_fires hpc (accessibleAt_entW_cta r) hnf_ent (fun o h => by cases h) (si.entVal r)) hns
        · refine ⟨2, .inr (.inl rfl), rfl, ?_⟩
          by_contra hge; push Not at hge
          apply hns
          exact step_single_pt hpc rfl
            (by intro _ _ _ hm; simp [emitE, ctaExit, Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm; exact accessibleAt_extW_cta r)
            (by intro _ _ _ hm; simp [emitE, ctaExit, Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm; exact hnf_ext)
            (noFence_nonShmem fun b hb => by cases hb)
            (.wait _ _ _ _ _ _ (si.extVal r) hge)
        · exact absurd (bumpWord_fires hpc (accessibleAt_entW_cta r) hnf_ent (fun o h => by cases h) (si.entVal r)) hns
        · refine ⟨3, .inr (.inr rfl), rfl, ?_⟩
          by_contra hge; push Not at hge
          apply hns
          exact step_single_pt hpc rfl
            (by intro _ _ _ hm; simp [emitE, ctaExit, Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm; exact accessibleAt_extW_cta r)
            (by intro _ _ _ hm; simp [emitE, ctaExit, Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm; exact hnf_ext)
            (noFence_nonShmem fun b hb => by cases hb)
            (.wait _ _ _ _ _ _ (si.extVal r) hge)
      · -- k = 6: first grid arrival always fires!
        simp [pre, perThreadComp, perThreadCta0, mainSteps] at hget
        subst hget
        exact absurd (step_single_pt hpc rfl
          (by intro _ _ _ hm; simp [emitE, Event.accesses, Bump.accesses, gridArrive, gridBar] at hm)
          (by intro _ _ _ hm; simp [emitE, Event.accesses, Bump.accesses, gridArrive, gridBar] at hm)
          (noFence_nonShmem fun b hb o h => by simp only [emitE, Event.bump.injEq] at hb; subst hb; cases h)
          (.bump _ _ (Counter.value (d2Launch P (perThreadComp T hT P) reach w).initialCount f.trace (gridBar r))
            (fun _ => rfl))) hns

/-- If `thr r t.val` has not returned (`pc ≠ none`) and cannot step, it is waiting at a blocked
`threadEntry`, `pubE_thr` (round 2), `conE_thr` (round 1 or 2), or `ctaBarWait` (round 1 or 2),
with its exact emission count recorded. -/
theorem pt_thr_blocked {init : DistState} (hpre : D2Pre P init) {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    (r : Fin W) (t : Fin T) (hne : f.pc (thr r t.val) ≠ none)
    (hns : ¬ ∃ u, step (d2Launch P (perThreadComp T hT P) reach w) f (.agent (thr r t.val)) u) :
    (∃ rnd : Nat, (rnd = 1 ∨ rnd = 2 ∨ rnd = 3) ∧
      entCount f.history r < rnd ∧
      (progEmits f.history (thr r t.val)).length = entPos (decide (t.val < W)) rnd) ∨
    (∃ ht : t.val < W,
      (progEmits f.history (thr r t.val)).length = 11 ∧
      thrCons f.history ⟨t.val, ht⟩ r = 0) ∨
    (∃ ht : t.val < W, ∃ m : Nat, (m = 0 ∨ m = 1) ∧
      (progEmits f.history (thr r t.val)).length = 3 + 10 * m ∧
      thrPubs f.history ⟨t.val, ht⟩ r = m) ∨
    (∃ m : Nat, (m = 1 ∨ m = 2) ∧
      ctaBarSum T f.history r < m * T ∧
      (progEmits f.history (thr r t.val)).length = barPos (decide (t.val < W)) m) := by
  have inv := plan_inv (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P)) run
  have si := stateInv_run hpre run
  have hflag : ∀ d s : Fin W, AccessibleAt (d2Launch P (perThreadComp T hT P) reach w).symm (thr r t.val) (flag d s) ∧
      ¬ InFlight f.trace (flag d s) := fun d s =>
    ⟨⟨accessible_global _ _, .inr rfl⟩, not_inFlight (perThread_structural T hT P) run (by simp [flag])⟩
  have hnf_ent : ¬ InFlight f.trace (entW r) :=
    not_inFlight (perThread_structural T hT P) run (by simp [entW, perCta])
  have hnf_ext : ¬ InFlight f.trace (extW r) :=
    not_inFlight (perThread_structural T hT P) run (by simp [extW, perCta])
  have hc := inv.cursor (thr r t.val)
  cases hpc : f.pc (thr r t.val) with
  | none => exact absurd hpc hne
  | some cur =>
    rw [hpc] at hc
    cases cur with
    | ready k => exact absurd (pt_thr_seg_steps run hpc) hns
    | waiting h tl cont =>
      obtain ⟨pl, k, st, hpl, hget, rfl, rfl, rfl, hpe⟩ := hc
      rw [plan_thr r t.isLt] at hpl; cases hpl
      dsimp only [threadPlan] at hget hpe
      have hk : k < (threadSteps T P r t.val).length := (List.getElem?_eq_some_iff.mp hget).1
      by_cases ht2 : t.val < W
      · rw [len_threadSteps, if_pos ht2] at hk
        let tf : Fin W := ⟨t.val, ht2⟩
        have hpub_eq := thrPubs_eq run r tf
        have hcon_eq := thrCons_eq run r tf
        interval_cases k <;>
          simp only [threadSteps, threadK11, threadExch, ht2, ↓reduceDIte, List.cons_append,
            List.nil_append, List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq] at hget <;>
          subst hget <;>
          (have hlen := congrArg List.length hpe;
           simp only [flat, threadSteps, threadK11, threadExch, ht2, ↓reduceDIte, List.cons_append,
             List.nil_append, List.take_zero, List.take_succ_cons, List.flatMap_nil, List.flatMap_cons,
             Step.emits, ev, List.length_nil, List.length_cons, List.append_nil] at hlen)
        · -- k = 0: threadEntry 1 (len = 0)
          left; refine ⟨1, .inl rfl, ?_, by rw [hlen]; simp [entPos, ht2]⟩
          by_contra hge; push Not at hge; apply hns
          exact step_single_pt hpc rfl
            (by intro _ _ _ hm; simp [ev, emitE, threadEntry, Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm; exact accessibleAt_entW_thr r t.val)
            (by intro _ _ _ hm; simp [ev, emitE, threadEntry, Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm; exact hnf_ent)
            (noFence_nonShmem fun b hb => by cases hb)
            (.wait _ _ _ _ _ _ (si.entVal r) hge)
        · -- k = 1: pubE_thr round 1 (always fires!)
          exfalso; apply hns
          have hp0 : thrPubs f.history r tf = 0 := by rw [hpub_eq, hlen]; rfl
          have hc0 : thrCons f.history tf r = 0 := by have := si.padLo tf r; omega
          exact cas_fires hpc (hflag tf r).1 (hflag tf r).2 (fun o h => by cases h)
            (by rw [si.padVal tf r, hp0, hc0])
        · -- k = 2: conE_thr round 1 (len = 3)
          right; right; left
          refine ⟨ht2, 0, .inl rfl, hlen, ?_⟩
          have hc0 : thrCons f.history r tf = 0 := by rw [hcon_eq, hlen]; rfl
          have hhi := si.padHi r tf; have hlo := si.padLo r tf
          by_contra hne0
          change thrPubs f.history tf r ≠ 0 at hne0
          have hp1 : thrPubs f.history tf r = 1 := by omega
          exact hns (cas_fires hpc (hflag r tf).1 (hflag r tf).2 (fun o h => by cases h)
            (by rw [si.padVal r tf, hp1, hc0]))
        · -- k = 3: ctaBarBump round 1
          exfalso; apply hns
          exact step_single_pt hpc rfl
            (by intro _ _ _ hm; simp [ev, ctaBarBump, emitE, Event.accesses, Bump.accesses, ctaBar] at hm)
            (by intro _ _ _ hm; simp [ev, ctaBarBump, emitE, Event.accesses, Bump.accesses, ctaBar] at hm)
            (noFence_nonShmem fun b hb o h => by simp only [ev, ctaBarBump, emitE, Event.bump.injEq] at hb; subst hb; cases h)
            (.bump _ _ (Counter.value (d2Launch P (perThreadComp T hT P) reach w).initialCount f.trace (ctaBar r)) (fun _ => rfl))
        · -- k = 4: ctaBarWait round 1 (len = 6)
          right; right; right
          refine ⟨1, .inl rfl, ?_, by rw [hlen]; simp [barPos, ht2]⟩
          by_contra hge; push Not at hge; apply hns
          have hcv := le_trans hge (ctaBar_value_ge run r)
          exact step_single_pt hpc rfl
            (by intro _ _ _ hm; simp [ev, ctaBarWait, emitE, Event.accesses, ctaBar] at hm)
            (by intro _ _ _ hm; simp [ev, ctaBarWait, emitE, Event.accesses, ctaBar] at hm)
            (noFence_nonShmem fun b hb => by cases hb)
            (.wait _ _ _ _ _ _ rfl hcv)
        · -- k = 5: threadExit round 1
          exfalso; apply hns
          exact bumpWord_fires hpc (accessibleAt_extW_thr r t.val) hnf_ext (fun o h => by cases h) (si.extVal r)
        · -- k = 6: threadEntry 2 (len = 8)
          left; refine ⟨2, .inr (.inl rfl), ?_, by rw [hlen]; simp [entPos, ht2]⟩
          by_contra hge; push Not at hge; apply hns
          exact step_single_pt hpc rfl
            (by intro _ _ _ hm; simp [ev, emitE, threadEntry, Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm; exact accessibleAt_entW_thr r t.val)
            (by intro _ _ _ hm; simp [ev, emitE, threadEntry, Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm; exact hnf_ent)
            (noFence_nonShmem fun b hb => by cases hb)
            (.wait _ _ _ _ _ _ (si.entVal r) hge)
        · -- k = 7: threadExit round 2
          exfalso; apply hns
          exact bumpWord_fires hpc (accessibleAt_extW_thr r t.val) hnf_ext (fun o h => by cases h) (si.extVal r)
        · -- k = 8: threadEntry 3 (len = 10)
          left; refine ⟨3, .inr (.inr rfl), ?_, by rw [hlen]; simp [entPos, ht2]⟩
          by_contra hge; push Not at hge; apply hns
          exact step_single_pt hpc rfl
            (by intro _ _ _ hm; simp [ev, emitE, threadEntry, Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm; exact accessibleAt_entW_thr r t.val)
            (by intro _ _ _ hm; simp [ev, emitE, threadEntry, Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm; exact hnf_ent)
            (noFence_nonShmem fun b hb => by cases hb)
            (.wait _ _ _ _ _ _ (si.entVal r) hge)
        · -- k = 9: pubE_thr round 2 (len = 11)
          right; left
          have hp1 : thrPubs f.history r tf = 1 := by rw [hpub_eq, hlen]; rfl
          refine ⟨ht2, hlen, ?_⟩
          have hlo := si.padLo tf r
          by_contra hne0
          change thrCons f.history tf r ≠ 0 at hne0
          have hc1 : thrCons f.history tf r = 1 := by omega
          exact hns (cas_fires hpc (hflag tf r).1 (hflag tf r).2 (fun o h => by cases h)
            (by rw [si.padVal tf r, hp1, hc1]))
        · -- k = 10: conE_thr round 2 (len = 13)
          right; right; left
          have hc1 : thrCons f.history r tf = 1 := by rw [hcon_eq, hlen]; rfl
          refine ⟨ht2, 1, .inr rfl, hlen, ?_⟩
          have hhi := si.padHi r tf; have hlo := si.padLo r tf
          by_contra hne1
          change thrPubs f.history tf r ≠ 1 at hne1
          have hp2 : thrPubs f.history tf r = 2 := by omega
          exact hns (cas_fires hpc (hflag r tf).1 (hflag r tf).2 (fun o h => by cases h)
            (by rw [si.padVal r tf, hp2, hc1]))
        · -- k = 11: ctaBarBump round 2
          exfalso; apply hns
          exact step_single_pt hpc rfl
            (by intro _ _ _ hm; simp [ev, ctaBarBump, emitE, Event.accesses, Bump.accesses, ctaBar] at hm)
            (by intro _ _ _ hm; simp [ev, ctaBarBump, emitE, Event.accesses, Bump.accesses, ctaBar] at hm)
            (noFence_nonShmem fun b hb o h => by simp only [ev, ctaBarBump, emitE, Event.bump.injEq] at hb; subst hb; cases h)
            (.bump _ _ (Counter.value (d2Launch P (perThreadComp T hT P) reach w).initialCount f.trace (ctaBar r)) (fun _ => rfl))
        · -- k = 12: ctaBarWait round 2 (len = 16)
          right; right; right
          refine ⟨2, .inr rfl, ?_, by rw [hlen]; simp [barPos, ht2]⟩
          by_contra hge; push Not at hge; apply hns
          have hcv := le_trans hge (ctaBar_value_ge run r)
          exact step_single_pt hpc rfl
            (by intro _ _ _ hm; simp [ev, ctaBarWait, emitE, Event.accesses, ctaBar] at hm)
            (by intro _ _ _ hm; simp [ev, ctaBarWait, emitE, Event.accesses, ctaBar] at hm)
            (noFence_nonShmem fun b hb => by cases hb)
            (.wait _ _ _ _ _ _ rfl hcv)
        · -- k = 13: threadExit round 3
          exfalso; apply hns
          exact bumpWord_fires hpc (accessibleAt_extW_thr r t.val) hnf_ext (fun o h => by cases h) (si.extVal r)
      · -- ¬ t.val < W
        rw [len_threadSteps, if_neg ht2] at hk
        interval_cases k <;>
          simp only [threadSteps, threadK11, threadExch, ht2, ↓reduceDIte, List.cons_append,
            List.nil_append, List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq] at hget <;>
          subst hget <;>
          (have hlen := congrArg List.length hpe;
           simp only [flat, threadSteps, threadK11, threadExch, ht2, ↓reduceDIte, List.cons_append,
             List.nil_append, List.take_zero, List.take_succ_cons, List.flatMap_nil, List.flatMap_cons,
             Step.emits, ev, List.length_nil, List.length_cons, List.append_nil] at hlen)
        · -- k = 0: threadEntry 1 (len = 0)
          left; refine ⟨1, .inl rfl, ?_, by rw [hlen]; simp [entPos, ht2]⟩
          by_contra hge; push Not at hge; apply hns
          exact step_single_pt hpc rfl
            (by intro _ _ _ hm; simp [ev, emitE, threadEntry, Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm; exact accessibleAt_entW_thr r t.val)
            (by intro _ _ _ hm; simp [ev, emitE, threadEntry, Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm; exact hnf_ent)
            (noFence_nonShmem fun b hb => by cases hb)
            (.wait _ _ _ _ _ _ (si.entVal r) hge)
        · -- k = 1: ctaBarBump round 1
          exfalso; apply hns
          exact step_single_pt hpc rfl
            (by intro _ _ _ hm; simp [ev, ctaBarBump, emitE, Event.accesses, Bump.accesses, ctaBar] at hm)
            (by intro _ _ _ hm; simp [ev, ctaBarBump, emitE, Event.accesses, Bump.accesses, ctaBar] at hm)
            (noFence_nonShmem fun b hb o h => by simp only [ev, ctaBarBump, emitE, Event.bump.injEq] at hb; subst hb; cases h)
            (.bump _ _ (Counter.value (d2Launch P (perThreadComp T hT P) reach w).initialCount f.trace (ctaBar r)) (fun _ => rfl))
        · -- k = 2: ctaBarWait round 1 (len = 2)
          right; right; right
          refine ⟨1, .inl rfl, ?_, by rw [hlen]; simp [barPos, ht2]⟩
          by_contra hge; push Not at hge; apply hns
          have hcv := le_trans hge (ctaBar_value_ge run r)
          exact step_single_pt hpc rfl
            (by intro _ _ _ hm; simp [ev, ctaBarWait, emitE, Event.accesses, ctaBar] at hm)
            (by intro _ _ _ hm; simp [ev, ctaBarWait, emitE, Event.accesses, ctaBar] at hm)
            (noFence_nonShmem fun b hb => by cases hb)
            (.wait _ _ _ _ _ _ rfl hcv)
        · -- k = 3: threadExit round 1
          exfalso; apply hns
          exact bumpWord_fires hpc (accessibleAt_extW_thr r t.val) hnf_ext (fun o h => by cases h) (si.extVal r)
        · -- k = 4: threadEntry 2 (len = 4)
          left; refine ⟨2, .inr (.inl rfl), ?_, by rw [hlen]; simp [entPos, ht2]⟩
          by_contra hge; push Not at hge; apply hns
          exact step_single_pt hpc rfl
            (by intro _ _ _ hm; simp [ev, emitE, threadEntry, Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm; exact accessibleAt_entW_thr r t.val)
            (by intro _ _ _ hm; simp [ev, emitE, threadEntry, Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm; exact hnf_ent)
            (noFence_nonShmem fun b hb => by cases hb)
            (.wait _ _ _ _ _ _ (si.entVal r) hge)
        · -- k = 5: threadExit round 2
          exfalso; apply hns
          exact bumpWord_fires hpc (accessibleAt_extW_thr r t.val) hnf_ext (fun o h => by cases h) (si.extVal r)
        · -- k = 6: threadEntry 3 (len = 6)
          left; refine ⟨3, .inr (.inr rfl), ?_, by rw [hlen]; simp [entPos, ht2]⟩
          by_contra hge; push Not at hge; apply hns
          exact step_single_pt hpc rfl
            (by intro _ _ _ hm; simp [ev, emitE, threadEntry, Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm; exact accessibleAt_entW_thr r t.val)
            (by intro _ _ _ hm; simp [ev, emitE, threadEntry, Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm; exact hnf_ent)
            (noFence_nonShmem fun b hb => by cases hb)
            (.wait _ _ _ _ _ _ (si.entVal r) hge)
        · -- k = 7: ctaBarBump round 2
          exfalso; apply hns
          exact step_single_pt hpc rfl
            (by intro _ _ _ hm; simp [ev, ctaBarBump, emitE, Event.accesses, Bump.accesses, ctaBar] at hm)
            (by intro _ _ _ hm; simp [ev, ctaBarBump, emitE, Event.accesses, Bump.accesses, ctaBar] at hm)
            (noFence_nonShmem fun b hb o h => by simp only [ev, ctaBarBump, emitE, Event.bump.injEq] at hb; subst hb; cases h)
            (.bump _ _ (Counter.value (d2Launch P (perThreadComp T hT P) reach w).initialCount f.trace (ctaBar r)) (fun _ => rfl))
        · -- k = 8: ctaBarWait round 2 (len = 8)
          right; right; right
          refine ⟨2, .inr rfl, ?_, by rw [hlen]; simp [barPos, ht2]⟩
          by_contra hge; push Not at hge; apply hns
          have hcv := le_trans hge (ctaBar_value_ge run r)
          exact step_single_pt hpc rfl
            (by intro _ _ _ hm; simp [ev, ctaBarWait, emitE, Event.accesses, ctaBar] at hm)
            (by intro _ _ _ hm; simp [ev, ctaBarWait, emitE, Event.accesses, ctaBar] at hm)
            (noFence_nonShmem fun b hb => by cases hb)
            (.wait _ _ _ _ _ _ rfl hcv)
        · -- k = 9: threadExit round 3
          exfalso; apply hns
          exact bumpWord_fires hpc (accessibleAt_extW_thr r t.val) hnf_ext (fun o h => by cases h) (si.extVal r)

end progress

#axiomsClean pt_thr_seg_steps
/--
info: Trust assumptions used by pt_thr_seg_steps:
  none
-/
#guard_msgs in
#print_trust_assumptions pt_thr_seg_steps
#axiomsClean pt_cta0_seg_steps
/--
info: Trust assumptions used by pt_cta0_seg_steps:
  none
-/
#guard_msgs in
#print_trust_assumptions pt_cta0_seg_steps
#axiomsClean perThread_noFault
/--
info: Trust assumptions used by perThread_noFault:
  none
-/
#guard_msgs in
#print_trust_assumptions perThread_noFault
#axiomsClean ctaBar_value_ge
/--
info: Trust assumptions used by ctaBar_value_ge:
  none
-/
#guard_msgs in
#print_trust_assumptions ctaBar_value_ge
#axiomsClean pt_cta0_blocked
/--
info: Trust assumptions used by pt_cta0_blocked:
  none
-/
#guard_msgs in
#print_trust_assumptions pt_cta0_blocked
#axiomsClean pt_thr_blocked
/--
info: Trust assumptions used by pt_thr_blocked:
  none
-/
#guard_msgs in
#print_trust_assumptions pt_thr_blocked

end VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.PerThreadBehaves
