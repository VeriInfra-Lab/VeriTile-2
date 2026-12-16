import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.Symbolic.PerThreadModel
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.Symbolic.FixedPartRace

/-! Per-thread component occurrence classification and metadata write confinement. -/
namespace VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.PerThreadModel
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.RegionHandoff
open PlanLaunch OffsetLayout Symbolic.LaunchModel Symbolic.FixedPart Symbolic.Collapsed
attribute [local instance] Classical.propDecidable
variable {W : Nat}

variable {T : Nat} {hT : W ≤ T} {P : Params W} {reach : ShmemReach} {w : CellWrites}

/-- Component occurrences of `perThreadComp`: either a CTA 0 component segment (`idleSeg` or
`scanSeg`) or CTA 0 handoff emission, or a thread segment (`idleSeg` or `exchThreadSeg`) or
thread emission. -/
theorem perThread_compOcc_cases {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    {i : Nat} {o : Occurrence} (hi : f.history[i]? = some o) (hc : CompOcc W f.history i) :
    (∃ r : Fin W,
      (∃ σ, o = .segment (cta r 0) ((idleSeg (cta r 0)).reads σ) ((idleSeg (cta r 0)).writes σ)) ∨
      (∃ σ, o = .segment (cta r 0) ((scanSeg P r).reads σ) ((scanSeg P r).writes σ)) ∨
      (∃ x ∈ flat (perThreadCta0 T r), o = .issued (cta r 0) x)) ∨
    (∃ r : Fin W, ∃ t : Fin T,
      (∃ σ, o = .segment (thr r t.val) ((idleSeg (thr r t.val)).reads σ) ((idleSeg (thr r t.val)).writes σ)) ∨
      (∃ σ, o = .segment (thr r t.val) ((exchThreadSeg T P r t.val).reads σ) ((exchThreadSeg T P r t.val).writes σ)) ∨
      (∃ x ∈ flat (threadSteps T P r t.val), o = .issued (thr r t.val) x)) := by
  have hs := perThread_sound T hT P
  have inv := plan_inv (plan_ok P (perThreadComp T hT P) hs) run
  obtain ⟨o', ho', hown⟩ := hc
  rw [hi] at ho'; cases ho'
  have far : ∀ r : Fin W, (∀ j ≤ i, ¬ FirstArrival f.history r j) → ∀ n, n ≤ i + 1 →
      (progEmits (f.history.take n) (cta r 0)).length ≤ 6 := by
    intro r hno n hn
    by_contra hlt
    obtain ⟨j, hj, hfa⟩ := first_of_long hs run (r := r) (n := n)
      (by rw [flat_perThread_pre_len]; omega)
    exact hno j (by omega) hfa
  cases o with
  | segment a R wr =>
    obtain ⟨pl, pc, σ, hpl, hpc, hpref, hR, hW⟩ :=
      segInv_run (plan_ok P (perThreadComp T hT P) hs) run i a R wr hi
    rcases hown with hl | ⟨r, hra, hno⟩
    · simp only [Occurrence.owner] at hl
      cases hth : thrOf W T a with
      | none => rw [plan_other hl hth] at hpl; cases hpl
      | some rt =>
        obtain ⟨r, t⟩ := rt
        obtain rfl := thrOf_eq_some hth
        rw [plan_thr r t.isLt] at hpl; cases hpl
        right; refine ⟨r, t, ?_⟩
        subst hR; subst hW
        simp only [segAt, threadPlan]
        cases hget : (threadSteps T P r t.val)[pc]? with
        | none => exact .inl ⟨σ, rfl⟩
        | some st =>
          dsimp only
          rcases (mem_threadSteps (List.mem_of_getElem? hget)).1 with h | h <;> rw [h]
          · exact .inl ⟨σ, rfl⟩
          · exact .inr (.inl ⟨σ, rfl⟩)
    · simp only [Occurrence.owner] at hra; subst hra
      rw [plan_cta] at hpl; cases hpl
      have hle := far r hno i (by omega)
      rw [hpref] at hle
      change (flat ((ctaSteps P (perThreadComp T hT P) r 0).take pc)).length ≤ 6 at hle
      have hpc6 : pc ≤ 6 := by
        by_contra hgt
        have := flat_take_mono (ctaSteps P (perThreadComp T hT P) r 0) (a := 7) (b := pc) (by omega)
        rw [flat_perThread_take7] at this; omega
      left; refine ⟨r, ?_⟩
      subst hR; subst hW
      rcases Nat.lt_or_eq_of_le hpc6 with hlt | rfl
      · have hlt' : pc < (pre (perThreadComp T hT P) r 0).length := by
          simp [pre, perThreadComp, len_perThreadCta0]; exact hlt
        have hget : (pre (perThreadComp T hT P) r 0 ++ mainSteps P r 0 (first (perThreadComp T hT P) r 0))[pc]? =
            (pre (perThreadComp T hT P) r 0)[pc]? := List.getElem?_append_left hlt'
        obtain ⟨st, hst⟩ : ∃ st, (pre (perThreadComp T hT P) r 0)[pc]? = some st :=
          ⟨_, List.getElem?_eq_getElem hlt'⟩
        have hmem : st ∈ perThreadCta0 T r := by simpa [pre, perThreadComp] using List.mem_of_getElem? hst
        have hseg : st.seg = idleSeg (cta r 0) := by
          simp only [perThreadCta0, List.mem_cons, List.not_mem_nil, or_false] at hmem
          rcases hmem with rfl | rfl | rfl | rfl | rfl | rfl <;> rfl
        exact .inl ⟨σ, by simp [segAt, hget, hst, hseg]⟩
      · right; left
        have hlen : (pre (perThreadComp T hT P) r 0).length = 6 := rfl
        have hget : (pre (perThreadComp T hT P) r 0 ++ mainSteps P r 0 (first (perThreadComp T hT P) r 0))[6]? =
            (mainSteps P r 0 (first (perThreadComp T hT P) r 0))[0]? := by
          rw [List.getElem?_append_right (by omega), hlen]
        exact ⟨σ, by simp only [segAt, hget]; simp [mainSteps, first, perThreadComp]⟩
  | issued b x =>
    have hxb := owner_issued inv hi
    rcases hown with hl | ⟨r, hra, hno⟩
    · simp only [Occurrence.owner] at hl; rw [hxb] at hl
      obtain ⟨pl, hpl, hxf⟩ := issued_mem_flat inv hi
      cases hth : thrOf W T b with
      | none => rw [plan_other hl hth] at hpl; cases hpl
      | some rt =>
        obtain ⟨r, t⟩ := rt
        obtain rfl := thrOf_eq_some hth
        rw [plan_thr r t.isLt] at hpl; cases hpl
        exact .inr ⟨r, t, .inr (.inr ⟨x, hxf, rfl⟩)⟩
    · simp only [Occurrence.owner] at hra; rw [hxb] at hra; subst hra
      have hat := issued_at inv (plan_cta P (perThreadComp T hT P) r 0) hi
      have hle := far r hno (i + 1) le_rfl
      rw [progEmits_issued hi, List.length_append, List.length_singleton] at hle
      left; refine ⟨r, .inr (.inr ⟨x, ?_, rfl⟩)⟩
      have hflat : flat (ctaSteps P (perThreadComp T hT P) r 0) =
          flat (pre (perThreadComp T hT P) r 0) ++
          flat (mainSteps P r 0 (first (perThreadComp T hT P) r 0)) := by simp [ctaSteps, flat]
      rw [hflat, List.getElem?_append_left (by rw [flat_perThread_pre_len]; omega)] at hat
      simpa [pre, perThreadComp] using List.mem_of_getElem? hat
  | delivered a tr st =>
    obtain ⟨hlt, hev⟩ := (VeriTile.Bench.AllToAllVdev2DOffset.FixedPart.StartInv.run run).deliv i a tr st hi
    obtain ⟨o2, ho2, he2⟩ := Option.bind_eq_some_iff.mp hev
    cases o2 with
    | segment => simp [Occurrence.event?] at he2
    | delivered => simp [Occurrence.event?] at he2
    | issued b x =>
      simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at he2
      have hxb := owner_issued inv ho2
      have hba : b = a := hxb.symm.trans he2.1
      subst hba
      rcases hown with hl | ⟨r, hra, hno⟩
      · simp only [Occurrence.owner] at hl
        obtain ⟨pl, hpl, hxf⟩ := issued_mem_flat inv ho2
        obtain ⟨stp, hstp, hxst⟩ : ∃ stp ∈ pl.steps, x ∈ stp.emits := by simpa [flat] using hxf
        rw [plan_lane hl] at hpl
        exact absurd he2.2 ((perThread_structural T hT P).lanesNoTransfer b pl hl hpl stp hstp x hxst tr)
      · simp only [Occurrence.owner] at hra; subst hra
        have hat := issued_at inv (plan_cta P (perThreadComp T hT P) r 0) ho2
        have h2 := initiate_after_wait hs hat he2.2
        have hle := far r hno (st + 1) (by omega)
        rw [progEmits_issued ho2, List.length_append, List.length_singleton] at hle
        rw [flat_perThread_pre_len] at h2
        omega

/-- Every component write lands in `MetaCell`. -/
theorem perThread_writesIn {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    (i : Nat) (o : Occurrence) (p : Addr) (k : AccessKind) (mo : Mode)
    (hi : f.history[i]? = some o) (hc : CompOcc W f.history i)
    (hacc : o.access p k mo) (hk : k.writes = Bool.true) : MetaCell W p := by
  rcases perThread_compOcc_cases run hi hc with
    ⟨r, ⟨σ, rfl⟩ | ⟨σ, rfl⟩ | ⟨x, hx, rfl⟩⟩ |
    ⟨r, t, ⟨σ, rfl⟩ | ⟨σ, rfl⟩ | ⟨x, hx, rfl⟩⟩
  · cases k <;> cases mo <;> simp [Occurrence.access, idleSeg] at hacc
  · have hw : p ∈ scanW P r := by
      cases k <;> cases mo <;> simp [Occurrence.access, AccessKind.writes, scanSeg, calcSeg] at hacc hk ⊢
      exact hacc
    obtain ⟨idx, -, rfl⟩ := hw
    exact .inl ⟨r.val, r.isLt, rfl, by simp [localOffCell]⟩
  · simp only [Occurrence.access] at hacc
    simp only [flat_perThreadCta0, List.mem_cons, List.not_mem_nil, or_false] at hx
    rcases hx with rfl | rfl | rfl | rfl | rfl | rfl <;>
      simp [emitE, ctaEntry, ctaExit, Event.accesses, Bump.accesses, SignalOp.kind] at hacc <;>
      obtain ⟨rfl, rfl, rfl⟩ := hacc <;>
      simp only [AccessKind.writes, Bool.false_eq_true] at hk
    all_goals exact metaCell_entW r
  · cases k <;> cases mo <;> simp [Occurrence.access, idleSeg] at hacc
  · have hw : p ∈ exWThread T P r t.val := by
      cases k <;> cases mo <;>
        simp [Occurrence.access, AccessKind.writes, exchThreadSeg, copySegThread] at hacc hk ⊢
      exact hacc
    obtain ⟨idx, hidx, -, rfl | rfl⟩ := hw <;>
      exact .inl ⟨_, (P.route.ex_bounds r.isLt hidx).1, rfl, by simp [outSplitsCell, srcOffCell]⟩
  · simp only [Occurrence.access] at hacc
    obtain ⟨st, hst, hxst⟩ : ∃ st ∈ threadSteps T P r t.val, x ∈ st.emits := by simpa [flat] using hx
    obtain ⟨-, hgrp⟩ := mem_threadSteps hst
    simp only [Step.emits, List.mem_cons] at hxst
    rcases hgrp with (⟨_, h1, h2⟩ | ⟨h1, h2⟩ | ⟨ht, h1, h2⟩) | (⟨ht, h1, h2⟩ | ⟨h1, h2⟩ | ⟨_, h1, h2⟩) <;>
      rw [h1, h2] at hxst
    · simp only [List.not_mem_nil, or_false] at hxst; subst hxst
      simp [emitE, threadEntry, Event.accesses] at hacc
      obtain ⟨rfl, rfl, rfl⟩ := hacc; simp [AccessKind.writes] at hk
    · simp only [List.not_mem_nil, or_false] at hxst; subst hxst
      simp [emitE, threadExit, Event.accesses, Bump.accesses, SignalOp.kind] at hacc
      obtain ⟨rfl, rfl, rfl⟩ := hacc; exact metaCell_extW r
    · rcases hxst with rfl | hxst
      · simp [pubE_thr, emitE, Event.accesses] at hacc
        obtain ⟨rfl, rfl, rfl⟩ := hacc; simp [AccessKind.writes] at hk
      · simp only [List.mem_singleton] at hxst; subst hxst
        simp [pubS_thr, emitE, Event.accesses, Bump.accesses, SignalOp.kind] at hacc
        obtain ⟨rfl, rfl, rfl⟩ := hacc; exact metaCell_flag ⟨t.val, ht⟩ r
    · rcases hxst with rfl | hxst
      · simp [conE_thr, emitE, Event.accesses] at hacc
        obtain ⟨rfl, rfl, rfl⟩ := hacc; simp [AccessKind.writes] at hk
      · simp only [List.mem_singleton] at hxst; subst hxst
        simp [conS_thr, emitE, Event.accesses, Bump.accesses, SignalOp.kind] at hacc
        obtain ⟨rfl, rfl, rfl⟩ := hacc; exact metaCell_flag r ⟨t.val, ht⟩
    · simp only [List.not_mem_nil, or_false] at hxst; subst hxst
      simp [ctaBarBump, emitE, Event.accesses, Bump.accesses, ctaBar] at hacc
    · simp only [List.not_mem_nil, or_false] at hxst; subst hxst
      simp [ctaBarWait, emitE, Event.accesses, ctaBar] at hacc

#axiomsClean perThread_compOcc_cases
/--
info: Trust assumptions used by perThread_compOcc_cases:
  none
-/
#guard_msgs in
#print_trust_assumptions perThread_compOcc_cases
#axiomsClean perThread_writesIn
/--
info: Trust assumptions used by perThread_writesIn:
  none
-/
#guard_msgs in
#print_trust_assumptions perThread_writesIn

end VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.PerThreadModel
