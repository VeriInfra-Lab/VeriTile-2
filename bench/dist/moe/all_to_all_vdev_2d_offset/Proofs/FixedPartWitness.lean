import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.FixedPart

/-! # D2 (#184), step 3b: a witness for `Meta.Behaves`

The fixed part's theorems (`d2_noFault`, `d2_drf`, `d2_completes`) assume `Meta.Behaves`. This
module shows that the assumption is satisfiable, so those theorems are not vacuous: the empty
component `Meta.skip` (no metadata phase and no extra agents) meets `Meta.Behaves` for every
`P`, `reach` and `w` (`skip_behaves`), `D2Pre` is satisfiable (`d2Pre_sat`), and so the skip launch
completes race-free from some initial state that meets `D2Pre` (`skip_completes`), with both grid
waits and the quiet firing. `Meta.skip` is not D2: it leaves out the SIMT-region metadata
exchange, so this is a satisfiability check of the obligations, not a D2 result.

From the review of #1503 (the reviewer's probe, committed as found).
-/

namespace VeriTile.Bench.AllToAllVdev2DOffset.FixedPartWitness
open VeriTile.Dist VeriTile.Triton PlanLaunch OffsetLayout LaunchModel FixedPart
attribute [local instance] Classical.propDecidable

variable {P : Params} {reach : ShmemReach} {w : CellWrites}

theorem skip_inv {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P Meta.skip reach w) ((d2Launch P Meta.skip reach w).initial init) sched f) :
    Inv (plan P Meta.skip) (d2Launch P Meta.skip reach w) f :=
  plan_inv (plan_ok P Meta.skip skip_sound) run

theorem skip_lane {a : Agent} (h : ctaOf a = none) : plan P Meta.skip a = none := by
  rw [plan_lane h]; rfl

theorem skip_flat0 (r : Fin 2) :
    (flat (ctaSteps P Meta.skip r 0))[0]? = some (emitE (cta r 0) (.bump (gridArrive r))) := by
  have := (flat_base P Meta.skip r 0).1
  simpa [pre, Meta.skip, flat] using this

/-- If CTA 0 of rank `r` has issued anything before `n`, its first grid arrival is before `n`. -/
theorem skip_issued_first {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P Meta.skip reach w) ((d2Launch P Meta.skip reach w).initial init) sched f)
    {r : Fin 2} {n : Nat} (hne : progEmits (f.history.take n) (cta r 0) ≠ []) :
    ∃ j < n, FirstArrival f.history r j := by
  have inv := skip_inv run
  have hp : progEmits (f.history.take n) (cta r 0) <+: flat (ctaSteps P Meta.skip r 0) :=
    (progEmits_take_prefix _ _ _).trans (progEmits_prefix_flat inv (plan_cta P Meta.skip r 0))
  have hlen : 0 < (progEmits (f.history.take n) (cta r 0)).length := List.length_pos_of_ne_nil hne
  obtain ⟨w0, hw0, hw0e⟩ := issued_of_lt (h := f.history) (a := cta r 0) (i := n) hlen
  have h0 := skip_flat0 (P := P) r
  rw [List.getElem?_eq_some_iff] at h0
  obtain ⟨hl0, he'⟩ := h0
  have hx : (progEmits (f.history.take n) (cta r 0))[0] = emitE (cta r 0) (.bump (gridArrive r)) := by
    rw [hp.getElem hlen]; exact he'
  rw [hx] at hw0e
  have hQ : ∃ j, (f.history[j]? >>= Occurrence.event?) = some (cta r 0, .bump (gridArrive r)) :=
    ⟨w0, by simp [hw0e, Occurrence.event?, emitE]⟩
  refine ⟨Nat.find hQ, lt_of_le_of_lt (Nat.find_min' hQ (by simp [hw0e, Occurrence.event?, emitE])) hw0,
    Nat.find_spec hQ, fun i hi => Nat.find_min hQ hi⟩

/-- `Meta.skip` has no accessing component occurrence. -/
theorem skip_noComp {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P Meta.skip reach w) ((d2Launch P Meta.skip reach w).initial init) sched f)
    {i : Nat} {o : Occurrence} (hi : f.history[i]? = some o) (hc : CompOcc f.history i)
    {p : Addr} {k : AccessKind} {mo : Mode} (hacc : o.access p k mo) : False := by
  have inv := skip_inv run
  obtain ⟨o', ho', hown⟩ := hc
  rw [hi] at ho'; cases ho'
  have key : ∀ r : Fin 2, (∀ j ≤ i, ¬ FirstArrival f.history r j) →
      ∀ j ≤ i, ∀ x, f.history[j]? = some (.issued (cta r 0) x) → False := by
    intro r hno j hj x hx
    have hne : progEmits (f.history.take (j + 1)) (cta r 0) ≠ [] := by
      rw [progEmits_issued hx]; simp
    obtain ⟨j', hj', hfa⟩ := skip_issued_first run hne
    exact hno j' (by omega) hfa
  cases o with
  | segment a R W =>
    obtain ⟨pl, pc, σ, hpl, -, hpref, hR, hW⟩ :=
      segInv_run (plan_ok P Meta.skip skip_sound) run i a R W hi
    rcases hown with hl | ⟨r, hra, hno⟩
    · simp only [Occurrence.owner] at hl; rw [skip_lane hl] at hpl; cases hpl
    · simp only [Occurrence.owner] at hra; subst hra
      rw [plan_cta] at hpl; cases hpl
      by_cases hpc : pc = 0
      · subst hpc
        have hs : segAt ⟨pre Meta.skip r 0 ++ mainSteps P r 0 (first Meta.skip r 0), writeback P r 0⟩ 0 =
            idleSeg (cta r 0) := by
          simp [segAt, pre, first, Meta.skip, mainSteps]
        rw [hs] at hR hW
        subst hR; subst hW
        cases k <;> cases mo <;> simp [Occurrence.access, idleSeg] at hacc
      · have hne : progEmits (f.history.take i) (cta r 0) ≠ [] := by
          rw [hpref]
          obtain ⟨q, rfl⟩ : ∃ q, pc = q + 1 := ⟨pc - 1, by omega⟩
          simp [pre, first, Meta.skip, mainSteps, flat, Step.emits]
        obtain ⟨j', hj', hfa⟩ := skip_issued_first run hne
        exact hno j' (by omega) hfa
  | issued b x =>
    have hxb := owner_issued inv hi
    rcases hown with hl | ⟨r, hra, hno⟩
    · simp only [Occurrence.owner] at hl; rw [hxb] at hl
      obtain ⟨pl, hpl, -⟩ := issued_mem_flat inv hi
      rw [skip_lane hl] at hpl; cases hpl
    · simp only [Occurrence.owner] at hra; rw [hxb] at hra; subst hra
      exact key r hno i le_rfl x hi
  | delivered a t st =>
    obtain ⟨hlt, hev⟩ := (StartInv.run run).deliv i a t st hi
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
        obtain ⟨pl, hpl, -⟩ := issued_mem_flat inv ho2
        rw [skip_lane hl] at hpl; cases hpl
      · simp only [Occurrence.owner] at hra; subst hra
        exact key r hno st (by omega) x ho2

theorem skip_noFault {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P Meta.skip reach w) ((d2Launch P Meta.skip reach w).initial init) sched f)
    (a : Agent) (hc : InComponent Meta.skip f a) : ¬ FaultyAt (d2Launch P Meta.skip reach w) f a := by
  have inv := skip_inv run
  rintro ⟨cur, hpc, hns, -⟩
  rcases hc with hl | ⟨r, rfl, hm⟩
  · have hc := inv.cursor a
    rw [hpc] at hc
    cases cur <;> simp [skip_lane hl] at hc
  · rw [hpc] at hm
    cases cur with
    | ready k =>
      have hk : k = 0 := by simpa [Meta.skip] using hm
      subst hk
      apply hns
      have hsg : idleSeg (cta r 0) = ((d2Launch P Meta.skip reach w).program (cta r 0)).segment 0 := by
        rw [seg_eq, plan_cta]; simp [pre, first, Meta.skip, mainSteps]
      exact ⟨_, step.segment hpc hsg rfl (fun p hp => by simp [idleSeg] at hp) rfl⟩
    | waiting => simp [Meta.skip, flat] at hm

theorem progEmits_mono {l : Launch Nat} {s u : Config Nat} {cs : Schedule} (r : Run l s cs u)
    (a : Agent) : progEmits s.history a <+: progEmits u.history a := by
  induction r with
  | nil => exact List.prefix_refl _
  | cons st _ ih =>
    refine List.IsPrefix.trans ?_ ih
    rcases step_shape st with ⟨_, _, _, he, _⟩ | ⟨_, _, _, _, _, _, he, _⟩ | ⟨he, _⟩
    · rw [he]
    · rw [he]; exact List.prefix_append _ _
    · rw [he]

theorem fire_pc {l : Launch Nat} {s u : Config Nat} {a : Agent} {h t c}
    (hpc : s.pc a = some (.waiting h t c)) (mv : step l s (.agent a) u) :
    ∃ v, u.pc a = some (.ready (c v)) := by
  cases mv with
  | segment atPC _ _ _ _ => rw [hpc] at atPC; cases atPC
  | @fire a' h' t' k' final values atPC owned events =>
    rw [hpc] at atPC; cases atPC; exact ⟨values, by simp⟩

theorem bump_step {s : Config Nat} {r : Fin 2} {c}
    (hpc : s.pc (cta r 0) = some (.waiting (emitE (cta r 0) (.bump (gridArrive r))) [] c)) :
    ∃ u, step (d2Launch P Meta.skip reach w) s (.agent (cta r 0)) u := by
  have nofence : ¬ PendingFence s.toMachine (emitE (cta r 0) (.bump (gridArrive r))) := by
    rintro (⟨_, _, _, _, b, p, _, -, -, -, -, heb, hbc, -⟩ | ⟨⟨n, o, heb⟩, -⟩)
    · simp only [emitE, Event.bump.injEq] at heb; subst heb; simp [gridArrive, gridBar] at hbc
    · simp only [emitE, Event.bump.injEq] at heb; simp [gridArrive] at heb
  have own : (cta r 0).within (cta r 0) := by simp [cta, Agent.within, Agent.rankOf, Agent.cta?]
  exact ⟨_, step.fire hpc (by simpa [emitE] using own)
    (.cons (by intro _ _ _ hm; simp [emitE, Event.accesses, Bump.accesses, gridArrive, gridBar] at hm)
      (by intro _ _ _ hm; simp [emitE, Event.accesses, Bump.accesses, gridArrive, gridBar] at hm)
      nofence
      (.bump _ _ (Counter.value (d2Launch P Meta.skip reach w).initialCount s.trace (gridBar r)) (fun _ => rfl))
      (.nil _))⟩

theorem skip_advance {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P Meta.skip reach w) ((d2Launch P Meta.skip reach w).initial init) sched f)
    (r : Fin 2) :
    ∃ rest g, Run (d2Launch P Meta.skip reach w) f rest g ∧ progEmits g.history (cta r 0) ≠ [] := by
  by_cases hne : progEmits f.history (cta r 0) = []
  swap
  · exact ⟨[], f, .nil _, hne⟩
  have fromWait : ∀ {sched' : Schedule} {f' : Config Nat},
      Run (d2Launch P Meta.skip reach w) ((d2Launch P Meta.skip reach w).initial init) sched' f' →
      progEmits f'.history (cta r 0) = [] → ∀ h t c, f'.pc (cta r 0) = some (.waiting h t c) →
      ∃ g, step (d2Launch P Meta.skip reach w) f' (.agent (cta r 0)) g ∧
        progEmits g.history (cta r 0) ≠ [] := by
    intro sched' f' run' hnil h t c hpc
    have hc := (skip_inv run').cursor (cta r 0)
    rw [hpc] at hc
    obtain ⟨pl, k, st, hpl, hget, rfl, rfl, rfl, hpe⟩ := hc
    rw [plan_cta] at hpl; cases hpl
    have hk : k = 0 := by
      rcases Nat.eq_zero_or_pos k with h0 | h0
      · exact h0
      · obtain ⟨q, rfl⟩ : ∃ q, k = q + 1 := ⟨k - 1, by omega⟩
        rw [hnil] at hpe
        simp [pre, first, Meta.skip, mainSteps, flat, Step.emits] at hpe
    subst hk
    have hst : st = ⟨idleSeg (cta r 0), emitE (cta r 0) (.bump (gridArrive r)), []⟩ := by
      simp [pre, first, Meta.skip, mainSteps] at hget; exact hget.symm
    subst hst
    obtain ⟨g, hg⟩ := bump_step (P := P) (reach := reach) (w := w) hpc
    refine ⟨g, hg, ?_⟩
    obtain ⟨v, hv⟩ := fire_pc hpc hg
    have hc' := (skip_inv (run_snoc run' hg)).cursor (cta r 0)
    rw [hv] at hc'
    obtain ⟨pl, hpl, -, hpe'⟩ := hc'
    rw [plan_cta] at hpl; cases hpl
    rw [hpe']
    simp [pre, first, Meta.skip, mainSteps, flat, Step.emits]
  have hc := (skip_inv run).cursor (cta r 0)
  cases hpc : f.pc (cta r 0) with
  | none =>
    rw [hpc] at hc
    rcases hc with ⟨h0, -⟩ | ⟨pl, hpl, hpe⟩
    · rw [plan_cta] at h0; cases h0
    · rw [plan_cta] at hpl; cases hpl; rw [hne] at hpe
      simp [pre, first, Meta.skip, mainSteps, flat, Step.emits] at hpe
  | some cur =>
    cases cur with
    | waiting h t c =>
      obtain ⟨g, hg, hgne⟩ := fromWait run hne h t c hpc
      exact ⟨[.agent (cta r 0)], g, .cons hg (.nil _), hgne⟩
    | ready k =>
      rw [hpc] at hc
      obtain ⟨pl, hpl, -, hpe⟩ := hc
      rw [plan_cta] at hpl; cases hpl
      have hk : k = 0 := by
        rcases Nat.eq_zero_or_pos k with h0 | h0
        · exact h0
        · obtain ⟨q, rfl⟩ : ∃ q, k = q + 1 := ⟨k - 1, by omega⟩
          rw [hne] at hpe
          simp [pre, first, Meta.skip, mainSteps, flat, Step.emits] at hpe
      subst hk
      have hsg : idleSeg (cta r 0) = ((d2Launch P Meta.skip reach w).program (cta r 0)).segment 0 := by
        rw [seg_eq, plan_cta]; simp [pre, first, Meta.skip, mainSteps]
      have mv := step.segment hpc hsg rfl (fun p hp => by simp [idleSeg] at hp) rfl
      obtain ⟨g, hg, hgne⟩ := fromWait (run_snoc run mv)
        (by rw [PlanLaunch.progEmits_append, hne]; simp [progEmits])
        (emitE (cta r 0) (.bump (gridArrive r))) [] (fun _ => 0 + 1)
        (by simp [d2Launch, planLaunch, plan_cta, pre, first, Meta.skip, mainSteps, Next.cursor])
      exact ⟨[.agent (cta r 0), .agent (cta r 0)], g, .cons mv (.cons hg (.nil _)), hgne⟩

theorem skip_progress {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P Meta.skip reach w) ((d2Launch P Meta.skip reach w).initial init) sched f) :
    ∃ rest g, Run (d2Launch P Meta.skip reach w) f rest g ∧ CompDone Meta.skip g := by
  obtain ⟨rest0, g0, hr0, h0⟩ := skip_advance run 0
  obtain ⟨rest1, g1, hr1, h1⟩ := skip_advance (run_append run hr0) 1
  have run1 := run_append (run_append run hr0) hr1
  refine ⟨rest0 ++ rest1, g1, run_append hr0 hr1, fun a ha => ?_, fun r => ?_⟩
  · have hc := (skip_inv run1).cursor a
    cases hpc : g1.pc a with
    | none => rfl
    | some cur => rw [hpc] at hc; cases cur <;> simp [skip_lane ha] at hc
  · simp only [Meta.skip, flat, List.flatMap_nil, List.length_nil]
    have hr : r = 0 ∨ r = 1 := by fin_cases r <;> simp
    rcases hr with rfl | rfl
    · exact List.length_pos_of_ne_nil fun he =>
        h0 (List.eq_nil_of_length_eq_zero (by
          have := (progEmits_mono hr1 (cta 0 0)).length_le; rw [he] at this; simpa using this))
    · exact List.length_pos_of_ne_nil h1

/-- **The empty component meets `Meta.Behaves`.** -/
theorem skip_behaves (P : Params) (reach : ShmemReach) (w : CellWrites) : Meta.skip.Behaves P reach w where
  sound := skip_sound
  lanesNoTransfer := fun a pl _ h => by simp [Meta.skip] at h
  noFault := fun _ _ _ _ run a hc => skip_noFault run a hc
  drfWithin := fun _ _ _ _ run _ _ _ _ _ _ _ _ _ _ hx _ cx _ hax _ _ _ => (skip_noComp run hx cx hax).elim
  writesIn := fun _ _ _ _ run _ _ _ _ _ hi hc hacc _ => (skip_noComp run hi hc hacc).elim
  before := fun _ _ _ _ run _ _ _ _ _ hi hc hacc _ _ _ _ _ => (skip_noComp run hi hc hacc).elim
  progress := fun _ _ _ _ run => skip_progress run

/-- `D2Pre` is satisfiable. -/
theorem d2Pre_sat (P : Params) (σ : DistState) : ∃ init, D2Pre P init := by
  refine ⟨{ σ with cell := fun q => match q.space with
    | .global s => if q.region = "in_splits" then MemCell.of .nat (P.inSplits s q.offset)
        else if q.region = "in_offset" then MemCell.of .nat (P.inOff s q.offset) else MemCell.of .nat 0
    | _ => MemCell.of .nat 0 }, ?_, ?_, ?_⟩
  · intro s j; constructor <;> simp [ReadsNat]
  · intro s j; simp [ReadsNat]
  · intro r j; simp [ReadsNat]

/-- So the fixed part's theorems have a non-vacuous instance: the skip launch completes, race-free. -/
theorem skip_completes (P : Params) (reach : ShmemReach) (w : CellWrites) (σ : DistState) :
    ∃ init, D2Pre P init ∧ Completes (d2Launch P Meta.skip reach w) init ∧
      DRF (d2Launch P Meta.skip reach w) init := by
  obtain ⟨init, h⟩ := d2Pre_sat P σ
  exact ⟨init, h, d2_completes (skip_behaves P reach w) init h, d2_drf (skip_behaves P reach w) init h⟩

#axiomsClean skip_behaves
#axiomsClean d2Pre_sat
#axiomsClean skip_completes
#print_trust_assumptions skip_completes

end VeriTile.Bench.AllToAllVdev2DOffset.FixedPartWitness
