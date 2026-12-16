import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.Symbolic.PerThreadBehavesSafety

/-! D2 progress by descent over the sum of the remaining budgets
of all rank-local CTA 0 and thread programs. -/
namespace VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.PerThreadBehaves
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.RegionHandoff
open PlanLaunch OffsetLayout Symbolic.LaunchModel Symbolic.FixedPart Symbolic.Collapsed Symbolic.PerThreadModel
attribute [local instance] Classical.propDecidable
variable {W : Nat}

open private fireGroup_hist_pt from bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.PerThreadBehaves

section progress
variable {T : Nat} {hT : W ≤ T} {P : Params W} {reach : ShmemReach} {w : CellWrites}

/-- **No deadlock of the per-thread component.** If `f` is not `CompDone`, some component agent
(`cta r 0` with `≤ 6` emissions, or `thr r t` with `pc ≠ none`) can take a step. -/
theorem exists_pt_comp_step {init : DistState} (hpre : D2Pre P init) {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    (hnd : ¬ CompDone (perThreadComp T hT P) f) :
    (∃ r : Fin W, (progEmits f.history (cta r 0)).length ≤ 6 ∧
      ∃ u, step (d2Launch P (perThreadComp T hT P) reach w) f (.agent (cta r 0)) u) ∨
    (∃ r : Fin W, ∃ t : Fin T, f.pc (thr r t.val) ≠ none ∧
      ∃ u, step (d2Launch P (perThreadComp T hT P) reach w) f (.agent (thr r t.val)) u) := by
  by_contra hno
  have hnoC : ∀ r : Fin W, (progEmits f.history (cta r 0)).length ≤ 6 →
      ¬ ∃ u, step (d2Launch P (perThreadComp T hT P) reach w) f (.agent (cta r 0)) u :=
    fun r hl hs => hno (.inl ⟨r, hl, hs⟩)
  have hnoT : ∀ r : Fin W, ∀ t : Fin T, f.pc (thr r t.val) ≠ none →
      ¬ ∃ u, step (d2Launch P (perThreadComp T hT P) reach w) f (.agent (thr r t.val)) u :=
    fun r t hne hs => hno (.inr ⟨r, t, hne, hs⟩)
  have inv := plan_inv (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P)) run
  have thr_done_len : ∀ r : Fin W, ∀ t : Fin T, f.pc (thr r t.val) = none →
      (progEmits f.history (thr r t.val)).length = if t.val < W then 18 else 10 := by
    intro r t hnone
    have hc := inv.cursor (thr r t.val); rw [hnone] at hc
    rcases hc with ⟨h0, -⟩ | ⟨pl, hpl, hpe⟩
    · rw [plan_thr r t.isLt] at h0; cases h0
    · rw [plan_thr r t.isLt] at hpl; cases hpl
      rw [hpe]; dsimp only [threadPlan]; rw [flat_threadSteps_eq, len_thrEmList]
  -- Phase 1: `1 ≤ entCount` on every rank.
  have hent1 : ∀ r : Fin W, 1 ≤ entCount f.history r := by
    intro r; rw [entCount_eq run r]
    by_cases hl : (progEmits f.history (cta r 0)).length ≤ 6
    · obtain ⟨rnd, hrnd, hlen, -⟩ := pt_cta0_blocked hpre run r hl (hnoC r hl)
      rw [hlen]; rcases hrnd with rfl | rfl | rfl <;> decide
    · unfold ctaEntF; split_ifs <;> omega
  -- Phase 2a: `1 ≤ thrPubs` for all `(r, s)`.
  have hpub1 : ∀ r s : Fin W, 1 ≤ thrPubs f.history r s := by
    intro r s
    let t : Fin T := ⟨s.val, lt_of_lt_of_le s.isLt hT⟩
    rw [thrPubs_eq run r s]
    by_cases hpc : f.pc (thr r t.val) = none
    · rw [thr_done_len r t hpc, if_pos s.isLt]; decide
    · rcases pt_thr_blocked hpre run r t hpc (hnoT r t hpc) with
        ⟨rnd, hrnd, hlt, hlen⟩ | ⟨-, hlen, -⟩ | ⟨-, m, hm, hlen, -⟩ | ⟨m, hm, -, hlen⟩
      · rcases hrnd with rfl | rfl | rfl
        · have := hent1 r; omega
        · dsimp only [t] at hlen; rw [hlen]; simp [entPos, s.isLt, thrPubF]
        · dsimp only [t] at hlen; rw [hlen]; simp [entPos, s.isLt, thrPubF]
      · dsimp only [t] at hlen; rw [hlen]; decide
      · dsimp only [t] at hlen; rw [hlen]; rcases hm with rfl | rfl <;> decide
      · dsimp only [t] at hlen; rw [hlen]; rcases hm with rfl | rfl <;> simp [barPos, s.isLt, thrPubF]
  -- Phase 2b: `1 ≤ thrCons` for all `(r, s)`.
  have hcon1 : ∀ r s : Fin W, 1 ≤ thrCons f.history r s := by
    intro r s
    let t : Fin T := ⟨s.val, lt_of_lt_of_le s.isLt hT⟩
    rw [thrCons_eq run r s]
    by_cases hpc : f.pc (thr r t.val) = none
    · rw [thr_done_len r t hpc, if_pos s.isLt]; decide
    · rcases pt_thr_blocked hpre run r t hpc (hnoT r t hpc) with
        ⟨rnd, hrnd, hlt, hlen⟩ | ⟨-, hlen, -⟩ | ⟨ht2, m, hm, hlen, hp⟩ | ⟨m, hm, -, hlen⟩
      · rcases hrnd with rfl | rfl | rfl
        · have := hent1 r; omega
        · dsimp only [t] at hlen; rw [hlen]; simp [entPos, s.isLt, thrConF]
        · dsimp only [t] at hlen; rw [hlen]; simp [entPos, s.isLt, thrConF]
      · dsimp only [t] at hlen; rw [hlen]; decide
      · rcases hm with rfl | rfl
        · have := hpub1 s r; change thrPubs f.history s r = 0 at hp; omega
        · dsimp only [t] at hlen; rw [hlen]; decide
      · dsimp only [t] at hlen; rw [hlen]; rcases hm with rfl | rfl <;> simp [barPos, s.isLt, thrConF]
  -- Phase 2c: `1 ≤ thrBarBumps` for all `(r, t)` → `1 * T ≤ ctaBarSum`.
  have hbar1 : ∀ r : Fin W, ∀ t : Fin T, 1 ≤ thrBarBumps f.history r t.val := by
    intro r t; rw [thrBarBumps_eq run r t.isLt]
    by_cases hpc : f.pc (thr r t.val) = none
    · rw [thr_done_len r t hpc]; by_cases ht2 : t.val < W <;> simp [ht2, thrBarF]
    · rcases pt_thr_blocked hpre run r t hpc (hnoT r t hpc) with
        ⟨rnd, hrnd, hlt, hlen⟩ | ⟨ht2, hlen, -⟩ | ⟨ht2, m, hm, hlen, hp⟩ | ⟨m, hm, -, hlen⟩
      · rcases hrnd with rfl | rfl | rfl
        · have := hent1 r; omega
        · rw [hlen]; by_cases ht2 : t.val < W <;> simp [entPos, ht2, thrBarF]
        · rw [hlen]; by_cases ht2 : t.val < W <;> simp [entPos, ht2, thrBarF]
      · rw [hlen]; simp [ht2, thrBarF]
      · rcases hm with rfl | rfl
        · have := hpub1 ⟨t.val, ht2⟩ r; omega
        · rw [hlen]; simp [ht2, thrBarF]
      · rw [hlen]; rcases hm with rfl | rfl <;> (by_cases ht2 : t.val < W <;> simp [barPos, ht2, thrBarF])
  have hbarsum1 : ∀ r : Fin W, 1 * T ≤ ctaBarSum T f.history r :=
    fun r => sum_finRange_ge T 1 (fun t => thrBarBumps f.history r t.val) (hbar1 r)
  -- Phase 2d: `1 ≤ thrExitCount` for all `(r, t)` → `1 * T ≤ extCount`.
  have hext1 : ∀ r : Fin W, ∀ t : Fin T, 1 ≤ thrExitCount f.history r t.val := by
    intro r t; rw [thrExitCount_eq run r t.isLt]
    by_cases hpc : f.pc (thr r t.val) = none
    · rw [thr_done_len r t hpc]; by_cases ht2 : t.val < W <;> simp [ht2, thrExitF]
    · rcases pt_thr_blocked hpre run r t hpc (hnoT r t hpc) with
        ⟨rnd, hrnd, hlt, hlen⟩ | ⟨ht2, hlen, -⟩ | ⟨ht2, m, hm, hlen, hp⟩ | ⟨m, hm, hlt, hlen⟩
      · rcases hrnd with rfl | rfl | rfl
        · have := hent1 r; omega
        · rw [hlen]; by_cases ht2 : t.val < W <;> simp [entPos, ht2, thrExitF]
        · rw [hlen]; by_cases ht2 : t.val < W <;> simp [entPos, ht2, thrExitF]
      · rw [hlen]; simp [ht2, thrExitF]
      · rcases hm with rfl | rfl
        · have := hpub1 ⟨t.val, ht2⟩ r; omega
        · rw [hlen]; simp [ht2, thrExitF]
      · rcases hm with rfl | rfl
        · have := hbarsum1 r; omega
        · rw [hlen]; by_cases ht2 : t.val < W <;> simp [barPos, ht2, thrExitF]
  have hextsum1 : ∀ r : Fin W, 1 * T ≤ extCount T f.history r :=
    fun r => sum_finRange_ge T 1 (fun t => thrExitCount f.history r t.val) (hext1 r)
  -- Phase 3a: `2 ≤ entCount` on every rank.
  have hent2 : ∀ r : Fin W, 2 ≤ entCount f.history r := by
    intro r; rw [entCount_eq run r]
    by_cases hl : (progEmits f.history (cta r 0)).length ≤ 6
    · obtain ⟨rnd, hrnd, hlen, hlt⟩ := pt_cta0_blocked hpre run r hl (hnoC r hl)
      rcases hrnd with rfl | rfl | rfl
      · have := hextsum1 r; omega
      · rw [hlen]; decide
      · rw [hlen]; decide
    · unfold ctaEntF; split_ifs <;> omega
  -- Phase 3b: `2 ≤ thrExitCount` for all `(r, t)` → `2 * T ≤ extCount`.
  have hext2 : ∀ r : Fin W, ∀ t : Fin T, 2 ≤ thrExitCount f.history r t.val := by
    intro r t; rw [thrExitCount_eq run r t.isLt]
    by_cases hpc : f.pc (thr r t.val) = none
    · rw [thr_done_len r t hpc]; by_cases ht2 : t.val < W <;> simp [ht2, thrExitF]
    · rcases pt_thr_blocked hpre run r t hpc (hnoT r t hpc) with
        ⟨rnd, hrnd, hlt, hlen⟩ | ⟨ht2, hlen, -⟩ | ⟨ht2, m, hm, hlen, hp⟩ | ⟨m, hm, hlt, hlen⟩
      · rcases hrnd with rfl | rfl | rfl
        · have := hent2 r; omega
        · have := hent2 r; omega
        · rw [hlen]; by_cases ht2 : t.val < W <;> simp [entPos, ht2, thrExitF]
      · rw [hlen]; simp [ht2, thrExitF]
      · rcases hm with rfl | rfl
        · have := hpub1 ⟨t.val, ht2⟩ r; omega
        · rw [hlen]; simp [ht2, thrExitF]
      · rcases hm with rfl | rfl
        · have := hbarsum1 r; omega
        · rw [hlen]; by_cases ht2 : t.val < W <;> simp [barPos, ht2, thrExitF]
  have hextsum2 : ∀ r : Fin W, 2 * T ≤ extCount T f.history r :=
    fun r => sum_finRange_ge T 2 (fun t => thrExitCount f.history r t.val) (hext2 r)
  -- Phase 4a: `3 ≤ entCount` on every rank.
  have hent3 : ∀ r : Fin W, 3 ≤ entCount f.history r := by
    intro r; rw [entCount_eq run r]
    by_cases hl : (progEmits f.history (cta r 0)).length ≤ 6
    · obtain ⟨rnd, hrnd, hlen, hlt⟩ := pt_cta0_blocked hpre run r hl (hnoC r hl)
      rcases hrnd with rfl | rfl | rfl
      · have := hextsum1 r; omega
      · have := hextsum2 r; omega
      · rw [hlen]; decide
    · unfold ctaEntF; split_ifs <;> omega
  -- Phase 4b: `2 ≤ thrPubs` for all `(r, s)`.
  have hpub2 : ∀ r s : Fin W, 2 ≤ thrPubs f.history r s := by
    intro r s
    let t : Fin T := ⟨s.val, lt_of_lt_of_le s.isLt hT⟩
    rw [thrPubs_eq run r s]
    by_cases hpc : f.pc (thr r t.val) = none
    · rw [thr_done_len r t hpc, if_pos s.isLt]; decide
    · rcases pt_thr_blocked hpre run r t hpc (hnoT r t hpc) with
        ⟨rnd, hrnd, hlt, -⟩ | ⟨ht2, -, hc0⟩ | ⟨ht2, m, hm, hlen, hp⟩ | ⟨m, hm, hlt, hlen⟩
      · have := hent3 r; rcases hrnd with rfl | rfl | rfl <;> omega
      · have := hcon1 s r; change thrCons f.history s r = 0 at hc0; omega
      · rcases hm with rfl | rfl
        · have := hpub1 s r; change thrPubs f.history s r = 0 at hp; omega
        · dsimp only [t] at hlen; rw [hlen]; decide
      · rcases hm with rfl | rfl
        · have := hbarsum1 r; omega
        · dsimp only [t] at hlen; rw [hlen]; simp [barPos, s.isLt, thrPubF]
  -- Phase 4c: `2 ≤ thrBarBumps` for all `(r, t)` → `2 * T ≤ ctaBarSum`.
  have hbar2 : ∀ r : Fin W, ∀ t : Fin T, 2 ≤ thrBarBumps f.history r t.val := by
    intro r t; rw [thrBarBumps_eq run r t.isLt]
    by_cases hpc : f.pc (thr r t.val) = none
    · rw [thr_done_len r t hpc]; by_cases ht2 : t.val < W <;> simp [ht2, thrBarF]
    · rcases pt_thr_blocked hpre run r t hpc (hnoT r t hpc) with
        ⟨rnd, hrnd, hlt, -⟩ | ⟨ht2, -, hc0⟩ | ⟨ht2, m, hm, -, hp⟩ | ⟨m, hm, hlt, hlen⟩
      · have := hent3 r; rcases hrnd with rfl | rfl | rfl <;> omega
      · have := hcon1 ⟨t.val, ht2⟩ r; omega
      · rcases hm with rfl | rfl
        · have := hpub1 ⟨t.val, ht2⟩ r; omega
        · have := hpub2 ⟨t.val, ht2⟩ r; omega
      · rcases hm with rfl | rfl
        · have := hbarsum1 r; omega
        · rw [hlen]; by_cases ht2 : t.val < W <;> simp [barPos, ht2, thrBarF]
  have hbarsum2 : ∀ r : Fin W, 2 * T ≤ ctaBarSum T f.history r :=
    fun r => sum_finRange_ge T 2 (fun t => thrBarBumps f.history r t.val) (hbar2 r)
  -- Phase 4d: every thread has returned (`pc = none`) and `3 * T ≤ extCount`.
  have hthr_done : ∀ r : Fin W, ∀ t : Fin T, f.pc (thr r t.val) = none := by
    intro r t; by_contra hpc
    rcases pt_thr_blocked hpre run r t hpc (hnoT r t hpc) with
      ⟨rnd, hrnd, hlt, -⟩ | ⟨ht2, -, hc0⟩ | ⟨ht2, m, hm, -, hp⟩ | ⟨m, hm, hlt, -⟩
    · have := hent3 r; rcases hrnd with rfl | rfl | rfl <;> omega
    · have := hcon1 ⟨t.val, ht2⟩ r; omega
    · rcases hm with rfl | rfl
      · have := hpub1 ⟨t.val, ht2⟩ r; omega
      · have := hpub2 ⟨t.val, ht2⟩ r; omega
    · rcases hm with rfl | rfl
      · have := hbarsum1 r; omega
      · have := hbarsum2 r; omega
  have hextsum3 : ∀ r : Fin W, 3 * T ≤ extCount T f.history r := by
    intro r; apply sum_finRange_ge T 3 (fun t => thrExitCount f.history r t.val)
    intro t; rw [thrExitCount_eq run r t.isLt, thr_done_len r t (hthr_done r t)]
    by_cases ht2 : t.val < W <;> simp [ht2, thrExitF]
  -- Phase 5: CTA 0 on every rank has emitted its first grid arrival.
  apply hnd
  refine ⟨fun a ha => ?_, fun r => ?_⟩
  · cases hth : thrOf W T a with
    | none =>
      have hc := inv.cursor a
      cases hpc : f.pc a with
      | none => rfl
      | some cur => rw [hpc] at hc; cases cur <;> simp [plan_other ha hth] at hc
    | some rt =>
      obtain ⟨r, t⟩ := rt; obtain rfl := thrOf_eq_some hth; exact hthr_done r t
  · simp only [perThreadComp, flat_cta0_eq, len_cta0EmList]
    by_contra hle; push Not at hle
    obtain ⟨rnd, hrnd, -, hlt⟩ := pt_cta0_blocked hpre run r hle (hnoC r hle)
    rcases hrnd with rfl | rfl | rfl
    · have := hextsum1 r; omega
    · have := hextsum2 r; omega
    · have := hextsum3 r; omega

/-- Measure of CTA 0's remaining component steps (until `7 ≤ emits`). -/
def muCta (s : Config Nat) (r : Fin W) : Nat :=
  14 - min 14 (2 * (progEmits s.history (cta r 0)).length +
    match s.pc (cta r 0) with | some (.waiting ..) => 1 | _ => 0)

/-- Measure of thread `thr r t`'s remaining steps (until `pc = none`). -/
def muThr (s : Config Nat) (r : Fin W) (t : Nat) : Nat :=
  let cap := 2 * (if t < W then 18 else 10) + 2
  match s.pc (thr r t) with
  | none => 0
  | some (.ready _) => cap - min cap (2 * (progEmits s.history (thr r t)).length)
  | some (.waiting ..) => cap - min cap (2 * (progEmits s.history (thr r t)).length + 1)

/-- Every rank contributes its CTA 0 and all T thread programs. -/
def muComp (W T : Nat) (s : Config Nat) : Nat :=
  ((List.finRange W).map fun r => muCta s r +
    ((List.finRange T).map fun t => muThr s r t.val).sum).sum

theorem sum_finRange_lt {T : Nat} (t : Fin T) (f1 f2 : Fin T → Nat) (hlt : f2 t < f1 t)
    (heq : ∀ t', t' ≠ t → f2 t' = f1 t') :
    ((List.finRange T).map f2).sum < ((List.finRange T).map f1).sum := by
  have hgen : ∀ (L : List (Fin T)), L.Nodup →
      ((t ∈ L → (L.map f2).sum < (L.map f1).sum) ∧
       (t ∉ L → (L.map f2).sum = (L.map f1).sum)) := by
    intro L hnd
    induction L with
    | nil => simp
    | cons x xs ih =>
      obtain ⟨hx, hnd'⟩ := List.nodup_cons.mp hnd
      obtain ⟨ih1, ih2⟩ := ih hnd'
      constructor
      · intro hmem
        rcases List.mem_cons.mp hmem with rfl | hmem'
        · simp only [List.map_cons, List.sum_cons, ih2 hx]; omega
        · have hne : x ≠ t := fun h => hx (h ▸ hmem')
          simp only [List.map_cons, List.sum_cons, heq x hne]; have := ih1 hmem'; omega
      · intro hnot
        have hne : x ≠ t := fun h => hnot (h ▸ List.mem_cons_self ..)
        have hnot' : t ∉ xs := fun h => hnot (List.mem_cons_of_mem _ h)
        simp only [List.map_cons, List.sum_cons, heq x hne, ih2 hnot']
  exact (hgen (List.finRange T) (List.nodup_finRange T)).1 (List.mem_finRange t)

theorem step_mu_cta {init : DistState} {sched : Schedule} {f u : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    {r : Fin W} (hlen : (progEmits f.history (cta r 0)).length ≤ 6)
    (mv : step (d2Launch P (perThreadComp T hT P) reach w) f (.agent (cta r 0)) u) :
    muComp W T u < muComp W T f := by
  have inv := plan_inv (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P)) run
  have hstep : muCta u r < muCta f r ∧ (∀ r' : Fin W, r' ≠ r → muCta u r' = muCta f r') ∧
      (∀ (r' : Fin W) t', muThr u r' t' = muThr f r' t') := by
    cases mv with
    | @segment a pc seg mem atPC code owner access success =>
      have hpe : ∀ b, progEmits (f.history ++ [.segment (cta r 0) (seg.reads f.mem) (seg.writes f.mem)]) b =
          progEmits f.history b := fun b => by simp [progEmits]
      have hcur := inv.cursor (cta r 0); rw [atPC] at hcur
      obtain ⟨pl, hpl, -, hpref⟩ := hcur
      rw [plan_cta] at hpl; cases hpl
      have hpc6 : pc ≤ 6 := by
        by_contra hgt
        have := flat_take_mono (ctaSteps P (perThreadComp T hT P) r 0) (a := 7) (b := pc) (by omega)
        rw [flat_perThread_take7] at this
        rw [hpref] at hlen
        change (flat ((ctaSteps P (perThreadComp T hT P) r 0).take pc)).length ≤ 6 at hlen
        omega
      have hlt_len : pc < (ctaSteps P (perThreadComp T hT P) r 0).length := by
        simp [ctaSteps, pre, perThreadComp, perThreadCta0, mainSteps]; omega
      obtain ⟨st, hst⟩ : ∃ st, (ctaSteps P (perThreadComp T hT P) r 0)[pc]? = some st :=
        ⟨_, List.getElem?_eq_getElem hlt_len⟩
      have hnx : (((d2Launch P (perThreadComp T hT P) reach w).program (cta r 0)).next pc f.mem).cursor =
          some (.waiting st.head st.tail (fun _ => pc + 1)) := by
        show (match plan P (perThreadComp T hT P) (cta r 0) with
          | none => Next.finish
          | some pl => match pl.steps[pc]? with
            | some st => .emitGroup st.head st.tail (fun _ => pc + 1)
            | none => .finish).cursor = _
        rw [plan_cta]; simp [hst, Next.cursor]
      refine ⟨?_, fun r' hr' => ?_, fun r' t' => ?_⟩
      · simp only [muCta, hpe, atPC, Function.update_self, hnx]; omega
      · have hne : cta r' 0 ≠ cta r 0 := fun h => hr' (cta0_eq.mp h)
        simp only [muCta, hpe, Function.update_of_ne hne]
      · simp only [muThr, hpe, Function.update_of_ne (thr_ne_cta r' r 0 t')]
    | @fire a h tl k final values atPC owned events =>
      have hh := fireGroup_hist_pt events
      have hpe : ∀ b, progEmits final.history b = progEmits f.history b ++
          if cta r 0 = b then h :: tl else [] := fun b => by
        rw [hh, progEmits_append]; congr 1
        by_cases hab : cta r 0 = b
        · subst hab; simp only [if_true]
          generalize h :: tl = xs; induction xs with | nil => rfl | cons x xs ih => simp [progEmits]
        · simp only [hab, if_false]
          generalize h :: tl = xs; induction xs with | nil => rfl | cons x xs ih => simp [progEmits, hab]
      refine ⟨?_, fun r' hr' => ?_, fun r' t' => ?_⟩
      · simp only [muCta, hpe, if_true, atPC, Function.update_self, List.length_append, List.length_cons]; omega
      · have hne : cta r' 0 ≠ cta r 0 := fun h => hr' (cta0_eq.mp h)
        simp only [muCta, hpe, if_neg (Ne.symm hne), List.append_nil, Function.update_of_ne hne]
      · simp only [muThr, hpe, if_neg (Ne.symm (thr_ne_cta r' r 0 t')), List.append_nil,
          Function.update_of_ne (thr_ne_cta r' r 0 t')]
  obtain ⟨h1, h2, h3⟩ := hstep
  unfold muComp
  apply sum_finRange_lt r
  · exact Nat.add_lt_add_of_lt_of_le h1 (le_of_eq
      (sum_finRange_congr T (fun t => muThr f r t.val) (fun t => muThr u r t.val)
        (fun t => h3 r t.val)))
  · intro r' hr
    rw [h2 r' hr, sum_finRange_congr T (fun t => muThr f r' t.val) (fun t => muThr u r' t.val)
      (fun t => h3 r' t.val)]

theorem step_mu_thr {init : DistState} {sched : Schedule} {f u : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    {r : Fin W} {t : Fin T}
    (mv : step (d2Launch P (perThreadComp T hT P) reach w) f (.agent (thr r t.val)) u) :
    muComp W T u < muComp W T f := by
  have inv := plan_inv (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P)) run
  have hle_len : (progEmits f.history (thr r t.val)).length ≤ if t.val < W then 18 else 10 := by
    have hp := pt_pe_thr_prefix run r t.isLt f.history.length
    rw [List.take_length] at hp
    have := hp.length_le; rwa [len_thrEmList] at this
  have hstep : muThr u r t.val < muThr f r t.val ∧
      (∀ (r' : Fin W) t', ¬ (r' = r ∧ t' = t.val) → muThr u r' t' = muThr f r' t') ∧
      (∀ r' : Fin W, muCta u r' = muCta f r') := by
    cases mv with
    | @segment a pc seg mem atPC code owner access success =>
      have hpe : ∀ b, progEmits (f.history ++ [.segment (thr r t.val) (seg.reads f.mem) (seg.writes f.mem)]) b =
          progEmits f.history b := fun b => by simp [progEmits]
      have hcur := inv.cursor (thr r t.val); rw [atPC] at hcur
      obtain ⟨pl, hpl, -, -⟩ := hcur
      rw [plan_thr r t.isLt] at hpl; cases hpl
      have hnx : (((d2Launch P (perThreadComp T hT P) reach w).program (thr r t.val)).next pc f.mem).cursor =
          match (threadSteps T P r t.val)[pc]? with
          | some st => some (.waiting st.head st.tail (fun _ => pc + 1))
          | none => none := by
        show (match plan P (perThreadComp T hT P) (thr r t.val) with
          | none => Next.finish
          | some pl => match pl.steps[pc]? with
            | some st => .emitGroup st.head st.tail (fun _ => pc + 1)
            | none => .finish).cursor = _
        rw [plan_thr r t.isLt]; dsimp only [threadPlan]
        cases (threadSteps T P r t.val)[pc]? <;> rfl
      refine ⟨?_, fun r' t' hne => ?_, fun r' => ?_⟩
      · simp only [muThr, hpe, atPC, Function.update_self, hnx]
        cases (threadSteps T P r t.val)[pc]? <;> dsimp only <;> omega
      · have hne' : thr r' t' ≠ thr r t.val := fun h => hne (thr_inj.mp h)
        simp only [muThr, hpe, Function.update_of_ne hne']
      · simp only [muCta, hpe, Function.update_of_ne (Ne.symm (thr_ne_cta r r' 0 t.val))]
    | @fire a h tl k final values atPC owned events =>
      have hh := fireGroup_hist_pt events
      have hpe : ∀ b, progEmits final.history b = progEmits f.history b ++
          if thr r t.val = b then h :: tl else [] := fun b => by
        rw [hh, progEmits_append]; congr 1
        by_cases hab : thr r t.val = b
        · subst hab; simp only [if_true]
          generalize h :: tl = xs; induction xs with | nil => rfl | cons x xs ih => simp [progEmits]
        · simp only [hab, if_false]
          generalize h :: tl = xs; induction xs with | nil => rfl | cons x xs ih => simp [progEmits, hab]
      have hle_after : (progEmits final.history (thr r t.val)).length ≤ if t.val < W then 18 else 10 := by
        have hp := pt_pe_thr_prefix (run_snoc run (.fire atPC owned events)) r t.isLt final.history.length
        rw [List.take_length] at hp
        have := hp.length_le; rwa [len_thrEmList] at this
      refine ⟨?_, fun r' t' hne => ?_, fun r' => ?_⟩
      · simp only [muThr, hpe, if_true, atPC, Function.update_self, List.length_append, List.length_cons] at hle_after ⊢
        omega
      · have hne' : thr r' t' ≠ thr r t.val := fun h => hne (thr_inj.mp h)
        simp only [muThr, hpe, if_neg (Ne.symm hne'), List.append_nil, Function.update_of_ne hne']
      · simp only [muCta, hpe, if_neg (thr_ne_cta r r' 0 t.val), List.append_nil,
          Function.update_of_ne (Ne.symm (thr_ne_cta r r' 0 t.val))]
  obtain ⟨h1, h2, h3⟩ := hstep
  unfold muComp
  apply sum_finRange_lt r
  · exact Nat.add_lt_add_of_le_of_lt (le_of_eq (h3 r))
      (sum_finRange_lt t (fun t' => muThr f r t'.val) (fun t' => muThr u r t'.val) h1
        (fun t' hne => h2 r t'.val (fun h => hne (Fin.ext h.2))))
  · intro r' hr
    rw [h3 r', sum_finRange_congr T (fun t => muThr f r' t.val) (fun t => muThr u r' t.val)
      (fun t => h2 r' t.val fun h => hr h.1)]

/-- **`progress`** for `perThreadComp`. -/
theorem perThread_progress {init : DistState} (hpre : D2Pre P init) {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f) :
    ∃ rest g, Run (d2Launch P (perThreadComp T hT P) reach w) f rest g ∧
      CompDone (perThreadComp T hT P) g := by
  suffices h : ∀ N (sched' : Schedule) (f' : Config Nat),
      Run (d2Launch P (perThreadComp T hT P) reach w)
        ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched' f' →
      muComp W T f' ≤ N →
      ∃ rest g, Run (d2Launch P (perThreadComp T hT P) reach w) f' rest g ∧
        CompDone (perThreadComp T hT P) g from
    h _ sched f run le_rfl
  intro N
  induction N with
  | zero =>
    intro sched' f' run' hmu
    by_cases hd : CompDone (perThreadComp T hT P) f'
    · exact ⟨[], f', .nil _, hd⟩
    · rcases exists_pt_comp_step hpre run' hd with ⟨r, hl, u, mv⟩ | ⟨r, t, -, u, mv⟩
      · have := step_mu_cta run' hl mv; omega
      · have := step_mu_thr run' mv; omega
  | succ N ih =>
    intro sched' f' run' hmu
    by_cases hd : CompDone (perThreadComp T hT P) f'
    · exact ⟨[], f', .nil _, hd⟩
    · rcases exists_pt_comp_step hpre run' hd with ⟨r, hl, u, mv⟩ | ⟨r, t, -, u, mv⟩
      · have := step_mu_cta run' hl mv
        obtain ⟨rest, g, hr, hg⟩ := ih _ u (run_snoc run' mv) (by omega)
        exact ⟨_ :: rest, g, .cons mv hr, hg⟩
      · have := step_mu_thr run' mv
        obtain ⟨rest, g, hr, hg⟩ := ih _ u (run_snoc run' mv) (by omega)
        exact ⟨_ :: rest, g, .cons mv hr, hg⟩

end progress

#axiomsClean exists_pt_comp_step
/--
info: Trust assumptions used by exists_pt_comp_step:
  none
-/
#guard_msgs in
#print_trust_assumptions exists_pt_comp_step
#axiomsClean sum_finRange_lt
/--
info: Trust assumptions used by sum_finRange_lt:
  none
-/
#guard_msgs in
#print_trust_assumptions sum_finRange_lt
#axiomsClean step_mu_cta
/--
info: Trust assumptions used by step_mu_cta:
  none
-/
#guard_msgs in
#print_trust_assumptions step_mu_cta
#axiomsClean step_mu_thr
/--
info: Trust assumptions used by step_mu_thr:
  none
-/
#guard_msgs in
#print_trust_assumptions step_mu_thr
#axiomsClean perThread_progress
/--
info: Trust assumptions used by perThread_progress:
  none
-/
#guard_msgs in
#print_trust_assumptions perThread_progress

end VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.PerThreadBehaves
