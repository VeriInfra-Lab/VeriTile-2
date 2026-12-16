import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.Symbolic.FinalMemory
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.Symbolic.PerThreadBehaves
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Meta.StatementAudit

/-! #1812. Cursor bounds for thread agents and the two launch CTAs at each rank. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.PerThreadHeadline
open VeriTile.Dist VeriTile.Triton PlanLaunch OffsetLayout LaunchModel FixedPart
attribute [local instance] Classical.propDecidable

variable {W : Nat}

open Collapsed PerThreadModel PerThreadBehaves FinalMemory
open VeriTile.Dist.Frontend.RegionHandoff
open private deliverMemory bumpMem from VeriTile.Dist.Exec

/-! ## 1. Positions, segment kinds, and barrier order for `perThreadComp` -/

section pos
variable {T : Nat} {hT : W ≤ T} {P : Params W} {reach : ShmemReach} {w : CellWrites}

/-- Fine-grained progress position of thread `thr r t`:
`2 * emits` when ready, `2 * emits + 1` when waiting, and `2 * total + 2` once finished. -/
def thrPos (s : Config Nat) (r : Fin W) (t : Nat) : Nat :=
  match s.pc (thr r t) with
  | none => 2 * (if t < W then 18 else 10) + 2
  | some (.ready _) => 2 * (progEmits s.history (thr r t)).length
  | some (.waiting ..) => 2 * (progEmits s.history (thr r t)).length + 1

/-- Thread `thr r t` has executed its strided exchange segment `exchThreadSeg T P r t.val`. -/
def ExDoneThr (s : Config Nat) (r : Fin W) (t : Fin T) : Prop :=
  2 * exitPos (decide (t.val < W)) 2 + 1 ≤ thrPos s r t.val

/-- CTA 0 of rank `r` has executed `scanSeg P r` (at `pc = 6`, after 6 component emissions). -/
def ScDonePT (T : Nat) (hT : W ≤ T) (P : Params W) (s : Config Nat) (r : Fin W) : Prop :=
  13 ≤ pos P (perThreadComp T hT P) s r 0

theorem thrPos_frame {s u : Config Nat} {r : Fin W} {t : Nat}
    (hpc : u.pc (thr r t) = s.pc (thr r t))
    (hpe : progEmits u.history (thr r t) = progEmits s.history (thr r t)) :
    thrPos u r t = thrPos s r t := by
  unfold thrPos; rw [hpc, hpe]

theorem thrPos_ge_emits {l : Launch Nat} {s : Config Nat}
    (inv : Inv (plan P (perThreadComp T hT P)) l s) (r : Fin W) {t : Nat} (ht : t < T) :
    2 * (progEmits s.history (thr r t)).length ≤ thrPos s r t := by
  have hc := inv.cursor (thr r t)
  unfold thrPos
  cases hpc : s.pc (thr r t) with
  | none =>
    rw [hpc] at hc
    rcases hc with ⟨h0, -⟩ | ⟨pl, hpl, hpe⟩
    · rw [plan_thr r ht] at h0; cases h0
    · rw [plan_thr r ht] at hpl; cases hpl
      rw [hpe]; dsimp only [threadPlan]; rw [flat_threadSteps_eq, len_thrEmList]; omega
  | some cur => cases cur <;> dsimp only <;> omega

theorem exDoneThr_of_emits {l : Launch Nat} {s : Config Nat}
    (inv : Inv (plan P (perThreadComp T hT P)) l s) {r : Fin W} {t : Fin T}
    (h : exitPos (decide (t.val < W)) 2 + 1 ≤ (progEmits s.history (thr r t.val)).length) :
    ExDoneThr s r t := by
  unfold ExDoneThr
  have := thrPos_ge_emits inv r t.isLt
  omega

theorem exDoneThr_of_none {s : Config Nat} {r : Fin W} {t : Fin T}
    (h : s.pc (thr r t.val) = none) : ExDoneThr s r t := by
  unfold ExDoneThr thrPos; rw [h]
  by_cases ht2 : t.val < W <;> simp [ht2, exitPos]

theorem pt_cta0_ftake (r : Fin W) :
    (flat ((ctaSteps P (perThreadComp T hT P) r 0).take 5)).length = 5 ∧
    (flat ((ctaSteps P (perThreadComp T hT P) r 0).take 6)).length = 6 ∧
    (flat ((ctaSteps P (perThreadComp T hT P) r 0).take 7)).length = 7 := by
  refine ⟨?_, flat_perThread_take6 (T := T) (hT := hT) (P := P) r, flat_perThread_take7 (T := T) (hT := hT) (P := P) r⟩
  simp [ctaSteps, pre, perThreadComp, perThreadCta0, mainSteps, flat, Step.emits, ev]

theorem pt_cta0_len7 (r : Fin W) : 7 ≤ (ctaSteps P (perThreadComp T hT P) r 0).length := by
  simp [ctaSteps, pre, perThreadComp, perThreadCta0, mainSteps]

theorem pt_cta0_flat_ge (r : Fin W) : 7 ≤ (flat (ctaSteps P (perThreadComp T hT P) r 0)).length := by
  have h := flat_take_mono (ctaSteps P (perThreadComp T hT P) r 0) (pt_cta0_len7 (T := T) (hT := hT) (P := P) r)
  rw [List.take_length, flat_perThread_take7] at h
  exact h

theorem pt_seg_cta (r : Fin W) (pid : Fin 2) (pc : Nat) :
    ((d2Launch P (perThreadComp T hT P) reach w).program (cta r pid)).segment pc =
      segAt ⟨ctaSteps P (perThreadComp T hT P) r pid, writeback P r pid⟩ pc := by
  rw [seg_eq, plan_cta]; rfl

theorem pt_cursor_cta (r : Fin W) (pid : Fin 2) (pc : Nat) (σ : DistState) :
    (((d2Launch P (perThreadComp T hT P) reach w).program (cta r pid)).next pc σ).cursor =
      match (ctaSteps P (perThreadComp T hT P) r pid)[pc]? with
      | some st => some (.waiting st.head st.tail (fun _ => pc + 1))
      | none => none := by
  show (match plan P (perThreadComp T hT P) (cta r pid) with
    | none => Next.finish
    | some pl => match pl.steps[pc]? with
      | some st => .emitGroup st.head st.tail (fun _ => pc + 1)
      | none => .finish).cursor = _
  rw [plan_cta]; dsimp only
  cases (ctaSteps P (perThreadComp T hT P) r pid)[pc]? <;> rfl

theorem pt_seg_thr (r : Fin W) {t : Nat} (ht : t < T) (pc : Nat) :
    ((d2Launch P (perThreadComp T hT P) reach w).program (thr r t)).segment pc =
      segAt (threadPlan T P r t) pc := by
  rw [seg_eq, plan_thr r ht]; rfl

theorem pt_cursor_thr (r : Fin W) {t : Nat} (ht : t < T) (pc : Nat) (σ : DistState) :
    (((d2Launch P (perThreadComp T hT P) reach w).program (thr r t)).next pc σ).cursor =
      match (threadSteps T P r t)[pc]? with
      | some st => some (.waiting st.head st.tail (fun _ => pc + 1))
      | none => none := by
  show (match plan P (perThreadComp T hT P) (thr r t) with
    | none => Next.finish
    | some pl => match pl.steps[pc]? with
      | some st => .emitGroup st.head st.tail (fun _ => pc + 1)
      | none => .finish).cursor = _
  rw [plan_thr r ht]; dsimp only [threadPlan]
  cases (threadSteps T P r t)[pc]? <;> rfl

/-- Classification of CTA `(r, pid)`'s segments under `perThreadComp`. -/
theorem pt_cta_seg_kinds (r : Fin W) (pid : Fin 2) {pc : Nat}
    (hpc : pc ≤ (ctaSteps P (perThreadComp T hT P) r pid).length) :
    (pc < (ctaSteps P (perThreadComp T hT P) r pid).length ∧ ¬ (pid = 0 ∧ pc = 6) ∧
      ∀ σ, (segAt ⟨ctaSteps P (perThreadComp T hT P) r pid, writeback P r pid⟩ pc).run σ = some σ) ∨
    (pid = 0 ∧ pc = 6 ∧
      segAt ⟨ctaSteps P (perThreadComp T hT P) r pid, writeback P r pid⟩ pc = scanSeg P r) ∨
    (pc = (ctaSteps P (perThreadComp T hT P) r pid).length ∧
      segAt ⟨ctaSteps P (perThreadComp T hT P) r pid, writeback P r pid⟩ pc = writeback P r pid) := by
  have hplen : (pre (perThreadComp T hT P) r pid).length = if pid = 0 then 6 else 0 := by
    by_cases h : pid = 0 <;> simp [pre, h, perThreadComp, len_perThreadCta0]
  by_cases hlt : pc < (ctaSteps P (perThreadComp T hT P) r pid).length
  · by_cases hpre : pc < (pre (perThreadComp T hT P) r pid).length
    · have hpid : pid = 0 := by by_contra h; simp [pre, h] at hpre
      subst hpid
      have h6 : pc < 6 := by simpa [pre, perThreadComp, len_perThreadCta0] using hpre
      interval_cases pc <;>
        simp [segAt, ctaSteps, pre, perThreadComp, perThreadCta0, ev, idleSeg]
    · push Not at hpre
      obtain ⟨st, hst⟩ : ∃ st, (ctaSteps P (perThreadComp T hT P) r pid)[pc]? = some st :=
        ⟨_, List.getElem?_eq_getElem hlt⟩
      have hseg : segAt ⟨ctaSteps P (perThreadComp T hT P) r pid, writeback P r pid⟩ pc = st.seg := by
        simp [segAt, hst]
      rw [hseg]
      have hget := hst
      simp only [ctaSteps] at hget
      rw [List.getElem?_append_right hpre] at hget
      obtain ⟨j, hj⟩ : ∃ j, pc - (pre (perThreadComp T hT P) r pid).length = j := ⟨_, rfl⟩
      rw [hj] at hget
      match j, hj with
      | 0, hj =>
        simp only [mainSteps, List.getElem?_cons_zero, Option.some.injEq] at hget
        subst hget
        by_cases hpid : pid = 0
        · subst hpid
          have h6 : pc = 6 := by have := hplen; simp at this; omega
          exact .inr (.inl ⟨rfl, h6, by simp [first, perThreadComp]⟩)
        · refine .inl ⟨hlt, fun h => hpid h.1, fun σ => ?_⟩
          simp [first, hpid, idleSeg]
      | 1, hj =>
        simp only [mainSteps, List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hget
        subst hget
        refine .inl ⟨hlt, ?_, fun σ => rfl⟩
        rintro ⟨rfl, h⟩; have := hplen; simp at this; omega
      | j + 2, hj =>
        simp only [mainSteps, List.getElem?_cons_succ] at hget
        have hmem := List.mem_of_getElem? hget
        have hne : ¬ (pid = 0 ∧ pc = 6) := by
          rintro ⟨rfl, h⟩; have := hplen; simp at this; omega
        simp only [getSteps, quietStep, List.mem_append, List.mem_map, List.mem_cons,
          List.not_mem_nil, or_false] at hmem
        rcases hmem with ⟨k, -, rfl⟩ | rfl | rfl | rfl <;>
          exact .inl ⟨hlt, hne, fun σ => rfl⟩
  · have he : pc = (ctaSteps P (perThreadComp T hT P) r pid).length := by omega
    refine .inr (.inr ⟨he, ?_⟩)
    simp [segAt, List.getElem?_eq_none (by omega : (ctaSteps P (perThreadComp T hT P) r pid).length ≤ pc)]

/-- Classification of thread `thr r t`'s segments: either idle (with emission length ≠ `exitPos _ 2`
when `pc < len`) or `exchThreadSeg` (at `pc = 7` / `pc = 5`, with emission length = `exitPos _ 2`). -/
theorem pt_thr_seg_kinds (r : Fin W) (t : Nat) {pc : Nat}
    (hpc : pc ≤ (threadSteps T P r t).length) :
    (pc < (threadSteps T P r t).length ∧
      (flat ((threadSteps T P r t).take pc)).length ≠ exitPos (decide (t < W)) 2 ∧
      ∀ σ, (segAt (threadPlan T P r t) pc).run σ = some σ) ∨
    (pc < (threadSteps T P r t).length ∧
      (flat ((threadSteps T P r t).take pc)).length = exitPos (decide (t < W)) 2 ∧
      segAt (threadPlan T P r t) pc = exchThreadSeg T P r t) ∨
    (pc = (threadSteps T P r t).length ∧
      ∀ σ, (segAt (threadPlan T P r t) pc).run σ = some σ) := by
  by_cases hlt : pc < (threadSteps T P r t).length
  · by_cases ht2 : t < W
    · rw [len_threadSteps, if_pos ht2] at hlt
      interval_cases pc <;>
        simp [segAt, threadPlan, threadSteps, threadK11, threadExch, ht2, flat, Step.emits, ev,
          idleSeg, exitPos]
    · rw [len_threadSteps, if_neg ht2] at hlt
      interval_cases pc <;>
        simp [segAt, threadPlan, threadSteps, threadK11, threadExch, ht2, flat, Step.emits, ev,
          idleSeg, exitPos]
  · have he : pc = (threadSteps T P r t).length := by omega
    refine .inr (.inr ⟨he, fun σ => ?_⟩)
    simp [segAt, threadPlan, List.getElem?_eq_none (by omega : (threadSteps T P r t).length ≤ pc), idleSeg]

/-- Firing any thread step `pc` cannot cross the `ExDoneThr` threshold `2 * exitPos _ 2 + 1` from
below (because `exchThreadSeg` runs as a segment step before `pc = 7` / `pc = 5` fires). -/
theorem pt_thr_fire_no_cross (r : Fin W) (t : Nat) {pc : Nat}
    (hlt : pc < (threadSteps T P r t).length)
    (hbefore : 2 * (flat ((threadSteps T P r t).take pc)).length + 1 < 2 * exitPos (decide (t < W)) 2 + 1) :
    2 * (flat ((threadSteps T P r t).take (pc + 1))).length < 2 * exitPos (decide (t < W)) 2 + 1 := by
  by_cases ht2 : t < W
  · rw [len_threadSteps, if_pos ht2] at hlt
    interval_cases pc <;>
      simp [threadSteps, threadK11, threadExch, ht2, flat, Step.emits, ev, exitPos] at hbefore ⊢
  · rw [len_threadSteps, if_neg ht2] at hlt
    interval_cases pc <;>
      simp [threadSteps, threadK11, threadExch, ht2, flat, Step.emits, ev, exitPos] at hbefore ⊢

/-- Once CTA `(d, pid)` has passed its first grid wait under `perThreadComp`, it issued that wait. -/
theorem wait1_at_pt {l : Launch Nat} {s : Config Nat}
    (inv : Inv (plan P (perThreadComp T hT P)) l s) {d : Fin W} {pid : Fin 2}
    (hlen : (flat (pre (perThreadComp T hT P) d pid)).length + 2 ≤ (progEmits s.history (cta d pid)).length) :
    ∃ wt < s.history.length, (s.history[wt]? >>= Occurrence.event?) =
      some (cta d pid, .wait (gridBar d) .ge 2 (.atomic .gpu .acquire)) := by
  have hn : (flat (pre (perThreadComp T hT P) d pid)).length + 1 <
      (progEmits (s.history.take s.history.length) (cta d pid)).length := by
    rw [List.take_length]; omega
  obtain ⟨wt, hwt, he⟩ := issued_of_lt hn
  refine ⟨wt, hwt, ?_⟩
  have hp : progEmits (s.history.take s.history.length) (cta d pid) <+:
      flat (ctaSteps P (perThreadComp T hT P) d pid) := by
    rw [List.take_length]; exact progEmits_prefix_flat inv (plan_cta P (perThreadComp T hT P) d pid)
  have h1 : (progEmits (s.history.take s.history.length) (cta d pid))[(flat (pre (perThreadComp T hT P) d pid)).length + 1]? =
      some (emitE (cta d pid) (.wait (gridBar d) .ge 2 (.atomic .gpu .acquire))) := by
    obtain ⟨t, ht⟩ := hp
    have hb := (flat_base P (perThreadComp T hT P) d pid).2
    rw [← ht, List.getElem?_append_left hn] at hb
    exact hb
  have h2 : (progEmits (s.history.take s.history.length) (cta d pid))[(flat (pre (perThreadComp T hT P) d pid)).length + 1] =
      emitE (cta d pid) (.wait (gridBar d) .ge 2 (.atomic .gpu .acquire)) := by
    rw [List.getElem?_eq_getElem hn] at h1
    exact Option.some.inj h1
  rw [he, h2]; rfl

/-- At its first grid arrival CTA 0 has issued at least 7 emissions (`6 + 1`). -/
theorem arrived_of_first_pt {sched : Schedule} {init : DistState} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    {r : Fin W} {j : Nat} (hj : FirstArrival f.history r j) :
    7 ≤ (progEmits (f.history.take (j + 1)) (cta r 0)).length := by
  obtain ⟨h6, y, hy, hyp⟩ := pt_first_len run hj
  obtain ⟨o, ho, hoe⟩ := Option.bind_eq_some_iff.mp hj.1
  rw [hy, Option.some.injEq] at ho; subst ho
  cases y with
  | segment => simp [Occurrence.event?] at hoe
  | delivered => simp [Occurrence.event?] at hoe
  | issued b x =>
    simp only [Occurrence.program?, Option.some.injEq] at hyp; subst hyp
    rw [progEmits_issued hy, List.length_append, List.length_singleton]; omega

theorem arrived_of_wait_pt {sched : Schedule} {init : DistState} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    {d : Fin W} {pid : Fin 2}
    (hlen : (flat (pre (perThreadComp T hT P) d pid)).length + 2 ≤ (progEmits f.history (cta d pid)).length) :
    ∃ wt < f.history.length, ∃ j₀ < wt, FirstArrival f.history d j₀ ∧
      (f.history[wt]? >>= Occurrence.event?) = some (cta d pid, .wait (gridBar d) .ge 2 (.atomic .gpu .acquire)) ∧
      7 ≤ (progEmits f.history (cta d 0)).length := by
  have inv := plan_inv (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P)) run
  obtain ⟨wt, hwt, he⟩ := wait1_at_pt inv hlen
  obtain ⟨j₀, hj₀, hfa, -⟩ := round1 (perThread_structural T hT P) run he (outSplitsCell 0 0)
  refine ⟨wt, hwt, j₀, hj₀, hfa, he, ?_⟩
  have h7 := arrived_of_first_pt run hfa
  have hp := (progEmits_take_prefix f.history (cta d 0) (j₀ + 1)).length_le
  omega

theorem pe_of_none_pt {l : Launch Nat} {s : Config Nat}
    (inv : Inv (plan P (perThreadComp T hT P)) l s) {d : Fin W} {pid : Fin 2}
    (h : s.pc (cta d pid) = none) :
    progEmits s.history (cta d pid) = flat (ctaSteps P (perThreadComp T hT P) d pid) := by
  have hc := inv.cursor (cta d pid); rw [h] at hc
  rcases hc with ⟨h0, -⟩ | ⟨pl, hpl, he⟩
  · rw [plan_cta] at h0; cases h0
  · rw [plan_cta] at hpl; cases hpl; exact he

theorem flat_pre_le_pt (d : Fin W) (pid : Fin 2) :
    (flat (pre (perThreadComp T hT P) d pid)).length + 2 ≤
      (flat (ctaSteps P (perThreadComp T hT P) d pid)).length := by
  simp only [ctaSteps, flat, List.flatMap_append, List.length_append]
  have := congrArg List.length (flat_main P d pid (first (perThreadComp T hT P) d pid))
  simp only [flat] at this
  rw [this]; simp

theorem arrived_of_none_pt {sched : Schedule} {init : DistState} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    {d : Fin W} {pid : Fin 2} (h : f.pc (cta d pid) = none) : 7 ≤ (progEmits f.history (cta d 0)).length := by
  have inv := plan_inv (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P)) run
  obtain ⟨-, -, -, -, -, -, h7⟩ := arrived_of_wait_pt run (d := d) (pid := pid)
    (by rw [pe_of_none_pt inv h]; exact flat_pre_le_pt d pid)
  exact h7

end pos

#axiomsClean thrPos_frame
/--
info: Trust assumptions used by thrPos_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions thrPos_frame
#axiomsClean thrPos_ge_emits
/--
info: Trust assumptions used by thrPos_ge_emits:
  none
-/
#guard_msgs in
#print_trust_assumptions thrPos_ge_emits
#axiomsClean exDoneThr_of_emits
/--
info: Trust assumptions used by exDoneThr_of_emits:
  none
-/
#guard_msgs in
#print_trust_assumptions exDoneThr_of_emits
#axiomsClean exDoneThr_of_none
/--
info: Trust assumptions used by exDoneThr_of_none:
  none
-/
#guard_msgs in
#print_trust_assumptions exDoneThr_of_none
#axiomsClean pt_cta0_ftake
/--
info: Trust assumptions used by pt_cta0_ftake:
  none
-/
#guard_msgs in
#print_trust_assumptions pt_cta0_ftake
#axiomsClean pt_cta0_len7
/--
info: Trust assumptions used by pt_cta0_len7:
  none
-/
#guard_msgs in
#print_trust_assumptions pt_cta0_len7
#axiomsClean pt_cta0_flat_ge
/--
info: Trust assumptions used by pt_cta0_flat_ge:
  none
-/
#guard_msgs in
#print_trust_assumptions pt_cta0_flat_ge
#axiomsClean pt_seg_cta
/--
info: Trust assumptions used by pt_seg_cta:
  none
-/
#guard_msgs in
#print_trust_assumptions pt_seg_cta
#axiomsClean pt_cursor_cta
/--
info: Trust assumptions used by pt_cursor_cta:
  none
-/
#guard_msgs in
#print_trust_assumptions pt_cursor_cta
#axiomsClean pt_seg_thr
/--
info: Trust assumptions used by pt_seg_thr:
  none
-/
#guard_msgs in
#print_trust_assumptions pt_seg_thr
#axiomsClean pt_cursor_thr
/--
info: Trust assumptions used by pt_cursor_thr:
  none
-/
#guard_msgs in
#print_trust_assumptions pt_cursor_thr
#axiomsClean pt_cta_seg_kinds
/--
info: Trust assumptions used by pt_cta_seg_kinds:
  none
-/
#guard_msgs in
#print_trust_assumptions pt_cta_seg_kinds
#axiomsClean pt_thr_seg_kinds
/--
info: Trust assumptions used by pt_thr_seg_kinds:
  none
-/
#guard_msgs in
#print_trust_assumptions pt_thr_seg_kinds
#axiomsClean pt_thr_fire_no_cross
/--
info: Trust assumptions used by pt_thr_fire_no_cross:
  none
-/
#guard_msgs in
#print_trust_assumptions pt_thr_fire_no_cross
#axiomsClean wait1_at_pt
/--
info: Trust assumptions used by wait1_at_pt:
  none
-/
#guard_msgs in
#print_trust_assumptions wait1_at_pt
#axiomsClean arrived_of_first_pt
/--
info: Trust assumptions used by arrived_of_first_pt:
  none
-/
#guard_msgs in
#print_trust_assumptions arrived_of_first_pt
#axiomsClean arrived_of_wait_pt
/--
info: Trust assumptions used by arrived_of_wait_pt:
  none
-/
#guard_msgs in
#print_trust_assumptions arrived_of_wait_pt
#axiomsClean pe_of_none_pt
/--
info: Trust assumptions used by pe_of_none_pt:
  none
-/
#guard_msgs in
#print_trust_assumptions pe_of_none_pt
#axiomsClean flat_pre_le_pt
/--
info: Trust assumptions used by flat_pre_le_pt:
  none
-/
#guard_msgs in
#print_trust_assumptions flat_pre_le_pt
#axiomsClean arrived_of_none_pt
/--
info: Trust assumptions used by arrived_of_none_pt:
  none
-/
#guard_msgs in
#print_trust_assumptions arrived_of_none_pt

end VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.PerThreadHeadline
