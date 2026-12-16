import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.PerThreadBehaves
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.FinalMemory
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.FixedPartWitness
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # D2 (#1507), Milestone 3: final memory, `Headline`, concrete witnesses, and negative controls

Proves the full D2 `Headline` directly for the per-thread SIMT component `perThreadComp T hT P`
(`T ≥ 2`, zero serial K11 ordering assumed between threads, zero `CountingEdge`s):

- `perThread_memInv_run`: run-inductive final-memory invariant `PTMemInv` with per-thread
  exchange completion `ExDoneThr T s r t` and CTA 0 scan completion `ScDonePT T hT P s r`.
- `perThread_final_post`: every completed run from `D2Pre` ends in `Postcondition P init f`.
- `perThread_dataContract`: the component's `DataContract` at CTA 0's first grid arrival.
- `perThread_headline`: `Headline P (perThreadComp T hT P) reach w` for every `T ≥ 2`, `P`,
  `reach`, and `w`.
- `perThread_p1_t2_headline`, `perThread_p1_t4_headline`: concrete non-vacuous witnesses on
  `Collapsed.P1` at `T = 2` and `T = 4`.
- Must-fail negative controls:
  1. `noExitJoin_not_behaves`: removing CTA 0's round-2 `ctaExit` wait after Exchange breaks
     `Meta.Behaves` (a lagging thread executes `exchThreadSeg` into `.global 0` strictly after
     rank 0's `FirstArrival`).
  2. `noK11Wait_not_behaves`: removing K11 #2's consumption wait (`conE_thr`/`conS_thr`) breaks
     `Meta.Behaves` (rank 0 reaches `FirstArrival` strictly before rank 1's threads run
     `exchThreadSeg` into `.global 0`). -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.PerThreadHeadline
open VeriTile.Dist VeriTile.Triton PlanLaunch OffsetLayout LaunchModel FixedPart Collapsed
open VeriTile.Dist.Frontend.RegionHandoff
open VeriTile.Bench.AllToAllVdev2DOffset.PerThreadModel
open VeriTile.Bench.AllToAllVdev2DOffset.PerThreadBehaves
open VeriTile.Bench.AllToAllVdev2DOffset.FinalMemory
attribute [local instance] Classical.propDecidable

open private deliverMemory bumpMem from VeriTile.Dist.Exec

/-! ## 1. Positions, segment kinds, and barrier order for `perThreadComp` -/

section pos
variable {T : Nat} {hT : 2 ≤ T} {P : Params} {reach : ShmemReach} {w : CellWrites}

/-- Fine-grained progress position of thread `thr r t`:
`2 * emits` when ready, `2 * emits + 1` when waiting, and `2 * total + 2` once finished. -/
def thrPos (s : Config Nat) (r : Fin 2) (t : Nat) : Nat :=
  match s.pc (thr r t) with
  | none => 2 * (if t < 2 then 18 else 10) + 2
  | some (.ready _) => 2 * (progEmits s.history (thr r t)).length
  | some (.waiting ..) => 2 * (progEmits s.history (thr r t)).length + 1

/-- Thread `thr r t` has executed its strided exchange segment `exchThreadSeg T P r t.val`. -/
def ExDoneThr (s : Config Nat) (r : Fin 2) (t : Fin T) : Prop :=
  2 * exitPos (decide (t.val < 2)) 2 + 1 ≤ thrPos s r t.val

/-- CTA 0 of rank `r` has executed `scanSeg P r` (at `pc = 6`, after 6 component emissions). -/
def ScDonePT (T : Nat) (hT : 2 ≤ T) (P : Params) (s : Config Nat) (r : Fin 2) : Prop :=
  13 ≤ pos P (perThreadComp T hT P) s r 0

theorem thrPos_frame {s u : Config Nat} {r : Fin 2} {t : Nat}
    (hpc : u.pc (thr r t) = s.pc (thr r t))
    (hpe : progEmits u.history (thr r t) = progEmits s.history (thr r t)) :
    thrPos u r t = thrPos s r t := by
  unfold thrPos; rw [hpc, hpe]

theorem thrPos_ge_emits {l : Launch Nat} {s : Config Nat}
    (inv : Inv (plan P (perThreadComp T hT P)) l s) (r : Fin 2) {t : Nat} (ht : t < T) :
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
    (inv : Inv (plan P (perThreadComp T hT P)) l s) {r : Fin 2} {t : Fin T}
    (h : exitPos (decide (t.val < 2)) 2 + 1 ≤ (progEmits s.history (thr r t.val)).length) :
    ExDoneThr s r t := by
  unfold ExDoneThr
  have := thrPos_ge_emits inv r t.isLt
  omega

theorem exDoneThr_of_none {s : Config Nat} {r : Fin 2} {t : Fin T}
    (h : s.pc (thr r t.val) = none) : ExDoneThr s r t := by
  unfold ExDoneThr thrPos; rw [h]
  by_cases ht2 : t.val < 2 <;> simp [ht2, exitPos]

theorem pt_cta0_ftake (r : Fin 2) :
    (flat ((ctaSteps P (perThreadComp T hT P) r 0).take 5)).length = 5 ∧
    (flat ((ctaSteps P (perThreadComp T hT P) r 0).take 6)).length = 6 ∧
    (flat ((ctaSteps P (perThreadComp T hT P) r 0).take 7)).length = 7 := by
  refine ⟨?_, flat_perThread_take6 (T := T) (hT := hT) (P := P) r, flat_perThread_take7 (T := T) (hT := hT) (P := P) r⟩
  simp [ctaSteps, pre, perThreadComp, perThreadCta0, mainSteps, flat, Step.emits, ev]

theorem pt_cta0_len7 (r : Fin 2) : 7 ≤ (ctaSteps P (perThreadComp T hT P) r 0).length := by
  simp [ctaSteps, pre, perThreadComp, perThreadCta0, mainSteps]

theorem pt_cta0_flat_ge (r : Fin 2) : 7 ≤ (flat (ctaSteps P (perThreadComp T hT P) r 0)).length := by
  have h := flat_take_mono (ctaSteps P (perThreadComp T hT P) r 0) (pt_cta0_len7 (T := T) (hT := hT) (P := P) r)
  rw [List.take_length, flat_perThread_take7] at h
  exact h

theorem pt_seg_cta (r pid : Fin 2) (pc : Nat) :
    ((d2Launch P (perThreadComp T hT P) reach w).program (cta r pid)).segment pc =
      segAt ⟨ctaSteps P (perThreadComp T hT P) r pid, writeback P r pid⟩ pc := by
  rw [seg_eq, plan_cta]; rfl

theorem pt_cursor_cta (r pid : Fin 2) (pc : Nat) (σ : DistState) :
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

theorem pt_seg_thr (r : Fin 2) {t : Nat} (ht : t < T) (pc : Nat) :
    ((d2Launch P (perThreadComp T hT P) reach w).program (thr r t)).segment pc =
      segAt (threadPlan T P r t) pc := by
  rw [seg_eq, plan_thr r ht]; rfl

theorem pt_cursor_thr (r : Fin 2) {t : Nat} (ht : t < T) (pc : Nat) (σ : DistState) :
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
theorem pt_cta_seg_kinds (r pid : Fin 2) {pc : Nat}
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
theorem pt_thr_seg_kinds (r : Fin 2) (t : Nat) {pc : Nat}
    (hpc : pc ≤ (threadSteps T P r t).length) :
    (pc < (threadSteps T P r t).length ∧
      (flat ((threadSteps T P r t).take pc)).length ≠ exitPos (decide (t < 2)) 2 ∧
      ∀ σ, (segAt (threadPlan T P r t) pc).run σ = some σ) ∨
    (pc < (threadSteps T P r t).length ∧
      (flat ((threadSteps T P r t).take pc)).length = exitPos (decide (t < 2)) 2 ∧
      segAt (threadPlan T P r t) pc = exchThreadSeg T P r t) ∨
    (pc = (threadSteps T P r t).length ∧
      ∀ σ, (segAt (threadPlan T P r t) pc).run σ = some σ) := by
  by_cases hlt : pc < (threadSteps T P r t).length
  · by_cases ht2 : t < 2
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
theorem pt_thr_fire_no_cross (r : Fin 2) (t : Nat) {pc : Nat}
    (hlt : pc < (threadSteps T P r t).length)
    (hbefore : 2 * (flat ((threadSteps T P r t).take pc)).length + 1 < 2 * exitPos (decide (t < 2)) 2 + 1) :
    2 * (flat ((threadSteps T P r t).take (pc + 1))).length < 2 * exitPos (decide (t < 2)) 2 + 1 := by
  by_cases ht2 : t < 2
  · rw [len_threadSteps, if_pos ht2] at hlt
    interval_cases pc <;>
      simp [threadSteps, threadK11, threadExch, ht2, flat, Step.emits, ev, exitPos] at hbefore ⊢
  · rw [len_threadSteps, if_neg ht2] at hlt
    interval_cases pc <;>
      simp [threadSteps, threadK11, threadExch, ht2, flat, Step.emits, ev, exitPos] at hbefore ⊢

/-- Once CTA `(d, pid)` has passed its first grid wait under `perThreadComp`, it issued that wait. -/
theorem wait1_at_pt {l : Launch Nat} {s : Config Nat}
    (inv : Inv (plan P (perThreadComp T hT P)) l s) {d pid : Fin 2}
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
    {r : Fin 2} {j : Nat} (hj : FirstArrival f.history r j) :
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
    {d pid : Fin 2}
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
    (inv : Inv (plan P (perThreadComp T hT P)) l s) {d pid : Fin 2}
    (h : s.pc (cta d pid) = none) :
    progEmits s.history (cta d pid) = flat (ctaSteps P (perThreadComp T hT P) d pid) := by
  have hc := inv.cursor (cta d pid); rw [h] at hc
  rcases hc with ⟨h0, -⟩ | ⟨pl, hpl, he⟩
  · rw [plan_cta] at h0; cases h0
  · rw [plan_cta] at hpl; cases hpl; exact he

theorem flat_pre_le_pt (d pid : Fin 2) :
    (flat (pre (perThreadComp T hT P) d pid)).length + 2 ≤
      (flat (ctaSteps P (perThreadComp T hT P) d pid)).length := by
  simp only [ctaSteps, flat, List.flatMap_append, List.length_append]
  have := congrArg List.length (flat_main P d pid (first (perThreadComp T hT P) d pid))
  simp only [flat] at this
  rw [this]; simp

theorem arrived_of_none_pt {sched : Schedule} {init : DistState} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    {d pid : Fin 2} (h : f.pc (cta d pid) = none) : 7 ≤ (progEmits f.history (cta d 0)).length := by
  have inv := plan_inv (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P)) run
  obtain ⟨-, -, -, -, -, -, h7⟩ := arrived_of_wait_pt run (d := d) (pid := pid)
    (by rw [pe_of_none_pt inv h]; exact flat_pre_le_pt d pid)
  exact h7

end pos

/-! ## 2. The per-thread final-memory invariant `PTMemInv` -/

section inv
variable {T : Nat} {hT : 2 ≤ T} {P : Params} {reach : ShmemReach} {w : CellWrites}

/-- Index-table invariant for `perThreadComp`: each thread `thr r' t` owns its strided slice
`exWThread T P r' t.val` of `out_splits` and `source_offset`. -/
structure PTTabInv (T : Nat) (hT : 2 ≤ T) (P : Params) (s : Config Nat) : Prop where
  outs : ∀ r' : Fin 2, ∀ t : Fin T, ExDoneThr s r' t → ∀ d : Fin 2, ∀ k < P.nsplits,
    outSplitsCell d.val k ∈ exWThread T P r' t.val →
    ReadsNat s.mem (outSplitsCell d.val k) (P.route.outSplits P.inSplits d.val k)
  srcs : ∀ r' : Fin 2, ∀ t : Fin T, ExDoneThr s r' t → ∀ d : Fin 2, ∀ k < P.nsplits,
    srcOffCell d.val k ∈ exWThread T P r' t.val →
    (∀ pid, k ∈ P.tasks d pid → ¬ WbDone s d pid) →
    ReadsNat s.mem (srcOffCell d.val k) (P.route.srcOff P.inOff d.val k)
  wbs : ∀ d pid, WbDone s d pid → ∀ k ∈ P.tasks d pid,
    ReadsNat s.mem (srcOffCell d.val k) (P.localOff d.val k)
  locs : ∀ d : Fin 2, ScDonePT T hT P s d → ∀ k < P.nsplits,
    ReadsNat s.mem (localOffCell d.val k) (P.localOff d.val k)

/-- Final-memory invariant for `perThreadComp`. -/
structure PTMemInv (T : Nat) (hT : 2 ≤ T) (P : Params) (init : DistState) (s : Config Nat) : Prop where
  frame : ∀ q, ¬ WrittenCell P q → s.mem.cell q = init.cell q
  vals : ∀ o ∈ s.pending, o.values = none
  recv : ∀ d pid k, k ∈ P.tasks d pid → Initiated P s d pid k →
    (∃ o ∈ s.pending, o.transfer = getT P d pid k) ∨ RowOk P init s.mem d k
  tab : PTTabInv T hT P s

theorem PTTabInv.transfer {s u : Config Nat} (ti : PTTabInv T hT P s)
    (hcell : ∀ d : Fin 2, ∀ k,
      u.mem.cell (outSplitsCell d.val k) = s.mem.cell (outSplitsCell d.val k) ∧
      u.mem.cell (srcOffCell d.val k) = s.mem.cell (srcOffCell d.val k) ∧
      u.mem.cell (localOffCell d.val k) = s.mem.cell (localOffCell d.val k))
    (hex : ∀ r' (t : Fin T), ExDoneThr u r' t → ExDoneThr s r' t)
    (hsc : ∀ d, ScDonePT T hT P u d → ScDonePT T hT P s d)
    (hwb : ∀ d pid, WbDone u d pid ↔ WbDone s d pid) : PTTabInv T hT P u where
  outs r' t he d k hk hm := readsNat_of_eq (hcell d k).1 (ti.outs r' t (hex r' t he) d k hk hm)
  srcs r' t he d k hk hm hn := readsNat_of_eq (hcell d k).2.1
    (ti.srcs r' t (hex r' t he) d k hk hm fun pid hkp hw => hn pid hkp ((hwb d pid).mpr hw))
  wbs d pid hw k hk := readsNat_of_eq (hcell d k).2.1 (ti.wbs d pid ((hwb d pid).mp hw) k hk)
  locs d hs k hk := readsNat_of_eq (hcell d k).2.2 (ti.locs d (hsc d hs) k hk)

theorem exWThread_subset_exW {r : Fin 2} {t : Nat} {q : Addr} (h : q ∈ exWThread T P r t) :
    q ∈ exW P r := by
  obtain ⟨idx, hidx, -, hq⟩ := h; exact ⟨idx, hidx, hq⟩

theorem exWThread_meta {r : Fin 2} {t : Nat} {q : Addr} (h : q ∈ exWThread T P r t) :
    MetaCell q :=
  exW_meta (exWThread_subset_exW h)

/-- Helper: every `(d, k)` with `k < P.nsplits` belongs to `exWThread` of its unique sender
`(r', t)` where `r'.val = taskPeer k`. -/
theorem exWThread_owner_out (hTpos : 0 < T) {d : Fin 2} {k : Nat} (hk : k < P.nsplits) :
    ∃ r' : Fin 2, ∃ t : Fin T, P.route.taskPeer k = r'.val ∧
      outSplitsCell d.val k ∈ exWThread T P r' t.val := by
  let r' : Fin 2 := ⟨P.route.taskPeer k, (P.route.task_decode hk).1⟩
  have hmem : outSplitsCell d.val k ∈ exW P r' := (exW_out hk).mpr rfl
  rw [← exchThread_cover hTpos P r', Set.mem_iUnion] at hmem
  obtain ⟨t, hmt⟩ := hmem
  exact ⟨r', t, rfl, hmt⟩

theorem exWThread_owner_src (hTpos : 0 < T) {d : Fin 2} {k : Nat} (hk : k < P.nsplits) :
    ∃ r' : Fin 2, ∃ t : Fin T, P.route.taskPeer k = r'.val ∧
      srcOffCell d.val k ∈ exWThread T P r' t.val := by
  let r' : Fin 2 := ⟨P.route.taskPeer k, (P.route.task_decode hk).1⟩
  have hmem : srcOffCell d.val k ∈ exW P r' := (exW_src hk).mpr rfl
  rw [← exchThread_cover hTpos P r', Set.mem_iUnion] at hmem
  obtain ⟨t, hmt⟩ := hmem
  exact ⟨r', t, rfl, hmt⟩

/-- Every group firing in `perThreadComp` only writes `entW`, `extW`, or `flag` words. -/
theorem pt_fire_mem {init : DistState} {sched : Schedule} {s : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched s)
    {a : Agent} {h : Emission} {tl : List Emission} {k} {final : Machine} {values}
    (atPC : s.pc a = some (.waiting h tl k))
    (events : FireGroup (d2Launch P (perThreadComp T hT P) reach w) a s.toMachine (h :: tl) final values)
    {q : Addr} (hq : (∀ r, q ≠ entW r) ∧ (∀ r, q ≠ extW r) ∧ (∀ d e, q ≠ flag d e)) :
    final.mem.cell q = s.mem.cell q := by
  rcases pt_group_cases run atPC with
    (⟨r, rfl, rfl, rfl⟩ |
     ⟨r, rnd, -, rfl, rfl, rfl⟩ |
     ⟨r, t, rnd, -, rfl, rfl, rfl⟩ |
     ⟨r, t, rfl, rfl, rfl⟩) |
    (⟨r, t, rfl, rfl, rfl⟩ |
     ⟨r, t, rfl, rfl, rfl⟩ |
     hno)
  · obtain ⟨old, -, hmem, -⟩ := fireGroup_addWord events
    rw [hmem]; exact w.read_other _ _ _ _ (hq.1 r)
  · obtain ⟨-, -, -, hmem, -⟩ := fireGroup_waitWord events; rw [hmem]
  · obtain ⟨-, -, -, hmem, -⟩ := fireGroup_waitWord events; rw [hmem]
  · obtain ⟨old, -, hmem, -⟩ := fireGroup_addWord events
    rw [hmem]; exact w.read_other _ _ _ _ (hq.2.1 r)
  · obtain ⟨-, hmem, -⟩ := fireGroup_cas events
    rw [hmem]; exact w.read_other _ _ _ _ (hq.2.2 t r)
  · obtain ⟨-, hmem, -⟩ := fireGroup_cas events
    rw [hmem]; exact w.read_other _ _ _ _ (hq.2.2 r t)
  · obtain ⟨hmem, -⟩ := fireGroup_noPad events hno; rw [hmem]

/-! ### Segment steps -/

theorem pt_memInv_seg {init : DistState} (hpre : D2Pre P init) {sched : Schedule} {s : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched s)
    (mi : PTMemInv T hT P init s) {a : Agent} {pc : Nat} {seg : Segment} {mem : DistState}
    (atPC : s.pc a = some (.ready pc))
    (code : seg = ((d2Launch P (perThreadComp T hT P) reach w).program a).segment pc)
    (success : seg.run s.mem = some mem) :
    PTMemInv T hT P init { s with
      mem := mem
      history := s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)]
      pc := Function.update s.pc a
        (((d2Launch P (perThreadComp T hT P) reach w).program a).next pc s.mem).cursor } := by
  have inv := plan_inv (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P)) run
  have hc := inv.cursor a; rw [atPC] at hc
  obtain ⟨pl, hpl, hle, hpe0⟩ := hc
  set u : Config Nat := { s with
      mem := mem
      history := s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)]
      pc := Function.update s.pc a
        (((d2Launch P (perThreadComp T hT P) reach w).program a).next pc s.mem).cursor } with hu
  have hpe : ∀ b, progEmits u.history b = progEmits s.history b := fun b => by simp [hu, progEmits]
  have hpend : u.pending = s.pending := rfl
  have recv_of : (∀ d : Fin 2, ∀ k i, u.mem.cell (recvCell d.val (P.localOff d.val k + i)) =
      s.mem.cell (recvCell d.val (P.localOff d.val k + i))) →
      ∀ d pid' k, k ∈ P.tasks d pid' → Initiated P u d pid' k →
        (∃ o ∈ u.pending, o.transfer = getT P d pid' k) ∨ RowOk P init u.mem d k := by
    intro hrc d pid' k hk hi
    rcases mi.recv d pid' k hk (by simpa [Initiated, hpe] using hi) with h | h
    · exact .inl h
    · exact .inr fun i hi => (hrc d k i).trans (h i hi)
  cases ha : ctaOf a with
  | none =>
    cases hth : thrOf T a with
    | none => rw [plan_other ha hth] at hpl; cases hpl
    | some rt =>
      obtain ⟨r, t⟩ := rt
      obtain rfl := thrOf_eq_some hth
      rw [plan_thr r t.isLt] at hpl; cases hpl
      dsimp only [threadPlan] at hle hpe0
      rw [pt_seg_thr r t.isLt] at code; subst code
      have hcta_pc : ∀ r' pid', u.pc (cta r' pid') = s.pc (cta r' pid') := fun r' pid' => by
        simp only [hu]; exact Function.update_of_ne (Ne.symm (thr_ne_cta r r' pid' t.val)) _ _
      have hcta_pos : ∀ r' pid', pos P (perThreadComp T hT P) u r' pid' =
          pos P (perThreadComp T hT P) s r' pid' :=
        fun r' pid' => pos_frame (hcta_pc r' pid') (hpe _)
      have hwb : ∀ r' pid', WbDone u r' pid' ↔ WbDone s r' pid' := fun r' pid' => by
        unfold WbDone; rw [hcta_pc]
      have hsc : ∀ d, ScDonePT T hT P u d → ScDonePT T hT P s d := fun d h => by
        unfold ScDonePT at h ⊢; rwa [hcta_pos] at h
      have hoth_thr : ∀ r' (t' : Fin T), ¬ (r' = r ∧ t' = t) →
          u.pc (thr r' t'.val) = s.pc (thr r' t'.val) := by
        intro r' t' hne
        exact Function.update_of_ne (fun h => hne (by obtain ⟨h1, h2⟩ := thr_inj.mp h; exact ⟨h1, Fin.ext h2⟩)) _ _
      have hoth_tpos : ∀ r' (t' : Fin T), ¬ (r' = r ∧ t' = t) →
          thrPos u r' t'.val = thrPos s r' t'.val :=
        fun r' t' hne => thrPos_frame (hoth_thr r' t' hne) (hpe _)
      have htpos_s : thrPos s r t.val = 2 * (flat ((threadSteps T P r t.val).take pc)).length := by
        unfold thrPos; rw [atPC]; dsimp only; rw [hpe0]
      have hcur_lt : pc < (threadSteps T P r t.val).length →
          thrPos u r t.val = 2 * (flat ((threadSteps T P r t.val).take pc)).length + 1 := by
        intro hlt
        obtain ⟨st, hst⟩ : ∃ st, (threadSteps T P r t.val)[pc]? = some st := ⟨_, List.getElem?_eq_getElem hlt⟩
        have hpcu : u.pc (thr r t.val) = some (.waiting st.head st.tail (fun _ => pc + 1)) := by
          simp only [hu, Function.update_self, pt_cursor_thr r t.isLt, hst]
        unfold thrPos; rw [hpcu]; dsimp only; rw [hpe, hpe0]
      rcases pt_thr_seg_kinds r t.val hle with ⟨hlt, hne, hrun⟩ | ⟨hlt, heq_em, hsg⟩ | ⟨heq_len, hrun⟩
      · -- idle thread segment (not at `exchThreadSeg`)
        rw [hrun, Option.some.injEq] at success
        have hmem : u.mem = s.mem := success.symm
        have htpos_u := hcur_lt hlt
        refine ⟨fun q hq => by rw [hmem]; exact mi.frame q hq, by rw [hpend]; exact mi.vals,
          recv_of (fun d k i => by rw [hmem]), ?_⟩
        refine mi.tab.transfer (fun d k => ⟨by rw [hmem], by rw [hmem], by rw [hmem]⟩)
          (fun r' t' he => ?_) hsc hwb
        by_cases hrt : r' = r ∧ t' = t
        · obtain ⟨rfl, rfl⟩ := hrt; unfold ExDoneThr at he ⊢; omega
        · unfold ExDoneThr at he ⊢; rwa [hoth_tpos r' t' hrt] at he
      · -- `exchThreadSeg T P r t.val`
        rw [hsg] at success
        simp only [exchThreadSeg, copySegThread, Option.some.injEq] at success
        have hvis : ∀ q ∈ exWThread T P r t.val, ViewName.Visible (thr r t.val) q := fun q hq => by
          obtain ⟨idx, -, -, hq | hq⟩ := hq <;> exact hq ▸ ViewName.visible_global _ _ _ _
        have hcell : ∀ q, u.mem.cell q =
            if q ∈ exWThread T P r t.val then s.mem.cell (exSrc P r q) else s.mem.cell q := by
          intro q; show mem.cell q = _; rw [← success]; exact copySegThread_cell _ _ _ _ _ q hvis
        have hnowb : ∀ d pid', WbDone s d pid' → False := by
          intro d pid' hw
          have h7 := arrived_of_none_pt run hw
          have hko := k11_order_perThread hpre run (d := d) (by omega) r t
          rw [hpe0, heq_em] at hko; omega
        have hfr := mi.frame
        have hin := in_reads hpre hfr
        refine ⟨fun q hq => ?_, by rw [hpend]; exact mi.vals, recv_of (fun d k i => ?_), ?_⟩
        · rw [hcell, if_neg (fun h => hq (metaCell_written (exWThread_meta h)))]; exact hfr q hq
        · rw [hcell, if_neg]
          rintro ⟨idx, -, -, h | h⟩ <;> simp [recvCell, outSplitsCell, srcOffCell] at h
        · refine ⟨fun r' t' he d k hk hmem => ?_, fun r' t' he d k hk hmem hn => ?_,
            fun d pid' hw => (hnowb d pid' ((hwb d pid').mp hw)).elim, fun d hs k hk => ?_⟩
          · by_cases hrt : r' = r ∧ t' = t
            · obtain ⟨rfl, rfl⟩ := hrt
              have hp : P.route.taskPeer k = r'.val := (exW_out hk).mp (exWThread_subset_exW hmem)
              rw [ReadsNat, hcell, if_pos hmem, exSrc_out]
              have := (hin r' (P.route.sendIdx d.val (P.route.taskExpert k))).1
              unfold ReadsNat at this; rw [← hp] at this ⊢; exact this
            · have hex : ExDoneThr s r' t' := by
                unfold ExDoneThr at he ⊢; rwa [← hoth_tpos r' t' hrt]
              rw [ReadsNat, hcell, if_neg]
              · exact mi.tab.outs r' t' hex d k hk hmem
              · intro hmem2
                obtain ⟨hr, ht⟩ := exchThread_unique_writer hmem hmem2
                exact hrt ⟨hr, Fin.ext ht⟩
          · by_cases hrt : r' = r ∧ t' = t
            · obtain ⟨rfl, rfl⟩ := hrt
              have hp : P.route.taskPeer k = r'.val := (exW_src hk).mp (exWThread_subset_exW hmem)
              rw [ReadsNat, hcell, if_pos hmem, exSrc_src]
              have := (hin r' (P.route.sendIdx d.val (P.route.taskExpert k))).2
              unfold ReadsNat at this; rw [← hp] at this ⊢; exact this
            · have hex : ExDoneThr s r' t' := by
                unfold ExDoneThr at he ⊢; rwa [← hoth_tpos r' t' hrt]
              rw [ReadsNat, hcell, if_neg]
              · exact mi.tab.srcs r' t' hex d k hk hmem fun pid' hkp hw => hn pid' hkp ((hwb d pid').mpr hw)
              · intro hmem2
                obtain ⟨hr, ht⟩ := exchThread_unique_writer hmem hmem2
                exact hrt ⟨hr, Fin.ext ht⟩
          · rw [ReadsNat, hcell, if_neg]
            · exact mi.tab.locs d (hsc d hs) k hk
            · rintro ⟨idx, -, -, h | h⟩ <;> simp [localOffCell, outSplitsCell, srcOffCell] at h
      · -- final idle segment of `thr r t.val` (`pc = len`, thread has already exited Region 2!)
        rw [hrun, Option.some.injEq] at success
        have hmem : u.mem = s.mem := success.symm
        have hex_already : ExDoneThr s r t := by
          unfold ExDoneThr; rw [htpos_s, heq_len, List.take_length, flat_threadSteps_eq, len_thrEmList]
          by_cases ht2 : t.val < 2 <;> simp [ht2, exitPos]
        refine ⟨fun q hq => by rw [hmem]; exact mi.frame q hq, by rw [hpend]; exact mi.vals,
          recv_of (fun d k i => by rw [hmem]), ?_⟩
        refine mi.tab.transfer (fun d k => ⟨by rw [hmem], by rw [hmem], by rw [hmem]⟩)
          (fun r' t' he => ?_) hsc hwb
        by_cases hrt : r' = r ∧ t' = t
        · obtain ⟨rfl, rfl⟩ := hrt; exact hex_already
        · unfold ExDoneThr at he ⊢; rwa [hoth_tpos r' t' hrt] at he
  | some rp =>
    obtain ⟨r, pid⟩ := rp
    obtain rfl := ctaOf_eq_some ha
    rw [plan_cta] at hpl; cases hpl
    dsimp only at hle hpe0
    change pc ≤ (ctaSteps P (perThreadComp T hT P) r pid).length at hle
    change progEmits s.history (cta r pid) = flat ((ctaSteps P (perThreadComp T hT P) r pid).take pc) at hpe0
    rw [pt_seg_cta] at code; subst code
    have hthr_pc : ∀ r' t', u.pc (thr r' t') = s.pc (thr r' t') := fun r' t' => by
      simp only [hu]; exact Function.update_of_ne (thr_ne_cta r' r pid t') _ _
    have hex_keep : ∀ r' (t' : Fin T), ExDoneThr u r' t' → ExDoneThr s r' t' := fun r' t' h => by
      unfold ExDoneThr at h ⊢; rwa [thrPos_frame (hthr_pc r' t'.val) (hpe _)] at h
    have other : ∀ r' pid', ¬ (r' = r ∧ pid' = pid) → u.pc (cta r' pid') = s.pc (cta r' pid') :=
      fun r' pid' hne => Function.update_of_ne (fun he => hne (ne_cta he)) _ _
    have opos : ∀ r' pid', ¬ (r' = r ∧ pid' = pid) →
        pos P (perThreadComp T hT P) u r' pid' = pos P (perThreadComp T hT P) s r' pid' :=
      fun r' pid' hne => pos_frame (other r' pid' hne) (hpe _)
    have hpos_s : pos P (perThreadComp T hT P) s r pid =
        2 * (flat ((ctaSteps P (perThreadComp T hT P) r pid).take pc)).length := by
      unfold pos; rw [atPC]; dsimp only; rw [hpe0]
    have hcur_lt : pc < (ctaSteps P (perThreadComp T hT P) r pid).length →
        pos P (perThreadComp T hT P) u r pid =
          2 * (flat ((ctaSteps P (perThreadComp T hT P) r pid).take pc)).length + 1 ∧
        u.pc (cta r pid) ≠ none := by
      intro hlt
      obtain ⟨st, hst⟩ : ∃ st, (ctaSteps P (perThreadComp T hT P) r pid)[pc]? = some st :=
        ⟨_, List.getElem?_eq_getElem hlt⟩
      have hpcu : u.pc (cta r pid) = some (.waiting st.head st.tail (fun _ => pc + 1)) := by
        simp only [hu, Function.update_self, pt_cursor_cta, hst]
      refine ⟨?_, by rw [hpcu]; simp⟩
      unfold pos; rw [hpcu]; dsimp only; rw [hpe, hpe0]
    have hcur_eq : pc = (ctaSteps P (perThreadComp T hT P) r pid).length → u.pc (cta r pid) = none := by
      intro he
      simp only [hu, Function.update_self, pt_cursor_cta,
        List.getElem?_eq_none (by omega : (ctaSteps P (perThreadComp T hT P) r pid).length ≤ pc)]
    rcases pt_cta_seg_kinds r pid hle with ⟨hlt, hne, hrun⟩ | ⟨rfl, rfl, hsg⟩ | ⟨heq, hsg⟩
    · -- idle CTA segment
      rw [hrun, Option.some.injEq] at success
      have hmem : u.mem = s.mem := success.symm
      obtain ⟨hposu, hnn⟩ := hcur_lt hlt
      have hne6 : pid = 0 → (flat ((ctaSteps P (perThreadComp T hT P) r 0).take pc)).length ≠ 6 := by
        rintro rfl hv
        have h6 : pc ≠ 6 := fun h => hne ⟨rfl, h⟩
        obtain ⟨h5, -, h7⟩ := pt_cta0_ftake (T := T) (hT := hT) (P := P) r
        by_cases h1 : pc ≤ 5
        · have := flat_take_mono (ctaSteps P (perThreadComp T hT P) r 0) h1; omega
        · have := flat_take_mono (ctaSteps P (perThreadComp T hT P) r 0) (show 7 ≤ pc by omega); omega
      refine ⟨fun q hq => by rw [hmem]; exact mi.frame q hq, by rw [hpend]; exact mi.vals,
        recv_of (fun d k i => by rw [hmem]), ?_⟩
      refine mi.tab.transfer (fun d k => ⟨by rw [hmem], by rw [hmem], by rw [hmem]⟩)
        hex_keep (fun d hs => ?_) (fun r' pid' => ?_)
      · unfold ScDonePT at hs ⊢
        by_cases h : d = r ∧ (0 : Fin 2) = pid
        · obtain ⟨rfl, rfl⟩ := h; have := hne6 rfl; omega
        · rw [← opos d 0 h]; exact hs
      · unfold WbDone
        by_cases h : r' = r ∧ pid' = pid
        · obtain ⟨rfl, rfl⟩ := h; rw [atPC]; simp [hnn]
        · rw [other r' pid' h]
    · -- `scanSeg P r` on CTA 0
      rw [hsg] at success
      simp only [scanSeg, calcSeg, Option.some.injEq] at success
      have hvis : ∀ q ∈ scanW P r, ViewName.Visible (.cta ⟨r.val, [0]⟩) q := fun q hq => by
        obtain ⟨k, -, rfl⟩ := hq; exact ViewName.visible_global _ _ _ _
      have hcell : ∀ q, u.mem.cell q = if q ∈ scanW P r then scanVal r s.mem.cell q else s.mem.cell q := by
        intro q; show mem.cell q = _; rw [← success]; exact calcSeg_cell _ _ _ _ q hvis
      have h6 : (progEmits s.history (cta r 0)).length = 6 := by
        rw [hpe0, flat_perThread_take6]
      obtain ⟨-, hnn⟩ := hcur_lt (by have := pt_cta0_len7 (T := T) (hT := hT) (P := P) r; omega)
      have notScan : ∀ q, q.region ≠ ("local_split_offset" : RegionName) → u.mem.cell q = s.mem.cell q := by
        intro q hq; rw [hcell, if_neg]; rintro ⟨k, -, rfl⟩; exact hq rfl
      have hwb : ∀ r' pid', WbDone u r' pid' ↔ WbDone s r' pid' := by
        intro r' pid'; unfold WbDone
        by_cases h : r' = r ∧ pid' = 0
        · obtain ⟨rfl, rfl⟩ := h; rw [atPC]; simp [hnn]
        · rw [other r' pid' h]
      refine ⟨fun q hq => ?_, by rw [hpend]; exact mi.vals,
        recv_of (fun d k i => notScan _ (by simp [recvCell])), ?_⟩
      · rw [hcell, if_neg]
        · exact mi.frame q hq
        · rintro ⟨k, -, rfl⟩; exact hq (metaCell_written (metaCell_loc r k))
      · refine ⟨fun r' t' he d k hk hmem => ?_, fun r' t' he d k hk hmem hn => ?_,
          fun d pid' hw k hk => ?_, fun d hs k hk => ?_⟩
        · rw [ReadsNat, notScan _ (by simp [outSplitsCell])]
          exact mi.tab.outs r' t' (hex_keep r' t' he) d k hk hmem
        · rw [ReadsNat, notScan _ (by simp [srcOffCell])]
          exact mi.tab.srcs r' t' (hex_keep r' t' he) d k hk hmem fun pid' hkp hw =>
            hn pid' hkp ((hwb d pid').mpr hw)
        · rw [ReadsNat, notScan _ (by simp [srcOffCell])]
          exact mi.tab.wbs d pid' ((hwb d pid').mp hw) k hk
        · by_cases hr : d = r
          · subst hr
            have hout : ∀ j < P.nsplits, ((s.mem.cell (outSplitsCell d.val j)).readAs .nat).getD 0 =
                P.route.outSplits P.inSplits d.val j := by
              intro j hj
              obtain ⟨r', t', -, hmem⟩ := exWThread_owner_out (T := T) (by omega) (d := d) hj
              have hko := k11_order_perThread hpre run (d := d) (by omega) r' t'
              have hex := exDoneThr_of_emits inv hko
              have := mi.tab.outs r' t' hex d j hj hmem
              unfold ReadsNat at this; rw [this]; rfl
            apply readsNat_of
            rw [hcell, if_pos ⟨k, hk, rfl⟩]
            simp only [scanVal, localOffCell, Params.localOff, Route.localOffSpec, if_pos (le_refl 1)]
            congr 1
            exact exclScan_congr fun j hj => hout j (by omega)
          · have hsc : ScDonePT T hT P s d := by
              unfold ScDonePT at hs ⊢; rw [← opos d 0 (fun h => hr h.1)]; exact hs
            rw [ReadsNat, hcell, if_neg]
            · exact mi.tab.locs d hsc k hk
            · rintro ⟨k', -, h⟩
              simp only [localOffCell, Addr.mk.injEq, Space.global.injEq] at h
              exact hr (Fin.ext h.1)
    · -- `writeback P r pid`
      rw [hsg] at success
      simp only [writeback, copySeg, Option.some.injEq] at success
      set W : Set Addr := {q | ∃ k ∈ P.tasks r pid, q = srcOffCell r.val k}
      have hvis : ∀ q ∈ W, ViewName.Visible (.cta ⟨r.val, [pid.val]⟩) q := fun q hq => by
        obtain ⟨k, -, rfl⟩ := hq; exact ViewName.visible_global _ _ _ _
      have hcell : ∀ q, u.mem.cell q =
          if q ∈ W then s.mem.cell ⟨q.space, "local_split_offset", q.offset⟩ else s.mem.cell q := by
        intro q; show mem.cell q = _; rw [← success, copySeg_cell _ _ _ _ q hvis]
        by_cases h : q ∈ W <;> simp [h]
      have hnone : u.pc (cta r pid) = none := hcur_eq heq
      have hall : progEmits s.history (cta r pid) = flat (ctaSteps P (perThreadComp T hT P) r pid) := by
        rw [hpe0, heq, List.take_length]
      obtain ⟨-, -, -, -, -, -, h7⟩ := arrived_of_wait_pt run (d := r) (pid := pid)
        (by rw [hall]; exact flat_pre_le_pt r pid)
      have hsc_s : ScDonePT T hT P s r := by unfold ScDonePT; have := pos_ge inv r 0; omega
      have notW : ∀ q, q.region ≠ ("source_offset" : RegionName) → u.mem.cell q = s.mem.cell q := by
        intro q hq; rw [hcell, if_neg]; rintro ⟨k, -, rfl⟩; exact hq rfl
      have hscs : ∀ d, ScDonePT T hT P u d → ScDonePT T hT P s d := by
        intro d hs; unfold ScDonePT at hs ⊢
        by_cases h : d = r ∧ (0 : Fin 2) = pid
        · obtain ⟨rfl, rfl⟩ := h; exact hsc_s
        · rw [← opos d 0 h]; exact hs
      have hwbs : ∀ r' pid', WbDone s r' pid' → WbDone u r' pid' := by
        intro r' pid' hw; unfold WbDone at hw ⊢
        by_cases h : r' = r ∧ pid' = pid
        · obtain ⟨rfl, rfl⟩ := h; rw [atPC] at hw; cases hw
        · rw [other r' pid' h]; exact hw
      have hwbu : ∀ r' pid', WbDone u r' pid' → (r' = r ∧ pid' = pid) ∨ WbDone s r' pid' := by
        intro r' pid' hw
        by_cases h : r' = r ∧ pid' = pid
        · exact .inl h
        · right; unfold WbDone at hw ⊢; rw [← other r' pid' h]; exact hw
      refine ⟨fun q hq => ?_, by rw [hpend]; exact mi.vals,
        recv_of (fun d k i => notW _ (by simp [recvCell])), ?_⟩
      · rw [hcell, if_neg]
        · exact mi.frame q hq
        · rintro ⟨k, -, rfl⟩; exact hq (metaCell_written (metaCell_src r k))
      refine ⟨fun r' t' he d k hk hmem => ?_, fun r' t' he d k hk hmem hn => ?_,
        fun d pid' hw k hk => ?_, fun d hs k hk => ?_⟩
      · rw [ReadsNat, notW _ (by simp [outSplitsCell])]
        exact mi.tab.outs r' t' (hex_keep r' t' he) d k hk hmem
      · rw [ReadsNat, hcell, if_neg]
        · exact mi.tab.srcs r' t' (hex_keep r' t' he) d k hk hmem fun pid' hkp hw =>
            hn pid' hkp (hwbs d pid' hw)
        · rintro ⟨k', hk', he'⟩
          simp only [srcOffCell, Addr.mk.injEq, Space.global.injEq] at he'
          obtain ⟨hdr, -, rfl⟩ := he'
          have hdr' : d = r := Fin.ext hdr; subst hdr'
          exact hn pid hk' hnone
      · rcases hwbu d pid' hw with ⟨rfl, rfl⟩ | hw'
        · rw [ReadsNat, hcell, if_pos ⟨k, hk, rfl⟩]
          exact mi.tab.locs d hsc_s k (mem_tasks_lt hk)
        · rw [ReadsNat, hcell, if_neg]
          · exact mi.tab.wbs d pid' hw' k hk
          · rintro ⟨k', hk', he'⟩
            simp only [srcOffCell, Addr.mk.injEq, Space.global.injEq] at he'
            obtain ⟨hdr, -, rfl⟩ := he'
            have hdr' : d = r := Fin.ext hdr; subst hdr'
            have := tasks_ne hk hk'; subst this
            unfold WbDone at hw'; rw [atPC] at hw'; cases hw'
      · rw [ReadsNat, notW _ (by simp [localOffCell])]; exact mi.tab.locs d (hscs d hs) k hk

/-! ### Group firing steps -/

theorem pt_memInv_fire {init : DistState} {sched : Schedule} {s : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched s)
    (mi : PTMemInv T hT P init s) {a : Agent} {h : Emission} {tl : List Emission} {k} {final : Machine} {values}
    (atPC : s.pc a = some (.waiting h tl k))
    (events : FireGroup (d2Launch P (perThreadComp T hT P) reach w) a s.toMachine (h :: tl) final values) :
    PTMemInv T hT P init { final with pc := Function.update s.pc a (some (.ready (k values))) } := by
  have inv := plan_inv (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P)) run
  have hc := inv.cursor a; rw [atPC] at hc
  obtain ⟨pl, kk, st, hpl, hget, rfl, rfl, rfl, hpe0⟩ := hc
  set u : Config Nat := { final with pc := Function.update s.pc a (some (.ready (kk + 1))) } with hu
  have hhist : u.history = s.history ++ (st.head :: st.tail).map (Occurrence.issued a) := fire_hist events
  have hpe : ∀ b, progEmits u.history b = progEmits s.history b ++
      if a = b then st.head :: st.tail else [] := by
    intro b; rw [hhist, progEmits_append]; congr 1
    by_cases hb : a = b
    · subst hb; simp only [if_true]
      generalize st.head :: st.tail = xs
      induction xs with
      | nil => rfl
      | cons x xs ih => simp [progEmits]
    · simp only [hb, if_false]
      generalize st.head :: st.tail = xs
      induction xs with
      | nil => rfl
      | cons x xs ih => simp [progEmits, hb]
  have hmem_other : ∀ q, (∀ r, q ≠ entW r) ∧ (∀ r, q ≠ extW r) ∧ (∀ d e, q ≠ flag d e) →
      u.mem.cell q = s.mem.cell q := fun q hq => pt_fire_mem run atPC events hq
  have hmem_reg : ∀ q, q.region ≠ ("simt_region_handoff" : RegionName) →
      q.region ≠ ("signal_pad" : RegionName) → u.mem.cell q = s.mem.cell q := fun q h1 h2 =>
    hmem_other q ⟨fun r he => h1 (by rw [he]; rfl), fun r he => h1 (by rw [he]; rfl),
      fun d e he => h2 (by rw [he]; rfl)⟩
  obtain ⟨pk, pn, pi⟩ := fireGroup_pend events
  have hframe : ∀ q, ¬ WrittenCell P q → u.mem.cell q = init.cell q := fun q hq => by
    rw [hmem_other q ⟨fun r he => hq (he ▸ metaCell_written (metaCell_entW r)),
      fun r he => hq (he ▸ metaCell_written (metaCell_extW r)),
      fun d e he => hq (he ▸ metaCell_written (FinalMemory.metaCell_flag d e))⟩]
    exact mi.frame q hq
  cases ha : ctaOf a with
  | none =>
    cases hth : thrOf T a with
    | none => rw [plan_other ha hth] at hpl; cases hpl
    | some rt =>
      obtain ⟨r, t⟩ := rt
      obtain rfl := thrOf_eq_some hth
      rw [plan_thr r t.isLt] at hpl; cases hpl
      dsimp only [threadPlan] at hget hpe0
      have hkk : kk < (threadSteps T P r t.val).length := (List.getElem?_eq_some_iff.mp hget).1
      have hcta_pc : ∀ r' pid', u.pc (cta r' pid') = s.pc (cta r' pid') := fun r' pid' => by
        simp only [hu]; exact Function.update_of_ne (Ne.symm (thr_ne_cta r r' pid' t.val)) _ _
      have hcta_pe : ∀ r' pid', progEmits u.history (cta r' pid') = progEmits s.history (cta r' pid') :=
        fun r' pid' => by rw [hpe, if_neg (thr_ne_cta r r' pid' t.val), List.append_nil]
      have hcta_pos : ∀ r' pid', pos P (perThreadComp T hT P) u r' pid' =
          pos P (perThreadComp T hT P) s r' pid' :=
        fun r' pid' => pos_frame (hcta_pc r' pid') (hcta_pe r' pid')
      have hwb : ∀ r' pid', WbDone u r' pid' ↔ WbDone s r' pid' := fun r' pid' => by
        unfold WbDone; rw [hcta_pc]
      have hsc : ∀ d, ScDonePT T hT P u d → ScDonePT T hT P s d := fun d hs => by
        unfold ScDonePT at hs ⊢; rwa [hcta_pos] at hs
      have hno_init : ∀ x ∈ st.head :: st.tail, ∀ tr, x.event ≠ .initiate tr := by
        intro x hx tr htr
        exact (perThread_structural T hT P).lanesNoTransfer (thr r t.val) (threadPlan T P r t.val)
          (ctaOf_thr r t.val) (by simp [perThreadComp, thrOf_thr r t.isLt])
          st (List.mem_of_getElem? hget) x hx tr htr
      have htpos_s : thrPos s r t.val = 2 * (flat ((threadSteps T P r t.val).take kk)).length + 1 := by
        unfold thrPos; rw [atPC]; dsimp only; rw [hpe0]
      have htpos_u : thrPos u r t.val = 2 * (flat ((threadSteps T P r t.val).take (kk + 1))).length := by
        unfold thrPos; simp only [hu, Function.update_self]
        rw [hpe, if_pos rfl, hpe0, PlanLaunch.flat_take_succ hget]; rfl
      have hex : ∀ r' (t' : Fin T), ExDoneThr u r' t' → ExDoneThr s r' t' := by
        intro r' t' he; unfold ExDoneThr at he ⊢
        by_cases hrt : r' = r ∧ t' = t
        · obtain ⟨rfl, rfl⟩ := hrt
          by_contra hn
          have hlt := pt_thr_fire_no_cross (T := T) (P := P) r' t'.val hkk (by omega)
          omega
        · have hne : thr r t.val ≠ thr r' t'.val := fun h => hrt (by obtain ⟨h1, h2⟩ := thr_inj.mp h; exact ⟨h1.symm, Fin.ext h2.symm⟩)
          have hpc' : u.pc (thr r' t'.val) = s.pc (thr r' t'.val) := Function.update_of_ne (Ne.symm hne) _ _
          have hpe' : progEmits u.history (thr r' t'.val) = progEmits s.history (thr r' t'.val) := by
            rw [hpe, if_neg hne, List.append_nil]
          rwa [thrPos_frame hpc' hpe'] at he
      refine ⟨hframe, fun o ho => ?_, fun d pid' j hj hi => ?_, ?_⟩
      · rcases pn o ho with h' | ⟨x, hx, hxe, -⟩
        · exact mi.vals o h'
        · exact absurd hxe (hno_init x hx _)
      · have hi' : Initiated P s d pid' j := by simpa [Initiated, hcta_pe] using hi
        rcases mi.recv d pid' j hj hi' with ⟨o, ho, hot⟩ | hrow'
        · exact .inl ⟨o, pk o ho, hot⟩
        · exact .inr fun i hi => (hmem_reg _ (by simp [recvCell]) (by simp [recvCell])).trans (hrow' i hi)
      · exact mi.tab.transfer (fun d j => ⟨hmem_reg _ (by simp [outSplitsCell]) (by simp [outSplitsCell]),
          hmem_reg _ (by simp [srcOffCell]) (by simp [srcOffCell]),
          hmem_reg _ (by simp [localOffCell]) (by simp [localOffCell])⟩) hex hsc hwb
  | some rp =>
    obtain ⟨r, pid⟩ := rp
    obtain rfl := ctaOf_eq_some ha
    have hpl' := hpl
    rw [plan_cta] at hpl'; cases hpl'
    change (ctaSteps P (perThreadComp T hT P) r pid)[kk]? = some st at hget
    change progEmits s.history (cta r pid) = flat ((ctaSteps P (perThreadComp T hT P) r pid).take kk) at hpe0
    have hthr_pc : ∀ r' t', u.pc (thr r' t') = s.pc (thr r' t') := fun r' t' => by
      simp only [hu]; exact Function.update_of_ne (thr_ne_cta r' r pid t') _ _
    have hthr_pe : ∀ r' t', progEmits u.history (thr r' t') = progEmits s.history (thr r' t') :=
      fun r' t' => by rw [hpe, if_neg (Ne.symm (thr_ne_cta r' r pid t')), List.append_nil]
    have hex : ∀ r' (t' : Fin T), ExDoneThr u r' t' → ExDoneThr s r' t' := fun r' t' h => by
      unfold ExDoneThr at h ⊢; rwa [thrPos_frame (hthr_pc r' t'.val) (hthr_pe r' t'.val)] at h
    have other : ∀ r' pid', ¬ (r' = r ∧ pid' = pid) → u.pc (cta r' pid') = s.pc (cta r' pid') :=
      fun r' pid' hne => Function.update_of_ne (fun he => hne (ne_cta he)) _ _
    have hpe_o : ∀ r' pid', ¬ (r' = r ∧ pid' = pid) →
        progEmits u.history (cta r' pid') = progEmits s.history (cta r' pid') := fun r' pid' hne => by
      rw [hpe, if_neg (fun he => hne (by obtain ⟨h1, h2⟩ := ne_cta he; exact ⟨h1.symm, h2.symm⟩)), List.append_nil]
    have opos : ∀ r' pid', ¬ (r' = r ∧ pid' = pid) →
        pos P (perThreadComp T hT P) u r' pid' = pos P (perThreadComp T hT P) s r' pid' :=
      fun r' pid' hne => pos_frame (other r' pid' hne) (hpe_o r' pid' hne)
    have hpos_s : pos P (perThreadComp T hT P) s r pid =
        2 * (flat ((ctaSteps P (perThreadComp T hT P) r pid).take kk)).length + 1 := by
      unfold pos; rw [atPC]; dsimp only; rw [hpe0]
    have hpos_u : pos P (perThreadComp T hT P) u r pid =
        2 * (flat ((ctaSteps P (perThreadComp T hT P) r pid).take (kk + 1))).length := by
      unfold pos; simp only [hu, Function.update_self]
      rw [hpe, if_pos rfl, hpe0, PlanLaunch.flat_take_succ hget]; rfl
    have hsc : ∀ d, ScDonePT T hT P u d → ScDonePT T hT P s d := by
      intro d hs; unfold ScDonePT at hs ⊢
      by_cases h : d = r ∧ (0 : Fin 2) = pid
      · obtain ⟨rfl, rfl⟩ := h
        by_contra hn
        obtain ⟨-, h6, -⟩ := pt_cta0_ftake (T := T) (hT := hT) (P := P) d
        have hk5 : kk ≤ 5 := by
          by_contra hk
          have := flat_take_mono (ctaSteps P (perThreadComp T hT P) d 0) (show 6 ≤ kk by omega); omega
        have := flat_take_mono (ctaSteps P (perThreadComp T hT P) d 0) (show kk + 1 ≤ 6 by omega); omega
      · rw [← opos d 0 h]; exact hs
    have hwb : ∀ r' pid', WbDone u r' pid' ↔ WbDone s r' pid' := by
      intro r' pid'; unfold WbDone
      by_cases h : r' = r ∧ pid' = pid
      · obtain ⟨rfl, rfl⟩ := h; rw [atPC]; simp [hu]
      · rw [other r' pid' h]
    have hgets : ∀ x ∈ st.head :: st.tail, ∀ tr, x.event = .initiate tr → ∃ j, tr = getT P r pid j := by
      intro x hx tr htr
      obtain ⟨r', pid', j, hb, -, -, htj⟩ := plan_initiate (perThread_structural T hT P) hpl
        (List.mem_of_getElem? hget) (show x ∈ st.emits from hx) htr
      obtain ⟨rfl, rfl⟩ := ne_cta hb
      exact ⟨j, htj⟩
    refine ⟨hframe, fun o ho => ?_, fun d pid' j hj hi => ?_, ?_⟩
    · rcases pn o ho with h' | ⟨x, hx, hxe, hv⟩
      · exact mi.vals o h'
      · obtain ⟨j, htj⟩ := hgets x hx _ hxe; exact hv (by rw [htj]; rfl)
    · have hrow : ∀ i, u.mem.cell (recvCell d.val (P.localOff d.val j + i)) =
          s.mem.cell (recvCell d.val (P.localOff d.val j + i)) :=
        fun i => hmem_reg _ (by simp [recvCell]) (by simp [recvCell])
      by_cases hold : Initiated P s d pid' j
      · rcases mi.recv d pid' j hj hold with ⟨o, ho, hot⟩ | hrow'
        · exact .inl ⟨o, pk o ho, hot⟩
        · exact .inr fun i hi => (hrow i).trans (hrow' i hi)
      · unfold Initiated at hi hold
        rw [hpe] at hi
        rcases List.mem_append.mp hi with h' | h'
        · exact absurd h' hold
        · split at h'
          · obtain ⟨o, ho, hot⟩ := pi _ h' _ rfl; exact .inl ⟨o, ho, hot⟩
          · cases h'
    · exact mi.tab.transfer (fun d j => ⟨hmem_reg _ (by simp [outSplitsCell]) (by simp [outSplitsCell]),
        hmem_reg _ (by simp [srcOffCell]) (by simp [srcOffCell]),
        hmem_reg _ (by simp [localOffCell]) (by simp [localOffCell])⟩) hex hsc hwb

/-! ### Delivery steps and full run induction -/

theorem pt_memInv_deliver {init : DistState} {sched : Schedule} {s : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched s)
    (mi : PTMemInv T hT P init s) {pre post : List Outstanding} {o : Outstanding} {b : Bump} {old : Nat}
    (outstanding : s.pending = pre ++ o :: post) (bound : o.transfer.completion = some b) :
    PTMemInv T hT P init { s with
      mem := deliverMemory (d2Launch P (perThreadComp T hT P) reach w).cells s.toMachine o b old
      pending := pre ++ post
      history := s.history ++ [.delivered o.owner o.transfer o.start] } := by
  have hoin : o ∈ s.pending := by rw [outstanding]; simp
  obtain ⟨r, pid, j, x, hj, -, htr, -, -⟩ := pending_classify (perThread_structural T hT P) run hoin
  rw [htr] at bound; simp only [getT, Option.some.injEq] at bound; subst bound
  have hval := mi.vals o hoin
  set u : Config Nat := { s with
      mem := deliverMemory (d2Launch P (perThreadComp T hT P) reach w).cells s.toMachine o
        ⟨.delivered (cta r pid), .add, 1, .shmem .release⟩ old
      pending := pre ++ post
      history := s.history ++ [.delivered o.owner o.transfer o.start] } with hu
  have hpe : ∀ b, progEmits u.history b = progEmits s.history b := fun b => by simp [hu, progEmits]
  have hcopy : u.mem = ((o.transfer.dst.zip (o.transfer.src.map s.mem.cell)).foldl
      (fun acc (x : Addr × MemCell) => w.put acc x.1 x.2) s.mem) := by
    simp only [hu, deliverMemory, bumpMem, hval, Option.getD_none]; rfl
  have hout : ∀ q, q ∉ o.transfer.dst → u.mem.cell q = s.mem.cell q := by
    intro q hq; rw [hcopy, foldl_put_other]
    intro y hy he; exact hq (he ▸ (List.of_mem_zip hy).1)
  have hrow : ∀ i < P.route.outSplits P.inSplits r.val j,
      u.mem.cell (recvCell r.val (P.localOff r.val j + i)) =
        s.mem.cell (sendCell (P.route.taskPeer j) (P.route.srcOff P.inOff r.val j + i)) := by
    intro i hi; rw [hcopy, htr]
    have hz : (getT P r pid j).dst.zip ((getT P r pid j).src.map s.mem.cell) =
        (List.range (P.route.outSplits P.inSplits r.val j)).map fun i =>
          (recvCell r.val (P.localOff r.val j + i),
            s.mem.cell (sendCell (P.route.taskPeer j) (P.route.srcOff P.inOff r.val j + i))) := by
      simp only [getT, List.map_map, List.zip_map']; rfl
    rw [hz]; apply foldl_put_unique
    · intro y hy hyq
      simp only [List.mem_map, List.mem_range] at hy; obtain ⟨i', -, rfl⟩ := hy
      simp only [recvCell, Addr.mk.injEq] at hyq
      have hi' : i' = i := by omega
      subst hi'; rfl
    · exact ⟨_, List.mem_map.mpr ⟨i, List.mem_range.mpr hi, rfl⟩, rfl⟩
  have send_init : ∀ i, s.mem.cell (sendCell (P.route.taskPeer j) (P.route.srcOff P.inOff r.val j + i)) =
      init.cell (sendCell (P.route.taskPeer j) (P.route.srcOff P.inOff r.val j + i)) :=
    fun i => mi.frame _ (not_written_global _ (by decide))
  have hdst : ∀ q ∈ o.transfer.dst, WrittenCell P q := by
    intro q hq; rw [htr] at hq; simp only [getT, List.mem_map, List.mem_range] at hq
    obtain ⟨i, hi, rfl⟩ := hq; exact .inr ⟨r, j, mem_tasks_lt hj, i, hi, rfl⟩
  refine ⟨fun q hq => ?_, fun o' ho' => ?_, fun d pid' k hk hi => ?_, ?_⟩
  · rw [hout q (fun h => hq (hdst q h))]; exact mi.frame q hq
  · have ho'' : o' ∈ pre ++ post := ho'
    exact mi.vals o' (by
      rw [outstanding]; simp only [List.mem_append, List.mem_cons] at ho'' ⊢
      rcases ho'' with h | h
      · exact .inl h
      · exact .inr (.inr h))
  · have hi' : Initiated P s d pid' k := by simpa [Initiated, hpe] using hi
    by_cases hsame : d = r ∧ pid' = pid ∧ k = j
    · obtain ⟨rfl, rfl, rfl⟩ := hsame; exact .inr fun i hi => (hrow i hi).trans (send_init i)
    · have hnot : ∀ i < P.route.outSplits P.inSplits d.val k,
          recvCell d.val (P.localOff d.val k + i) ∉ o.transfer.dst := by
        intro i hi hd; rw [htr] at hd
        have hd' : recvCell d.val (P.localOff d.val k + i) ∈ (getT P d pid' k).dst := by
          simp only [getT, List.mem_map, List.mem_range]; exact ⟨i, hi, rfl⟩
        obtain ⟨h1, h2, h3⟩ := getT_inj hk hj hd' hd; exact hsame ⟨h1, h2, h3⟩
      rcases mi.recv d pid' k hk hi' with ⟨o', ho', hot⟩ | hrow'
      · rw [outstanding] at ho'; simp only [List.mem_append, List.mem_cons] at ho'
        rcases ho' with h | rfl | h
        · exact .inl ⟨o', by show o' ∈ pre ++ post; simp [h], hot⟩
        · right; intro i hi; exfalso
          exact hnot i hi (by rw [hot]; simp only [getT, List.mem_map, List.mem_range]; exact ⟨i, hi, rfl⟩)
        · exact .inl ⟨o', by show o' ∈ pre ++ post; simp [h], hot⟩
      · exact .inr fun i hi => (hout _ (hnot i hi)).trans (hrow' i hi)
  · refine mi.tab.transfer (fun d k => ⟨hout _ ?_, hout _ ?_, hout _ ?_⟩)
      (fun r' t' h => ?_) (fun d h => ?_) (fun r' pid' => Iff.rfl)
    · intro hq; rw [htr] at hq; simp [getT, recvCell, outSplitsCell] at hq
    · intro hq; rw [htr] at hq; simp [getT, recvCell, srcOffCell] at hq
    · intro hq; rw [htr] at hq; simp [getT, recvCell, localOffCell] at hq
    · unfold ExDoneThr at h ⊢; rwa [thrPos_frame (u := u) (s := s) rfl (hpe _)] at h
    · unfold ScDonePT at h ⊢; rwa [pos_frame (u := u) (s := s) rfl (hpe _)] at h

theorem pt_memInv_step {init : DistState} (hpre : D2Pre P init) {sched : Schedule} {s u : Config Nat}
    {c : Choice} (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched s)
    (mi : PTMemInv T hT P init s) (mv : step (d2Launch P (perThreadComp T hT P) reach w) s c u) :
    PTMemInv T hT P init u := by
  cases mv with
  | segment atPC code _ _ success => exact pt_memInv_seg hpre run mi atPC code success
  | fire atPC _ events => exact pt_memInv_fire run mi atPC events
  | deliver outstanding bound => exact pt_memInv_deliver run mi outstanding bound

theorem pt_memInv_init {init : DistState} :
    PTMemInv T hT P init ((d2Launch P (perThreadComp T hT P) reach w).initial init) := by
  have hpc_cta : ∀ r pid, ((d2Launch P (perThreadComp T hT P) reach w).initial init).pc (cta r pid) =
      some (.ready 0) := fun r pid => by simp [Launch.initial, d2Launch, planLaunch, plan_cta]
  have hpc_thr : ∀ r (t : Fin T), ((d2Launch P (perThreadComp T hT P) reach w).initial init).pc (thr r t.val) =
      some (.ready 0) := fun r t => by simp [Launch.initial, d2Launch, planLaunch, plan_thr r t.isLt]
  have hpos_cta : ∀ r pid, pos P (perThreadComp T hT P)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) r pid = 0 := fun r pid => by
    unfold pos; rw [hpc_cta]; simp [Launch.initial, progEmits]
  have hpos_thr : ∀ r (t : Fin T), thrPos
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) r t.val = 0 := fun r t => by
    unfold thrPos; rw [hpc_thr r t]; simp [Launch.initial, progEmits]
  refine ⟨fun q _ => rfl, fun o ho => by simp [Launch.initial] at ho, fun d pid k _ hi => ?_, ?_⟩
  · simp [Initiated, Launch.initial, progEmits] at hi
  · refine ⟨fun r' t' he => ?_, fun r' t' he => ?_, fun d pid hw => ?_, fun d hs => ?_⟩
    · unfold ExDoneThr at he; rw [hpos_thr] at he; omega
    · unfold ExDoneThr at he; rw [hpos_thr] at he; omega
    · unfold WbDone at hw; rw [hpc_cta] at hw; cases hw
    · unfold ScDonePT at hs; rw [hpos_cta] at hs; omega

theorem perThread_memInv_run {init : DistState} (hpre : D2Pre P init) {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f) :
    PTMemInv T hT P init f := by
  have go : ∀ {s u : Config Nat} {cs},
      Run (d2Launch P (perThreadComp T hT P) reach w) s cs u →
      ∀ {sched0}, Run (d2Launch P (perThreadComp T hT P) reach w)
        ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched0 s →
      PTMemInv T hT P init s → PTMemInv T hT P init u := by
    intro s u cs r
    induction r with
    | nil => exact fun _ h => h
    | cons first _ ih => exact fun r0 h => ih (run_snoc r0 first) (pt_memInv_step hpre r0 h first)
  exact go run (.nil _) pt_memInv_init

end inv

/-! ## 3. `perThread_final_post`, `perThread_dataContract`, `perThread_headline`, and `P1` witnesses -/

section headline
variable {T : Nat} {hT : 2 ≤ T} {P : Params} {reach : ShmemReach} {w : CellWrites}

/-- Every completed per-thread run from a `D2Pre` state satisfies `Postcondition P init f`. -/
theorem perThread_final_post {init : DistState} (hpre : D2Pre P init) {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    (hc : Complete f) : Postcondition P init f := by
  have inv := plan_inv (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P)) run
  have mi := perThread_memInv_run hpre run
  have hnil : f.pending = [] := by
    rcases hpend : f.pending with _ | ⟨o, rest⟩
    · rfl
    · exfalso
      have ho : o ∈ f.pending := by rw [hpend]; simp
      obtain ⟨r, pid, j, x, -, -, htr, -, -⟩ := pending_classify (perThread_structural T hT P) run ho
      have := hc.2 o ho; rw [htr] at this; simp [getT] at this
  have hdone : ∀ r pid, WbDone f r pid := fun r pid => hc.1 _
  have hpos : ∀ r, 14 ≤ pos P (perThreadComp T hT P) f r 0 := by
    intro r; unfold pos; rw [hdone r 0]; dsimp only; unfold bnd
    have := pt_cta0_flat_ge (T := T) (hT := hT) (P := P) r; omega
  refine postcondition_of P ?_ ?_ ?_
  · intro d k hk i hi
    obtain ⟨pid, hkp⟩ : ∃ pid, k ∈ P.tasks d pid := by
      rcases (tasks_cover P d k).mpr hk with h | h
      · exact ⟨0, h⟩
      · exact ⟨1, h⟩
    have hini : Initiated P f d pid k := by
      unfold Initiated
      rw [pe_of_none_pt inv (hdone d pid)]
      simp only [ctaSteps, flat, List.flatMap_append, List.mem_append]
      right
      have := flat_main P d pid (first (perThreadComp T hT P) d pid)
      simp only [flat] at this; rw [this]
      simp only [List.mem_cons, List.mem_append, List.mem_map]
      exact .inr (.inr (.inl ⟨k, hkp, rfl⟩))
    rcases mi.recv d pid k hkp hini with ⟨o, ho, -⟩ | hrow
    · rw [hnil] at ho; cases ho
    · exact hrow i hi
  · intro d k hk
    obtain ⟨pid, hkp⟩ : ∃ pid, k ∈ P.tasks d pid := by
      rcases (tasks_cover P d k).mpr hk with h | h
      · exact ⟨0, h⟩
      · exact ⟨1, h⟩
    obtain ⟨r', t', -, hmem⟩ := exWThread_owner_out (T := T) (by omega) (d := d) hk
    refine ⟨mi.tab.outs r' t' (exDoneThr_of_none (hc.1 _)) d k hk hmem,
      mi.tab.wbs d pid (hdone d pid) k hkp,
      mi.tab.locs d (by unfold ScDonePT; have := hpos d; omega) k hk⟩
  · exact mi.frame

/-- The per-thread component's `DataContract`. -/
theorem perThread_dataContract {init : DistState} (hpre : D2Pre P init) :
    DataContract (d2Launch P (perThreadComp T hT P) reach w) P init := by
  intro sched f run r j hj
  refine ⟨fun i q hq hcw => ?_, fun hlen => ?_⟩
  · obtain ⟨o, ho, hw, hown⟩ := hcw
    obtain ⟨k, mo, hacc, hk⟩ := occWrites_access hw
    exact (perThread_behaves T hT P reach w).before init hpre sched f run i o q k mo ho
      ⟨o, ho, hown⟩ hacc r hq (.inl hk) j hj
  · have inv := plan_inv (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P)) run
    have mi := perThread_memInv_run hpre run
    have h7 : 7 ≤ (progEmits f.history (cta r 0)).length := by
      have := arrived_of_first_pt run hj
      rwa [← hlen, List.take_length] at this
    intro k hk
    obtain ⟨r'o, t'o, -, hmemo⟩ := exWThread_owner_out (T := T) (by omega) (d := r) hk
    obtain ⟨r's, t's, -, hmems⟩ := exWThread_owner_src (T := T) (by omega) (d := r) hk
    have hexo := exDoneThr_of_emits inv (k11_order_perThread hpre run (d := r) (by omega) r'o t'o)
    have hexs := exDoneThr_of_emits inv (k11_order_perThread hpre run (d := r) (by omega) r's t's)
    have nowb : ∀ pid, ¬ WbDone f r pid := by
      intro pid hw
      obtain ⟨wt, hwt, j₀, hj₀, hfa, -, -⟩ := arrived_of_wait_pt run (d := r) (pid := pid)
        (by rw [pe_of_none_pt inv hw]; exact flat_pre_le_pt r pid)
      have hjj : j₀ = j := by
        rcases Nat.lt_trichotomy j₀ j with h | h | h
        · exact absurd hfa.1 (hj.2 j₀ h)
        · exact h
        · exact absurd hj.1 (hfa.2 j h)
      subst hjj; omega
    refine ⟨mi.tab.outs r'o t'o hexo r k hk hmemo,
      mi.tab.srcs r's t's hexs r k hk hmems (fun pid _ => nowb pid),
      mi.tab.locs r (by unfold ScDonePT; have := pos_ge inv r 0; omega) k hk⟩

/-- **Headline theorem for D2 per-thread SIMT exchange (`#1507`).** For every thread count
`T ≥ 2`, every `Params`, every `ShmemReach`, and every `CellWrites`, the per-thread component
satisfies the unchanged D2 `Headline` directly (no collapsed-thread assumption, no assumed
serial K11 order, zero `CountingEdge`s). -/
theorem perThread_headline (T : Nat) (hT : 2 ≤ T) (P : Params) (reach : ShmemReach) (w : CellWrites) :
    Headline P (perThreadComp T hT P) reach w := by
  intro init hpre
  have hb := perThread_behaves T hT P reach w
  exact ⟨⟨⟨d2_sound P (perThreadComp T hT P) (perThread_sound T hT P) reach w,
        d2_drf hb init hpre, d2_noFault hb init hpre⟩,
      fun sched f run hc => perThread_final_post hpre run hc⟩,
    d2_completes hb init hpre, d2_canComplete hb init hpre, perThread_dataContract hpre⟩

/-- Concrete non-vacuous witness on `Collapsed.P1` at `T = 2`. -/
theorem perThread_p1_t2_headline (reach : ShmemReach) (w : CellWrites) (σ : DistState) :
    ∃ init sched final, D2Pre P1 init ∧
      Run (d2Launch P1 (perThreadComp 2 (by decide) P1) reach w)
        ((d2Launch P1 (perThreadComp 2 (by decide) P1) reach w).initial init) sched final ∧
      Complete final ∧
      ¬ DataRace (d2Launch P1 (perThreadComp 2 (by decide) P1) reach w) final.history ∧
      Postcondition P1 init final := by
  obtain ⟨init, h⟩ := FixedPartWitness.d2Pre_sat P1 σ
  obtain ⟨⟨-, hpost⟩, ⟨sched, final, hr, hc, hd⟩, -, -⟩ :=
    perThread_headline 2 (by decide) P1 reach w init h
  exact ⟨init, sched, final, h, hr, hc, hd, hpost sched final hr hc⟩

/-- Concrete non-vacuous witness on `Collapsed.P1` at `T = 4`. -/
theorem perThread_p1_t4_headline (reach : ShmemReach) (w : CellWrites) (σ : DistState) :
    ∃ init sched final, D2Pre P1 init ∧
      Run (d2Launch P1 (perThreadComp 4 (by decide) P1) reach w)
        ((d2Launch P1 (perThreadComp 4 (by decide) P1) reach w).initial init) sched final ∧
      Complete final ∧
      ¬ DataRace (d2Launch P1 (perThreadComp 4 (by decide) P1) reach w) final.history ∧
      Postcondition P1 init final := by
  obtain ⟨init, h⟩ := FixedPartWitness.d2Pre_sat P1 σ
  obtain ⟨⟨-, hpost⟩, ⟨sched, final, hr, hc, hd⟩, -, -⟩ :=
    perThread_headline 4 (by decide) P1 reach w init h
  exact ⟨init, sched, final, h, hr, hc, hd, hpost sched final hr hc⟩

end headline

/-! ## 4. Must-fail negative controls -/

section neg_controls

/-- Any happens-before edge `HB l h q i j` strictly orders `i < j`. -/
theorem hb_lt {l : Launch Nat} {h : History} {q : Addr} {i j : Nat}
    (hb : HB l h q i j) : i < j := by
  induction hb with
  | single e => obtain ⟨_, _, _, _, hlt, -⟩ := e; exact hlt
  | tail _ e ih => obtain ⟨_, _, _, _, hlt, -⟩ := e; omega

/-- Transitivity of `Run`. -/
theorem run_trans {l : Launch Nat} {s m u : Config Nat} {cs1 cs2 : Schedule}
    (r1 : Run l s cs1 m) (r2 : Run l m cs2 u) : Run l s (cs1 ++ cs2) u := by
  induction r1 with
  | nil => simpa using r2
  | cons st _ ih => exact .cons st (ih r2)

/-- Helper: execute a single-step transition of `l` from `s` into a 1-step `Run`. -/
theorem run_one {l : Launch Nat} {s u : Config Nat} {c : Choice} (st : step l s c u) :
    Run l s [c] u :=
  .cons st (.nil u)

/-- No occurrence in `h` is a transfer initiation (hence nothing is `InFlight`). -/
def NoInit (h : History) : Prop :=
  ∀ o ∈ h, ∀ a tr, o.event? ≠ some (a, .initiate tr)

theorem noInit_snoc {h : History} {o : Occurrence} (hn : NoInit h)
    (ho : ∀ a tr, o.event? ≠ some (a, .initiate tr)) : NoInit (h ++ [o]) := by
  intro o' ho' a tr
  rcases List.mem_append.mp ho' with h1 | h2
  · exact hn o' h1 a tr
  · simp only [List.mem_singleton] at h2; subst h2; exact ho a tr

theorem noInit_append2 {h : History} {o1 o2 : Occurrence} (hn : NoInit h)
    (h1 : ∀ a tr, o1.event? ≠ some (a, .initiate tr))
    (h2 : ∀ a tr, o2.event? ≠ some (a, .initiate tr)) : NoInit (h ++ [o1, o2]) := by
  have : h ++ [o1, o2] = (h ++ [o1]) ++ [o2] := by simp
  rw [this]; exact noInit_snoc (noInit_snoc hn h1) h2

theorem not_inFlight_of_noInit {h : History} (hn : NoInit h) (p : Addr) :
    ¬ InFlight (h.filterMap Occurrence.event?) p := by
  rintro ⟨t, hpos, -⟩
  have hz : (h.filterMap Occurrence.event?).countP (fun x => decide (x.2 = .initiate t)) = 0 := by
    rw [List.countP_eq_zero]
    intro x hx
    obtain ⟨o, ho, hoe⟩ := List.mem_filterMap.mp hx
    simp only [decide_eq_true_eq]
    intro heq
    exact hn o ho x.1 t (by rw [hoe, ← heq])
  unfold Transfer.pending at hpos
  omega

private theorem noFence_nonShmem_ctrl {s : Machine} {x : Emission}
    (h : ∀ b, x.event = .bump b → ∀ o, b.mode ≠ .shmem o) : ¬ PendingFence s x := by
  rintro (⟨_, _, _, _, b, _, _, -, -, -, -, heb, -, ⟨o, hmo⟩, -⟩ | ⟨⟨_, o, heb⟩, -⟩)
  · exact h b heb o hmo
  · exact h _ heb o rfl

/-- Helper: execute an `idleSeg` segment step on any `d2Launch` when `pc = .ready k`. -/
theorem step_idleSeg_gen {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    {s : Config Nat} {a : Agent} {k : Nat}
    (hpc : s.pc a = some (.ready k))
    (hseg : ((d2Launch P m reach w).program a).segment k = idleSeg a) :
    step (d2Launch P m reach w) s (.agent a)
      { s with
        history := s.history ++ [.segment a ∅ ∅]
        pc := Function.update s.pc a (((d2Launch P m reach w).program a).next k s.mem).cursor } := by
  have hstep := step.segment (l := d2Launch P m reach w) (s := s) (a := a) (pc := k)
    (seg := idleSeg a) (mem := s.mem) hpc hseg.symm rfl
    (fun p hp => by simp [idleSeg] at hp) rfl
  simpa [idleSeg] using hstep

/-- Helper: execute `exchThreadSeg` on `d2Launch` when `pc = .ready k`. -/
theorem step_exchSeg_gen {T : Nat} {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    {s : Config Nat} {r : Fin 2} {t k : Nat}
    (hpc : s.pc (thr r t) = some (.ready k))
    (hseg : ((d2Launch P m reach w).program (thr r t)).segment k = exchThreadSeg T P r t)
    (hni : NoInit s.history) :
    ∃ mem, (exchThreadSeg T P r t).run s.mem = some mem ∧
      step (d2Launch P m reach w) s (.agent (thr r t))
      { s with
        mem := mem
        history := s.history ++
          [.segment (thr r t) (exSrc P r '' exWThread T P r t) (exWThread T P r t)]
        pc := Function.update s.pc (thr r t)
          (((d2Launch P m reach w).program (thr r t)).next k s.mem).cursor } := by
  obtain ⟨mem, hrun⟩ : ∃ mem, (exchThreadSeg T P r t).run s.mem = some mem :=
    ⟨_, rfl⟩
  refine ⟨mem, hrun, ?_⟩
  have hstep := step.segment (l := d2Launch P m reach w) (s := s) (a := thr r t) (pc := k)
    (seg := exchThreadSeg T P r t) (mem := mem) hpc hseg.symm rfl
    (fun p hp => by
      refine ⟨?_, not_inFlight_of_noInit hni p⟩
      rcases hp with hp | hp
      · simp only [exchThreadSeg, copySegThread] at hp
        obtain ⟨q, -, rfl⟩ := hp
        simp only [exSrc]; split <;> exact ⟨trivial, .inl rfl⟩
      · simp only [exchThreadSeg, copySegThread] at hp
        obtain ⟨idx, -, -, rfl | rfl⟩ := hp <;>
          exact ⟨trivial, .inr (by simp [d2Launch, planLaunch, outSplitsCell, srcOffCell, isSymm])⟩)
    hrun
  simpa [exchThreadSeg, copySegThread] using hstep

/-- Helper: execute `scanSeg` on `d2Launch` when `pc = .ready k`. -/
theorem step_scanSeg_gen {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    {s : Config Nat} {r : Fin 2} {k : Nat}
    (hpc : s.pc (cta r 0) = some (.ready k))
    (hseg : ((d2Launch P m reach w).program (cta r 0)).segment k = scanSeg P r)
    (hni : NoInit s.history) :
    ∃ mem, (scanSeg P r).run s.mem = some mem ∧
      step (d2Launch P m reach w) s (.agent (cta r 0))
      { s with
        mem := mem
        history := s.history ++ [.segment (cta r 0) (scanR P r) (scanW P r)]
        pc := Function.update s.pc (cta r 0)
          (((d2Launch P m reach w).program (cta r 0)).next k s.mem).cursor } := by
  obtain ⟨mem, hrun⟩ : ∃ mem, (scanSeg P r).run s.mem = some mem := ⟨_, rfl⟩
  refine ⟨mem, hrun, ?_⟩
  have hstep := step.segment (l := d2Launch P m reach w) (s := s) (a := cta r 0) (pc := k)
    (seg := scanSeg P r) (mem := mem) hpc hseg.symm rfl
    (fun p hp => by
      refine ⟨?_, not_inFlight_of_noInit hni p⟩
      rcases hp with hp | hp <;>
        (simp only [scanSeg, calcSeg] at hp; obtain ⟨j, -, rfl⟩ := hp; exact ⟨trivial, .inl rfl⟩))
    hrun
  simpa [scanSeg, calcSeg] using hstep

/-- Helper: fire a single non-shmem event `emitE a ev` on any `d2Launch`. -/
theorem step_emit_gen {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    {s : Config Nat} {a : Agent} {ev : Event} {k : List (Option MemCell) → Nat}
    {mem' : DistState} {pend' : List Outstanding} {v : Option MemCell}
    (hpc : s.pc a = some (.waiting (emitE a ev) [] k))
    (hacc : ev.AccessibleBy isSymm a)
    (hni : NoInit s.history)
    (hns : ∀ b, ev = .bump b → ∀ o, b.mode ≠ .shmem o)
    (hfire : Fire (d2Launch P m reach w) s.toMachine (emitE a ev) mem' pend' v) :
    step (d2Launch P m reach w) s (.agent a)
      { mem := mem'
        pending := pend'
        history := s.history ++ [.issued a (emitE a ev)]
        pc := Function.update s.pc a (some (.ready (k [v]))) } := by
  have h1 := step.fire (l := d2Launch P m reach w) (s := s) (a := a)
    (h := emitE a ev) (t := []) (k := k)
    (final := ⟨mem', s.history ++ [.issued a (emitE a ev)], pend'⟩)
    (values := [v]) hpc (by intro x hx; simp only [List.mem_singleton] at hx; subst hx; exact within_refl a)
    (.cons hacc (fun _ p _ _ => not_inFlight_of_noInit hni p)
      (noFence_nonShmem_ctrl hns) hfire (.nil _))
  exact h1

/-- Helper: fire a single word-add event (`ctaEntry` or `threadExit`, `.atomic .gpu .release`). -/
theorem step_addWord_gen {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    {s : Config Nat} {a : Agent} {p : Addr} {sc : Scope} {ord : MemOrder}
    {k : List (Option MemCell) → Nat} {old : Nat}
    (hpc : s.pc a = some (.waiting (emitE a (.bump ⟨.word p, .add, 1, .atomic sc ord⟩)) [] k))
    (hacc : AccessibleAt isSymm a p) (hni : NoInit s.history)
    (hval : (s.mem.cell p).readAs .nat = some old) :
    step (d2Launch P m reach w) s (.agent a)
      { mem := w.put s.mem p (.of .nat (old + 1))
        pending := s.pending
        history := s.history ++ [.issued a (emitE a (.bump ⟨.word p, .add, 1, .atomic sc ord⟩))]
        pc := Function.update s.pc a (some (.ready (k [some (.of .nat old)]))) } :=
  step_emit_gen hpc
    (fun _ _ _ h => by simp [Event.accesses, Bump.accesses] at h; obtain ⟨-, rfl, -⟩ := h; exact hacc)
    hni (fun b hb o hmo => by simp only [Event.bump.injEq] at hb; subst hb; cases hmo)
    (.bump a ⟨.word p, .add, 1, .atomic sc ord⟩ old (fun _ => hval))

/-- Helper: fire a single word-wait event (`ctaExit` or `threadEntry`). -/
theorem step_waitWord_gen {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    {s : Config Nat} {a : Agent} {p : Addr} {n : Nat} {mo : Mode} {k : List (Option MemCell) → Nat}
    {cur : Nat}
    (hpc : s.pc a = some (.waiting (emitE a (.wait (.word p) .ge n mo)) [] k))
    (hacc : AccessibleAt isSymm a p) (hni : NoInit s.history)
    (hval : (s.mem.cell p).readAs .nat = some cur) (hge : n ≤ cur) :
    step (d2Launch P m reach w) s (.agent a)
      { mem := s.mem
        pending := s.pending
        history := s.history ++ [.issued a (emitE a (.wait (.word p) .ge n mo))]
        pc := Function.update s.pc a (some (.ready (k [some (.of .nat cur)]))) } :=
  step_emit_gen hpc
    (fun _ _ _ h => by simp [Event.accesses] at h; obtain ⟨-, rfl, -⟩ := h; exact hacc)
    hni (fun _ hb => by cases hb)
    (.wait a (.word p) .ge n mo cur hval hge)

/-- Helper: fire a 2-event atomic CAS group (`pubE`/`pubS` or `conE`/`conS`) on `flag d e`. -/
theorem step_cas_gen {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    {s : Config Nat} {a : Agent} {d e : Fin 2} {v0 v1 : Nat} {sc1 sc2 : Scope} {o1 o2 : MemOrder}
    {k : List (Option MemCell) → Nat}
    (hpc : s.pc a = some (.waiting (emitE a (.wait (.word (flag d e)) .eq v0 (.atomic sc1 o1)))
      [emitE a (.bump ⟨.word (flag d e), .set, v1, .atomic sc2 o2⟩)] k))
    (hni : NoInit s.history)
    (hval : (s.mem.cell (flag d e)).readAs .nat = some v0) :
    step (d2Launch P m reach w) s (.agent a)
      { mem := w.put s.mem (flag d e) (.of .nat v1)
        pending := s.pending
        history := s.history ++
          [.issued a (emitE a (.wait (.word (flag d e)) .eq v0 (.atomic sc1 o1))),
           .issued a (emitE a (.bump ⟨.word (flag d e), .set, v1, .atomic sc2 o2⟩))]
        pc := Function.update s.pc a (some (.ready (k [some (.of .nat v0), none]))) } := by
  have hacc : AccessibleAt isSymm a (flag d e) := ⟨trivial, .inr (by simp [flag, isSymm])⟩
  have hni1 : NoInit (s.history ++ [.issued a (emitE a (.wait (.word (flag d e)) .eq v0 (.atomic sc1 o1)))]) :=
    noInit_snoc hni (fun _ _ => by simp [Occurrence.event?, emitE])
  have h1 := step.fire (l := d2Launch P m reach w) (s := s) (a := a)
    (h := emitE a (.wait (.word (flag d e)) .eq v0 (.atomic sc1 o1)))
    (t := [emitE a (.bump ⟨.word (flag d e), .set, v1, .atomic sc2 o2⟩)]) (k := k)
    (final := ⟨w.put s.mem (flag d e) (.of .nat v1),
      (s.history ++ [.issued a (emitE a (.wait (.word (flag d e)) .eq v0 (.atomic sc1 o1)))]) ++
        [.issued a (emitE a (.bump ⟨.word (flag d e), .set, v1, .atomic sc2 o2⟩))],
      s.pending⟩)
    (values := [some (.of .nat v0), none]) hpc
    (fun x hx => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hx; rcases hx with rfl | rfl <;> exact within_refl a)
    (.cons
      (fun _ _ _ h => by simp [emitE, Event.accesses] at h; obtain ⟨-, rfl, -⟩ := h; exact hacc)
      (fun _ p _ _ => not_inFlight_of_noInit hni p)
      (noFence_nonShmem_ctrl fun _ hb => by cases hb)
      (.wait a (.word (flag d e)) .eq v0 (.atomic sc1 o1) v0 hval rfl)
      (.cons
        (fun _ _ _ h => by simp [emitE, Event.accesses, Bump.accesses] at h; obtain ⟨-, rfl, -⟩ := h; exact hacc)
        (fun _ p _ _ => not_inFlight_of_noInit hni1 p)
        (noFence_nonShmem_ctrl fun b hb o hmo => by
          have hb' : b = ⟨.word (flag d e), .set, v1, .atomic sc2 o2⟩ := by
            simp only [emitE, Event.bump.injEq] at hb; exact hb.symm
          subst hb'; cases hmo)
        (.bump a ⟨.word (flag d e), .set, v1, .atomic sc2 o2⟩ v0 (fun h => by cases h))
        (.nil _)))
  simpa [List.append_assoc] using h1

/-- Helper: fire a `ctaBar` bump (`.phase`, non-word counter). -/
theorem step_ctaBarBump_gen {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    {s : Config Nat} {r : Fin 2} {t : Nat} {k : List (Option MemCell) → Nat}
    (hpc : s.pc (thr r t) = some (.waiting (ctaBarBump r t) [] k))
    (hni : NoInit s.history) :
    step (d2Launch P m reach w) s (.agent (thr r t))
      { mem := s.mem
        pending := s.pending
        history := s.history ++ [.issued (thr r t) (ctaBarBump r t)]
        pc := Function.update s.pc (thr r t) (some (.ready (k [none]))) } :=
  step_emit_gen hpc
    (fun _ _ _ h => by simp [Event.accesses, Bump.accesses, ctaBar] at h)
    hni (fun b hb o hmo => by
      have hb' : b = ⟨ctaBar r, .add, 1, .atomic .cta .release⟩ := by
        simp only [Event.bump.injEq] at hb; exact hb.symm
      subst hb'; cases hmo)
    (.bump (thr r t) ⟨ctaBar r, .add, 1, .atomic .cta .release⟩
      (Counter.value (d2Launch P m reach w).initialCount s.trace (ctaBar r)) (fun _ => rfl))

/-- Helper: fire a `ctaBar` wait when the counter value is `≥ n`. -/
theorem step_ctaBarWait_gen {T : Nat} {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    {s : Config Nat} {r : Fin 2} {t rnd : Nat} {k : List (Option MemCell) → Nat}
    (hpc : s.pc (thr r t) = some (.waiting (ctaBarWait T r t rnd) [] k))
    (hni : NoInit s.history)
    (hge : rnd * T ≤ Counter.value (d2Launch P m reach w).initialCount s.trace (ctaBar r)) :
    step (d2Launch P m reach w) s (.agent (thr r t))
      { mem := s.mem
        pending := s.pending
        history := s.history ++ [.issued (thr r t) (ctaBarWait T r t rnd)]
        pc := Function.update s.pc (thr r t) (some (.ready (k [none]))) } :=
  step_emit_gen hpc
    (fun _ _ _ h => by simp [Event.accesses, ctaBar] at h)
    hni (fun _ hb => by cases hb)
    (.wait (thr r t) (ctaBar r) .ge (rnd * T) (.atomic .cta .acquire)
      (Counter.value (d2Launch P m reach w).initialCount s.trace (ctaBar r)) rfl hge)

/-- Helper: fire `gridArrive r` on CTA 0. -/
theorem step_gridArrive_gen {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    {s : Config Nat} {r : Fin 2} {k : List (Option MemCell) → Nat}
    (hpc : s.pc (cta r 0) = some (.waiting (emitE (cta r 0) (.bump (gridArrive r))) [] k))
    (hni : NoInit s.history) :
    step (d2Launch P m reach w) s (.agent (cta r 0))
      { mem := s.mem
        pending := s.pending
        history := s.history ++ [.issued (cta r 0) (emitE (cta r 0) (.bump (gridArrive r)))]
        pc := Function.update s.pc (cta r 0) (some (.ready (k [none]))) } :=
  step_emit_gen hpc
    (fun _ _ _ h => by simp [gridArrive, Event.accesses, Bump.accesses, gridBar] at h)
    hni (fun b hb o hmo => by
      have hb' : b = gridArrive r := by simp only [Event.bump.injEq] at hb; exact hb.symm
      subst hb'; simp [gridArrive] at hmo)
    (.bump (cta r 0) (gridArrive r)
      (Counter.value (d2Launch P m reach w).initialCount s.trace (gridBar r)) (fun _ => rfl))

/-- Exact `Counter.value` update when appending a `ctaBar` add-1 occurrence to `s.history`. -/
theorem counterValue_snoc_add {l : Launch Nat} {h : History} {a : Agent} {r : Fin 2}
    {mo : Mode} :
    Counter.value l.initialCount
      ((h ++ [Occurrence.issued a (emitE a (.bump ⟨ctaBar r, .add, 1, mo⟩))]).filterMap Occurrence.event?)
      (ctaBar r) =
      Counter.value l.initialCount (h.filterMap Occurrence.event?) (ctaBar r) + 1 := by
  unfold Counter.value
  rw [List.filterMap_append, List.foldl_append]
  simp [Occurrence.event?, emitE, Event.bump?, SignalOp.apply]

theorem counterValue_snoc_other {l : Launch Nat} {h : History} {o : Occurrence} {r : Fin 2}
    (ho : ∀ b, (o.event?.bind fun x => x.2.bump?) = some b → b.counter ≠ ctaBar r) :
    Counter.value l.initialCount ((h ++ [o]).filterMap Occurrence.event?) (ctaBar r) =
      Counter.value l.initialCount (h.filterMap Occurrence.event?) (ctaBar r) := by
  unfold Counter.value
  rw [List.filterMap_append, List.foldl_append]
  cases he : o.event? with
  | none => simp [he]
  | some ae =>
    simp only [List.filterMap_cons, List.filterMap_nil, he, List.foldl_cons, List.foldl_nil]
    cases hb : ae.2.bump? with
    | none => rfl
    | some b =>
      have hne := ho b (by rw [he]; simpa using hb)
      simp [hne]

/-- `Counter.value` of `ctaBar r` is preserved when appending a 2-event CAS on `flag`. -/
theorem counterValue_snoc_cas {l : Launch Nat} {h : History} {a : Agent} {d e : Fin 2}
    {v0 v1 : Nat} {mo1 mo2 : Mode} {r : Fin 2} :
    Counter.value l.initialCount
      ((h ++ [Occurrence.issued a (emitE a (.wait (.word (flag d e)) .eq v0 mo1)),
              Occurrence.issued a (emitE a (.bump ⟨.word (flag d e), .set, v1, mo2⟩))]).filterMap Occurrence.event?)
      (ctaBar r) =
      Counter.value l.initialCount (h.filterMap Occurrence.event?) (ctaBar r) := by
  unfold Counter.value
  rw [List.filterMap_append, List.foldl_append]
  simp [Occurrence.event?, emitE, Event.bump?, ctaBar]

/-- Minimal state summary tracked along concrete `T = 2` negative-control runs. -/
structure Track (l : Launch Nat) (s : Config Nat)
    (pcC : Fin 2 → Nat) (pcT : Fin 2 → Fin 2 → Nat)
    (en ex : Fin 2 → Nat) (fl : Fin 2 → Fin 2 → Nat) (bar : Fin 2 → Nat) : Prop where
  hpcC : ∀ r : Fin 2, s.pc (cta r 0) = some (.ready (pcC r))
  hpcT : ∀ r t : Fin 2, s.pc (thr r t.val) = some (.ready (pcT r t))
  hEn : ∀ r : Fin 2, (s.mem.cell (entW r)).readAs .nat = some (en r)
  hEx : ∀ r : Fin 2, (s.mem.cell (extW r)).readAs .nat = some (ex r)
  hFl : ∀ d e : Fin 2, (s.mem.cell (flag d e)).readAs .nat = some (fl d e)
  hBar : ∀ r : Fin 2, Counter.value l.initialCount s.trace (ctaBar r) = bar r
  noInit : NoInit s.history
  noArr0 : ∀ j < s.history.length,
    (s.history[j]? >>= Occurrence.event?) ≠ some (cta 0 0, .bump (gridArrive 0))

theorem track_cast {l : Launch Nat} {s : Config Nat}
    {pcC pcC' : Fin 2 → Nat} {pcT pcT' : Fin 2 → Fin 2 → Nat}
    {en en' ex ex' : Fin 2 → Nat} {fl fl' : Fin 2 → Fin 2 → Nat} {bar bar' : Fin 2 → Nat}
    (htr : Track l s pcC pcT en ex fl bar)
    (h1 : ∀ r, pcC r = pcC' r) (h2 : ∀ r t, pcT r t = pcT' r t)
    (h3 : ∀ r, en r = en' r) (h4 : ∀ r, ex r = ex' r)
    (h5 : ∀ d e, fl d e = fl' d e) (h6 : ∀ r, bar r = bar' r) :
    Track l s pcC' pcT' en' ex' fl' bar' where
  hpcC r := h1 r ▸ htr.hpcC r
  hpcT r t := h2 r t ▸ htr.hpcT r t
  hEn r := h3 r ▸ htr.hEn r
  hEx r := h4 r ▸ htr.hEx r
  hFl d e := h5 d e ▸ htr.hFl d e
  hBar r := h6 r ▸ htr.hBar r
  noInit := htr.noInit
  noArr0 := htr.noArr0

theorem track_init {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} (hpre : D2Pre P init)
    (hT : ∀ r t : Fin 2, plan P m (thr r t.val) ≠ none) :
    Track (d2Launch P m reach w) ((d2Launch P m reach w).initial init)
      (fun _ => 0) (fun _ _ => 0) (fun _ => 0) (fun _ => 0) (fun _ _ => 0) (fun _ => 0) where
  hpcC r := by simp [Launch.initial, d2Launch, planLaunch, plan_cta]
  hpcT r t := by simp [Launch.initial, d2Launch, planLaunch, Option.ne_none_iff_exists'.mp (hT r t)]
  hEn r := hpre.2.2 r 0
  hEx r := hpre.2.2 r 1
  hFl d e := hpre.2.1 d e
  hBar r := by simp [Launch.initial, Machine.trace, Counter.value, d2Launch, planLaunch, Launch.initialCount, ctaBar]
  noInit o ho := by simp [Launch.initial] at ho
  noArr0 j hj := by simp [Launch.initial] at hj

theorem noArr0_snoc {h : History} {o : Occurrence}
    (hno : ∀ j < h.length, (h[j]? >>= Occurrence.event?) ≠ some (cta 0 0, .bump (gridArrive 0)))
    (ho : o.event? ≠ some (cta 0 0, .bump (gridArrive 0))) :
    ∀ j < (h ++ [o]).length, ((h ++ [o])[j]? >>= Occurrence.event?) ≠ some (cta 0 0, .bump (gridArrive 0)) := by
  intro j hj
  simp only [List.length_append, List.length_singleton] at hj
  by_cases hlt : j < h.length
  · rw [List.getElem?_append_left hlt]; exact hno j hlt
  · have heq : j = h.length := by omega
    subst heq; rw [List.getElem?_append_right (le_refl _)]; simpa using ho

theorem noArr0_append2 {h : History} {o1 o2 : Occurrence}
    (hno : ∀ j < h.length, (h[j]? >>= Occurrence.event?) ≠ some (cta 0 0, .bump (gridArrive 0)))
    (h1 : o1.event? ≠ some (cta 0 0, .bump (gridArrive 0)))
    (h2 : o2.event? ≠ some (cta 0 0, .bump (gridArrive 0))) :
    ∀ j < (h ++ [o1, o2]).length, ((h ++ [o1, o2])[j]? >>= Occurrence.event?) ≠ some (cta 0 0, .bump (gridArrive 0)) := by
  have : h ++ [o1, o2] = (h ++ [o1]) ++ [o2] := by simp
  rw [this]; exact noArr0_snoc (noArr0_snoc hno h1) h2

/-- Generic cursor formula for any `plan P m a = some pl` at step `k`. -/
theorem next_cursor_of_plan {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    {a : Agent} {pl : Plan} {k : Nat} {st : Step} (hpl : plan P m a = some pl)
    (hst : pl.steps[k]? = some st) (σ : DistState) :
    (((d2Launch P m reach w).program a).next k σ).cursor =
      some (.waiting st.head st.tail (fun _ => k + 1)) := by
  show (match plan P m a with
    | none => Next.finish
    | some pl => match pl.steps[k]? with
      | some st => .emitGroup st.head st.tail (fun _ => k + 1)
      | none => .finish).cursor = _
  rw [hpl]; dsimp only; rw [hst]; rfl

theorem seg_of_plan {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    {a : Agent} {pl : Plan} {k : Nat} {st : Step} (hpl : plan P m a = some pl)
    (hst : pl.steps[k]? = some st) :
    ((d2Launch P m reach w).program a).segment k = st.seg := by
  rw [seg_eq, hpl]; simp [hst]

/-- Reusable 2-step combinator: idle segment + single word-add (`ctaEntry` or `threadExit`). -/
theorem run_idle_addWord {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    {s0 s : Config Nat} {cs0 : Schedule} {a : Agent} {pl : Plan} {k : Nat} {p : Addr}
    {sc : Scope} {ord : MemOrder} {old : Nat}
    (hprev : Run (d2Launch P m reach w) s0 cs0 s)
    (hpc : s.pc a = some (.ready k)) (hpl : plan P m a = some pl)
    (hst : pl.steps[k]? = some (ev a (.bump ⟨.word p, .add, 1, .atomic sc ord⟩)))
    (hacc : AccessibleAt isSymm a p) (hni : NoInit s.history)
    (hval : (s.mem.cell p).readAs .nat = some old) :
    ∃ cs, NoInit ((s.history ++ [.segment a ∅ ∅]) ++
        [.issued a (emitE a (.bump ⟨.word p, .add, 1, .atomic sc ord⟩))]) ∧
      Run (d2Launch P m reach w) s0 cs
      { mem := w.put s.mem p (.of .nat (old + 1))
        pending := s.pending
        history := (s.history ++ [.segment a ∅ ∅]) ++
          [.issued a (emitE a (.bump ⟨.word p, .add, 1, .atomic sc ord⟩))]
        pc := Function.update s.pc a (some (.ready (k + 1))) } := by
  have st1 := step_idleSeg_gen (P := P) (m := m) (reach := reach) (w := w) hpc (seg_of_plan hpl hst)
  rw [next_cursor_of_plan hpl hst] at st1; dsimp only [ev] at st1
  have hni1 : NoInit (s.history ++ [.segment a ∅ ∅]) := noInit_snoc hni (fun _ _ => by simp [Occurrence.event?])
  have st2 := step_addWord_gen (P := P) (m := m) (reach := reach) (w := w)
    (s := ⟨⟨s.mem, s.history ++ [.segment a ∅ ∅], s.pending⟩,
      Function.update s.pc a (some (.waiting (emitE a (.bump ⟨.word p, .add, 1, .atomic sc ord⟩)) [] (fun _ => k + 1)))⟩)
    (Function.update_self a _ s.pc) hacc hni1 hval
  simp only [Function.update_idem] at st2
  exact ⟨_, noInit_snoc hni1 (fun _ _ => by simp [Occurrence.event?, emitE]),
    run_trans hprev (.cons st1 (run_one st2))⟩

/-- Reusable 2-step combinator: idle segment + single word-wait (`ctaExit` or `threadEntry`). -/
theorem run_idle_waitWord {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    {s0 s : Config Nat} {cs0 : Schedule} {a : Agent} {pl : Plan} {k : Nat} {p : Addr}
    {n : Nat} {mo : Mode} {cur : Nat}
    (hprev : Run (d2Launch P m reach w) s0 cs0 s)
    (hpc : s.pc a = some (.ready k)) (hpl : plan P m a = some pl)
    (hst : pl.steps[k]? = some (ev a (.wait (.word p) .ge n mo)))
    (hacc : AccessibleAt isSymm a p) (hni : NoInit s.history)
    (hval : (s.mem.cell p).readAs .nat = some cur) (hge : n ≤ cur) :
    ∃ cs, NoInit ((s.history ++ [.segment a ∅ ∅]) ++
        [.issued a (emitE a (.wait (.word p) .ge n mo))]) ∧
      Run (d2Launch P m reach w) s0 cs
      { mem := s.mem
        pending := s.pending
        history := (s.history ++ [.segment a ∅ ∅]) ++
          [.issued a (emitE a (.wait (.word p) .ge n mo))]
        pc := Function.update s.pc a (some (.ready (k + 1))) } := by
  have st1 := step_idleSeg_gen (P := P) (m := m) (reach := reach) (w := w) hpc (seg_of_plan hpl hst)
  rw [next_cursor_of_plan hpl hst] at st1; dsimp only [ev] at st1
  have hni1 : NoInit (s.history ++ [.segment a ∅ ∅]) := noInit_snoc hni (fun _ _ => by simp [Occurrence.event?])
  have st2 := step_waitWord_gen (P := P) (m := m) (reach := reach) (w := w)
    (s := ⟨⟨s.mem, s.history ++ [.segment a ∅ ∅], s.pending⟩,
      Function.update s.pc a (some (.waiting (emitE a (.wait (.word p) .ge n mo)) [] (fun _ => k + 1)))⟩)
    (Function.update_self a _ s.pc) hacc hni1 hval hge
  simp only [Function.update_idem] at st2
  exact ⟨_, noInit_snoc hni1 (fun _ _ => by simp [Occurrence.event?, emitE]),
    run_trans hprev (.cons st1 (run_one st2))⟩

/-- Reusable 2-step combinator: idle segment + 2-event CAS (`pub` or `con`) on `flag d e`. -/
theorem run_idle_cas {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    {s0 s : Config Nat} {cs0 : Schedule} {a : Agent} {pl : Plan} {k : Nat} {d e : Fin 2} {v0 v1 : Nat}
    {sc1 sc2 : Scope} {o1 o2 : MemOrder}
    (hprev : Run (d2Launch P m reach w) s0 cs0 s)
    (hpc : s.pc a = some (.ready k)) (hpl : plan P m a = some pl)
    (hst : pl.steps[k]? = some ⟨idleSeg a,
      emitE a (.wait (.word (flag d e)) .eq v0 (.atomic sc1 o1)),
      [emitE a (.bump ⟨.word (flag d e), .set, v1, .atomic sc2 o2⟩)]⟩)
    (hni : NoInit s.history)
    (hval : (s.mem.cell (flag d e)).readAs .nat = some v0) :
    ∃ cs, NoInit ((s.history ++ [.segment a ∅ ∅]) ++
        [.issued a (emitE a (.wait (.word (flag d e)) .eq v0 (.atomic sc1 o1))),
         .issued a (emitE a (.bump ⟨.word (flag d e), .set, v1, .atomic sc2 o2⟩))]) ∧
      Run (d2Launch P m reach w) s0 cs
      { mem := w.put s.mem (flag d e) (.of .nat v1)
        pending := s.pending
        history := (s.history ++ [.segment a ∅ ∅]) ++
          [.issued a (emitE a (.wait (.word (flag d e)) .eq v0 (.atomic sc1 o1))),
           .issued a (emitE a (.bump ⟨.word (flag d e), .set, v1, .atomic sc2 o2⟩))]
        pc := Function.update s.pc a (some (.ready (k + 1))) } := by
  have st1 := step_idleSeg_gen (P := P) (m := m) (reach := reach) (w := w) hpc (seg_of_plan hpl hst)
  rw [next_cursor_of_plan hpl hst] at st1; dsimp only at st1
  have hni1 : NoInit (s.history ++ [.segment a ∅ ∅]) := noInit_snoc hni (fun _ _ => by simp [Occurrence.event?])
  have st2 := step_cas_gen (P := P) (m := m) (reach := reach) (w := w)
    (s := ⟨⟨s.mem, s.history ++ [.segment a ∅ ∅], s.pending⟩,
      Function.update s.pc a (some (.waiting
        (emitE a (.wait (.word (flag d e)) .eq v0 (.atomic sc1 o1)))
        [emitE a (.bump ⟨.word (flag d e), .set, v1, .atomic sc2 o2⟩)] (fun _ => k + 1)))⟩)
    (Function.update_self a _ s.pc) hni1 hval
  simp only [Function.update_idem] at st2
  exact ⟨_, noInit_append2 hni1 (fun _ _ => by simp [Occurrence.event?, emitE])
    (fun _ _ => by simp [Occurrence.event?, emitE]),
    run_trans hprev (.cons st1 (run_one st2))⟩

/-- Reusable 2-step combinator: idle segment + `ctaBarBump`. -/
theorem run_idle_barBump {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    {s0 s : Config Nat} {cs0 : Schedule} {r : Fin 2} {t : Nat} {pl : Plan} {k : Nat}
    (hprev : Run (d2Launch P m reach w) s0 cs0 s)
    (hpc : s.pc (thr r t) = some (.ready k)) (hpl : plan P m (thr r t) = some pl)
    (hst : pl.steps[k]? = some (ev (thr r t) (ctaBarBump r t).event))
    (hni : NoInit s.history) :
    ∃ cs, NoInit ((s.history ++ [.segment (thr r t) ∅ ∅]) ++ [.issued (thr r t) (ctaBarBump r t)]) ∧
      Run (d2Launch P m reach w) s0 cs
      { mem := s.mem
        pending := s.pending
        history := (s.history ++ [.segment (thr r t) ∅ ∅]) ++ [.issued (thr r t) (ctaBarBump r t)]
        pc := Function.update s.pc (thr r t) (some (.ready (k + 1))) } := by
  have st1 := step_idleSeg_gen (P := P) (m := m) (reach := reach) (w := w) hpc (seg_of_plan hpl hst)
  rw [next_cursor_of_plan hpl hst] at st1; dsimp only [ev] at st1
  have hni1 : NoInit (s.history ++ [.segment (thr r t) ∅ ∅]) := noInit_snoc hni (fun _ _ => by simp [Occurrence.event?])
  have st2 := step_ctaBarBump_gen (P := P) (m := m) (reach := reach) (w := w)
    (s := ⟨⟨s.mem, s.history ++ [.segment (thr r t) ∅ ∅], s.pending⟩,
      Function.update s.pc (thr r t) (some (.waiting (ctaBarBump r t) [] (fun _ => k + 1)))⟩)
    (Function.update_self (thr r t) _ s.pc) hni1
  simp only [Function.update_idem] at st2
  exact ⟨_, noInit_snoc hni1 (fun _ _ => by simp [Occurrence.event?, ctaBarBump, emitE]),
    run_trans hprev (.cons st1 (run_one st2))⟩

/-- Reusable 2-step combinator: idle segment + `ctaBarWait`. -/
theorem run_idle_barWait {T : Nat} {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    {s0 s : Config Nat} {cs0 : Schedule} {r : Fin 2} {t rnd : Nat} {pl : Plan} {k : Nat}
    (hprev : Run (d2Launch P m reach w) s0 cs0 s)
    (hpc : s.pc (thr r t) = some (.ready k)) (hpl : plan P m (thr r t) = some pl)
    (hst : pl.steps[k]? = some (ev (thr r t) (ctaBarWait T r t rnd).event))
    (hni : NoInit s.history)
    (hge : rnd * T ≤ Counter.value (d2Launch P m reach w).initialCount s.trace (ctaBar r)) :
    ∃ cs, NoInit ((s.history ++ [.segment (thr r t) ∅ ∅]) ++ [.issued (thr r t) (ctaBarWait T r t rnd)]) ∧
      Run (d2Launch P m reach w) s0 cs
      { mem := s.mem
        pending := s.pending
        history := (s.history ++ [.segment (thr r t) ∅ ∅]) ++ [.issued (thr r t) (ctaBarWait T r t rnd)]
        pc := Function.update s.pc (thr r t) (some (.ready (k + 1))) } := by
  have st1 := step_idleSeg_gen (P := P) (m := m) (reach := reach) (w := w) hpc (seg_of_plan hpl hst)
  rw [next_cursor_of_plan hpl hst] at st1; dsimp only [ev] at st1
  have hni1 : NoInit (s.history ++ [.segment (thr r t) ∅ ∅]) := noInit_snoc hni (fun _ _ => by simp [Occurrence.event?])
  have hge' : rnd * T ≤ Counter.value (d2Launch P m reach w).initialCount
      (Config.mk ⟨s.mem, s.history ++ [.segment (thr r t) ∅ ∅], s.pending⟩
         (Function.update s.pc (thr r t) (some (.waiting (ctaBarWait T r t rnd) [] (fun _ => k + 1))))).trace
      (ctaBar r) := by
    rw [Machine.trace, counterValue_snoc_other (o := .segment (thr r t) ∅ ∅)
      (fun b hb => by simp [Occurrence.event?] at hb)]
    exact hge
  have st2 := step_ctaBarWait_gen (T := T) (P := P) (m := m) (reach := reach) (w := w)
    (s := ⟨⟨s.mem, s.history ++ [.segment (thr r t) ∅ ∅], s.pending⟩,
      Function.update s.pc (thr r t) (some (.waiting (ctaBarWait T r t rnd) [] (fun _ => k + 1)))⟩)
    (Function.update_self (thr r t) _ s.pc) hni1 hge'
  simp only [Function.update_idem] at st2
  exact ⟨_, noInit_snoc hni1 (fun _ _ => by simp [Occurrence.event?, ctaBarWait, emitE]),
    run_trans hprev (.cons st1 (run_one st2))⟩

/-- Reusable 2-step combinator: `exchThreadSeg` + `threadExit`. -/
theorem run_exch_exit {T : Nat} {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    {s0 s : Config Nat} {cs0 : Schedule} {r : Fin 2} {t : Nat} {pl : Plan} {k old : Nat}
    (hprev : Run (d2Launch P m reach w) s0 cs0 s)
    (hpc : s.pc (thr r t) = some (.ready k)) (hpl : plan P m (thr r t) = some pl)
    (hst : pl.steps[k]? = some ⟨exchThreadSeg T P r t, emitE (thr r t) (threadExit perCta (cta0Cta r)), []⟩)
    (hni : NoInit s.history)
    (hval : (s.mem.cell (extW r)).readAs .nat = some old) :
    ∃ cs mem', NoInit ((s.history ++ [.segment (thr r t) (exSrc P r '' exWThread T P r t) (exWThread T P r t)]) ++
        [.issued (thr r t) (emitE (thr r t) (threadExit perCta (cta0Cta r)))]) ∧
      (∀ q, q.region ≠ ("out_splits" : RegionName) → q.region ≠ ("source_offset" : RegionName) →
        mem'.cell q = (w.put s.mem (extW r) (.of .nat (old + 1))).cell q) ∧
      Run (d2Launch P m reach w) s0 cs
      { mem := mem'
        pending := s.pending
        history := (s.history ++ [.segment (thr r t) (exSrc P r '' exWThread T P r t) (exWThread T P r t)]) ++
          [.issued (thr r t) (emitE (thr r t) (threadExit perCta (cta0Cta r)))]
        pc := Function.update s.pc (thr r t) (some (.ready (k + 1))) } := by
  obtain ⟨mem1, hrun, st1⟩ := step_exchSeg_gen (T := T) (P := P) (m := m) (reach := reach) (w := w)
    hpc (seg_of_plan hpl hst) hni
  rw [next_cursor_of_plan hpl hst] at st1; dsimp only at st1
  have hmem1 : ∀ q, q.region ≠ ("out_splits" : RegionName) → q.region ≠ ("source_offset" : RegionName) →
      mem1.cell q = s.mem.cell q := by
    intro q h1 h2
    have hnot : q ∉ exWThread T P r t := by
      rintro ⟨idx, -, -, rfl | rfl⟩
      · exact h1 rfl
      · exact h2 rfl
    simp only [exchThreadSeg, copySegThread, Option.some.injEq] at hrun
    have hvis : ∀ p ∈ exWThread T P r t, ViewName.Visible (thr r t) p := fun p hp => by
      obtain ⟨idx, -, -, hp | hp⟩ := hp <;> exact hp ▸ ViewName.visible_global _ _ _ _
    rw [← hrun, copySegThread_cell _ _ _ _ _ q hvis, if_neg hnot]
  have hval1 : (mem1.cell (extW r)).readAs .nat = some old := by
    rw [hmem1 _ (by simp [extW, perCta]) (by simp [extW, perCta])]; exact hval
  have hni1 : NoInit (s.history ++ [.segment (thr r t) (exSrc P r '' exWThread T P r t) (exWThread T P r t)]) :=
    noInit_snoc hni (fun _ _ => by simp [Occurrence.event?])
  have st2 := step_addWord_gen (P := P) (m := m) (reach := reach) (w := w)
    (sc := .gpu) (ord := .release) (k := fun _ => k + 1)
    (s := ⟨⟨mem1, s.history ++ [.segment (thr r t) (exSrc P r '' exWThread T P r t) (exWThread T P r t)], s.pending⟩,
      Function.update s.pc (thr r t) (some (.waiting (emitE (thr r t) (threadExit perCta (cta0Cta r))) [] (fun _ => k + 1)))⟩)
    (by simp only [Function.update_self, threadExit, extW]) (accessibleAt_extW_thr r t) hni1 hval1
  simp only [Function.update_idem] at st2
  refine ⟨_, w.put mem1 (extW r) (.of .nat (old + 1)),
    noInit_snoc hni1 (fun _ _ => by simp [Occurrence.event?, emitE, threadExit]),
    fun q h1 h2 => ?_, run_trans hprev (.cons st1 (run_one st2))⟩
  by_cases hq : q = extW r
  · subst hq; rw [w.read_same, w.read_same]
  · rw [w.read_other _ _ _ _ hq, w.read_other _ _ _ _ hq, hmem1 q h1 h2]

/-- Reusable 1-step combinator: execute `exchThreadSeg` on `thr r t` and append to a `Run`. -/
theorem run_exchSeg_only {T : Nat} {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    {s0 s : Config Nat} {cs0 : Schedule} {r : Fin 2} {t : Nat} {pl : Plan} {k : Nat} {st : Step}
    (hprev : Run (d2Launch P m reach w) s0 cs0 s)
    (hpc : s.pc (thr r t) = some (.ready k)) (hpl : plan P m (thr r t) = some pl)
    (hst : pl.steps[k]? = some st) (hseg : st.seg = exchThreadSeg T P r t)
    (hni : NoInit s.history) :
    ∃ cs mem', Run (d2Launch P m reach w) s0 cs
      { mem := mem'
        pending := s.pending
        history := s.history ++ [.segment (thr r t) (exSrc P r '' exWThread T P r t) (exWThread T P r t)]
        pc := Function.update s.pc (thr r t) (some (.waiting st.head st.tail (fun _ => k + 1))) } := by
  have hseg' : ((d2Launch P m reach w).program (thr r t)).segment k = exchThreadSeg T P r t := by
    rw [seg_of_plan hpl hst, hseg]
  obtain ⟨mem1, -, st1⟩ := step_exchSeg_gen (T := T) (P := P) (m := m) (reach := reach) (w := w) hpc hseg' hni
  rw [next_cursor_of_plan hpl hst] at st1
  exact ⟨_, mem1, run_trans hprev (run_one st1)⟩

/-- Reusable 2-step combinator: CTA 0 `scanSeg` + `gridArrive 0` → yields `FirstArrival` at `j`! -/
theorem run_cta0_scan_arrive {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    {s0 s : Config Nat} {cs0 : Schedule} {k : Nat}
    (hprev : Run (d2Launch P m reach w) s0 cs0 s)
    (hpc : s.pc (cta 0 0) = some (.ready k))
    (hst : (ctaSteps P m 0 0)[k]? = some ⟨scanSeg P 0, emitE (cta 0 0) (.bump (gridArrive 0)), []⟩)
    (hni : NoInit s.history)
    (hno : ∀ j < s.history.length, (s.history[j]? >>= Occurrence.event?) ≠ some (cta 0 0, .bump (gridArrive 0))) :
    ∃ cs u j, Run (d2Launch P m reach w) s0 cs u ∧
      NoInit u.history ∧
      j < u.history.length ∧
      FirstArrival u.history 0 j ∧
      (∀ a, a ≠ cta 0 0 → u.pc a = s.pc a) ∧
      (∀ q, q.region ≠ ("local_split_offset" : RegionName) → u.mem.cell q = s.mem.cell q) := by
  have hpl : plan P m (cta 0 0) = some ⟨ctaSteps P m 0 0, writeback P 0 0⟩ := plan_cta P m 0 0
  obtain ⟨mem1, hrun, st1⟩ := step_scanSeg_gen (P := P) (m := m) (reach := reach) (w := w)
    hpc (seg_of_plan hpl hst) hni
  rw [next_cursor_of_plan hpl hst] at st1; dsimp only at st1
  have hmem1 : ∀ q, q.region ≠ ("local_split_offset" : RegionName) → mem1.cell q = s.mem.cell q := by
    intro q hq
    have hrun' : s.mem.setView (.cta ⟨(0 : Fin 2).val, [0]⟩)
        { s.mem.view (.cta ⟨(0 : Fin 2).val, [0]⟩) with mem := calcMem ⟨(0 : Fin 2).val, [0]⟩ (scanW P 0) (scanVal 0) s.mem } = mem1 :=
      Option.some.inj hrun
    have hvis : ∀ p ∈ scanW P 0, ViewName.Visible (.cta ⟨(0 : Fin 2).val, [0]⟩) p := fun p hp => by
      obtain ⟨j, -, rfl⟩ := hp; exact ViewName.visible_global _ _ _ _
    have hnot : q ∉ scanW P 0 := by rintro ⟨j, -, rfl⟩; exact hq rfl
    rw [← hrun', calcSeg_cell _ _ _ _ q hvis, if_neg hnot]
  have hni1 : NoInit (s.history ++ [.segment (cta 0 0) (scanR P 0) (scanW P 0)]) :=
    noInit_snoc hni (fun _ _ => by simp [Occurrence.event?])
  have st2 := step_gridArrive_gen (P := P) (m := m) (reach := reach) (w := w)
    (r := 0) (k := fun _ => k + 1)
    (s := ⟨⟨mem1, s.history ++ [.segment (cta 0 0) (scanR P 0) (scanW P 0)], s.pending⟩,
      Function.update s.pc (cta 0 0) (some (.waiting (emitE (cta 0 0) (.bump (gridArrive 0))) [] (fun _ => k + 1)))⟩)
    (Function.update_self (cta 0 0) _ s.pc) hni1
  simp only [Function.update_idem] at st2
  refine ⟨_, _, (s.history ++ [Occurrence.segment (cta 0 0) (scanR P 0) (scanW P 0)]).length,
    run_trans hprev (.cons st1 (run_one st2)),
    noInit_snoc hni1 (fun _ _ => by simp [Occurrence.event?, emitE]),
    by simp, ?_, fun a ha => Function.update_of_ne ha _ _, hmem1⟩
  refine ⟨?_, fun k' hk' => ?_⟩
  · simp [Occurrence.event?, emitE]
  · rw [List.getElem?_append_left hk']
    exact noArr0_snoc hno (by simp [Occurrence.event?]) k' hk'

/-- `FirstArrival` is preserved when appending further occurrences to a history. -/
theorem firstArrival_append {h ext : History} {r : Fin 2} {j : Nat}
    (hfa : FirstArrival h r j) (hj : j < h.length) : FirstArrival (h ++ ext) r j :=
  ⟨by rw [List.getElem?_append_left hj]; exact hfa.1,
   fun k hk => by rw [List.getElem?_append_left (by omega)]; exact hfa.2 k hk⟩

/-! #### O(1)-size `Track`-preserving step combinators (universal in `r, t : Fin 2`) -/

theorem tr_ctaEntry {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    {s0 s : Config Nat} {cs0 : Schedule} {pcC : Fin 2 → Nat} {pcT : Fin 2 → Fin 2 → Nat}
    {en ex : Fin 2 → Nat} {fl : Fin 2 → Fin 2 → Nat} {bar : Fin 2 → Nat} (r : Fin 2)
    (hprev : Run (d2Launch P m reach w) s0 cs0 s) (htr : Track (d2Launch P m reach w) s pcC pcT en ex fl bar)
    (hst : (ctaSteps P m r 0)[pcC r]? = some (ev (cta r 0) (ctaEntry perCta (cta0Cta r)))) :
    ∃ cs u, Run (d2Launch P m reach w) s0 cs u ∧
      Track (d2Launch P m reach w) u (fun r' => pcC r' + if r' = r then 1 else 0) pcT
        (fun r' => en r' + if r' = r then 1 else 0) ex fl bar := by
  have hst' : (ctaSteps P m r 0)[pcC r]? = some (ev (cta r 0)
      (.bump ⟨.word (entW r), .add, 1, .atomic .gpu .release⟩)) := by simpa [ctaEntry, entW] using hst
  obtain ⟨cs, hni, hrun⟩ := run_idle_addWord (P := P) (m := m) (reach := reach) (w := w)
    hprev (htr.hpcC r) (plan_cta P m r 0) hst' (accessibleAt_entW_cta r) htr.noInit (htr.hEn r)
  refine ⟨cs, _, hrun, ⟨?_, ?_, ?_, ?_, ?_, ?_, hni, ?_⟩⟩
  · intro r'; dsimp only; by_cases h : r' = r
    · subst h; simp
    · simp only [if_neg h, Nat.add_zero]; rw [Function.update_of_ne (fun he => h (cta0_eq.mp he))]; exact htr.hpcC r'
  · intro r' t'; dsimp only; rw [Function.update_of_ne (thr_ne_cta r' r 0 t'.val)]; exact htr.hpcT r' t'
  · intro r'; dsimp only; by_cases h : r' = r
    · subst h; simp [w.read_same]
    · simp only [if_neg h, Nat.add_zero]; rw [w.read_other _ _ _ _ (fun he => h (entW_inj he))]; exact htr.hEn r'
  · intro r'; dsimp only; rw [w.read_other _ _ _ _ (Ne.symm (entW_ne_extW r r'))]; exact htr.hEx r'
  · intro d e; dsimp only; rw [w.read_other _ _ _ _ (Ne.symm (entW_ne_flag r d e))]; exact htr.hFl d e
  · intro r'; simp only [Machine.trace]
    rw [counterValue_snoc_other (fun b hb => by
          simp only [Occurrence.event?, emitE, Option.bind_some, Event.bump?, Option.some.injEq] at hb
          subst hb; simp [ctaBar]),
        counterValue_snoc_other (fun b hb => by simp [Occurrence.event?] at hb)]
    exact htr.hBar r'
  · exact noArr0_snoc (noArr0_snoc htr.noArr0 (by simp [Occurrence.event?]))
      (by simp [Occurrence.event?, emitE, gridArrive, gridBar])

theorem tr_ctaExit {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    {s0 s : Config Nat} {cs0 : Schedule} {pcC : Fin 2 → Nat} {pcT : Fin 2 → Fin 2 → Nat}
    {en ex : Fin 2 → Nat} {fl : Fin 2 → Fin 2 → Nat} {bar : Fin 2 → Nat} (r : Fin 2) (rnd : Nat)
    (hprev : Run (d2Launch P m reach w) s0 cs0 s) (htr : Track (d2Launch P m reach w) s pcC pcT en ex fl bar)
    (hst : (ctaSteps P m r 0)[pcC r]? = some (ev (cta r 0) (ctaExit perCta (cta0Cta r) rnd 2)))
    (hge : rnd * 2 ≤ ex r) :
    ∃ cs u, Run (d2Launch P m reach w) s0 cs u ∧
      Track (d2Launch P m reach w) u (fun r' => pcC r' + if r' = r then 1 else 0) pcT en ex fl bar := by
  have hst' : (ctaSteps P m r 0)[pcC r]? = some (ev (cta r 0)
      (.wait (.word (extW r)) .ge (rnd * 2) (.atomic .gpu .acquire))) := by simpa [ctaExit, extW] using hst
  obtain ⟨cs, hni, hrun⟩ := run_idle_waitWord (P := P) (m := m) (reach := reach) (w := w)
    hprev (htr.hpcC r) (plan_cta P m r 0) hst' (accessibleAt_extW_cta r) htr.noInit (htr.hEx r) hge
  refine ⟨cs, _, hrun, ⟨?_, ?_, htr.hEn, htr.hEx, htr.hFl, ?_, hni, ?_⟩⟩
  · intro r'; dsimp only; by_cases h : r' = r
    · subst h; simp
    · simp only [if_neg h, Nat.add_zero]; rw [Function.update_of_ne (fun he => h (cta0_eq.mp he))]; exact htr.hpcC r'
  · intro r' t'; dsimp only; rw [Function.update_of_ne (thr_ne_cta r' r 0 t'.val)]; exact htr.hpcT r' t'
  · intro r'; simp only [Machine.trace]
    rw [counterValue_snoc_other (fun b hb => by simp [Occurrence.event?, emitE, Event.bump?] at hb),
        counterValue_snoc_other (fun b hb => by simp [Occurrence.event?] at hb)]
    exact htr.hBar r'
  · exact noArr0_snoc (noArr0_snoc htr.noArr0 (by simp [Occurrence.event?]))
      (by simp [Occurrence.event?, emitE])

theorem tr_thrEntry {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    {s0 s : Config Nat} {cs0 : Schedule} {pcC : Fin 2 → Nat} {pcT : Fin 2 → Fin 2 → Nat}
    {en ex : Fin 2 → Nat} {fl : Fin 2 → Fin 2 → Nat} {bar : Fin 2 → Nat}
    (r t : Fin 2) (rnd : Nat) {pl : Plan}
    (hprev : Run (d2Launch P m reach w) s0 cs0 s) (htr : Track (d2Launch P m reach w) s pcC pcT en ex fl bar)
    (hpl : plan P m (thr r t.val) = some pl)
    (hst : pl.steps[pcT r t]? = some (ev (thr r t.val) (threadEntry perCta (cta0Cta r) rnd)))
    (hge : rnd ≤ en r) :
    ∃ cs u, Run (d2Launch P m reach w) s0 cs u ∧
      Track (d2Launch P m reach w) u pcC (fun r' t' => pcT r' t' + if r' = r ∧ t' = t then 1 else 0)
        en ex fl bar := by
  have hst' : pl.steps[pcT r t]? = some (ev (thr r t.val)
      (.wait (.word (entW r)) .ge rnd (.atomic .gpu .acquire))) := by simpa [threadEntry, entW] using hst
  obtain ⟨cs, hni, hrun⟩ := run_idle_waitWord (P := P) (m := m) (reach := reach) (w := w)
    hprev (htr.hpcT r t) hpl hst' (accessibleAt_entW_thr r t.val) htr.noInit (htr.hEn r) hge
  refine ⟨cs, _, hrun, ⟨?_, ?_, htr.hEn, htr.hEx, htr.hFl, ?_, hni, ?_⟩⟩
  · intro r'; dsimp only; rw [Function.update_of_ne (Ne.symm (thr_ne_cta r r' 0 t.val))]; exact htr.hpcC r'
  · intro r' t'; dsimp only; by_cases h : r' = r ∧ t' = t
    · obtain ⟨rfl, rfl⟩ := h; simp
    · simp only [if_neg h, Nat.add_zero]
      rw [Function.update_of_ne (fun he => by
        obtain ⟨h1, h2⟩ := thr_inj.mp he; exact h ⟨h1, Fin.ext h2⟩)]
      exact htr.hpcT r' t'
  · intro r'; simp only [Machine.trace]
    rw [counterValue_snoc_other (fun b hb => by simp [Occurrence.event?, emitE, Event.bump?] at hb),
        counterValue_snoc_other (fun b hb => by simp [Occurrence.event?] at hb)]
    exact htr.hBar r'
  · exact noArr0_snoc (noArr0_snoc htr.noArr0 (by simp [Occurrence.event?]))
      (by simp [Occurrence.event?, emitE])

theorem tr_thrExit {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    {s0 s : Config Nat} {cs0 : Schedule} {pcC : Fin 2 → Nat} {pcT : Fin 2 → Fin 2 → Nat}
    {en ex : Fin 2 → Nat} {fl : Fin 2 → Fin 2 → Nat} {bar : Fin 2 → Nat}
    (r t : Fin 2) {pl : Plan}
    (hprev : Run (d2Launch P m reach w) s0 cs0 s) (htr : Track (d2Launch P m reach w) s pcC pcT en ex fl bar)
    (hpl : plan P m (thr r t.val) = some pl)
    (hst : pl.steps[pcT r t]? = some (ev (thr r t.val) (threadExit perCta (cta0Cta r)))) :
    ∃ cs u, Run (d2Launch P m reach w) s0 cs u ∧
      Track (d2Launch P m reach w) u pcC (fun r' t' => pcT r' t' + if r' = r ∧ t' = t then 1 else 0)
        en (fun r' => ex r' + if r' = r then 1 else 0) fl bar := by
  have hst' : pl.steps[pcT r t]? = some (ev (thr r t.val)
      (.bump ⟨.word (extW r), .add, 1, .atomic .gpu .release⟩)) := by simpa [threadExit, extW] using hst
  obtain ⟨cs, hni, hrun⟩ := run_idle_addWord (P := P) (m := m) (reach := reach) (w := w)
    hprev (htr.hpcT r t) hpl hst' (accessibleAt_extW_thr r t.val) htr.noInit (htr.hEx r)
  refine ⟨cs, _, hrun, ⟨?_, ?_, ?_, ?_, ?_, ?_, hni, ?_⟩⟩
  · intro r'; dsimp only; rw [Function.update_of_ne (Ne.symm (thr_ne_cta r r' 0 t.val))]; exact htr.hpcC r'
  · intro r' t'; dsimp only; by_cases h : r' = r ∧ t' = t
    · obtain ⟨rfl, rfl⟩ := h; simp
    · simp only [if_neg h, Nat.add_zero]
      rw [Function.update_of_ne (fun he => by
        obtain ⟨h1, h2⟩ := thr_inj.mp he; exact h ⟨h1, Fin.ext h2⟩)]
      exact htr.hpcT r' t'
  · intro r'; dsimp only; rw [w.read_other _ _ _ _ (entW_ne_extW r' r)]; exact htr.hEn r'
  · intro r'; dsimp only; by_cases h : r' = r
    · subst h; simp [w.read_same]
    · simp only [if_neg h, Nat.add_zero]; rw [w.read_other _ _ _ _ (fun he => h (extW_inj he))]; exact htr.hEx r'
  · intro d e; dsimp only; rw [w.read_other _ _ _ _ (Ne.symm (extW_ne_flag r d e))]; exact htr.hFl d e
  · intro r'; simp only [Machine.trace]
    rw [counterValue_snoc_other (fun b hb => by
          simp only [Occurrence.event?, emitE, Option.bind_some, Event.bump?, Option.some.injEq] at hb
          subst hb; simp [ctaBar]),
        counterValue_snoc_other (fun b hb => by simp [Occurrence.event?] at hb)]
    exact htr.hBar r'
  · exact noArr0_snoc (noArr0_snoc htr.noArr0 (by simp [Occurrence.event?]))
      (by simp [Occurrence.event?, emitE, gridArrive, gridBar])

theorem tr_thrCas {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    {s0 s : Config Nat} {cs0 : Schedule} {pcC : Fin 2 → Nat} {pcT : Fin 2 → Fin 2 → Nat}
    {en ex : Fin 2 → Nat} {fl : Fin 2 → Fin 2 → Nat} {bar : Fin 2 → Nat}
    (r t d e : Fin 2) (v0 v1 : Nat) (sc1 sc2 : Scope) (o1 o2 : MemOrder) {pl : Plan}
    (hprev : Run (d2Launch P m reach w) s0 cs0 s) (htr : Track (d2Launch P m reach w) s pcC pcT en ex fl bar)
    (hpl : plan P m (thr r t.val) = some pl)
    (hst : pl.steps[pcT r t]? = some ⟨idleSeg (thr r t.val),
      emitE (thr r t.val) (.wait (.word (flag d e)) .eq v0 (.atomic sc1 o1)),
      [emitE (thr r t.val) (.bump ⟨.word (flag d e), .set, v1, .atomic sc2 o2⟩)]⟩)
    (hfl : fl d e = v0) :
    ∃ cs u, Run (d2Launch P m reach w) s0 cs u ∧
      Track (d2Launch P m reach w) u pcC (fun r' t' => pcT r' t' + if r' = r ∧ t' = t then 1 else 0)
        en ex (fun d' e' => if d' = d ∧ e' = e then v1 else fl d' e') bar := by
  obtain ⟨cs, hni, hrun⟩ := run_idle_cas (P := P) (m := m) (reach := reach) (w := w)
    hprev (htr.hpcT r t) hpl hst htr.noInit (hfl ▸ htr.hFl d e)
  refine ⟨cs, _, hrun, ⟨?_, ?_, ?_, ?_, ?_, ?_, hni, ?_⟩⟩
  · intro r'; dsimp only; rw [Function.update_of_ne (Ne.symm (thr_ne_cta r r' 0 t.val))]; exact htr.hpcC r'
  · intro r' t'; dsimp only; by_cases h : r' = r ∧ t' = t
    · obtain ⟨rfl, rfl⟩ := h; simp
    · simp only [if_neg h, Nat.add_zero]
      rw [Function.update_of_ne (fun he => by
        obtain ⟨h1, h2⟩ := thr_inj.mp he; exact h ⟨h1, Fin.ext h2⟩)]
      exact htr.hpcT r' t'
  · intro r'; dsimp only; rw [w.read_other _ _ _ _ (entW_ne_flag r' d e)]; exact htr.hEn r'
  · intro r'; dsimp only; rw [w.read_other _ _ _ _ (extW_ne_flag r' d e)]; exact htr.hEx r'
  · intro d' e'; dsimp only; by_cases h : d' = d ∧ e' = e
    · obtain ⟨rfl, rfl⟩ := h; simp [w.read_same]
    · simp only [if_neg h]; rw [w.read_other _ _ _ _ (fun he => h (flag_inj he))]; exact htr.hFl d' e'
  · intro r'; simp only [Machine.trace]
    rw [counterValue_snoc_cas, counterValue_snoc_other (fun b hb => by simp [Occurrence.event?] at hb)]
    exact htr.hBar r'
  · exact noArr0_append2 (noArr0_snoc htr.noArr0 (by simp [Occurrence.event?]))
      (by simp [Occurrence.event?, emitE]) (by simp [Occurrence.event?, emitE, gridArrive, gridBar])

theorem tr_thrPub {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    {s0 s : Config Nat} {cs0 : Schedule} {pcC : Fin 2 → Nat} {pcT : Fin 2 → Fin 2 → Nat}
    {en ex : Fin 2 → Nat} {fl : Fin 2 → Fin 2 → Nat} {bar : Fin 2 → Nat}
    (r t : Fin 2) {pl : Plan}
    (hprev : Run (d2Launch P m reach w) s0 cs0 s) (htr : Track (d2Launch P m reach w) s pcC pcT en ex fl bar)
    (hpl : plan P m (thr r t.val) = some pl)
    (hst : pl.steps[pcT r t]? = some ⟨idleSeg (thr r t.val), pubE_thr r t, [pubS_thr r t]⟩)
    (hfl : fl t r = 0) :
    ∃ cs u, Run (d2Launch P m reach w) s0 cs u ∧
      Track (d2Launch P m reach w) u pcC (fun r' t' => pcT r' t' + if r' = r ∧ t' = t then 1 else 0)
        en ex (fun d' e' => if d' = t ∧ e' = r then 1 else fl d' e') bar :=
  tr_thrCas r t t r 0 1 .sys .sys .relaxed .release hprev htr hpl hst hfl

theorem tr_thrCon {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    {s0 s : Config Nat} {cs0 : Schedule} {pcC : Fin 2 → Nat} {pcT : Fin 2 → Fin 2 → Nat}
    {en ex : Fin 2 → Nat} {fl : Fin 2 → Fin 2 → Nat} {bar : Fin 2 → Nat}
    (r t : Fin 2) {pl : Plan}
    (hprev : Run (d2Launch P m reach w) s0 cs0 s) (htr : Track (d2Launch P m reach w) s pcC pcT en ex fl bar)
    (hpl : plan P m (thr r t.val) = some pl)
    (hst : pl.steps[pcT r t]? = some ⟨idleSeg (thr r t.val), conE_thr r t, [conS_thr r t]⟩)
    (hfl : fl r t = 1) :
    ∃ cs u, Run (d2Launch P m reach w) s0 cs u ∧
      Track (d2Launch P m reach w) u pcC (fun r' t' => pcT r' t' + if r' = r ∧ t' = t then 1 else 0)
        en ex (fun d' e' => if d' = r ∧ e' = t then 0 else fl d' e') bar :=
  tr_thrCas r t r t 1 0 .sys .sys .acquire .relaxed hprev htr hpl hst hfl

theorem tr_thrBarBump {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    {s0 s : Config Nat} {cs0 : Schedule} {pcC : Fin 2 → Nat} {pcT : Fin 2 → Fin 2 → Nat}
    {en ex : Fin 2 → Nat} {fl : Fin 2 → Fin 2 → Nat} {bar : Fin 2 → Nat}
    (r t : Fin 2) {pl : Plan}
    (hprev : Run (d2Launch P m reach w) s0 cs0 s) (htr : Track (d2Launch P m reach w) s pcC pcT en ex fl bar)
    (hpl : plan P m (thr r t.val) = some pl)
    (hst : pl.steps[pcT r t]? = some (ev (thr r t.val) (ctaBarBump r t.val).event)) :
    ∃ cs u, Run (d2Launch P m reach w) s0 cs u ∧
      Track (d2Launch P m reach w) u pcC (fun r' t' => pcT r' t' + if r' = r ∧ t' = t then 1 else 0)
        en ex fl (fun r' => bar r' + if r' = r then 1 else 0) := by
  obtain ⟨cs, hni, hrun⟩ := run_idle_barBump (P := P) (m := m) (reach := reach) (w := w)
    hprev (htr.hpcT r t) hpl hst htr.noInit
  refine ⟨cs, _, hrun, ⟨?_, ?_, htr.hEn, htr.hEx, htr.hFl, ?_, hni, ?_⟩⟩
  · intro r'; dsimp only; rw [Function.update_of_ne (Ne.symm (thr_ne_cta r r' 0 t.val))]; exact htr.hpcC r'
  · intro r' t'; dsimp only; by_cases h : r' = r ∧ t' = t
    · obtain ⟨rfl, rfl⟩ := h; simp
    · simp only [if_neg h, Nat.add_zero]
      rw [Function.update_of_ne (fun he => by
        obtain ⟨h1, h2⟩ := thr_inj.mp he; exact h ⟨h1, Fin.ext h2⟩)]
      exact htr.hpcT r' t'
  · intro r'; simp only [Machine.trace, ctaBarBump]
    by_cases h : r' = r
    · subst h
      rw [counterValue_snoc_add, counterValue_snoc_other (fun b hb => by simp [Occurrence.event?] at hb)]
      simpa using htr.hBar r'
    · simp only [if_neg h, Nat.add_zero]
      rw [counterValue_snoc_other (fun b hb => by
            simp only [Occurrence.event?, emitE, Option.bind_some, Event.bump?, Option.some.injEq] at hb
            subst hb; intro heq; simp only [ctaBar, Counter.phase.injEq, Cta.mk.injEq] at heq
            exact h (Fin.ext heq.1.1.symm)),
          counterValue_snoc_other (fun b hb => by simp [Occurrence.event?] at hb)]
      exact htr.hBar r'
  · exact noArr0_snoc (noArr0_snoc htr.noArr0 (by simp [Occurrence.event?]))
      (by simp [Occurrence.event?, ctaBarBump, emitE, gridArrive])

theorem tr_thrBarWait {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    {s0 s : Config Nat} {cs0 : Schedule} {pcC : Fin 2 → Nat} {pcT : Fin 2 → Fin 2 → Nat}
    {en ex : Fin 2 → Nat} {fl : Fin 2 → Fin 2 → Nat} {bar : Fin 2 → Nat}
    (r t : Fin 2) (rnd : Nat) {pl : Plan}
    (hprev : Run (d2Launch P m reach w) s0 cs0 s) (htr : Track (d2Launch P m reach w) s pcC pcT en ex fl bar)
    (hpl : plan P m (thr r t.val) = some pl)
    (hst : pl.steps[pcT r t]? = some (ev (thr r t.val) (ctaBarWait 2 r t.val rnd).event))
    (hge : rnd * 2 ≤ bar r) :
    ∃ cs u, Run (d2Launch P m reach w) s0 cs u ∧
      Track (d2Launch P m reach w) u pcC (fun r' t' => pcT r' t' + if r' = r ∧ t' = t then 1 else 0)
        en ex fl bar := by
  obtain ⟨cs, hni, hrun⟩ := run_idle_barWait (T := 2) (P := P) (m := m) (reach := reach) (w := w)
    hprev (htr.hpcT r t) hpl hst htr.noInit (by rw [htr.hBar r]; exact hge)
  refine ⟨cs, _, hrun, ⟨?_, ?_, htr.hEn, htr.hEx, htr.hFl, ?_, hni, ?_⟩⟩
  · intro r'; dsimp only; rw [Function.update_of_ne (Ne.symm (thr_ne_cta r r' 0 t.val))]; exact htr.hpcC r'
  · intro r' t'; dsimp only; by_cases h : r' = r ∧ t' = t
    · obtain ⟨rfl, rfl⟩ := h; simp
    · simp only [if_neg h, Nat.add_zero]
      rw [Function.update_of_ne (fun he => by
        obtain ⟨h1, h2⟩ := thr_inj.mp he; exact h ⟨h1, Fin.ext h2⟩)]
      exact htr.hpcT r' t'
  · intro r'; simp only [Machine.trace]
    rw [counterValue_snoc_other (fun b hb => by simp [Occurrence.event?, ctaBarWait, emitE, Event.bump?] at hb),
        counterValue_snoc_other (fun b hb => by simp [Occurrence.event?] at hb)]
    exact htr.hBar r'
  · exact noArr0_snoc (noArr0_snoc htr.noArr0 (by simp [Occurrence.event?]))
      (by simp [Occurrence.event?, ctaBarWait, emitE])

theorem tr_thrExchExit {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    {s0 s : Config Nat} {cs0 : Schedule} {pcC : Fin 2 → Nat} {pcT : Fin 2 → Fin 2 → Nat}
    {en ex : Fin 2 → Nat} {fl : Fin 2 → Fin 2 → Nat} {bar : Fin 2 → Nat}
    (r t : Fin 2) {pl : Plan}
    (hprev : Run (d2Launch P m reach w) s0 cs0 s) (htr : Track (d2Launch P m reach w) s pcC pcT en ex fl bar)
    (hpl : plan P m (thr r t.val) = some pl)
    (hst : pl.steps[pcT r t]? = some ⟨exchThreadSeg 2 P r t.val, emitE (thr r t.val) (threadExit perCta (cta0Cta r)), []⟩) :
    ∃ cs u, Run (d2Launch P m reach w) s0 cs u ∧
      Track (d2Launch P m reach w) u pcC (fun r' t' => pcT r' t' + if r' = r ∧ t' = t then 1 else 0)
        en (fun r' => ex r' + if r' = r then 1 else 0) fl bar := by
  obtain ⟨cs, mem', hni, hmem', hrun⟩ := run_exch_exit (T := 2) (P := P) (m := m) (reach := reach) (w := w)
    hprev (htr.hpcT r t) hpl hst htr.noInit (htr.hEx r)
  refine ⟨cs, _, hrun, ⟨?_, ?_, ?_, ?_, ?_, ?_, hni, ?_⟩⟩
  · intro r'; dsimp only; rw [Function.update_of_ne (Ne.symm (thr_ne_cta r r' 0 t.val))]; exact htr.hpcC r'
  · intro r' t'; dsimp only; by_cases h : r' = r ∧ t' = t
    · obtain ⟨rfl, rfl⟩ := h; simp
    · simp only [if_neg h, Nat.add_zero]
      rw [Function.update_of_ne (fun he => by
        obtain ⟨h1, h2⟩ := thr_inj.mp he; exact h ⟨h1, Fin.ext h2⟩)]
      exact htr.hpcT r' t'
  · intro r'; dsimp only
    rw [hmem' _ (by simp [entW, perCta]) (by simp [entW, perCta]), w.read_other _ _ _ _ (entW_ne_extW r' r)]
    exact htr.hEn r'
  · intro r'; dsimp only
    rw [hmem' _ (by simp [extW, perCta]) (by simp [extW, perCta])]
    by_cases h : r' = r
    · subst h; simp [w.read_same]
    · simp only [if_neg h, Nat.add_zero]; rw [w.read_other _ _ _ _ (fun he => h (extW_inj he))]; exact htr.hEx r'
  · intro d e; dsimp only
    rw [hmem' _ (by simp [flag]) (by simp [flag]), w.read_other _ _ _ _ (Ne.symm (extW_ne_flag r d e))]
    exact htr.hFl d e
  · intro r'; simp only [Machine.trace]
    rw [counterValue_snoc_other (fun b hb => by
          simp only [Occurrence.event?, emitE, Option.bind_some, Event.bump?, threadExit, Option.some.injEq] at hb
          subst hb; simp [ctaBar]),
        counterValue_snoc_other (fun b hb => by simp [Occurrence.event?] at hb)]
    exact htr.hBar r'
  · exact noArr0_snoc (noArr0_snoc htr.noArr0 (by simp [Occurrence.event?]))
      (by simp [Occurrence.event?, emitE, threadExit, gridArrive, gridBar])

theorem tr_cta0_scan_arrive {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    {s0 s : Config Nat} {cs0 : Schedule} {pcC : Fin 2 → Nat} {pcT : Fin 2 → Fin 2 → Nat}
    {en ex : Fin 2 → Nat} {fl : Fin 2 → Fin 2 → Nat} {bar : Fin 2 → Nat}
    (hprev : Run (d2Launch P m reach w) s0 cs0 s) (htr : Track (d2Launch P m reach w) s pcC pcT en ex fl bar)
    (hst : (ctaSteps P m 0 0)[pcC 0]? = some ⟨scanSeg P 0, emitE (cta 0 0) (.bump (gridArrive 0)), []⟩) :
    ∃ cs u j, Run (d2Launch P m reach w) s0 cs u ∧
      NoInit u.history ∧ j < u.history.length ∧ FirstArrival u.history 0 j ∧
      (∀ r : Fin 2, r ≠ 0 → u.pc (cta r 0) = some (.ready (pcC r))) ∧
      (∀ r t : Fin 2, u.pc (thr r t.val) = some (.ready (pcT r t))) ∧
      (∀ r : Fin 2, (u.mem.cell (entW r)).readAs .nat = some (en r)) := by
  obtain ⟨cs, u, j, hrun, hni, hj, hfa, hpc, hmem⟩ :=
    run_cta0_scan_arrive (P := P) (m := m) (reach := reach) (w := w)
      hprev (htr.hpcC 0) hst htr.noInit htr.noArr0
  exact ⟨cs, u, j, hrun, hni, hj, hfa,
    fun r hr => by rw [hpc _ (fun he => hr (cta0_eq.mp he))]; exact htr.hpcC r,
    fun r t => by rw [hpc _ (thr_ne_cta r 0 0 t.val)]; exact htr.hpcT r t,
    fun r => by rw [hmem _ (by simp [entW, perCta])]; exact htr.hEn r⟩

/-- Common Region-1 execution for any `T = 2` component whose `cta0` starts with
`[ctaEntry, ctaExit 1 2]` and whose threads `thr r t` (`t < 2`) start with `threadK11 2 r t 1 1`. -/
theorem run_common_region1 {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    {s0 : Config Nat}
    (htr : Track (d2Launch P m reach w) s0 (fun _ => 0) (fun _ _ => 0) (fun _ => 0) (fun _ => 0) (fun _ _ => 0) (fun _ => 0))
    (hc0 : ∀ r : Fin 2, (ctaSteps P m r 0)[0]? = some (ev (cta r 0) (ctaEntry perCta (cta0Cta r))))
    (hc1 : ∀ r : Fin 2, (ctaSteps P m r 0)[1]? = some (ev (cta r 0) (ctaExit perCta (cta0Cta r) 1 2)))
    (hplT : ∀ r t : Fin 2, ∃ pl, plan P m (thr r t.val) = some pl ∧
      (∀ k < 6, pl.steps[k]? = (threadK11 2 r t.val 1 1)[k]?)) :
    ∃ cs s1, Run (d2Launch P m reach w) s0 cs s1 ∧
      Track (d2Launch P m reach w) s1 (fun _ => 2) (fun _ _ => 6) (fun _ => 1) (fun _ => 2) (fun _ _ => 0) (fun _ => 2) := by
  obtain ⟨pl00, hpl00, hs00⟩ := hplT 0 0
  obtain ⟨pl01, hpl01, hs01⟩ := hplT 0 1
  obtain ⟨pl10, hpl10, hs10⟩ := hplT 1 0
  obtain ⟨pl11, hpl11, hs11⟩ := hplT 1 1
  -- CTA 0 & CTA 1 open Region 1
  obtain ⟨_, _, r, tr⟩ := tr_ctaEntry 0 (.nil s0) htr (hc0 0)
  obtain ⟨_, _, r, tr⟩ := tr_ctaEntry 1 r tr (hc0 1)
  -- All 4 threads enter Region 1 and publish their K11 #1 flag
  obtain ⟨_, _, r, tr⟩ := tr_thrEntry 0 0 1 r tr hpl00 (by simpa [threadK11] using hs00 0 (by decide)) (by decide)
  obtain ⟨_, _, r, tr⟩ := tr_thrPub 0 0 r tr hpl00 (by simpa [threadK11] using hs00 1 (by decide)) rfl
  obtain ⟨_, _, r, tr⟩ := tr_thrEntry 0 1 1 r tr hpl01 (by simpa [threadK11] using hs01 0 (by decide)) (by decide)
  obtain ⟨_, _, r, tr⟩ := tr_thrPub 0 1 r tr hpl01 (by simpa [threadK11] using hs01 1 (by decide)) rfl
  obtain ⟨_, _, r, tr⟩ := tr_thrEntry 1 0 1 r tr hpl10 (by simpa [threadK11] using hs10 0 (by decide)) (by decide)
  obtain ⟨_, _, r, tr⟩ := tr_thrPub 1 0 r tr hpl10 (by simpa [threadK11] using hs10 1 (by decide)) rfl
  obtain ⟨_, _, r, tr⟩ := tr_thrEntry 1 1 1 r tr hpl11 (by simpa [threadK11] using hs11 0 (by decide)) (by decide)
  obtain ⟨_, _, r, tr⟩ := tr_thrPub 1 1 r tr hpl11 (by simpa [threadK11] using hs11 1 (by decide)) rfl
  -- All 4 threads consume their K11 #1 flag and bump `ctaBar`
  obtain ⟨_, _, r, tr⟩ := tr_thrCon 0 0 r tr hpl00 (by simpa [threadK11] using hs00 2 (by decide)) rfl
  obtain ⟨_, _, r, tr⟩ := tr_thrBarBump 0 0 r tr hpl00 (by simpa [threadK11, ctaBarBump, emitE] using hs00 3 (by decide))
  obtain ⟨_, _, r, tr⟩ := tr_thrCon 0 1 r tr hpl01 (by simpa [threadK11] using hs01 2 (by decide)) rfl
  obtain ⟨_, _, r, tr⟩ := tr_thrBarBump 0 1 r tr hpl01 (by simpa [threadK11, ctaBarBump, emitE] using hs01 3 (by decide))
  obtain ⟨_, _, r, tr⟩ := tr_thrCon 1 0 r tr hpl10 (by simpa [threadK11] using hs10 2 (by decide)) rfl
  obtain ⟨_, _, r, tr⟩ := tr_thrBarBump 1 0 r tr hpl10 (by simpa [threadK11, ctaBarBump, emitE] using hs10 3 (by decide))
  obtain ⟨_, _, r, tr⟩ := tr_thrCon 1 1 r tr hpl11 (by simpa [threadK11] using hs11 2 (by decide)) rfl
  obtain ⟨_, _, r, tr⟩ := tr_thrBarBump 1 1 r tr hpl11 (by simpa [threadK11, ctaBarBump, emitE] using hs11 3 (by decide))
  -- All 4 threads wait on `ctaBar ≥ 2` and fire `threadExit`
  obtain ⟨_, _, r, tr⟩ := tr_thrBarWait 0 0 1 r tr hpl00 (by simpa [threadK11, ctaBarWait, emitE] using hs00 4 (by decide)) (by decide)
  obtain ⟨_, _, r, tr⟩ := tr_thrExit 0 0 r tr hpl00 (by simpa [threadK11] using hs00 5 (by decide))
  obtain ⟨_, _, r, tr⟩ := tr_thrBarWait 0 1 1 r tr hpl01 (by simpa [threadK11, ctaBarWait, emitE] using hs01 4 (by decide)) (by decide)
  obtain ⟨_, _, r, tr⟩ := tr_thrExit 0 1 r tr hpl01 (by simpa [threadK11] using hs01 5 (by decide))
  obtain ⟨_, _, r, tr⟩ := tr_thrBarWait 1 0 1 r tr hpl10 (by simpa [threadK11, ctaBarWait, emitE] using hs10 4 (by decide)) (by decide)
  obtain ⟨_, _, r, tr⟩ := tr_thrExit 1 0 r tr hpl10 (by simpa [threadK11] using hs10 5 (by decide))
  obtain ⟨_, _, r, tr⟩ := tr_thrBarWait 1 1 1 r tr hpl11 (by simpa [threadK11, ctaBarWait, emitE] using hs11 4 (by decide)) (by decide)
  obtain ⟨_, _, r, tr⟩ := tr_thrExit 1 1 r tr hpl11 (by simpa [threadK11] using hs11 5 (by decide))
  -- CTA 0 & CTA 1 close Region 1 via `ctaExit 1 2`
  obtain ⟨_, _, r, tr⟩ := tr_ctaExit 0 1 r tr (hc1 0) (by decide)
  obtain ⟨_, _, r, tr⟩ := tr_ctaExit 1 1 r tr (hc1 1) (by decide)
  exact ⟨_, _, r, track_cast tr
    (by intro r'; fin_cases r' <;> rfl) (by intro r' t'; fin_cases r' <;> fin_cases t' <;> rfl)
    (by intro r'; fin_cases r' <;> rfl) (by intro r'; fin_cases r' <;> rfl)
    (by intro d e; fin_cases d <;> fin_cases e <;> rfl) (by intro r'; fin_cases r' <;> rfl)⟩

/-! ### Negative Control 1: removing CTA 0's round-2 `ctaExit` wait breaks `Meta.Behaves` -/

/-- `rank_in_row = true`, 1 expert per rank (`nsplits = 2`): on rank 1 with `T = 2`,
thread `t = 1` handles `idx = 1` and writes `outSplitsCell 0 1` in `.global 0`. -/
def P_rir : Params := ⟨1, Bool.true, fun _ _ => 1, fun _ _ => 0⟩

theorem p_rir_thr11_writes_global0 :
    outSplitsCell 0 1 ∈ exWThread 2 P_rir 1 1 :=
  ⟨1, by decide, by decide, .inl (by decide)⟩

/-- Mutated CTA 0 schedule: round-2 `ctaExit perCta (cta0Cta r) 2 T` is dropped. -/
def perThreadCta0NoExitJoin (T : Nat) (r : Fin 2) : List Step :=
  [ ev (cta r 0) (ctaEntry perCta (cta0Cta r)),
    ev (cta r 0) (ctaExit perCta (cta0Cta r) 1 T),
    ev (cta r 0) (ctaEntry perCta (cta0Cta r)),
    ev (cta r 0) (ctaEntry perCta (cta0Cta r)),
    ev (cta r 0) (ctaExit perCta (cta0Cta r) 3 T) ]

/-- Mutated per-thread component without CTA 0's post-Exchange `ctaExit` join. -/
noncomputable def perThreadCompNoExitJoin (T : Nat) (_hT : 2 ≤ T) (P : Params) : Meta where
  cta0 := perThreadCta0NoExitJoin T
  cta0Last := scanSeg P
  lanes a := match thrOf T a with
    | some (r, t) => some (threadPlan T P r t.val)
    | none => none
  roster c := if c = ctaBar 0 then some (ctaRoster T 0)
    else if c = ctaBar 1 then some (ctaRoster T 1) else none

/-- **Must-fail negative control 1:** dropping CTA 0's post-Exchange `ctaExit` wait breaks
`Meta.Behaves`. On `P_rir` at `T = 2`, rank 1's CTA 0 opens Region 3 without waiting for
`thr 1 1` to finish Region 2; `thr 1 0` publishes `flag 0 1 := 1`, letting rank 0 finish
Region 3, scan, and fire `FirstArrival` at index `j`, after which lagging `thr 1 1` runs
`exchThreadSeg` writing `outSplitsCell 0 1` (`.global 0`) at index `i > j`. -/
theorem noExitJoin_not_behaves (reach : ShmemReach) (w : CellWrites) :
    ¬ (perThreadCompNoExitJoin 2 (le_refl 2) P_rir).Behaves P_rir reach w := by
  intro hbeh
  let m := perThreadCompNoExitJoin 2 (le_refl 2) P_rir
  obtain ⟨init, hpre⟩ := FixedPartWitness.d2Pre_sat P_rir (DistState.single default)
  have hplT : ∀ r t : Fin 2, plan P_rir m (thr r t.val) = some (threadPlan 2 P_rir r t.val) := by
    intro r t; rw [plan_lane (ctaOf_thr r t.val)]; simp [m, perThreadCompNoExitJoin, thrOf_thr r t.isLt]
  have tr0 := track_init (P := P_rir) (m := m) (reach := reach) (w := w) hpre
    (fun r t => by rw [hplT r t]; simp)
  -- Phase 1: Region 1 completes on both ranks
  obtain ⟨_, _, r, tr⟩ := run_common_region1 tr0
    (fun r => by simp [ctaSteps, pre, m, perThreadCompNoExitJoin, perThreadCta0NoExitJoin])
    (fun r => by simp [ctaSteps, pre, m, perThreadCompNoExitJoin, perThreadCta0NoExitJoin])
    (fun r t => ⟨threadPlan 2 P_rir r t.val, hplT r t, fun k hk => by
      interval_cases k <;> simp [threadPlan, threadSteps, threadK11, threadExch, t.isLt]⟩)
  -- Phase 2: Rank 1 CTA 0 opens Region 2 AND IMMEDIATELY Region 3 (missing `ctaExit 2 2`!)
  obtain ⟨_, _, r, tr⟩ := tr_ctaEntry 1 r tr (by simp [ctaSteps, pre, m, perThreadCompNoExitJoin, perThreadCta0NoExitJoin])
  obtain ⟨_, _, r, tr⟩ := tr_ctaEntry 1 r tr (by simp [ctaSteps, pre, m, perThreadCompNoExitJoin, perThreadCta0NoExitJoin])
  -- Phase 3: `thr 1 0` races ahead through Region 2 and publishes `flag 0 1 := 1` in Region 3!
  obtain ⟨_, _, r, tr⟩ := tr_thrEntry 1 0 2 r tr (hplT 1 0) (by simp [threadPlan, threadSteps, threadK11, threadExch]) (by decide)
  obtain ⟨_, _, r, tr⟩ := tr_thrExchExit 1 0 r tr (hplT 1 0) (by simp [threadPlan, threadSteps, threadK11, threadExch])
  obtain ⟨_, _, r, tr⟩ := tr_thrEntry 1 0 3 r tr (hplT 1 0) (by simp [threadPlan, threadSteps, threadK11, threadExch]) (by decide)
  obtain ⟨_, _, r, tr⟩ := tr_thrPub 1 0 r tr (hplT 1 0) (by simp [threadPlan, threadSteps, threadK11, threadExch]) rfl
  -- Phase 4: Rank 0 completes Regions 2 & 3, `ctaExit 3 2`, `scanSeg`, and `gridArrive 0`!
  obtain ⟨_, _, r, tr⟩ := tr_ctaEntry 0 r tr (by simp [ctaSteps, pre, m, perThreadCompNoExitJoin, perThreadCta0NoExitJoin])
  obtain ⟨_, _, r, tr⟩ := tr_ctaEntry 0 r tr (by simp [ctaSteps, pre, m, perThreadCompNoExitJoin, perThreadCta0NoExitJoin])
  obtain ⟨_, _, r, tr⟩ := tr_thrEntry 0 0 2 r tr (hplT 0 0) (by simp [threadPlan, threadSteps, threadK11, threadExch]) (by decide)
  obtain ⟨_, _, r, tr⟩ := tr_thrExchExit 0 0 r tr (hplT 0 0) (by simp [threadPlan, threadSteps, threadK11, threadExch])
  obtain ⟨_, _, r, tr⟩ := tr_thrEntry 0 0 3 r tr (hplT 0 0) (by simp [threadPlan, threadSteps, threadK11, threadExch]) (by decide)
  obtain ⟨_, _, r, tr⟩ := tr_thrPub 0 0 r tr (hplT 0 0) (by simp [threadPlan, threadSteps, threadK11, threadExch]) rfl
  obtain ⟨_, _, r, tr⟩ := tr_thrCon 0 0 r tr (hplT 0 0) (by simp [threadPlan, threadSteps, threadK11, threadExch]) rfl
  obtain ⟨_, _, r, tr⟩ := tr_thrBarBump 0 0 r tr (hplT 0 0) (by simp [threadPlan, threadSteps, threadK11, threadExch, ctaBarBump, emitE])
  obtain ⟨_, _, r, tr⟩ := tr_thrEntry 0 1 2 r tr (hplT 0 1) (by simp [threadPlan, threadSteps, threadK11, threadExch]) (by decide)
  obtain ⟨_, _, r, tr⟩ := tr_thrExchExit 0 1 r tr (hplT 0 1) (by simp [threadPlan, threadSteps, threadK11, threadExch])
  obtain ⟨_, _, r, tr⟩ := tr_thrEntry 0 1 3 r tr (hplT 0 1) (by simp [threadPlan, threadSteps, threadK11, threadExch]) (by decide)
  obtain ⟨_, _, r, tr⟩ := tr_thrPub 0 1 r tr (hplT 0 1) (by simp [threadPlan, threadSteps, threadK11, threadExch]) rfl
  obtain ⟨_, _, r, tr⟩ := tr_thrCon 0 1 r tr (hplT 0 1) (by simp [threadPlan, threadSteps, threadK11, threadExch]) rfl
  obtain ⟨_, _, r, tr⟩ := tr_thrBarBump 0 1 r tr (hplT 0 1) (by simp [threadPlan, threadSteps, threadK11, threadExch, ctaBarBump, emitE])
  obtain ⟨_, _, r, tr⟩ := tr_thrBarWait 0 0 2 r tr (hplT 0 0) (by simp [threadPlan, threadSteps, threadK11, threadExch, ctaBarWait, emitE]) (by decide)
  obtain ⟨_, _, r, tr⟩ := tr_thrExit 0 0 r tr (hplT 0 0) (by simp [threadPlan, threadSteps, threadK11, threadExch])
  obtain ⟨_, _, r, tr⟩ := tr_thrBarWait 0 1 2 r tr (hplT 0 1) (by simp [threadPlan, threadSteps, threadK11, threadExch, ctaBarWait, emitE]) (by decide)
  obtain ⟨_, _, r, tr⟩ := tr_thrExit 0 1 r tr (hplT 0 1) (by simp [threadPlan, threadSteps, threadK11, threadExch])
  obtain ⟨_, _, r, tr⟩ := tr_ctaExit 0 3 r tr (by simp [ctaSteps, pre, m, perThreadCompNoExitJoin, perThreadCta0NoExitJoin]) (by decide)
  obtain ⟨_, uArr, j, r_arr, ni_arr, hj_lt, hfa_arr, _, hpcT_arr, hEn_arr⟩ :=
    tr_cta0_scan_arrive r tr (by simp [ctaSteps, pre, mainSteps, first, m, perThreadCompNoExitJoin, perThreadCta0NoExitJoin])
  -- Phase 5: Lagging `thr 1 1` (still at `pc = 6`!) enters Region 2 and runs `exchThreadSeg`!
  obtain ⟨_, ni_11_6, r_11_6⟩ := run_idle_waitWord (P := P_rir) (m := m) (reach := reach) (w := w)
    (n := 2) (mo := .atomic .gpu .acquire)
    r_arr (hpcT_arr 1 1) (hplT 1 1) (by simp [threadPlan, threadSteps, threadK11, threadExch, threadEntry, entW])
    (accessibleAt_entW_thr 1 1) ni_arr (hEn_arr 1) (by decide)
  obtain ⟨_, mem_fin, runFull⟩ := run_exchSeg_only (T := 2) (P := P_rir) (m := m) (reach := reach) (w := w)
    (k := 7) (st := ⟨exchThreadSeg 2 P_rir 1 1, emitE (thr 1 1) (threadExit perCta (cta0Cta 1)), []⟩)
    r_11_6 (by simp) (hplT 1 1)
    (by simp [threadPlan, threadSteps, threadK11, threadExch]) rfl ni_11_6
  let hFin : History := ((uArr.history ++ [Occurrence.segment (thr 1 1) ∅ ∅]) ++
    [Occurrence.issued (thr 1 1) (emitE (thr 1 1) (threadEntry perCta (cta0Cta 1) 2))]) ++
    [Occurrence.segment (thr 1 1) (exSrc P_rir 1 '' exWThread 2 P_rir 1 1) (exWThread 2 P_rir 1 1)]
  let i := ((uArr.history ++ [Occurrence.segment (thr 1 1) ∅ ∅]) ++
    [Occurrence.issued (thr 1 1) (emitE (thr 1 1) (threadEntry perCta (cta0Cta 1) 2))]).length
  have hi_gt : j < i := by simp only [i, List.length_append, List.length_singleton]; omega
  have hfa_fin : FirstArrival hFin 0 j := by
    have hsplit : hFin =
      uArr.history ++ ([Occurrence.segment (thr 1 1) ∅ ∅,
        Occurrence.issued (thr 1 1) (emitE (thr 1 1) (threadEntry perCta (cta0Cta 1) 2)),
        Occurrence.segment (thr 1 1) (exSrc P_rir 1 '' exWThread 2 P_rir 1 1) (exWThread 2 P_rir 1 1)]) := by
      simp [hFin, List.append_assoc]
    rw [hsplit]; exact firstArrival_append hfa_arr hj_lt
  have hi_eq : hFin[i]? =
      some (Occurrence.segment (thr 1 1) (exSrc P_rir 1 '' exWThread 2 P_rir 1 1) (exWThread 2 P_rir 1 1)) := by
    dsimp only [hFin, i]; rw [List.getElem?_append_right (le_refl _)]; simp
  have hhb := hbeh.before init hpre _ _ runFull i _ (outSplitsCell 0 1) .store .plain hi_eq
    ⟨_, hi_eq, .inl (ctaOf_thr 1 1)⟩ p_rir_thr11_writes_global0 0 rfl (.inl rfl) j hfa_fin
  have hlt := hb_lt hhb
  omega

/-! ### Negative Control 2: removing K11 #2's consumption wait breaks `Meta.Behaves` -/

/-- Mutated K11 round without `conE_thr`/`conS_thr` (rank does not wait for remote rank's flag). -/
def threadK11NoWait (T : Nat) (r : Fin 2) (t entRound barRound : Nat) : List Step :=
  [ev (thr r t) (threadEntry perCta (cta0Cta r) entRound)] ++
  (if ht : t < 2 then
    [ ⟨idleSeg (thr r t), pubE_thr r ⟨t, ht⟩, [pubS_thr r ⟨t, ht⟩]⟩ ]
   else []) ++
  [ ev (thr r t) (ctaBarBump r t).event,
    ev (thr r t) (ctaBarWait T r t barRound).event,
    ev (thr r t) (threadExit perCta (cta0Cta r)) ]

noncomputable def threadStepsNoK11Wait (T : Nat) (P : Params) (r : Fin 2) (t : Nat) : List Step :=
  threadK11 T r t 1 1 ++ threadExch T P r t ++ threadK11NoWait T r t 3 2

noncomputable def threadPlanNoK11Wait (T : Nat) (P : Params) (r : Fin 2) (t : Nat) : Plan :=
  ⟨threadStepsNoK11Wait T P r t, idleSeg (thr r t)⟩

/-- Mutated per-thread component without K11 #2's cross-rank consumption wait. -/
noncomputable def perThreadCompNoK11Wait (T : Nat) (_hT : 2 ≤ T) (P : Params) : Meta where
  cta0 := perThreadCta0 T
  cta0Last := scanSeg P
  lanes a := match thrOf T a with
    | some (r, t) => some (threadPlanNoK11Wait T P r t.val)
    | none => none
  roster c := if c = ctaBar 0 then some (ctaRoster T 0)
    else if c = ctaBar 1 then some (ctaRoster T 1) else none

theorem p1_thr10_writes_global0 :
    outSplitsCell 0 1 ∈ exWThread 2 P1 1 0 :=
  ⟨0, by decide, by decide, .inl (by decide)⟩

/-- **Must-fail negative control 2:** dropping K11 #2's consumption wait (`conE_thr`/`conS_thr`)
breaks `Meta.Behaves`. On `Collapsed.P1` at `T = 2`, after Region 1 finishes on both ranks,
rank 0 completes Region 2, Region 3 (skipping wait on `flag 0 1`), `scanSeg`, and fires
`FirstArrival` at index `j`, after which rank 1 enters Region 2 and `thr 1 0` executes
`exchThreadSeg` writing `outSplitsCell 0 1` (`.global 0`) at index `i > j`. -/
theorem noK11Wait_not_behaves (reach : ShmemReach) (w : CellWrites) :
    ¬ (perThreadCompNoK11Wait 2 (le_refl 2) P1).Behaves P1 reach w := by
  intro hbeh
  let m := perThreadCompNoK11Wait 2 (le_refl 2) P1
  obtain ⟨init, hpre⟩ := FixedPartWitness.d2Pre_sat P1 (DistState.single default)
  have hplT : ∀ r t : Fin 2, plan P1 m (thr r t.val) = some (threadPlanNoK11Wait 2 P1 r t.val) := by
    intro r t; rw [plan_lane (ctaOf_thr r t.val)]; simp [m, perThreadCompNoK11Wait, thrOf_thr r t.isLt]
  have tr0 := track_init (P := P1) (m := m) (reach := reach) (w := w) hpre
    (fun r t => by rw [hplT r t]; simp)
  -- Phase 1: Region 1 completes on both ranks
  obtain ⟨_, _, r, tr⟩ := run_common_region1 tr0
    (fun r => by simp [ctaSteps, pre, m, perThreadCompNoK11Wait, perThreadCta0])
    (fun r => by simp [ctaSteps, pre, m, perThreadCompNoK11Wait, perThreadCta0])
    (fun r t => ⟨threadPlanNoK11Wait 2 P1 r t.val, hplT r t, fun k hk => by
      interval_cases k <;> simp [threadPlanNoK11Wait, threadStepsNoK11Wait, threadK11, threadExch, threadK11NoWait, t.isLt]⟩)
  -- Phase 2: Rank 0 completes Region 2 (`ctaEntry 2`, `thr 0 0` & `thr 0 1` exchange + exit, `ctaExit 2 2`)
  obtain ⟨_, _, r, tr⟩ := tr_ctaEntry 0 r tr (by simp [ctaSteps, pre, m, perThreadCompNoK11Wait, perThreadCta0])
  obtain ⟨_, _, r, tr⟩ := tr_thrEntry 0 0 2 r tr (hplT 0 0) (by simp [threadPlanNoK11Wait, threadStepsNoK11Wait, threadK11, threadExch, threadK11NoWait]) (by decide)
  obtain ⟨_, _, r, tr⟩ := tr_thrExchExit 0 0 r tr (hplT 0 0) (by simp [threadPlanNoK11Wait, threadStepsNoK11Wait, threadK11, threadExch, threadK11NoWait])
  obtain ⟨_, _, r, tr⟩ := tr_thrEntry 0 1 2 r tr (hplT 0 1) (by simp [threadPlanNoK11Wait, threadStepsNoK11Wait, threadK11, threadExch, threadK11NoWait]) (by decide)
  obtain ⟨_, _, r, tr⟩ := tr_thrExchExit 0 1 r tr (hplT 0 1) (by simp [threadPlanNoK11Wait, threadStepsNoK11Wait, threadK11, threadExch, threadK11NoWait])
  obtain ⟨_, _, r, tr⟩ := tr_ctaExit 0 2 r tr (by simp [ctaSteps, pre, m, perThreadCompNoK11Wait, perThreadCta0]) (by decide)
  -- Phase 3: Rank 0 completes Region 3 WITHOUT waiting on `flag 0 1`, then `scanSeg` + `gridArrive 0`!
  obtain ⟨_, _, r, tr⟩ := tr_ctaEntry 0 r tr (by simp [ctaSteps, pre, m, perThreadCompNoK11Wait, perThreadCta0])
  obtain ⟨_, _, r, tr⟩ := tr_thrEntry 0 0 3 r tr (hplT 0 0) (by simp [threadPlanNoK11Wait, threadStepsNoK11Wait, threadK11, threadExch, threadK11NoWait]) (by decide)
  obtain ⟨_, _, r, tr⟩ := tr_thrPub 0 0 r tr (hplT 0 0) (by simp [threadPlanNoK11Wait, threadStepsNoK11Wait, threadK11, threadExch, threadK11NoWait]) rfl
  obtain ⟨_, _, r, tr⟩ := tr_thrBarBump 0 0 r tr (hplT 0 0) (by simp [threadPlanNoK11Wait, threadStepsNoK11Wait, threadK11, threadExch, threadK11NoWait, ctaBarBump, emitE])
  obtain ⟨_, _, r, tr⟩ := tr_thrEntry 0 1 3 r tr (hplT 0 1) (by simp [threadPlanNoK11Wait, threadStepsNoK11Wait, threadK11, threadExch, threadK11NoWait]) (by decide)
  obtain ⟨_, _, r, tr⟩ := tr_thrPub 0 1 r tr (hplT 0 1) (by simp [threadPlanNoK11Wait, threadStepsNoK11Wait, threadK11, threadExch, threadK11NoWait]) rfl
  obtain ⟨_, _, r, tr⟩ := tr_thrBarBump 0 1 r tr (hplT 0 1) (by simp [threadPlanNoK11Wait, threadStepsNoK11Wait, threadK11, threadExch, threadK11NoWait, ctaBarBump, emitE])
  obtain ⟨_, _, r, tr⟩ := tr_thrBarWait 0 0 2 r tr (hplT 0 0) (by simp [threadPlanNoK11Wait, threadStepsNoK11Wait, threadK11, threadExch, threadK11NoWait, ctaBarWait, emitE]) (by decide)
  obtain ⟨_, _, r, tr⟩ := tr_thrExit 0 0 r tr (hplT 0 0) (by simp [threadPlanNoK11Wait, threadStepsNoK11Wait, threadK11, threadExch, threadK11NoWait])
  obtain ⟨_, _, r, tr⟩ := tr_thrBarWait 0 1 2 r tr (hplT 0 1) (by simp [threadPlanNoK11Wait, threadStepsNoK11Wait, threadK11, threadExch, threadK11NoWait, ctaBarWait, emitE]) (by decide)
  obtain ⟨_, _, r, tr⟩ := tr_thrExit 0 1 r tr (hplT 0 1) (by simp [threadPlanNoK11Wait, threadStepsNoK11Wait, threadK11, threadExch, threadK11NoWait])
  obtain ⟨_, _, r, tr⟩ := tr_ctaExit 0 3 r tr (by simp [ctaSteps, pre, m, perThreadCompNoK11Wait, perThreadCta0]) (by decide)
  obtain ⟨_, uArr, j, r_arr, ni_arr, hj_lt, hfa_arr, hpcC_arr, hpcT_arr, hEn_arr⟩ :=
    tr_cta0_scan_arrive r tr (by simp [ctaSteps, pre, mainSteps, first, m, perThreadCompNoK11Wait, perThreadCta0])
  -- Phase 4: Now rank 1 enters Region 2 (`cta 1 0` step 2, `thr 1 0` step 6 & `exchThreadSeg` step 7)!
  obtain ⟨_, ni_1e2, r_1e2⟩ := run_idle_addWord (P := P1) (m := m) (reach := reach) (w := w)
    (sc := .gpu) (ord := .release)
    r_arr (hpcC_arr 1 (by decide)) (plan_cta P1 m 1 0)
    (by simp [pre, m, perThreadCompNoK11Wait, perThreadCta0, ctaEntry, entW])
    (accessibleAt_entW_cta 1) ni_arr (hEn_arr 1)
  obtain ⟨_, ni_10_6, r_10_6⟩ := run_idle_waitWord (P := P1) (m := m) (reach := reach) (w := w)
    (a := thr 1 0) (k := 6) (n := 2) (mo := .atomic .gpu .acquire)
    r_1e2 (by dsimp only; rw [Function.update_of_ne (thr_ne_cta 1 1 0 0)]; exact hpcT_arr 1 0) (hplT 1 0)
    (by simp [threadPlanNoK11Wait, threadStepsNoK11Wait, threadK11, threadExch, threadK11NoWait, threadEntry, entW])
    (accessibleAt_entW_thr 1 0) ni_1e2 (by dsimp only; rw [w.read_same]; rfl) (by decide)
  obtain ⟨_, mem_fin, runFull⟩ := run_exchSeg_only (T := 2) (P := P1) (m := m) (reach := reach) (w := w)
    (k := 7) (st := ⟨exchThreadSeg 2 P1 1 0, emitE (thr 1 0) (threadExit perCta (cta0Cta 1)), []⟩)
    r_10_6 (by simp) (hplT 1 0)
    (by simp [threadPlanNoK11Wait, threadStepsNoK11Wait, threadK11, threadExch, threadK11NoWait]) rfl ni_10_6
  let hFin : History := ((((uArr.history ++ [Occurrence.segment (cta 1 0) ∅ ∅]) ++
    [Occurrence.issued (cta 1 0) (emitE (cta 1 0) (ctaEntry perCta (cta0Cta 1)))]) ++
    [Occurrence.segment (thr 1 0) ∅ ∅]) ++
    [Occurrence.issued (thr 1 0) (emitE (thr 1 0) (threadEntry perCta (cta0Cta 1) 2))]) ++
    [Occurrence.segment (thr 1 0) (exSrc P1 1 '' exWThread 2 P1 1 0) (exWThread 2 P1 1 0)]
  let i := ((((uArr.history ++ [Occurrence.segment (cta 1 0) ∅ ∅]) ++
    [Occurrence.issued (cta 1 0) (emitE (cta 1 0) (ctaEntry perCta (cta0Cta 1)))]) ++
    [Occurrence.segment (thr 1 0) ∅ ∅]) ++
    [Occurrence.issued (thr 1 0) (emitE (thr 1 0) (threadEntry perCta (cta0Cta 1) 2))]).length
  have hi_gt : j < i := by simp only [i, List.length_append, List.length_singleton]; omega
  have hfa_fin : FirstArrival hFin 0 j := by
    have hsplit : hFin =
      uArr.history ++ [Occurrence.segment (cta 1 0) ∅ ∅,
        Occurrence.issued (cta 1 0) (emitE (cta 1 0) (ctaEntry perCta (cta0Cta 1))),
        Occurrence.segment (thr 1 0) ∅ ∅,
        Occurrence.issued (thr 1 0) (emitE (thr 1 0) (threadEntry perCta (cta0Cta 1) 2)),
        Occurrence.segment (thr 1 0) (exSrc P1 1 '' exWThread 2 P1 1 0) (exWThread 2 P1 1 0)] := by
      simp [hFin, List.append_assoc]
    rw [hsplit]; exact firstArrival_append hfa_arr hj_lt
  have hi_eq : hFin[i]? =
      some (Occurrence.segment (thr 1 0) (exSrc P1 1 '' exWThread 2 P1 1 0) (exWThread 2 P1 1 0)) := by
    dsimp only [hFin, i]; rw [List.getElem?_append_right (le_refl _)]; simp
  have hhb := hbeh.before init hpre _ _ runFull i _ (outSplitsCell 0 1) .store .plain hi_eq
    ⟨_, hi_eq, .inl (ctaOf_thr 1 0)⟩ p1_thr10_writes_global0 0 rfl (.inl rfl) j hfa_fin
  have hlt := hb_lt hhb
  omega

end neg_controls

#axiomsClean perThread_memInv_run
#axiomsClean perThread_final_post
#axiomsClean perThread_dataContract
#axiomsClean perThread_headline
#axiomsClean perThread_p1_t2_headline
#axiomsClean perThread_p1_t4_headline
#axiomsClean noExitJoin_not_behaves
#axiomsClean noK11Wait_not_behaves
#print_trust_assumptions perThread_headline
#print_trust_assumptions perThread_p1_t2_headline
#print_trust_assumptions perThread_p1_t4_headline
#print_trust_assumptions noExitJoin_not_behaves
#print_trust_assumptions noK11Wait_not_behaves

end VeriTile.Bench.AllToAllVdev2DOffset.PerThreadHeadline

#stmtSurfaceSubset VeriTile.Bench.AllToAllVdev2DOffset.PerThreadHeadline.perThread_headline ⊆
  [VeriTile.Bench.AllToAllVdev2DOffset.LaunchModel.Headline,
   VeriTile.Bench.AllToAllVdev2DOffset.LaunchModel.Params,
   VeriTile.Bench.AllToAllVdev2DOffset.PerThreadModel.perThreadComp, VeriTile.Dist.CellWrites,
   VeriTile.Dist.ShmemReach]
