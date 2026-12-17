import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.Symbolic.PerThreadModel
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.PerThreadBehaves

/-! D2 emission counts and prefixes across all ranks. The rank-independent
count functions and generic protocol facts retain their existing definitions. -/
namespace VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.PerThreadBehaves
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.RegionHandoff
open PlanLaunch OffsetLayout Symbolic.LaunchModel Symbolic.FixedPart Symbolic.Collapsed Symbolic.PerThreadModel
attribute [local instance] Classical.propDecidable
variable {W : Nat}

export VeriTile.Bench.AllToAllVdev2DOffset.PerThreadBehaves
  (ctaEntF thrExitF thrEntReq thrPubF thrConF thrBarF thrExitF_le_entReq thrExitF_le_three
   fireGroup_addWord fireGroup_waitWord sum_finRange_inc sum_finRange_congr eq_of_sum_ge_mul
   bumpWord_fires waitWord_fires_or_blocked entPos barPos exitPos sum_finRange_ge)

/-! ## 1. Emission lists and closed-form counts -/

/-- Emission list of CTA 0's component prefix (length 6). -/
def cta0EmList (T : Nat) (r : Fin W) : List Emission :=
  [emitE (cta r 0) (ctaEntry perCta (cta0Cta r)),
   emitE (cta r 0) (ctaExit perCta (cta0Cta r) 1 T),
   emitE (cta r 0) (ctaEntry perCta (cta0Cta r)),
   emitE (cta r 0) (ctaExit perCta (cta0Cta r) 2 T),
   emitE (cta r 0) (ctaEntry perCta (cta0Cta r)),
   emitE (cta r 0) (ctaExit perCta (cta0Cta r) 3 T)]

/-- Emission list of one K11 SIMT region of thread `t` on rank `r`. -/
def thrK11Em (T : Nat) (r : Fin W) (t entRound barRound : Nat) : List Emission :=
  [emitE (thr r t) (threadEntry perCta (cta0Cta r) entRound)] ++
  (if ht : t < W then [pubE_thr r ⟨t, ht⟩, pubS_thr r ⟨t, ht⟩, conE_thr r ⟨t, ht⟩, conS_thr r ⟨t, ht⟩]
   else []) ++
  [ctaBarBump r t, ctaBarWait T r t barRound, emitE (thr r t) (threadExit perCta (cta0Cta r))]

/-- Full emission list of thread `t` on rank `r` (independent of `P`). -/
def thrEmList (T : Nat) (r : Fin W) (t : Nat) : List Emission :=
  thrK11Em T r t 1 1 ++
  [emitE (thr r t) (threadEntry perCta (cta0Cta r) 2),
   emitE (thr r t) (threadExit perCta (cta0Cta r))] ++
  thrK11Em T r t 3 2

theorem flat_cta0_eq (T : Nat) (r : Fin W) : flat (perThreadCta0 T r) = cta0EmList T r := rfl

theorem flat_threadSteps_eq (T : Nat) (P : Params W) (r : Fin W) (t : Nat) :
    flat (threadSteps T P r t) = thrEmList T r t := by
  by_cases ht : t < W <;>
    simp [flat, threadSteps, threadK11, threadExch, thrEmList, thrK11Em, ht,
      ev, emitE, Step.emits, ctaBarBump, ctaBarWait]

theorem len_cta0EmList (T : Nat) (r : Fin W) : (cta0EmList T r).length = 6 := rfl

theorem len_thrEmList (T : Nat) (r : Fin W) (t : Nat) :
    (thrEmList T r t).length = if t < W then 18 else 10 := by
  by_cases ht : t < W <;> simp [thrEmList, thrK11Em, ht]

theorem len_threadSteps (T : Nat) (P : Params W) (r : Fin W) (t : Nat) :
    (threadSteps T P r t).length = if t < W then 14 else 10 := by
  by_cases ht : t < W <;> simp [threadSteps, threadK11, threadExch, ht]
/-- Number of `ctaEntry` emissions by `cta r 0` in `h`. -/
noncomputable def entCount (h : History) (r : Fin W) : Nat :=
  (progEmits h (cta r 0)).countP (fun x => decide (x = emitE (cta r 0) (ctaEntry perCta (cta0Cta r))))

/-- Number of `threadExit` emissions by `thr r t` in `h`. -/
noncomputable def thrExitCount (h : History) (r : Fin W) (t : Nat) : Nat :=
  (progEmits h (thr r t)).countP (fun x => decide (x = emitE (thr r t) (threadExit perCta (cta0Cta r))))

/-- Sum of `threadExit` counts over all `T` threads of CTA 0 on rank `r`. -/
noncomputable def extCount (T : Nat) (h : History) (r : Fin W) : Nat :=
  ((List.finRange T).map (fun t => thrExitCount h r t.val)).sum

/-- Publications of rank `s` into `flag d s` (by `thr s d.val`). -/
noncomputable def thrPubs (h : History) (s d : Fin W) : Nat :=
  (progEmits h (thr s d.val)).countP (fun x => decide (x = pubS_thr s d))

/-- Consumptions of `flag d s` by rank `d` (by `thr d s.val`). -/
noncomputable def thrCons (h : History) (d s : Fin W) : Nat :=
  (progEmits h (thr d s.val)).countP (fun x => decide (x = conS_thr d s))

/-- Barrier arrivals at `ctaBar r` by `thr r t` in `h`. -/
noncomputable def thrBarBumps (h : History) (r : Fin W) (t : Nat) : Nat :=
  (progEmits h (thr r t)).countP (fun x => decide (x = ctaBarBump r t))

theorem cta0EmList_ent (T : Nat) (r : Fin W) (n : Nat) :
    ((cta0EmList T r).take n).countP
      (fun x => decide (x = emitE (cta r 0) (ctaEntry perCta (cta0Cta r)))) = ctaEntF n := by
  by_cases hn : n < 6
  · interval_cases n <;> simp [cta0EmList, ctaEntF, emitE, ctaEntry, ctaExit]
  · rw [List.take_of_length_le (by rw [len_cta0EmList]; omega),
      show ctaEntF n = 3 by unfold ctaEntF; split_ifs <;> omega]
    simp [cta0EmList, emitE, ctaEntry, ctaExit]

theorem thrEmList_exit (T : Nat) (r : Fin W) (t n : Nat) :
    ((thrEmList T r t).take n).countP
      (fun x => decide (x = emitE (thr r t) (threadExit perCta (cta0Cta r)))) =
      thrExitF (decide (t < W)) n := by
  by_cases ht : t < W
  · by_cases hn : n < 18
    · interval_cases n <;>
        simp [thrEmList, thrK11Em, thrExitF, ht, emitE, threadEntry, threadExit,
          pubE_thr, pubS_thr, conE_thr, conS_thr, ctaBarBump, ctaBarWait]
    · rw [List.take_of_length_le (by rw [len_thrEmList]; simp [ht]; omega)]
      simp only [ht, decide_true, thrExitF, ↓reduceIte]
      have h3 : (if 7 < n then 1 else 0) + (if 9 < n then 1 else 0) + (if 17 < n then 1 else 0) = 3 := by
        split_ifs <;> omega
      rw [h3]
      simp [thrEmList, thrK11Em, ht, emitE, threadEntry, threadExit,
        pubE_thr, pubS_thr, conE_thr, conS_thr, ctaBarBump, ctaBarWait]
  · by_cases hn : n < 10
    · interval_cases n <;>
        simp [thrEmList, thrK11Em, thrExitF, ht, emitE, threadEntry, threadExit,
          ctaBarBump, ctaBarWait]
    · rw [List.take_of_length_le (by rw [len_thrEmList]; simp [ht]; omega)]
      simp only [ht, decide_false, thrExitF, Bool.false_eq_true, ↓reduceIte]
      have h3 : (if 3 < n then 1 else 0) + (if 5 < n then 1 else 0) + (if 9 < n then 1 else 0) = 3 := by
        split_ifs <;> omega
      rw [h3]
      simp [thrEmList, thrK11Em, ht, emitE, threadEntry, threadExit, ctaBarBump, ctaBarWait]

theorem thrEmList_pub (T : Nat) (r t : Fin W) (n : Nat) :
    ((thrEmList T r t.val).take n).countP (fun x => decide (x = pubS_thr r t)) = thrPubF n := by
  have ht : t.val < W := t.isLt
  by_cases hn : n < 18
  · interval_cases n <;>
      simp [thrEmList, thrK11Em, thrPubF, ht, emitE, threadEntry, threadExit,
        pubE_thr, pubS_thr, conE_thr, conS_thr, ctaBarBump, ctaBarWait]
  · rw [List.take_of_length_le (by rw [len_thrEmList]; simp [ht]; omega),
      show thrPubF n = 2 by unfold thrPubF; split_ifs <;> omega]
    simp [thrEmList, thrK11Em, ht, emitE, threadEntry, threadExit,
      pubE_thr, pubS_thr, conE_thr, conS_thr, ctaBarBump, ctaBarWait]

theorem thrEmList_con (T : Nat) (r t : Fin W) (n : Nat) :
    ((thrEmList T r t.val).take n).countP (fun x => decide (x = conS_thr r t)) = thrConF n := by
  have ht : t.val < W := t.isLt
  by_cases hn : n < 18
  · interval_cases n <;>
      simp [thrEmList, thrK11Em, thrConF, ht, emitE, threadEntry, threadExit,
        pubE_thr, pubS_thr, conE_thr, conS_thr, ctaBarBump, ctaBarWait]
  · rw [List.take_of_length_le (by rw [len_thrEmList]; simp [ht]; omega),
      show thrConF n = 2 by unfold thrConF; split_ifs <;> omega]
    simp [thrEmList, thrK11Em, ht, emitE, threadEntry, threadExit,
      pubE_thr, pubS_thr, conE_thr, conS_thr, ctaBarBump, ctaBarWait]

theorem thrEmList_bar (T : Nat) (r : Fin W) (t n : Nat) :
    ((thrEmList T r t).take n).countP (fun x => decide (x = ctaBarBump r t)) =
      thrBarF (decide (t < W)) n := by
  by_cases ht : t < W
  · by_cases hn : n < 18
    · interval_cases n <;>
        simp [thrEmList, thrK11Em, thrBarF, ht, emitE, threadEntry, threadExit,
          pubE_thr, pubS_thr, conE_thr, conS_thr, ctaBarBump, ctaBarWait]
    · rw [List.take_of_length_le (by rw [len_thrEmList]; simp [ht]; omega)]
      simp only [ht, decide_true, thrBarF, ↓reduceIte]
      have h2 : (if 5 < n then 1 else 0) + (if 15 < n then 1 else 0) = 2 := by split_ifs <;> omega
      rw [h2]
      simp [thrEmList, thrK11Em, ht, emitE, threadEntry, threadExit,
        pubE_thr, pubS_thr, conE_thr, conS_thr, ctaBarBump, ctaBarWait]
  · by_cases hn : n < 10
    · interval_cases n <;>
        simp [thrEmList, thrK11Em, thrBarF, ht, emitE, threadEntry, threadExit,
          ctaBarBump, ctaBarWait]
    · rw [List.take_of_length_le (by rw [len_thrEmList]; simp [ht]; omega)]
      simp only [ht, decide_false, thrBarF, Bool.false_eq_true, ↓reduceIte]
      have h2 : (if 1 < n then 1 else 0) + (if 7 < n then 1 else 0) = 2 := by split_ifs <;> omega
      rw [h2]
      simp [thrEmList, thrK11Em, ht, emitE, threadEntry, threadExit, ctaBarBump, ctaBarWait]

theorem flat_perThread_ctaSteps (T : Nat) (hT : W ≤ T) (P : Params W) (r : Fin W) :
    flat (ctaSteps P (perThreadComp T hT P) r 0) =
      cta0EmList T r ++ flat (mainSteps P r 0 (scanSeg P r)) := by
  simp only [ctaSteps, pre, first, perThreadComp, ↓reduceIte, flat, List.flatMap_append]
  rfl

/-! ## 2. Prefix count correspondences in any run -/

section prefixCounts
variable {T : Nat} {hT : W ≤ T} {P : Params W} {reach : ShmemReach} {w : CellWrites}

theorem pt_pe_cta0_prefix {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    (r : Fin W) (i : Nat) :
    progEmits (f.history.take i) (cta r 0) <+:
      cta0EmList T r ++ flat (mainSteps P r 0 (scanSeg P r)) := by
  have inv := plan_inv (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P)) run
  have h := (progEmits_take_prefix f.history (cta r 0) i).trans
    (progEmits_prefix_flat inv (plan_cta P (perThreadComp T hT P) r 0))
  change _ <+: flat (ctaSteps P (perThreadComp T hT P) r 0) at h
  rwa [flat_perThread_ctaSteps] at h

theorem pt_pe_thr_prefix {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    (r : Fin W) {t : Nat} (ht : t < T) (i : Nat) :
    progEmits (f.history.take i) (thr r t) <+: thrEmList T r t := by
  have inv := plan_inv (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P)) run
  have h := (progEmits_take_prefix f.history (thr r t) i).trans
    (progEmits_prefix_flat inv (plan_thr (hT := hT) (P := P) r ht))
  simpa [threadPlan, flat_threadSteps_eq] using h

theorem entCount_take {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    (r : Fin W) (i : Nat) :
    entCount (f.history.take i) r = ctaEntF (progEmits (f.history.take i) (cta r 0)).length := by
  have hp := pt_pe_cta0_prefix run r i
  rw [List.prefix_iff_eq_take] at hp
  unfold entCount
  conv_lhs => rw [hp]
  rw [List.take_append, List.countP_append]
  have h0 : ((flat (mainSteps P r 0 (scanSeg P r))).take
      ((progEmits (f.history.take i) (cta r 0)).length - (cta0EmList T r).length)).countP
      (fun x => decide (x = emitE (cta r 0) (ctaEntry perCta (cta0Cta r)))) = 0 := by
    rw [List.countP_eq_zero]
    intro x hx
    have hno := main_noPad r (List.mem_of_mem_take hx)
    simp only [decide_eq_true_eq]
    intro heq; subst heq
    exact hno.1 _ rfl _ rfl
  rw [h0, Nat.add_zero]
  exact cta0EmList_ent T r _

theorem entCount_eq {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f) (r : Fin W) :
    entCount f.history r = ctaEntF (progEmits f.history (cta r 0)).length := by
  have h := entCount_take run r f.history.length
  simpa [List.take_length] using h

theorem thrExitCount_take {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    (r : Fin W) {t : Nat} (ht : t < T) (i : Nat) :
    thrExitCount (f.history.take i) r t =
      thrExitF (decide (t < W)) (progEmits (f.history.take i) (thr r t)).length := by
  have hp := pt_pe_thr_prefix run r ht i
  rw [List.prefix_iff_eq_take] at hp
  unfold thrExitCount
  conv_lhs => rw [hp]
  exact thrEmList_exit T r t _

theorem thrExitCount_eq {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    (r : Fin W) {t : Nat} (ht : t < T) :
    thrExitCount f.history r t = thrExitF (decide (t < W)) (progEmits f.history (thr r t)).length := by
  have h := thrExitCount_take run r ht f.history.length
  simpa [List.take_length] using h

theorem thrPubs_take {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    (s d : Fin W) (i : Nat) :
    thrPubs (f.history.take i) s d = thrPubF (progEmits (f.history.take i) (thr s d.val)).length := by
  have hp := pt_pe_thr_prefix run s (lt_of_lt_of_le d.isLt hT) i
  rw [List.prefix_iff_eq_take] at hp
  unfold thrPubs
  conv_lhs => rw [hp]
  exact thrEmList_pub T s d _

theorem thrPubs_eq {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    (s d : Fin W) :
    thrPubs f.history s d = thrPubF (progEmits f.history (thr s d.val)).length := by
  have h := thrPubs_take run s d f.history.length
  simpa [List.take_length] using h

theorem thrCons_take {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    (d s : Fin W) (i : Nat) :
    thrCons (f.history.take i) d s = thrConF (progEmits (f.history.take i) (thr d s.val)).length := by
  have hp := pt_pe_thr_prefix run d (lt_of_lt_of_le s.isLt hT) i
  rw [List.prefix_iff_eq_take] at hp
  unfold thrCons
  conv_lhs => rw [hp]
  exact thrEmList_con T d s _

theorem thrCons_eq {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    (d s : Fin W) :
    thrCons f.history d s = thrConF (progEmits f.history (thr d s.val)).length := by
  have h := thrCons_take run d s f.history.length
  simpa [List.take_length] using h

theorem thrBarBumps_take {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    (r : Fin W) {t : Nat} (ht : t < T) (i : Nat) :
    thrBarBumps (f.history.take i) r t =
      thrBarF (decide (t < W)) (progEmits (f.history.take i) (thr r t)).length := by
  have hp := pt_pe_thr_prefix run r ht i
  rw [List.prefix_iff_eq_take] at hp
  unfold thrBarBumps
  conv_lhs => rw [hp]
  exact thrEmList_bar T r t _

theorem thrBarBumps_eq {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    (r : Fin W) {t : Nat} (ht : t < T) :
    thrBarBumps f.history r t = thrBarF (decide (t < W)) (progEmits f.history (thr r t)).length := by
  have h := thrBarBumps_take run r ht f.history.length
  simpa [List.take_length] using h

end prefixCounts

#axiomsClean flat_cta0_eq
/--
info: Trust assumptions used by flat_cta0_eq:
  none
-/
#guard_msgs in
#print_trust_assumptions flat_cta0_eq
#axiomsClean flat_threadSteps_eq
/--
info: Trust assumptions used by flat_threadSteps_eq:
  none
-/
#guard_msgs in
#print_trust_assumptions flat_threadSteps_eq
#axiomsClean len_cta0EmList
/--
info: Trust assumptions used by len_cta0EmList:
  none
-/
#guard_msgs in
#print_trust_assumptions len_cta0EmList
#axiomsClean len_thrEmList
/--
info: Trust assumptions used by len_thrEmList:
  none
-/
#guard_msgs in
#print_trust_assumptions len_thrEmList
#axiomsClean len_threadSteps
/--
info: Trust assumptions used by len_threadSteps:
  none
-/
#guard_msgs in
#print_trust_assumptions len_threadSteps
#axiomsClean cta0EmList_ent
/--
info: Trust assumptions used by cta0EmList_ent:
  none
-/
#guard_msgs in
#print_trust_assumptions cta0EmList_ent
#axiomsClean thrEmList_exit
/--
info: Trust assumptions used by thrEmList_exit:
  none
-/
#guard_msgs in
#print_trust_assumptions thrEmList_exit
#axiomsClean thrEmList_pub
/--
info: Trust assumptions used by thrEmList_pub:
  none
-/
#guard_msgs in
#print_trust_assumptions thrEmList_pub
#axiomsClean thrEmList_con
/--
info: Trust assumptions used by thrEmList_con:
  none
-/
#guard_msgs in
#print_trust_assumptions thrEmList_con
#axiomsClean thrEmList_bar
/--
info: Trust assumptions used by thrEmList_bar:
  none
-/
#guard_msgs in
#print_trust_assumptions thrEmList_bar
#axiomsClean flat_perThread_ctaSteps
/--
info: Trust assumptions used by flat_perThread_ctaSteps:
  none
-/
#guard_msgs in
#print_trust_assumptions flat_perThread_ctaSteps
#axiomsClean pt_pe_cta0_prefix
/--
info: Trust assumptions used by pt_pe_cta0_prefix:
  none
-/
#guard_msgs in
#print_trust_assumptions pt_pe_cta0_prefix
#axiomsClean pt_pe_thr_prefix
/--
info: Trust assumptions used by pt_pe_thr_prefix:
  none
-/
#guard_msgs in
#print_trust_assumptions pt_pe_thr_prefix
#axiomsClean entCount_take
/--
info: Trust assumptions used by entCount_take:
  none
-/
#guard_msgs in
#print_trust_assumptions entCount_take
#axiomsClean entCount_eq
/--
info: Trust assumptions used by entCount_eq:
  none
-/
#guard_msgs in
#print_trust_assumptions entCount_eq
#axiomsClean thrExitCount_take
/--
info: Trust assumptions used by thrExitCount_take:
  none
-/
#guard_msgs in
#print_trust_assumptions thrExitCount_take
#axiomsClean thrExitCount_eq
/--
info: Trust assumptions used by thrExitCount_eq:
  none
-/
#guard_msgs in
#print_trust_assumptions thrExitCount_eq
#axiomsClean thrPubs_take
/--
info: Trust assumptions used by thrPubs_take:
  none
-/
#guard_msgs in
#print_trust_assumptions thrPubs_take
#axiomsClean thrPubs_eq
/--
info: Trust assumptions used by thrPubs_eq:
  none
-/
#guard_msgs in
#print_trust_assumptions thrPubs_eq
#axiomsClean thrCons_take
/--
info: Trust assumptions used by thrCons_take:
  none
-/
#guard_msgs in
#print_trust_assumptions thrCons_take
#axiomsClean thrCons_eq
/--
info: Trust assumptions used by thrCons_eq:
  none
-/
#guard_msgs in
#print_trust_assumptions thrCons_eq
#axiomsClean thrBarBumps_take
/--
info: Trust assumptions used by thrBarBumps_take:
  none
-/
#guard_msgs in
#print_trust_assumptions thrBarBumps_take
#axiomsClean thrBarBumps_eq
/--
info: Trust assumptions used by thrBarBumps_eq:
  none
-/
#guard_msgs in
#print_trust_assumptions thrBarBumps_eq

end VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.PerThreadBehaves
