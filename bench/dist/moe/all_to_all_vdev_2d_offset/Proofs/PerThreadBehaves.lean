import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.PerThreadModel

/-! # D2 (#1507): run invariants, DRF, progress and `Meta.Behaves` for the per-thread model (Milestone 2)

Proves `perThread_behaves : (perThreadComp T hT P).Behaves P reach w` for every `T` with `2 ≤ T`,
every `P : Params`, every `reach : ShmemReach`, and every `w : CellWrites`.

**Proof structure.**
1. **Emission counts & closed forms.** Exact emission lists for CTA 0 (`cta0EmList`) and each
   thread `thr r t` (`thrEmList`, independent of `P`), with closed-form count functions (`ctaEntF`,
   `thrExitF`, `thrEntReq`, `thrPubF`, `thrConF`, `thrBarF`) matching `countP` on every prefix.
2. **State invariant (`StateInv`).** Maintained by every step of every run from `D2Pre`:
   - `perCta.entry` holds `entCount h r` (CTA 0's `ctaEntry` bumps);
   - `perCta.exit` holds `extCount T h r` (sum over `t : Fin T` of `thr r t`'s `threadExit` bumps);
   - every thread's passed `threadEntry` round is `≤ entCount h r` (`entBound`);
   - every K11 flag word `flag d s` holds `thrPubs h s d - thrCons h d s ∈ {0, 1}` (`padVal`,
     `padLo`, `padHi`).
3. **History invariant (`HistInv`).** Records the exact firing conditions of `conE_thr`, `pubS_thr`,
   `ctaExit`, and `threadEntry`. By pigeonhole on `extCount` + `entBound`, when `ctaExit k T`
   fires on rank `r`, every thread `t < T` has already issued its `k`-th `threadExit`.
4. **Handoff & flag reads-from (`HB`).** Every write of `entW r` or `extW r` in any reachable
   history is an atomic GPU-release add (`handoffRel_run`), giving `.atomic .gpu` `SyncEdge`
   reads-from edges with zero `CountingEdge`s; K11 flags give `.atomic .sys` `SyncEdge` reads-from
   edges. Together these yield `exch_to_cta0_hb`, `pub_to_cta0_hb`, and `k11_order_perThread`.
5. **`perThread_noFault`, `perThread_progress`, `perThread_drfWithin`, `perThread_before`, and
   `perThread_behaves`.** -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.PerThreadBehaves
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.RegionHandoff
open PlanLaunch OffsetLayout LaunchModel FixedPart Collapsed PerThreadModel
attribute [local instance] Classical.propDecidable

open private deliverMemory bumpMem from VeriTile.Dist.Exec

/-! ## 1. Emission lists and closed-form counts -/

/-- Emission list of CTA 0's component prefix (length 6). -/
def cta0EmList (T : Nat) (r : Fin 2) : List Emission :=
  [emitE (cta r 0) (ctaEntry perCta (cta0Cta r)),
   emitE (cta r 0) (ctaExit perCta (cta0Cta r) 1 T),
   emitE (cta r 0) (ctaEntry perCta (cta0Cta r)),
   emitE (cta r 0) (ctaExit perCta (cta0Cta r) 2 T),
   emitE (cta r 0) (ctaEntry perCta (cta0Cta r)),
   emitE (cta r 0) (ctaExit perCta (cta0Cta r) 3 T)]

/-- Emission list of one K11 SIMT region of thread `t` on rank `r`. -/
def thrK11Em (T : Nat) (r : Fin 2) (t entRound barRound : Nat) : List Emission :=
  [emitE (thr r t) (threadEntry perCta (cta0Cta r) entRound)] ++
  (if ht : t < 2 then [pubE_thr r ⟨t, ht⟩, pubS_thr r ⟨t, ht⟩, conE_thr r ⟨t, ht⟩, conS_thr r ⟨t, ht⟩]
   else []) ++
  [ctaBarBump r t, ctaBarWait T r t barRound, emitE (thr r t) (threadExit perCta (cta0Cta r))]

/-- Full emission list of thread `t` on rank `r` (independent of `P`). -/
def thrEmList (T : Nat) (r : Fin 2) (t : Nat) : List Emission :=
  thrK11Em T r t 1 1 ++
  [emitE (thr r t) (threadEntry perCta (cta0Cta r) 2),
   emitE (thr r t) (threadExit perCta (cta0Cta r))] ++
  thrK11Em T r t 3 2

theorem flat_cta0_eq (T : Nat) (r : Fin 2) : flat (perThreadCta0 T r) = cta0EmList T r := rfl

theorem flat_threadSteps_eq (T : Nat) (P : Params) (r : Fin 2) (t : Nat) :
    flat (threadSteps T P r t) = thrEmList T r t := by
  by_cases ht : t < 2 <;>
    simp [flat, threadSteps, threadK11, threadExch, thrEmList, thrK11Em, ht,
      ev, emitE, Step.emits, ctaBarBump, ctaBarWait]

theorem len_cta0EmList (T : Nat) (r : Fin 2) : (cta0EmList T r).length = 6 := rfl

theorem len_thrEmList (T : Nat) (r : Fin 2) (t : Nat) :
    (thrEmList T r t).length = if t < 2 then 18 else 10 := by
  by_cases ht : t < 2 <;> simp [thrEmList, thrK11Em, ht]

theorem len_threadSteps (T : Nat) (P : Params) (r : Fin 2) (t : Nat) :
    (threadSteps T P r t).length = if t < 2 then 14 else 10 := by
  by_cases ht : t < 2 <;> simp [threadSteps, threadK11, threadExch, ht]

/-- Closed-form counts for CTA 0 (`n` = CTA 0 emission count). -/
def ctaEntF (n : Nat) : Nat :=
  (if 0 < n then 1 else 0) + (if 2 < n then 1 else 0) + (if 4 < n then 1 else 0)

/-- Closed-form `threadExit` count for a thread (`lt2 = decide (t < 2)`). -/
def thrExitF (lt2 : Bool) (n : Nat) : Nat :=
  if lt2 then (if 7 < n then 1 else 0) + (if 9 < n then 1 else 0) + (if 17 < n then 1 else 0)
  else (if 3 < n then 1 else 0) + (if 5 < n then 1 else 0) + (if 9 < n then 1 else 0)

/-- Closed-form maximum `threadEntry` round passed by a thread. -/
def thrEntReq (lt2 : Bool) (n : Nat) : Nat :=
  if lt2 then (if 0 < n then 1 else 0) + (if 8 < n then 1 else 0) + (if 10 < n then 1 else 0)
  else (if 0 < n then 1 else 0) + (if 4 < n then 1 else 0) + (if 6 < n then 1 else 0)

/-- Closed-form K11 publication count (`t < 2`). -/
def thrPubF (n : Nat) : Nat := (if 2 < n then 1 else 0) + (if 12 < n then 1 else 0)

/-- Closed-form K11 consumption count (`t < 2`). -/
def thrConF (n : Nat) : Nat := (if 4 < n then 1 else 0) + (if 14 < n then 1 else 0)

/-- Closed-form CTA barrier arrival count. -/
def thrBarF (lt2 : Bool) (n : Nat) : Nat :=
  if lt2 then (if 5 < n then 1 else 0) + (if 15 < n then 1 else 0)
  else (if 1 < n then 1 else 0) + (if 7 < n then 1 else 0)

theorem thrExitF_le_entReq (lt2 : Bool) (n : Nat) : thrExitF lt2 n ≤ thrEntReq lt2 n := by
  cases lt2 <;> simp only [thrExitF, thrEntReq] <;> split_ifs <;> omega

theorem thrExitF_le_three (lt2 : Bool) (n : Nat) : thrExitF lt2 n ≤ 3 := by
  cases lt2 <;> simp only [thrExitF] <;> split_ifs <;> omega

/-- Number of `ctaEntry` emissions by `cta r 0` in `h`. -/
noncomputable def entCount (h : History) (r : Fin 2) : Nat :=
  (progEmits h (cta r 0)).countP (fun x => decide (x = emitE (cta r 0) (ctaEntry perCta (cta0Cta r))))

/-- Number of `threadExit` emissions by `thr r t` in `h`. -/
noncomputable def thrExitCount (h : History) (r : Fin 2) (t : Nat) : Nat :=
  (progEmits h (thr r t)).countP (fun x => decide (x = emitE (thr r t) (threadExit perCta (cta0Cta r))))

/-- Sum of `threadExit` counts over all `T` threads of CTA 0 on rank `r`. -/
noncomputable def extCount (T : Nat) (h : History) (r : Fin 2) : Nat :=
  ((List.finRange T).map (fun t => thrExitCount h r t.val)).sum

/-- Publications of rank `s` into `flag d s` (by `thr s d.val`). -/
noncomputable def thrPubs (h : History) (s d : Fin 2) : Nat :=
  (progEmits h (thr s d.val)).countP (fun x => decide (x = pubS_thr s d))

/-- Consumptions of `flag d s` by rank `d` (by `thr d s.val`). -/
noncomputable def thrCons (h : History) (d s : Fin 2) : Nat :=
  (progEmits h (thr d s.val)).countP (fun x => decide (x = conS_thr d s))

/-- Barrier arrivals at `ctaBar r` by `thr r t` in `h`. -/
noncomputable def thrBarBumps (h : History) (r : Fin 2) (t : Nat) : Nat :=
  (progEmits h (thr r t)).countP (fun x => decide (x = ctaBarBump r t))

theorem cta0EmList_ent (T : Nat) (r : Fin 2) (n : Nat) :
    ((cta0EmList T r).take n).countP
      (fun x => decide (x = emitE (cta r 0) (ctaEntry perCta (cta0Cta r)))) = ctaEntF n := by
  by_cases hn : n < 6
  · interval_cases n <;> simp [cta0EmList, ctaEntF, emitE, ctaEntry, ctaExit]
  · rw [List.take_of_length_le (by rw [len_cta0EmList]; omega),
      show ctaEntF n = 3 by unfold ctaEntF; split_ifs <;> omega]
    simp [cta0EmList, emitE, ctaEntry, ctaExit]

theorem thrEmList_exit (T : Nat) (r : Fin 2) (t n : Nat) :
    ((thrEmList T r t).take n).countP
      (fun x => decide (x = emitE (thr r t) (threadExit perCta (cta0Cta r)))) =
      thrExitF (decide (t < 2)) n := by
  by_cases ht : t < 2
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

theorem thrEmList_pub (T : Nat) (r t : Fin 2) (n : Nat) :
    ((thrEmList T r t.val).take n).countP (fun x => decide (x = pubS_thr r t)) = thrPubF n := by
  have ht : t.val < 2 := t.isLt
  by_cases hn : n < 18
  · interval_cases n <;>
      simp [thrEmList, thrK11Em, thrPubF, ht, emitE, threadEntry, threadExit,
        pubE_thr, pubS_thr, conE_thr, conS_thr, ctaBarBump, ctaBarWait]
  · rw [List.take_of_length_le (by rw [len_thrEmList]; simp [ht]; omega),
      show thrPubF n = 2 by unfold thrPubF; split_ifs <;> omega]
    simp [thrEmList, thrK11Em, ht, emitE, threadEntry, threadExit,
      pubE_thr, pubS_thr, conE_thr, conS_thr, ctaBarBump, ctaBarWait]

theorem thrEmList_con (T : Nat) (r t : Fin 2) (n : Nat) :
    ((thrEmList T r t.val).take n).countP (fun x => decide (x = conS_thr r t)) = thrConF n := by
  have ht : t.val < 2 := t.isLt
  by_cases hn : n < 18
  · interval_cases n <;>
      simp [thrEmList, thrK11Em, thrConF, ht, emitE, threadEntry, threadExit,
        pubE_thr, pubS_thr, conE_thr, conS_thr, ctaBarBump, ctaBarWait]
  · rw [List.take_of_length_le (by rw [len_thrEmList]; simp [ht]; omega),
      show thrConF n = 2 by unfold thrConF; split_ifs <;> omega]
    simp [thrEmList, thrK11Em, ht, emitE, threadEntry, threadExit,
      pubE_thr, pubS_thr, conE_thr, conS_thr, ctaBarBump, ctaBarWait]

theorem thrEmList_bar (T : Nat) (r : Fin 2) (t n : Nat) :
    ((thrEmList T r t).take n).countP (fun x => decide (x = ctaBarBump r t)) =
      thrBarF (decide (t < 2)) n := by
  by_cases ht : t < 2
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

theorem flat_perThread_ctaSteps (T : Nat) (hT : 2 ≤ T) (P : Params) (r : Fin 2) :
    flat (ctaSteps P (perThreadComp T hT P) r 0) =
      cta0EmList T r ++ flat (mainSteps P r 0 (scanSeg P r)) := by
  simp only [ctaSteps, pre, first, perThreadComp, ↓reduceIte, flat, List.flatMap_append]
  rfl

/-! ## 2. Prefix count correspondences in any run -/

section prefixCounts
variable {T : Nat} {hT : 2 ≤ T} {P : Params} {reach : ShmemReach} {w : CellWrites}

theorem pt_pe_cta0_prefix {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    (r : Fin 2) (i : Nat) :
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
    (r : Fin 2) {t : Nat} (ht : t < T) (i : Nat) :
    progEmits (f.history.take i) (thr r t) <+: thrEmList T r t := by
  have inv := plan_inv (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P)) run
  have h := (progEmits_take_prefix f.history (thr r t) i).trans
    (progEmits_prefix_flat inv (plan_thr (hT := hT) (P := P) r ht))
  simpa [threadPlan, flat_threadSteps_eq] using h

theorem entCount_take {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    (r : Fin 2) (i : Nat) :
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
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f) (r : Fin 2) :
    entCount f.history r = ctaEntF (progEmits f.history (cta r 0)).length := by
  have h := entCount_take run r f.history.length
  simpa [List.take_length] using h

theorem thrExitCount_take {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    (r : Fin 2) {t : Nat} (ht : t < T) (i : Nat) :
    thrExitCount (f.history.take i) r t =
      thrExitF (decide (t < 2)) (progEmits (f.history.take i) (thr r t)).length := by
  have hp := pt_pe_thr_prefix run r ht i
  rw [List.prefix_iff_eq_take] at hp
  unfold thrExitCount
  conv_lhs => rw [hp]
  exact thrEmList_exit T r t _

theorem thrExitCount_eq {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    (r : Fin 2) {t : Nat} (ht : t < T) :
    thrExitCount f.history r t = thrExitF (decide (t < 2)) (progEmits f.history (thr r t)).length := by
  have h := thrExitCount_take run r ht f.history.length
  simpa [List.take_length] using h

theorem thrPubs_take {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    (s d : Fin 2) (i : Nat) :
    thrPubs (f.history.take i) s d = thrPubF (progEmits (f.history.take i) (thr s d.val)).length := by
  have hp := pt_pe_thr_prefix run s (lt_of_lt_of_le d.isLt hT) i
  rw [List.prefix_iff_eq_take] at hp
  unfold thrPubs
  conv_lhs => rw [hp]
  exact thrEmList_pub T s d _

theorem thrPubs_eq {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    (s d : Fin 2) :
    thrPubs f.history s d = thrPubF (progEmits f.history (thr s d.val)).length := by
  have h := thrPubs_take run s d f.history.length
  simpa [List.take_length] using h

theorem thrCons_take {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    (d s : Fin 2) (i : Nat) :
    thrCons (f.history.take i) d s = thrConF (progEmits (f.history.take i) (thr d s.val)).length := by
  have hp := pt_pe_thr_prefix run d (lt_of_lt_of_le s.isLt hT) i
  rw [List.prefix_iff_eq_take] at hp
  unfold thrCons
  conv_lhs => rw [hp]
  exact thrEmList_con T d s _

theorem thrCons_eq {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    (d s : Fin 2) :
    thrCons f.history d s = thrConF (progEmits f.history (thr d s.val)).length := by
  have h := thrCons_take run d s f.history.length
  simpa [List.take_length] using h

theorem thrBarBumps_take {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    (r : Fin 2) {t : Nat} (ht : t < T) (i : Nat) :
    thrBarBumps (f.history.take i) r t =
      thrBarF (decide (t < 2)) (progEmits (f.history.take i) (thr r t)).length := by
  have hp := pt_pe_thr_prefix run r ht i
  rw [List.prefix_iff_eq_take] at hp
  unfold thrBarBumps
  conv_lhs => rw [hp]
  exact thrEmList_bar T r t _

theorem thrBarBumps_eq {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    (r : Fin 2) {t : Nat} (ht : t < T) :
    thrBarBumps f.history r t = thrBarF (decide (t < 2)) (progEmits f.history (thr r t)).length := by
  have h := thrBarBumps_take run r ht f.history.length
  simpa [List.take_length] using h

end prefixCounts

/-! ## 3. Word-level state invariant (`StateInv`) -/

/-- Combined invariant for A14 handoff words, thread entry ordering, and K11 flag words. -/
structure StateInv (T : Nat) (σ : DistState) (h : History) : Prop where
  entVal : ∀ r : Fin 2, (σ.cell (entW r)).readAs .nat = some (entCount h r)
  extVal : ∀ r : Fin 2, (σ.cell (extW r)).readAs .nat = some (extCount T h r)
  entBound : ∀ r : Fin 2, ∀ t : Fin T,
    thrEntReq (decide (t.val < 2)) (progEmits h (thr r t.val)).length ≤ entCount h r
  padVal : ∀ d s : Fin 2, (σ.cell (flag d s)).readAs .nat = some (thrPubs h s d - thrCons h d s)
  padLo : ∀ d s : Fin 2, thrCons h d s ≤ thrPubs h s d
  padHi : ∀ d s : Fin 2, thrPubs h s d ≤ thrCons h d s + 1

section stateInv
variable {T : Nat} {hT : 2 ≤ T} {P : Params} {reach : ShmemReach} {w : CellWrites}

/-- Segments of the per-thread launch write only `out_splits`, `source_offset` and
`local_split_offset`. -/
theorem pt_seg_writes (a : Agent) (k : Nat) (σ : DistState) {p : Addr}
    (hp : p ∈ (((d2Launch P (perThreadComp T hT P) reach w).program a).segment k).writes σ) :
    p.region = "out_splits" ∨ p.region = "source_offset" ∨ p.region = "local_split_offset" := by
  cases ha : ctaOf a with
  | none =>
    cases hth : thrOf T a with
    | none => rw [seg_eq, plan_other ha hth] at hp; simp [idleSeg] at hp
    | some rt =>
      obtain ⟨r, t⟩ := rt
      obtain rfl := thrOf_eq_some hth
      rw [seg_eq, plan_thr r t.isLt] at hp
      dsimp only [threadPlan] at hp
      cases hget : (threadSteps T P r t.val)[k]? with
      | none => rw [hget] at hp; simp [idleSeg] at hp
      | some st =>
        rw [hget] at hp; dsimp only at hp
        rcases (mem_threadSteps (List.mem_of_getElem? hget)).1 with h | h <;> rw [h] at hp
        · simp [idleSeg] at hp
        · obtain ⟨idx, -, -, rfl | rfl⟩ := hp <;> simp [outSplitsCell, srcOffCell]
  | some rp =>
    obtain ⟨r, pid⟩ := rp
    obtain rfl := ctaOf_eq_some ha
    by_cases hk : k < (pre (perThreadComp T hT P) r pid).length
    · have hpid : pid = 0 := by by_contra h; simp [pre, h] at hk
      subst hpid
      rw [seg_eq, plan_cta] at hp; dsimp only at hp
      rw [List.getElem?_append_left hk] at hp
      obtain ⟨st, hst⟩ : ∃ st, (pre (perThreadComp T hT P) r 0)[k]? = some st :=
        ⟨_, List.getElem?_eq_getElem hk⟩
      rw [hst] at hp; dsimp only at hp
      have hmem : st ∈ perThreadCta0 T r := by simpa [pre, perThreadComp] using List.mem_of_getElem? hst
      simp only [perThreadCta0, List.mem_cons, List.not_mem_nil, or_false] at hmem
      rcases hmem with rfl | rfl | rfl | rfl | rfl | rfl <;> simp [ev, idleSeg] at hp
    · push Not at hk
      by_cases hk0 : k = (pre (perThreadComp T hT P) r pid).length ∧ pid = 0
      · obtain ⟨rfl, rfl⟩ := hk0
        rw [seg_eq, plan_cta] at hp; dsimp only at hp
        rw [List.getElem?_append_right le_rfl] at hp
        simp only [Nat.sub_self, mainSteps, List.getElem?_cons_zero, first, if_true,
          perThreadComp] at hp
        obtain ⟨j, -, rfl⟩ := hp; simp [localOffCell]
      · have hf := fixedSeg_at P (perThreadComp T hT P) reach w hk (fun he => by
          have : pid ≠ 0 := fun h0 => hk0 ⟨he, h0⟩
          simp [first, this])
        rcases hf with h | ⟨j, h⟩ | h <;> rw [h] at hp
        · simp [idleSeg] at hp
        · simp [readOnlySeg] at hp
        · simp only [writeback, copySeg, Set.mem_setOf_eq] at hp
          obtain ⟨j, -, rfl⟩ := hp; simp [srcOffCell]

theorem entW_not_seg (a : Agent) (k : Nat) (σ : DistState) (r : Fin 2) :
    entW r ∉ (((d2Launch P (perThreadComp T hT P) reach w).program a).segment k).writes σ := fun hp => by
  rcases pt_seg_writes a k σ hp with h | h | h <;> simp [entW, perCta] at h

theorem extW_not_seg (a : Agent) (k : Nat) (σ : DistState) (r : Fin 2) :
    extW r ∉ (((d2Launch P (perThreadComp T hT P) reach w).program a).segment k).writes σ := fun hp => by
  rcases pt_seg_writes a k σ hp with h | h | h <;> simp [extW, perCta] at h

theorem pt_flag_not_seg (a : Agent) (k : Nat) (σ : DistState) (d s : Fin 2) :
    flag d s ∉ (((d2Launch P (perThreadComp T hT P) reach w).program a).segment k).writes σ := fun hp => by
  rcases pt_seg_writes a k σ hp with h | h | h <;> simp [flag] at h

theorem entW_ne_flag (r d s : Fin 2) : entW r ≠ flag d s := by simp [entW, perCta, flag]
theorem extW_ne_flag (r d s : Fin 2) : extW r ≠ flag d s := by simp [extW, perCta, flag]

/-- Every waiting group of the per-thread launch falls into one of seven shapes. -/
theorem pt_group_cases {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    {a : Agent} {h : Emission} {tl : List Emission} {k} (hpc : f.pc a = some (.waiting h tl k)) :
    ((∃ r : Fin 2, a = cta r 0 ∧ h = emitE (cta r 0) (ctaEntry perCta (cta0Cta r)) ∧ tl = []) ∨
     (∃ r : Fin 2, ∃ rnd : Nat, (rnd = 1 ∨ rnd = 2 ∨ rnd = 3) ∧
       a = cta r 0 ∧ h = emitE (cta r 0) (ctaExit perCta (cta0Cta r) rnd T) ∧ tl = []) ∨
     (∃ r : Fin 2, ∃ t : Fin T, ∃ rnd : Nat, (rnd = 1 ∨ rnd = 2 ∨ rnd = 3) ∧
       a = thr r t.val ∧ h = emitE (thr r t.val) (threadEntry perCta (cta0Cta r) rnd) ∧ tl = []) ∨
     (∃ r : Fin 2, ∃ t : Fin T,
       a = thr r t.val ∧ h = emitE (thr r t.val) (threadExit perCta (cta0Cta r)) ∧ tl = [])) ∨
    ((∃ r : Fin 2, ∃ t : Fin 2,
       a = thr r t.val ∧ h = pubE_thr r t ∧ tl = [pubS_thr r t]) ∨
     (∃ r : Fin 2, ∃ t : Fin 2,
       a = thr r t.val ∧ h = conE_thr r t ∧ tl = [conS_thr r t]) ∨
     (∀ x ∈ h :: tl, NoPad x)) := by
  have inv := plan_inv (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P)) run
  have hc := inv.cursor a
  rw [hpc] at hc
  obtain ⟨pl, idx, st, hpl, hget, rfl, rfl, -, -⟩ := hc
  cases ha : ctaOf a with
  | none =>
    cases hth : thrOf T a with
    | none => rw [plan_other ha hth] at hpl; cases hpl
    | some rt =>
      obtain ⟨r, t⟩ := rt
      obtain rfl := thrOf_eq_some hth
      rw [plan_thr r t.isLt] at hpl; cases hpl
      have hst : st ∈ threadSteps T P r t.val := List.mem_of_getElem? hget
      obtain ⟨-, hgrp⟩ := mem_threadSteps hst
      rcases hgrp with (⟨rnd, hh, ht⟩ | ⟨hh, ht⟩ | ⟨ht2, hh, ht⟩) | (⟨ht2, hh, ht⟩ | ⟨hh, ht⟩ | ⟨n, hh, ht⟩)
      · have hrnd : rnd = 1 ∨ rnd = 2 ∨ rnd = 3 := by
          simp only [threadSteps, threadK11, threadExch, List.mem_append] at hst
          by_cases h2 : t.val < 2
          · simp only [h2, ↓reduceDIte, List.mem_cons, List.not_mem_nil, or_false] at hst
            rcases hst with (((rfl | (rfl | rfl)) | (rfl | rfl | rfl)) | (rfl | rfl)) |
                ((rfl | (rfl | rfl)) | (rfl | rfl | rfl)) <;>
              simp [ev, emitE, threadEntry, threadExit, pubE_thr, conE_thr, ctaBarBump, ctaBarWait] at hh
            · exact .inl hh.symm
            · exact .inr (.inl hh.symm)
            · exact .inr (.inr hh.symm)
          · simp only [h2, ↓reduceDIte, List.mem_cons, List.not_mem_nil, or_false] at hst
            rcases hst with (((rfl | rfl) | (rfl | rfl | rfl)) | (rfl | rfl)) |
                ((rfl | rfl) | (rfl | rfl | rfl)) <;>
              simp [ev, emitE, threadEntry, threadExit, ctaBarBump, ctaBarWait] at hh
            · exact .inl hh.symm
            · exact .inr (.inl hh.symm)
            · exact .inr (.inr hh.symm)
        exact .inl (.inr (.inr (.inl ⟨r, t, rnd, hrnd, rfl, hh, ht⟩)))
      · exact .inl (.inr (.inr (.inr ⟨r, t, rfl, hh, ht⟩)))
      · exact .inr (.inl ⟨r, ⟨t.val, ht2⟩, rfl, hh, ht⟩)
      · exact .inr (.inr (.inl ⟨r, ⟨t.val, ht2⟩, rfl, hh, ht⟩))
      · refine .inr (.inr (.inr fun x hx => ?_))
        rw [hh, ht] at hx; simp only [List.mem_singleton] at hx; subst hx
        exact ⟨fun b hb p => by simp [ctaBarBump, emitE] at hb; subst hb; simp [ctaBar],
          fun _ _ _ => by simp [ctaBarBump, emitE], fun _ _ _ _ => by simp [ctaBarBump, emitE]⟩
      · refine .inr (.inr (.inr fun x hx => ?_))
        rw [hh, ht] at hx; simp only [List.mem_singleton] at hx; subst hx
        exact ⟨fun b hb _ => by simp [ctaBarWait, emitE] at hb,
          fun _ _ _ => by simp [ctaBarWait, emitE], fun _ _ _ _ => by simp [ctaBarWait, emitE, ctaBar]⟩
  | some rp =>
    obtain ⟨r, pid⟩ := rp
    obtain rfl := ctaOf_eq_some ha
    rw [plan_cta] at hpl; cases hpl
    have hst := List.mem_of_getElem? hget
    rcases List.mem_append.mp hst with hs | hs
    · have hpid : pid = 0 := by by_contra h; simp [pre, h] at hs
      subst hpid
      have hmem : st ∈ perThreadCta0 T r := by simpa [pre, perThreadComp] using hs
      simp only [perThreadCta0, List.mem_cons, List.not_mem_nil, or_false] at hmem
      rcases hmem with rfl | rfl | rfl | rfl | rfl | rfl
      · exact .inl (.inl ⟨r, rfl, rfl, rfl⟩)
      · exact .inl (.inr (.inl ⟨r, 1, .inl rfl, rfl, rfl, rfl⟩))
      · exact .inl (.inl ⟨r, rfl, rfl, rfl⟩)
      · exact .inl (.inr (.inl ⟨r, 2, .inr (.inl rfl), rfl, rfl, rfl⟩))
      · exact .inl (.inl ⟨r, rfl, rfl, rfl⟩)
      · exact .inl (.inr (.inl ⟨r, 3, .inr (.inr rfl), rfl, rfl, rfl⟩))
    · obtain ⟨htl, hh⟩ := mainSteps_group P r pid _ hs
      refine .inr (.inr (.inr fun x hx => ?_))
      rw [htl] at hx; simp only [List.mem_singleton] at hx; subst hx
      rcases hh with h | ⟨n, h⟩ | ⟨j, h⟩ | h <;> rw [h] <;>
        exact ⟨fun b hb p => by simp [emitE] at hb <;> subst hb <;> simp [gridArrive, gridBar],
          fun _ _ _ => by simp [emitE], fun _ _ _ _ => by simp [emitE, gridBar]⟩

theorem fireGroup_addWord {l : Launch Nat} {a : Agent} {s f : Machine} {vs} {a' : Agent} {p : Addr}
    {mo : Mode}
    (g : FireGroup l a s [⟨a', .bump ⟨.word p, .add, 1, mo⟩, .noValue⟩] f vs) :
    ∃ old : Nat, (s.mem.cell p).readAs .nat = some old ∧
      f.mem = l.cells.put s.mem p (.of .nat (old + 1)) ∧
      f.history = s.history ++ [.issued a ⟨a', .bump ⟨.word p, .add, 1, mo⟩, .noValue⟩] := by
  cases g with
  | cons _ _ _ f1 rest =>
    cases rest
    cases f1 with
    | bump _ _ old hread =>
      exact ⟨old, hread rfl, by simp [bumpMem, SignalOp.apply], by simp⟩

theorem fireGroup_waitWord {l : Launch Nat} {a : Agent} {s f : Machine} {vs} {a' : Agent} {p : Addr}
    {cmp : Cmp} {n : Nat} {mo : Mode}
    (g : FireGroup l a s [⟨a', .wait (.word p) cmp n mo, .noValue⟩] f vs) :
    ∃ old : Nat, (s.mem.cell p).readAs .nat = some old ∧ cmp.holds old n ∧
      f.mem = s.mem ∧
      f.history = s.history ++ [.issued a ⟨a', .wait (.word p) cmp n mo, .noValue⟩] := by
  cases g with
  | cons _ _ _ f1 rest =>
    cases rest
    cases f1 with
    | wait _ _ _ _ _ old hread hholds =>
      exact ⟨old, hread, hholds, rfl, by simp⟩

/-- Helper: adding `1` at a unique `Fin T` index increases the `List.sum` over `finRange T` by `1`. -/
theorem sum_finRange_inc (T : Nat) (f g : Fin T → Nat) (t₀ : Fin T)
    (hself : g t₀ = f t₀ + 1) (hother : ∀ t : Fin T, t ≠ t₀ → g t = f t) :
    ((List.finRange T).map g).sum = ((List.finRange T).map f).sum + 1 := by
  have hgen : ∀ (L : List (Fin T)), L.Nodup →
      ((t₀ ∈ L → (L.map g).sum = (L.map f).sum + 1) ∧
       (t₀ ∉ L → (L.map g).sum = (L.map f).sum)) := by
    intro L hnd
    induction L with
    | nil => simp
    | cons x xs ih =>
      obtain ⟨hx, hnd'⟩ := List.nodup_cons.mp hnd
      obtain ⟨ih1, ih2⟩ := ih hnd'
      constructor
      · intro hmem
        rcases List.mem_cons.mp hmem with rfl | hmem'
        · simp only [List.map_cons, List.sum_cons, hself, ih2 hx]; omega
        · have hne : x ≠ t₀ := fun h => hx (h ▸ hmem')
          simp only [List.map_cons, List.sum_cons, hother x hne, ih1 hmem']; omega
      · intro hnot
        have hne : x ≠ t₀ := fun h => hnot (h ▸ List.mem_cons_self ..)
        have hnot' : t₀ ∉ xs := fun h => hnot (List.mem_cons_of_mem _ h)
        simp only [List.map_cons, List.sum_cons, hother x hne, ih2 hnot']
  exact (hgen (List.finRange T) (List.nodup_finRange T)).1 (List.mem_finRange t₀)

theorem sum_finRange_congr (T : Nat) (f g : Fin T → Nat) (h : ∀ t : Fin T, g t = f t) :
    ((List.finRange T).map g).sum = ((List.finRange T).map f).sum := by
  congr 1; apply List.map_congr_left; intro t _; exact h t

/-- Exact emission index of `threadEntry rnd` in `thrEmList T r t`. -/
theorem thrEntry_at {T : Nat} {r : Fin 2} {t rnd n : Nat}
    (h : (thrEmList T r t)[n]? = some (emitE (thr r t) (threadEntry perCta (cta0Cta r) rnd))) :
    thrEntReq (decide (t < 2)) (n + 1) = rnd := by
  have hn : n < (thrEmList T r t).length := (List.getElem?_eq_some_iff.mp h).1
  by_cases ht : t < 2
  · rw [len_thrEmList, if_pos ht] at hn
    interval_cases n <;>
      simp [thrEmList, thrK11Em, ht, emitE, threadEntry, threadExit,
        pubE_thr, pubS_thr, conE_thr, conS_thr, ctaBarBump, ctaBarWait] at h <;>
      simp [thrEntReq, ht, ← h]
  · rw [len_thrEmList, if_neg ht] at hn
    interval_cases n <;>
      simp [thrEmList, thrK11Em, ht, emitE, threadEntry, threadExit,
        ctaBarBump, ctaBarWait] at h <;>
      simp [thrEntReq, ht, ← h]

/-- Non-`threadEntry` emissions of a thread do not change `thrEntReq`. -/
theorem thrEntReq_step_nonEntry {T : Nat} {r : Fin 2} {t n : Nat} {xs : List Emission}
    (hpre : (thrEmList T r t).take (n + xs.length) = (thrEmList T r t).take n ++ xs)
    (hno : ∀ x ∈ xs, ∀ rnd, x ≠ emitE (thr r t) (threadEntry perCta (cta0Cta r) rnd)) :
    thrEntReq (decide (t < 2)) (n + xs.length) = thrEntReq (decide (t < 2)) n := by
  have hstep : ∀ k, n ≤ k → k < n + xs.length →
      ∀ rnd, (thrEmList T r t)[k]? ≠ some (emitE (thr r t) (threadEntry perCta (cta0Cta r) rnd)) := by
    intro k hnk hkl rnd hget
    have hlt : k < (thrEmList T r t).length := (List.getElem?_eq_some_iff.mp hget).1
    have h1 : ((thrEmList T r t).take (n + xs.length))[k]? = some (emitE (thr r t) (threadEntry perCta (cta0Cta r) rnd)) := by
      rw [List.getElem?_take_of_lt hkl]; exact hget
    rw [hpre, List.getElem?_append_right (by rw [List.length_take]; omega)] at h1
    exact hno _ (List.mem_of_getElem? h1) rnd rfl
  by_cases ht : t < 2
  · simp only [thrEntReq, ht, decide_true, ↓reduceIte]
    have c0 : ¬ (n = 0 ∧ 0 < n + xs.length) := fun ⟨h1, h2⟩ =>
      hstep 0 (by omega) h2 1 (by simp [thrEmList, thrK11Em, ht])
    have c8 : ¬ (n ≤ 8 ∧ 8 < n + xs.length) := fun ⟨h1, h2⟩ =>
      hstep 8 h1 h2 2 (by simp [thrEmList, thrK11Em, ht])
    have c10 : ¬ (n ≤ 10 ∧ 10 < n + xs.length) := fun ⟨h1, h2⟩ =>
      hstep 10 h1 h2 3 (by simp [thrEmList, thrK11Em, ht])
    split_ifs <;> omega
  · simp only [thrEntReq, ht, decide_false, Bool.false_eq_true, ↓reduceIte]
    have c0 : ¬ (n = 0 ∧ 0 < n + xs.length) := fun ⟨h1, h2⟩ =>
      hstep 0 (by omega) h2 1 (by simp [thrEmList, thrK11Em, ht])
    have c4 : ¬ (n ≤ 4 ∧ 4 < n + xs.length) := fun ⟨h1, h2⟩ =>
      hstep 4 h1 h2 2 (by simp [thrEmList, thrK11Em, ht])
    have c6 : ¬ (n ≤ 6 ∧ 6 < n + xs.length) := fun ⟨h1, h2⟩ =>
      hstep 6 h1 h2 3 (by simp [thrEmList, thrK11Em, ht])
    split_ifs <;> omega

theorem pubS_thr_eq {r t r' t' : Fin 2} : pubS_thr r t = pubS_thr r' t' ↔ r = r' ∧ t = t' := by
  constructor
  · intro h
    simp only [pubS_thr, emitE, Emission.mk.injEq, thr_inj] at h
    exact ⟨h.1.1, Fin.ext h.1.2⟩
  · rintro ⟨rfl, rfl⟩; rfl

theorem conS_thr_eq {r t r' t' : Fin 2} : conS_thr r t = conS_thr r' t' ↔ r = r' ∧ t = t' := by
  constructor
  · intro h
    simp only [conS_thr, emitE, Emission.mk.injEq, thr_inj] at h
    exact ⟨h.1.1, Fin.ext h.1.2⟩
  · rintro ⟨rfl, rfl⟩; rfl

theorem conE_thr_eq {r t r' t' : Fin 2} : conE_thr r t = conE_thr r' t' ↔ r = r' ∧ t = t' := by
  constructor
  · intro h
    simp only [conE_thr, emitE, Emission.mk.injEq, thr_inj] at h
    exact ⟨h.1.1, Fin.ext h.1.2⟩
  · rintro ⟨rfl, rfl⟩; rfl

/-- Step preservation of `StateInv`. -/
theorem stateInv_step {init : DistState} {sched : Schedule} {s u : Config Nat} {c : Choice}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched s)
    (si : StateInv T s.mem s.history)
    (mv : step (d2Launch P (perThreadComp T hT P) reach w) s c u) :
    StateInv T u.mem u.history := by
  have inv := plan_inv (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P)) run
  cases mv with
  | @segment a pc seg mem atPC code owner access success =>
    have hsnd := (d2_sound P (perThreadComp T hT P) (perThread_sound T hT P) reach w).footprints a pc
    have hpe : ∀ b, progEmits (s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)]) b =
        progEmits s.history b := fun b => by simp [progEmits]
    rw [code] at success
    refine ⟨fun r => ?_, fun r => ?_, fun r t => ?_, fun d e => ?_, fun d e => ?_, fun d e => ?_⟩
    · simp only [entCount, hpe]
      rw [Segment.frame hsnd success (entW_not_seg a pc s.mem r)]; exact si.entVal r
    · simp only [extCount, thrExitCount, hpe]
      rw [Segment.frame hsnd success (extW_not_seg a pc s.mem r)]; exact si.extVal r
    · simp only [entCount, hpe]; exact si.entBound r t
    · simp only [thrPubs, thrCons, hpe]
      rw [Segment.frame hsnd success (pt_flag_not_seg a pc s.mem d e)]; exact si.padVal d e
    · simp only [thrPubs, thrCons, hpe]; exact si.padLo d e
    · simp only [thrPubs, thrCons, hpe]; exact si.padHi d e
  | @deliver pre post o b old outstanding bound _ _ _ _ _ =>
    have hpe : ∀ x, progEmits (s.history ++ [.delivered o.owner o.transfer o.start]) x =
        progEmits s.history x := fun x => by simp [progEmits_append, progEmits]
    obtain ⟨r, pid, j, x, -, -, htr, -, -⟩ :=
      pending_classify (perThread_structural T hT P) run (o := o) (by rw [outstanding]; simp)
    rw [htr] at bound; simp only [getT, Option.some.injEq] at bound; subst bound
    have hother : ∀ q : Addr, q.region ≠ "recv_data" →
        (deliverMemory (d2Launch P (perThreadComp T hT P) reach w).cells s.toMachine o
          ⟨.delivered (cta r pid), .add, 1, .shmem .release⟩ old).cell q = s.mem.cell q := by
      intro q hq
      simp only [deliverMemory, bumpMem]
      apply foldl_put_other
      intro y hy
      have h1 := (List.of_mem_zip hy).1
      rw [htr] at h1
      simp only [getT, List.mem_map, List.mem_range] at h1
      obtain ⟨i, -, hi⟩ := h1
      intro he; rw [← he, ← hi] at hq; exact hq rfl
    refine ⟨fun r' => ?_, fun r' => ?_, fun r' t => ?_, fun d e => ?_, fun d e => ?_, fun d e => ?_⟩
    · simp only [entCount, hpe]; rw [hother _ (by simp [entW, perCta])]; exact si.entVal r'
    · simp only [extCount, thrExitCount, hpe]; rw [hother _ (by simp [extW, perCta])]; exact si.extVal r'
    · simp only [entCount, hpe]; exact si.entBound r' t
    · simp only [thrPubs, thrCons, hpe]; rw [hother _ (by simp [flag])]; exact si.padVal d e
    · simp only [thrPubs, thrCons, hpe]; exact si.padLo d e
    · simp only [thrPubs, thrCons, hpe]; exact si.padHi d e
  | @fire a h tl k final values atPC owned events =>
    have hpe_gen : ∀ xs, final.history = s.history ++ xs.map (Occurrence.issued a) →
        ∀ b, progEmits final.history b = progEmits s.history b ++ if a = b then xs else [] := by
      intro xs hh b
      rw [hh, progEmits_append]; congr 1
      by_cases hab : a = b
      · subst hab; simp only [if_true]
        induction xs with
        | nil => rfl
        | cons x xs ih => simp [progEmits, ih]
      · simp only [hab, if_false]
        induction xs with
        | nil => rfl
        | cons x xs ih => simp [progEmits, hab, ih]
    rcases pt_group_cases run atPC with
      (⟨r, rfl, rfl, rfl⟩ |
       ⟨r, rnd, -, rfl, rfl, rfl⟩ |
       ⟨r, t, rnd, -, rfl, rfl, rfl⟩ |
       ⟨r, t, rfl, rfl, rfl⟩) |
      (⟨r, t, rfl, rfl, rfl⟩ |
       ⟨r, t, rfl, rfl, rfl⟩ |
       hno)
    · -- ctaEntry by `cta r 0`
      obtain ⟨old, hread, hmem, hhist⟩ := fireGroup_addWord events
      change (s.mem.cell (entW r)).readAs .nat = some old at hread
      change final.mem = w.put s.mem (entW r) (.of .nat (old + 1)) at hmem
      have hpe := hpe_gen [_] hhist
      have hval := si.entVal r; rw [hread, Option.some.injEq] at hval
      have hent : ∀ r', entCount final.history r' = entCount s.history r' + if r' = r then 1 else 0 := by
        intro r'; unfold entCount; rw [countP_step hpe]
        by_cases hr : r' = r
        · subst hr; simp [emitE, ctaEntry]
        · simp [cta0_eq, Ne.symm hr, hr]
      have hthr : ∀ r' t', progEmits final.history (thr r' t') = progEmits s.history (thr r' t') := by
        intro r' t'; rw [hpe, if_neg (Ne.symm (thr_ne_cta r' r 0 t')), List.append_nil]
      refine ⟨fun r' => ?_, fun r' => ?_, fun r' t' => ?_, fun d e => ?_, fun d e => ?_, fun d e => ?_⟩
      · rw [hmem, hent]
        by_cases hr : r' = r
        · subst hr; rw [w.read_same, if_pos rfl, hval, MemCell.readAs_of_same]
        · rw [w.read_other _ _ _ _ (fun h => hr (entW_inj h)), if_neg hr, Nat.add_zero]; exact si.entVal r'
      · rw [hmem, w.read_other _ _ _ _ (Ne.symm (entW_ne_extW r r'))]
        unfold extCount thrExitCount; simp only [hthr]; exact si.extVal r'
      · rw [hthr, hent]; have := si.entBound r' t'; omega
      · rw [hmem, w.read_other _ _ _ _ (Ne.symm (entW_ne_flag r d e))]
        unfold thrPubs thrCons; simp only [hthr]; exact si.padVal d e
      · unfold thrPubs thrCons; simp only [hthr]; exact si.padLo d e
      · unfold thrPubs thrCons; simp only [hthr]; exact si.padHi d e
    · -- ctaExit by `cta r 0`
      obtain ⟨old, -, -, hmem, hhist⟩ := fireGroup_waitWord events
      have hpe := hpe_gen [_] hhist
      have hent : ∀ r', entCount final.history r' = entCount s.history r' := by
        intro r'; unfold entCount; rw [countP_step hpe]
        split <;> simp [emitE, ctaEntry, ctaExit]
      have hthr : ∀ r' t', progEmits final.history (thr r' t') = progEmits s.history (thr r' t') := by
        intro r' t'; rw [hpe, if_neg (Ne.symm (thr_ne_cta r' r 0 t')), List.append_nil]
      refine ⟨fun r' => ?_, fun r' => ?_, fun r' t' => ?_, fun d e => ?_, fun d e => ?_, fun d e => ?_⟩
      · rw [hmem, hent]; exact si.entVal r'
      · rw [hmem]; unfold extCount thrExitCount; simp only [hthr]; exact si.extVal r'
      · rw [hthr, hent]; exact si.entBound r' t'
      · rw [hmem]; unfold thrPubs thrCons; simp only [hthr]; exact si.padVal d e
      · unfold thrPubs thrCons; simp only [hthr]; exact si.padLo d e
      · unfold thrPubs thrCons; simp only [hthr]; exact si.padHi d e
    · -- threadEntry by `thr r t.val`
      obtain ⟨old, hread, hholds, hmem, hhist⟩ := fireGroup_waitWord events
      have hpe := hpe_gen [_] hhist
      have hcta : ∀ r', progEmits final.history (cta r' 0) = progEmits s.history (cta r' 0) := by
        intro r'; rw [hpe, if_neg (thr_ne_cta r r' 0 t.val), List.append_nil]
      have hent : ∀ r', entCount final.history r' = entCount s.history r' := fun r' => by
        unfold entCount; rw [hcta]
      have hext : ∀ r' t', thrExitCount final.history r' t' = thrExitCount s.history r' t' := by
        intro r' t'; unfold thrExitCount; rw [countP_step hpe]
        split <;> simp [emitE, threadEntry, threadExit]
      have hpub : ∀ x y, thrPubs final.history x y = thrPubs s.history x y := by
        intro x y; unfold thrPubs; rw [countP_step hpe]
        split <;> simp [emitE, threadEntry, pubS_thr]
      have hcon : ∀ x y, thrCons final.history x y = thrCons s.history x y := by
        intro x y; unfold thrCons; rw [countP_step hpe]
        split <;> simp [emitE, threadEntry, conS_thr]
      change (s.mem.cell (entW r)).readAs .nat = some old at hread
      have hval := si.entVal r; rw [hread, Option.some.injEq] at hval
      have hrnd_le : rnd ≤ entCount s.history r := by
        simp only [Cmp.holds] at hholds; omega
      have hreq_self : thrEntReq (decide (t.val < 2)) (progEmits final.history (thr r t.val)).length = rnd := by
        have hpc' := inv.cursor (thr r t.val); rw [atPC] at hpc'
        obtain ⟨pl, idx, st, hpl, hget, hh, -, -, hpref⟩ := hpc'
        rw [plan_thr r t.isLt] at hpl; cases hpl
        have hfat := flat_head_at hget
        simp only [threadPlan, flat_threadSteps_eq] at hfat hpref
        rw [← hh, ← hpref] at hfat
        have hlen : (progEmits final.history (thr r t.val)).length =
            (progEmits s.history (thr r t.val)).length + 1 := by
          rw [hpe, if_pos rfl, List.length_append, List.length_singleton]
        rw [hlen]
        exact thrEntry_at hfat
      refine ⟨fun r' => ?_, fun r' => ?_, fun r' t' => ?_, fun d e => ?_, fun d e => ?_, fun d e => ?_⟩
      · rw [hmem, hent]; exact si.entVal r'
      · rw [hmem]; unfold extCount; rw [sum_finRange_congr T _ _ (fun t' => hext r' t'.val)]
        exact si.extVal r'
      · rw [hent]
        by_cases hrt : r' = r ∧ t' = t
        · obtain ⟨rfl, rfl⟩ := hrt; rw [hreq_self]; exact hrnd_le
        · have hne : thr r t.val ≠ thr r' t'.val := fun h => by
            obtain ⟨h1, h2⟩ := thr_inj.mp h; exact hrt ⟨h1.symm, Fin.ext h2.symm⟩
          rw [hpe, if_neg hne, List.append_nil]; exact si.entBound r' t'
      · rw [hmem, hpub, hcon]; exact si.padVal d e
      · rw [hpub, hcon]; exact si.padLo d e
      · rw [hpub, hcon]; exact si.padHi d e
    · -- threadExit by `thr r t.val`
      obtain ⟨old, hread, hmem, hhist⟩ := fireGroup_addWord events
      change final.mem = w.put s.mem (extW r) (.of .nat (old + 1)) at hmem
      have hpe := hpe_gen [_] hhist
      have hcta : ∀ r', progEmits final.history (cta r' 0) = progEmits s.history (cta r' 0) := by
        intro r'; rw [hpe, if_neg (thr_ne_cta r r' 0 t.val), List.append_nil]
      have hent : ∀ r', entCount final.history r' = entCount s.history r' := fun r' => by
        unfold entCount; rw [hcta]
      change (s.mem.cell (extW r)).readAs .nat = some old at hread
      have hval := si.extVal r; rw [hread, Option.some.injEq] at hval
      have hext : ∀ r', extCount T final.history r' = extCount T s.history r' + if r' = r then 1 else 0 := by
        intro r'
        by_cases hr : r' = r
        · subst hr; rw [if_pos rfl]; unfold extCount
          apply sum_finRange_inc T _ _ t
          · unfold thrExitCount; rw [countP_step hpe, if_pos rfl]; simp [emitE, threadExit]
          · intro t' hne; unfold thrExitCount
            rw [hpe, if_neg (fun h => hne (Fin.ext (thr_inj.mp h).2.symm)), List.append_nil]
        · rw [if_neg hr, Nat.add_zero]; unfold extCount
          apply sum_finRange_congr; intro t'; unfold thrExitCount
          rw [hpe, if_neg (fun h => hr (thr_inj.mp h).1.symm), List.append_nil]
      have hpub : ∀ x y, thrPubs final.history x y = thrPubs s.history x y := by
        intro x y; unfold thrPubs; rw [countP_step hpe]
        split <;> simp [emitE, pubS_thr]
      have hcon : ∀ x y, thrCons final.history x y = thrCons s.history x y := by
        intro x y; unfold thrCons; rw [countP_step hpe]
        split <;> simp [emitE, conS_thr]
      have hreq_self : thrEntReq (decide (t.val < 2)) (progEmits final.history (thr r t.val)).length =
          thrEntReq (decide (t.val < 2)) (progEmits s.history (thr r t.val)).length := by
        have hp1 := pt_pe_thr_prefix run r t.isLt s.history.length
        rw [List.take_length, List.prefix_iff_eq_take] at hp1
        have hp2 := pt_pe_thr_prefix (run_snoc run (.fire atPC owned events)) r t.isLt final.history.length
        rw [List.take_length, List.prefix_iff_eq_take] at hp2
        have hlen : (progEmits final.history (thr r t.val)).length =
            (progEmits s.history (thr r t.val)).length +
              ([emitE (thr r t.val) (threadExit perCta (cta0Cta r))] : List Emission).length := by
          rw [hpe, if_pos rfl, List.length_append]; rfl
        rw [hlen]
        apply thrEntReq_step_nonEntry (xs := [emitE (thr r t.val) (threadExit perCta (cta0Cta r))])
        · rw [← hlen, ← hp2, hpe, if_pos rfl, ← hp1]; rfl
        · intro x hx rnd; simp only [List.mem_singleton] at hx; subst hx
          simp [emitE, threadExit, threadEntry]
      refine ⟨fun r' => ?_, fun r' => ?_, fun r' t' => ?_, fun d e => ?_, fun d e => ?_, fun d e => ?_⟩
      · rw [hmem, w.read_other _ _ _ _ (entW_ne_extW r' r), hent]; exact si.entVal r'
      · rw [hmem, hext]
        by_cases hr : r' = r
        · subst hr; rw [w.read_same, if_pos rfl, hval, MemCell.readAs_of_same]
        · rw [w.read_other _ _ _ _ (fun h => hr (extW_inj h)), if_neg hr, Nat.add_zero]; exact si.extVal r'
      · rw [hent]
        by_cases hrt : r' = r ∧ t' = t
        · obtain ⟨hr', ht'⟩ := hrt; subst hr'; subst ht'; rw [hreq_self]; exact si.entBound r' t'
        · have hne : thr r t.val ≠ thr r' t'.val := fun h => by
            obtain ⟨h1, h2⟩ := thr_inj.mp h; exact hrt ⟨h1.symm, Fin.ext h2.symm⟩
          rw [hpe, if_neg hne, List.append_nil]; exact si.entBound r' t'
      · rw [hmem, w.read_other _ _ _ _ (Ne.symm (extW_ne_flag r d e)), hpub, hcon]; exact si.padVal d e
      · rw [hpub, hcon]; exact si.padLo d e
      · rw [hpub, hcon]; exact si.padHi d e
    · -- pub CAS by `thr r t.val`
      obtain ⟨hread, hmem, hhist⟩ := fireGroup_cas events
      rw [show (d2Launch P (perThreadComp T hT P) reach w).cells = w from rfl] at hmem
      have hpe := hpe_gen [pubE_thr r t, pubS_thr r t] hhist
      have hcta : ∀ r', progEmits final.history (cta r' 0) = progEmits s.history (cta r' 0) := by
        intro r'; rw [hpe, if_neg (thr_ne_cta r r' 0 t.val), List.append_nil]
      have hent : ∀ r', entCount final.history r' = entCount s.history r' := fun r' => by
        unfold entCount; rw [hcta]
      have hext : ∀ r' t', thrExitCount final.history r' t' = thrExitCount s.history r' t' := by
        intro r' t'; unfold thrExitCount; rw [countP_step hpe]
        split <;> simp [emitE, threadExit, pubE_thr, pubS_thr]
      have hpub : ∀ x y, thrPubs final.history x y = thrPubs s.history x y + if x = r ∧ y = t then 1 else 0 := by
        intro x y; unfold thrPubs; rw [countP_step hpe]
        by_cases hxy : x = r ∧ y = t
        · obtain ⟨rfl, rfl⟩ := hxy; simp [pubE_thr, pubS_thr, emitE]
        · have hne : thr r t.val ≠ thr x y.val := fun h => by
            obtain ⟨h1, h2⟩ := thr_inj.mp h; exact hxy ⟨h1.symm, Fin.ext h2.symm⟩
          simp [hne, hxy]
      have hcon : ∀ x y, thrCons final.history x y = thrCons s.history x y := by
        intro x y; unfold thrCons; rw [countP_step hpe]
        split <;> simp [pubE_thr, pubS_thr, conS_thr, emitE]
      have h0 := si.padVal t r; rw [hread, Option.some.injEq] at h0
      have heq : thrPubs s.history r t = thrCons s.history t r := by have := si.padLo t r; omega
      have hreq_self : thrEntReq (decide (t.val < 2)) (progEmits final.history (thr r t.val)).length =
          thrEntReq (decide (t.val < 2)) (progEmits s.history (thr r t.val)).length := by
        have htT : t.val < T := lt_of_lt_of_le t.isLt hT
        have hp1 := pt_pe_thr_prefix run r htT s.history.length
        rw [List.take_length, List.prefix_iff_eq_take] at hp1
        have hp2 := pt_pe_thr_prefix (run_snoc run (.fire atPC owned events)) r htT final.history.length
        rw [List.take_length, List.prefix_iff_eq_take] at hp2
        have hlen : (progEmits final.history (thr r t.val)).length =
            (progEmits s.history (thr r t.val)).length + ([pubE_thr r t, pubS_thr r t] : List Emission).length := by
          rw [hpe, if_pos rfl, List.length_append]
        rw [hlen]
        apply thrEntReq_step_nonEntry (xs := [pubE_thr r t, pubS_thr r t])
        · rw [← hlen, ← hp2, hpe, if_pos rfl, ← hp1]
        · intro x hx rnd
          simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
          rcases hx with rfl | rfl <;> simp [pubE_thr, pubS_thr, emitE, threadEntry]
      refine ⟨fun r' => ?_, fun r' => ?_, fun r' t' => ?_, fun d e => ?_, fun d e => ?_, fun d e => ?_⟩
      · rw [hmem, w.read_other _ _ _ _ (entW_ne_flag r' t r), hent]; exact si.entVal r'
      · rw [hmem, w.read_other _ _ _ _ (extW_ne_flag r' t r)]
        unfold extCount; rw [sum_finRange_congr T _ _ (fun t' => hext r' t'.val)]; exact si.extVal r'
      · rw [hent]
        by_cases hrt : r' = r ∧ t'.val = t.val
        · obtain ⟨hr', htv⟩ := hrt; subst hr'
          have hteq : t' = ⟨t.val, lt_of_lt_of_le t.isLt hT⟩ := Fin.ext htv
          subst hteq; exact hreq_self.symm ▸ si.entBound r' ⟨t.val, lt_of_lt_of_le t.isLt hT⟩
        · have hne : thr r t.val ≠ thr r' t'.val := fun h => by
            obtain ⟨h1, h2⟩ := thr_inj.mp h; exact hrt ⟨h1.symm, h2.symm⟩
          rw [hpe, if_neg hne, List.append_nil]; exact si.entBound r' t'
      · simp only [hpub, hcon, hmem]
        by_cases hde : e = r ∧ d = t
        · obtain ⟨rfl, rfl⟩ := hde
          rw [w.read_same, if_pos ⟨rfl, rfl⟩, heq, Nat.add_sub_cancel_left, MemCell.readAs_of_same]
        · rw [w.read_other _ _ _ _ (flag_ne (fun ⟨a, b⟩ => hde ⟨b, a⟩)), if_neg hde]; exact si.padVal d e
      · simp only [hpub, hcon]; have := si.padLo d e; split <;> omega
      · simp only [hpub, hcon]; have := si.padHi d e
        split
        · rename_i hde; obtain ⟨rfl, rfl⟩ := hde; omega
        · omega
    · -- con CAS by `thr r t.val`
      obtain ⟨hread, hmem, hhist⟩ := fireGroup_cas events
      rw [show (d2Launch P (perThreadComp T hT P) reach w).cells = w from rfl] at hmem
      have hpe := hpe_gen [conE_thr r t, conS_thr r t] hhist
      have hcta : ∀ r', progEmits final.history (cta r' 0) = progEmits s.history (cta r' 0) := by
        intro r'; rw [hpe, if_neg (thr_ne_cta r r' 0 t.val), List.append_nil]
      have hent : ∀ r', entCount final.history r' = entCount s.history r' := fun r' => by
        unfold entCount; rw [hcta]
      have hext : ∀ r' t', thrExitCount final.history r' t' = thrExitCount s.history r' t' := by
        intro r' t'; unfold thrExitCount; rw [countP_step hpe]
        split <;> simp [emitE, threadExit, conE_thr, conS_thr]
      have hcon : ∀ x y, thrCons final.history x y = thrCons s.history x y + if x = r ∧ y = t then 1 else 0 := by
        intro x y; unfold thrCons; rw [countP_step hpe]
        by_cases hxy : x = r ∧ y = t
        · obtain ⟨rfl, rfl⟩ := hxy; simp [conE_thr, conS_thr, emitE]
        · have hne : thr r t.val ≠ thr x y.val := fun h => by
            obtain ⟨h1, h2⟩ := thr_inj.mp h; exact hxy ⟨h1.symm, Fin.ext h2.symm⟩
          simp [hne, hxy]
      have hpub : ∀ x y, thrPubs final.history x y = thrPubs s.history x y := by
        intro x y; unfold thrPubs; rw [countP_step hpe]
        split <;> simp [conE_thr, conS_thr, pubS_thr, emitE]
      have h0 := si.padVal r t; rw [hread, Option.some.injEq] at h0
      have heq : thrPubs s.history t r = thrCons s.history r t + 1 := by have := si.padLo r t; omega
      have hreq_self : thrEntReq (decide (t.val < 2)) (progEmits final.history (thr r t.val)).length =
          thrEntReq (decide (t.val < 2)) (progEmits s.history (thr r t.val)).length := by
        have htT : t.val < T := lt_of_lt_of_le t.isLt hT
        have hp1 := pt_pe_thr_prefix run r htT s.history.length
        rw [List.take_length, List.prefix_iff_eq_take] at hp1
        have hp2 := pt_pe_thr_prefix (run_snoc run (.fire atPC owned events)) r htT final.history.length
        rw [List.take_length, List.prefix_iff_eq_take] at hp2
        have hlen : (progEmits final.history (thr r t.val)).length =
            (progEmits s.history (thr r t.val)).length + ([conE_thr r t, conS_thr r t] : List Emission).length := by
          rw [hpe, if_pos rfl, List.length_append]
        rw [hlen]
        apply thrEntReq_step_nonEntry (xs := [conE_thr r t, conS_thr r t])
        · rw [← hlen, ← hp2, hpe, if_pos rfl, ← hp1]
        · intro x hx rnd
          simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
          rcases hx with rfl | rfl <;> simp [conE_thr, conS_thr, emitE, threadEntry]
      refine ⟨fun r' => ?_, fun r' => ?_, fun r' t' => ?_, fun d e => ?_, fun d e => ?_, fun d e => ?_⟩
      · rw [hmem, w.read_other _ _ _ _ (entW_ne_flag r' r t), hent]; exact si.entVal r'
      · rw [hmem, w.read_other _ _ _ _ (extW_ne_flag r' r t)]
        unfold extCount; rw [sum_finRange_congr T _ _ (fun t' => hext r' t'.val)]; exact si.extVal r'
      · rw [hent]
        by_cases hrt : r' = r ∧ t'.val = t.val
        · obtain ⟨hr', htv⟩ := hrt; subst hr'
          have hteq : t' = ⟨t.val, lt_of_lt_of_le t.isLt hT⟩ := Fin.ext htv
          subst hteq; exact hreq_self.symm ▸ si.entBound r' ⟨t.val, lt_of_lt_of_le t.isLt hT⟩
        · have hne : thr r t.val ≠ thr r' t'.val := fun h => by
            obtain ⟨h1, h2⟩ := thr_inj.mp h; exact hrt ⟨h1.symm, h2.symm⟩
          rw [hpe, if_neg hne, List.append_nil]; exact si.entBound r' t'
      · simp only [hpub, hcon, hmem]
        by_cases hde : d = r ∧ e = t
        · obtain ⟨rfl, rfl⟩ := hde
          rw [w.read_same, if_pos ⟨rfl, rfl⟩, heq, Nat.sub_self, MemCell.readAs_of_same]
        · rw [w.read_other _ _ _ _ (flag_ne hde), if_neg hde]; exact si.padVal d e
      · simp only [hpub, hcon]; have := si.padLo d e
        split
        · rename_i hde; obtain ⟨rfl, rfl⟩ := hde; omega
        · omega
      · simp only [hpub, hcon]; have := si.padHi d e; split <;> omega
    · -- NoPad group (ctaBarBump, ctaBarWait, or fixed-part group)
      obtain ⟨hmem, hhist⟩ := fireGroup_noPad events hno
      have hpe := hpe_gen (h :: tl) hhist
      have hent : ∀ r', entCount final.history r' = entCount s.history r' := fun r' => by
        unfold entCount; rw [countP_step hpe]; split
        · simp only [Nat.add_eq_left, List.countP_eq_zero, decide_eq_true_eq]
          intro z hz he; subst he; exact (hno _ hz).1 _ rfl _ rfl
        · rfl
      have hext : ∀ r' t', thrExitCount final.history r' t' = thrExitCount s.history r' t' := fun r' t' => by
        unfold thrExitCount; rw [countP_step hpe]; split
        · simp only [Nat.add_eq_left, List.countP_eq_zero, decide_eq_true_eq]
          intro z hz he; subst he; exact (hno _ hz).1 _ rfl _ rfl
        · rfl
      have hpub : ∀ x y, thrPubs final.history x y = thrPubs s.history x y := fun x y => by
        unfold thrPubs; rw [countP_step hpe]; split
        · simp only [Nat.add_eq_left, List.countP_eq_zero, decide_eq_true_eq]
          intro z hz he; subst he; exact (hno _ hz).1 _ rfl _ rfl
        · rfl
      have hcon : ∀ x y, thrCons final.history x y = thrCons s.history x y := fun x y => by
        unfold thrCons; rw [countP_step hpe]; split
        · simp only [Nat.add_eq_left, List.countP_eq_zero, decide_eq_true_eq]
          intro z hz he; subst he; exact (hno _ hz).1 _ rfl _ rfl
        · rfl
      refine ⟨fun r' => ?_, fun r' => ?_, fun r' t' => ?_, fun d e => ?_, fun d e => ?_, fun d e => ?_⟩
      · rw [hmem, hent]; exact si.entVal r'
      · rw [hmem]; unfold extCount; rw [sum_finRange_congr T _ _ (fun t' => hext r' t'.val)]
        exact si.extVal r'
      · rw [hent]
        by_cases ha : a = thr r' t'.val
        · subst ha
          have hp1 := pt_pe_thr_prefix run r' t'.isLt s.history.length
          rw [List.take_length, List.prefix_iff_eq_take] at hp1
          have hp2 := pt_pe_thr_prefix (run_snoc run (.fire atPC owned events)) r' t'.isLt final.history.length
          rw [List.take_length, List.prefix_iff_eq_take] at hp2
          have hlen : (progEmits final.history (thr r' t'.val)).length =
              (progEmits s.history (thr r' t'.val)).length + (h :: tl).length := by
            rw [hpe, if_pos rfl, List.length_append]
          rw [hlen, thrEntReq_step_nonEntry (xs := h :: tl)
            (by rw [← hlen, ← hp2, hpe, if_pos rfl, ← hp1])
            (fun x hx rnd he => (hno x hx).2.2 (entW r') .ge rnd (.atomic .gpu .acquire) (by rw [he]; rfl))]
          exact si.entBound r' t'
        · rw [hpe, if_neg ha, List.append_nil]; exact si.entBound r' t'
      · rw [hmem, hpub, hcon]; exact si.padVal d e
      · rw [hpub, hcon]; exact si.padLo d e
      · rw [hpub, hcon]; exact si.padHi d e

theorem stateInv_run {init : DistState} (hpre : D2Pre P init) {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f) :
    StateInv T f.mem f.history := by
  have go : ∀ {s u : Config Nat} {cs}, Run (d2Launch P (perThreadComp T hT P) reach w) s cs u →
      ∀ {sched0}, Run (d2Launch P (perThreadComp T hT P) reach w)
        ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched0 s →
      StateInv T s.mem s.history → StateInv T u.mem u.history := by
    intro s u cs r
    induction r with
    | nil => exact fun _ h => h
    | cons first _ ih => exact fun r0 h => ih (run_snoc r0 first) (stateInv_step r0 h first)
  refine go run (.nil _) ⟨fun r => ?_, fun r => ?_, fun r t => ?_, fun d s => ?_, fun d s => ?_, fun d s => ?_⟩
  · simp only [Launch.initial, entCount, progEmits, List.filterMap_nil, List.countP_nil]
    exact hpre.2.2 r 0
  · simp only [Launch.initial, extCount, thrExitCount, progEmits, List.filterMap_nil, List.countP_nil]
    have h0 : ((List.finRange T).map (fun _ : Fin T => (0 : Nat))).sum = 0 := by
      clear * -; induction List.finRange T <;> simp_all
    rw [h0]; exact hpre.2.2 r 1
  · simp [Launch.initial, entCount, thrEntReq, progEmits]
  · simp only [Launch.initial, thrPubs, thrCons, progEmits, List.filterMap_nil, List.countP_nil, Nat.sub_self]
    exact hpre.2.1 d s.val
  · simp [Launch.initial, thrPubs, thrCons, progEmits]
  · simp [Launch.initial, thrPubs, thrCons, progEmits]

end stateInv

/-! ## 4. History invariant (`HistInv`) and pigeonhole join -/

/-- Pigeonhole on `List.sum`: if every element is `≤ k` and their sum is `≥ L.length * k`, then
every element equals `k`. -/
theorem eq_of_sum_ge_mul {L : List Nat} {k : Nat} (hle : ∀ x ∈ L, x ≤ k)
    (hge : k * L.length ≤ L.sum) : ∀ x ∈ L, x = k := by
  have hsum_le : ∀ M : List Nat, (∀ x ∈ M, x ≤ k) → M.sum ≤ k * M.length := by
    intro M; induction M with
    | nil => intro; simp
    | cons y ys ih =>
      intro hy; have hy0 := hy y (List.mem_cons_self ..)
      have := ih (fun z hz => hy z (List.mem_cons_of_mem _ hz))
      simp only [List.sum_cons, List.length_cons, Nat.mul_succ]; omega
  induction L with
  | nil => intro _ h; cases h
  | cons a xs ih =>
    have ha : a ≤ k := hle a (List.mem_cons_self ..)
    have hxs : ∀ x ∈ xs, x ≤ k := fun x hx => hle x (List.mem_cons_of_mem _ hx)
    have hxs_sum := hsum_le xs hxs
    simp only [List.sum_cons, List.length_cons, Nat.mul_succ] at hge
    intro x hx
    rcases List.mem_cons.mp hx with rfl | hx'
    · omega
    · exact ih hxs (by omega) x hx'

/-- History facts recorded at every firing point of a per-thread run. -/
structure PTHistInv (T : Nat) (h : History) : Prop where
  conFire : ∀ i (d s : Fin 2), h[i]? = some (.issued (thr d s.val) (conE_thr d s)) →
    thrPubs (h.take i) s d = thrCons (h.take i) d s + 1
  pubDone : ∀ i (d s : Fin 2), h[i]? = some (.issued (thr s d.val) (pubS_thr s d)) →
    thrPubs (h.take (i + 1)) s d = thrCons (h.take (i + 1)) d s + 1
  ctaExitFire : ∀ i (r : Fin 2) (rnd : Nat),
    h[i]? = some (.issued (cta r 0) (emitE (cta r 0) (ctaExit perCta (cta0Cta r) rnd T))) →
    rnd * T ≤ extCount T (h.take i) r ∧
    ∀ t : Fin T, thrExitCount (h.take i) r t.val ≤ entCount (h.take i) r
  thrEntryFire : ∀ i (r : Fin 2) (t : Fin T) (rnd : Nat),
    h[i]? = some (.issued (thr r t.val) (emitE (thr r t.val) (threadEntry perCta (cta0Cta r) rnd))) →
    rnd ≤ entCount (h.take i) r

section histInv
variable {T : Nat} {hT : 2 ≤ T} {P : Params} {reach : ShmemReach} {w : CellWrites}

theorem ptHistInv_step {init : DistState} {sched : Schedule} {s u : Config Nat} {c : Choice}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched s)
    (si : StateInv T s.mem s.history) (hi : PTHistInv T s.history)
    (mv : step (d2Launch P (perThreadComp T hT P) reach w) s c u) :
    PTHistInv T u.history := by
  have su := stateInv_step run si mv
  have hbound : ∀ r : Fin 2, ∀ t : Fin T, thrExitCount s.history r t.val ≤ entCount s.history r := by
    intro r t
    rw [thrExitCount_eq run r t.isLt]
    exact le_trans (thrExitF_le_entReq _ _) (si.entBound r t)
  cases mv with
  | segment =>
    refine ⟨fun i d e he => ?_, fun i d e he => ?_, fun i r rnd he => ?_, fun i r t rnd he => ?_⟩
    · rcases hist_ext he with ⟨h1, h2, -⟩ | ⟨k, rfl, hk⟩
      · rw [h2]; exact hi.conFire i d e h1
      · cases k <;> simp at hk
    · rcases hist_ext he with ⟨h1, -, h3⟩ | ⟨k, rfl, hk⟩
      · rw [h3]; exact hi.pubDone i d e h1
      · cases k <;> simp at hk
    · rcases hist_ext he with ⟨h1, h2, -⟩ | ⟨k, rfl, hk⟩
      · rw [h2]; exact hi.ctaExitFire i r rnd h1
      · cases k <;> simp at hk
    · rcases hist_ext he with ⟨h1, h2, -⟩ | ⟨k, rfl, hk⟩
      · rw [h2]; exact hi.thrEntryFire i r t rnd h1
      · cases k <;> simp at hk
  | deliver =>
    refine ⟨fun i d e he => ?_, fun i d e he => ?_, fun i r rnd he => ?_, fun i r t rnd he => ?_⟩
    · rcases hist_ext he with ⟨h1, h2, -⟩ | ⟨k, rfl, hk⟩
      · rw [h2]; exact hi.conFire i d e h1
      · cases k <;> simp at hk
    · rcases hist_ext he with ⟨h1, -, h3⟩ | ⟨k, rfl, hk⟩
      · rw [h3]; exact hi.pubDone i d e h1
      · cases k <;> simp at hk
    · rcases hist_ext he with ⟨h1, h2, -⟩ | ⟨k, rfl, hk⟩
      · rw [h2]; exact hi.ctaExitFire i r rnd h1
      · cases k <;> simp at hk
    · rcases hist_ext he with ⟨h1, h2, -⟩ | ⟨k, rfl, hk⟩
      · rw [h2]; exact hi.thrEntryFire i r t rnd h1
      · cases k <;> simp at hk
  | @fire a h tl k final values atPC owned events =>
    rcases pt_group_cases run atPC with
      (⟨r0, rfl, rfl, rfl⟩ |
       ⟨r0, rnd0, -, rfl, rfl, rfl⟩ |
       ⟨r0, t0, rnd0, -, rfl, rfl, rfl⟩ |
       ⟨r0, t0, rfl, rfl, rfl⟩) |
      (⟨r0, t0, rfl, rfl, rfl⟩ |
       ⟨r0, t0, rfl, rfl, rfl⟩ |
       hno)
    · -- ctaEntry
      obtain ⟨-, -, -, hhist⟩ := fireGroup_addWord events
      refine ⟨fun i d e he => ?_, fun i d e he => ?_, fun i r rnd he => ?_, fun i r t rnd he => ?_⟩
      all_goals (
        simp only [hhist] at he ⊢
        rcases hist_ext he with ⟨h1, h2, h3⟩ | ⟨j, rfl, hj⟩
        · first | (rw [h2]; exact hi.conFire i d e h1)
                | (rw [h3]; exact hi.pubDone i d e h1)
                | (rw [h2]; exact hi.ctaExitFire i r rnd h1)
                | (rw [h2]; exact hi.thrEntryFire i r t rnd h1)
        · obtain ⟨hj1, hj2⟩ := List.getElem?_eq_some_iff.mp hj
          simp only [List.length_singleton] at hj1
          obtain rfl : j = 0 := by omega
          simp [emitE, ctaEntry, ctaExit, threadEntry, conE_thr, pubS_thr, thr_ne_cta] at hj2)
    · -- ctaExit
      obtain ⟨old, hread, hholds, -, hhist⟩ := fireGroup_waitWord events
      change (s.mem.cell (extW r0)).readAs .nat = some old at hread
      have hval := si.extVal r0; rw [hread, Option.some.injEq] at hval
      refine ⟨fun i d e he => ?_, fun i d e he => ?_, fun i r rnd he => ?_, fun i r t rnd he => ?_⟩
      · simp only [hhist] at he ⊢
        rcases hist_ext he with ⟨h1, h2, -⟩ | ⟨j, rfl, hj⟩
        · rw [h2]; exact hi.conFire i d e h1
        · obtain ⟨hj1, hj2⟩ := List.getElem?_eq_some_iff.mp hj
          simp only [List.length_singleton] at hj1; obtain rfl : j = 0 := by omega
          simp [emitE, ctaExit, conE_thr, thr_ne_cta] at hj2
      · simp only [hhist] at he ⊢
        rcases hist_ext he with ⟨h1, -, h3⟩ | ⟨j, rfl, hj⟩
        · rw [h3]; exact hi.pubDone i d e h1
        · obtain ⟨hj1, hj2⟩ := List.getElem?_eq_some_iff.mp hj
          simp only [List.length_singleton] at hj1; obtain rfl : j = 0 := by omega
          simp [emitE, ctaExit, pubS_thr, thr_ne_cta] at hj2
      · simp only [hhist] at he ⊢
        rcases hist_ext he with ⟨h1, h2, -⟩ | ⟨j, rfl, hj⟩
        · rw [h2]; exact hi.ctaExitFire i r rnd h1
        · obtain ⟨hj1, hj2⟩ := List.getElem?_eq_some_iff.mp hj
          simp only [List.length_singleton] at hj1; obtain rfl : j = 0 := by omega
          simp only [List.getElem_cons_zero, Occurrence.issued.injEq, cta0_eq, emitE,
            Emission.mk.injEq, ctaExit, Event.wait.injEq] at hj2
          obtain ⟨hr, -, ⟨-, -, hmul, -⟩, -⟩ := hj2; subst hr
          have hTpos : 0 < T := by omega
          have hrnd : rnd = rnd0 := Nat.eq_of_mul_eq_mul_right hTpos hmul.symm
          subst hrnd
          rw [Nat.add_zero, List.take_left' rfl]
          simp only [Cmp.holds] at hholds
          exact ⟨by omega, hbound r0⟩
      · simp only [hhist] at he ⊢
        rcases hist_ext he with ⟨h1, h2, -⟩ | ⟨j, rfl, hj⟩
        · rw [h2]; exact hi.thrEntryFire i r t rnd h1
        · obtain ⟨hj1, hj2⟩ := List.getElem?_eq_some_iff.mp hj
          simp only [List.length_singleton] at hj1; obtain rfl : j = 0 := by omega
          simp only [List.getElem_cons_zero, Occurrence.issued.injEq] at hj2
          exact absurd hj2.1 (Ne.symm (thr_ne_cta r r0 0 t.val))
    · -- threadEntry
      obtain ⟨old, hread, hholds, -, hhist⟩ := fireGroup_waitWord events
      change (s.mem.cell (entW r0)).readAs .nat = some old at hread
      have hval := si.entVal r0; rw [hread, Option.some.injEq] at hval
      refine ⟨fun i d e he => ?_, fun i d e he => ?_, fun i r rnd he => ?_, fun i r t rnd he => ?_⟩
      · simp only [hhist] at he ⊢
        rcases hist_ext he with ⟨h1, h2, -⟩ | ⟨j, rfl, hj⟩
        · rw [h2]; exact hi.conFire i d e h1
        · obtain ⟨hj1, hj2⟩ := List.getElem?_eq_some_iff.mp hj
          simp only [List.length_singleton] at hj1; obtain rfl : j = 0 := by omega
          simp [emitE, threadEntry, conE_thr] at hj2
      · simp only [hhist] at he ⊢
        rcases hist_ext he with ⟨h1, -, h3⟩ | ⟨j, rfl, hj⟩
        · rw [h3]; exact hi.pubDone i d e h1
        · obtain ⟨hj1, hj2⟩ := List.getElem?_eq_some_iff.mp hj
          simp only [List.length_singleton] at hj1; obtain rfl : j = 0 := by omega
          simp [emitE, threadEntry, pubS_thr] at hj2
      · simp only [hhist] at he ⊢
        rcases hist_ext he with ⟨h1, h2, -⟩ | ⟨j, rfl, hj⟩
        · rw [h2]; exact hi.ctaExitFire i r rnd h1
        · obtain ⟨hj1, hj2⟩ := List.getElem?_eq_some_iff.mp hj
          simp only [List.length_singleton] at hj1; obtain rfl : j = 0 := by omega
          simp [emitE, threadEntry, ctaExit, (thr_ne_cta r0 r 0 t0.val)] at hj2
      · simp only [hhist] at he ⊢
        rcases hist_ext he with ⟨h1, h2, -⟩ | ⟨j, rfl, hj⟩
        · rw [h2]; exact hi.thrEntryFire i r t rnd h1
        · obtain ⟨hj1, hj2⟩ := List.getElem?_eq_some_iff.mp hj
          simp only [List.length_singleton] at hj1; obtain rfl : j = 0 := by omega
          simp only [List.getElem_cons_zero, Occurrence.issued.injEq, thr_inj, emitE,
            Emission.mk.injEq, threadEntry, Event.wait.injEq] at hj2
          obtain ⟨⟨hr, -⟩, -, ⟨-, -, hrnd, -⟩, -⟩ := hj2
          subst hr; subst hrnd
          rw [Nat.add_zero, List.take_left' rfl]
          simp only [Cmp.holds] at hholds; omega
    · -- threadExit
      obtain ⟨-, -, -, hhist⟩ := fireGroup_addWord events
      refine ⟨fun i d e he => ?_, fun i d e he => ?_, fun i r rnd he => ?_, fun i r t rnd he => ?_⟩
      all_goals (
        simp only [hhist] at he ⊢
        rcases hist_ext he with ⟨h1, h2, h3⟩ | ⟨j, rfl, hj⟩
        · first | (rw [h2]; exact hi.conFire i d e h1)
                | (rw [h3]; exact hi.pubDone i d e h1)
                | (rw [h2]; exact hi.ctaExitFire i r rnd h1)
                | (rw [h2]; exact hi.thrEntryFire i r t rnd h1)
        · obtain ⟨hj1, hj2⟩ := List.getElem?_eq_some_iff.mp hj
          simp only [List.length_singleton] at hj1; obtain rfl : j = 0 := by omega
          simp [emitE, threadExit, threadEntry, ctaExit, conE_thr, pubS_thr, thr_ne_cta] at hj2)
    · -- pub CAS
      obtain ⟨-, hmem, hhist⟩ := fireGroup_cas events
      rw [show (d2Launch P (perThreadComp T hT P) reach w).cells = w from rfl] at hmem
      refine ⟨fun i d e he => ?_, fun i d e he => ?_, fun i r rnd he => ?_, fun i r t rnd he => ?_⟩
      · simp only [hhist] at he ⊢
        rcases hist_ext he with ⟨h1, h2, -⟩ | ⟨j, rfl, hj⟩
        · rw [h2]; exact hi.conFire i d e h1
        · obtain ⟨hj1, hj2⟩ := List.getElem?_eq_some_iff.mp hj
          simp only [List.length_cons, List.length_nil] at hj1
          interval_cases j <;> simp [pubE_thr, pubS_thr, conE_thr, emitE] at hj2
      · simp only [hhist] at he ⊢
        rcases hist_ext he with ⟨h1, -, h3⟩ | ⟨j, rfl, hj⟩
        · rw [h3]; exact hi.pubDone i d e h1
        · obtain ⟨hj1, hj2⟩ := List.getElem?_eq_some_iff.mp hj
          simp only [List.length_cons, List.length_nil] at hj1
          interval_cases j
          · simp [pubE_thr, pubS_thr, emitE] at hj2
          · simp only [List.getElem_cons_succ, List.getElem_cons_zero, Occurrence.issued.injEq] at hj2
            obtain ⟨h1, h2⟩ := pubS_thr_eq.mp hj2.2
            subst h1; subst h2
            rw [← hhist, show s.history.length + 1 + 1 = final.history.length by rw [hhist]; simp,
              List.take_length]
            have hv := su.padVal t0 r0
            rw [hmem, w.read_same, MemCell.readAs_of_same, Option.some.injEq] at hv
            rw [Nat.add_comm]; exact (Nat.sub_eq_iff_eq_add (su.padLo t0 r0)).mp hv.symm
      · simp only [hhist] at he ⊢
        rcases hist_ext he with ⟨h1, h2, -⟩ | ⟨j, rfl, hj⟩
        · rw [h2]; exact hi.ctaExitFire i r rnd h1
        · obtain ⟨hj1, hj2⟩ := List.getElem?_eq_some_iff.mp hj
          simp only [List.length_cons, List.length_nil] at hj1
          interval_cases j <;> simp [pubE_thr, pubS_thr, ctaExit, emitE, thr_ne_cta] at hj2
      · simp only [hhist] at he ⊢
        rcases hist_ext he with ⟨h1, h2, -⟩ | ⟨j, rfl, hj⟩
        · rw [h2]; exact hi.thrEntryFire i r t rnd h1
        · obtain ⟨hj1, hj2⟩ := List.getElem?_eq_some_iff.mp hj
          simp only [List.length_cons, List.length_nil] at hj1
          interval_cases j <;> simp [pubE_thr, pubS_thr, threadEntry, emitE, flag, entW, perCta] at hj2
    · -- con CAS
      obtain ⟨hread, -, hhist⟩ := fireGroup_cas events
      refine ⟨fun i d e he => ?_, fun i d e he => ?_, fun i r rnd he => ?_, fun i r t rnd he => ?_⟩
      · simp only [hhist] at he ⊢
        rcases hist_ext he with ⟨h1, h2, -⟩ | ⟨j, rfl, hj⟩
        · rw [h2]; exact hi.conFire i d e h1
        · obtain ⟨hj1, hj2⟩ := List.getElem?_eq_some_iff.mp hj
          simp only [List.length_cons, List.length_nil] at hj1
          interval_cases j
          · simp only [List.getElem_cons_zero, Occurrence.issued.injEq] at hj2
            obtain ⟨h1, h2⟩ := conE_thr_eq.mp hj2.2
            subst h1; subst h2
            rw [Nat.add_zero, List.take_left' rfl]
            have hv := si.padVal r0 t0
            rw [hread, Option.some.injEq] at hv
            rw [Nat.add_comm]; exact (Nat.sub_eq_iff_eq_add (si.padLo r0 t0)).mp hv.symm
          · simp [conE_thr, conS_thr, emitE] at hj2
      · simp only [hhist] at he ⊢
        rcases hist_ext he with ⟨h1, -, h3⟩ | ⟨j, rfl, hj⟩
        · rw [h3]; exact hi.pubDone i d e h1
        · obtain ⟨hj1, hj2⟩ := List.getElem?_eq_some_iff.mp hj
          simp only [List.length_cons, List.length_nil] at hj1
          interval_cases j <;> simp [conE_thr, conS_thr, pubS_thr, emitE] at hj2
      · simp only [hhist] at he ⊢
        rcases hist_ext he with ⟨h1, h2, -⟩ | ⟨j, rfl, hj⟩
        · rw [h2]; exact hi.ctaExitFire i r rnd h1
        · obtain ⟨hj1, hj2⟩ := List.getElem?_eq_some_iff.mp hj
          simp only [List.length_cons, List.length_nil] at hj1
          interval_cases j <;> simp [conE_thr, conS_thr, ctaExit, emitE, thr_ne_cta] at hj2
      · simp only [hhist] at he ⊢
        rcases hist_ext he with ⟨h1, h2, -⟩ | ⟨j, rfl, hj⟩
        · rw [h2]; exact hi.thrEntryFire i r t rnd h1
        · obtain ⟨hj1, hj2⟩ := List.getElem?_eq_some_iff.mp hj
          simp only [List.length_cons, List.length_nil] at hj1
          interval_cases j <;> simp [conE_thr, conS_thr, threadEntry, emitE, flag, entW, perCta] at hj2
    · -- NoPad group
      obtain ⟨-, hhist⟩ := fireGroup_noPad events hno
      refine ⟨fun i d e he => ?_, fun i d e he => ?_, fun i r rnd he => ?_, fun i r t rnd he => ?_⟩
      all_goals (
        simp only [hhist] at he ⊢
        rcases hist_ext he with ⟨h1, h2, h3⟩ | ⟨j, rfl, hj⟩
        · first | (rw [h2]; exact hi.conFire i d e h1)
                | (rw [h3]; exact hi.pubDone i d e h1)
                | (rw [h2]; exact hi.ctaExitFire i r rnd h1)
                | (rw [h2]; exact hi.thrEntryFire i r t rnd h1)
        · simp only [List.getElem?_map, Option.map_eq_some_iff, Occurrence.issued.injEq] at hj
          obtain ⟨x, hx, -, heq⟩ := hj
          have hnx := hno _ (List.mem_of_getElem? hx)
          rw [heq] at hnx
          first | exact (hnx.2.2 _ _ _ _ rfl).elim
                | exact (hnx.1 _ rfl _ rfl).elim)

theorem ptHistInv_run {init : DistState} (hpre : D2Pre P init) {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f) :
    PTHistInv T f.history := by
  have go : ∀ {s u : Config Nat} {cs}, Run (d2Launch P (perThreadComp T hT P) reach w) s cs u →
      ∀ {sched0}, Run (d2Launch P (perThreadComp T hT P) reach w)
        ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched0 s →
      PTHistInv T s.history → PTHistInv T u.history := by
    intro s u cs r
    induction r with
    | nil => exact fun _ h => h
    | cons first _ ih =>
      exact fun r0 h => ih (run_snoc r0 first) (ptHistInv_step r0 (stateInv_run hpre r0) h first)
  exact go run (.nil _) ⟨fun _ _ _ h => by simp [Launch.initial] at h,
    fun _ _ _ h => by simp [Launch.initial] at h,
    fun _ _ _ h => by simp [Launch.initial] at h,
    fun _ _ _ _ h => by simp [Launch.initial] at h⟩

end histInv

/-! ## 5. `perThread_noFault` -/

section noFault
variable {T : Nat} {hT : 2 ≤ T} {P : Params} {reach : ShmemReach} {w : CellWrites}

private theorem noFence_nonShmem {s : Machine} {x : Emission}
    (h : ∀ b, x.event = .bump b → (∀ o, b.mode ≠ .shmem o)) : ¬ PendingFence s x := by
  rintro (⟨_, _, _, _, b, p, _, -, -, -, -, heb, -, ⟨o, hmo⟩, -⟩ | ⟨⟨n, o, heb⟩, -⟩)
  · exact h b heb o hmo
  · exact h _ heb o rfl

private theorem step_single_pt {l : Launch Nat} {s : Config Nat} {a : Agent} {x : Emission} {k}
    (atPC : s.pc a = some (.waiting x [] k)) (own : x.actor = a)
    (acc : x.event.AccessibleBy l.symm x.actor)
    (avail : ∀ kd p mo, (kd, p, mo) ∈ x.event.accesses → ¬ InFlight s.trace p)
    (ord : ¬ PendingFence s.toMachine x) {mem pending v}
    (fire : Fire l s.toMachine x mem pending v) : ∃ next, step l s (.agent a) next :=
  ⟨_, step.fire atPC (by simp [own, within_refl]) (.cons acc avail ord fire (.nil _))⟩

/-- A word-counter `add 1` bump on a word holding a natural number always fires. -/
theorem bumpWord_fires {l : Launch Nat} {s : Config Nat} {a : Agent} {p : Addr} {mo : Mode} {k}
    (hpc : s.pc a = some (.waiting (emitE a (.bump ⟨.word p, .add, 1, mo⟩)) [] k))
    (acc : AccessibleAt l.symm a p) (avail : ¬ InFlight s.trace p) (hmo : ∀ o, mo ≠ .shmem o)
    {old : Nat} (hread : (s.mem.cell p).readAs .nat = some old) :
    ∃ next, step l s (.agent a) next :=
  step_single_pt hpc rfl
    (by intro _ _ _ h; simp [emitE, Event.accesses, Bump.accesses] at h; obtain ⟨-, rfl, -⟩ := h; exact acc)
    (by intro _ _ _ h; simp [emitE, Event.accesses, Bump.accesses] at h; obtain ⟨-, rfl, -⟩ := h; exact avail)
    (noFence_nonShmem fun b hb o h => by simp only [emitE, Event.bump.injEq] at hb; subst hb; exact hmo o h)
    (.bump a _ old (fun _ => hread))

/-- A word-counter `.ge` wait on a word holding a natural number fires or is blocked. -/
theorem waitWord_fires_or_blocked {l : Launch Nat} {s : Config Nat} {a : Agent} {p : Addr}
    {n : Nat} {mo : Mode} {k}
    (hpc : s.pc a = some (.waiting (emitE a (.wait (.word p) .ge n mo)) [] k))
    (acc : AccessibleAt l.symm a p) (avail : ¬ InFlight s.trace p)
    {old : Nat} (hread : (s.mem.cell p).readAs .nat = some old) :
    (∃ next, step l s (.agent a) next) ∨
      BlockedGroup l a s.toMachine [emitE a (.wait (.word p) .ge n mo)] := by
  have acc1 : (Event.wait (.word p) .ge n mo).AccessibleBy l.symm a := by
    intro _ _ _ h; simp [Event.accesses] at h; obtain ⟨-, rfl, -⟩ := h; exact acc
  have av1 : ∀ kd q m, (kd, q, m) ∈ (Event.wait (.word p) .ge n mo).accesses → ¬ InFlight s.trace q := by
    intro _ _ _ h; simp [Event.accesses] at h; obtain ⟨-, rfl, -⟩ := h; exact avail
  have nf1 : ¬ PendingFence s.toMachine (emitE a (.wait (.word p) .ge n mo)) :=
    noFence_nonShmem (fun b hb => by cases hb)
  have hcount : s.toMachine.count? l.initialCount (.word p) = some old := hread
  by_cases hge : n ≤ old
  · exact .inl (step_single_pt hpc rfl acc1 av1 nf1 (.wait a (.word p) .ge n mo old hcount hge))
  · exact .inr ⟨[], _, [], s.toMachine, [], rfl, .nil _, acc1, av1,
      .inr ⟨.word p, .ge, n, mo, old, rfl, rfl, hcount, hge⟩⟩

/-- A non-word counter `.ge` wait fires or is blocked. -/
private theorem waitNonWord_fires_or_blocked {l : Launch Nat} {s : Config Nat} {a : Agent}
    {c : Counter} {n : Nat} {mo : Mode} {k} (hc : ∀ p, c ≠ .word p)
    (atPC : s.pc a = some (.waiting ⟨a, .wait c .ge n mo, .noValue⟩ [] k)) :
    (∃ next, step l s (.agent a) next) ∨
      BlockedGroup l a s.toMachine [⟨a, .wait c .ge n mo, .noValue⟩] := by
  have hacc : (Event.wait c .ge n mo).accesses = [] := by
    cases c with | word p => exact absurd rfl (hc p) | _ => rfl
  have hread : s.toMachine.count? l.initialCount c = some (Counter.value l.initialCount s.trace c) := by
    cases c with | word p => exact absurd rfl (hc p) | _ => rfl
  have nf : ¬ PendingFence s.toMachine ⟨a, .wait c .ge n mo, .noValue⟩ :=
    noFence_nonShmem (fun b hb => by cases hb)
  by_cases hge : n ≤ Counter.value l.initialCount s.trace c
  · exact .inl (step_single_pt atPC rfl (by intro _ _ _ h; simp [hacc] at h)
      (by intro _ _ _ h; simp [hacc] at h) nf (.wait a c .ge n mo _ hread hge))
  · exact .inr ⟨[], _, [], s.toMachine, [], rfl, .nil _,
      by intro _ _ _ h; simp [hacc] at h, by intro _ _ _ h; simp [hacc] at h,
      .inr ⟨c, .ge, n, mo, _, rfl, rfl, hread, hge⟩⟩

theorem pt_thr_seg_steps {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    {r : Fin 2} {t : Fin T} {k : Nat} (hpc : f.pc (thr r t.val) = some (.ready k)) :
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
    {r : Fin 2} {k : Nat} (hk : k ≤ 6) (hpc : f.pc (cta r 0) = some (.ready k)) :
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
  have hflag : ∀ b d s, AccessibleAt (d2Launch P (perThreadComp T hT P) reach w).symm b (flag d s) ∧
      ¬ InFlight f.trace (flag d s) := fun b d s =>
    ⟨⟨accessible_global _ _, .inr rfl⟩, not_inFlight (perThread_structural T hT P) run (by simp [flag])⟩
  have hnf_ent : ∀ r, ¬ InFlight f.trace (entW r) := fun r =>
    not_inFlight (perThread_structural T hT P) run (by simp [entW, perCta])
  have hnf_ext : ∀ r, ¬ InFlight f.trace (extW r) := fun r =>
    not_inFlight (perThread_structural T hT P) run (by simp [extW, perCta])
  rintro ⟨cur, hpc, hns, hmatch⟩
  rcases hc with hl | ⟨r, rfl, hm⟩
  · -- thread agent (`ctaOf a = none`)
    cases hth : thrOf T a with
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
variable {T : Nat} {hT : 2 ≤ T} {P : Params} {reach : ShmemReach} {w : CellWrites}

/-- Total barrier arrivals at `ctaBar r` across all `T` threads on rank `r`. -/
noncomputable def ctaBarSum (T : Nat) (h : History) (r : Fin 2) : Nat :=
  ((List.finRange T).map (fun t => thrBarBumps h r t.val)).sum

/-- The `ctaBar r` counter value is at least `ctaBarSum T f.history r`. -/
theorem ctaBar_value_ge {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f) (r : Fin 2) :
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
              simp only [List.filterMap_cons, Occurrence.event?, ↓reduceIte, List.countP_cons, heq]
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
    (r : Fin 2) (hlen : (progEmits f.history (cta r 0)).length ≤ 6)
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

/-- Expected emission index of `threadEntry rnd` for a thread (`lt2 = decide (t < 2)`). -/
def entPos (lt2 : Bool) (rnd : Nat) : Nat :=
  if lt2 then (if rnd = 1 then 0 else if rnd = 2 then 8 else 10)
  else (if rnd = 1 then 0 else if rnd = 2 then 4 else 6)

/-- Expected emission index of `ctaBarWait m` for a thread (`lt2 = decide (t < 2)`). -/
def barPos (lt2 : Bool) (m : Nat) : Nat :=
  if lt2 then (if m = 1 then 6 else 16) else (if m = 1 then 2 else 8)

/-- If `thr r t.val` has not returned (`pc ≠ none`) and cannot step, it is waiting at a blocked
`threadEntry`, `pubE_thr` (round 2), `conE_thr` (round 1 or 2), or `ctaBarWait` (round 1 or 2),
with its exact emission count recorded. -/
theorem pt_thr_blocked {init : DistState} (hpre : D2Pre P init) {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    (r : Fin 2) (t : Fin T) (hne : f.pc (thr r t.val) ≠ none)
    (hns : ¬ ∃ u, step (d2Launch P (perThreadComp T hT P) reach w) f (.agent (thr r t.val)) u) :
    (∃ rnd : Nat, (rnd = 1 ∨ rnd = 2 ∨ rnd = 3) ∧
      entCount f.history r < rnd ∧
      (progEmits f.history (thr r t.val)).length = entPos (decide (t.val < 2)) rnd) ∨
    (∃ ht : t.val < 2,
      (progEmits f.history (thr r t.val)).length = 11 ∧
      thrCons f.history ⟨t.val, ht⟩ r = 0) ∨
    (∃ ht : t.val < 2, ∃ m : Nat, (m = 0 ∨ m = 1) ∧
      (progEmits f.history (thr r t.val)).length = 3 + 10 * m ∧
      thrPubs f.history ⟨t.val, ht⟩ r = m) ∨
    (∃ m : Nat, (m = 1 ∨ m = 2) ∧
      ctaBarSum T f.history r < m * T ∧
      (progEmits f.history (thr r t.val)).length = barPos (decide (t.val < 2)) m) := by
  have inv := plan_inv (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P)) run
  have si := stateInv_run hpre run
  have hflag : ∀ d s, AccessibleAt (d2Launch P (perThreadComp T hT P) reach w).symm (thr r t.val) (flag d s) ∧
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
      by_cases ht2 : t.val < 2
      · rw [len_threadSteps, if_pos ht2] at hk
        let tf : Fin 2 := ⟨t.val, ht2⟩
        have hpub_eq := thrPubs_eq run r tf
        have hcon_eq := thrCons_eq run r tf
        interval_cases k <;>
          simp only [threadSteps, threadK11, threadExch, ht2, ↓reduceDIte, List.cons_append,
            List.nil_append, List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq] at hget <;>
          subst hget <;>
          (have hlen := congrArg List.length hpe;
           simp only [flat, threadSteps, threadK11, threadExch, ht2, ↓reduceDIte, List.cons_append,
             List.nil_append, List.take_zero, List.take_succ_cons, List.flatMap_nil, List.flatMap_cons,
             Step.emits, ev, List.length_nil, List.length_cons, List.length_append, List.append_nil] at hlen)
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
      · -- ¬ t.val < 2
        rw [len_threadSteps, if_neg ht2] at hk
        interval_cases k <;>
          simp only [threadSteps, threadK11, threadExch, ht2, ↓reduceDIte, List.cons_append,
            List.nil_append, List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq] at hget <;>
          subst hget <;>
          (have hlen := congrArg List.length hpe;
           simp only [flat, threadSteps, threadK11, threadExch, ht2, ↓reduceDIte, List.cons_append,
             List.nil_append, List.take_zero, List.take_succ_cons, List.flatMap_nil, List.flatMap_cons,
             Step.emits, ev, List.length_nil, List.length_cons, List.length_append, List.append_nil] at hlen)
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

/-- Helper: if every `t : Fin T` satisfies `k ≤ g t`, then `k * T ≤ sum_{t : Fin T} g t`. -/
theorem sum_finRange_ge (T k : Nat) (g : Fin T → Nat) (h : ∀ t : Fin T, k ≤ g t) :
    k * T ≤ ((List.finRange T).map g).sum := by
  have hgen : ∀ (L : List (Fin T)), k * L.length ≤ (L.map g).sum := by
    intro L; induction L with
    | nil => simp
    | cons x xs ih => simp only [List.length_cons, List.map_cons, List.sum_cons, Nat.mul_succ]; have := h x; omega
  simpa [List.length_finRange] using hgen (List.finRange T)

/-- **No deadlock of the per-thread component.** If `f` is not `CompDone`, some component agent
(`cta r 0` with `≤ 6` emissions, or `thr r t` with `pc ≠ none`) can take a step. -/
theorem exists_pt_comp_step {init : DistState} (hpre : D2Pre P init) {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    (hnd : ¬ CompDone (perThreadComp T hT P) f) :
    (∃ r : Fin 2, (progEmits f.history (cta r 0)).length ≤ 6 ∧
      ∃ u, step (d2Launch P (perThreadComp T hT P) reach w) f (.agent (cta r 0)) u) ∨
    (∃ r : Fin 2, ∃ t : Fin T, f.pc (thr r t.val) ≠ none ∧
      ∃ u, step (d2Launch P (perThreadComp T hT P) reach w) f (.agent (thr r t.val)) u) := by
  by_contra hno
  have hnoC : ∀ r : Fin 2, (progEmits f.history (cta r 0)).length ≤ 6 →
      ¬ ∃ u, step (d2Launch P (perThreadComp T hT P) reach w) f (.agent (cta r 0)) u :=
    fun r hl hs => hno (.inl ⟨r, hl, hs⟩)
  have hnoT : ∀ r : Fin 2, ∀ t : Fin T, f.pc (thr r t.val) ≠ none →
      ¬ ∃ u, step (d2Launch P (perThreadComp T hT P) reach w) f (.agent (thr r t.val)) u :=
    fun r t hne hs => hno (.inr ⟨r, t, hne, hs⟩)
  have inv := plan_inv (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P)) run
  have thr_done_len : ∀ r : Fin 2, ∀ t : Fin T, f.pc (thr r t.val) = none →
      (progEmits f.history (thr r t.val)).length = if t.val < 2 then 18 else 10 := by
    intro r t hnone
    have hc := inv.cursor (thr r t.val); rw [hnone] at hc
    rcases hc with ⟨h0, -⟩ | ⟨pl, hpl, hpe⟩
    · rw [plan_thr r t.isLt] at h0; cases h0
    · rw [plan_thr r t.isLt] at hpl; cases hpl
      rw [hpe]; dsimp only [threadPlan]; rw [flat_threadSteps_eq, len_thrEmList]
  -- Phase 1: `1 ≤ entCount` on both ranks.
  have hent1 : ∀ r : Fin 2, 1 ≤ entCount f.history r := by
    intro r; rw [entCount_eq run r]
    by_cases hl : (progEmits f.history (cta r 0)).length ≤ 6
    · obtain ⟨rnd, hrnd, hlen, -⟩ := pt_cta0_blocked hpre run r hl (hnoC r hl)
      rw [hlen]; rcases hrnd with rfl | rfl | rfl <;> decide
    · unfold ctaEntF; split_ifs <;> omega
  -- Phase 2a: `1 ≤ thrPubs` for all `(r, s)`.
  have hpub1 : ∀ r s : Fin 2, 1 ≤ thrPubs f.history r s := by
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
  have hcon1 : ∀ r s : Fin 2, 1 ≤ thrCons f.history r s := by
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
  have hbar1 : ∀ r : Fin 2, ∀ t : Fin T, 1 ≤ thrBarBumps f.history r t.val := by
    intro r t; rw [thrBarBumps_eq run r t.isLt]
    by_cases hpc : f.pc (thr r t.val) = none
    · rw [thr_done_len r t hpc]; by_cases ht2 : t.val < 2 <;> simp [ht2, thrBarF]
    · rcases pt_thr_blocked hpre run r t hpc (hnoT r t hpc) with
        ⟨rnd, hrnd, hlt, hlen⟩ | ⟨ht2, hlen, -⟩ | ⟨ht2, m, hm, hlen, hp⟩ | ⟨m, hm, -, hlen⟩
      · rcases hrnd with rfl | rfl | rfl
        · have := hent1 r; omega
        · rw [hlen]; by_cases ht2 : t.val < 2 <;> simp [entPos, ht2, thrBarF]
        · rw [hlen]; by_cases ht2 : t.val < 2 <;> simp [entPos, ht2, thrBarF]
      · rw [hlen]; simp [ht2, thrBarF]
      · rcases hm with rfl | rfl
        · have := hpub1 ⟨t.val, ht2⟩ r; omega
        · rw [hlen]; simp [ht2, thrBarF]
      · rw [hlen]; rcases hm with rfl | rfl <;> (by_cases ht2 : t.val < 2 <;> simp [barPos, ht2, thrBarF])
  have hbarsum1 : ∀ r : Fin 2, 1 * T ≤ ctaBarSum T f.history r :=
    fun r => sum_finRange_ge T 1 (fun t => thrBarBumps f.history r t.val) (hbar1 r)
  -- Phase 2d: `1 ≤ thrExitCount` for all `(r, t)` → `1 * T ≤ extCount`.
  have hext1 : ∀ r : Fin 2, ∀ t : Fin T, 1 ≤ thrExitCount f.history r t.val := by
    intro r t; rw [thrExitCount_eq run r t.isLt]
    by_cases hpc : f.pc (thr r t.val) = none
    · rw [thr_done_len r t hpc]; by_cases ht2 : t.val < 2 <;> simp [ht2, thrExitF]
    · rcases pt_thr_blocked hpre run r t hpc (hnoT r t hpc) with
        ⟨rnd, hrnd, hlt, hlen⟩ | ⟨ht2, hlen, -⟩ | ⟨ht2, m, hm, hlen, hp⟩ | ⟨m, hm, hlt, hlen⟩
      · rcases hrnd with rfl | rfl | rfl
        · have := hent1 r; omega
        · rw [hlen]; by_cases ht2 : t.val < 2 <;> simp [entPos, ht2, thrExitF]
        · rw [hlen]; by_cases ht2 : t.val < 2 <;> simp [entPos, ht2, thrExitF]
      · rw [hlen]; simp [ht2, thrExitF]
      · rcases hm with rfl | rfl
        · have := hpub1 ⟨t.val, ht2⟩ r; omega
        · rw [hlen]; simp [ht2, thrExitF]
      · rcases hm with rfl | rfl
        · have := hbarsum1 r; omega
        · rw [hlen]; by_cases ht2 : t.val < 2 <;> simp [barPos, ht2, thrExitF]
  have hextsum1 : ∀ r : Fin 2, 1 * T ≤ extCount T f.history r :=
    fun r => sum_finRange_ge T 1 (fun t => thrExitCount f.history r t.val) (hext1 r)
  -- Phase 3a: `2 ≤ entCount` on both ranks.
  have hent2 : ∀ r : Fin 2, 2 ≤ entCount f.history r := by
    intro r; rw [entCount_eq run r]
    by_cases hl : (progEmits f.history (cta r 0)).length ≤ 6
    · obtain ⟨rnd, hrnd, hlen, hlt⟩ := pt_cta0_blocked hpre run r hl (hnoC r hl)
      rcases hrnd with rfl | rfl | rfl
      · have := hextsum1 r; omega
      · rw [hlen]; decide
      · rw [hlen]; decide
    · unfold ctaEntF; split_ifs <;> omega
  -- Phase 3b: `2 ≤ thrExitCount` for all `(r, t)` → `2 * T ≤ extCount`.
  have hext2 : ∀ r : Fin 2, ∀ t : Fin T, 2 ≤ thrExitCount f.history r t.val := by
    intro r t; rw [thrExitCount_eq run r t.isLt]
    by_cases hpc : f.pc (thr r t.val) = none
    · rw [thr_done_len r t hpc]; by_cases ht2 : t.val < 2 <;> simp [ht2, thrExitF]
    · rcases pt_thr_blocked hpre run r t hpc (hnoT r t hpc) with
        ⟨rnd, hrnd, hlt, hlen⟩ | ⟨ht2, hlen, -⟩ | ⟨ht2, m, hm, hlen, hp⟩ | ⟨m, hm, hlt, hlen⟩
      · rcases hrnd with rfl | rfl | rfl
        · have := hent2 r; omega
        · have := hent2 r; omega
        · rw [hlen]; by_cases ht2 : t.val < 2 <;> simp [entPos, ht2, thrExitF]
      · rw [hlen]; simp [ht2, thrExitF]
      · rcases hm with rfl | rfl
        · have := hpub1 ⟨t.val, ht2⟩ r; omega
        · rw [hlen]; simp [ht2, thrExitF]
      · rcases hm with rfl | rfl
        · have := hbarsum1 r; omega
        · rw [hlen]; by_cases ht2 : t.val < 2 <;> simp [barPos, ht2, thrExitF]
  have hextsum2 : ∀ r : Fin 2, 2 * T ≤ extCount T f.history r :=
    fun r => sum_finRange_ge T 2 (fun t => thrExitCount f.history r t.val) (hext2 r)
  -- Phase 4a: `3 ≤ entCount` on both ranks.
  have hent3 : ∀ r : Fin 2, 3 ≤ entCount f.history r := by
    intro r; rw [entCount_eq run r]
    by_cases hl : (progEmits f.history (cta r 0)).length ≤ 6
    · obtain ⟨rnd, hrnd, hlen, hlt⟩ := pt_cta0_blocked hpre run r hl (hnoC r hl)
      rcases hrnd with rfl | rfl | rfl
      · have := hextsum1 r; omega
      · have := hextsum2 r; omega
      · rw [hlen]; decide
    · unfold ctaEntF; split_ifs <;> omega
  -- Phase 4b: `2 ≤ thrPubs` for all `(r, s)`.
  have hpub2 : ∀ r s : Fin 2, 2 ≤ thrPubs f.history r s := by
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
  have hbar2 : ∀ r : Fin 2, ∀ t : Fin T, 2 ≤ thrBarBumps f.history r t.val := by
    intro r t; rw [thrBarBumps_eq run r t.isLt]
    by_cases hpc : f.pc (thr r t.val) = none
    · rw [thr_done_len r t hpc]; by_cases ht2 : t.val < 2 <;> simp [ht2, thrBarF]
    · rcases pt_thr_blocked hpre run r t hpc (hnoT r t hpc) with
        ⟨rnd, hrnd, hlt, -⟩ | ⟨ht2, -, hc0⟩ | ⟨ht2, m, hm, -, hp⟩ | ⟨m, hm, hlt, hlen⟩
      · have := hent3 r; rcases hrnd with rfl | rfl | rfl <;> omega
      · have := hcon1 ⟨t.val, ht2⟩ r; omega
      · rcases hm with rfl | rfl
        · have := hpub1 ⟨t.val, ht2⟩ r; omega
        · have := hpub2 ⟨t.val, ht2⟩ r; omega
      · rcases hm with rfl | rfl
        · have := hbarsum1 r; omega
        · rw [hlen]; by_cases ht2 : t.val < 2 <;> simp [barPos, ht2, thrBarF]
  have hbarsum2 : ∀ r : Fin 2, 2 * T ≤ ctaBarSum T f.history r :=
    fun r => sum_finRange_ge T 2 (fun t => thrBarBumps f.history r t.val) (hbar2 r)
  -- Phase 4d: every thread has returned (`pc = none`) and `3 * T ≤ extCount`.
  have hthr_done : ∀ r : Fin 2, ∀ t : Fin T, f.pc (thr r t.val) = none := by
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
  have hextsum3 : ∀ r : Fin 2, 3 * T ≤ extCount T f.history r := by
    intro r; apply sum_finRange_ge T 3 (fun t => thrExitCount f.history r t.val)
    intro t; rw [thrExitCount_eq run r t.isLt, thr_done_len r t (hthr_done r t)]
    by_cases ht2 : t.val < 2 <;> simp [ht2, thrExitF]
  -- Phase 5: both CTA 0s have issued > 6 emissions → `CompDone`!
  apply hnd
  refine ⟨fun a ha => ?_, fun r => ?_⟩
  · cases hth : thrOf T a with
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
def muCta (s : Config Nat) (r : Fin 2) : Nat :=
  14 - min 14 (2 * (progEmits s.history (cta r 0)).length +
    match s.pc (cta r 0) with | some (.waiting ..) => 1 | _ => 0)

/-- Measure of thread `thr r t`'s remaining steps (until `pc = none`). -/
def muThr (s : Config Nat) (r : Fin 2) (t : Nat) : Nat :=
  let cap := 2 * (if t < 2 then 18 else 10) + 2
  match s.pc (thr r t) with
  | none => 0
  | some (.ready _) => cap - min cap (2 * (progEmits s.history (thr r t)).length)
  | some (.waiting ..) => cap - min cap (2 * (progEmits s.history (thr r t)).length + 1)

/-- Total remaining component steps across both CTA 0s and all `2 * T` threads. -/
def muComp (T : Nat) (s : Config Nat) : Nat :=
  muCta s 0 + muCta s 1 +
  ((List.finRange T).map (fun t => muThr s 0 t.val)).sum +
  ((List.finRange T).map (fun t => muThr s 1 t.val)).sum

private theorem fireGroup_hist_pt {l : Launch Nat} {a : Agent} {m f : Machine} {xs vs}
    (g : FireGroup l a m xs f vs) : f.history = m.history ++ xs.map (Occurrence.issued a) := by
  induction g with
  | nil => simp
  | cons _ _ _ _ _ ih => rw [ih]; simp

theorem step_mu_cta {init : DistState} {sched : Schedule} {f u : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    {r : Fin 2} (hlen : (progEmits f.history (cta r 0)).length ≤ 6)
    (mv : step (d2Launch P (perThreadComp T hT P) reach w) f (.agent (cta r 0)) u) :
    muComp T u < muComp T f := by
  have inv := plan_inv (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P)) run
  have hstep : muCta u r < muCta f r ∧ (∀ r', r' ≠ r → muCta u r' = muCta f r') ∧
      (∀ r' t', muThr u r' t' = muThr f r' t') := by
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
          generalize h :: tl = xs; induction xs with | nil => rfl | cons x xs ih => simp [progEmits, ih]
        · simp only [hab, if_false]
          generalize h :: tl = xs; induction xs with | nil => rfl | cons x xs ih => simp [progEmits, hab, ih]
      refine ⟨?_, fun r' hr' => ?_, fun r' t' => ?_⟩
      · simp only [muCta, hpe, if_true, atPC, Function.update_self, List.length_append, List.length_cons]; omega
      · have hne : cta r' 0 ≠ cta r 0 := fun h => hr' (cta0_eq.mp h)
        simp only [muCta, hpe, if_neg (Ne.symm hne), List.append_nil, Function.update_of_ne hne]
      · simp only [muThr, hpe, if_neg (Ne.symm (thr_ne_cta r' r 0 t')), List.append_nil,
          Function.update_of_ne (thr_ne_cta r' r 0 t')]
  obtain ⟨h1, h2, h3⟩ := hstep
  have hs0 : ((List.finRange T).map (fun t => muThr u 0 t.val)).sum =
      ((List.finRange T).map (fun t => muThr f 0 t.val)).sum :=
    sum_finRange_congr T _ _ (fun t => h3 0 t.val)
  have hs1 : ((List.finRange T).map (fun t => muThr u 1 t.val)).sum =
      ((List.finRange T).map (fun t => muThr f 1 t.val)).sum :=
    sum_finRange_congr T _ _ (fun t => h3 1 t.val)
  unfold muComp; rw [hs0, hs1]
  fin_cases r
  · have := h2 1 (by decide); simp only [Fin.zero_eta, Fin.isValue] at h1 this ⊢; omega
  · have := h2 0 (by decide); simp only [Fin.mk_one, Fin.isValue] at h1 this ⊢; omega

theorem step_mu_thr {init : DistState} {sched : Schedule} {f u : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    {r : Fin 2} {t : Fin T}
    (mv : step (d2Launch P (perThreadComp T hT P) reach w) f (.agent (thr r t.val)) u) :
    muComp T u < muComp T f := by
  have inv := plan_inv (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P)) run
  have hle_len : (progEmits f.history (thr r t.val)).length ≤ if t.val < 2 then 18 else 10 := by
    have hp := pt_pe_thr_prefix run r t.isLt f.history.length
    rw [List.take_length] at hp
    have := hp.length_le; rwa [len_thrEmList] at this
  have hstep : muThr u r t.val < muThr f r t.val ∧
      (∀ r' t', ¬ (r' = r ∧ t' = t.val) → muThr u r' t' = muThr f r' t') ∧
      (∀ r', muCta u r' = muCta f r') := by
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
          generalize h :: tl = xs; induction xs with | nil => rfl | cons x xs ih => simp [progEmits, ih]
        · simp only [hab, if_false]
          generalize h :: tl = xs; induction xs with | nil => rfl | cons x xs ih => simp [progEmits, hab, ih]
      have hle_after : (progEmits final.history (thr r t.val)).length ≤ if t.val < 2 then 18 else 10 := by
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
  have sum_lt : ∀ (f1 f2 : Fin T → Nat), f2 t < f1 t → (∀ t', t' ≠ t → f2 t' = f1 t') →
      ((List.finRange T).map f2).sum < ((List.finRange T).map f1).sum := by
    intro f1 f2 hlt heq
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
  unfold muComp; rw [h3 0, h3 1]
  fin_cases r
  · have hlt0 := sum_lt (fun t' => muThr f 0 t'.val) (fun t' => muThr u 0 t'.val) h1
      (fun t' hne => h2 0 t'.val (fun h => hne (Fin.ext h.2)))
    have heq1 := sum_finRange_congr T (fun t' => muThr f 1 t'.val) (fun t' => muThr u 1 t'.val)
      (fun t' => h2 1 t'.val (by simp))
    rw [heq1]; omega
  · have heq0 := sum_finRange_congr T (fun t' => muThr f 0 t'.val) (fun t' => muThr u 0 t'.val)
      (fun t' => h2 0 t'.val (by simp))
    have hlt1 := sum_lt (fun t' => muThr f 1 t'.val) (fun t' => muThr u 1 t'.val) h1
      (fun t' hne => h2 1 t'.val (fun h => hne (Fin.ext h.2)))
    rw [heq0]; omega

/-- **`progress`** for `perThreadComp`. -/
theorem perThread_progress {init : DistState} (hpre : D2Pre P init) {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f) :
    ∃ rest g, Run (d2Launch P (perThreadComp T hT P) reach w) f rest g ∧
      CompDone (perThreadComp T hT P) g := by
  suffices h : ∀ N (sched' : Schedule) (f' : Config Nat),
      Run (d2Launch P (perThreadComp T hT P) reach w)
        ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched' f' →
      muComp T f' ≤ N →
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

/-! ## 7. Handoff & flag reads-from chains (`HB`) -/

section hb
variable {T : Nat} {hT : 2 ≤ T} {P : Params} {reach : ShmemReach} {w : CellWrites}

/-- Every occurrence in any reachable history extends release sequences on the A14 handoff words
`entW r` and `extW r` (only GPU-release adds write them). -/
theorem handoffRel_run {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    {k : Nat} {x : Occurrence} (hx : f.history[k]? = some x) (r : Fin 2) :
    x.extendsRelease (.word (entW r)) ∧ x.extendsRelease (.word (extW r)) := by
  have inv := plan_inv (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P)) run
  cases x with
  | segment a R W =>
    obtain ⟨pl, pc, σ, hpl, -, -, -, hW⟩ :=
      segInv_run (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P)) run k a R W hx
    have hseg : segAt pl pc = ((d2Launch P (perThreadComp T hT P) reach w).program a).segment pc := by
      rw [seg_eq, hpl]; rfl
    constructor <;> (intro kd mo hacc hw; exfalso)
    · have hm : entW r ∈ W := by cases kd <;> cases mo <;> simp [Occurrence.access, AccessKind.writes] at hacc hw ⊢ <;> exact hacc
      rw [hW, hseg] at hm; exact entW_not_seg a pc σ r hm
    · have hm : extW r ∈ W := by cases kd <;> cases mo <;> simp [Occurrence.access, AccessKind.writes] at hacc hw ⊢ <;> exact hacc
      rw [hW, hseg] at hm; exact extW_not_seg a pc σ r hm
  | delivered a tr st =>
    obtain ⟨r', pid, j, -, -, -, rfl, -⟩ := delivered_classify (perThread_structural T hT P) run hx
    constructor <;> (intro kd mo hacc hw; exfalso)
    · rcases complete_access hacc with ⟨-, hq⟩ | ⟨rfl, -⟩
      · simp [getT, recvCell, entW, perCta] at hq
      · simp [AccessKind.writes] at hw
    · rcases complete_access hacc with ⟨-, hq⟩ | ⟨rfl, -⟩
      · simp [getT, recvCell, extW, perCta] at hq
      · simp [AccessKind.writes] at hw
  | issued b e =>
    obtain ⟨pl, hpl, hef⟩ := issued_mem_flat inv hx
    cases hb : ctaOf b with
    | none =>
      cases hth : thrOf T b with
      | none => rw [plan_other hb hth] at hpl; cases hpl
      | some rt =>
        obtain ⟨r', t⟩ := rt; obtain rfl := thrOf_eq_some hth
        rw [plan_thr r' t.isLt] at hpl; cases hpl
        obtain ⟨st, hst, hes⟩ : ∃ st ∈ threadSteps T P r' t.val, e ∈ st.emits := by simpa [flat] using hef
        obtain ⟨-, hgrp⟩ := mem_threadSteps hst
        simp only [Step.emits, List.mem_cons] at hes
        constructor <;> (intro kd mo hacc hw; simp only [Occurrence.access] at hacc)
        all_goals (
          rcases hgrp with (⟨_, h1, h2⟩ | ⟨h1, h2⟩ | ⟨ht2, h1, h2⟩) | (⟨ht2, h1, h2⟩ | ⟨h1, h2⟩ | ⟨_, h1, h2⟩) <;>
            rw [h1, h2] at hes
          · simp only [List.not_mem_nil, or_false] at hes; subst hes
            simp [emitE, threadEntry, Event.accesses] at hacc; obtain ⟨rfl, -, -⟩ := hacc; simp [AccessKind.writes] at hw
          · simp only [List.not_mem_nil, or_false] at hes; subst hes
            simp [emitE, threadExit, Event.accesses, Bump.accesses, SignalOp.kind] at hacc
            obtain ⟨rfl, hq, rfl⟩ := hacc
            exact ⟨rfl, .gpu, .release, rfl⟩
          · rcases hes with rfl | hes
            · simp [pubE_thr, emitE, Event.accesses] at hacc; obtain ⟨rfl, -, -⟩ := hacc; simp [AccessKind.writes] at hw
            · simp only [List.mem_singleton] at hes; subst hes
              simp [pubS_thr, emitE, Event.accesses, Bump.accesses, SignalOp.kind] at hacc
              obtain ⟨-, hq, -⟩ := hacc; exfalso
              first | exact entW_ne_flag r _ _ hq | exact extW_ne_flag r _ _ hq
          · rcases hes with rfl | hes
            · simp [conE_thr, emitE, Event.accesses] at hacc; obtain ⟨rfl, -, -⟩ := hacc; simp [AccessKind.writes] at hw
            · simp only [List.mem_singleton] at hes; subst hes
              simp [conS_thr, emitE, Event.accesses, Bump.accesses, SignalOp.kind] at hacc
              obtain ⟨-, hq, -⟩ := hacc; exfalso
              first | exact entW_ne_flag r _ _ hq | exact extW_ne_flag r _ _ hq
          · simp only [List.not_mem_nil, or_false] at hes; subst hes
            simp [ctaBarBump, emitE, Event.accesses, Bump.accesses, ctaBar] at hacc
          · simp only [List.not_mem_nil, or_false] at hes; subst hes
            simp [ctaBarWait, emitE, Event.accesses, ctaBar] at hacc)
    | some rp =>
      obtain ⟨r', pid⟩ := rp; obtain rfl := ctaOf_eq_some hb
      rw [plan_cta] at hpl; cases hpl
      rcases List.mem_append.mp (by simpa [flat] using hef :
          e ∈ flat (pre (perThreadComp T hT P) r' pid) ++
            flat (mainSteps P r' pid (first (perThreadComp T hT P) r' pid))) with he | he
      · have hpid : pid = 0 := by by_contra h; simp [pre, h, flat] at he
        subst hpid
        simp only [pre, perThreadComp, ↓reduceIte, flat_cta0_eq, cta0EmList, List.mem_cons,
          List.not_mem_nil, or_false] at he
        constructor <;> (intro kd mo hacc hw; simp only [Occurrence.access] at hacc)
        all_goals (
          rcases he with rfl | rfl | rfl | rfl | rfl | rfl <;>
            simp [emitE, ctaEntry, ctaExit, Event.accesses, Bump.accesses, SignalOp.kind] at hacc <;>
            obtain ⟨rfl, -, rfl⟩ := hacc
          all_goals first | exact ⟨rfl, .gpu, .release, rfl⟩ | simp [AccessKind.writes] at hw)
      · obtain ⟨-, hev⟩ := main_emit he
        constructor <;> (intro kd mo hacc hw; simp only [Occurrence.access] at hacc)
        all_goals (
          rcases hev with h1 | ⟨c, n, mo', h1, hc⟩ | ⟨j, -, h1⟩ <;> rw [h1] at hacc
          · simp [Event.accesses, Bump.accesses, gridArrive, gridBar] at hacc
          · cases c with
            | word p => exact absurd rfl (hc p)
            | _ => simp [Event.accesses] at hacc
          · simp [Event.accesses, getT] at hacc)

/-- Handoff reads-from on `entW r`: `ctaEntry` (`.atomic .gpu .release`) → `threadEntry`
(`.atomic .gpu .acquire`), same rank `r`, zero `CountingEdge`s! -/
theorem hb_ent_rf {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    {r : Fin 2} {t rnd i j : Nat} (hlt : i < j)
    (hi : f.history[i]? = some (.issued (cta r 0) (emitE (cta r 0) (ctaEntry perCta (cta0Cta r)))))
    (hj : f.history[j]? = some (.issued (thr r t) (emitE (thr r t) (threadEntry perCta (cta0Cta r) rnd))))
    (q : Addr) : HB (d2Launch P (perThreadComp T hT P) reach w) f.history q i j :=
  SyncEdge.hb_of_readsFrom (rel := (cta r 0, ctaEntry perCta (cta0Cta r)))
    (acq := (thr r t, threadEntry perCta (cta0Cta r) rnd))
    ⟨.word (entW r), .atomic .gpu .release, .atomic .gpu .acquire, rfl, rfl, rfl, rfl, rfl, rfl⟩
    (by simp [hi, Occurrence.event?, emitE]) (by simp [hj, Occurrence.event?, emitE]) rfl
    ⟨hlt, fun k x _ _ hx => (handoffRel_run run hx r).1, by simp [Counter.IsBarrier]⟩

/-- Handoff reads-from on `extW r`: `threadExit` (`.atomic .gpu .release`) → `ctaExit`
(`.atomic .gpu .acquire`), same rank `r`, zero `CountingEdge`s! -/
theorem hb_ext_rf {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    {r : Fin 2} {t rnd i j : Nat} (hlt : i < j)
    (hi : f.history[i]? = some (.issued (thr r t) (emitE (thr r t) (threadExit perCta (cta0Cta r)))))
    (hj : f.history[j]? = some (.issued (cta r 0) (emitE (cta r 0) (ctaExit perCta (cta0Cta r) rnd T))))
    (q : Addr) : HB (d2Launch P (perThreadComp T hT P) reach w) f.history q i j :=
  SyncEdge.hb_of_readsFrom (rel := (thr r t, threadExit perCta (cta0Cta r)))
    (acq := (cta r 0, ctaExit perCta (cta0Cta r) rnd T))
    ⟨.word (extW r), .atomic .gpu .release, .atomic .gpu .acquire, rfl, rfl, rfl, rfl, rfl, rfl⟩
    (by simp [hi, Occurrence.event?, emitE]) (by simp [hj, Occurrence.event?, emitE]) rfl
    ⟨hlt, fun k x _ _ hx => (handoffRel_run run hx r).2, by simp [Counter.IsBarrier]⟩

theorem pt_hb_po {h : History} {q : Addr} {i j : Nat} {x y : Occurrence} {a : Agent}
    (hx : h[i]? = some x) (hy : h[j]? = some y) (hij : i < j)
    (px : x.program? = some a) (py : y.program? = some a) :
    HB (d2Launch P (perThreadComp T hT P) reach w) h q i j :=
  .single ⟨x, y, hx, hy, hij, .inl ⟨a, px, py⟩⟩

/-- Who writes a K11 flag word `flag d s`: ONLY `pubS_thr s d` and `conS_thr d s`. -/
theorem pt_flag_writer {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    {i : Nat} {o : Occurrence} (hi : f.history[i]? = some o) {d s : Fin 2} {kind : AccessKind} {m : Mode}
    (hacc : o.access (flag d s) kind m) (hk : kind.writes = Bool.true) :
    o = .issued (thr s d.val) (pubS_thr s d) ∨ o = .issued (thr d s.val) (conS_thr d s) := by
  have inv := plan_inv (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P)) run
  cases o with
  | segment a R W =>
    obtain ⟨pl, pc, σ, hpl, -, -, -, hW⟩ :=
      segInv_run (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P)) run i a R W hi
    have hw : flag d s ∈ W := by cases kind <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hk ⊢ <;> exact hacc
    have hseg : segAt pl pc = ((d2Launch P (perThreadComp T hT P) reach w).program a).segment pc := by rw [seg_eq, hpl]; rfl
    rw [hW, hseg] at hw; exact absurd hw (pt_flag_not_seg a pc σ d s)
  | delivered a tr st =>
    obtain ⟨r', pid, j, -, -, -, rfl, -⟩ := delivered_classify (perThread_structural T hT P) run hi
    rcases complete_access hacc with ⟨-, hq⟩ | ⟨rfl, -⟩
    · simp [getT, recvCell, flag] at hq
    · simp [AccessKind.writes] at hk
  | issued b x =>
    obtain ⟨pl, hpl, hxf⟩ := issued_mem_flat inv hi
    cases hb : ctaOf b with
    | none =>
      cases hth : thrOf T b with
      | none => rw [plan_other hb hth] at hpl; cases hpl
      | some rt =>
        obtain ⟨r', t⟩ := rt; obtain rfl := thrOf_eq_some hth
        rw [plan_thr r' t.isLt] at hpl; cases hpl
        obtain ⟨st, hst, hxst⟩ : ∃ st ∈ threadSteps T P r' t.val, x ∈ st.emits := by simpa [flat] using hxf
        obtain ⟨-, hgrp⟩ := mem_threadSteps hst
        simp only [Step.emits, List.mem_cons] at hxst
        simp only [Occurrence.access] at hacc
        rcases hgrp with (⟨_, h1, h2⟩ | ⟨h1, h2⟩ | ⟨ht2, h1, h2⟩) | (⟨ht2, h1, h2⟩ | ⟨h1, h2⟩ | ⟨_, h1, h2⟩) <;>
          rw [h1, h2] at hxst
        · simp only [List.not_mem_nil, or_false] at hxst; subst hxst
          simp [emitE, threadEntry, Event.accesses] at hacc; obtain ⟨rfl, -, -⟩ := hacc; simp [AccessKind.writes] at hk
        · simp only [List.not_mem_nil, or_false] at hxst; subst hxst
          simp [emitE, threadExit, Event.accesses, Bump.accesses, SignalOp.kind] at hacc
          obtain ⟨-, hq, -⟩ := hacc; exact absurd hq (Ne.symm (extW_ne_flag r' d s))
        · rcases hxst with rfl | hxst
          · simp [pubE_thr, emitE, Event.accesses] at hacc; obtain ⟨rfl, -, -⟩ := hacc; simp [AccessKind.writes] at hk
          · simp only [List.mem_singleton] at hxst; subst hxst
            simp [pubS_thr, emitE, Event.accesses, Bump.accesses, SignalOp.kind] at hacc
            obtain ⟨-, hq, -⟩ := hacc
            obtain ⟨rfl, rfl⟩ := flag_inj hq; exact .inl rfl
        · rcases hxst with rfl | hxst
          · simp [conE_thr, emitE, Event.accesses] at hacc; obtain ⟨rfl, -, -⟩ := hacc; simp [AccessKind.writes] at hk
          · simp only [List.mem_singleton] at hxst; subst hxst
            simp [conS_thr, emitE, Event.accesses, Bump.accesses, SignalOp.kind] at hacc
            obtain ⟨-, hq, -⟩ := hacc
            obtain ⟨rfl, rfl⟩ := flag_inj hq; exact .inr rfl
        · simp only [List.not_mem_nil, or_false] at hxst; subst hxst
          simp [ctaBarBump, emitE, Event.accesses, Bump.accesses, ctaBar] at hacc
        · simp only [List.not_mem_nil, or_false] at hxst; subst hxst
          simp [ctaBarWait, emitE, Event.accesses, ctaBar] at hacc
    | some rp =>
      obtain ⟨r', pid⟩ := rp; obtain rfl := ctaOf_eq_some hb
      rw [plan_cta] at hpl; cases hpl
      simp only [Occurrence.access] at hacc
      rcases List.mem_append.mp (by simpa [flat] using hxf :
          x ∈ flat (pre (perThreadComp T hT P) r' pid) ++
            flat (mainSteps P r' pid (first (perThreadComp T hT P) r' pid))) with hx | hx
      · have hpid : pid = 0 := by by_contra h; simp [pre, h, flat] at hx
        subst hpid
        simp only [pre, perThreadComp, ↓reduceIte, flat_cta0_eq, cta0EmList, List.mem_cons,
          List.not_mem_nil, or_false] at hx
        rcases hx with rfl | rfl | rfl | rfl | rfl | rfl <;>
          simp [emitE, ctaEntry, ctaExit, Event.accesses, Bump.accesses, SignalOp.kind] at hacc <;>
          obtain ⟨-, hq, -⟩ := hacc
        all_goals first | exact absurd hq (Ne.symm (entW_ne_flag r' d s)) | exact absurd hq (Ne.symm (extW_ne_flag r' d s))
      · obtain ⟨-, hev⟩ := main_emit hx
        rcases hev with h1 | ⟨c, n, mo', h1, hc⟩ | ⟨j, -, h1⟩ <;> rw [h1] at hacc
        · simp [Event.accesses, Bump.accesses, gridArrive, gridBar] at hacc
        · cases c with | word p => exact absurd rfl (hc p) | _ => simp [Event.accesses] at hacc
        · simp [Event.accesses, getT] at hacc

theorem thrPubs_mono (h : History) (s d : Fin 2) {a b : Nat} (hab : a ≤ b) :
    thrPubs (h.take a) s d ≤ thrPubs (h.take b) s d := by
  unfold thrPubs; exact ((List.IsPrefix.filterMap _ (List.take_prefix_take_left hab)).sublist).countP_le

theorem thrCons_mono (h : History) (d s : Fin 2) {a b : Nat} (hab : a ≤ b) :
    thrCons (h.take a) d s ≤ thrCons (h.take b) d s := by
  unfold thrCons; exact ((List.IsPrefix.filterMap _ (List.take_prefix_take_left hab)).sublist).countP_le

theorem thrPubs_at {h : History} {i : Nat} {s d : Fin 2} (hi : h[i]? = some (.issued (thr s d.val) (pubS_thr s d))) :
    thrPubs (h.take (i + 1)) s d = thrPubs (h.take i) s d + 1 := by
  unfold thrPubs; rw [progEmits_issued hi]; simp

theorem thrCons_at {h : History} {i : Nat} {d s : Fin 2} (hi : h[i]? = some (.issued (thr d s.val) (conS_thr d s))) :
    thrCons (h.take (i + 1)) d s = thrCons (h.take i) d s + 1 := by
  unfold thrCons; rw [progEmits_issued hi]; simp

/-- Flag reads-from on `flag d s`: `pubS_thr s d` (`.atomic .sys .release`) → `conE_thr d s`
(`.atomic .sys .acquire`). -/
theorem readsFrom_flag_thr {init : DistState} (hpre : D2Pre P init) {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    {d s : Fin 2} {i1 i2 : Nat}
    (h1 : f.history[i1]? = some (.issued (thr s d.val) (pubS_thr s d)))
    (h2 : f.history[i2]? = some (.issued (thr d s.val) (conE_thr d s)))
    (hm : thrPubs (f.history.take (i1 + 1)) s d = thrCons (f.history.take i2) d s + 1) :
    i1 < i2 ∧ ReadsFrom f.history i1 i2 (.word (flag d s)) := by
  have hist := ptHistInv_run hpre run
  have hc2 := hist.conFire i2 d s h2
  have hd1 := hist.pubDone i1 d s h1
  have hp1 := thrPubs_at h1
  have hlt : i1 < i2 := by
    by_contra hge
    have := thrPubs_mono f.history s d (show i2 ≤ i1 by omega)
    omega
  refine ⟨hlt, ⟨hlt, fun k x hk1 hk2 hx => ?_, by simp [Counter.IsBarrier]⟩⟩
  simp only [Occurrence.extendsRelease]
  intro kind m hacc hw; exfalso
  rcases pt_flag_writer run hx hacc hw with rfl | rfl
  · have := thrPubs_at hx
    have := thrPubs_mono f.history s d (show i1 + 1 ≤ k by omega)
    have := thrPubs_mono f.history s d (show k + 1 ≤ i2 by omega)
    omega
  · have := thrCons_at hx
    have := thrCons_mono f.history d s (show i1 + 1 ≤ k by omega)
    have := thrCons_mono f.history d s (show k + 1 ≤ i2 by omega)
    omega

theorem hb_sync_thr {h : History} {q : Addr} {d s : Fin 2} {i1 i2 : Nat}
    (h1 : h[i1]? = some (.issued (thr s d.val) (pubS_thr s d)))
    (h2 : h[i2]? = some (.issued (thr d s.val) (conE_thr d s)))
    (rf : ReadsFrom h i1 i2 (.word (flag d s))) :
    HB (d2Launch P (perThreadComp T hT P) reach w) h q i1 i2 :=
  SyncEdge.hb_of_readsFrom (rel := (thr s d.val, (pubS_thr s d).event))
    (acq := (thr d s.val, (conE_thr d s).event))
    ⟨_, _, _, rfl, rfl, ⟨rfl, rfl, trivial, trivial⟩⟩
    (by simp [h1, Occurrence.event?, pubS_thr, emitE])
    (by simp [h2, Occurrence.event?, conE_thr, emitE]) rfl rf

/-- Exact emission index of the `rnd`-th `threadExit` of a thread (`rnd ∈ {1, 2, 3}`). -/
def exitPos (lt2 : Bool) (rnd : Nat) : Nat :=
  if lt2 then (if rnd = 1 then 7 else if rnd = 2 then 9 else 17)
  else (if rnd = 1 then 3 else if rnd = 2 then 5 else 9)

theorem thrEmList_exitPos (T : Nat) (r : Fin 2) (t rnd : Nat) (hrnd : rnd = 1 ∨ rnd = 2 ∨ rnd = 3) :
    (thrEmList T r t)[exitPos (decide (t < 2)) rnd]? =
      some (emitE (thr r t) (threadExit perCta (cta0Cta r))) := by
  by_cases ht : t < 2 <;> rcases hrnd with rfl | rfl | rfl <;>
    simp [thrEmList, thrK11Em, exitPos, ht]

theorem thrEmList_entPos (T : Nat) (r : Fin 2) (t rnd : Nat) (hrnd : rnd = 1 ∨ rnd = 2 ∨ rnd = 3) :
    (thrEmList T r t)[entPos (decide (t < 2)) rnd]? =
      some (emitE (thr r t) (threadEntry perCta (cta0Cta r) rnd)) := by
  by_cases ht : t < 2 <;> rcases hrnd with rfl | rfl | rfl <;>
    simp [thrEmList, thrK11Em, entPos, ht]

theorem cta0EmList_ent_at (T : Nat) (r : Fin 2) (rnd : Nat) (hrnd : rnd = 1 ∨ rnd = 2 ∨ rnd = 3) :
    (cta0EmList T r)[2 * (rnd - 1)]? = some (emitE (cta r 0) (ctaEntry perCta (cta0Cta r))) := by
  rcases hrnd with rfl | rfl | rfl <;> rfl

theorem cta0EmList_exit_at (T : Nat) (r : Fin 2) (rnd : Nat) (hrnd : rnd = 1 ∨ rnd = 2 ∨ rnd = 3) :
    (cta0EmList T r)[2 * rnd - 1]? = some (emitE (cta r 0) (ctaExit perCta (cta0Cta r) rnd T)) := by
  rcases hrnd with rfl | rfl | rfl <;> rfl

/-- **Pigeonhole join:** When `cta r 0` fires `ctaExit rnd T` at `j` (`rnd ∈ {1, 2, 3}`), every
thread `t : Fin T` has ALREADY fired its `rnd`-th `threadExit` at some `i < j` with `HB i j`. -/
theorem thrExit_before_ctaExit {init : DistState} (hpre : D2Pre P init) {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    {r : Fin 2} {rnd j : Nat} (hrnd : rnd = 1 ∨ rnd = 2 ∨ rnd = 3)
    (hj : f.history[j]? = some (.issued (cta r 0) (emitE (cta r 0) (ctaExit perCta (cta0Cta r) rnd T))))
    (t : Fin T) (q : Addr) :
    ∃ i < j, f.history[i]? = some (.issued (thr r t.val) (emitE (thr r t.val) (threadExit perCta (cta0Cta r)))) ∧
      (progEmits (f.history.take i) (thr r t.val)).length = exitPos (decide (t.val < 2)) rnd ∧
      HB (d2Launch P (perThreadComp T hT P) reach w) f.history q i j := by
  have inv := plan_inv (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P)) run
  have hat := issued_at inv (plan_cta P (perThreadComp T hT P) r 0) hj
  change (flat (ctaSteps P (perThreadComp T hT P) r 0))[_]? = _ at hat
  rw [flat_perThread_ctaSteps] at hat
  have hjlen : (progEmits (f.history.take j) (cta r 0)).length = 2 * rnd - 1 := by
    have hlt6 : (progEmits (f.history.take j) (cta r 0)).length < 6 := by
      by_contra hge
      rw [List.getElem?_append_right (by rw [len_cta0EmList]; omega)] at hat
      have hno := main_noPad r (List.mem_of_getElem? hat)
      exact hno.2.2 _ _ _ _ rfl
    rw [List.getElem?_append_left (by rw [len_cta0EmList]; exact hlt6)] at hat
    have hTpos : 0 < T := by omega
    set n := (progEmits (f.history.take j) (cta r 0)).length
    interval_cases n <;> simp [cta0EmList, emitE, ctaEntry, ctaExit] at hat
    · have : 1 = rnd := Nat.eq_of_mul_eq_mul_right hTpos (by omega); omega
    · rcases hat with h | h <;> omega
    · rcases hat with h | h <;> omega
  have hent : entCount (f.history.take j) r = rnd := by
    rw [entCount_take run r j, hjlen]; rcases hrnd with rfl | rfl | rfl <;> rfl
  obtain ⟨hsum, hle⟩ := (ptHistInv_run hpre run).ctaExitFire j r rnd hj
  rw [hent] at hle
  have hall : ∀ t' : Fin T, thrExitCount (f.history.take j) r t'.val = rnd := by
    intro t'
    have := eq_of_sum_ge_mul (L := (List.finRange T).map (fun t' => thrExitCount (f.history.take j) r t'.val))
      (k := rnd)
      (fun x hx => by obtain ⟨t'', -, rfl⟩ := List.mem_map.mp hx; exact hle t'')
      (by simpa [extCount] using hsum)
      (thrExitCount (f.history.take j) r t'.val)
      (List.mem_map.mpr ⟨t', List.mem_finRange t', rfl⟩)
    exact this
  have hex_t := hall t
  rw [thrExitCount_take run r t.isLt j] at hex_t
  have hlt_em : exitPos (decide (t.val < 2)) rnd < (progEmits (f.history.take j) (thr r t.val)).length := by
    by_cases ht2 : t.val < 2
    · rcases hrnd with rfl | rfl | rfl <;>
        (simp only [thrExitF, exitPos, ht2, decide_true, ↓reduceIte] at hex_t ⊢;
         split_ifs at hex_t ⊢ <;> omega)
    · rcases hrnd with rfl | rfl | rfl <;>
        (simp only [thrExitF, exitPos, ht2, decide_false, Bool.false_eq_true, ↓reduceIte] at hex_t ⊢;
         split_ifs at hex_t ⊢ <;> omega)
  obtain ⟨i, hij, x, hx, hxn, hpi⟩ := nth_issue hlt_em
  have hp := pt_pe_thr_prefix run r t.isLt j
  rw [prefix_get hp hlt_em, thrEmList_exitPos T r t.val rnd hrnd, Option.some.injEq] at hxn
  subst hxn
  have hilen : (progEmits (f.history.take i) (thr r t.val)).length = exitPos (decide (t.val < 2)) rnd := by
    rw [hpi, List.length_take]; omega
  exact ⟨i, hij, hx, hilen, hb_ext_rf run hij hx hj q⟩

/-- When `thr r t.val` fires `threadEntry rnd` at `j` (`rnd ∈ {1, 2, 3}`), `cta r 0` has ALREADY
fired its `rnd`-th `ctaEntry` at some `i < j` with `HB i j`. -/
theorem ctaEntry_before_thrEntry {init : DistState} (hpre : D2Pre P init) {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    {r : Fin 2} {t : Fin T} {rnd j : Nat} (hrnd : rnd = 1 ∨ rnd = 2 ∨ rnd = 3)
    (hj : f.history[j]? = some (.issued (thr r t.val) (emitE (thr r t.val) (threadEntry perCta (cta0Cta r) rnd))))
    (q : Addr) :
    ∃ i < j, f.history[i]? = some (.issued (cta r 0) (emitE (cta r 0) (ctaEntry perCta (cta0Cta r)))) ∧
      (progEmits (f.history.take i) (cta r 0)).length = 2 * (rnd - 1) ∧
      HB (d2Launch P (perThreadComp T hT P) reach w) f.history q i j := by
  have hge := (ptHistInv_run hpre run).thrEntryFire j r t rnd hj
  rw [entCount_take run r j] at hge
  have hlt : 2 * (rnd - 1) < (progEmits (f.history.take j) (cta r 0)).length := by
    unfold ctaEntF at hge; rcases hrnd with rfl | rfl | rfl <;> split_ifs at hge <;> omega
  obtain ⟨i, hij, x, hx, hxn, hpi⟩ := nth_issue hlt
  have hp := pt_pe_cta0_prefix run r j
  rw [prefix_get hp hlt, List.getElem?_append_left (by rw [len_cta0EmList]; rcases hrnd with rfl | rfl | rfl <;> omega),
    cta0EmList_ent_at T r rnd hrnd, Option.some.injEq] at hxn
  subst hxn
  have hilen : (progEmits (f.history.take i) (cta r 0)).length = 2 * (rnd - 1) := by
    rw [hpi, List.length_take]; omega
  exact ⟨i, hij, hx, hilen, hb_ent_rf run hij hx hj q⟩

/-- Once `cta r 0` has issued all 6 component emissions by `j`, every thread `t : Fin T` of rank `r`
has issued its 3rd `threadExit` at some `i < j` with `HB i j`. -/
theorem thr_exit3_before_cta0 {init : DistState} (hpre : D2Pre P init) {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    {r : Fin 2} {j : Nat} (hj6 : 6 ≤ (progEmits (f.history.take j) (cta r 0)).length)
    {y : Occurrence} (hy : f.history[j]? = some y) (py : y.program? = some (cta r 0))
    (t : Fin T) (q : Addr) :
    ∃ i < j, f.history[i]? = some (.issued (thr r t.val) (emitE (thr r t.val) (threadExit perCta (cta0Cta r)))) ∧
      (progEmits (f.history.take i) (thr r t.val)).length = exitPos (decide (t.val < 2)) 3 ∧
      HB (d2Launch P (perThreadComp T hT P) reach w) f.history q i j := by
  obtain ⟨v, hvj, xv, hxv, hxvn, -⟩ := nth_issue (h := f.history) (a := cta r 0) (n := 5) (i := j) (by omega)
  have hp := pt_pe_cta0_prefix run r j
  rw [prefix_get hp (by omega), List.getElem?_append_left (by rw [len_cta0EmList]; omega),
    cta0EmList_exit_at T r 3 (.inr (.inr rfl)), Option.some.injEq] at hxvn
  subst hxvn
  obtain ⟨i, hiv, hi, hilen, hbi⟩ := thrExit_before_ctaExit hpre run (.inr (.inr rfl)) hxv t q
  exact ⟨i, by omega, hi, hilen, hbi.trans (pt_hb_po hxv hy hvj rfl py)⟩

/-- Any K11 publication `pubS_thr s d` (round 1 or round 2) at `i` happens before any position `j`
of `cta d 0` by which it has issued all 6 component emissions. -/
theorem pub_to_cta0_hb {init : DistState} (hpre : D2Pre P init) {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    {s d : Fin 2} {i : Nat} (hi : f.history[i]? = some (.issued (thr s d.val) (pubS_thr s d)))
    {j : Nat} (hj6 : 6 ≤ (progEmits (f.history.take j) (cta d 0)).length)
    {y : Occurrence} (hy : f.history[j]? = some y) (py : y.program? = some (cta d 0)) (q : Addr) :
    i < j ∧ HB (d2Launch P (perThreadComp T hT P) reach w) f.history q i j := by
  have inv := plan_inv (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P)) run
  have hat := issued_at inv (plan_thr (hT := hT) (P := P) s (lt_of_lt_of_le d.isLt hT)) hi
  simp only [threadPlan, flat_threadSteps_eq] at hat
  set n := (progEmits (f.history.take i) (thr s d.val)).length with hn
  have hlt18 : n < 18 := by
    have := (List.getElem?_eq_some_iff.mp hat).1; rwa [len_thrEmList, if_pos d.isLt] at this
  have hnm : n = 2 ∨ n = 12 := by
    interval_cases n <;>
      simp [thrEmList, thrK11Em, d.isLt, emitE, threadEntry, threadExit,
        pubE_thr, pubS_thr, conE_thr, conS_thr, ctaBarBump, ctaBarWait] at hat <;> simp
  obtain ⟨m, hm, hmeq⟩ : ∃ m, (m = 0 ∨ m = 1) ∧ n = 2 + 10 * m := by
    rcases hnm with h | h
    · exact ⟨0, .inl rfl, by omega⟩
    · exact ⟨1, .inr rfl, by omega⟩
  have hP : thrPubs (f.history.take (i + 1)) s d = m + 1 := by
    rw [thrPubs_take run s d (i + 1), progEmits_issued hi, List.length_append, List.length_singleton,
      ← hn, hmeq]
    rcases hm with rfl | rfl <;> decide
  -- Find `conE_thr d s` of round `m` before `thr d s.val`'s 3rd `threadExit`, hence before `j`.
  let ts : Fin T := ⟨s.val, lt_of_lt_of_le s.isLt hT⟩
  obtain ⟨e3, he3j, he3, he3len, hbe3⟩ := thr_exit3_before_cta0 hpre run hj6 hy py ts q
  have he3_17 : (progEmits (f.history.take e3) (thr d s.val)).length = 17 := by
    simpa [exitPos, s.isLt, ts] using he3len
  obtain ⟨v, hve3, xv, hxv, hxvn, hpv⟩ :=
    nth_issue (h := f.history) (a := thr d s.val) (n := 3 + 10 * m) (i := e3)
      (by rw [he3_17]; rcases hm with rfl | rfl <;> omega)
  have hpv_pre := pt_pe_thr_prefix run d ts.isLt e3
  rw [prefix_get hpv_pre (by rw [he3_17]; rcases hm with rfl | rfl <;> omega)] at hxvn
  have hcon_at : (thrEmList T d s.val)[3 + 10 * m]? = some (conE_thr d s) := by
    rcases hm with rfl | rfl <;> simp [thrEmList, thrK11Em, s.isLt]
  rw [hcon_at, Option.some.injEq] at hxvn; subst hxvn
  have hC : thrCons (f.history.take v) d s = m := by
    rw [thrCons_take run d s v, hpv, List.length_take,
      Nat.min_eq_left (by rw [he3_17]; rcases hm with rfl | rfl <;> omega)]
    rcases hm with rfl | rfl <;> decide
  obtain ⟨hiv, rf⟩ := readsFrom_flag_thr hpre run hi hxv (by rw [hP, hC])
  exact ⟨by omega, ((hb_sync_thr hi hxv rf).trans (pt_hb_po hxv he3 hve3 rfl rfl)).trans hbe3⟩

/-- **The 9-edge per-thread exchange chain.** Any occurrence of `thr r₁ t₁.val` before its 2nd
`threadExit` (in particular `exchThreadSeg T P r₁ t₁.val`) happens before any occurrence of
`cta r₂ 0` by which it has issued all 6 component emissions (`scanSeg` and `FirstArrival`). -/
theorem exch_to_cta0_hb {init : DistState} (hpre : D2Pre P init) {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    {r₁ r₂ : Fin 2} {t₁ : Fin T} {i : Nat} {x : Occurrence} (hx : f.history[i]? = some x)
    (px : x.program? = some (thr r₁ t₁.val))
    (hli : (progEmits (f.history.take (i + 1)) (thr r₁ t₁.val)).length ≤ exitPos (decide (t₁.val < 2)) 2)
    {j : Nat} (hj6 : 6 ≤ (progEmits (f.history.take j) (cta r₂ 0)).length)
    {y : Occurrence} (hy : f.history[j]? = some y) (py : y.program? = some (cta r₂ 0)) (q : Addr) :
    i < j ∧ HB (d2Launch P (perThreadComp T hT P) reach w) f.history q i j := by
  -- 1. Rank `r₂`'s thread `r₁` reaches its 3rd exit before `j`, so it fired `conE_thr r₂ r₁` #2 at `v`.
  let tr1 : Fin T := ⟨r₁.val, lt_of_lt_of_le r₁.isLt hT⟩
  obtain ⟨e3, he3j, he3, he3len, -⟩ := thr_exit3_before_cta0 hpre run hj6 hy py tr1 q
  have he3_17 : (progEmits (f.history.take e3) (thr r₂ r₁.val)).length = 17 := by
    simpa [exitPos, r₁.isLt, tr1] using he3len
  obtain ⟨v, hve3, xv, hxv, hxvn, hpv⟩ :=
    nth_issue (h := f.history) (a := thr r₂ r₁.val) (n := 13) (i := e3) (by omega)
  have hpv13 : progEmits (f.history.take e3) (thr r₂ r₁.val) <+: thrEmList T r₂ r₁.val :=
    pt_pe_thr_prefix run r₂ tr1.isLt e3
  rw [prefix_get hpv13 (by omega),
    show (thrEmList T r₂ r₁.val)[13]? = some (conE_thr r₂ r₁) by simp [thrEmList, thrK11Em, r₁.isLt],
    Option.some.injEq] at hxvn; subst hxvn
  have hC : thrCons (f.history.take v) r₂ r₁ = 1 := by
    rw [thrCons_take run r₂ r₁ v, hpv, List.length_take, Nat.min_eq_left (by omega)]; rfl
  -- 2. `conFire` at `v` gives `thrPubs r₁ r₂ = 2`, so `thr r₁ r₂.val` fired `pubS_thr r₁ r₂` #2 at `p2`
  --    and `threadEntry 3` at `te3 < p2`.
  have hP := (ptHistInv_run hpre run).conFire v r₂ r₁ hxv
  rw [hC, thrPubs_take run r₁ r₂ v] at hP
  have hp2_lt : 12 < (progEmits (f.history.take v) (thr r₁ r₂.val)).length := by
    unfold thrPubF at hP; split_ifs at hP <;> omega
  let tr2 : Fin T := ⟨r₂.val, lt_of_lt_of_le r₂.isLt hT⟩
  obtain ⟨p2, hp2v, xp2, hxp2, hxp2n, hpp2⟩ := nth_issue hp2_lt
  rw [prefix_get (pt_pe_thr_prefix run r₁ tr2.isLt v) hp2_lt,
    show (thrEmList T r₁ r₂.val)[12]? = some (pubS_thr r₁ r₂) by simp [thrEmList, thrK11Em, r₂.isLt],
    Option.some.injEq] at hxp2n; subst hxp2n
  obtain ⟨hp2j, hbp2j⟩ := pub_to_cta0_hb hpre run hxp2 hj6 hy py q
  have hp2_12 : (progEmits (f.history.take p2) (thr r₁ r₂.val)).length = 12 := by
    rw [hpp2, List.length_take]; omega
  obtain ⟨te3, hte3p2, xte3, hxte3, hxte3n, -⟩ :=
    nth_issue (h := f.history) (a := thr r₁ r₂.val) (n := 10) (i := p2) (by omega)
  have hpte3 : progEmits (f.history.take p2) (thr r₁ r₂.val) <+: thrEmList T r₁ r₂.val :=
    pt_pe_thr_prefix run r₁ tr2.isLt p2
  rw [prefix_get hpte3 (by omega),
    show (thrEmList T r₁ r₂.val)[10]? = some (emitE (thr r₁ r₂.val) (threadEntry perCta (cta0Cta r₁) 3)) by
      simp [thrEmList, thrK11Em, r₂.isLt],
    Option.some.injEq] at hxte3n; subst hxte3n
  -- 3. `ctaEntry` #3 at `ce3 < te3` (emit 4), `ctaExit 2 T` at `cx2 < ce3` (emit 3).
  obtain ⟨ce3, hce3te3, hce3, hce3len, hb_ce3_te3⟩ :=
    ctaEntry_before_thrEntry hpre run (t := tr2) (.inr (.inr rfl)) hxte3 q
  have hce3_4 : (progEmits (f.history.take ce3) (cta r₁ 0)).length = 4 := hce3len
  obtain ⟨cx2, hcx2ce3, xcx2, hxcx2, hxcx2n, -⟩ :=
    nth_issue (h := f.history) (a := cta r₁ 0) (n := 3) (i := ce3) (by omega)
  rw [prefix_get (pt_pe_cta0_prefix run r₁ ce3) (by omega),
    List.getElem?_append_left (by rw [len_cta0EmList]; omega),
    cta0EmList_exit_at T r₁ 2 (.inr (.inl rfl)), Option.some.injEq] at hxcx2n; subst hxcx2n
  -- 4. `thr r₁ t₁.val`'s 2nd `threadExit` at `tx2 < cx2`, with `i < tx2`.
  obtain ⟨tx2, htx2cx2, htx2, htx2len, hb_tx2_cx2⟩ :=
    thrExit_before_ctaExit hpre run (.inr (.inl rfl)) hxcx2 t₁ q
  have hitx2 : i < tx2 := by
    by_contra hge
    have h1 := pe_len_mono f.history (thr r₁ t₁.val) (show tx2 + 1 ≤ i + 1 by omega)
    rw [progEmits_issued htx2, List.length_append, List.length_singleton, htx2len] at h1
    omega
  refine ⟨by omega, ?_⟩
  exact (((((pt_hb_po hx htx2 hitx2 px rfl).trans hb_tx2_cx2).trans
    (pt_hb_po hxcx2 hce3 hcx2ce3 rfl rfl)).trans hb_ce3_te3).trans
    (pt_hb_po hxte3 hxp2 hte3p2 rfl rfl)).trans hbp2j

/-- **K11's second call orders every rank's threads.** Once `cta d 0` has issued all 6 component
emissions, every thread `t : Fin T` on every rank `r' : Fin 2` has already exited Region 2
(finished `exchThreadSeg`). -/
theorem k11_order_perThread {init : DistState} (hpre : D2Pre P init) {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    {d : Fin 2} (h6 : 6 ≤ (progEmits f.history (cta d 0)).length) (r' : Fin 2) (t : Fin T) :
    exitPos (decide (t.val < 2)) 2 + 1 ≤ (progEmits f.history (thr r' t.val)).length := by
  -- Find `ctaExit 3 T` of `cta d 0` at `cx3 < f.history.length`.
  obtain ⟨cx3, -, xcx3, hxcx3, hxcx3n, -⟩ :=
    nth_issue (h := f.history) (a := cta d 0) (n := 5) (i := f.history.length) (by rw [List.take_length]; omega)
  rw [prefix_get (pt_pe_cta0_prefix run d f.history.length) (by rw [List.take_length]; omega),
    List.getElem?_append_left (by rw [len_cta0EmList]; omega),
    cta0EmList_exit_at T d 3 (.inr (.inr rfl)), Option.some.injEq] at hxcx3n; subst hxcx3n
  let tr' : Fin T := ⟨r'.val, lt_of_lt_of_le r'.isLt hT⟩
  obtain ⟨e3, -, -, he3len, -⟩ := thrExit_before_ctaExit hpre run (.inr (.inr rfl)) hxcx3 tr' (entW 0)
  have he3_17 : (progEmits (f.history.take e3) (thr d r'.val)).length = 17 := by
    simpa [exitPos, r'.isLt, tr'] using he3len
  obtain ⟨v, -, xv, hxv, hxvn, hpv⟩ :=
    nth_issue (h := f.history) (a := thr d r'.val) (n := 13) (i := e3) (by omega)
  have hpv13 : progEmits (f.history.take e3) (thr d r'.val) <+: thrEmList T d r'.val :=
    pt_pe_thr_prefix run d tr'.isLt e3
  rw [prefix_get hpv13 (by omega),
    show (thrEmList T d r'.val)[13]? = some (conE_thr d r') by simp [thrEmList, thrK11Em, r'.isLt],
    Option.some.injEq] at hxvn; subst hxvn
  have hC : thrCons (f.history.take v) d r' = 1 := by
    rw [thrCons_take run d r' v, hpv, List.length_take, Nat.min_eq_left (by omega)]; rfl
  have hP := (ptHistInv_run hpre run).conFire v d r' hxv
  rw [hC, thrPubs_take run r' d v] at hP
  have hp2_lt : 12 < (progEmits (f.history.take v) (thr r' d.val)).length := by
    unfold thrPubF at hP; split_ifs at hP <;> omega
  let td : Fin T := ⟨d.val, lt_of_lt_of_le d.isLt hT⟩
  obtain ⟨te3, -, xte3, hxte3, hxte3n, -⟩ :=
    nth_issue (h := f.history) (a := thr r' d.val) (n := 10) (i := v) (by omega)
  have hpte3 : progEmits (f.history.take v) (thr r' d.val) <+: thrEmList T r' d.val :=
    pt_pe_thr_prefix run r' td.isLt v
  rw [prefix_get hpte3 (by omega),
    show (thrEmList T r' d.val)[10]? = some (emitE (thr r' d.val) (threadEntry perCta (cta0Cta r') 3)) by
      simp [thrEmList, thrK11Em, d.isLt],
    Option.some.injEq] at hxte3n; subst hxte3n
  obtain ⟨ce3, -, -, hce3len, -⟩ := ctaEntry_before_thrEntry hpre run (t := td) (.inr (.inr rfl)) hxte3 (entW 0)
  obtain ⟨cx2, -, xcx2, hxcx2, hxcx2n, -⟩ :=
    nth_issue (h := f.history) (a := cta r' 0) (n := 3) (i := ce3) (by omega)
  rw [prefix_get (pt_pe_cta0_prefix run r' ce3) (by omega),
    List.getElem?_append_left (by rw [len_cta0EmList]; omega),
    cta0EmList_exit_at T r' 2 (.inr (.inl rfl)), Option.some.injEq] at hxcx2n; subst hxcx2n
  obtain ⟨tx2, -, htx2, htx2len, -⟩ := thrExit_before_ctaExit hpre run (.inr (.inl rfl)) hxcx2 t (entW 0)
  have hmono := (progEmits_take_prefix f.history (thr r' t.val) (tx2 + 1)).length_le
  rw [progEmits_issued htx2, List.length_append, List.length_singleton, htx2len] at hmono
  exact hmono

end hb

/-! ## 8. `perThread_drfWithin`, `perThread_before`, and `perThread_behaves` -/

section behaves
variable {T : Nat} {hT : 2 ≤ T} {P : Params} {reach : ShmemReach} {w : CellWrites}

theorem pt_first_len {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    {r : Fin 2} {j : Nat} (hj : FirstArrival f.history r j) :
    6 ≤ (progEmits (f.history.take j) (cta r 0)).length ∧
      ∃ y, f.history[j]? = some y ∧ y.program? = some (cta r 0) := by
  have inv := plan_inv (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P)) run
  obtain ⟨o, ho, hoe⟩ := Option.bind_eq_some_iff.mp hj.1
  cases o with
  | segment => simp [Occurrence.event?] at hoe
  | delivered => simp [Occurrence.event?] at hoe
  | issued b x =>
    simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hoe
    have hxb := owner_issued inv ho
    have hb : b = cta r 0 := hxb.symm.trans hoe.1
    subst hb
    refine ⟨?_, _, ho, rfl⟩
    have hat := issued_at inv (plan_cta P (perThreadComp T hT P) r 0) ho
    change (flat (ctaSteps P (perThreadComp T hT P) r 0))[_]? = _ at hat
    rw [flat_perThread_ctaSteps] at hat
    by_contra hlt
    rw [List.getElem?_append_left (by rw [len_cta0EmList]; omega)] at hat
    have hmem := List.mem_of_getElem? hat
    simp only [cta0EmList, List.mem_cons, List.not_mem_nil, or_false] at hmem
    rcases hmem with rfl | rfl | rfl | rfl | rfl | rfl <;>
      simp [emitE, ctaEntry, ctaExit, gridArrive, gridBar] at hoe

theorem pt_compOcc_cta0_lt {h : History} {i j : Nat} {o : Occurrence} (hi : h[i]? = some o)
    (hc : CompOcc h i) {r : Fin 2} (ho : o.owner = cta r 0) (hj : FirstArrival h r j) : i < j := by
  obtain ⟨o', ho', hown⟩ := hc
  rw [hi] at ho'; cases ho'
  rcases hown with hl | ⟨r', hra, hno⟩
  · rw [ho, ctaOf_cta] at hl; cases hl
  · rw [ho, cta0_eq] at hra; subst hra
    by_contra hge; exact hno j (by omega) hj

theorem pt_compOcc_cta0_len {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    {i : Nat} {o : Occurrence} (hi : f.history[i]? = some o) (hc : CompOcc f.history i)
    {r : Fin 2} (ho : o.owner = cta r 0) :
    (progEmits (f.history.take (i + 1)) (cta r 0)).length ≤ 6 := by
  obtain ⟨o', ho', hown⟩ := hc
  rw [hi] at ho'; cases ho'
  rcases hown with hl | ⟨r', hra, hno⟩
  · rw [ho, ctaOf_cta] at hl; cases hl
  · rw [ho, cta0_eq] at hra; subst hra
    by_contra hlt
    obtain ⟨j, hj, hfa⟩ := first_of_long (perThread_sound T hT P) run (r := r) (n := i + 1)
      (by rw [flat_perThread_pre_len]; omega)
    exact hno j (by omega) hfa

/-- Segment classification of CTA 0 before its first grid arrival: idle, or `scanSeg` at 6 emits. -/
theorem pt_cta0_seg_pos {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    {i : Nat} {r : Fin 2} {R W : Set Addr} (hi : f.history[i]? = some (.segment (cta r 0) R W))
    (hle : (progEmits (f.history.take i) (cta r 0)).length ≤ 6) :
    (R = ∅ ∧ W = ∅) ∨
      (R = scanR P r ∧ W = scanW P r ∧ (progEmits (f.history.take i) (cta r 0)).length = 6) := by
  obtain ⟨pl, pc, σ, hpl, -, hpref, hR, hW⟩ :=
    segInv_run (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P)) run i _ R W hi
  rw [plan_cta] at hpl; cases hpl
  rw [hpref] at hle ⊢
  change (flat ((ctaSteps P (perThreadComp T hT P) r 0).take pc)).length ≤ 6 at hle
  have hpc6 : pc ≤ 6 := by
    by_contra hgt
    have := flat_take_mono (ctaSteps P (perThreadComp T hT P) r 0) (a := 7) (b := pc) (by omega)
    rw [flat_perThread_take7] at this; omega
  subst hR; subst hW
  interval_cases pc <;>
    simp [segAt, pre, perThreadComp, perThreadCta0, mainSteps, first, flat, Step.emits, ev,
      idleSeg, scanSeg, calcSeg]

/-- Segment classification of `thr r t.val`: idle, or `exchThreadSeg` at `exitPos _ 2` emits. -/
theorem pt_thr_seg_pos {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    {i : Nat} {r : Fin 2} {t : Fin T} {R W : Set Addr}
    (hi : f.history[i]? = some (.segment (thr r t.val) R W)) :
    (R = ∅ ∧ W = ∅) ∨
      (R = exSrc P r '' exWThread T P r t.val ∧ W = exWThread T P r t.val ∧
        (progEmits (f.history.take i) (thr r t.val)).length = exitPos (decide (t.val < 2)) 2) := by
  obtain ⟨pl, pc, σ, hpl, hle, hpref, hR, hW⟩ :=
    segInv_run (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P)) run i _ R W hi
  rw [plan_thr r t.isLt] at hpl; cases hpl
  dsimp only [threadPlan] at hle hpref hR hW
  subst hR; subst hW
  by_cases ht2 : t.val < 2
  · rw [len_threadSteps, if_pos ht2] at hle
    interval_cases pc <;>
      simp [segAt, threadSteps, threadK11, threadExch, ht2, flat, Step.emits, ev,
        idleSeg, exchThreadSeg, copySegThread, exitPos, hpref]
  · rw [len_threadSteps, if_neg ht2] at hle
    interval_cases pc <;>
      simp [segAt, threadSteps, threadK11, threadExch, ht2, flat, Step.emits, ev,
        idleSeg, exchThreadSeg, copySegThread, exitPos, hpref]

/-- Complete classification of every accessing component occurrence in `perThreadComp`. -/
theorem pt_compOcc_acc {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    {i : Nat} {o : Occurrence} (hi : f.history[i]? = some o) (hc : CompOcc f.history i)
    {p : Addr} {k : AccessKind} {mo : Mode} (hacc : o.access p k mo) :
    -- 1. Handoff word access (atomic GPU, same rank `r`)
    ((∃ r : Fin 2, o.owner.rankOf = r.val ∧ (p = entW r ∨ p = extW r) ∧ ∃ sem, mo = .atomic .gpu sem) ∨
     -- 2. K11 flag access (atomic sys, by `thr`)
     (∃ r : Fin 2, ∃ t : Fin 2, o.owner = thr r t.val ∧ p.region = "signal_pad" ∧
       (∃ sem, mo = .atomic .sys sem) ∧
       (k.writes = Bool.true →
         (o = .issued (thr r t.val) (pubS_thr r t) ∧ p = flag t r) ∨
         (o = .issued (thr r t.val) (conS_thr r t) ∧ p = flag r t))) ∨
     -- 3. Exchange load (`in_splits` or `in_offset`, plain load)
     (∃ r : Fin 2, ∃ t : Fin T, o.program? = some (thr r t.val) ∧ k = .load ∧
       (p.region = "in_splits" ∨ p.region = "in_offset"))) ∨
    -- 4. Exchange store (`out_splits` or `source_offset`, plain store, at `exitPos _ 2`)
    ((∃ r : Fin 2, ∃ t : Fin T, o.program? = some (thr r t.val) ∧ k = .store ∧
       p ∈ exWThread T P r t.val ∧
       (progEmits (f.history.take (i + 1)) (thr r t.val)).length = exitPos (decide (t.val < 2)) 2 ∧
       (p.region = "out_splits" ∨ p.region = "source_offset")) ∨
     -- 5. Scan load (`out_splits`, plain load, at 6 emits of `cta r 0`)
     (∃ r : Fin 2, o.program? = some (cta r 0) ∧ o.owner = cta r 0 ∧ k = .load ∧
       p ∈ scanR P r ∧ (progEmits (f.history.take i) (cta r 0)).length = 6 ∧
       p.region = "out_splits") ∨
     -- 6. Scan store (`local_split_offset`, plain store, at 6 emits of `cta r 0`)
     (∃ r : Fin 2, o.program? = some (cta r 0) ∧ o.owner = cta r 0 ∧ k = .store ∧
       p ∈ scanW P r ∧ (progEmits (f.history.take i) (cta r 0)).length = 6 ∧
       p.region = "local_split_offset")) := by
  have inv := plan_inv (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P)) run
  rcases perThread_compOcc_cases run hi hc with
    ⟨r, ⟨σ, rfl⟩ | ⟨σ, rfl⟩ | ⟨x, hx, rfl⟩⟩ |
    ⟨r, t, ⟨σ, rfl⟩ | ⟨σ, rfl⟩ | ⟨x, hx, rfl⟩⟩
  · cases k <;> cases mo <;> simp [Occurrence.access, idleSeg] at hacc
  · have hle := (pe_len_mono f.history (cta r 0) (Nat.le_succ i)).trans (pt_compOcc_cta0_len run hi hc (r := r) rfl)
    rcases pt_cta0_seg_pos run hi hle with ⟨hR, hW⟩ | ⟨hR, hW, hl⟩ <;>
      cases k <;> cases mo <;> simp only [Occurrence.access] at hacc <;>
      (try rw [hR] at hacc) <;> (try rw [hW] at hacc) <;> (try exact absurd hacc (Set.notMem_empty _))
    · obtain ⟨idx, hidx, rfl⟩ := hacc
      exact .inr (.inr (.inl ⟨r, rfl, rfl, rfl, ⟨idx, hidx, rfl⟩, hl, rfl⟩))
    · obtain ⟨idx, hidx, rfl⟩ := hacc
      exact .inr (.inr (.inr ⟨r, rfl, rfl, rfl, ⟨idx, hidx, rfl⟩, hl, rfl⟩))
  · have hxb := owner_issued inv hi
    simp only [Occurrence.access] at hacc
    simp only [flat_cta0_eq, cta0EmList, List.mem_cons, List.not_mem_nil, or_false] at hx
    rcases hx with rfl | rfl | rfl | rfl | rfl | rfl <;>
      simp [emitE, ctaEntry, ctaExit, Event.accesses, Bump.accesses, SignalOp.kind] at hacc <;>
      obtain ⟨rfl, rfl, rfl⟩ := hacc
    all_goals first
      | exact .inl (.inl ⟨r, rfl, .inl rfl, .release, rfl⟩)
      | exact .inl (.inl ⟨r, rfl, .inr rfl, .acquire, rfl⟩)
  · cases k <;> cases mo <;> simp [Occurrence.access, idleSeg] at hacc
  · rcases pt_thr_seg_pos run hi with ⟨hR, hW⟩ | ⟨hR, hW, hl⟩ <;>
      cases k <;> cases mo <;> simp only [Occurrence.access] at hacc <;>
      (try rw [hR] at hacc) <;> (try rw [hW] at hacc) <;> (try exact absurd hacc (Set.notMem_empty _))
    · obtain ⟨q', -, rfl⟩ := hacc
      refine .inl (.inr (.inr ⟨r, t, rfl, rfl, ?_⟩)); simp only [exSrc]; split <;> simp
    · have hlen1 : (progEmits (f.history.take (i + 1)) (thr r t.val)).length = exitPos (decide (t.val < 2)) 2 := by
        rw [progEmits_take_succ, hi]; simpa using hl
      have hreg : p.region = "out_splits" ∨ p.region = "source_offset" := by
        obtain ⟨idx, -, -, rfl | rfl⟩ := hacc <;> simp [outSplitsCell, srcOffCell]
      exact .inr (.inl ⟨r, t, rfl, rfl, hacc, hlen1, hreg⟩)
  · have hxb := owner_issued inv hi
    obtain ⟨st, hst, hxst⟩ : ∃ st ∈ threadSteps T P r t.val, x ∈ st.emits := by simpa [flat] using hx
    obtain ⟨-, hgrp⟩ := mem_threadSteps hst
    simp only [Step.emits, List.mem_cons] at hxst
    simp only [Occurrence.access] at hacc
    rcases hgrp with (⟨_, h1, h2⟩ | ⟨h1, h2⟩ | ⟨ht2, h1, h2⟩) | (⟨ht2, h1, h2⟩ | ⟨h1, h2⟩ | ⟨_, h1, h2⟩) <;>
      rw [h1, h2] at hxst
    · simp only [List.not_mem_nil, or_false] at hxst; subst hxst
      simp [emitE, threadEntry, Event.accesses] at hacc; obtain ⟨rfl, rfl, rfl⟩ := hacc
      exact .inl (.inl ⟨r, rfl, .inl rfl, .acquire, rfl⟩)
    · simp only [List.not_mem_nil, or_false] at hxst; subst hxst
      simp [emitE, threadExit, Event.accesses, Bump.accesses, SignalOp.kind] at hacc
      obtain ⟨rfl, rfl, rfl⟩ := hacc
      exact .inl (.inl ⟨r, rfl, .inr rfl, .release, rfl⟩)
    · rcases hxst with rfl | hxst
      · simp [pubE_thr, emitE, Event.accesses] at hacc; obtain ⟨rfl, rfl, rfl⟩ := hacc
        exact .inl (.inr (.inl ⟨r, ⟨t.val, ht2⟩, hxb, rfl, ⟨.relaxed, rfl⟩, fun hw => by simp [AccessKind.writes] at hw⟩))
      · simp only [List.mem_singleton] at hxst; subst hxst
        simp [pubS_thr, emitE, Event.accesses, Bump.accesses, SignalOp.kind] at hacc
        obtain ⟨rfl, rfl, rfl⟩ := hacc
        exact .inl (.inr (.inl ⟨r, ⟨t.val, ht2⟩, hxb, rfl, ⟨.release, rfl⟩, fun _ => .inl ⟨rfl, rfl⟩⟩))
    · rcases hxst with rfl | hxst
      · simp [conE_thr, emitE, Event.accesses] at hacc; obtain ⟨rfl, rfl, rfl⟩ := hacc
        exact .inl (.inr (.inl ⟨r, ⟨t.val, ht2⟩, hxb, rfl, ⟨.acquire, rfl⟩, fun hw => by simp [AccessKind.writes] at hw⟩))
      · simp only [List.mem_singleton] at hxst; subst hxst
        simp [conS_thr, emitE, Event.accesses, Bump.accesses, SignalOp.kind] at hacc
        obtain ⟨rfl, rfl, rfl⟩ := hacc
        exact .inl (.inr (.inl ⟨r, ⟨t.val, ht2⟩, hxb, rfl, ⟨.relaxed, rfl⟩, fun _ => .inr ⟨rfl, rfl⟩⟩))
    · simp only [List.not_mem_nil, or_false] at hxst; subst hxst
      simp [ctaBarBump, emitE, Event.accesses, Bump.accesses, ctaBar] at hacc
    · simp only [List.not_mem_nil, or_false] at hxst; subst hxst
      simp [ctaBarWait, emitE, Event.accesses, ctaBar] at hacc

/-- **`drfWithin`** for `perThreadComp`. -/
theorem perThread_drfWithin {init : DistState} (hpre : D2Pre P init) {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    (i j : Nat) (x y : Occurrence) (p : Addr) (k k' : AccessKind) (mo mo' : Mode) (hij : i < j)
    (hx : f.history[i]? = some x) (hy : f.history[j]? = some y)
    (hci : CompOcc f.history i) (hcj : CompOcc f.history j)
    (hax : x.access p k mo) (hay : y.access p k' mo')
    (hw : k.writes = Bool.true ∨ k'.writes = Bool.true)
    (hna : ¬ Mode.AtomicFor x.owner y.owner mo mo') :
    HB (d2Launch P (perThreadComp T hT P) reach w) f.history p i j := by
  have c1 := pt_compOcc_acc run hx hci hax
  have c2 := pt_compOcc_acc run hy hcj hay
  have hreg_handoff : ∀ r : Fin 2, (p = entW r ∨ p = extW r) → p.region = "simt_region_handoff" := by
    rintro r (rfl | rfl) <;> rfl
  rcases c1 with
    (⟨r1, hrk1, hp1, s1, rfl⟩ |
     ⟨r1, t1, -, hg1, ⟨s1, rfl⟩, -⟩ |
     ⟨r1, t1, px1, rfl, hg1⟩) |
    (⟨r1, t1, px1, rfl, hp1, hl1, hg1⟩ |
     ⟨r1, px1, -, rfl, hp1, hl1, hg1⟩ |
     ⟨r1, px1, -, rfl, hp1, hl1, hg1⟩) <;>
  rcases c2 with
    (⟨r2, hrk2, hp2, s2, rfl⟩ |
     ⟨r2, t2, -, hg2, ⟨s2, rfl⟩, -⟩ |
     ⟨r2, t2, py2, rfl, hg2⟩) |
    (⟨r2, t2, py2, rfl, hp2, hl2, hg2⟩ |
     ⟨r2, py2, -, rfl, hp2, hl2, hg2⟩ |
     ⟨r2, py2, -, rfl, hp2, hl2, hg2⟩)
  -- 1. handoff × handoff: same rank `r1 = r2`, atomic GPU → AtomicFor!
  · exfalso; apply hna
    have hrr : r1 = r2 := by
      rcases hp1 with rfl | rfl <;> rcases hp2 with h | h
      · exact entW_inj h
      · exact absurd h (entW_ne_extW r1 r2)
      · exact absurd h (Ne.symm (entW_ne_extW r2 r1))
      · exact extW_inj h
    subst hrr
    simp [Mode.AtomicFor, Scope.covers, hrk1, hrk2]
  -- 2. flag × flag: atomic sys → AtomicFor!
  all_goals try solve
    | (exfalso; apply hna; simp [Mode.AtomicFor, Scope.covers])
    | (exfalso; simp [AccessKind.writes] at hw)
    | (exfalso; have h1 := hreg_handoff _ hp1; rcases hg2 with h2 | h2 <;> rw [h1] at h2 <;> simp at h2)
    | (exfalso; have h1 := hreg_handoff _ hp1; rw [h1] at hg2; simp at hg2)
    | (exfalso; have h2 := hreg_handoff _ hp2; rcases hg1 with h1 | h1 <;> rw [h2] at h1 <;> simp at h1)
    | (exfalso; have h2 := hreg_handoff _ hp2; rw [h2] at hg1; simp at hg1)
    | (exfalso; rcases hg1 with h1 | h1 <;> rcases hg2 with h2 | h2 <;> rw [h1] at h2 <;> simp at h2)
    | (exfalso; rcases hg1 with h1 | h1 <;> rw [h1] at hg2 <;> simp at hg2)
    | (exfalso; rcases hg2 with h2 | h2 <;> rw [h2] at hg1 <;> simp at hg1)
    | (exfalso; rw [hg1] at hg2; simp at hg2)
  -- Remaining 4 genuine cases:
  -- A. exch × exch: unique `(r, t)` writer → same agent → program order!
  · obtain ⟨rfl, ht⟩ := exchThread_unique_writer hp1 hp2
    have : t1 = t2 := Fin.ext ht; subst this
    exact pt_hb_po hx hy hij px1 py2
  -- B. exch × scan load: 9-edge per-thread handshake chain!
  · exact (exch_to_cta0_hb hpre run hx px1 (by rw [hl1]) (by omega) hy py2 p).2
  -- C. scan load × exch: impossible since exch < scan!
  · exact absurd (exch_to_cta0_hb hpre run hy py2 (by rw [hl2]) (by omega) hx px1 p).1 (by omega)
  -- D. scan store × scan store: same rank `r1 = r2` → same agent `cta r1 0` → PO!
  · obtain ⟨_, -, rfl⟩ := hp1
    obtain ⟨_, -, h⟩ := hp2
    simp only [localOffCell, Addr.mk.injEq, Space.global.injEq] at h
    have : r1 = r2 := Fin.ext h.1; subst this
    exact pt_hb_po hx hy hij px1 py2

/-- **`before`** for `perThreadComp`. -/
theorem perThread_before {init : DistState} (hpre : D2Pre P init) {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    (i : Nat) (o : Occurrence) (p : Addr) (k : AccessKind) (mo : Mode)
    (hi : f.history[i]? = some o) (hc : CompOcc f.history i) (hacc : o.access p k mo)
    (r : Fin 2) (hsp : p.space = .global r.val)
    (hk : k.writes = Bool.true ∨ p.region = ("recv_data" : RegionName) ∨
      p.region = ("source_offset" : RegionName))
    (j : Nat) (hj : FirstArrival f.history r j) :
    HB (d2Launch P (perThreadComp T hT P) reach w) f.history p i j := by
  obtain ⟨hlj, y, hy, py⟩ := pt_first_len run hj
  rcases pt_compOcc_acc run hi hc hacc with
    (⟨r', -, hp, -, -⟩ |
     ⟨r', t', -, hg, -, hwr⟩ |
     ⟨r', t', -, rfl, hg⟩) |
    (⟨r', t', px, rfl, -, hl, -⟩ |
     ⟨r', -, -, rfl, -, -, hg⟩ |
     ⟨r', px, hown, rfl, hp, -, -⟩)
  · rcases hp with rfl | rfl <;> simp [entW, extW, perCta] at hsp
  · rcases hk with hk | hk | hk
    · rcases hwr hk with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · -- `pubS_thr r' t'` writing `flag t' r'` on rank `r` → `t' = r`
        simp only [flag, Space.global.injEq] at hsp
        obtain rfl : t' = r := Fin.ext hsp
        exact (pub_to_cta0_hb hpre run hi hlj hy py _).2
      · -- `conS_thr r' t'` writing `flag r' t'` on rank `r` → `r' = r`
        simp only [flag, Space.global.injEq] at hsp
        have hrr : r' = r := Fin.ext hsp
        subst hrr
        let tf : Fin T := ⟨t'.val, lt_of_lt_of_le t'.isLt hT⟩
        obtain ⟨e3, -, he3, he3len, hbe3⟩ := thr_exit3_before_cta0 hpre run hlj hy py tf _
        have hie3 : i < e3 := by
          have inv := plan_inv (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P)) run
          have hat := issued_at inv (plan_thr (hT := hT) (P := P) r' tf.isLt) hi
          simp only [threadPlan, flat_threadSteps_eq, tf] at hat
          set n := (progEmits (f.history.take i) (thr r' t'.val)).length
          have hlt18 : n < 18 := by
            have := (List.getElem?_eq_some_iff.mp hat).1; rwa [len_thrEmList, if_pos t'.isLt] at this
          have hlt17 : n < 17 := by
            interval_cases n <;>
              simp [thrEmList, thrK11Em, t'.isLt, emitE, threadEntry, threadExit,
                pubE_thr, pubS_thr, conE_thr, conS_thr, ctaBarBump, ctaBarWait] at hat <;> omega
          have he3_17 : (progEmits (f.history.take e3) (thr r' t'.val)).length = 17 := by
            simpa [exitPos, t'.isLt, tf] using he3len
          by_contra hge
          have := pe_len_mono f.history (thr r' t'.val) (show e3 ≤ i by omega)
          omega
        exact (pt_hb_po hi he3 hie3 rfl rfl).trans hbe3
    · rw [hg] at hk; simp at hk
    · rw [hg] at hk; simp at hk
  · rcases hk with hk | hk | hk
    · simp [AccessKind.writes] at hk
    · rcases hg with hg | hg <;> rw [hg] at hk <;> simp at hk
    · rcases hg with hg | hg <;> rw [hg] at hk <;> simp at hk
  · exact (exch_to_cta0_hb hpre run hi px (by rw [hl]) hlj hy py p).2
  · rcases hk with hk | hk | hk
    · simp [AccessKind.writes] at hk
    · rw [hg] at hk; simp at hk
    · rw [hg] at hk; simp at hk
  · obtain ⟨idx, -, rfl⟩ := hp
    simp only [localOffCell, Space.global.injEq] at hsp
    obtain rfl : r' = r := Fin.ext hsp
    exact pt_hb_po hi hy (pt_compOcc_cta0_lt hi hc hown hj) px py

/-- **Headline of Milestone 2: the per-thread component meets `Meta.Behaves` for every `T ≥ 2`,
every `P`, every `reach`, and every `w`.** -/
theorem perThread_behaves (T : Nat) (hT : 2 ≤ T) (P : Params) (reach : ShmemReach) (w : CellWrites) :
    (perThreadComp T hT P).Behaves P reach w where
  toStructural := perThread_structural T hT P
  noFault _ hpre _ _ run := perThread_noFault hpre run
  drfWithin _ hpre _ _ run := perThread_drfWithin hpre run
  writesIn _ _ _ _ run := perThread_writesIn run
  before _ hpre _ _ run := perThread_before hpre run
  progress _ hpre _ _ run := perThread_progress hpre run

end behaves

#axiomsClean stateInv_run
#axiomsClean ptHistInv_run
#axiomsClean handoffRel_run
#axiomsClean readsFrom_flag_thr
#axiomsClean exch_to_cta0_hb
#axiomsClean k11_order_perThread
#axiomsClean perThread_noFault
#axiomsClean perThread_progress
#axiomsClean perThread_drfWithin
#axiomsClean perThread_before
#axiomsClean perThread_behaves
#print_trust_assumptions perThread_behaves

end VeriTile.Bench.AllToAllVdev2DOffset.PerThreadBehaves
