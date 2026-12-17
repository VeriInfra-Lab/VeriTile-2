import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.Symbolic.PerThreadBehavesCounts
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.Symbolic.FixedPartRace

/-! D2 per-thread entry, exit and K11 invariants under arbitrary scheduling. -/
namespace VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.PerThreadBehaves
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.RegionHandoff
open PlanLaunch OffsetLayout Symbolic.LaunchModel Symbolic.FixedPart Symbolic.Collapsed Symbolic.PerThreadModel
attribute [local instance] Classical.propDecidable
variable {W : Nat}

open private deliverMemory bumpMem from VeriTile.Dist.Exec

/-! ## 3. Word-level state invariant (`StateInv`) -/

/-- Combined invariant for A14 handoff words, thread entry ordering, and K11 flag words. -/
structure StateInv (W T : Nat) (σ : DistState) (h : History) : Prop where
  entVal : ∀ r : Fin W, (σ.cell (entW r)).readAs .nat = some (entCount h r)
  extVal : ∀ r : Fin W, (σ.cell (extW r)).readAs .nat = some (extCount T h r)
  entBound : ∀ r : Fin W, ∀ t : Fin T,
    thrEntReq (decide (t.val < W)) (progEmits h (thr r t.val)).length ≤ entCount h r
  padVal : ∀ d s : Fin W, (σ.cell (flag d s)).readAs .nat = some (thrPubs h s d - thrCons h d s)
  padLo : ∀ d s : Fin W, thrCons h d s ≤ thrPubs h s d
  padHi : ∀ d s : Fin W, thrPubs h s d ≤ thrCons h d s + 1

section stateInv
variable {T : Nat} {hT : W ≤ T} {P : Params W} {reach : ShmemReach} {w : CellWrites}

/-- Segments of the per-thread launch write only `out_splits`, `source_offset` and
`local_split_offset`. -/
theorem pt_seg_writes (a : Agent) (k : Nat) (σ : DistState) {p : Addr}
    (hp : p ∈ (((d2Launch P (perThreadComp T hT P) reach w).program a).segment k).writes σ) :
    p.region = "out_splits" ∨ p.region = "source_offset" ∨ p.region = "local_split_offset" := by
  cases ha : ctaOf W a with
  | none =>
    cases hth : thrOf W T a with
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

theorem entW_not_seg (a : Agent) (k : Nat) (σ : DistState) (r : Fin W) :
    entW r ∉ (((d2Launch P (perThreadComp T hT P) reach w).program a).segment k).writes σ := fun hp => by
  rcases pt_seg_writes a k σ hp with h | h | h <;> simp [entW, perCta] at h

theorem extW_not_seg (a : Agent) (k : Nat) (σ : DistState) (r : Fin W) :
    extW r ∉ (((d2Launch P (perThreadComp T hT P) reach w).program a).segment k).writes σ := fun hp => by
  rcases pt_seg_writes a k σ hp with h | h | h <;> simp [extW, perCta] at h

theorem pt_flag_not_seg (a : Agent) (k : Nat) (σ : DistState) (d s : Fin W) :
    flag d s ∉ (((d2Launch P (perThreadComp T hT P) reach w).program a).segment k).writes σ := fun hp => by
  rcases pt_seg_writes a k σ hp with h | h | h <;> simp [flag] at h

theorem entW_ne_flag (r d s : Fin W) : entW r ≠ flag d s := by simp [entW, perCta, flag]
theorem extW_ne_flag (r d s : Fin W) : extW r ≠ flag d s := by simp [extW, perCta, flag]

/-- Every waiting group of the per-thread launch falls into one of seven shapes. -/
theorem pt_group_cases {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    {a : Agent} {h : Emission} {tl : List Emission} {k} (hpc : f.pc a = some (.waiting h tl k)) :
    ((∃ r : Fin W, a = cta r 0 ∧ h = emitE (cta r 0) (ctaEntry perCta (cta0Cta r)) ∧ tl = []) ∨
     (∃ r : Fin W, ∃ rnd : Nat, (rnd = 1 ∨ rnd = 2 ∨ rnd = 3) ∧
       a = cta r 0 ∧ h = emitE (cta r 0) (ctaExit perCta (cta0Cta r) rnd T) ∧ tl = []) ∨
     (∃ r : Fin W, ∃ t : Fin T, ∃ rnd : Nat, (rnd = 1 ∨ rnd = 2 ∨ rnd = 3) ∧
       a = thr r t.val ∧ h = emitE (thr r t.val) (threadEntry perCta (cta0Cta r) rnd) ∧ tl = []) ∨
     (∃ r : Fin W, ∃ t : Fin T,
       a = thr r t.val ∧ h = emitE (thr r t.val) (threadExit perCta (cta0Cta r)) ∧ tl = [])) ∨
    ((∃ r : Fin W, ∃ t : Fin W,
       a = thr r t.val ∧ h = pubE_thr r t ∧ tl = [pubS_thr r t]) ∨
     (∃ r : Fin W, ∃ t : Fin W,
       a = thr r t.val ∧ h = conE_thr r t ∧ tl = [conS_thr r t]) ∨
     (∀ x ∈ h :: tl, NoPad x)) := by
  have inv := plan_inv (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P)) run
  have hc := inv.cursor a
  rw [hpc] at hc
  obtain ⟨pl, idx, st, hpl, hget, rfl, rfl, -, -⟩ := hc
  cases ha : ctaOf W a with
  | none =>
    cases hth : thrOf W T a with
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
          by_cases h2 : t.val < W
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
/-- Exact emission index of `threadEntry rnd` in `thrEmList T r t`. -/
theorem thrEntry_at {T : Nat} {r : Fin W} {t rnd n : Nat}
    (h : (thrEmList T r t)[n]? = some (emitE (thr r t) (threadEntry perCta (cta0Cta r) rnd))) :
    thrEntReq (decide (t < W)) (n + 1) = rnd := by
  have hn : n < (thrEmList T r t).length := (List.getElem?_eq_some_iff.mp h).1
  by_cases ht : t < W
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
theorem thrEntReq_step_nonEntry {T : Nat} {r : Fin W} {t n : Nat} {xs : List Emission}
    (hpre : (thrEmList T r t).take (n + xs.length) = (thrEmList T r t).take n ++ xs)
    (hno : ∀ x ∈ xs, ∀ rnd, x ≠ emitE (thr r t) (threadEntry perCta (cta0Cta r) rnd)) :
    thrEntReq (decide (t < W)) (n + xs.length) = thrEntReq (decide (t < W)) n := by
  have hstep : ∀ k, n ≤ k → k < n + xs.length →
      ∀ rnd, (thrEmList T r t)[k]? ≠ some (emitE (thr r t) (threadEntry perCta (cta0Cta r) rnd)) := by
    intro k hnk hkl rnd hget
    have hlt : k < (thrEmList T r t).length := (List.getElem?_eq_some_iff.mp hget).1
    have h1 : ((thrEmList T r t).take (n + xs.length))[k]? = some (emitE (thr r t) (threadEntry perCta (cta0Cta r) rnd)) := by
      rw [List.getElem?_take_of_lt hkl]; exact hget
    rw [hpre, List.getElem?_append_right (by rw [List.length_take]; omega)] at h1
    exact hno _ (List.mem_of_getElem? h1) rnd rfl
  by_cases ht : t < W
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

theorem pubS_thr_eq {r t r' t' : Fin W} : pubS_thr r t = pubS_thr r' t' ↔ r = r' ∧ t = t' := by
  constructor
  · intro h
    simp only [pubS_thr, emitE, Emission.mk.injEq, thr_inj] at h
    exact ⟨h.1.1, Fin.ext h.1.2⟩
  · rintro ⟨rfl, rfl⟩; rfl

theorem conS_thr_eq {r t r' t' : Fin W} : conS_thr r t = conS_thr r' t' ↔ r = r' ∧ t = t' := by
  constructor
  · intro h
    simp only [conS_thr, emitE, Emission.mk.injEq, thr_inj] at h
    exact ⟨h.1.1, Fin.ext h.1.2⟩
  · rintro ⟨rfl, rfl⟩; rfl

theorem conE_thr_eq {r t r' t' : Fin W} : conE_thr r t = conE_thr r' t' ↔ r = r' ∧ t = t' := by
  constructor
  · intro h
    simp only [conE_thr, emitE, Emission.mk.injEq, thr_inj] at h
    exact ⟨h.1.1, Fin.ext h.1.2⟩
  · rintro ⟨rfl, rfl⟩; rfl

/-- Step preservation of `StateInv`. -/
theorem stateInv_step {init : DistState} {sched : Schedule} {s u : Config Nat} {c : Choice}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched s)
    (si : StateInv W T s.mem s.history)
    (mv : step (d2Launch P (perThreadComp T hT P) reach w) s c u) :
    StateInv W T u.mem u.history := by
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
        progEmits s.history x := fun x => by simp [progEmits]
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
        | cons x xs ih => simp [progEmits]
      · simp only [hab, if_false]
        induction xs with
        | nil => rfl
        | cons x xs ih => simp [progEmits, hab]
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
      have hent : ∀ r' : Fin W, entCount final.history r' = entCount s.history r' + if r' = r then 1 else 0 := by
        intro r'; unfold entCount; rw [countP_step hpe]
        by_cases hr : r' = r
        · subst hr; simp [emitE, ctaEntry]
        · simp [cta0_eq, Ne.symm hr, hr]
      have hthr : ∀ (r' : Fin W) t', progEmits final.history (thr r' t') = progEmits s.history (thr r' t') := by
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
      have hent : ∀ r' : Fin W, entCount final.history r' = entCount s.history r' := by
        intro r'; unfold entCount; rw [countP_step hpe]
        split <;> simp [emitE, ctaEntry]
      have hthr : ∀ (r' : Fin W) t', progEmits final.history (thr r' t') = progEmits s.history (thr r' t') := by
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
      have hcta : ∀ r' : Fin W, progEmits final.history (cta r' 0) = progEmits s.history (cta r' 0) := by
        intro r'; rw [hpe, if_neg (thr_ne_cta r r' 0 t.val), List.append_nil]
      have hent : ∀ r' : Fin W, entCount final.history r' = entCount s.history r' := fun r' => by
        unfold entCount; rw [hcta]
      have hext : ∀ (r' : Fin W) t', thrExitCount final.history r' t' = thrExitCount s.history r' t' := by
        intro r' t'; unfold thrExitCount; rw [countP_step hpe]
        split <;> simp [emitE, threadExit]
      have hpub : ∀ x y : Fin W, thrPubs final.history x y = thrPubs s.history x y := by
        intro x y; unfold thrPubs; rw [countP_step hpe]
        split <;> simp [emitE, pubS_thr]
      have hcon : ∀ x y : Fin W, thrCons final.history x y = thrCons s.history x y := by
        intro x y; unfold thrCons; rw [countP_step hpe]
        split <;> simp [emitE, conS_thr]
      change (s.mem.cell (entW r)).readAs .nat = some old at hread
      have hval := si.entVal r; rw [hread, Option.some.injEq] at hval
      have hrnd_le : rnd ≤ entCount s.history r := by
        simp only [Cmp.holds] at hholds; omega
      have hreq_self : thrEntReq (decide (t.val < W)) (progEmits final.history (thr r t.val)).length = rnd := by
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
      have hcta : ∀ r' : Fin W, progEmits final.history (cta r' 0) = progEmits s.history (cta r' 0) := by
        intro r'; rw [hpe, if_neg (thr_ne_cta r r' 0 t.val), List.append_nil]
      have hent : ∀ r' : Fin W, entCount final.history r' = entCount s.history r' := fun r' => by
        unfold entCount; rw [hcta]
      change (s.mem.cell (extW r)).readAs .nat = some old at hread
      have hval := si.extVal r; rw [hread, Option.some.injEq] at hval
      have hext : ∀ r' : Fin W, extCount T final.history r' = extCount T s.history r' + if r' = r then 1 else 0 := by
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
      have hpub : ∀ x y : Fin W, thrPubs final.history x y = thrPubs s.history x y := by
        intro x y; unfold thrPubs; rw [countP_step hpe]
        split <;> simp [emitE, pubS_thr]
      have hcon : ∀ x y : Fin W, thrCons final.history x y = thrCons s.history x y := by
        intro x y; unfold thrCons; rw [countP_step hpe]
        split <;> simp [emitE, conS_thr]
      have hreq_self : thrEntReq (decide (t.val < W)) (progEmits final.history (thr r t.val)).length =
          thrEntReq (decide (t.val < W)) (progEmits s.history (thr r t.val)).length := by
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
      have hcta : ∀ r' : Fin W, progEmits final.history (cta r' 0) = progEmits s.history (cta r' 0) := by
        intro r'; rw [hpe, if_neg (thr_ne_cta r r' 0 t.val), List.append_nil]
      have hent : ∀ r' : Fin W, entCount final.history r' = entCount s.history r' := fun r' => by
        unfold entCount; rw [hcta]
      have hext : ∀ (r' : Fin W) t', thrExitCount final.history r' t' = thrExitCount s.history r' t' := by
        intro r' t'; unfold thrExitCount; rw [countP_step hpe]
        split <;> simp [emitE, threadExit, pubE_thr, pubS_thr]
      have hpub : ∀ x y : Fin W, thrPubs final.history x y = thrPubs s.history x y + if x = r ∧ y = t then 1 else 0 := by
        intro x y; unfold thrPubs; rw [countP_step hpe]
        by_cases hxy : x = r ∧ y = t
        · obtain ⟨rfl, rfl⟩ := hxy; simp [pubE_thr, pubS_thr, emitE]
        · have hne : thr r t.val ≠ thr x y.val := fun h => by
            obtain ⟨h1, h2⟩ := thr_inj.mp h; exact hxy ⟨h1.symm, Fin.ext h2.symm⟩
          simp [hne, hxy]
      have hcon : ∀ x y : Fin W, thrCons final.history x y = thrCons s.history x y := by
        intro x y; unfold thrCons; rw [countP_step hpe]
        split <;> simp [pubE_thr, pubS_thr, conS_thr, emitE]
      have h0 := si.padVal t r; rw [hread, Option.some.injEq] at h0
      have heq : thrPubs s.history r t = thrCons s.history t r := by have := si.padLo t r; omega
      have hreq_self : thrEntReq (decide (t.val < W)) (progEmits final.history (thr r t.val)).length =
          thrEntReq (decide (t.val < W)) (progEmits s.history (thr r t.val)).length := by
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
      have hcta : ∀ r' : Fin W, progEmits final.history (cta r' 0) = progEmits s.history (cta r' 0) := by
        intro r'; rw [hpe, if_neg (thr_ne_cta r r' 0 t.val), List.append_nil]
      have hent : ∀ r' : Fin W, entCount final.history r' = entCount s.history r' := fun r' => by
        unfold entCount; rw [hcta]
      have hext : ∀ (r' : Fin W) t', thrExitCount final.history r' t' = thrExitCount s.history r' t' := by
        intro r' t'; unfold thrExitCount; rw [countP_step hpe]
        split <;> simp [emitE, threadExit, conE_thr, conS_thr]
      have hcon : ∀ x y : Fin W, thrCons final.history x y = thrCons s.history x y + if x = r ∧ y = t then 1 else 0 := by
        intro x y; unfold thrCons; rw [countP_step hpe]
        by_cases hxy : x = r ∧ y = t
        · obtain ⟨rfl, rfl⟩ := hxy; simp [conE_thr, conS_thr, emitE]
        · have hne : thr r t.val ≠ thr x y.val := fun h => by
            obtain ⟨h1, h2⟩ := thr_inj.mp h; exact hxy ⟨h1.symm, Fin.ext h2.symm⟩
          simp [hne, hxy]
      have hpub : ∀ x y : Fin W, thrPubs final.history x y = thrPubs s.history x y := by
        intro x y; unfold thrPubs; rw [countP_step hpe]
        split <;> simp [conE_thr, conS_thr, pubS_thr, emitE]
      have h0 := si.padVal r t; rw [hread, Option.some.injEq] at h0
      have heq : thrPubs s.history t r = thrCons s.history r t + 1 := by have := si.padLo r t; omega
      have hreq_self : thrEntReq (decide (t.val < W)) (progEmits final.history (thr r t.val)).length =
          thrEntReq (decide (t.val < W)) (progEmits s.history (thr r t.val)).length := by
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
      have hent : ∀ r' : Fin W, entCount final.history r' = entCount s.history r' := fun r' => by
        unfold entCount; rw [countP_step hpe]; split
        · simp only [Nat.add_eq_left, List.countP_eq_zero, decide_eq_true_eq]
          intro z hz he; subst he; exact (hno _ hz).1 _ rfl _ rfl
        · rfl
      have hext : ∀ (r' : Fin W) t', thrExitCount final.history r' t' = thrExitCount s.history r' t' := fun r' t' => by
        unfold thrExitCount; rw [countP_step hpe]; split
        · simp only [Nat.add_eq_left, List.countP_eq_zero, decide_eq_true_eq]
          intro z hz he; subst he; exact (hno _ hz).1 _ rfl _ rfl
        · rfl
      have hpub : ∀ x y : Fin W, thrPubs final.history x y = thrPubs s.history x y := fun x y => by
        unfold thrPubs; rw [countP_step hpe]; split
        · simp only [Nat.add_eq_left, List.countP_eq_zero, decide_eq_true_eq]
          intro z hz he; subst he; exact (hno _ hz).1 _ rfl _ rfl
        · rfl
      have hcon : ∀ x y : Fin W, thrCons final.history x y = thrCons s.history x y := fun x y => by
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
    StateInv W T f.mem f.history := by
  have go : ∀ {s u : Config Nat} {cs}, Run (d2Launch P (perThreadComp T hT P) reach w) s cs u →
      ∀ {sched0}, Run (d2Launch P (perThreadComp T hT P) reach w)
        ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched0 s →
      StateInv W T s.mem s.history → StateInv W T u.mem u.history := by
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

/-- History facts recorded at every firing point of a per-thread run. -/
structure PTHistInv (W T : Nat) (h : History) : Prop where
  conFire : ∀ i (d s : Fin W), h[i]? = some (.issued (thr d s.val) (conE_thr d s)) →
    thrPubs (h.take i) s d = thrCons (h.take i) d s + 1
  pubDone : ∀ i (d s : Fin W), h[i]? = some (.issued (thr s d.val) (pubS_thr s d)) →
    thrPubs (h.take (i + 1)) s d = thrCons (h.take (i + 1)) d s + 1
  ctaExitFire : ∀ i (r : Fin W) (rnd : Nat),
    h[i]? = some (.issued (cta r 0) (emitE (cta r 0) (ctaExit perCta (cta0Cta r) rnd T))) →
    rnd * T ≤ extCount T (h.take i) r ∧
    ∀ t : Fin T, thrExitCount (h.take i) r t.val ≤ entCount (h.take i) r
  thrEntryFire : ∀ i (r : Fin W) (t : Fin T) (rnd : Nat),
    h[i]? = some (.issued (thr r t.val) (emitE (thr r t.val) (threadEntry perCta (cta0Cta r) rnd))) →
    rnd ≤ entCount (h.take i) r

section histInv
variable {T : Nat} {hT : W ≤ T} {P : Params W} {reach : ShmemReach} {w : CellWrites}

theorem ptHistInv_step {init : DistState} {sched : Schedule} {s u : Config Nat} {c : Choice}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched s)
    (si : StateInv W T s.mem s.history) (hi : PTHistInv W T s.history)
    (mv : step (d2Launch P (perThreadComp T hT P) reach w) s c u) :
    PTHistInv W T u.history := by
  have su := stateInv_step run si mv
  have hbound : ∀ r : Fin W, ∀ t : Fin T, thrExitCount s.history r t.val ≤ entCount s.history r := by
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
          simp [emitE, ctaExit, threadEntry, conE_thr, pubS_thr] at hj2)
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
          simp [emitE, conE_thr] at hj2
      · simp only [hhist] at he ⊢
        rcases hist_ext he with ⟨h1, -, h3⟩ | ⟨j, rfl, hj⟩
        · rw [h3]; exact hi.pubDone i d e h1
        · obtain ⟨hj1, hj2⟩ := List.getElem?_eq_some_iff.mp hj
          simp only [List.length_singleton] at hj1; obtain rfl : j = 0 := by omega
          simp [emitE, pubS_thr] at hj2
      · simp only [hhist] at he ⊢
        rcases hist_ext he with ⟨h1, h2, -⟩ | ⟨j, rfl, hj⟩
        · rw [h2]; exact hi.ctaExitFire i r rnd h1
        · obtain ⟨hj1, hj2⟩ := List.getElem?_eq_some_iff.mp hj
          simp only [List.length_singleton] at hj1; obtain rfl : j = 0 := by omega
          simp only [List.getElem_cons_zero, Occurrence.issued.injEq, cta0_eq, emitE,
            Emission.mk.injEq, ctaExit, Event.wait.injEq] at hj2
          obtain ⟨hr, -, ⟨-, -, hmul, -⟩, -⟩ := hj2; subst hr
          have hTpos : 0 < T := lt_of_lt_of_le (Nat.zero_lt_of_lt r0.isLt) hT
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
          simp [emitE, conE_thr] at hj2
      · simp only [hhist] at he ⊢
        rcases hist_ext he with ⟨h1, -, h3⟩ | ⟨j, rfl, hj⟩
        · rw [h3]; exact hi.pubDone i d e h1
        · obtain ⟨hj1, hj2⟩ := List.getElem?_eq_some_iff.mp hj
          simp only [List.length_singleton] at hj1; obtain rfl : j = 0 := by omega
          simp [emitE, pubS_thr] at hj2
      · simp only [hhist] at he ⊢
        rcases hist_ext he with ⟨h1, h2, -⟩ | ⟨j, rfl, hj⟩
        · rw [h2]; exact hi.ctaExitFire i r rnd h1
        · obtain ⟨hj1, hj2⟩ := List.getElem?_eq_some_iff.mp hj
          simp only [List.length_singleton] at hj1; obtain rfl : j = 0 := by omega
          simp [emitE, ctaExit, (thr_ne_cta r0 r 0 t0.val)] at hj2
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
          simp [emitE, threadEntry, ctaExit, conE_thr, pubS_thr, thr_ne_cta] at hj2)
    · -- pub CAS
      obtain ⟨-, hmem, hhist⟩ := fireGroup_cas events
      rw [show (d2Launch P (perThreadComp T hT P) reach w).cells = w from rfl] at hmem
      refine ⟨fun i d e he => ?_, fun i d e he => ?_, fun i r rnd he => ?_, fun i r t rnd he => ?_⟩
      · simp only [hhist] at he ⊢
        rcases hist_ext he with ⟨h1, h2, -⟩ | ⟨j, rfl, hj⟩
        · rw [h2]; exact hi.conFire i d e h1
        · obtain ⟨hj1, hj2⟩ := List.getElem?_eq_some_iff.mp hj
          simp only [List.length_cons, List.length_nil] at hj1
          interval_cases j <;> simp [conE_thr, emitE] at hj2
      · simp only [hhist] at he ⊢
        rcases hist_ext he with ⟨h1, -, h3⟩ | ⟨j, rfl, hj⟩
        · rw [h3]; exact hi.pubDone i d e h1
        · obtain ⟨hj1, hj2⟩ := List.getElem?_eq_some_iff.mp hj
          simp only [List.length_cons, List.length_nil] at hj1
          interval_cases j
          · simp [pubS_thr, emitE] at hj2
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
          interval_cases j <;> simp [ctaExit, emitE, thr_ne_cta] at hj2
      · simp only [hhist] at he ⊢
        rcases hist_ext he with ⟨h1, h2, -⟩ | ⟨j, rfl, hj⟩
        · rw [h2]; exact hi.thrEntryFire i r t rnd h1
        · obtain ⟨hj1, hj2⟩ := List.getElem?_eq_some_iff.mp hj
          simp only [List.length_cons, List.length_nil] at hj1
          interval_cases j <;> simp [threadEntry, emitE, flag, perCta] at hj2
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
          · simp [conE_thr, emitE] at hj2
      · simp only [hhist] at he ⊢
        rcases hist_ext he with ⟨h1, -, h3⟩ | ⟨j, rfl, hj⟩
        · rw [h3]; exact hi.pubDone i d e h1
        · obtain ⟨hj1, hj2⟩ := List.getElem?_eq_some_iff.mp hj
          simp only [List.length_cons, List.length_nil] at hj1
          interval_cases j <;> simp [pubS_thr, emitE] at hj2
      · simp only [hhist] at he ⊢
        rcases hist_ext he with ⟨h1, h2, -⟩ | ⟨j, rfl, hj⟩
        · rw [h2]; exact hi.ctaExitFire i r rnd h1
        · obtain ⟨hj1, hj2⟩ := List.getElem?_eq_some_iff.mp hj
          simp only [List.length_cons, List.length_nil] at hj1
          interval_cases j <;> simp [ctaExit, emitE, thr_ne_cta] at hj2
      · simp only [hhist] at he ⊢
        rcases hist_ext he with ⟨h1, h2, -⟩ | ⟨j, rfl, hj⟩
        · rw [h2]; exact hi.thrEntryFire i r t rnd h1
        · obtain ⟨hj1, hj2⟩ := List.getElem?_eq_some_iff.mp hj
          simp only [List.length_cons, List.length_nil] at hj1
          interval_cases j <;> simp [threadEntry, emitE, flag, perCta] at hj2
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
    PTHistInv W T f.history := by
  have go : ∀ {s u : Config Nat} {cs}, Run (d2Launch P (perThreadComp T hT P) reach w) s cs u →
      ∀ {sched0}, Run (d2Launch P (perThreadComp T hT P) reach w)
        ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched0 s →
      PTHistInv W T s.history → PTHistInv W T u.history := by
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

#axiomsClean pt_seg_writes
/--
info: Trust assumptions used by pt_seg_writes:
  none
-/
#guard_msgs in
#print_trust_assumptions pt_seg_writes
#axiomsClean entW_not_seg
/--
info: Trust assumptions used by entW_not_seg:
  none
-/
#guard_msgs in
#print_trust_assumptions entW_not_seg
#axiomsClean extW_not_seg
/--
info: Trust assumptions used by extW_not_seg:
  none
-/
#guard_msgs in
#print_trust_assumptions extW_not_seg
#axiomsClean pt_flag_not_seg
/--
info: Trust assumptions used by pt_flag_not_seg:
  none
-/
#guard_msgs in
#print_trust_assumptions pt_flag_not_seg
#axiomsClean entW_ne_flag
/--
info: Trust assumptions used by entW_ne_flag:
  none
-/
#guard_msgs in
#print_trust_assumptions entW_ne_flag
#axiomsClean extW_ne_flag
/--
info: Trust assumptions used by extW_ne_flag:
  none
-/
#guard_msgs in
#print_trust_assumptions extW_ne_flag
#axiomsClean pt_group_cases
/--
info: Trust assumptions used by pt_group_cases:
  none
-/
#guard_msgs in
#print_trust_assumptions pt_group_cases
#axiomsClean thrEntry_at
/--
info: Trust assumptions used by thrEntry_at:
  none
-/
#guard_msgs in
#print_trust_assumptions thrEntry_at
#axiomsClean thrEntReq_step_nonEntry
/--
info: Trust assumptions used by thrEntReq_step_nonEntry:
  none
-/
#guard_msgs in
#print_trust_assumptions thrEntReq_step_nonEntry
#axiomsClean pubS_thr_eq
/--
info: Trust assumptions used by pubS_thr_eq:
  none
-/
#guard_msgs in
#print_trust_assumptions pubS_thr_eq
#axiomsClean conS_thr_eq
/--
info: Trust assumptions used by conS_thr_eq:
  none
-/
#guard_msgs in
#print_trust_assumptions conS_thr_eq
#axiomsClean conE_thr_eq
/--
info: Trust assumptions used by conE_thr_eq:
  none
-/
#guard_msgs in
#print_trust_assumptions conE_thr_eq
#axiomsClean stateInv_step
/--
info: Trust assumptions used by stateInv_step:
  none
-/
#guard_msgs in
#print_trust_assumptions stateInv_step
#axiomsClean stateInv_run
/--
info: Trust assumptions used by stateInv_run:
  none
-/
#guard_msgs in
#print_trust_assumptions stateInv_run
#axiomsClean ptHistInv_step
/--
info: Trust assumptions used by ptHistInv_step:
  none
-/
#guard_msgs in
#print_trust_assumptions ptHistInv_step
#axiomsClean ptHistInv_run
/--
info: Trust assumptions used by ptHistInv_run:
  none
-/
#guard_msgs in
#print_trust_assumptions ptHistInv_run

end VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.PerThreadBehaves
