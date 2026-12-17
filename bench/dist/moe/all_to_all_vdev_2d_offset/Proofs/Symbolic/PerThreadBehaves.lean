import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.Symbolic.PerThreadBehavesOrder
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.Symbolic.PerThreadBehavesProgress
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.Symbolic.PerThreadBehavesWrites

/-! D2 per-thread SIMT regions satisfy the metadata component contract for every W ≤ T. -/
namespace VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.PerThreadBehaves
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.RegionHandoff
open PlanLaunch OffsetLayout Symbolic.LaunchModel Symbolic.FixedPart Symbolic.Collapsed Symbolic.PerThreadModel
attribute [local instance] Classical.propDecidable
variable {W : Nat}

/-! ## 8. `perThread_drfWithin`, `perThread_before`, and `perThread_behaves` -/

section behaves
variable {T : Nat} {hT : W ≤ T} {P : Params W} {reach : ShmemReach} {w : CellWrites}

theorem pt_first_len {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    {r : Fin W} {j : Nat} (hj : FirstArrival f.history r j) :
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
    (hc : CompOcc W h i) {r : Fin W} (ho : o.owner = cta r 0) (hj : FirstArrival h r j) : i < j := by
  obtain ⟨o', ho', hown⟩ := hc
  rw [hi] at ho'; cases ho'
  rcases hown with hl | ⟨r', hra, hno⟩
  · rw [ho, ctaOf_cta] at hl; cases hl
  · rw [ho, cta0_eq] at hra; subst hra
    by_contra hge; exact hno j (by omega) hj

theorem pt_compOcc_cta0_len {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    {i : Nat} {o : Occurrence} (hi : f.history[i]? = some o) (hc : CompOcc W f.history i)
    {r : Fin W} (ho : o.owner = cta r 0) :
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
    {i : Nat} {r : Fin W} {R wr : Set Addr} (hi : f.history[i]? = some (.segment (cta r 0) R wr))
    (hle : (progEmits (f.history.take i) (cta r 0)).length ≤ 6) :
    (R = ∅ ∧ wr = ∅) ∨
      (R = scanR P r ∧ wr = scanW P r ∧ (progEmits (f.history.take i) (cta r 0)).length = 6) := by
  obtain ⟨pl, pc, σ, hpl, -, hpref, hR, hW⟩ :=
    segInv_run (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P)) run i _ R wr hi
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
    {i : Nat} {r : Fin W} {t : Fin T} {R wr : Set Addr}
    (hi : f.history[i]? = some (.segment (thr r t.val) R wr)) :
    (R = ∅ ∧ wr = ∅) ∨
      (R = exSrc P r '' exWThread T P r t.val ∧ wr = exWThread T P r t.val ∧
        (progEmits (f.history.take i) (thr r t.val)).length = exitPos (decide (t.val < W)) 2) := by
  obtain ⟨pl, pc, σ, hpl, hle, hpref, hR, hW⟩ :=
    segInv_run (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P)) run i _ R wr hi
  rw [plan_thr r t.isLt] at hpl; cases hpl
  dsimp only [threadPlan] at hle hpref hR hW
  subst hR; subst hW
  by_cases ht2 : t.val < W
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
    {i : Nat} {o : Occurrence} (hi : f.history[i]? = some o) (hc : CompOcc W f.history i)
    {p : Addr} {k : AccessKind} {mo : Mode} (hacc : o.access p k mo) :
    -- 1. Handoff word access (atomic GPU, same rank `r`)
    ((∃ r : Fin W, o.owner.rankOf = r.val ∧ (p = entW r ∨ p = extW r) ∧ ∃ sem, mo = .atomic .gpu sem) ∨
     -- 2. K11 flag access (atomic sys, by `thr`)
     (∃ r : Fin W, ∃ t : Fin W, o.owner = thr r t.val ∧ p.region = "signal_pad" ∧
       (∃ sem, mo = .atomic .sys sem) ∧
       (k.writes = Bool.true →
         (o = .issued (thr r t.val) (pubS_thr r t) ∧ p = flag t r) ∨
         (o = .issued (thr r t.val) (conS_thr r t) ∧ p = flag r t))) ∨
     -- 3. Exchange load (`in_splits` or `in_offset`, plain load)
     (∃ r : Fin W, ∃ t : Fin T, o.program? = some (thr r t.val) ∧ k = .load ∧
       (p.region = "in_splits" ∨ p.region = "in_offset"))) ∨
    -- 4. Exchange store (`out_splits` or `source_offset`, plain store, at `exitPos _ 2`)
    ((∃ r : Fin W, ∃ t : Fin T, o.program? = some (thr r t.val) ∧ k = .store ∧
       p ∈ exWThread T P r t.val ∧
       (progEmits (f.history.take (i + 1)) (thr r t.val)).length = exitPos (decide (t.val < W)) 2 ∧
       (p.region = "out_splits" ∨ p.region = "source_offset")) ∨
     -- 5. Scan load (`out_splits`, plain load, at 6 emits of `cta r 0`)
     (∃ r : Fin W, o.program? = some (cta r 0) ∧ o.owner = cta r 0 ∧ k = .load ∧
       p ∈ scanR P r ∧ (progEmits (f.history.take i) (cta r 0)).length = 6 ∧
       p.region = "out_splits") ∨
     -- 6. Scan store (`local_split_offset`, plain store, at 6 emits of `cta r 0`)
     (∃ r : Fin W, o.program? = some (cta r 0) ∧ o.owner = cta r 0 ∧ k = .store ∧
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
    · have hlen1 : (progEmits (f.history.take (i + 1)) (thr r t.val)).length = exitPos (decide (t.val < W)) 2 := by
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
    (hci : CompOcc W f.history i) (hcj : CompOcc W f.history j)
    (hax : x.access p k mo) (hay : y.access p k' mo')
    (hw : k.writes = Bool.true ∨ k'.writes = Bool.true)
    (hna : ¬ Mode.AtomicFor x.owner y.owner mo mo') :
    HB (d2Launch P (perThreadComp T hT P) reach w) f.history p i j := by
  have c1 := pt_compOcc_acc run hx hci hax
  have c2 := pt_compOcc_acc run hy hcj hay
  have hreg_handoff : ∀ r : Fin W, (p = entW r ∨ p = extW r) → p.region = "simt_region_handoff" := by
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
    (hi : f.history[i]? = some o) (hc : CompOcc W f.history i) (hacc : o.access p k mo)
    (r : Fin W) (hsp : p.space = .global r.val)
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

/-- **The per-thread component meets `Meta.Behaves` for every `T ≥ W`,
every `P`, every `reach`, and every `w`.** -/
theorem perThread_behaves (T : Nat) (hT : W ≤ T) (P : Params W) (reach : ShmemReach) (w : CellWrites) :
    (perThreadComp T hT P).Behaves P reach w where
  toStructural := perThread_structural T hT P
  noFault _ hpre _ _ run := perThread_noFault hpre run
  drfWithin _ hpre _ _ run := perThread_drfWithin hpre run
  writesIn _ _ _ _ run := perThread_writesIn run
  before _ hpre _ _ run := perThread_before hpre run
  progress _ hpre _ _ run := perThread_progress hpre run

end behaves

#axiomsClean pt_first_len
/--
info: Trust assumptions used by pt_first_len:
  none
-/
#guard_msgs in
#print_trust_assumptions pt_first_len
#axiomsClean pt_compOcc_cta0_lt
/--
info: Trust assumptions used by pt_compOcc_cta0_lt:
  none
-/
#guard_msgs in
#print_trust_assumptions pt_compOcc_cta0_lt
#axiomsClean pt_compOcc_cta0_len
/--
info: Trust assumptions used by pt_compOcc_cta0_len:
  none
-/
#guard_msgs in
#print_trust_assumptions pt_compOcc_cta0_len
#axiomsClean pt_cta0_seg_pos
/--
info: Trust assumptions used by pt_cta0_seg_pos:
  none
-/
#guard_msgs in
#print_trust_assumptions pt_cta0_seg_pos
#axiomsClean pt_thr_seg_pos
/--
info: Trust assumptions used by pt_thr_seg_pos:
  none
-/
#guard_msgs in
#print_trust_assumptions pt_thr_seg_pos
#axiomsClean pt_compOcc_acc
/--
info: Trust assumptions used by pt_compOcc_acc:
  none
-/
#guard_msgs in
#print_trust_assumptions pt_compOcc_acc
#axiomsClean perThread_drfWithin
/--
info: Trust assumptions used by perThread_drfWithin:
  none
-/
#guard_msgs in
#print_trust_assumptions perThread_drfWithin
#axiomsClean perThread_before
/--
info: Trust assumptions used by perThread_before:
  none
-/
#guard_msgs in
#print_trust_assumptions perThread_before
#axiomsClean perThread_behaves
/--
info: Trust assumptions used by perThread_behaves:
  none
-/
#guard_msgs in
#print_trust_assumptions perThread_behaves

end VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.PerThreadBehaves
