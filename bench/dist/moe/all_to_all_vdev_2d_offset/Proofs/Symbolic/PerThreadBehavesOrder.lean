import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.Symbolic.PerThreadBehavesState

/-! Per-thread A14 handoffs and K11 happens-before paths between ranks. -/
namespace VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.PerThreadBehaves
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.RegionHandoff
open PlanLaunch OffsetLayout Symbolic.LaunchModel Symbolic.FixedPart Symbolic.Collapsed Symbolic.PerThreadModel
attribute [local instance] Classical.propDecidable
variable {W : Nat}

/-! ## 7. Handoff & flag reads-from chains (`HB`) -/

section hb
variable {T : Nat} {hT : W ≤ T} {P : Params W} {reach : ShmemReach} {w : CellWrites}

/-- Every occurrence in any reachable history extends release sequences on the A14 handoff words
`entW r` and `extW r` (only GPU-release adds write them). -/
theorem handoffRel_run {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    {k : Nat} {x : Occurrence} (hx : f.history[k]? = some x) (r : Fin W) :
    x.extendsRelease (.word (entW r)) ∧ x.extendsRelease (.word (extW r)) := by
  have inv := plan_inv (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P)) run
  cases x with
  | segment a R wr =>
    obtain ⟨pl, pc, σ, hpl, -, -, -, hW⟩ :=
      segInv_run (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P)) run k a R wr hx
    have hseg : segAt pl pc = ((d2Launch P (perThreadComp T hT P) reach w).program a).segment pc := by
      rw [seg_eq, hpl]; rfl
    constructor <;> (intro kd mo hacc hw; exfalso)
    · have hm : entW r ∈ wr := by cases kd <;> cases mo <;> simp [Occurrence.access, AccessKind.writes] at hacc hw ⊢; exact hacc
      rw [hW, hseg] at hm; exact entW_not_seg a pc σ r hm
    · have hm : extW r ∈ wr := by cases kd <;> cases mo <;> simp [Occurrence.access, AccessKind.writes] at hacc hw ⊢; exact hacc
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
    cases hb : ctaOf W b with
    | none =>
      cases hth : thrOf W T b with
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
    {r : Fin W} {t rnd i j : Nat} (hlt : i < j)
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
    {r : Fin W} {t rnd i j : Nat} (hlt : i < j)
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
    {i : Nat} {o : Occurrence} (hi : f.history[i]? = some o) {d s : Fin W} {kind : AccessKind} {m : Mode}
    (hacc : o.access (flag d s) kind m) (hk : kind.writes = Bool.true) :
    o = .issued (thr s d.val) (pubS_thr s d) ∨ o = .issued (thr d s.val) (conS_thr d s) := by
  have inv := plan_inv (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P)) run
  cases o with
  | segment a R wr =>
    obtain ⟨pl, pc, σ, hpl, -, -, -, hW⟩ :=
      segInv_run (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P)) run i a R wr hi
    have hw : flag d s ∈ wr := by cases kind <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hk ⊢; exact hacc
    have hseg : segAt pl pc = ((d2Launch P (perThreadComp T hT P) reach w).program a).segment pc := by rw [seg_eq, hpl]; rfl
    rw [hW, hseg] at hw; exact absurd hw (pt_flag_not_seg a pc σ d s)
  | delivered a tr st =>
    obtain ⟨r', pid, j, -, -, -, rfl, -⟩ := delivered_classify (perThread_structural T hT P) run hi
    rcases complete_access hacc with ⟨-, hq⟩ | ⟨rfl, -⟩
    · simp [getT, recvCell, flag] at hq
    · simp [AccessKind.writes] at hk
  | issued b x =>
    obtain ⟨pl, hpl, hxf⟩ := issued_mem_flat inv hi
    cases hb : ctaOf W b with
    | none =>
      cases hth : thrOf W T b with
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

theorem thrPubs_mono (h : History) (s d : Fin W) {a b : Nat} (hab : a ≤ b) :
    thrPubs (h.take a) s d ≤ thrPubs (h.take b) s d := by
  unfold thrPubs; exact ((List.IsPrefix.filterMap _ (List.take_prefix_take_left hab)).sublist).countP_le

theorem thrCons_mono (h : History) (d s : Fin W) {a b : Nat} (hab : a ≤ b) :
    thrCons (h.take a) d s ≤ thrCons (h.take b) d s := by
  unfold thrCons; exact ((List.IsPrefix.filterMap _ (List.take_prefix_take_left hab)).sublist).countP_le

theorem thrPubs_at {h : History} {i : Nat} {s d : Fin W} (hi : h[i]? = some (.issued (thr s d.val) (pubS_thr s d))) :
    thrPubs (h.take (i + 1)) s d = thrPubs (h.take i) s d + 1 := by
  unfold thrPubs; rw [progEmits_issued hi]; simp

theorem thrCons_at {h : History} {i : Nat} {d s : Fin W} (hi : h[i]? = some (.issued (thr d s.val) (conS_thr d s))) :
    thrCons (h.take (i + 1)) d s = thrCons (h.take i) d s + 1 := by
  unfold thrCons; rw [progEmits_issued hi]; simp

/-- Flag reads-from on `flag d s`: `pubS_thr s d` (`.atomic .sys .release`) → `conE_thr d s`
(`.atomic .sys .acquire`). -/
theorem readsFrom_flag_thr {init : DistState} (hpre : D2Pre P init) {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    {d s : Fin W} {i1 i2 : Nat}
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

theorem hb_sync_thr {h : History} {q : Addr} {d s : Fin W} {i1 i2 : Nat}
    (h1 : h[i1]? = some (.issued (thr s d.val) (pubS_thr s d)))
    (h2 : h[i2]? = some (.issued (thr d s.val) (conE_thr d s)))
    (rf : ReadsFrom h i1 i2 (.word (flag d s))) :
    HB (d2Launch P (perThreadComp T hT P) reach w) h q i1 i2 :=
  SyncEdge.hb_of_readsFrom (rel := (thr s d.val, (pubS_thr s d).event))
    (acq := (thr d s.val, (conE_thr d s).event))
    ⟨_, _, _, rfl, rfl, ⟨rfl, rfl, trivial, trivial⟩⟩
    (by simp [h1, Occurrence.event?, pubS_thr, emitE])
    (by simp [h2, Occurrence.event?, conE_thr, emitE]) rfl rf

theorem thrEmList_exitPos (T : Nat) (r : Fin W) (t rnd : Nat) (hrnd : rnd = 1 ∨ rnd = 2 ∨ rnd = 3) :
    (thrEmList T r t)[exitPos (decide (t < W)) rnd]? =
      some (emitE (thr r t) (threadExit perCta (cta0Cta r))) := by
  by_cases ht : t < W <;> rcases hrnd with rfl | rfl | rfl <;>
    simp [thrEmList, thrK11Em, exitPos, ht]

theorem thrEmList_entPos (T : Nat) (r : Fin W) (t rnd : Nat) (hrnd : rnd = 1 ∨ rnd = 2 ∨ rnd = 3) :
    (thrEmList T r t)[entPos (decide (t < W)) rnd]? =
      some (emitE (thr r t) (threadEntry perCta (cta0Cta r) rnd)) := by
  by_cases ht : t < W <;> rcases hrnd with rfl | rfl | rfl <;>
    simp [thrEmList, thrK11Em, entPos, ht]

theorem cta0EmList_ent_at (T : Nat) (r : Fin W) (rnd : Nat) (hrnd : rnd = 1 ∨ rnd = 2 ∨ rnd = 3) :
    (cta0EmList T r)[2 * (rnd - 1)]? = some (emitE (cta r 0) (ctaEntry perCta (cta0Cta r))) := by
  rcases hrnd with rfl | rfl | rfl <;> rfl

theorem cta0EmList_exit_at (T : Nat) (r : Fin W) (rnd : Nat) (hrnd : rnd = 1 ∨ rnd = 2 ∨ rnd = 3) :
    (cta0EmList T r)[2 * rnd - 1]? = some (emitE (cta r 0) (ctaExit perCta (cta0Cta r) rnd T)) := by
  rcases hrnd with rfl | rfl | rfl <;> rfl

/-- **Pigeonhole join:** When `cta r 0` fires `ctaExit rnd T` at `j` (`rnd ∈ {1, 2, 3}`), every
thread `t : Fin T` has ALREADY fired its `rnd`-th `threadExit` at some `i < j` with `HB i j`. -/
theorem thrExit_before_ctaExit {init : DistState} (hpre : D2Pre P init) {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    {r : Fin W} {rnd j : Nat} (hrnd : rnd = 1 ∨ rnd = 2 ∨ rnd = 3)
    (hj : f.history[j]? = some (.issued (cta r 0) (emitE (cta r 0) (ctaExit perCta (cta0Cta r) rnd T))))
    (t : Fin T) (q : Addr) :
    ∃ i < j, f.history[i]? = some (.issued (thr r t.val) (emitE (thr r t.val) (threadExit perCta (cta0Cta r)))) ∧
      (progEmits (f.history.take i) (thr r t.val)).length = exitPos (decide (t.val < W)) rnd ∧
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
    have hTpos : 0 < T := lt_of_lt_of_le (Nat.zero_lt_of_lt r.isLt) hT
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
  have hlt_em : exitPos (decide (t.val < W)) rnd < (progEmits (f.history.take j) (thr r t.val)).length := by
    by_cases ht2 : t.val < W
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
  have hilen : (progEmits (f.history.take i) (thr r t.val)).length = exitPos (decide (t.val < W)) rnd := by
    rw [hpi, List.length_take]; omega
  exact ⟨i, hij, hx, hilen, hb_ext_rf run hij hx hj q⟩

/-- When `thr r t.val` fires `threadEntry rnd` at `j` (`rnd ∈ {1, 2, 3}`), `cta r 0` has ALREADY
fired its `rnd`-th `ctaEntry` at some `i < j` with `HB i j`. -/
theorem ctaEntry_before_thrEntry {init : DistState} (hpre : D2Pre P init) {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    {r : Fin W} {t : Fin T} {rnd j : Nat} (hrnd : rnd = 1 ∨ rnd = 2 ∨ rnd = 3)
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
    {r : Fin W} {j : Nat} (hj6 : 6 ≤ (progEmits (f.history.take j) (cta r 0)).length)
    {y : Occurrence} (hy : f.history[j]? = some y) (py : y.program? = some (cta r 0))
    (t : Fin T) (q : Addr) :
    ∃ i < j, f.history[i]? = some (.issued (thr r t.val) (emitE (thr r t.val) (threadExit perCta (cta0Cta r)))) ∧
      (progEmits (f.history.take i) (thr r t.val)).length = exitPos (decide (t.val < W)) 3 ∧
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
    {s d : Fin W} {i : Nat} (hi : f.history[i]? = some (.issued (thr s d.val) (pubS_thr s d)))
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
    {r₁ r₂ : Fin W} {t₁ : Fin T} {i : Nat} {x : Occurrence} (hx : f.history[i]? = some x)
    (px : x.program? = some (thr r₁ t₁.val))
    (hli : (progEmits (f.history.take (i + 1)) (thr r₁ t₁.val)).length ≤ exitPos (decide (t₁.val < W)) 2)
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
emissions, every thread `t : Fin T` on every rank `r' : Fin W` has already exited Region 2
(finished `exchThreadSeg`). -/
theorem k11_order_perThread {init : DistState} (hpre : D2Pre P init) {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    {d : Fin W} (h6 : 6 ≤ (progEmits f.history (cta d 0)).length) (r' : Fin W) (t : Fin T) :
    exitPos (decide (t.val < W)) 2 + 1 ≤ (progEmits f.history (thr r' t.val)).length := by
  -- Find `ctaExit 3 T` of `cta d 0` at `cx3 < f.history.length`.
  obtain ⟨cx3, -, xcx3, hxcx3, hxcx3n, -⟩ :=
    nth_issue (h := f.history) (a := cta d 0) (n := 5) (i := f.history.length) (by rw [List.take_length]; omega)
  rw [prefix_get (pt_pe_cta0_prefix run d f.history.length) (by rw [List.take_length]; omega),
    List.getElem?_append_left (by rw [len_cta0EmList]; omega),
    cta0EmList_exit_at T d 3 (.inr (.inr rfl)), Option.some.injEq] at hxcx3n; subst hxcx3n
  let tr' : Fin T := ⟨r'.val, lt_of_lt_of_le r'.isLt hT⟩
  obtain ⟨e3, -, -, he3len, -⟩ := thrExit_before_ctaExit hpre run (.inr (.inr rfl)) hxcx3 tr' (entW d)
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
  obtain ⟨ce3, -, -, hce3len, -⟩ := ctaEntry_before_thrEntry hpre run (t := td) (.inr (.inr rfl)) hxte3 (entW d)
  obtain ⟨cx2, -, xcx2, hxcx2, hxcx2n, -⟩ :=
    nth_issue (h := f.history) (a := cta r' 0) (n := 3) (i := ce3) (by omega)
  rw [prefix_get (pt_pe_cta0_prefix run r' ce3) (by omega),
    List.getElem?_append_left (by rw [len_cta0EmList]; omega),
    cta0EmList_exit_at T r' 2 (.inr (.inl rfl)), Option.some.injEq] at hxcx2n; subst hxcx2n
  obtain ⟨tx2, -, htx2, htx2len, -⟩ := thrExit_before_ctaExit hpre run (.inr (.inl rfl)) hxcx2 t (entW d)
  have hmono := (progEmits_take_prefix f.history (thr r' t.val) (tx2 + 1)).length_le
  rw [progEmits_issued htx2, List.length_append, List.length_singleton, htx2len] at hmono
  exact hmono

end hb

#axiomsClean handoffRel_run
/--
info: Trust assumptions used by handoffRel_run:
  none
-/
#guard_msgs in
#print_trust_assumptions handoffRel_run
#axiomsClean hb_ent_rf
/--
info: Trust assumptions used by hb_ent_rf:
  none
-/
#guard_msgs in
#print_trust_assumptions hb_ent_rf
#axiomsClean hb_ext_rf
/--
info: Trust assumptions used by hb_ext_rf:
  none
-/
#guard_msgs in
#print_trust_assumptions hb_ext_rf
#axiomsClean pt_hb_po
/--
info: Trust assumptions used by pt_hb_po:
  none
-/
#guard_msgs in
#print_trust_assumptions pt_hb_po
#axiomsClean pt_flag_writer
/--
info: Trust assumptions used by pt_flag_writer:
  none
-/
#guard_msgs in
#print_trust_assumptions pt_flag_writer
#axiomsClean thrPubs_mono
/--
info: Trust assumptions used by thrPubs_mono:
  none
-/
#guard_msgs in
#print_trust_assumptions thrPubs_mono
#axiomsClean thrCons_mono
/--
info: Trust assumptions used by thrCons_mono:
  none
-/
#guard_msgs in
#print_trust_assumptions thrCons_mono
#axiomsClean thrPubs_at
/--
info: Trust assumptions used by thrPubs_at:
  none
-/
#guard_msgs in
#print_trust_assumptions thrPubs_at
#axiomsClean thrCons_at
/--
info: Trust assumptions used by thrCons_at:
  none
-/
#guard_msgs in
#print_trust_assumptions thrCons_at
#axiomsClean readsFrom_flag_thr
/--
info: Trust assumptions used by readsFrom_flag_thr:
  none
-/
#guard_msgs in
#print_trust_assumptions readsFrom_flag_thr
#axiomsClean hb_sync_thr
/--
info: Trust assumptions used by hb_sync_thr:
  none
-/
#guard_msgs in
#print_trust_assumptions hb_sync_thr
#axiomsClean thrEmList_exitPos
/--
info: Trust assumptions used by thrEmList_exitPos:
  none
-/
#guard_msgs in
#print_trust_assumptions thrEmList_exitPos
#axiomsClean thrEmList_entPos
/--
info: Trust assumptions used by thrEmList_entPos:
  none
-/
#guard_msgs in
#print_trust_assumptions thrEmList_entPos
#axiomsClean cta0EmList_ent_at
/--
info: Trust assumptions used by cta0EmList_ent_at:
  none
-/
#guard_msgs in
#print_trust_assumptions cta0EmList_ent_at
#axiomsClean cta0EmList_exit_at
/--
info: Trust assumptions used by cta0EmList_exit_at:
  none
-/
#guard_msgs in
#print_trust_assumptions cta0EmList_exit_at
#axiomsClean thrExit_before_ctaExit
/--
info: Trust assumptions used by thrExit_before_ctaExit:
  none
-/
#guard_msgs in
#print_trust_assumptions thrExit_before_ctaExit
#axiomsClean ctaEntry_before_thrEntry
/--
info: Trust assumptions used by ctaEntry_before_thrEntry:
  none
-/
#guard_msgs in
#print_trust_assumptions ctaEntry_before_thrEntry
#axiomsClean thr_exit3_before_cta0
/--
info: Trust assumptions used by thr_exit3_before_cta0:
  none
-/
#guard_msgs in
#print_trust_assumptions thr_exit3_before_cta0
#axiomsClean pub_to_cta0_hb
/--
info: Trust assumptions used by pub_to_cta0_hb:
  none
-/
#guard_msgs in
#print_trust_assumptions pub_to_cta0_hb
#axiomsClean exch_to_cta0_hb
/--
info: Trust assumptions used by exch_to_cta0_hb:
  none
-/
#guard_msgs in
#print_trust_assumptions exch_to_cta0_hb
#axiomsClean k11_order_perThread
/--
info: Trust assumptions used by k11_order_perThread:
  none
-/
#guard_msgs in
#print_trust_assumptions k11_order_perThread

end VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.PerThreadBehaves
