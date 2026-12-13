import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.Collapsed

/-! # D2 (#184): concrete refutation of `Meta.Behaves.before` without K11 #2's waits

Drops the two consumption CAS waits (`conE`/`conS`) from K11's second call in the collapsed
component `Collapsed.comp` (`k11NoWait`, `compNoK11Wait`):

- `compNoK11Wait_structural`: the mutant still satisfies `Meta.Structural` (and therefore
  `d2_sound`), so the failure is strictly in the run-level obligation `Meta.Behaves.before`.
- `compNoK11Wait_before_fails_from`, `compNoK11Wait_before_fails`: for every `P : Params` with
  `0 < P.E`, every `reach : ShmemReach`, every `w : CellWrites`, and every `init` satisfying
  `D2Pre P init`, an explicit 35-step reachable run completes K11 #1 on both ranks, lets rank 0
  complete K11 #2 (without waiting for rank 1), run `scanSeg P 0`, and fire its first grid arrival
  `gridArrive 0` at history index `j` (`FirstArrival f.history 0 j`), and then runs rank 1's
  `exchSeg P 1` at history index `i` with `j < i`. That segment stores plainly to an `out_splits`
  cell `p` on rank 0 (`p.space = .global 0`, `CompOcc f.history i`), and `¬ HB ... f.history p i j`
  follows immediately from `HB.lt` (`i < j`).
- `compNoK11Wait_not_behaves`: `¬ (compNoK11Wait P).Behaves P reach w` for every `P`, `reach`, and
  `w` (from the 35-step `out_splits` store when `0 < P.E`, and from the 36th step's `pubS 1 0`
  write to `flag 0 1` when `P.E = 0`).
- `p1_noK11Wait_before_fails`, `p1_noK11Wait_not_behaves`: concrete instances on `Collapsed.P1`
  and `ShmemReach.global`.
-/

namespace VeriTile.Bench.AllToAllVdev2DOffset.CollapsedK11Refutation
open VeriTile.Dist VeriTile.Triton PlanLaunch OffsetLayout LaunchModel FixedPart Collapsed
attribute [local instance] Classical.propDecidable

/-! ## 1. The mutant component and `Meta.Structural` -/

/-- K11 without its consumption waits (`conE`/`conS`): publishes to both ranks and runs the closing
`__syncthreads()`, without waiting for peers' publications. -/
def k11NoWait (r : Fin 2) (seg : Segment) (n : Nat) : List Step :=
  [⟨seg, pubE r 0, [pubS r 0]⟩, ⟨idleSeg (cta r 0), pubE r 1, [pubS r 1]⟩] ++
  (barEvs r n).map (ev (cta r 0))

/-- Mutant component: identical to `Collapsed.comp P`, except K11 #2 omits its consumption waits. -/
noncomputable def compNoK11Wait (P : Params) : Meta :=
  { comp P with cta0 := fun r => k11 r (idleSeg (cta r 0)) 1 ++ k11NoWait r (exchSeg P r) 2 }

theorem mem_cta0_noWait {P : Params} {r : Fin 2} {st : Step}
    (h : st ∈ (compNoK11Wait P).cta0 r) : st ∈ (comp P).cta0 r := by
  simp only [compNoK11Wait, comp, k11, k11NoWait, List.mem_append, List.mem_cons,
    List.not_mem_nil, or_false] at h ⊢
  rcases h with h | ((h | h) | h)
  · exact .inl h
  · exact .inr (.inl (.inl h))
  · exact .inr (.inl (.inr (.inl h)))
  · exact .inr (.inr h)

theorem roster_ctaBar_noWait (P : Params) (r : Fin 2) :
    launchRoster (compNoK11Wait P) (ctaBar r) = some [cta r 0] := by
  fin_cases r <;> simp [launchRoster, gridBar, ctaBar, compNoK11Wait, comp]

theorem evsOf_filter_noWait (P : Params) (r : Fin 2) :
    (evsOf ((compNoK11Wait P).cta0 r)).filter isBarEv =
      [.bump ⟨ctaBar r, .add, 1, .atomic .cta .release⟩,
       .wait (ctaBar r) .ge (1 * 1) (.atomic .cta .acquire),
       .bump ⟨ctaBar r, .add, 1, .atomic .cta .release⟩,
       .wait (ctaBar r) .ge (2 * 1) (.atomic .cta .acquire)] := by
  simp [evsOf, flat, compNoK11Wait, k11, k11NoWait, Step.emits, ev, barEvs,
    VeriTile.Dist.Frontend.TritonDist.LanguageExtra.Barrier.events, pubE, pubS,
    conE, conS, emitE, isBarEv, isBarC, Event.bump?, ctaBar]

theorem compNoK11Wait_sound (P : Params) : (compNoK11Wait P).Sound where
  cta0 r st hst := (comp_sound P).cta0 r st (mem_cta0_noWait hst)
  cta0Barriers r := by
    apply barrierOk_of_filter
    rw [evsOf_filter_noWait]
    exact ctaSkel_ok (roster_ctaBar_noWait P r)
  cta0Last r := (comp_sound P).cta0Last r
  lanes a pl ha hpl := (comp_sound P).lanes a pl ha hpl

/-- The mutant component still satisfies `Meta.Structural`. -/
theorem compNoK11Wait_structural (P : Params) : (compNoK11Wait P).Structural where
  sound := compNoK11Wait_sound P
  lanesNoTransfer a pl ha hpl := (comp_structural P).lanesNoTransfer a pl ha hpl

/-! ## 2. Step-building helpers for the concrete 35-step run -/

section run
variable {P : Params} {reach : ShmemReach} {w : CellWrites}

private noncomputable abbrev L (P : Params) (reach : ShmemReach) (w : CellWrites) : Launch Nat :=
  d2Launch P (compNoK11Wait P) reach w

/-- History `h` contains no first-grid-arrival bump of CTA 0 on rank `r`. -/
private def NoGridArrive (h : History) (r : Fin 2) : Prop :=
  ∀ o ∈ h, o.event? ≠ some (cta r 0, .bump (gridArrive r))

private theorem noGridArrive_not_first {h : History} {r : Fin 2} (hng : NoGridArrive h r)
    (k : Nat) : ¬ FirstArrival h r k := by
  intro hfa
  obtain ⟨o, ho, hoe⟩ := Option.bind_eq_some_iff.mp hfa.1
  exact hng o (List.mem_of_getElem? ho) hoe

private theorem noGridArrive_append {h1 h2 : History} {r : Fin 2}
    (h1' : NoGridArrive h1 r) (h2' : NoGridArrive h2 r) : NoGridArrive (h1 ++ h2) r := by
  intro o ho
  rcases List.mem_append.mp ho with ho | ho
  · exact h1' o ho
  · exact h2' o ho

private theorem firstArrival_append {h extra : History} {r : Fin 2} {j : Nat}
    (hj : FirstArrival h r j) : FirstArrival (h ++ extra) r j := by
  have hjlt : j < h.length := by
    obtain ⟨o, ho, -⟩ := Option.bind_eq_some_iff.mp hj.1
    exact (List.getElem?_eq_some_iff.mp ho).1
  refine ⟨?_, fun k hk => ?_⟩
  · rw [List.getElem?_append_left hjlt]; exact hj.1
  · rw [List.getElem?_append_left (by omega)]; exact hj.2 k hk

private theorem ctaBar_ne {r r' : Fin 2} (h : r ≠ r') : ctaBar r ≠ ctaBar r' := by
  intro he; apply h
  simp only [ctaBar, Counter.phase.injEq, Cta.mk.injEq] at he
  exact Fin.ext he.1.1

private theorem counterValue_snoc (init : Counter → Nat) (tr : Trace) (x : Agent × Event)
    (c : Counter) :
    Counter.value init (tr ++ [x]) c =
      match x.2.bump? with
      | some b => if b.counter = c then b.op.apply (Counter.value init tr c) b.amount
                  else Counter.value init tr c
      | none => Counter.value init tr c := by
  simp [Counter.value, List.foldl_append]
  cases x.2.bump? <;> rfl

private theorem noFence_nonWord {s : Machine} {x : Emission}
    (h : ∀ b, x.event = .bump b → (∀ p, b.counter ≠ .word p) ∧
      ∀ n o, b ≠ ⟨.rendezvous n, .add, 1, .shmem o⟩) : ¬ PendingFence s x := by
  rintro (⟨_, _, _, _, b, p, _, -, -, -, -, heb, hbc, -⟩ | ⟨⟨n, o, heb⟩, -⟩)
  · exact (h b heb).1 p hbc
  · exact (h _ heb).2 n o rfl

private theorem seg_step_any {init : DistState} {sched : Schedule} {s : Config Nat}
    (run : Run (L P reach w) ((L P reach w).initial init) sched s)
    {r : Fin 2} {k : Nat} {st : Step}
    (hpc : s.pc (cta r 0) = some (.ready k))
    (hget : (pre (compNoK11Wait P) r 0 ++ mainSteps P r 0 (first (compNoK11Wait P) r 0))[k]? = some st)
    (hseg : st.seg = idleSeg (cta r 0) ∨ st.seg = exchSeg P r ∨ st.seg = scanSeg P r) :
    ∃ mem, st.seg.run s.mem = some mem ∧
      let s' : Config Nat :=
        { s with
          mem := mem
          history := s.history ++ [.segment (cta r 0) (st.seg.reads s.mem) (st.seg.writes s.mem)]
          pc := Function.update s.pc (cta r 0) (some (.waiting st.head st.tail (fun _ => k + 1))) }
      step (L P reach w) s (.agent (cta r 0)) s' ∧
      (∀ d e : Fin 2, mem.cell (flag d e) = s.mem.cell (flag d e)) := by
  have hcode : st.seg = ((L P reach w).program (cta r 0)).segment k := by
    rw [seg_eq, plan_cta]; simp [hget]
  have hnext : (((L P reach w).program (cta r 0)).next k s.mem).cursor =
      some (.waiting st.head st.tail (fun _ => k + 1)) := by
    simp only [L, d2Launch, planLaunch, plan_cta]
    rw [hget]; rfl
  have hacc : ∀ q : Addr, (∃ d, q.space = .global d) →
      (q.space = .global r.val ∨ isSymm q.region = Bool.true) → q.region ≠ "recv_data" →
      AccessibleAt isSymm (cta r 0) q ∧ ¬ InFlight s.trace q := fun q ⟨d, hd⟩ hs hr =>
    ⟨⟨by rw [hd]; exact accessible_global _ _, by
      rw [hd]; rcases hs with hs | hs
      · rw [hd] at hs; cases hs; exact .inl rfl
      · exact .inr hs⟩, not_inFlight (compNoK11Wait_structural P) run hr⟩
  have hown : st.seg.agent = cta r 0 := by
    rcases hseg with h | h | h <;> rw [h] <;> rfl
  have hrun : ∃ mem, st.seg.run s.mem = some mem ∧
      (∀ d e : Fin 2, mem.cell (flag d e) = s.mem.cell (flag d e)) := by
    rcases hseg with h | h | h <;> rw [h]
    · exact ⟨s.mem, rfl, fun _ _ => rfl⟩
    · refine ⟨_, rfl, fun d e => (exchSeg_sound P r).frame s.mem _ rfl (flag d e) ?_⟩
      rintro ⟨idx, -, hf | hf⟩ <;> simp [flag, outSplitsCell, srcOffCell] at hf
    · refine ⟨_, rfl, fun d e => (scanSeg_sound P r).frame s.mem _ rfl (flag d e) ?_⟩
      rintro ⟨j, -, hf⟩; simp [flag, localOffCell] at hf
  obtain ⟨mem, hmrun, hfl⟩ := hrun
  refine ⟨mem, hmrun, ?_, hfl⟩
  have hmv := step.segment (l := L P reach w) hpc hcode hown (fun p hp => ?_) hmrun
  · rwa [hnext] at hmv
  · rcases hseg with h | h | h <;> rw [h] at hp
    · simp [idleSeg] at hp
    · simp only [exchSeg, copySeg, Set.mem_union, Set.mem_image] at hp
      rcases hp with ⟨q, -, rfl⟩ | hq
      · refine hacc _ ⟨r.val, rfl⟩ (.inl rfl) ?_
        simp only [exSrc]; split <;> simp
      · obtain ⟨idx, -, rfl | rfl⟩ := hq
        · exact hacc _ ⟨_, rfl⟩ (.inr rfl) (by simp [outSplitsCell])
        · exact hacc _ ⟨_, rfl⟩ (.inr rfl) (by simp [srcOffCell])
    · simp only [scanSeg, calcSeg, Set.mem_union, scanR, scanW, Set.mem_setOf_eq] at hp
      rcases hp with ⟨j, -, rfl⟩ | ⟨j, -, rfl⟩
      · exact hacc _ ⟨_, rfl⟩ (.inl rfl) (by simp [outSplitsCell])
      · exact hacc _ ⟨_, rfl⟩ (.inl rfl) (by simp [localOffCell])

private def flVal (f00 f01 f10 f11 : Nat) (d s : Fin 2) : Nat :=
  match d.val, s.val with
  | 0, 0 => f00
  | 0, 1 => f01
  | 1, 0 => f10
  | _, _ => f11

/-- Reachable state along the concrete refutation walk before rank 0's first grid arrival. -/
private def Walk (P : Params) (reach : ShmemReach) (w : CellWrites) (init : DistState)
    (n k0 k1 b0 b1 f00 f01 f10 f11 : Nat) : Prop :=
  ∃ sched cfg,
    sched.length = n ∧
    Run (L P reach w) ((L P reach w).initial init) sched cfg ∧
    cfg.pc (cta 0 0) = some (.ready k0) ∧
    cfg.pc (cta 1 0) = some (.ready k1) ∧
    Counter.value (L P reach w).initialCount cfg.trace (ctaBar 0) = b0 ∧
    Counter.value (L P reach w).initialCount cfg.trace (ctaBar 1) = b1 ∧
    (∀ d s : Fin 2, (cfg.mem.cell (flag d s)).readAs .nat = some (flVal f00 f01 f10 f11 d s)) ∧
    NoGridArrive cfg.history 0 ∧
    NoGridArrive cfg.history 1

private theorem walk_init {init : DistState} (hpre : D2Pre P init) :
    Walk P reach w init 0 0 0 0 0 0 0 0 0 :=
  ⟨[], (L P reach w).initial init, rfl, .nil _,
    initial_pc0 P (compNoK11Wait P) reach w init 0,
    initial_pc0 P (compNoK11Wait P) reach w init 1,
    rfl, rfl,
    fun d s => by
      have h0 : flVal 0 0 0 0 d s = 0 := by fin_cases d <;> fin_cases s <;> rfl
      rw [h0]; exact hpre.2.1 d s.val,
    fun _ h => by simp [Launch.initial] at h,
    fun _ h => by simp [Launch.initial] at h⟩

/-- Execute one CAS step (segment + wait/set CAS group) of CTA 0 on rank `r`. -/
private theorem walk_cas {init : DistState} {n k0 k1 b0 b1 f00 f01 f10 f11 : Nat}
    (W : Walk P reach w init n k0 k1 b0 b1 f00 f01 f10 f11)
    (r d s : Fin 2) (ev nv : Nat) (mo mo' : Mode)
    (seg : Segment)
    (hget : (pre (compNoK11Wait P) r 0 ++ mainSteps P r 0 (first (compNoK11Wait P) r 0))[if r = 0 then k0 else k1]? =
      some ⟨seg, emitE (cta r 0) (.wait (.word (flag d s)) .eq ev mo),
            [emitE (cta r 0) (.bump ⟨.word (flag d s), .set, nv, mo'⟩)]⟩)
    (hseg : seg = idleSeg (cta r 0) ∨ seg = exchSeg P r ∨ seg = scanSeg P r)
    (hmo' : ∀ o, mo' ≠ .shmem o)
    (hread : flVal f00 f01 f10 f11 d s = ev)
    (f00' f01' f10' f11' : Nat)
    (hupd : ∀ d' s' : Fin 2, flVal f00' f01' f10' f11' d' s' =
      if d' = d ∧ s' = s then nv else flVal f00 f01 f10 f11 d' s') :
    Walk P reach w init (n + 2) (if r = 0 then k0 + 1 else k0) (if r = 0 then k1 else k1 + 1)
      b0 b1 f00' f01' f10' f11' := by
  obtain ⟨sched, cfg, hlen, run, pc0, pc1, bar0, bar1, flags, ng0, ng1⟩ := W
  have hpcr : cfg.pc (cta r 0) = some (.ready (if r = 0 then k0 else k1)) := by
    fin_cases r; exact pc0; exact pc1
  obtain ⟨mem1, -, mv1, hfl1⟩ := seg_step_any run hpcr hget hseg
  set s1 : Config Nat :=
    { cfg with
      mem := mem1
      history := cfg.history ++ [.segment (cta r 0) (seg.reads cfg.mem) (seg.writes cfg.mem)]
      pc := Function.update cfg.pc (cta r 0)
        (some (.waiting (emitE (cta r 0) (.wait (.word (flag d s)) .eq ev mo))
          [emitE (cta r 0) (.bump ⟨.word (flag d s), .set, nv, mo'⟩)]
          (fun _ => (if r = 0 then k0 else k1) + 1))) }
  have run1 := run_snoc run mv1
  have hpc1 : s1.pc (cta r 0) = some (.waiting (emitE (cta r 0) (.wait (.word (flag d s)) .eq ev mo))
      [emitE (cta r 0) (.bump ⟨.word (flag d s), .set, nv, mo'⟩)]
      (fun _ => (if r = 0 then k0 else k1) + 1)) := by
    simp [s1]
  have htr1 : s1.trace = cfg.trace := by
    simp [s1, Machine.trace, List.filterMap_append, Occurrence.event?]
  have hread1 : (s1.mem.cell (flag d s)).readAs .nat = some ev := by
    rw [show s1.mem = mem1 from rfl, hfl1 d s, flags d s, hread]
  obtain ⟨s2, mv2⟩ := cas_fires (l := L P reach w) hpc1 ⟨accessible_global _ _, .inr rfl⟩
    (not_inFlight (compNoK11Wait_structural P) run1 (by simp [flag])) hmo' hread1
  cases mv2 with
  | segment atPC => rw [hpc1] at atPC; cases atPC
  | @fire a' h' t' k' fin vals atPC owned fg =>
    rw [hpc1] at atPC; cases atPC
    obtain ⟨-, hmem2, hhist2⟩ := fireGroup_cas fg
    set s2 : Config Nat :=
      { fin with
        pc := Function.update s1.pc (cta r 0)
          (some (.ready ((if r = 0 then k0 else k1) + 1))) }
    have htr2 : s2.trace =
        cfg.trace ++ [(cta r 0, .wait (.word (flag d s)) .eq ev mo),
          (cta r 0, .bump ⟨.word (flag d s), .set, nv, mo'⟩)] := by
      rw [show s2.trace = fin.trace from rfl, Machine.trace, hhist2, List.filterMap_append]
      change s1.trace ++ _ = _
      rw [htr1]; simp [Occurrence.event?]
    have hbar : ∀ r' : Fin 2,
        Counter.value (L P reach w).initialCount s2.trace (ctaBar r') =
          Counter.value (L P reach w).initialCount cfg.trace (ctaBar r') := fun r' => by
      rw [htr2, show cfg.trace ++ [(cta r 0, .wait (.word (flag d s)) .eq ev mo),
          (cta r 0, .bump ⟨.word (flag d s), .set, nv, mo'⟩)] =
          (cfg.trace ++ [(cta r 0, .wait (.word (flag d s)) .eq ev mo)]) ++
            [(cta r 0, .bump ⟨.word (flag d s), .set, nv, mo'⟩)] by simp,
        counterValue_snoc, counterValue_snoc]
      simp [Event.bump?, ctaBar]
    refine ⟨(sched ++ [.agent (cta r 0)]) ++ [.agent (cta r 0)], s2, by simp [hlen],
      run_snoc run1 (step.fire hpc1 owned fg), ?_, ?_, (hbar 0).trans bar0, (hbar 1).trans bar1,
      ?_, ?_, ?_⟩
    · fin_cases r
      · simp [s2]
      · simp [s2, s1, pc0, cta0_eq]
    · fin_cases r
      · simp [s2, s1, pc1, cta0_eq]
      · simp [s2]
    · intro d' s'
      rw [show s2.mem = fin.mem from rfl, hmem2, hupd d' s']
      by_cases he : d' = d ∧ s' = s
      · obtain ⟨rfl, rfl⟩ := he
        simp [L, d2Launch, planLaunch, w.read_same]
      · rw [if_neg he]
        have hne : flag d' s' ≠ flag d s := flag_ne he
        rw [show (L P reach w).cells = w from rfl, w.read_other _ _ _ _ hne,
          show s1.mem = mem1 from rfl, hfl1 d' s', flags d' s']
    · rw [show s2.history = fin.history from rfl, hhist2]
      refine noGridArrive_append (noGridArrive_append ng0 ?_) ?_
      · intro o ho; simp at ho; subst ho; simp [Occurrence.event?]
      · intro o ho; simp at ho
        rcases ho with rfl | rfl <;> simp [Occurrence.event?, gridArrive, gridBar]
    · rw [show s2.history = fin.history from rfl, hhist2]
      refine noGridArrive_append (noGridArrive_append ng1 ?_) ?_
      · intro o ho; simp at ho; subst ho; simp [Occurrence.event?]
      · intro o ho; simp at ho
        rcases ho with rfl | rfl <;> simp [Occurrence.event?, gridArrive, gridBar]

/-- Execute one `__syncthreads()` arrival step (idle segment + `ctaBar r` add-1 bump). -/
private theorem walk_barBump {init : DistState} {n k0 k1 b0 b1 f00 f01 f10 f11 : Nat}
    (W : Walk P reach w init n k0 k1 b0 b1 f00 f01 f10 f11)
    (r : Fin 2)
    (hget : (pre (compNoK11Wait P) r 0 ++ mainSteps P r 0 (first (compNoK11Wait P) r 0))[if r = 0 then k0 else k1]? =
      some (ev (cta r 0) (.bump ⟨ctaBar r, .add, 1, .atomic .cta .release⟩))) :
    Walk P reach w init (n + 2) (if r = 0 then k0 + 1 else k0) (if r = 0 then k1 else k1 + 1)
      (if r = 0 then b0 + 1 else b0) (if r = 0 then b1 else b1 + 1) f00 f01 f10 f11 := by
  obtain ⟨sched, cfg, hlen, run, pc0, pc1, bar0, bar1, flags, ng0, ng1⟩ := W
  have hpcr : cfg.pc (cta r 0) = some (.ready (if r = 0 then k0 else k1)) := by
    fin_cases r; exact pc0; exact pc1
  obtain ⟨mem1, hm1, mv1, -⟩ := seg_step_any run hpcr hget (.inl rfl)
  have hmem1 : mem1 = cfg.mem := by cases hm1; rfl
  set evB : Event := .bump ⟨ctaBar r, .add, 1, .atomic .cta .release⟩
  set s1 : Config Nat :=
    { cfg with
      mem := mem1
      history := cfg.history ++ [.segment (cta r 0) ((idleSeg (cta r 0)).reads cfg.mem)
        ((idleSeg (cta r 0)).writes cfg.mem)]
      pc := Function.update cfg.pc (cta r 0)
        (some (.waiting (emitE (cta r 0) evB) [] (fun _ => (if r = 0 then k0 else k1) + 1))) }
  have run1 := run_snoc run mv1
  have hpc1 : s1.pc (cta r 0) = some (.waiting (emitE (cta r 0) evB) []
      (fun _ => (if r = 0 then k0 else k1) + 1)) := by simp [s1]
  have htr1 : s1.trace = cfg.trace := by
    simp [s1, Machine.trace, List.filterMap_append, Occurrence.event?]
  have hex : ∃ fin vals, FireGroup (L P reach w) (cta r 0) s1.toMachine [emitE (cta r 0) evB] fin vals :=
    ⟨_, _, .cons (by intro _ _ _ h; simp [emitE, evB, Event.accesses, Bump.accesses, ctaBar] at h)
      (by intro _ _ _ h; simp [emitE, evB, Event.accesses, Bump.accesses, ctaBar] at h)
      (noFence_nonWord fun b hb => by simp only [emitE, evB, Event.bump.injEq] at hb; subst hb; simp [ctaBar])
      (.bump _ _ (Counter.value (L P reach w).initialCount s1.trace (ctaBar r)) (fun _ => rfl))
      (.nil _)⟩
  obtain ⟨fin, vals, hfg⟩ := hex
  have hnp : ∀ x ∈ [emitE (cta r 0) evB], NoPad x := by
    intro x hx; simp at hx; subst hx
    exact ⟨fun b hb p => by simp only [emitE, evB, Event.bump.injEq] at hb; subst hb; simp [ctaBar],
      fun _ _ _ => by simp [emitE, evB], fun _ _ _ _ => by simp [emitE, evB]⟩
  obtain ⟨hmem2, hhist2⟩ := fireGroup_noPad hfg hnp
  set s2 : Config Nat :=
    { fin with
      pc := Function.update s1.pc (cta r 0)
        (some (.ready ((if r = 0 then k0 else k1) + 1))) }
  have mv2 : step (L P reach w) s1 (.agent (cta r 0)) s2 :=
    step.fire hpc1 (by simp [emitE, within_refl]) hfg
  have htr2 : s2.trace = cfg.trace ++ [(cta r 0, evB)] := by
    rw [show s2.trace = fin.trace from rfl, Machine.trace, hhist2, List.filterMap_append]
    change s1.trace ++ _ = _
    rw [htr1]; simp [Occurrence.event?, emitE]
  refine ⟨(sched ++ [.agent (cta r 0)]) ++ [.agent (cta r 0)], s2, by simp [hlen],
    run_snoc run1 mv2, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · fin_cases r
    · simp [s2]
    · simp [s2, s1, pc0, cta0_eq]
  · fin_cases r
    · simp [s2, s1, pc1, cta0_eq]
    · simp [s2]
  · rw [htr2, counterValue_snoc]
    fin_cases r
    · simp [evB, Event.bump?, SignalOp.apply, bar0]
    · have hne : ctaBar 1 ≠ ctaBar 0 := ctaBar_ne (by decide)
      simp [evB, Event.bump?, hne, bar0]
  · rw [htr2, counterValue_snoc]
    fin_cases r
    · have hne : ctaBar 0 ≠ ctaBar 1 := ctaBar_ne (by decide)
      simp [evB, Event.bump?, hne, bar1]
    · simp [evB, Event.bump?, SignalOp.apply, bar1]
  · intro d' s'
    rw [show s2.mem = fin.mem from rfl, hmem2, show s1.mem = mem1 from rfl, hmem1]
    exact flags d' s'
  · rw [show s2.history = fin.history from rfl, hhist2]
    refine noGridArrive_append (noGridArrive_append ng0 ?_) ?_
    · intro o ho; simp at ho; subst ho; simp [Occurrence.event?]
    · intro o ho; simp at ho; subst ho
      simp [Occurrence.event?, emitE, evB, gridArrive, gridBar, ctaBar]
  · rw [show s2.history = fin.history from rfl, hhist2]
    refine noGridArrive_append (noGridArrive_append ng1 ?_) ?_
    · intro o ho; simp at ho; subst ho; simp [Occurrence.event?]
    · intro o ho; simp at ho; subst ho
      simp [Occurrence.event?, emitE, evB, gridArrive, gridBar, ctaBar]

/-- Execute one `__syncthreads()` wait step (idle segment + `ctaBar r ≥ m * 1` wait). -/
private theorem walk_barWait {init : DistState} {n k0 k1 b0 b1 f00 f01 f10 f11 : Nat}
    (W : Walk P reach w init n k0 k1 b0 b1 f00 f01 f10 f11)
    (r : Fin 2) (m : Nat)
    (hget : (pre (compNoK11Wait P) r 0 ++ mainSteps P r 0 (first (compNoK11Wait P) r 0))[if r = 0 then k0 else k1]? =
      some (ev (cta r 0) (.wait (ctaBar r) .ge (m * 1) (.atomic .cta .acquire))))
    (hge : m * 1 ≤ if r = 0 then b0 else b1) :
    Walk P reach w init (n + 2) (if r = 0 then k0 + 1 else k0) (if r = 0 then k1 else k1 + 1)
      b0 b1 f00 f01 f10 f11 := by
  obtain ⟨sched, cfg, hlen, run, pc0, pc1, bar0, bar1, flags, ng0, ng1⟩ := W
  have hpcr : cfg.pc (cta r 0) = some (.ready (if r = 0 then k0 else k1)) := by
    fin_cases r; exact pc0; exact pc1
  obtain ⟨mem1, hm1, mv1, -⟩ := seg_step_any run hpcr hget (.inl rfl)
  have hmem1 : mem1 = cfg.mem := by cases hm1; rfl
  set evW : Event := .wait (ctaBar r) .ge (m * 1) (.atomic .cta .acquire)
  set s1 : Config Nat :=
    { cfg with
      mem := mem1
      history := cfg.history ++ [.segment (cta r 0) ((idleSeg (cta r 0)).reads cfg.mem)
        ((idleSeg (cta r 0)).writes cfg.mem)]
      pc := Function.update cfg.pc (cta r 0)
        (some (.waiting (emitE (cta r 0) evW) [] (fun _ => (if r = 0 then k0 else k1) + 1))) }
  have run1 := run_snoc run mv1
  have hpc1 : s1.pc (cta r 0) = some (.waiting (emitE (cta r 0) evW) []
      (fun _ => (if r = 0 then k0 else k1) + 1)) := by simp [s1]
  have htr1 : s1.trace = cfg.trace := by
    simp [s1, Machine.trace, List.filterMap_append, Occurrence.event?]
  have hbarR : Counter.value (L P reach w).initialCount s1.trace (ctaBar r) =
      if r = 0 then b0 else b1 := by
    rw [htr1]; fin_cases r; exact bar0; exact bar1
  have hex : ∃ fin vals, FireGroup (L P reach w) (cta r 0) s1.toMachine [emitE (cta r 0) evW] fin vals :=
    ⟨_, _, .cons (by intro _ _ _ h; simp [emitE, evW, Event.accesses, ctaBar] at h)
      (by intro _ _ _ h; simp [emitE, evW, Event.accesses, ctaBar] at h)
      (noFence_nonWord fun b hb => by simp [emitE, evW] at hb)
      (.wait (cta r 0) (ctaBar r) .ge (m * 1) (.atomic .cta .acquire)
        (Counter.value (L P reach w).initialCount s1.trace (ctaBar r))
        (by simp [Machine.count?, ctaBar]) (by rw [hbarR]; exact hge))
      (.nil _)⟩
  obtain ⟨fin, vals, hfg⟩ := hex
  have hnp : ∀ x ∈ [emitE (cta r 0) evW], NoPad x := by
    intro x hx; simp at hx; subst hx
    exact ⟨fun _ hb => by simp [emitE, evW] at hb,
      fun _ _ _ => by simp [emitE, evW], fun _ _ _ _ => by simp [emitE, evW, ctaBar]⟩
  obtain ⟨hmem2, hhist2⟩ := fireGroup_noPad hfg hnp
  set s2 : Config Nat :=
    { fin with
      pc := Function.update s1.pc (cta r 0)
        (some (.ready ((if r = 0 then k0 else k1) + 1))) }
  have mv2 : step (L P reach w) s1 (.agent (cta r 0)) s2 :=
    step.fire hpc1 (by simp [emitE, within_refl]) hfg
  have htr2 : s2.trace = cfg.trace ++ [(cta r 0, evW)] := by
    rw [show s2.trace = fin.trace from rfl, Machine.trace, hhist2, List.filterMap_append]
    change s1.trace ++ _ = _
    rw [htr1]; simp [Occurrence.event?, emitE]
  refine ⟨(sched ++ [.agent (cta r 0)]) ++ [.agent (cta r 0)], s2, by simp [hlen],
    run_snoc run1 mv2, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · fin_cases r
    · simp [s2]
    · simp [s2, s1, pc0, cta0_eq]
  · fin_cases r
    · simp [s2, s1, pc1, cta0_eq]
    · simp [s2]
  · rw [htr2, counterValue_snoc]; simp [evW, Event.bump?, bar0]
  · rw [htr2, counterValue_snoc]; simp [evW, Event.bump?, bar1]
  · intro d' s'
    rw [show s2.mem = fin.mem from rfl, hmem2, show s1.mem = mem1 from rfl, hmem1]
    exact flags d' s'
  · rw [show s2.history = fin.history from rfl, hhist2]
    refine noGridArrive_append (noGridArrive_append ng0 ?_) ?_
    · intro o ho; simp at ho; subst ho; simp [Occurrence.event?]
    · intro o ho; simp at ho; subst ho; simp [Occurrence.event?, emitE, evW]
  · rw [show s2.history = fin.history from rfl, hhist2]
    refine noGridArrive_append (noGridArrive_append ng1 ?_) ?_
    · intro o ho; simp at ho; subst ho; simp [Occurrence.event?]
    · intro o ho; simp at ho; subst ho; simp [Occurrence.event?, emitE, evW]

/-! ## 3. Constructing the 35-step refutation run -/

/-- Steps 1–32: both ranks finish K11 #1, then rank 0 finishes K11 #2 (without waiting for rank 1)
and reaches `pc = 10` (`scanSeg P 0` / `gridArrive 0`), while rank 1 sits at `pc = 6` (`exchSeg P 1`). -/
private theorem walk_to_32 {init : DistState} (hpre : D2Pre P init) :
    Walk P reach w init 32 10 6 2 1 1 0 1 0 := by
  have g0 : ∀ (k : Nat), (pre (compNoK11Wait P) 0 0 ++ mainSteps P 0 0 (first (compNoK11Wait P) 0 0))[k]? =
      ([⟨idleSeg (cta 0 0), pubE 0 0, [pubS 0 0]⟩,
        ⟨idleSeg (cta 0 0), pubE 0 1, [pubS 0 1]⟩,
        ⟨idleSeg (cta 0 0), conE 0 0, [conS 0 0]⟩,
        ⟨idleSeg (cta 0 0), conE 0 1, [conS 0 1]⟩,
        ev (cta 0 0) (.bump ⟨ctaBar 0, .add, 1, .atomic .cta .release⟩),
        ev (cta 0 0) (.wait (ctaBar 0) .ge (1 * 1) (.atomic .cta .acquire)),
        ⟨exchSeg P 0, pubE 0 0, [pubS 0 0]⟩,
        ⟨idleSeg (cta 0 0), pubE 0 1, [pubS 0 1]⟩,
        ev (cta 0 0) (.bump ⟨ctaBar 0, .add, 1, .atomic .cta .release⟩),
        ev (cta 0 0) (.wait (ctaBar 0) .ge (2 * 1) (.atomic .cta .acquire))] ++
       mainSteps P 0 0 (scanSeg P 0))[k]? := fun _ => by
    simp [pre, first, compNoK11Wait, comp, k11, k11NoWait, barEvs, ctaBar,
      VeriTile.Dist.Frontend.TritonDist.LanguageExtra.Barrier.events]
  have g1 : ∀ (k : Nat), (pre (compNoK11Wait P) 1 0 ++ mainSteps P 1 0 (first (compNoK11Wait P) 1 0))[k]? =
      ([⟨idleSeg (cta 1 0), pubE 1 0, [pubS 1 0]⟩,
        ⟨idleSeg (cta 1 0), pubE 1 1, [pubS 1 1]⟩,
        ⟨idleSeg (cta 1 0), conE 1 0, [conS 1 0]⟩,
        ⟨idleSeg (cta 1 0), conE 1 1, [conS 1 1]⟩,
        ev (cta 1 0) (.bump ⟨ctaBar 1, .add, 1, .atomic .cta .release⟩),
        ev (cta 1 0) (.wait (ctaBar 1) .ge (1 * 1) (.atomic .cta .acquire)),
        ⟨exchSeg P 1, pubE 1 0, [pubS 1 0]⟩,
        ⟨idleSeg (cta 1 0), pubE 1 1, [pubS 1 1]⟩,
        ev (cta 1 0) (.bump ⟨ctaBar 1, .add, 1, .atomic .cta .release⟩),
        ev (cta 1 0) (.wait (ctaBar 1) .ge (2 * 1) (.atomic .cta .acquire))] ++
       mainSteps P 1 0 (scanSeg P 1))[k]? := fun _ => by
    simp [pre, first, compNoK11Wait, comp, k11, k11NoWait, barEvs, ctaBar,
      VeriTile.Dist.Frontend.TritonDist.LanguageExtra.Barrier.events]
  have w0 := walk_init (P := P) (reach := reach) (w := w) hpre
  -- K11 #1 publications: rank 0 publishes flag 0 0 and flag 1 0; rank 1 publishes flag 0 1 and flag 1 1
  have w1 := walk_cas w0 0 0 0 0 1 (.atomic .sys .relaxed) (.atomic .sys .release) (idleSeg (cta 0 0))
    (by rw [g0]; rfl) (.inl rfl) (fun _ h => by cases h) rfl 1 0 0 0
    (by intro d s; fin_cases d <;> fin_cases s <;> rfl)
  have w2 := walk_cas w1 0 1 0 0 1 (.atomic .sys .relaxed) (.atomic .sys .release) (idleSeg (cta 0 0))
    (by rw [g0]; rfl) (.inl rfl) (fun _ h => by cases h) rfl 1 0 1 0
    (by intro d s; fin_cases d <;> fin_cases s <;> rfl)
  have w3 := walk_cas w2 1 0 1 0 1 (.atomic .sys .relaxed) (.atomic .sys .release) (idleSeg (cta 1 0))
    (by rw [g1]; rfl) (.inl rfl) (fun _ h => by cases h) rfl 1 1 1 0
    (by intro d s; fin_cases d <;> fin_cases s <;> rfl)
  have w4 := walk_cas w3 1 1 1 0 1 (.atomic .sys .relaxed) (.atomic .sys .release) (idleSeg (cta 1 0))
    (by rw [g1]; rfl) (.inl rfl) (fun _ h => by cases h) rfl 1 1 1 1
    (by intro d s; fin_cases d <;> fin_cases s <;> rfl)
  -- K11 #1 consumptions & __syncthreads(): rank 0
  have w5 := walk_cas w4 0 0 0 1 0 (.atomic .sys .acquire) (.atomic .sys .relaxed) (idleSeg (cta 0 0))
    (by rw [g0]; rfl) (.inl rfl) (fun _ h => by cases h) rfl 0 1 1 1
    (by intro d s; fin_cases d <;> fin_cases s <;> rfl)
  have w6 := walk_cas w5 0 0 1 1 0 (.atomic .sys .acquire) (.atomic .sys .relaxed) (idleSeg (cta 0 0))
    (by rw [g0]; rfl) (.inl rfl) (fun _ h => by cases h) rfl 0 0 1 1
    (by intro d s; fin_cases d <;> fin_cases s <;> rfl)
  have w7 := walk_barBump w6 0 (by rw [g0]; rfl)
  have w8 := walk_barWait w7 0 1 (by rw [g0]; rfl) (by decide)
  -- K11 #1 consumptions & __syncthreads(): rank 1
  have w9 := walk_cas w8 1 1 0 1 0 (.atomic .sys .acquire) (.atomic .sys .relaxed) (idleSeg (cta 1 0))
    (by rw [g1]; rfl) (.inl rfl) (fun _ h => by cases h) rfl 0 0 0 1
    (by intro d s; fin_cases d <;> fin_cases s <;> rfl)
  have w10 := walk_cas w9 1 1 1 1 0 (.atomic .sys .acquire) (.atomic .sys .relaxed) (idleSeg (cta 1 0))
    (by rw [g1]; rfl) (.inl rfl) (fun _ h => by cases h) rfl 0 0 0 0
    (by intro d s; fin_cases d <;> fin_cases s <;> rfl)
  have w11 := walk_barBump w10 1 (by rw [g1]; rfl)
  have w12 := walk_barWait w11 1 1 (by rw [g1]; rfl) (by decide)
  -- K11 #2 on rank 0 (no consumption waits!): exchSeg P 0, pubs, __syncthreads() round 2
  have w13 := walk_cas w12 0 0 0 0 1 (.atomic .sys .relaxed) (.atomic .sys .release) (exchSeg P 0)
    (by rw [g0]; rfl) (.inr (.inl rfl)) (fun _ h => by cases h) rfl 1 0 0 0
    (by intro d s; fin_cases d <;> fin_cases s <;> rfl)
  have w14 := walk_cas w13 0 1 0 0 1 (.atomic .sys .relaxed) (.atomic .sys .release) (idleSeg (cta 0 0))
    (by rw [g0]; rfl) (.inl rfl) (fun _ h => by cases h) rfl 1 0 1 0
    (by intro d s; fin_cases d <;> fin_cases s <;> rfl)
  have w15 := walk_barBump w14 0 (by rw [g0]; rfl)
  have w16 := walk_barWait w15 0 2 (by rw [g0]; rfl) (by decide)
  exact w16

/-- Steps 1–35: after `walk_to_32`, rank 0 runs `scanSeg P 0` and fires its first grid arrival at
`j`, and then rank 1 executes `exchSeg P 1` at `i = j + 1`. Also records rank 1's waiting state
and `flag 0 1 = 0` so a 36th step can fire `pubS 1 0` even when `P.E = 0`. -/
private theorem run_35 {init : DistState} (hpre : D2Pre P init) :
    ∃ sched f i j,
      sched.length = 35 ∧
      Run (L P reach w) ((L P reach w).initial init) sched f ∧
      f.history[i]? = some (.segment (cta 1 0) ((exchSeg P 1).reads f.mem) ((exchSeg P 1).writes f.mem)) ∧
      FirstArrival f.history 0 j ∧ j < i ∧
      NoGridArrive f.history 1 ∧
      f.pc (cta 1 0) = some (.waiting (pubE 1 0) [pubS 1 0] (fun _ => 7)) ∧
      (f.mem.cell (flag 0 1)).readAs .nat = some 0 := by
  obtain ⟨sched32, cfg32, hlen32, run32, pc0_32, pc1_32, -, -, flags32, ng0_32, ng1_32⟩ :=
    walk_to_32 (P := P) (reach := reach) (w := w) hpre
  -- Step 33: rank 0 runs scanSeg P 0 (pc = 10)
  have hget0 : (pre (compNoK11Wait P) 0 0 ++ mainSteps P 0 0 (first (compNoK11Wait P) 0 0))[10]? =
      some ⟨scanSeg P 0, emitE (cta 0 0) (.bump (gridArrive 0)), []⟩ := by
    simp [pre, first, compNoK11Wait, comp, k11, k11NoWait, barEvs, mainSteps,
      VeriTile.Dist.Frontend.TritonDist.LanguageExtra.Barrier.events]
  obtain ⟨mem33, -, mv33, hfl33⟩ := seg_step_any run32 pc0_32 hget0 (.inr (.inr rfl))
  set s33 : Config Nat :=
    { cfg32 with
      mem := mem33
      history := cfg32.history ++ [.segment (cta 0 0) ((scanSeg P 0).reads cfg32.mem)
        ((scanSeg P 0).writes cfg32.mem)]
      pc := Function.update cfg32.pc (cta 0 0)
        (some (.waiting (emitE (cta 0 0) (.bump (gridArrive 0))) [] (fun _ => 11))) }
  have run33 := run_snoc run32 mv33
  have hpc33 : s33.pc (cta 0 0) = some (.waiting (emitE (cta 0 0) (.bump (gridArrive 0))) []
      (fun _ => 11)) := by simp [s33]
  have hng0_33 : NoGridArrive s33.history 0 :=
    noGridArrive_append ng0_32 (fun o ho => by simp at ho; subst ho; simp [Occurrence.event?])
  have hng1_33 : NoGridArrive s33.history 1 :=
    noGridArrive_append ng1_32 (fun o ho => by simp at ho; subst ho; simp [Occurrence.event?])
  -- Step 34: rank 0 fires its first grid arrival (gridArrive 0)
  have hex34 : ∃ fin34 vals34, FireGroup (L P reach w) (cta 0 0) s33.toMachine
      [emitE (cta 0 0) (.bump (gridArrive 0))] fin34 vals34 :=
    ⟨_, _, .cons (by intro _ _ _ h; simp [emitE, Event.accesses, Bump.accesses, gridArrive, gridBar] at h)
      (by intro _ _ _ h; simp [emitE, Event.accesses, Bump.accesses, gridArrive, gridBar] at h)
      (noFence_nonWord fun b hb => by
        simp only [emitE, Event.bump.injEq] at hb; subst hb; simp [gridArrive, gridBar])
      (.bump _ _ (Counter.value (L P reach w).initialCount s33.trace (gridBar 0)) (fun _ => rfl))
      (.nil _)⟩
  obtain ⟨fin34, vals34, hfg34⟩ := hex34
  have hnp34 : ∀ x ∈ [emitE (cta 0 0) (.bump (gridArrive 0))], NoPad x := by
    intro x hx; simp at hx; subst hx
    exact ⟨fun b hb p => by simp only [emitE, Event.bump.injEq] at hb; subst hb; simp [gridArrive, gridBar],
      fun _ _ _ => by simp [emitE], fun _ _ _ _ => by simp [emitE]⟩
  obtain ⟨hmem34, hhist34⟩ := fireGroup_noPad hfg34 hnp34
  set s34 : Config Nat :=
    { fin34 with pc := Function.update s33.pc (cta 0 0) (some (.ready 11)) }
  have mv34 : step (L P reach w) s33 (.agent (cta 0 0)) s34 :=
    step.fire hpc33 (by simp [emitE, within_refl]) hfg34
  have run34 := run_snoc run33 mv34
  set j := s33.history.length
  have hfa34 : FirstArrival s34.history 0 j := by
    refine ⟨?_, fun k hk => ?_⟩
    · rw [show s34.history = fin34.history from rfl, hhist34]
      simp only [List.map_cons, List.map_nil, j]
      rw [List.getElem?_append_right le_rfl, Nat.sub_self]
      simp [Occurrence.event?, emitE]
    · rw [show s34.history = fin34.history from rfl, hhist34]
      simp only [List.map_cons, List.map_nil]
      rw [List.getElem?_append_left hk]
      intro hsome
      obtain ⟨o, ho, hoe⟩ := Option.bind_eq_some_iff.mp hsome
      exact hng0_33 o (List.mem_of_getElem? ho) hoe
  have hng1_34 : NoGridArrive s34.history 1 := by
    rw [show s34.history = fin34.history from rfl, hhist34]
    simp only [List.map_cons, List.map_nil]
    refine noGridArrive_append hng1_33 fun o ho => ?_
    simp at ho; subst ho
    simp [Occurrence.event?, emitE, cta0_eq]
  have hpc1_34 : s34.pc (cta 1 0) = some (.ready 6) := by
    simp [s34, s33, pc1_32, cta0_eq]
  -- Step 35: rank 1 executes exchSeg P 1 (pc = 6)
  have hget1 : (pre (compNoK11Wait P) 1 0 ++ mainSteps P 1 0 (first (compNoK11Wait P) 1 0))[6]? =
      some ⟨exchSeg P 1, pubE 1 0, [pubS 1 0]⟩ := by
    simp [pre, first, compNoK11Wait, comp, k11, k11NoWait, barEvs,
      VeriTile.Dist.Frontend.TritonDist.LanguageExtra.Barrier.events]
  obtain ⟨mem35, -, mv35, hfl35⟩ := seg_step_any run34 hpc1_34 hget1 (.inr (.inl rfl))
  set f : Config Nat :=
    { s34 with
      mem := mem35
      history := s34.history ++ [.segment (cta 1 0) ((exchSeg P 1).reads s34.mem)
        ((exchSeg P 1).writes s34.mem)]
      pc := Function.update s34.pc (cta 1 0) (some (.waiting (pubE 1 0) [pubS 1 0] (fun _ => 7))) }
  have run35 := run_snoc run34 mv35
  set i := s34.history.length
  have hjlt : j < i := by
    simp [i, s34, hhist34, j]
  have hmem_reads : (exchSeg P 1).reads s34.mem = (exchSeg P 1).reads f.mem := rfl
  have hmem_writes : (exchSeg P 1).writes s34.mem = (exchSeg P 1).writes f.mem := rfl
  refine ⟨_, f, i, j, by simp [hlen32], run35, ?_, firstArrival_append hfa34, hjlt, ?_, by simp [f], ?_⟩
  · simp only [f, i]
    rw [List.getElem?_append_right le_rfl, Nat.sub_self, hmem_reads, hmem_writes]
    rfl
  · exact noGridArrive_append hng1_34 (fun o ho => by simp at ho; subst ho; simp [Occurrence.event?])
  · rw [show f.mem = mem35 from rfl, hfl35 0 1, show s34.mem = fin34.mem from rfl, hmem34,
      show s33.mem = mem33 from rfl, hfl33 0 1, flags32 0 1]
    rfl

/-! ## 4. Headline refutation theorems -/

/-- **Concrete refutation of `Meta.Behaves.before` from any `D2Pre` state (`0 < P.E`).**
In an explicit 35-step reachable run of `d2Launch P (compNoK11Wait P) reach w`, rank 1's
`exchSeg P 1` performs a plain store to a rank-0 `out_splits` cell at history index `i` strictly
after rank 0's first grid arrival at `j` (`j < i`), so `HB` from `i` to `j` fails. -/
theorem compNoK11Wait_before_fails_from (P : Params) (hE : 0 < P.E) (reach : ShmemReach)
    (w : CellWrites) {init : DistState} (hpre : D2Pre P init) :
    ∃ sched f i o p j,
      sched.length = 35 ∧
      Run (d2Launch P (compNoK11Wait P) reach w)
        ((d2Launch P (compNoK11Wait P) reach w).initial init) sched f ∧
      f.history[i]? = some o ∧ CompOcc f.history i ∧
      o.access p .store .plain ∧ p.space = .global 0 ∧ p.region = ("out_splits" : RegionName) ∧
      FirstArrival f.history 0 j ∧ j < i ∧
      ¬ HB (d2Launch P (compNoK11Wait P) reach w) f.history p i j := by
  obtain ⟨sched, f, i, j, hlen, run, hi, hfa, hjlt, hng1, -, -⟩ :=
    run_35 (P := P) (reach := reach) (w := w) hpre
  obtain ⟨idx, hidx, hpeer, -⟩ :=
    P.route.ex_exists (rank := 1) (d := 0) (e := 0) (by show 1 < 2; decide) (by show 0 < 2; decide) hE
  set p := outSplitsCell 0 (P.route.exDst 1 idx)
  have hpW : p ∈ (exchSeg P 1).writes f.mem := by
    refine ⟨idx, hidx, .inl ?_⟩
    simp [p, hpeer]
  refine ⟨sched, f, i, _, p, j, hlen, run, hi,
    ⟨_, hi, .inr ⟨1, rfl, fun k _ => noGridArrive_not_first hng1 k⟩⟩,
    hpW, rfl, rfl, hfa, hjlt, fun hhb => Nat.lt_asymm hjlt hhb.lt⟩

/-- **General refutation of `Meta.Behaves.before` (`0 < P.E`).** Exhibits `init` (via
`FixedPartWitness.d2Pre_sat`) and a 35-step reachable run violating `Meta.Behaves.before`. -/
theorem compNoK11Wait_before_fails (P : Params) (hE : 0 < P.E) (reach : ShmemReach)
    (w : CellWrites) :
    ∃ init sched f i o p j,
      D2Pre P init ∧ sched.length = 35 ∧
      Run (d2Launch P (compNoK11Wait P) reach w)
        ((d2Launch P (compNoK11Wait P) reach w).initial init) sched f ∧
      f.history[i]? = some o ∧ CompOcc f.history i ∧
      o.access p .store .plain ∧ p.space = .global 0 ∧ p.region = ("out_splits" : RegionName) ∧
      FirstArrival f.history 0 j ∧ j < i ∧
      ¬ HB (d2Launch P (compNoK11Wait P) reach w) f.history p i j := by
  obtain ⟨init, hpre⟩ := FixedPartWitness.d2Pre_sat P (DistState.single default)
  obtain ⟨sched, f, i, o, p, j, rest⟩ := compNoK11Wait_before_fails_from P hE reach w hpre
  exact ⟨init, sched, f, i, o, p, j, hpre, rest⟩

/-- **`compNoK11Wait P` does not satisfy `Meta.Behaves` for any `P`, `reach`, `w`.**
When `0 < P.E`, contradicts `hb.before` directly via `compNoK11Wait_before_fails`; when `P.E = 0`,
takes one further step (step 36) firing rank 1's `pubS 1 0` write to `flag 0 1` (`.global 0`) after
rank 0's first grid arrival, again contradicting `hb.before`. -/
theorem compNoK11Wait_not_behaves (P : Params) (reach : ShmemReach) (w : CellWrites) :
    ¬ (compNoK11Wait P).Behaves P reach w := by
  intro hb
  by_cases hE : 0 < P.E
  · obtain ⟨init, sched, f, i, o, p, j, hpre, -, run, hi, hc, hacc, hsp, -, hfa, -, hnhb⟩ :=
      compNoK11Wait_before_fails P hE reach w
    exact hnhb (hb.before init hpre sched f run i o p .store .plain hi hc hacc 0 hsp (.inl rfl) j hfa)
  · obtain ⟨init, hpre⟩ := FixedPartWitness.d2Pre_sat P (DistState.single default)
    obtain ⟨sched, f, i, j, -, run, hi, hfa, hjlt, hng1, hpc1, hfl01⟩ :=
      run_35 (P := P) (reach := reach) (w := w) hpre
    obtain ⟨f', mv36⟩ := cas_fires (l := L P reach w) hpc1 ⟨accessible_global _ _, .inr rfl⟩
      (not_inFlight (compNoK11Wait_structural P) run (by simp [flag]))
      (fun _ h => by cases h) hfl01
    cases mv36 with
    | segment atPC => rw [hpc1] at atPC; cases atPC
    | @fire a' h' t' k' fin vals atPC owned fg =>
      rw [hpc1] at atPC; cases atPC
      obtain ⟨-, -, hhist36⟩ := fireGroup_cas fg
      set g : Config Nat := { fin with pc := Function.update f.pc (cta 1 0) (some (.ready 7)) }
      have run36 := run_snoc run (step.fire hpc1 owned fg)
      set i' := f.history.length + 1
      have hi' : g.history[i']? = some (.issued (cta 1 0) (pubS 1 0)) := by
        simp only [g, hhist36, i']
        rw [List.getElem?_append_right (by omega)]
        simp [pubS, emitE]
      have hng1' : NoGridArrive g.history 1 := by
        simp only [g, hhist36]
        refine noGridArrive_append hng1 fun o ho => ?_
        simp at ho
        rcases ho with rfl | rfl <;> simp [Occurrence.event?, gridArrive, gridBar]
      have hfa' : FirstArrival g.history 0 j := by
        simp only [g, hhist36]; exact firstArrival_append hfa
      have hjlt' : j < i' := by
        have hilt : i < f.history.length := (List.getElem?_eq_some_iff.mp hi).1
        omega
      have hc' : CompOcc g.history i' :=
        ⟨_, hi', .inr ⟨1, rfl, fun k _ => noGridArrive_not_first hng1' k⟩⟩
      have hacc' : (Occurrence.issued (cta 1 0) (pubS 1 0)).access (flag 0 1) .store
          (.atomic .sys .release) := by
        simp [Occurrence.access, pubS, emitE, Event.accesses, Bump.accesses, SignalOp.kind]
      have hhb := hb.before init hpre _ g run36 i' _ (flag 0 1) .store (.atomic .sys .release)
        hi' hc' hacc' 0 rfl (.inl rfl) j hfa'
      exact Nat.lt_asymm hjlt' hhb.lt

/-- Concrete `P1` instance of `compNoK11Wait_before_fails` (`reach = .global`). -/
theorem p1_noK11Wait_before_fails (w : CellWrites) :
    ∃ init sched f i o p j,
      D2Pre P1 init ∧ sched.length = 35 ∧
      Run (d2Launch P1 (compNoK11Wait P1) .global w)
        ((d2Launch P1 (compNoK11Wait P1) .global w).initial init) sched f ∧
      f.history[i]? = some o ∧ CompOcc f.history i ∧
      o.access p .store .plain ∧ p.space = .global 0 ∧ p.region = ("out_splits" : RegionName) ∧
      FirstArrival f.history 0 j ∧ j < i ∧
      ¬ HB (d2Launch P1 (compNoK11Wait P1) .global w) f.history p i j :=
  compNoK11Wait_before_fails P1 (by decide) .global w

/-- Concrete `P1` instance of `compNoK11Wait_not_behaves` (`reach = .global`). -/
theorem p1_noK11Wait_not_behaves (w : CellWrites) :
    ¬ (compNoK11Wait P1).Behaves P1 .global w :=
  compNoK11Wait_not_behaves P1 .global w

end run

#axiomsClean compNoK11Wait_sound
#axiomsClean compNoK11Wait_structural
#print_trust_assumptions compNoK11Wait_structural
#axiomsClean compNoK11Wait_before_fails_from
#print_trust_assumptions compNoK11Wait_before_fails_from
#axiomsClean compNoK11Wait_before_fails
#print_trust_assumptions compNoK11Wait_before_fails
#axiomsClean compNoK11Wait_not_behaves
#print_trust_assumptions compNoK11Wait_not_behaves
#axiomsClean p1_noK11Wait_before_fails
#print_trust_assumptions p1_noK11Wait_before_fails
#axiomsClean p1_noK11Wait_not_behaves
#print_trust_assumptions p1_noK11Wait_not_behaves

end VeriTile.Bench.AllToAllVdev2DOffset.CollapsedK11Refutation
