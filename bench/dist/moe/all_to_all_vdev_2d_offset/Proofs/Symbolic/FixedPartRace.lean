import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.Symbolic.FixedPartPrefix
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.FixedPart

/-! # D2 (#1812). Grid synchronization, race freedom and delivery. -/
namespace VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.FixedPart
open VeriTile.Dist VeriTile.Triton PlanLaunch OffsetLayout LaunchModel
attribute [local instance] Classical.propDecidable
variable {W : Nat}

export VeriTile.Bench.AllToAllVdev2DOffset.FixedPart (mem_progEmits_take)
open private mem_flat mem_trace_take hb_po filterMap_nodup_pos
  from bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.FixedPart

/-! ## 7. The first grid barrier orders the component before the fixed part -/

theorem owner_issued {P : Params W} {m : Meta W} {l : Launch Nat} {s : Config Nat}
    (inv : Inv (plan P m) l s) {i : Nat} {b : Agent} {x : Emission}
    (hi : s.history[i]? = some (.issued b x)) : x.actor = b :=
  inv.owner _ (List.mem_of_getElem? hi) b rfl

/-- Every emission an agent has issued is an emission of its plan. -/
theorem issued_mem_flat {P : Params W} {m : Meta W} {l : Launch Nat} {s : Config Nat}
    (inv : Inv (plan P m) l s) {i : Nat} {b : Agent} {x : Emission}
    (hi : s.history[i]? = some (.issued b x)) : ∃ pl, plan P m b = some pl ∧ x ∈ flat pl.steps :=
  mem_flat_of_progEmits inv (List.mem_filterMap.mpr ⟨_, List.mem_of_getElem? hi, by simp⟩)

/-- The fixed part's emissions are the fixed ones: a grid arrival, a wait on a non-word counter
or an NBI get. -/
theorem main_emit {P : Params W} {r : Fin W} {pid : Fin 2} {fs : Segment} {x : Emission}
    (hx : x ∈ flat (mainSteps P r pid fs)) : x.actor = cta r pid ∧
      (x.event = .bump (gridArrive r) ∨ (∃ c n mo, x.event = .wait c .ge n mo ∧ ∀ p, c ≠ .word p) ∨
       ∃ k ∈ P.tasks r pid, x.event = .initiate (getT P r pid k)) := by
  rw [flat_main] at hx
  simp only [List.mem_cons, List.mem_append, List.mem_map, List.not_mem_nil, or_false] at hx
  rcases hx with rfl | rfl | ⟨k, hk, rfl⟩ | rfl | rfl | rfl
  · exact ⟨rfl, .inl rfl⟩
  · exact ⟨rfl, .inr (.inl ⟨_, _, _, rfl, fun p => by simp [gridBar]⟩)⟩
  · exact ⟨rfl, .inr (.inr ⟨k, hk, rfl⟩)⟩
  · exact ⟨rfl, .inr (.inl ⟨_, _, _, rfl, fun p => by simp⟩)⟩
  · exact ⟨rfl, .inl rfl⟩
  · exact ⟨rfl, .inr (.inl ⟨_, _, _, rfl, fun p => by simp [gridBar]⟩)⟩

/-- Every delivery in a reachable history is a get of the fixed part, delivered after its
initiation. -/
theorem delivered_classify {P : Params W} {m : Meta W} {reach : ShmemReach} {w : CellWrites}
    (hb : m.Structural) {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f)
    {δ : Nat} {a : Agent} {t : Transfer} {s : Nat}
    (hδ : f.history[δ]? = some (.delivered a t s)) :
    ∃ r pid k x, a = cta r pid ∧ k ∈ P.tasks r pid ∧ t = getT P r pid k ∧ s < δ ∧
      f.history[s]? = some (.issued (cta r pid) x) ∧ x.actor = cta r pid ∧ x.event = .initiate t := by
  have inv := plan_inv (plan_ok P m hb.sound) run
  obtain ⟨hs, he⟩ := (VeriTile.Bench.AllToAllVdev2DOffset.FixedPart.StartInv.run run).deliv δ a t s hδ
  obtain ⟨o, ho, hoe⟩ := Option.bind_eq_some_iff.mp he
  cases o with
  | segment => simp [Occurrence.event?] at hoe
  | delivered => simp [Occurrence.event?] at hoe
  | issued b x =>
    simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hoe
    obtain ⟨hxa, hxe⟩ := hoe
    have hab := owner_issued inv ho
    obtain ⟨pl, hpl, hxf⟩ := issued_mem_flat inv ho
    obtain ⟨st, hst, hxst⟩ := mem_flat hxf
    obtain ⟨r, pid, k, hbr, hact, hk, htk⟩ := plan_initiate hb hpl hst hxst hxe
    subst hbr
    exact ⟨r, pid, k, x, hxa.symm.trans hact, hk, htk, hs, ho, hact, hxe⟩

/-- Every write of a grid counter in a reachable history is a grid arrival of a CTA of that
rank. -/
theorem gridBump_classify {P : Params W} {m : Meta W} {reach : ShmemReach} {w : CellWrites}
    (hb : m.Structural) {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f)
    {i : Nat} {ae : Agent × Event} (hi : (f.history[i]? >>= Occurrence.event?) = some ae)
    {b : Bump} (hbmp : ae.2.bump? = some b) {r : Fin W} (hc : b.counter = gridBar r) :
    ∃ pid : Fin 2, ae = (cta r pid, .bump (gridArrive r)) := by
  have inv := plan_inv (plan_ok P m hb.sound) run
  obtain ⟨o, ho, hoe⟩ := Option.bind_eq_some_iff.mp hi
  cases o with
  | segment => simp [Occurrence.event?] at hoe
  | delivered a t s =>
    simp only [Occurrence.event?, Option.some.injEq] at hoe; subst hoe
    obtain ⟨r', pid', k, x, -, -, rfl, -⟩ := delivered_classify hb run ho
    simp only [Event.bump?, getT, Option.some.injEq] at hbmp; subst hbmp
    simp [gridBar] at hc
  | issued a x =>
    simp only [Occurrence.event?, Option.some.injEq] at hoe; subst hoe
    have hxa := owner_issued inv ho
    obtain ⟨pl, hpl, hxf⟩ := issued_mem_flat inv ho
    have htouch : Touches x.event (gridBar r) := .inl (by simp only at hbmp; rw [hbmp, ← hc]; rfl)
    cases hrole : ctaOf W a with
    | none =>
      rw [plan_lane hrole] at hpl
      obtain ⟨st, hst, hxst⟩ := mem_flat hxf
      exact absurd htouch (((hb.sound.lanes a pl hrole hpl).2 st hst x hxst).1 r)
    | some rp =>
      obtain ⟨r', pid⟩ := rp
      have := ctaOf_eq_some hrole; subst this
      rw [plan_cta] at hpl; cases hpl
      have hxm : x ∈ flat (ctaSteps P m r' pid) := hxf
      simp only [ctaSteps, flat, List.flatMap_append, List.mem_append] at hxm
      rcases hxm with hxm | hxm
      · exact absurd htouch ((pre_emits hb.sound (by simpa [flat] using hxm)).1.1 r)
      · obtain ⟨hact, h1 | ⟨c, n, mo, h2, -⟩ | ⟨k', -, h3⟩⟩ := main_emit (by simpa [flat] using hxm)
        · simp only at hbmp; rw [h1] at hbmp; simp only [Event.bump?, Option.some.injEq] at hbmp
          subst hbmp
          have hr : r' = r := by
            simp only [gridArrive, gridBar, Counter.rendezvous.injEq] at hc; exact Fin.ext (by omega)
          subst hr
          exact ⟨pid, by simp [hact, h1]⟩
        · simp only at hbmp; rw [h2] at hbmp; cases hbmp
        · simp only at hbmp; rw [h3] at hbmp; cases hbmp

/-- **Round 1 of the grid barrier.** When CTA `(r, pid)` passes its first grid wait at `w`,
CTA 0 of rank `r` made its first grid arrival at some `j₀ < w`, and that arrival is ordered
before the wait (`RoundEdge`) for every cell. -/
theorem round1 {P : Params W} {m : Meta W} {reach : ShmemReach} {w : CellWrites}
    (hb : m.Structural) {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f)
    {r : Fin W} {pid : Fin 2} {wt : Nat}
    (hw : (f.history[wt]? >>= Occurrence.event?) = some (cta r pid, .wait (gridBar r) .ge 2 (.atomic .gpu .acquire)))
    (p : Addr) :
    ∃ j₀ < wt, FirstArrival f.history r j₀ ∧ RoundEdge (d2Launch P m reach w) f.history p j₀ wt := by
  set l := d2Launch P m reach w
  set h := f.history
  have hwlt : wt < h.length := by
    by_contra hge; rw [List.getElem?_eq_none (by omega)] at hw; cases hw
  have hsplit : f.trace = (h.take wt).filterMap Occurrence.event? ++
      (cta r pid, .wait (gridBar r) .ge 2 (.atomic .gpu .acquire)) :: (h.drop (wt + 1)).filterMap Occurrence.event? := by
    have : h = h.take wt ++ h[wt] :: h.drop (wt + 1) := by
      conv_lhs => rw [← List.take_append_drop wt h, List.drop_eq_getElem_cons hwlt]
    obtain ⟨o, ho, hoe⟩ := Option.bind_eq_some_iff.mp hw
    rw [List.getElem?_eq_getElem hwlt, Option.some.injEq] at ho
    change h.filterMap Occurrence.event? = _
    conv_lhs => rw [this]
    simp only [List.filterMap_append, List.filterMap_cons, ho, hoe]
  have sound := d2_sound P m hb.sound reach w
  have hbar : (gridBar r).IsBarrier := by simp [gridBar, Counter.IsBarrier]
  obtain ⟨-, -, hpos, hn⟩ := (sound.rosters init sched f run _ _ _ hsplit (gridBar r) hbar).2 .ge 2 _
    (gridRoster r) rfl (launchRoster_grid m r)
  simp only [gridRoster, List.length_cons, List.length_nil] at hn
  have lag := sound.no_lag run hbar (launchRoster_grid m r) _ _ _ _ _ _ hsplit
  -- every bump of the grid counter is a grid arrival
  have arrive : ∀ who, 1 ≤ Trace.arrivals ((h.take wt).filterMap Occurrence.event?) who (gridBar r) →
      ∃ i < wt, (h[i]? >>= Occurrence.event?) = some (who, .bump (gridArrive r)) := by
    intro who hge
    obtain ⟨ae, hae, hp⟩ := List.countP_pos_iff.mp hge
    simp only [decide_eq_true_eq] at hp
    obtain ⟨i, hi, hie⟩ := mem_trace_take hae
    obtain ⟨b, hbb, hbc⟩ := Option.map_eq_some_iff.mp hp.2
    obtain ⟨pid', he⟩ := gridBump_classify hb run hie hbb hbc
    refine ⟨i, hi, ?_⟩
    subst he; simp only at hp; rw [hie, ← hp.1]
  have h0 : ∃ i, i < wt ∧ (h[i]? >>= Occurrence.event?) = some (cta r 0, .bump (gridArrive r)) := by
    obtain ⟨i, hi, he⟩ := arrive (cta r 0) (by have := lag (cta r 0) (by simp [gridRoster]); omega)
    exact ⟨i, hi, he⟩
  classical
  let j₀ := Nat.find h0
  have hj₀ : j₀ < wt ∧ _ := Nat.find_spec h0
  have hfirst : FirstArrival h r j₀ := ⟨hj₀.2, fun i hi he => Nat.find_min h0 hi ⟨by omega, he⟩⟩
  refine ⟨j₀, hj₀.1, hfirst, ?_⟩
  have classify : ∀ x ∈ h.take wt, ∀ ae ∈ x.event?, ∀ bump ∈ ae.2.bump?, bump.counter = gridBar r →
      ae.1 ∈ gridRoster r ∧ ae.2 = .bump (gridArrive r) := by
    intro x hx ae hae bump hbump hbc
    obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hx
    simp only [List.length_take] at hi
    have hie : (h[i]? >>= Occurrence.event?) = some ae := by
      rw [List.getElem?_eq_getElem (by omega : i < h.length)]
      change (h[i]).event? = some ae
      simpa [List.getElem_take] using hae
    obtain ⟨pid', he⟩ := gridBump_classify hb run hie hbump hbc
    subst he
    exact ⟨by fin_cases pid' <;> simp [gridRoster], rfl⟩
  refine ⟨gridBar r, cta r 0, cta r pid, .atomic .gpu .release, .atomic .gpu .acquire, gridRoster r, 1,
    trivial, launchRoster_grid m r, gridRoster_nodup r, by simp [gridRoster],
    by fin_cases pid <;> simp [gridRoster], rfl, Nat.one_pos, hj₀.1, hj₀.2, by simpa [gridRoster] using hw,
    fun x hx ae hae bump hbump hbc => classify x (List.take_subset_take_left _ (by omega) hx) ae hae bump hbump hbc,
    ?_, ?_⟩
  dsimp only
  refine ⟨?_, fun who hwho => ?_⟩
  · -- exactly one arrival of CTA 0 up to its first
    rw [List.take_succ_eq_append_getElem (by omega), List.filterMap_append, List.countP_append,
      List.countP_eq_zero.mpr]
    · obtain ⟨o, ho, hoe⟩ := Option.bind_eq_some_iff.mp hj₀.2
      rw [List.getElem?_eq_getElem (by omega), Option.some.injEq] at ho
      rw [ho]; simp [hoe, gridArrive, Event.bump?]
    · intro ae hae hp
      simp only [decide_eq_true_eq] at hp
      obtain ⟨i, hi, hie⟩ := mem_trace_take hae
      obtain ⟨pid', he⟩ := gridBump_classify hb run hie hp.2 rfl
      subst he
      exact hfirst.2 i hi (by rw [hie]; simp only at hp; rw [hp.1])
  · have hle := lag who hwho
    obtain ⟨i, hi, he⟩ := arrive who (by omega)
    apply List.countP_pos_iff.mpr
    refine ⟨(who, .bump (gridArrive r)), ?_, by simp [Event.bump?, gridArrive]⟩
    have hih : i < h.length := by omega
    rw [List.getElem?_eq_getElem hih] at he
    have hmem : h[i] ∈ h.take wt := by
      rw [List.mem_iff_getElem]
      exact ⟨i, by simp; omega, by simp⟩
    exact List.mem_filterMap.mpr ⟨h[i], hmem, he⟩
  · simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, cta, Agent.rankOf]

/-! ## 8. Classifying the occurrences of a run -/

/-- The accesses of a get's delivery: stores of its receive rows, loads of its send rows. -/
theorem complete_access {P : Params W} {r : Fin W} {pid : Fin 2} {j : Nat} {a : Agent} {s : Nat} {p : Addr}
    {k : AccessKind} {mo : Mode} (h : (Occurrence.delivered a (getT P r pid j) s).access p k mo) :
    (k = .store ∧ p ∈ (getT P r pid j).dst) ∨ (k = .load ∧ p ∈ (getT P r pid j).src) := by
  have hn : (getT P r pid j).nbi = true := rfl
  have hc : (getT P r pid j).completion = some ⟨.delivered (cta r pid), .add, 1, .shmem .release⟩ := rfl
  simp only [Occurrence.access, Event.accesses, hn, ↓reduceIte, hc, Option.map_some,
    Option.getD_some, List.mem_append, List.mem_map] at h
  rcases h with (⟨q, hq, he⟩ | ⟨q, hq, he⟩) | h
  · simp only [Prod.mk.injEq] at he; obtain ⟨rfl, rfl, -⟩ := he; exact .inl ⟨rfl, hq⟩
  · simp only [Prod.mk.injEq] at he; obtain ⟨rfl, rfl, -⟩ := he; exact .inr ⟨rfl, hq⟩
  · simp [Bump.accesses] at h

/-- The segment at a fixed program state of CTA `(r, pid)`. -/
theorem segAt_fixed (P : Params W) (m : Meta W) (r : Fin W) (pid : Fin 2) {pc : Nat}
    (hk : (pre m r pid).length ≤ pc)
    (hfirst : pc = (pre m r pid).length → first m r pid = idleSeg (cta r pid)) :
    segAt ⟨ctaSteps P m r pid, writeback P r pid⟩ pc = idleSeg (cta r pid) ∨
    (∃ k ∈ P.tasks r pid, segAt ⟨ctaSteps P m r pid, writeback P r pid⟩ pc =
      readOnlySeg (cta r pid) {outSplitsCell r.val k, srcOffCell r.val k, localOffCell r.val k} ∧
      (pre m r pid).length + 2 ≤ pc) ∨
    (segAt ⟨ctaSteps P m r pid, writeback P r pid⟩ pc = writeback P r pid ∧
      (pre m r pid).length + 2 ≤ pc) := by
  unfold segAt
  dsimp only
  cases hget : (ctaSteps P m r pid)[pc]? with
  | none =>
    refine .inr (.inr ⟨rfl, ?_⟩)
    have := List.getElem?_eq_none_iff.mp hget
    simp [ctaSteps, mainSteps] at this; omega
  | some st =>
    dsimp only
    simp only [ctaSteps] at hget
    rw [List.getElem?_append_right hk] at hget
    obtain ⟨j, hj⟩ : ∃ j, pc - (pre m r pid).length = j := ⟨_, rfl⟩
    rw [hj] at hget
    match j, hj with
    | 0, hj =>
      simp only [mainSteps, List.getElem?_cons_zero, Option.some.injEq] at hget
      subst hget; exact .inl (hfirst (by omega))
    | 1, hj =>
      simp only [mainSteps, List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hget
      subst hget; exact .inl rfl
    | j + 2, hj =>
      simp only [mainSteps, List.getElem?_cons_succ] at hget
      have hmem := List.mem_of_getElem? hget
      simp only [getSteps, quietStep, List.mem_append, List.mem_map, List.mem_cons,
        List.not_mem_nil, or_false] at hmem
      rcases hmem with ⟨k, hk, rfl⟩ | rfl | rfl | rfl
      · exact .inr (.inl ⟨k, hk, rfl, by omega⟩)
      · exact .inl rfl
      · exact .inl rfl
      · exact .inl rfl

/-- An access of cell `p` by occurrence `o` of CTA `(r, pid)`'s fixed part: a segment touching
its tasks' rows of the three index tables (writing only `source_offset`), or the delivery of one
of its gets (storing its receive rows, loading its send rows). -/
def FixedAccess (P : Params W) (r : Fin W) (pid : Fin 2) (o : Occurrence) (p : Addr) (k : AccessKind) : Prop :=
  (∃ R ws, o = .segment (cta r pid) R ws ∧ ∃ t ∈ P.tasks r pid,
     (p = outSplitsCell r.val t ∨ p = srcOffCell r.val t ∨ p = localOffCell r.val t) ∧
     (k.writes = true → p = srcOffCell r.val t)) ∨
  (∃ t ∈ P.tasks r pid, ∃ s, o = .delivered (cta r pid) (getT P r pid t) s ∧
     ((k = .store ∧ p ∈ (getT P r pid t).dst) ∨ (k = .load ∧ p ∈ (getT P r pid t).src)))

/-- An accessing occurrence of CTA `(r, pid)`'s fixed part at position `i`: a segment of the
CTA, or the delivery of one of its gets; it comes after the CTA's first grid wait at `wt`,
which happens before it for every cell. -/
structure FixedOcc (l : Launch Nat) (P : Params W) (h : History) (i : Nat) (o : Occurrence)
    (r : Fin W) (pid : Fin 2) (wt : Nat) : Prop where
  wait : (h[wt]? >>= Occurrence.event?) = some (cta r pid, .wait (gridBar r) .ge 2 (.atomic .gpu .acquire))
  hb : ∀ q, HB l h q wt i
  kind : (∃ R ws, o = .segment (cta r pid) R ws) ∨
    ∃ t ∈ P.tasks r pid, ∃ s x, o = .delivered (cta r pid) (getT P r pid t) s ∧ s < i ∧
      h[s]? = some (.issued (cta r pid) x) ∧ x.event = .initiate (getT P r pid t)

/-- The first grid wait of CTA `(r, pid)` occurs before every emission it issues after it. -/
private theorem wait1_before {P : Params W} {m : Meta W} {l : Launch Nat} {s : Config Nat}
    (inv : Inv (plan P m) l s) {r : Fin W} {pid : Fin 2} {i : Nat}
    (hlen : (flat (pre m r pid)).length + 2 ≤ (progEmits (s.history.take i) (cta r pid)).length) :
    ∃ wt < i, s.history[wt]? = some (.issued (cta r pid)
      (emitE (cta r pid) (.wait (gridBar r) .ge 2 (.atomic .gpu .acquire)))) := by
  obtain ⟨wt, hwt, he⟩ := issued_of_lt (h := s.history) (a := cta r pid) (n := (flat (pre m r pid)).length + 1)
    (i := i) (by omega)
  refine ⟨wt, hwt, ?_⟩
  rw [he]; congr 2
  have hp : progEmits (s.history.take i) (cta r pid) <+: flat (ctaSteps P m r pid) := by
    have := (progEmits_take_prefix s.history (cta r pid) i).trans
      (progEmits_prefix_flat inv (plan_cta P m r pid))
    exact this
  have := (flat_base P m r pid).2
  rw [List.getElem?_eq_some_iff] at this
  obtain ⟨hl, he'⟩ := this
  rw [hp.getElem (by omega)]; exact he'

theorem occ_classify {P : Params W} {m : Meta W} {reach : ShmemReach} {w : CellWrites}
    (hb : m.Structural) {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f)
    {i : Nat} {o : Occurrence} (hi : f.history[i]? = some o) {p : Addr} {k : AccessKind} {mo : Mode}
    (hacc : o.access p k mo) :
    CompOcc W f.history i ∨ ∃ r pid wt, FixedOcc (d2Launch P m reach w) P f.history i o r pid wt ∧
      FixedAccess P r pid o p k := by
  set l := d2Launch P m reach w
  have inv := plan_inv (plan_ok P m hb.sound) run
  -- a CTA 0 occurrence whose program has issued only component emissions is a component one
  have comp0 : ∀ r, o.owner = cta r 0 →
      (∀ x ∈ progEmits (f.history.take i) (cta r 0), x ∈ flat (pre m r 0)) →
      (∀ x, o = .issued (cta r 0) x → x ∈ flat (pre m r 0)) → CompOcc W f.history i := by
    intro r hown hpre hself
    refine ⟨o, hi, .inr ⟨r, hown, fun j hj hfa => ?_⟩⟩
    obtain ⟨o', ho', he'⟩ := Option.bind_eq_some_iff.mp hfa.1
    cases o' with
    | segment => simp [Occurrence.event?] at he'
    | delivered => simp [Occurrence.event?] at he'
    | issued b x =>
      simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at he'
      have hbx := owner_issued inv ho'
      rw [he'.1] at hbx; subst hbx
      have hxp : x ∈ flat (pre m r 0) := by
        rcases Nat.lt_or_ge j i with hlt | hge
        · exact hpre x (mem_progEmits_take ho' hlt)
        · have : j = i := by omega
          subst this; rw [hi] at ho'; cases ho'; exact hself x rfl
      exact ((pre_emits hb.sound hxp).1.1 r) (.inl (by rw [he'.2]; rfl))
  cases o with
  | segment a R ws =>
    obtain ⟨pl, pc, σ, hpl, hle, hpref, hR, hW⟩ := segInv_run (plan_ok P m hb.sound) run i a R ws hi
    cases hrole : ctaOf W a with
    | none => exact .inl ⟨_, hi, .inl hrole⟩
    | some rp =>
      obtain ⟨r, pid⟩ := rp
      have := ctaOf_eq_some hrole; subst this
      rw [plan_cta] at hpl; cases hpl
      by_cases hc : pid = 0 ∧ pc ≤ (pre m r pid).length
      · obtain ⟨h0, hpc⟩ := hc; subst h0
        refine .inl (comp0 r rfl (fun x hx => ?_) (fun x hx => by cases hx))
        rw [hpref] at hx
        simp only [List.take_append_of_le_length hpc] at hx
        exact ((List.take_prefix _ _).flatMap Step.emits).subset hx
      · have hk : (pre m r pid).length ≤ pc := by
          by_cases h0 : pid = 0
          · subst h0; omega
          · simp [pre, h0]
        have hfirst : pc = (pre m r pid).length → first m r pid = idleSeg (cta r pid) := by
          intro he; by_cases h0 : pid = 0
          · subst h0; omega
          · simp [first, h0]
        have hacc' := hacc
        simp only [Occurrence.access] at hacc'
        rcases segAt_fixed P m r pid hk hfirst with hs | ⟨t, ht, hs, hpc⟩ | ⟨hs, hpc⟩
        · exfalso
          cases k <;> cases mo <;> simp [Occurrence.access, hR, hW, hs, idleSeg] at hacc
        all_goals
          have hlen : (flat (pre m r pid)).length + 2 ≤ (progEmits (f.history.take i) (cta r pid)).length := by
            rw [hpref]
            have : (flat ((ctaSteps P m r pid).take ((pre m r pid).length + 2))).length ≤
                (flat ((ctaSteps P m r pid).take pc)).length :=
              ((List.take_prefix_take_left (by omega)).flatMap Step.emits).length_le
            refine le_trans ?_ this
            have ht2 : (ctaSteps P m r pid).take ((pre m r pid).length + 2) =
                pre m r pid ++ (mainSteps P r pid (first m r pid)).take 2 := by
              simp [ctaSteps, List.take_append]
            rw [ht2]
            simp [flat, mainSteps, ev, Step.emits]
          obtain ⟨wt, hwt, hwe⟩ := wait1_before inv hlen
          refine .inr ⟨r, pid, wt, ⟨by rw [hwe]; rfl, fun q => hb_po hwe hi hwt rfl rfl, .inl ⟨R, ws, rfl⟩⟩, ?_⟩
        · refine .inl ⟨R, ws, rfl, ?_⟩
          cases k <;> cases mo <;> simp only [Occurrence.access, hR, hW, hs, readOnlySeg,
            Set.mem_insert_iff, Set.mem_singleton_iff, Set.mem_empty_iff_false] at hacc
          all_goals first
            | exact absurd hacc id
            | exact ⟨t, ht, by tauto, by simp [AccessKind.writes]⟩
        · refine .inl ⟨R, ws, rfl, ?_⟩
          simp only [Occurrence.access, hR, hW] at hacc
          rw [hs] at hacc
          cases k <;> cases mo <;> simp only [writeback, copySeg,
            Set.mem_image, Set.mem_setOf_eq] at hacc <;>
            first
            | exact absurd hacc id
            | (obtain ⟨q, ⟨t, ht, rfl⟩, rfl⟩ := hacc
               exact ⟨t, ht, .inr (.inr rfl), by simp [AccessKind.writes]⟩)
            | (obtain ⟨t, ht, rfl⟩ := hacc
               exact ⟨t, ht, .inr (.inl rfl), fun _ => rfl⟩)
  | issued b x =>
    have hxb := owner_issued inv hi
    obtain ⟨pl, hpl, hxf⟩ := issued_mem_flat inv hi
    cases hrole : ctaOf W b with
    | none => exact .inl ⟨_, hi, .inl (by simp only [Occurrence.owner, hxb]; exact hrole)⟩
    | some rp =>
      obtain ⟨r, pid⟩ := rp
      have := ctaOf_eq_some hrole; subst this
      rw [plan_cta] at hpl; cases hpl
      have hn := issued_at inv (plan_cta P m r pid) hi
      by_cases hc : (progEmits (f.history.take i) (cta r pid)).length < (flat (pre m r pid)).length
      · -- a component emission of CTA 0
        have hpre_n : ∀ n < (flat (pre m r pid)).length, ∀ y, (flat (ctaSteps P m r pid))[n]? = some y →
            y ∈ flat (pre m r pid) := by
          intro n hn y hy
          simp only [ctaSteps, flat, List.flatMap_append] at hy
          rw [List.getElem?_append_left (by simpa [flat] using hn)] at hy
          exact List.mem_of_getElem? hy
        have hx := hpre_n _ hc x hn
        by_cases h0 : pid = 0
        · subst h0
          refine .inl (comp0 r (by simp [Occurrence.owner, hxb]) (fun y hy => ?_) (fun y hy => by cases hy; exact hx))
          obtain ⟨n, hnl, rfl⟩ := List.getElem_of_mem hy
          have hp := (progEmits_take_prefix f.history (cta r 0) i).trans
            (progEmits_prefix_flat inv (plan_cta P m r 0))
          exact hpre_n n (by omega) _ (by
            rw [List.getElem?_eq_getElem (Nat.lt_of_lt_of_le hnl hp.length_le)]
            exact congrArg some (hp.getElem hnl).symm)
        · simp [pre, h0, flat] at hx
      · exfalso
        have hge : (flat (pre m r pid)).length ≤ (progEmits (f.history.take i) (cta r pid)).length := by omega
        have hm := getElem_flat_base hn hge
        obtain ⟨-, h1 | ⟨c, n, mo', h2, hw⟩ | ⟨t, -, h3⟩⟩ := main_emit (List.mem_of_getElem? hm)
        · simp [Occurrence.access, h1, Event.accesses, Bump.accesses, gridArrive, gridBar] at hacc
        · cases c with
          | word q => exact hw q rfl
          | _ => simp [Occurrence.access, h2, Event.accesses] at hacc
        · simp [Occurrence.access, h3, Event.accesses, getT] at hacc
  | delivered a t s =>
    obtain ⟨r, pid, j, x, rfl, hj, rfl, hs, hsx, hxa, hxe⟩ := delivered_classify hb run hi
    have hn := issued_at inv (plan_cta P m r pid) hsx
    have hge := initiate_after_wait hb.sound hn hxe
    obtain ⟨wt, hwt, hwe⟩ := wait1_before inv (i := s) (by omega)
    refine .inr ⟨r, pid, wt, ⟨by rw [hwe]; rfl, fun q => ?_, .inr ⟨j, hj, s, x, rfl, hs, hsx, hxe⟩⟩, ?_⟩
    · refine (hb_po hwe hsx hwt rfl rfl).tail ⟨_, _, hsx, hi, hs, .inr (.inr (.inl ⟨cta r pid, getT P r pid j, ?_, rfl⟩))⟩
      show some (x.actor, x.event) = _
      rw [hxa, hxe]
    · exact .inr ⟨j, hj, s, rfl, complete_access hacc⟩

/-! ## 9. Each get is delivered once -/

/-- Where a get sits in its CTA's emissions. -/
theorem initiate_pos {P : Params W} {m : Meta W} (hm : m.Sound) {r : Fin W} {pid : Fin 2} {n : Nat} {x : Emission}
    (h : (flat (ctaSteps P m r pid))[n]? = some x) {t : Nat} (ht : t ∈ P.tasks r pid)
    (he : x.event = .initiate (getT P r pid t)) {q : Addr} (hq : q ∈ (getT P r pid t).dst) :
    ∃ j, (P.tasks r pid)[j]? = some t ∧ n = (flat (pre m r pid)).length + 2 + j := by
  have hge := initiate_after_wait hm h he
  have h' := getElem_flat_base h (by omega)
  rw [flat_main] at h'
  obtain ⟨j, hj⟩ : ∃ j, n - (flat (pre m r pid)).length = j + 2 := ⟨n - (flat (pre m r pid)).length - 2, by omega⟩
  rw [hj, List.getElem?_cons_succ, List.getElem?_cons_succ] at h'
  refine ⟨j, ?_, by omega⟩
  by_cases hjt : j < (P.tasks r pid).length
  · rw [List.getElem?_append_left (by simpa using hjt), List.getElem?_map,
      List.getElem?_eq_getElem hjt] at h'
    simp only [Option.map_some, Option.some.injEq] at h'
    subst h'
    simp only [emitE, Event.initiate.injEq] at he
    have hmem : (P.tasks r pid)[j] ∈ P.tasks r pid := List.getElem_mem hjt
    obtain ⟨-, -, hk⟩ := getT_inj hmem ht (he ▸ hq) hq
    rw [List.getElem?_eq_getElem hjt, hk]
  · rw [List.getElem?_append_right (by simpa using hjt)] at h'
    simp only [List.length_map] at h'
    obtain ⟨u, hu⟩ : ∃ u, j - (P.tasks r pid).length = u := ⟨_, rfl⟩
    rw [hu] at h'
    match u, h' with
    | 0, h' => simp at h'; subst h'; simp [emitE] at he
    | 1, h' => simp at h'; subst h'; simp [emitE] at he
    | 2, h' => simp at h'; subst h'; simp [emitE] at he
    | _ + 3, h' => simp at h'

/-- **Each get is delivered at most once.** Two deliveries of the same get with a nonempty
receive row are the same occurrence. -/
theorem delivered_once {P : Params W} {m : Meta W} {reach : ShmemReach} {w : CellWrites}
    (hb : m.Structural) {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f)
    {r : Fin W} {pid : Fin 2} {t : Nat} (ht : t ∈ P.tasks r pid) {q : Addr} (hq : q ∈ (getT P r pid t).dst)
    {i j s1 s2 : Nat} (hi : f.history[i]? = some (.delivered (cta r pid) (getT P r pid t) s1))
    (hj : f.history[j]? = some (.delivered (cta r pid) (getT P r pid t) s2)) : i = j := by
  have inv := plan_inv (plan_ok P m hb.sound) run
  have hnd : (f.history.filterMap startOf).Nodup := (VeriTile.Bench.AllToAllVdev2DOffset.FixedPart.StartInv.run run).nodup.of_append_right
  by_cases hs : s1 = s2
  · subst hs; exact filterMap_nodup_pos hnd hi hj rfl rfl
  · exfalso
    obtain ⟨r1, pid1, k1, x1, ha1, -, -, -, hs1, -, hx1⟩ := delivered_classify hb run hi
    obtain ⟨r2, pid2, k2, x2, ha2, -, -, -, hs2, -, hx2⟩ := delivered_classify hb run hj
    rw [← ha1] at hs1; rw [← ha2] at hs2
    have hn1 := issued_at inv (plan_cta P m r pid) hs1
    have hn2 := issued_at inv (plan_cta P m r pid) hs2
    obtain ⟨j1, hj1, he1⟩ := initiate_pos hb.sound hn1 ht hx1 hq
    obtain ⟨j2, hj2, he2⟩ := initiate_pos hb.sound hn2 ht hx2 hq
    have hjj : j1 = j2 := by
      have hl1 := (List.getElem?_eq_some_iff.mp hj1).1
      have hl2 := (List.getElem?_eq_some_iff.mp hj2).1
      rw [List.getElem?_eq_getElem hl1] at hj1; rw [List.getElem?_eq_getElem hl2] at hj2
      exact (tasks_nodup P r pid).getElem_inj_iff.mp (Option.some.inj (hj1.trans hj2.symm))
    have hlen : ∀ {a b : Nat} {xa : Emission}, f.history[a]? = some (.issued (cta r pid) xa) → a < b →
        (progEmits (f.history.take a) (cta r pid)).length < (progEmits (f.history.take b) (cta r pid)).length := by
      intro a b xa ha hab
      have hp : progEmits (f.history.take (a + 1)) (cta r pid) <+: progEmits (f.history.take b) (cta r pid) :=
        List.IsPrefix.filterMap _ (List.take_prefix_take_left (by omega))
      rw [progEmits_issued ha] at hp
      have := hp.length_le; simp at this; omega
    rcases Nat.lt_or_gt_of_ne hs with h | h
    · have := hlen hs1 h; omega
    · have := hlen hs2 h; omega

/-! ## 10. Race freedom -/

private theorem not_meta_send {p : Addr} {s : Nat} (hsp : p.space = .global s)
    (hreg : p.region = ("send_data" : RegionName)) : ¬ MetaCell W p := by
  rintro (⟨s', -, -, hr⟩ | ⟨r', h | h | ⟨_, h⟩ | h | h⟩)
  · rw [hreg] at hr; simp at hr
  all_goals rw [hsp] at h; cases h

/-- A component occurrence and a fixed-part occurrence that conflict are ordered. -/
private theorem comp_fixed_hb {P : Params W} {m : Meta W} {reach : ShmemReach} {w : CellWrites}
    (hb : m.Behaves P reach w) {init : DistState} (hpre : D2Pre P init) {sched : Schedule}
    {f : Config Nat}
    (run : Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f)
    {c i : Nat} {oc : Occurrence} (hc : f.history[c]? = some oc) (hcc : CompOcc W f.history c)
    {p : Addr} {kc : AccessKind} {moc : Mode} (hac : oc.access p kc moc)
    {o : Occurrence} {r : Fin W} {pid : Fin 2} {wt : Nat} (hf : FixedOcc (d2Launch P m reach w) P f.history i o r pid wt)
    {kf : AccessKind} (hfa : FixedAccess P r pid o p kf) (hw : kc.writes = true ∨ kf.writes = true) :
    HB (d2Launch P m reach w) f.history p c i := by
  have hcond : p.space = .global r.val ∧
      (kc.writes = true ∨ p.region = ("recv_data" : RegionName) ∨
        p.region = ("source_offset" : RegionName)) := by
    rcases hfa with ⟨-, -, -, t, -, hp, hwr⟩ | ⟨t, -, -, -, ⟨rfl, hq⟩ | ⟨rfl, hq⟩⟩
    · refine ⟨by rcases hp with rfl | rfl | rfl <;> rfl, ?_⟩
      rcases hw with h | h
      · exact .inl h
      · rw [hwr h]; exact .inr (.inr rfl)
    · simp only [getT, List.mem_map, List.mem_range] at hq
      obtain ⟨_, -, rfl⟩ := hq
      exact ⟨rfl, .inr (.inl rfl)⟩
    · exfalso
      simp only [AccessKind.writes, Bool.false_eq_true, or_false] at hw
      simp only [getT, List.mem_map, List.mem_range] at hq
      obtain ⟨_, -, rfl⟩ := hq
      exact not_meta_send rfl rfl (hb.writesIn init hpre sched f run c oc _ kc moc hc hcc hac hw)
  obtain ⟨j₀, hj₀, hfirst, hround⟩ := round1 hb.toStructural run hf.wait p
  have h1 := hb.before init hpre sched f run c oc p kc moc hc hcc hac r hcond.1 hcond.2 j₀ hfirst
  obtain ⟨y, hy, -⟩ := Option.bind_eq_some_iff.mp hf.wait
  obtain ⟨x, hx, -⟩ := Option.bind_eq_some_iff.mp hfirst.1
  exact (h1.tail ⟨x, y, hx, hy, hj₀, .inr (.inl hround)⟩).trans (hf.hb p)

/-- Two conflicting accesses of the fixed part are ordered. -/
private theorem fixed_fixed_hb {P : Params W} {m : Meta W} {reach : ShmemReach} {w : CellWrites}
    (hb : m.Structural) {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f)
    {i j : Nat} {x y : Occurrence} (hij : i < j) (hx : f.history[i]? = some x)
    (hy : f.history[j]? = some y) {p : Addr} {k k' : AccessKind}
    {r : Fin W} {pid : Fin 2} {r' : Fin W} {pid' : Fin 2} (ax : FixedAccess P r pid x p k) (ay : FixedAccess P r' pid' y p k')
    (hwr : k.writes = true ∨ k'.writes = true) : HB (d2Launch P m reach w) f.history p i j := by
  rcases ax with ⟨R, ws, rfl, t, ht, hp, hpw⟩ | ⟨t, ht, s, rfl, hax⟩ <;>
    rcases ay with ⟨R', ws', rfl, t', ht', hp', hpw'⟩ | ⟨t', ht', s', rfl, hay⟩
  · -- two segments: the writer is a writeback, so both belong to one CTA
    have key : ∀ {r : Fin W} {pid : Fin 2} {r' : Fin W} {pid' : Fin 2} {t t' : Nat}, t ∈ P.tasks r pid → t' ∈ P.tasks r' pid' →
        p = srcOffCell r.val t →
        (p = outSplitsCell r'.val t' ∨ p = srcOffCell r'.val t' ∨ p = localOffCell r'.val t') →
        r = r' ∧ pid = pid' := by
      intro r pid r' pid' t t' ht ht' h1 h2
      rw [h1] at h2
      rcases h2 with h2 | h2 | h2 <;> simp [outSplitsCell, srcOffCell, localOffCell] at h2
      obtain ⟨hr, rfl⟩ := h2
      have hr' : r = r' := by first | exact hr | exact Fin.ext hr
      subst hr'
      exact ⟨rfl, tasks_ne ht ht'⟩
    obtain ⟨rfl, rfl⟩ : r = r' ∧ pid = pid' := by
      rcases hwr with h | h
      · exact key ht ht' (hpw h) hp'
      · obtain ⟨a, b⟩ := key ht' ht (hpw' h) hp; exact ⟨a.symm, b.symm⟩
    exact hb_po hx hy hij rfl rfl
  · exfalso
    rcases hay with ⟨-, hq⟩ | ⟨-, hq⟩ <;> simp only [getT, List.mem_map, List.mem_range] at hq <;>
      obtain ⟨_, -, rfl⟩ := hq <;> rcases hp with h | h | h <;>
      simp [outSplitsCell, srcOffCell, localOffCell, recvCell, sendCell] at h
  · exfalso
    rcases hax with ⟨-, hq⟩ | ⟨-, hq⟩ <;> simp only [getT, List.mem_map, List.mem_range] at hq <;>
      obtain ⟨_, -, rfl⟩ := hq <;> rcases hp' with h | h | h <;>
      simp [outSplitsCell, srcOffCell, localOffCell, recvCell, sendCell] at h
  · rcases hax with ⟨rfl, hq⟩ | ⟨rfl, hq⟩ <;> rcases hay with ⟨rfl, hq'⟩ | ⟨rfl, hq'⟩
    · obtain ⟨rfl, rfl, rfl⟩ := getT_inj ht ht' hq hq'
      have := delivered_once hb run ht hq hx hy; omega
    · exfalso
      simp only [getT, List.mem_map, List.mem_range] at hq hq'
      obtain ⟨_, -, rfl⟩ := hq; obtain ⟨_, -, h⟩ := hq'; simp [recvCell, sendCell] at h
    · exfalso
      simp only [getT, List.mem_map, List.mem_range] at hq hq'
      obtain ⟨_, -, rfl⟩ := hq; obtain ⟨_, -, h⟩ := hq'; simp [recvCell, sendCell] at h
    · simp [AccessKind.writes] at hwr

/-- **`d2_drf`.** For every component with `Meta.Behaves`, the D2 launch is race-free from every
initial state that meets `D2Pre`. -/
theorem d2_drf {P : Params W} {m : Meta W} {reach : ShmemReach} {w : CellWrites}
    (hb : m.Behaves P reach w) (init : DistState) (hpre : D2Pre P init) :
    DRF (d2Launch P m reach w) init := by
  rintro sched f run ⟨i, j, x, y, p, k, k', mo, mo', hij, hx, hy, hax, hay, hwr, hna, hnhb⟩
  rcases occ_classify hb.toStructural run hx hax with cx | ⟨r, pid, wt, fx, ax⟩ <;>
    rcases occ_classify hb.toStructural run hy hay with cy | ⟨r', pid', wt', fy, ay⟩
  · exact hnhb (hb.drfWithin init hpre sched f run i j x y p k k' mo mo' hij hx hy cx cy hax hay hwr hna)
  · exact hnhb (comp_fixed_hb hb hpre run hx cx hax fy ay hwr)
  · have := (comp_fixed_hb hb hpre run hy cy hay fx ax hwr.symm).lt; omega
  · exact hnhb (fixed_fixed_hb hb.toStructural run hij hx hy ax ay hwr)

/-! ## 11. Every pending get can be delivered -/

/-- A pending transfer is a get of a CTA, started at its initiation occurrence. -/
theorem pending_classify {P : Params W} {m : Meta W} {reach : ShmemReach} {w : CellWrites}
    (hb : m.Structural) {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f)
    {o : Outstanding} (ho : o ∈ f.pending) :
    ∃ r pid k x, k ∈ P.tasks r pid ∧ o.owner = cta r pid ∧ o.transfer = getT P r pid k ∧
      f.history[o.start]? = some (.issued (cta r pid) x) ∧ x.event = .initiate (getT P r pid k) := by
  have inv := plan_inv (plan_ok P m hb.sound) run
  have he := (VeriTile.Bench.AllToAllVdev2DOffset.FixedPart.StartInv.run run).pend o ho
  obtain ⟨oc, hoc, hoe⟩ := Option.bind_eq_some_iff.mp he
  cases oc with
  | segment => simp [Occurrence.event?] at hoe
  | delivered => simp [Occurrence.event?] at hoe
  | issued b x =>
    simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hoe
    obtain ⟨hxa, hxe⟩ := hoe
    obtain ⟨pl, hpl, hxf⟩ := issued_mem_flat inv hoc
    obtain ⟨st, hst, hxst⟩ := mem_flat hxf
    obtain ⟨r, pid, k, hbr, hact, hk, htk⟩ := plan_initiate hb hpl hst hxst hxe
    subst hbr
    exact ⟨r, pid, k, x, hk, hxa.symm.trans hact, htk, hoc, by rw [hxe, htk]⟩

/-- **Each get is started at most once.** -/
theorem initiate_once {P : Params W} {m : Meta W} {reach : ShmemReach} {w : CellWrites}
    (hb : m.Structural) {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f)
    {r : Fin W} {pid : Fin 2} {t : Nat} (ht : t ∈ P.tasks r pid) {q : Addr} (hq : q ∈ (getT P r pid t).dst)
    {s1 s2 : Nat} {x1 x2 : Emission}
    (h1 : f.history[s1]? = some (.issued (cta r pid) x1)) (e1 : x1.event = .initiate (getT P r pid t))
    (h2 : f.history[s2]? = some (.issued (cta r pid) x2)) (e2 : x2.event = .initiate (getT P r pid t)) :
    s1 = s2 := by
  have inv := plan_inv (plan_ok P m hb.sound) run
  by_contra hs
  have hn1 := issued_at inv (plan_cta P m r pid) h1
  have hn2 := issued_at inv (plan_cta P m r pid) h2
  obtain ⟨j1, hj1, he1⟩ := initiate_pos hb.sound hn1 ht e1 hq
  obtain ⟨j2, hj2, he2⟩ := initiate_pos hb.sound hn2 ht e2 hq
  have hjj : j1 = j2 := by
    have hl1 := (List.getElem?_eq_some_iff.mp hj1).1
    have hl2 := (List.getElem?_eq_some_iff.mp hj2).1
    rw [List.getElem?_eq_getElem hl1] at hj1; rw [List.getElem?_eq_getElem hl2] at hj2
    exact (tasks_nodup P r pid).getElem_inj_iff.mp (Option.some.inj (hj1.trans hj2.symm))
  have hlen : ∀ {a b : Nat} {xa : Emission}, f.history[a]? = some (.issued (cta r pid) xa) → a < b →
      (progEmits (f.history.take a) (cta r pid)).length < (progEmits (f.history.take b) (cta r pid)).length := by
    intro a b xa ha hab
    have hp : progEmits (f.history.take (a + 1)) (cta r pid) <+: progEmits (f.history.take b) (cta r pid) :=
      List.IsPrefix.filterMap _ (List.take_prefix_take_left (by omega))
    rw [progEmits_issued ha] at hp
    have := hp.length_le; simp at this; omega
  rcases Nat.lt_or_gt_of_ne hs with h | h
  · have := hlen h1 h; omega
  · have := hlen h2 h; omega

/-- **Every pending get can be delivered.** -/
theorem deliver_enabled {P : Params W} {m : Meta W} {reach : ShmemReach} {w : CellWrites}
    (hb : m.Structural) {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f)
    {o : Outstanding} (ho : o ∈ f.pending) :
    ∃ g, step (d2Launch P m reach w) f (.delivery o.start) g := by
  obtain ⟨pre, post, hsplit⟩ := List.append_of_mem ho
  obtain ⟨r, pid, k, x, hk, hown, htr, hx, hxe⟩ := pending_classify hb run ho
  have hnd : (f.pending.map Outstanding.start).Nodup := (VeriTile.Bench.AllToAllVdev2DOffset.FixedPart.StartInv.run run).nodup.of_append_left
  rw [hsplit, List.map_append, List.map_cons, List.nodup_middle, List.nodup_cons,
    ← List.map_append] at hnd
  refine ⟨_, step.deliver (o := o) (b := ⟨.delivered (cta r pid), .add, 1, .shmem .release⟩)
    (old := Counter.value (d2Launch P m reach w).initialCount f.trace (.delivered (cta r pid)))
    hsplit (by rw [htr]; rfl) (fun _ => rfl) ?_ (fun p h => by cases h) ?_ ?_⟩
  · intro prior _ hfb
    have := hfb.2.1
    rw [htr] at this; simp [getT] at this
  · intro kd p mo hp
    rw [htr] at hp; rw [hown]
    simp only [Event.accesses, getT, List.mem_append, List.mem_map, List.mem_range,
      if_true, Option.map_some, Option.getD_some, Bump.accesses] at hp
    rcases hp with (⟨_, ⟨i, -, rfl⟩, h⟩ | ⟨_, ⟨i, -, rfl⟩, h⟩) | hp
    · cases h; exact ⟨accessible_global _ _, .inl rfl⟩
    · cases h; exact ⟨accessible_global _ _, .inr rfl⟩
    · simp at hp
  · intro kd p mo hp other hother hpo
    have hom : other ∈ f.pending := by
      rw [hsplit]; rcases List.mem_append.mp hother with h | h
      · exact List.mem_append_left _ h
      · exact List.mem_append_right _ (List.mem_cons_of_mem _ h)
    obtain ⟨r', pid', k', x', hk', hown', htr', hx', hxe'⟩ := pending_classify hb run hom
    rw [htr'] at hpo
    rcases complete_access (a := o.owner) (s := o.start) (show (Occurrence.delivered o.owner
      (getT P r pid k) o.start).access p kd mo by rw [← htr]; exact hp) with ⟨-, hq⟩ | ⟨-, hq⟩
    · obtain ⟨rfl, rfl, rfl⟩ := getT_inj hk hk' hq hpo
      have := initiate_once hb run hk hq hx hxe hx' hxe'
      exact hnd.1 (by rw [this]; exact List.mem_map.mpr ⟨other, hother, rfl⟩)
    · simp only [getT, List.mem_map, List.mem_range] at hq hpo
      obtain ⟨_, -, rfl⟩ := hq; obtain ⟨_, -, h⟩ := hpo; simp [recvCell, sendCell] at h

#axiomsClean owner_issued
/--
info: Trust assumptions used by owner_issued:
  none
-/
#guard_msgs in
#print_trust_assumptions owner_issued
#axiomsClean issued_mem_flat
/--
info: Trust assumptions used by issued_mem_flat:
  none
-/
#guard_msgs in
#print_trust_assumptions issued_mem_flat
#axiomsClean main_emit
/--
info: Trust assumptions used by main_emit:
  none
-/
#guard_msgs in
#print_trust_assumptions main_emit
#axiomsClean delivered_classify
/--
info: Trust assumptions used by delivered_classify:
  none
-/
#guard_msgs in
#print_trust_assumptions delivered_classify
#axiomsClean gridBump_classify
/--
info: Trust assumptions used by gridBump_classify:
  none
-/
#guard_msgs in
#print_trust_assumptions gridBump_classify
#axiomsClean round1
/--
info: Trust assumptions used by round1:
  none
-/
#guard_msgs in
#print_trust_assumptions round1
#axiomsClean complete_access
/--
info: Trust assumptions used by complete_access:
  none
-/
#guard_msgs in
#print_trust_assumptions complete_access
#axiomsClean segAt_fixed
/--
info: Trust assumptions used by segAt_fixed:
  none
-/
#guard_msgs in
#print_trust_assumptions segAt_fixed
#axiomsClean wait1_before
/--
info: Trust assumptions used by wait1_before:
  none
-/
#guard_msgs in
#print_trust_assumptions wait1_before
#axiomsClean occ_classify
/--
info: Trust assumptions used by occ_classify:
  none
-/
#guard_msgs in
#print_trust_assumptions occ_classify
#axiomsClean initiate_pos
/--
info: Trust assumptions used by initiate_pos:
  none
-/
#guard_msgs in
#print_trust_assumptions initiate_pos
#axiomsClean delivered_once
/--
info: Trust assumptions used by delivered_once:
  none
-/
#guard_msgs in
#print_trust_assumptions delivered_once
#axiomsClean not_meta_send
/--
info: Trust assumptions used by not_meta_send:
  none
-/
#guard_msgs in
#print_trust_assumptions not_meta_send
#axiomsClean comp_fixed_hb
/--
info: Trust assumptions used by comp_fixed_hb:
  none
-/
#guard_msgs in
#print_trust_assumptions comp_fixed_hb
#axiomsClean fixed_fixed_hb
/--
info: Trust assumptions used by fixed_fixed_hb:
  none
-/
#guard_msgs in
#print_trust_assumptions fixed_fixed_hb
#axiomsClean d2_drf
/--
info: Trust assumptions used by d2_drf:
  none
-/
#guard_msgs in
#print_trust_assumptions d2_drf
#axiomsClean pending_classify
/--
info: Trust assumptions used by pending_classify:
  none
-/
#guard_msgs in
#print_trust_assumptions pending_classify
#axiomsClean initiate_once
/--
info: Trust assumptions used by initiate_once:
  none
-/
#guard_msgs in
#print_trust_assumptions initiate_once
#axiomsClean deliver_enabled
/--
info: Trust assumptions used by deliver_enabled:
  none
-/
#guard_msgs in
#print_trust_assumptions deliver_enabled

end VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.FixedPart
