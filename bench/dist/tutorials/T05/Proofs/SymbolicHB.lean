import bench.dist.tutorials.T05.Proofs.SymbolicSafety

/-! #1810. Every sender-to-receiver handoff and the final zero flag table. -/
namespace VeriTile.Bench.T05.Symbolic
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T05
open VeriTile.Tests.E2ReadsFromDetermined (flag w0 s1 w1 s0 Quiet quiet_free)
open VeriTile.Tests.T05Pilot
open VeriTile.Tests.T05Pilot.Whole (phase take give)
open VeriTile.Bench.T05.BarrierSpec (preAgent laneAgent preEmission entryEmission postEmission
  K11Initial ctaArriveEmission)
open private laneAgent_inj groupEntries k11Recorded k11Recorded_snoc_bump issuedIdx
  countP_filterMap_append filter_getElem?_of_history issued_of_filter_getElem? lt_of_issuedIdx_lt
  eq_of_issuedIdx_eq prefix_getElem? groupEntries_take_prefix eventTag emission_eq_of_fields k11Signal
  k11Recorded_prior_bump flag_inj' isPhaseHit
  K11Counter.phase K11Counter.flag K11Counter.stream
  from bench.dist.tutorials.T05.Proofs.BarrierSpec
open private k11BarrierInv_run k11CtaRoster_nodup k11CtaRoster_mem k11CtaRoster_length
  from bench.dist.tutorials.T05.Proofs.SymbolicInvariant
open private k11Clock_run
  from bench.dist.tutorials.T05.Proofs.SymbolicSafety

/-- CTA barrier exit wait emission of lane `(r, t)` on the CTA of rank `r`. -/
def ctaExitEmission (threads : Nat) (r t : Nat) : Emission :=
  ⟨laneAgent r t, .wait (phase r) .ge threads (.atomic .cta .acquire), .noValue⟩

private theorem laneFull_active_tags (threads : Nat) (n r t : Nat) (act : t < n) :
    (groupEntries (laneFullGroups threads n r t)).map (fun y => eventTag y.2) =
      [1, 2, 3, 4, 5, 6, 7, 8] := by
  simp [laneFullGroups, k11ExpectedGroups, act, groupEntries, entryEmission, postEmission,
    take, give, w0, s1, w1, s0, eventTag, phase, Stream.streamCounter]

private theorem laneFull_inactive_tags (threads : Nat) (n r t : Nat) (inact : ¬ t < n) :
    (groupEntries (laneFullGroups threads n r t)).map (fun y => eventTag y.2) = [1, 6, 7, 8] := by
  simp [laneFullGroups, k11ExpectedGroups, inact, groupEntries, entryEmission, postEmission,
    take, give, eventTag, phase, Stream.streamCounter]

private theorem lane_issuedIdx_active (threads : Nat) {n : Nat} {c : Config (K11BarrierState threads n)}
    (inv : K11BarrierInv threads n c) (r : Fin n) (t : Fin threads) (act : t.val < n)
    {i : Nat} {e : Emission} (hi : c.history[i]? = some (.issued (laneAgent r.val t.val) e)) :
    let k := issuedIdx c.history (laneAgent r.val t.val) i
    match eventTag e.event with
    | 1 => k = 0 | 2 => k = 1 | 3 => k = 2 | 4 => k = 3
    | 5 => k = 4 | 6 => k = 5 | 7 => k = 6 | 8 => k = 7 | _ => True := by
  have hact : e.actor = laneAgent r.val t.val :=
    (inv.histOwn _ (List.mem_of_getElem? hi)).1 _ rfl
  obtain ⟨j, _, htr, -⟩ := inv.laneInv r t
  have hfg := filter_getElem?_of_history hi hact
  change (c.trace.filter _)[_]? = _ at hfg
  rw [htr] at hfg
  have hfull := prefix_getElem? (groupEntries_take_prefix (laneFullGroups threads n r.val t.val) j) hfg
  have hmap := congrArg (Option.map (fun y : Agent × Event => eventTag y.2)) hfull
  rw [← List.getElem?_map, laneFull_active_tags threads n r.val t.val act] at hmap
  generalize issuedIdx c.history (laneAgent r.val t.val) i = k at hmap ⊢
  have hlt : k < 8 := (List.getElem?_eq_some_iff.mp hmap).1
  interval_cases k <;>
    simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.map_some, Option.some.injEq] at hmap <;>
    rw [← hmap]

private theorem lane_issuedIdx_inactive (threads : Nat) {n : Nat} {c : Config (K11BarrierState threads n)}
    (inv : K11BarrierInv threads n c) (r : Fin n) (t : Fin threads) (inact : ¬ t.val < n)
    {i : Nat} {e : Emission} (hi : c.history[i]? = some (.issued (laneAgent r.val t.val) e)) :
    let k := issuedIdx c.history (laneAgent r.val t.val) i
    match eventTag e.event with
    | 1 => k = 0 | 6 => k = 1 | 7 => k = 2 | 8 => k = 3 | _ => True := by
  have hact : e.actor = laneAgent r.val t.val :=
    (inv.histOwn _ (List.mem_of_getElem? hi)).1 _ rfl
  obtain ⟨j, _, htr, -⟩ := inv.laneInv r t
  have hfg := filter_getElem?_of_history hi hact
  change (c.trace.filter _)[_]? = _ at hfg
  rw [htr] at hfg
  have hfull := prefix_getElem? (groupEntries_take_prefix (laneFullGroups threads n r.val t.val) j) hfg
  have hmap := congrArg (Option.map (fun y : Agent × Event => eventTag y.2)) hfull
  rw [← List.getElem?_map, laneFull_inactive_tags threads n r.val t.val inact] at hmap
  generalize issuedIdx c.history (laneAgent r.val t.val) i = k at hmap ⊢
  have hlt : k < 4 := (List.getElem?_eq_some_iff.mp hmap).1
  interval_cases k <;>
    simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.map_some, Option.some.injEq] at hmap <;>
    rw [← hmap]

private theorem k11_issued_of_event (threads : Nat) {n : Nat} {c : Config (K11BarrierState threads n)}
    (inv : K11BarrierInv threads n c) {o : Occurrence} (ho : o ∈ c.history) {a : Agent} {ev : Event}
    (he : o.event? = some (a, ev)) :
    ∃ e, o = .issued a e ∧ e.actor = a ∧ e.event = ev ∧ e.data = .noValue := by
  cases o with
  | segment _ _ _ => simp [Occurrence.event?] at he
  | delivered _ _ _ =>
    rcases inv.histActor _ ho with ⟨r, hp⟩ | ⟨r, t, hp⟩ <;> simp [Occurrence.program?] at hp
  | issued prog e =>
    simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at he
    have hown := (inv.histOwn _ ho).1 prog rfl
    have hnv := (inv.histOwn _ ho).2.2 prog e rfl
    have hprog : prog = a := hown.symm.trans he.1
    subst hprog
    exact ⟨e, rfl, he.1, he.2, hnv⟩

private theorem lane_earlier_issued (threads : Nat) {n : Nat} {c : Config (K11BarrierState threads n)}
    (inv : K11BarrierInv threads n c) (r : Fin n) (t : Fin threads)
    {jIdx : Nat} {e₂ : Emission}
    (hj : c.history[jIdx]? = some (.issued (laneAgent r.val t.val) e₂))
    {k : Nat} {e₁ : Emission}
    (hact₁ : e₁.actor = laneAgent r.val t.val) (hnv₁ : e₁.data = .noValue)
    (hatk : (groupEntries (laneFullGroups threads n r.val t.val))[k]? = some (laneAgent r.val t.val, e₁.event))
    (hklt : k < issuedIdx c.history (laneAgent r.val t.val) jIdx) :
    ∃ iIdx < jIdx,
      c.history[iIdx]? = some (.issued (laneAgent r.val t.val) e₁) ∧
      issuedIdx c.history (laneAgent r.val t.val) iIdx = k := by
  have hact₂ : e₂.actor = laneAgent r.val t.val :=
    (inv.histOwn _ (List.mem_of_getElem? hj)).1 _ rfl
  obtain ⟨j, _, htr, -⟩ := inv.laneInv r t
  have hfg := filter_getElem?_of_history hj hact₂
  have hlen : issuedIdx c.history (laneAgent r.val t.val) jIdx <
      ((c.history.filterMap Occurrence.event?).filter (fun y => decide (y.1 = laneAgent r.val t.val))).length :=
    (List.getElem?_eq_some_iff.mp hfg).1
  have hklen : k < ((c.history.filterMap Occurrence.event?).filter (fun y => decide (y.1 = laneAgent r.val t.val))).length :=
    lt_trans hklt hlen
  have hget := List.getElem?_eq_getElem hklen
  have hpref : (c.trace.filter (fun y => decide (y.1 = laneAgent r.val t.val))) <+:
      groupEntries (laneFullGroups threads n r.val t.val) := by
    rw [htr]; exact groupEntries_take_prefix _ j
  have hmatch := prefix_getElem? hpref hget
  rw [hatk, Option.some.injEq] at hmatch
  rw [← hmatch] at hget
  obtain ⟨iIdx, e', hi, ha', he', hidx'⟩ :=
    issued_of_filter_getElem?
      (fun o ho hoe => by
        obtain ⟨e, rfl, h1, h2, _⟩ := k11_issued_of_event threads inv ho hoe
        exact ⟨e, rfl, h1, h2⟩)
      hget
  have hnv' := (inv.histOwn _ (List.mem_of_getElem? hi)).2.2 _ _ rfl
  have heq : e' = e₁ := emission_eq_of_fields (ha'.trans hact₁.symm) he' (hnv'.trans hnv₁.symm)
  subst heq
  exact ⟨iIdx, lt_of_issuedIdx_lt hi hj ha' hact₂ (hidx'.trans_lt hklt), hi, hidx'⟩

private theorem lane_complete_issued (threads : Nat) {n : Nat} {c : Config (K11BarrierState threads n)}
    (inv : K11BarrierInv threads n c) (done : Complete c) (r : Fin n) (t : Fin threads)
    {k : Nat} {e : Emission}
    (hact : e.actor = laneAgent r.val t.val) (hnv : e.data = .noValue)
    (hatk : (groupEntries (laneFullGroups threads n r.val t.val))[k]? = some (laneAgent r.val t.val, e.event)) :
    ∃ iIdx, c.history[iIdx]? = some (.issued (laneAgent r.val t.val) e) ∧
      issuedIdx c.history (laneAgent r.val t.val) iIdx = k := by
  obtain ⟨j, _, htr, hpc⟩ := inv.laneInv r t
  rw [done.1 (laneAgent r.val t.val)] at hpc
  subst hpc
  rw [List.take_length] at htr
  have hk : ((c.history.filterMap Occurrence.event?).filter (fun y => decide (y.1 = laneAgent r.val t.val)))[k]? =
      some (laneAgent r.val t.val, e.event) := by
    change (c.trace.filter _)[k]? = _; rw [htr]; exact hatk
  obtain ⟨iIdx, e', hi, ha', he', hidx'⟩ :=
    issued_of_filter_getElem?
      (fun o ho hoe => by
        obtain ⟨e₀, rfl, h1, h2, _⟩ := k11_issued_of_event threads inv ho hoe
        exact ⟨e₀, rfl, h1, h2⟩)
      hk
  have hnv' := (inv.histOwn _ (List.mem_of_getElem? hi)).2.2 _ _ rfl
  have heq : e' = e := emission_eq_of_fields (ha'.trans hact.symm) he' (hnv'.trans hnv.symm)
  subst heq
  exact ⟨iIdx, hi, hidx'⟩

private inductive K11WriteClass (threads : Nat) (n : Nat) : Occurrence → Bump → Prop where
  | pre (r : Fin n) :
      K11WriteClass threads n (.issued (preAgent r.val) (preEmission r.val))
        ⟨Stream.streamCounter r.val Bool.false, .add, 1, .atomic .gpu .release⟩
  | send (r : Fin n) (t : Fin threads) (act : t.val < n) :
      K11WriteClass threads n (.issued (laneAgent r.val t.val) (s1 r.val t.val))
        ⟨.word (flag t.val r.val), .set, 1, .atomic .sys .release⟩
  | reset (r : Fin n) (t : Fin threads) (act : t.val < n) :
      K11WriteClass threads n (.issued (laneAgent r.val t.val) (s0 r.val t.val))
        ⟨.word (flag r.val t.val), .set, 0, .atomic .sys .relaxed⟩
  | cta (r : Fin n) (t : Fin threads) :
      K11WriteClass threads n (.issued (laneAgent r.val t.val) (ctaArriveEmission r.val t.val))
        ⟨phase r.val, .add, 1, .atomic .cta .release⟩
  | post (r : Fin n) (t : Fin threads) :
      K11WriteClass threads n (.issued (laneAgent r.val t.val) (postEmission r.val t.val))
        ⟨Stream.streamCounter r.val Bool.true, .add, 1, .atomic .gpu .release⟩

private theorem k11_classify_bump (threads : Nat) {n : Nat} {c : Config (K11BarrierState threads n)}
    (inv : K11BarrierInv threads n c) {x : Occurrence} (hx : x ∈ c.history) {b : Bump}
    (hsig : k11Signal x = some b) : K11WriteClass threads n x b := by
  cases x with
  | segment _ _ _ => simp [k11Signal, Occurrence.event?] at hsig
  | delivered _ _ _ =>
    rcases inv.histActor _ hx with ⟨r, hp⟩ | ⟨r, t, hp⟩ <;> simp [Occurrence.program?] at hp
  | issued a e =>
    have hown := (inv.histOwn _ hx).1 a rfl
    have hnv := (inv.histOwn _ hx).2.2 a e rfl
    have hmemTr : (e.actor, e.event) ∈ c.trace := List.mem_filterMap.mpr ⟨.issued a e, hx, rfl⟩
    rcases inv.histActor _ hx with ⟨r, hp⟩ | ⟨r, t, hp⟩
    · simp only [Occurrence.program?, Option.some.injEq] at hp; subst hp
      obtain ⟨j, _, htr, -⟩ := inv.preInv r
      have hf : (e.actor, e.event) ∈ c.trace.filter (fun y => decide (y.1 = preAgent r.val)) :=
        List.mem_filter.mpr ⟨hmemTr, decide_eq_true hown⟩
      rw [htr] at hf
      have hsub := List.take_subset j [(preEmission r.val, ([] : List Emission))]
      have hm : (e.actor, e.event) ∈ groupEntries [(preEmission r.val, ([] : List Emission))] := by
        obtain ⟨g, hg, hxy⟩ := List.mem_flatMap.mp hf
        exact List.mem_flatMap.mpr ⟨g, hsub hg, hxy⟩
      simp only [groupEntries, List.flatMap_cons, List.flatMap_nil, List.map_cons, List.map_nil,
        List.append_nil, List.mem_singleton, Prod.mk.injEq] at hm
      have heq : e = preEmission r.val := emission_eq_of_fields hm.1 hm.2 hnv
      subst heq
      simp only [k11Signal, Occurrence.event?, Option.bind_some, preEmission, give,
        Event.bump?, Option.some.injEq] at hsig
      subst hsig
      exact .pre r
    · simp only [Occurrence.program?, Option.some.injEq] at hp; subst hp
      obtain ⟨j, _, htr, -⟩ := inv.laneInv r t
      have hf : (e.actor, e.event) ∈ c.trace.filter (fun y => decide (y.1 = laneAgent r.val t.val)) :=
        List.mem_filter.mpr ⟨hmemTr, decide_eq_true hown⟩
      rw [htr] at hf
      have hm : (e.actor, e.event) ∈ groupEntries (laneFullGroups threads n r.val t.val) := by
        obtain ⟨g, hg, hxy⟩ := List.mem_flatMap.mp hf
        exact List.mem_flatMap.mpr ⟨g, List.take_subset j _ hg, hxy⟩
      obtain ⟨g, hg, hxy⟩ := List.mem_flatMap.mp hm
      unfold laneFullGroups k11ExpectedGroups at hg
      by_cases act : t.val < n <;> simp only [act, ↓reduceIte, List.cons_append, List.nil_append,
        List.mem_cons, List.not_mem_nil, or_false] at hg
      all_goals rcases hg with rfl | rfl | rfl | rfl | hg
      all_goals try (rcases hg with rfl | rfl)
      all_goals simp only [List.map_cons, List.map_nil, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at hxy
      all_goals (try rcases hxy with hxy | hxy)
      all_goals obtain ⟨hact, hev⟩ := hxy
      all_goals simp only [k11Signal, Occurrence.event?, Option.bind_some, hev,
        entryEmission, postEmission, take, give, w0, s1, w1, s0, Event.bump?, Option.some.injEq] at hsig
      all_goals first
        | (cases hsig; done)
        | (subst hsig; first
          | (have heq : e = s1 r.val t.val := emission_eq_of_fields hact hev hnv; rw [heq]; exact .send r t act)
          | (have heq : e = s0 r.val t.val := emission_eq_of_fields hact hev hnv; rw [heq]; exact .reset r t act)
          | (have heq : e = ctaArriveEmission r.val t.val := emission_eq_of_fields hact hev hnv; rw [heq]; exact .cta r t)
          | (have heq : e = postEmission r.val t.val := emission_eq_of_fields hact hev hnv; rw [heq]; exact .post r t))

private theorem k11_write_is_bump (threads : Nat) {n : Nat} {c : Config (K11BarrierState threads n)}
    (inv : K11BarrierInv threads n c) {x : Occurrence} (hx : x ∈ c.history)
    {p : Addr} {k : AccessKind} {m : Mode} (hacc : x.access p k m) (hwr : k.writes = Bool.true) :
    ∃ b, k11Signal x = some b ∧ b.counter = .word p := by
  cases x with
  | segment a rd wr =>
    obtain ⟨rfl, rfl⟩ := (inv.histOwn _ hx).2.1 a rd wr rfl
    cases k <;> cases m <;> simp [Occurrence.access] at hacc
  | delivered _ _ _ =>
    rcases inv.histActor _ hx with ⟨r, hp⟩ | ⟨r, t, hp⟩ <;> simp [Occurrence.program?] at hp
  | issued a e =>
    have hown := (inv.histOwn _ hx).1 a rfl
    have hmemTr : (e.actor, e.event) ∈ c.trace := List.mem_filterMap.mpr ⟨.issued a e, hx, rfl⟩
    change (k, p, m) ∈ e.event.accesses at hacc
    rcases inv.histActor _ hx with ⟨r, hp⟩ | ⟨r, t, hp⟩
    · simp only [Occurrence.program?, Option.some.injEq] at hp; subst hp
      obtain ⟨j, _, htr, -⟩ := inv.preInv r
      have hf : (e.actor, e.event) ∈ c.trace.filter (fun y => decide (y.1 = preAgent r.val)) :=
        List.mem_filter.mpr ⟨hmemTr, decide_eq_true hown⟩
      rw [htr] at hf
      have hm : (e.actor, e.event) ∈ groupEntries [(preEmission r.val, ([] : List Emission))] := by
        obtain ⟨g, hg, hxy⟩ := List.mem_flatMap.mp hf
        exact List.mem_flatMap.mpr ⟨g, List.take_subset j _ hg, hxy⟩
      simp only [groupEntries, List.flatMap_cons, List.flatMap_nil, List.map_cons, List.map_nil,
        List.append_nil, List.mem_singleton, Prod.mk.injEq] at hm
      rw [hm.2] at hacc
      simp only [preEmission, give, Event.accesses, Bump.accesses, Stream.streamCounter,
        List.mem_singleton, Prod.mk.injEq] at hacc
      obtain ⟨-, rfl, -⟩ := hacc
      exact ⟨⟨Stream.streamCounter r.val Bool.false, .add, 1, .atomic .gpu .release⟩,
        by simp [k11Signal, Occurrence.event?, hm.2, preEmission, give, Event.bump?], rfl⟩
    · simp only [Occurrence.program?, Option.some.injEq] at hp; subst hp
      obtain ⟨j, _, htr, -⟩ := inv.laneInv r t
      have hf : (e.actor, e.event) ∈ c.trace.filter (fun y => decide (y.1 = laneAgent r.val t.val)) :=
        List.mem_filter.mpr ⟨hmemTr, decide_eq_true hown⟩
      rw [htr] at hf
      have hm : (e.actor, e.event) ∈ groupEntries (laneFullGroups threads n r.val t.val) := by
        obtain ⟨g, hg, hxy⟩ := List.mem_flatMap.mp hf
        exact List.mem_flatMap.mpr ⟨g, List.take_subset j _ hg, hxy⟩
      obtain ⟨g, hg, hxy⟩ := List.mem_flatMap.mp hm
      unfold laneFullGroups k11ExpectedGroups at hg
      by_cases act : t.val < n <;> simp only [act, ↓reduceIte, List.cons_append, List.nil_append,
        List.mem_cons, List.not_mem_nil, or_false] at hg
      all_goals rcases hg with rfl | rfl | rfl | rfl | hg
      all_goals try (rcases hg with rfl | rfl)
      all_goals simp only [List.map_cons, List.map_nil, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at hxy
      all_goals (try rcases hxy with hxy | hxy)
      all_goals obtain ⟨hact, hev⟩ := hxy
      all_goals rw [hev] at hacc
      all_goals simp only [entryEmission, postEmission, take, give, w0, s1, w1, s0,
        Event.accesses, Bump.accesses, Stream.streamCounter, phase,
        List.mem_singleton, List.not_mem_nil, Prod.mk.injEq] at hacc
      all_goals obtain ⟨rfl, rfl, -⟩ := hacc
      all_goals first
        | (cases hwr; done)
        | (refine ⟨_, by simp only [k11Signal, Occurrence.event?, Option.bind_some, hev, s1, s0, postEmission, give, Event.bump?]; rfl, ?_⟩; rfl)

private theorem k11_streamOnlyAdds (threads : Nat) {n : Nat} {c : Config (K11BarrierState threads n)}
    (inv : K11BarrierInv threads n c) (r : Fin n) (stg : Bool) (j : Nat) :
    ∀ x ∈ c.history.take j, x.onlyAddsTo (Stream.streamCounter r.val stg) := by
  intro x hx
  have hmem := List.mem_of_mem_take hx
  cases x with
  | segment a rd wr =>
    obtain ⟨rfl, rfl⟩ := (inv.histOwn _ hmem).2.1 a rd wr rfl
    intro _ _; exact Set.notMem_empty _
  | delivered _ _ _ =>
    rcases inv.histActor _ hmem with ⟨q, hp⟩ | ⟨q, t, hp⟩ <;> simp [Occurrence.program?] at hp
  | issued a e =>
    cases hsig : k11Signal (.issued a e) with
    | none =>
      have hown := (inv.histOwn _ hmem).1 a rfl
      have hmemTr : (e.actor, e.event) ∈ c.trace := List.mem_filterMap.mpr ⟨.issued a e, hmem, rfl⟩
      rcases inv.histActor _ hmem with ⟨q, hp⟩ | ⟨q, t, hp⟩
      · simp only [Occurrence.program?, Option.some.injEq] at hp; subst hp
        obtain ⟨j', _, htr, -⟩ := inv.preInv q
        have hf : (e.actor, e.event) ∈ c.trace.filter (fun y => decide (y.1 = preAgent q.val)) :=
          List.mem_filter.mpr ⟨hmemTr, decide_eq_true hown⟩
        rw [htr] at hf
        have hm : (e.actor, e.event) ∈ groupEntries [(preEmission q.val, ([] : List Emission))] := by
          obtain ⟨g, hg, hxy⟩ := List.mem_flatMap.mp hf
          exact List.mem_flatMap.mpr ⟨g, List.take_subset j' _ hg, hxy⟩
        simp only [groupEntries, List.flatMap_cons, List.flatMap_nil, List.map_cons, List.map_nil,
          List.append_nil, List.mem_singleton, Prod.mk.injEq] at hm
        simp [k11Signal, Occurrence.event?, hm.2, preEmission, give, Event.bump?] at hsig
      · simp only [Occurrence.program?, Option.some.injEq] at hp; subst hp
        obtain ⟨j', _, htr, -⟩ := inv.laneInv q t
        have hf : (e.actor, e.event) ∈ c.trace.filter (fun y => decide (y.1 = laneAgent q.val t.val)) :=
          List.mem_filter.mpr ⟨hmemTr, decide_eq_true hown⟩
        rw [htr] at hf
        have hm : (e.actor, e.event) ∈ groupEntries (laneFullGroups threads n q.val t.val) := by
          obtain ⟨g, hg, hxy⟩ := List.mem_flatMap.mp hf
          exact List.mem_flatMap.mpr ⟨g, List.take_subset j' _ hg, hxy⟩
        obtain ⟨g, hg, hxy⟩ := List.mem_flatMap.mp hm
        unfold laneFullGroups k11ExpectedGroups at hg
        by_cases act : t.val < n <;> simp only [act, ↓reduceIte, List.cons_append, List.nil_append,
          List.mem_cons, List.not_mem_nil, or_false] at hg
        all_goals rcases hg with rfl | rfl | rfl | rfl | hg
        all_goals try (rcases hg with rfl | rfl)
        all_goals simp only [List.map_cons, List.map_nil, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at hxy
        all_goals (try rcases hxy with hxy | hxy)
        all_goals obtain ⟨_, hev⟩ := hxy
        all_goals simp only [k11Signal, Occurrence.event?, Option.bind_some, hev,
          entryEmission, postEmission, take, give, w0, s1, w1, s0, Event.bump?] at hsig
        all_goals try cases hsig
        all_goals change e.event.onlyAddsTo _
        all_goals rw [hev]
        all_goals simp [entryEmission, take, w0, w1, Event.onlyAddsTo]
    | some b =>
      cases k11_classify_bump threads inv hmem hsig with
      | pre q =>
        change (preEmission q.val).event.onlyAddsTo _
        simp [preEmission, give, Event.onlyAddsTo]
      | send q t _ =>
        change (s1 q.val t.val).event.onlyAddsTo _
        simp [s1, Event.onlyAddsTo, Stream.streamCounter, Stream.mark, flag]
      | reset q t _ =>
        change (s0 q.val t.val).event.onlyAddsTo _
        simp [s0, Event.onlyAddsTo, Stream.streamCounter, Stream.mark, flag]
      | cta q t =>
        change (ctaArriveEmission q.val t.val).event.onlyAddsTo _
        simp [ctaArriveEmission, Event.onlyAddsTo, Stream.streamCounter, phase]
      | post q t =>
        change (postEmission q.val t.val).event.onlyAddsTo _
        simp [postEmission, give, Event.onlyAddsTo]

private theorem k11BarrierLaunch_preHandoff (threads : Nat) {n : Nat} {w : CellWrites} {s : DistState}
    (init : K11Initial n s) {sched f}
    (run : Run (k11BarrierLaunch threads n w) ((k11BarrierLaunch threads n w).initial s) sched f)
    (r : Fin n) (t : Fin threads) (j : Nat) (p : Addr)
    (atEntry : f.history[j]? = some (.issued (laneAgent r.val t.val) (entryEmission r.val t.val))) :
    ∃ i < j, f.history[i]? = some (.issued (preAgent r.val) (preEmission r.val)) ∧
      HB (k11BarrierLaunch threads n w) f.history p i j := by
  have inv := k11BarrierInv_run threads run
  have hready := (k11Clock_run threads init run (K11Counter.stream r Bool.false)).waits j _ _ .ge 1 _ atEntry rfl
  change 1 ≤ k11Recorded (Stream.streamCounter r.val Bool.false) (f.history.take j) at hready
  obtain ⟨i, ilt, x, b, atI, hsig, hctr⟩ :=
    k11Recorded_prior_bump (Nat.ne_of_gt hready)
  cases k11_classify_bump threads inv (List.mem_of_getElem? atI) hsig with
  | pre q =>
    have hqr : q = r := Fin.ext (by simpa [Stream.streamCounter, Stream.mark] using hctr)
    subst hqr
    refine ⟨i, ilt, atI, ?_⟩
    exact Stream.streamEdge (a := preAgent q.val) (b := laneAgent q.val t.val) (n := 1)
      ilt rfl atI atEntry (k11_streamOnlyAdds threads inv q Bool.false j)
  | send _ _ _ | reset _ _ _ | cta _ _ | post _ _ =>
    simp [Stream.streamCounter, Stream.mark, flag, phase] at hctr

private theorem k11BarrierLaunch_flagHandoff (threads : Nat) {n : Nat} (fits : n ≤ threads) {w : CellWrites} {s : DistState}
    (init : K11Initial n s) {sched f}
    (run : Run (k11BarrierLaunch threads n w) ((k11BarrierLaunch threads n w).initial s) sched f)
    (src dst : Fin n) (acq reset : Nat)
    (atAcq : f.history[acq]? = some (.issued (laneAgent dst.val src.val) (w1 dst.val src.val)))
    (atReset : f.history[reset]? = some (.issued (laneAgent dst.val src.val) (s0 dst.val src.val)))
    (after : acq < reset) :
    ∃ rel, f.history[rel]? = some (.issued (laneAgent src.val dst.val) (s1 src.val dst.val)) ∧
      WordRound f.history (flag dst.val src.val) (laneAgent src.val dst.val) (laneAgent dst.val src.val)
        rel acq reset := by
  have inv := k11BarrierInv_run threads run
  let srcL : Fin threads := ⟨src.val, src.isLt.trans_le fits⟩
  let dstL : Fin threads := ⟨dst.val, dst.isLt.trans_le fits⟩
  have huniqReset : ∀ {k}, f.history[k]? = some (.issued (laneAgent dst.val srcL.val) (s0 dst.val srcL.val)) →
      k = reset := by
    intro k hk
    have p1 : issuedIdx f.history (laneAgent dst.val srcL.val) k = 4 :=
      lane_issuedIdx_active threads inv dst srcL src.isLt hk
    have p2 : issuedIdx f.history (laneAgent dst.val srcL.val) reset = 4 :=
      lane_issuedIdx_active threads inv dst srcL src.isLt atReset
    exact eq_of_issuedIdx_eq hk atReset rfl rfl (p1.trans p2.symm)
  have hready := (k11Clock_run threads init run (K11Counter.flag dst src)).waits acq _ _ .eq 1 _ atAcq rfl
  change k11Recorded (.word (flag dst.val src.val)) (f.history.take acq) = 1 at hready
  obtain ⟨rel, hrel_lt, x, b, atRel, hsig, hctr⟩ :=
    k11Recorded_prior_bump (by rw [hready]; decide)
  cases k11_classify_bump threads inv (List.mem_of_getElem? atRel) hsig with
  | send q t act =>
    obtain ⟨h1, h2⟩ := flag_inj' (Counter.word.inj hctr)
    have hq : q = src := Fin.ext h2
    have ht : t = dstL := Fin.ext h1
    subst hq; subst ht
    refine ⟨rel, atRel, by rw [atRel]; rfl, by rw [atAcq]; rfl, by rw [atReset]; rfl, hrel_lt, after, ?_⟩
    intro k z atK kd md hacc hwr
    obtain ⟨b', hsig', hctr'⟩ := k11_write_is_bump threads inv (List.mem_of_getElem? atK) hacc hwr
    cases k11_classify_bump threads inv (List.mem_of_getElem? atK) hsig' with
    | send q' t' act' =>
      obtain ⟨e1, e2⟩ := flag_inj' (Counter.word.inj hctr')
      have hq' : q' = q := Fin.ext e2
      have ht' : t' = dstL := Fin.ext e1
      subst hq'; subst ht'
      have p1 : issuedIdx f.history (laneAgent q'.val dstL.val) k = 2 :=
        lane_issuedIdx_active threads inv q' dstL dst.isLt atK
      have p2 : issuedIdx f.history (laneAgent q'.val dstL.val) rel = 2 :=
        lane_issuedIdx_active threads inv q' dstL dst.isLt atRel
      exact .inl (eq_of_issuedIdx_eq atK atRel rfl rfl (p1.trans p2.symm))
    | reset q' t' act' =>
      obtain ⟨e1, e2⟩ := flag_inj' (Counter.word.inj hctr')
      have hq' : q' = dst := Fin.ext e1
      have ht' : t' = srcL := Fin.ext e2
      subst hq'; subst ht'
      exact .inr (huniqReset atK)
    | pre _ | cta _ _ | post _ _ => simp [Stream.streamCounter, Stream.mark, flag, phase] at hctr'
  | reset q t act =>
    obtain ⟨h1, h2⟩ := flag_inj' (Counter.word.inj hctr)
    have hq : q = dst := Fin.ext h1
    have ht : t = srcL := Fin.ext h2
    subst hq; subst ht
    have := huniqReset atRel; omega
  | pre _ | cta _ _ | post _ _ => simp [Stream.streamCounter, Stream.mark, flag, phase] at hctr

private theorem k11_phaseHit_classify (threads : Nat) {n : Nat} {c : Config (K11BarrierState threads n)}
    (inv : K11BarrierInv threads n c) (r : Fin n) {x : Occurrence} (hx : x ∈ c.history)
    (hh : isPhaseHit r.val x = Bool.true) :
    ∃ t : Fin threads, x = .issued (laneAgent r.val t.val) (ctaArriveEmission r.val t.val) := by
  unfold isPhaseHit at hh
  cases hsig : k11Signal x with
  | none => simp [hsig] at hh
  | some b =>
    simp only [hsig, Option.any_some, decide_eq_true_eq] at hh
    cases k11_classify_bump threads inv hx hsig with
    | cta q t =>
      have hqr : q = r := Fin.ext (by simpa [phase] using hh)
      subst hqr; exact ⟨t, rfl⟩
    | pre _ | send _ _ _ | reset _ _ _ | post _ _ =>
      simp [phase, Stream.streamCounter] at hh

private theorem k11_phaseHits_nodup (threads : Nat) {n : Nat} {c : Config (K11BarrierState threads n)}
    (inv : K11BarrierInv threads n c) (r : Fin n) :
    (c.history.filter (isPhaseHit r.val)).Nodup := by
  classical
  rw [List.nodup_iff_count_le_one]
  intro x
  by_cases hmem : x ∈ c.history.filter (isPhaseHit r.val)
  · obtain ⟨hx, hh⟩ := List.mem_filter.mp hmem
    obtain ⟨t, rfl⟩ := k11_phaseHit_classify threads inv r hx hh
    -- Any two indices with `ctaArriveEmission r t` are equal!
    have huniq : ∀ (i j : Nat),
        c.history[i]? = some (Occurrence.issued (laneAgent r.val t.val) (ctaArriveEmission r.val t.val)) →
        c.history[j]? = some (Occurrence.issued (laneAgent r.val t.val) (ctaArriveEmission r.val t.val)) → i = j := by
      intro i j hi hj
      by_cases act : t.val < n
      · have p1 : issuedIdx c.history (laneAgent r.val t.val) i = 5 := lane_issuedIdx_active threads inv r t act hi
        have p2 : issuedIdx c.history (laneAgent r.val t.val) j = 5 := lane_issuedIdx_active threads inv r t act hj
        exact eq_of_issuedIdx_eq hi hj rfl rfl (p1.trans p2.symm)
      · have p1 : issuedIdx c.history (laneAgent r.val t.val) i = 1 := lane_issuedIdx_inactive threads inv r t act hi
        have p2 : issuedIdx c.history (laneAgent r.val t.val) j = 1 := lane_issuedIdx_inactive threads inv r t act hj
        exact eq_of_issuedIdx_eq hi hj rfl rfl (p1.trans p2.symm)
    have hcle : c.history.count (Occurrence.issued (laneAgent r.val t.val) (ctaArriveEmission r.val t.val)) ≤ 1 := by
      by_contra hgt
      have h2 : 2 ≤ c.history.count (Occurrence.issued (laneAgent r.val t.val) (ctaArriveEmission r.val t.val)) := by omega
      have hfilt : 2 ≤ (c.history.filter (fun y => decide (y = Occurrence.issued (laneAgent r.val t.val) (ctaArriveEmission r.val t.val)))).length := by
        simpa [List.count_eq_countP, List.countP_eq_length_filter, BEq.beq] using h2
      have : ∃ (i j : Nat), i < j ∧
          c.history[i]? = some (Occurrence.issued (laneAgent r.val t.val) (ctaArriveEmission r.val t.val)) ∧
          c.history[j]? = some (Occurrence.issued (laneAgent r.val t.val) (ctaArriveEmission r.val t.val)) := by
        clear huniq h2 hmem hx hh
        generalize hhist : c.history = hist at hfilt ⊢
        clear hhist
        induction hist with
        | nil => simp at hfilt
        | cons a rest ih =>
          by_cases ha : a = Occurrence.issued (laneAgent r.val t.val) (ctaArriveEmission r.val t.val)
          · subst ha
            simp only [List.filter_cons, decide_true, ↓reduceIte, List.length_cons] at hfilt
            have hpos : 0 < (rest.filter (fun y => decide (y = Occurrence.issued (laneAgent r.val t.val) (ctaArriveEmission r.val t.val)))).length := by omega
            obtain ⟨y, hy⟩ := List.exists_mem_of_length_pos hpos
            obtain ⟨hyrest, hyeq⟩ := List.mem_filter.mp hy
            obtain ⟨k, hk⟩ := List.getElem_of_mem hyrest
            exact ⟨0, k + 1, by omega, rfl, by
              simp [List.getElem?_eq_getElem hk.1, hk.2, of_decide_eq_true hyeq]⟩
          · simp only [List.filter_cons, ha, decide_false, Bool.false_eq_true, ↓reduceIte] at hfilt
            obtain ⟨i, j, hij, hi, hj⟩ := ih hfilt
            exact ⟨i + 1, j + 1, by omega, hi, hj⟩
      obtain ⟨i, j, hij, hi, hj⟩ := this
      have := huniq i j hi hj; omega
    have hsub : (c.history.filter (isPhaseHit r.val)).count
        (.issued (laneAgent r.val t.val) (ctaArriveEmission r.val t.val)) ≤
        c.history.count (.issued (laneAgent r.val t.val) (ctaArriveEmission r.val t.val)) :=
      List.Sublist.count_le _ (List.filter_sublist)
    exact hsub.trans hcle
  · simp [List.count_eq_zero_of_not_mem hmem]

private theorem k11Recorded_phase_eq_hits (threads : Nat) {n : Nat} {c : Config (K11BarrierState threads n)}
    (inv : K11BarrierInv threads n c) (r : Fin n) {h : History} (hsub : h ⊆ c.history) :
    k11Recorded (phase r.val) h = (h.filter (isPhaseHit r.val)).length := by
  induction h using List.reverseRecOn with
  | nil => rfl
  | append_singleton h x ih =>
    have hx := hsub (List.mem_append_right _ (List.mem_singleton_self x))
    have old := ih (fun _ hh => hsub (List.mem_append_left _ hh))
    by_cases hh : isPhaseHit r.val x = Bool.true
    · obtain ⟨t, rfl⟩ := k11_phaseHit_classify threads inv r hx hh
      simp only [List.filter_append, List.length_append, List.filter_cons, hh, ↓reduceIte,
        List.filter_nil, List.length_cons, List.length_nil]
      dsimp only [ctaArriveEmission]
      rw [k11Recorded_snoc_bump]
      simp [SignalOp.apply, old]
    · have hh' : isPhaseHit r.val x = Bool.false := Bool.eq_false_iff.mpr hh
      have hno : k11Recorded (phase r.val) (h ++ [x]) = k11Recorded (phase r.val) h := by
        cases he : x.event? with
        | none => simp [k11Recorded, he]
        | some ae =>
          cases hb : ae.2.bump? with
          | none => simp [k11Recorded, Counter.value, he, hb]
          | some b =>
            have hdiff : b.counter ≠ phase r.val := by
              intro hEq; apply hh
              simp [isPhaseHit, k11Signal, he, hb, hEq]
            simp [k11Recorded, Counter.value, he, hb, hdiff]
      rw [hno, old, List.filter_append]
      simp [hh']

private theorem k11BarrierLaunch_ctaRound (threads : Nat) {n : Nat} {w : CellWrites} {s : DistState}
    (init : K11Initial n s) {sched f}
    (run : Run (k11BarrierLaunch threads n w) ((k11BarrierLaunch threads n w).initial s) sched f)
    (r : Fin n) (t₁ t₂ : Fin threads) (exit : Nat) (p : Addr)
    (atExit : f.history[exit]? = some (.issued (laneAgent r.val t₂.val) (ctaExitEmission threads r.val t₂.val))) :
    ∃ arrive, f.history[arrive]? = some (.issued (laneAgent r.val t₁.val) (ctaArriveEmission r.val t₁.val)) ∧
      RoundEdge (k11BarrierLaunch threads n w) f.history p arrive exit := by
  have inv := k11BarrierInv_run threads run
  have hready := (k11Clock_run threads init run (K11Counter.phase r)).waits exit _ _ .ge threads _ atExit rfl
  change threads ≤ k11Recorded (phase r.val) (f.history.take exit) at hready
  rw [k11Recorded_phase_eq_hits threads inv r (List.take_subset _ _)] at hready
  let entries := (f.history.take exit).filter (isPhaseHit r.val)
  let table := (List.finRange threads).map (fun t : Fin threads =>
    Occurrence.issued (laneAgent r.val t.val) (ctaArriveEmission r.val t.val))
  have hsub : List.Subperm entries table := by
    apply List.Nodup.subperm
    · exact (k11_phaseHits_nodup threads inv r).sublist ((List.take_prefix exit f.history).filter _).sublist
    · intro x hx
      obtain ⟨hx, hh⟩ := List.mem_filter.mp hx
      obtain ⟨u, rfl⟩ := k11_phaseHit_classify threads inv r (List.mem_of_mem_take hx) hh
      exact List.mem_map.mpr ⟨u, List.mem_finRange _, rfl⟩
  have hperm := hsub.perm_of_length_le (by simpa [table, entries] using hready)
  have hmem_of : ∀ u : Fin threads, ∃ i < exit,
      f.history[i]? = some (.issued (laneAgent r.val u.val) (ctaArriveEmission r.val u.val)) := by
    intro u
    have hmem := hperm.symm.subset
      (List.mem_map.mpr ⟨u, List.mem_finRange _, rfl⟩ :
        Occurrence.issued (laneAgent r.val u.val) (ctaArriveEmission r.val u.val) ∈ table)
    obtain ⟨i, hi⟩ := List.getElem_of_mem (List.mem_filter.mp hmem).1
    have hlt : i < exit := by have := hi.1; simp only [List.length_take] at this; omega
    have hget : f.history[i]? = some (Occurrence.issued (laneAgent r.val u.val) (ctaArriveEmission r.val u.val)) := by
      have h1 : (f.history.take exit)[i]? =
          some (Occurrence.issued (laneAgent r.val u.val) (ctaArriveEmission r.val u.val)) := by
        rw [List.getElem?_eq_getElem hi.1, hi.2]
      rwa [List.getElem?_take_of_lt hlt] at h1
    exact ⟨i, hlt, hget⟩
  obtain ⟨arrive, harr_lt, atArrive⟩ := hmem_of t₁
  refine ⟨arrive, atArrive, phase r.val, laneAgent r.val t₁.val, laneAgent r.val t₂.val,
    .atomic .cta .release, .atomic .cta .acquire, k11CtaRoster threads r.val, 1,
    trivial, by simp [k11BarrierLaunch, phase, r.isLt], k11CtaRoster_nodup threads r.val,
    k11CtaRoster_mem threads (r := r.val) (t := t₁), k11CtaRoster_mem threads (r := r.val) (t := t₂), rfl, Nat.zero_lt_one, harr_lt,
    by rw [atArrive]; rfl, by rw [atExit]; simp [ctaExitEmission, k11CtaRoster_length threads, Occurrence.event?],
    ?_, ?_, ?_⟩
  · intro x hx ae hae b hb hctr
    have hae' : x.event? = some ae := Option.mem_def.mp hae
    have hb' : ae.2.bump? = some b := Option.mem_def.mp hb
    have hsig : k11Signal x = some b := by simp [k11Signal, hae', hb']
    cases k11_classify_bump threads inv (List.mem_of_mem_take hx) hsig with
    | cta q u =>
      have hqr : q = r := Fin.ext (by simpa [phase] using hctr)
      subst hqr
      simp only [Occurrence.event?, Option.some.injEq] at hae'; subst hae'
      exact ⟨k11CtaRoster_mem threads, rfl⟩
    | pre _ | send _ _ _ | reset _ _ _ | post _ _ => simp [phase, Stream.streamCounter] at hctr
  · constructor
    · dsimp only
      have htake : f.history.take (arrive + 1) =
          f.history.take arrive ++ [.issued (laneAgent r.val t₁.val) (ctaArriveEmission r.val t₁.val)] := by
        rw [List.take_add_one, atArrive]; rfl
      rw [htake, countP_filterMap_append]
      have hzero : ((f.history.take arrive).filterMap Occurrence.event?).countP
          (fun ae => decide (ae.1 = laneAgent r.val t₁.val ∧
            ae.2.bump? = some ⟨phase r.val, .add, 1, .atomic .cta .release⟩)) = 0 := by
        rw [List.countP_eq_zero]
        intro ae hae
        obtain ⟨o, ho, heo⟩ := List.mem_filterMap.mp hae
        intro hdec
        obtain ⟨h1, h2⟩ := of_decide_eq_true hdec
        have hsig : k11Signal o = some ⟨phase r.val, .add, 1, .atomic .cta .release⟩ := by
          simp [k11Signal, heo, h2]
        have hcls := k11_classify_bump threads inv (List.mem_of_mem_take ho) hsig
        generalize hb0 : ({ counter := phase r.val, op := .add, amount := 1, mode := .atomic .cta .release } : Bump) = b₀ at hcls
        cases hcls with
        | cta q u =>
          obtain ⟨i, hi⟩ := List.getElem_of_mem ho
          have hlt : i < arrive := by have := hi.1; simp only [List.length_take] at this; omega
          have hget : f.history[i]? = some (Occurrence.issued (laneAgent q.val u.val) (ctaArriveEmission q.val u.val)) := by
            have h' : (f.history.take arrive)[i]? =
                some (Occurrence.issued (laneAgent q.val u.val) (ctaArriveEmission q.val u.val)) := by
              rw [List.getElem?_eq_getElem hi.1, hi.2]
            rwa [List.getElem?_take_of_lt hlt] at h'
          simp only [Occurrence.event?, Option.some.injEq] at heo
          rw [← heo] at h1
          obtain ⟨hq, hu⟩ := laneAgent_inj h1
          have hqr : q = r := Fin.ext hq
          have hut : u = t₁ := Fin.ext hu
          subst hqr; subst hut
          by_cases act : u.val < n
          · have p1 : issuedIdx f.history (laneAgent q.val u.val) i = 5 := lane_issuedIdx_active threads inv q u act hget
            have p2 : issuedIdx f.history (laneAgent q.val u.val) arrive = 5 := lane_issuedIdx_active threads inv q u act atArrive
            have := eq_of_issuedIdx_eq hget atArrive rfl rfl (p1.trans p2.symm); omega
          · have p1 : issuedIdx f.history (laneAgent q.val u.val) i = 1 := lane_issuedIdx_inactive threads inv q u act hget
            have p2 : issuedIdx f.history (laneAgent q.val u.val) arrive = 1 := lane_issuedIdx_inactive threads inv q u act atArrive
            have := eq_of_issuedIdx_eq hget atArrive rfl rfl (p1.trans p2.symm); omega
        | pre _ | send _ _ _ | reset _ _ _ | post _ _ => simp [phase, Stream.streamCounter] at hb0
      rw [hzero]
      simp [ctaArriveEmission, Occurrence.event?, Event.bump?]
    · intro who hwho
      unfold k11CtaRoster at hwho
      obtain ⟨u, hu, rfl⟩ := List.mem_map.mp hwho
      have hu' : u < threads := List.mem_range.mp hu
      obtain ⟨i, ilt, atI⟩ := hmem_of ⟨u, hu'⟩
      have hmemTake : Occurrence.issued (laneAgent r.val u) (ctaArriveEmission r.val u) ∈ f.history.take exit := by
        have h1 : (f.history.take exit)[i]? =
            some (Occurrence.issued (laneAgent r.val u) (ctaArriveEmission r.val u)) := by
          rw [List.getElem?_take_of_lt ilt]; exact atI
        exact List.mem_of_getElem? h1
      have hmemEv : (laneAgent r.val u, (ctaArriveEmission r.val u).event) ∈ (f.history.take exit).filterMap Occurrence.event? :=
        List.mem_filterMap.mpr ⟨_, hmemTake, rfl⟩
      exact List.countP_pos_iff.mpr ⟨_, hmemEv, by simp [ctaArriveEmission, Event.bump?]⟩
  · simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, laneAgent, Stream.lane, Agent.cta?]

private theorem k11_po (threads : Nat) {n : Nat} {w : CellWrites} {h : History} {p : Addr} {i j : Nat}
    {a : Agent} {e₁ e₂ : Emission} (hi : h[i]? = some (.issued a e₁))
    (hj : h[j]? = some (.issued a e₂)) (hlt : i < j) :
    HB (k11BarrierLaunch threads n w) h p i j :=
  .single ⟨_, _, hi, hj, hlt, .inl ⟨a, rfl, rfl⟩⟩

/-- **Happens-before across K11 (`HB`)**: on every reachable run of `k11BarrierLaunch threads n w`
from `K11Initial n s` (with `n ≤ threads`), for every pair of ranks `r₁ r₂ : Fin n`, every lane
`t₂ : Fin threads` (active or inactive), and every cell `p : Addr`, rank `r₁`'s pre-K11 event
happens-before rank `r₂` lane `t₂`'s post-K11 event. -/
theorem k11BarrierLaunch_hb (threads : Nat) (n : Nat) (fits : n ≤ threads) (w : CellWrites) {s : DistState}
    (init : K11Initial n s) {sched f}
    (run : Run (k11BarrierLaunch threads n w) ((k11BarrierLaunch threads n w).initial s) sched f)
    (r₁ r₂ : Fin n) (t₂ : Fin threads) (p : Addr) {j : Nat}
    (atPost : f.history[j]? = some (.issued (laneAgent r₂.val t₂.val) (postEmission r₂.val t₂.val))) :
    ∃ i, f.history[i]? = some (.issued (preAgent r₁.val) (preEmission r₁.val)) ∧
      HB (k11BarrierLaunch threads n w) f.history p i j := by
  have inv := k11BarrierInv_run threads run
  let r₁L : Fin threads := ⟨r₁.val, r₁.isLt.trans_le fits⟩
  let r₂L : Fin threads := ⟨r₂.val, r₂.isLt.trans_le fits⟩
  -- 1. Exit wait precedes postEmission on lane (r₂, t₂)
  obtain ⟨exit, hexit_lt, atExit⟩ :
      ∃ exit < j, f.history[exit]? = some (.issued (laneAgent r₂.val t₂.val) (ctaExitEmission threads r₂.val t₂.val)) := by
    by_cases act : t₂.val < n
    · have hpostPos : issuedIdx f.history (laneAgent r₂.val t₂.val) j = 7 :=
        lane_issuedIdx_active threads inv r₂ t₂ act atPost
      obtain ⟨exit, hlt, atE, _⟩ := lane_earlier_issued threads inv r₂ t₂ atPost (k := 6)
        (e₁ := ctaExitEmission threads r₂.val t₂.val) rfl rfl
        (by simp [laneFullGroups, k11ExpectedGroups, act, groupEntries, ctaExitEmission])
        (by omega)
      exact ⟨exit, hlt, atE⟩
    · have hpostPos : issuedIdx f.history (laneAgent r₂.val t₂.val) j = 3 :=
        lane_issuedIdx_inactive threads inv r₂ t₂ act atPost
      obtain ⟨exit, hlt, atE, _⟩ := lane_earlier_issued threads inv r₂ t₂ atPost (k := 2)
        (e₁ := ctaExitEmission threads r₂.val t₂.val) rfl rfl
        (by simp [laneFullGroups, k11ExpectedGroups, act, groupEntries, ctaExitEmission])
        (by omega)
      exact ⟨exit, hlt, atE⟩
  -- 2. CTA round orders active lane (r₂, r₁)'s arrival before lane (r₂, t₂)'s exit
  obtain ⟨arrive, atArrive, hcta⟩ := k11BarrierLaunch_ctaRound threads init run r₂ r₁L t₂ exit p atExit
  have harrPos : issuedIdx f.history (laneAgent r₂.val r₁L.val) arrive = 5 :=
    lane_issuedIdx_active threads inv r₂ r₁L r₁.isLt atArrive
  -- 3. Acquire CAS (w1) and reset CAS (s0) precede arrival on lane (r₂, r₁)
  obtain ⟨acq, hacq_lt, atAcq, hacqPos⟩ := lane_earlier_issued threads inv r₂ r₁L atArrive (k := 3)
    (e₁ := w1 r₂.val r₁.val) rfl rfl
    (by simp [laneFullGroups, k11ExpectedGroups, r₁L, r₁.isLt, groupEntries, w1,
      VeriTile.Tests.E2ReadsFromDetermined.thr, laneAgent, Stream.lane])
    (by omega)
  obtain ⟨reset, _, atReset, hresetPos⟩ := lane_earlier_issued threads inv r₂ r₁L atArrive (k := 4)
    (e₁ := s0 r₂.val r₁.val) rfl rfl
    (by simp [laneFullGroups, k11ExpectedGroups, r₁L, r₁.isLt, groupEntries, s0,
      VeriTile.Tests.E2ReadsFromDetermined.thr, laneAgent, Stream.lane])
    (by omega)
  have hacq_reset : acq < reset :=
    lt_of_issuedIdx_lt atAcq atReset rfl rfl (by omega)
  -- 4. Flag CAS handoff from lane (r₁, r₂) to lane (r₂, r₁)
  obtain ⟨rel, atRel, hround⟩ := k11BarrierLaunch_flagHandoff threads fits init run r₁ r₂ acq reset atAcq atReset hacq_reset
  have hrelPos : issuedIdx f.history (laneAgent r₁.val r₂L.val) rel = 2 :=
    lane_issuedIdx_active threads inv r₁ r₂L r₂.isLt atRel
  -- 5. Stream entry precedes release CAS on lane (r₁, r₂)
  obtain ⟨entry, hentry_lt, atEntry, _⟩ := lane_earlier_issued threads inv r₁ r₂L atRel (k := 0)
    (e₁ := entryEmission r₁.val r₂.val) rfl rfl
    (by simp [laneFullGroups, k11ExpectedGroups, r₂L, r₂.isLt, groupEntries, entryEmission, take])
    (by omega)
  -- 6. Pre-K11 stream handoff on rank r₁
  obtain ⟨i, _, atPre, hpreHB⟩ := k11BarrierLaunch_preHandoff threads init run r₁ r₂L entry p atEntry
  -- 7. Compose all edges via WordRound.via_cta
  exact ⟨i, atPre,
    hround.via_cta (k11BarrierLaunch threads n w)
      (hpreHB.trans (k11_po threads atEntry atRel hentry_lt))
      (k11_po threads atAcq atArrive hacq_lt)
      hcta
      (k11_po threads atExit atPost hexit_lt)⟩

/-- **Every flag returns to `0` on every complete run** of `k11BarrierLaunch threads n w`
(one round from zeroed flags, `n ≤ threads`). -/
theorem k11BarrierLaunch_flags_zero (threads : Nat) (n : Nat) (fits : n ≤ threads) (w : CellWrites) {s : DistState}
    (init : K11Initial n s) {sched f}
    (run : Run (k11BarrierLaunch threads n w) ((k11BarrierLaunch threads n w).initial s) sched f)
    (done : Complete f) (r t : Fin n) :
    (f.mem.cell (flag r.val t.val)).readAs .nat = some 0 := by
  have inv := k11BarrierInv_run threads run
  have hclk := (k11Clock_run threads init run (K11Counter.flag r t)).now
  change (f.mem.cell (flag r.val t.val)).readAs .nat = some (k11Recorded (.word (flag r.val t.val)) f.history) at hclk
  rw [hclk]
  congr 1
  let tL : Fin threads := ⟨t.val, t.isLt.trans_le fits⟩
  obtain ⟨acq, atAcq, hacqPos⟩ := lane_complete_issued threads inv done r tL (k := 3)
    (e := w1 r.val t.val) rfl rfl
    (by simp [laneFullGroups, k11ExpectedGroups, tL, t.isLt, groupEntries, w1,
      VeriTile.Tests.E2ReadsFromDetermined.thr, laneAgent, Stream.lane])
  obtain ⟨reset, atReset, hresetPos⟩ := lane_complete_issued threads inv done r tL (k := 4)
    (e := s0 r.val t.val) rfl rfl
    (by simp [laneFullGroups, k11ExpectedGroups, tL, t.isLt, groupEntries, s0,
      VeriTile.Tests.E2ReadsFromDetermined.thr, laneAgent, Stream.lane])
  have hacq_reset : acq < reset := lt_of_issuedIdx_lt atAcq atReset rfl rfl (by omega)
  obtain ⟨rel, atRel, hround⟩ :=
    k11BarrierLaunch_flagHandoff threads fits init run t r acq reset atAcq atReset hacq_reset
  have hreset_lt : reset < f.history.length := (List.getElem?_eq_some_iff.mp atReset).1
  have hsplit : f.history =
      (f.history.take reset ++ [.issued (laneAgent r.val t.val) (s0 r.val t.val)]) ++
        f.history.drop (reset + 1) := by
    conv_lhs => rw [← List.take_append_drop (reset + 1) f.history, List.take_add_one, atReset]
    rfl
  -- Show no bump after `reset` targets `flag r t`, and `s0 r t` sets it to 0
  have hdrop_no : ∀ x ∈ f.history.drop (reset + 1), ∀ b, k11Signal x = some b →
      b.counter ≠ .word (flag r.val t.val) := by
    intro x hx b hsig hctr
    obtain ⟨k, hk⟩ := List.getElem_of_mem hx
    have hidx : reset + 1 + k < f.history.length := by
      have := hk.1; simp only [List.length_drop] at this; omega
    have hget : f.history[reset + 1 + k]? = some x := by
      have h1 : (f.history.drop (reset + 1))[k]? = some x := by rw [List.getElem?_eq_getElem hk.1, hk.2]
      rwa [List.getElem?_drop] at h1
    -- Any bump on `.word (flag r t)` is a write access on `flag r t`, so by `hround.writers` its index is `rel` or `reset`
    have hwr_acc : ∃ kd md, x.access (flag r.val t.val) kd md ∧ kd.writes = Bool.true := by
      cases k11_classify_bump threads inv (List.mem_of_getElem? hget) hsig with
      | send q u _ =>
        obtain ⟨e1, e2⟩ := flag_inj' (Counter.word.inj hctr)
        exact ⟨.store, .atomic .sys .release,
          by simp [Occurrence.access, s1, Event.accesses, Bump.accesses, SignalOp.kind,
            VeriTile.Tests.E2ReadsFromDetermined.sysM, e1, e2], rfl⟩
      | reset q u _ =>
        obtain ⟨e1, e2⟩ := flag_inj' (Counter.word.inj hctr)
        exact ⟨.store, .atomic .sys .relaxed,
          by simp [Occurrence.access, s0, Event.accesses, Bump.accesses, SignalOp.kind,
            VeriTile.Tests.E2ReadsFromDetermined.sysM, e1, e2], rfl⟩
      | pre _ | cta _ _ | post _ _ => simp [Stream.streamCounter, Stream.mark, flag, phase] at hctr
    obtain ⟨kd, md, hacc, hwr⟩ := hwr_acc
    rcases hround.writers (reset + 1 + k) x hget kd md hacc hwr with hEq | hEq
    · have := hround.releaseBefore; have := hround.resetAfter; omega
    · omega
  have hfold_drop : ∀ (pre suf : History),
      (∀ x ∈ suf, ∀ b, k11Signal x = some b → b.counter ≠ .word (flag r.val t.val)) →
      k11Recorded (.word (flag r.val t.val)) (pre ++ suf) = k11Recorded (.word (flag r.val t.val)) pre := by
    intro pre suf hsuf
    induction suf using List.reverseRecOn with
    | nil => simp
    | append_singleton suf x ih =>
      rw [← List.append_assoc]
      have old := ih (fun y hy => hsuf y (List.mem_append_left _ hy))
      cases he : x.event? with
      | none => simpa [k11Recorded, he] using old
      | some ae =>
        cases hb : ae.2.bump? with
        | none => simpa [k11Recorded, Counter.value, he, hb] using old
        | some b =>
          have hdiff := hsuf x (by simp) b (by simp [k11Signal, he, hb])
          simpa [k11Recorded, Counter.value, he, hb, hdiff] using old
  rw [hsplit, hfold_drop _ _ hdrop_no]
  simp [s0, k11Recorded_snoc_bump, SignalOp.apply]

#axiomsClean laneFull_active_tags
#print_trust_assumptions laneFull_active_tags
#axiomsClean laneFull_inactive_tags
#print_trust_assumptions laneFull_inactive_tags
#axiomsClean lane_issuedIdx_active
#print_trust_assumptions lane_issuedIdx_active
#axiomsClean lane_issuedIdx_inactive
#print_trust_assumptions lane_issuedIdx_inactive
#axiomsClean k11_issued_of_event
#print_trust_assumptions k11_issued_of_event
#axiomsClean lane_earlier_issued
#print_trust_assumptions lane_earlier_issued
#axiomsClean lane_complete_issued
#print_trust_assumptions lane_complete_issued
#axiomsClean k11_classify_bump
#print_trust_assumptions k11_classify_bump
#axiomsClean k11_write_is_bump
#print_trust_assumptions k11_write_is_bump
#axiomsClean k11_streamOnlyAdds
#print_trust_assumptions k11_streamOnlyAdds
#axiomsClean k11BarrierLaunch_preHandoff
#print_trust_assumptions k11BarrierLaunch_preHandoff
#axiomsClean k11BarrierLaunch_flagHandoff
#print_trust_assumptions k11BarrierLaunch_flagHandoff
#axiomsClean k11_phaseHit_classify
#print_trust_assumptions k11_phaseHit_classify
#axiomsClean k11_phaseHits_nodup
#print_trust_assumptions k11_phaseHits_nodup
#axiomsClean k11Recorded_phase_eq_hits
#print_trust_assumptions k11Recorded_phase_eq_hits
#axiomsClean k11BarrierLaunch_ctaRound
#print_trust_assumptions k11BarrierLaunch_ctaRound
#axiomsClean k11_po
#print_trust_assumptions k11_po
#axiomsClean k11BarrierLaunch_hb
#print_trust_assumptions k11BarrierLaunch_hb
#axiomsClean k11BarrierLaunch_flags_zero
#print_trust_assumptions k11BarrierLaunch_flags_zero

end VeriTile.Bench.T05.Symbolic
