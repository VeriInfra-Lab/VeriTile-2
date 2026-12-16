import bench.dist.tutorials.T05.Proofs.K11StepBound

/-! #1786. K11 progress from every reachable cut of one round. -/

namespace VeriTile.Bench.T05.BarrierSpec
open VeriTile.Dist
open VeriTile.Tests.E2ReadsFromDetermined (flag w0 s1 w1 s0)
open VeriTile.Tests.T05Pilot
open VeriTile.Tests.T05Pilot.Whole (phase take give)
open private K11BarrierInv K11BarrierInv.preInv K11BarrierInv.laneInv K11BarrierInv.live
  K11BarrierInv.pending k11BarrierInv_run k11BarrierInv_quiet k11_ready_segment_runs
  k11Recorded k11Recorded_phase_eq_hits k11Signal k11_classify_bump K11WriteClass
  k11_issued_of_event emission_eq_of_fields flag_inj' isPhaseHit laneAgent_inj
  laneGroup_sync laneFullGroups_getElem_zero laneFullGroups_getElem_one_active
  laneFullGroups_getElem_two_active laneFullGroups_getElem_ctaArrive laneFullGroups_getElem_ctaExit
  laneFullGroups_getElem_post K11Counter.stream K11Counter.flag K11Counter.phase
  groupEntries K11Counter K11Clock K11Clock.now k11Tracked k11Clock_run
  fireGroup_single_bump fireGroup_single_wait fireGroup_cas_pair
  from bench.dist.tutorials.T05.Proofs.BarrierSpec

variable {n : Nat} {w : CellWrites} {c : Config (K11BarrierState n)}

/-- A counter property which holds after every update holds once the first
update is present, even in a history interleaving arbitrary other actions. -/
private theorem recorded_after (ctr : Counter) (P : Nat → Prop)
    (updates : ∀ x ∈ c.history, ∀ b, k11Signal x = some b → b.counter = ctr →
      ∀ v, P (b.op.apply v b.amount))
    (start : P 0 ∨ ∃ x ∈ c.history, ∃ b, k11Signal x = some b ∧ b.counter = ctr) :
    P (k11Recorded ctr c.history) := by
  generalize c.history = h at *
  induction h using List.reverseRecOn with
  | nil =>
    simpa only [List.not_mem_nil, false_and, exists_false, or_false] using start
  | append_singleton h x ih =>
    by_cases hit : ∃ b, k11Signal x = some b ∧ b.counter = ctr
    · obtain ⟨b, hb, eq⟩ := hit
      have hu := updates x (by simp) b hb eq (k11Recorded ctr h)
      cases he : x.event? with
      | none => simp [k11Signal, he] at hb
      | some ae =>
        simp only [k11Signal, he, Option.bind_some] at hb
        simpa [k11Recorded, Counter.value, he, hb, eq] using hu
    · have old := ih (fun y hy => updates y (List.mem_append_left _ hy)) (by
        rcases start with p | ⟨y, hy, bump⟩
        · exact .inl p
        rcases List.mem_append.mp hy with hmem | last
        · exact .inr ⟨y, hmem, bump⟩
        · exact (hit (List.mem_singleton.mp last ▸ bump)).elim)
      cases he : x.event? with
      | none => simpa [k11Recorded, he] using old
      | some ae =>
        cases hb : ae.2.bump? with
        | none => simpa [k11Recorded, Counter.value, he, hb] using old
        | some b =>
          have diff : b.counter ≠ ctr := fun h => hit ⟨b, by simp [k11Signal, he, hb], h⟩
          simpa [k11Recorded, Counter.value, he, hb, diff] using old

private theorem stream_open (inv : K11BarrierInv n c) (r : Nat)
    (pre : .issued (preAgent r) (preEmission r) ∈ c.history) :
    1 ≤ k11Recorded (Stream.streamCounter r Bool.false) c.history := by
  refine recorded_after (c := c) _ (1 ≤ ·) ?_ (.inr ⟨_, pre,
    ⟨_, .add, 1, .atomic .gpu .release⟩, rfl, rfl⟩)
  intro x hx b sig eq v
  cases k11_classify_bump inv hx sig with
  | send | reset => simp [Stream.streamCounter, Stream.mark, flag] at eq
  | _ => exact Nat.succ_pos v

private theorem before_send (inv : K11BarrierInv n c) (r t : Nat)
    (noneYet : .issued (laneAgent r t) (s1 r t) ∉ c.history) :
    k11Recorded (.word (flag t r)) c.history = 0 := by
  refine recorded_after (c := c) _ (· = 0) ?_ (.inl rfl)
  intro x hx b sig eq v
  cases k11_classify_bump inv hx sig with
  | pre | cta | post => simp [Stream.streamCounter, Stream.mark, flag, phase] at eq
  | reset => rfl
  | send =>
    obtain ⟨rfl, rfl⟩ := flag_inj' (Counter.word.inj eq)
    exact (noneYet hx).elim

private theorem before_reset (inv : K11BarrierInv n c) (r t : Nat)
    (sent : .issued (laneAgent t r) (s1 t r) ∈ c.history)
    (noneYet : .issued (laneAgent r t) (s0 r t) ∉ c.history) :
    k11Recorded (.word (flag r t)) c.history = 1 := by
  refine recorded_after (c := c) _ (· = 1) ?_ (.inr ⟨_, sent,
    ⟨_, .set, 1, .atomic .sys .release⟩, rfl, rfl⟩)
  intro x hx b sig eq v
  cases k11_classify_bump inv hx sig with
  | pre | cta | post => simp [Stream.streamCounter, Stream.mark, flag, phase] at eq
  | send => rfl
  | reset =>
    obtain ⟨rfl, rfl⟩ := flag_inj' (Counter.word.inj eq)
    exact (noneYet hx).elim

private theorem issued_iff (inv : K11BarrierInv n c) (a : Agent) (e : Emission)
    (ha : e.actor = a) (hd : e.data = .noValue) :
    .issued a e ∈ c.history ↔ (a, e.event) ∈ c.trace.filter (fun y => decide (y.1 = a)) := by
  constructor
  · intro hx
    exact List.mem_filter.mpr ⟨List.mem_filterMap.mpr ⟨_, hx, by simp [Occurrence.event?, ha]⟩,
      decide_eq_true rfl⟩
  · intro hx
    obtain ⟨o, ho, he⟩ := List.mem_filterMap.mp (List.mem_filter.mp hx).1
    obtain ⟨x, rfl, act, evt, data⟩ := k11_issued_of_event inv ho he
    have : x = e := emission_eq_of_fields (act.trans ha.symm) evt (data.trans hd.symm)
    exact this ▸ ho

private theorem phase_open (inv : K11BarrierInv n c) (r : Fin n)
    (arrived : ∀ t : Fin 128,
      .issued (laneAgent r.val t.val) (ctaArriveEmission r.val t.val) ∈ c.history) :
    128 ≤ k11Recorded (phase r.val) c.history := by
  rw [k11Recorded_phase_eq_hits inv r (List.Subset.refl _)]
  let table := (List.finRange 128).map (fun t : Fin 128 =>
    Occurrence.issued (laneAgent r.val t.val) (ctaArriveEmission r.val t.val))
  have sub : List.Subperm table (c.history.filter (isPhaseHit r.val)) := by
    apply List.Nodup.subperm
    · apply List.Nodup.map _ (List.nodup_finRange 128)
      intro t u h
      exact Fin.ext (laneAgent_inj (Occurrence.issued.inj h).1).2
    · intro x hx
      obtain ⟨t, _, rfl⟩ := List.mem_map.mp hx
      exact List.mem_filter.mpr ⟨arrived t, by
        simp [isPhaseHit, k11Signal, Occurrence.event?, Event.bump?, ctaArriveEmission]⟩
  simpa [table] using sub.length_le

private def Unavailable (w : CellWrites) (c : Config (K11BarrierState n))
    (a : Agent) (es : List Emission) : Prop :=
  ∀ f vs, ¬ FireGroup (k11BarrierLaunch n w) a c.toMachine es f vs

private theorem waiting_unavailable {a : Agent} {h tl k}
    (terminal : ∀ ch d, ¬ step (k11BarrierLaunch n w) c ch d)
    (pc : c.pc a = some (.waiting h tl k))
    (owner : ∀ x ∈ h :: tl, x.actor = a) :
    Unavailable w c a (h :: tl) := by
  intro f vs g
  refine terminal _ _ (.fire pc ?_ g)
  intro x hx
  rw [owner x hx]
  cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf]

private def Tracked (w : CellWrites) (c : Config (K11BarrierState n)) :=
  ∀ ctr, K11Counter n ctr → k11Tracked (k11BarrierLaunch n w) c.toMachine ctr

private theorem pre_done (inv : K11BarrierInv n c) (tr : Tracked w c)
    (terminal : ∀ ch d, ¬ step (k11BarrierLaunch n w) c ch d) (r : Fin n) :
    c.pc (preAgent r.val) = none ∧
    .issued (preAgent r.val) (preEmission r.val) ∈ c.history := by
  obtain ⟨j, _, trace, cur⟩ := K11BarrierInv.preInv inv r
  cases pc : c.pc (preAgent r.val) with
  | none =>
    rw [pc] at cur
    have hj : j = 1 := cur
    refine ⟨rfl, (issued_iff inv (preAgent r.val) (preEmission r.val) rfl rfl).2 ?_⟩
    rw [trace, hj]
    exact List.mem_cons_self ..
  | some x =>
    cases x with
    | ready =>
      obtain ⟨d, mv⟩ := k11_ready_segment_runs (w := w) inv pc
      exact (terminal _ d mv).elim
    | waiting h tl k =>
      rw [pc] at cur
      obtain ⟨_, rfl, rfl, _⟩ := cur
      have stuck := waiting_unavailable terminal pc (by
        intro x hx; rw [List.mem_singleton.mp hx]; rfl)
      apply False.elim
      apply not_exists.mpr (fun f => not_exists.mpr (stuck f))
      exact fireGroup_single_bump (K11BarrierInv.pending inv) (k11BarrierInv_quiet inv)
        (K11Counter.stream r Bool.false) tr

private def Sent (c : Config (K11BarrierState n)) (r t : Nat) :=
  Occurrence.issued (laneAgent r t) (s1 r t) ∈ c.history

private def Arrived (c : Config (K11BarrierState n)) (r t : Nat) :=
  Occurrence.issued (laneAgent r t) (ctaArriveEmission r t) ∈ c.history

private def Milestones (c : Config (K11BarrierState n)) (r t : Nat) :=
  (t < n → Sent c r t) ∧
    ((t < n → Sent c t r) →
      Arrived c r t ∧ (128 ≤ k11Recorded (phase r) c.history → c.pc (laneAgent r t) = none))

private theorem milestones_at_stop (inv : K11BarrierInv n c) (tr : Tracked w c)
    (terminal : ∀ ch d, ¬ step (k11BarrierLaunch n w) c ch d) (r : Fin n) (t : Fin 128) :
    Milestones c r.val t.val := by
  obtain ⟨j, _, trace, cur⟩ := K11BarrierInv.laneInv inv r t
  have mem {i : Nat} {g : BarrierGroup}
      (get : (laneFullGroups n r.val t.val)[i]? = some g) (lt : i < j) :
      g ∈ (laneFullGroups n r.val t.val).take j := by
    apply List.mem_of_getElem? (i := i)
    rw [List.getElem?_take, if_pos lt, get]
  have sent (act : t.val < n) (lt : 1 < j) : Sent c r.val t.val := by
    apply (issued_iff inv (laneAgent r.val t.val) (s1 r.val t.val) rfl rfl).2
    rw [trace]
    exact List.mem_flatMap.mpr ⟨_, mem (laneFullGroups_getElem_one_active act) lt,
      List.mem_map.mpr ⟨_, List.mem_cons_of_mem _ (List.mem_singleton_self _), rfl⟩⟩
  have arrived (lt : (if t.val < n then 3 else 1) < j) : Arrived c r.val t.val := by
    apply (issued_iff inv (laneAgent r.val t.val) (ctaArriveEmission r.val t.val) rfl rfl).2
    rw [trace]
    exact List.mem_flatMap.mpr ⟨_, mem (laneFullGroups_getElem_ctaArrive ..) lt,
      List.mem_map.mpr ⟨_, List.mem_cons_self .., rfl⟩⟩
  cases pc : c.pc (laneAgent r.val t.val) with
  | none =>
    rw [pc] at cur
    have done : j = (laneFullGroups n r.val t.val).length := cur
    refine ⟨fun act => sent act ?_, fun _ => ⟨arrived ?_, fun _ => pc⟩⟩
    · simp [done, laneFullGroups, k11ExpectedGroups, act]
    · by_cases act : t.val < n <;> simp [done, laneFullGroups, k11ExpectedGroups, act]
  | some x =>
    cases x with
    | ready =>
      obtain ⟨d, mv⟩ := k11_ready_segment_runs (w := w) inv pc
      exact (terminal _ d mv).elim
    | waiting h tl k =>
      rw [pc] at cur
      have get : (laneFullGroups n r.val t.val)[j]? = some (h, tl) := cur.1
      have disabled {hd rest} (atJ : (laneFullGroups n r.val t.val)[j]? = some (hd,rest))
          (enabled : ∃ f vs, FireGroup (k11BarrierLaunch n w) (laneAgent r.val t.val)
            c.toMachine (hd :: rest) f vs) : False := by
        obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj (get.symm.trans atJ))
        obtain ⟨f, vs, exec⟩ := enabled
        exact waiting_unavailable terminal pc
          (fun y hy => (laneGroup_sync (r := r) (t := t) (List.mem_of_getElem? get) y hy).1)
          f vs exec
      have options : j = 0 ∨ (t.val < n ∧ j = 1) ∨ (t.val < n ∧ j = 2) ∨
          j = (if t.val < n then 3 else 1) ∨ j = (if t.val < n then 4 else 2) ∨
          j = (if t.val < n then 5 else 3) := by
        have lt := List.getElem?_eq_some_iff.mp get
        obtain ⟨lt, _⟩ := lt
        by_cases act : t.val < n <;> simp [laneFullGroups, k11ExpectedGroups, act] at lt ⊢ <;> omega
      have hp := K11BarrierInv.pending inv
      have hq := k11BarrierInv_quiet inv
      rcases options with rfl | ⟨act, rfl⟩ | ⟨act, rfl⟩ | rfl | rfl | rfl
      · apply False.elim
        apply disabled (laneFullGroups_getElem_zero ..)
        exact fireGroup_single_wait hp hq (K11Counter.stream r Bool.false) tr
          (stream_open inv _ (pre_done inv tr terminal r).2)
      · apply False.elim
        apply disabled (laneFullGroups_getElem_one_active act)
        refine fireGroup_cas_pair hp hq (K11Counter.flag ⟨t.val, act⟩ r) tr
          (before_send inv r.val t.val ?_)
        intro hx
        have hm := (issued_iff inv (laneAgent r.val t.val) (s1 r.val t.val) rfl rfl).1 hx
        rw [trace] at hm
        simp [laneFullGroups, groupEntries, s1, entryEmission, take] at hm
      · refine ⟨fun _ => sent act (by decide), fun peer => False.elim ?_⟩
        apply disabled (laneFullGroups_getElem_two_active act)
        refine fireGroup_cas_pair hp hq (K11Counter.flag r ⟨t.val, act⟩) tr
          (before_reset inv r.val t.val (peer act) ?_)
        intro hx
        have hm := (issued_iff inv (laneAgent r.val t.val) (s0 r.val t.val) rfl rfl).1 hx
        rw [trace] at hm
        simp [laneFullGroups, k11ExpectedGroups, act, groupEntries, s0, s1, w0, entryEmission, take] at hm
      · apply False.elim
        apply disabled (laneFullGroups_getElem_ctaArrive ..)
        exact fireGroup_single_bump hp hq (K11Counter.phase r) tr
      · refine ⟨fun act => sent act (by simp [act]), fun _ =>
          ⟨arrived (by split <;> decide), fun ready => False.elim ?_⟩⟩
        apply disabled (laneFullGroups_getElem_ctaExit ..)
        exact fireGroup_single_wait hp hq (K11Counter.phase r) tr ready
      · apply False.elim
        apply disabled (laneFullGroups_getElem_post ..)
        exact fireGroup_single_bump hp hq (K11Counter.stream r Bool.true) tr

/-- For a single zero-initialized K11 round fitting its 128 lanes, every
reachable prefix has a completing continuation. At a terminal cut all host
releases have fired, then every active lane has sent its flag. Thus every
transposed receiver can reset, and all 128 arrivals enable every CTA exit. -/
theorem k11BarrierLaunch_progress (n : Nat) (fits : n ≤ 128) (w : CellWrites)
    {s : DistState} (init : K11Initial n s) : CanCompleteFromEveryPrefix (k11BarrierLaunch n w) s := by
  refine canComplete_of_bounded (n * 129 * 17)
    (fun _ _ => k11BarrierLaunch_step_bound n w s) ?_
  intro cs f run terminal
  have inv := k11BarrierInv_run run
  have tr : Tracked w f := fun _ hc => K11Clock.now (k11Clock_run init run hc)
  have stop := milestones_at_stop inv tr terminal
  have afterFlags (r : Fin n) (t : Fin 128) := (stop r t).2 (fun act =>
    (stop ⟨t.val, act⟩ ⟨r.val, r.isLt.trans_le fits⟩).1 r.isLt)
  refine ⟨?_, fun o ho => by rw [K11BarrierInv.pending inv] at ho; cases ho⟩
  intro a
  by_cases live : (f.pc a).isSome
  · rcases K11BarrierInv.live inv a live with ⟨r, rfl⟩ | ⟨r, t, rfl⟩
    · exact (pre_done inv tr terminal r).1
    · exact (afterFlags r t).2 (phase_open inv r (fun u => (afterFlags r u).1))
  · simpa using live

#axiomsClean recorded_after
#print_trust_assumptions recorded_after
#axiomsClean stream_open
#print_trust_assumptions stream_open
#axiomsClean before_send
#print_trust_assumptions before_send
#axiomsClean before_reset
#print_trust_assumptions before_reset
#axiomsClean issued_iff
#print_trust_assumptions issued_iff
#axiomsClean phase_open
#print_trust_assumptions phase_open
#axiomsClean waiting_unavailable
#print_trust_assumptions waiting_unavailable
#axiomsClean pre_done
#print_trust_assumptions pre_done
#axiomsClean milestones_at_stop
#print_trust_assumptions milestones_at_stop
#axiomsClean k11BarrierLaunch_progress
#print_trust_assumptions k11BarrierLaunch_progress
end VeriTile.Bench.T05.BarrierSpec
