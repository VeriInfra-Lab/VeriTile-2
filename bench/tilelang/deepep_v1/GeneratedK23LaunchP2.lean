import bench.tilelang.deepep_v1.GeneratedK23LaunchP1

/-! # #2597 K23: `GeneratedK23Launch`, part 2 of 4

Round 84 split (600 s guard): whole sections of `GeneratedK23Launch` moved here unchanged.
Import `bench.tilelang.deepep_v1.GeneratedK23Launch` for all of it. -/

namespace VeriTile.Bench.DeepEP.GeneratedK23
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.ReachWrap

/-! ## Round 12: the `DD:70` return, and the roster discipline of CTA 0 traces -/

/-- The cursor after the `DD:70` arrival of a CTA 0 thread with `tx < N`
(the continuation of `genK23_dd70_arrive_lt`). -/
def q70lt (H : Expr.Frame) (σ' σ₂ σ₃ : DistState) (x : Expr.Scalar) : Cursor :=
  ((Cursor.start (((Cursor.start ⟨σ₂, (MemCut.valueName, x) :: (q65 H σ').names, (q65 H σ').fixed,
      (q65 H σ').floats⟩ (bx0 Bool.true).tail.tail.tail []).wordNext dd70 `barrier_signal 0).frame σ₃)
    (bx0 Bool.true).tail.tail.tail []).rendezvousNext dd70 `barrier_signal 2).withWords `barrier_signal 0

/-- The cursor after the `DD:70` arrival of a CTA 0 thread with `tx ≥ N` (`genK23_cta0_dd70_ge`). -/
def q70ge (H : Expr.Frame) (σ' σ'' : DistState) : Cursor :=
  ((Cursor.start ((q65 H σ').frame σ'') (bx0 Bool.true).tail.tail.tail []).rendezvousNext dd70
    `barrier_signal 2).withWords `barrier_signal 0

/-- CANDIDATE (round 12). **`DD:70`, `tx < N`: the return.** After the arrival, the next event is
the wait half `half true 0 (128 N) 3`, a singleton group of the thread's own (a wait at an odd
phase makes no release, `Site.nextRelease`). Its continuation is before patched `71`. -/
theorem genK23_dd70_return_lt (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (σ σ' σ₂ σ₃ σ₄ : DistState) (x : Expr.Scalar) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next
        (.ok (q70lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x)) σ₄ =
      .emitGroup ⟨genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3, .noValue⟩ []
        (fun _ => .ok (((Cursor.start ((q70lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x).frame σ₄)
          (bx0 Bool.true).tail.tail.tail []).rendezvousNext dd70 `barrier_signal 3).withWords `barrier_signal 0)) := by
  have hN0 : 0 < N := by omega
  have hdd : dd70 = Cursor.rendezvousCall Bool.true `barrier_signal := rfl
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx,
    (program_eq_hides _ _ _ (rfl : hidesL (q70lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x).signals Bool.false
      (q70lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x).todo = Bool.false)).2 σ₄,
    next_at_site σ₄ (rfl : (q70lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x).todo = dd70 :: (bx0 Bool.true).tail.tail.tail)
      (Cursor.site_rendezvousCall [] Bool.true `barrier_signal) rfl rfl, worker_agent, hdd, Cursor.resolveCut_call,
    Cursor.resolveRendezvous_eq (k23_site hr rfl rfl (k23_countOf hN0 rfl) rfl) (show 0 < 128 * N by omega)
      (by simp [BlocksCut.Site.nextRelease])]
  rfl

/-- CANDIDATE (round 12). **`DD:70`, `tx ≥ N`: the return**, as for `tx < N`. -/
theorem genK23_dd70_return_ge (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (σ σ' σ'' σ₄ : DistState) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next
        (.ok (q70ge (factFrame N E C A T r tx σ none) σ' σ'')) σ₄ =
      .emitGroup ⟨genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3, .noValue⟩ []
        (fun _ => .ok (((Cursor.start ((q70ge (factFrame N E C A T r tx σ none) σ' σ'').frame σ₄)
          (bx0 Bool.true).tail.tail.tail []).rendezvousNext dd70 `barrier_signal 3).withWords `barrier_signal 0)) := by
  have hN0 : 0 < N := by omega
  have hdd : dd70 = Cursor.rendezvousCall Bool.true `barrier_signal := rfl
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx,
    (program_eq_hides _ _ _ (rfl : hidesL (q70ge (factFrame N E C A T r tx σ none) σ' σ'').signals Bool.false
      (q70ge (factFrame N E C A T r tx σ none) σ' σ'').todo = Bool.false)).2 σ₄,
    next_at_site σ₄ (rfl : (q70ge (factFrame N E C A T r tx σ none) σ' σ'').todo = dd70 :: (bx0 Bool.true).tail.tail.tail)
      (Cursor.site_rendezvousCall [] Bool.true `barrier_signal) rfl rfl, worker_agent, hdd, Cursor.resolveCut_call,
    Cursor.resolveRendezvous_eq (k23_site hr rfl rfl (k23_countOf hN0 rfl) rfl) (show 0 < 128 * N by omega)
      (by simp [BlocksCut.Site.nextRelease])]
  rfl

def ret70Ev (N r tx : Nat) : Emission := ⟨genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3, .noValue⟩

/-- CANDIDATE (round 12). **`genK23_cta0_run_lt` through the `DD:70` return**: the same run with
the wait half `half true 0 (128 N) 3` at state `σb` appended. Same hypotheses. -/
theorem genK23_cta0_run_lt70 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hlt : tx < N)
    (hNE : N ≤ E) {p : Cursor}
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p))
    (σ σ' σ'' σr σa σb : DistState) (σi : Nat → DistState) {z66 : Int} (zs : Nat → Int)
    (hz66 : (σ''.cell ⟨.global r, ⟨"num_tokens_per_rank"⟩, tx⟩).readAs .int = some z66)
    (hz : ∀ v < E / N, ((σi v).cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * (E / N) + v⟩).readAs .int = some (zs v))
    (hw : ∀ v < E / N, -2^31 < (Int32.ofInt (zs v)).toInt) :
    ∃ pc', OwnPath (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (.ok p)
      ([(σ, ⟨genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0, .noValue⟩),
        (σ', ⟨genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1, .noValue⟩),
        (σ'', ⟨genAgent r 0 tx, .access .store ⟨.global tx, ⟨"per_rank_buffer"⟩, r * N + tx⟩ .plain,
          .store (.of .int (Int32.ofInt z66).toInt)⟩)] ++
       (List.range (E / N)).map (fun v => (σi v, st68Ev N E r tx v (zs v))) ++
       [(σr, rel70Ev N r tx), (σa, arr70Ev N r tx), (σb, ret70Ev N r tx)]) pc' := by
  have hE : E < 2^31 := hS.2.2.1
  have hk0 : 0 < E / N := Nat.div_pos hNE hS.1
  obtain ⟨h1, h2, -⟩ := genK23_cta0_chain k23ScalarPin plan env σ₀ hS hr htx hs σ σ' σ''
  have h3 := genK23_dd66_next plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt σ σ' σ'' hz66
  have h4 := genK23_cta0_dd67_st plan env σ₀ (C := C) (A := A) (T := T) (z66 := z66) hr htx hlt hNE hE
    (q65 (factFrame N E C A T r tx σ none) σ') rfl σ σ' σ'' (σi 0) (hz 0 hk0) (hw 0 hk0)
  obtain ⟨vl, wl, σl, hvl, hwl0, hwl1, hp⟩ :=
    genK23_dd68_iters plan env σ₀ (C := C) (A := A) (T := T) (R := (bx0 Bool.true).tail.tail) hr htx hlt hE
      σ σ' σ'' z66 σi zs hz hw (List.range (E / N)).tail 0 (Int32.ofInt (zs 0)).toInt (σi 0) hk0
      (hw 0 hk0) (Int32.toInt_lt _)
      (fun x hx => List.mem_range.1 (List.mem_of_mem_tail hx))
  have h5 := genK23_dd68_last_lt plan env σ₀ (C := C) (A := A) (T := T) hr htx hlt hE σ σ' σ'' σl σr hvl hwl0 hwl1
    (z66 := z66)
  have h6 := genK23_dd70_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt σ σ' σl σa
    (.integer (Int32.ofInt z66).toInt) (bx0 Bool.true).tail.tail.tail
  have h7 := genK23_dd70_return_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σl σa σb
    (.integer (Int32.ofInt z66).toInt)
  rw [range_cons hk0, List.map_cons]
  exact ⟨_, .cons h1 (fun _ => rfl) rfl (.cons h2 (fun _ => rfl) rfl (.cons h3 (fun _ => rfl) rfl
    (.cons h4 (fun _ => rfl) rfl (OwnPath.append hp
      (.cons h5 (fun _ => rfl) rfl (.cons h6 (fun _ => rfl) rfl (.cons h7 (fun _ => rfl) rfl (.nil _))))))))⟩

/-- CANDIDATE (round 12). **`genK23_cta0_run_ge` through the `DD:70` return.** -/
theorem genK23_cta0_run_ge70 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hge : N ≤ tx)
    {p : Cursor} (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p))
    (σ σ' σ'' σb : DistState) :
    ∃ pc', OwnPath (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (.ok p)
      [(σ, ⟨genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0, .noValue⟩),
       (σ', ⟨genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1, .noValue⟩),
       (σ'', arr70Ev N r tx), (σb, ret70Ev N r tx)] pc' := by
  obtain ⟨h1, h2, h3⟩ := genK23_cta0_dd70_ge plan env σ₀ hS hr htx hge hs σ σ' σ''
  have h4 := genK23_dd70_return_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σ'' σb
  exact ⟨_, .cons h1 (fun _ => rfl) rfl (.cons h2 (fun _ => rfl) rfl (.cons h3 (fun _ => rfl) rfl
    (.cons h4 (fun _ => rfl) rfl (.nil _))))⟩

/-! ### Gap (c) for CTA 0: interleaved traces against `K23Roster` -/

/-- A phase or rendezvous counter, as a `Bool` (`Counter.IsBarrier`). -/
def barrierB : Counter → Bool
  | .phase .. | .rendezvous .. => Bool.true
  | _ => Bool.false

theorem barrierB_iff (c : Counter) : barrierB c = Bool.true ↔ c.IsBarrier := by
  cases c <;> simp [barrierB, Counter.IsBarrier]

/-- An entry that writes or waits on a phase or rendezvous counter. -/
def k23Count (y : Agent × Event) : Bool :=
  (match y.2.bump? with
    | some b => barrierB b.counter
    | none => Bool.false) ||
  (match y.2 with
    | .wait c _ _ _ => barrierB c
    | _ => Bool.false)

/-- Entries outside `k23Count` constrain nothing. -/
theorem quiet_of_count {y : Agent × Event} (h : k23Count y = Bool.false) :
    (∀ b, y.2.bump? = some b → ¬ b.counter.IsBarrier) ∧
      ∀ c cmp n m, y.2 = .wait c cmp n m → ¬ c.IsBarrier := by
  obtain ⟨a, e⟩ := y
  simp only [k23Count, Bool.or_eq_false_iff] at h
  obtain ⟨h1, h2⟩ := h
  refine ⟨fun b hb hc => ?_, fun c cmp n m he hc => ?_⟩
  · rw [hb] at h1
    rw [← barrierB_iff] at hc
    simp only at h1
    rw [hc] at h1; cases h1
  · subst he
    rw [← barrierB_iff] at hc
    simp only at h2
    rw [hc] at h2; cases h2

/-- Round 12. **The discipline ignores quiet entries**: it holds of a trace if it holds of the
entries that write or wait on a phase or rendezvous counter. -/
theorem RosterDiscipline.of_count {P : Type} {l : Launch P} {tr : Trace}
    (d : RosterDiscipline l (tr.filter k23Count)) : RosterDiscipline l tr := by
  intro pre y post e c barrier
  have harr : ∀ a, Trace.arrivals (pre.filter k23Count) a c = Trace.arrivals pre a c := by
    intro a
    simp only [Trace.arrivals, List.countP_filter]
    congr 1; funext z
    cases hz : k23Count z
    · obtain ⟨nb, -⟩ := quiet_of_count hz
      simp only [Bool.and_false]
      symm
      simp only [decide_eq_false_iff_not, not_and]
      intro _ hb
      obtain ⟨b, hb', rfl⟩ := Option.map_eq_some_iff.1 hb
      exact nb b hb' barrier
    · simp
  cases hy : k23Count y
  · obtain ⟨nb, nw⟩ := quiet_of_count hy
    exact ⟨fun b hb hc => absurd (hc ▸ barrier) (nb b hb), fun cmp n m _ hw _ => absurd barrier (nw c cmp n m hw)⟩
  · have e' : tr.filter k23Count = pre.filter k23Count ++ y :: post.filter k23Count := by
      simp [e, hy]
    obtain ⟨bumps, waits⟩ := d _ y _ e' c barrier
    rw [harr] at bumps waits
    refine ⟨fun b hb hc => ?_, waits⟩
    obtain ⟨ms, m, r, nd, init, mem, eb, after⟩ := bumps b hb hc
    exact ⟨ms, m, r, nd, init, mem, eb, after.imp id fun ⟨m', h⟩ => ⟨m', (List.mem_filter.1 h).1⟩⟩

/-- The trace of a CTA 0 thread through the `DD:70` return: `DD:61` arrival and return, quiet
entries `mid` (the stores and the word release), then the `DD:70` arrival and return. -/
def k23Own (N r tx : Nat) (mid : Trace) : Trace :=
  [(genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0),
   (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1)] ++ mid ++
  [(genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 2),
   (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3)]

/-- Round 12. **One CTA 0 thread's trace keeps the discipline** under `K23Roster`: the `DD:70`
return waits for `2 · 128 N`, after the thread's second arrival. -/
theorem k23Own_disc {P : Type} {l : Launch P} {N r tx : Nat} (hr : r < N) (htx : tx < 128)
    (hro : K23Roster N l) {mid : Trace} (hmid : ∀ y ∈ mid, k23Count y = Bool.false) :
    RosterDiscipline l (k23Own N r tx mid) := by
  apply RosterDiscipline.of_count
  have hf : (k23Own N r tx mid).filter k23Count =
      [(genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0),
       (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1),
       (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 2),
       (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3)] := by
    rw [k23Own, List.filter_append, List.filter_append,
      show mid.filter k23Count = [] from List.filter_eq_nil_iff.2 (fun y hy => by simp [hmid y hy])]
    rfl
  rw [hf]
  obtain ⟨⟨L0, h0, l0, n0, i0, m0⟩, -⟩ := hro
  have a0 := m0 r tx hr htx
  apply RosterDiscipline.of_entries
  intro i hi c hc
  simp at hi
  interval_cases i
  all_goals
    simp [BlocksCut.half, Event.bump?, Trace.arrivals]
  all_goals
    intros
    subst_vars
    simp_all [BlocksCut.counter, Counter.IsBarrier]

/-- CANDIDATE (round 12). **Gap (c) for CTA 0, at the trace level.** Every interleaving of
CTA 0 threads' traces keeps the roster discipline under `K23Roster`: if the entries of each
agent are empty, or a prefix of the trace `k23Own N r tx mid` of a CTA 0 thread `tx < 128` on a
rank `r < N` with quiet `mid`, the whole trace keeps it (`RosterDiscipline.of_actors`,
`RosterDiscipline.of_prefix`). Not covered: that the entries of each thread in a run of the
generated launch are such a prefix (the run-to-`OwnPath` link), the CTA 0 events after the
`DD:70` return, and the CTAs `bx ≥ 1` (`K23BxRestRoster`). -/
theorem k23Cta0_interleave_disc {P : Type} {l : Launch P} {N : Nat} (hro : K23Roster N l) (tr : Trace)
    (hproj : ∀ a, tr.filter (fun y => decide (y.1 = a)) = [] ∨
      ∃ r tx mid, r < N ∧ tx < 128 ∧ (∀ y ∈ mid, k23Count y = Bool.false) ∧
        tr.filter (fun y => decide (y.1 = a)) <+: k23Own N r tx mid) :
    RosterDiscipline l tr := by
  apply RosterDiscipline.of_actors
  intro a
  rcases hproj a with h | ⟨r, tx, mid, hr, htx, hmid, hp⟩
  · rw [h]; exact RosterDiscipline.of_quiet (by simp)
  · exact (k23Own_disc hr htx hro hmid).of_prefix hp

/-- The trace of an `OwnPath` list: actor and event of each emission. -/
def pathTrace (xs : List (DistState × Emission)) : Trace := xs.map fun x => (x.2.actor, x.2.event)

/-- Round 12. **The run of `genK23_cta0_run_lt70` has the trace `k23Own`**, with quiet `mid`
(the `DD:66` store, the `DD:68` stores and the `DD:70` word release). -/
theorem pathTrace_run_lt70 (N E r tx : Nat) (σ σ' σ'' σr σa σb : DistState) (σi : Nat → DistState)
    (z66 : Int) (zs : Nat → Int) :
    ∃ mid, (∀ y ∈ mid, k23Count y = Bool.false) ∧ pathTrace
      ([(σ, ⟨genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0, .noValue⟩),
        (σ', ⟨genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1, .noValue⟩),
        (σ'', ⟨genAgent r 0 tx, .access .store ⟨.global tx, ⟨"per_rank_buffer"⟩, r * N + tx⟩ .plain,
          .store (.of .int (Int32.ofInt z66).toInt)⟩)] ++
       (List.range (E / N)).map (fun v => (σi v, st68Ev N E r tx v (zs v))) ++
       [(σr, rel70Ev N r tx), (σa, arr70Ev N r tx), (σb, ret70Ev N r tx)]) = k23Own N r tx mid := by
  refine ⟨pathTrace ((σ'', ⟨genAgent r 0 tx, .access .store ⟨.global tx, ⟨"per_rank_buffer"⟩, r * N + tx⟩ .plain,
      .store (.of .int (Int32.ofInt z66).toInt)⟩) ::
    ((List.range (E / N)).map (fun v => (σi v, st68Ev N E r tx v (zs v))) ++ [(σr, rel70Ev N r tx)])), ?_, ?_⟩
  · intro y hy
    simp only [pathTrace, List.map_cons, List.map_append, List.map_map, List.mem_cons, List.mem_append,
      List.mem_map, List.map_nil, List.not_mem_nil, or_false, Function.comp_apply] at hy
    rcases hy with rfl | ⟨v, -, rfl⟩ | rfl <;> rfl
  · simp only [pathTrace, k23Own, List.map_append, List.map_cons, List.map_nil, List.cons_append,
      List.nil_append, List.append_assoc]
    all_goals rfl

/-- Round 12. **The run of `genK23_cta0_run_ge70` has the trace `k23Own` with `mid = []`.** -/
theorem pathTrace_run_ge70 (N r tx : Nat) (σ σ' σ'' σb : DistState) :
    pathTrace [(σ, ⟨genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0, .noValue⟩),
       (σ', ⟨genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1, .noValue⟩),
       (σ'', arr70Ev N r tx), (σb, ret70Ev N r tx)] = k23Own N r tx [] := rfl

/-- Agents of the CTAs `bx ≥ 1`. -/
def restAgent : Agent → Bool
  | .thread ⟨_, [bx]⟩ _ _ => bx != 0
  | _ => Bool.false

/-- **Named gap (round 12), the CTAs `bx ≥ 1` part of `rosters`.** In every run of the generated
launch, the entries of the CTAs `bx ≥ 1` (their `T.sync_threads` phase objects) keep the roster
discipline. Not proved: the walk of these threads stops at `DD:110` (`dd110_refused`), and the
coordinator holds it until #2887 lands (tier A). -/
def K23BxRestRoster (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState) (N E C A T : Nat) : Prop :=
  ∀ s sched f, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial s) sched f →
    RosterDiscipline (genK23Launch plan env σ₀ N E C A T) (f.trace.filter fun y => restAgent y.1)

#axiomsClean genK23_dd70_return_lt
#axiomsClean genK23_dd70_return_ge
#axiomsClean genK23_cta0_run_lt70
#axiomsClean genK23_cta0_run_ge70
#axiomsClean barrierB_iff
#axiomsClean quiet_of_count
#axiomsClean RosterDiscipline.of_count
#axiomsClean k23Own_disc
#axiomsClean k23Cta0_interleave_disc
#axiomsClean pathTrace_run_lt70
#axiomsClean pathTrace_run_ge70
#print axioms genK23_cta0_run_lt70
#print axioms genK23_cta0_run_ge70
#print axioms k23Own_disc
#print axioms k23Cta0_interleave_disc
#print axioms pathTrace_run_lt70

/-! ## Round 13: from runs of the launch to each thread's own trace -/

/-- Round 13. **A walk of one agent's own events, uniform in the memory.** From program state
`pc`, at every memory satisfying `G`, the next event is a singleton group of the agent's own
whose trace entry is the head of the list (never a transfer initiation), and every continuation
walks the rest. The walk may stop anywhere (`nil`). -/
inductive UWalk {P : Type} (l : Launch P) (a : Agent) (G : DistState → Prop) : P → Trace → Prop
  | nil (pc : P) : UWalk l a G pc []
  | cons {pc : P} {y : Agent × Event} {tr : Trace} (hni : ∀ t, y.2 ≠ .initiate t)
      (h : ∀ σ, G σ → ∃ e k, (l.program a).next pc σ = .emitGroup e [] k ∧ e.actor = a ∧
        (e.actor, e.event) = y)
      (tail : ∀ σ e k vs, G σ → (l.program a).next pc σ = .emitGroup e [] k → UWalk l a G (k vs) tr) :
      UWalk l a G pc (y :: tr)
  | stop {pc : P} {tr : Trace} (hf : ∀ σ, G σ → (l.program a).next pc σ = .finish) : UWalk l a G pc tr

/-- The entries of agent `a` in a trace. -/
def ownOf (a : Agent) (tr : Trace) : Trace := tr.filter fun y => decide (y.1 = a)

theorem k23Run_snoc {P : Type} {l : Launch P} {s t u : Config P} {xs : Schedule} {c : Choice}
    (r : Run l s xs t) (h : step l t c u) : Run l s (xs ++ [c]) u := by
  induction r with
  | nil => exact .cons h (.nil _)
  | cons first _ ih => exact .cons first (ih h)

/-- A fired group appends one `issued` occurrence per member, and adds only the transfers its
members initiate. -/
theorem FireGroup.k23Shape {P : Type} {l : Launch P} {b : Agent} {s final : Machine}
    {es : List Emission} {vs : List (Option VeriTile.Triton.MemCell)}
    (g : FireGroup l b s es final vs) :
    final.history = s.history ++ es.map (.issued b) ∧
      ∀ o ∈ final.pending, o ∈ s.pending ∨ ∃ x ∈ es, x.actor = o.owner ∧ ∃ t, x.event = .initiate t := by
  induction g with
  | nil => exact ⟨by simp, fun o ho => .inl ho⟩
  | @cons s x mem pending v xs final vs _ _ _ fire _ ih =>
    obtain ⟨h1, h2⟩ := ih
    refine ⟨by rw [h1]; simp, fun o ho => ?_⟩
    rcases h2 o ho with ho | ⟨x', hx', e⟩
    · cases fire with
      | initiate a t _ =>
        simp only [List.mem_cons] at ho
        rcases ho with rfl | ho
        · exact .inr ⟨_, .head _, rfl, t, rfl⟩
        · exact .inl ho
      | _ => exact .inl ho
    · exact .inr ⟨x', .tail _ hx', e⟩

/-- The link invariant of `Run.k23_ownWalk`. -/
def LinkInv {P : Type} (l : Launch P) (a : Agent) (G : DistState → Prop) (tr : Trace) (c : Config P) : Prop :=
  (∀ b, c.pc b ≠ none → (l.start b).isSome) ∧
  (l.start a = none → c.pc a = none ∧ ownOf a c.trace = [] ∧ ∀ o ∈ c.pending, o.owner ≠ a) ∧
  (tr <+: ownOf a c.trace ∨
    ∃ done y rest, tr = done ++ y :: rest ∧ ownOf a c.trace = done ∧ (∀ o ∈ c.pending, o.owner ≠ a) ∧
      ((∃ pc, c.pc a = some (.ready pc) ∧ UWalk l a G pc (y :: rest)) ∨
       (∃ h k, c.pc a = some (.waiting h [] k) ∧ h.actor = a ∧ (h.actor, h.event) = y ∧
          (∀ t, y.2 ≠ .initiate t) ∧ ∀ vs, UWalk l a G (k vs) rest) ∨ c.pc a = none))

theorem ownOf_append (a : Agent) (x y : Trace) : ownOf a (x ++ y) = ownOf a x ++ ownOf a y := by
  simp [ownOf, List.filter_append]

theorem trace_append (m : Machine) (h : List Occurrence) :
    Machine.trace { m with history := m.history ++ h } = m.trace ++ h.filterMap Occurrence.event? := by
  simp [Machine.trace, List.filterMap_append]

theorem LinkInv.step {P : Type} {l : Launch P} {a : Agent} {G : DistState → Prop} {tr : Trace}
    (hthr : ∀ b, (l.start b).isSome → ∃ c g t, b = .thread c g t)
    {s u : Config P} {ch : Choice} (inv : LinkInv l a G tr s) (hG : G s.mem) (move : step l s ch u) :
    LinkInv l a G tr u := by
  obtain ⟨st, none_, main⟩ := inv
  cases move with
  | @segment b pc seg mem atPC _ _ _ _ =>
    have htr : ∀ (m : DistState) (o : Occurrence), o.event? = none →
        Machine.trace ⟨m, s.history ++ [o], s.pending⟩ = s.trace := fun m o ho => by
      simp [Machine.trace, List.filterMap_append, ho]
    refine ⟨fun b' hb' => ?_, fun hn => ?_, ?_⟩
    · by_cases e : b' = b
      · subst e; exact st b' (by rw [atPC]; simp)
      · simp only [Function.update_of_ne e] at hb'; exact st b' hb'
    · obtain ⟨h1, h2, h3⟩ := none_ hn
      have hb : b ≠ a := by rintro rfl; rw [h1] at atPC; cases atPC
      exact ⟨by simp only [Function.update_of_ne (Ne.symm hb)]; exact h1, by rw [htr _ _ rfl]; exact h2, h3⟩
    · show tr <+: ownOf a (Machine.trace _) ∨ _
      rw [htr _ _ rfl]
      rcases main with hp | ⟨done, y, rest, e1, e2, e3, hc⟩
      · exact .inl hp
      refine .inr ⟨done, y, rest, e1, e2, e3, ?_⟩
      by_cases e : b = a
      · subst e
        rcases hc with ⟨pc', h1, w⟩ | ⟨h, k, h1, -⟩ | h1 <;> rw [h1] at atPC <;> cases atPC
        cases w with
        | stop hf => exact .inr (.inr (by simp [hf s.mem hG, Next.cursor]))
        | cons hni hw tl =>
          obtain ⟨e', k, hn, ha, hy⟩ := hw s.mem hG
          refine .inr (.inl ⟨e', k, ?_, ha, hy, hni, fun vs => tl s.mem e' k vs hG hn⟩)
          simp [hn, Next.cursor]
      · simp only [Function.update_of_ne (Ne.symm e)]; exact hc
  | @fire b h t k final values atPC owned events =>
    obtain ⟨hh, hp⟩ := FireGroup.k23Shape events
    obtain ⟨c, g, t', rfl⟩ := hthr b (st b (by rw [atPC]; simp))
    have hact : ∀ x ∈ h :: t, x.actor = .thread c g t' := fun x hx => by
      have := owned x hx; simpa [Agent.within] using this
    have htr : Machine.trace final = s.trace ++ (h :: t).map (fun x => (x.actor, x.event)) := by
      rw [Machine.trace, hh, List.filterMap_append]
      simp [Machine.trace, Occurrence.event?, List.filterMap_map]
    have hu : ∀ x : Config P, x = { final with pc := Function.update s.pc (.thread c g t') (some (.ready (k values))) } →
        x.trace = final.trace := fun x hx => by subst hx; rfl
    refine ⟨fun b' hb' => ?_, fun hn => ?_, ?_⟩
    · by_cases e : b' = .thread c g t'
      · subst e; exact st _ (by rw [atPC]; simp)
      · simp only [Function.update_of_ne e] at hb'; exact st b' hb'
    · obtain ⟨h1, h2, h3⟩ := none_ hn
      have hb : Agent.thread c g t' ≠ a := by rintro rfl; rw [h1] at atPC; cases atPC
      refine ⟨by simp only [Function.update_of_ne (Ne.symm hb)]; exact h1, ?_, fun o ho => ?_⟩
      · rw [hu _ rfl, htr, ownOf_append, h2]
        simp only [ownOf, List.nil_append, List.filter_eq_nil_iff]
        intro y hy
        obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy
        simp [hact x hx, hb]
      · rcases hp o ho with ho | ⟨x, hx, e, -⟩
        · exact h3 o ho
        · rw [← e, hact x hx]; exact hb
    · show tr <+: ownOf a (Machine.trace final) ∨ _
      rw [htr, ownOf_append]
      rcases main with hpre | ⟨done, y, rest, e1, e2, e3, hc⟩
      · exact .inl (hpre.trans (List.prefix_append _ _))
      by_cases e : Agent.thread c g t' = a
      · subst e
        rcases hc with ⟨pc', h1, -⟩ | ⟨h', k', h1, ha, hy, e4, hk⟩ | h1 <;> rw [h1] at atPC <;> cases atPC
        have hnew : ownOf (.thread c g t') ([h].map fun x => (x.actor, x.event)) = [y] := by
          simp [ownOf, ha, ← hy]
        rw [hnew, e2]
        cases rest with
        | nil => exact .inl (by rw [e1])
        | cons y' rest' =>
          have hw := hk values
          refine .inr ⟨done ++ [y], y', rest', by rw [e1]; simp, rfl, fun o ho => ?_, ?_⟩
          · rcases hp o ho with ho | ⟨x, hx, e, tt, he⟩
            · exact e3 o ho
            · simp only [List.mem_singleton] at hx; subst hx
              exact absurd (by rw [← hy]; exact he) (e4 tt)
          · exact .inl ⟨_, by simp, hw⟩
      · have hnew : ownOf a ((h :: t).map fun x => (x.actor, x.event)) = [] := by
          simp only [ownOf, List.filter_eq_nil_iff]
          intro y hy
          obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy
          simp [hact x hx, e]
        rw [hnew, List.append_nil]
        refine .inr ⟨done, y, rest, e1, e2, fun o ho => ?_, ?_⟩
        · rcases hp o ho with ho | ⟨x, hx, e', -⟩
          · exact e3 o ho
          · rw [← e', hact x hx]; exact e
        · simp only [Function.update_of_ne (Ne.symm e)]; exact hc
  | @deliver pre post o b old outstanding _ _ _ _ _ _ =>
    have ho : o ∈ s.pending := by rw [outstanding]; simp
    have hsub : ∀ o' ∈ pre ++ post, o' ∈ s.pending := fun o' h' => by
      rw [outstanding]; simp only [List.mem_append, List.mem_cons] at h' ⊢; tauto
    have htr : ∀ m : DistState, Machine.trace ⟨m, s.history ++ [.delivered o.owner o.transfer o.start],
        pre ++ post⟩ = s.trace ++ [(o.owner, .complete o.transfer)] := fun m => by
      simp [Machine.trace, Occurrence.event?, List.filterMap_append]
    refine ⟨st, fun hn => ?_, ?_⟩
    · obtain ⟨h1, h2, h3⟩ := none_ hn
      refine ⟨h1, ?_, fun o' h' => h3 o' (hsub o' h')⟩
      show ownOf a (Machine.trace _) = []
      rw [htr, ownOf_append, h2]; simp [ownOf, h3 o ho]
    · show tr <+: ownOf a (Machine.trace _) ∨ _
      rw [htr, ownOf_append]
      rcases main with hpre | ⟨done, y, rest, e1, e2, e3, hc⟩
      · exact .inl (hpre.trans (List.prefix_append _ _))
      · refine .inr ⟨done, y, rest, e1, ?_, fun o' h' => e3 o' (hsub o' h'), hc⟩
        rw [e2]; simp [ownOf, e3 o ho]

/-- CANDIDATE (round 13). **From a run to the agent's own walk.** In a launch where only
threads start, if every start of `a` walks `tr` (`UWalk`) and `G` holds in every reachable
memory, then in every run from an initial configuration the entries of `a` are a prefix of `tr`,
or extend it (the agent ran past the walked events); an agent that does not start has no
entries. -/
theorem Run.k23_ownWalk {P : Type} {l : Launch P} {a : Agent} {G : DistState → Prop} {tr : Trace}
    {σ : DistState} (hthr : ∀ b, (l.start b).isSome → ∃ c g t, b = .thread c g t)
    (hwalk : ∀ pc, l.start a = some pc → UWalk l a G pc tr)
    (hG : ∀ sched c, Run l (l.initial σ) sched c → G c.mem)
    {sched : Schedule} {f : Config P} (run : Run l (l.initial σ) sched f) :
    (ownOf a f.trace <+: tr ∨ tr <+: ownOf a f.trace) ∧ (l.start a = none → ownOf a f.trace = []) := by
  have go : ∀ {s u : Config P} {cs pre}, Run l (l.initial σ) pre s → Run l s cs u →
      LinkInv l a G tr s → LinkInv l a G tr u := by
    intro s u cs pre r0 r
    induction r generalizing pre with
    | nil => exact id
    | cons first _ ih =>
      exact fun inv => ih (k23Run_snoc r0 first) (inv.step hthr (hG _ _ r0) first)
  have h0 : (l.initial σ).trace = [] := rfl
  have inv0 : LinkInv l a G tr (l.initial σ) := by
    refine ⟨fun b hb => ?_, fun hn => ⟨by simp [Launch.initial, hn], by rw [h0]; rfl, by simp [Launch.initial]⟩, ?_⟩
    · cases hs : l.start b <;> simp_all [Launch.initial]
    · cases tr with
      | nil => exact .inl (List.nil_prefix)
      | cons y rest =>
        cases hs : l.start a with
        | none => exact .inr ⟨[], y, rest, rfl, by rw [h0]; rfl, by simp [Launch.initial],
            .inr (.inr (by simp [Launch.initial, hs]))⟩
        | some pc =>
          exact .inr ⟨[], y, rest, rfl, by rw [h0]; rfl, by simp [Launch.initial],
              .inl ⟨pc, by simp [Launch.initial, hs], hwalk pc hs⟩⟩
  have inv := go (.nil _) run inv0
  obtain ⟨-, hnone, main⟩ := inv
  refine ⟨?_, fun hn => (hnone hn).2.1⟩
  rcases main with hp | ⟨done, y, rest, e1, e2, -⟩
  · exact .inr hp
  · exact .inl (by rw [e2, e1]; exact List.prefix_append _ _)

/-! ### Patched `71`–`74` for `tx ≥ N`: the allocation, the skipped acquire, `T.sync_threads()` -/

/-- The cursor of a CTA 0 thread with `tx ≥ N` after the `DD:70` return, before patched `71`. -/
def q71ge (H : Expr.Frame) (σ' σ'' σ₄ : DistState) : Cursor :=
  ((Cursor.start ((q70ge H σ' σ'').frame σ₄) (bx0 Bool.true).tail.tail.tail []).rendezvousNext dd70
    `barrier_signal 3).withWords `barrier_signal 0



/-- The frame after patched `71` (`barrier_acq = T.alloc_var("int32")`), when the allocation runs. -/
noncomputable def acqFrame (ctx : Worker) (lib : Ops.Library) (F : Expr.Frame) : Expr.Frame :=
  match (stmtFx ctx acq lib).run F with
  | .ok g => g
  | .error _ => F

theorem acq_run {N E C T r tx : Nat} (lib : Ops.Library) (F : Expr.Frame) :
    (stmtFx (genArgs N E C T r 0 tx).worker acq lib).run F = .ok (acqFrame (genArgs N E C T r 0 tx).worker lib F) ∧
      ∃ R, acqFrame (genArgs N E C T r 0 tx).worker lib F =
        ⟨F.memory, (`barrier_acq, .region R) :: F.names, `barrier_acq :: F.fixed, F.floats⟩ := by
  have h : ∃ R, (stmtFx (genArgs N E C T r 0 tx).worker acq lib).run F =
      .ok ⟨F.memory, (`barrier_acq, .region R) :: F.names, `barrier_acq :: F.fixed, F.floats⟩ := ⟨_, rfl⟩
  obtain ⟨R, hR⟩ := h
  exact ⟨by rw [acqFrame, hR], R, by rw [acqFrame, hR]⟩

theorem walk71_ge {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {lib : Ops.Library} {q : Cursor} {more : List Statement} {f g : Expr.Frame}
    (ht : q.todo = acq :: ldAcq :: sync :: more) (hsig : q.signals = []) (hp : q.pending = none)
    (ha : (stmtFx ctx acq lib).run f = .ok g)
    (hc : Expr.eval g (.binary .lt (.ident `tx) (.ident `num_ranks)) = .ok (.boolean Bool.false)) :
    (Nested.walk ctx layout q lib).run f =
      (fun _ => (g, sync :: more)) <$> Nested.check ctx layout q (sync :: more) g := by
  have hn : Macro.anyNestedList (Cursor.site q.signals) q.code = Bool.true := by
    rw [hsig]
    simp only [Cursor.code, ht, hsig]
    rfl
  unfold Nested.walk
  rw [if_pos hn, ht, hsig, hp]
  change (Nested.walkS ctx [] (Nested.check ctx layout q) acq ((ldAcq :: sync :: more) ++ [])
    (Nested.walkL ctx [] (Nested.check ctx layout q) (ldAcq :: sync :: more) []
      (Walk.leaf (Nested.check ctx layout q []) []) lib) lib).run f = _
  rw [walkS_plain' ctx [] _ lib rfl]
  show (stmtFx ctx acq lib).run f >>= _ = _
  rw [ha]
  show (Nested.walkS ctx [] (Nested.check ctx layout q) ldAcq ((sync :: more) ++ [])
    (Nested.walkL ctx [] (Nested.check ctx layout q) (sync :: more) []
      (Walk.leaf (Nested.check ctx layout q []) []) lib) lib).run g = _
  rw [ldAcq, Nested.walkS_branch_lib ctx [] _ lib rfl rfl, hc]
  show (Nested.walkL ctx [] (Nested.check ctx layout q) (sync :: more) []
    (Walk.leaf (Nested.check ctx layout q []) []) lib).run g = _
  rw [Nested.walkL]
  simp only [List.append_nil]
  rfl


/-- The eval of the patched `72` condition after the allocation. -/
theorem acq_eval {N E C T r tx : Nat} (lib : Ops.Library) (F : Expr.Frame) {t n : Nat}
    (h1 : F.names.lookup `tx = some (.integer (t : Int))) (h2 : F.names.lookup `num_ranks = some (.integer (n : Int))) :
    Expr.eval (acqFrame (genArgs N E C T r 0 tx).worker lib F) (.binary .lt (.ident `tx) (.ident `num_ranks)) =
      .ok (.boolean (decide (t < n))) := by
  obtain ⟨R, hR⟩ := (acq_run (N := N) (E := E) (C := C) (T := T) (r := r) (tx := tx) lib F).2
  rw [hR, Expr.eval, eval_ident (by simpa using h1), eval_ident (by simpa using h2)]
  · exact binary_lt (fl := F.floats)
  all_goals (intro h; cases h)


/-- The cursor after the patched `74` arrival (`tx ≥ N`). -/
noncomputable def q74ge (N E C T r tx : Nat) (lib : Ops.Library) (H : Expr.Frame) (σ' σ'' σ₄ σ₅ : DistState) : Cursor :=
  (Cursor.start (acqFrame (genArgs N E C T r 0 tx).worker lib ((q71ge H σ' σ'' σ₄).frame σ₅))
    ((bx0 Bool.true).drop 6) []).barrierNext sync 0

/-- CANDIDATE (round 13). **Patched `71`–`74`, `tx ≥ N`: the arrival of `T.sync_threads()`.**
After the `DD:70` return, the allocation of `barrier_acq` runs, the acquire branch is skipped,
and the next event is the block-barrier arrival `SyncCut.half ⟨r, [0]⟩ 128 0`. -/
theorem genK23_sync74_arrive_ge (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hge : N ≤ tx) (σ σ' σ'' σ₄ σ₅ : DistState) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next
        (.ok (q71ge (factFrame N E C A T r tx σ none) σ' σ'' σ₄)) σ₅ =
      .emitGroup ⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 0, .noValue⟩ []
        (fun _ => .ok (q74ge N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ'' σ₄ σ₅)) := by
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx,
    (program_eq_hides _ _ _ (rfl : hidesL (q71ge (factFrame N E C A T r tx σ none) σ' σ'' σ₄).signals Bool.false
      (q71ge (factFrame N E C A T r tx σ none) σ' σ'' σ₄).todo = Bool.false)).2 σ₅]
  obtain ⟨ha, R, hR⟩ := acq_run (N := N) (E := E) (C := C) (T := T) (r := r) (tx := tx) (genLib plan N E C T r 0 tx)
    ((q71ge (factFrame N E C A T r tx σ none) σ' σ'' σ₄).frame σ₅)
  have hc := acq_eval (N := N) (E := E) (C := C) (T := T) (r := r) (tx := tx) (genLib plan N E C T r 0 tx)
    ((q71ge (factFrame N E C A T r tx σ none) σ' σ'' σ₄).frame σ₅) (t := tx) (n := N) rfl rfl
  rw [decide_eq_false (by omega)] at hc
  have hrest : (Nested.resume (q71ge (factFrame N E C A T r tx σ none) σ' σ'' σ₄)
      (sync :: (bx0 Bool.true).drop 6)).rest = sync :: (bx0 Bool.true).drop 6 := rfl
  have hn : SyncCut.threadsOf (Cursor.start (acqFrame (genArgs N E C T r 0 tx).worker (genLib plan N E C T r 0 tx)
      ((q71ge (factFrame N E C A T r tx σ none) σ' σ'' σ₄).frame σ₅)) ((bx0 Bool.true).drop 6) []).names = .ok 128 := by
    rw [hR]; rfl
  have hk : SyncCut.phaseOf (Cursor.start (acqFrame (genArgs N E C T r 0 tx).worker (genLib plan N E C T r 0 tx)
      ((q71ge (factFrame N E C A T r tx σ none) σ' σ'' σ₄).frame σ₅)) ((bx0 Bool.true).drop 6) []).names = .ok 0 := by
    rw [hR]; rfl
  have hcut : (Nested.resume (q71ge (factFrame N E C A T r tx σ none) σ' σ'' σ₄) (sync :: (bx0 Bool.true).drop 6)).cutAfter
      (genArgs N E C T r 0 tx).worker (genArgs N E C T r 0 tx).signalRegion
      (acqFrame (genArgs N E C T r 0 tx).worker (genLib plan N E C T r 0 tx)
        ((q71ge (factFrame N E C A T r tx σ none) σ' σ'' σ₄).frame σ₅)) =
      .ok (.emitGroup ⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 0, .noValue⟩ []
        (fun _ => .ok (q74ge N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ'' σ₄ σ₅))) := by
    simp only [Cursor.cutAfter, hrest]
    show (Cursor.start (acqFrame (genArgs N E C T r 0 tx).worker (genLib plan N E C T r 0 tx)
      ((q71ge (factFrame N E C A T r tx σ none) σ' σ'' σ₄).frame σ₅)) ((bx0 Bool.true).drop 6) []).resolveCut
        Cursor.syncThreads (genArgs N E C T r 0 tx).worker.agent (genArgs N E C T r 0 tx).signalRegion = _
    rw [Cursor.resolveCut_syncThreads, worker_agent, genAgent, Cursor.resolveBlockBarrier_thread hn hk]
    rfl
  show ((Nested.walk _ _ (q71ge (factFrame N E C A T r tx σ none) σ' σ'' σ₄) _).run
      ((q71ge (factFrame N E C A T r tx σ none) σ' σ'' σ₄).frame σ₅) >>= fun fr =>
        (Nested.resume (q71ge (factFrame N E C A T r tx σ none) σ' σ'' σ₄) fr.2).cutAfter _ _ fr.1).toOption.getD
      .finish = _
  rw [walk71_ge (more := (bx0 Bool.true).drop 6) rfl rfl rfl ha hc]
  simp only [Nested.check, hcut, Functor.map, Except.map, bind, Except.bind]
  all_goals rfl

/-- CANDIDATE (round 13). **Patched `74`, `tx ≥ N`: the return of `T.sync_threads()`.** After the
arrival, the same statement is cut again as the wait `SyncCut.half ⟨r, [0]⟩ 128 1` (threshold
`128`); its continuation is before `DD:73` (`prefix73`). -/
theorem genK23_sync74_return_ge (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (σ σ' σ'' σ₄ σ₅ σ₆ : DistState) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next
        (.ok (q74ge N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ'' σ₄ σ₅)) σ₆ =
      .emitGroup ⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 1, .noValue⟩ []
        (fun _ => .ok ((Cursor.start ((q74ge N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none)
          σ' σ'' σ₄ σ₅).frame σ₆) ((bx0 Bool.true).drop 6) []).barrierNext sync 1)) := by
  obtain ⟨-, R, hR⟩ := acq_run (N := N) (E := E) (C := C) (T := T) (r := r) (tx := tx) (genLib plan N E C T r 0 tx)
    ((q71ge (factFrame N E C A T r tx σ none) σ' σ'' σ₄).frame σ₅)
  have hn : SyncCut.threadsOf (Cursor.start ((q74ge N E C T r tx (genLib plan N E C T r 0 tx)
      (factFrame N E C A T r tx σ none) σ' σ'' σ₄ σ₅).frame σ₆) ((bx0 Bool.true).drop 6)
      (q74ge N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ'' σ₄ σ₅).signals).names =
      .ok 128 := by
    unfold q74ge; rw [hR]; rfl
  have hk : SyncCut.phaseOf (Cursor.start ((q74ge N E C T r tx (genLib plan N E C T r 0 tx)
      (factFrame N E C A T r tx σ none) σ' σ'' σ₄ σ₅).frame σ₆) ((bx0 Bool.true).drop 6)
      (q74ge N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ'' σ₄ σ₅).signals).names =
      .ok 1 := rfl
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx,
    (program_eq_hides _ _ _ (rfl : hidesL (q74ge N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none)
      σ' σ'' σ₄ σ₅).signals Bool.false (q74ge N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none)
      σ' σ'' σ₄ σ₅).todo = Bool.false)).2 σ₆,
    next_at_site (rest := (bx0 Bool.true).drop 6) σ₆ (rfl : (q74ge N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none)
      σ' σ'' σ₄ σ₅).todo = sync :: (bx0 Bool.true).drop 6) rfl rfl rfl,
    show sync = Cursor.syncThreads from rfl, Cursor.resolveCut_syncThreads, worker_agent, genAgent,
    Cursor.resolveBlockBarrier_thread hn hk]
  rfl


/-! ### The walk of a CTA 0 thread, and the link for CTA 0 -/

/-- Round 13. **The memory premise of a CTA 0 thread's walk** (CANDIDATE, named): for `tx < N`,
the `DD:66` cell holds an integer, and every `DD:68` cell holds an integer whose int32 truncation
is not `-2^31`. -/
def K23CellsInt (N E r tx : Nat) (σ : DistState) : Prop :=
  tx < N → (∃ z, (σ.cell ⟨.global r, ⟨"num_tokens_per_rank"⟩, tx⟩).readAs .int = some z) ∧
    ∀ v < E / N, ∃ z, (σ.cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * (E / N) + v⟩).readAs .int = some z ∧
      -2^31 < (Int32.ofInt z).toInt

/-- The trace entry of the `DD:68` store of iteration `v`. -/
def st68Tr (N E r tx v : Nat) : Agent × Event :=
  (genAgent r 0 tx, .access .store ⟨.global tx, ⟨"per_expert_buffer"⟩, r * (E / N) + v⟩ .plain)

/-- The quiet middle of a CTA 0 thread's trace up to the `DD:70` arrival: for `tx < N`, the
`DD:66` store, the `DD:68` stores and the `DD:70` word release; nothing for `tx ≥ N`. -/
def k23Mid (N E r tx : Nat) : Trace :=
  if tx < N then
    (genAgent r 0 tx, .access .store ⟨.global tx, ⟨"per_rank_buffer"⟩, r * N + tx⟩ .plain) ::
      ((List.range (E / N)).map (st68Tr N E r tx) ++
        [(genAgent r 0 tx, BlocksCut.wordRelease (view r "barrier_signal" [N]).base 1 r tx)])
  else []

theorem k23Mid_quiet (N E r tx : Nat) : ∀ y ∈ k23Mid N E r tx, k23Count y = Bool.false := by
  intro y hy
  unfold k23Mid at hy
  split at hy
  · simp only [List.mem_cons, List.mem_append, List.mem_map, List.not_mem_nil, or_false] at hy
    rcases hy with h | ⟨v, -, h⟩ | h
    · rw [h]; rfl
    · rw [← h]; rfl
    · rw [h]; rfl
  · cases hy

/-- The patched `74` events of a CTA 0 thread with `tx ≥ N`; none (not yet walked) for `tx < N`. -/
def k23Sync (N r tx : Nat) : Trace :=
  if tx < N then [] else
    [(genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 0), (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 1)]

/-- The walked trace of a CTA 0 thread (round 13): through the `DD:70` return for `tx < N`, and
through the patched `74` return for `tx ≥ N`. -/
def k23Own2 (N E r tx : Nat) : Trace := k23Own N r tx (k23Mid N E r tx) ++ k23Sync N r tx

/-- CANDIDATE (round 13). **The walked trace keeps the discipline under `K23Roster`**: for
`tx ≥ N`, the patched `74` arrival is the thread's first on its CTA's phase object, and the return
waits for `128`, the roster's size, after it. -/
theorem k23Own2_disc {P : Type} {l : Launch P} {N E r tx : Nat} (hr : r < N) (htx : tx < 128)
    (hro : K23Roster N l) : RosterDiscipline l (k23Own2 N E r tx) := by
  by_cases hlt : tx < N
  · rw [k23Own2, k23Sync, if_pos hlt, List.append_nil]
    exact k23Own_disc hr htx hro (k23Mid_quiet N E r tx)
  rw [k23Own2, k23Sync, k23Mid, if_neg hlt, if_neg hlt]
  obtain ⟨⟨L0, h0, l0, n0, i0, m0⟩, hb⟩ := hro
  obtain ⟨L1, h1, l1, n1, i1, m1⟩ := hb r 0 hr (Nat.succ_pos N)
  have a0 := m0 r tx hr htx
  have a1 := m1 tx htx
  apply RosterDiscipline.of_entries
  intro i hi c hc
  simp [k23Own] at hi
  interval_cases i
  all_goals
    simp [k23Own, BlocksCut.half, SyncCut.half, Event.bump?, Trace.arrivals]
  all_goals
    intros
    subst_vars
    simp_all [BlocksCut.counter, SyncCut.phaseObject, Counter.IsBarrier]

/-- CANDIDATE (round 13). **`genK23_cta0_run_ge70` through the patched `74` return**, as one run
of the thread's own events (`tx ≥ N`, under `K23Sizes` only). -/
theorem genK23_cta0_run_ge74 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hge : N ≤ tx)
    {p : Cursor} (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p))
    (σ σ' σ'' σ₄ σ₅ σ₆ : DistState) :
    ∃ pc', OwnPath (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (.ok p)
      [(σ, ⟨genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0, .noValue⟩),
       (σ', ⟨genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1, .noValue⟩),
       (σ'', arr70Ev N r tx), (σ₄, ret70Ev N r tx),
       (σ₅, ⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 0, .noValue⟩),
       (σ₆, ⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 1, .noValue⟩)] pc' := by
  obtain ⟨h1, h2, h3⟩ := genK23_cta0_dd70_ge plan env σ₀ hS hr htx hge hs σ σ' σ''
  have h4 := genK23_dd70_return_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σ'' σ₄
  have h5 := genK23_sync74_arrive_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hge σ σ' σ'' σ₄ σ₅
  have h6 := genK23_sync74_return_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σ'' σ₄ σ₅ σ₆
  exact ⟨_, .cons h1 (fun _ => rfl) rfl (.cons h2 (fun _ => rfl) rfl (.cons h3 (fun _ => rfl) rfl
    (.cons h4 (fun _ => rfl) rfl (.cons h5 (fun _ => rfl) rfl (.cons h6 (fun _ => rfl) rfl (.nil _))))))⟩

/-- Round 13. **The run of `genK23_cta0_run_ge74` has the trace `k23Own2`.** -/
theorem pathTrace_run_ge74 (N E r tx : Nat) (hge : N ≤ tx) (σ σ' σ'' σ₄ σ₅ σ₆ : DistState) :
    pathTrace [(σ, ⟨genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0, .noValue⟩),
       (σ', ⟨genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1, .noValue⟩),
       (σ'', arr70Ev N r tx), (σ₄, ret70Ev N r tx),
       (σ₅, ⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 0, .noValue⟩),
       (σ₆, ⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 1, .noValue⟩)] = k23Own2 N E r tx := by
  rw [k23Own2, k23Sync, k23Mid, if_neg (by omega), if_neg (by omega)]
  rfl

theorem genK23_next_error (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (e : String) (σ : DistState) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next (.error e) σ = .finish := by
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx]; rfl

/-- Round 15. `genK23_uwalk_iters` under any premise `G` that implies `K23CellsInt`. -/
theorem genK23_uwalk_itersG (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} {G : DistState → Prop}
    (hGC : ∀ σ, G σ → K23CellsInt N E r tx σ) (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hE : E < 2^31)
    (σ σ' σ'' : DistState) (z66 : Int) {R : List Statement} {tl : Trace}
    (hk : ∀ vl wl σl, vl < E / N → -2^31 < wl → wl < 2^31 →
      UWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G
        (.ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σl) vl [rb68 wl] [] R)) tl) :
    ∀ (vs : List Nat) (v : Nat) (w : Int) (σa : DistState), v < E / N → -2^31 < w → w < 2^31 →
      (∀ v' ∈ vs, v' < E / N) →
      UWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G
        (.ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σa) v [rb68 w] vs R))
        (vs.map (st68Tr N E r tx) ++ tl)
  | [], v, w, σa, hv, hw0, hw1, _ => hk v w σa hv hw0 hw1
  | v' :: vs, v, w, σa, hv, hw0, hw1, hvs => by
    have hv' : v' < E / N := hvs v' (List.mem_cons_self ..)
    refine .cons (fun _ h => by cases h) (fun σ₁ hG => ?_) (fun σ₁ e k _ hG hn => ?_)
    · obtain ⟨z, hz, hw⟩ := (hGC _ hG hlt).2 v' hv'
      exact ⟨_, _, genK23_dd68_next_cell plan env σ₀ hr htx hlt hE σ σ' σ'' σa σ₁ hv hv' hw0 hw1 hz hw, rfl, rfl⟩
    · obtain ⟨z, hz, hw⟩ := (hGC _ hG hlt).2 v' hv'
      rw [genK23_dd68_next_cell plan env σ₀ hr htx hlt hE σ σ' σ'' σa σ₁ hv hv' hw0 hw1 hz hw] at hn
      cases hn
      exact genK23_uwalk_itersG plan env σ₀ hGC hr htx hlt hE σ σ' σ'' z66 hk vs v' _ σ₁ hv' hw (Int32.toInt_lt _)
        (fun x hx => hvs x (List.mem_cons_of_mem _ hx))

/-- Round 13. **The `DD:67` iterations after the first, as a uniform walk** (CTA 0, `tx < N`). -/
theorem genK23_uwalk_iters (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hE : E < 2^31)
    (σ σ' σ'' : DistState) (z66 : Int) {R : List Statement} {tl : Trace}
    (hk : ∀ vl wl σl, vl < E / N → -2^31 < wl → wl < 2^31 →
      UWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23CellsInt N E r tx)
        (.ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σl) vl [rb68 wl] [] R)) tl) :
    ∀ (vs : List Nat) (v : Nat) (w : Int) (σa : DistState), v < E / N → -2^31 < w → w < 2^31 →
      (∀ v' ∈ vs, v' < E / N) →
      UWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23CellsInt N E r tx)
        (.ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σa) v [rb68 w] vs R))
        (vs.map (st68Tr N E r tx) ++ tl) :=
  genK23_uwalk_itersG plan env σ₀ (fun _ h => h) hr htx hlt hE σ σ' σ'' z66 hk

/-- The cursor of a CTA 0 thread with `tx < N` after the `DD:70` return, before patched `71`. -/
def q71lt (H : Expr.Frame) (σ' σ₂ σ₃ : DistState) (x : Expr.Scalar) (σ₄ : DistState) : Cursor :=
  ((Cursor.start ((q70lt H σ' σ₂ σ₃ x).frame σ₄) (bx0 Bool.true).tail.tail.tail []).rendezvousNext dd70
    `barrier_signal 3).withWords `barrier_signal 0

/-- Round 15. `genK23_uwalk_lt_tl` under any premise `G` that implies `K23CellsInt`. -/
theorem genK23_uwalk_lt_tlG (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} {G : DistState → Prop}
    (hGC : ∀ σ, G σ → K23CellsInt N E r tx σ) (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hlt : tx < N)
    (hNE : N ≤ E) {p : Cursor}
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p))
    (tl : Trace) (hk : ∀ σ σ' σ₂ σ₃ σ₄ x, UWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx)
      G (.ok (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄)) tl) :
    UWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (.ok p)
      (k23Own N r tx (k23Mid N E r tx) ++ tl) := by
  have hE : E < 2^31 := hS.2.2.1
  have hk0 : 0 < E / N := Nat.div_pos hNE hS.1
  have e : k23Own N r tx (k23Mid N E r tx) ++ tl =
      (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0) ::
      (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1) ::
      (genAgent r 0 tx, .access .store ⟨.global tx, ⟨"per_rank_buffer"⟩, r * N + tx⟩ .plain) ::
      st68Tr N E r tx 0 :: ((List.range (E / N)).tail.map (st68Tr N E r tx) ++
        ((genAgent r 0 tx, BlocksCut.wordRelease (view r "barrier_signal" [N]).base 1 r tx) ::
         (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 2) ::
         (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3) :: tl)) := by
    rw [k23Own, k23Mid, if_pos hlt, range_cons hk0]
    simp
  rw [e]
  have hc := fun σ σ' => genK23_cta0_chain k23ScalarPin plan env σ₀ hS hr htx hs σ σ' σ'
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, (hc σ σ).1, rfl, rfl⟩)
    (fun σ e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ).1)
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ' _ => ⟨_, _, (hc σ σ').2.1, rfl, rfl⟩)
    (fun σ' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ').2.1)
  refine .cons (fun _ h => by cases h) (fun σ'' hG => ?_) (fun σ'' e k _ hG hn => ?_)
  · obtain ⟨z, hz⟩ := (hGC _ hG hlt).1
    exact ⟨_, _, genK23_dd66_next plan env σ₀ hr htx hlt σ σ' σ'' hz, rfl, rfl⟩
  obtain ⟨z66, hz66⟩ := (hGC _ hG hlt).1
  cases hn.symm.trans (genK23_dd66_next plan env σ₀ hr htx hlt σ σ' σ'' hz66)
  have h0 : ∀ σ₁ : DistState, G σ₁ → ∃ z,
      (σ₁.cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * (E / N)⟩).readAs .int = some z ∧
        -2^31 < (Int32.ofInt z).toInt := fun σ₁ hG => by
    obtain ⟨z, hz, hw⟩ := (hGC _ hG hlt).2 0 hk0
    exact ⟨z, by simpa using hz, hw⟩
  refine .cons (fun _ h => by cases h) (fun σ₁ hG => ?_) (fun σ₁ e k _ hG hn => ?_)
  · obtain ⟨z, hz, hw⟩ := h0 σ₁ hG
    exact ⟨_, _, genK23_cta0_dd67_st plan env σ₀ (C := C) (A := A) (T := T) (z66 := z66) hr htx hlt hNE hE
      (q65 (factFrame N E C A T r tx σ none) σ') rfl σ σ' σ'' σ₁ hz hw, rfl, rfl⟩
  obtain ⟨z, hz, hw⟩ := h0 σ₁ hG
  rw [genK23_cta0_dd67_st plan env σ₀ (C := C) (A := A) (T := T) (z66 := z66) hr htx hlt hNE hE
      (q65 (factFrame N E C A T r tx σ none) σ') rfl σ σ' σ'' σ₁ hz hw] at hn
  cases hn
  refine genK23_uwalk_itersG plan env σ₀ hGC hr htx hlt hE σ σ' σ'' z66 (fun vl wl σl hvl hwl0 hwl1 => ?_)
    (List.range (E / N)).tail 0 _ σ₁ hk0 hw (Int32.toInt_lt _)
    (fun x hx => List.mem_range.1 (List.mem_of_mem_tail hx))
  have h5 := fun σr => genK23_dd68_last_lt plan env σ₀ (C := C) (A := A) (T := T) hr htx hlt hE σ σ' σ'' σl σr
    hvl hwl0 hwl1 (z66 := z66)
  refine .cons (fun _ h => by simp [BlocksCut.wordRelease] at h) (fun σr _ => ⟨_, _, h5 σr, rfl, rfl⟩)
    (fun σr e k _ _ hn => ?_)
  cases hn.symm.trans (h5 σr)
  have h6 := fun σa => genK23_dd70_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt σ σ' σl σa
    (.integer (Int32.ofInt z66).toInt) (bx0 Bool.true).tail.tail.tail
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σa _ => ⟨_, _, h6 σa, rfl, rfl⟩)
    (fun σa e k _ _ hn => ?_)
  cases hn.symm.trans (h6 σa)
  have h7 := fun σb => genK23_dd70_return_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σl σa σb
    (.integer (Int32.ofInt z66).toInt)
  exact .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σb _ => ⟨_, _, h7 σb, rfl, rfl⟩)
    (fun σb e k _ _ hn => by cases hn.symm.trans (h7 σb); exact hk σ σ' σl σa σb _)

/-- Round 14. **`genK23_uwalk_lt` with a continuation**: the walk through the `DD:70` return,
followed by any walk `tl` of the cursor `q71lt` before patched `71`. -/
theorem genK23_uwalk_lt_tl (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hlt : tx < N)
    (hNE : N ≤ E) {p : Cursor}
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p))
    (tl : Trace) (hk : ∀ σ σ' σ₂ σ₃ σ₄ x, UWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx)
      (K23CellsInt N E r tx) (.ok (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄)) tl) :
    UWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23CellsInt N E r tx) (.ok p)
      (k23Own N r tx (k23Mid N E r tx) ++ tl) :=
  genK23_uwalk_lt_tlG plan env σ₀ (fun _ h => h) hS hr htx hlt hNE hs tl hk

/-- CANDIDATE (round 13). **CTA 0, `tx < N`: the uniform walk from the start cursor through the
`DD:70` return**, with trace `k23Own N r tx (k23Mid N E r tx)`, under the memory premise
`K23CellsInt` (and `K23Sizes`, `N ≤ E`). -/
theorem genK23_uwalk_lt (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hlt : tx < N)
    (hNE : N ≤ E) {p : Cursor}
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p)) :
    UWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23CellsInt N E r tx) (.ok p)
      (k23Own N r tx (k23Mid N E r tx)) := by
  have h := genK23_uwalk_lt_tl plan env σ₀ hS hr htx hlt hNE hs [] (fun _ _ _ _ _ _ => .nil _)
  rwa [List.append_nil] at h

/-- Round 15. `genK23_uwalk_ge` under any premise `G`, followed by any walk `tl` of the cursor after
the patched `74` return. -/
theorem genK23_uwalk_geG (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} {G : DistState → Prop} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hge : N ≤ tx)
    {p : Cursor} (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p))
    (tl : Trace) (hk : ∀ σ σ' σ'' σ₄ σ₅ σ₆, UWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G
      (.ok ((Cursor.start ((q74ge N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none)
        σ' σ'' σ₄ σ₅).frame σ₆) ((bx0 Bool.true).drop 6) []).barrierNext sync 1)) tl) :
    UWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (.ok p)
      (k23Own2 N E r tx ++ tl) := by
  rw [k23Own2, k23Sync, k23Mid, if_neg (by omega), if_neg (by omega)]
  have hc := fun σ σ' σ'' => genK23_cta0_dd70_ge plan env σ₀ hS hr htx hge hs σ σ' σ''
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, (hc σ σ σ).1, rfl, rfl⟩)
    (fun σ e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ σ).1)
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ' _ => ⟨_, _, (hc σ σ' σ').2.1, rfl, rfl⟩)
    (fun σ' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ' σ').2.1)
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ'' _ => ⟨_, _, (hc σ σ' σ'').2.2, rfl, rfl⟩)
    (fun σ'' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ' σ'').2.2)
  have h4 := fun σb => genK23_dd70_return_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σ'' σb
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ₄ _ => ⟨_, _, h4 σ₄, rfl, rfl⟩)
    (fun σ₄ e k _ _ hn => ?_)
  cases hn.symm.trans (h4 σ₄)
  have h5 := fun σ₅ => genK23_sync74_arrive_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hge σ σ' σ'' σ₄ σ₅
  refine .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ₅ _ => ⟨_, _, h5 σ₅, rfl, rfl⟩)
    (fun σ₅ e k _ _ hn => ?_)
  cases hn.symm.trans (h5 σ₅)
  have h6 := fun σ₆ => genK23_sync74_return_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σ'' σ₄ σ₅ σ₆
  exact .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ₆ _ => ⟨_, _, h6 σ₆, rfl, rfl⟩)
    (fun σ₆ e k _ _ hn => by cases hn.symm.trans (h6 σ₆); exact hk σ σ' σ'' σ₄ σ₅ σ₆)

/-- CANDIDATE (round 13). **CTA 0, `tx ≥ N`: the uniform walk from the start cursor through the
patched `74` return** (`k23Mid` is empty): the `DD:61` and `DD:70` rendezvous events, then the
`T.sync_threads()` arrival and return of patched `74`. -/
theorem genK23_uwalk_ge (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hge : N ≤ tx)
    {p : Cursor} (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p)) :
    UWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23CellsInt N E r tx) (.ok p)
      (k23Own2 N E r tx) := by
  have h := genK23_uwalk_geG (G := K23CellsInt N E r tx) plan env σ₀ hS hr htx hge hs [] (fun _ _ _ _ _ _ => .nil _)
  rwa [List.append_nil] at h

/-- Round 13. Every start of a CTA 0 thread walks `k23Own2 N E r tx`: an `.ok`
start by `genK23_uwalk_lt`/`genK23_uwalk_ge`, an `.error` start stops at once. -/
theorem genK23_uwalk (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hNE : N ≤ E)
    (pc : Except String Cursor)
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some pc) :
    UWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23CellsInt N E r tx) pc
      (k23Own2 N E r tx) := by
  cases pc with
  | error e => exact .stop fun σ _ => genK23_next_error plan env σ₀ hr htx e σ
  | ok p =>
    by_cases hlt : tx < N
    · rw [k23Own2, k23Sync, if_pos hlt, List.append_nil]
      exact genK23_uwalk_lt plan env σ₀ hS hr htx hlt hNE hs
    · exact genK23_uwalk_ge plan env σ₀ hS hr htx (by omega) hs

theorem genK23_threads (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState) (N E C A T : Nat) :
    ∀ b, ((genK23Launch plan env σ₀ N E C A T).start b).isSome → ∃ c g t, b = .thread c g t := by
  intro b hb
  obtain ⟨pc, hpc⟩ := Option.isSome_iff_exists.1 hb
  obtain ⟨r, bx, tx, -, -, -, rfl⟩ := genK23_start_some hpc
  exact ⟨_, _, _, rfl⟩

/-- CANDIDATE (round 13). **Gap (c), the run-to-trace link for CTA 0.** In every run of the
generated launch from an initial configuration in which every reachable memory satisfies the
named memory premise `K23CellsInt` of thread `(r, tx)`, the entries of the CTA 0 thread `tx < 128`
of rank `r < N` are a prefix of its walked trace `k23Own2 N E r tx`, or extend it (the thread ran
past the walked events: past the `DD:70` return for `tx < N`, past the patched `74` return for
`tx ≥ N`). -/
theorem genK23_cta0_link (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hNE : N ≤ E)
    {σ : DistState}
    (hG : ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      K23CellsInt N E r tx c.mem)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f) :
    ownOf (genAgent r 0 tx) f.trace <+: k23Own2 N E r tx ∨
      k23Own2 N E r tx <+: ownOf (genAgent r 0 tx) f.trace :=
  (Run.k23_ownWalk (genK23_threads plan env σ₀ N E C A T)
    (fun pc hs => genK23_uwalk plan env σ₀ hS hr htx hNE pc hs) hG run).1

/-- Agents of CTA 0. -/
def cta0Agent : Agent → Bool
  | .thread ⟨_, [0]⟩ _ _ => Bool.true
  | _ => Bool.false

/-- CANDIDATE (round 13). **Gap (c), the CTA 0 part of `rosters`, on the walked events.** In
every run in which no CTA 0 thread has run past its walked trace (`hin`: its entries are a prefix
of `k23Own2`; by `genK23_cta0_link` the only other case is that they extend it), the entries of
CTA 0 keep the roster discipline under `K23Roster`. Not covered: runs in which a CTA 0 thread ran
past its walked events, and the CTAs `bx ≥ 1` (`K23BxRestRoster`). -/
theorem genK23_cta0_rosters (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T))
    {σ : DistState} {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hin : ∀ r tx, r < N → tx < 128 →
      ownOf (genAgent r 0 tx) f.trace <+: k23Own2 N E r tx) :
    RosterDiscipline (genK23Launch plan env σ₀ N E C A T) (f.trace.filter fun y => cta0Agent y.1) := by
  apply RosterDiscipline.of_actors
  intro a
  have hff : (f.trace.filter fun y => cta0Agent y.1).filter (fun y => decide (y.1 = a)) =
      if cta0Agent a then ownOf a f.trace else [] := by
    rw [List.filter_filter]
    split
    · exact List.filter_congr (fun y _ => by by_cases e : y.1 = a <;> simp_all)
    · exact List.filter_eq_nil_iff.2 (fun y _ => by by_cases e : y.1 = a <;> simp_all)
  rw [hff]
  cases hs : (genK23Launch plan env σ₀ N E C A T).start a with
  | none =>
    have := (Run.k23_ownWalk (G := fun _ => True) (tr := []) (genK23_threads plan env σ₀ N E C A T)
      (fun pc h => by rw [hs] at h; cases h) (fun _ _ _ => trivial) run).2 hs
    split
    · rw [this]; exact RosterDiscipline.of_quiet (by simp)
    · exact RosterDiscipline.of_quiet (by simp)
  | some pc =>
    obtain ⟨r, bx, tx, hr, -, htx, rfl⟩ := genK23_start_some hs
    cases bx with
    | zero =>
      have e : cta0Agent (genAgent r 0 tx) = Bool.true := rfl
      rw [if_pos e]
      exact (k23Own2_disc hr htx hro).of_prefix (hin r tx hr htx)
    | succ b =>
      have e : cta0Agent (genAgent r (b + 1) tx) = Bool.false := rfl
      rw [if_neg (by simp [e])]
      exact RosterDiscipline.of_quiet (by simp)

/-! ## Round 14: patched `71`–`74` for `tx < N`, and the walk through patched `74` -/

def acqRegion (N E C T r tx : Nat) : Expr.Region :=
  { base := ⟨.local ⟨r, [0]⟩ tx, ⟨(genArgs N E C T r 0 tx).worker.storage `barrier_acq⟩, 0⟩,
    axes := Expr.denseAxes [1], dtype := .int, int64 := Bool.false }

/-- Round 14. **The region of `barrier_acq` is thread-private**: the patched `71` allocation
binds `barrier_acq` to one int32 cell in the `local` space of the thread (CTA `⟨r, [0]⟩`, thread
`tx`), the region that `acq_run` left existential. -/
theorem acqFrame_eq {N E C T r tx : Nat} (lib : Ops.Library) (F : Expr.Frame) :
    acqFrame (genArgs N E C T r 0 tx).worker lib F =
      ⟨F.memory, (`barrier_acq, .region (acqRegion N E C T r tx)) :: F.names, `barrier_acq :: F.fixed, F.floats⟩ := rfl

def ld72Args : List Argument := [.pos (.index `barrier_signal [.atIndex (.ident `tx)]),
  .pos (.index `barrier_acq [.atIndex (.integer 0)]),
  .keyword `sem (.string "acquire"), .keyword `scope (.string "sys")]
def ld72 : Statement := .invoke `T.ld ld72Args
theorem ldAcq_eq : ldAcq = .branch (.binary .lt (.ident `tx) (.ident `num_ranks)) [ld72] [] := rfl

theorem select_dense1 {v : Expr.Region} {N : Nat} {i : Int} (ha : v.axes = Expr.denseAxes [N])
    (hi0 : 0 ≤ i) (hi : i < N) :
    v.select [.point i] = .ok {v with base := {v.base with offset := v.base.offset + i.toNat}, axes := []} := by
  obtain ⟨b, ax, dt, i64⟩ := v
  simp only at ha
  subst ha
  simp [Expr.Region.select, Expr.denseAxes, hi0, hi, bind, Except.bind, pure, Except.pure]

open private scaleArg? ncDefaultsOK from VeriTile.TileLang.DSL.Accepted in
/-- `T.ld(src, dst[…], sem="acquire", scope="sys")` with a resolved source, a thread-private
destination and a resolved own-rank source address. -/
theorem resolveLd_acq_eq {q : Cursor} {c : Cta} {w t : Nat} {sn dn : Name} {scs dcs : List Index}
    {rs rd : Expr.Region} {p : Addr} {e : Event}
    (hd : q.memCell (.index dn dcs) = .ok rd) (hds : rd.base.space = .local c t)
    (hs : q.memCell (.index sn scs) = .ok rs) (hp : MemCut.peer (.thread c w t) q.names rs.base none = .ok p)
    (hl : Mem.lower (MemCut.sourceOf q.names) (.ld Bool.false) "sys" "acquire" (MemCut.args (.thread c w t) p) =
      some (.lanes [[e]])) :
    q.resolveLd (.thread c w t) [.pos (.index sn scs), .pos (.index dn dcs), .keyword `sem (.string "acquire"),
        .keyword `scope (.string "sys")] =
      .ok (.emitGroup ⟨.thread c w t, e, .noValue⟩ [] fun
        | [some cell] => do
          let v ← MemCut.loadValue cell
          return {q with todo := .assign (.index dn dcs) v :: q.todo}
        | _ => .error "expected a single ld result") := by
  let args : List Argument := [.pos (.index sn scs), .pos (.index dn dcs), .keyword `sem (.string "acquire"),
    .keyword `scope (.string "sys")]
  have hb : (TileSignature.binds ⟨[`src, `value, `scope, `sem, `na, `nc, `src_pe], 2, 7⟩ args &&
      ncDefaultsOK args) = Bool.true := rfl
  have h0 : scaleArg? args `src 0 = some (.index sn scs) := rfl
  have h1 : scaleArg? args `value 1 = some (.index dn dcs) := rfl
  have h2 : scaleArg? args `scope 2 = some (.string "sys") := rfl
  have h3 : scaleArg? args `sem 3 = some (.string "acquire") := rfl
  have h4 : scaleArg? args `na 4 = none := rfl
  have h5 : scaleArg? args `nc 5 = none := rfl
  have h6 : scaleArg? args `src_pe 6 = none := rfl
  have hsp : (rd.base.space == .local c t) = Bool.true := by rw [hds]; simp
  unfold Cursor.resolveLd
  simp only [args] at hb h0 h1 h2 h3 h4 h5 h6
  simp only [hb, h0, h1, h2, h3, h4, h5, h6, Option.getD_some, MemCut.naLiteral, hd, hs, hsp, hp, hl,
    Cursor.peArg, bind, Except.bind, pure, Except.pure, if_true]
  rfl

/-- The patched `73` acquire load event of thread `(r, tx)`, `tx < N`. -/
def ld72Ev (r tx : Nat) : Event := .access .load ⟨.global r, ⟨"barrier_signal"⟩, tx⟩ (.atomic .sys .acquire)

open private integer from VeriTile.TileLang.DSL.Expr in
theorem subscripts_zero (f : Expr.Frame) : Expr.subscripts f [.atIndex (.integer 0)] = .ok [.point 0] := by
  rw [Expr.subscripts]
  simp [Expr.eval, integer, Cursor.subscripts_nil, bind, Except.bind, pure, Except.pure]

/-- CANDIDATE (round 14). **The patched `73` load cut resolves** (`tx < N`): one acquire, system
scope load of `barrier_signal[tx]` on the thread's own rank, whose continuation assigns the
returned int32 to the thread-private cell `barrier_acq[0]`, or fails. -/
theorem ld72_ok {N E C A T r tx : Nat} (hlt : tx < N) (lib : Ops.Library) (σ σ' σ₂ σ₃ σ₄ σ₅ : DistState)
    (x : Expr.Scalar) (rest : List Statement) :
    (Cursor.start (acqFrame (genArgs N E C T r 0 tx).worker lib
        ((q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄).frame σ₅)) rest []).resolveLd
        (genAgent r 0 tx) ld72Args =
      .ok (.emitGroup ⟨genAgent r 0 tx, ld72Ev r tx, .noValue⟩ [] fun
        | [some cell] => do
          let v ← MemCut.loadValue cell
          return {(Cursor.start (acqFrame (genArgs N E C T r 0 tx).worker lib
            ((q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄).frame σ₅)) rest []) with
            todo := .assign (.index `barrier_acq [.atIndex (.integer 0)]) v :: rest}
        | _ => .error "expected a single ld result") := by
  rw [acqFrame_eq]
  refine (resolveLd_acq_eq
    (rd := {(acqRegion N E C T r tx) with base := {(acqRegion N E C T r tx).base with
      offset := (acqRegion N E C T r tx).base.offset + (0 : Int).toNat}, axes := []})
    (rs := {(view r "barrier_signal" [N]) with base := {(view r "barrier_signal" [N]).base with
      offset := (view r "barrier_signal" [N]).base.offset + (tx : Int).toNat}, axes := []})
    (Cursor.memCell_eq (by simp) rfl rfl
      (subscripts_zero _)
      (select_dense1 (N := 1) rfl (by omega) (by omega)) rfl rfl rfl) rfl
    (Cursor.memCell_eq (by simp) rfl rfl (Cursor.subscripts_ident rfl (Cursor.subscripts_nil _))
      (select_dense1 (N := N) rfl (by omega) (by omega)) rfl rfl rfl)
    (p := {(view r "barrier_signal" [N]).base with offset := (view r "barrier_signal" [N]).base.offset + (tx : Int).toNat})
    (by simp [MemCut.peer, view, Agent.rankOf]) rfl).trans ?_
  simp only [view, Nat.zero_add]
  rfl

/-- Round 14. **Patched `71`–`72`, `tx < N`**: the allocation runs, the branch is taken, and the
walk stops before the `T.ld` acquire of patched `73`. -/
theorem walk71_lt {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {lib : Ops.Library} {q : Cursor} {more : List Statement} {f g : Expr.Frame}
    (ht : q.todo = acq :: ldAcq :: sync :: more) (hsig : q.signals = []) (hp : q.pending = none)
    (ha : (stmtFx ctx acq lib).run f = .ok g)
    (hc : Expr.eval g (.binary .lt (.ident `tx) (.ident `num_ranks)) = .ok (.boolean Bool.true)) :
    (Nested.walk ctx layout q lib).run f =
      (fun _ => (g, ld72 :: sync :: more)) <$> Nested.check ctx layout q (ld72 :: sync :: more) g := by
  have hn : Macro.anyNestedList (Cursor.site q.signals) q.code = Bool.true := by
    rw [hsig]
    simp only [Cursor.code, ht, hsig]
    rfl
  unfold Nested.walk
  rw [if_pos hn, ht, hsig, hp]
  change (Nested.walkS ctx [] (Nested.check ctx layout q) acq ((ldAcq :: sync :: more) ++ [])
    (Nested.walkL ctx [] (Nested.check ctx layout q) (ldAcq :: sync :: more) []
      (Walk.leaf (Nested.check ctx layout q []) []) lib) lib).run f = _
  rw [walkS_plain' ctx [] _ lib rfl]
  show (stmtFx ctx acq lib).run f >>= _ = _
  rw [ha]
  show (Nested.walkS ctx [] (Nested.check ctx layout q) ldAcq ((sync :: more) ++ [])
    (Nested.walkL ctx [] (Nested.check ctx layout q) (sync :: more) []
      (Walk.leaf (Nested.check ctx layout q []) []) lib) lib).run g = _
  rw [ldAcq, Nested.walkS_branch_lib ctx [] _ lib rfl rfl, hc]
  show (Nested.walkL ctx [] (Nested.check ctx layout q) [ld72] ((sync :: more) ++ [])
    (Nested.walkL ctx [] (Nested.check ctx layout q) (sync :: more) []
      (Walk.leaf (Nested.check ctx layout q []) []) lib) lib).run g = _
  simp only [Nested.walkL, List.append_nil, List.nil_append]
  show (Nested.walkS ctx [] (Nested.check ctx layout q) (.invoke `T.ld ld72Args) (sync :: more) _ lib).run g = _
  simp only [Nested.walkS, Nested.plain]
  rw [if_pos (show Cursor.site [] (Statement.invoke `T.ld ld72Args) = Bool.true from rfl)]
  rfl

/-- The next event after the patched `71` allocation for `tx < N`: the patched `73` load cut. -/
theorem next72_lt {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {lib : Ops.Library} {q : Cursor} {more : List Statement} {g : Expr.Frame} (σ : DistState)
    (ht : q.todo = acq :: ldAcq :: sync :: more) (hsig : q.signals = []) (hp : q.pending = none)
    (hterm : q.terminal = none)
    (ha : (stmtFx ctx acq lib).run (q.frame σ) = .ok g)
    (hc : Expr.eval g (.binary .lt (.ident `tx) (.ident `num_ranks)) = .ok (.boolean Bool.true)) :
    (Nested.program ctx layout lib).next (.ok q) σ =
      ((Cursor.start g (sync :: more) []).resolveLd ctx.agent ld72Args).toOption.getD .finish := by
  have hcut : (Nested.resume q (ld72 :: sync :: more)).cutAfter ctx layout g =
      (Cursor.start g (sync :: more) []).resolveLd ctx.agent ld72Args := by
    simp only [Cursor.cutAfter, Nested.resume, hterm, Cursor.rest, hsig]
    show (Cursor.start g (sync :: more) []).resolveCut ld72 ctx.agent layout = _
    exact Cursor.resolveCut_ld _ _ _ _
  show ((Nested.walk ctx layout q lib).run (q.frame σ) >>= fun fr =>
      (Nested.resume q fr.2).cutAfter ctx layout fr.1).toOption.getD .finish = _
  rw [walk71_lt ht hsig hp ha hc]
  simp only [Nested.check, hcut]
  rcases hres : (Cursor.start g (sync :: more) []).resolveLd ctx.agent ld72Args with e | n
  · rfl
  · simp only [Functor.map, Except.map, bind, Except.bind]
    rw [hcut, hres]

open private binary negate int32 signed intOf from VeriTile.TileLang.DSL.Expr in
theorem eval_literal {f : Expr.Frame} {i : Int} (h0 : -2^31 ≤ i) (h1 : i < 2^31) :
    Expr.eval f (MemCut.literal i) = .ok (.integer i) := by
  unfold MemCut.literal
  split
  · rename_i hi
    rw [eval_int (by omega), Int.toNat_of_nonneg hi]
  · rename_i hi
    generalize hm : (-i - 1).toNat = m
    have hmi : (m : Int) = -i - 1 := by rw [← hm]; exact Int.toNat_of_nonneg (by omega)
    have d0 : m < 2147483648 := by omega
    have e1 : (m : Int) ≤ 2147483648 := by omega
    have e2 : -(m : Int) < 2147483648 := by omega
    have e5 : -(m : Int) - 1 = i := by omega
    simp only [Expr.eval]
    simp [d0, e1, e2, e5, negate, int32, binary, signed, intOf, bind, Except.bind, pure, Except.pure]
    all_goals omega

/-- The patched `73` result assignment. -/
def asg73 (v : Value) : Statement := .assign (.index `barrier_acq [.atIndex (.integer 0)]) v

open private Expr.assign Expr.lookupView Expr.narrow from VeriTile.TileLang.DSL.Expr in
theorem asg73_run {ctx : Worker} {lib : Ops.Library} {F : Expr.Frame} {N E C T r tx : Nat} {i : Int}
    (h0 : -2^31 ≤ i) (h1 : i < 2^31)
    (hl : F.names.lookup `barrier_acq = some (.region (acqRegion N E C T r tx))) :
    ∃ m, (stmtsFx ctx [asg73 (MemCut.literal i)] lib).run F = .ok {F with memory := m} := by
  have he : Expr.eval F (MemCut.literal i) = .ok (.integer i) := eval_literal h0 h1
  have hs : stmtFx ctx (asg73 (MemCut.literal i)) lib = stepFx (asg73 (MemCut.literal i)) := by
    unfold asg73 MemCut.literal; split <;> rfl
  rw [show (stmtsFx ctx [asg73 (MemCut.literal i)] lib).run F =
      ((stmtFx ctx (asg73 (MemCut.literal i)) lib).run F >>= (stmtsFx ctx [] lib).run) from rfl, hs,
    show (stepFx (asg73 (MemCut.literal i))).run F = Expr.step F (asg73 (MemCut.literal i)) from rfl]
  rw [asg73, Expr.step, he]
  simp [Expr.assign, Expr.lookupView, hl, Expr.subscripts, Expr.eval, acqRegion, Expr.Region.select,
    Expr.denseAxes, bind, Except.bind, pure, Except.pure]
  exact ⟨_, rfl⟩

/-- Round 14. The next event of a cursor whose local prefix has no nested site: run the prefix,
then resolve the site after it. -/
theorem next_flat {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {lib : Ops.Library} {p : Cursor} {code rest : List Statement} {s : Statement} (σ : DistState)
    {H : Expr.Frame}
    (hcode : p.code = code) (hrest : p.rest = s :: rest) (hs : Cursor.site p.signals s = Bool.true)
    (hn : Macro.anyNestedList (Cursor.site p.signals) code = Bool.false)
    (hp : p.pending = none) (hterm : p.terminal = none)
    (hH : (stmtsFx ctx code lib).run (p.frame σ) = .ok H) :
    (Nested.program ctx layout lib).next (.ok p) σ =
      ((Cursor.start H rest p.signals).resolveCut s ctx.agent layout).toOption.getD .finish := by
  have hcut : ∀ f, p.cutAfter ctx layout f = (Cursor.start f rest p.signals).resolveCut s ctx.agent layout := by
    intro f; simp only [Cursor.cutAfter, hterm, hrest]
  have hcut' : (Nested.resume p (s :: rest)).cutAfter ctx layout H =
      (Cursor.start H rest p.signals).resolveCut s ctx.agent layout := by
    simp only [Cursor.cutAfter, Nested.resume, hterm, Cursor.rest, List.dropWhile_cons, hs]
    rfl
  have hw : (Nested.walk ctx layout p lib).run (p.frame σ) =
      (fun _ => (H, s :: rest)) <$> (Cursor.start H rest p.signals).resolveCut s ctx.agent layout := by
    unfold Nested.walk
    rw [if_neg (by rw [hcode, hn]; decide)]
    simp only [Nested.flat, Cursor.checkedEffect, Cursor.effect, Cursor.localPrefix, hcode, hn, hp,
      Bool.false_eq_true, if_false, LocalWord.writeback, Fx.seq, Fx.ok, Fx.cond]
    simp only [bind, Except.bind]
    rw [hH]
    simp only [hcut, hrest]
    cases (Cursor.start H rest p.signals).resolveCut s ctx.agent layout <;> rfl
  show ((Nested.walk ctx layout p lib).run (p.frame σ) >>= fun fr =>
    (Nested.resume p fr.2).cutAfter ctx layout fr.1).toOption.getD .finish = _
  rw [hw]
  cases hR : (Cursor.start H rest p.signals).resolveCut s ctx.agent layout with
  | error _ => rfl
  | ok y =>
    show ((Nested.resume p (s :: rest)).cutAfter ctx layout H).toOption.getD .finish = _
    rw [hcut', hR]

/-- The cursor the patched `73` load cut resolves on (`tx < N`). -/
noncomputable def q72 (N E C T r tx : Nat) (lib : Ops.Library) (H : Expr.Frame) (σ' σ₂ σ₃ : DistState)
    (x : Expr.Scalar) (σ₄ σ₅ : DistState) : Cursor :=
  Cursor.start (acqFrame (genArgs N E C T r 0 tx).worker lib ((q71lt H σ' σ₂ σ₃ x σ₄).frame σ₅))
    (sync :: (bx0 Bool.true).drop 6) []

/-- The continuation of the patched `73` load cut. -/
def k72 (q : Cursor) : List (Option VeriTile.Triton.MemCell) → Except String Cursor
  | [some cell] => do
    let v ← MemCut.loadValue cell
    return {q with todo := .assign (.index `barrier_acq [.atIndex (.integer 0)]) v :: q.todo}
  | _ => .error "expected a single ld result"

/-- CANDIDATE (round 14). **Patched `71`–`73`, `tx < N`: the next event after the `DD:70` return is
the acquire load** `ld72Ev r tx`, a singleton group of the thread's own, with continuation `k72`. -/
theorem genK23_ld72_next (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N)
    (σ σ' σ₂ σ₃ σ₄ σ₅ : DistState) (x : Expr.Scalar) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next
        (.ok (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄)) σ₅ =
      .emitGroup ⟨genAgent r 0 tx, ld72Ev r tx, .noValue⟩ []
        (k72 (q72 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄ σ₅)) := by
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx,
    (program_eq_hides _ _ _ (rfl : hidesL (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄).signals Bool.false
      (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄).todo = Bool.false)).2 σ₅]
  obtain ⟨ha, -⟩ := acq_run (N := N) (E := E) (C := C) (T := T) (r := r) (tx := tx) (genLib plan N E C T r 0 tx)
    ((q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄).frame σ₅)
  have hc := acq_eval (N := N) (E := E) (C := C) (T := T) (r := r) (tx := tx) (genLib plan N E C T r 0 tx)
    ((q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄).frame σ₅) (t := tx) (n := N) rfl rfl
  rw [decide_eq_true hlt] at hc
  rw [next72_lt (more := (bx0 Bool.true).drop 6) σ₅ rfl rfl rfl rfl ha hc, worker_agent,
    ld72_ok hlt _ σ σ' σ₂ σ₃ σ₄ σ₅ x (sync :: (bx0 Bool.true).drop 6)]
  rfl

/-- The cursor after the patched `73` load returned `v`. -/
noncomputable def q73 (N E C T r tx : Nat) (lib : Ops.Library) (H : Expr.Frame) (σ' σ₂ σ₃ : DistState)
    (x : Expr.Scalar) (σ₄ σ₅ : DistState) (v : Value) : Cursor :=
  {q72 N E C T r tx lib H σ' σ₂ σ₃ x σ₄ σ₅ with todo := asg73 v :: sync :: (bx0 Bool.true).drop 6}

theorem bv32_range (x : BitVec 32) : -2^31 ≤ x.toInt ∧ x.toInt < 2^31 :=
  ⟨by have := x.le_toInt; simpa using this, by have := x.toInt_lt; simpa using this⟩

theorem loadValue_range {cell : VeriTile.Triton.MemCell} {v : Value} (h : MemCut.loadValue cell = .ok v) :
    ∃ i, -2^31 ≤ i ∧ i < 2^31 ∧ v = MemCut.literal i := by
  unfold MemCut.loadValue at h
  repeat' split at h
  all_goals first
    | (cases h; rename_i hh; exact ⟨_, hh.1, hh.2, rfl⟩)
    | (cases h; exact ⟨_, (bv32_range _).1, (bv32_range _).2, rfl⟩)
    | cases h

/-- Round 14. **The load continuation either fails or assigns an int32**: a failed continuation
finishes the thread (`UWalk.stop`); otherwise the cursor has the assignment of `barrier_acq[0]`
in front of patched `74`. -/
theorem k72_spec (q : Cursor) (vs : List (Option VeriTile.Triton.MemCell)) :
    (∃ e, k72 q vs = .error e) ∨
      ∃ i, -2^31 ≤ i ∧ i < 2^31 ∧ k72 q vs = .ok {q with todo := asg73 (MemCut.literal i) :: q.todo} := by
  match vs with
  | [some cell] =>
    cases hv : MemCut.loadValue cell with
    | error e => exact .inl ⟨e, by simp only [k72, hv]; rfl⟩
    | ok v =>
      obtain ⟨i, h0, h1, rfl⟩ := loadValue_range hv
      exact .inr ⟨i, h0, h1, by simp only [k72, hv]; rfl⟩
  | [] => exact .inl ⟨_, rfl⟩
  | none :: _ => exact .inl ⟨_, rfl⟩
  | some _ :: _ :: _ => exact .inl ⟨_, rfl⟩

/-- The cursor after the patched `74` arrival (`tx < N`). -/
noncomputable def q74lt (N E C T r tx : Nat) (lib : Ops.Library) (H : Expr.Frame) (σ' σ₂ σ₃ : DistState)
    (x : Expr.Scalar) (σ₄ σ₅ : DistState) : Cursor :=
  (Cursor.start (acqFrame (genArgs N E C T r 0 tx).worker lib ((q71lt H σ' σ₂ σ₃ x σ₄).frame σ₅))
    ((bx0 Bool.true).drop 6) []).barrierNext sync 0

theorem asg73_site (i : Int) : Cursor.site [] (asg73 (MemCut.literal i)) = Bool.false := by
  unfold asg73 MemCut.literal; split <;> rfl

theorem asg73_nested (i : Int) : Macro.anyNestedList (Cursor.site []) [asg73 (MemCut.literal i)] = Bool.false := by
  unfold asg73 MemCut.literal; split <;> rfl

/-- CANDIDATE (round 14). **Patched `73`–`74`, `tx < N`: after the load returned an int32, the
assignment of `barrier_acq[0]` runs and the next event is the `T.sync_threads()` arrival**
`SyncCut.half ⟨r, [0]⟩ 128 0`. -/
theorem genK23_sync74_arrive_lt (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (σ σ' σ₂ σ₃ σ₄ σ₅ σ₆ : DistState) (x : Expr.Scalar)
    {i : Int} (h0 : -2^31 ≤ i) (h1 : i < 2^31) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next
        (.ok (q73 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄ σ₅
          (MemCut.literal i))) σ₆ =
      .emitGroup ⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 0, .noValue⟩ []
        (fun _ => .ok (q74lt N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄ σ₅)) := by
  have hcode : (q73 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄ σ₅
      (MemCut.literal i)).code = [asg73 (MemCut.literal i)] := by
    show List.takeWhile (fun s => !Cursor.site [] s) (asg73 (MemCut.literal i) :: sync :: (bx0 Bool.true).drop 6) = _
    rw [List.takeWhile_cons_of_pos (by rw [asg73_site]; rfl),
      List.takeWhile_cons_of_neg (by simp [show Cursor.site [] sync = Bool.true from rfl])]
  have hrest : (q73 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄ σ₅
      (MemCut.literal i)).rest = sync :: (bx0 Bool.true).drop 6 := by
    show List.dropWhile (fun s => !Cursor.site [] s) (asg73 (MemCut.literal i) :: sync :: (bx0 Bool.true).drop 6) = _
    rw [List.dropWhile_cons_of_pos (by rw [asg73_site]; rfl),
      List.dropWhile_cons_of_neg (by simp [show Cursor.site [] sync = Bool.true from rfl])]
  obtain ⟨m, hm⟩ := asg73_run (ctx := (genArgs N E C T r 0 tx).worker) (lib := genLib plan N E C T r 0 tx)
    (F := (q73 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄ σ₅
      (MemCut.literal i)).frame σ₆) (N := N) (E := E) (C := C) (T := T) (r := r) (tx := tx) h0 h1
    (by unfold q73 q72; rw [acqFrame_eq]; rfl)
  have hh : hidesL (q73 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none)
      σ' σ₂ σ₃ x σ₄ σ₅ (MemCut.literal i)).signals Bool.false (q73 N E C T r tx (genLib plan N E C T r 0 tx)
      (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄ σ₅ (MemCut.literal i)).todo = Bool.false := by
    show hidesL [] Bool.false (asg73 (MemCut.literal i) :: sync :: (bx0 Bool.true).drop 6) = Bool.false
    unfold asg73 MemCut.literal; split <;> rfl
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx,
    (program_eq_hides _ _ _ hh).2 σ₆,
    next_flat σ₆ hcode hrest rfl (asg73_nested i) rfl rfl hm]
  have hn : SyncCut.threadsOf (Cursor.start ⟨m, ((q73 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none)
      σ' σ₂ σ₃ x σ₄ σ₅ (MemCut.literal i)).frame σ₆).names, ((q73 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none)
      σ' σ₂ σ₃ x σ₄ σ₅ (MemCut.literal i)).frame σ₆).fixed, ((q73 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none)
      σ' σ₂ σ₃ x σ₄ σ₅ (MemCut.literal i)).frame σ₆).floats⟩ ((bx0 Bool.true).drop 6) []).names = .ok 128 := by
    unfold q73 q72; rw [acqFrame_eq]; rfl
  have hk : SyncCut.phaseOf (Cursor.start ⟨m, ((q73 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none)
      σ' σ₂ σ₃ x σ₄ σ₅ (MemCut.literal i)).frame σ₆).names, ((q73 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none)
      σ' σ₂ σ₃ x σ₄ σ₅ (MemCut.literal i)).frame σ₆).fixed, ((q73 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none)
      σ' σ₂ σ₃ x σ₄ σ₅ (MemCut.literal i)).frame σ₆).floats⟩ ((bx0 Bool.true).drop 6) []).names = .ok 0 := by
    unfold q73 q72; rw [acqFrame_eq]; rfl
  simp only [show (q73 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄ σ₅
    (MemCut.literal i)).signals = [] from rfl]
  rw [show sync = Cursor.syncThreads from rfl, Cursor.resolveCut_syncThreads, worker_agent, genAgent,
    Cursor.resolveBlockBarrier_thread hn hk]
  rfl

/-- CANDIDATE (round 14). **Patched `74`, `tx < N`: the return of `T.sync_threads()`**
`SyncCut.half ⟨r, [0]⟩ 128 1`; its continuation is before `DD:73` (`prefix73`). -/
theorem genK23_sync74_return_lt (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (σ σ' σ₂ σ₃ σ₄ σ₅ σ₆ : DistState) (x : Expr.Scalar) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next
        (.ok (q74lt N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄ σ₅)) σ₆ =
      .emitGroup ⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 1, .noValue⟩ []
        (fun _ => .ok ((Cursor.start ((q74lt N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none)
          σ' σ₂ σ₃ x σ₄ σ₅).frame σ₆) ((bx0 Bool.true).drop 6) []).barrierNext sync 1)) := by
  have hn : SyncCut.threadsOf (Cursor.start ((q74lt N E C T r tx (genLib plan N E C T r 0 tx)
      (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄ σ₅).frame σ₆) ((bx0 Bool.true).drop 6)
      (q74lt N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄ σ₅).signals).names =
      .ok 128 := by
    unfold q74lt; rw [acqFrame_eq]; rfl
  have hk : SyncCut.phaseOf (Cursor.start ((q74lt N E C T r tx (genLib plan N E C T r 0 tx)
      (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄ σ₅).frame σ₆) ((bx0 Bool.true).drop 6)
      (q74lt N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄ σ₅).signals).names =
      .ok 1 := rfl
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx,
    (program_eq_hides _ _ _ (rfl : hidesL (q74lt N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none)
      σ' σ₂ σ₃ x σ₄ σ₅).signals Bool.false (q74lt N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none)
      σ' σ₂ σ₃ x σ₄ σ₅).todo = Bool.false)).2 σ₆,
    next_at_site (rest := (bx0 Bool.true).drop 6) σ₆ (rfl : (q74lt N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none)
      σ' σ₂ σ₃ x σ₄ σ₅).todo = sync :: (bx0 Bool.true).drop 6) rfl rfl rfl,
    show sync = Cursor.syncThreads from rfl, Cursor.resolveCut_syncThreads, worker_agent, genAgent,
    Cursor.resolveBlockBarrier_thread hn hk]
  rfl
/-- Round 14. The patched `72`–`74` events of a CTA 0 thread: for `tx < N` the acquire load of
patched `73`, then the `T.sync_threads()` arrival and return of patched `74`. -/
def k23Sync3 (N r tx : Nat) : Trace :=
  (if tx < N then [(genAgent r 0 tx, ld72Ev r tx)] else []) ++
    [(genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 0), (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 1)]

/-- Round 14. The walked trace of a CTA 0 thread through the patched `74` return. -/
def k23Own3 (N E r tx : Nat) : Trace := k23Own N r tx (k23Mid N E r tx) ++ k23Sync3 N r tx

theorem k23Own3_ge {N E r tx : Nat} (hge : N ≤ tx) : k23Own3 N E r tx = k23Own2 N E r tx := by
  rw [k23Own3, k23Own2, k23Sync3, k23Sync, if_neg (by omega), if_neg (by omega)]
  rfl

/-- CANDIDATE (round 14). **CTA 0, `tx < N`: the uniform walk from the `DD:70` return through the
patched `74` return**, at every memory: the load, then (unless the load continuation fails) the
`T.sync_threads()` arrival and return. -/
theorem genK23_uwalk71_lt (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) {G : DistState → Prop}
    (σ σ' σ₂ σ₃ σ₄ : DistState) (x : Expr.Scalar) :
    UWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G
      (.ok (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄)) (k23Sync3 N r tx) := by
  rw [k23Sync3, if_pos hlt]
  have h1 := fun σ₅ => genK23_ld72_next plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt σ σ' σ₂ σ₃ σ₄ σ₅ x
  refine .cons (fun _ h => by simp [ld72Ev] at h) (fun σ₅ _ => ⟨_, _, h1 σ₅, rfl, rfl⟩) (fun σ₅ e k vs _ hn => ?_)
  cases hn.symm.trans (h1 σ₅)
  rcases k72_spec (q72 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄ σ₅) vs
    with ⟨e, he⟩ | ⟨i, h0, h1', he⟩
  · rw [he]; exact .stop fun σ₆ _ => genK23_next_error plan env σ₀ hr htx e σ₆
  · rw [he]
    have h2 := fun σ₆ => genK23_sync74_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      σ σ' σ₂ σ₃ σ₄ σ₅ σ₆ x h0 h1'
    refine .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ₆ _ => ⟨_, _, h2 σ₆, rfl, rfl⟩)
      (fun σ₆ e k vs _ hn => ?_)
    cases hn.symm.trans (h2 σ₆)
    have h3 := fun σ₇ => genK23_sync74_return_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      σ σ' σ₂ σ₃ σ₄ σ₅ σ₇ x
    exact .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ₇ _ => ⟨_, _, h3 σ₇, rfl, rfl⟩)
      (fun _ _ _ _ _ _ => .nil _)

/-- CANDIDATE (round 14). Every start of a CTA 0 thread walks `k23Own3 N E r tx` (through the
patched `74` return, for every `tx`), under `K23CellsInt`. -/
theorem genK23_uwalk3 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hNE : N ≤ E)
    (pc : Except String Cursor)
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some pc) :
    UWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23CellsInt N E r tx) pc
      (k23Own3 N E r tx) := by
  cases pc with
  | error e => exact .stop fun σ _ => genK23_next_error plan env σ₀ hr htx e σ
  | ok p =>
    by_cases hlt : tx < N
    · exact genK23_uwalk_lt_tl plan env σ₀ hS hr htx hlt hNE hs (k23Sync3 N r tx)
        (fun σ σ' σ₂ σ₃ σ₄ x => genK23_uwalk71_lt plan env σ₀ hr htx hlt σ σ' σ₂ σ₃ σ₄ x)
    · rw [k23Own3_ge (by omega)]
      exact genK23_uwalk_ge plan env σ₀ hS hr htx (by omega) hs

/-- CANDIDATE (round 14). **`k23Own3` keeps the discipline under `K23Roster`**: the load is quiet,
and the patched `74` arrival and return are as in `k23Own2_disc`. -/
theorem k23Own3_disc {P : Type} {l : Launch P} {N E r tx : Nat} (hr : r < N) (htx : tx < 128)
    (hro : K23Roster N l) : RosterDiscipline l (k23Own3 N E r tx) := by
  apply RosterDiscipline.of_count
  have hf : (k23Own3 N E r tx).filter k23Count =
      [(genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0),
       (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1),
       (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 2),
       (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3),
       (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 0), (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 1)] := by
    rw [k23Own3, k23Own, List.filter_append, List.filter_append, List.filter_append,
      show (k23Mid N E r tx).filter k23Count = [] from
        List.filter_eq_nil_iff.2 (fun y hy => by simp [k23Mid_quiet N E r tx y hy])]
    unfold k23Sync3
    split <;> rfl
  rw [hf]
  obtain ⟨⟨L0, h0, l0, n0, i0, m0⟩, hb⟩ := hro
  obtain ⟨L1, h1, l1, n1, i1, m1⟩ := hb r 0 hr (Nat.succ_pos N)
  have a0 := m0 r tx hr htx
  have a1 := m1 tx htx
  apply RosterDiscipline.of_entries
  intro i hi c hc
  simp at hi
  interval_cases i
  all_goals
    simp [BlocksCut.half, SyncCut.half, Event.bump?, Trace.arrivals]
  all_goals
    intros
    subst_vars
    simp_all [BlocksCut.counter, SyncCut.phaseObject, Counter.IsBarrier]

/-- CANDIDATE (round 14). **The run-to-trace link for CTA 0 through the patched `74` return**:
`genK23_cta0_link` with `k23Own3`. -/
theorem genK23_cta0_link3 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hNE : N ≤ E)
    {σ : DistState}
    (hG : ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      K23CellsInt N E r tx c.mem)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f) :
    ownOf (genAgent r 0 tx) f.trace <+: k23Own3 N E r tx ∨
      k23Own3 N E r tx <+: ownOf (genAgent r 0 tx) f.trace :=
  (Run.k23_ownWalk (genK23_threads plan env σ₀ N E C A T)
    (fun pc hs => genK23_uwalk3 plan env σ₀ hS hr htx hNE pc hs) hG run).1

/-- CANDIDATE (round 14). **`genK23_cta0_rosters` with `k23Own3`**: the not-past hypothesis `hin` now
allows every CTA 0 thread to run through the patched `74` return. Not covered: runs in which a
CTA 0 thread ran past it (`prefix73` and after), and the CTAs `bx ≥ 1` (`K23BxRestRoster`). -/
theorem genK23_cta0_rosters3 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T))
    {σ : DistState} {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hin : ∀ r tx, r < N → tx < 128 →
      ownOf (genAgent r 0 tx) f.trace <+: k23Own3 N E r tx) :
    RosterDiscipline (genK23Launch plan env σ₀ N E C A T) (f.trace.filter fun y => cta0Agent y.1) := by
  apply RosterDiscipline.of_actors
  intro a
  have hff : (f.trace.filter fun y => cta0Agent y.1).filter (fun y => decide (y.1 = a)) =
      if cta0Agent a then ownOf a f.trace else [] := by
    rw [List.filter_filter]
    split
    · exact List.filter_congr (fun y _ => by by_cases e : y.1 = a <;> simp_all)
    · exact List.filter_eq_nil_iff.2 (fun y _ => by by_cases e : y.1 = a <;> simp_all)
  rw [hff]
  cases hs : (genK23Launch plan env σ₀ N E C A T).start a with
  | none =>
    have := (Run.k23_ownWalk (G := fun _ => True) (tr := []) (genK23_threads plan env σ₀ N E C A T)
      (fun pc h => by rw [hs] at h; cases h) (fun _ _ _ => trivial) run).2 hs
    split
    · rw [this]; exact RosterDiscipline.of_quiet (by simp)
    · exact RosterDiscipline.of_quiet (by simp)
  | some pc =>
    obtain ⟨r, bx, tx, hr, -, htx, rfl⟩ := genK23_start_some hs
    cases bx with
    | zero =>
      have e : cta0Agent (genAgent r 0 tx) = Bool.true := rfl
      rw [if_pos e]
      exact (k23Own3_disc hr htx hro).of_prefix (hin r tx hr htx)
    | succ b =>
      have e : cta0Agent (genAgent r (b + 1) tx) = Bool.false := rfl
      rw [if_neg (by simp [e])]
      exact RosterDiscipline.of_quiet (by simp)

#axiomsClean k23Run_snoc
#axiomsClean FireGroup.k23Shape
#axiomsClean ownOf_append
#axiomsClean trace_append
#axiomsClean LinkInv.step
#axiomsClean Run.k23_ownWalk
#axiomsClean acq_run
#axiomsClean walk71_ge
#axiomsClean acq_eval
#axiomsClean genK23_sync74_arrive_ge
#axiomsClean genK23_sync74_return_ge
#axiomsClean k23Own2_disc
#axiomsClean k23Mid_quiet
#axiomsClean genK23_next_error
#axiomsClean genK23_uwalk_iters
#axiomsClean genK23_uwalk_lt
#axiomsClean genK23_uwalk_ge
#axiomsClean genK23_uwalk
#axiomsClean genK23_threads
#axiomsClean genK23_cta0_link
#axiomsClean genK23_cta0_rosters
#axiomsClean genK23_cta0_run_ge74
#axiomsClean pathTrace_run_ge74
#print axioms Run.k23_ownWalk
#print axioms genK23_sync74_arrive_ge
#print axioms genK23_sync74_return_ge
#print axioms k23Own2_disc
#print axioms genK23_uwalk
#print axioms genK23_cta0_link
#print axioms genK23_cta0_rosters

#axiomsClean acqFrame_eq
#axiomsClean ldAcq_eq
#axiomsClean select_dense1
#axiomsClean resolveLd_acq_eq
#axiomsClean subscripts_zero
#axiomsClean ld72_ok
#axiomsClean walk71_lt
#axiomsClean next72_lt
#axiomsClean eval_literal
#axiomsClean asg73_run
#axiomsClean next_flat
#axiomsClean genK23_ld72_next
#axiomsClean bv32_range
#axiomsClean loadValue_range
#axiomsClean k72_spec
#axiomsClean asg73_site
#axiomsClean asg73_nested
#axiomsClean genK23_sync74_arrive_lt
#axiomsClean genK23_sync74_return_lt
#axiomsClean genK23_uwalk_lt_tl
#axiomsClean k23Own3_ge
#axiomsClean genK23_uwalk71_lt
#axiomsClean genK23_uwalk3
#axiomsClean k23Own3_disc
#axiomsClean genK23_cta0_link3
#axiomsClean genK23_cta0_rosters3
#print axioms genK23_ld72_next
#print axioms genK23_sync74_arrive_lt
#print axioms genK23_uwalk3
#print axioms k23Own3_disc
#print axioms genK23_cta0_link3
#print axioms genK23_cta0_rosters3

/-! ## Round 15: `DD:73`–`DD:87` (`prefix73`, `expert80`, the second `T.sync_threads()`) -/

/-- The int32 truncation `Expr.read` applies to an int cell. -/
def nw (z : Int) : Int := (Int32.ofInt z).toInt

theorem nw_of {x : Int} (h0 : -2^31 ≤ x) (h1 : x < 2^31) : nw x = x := Int32.toInt_ofInt_of_le h0 h1

/-- `psum f k = f 0 + ⋯ + f (k - 1)`. -/
def psum (f : Nat → Int) : Nat → Int
  | 0 => 0
  | k + 1 => psum f k + f k

def In32 (x : Int) : Prop := -2^31 ≤ x ∧ x < 2^31

def prbAddr (N r tx j : Nat) : Addr := ⟨.global r, ⟨"per_rank_buffer"⟩, j * N + tx⟩

open private Expr.read Expr.lookupView Expr.integer Expr.narrow from VeriTile.TileLang.DSL.Expr in
theorem eval_idx2 {g : Expr.Frame} {n : Name} {v : Expr.Region} {R C i j : Nat} {iv jv : Value} {z : Int}
    (hb : g.names.lookup n = some (.region v)) (hax : v.axes = Expr.denseAxes [R, C])
    (hd : v.dtype = .int) (h64 : v.int64 = Bool.false)
    (hi : Expr.eval g iv = .ok (.integer (i : Int))) (hj : Expr.eval g jv = .ok (.integer (j : Int)))
    (hiR : i < R) (hjC : j < C)
    (hz : (g.memory.cell {v.base with offset := v.base.offset + i * C + j}).readAs .int = some z) :
    Expr.eval g (.index n [.atIndex iv, .atIndex jv]) = .ok (.integer (nw z)) := by
  obtain ⟨b, ax, dt, i64⟩ := v
  simp only at hax hd h64 hz
  subst hax hd h64
  have hiR' : (i : Int) < R := by exact_mod_cast hiR
  have hjC' : (j : Int) < C := by exact_mod_cast hjC
  simp only [Expr.eval, Expr.subscripts, hi, hj]
  simp [Expr.lookupView, hb, Expr.integer, Expr.Region.select, Expr.denseAxes, hiR', hjC',
    bind, Except.bind, pure, Except.pure]
  unfold Expr.read
  simp [hz, Expr.narrow, nw, bind, Except.bind, pure, Except.pure]

open private Expr.assign Expr.lookupView Expr.integer Expr.narrow from VeriTile.TileLang.DSL.Expr in
theorem assign_idx2 {g : Expr.Frame} {n : Name} {v : Expr.Region} {R C i j : Nat} {iv jv : Value} {x : Int}
    (hb : g.names.lookup n = some (.region v)) (hax : v.axes = Expr.denseAxes [R, C])
    (hd : v.dtype = .int) (h64 : v.int64 = Bool.false)
    (hi : Expr.eval g iv = .ok (.integer (i : Int))) (hj : Expr.eval g jv = .ok (.integer (j : Int)))
    (hiR : i < R) (hjC : j < C) :
    Expr.assign g (.index n [.atIndex iv, .atIndex jv]) (.integer x) =
      .ok {g with memory := (g.memory.putCell ({v.base with offset := v.base.offset + i * C + j})
        (VeriTile.Triton.MemCell.of .int (nw x)))} := by
  obtain ⟨b, ax, dt, i64⟩ := v
  simp only at hax hd h64
  subst hax hd h64
  have hiR' : (i : Int) < R := by exact_mod_cast hiR
  have hjC' : (j : Int) < C := by exact_mod_cast hjC
  unfold Expr.assign
  simp only [Expr.subscripts, hi, hj]
  simp [Expr.lookupView, hb, Expr.integer, Expr.Region.select, Expr.denseAxes, hiR', hjC', Expr.narrow, nw,
    bind, Except.bind, pure, Except.pure, Nat.add_assoc]

/-- The body of `DD:74`'s loop. -/
def upd73 : Statement :=
  .update (.index `per_rank_buffer [.atIndex (.ident `i), .atIndex (.ident `tx)]) .add
    (.index `per_rank_buffer [.atIndex (.binary .sub (.ident `i) (.integer 1)), .atIndex (.ident `tx)])

def body73 : List Statement := [upd73]

def loop73 : Statement := .loop [`i] `T.serial [.pos (.integer 1), .pos (.ident `num_ranks)] body73

def l73 : LoopForm := ⟨.serial, [⟨`i, .integer 1, .ident `num_ranks, .integer 1⟩], body73⟩

theorem loopForm73 : loop73.loopForm = .ok l73 := rfl

open private intBound from VeriTile.TileLang.Exec.Stmt in
theorem loopPlan73 {F : Expr.Frame} {N : Nat}
    (hk : F.names.lookup `num_ranks = some (.integer (N : Int)))
    (hi : F.fixed.contains `i = Bool.false) :
    loopPlan F l73 = .ok ((List.range (N - 1)).map fun (j : Nat) => [(`i, Expr.Scalar.integer ((j + 1 : Nat) : Int))]) := by
  have h1 : intBound F (.integer 1) = .ok 1 := by
    simp [intBound, Expr.eval, bind, Except.bind, pure, Except.pure]
  have hs : intBound F (.ident `num_ranks) = .ok N := by
    simp [intBound, Expr.eval, hk, bind, Except.bind, pure, Except.pure]
  have hn : ¬ `i ∈ F.fixed := by simpa using hi
  have hd : ((N : Int) - 1).toNat = N - 1 := by omega
  have hfm : ∀ l : List Nat, List.flatMap (fun (a : Nat) => [(a : Int)]) l = l.map (fun (a : Nat) => (a : Int)) := by
    intro l; induction l <;> simp_all
  simp [loopPlan, loopPlanWith, l73, h1, hs, hn, hd, bind, Except.bind, pure, Except.pure]
  rw [hfm, List.map_map]
  exact List.map_congr_left (fun a _ => by simp [Int.add_comm])

theorem stepFx_run' (s : Statement) (f : Expr.Frame) : (stepFx s).run f = Expr.step f s := rfl

theorem lookup_cons_ne {n m : Name} {s : Expr.Scalar} {l : List (Name × Expr.Scalar)} (h : (n == m) = Bool.false) :
    List.lookup n ((m, s) :: l) = List.lookup n l := by simp [List.lookup, h]

theorem stmts_single {ctx : Worker} {lib : Ops.Library} (s : Statement) (g : Expr.Frame) :
    (stmtsFx ctx [s] lib).run g = (stmtFx ctx s lib).run g := by
  show (stmtFx ctx s lib).run g >>= Fx.ok.run = _
  cases (stmtFx ctx s lib).run g <;> rfl

theorem prbAddr_ne {N r tx j j' : Nat} (hN : 0 < N) (h : j ≠ j') : prbAddr N r tx j ≠ prbAddr N r tx j' := by
  intro e
  have := congrArg Addr.offset e
  simp only [prbAddr] at this
  exact h (Nat.eq_of_mul_eq_mul_right hN (Nat.add_right_cancel this))

open private Expr.binary Expr.signed Expr.int32 Expr.intOf from VeriTile.TileLang.DSL.Expr in
theorem eval_sub1 {g : Expr.Frame} {n : Name} {k : Nat} (h : g.names.lookup n = some (.integer ((k + 1 : Nat) : Int)))
    (hk : k + 1 < 2^31) :
    Expr.eval g (.binary .sub (.ident n) (.integer 1)) = .ok (.integer (k : Int)) := by
  have c1 : (-2147483648 : Int) ≤ ((k + 1 : Nat) : Int) - 1 := by omega
  have c2 : ((k + 1 : Nat) : Int) - 1 < 2147483648 := by omega
  simp only [Expr.eval, h]
  simp [Expr.binary, Expr.intOf, Expr.signed, Expr.int32, bind, Except.bind, pure, Except.pure]
  omega

/-- One iteration of the `DD:74` loop (`i = k + 1`): `per_rank_buffer[k + 1, tx] += per_rank_buffer[k, tx]`. -/
theorem iter73_step {ctx : Worker} {lib : Ops.Library} {F : Expr.Frame} {N r tx k : Nat} {m : DistState} {a b : Int}
    (hpb : F.names.lookup `per_rank_buffer = some (.region (view r "per_rank_buffer" [N, N])))
    (ht : F.names.lookup `tx = some (.integer (tx : Int)))
    (htx : tx < N) (hk : k + 1 < N) (hN : N < 2^31)
    (ha : (m.cell (prbAddr N r tx (k + 1))).readAs .int = some a)
    (hb : (m.cell (prbAddr N r tx k)).readAs .int = some b)
    (h0 : -2^31 ≤ nw a + nw b) (h1 : nw a + nw b < 2^31) :
    (Fx.scope [(`i, Expr.Scalar.integer ((k + 1 : Nat) : Int))] (stmtsFx ctx body73 lib)).run {F with memory := m} =
      .ok {F with memory := m.putCell (prbAddr N r tx (k + 1)) (VeriTile.Triton.MemCell.of .int (nw a + nw b))} := by
  rw [Unroll.scope_run]
  have hpb' : (Unroll.enter {F with memory := m} `i (k + 1)).names.lookup `per_rank_buffer =
      some (.region (view r "per_rank_buffer" [N, N])) := (lookup_i (l := F.names) rfl).trans hpb
  have ht' : (Unroll.enter {F with memory := m} `i (k + 1)).names.lookup `tx = some (.integer (tx : Int)) :=
    (lookup_i (l := F.names) rfl).trans ht
  have hi' : (Unroll.enter {F with memory := m} `i (k + 1)).names.lookup `i = some (.integer ((k + 1 : Nat) : Int)) := by
    simp [Unroll.enter]
  have e1 := eval_idx2 (g := Unroll.enter {F with memory := m} `i (k + 1)) (R := N) (C := N) (i := k + 1) (j := tx)
    (z := a) hpb' rfl rfl rfl (eval_ident hi') (eval_ident ht') hk htx (by simpa [view, prbAddr, Unroll.enter] using ha)
  have e2 := eval_idx2 (g := Unroll.enter {F with memory := m} `i (k + 1)) (R := N) (C := N) (i := k) (j := tx)
    (z := b) hpb' rfl rfl rfl (eval_sub1 hi' (by omega)) (eval_ident ht') (by omega) htx
    (by simpa [view, prbAddr, Unroll.enter] using hb)
  have e3 := assign_idx2 (g := Unroll.enter {F with memory := m} `i (k + 1)) (R := N) (C := N) (i := k + 1) (j := tx)
    (x := nw a + nw b) hpb' rfl rfl rfl (eval_ident hi') (eval_ident ht') hk htx
  rw [show body73 = [upd73] from rfl, stmts_single, show stmtFx ctx upd73 lib = stepFx upd73 from rfl]
  have c0 : (-2147483648 : Int) ≤ nw a + nw b := by simpa using h0
  have c1 : nw a + nw b < 2147483648 := by simpa using h1
  rw [stepFx_run', upd73, Expr.step, e1]
  simp only [bind, Except.bind, e2, binary_add c0 c1, e3]
  simp [Unroll.enter, nw_of h0 h1, view, prbAddr]

/-- The `DD:74` loop invariant after `k` iterations. -/
def Inv73 (N r tx : Nat) (z : Nat → Int) (m : DistState) (k : Nat) : Prop :=
  ∀ j < N, ∃ v, (m.cell (prbAddr N r tx j)).readAs .int = some v ∧
    nw v = if j ≤ k then psum (fun j => nw (z j)) (j + 1) else nw (z j)

theorem fold73 {ctx : Worker} {lib : Ops.Library} {F : Expr.Frame} {N r tx : Nat} {z : Nat → Int}
    (hpb : F.names.lookup `per_rank_buffer = some (.region (view r "per_rank_buffer" [N, N])))
    (ht : F.names.lookup `tx = some (.integer (tx : Int)))
    (htx : tx < N) (hN : N < 2^31)
    (hz : ∀ j < N, (F.memory.cell (prbAddr N r tx j)).readAs .int = some (z j))
    (hs : ∀ k ≤ N, In32 (psum (fun j => nw (z j)) k)) :
    ∀ n, n + 1 ≤ N → ∃ m, ((List.range n).map fun (j : Nat) => [(`i, Expr.Scalar.integer ((j + 1 : Nat) : Int))]).foldlM
        (fun acc x => (Fx.scope x (stmtsFx ctx body73 lib)).run acc) F = .ok {F with memory := m} ∧
      Inv73 N r tx z m n ∧ ∀ p : Addr, p.region ≠ ⟨"per_rank_buffer"⟩ → m.cell p = F.memory.cell p
  | 0, _ => ⟨F.memory, rfl, fun j hj => ⟨z j, hz j hj, by
      by_cases h : j = 0
      · subst h; simp [psum]
      · rw [if_neg (by omega)]⟩, fun _ _ => rfl⟩
  | n + 1, hn => by
    obtain ⟨m, hm, hinv, hkeep⟩ := fold73 hpb ht htx hN hz hs n (by omega)
    obtain ⟨a, ha, ea⟩ := hinv (n + 1) (by omega)
    obtain ⟨b, hb, eb⟩ := hinv n (by omega)
    rw [if_neg (by omega)] at ea
    rw [if_pos (le_refl _)] at eb
    have hsum : nw a + nw b = psum (fun j => nw (z j)) (n + 2) := by
      rw [ea, eb]; simp only [psum]; ring
    obtain ⟨h0, h1⟩ := hs (n + 2) hn
    rw [← hsum] at h0 h1
    refine ⟨m.putCell (prbAddr N r tx (n + 1)) (VeriTile.Triton.MemCell.of .int (nw a + nw b)), ?_, ?_, ?_⟩
    · rw [List.range_succ, List.map_append, List.foldlM_append, hm]
      simp only [List.map_cons, List.map_nil, List.foldlM_cons, List.foldlM_nil, ok_bind']
      rw [iter73_step hpb ht htx (by omega) hN ha hb h0 h1]
      rfl
    · intro j hj
      by_cases e : j = n + 1
      · subst e
        refine ⟨nw a + nw b, by simp, ?_⟩
        rw [nw_of h0 h1, if_pos (le_refl _), hsum]
      · rw [DistState.cell_putCell_ne _ (prbAddr_ne (by omega) e)]
        obtain ⟨v, hv, ev⟩ := hinv j hj
        refine ⟨v, hv, ?_⟩
        rw [ev]
        by_cases hj' : j ≤ n
        · rw [if_pos hj', if_pos (by omega)]
        · rw [if_neg hj', if_neg (by omega)]
    · intro p hp
      rw [DistState.cell_putCell_ne _ (fun e => hp (by rw [e]; rfl)), hkeep p hp]


open private Expr.read Expr.lookupView Expr.integer Expr.narrow from VeriTile.TileLang.DSL.Expr in
theorem eval_idx1 {g : Expr.Frame} {n : Name} {v : Expr.Region} {L i : Nat} {iv : Value} {z : Int}
    (hb : g.names.lookup n = some (.region v)) (hax : v.axes = Expr.denseAxes [L])
    (hd : v.dtype = .int) (h64 : v.int64 = Bool.false)
    (hi : Expr.eval g iv = .ok (.integer (i : Int))) (hiL : i < L)
    (hz : (g.memory.cell {v.base with offset := v.base.offset + i}).readAs .int = some z) :
    Expr.eval g (.index n [.atIndex iv]) = .ok (.integer (nw z)) := by
  obtain ⟨b, ax, dt, i64⟩ := v
  simp only at hax hd h64 hz
  subst hax hd h64
  have hiL' : (i : Int) < L := by exact_mod_cast hiL
  simp only [Expr.eval, Expr.subscripts, hi]
  simp [Expr.lookupView, hb, Expr.integer, Expr.Region.select, Expr.denseAxes, hiL',
    bind, Except.bind, pure, Except.pure]
  unfold Expr.read
  simp [hz, Expr.narrow, nw, bind, Except.bind, pure, Except.pure]

open private Expr.assign Expr.lookupView Expr.integer Expr.narrow from VeriTile.TileLang.DSL.Expr in
theorem assign_idx1 {g : Expr.Frame} {n : Name} {v : Expr.Region} {L i : Nat} {iv : Value} {x : Int}
    (hb : g.names.lookup n = some (.region v)) (hax : v.axes = Expr.denseAxes [L])
    (hd : v.dtype = .int) (h64 : v.int64 = Bool.false)
    (hi : Expr.eval g iv = .ok (.integer (i : Int))) (hiL : i < L) :
    Expr.assign g (.index n [.atIndex iv]) (.integer x) =
      .ok {g with memory := (g.memory.putCell ({v.base with offset := v.base.offset + i}) (VeriTile.Triton.MemCell.of .int (nw x)))} := by
  obtain ⟨b, ax, dt, i64⟩ := v
  simp only at hax hd h64
  subst hax hd h64
  have hiL' : (i : Int) < L := by exact_mod_cast hiL
  unfold Expr.assign
  simp only [Expr.subscripts, hi]
  simp [Expr.lookupView, hb, Expr.integer, Expr.Region.select, Expr.denseAxes, hiL', Expr.narrow, nw,
    bind, Except.bind, pure, Except.pure]

/-- The `sum` allocation of `DD:80`. -/
def sumRegion (N E C T r tx : Nat) : Expr.Region :=
  { base := ⟨.local ⟨r, [0]⟩ tx, ⟨(genArgs N E C T r 0 tx).worker.storage `sum⟩, 0⟩,
    axes := Expr.denseAxes [1], dtype := .int, int64 := Bool.false }

def sumAlloc : Statement := .assign (.variable `sum) (.call `T.alloc_local [.pos (.list [.integer 1]), .pos (.string "int32")])

theorem sum_run {N E C T r tx : Nat} (lib : Ops.Library) (F : Expr.Frame) :
    (stmtFx (genArgs N E C T r 0 tx).worker sumAlloc lib).run F =
      .ok ⟨F.memory, (`sum, .region (sumRegion N E C T r tx)) :: F.names, `sum :: F.fixed, F.floats⟩ := rfl

def pebAddr (N E r tx j : Nat) : Addr := ⟨.global r, ⟨"per_expert_buffer"⟩, j * (E / N) + tx⟩

def upd80 : Statement :=
  .update (.index `sum [.atIndex (.integer 0)]) .add (.index `per_expert_buffer [.atIndex (.ident `i), .atIndex (.ident `tx)])

def l80 : LoopForm := ⟨.serial, [⟨`i, .integer 0, .ident `num_ranks, .integer 1⟩], [upd80]⟩

open private intBound from VeriTile.TileLang.Exec.Stmt in
theorem loopPlan80 {F : Expr.Frame} {N : Nat}
    (hk : F.names.lookup `num_ranks = some (.integer (N : Int)))
    (hi : F.fixed.contains `i = Bool.false) :
    loopPlan F l80 = .ok ((List.range N).map fun (j : Nat) => [(`i, Expr.Scalar.integer (j : Int))]) := by
  have h0 : intBound F (.integer 0) = .ok 0 := by
    simp [intBound, Expr.eval, bind, Except.bind, pure, Except.pure]
  have h1 : intBound F (.integer 1) = .ok 1 := by
    simp [intBound, Expr.eval, bind, Except.bind, pure, Except.pure]
  have hs : intBound F (.ident `num_ranks) = .ok N := by
    simp [intBound, Expr.eval, hk, bind, Except.bind, pure, Except.pure]
  have hn : ¬ `i ∈ F.fixed := by simpa using hi
  have hfm : ∀ l : List Nat, List.flatMap (fun (a : Nat) => [(a : Int)]) l = l.map (fun (a : Nat) => (a : Int)) := by
    intro l; induction l <;> simp_all
  simp [loopPlan, loopPlanWith, l80, h0, h1, hs, hn, hfm, bind, Except.bind, pure, Except.pure]

def sumAddr (N E C T r tx : Nat) : Addr := (sumRegion N E C T r tx).base

theorem sumAddr_ne_peb {N E C T r tx j : Nat} : pebAddr N E r tx j ≠ sumAddr N E C T r tx := by
  simp [pebAddr, sumAddr, sumRegion]

/-- One iteration of the `DD:82` loop: `sum[0] += per_expert_buffer[k, tx]`. -/
theorem iter80_step {ctx : Worker} {lib : Ops.Library} {F : Expr.Frame} {N E C T r tx k : Nat} {m : DistState} {s w : Int}
    (hsum : F.names.lookup `sum = some (.region (sumRegion N E C T r tx)))
    (hpe : F.names.lookup `per_expert_buffer = some (.region (view r "per_expert_buffer" [N, E / N])))
    (ht : F.names.lookup `tx = some (.integer (tx : Int)))
    (htx : tx < E / N) (hk : k < N)
    (hs : (m.cell (sumAddr N E C T r tx)).readAs .int = some s)
    (hw : (m.cell (pebAddr N E r tx k)).readAs .int = some w)
    (h0 : -2^31 ≤ nw s + nw w) (h1 : nw s + nw w < 2^31) :
    (Fx.scope [(`i, Expr.Scalar.integer (k : Int))] (stmtsFx ctx [upd80] lib)).run {F with memory := m} =
      .ok {F with memory := m.putCell (sumAddr N E C T r tx) (VeriTile.Triton.MemCell.of .int (nw s + nw w))} := by
  rw [Unroll.scope_run]
  have hsum' : (Unroll.enter {F with memory := m} `i k).names.lookup `sum =
      some (.region (sumRegion N E C T r tx)) := (lookup_i (l := F.names) rfl).trans hsum
  have hpe' : (Unroll.enter {F with memory := m} `i k).names.lookup `per_expert_buffer =
      some (.region (view r "per_expert_buffer" [N, E / N])) := (lookup_i (l := F.names) rfl).trans hpe
  have ht' : (Unroll.enter {F with memory := m} `i k).names.lookup `tx = some (.integer (tx : Int)) :=
    (lookup_i (l := F.names) rfl).trans ht
  have hi' : (Unroll.enter {F with memory := m} `i k).names.lookup `i = some (.integer (k : Int)) := by
    simp [Unroll.enter]
  have e1 := eval_idx1 (g := Unroll.enter {F with memory := m} `i k) (L := 1) (i := 0) (z := s) hsum' rfl rfl rfl
    (eval_int (n := 0) (by norm_num)) (by norm_num) (by simpa [sumAddr, sumRegion, Unroll.enter] using hs)
  have e2 := eval_idx2 (g := Unroll.enter {F with memory := m} `i k) (R := N) (C := E / N) (i := k) (j := tx)
    (z := w) hpe' rfl rfl rfl (eval_ident hi') (eval_ident ht') hk htx (by simpa [view, pebAddr, Unroll.enter] using hw)
  have e3 := assign_idx1 (g := Unroll.enter {F with memory := m} `i k) (L := 1) (i := 0) (x := nw s + nw w) hsum' rfl rfl rfl
    (eval_int (n := 0) (by norm_num)) (by norm_num)
  rw [stmts_single, show stmtFx ctx upd80 lib = stepFx upd80 from rfl]
  have c0 : (-2147483648 : Int) ≤ nw s + nw w := by simpa using h0
  have c1 : nw s + nw w < 2147483648 := by simpa using h1
  rw [stepFx_run', upd80, Expr.step, e1]
  simp only [bind, Except.bind, e2, binary_add c0 c1, e3]
  simp [Unroll.enter, nw_of h0 h1, sumAddr, sumRegion]

theorem fold80 {ctx : Worker} {lib : Ops.Library} {F : Expr.Frame} {N E C T r tx : Nat} {w : Nat → Int}
    (hsum : F.names.lookup `sum = some (.region (sumRegion N E C T r tx)))
    (hpe : F.names.lookup `per_expert_buffer = some (.region (view r "per_expert_buffer" [N, E / N])))
    (ht : F.names.lookup `tx = some (.integer (tx : Int)))
    (htx : tx < E / N) (hN : N < 2^31)
    (h0 : (F.memory.cell (sumAddr N E C T r tx)).readAs .int = some 0)
    (hw : ∀ j < N, (F.memory.cell (pebAddr N E r tx j)).readAs .int = some (w j))
    (hs : ∀ k ≤ N, In32 (psum (fun j => nw (w j)) k)) :
    ∀ n, n ≤ N → ∃ m, ((List.range n).map fun (j : Nat) => [(`i, Expr.Scalar.integer (j : Int))]).foldlM
        (fun acc x => (Fx.scope x (stmtsFx ctx [upd80] lib)).run acc) F = .ok {F with memory := m} ∧
      (m.cell (sumAddr N E C T r tx)).readAs .int = some (psum (fun j => nw (w j)) n) ∧
      ∀ j < N, (m.cell (pebAddr N E r tx j)).readAs .int = some (w j)
  | 0, _ => ⟨F.memory, rfl, by simpa [psum] using h0, hw⟩
  | n + 1, hn => by
    obtain ⟨m, hm, hsm, hwm⟩ := fold80 hsum hpe ht htx hN h0 hw hs n (by omega)
    have hps : psum (fun j => nw (w j)) (n + 1) = nw (psum (fun j => nw (w j)) n) + nw (w n) := by
      obtain ⟨a0, a1⟩ := hs n (by omega)
      rw [nw_of a0 a1]; rfl
    obtain ⟨c0, c1⟩ := hs (n + 1) hn
    rw [hps] at c0 c1
    refine ⟨m.putCell (sumAddr N E C T r tx) (VeriTile.Triton.MemCell.of .int (nw (psum (fun j => nw (w j)) n) + nw (w n))), ?_, ?_, ?_⟩
    · rw [List.range_succ, List.map_append, List.foldlM_append, hm]
      simp only [List.map_cons, List.map_nil, List.foldlM_cons, List.foldlM_nil, ok_bind']
      rw [iter80_step hsum hpe ht htx (by omega) hsm (hwm n (by omega)) c0 c1]
      rfl
    · rw [hps]; simp
    · intro j hj
      rw [DistState.cell_putCell_ne _ sumAddr_ne_peb, hwm j hj]

theorem lookup_sum {n : Name} {s : Expr.Scalar} {l : List (Name × Expr.Scalar)} (h : (n == `sum) = Bool.false) :
    List.lookup n ((`sum, s) :: l) = List.lookup n l := by simp [List.lookup, h]

theorem branch_run {ctx : Worker} {lib : Ops.Library} {c : Value} {y n : List Statement} {g : Expr.Frame} {b : Bool}
    (h : Expr.eval g c = .ok (.boolean b)) :
    (stmtFx ctx (.branch c y n) lib).run g = (if b then stmtsFx ctx y lib else stmtsFx ctx n lib).run g := by
  show (Fx.cond (Expr.eval · c) _ _).run g = _
  simp only [Fx.cond]
  rw [h]
  rfl

open private Expr.binary Expr.intOf from VeriTile.TileLang.DSL.Expr in
theorem eval_eq_ii {f : Expr.Frame} {a b : Name} {x y : Nat} (ha : f.names.lookup a = some (.integer (x : Int)))
    (hb : f.names.lookup b = some (.integer (y : Int))) :
    Expr.eval f (.binary .eq (.ident a) (.ident b)) = .ok (.boolean ((x : Int) == (y : Int))) := by
  rw [Expr.eval, eval_ident ha, eval_ident hb]
  · simp [Expr.binary, Expr.intOf, pure, Except.pure, bind, Except.bind]
  all_goals (intro h; cases h)

theorem eval_lt_ii {f : Expr.Frame} {a b : Name} {x y : Nat} (ha : f.names.lookup a = some (.integer (x : Int)))
    (hb : f.names.lookup b = some (.integer (y : Int))) :
    Expr.eval f (.binary .lt (.ident a) (.ident b)) = .ok (.boolean (decide (x < y))) := by
  rw [Expr.eval, eval_ident ha, eval_ident hb]
  · exact binary_lt (fl := f.floats)
  all_goals (intro h; cases h)

def eq73 : Statement := .branch (.binary .eq (.ident `tx) (.ident `rank))
  [.assign (.index `moe_recv_counter_mapped [.atIndex (.integer 0)])
     (.index `per_rank_buffer [.atIndex (.binary .sub (.ident `num_ranks) (.integer 1)), .atIndex (.ident `rank)])] []

theorem prefix73_eq : prefix73 = .branch (.binary .lt (.ident `tx) (.ident `num_ranks)) [loop73, eq73] [] := rfl

/-- Round 15. **`DD:73`–`DD:77` run** under the column-sum part of `K23SumsInt`; they change only
`per_rank_buffer` and `moe_recv_counter_mapped`. -/
theorem prefix73_run {ctx : Worker} {lib : Ops.Library} {F : Expr.Frame} {N r tx : Nat}
    (hpb : F.names.lookup `per_rank_buffer = some (.region (view r "per_rank_buffer" [N, N])))
    (hmc : F.names.lookup `moe_recv_counter_mapped = some (.region (view r "moe_recv_counter_mapped" [1])))
    (ht : F.names.lookup `tx = some (.integer (tx : Int)))
    (hn : F.names.lookup `num_ranks = some (.integer (N : Int)))
    (hrk : F.names.lookup `rank = some (.integer (r : Int)))
    (hi : F.fixed.contains `i = Bool.false) (hN : N < 2^31)
    (hz : tx < N → ∃ z : Nat → Int, (∀ j < N, (F.memory.cell (prbAddr N r tx j)).readAs .int = some (z j)) ∧
       ∀ k ≤ N, In32 (psum (fun j => nw (z j)) k)) :
    ∃ m, (stmtFx ctx prefix73 lib).run F = .ok {F with memory := m} ∧
      ∀ p : Addr, p.region ≠ ⟨"per_rank_buffer"⟩ → p.region ≠ ⟨"moe_recv_counter_mapped"⟩ →
        m.cell p = F.memory.cell p := by
  rw [prefix73_eq, branch_run (eval_lt_ii ht hn)]
  by_cases htx : tx < N
  · obtain ⟨z, hz, hs⟩ := hz htx
    rw [if_pos (by simpa using htx)]
    obtain ⟨m, hm, hinv, hkeep⟩ := fold73 (ctx := ctx) (lib := lib) hpb ht htx hN hz hs (N - 1) (by omega)
    have hl : (stmtFx ctx loop73 lib).run F = .ok {F with memory := m} := by
      show loopPlan F l73 >>= (fun plan => (Fx.iter (fun b => Fx.scope b (stmtsFx ctx body73 lib)) plan).run F) = _
      rw [loopPlan73 hn hi, ok_bind', Fx.iter_run]
      exact hm
    have hrun : (stmtsFx ctx [loop73, eq73] lib).run F = (stmtsFx ctx [eq73] lib).run {F with memory := m} := by
      show (stmtFx ctx loop73 lib).run F >>= (stmtsFx ctx [eq73] lib).run = _
      rw [hl, ok_bind']
    rw [hrun, stmts_single, eq73, branch_run (eval_eq_ii (f := {F with memory := m}) ht hrk)]
    by_cases e : tx = r
    · subst e
      rw [if_pos (by simp)]
      obtain ⟨v, hv, -⟩ := hinv (N - 1) (by omega)
      have hN1 : ({F with memory := m} : Expr.Frame).names.lookup `num_ranks =
          some (.integer ((N - 1 + 1 : Nat) : Int)) := by
        rw [Nat.sub_add_cancel (by omega)]; exact hn
      have e1 := eval_idx2 (g := {F with memory := m}) (R := N) (C := N) (i := N - 1) (j := tx) (z := v) hpb rfl rfl rfl
        (eval_sub1 hN1 (by omega)) (eval_ident hrk) (by omega) htx (by simpa [view, prbAddr] using hv)
      have e2 := assign_idx1 (g := {F with memory := m}) (L := 1) (i := 0) (x := nw v) hmc rfl rfl rfl
        (eval_int (n := 0) (by norm_num)) (by norm_num)
      rw [stmts_single, show stmtFx ctx (.assign (.index `moe_recv_counter_mapped [.atIndex (.integer 0)])
        (.index `per_rank_buffer [.atIndex (.binary .sub (.ident `num_ranks) (.integer 1)), .atIndex (.ident `rank)])) lib =
        stepFx (.assign (.index `moe_recv_counter_mapped [.atIndex (.integer 0)])
        (.index `per_rank_buffer [.atIndex (.binary .sub (.ident `num_ranks) (.integer 1)), .atIndex (.ident `rank)])) from rfl]
      rw [stepFx_run', Expr.step, e1, ok_bind', e2]
      exact ⟨_, rfl, fun p h1 h2 => by
        rw [DistState.cell_putCell_ne _ (fun e => h2 (by rw [e]; rfl)), hkeep p h1]⟩
    · rw [if_neg (by simpa using e)]
      exact ⟨m, rfl, fun p h1 _ => hkeep p h1⟩
  · rw [if_neg (by simpa using htx)]
    exact ⟨F.memory, rfl, fun _ _ _ => rfl⟩

def sumZero : Statement := .assign (.index `sum [.atIndex (.integer 0)]) (.integer 0)
def loop80 : Statement := .loop [`i] `T.serial [.pos (.integer 0), .pos (.ident `num_ranks)] [upd80]
def sumCeil : Statement := .assign (.index `sum [.atIndex (.integer 0)])
  (.binary .mul (.call `T.ceildiv [.pos (.index `sum [.atIndex (.integer 0)]), .pos (.ident `expert_alignment)])
    (.ident `expert_alignment))
def moeW : Statement :=
  .assign (.index `moe_recv_expert_counter_mapped [.atIndex (.ident `tx)]) (.index `sum [.atIndex (.integer 0)])

theorem expert80_eq : expert80 =
    .branch (.binary .lt (.ident `tx) (.ident `num_local_experts)) [sumAlloc, sumZero, loop80, sumCeil, moeW] [] := rfl

theorem fdiv_range {a A : Int} (hA : 0 < A) (h0 : -2^31 ≤ a) (h1 : a < 2^31) :
    -2^31 ≤ a.fdiv A ∧ a.fdiv A < 2^31 := by
  rw [Int.fdiv_eq_ediv_of_nonneg _ hA.le]
  have e1 := Int.ediv_mul_le a (ne_of_gt hA)
  have e2 := Int.lt_ediv_add_one_mul_self a hA
  constructor <;> nlinarith

/-- The frame after `DD:80`–`DD:86`: `sum` is allocated iff `tx < E / N`. -/
def add80 (N E C T r tx : Nat) (F : Expr.Frame) (m : DistState) : Expr.Frame :=
  if tx < E / N then ⟨m, (`sum, .region (sumRegion N E C T r tx)) :: F.names, `sum :: F.fixed, F.floats⟩
  else {F with memory := m}

/-- Round 15. **`DD:80`–`DD:86` run** under the expert-sum part of `K23SumsInt`. -/
theorem expert80_run {lib : Ops.Library} {F : Expr.Frame} {N E C A T r tx : Nat}
    (hpe : F.names.lookup `per_expert_buffer = some (.region (view r "per_expert_buffer" [N, E / N])))
    (hme : F.names.lookup `moe_recv_expert_counter_mapped =
      some (.region (view r "moe_recv_expert_counter_mapped" [E / N])))
    (ht : F.names.lookup `tx = some (.integer (tx : Int)))
    (hn : F.names.lookup `num_ranks = some (.integer (N : Int)))
    (hle : F.names.lookup `num_local_experts = some (.integer ((E / N : Nat) : Int)))
    (ha : F.names.lookup `expert_alignment = some (.integer (A : Int)))
    (hi : F.fixed.contains `i = Bool.false) (hN : N < 2^31)
    (hw : tx < E / N → ∃ w : Nat → Int, (∀ j < N, (F.memory.cell (pebAddr N E r tx j)).readAs .int = some (w j)) ∧
      (∀ k ≤ N, In32 (psum (fun j => nw (w j)) k)) ∧ 0 < A ∧
      psum (fun j => nw (w j)) N + A < 2^31 ∧
      In32 ((psum (fun j => nw (w j)) N + A - 1).fdiv A * A)) :
    ∃ m, (stmtFx (genArgs N E C T r 0 tx).worker expert80 lib).run F = .ok (add80 N E C T r tx F m) := by
  rw [expert80_eq, branch_run (eval_lt_ii ht hle)]
  by_cases htx : tx < E / N
  · obtain ⟨w, hw, hs, hA, hsa, hq⟩ := hw htx
    rw [if_pos (by simpa using htx)]
    let F1 : Expr.Frame := ⟨F.memory, (`sum, .region (sumRegion N E C T r tx)) :: F.names, `sum :: F.fixed, F.floats⟩
    have hsum1 : F1.names.lookup `sum = some (.region (sumRegion N E C T r tx)) := by simp [F1]
    have hpe1 : F1.names.lookup `per_expert_buffer = some (.region (view r "per_expert_buffer" [N, E / N])) :=
      (lookup_sum rfl).trans hpe
    have hme1 : F1.names.lookup `moe_recv_expert_counter_mapped =
        some (.region (view r "moe_recv_expert_counter_mapped" [E / N])) := (lookup_sum rfl).trans hme
    have ht1 : F1.names.lookup `tx = some (.integer (tx : Int)) := (lookup_sum rfl).trans ht
    have hn1 : F1.names.lookup `num_ranks = some (.integer (N : Int)) := (lookup_sum rfl).trans hn
    have ha1 : F1.names.lookup `expert_alignment = some (.integer (A : Int)) := (lookup_sum rfl).trans ha
    have hi1 : F1.fixed.contains `i = Bool.false := by simpa [F1] using hi
    -- `sum[0] = 0`
    have z2 := assign_idx1 (g := F1) (L := 1) (i := 0) (x := 0) hsum1 rfl rfl rfl (eval_int (n := 0) (by norm_num)) (by norm_num)
    let F2 : Expr.Frame := {F1 with memory := F.memory.putCell (sumAddr N E C T r tx) (VeriTile.Triton.MemCell.of .int 0)}
    have hz2 : (stmtFx (genArgs N E C T r 0 tx).worker sumZero lib).run F1 = .ok F2 := by
      rw [show stmtFx (genArgs N E C T r 0 tx).worker sumZero lib = stepFx sumZero from rfl]
      rw [stepFx_run', sumZero, Expr.step]
      simp only [bind, Except.bind, eval_int (f := F1) (n := 0) (by norm_num), Nat.cast_zero, z2]
      simp [F2, F1, sumAddr, sumRegion, nw]
    -- the `DD:82` loop
    obtain ⟨m3, hm3, hs3, -⟩ := fold80 (ctx := (genArgs N E C T r 0 tx).worker) (lib := lib) (F := F2)
      hsum1 hpe1 ht1 htx hN (by simp [F2]) (fun j hj => by
        rw [show F2.memory = _ from rfl, DistState.cell_putCell_ne _ sumAddr_ne_peb]; exact hw j hj) hs N le_rfl
    have hl3 : (stmtFx (genArgs N E C T r 0 tx).worker loop80 lib).run F2 = .ok {F2 with memory := m3} := by
      show loopPlan F2 l80 >>= (fun plan => (Fx.iter (fun b => Fx.scope b (stmtsFx _ [upd80] lib)) plan).run F2) = _
      rw [loopPlan80 (F := F2) hn1 hi1, ok_bind', Fx.iter_run]
      exact hm3
    -- `sum[0] = T.ceildiv(sum[0], A) * A`
    set S := psum (fun j => nw (w j)) N with hS
    obtain ⟨s0, s1⟩ := hs N le_rfl
    have hc := ceildiv_eval (g := {F2 with memory := m3}) (a := .index `sum [.atIndex (.integer 0)]) (b := .ident `expert_alignment)
      (x := S) (y := A)
      (by rw [eval_idx1 (g := {F2 with memory := m3}) (L := 1) (i := 0) hsum1 rfl rfl rfl (eval_int (n := 0) (by norm_num)) (by norm_num)
            (by simpa [sumAddr, sumRegion] using hs3), nw_of s0 s1])
      (eval_ident ha1) (by exact_mod_cast hA) hsa (by omega)
      (fdiv_range (by exact_mod_cast hA) (by omega) (by omega)).1 (fdiv_range (by exact_mod_cast hA) (by omega) (by omega)).2
    set q := (S + A - 1).fdiv A with hq'
    obtain ⟨q0, q1⟩ := hq
    have z4 := assign_idx1 (g := {F2 with memory := m3}) (L := 1) (i := 0) (x := q * A) hsum1 rfl rfl rfl
      (eval_int (n := 0) (by norm_num)) (by norm_num)
    have hz4 : (stmtFx (genArgs N E C T r 0 tx).worker sumCeil lib).run {F2 with memory := m3} =
        .ok {F2 with memory := m3.putCell (sumAddr N E C T r tx) (VeriTile.Triton.MemCell.of .int (q * A))} := by
      rw [show stmtFx (genArgs N E C T r 0 tx).worker sumCeil lib = stepFx sumCeil from rfl]
      have c0 : (-2147483648 : Int) ≤ q * A := by simpa using q0
      have c1 : q * A < 2147483648 := by simpa using q1
      rw [stepFx_run', sumCeil, Expr.step]
      simp only [bind, Except.bind, eval_mul, hc, eval_ident (f := {F2 with memory := m3}) ha1, binary_mul c0 c1, z4]
      simp [nw_of q0 q1, sumAddr, sumRegion]
    -- `moe_recv_expert_counter_mapped[tx] = sum[0]`
    have hr5 := eval_idx1 (g := {F2 with memory := m3.putCell (sumAddr N E C T r tx) (VeriTile.Triton.MemCell.of .int (q * A))})
      (L := 1) (i := 0) (z := q * A) hsum1 rfl rfl rfl (eval_int (n := 0) (by norm_num)) (by norm_num)
      (by simp [sumAddr, sumRegion])
    have z5 := assign_idx1 (g := {F2 with memory := m3.putCell (sumAddr N E C T r tx) (VeriTile.Triton.MemCell.of .int (q * A))})
      (L := E / N) (i := tx) (x := nw (q * A)) hme1 rfl rfl rfl (eval_ident ht1) htx
    refine ⟨(m3.putCell (sumAddr N E C T r tx) (VeriTile.Triton.MemCell.of .int (q * A))).putCell
      {(view r "moe_recv_expert_counter_mapped" [E / N]).base with
        offset := (view r "moe_recv_expert_counter_mapped" [E / N]).base.offset + tx}
      (VeriTile.Triton.MemCell.of .int (nw (nw (q * A)))), ?_⟩
    show ((stmtFx _ sumAlloc lib).run F >>= fun g => (stmtFx _ sumZero lib).run g >>= fun g =>
      (stmtFx _ loop80 lib).run g >>= fun g => (stmtFx _ sumCeil lib).run g >>= fun g =>
      (stmtFx _ moeW lib).run g >>= fun g => Fx.ok.run g) = _
    rw [sum_run, ok_bind', hz2, ok_bind', hl3, ok_bind', hz4, ok_bind']
    rw [show stmtFx (genArgs N E C T r 0 tx).worker moeW lib = stepFx moeW from rfl]
    rw [stepFx_run', moeW, Expr.step]
    simp only [bind, Except.bind, hr5, z5]
    simp only [add80, if_pos htx]
    rfl
  · rw [if_neg (by simpa using htx)]
    exact ⟨F.memory, by simp only [add80, if_neg htx]; rfl⟩

/-- Round 15. **The named memory premise of `DD:73`–`DD:86`** (CANDIDATE): for `tx < N`, the
column `tx` of `per_rank_buffer` holds integers whose int32 prefix sums stay in int32; for
`tx < E / N`, the column `tx` of `per_expert_buffer` holds integers whose int32 prefix sums stay in
int32, `expert_alignment` is positive, and the `T.ceildiv` intermediate `sum + A` and the product
`ceildiv(sum, A) * A` stay in int32.

**Premise strength limit (round 17), not a refusal.** As a run invariant (`hG` of
`genK23_cta0_link5` and `genK23_cta0_rosters5`: `K23G4` at every reachable memory of the launch's
own runs) this premise is stronger than the source needs, because it must also hold after the
thread's own `DD:75` in-place prefix rewrite. At `N = 2` with the inputs
`num_tokens_per_rank[0] = 2^30` on rank 0 and `0` on rank 1, column 0 of `per_rank_buffer` on rank
0 is `(2^30, 0)` before the rewrite and `(2^30, 2^30)` after it, so its prefix sum reaches `2^31`
and the premise fails at a reachable memory, although the source does not overflow on that valid
input (a hand reading from the round 16 pre-review, not machine-checked). `K23SegPre` (round 17) reads this premise only where the `DD:73`–`DD:86` segment runs,
before the rewrite. **Correction (round 20).** `SyncCut.half` is the same event for every even
phase, so `K23SegPre` also reads this premise at the patched `74` and the `DD:107` arrivals
(`k23Arr_even`, `k23Arr_at107`); at `DD:107` that is after the rewrite. -/
def K23SumsInt (N E A r tx : Nat) (σ : DistState) : Prop :=
  (tx < N → ∃ z : Nat → Int, (∀ j < N, (σ.cell (prbAddr N r tx j)).readAs .int = some (z j)) ∧
     ∀ k ≤ N, In32 (psum (fun j => nw (z j)) k)) ∧
  (tx < E / N → ∃ w : Nat → Int, (∀ j < N, (σ.cell (pebAddr N E r tx j)).readAs .int = some (w j)) ∧
     (∀ k ≤ N, In32 (psum (fun j => nw (w j)) k)) ∧ 0 < A ∧
     psum (fun j => nw (w j)) N + A < 2^31 ∧
     In32 ((psum (fun j => nw (w j)) N + A - 1).fdiv A * A))

/-- The memory whose every cell is the int32 `0`. -/
def zeroMem : DistState := {(DistState.single default : DistState) with cell := fun _ => VeriTile.Triton.MemCell.of .int (0 : Int)}

/-- Round 15. **`K23SumsInt` is satisfiable**: at `N = 1`, `C = 1` (with `E = A = T = 1`), the sizes
premise, `K23CellsInt` and `K23SumsInt` all hold of `zeroMem` for rank `0`, thread `0`. -/
theorem k23SumsInt_sat : K23Sizes 1 1 1 1 1 ∧ K23CellsInt 1 1 0 0 zeroMem ∧ K23SumsInt 1 1 1 0 0 zeroMem := by
  have h0 : nw 0 = 0 := rfl
  have hc : ∀ p, (zeroMem.cell p).readAs .int = some (0 : Int) := fun p => by simp [zeroMem]
  refine ⟨by norm_num [K23Sizes], fun _ => ⟨⟨0, hc _⟩, fun v _ => ⟨0, hc _, by decide⟩⟩, fun _ =>
    ⟨fun _ => 0, fun j _ => hc _, fun k hk => ?_⟩, fun _ => ⟨fun _ => 0, fun j _ => hc _, fun k hk => ?_, by norm_num,
      by simp [psum, h0], by simp [psum, h0, In32]⟩⟩
  all_goals interval_cases k <;> simp [psum, h0, In32]

/-- The bindings `DD:73`–`DD:87` read. -/
structure SegNames (N E A r tx : Nat) (ns : List (Name × Expr.Scalar)) : Prop where
  tx : ns.lookup `tx = some (.integer (tx : Int))
  nr : ns.lookup `num_ranks = some (.integer (N : Int))
  rk : ns.lookup `rank = some (.integer (r : Int))
  nle : ns.lookup `num_local_experts = some (.integer ((E / N : Nat) : Int))
  ea : ns.lookup `expert_alignment = some (.integer (A : Int))
  prb : ns.lookup `per_rank_buffer = some (.region (view r "per_rank_buffer" [N, N]))
  peb : ns.lookup `per_expert_buffer = some (.region (view r "per_expert_buffer" [N, E / N]))
  mrc : ns.lookup `moe_recv_counter_mapped = some (.region (view r "moe_recv_counter_mapped" [1]))
  mrec : ns.lookup `moe_recv_expert_counter_mapped =
    some (.region (view r "moe_recv_expert_counter_mapped" [E / N]))
  thr : ns.lookup SyncCut.threadsName = some (.integer 128)

/-- Round 15. **The local segment `DD:73`–`DD:86` runs** at every memory satisfying `K23SumsInt`. -/
theorem seg73_run {lib : Ops.Library} {F : Expr.Frame} {N E C A T r tx : Nat}
    (hL : SegNames N E A r tx F.names) (hi : F.fixed.contains `i = Bool.false) (hN : N < 2^31)
    (hS : K23SumsInt N E A r tx F.memory) :
    ∃ m, (stmtsFx (genArgs N E C T r 0 tx).worker [prefix73, expert80] lib).run F = .ok (add80 N E C T r tx F m) := by
  obtain ⟨m1, h1, hk⟩ := prefix73_run (ctx := (genArgs N E C T r 0 tx).worker) (lib := lib)
    hL.prb hL.mrc hL.tx hL.nr hL.rk hi hN hS.1
  obtain ⟨m2, h2⟩ := expert80_run (lib := lib) (F := {F with memory := m1}) (C := C) (T := T)
    hL.peb hL.mrec hL.tx hL.nr hL.nle hL.ea hi hN (fun h => by
      obtain ⟨w, hw, rest⟩ := hS.2 h
      exact ⟨w, fun j hj => by rw [show ({F with memory := m1} : Expr.Frame).memory = m1 from rfl,
        hk _ (by simp [pebAddr]) (by simp [pebAddr])]; exact hw j hj, rest⟩)
  refine ⟨m2, ?_⟩
  show (stmtFx _ prefix73 lib).run F >>= (fun g => (stmtFx _ expert80 lib).run g >>= Fx.ok.run) = _
  rw [h1, ok_bind', h2]
  unfold add80; split <;> rfl

/-- The rest of the branch after `DD:87`. -/
def rest87 : List Statement := (bx0 Bool.true).drop 9

theorem drop6_eq : (bx0 Bool.true).drop 6 = prefix73 :: expert80 :: sync :: rest87 := rfl

def names80 (N E C T r tx : Nat) (ns : List (Name × Expr.Scalar)) : List (Name × Expr.Scalar) :=
  if tx < E / N then (`sum, .region (sumRegion N E C T r tx)) :: ns else ns

def fixed80 (N E tx : Nat) (fx : List Name) : List Name := if tx < E / N then `sum :: fx else fx

theorem start_add80 {N E C T r tx : Nat} {F : Expr.Frame} {m : DistState} {l : List Statement} :
    Cursor.start (add80 N E C T r tx F m) l [] =
      ⟨names80 N E C T r tx F.names, fixed80 N E tx F.fixed, F.floats, l, [], none, none⟩ := by
  unfold add80 names80 fixed80; split <;> rfl

theorem names80_lookup {N E C T r tx : Nat} {ns : List (Name × Expr.Scalar)} {n : Name} (h : (n == `sum) = Bool.false) :
    (names80 N E C T r tx ns).lookup n = ns.lookup n := by
  unfold names80; split
  · exact lookup_sum h
  · rfl

/-- The cursor after the `DD:87` arrival. -/
def q87 (N E C T r tx : Nat) (p : Cursor) : Cursor :=
  (⟨names80 N E C T r tx p.names, fixed80 N E tx p.fixed, p.floats, rest87, [], none, none⟩ : Cursor).barrierNext sync 2

/-- CANDIDATE (round 15). **`DD:73`–`DD:87` arrival**: from a cursor before `DD:73` whose bindings
are those of `SegNames` with block-barrier phase `2`, at every memory satisfying `K23SumsInt`, the
local segment `prefix73`, `expert80` runs and the next event is the `T.sync_threads()` arrival
`SyncCut.half ⟨r, [0]⟩ 128 2`. -/
theorem genK23_sync87_arrive (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hN : N < 2^31)
    (p : Cursor) (htodo : p.todo = (bx0 Bool.true).drop 6) (hsig : p.signals = []) (hpend : p.pending = none)
    (hterm : p.terminal = none) (hL : SegNames N E A r tx p.names) (hi : p.fixed.contains `i = Bool.false)
    (hph : p.names.lookup SyncCut.phaseName = some (.integer 2))
    (σ : DistState) (hS : K23SumsInt N E A r tx σ) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next (.ok p) σ =
      .emitGroup ⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 2, .noValue⟩ []
        (fun _ => .ok (q87 N E C T r tx p)) := by
  obtain ⟨m, hm⟩ := seg73_run (lib := genLib plan N E C T r 0 tx) (F := p.frame σ) (C := C) (T := T) hL hi hN hS
  have hcode : p.code = [prefix73, expert80] := by
    simp only [Cursor.code, htodo, hsig, drop6_eq]; rfl
  have hrest : p.rest = sync :: rest87 := by
    simp only [Cursor.rest, htodo, hsig, drop6_eq]; rfl
  have hh : hidesL p.signals Bool.false p.todo = Bool.false := by rw [htodo, hsig]; rfl
  have hn : SyncCut.threadsOf (names80 N E C T r tx p.names) = .ok 128 := by
    unfold SyncCut.threadsOf; rw [names80_lookup rfl, hL.thr]; rfl
  have hk : SyncCut.phaseOf (names80 N E C T r tx p.names) = .ok 2 := by
    unfold SyncCut.phaseOf; rw [names80_lookup rfl, hph]; rfl
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx, (program_eq_hides _ _ _ hh).2 σ,
    next_flat σ hcode hrest (by rw [hsig]; rfl) (by rw [hsig]; rfl) hpend hterm hm, hsig, start_add80,
    show sync = Cursor.syncThreads from rfl, Cursor.resolveCut_syncThreads, worker_agent, genAgent,
    Cursor.resolveBlockBarrier_thread hn hk]
  rfl

/-- The cursor after the `DD:87` return, before `DD:91` (`copy91`). -/
def q88 (N E C T r tx : Nat) (p : Cursor) : Cursor :=
  (⟨(q87 N E C T r tx p).names, (q87 N E C T r tx p).fixed, p.floats, rest87, [], none, none⟩ : Cursor).barrierNext sync 3

/-- CANDIDATE (round 15). **`DD:87` return**: the wait `SyncCut.half ⟨r, [0]⟩ 128 3`; its
continuation is before `DD:91`. -/
theorem genK23_sync87_return (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (p : Cursor) (hL : SegNames N E A r tx p.names)
    (σ : DistState) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next (.ok (q87 N E C T r tx p)) σ =
      .emitGroup ⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 3, .noValue⟩ []
        (fun _ => .ok (q88 N E C T r tx p)) := by
  have e : (Cursor.start ((q87 N E C T r tx p).frame σ) rest87 (q87 N E C T r tx p).signals).names =
      (SyncCut.phaseName, .integer 3) :: names80 N E C T r tx p.names := rfl
  have hn : SyncCut.threadsOf (Cursor.start ((q87 N E C T r tx p).frame σ) rest87 (q87 N E C T r tx p).signals).names =
      .ok 128 := by
    rw [e]; unfold SyncCut.threadsOf; rw [lookup_cons_ne rfl, names80_lookup rfl, hL.thr]; rfl
  have hk : SyncCut.phaseOf (Cursor.start ((q87 N E C T r tx p).frame σ) rest87 (q87 N E C T r tx p).signals).names =
      .ok 3 := by rw [e]; rfl
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx,
    (program_eq_hides _ _ _ (rfl : hidesL (q87 N E C T r tx p).signals Bool.false (q87 N E C T r tx p).todo = Bool.false)).2 σ,
    next_at_site (rest := rest87) σ (rfl : (q87 N E C T r tx p).todo = sync :: rest87) rfl rfl rfl,
    show sync = Cursor.syncThreads from rfl, Cursor.resolveCut_syncThreads, worker_agent, genAgent,
    Cursor.resolveBlockBarrier_thread hn hk]
  rfl

/-- Round 15. The `DD:87` events of a CTA 0 thread. -/
def k23Seg87 (r tx : Nat) : Trace :=
  [(genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 2), (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 3)]

/-- CANDIDATE (round 15). **The uniform walk through `DD:73`–`DD:87`** from a cursor before
`DD:73`, under any premise implying `K23SumsInt`. -/
theorem genK23_uwalk87 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hN : N < 2^31) {G : DistState → Prop}
    (hGS : ∀ σ, G σ → K23SumsInt N E A r tx σ)
    (p : Cursor) (htodo : p.todo = (bx0 Bool.true).drop 6) (hsig : p.signals = []) (hpend : p.pending = none)
    (hterm : p.terminal = none) (hL : SegNames N E A r tx p.names) (hi : p.fixed.contains `i = Bool.false)
    (hph : p.names.lookup SyncCut.phaseName = some (.integer 2)) :
    UWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (.ok p) (k23Seg87 r tx) := by
  have h1 := fun σ hσ => genK23_sync87_arrive plan env σ₀ (C := C) (T := T) hr htx hN p htodo hsig hpend hterm
    hL hi hph σ (hGS σ hσ)
  refine .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ hσ => ⟨_, _, h1 σ hσ, rfl, rfl⟩)
    (fun σ e k vs hσ hn => ?_)
  cases hn.symm.trans (h1 σ hσ)
  have h2 := fun σ' => genK23_sync87_return plan env σ₀ (C := C) (A := A) (T := T) hr htx p hL σ'
  exact .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ' _ => ⟨_, _, h2 σ', rfl, rfl⟩)
    (fun _ _ _ _ _ _ => .nil _)

/-! ### Round 15: the CTA 0 walk through `DD:87` -/

/-- The cursor after the patched `74` return, `tx < N`. -/
noncomputable def p74lt (N E C A T r tx : Nat) (lib : Ops.Library) (σ σ' σ₂ σ₃ : DistState) (x : Expr.Scalar)
    (σ₄ σ₅ σ₆ : DistState) : Cursor :=
  (Cursor.start ((q74lt N E C T r tx lib (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄ σ₅).frame σ₆)
    ((bx0 Bool.true).drop 6) []).barrierNext sync 1

/-- The cursor after the patched `74` return, `tx ≥ N`. -/
noncomputable def p74ge (N E C A T r tx : Nat) (lib : Ops.Library) (σ σ' σ'' σ₄ σ₅ σ₆ : DistState) : Cursor :=
  (Cursor.start ((q74ge N E C T r tx lib (factFrame N E C A T r tx σ none) σ' σ'' σ₄ σ₅).frame σ₆)
    ((bx0 Bool.true).drop 6) []).barrierNext sync 1

theorem segNames_lt (plan : Ops.FillPlan) {N E C A T r tx : Nat} (σ σ' σ₂ σ₃ : DistState) (x : Expr.Scalar)
    (σ₄ σ₅ σ₆ : DistState) :
    SegNames N E A r tx (p74lt N E C A T r tx (genLib plan N E C T r 0 tx) σ σ' σ₂ σ₃ x σ₄ σ₅ σ₆).names ∧
      (p74lt N E C A T r tx (genLib plan N E C T r 0 tx) σ σ' σ₂ σ₃ x σ₄ σ₅ σ₆).fixed.contains `i = Bool.false := by
  unfold p74lt q74lt; rw [acqFrame_eq]
  exact ⟨⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩, rfl⟩

theorem segNames_ge (plan : Ops.FillPlan) {N E C A T r tx : Nat} (σ σ' σ'' σ₄ σ₅ σ₆ : DistState) :
    SegNames N E A r tx (p74ge N E C A T r tx (genLib plan N E C T r 0 tx) σ σ' σ'' σ₄ σ₅ σ₆).names ∧
      (p74ge N E C A T r tx (genLib plan N E C T r 0 tx) σ σ' σ'' σ₄ σ₅ σ₆).fixed.contains `i = Bool.false := by
  obtain ⟨-, R, hR⟩ := acq_run (N := N) (E := E) (C := C) (T := T) (r := r) (tx := tx) (genLib plan N E C T r 0 tx)
    ((q71ge (factFrame N E C A T r tx σ none) σ' σ'' σ₄).frame σ₅)
  unfold p74ge q74ge; rw [hR]
  exact ⟨⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩, rfl⟩

/-- CANDIDATE (round 15). **`genK23_uwalk71_lt` through `DD:87`**: after the patched `74` return
the walk goes on with `genK23_uwalk87`. -/
theorem genK23_uwalk71_lt4 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hN : N < 2^31) {G : DistState → Prop}
    (hGS : ∀ σ, G σ → K23SumsInt N E A r tx σ)
    (σ σ' σ₂ σ₃ σ₄ : DistState) (x : Expr.Scalar) :
    UWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G
      (.ok (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄)) (k23Sync3 N r tx ++ k23Seg87 r tx) := by
  rw [k23Sync3, if_pos hlt]
  have h1 := fun σ₅ => genK23_ld72_next plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt σ σ' σ₂ σ₃ σ₄ σ₅ x
  refine .cons (fun _ h => by simp [ld72Ev] at h) (fun σ₅ _ => ⟨_, _, h1 σ₅, rfl, rfl⟩) (fun σ₅ e k vs _ hn => ?_)
  cases hn.symm.trans (h1 σ₅)
  rcases k72_spec (q72 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄ σ₅) vs
    with ⟨e, he⟩ | ⟨i, h0, h1', he⟩
  · rw [he]; exact .stop fun σ₆ _ => genK23_next_error plan env σ₀ hr htx e σ₆
  · rw [he]
    have h2 := fun σ₆ => genK23_sync74_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      σ σ' σ₂ σ₃ σ₄ σ₅ σ₆ x h0 h1'
    refine .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ₆ _ => ⟨_, _, h2 σ₆, rfl, rfl⟩)
      (fun σ₆ e k vs _ hn => ?_)
    cases hn.symm.trans (h2 σ₆)
    have h3 := fun σ₇ => genK23_sync74_return_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      σ σ' σ₂ σ₃ σ₄ σ₅ σ₇ x
    exact .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ₇ _ => ⟨_, _, h3 σ₇, rfl, rfl⟩)
      (fun σ₇ e k vs _ hn => by
        cases hn.symm.trans (h3 σ₇)
        have hs := segNames_lt plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇
        exact genK23_uwalk87 plan env σ₀ hr htx hN hGS
          (p74lt N E C A T r tx (genLib plan N E C T r 0 tx) σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇) rfl rfl rfl rfl hs.1 hs.2 rfl)

/-- Round 15. The memory premise of the walk through `DD:87`. -/
def K23G4 (N E A r tx : Nat) (σ : DistState) : Prop := K23CellsInt N E r tx σ ∧ K23SumsInt N E A r tx σ

/-- Round 15. The walked trace of a CTA 0 thread through the `DD:87` return. -/
def k23Own4 (N E r tx : Nat) : Trace := k23Own3 N E r tx ++ k23Seg87 r tx

/-- CANDIDATE (round 15). Every start of a CTA 0 thread walks `k23Own4 N E r tx` (through the
`DD:87` return), under `K23G4`. -/
theorem genK23_uwalk4 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hNE : N ≤ E)
    (pc : Except String Cursor)
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some pc) :
    UWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23G4 N E A r tx) pc
      (k23Own4 N E r tx) := by
  have hN : N < 2^31 := by have := hS.2.1; omega
  cases pc with
  | error e => exact .stop fun σ _ => genK23_next_error plan env σ₀ hr htx e σ
  | ok p =>
    by_cases hlt : tx < N
    · rw [k23Own4, k23Own3, List.append_assoc]
      exact genK23_uwalk_lt_tlG plan env σ₀ (fun _ h => h.1) hS hr htx hlt hNE hs _
        (fun σ σ' σ₂ σ₃ σ₄ x => genK23_uwalk71_lt4 plan env σ₀ hr htx hlt hN (fun _ h => h.2) σ σ' σ₂ σ₃ σ₄ x)
    · rw [k23Own4, k23Own3_ge (by omega)]
      exact genK23_uwalk_geG plan env σ₀ hS hr htx (by omega) hs _ (fun σ σ' σ'' σ₄ σ₅ σ₆ =>
        genK23_uwalk87 plan env σ₀ hr htx hN (fun _ h => h.2)
          (p74ge N E C A T r tx (genLib plan N E C T r 0 tx) σ σ' σ'' σ₄ σ₅ σ₆) rfl rfl rfl rfl
          (segNames_ge plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ'' σ₄ σ₅ σ₆).1
          (segNames_ge plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ'' σ₄ σ₅ σ₆).2 rfl)

/-- CANDIDATE (round 15). **`k23Own4` keeps the discipline under `K23Roster`**: the `DD:87`
arrival and return are block-barrier halves `2` and `3`. -/
theorem k23Own4_disc {P : Type} {l : Launch P} {N E r tx : Nat} (hr : r < N) (htx : tx < 128)
    (hro : K23Roster N l) : RosterDiscipline l (k23Own4 N E r tx) := by
  apply RosterDiscipline.of_count
  have hf : (k23Own4 N E r tx).filter k23Count =
      [(genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0),
       (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1),
       (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 2),
       (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3),
       (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 0), (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 1),
       (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 2), (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 3)] := by
    rw [k23Own4, k23Own3, k23Own]
    simp only [List.filter_append]
    rw [show (k23Mid N E r tx).filter k23Count = [] from
        List.filter_eq_nil_iff.2 (fun y hy => by simp [k23Mid_quiet N E r tx y hy])]
    unfold k23Sync3 k23Seg87
    split <;> rfl
  rw [hf]
  obtain ⟨⟨L0, h0, l0, n0, i0, m0⟩, hb⟩ := hro
  obtain ⟨L1, h1, l1, n1, i1, m1⟩ := hb r 0 hr (Nat.succ_pos N)
  have a0 := m0 r tx hr htx
  have a1 := m1 tx htx
  apply RosterDiscipline.of_entries
  intro i hi c hc
  simp at hi
  interval_cases i
  all_goals
    simp [BlocksCut.half, SyncCut.half, Event.bump?, Trace.arrivals]
  all_goals
    intros
    subst_vars
    simp_all [BlocksCut.counter, SyncCut.phaseObject, Counter.IsBarrier]

/-- CANDIDATE (round 15). **The run-to-trace link for CTA 0 through the `DD:87` return**. -/
theorem genK23_cta0_link4 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hNE : N ≤ E)
    {σ : DistState}
    (hG : ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      K23G4 N E A r tx c.mem)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f) :
    ownOf (genAgent r 0 tx) f.trace <+: k23Own4 N E r tx ∨
      k23Own4 N E r tx <+: ownOf (genAgent r 0 tx) f.trace :=
  (Run.k23_ownWalk (genK23_threads plan env σ₀ N E C A T)
    (fun pc hs => genK23_uwalk4 plan env σ₀ hS hr htx hNE pc hs) hG run).1

/-- CANDIDATE (round 15). **`genK23_cta0_rosters` with `k23Own4`**: the not-past hypothesis `hin` now
allows every CTA 0 thread to run through the `DD:87` return. Not covered: runs in which a CTA 0
thread ran past it (`DD:91` and after), and the CTAs `bx ≥ 1` (`K23BxRestRoster`). -/
theorem genK23_cta0_rosters4 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T))
    {σ : DistState} {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hin : ∀ r tx, r < N → tx < 128 →
      ownOf (genAgent r 0 tx) f.trace <+: k23Own4 N E r tx) :
    RosterDiscipline (genK23Launch plan env σ₀ N E C A T) (f.trace.filter fun y => cta0Agent y.1) := by
  apply RosterDiscipline.of_actors
  intro a
  have hff : (f.trace.filter fun y => cta0Agent y.1).filter (fun y => decide (y.1 = a)) =
      if cta0Agent a then ownOf a f.trace else [] := by
    rw [List.filter_filter]
    split
    · exact List.filter_congr (fun y _ => by by_cases e : y.1 = a <;> simp_all)
    · exact List.filter_eq_nil_iff.2 (fun y _ => by by_cases e : y.1 = a <;> simp_all)
  rw [hff]
  cases hs : (genK23Launch plan env σ₀ N E C A T).start a with
  | none =>
    have := (Run.k23_ownWalk (G := fun _ => True) (tr := []) (genK23_threads plan env σ₀ N E C A T)
      (fun pc h => by rw [hs] at h; cases h) (fun _ _ _ => trivial) run).2 hs
    split
    · rw [this]; exact RosterDiscipline.of_quiet (by simp)
    · exact RosterDiscipline.of_quiet (by simp)
  | some pc =>
    obtain ⟨r, bx, tx, hr, -, htx, rfl⟩ := genK23_start_some hs
    cases bx with
    | zero =>
      have e : cta0Agent (genAgent r 0 tx) = Bool.true := rfl
      rw [if_pos e]
      exact (k23Own4_disc hr htx hro).of_prefix (hin r tx hr htx)
    | succ b =>
      have e : cta0Agent (genAgent r (b + 1) tx) = Bool.false := rfl
      rw [if_neg (by simp [e])]
      exact RosterDiscipline.of_quiet (by simp)

#axiomsClean nw_of
#axiomsClean eval_idx2
#axiomsClean assign_idx2
#axiomsClean loopForm73
#axiomsClean loopPlan73
#axiomsClean stepFx_run'
#axiomsClean lookup_cons_ne
#axiomsClean stmts_single
#axiomsClean prbAddr_ne
#axiomsClean eval_sub1
#axiomsClean iter73_step
#axiomsClean fold73
#axiomsClean eval_idx1
#axiomsClean assign_idx1
#axiomsClean sum_run
#axiomsClean loopPlan80
#axiomsClean sumAddr_ne_peb
#axiomsClean iter80_step
#axiomsClean fold80
#axiomsClean lookup_sum
#axiomsClean branch_run
#axiomsClean eval_eq_ii
#axiomsClean eval_lt_ii
#axiomsClean prefix73_eq
#axiomsClean prefix73_run
#axiomsClean expert80_eq
#axiomsClean fdiv_range
#axiomsClean expert80_run
#axiomsClean k23SumsInt_sat
#axiomsClean seg73_run
#axiomsClean drop6_eq
#axiomsClean start_add80
#axiomsClean names80_lookup
#axiomsClean genK23_sync87_arrive
#axiomsClean genK23_sync87_return
#axiomsClean genK23_uwalk87
#axiomsClean segNames_lt
#axiomsClean segNames_ge
#axiomsClean genK23_uwalk71_lt4
#axiomsClean genK23_uwalk4
#axiomsClean k23Own4_disc
#axiomsClean genK23_cta0_link4
#axiomsClean genK23_cta0_rosters4
#axiomsClean genK23_uwalk_itersG
#axiomsClean genK23_uwalk_lt_tlG
#axiomsClean genK23_uwalk_geG
#print axioms k23SumsInt_sat
#print axioms seg73_run
#print axioms genK23_sync87_arrive
#print axioms genK23_sync87_return
#print axioms genK23_uwalk4
#print axioms k23Own4_disc
#print axioms genK23_cta0_link4
#print axioms genK23_cta0_rosters4

/-! ## Round 16: `DD:91`–`DD:99`, patched `104`–`107` and `.finish` -/

/-- Round 16. Patched `104`–`107`, the rest of the branch after `DD:99`. -/
def rest99 : List Statement := [acq, ldAcq, sync]
theorem rest87_eq : rest87 = copy91 :: k23Clears ++ dd70 :: rest99 := rfl

/- `copy91` and the clears are no cut sites, so they run in the local segment before `DD:99`
(evaluation, not proof). -/
#guard Cursor.site [] copy91 == Bool.false
#guard (k23Clears.map (Cursor.site [])) == [Bool.false, Bool.false, Bool.false, Bool.false]
#guard Macro.anyNestedList (Cursor.site []) (copy91 :: k23Clears) == Bool.false
#guard hidesL [] Bool.false rest87 == Bool.false

/-- Round 16. The destinations whose fill-plan entries `(lo, n, v)` the copy and the clears read. -/
def k23Dsts (N C r : Nat) : List Expr.Region :=
  [view r "rank_prefix_matrix" [N, N], view r "channel_start_offset" [C, N], view r "channel_end_offset" [C, N],
   view r "channel_head_idx" [C, N], view r "channel_tail_idx" [C, N]]

/-- Round 16. **The named plan premise** (CANDIDATE): on every rank `r < N`, the fill plan gives the
copy into `rank_prefix_matrix` and the clears of the four channel buffers the thread range
`[0, 128)`, the CTA's 128 threads, as the pinned lowering partitions them (`PlanLoopPartition` over
`T.thread_bounds`). The vector width `v` is left free. -/
def K23Plan (plan : Ops.FillPlan) (N C : Nat) : Prop :=
  ∀ r, r < N → ∀ b ∈ k23Dsts N C r, (plan b).1 = 0 ∧ (plan b).2.1 = 128

/-- CANDIDATE (round 16). `K23Plan` is satisfiable, at every `N`, `C` and vector width `v`. -/
theorem k23Plan_sat (N C v : Nat) : K23Plan (fun _ => (0, 128, v)) N C := fun _ _ _ _ => ⟨rfl, rfl⟩

theorem view_addr {r : Nat} {n : String} {sh : List Nat} {dt : VeriTile.Triton.TileDType} {p : Addr}
    (h : p ∈ (view r n sh dt).addrs) : p.region = ⟨n⟩ := by
  simp [Expr.Region.addrs, Expr.Region.addrAt, view] at h
  obtain ⟨_, _, rfl⟩ := h
  rfl

theorem view_disj {r r' : Nat} {n n' : String} {sh sh' : List Nat} {dt dt' : VeriTile.Triton.TileDType} (hn : n ≠ n') :
    ∀ x ∈ (view r n sh dt).addrs, x ∉ (view r' n' sh' dt').addrs := by
  intro x hx hy
  have e1 := view_addr hx
  have e2 := view_addr hy
  rw [e1] at e2; cases e2; exact hn rfl

theorem copy91_admits {N r tx : Nat} :
    Ops.copyAdmits (genAgent r 0 tx) (view r "per_rank_buffer" [N, N]) (view r "rank_prefix_matrix" [N, N]) = Bool.true := by
  have hnd := Ops.copyIndices_map_nodup (Ops.addrs_nodup_dense2 (r := view r "rank_prefix_matrix" [N, N]) (m := N) (k := N) rfl)
  have hdis := view_disj (r := r) (r' := r) (sh := [N, N]) (sh' := [N, N]) (dt := .int) (dt' := .int)
    (show "per_rank_buffer" ≠ "rank_prefix_matrix" by decide)
  simp [Ops.copyAdmits, genAgent, Agent.cta?, Ops.copySpace, Ops.copyDTypes, Ops.isFragment, view]
  exact ⟨⟨rfl, hdis⟩, hnd⟩

open private copyOperand from VeriTile.TileLang.Exec.Library in
theorem copySide_ident {mode : TileLang.Mode} {names : List (Name × Expr.Scalar)} {n : Name} {other : Option Value}
    {R : Expr.Region} (h : names.lookup n = some (.region R)) :
    Ops.copySide mode names (some (.ident n)) other = .ok R := by
  unfold Ops.copySide
  split <;> simp [copyOperand, h, bind, Except.bind, pure, Except.pure]

theorem copy91_contract {plan : Ops.FillPlan} {N E C T r tx : Nat} {F : Expr.Frame}
    (h1 : F.names.lookup `per_rank_buffer = some (.region (view r "per_rank_buffer" [N, N])))
    (h2 : F.names.lookup `rank_prefix_matrix = some (.region (view r "rank_prefix_matrix" [N, N]))) :
    contractFor (genArgs N E C T r 0 tx).worker.toContext F copy91 (genArgs N E C T r 0 tx).worker.agent
      (genLib plan N E C T r 0 tx) =
      .ok (Ops.threadCopyContract (genArgs N E C T r 0 tx).worker.rounding (genAgent r 0 tx)
        (view r "per_rank_buffer" [N, N]) (view r "rank_prefix_matrix" [N, N])
        (plan (view r "rank_prefix_matrix" [N, N])).1 (plan (view r "rank_prefix_matrix" [N, N])).2.1
        (plan (view r "rank_prefix_matrix" [N, N])).2.2) := by
  obtain ⟨c, hc, hk, hs, hd, hsp, hdp⟩ : ∃ c, copy91.tileOpAt (genArgs N E C T r 0 tx).worker.mode = .ok c ∧
      c.contract = `T.copy ∧ c.operand? `src = some (.ident `per_rank_buffer) ∧
      c.operand? `dst = some (.ident `rank_prefix_matrix) ∧ c.operand? `src_pe = none ∧ c.operand? `dst_pe = none :=
    ⟨_, rfl, rfl, rfl, rfl, rfl, rfl⟩
  have hb : genLib plan N E C T r 0 tx `T.copy = some (Ops.threadCopyBuilder plan (genArgs N E C T r 0 tx).worker.mode
      (genArgs N E C T r 0 tx).worker.rounding) := rfl
  unfold contractFor
  rw [hc]
  simp only [bind, Except.bind, hk, hb, worker_agent]
  simp only [Ops.threadCopyBuilder, Ops.copyBuilder, hs, hd, hsp, hdp, copySide_ident h1, copySide_ident h2]
  simp [view, Ops.copyPartitionSpaces, Expr.denseAxes, bind, Except.bind, pure, Except.pure]

open private regionOperand from VeriTile.TileLang.Ops.Reduce in
theorem clear_contract {plan : Ops.FillPlan} {N E C T r tx : Nat} {F : Expr.Frame} {n : Name} {s : String}
    (h1 : F.names.lookup n = some (.region (view r s [C, N]))) :
    contractFor (genArgs N E C T r 0 tx).worker.toContext F (clearCall n) (genArgs N E C T r 0 tx).worker.agent
      (genLib plan N E C T r 0 tx) =
      .ok (Ops.threadFillContract (genAgent r 0 tx) (view r s [C, N])
        (VeriTile.Triton.MemCell.of .int (VeriTile.Triton.BlockState.defaultCarrier .int))
        (plan (view r s [C, N])).1 (plan (view r s [C, N])).2.1 (plan (view r s [C, N])).2.2) := by
  obtain ⟨c, hc, hk, hs⟩ : ∃ c, (clearCall n).tileOpAt (genArgs N E C T r 0 tx).worker.mode = .ok c ∧
      c.contract = `T.clear ∧ c.operand? `buffer = some (.ident n) :=
    ⟨_, rfl, rfl, rfl⟩
  have hb : genLib plan N E C T r 0 tx `T.clear = some (Ops.threadClearBuilder plan) := rfl
  unfold contractFor
  rw [hc]
  simp only [bind, Except.bind, hk, hb, worker_agent]
  simp only [Ops.threadClearBuilder, hs, regionOperand, h1, Ops.threadFillFor]
  rfl

theorem apply_ok {F : Expr.Frame} {k : Ops.Contract} {msg : String} (h : k.pre F.memory) :
    applyContract F k msg = .ok {F with memory := k.effect F.memory} := by
  simp [applyContract, Ops.Contract.run, h, pure, Except.pure]

theorem copy91_run {plan : Ops.FillPlan} {N E C T r tx : Nat} {F : Expr.Frame}
    (h1 : F.names.lookup `per_rank_buffer = some (.region (view r "per_rank_buffer" [N, N])))
    (h2 : F.names.lookup `rank_prefix_matrix = some (.region (view r "rank_prefix_matrix" [N, N])))
    (hP : (plan (view r "rank_prefix_matrix" [N, N])).1 = 0 ∧ (plan (view r "rank_prefix_matrix" [N, N])).2.1 = 128)
    (htx : tx < 128) :
    ∃ m, (stmtFx (genArgs N E C T r 0 tx).worker copy91 (genLib plan N E C T r 0 tx)).run F = .ok {F with memory := m} := by
  show ∃ m, (contractFor _ F copy91 _ (genLib plan N E C T r 0 tx) >>= fun k => applyContract F k _) = _
  rw [copy91_contract h1 h2, ok_bind']
  exact ⟨_, apply_ok ⟨copy91_admits, rfl, by simp [hP.1, hP.2, Ops.agentThread?, genAgent, htx]⟩⟩

theorem clear_run {plan : Ops.FillPlan} {N E C T r tx : Nat} {F : Expr.Frame} {n : Name} {s : String}
    (h1 : F.names.lookup n = some (.region (view r s [C, N])))
    (hP : (plan (view r s [C, N])).1 = 0 ∧ (plan (view r s [C, N])).2.1 = 128) (htx : tx < 128) :
    ∃ m, (stmtFx (genArgs N E C T r 0 tx).worker (clearCall n) (genLib plan N E C T r 0 tx)).run F =
      .ok {F with memory := m} := by
  show ∃ m, (contractFor _ F (clearCall n) _ (genLib plan N E C T r 0 tx) >>= fun k => applyContract F k _) = _
  rw [clear_contract h1, ok_bind']
  exact ⟨_, apply_ok ⟨⟨rfl, rfl, (ViewName.visible_iff_accessible _ _).2 trivial⟩, rfl, by simp [hP.1, hP.2, Ops.agentThread?, genAgent, htx]⟩⟩

/-- Round 16. The bindings `DD:91`–`DD:99` read. -/
structure Names91 (N C r tx : Nat) (ns : List (Name × Expr.Scalar)) : Prop where
  tx : ns.lookup `tx = some (.integer (tx : Int))
  nr : ns.lookup `num_ranks = some (.integer (N : Int))
  prb : ns.lookup `per_rank_buffer = some (.region (view r "per_rank_buffer" [N, N]))
  rpm : ns.lookup `rank_prefix_matrix = some (.region (view r "rank_prefix_matrix" [N, N]))
  cso : ns.lookup `channel_start_offset = some (.region (view r "channel_start_offset" [C, N]))
  ceo : ns.lookup `channel_end_offset = some (.region (view r "channel_end_offset" [C, N]))
  chi : ns.lookup `channel_head_idx = some (.region (view r "channel_head_idx" [C, N]))
  cti : ns.lookup `channel_tail_idx = some (.region (view r "channel_tail_idx" [C, N]))
  bs : ns.lookup `barrier_signal = some (.region (view r "barrier_signal" [N]))
  key : ns.lookup (BlocksCut.keyName `barrier_signal) = some (.integer 0)
  cnt : ns.lookup (BlocksCut.countName `barrier_signal) = some (.integer ((128 * N : Nat) : Int))
  ph : ns.lookup (BlocksCut.phaseName `barrier_signal) = some (.integer 4)
  wd : ns.lookup (BlocksCut.wordsName `barrier_signal) = some (.integer 0)
  thr : ns.lookup SyncCut.threadsName = some (.integer 128)
  dep : ns.lookup MemCut.deepEPName = some (.boolean Bool.true)

theorem seq_ok {ctx : Worker} {lib : Ops.Library} {s : Statement} {ss : List Statement} {F : Expr.Frame}
    {m : DistState} (h : (stmtFx ctx s lib).run F = .ok {F with memory := m}) :
    (stmtsFx ctx (s :: ss) lib).run F = (stmtsFx ctx ss lib).run {F with memory := m} := by
  show (stmtFx ctx s lib).run F >>= (stmtsFx ctx ss lib).run = _
  rw [h]; rfl

/-- CANDIDATE (round 16). **`DD:91`–`DD:97` run** under the plan premise: the F10c share of
`T.copy(per_rank_buffer, rank_prefix_matrix)` and the F10 shares of the four `T.clear`s. -/
theorem seg91_run {plan : Ops.FillPlan} {N E C T r tx : Nat} {F : Expr.Frame}
    (hL : Names91 N C r tx F.names) (hP : K23Plan plan N C) (hr : r < N) (htx : tx < 128) :
    ∃ m, (stmtsFx (genArgs N E C T r 0 tx).worker (copy91 :: k23Clears) (genLib plan N E C T r 0 tx)).run F =
      .ok {F with memory := m} := by
  have hp := hP r hr
  obtain ⟨m1, e1⟩ := copy91_run (E := E) (T := T) hL.prb hL.rpm (hp _ (by simp [k23Dsts])) htx
  obtain ⟨m2, e2⟩ := clear_run (E := E) (T := T) (F := {F with memory := m1}) hL.cso (hp _ (by simp [k23Dsts])) htx
  obtain ⟨m3, e3⟩ := clear_run (E := E) (T := T) (F := {F with memory := m2}) hL.ceo (hp _ (by simp [k23Dsts])) htx
  obtain ⟨m4, e4⟩ := clear_run (E := E) (T := T) (F := {F with memory := m3}) hL.chi (hp _ (by simp [k23Dsts])) htx
  obtain ⟨m5, e5⟩ := clear_run (E := E) (T := T) (F := {F with memory := m4}) hL.cti (hp _ (by simp [k23Dsts])) htx
  exact ⟨m5, by rw [seq_ok e1, k23Clears, seq_ok e2, seq_ok e3, seq_ok e4, seq_ok e5]; rfl⟩

/-! ### Round 16: the second `DD:70` rendezvous, `DD:99` -/

/-- The cursor `DD:99` is cut on: the bindings of `q`, with patched `104`–`107` left. -/
def c99 (q : Cursor) : Cursor := ⟨q.names, q.fixed, q.floats, rest99, [], none, none⟩

/-- The cursor after the `DD:99` arrival. -/
def a99 (x : Cursor) : Cursor := ((c99 x).rendezvousNext dd70 `barrier_signal 4).withWords `barrier_signal 0

/-- The cursor after the `DD:99` return, before patched `104`. -/
def r99 (x : Cursor) : Cursor := ((c99 (a99 x)).rendezvousNext dd70 `barrier_signal 5).withWords `barrier_signal 0

theorem natOf_key {ns : List (Name × Expr.Scalar)} (h : ns.lookup (BlocksCut.keyName `barrier_signal) = some (.integer 0)) :
    BlocksCut.natOf ns (BlocksCut.keyName `barrier_signal) "key" = .ok 0 := by
  simp [BlocksCut.natOf, h]

theorem phaseOf_of {ns : List (Name × Expr.Scalar)} {k : Nat}
    (h : ns.lookup (BlocksCut.phaseName `barrier_signal) = some (.integer (k : Int))) :
    BlocksCut.phaseOf ns `barrier_signal = .ok k := by
  simp [BlocksCut.phaseOf, h]

/-- CANDIDATE (round 16). **`DD:91`–`DD:99`, `tx < N`: the local segment and the word release.**
From a cursor before `DD:91` with the bindings `Names91`, under the plan premise `K23Plan`, the copy
and the four clears run, and `T.barrier_blocks` (`DD:99`) first releases word `barrier_signal[r]` of
peer `tx`, a singleton group of the thread's own. -/
theorem genK23_dd99_word (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hP : K23Plan plan N C)
    (q : Cursor) (htodo : q.todo = rest87) (hsig : q.signals = []) (hpend : q.pending = none)
    (hterm : q.terminal = none) (hL : Names91 N C r tx q.names) (σ : DistState) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next (.ok q) σ =
      .emitGroup ⟨genAgent r 0 tx, BlocksCut.wordRelease (view r "barrier_signal" [N]).base 1 r tx, .noValue⟩ []
        (fun _ => .ok ((c99 q).wordNext dd70 `barrier_signal 0)) := by
  obtain ⟨m, hm⟩ := seg91_run (E := E) (T := T) (F := q.frame σ) hL hP hr htx
  have hcode : q.code = copy91 :: k23Clears := by simp only [Cursor.code, htodo, hsig, rest87_eq]; rfl
  have hrest : q.rest = dd70 :: rest99 := by simp only [Cursor.rest, htodo, hsig, rest87_eq]; rfl
  have hh : hidesL q.signals Bool.false q.todo = Bool.false := by rw [htodo, hsig]; rfl
  have hN0 : 0 < N := by omega
  have hdd : dd70 = Cursor.rendezvousCall Bool.true `barrier_signal := rfl
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx, (program_eq_hides _ _ _ hh).2 σ,
    next_flat σ hcode hrest (by rw [hsig]; rfl) (by rw [hsig]; rfl) hpend hterm hm, hsig, worker_agent, hdd,
    Cursor.resolveCut_call,
    Cursor.resolveRendezvous_word (k23_site (q := Cursor.start {q.frame σ with memory := m} rest99 []) hr hL.bs
      (natOf_key hL.key) (k23_countOf hN0 hL.cnt) (phaseOf_of hL.ph))
      (by simp [BlocksCut.Site.nextRelease, BlocksCut.Site.releases, hlt, BlocksCut.wordsOf, Cursor.start,
        Cursor.frame, hL.wd]; rfl)]
  have hw : BlocksCut.wordsOf (Cursor.start {q.frame σ with memory := m} rest99 []).names `barrier_signal = 0 := by
    simp [BlocksCut.wordsOf, Cursor.start, Cursor.frame, hL.wd]
  rw [hw]
  rfl

/-- Round 16. The bindings patched `104`–`107` and `DD:99` read. -/
structure Names99 (N r tx : Nat) (ns : List (Name × Expr.Scalar)) : Prop where
  tx : ns.lookup `tx = some (.integer (tx : Int))
  nr : ns.lookup `num_ranks = some (.integer (N : Int))
  bs : ns.lookup `barrier_signal = some (.region (view r "barrier_signal" [N]))
  key : ns.lookup (BlocksCut.keyName `barrier_signal) = some (.integer 0)
  cnt : ns.lookup (BlocksCut.countName `barrier_signal) = some (.integer ((128 * N : Nat) : Int))
  thr : ns.lookup SyncCut.threadsName = some (.integer 128)
  sph : ns.lookup SyncCut.phaseName = some (.integer 4)
  dep : ns.lookup MemCut.deepEPName = some (.boolean Bool.true)

theorem Names99.skip {N r tx : Nat} {ns : List (Name × Expr.Scalar)} (h : Names99 N r tx ns) {n : Name}
    {v : Expr.Scalar} (h1 : (`tx == n) = Bool.false) (h2 : (`num_ranks == n) = Bool.false)
    (h3 : (`barrier_signal == n) = Bool.false) (h4 : (BlocksCut.keyName `barrier_signal == n) = Bool.false)
    (h5 : (BlocksCut.countName `barrier_signal == n) = Bool.false) (h6 : (SyncCut.threadsName == n) = Bool.false)
    (h7 : (SyncCut.phaseName == n) = Bool.false) (h8 : (MemCut.deepEPName == n) = Bool.false) :
    Names99 N r tx ((n, v) :: ns) :=
  ⟨(lookup_cons_ne h1).trans h.tx, (lookup_cons_ne h2).trans h.nr, (lookup_cons_ne h3).trans h.bs,
   (lookup_cons_ne h4).trans h.key, (lookup_cons_ne h5).trans h.cnt, (lookup_cons_ne h6).trans h.thr,
   (lookup_cons_ne h7).trans h.sph, (lookup_cons_ne h8).trans h.dep⟩

theorem names99_of {N C r tx : Nat} {ns : List (Name × Expr.Scalar)} (h : Names91 N C r tx ns)
    (hs : ns.lookup SyncCut.phaseName = some (.integer 4)) : Names99 N r tx ns :=
  ⟨h.tx, h.nr, h.bs, h.key, h.cnt, h.thr, hs, h.dep⟩

/-- The bindings after a rendezvous half of `DD:99`. -/
theorem names99_rv {N r tx k : Nat} {x : Cursor} (h : Names99 N r tx x.names) :
    Names99 N r tx (((c99 x).rendezvousNext dd70 `barrier_signal k).withWords `barrier_signal 0).names :=
  (h.skip rfl rfl rfl rfl rfl rfl rfl rfl).skip rfl rfl rfl rfl rfl rfl rfl rfl

/-- CANDIDATE (round 16). **`DD:99`, `tx < N`: the arrival after the word release**
`half true 0 (128 N) 4`. -/
theorem genK23_dd99_arrive_lt (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) (q : Cursor) (hL : Names91 N C r tx q.names)
    (σ : DistState) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next
        (.ok ((c99 q).wordNext dd70 `barrier_signal 0)) σ =
      .emitGroup ⟨genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 4, .noValue⟩ []
        (fun _ => .ok (a99 ((c99 q).wordNext dd70 `barrier_signal 0))) := by
  have hN0 : 0 < N := by omega
  have hdd : dd70 = Cursor.rendezvousCall Bool.true `barrier_signal := rfl
  have l1 : ∀ {n : Name}, (n == BlocksCut.wordsName `barrier_signal) = Bool.false →
      (Cursor.start (((c99 q).wordNext dd70 `barrier_signal 0).frame σ) rest99 []).names.lookup n = q.names.lookup n :=
    fun h => lookup_cons_ne h
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx, (program_eq_hides _ _ _ rfl).2 σ,
    next_at_site σ rfl (Cursor.site_rendezvousCall _ Bool.true `barrier_signal) rfl rfl,
    worker_agent, hdd, Cursor.resolveCut_call,
    Cursor.resolveRendezvous_eq (k23_site (q := Cursor.start (((c99 q).wordNext (Cursor.rendezvousCall Bool.true `barrier_signal)
      `barrier_signal 0).frame σ) (c99 q).todo ((c99 q).wordNext (Cursor.rendezvousCall Bool.true `barrier_signal)
      `barrier_signal 0).signals) hr ((l1 rfl).trans hL.bs) (natOf_key ((l1 rfl).trans hL.key))
      (k23_countOf hN0 ((l1 rfl).trans hL.cnt)) (phaseOf_of ((l1 rfl).trans hL.ph))) (show 0 < 128 * N by omega)
      (by simp [BlocksCut.Site.nextRelease, BlocksCut.Site.releases, BlocksCut.wordsOf, Cursor.start, Cursor.wordNext,
        Cursor.withWords, Cursor.frame, c99, hlt])]
  rfl

/-- CANDIDATE (round 16). **`DD:91`–`DD:99`, `tx ≥ N`**: the local segment runs under `K23Plan`, no
word is released, and the next event is the arrival `half true 0 (128 N) 4`. -/
theorem genK23_dd99_arrive_ge (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hge : N ≤ tx) (hP : K23Plan plan N C)
    (q : Cursor) (htodo : q.todo = rest87) (hsig : q.signals = []) (hpend : q.pending = none)
    (hterm : q.terminal = none) (hL : Names91 N C r tx q.names) (σ : DistState) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next (.ok q) σ =
      .emitGroup ⟨genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 4, .noValue⟩ []
        (fun _ => .ok (a99 q)) := by
  obtain ⟨m, hm⟩ := seg91_run (E := E) (T := T) (F := q.frame σ) hL hP hr htx
  have hcode : q.code = copy91 :: k23Clears := by simp only [Cursor.code, htodo, hsig, rest87_eq]; rfl
  have hrest : q.rest = dd70 :: rest99 := by simp only [Cursor.rest, htodo, hsig, rest87_eq]; rfl
  have hh : hidesL q.signals Bool.false q.todo = Bool.false := by rw [htodo, hsig]; rfl
  have hN0 : 0 < N := by omega
  have hdd : dd70 = Cursor.rendezvousCall Bool.true `barrier_signal := rfl
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx, (program_eq_hides _ _ _ hh).2 σ,
    next_flat σ hcode hrest (by rw [hsig]; rfl) (by rw [hsig]; rfl) hpend hterm hm, hsig, worker_agent, hdd,
    Cursor.resolveCut_call,
    Cursor.resolveRendezvous_eq (k23_site (q := Cursor.start {q.frame σ with memory := m} rest99 []) hr hL.bs
      (natOf_key hL.key) (k23_countOf hN0 hL.cnt) (phaseOf_of hL.ph)) (show 0 < 128 * N by omega)
      (by simp [BlocksCut.Site.nextRelease, BlocksCut.Site.releases, show ¬ tx < N by omega])]
  rfl

/-- CANDIDATE (round 16). **`DD:99`: the return** `half true 0 (128 N) 5` (a wait at an odd phase
makes no release); its continuation is before patched `104`. -/
theorem genK23_dd99_return (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (x : Cursor) (hx : Names99 N r tx x.names)
    (σ : DistState) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next (.ok (a99 x)) σ =
      .emitGroup ⟨genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 5, .noValue⟩ []
        (fun _ => .ok (r99 x)) := by
  have hN0 : 0 < N := by omega
  have hdd : dd70 = Cursor.rendezvousCall Bool.true `barrier_signal := rfl
  have ha := names99_rv (k := 4) hx
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx, (program_eq_hides _ _ _ rfl).2 σ,
    next_at_site σ (rfl : (a99 x).todo = dd70 :: rest99) (Cursor.site_rendezvousCall [] Bool.true `barrier_signal) rfl rfl,
    worker_agent, hdd, Cursor.resolveCut_call,
    Cursor.resolveRendezvous_eq (k23_site (q := Cursor.start ((a99 x).frame σ) (c99 x).todo (a99 x).signals) hr ha.bs
      (natOf_key ha.key) (k23_countOf hN0 ha.cnt) (phaseOf_of (k := 5) rfl)) (show 0 < 128 * N by omega)
      (by simp [BlocksCut.Site.nextRelease])]
  rfl

/-! ### Round 16: patched `104`–`107` -/

open private Expr.read Expr.lookupView from VeriTile.TileLang.DSL.Expr in
/-- The patched `106` acquire load, on any frame with the `barrier_signal`, `tx` and DeepEP bindings. -/
theorem ld105_ok {N E C T r tx : Nat} (hlt : tx < N) (lib : Ops.Library) (F : Expr.Frame)
    (hbs : F.names.lookup `barrier_signal = some (.region (view r "barrier_signal" [N])))
    (htx' : F.names.lookup `tx = some (.integer (tx : Int)))
    (hdep : F.names.lookup MemCut.deepEPName = some (.boolean Bool.true)) (rest : List Statement) :
    (Cursor.start (acqFrame (genArgs N E C T r 0 tx).worker lib F) rest []).resolveLd (genAgent r 0 tx) ld72Args =
      .ok (.emitGroup ⟨genAgent r 0 tx, ld72Ev r tx, .noValue⟩ []
        (k72 (Cursor.start (acqFrame (genArgs N E C T r 0 tx).worker lib F) rest []))) := by
  rw [acqFrame_eq]
  have hl : ((`barrier_acq, Expr.Scalar.region (acqRegion N E C T r tx)) :: F.names).lookup `barrier_signal =
      some (.region (view r "barrier_signal" [N])) := (lookup_cons_ne rfl).trans hbs
  have ht : ((`barrier_acq, Expr.Scalar.region (acqRegion N E C T r tx)) :: F.names).lookup `tx =
      some (.integer (tx : Int)) := (lookup_cons_ne rfl).trans htx'
  have hs : MemCut.sourceOf (Cursor.start ⟨F.memory, (`barrier_acq, .region (acqRegion N E C T r tx)) :: F.names,
      `barrier_acq :: F.fixed, F.floats⟩ rest []).names = .deepEPIntranode9ba8a605 := by
    show MemCut.sourceOf ((`barrier_acq, Expr.Scalar.region (acqRegion N E C T r tx)) :: F.names) = _
    unfold MemCut.sourceOf; rw [lookup_cons_ne rfl, hdep]
  refine (resolveLd_acq_eq
    (q := Cursor.start ⟨F.memory, (`barrier_acq, .region (acqRegion N E C T r tx)) :: F.names, `barrier_acq :: F.fixed,
      F.floats⟩ rest [])
    (rd := {(acqRegion N E C T r tx) with base := {(acqRegion N E C T r tx).base with
      offset := (acqRegion N E C T r tx).base.offset + (0 : Int).toNat}, axes := []})
    (rs := {(view r "barrier_signal" [N]) with base := {(view r "barrier_signal" [N]).base with
      offset := (view r "barrier_signal" [N]).base.offset + (tx : Int).toNat}, axes := []})
    (Cursor.memCell_eq (by simp) rfl rfl
      (subscripts_zero _)
      (select_dense1 (N := 1) rfl (by omega) (by omega)) rfl rfl rfl) rfl
    (Cursor.memCell_eq (by simp) rfl hl (Cursor.subscripts_ident ht (Cursor.subscripts_nil _))
      (select_dense1 (N := N) rfl (by omega) (by omega)) rfl rfl rfl)
    (p := {(view r "barrier_signal" [N]).base with offset := (view r "barrier_signal" [N]).base.offset + (tx : Int).toNat})
    (by simp [MemCut.peer, view, Agent.rankOf]) (by rw [hs]; rfl)).trans ?_
  simp only [view, Nat.zero_add]
  rfl

theorem lookup_rv {x : Cursor} {k : Nat} {n : Name} (h1 : (n == BlocksCut.wordsName `barrier_signal) = Bool.false)
    (h2 : (n == BlocksCut.phaseName `barrier_signal) = Bool.false) :
    (((c99 x).rendezvousNext dd70 `barrier_signal k).withWords `barrier_signal 0).names.lookup n = x.names.lookup n := by
  show List.lookup n ((_, _) :: (_, _) :: x.names) = _
  rw [lookup_cons_ne h1, lookup_cons_ne h2]

/-- The cursor after the patched `106` load cut. -/
noncomputable def q105 (N E C T r tx : Nat) (lib : Ops.Library) (x : Cursor) (σ : DistState) : Cursor :=
  Cursor.start (acqFrame (genArgs N E C T r 0 tx).worker lib ((r99 x).frame σ)) [sync] []

/-- CANDIDATE (round 16). **Patched `104`–`106`, `tx < N`**: after the `DD:99` return the allocation
runs, the branch is taken, and the next event is the acquire load `ld72Ev r tx`. -/
theorem genK23_ld105_next (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) (x : Cursor) (hx : Names99 N r tx x.names)
    (σ : DistState) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next (.ok (r99 x)) σ =
      .emitGroup ⟨genAgent r 0 tx, ld72Ev r tx, .noValue⟩ [] (k72 (q105 N E C T r tx (genLib plan N E C T r 0 tx) x σ)) := by
  have hy := names99_rv (k := 5) (names99_rv (k := 4) hx)
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx, (program_eq_hides _ _ _ rfl).2 σ]
  obtain ⟨ha, -⟩ := acq_run (N := N) (E := E) (C := C) (T := T) (r := r) (tx := tx) (genLib plan N E C T r 0 tx)
    ((r99 x).frame σ)
  have hc := acq_eval (N := N) (E := E) (C := C) (T := T) (r := r) (tx := tx) (genLib plan N E C T r 0 tx)
    ((r99 x).frame σ) (t := tx) (n := N) hy.tx hy.nr
  rw [decide_eq_true hlt] at hc
  rw [next72_lt (more := []) σ rfl rfl rfl rfl ha hc, worker_agent,
    ld105_ok hlt _ ((r99 x).frame σ) hy.bs hy.tx hy.dep [sync]]
  rfl

/-- The cursor after patched `104`–`106`, before the patched `107` arrival. -/
def b104 (N E C T r tx : Nat) (y : Cursor) : Cursor :=
  ⟨(`barrier_acq, .region (acqRegion N E C T r tx)) :: y.names, `barrier_acq :: y.fixed, y.floats, [], [], none, none⟩

/-- CANDIDATE (round 16). **Patched `106`–`107`, `tx < N`**: after the load returned an int32, the
assignment of `barrier_acq[0]` runs and the next event is the arrival `SyncCut.half ⟨r, [0]⟩ 128 4`. -/
theorem genK23_sync107_arrive_lt (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (x : Cursor) (hx : Names99 N r tx x.names)
    (σ σ' : DistState) {i : Int} (h0 : -2^31 ≤ i) (h1 : i < 2^31) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next
        (.ok {q105 N E C T r tx (genLib plan N E C T r 0 tx) x σ with todo := asg73 (MemCut.literal i) :: [sync]}) σ' =
      .emitGroup ⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 4, .noValue⟩ []
        (fun _ => .ok ((b104 N E C T r tx (r99 x)).barrierNext sync 4)) := by
  have hy := names99_rv (k := 5) (names99_rv (k := 4) hx)
  have hcode : ({q105 N E C T r tx (genLib plan N E C T r 0 tx) x σ with todo := asg73 (MemCut.literal i) :: [sync]} : Cursor).code =
      [asg73 (MemCut.literal i)] := by
    show List.takeWhile (fun s => !Cursor.site [] s) (asg73 (MemCut.literal i) :: [sync]) = _
    rw [List.takeWhile_cons_of_pos (by rw [asg73_site]; rfl),
      List.takeWhile_cons_of_neg (by simp [show Cursor.site [] sync = Bool.true from rfl])]
  have hrest : ({q105 N E C T r tx (genLib plan N E C T r 0 tx) x σ with todo := asg73 (MemCut.literal i) :: [sync]} : Cursor).rest =
      [sync] := by
    show List.dropWhile (fun s => !Cursor.site [] s) (asg73 (MemCut.literal i) :: [sync]) = _
    rw [List.dropWhile_cons_of_pos (by rw [asg73_site]; rfl),
      List.dropWhile_cons_of_neg (by simp [show Cursor.site [] sync = Bool.true from rfl])]
  obtain ⟨m, hm⟩ := asg73_run (ctx := (genArgs N E C T r 0 tx).worker) (lib := genLib plan N E C T r 0 tx)
    (F := ({q105 N E C T r tx (genLib plan N E C T r 0 tx) x σ with todo := asg73 (MemCut.literal i) :: [sync]} : Cursor).frame σ')
    (N := N) (E := E) (C := C) (T := T) (r := r) (tx := tx) h0 h1
    (by unfold q105; rw [acqFrame_eq]; rfl)
  have hh : hidesL ({q105 N E C T r tx (genLib plan N E C T r 0 tx) x σ with todo := asg73 (MemCut.literal i) :: [sync]} : Cursor).signals
      Bool.false ({q105 N E C T r tx (genLib plan N E C T r 0 tx) x σ with todo := asg73 (MemCut.literal i) :: [sync]} : Cursor).todo = Bool.false := by
    show hidesL [] Bool.false (asg73 (MemCut.literal i) :: [sync]) = Bool.false
    unfold asg73 MemCut.literal; split <;> rfl
  have hthr : (b104 N E C T r tx (r99 x)).names.lookup SyncCut.threadsName = some (.integer 128) :=
    (lookup_cons_ne rfl).trans hy.thr
  have hsph : (b104 N E C T r tx (r99 x)).names.lookup SyncCut.phaseName = some (.integer 4) :=
    (lookup_cons_ne rfl).trans hy.sph
  have hn : SyncCut.threadsOf (b104 N E C T r tx (r99 x)).names = .ok 128 := by
    unfold SyncCut.threadsOf; rw [hthr]; rfl
  have hk : SyncCut.phaseOf (b104 N E C T r tx (r99 x)).names = .ok 4 := by
    unfold SyncCut.phaseOf; rw [hsph]; rfl
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx, (program_eq_hides _ _ _ hh).2 σ',
    next_flat σ' hcode hrest rfl (asg73_nested i) rfl rfl hm]
  rw [show sync = Cursor.syncThreads from rfl, Cursor.resolveCut_syncThreads, worker_agent, genAgent,
    Cursor.resolveBlockBarrier_thread (threads := 128) (k := 4) ?hn ?hk]
  · rfl
  · exact hn
  · exact hk

/-- CANDIDATE (round 16). **Patched `104`–`107`, `tx ≥ N`**: after the `DD:99` return the allocation
runs, the acquire branch is skipped, and the next event is the arrival `SyncCut.half ⟨r, [0]⟩ 128 4`. -/
theorem genK23_sync107_arrive_ge (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hge : N ≤ tx) (x : Cursor) (hx : Names99 N r tx x.names)
    (σ : DistState) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next (.ok (r99 x)) σ =
      .emitGroup ⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 4, .noValue⟩ []
        (fun _ => .ok ((b104 N E C T r tx (r99 x)).barrierNext sync 4)) := by
  have hy := names99_rv (k := 5) (names99_rv (k := 4) hx)
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx, (program_eq_hides _ _ _ rfl).2 σ]
  obtain ⟨ha, R, hR⟩ := acq_run (N := N) (E := E) (C := C) (T := T) (r := r) (tx := tx) (genLib plan N E C T r 0 tx)
    ((r99 x).frame σ)
  have hc := acq_eval (N := N) (E := E) (C := C) (T := T) (r := r) (tx := tx) (genLib plan N E C T r 0 tx)
    ((r99 x).frame σ) (t := tx) (n := N) hy.tx hy.nr
  rw [decide_eq_false (by omega)] at hc
  have hthr : (b104 N E C T r tx (r99 x)).names.lookup SyncCut.threadsName = some (.integer 128) :=
    (lookup_cons_ne rfl).trans hy.thr
  have hsph : (b104 N E C T r tx (r99 x)).names.lookup SyncCut.phaseName = some (.integer 4) :=
    (lookup_cons_ne rfl).trans hy.sph
  have hn : SyncCut.threadsOf (b104 N E C T r tx (r99 x)).names = .ok 128 := by
    unfold SyncCut.threadsOf; rw [hthr]; rfl
  have hk : SyncCut.phaseOf (b104 N E C T r tx (r99 x)).names = .ok 4 := by
    unfold SyncCut.phaseOf; rw [hsph]; rfl
  have hcut : (Nested.resume (r99 x) [sync]).cutAfter (genArgs N E C T r 0 tx).worker (genArgs N E C T r 0 tx).signalRegion
      (acqFrame (genArgs N E C T r 0 tx).worker (genLib plan N E C T r 0 tx) ((r99 x).frame σ)) =
      .ok (.emitGroup ⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 4, .noValue⟩ []
        (fun _ => .ok ((b104 N E C T r tx (r99 x)).barrierNext sync 4))) := by
    simp only [Cursor.cutAfter, show (Nested.resume (r99 x) [sync]).rest = [sync] from rfl]
    show (Cursor.start (acqFrame (genArgs N E C T r 0 tx).worker (genLib plan N E C T r 0 tx) ((r99 x).frame σ)) [] []).resolveCut
        Cursor.syncThreads (genArgs N E C T r 0 tx).worker.agent (genArgs N E C T r 0 tx).signalRegion = _
    rw [Cursor.resolveCut_syncThreads, worker_agent, genAgent,
      Cursor.resolveBlockBarrier_thread (q := Cursor.start (acqFrame (genArgs N E C T r 0 tx).worker (genLib plan N E C T r 0 tx)
        ((r99 x).frame σ)) [] []) hn hk]
    rfl
  show ((Nested.walk _ _ (r99 x) _).run ((r99 x).frame σ) >>= fun fr =>
      (Nested.resume (r99 x) fr.2).cutAfter _ _ fr.1).toOption.getD .finish = _
  rw [walk71_ge (more := []) rfl rfl rfl ha hc]
  simp only [Nested.check, hcut, Functor.map, Except.map, bind, Except.bind]
  all_goals rfl

/-- The cursor after the patched `107` return: nothing is left of the branch. -/
def e107 (N E C T r tx : Nat) (y : Cursor) : Cursor :=
  (⟨((b104 N E C T r tx y).barrierNext sync 4).names, ((b104 N E C T r tx y).barrierNext sync 4).fixed, y.floats,
    [], [], none, none⟩ : Cursor).barrierNext sync 5

/-- CANDIDATE (round 16). **Patched `107`: the return** `SyncCut.half ⟨r, [0]⟩ 128 5`. -/
theorem genK23_sync107_return (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (y : Cursor)
    (hthr : y.names.lookup SyncCut.threadsName = some (.integer 128)) (σ : DistState) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next
        (.ok ((b104 N E C T r tx y).barrierNext sync 4)) σ =
      .emitGroup ⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 5, .noValue⟩ []
        (fun _ => .ok (e107 N E C T r tx y)) := by
  have hn : SyncCut.threadsOf ((b104 N E C T r tx y).barrierNext sync 4).names = .ok 128 := by
    unfold SyncCut.threadsOf
    rw [show ((b104 N E C T r tx y).barrierNext sync 4).names.lookup SyncCut.threadsName = some (.integer 128) from
      (lookup_cons_ne rfl).trans ((lookup_cons_ne rfl).trans hthr)]
    rfl
  have hk : SyncCut.phaseOf ((b104 N E C T r tx y).barrierNext sync 4).names = .ok 5 := rfl
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx,
    (program_eq_hides _ _ _ (rfl : hidesL ((b104 N E C T r tx y).barrierNext sync 4).signals Bool.false
      ((b104 N E C T r tx y).barrierNext sync 4).todo = Bool.false)).2 σ,
    next_at_site (rest := []) σ (rfl : ((b104 N E C T r tx y).barrierNext sync 4).todo = [sync]) rfl rfl rfl,
    show sync = Cursor.syncThreads from rfl, Cursor.resolveCut_syncThreads, worker_agent, genAgent,
    Cursor.resolveBlockBarrier_thread (threads := 128) (k := 5) ?hn ?hk]
  · rfl
  · exact hn
  · exact hk

/-- CANDIDATE (round 16). **After patched `107` the thread finishes.** -/
theorem genK23_finish107 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (y : Cursor) (σ : DistState) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next (.ok (e107 N E C T r tx y)) σ = .finish := by
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx, (program_eq_hides _ _ _ rfl).2 σ]
  rfl

/-! ### Round 16: the walk through `DD:91`–`DD:107`, ending in `.finish` -/

/-- Round 16. The `DD:99` and patched `104`–`107` events of a CTA 0 thread. -/
def k23Seg99 (N r tx : Nat) : Trace :=
  (if tx < N then [(genAgent r 0 tx, BlocksCut.wordRelease (view r "barrier_signal" [N]).base 1 r tx)] else []) ++
  [(genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 4), (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 5)] ++
  (if tx < N then [(genAgent r 0 tx, ld72Ev r tx)] else []) ++
  [(genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 4), (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 5)]

/-- CANDIDATE (round 16). **The walk from `DD:91` to `.finish`**: from a cursor before `DD:91` with
the bindings `Names91` and block-barrier phase `4`, under `K23Plan`, the thread emits `k23Seg99`
and then finishes (or finishes earlier, when the patched `106` load continuation fails). Because it
ends in `.finish`, it walks `k23Seg99 N r tx ++ z` for every `z`, under any memory premise. -/
theorem genK23_uwalk99 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hP : K23Plan plan N C) {G : DistState → Prop}
    (q : Cursor) (htodo : q.todo = rest87) (hsig : q.signals = []) (hpend : q.pending = none)
    (hterm : q.terminal = none) (hL : Names91 N C r tx q.names)
    (hsph : q.names.lookup SyncCut.phaseName = some (.integer 4)) (z : Trace) :
    UWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (.ok q) (k23Seg99 N r tx ++ z) := by
  have hx := names99_of hL hsph
  by_cases hlt : tx < N
  · rw [k23Seg99, if_pos hlt, if_pos hlt]
    simp only [List.cons_append, List.nil_append]
    have h1 := genK23_dd99_word plan env σ₀ (E := E) (A := A) (T := T) hr htx hlt hP q htodo hsig hpend hterm hL
    refine .cons (fun _ h => by simp [BlocksCut.wordRelease] at h) (fun σ _ => ⟨_, _, h1 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h1 σ)
    have hw : Names99 N r tx ((c99 q).wordNext dd70 `barrier_signal 0).names := hx.skip rfl rfl rfl rfl rfl rfl rfl rfl
    have h2 := genK23_dd99_arrive_lt plan env σ₀ (E := E) (A := A) (T := T) hr htx hlt q hL
    refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, h2 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h2 σ)
    have h3 := genK23_dd99_return plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx _ hw
    refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, h3 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h3 σ)
    have h4 := genK23_ld105_next plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt _ hw
    refine .cons (fun _ h => by simp [ld72Ev] at h) (fun σ _ => ⟨_, _, h4 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h4 σ)
    rcases k72_spec (q105 N E C T r tx (genLib plan N E C T r 0 tx) ((c99 q).wordNext dd70 `barrier_signal 0) σ) vs
      with ⟨e, he⟩ | ⟨i, h0, h1', he⟩
    · rw [he]; exact .stop fun σ' _ => genK23_next_error plan env σ₀ hr htx e σ'
    · rw [he]
      have h5 := fun σ' => genK23_sync107_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx _ hw σ σ' h0 h1'
      refine .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ' _ => ⟨_, _, h5 σ', rfl, rfl⟩)
        (fun σ' e k vs _ hn => ?_)
      cases hn.symm.trans (h5 σ')
      have h6 := genK23_sync107_return plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
        (r99 ((c99 q).wordNext dd70 `barrier_signal 0)) (names99_rv (k := 5) (names99_rv (k := 4) hw)).thr
      exact .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ'' _ => ⟨_, _, h6 σ'', rfl, rfl⟩)
        (fun σ'' e k vs _ hn => by
          cases hn.symm.trans (h6 σ'')
          exact .stop fun σ₃ _ => genK23_finish107 plan env σ₀ hr htx _ σ₃)
  · rw [k23Seg99, if_neg hlt, if_neg hlt]
    simp only [List.cons_append, List.nil_append]
    have h1 := genK23_dd99_arrive_ge plan env σ₀ (E := E) (A := A) (T := T) hr htx (by omega) hP q htodo hsig hpend hterm hL
    refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, h1 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h1 σ)
    have h3 := genK23_dd99_return plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx q hx
    refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, h3 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h3 σ)
    have h5 := genK23_sync107_arrive_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx (by omega) q hx
    refine .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ _ => ⟨_, _, h5 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h5 σ)
    have h6 := genK23_sync107_return plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      (r99 q) (names99_rv (k := 5) (names99_rv (k := 4) hx)).thr
    exact .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ'' _ => ⟨_, _, h6 σ'', rfl, rfl⟩)
      (fun σ'' e k vs _ hn => by
        cases hn.symm.trans (h6 σ'')
        exact .stop fun σ₃ _ => genK23_finish107 plan env σ₀ hr htx _ σ₃)

/-- CANDIDATE (round 16). **`genK23_uwalk87` with a continuation**: after the `DD:87` return the walk
goes on with any walk from `q88`. -/
theorem genK23_uwalk87G (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hN : N < 2^31) {G : DistState → Prop}
    (hGS : ∀ σ, G σ → K23SumsInt N E A r tx σ)
    (p : Cursor) (htodo : p.todo = (bx0 Bool.true).drop 6) (hsig : p.signals = []) (hpend : p.pending = none)
    (hterm : p.terminal = none) (hL : SegNames N E A r tx p.names) (hi : p.fixed.contains `i = Bool.false)
    (hph : p.names.lookup SyncCut.phaseName = some (.integer 2)) {tl : Trace}
    (hk : UWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (.ok (q88 N E C T r tx p)) tl) :
    UWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (.ok p) (k23Seg87 r tx ++ tl) := by
  have h1 := fun σ hσ => genK23_sync87_arrive plan env σ₀ (C := C) (T := T) hr htx hN p htodo hsig hpend hterm
    hL hi hph σ (hGS σ hσ)
  refine .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ hσ => ⟨_, _, h1 σ hσ, rfl, rfl⟩)
    (fun σ e k vs hσ hn => ?_)
  cases hn.symm.trans (h1 σ hσ)
  have h2 := fun σ' => genK23_sync87_return plan env σ₀ (C := C) (A := A) (T := T) hr htx p hL σ'
  exact .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ' _ => ⟨_, _, h2 σ', rfl, rfl⟩)
    (fun σ' e k vs _ hn => by cases hn.symm.trans (h2 σ'); exact hk)

theorem lookup_q88 {N E C T r tx : Nat} {p : Cursor} {n : Name} (h1 : (n == SyncCut.phaseName) = Bool.false)
    (h2 : (n == `sum) = Bool.false) : (q88 N E C T r tx p).names.lookup n = p.names.lookup n := by
  show List.lookup n ((SyncCut.phaseName, _) :: (SyncCut.phaseName, _) :: names80 N E C T r tx p.names) = _
  rw [lookup_cons_ne h1, lookup_cons_ne h1, names80_lookup h2]

theorem names91_q88 {N E C T r tx : Nat} {p : Cursor} (h : Names91 N C r tx p.names) :
    Names91 N C r tx (q88 N E C T r tx p).names :=
  ⟨(lookup_q88 rfl rfl).trans h.tx, (lookup_q88 rfl rfl).trans h.nr, (lookup_q88 rfl rfl).trans h.prb,
   (lookup_q88 rfl rfl).trans h.rpm, (lookup_q88 rfl rfl).trans h.cso, (lookup_q88 rfl rfl).trans h.ceo,
   (lookup_q88 rfl rfl).trans h.chi, (lookup_q88 rfl rfl).trans h.cti, (lookup_q88 rfl rfl).trans h.bs,
   (lookup_q88 rfl rfl).trans h.key, (lookup_q88 rfl rfl).trans h.cnt, (lookup_q88 rfl rfl).trans h.ph,
   (lookup_q88 rfl rfl).trans h.wd, (lookup_q88 rfl rfl).trans h.thr, (lookup_q88 rfl rfl).trans h.dep⟩

theorem names91_lt (plan : Ops.FillPlan) {N E C A T r tx : Nat} (σ σ' σ₂ σ₃ : DistState) (x : Expr.Scalar)
    (σ₄ σ₅ σ₆ : DistState) :
    Names91 N C r tx (p74lt N E C A T r tx (genLib plan N E C T r 0 tx) σ σ' σ₂ σ₃ x σ₄ σ₅ σ₆).names := by
  unfold p74lt q74lt; rw [acqFrame_eq]
  exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

theorem names91_ge (plan : Ops.FillPlan) {N E C A T r tx : Nat} (σ σ' σ'' σ₄ σ₅ σ₆ : DistState) :
    Names91 N C r tx (p74ge N E C A T r tx (genLib plan N E C T r 0 tx) σ σ' σ'' σ₄ σ₅ σ₆).names := by
  obtain ⟨-, R, hR⟩ := acq_run (N := N) (E := E) (C := C) (T := T) (r := r) (tx := tx) (genLib plan N E C T r 0 tx)
    ((q71ge (factFrame N E C A T r tx σ none) σ' σ'' σ₄).frame σ₅)
  unfold p74ge q74ge; rw [hR]
  exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

/-- CANDIDATE (round 16). **`genK23_uwalk71_lt4` through patched `107`**: after the `DD:87` return the
walk goes on with `genK23_uwalk99`, so it ends in `.finish`. -/
theorem genK23_uwalk71_lt5 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hN : N < 2^31) (hP : K23Plan plan N C)
    {G : DistState → Prop} (hGS : ∀ σ, G σ → K23SumsInt N E A r tx σ)
    (σ σ' σ₂ σ₃ σ₄ : DistState) (x : Expr.Scalar) (z : Trace) :
    UWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G
      (.ok (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄))
      (k23Sync3 N r tx ++ (k23Seg87 r tx ++ (k23Seg99 N r tx ++ z))) := by
  rw [k23Sync3, if_pos hlt]
  have h1 := fun σ₅ => genK23_ld72_next plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt σ σ' σ₂ σ₃ σ₄ σ₅ x
  refine .cons (fun _ h => by simp [ld72Ev] at h) (fun σ₅ _ => ⟨_, _, h1 σ₅, rfl, rfl⟩) (fun σ₅ e k vs _ hn => ?_)
  cases hn.symm.trans (h1 σ₅)
  rcases k72_spec (q72 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄ σ₅) vs
    with ⟨e, he⟩ | ⟨i, h0, h1', he⟩
  · rw [he]; exact .stop fun σ₆ _ => genK23_next_error plan env σ₀ hr htx e σ₆
  · rw [he]
    have h2 := fun σ₆ => genK23_sync74_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      σ σ' σ₂ σ₃ σ₄ σ₅ σ₆ x h0 h1'
    refine .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ₆ _ => ⟨_, _, h2 σ₆, rfl, rfl⟩)
      (fun σ₆ e k vs _ hn => ?_)
    cases hn.symm.trans (h2 σ₆)
    have h3 := fun σ₇ => genK23_sync74_return_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      σ σ' σ₂ σ₃ σ₄ σ₅ σ₇ x
    exact .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ₇ _ => ⟨_, _, h3 σ₇, rfl, rfl⟩)
      (fun σ₇ e k vs _ hn => by
        cases hn.symm.trans (h3 σ₇)
        have hs := segNames_lt plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇
        exact genK23_uwalk87G plan env σ₀ hr htx hN hGS
          (p74lt N E C A T r tx (genLib plan N E C T r 0 tx) σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇) rfl rfl rfl rfl hs.1 hs.2 rfl
          (genK23_uwalk99 plan env σ₀ hr htx hP _ rfl rfl rfl rfl
            (names91_q88 (names91_lt plan σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇)) rfl z))

/-- Round 16. The walked trace of a CTA 0 thread through the patched `107` return, where it finishes. -/
def k23Own5 (N E r tx : Nat) : Trace := k23Own4 N E r tx ++ k23Seg99 N r tx

/-- CANDIDATE (round 16). **Every start of a CTA 0 thread walks `k23Own5 N E r tx` and then
finishes**, under `K23G4` and the plan premise `K23Plan`: it walks `k23Own5 N E r tx ++ z` for
every `z`. -/
theorem genK23_uwalk5 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hr : r < N) (htx : tx < 128)
    (hNE : N ≤ E) (pc : Except String Cursor)
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some pc) (z : Trace) :
    UWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23G4 N E A r tx) pc
      (k23Own5 N E r tx ++ z) := by
  have hN : N < 2^31 := by have := hS.2.1; omega
  cases pc with
  | error e => exact .stop fun σ _ => genK23_next_error plan env σ₀ hr htx e σ
  | ok p =>
    by_cases hlt : tx < N
    · simp only [k23Own5, k23Own4, k23Own3, List.append_assoc]
      exact genK23_uwalk_lt_tlG plan env σ₀ (fun _ h => h.1) hS hr htx hlt hNE hs _
        (fun σ σ' σ₂ σ₃ σ₄ x => genK23_uwalk71_lt5 plan env σ₀ hr htx hlt hN hP (fun _ h => h.2) σ σ' σ₂ σ₃ σ₄ x z)
    · simp only [k23Own5, k23Own4, k23Own3_ge (show N ≤ tx by omega), List.append_assoc]
      exact genK23_uwalk_geG plan env σ₀ hS hr htx (by omega) hs _ (fun σ σ' σ'' σ₄ σ₅ σ₆ =>
        genK23_uwalk87G plan env σ₀ hr htx hN (fun _ h => h.2)
          (p74ge N E C A T r tx (genLib plan N E C T r 0 tx) σ σ' σ'' σ₄ σ₅ σ₆) rfl rfl rfl rfl
          (segNames_ge plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ'' σ₄ σ₅ σ₆).1
          (segNames_ge plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ'' σ₄ σ₅ σ₆).2 rfl
          (genK23_uwalk99 plan env σ₀ hr htx hP _ rfl rfl rfl rfl
            (names91_q88 (names91_ge plan σ σ' σ'' σ₄ σ₅ σ₆)) rfl z))

/-- If a list is a prefix of, or extends, `tr ++ [y]` for two different `y`, it is a prefix of `tr`. -/
theorem prefix_of_ext {α : Type} {l tr : List α} {y₁ y₂ : α} (hne : y₁ ≠ y₂)
    (h₁ : l <+: tr ++ [y₁] ∨ tr ++ [y₁] <+: l) (h₂ : l <+: tr ++ [y₂] ∨ tr ++ [y₂] <+: l) : l <+: tr := by
  by_cases hl : l.length ≤ tr.length
  · rcases h₁ with h | h
    · exact List.prefix_of_prefix_length_le h (List.prefix_append _ _) hl
    · have := h.length_le; simp at this; omega
  · have up : ∀ {y}, (l <+: tr ++ [y] ∨ tr ++ [y] <+: l) → tr ++ [y] <+: l := fun {y} h => by
      rcases h with h | h
      · have := h.length_le; simp at this
        exact (h.eq_of_length (by simp; omega)) ▸ List.prefix_refl _
      · exact h
    have a₁ := up h₁
    have a₂ := up h₂
    have e := (List.prefix_of_prefix_length_le a₁ a₂ (by simp)).eq_of_length (by simp)
    exact absurd (by simpa using e) hne

/-- CANDIDATE (round 16). **The run-to-trace link for CTA 0 through `.finish`**: in every run, the
entries of a CTA 0 thread are a prefix of `k23Own5`. No run takes a CTA 0 thread past its walked
events, because the walk ends in `.finish`. -/
theorem genK23_cta0_link5 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hr : r < N) (htx : tx < 128)
    (hNE : N ≤ E) {σ : DistState}
    (hG : ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      K23G4 N E A r tx c.mem)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f) :
    ownOf (genAgent r 0 tx) f.trace <+: k23Own5 N E r tx := by
  have h := fun z => (Run.k23_ownWalk (genK23_threads plan env σ₀ N E C A T)
    (fun pc hs => genK23_uwalk5 plan env σ₀ hS hP hr htx hNE pc hs z) hG run).1
  exact prefix_of_ext (y₁ := (genAgent r 0 tx, ld72Ev r 0)) (y₂ := (genAgent r 0 tx, ld72Ev r 1))
    (by simp [ld72Ev]) (h _) (h _)

set_option maxHeartbeats 1600000 in
/-- CANDIDATE (round 16). **`k23Own5` keeps the discipline under `K23Roster`**: the `DD:99` arrival
and return are rendezvous halves `4` and `5`, and patched `107` gives block-barrier halves `4`
and `5`. -/
theorem k23Own5_disc {P : Type} {l : Launch P} {N E r tx : Nat} (hr : r < N) (htx : tx < 128)
    (hro : K23Roster N l) : RosterDiscipline l (k23Own5 N E r tx) := by
  apply RosterDiscipline.of_count
  have hf : (k23Own5 N E r tx).filter k23Count =
      [(genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0),
       (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1),
       (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 2),
       (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3),
       (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 0), (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 1),
       (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 2), (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 3),
       (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 4),
       (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 5),
       (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 4), (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 5)] := by
    rw [k23Own5, k23Own4, k23Own3, k23Own]
    simp only [List.filter_append]
    rw [show (k23Mid N E r tx).filter k23Count = [] from
        List.filter_eq_nil_iff.2 (fun y hy => by simp [k23Mid_quiet N E r tx y hy])]
    unfold k23Sync3 k23Seg87 k23Seg99
    by_cases h : tx < N <;> simp only [h, ↓reduceIte] <;> rfl
  rw [hf]
  obtain ⟨⟨L0, h0, l0, n0, i0, m0⟩, hb⟩ := hro
  obtain ⟨L1, h1, l1, n1, i1, m1⟩ := hb r 0 hr (Nat.succ_pos N)
  have a0 := m0 r tx hr htx
  have a1 := m1 tx htx
  apply RosterDiscipline.of_entries
  intro i hi c hc
  simp at hi
  interval_cases i
  all_goals
    simp [BlocksCut.half, SyncCut.half, Event.bump?, Trace.arrivals]
  all_goals
    intros
    subst_vars
    simp_all [BlocksCut.counter, SyncCut.phaseObject, Counter.IsBarrier]

/-- CANDIDATE (round 16). **The roster discipline of the CTA 0 entries of every run, without the
not-past hypothesis**: under `K23Roster`, the plan premise `K23Plan` and the memory premise `K23G4`
of each CTA 0 thread in every run, the CTA 0 entries of every run keep the discipline. Not covered:
the CTAs `bx ≥ 1` (`K23BxRestRoster`, held for #2887).

**Possibly vacuous (hG).** `hG` is a reachability premise on the launch's own memory, not a premise
on the input, and no instance discharges it: `genK23_cta0_rosters5_N2` discharges every other
premise at `N = 2`, and `k23N2_hG_initial` gives `hG` only in the zero-step run. It is also
stronger than the source needs (a premise strength limit, not a refusal; see `K23SumsInt`): at
`N = 2` it excludes the valid input `(2^30, 0)` (a hand reading, not machine-checked).
`genK23_cta0_rosters5Y` weakens it to `hSeg`. -/
theorem genK23_cta0_rosters5 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    (hG : ∀ r tx, r < N → tx < 128 → ∀ sched c,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
        K23G4 N E A r tx c.mem)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f) :
    RosterDiscipline (genK23Launch plan env σ₀ N E C A T) (f.trace.filter fun y => cta0Agent y.1) := by
  apply RosterDiscipline.of_actors
  intro a
  have hff : (f.trace.filter fun y => cta0Agent y.1).filter (fun y => decide (y.1 = a)) =
      if cta0Agent a then ownOf a f.trace else [] := by
    rw [List.filter_filter]
    split
    · exact List.filter_congr (fun y _ => by by_cases e : y.1 = a <;> simp_all)
    · exact List.filter_eq_nil_iff.2 (fun y _ => by by_cases e : y.1 = a <;> simp_all)
  rw [hff]
  cases hs : (genK23Launch plan env σ₀ N E C A T).start a with
  | none =>
    have := (Run.k23_ownWalk (G := fun _ => True) (tr := []) (genK23_threads plan env σ₀ N E C A T)
      (fun pc h => by rw [hs] at h; cases h) (fun _ _ _ => trivial) run).2 hs
    split
    · rw [this]; exact RosterDiscipline.of_quiet (by simp)
    · exact RosterDiscipline.of_quiet (by simp)
  | some pc =>
    obtain ⟨r, bx, tx, hr, -, htx, rfl⟩ := genK23_start_some hs
    cases bx with
    | zero =>
      have e : cta0Agent (genAgent r 0 tx) = Bool.true := rfl
      rw [if_pos e]
      exact (k23Own5_disc hr htx hro).of_prefix
        (genK23_cta0_link5 plan env σ₀ hS hP hr htx hNE (hG r tx hr htx) run)
    | succ b =>
      have e : cta0Agent (genAgent r (b + 1) tx) = Bool.false := rfl
      rw [if_neg (by simp [e])]
      exact RosterDiscipline.of_quiet (by simp)

#axiomsClean rest87_eq
#axiomsClean k23Plan_sat
#axiomsClean view_addr
#axiomsClean view_disj
#axiomsClean copy91_admits
#axiomsClean copySide_ident
#axiomsClean copy91_contract
#axiomsClean clear_contract
#axiomsClean apply_ok
#axiomsClean copy91_run
#axiomsClean clear_run
#axiomsClean seq_ok
#axiomsClean seg91_run
#axiomsClean natOf_key
#axiomsClean phaseOf_of
#axiomsClean genK23_dd99_word
#axiomsClean Names99.skip
#axiomsClean names99_of
#axiomsClean names99_rv
#axiomsClean genK23_dd99_arrive_lt
#axiomsClean genK23_dd99_arrive_ge
#axiomsClean genK23_dd99_return
#axiomsClean ld105_ok
#axiomsClean lookup_rv
#axiomsClean genK23_ld105_next
#axiomsClean genK23_sync107_arrive_lt
#axiomsClean genK23_sync107_arrive_ge
#axiomsClean genK23_sync107_return
#axiomsClean genK23_finish107
#axiomsClean genK23_uwalk99
#axiomsClean genK23_uwalk87G
#axiomsClean lookup_q88
#axiomsClean names91_q88
#axiomsClean names91_lt
#axiomsClean names91_ge
#axiomsClean genK23_uwalk71_lt5
#axiomsClean genK23_uwalk5
#axiomsClean prefix_of_ext
#axiomsClean genK23_cta0_link5
#axiomsClean k23Own5_disc
#axiomsClean genK23_cta0_rosters5
#print axioms k23Plan_sat
#print axioms seg91_run
#print axioms genK23_dd99_word
#print axioms genK23_dd99_arrive_ge
#print axioms genK23_dd99_return
#print axioms genK23_ld105_next
#print axioms genK23_sync107_arrive_lt
#print axioms genK23_sync107_arrive_ge
#print axioms genK23_sync107_return
#print axioms genK23_finish107
#print axioms genK23_uwalk99
#print axioms genK23_uwalk5
#print axioms genK23_cta0_link5
#print axioms k23Own5_disc
#print axioms genK23_cta0_rosters5


/-! ## Round 17: the memory premise read where each segment runs, and an `N = 2` instance -/

/-- Round 17. **A walk of one agent's own events with a premise per entry.** As `UWalk`, but the
memory premise `G y` of the head entry `y` is read only at the memory where the segment before `y`
runs; a stop finishes at every memory. -/
inductive UWalkY {P : Type} (l : Launch P) (a : Agent) (G : Agent × Event → DistState → Prop) : P → Trace → Prop
  | nil (pc : P) : UWalkY l a G pc []
  | cons {pc : P} {y : Agent × Event} {tr : Trace} (hni : ∀ t, y.2 ≠ .initiate t)
      (h : ∀ σ, G y σ → ∃ e k, (l.program a).next pc σ = .emitGroup e [] k ∧ e.actor = a ∧
        (e.actor, e.event) = y)
      (tail : ∀ σ e k vs, G y σ → (l.program a).next pc σ = .emitGroup e [] k → UWalkY l a G (k vs) tr) :
      UWalkY l a G pc (y :: tr)
  | stop {pc : P} {tr : Trace} (hf : ∀ σ, (l.program a).next pc σ = .finish) : UWalkY l a G pc tr

/-- Round 17. A walk that needs no memory premise is a walk under any per-entry premise. -/
theorem UWalk.toY {P : Type} {l : Launch P} {a : Agent} {G : Agent × Event → DistState → Prop}
    {pc : P} {tr : Trace} (w : UWalk l a (fun _ => True) pc tr) : UWalkY l a G pc tr := by
  induction w with
  | nil pc => exact .nil pc
  | cons hni h _ ih => exact .cons hni (fun σ _ => h σ trivial) (fun σ e k vs _ hn => ih σ e k vs trivial hn)
  | stop hf => exact .stop fun σ => hf σ trivial

/-- Round 17. **The per-entry memory premise of a CTA 0 thread** (CANDIDATE, named). Before the
`DD:66` store (`tx < N`), the `DD:66` cell holds an integer; before the `DD:68` store of iteration
`v`, that `DD:68` cell holds an integer whose int32 truncation is not `-2^31`; before the `DD:87`
arrival, `K23SumsInt`. Each part is read only at the memory where the segment before that entry
runs, so `K23SumsInt` is read before the thread's own `DD:75` prefix rewrite, not after it. Every
other entry needs nothing. **Correction (round 20).** The `DD:87` arrival entry is equal to the
patched `74` and the `DD:107` arrival entries (`k23Arr_even`), so part 3 is also read at those
two entries, and at `DD:107` it is read after the own rewrite (`k23Arr_at107`). -/
def K23SegPre (N E A r tx : Nat) (y : Agent × Event) (σ : DistState) : Prop :=
  (y = (genAgent r 0 tx, .access .store ⟨.global tx, ⟨"per_rank_buffer"⟩, r * N + tx⟩ .plain) → tx < N →
     ∃ z, (σ.cell ⟨.global r, ⟨"num_tokens_per_rank"⟩, tx⟩).readAs .int = some z) ∧
  (∀ v < E / N, y = st68Tr N E r tx v → tx < N →
     ∃ z, (σ.cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * (E / N) + v⟩).readAs .int = some z ∧
       -2^31 < (Int32.ofInt z).toInt) ∧
  (y = (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 2) → K23SumsInt N E A r tx σ)

/-- Round 17. `K23SegPre` is weaker than `K23G4`, at every entry. -/
theorem k23SegPre_of_G4 {N E A r tx : Nat} {σ : DistState} (h : K23G4 N E A r tx σ) (y : Agent × Event) :
    K23SegPre N E A r tx y σ :=
  ⟨fun _ hlt => (h.1 hlt).1, fun v hv _ hlt => (h.1 hlt).2 v hv, fun _ => h.2⟩

/-- Round 17. The patched `72` and `105` acquire loads need no premise. -/
theorem k23SegPre_ld72 (N E A r tx i : Nat) (σ : DistState) : K23SegPre N E A r tx (genAgent r 0 tx, ld72Ev r i) σ :=
  ⟨fun h => by simp [ld72Ev] at h, fun _ _ h => by simp [ld72Ev, st68Tr] at h,
   fun h => by simp [ld72Ev, SyncCut.half] at h⟩

/-- Round 17. The link invariant of `Run.k23_ownWalkY`. -/
def LinkInvY {P : Type} (l : Launch P) (a : Agent) (G : Agent × Event → DistState → Prop) (tr : Trace) (c : Config P) : Prop :=
  (∀ b, c.pc b ≠ none → (l.start b).isSome) ∧
  (l.start a = none → c.pc a = none ∧ ownOf a c.trace = [] ∧ ∀ o ∈ c.pending, o.owner ≠ a) ∧
  (tr <+: ownOf a c.trace ∨
    ∃ done y rest, tr = done ++ y :: rest ∧ ownOf a c.trace = done ∧ (∀ o ∈ c.pending, o.owner ≠ a) ∧
      ((∃ pc, c.pc a = some (.ready pc) ∧ UWalkY l a G pc (y :: rest)) ∨
       (∃ h k, c.pc a = some (.waiting h [] k) ∧ h.actor = a ∧ (h.actor, h.event) = y ∧
          (∀ t, y.2 ≠ .initiate t) ∧ ∀ vs, UWalkY l a G (k vs) rest) ∨ c.pc a = none))

theorem LinkInvY.step {P : Type} {l : Launch P} {a : Agent} {G : Agent × Event → DistState → Prop} {tr : Trace}
    (hthr : ∀ b, (l.start b).isSome → ∃ c g t, b = .thread c g t)
    {s u : Config P} {ch : Choice} (inv : LinkInvY l a G tr s)
    (hG : ∀ pc, s.pc a = some (.ready pc) → ∀ y, ownOf a s.trace ++ [y] <+: tr → G y s.mem) (move : step l s ch u) :
    LinkInvY l a G tr u := by
  obtain ⟨st, none_, main⟩ := inv
  cases move with
  | @segment b pc seg mem atPC _ _ _ _ =>
    have htr : ∀ (m : DistState) (o : Occurrence), o.event? = none →
        Machine.trace ⟨m, s.history ++ [o], s.pending⟩ = s.trace := fun m o ho => by
      simp [Machine.trace, List.filterMap_append, ho]
    refine ⟨fun b' hb' => ?_, fun hn => ?_, ?_⟩
    · by_cases e : b' = b
      · subst e; exact st b' (by rw [atPC]; simp)
      · simp only [Function.update_of_ne e] at hb'; exact st b' hb'
    · obtain ⟨h1, h2, h3⟩ := none_ hn
      have hb : b ≠ a := by rintro rfl; rw [h1] at atPC; cases atPC
      exact ⟨by simp only [Function.update_of_ne (Ne.symm hb)]; exact h1, by rw [htr _ _ rfl]; exact h2, h3⟩
    · show tr <+: ownOf a (Machine.trace _) ∨ _
      rw [htr _ _ rfl]
      rcases main with hp | ⟨done, y, rest, e1, e2, e3, hc⟩
      · exact .inl hp
      refine .inr ⟨done, y, rest, e1, e2, e3, ?_⟩
      by_cases e : b = a
      · subst e
        rcases hc with ⟨pc', h1, w⟩ | ⟨h, k, h1, -⟩ | h1 <;> rw [h1] at atPC <;> cases atPC
        have hGy := hG _ h1 y ⟨rest, by rw [e1, e2]; simp⟩
        cases w with
        | stop hf => exact .inr (.inr (by simp [hf s.mem, Next.cursor]))
        | cons hni hw tl =>
          obtain ⟨e', k, hn, ha, hy⟩ := hw s.mem hGy
          refine .inr (.inl ⟨e', k, ?_, ha, hy, hni, fun vs => tl s.mem e' k vs hGy hn⟩)
          simp [hn, Next.cursor]
      · simp only [Function.update_of_ne (Ne.symm e)]; exact hc
  | @fire b h t k final values atPC owned events =>
    obtain ⟨hh, hp⟩ := FireGroup.k23Shape events
    obtain ⟨c, g, t', rfl⟩ := hthr b (st b (by rw [atPC]; simp))
    have hact : ∀ x ∈ h :: t, x.actor = .thread c g t' := fun x hx => by
      have := owned x hx; simpa [Agent.within] using this
    have htr : Machine.trace final = s.trace ++ (h :: t).map (fun x => (x.actor, x.event)) := by
      rw [Machine.trace, hh, List.filterMap_append]
      simp [Machine.trace, Occurrence.event?, List.filterMap_map]
    have hu : ∀ x : Config P, x = { final with pc := Function.update s.pc (.thread c g t') (some (.ready (k values))) } →
        x.trace = final.trace := fun x hx => by subst hx; rfl
    refine ⟨fun b' hb' => ?_, fun hn => ?_, ?_⟩
    · by_cases e : b' = .thread c g t'
      · subst e; exact st _ (by rw [atPC]; simp)
      · simp only [Function.update_of_ne e] at hb'; exact st b' hb'
    · obtain ⟨h1, h2, h3⟩ := none_ hn
      have hb : Agent.thread c g t' ≠ a := by rintro rfl; rw [h1] at atPC; cases atPC
      refine ⟨by simp only [Function.update_of_ne (Ne.symm hb)]; exact h1, ?_, fun o ho => ?_⟩
      · rw [hu _ rfl, htr, ownOf_append, h2]
        simp only [ownOf, List.nil_append, List.filter_eq_nil_iff]
        intro y hy
        obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy
        simp [hact x hx, hb]
      · rcases hp o ho with ho | ⟨x, hx, e, -⟩
        · exact h3 o ho
        · rw [← e, hact x hx]; exact hb
    · show tr <+: ownOf a (Machine.trace final) ∨ _
      rw [htr, ownOf_append]
      rcases main with hpre | ⟨done, y, rest, e1, e2, e3, hc⟩
      · exact .inl (hpre.trans (List.prefix_append _ _))
      by_cases e : Agent.thread c g t' = a
      · subst e
        rcases hc with ⟨pc', h1, -⟩ | ⟨h', k', h1, ha, hy, e4, hk⟩ | h1 <;> rw [h1] at atPC <;> cases atPC
        have hnew : ownOf (.thread c g t') ([h].map fun x => (x.actor, x.event)) = [y] := by
          simp [ownOf, ha, ← hy]
        rw [hnew, e2]
        cases rest with
        | nil => exact .inl (by rw [e1])
        | cons y' rest' =>
          have hw := hk values
          refine .inr ⟨done ++ [y], y', rest', by rw [e1]; simp, rfl, fun o ho => ?_, ?_⟩
          · rcases hp o ho with ho | ⟨x, hx, e, tt, he⟩
            · exact e3 o ho
            · simp only [List.mem_singleton] at hx; subst hx
              exact absurd (by rw [← hy]; exact he) (e4 tt)
          · exact .inl ⟨_, by simp, hw⟩
      · have hnew : ownOf a ((h :: t).map fun x => (x.actor, x.event)) = [] := by
          simp only [ownOf, List.filter_eq_nil_iff]
          intro y hy
          obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy
          simp [hact x hx, e]
        rw [hnew, List.append_nil]
        refine .inr ⟨done, y, rest, e1, e2, fun o ho => ?_, ?_⟩
        · rcases hp o ho with ho | ⟨x, hx, e', -⟩
          · exact e3 o ho
          · rw [← e', hact x hx]; exact e
        · simp only [Function.update_of_ne (Ne.symm e)]; exact hc
  | @deliver pre post o b old outstanding _ _ _ _ _ _ =>
    have ho : o ∈ s.pending := by rw [outstanding]; simp
    have hsub : ∀ o' ∈ pre ++ post, o' ∈ s.pending := fun o' h' => by
      rw [outstanding]; simp only [List.mem_append, List.mem_cons] at h' ⊢; tauto
    have htr : ∀ m : DistState, Machine.trace ⟨m, s.history ++ [.delivered o.owner o.transfer o.start],
        pre ++ post⟩ = s.trace ++ [(o.owner, .complete o.transfer)] := fun m => by
      simp [Machine.trace, Occurrence.event?, List.filterMap_append]
    refine ⟨st, fun hn => ?_, ?_⟩
    · obtain ⟨h1, h2, h3⟩ := none_ hn
      refine ⟨h1, ?_, fun o' h' => h3 o' (hsub o' h')⟩
      show ownOf a (Machine.trace _) = []
      rw [htr, ownOf_append, h2]; simp [ownOf, h3 o ho]
    · show tr <+: ownOf a (Machine.trace _) ∨ _
      rw [htr, ownOf_append]
      rcases main with hpre | ⟨done, y, rest, e1, e2, e3, hc⟩
      · exact .inl (hpre.trans (List.prefix_append _ _))
      · refine .inr ⟨done, y, rest, e1, ?_, fun o' h' => e3 o' (hsub o' h'), hc⟩
        rw [e2]; simp [ownOf, e3 o ho]

/-- CANDIDATE (round 17). **`Run.k23_ownWalk` with the premise read per entry, where the segment
runs**: if every start of `a` walks `tr` with per-entry premises `G` (`UWalkY`), and in every run,
whenever `a` is ready to run the segment before its next walked entry `y`, `G y` holds at that
memory, then the entries of `a` are a prefix of `tr` or extend it. -/
theorem Run.k23_ownWalkY {P : Type} {l : Launch P} {a : Agent} {G : Agent × Event → DistState → Prop} {tr : Trace}
    {σ : DistState} (hthr : ∀ b, (l.start b).isSome → ∃ c g t, b = .thread c g t)
    (hwalk : ∀ pc, l.start a = some pc → UWalkY l a G pc tr)
    (hG : ∀ sched c, Run l (l.initial σ) sched c → ∀ pc, c.pc a = some (.ready pc) →
      ∀ y, ownOf a c.trace ++ [y] <+: tr → G y c.mem)
    {sched : Schedule} {f : Config P} (run : Run l (l.initial σ) sched f) :
    (ownOf a f.trace <+: tr ∨ tr <+: ownOf a f.trace) ∧ (l.start a = none → ownOf a f.trace = []) := by
  have go : ∀ {s u : Config P} {cs pre}, Run l (l.initial σ) pre s → Run l s cs u →
      LinkInvY l a G tr s → LinkInvY l a G tr u := by
    intro s u cs pre r0 r
    induction r generalizing pre with
    | nil => exact id
    | cons first _ ih =>
      exact fun inv => ih (k23Run_snoc r0 first) (inv.step hthr (hG _ _ r0) first)
  have h0 : (l.initial σ).trace = [] := rfl
  have inv0 : LinkInvY l a G tr (l.initial σ) := by
    refine ⟨fun b hb => ?_, fun hn => ⟨by simp [Launch.initial, hn], by rw [h0]; rfl, by simp [Launch.initial]⟩, ?_⟩
    · cases hs : l.start b <;> simp_all [Launch.initial]
    · cases tr with
      | nil => exact .inl (List.nil_prefix)
      | cons y rest =>
        cases hs : l.start a with
        | none => exact .inr ⟨[], y, rest, rfl, by rw [h0]; rfl, by simp [Launch.initial],
            .inr (.inr (by simp [Launch.initial, hs]))⟩
        | some pc =>
          exact .inr ⟨[], y, rest, rfl, by rw [h0]; rfl, by simp [Launch.initial],
              .inl ⟨pc, by simp [Launch.initial, hs], hwalk pc hs⟩⟩
  have inv := go (.nil _) run inv0
  obtain ⟨-, hnone, main⟩ := inv
  refine ⟨?_, fun hn => (hnone hn).2.1⟩
  rcases main with hp | ⟨done, y, rest, e1, e2, -⟩
  · exact .inr hp
  · exact .inl (by rw [e2, e1]; exact List.prefix_append _ _)

/-- Round 17. `genK23_uwalk_itersG` with the per-entry premise `K23SegPre`. -/
theorem genK23_uwalk_itersY (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hE : E < 2^31)
    (σ σ' σ'' : DistState) (z66 : Int) {R : List Statement} {tl : Trace}
    (hk : ∀ vl wl σl, vl < E / N → -2^31 < wl → wl < 2^31 →
      UWalkY (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23SegPre N E A r tx)
        (.ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σl) vl [rb68 wl] [] R)) tl) :
    ∀ (vs : List Nat) (v : Nat) (w : Int) (σa : DistState), v < E / N → -2^31 < w → w < 2^31 →
      (∀ v' ∈ vs, v' < E / N) →
      UWalkY (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23SegPre N E A r tx)
        (.ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σa) v [rb68 w] vs R))
        (vs.map (st68Tr N E r tx) ++ tl)
  | [], v, w, σa, hv, hw0, hw1, _ => hk v w σa hv hw0 hw1
  | v' :: vs, v, w, σa, hv, hw0, hw1, hvs => by
    have hv' : v' < E / N := hvs v' (List.mem_cons_self ..)
    refine .cons (fun _ h => by cases h) (fun σ₁ hG => ?_) (fun σ₁ e k _ hG hn => ?_)
    · obtain ⟨z, hz, hw⟩ := hG.2.1 v' hv' rfl hlt
      exact ⟨_, _, genK23_dd68_next_cell plan env σ₀ hr htx hlt hE σ σ' σ'' σa σ₁ hv hv' hw0 hw1 hz hw, rfl, rfl⟩
    · obtain ⟨z, hz, hw⟩ := hG.2.1 v' hv' rfl hlt
      rw [genK23_dd68_next_cell plan env σ₀ hr htx hlt hE σ σ' σ'' σa σ₁ hv hv' hw0 hw1 hz hw] at hn
      cases hn
      exact genK23_uwalk_itersY plan env σ₀ hr htx hlt hE σ σ' σ'' z66 hk vs v' _ σ₁ hv' hw (Int32.toInt_lt _)
        (fun x hx => hvs x (List.mem_cons_of_mem _ hx))

/-- Round 17. `genK23_uwalk_lt_tlG` with the per-entry premise `K23SegPre`. -/
theorem genK23_uwalk_lt_tlY (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hlt : tx < N)
    (hNE : N ≤ E) {p : Cursor}
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p))
    (tl : Trace) (hk : ∀ σ σ' σ₂ σ₃ σ₄ x, UWalkY (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx)
      (K23SegPre N E A r tx) (.ok (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄)) tl) :
    UWalkY (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23SegPre N E A r tx) (.ok p)
      (k23Own N r tx (k23Mid N E r tx) ++ tl) := by
  have hE : E < 2^31 := hS.2.2.1
  have hk0 : 0 < E / N := Nat.div_pos hNE hS.1
  have e : k23Own N r tx (k23Mid N E r tx) ++ tl =
      (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0) ::
      (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1) ::
      (genAgent r 0 tx, .access .store ⟨.global tx, ⟨"per_rank_buffer"⟩, r * N + tx⟩ .plain) ::
      st68Tr N E r tx 0 :: ((List.range (E / N)).tail.map (st68Tr N E r tx) ++
        ((genAgent r 0 tx, BlocksCut.wordRelease (view r "barrier_signal" [N]).base 1 r tx) ::
         (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 2) ::
         (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3) :: tl)) := by
    rw [k23Own, k23Mid, if_pos hlt, range_cons hk0]
    simp
  rw [e]
  have hc := fun σ σ' => genK23_cta0_chain k23ScalarPin plan env σ₀ hS hr htx hs σ σ' σ'
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, (hc σ σ).1, rfl, rfl⟩)
    (fun σ e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ).1)
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ' _ => ⟨_, _, (hc σ σ').2.1, rfl, rfl⟩)
    (fun σ' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ').2.1)
  refine .cons (fun _ h => by cases h) (fun σ'' hG => ?_) (fun σ'' e k _ hG hn => ?_)
  · obtain ⟨z, hz⟩ := hG.1 rfl hlt
    exact ⟨_, _, genK23_dd66_next plan env σ₀ hr htx hlt σ σ' σ'' hz, rfl, rfl⟩
  obtain ⟨z66, hz66⟩ := hG.1 rfl hlt
  cases hn.symm.trans (genK23_dd66_next plan env σ₀ hr htx hlt σ σ' σ'' hz66)
  have h0 : ∀ σ₁ : DistState, K23SegPre N E A r tx (st68Tr N E r tx 0) σ₁ → ∃ z,
      (σ₁.cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * (E / N)⟩).readAs .int = some z ∧
        -2^31 < (Int32.ofInt z).toInt := fun σ₁ hG => by
    obtain ⟨z, hz, hw⟩ := hG.2.1 0 hk0 rfl hlt
    exact ⟨z, by simpa using hz, hw⟩
  refine .cons (fun _ h => by cases h) (fun σ₁ hG => ?_) (fun σ₁ e k _ hG hn => ?_)
  · obtain ⟨z, hz, hw⟩ := h0 σ₁ hG
    exact ⟨_, _, genK23_cta0_dd67_st plan env σ₀ (C := C) (A := A) (T := T) (z66 := z66) hr htx hlt hNE hE
      (q65 (factFrame N E C A T r tx σ none) σ') rfl σ σ' σ'' σ₁ hz hw, rfl, rfl⟩
  obtain ⟨z, hz, hw⟩ := h0 σ₁ hG
  rw [genK23_cta0_dd67_st plan env σ₀ (C := C) (A := A) (T := T) (z66 := z66) hr htx hlt hNE hE
      (q65 (factFrame N E C A T r tx σ none) σ') rfl σ σ' σ'' σ₁ hz hw] at hn
  cases hn
  refine genK23_uwalk_itersY plan env σ₀ hr htx hlt hE σ σ' σ'' z66 (fun vl wl σl hvl hwl0 hwl1 => ?_)
    (List.range (E / N)).tail 0 _ σ₁ hk0 hw (Int32.toInt_lt _)
    (fun x hx => List.mem_range.1 (List.mem_of_mem_tail hx))
  have h5 := fun σr => genK23_dd68_last_lt plan env σ₀ (C := C) (A := A) (T := T) hr htx hlt hE σ σ' σ'' σl σr
    hvl hwl0 hwl1 (z66 := z66)
  refine .cons (fun _ h => by simp [BlocksCut.wordRelease] at h) (fun σr _ => ⟨_, _, h5 σr, rfl, rfl⟩)
    (fun σr e k _ _ hn => ?_)
  cases hn.symm.trans (h5 σr)
  have h6 := fun σa => genK23_dd70_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt σ σ' σl σa
    (.integer (Int32.ofInt z66).toInt) (bx0 Bool.true).tail.tail.tail
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σa _ => ⟨_, _, h6 σa, rfl, rfl⟩)
    (fun σa e k _ _ hn => ?_)
  cases hn.symm.trans (h6 σa)
  have h7 := fun σb => genK23_dd70_return_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σl σa σb
    (.integer (Int32.ofInt z66).toInt)
  exact .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σb _ => ⟨_, _, h7 σb, rfl, rfl⟩)
    (fun σb e k _ _ hn => by cases hn.symm.trans (h7 σb); exact hk σ σ' σl σa σb _)

/-- Round 17. `genK23_uwalk_geG` with the per-entry premise `K23SegPre`. -/
theorem genK23_uwalk_geY (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hge : N ≤ tx)
    {p : Cursor} (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p))
    (tl : Trace) (hk : ∀ σ σ' σ'' σ₄ σ₅ σ₆, UWalkY (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23SegPre N E A r tx)
      (.ok ((Cursor.start ((q74ge N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none)
        σ' σ'' σ₄ σ₅).frame σ₆) ((bx0 Bool.true).drop 6) []).barrierNext sync 1)) tl) :
    UWalkY (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23SegPre N E A r tx) (.ok p)
      (k23Own2 N E r tx ++ tl) := by
  rw [k23Own2, k23Sync, k23Mid, if_neg (by omega), if_neg (by omega)]
  have hc := fun σ σ' σ'' => genK23_cta0_dd70_ge plan env σ₀ hS hr htx hge hs σ σ' σ''
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, (hc σ σ σ).1, rfl, rfl⟩)
    (fun σ e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ σ).1)
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ' _ => ⟨_, _, (hc σ σ' σ').2.1, rfl, rfl⟩)
    (fun σ' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ' σ').2.1)
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ'' _ => ⟨_, _, (hc σ σ' σ'').2.2, rfl, rfl⟩)
    (fun σ'' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ' σ'').2.2)
  have h4 := fun σb => genK23_dd70_return_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σ'' σb
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ₄ _ => ⟨_, _, h4 σ₄, rfl, rfl⟩)
    (fun σ₄ e k _ _ hn => ?_)
  cases hn.symm.trans (h4 σ₄)
  have h5 := fun σ₅ => genK23_sync74_arrive_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hge σ σ' σ'' σ₄ σ₅
  refine .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ₅ _ => ⟨_, _, h5 σ₅, rfl, rfl⟩)
    (fun σ₅ e k _ _ hn => ?_)
  cases hn.symm.trans (h5 σ₅)
  have h6 := fun σ₆ => genK23_sync74_return_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σ'' σ₄ σ₅ σ₆
  exact .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ₆ _ => ⟨_, _, h6 σ₆, rfl, rfl⟩)
    (fun σ₆ e k _ _ hn => by cases hn.symm.trans (h6 σ₆); exact hk σ σ' σ'' σ₄ σ₅ σ₆)

/-- Round 17. `genK23_uwalk87G` with the per-entry premise: `K23SumsInt` is read only at the
memory where the `DD:73`–`DD:86` segment runs, before its in-place prefix rewrite. -/
theorem genK23_uwalk87Y (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hN : N < 2^31)
    (p : Cursor) (htodo : p.todo = (bx0 Bool.true).drop 6) (hsig : p.signals = []) (hpend : p.pending = none)
    (hterm : p.terminal = none) (hL : SegNames N E A r tx p.names) (hi : p.fixed.contains `i = Bool.false)
    (hph : p.names.lookup SyncCut.phaseName = some (.integer 2)) {tl : Trace}
    (hk : UWalkY (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23SegPre N E A r tx) (.ok (q88 N E C T r tx p)) tl) :
    UWalkY (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23SegPre N E A r tx) (.ok p) (k23Seg87 r tx ++ tl) := by
  have h1 := fun σ (hσ : K23SegPre N E A r tx (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 2) σ) => genK23_sync87_arrive plan env σ₀ (C := C) (T := T) hr htx hN p htodo hsig hpend hterm
    hL hi hph σ (hσ.2.2 rfl)
  refine .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ hσ => ⟨_, _, h1 σ hσ, rfl, rfl⟩)
    (fun σ e k vs hσ hn => ?_)
  cases hn.symm.trans (h1 σ hσ)
  have h2 := fun σ' => genK23_sync87_return plan env σ₀ (C := C) (A := A) (T := T) hr htx p hL σ'
  exact .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ' _ => ⟨_, _, h2 σ', rfl, rfl⟩)
    (fun σ' e k vs _ hn => by cases hn.symm.trans (h2 σ'); exact hk)

/-- Round 17. `genK23_uwalk71_lt5` with the per-entry premise `K23SegPre`. -/
theorem genK23_uwalk71_lt5Y (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hN : N < 2^31) (hP : K23Plan plan N C)
    (σ σ' σ₂ σ₃ σ₄ : DistState) (x : Expr.Scalar) (z : Trace) :
    UWalkY (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23SegPre N E A r tx)
      (.ok (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄))
      (k23Sync3 N r tx ++ (k23Seg87 r tx ++ (k23Seg99 N r tx ++ z))) := by
  rw [k23Sync3, if_pos hlt]
  have h1 := fun σ₅ => genK23_ld72_next plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt σ σ' σ₂ σ₃ σ₄ σ₅ x
  refine .cons (fun _ h => by simp [ld72Ev] at h) (fun σ₅ _ => ⟨_, _, h1 σ₅, rfl, rfl⟩) (fun σ₅ e k vs _ hn => ?_)
  cases hn.symm.trans (h1 σ₅)
  rcases k72_spec (q72 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄ σ₅) vs
    with ⟨e, he⟩ | ⟨i, h0, h1', he⟩
  · rw [he]; exact .stop fun σ₆ => genK23_next_error plan env σ₀ hr htx e σ₆
  · rw [he]
    have h2 := fun σ₆ => genK23_sync74_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      σ σ' σ₂ σ₃ σ₄ σ₅ σ₆ x h0 h1'
    refine .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ₆ _ => ⟨_, _, h2 σ₆, rfl, rfl⟩)
      (fun σ₆ e k vs _ hn => ?_)
    cases hn.symm.trans (h2 σ₆)
    have h3 := fun σ₇ => genK23_sync74_return_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      σ σ' σ₂ σ₃ σ₄ σ₅ σ₇ x
    exact .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ₇ _ => ⟨_, _, h3 σ₇, rfl, rfl⟩)
      (fun σ₇ e k vs _ hn => by
        cases hn.symm.trans (h3 σ₇)
        have hs := segNames_lt plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇
        exact genK23_uwalk87Y plan env σ₀ hr htx hN
          (p74lt N E C A T r tx (genLib plan N E C T r 0 tx) σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇) rfl rfl rfl rfl hs.1 hs.2 rfl
          (UWalk.toY (genK23_uwalk99 (G := fun _ => True) plan env σ₀ hr htx hP _ rfl rfl rfl rfl
            (names91_q88 (names91_lt plan σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇)) rfl z)))

/-- CANDIDATE (round 17). **`genK23_uwalk5` with the per-entry premise `K23SegPre`**: the
`DD:66` cell is read only where the `DD:65`–`DD:66` segment runs, each `DD:68` cell only where its
iteration runs, and `K23SumsInt` only where the `DD:73`–`DD:86` segment runs. -/
theorem genK23_uwalk5Y (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hr : r < N) (htx : tx < 128)
    (hNE : N ≤ E) (pc : Except String Cursor)
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some pc) (z : Trace) :
    UWalkY (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23SegPre N E A r tx) pc
      (k23Own5 N E r tx ++ z) := by
  have hN : N < 2^31 := by have := hS.2.1; omega
  cases pc with
  | error e => exact .stop fun σ => genK23_next_error plan env σ₀ hr htx e σ
  | ok p =>
    by_cases hlt : tx < N
    · simp only [k23Own5, k23Own4, k23Own3, List.append_assoc]
      exact genK23_uwalk_lt_tlY plan env σ₀ hS hr htx hlt hNE hs _
        (fun σ σ' σ₂ σ₃ σ₄ x => genK23_uwalk71_lt5Y plan env σ₀ hr htx hlt hN hP σ σ' σ₂ σ₃ σ₄ x z)
    · simp only [k23Own5, k23Own4, k23Own3_ge (show N ≤ tx by omega), List.append_assoc]
      exact genK23_uwalk_geY plan env σ₀ hS hr htx (by omega) hs _ (fun σ σ' σ'' σ₄ σ₅ σ₆ =>
        genK23_uwalk87Y plan env σ₀ hr htx hN
          (p74ge N E C A T r tx (genLib plan N E C T r 0 tx) σ σ' σ'' σ₄ σ₅ σ₆) rfl rfl rfl rfl
          (segNames_ge plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ'' σ₄ σ₅ σ₆).1
          (segNames_ge plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ'' σ₄ σ₅ σ₆).2 rfl
          (UWalk.toY (genK23_uwalk99 (G := fun _ => True) plan env σ₀ hr htx hP _ rfl rfl rfl rfl
            (names91_q88 (names91_ge plan σ σ' σ'' σ₄ σ₅ σ₆)) rfl z)))

/-- CANDIDATE (round 17). **The run-to-trace link for CTA 0 with the premise where each segment
runs**: in every run, the entries of a CTA 0 thread are a prefix of `k23Own5`, if in every run,
whenever the thread is ready to run the segment before its next walked entry `y`, `K23SegPre y`
holds at that memory. -/
theorem genK23_cta0_link5Y (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hr : r < N) (htx : tx < 128)
    (hNE : N ≤ E) {σ : DistState}
    (hSeg : ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      ∀ pc, c.pc (genAgent r 0 tx) = some (.ready pc) →
      ∀ y, ownOf (genAgent r 0 tx) c.trace ++ [y] <+: k23Own5 N E r tx → K23SegPre N E A r tx y c.mem)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f) :
    ownOf (genAgent r 0 tx) f.trace <+: k23Own5 N E r tx := by
  have h := fun i => (Run.k23_ownWalkY (genK23_threads plan env σ₀ N E C A T)
    (fun pc hs => genK23_uwalk5Y plan env σ₀ hS hP hr htx hNE pc hs [(genAgent r 0 tx, ld72Ev r i)])
    (fun sched c hc pc hpc y hy => by
      rcases List.prefix_concat_iff.1 hy with e | e
      · have hy' : y = (genAgent r 0 tx, ld72Ev r i) := by simpa using congrArg List.getLast? e
        rw [hy']; exact k23SegPre_ld72 N E A r tx i c.mem
      · exact hSeg sched c hc pc hpc y e) run).1
  exact prefix_of_ext (y₁ := (genAgent r 0 tx, ld72Ev r 0)) (y₂ := (genAgent r 0 tx, ld72Ev r 1))
    (by simp [ld72Ev]) (h 0) (h 1)

/-- CANDIDATE (round 17). **The roster discipline of the CTA 0 entries of every run, with the memory
premise read where each segment runs**: as `genK23_cta0_rosters5`, with the run invariant `hG`
(`K23G4` at every reachable memory) weakened to `hSeg` (`K23SegPre` of the next walked entry at each
memory where the thread is ready to run the segment before it). `genK23_cta0_rosters5_of_Y` shows
that `hG` implies `hSeg`. Possibly vacuous (hSeg): `hSeg` is a premise on the runs of the launch,
not on the input, and no instance discharges it. Not covered: the CTAs `bx ≥ 1` (`K23BxRestRoster`,
held for #2887). -/
theorem genK23_cta0_rosters5Y (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    (hSeg : ∀ r tx, r < N → tx < 128 → ∀ sched c,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      ∀ pc, c.pc (genAgent r 0 tx) = some (.ready pc) →
      ∀ y, ownOf (genAgent r 0 tx) c.trace ++ [y] <+: k23Own5 N E r tx → K23SegPre N E A r tx y c.mem)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f) :
    RosterDiscipline (genK23Launch plan env σ₀ N E C A T) (f.trace.filter fun y => cta0Agent y.1) := by
  apply RosterDiscipline.of_actors
  intro a
  have hff : (f.trace.filter fun y => cta0Agent y.1).filter (fun y => decide (y.1 = a)) =
      if cta0Agent a then ownOf a f.trace else [] := by
    rw [List.filter_filter]
    split
    · exact List.filter_congr (fun y _ => by by_cases e : y.1 = a <;> simp_all)
    · exact List.filter_eq_nil_iff.2 (fun y _ => by by_cases e : y.1 = a <;> simp_all)
  rw [hff]
  cases hs : (genK23Launch plan env σ₀ N E C A T).start a with
  | none =>
    have := (Run.k23_ownWalk (G := fun _ => True) (tr := []) (genK23_threads plan env σ₀ N E C A T)
      (fun pc h => by rw [hs] at h; cases h) (fun _ _ _ => trivial) run).2 hs
    split
    · rw [this]; exact RosterDiscipline.of_quiet (by simp)
    · exact RosterDiscipline.of_quiet (by simp)
  | some pc =>
    obtain ⟨r, bx, tx, hr, -, htx, rfl⟩ := genK23_start_some hs
    cases bx with
    | zero =>
      have e : cta0Agent (genAgent r 0 tx) = Bool.true := rfl
      rw [if_pos e]
      exact (k23Own5_disc hr htx hro).of_prefix
        (genK23_cta0_link5Y plan env σ₀ hS hP hr htx hNE (hSeg r tx hr htx) run)
    | succ b =>
      have e : cta0Agent (genAgent r (b + 1) tx) = Bool.false := rfl
      rw [if_neg (by simp [e])]
      exact RosterDiscipline.of_quiet (by simp)

/-- Round 17. **`hSeg` is weaker than `hG`**: `genK23_cta0_rosters5` follows from
`genK23_cta0_rosters5Y`, through `k23SegPre_of_G4`. -/
theorem genK23_cta0_rosters5_of_Y (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    (hG : ∀ r tx, r < N → tx < 128 → ∀ sched c,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
        K23G4 N E A r tx c.mem)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f) :
    RosterDiscipline (genK23Launch plan env σ₀ N E C A T) (f.trace.filter fun y => cta0Agent y.1) :=
  genK23_cta0_rosters5Y plan env σ₀ hS hP hNE hro
    (fun r tx hr htx sched c hc _ _ y _ => k23SegPre_of_G4 (hG r tx hr htx sched c hc) y) run

/-! ### Round 17: an `N = 2` instance of `genK23_cta0_rosters5` (C1 of the pre-review of round 16)

At `N = 2`, `E = 2`, `C = A = T = 1`, with the plan `(0, 128, 1)` and the environment whose roster
is the 256 CTA 0 threads for `BlocksCut.counter 0` and the CTA's 128 threads for each phase object,
every premise of `genK23_cta0_rosters5` and `genK23_cta0_rosters5Y` except the run invariant (`hG`,
respectively `hSeg`) is discharged. -/

/-- Round 17. The `N = 2` CTA 0 roster: agent `i ↦ genAgent (i / 128) 0 (i % 128)`. -/
def k23N2L0 : List Agent := (List.range 256).map fun i => genAgent (i / 128) 0 (i % 128)

/-- Round 17. The 128 threads of CTA `bx` on rank `r`. -/
def k23N2Lb (r bx : Nat) : List Agent := (List.range 128).map fun tx => genAgent r bx tx

/-- Round 17. The roster of the `N = 2` instance. -/
def k23N2Roster : Counter → Option (List Agent)
  | .rendezvous 2 => some k23N2L0
  | .phase ⟨r, [bx]⟩ _ => some (k23N2Lb r bx)
  | _ => none

/-- Round 17. The environment of the `N = 2` instance: any base environment, with the roster
`k23N2Roster` and every initial count `0`. -/
noncomputable def k23N2Env (e : Dist.Launch Unit) : Dist.Launch Unit :=
  { e with roster := k23N2Roster, abstractInitial := fun _ => 0 }

/-- Round 17. The fill plan of the `N = 2` instance. -/
def k23N2Plan : Ops.FillPlan := fun _ => (0, 128, 1)

theorem genAgent_inj {r bx tx r' bx' tx' : Nat} (h : genAgent r bx tx = genAgent r' bx' tx') :
    r = r' ∧ bx = bx' ∧ tx = tx' := by
  simp [genAgent] at h; obtain ⟨⟨h1, h2⟩, -, h3⟩ := h; exact ⟨h1, h2, h3⟩

theorem k23N2_roster_eq (e : Dist.Launch Unit) (σ₀ : DistState) :
    (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).roster = k23N2Roster := rfl

theorem k23N2_init_eq (e : Dist.Launch Unit) (σ₀ : DistState) :
    (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).abstractInitial = fun _ => 0 := rfl

/-- CANDIDATE (round 17). `K23Roster 2` holds for the `N = 2` instance, at every base environment. -/
theorem k23N2_roster_sat (e : Dist.Launch Unit) (σ₀ : DistState) :
    K23Roster 2 (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) := by
  rw [K23Roster, k23N2_roster_eq]
  refine ⟨⟨k23N2L0, ?_, ?_, ?_, by simp [Launch.initialCount, BlocksCut.counter, k23N2_init_eq], ?_⟩, ?_⟩
  · rfl
  · refine List.Nodup.map_on (fun i hi j hj h => ?_) List.nodup_range
    obtain ⟨h1, -, h3⟩ := genAgent_inj h
    simp at hi hj; rw [← Nat.div_add_mod i 128, ← Nat.div_add_mod j 128, h1, h3]
  · simp [k23N2L0]
  · intro r tx hr htx
    exact List.mem_map.2 ⟨r * 128 + tx, by simp; omega, by
      rw [show (r * 128 + tx) / 128 = r by omega, show (r * 128 + tx) % 128 = tx by omega]⟩
  · intro r bx hr hbx
    refine ⟨k23N2Lb r bx, rfl, ?_, by simp [k23N2Lb], by simp [Launch.initialCount, SyncCut.phaseObject, k23N2_init_eq],
      fun tx htx => List.mem_map.2 ⟨tx, by simpa using htx, rfl⟩⟩
    exact List.Nodup.map_on (fun i _ j _ h => (genAgent_inj h).2.2) List.nodup_range

/-- CANDIDATE (round 17). The all-zero memory satisfies `K23G4` for every CTA 0 thread at `N = 2`,
`E = 2`, `A = 1`, in both cases `tx < N` and, for `tx = 0`, `tx < E / N`. -/
theorem k23N2_zeroMem_G4 (r tx : Nat) : K23G4 2 2 1 r tx zeroMem := by
  have h0 : nw 0 = 0 := rfl
  have hc : ∀ p, (zeroMem.cell p).readAs .int = some (0 : Int) := fun p => by simp [zeroMem]
  refine ⟨fun _ => ⟨⟨0, hc _⟩, fun v _ => ⟨0, hc _, by decide⟩⟩, fun _ =>
    ⟨fun _ => 0, fun j _ => hc _, fun k hk => ?_⟩, fun _ => ⟨fun _ => 0, fun j _ => hc _, fun k hk => ?_, by norm_num,
      by simp [psum, h0], by simp [psum, h0, In32]⟩⟩
  all_goals interval_cases k <;> simp [psum, h0, In32]

/-- CANDIDATE (round 17). **`genK23_cta0_rosters5` at `N = 2`** (`E = 2`, `C = A = T = 1`): every
premise is discharged except the run invariant `hG`, which is the only remaining hypothesis.
Possibly vacuous (hG): no run of the instance is shown to keep `K23G4`. -/
theorem genK23_cta0_rosters5_N2 (e : Dist.Launch Unit) (σ₀ : DistState)
    (hG : ∀ r tx, r < 2 → tx < 128 → ∀ sched c,
      Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial zeroMem) sched c →
        K23G4 2 2 1 r tx c.mem)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial zeroMem) sched f) :
    RosterDiscipline (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) (f.trace.filter fun y => cta0Agent y.1) :=
  genK23_cta0_rosters5 k23N2Plan (k23N2Env e) σ₀ (by norm_num [K23Sizes]) (k23Plan_sat 2 1 1) (by norm_num)
    (k23N2_roster_sat e σ₀) hG run

/-- CANDIDATE (round 17). **`genK23_cta0_rosters5Y` at `N = 2`**: every premise is discharged except
the run invariant `hSeg`. Possibly vacuous (hSeg). -/
theorem genK23_cta0_rosters5Y_N2 (e : Dist.Launch Unit) (σ₀ : DistState)
    (hSeg : ∀ r tx, r < 2 → tx < 128 → ∀ sched c,
      Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial zeroMem) sched c →
      ∀ pc, c.pc (genAgent r 0 tx) = some (.ready pc) →
      ∀ y, ownOf (genAgent r 0 tx) c.trace ++ [y] <+: k23Own5 2 2 r tx → K23SegPre 2 2 1 r tx y c.mem)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial zeroMem) sched f) :
    RosterDiscipline (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) (f.trace.filter fun y => cta0Agent y.1) :=
  genK23_cta0_rosters5Y k23N2Plan (k23N2Env e) σ₀ (by norm_num [K23Sizes]) (k23Plan_sat 2 1 1) (by norm_num)
    (k23N2_roster_sat e σ₀) hSeg run

/-- Round 17. `hG` holds at the initial configuration of the `N = 2` instance (the
zero-step run). -/
theorem k23N2_hG_initial (e : Dist.Launch Unit) (σ₀ : DistState) (r tx : Nat) :
    K23G4 2 2 1 r tx ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial zeroMem).mem := k23N2_zeroMem_G4 r tx

/-! ### Round 18: the footprint-scoping lemmas on the generated launch (#2971, #2973)

`Unroll.program_segment_home` bounds every footprint cell of a segment by `AccessibleAt symm`
for the segment's agent. It needs `Home` names at the cursor, `AllocsScoped` and
`ContractsHome` for the library; `threadLibraryAt_contractsHome` gives the last for the
per-thread library `genLib`. Here the bound is applied at the start cursor of every thread of
every CTA, with no walk. The set it gives is `AccessibleAt symm a`: the thread's own local
cells, every global cell of its own rank, and the symmetric regions of the other ranks. -/

/-- CANDIDATE (round 18). Every tensor of rank `r` is a global region at rank `r`. -/
theorem genK23_tensorsHome (symm : VeriTile.Triton.RegionName → Bool) (N E C T r bx tx : Nat) :
    (genArgs N E C T r bx tx).TensorsHome symm :=
  ScaleArgs.tensorsHome_of_B (by simp [ScaleArgs.tensorsHomeB, genArgs, tensors, view])

/-- CANDIDATE (round 18). The names of a K23 start frame (the exchange cells `wxs` in front of the
launch frame) are `Home` for the thread, for every `symm`. -/
theorem genK23_start_home (symm : VeriTile.Triton.RegionName → Bool) {N E C T r bx tx : Nat}
    {σ₀ : DistState} {fr : Expr.Frame} (h : (genArgs N E C T r bx tx).toExecFrame σ₀ none = .ok fr) :
    Expr.Home symm (genAgent r bx tx) (wFrame r bx tx fr).names :=
  Expr.home_append (bindings_home symm ⟨r, [bx]⟩ (tx / 32) tx 1 _)
    (ScaleArgs.toExecFrame_home h (genK23_tensorsHome symm N E C T r bx tx) rfl)

/-- CANDIDATE (round 18). **The start segment of every thread is accessible.** For every thread of
every CTA `bx ≤ N` on every rank `r < N`, including the CTAs `bx ≥ 1`, which are not walked, every
cell the segment at its start cursor may read or write is `AccessibleAt symm` for the thread, in
every state and for every `symm`. By `Unroll.program_segment_home` (#2971) and
`threadLibraryAt_contractsHome` (#2973). -/
theorem genK23_start_segment_home (symm : VeriTile.Triton.RegionName → Bool) (plan : Ops.FillPlan)
    (env : Dist.Launch Unit) (σ₀ : DistState) {N E C A T r bx tx : Nat} (hN : N < int32Limit)
    (hr : r < N) (hbx : bx < N + 1) (htx : tx < 128) {p : Cursor}
    (h : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) = some (.ok p)) (σ : DistState) :
    ∀ q ∈ (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment (.ok p)).reads σ ∪
        (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment (.ok p)).writes σ,
      AccessibleAt symm (genAgent r bx tx) q := by
  obtain ⟨fr, hf, rfl⟩ := genK23_start_eq plan env σ₀ hN hr hbx htx h
  rw [genK23_program plan env σ₀ hr hbx htx]
  refine Unroll.program_segment_home (symm := symm) (ctx := (genArgs N E C T r bx tx).worker)
    (lib := genLib plan N E C T r bx tx) (threadLibraryAt_contractsHome symm _ _ _ _ plan)
    (thread_allocsScoped _ _ _) _ _ ?_ σ
  exact genK23_start_home symm hf

/-- CANDIDATE (round 18). **Segment writes in every run.** In every run of the generated launch,
a segment step of any agent changes only cells `AccessibleAt l.symm` for that agent. The frame is
`genK23_footReach_all` at the reachable program state (`ReachWrap.run_reach`); the bound is the
step's own `access` premise. This covers segment steps only, not group firings or deliveries. -/
theorem genK23_segment_writes_acc (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} {σ : DistState} {sched : Schedule} {s t : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched s)
    {a : Agent} {pc : Except String Cursor} (hpc : s.pc a = some (.ready pc))
    (hstep : step (genK23Launch plan env σ₀ N E C A T) s (.agent a) t) {p : Addr}
    (hp : t.mem.cell p ≠ s.mem.cell p) :
    AccessibleAt (genK23Launch plan env σ₀ N E C A T).symm a p := by
  cases hstep with
  | segment atPC code owner access success =>
    rw [hpc] at atPC; cases atPC
    have hfs := genK23_footReach_all plan env σ₀ N E C A T a _ ((run_reach run).1 a _ hpc)
    by_cases hw : p ∈ ((genK23Launch plan env σ₀ N E C A T).program a |>.segment pc).writes s.mem
    · exact (access p (Or.inr (code ▸ hw))).1
    · exact absurd (hfs.frame _ _ (code ▸ success) p hw) hp
  | fire atPC _ _ => rw [hpc] at atPC; cases atPC

/-- CANDIDATE (round 18). **The accessible set contains the `num_tokens_*` cells of the thread's
own rank**, for every `symm`. So the disjointness of step 3 of the round 18 plan (the static write
set misses every `num_tokens_*` cell) is false for the set these lemmas give; it is not a store of
the kernel, only the granularity of `AccessibleAt`. -/
theorem genK23_acc_num_tokens (symm : VeriTile.Triton.RegionName → Bool) (r bx tx i : Nat) :
    AccessibleAt symm (genAgent r bx tx) ⟨.global r, ⟨"num_tokens_per_rank"⟩, i⟩ ∧
      AccessibleAt symm (genAgent r bx tx) ⟨.global r, ⟨"num_tokens_per_expert"⟩, i⟩ := by
  simp [AccessibleAt, Accessible, genAgent, Agent.rankOf]

/-- CANDIDATE (round 18). A cell of a non-symmetric region on rank `r` is not accessible to a
thread of another rank. -/
theorem genK23_remote_not_acc {symm : VeriTile.Triton.RegionName → Bool} {n : String}
    (hs : symm ⟨n⟩ = Bool.false) {q r : Nat} (hq : q ≠ r) (bx tx i : Nat) :
    ¬ AccessibleAt symm (genAgent q bx tx) ⟨.global r, ⟨n⟩, i⟩ :=
  not_accessibleAt_of_remote_not_symm rfl (by simpa [genAgent, Agent.rankOf] using Ne.symm hq) hs

/-- CANDIDATE (round 18). **The remote half of the disjointness.** In every run, a segment step of a
thread of rank `q` leaves every cell of a region `n` on another rank `r` unchanged, when `n` is not
on the environment's symmetric heap (for example `num_tokens_per_rank` and `num_tokens_per_expert`,
if the host does not place them there). Segment steps only. -/
theorem genK23_segment_remote_frame (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} {σ : DistState} {sched : Schedule} {s t : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched s)
    {q bx tx : Nat} {pc : Except String Cursor} (hpc : s.pc (genAgent q bx tx) = some (.ready pc))
    (hstep : step (genK23Launch plan env σ₀ N E C A T) s (.agent (genAgent q bx tx)) t)
    {n : String} (hs : env.symm ⟨n⟩ = Bool.false) {r : Nat} (hq : q ≠ r) (i : Nat) :
    t.mem.cell ⟨.global r, ⟨n⟩, i⟩ = s.mem.cell ⟨.global r, ⟨n⟩, i⟩ :=
  Classical.byContradiction fun hp =>
    genK23_remote_not_acc hs hq bx tx i (genK23_segment_writes_acc plan env σ₀ run hpc hstep hp)

#axiomsClean genK23_tensorsHome
#axiomsClean genK23_start_home
#axiomsClean genK23_start_segment_home
#axiomsClean genK23_segment_writes_acc
#axiomsClean genK23_acc_num_tokens
#axiomsClean genK23_remote_not_acc
#axiomsClean genK23_segment_remote_frame
#print axioms genK23_start_segment_home
#print axioms genK23_segment_writes_acc
#print axioms genK23_acc_num_tokens
#print axioms genK23_segment_remote_frame

#axiomsClean UWalk.toY
#axiomsClean k23SegPre_of_G4
#axiomsClean k23SegPre_ld72
#axiomsClean LinkInvY.step
#axiomsClean Run.k23_ownWalkY
#axiomsClean genK23_uwalk_itersY
#axiomsClean genK23_uwalk_lt_tlY
#axiomsClean genK23_uwalk_geY
#axiomsClean genK23_uwalk87Y
#axiomsClean genK23_uwalk71_lt5Y
#axiomsClean genK23_uwalk5Y
#axiomsClean genK23_cta0_link5Y
#axiomsClean genK23_cta0_rosters5Y
#axiomsClean genK23_cta0_rosters5_of_Y
#axiomsClean genAgent_inj
#axiomsClean k23N2_roster_eq
#axiomsClean k23N2_init_eq
#axiomsClean k23N2_roster_sat
#axiomsClean k23N2_zeroMem_G4
#axiomsClean genK23_cta0_rosters5_N2
#axiomsClean genK23_cta0_rosters5Y_N2
#axiomsClean k23N2_hG_initial
#print axioms UWalk.toY
#print axioms Run.k23_ownWalkY
#print axioms genK23_uwalk5Y
#print axioms genK23_cta0_link5Y
#print axioms genK23_cta0_rosters5Y
#print axioms genK23_cta0_rosters5_of_Y
#print axioms k23N2_roster_sat
#print axioms k23N2_zeroMem_G4
#print axioms genK23_cta0_rosters5_N2
#print axioms genK23_cta0_rosters5Y_N2

/-! ### Round 19: the `num_tokens_*` columns are framed (#2985 P17)

`K23SegPre` (parts 1 and 2) reads the `num_tokens_per_rank` and `num_tokens_per_expert` cells of
the thread's own rank. These are input columns. P17's name-level write footprint
(`program_segment_writes_thread`) bounds the writes of a segment by the buffers bound to the names
its remaining code stores to, and its event frames (`FireGroup.cell_frame`, `resolveSt_writes`)
bound the group firings. The step frame (`genK23_step_nt`) is a case split on the step with
`FootprintSound` only at reachable ready cursors, not `step_cell_frame`. Here:
the start segment of every thread of every CTA writes no `num_tokens_*` cell; a `T.st` cut whose
operand buffers avoid those regions writes none either; and, in every run, the `num_tokens_*`
cells keep their initial values if every reachable segment and every reachable group avoids
them and no group initiates a transfer. Under that frame and a premise on the input, parts 1 and 2 of
`K23SegPre` hold at every reachable memory, so `hSeg` reduces to its part 3 (`K23SumsInt` before
the `DD:87` arrival) and the two frame obligations, of which the start segment is discharged. -/

/-- Round 19. The two input regions `K23SegPre` reads (parts 1 and 2). -/
def k23NT : List VeriTile.Triton.RegionName := [⟨"num_tokens_per_rank"⟩, ⟨"num_tokens_per_expert"⟩]

/-- Round 19. A cell that is not a global cell of a `num_tokens_*` region. -/
def NotNT (p : Addr) : Prop := (∀ q, p.space ≠ .global q) ∨ p.region ∉ k23NT

theorem notNT_baseClosed : BaseClosed NotNT := by
  rintro p q hs hr (h | h)
  · exact .inl fun q' => hs ▸ h q'
  · exact .inr (hr ▸ h)

theorem notNT_local (p : Addr) (h : ∀ q, p.space ≠ .global q) : NotNT p := .inl h

/-- Round 19. A global `num_tokens_*` cell is not `NotNT`. -/
theorem not_notNT_rank (r i : Nat) : ¬ NotNT ⟨.global r, ⟨"num_tokens_per_rank"⟩, i⟩ := by
  rintro (h | h)
  · exact h r rfl
  · exact h (by simp [k23NT])

theorem not_notNT_expert (r i : Nat) : ¬ NotNT ⟨.global r, ⟨"num_tokens_per_expert"⟩, i⟩ := by
  rintro (h | h)
  · exact h r rfl
  · exact h (by simp [k23NT])

/-- Round 19. The code of a K23 start cursor (`genK23_start_eq`). -/
def k23StartTodo (N E C A T r tx : Nat) : List Statement :=
  ((occ0 :: factsL N E C A T r) ++ [tidL tx]) ++ lanes :: [k23BrW tx]

/-- Round 19. The store names of the start code do not depend on the sizes, the rank or the
thread. -/
theorem k23StartTodo_storeNames (N E C A T r tx : Nat) :
    Statement.storeNamesL (k23StartTodo N E C A T r tx) =
      Statement.storeNamesL (k23StartTodo 0 0 0 0 0 0 0) := rfl

/-- CANDIDATE (round 19). **The start code stores to no `num_tokens_*` name** (by `decide`). -/
theorem k23StartTodo_noNT (N E C A T r tx : Nat) :
    `num_tokens_per_rank ∉ Statement.storeNamesL (k23StartTodo N E C A T r tx) ∧
      `num_tokens_per_expert ∉ Statement.storeNamesL (k23StartTodo N E C A T r tx) := by
  rw [k23StartTodo_storeNames]
  decide +kernel

/-- Round 19. The buffers of a K23 start frame bound to names the start code stores to are not
`num_tokens_*` buffers: the exchange cells are local, the scalars bind no region, and the only
tensors in `num_tokens_*` regions are bound to the two `num_tokens_*` names. -/
theorem genK23_start_storeHome {N E C A T r bx tx : Nat} {σ₀ : DistState} {fr : Expr.Frame}
    (h : (genArgs N E C T r bx tx).toExecFrame σ₀ none = .ok fr) :
    StoreHome (Statement.storeNamesL (k23StartTodo N E C A T r tx)) NotNT (wFrame r bx tx fr).names := by
  intro n reg hm hn
  obtain ⟨h1, h2⟩ := k23StartTodo_noNT N E C A T r tx
  rcases List.mem_append.1 hm with hm | hm
  · simp only [wxs, WarpShuffle.bindings, List.mem_cons, Prod.mk.injEq, Expr.Scalar.region.injEq,
      List.not_mem_nil, or_false] at hm
    rcases hm with ⟨-, rfl⟩ | ⟨-, rfl⟩ <;> exact .inl (by simp)
  · unfold ScaleArgs.toExecFrame at h
    split at h
    · cases h
    split at h
    · cases h
    cases h
    rcases List.mem_append.1 hm with hm | hm
    · have := (List.of_mem_zip hm).2
      simp at this
    · simp only [genArgs, tensors, List.mem_cons, Prod.mk.injEq, Expr.Scalar.region.injEq,
        List.not_mem_nil, or_false] at hm
      rcases hm with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ |
          ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ |
          ⟨rfl, rfl⟩
      · exact absurd hn h1
      · exact absurd hn h2
      all_goals exact .inr (by simp [view, k23NT])

/-- CANDIDATE (round 19). **A segment whose stored buffers avoid the `num_tokens_*` regions
writes no `num_tokens_*` cell**, in every state: `Unroll.program_segment_writes_thread`
(#2985 P17, no premise), at any cursor of any thread whose remaining code stores only to names in
`L`, bound to buffers outside those regions. -/
theorem genK23_segment_notNT (plan : Ops.FillPlan) (N E C T r bx tx : Nat) {L : List Name} (p : Cursor)
    (hN : Statement.storeNamesL p.todo ⊆ L) (hs : StoreHome L NotNT p.names) (σ : DistState) :
    ∀ q ∈ ((Unroll.program (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (genLib plan N E C T r bx tx)).segment (.ok p)).writes σ, NotNT q := by
  intro q hq
  rcases Unroll.program_segment_writes_thread (genArgs N E C T r bx tx).worker
      (genArgs N E C T r bx tx).worker.mode (genArgs N E C T r bx tx).worker.support
      (genArgs N E C T r bx tx).worker.rounding plan _ p σ q hq with ⟨n, hn, reg, hm, h1, h2⟩ | h
  · exact notNT_baseClosed _ _ h1 h2 (hs n reg hm (hN hn))
  · exact .inl h

/-- CANDIDATE (round 19). **The start segment of every thread writes no `num_tokens_*` cell.** For
every thread of every CTA `bx ≤ N` on every rank `r < N`, including the CTAs `bx ≥ 1`, which are
not walked, in every state. The start code's store names are computed by `decide`
(`k23StartTodo_noNT`). -/
theorem genK23_start_segment_notNT (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r bx tx : Nat} (hN : N < int32Limit) (hr : r < N) (hbx : bx < N + 1) (htx : tx < 128)
    {p : Cursor} (h : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) = some (.ok p))
    (σ : DistState) :
    ∀ q ∈ (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment (.ok p)).writes σ,
      NotNT q := by
  obtain ⟨fr, hf, rfl⟩ := genK23_start_eq plan env σ₀ hN hr hbx htx h
  rw [genK23_program plan env σ₀ hr hbx htx]
  exact genK23_segment_notNT plan N E C T r bx tx _ (fun _ h => h) (genK23_start_storeHome hf) σ

/-- CANDIDATE (round 19). **A `T.st` cut writes no `num_tokens_*` cell** when the buffers its
operands name are not in a `num_tokens_*` region: `resolveSt_writes` (#2985 P17). For K23 the
operands of `DD:66` and `DD:68` name `per_rank_buffer` and `per_expert_buffer`. -/
theorem genK23_st_notNT {q : Cursor} {a : Agent} {args : List Argument}
    {n : Dist.Next (Except String Cursor)} (h : q.resolveSt a args = .ok n)
    (hs : StoreHome (argHeadNames args) (fun p => p.region ∉ k23NT) q.names) :
    ∃ x, n = .emitGroup x [] (fun _ => .ok q) ∧ ∀ p ∈ x.event.writeCells, NotNT p := by
  obtain ⟨x, rfl, hx⟩ := resolveSt_writes h
  refine ⟨x, rfl, fun p hp => ?_⟩
  obtain ⟨m, hm, r, hr, he⟩ := hx p hp
  exact .inr (he ▸ hs m r hr hm)

/-- Round 19. **The cursor invariant** that gives the segment obligation: the remaining code
stores only to names in `L`, and the names bind those to buffers outside the `num_tokens_*`
regions. -/
def K23NTInv (L : List Name) (p : Cursor) : Prop :=
  Statement.storeNamesL p.todo ⊆ L ∧ StoreHome L NotNT p.names

/-- Round 19. The store names of the K23 start code. -/
def k23StartNames : List Name := Statement.storeNamesL (k23StartTodo 0 0 0 0 0 0 0)

/-- CANDIDATE (round 19). **The invariant holds at every start cursor** of every thread of every
CTA. -/
theorem genK23_start_inv (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r bx tx : Nat} (hN : N < int32Limit) (hr : r < N) (hbx : bx < N + 1) (htx : tx < 128)
    {p : Cursor} (h : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) = some (.ok p)) :
    K23NTInv k23StartNames p := by
  obtain ⟨fr, hf, rfl⟩ := genK23_start_eq plan env σ₀ hN hr hbx htx h
  have e := k23StartTodo_storeNames N E C A T r tx
  refine ⟨fun x h => ?_, ?_⟩
  · change x ∈ Statement.storeNamesL (k23StartTodo N E C A T r tx) at h
    rw [e] at h; exact h
  · have h2 := genK23_start_storeHome (A := A) hf
    rw [e] at h2; exact h2

/-- Round 19. **The segment obligation**: no reachable segment writes a `num_tokens_*` cell. -/
def K23SegNT (l : Dist.Launch (Except String Cursor)) : Prop :=
  ∀ a pc, PCReach l a (.ready pc) → ∀ m, ∀ q ∈ ((l.program a).segment pc).writes m, NotNT q

/-- Round 19. **The group obligation**: no member of a reachable group writes a `num_tokens_*`
cell or initiates a transfer. -/
def K23GrpNT (l : Dist.Launch (Except String Cursor)) : Prop :=
  ∀ a h t k, PCReach l a (.waiting h t k) → ∀ x ∈ h :: t,
    (∀ q ∈ x.event.writeCells, NotNT q) ∧ ∀ tr, x.event ≠ .initiate tr

/-- CANDIDATE (round 19). **The segment obligation from the cursor invariant**: if every
reachable ready cursor of every thread satisfies `K23NTInv L`, no reachable segment writes a
`num_tokens_*` cell (an error cursor writes nothing). The invariant holds at the start
(`genK23_start_inv`); its preservation through `next` is not proved here. -/
theorem genK23_segNT_of_inv (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} {L : List Name}
    (hinv : ∀ a p, PCReach (genK23Launch plan env σ₀ N E C A T) a (.ready (.ok p)) → K23NTInv L p) :
    K23SegNT (genK23Launch plan env σ₀ N E C A T) := by
  intro a pc h m q hq
  obtain ⟨pc0, hs⟩ := pcReach_started h
  obtain ⟨r, bx, tx, hr, hbx, htx, rfl⟩ := genK23_start_some hs
  rw [genK23_program plan env σ₀ hr hbx htx] at hq
  cases pc with
  | error e => simp [Unroll.program] at hq
  | ok p =>
    have hi := hinv _ p h
    exact genK23_segment_notNT plan N E C T r bx tx p hi.1 hi.2 m q hq

/-- Round 19. A fired member that is not an `initiate` keeps the pending transfers. -/
theorem k23_fire_pending {P : Type} {l : Launch P} {s : Machine} {x : Emission} {mem : DistState}
    {pending : List Outstanding} {v : Option VeriTile.Triton.MemCell} (hf : Fire l s x mem pending v)
    (h : ∀ tr, x.event ≠ .initiate tr) : pending = s.pending := by
  cases hf <;> first | rfl | exact absurd rfl (h _)

/-- Round 19. A group with no `initiate` member keeps the pending transfers. -/
theorem k23_fireGroup_pending {P : Type} {l : Launch P} {a : Agent} {s : Machine} {es : List Emission}
    {final : Machine} {vs : List (Option VeriTile.Triton.MemCell)} (hf : FireGroup l a s es final vs)
    (h : ∀ x ∈ es, ∀ tr, x.event ≠ .initiate tr) : final.pending = s.pending := by
  induction hf with
  | nil => rfl
  | cons _ _ _ fire _ ih =>
    exact (ih fun y hy => h y (by simp [hy])).trans (k23_fire_pending fire (h _ (by simp)))

/-- CANDIDATE (round 19). **No transfer is ever pending**, under the group obligation: in every
run, the pending list is empty, so no delivery step is enabled. -/
theorem genK23_pending_nil (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} {σ : DistState} (hgrp : K23GrpNT (genK23Launch plan env σ₀ N E C A T))
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f) :
    f.pending = [] := by
  have H : ∀ {s ys f}, Run (genK23Launch plan env σ₀ N E C A T) s ys f → RunReach (genK23Launch plan env σ₀ N E C A T) s →
      s.pending = [] → f.pending = [] := by
    intro s ys f run
    induction run with
    | nil => exact fun _ h => h
    | cons st _ ih =>
      intro hR h0
      refine ih (runReach_step hR st) ?_
      cases st with
      | segment => exact h0
      | fire atPC _ events =>
        exact (k23_fireGroup_pending events fun x hx => (hgrp _ _ _ _ (hR.1 _ _ atPC) x hx).2).trans h0
      | deliver outstanding => rw [h0] at outstanding; simp at outstanding
  exact H run (runReach_initial _ σ) rfl

/-- Round 19. One step keeps the `num_tokens_*` cells, under the two obligations. -/
theorem genK23_step_nt (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} {σ : DistState} (hseg : K23SegNT (genK23Launch plan env σ₀ N E C A T))
    (hgrp : K23GrpNT (genK23Launch plan env σ₀ N E C A T))
    {xs : Schedule} {s t : Config (Except String Cursor)} {c : Choice}
    (r0 : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s)
    (st : step (genK23Launch plan env σ₀ N E C A T) s c t) {q : Addr} (hq : ¬ NotNT q) :
    t.mem.cell q = s.mem.cell q := by
  have hR := run_reach r0
  cases st with
  | segment atPC code owner access success =>
    subst code
    exact (genK23_footReach_all plan env σ₀ N E C A T _ _ (hR.1 _ _ atPC)).frame _ _ success q
      (fun hw => hq (hseg _ _ (hR.1 _ _ atPC) _ q hw))
  | fire atPC _ events =>
    exact events.cell_frame (fun x hx hw => hq ((hgrp _ _ _ _ (hR.1 _ _ atPC) x hx).1 q hw))
  | deliver outstanding =>
    rw [genK23_pending_nil plan env σ₀ hgrp r0] at outstanding; simp at outstanding

/-- CANDIDATE (round 19). **The `num_tokens_*` frame.** In every run, every global
`num_tokens_*` cell keeps its initial value, under the segment obligation `K23SegNT` and the group
obligation `K23GrpNT`. The segment obligation holds at every start cursor
(`genK23_start_segment_notNT`); beyond the start it follows from the cursor invariant
(`genK23_segNT_of_inv`), whose preservation is not proved here. -/
theorem genK23_nt_frame (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} {σ : DistState} (hseg : K23SegNT (genK23Launch plan env σ₀ N E C A T))
    (hgrp : K23GrpNT (genK23Launch plan env σ₀ N E C A T))
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    {q : Addr} (hq : ¬ NotNT q) : f.mem.cell q = σ.cell q := by
  have H : ∀ {s ys f}, Run (genK23Launch plan env σ₀ N E C A T) s ys f → ∀ xs,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s →
      s.mem.cell q = σ.cell q → f.mem.cell q = σ.cell q := by
    intro s ys f run
    induction run with
    | nil => exact fun _ _ h => h
    | cons st _ ih =>
      exact fun xs r0 h0 => ih (xs ++ [_]) (k23Run_snoc r0 st)
        ((genK23_step_nt plan env σ₀ hseg hgrp r0 st hq).trans h0)
  exact H run [] (.nil _) rfl

/-- Round 19. **The input premise of parts 1 and 2 of `K23SegPre`** (CANDIDATE, named): the
`DD:66` cell holds an integer and each `DD:68` cell an integer whose int32 truncation is not
`-2^31`, in the initial memory. It is a premise on the input, not on the runs. -/
def K23NTIn (N E r tx : Nat) (σ : DistState) : Prop :=
  (tx < N → ∃ z, (σ.cell ⟨.global r, ⟨"num_tokens_per_rank"⟩, tx⟩).readAs .int = some z) ∧
  (∀ v < E / N, tx < N →
     ∃ z, (σ.cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * (E / N) + v⟩).readAs .int = some z ∧
       -2^31 < (Int32.ofInt z).toInt)

/-- CANDIDATE (round 19). **`hSeg` reduced to its part 3 and the frame.** Under the two frame
obligations of `genK23_nt_frame`, the input premise `K23NTIn` and part 3 (`K23SumsInt` where the
thread is ready to run the segment before its `DD:87` arrival), `hSeg` of `genK23_cta0_rosters5Y`
holds. Possibly vacuous (part 3): part 3 is still a premise on the runs of the launch; it reads
the `per_rank_buffer` and `per_expert_buffer` columns other ranks store to, which a frame cannot
give (step 4 of round 18). -/
theorem genK23_hSeg_of (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} {σ : DistState}
    (hseg : K23SegNT (genK23Launch plan env σ₀ N E C A T))
    (hgrp : K23GrpNT (genK23Launch plan env σ₀ N E C A T))
    (hin : ∀ r tx, r < N → tx < 128 → K23NTIn N E r tx σ)
    (h87 : ∀ r tx, r < N → tx < 128 → ∀ sched c,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      ∀ pc, c.pc (genAgent r 0 tx) = some (.ready pc) →
      ownOf (genAgent r 0 tx) c.trace ++ [(genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 2)] <+: k23Own5 N E r tx →
      K23SumsInt N E A r tx c.mem) :
    ∀ r tx, r < N → tx < 128 → ∀ sched c,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      ∀ pc, c.pc (genAgent r 0 tx) = some (.ready pc) →
      ∀ y, ownOf (genAgent r 0 tx) c.trace ++ [y] <+: k23Own5 N E r tx → K23SegPre N E A r tx y c.mem := by
  intro r tx hr htx sched c run pc hpc y hy
  have fr := fun q hq => genK23_nt_frame plan env σ₀ hseg hgrp run (q := q) hq
  refine ⟨fun _ hlt => ?_, fun v hv _ hlt => ?_, fun e => h87 r tx hr htx sched c run pc hpc (by subst e; exact hy)⟩
  · rw [fr _ (not_notNT_rank r tx)]; exact (hin r tx hr htx).1 hlt
  · rw [fr _ (not_notNT_expert r _)]; exact (hin r tx hr htx).2 v hv hlt

/-- CANDIDATE (round 19). **The CTA 0 rosters under the frame**: `genK23_cta0_rosters5Y` with
`hSeg` given by `genK23_hSeg_of`. Possibly vacuous (part 3, `hseg` beyond the start segment, `hgrp`): these stay premises on the runs or the reachable states of the launch. Not covered: the
CTAs `bx ≥ 1` (`K23BxRestRoster`, held for #2887). -/
theorem genK23_cta0_rosters5_nt (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    (hseg : K23SegNT (genK23Launch plan env σ₀ N E C A T))
    (hgrp : K23GrpNT (genK23Launch plan env σ₀ N E C A T))
    (hin : ∀ r tx, r < N → tx < 128 → K23NTIn N E r tx σ)
    (h87 : ∀ r tx, r < N → tx < 128 → ∀ sched c,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      ∀ pc, c.pc (genAgent r 0 tx) = some (.ready pc) →
      ownOf (genAgent r 0 tx) c.trace ++ [(genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 2)] <+: k23Own5 N E r tx →
      K23SumsInt N E A r tx c.mem)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f) :
    RosterDiscipline (genK23Launch plan env σ₀ N E C A T) (f.trace.filter fun y => cta0Agent y.1) :=
  genK23_cta0_rosters5Y plan env σ₀ hS hP hNE hro (genK23_hSeg_of plan env σ₀ hseg hgrp hin h87) run

#axiomsClean notNT_baseClosed
#axiomsClean notNT_local
#axiomsClean not_notNT_rank
#axiomsClean not_notNT_expert
#axiomsClean k23StartTodo_storeNames
#axiomsClean k23StartTodo_noNT
#axiomsClean genK23_start_storeHome
#axiomsClean genK23_segment_notNT
#axiomsClean genK23_start_segment_notNT
#axiomsClean genK23_st_notNT
#axiomsClean genK23_start_inv
#axiomsClean genK23_segNT_of_inv
#axiomsClean k23_fire_pending
#axiomsClean k23_fireGroup_pending
#axiomsClean genK23_pending_nil
#axiomsClean genK23_step_nt
#axiomsClean genK23_nt_frame
#axiomsClean genK23_hSeg_of
#axiomsClean genK23_cta0_rosters5_nt
#print axioms k23StartTodo_noNT
#print axioms genK23_start_segment_notNT
#print axioms genK23_st_notNT
#print axioms genK23_start_inv
#print axioms genK23_segNT_of_inv
#print axioms genK23_pending_nil
#print axioms genK23_nt_frame
#print axioms genK23_hSeg_of
#print axioms genK23_cta0_rosters5_nt

/-! ## Round 20: part 3 of `hSeg` (`K23SumsInt` before the `DD:87` arrival)

Part 3 of `K23SegPre` reads the column `tx` of `per_rank_buffer` and of `per_expert_buffer` of
rank `r` (`K23Col`). Other ranks store to these columns: `DD:66` of rank `j`, thread `r`, stores
row `j` of column `r` of `per_rank_buffer` on rank `r`, and `DD:68` of rank `j`, thread `r`,
iteration `tx` stores row `j` of column `tx` of `per_expert_buffer` on rank `r`. The thread's own
`DD:75` rewrites its `per_rank_buffer` column in place, in the segment before its `DD:87` arrival.

Here the column is framed by its writers. Under a segment obligation (`K23SegCol`: only the
thread's own segment before the `DD:87` arrival writes a column cell) and a group obligation
(`K23GrpColR`: in every run, a group member that writes a column cell `q` is a store of `sv q`), every column
cell holds its initial value or `sv q` until the thread's own `DD:87` segment runs
(`genK23_col_frame`). So part 3 follows from a premise on the input, `K23MixIn`: `K23SumsInt`
holds at every mix of initial and stored column values. The rendezvous order is not used; with it,
the mix would narrow to the stored values of the rows written before `DD:70`.

**Premise finding (not a kernel finding).** `SyncCut.half c n k` is the same event for every
even `k` (`k23Arr_even`), so the `DD:87` arrival entry is also the patched `74` arrival and the
`DD:107` arrival entry. Part 3 of `K23SegPre` is therefore also read at the `DD:107` point
(`k23Arr_at107`), after the thread's own `DD:75` rewrite. That piece (`h107`) is not discharged
here, and by hand reading (not machine-checked) it fails on the input `(2^30, 0)` at `N = 2`,
which corrects the round 17 hand reading that `hSeg` admits that input. -/

/-- The `DD:87` arrival event of a CTA 0 thread of rank `r`. -/
abbrev k23Arr (r : Nat) : Event := SyncCut.half ⟨r, [0]⟩ 128 2

/-- CANDIDATE (round 20). The patched `74` arrival (`k = 0`) and the `DD:107` arrival (`k = 4`)
are the same event as the `DD:87` arrival. -/
theorem k23Arr_even (r : Nat) :
    SyncCut.half ⟨r, [0]⟩ 128 0 = k23Arr r ∧ SyncCut.half ⟨r, [0]⟩ 128 4 = k23Arr r := by
  simp [k23Arr, SyncCut.half]

/-- CANDIDATE (round 20). **Part 3 is also read at the `DD:107` point**: a prefix of `k23Own5`
longer than `k23Own3`, followed by the `DD:87` arrival entry, is again a prefix of `k23Own5`. -/
theorem k23Arr_at107 (N E r tx : Nat) :
    ∃ X : Trace, (k23Own3 N E r tx).length < X.length ∧
      X ++ [(genAgent r 0 tx, k23Arr r)] <+: k23Own5 N E r tx := by
  refine ⟨k23Own4 N E r tx ++ ((if tx < N then [(genAgent r 0 tx, BlocksCut.wordRelease (view r "barrier_signal" [N]).base 1 r tx)] else []) ++
      [(genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 4), (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 5)] ++
      (if tx < N then [(genAgent r 0 tx, ld72Ev r tx)] else [])), ?_,
    [(genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 5)], ?_⟩
  · rw [k23Own4]; simp only [List.length_append, k23Seg87, List.length_cons, List.length_nil]; omega
  · rw [← (k23Arr_even r).2]; simp [k23Own5, k23Seg99]

/-- Round 20. **The column cells part 3 reads**: column `tx` of `per_rank_buffer` (for `tx < N`)
and of `per_expert_buffer` (for `tx < E / N`) on rank `r`, rows `j < N`. -/
def K23Col (N E r tx : Nat) (p : Addr) : Prop :=
  (tx < N ∧ ∃ j < N, p = prbAddr N r tx j) ∨ (tx < E / N ∧ ∃ j < N, p = pebAddr N E r tx j)

/-- Round 20. The regions of the column cells. -/
def k23ColRegions : List VeriTile.Triton.RegionName := [⟨"per_rank_buffer"⟩, ⟨"per_expert_buffer"⟩]

theorem k23Col_region {N E r tx : Nat} {p : Addr} (h : K23Col N E r tx p) : p.region ∈ k23ColRegions := by
  rcases h with ⟨-, j, -, rfl⟩ | ⟨-, j, -, rfl⟩ <;> simp [k23ColRegions, prbAddr, pebAddr]

/-- CANDIDATE (round 20). **A `T.st` cut whose operand buffers avoid `per_rank_buffer` and
`per_expert_buffer` writes no column cell** of any thread (`resolveSt_writes`). -/
theorem genK23_st_notCol {q : Cursor} {a : Agent} {args : List Argument}
    {n : Dist.Next (Except String Cursor)} (h : q.resolveSt a args = .ok n)
    (hs : StoreHome (argHeadNames args) (fun p => p.region ∉ k23ColRegions) q.names) :
    ∃ x, n = .emitGroup x [] (fun _ => .ok q) ∧ ∀ p ∈ x.event.writeCells, ∀ N E r tx, ¬ K23Col N E r tx p := by
  obtain ⟨x, rfl, hx⟩ := resolveSt_writes h
  refine ⟨x, rfl, fun p hp N E r tx hc => ?_⟩
  obtain ⟨m, hm, r', hr, he⟩ := hx p hp
  exact absurd (k23Col_region hc) (he ▸ hs m r' hr hm)

/-- Round 20. **The segment obligation of the columns** (named, on the runs): a segment that
writes a column cell of `(r, tx)` is the thread's own segment before its `DD:87` arrival: the
thread has `|k23Own3|` own entries, and the event after the segment is the arrival. -/
def K23SegCol (N E r tx : Nat) (l : Dist.Launch (Except String Cursor)) (σ : DistState) : Prop :=
  ∀ sched c, Run l (l.initial σ) sched c → ∀ a pc, c.pc a = some (.ready pc) →
    ∀ q ∈ ((l.program a).segment pc).writes c.mem, K23Col N E r tx q →
      a = genAgent r 0 tx ∧ (ownOf a c.trace).length = (k23Own3 N E r tx).length ∧
        ∃ e t k, (l.program a).next pc c.mem = .emitGroup e t k ∧ e.event = k23Arr r

/-- Round 20. **The group obligation of the columns** (named): a member of a reachable group that
writes a column cell `q` of `(r, tx)` is a store of the value `sv q`. -/
def K23GrpCol (N E r tx : Nat) (sv : Addr → VeriTile.Triton.MemCell) (l : Dist.Launch (Except String Cursor)) : Prop :=
  ∀ a h t k, PCReach l a (.waiting h t k) → ∀ x ∈ h :: t, ∀ q ∈ x.event.writeCells, K23Col N E r tx q →
    (∃ m, x.event = .access .store q m) ∧ x.data = .store (sv q)

/-- Round 23. **The group obligation of the columns, on the runs** (named): in every run from `σ`,
a member of a group that a thread waits to fire and that writes a column cell `q` of `(r, tx)` is
a store of the value `sv q`. `K23GrpCol` reads the same condition at every `PCReach` state, where
each segment may have run under any memory; `genK23_grpCol_refuted` shows that this cannot hold
once the `DD:65` cursor of a thread with `tx < N` is reachable, so the column frame now takes this
run form. -/
def K23GrpColR (N E r tx : Nat) (sv : Addr → VeriTile.Triton.MemCell) (l : Dist.Launch (Except String Cursor))
    (σ : DistState) : Prop :=
  ∀ sched c, Run l (l.initial σ) sched c → ∀ a h t k, c.pc a = some (.waiting h t k) →
    ∀ x ∈ h :: t, ∀ q ∈ x.event.writeCells, K23Col N E r tx q →
      (∃ m, x.event = .access .store q m) ∧ x.data = .store (sv q)

/-- Round 23. The run form is implied by the `PCReach` form (`run_reach`). -/
theorem k23GrpColR_of {N E r tx : Nat} {sv : Addr → VeriTile.Triton.MemCell}
    {l : Dist.Launch (Except String Cursor)} (h : K23GrpCol N E r tx sv l) (σ : DistState) :
    K23GrpColR N E r tx sv l σ :=
  fun _ _ run a h' t k hpc => h a h' t k ((run_reach run).1 a _ hpc)

/-- CANDIDATE (round 23). **`K23GrpCol` fails at every launch whose `DD:65` cursor is reachable**
(a statement finding on a round-20 premise, not a kernel finding). `PCReach` lets the segment
before the `DD:66` cut run under any memory, and the cut stores the int32 truncation of the
`num_tokens_per_rank[tx]` cell it read (`genK23_dd66_next`). So the stores `0` and `1` into
`per_rank_buffer[r, tx]` of peer `tx`, a column cell of `(tx, tx)`, are both reachable groups,
and no single `sv` matches both. -/
theorem genK23_grpCol_refuted (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) {σ σ' : DistState}
    (hreach : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx)
      (.ready (.ok (q65 (factFrame N E C A T r tx σ none) σ'))))
    (sv : Addr → VeriTile.Triton.MemCell) :
    ¬ K23GrpCol N E tx tx sv (genK23Launch plan env σ₀ N E C A T) := by
  intro h
  have key : ∀ z : Int, VeriTile.Triton.MemCell.of .int (Int32.ofInt z).toInt = sv (prbAddr N tx tx r) := by
    intro z
    have hz : (({zeroMem with cell := fun _ => VeriTile.Triton.MemCell.of .int z} : DistState).cell
        ⟨.global r, ⟨"num_tokens_per_rank"⟩, tx⟩).readAs .int = some z := by simp
    have hn := genK23_dd66_next plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt σ σ' _ hz
    have hw := PCReach.next (c := .waiting _ [] _) hreach (by rw [hn]; rfl)
    have hc := h _ _ _ _ hw _ (List.mem_cons_self ..) (prbAddr N tx tx r)
      (by simp [Event.writeCells, prbAddr]) (.inl ⟨hlt, r, hr, rfl⟩)
    simpa using hc.2
  have e := congrArg (fun c => c.readAs .int) ((key 0).trans (key 1).symm)
  simp at e

/-- Round 20. **The input premise of part 3** (CANDIDATE, named): `K23SumsInt` holds at every
memory whose column cells each hold the initial value or the stored value `sv q`. It is a premise
on the input `σ` and on `sv`, not on the runs. -/
def K23MixIn (N E A r tx : Nat) (sv : Addr → VeriTile.Triton.MemCell) (σ : DistState) : Prop :=
  ∀ σ' : DistState, (∀ q, K23Col N E r tx q → σ'.cell q = σ.cell q ∨ σ'.cell q = sv q) →
    K23SumsInt N E A r tx σ'

/-- Round 20. **Before the thread's own `DD:87` segment has run**: fewer own entries than
`k23Own3`, or exactly as many and not waiting at the `DD:87` arrival. -/
def K23Pre87 {P : Type} (N E r tx : Nat) (tr : Trace) (pc : Option (VeriTile.Dist.Cursor P)) : Prop :=
  (ownOf (genAgent r 0 tx) tr).length < (k23Own3 N E r tx).length ∨
  ((ownOf (genAgent r 0 tx) tr).length = (k23Own3 N E r tx).length ∧
    ∀ h t k, pc = some (.waiting h t k) → h.event ≠ k23Arr r)

/-- CANDIDATE (round 20). A group whose members store `sv q` whenever they write `q` leaves `q`
unchanged or holding `sv q`. -/
theorem k23_fireGroup_col {P : Type} {l : Launch P} {a : Agent} {s : Machine} {es : List Emission}
    {final : Machine} {vs : List (Option VeriTile.Triton.MemCell)} (hf : FireGroup l a s es final vs)
    {sv : Addr → VeriTile.Triton.MemCell} {q : Addr}
    (h : ∀ x ∈ es, q ∈ x.event.writeCells → (∃ m, x.event = .access .store q m) ∧ x.data = .store (sv q)) :
    final.mem.cell q = s.mem.cell q ∨ final.mem.cell q = sv q := by
  induction hf with
  | nil => exact .inl rfl
  | @cons s x mem pending v xs final vs _ _ _ fire _ ih =>
    have hx : mem.cell q = s.mem.cell q ∨ mem.cell q = sv q := by
      by_cases hw : q ∈ x.event.writeCells
      · obtain ⟨⟨m, he⟩, hd⟩ := h x (by simp) hw
        cases fire with
        | store a' p m' v =>
          simp at he hd
          obtain ⟨rfl, -⟩ := he
          subst hd
          exact .inr (l.cells.read_same _ _ _)
        | _ => simp at he
      · exact .inl (fire.cell_frame hw)
    rcases ih (fun y hy => h y (by simp [hy])) with e | e
    · rcases hx with e' | e'
      · exact .inl (e.trans e')
      · exact .inr (e.trans e')
    · exact .inr e

/-- CANDIDATE (round 20). **One step of the column frame.** If the thread has not run its own
`DD:87` segment after the step, it had not before it, and the step leaves each column cell
unchanged or holding its stored value. -/
theorem genK23_col_step (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} {σ : DistState} {sv : Addr → VeriTile.Triton.MemCell}
    (hgrp : K23GrpNT (genK23Launch plan env σ₀ N E C A T))
    (hsc : K23SegCol N E r tx (genK23Launch plan env σ₀ N E C A T) σ)
    (hgc : K23GrpColR N E r tx sv (genK23Launch plan env σ₀ N E C A T) σ)
    {xs : Schedule} {s t : Config (Except String Cursor)} {c : Choice}
    (r0 : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s)
    (st : step (genK23Launch plan env σ₀ N E C A T) s c t)
    (ht : K23Pre87 N E r tx t.trace (t.pc (genAgent r 0 tx))) {q : Addr} (hq : K23Col N E r tx q) :
    K23Pre87 N E r tx s.trace (s.pc (genAgent r 0 tx)) ∧ (t.mem.cell q = s.mem.cell q ∨ t.mem.cell q = sv q) := by
  have hR := run_reach r0
  cases st with
  | @segment a pc seg mem atPC code owner access success =>
    subst code
    have htr : ∀ (m : DistState) (o : Occurrence), o.event? = none →
        Machine.trace ⟨m, s.history ++ [o], s.pending⟩ = s.trace := fun m o ho => by
      simp [Machine.trace, List.filterMap_append, ho]
    change K23Pre87 N E r tx (Machine.trace ⟨mem, _, s.pending⟩) _ at ht
    rw [htr _ _ rfl] at ht
    refine ⟨?_, ?_⟩
    · rcases ht with h1 | ⟨h1, h2⟩
      · exact .inl h1
      · refine .inr ⟨h1, fun h t' k e => ?_⟩
        by_cases ea : a = genAgent r 0 tx
        · subst ea; rw [atPC] at e; cases e
        · refine h2 h t' k ?_
          simp only [Function.update_of_ne (Ne.symm ea)]; exact e
    · by_cases hw : q ∈ (((genK23Launch plan env σ₀ N E C A T).program a).segment pc).writes s.mem
      · obtain ⟨ea, hl, e, t', k, hn, he⟩ := hsc xs s r0 a pc atPC q hw hq
        subst ea
        exfalso
        rcases ht with h1 | ⟨-, h2⟩
        · rw [hl] at h1; exact lt_irrefl _ h1
        · exact h2 e t' k (by simp [Function.update_self, hn, Next.cursor]) he
      · exact .inl ((genK23_footReach_all plan env σ₀ N E C A T _ _ (hR.1 _ _ atPC)).frame _ _ success q hw)
  | @fire b h tl k final values atPC owned events =>
    obtain ⟨hh, -⟩ := FireGroup.k23Shape events
    obtain ⟨pc0, hs⟩ := pcReach_started (hR.1 _ _ atPC)
    obtain ⟨cc, g, t'', rfl⟩ := genK23_threads plan env σ₀ N E C A T _ (by rw [hs]; rfl)
    have hact : ∀ x ∈ h :: tl, x.actor = .thread cc g t'' := fun x hx => by
      have := owned x hx; simpa [Agent.within] using this
    have htr : Machine.trace final = s.trace ++ (h :: tl).map (fun x => (x.actor, x.event)) := by
      rw [Machine.trace, hh, List.filterMap_append]
      simp [Machine.trace, Occurrence.event?, List.filterMap_map]
    change K23Pre87 N E r tx (Machine.trace final) _ at ht
    rw [htr] at ht
    unfold K23Pre87 at ht
    rw [ownOf_append] at ht
    refine ⟨?_, k23_fireGroup_col events fun x hx hw => hgc xs s r0 _ _ _ _ atPC x hx q hw hq⟩
    by_cases ea : Agent.thread cc g t'' = genAgent r 0 tx
    · apply Or.inl
      have hnew : 1 ≤ (ownOf (genAgent r 0 tx) ((h :: tl).map fun x => (x.actor, x.event))).length := by
        simp [ownOf, hact h (by simp), ea]
      rcases ht with h1 | ⟨h1, -⟩ <;> simp only [List.length_append] at h1 <;> omega
    · have hnew : ownOf (genAgent r 0 tx) ((h :: tl).map fun x => (x.actor, x.event)) = [] := by
        simp only [ownOf, List.filter_eq_nil_iff]
        intro y hy
        obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy
        simp [hact x hx, ea]
      rw [hnew, List.append_nil] at ht
      rcases ht with h1 | ⟨h1, h2⟩
      · exact .inl h1
      · refine .inr ⟨h1, fun h' t' k' e => h2 h' t' k' ?_⟩
        simp only [Function.update_of_ne (Ne.symm ea)]; exact e
  | deliver outstanding =>
    rw [genK23_pending_nil plan env σ₀ hgrp r0] at outstanding; simp at outstanding

/-- CANDIDATE (round 20). **The column frame.** In every run, under the two column obligations
and the group obligation `K23GrpNT`, every column cell of `(r, tx)` holds its initial value or its
stored value `sv q` at every configuration before the thread's own `DD:87` segment has run. -/
theorem genK23_col_frame (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} {σ : DistState} {sv : Addr → VeriTile.Triton.MemCell}
    (hgrp : K23GrpNT (genK23Launch plan env σ₀ N E C A T))
    (hsc : K23SegCol N E r tx (genK23Launch plan env σ₀ N E C A T) σ)
    (hgc : K23GrpColR N E r tx sv (genK23Launch plan env σ₀ N E C A T) σ)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hf : K23Pre87 N E r tx f.trace (f.pc (genAgent r 0 tx))) {q : Addr} (hq : K23Col N E r tx q) :
    f.mem.cell q = σ.cell q ∨ f.mem.cell q = sv q := by
  have H : ∀ {s ys f}, Run (genK23Launch plan env σ₀ N E C A T) s ys f → ∀ xs,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s →
      K23Pre87 N E r tx f.trace (f.pc (genAgent r 0 tx)) →
      K23Pre87 N E r tx s.trace (s.pc (genAgent r 0 tx)) ∧
        ((s.mem.cell q = σ.cell q ∨ s.mem.cell q = sv q) → (f.mem.cell q = σ.cell q ∨ f.mem.cell q = sv q)) := by
    intro s ys f run
    induction run with
    | nil => exact fun _ _ h => ⟨h, id⟩
    | cons st _ ih =>
      intro xs r0 hf
      obtain ⟨ht, hi⟩ := ih (xs ++ [_]) (k23Run_snoc r0 st) hf
      obtain ⟨hs, hc⟩ := genK23_col_step plan env σ₀ hgrp hsc hgc r0 st ht hq
      refine ⟨hs, fun h0 => hi ?_⟩
      rcases hc with e | e
      · rw [e]; exact h0
      · exact .inr e
  exact (H run [] (.nil _) hf).2 (.inl rfl)

/-- CANDIDATE (round 20). **Part 3 at the patched `74` and `DD:87` points.** Wherever a CTA 0
thread is ready with at most `|k23Own3|` own entries, `K23SumsInt` holds, under the column
obligations, `K23GrpNT` and the input premise `K23MixIn`. -/
theorem genK23_sums_pre87 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} {σ : DistState} {sv : Addr → VeriTile.Triton.MemCell}
    (hgrp : K23GrpNT (genK23Launch plan env σ₀ N E C A T))
    (hsc : K23SegCol N E r tx (genK23Launch plan env σ₀ N E C A T) σ)
    (hgc : K23GrpColR N E r tx sv (genK23Launch plan env σ₀ N E C A T) σ)
    (hmix : K23MixIn N E A r tx sv σ)
    {sched : Schedule} {c : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c)
    {pc : Except String Cursor} (hpc : c.pc (genAgent r 0 tx) = some (.ready pc))
    (hlen : (ownOf (genAgent r 0 tx) c.trace).length ≤ (k23Own3 N E r tx).length) :
    K23SumsInt N E A r tx c.mem := by
  refine hmix c.mem fun q hq => genK23_col_frame plan env σ₀ hgrp hsc hgc run ?_ hq
  rcases Nat.lt_or_eq_of_le hlen with h | h
  · exact .inl h
  · exact .inr ⟨h, fun h' t k e => by rw [hpc] at e; cases e⟩

/-- CANDIDATE (round 20). **Part 3 of `hSeg` reduced to its `DD:107` piece.** The premise `h87`
of `genK23_hSeg_of` follows from the column obligations, `K23GrpNT`, the input premise `K23MixIn`
and `h107`: part 3 where the thread is ready with more than `|k23Own3|` own entries (the `DD:107`
point, `k23Arr_at107`). Possibly vacuous (h107): it is read after the thread's own `DD:75`
rewrite. -/
theorem genK23_h87_of (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} {σ : DistState} {sv : Addr → VeriTile.Triton.MemCell}
    (hgrp : K23GrpNT (genK23Launch plan env σ₀ N E C A T))
    (hsc : ∀ r tx, r < N → tx < 128 → K23SegCol N E r tx (genK23Launch plan env σ₀ N E C A T) σ)
    (hgc : ∀ r tx, r < N → tx < 128 → K23GrpColR N E r tx sv (genK23Launch plan env σ₀ N E C A T) σ)
    (hmix : ∀ r tx, r < N → tx < 128 → K23MixIn N E A r tx sv σ)
    (h107 : ∀ r tx, r < N → tx < 128 → ∀ sched c,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      ∀ pc, c.pc (genAgent r 0 tx) = some (.ready pc) →
      (k23Own3 N E r tx).length < (ownOf (genAgent r 0 tx) c.trace).length →
      ownOf (genAgent r 0 tx) c.trace ++ [(genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 2)] <+: k23Own5 N E r tx →
      K23SumsInt N E A r tx c.mem) :
    ∀ r tx, r < N → tx < 128 → ∀ sched c,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      ∀ pc, c.pc (genAgent r 0 tx) = some (.ready pc) →
      ownOf (genAgent r 0 tx) c.trace ++ [(genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 2)] <+: k23Own5 N E r tx →
      K23SumsInt N E A r tx c.mem := by
  intro r tx hr htx sched c run pc hpc hy
  by_cases h : (ownOf (genAgent r 0 tx) c.trace).length ≤ (k23Own3 N E r tx).length
  · exact genK23_sums_pre87 plan env σ₀ hgrp (hsc r tx hr htx) (hgc r tx hr htx) (hmix r tx hr htx) run hpc h
  · exact h107 r tx hr htx sched c run pc hpc (by omega) hy

/-- CANDIDATE (round 20). **Step 4 of round 18: the CTA 0 rosters from premises on the input and
named reachability obligations.** `genK23_cta0_rosters5_nt` with: the segment obligation in the
shape the P17 follow-up is expected to give (`hinv`: `K23NTInv` at every reachable ready cursor,
through `genK23_segNT_of_inv`); the group obligations `K23GrpNT` and `K23GrpColR`; the column
segment obligation `K23SegCol`; the input premises `K23NTIn` and `K23MixIn`; and the `DD:107`
piece `h107`. Possibly vacuous (hinv, hgrp, hsc, hgc: not shown at any instance; h107: read after
the own rewrite). Not covered: the CTAs `bx ≥ 1` (held for #2887). -/
theorem genK23_cta0_rosters5Y_init (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState} {Ln : List Name}
    {sv : Addr → VeriTile.Triton.MemCell}
    (hinv : ∀ a p, PCReach (genK23Launch plan env σ₀ N E C A T) a (.ready (.ok p)) → K23NTInv Ln p)
    (hgrp : K23GrpNT (genK23Launch plan env σ₀ N E C A T))
    (hsc : ∀ r tx, r < N → tx < 128 → K23SegCol N E r tx (genK23Launch plan env σ₀ N E C A T) σ)
    (hgc : ∀ r tx, r < N → tx < 128 → K23GrpColR N E r tx sv (genK23Launch plan env σ₀ N E C A T) σ)
    (hin : ∀ r tx, r < N → tx < 128 → K23NTIn N E r tx σ)
    (hmix : ∀ r tx, r < N → tx < 128 → K23MixIn N E A r tx sv σ)
    (h107 : ∀ r tx, r < N → tx < 128 → ∀ sched c,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      ∀ pc, c.pc (genAgent r 0 tx) = some (.ready pc) →
      (k23Own3 N E r tx).length < (ownOf (genAgent r 0 tx) c.trace).length →
      ownOf (genAgent r 0 tx) c.trace ++ [(genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 2)] <+: k23Own5 N E r tx →
      K23SumsInt N E A r tx c.mem)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f) :
    RosterDiscipline (genK23Launch plan env σ₀ N E C A T) (f.trace.filter fun y => cta0Agent y.1) :=
  genK23_cta0_rosters5_nt plan env σ₀ hS hP hNE hro (genK23_segNT_of_inv plan env σ₀ hinv) hgrp hin
    (genK23_h87_of plan env σ₀ hgrp hsc hgc hmix h107) run

/-! ### Round 20: the input premises at the `N = 2` instance -/

/-- The int32 `0` cell. -/
def k23Zero : VeriTile.Triton.MemCell := VeriTile.Triton.MemCell.of .int (0 : Int)

/-- CANDIDATE (round 20). **Both input premises hold at the `N = 2` instance**: at the all-zero
memory, `K23NTIn` holds, and `K23MixIn` holds with the stored value `0`, for every thread. -/
theorem k23N2_inputs (r tx : Nat) :
    K23NTIn 2 2 r tx zeroMem ∧ K23MixIn 2 2 1 r tx (fun _ => k23Zero) zeroMem := by
  have h0 : nw 0 = 0 := rfl
  have hc : ∀ p, (zeroMem.cell p).readAs .int = some (0 : Int) := fun p => by simp [zeroMem]
  refine ⟨⟨fun _ => ⟨0, hc _⟩, fun v _ _ => ⟨0, hc _, by decide⟩⟩, fun σ' h => ?_⟩
  have hc' : ∀ q, K23Col 2 2 r tx q → (σ'.cell q).readAs .int = some (0 : Int) := fun q hq => by
    rcases h q hq with e | e <;> rw [e] <;> exact hc q
  refine ⟨fun hlt => ⟨fun _ => 0, fun j hj => hc' _ (.inl ⟨hlt, j, hj, rfl⟩), fun k hk => ?_⟩,
    fun hlt => ⟨fun _ => 0, fun j hj => hc' _ (.inr ⟨hlt, j, hj, rfl⟩), fun k hk => ?_, by norm_num,
      by simp [psum, h0], by simp [psum, h0, In32]⟩⟩
  all_goals interval_cases k <;> simp [psum, h0, In32]

/-- CANDIDATE (round 20). **`genK23_cta0_rosters5Y_init` at `N = 2`**: the input premises are
discharged (`k23N2_inputs`). What remains are the reachability obligations `hinv`, `hgrp`, `hsc`
and `hgc`, and the `DD:107` piece `h107`; none is shown at this instance. Possibly vacuous (hinv,
hgrp, hsc, hgc, h107). -/
theorem genK23_cta0_rosters5Y_init_N2 (e : Dist.Launch Unit) (σ₀ : DistState) {Ln : List Name}
    (hinv : ∀ a p, PCReach (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) a (.ready (.ok p)) → K23NTInv Ln p)
    (hgrp : K23GrpNT (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1))
    (hsc : ∀ r tx, r < 2 → tx < 128 → K23SegCol 2 2 r tx (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) zeroMem)
    (hgc : ∀ r tx, r < 2 → tx < 128 → K23GrpColR 2 2 r tx (fun _ => k23Zero) (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) zeroMem)
    (h107 : ∀ r tx, r < 2 → tx < 128 → ∀ sched c,
      Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial zeroMem) sched c →
      ∀ pc, c.pc (genAgent r 0 tx) = some (.ready pc) →
      (k23Own3 2 2 r tx).length < (ownOf (genAgent r 0 tx) c.trace).length →
      ownOf (genAgent r 0 tx) c.trace ++ [(genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 2)] <+: k23Own5 2 2 r tx →
      K23SumsInt 2 2 1 r tx c.mem)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial zeroMem) sched f) :
    RosterDiscipline (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) (f.trace.filter fun y => cta0Agent y.1) :=
  genK23_cta0_rosters5Y_init k23N2Plan (k23N2Env e) σ₀ (by norm_num [K23Sizes]) (k23Plan_sat 2 1 1) (by norm_num)
    (k23N2_roster_sat e σ₀) hinv hgrp hsc hgc (fun r tx _ _ => (k23N2_inputs r tx).1)
    (fun r tx _ _ => (k23N2_inputs r tx).2) h107 run

#axiomsClean k23Arr_even
#axiomsClean k23Arr_at107
#axiomsClean k23Col_region
#axiomsClean genK23_st_notCol
#axiomsClean k23_fireGroup_col
#axiomsClean genK23_col_step
#axiomsClean genK23_col_frame
#axiomsClean genK23_sums_pre87
#axiomsClean genK23_h87_of
#axiomsClean genK23_cta0_rosters5Y_init
#axiomsClean k23N2_inputs
#axiomsClean genK23_cta0_rosters5Y_init_N2
#print axioms k23Arr_even
#print axioms k23Arr_at107
#print axioms k23Col_region
#print axioms genK23_st_notCol
#print axioms k23_fireGroup_col
#print axioms genK23_col_step
#print axioms genK23_col_frame
#print axioms genK23_sums_pre87
#print axioms genK23_h87_of
#print axioms genK23_cta0_rosters5Y_init
#print axioms k23N2_inputs
#print axioms genK23_cta0_rosters5Y_init_N2


end VeriTile.Bench.DeepEP.GeneratedK23
