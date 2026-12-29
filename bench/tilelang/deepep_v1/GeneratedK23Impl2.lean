import bench.tilelang.deepep_v1.GeneratedK23Impl
import bench.tilelang.deepep_v1.GeneratedK23TailDrf
import bench.tilelang.deepep_v1.GeneratedK23Nv3

/-! # #2597 K23 round 90E: the CTA 0 `T.sync_threads` edges (E2, E3) and the acquire fold

UNSIGNED, CANDIDATE, NO CLAIM. It states no ledger result, changes no signed statement and no
frozen definition, and changes no earlier statement: every theorem here is new, and every name
starts with `k23I2`, `K23I2` or `genK23I2`.

Plan `documents/deepep-simulation-plan/K23-K24-K27.md` §5 and §6. The hand K23 orders the CTA's
steps by the program order of one CTA agent; on the generated launch they are on different
threads, ordered by the barriers.

- **E2 and E3 (and the patched `107` round): `genK23I2_hb0`.** For every round `k` of the CTA 0
  phase object `c114 r 0` (patched `74` is `k = 0`, `DD:87` is `k = 1`, patched `107` is `k = 2`),
  every occurrence of thread `t` before its `(k+1)`-th arrival happens before every occurrence of
  thread `tx` after its round-`k` return, by the `RoundEdge` of the phase object. `genK23I2_hb74`
  and `genK23I2_hb87` are the cases E2 and E3.
- **The acquire fold of plan §6 together with E1: `genK23I2_fold74`.** The hand's
  `.barrier1Wait` is one CTA acquire wait. On the generated launch, the `DD:70` return is a plain
  wait, and the order comes from the per-thread acquire load of patched `73` and the patched `74`
  `T.sync_threads()`. The theorem proves the order the hand wait gives: every `DD:66`/`DD:68`
  store of thread `r` of CTA 0 of rank `s` happens before every occurrence of every thread `tx`
  of CTA 0 of rank `r` after its patched `74` return, at every cell. The chain is: program order
  to the thread's `DD:70` word release (E1); the release–acquire edge (`ReadsFrom` and
  `SyncEdge`) from that release to the patched `73` load of `barrier_signal[s]` by thread `s` of
  rank `r` (`genK23I2_sync70`); program order to its patched `74` arrival; the `RoundEdge`
  (`genK23I2_hb0`, `k = 0`); program order after the return.
- **Every write of a `barrier_signal` cell is an atomic update** (`genK23I2_bsWrite`), which is the
  `ReadsFrom` condition: segments write no such cell (89C's `genK23_segQB`), the CTA 0 events are
  those of `k23Own5`, and the CTAs `bx ≥ 1` emit only their `DD:114` halves (`K23LinkB`).

**Premise kept.** `hlink : K23LinkB N f.trace` (89B's named hypothesis: the CTA `bx ≥ 1`
threads' entries are prefixes of their `DD:114` halves). 89A's `genK23_linkB_S` proves each
instance from the input premises `hb`/`hx`; it is not imported here because 89A's
`GeneratedK23Frame` and 89C's `GeneratedK23Nv` both declare `k23_step_trace`, and this module
needs 89C's `genK23_segQB`. -/

namespace VeriTile.Bench.DeepEP.GeneratedK23
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.ReachWrap

/-! ## The events of a CTA 0 thread -/

/-- The event shapes of `k23Own5 N E r t`. -/
def K23I2Shape (N r t : Nat) (e : Event) : Prop :=
  (∃ k, e = BlocksCut.half Bool.false 0 (128 * N) k) ∨ (∃ k, e = BlocksCut.half Bool.true 0 (128 * N) k) ∨
  (∃ k, e = SyncCut.half ⟨r, [0]⟩ 128 k) ∨ e = ld72Ev r t ∨
  e = BlocksCut.wordRelease (view r "barrier_signal" [N]).base 1 r t ∨
  (∃ q, e = .access .store q .plain ∧ q.region ≠ ⟨"barrier_signal"⟩)

theorem k23I2_own5_shape {N E r t : Nat} {y : Agent × Event} (hy : y ∈ k23Own5 N E r t) :
    y.1 = genAgent r 0 t ∧ K23I2Shape N r t y.2 := by
  suffices h : ∀ y ∈ k23Own5 N E r t, y.1 = genAgent r 0 t ∧ K23I2Shape N r t y.2 from h y hy
  rw [k23I_own5_eq]
  unfold k23Mid k23Sync3 k23Seg87 k23Seg99 k23IArr k23IRet1
  by_cases h : t < N <;>
  simp only [h, ↓reduceIte, List.forall_mem_append, List.forall_mem_cons, List.forall_mem_map,
    List.mem_range] <;>
  and_intros <;>
  first
    | rfl
    | trivial
    | exact .inl ⟨_, rfl⟩
    | exact .inr (.inl ⟨_, rfl⟩)
    | exact .inr (.inr (.inl ⟨_, rfl⟩))
    | exact .inr (.inr (.inr (.inl rfl)))
    | exact .inr (.inr (.inr (.inr (.inl rfl))))
    | exact .inr (.inr (.inr (.inr (.inr ⟨_, rfl, by simp⟩))))
    | (intro v hv; cases hv)
    | (intro v _; exact ⟨rfl, .inr (.inr (.inr (.inr (.inr
        ⟨⟨.global t, ⟨"per_expert_buffer"⟩, r * (E / N) + v⟩, rfl, by simp⟩))))⟩)

/-- A bump of the CTA 0 phase object of rank `r` in `k23Own5 N E r' t` is the even `T.sync_threads`
half of rank `r`. -/
theorem k23I2_shape_phase {N r t r0 : Nat} {e : Event} (he : K23I2Shape N r t e) {b : Bump}
    (hb : e.bump? = some b) (hc : b.counter = c114 r0 0) : r = r0 ∧ e = SyncCut.half ⟨r, [0]⟩ 128 0 := by
  rcases he with ⟨k, rfl⟩ | ⟨k, rfl⟩ | ⟨k, rfl⟩ | rfl | rfl | ⟨q, rfl, -⟩
  · unfold BlocksCut.half at hb; split_ifs at hb <;> simp [Event.bump?] at hb
    subst hb; simp [BlocksCut.counter, c114, SyncCut.phaseObject] at hc
  · unfold BlocksCut.half at hb; split_ifs at hb <;> simp [Event.bump?] at hb
    subst hb; simp [BlocksCut.counter, c114, SyncCut.phaseObject] at hc
  · unfold SyncCut.half at hb ⊢; split_ifs at hb with hk <;> simp [Event.bump?] at hb
    subst hb
    simp [c114, SyncCut.phaseObject] at hc
    exact ⟨hc, by simp [hk]⟩
  · simp [ld72Ev, Event.bump?] at hb
  · simp only [BlocksCut.wordRelease, Event.bump?, Option.some.injEq] at hb; subst hb
    simp [c114, SyncCut.phaseObject] at hc
  · simp [Event.bump?] at hb

/-- A write of a global `barrier_signal` cell in `k23Own5` is an atomic update (the word
releases of `DD:70` and `DD:99`). -/
theorem k23I2_shape_bs {N r t : Nat} {e : Event} (he : K23I2Shape N r t e) {kd : AccessKind} {q : Addr}
    {m : Dist.Mode} (hq : (kd, q, m) ∈ e.accesses) (hw : kd.writes = Bool.true)
    (hreg : q.region = ⟨"barrier_signal"⟩) : kd = .update ∧ ∃ s o, m = .atomic s o := by
  rcases he with ⟨k, rfl⟩ | ⟨k, rfl⟩ | ⟨k, rfl⟩ | rfl | rfl | ⟨q', rfl, hq'⟩
  · unfold BlocksCut.half at hq; split_ifs at hq <;>
      simp [Event.accesses, Bump.accesses, BlocksCut.counter] at hq
  · unfold BlocksCut.half at hq; split_ifs at hq <;>
      simp [Event.accesses, Bump.accesses, BlocksCut.counter] at hq
  · unfold SyncCut.half at hq; split_ifs at hq <;>
      simp [Event.accesses, Bump.accesses, SyncCut.phaseObject] at hq
  · simp only [ld72Ev, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hq
    obtain ⟨rfl, -, -⟩ := hq; simp [AccessKind.writes] at hw
  · simp only [BlocksCut.wordRelease, Event.accesses, Bump.accesses, List.mem_singleton,
      Prod.mk.injEq] at hq
    obtain ⟨rfl, -, rfl⟩ := hq
    exact ⟨rfl, _, _, rfl⟩
  · simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hq
    obtain ⟨-, rfl, -⟩ := hq; exact absurd hreg hq'

/-! ## E2 and E3: the CTA 0 phase object -/

/-- The odd `T.sync_threads` half `2k+1` of CTA 0 is the round-`k+1` acquire wait. -/
theorem k23I2_halfOdd (r k : Nat) :
    SyncCut.half ⟨r, [0]⟩ 128 (2 * k + 1) = .wait (c114 r 0) .ge ((k + 1) * 128) (.atomic .cta .acquire) := by
  have h1 : (2 * k + 1) % 2 ≠ 0 := by omega
  have h2 : (2 * k + 1) / 2 + 1 = k + 1 := by omega
  simp only [SyncCut.half, if_neg h1, h2, c114]

/-- CANDIDATE (round 90E). **Every trace entry that bumps the CTA 0 phase object `c114 r 0` is the
even `T.sync_threads` half of a CTA 0 thread of rank `r`**, in every run from the int32 range,
given `K23LinkB` for its trace. The CTA 0 entries are those of `k23Own5` (`genK23_cta0_link5`);
the CTAs `bx ≥ 1` bump only their own phase objects (`K23LinkB`). -/
theorem genK23I2_phase0 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) {σ : DistState} (hR : K23Range N E A B σ) {sched : Schedule}
    {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace) (r : Nat) :
    ∀ y ∈ f.trace, ∀ b, y.2.bump? = some b → b.counter = c114 r 0 →
      ∃ t, t < 128 ∧ y = (genAgent r 0 t, SyncCut.half ⟨r, [0]⟩ 128 0) := by
  intro y hy b hb hc
  obtain ⟨r', bx', t', hr', hbx', ht', hy1⟩ := genK23_trace_agent plan env σ₀ hN run y hy
  have hyo : y ∈ ownOf (genAgent r' bx' t') f.trace := List.mem_filter.2 ⟨hy, by simp [hy1]⟩
  rcases Nat.eq_zero_or_pos bx' with h0 | hpos
  · subst h0
    have hl := genK23_cta0_link5 plan env σ₀ hS hP hr' ht' hNE
      (genK23_hG_range_closed plan env σ₀ hN hS hP hNE hR r' t' hr' ht') run
    obtain ⟨e1, e2⟩ := k23I2_own5_shape (hl.subset hyo)
    obtain ⟨rfl, e3⟩ := k23I2_shape_phase e2 hb hc
    exact ⟨t', ht', Prod.ext e1 e3⟩
  · rcases mem_k23SegB ((hlink r' bx' t' hr' hpos hbx' ht').subset hyo) with e | e
    · subst e
      simp only [half0_eq, Event.bump?, Option.some.injEq] at hb
      subst hb
      have := (c114_inj hc).2
      omega
    · subst e
      simp [half1_eq, Event.bump?] at hb

/-- CANDIDATE (round 90E). **The round-`k+1` order of the CTA 0 `T.sync_threads` barrier**: in every
run from the int32 range, given `K23LinkB` for its trace, a return of thread `tx` of CTA 0 of rank
`r` from its `(k+1)`-th `T.sync_threads` (half `2k+1`) comes after at least `k+1` arrivals of every
thread of that CTA. As `genK23_order70F`, on the CTA 0 entries of the trace
(`genK23_cta0_rosters_range_closed`), whose held waits on `c114 r 0` are the run's because no other
entry bumps it (`genK23I2_phase0`), with `k23_noLag`. -/
theorem genK23I2_order0 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace) {r tx k : Nat} (hr : r < N) {pre post : Trace}
    (tr : f.trace = pre ++ (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 (2 * k + 1)) :: post) :
    ∀ t, t < 128 → k + 1 ≤ Trace.arrivals pre (genAgent r 0 t) (c114 r 0) := by
  obtain ⟨L, hL, -, len, -, memL, -⟩ := k23_roster114 hro hr (by omega : 0 < N + 1)
  have hown := genK23I2_phase0 plan env σ₀ hN hS hP hNE hR run hlink r
  have disc := genK23_cta0_rosters_range_closed plan env σ₀ hN hS hP hNE hro hR run
  have hheld : ∀ pre' a cmp n m post', f.trace.filter (fun y => cta0Agent y.1) =
      pre' ++ (a, .wait (c114 r 0) cmp n m) :: post' →
      cmp.holds (Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount pre' (c114 r 0)) n := by
    intro pre' a cmp n m post' e
    obtain ⟨pre0, post0, e0, hf⟩ := k23_filter_split e
    have held := Run.waits_held run e0 (by intro p h; simp [c114, SyncCut.phaseObject] at h)
    rw [← hf, k23_value_filter]
    · exact held
    · intro y hy hc b hb hcb
      have hyt : y ∈ f.trace := by rw [e0]; exact List.mem_append_left _ hy
      obtain ⟨t, -, rfl⟩ := hown y hyt b hb hcb
      simp [genAgent, cta0Agent] at hc
  have trX : f.trace.filter (fun y => cta0Agent y.1) = pre.filter (fun y => cta0Agent y.1) ++
      (genAgent r 0 tx, .wait (c114 r 0) .ge ((k + 1) * 128) (.atomic .cta .acquire)) ::
        post.filter (fun y => cta0Agent y.1) := by
    rw [tr, List.filter_append, List.filter_cons_of_pos (by rfl), k23I2_halfOdd]
  obtain ⟨-, -, -, hn⟩ := (disc _ _ _ trX _ (c114_barrier r 0)).2 .ge _ _ L rfl hL
  simp only at hn
  rw [len] at hn
  intro t ht
  have lag := k23_noLag disc hheld (c114_barrier r 0) hL _ _ .ge _ _ _ trX (genAgent r 0 t) (memL t ht)
  have hsub : Trace.arrivals (pre.filter fun y => cta0Agent y.1) (genAgent r 0 t) (c114 r 0) ≤
      Trace.arrivals pre (genAgent r 0 t) (c114 r 0) :=
    List.filter_sublist.countP_le
  omega

/-- The trace up to history position `n`. -/
abbrev k23I2T (h : History) (n : Nat) : Trace := (h.take n).filterMap Occurrence.event?

theorem k23I2T_sub (h : History) (n : Nat) : ∀ y ∈ k23I2T h n, y ∈ h.filterMap Occurrence.event? :=
  fun _ hy => ((List.take_prefix n h).filterMap _).subset hy

/-- On the run's trace, the exact arrival event and the counter projection count the same
entries of the CTA 0 phase object. -/
theorem genK23I2_arr_eq (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) {σ : DistState} (hR : K23Range N E A B σ) {sched : Schedule}
    {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace) (r : Nat) (n : Nat) (a : Agent) :
    (k23I2T f.history n).countP (fun ae => decide (ae.1 = a ∧
        ae.2.bump? = some ⟨c114 r 0, .add, 1, .atomic .cta .release⟩)) =
      Trace.arrivals (k23I2T f.history n) a (c114 r 0) := by
  unfold Trace.arrivals
  refine List.countP_congr (fun y hy => ?_)
  simp only [decide_eq_true_eq]
  constructor
  · rintro ⟨h1, h2⟩; exact ⟨h1, by rw [h2]; rfl⟩
  · rintro ⟨h1, h2⟩
    obtain ⟨b, hb, hbc⟩ := Option.map_eq_some_iff.1 h2
    obtain ⟨t, -, rfl⟩ := genK23I2_phase0 plan env σ₀ hN hS hP hNE hR run hlink r y
      (k23I2T_sub _ _ y hy) b hb hbc
    exact ⟨h1, by rw [half0_eq]; rfl⟩

/-- CANDIDATE (round 90E, E2 and E3). **The CTA 0 `T.sync_threads` barrier orders a CTA on the
history**: in every run from the int32 range, given `K23LinkB` for its trace, if `ia` is the
`(k+1)`-th arrival of thread `t` (`k` earlier arrivals) and `jr` a round-`k+1` return (half
`2k+1`) of thread `tx` of CTA 0 of rank `r`, then every occurrence `i < ia` of thread `t` happens
before every occurrence `j > jr` of thread `tx` (`HB` at every cell `p`): program order to `ia`,
the `RoundEdge` of `c114 r 0` from `ia` to `jr` (with `ia < jr` proved), program order from `jr`.
Patched `74` is `k = 0` (E2), `DD:87` is `k = 1` (E3), patched `107` is `k = 2`. -/
theorem genK23I2_hb0 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace) {r t tx k : Nat} (hr : r < N) (ht : t < 128) (htx : tx < 128)
    {ia jr i j : Nat}
    (hia : (f.history[ia]? >>= Occurrence.event?) = some (genAgent r 0 t, SyncCut.half ⟨r, [0]⟩ 128 0))
    (hk : Trace.arrivals (k23I2T f.history ia) (genAgent r 0 t) (c114 r 0) = k)
    (hjr : (f.history[jr]? >>= Occurrence.event?) =
      some (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 (2 * k + 1)))
    (hi : (f.history[i]? >>= Occurrence.program?) = some (genAgent r 0 t)) (hii : i < ia)
    (hj : (f.history[j]? >>= Occurrence.program?) = some (genAgent r 0 tx)) (hjj : jr < j) (p : Addr) :
    HB (genK23Launch plan env σ₀ N E C A T) f.history p i j := by
  obtain ⟨L, hL, nd, len, init, memL, inL⟩ := k23_roster114 hro hr (by omega : 0 < N + 1)
  have hown := genK23I2_phase0 plan env σ₀ hN hS hP hNE hR run hlink r
  have heq := genK23I2_arr_eq plan env σ₀ hN hS hP hNE hR run hlink r
  obtain ⟨oa, hoa, hea, hpa⟩ := genK23_prog_of_event plan env σ₀ run
    (by intro t' e; rw [half0_eq] at e; cases e) hia
  obtain ⟨ob, hob, heb, hpb⟩ := genK23_prog_of_event plan env σ₀ run
    (by intro t' e; rw [k23I2_halfOdd] at e; cases e) hjr
  obtain ⟨oi, hoi, hpi⟩ := Option.bind_eq_some_iff.1 hi
  obtain ⟨oj, hoj, hpj⟩ := Option.bind_eq_some_iff.1 hj
  have trB := trace_split_at hob
  rw [heb] at trB
  simp only [Option.toList_some, List.singleton_append] at trB
  have ord := genK23I2_order0 plan env σ₀ hN hS hP hNE hro hR run hlink hr trB
  have hlt : ia < jr := by
    by_contra hge
    have hpre : k23I2T f.history jr <+: k23I2T f.history ia :=
      (List.take_prefix_take_left (by omega)).filterMap _
    have h1 := hpre.sublist.countP_le (p :=
      fun x : Agent × Event => decide (x.1 = genAgent r 0 t ∧ x.2.bump?.map Bump.counter = some (c114 r 0)))
    have h2 := ord t ht
    simp only [k23I2T, Trace.arrivals] at hk h1 h2
    omega
  have re : RoundEdge (genK23Launch plan env σ₀ N E C A T) f.history p ia jr := by
    refine ⟨c114 r 0, genAgent r 0 t, genAgent r 0 tx, .atomic .cta .release, .atomic .cta .acquire, L, k + 1,
      by simp [c114, SyncCut.phaseObject], hL, nd, memL t ht, memL tx htx, init, by omega, hlt,
      by rw [hia, half0_eq], by rw [hjr, k23I2_halfOdd, len], ?_, ⟨?_, ?_⟩, ?_⟩
    · intro x hx ae hae bump hbump hbc
      have hxh : x ∈ f.history := List.mem_of_mem_take hx
      have hae' : ae ∈ f.trace := List.mem_filterMap.2 ⟨x, hxh, hae⟩
      obtain ⟨t', ht', rfl⟩ := hown ae hae' bump hbump hbc
      exact ⟨memL t' ht', half0_eq r 0⟩
    · beta_reduce
      rw [take_succ_filterMap hoa, hea]
      simp only [Option.toList_some, List.countP_append]
      have h0 := heq ia (genAgent r 0 t)
      simp only [k23I2T] at h0
      rw [h0, hk]
      simp [half0_eq, Event.bump?]
    · intro who hwho
      beta_reduce
      obtain ⟨t', ht', rfl⟩ := inL who hwho
      have h0 := heq jr (genAgent r 0 t')
      simp only [k23I2T] at h0
      rw [h0]
      exact ord t' ht'
    · simp [Mode.Pairs, Scope.covers, genAgent, Agent.cta?, MemOrder.releases, MemOrder.acquires]
  have e1 : DirectHB (genK23Launch plan env σ₀ N E C A T) f.history p i ia :=
    ⟨oi, oa, hoi, hoa, hii, .inl ⟨_, hpi, hpa⟩⟩
  have e2 : DirectHB (genK23Launch plan env σ₀ N E C A T) f.history p ia jr :=
    ⟨oa, ob, hoa, hob, hlt, .inr (.inl re)⟩
  have e3 : DirectHB (genK23Launch plan env σ₀ N E C A T) f.history p jr j :=
    ⟨ob, oj, hob, hoj, hjj, .inl ⟨_, hpb, hpj⟩⟩
  exact ((Relation.TransGen.single e1).tail e2).tail e3

end VeriTile.Bench.DeepEP.GeneratedK23
