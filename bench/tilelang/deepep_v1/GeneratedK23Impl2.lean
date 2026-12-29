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

/-! ## The acquire fold: the `DD:70` word release and the patched `73` acquire load -/

/-- CANDIDATE (round 90E). **Every write of a global `barrier_signal` cell in a run is an atomic
update**, in every run from the int32 range, given `K23LinkB` for its trace: segments write no
such cell (89C's `genK23_segQB`), the CTA 0 events are those of `k23Own5` (`genK23_cta0_link5`),
whose only such writes are the word releases of `DD:70` and `DD:99`, the CTAs `bx ≥ 1` emit only
their `DD:114` halves (`K23LinkB`), and no transfer is delivered (`genK23_noDelivered`). -/
theorem genK23I2_bsWrite (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) {σ : DistState} (hR : K23Range N E A B σ) {sched : Schedule}
    {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace) :
    ∀ x ∈ f.history, ∀ (q : Addr) (kd : AccessKind) (m : Dist.Mode), x.access q kd m →
      kd.writes = Bool.true → q.region = ⟨"barrier_signal"⟩ → (∃ d, q.space = .global d) →
      kd = .update ∧ ∃ s o, m = .atomic s o := by
  intro x hx q kd m hacc hw hreg ⟨d, hd⟩
  have hoc := (run_reach run).2 x hx
  cases x with
  | segment a rd wr =>
    obtain ⟨pc, m0, m', hpc, -, -, hwr⟩ := hoc
    have hq : q ∈ wr := by
      cases kd <;> cases m <;> simp_all [Occurrence.access, AccessKind.writes]
    rw [hwr] at hq
    rcases genK23_segQB plan env σ₀ hN a pc hpc m0 q hq with h | h
    · exact absurd hd (h d)
    · exact absurd hreg h
  | delivered a t v => exact absurd rfl (genK23_noDelivered plan env σ₀ hN run _ hx a t v)
  | issued a e =>
    have hy : (e.actor, e.event) ∈ f.trace := List.mem_filterMap.2 ⟨_, hx, rfl⟩
    obtain ⟨r', bx', t', hr', hbx', ht', hy1⟩ := genK23_trace_agent plan env σ₀ hN run _ hy
    have hyo : (e.actor, e.event) ∈ ownOf (genAgent r' bx' t') f.trace :=
      List.mem_filter.2 ⟨hy, decide_eq_true hy1⟩
    have hacc' : (kd, q, m) ∈ e.event.accesses := hacc
    rcases Nat.eq_zero_or_pos bx' with h0 | hpos
    · subst h0
      have hl := genK23_cta0_link5 plan env σ₀ hS hP hr' ht' hNE
        (genK23_hG_range_closed plan env σ₀ hN hS hP hNE hR r' t' hr' ht') run
      exact k23I2_shape_bs (k23I2_own5_shape (hl.subset hyo)).2 hacc' hw hreg
    · rcases mem_k23SegB ((hlink r' bx' t' hr' hpos hbx' ht').subset hyo) with e' | e'
      · simp only [Prod.mk.injEq] at e'
        rw [e'.2, half0_eq] at hacc'
        simp [Event.accesses, Bump.accesses, c114, SyncCut.phaseObject] at hacc'
      · simp only [Prod.mk.injEq] at e'
        rw [e'.2, half1_eq] at hacc'
        simp [Event.accesses, c114, SyncCut.phaseObject] at hacc'

/-- The `DD:70` word release of thread `r` of CTA 0 of rank `s` is a release of the word
`barrier_signal[s]` on rank `r`. -/
theorem k23I2_rel_word (N s r : Nat) :
    BlocksCut.wordRelease (view s "barrier_signal" [N]).base 1 s r =
      .bump ⟨.word ⟨.global r, ⟨"barrier_signal"⟩, s⟩, .add, 1, .atomic .sys .release⟩ := by
  simp [BlocksCut.wordRelease, BlocksCut.wordOn, view]

/-- CANDIDATE (round 90E, plan §6). **The release–acquire edge of the acquire fold**: in every run
from the int32 range, given `K23LinkB`, the `DD:70` (or `DD:99`) word release of thread `r` of
CTA 0 of rank `s` at `ia` is directly before (`DirectHB`, at every cell) the patched `73` (or
`106`) acquire load of `barrier_signal[s]` by thread `s` of CTA 0 of rank `r` at any later `j`:
the load reads from the release sequence headed at `ia` (`ReadsFrom`: every write of the word in
between is an atomic update, `genK23I2_bsWrite`), and the two sides pair at `sys` scope
(`SyncEdge`). -/
theorem genK23I2_sync70 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) {σ : DistState} (hR : K23Range N E A B σ) {sched : Schedule}
    {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace) {s r ia j : Nat} (hlt : ia < j)
    (hia : (f.history[ia]? >>= Occurrence.event?) =
      some (genAgent s 0 r, BlocksCut.wordRelease (view s "barrier_signal" [N]).base 1 s r))
    (hj : (f.history[j]? >>= Occurrence.event?) = some (genAgent r 0 s, ld72Ev r s)) (p : Addr) :
    DirectHB (genK23Launch plan env σ₀ N E C A T) f.history p ia j := by
  obtain ⟨x, hx, hxe⟩ := Option.bind_eq_some_iff.1 hia
  obtain ⟨y, hy, hye⟩ := Option.bind_eq_some_iff.1 hj
  refine ⟨x, y, hx, hy, hlt, .inr (.inr (.inr (.inl ⟨_, _, .word ⟨.global r, ⟨"barrier_signal"⟩, s⟩,
    .atomic .sys .release, hxe, hye, by rw [k23I2_rel_word]; rfl, ⟨hlt, ?_, by simp [Counter.IsBarrier]⟩, ?_⟩)))⟩
  · intro k z _ _ hz kd m hacc hw
    exact genK23I2_bsWrite plan env σ₀ hN hS hP hNE hR run hlink z (List.mem_of_getElem? hz) _ kd m hacc hw
      rfl ⟨r, rfl⟩
  · refine ⟨.word ⟨.global r, ⟨"barrier_signal"⟩, s⟩, .atomic .sys .release, .atomic .sys .acquire,
      by rw [k23I2_rel_word]; rfl, by simp [ld72Ev, Event.acquireOf?, AccessKind.reads], ?_⟩
    simp [Mode.Pairs, Scope.covers, MemOrder.releases, MemOrder.acquires]

/-! ## E1 and the fold, put together -/

theorem k23I2_pos_of_mem {h : History} {n : Nat} {y : Agent × Event} (hy : y ∈ k23I2T h n) :
    ∃ a, a < n ∧ (h[a]? >>= Occurrence.event?) = some y := by
  obtain ⟨o, ho, hoy⟩ := List.mem_filterMap.1 hy
  obtain ⟨a, ha, rfl⟩ := List.getElem_of_mem ho
  have ha' : a < n := by simp at ha; omega
  refine ⟨a, ha', ?_⟩
  have e1 : h[a]? = some ((h.take n)[a]) := by
    rw [← List.getElem?_eq_getElem ha, List.getElem?_take]; simp [ha']
  rw [e1]; exact hoy

theorem k23I2_own_snoc {h : History} {n : Nat} {g : Agent} {e : Event}
    (hn : (h[n]? >>= Occurrence.event?) = some (g, e)) :
    ownOf g (k23I2T h (n + 1)) = ownOf g (k23I2T h n) ++ [(g, e)] := by
  obtain ⟨o, ho, hoe⟩ := Option.bind_eq_some_iff.1 hn
  simp only [k23I2T]
  rw [take_succ_filterMap ho, hoe]
  simp [ownOf, List.filter_append]

theorem k23I2T_full (h : History) (n : Nat) : k23I2T h n <+: h.filterMap Occurrence.event? :=
  (List.take_prefix n h).filterMap _

/-- **Two own entries in the order of a split own trace.** If the own trace of `g` is a prefix of
`A ++ x :: B` with `x ∉ A`, an occurrence of an own entry `y ∉ x :: B` comes before every
occurrence of `x`. -/
theorem k23I2_order_split {h : History} {g : Agent} {A B : Trace} {ex ey : Event}
    (hK : ownOf g (h.filterMap Occurrence.event?) <+: A ++ (g, ex) :: B) (hx : (g, ex) ∉ A)
    (hy : (g, ey) ∉ (g, ex) :: B) {a b : Nat} (ha : (h[a]? >>= Occurrence.event?) = some (g, ey))
    (hb : (h[b]? >>= Occurrence.event?) = some (g, ex)) : a < b := by
  by_contra hba
  have hpa : ownOf g (k23I2T h a) ++ [(g, ey)] <+: A ++ (g, ex) :: B := by
    rw [← k23I2_own_snoc ha]; exact ((k23I2T_full h (a + 1)).filter _).trans hK
  have hpb : ownOf g (k23I2T h b) ++ [(g, ex)] <+: A ++ (g, ex) :: B := by
    rw [← k23I2_own_snoc hb]; exact ((k23I2T_full h (b + 1)).filter _).trans hK
  have hlenb : A.length ≤ (ownOf g (k23I2T h b)).length := by
    by_contra hl
    have hAp : ownOf g (k23I2T h b) ++ [(g, ex)] <+: A :=
      List.prefix_of_prefix_length_le hpb (List.prefix_append A _) (by simp; omega)
    exact hx (hAp.subset (by simp))
  have hlena : (ownOf g (k23I2T h a)).length < A.length := by
    by_contra hl
    have hA : A <+: ownOf g (k23I2T h a) :=
      List.prefix_of_prefix_length_le (List.prefix_append A _) ((List.prefix_append _ _).trans hpa) (by omega)
    obtain ⟨w, hw⟩ := hA
    rw [← hw, List.append_assoc] at hpa
    exact hy (((List.prefix_append_right_inj A).1 hpa).subset (by simp))
  have hmono : (ownOf g (k23I2T h b)).length ≤ (ownOf g (k23I2T h a)).length :=
    (((List.take_prefix_take_left (by omega)).filterMap _).filter _).length_le
  omega

theorem k23I2_own5_split74 {N E r s : Nat} (hs : s < N) :
    k23Own5 N E r s = (k23Own N r s (k23Mid N E r s) ++ [(genAgent r 0 s, ld72Ev r s)]) ++
      (genAgent r 0 s, SyncCut.half ⟨r, [0]⟩ 128 0) ::
        ((genAgent r 0 s, SyncCut.half ⟨r, [0]⟩ 128 1) :: (k23Seg87 r s ++ k23Seg99 N r s)) := by
  simp [k23Own5, k23Own4, k23Own3, k23Sync3, hs]

theorem k23I2_own5_splitRel {N E s r : Nat} (hr : r < N) :
    k23Own5 N E s r = ([(genAgent s 0 r, BlocksCut.half Bool.false 0 (128 * N) 0),
        (genAgent s 0 r, BlocksCut.half Bool.false 0 (128 * N) 1)] ++
        ((genAgent s 0 r, .access .store ⟨.global r, ⟨"per_rank_buffer"⟩, s * N + r⟩ .plain) ::
          (List.range (E / N)).map (st68Tr N E s r))) ++
      (genAgent s 0 r, BlocksCut.wordRelease (view s "barrier_signal" [N]).base 1 s r) ::
        (k23IArr N s r :: k23IRet1 N s r :: (k23Sync3 N s r ++ k23Seg87 s r ++ k23Seg99 N s r)) := by
  rw [k23I_own5_eq]; simp [k23Mid, hr]

/-- CANDIDATE (round 90E, plan §5 E1 and §6, with E2). **The acquire fold of `.barrier1Wait`**: in
every run from the int32 range, given `K23LinkB` for its trace and `N ≤ 128` (every rank has a
thread of CTA 0), every plain store of thread `r` of CTA 0 of rank `s` (its `DD:66` and `DD:68`
stores; the `DD:66` store is the hand's `.sendCount r` of rank `s`) happens before (`HB`, at every
cell) every occurrence of every thread `tx` of CTA 0 of rank `r` after its patched `74` return.
The hand model gets this order from one CTA acquire wait; here it is: program order to the
thread's `DD:70` word release (E1); `genK23I2_sync70` to the patched `73` acquire load of
`barrier_signal[s]` by thread `s` of rank `r`; program order to that thread's patched `74`
arrival; `genK23I2_hb0` (E2). The positions are found from the run: the `DD:70` order
`genK23_order70F`, the patched `74` order `genK23I2_order0`, and the own traces `k23Own5`. -/
theorem genK23I2_fold74 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace) (h128 : N ≤ 128) {s r tx : Nat} (hs : s < N) (hr : r < N)
    (htx : tx < 128) {i jr j : Nat} {q : Addr}
    (hi : (f.history[i]? >>= Occurrence.event?) = some (genAgent s 0 r, .access .store q .plain))
    (hjr : (f.history[jr]? >>= Occurrence.event?) = some (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 1))
    (hj : (f.history[j]? >>= Occurrence.program?) = some (genAgent r 0 tx)) (hjj : jr < j) (p : Addr) :
    HB (genK23Launch plan env σ₀ N E C A T) f.history p i j := by
  classical
  have hN0 : 0 < N := hS.1
  have hs128 : s < 128 := by omega
  have hr128 : r < 128 := by omega
  have hown := genK23I2_phase0 plan env σ₀ hN hS hP hNE hR run hlink r
  have hlinkRS := genK23_cta0_link5 plan env σ₀ hS hP hr hs128 hNE
    (genK23_hG_range_closed plan env σ₀ hN hS hP hNE hR r s hr hs128) run
  have hlinkSR := genK23_cta0_link5 plan env σ₀ hS hP hs hr128 hNE
    (genK23_hG_range_closed plan env σ₀ hN hS hP hNE hR s r hs hr128) run
  -- the patched `74` order at `jr`
  obtain ⟨ob, hob, heb, -⟩ := genK23_prog_of_event plan env σ₀ run
    (by intro t' e; rw [show SyncCut.half ⟨r, [0]⟩ 128 1 = SyncCut.half ⟨r, [0]⟩ 128 (2 * 0 + 1) from rfl,
      k23I2_halfOdd] at e; cases e) hjr
  have trB := trace_split_at hob
  rw [heb] at trB
  simp only [Option.toList_some, List.singleton_append] at trB
  have ord := genK23I2_order0 plan env σ₀ hN hS hP hNE hro hR run hlink hr (k := 0) trB s hs128
  -- the first patched `74` arrival `m` of thread `s` of rank `r`
  have hex : ∃ a : Nat, (f.history[a]? >>= Occurrence.event?) =
      some (genAgent r 0 s, SyncCut.half ⟨r, [0]⟩ 128 0) := by
    obtain ⟨y, hy, hyc⟩ := List.countP_pos_iff.1 (show 0 < _ from ord)
    simp only [decide_eq_true_eq] at hyc
    obtain ⟨b, hb, hbc⟩ := Option.map_eq_some_iff.1 hyc.2
    obtain ⟨t', -, rfl⟩ := hown y (k23I2T_sub _ _ y hy) b hb hbc
    obtain ⟨-, -, rfl⟩ := genAgent_inj hyc.1
    obtain ⟨a, -, ha⟩ := k23I2_pos_of_mem hy
    exact ⟨a, ha⟩
  obtain ⟨m, hm, hmin⟩ : ∃ m : Nat, (f.history[m]? >>= Occurrence.event?) =
      some (genAgent r 0 s, SyncCut.half ⟨r, [0]⟩ 128 0) ∧ ∀ n < m,
        (f.history[n]? >>= Occurrence.event?) ≠ some (genAgent r 0 s, SyncCut.half ⟨r, [0]⟩ 128 0) :=
    ⟨Nat.find hex, Nat.find_spec hex, fun n hn => Nat.find_min hex hn⟩
  have hnot : (genAgent r 0 s, SyncCut.half ⟨r, [0]⟩ 128 0) ∉ k23I2T f.history m := fun h => by
    obtain ⟨a, ha, he⟩ := k23I2_pos_of_mem h; exact hmin a ha he
  have hk0 : Trace.arrivals (k23I2T f.history m) (genAgent r 0 s) (c114 r 0) = 0 := by
    unfold Trace.arrivals
    rw [List.countP_eq_zero]
    intro y hy hyc
    simp only [decide_eq_true_eq] at hyc
    obtain ⟨b, hb, hbc⟩ := Option.map_eq_some_iff.1 hyc.2
    obtain ⟨t', -, rfl⟩ := hown y (k23I2T_sub _ _ y hy) b hb hbc
    obtain ⟨-, -, rfl⟩ := genAgent_inj hyc.1
    exact hnot hy
  -- the own trace of thread `s` of rank `r` before `m` holds its `DD:70` return and patched `73` load
  have hsplit := k23I2_own5_split74 (E := E) (r := r) hs
  have hA : k23Own N r s (k23Mid N E r s) ++ [(genAgent r 0 s, ld72Ev r s)] <+:
      ownOf (genAgent r 0 s) (k23I2T f.history m) := by
    have hl : ownOf (genAgent r 0 s) (k23I2T f.history (m + 1)) <+: k23Own5 N E r s :=
      ((k23I2T_full _ _).filter _).trans hlinkRS
    rw [hsplit] at hl
    have hxA : (genAgent r 0 s, SyncCut.half ⟨r, [0]⟩ 128 0) ∉
        k23Own N r s (k23Mid N E r s) ++ [(genAgent r 0 s, ld72Ev r s)] := by
      simp [k23Own, k23Mid, hs, st68Tr, SyncCut.half, BlocksCut.half, BlocksCut.wordRelease, ld72Ev, BlocksCut.counter, SyncCut.phaseObject, BlocksCut.arrivalMode]
    have h1 := k23I_prefix_ge hl (by rw [k23I2_own_snoc hm]; simp) hxA
    rw [k23I2_own_snoc hm, List.prefix_concat_iff] at h1
    rcases h1 with h1 | h1
    · exact absurd (h1 ▸ List.mem_concat_self ..) hxA
    · exact h1
  have hld : (genAgent r 0 s, ld72Ev r s) ∈ k23I2T f.history m :=
    (List.mem_filter.1 (hA.subset (by simp))).1
  have hret : k23IRet1 N r s ∈ k23I2T f.history m :=
    (List.mem_filter.1 (hA.subset (by simp [k23Own, k23IRet1]))).1
  obtain ⟨j', hj'm, hj'⟩ := k23I2_pos_of_mem hld
  obtain ⟨jret, -, hjret⟩ := k23I2_pos_of_mem hret
  have hretld : jret < j' := by
    have hK : ownOf (genAgent r 0 s) (f.history.filterMap Occurrence.event?) <+:
        k23Own N r s (k23Mid N E r s) ++ (genAgent r 0 s, ld72Ev r s) ::
          ((genAgent r 0 s, SyncCut.half ⟨r, [0]⟩ 128 0) ::
            (genAgent r 0 s, SyncCut.half ⟨r, [0]⟩ 128 1) :: (k23Seg87 r s ++ k23Seg99 N r s)) := by
      have := hlinkRS; rw [hsplit] at this; simpa using this
    refine k23I2_order_split hK ?_ ?_ hjret hj'
    · simp [k23Own, k23Mid, hs, st68Tr, BlocksCut.half, BlocksCut.wordRelease, ld72Ev, BlocksCut.counter, SyncCut.phaseObject, BlocksCut.arrivalMode]
    · simp [k23Seg87, k23Seg99, hs, BlocksCut.half, SyncCut.half, ld72Ev, BlocksCut.wordRelease,
        BlocksCut.counter, SyncCut.phaseObject]
      omega
  -- the `DD:70` order at `jret`: the word release of thread `r` of rank `s` comes before it
  obtain ⟨oc, hoc, hec⟩ := Option.bind_eq_some_iff.1 hjret
  have trC := trace_split_at hoc
  rw [hec] at trC
  simp only [Option.toList_some, List.singleton_append] at trC
  have hmid := genK23_order70F plan env σ₀ hN hS hP hNE hro hR run hr trC s r hs hr128
    (genAgent s 0 r, BlocksCut.wordRelease (view s "barrier_signal" [N]).base 1 s r)
    (by simp [k23Mid, hr])
  obtain ⟨ia, hiaj, hia⟩ := k23I2_pos_of_mem hmid
  -- the store comes before the release, in the own trace of thread `r` of rank `s`
  have hiia : i < ia := by
    have hK := hlinkSR
    rw [k23I2_own5_splitRel hr] at hK
    refine k23I2_order_split hK ?_ ?_ hi hia
    · simp [st68Tr, BlocksCut.half, BlocksCut.wordRelease, BlocksCut.counter, SyncCut.phaseObject, BlocksCut.arrivalMode]
    · simp [k23IArr, k23IRet1, k23Sync3, k23Seg87, k23Seg99, hr, BlocksCut.half, SyncCut.half, ld72Ev,
        BlocksCut.wordRelease]
  -- the chain
  obtain ⟨oi, hoi, hei, hpi⟩ := genK23_prog_of_event plan env σ₀ run (by intro t' e; cases e) hi
  obtain ⟨oa, hoa, hea, hpa⟩ := genK23_prog_of_event plan env σ₀ run
    (by intro t' e; rw [k23I2_rel_word] at e; cases e) hia
  obtain ⟨-, -, -, hpj'⟩ := genK23_prog_of_event plan env σ₀ run (by intro t' e; cases e) hj'
  have e1 : DirectHB (genK23Launch plan env σ₀ N E C A T) f.history p i ia :=
    ⟨oi, oa, hoi, hoa, hiia, .inl ⟨_, hpi, hpa⟩⟩
  have e2 := genK23I2_sync70 plan env σ₀ hN hS hP hNE hR run hlink (by omega) hia hj' p
  have e3 := genK23I2_hb0 plan env σ₀ hN hS hP hNE hro hR run hlink hr hs128 htx (k := 0) hm hk0 hjr
    (by obtain ⟨o, ho, -, hp⟩ := genK23_prog_of_event plan env σ₀ run (by intro t' e; cases e) hj'
        rw [ho]; exact hp) hj'm hj hjj p
  exact Relation.TransGen.head e1 (Relation.TransGen.head e2 e3)

/-- CANDIDATE (round 90E, plan §5 E2). **Patched `74`**: `genK23I2_hb0` at `k = 0`. Every
occurrence of thread `t` before its first `T.sync_threads` arrival (after its patched `73` acquire
load, for `t < N`) happens before every occurrence of thread `tx` after its patched `74` return;
the `DD:74` read of thread `r` is such an occurrence of `tx = r`. -/
theorem genK23I2_hb74 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace) {r t tx : Nat} (hr : r < N) (ht : t < 128) (htx : tx < 128)
    {ia jr i j : Nat}
    (hia : (f.history[ia]? >>= Occurrence.event?) = some (genAgent r 0 t, SyncCut.half ⟨r, [0]⟩ 128 0))
    (hk : Trace.arrivals (k23I2T f.history ia) (genAgent r 0 t) (c114 r 0) = 0)
    (hjr : (f.history[jr]? >>= Occurrence.event?) = some (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 1))
    (hi : (f.history[i]? >>= Occurrence.program?) = some (genAgent r 0 t)) (hii : i < ia)
    (hj : (f.history[j]? >>= Occurrence.program?) = some (genAgent r 0 tx)) (hjj : jr < j) (p : Addr) :
    HB (genK23Launch plan env σ₀ N E C A T) f.history p i j :=
  genK23I2_hb0 plan env σ₀ hN hS hP hNE hro hR run hlink hr ht htx (k := 0) hia hk hjr hi hii hj hjj p

/-- CANDIDATE (round 90E, plan §5 E3). **`DD:87`**: `genK23I2_hb0` at `k = 1`. Every occurrence of
thread `t` before its second `T.sync_threads` arrival (so its `DD:73`–`DD:86` segment, with the
in-place `DD:75` prefix writes of `t = r`) happens before every occurrence of thread `tx` after its
`DD:87` return (so its `DD:91` copy segment). -/
theorem genK23I2_hb87 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace) {r t tx : Nat} (hr : r < N) (ht : t < 128) (htx : tx < 128)
    {ia jr i j : Nat}
    (hia : (f.history[ia]? >>= Occurrence.event?) = some (genAgent r 0 t, SyncCut.half ⟨r, [0]⟩ 128 0))
    (hk : Trace.arrivals (k23I2T f.history ia) (genAgent r 0 t) (c114 r 0) = 1)
    (hjr : (f.history[jr]? >>= Occurrence.event?) = some (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 3))
    (hi : (f.history[i]? >>= Occurrence.program?) = some (genAgent r 0 t)) (hii : i < ia)
    (hj : (f.history[j]? >>= Occurrence.program?) = some (genAgent r 0 tx)) (hjj : jr < j) (p : Addr) :
    HB (genK23Launch plan env σ₀ N E C A T) f.history p i j :=
  genK23I2_hb0 plan env σ₀ hN hS hP hNE hro hR run hlink hr ht htx (k := 1) hia hk hjr hi hii hj hjj p

/-- CANDIDATE (round 90E, plan §5 E4, same rank). **Patched `107`**: `genK23I2_hb0` at `k = 2`.
Every occurrence of thread `t` before its third `T.sync_threads` arrival (so its `DD:94`–`DD:97`
clears) happens before every occurrence of thread `tx` of the same CTA after its patched `107`
return. -/
theorem genK23I2_hb107 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace) {r t tx : Nat} (hr : r < N) (ht : t < 128) (htx : tx < 128)
    {ia jr i j : Nat}
    (hia : (f.history[ia]? >>= Occurrence.event?) = some (genAgent r 0 t, SyncCut.half ⟨r, [0]⟩ 128 0))
    (hk : Trace.arrivals (k23I2T f.history ia) (genAgent r 0 t) (c114 r 0) = 2)
    (hjr : (f.history[jr]? >>= Occurrence.event?) = some (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 5))
    (hi : (f.history[i]? >>= Occurrence.program?) = some (genAgent r 0 t)) (hii : i < ia)
    (hj : (f.history[j]? >>= Occurrence.program?) = some (genAgent r 0 tx)) (hjj : jr < j) (p : Addr) :
    HB (genK23Launch plan env σ₀ N E C A T) f.history p i j :=
  genK23I2_hb0 plan env σ₀ hN hS hP hNE hro hR run hlink hr ht htx (k := 2) hia hk hjr hi hii hj hjj p

#axiomsClean k23I2_own5_shape
#axiomsClean k23I2_shape_phase
#axiomsClean k23I2_shape_bs
#axiomsClean k23I2_halfOdd
#axiomsClean genK23I2_phase0
#axiomsClean genK23I2_order0
#axiomsClean k23I2T_sub
#axiomsClean genK23I2_arr_eq
#axiomsClean genK23I2_hb0
#axiomsClean genK23I2_bsWrite
#axiomsClean k23I2_rel_word
#axiomsClean genK23I2_sync70
#axiomsClean k23I2_pos_of_mem
#axiomsClean k23I2_own_snoc
#axiomsClean k23I2T_full
#axiomsClean k23I2_order_split
#axiomsClean k23I2_own5_split74
#axiomsClean k23I2_own5_splitRel
#axiomsClean genK23I2_fold74
#axiomsClean genK23I2_hb74
#axiomsClean genK23I2_hb87
#axiomsClean genK23I2_hb107
#print axioms genK23I2_hb0
#print axioms genK23I2_sync70
#print axioms genK23I2_fold74

end VeriTile.Bench.DeepEP.GeneratedK23
