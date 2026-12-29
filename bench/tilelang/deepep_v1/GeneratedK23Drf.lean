import bench.tilelang.deepep_v1.GeneratedK23Join

/-! # #2597 K23, round 90G: whole-history race freedom, the event pairs

UNSIGNED, CANDIDATE, NO CLAIM. Every declaration here is new, and every name starts with
`genK23DR`, `k23DR` or `K23DR`. No earlier statement, signed text, frozen definition, ledger value
or limits state changes. It imports 90M's `GeneratedK23Join` (89B's `GeneratedK23TailDrf6` under
it).

`DataRace` ranges over every pair of history positions. 89B's `genK23_noRace_segAll` covers the
pairs of two segments, under the named phase obligation `K23Ph0`. This module adds the pairs with
an event occurrence (`.issued`; no transfer is delivered, `genK23_noDelivered`).

**The accesses of an event.** `k23DR_own5_acc`: an event of `k23Own5 N E r t` accesses only
- a global `barrier_signal` cell, atomically at `sys` scope (the `DD:70`/`DD:99` word releases and
  the patched `73`/`106` acquire loads), or
- for `t < N`, by a plain store, the `DD:66` cell `per_rank_buffer[r * N + t]` of rank `t` or a
  `DD:68` cell `per_expert_buffer[r * (E / N) + v]` (`v < E / N`) of rank `t`.

The `T.sync_threads` and block-barrier halves access no memory. `genK23DR_evAcc` lifts this to
every event occurrence of a run: its owner and program agent are a CTA 0 thread (the CTAs
`bx ≥ 1` emit only their `DD:114` halves, `K23LinkB`).

**The pairs proved here.**
- `genK23DR_noRace_ev`: two event occurrences are no `DataRace` pair. Two `barrier_signal`
  accesses are `sys` atomics; a store cell determines its thread, so two stores of one cell are in
  program order.
- `genK23DR_noRace_bEv`: a segment of a CTA `bx ≥ 1` (`genK23_seg_footI`: local cells,
  `is_token_in_rank`, `channel_prefix_matrix`) touches no cell an event touches.

**What is left: `genK23DR_race_cta0Ev`.** Every `DataRace` pair of a run (under the premises of
`genK23_noRace_segAll`, with `K23LinkB` from `genK23J_linkB`) is a CTA 0 segment of rank `r`
against an event, at a global cell of rank `r` of `barrier_signal`, `per_rank_buffer` or
`per_expert_buffer`. `K23Ph0` does not exclude these: its footprint `K23PhFoot` allows loads of
`per_expert_buffer` and `barrier_signal` (`k23RO`) in every phase, while the `DD:68` stores write
`per_expert_buffer` and the `DD:70`/`DD:99` releases write `barrier_signal`. That case needs a
premise that is not named yet; see the round 90G hand-back on #2597. The `per_rank_buffer` case is
ordered by 89E's acquire fold (`genK23J_fold74`) when the segment comes after its thread's patched
`74` return; that theorem also takes `N ≤ 128`, which `K23Sizes` does not give.
-/

set_option linter.unusedSimpArgs false

namespace VeriTile.Bench.DeepEP.GeneratedK23
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.ReachWrap

/-! ## The accesses of an event -/

/-- Round 90G. **The accesses an event of CTA 0 thread `t` of rank `r` may perform**: a global
`barrier_signal` cell, atomically at `sys` scope; or, for `t < N`, a plain store of the `DD:66`
cell or a `DD:68` cell on rank `t`. -/
def K23DRAcc (N E r t : Nat) (k : AccessKind) (p : Addr) (m : Dist.Mode) : Prop :=
  (p.region = ⟨"barrier_signal"⟩ ∧ (∃ d, p.space = .global d) ∧ ∃ o, m = .atomic .sys o) ∨
  (k = .store ∧ m = .plain ∧ t < N ∧
    (p = ⟨.global t, ⟨"per_rank_buffer"⟩, r * N + t⟩ ∨
      ∃ v < E / N, p = ⟨.global t, ⟨"per_expert_buffer"⟩, r * (E / N) + v⟩))

theorem k23DR_bcHalf_acc (b : Bool) (key c k : Nat) : (BlocksCut.half b key c k).accesses = [] := by
  unfold BlocksCut.half; split <;> simp [Event.accesses, Bump.accesses, BlocksCut.counter]

theorem k23DR_scHalf_acc (c : Cta) (n k : Nat) : (SyncCut.half c n k).accesses = [] := by
  unfold SyncCut.half; split <;> simp [Event.accesses, Bump.accesses, SyncCut.phaseObject]

/-- Round 90G. **Every access of an event of `k23Own5 N E r t` is `K23DRAcc N E r t`.** -/
theorem k23DR_own5_acc {N E r t : Nat} {y : Agent × Event} (hy : y ∈ k23Own5 N E r t)
    {k : AccessKind} {p : Addr} {m : Dist.Mode} (hk : (k, p, m) ∈ y.2.accesses) :
    K23DRAcc N E r t k p m := by
  suffices H : ∀ y ∈ k23Own5 N E r t, ∀ k p m, (k, p, m) ∈ y.2.accesses → K23DRAcc N E r t k p m from
    H y hy k p m hk
  rw [k23I_own5_eq]
  unfold k23Mid k23Sync3 k23Seg87 k23Seg99 k23IArr k23IRet1
  by_cases h : t < N <;>
  simp only [h, ↓reduceIte, List.forall_mem_append, List.forall_mem_cons, List.forall_mem_map,
    List.mem_range, List.forall_mem_nil, k23DR_bcHalf_acc, k23DR_scHalf_acc, List.not_mem_nil,
    IsEmpty.forall_iff, implies_true, and_true, true_and] <;>
  and_intros <;>
  first
    | (intro k p m hk
       simp only [ld72Ev, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hk
       obtain ⟨rfl, rfl, rfl⟩ := hk
       exact .inl ⟨rfl, ⟨_, rfl⟩, _, rfl⟩)
    | (intro k p m hk
       rw [k23I2_rel_word] at hk
       simp only [Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hk
       obtain ⟨rfl, rfl, rfl⟩ := hk
       exact .inl ⟨rfl, ⟨_, rfl⟩, _, rfl⟩)
    | (intro k p m hk
       simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hk
       obtain ⟨rfl, rfl, rfl⟩ := hk
       exact .inr ⟨rfl, rfl, h, .inl rfl⟩)
    | (intro v hv k p m hk
       simp only [st68Tr, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hk
       obtain ⟨rfl, rfl, rfl⟩ := hk
       exact .inr ⟨rfl, rfl, h, .inr ⟨v, hv, rfl⟩⟩)

/-- CANDIDATE (round 90G). **Every access of an event occurrence of a run is an access of a CTA 0
thread's event** (`K23DRAcc`), in every run from the int32 range whose trace satisfies
`K23LinkB`: the occurrence is issued (`genK23_noDelivered`), its actor is a thread of the launch
(`genK23_trace_agent`) and its program agent (`genK23_issued_actor`); a CTA 0 thread's events are
those of `k23Own5` (`genK23_cta0_link5`), and a CTA `bx ≥ 1` thread emits only its `DD:114`
halves (`K23LinkB`), which access no memory. -/
theorem genK23DR_evAcc (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) {σ : DistState} (hR : K23Range N E A B σ) {sched : Schedule}
    {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace) {o : Occurrence} (ho : o ∈ f.history)
    (hseg : ∀ a rd wr, o ≠ .segment a rd wr) {p : Addr} {k : AccessKind} {m : Dist.Mode}
    (hacc : o.access p k m) :
    ∃ r t, r < N ∧ t < 128 ∧ o.owner = genAgent r 0 t ∧ o.program? = some (genAgent r 0 t) ∧
      K23DRAcc N E r t k p m := by
  cases o with
  | segment a rd wr => exact absurd rfl (hseg a rd wr)
  | delivered a t v => exact absurd rfl (genK23_noDelivered plan env σ₀ hN run _ ho a t v)
  | issued a e =>
    have hy : (e.actor, e.event) ∈ f.trace := List.mem_filterMap.2 ⟨_, ho, rfl⟩
    obtain ⟨r', bx', t', hr', hbx', ht', hy1⟩ := genK23_trace_agent plan env σ₀ hN run _ hy
    have hyo : (e.actor, e.event) ∈ ownOf (genAgent r' bx' t') f.trace :=
      List.mem_filter.2 ⟨hy, decide_eq_true hy1⟩
    have hacc' : (k, p, m) ∈ e.event.accesses := hacc
    have hact : e.actor = a := genK23_issued_actor plan env σ₀ run a e ho
    rcases Nat.eq_zero_or_pos bx' with h0 | hpos
    · subst h0
      have hl := genK23_cta0_link5 plan env σ₀ hS hP hr' ht' hNE
        (genK23_hG_range_closed plan env σ₀ hN hS hP hNE hR r' t' hr' ht') run
      refine ⟨r', t', hr', ht', hy1, ?_, k23DR_own5_acc (hl.subset hyo) hacc'⟩
      simp only [Occurrence.program?, ← hact]
      exact congrArg some hy1
    · exfalso
      rcases mem_k23SegB ((hlink r' bx' t' hr' hpos hbx' ht').subset hyo) with e' | e' <;>
      · simp only [Prod.mk.injEq] at e'
        rw [e'.2, k23DR_scHalf_acc] at hacc'
        simp at hacc'

/-! ## Two event occurrences -/

theorem k23DR_mul_add_inj {r r' q v v' : Nat} (hv : v < q) (hv' : v' < q)
    (h : r * q + v = r' * q + v') : r = r' := by
  have e1 := (k23I_divmod (a := r) hv).1
  have e2 := (k23I_divmod (a := r') hv').1
  rw [h] at e1
  omega

/-- Round 90G. **A store cell of `K23DRAcc` determines its thread**: two plain stores of
`K23DRAcc` to one cell are by the same rank and thread. -/
theorem k23DR_store_inj {N E r t r' t' : Nat} {p : Addr} (ht : t < N) (ht' : t' < N)
    (h : p = ⟨.global t, ⟨"per_rank_buffer"⟩, r * N + t⟩ ∨
      ∃ v < E / N, p = ⟨.global t, ⟨"per_expert_buffer"⟩, r * (E / N) + v⟩)
    (h' : p = ⟨.global t', ⟨"per_rank_buffer"⟩, r' * N + t'⟩ ∨
      ∃ v < E / N, p = ⟨.global t', ⟨"per_expert_buffer"⟩, r' * (E / N) + v⟩) :
    r = r' ∧ t = t' := by
  rcases h with rfl | ⟨v, hv, rfl⟩ <;> rcases h' with e | ⟨v', hv', e⟩
  · have e1 := congrArg Addr.offset e
    have e2 := congrArg Addr.space e
    simp only [Space.global.injEq] at e2
    subst e2
    exact ⟨k23DR_mul_add_inj ht ht e1, rfl⟩
  · have := congrArg (fun a : Addr => a.region.name) e
    simp at this
  · have := congrArg (fun a : Addr => a.region.name) e
    simp at this
  · have e1 := congrArg Addr.offset e
    have e2 := congrArg Addr.space e
    simp only [Space.global.injEq] at e2
    subst e2
    exact ⟨k23DR_mul_add_inj hv hv' e1, rfl⟩

/-- CANDIDATE (round 90G). **No two event occurrences of a run form a `DataRace` pair**, in every
run from the int32 range whose trace satisfies `K23LinkB`. Both accesses are `K23DRAcc`
(`genK23DR_evAcc`): two `barrier_signal` accesses are `sys`-scope atomics (`Mode.AtomicFor`); a
`barrier_signal` cell is no store cell; two stores of one cell are by one thread
(`k23DR_store_inj`), so program order orders them. -/
theorem genK23DR_noRace_ev (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) {σ : DistState} (hR : K23Range N E A B σ) {sched : Schedule}
    {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace) {i j : Nat} {x y : Occurrence} (hij : i < j)
    (hx : f.history[i]? = some x) (hy : f.history[j]? = some y)
    (hxs : ∀ a rd wr, x ≠ .segment a rd wr) (hys : ∀ a rd wr, y ≠ .segment a rd wr) :
    ¬ ∃ p k k' m m', x.access p k m ∧ y.access p k' m' ∧ (k.writes = Bool.true ∨ k'.writes = Bool.true) ∧
      ¬ Mode.AtomicFor x.owner y.owner m m' ∧ ¬ HB (genK23Launch plan env σ₀ N E C A T) f.history p i j := by
  rintro ⟨p, k, k', m, m', ha, hb, -, hat, hhb⟩
  obtain ⟨r, t, -, -, -, hpx, Ax⟩ :=
    genK23DR_evAcc plan env σ₀ hN hS hP hNE hR run hlink (List.mem_of_getElem? hx) hxs ha
  obtain ⟨r', t', -, -, -, hpy, Ay⟩ :=
    genK23DR_evAcc plan env σ₀ hN hS hP hNE hR run hlink (List.mem_of_getElem? hy) hys hb
  rcases Ax with ⟨hreg, -, o, rfl⟩ | ⟨-, -, ht, hpa⟩ <;> rcases Ay with ⟨hreg', -, o', rfl⟩ | ⟨-, -, ht', hpa'⟩
  · exact hat ⟨trivial, trivial⟩
  · rcases hpa' with rfl | ⟨v, -, rfl⟩ <;> simp at hreg
  · rcases hpa with rfl | ⟨v, -, rfl⟩ <;> simp at hreg'
  · obtain ⟨rfl, rfl⟩ := k23DR_store_inj ht ht' hpa hpa'
    exact hhb (.single ⟨x, y, hx, hy, hij, .inl ⟨_, hpx, hpy⟩⟩)

/-! ## A segment of a CTA `bx ≥ 1` against an event occurrence -/

/-- CANDIDATE (round 90G). **A segment of a CTA `bx ≥ 1` and an event occurrence touch no common
cell**, in every run from the int32 range whose trace satisfies `K23LinkB`: the segment touches
local cells, `is_token_in_rank` and `channel_prefix_matrix` (`genK23_seg_footI`), the event a
global cell of `barrier_signal`, `per_rank_buffer` or `per_expert_buffer` (`genK23DR_evAcc`). -/
theorem genK23DR_noRace_bEv (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) {σ : DistState} (hR : K23Range N E A B σ) {sched : Schedule}
    {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace) {r bx t : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1)
    (ht : t < 128) {n n' : Nat} {o o' : Occurrence} (hn : f.history[n]? = some o)
    (hs : isSegOf (genAgent r bx t) o = Bool.true) (hn' : f.history[n']? = some o')
    (hs' : ∀ a rd wr, o' ≠ .segment a rd wr) {p : Addr} {k k' : AccessKind} {m m' : Dist.Mode}
    (ha : o.access p k m) (hb : o'.access p k' m') : False := by
  obtain ⟨r', t', -, -, -, -, Ay⟩ :=
    genK23DR_evAcc plan env σ₀ hN hS hP hNE hR run hlink (List.mem_of_getElem? hn') hs' hb
  have hg : (∃ d, p.space = .global d) ∧ p.region ≠ ⟨"channel_prefix_matrix"⟩ ∧
      p.region ≠ ⟨"is_token_in_rank"⟩ := by
    rcases Ay with ⟨hreg, hd, -⟩ | ⟨-, -, -, rfl | ⟨v, -, rfl⟩⟩
    · exact ⟨hd, by simp [hreg], by simp [hreg]⟩
    · exact ⟨⟨_, rfl⟩, by simp, by simp⟩
    · exact ⟨⟨_, rfl⟩, by simp, by simp⟩
  obtain ⟨⟨d, hd⟩, hc, hi⟩ := hg
  have hloc : ¬ LocT r bx t p := fun h => by unfold LocT at h; rw [hd] at h; cases h
  have hrow : ∀ {d'}, ¬ RowW C r d' p := fun h => by
    unfold RowW at h; obtain ⟨_, _, e⟩ := h; exact hc (by rw [e]; rfl)
  have hfoot := genK23_seg_footI plan env σ₀ hN hS run hr h1 hbx ht hn hs ha
  cases hkw : k.writes
  · have h := hfoot.2 hkw
    unfold RFootI StartRi at h
    rcases h with (h | ⟨-, h⟩) | ⟨-, h⟩
    · exact hloc h
    · exact hi h
    · exact hrow h
  · have h := hfoot.1 hkw
    unfold WFoot StartW at h
    rcases h with (h | ⟨-, _, _, _, e⟩) | ⟨-, h⟩
    · exact hloc h
    · exact hc (by rw [e]; rfl)
    · exact hrow h

/-! ## What is left: a CTA 0 segment against an event occurrence -/

/-- CANDIDATE (round 90G). **Every `DataRace` pair of a run is a CTA 0 segment against an event
occurrence, at a global cell of the segment's rank in `barrier_signal`, `per_rank_buffer` or
`per_expert_buffer`**, in every run from the int32 range, under the premises of
`genK23_noRace_segAll` (with `K23LinkB` discharged by `genK23J_linkB`): two segments are
`genK23_noRace_segAll`, two events `genK23DR_noRace_ev`, a CTA `bx ≥ 1` segment against an event
`genK23DR_noRace_bEv`; the cell is the event's (`K23DRAcc`) and, by `K23Ph0`, a global cell of a
CTA 0 segment of rank `r` is on rank `r`. In the result, `ns` is the segment's position, `ne` the
event's, and `i < j` are the race's positions in order. -/
theorem genK23DR_race_cta0Ev (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T))
    {σ : DistState} (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hph : K23Ph0 plan N C f)
    (hd : DataRace (genK23Launch plan env σ₀ N E C A T) f.history) :
    ∃ i j ns ne r t os oe p ks ke ms me, i < j ∧ ((ns = i ∧ ne = j) ∨ (ns = j ∧ ne = i)) ∧
      r < N ∧ t < 128 ∧
      f.history[ns]? = some os ∧ isSegOf (genAgent r 0 t) os = Bool.true ∧
      f.history[ne]? = some oe ∧ (∀ a rd wr, oe ≠ .segment a rd wr) ∧
      os.access p ks ms ∧ oe.access p ke me ∧ (ks.writes = Bool.true ∨ ke.writes = Bool.true) ∧
      p.space = .global r ∧
      (p.region = ⟨"barrier_signal"⟩ ∨ p.region = ⟨"per_rank_buffer"⟩ ∨ p.region = ⟨"per_expert_buffer"⟩) ∧
      ¬ HB (genK23Launch plan env σ₀ N E C A T) f.history p i j := by
  have hlink := genK23J_linkB plan env σ₀ hS run
  obtain ⟨i, j, x, y, p, k, k', m, m', hij, hx, hy, ha, hb, hw, hat, hhb⟩ := hd
  -- the cell of an event access, and the rank of a CTA 0 segment touching it
  have evCell : ∀ {n : Nat} {o : Occurrence} {k : AccessKind} {m : Dist.Mode}, f.history[n]? = some o → (∀ a rd wr, o ≠ .segment a rd wr) →
      o.access p k m → (∃ d, p.space = .global d) ∧
        (p.region = ⟨"barrier_signal"⟩ ∨ p.region = ⟨"per_rank_buffer"⟩ ∨
          p.region = ⟨"per_expert_buffer"⟩) := by
    intro n o k m hn hs hacc
    obtain ⟨r0, t0, -, -, -, -, A⟩ :=
      genK23DR_evAcc plan env σ₀ hN hS hP hNE hR run hlink (List.mem_of_getElem? hn) hs hacc
    rcases A with ⟨hreg, hd, -⟩ | ⟨-, -, -, rfl | ⟨v, -, rfl⟩⟩
    · exact ⟨hd, .inl hreg⟩
    · exact ⟨⟨_, rfl⟩, .inr (.inl rfl)⟩
    · exact ⟨⟨_, rfl⟩, .inr (.inr rfl)⟩
  have segRank : ∀ {n : Nat} {o : Occurrence} {k : AccessKind} {m : Dist.Mode} {r t : Nat}, r < N → t < 128 → f.history[n]? = some o →
      isSegOf (genAgent r 0 t) o = Bool.true → o.access p k m → (∃ d, p.space = .global d) →
      p.space = .global r := by
    intro n o k m r t hr ht hn hs hacc ⟨d, hd⟩
    rcases hph r t n o hr ht hn hs p k m hacc with h | ⟨-, h, -⟩
    · unfold LocT at h; rw [hd] at h; cases h
    · exact h
  by_cases hxs : ∃ a rd wr, x = .segment a rd wr <;> by_cases hys : ∃ a rd wr, y = .segment a rd wr
  · obtain ⟨a, rd, wr, rfl⟩ := hxs
    obtain ⟨b, rd', wr', rfl⟩ := hys
    exact (genK23_noRace_segAll plan env σ₀ hN hS hP hNE hro hR run hlink hph hij hx hy
      ⟨_, _, p, k, k', m, m', hx, hy, ha, hb, hw, hat, hhb⟩).elim
  · obtain ⟨a, rd, wr, rfl⟩ := hxs
    have hys' : ∀ a rd wr, y ≠ .segment a rd wr := fun a rd wr e => hys ⟨a, rd, wr, e⟩
    obtain ⟨r, bx, t, hr, hbx, ht, rfl⟩ := genK23_seg_agent plan env σ₀ run hx
    have hs : isSegOf (genAgent r bx t) (.segment (genAgent r bx t) rd wr) = Bool.true := by
      simp [isSegOf]
    rcases Nat.eq_zero_or_pos bx with rfl | hpos
    · obtain ⟨hg, hreg⟩ := evCell hy hys' hb
      exact ⟨i, j, i, j, r, t, _, y, p, k, k', m, m', hij, .inl ⟨rfl, rfl⟩, hr, ht, hx, hs, hy, hys',
        ha, hb, hw, segRank hr ht hx hs ha hg, hreg, hhb⟩
    · exact (genK23DR_noRace_bEv plan env σ₀ hN hS hP hNE hR run hlink hr hpos hbx ht hx hs hy hys'
        ha hb).elim
  · obtain ⟨b, rd, wr, rfl⟩ := hys
    have hxs' : ∀ a rd wr, x ≠ .segment a rd wr := fun a rd wr e => hxs ⟨a, rd, wr, e⟩
    obtain ⟨r, bx, t, hr, hbx, ht, rfl⟩ := genK23_seg_agent plan env σ₀ run hy
    have hs : isSegOf (genAgent r bx t) (.segment (genAgent r bx t) rd wr) = Bool.true := by
      simp [isSegOf]
    rcases Nat.eq_zero_or_pos bx with rfl | hpos
    · obtain ⟨hg, hreg⟩ := evCell hx hxs' ha
      exact ⟨i, j, j, i, r, t, _, x, p, k', k, m', m, hij, .inr ⟨rfl, rfl⟩, hr, ht, hy, hs, hx, hxs',
        hb, ha, hw.symm, segRank hr ht hy hs hb hg, hreg, hhb⟩
    · exact (genK23DR_noRace_bEv plan env σ₀ hN hS hP hNE hR run hlink hr hpos hbx ht hy hs hx hxs'
        hb ha).elim
  · exact (genK23DR_noRace_ev plan env σ₀ hN hS hP hNE hR run hlink hij hx hy
      (fun a rd wr e => hxs ⟨a, rd, wr, e⟩) (fun a rd wr e => hys ⟨a, rd, wr, e⟩)
      ⟨p, k, k', m, m', ha, hb, hw, hat, hhb⟩).elim

#axiomsClean k23DR_own5_acc
#axiomsClean genK23DR_evAcc
#axiomsClean k23DR_store_inj
#axiomsClean genK23DR_noRace_ev
#axiomsClean genK23DR_noRace_bEv
#axiomsClean genK23DR_race_cta0Ev
#print axioms genK23DR_race_cta0Ev

end VeriTile.Bench.DeepEP.GeneratedK23
