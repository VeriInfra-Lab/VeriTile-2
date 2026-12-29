import bench.tilelang.deepep_v1.GeneratedK23Nv3
import bench.tilelang.deepep_v1.GeneratedK23TailDrf3

/-! # #2597 K23, round 89 F: completion of the CTAs `bx ≥ 1`, and a run in which the `DD:114` wait fires

UNSIGNED, CANDIDATE, NO CLAIM. It states no ledger result, changes no signed statement and no
frozen definition, and changes no earlier statement: every declaration here is new. This is item
11 of #2918's "K23 remaining" list, and the non-vacuity of the round 89 B `DD:114` order theorems.

It reuses, by import and without change, round 92 C (`GeneratedK23Nv3`): the two-rank launch state
`k23Mem2`, the launch `k23L2`, the `.ok` start `genK23_N2_start_okC`, the uniform segment and
singleton-group steps `genK23_segment_step`/`genK23_fire1_step`, `Run.k23_snoc` and
`k23_val_snoc_none`. The phase-by-phase induction over a duplicate-free list of threads follows
92 C's `genK23_N2_phaseA`/`phaseB`; the per-step lemmas here are new, for CTA `bx ≥ 1`.

- **One thread, three steps** (every run of `k23L2` from every memory):
  - `genK23F_arrive`: at its `.ok` start, under the two input conditions of
    `genK23_startB_next` on the current memory (`is_token_in_rank` column `bx - 1` holds bools,
    the thread's exchange cells hold ints), the thread runs its start segment and fires its
    `DD:114` arrival; only cells in its write bound `StartW` change.
  - `genK23F_return`: at `qB114`, with at least `128` on the CTA's phase object, it fires its
    `DD:114` return (the wait fires); no cell changes.
  - `genK23F_finish`: at `qB115` its tail segment runs (at `C = 1` the `DD:116` loop is empty)
    and it finishes (`pc = none`); no cell changes.
- **Frame.** No start segment of a CTA `bx ≥ 1` thread writes an `is_token_in_rank` cell or
  another thread's exchange cells (`StartW`, round 91 B), so the input conditions hold at each
  thread's first step when the run starts from `itrBool oneMem`.
- **Completion at `N = 2`** (`genK23F_N2_complete`): there is a run of `k23L2 e` from
  `itrBool oneMem` in which all `512` threads of the four CTAs `bx ≥ 1` arrive at `DD:114`, then
  all return (each CTA's counter is `128`), then all finish. No input premise is left.
- **Non-vacuity** (`genK23F_order114_sat`, `genK23F_hb114_sat`): that run satisfies, together,
  every premise of `genK23_order114_N2` and of `genK23_hb114_N2` (hence of `genK23_noRace114`
  at `N = 2`), including `K23LinkB` and the trace and history positions, for every pair of
  threads of every CTA `bx ≥ 1`.

Not covered: CTA 0 is not scheduled in this run, so the run does not end `Complete`; the run is one
fixed schedule; nothing is stated about other schedules or other sizes.
-/

namespace VeriTile.Bench.DeepEP.GeneratedK23
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.ReachWrap

/-! ## Generic helpers -/

/-- Round 89 F. A segment step of `k23L2` keeps every cell its segment does not write. -/
theorem k23F_seg_frame (e : Dist.Launch Unit) {σ : DistState} {sched : Schedule}
    {s t : Config (Except String Cursor)} {a : Agent}
    (r0 : Run (k23L2 e) ((k23L2 e).initial σ) sched s) (st : step (k23L2 e) s (.agent a) t)
    {pc : Except String Cursor} (hpc : s.pc a = some (.ready pc)) {q : Addr}
    (hq : q ∉ (((k23L2 e).program a).segment pc).writes s.mem) :
    t.mem.cell q = s.mem.cell q := by
  have hR := run_reach r0
  cases st with
  | segment atPC code owner access success =>
    subst code
    rw [hpc] at atPC
    cases atPC
    exact (genK23_footReach_all k23N2Plan (k23N2Env e) k23Mem2 2 2 1 1 1 _ _ (hR.1 _ _ hpc)).frame _ _
      success q hq
  | fire atPC _ _ => rw [hpc] at atPC; cases atPC

/-- Round 89 F. A segment step from a ready cursor appends one segment occurrence of the agent. -/
theorem k23F_seg_hist {P : Type} {l : Launch P} {s t : Config P} {a : Agent} (st : step l s (.agent a) t)
    {pc : P} (hpc : s.pc a = some (.ready pc)) :
    ∃ R W, t.history = s.history ++ [.segment a R W] := by
  cases st with
  | segment atPC code owner access success => exact ⟨_, _, rfl⟩
  | fire atPC _ _ => rw [hpc] at atPC; cases atPC

/-- Round 89 F. If a history only grows and its trace gains `x`, `x` is the event of a new position. -/
theorem k23F_hist_event {h₁ h₂ ext : History} {x : Agent × Event} (he : h₂ = h₁ ++ ext)
    (ht : h₂.filterMap Occurrence.event? = h₁.filterMap Occurrence.event? ++ [x]) :
    ∃ ia, h₁.length ≤ ia ∧ (h₂[ia]? >>= Occurrence.event?) = some x := by
  subst he
  rw [List.filterMap_append] at ht
  have hx : x ∈ ext.filterMap Occurrence.event? := by rw [List.append_cancel_left ht]; simp
  obtain ⟨o, ho, hox⟩ := List.mem_filterMap.1 hx
  obtain ⟨k, hk, rfl⟩ := List.getElem_of_mem ho
  refine ⟨h₁.length + k, by omega, ?_⟩
  rw [List.getElem?_append_right (by omega), show h₁.length + k - h₁.length = k by omega,
    List.getElem?_eq_getElem hk]
  exact hox

/-- Round 89 F. A position of a history keeps its occurrence when the history grows. -/
theorem k23F_get_ext {h ext : History} {i : Nat} {o : Occurrence} (hi : h[i]? = some o) :
    (h ++ ext)[i]? = some o := by
  rw [List.getElem?_append_left (List.getElem?_eq_some_iff.1 hi).1]; exact hi

theorem k23F_bind_ext {β : Type} {h ext : History} {i : Nat} {f : Occurrence → Option β} {b : β}
    (hi : (h[i]? >>= f) = some b) : ((h ++ ext)[i]? >>= f) = some b := by
  obtain ⟨o, ho, hf⟩ := Option.bind_eq_some_iff.1 hi
  rw [k23F_get_ext ho]; exact hf

/-! ## One CTA `bx ≥ 1` thread: arrival, return, finish -/

theorem k23F_half0_noWrite (r bx : Nat) (q : Addr) : q ∉ (SyncCut.half ⟨r, [bx]⟩ 128 0).writeCells := by
  rw [half0_eq]; simp [Event.writeCells, SyncCut.phaseObject]

/-- CANDIDATE (round 89 F). **The `DD:114` arrival of a CTA `bx ≥ 1` thread.** In every run of
`k23L2` from every memory, a thread `(r, bx, tx)` with `bx ≥ 1` ready at its `.ok` start, whose
`is_token_in_rank` column `bx - 1` holds bools and whose exchange cells hold ints at the current
memory, runs its start segment and fires its `DD:114` arrival. It is then ready at `qB114`, the
trace has gained the arrival, no other thread's state changed, every cell outside its write bound
`StartW` is kept, and the history has the segment at a new position `i` before the arrival at `ia`. -/
theorem genK23F_arrive (e : Dist.Launch Unit) {σ : DistState} {sched : Schedule}
    {c : Config (Except String Cursor)} (run : Run (k23L2 e) ((k23L2 e).initial σ) sched c)
    {r bx tx : Nat} (hr : r < 2) (h1 : 1 ≤ bx) (hbx : bx < 2 + 1) (htx : tx < 128) {p : Cursor}
    (hs : (k23L2 e).start (genAgent r bx tx) = some (.ok p))
    (hpc : c.pc (genAgent r bx tx) = some (.ready (.ok p)))
    (hb : ∀ j < 1, ∃ b, (c.mem.cell (itrAddr 2 r j (bx - 1))).readAs .bool = some b)
    (hx : ∀ k, ∃ z, (c.mem.cell (exA r bx tx k)).readAs .int = some z) :
    ∃ sched' c', Run (k23L2 e) ((k23L2 e).initial σ) sched' c' ∧
      c'.trace = c.trace ++ [(genAgent r bx tx, SyncCut.half ⟨r, [bx]⟩ 128 0)] ∧
      c'.pc (genAgent r bx tx) = some (.ready (.ok (qB114 2 2 1 1 1 r bx tx))) ∧
      (∀ b, b ≠ genAgent r bx tx → c'.pc b = c.pc b) ∧
      (∀ q, ¬ StartW 1 r bx tx q → c'.mem.cell q = c.mem.cell q) ∧
      (∃ ext, c'.history = c.history ++ ext) ∧
      ∃ i ia, c.history.length ≤ i ∧ i < ia ∧
        (c'.history[i]? >>= Occurrence.program?) = some (genAgent r bx tx) ∧
        (c'.history[ia]? >>= Occurrence.event?) = some (genAgent r bx tx, SyncCut.half ⟨r, [bx]⟩ 128 0) := by
  have hN : (2 : Nat) < int32Limit := k23N2_hN
  have hn := genK23_startB_next k23N2Plan (k23N2Env e) k23Mem2 hN k23N2_sizes (by norm_num) hr h1 hbx htx hs hb hx
  obtain ⟨c₁, st1, hp1, ht1, -, ho1⟩ := genK23_segment_step k23N2Plan (k23N2Env e) k23Mem2 hN run hr hbx htx hpc hn
  have hm1 : ∀ q, ¬ StartW 1 r bx tx q → c₁.mem.cell q = c.mem.cell q := fun q hq =>
    k23F_seg_frame e run st1 hpc (fun hw => hq (genK23_startB_writes k23N2Plan (k23N2Env e) k23Mem2 hN
      k23N2_sizes hr h1 hbx htx hs c.mem q hw))
  obtain ⟨R, W, hh1⟩ := k23F_seg_hist st1 hpc
  have run1 := Run.k23_snoc run st1
  have hf : Fire (k23L2 e) c₁.toMachine ⟨genAgent r bx tx, SyncCut.half ⟨r, [bx]⟩ 128 0, .noValue⟩ _ _ _ :=
    Fire.bump (l := k23L2 e) (s := c₁.toMachine) (genAgent r bx tx) _
      (Counter.value (k23L2 e).initialCount c₁.trace (c114 r bx)) (fun _ => rfl)
  obtain ⟨c₂, st2, ht2, hm2, -, hp2, ho2⟩ := genK23_fire1_step k23N2Plan (k23N2Env e) k23Mem2 hN run1 hp1
    (by simp [genAgent, Agent.within])
    (by rw [half0_eq]; simp [Event.AccessibleBy, Event.accesses, Bump.accesses, SyncCut.phaseObject]) hf
  obtain ⟨ext2, hh2⟩ := st2.keeps.1
  obtain ⟨ia, hia1, hia⟩ := k23F_hist_event hh2 (by
    show c₂.trace = c₁.trace ++ _
    exact ht2)
  refine ⟨_, c₂, Run.k23_snoc run1 st2, by rw [ht2, ht1], hp2, fun b hb => (ho2 b hb).trans (ho1 b hb),
    fun q hq => ?_, ⟨[.segment (genAgent r bx tx) R W] ++ ext2, by rw [hh2, hh1, List.append_assoc]⟩, c.history.length, ia, le_refl _, ?_, ?_, hia⟩
  · rw [hm2]
    exact (Fire.cell_frame hf (k23F_half0_noWrite r bx q)).trans (hm1 q hq)
  · rw [hh1, List.length_append, List.length_singleton] at hia1; omega
  · rw [hh2, hh1]
    exact k23F_bind_ext (by simp [Occurrence.program?])

/-- CANDIDATE (round 89 F). **The `DD:114` return of a CTA `bx ≥ 1` thread (the wait fires).** In
every run of `k23L2` from every memory, a thread ready at `qB114`, with at least `128` counted on
the phase object `c114 r bx`, runs its (empty) segment and fires its `DD:114` return. It is then
ready at `qB115`, the trace has gained the return, no other thread's state and no cell changed,
and the return is at a new history position. -/
theorem genK23F_return (e : Dist.Launch Unit) {σ : DistState} {sched : Schedule}
    {c : Config (Except String Cursor)} (run : Run (k23L2 e) ((k23L2 e).initial σ) sched c)
    {r bx tx : Nat} (hr : r < 2) (hbx : bx < 2 + 1) (htx : tx < 128)
    (hpc : c.pc (genAgent r bx tx) = some (.ready (.ok (qB114 2 2 1 1 1 r bx tx))))
    (hcnt : 128 ≤ Counter.value (k23L2 e).initialCount c.trace (c114 r bx)) :
    ∃ sched' c', Run (k23L2 e) ((k23L2 e).initial σ) sched' c' ∧
      c'.trace = c.trace ++ [(genAgent r bx tx, SyncCut.half ⟨r, [bx]⟩ 128 1)] ∧
      c'.pc (genAgent r bx tx) = some (.ready (.ok (qB115 2 2 1 1 1 r bx tx))) ∧
      (∀ b, b ≠ genAgent r bx tx → c'.pc b = c.pc b) ∧
      (∃ ext, c'.history = c.history ++ ext) ∧
      ∃ jr, c.history.length ≤ jr ∧
        (c'.history[jr]? >>= Occurrence.event?) = some (genAgent r bx tx, SyncCut.half ⟨r, [bx]⟩ 128 1) := by
  have hN : (2 : Nat) < int32Limit := k23N2_hN
  have hn := genK23_syncB114_return k23N2Plan (k23N2Env e) k23Mem2 (E := 2) (C := 1) (A := 1) (T := 1) hr hbx htx c.mem
  obtain ⟨c₁, st1, hp1, ht1, -, ho1⟩ := genK23_segment_step k23N2Plan (k23N2Env e) k23Mem2 hN run hr hbx htx hpc hn
  obtain ⟨R, W, hh1⟩ := k23F_seg_hist st1 hpc
  have run1 := Run.k23_snoc run st1
  have hf : Fire (k23L2 e) c₁.toMachine ⟨genAgent r bx tx, SyncCut.half ⟨r, [bx]⟩ 128 1, .noValue⟩ _ _ _ :=
    Fire.wait (l := k23L2 e) (s := c₁.toMachine) (genAgent r bx tx) (c114 r bx) .ge 128 (.atomic .cta .acquire) _ rfl
      (show 128 ≤ Counter.value (k23L2 e).initialCount c₁.trace (c114 r bx) by rw [ht1]; exact hcnt)
  obtain ⟨c₂, st2, ht2, -, -, hp2, ho2⟩ := genK23_fire1_step k23N2Plan (k23N2Env e) k23Mem2 hN run1 hp1
    (by simp [genAgent, Agent.within])
    (by rw [half1_eq]; simp [Event.AccessibleBy, Event.accesses, SyncCut.phaseObject]) hf
  obtain ⟨ext2, hh2⟩ := st2.keeps.1
  obtain ⟨jr, hjr1, hjr⟩ := k23F_hist_event hh2 (by
    show c₂.trace = c₁.trace ++ _
    exact ht2)
  refine ⟨_, c₂, Run.k23_snoc run1 st2, by rw [ht2, ht1], hp2, fun b hb => (ho2 b hb).trans (ho1 b hb),
    ⟨[.segment (genAgent r bx tx) R W] ++ ext2, by rw [hh2, hh1, List.append_assoc]⟩, jr, ?_, hjr⟩
  rw [hh1, List.length_append] at hjr1; omega

/-! ## The tail at `C = 1` -/

/-- Round 89 F. At `num_channels = 1` the `DD:115`–`DD:117` tail leaves the frame unchanged for
every thread: for `tx ≠ 0` the guard is false, for `tx = 0` the loop `serial(1, 1)` is empty. -/
theorem k23F_tail1_run {ctx : Worker} {lib : Ops.Library} {f : Expr.Frame} {tx : Nat}
    (hk : f.names.lookup `num_channels = some (.integer ((1 : Nat) : Int)))
    (ht : f.names.lookup `tx = some (.integer tx)) (hi : f.fixed.contains `i = Bool.false) :
    (stmtsFx ctx ((bxRestW tx).drop 3) lib).run f = .ok f := by
  by_cases h0 : tx = 0
  · subst h0
    rw [tailB_eq, stmts_single, branch_run (eval_tx0_true ht), if_pos rfl, stmts_single]
    show loopPlan f lT >>= (fun plan => (Fx.iter (fun b => Fx.scope b (stmtsFx ctx bodyT lib)) plan).run f) = _
    rw [loopPlanT hk hi, ok_bind', Fx.iter_run]
    rfl
  · exact tailB_run_ne h0 ht

/-- Round 89 F. The walk from `qB115` at `C = 1`: the tail runs and nothing is left, for every thread. -/
theorem k23F_tail1_walk {r bx tx : Nat} {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {lib : Ops.Library} (σ : DistState) :
    (Nested.walk ctx layout (qB115 2 2 1 1 1 r bx tx) lib).run ((qB115 2 2 1 1 1 r bx tx).frame σ) =
      .ok ((qB115 2 2 1 1 1 r bx tx).frame σ, []) := by
  have hrun := k23F_tail1_run (ctx := ctx) (lib := lib) (f := (qB115 2 2 1 1 1 r bx tx).frame σ) (tx := tx) rfl rfl rfl
  have hn : Macro.anyNestedList (Cursor.site (qB115 2 2 1 1 1 r bx tx).signals) (qB115 2 2 1 1 1 r bx tx).code =
      Bool.false := rfl
  unfold Nested.walk
  rw [if_neg (by rw [hn]; decide)]
  simp only [Nested.flat, Cursor.checkedEffect, Cursor.effect, Cursor.localPrefix, hn, Bool.false_eq_true, if_false,
    LocalWord.writeback, Fx.seq, Fx.ok, Fx.cond]
  simp only [bind, Except.bind]
  simp only [show (qB115 2 2 1 1 1 r bx tx).pending = none from rfl]
  rw [show (qB115 2 2 1 1 1 r bx tx).code = (bxRestW tx).drop 3 from rfl, hrun]
  rfl

/-- CANDIDATE (round 89 F). **The tail segment of every CTA `bx ≥ 1` thread runs at `N = 2`** (where
`C = 1`), at every memory, and keeps the memory. -/
theorem genK23F_tail1_seg (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {r bx tx : Nat} (hr : r < 2) (hbx : bx < 2 + 1) (htx : tx < 128) (σ : DistState) :
    (((genK23Launch plan env σ₀ 2 2 1 1 1).program (genAgent r bx tx)).segment
        (.ok (qB115 2 2 1 1 1 r bx tx))).run σ = some σ := by
  have hw := k23F_tail1_walk (r := r) (bx := bx) (tx := tx) (ctx := (genArgs 2 2 1 1 r bx tx).worker)
    (layout := (genArgs 2 2 1 1 r bx tx).signalRegion) (lib := genLib plan 2 2 1 1 r bx tx) σ
  rw [genK23_program plan env σ₀ hr hbx htx,
    (program_eq_hides _ _ _ (rfl : hidesL (qB115 2 2 1 1 1 r bx tx).signals Bool.false
      (qB115 2 2 1 1 1 r bx tx).todo = Bool.false)).1]
  show ((Nested.walk _ _ (qB115 2 2 1 1 1 r bx tx) _).fx.run ((qB115 2 2 1 1 1 r bx tx).frame σ)).toOption.map
    (·.memory) = _
  have e : (Nested.walk (genArgs 2 2 1 1 r bx tx).worker (genArgs 2 2 1 1 r bx tx).signalRegion
      (qB115 2 2 1 1 1 r bx tx) (genLib plan 2 2 1 1 r bx tx)).fx.run ((qB115 2 2 1 1 1 r bx tx).frame σ) =
      Prod.fst <$> (Nested.walk (genArgs 2 2 1 1 r bx tx).worker (genArgs 2 2 1 1 r bx tx).signalRegion
      (qB115 2 2 1 1 1 r bx tx) (genLib plan 2 2 1 1 r bx tx)).run ((qB115 2 2 1 1 1 r bx tx).frame σ) := rfl
  rw [e, hw]
  rfl

/-- CANDIDATE (round 89 F). **A CTA `bx ≥ 1` thread finishes.** In every run of `k23L2` from every
memory, a thread ready at `qB115` takes its tail segment step and finishes (`pc = none`). The trace,
the memory and every other thread's state are unchanged, and the segment is at the new history
position `c.history.length`. -/
theorem genK23F_finish (e : Dist.Launch Unit) {σ : DistState} {sched : Schedule}
    {c : Config (Except String Cursor)} (run : Run (k23L2 e) ((k23L2 e).initial σ) sched c)
    {r bx tx : Nat} (hr : r < 2) (hbx : bx < 2 + 1) (htx : tx < 128)
    (hpc : c.pc (genAgent r bx tx) = some (.ready (.ok (qB115 2 2 1 1 1 r bx tx)))) :
    ∃ c', Run (k23L2 e) ((k23L2 e).initial σ) (sched ++ [.agent (genAgent r bx tx)]) c' ∧
      c'.pc (genAgent r bx tx) = none ∧ c'.trace = c.trace ∧ c'.mem = c.mem ∧
      (∀ b, b ≠ genAgent r bx tx → c'.pc b = c.pc b) ∧
      (∃ ext, c'.history = c.history ++ ext) ∧
      (c'.history[c.history.length]? >>= Occurrence.program?) = some (genAgent r bx tx) := by
  have hN : (2 : Nat) < int32Limit := k23N2_hN
  have hreach := (run_reach run).1 _ _ hpc
  have hfl := k23_not_inFlight (genK23_noInit_trace k23N2Plan (k23N2Env e) k23Mem2 hN run)
  have st : step (k23L2 e) c (.agent (genAgent r bx tx)) _ :=
    .segment hpc rfl (by rw [genK23_program k23N2Plan (k23N2Env e) k23Mem2 hr hbx htx]; rfl)
      (fun q hq => ⟨genK23_seg_home _ k23N2Plan (k23N2Env e) k23Mem2 hN hr hbx htx hreach c.mem q hq, hfl q⟩)
      (genK23F_tail1_seg k23N2Plan (k23N2Env e) k23Mem2 hr hbx htx c.mem)
  refine ⟨_, Run.k23_snoc run st, ?_, ?_, rfl, fun b hb => by simp [Function.update_of_ne hb],
    ⟨_, rfl⟩, by simp [Occurrence.program?]⟩
  · simp [genK23_finishB k23N2Plan (k23N2Env e) k23Mem2 hr hbx htx, Next.cursor]
  · simp [Machine.trace, List.filterMap_append, Occurrence.event?]

/-! ## The 512 threads of the four CTAs `bx ≥ 1` at `N = 2` -/

/-- Round 89 F. Thread `(r, bx, tx)` as an agent, and its two `DD:114` halves. -/
def k23FAg (x : Nat × Nat × Nat) : Agent := genAgent x.1 x.2.1 x.2.2
def k23FArr (x : Nat × Nat × Nat) : Agent × Event := (k23FAg x, SyncCut.half ⟨x.1, [x.2.1]⟩ 128 0)
def k23FRet (x : Nat × Nat × Nat) : Agent × Event := (k23FAg x, SyncCut.half ⟨x.1, [x.2.1]⟩ 128 1)

/-- Round 89 F. The threads of the CTAs `bx ≥ 1` at `N = 2`: `r < 2`, `bx ∈ {1, 2}`, `tx < 128`. -/
def k23FAll : List (Nat × Nat × Nat) := (List.range 2) ×ˢ ([1, 2] ×ˢ List.range 128)

theorem k23FAll_nodup : k23FAll.Nodup :=
  (List.nodup_range).product ((List.nodup_cons.2 ⟨by simp, List.nodup_singleton 2⟩).product List.nodup_range)

theorem mem_k23FAll {x : Nat × Nat × Nat} : x ∈ k23FAll ↔ x.1 < 2 ∧ 1 ≤ x.2.1 ∧ x.2.1 < 2 + 1 ∧ x.2.2 < 128 := by
  obtain ⟨a, b, c⟩ := x
  simp only [k23FAll, List.mem_product, List.mem_range, List.mem_cons, List.not_mem_nil, or_false]
  omega

theorem k23FAg_inj {x y : Nat × Nat × Nat} (h : k23FAg x = k23FAg y) : x = y := by
  obtain ⟨e1, e2, e3⟩ := genAgent_inj h
  obtain ⟨a, b, c⟩ := x
  obtain ⟨a', b', c'⟩ := y
  simp only at e1 e2 e3
  subst e1 e2 e3; rfl

theorem k23FAg_ne {x y : Nat × Nat × Nat} (h : x ≠ y) : k23FAg x ≠ k23FAg y := fun e => h (k23FAg_inj e)

theorem k23F_start (e : Dist.Launch Unit) {x : Nat × Nat × Nat} (hx : x ∈ k23FAll) :
    ∃ p, (k23L2 e).start (k23FAg x) = some (.ok p) := by
  obtain ⟨hr, -, hbx, htx⟩ := mem_k23FAll.1 hx
  exact genK23_N2_start_okC _ _ _ k23Mem2_ranks hr hbx htx

/-! ## Counting the phase objects -/

theorem k23F_val_snoc_arr (init : Counter → Nat) (tr : Trace) (x : Nat × Nat × Nat) (r bx : Nat) :
    Counter.value init (tr ++ [k23FArr x]) (c114 r bx) =
      Counter.value init tr (c114 r bx) + if x.1 = r ∧ x.2.1 = bx then 1 else 0 := by
  simp only [Counter.value, List.foldl_append, List.foldl_cons, List.foldl_nil, k23FArr, half0_eq, Event.bump?]
  by_cases h : x.1 = r ∧ x.2.1 = bx
  · obtain ⟨h1, h2⟩ := h
    rw [if_pos (by rw [h1, h2]), if_pos ⟨h1, h2⟩]
    rfl
  · rw [if_neg (fun e => h (c114_inj e)), if_neg h]
    rfl

theorem k23F_val_arrs (init : Counter → Nat) (r bx : Nat) : ∀ xs : List (Nat × Nat × Nat),
    Counter.value init (xs.map k23FArr).reverse (c114 r bx) =
      init (c114 r bx) + xs.countP (fun x => decide (x.1 = r ∧ x.2.1 = bx))
  | [] => rfl
  | x :: xs => by
    rw [List.map_cons, List.reverse_cons, k23F_val_snoc_arr, k23F_val_arrs init r bx xs, List.countP_cons]
    simp only [decide_eq_true_eq]
    rw [Nat.add_assoc]

theorem k23F_val_rets (init : Counter → Nat) (tr : Trace) (c : Counter) : ∀ ys : List (Nat × Nat × Nat),
    Counter.value init (tr ++ (ys.map k23FRet).reverse) c = Counter.value init tr c
  | [] => by rw [List.map_nil, List.reverse_nil, List.append_nil]
  | y :: ys => by
    rw [List.map_cons, List.reverse_cons, ← List.append_assoc,
      k23_val_snoc_none _ _ _ _ (by rw [k23FRet, half1_eq]; rfl), k23F_val_rets init tr c ys]

theorem k23FAll_count {r bx : Nat} (hr : r < 2) (h1 : 1 ≤ bx) (hbx : bx < 2 + 1) :
    k23FAll.countP (fun x => decide (x.1 = r ∧ x.2.1 = bx)) = 128 := by
  interval_cases r <;> interval_cases bx <;> decide +kernel

theorem k23F_init0 (e : Dist.Launch Unit) {r bx : Nat} (hr : r < 2) (hbx : bx < 2 + 1) :
    (k23L2 e).initialCount (c114 r bx) = 0 :=
  (k23_roster114 (k23N2_roster_sat e k23Mem2) hr hbx).choose_spec.2.2.2.1

/-- Round 89 F. After all `512` arrivals, and any returns, the phase object of every CTA `bx ≥ 1`
counts `128`. -/
theorem k23F_count128 (e : Dist.Launch Unit) {r bx : Nat} (hr : r < 2) (h1 : 1 ≤ bx) (hbx : bx < 2 + 1)
    (ys : List (Nat × Nat × Nat)) :
    Counter.value (k23L2 e).initialCount ((k23FAll.map k23FArr).reverse ++ (ys.map k23FRet).reverse) (c114 r bx) = 128 := by
  rw [k23F_val_rets, k23F_val_arrs, k23F_init0 e hr hbx, k23FAll_count hr h1 hbx]

theorem k23F_pos_lt {h : History} {i : Nat} {β : Type} {f : Occurrence → Option β} {b : β}
    (hi : (h[i]? >>= f) = some b) : i < h.length := by
  obtain ⟨o, ho, -⟩ := Option.bind_eq_some_iff.1 hi
  exact (List.getElem?_eq_some_iff.1 ho).1

/-! ## Phase A: the `512` `DD:114` arrivals -/

/-- Round 89 F. The history facts of an arrival: the start segment before the arrival. -/
def K23FArrPos (h : History) (x : Nat × Nat × Nat) : Prop :=
  ∃ i ia : Nat, i < ia ∧ (h[i]? >>= Occurrence.program?) = some (k23FAg x) ∧ (h[ia]? >>= Occurrence.event?) = some (k23FArr x)

theorem k23FArrPos_ext {h ext : History} {x : Nat × Nat × Nat} (hx : K23FArrPos h x) : K23FArrPos (h ++ ext) x := by
  obtain ⟨i, ia, hlt, hi, hia⟩ := hx
  exact ⟨i, ia, hlt, k23F_bind_ext hi, k23F_bind_ext hia⟩

/-- CANDIDATE (round 89 F). **Phase A.** For every list `xs` of distinct CTA `bx ≥ 1` threads at
`N = 2`, a run of `k23L2 e` from `itrBool oneMem` takes each thread of `xs` through its start
segment and its `DD:114` arrival. Its trace is exactly those arrivals; each thread of `xs` is ready
at `qB114`; every other thread is at its start; every cell outside the write bounds of `xs` keeps
its initial content; and each arrival is preceded in the history by the thread's segment. -/
theorem genK23F_phaseA (e : Dist.Launch Unit) : ∀ xs : List (Nat × Nat × Nat), xs.Nodup → (∀ x ∈ xs, x ∈ k23FAll) →
    ∃ sched c, Run (k23L2 e) ((k23L2 e).initial (itrBool oneMem)) sched c ∧ c.trace = (xs.map k23FArr).reverse ∧
      (∀ x ∈ xs, c.pc (k23FAg x) = some (.ready (.ok (qB114 2 2 1 1 1 x.1 x.2.1 x.2.2)))) ∧
      (∀ b, (∀ x ∈ xs, b ≠ k23FAg x) → c.pc b = ((k23L2 e).initial (itrBool oneMem)).pc b) ∧
      (∀ q, (∀ x ∈ xs, ¬ StartW 1 x.1 x.2.1 x.2.2 q) → c.mem.cell q = (itrBool oneMem).cell q) ∧
      ∀ x ∈ xs, K23FArrPos c.history x
  | [], _, _ => ⟨[], _, .nil _, rfl, fun _ h => absurd h List.not_mem_nil, fun _ _ => rfl, fun _ _ => rfl,
      fun _ h => absurd h List.not_mem_nil⟩
  | x :: xs, hd, hall => by
    obtain ⟨hx, hd'⟩ := List.nodup_cons.1 hd
    obtain ⟨sched, c, run, htr, hq, ho, hm, hpos⟩ :=
      genK23F_phaseA e xs hd' (fun y hy => hall y (List.mem_cons_of_mem _ hy))
    have hxA := hall x List.mem_cons_self
    obtain ⟨hr, h1, hbx, htx⟩ := mem_k23FAll.1 hxA
    obtain ⟨p, hs⟩ := k23F_start e hxA
    have hne : ∀ y ∈ xs, k23FAg x ≠ k23FAg y := fun y hy => k23FAg_ne (fun h => hx (h ▸ hy))
    have hpc : c.pc (k23FAg x) = some (.ready (.ok p)) := by
      rw [ho _ hne]
      show Option.map Cursor.ready ((k23L2 e).start _) = _
      rw [hs]; rfl
    have hb : ∀ j < 1, ∃ b, (c.mem.cell (itrAddr 2 x.1 j (x.2.1 - 1))).readAs .bool = some b := by
      intro j hj
      rw [hm _ (fun y _ hw => by
        rcases hw with hw | ⟨-, cc, -, -, hw⟩
        · simp [LocT, itrAddr] at hw
        · simp [itrAddr, cpmA] at hw)]
      exact itrBool_hb oneMem 2 x.1 1 (x.2.1 - 1) j hj
    have hxx : ∀ k, ∃ z, (c.mem.cell (exA x.1 x.2.1 x.2.2 k)).readAs .int = some z := by
      intro k
      rw [hm _ (fun y hy hw => by
        rcases hw with hw | ⟨-, cc, -, -, hw⟩
        · have hw' : Space.«local» ⟨x.1, [x.2.1]⟩ x.2.2 = Space.«local» ⟨y.1, [y.2.1]⟩ y.2.2 := hw
          simp only [Space.local.injEq, Cta.mk.injEq, List.cons.injEq, and_true] at hw'
          exact hne y hy (by simp only [k23FAg, hw'.1.1, hw'.1.2, hw'.2])
        · simp [exA, cpmA] at hw)]
      exact itrBool_oneMem_hx _ _ _ k
    obtain ⟨sched', c', run', ht, hp, ho', hm', ⟨ext, hext⟩, i, ia, -, hlt, hi, hia⟩ :=
      genK23F_arrive e run hr h1 hbx htx hs hpc hb hxx
    refine ⟨sched', c', run', ?_, ?_, ?_, ?_, ?_⟩
    · rw [ht, htr, List.map_cons, List.reverse_cons]; rfl
    · intro y hy
      rcases List.mem_cons.1 hy with rfl | hy
      · exact hp
      · rw [ho' _ (hne y hy).symm]; exact hq y hy
    · intro b hb'
      rw [ho' b (hb' x List.mem_cons_self)]
      exact ho b (fun y hy => hb' y (List.mem_cons_of_mem _ hy))
    · intro q hq'
      rw [hm' q (hq' x List.mem_cons_self)]
      exact hm q (fun y hy => hq' y (List.mem_cons_of_mem _ hy))
    · intro y hy
      rcases List.mem_cons.1 hy with rfl | hy
      · exact ⟨i, ia, hlt, hi, hia⟩
      · rw [hext]; exact k23FArrPos_ext (hpos y hy)

/-! ## Phase B: the `512` `DD:114` returns (each CTA's wait fires) -/

/-- Round 89 F. The `512` arrivals, in run order. -/
abbrev k23FArrs : Trace := (k23FAll.map k23FArr).reverse

/-- Round 89 F. The history fact of a return. -/
def K23FRetPos (h : History) (x : Nat × Nat × Nat) : Prop :=
  ∃ jr : Nat, (h[jr]? >>= Occurrence.event?) = some (k23FRet x)

theorem k23FRetPos_ext {h ext : History} {x : Nat × Nat × Nat} (hx : K23FRetPos h x) : K23FRetPos (h ++ ext) x := by
  obtain ⟨jr, hjr⟩ := hx
  exact ⟨jr, k23F_bind_ext hjr⟩

/-- CANDIDATE (round 89 F). **Phase B.** For every list `ys` of distinct CTA `bx ≥ 1` threads at
`N = 2`, a run of `k23L2 e` from `itrBool oneMem` takes all `512` threads through their `DD:114`
arrivals (phase A) and then each thread of `ys` through its `DD:114` return: each return's wait
fires, because the CTA's phase object counts its `128` arrivals (`k23F_count128`). The trace is the
arrivals followed by those returns; each thread of `ys` is ready at `qB115`, every other CTA
`bx ≥ 1` thread at `qB114`, every thread outside these CTAs at its start. -/
theorem genK23F_phaseB (e : Dist.Launch Unit) : ∀ ys : List (Nat × Nat × Nat), ys.Nodup → (∀ y ∈ ys, y ∈ k23FAll) →
    ∃ sched c, Run (k23L2 e) ((k23L2 e).initial (itrBool oneMem)) sched c ∧
      c.trace = k23FArrs ++ (ys.map k23FRet).reverse ∧
      (∀ y ∈ ys, c.pc (k23FAg y) = some (.ready (.ok (qB115 2 2 1 1 1 y.1 y.2.1 y.2.2)))) ∧
      (∀ x ∈ k23FAll, x ∉ ys → c.pc (k23FAg x) = some (.ready (.ok (qB114 2 2 1 1 1 x.1 x.2.1 x.2.2)))) ∧
      (∀ b, (∀ x ∈ k23FAll, b ≠ k23FAg x) → c.pc b = ((k23L2 e).initial (itrBool oneMem)).pc b) ∧
      (∀ x ∈ k23FAll, K23FArrPos c.history x) ∧ ∀ y ∈ ys, K23FRetPos c.history y
  | [], _, _ => by
    obtain ⟨sched, c, run, htr, hq, ho, -, hpos⟩ := genK23F_phaseA e k23FAll k23FAll_nodup (fun x hx => hx)
    exact ⟨sched, c, run, by rw [htr, List.map_nil, List.reverse_nil, List.append_nil],
      fun _ h => absurd h List.not_mem_nil, fun x hx _ => hq x hx, ho, hpos, fun _ h => absurd h List.not_mem_nil⟩
  | y :: ys, hd, hall => by
    obtain ⟨hy, hd'⟩ := List.nodup_cons.1 hd
    obtain ⟨sched, c, run, htr, hq, hw, ho, hpos, hret⟩ :=
      genK23F_phaseB e ys hd' (fun z hz => hall z (List.mem_cons_of_mem _ hz))
    have hyA := hall y List.mem_cons_self
    obtain ⟨hr, h1, hbx, htx⟩ := mem_k23FAll.1 hyA
    have hcnt : 128 ≤ Counter.value (k23L2 e).initialCount c.trace (c114 y.1 y.2.1) := by
      rw [htr, k23F_count128 e hr h1 hbx]
    obtain ⟨sched', c', run', ht, hp, ho', ⟨ext, hext⟩, jr, -, hjr⟩ :=
      genK23F_return e run hr hbx htx (hw y hyA hy) hcnt
    have hne : ∀ z : Nat × Nat × Nat, z ≠ y → k23FAg z ≠ k23FAg y := fun z hz => k23FAg_ne hz
    refine ⟨sched', c', run', ?_, ?_, ?_, ?_, ?_, ?_⟩
    · rw [ht, htr, List.map_cons, List.reverse_cons, List.append_assoc]; rfl
    · intro z hz
      rcases List.mem_cons.1 hz with rfl | hz
      · exact hp
      · rw [ho' _ (hne z (fun h => hy (h ▸ hz)))]; exact hq z hz
    · intro x hx hxn
      rw [ho' _ (hne x (fun h => hxn (h ▸ List.mem_cons_self)))]
      exact hw x hx (fun h => hxn (List.mem_cons_of_mem _ h))
    · intro b hb
      rw [ho' b (hb y hyA)]
      exact ho b hb
    · intro x hx; rw [hext]; exact k23FArrPos_ext (hpos x hx)
    · intro z hz
      rcases List.mem_cons.1 hz with rfl | hz
      · exact ⟨jr, hjr⟩
      · rw [hext]; exact k23FRetPos_ext (hret z hz)

/-! ## Phase C: every CTA `bx ≥ 1` thread finishes -/

/-- Round 89 F. The `512` returns, in run order. -/
abbrev k23FRets : Trace := (k23FAll.map k23FRet).reverse

/-- Round 89 F. The history fact of a finish: the return, then a later segment of the thread. -/
def K23FFinPos (h : History) (x : Nat × Nat × Nat) : Prop :=
  ∃ jr j : Nat, jr < j ∧ (h[jr]? >>= Occurrence.event?) = some (k23FRet x) ∧
    (h[j]? >>= Occurrence.program?) = some (k23FAg x)

theorem k23FFinPos_ext {h ext : History} {x : Nat × Nat × Nat} (hx : K23FFinPos h x) : K23FFinPos (h ++ ext) x := by
  obtain ⟨jr, j, hlt, hjr, hj⟩ := hx
  exact ⟨jr, j, hlt, k23F_bind_ext hjr, k23F_bind_ext hj⟩

/-- CANDIDATE (round 89 F). **Phase C.** For every list `zs` of distinct CTA `bx ≥ 1` threads at
`N = 2`, a run of `k23L2 e` from `itrBool oneMem` takes all `512` threads through their arrivals
and returns (phases A and B) and then each thread of `zs` through its tail segment to `.finish`.
The trace stays the arrivals followed by the returns; each thread of `zs` has finished; every other
CTA `bx ≥ 1` thread is ready at `qB115`. -/
theorem genK23F_phaseC (e : Dist.Launch Unit) : ∀ zs : List (Nat × Nat × Nat), zs.Nodup → (∀ z ∈ zs, z ∈ k23FAll) →
    ∃ sched c, Run (k23L2 e) ((k23L2 e).initial (itrBool oneMem)) sched c ∧
      c.trace = k23FArrs ++ k23FRets ∧
      (∀ z ∈ zs, c.pc (k23FAg z) = none) ∧
      (∀ x ∈ k23FAll, x ∉ zs → c.pc (k23FAg x) = some (.ready (.ok (qB115 2 2 1 1 1 x.1 x.2.1 x.2.2)))) ∧
      (∀ b, (∀ x ∈ k23FAll, b ≠ k23FAg x) → c.pc b = ((k23L2 e).initial (itrBool oneMem)).pc b) ∧
      (∀ x ∈ k23FAll, K23FArrPos c.history x) ∧ (∀ x ∈ k23FAll, K23FRetPos c.history x) ∧
      ∀ z ∈ zs, K23FFinPos c.history z
  | [], _, _ => by
    obtain ⟨sched, c, run, htr, hq, -, ho, hpos, hret⟩ := genK23F_phaseB e k23FAll k23FAll_nodup (fun x hx => hx)
    exact ⟨sched, c, run, htr, fun _ h => absurd h List.not_mem_nil, fun x hx _ => hq x hx, ho, hpos, hret,
      fun _ h => absurd h List.not_mem_nil⟩
  | z :: zs, hd, hall => by
    obtain ⟨hz, hd'⟩ := List.nodup_cons.1 hd
    obtain ⟨sched, c, run, htr, hq, hw, ho, hpos, hret, hfin⟩ :=
      genK23F_phaseC e zs hd' (fun y hy => hall y (List.mem_cons_of_mem _ hy))
    have hzA := hall z List.mem_cons_self
    obtain ⟨hr, -, hbx, htx⟩ := mem_k23FAll.1 hzA
    obtain ⟨c', run', hp, ht, -, ho', ⟨ext, hext⟩, hj⟩ := genK23F_finish e run hr hbx htx (hw z hzA hz)
    have hne : ∀ y : Nat × Nat × Nat, y ≠ z → k23FAg y ≠ k23FAg z := fun y hy => k23FAg_ne hy
    refine ⟨_, c', run', by rw [ht, htr], ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro y hy
      rcases List.mem_cons.1 hy with rfl | hy
      · exact hp
      · rw [ho' _ (hne y (fun h => hz (h ▸ hy)))]; exact hq y hy
    · intro x hx hxn
      rw [ho' _ (hne x (fun h => hxn (h ▸ List.mem_cons_self)))]
      exact hw x hx (fun h => hxn (List.mem_cons_of_mem _ h))
    · intro b hb
      rw [ho' b (hb z hzA)]
      exact ho b hb
    · intro x hx; rw [hext]; exact k23FArrPos_ext (hpos x hx)
    · intro x hx; rw [hext]; exact k23FRetPos_ext (hret x hx)
    · intro y hy
      rcases List.mem_cons.1 hy with rfl | hy
      · obtain ⟨jr, hjr⟩ := hret y hzA
        exact ⟨jr, c.history.length, k23F_pos_lt hjr, by rw [hext]; exact k23F_bind_ext hjr, hj⟩
      · rw [hext]; exact k23FFinPos_ext (hfin y hy)

/-! ## Completion at `N = 2` -/

/-- CANDIDATE (round 89 F, item 11). **Completion of the CTAs `bx ≥ 1` at `N = 2`.** For every base
environment `e`, there is a run of `k23L2 e` (the `N = 2` launch on the two-rank launch state
`k23Mem2`) from `itrBool oneMem` in which every thread of every CTA `bx ≥ 1` has finished. Its trace
is the `512` `DD:114` arrivals followed by the `512` `DD:114` returns, so each CTA's barrier
released: every return's wait fired, after all `128` arrivals of its CTA. CTA 0 is not scheduled
and stays at its start. No input premise is left. -/
theorem genK23F_N2_complete (e : Dist.Launch Unit) :
    ∃ sched f, Run (k23L2 e) ((k23L2 e).initial (itrBool oneMem)) sched f ∧
      f.trace = k23FArrs ++ k23FRets ∧
      (∀ r bx tx, r < 2 → 1 ≤ bx → bx < 2 + 1 → tx < 128 → f.pc (genAgent r bx tx) = none) ∧
      ∀ tx, tx < 128 → ∀ r, f.pc (genAgent r 0 tx) = ((k23L2 e).initial (itrBool oneMem)).pc (genAgent r 0 tx) := by
  obtain ⟨sched, f, run, htr, hfin, -, ho, -⟩ := genK23F_phaseC e k23FAll k23FAll_nodup (fun x hx => hx)
  refine ⟨sched, f, run, htr, fun r bx tx hr h1 hbx htx => hfin (r, bx, tx) (mem_k23FAll.2 ⟨hr, h1, hbx, htx⟩),
    fun tx _ r => ho _ (fun x hx he => ?_)⟩
  have := (genAgent_inj he).2.1
  have := (mem_k23FAll.1 hx).2.1
  omega

/-! ## `K23LinkB` on the run's trace -/

theorem k23F_filter_self {α : Type} [DecidableEq α] : ∀ (A : List α), A.Nodup → ∀ x ∈ A,
    A.filter (fun y => decide (y = x)) = [x]
  | [], _, _, h => absurd h List.not_mem_nil
  | a :: A, hd, x, hx => by
    obtain ⟨ha, hd'⟩ := List.nodup_cons.1 hd
    by_cases e : a = x
    · subst e
      rw [List.filter_cons_of_pos (by simp), List.filter_eq_nil_iff.2 (fun y hy => by
        simp only [decide_eq_true_eq]; rintro rfl; exact ha hy)]
    · rw [List.filter_cons_of_neg (by simpa using e)]
      exact k23F_filter_self A hd' x ((List.mem_cons.1 hx).resolve_left (Ne.symm e))

theorem k23F_own_map (f : Nat × Nat × Nat → Agent × Event) (hf : ∀ y, (f y).1 = k23FAg y)
    {x : Nat × Nat × Nat} (hx : x ∈ k23FAll) :
    ownOf (k23FAg x) (k23FAll.map f).reverse = [f x] := by
  unfold ownOf
  rw [List.filter_reverse, List.filter_map]
  have e : k23FAll.filter ((fun y => decide (y.1 = k23FAg x)) ∘ f) = k23FAll.filter (fun y => decide (y = x)) := by
    apply List.filter_congr
    intro y _
    simp only [Function.comp, hf]
    exact decide_eq_decide.2 ⟨k23FAg_inj, fun h => h ▸ rfl⟩
  rw [e, k23F_filter_self _ k23FAll_nodup x hx]
  rfl

/-- CANDIDATE (round 89 F). **`K23LinkB` holds for the trace of the completion run**: the entries of
every CTA `bx ≥ 1` thread are exactly its two `DD:114` halves `k23SegB`. -/
theorem genK23F_linkB : K23LinkB 2 (k23FArrs ++ k23FRets) := by
  intro r bx tx hr h1 hbx htx
  have hx : (r, bx, tx) ∈ k23FAll := mem_k23FAll.2 ⟨hr, h1, hbx, htx⟩
  have e : ownOf (k23FAg (r, bx, tx)) (k23FArrs ++ k23FRets) = [k23FArr (r, bx, tx)] ++ [k23FRet (r, bx, tx)] := by
    rw [← k23F_own_map k23FArr (fun _ => rfl) hx, ← k23F_own_map k23FRet (fun _ => rfl) hx]
    unfold ownOf
    rw [List.filter_append]
  show ownOf (k23FAg (r, bx, tx)) (k23FArrs ++ k23FRets) <+: k23SegB r bx tx
  rw [e]
  exact List.prefix_refl _

/-! ## Non-vacuity of the round 89 B `DD:114` order theorems -/

/-- CANDIDATE (round 89 F). **The premises of `genK23_order114_N2` hold together**: for every base
environment `e`, the completion run (`σ₀ = k23Mem2`, from `itrBool oneMem`) satisfies `K23LinkB`,
and for every thread `(r, bx, tx)` of every CTA `bx ≥ 1` its trace splits at that thread's `DD:114`
return. The theorem's conclusion holds there: every thread of the CTA arrived before the return. -/
theorem genK23F_order114_sat (e : Dist.Launch Unit) :
    ∃ sched f, Run (genK23Launch k23N2Plan (k23N2Env e) k23Mem2 2 2 1 1 1)
        ((genK23Launch k23N2Plan (k23N2Env e) k23Mem2 2 2 1 1 1).initial (itrBool oneMem)) sched f ∧
      K23LinkB 2 f.trace ∧
      ∀ r bx tx, r < 2 → 1 ≤ bx → bx < 2 + 1 → tx < 128 →
        ∃ pre post, f.trace = pre ++ (genAgent r bx tx, SyncCut.half ⟨r, [bx]⟩ 128 1) :: post ∧
          ∀ t, t < 128 → (genAgent r bx t, SyncCut.half ⟨r, [bx]⟩ 128 0) ∈ pre := by
  obtain ⟨sched, f, run, htr, -⟩ := genK23F_N2_complete e
  have hlink : K23LinkB 2 f.trace := by rw [htr]; exact genK23F_linkB
  refine ⟨sched, f, run, hlink, fun r bx tx hr h1 hbx htx => ?_⟩
  have hm : (genAgent r bx tx, SyncCut.half ⟨r, [bx]⟩ 128 1) ∈ f.trace := by
    rw [htr]
    exact List.mem_append_right _ (List.mem_reverse.2 (List.mem_map.2
      ⟨(r, bx, tx), mem_k23FAll.2 ⟨hr, h1, hbx, htx⟩, rfl⟩))
  obtain ⟨pre, post, tr⟩ := List.append_of_mem hm
  exact ⟨pre, post, tr, genK23_order114_N2 e k23Mem2 run hlink hr h1 hbx tr⟩

/-- CANDIDATE (round 89 F). **The premises of `genK23_hb114_N2` and of `genK23_noRace114` hold
together**: for every base environment `e`, the completion run satisfies `K23LinkB`, and for every
CTA `(r, bx)`, `bx ≥ 1`, and every two of its threads `t`, `tx` there are history positions
`i < ia` and `jr < j`: `ia` is `t`'s `DD:114` arrival and `i` its start segment; `jr` is `tx`'s
`DD:114` return and `j` its tail segment. At those positions the conclusions hold: `HB` at every
cell, and no `DataRace` pair. -/
theorem genK23F_hb114_sat (e : Dist.Launch Unit) :
    ∃ sched f, Run (genK23Launch k23N2Plan (k23N2Env e) k23Mem2 2 2 1 1 1)
        ((genK23Launch k23N2Plan (k23N2Env e) k23Mem2 2 2 1 1 1).initial (itrBool oneMem)) sched f ∧
      K23LinkB 2 f.trace ∧
      ∀ r bx t tx, r < 2 → 1 ≤ bx → bx < 2 + 1 → t < 128 → tx < 128 →
        ∃ ia jr i j,
          (f.history[ia]? >>= Occurrence.event?) = some (genAgent r bx t, SyncCut.half ⟨r, [bx]⟩ 128 0) ∧
          (f.history[jr]? >>= Occurrence.event?) = some (genAgent r bx tx, SyncCut.half ⟨r, [bx]⟩ 128 1) ∧
          (f.history[i]? >>= Occurrence.program?) = some (genAgent r bx t) ∧ i < ia ∧
          (f.history[j]? >>= Occurrence.program?) = some (genAgent r bx tx) ∧ jr < j ∧
          (∀ p, HB (genK23Launch k23N2Plan (k23N2Env e) k23Mem2 2 2 1 1 1) f.history p i j) ∧
          ¬ ∃ x y p k k' m m', f.history[i]? = some x ∧ f.history[j]? = some y ∧
            x.access p k m ∧ y.access p k' m' ∧ (k.writes = Bool.true ∨ k'.writes = Bool.true) ∧
            ¬ Mode.AtomicFor x.owner y.owner m m' ∧
            ¬ HB (genK23Launch k23N2Plan (k23N2Env e) k23Mem2 2 2 1 1 1) f.history p i j := by
  obtain ⟨sched, f, run, htr, -, -, -, hpos, -, hfin⟩ := genK23F_phaseC e k23FAll k23FAll_nodup (fun x hx => hx)
  have hlink : K23LinkB 2 f.trace := by rw [htr]; exact genK23F_linkB
  refine ⟨sched, f, run, hlink, fun r bx t tx hr h1 hbx ht htx => ?_⟩
  obtain ⟨i, ia, hlt, hi, hia⟩ := hpos (r, bx, t) (mem_k23FAll.2 ⟨hr, h1, hbx, ht⟩)
  obtain ⟨jr, j, hlt', hjr, hj⟩ := hfin (r, bx, tx) (mem_k23FAll.2 ⟨hr, h1, hbx, htx⟩)
  exact ⟨ia, jr, i, j, hia, hjr, hi, hlt, hj, hlt',
    fun p => genK23_hb114_N2 e k23Mem2 run hlink hr h1 hbx ht htx hia hjr hi hlt hj hlt' p,
    genK23_noRace114 _ _ k23Mem2 k23N2_hN k23N2_sizes (k23Plan_sat 2 1 1) (by norm_num) (k23N2_roster_sat e k23Mem2)
      k23N2_itrOneRange run hlink hr h1 hbx ht htx hia hjr hi hlt hj hlt'⟩

#axiomsClean k23F_seg_frame
#axiomsClean k23F_seg_hist
#axiomsClean k23F_hist_event
#axiomsClean k23F_get_ext
#axiomsClean k23F_bind_ext
#axiomsClean k23F_half0_noWrite
#axiomsClean genK23F_arrive
#axiomsClean genK23F_return
#axiomsClean k23F_tail1_run
#axiomsClean k23F_tail1_walk
#axiomsClean genK23F_tail1_seg
#axiomsClean genK23F_finish
#axiomsClean k23FAll_nodup
#axiomsClean mem_k23FAll
#axiomsClean k23FAg_inj
#axiomsClean k23FAg_ne
#axiomsClean k23F_start
#axiomsClean k23F_val_snoc_arr
#axiomsClean k23F_val_arrs
#axiomsClean k23F_val_rets
#axiomsClean k23FAll_count
#axiomsClean k23F_init0
#axiomsClean k23F_count128
#axiomsClean k23F_pos_lt
#axiomsClean k23FArrPos_ext
#axiomsClean genK23F_phaseA
#axiomsClean k23FRetPos_ext
#axiomsClean genK23F_phaseB
#axiomsClean k23FFinPos_ext
#axiomsClean genK23F_phaseC
#axiomsClean genK23F_N2_complete
#axiomsClean k23F_filter_self
#axiomsClean k23F_own_map
#axiomsClean genK23F_linkB
#axiomsClean genK23F_order114_sat
#axiomsClean genK23F_hb114_sat
#print axioms genK23F_N2_complete
#print axioms genK23F_order114_sat
#print axioms genK23F_hb114_sat

end VeriTile.Bench.DeepEP.GeneratedK23
