import bench.tilelang.deepep_v1.GeneratedK23Wit

/-! # #2597 K23, round 89D: the `rosters` field of the CTAs `bx ≥ 1`, and its join with CTA 0

UNSIGNED, CANDIDATE, NO CLAIM. It states no ledger result, changes no signed statement and no
frozen definition, and changes no earlier statement: every declaration here is new.

**Every program state of a CTA `bx ≥ 1` thread, at every memory.** The three stages are
- the start (`K23BRdyD … 0`);
- after the `DD:114` arrival (`K23BS1D`): `DD:114` at the head of the tail `(bxRestW tx).drop 3`,
  thread count 128, barrier phase 1;
- after the `DD:114` return (`K23BS2D`): the tail alone.

`genK23_rdy_nextD`: from stage `n`, at every memory, the next step is `.finish` or the singleton
group of `SyncCut.half ⟨r, [bx]⟩ 128 n`, with every continuation at stage `n + 1`; stage 2 always
finishes. The start step is memory-independent in this form because the start walk runs the
channel loop and stops at the `DD:114` leaf (`genK23_startB_walk`), and the channel loop binds
neither the thread-count name nor the phase name (`WalkFacts.stmtFx_names`). If the walk fails at
some memory, the step is `.finish`. No memory premise is needed.

**The link without a memory premise.** `genK23_linkBD`: in every run, from every initial memory,
the entries of a CTA `bx ≥ 1` thread are a prefix of `k23SegB r bx tx`. (Round 89A's
`genK23_linkB_S` states the same prefix under the input premises `hb`, `hx` and `σ₀.numRanks = N`.
This module does not use it.)

**The roster discipline.**
- `genK23_bxRestRosterD`: `K23BxRestRoster` holds under `K23Sizes` and `K23Roster`.
- `genK23_rostersJD`: the roster discipline of the whole trace of a run follows from that of its
  CTA 0 entries.
- `k23Wrap_soundLaunch_reachD`: `k23Wrap_soundLaunch_reach` with `hros` narrowed to the CTA 0
  entries; `k23Wrap_soundLaunch_reachGD` is the same on `k23EnvG N e`, with no `K23Roster` premise.
- `genK23_rosters_rangeD` and `genK23_rosters_rangeGD`: the whole-trace discipline in every run
  from a `K23Range` memory, with the CTA 0 part from `genK23_cta0_rosters_range_closed` and
  `genK23_cta0_rosters_rangeG_closed`.

Not proved: the CTA 0 discipline from an arbitrary initial memory. So the `rosters` field itself
(all initial memories) still needs `hros0`.
-/

namespace VeriTile.Bench.DeepEP.GeneratedK23
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.ReachWrap

/-! ## The stages of a CTA `bx ≥ 1` thread -/

/-- Round 89D. The stage after the `DD:114` arrival: `DD:114` heads the tail, the thread count
is 128 and the barrier phase is 1. -/
def K23BS1D (tx : Nat) (q : Cursor) : Prop :=
  q.todo = sync :: (bxRestW tx).drop 3 ∧ q.signals = [] ∧ q.pending = none ∧ q.terminal = none ∧
    SyncCut.threadsOf q.names = .ok 128 ∧ SyncCut.phaseOf q.names = .ok 1

/-- Round 89D. The stage after the `DD:114` return: the `DD:115`–`DD:117` tail alone. -/
def K23BS2D (tx : Nat) (q : Cursor) : Prop :=
  q.todo = (bxRestW tx).drop 3 ∧ q.signals = [] ∧ q.pending = none ∧ q.terminal = none

/-- Round 89D. Stage `n` of a program state of agent `a`: its start for `n = 0`, `K23BS1D` for
`n = 1`, `K23BS2D` from `n = 2` on. -/
def K23BRdyD (l : Dist.Launch (Except String Cursor)) (a : Agent) (tx : Nat) :
    Nat → Except String Cursor → Prop
  | 0, pc => l.start a = some pc
  | 1, pc => ∃ q, pc = .ok q ∧ K23BS1D tx q
  | _ + 2, pc => ∃ q, pc = .ok q ∧ K23BS2D tx q

theorem k23D_threadsOf_cons (v : Expr.Scalar) (ns : List (Name × Expr.Scalar)) :
    SyncCut.threadsOf ((SyncCut.phaseName, v) :: ns) = SyncCut.threadsOf ns := rfl

/-- Round 89D. The channel loop binds neither barrier name. -/
theorem k23D_chan_noBind (tx : Nat) :
    SyncCut.threadsName ∉ Macro.rebinds (chanLoopW tx) ∧ SyncCut.phaseName ∉ Macro.rebinds (chanLoopW tx) := by
  rw [show chanLoopW tx = chanLoopWv (.boolean (WarpOps.elected 32 0 tx)) from rfl]
  generalize WarpOps.elected 32 0 tx = b
  cases b <;> decide

/-- Round 89D. The cursor after the `DD:114` arrival from frame `g` is at stage 1 when `g` has
thread count 128 and phase 0. -/
theorem k23D_s1_of (tx : Nat) {g : Expr.Frame} (hth : SyncCut.threadsOf g.names = .ok 128) :
    K23BS1D tx ((Cursor.start g ((bxRestW tx).drop 3) []).barrierNext sync 0) :=
  ⟨rfl, rfl, rfl, rfl, (k23D_threadsOf_cons _ _).trans hth, rfl⟩

/-- Round 89D. The cursor after the `DD:114` return is at stage 2. -/
theorem k23D_s2_of (tx : Nat) {q : Cursor} (σ : DistState) (hq : q.signals = []) :
    K23BS2D tx ((Cursor.start (q.frame σ) ((bxRestW tx).drop 3) q.signals).barrierNext sync 1) :=
  ⟨rfl, hq, rfl, rfl⟩

/-! ## The next step from each stage, at every memory -/

/-- CANDIDATE (round 89D). **The start step of a CTA `bx ≥ 1` thread at every memory**: it is
`.finish`, or the `DD:114` arrival with continuation the stage-1 cursor of a frame with thread
count 128 and phase 0. -/
theorem genK23_startB_nextD (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    {r bx tx : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1) (htx : tx < 128) {p : Cursor}
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) = some (.ok p)) (σ : DistState) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).next (.ok p) σ = .finish ∨
      ∃ g : Expr.Frame, SyncCut.threadsOf g.names = .ok 128 ∧ SyncCut.phaseOf g.names = .ok 0 ∧
        ((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).next (.ok p) σ =
          .emitGroup ⟨genAgent r bx tx, SyncCut.half ⟨r, [bx]⟩ 128 0, .noValue⟩ []
            (fun _ => .ok ((Cursor.start g ((bxRestW tx).drop 3) []).barrierNext sync 0)) := by
  have hw := genK23_startB_walk plan env σ₀ hN hS hr h1 hbx htx hs σ
  obtain ⟨fr, -, rfl⟩ := genK23_start_eq plan env σ₀ hN hr hbx htx hs
  rw [genK23_program plan env σ₀ hr hbx htx]
  show ((Unroll.walk _ _ _ _).run _ >>= fun fr => Unroll.cutIn _ _ (Nested.resume _ fr.2) fr.1).toOption.getD .finish = _ ∨ _
  rw [hw]
  cases hc : (stmtFx (genArgs N E C T r bx tx).worker (chanLoopW tx) (genLib plan N E C T r bx tx)).run
      (dstFrameB N E C A T r bx tx σ none) with
  | error e => exact .inl rfl
  | ok g =>
    have hnm := stmtFx_names _ _ (chanLoopW tx) _ _ hc
    have hth : SyncCut.threadsOf g.names = .ok 128 := by
      simp only [SyncCut.threadsOf, hnm.lookup (k23D_chan_noBind tx).1]; rfl
    have hph : SyncCut.phaseOf g.names = .ok 0 := by
      simp only [SyncCut.phaseOf, hnm.lookup (k23D_chan_noBind tx).2]; rfl
    have hcut : Unroll.cutIn (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (Nested.resume (Cursor.start (wFrame r bx tx fr)
          (((occ0 :: factsL N E C A T r) ++ [tidL tx]) ++ lanes :: [k23BrW tx]) [])
          (sync :: (bxRestW tx).drop 3 ++ ([] ++ []))) g =
        .ok (.emitGroup ⟨genAgent r bx tx, SyncCut.half ⟨r, [bx]⟩ 128 0, .noValue⟩ []
          (fun _ => .ok ((Cursor.start g ((bxRestW tx).drop 3) []).barrierNext sync 0))) := by
      rw [Unroll.cutIn_resume _ _ _ _ (fun s ss h => by cases h; rfl)]
      show (Cursor.start g ((bxRestW tx).drop 3 ++ ([] ++ [])) []).resolveCut sync
        (genArgs N E C T r bx tx).worker.agent (genArgs N E C T r bx tx).signalRegion = _
      rw [show sync = Cursor.syncThreads from rfl, Cursor.resolveCut_syncThreads, worker_agent, genAgent,
        Cursor.resolveBlockBarrier_thread (threads := 128) (k := 0) hth hph]
      rfl
    refine .inr ⟨g, hth, hph, ?_⟩
    show ((Unroll.walk _ _ _ _).run _ >>= fun fr => Unroll.cutIn _ _ (Nested.resume _ fr.2) fr.1).toOption.getD .finish = _
    rw [hw, hc]
    simp only [ok_bind', Walk.leaf, Unroll.check, hcut]
    exact (congrArg (fun x => (Except.toOption x).getD Next.finish) hcut).trans rfl

/-- CANDIDATE (round 89D). **From stage 1, at every memory, the next event is the `DD:114`
return**, with a stage-2 continuation. -/
theorem genK23_s1_nextD (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1) (htx : tx < 128) {q : Cursor}
    (hq : K23BS1D tx q) (σ : DistState) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).next (.ok q) σ =
      .emitGroup ⟨genAgent r bx tx, SyncCut.half ⟨r, [bx]⟩ 128 1, .noValue⟩ []
        (fun _ => .ok ((Cursor.start (q.frame σ) ((bxRestW tx).drop 3) q.signals).barrierNext sync 1)) := by
  obtain ⟨ht, hsg, hp, hterm, hth, hph⟩ := hq
  rw [genK23_program plan env σ₀ hr hbx htx,
    (program_eq_hides _ _ _ (p := q) (by rw [hsg, ht]; rfl)).2 σ,
    next_at_site (rest := (bxRestW tx).drop 3) σ ht (by rw [hsg]; rfl) hp hterm,
    show sync = Cursor.syncThreads from rfl, Cursor.resolveCut_syncThreads, worker_agent, genAgent,
    Cursor.resolveBlockBarrier_thread (q := Cursor.start (q.frame σ) ((bxRestW tx).drop 3) q.signals)
      (threads := 128) (k := 1) hth hph]
  rfl

/-- CANDIDATE (round 89D). **From stage 2, at every memory, the next step is `.finish`** (the
`DD:115`–`DD:117` tail has no site; `genK23_finishB` at any names). -/
theorem genK23_s2_nextD (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1) (htx : tx < 128) {q : Cursor}
    (hq : K23BS2D tx q) (σ : DistState) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).next (.ok q) σ = .finish := by
  obtain ⟨names, fixed, floats, todo, signals, pending, terminal⟩ := q
  obtain ⟨ht, hsg, hp, hterm⟩ := hq
  simp only at ht hsg hp hterm
  subst ht hsg hp hterm
  rw [genK23_program plan env σ₀ hr hbx htx,
    (program_eq_hides _ _ _ (p := ⟨names, fixed, floats, (bxRestW tx).drop 3, [], none, none⟩) rfl).2 σ]
  show ((Nested.walk _ _ (⟨names, fixed, floats, (bxRestW tx).drop 3, [], none, none⟩ : Cursor) _).run _ >>= fun fr =>
    (Nested.resume (⟨names, fixed, floats, (bxRestW tx).drop 3, [], none, none⟩ : Cursor) fr.2).cutAfter _ _ fr.1).toOption.getD
      .finish = .finish
  unfold Nested.walk
  rw [if_neg (by
    rw [show Macro.anyNestedList (Cursor.site []) (Cursor.code ⟨names, fixed, floats, (bxRestW tx).drop 3, [], none, none⟩) =
      Bool.false from rfl]
    decide)]
  simp only [Nested.flat]
  cases (Cursor.checkedEffect _ _ _ _).run _ <;> rfl

/-- CANDIDATE (round 89D). **The step from stage `n`, at every memory**: `.finish`, or for
`n < 2` the singleton group of `SyncCut.half ⟨r, [bx]⟩ 128 n` with every continuation at stage
`n + 1`. -/
theorem genK23_rdy_nextD (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T)
    {r bx tx : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1) (htx : tx < 128) :
    ∀ (n : Nat) (pc : Except String Cursor) (σ : DistState),
      K23BRdyD (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) tx n pc →
      ((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).next pc σ = .finish ∨
        ∃ K, n < 2 ∧ ((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).next pc σ =
          .emitGroup ⟨genAgent r bx tx, SyncCut.half ⟨r, [bx]⟩ 128 n, .noValue⟩ [] K ∧
          ∀ vs, K23BRdyD (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) tx (n + 1) (K vs)
  | 0, .error e, σ, _ => by
    left
    rw [genK23_program plan env σ₀ hr hbx htx]
    rfl
  | 0, .ok p, σ, hs => by
    have hN : N < int32Limit := by have := hS.2.1; unfold int32Limit; omega
    rcases genK23_startB_nextD plan env σ₀ hN hS hr h1 hbx htx hs σ with h | ⟨g, hth, -, h⟩
    · exact .inl h
    · exact .inr ⟨_, by omega, h, fun _ => ⟨_, rfl, k23D_s1_of tx hth⟩⟩
  | 1, pc, σ, ⟨q, e, hq⟩ => by
    subst e
    exact .inr ⟨_, by omega, genK23_s1_nextD plan env σ₀ hr hbx htx hq σ, fun _ => ⟨_, rfl, k23D_s2_of tx σ hq.2.1⟩⟩
  | _ + 2, pc, σ, ⟨q, e, hq⟩ => by
    subst e
    exact .inl (genK23_s2_nextD plan env σ₀ hr hbx htx hq σ)

/-! ## The run-to-trace link at every memory -/

/-- Round 89D. **The link invariant**: the entries of thread `(r, bx, tx)` are the first `n`
entries of `k23SegB r bx tx`, and its program state is finished, ready at stage `n`, or waiting
to fire the `n`-th half with every continuation at stage `n + 1`. -/
def K23BInvD (l : Dist.Launch (Except String Cursor)) (r bx tx : Nat) (c : Config (Except String Cursor)) : Prop :=
  ∃ n, n ≤ 2 ∧ ownOf (genAgent r bx tx) c.trace = (k23SegB r bx tx).take n ∧
    (c.pc (genAgent r bx tx) = none ∨
      (∃ pc, c.pc (genAgent r bx tx) = some (.ready pc) ∧ K23BRdyD l (genAgent r bx tx) tx n pc) ∨
      ∃ K, n < 2 ∧ c.pc (genAgent r bx tx) =
          some (.waiting ⟨genAgent r bx tx, SyncCut.half ⟨r, [bx]⟩ 128 n, .noValue⟩ [] K) ∧
        ∀ vs, K23BRdyD l (genAgent r bx tx) tx (n + 1) (K vs))

theorem genK23_invB_stepD (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) {σI : DistState}
    {r bx tx : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1) (htx : tx < 128)
    {xs : Schedule} {s t : Config (Except String Cursor)} {ch : Choice}
    (r0 : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σI) xs s)
    (st : step (genK23Launch plan env σ₀ N E C A T) s ch t)
    (inv : K23BInvD (genK23Launch plan env σ₀ N E C A T) r bx tx s) :
    K23BInvD (genK23Launch plan env σ₀ N E C A T) r bx tx t := by
  have hN : N < int32Limit := by have := hS.2.1; unfold int32Limit; omega
  have hpend := genK23_pending_nil plan env σ₀ (genK23_grpNT plan env σ₀ hN) r0
  have hreach := run_reach r0
  obtain ⟨n, hn, ho, hx⟩ := inv
  cases st with
  | @segment b pc seg mem atPC code owner access success =>
    have htr : Machine.trace ⟨mem, s.history ++ [.segment b (seg.reads s.mem) (seg.writes s.mem)], s.pending⟩ =
        s.trace := by
      simp [Machine.trace, List.filterMap_append, Occurrence.event?]
    refine ⟨n, hn, by rw [← ho]; exact congrArg _ htr, ?_⟩
    by_cases e : b = genAgent r bx tx
    · subst e
      have hrdy : K23BRdyD (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) tx n pc := by
        rcases hx with h | ⟨pc', h, hp⟩ | ⟨K, -, h, -⟩ <;> rw [atPC] at h <;> cases h
        exact hp
      simp only [Function.update_self]
      rcases genK23_rdy_nextD plan env σ₀ hS hr h1 hbx htx n pc s.mem hrdy with hf | ⟨K, hlt, he, hK⟩
      · exact .inl (by rw [hf]; rfl)
      · exact .inr (.inr ⟨K, hlt, by rw [he]; rfl, hK⟩)
    · show Function.update s.pc _ _ _ = _ ∨ _
      simp only [Function.update_of_ne (Ne.symm e)]
      exact hx
  | @fire b h t' k final values atPC owned events =>
    obtain ⟨hh, -⟩ := FireGroup.k23Shape events
    have htr : Machine.trace final = s.trace ++ (h :: t').map (fun x => (x.actor, x.event)) := by
      rw [Machine.trace, hh, List.filterMap_append]
      simp [Machine.trace, Occurrence.event?, List.filterMap_map]
    have hact : ∀ x ∈ h :: t', x.actor = b :=
      genK23_ownActor_all plan env σ₀ N E C A T b h t' k (hreach.1 b _ atPC)
    by_cases e : b = genAgent r bx tx
    · subst e
      obtain ⟨K, hlt, hw, hK⟩ : ∃ K, n < 2 ∧ s.pc (genAgent r bx tx) =
          some (.waiting ⟨genAgent r bx tx, SyncCut.half ⟨r, [bx]⟩ 128 n, .noValue⟩ [] K) ∧
          ∀ vs, K23BRdyD (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) tx (n + 1) (K vs) := by
        rcases hx with h' | ⟨pc', h', -⟩ | hw <;> [rw [atPC] at h'; rw [atPC] at h'; exact hw] <;> cases h'
      rw [atPC] at hw
      cases hw
      refine ⟨n + 1, by omega, ?_, .inr (.inl ⟨k values, by simp [Function.update_self], hK values⟩)⟩
      show ownOf _ (Machine.trace final) = _
      rw [htr, ownOf_append, ho]
      rcases (by omega : n = 0 ∨ n = 1) with rfl | rfl <;> simp [ownOf, k23SegB]
    · refine ⟨n, hn, ?_, ?_⟩
      · show ownOf _ (Machine.trace final) = _
        rw [htr, ownOf_append, ho]
        have : ownOf (genAgent r bx tx) ((h :: t').map fun x => (x.actor, x.event)) = [] := by
          simp only [ownOf, List.filter_eq_nil_iff]
          intro y hy
          obtain ⟨x, hx', rfl⟩ := List.mem_map.1 hy
          simp [hact x hx', e]
        rw [this, List.append_nil]
      · show Function.update s.pc _ _ _ = _ ∨ _
        simp only [Function.update_of_ne (Ne.symm e)]
        exact hx
  | deliver outstanding =>
    rw [hpend] at outstanding
    simp at outstanding

/-- CANDIDATE (round 89D). **The link invariant holds in every run, from every initial memory.** -/
theorem genK23_invB_runD (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) {σI : DistState}
    {r bx tx : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1) (htx : tx < 128)
    {sched : Schedule} {c : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σI) sched c) :
    K23BInvD (genK23Launch plan env σ₀ N E C A T) r bx tx c := by
  have H : ∀ {s ys f}, Run (genK23Launch plan env σ₀ N E C A T) s ys f → ∀ xs,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σI) xs s →
      K23BInvD (genK23Launch plan env σ₀ N E C A T) r bx tx s →
      K23BInvD (genK23Launch plan env σ₀ N E C A T) r bx tx f := by
    intro s ys f run
    induction run with
    | nil => exact fun _ _ h => h
    | cons st _ ih =>
      exact fun xs r0 h0 => ih (xs ++ [_]) (k23Run_snoc r0 st) (genK23_invB_stepD plan env σ₀ hS hr h1 hbx htx r0 st h0)
  refine H run [] (.nil _) ⟨0, by omega, rfl, ?_⟩
  cases hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) with
  | none => exact .inl (by simp [Launch.initial, hs])
  | some pc => exact .inr (.inl ⟨pc, by simp [Launch.initial, hs], hs⟩)

/-- CANDIDATE (round 89D). **The run-to-trace link of a CTA `bx ≥ 1` thread at every memory.** In
every run, from every initial memory, the entries of thread `(r, bx, tx)`, `bx ≥ 1`, are a prefix
of its two `DD:114` halves `k23SegB r bx tx`. -/
theorem genK23_linkBD (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) {σI : DistState}
    {r bx tx : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1) (htx : tx < 128)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σI) sched f) :
    ownOf (genAgent r bx tx) f.trace <+: k23SegB r bx tx := by
  obtain ⟨n, -, ho, -⟩ := genK23_invB_runD plan env σ₀ hS hr h1 hbx htx run
  rw [ho]
  exact List.take_prefix n _

/-! ## The roster discipline -/

/-- CANDIDATE (round 89D). **The two `DD:114` halves keep the roster discipline** under
`K23Roster`. -/
theorem k23SegB_discD {P : Type} {l : Launch P} {N r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) (hro : K23Roster N l) : RosterDiscipline l (k23SegB r bx tx) := by
  obtain ⟨-, h2⟩ := hro
  obtain ⟨L, hL, nd, len, init, mem⟩ := h2 r bx hr hbx
  have a0 := mem tx htx
  apply RosterDiscipline.of_entries
  intro i hi c hc
  simp [k23SegB] at hi
  interval_cases i
  all_goals
    simp [k23SegB, SyncCut.half, Event.bump?, Trace.arrivals]
  all_goals
    intros
    subst_vars
    simp_all [SyncCut.phaseObject, Counter.IsBarrier]

/-- CANDIDATE (round 89D). **Every trace entry is by a thread of the launch.** -/
theorem genK23_trace_agentD (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {σ : DistState} {sched : Schedule}
    {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f) :
    ∀ y ∈ f.trace, ∃ r bx tx, r < N ∧ bx < N + 1 ∧ tx < 128 ∧ y.1 = genAgent r bx tx := by
  intro y hy
  obtain ⟨o, ho, he⟩ := List.mem_filterMap.1 hy
  cases o with
  | segment => cases he
  | issued b x =>
    simp only [Occurrence.event?, Option.some.injEq] at he
    subst he
    obtain ⟨h, t, k, hp, hx⟩ := (run_reach run).2 _ ho
    have ha := genK23_ownActor_all plan env σ₀ N E C A T b h t k hp x hx
    obtain ⟨pc, hs⟩ := pcReach_started hp
    obtain ⟨r, bx, tx, hr, hbx, htx, rfl⟩ := genK23_start_some hs
    exact ⟨r, bx, tx, hr, hbx, htx, ha⟩
  | delivered a t v => exact absurd rfl (genK23_noDelivered plan env σ₀ hN run _ ho a t v)

/-- Round 89D. **The discipline of a trace holds on the entries of each actor.** (The converse
direction is `RosterDiscipline.of_actors`.) -/
theorem k23D_disc_filter {P : Type} {l : Launch P} {tr : Trace} (d : RosterDiscipline l tr) (x : Agent) :
    RosterDiscipline l (tr.filter fun y => decide (y.1 = x)) := by
  intro pre y post e c hc
  obtain ⟨pre0, post0, rfl, hf⟩ := k23_filter_split e
  have hy : y.1 = x := by
    have hm : y ∈ (pre0 ++ y :: post0).filter (fun y => decide (y.1 = x)) := by rw [e]; simp
    simpa using (List.mem_filter.1 hm).2
  subst hy
  have harr : Trace.arrivals pre y.1 c = Trace.arrivals pre0 y.1 c := by
    rw [← hf]
    simp only [Trace.arrivals, List.countP_filter]
    congr 1
    funext z
    by_cases h : z.1 = y.1 <;> simp [h]
  obtain ⟨bumps, waits⟩ := d pre0 y post0 rfl c hc
  rw [harr]
  refine ⟨fun b hb hcb => ?_, waits⟩
  obtain ⟨ms, m, hr, nd, init, mem, eb, after⟩ := bumps b hb hcb
  refine ⟨ms, m, hr, nd, init, mem, eb, after.imp id fun ⟨m', h⟩ => ⟨m', ?_⟩⟩
  rw [← hf]
  exact List.mem_filter.2 ⟨h, by simp⟩

/-- CANDIDATE (round 89D). **`K23BxRestRoster` holds**, under the size premise `K23Sizes` and the
roster premise `K23Roster`, with no premise on the memory: in every run, from every initial
memory, the entries of the CTAs `bx ≥ 1` keep the roster discipline. -/
theorem genK23_bxRestRosterD (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) :
    K23BxRestRoster plan env σ₀ N E C A T := by
  have hN : N < int32Limit := by have := hS.2.1; unfold int32Limit; omega
  intro s sched f run
  apply RosterDiscipline.of_actors
  intro x
  rw [List.filter_filter]
  by_cases hx : ∃ r bx tx, r < N ∧ 1 ≤ bx ∧ bx < N + 1 ∧ tx < 128 ∧ x = genAgent r bx tx
  · obtain ⟨r, bx, tx, hr, h1, hbx, htx, rfl⟩ := hx
    have e : f.trace.filter (fun y => decide (y.1 = genAgent r bx tx) && restAgent y.1) =
        ownOf (genAgent r bx tx) f.trace := by
      simp only [ownOf]
      congr 1
      funext y
      by_cases h : y.1 = genAgent r bx tx
      · have hb : bx ≠ 0 := by omega
        simp [h, genAgent, restAgent, hb]
      · simp [h]
    rw [e]
    exact (k23SegB_discD hr hbx htx hro).of_prefix (genK23_linkBD plan env σ₀ hS hr h1 hbx htx run)
  · have e : f.trace.filter (fun y => decide (y.1 = x) && restAgent y.1) = [] := by
      rw [List.filter_eq_nil_iff]
      intro y hy
      simp only [Bool.and_eq_true, decide_eq_true_eq, not_and]
      intro he hrest
      obtain ⟨r, bx, tx, hr, hbx, htx, hy1⟩ := genK23_trace_agentD plan env σ₀ hN run y hy
      rw [hy1] at hrest
      have h1 : 1 ≤ bx := by
        rcases Nat.eq_zero_or_pos bx with h0 | h0
        · subst h0; simp [genAgent, restAgent] at hrest
        · exact h0
      exact hx ⟨r, bx, tx, hr, h1, hbx, htx, he ▸ hy1⟩
    rw [e]
    exact RosterDiscipline.of_quiet (by simp)

/-- CANDIDATE (round 89D). **The join**: in a run whose CTA 0 entries keep the roster discipline,
the whole trace keeps it, under `K23Sizes` and `K23Roster`. The CTAs `bx ≥ 1` part is
`genK23_bxRestRosterD`; every entry is by a CTA 0 or a CTA `bx ≥ 1` thread
(`genK23_trace_agentD`). -/
theorem genK23_rostersJD (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T))
    {σ : DistState} {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (h0 : RosterDiscipline (genK23Launch plan env σ₀ N E C A T) (f.trace.filter fun y => cta0Agent y.1)) :
    RosterDiscipline (genK23Launch plan env σ₀ N E C A T) f.trace := by
  have hN : N < int32Limit := by have := hS.2.1; unfold int32Limit; omega
  have hrest := genK23_bxRestRosterD plan env σ₀ hS hro σ sched f run
  apply RosterDiscipline.of_actors
  intro x
  have sub : ∀ (p : Agent → Bool), p x = Bool.true →
      (f.trace.filter fun y => p y.1).filter (fun y => decide (y.1 = x)) = f.trace.filter fun y => decide (y.1 = x) := by
    intro p hp
    rw [List.filter_filter]
    congr 1
    funext y
    by_cases h : y.1 = x
    · simp [h, hp]
    · simp [h]
  cases hc : cta0Agent x
  · cases hr : restAgent x
    · have e : f.trace.filter (fun y => decide (y.1 = x)) = [] := by
        rw [List.filter_eq_nil_iff]
        intro y hy he
        simp only [decide_eq_true_eq] at he
        obtain ⟨r, bx, tx, -, -, -, hy1⟩ := genK23_trace_agentD plan env σ₀ hN run y hy
        rw [← he, hy1] at hc hr
        cases bx <;> simp [genAgent, cta0Agent, restAgent] at hc hr
      rw [e]
      exact RosterDiscipline.of_quiet (by simp)
    · rw [← sub _ hr]
      exact k23D_disc_filter hrest x
  · rw [← sub _ hc]
    exact k23D_disc_filter h0 x

/-- CANDIDATE, NO CLAIM (round 89D). **`k23Wrap_soundLaunch_reach` with `hros` narrowed to the
CTA 0 entries**: under `K23Sizes` and `K23Roster`, the CTAs `bx ≥ 1` part of `rosters` is proved
(`genK23_bxRestRosterD`), so only the CTA 0 discipline `hros0` stays a hypothesis. -/
theorem k23Wrap_soundLaunch_reachD (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hg : K23GridRank env N) (hS : K23Sizes N E C A T)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T))
    (hros0 : ∀ s sched f, Run (genK23Launch plan env σ₀ N E C A T)
      ((genK23Launch plan env σ₀ N E C A T).initial s) sched f →
      RosterDiscipline (genK23Launch plan env σ₀ N E C A T) (f.trace.filter fun y => cta0Agent y.1)) :
    SoundLaunch (k23WrapLaunch plan env σ₀ N E C A T) :=
  k23Wrap_soundLaunch_reach plan env σ₀ hg fun s sched f run =>
    genK23_rostersJD plan env σ₀ hS hro run (hros0 s sched f run)

/-- CANDIDATE, NO CLAIM (round 89D). **`k23Wrap_soundLaunch_reachD` on the environment
`k23EnvG N e`**, where `K23Roster` holds (`k23_rosterG_sat`): only `hros0` stays a hypothesis. -/
theorem k23Wrap_soundLaunch_reachGD (plan : Ops.FillPlan) (e : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hg : K23GridRank (k23EnvG N e) N) (hS : K23Sizes N E C A T)
    (hros0 : ∀ s sched f, Run (genK23Launch plan (k23EnvG N e) σ₀ N E C A T)
      ((genK23Launch plan (k23EnvG N e) σ₀ N E C A T).initial s) sched f →
      RosterDiscipline (genK23Launch plan (k23EnvG N e) σ₀ N E C A T) (f.trace.filter fun y => cta0Agent y.1)) :
    SoundLaunch (k23WrapLaunch plan (k23EnvG N e) σ₀ N E C A T) :=
  k23Wrap_soundLaunch_reachD plan (k23EnvG N e) σ₀ hg hS (k23_rosterG_sat plan e σ₀ N E C A T) hros0

/-- CANDIDATE (round 89D). **The whole-trace roster discipline in every run from a `K23Range`
memory**: the CTA 0 part is `genK23_cta0_rosters_range_closed`, the join `genK23_rostersJD`. -/
theorem genK23_rosters_rangeD (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState} (hR : K23Range N E A B σ)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f) :
    RosterDiscipline (genK23Launch plan env σ₀ N E C A T) f.trace := by
  have hN : N < int32Limit := by have := hS.2.1; unfold int32Limit; omega
  exact genK23_rostersJD plan env σ₀ hS hro run
    (genK23_cta0_rosters_range_closed plan env σ₀ hN hS hP hNE hro hR run)

/-- CANDIDATE (round 89D). **`genK23_rosters_rangeD` on the environment `k23EnvG N e`**, where
`K23Roster` holds (`k23_rosterG_sat`). -/
theorem genK23_rosters_rangeGD (plan : Ops.FillPlan) (e : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E)
    {σ : DistState} (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan (k23EnvG N e) σ₀ N E C A T)
      ((genK23Launch plan (k23EnvG N e) σ₀ N E C A T).initial σ) sched f) :
    RosterDiscipline (genK23Launch plan (k23EnvG N e) σ₀ N E C A T) f.trace := by
  have hN : N < int32Limit := by have := hS.2.1; unfold int32Limit; omega
  exact genK23_rostersJD plan (k23EnvG N e) σ₀ hS (k23_rosterG_sat plan e σ₀ N E C A T) run
    (genK23_cta0_rosters_rangeG_closed plan e σ₀ hN hS hP hNE hR run)

#axiomsClean k23D_threadsOf_cons
#axiomsClean k23D_chan_noBind
#axiomsClean k23D_s1_of
#axiomsClean k23D_s2_of
#axiomsClean genK23_startB_nextD
#axiomsClean genK23_s1_nextD
#axiomsClean genK23_s2_nextD
#axiomsClean genK23_rdy_nextD
#axiomsClean genK23_invB_stepD
#axiomsClean genK23_invB_runD
#axiomsClean genK23_linkBD
#axiomsClean k23SegB_discD
#axiomsClean genK23_trace_agentD
#axiomsClean k23D_disc_filter
#axiomsClean genK23_bxRestRosterD
#axiomsClean genK23_rostersJD
#axiomsClean k23Wrap_soundLaunch_reachD
#axiomsClean k23Wrap_soundLaunch_reachGD
#axiomsClean genK23_rosters_rangeD
#axiomsClean genK23_rosters_rangeGD
#print axioms genK23_linkBD
#print axioms genK23_bxRestRosterD
#print axioms genK23_rostersJD
#print axioms k23Wrap_soundLaunch_reachD
#print axioms k23Wrap_soundLaunch_reachGD
#print axioms genK23_rosters_rangeD
#print axioms genK23_rosters_rangeGD

end VeriTile.Bench.DeepEP.GeneratedK23
