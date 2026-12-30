import bench.tilelang.deepep_v1.GeneratedK27Launch

/-! # #2597 K27: where the scan threads of the generated launch stop (non-vacuity, owner list 83 item 4d)

UNSIGNED, CANDIDATE, NO CLAIM.

- `scan_walk_fails`: the nested walk of the scan arm (`DC:41`–`DC:69`, patched 45–73) fails in
  every frame, for every check, continuation and library. Every statement before `DC:52` is a
  plain segment statement, so the walk either fails inside that prefix or reaches `DC:52`, which
  it refuses with `Nested.loopRefusal` (`genK27_dc52_refused`). Whichever happens, no walk
  through the scan arm completes. So a scan thread whose start walk selects the scan arm takes
  no step: its start segment fails (the segment's `run` is `none`). The initial configuration is
  then a `Fault` for every `N ≥ 1` and `C ≥ 1` (round 6 proved this as
  `GeneratedK27Clear.genK27_initial_fault`, a model gap of the front end, not a kernel finding).
  Round 8: these Nested-cursor theorems still hold, but since #2946/#2956 the launch runs
  `Unroll.program` from `frameW`/`genBodyW` and walks `DC:52` iteration by iteration, so they no
  longer describe the launch's scan threads, and `genK27_initial_fault` is withdrawn from the build
  (not refuted).

- `genK27_scan_start_fails`: from the start cursor of a scan CTA (`b > 0`), the launch facts run,
  `DC:35` selects the scan arm, and the walk fails, so a scan thread takes no step.
- `genK27_cta0_first_event`, `genK27_cta0_steps` (non-vacuity for CTA 0 on `genK27Launch` itself):
  every thread of CTA `0` starts, and in every state its next event from the start cursor is the
  `DC:36` arrival, a singleton group of the thread (`BlocksCut.half` at phase `0`, key `0`,
  `T N` arrivals). `name_beq` turns the `Name` tests of the frame lookups into decisions.

Not proved here (`GeneratedK27Clear` proves the CTA-0 steps from the `DC:36` return to patched 40): where in the scan-arm prefix each
scan thread's walk fails. -/

namespace VeriTile.Bench.DeepEP.GeneratedK27Start
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.GeneratedK27

/-- `Name` equality as a decision, so `simp +decide` settles the frame lookups of literal names. -/
theorem name_beq (a b : Name) : (a == b) = decide (a = b) := by
  by_cases h : a = b <;> simp [h]

theorem seq_err {A : Fx} {W : Walk} (h : ∀ g, ∃ e, W.run g = .error e) (f : Expr.Frame) :
    ∃ e, (Walk.seq A W).run f = .error e := by
  simp only [Walk.seq]
  cases A.run f with
  | error e => exact ⟨e, rfl⟩
  | ok g => exact h g

theorem scan_walk_fails (ctx : Worker) (chk : List Statement → Expr.Frame → Except String Unit)
    (after : List Statement) (K : Walk) (lib : Ops.Library) :
    ∀ f, ∃ e, (Nested.walkL ctx [] chk k27Scan after K lib).run f = .error e := by
  simp only [k27Scan, Nested.walkL, Nested.walkS, Nested.plain, List.cons_append, List.nil_append]
  simp +decide only [Cursor.site, Macro.anyNested, Macro.anyNestedList, if_false, if_true, Bool.false_eq_true, Bool.or_false]
  repeat (first | exact fun f => ⟨_, rfl⟩ | refine seq_err ?_)

open private assign binary intOf from VeriTile.TileLang.DSL.Expr in
/-- UNSIGNED, CANDIDATE. **A scan-CTA thread takes no step**: from the start cursor of any CTA
`b > 0`, the launch facts run, `DC:35` selects the scan arm, and the walk fails
(`scan_walk_fails`), so the start segment cannot run. -/
theorem genK27_scan_start_fails (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library) {N C M r b tx : Nat} (hb : 0 < b) (hcount : threadsOf N * N < 2 ^ 31)
    (hN : 32 * N < 2 ^ 31) (hC : C < 2 ^ 31) (hM : M < 2 ^ 31) (htx : tx < 2 ^ 31) (σ σ' : DistState) :
    ∃ e, (Nested.walk ctx layout (Cursor.start (frame0 N C M r b σ') (genBodyL N C M tx) []) lib).run
      ((Cursor.start (frame0 N C M r b σ') (genBodyL N C M tx) []).frame σ) = .error e := by
  have hT : threadsOf N < 2 ^ 31 := by unfold threadsOf; omega
  have hN' : N < 2147483648 := by omega
  have hC' : C < 2147483648 := by omega
  have hM' : M < 2147483648 := by omega
  have ht' : tx < 2147483648 := by omega
  have hT' : threadsOf N < 2147483648 := by omega
  have hc' : threadsOf N * N < 2147483648 := by omega
  unfold Nested.walk
  rw [if_pos (by rfl)]
  simp only [Cursor.start, genBodyL, fact, SyncCut.declareThreads, BlocksCut.declare, tidL,
    List.cons_append, List.nil_append, Nested.walkL, Nested.walkS, Nested.plain]
  simp +decide only [Cursor.site, Macro.anyNested, Macro.anyNestedList, if_false, if_true,
    Bool.false_eq_true, Bool.or_false, Bool.or_true, Bool.true_or]
  simp +decide [Walk.seq, Walk.cond, LocalWord.writeback, Exec.stmtFx, Exec.stepFx, Fx.seq, Fx.ok,
    Expr.step, Expr.eval, assign, Cursor.frame, frame0, tensors, bind, Except.bind, pure,
    Except.pure, List.lookup, bx0, hN', hC', hM', ht', hT', hc', hb.ne', name_beq,
    BlocksCut.countName, BlocksCut.keyName, SyncCut.threadsName, binary, intOf]
  have hb0 : ((b : Int) == 0) = Bool.false := by simp; omega
  simp only [hb0]
  exact scan_walk_fails _ _ _ _ _ _

open private assign binary intOf from VeriTile.TileLang.DSL.Expr in
/-- UNSIGNED, CANDIDATE. **A CTA-0 thread takes its first step**: from the start cursor, the
launch facts run, `DC:35` selects the clear arm, and the next event is the `DC:36` arrival
(`BlocksCut.half` at phase `0`, key `0`, `T N` arrivals), a singleton group of the thread. -/
theorem genK27_cta0_first_event (plan : Ops.FillPlan) {N C M r tx : Nat} (hr : r < N)
    (hcount : threadsOf N * N < 2 ^ 31)
    (hN : 32 * N < 2 ^ 31) (hC : C < 2 ^ 31) (hM : M < 2 ^ 31) (htx : tx < 2 ^ 31) (σ σ' : DistState) :
    ∃ k, (Nested.program (genArgs N C M r 0 tx).worker (genArgs N C M r 0 tx).signalRegion
      (genLib plan N C M r 0 tx)).next (.ok (Cursor.start (frame0 N C M r 0 σ') (genBodyL N C M tx) [])) σ =
        .emitGroup ⟨genAgent r 0 tx, BlocksCut.half Bool.false 0 (threadsOf N * N) 0, .noValue⟩ [] k := by
  have hT : threadsOf N < 2 ^ 31 := by unfold threadsOf; omega
  have hN' : N < 2147483648 := by omega
  have hC' : C < 2147483648 := by omega
  have hM' : M < 2147483648 := by omega
  have ht' : tx < 2147483648 := by omega
  have hT' : threadsOf N < 2147483648 := by omega
  have hc' : threadsOf N * N < 2147483648 := by omega
  have hpos : 0 < threadsOf N * N := Nat.mul_pos (by unfold threadsOf; omega) (by omega)
  have h1 : (0 : Int) ≤ (threadsOf N : Int) * (N : Int) := by positivity
  have h2 : ((threadsOf N : Int) * (N : Int)).toNat = threadsOf N * N := by
    rw [← Int.natCast_mul, Int.toNat_natCast]
  have hag : (genArgs N C M r 0 tx).worker.agent = genAgent r 0 tx := by
    rw [ScaleArgs.worker_agent, genArgs_agent]
  show ∃ k, (((Nested.walk _ _ _ _).run _ >>= fun fr =>
      (Nested.resume _ fr.2).cutAfter _ _ fr.1).toOption.getD .finish) = _
  unfold Nested.walk
  rw [if_pos (by rfl)]
  simp only [Cursor.start, genBodyL, fact, SyncCut.declareThreads, BlocksCut.declare, tidL,
    List.cons_append, List.nil_append, Nested.walkL, Nested.walkS, Nested.plain, k27Clear,
    Cursor.rendezvousCall]
  simp +decide only [Cursor.site, Macro.anyNested, Macro.anyNestedList, if_false, if_true,
    Bool.false_eq_true, Bool.or_false, Bool.or_true, Bool.true_or]
  simp +decide [Walk.seq, Walk.cond, Walk.leaf, LocalWord.writeback, Exec.stmtFx, Exec.stepFx, Fx.seq, Fx.ok,
    Expr.step, Expr.eval, assign, Cursor.frame, frame0, tensors, bind, Except.bind, pure,
    Except.pure, List.lookup, bx0, hN', hC', hM', ht', hT', hc', name_beq,
    BlocksCut.countName, BlocksCut.keyName, SyncCut.threadsName, binary, intOf, Nested.check,
    Nested.resume, Cursor.cutAfter, Cursor.rest, Cursor.resolveCut, Cursor.resolveRendezvous,
    Cursor.rendezvousSite, hag, genAgent, barrierView, BlocksCut.natOf, BlocksCut.countOf,
    BlocksCut.phaseOf, BlocksCut.peers, BlocksCut.Site.nextRelease, BlocksCut.wordsOf, Agent.rankOf,
    hr, hpos, Cursor.start, h1, h2, BlocksCut.roundEvent_eq _ _ _ _ _ hpos]
  exact ⟨_, rfl⟩

open private assign binary intOf lookupView integer narrow from VeriTile.TileLang.DSL.Expr in
/-- UNSIGNED, CANDIDATE. **A CTA-0 thread takes its first step on the generated start** (#2804 P12, loop-walk program): from the start cursor
(exchange cells bound, counter start `occ0`), the
launch facts run, `DC:35` selects the clear arm, and the next event is the `DC:36` arrival
(`BlocksCut.half` at phase `0`, key `0`, `T N` arrivals), a singleton group of the thread. -/
theorem genK27_cta0_first_eventW (plan : Ops.FillPlan) {N C M r tx : Nat} (hr : r < N)
    (hcount : threadsOf N * N < 2 ^ 31)
    (hN : 32 * N < 2 ^ 31) (hC : C < 2 ^ 31) (hM : M < 2 ^ 31) (htx : tx < 2 ^ 31) (σ σ' : DistState) :
    ∃ k, (Unroll.program (genArgs N C M r 0 tx).worker (genArgs N C M r 0 tx).signalRegion
      (genLib plan N C M r 0 tx)).next (.ok (Cursor.start (frameW N C M r 0 tx σ') (genBodyW N C M tx) [])) σ =
        .emitGroup ⟨genAgent r 0 tx, BlocksCut.half Bool.false 0 (threadsOf N * N) 0, .noValue⟩ [] k := by
  have hT : threadsOf N < 2 ^ 31 := by unfold threadsOf; omega
  have hN' : N < 2147483648 := by omega
  have hC' : C < 2147483648 := by omega
  have hM' : M < 2147483648 := by omega
  have ht' : tx < 2147483648 := by omega
  have hT' : threadsOf N < 2147483648 := by omega
  have hc' : threadsOf N * N < 2147483648 := by omega
  have hpos : 0 < threadsOf N * N := Nat.mul_pos (by unfold threadsOf; omega) (by omega)
  have h1 : (0 : Int) ≤ (threadsOf N : Int) * (N : Int) := by positivity
  have h2 : ((threadsOf N : Int) * (N : Int)).toNat = threadsOf N * N := by
    rw [← Int.natCast_mul, Int.toNat_natCast]
  have hag : (genArgs N C M r 0 tx).worker.agent = genAgent r 0 tx := by
    rw [ScaleArgs.worker_agent, genArgs_agent]
  show ∃ k, (((Unroll.walk _ _ _ _).run _ >>= fun fr =>
      Unroll.cutIn _ _ (Nested.resume _ fr.2) fr.1).toOption.getD .finish) = _
  unfold Unroll.walk
  rw [if_pos (by rfl)]
  simp only [Cursor.start, genBodyW, occ0, fact, SyncCut.declareThreads, BlocksCut.declare, tidL,
    List.cons_append, List.nil_append, Unroll.walkL, Unroll.walkS, Unroll.plain, k27Clear,
    Cursor.rendezvousCall]
  simp +decide only [Unroll.stop, Unroll.unitHead?, Unroll.dynamic?, Cursor.site, Macro.anyNested, Macro.anyNestedList, if_false, if_true,
    Bool.false_eq_true, Bool.or_false, Bool.or_true, Bool.true_or]
  simp +decide [Walk.seq, Walk.cond, Walk.leaf, LocalWord.writeback, Exec.stmtFx, Exec.stepFx, Fx.seq, Fx.ok,
    Expr.step, Expr.eval, assign, lookupView, integer, narrow, Expr.subscripts, Expr.Region.select,
    Expr.denseAxes, WarpShuffle.occurrenceName, WarpShuffle.exchangeName, Cursor.frame, frameW, bindW, WarpShuffle.bindings, frame0, tensors, bind, Except.bind, pure,
    Except.pure, List.lookup, bx0, hN', hC', hM', ht', hT', hc', name_beq,
    BlocksCut.countName, BlocksCut.keyName, SyncCut.threadsName, binary, intOf, Unroll.check, Unroll.cutIn, Unroll.unitHead?,
    Nested.resume, Cursor.cutAfter, Cursor.rest, Cursor.resolveCut, Cursor.resolveRendezvous,
    Cursor.rendezvousSite, hag, genAgent, barrierView, BlocksCut.natOf, BlocksCut.countOf,
    BlocksCut.phaseOf, BlocksCut.peers, BlocksCut.Site.nextRelease, BlocksCut.wordsOf, Agent.rankOf,
    hr, hpos, Cursor.start, h1, h2, BlocksCut.roundEvent_eq _ _ _ _ _ hpos]
  exact ⟨_, rfl⟩

/-- UNSIGNED, CANDIDATE. **Non-vacuity for CTA 0 on `genK27Launch` itself**: every thread of
CTA `0` of every rank starts, and from its start cursor its next event, in every state, is the
`DC:36` arrival. -/
theorem genK27_cta0_steps (plan : Ops.FillPlan) (env : Dist.Launch Unit) {σ₀ : DistState}
    {N C M r tx : Nat} (hr : r < N) (hN : 32 * N < int32Limit) (hC : C + 1 < int32Limit)
    (htx : tx < threadsOf N) (hσ : σ₀.numRanks = N) (hcount : threadsOf N * N < 2 ^ 31)
    (hM : M < 2 ^ 31) (hck : K27Check N C M) :
    (genK27Launch plan env σ₀ N C M).start (genAgent r 0 tx) =
        some (.ok (Cursor.start (frameW N C M r 0 tx σ₀) (genBodyW N C M tx) [])) ∧
    ∀ σ, ∃ k, ((genK27Launch plan env σ₀ N C M).program (genAgent r 0 tx)).next
        (.ok (Cursor.start (frameW N C M r 0 tx σ₀) (genBodyW N C M tx) [])) σ =
      .emitGroup ⟨genAgent r 0 tx, BlocksCut.half Bool.false 0 (threadsOf N * N) 0, .noValue⟩ [] k := by
  refine ⟨genK27_start plan env hck hr hN hC (Nat.zero_le _) htx hσ, fun σ => ?_⟩
  rw [genK27_program plan env σ₀ hr (Nat.zero_le _) htx]
  unfold int32Limit at hN hC
  have ht : tx < 2 ^ 31 := by unfold threadsOf at htx; omega
  exact genK27_cta0_first_eventW plan hr hcount hN (by omega) hM ht σ σ₀

#axiomsClean genK27_scan_start_fails
#axiomsClean genK27_cta0_first_event
#axiomsClean genK27_cta0_first_eventW
#axiomsClean genK27_cta0_steps
#print axioms genK27_scan_start_fails
#print axioms genK27_cta0_steps
#axiomsClean seq_err
#axiomsClean scan_walk_fails
#print axioms scan_walk_fails

end VeriTile.Bench.DeepEP.GeneratedK27Start
