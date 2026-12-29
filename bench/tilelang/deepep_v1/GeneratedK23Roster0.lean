import bench.tilelang.deepep_v1.GeneratedK23Roster

/-! # #2597 K23, round 90D: the CTA 0 rosters at every initial memory, and `rosters` without `hros0`

UNSIGNED, CANDIDATE, NO CLAIM. It states no ledger result, changes no signed statement and no
frozen definition, and changes no earlier statement: every declaration here is new.

**The CTA 0 walk at every memory.** Round 89D classified every program state of a CTA `bx ≥ 1`
thread as "`.finish` or the walked event". This module does the same for CTA 0. `UWalkR0` is
`UWalkYP` with no premise: at every memory, the next step is `.finish` or the walked event.
`Run.k23_ownWalkR0` is its run-to-trace link, and it holds from every initial memory. The CTA 0
chain of rounds 12–21 read memory at three places only, and each now either runs or finishes the
thread:
- `DD:66`: if `num_tokens_per_rank[tx]` holds no integer, the hoisted read fails
  (`v66_errR0`, `genK23_dd66_finR0`).
- `DD:68`, in each iteration: if the cell holds no integer, the read fails (`v68_errR0`). If its
  int32 truncation is `-2^31`, the scope replay is refused, because the replayed literal `2^31` is
  outside int32 (`rb68_errR0`, `scope68_errR0`). See `k23R0_bad68`, `walkS_dyn68_errR0`, `c67_errR0`,
  `cIt_errR0`, `genK23_dd67_finR0` and `genK23_dd68_finR0`.
- `DD:73`–`DD:86`: the segment fails, or it leaves a frame whose names are the cursor's with
  bindings of `i` and `sum` in front (`WalkFacts.stmtsFx_names`). Then the thread count, the
  phase and `Names91` are unchanged, and the `DD:87` arrival and return and the round 16 walk
  `genK23_uwalk99` follow on that frame (`genK23_sync87_arriveR0`, `genK23_sync87_returnR0`,
  `names91_R0`, `genK23_uwalk87R0`).

So `genK23_uwalk5R0` needs no memory premise. `genK23_cta0_link5R0` gives a prefix of `k23Own5` in
every run from every initial memory, and `genK23_cta0_rostersR0` gives the CTA 0 discipline with no
`hSeg`, `K23Range` or input premise.

**`rosters` without `hros` or `hros0`.**
- `genK23_rostersR0`: the whole-trace discipline in every run from every initial memory.
- `k23Wrap_soundLaunch_reachR0`: `k23Wrap_soundLaunch_reachD` with no `hros0`. It adds the
  non-memory premises `K23Plan plan N C` and `N ≤ E`, which the CTA 0 walk uses.
- `k23Wrap_soundLaunch_reachGR0`: the same on `k23EnvG N e`, with no `K23Roster`.
-/

set_option linter.unusedSimpArgs false

namespace VeriTile.Bench.DeepEP.GeneratedK23
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.ReachWrap

/-! ## A walk with no memory premise: at every memory, `.finish` or the walked event -/

/-- Round 90D. **A walk of one agent's own events at every memory.** From program state `pc`, at
every memory, the next step is `.finish` or a singleton group of the agent's own whose trace entry
is the head of the list (never a transfer initiation), and every continuation walks the rest. -/
inductive UWalkR0 {P : Type} (l : Launch P) (a : Agent) : P → Trace → Prop
  | nil (pc : P) : UWalkR0 l a pc []
  | cons {pc : P} {y : Agent × Event} {tr : Trace} (hni : ∀ t, y.2 ≠ .initiate t)
      (h : ∀ σ, (l.program a).next pc σ = .finish ∨
        ∃ e k, (l.program a).next pc σ = .emitGroup e [] k ∧ e.actor = a ∧ (e.actor, e.event) = y)
      (tail : ∀ σ e k vs, (l.program a).next pc σ = .emitGroup e [] k → UWalkR0 l a (k vs) tr) :
      UWalkR0 l a pc (y :: tr)
  | stop {pc : P} {tr : Trace} (hf : ∀ σ, (l.program a).next pc σ = .finish) : UWalkR0 l a pc tr

/-- Round 90D. A walk under no memory premise is a walk at every memory. -/
theorem UWalk.toR0 {P : Type} {l : Launch P} {a : Agent} {pc : P} {tr : Trace}
    (w : UWalk l a (fun _ => True) pc tr) : UWalkR0 l a pc tr := by
  induction w with
  | nil pc => exact .nil pc
  | cons hni h _ ih => exact .cons hni (fun σ => .inr (h σ trivial)) (fun σ e k vs hn => ih σ e k vs trivial hn)
  | stop hf => exact .stop fun σ => hf σ trivial

/-- Round 90D. The link invariant of `Run.k23_ownWalkR0` (`LinkInvYP` with `UWalkR0`). -/
def LinkInvR0 {P : Type} (l : Launch P) (a : Agent) (tr : Trace) (c : Config P) : Prop :=
  (∀ b, c.pc b ≠ none → (l.start b).isSome) ∧
  (l.start a = none → c.pc a = none ∧ ownOf a c.trace = [] ∧ ∀ o ∈ c.pending, o.owner ≠ a) ∧
  (tr <+: ownOf a c.trace ∨
    ∃ done y rest, tr = done ++ y :: rest ∧ ownOf a c.trace = done ∧ (∀ o ∈ c.pending, o.owner ≠ a) ∧
      ((∃ pc, c.pc a = some (.ready pc) ∧ UWalkR0 l a pc (y :: rest)) ∨
       (∃ h k, c.pc a = some (.waiting h [] k) ∧ h.actor = a ∧ (h.actor, h.event) = y ∧
          (∀ t, y.2 ≠ .initiate t) ∧ ∀ vs, UWalkR0 l a (k vs) rest) ∨ c.pc a = none))

theorem LinkInvR0.step {P : Type} {l : Launch P} {a : Agent} {tr : Trace}
    (hthr : ∀ b, (l.start b).isSome → ∃ c g t, b = .thread c g t)
    {s u : Config P} {ch : Choice} (inv : LinkInvR0 l a tr s) (move : step l s ch u) :
    LinkInvR0 l a tr u := by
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
        | stop hf => exact .inr (.inr (by simp [hf s.mem, Next.cursor]))
        | cons hni hw tl =>
          rcases hw s.mem with hf | ⟨e', k, hn, ha, hy⟩
          · exact .inr (.inr (by simp [hf, Next.cursor]))
          refine .inr (.inl ⟨e', k, ?_, ha, hy, hni, fun vs => tl s.mem e' k vs hn⟩)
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

/-- CANDIDATE (round 90D). **From a run to the agent's own walk, at every initial memory**: in a
launch where only threads start, if every start of `a` walks `tr` at every memory (`UWalkR0`), then
in every run from every initial memory the entries of `a` are a prefix of `tr` or extend it. -/
theorem Run.k23_ownWalkR0 {P : Type} {l : Launch P} {a : Agent} {tr : Trace} {σ : DistState}
    (hthr : ∀ b, (l.start b).isSome → ∃ c g t, b = .thread c g t)
    (hwalk : ∀ pc, l.start a = some pc → UWalkR0 l a pc tr)
    {sched : Schedule} {f : Config P} (run : Run l (l.initial σ) sched f) :
    (ownOf a f.trace <+: tr ∨ tr <+: ownOf a f.trace) ∧ (l.start a = none → ownOf a f.trace = []) := by
  have go : ∀ {s u : Config P} {cs}, Run l s cs u → LinkInvR0 l a tr s → LinkInvR0 l a tr u := by
    intro s u cs r
    induction r with
    | nil => exact id
    | cons first _ ih => exact fun inv => ih (inv.step hthr first)
  have h0 : (l.initial σ).trace = [] := rfl
  have inv0 : LinkInvR0 l a tr (l.initial σ) := by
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
  obtain ⟨-, hnone, main⟩ := go run inv0
  refine ⟨?_, fun hn => (hnone hn).2.1⟩
  rcases main with hp | ⟨done, y, rest, e1, e2, -⟩
  · exact .inr hp
  · exact .inl (by rw [e2, e1]; exact List.prefix_append _ _)

/-! ## `DD:73`–`DD:87` at every memory -/

/-- Round 90D. `next_flat` when the local prefix fails: the thread finishes. -/
theorem next_flat_errR0 {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {lib : Ops.Library} {p : Cursor} {code : List Statement} (σ : DistState) {e : String}
    (hcode : p.code = code) (hn : Macro.anyNestedList (Cursor.site p.signals) code = Bool.false)
    (hp : p.pending = none) (hH : (stmtsFx ctx code lib).run (p.frame σ) = .error e) :
    (Nested.program ctx layout lib).next (.ok p) σ = .finish := by
  have hw : (Nested.walk ctx layout p lib).run (p.frame σ) = .error e := by
    unfold Nested.walk
    rw [if_neg (by rw [hcode, hn]; decide)]
    simp only [Nested.flat, Cursor.checkedEffect, Cursor.effect, Cursor.localPrefix, hcode, hn, hp,
      Bool.false_eq_true, if_false, LocalWord.writeback, Fx.seq, Fx.ok, Fx.cond]
    simp only [bind, Except.bind]
    rw [hH]
    rfl
  show ((Nested.walk ctx layout p lib).run (p.frame σ) >>= fun fr =>
    (Nested.resume p fr.2).cutAfter ctx layout fr.1).toOption.getD .finish = _
  rw [hw]; rfl

/-- Round 90D. The names `DD:73`–`DD:86` bind. -/
theorem k23R0_rebinds87 : Macro.rebindsList [prefix73, expert80] = [`i, `sum, `i] := by decide

/-- CANDIDATE (round 90D). **The `DD:87` arrival at every memory**: from a cursor before `DD:73`
with thread count 128 and phase 2, the next step is `.finish` (the local segment `DD:73`–`DD:86`
fails) or the arrival `SyncCut.half ⟨r, [0]⟩ 128 2`, continuing on the frame the segment left, whose
names are the cursor's with bindings of `i` and `sum` in front. -/
theorem genK23_sync87_arriveR0 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128)
    (p : Cursor) (htodo : p.todo = (bx0 Bool.true).drop 6) (hsig : p.signals = []) (hpend : p.pending = none)
    (hterm : p.terminal = none) (hthr : p.names.lookup SyncCut.threadsName = some (.integer 128))
    (hph : p.names.lookup SyncCut.phaseName = some (.integer 2)) (σ : DistState) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next (.ok p) σ = .finish ∨
      ∃ H : Expr.Frame, NamesFrom [`i, `sum, `i] (p.frame σ) H ∧
        ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next (.ok p) σ =
          .emitGroup ⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 2, .noValue⟩ []
            (fun _ => .ok ((Cursor.start H rest87 []).barrierNext sync 2)) := by
  have hcode : p.code = [prefix73, expert80] := by
    simp only [Cursor.code, htodo, hsig, drop6_eq]; rfl
  have hrest : p.rest = sync :: rest87 := by
    simp only [Cursor.rest, htodo, hsig, drop6_eq]; rfl
  have hh : hidesL p.signals Bool.false p.todo = Bool.false := by rw [htodo, hsig]; rfl
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx, (program_eq_hides _ _ _ hh).2 σ]
  cases hH : (stmtsFx (genArgs N E C T r 0 tx).worker [prefix73, expert80] (genLib plan N E C T r 0 tx)).run
      (p.frame σ) with
  | error e => exact .inl (next_flat_errR0 σ hcode (by rw [hsig]; rfl) hpend hH)
  | ok H =>
    have hnf : NamesFrom [`i, `sum, `i] (p.frame σ) H := k23R0_rebinds87 ▸ stmtsFx_names _ _ _ _ _ hH
    have hn : SyncCut.threadsOf H.names = .ok 128 := by
      have e : (p.frame σ).names.lookup SyncCut.threadsName = some (.integer 128) := hthr
      unfold SyncCut.threadsOf; rw [hnf.lookup (by decide), e]; rfl
    have hk : SyncCut.phaseOf H.names = .ok 2 := by
      have e : (p.frame σ).names.lookup SyncCut.phaseName = some (.integer 2) := hph
      unfold SyncCut.phaseOf; rw [hnf.lookup (by decide), e]; rfl
    refine .inr ⟨H, hnf, ?_⟩
    rw [next_flat σ hcode hrest (by rw [hsig]; rfl) (by rw [hsig]; rfl) hpend hterm hH, hsig,
      show sync = Cursor.syncThreads from rfl, Cursor.resolveCut_syncThreads, worker_agent, genAgent,
      Cursor.resolveBlockBarrier_thread hn hk]
    rfl

/-- CANDIDATE (round 90D). **The `DD:87` return on any frame** with thread count 128: the wait
`SyncCut.half ⟨r, [0]⟩ 128 3`, continuing before `DD:91`. -/
theorem genK23_sync87_returnR0 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (H : Expr.Frame)
    (hthr : H.names.lookup SyncCut.threadsName = some (.integer 128)) (σ : DistState) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next
        (.ok ((Cursor.start H rest87 []).barrierNext sync 2)) σ =
      .emitGroup ⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 3, .noValue⟩ []
        (fun _ => .ok ((Cursor.start (((Cursor.start H rest87 []).barrierNext sync 2).frame σ) rest87 []).barrierNext
          sync 3)) := by
  have ht : ((Cursor.start H rest87 []).barrierNext sync 2).todo = sync :: rest87 := rfl
  have hs : ((Cursor.start H rest87 []).barrierNext sync 2).signals = [] := rfl
  have hp : ((Cursor.start H rest87 []).barrierNext sync 2).pending = none := rfl
  have hte : ((Cursor.start H rest87 []).barrierNext sync 2).terminal = none := rfl
  have hnm : ((Cursor.start H rest87 []).barrierNext sync 2).names = (SyncCut.phaseName, .integer 3) :: H.names := rfl
  generalize ((Cursor.start H rest87 []).barrierNext sync 2) = Q at ht hs hp hte hnm ⊢
  have hn : SyncCut.threadsOf (Cursor.start (Q.frame σ) rest87 Q.signals).names = .ok 128 := by
    show SyncCut.threadsOf Q.names = _
    rw [hnm]; unfold SyncCut.threadsOf; rw [lookup_cons_ne rfl, hthr]; rfl
  have hk : SyncCut.phaseOf (Cursor.start (Q.frame σ) rest87 Q.signals).names = .ok 3 := by
    show SyncCut.phaseOf Q.names = _
    rw [hnm]; rfl
  have hh : hidesL Q.signals Bool.false Q.todo = Bool.false := by rw [hs, ht]; rfl
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx, (program_eq_hides _ _ _ hh).2 σ,
    next_at_site (rest := rest87) σ ht (by rw [hs]; rfl) hp hte,
    show sync = Cursor.syncThreads from rfl, Cursor.resolveCut_syncThreads, worker_agent, genAgent,
    Cursor.resolveBlockBarrier_thread hn hk, hs]
  rfl

/-- Round 90D. `Names91` survives the `DD:73`–`DD:86` bindings and the two phase bindings. -/
theorem names91_R0 {N C r tx : Nat} {f H : Expr.Frame} (hnf : NamesFrom [`i, `sum, `i] f H)
    (h : Names91 N C r tx f.names) (a b : Expr.Scalar) :
    Names91 N C r tx ((SyncCut.phaseName, a) :: (SyncCut.phaseName, b) :: H.names) := by
  have L : ∀ {n : Name} {v : Option Expr.Scalar}, (n == SyncCut.phaseName) = Bool.false → n ∉ [`i, `sum, `i] →
      f.names.lookup n = v → ((SyncCut.phaseName, a) :: (SyncCut.phaseName, b) :: H.names).lookup n = v :=
    fun h1 h2 h3 => by rw [lookup_cons_ne h1, lookup_cons_ne h1, hnf.lookup h2, h3]
  exact ⟨L rfl (by decide) h.tx, L rfl (by decide) h.nr, L rfl (by decide) h.prb, L rfl (by decide) h.rpm,
    L rfl (by decide) h.cso, L rfl (by decide) h.ceo, L rfl (by decide) h.chi, L rfl (by decide) h.cti,
    L rfl (by decide) h.bs, L rfl (by decide) h.key, L rfl (by decide) h.cnt, L rfl (by decide) h.ph,
    L rfl (by decide) h.wd, L rfl (by decide) h.thr, L rfl (by decide) h.dep⟩

/-- CANDIDATE (round 90D). **`DD:73` to `.finish` at every memory**: from a cursor before `DD:73`
with `Names91` and phase 2, the thread walks `k23Seg87 ++ k23Seg99 ++ z` with no memory premise. -/
theorem genK23_uwalk87R0 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hP : K23Plan plan N C)
    (p : Cursor) (htodo : p.todo = (bx0 Bool.true).drop 6) (hsig : p.signals = []) (hpend : p.pending = none)
    (hterm : p.terminal = none) (hL : Names91 N C r tx p.names)
    (hph : p.names.lookup SyncCut.phaseName = some (.integer 2)) (z : Trace) :
    UWalkR0 (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (.ok p)
      (k23Seg87 r tx ++ (k23Seg99 N r tx ++ z)) := by
  refine .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ => ?_) (fun σ e k vs hn => ?_)
  · rcases genK23_sync87_arriveR0 plan env σ₀ (C := C) (A := A) (T := T) hr htx p htodo hsig hpend hterm hL.thr hph σ
      with h | ⟨H, -, h⟩
    · exact .inl h
    · exact .inr ⟨_, _, h, rfl, rfl⟩
  rcases genK23_sync87_arriveR0 plan env σ₀ (C := C) (A := A) (T := T) hr htx p htodo hsig hpend hterm hL.thr hph σ
    with h | ⟨H, hnf, h⟩
  · rw [h] at hn; cases hn
  rw [h] at hn; cases hn
  have hth : H.names.lookup SyncCut.threadsName = some (.integer 128) := by rw [hnf.lookup (by decide)]; exact hL.thr
  have h2 := fun σ' => genK23_sync87_returnR0 plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx H hth σ'
  exact .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ' => .inr ⟨_, _, h2 σ', rfl, rfl⟩)
    (fun σ' e k vs hn => by
      cases hn.symm.trans (h2 σ')
      exact UWalk.toR0 (genK23_uwalk99 (G := fun _ => True) plan env σ₀ hr htx hP _ rfl rfl rfl rfl
        (names91_R0 hnf hL _ _) rfl z))

/-! ## `DD:66` and `DD:68` at every memory: a failed read or replay finishes the thread -/

open private rd vi from bench.tilelang.deepep_v1.GeneratedK23LaunchP1 in
open private Expr.read Expr.lookupView Expr.integer Expr.assign Expr.narrow from VeriTile.TileLang.DSL.Expr in
/-- Round 90D. The hoisted `DD:66` read fails when the cell holds no integer. -/
theorem v66_errR0 {ctx : Worker} {lib : Ops.Library} {F : Expr.Frame} {N r tx : Nat}
    (hb : F.names.lookup `num_tokens_per_rank = some (.region (view r "num_tokens_per_rank" [N])))
    (ht : F.names.lookup `tx = some (.integer (tx : Int))) (hlt : tx < N)
    (hz : (F.memory.cell ⟨.global r, ⟨"num_tokens_per_rank"⟩, tx⟩).readAs .int = none) :
    ∃ e, (stmtFx ctx (stValue v66) lib).run F = .error e := by
  have he : ∃ e, Expr.eval F v66 = .error e := by
    simp [v66, rd, Expr.eval, Expr.lookupView, hb, Expr.subscripts, ht, Expr.integer, Expr.Region.select,
      view, Expr.denseAxes, hlt, bind, Except.bind, pure, Except.pure]
    unfold Expr.read
    simp [hz, bind, Except.bind, pure, Except.pure]
    exact ⟨_, rfl⟩
  obtain ⟨e, he⟩ := he
  exact ⟨e, by show Expr.step F (.assign (.variable MemCut.valueName) v66) = _; rw [Expr.step, he]; rfl⟩

open private Expr.read Expr.lookupView Expr.integer Expr.assign Expr.narrow from VeriTile.TileLang.DSL.Expr in
/-- Round 90D. The hoisted `DD:68` read of iteration `v` fails when the cell holds no integer. -/
theorem v68_errR0 {ctx : Worker} {lib : Ops.Library} {F : Expr.Frame} {E r tx k v : Nat}
    (hb : F.names.lookup `num_tokens_per_expert = some (.region (view r "num_tokens_per_expert" [E])))
    (ht : F.names.lookup `tx = some (.integer (tx : Int)))
    (hk : F.names.lookup `num_local_experts = some (.integer (k : Int)))
    (hlt : tx * k + v < E) (hE : E < 2^31)
    (hz : (F.memory.cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * k + v⟩).readAs .int = none) :
    ∃ e, (stmtFx ctx (stValue1 v68) lib).run (Unroll.enter F `i v) = .error e := by
  have hi := idx68 (v := v) ht hk (by omega)
  have hb' : (Unroll.enter F `i v).names.lookup `num_tokens_per_expert = some (.region (view r "num_tokens_per_expert" [E])) :=
    (lookup_i (s := .integer (v : Int)) (l := F.names) rfl).trans hb
  have hlt' : (tx : Int) * k + v < E := by exact_mod_cast hlt
  have hnn : (0 : Int) ≤ (tx : Int) * k + v := by positivity
  have htn : ((tx : Int) * k + v).toNat = tx * k + v := by
    have : (tx : Int) * k + v = ((tx * k + v : Nat) : Int) := by push_cast; rfl
    rw [this, Int.toNat_natCast]
  have he : ∃ e, Expr.eval (Unroll.enter F `i v) v68 = .error e := by
    rw [v68, Expr.eval, Expr.subscripts, hi]
    simp [Expr.lookupView, hb', Expr.subscripts, Expr.integer, Expr.Region.select, view, Expr.denseAxes, hlt', hnn, htn,
      bind, Except.bind, pure, Except.pure]
    unfold Expr.read
    simp [Unroll.enter, hz, bind, Except.bind, pure, Except.pure]
    exact ⟨_, rfl⟩
  obtain ⟨e, he⟩ := he
  exact ⟨e, by show Expr.step (Unroll.enter F `i v) (.assign (.variable vn1) v68) = _; rw [Expr.step, he]; rfl⟩

/-- Round 90D. The replay of the value `-2^31` fails: its literal `2^31` is outside int32. -/
theorem rb68_errR0 {ctx : Worker} {lib : Ops.Library} (H : Expr.Frame) :
    ∃ e, (stmtsFx ctx [rb68 (-2^31)] lib).run H = .error e := by
  have hr : rb68 (-2^31) = .assign (.variable vn1) (.neg (.integer 2147483648)) := by
    unfold rb68; rw [if_neg (by norm_num)]; rfl
  have he : ∃ e, Expr.eval H (.neg (.integer 2147483648)) = .error e := by
    simp [Expr.eval, bind, Except.bind]
  obtain ⟨e, he⟩ := he
  rw [hr]
  refine ⟨e, ?_⟩
  show Expr.step H (.assign (.variable vn1) (.neg (.integer 2147483648))) >>= (stmtsFx ctx [] lib).run = _
  rw [Expr.step, he]; rfl

/-- Round 90D. **The `DD:68` scope is refused at the value `-2^31`**: its replay fails. -/
theorem scope68_errR0 {ctx : Worker} {F : Expr.Frame} {v : Nat} :
    ∃ e, Unroll.scopeStop ctx `i v F
      { Unroll.enter F `i v with names := (vn1, .integer (-2^31)) :: (Unroll.enter F `i v).names } [st68] = .error e := by
  have ht : ((vn1, Expr.Scalar.integer (-2^31)) :: (Unroll.enter F `i v).names).take
      (((vn1, Expr.Scalar.integer (-2^31)) :: (Unroll.enter F `i v).names).length - (F.names.length + 1)) =
      [(vn1, .integer (-2^31))] := by
    simp [Unroll.enter]
  obtain ⟨e, he⟩ := rb68_errR0 (ctx := ctx) (lib := Ops.libraryAt ctx.mode ctx.support ctx.rounding) (Unroll.enter F `i v)
  unfold Unroll.scopeStop
  dsimp only
  rw [ht, replay68]
  dsimp only
  rw [if_pos (by simp [rb68_replayable]), he]
  exact ⟨_, rfl⟩

/-- Round 90D. **Iteration `v` of `DD:67` fails unless its cell holds an integer whose int32
truncation is not `-2^31`**: the read fails, or the scope replay is refused. -/
theorem k23R0_bad68 {ctx : Worker} {lib : Ops.Library} {F : Expr.Frame} {E r tx k v : Nat}
    (hb : F.names.lookup `num_tokens_per_expert = some (.region (view r "num_tokens_per_expert" [E])))
    (ht : F.names.lookup `tx = some (.integer (tx : Int)))
    (hk : F.names.lookup `num_local_experts = some (.integer (k : Int)))
    (hlt : tx * k + v < E) (hE : E < 2^31)
    (hfix : vn1 ∉ F.fixed) (hold : F.names.lookup vn1 = none)
    (hbad : ¬ ∃ z, (F.memory.cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * k + v⟩).readAs .int = some z ∧
      -2^31 < (Int32.ofInt z).toInt) :
    ∀ G, (stmtFx ctx (stValue1 v68) lib).run (Unroll.enter F `i v) = .ok G →
      ∃ e, Unroll.scopeStop ctx `i v { F with memory := G.memory } G [st68] = .error e := by
  intro G hG
  cases hz : (F.memory.cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * k + v⟩).readAs .int with
  | none =>
    obtain ⟨e, he⟩ := v68_errR0 (ctx := ctx) (lib := lib) hb ht hk hlt hE hz
    rw [he] at hG; cases hG
  | some z =>
    have hw : (Int32.ofInt z).toInt = -2^31 := by
      have := Int32.le_toInt (Int32.ofInt z)
      have : ¬ -2^31 < (Int32.ofInt z).toInt := fun h => hbad ⟨z, hz, h⟩
      omega
    rw [v68_run (ctx := ctx) (lib := lib) hb ht hk hlt hE hfix hold hz, hw] at hG
    cases hG
    exact scope68_errR0

/-- Round 90D. `walkS_dyn68` when iteration `v`'s read fails or its scope is refused: the walk
fails. -/
theorem walkS_dyn68_errR0 {ctx : Worker} {chk : List Statement → Expr.Frame → Except String Unit}
    {lib : Ops.Library} {D : Statement} {l : LoopForm} {after : List Statement} {K : Walk}
    {F : Expr.Frame} {v : Nat} {vs : List Nat}
    (hD : Unroll.dynamicCells? (Unroll.threadScalarCells ctx.allocs) [] D = some (l, `i, body68))
    (hst : Unroll.stop [] D = Bool.false)
    (hp : Unroll.dynPlan l `i F = .ok (v :: vs))
    (hbad : ∀ G, (stmtFx ctx (stValue1 v68) lib).run (Unroll.enter F `i v) = .ok G →
      ∃ e, Unroll.scopeStop ctx `i v { F with memory := G.memory } G [st68] = .error e) :
    ∃ e, (Unroll.walkS ctx [] chk D after K lib).run F = .error e := by
  obtain ⟨bs, it, args, rfl, -⟩ := Unroll.dynamicCells_shape hD
  simp only [Unroll.walkS, Unroll.plain, hst, hD, Bool.false_eq_true, if_false]
  show ∃ e, (Unroll.dynPlan l `i F >>= fun x => (Unroll.dynK ctx [] chk `i body68 _ after K x).run F) = _
  rw [hp]
  have h1 : Unroll.stop [] (stValue1 v68) = Bool.false := by
    simp [Unroll.stop, Unroll.unitHead?, stValue1, v68, Cursor.site]
  have h2 : Unroll.dynamicCells? (Unroll.threadScalarCells ctx.allocs) [] (stValue1 v68) = none := rfl
  have h3 : Macro.anyNested (Unroll.stop []) (stValue1 v68) = Bool.false := by rw [Unroll.anyNested_stop]; rfl
  have h4 : Unroll.stop [] st68 = Bool.true := rfl
  have e1 : ∀ a K', Unroll.walkS ctx [] chk (stValue1 v68) a K' lib = .seq (stmtFx ctx (stValue1 v68) lib) K' := by
    intro a K'
    unfold stValue1 at h1 h2 h3 ⊢
    simp only [Unroll.walkS, Unroll.plain, h1, h2, h3, Bool.false_eq_true, if_false]
  have e4 : ∀ a K', Unroll.walkS ctx [] chk st68 a K' lib = .leaf (chk (st68 :: a)) (st68 :: a) := by
    intro a K'
    unfold st68 at h4 ⊢
    simp only [Unroll.walkS, Unroll.plain, h4, if_true]
  have hb : (Unroll.walkL ctx [] chk body68 [] (.leaf (chk []) []) lib).run (Unroll.enter F `i v) =
      ((stmtFx ctx (stValue1 v68) lib).run (Unroll.enter F `i v) >>= fun G => (fun _ => (G, [st68])) <$> chk [st68] G) := by
    simp only [body68, Unroll.walkL, e1, e4]
    rfl
  show ∃ e, (Unroll.walkL ctx [] chk body68 [] (.leaf (chk []) []) lib).run (Unroll.enter F `i v) >>= _ = _
  rw [hb]
  cases hG : (stmtFx ctx (stValue1 v68) lib).run (Unroll.enter F `i v) with
  | error e => exact ⟨e, rfl⟩
  | ok G =>
    obtain ⟨e, hS⟩ := hbad G hG
    cases hc : chk [st68] G with
    | error e' => exact ⟨e', by simp only [bind, Except.bind, hc]; rfl⟩
    | ok u =>
      refine ⟨e, ?_⟩
      simp only [bind, Except.bind, hc]
      simp only [Unroll.iterCont]
      show (Unroll.scopeStop ctx `i v { F with memory := G.memory } G [st68] >>= _) = _
      rw [hS]; rfl

/-- Round 90D. `c67_next` when iteration `v` fails: the thread finishes. -/
theorem c67_errR0 {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {lib : Ops.Library} {g : Expr.Frame} {R : List Statement} {σ : DistState} {v : Nat} {vs : List Nat}
    (hp : Unroll.dynPlan l68 `i ((c67 g R).frame σ) = .ok (v :: vs))
    (hbad : ∀ G, (stmtFx ctx (stValue1 v68) lib).run (Unroll.enter ((c67 g R).frame σ) `i v) = .ok G →
      ∃ e, Unroll.scopeStop ctx `i v { (c67 g R).frame σ with memory := G.memory } G [st68] = .error e) :
    (Unroll.program ctx layout lib).next (.ok (c67 g R)) σ = .finish := by
  obtain ⟨e, hwk⟩ := walkS_dyn68_errR0 (chk := Unroll.check ctx layout (c67 g R)) (after := R ++ [])
    (K := Unroll.walkL ctx [] (Unroll.check ctx layout (c67 g R)) R []
      (.leaf (Unroll.check ctx layout (c67 g R) []) []) lib) (dynamic_loop68 _) stop_loop68 hp hbad
  have hn' : Macro.anyNestedList (Cursor.site (c67 g R).signals) (c67 g R).code = Bool.true := by
    show Macro.anyNestedList (Cursor.site []) (List.takeWhile _ (loop68 :: R)) = _
    rw [List.takeWhile_cons_of_pos (by rfl)]
    simp only [Macro.anyNestedList, Bool.or_eq_true]
    exact .inl rfl
  show ((Unroll.walk ctx layout (c67 g R) lib).run ((c67 g R).frame σ) >>= fun fr =>
      Unroll.cutIn ctx layout (Nested.resume (c67 g R) fr.2) fr.1).toOption.getD .finish = _
  unfold Unroll.walk
  rw [if_pos hn']
  change ((Unroll.walkS ctx [] (Unroll.check ctx layout (c67 g R)) loop68 (R ++ [])
    (Unroll.walkL ctx [] (Unroll.check ctx layout (c67 g R)) R [] (.leaf (Unroll.check ctx layout (c67 g R) []) []) lib)
    lib).run ((c67 g R).frame σ) >>= fun fr =>
      Unroll.cutIn ctx layout (Nested.resume (c67 g R) fr.2) fr.1).toOption.getD .finish = _
  rw [hwk]; rfl

/-- Round 90D. `cIt_next` when iteration `v'` fails: the thread finishes. -/
theorem cIt_errR0 {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {lib : Ops.Library} {F H : Expr.Frame} {v v' : Nat} {Rb R : List Statement} {vs : List Nat}
    {σ : DistState}
    (hR : Rb.all Unroll.replayable = Bool.true) (hv : v + 1 < 2^31) (hv' : v' + 1 < 2^31)
    (hi : F.fixed.contains `i = Bool.false)
    (hH : (stmtsFx ctx Rb lib).run (Unroll.enter ((cIt F v Rb (v' :: vs) R).frame σ) `i v) = .ok H)
    (hbad : ∀ G, (stmtFx ctx (stValue1 v68) lib).run (Unroll.enter ((cIt F v Rb (v' :: vs) R).frame σ) `i v') = .ok G →
      ∃ e, Unroll.scopeStop ctx `i v' { (cIt F v Rb (v' :: vs) R).frame σ with memory := G.memory } G [st68] = .error e) :
    (Unroll.program ctx layout lib).next (.ok (cIt F v Rb (v' :: vs) R)) σ = .finish := by
  obtain ⟨e, hwk⟩ := walkS_dyn68_errR0 (chk := Unroll.check ctx layout (cIt F v Rb (v' :: vs) R))
    (K := Unroll.walkL ctx [] (Unroll.check ctx layout (cIt F v Rb (v' :: vs) R))
      (Unroll.units `i body68 vs ++ R) [] (.leaf (Unroll.check ctx layout (cIt F v Rb (v' :: vs) R) []) []) lib)
    (after := (Unroll.units `i body68 vs ++ R) ++ [])
    (F := (cIt F v Rb (v' :: vs) R).frame σ) (dynamicCells_of_nil _ (dynamic_unit68 v')) (stop_unit68 v')
    (dynPlan_unit68 hv' hi) hbad
  have hn' : Macro.anyNestedList (Cursor.site (cIt F v Rb (v' :: vs) R).signals) (cIt F v Rb (v' :: vs) R).code =
      Bool.true := by
    show Macro.anyNestedList (Cursor.site [])
      (List.takeWhile _ (Unroll.unit `i v Rb :: Unroll.unit `i v' body68 :: (Unroll.units `i body68 vs ++ R))) = _
    rw [List.takeWhile_cons_of_pos (by rfl), List.takeWhile_cons_of_pos (by rfl)]
    simp only [Macro.anyNestedList, Bool.or_eq_true]
    exact .inr (.inl rfl)
  show ((Unroll.walk ctx layout (cIt F v Rb (v' :: vs) R) lib).run ((cIt F v Rb (v' :: vs) R).frame σ) >>= fun fr =>
      Unroll.cutIn ctx layout (Nested.resume (cIt F v Rb (v' :: vs) R) fr.2) fr.1).toOption.getD .finish = _
  unfold Unroll.walk
  rw [if_pos hn']
  change ((Unroll.walkS ctx [] (Unroll.check ctx layout (cIt F v Rb (v' :: vs) R)) (Unroll.unit `i v Rb)
    ((Unroll.unit `i v' body68 :: (Unroll.units `i body68 vs ++ R)) ++ [])
    (Unroll.walkL ctx [] (Unroll.check ctx layout (cIt F v Rb (v' :: vs) R))
      (Unroll.unit `i v' body68 :: (Unroll.units `i body68 vs ++ R)) []
      (.leaf (Unroll.check ctx layout (cIt F v Rb (v' :: vs) R) []) []) lib)
    lib).run ((cIt F v Rb (v' :: vs) R).frame σ) >>= fun fr =>
      Unroll.cutIn ctx layout (Nested.resume (cIt F v Rb (v' :: vs) R) fr.2) fr.1).toOption.getD .finish = _
  rw [walkS_unitLocal hR]
  show ((stmtFx ctx (Unroll.unit `i v Rb) lib).run ((cIt F v Rb (v' :: vs) R).frame σ) >>= _ >>= _).toOption.getD _ = _
  rw [unitLocal_run (F := (cIt F v Rb (v' :: vs) R).frame σ) hR hv hi hH]
  simp only [bind, Except.bind]
  change ((Unroll.walkS ctx [] _ (Unroll.unit `i v' body68) ((Unroll.units `i body68 vs ++ R) ++ []) _ lib).run
    ((cIt F v Rb (v' :: vs) R).frame σ) >>= _).toOption.getD _ = _
  rw [hwk]; rfl

/-- Round 90D. `walk_if65_lt` when the hoisted `DD:66` read fails: the walk fails. -/
theorem walk_if65_errR0 {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {lib : Ops.Library} {q : Cursor} {rest : List Statement} {f : Expr.Frame} {e : String}
    (ht : q.todo = if65 Bool.true :: rest) (hsig : q.signals = []) (hp : q.pending = none)
    (hc : Expr.eval f (.binary .lt (.ident `tx) (.ident `num_ranks)) = .ok (.boolean Bool.true))
    (hv : (stmtFx ctx (stValue v66) lib).run f = .error e) :
    (Nested.walk ctx layout q lib).run f = .error e := by
  have hn : Macro.anyNestedList (Cursor.site q.signals) q.code = Bool.true := by
    rw [hsig]
    simp only [Cursor.code, ht, hsig]
    rw [List.takeWhile_cons_of_pos (by rfl)]
    simp only [Macro.anyNestedList, Bool.or_eq_true]
    exact .inl rfl
  unfold Nested.walk
  rw [if_pos hn, ht, hsig, hp]
  change (Nested.walkS ctx [] _ (if65 Bool.true) (rest ++ []) (Nested.walkL ctx [] _ rest [] _ lib) lib).run f = _
  rw [if65_true, Nested.walkS_branch_lib ctx [] _ lib rfl rfl, hc]
  simp only [List.append_nil]
  show (Nested.walkL ctx [] (Nested.check ctx layout q) [stValue v66, st66, loop68] rest
    (Nested.walkL ctx [] (Nested.check ctx layout q) rest [] (Walk.leaf (Nested.check ctx layout q []) [])
      lib) lib).run f = _
  rw [Nested.walkL, walkS_plain' ctx [] _ lib rfl]
  show (stmtFx ctx (stValue v66) lib).run f >>= _ = _
  rw [hv]
  rfl

/-- CANDIDATE (round 90D). **`DD:66` fails when `num_tokens_per_rank[tx]` holds no integer**: the
thread finishes. -/
theorem genK23_dd66_finR0 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) (σ σ' σ'' : DistState)
    (hz : (σ''.cell ⟨.global r, ⟨"num_tokens_per_rank"⟩, tx⟩).readAs .int = none) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next
      (.ok (q65 (factFrame N E C A T r tx σ none) σ')) σ'' = .finish := by
  obtain ⟨e, hv⟩ := v66_errR0 (ctx := (genArgs N E C T r 0 tx).worker) (lib := genLib plan N E C T r 0 tx)
    (F := (q65 (factFrame N E C A T r tx σ none) σ').frame σ'') (N := N) (r := r) (tx := tx) rfl rfl hlt hz
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx, (program_eq_hides _ _ _ (q65_hides _ _)).2 σ'']
  have hw := walk_if65_errR0 (ctx := (genArgs N E C T r 0 tx).worker) (layout := (genArgs N E C T r 0 tx).signalRegion)
    (q := q65 (factFrame N E C A T r tx σ none) σ') rfl rfl rfl (by rw [q65_eval]; simp; omega) hv
  show ((Nested.walk _ _ (q65 (factFrame N E C A T r tx σ none) σ') _).run
      ((q65 (factFrame N E C A T r tx σ none) σ').frame σ'') >>= fun fr =>
        (Nested.resume (q65 (factFrame N E C A T r tx σ none) σ') fr.2).cutAfter _ _ fr.1).toOption.getD .finish = _
  rw [hw]; rfl

/-- CANDIDATE (round 90D). **`DD:67`, iteration 0, fails** unless `num_tokens_per_expert[tx * (E / N)]`
holds an integer whose int32 truncation is not `-2^31`: the thread finishes. -/
theorem genK23_dd67_finR0 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hNE : N ≤ E) (hE : E < 2^31)
    (q : Cursor) (hq : q.signals = []) (σ σ' σ'' σ₁ : DistState) {z66 : Int}
    (hbad : ¬ ∃ z, (σ₁.cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * (E / N)⟩).readAs .int = some z ∧
      -2^31 < (Int32.ofInt z).toInt) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next
        (.ok (q66 q (g66 (factFrame N E C A T r tx σ none) σ' σ'' z66))) σ₁ = .finish := by
  obtain ⟨hb, ht, hk, ho, hf, hi⟩ := F67_facts N E C A T r tx σ σ' σ'' σ₁ z66
  have hk0 : 0 < E / N := Nat.div_pos hNE (by omega)
  have hp := dynPlan68 hk (lt_of_le_of_lt (Nat.div_le_self E N) hE) hi
  rw [range_cons hk0] at hp
  rw [q66_eq q _ hq, genK23_program plan env σ₀ hr (Nat.succ_pos N) htx]
  exact c67_errR0 (R := (bx0 Bool.true).tail.tail) hp
    (k23R0_bad68 (v := 0) hb ht hk (idx_lt hlt hk0) hE hf ho hbad)

/-- CANDIDATE (round 90D). **`DD:67`, iteration `v'` after `v`, fails** unless
`num_tokens_per_expert[tx * (E / N) + v']` holds an integer whose int32 truncation is not
`-2^31`: the thread finishes. -/
theorem genK23_dd68_finR0 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hE : E < 2^31)
    (σ σ' σ'' σa σ₁ : DistState) {z66 w : Int} {v v' : Nat} {vs : List Nat} {R : List Statement}
    (hv : v < E / N) (hv' : v' < E / N) (hw0 : -2^31 < w) (hw1 : w < 2^31)
    (hbad : ¬ ∃ z, (σ₁.cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * (E / N) + v'⟩).readAs .int = some z ∧
      -2^31 < (Int32.ofInt z).toInt) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next
        (.ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σa) v [rb68 w] (v' :: vs) R)) σ₁ = .finish := by
  obtain ⟨hb, ht, hk, ho, hf, hi⟩ := F67_facts N E C A T r tx σ σ' σ'' σ₁ z66
  have hk' : E / N < 2^31 := lt_of_le_of_lt (Nat.div_le_self E N) hE
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx]
  exact cIt_errR0 (by simp [rb68_replayable]) (by omega) (by omega) hi
    (rb68_run hw0 hw1 (enter_fixed (v := v) hf) ((lookup_i (s := .integer (v : Int)) (l := _) rfl).trans ho))
    (k23R0_bad68 hb ht hk (idx_lt hlt hv') hE hf ho hbad)

/-! ## The CTA 0 walk at every memory -/

/-- The `DD:68` good-cell condition of iteration `v` at memory `σ`. -/
abbrev K23Good68R0 (N E r tx v : Nat) (σ : DistState) : Prop :=
  ∃ z, (σ.cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * (E / N) + v⟩).readAs .int = some z ∧
    -2^31 < (Int32.ofInt z).toInt

/-- Round 90D. `genK23_uwalk_itersYP` at every memory. -/
theorem genK23_uwalk_itersR0 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hE : E < 2^31)
    (σ σ' σ'' : DistState) (z66 : Int) {R : List Statement} {tl : Trace}
    (hk : ∀ vl wl σl, vl < E / N → -2^31 < wl → wl < 2^31 →
      UWalkR0 (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (.ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σl) vl [rb68 wl] [] R)) tl) :
    ∀ (vs : List Nat) (v : Nat) (w : Int) (σa : DistState), v < E / N → -2^31 < w → w < 2^31 →
      (∀ v' ∈ vs, v' < E / N) →
      UWalkR0 (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (.ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σa) v [rb68 w] vs R))
        (vs.map (st68Tr N E r tx) ++ tl)
  | [], v, w, σa, hv, hw0, hw1, _ => hk v w σa hv hw0 hw1
  | v' :: vs, v, w, σa, hv, hw0, hw1, hvs => by
    have hv' : v' < E / N := hvs v' (List.mem_cons_self ..)
    refine .cons (fun _ h => by cases h) (fun σ₁ => ?_) (fun σ₁ e k _ hn => ?_)
    · by_cases hg : K23Good68R0 N E r tx v' σ₁
      · obtain ⟨z, hz, hw⟩ := hg
        exact .inr ⟨_, _, genK23_dd68_next_cell plan env σ₀ hr htx hlt hE σ σ' σ'' σa σ₁ hv hv' hw0 hw1 hz hw, rfl, rfl⟩
      · exact .inl (genK23_dd68_finR0 plan env σ₀ hr htx hlt hE σ σ' σ'' σa σ₁ hv hv' hw0 hw1 hg)
    · by_cases hg : K23Good68R0 N E r tx v' σ₁
      · obtain ⟨z, hz, hw⟩ := hg
        rw [genK23_dd68_next_cell plan env σ₀ hr htx hlt hE σ σ' σ'' σa σ₁ hv hv' hw0 hw1 hz hw] at hn
        cases hn
        exact genK23_uwalk_itersR0 plan env σ₀ hr htx hlt hE σ σ' σ'' z66 hk vs v' _ σ₁ hv' hw (Int32.toInt_lt _)
          (fun x hx => hvs x (List.mem_cons_of_mem _ hx))
      · rw [genK23_dd68_finR0 plan env σ₀ hr htx hlt hE σ σ' σ'' σa σ₁ hv hv' hw0 hw1 hg] at hn
        cases hn

/-- Round 90D. `genK23_uwalk_lt_tlYP` at every memory (`tx < N`): `DD:61` to the `DD:70` return. -/
theorem genK23_uwalk_lt_tlR0 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hlt : tx < N)
    (hNE : N ≤ E) {p : Cursor}
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p))
    (tl : Trace) (hk : ∀ σ σ' σ₂ σ₃ σ₄ x, UWalkR0 (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx)
      (.ok (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄)) tl) :
    UWalkR0 (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (.ok p) (k23Own N r tx (k23Mid N E r tx) ++ tl) := by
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
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ => .inr ⟨_, _, (hc σ σ).1, rfl, rfl⟩)
    (fun σ e k _ hn => ?_)
  cases hn.symm.trans ((hc σ σ).1)
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ' => .inr ⟨_, _, (hc σ σ').2.1, rfl, rfl⟩)
    (fun σ' e k _ hn => ?_)
  cases hn.symm.trans ((hc σ σ').2.1)
  refine .cons (fun _ h => by cases h) (fun σ'' => ?_) (fun σ'' e k _ hn => ?_)
  · cases hz : (σ''.cell ⟨.global r, ⟨"num_tokens_per_rank"⟩, tx⟩).readAs .int with
    | none => exact .inl (genK23_dd66_finR0 plan env σ₀ hr htx hlt σ σ' σ'' hz)
    | some z => exact .inr ⟨_, _, genK23_dd66_next plan env σ₀ hr htx hlt σ σ' σ'' hz, rfl, rfl⟩
  cases hz : (σ''.cell ⟨.global r, ⟨"num_tokens_per_rank"⟩, tx⟩).readAs .int with
  | none => rw [genK23_dd66_finR0 plan env σ₀ hr htx hlt σ σ' σ'' hz] at hn; cases hn
  | some z66 =>
  cases hn.symm.trans (genK23_dd66_next plan env σ₀ hr htx hlt σ σ' σ'' hz)
  refine .cons (fun _ h => by cases h) (fun σ₁ => ?_) (fun σ₁ e k _ hn => ?_)
  · by_cases hg : ∃ z, (σ₁.cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * (E / N)⟩).readAs .int = some z ∧
        -2^31 < (Int32.ofInt z).toInt
    · obtain ⟨z, hz, hw⟩ := hg
      exact .inr ⟨_, _, genK23_cta0_dd67_st plan env σ₀ (C := C) (A := A) (T := T) (z66 := z66) hr htx hlt hNE hE
        (q65 (factFrame N E C A T r tx σ none) σ') rfl σ σ' σ'' σ₁ hz hw, rfl, rfl⟩
    · exact .inl (genK23_dd67_finR0 plan env σ₀ hr htx hlt hNE hE (q65 (factFrame N E C A T r tx σ none) σ') rfl
        σ σ' σ'' σ₁ hg)
  by_cases hg : ∃ z, (σ₁.cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * (E / N)⟩).readAs .int = some z ∧
      -2^31 < (Int32.ofInt z).toInt
  swap
  · rw [genK23_dd67_finR0 plan env σ₀ hr htx hlt hNE hE (q65 (factFrame N E C A T r tx σ none) σ') rfl
      σ σ' σ'' σ₁ hg] at hn
    cases hn
  obtain ⟨z, hz, hw⟩ := hg
  rw [genK23_cta0_dd67_st plan env σ₀ (C := C) (A := A) (T := T) (z66 := z66) hr htx hlt hNE hE
      (q65 (factFrame N E C A T r tx σ none) σ') rfl σ σ' σ'' σ₁ hz hw] at hn
  cases hn
  refine genK23_uwalk_itersR0 plan env σ₀ hr htx hlt hE σ σ' σ'' z66 (fun vl wl σl hvl hwl0 hwl1 => ?_)
    (List.range (E / N)).tail 0 _ σ₁ hk0 hw (Int32.toInt_lt _)
    (fun x hx => List.mem_range.1 (List.mem_of_mem_tail hx))
  have h5 := fun σr => genK23_dd68_last_lt plan env σ₀ (C := C) (A := A) (T := T) hr htx hlt hE σ σ' σ'' σl σr
    hvl hwl0 hwl1 (z66 := z66)
  refine .cons (fun _ h => by simp [BlocksCut.wordRelease] at h) (fun σr => .inr ⟨_, _, h5 σr, rfl, rfl⟩)
    (fun σr e k _ hn => ?_)
  cases hn.symm.trans (h5 σr)
  have h6 := fun σa => genK23_dd70_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt σ σ' σl σa
    (.integer (Int32.ofInt z66).toInt) (bx0 Bool.true).tail.tail.tail
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σa => .inr ⟨_, _, h6 σa, rfl, rfl⟩)
    (fun σa e k _ hn => ?_)
  cases hn.symm.trans (h6 σa)
  have h7 := fun σb => genK23_dd70_return_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σl σa σb
    (.integer (Int32.ofInt z66).toInt)
  exact .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σb => .inr ⟨_, _, h7 σb, rfl, rfl⟩)
    (fun σb e k _ hn => by cases hn.symm.trans (h7 σb); exact hk σ σ' σl σa σb _)

/-- Round 90D. `genK23_uwalk_geYP` at every memory (`tx ≥ N`). -/
theorem genK23_uwalk_geR0 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hge : N ≤ tx)
    {p : Cursor} (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p))
    (tl : Trace) (hk : ∀ σ σ' σ'' σ₄ σ₅ σ₆, UWalkR0 (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx)
      (.ok ((Cursor.start ((q74ge N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none)
        σ' σ'' σ₄ σ₅).frame σ₆) ((bx0 Bool.true).drop 6) []).barrierNext sync 1)) tl) :
    UWalkR0 (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (.ok p) (k23Own2 N E r tx ++ tl) := by
  rw [k23Own2, k23Sync, k23Mid, if_neg (by omega), if_neg (by omega)]
  have hc := fun σ σ' σ'' => genK23_cta0_dd70_ge plan env σ₀ hS hr htx hge hs σ σ' σ''
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ => .inr ⟨_, _, (hc σ σ σ).1, rfl, rfl⟩)
    (fun σ e k _ hn => ?_)
  cases hn.symm.trans ((hc σ σ σ).1)
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ' => .inr ⟨_, _, (hc σ σ' σ').2.1, rfl, rfl⟩)
    (fun σ' e k _ hn => ?_)
  cases hn.symm.trans ((hc σ σ' σ').2.1)
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ'' => .inr ⟨_, _, (hc σ σ' σ'').2.2, rfl, rfl⟩)
    (fun σ'' e k _ hn => ?_)
  cases hn.symm.trans ((hc σ σ' σ'').2.2)
  have h4 := fun σb => genK23_dd70_return_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σ'' σb
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ₄ => .inr ⟨_, _, h4 σ₄, rfl, rfl⟩)
    (fun σ₄ e k _ hn => ?_)
  cases hn.symm.trans (h4 σ₄)
  have h5 := fun σ₅ => genK23_sync74_arrive_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hge σ σ' σ'' σ₄ σ₅
  refine .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ₅ => .inr ⟨_, _, h5 σ₅, rfl, rfl⟩)
    (fun σ₅ e k _ hn => ?_)
  cases hn.symm.trans (h5 σ₅)
  have h6 := fun σ₆ => genK23_sync74_return_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σ'' σ₄ σ₅ σ₆
  exact .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ₆ => .inr ⟨_, _, h6 σ₆, rfl, rfl⟩)
    (fun σ₆ e k _ hn => by cases hn.symm.trans (h6 σ₆); exact hk σ σ' σ'' σ₄ σ₅ σ₆)

/-- Round 90D. `genK23_uwalk71_lt5YP` at every memory: patched `71` to `.finish` (`tx < N`). -/
theorem genK23_uwalk71_ltR0 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hP : K23Plan plan N C)
    (σ σ' σ₂ σ₃ σ₄ : DistState) (x : Expr.Scalar) (z : Trace) :
    UWalkR0 (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (.ok (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄))
      (k23Sync3 N r tx ++ (k23Seg87 r tx ++ (k23Seg99 N r tx ++ z))) := by
  rw [k23Sync3, if_pos hlt]
  have h1 := fun σ₅ => genK23_ld72_next plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt σ σ' σ₂ σ₃ σ₄ σ₅ x
  refine .cons (fun _ h => by simp [ld72Ev] at h) (fun σ₅ => .inr ⟨_, _, h1 σ₅, rfl, rfl⟩) (fun σ₅ e k vs hn => ?_)
  cases hn.symm.trans (h1 σ₅)
  rcases k72_spec (q72 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄ σ₅) vs
    with ⟨e, he⟩ | ⟨i, h0, h1', he⟩
  · rw [he]; exact .stop fun σ₆ => genK23_next_error plan env σ₀ hr htx e σ₆
  · rw [he]
    have h2 := fun σ₆ => genK23_sync74_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      σ σ' σ₂ σ₃ σ₄ σ₅ σ₆ x h0 h1'
    refine .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ₆ => .inr ⟨_, _, h2 σ₆, rfl, rfl⟩)
      (fun σ₆ e k vs hn => ?_)
    cases hn.symm.trans (h2 σ₆)
    have h3 := fun σ₇ => genK23_sync74_return_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      σ σ' σ₂ σ₃ σ₄ σ₅ σ₇ x
    exact .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ₇ => .inr ⟨_, _, h3 σ₇, rfl, rfl⟩)
      (fun σ₇ e k vs hn => by
        cases hn.symm.trans (h3 σ₇)
        exact genK23_uwalk87R0 plan env σ₀ hr htx hP
          (p74lt N E C A T r tx (genLib plan N E C T r 0 tx) σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇) rfl rfl rfl rfl
          (names91_lt plan σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇) rfl z)

/-- CANDIDATE (round 90D). **Every start of a CTA 0 thread walks `k23Own5 ++ z` at every
memory**: each step is `.finish` or the walked event. The `DD:66` read, each `DD:68` read and
replay, and the `DD:73`–`DD:86` segment either run, and give the walked event, or fail, and
finish the thread. No memory premise. -/
theorem genK23_uwalk5R0 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hr : r < N) (htx : tx < 128)
    (hNE : N ≤ E) (pc : Except String Cursor)
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some pc) (z : Trace) :
    UWalkR0 (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) pc (k23Own5 N E r tx ++ z) := by
  cases pc with
  | error e => exact .stop fun σ => genK23_next_error plan env σ₀ hr htx e σ
  | ok p =>
    by_cases hlt : tx < N
    · simp only [k23Own5, k23Own4, k23Own3, List.append_assoc]
      exact genK23_uwalk_lt_tlR0 plan env σ₀ hS hr htx hlt hNE hs _
        (fun σ σ' σ₂ σ₃ σ₄ x => genK23_uwalk71_ltR0 plan env σ₀ hr htx hlt hP σ σ' σ₂ σ₃ σ₄ x z)
    · simp only [k23Own5, k23Own4, k23Own3_ge (show N ≤ tx by omega), List.append_assoc]
      exact genK23_uwalk_geR0 plan env σ₀ hS hr htx (by omega) hs _ (fun σ σ' σ'' σ₄ σ₅ σ₆ =>
        genK23_uwalk87R0 plan env σ₀ hr htx hP
          (p74ge N E C A T r tx (genLib plan N E C T r 0 tx) σ σ' σ'' σ₄ σ₅ σ₆) rfl rfl rfl rfl
          (names91_ge plan σ σ' σ'' σ₄ σ₅ σ₆) rfl z)

/-- CANDIDATE (round 90D). **The CTA 0 run-to-trace link at every initial memory**: in every run,
from every initial memory, the entries of a CTA 0 thread are a prefix of `k23Own5`. -/
theorem genK23_cta0_link5R0 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hr : r < N) (htx : tx < 128)
    (hNE : N ≤ E) {σ : DistState} {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f) :
    ownOf (genAgent r 0 tx) f.trace <+: k23Own5 N E r tx := by
  have h := fun i => (Run.k23_ownWalkR0 (genK23_threads plan env σ₀ N E C A T)
    (fun pc hs => genK23_uwalk5R0 plan env σ₀ hS hP hr htx hNE pc hs [(genAgent r 0 tx, ld72Ev r i)]) run).1
  exact prefix_of_ext (y₁ := (genAgent r 0 tx, ld72Ev r 0)) (y₂ := (genAgent r 0 tx, ld72Ev r 1))
    (by simp [ld72Ev]) (h 0) (h 1)

/-- CANDIDATE (round 90D). **The CTA 0 roster discipline in every run from every initial memory**
(`genK23_cta0_rosters5YP` with no `hSeg`, and so no memory premise), under `K23Sizes`, `K23Plan`,
`N ≤ E` and `K23Roster`. -/
theorem genK23_cta0_rostersR0 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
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
    have := (Run.k23_ownWalkR0 (tr := []) (genK23_threads plan env σ₀ N E C A T)
      (fun pc h => by rw [hs] at h; cases h) run).2 hs
    split
    · rw [this]; exact RosterDiscipline.of_quiet (by simp)
    · exact RosterDiscipline.of_quiet (by simp)
  | some pc =>
    obtain ⟨r, bx, tx, hr, -, htx, rfl⟩ := genK23_start_some hs
    cases bx with
    | zero =>
      have e : cta0Agent (genAgent r 0 tx) = Bool.true := rfl
      rw [if_pos e]
      exact (k23Own5_disc hr htx hro).of_prefix (genK23_cta0_link5R0 plan env σ₀ hS hP hr htx hNE run)
    | succ b =>
      have e : cta0Agent (genAgent r (b + 1) tx) = Bool.false := rfl
      rw [if_neg (by simp [e])]
      exact RosterDiscipline.of_quiet (by simp)

/-! ## `rosters` without `hros` or `hros0` -/

/-- CANDIDATE (round 90D). **The whole-trace roster discipline in every run from every initial
memory**: the CTA 0 part `genK23_cta0_rostersR0`, the CTAs `bx ≥ 1` and the join
`genK23_rostersJD`. -/
theorem genK23_rostersR0 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) :
    ∀ s sched (f : Config (Except String Cursor)), Run (genK23Launch plan env σ₀ N E C A T)
      ((genK23Launch plan env σ₀ N E C A T).initial s) sched f →
      RosterDiscipline (genK23Launch plan env σ₀ N E C A T) f.trace :=
  fun _ _ _ run => genK23_rostersJD plan env σ₀ hS hro run (genK23_cta0_rostersR0 plan env σ₀ hS hP hNE hro run)

/-- CANDIDATE, NO CLAIM (round 90D). **`k23Wrap_soundLaunch_reachD` with neither `hros` nor
`hros0`**: under `K23GridRank`, `K23Sizes`, `K23Plan`, `N ≤ E` and `K23Roster`, the wrapped
launch is a `SoundLaunch`. -/
theorem k23Wrap_soundLaunch_reachR0 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hg : K23GridRank env N) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) :
    SoundLaunch (k23WrapLaunch plan env σ₀ N E C A T) :=
  k23Wrap_soundLaunch_reachD plan env σ₀ hg hS hro fun _ _ _ run =>
    genK23_cta0_rostersR0 plan env σ₀ hS hP hNE hro run

/-- CANDIDATE, NO CLAIM (round 90D). **`k23Wrap_soundLaunch_reachR0` on the environment
`k23EnvG N e`**, where `K23Roster` holds (`k23_rosterG_sat`). -/
theorem k23Wrap_soundLaunch_reachGR0 (plan : Ops.FillPlan) (e : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hg : K23GridRank (k23EnvG N e) N) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) :
    SoundLaunch (k23WrapLaunch plan (k23EnvG N e) σ₀ N E C A T) :=
  k23Wrap_soundLaunch_reachR0 plan (k23EnvG N e) σ₀ hg hS hP hNE (k23_rosterG_sat plan e σ₀ N E C A T)

#axiomsClean UWalk.toR0
#axiomsClean LinkInvR0.step
#axiomsClean Run.k23_ownWalkR0
#axiomsClean next_flat_errR0
#axiomsClean k23R0_rebinds87
#axiomsClean genK23_sync87_arriveR0
#axiomsClean genK23_sync87_returnR0
#axiomsClean names91_R0
#axiomsClean genK23_uwalk87R0
#axiomsClean v66_errR0
#axiomsClean v68_errR0
#axiomsClean rb68_errR0
#axiomsClean scope68_errR0
#axiomsClean k23R0_bad68
#axiomsClean walkS_dyn68_errR0
#axiomsClean c67_errR0
#axiomsClean cIt_errR0
#axiomsClean walk_if65_errR0
#axiomsClean genK23_dd66_finR0
#axiomsClean genK23_dd67_finR0
#axiomsClean genK23_dd68_finR0
#axiomsClean genK23_uwalk_itersR0
#axiomsClean genK23_uwalk_lt_tlR0
#axiomsClean genK23_uwalk_geR0
#axiomsClean genK23_uwalk71_ltR0
#axiomsClean genK23_uwalk5R0
#axiomsClean genK23_cta0_link5R0
#axiomsClean genK23_cta0_rostersR0
#axiomsClean genK23_rostersR0
#axiomsClean k23Wrap_soundLaunch_reachR0
#axiomsClean k23Wrap_soundLaunch_reachGR0
#print axioms genK23_cta0_link5R0
#print axioms genK23_cta0_rostersR0
#print axioms genK23_rostersR0
#print axioms k23Wrap_soundLaunch_reachR0
#print axioms k23Wrap_soundLaunch_reachGR0

end VeriTile.Bench.DeepEP.GeneratedK23
