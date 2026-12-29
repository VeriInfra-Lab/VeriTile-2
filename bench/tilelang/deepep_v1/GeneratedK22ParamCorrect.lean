import bench.tilelang.deepep_v1.GeneratedK22Correct
import bench.tilelang.deepep_v1.GeneratedK22ParamRankTransfer

/-! # K22 generated progress on the symbolic grid (#2597)

Unsigned. One executing rank, all blocks. The finite budget counts
remaining cursor actions and barrier events, independently of the size
of the loops inside each terminating segment.
-/

namespace VeriTile.Bench.TileScaleDeepEPV1.GeneratedK22ParamCorrect
open VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Scale
open VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout
open VeriTile.Bench.TileScaleDeepEPV1.Layout (LayoutParams K22PC K22BarrierCfg k22StartPC)
open VeriTile.Bench.TileScaleDeepEPV1.GeneratedK22Correct
open VeriTile.Bench.TileScaleDeepEPV1.GeneratedK22ParamRankTransfer
open VeriTile.Bench.TileScaleDeepEPV1.GeneratedK22DrfTransfer
  (k22WCfg_loweredAllocs k22DL135StepScoped)
open private run_cut expert_reduce expert_tail from bench.tilelang.deepep_v1.GeneratedK22Correct

structure Input where
  L : LayoutParams
  rank : Rank
  h : K22PShape L
  hr : rank < L.numRanks
  hrng : ∀ t j, -2^31 ≤ L.topkIdx t j ∧ L.topkIdx t j < 2^31

theorem Input.hw (tk : Input) : tk.L.numRanks < int32Limit := by
  have := tk.h.hnr
  unfold int32Limit; omega

private abbrev PC := Except String Scale.Cursor
private noncomputable abbrev table (tk : Input) (env : Dist.Launch Unit) :=
  launch tk.L tk.rank env

private abbrev chain (tk : Input) (env : Dist.Launch Unit) (initH : DistState)
    (s : Config PC) (u : Config K22PC) :=
  reach tk.L tk.rank env initH
    ((Layout.k22Launch tk.L tk.rank {}).initial initH) s u

variable {tk : Input} {env : Dist.Launch Unit} {initH : DistState} {s : Config PC} {u : Config K22PC}

private theorem live (hr : chain tk env initH s u) {a : Agent} {cur : Dist.Cursor PC}
    (hp : s.pc a = some cur) :
    ∃ bx tx, bx < tk.L.numSMs ∧ tx < 256 ∧ a = .thread (Layout.layoutCta tk.rank bx) (tx / 32) tx := by
  have hR := simReach_rel hr
  obtain ⟨c, tx, rfl⟩ := hR.pcDomG a (by rw [hp]; rfl)
  have hu : (u.pc (.thread c 0 tx)).isSome := by
    apply Option.isSome_iff_ne_none.mpr
    intro h
    have := (pc_done_iff (hR.pcSim c tx)).mpr h
    rw [hp] at this; cases this
  obtain ⟨bx, rfl, hb, ht⟩ := k22Hand_pc_dom hR.handRun.choose_spec hu
  exact ⟨bx, tx, hb, tk.h.h256 ▸ ht, rfl⟩

private theorem waiting_half (hr : chain tk env initH s u) {bx tx e t k}
    (hp : s.pc (.thread (Layout.layoutCta tk.rank bx) (tx / 32) tx) = some (.waiting e t k)) :
    let c := Layout.layoutCta tk.rank bx
    let a := Agent.thread c (tx / 32) tx
    let n := seenOf s.history a
    t = [] ∧ e = ⟨a, SyncCut.half c 256 n, .noValue⟩ ∧ n < 2 * k22J tk.L bx + 2 := by
  obtain ⟨ha, hd, rfl⟩ := k22_waiting _ _ _ _ _ (simReach_runs hr).1.choose_spec hp
  cases e with
  | mk actor event data =>
    dsimp at ha hd
    subst actor data
    have hT := (simReach_rel hr).pcSim (Layout.layoutCta tk.rank bx) tx
    rw [hp] at hT
    rcases hT with ⟨h, -⟩ | ⟨bx', body, hc, hcur, hseen⟩
    · cases h
    have hb : bx = bx' := by simpa [Layout.layoutCta] using hc
    subst bx'
    generalize u.pc _ = hu at hcur hseen
    dsimp
    cases hcur with
    | atClearBarrier =>
      obtain ⟨h, he⟩ := hseen.2.1 _ _ rfl rfl
      exact ⟨rfl, by rw [← he], by omega⟩
    | atBarrier _ _ _ _ _ _ =>
      obtain ⟨h, he⟩ := hseen.2.2.2.1 _ _ _ _ rfl rfl
      exact ⟨rfl, by rw [← he], by omega⟩

private theorem roster_sum_ge (m : Nat) (f : Agent → Nat) (xs : List Agent)
    (h : ∀ x ∈ xs, m ≤ f x) : m * xs.length ≤ (xs.map f).sum := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    rw [List.length_cons, Nat.mul_succ, List.map_cons, List.sum_cons, Nat.add_comm]
    exact Nat.add_le_add (h x List.mem_cons_self) (ih fun y hy => h y (List.mem_cons_of_mem _ hy))

open private k22_value_eq_sum from bench.tilelang.deepep_v1.GeneratedK22Drf in
private theorem wait_threshold (hr : chain tk env initH s u)
    {bx n : Nat} (hb : bx < tk.L.numSMs) (hn : n < 2 * k22J tk.L bx + 2) (ho : n % 2 ≠ 0)
    (hmin : ∀ a, s.pc a ≠ none → n ≤ seenOf s.history a) :
    (n / 2 + 1) * 256 ≤ Counter.value (table tk env).initialCount s.trace
      (k22Phase (Layout.layoutCta tk.rank bx)) := by
  let c := Layout.layoutCta tk.rank bx
  have hph : K22PhaseProgram s.trace c (k22RosterOf c) := (k22P_phase tk.L tk.rank env initH hr bx).1
  obtain ⟨-, hlen, hnd, -⟩ := k22P_rosterAll tk.L tk.rank env bx
  have adds : ∀ z ∈ s.trace, ∀ b, z.2.bump? = some b → b.counter = k22Phase c →
      z.1 ∈ k22RosterOf c ∧ b.op = .add ∧ b.amount = 1 := by
    intro z hz b hz' hc'
    obtain ⟨hm, hh⟩ := hph.bump hz hz' hc'
    rw [hh] at hz'; cases hz'
    exact ⟨hm, rfl, rfl⟩
  rw [k22_value_eq_sum hnd adds]
  apply le_trans _ (Nat.le_add_left _ _)
  rw [← hlen]
  apply roster_sum_ge
  intro a ha
  obtain ⟨t, ht, rfl⟩ := List.mem_map.mp ha
  have hm : K22Matched (k22PFull tk.L tk.rank) (.thread (Layout.layoutCta tk.rank bx) (t / 32) t) :=
    k22PThreads_matched.mpr ⟨rfl, hb, List.mem_range.mp ht⟩
  have hseen : n ≤ seenOf s.history (.thread c (t / 32) t) := by
    by_cases h : s.pc (.thread c (t / 32) t) = none
    · exact hn.le.trans (k22P_noEarlyFinish tk.h tk.hr env initH hr hm h)
    · exact hmin _ h
  have heq := genK22C_seen_eq_phaseCountR _ _ _ _ _ _ _ _ hr hph (t / 32) t s.history.length
  rw [List.take_length] at heq
  rw [heq] at hseen
  rw [hph.arrivals]
  change n ≤ phaseCount s.trace c (.thread c (t / 32) t) at hseen
  change n / 2 + 1 ≤ (phaseCount s.trace c (.thread c (t / 32) t) + 1) / 2
  omega

/-- A minimally advanced waiting thread can always fire. In a return phase, each member
of its CTA has already contributed the corresponding arrival, including finished members. -/
private theorem waiting_step (hr : chain tk env initH s u)
    {a : Agent} {e t k} (hp : s.pc a = some (.waiting e t k))
    (hmin : ∀ b, s.pc b ≠ none → seenOf s.history a ≤ seenOf s.history b) :
    ∃ y, step (table tk env) s (.agent a) y := by
  obtain ⟨bx, tx, hb, ht, rfl⟩ := live hr hp
  obtain ⟨rfl, rfl, hn⟩ := waiting_half hr hp
  let c := Layout.layoutCta tk.rank bx
  let old := Counter.value (table tk env).initialCount s.trace (SyncCut.phaseObject c 256)
  have hcount : s.count? (table tk env).initialCount (SyncCut.phaseObject c 256) = some old := rfl
  have hpend := (simReach_rel hr).pendG
  unfold SyncCut.half at hp
  split at hp <;> rename_i he
  · exact ⟨_, .fire hp (by simp [Agent.within])
      (.cons (by simp [Event.AccessibleBy, Event.accesses, Bump.accesses, SyncCut.phaseObject])
        (by simp [Event.accesses, Bump.accesses, SyncCut.phaseObject])
        (by simp [PendingFence, hpend])
        (.bump _ _ old (fun _ => hcount)) (.nil _))⟩
  · exact ⟨_, .fire hp (by simp [Agent.within])
      (.cons (by simp [Event.AccessibleBy, Event.accesses, SyncCut.phaseObject])
        (by simp [Event.accesses, SyncCut.phaseObject]) (by simp [PendingFence, hpend])
        (.wait _ _ _ _ _ old hcount (wait_threshold hr hb hn he hmin)) (.nil _))⟩

private theorem ready_bound (hr : chain tk env initH s u)
    {a : Agent} {pc} (hp : s.pc a = some (.ready pc)) : seenOf s.history a ≤ 4 := by
  obtain ⟨c, t, rfl⟩ := (simReach_rel hr).pcDomG _ (by rw [hp]; rfl)
  have hT := (simReach_rel hr).pcSim c t
  rw [hp] at hT
  rcases hT with ⟨h, -⟩ | ⟨bx, body, -, hcur, hseen⟩
  · cases h
  have hj : k22J tk.L bx ≤ 1 := by unfold k22J; split <;> decide
  generalize u.pc _ = hu at hcur hseen
  cases hcur with
  | start p _ =>
    have := hseen.2.2.2.2.2.2.2.2.1 p rfl rfl
    omega
  | betweenHalves p _ _ _ _ _ _ _ hh =>
    have := hseen.2.2.1 p rfl hh
    omega
  | afterExpBarrier p _ _ _ | afterBarrier p _ =>
    have := hseen.2.2.2.2.1 p rfl rfl
    omega

/-- Count a ready segment and a fire separately. A live thread has at most four
barrier halves and one final segment. -/
private def remaining (x : Config PC) (a : Agent) : Nat :=
  match x.pc a with
  | none => 0
  | some (.ready _) => 9 - 2 * seenOf x.history a
  | some (.waiting ..) => 8 - 2 * seenOf x.history a

private def agents (tk : Input) : List Agent :=
  (List.range tk.L.numSMs).flatMap fun b => k22RosterOf (Layout.layoutCta tk.rank b)

private def budget (tk : Input) (x : Config PC) : Nat := ((agents tk).map (remaining x)).sum

private theorem sum_decrease (xs : List Agent) {f g : Agent → Nat} {a : Agent}
    (ha : a ∈ xs) (hlt : f a < g a) (heq : ∀ b, b ≠ a → f b = g b) :
    (xs.map f).sum < (xs.map g).sum := by
  have mono : ∀ ys : List Agent, (ys.map f).sum ≤ (ys.map g).sum := by
    intro ys
    induction ys with
    | nil => exact le_rfl
    | cons b ys ih =>
      rw [List.map_cons, List.map_cons, List.sum_cons, List.sum_cons]
      exact Nat.add_le_add (if h : b = a then h ▸ hlt.le else (heq b h).le) ih
  induction xs with
  | nil => cases ha
  | cons b xs ih =>
    rw [List.map_cons, List.map_cons, List.sum_cons, List.sum_cons]
    by_cases h : b = a
    · subst b; exact Nat.add_lt_add_of_lt_of_le hlt (mono xs)
    · rw [heq b h]
      exact Nat.add_lt_add_left (ih ((List.mem_cons.mp ha).resolve_left (Ne.symm h))) _

private theorem budget_step (hr : chain tk env initH s u) {y : Config PC} {ch}
    (st : step (table tk env) s ch y) : budget tk y < budget tk s := by
  cases ch with
  | delivery _ =>
    cases st with
    | deliver ho => rw [(simReach_rel hr).pendG] at ho; simp at ho
  | agent a =>
    apply sum_decrease (a := a)
    · have hsome : ∃ cur, s.pc a = some cur := by
        cases st with
        | segment hp | fire hp => exact ⟨_, hp⟩
      obtain ⟨_, hp⟩ := hsome
      obtain ⟨bx, tx, hb, ht, rfl⟩ := live hr hp
      exact List.mem_flatMap.mpr ⟨bx, List.mem_range.mpr hb,
        List.mem_map.mpr ⟨tx, List.mem_range.mpr ht, rfl⟩⟩
    · have st' := st
      cases st with
      | @segment _ pc seg mem hp =>
        have hb := ready_bound hr hp
        simp only [remaining, Function.update_self, hp, seenOf_seg]
        cases (table tk env).program a |>.next pc s.mem <;> simp only [Next.cursor] <;> omega
      | @fire _ e t k fin vs hp =>
        have hlt := k22_step_fire_seen st' hp
        obtain ⟨bx, tx, _, _, rfl⟩ := live hr hp
        have hn := (waiting_half hr hp).2.2
        have hj : k22J tk.L bx ≤ 1 := by unfold k22J; split <;> decide
        dsimp only at hlt hn
        simp only [remaining, Function.update_self, hp]
        omega
    · intro b hba
      obtain ⟨h1, h2⟩ := k22NF_step_other _ _ _ _ _ _ _ _ (simReach_rel hr) st
        (A := b) (by simp [Ne.symm hba])
      unfold remaining
      rw [h1, h2]

private theorem terminal (hr : chain tk env initH s u)
    (hstop : ∀ ch y, ¬ step (table tk env) s ch y) :
    Complete s ∨ Fault (table tk env) s := by
  classical
  by_cases hdone : ∀ a, s.pc a = none
  · exact .inl ⟨hdone, by simp [(simReach_rel hr).pendG]⟩
  let Q : Nat → Prop := fun n => ∃ a, s.pc a ≠ none ∧ seenOf s.history a = n
  have hex : ∃ n, Q n := by
    obtain ⟨a, ha⟩ := not_forall.mp hdone
    exact ⟨_, a, ha, rfl⟩
  obtain ⟨a, ha, he⟩ := Nat.find_spec hex
  have hmin : ∀ b, s.pc b ≠ none → seenOf s.history a ≤ seenOf s.history b :=
    fun b hb => he.symm ▸ Nat.find_min' hex ⟨b, hb, rfl⟩
  cases hp : s.pc a with
  | none => exact absurd hp ha
  | some cur =>
    cases cur with
    | ready pc => exact .inr (.inl ⟨_, _, hp, fun ⟨_, st⟩ => hstop _ _ st, trivial⟩)
    | waiting e t k =>
      obtain ⟨_, st⟩ := waiting_step hr hp hmin
      exact False.elim (hstop _ _ st)

private theorem run_chain (tk : Input)
    (env : Dist.Launch Unit) (initH : DistState) {sched : Schedule}
    (hrun : Run (table tk env) ((table tk env).initial (k22PMem tk.L tk.L.numRanks tk.rank)) sched s) :
    ∃ u, chain tk env initH s u := by
  obtain ⟨-, _, u, -, -, hr⟩ := k22P_run tk.h tk.hr tk.hrng env initH hrun
  exact ⟨u, hr⟩

/-- UNSIGNED. Every prefix extends to a terminal configuration. At that endpoint either
all threads have finished or a ready segment is stuck. Waiting alone cannot deadlock K22. -/
theorem k22_terminal_extension (tk : Input)
    (env : Dist.Launch Unit) (initH : DistState) {sched : Schedule}
    {f : Config (Except String Scale.Cursor)}
    (hrun : Run (launch tk.L tk.rank env)
      (initial tk.L tk.rank env) sched f) :
    let l := launch tk.L tk.rank env
    ∃ rest g, Run l f rest g ∧ (∀ ch y, ¬ step l g ch y) ∧
      ¬ DataRace l g.history ∧ (Complete g ∨ Fault l g) := by
  classical
  let Q : Nat → Prop := fun n => ∃ rest g, Run (table tk env) f rest g ∧ budget tk g = n
  have hex : ∃ n, Q n := ⟨_, [], f, .nil _, rfl⟩
  obtain ⟨rest, g, hrest, he⟩ := Nat.find_spec hex
  have hfull := run_append' hrun hrest
  obtain ⟨u, hr⟩ := run_chain tk env initH hfull
  have hstop : ∀ ch y, ¬ step (table tk env) g ch y := by
    intro ch y st
    have hle := Nat.find_min' hex (m := budget tk y) ⟨_, _, k22_run_snoc hrest st, rfl⟩
    exact (budget_step hr st).not_ge (Nat.le_trans he.le hle)
  exact ⟨rest, g, hrest, hstop, k22P_generated_drf tk.h tk.hr tk.hrng env _ _ hfull,
    terminal hr hstop⟩

/-! ## Segment accessibility and the remaining execution checks -/

private theorem start_home (tk : Input) (env : Dist.Launch Unit) (a : Agent) (p : Scale.Cursor)
    (hp : (table tk env).start a = some (.ok p)) : Expr.Home (table tk env).symm a p.names := by
  rcases genLaunchC_start_cases _ _ _ _ _ hp with ⟨_, h⟩ | ⟨x, f, tx, hx, ha, hf, he⟩
  · cases h
  cases he
  rw [ha] at hx
  obtain ⟨bx, t, _, _, _, rfl⟩ := k22PThreads_eq hx
  rw [k22PDims_eq _ _ tk.h.hT] at hf
  change Expr.Home _ _ f.names
  rw [(k22P_frame hf).1, ha, k22PArgs_agent]
  intro n r hm
  simp [k22PTens, k22PCaps] at hm
  rcases hm with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;>
    exact ⟨trivial, .inl rfl⟩

private theorem no_inflight (hr : chain tk env initH s u) (q : Addr) : ¬ InFlight s.trace q := by
  rintro ⟨tf, htf, -⟩
  have hz : s.trace.countP (fun x => x.2 = .initiate tf) = 0 := by
    rw [List.countP_eq_zero]
    intro x hx
    simp
    obtain ⟨o, ho, hox⟩ := List.mem_filterMap.mp hx
    cases o with
    | segment => cases hox
    | delivered => cases hox; simp
    | issued a e =>
      cases hox
      obtain ⟨w, hw⟩ := List.mem_iff_getElem?.1 ho
      obtain ⟨-, _, _, _, -, he⟩ :=
        genK22C_issued_halfR _ _ _ _ _ _ _ _ hr (by simp [Launch.initial]) hw
      exact fun h => half_not_initiate (he.symm.trans h)
  simp [Transfer.pending, hz] at htf

private theorem ready_step (hr : chain tk env initH s u) {a : Agent} {p : Scale.Cursor}
    (hp : s.pc a = some (.ready (.ok p))) {mem}
    (hs : (((table tk env).program a).segment (.ok p)).run s.mem = some mem) :
    ∃ y, step (table tk env) s (.agent a) y := by
  obtain ⟨bx, tx, hb, ht, rfl⟩ := live hr hp
  obtain ⟨x, hx, ha⟩ := (k22PThreads_matched (world := tk.L.numRanks) (S := fun _ => Bool.true)).mpr ⟨rfl, hb, ht⟩
  rw [← ha] at hp hs ⊢
  have h := run_cut _ _ _ _ _ (simReach_runs hr).1.choose_spec x.threadAgent
  rw [hp] at h
  have hhome := h.2.1 (start_home tk env _) p rfl
  rw [← ScaleArgs.worker_agent] at hhome
  refine ⟨_, .segment hp rfl ?_ ?_ hs⟩
  · rw [genLaunchC_program hx]
    exact ScaleArgs.worker_agent _
  · intro q hq
    refine ⟨?_, no_inflight hr q⟩
    rw [genLaunchC_program hx] at hq
    rw [← ScaleArgs.worker_agent]
    exact Unroll.program_segment_home (Exec.threadLibraryAt_contractsHome _ _ _ _ _ _)
      (k22Worker_allocsScoped _) _ _ hhome _ q hq
private theorem mid_step (hr : chain tk env initH s u) {bx tx k : Nat} {p : Scale.Cursor}
    (hp : s.pc (.thread (Layout.layoutCta tk.rank bx) (tx / 32) tx) = some (.ready (.ok p)))
    (hm : K22Matched (k22PFull tk.L tk.rank) (.thread (Layout.layoutCta tk.rank bx) (tx / 32) tx))
    (hc : p.code = []) (hpend : p.pending = none) (ht : p.terminal = none)
    {ss} (hrest : p.rest = Scale.Cursor.syncThreads :: ss)
    (hn : SyncCut.threadsOf p.names = .ok 256) (hk : SyncCut.phaseOf p.names = .ok k)
    (ho : k % 2 = 1) :
    ∃ y, step (table tk env) s (.agent (.thread (Layout.layoutCta tk.rank bx) (tx / 32) tx)) y := by
  obtain ⟨x, hx, ha⟩ := hm
  refine ready_step hr hp (mem := s.mem) ?_
  rw [← ha, (genLaunchC_program_nested hx (.inr (by rw [hc]; rfl))).1]
  obtain ⟨_, hcut, -⟩ := GeneratedLayout.Cursor.cut_mid_resume
    (layout := x.signalRegion) ((ScaleArgs.worker_agent x).trans ha) ht hrest hn hk ho s.mem
  simp only [Scale.Cursor.frame] at hcut
  have hl : p.localPrefix = .ok [] := by simp [Scale.Cursor.localPrefix, hc, Macro.anyNestedList]
  simp [Nested.program, Nested.walk, hc, Macro.anyNestedList, Nested.flat, Walk.fx, Exec.Fx.segment,
    Scale.Cursor.checkedEffect, Scale.Cursor.effect, hl, hpend, LocalWord.writeback, Exec.Fx.seq,
    Exec.Fx.ok, Exec.Fx.cond, Exec.stmtsFx, Scale.Cursor.frame, hcut, bind, Except.bind, Functor.map, Except.map,
    Except.toOption]

/-! ## Execution before the last barrier -/

open Lean VeriTile.TileLang.Exec

private theorem topk_stable (hr : chain tk env initH s u) (o : Nat) :
    s.mem.cell ⟨.global tk.rank, "topk_idx", o⟩ = (k22PMem tk.L tk.L.numRanks tk.rank).cell ⟨.global tk.rank, "topk_idx", o⟩ :=
  run_cell_keep (simReach_runs hr).1.choose_spec
    (genK22C_topkG_start _ _ _ _ _ (k22P_tensorsAvoid_topk tk.L tk.rank o))
    (genK22C_cellKeepCut _ _ _ _ _ (k22WalkSync_topkG _ _ _ rfl)
      (k22WalkKeeps_topkG _ _ _ rfl) (fun q hq => k22WalkG_noLoopHide _ _ q hq.1))

private theorem walk_step (hr : chain tk env initH s u) {a : ScaleArgs}
    (ha : (k22PFull tk.L tk.rank) a.threadAgent = some a) {p : Scale.Cursor}
    (hp : s.pc a.threadAgent = some (.ready (.ok p))) {f : Expr.Frame} {r}
    (hw : (Nested.walk a.worker a.signalRegion p
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).run
        (p.frame s.mem) = .ok (f, r)) :
    ∃ y, step (table tk env) s (.agent a.threadAgent) y := by
  have h := run_cut _ _ _ _ _ (simReach_runs hr).1.choose_spec a.threadAgent
  rw [hp] at h
  refine ready_step hr hp (mem := f.memory) ?_
  rw [(genLaunchC_program_nested ha (.inl (k22WalkG_noLoopHide _ _ p h.1))).1]
  change (Prod.fst <$> (Nested.walk a.worker a.signalRegion p _).run
    (p.frame s.mem)).toOption.map (·.memory) = _
  rw [hw]
  rfl
private theorem start_step (hr : chain tk env initH s u)
    {bx tx : Nat} {p : Scale.Cursor}
    (hp : s.pc (.thread (Layout.layoutCta tk.rank bx) (tx / 32) tx) = some (.ready (.ok p)))
    (hu : u.pc (.thread (Layout.layoutCta tk.rank bx) 0 tx) = some (.ready (k22StartPC tk.L bx tx)))
    (hfirst : bx < tk.L.smBegin ∨
      seenOf s.history (.thread (Layout.layoutCta tk.rank bx) (tx / 32) tx) = 0) :
    ∃ y, step (table tk env) s (.agent (.thread (Layout.layoutCta tk.rank bx) (tx / 32) tx)) y := by
  obtain ⟨hb, ht⟩ := k22Hand_range (simReach_rel hr).handRun.choose_spec (by rw [hu]; rfl)
  have htx : tx < 256 := tk.h.h256 ▸ ht
  obtain ⟨a, hth, ha⟩ := (k22PThreads_matched (world := tk.L.numRanks) (S := fun _ => Bool.true)).mpr ⟨rfl, hb, htx⟩
  obtain ⟨hstartE, hstartR⟩ := k22P_startTables tk.hr tk.hw tk.h.hg tk.h.hT tk.h.h4 tk.h.hsm8 tk.h.h8 tk.h.hn
    (by have := tk.h.hnr; omega) (fun _ => Bool.true) (k22WEnvR env)
    (σ := k22PMem tk.L tk.L.numRanks tk.rank) rfl (k22PMem tk.L tk.L.numRanks tk.rank) k22WCfg k22WClear
  have h0 := (k22Reach_start_eq hr hp hu hfirst).symm.trans hp
  rw [← ha] at h0
  have hag := (ScaleArgs.worker_agent a).trans ha
  rcases Nat.lt_or_ge bx tk.L.smBegin with hsm | hsm
  · obtain ⟨f0, hf0, _, _, _, _, _, _, _, _, _, _, _, _, hph, -⟩ := hstartE hsm hth ha
    have hn : p.names.lookup SyncCut.phaseName = none := by
      cases hf0.symm.trans h0
      exact hph
    obtain ⟨h256, hB, hEPS, -, hS, -⟩ := (k22P_localStep_pairs tk.h tk.hr tk.hrng env initH
      (u0 := (Layout.k22Launch tk.L tk.rank {}).initial initH)).2
    obtain ⟨x, q, ne, hx, -, hagt, ht', he, hctx, hkc, _, htodo, hsig, hpend, hf, hbx, heps,
      hne, hth256, hnt, hfi, hfj, htopk, _, hNE, hb', hner, hexp⟩ := hS hr hsm hp hu
    cases he
    have hterm : p.terminal = none := by
      have h := run_cut _ _ _ _ _ (simReach_runs hr).1.choose_spec
        (.thread (Layout.layoutCta tk.rank bx) (tx / 32) tx)
      rw [hp] at h
      exact h.1.1
    obtain ⟨hcta, -⟩ := k22Worker_of_agent hagt
    have hag' : x.worker.agent = .thread x.worker.cta (tx / 32) tx := by
      rw [ScaleArgs.worker_agent, hagt, hcta]
    obtain ⟨g1, h1, g2, h2, -⟩ := genK22_expertSeg_handCounts k22WCfg k22WClear tk.L tk.rank bx tx
      (tx / 32) x.worker ht' hctx hkc hag' (k22Worker_tid x) (k22Worker_storage_ne x)
      (k22Worker_storage_exp x).1 (k22Worker_storage_exp x).2 _ hf hbx heps hne hth256 hnt hfi hfj
      htopk h256 hB hEPS hNE hb' hner
    obtain ⟨g1', h1', hb1, he1, hth1, hph1, -⟩ := genK22_lowHead8_ok k22WCfg k22WClear
      ht' x.worker hctx hkc hag' (k22Worker_tid x) (k22Worker_storage_ne x) _
      hf hbx heps hne ⟨by omega, hb'⟩ hner
    cases h1.symm.trans h1'
    have hg1 : Expr.eval g1 expertGuard = .ok (.boolean Bool.true) := by
      rw [eval_expertGuard hb1 he1, decide_eq_true (lt_min (by omega) hexp)]
    obtain ⟨hn2, -, -⟩ := dl95C_take1_fields k22WCfg k22WClear x.worker _ h2
    have hthr : SyncCut.threadsOf g2.names = .ok 256 := by rw [hn2]; exact hth1
    have hk0 : SyncCut.phaseOf g2.names = .ok 0 := by
      rw [hn2, hph1]
      show SyncCut.phaseOf p.names = _
      simp [SyncCut.phaseOf, hn]
    rw [← hagt] at hp ⊢
    exact walk_step hr hx hp (genK22C_expertBarrier_walkRun k22WCfg k22WClear ⟨rfl⟩ rfl rfl
      x.worker x.signalRegion p htodo hsig hpend hterm hag' s.mem h1 hg1 h2 hthr hk0)
  · obtain ⟨f0, hp0, σ1, args, ne, nr, hf0, hbs, hfc, hlc, -, hctx, hcta, -, -, hf, hph, hbx,
      hne, hnr, hb31, hner, hnrr, hrb, hrank⟩ := hstartR hsm hth ha
    cases hp0.symm.trans h0
    have hk : K22Consts a.consts := k22Consts_of_captures k22WCfg args (hlc _ a hth)
    obtain ⟨heps, hrps, hne', hnr', -⟩ := k22Frame_of_captures_dyn hf0 hbs hfc hk
    have hag' : a.worker.agent = .thread a.worker.cta (tx / 32) tx := by rw [hcta]; exact hag
    have hst2 : a.worker.storage `rank_begin_idx ≠ a.worker.storage `rank_end_idx := by
      show (`rank_begin_idx : Name).toString (escape := Bool.false) ≠
        (`rank_end_idx : Name).toString (escape := Bool.false)
      decide
    obtain ⟨g1, g2, g3, h1, hg1, h2, hg2, h3, hn, hk0⟩ := genK22C_headRuns_of_frame
      k22WCfg k22WClear ⟨rfl⟩ bx tx (tx / 32) a.worker htx hctx (by rw [k22Worker_consts]; exact hk)
      hag' (k22Worker_tid a) (k22Worker_storage_ne a) hst2
      ((Scale.Cursor.start f0 (k22LowBody k22WCfg k22WClear tx) []).frame s.mem) hf hph hbx heps
      (hne' hne) hrps (hnr' hnr) hb31 hner hnrr hrb hrank
    rw [← ha] at hp ⊢
    exact walk_step hr hth hp (genK22C_clearBarrier_walkRun k22WCfg k22WClear ⟨rfl⟩ rfl rfl
      a.worker a.signalRegion _ rfl rfl rfl rfl hag s.mem h1 hg1 h2 hg2 h3 hn hk0)

private theorem output_dtype (hr : chain tk env initH s u) (hc : LoweredAllocs k22WCfg)
    {bx tx : Nat} {p : Scale.Cursor}
    (hp : s.pc (.thread (Layout.layoutCta tk.rank bx) (tx / 32) tx) = some (.ready (.ok p)))
    {n : Name} (hn : n = `num_tokens_per_expert ∨ n = `num_tokens_per_rank) {r : Expr.Region}
    (hl : p.names.lookup n = some (.region r)) : r.dtype = .int ∧ r.int64 = Bool.false := by
  obtain ⟨b, t, hb, ht, he⟩ := live hr hp
  simp [Layout.layoutCta] at he
  obtain ⟨rfl, _, rfl⟩ := he
  have hs := genLaunchC_start_lowered (k22WEnvR env) (k22PMem tk.L tk.L.numRanks tk.rank) (k22PFull tk.L tk.rank)
    (vals := (k22PVals tk.L)) k22WCfg k22WClear hc (k22PThreads_self rfl hb ht)
    (evalQueryNat_tx (k22PArgs tk.L tk.L.numRanks tk.rank bx tx) rfl rfl ht)
  obtain ⟨f0, hf0⟩ := k22P_frame_ok tk.hr tk.hw tk.h.hg hb ht (σ := k22PMem tk.L tk.L.numRanks tk.rank) rfl
  rw [k22PDims_eq _ _ tk.h.hT, hf0, k22PArgs_agent] at hs
  have h := run_cut _ _ _ _ _ (simReach_runs hr).1.choose_spec
    (.thread (Layout.layoutCta tk.rank bx) (tx / 32) tx)
  rw [hp] at h
  have heq := h.2.2 p _ rfl hs n (by rcases hn with rfl | rfl <;> decide)
    (by intro t; rw [k22Low_rebinds]; rcases hn with rfl | rfl <;> decide +kernel)
  rw [heq] at hl
  change f0.names.lookup n = _ at hl
  rw [(k22P_frame hf0).1] at hl
  rcases hn with rfl | rfl
  · change some (Expr.Scalar.region ⟨⟨.global tk.rank, "num_tokens_per_expert", 0⟩,
      Expr.denseAxes [tk.L.numExperts], .int, Bool.false⟩) = _ at hl
    cases hl; exact ⟨rfl, rfl⟩
  · change some (Expr.Scalar.region ⟨⟨.global tk.rank, "num_tokens_per_rank", 0⟩,
      Expr.denseAxes [tk.L.numRanks], .int, Bool.false⟩) = _ at hl
    cases hl; exact ⟨rfl, rfl⟩

/-! ## Reduction on expert CTAs

The loop and final store below adapt the sibling #2597 negative example's execution
proof (2cf1363aa, GeneratedK22Refute.lean) to the barrier-inserted launch. -/

private theorem rank_facts (tk : Input) (env : Dist.Launch Unit) (initH : DistState)
    :
    (∀ {s u bx tx a p}, chain tk env initH s u → tk.L.smBegin ≤ bx →
      (k22PFull tk.L tk.rank) (ScaleArgs.threadAgent a) = some a →
      a.threadAgent = .thread (Layout.layoutCta tk.rank bx) (tx / 32) tx →
      s.pc (.thread (Layout.layoutCta tk.rank bx) (tx / 32) tx) = some (.ready (.ok p)) →
      u.pc (.thread (Layout.layoutCta tk.rank bx) 0 tx) = some (.ready (k22StartPC tk.L bx tx)) →
      seenOf s.history (.thread (Layout.layoutCta tk.rank bx) (tx / 32) tx) = 2 →
      K22RankSegAt k22WCfg k22WClear tk.L tk.rank a bx tx p s.mem) ∧
    (∀ {s u bx tx p}, chain tk env initH s u → tk.L.smBegin ≤ bx →
      s.pc (.thread (Layout.layoutCta tk.rank bx) (tx / 32) tx) = some (.ready (.ok p)) →
      u.pc (.thread (Layout.layoutCta tk.rank bx) 0 tx) = some (.ready (afterWaitPC tk.L bx tx)) →
      Expr.eval (p.frame s.mem) (sc `rank_begin_idx) = .ok (.integer (tk.L.rankBegin bx)) ∧
      Expr.eval (p.frame s.mem) (sc `rank_end_idx) =
        .ok (.integer (tk.L.rankBegin bx + tk.L.rankCount bx)) ∧
      (tx < tk.L.rankCount bx → ∀ rsh, (p.frame s.mem).names.lookup
        `tokens_per_rank_per_thread = some (.region rsh) →
        rsh.dtype = .int ∧ rsh.int64 = Bool.false ∧ K22RankRedSums rsh tx (p.frame s.mem).memory)) := by
  let l := k22WEnvR env
  let σ := k22PMem tk.L tk.L.numRanks tk.rank
  let L := tk.L
  let u0 := (Layout.k22Launch L tk.rank {}).initial initH
  have hh : RankClearBarrier k22WClear := ⟨rfl⟩
  have h256 := tk.h.h256
  have h8e := tk.h.h8
  have hEPS := tk.h.h4
  have hTK := tk.h.hTK
  have hREb := tk.h.hREb
  obtain ⟨hstartE, hstartR⟩ := k22P_startTables tk.hr tk.hw tk.h.hg tk.h.hT tk.h.h4 tk.h.hsm8 tk.h.h8 tk.h.hn
    (by have := tk.h.hnr; omega) (fun _ => Bool.true) l
    (σ := σ) rfl σ k22WCfg k22WClear
  have hscSW := genK22C_hscSW k22DL135StepScoped l σ (k22PFull tk.L tk.rank) (k22PVals tk.L) k22WCfg k22WClear
    (k22PThreads_wf _ _ _ _) (fun a _ => k22Worker_allocsScoped a)
  have hsc00 := GeneratedLayout.scopedCursorsW_initial (k22P_scoped_init tk.hr tk.hw tk.h.hg tk.h.hT (fun _ => Bool.true) l
    (σ := σ) rfl σ k22WCfg k22WClear)
  have hP := k22P_hP tk.h tk.hr
  have hros := k22P_hros tk.h tk.hr env
  have hinitK := genK22C_hinitK_of_hinit (L := L)
    (k22WEnvR_roster_hinit env σ (k22PFull tk.L tk.rank) (k22PVals tk.L) k22WCfg k22WClear L tk.rank).2
  have hall := k22P_hall tk.L tk.L.numRanks tk.rank
  have hviews : ∀ {bx tx : Nat} {a : ScaleArgs} {f : Expr.Frame}, L.smBegin ≤ bx →
      k22PFull L tk.rank a.threadAgent = some a →
      a.threadAgent = .thread (Layout.layoutCta tk.rank bx) (tx / 32) tx →
      K22RankLaunchAt k22WCfg k22WClear tk.rank (k22PVals L) (k22PFull L tk.rank) a bx tx f →
      K22RankViews L tk.rank (k22PVals L) a f :=
    fun _ ha _ => k22P_hviews tk.h.hT ha
  have hLb := tk.h.hLb
  have hs0 := k22ThrInv_initial l σ (k22PFull tk.L tk.rank) (k22PVals tk.L) k22WCfg k22WClear σ
  have hz := @genK22C_hzCBW l σ (k22PFull tk.L tk.rank) (k22PVals tk.L) k22WCfg k22WClear hh rfl rfl L tk.rank initH
    h256 h8e.le hscSW u0 hsc00 hros hinitK hP hall
  have htkN := @genK22C_htkN_ofArgs l σ (k22PFull tk.L tk.rank) (k22PVals tk.L) k22WCfg k22WClear hh rfl L tk.rank initH
    _ u0 hs0 hstartE hstartR (k22P_topkNames tk.h.hT)
  have hseg := @genK22C_rankSegAt_ofTopkBG l σ (k22PFull tk.L tk.rank) (k22PVals tk.L) k22WCfg k22WClear hh rfl rfl
    L tk.rank initH _ u0 h256 hEPS h8e hTK hREb (fun a _ => k22Worker_allocsScoped a) hstartR (fun _ => rfl) hviews hz
    (k22PMem_topk tk.hrng) htkN
  have hsegU := fun {x : Config PC} {v : Config K22PC} {bx tx : Nat} {a : ScaleArgs}
      {p : Scale.Cursor} (hr : chain tk env initH x v) =>
    hseg (bx := bx) (tx := tx) (a := a) (p := p) hr (topk_stable hr)
  have hNT := genK22C_numTokens_of_viewsB tk.h.hSM hstartR hall hviews
  refine ⟨hsegU, ?_⟩
  exact genK22C_hmemRGXBW l σ (k22PFull tk.L tk.rank) k22WCfg k22WClear hh rfl rfl L tk.rank initH h256 h8e.le
    hstartR hsegU hscSW hsc00 hros hinitK hP hall hNT
    (genK22C_dt4RXBW l σ (k22PFull tk.L tk.rank) k22WCfg k22WClear hh rfl rfl L tk.rank initH h256 h8e.le hstartR
      hsegU hscSW hsc00 hros hinitK hP hall hviews)
    (genK22C_cellsRXBW l σ (k22PFull tk.L tk.rank) k22WCfg k22WClear hh rfl rfl L tk.rank initH h256 h8e.le hstartR
      hsegU hscSW hsc00 hros hinitK hP hall hLb hviews hNT)

private theorem rank_step (hr : chain tk env initH s u)
    {bx tx : Nat} {p : Scale.Cursor} (hsm : tk.L.smBegin ≤ bx)
    (hp : s.pc (.thread (Layout.layoutCta tk.rank bx) (tx / 32) tx) = some (.ready (.ok p)))
    (hu : (u.pc (.thread (Layout.layoutCta tk.rank bx) 0 tx) = some (.ready (k22StartPC tk.L bx tx)) ∧
        seenOf s.history (.thread (Layout.layoutCta tk.rank bx) (tx / 32) tx) = 2) ∨
      u.pc (.thread (Layout.layoutCta tk.rank bx) 0 tx) = some (.ready (afterWaitPC tk.L bx tx))) :
    ∃ y, step (table tk env) s (.agent (.thread (Layout.layoutCta tk.rank bx) (tx / 32) tx)) y := by
  have hR := simReach_rel hr
  obtain ⟨hb, ht⟩ := k22Hand_range (bx := bx) (tx := tx) hR.handRun.choose_spec
    (by rcases hu with ⟨h, -⟩ | h <;> rw [h] <;> rfl)
  obtain ⟨a, ha, hagt⟩ := (k22PThreads_matched (world := tk.L.numRanks) (S := fun _ => Bool.true)).mpr
    ⟨rfl, hb, tk.h.h256 ▸ ht⟩
  obtain ⟨hseg, hmem⟩ := rank_facts tk env initH
  rcases hu with ⟨hu, hseen⟩ | hu
  · obtain ⟨hsig, hpend, hterm, -, -, -, g, hg, hn, hk, -⟩ := hseg hr hsm ha hagt hp hu hseen
    have hS := k22Seen_of_rel hR (bx := bx) (tx := tx) (by rw [hp]; rfl)
    rw [hp, hu] at hS
    have htodo := (hS.1 p rfl rfl).2 hseen (by simp [k22J, Nat.not_lt.mpr hsm])
    have hw := genK22C_rankSeg_walkRun k22WCfg k22WClear ⟨rfl⟩ rfl a.worker a.signalRegion p
      ((genBodyC k22WCfg k22WClear).drop 16) htodo hsig hpend hterm
      ((ScaleArgs.worker_agent a).trans hagt) s.mem hg hn hk
    rw [← hagt] at hp ⊢
    exact walk_step hr ha hp hw
  · obtain ⟨hvb, hve, hsums⟩ := hmem hr hsm hp hu
    obtain ⟨hb31, hc8, hcN⟩ := tk.h.hLb bx hsm hb
    have hpin := k22Seen_rankPostPin hR hsm hp hu
    obtain ⟨_, _, hw⟩ := genK22C_rankPost_run k22WCfg k22WClear ⟨rfl⟩ rfl tk.L tk.rank a.worker
      (by obtain ⟨_,_,_,_,_,rfl⟩ := k22PThreads_eq ha; rfl) (k22Worker_tid a)
      (k22Worker_allocsScoped a) a.signalRegion tk.h.h256 hb31 hc8 hcN (tk.h.h256 ▸ ht) (k22RankPostPin_fields hpin)
      s.mem (k22TailInv_of_rankPostPin tk.L tk.rank s.mem hagt hpin hvb hve) hsums
      (fun _ hl => output_dtype hr k22WCfg_loweredAllocs hp (.inr rfl) hl)
    rw [← hagt] at hp ⊢
    exact walk_step hr ha hp hw

private theorem expert_counts (hr : chain tk env initH s u)
    {bx tx : Nat} (hsm : bx < tk.L.smBegin)
    (hu : u.pc (.thread (Layout.layoutCta tk.rank bx) 0 tx) = some (.ready (afterWaitPC tk.L bx tx)))
    (htxc : tx < tk.L.expertCount bx) (i : Nat) (hi : i < 256) :
    s.mem.cell (φSh 4 (Layout.shExpertAddr tk.rank bx i tx)) =
      .of .int (tk.L.threadExpertCount bx i tx) := by
  let l := k22WEnvR env
  let σ := k22PMem tk.L tk.L.numRanks tk.rank
  obtain ⟨h256, hB, hEPS, -, hS, hP⟩ := (k22P_localStep_pairs tk.h tk.hr tk.hrng env initH
    (u0 := (Layout.k22Launch tk.L tk.rank {}).initial initH)).2
  have hscSW := genK22C_hscSW k22DL135StepScoped l σ (k22PFull tk.L tk.rank) (k22PVals tk.L) k22WCfg k22WClear
    (k22PThreads_wf _ _ _ _) (fun a _ => k22Worker_allocsScoped a)
  have hsc00 := GeneratedLayout.scopedCursorsW_initial (k22P_scoped_init tk.hr tk.hw tk.h.hg tk.h.hT (fun _ => Bool.true) l
    (σ := σ) rfl σ k22WCfg k22WClear)
  obtain ⟨hstartE, -⟩ := k22P_startTables tk.hr tk.hw tk.h.hg tk.h.hT tk.h.h4 tk.h.hsm8 tk.h.h8 tk.h.hn
    (by have := tk.h.hnr; omega) (fun _ => Bool.true) l
    (σ := σ) rfl σ k22WCfg k22WClear
  have hrows := genK22C_rowsRWA_chain l σ (k22PFull tk.L tk.rank) k22WCfg k22WClear ⟨rfl⟩ rfl rfl
    tk.L tk.rank initH h256 hB hEPS (k22ThrInv_initial _ _ _ _ _ _ _) hstartE
    k22P_hmatch hscSW hsc00 (fun hx => topk_stable hx)
    (fun hx _ => hS hx) hP hr hsm hu htxc
  exact genK22C_counts_rowsRWA l σ (k22PFull tk.L tk.rank) k22WCfg k22WClear tk.L tk.rank initH
    hscSW hrows i hi

private theorem expert_step (hr : chain tk env initH s u)
    {bx tx : Nat} {p : Scale.Cursor} (hsm : bx < tk.L.smBegin)
    (hp : s.pc (.thread (Layout.layoutCta tk.rank bx) (tx / 32) tx) = some (.ready (.ok p)))
    (hu : u.pc (.thread (Layout.layoutCta tk.rank bx) 0 tx) = some (.ready (afterWaitPC tk.L bx tx))) :
    ∃ y, step (table tk env) s (.agent (.thread (Layout.layoutCta tk.rank bx) (tx / 32) tx)) y := by
  obtain ⟨h256, hB, hEPS, -, -, hP⟩ := (k22P_localStep_pairs tk.h tk.hr tk.hrng env initH
    (u0 := (Layout.k22Launch tk.L tk.rank {}).initial initH)).2
  obtain ⟨a, q, ha, hagt, he, hctx, hpin, hvb, hve⟩ := hP hr hsm hp hu
  cases he
  obtain ⟨htodo, hsig, hpend, hterm, ns, hns, htx1, hth1, hfi1,
    ⟨rsh, hsh1, hshax, hshd, hsh64, hbase⟩, ⟨rout, hout1, hoax, -⟩,
    ⟨rb, re, hlb1, -, -, -, hrbS, -, -⟩,
    ⟨ne, nr, hbx1, heps1, hne1, hrps1, hnr1, hner, hnrr, hrb, hexp, hNE, hbt⟩, -⟩ := hpin
  let lib := Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan
  have hF : ∀ n, (n == SyncCut.phaseName) = Bool.false →
      (p.frame s.mem).names.lookup n = ns.lookup n := fun n hn => by
    show p.names.lookup n = _
    rw [hns, lookup_cons_ne hn, lookup_cons_ne hn]
  have hltx := (hF `tx (by decide)).trans htx1
  have hthF := (hF `threads (by decide)).trans hth1
  have hshF := (hF `tokens_per_expert_per_thread (by decide)).trans hsh1
  have houtF := (hF `num_tokens_per_expert (by decide)).trans hout1
  have hlbF := (hF `expert_begin_idx (by decide)).trans hlb1
  have hve' : Expr.eval (p.frame s.mem) (sc `expert_end_idx) = .ok (.integer (min (bx * 4 + 4) ne)) := by
    rw [← hNE]; exact hve
  have hbt' : -2^31 ≤ (bx : Int) * 4 + tx ∧ (bx : Int) * 4 + tx < 2^31 := ⟨by omega, hbt⟩
  have hgv : Expr.eval (p.frame s.mem) redGuard =
      .ok (.boolean (decide ((bx : Int) * 4 + tx < min ((bx : Int) * 4 + 4) ne))) :=
    eval_lt_int (eval_add_int hvb (eval_ident hltx) hbt') hve'
  have success : ∃ g, (stmtFx a.worker (.branch redGuard [redAlloc, redInit, redLoop, redStore] [])
      lib).run (p.frame s.mem) = .ok g := by
    by_cases hG : (bx : Int) * 4 + tx < min ((bx : Int) * 4 + 4) ne
    · have htxc : tx < tk.L.expertCount bx := by
        simp only [LayoutParams.expertCount, LayoutParams.expertEnd, LayoutParams.expertBegin, hEPS]
        omega
      have hcnt : ∀ i < 256, (p.frame s.mem).memory.cell (rowCell rsh i tx) =
          .of .int (tk.L.threadExpertCount bx i tx) := by
        intro i hi
        rw [rowCell_shExp hbase tk.L, k22φ_shExp_φSh]
        exact expert_counts hr hsm hu htxc i hi
      obtain ⟨v, hv, hsum⟩ := K22RedSums_of_counts tk.L hB h256 hcnt
      have hrbs : ∀ q ∈ regionSet rb, q ∉ regionSet (k22Var a.worker `sum) :=
        fun q hq hq' => hrbS (hq.2.symm.trans hq'.2)
      have hshs : ∀ i, rowCell rsh i tx ∉ regionSet (k22Var a.worker `sum) := fun i h => by
        obtain ⟨c, t, hsp⟩ := k22Var_local a.worker _ h
        simp [rowCell, hbase] at hsp
      obtain ⟨hd, h64⟩ := output_dtype hr k22WCfg_loweredAllocs hp (.inl rfl) houtF
      obtain ⟨g, hg, -⟩ := expert_reduce a.worker hctx (k22Worker_tid a) hltx hthF hfi1 hshF
        hshax hshd hsh64 hshs houtF hoax hlbF hrbs hvb hve' hbt' (by omega)
        (by rw [hNE]; exact min_le_right _ _) hG (by omega) hd h64 v hv hsum
      rw [dl95C_drop2 k22WCfg k22WClear rfl] at hg
      obtain ⟨g', hg', -⟩ := stmtsFx_cons_inv _ _ hg
      exact ⟨g', hg'⟩
    · rw [stmtFx_branch_run a.worker lib hgv, decide_eq_false hG, if_neg (by decide)]
      simp only [stmtsFx, Fx.ok]
      exact ⟨_, rfl⟩
  obtain ⟨g, hg⟩ := success
  have hG : ∀ n, n ≠ `sum → (n == SyncCut.phaseName) = Bool.false →
      g.names.lookup n = ns.lookup n := fun n hn hn' =>
    ((genK22C_expRed_namesExt a.worker hctx (k22Worker_tid a) lib hgv hg).lookup
      (by simpa using hn)).trans (hF n hn')
  have hst : a.worker.storage `rank_begin_idx ≠ a.worker.storage `rank_end_idx := by
    show (`rank_begin_idx : Name).toString (escape := Bool.false) ≠
      (`rank_end_idx : Name).toString (escape := Bool.false)
    decide
  have hhead : K22RankHeadIn g bx ne nr :=
    ⟨(hG `bx (by decide) (by decide)).trans hbx1,
      (hG `experts_per_sm (by decide) (by decide)).trans heps1,
      (hG `num_experts (by decide) (by decide)).trans hne1,
      (hG `ranks_per_sm (by decide) (by decide)).trans hrps1,
      (hG `num_ranks (by decide) (by decide)).trans hnr1, hner, hnrr, hrb, hexp⟩
  obtain ⟨_, _, hw⟩ := expert_tail a.worker hctx (k22Worker_tid a) hst a.signalRegion lib
    htodo hsig hpend hterm s.mem hg hhead
  rw [hagt] at hp ⊢
  exact walk_step hr ha hp hw

/-- UNSIGNED. All generated control paths of the symbolic table are fault free. Each ready
cursor takes its own segment, including at an expert or rank reduction. Unsatisfied barrier
returns satisfy the signed blocked-group rule. -/
theorem k22P_no_fault (tk : Input)
    (env : Dist.Launch Unit) (initH : DistState) (sched : Schedule)
    (f : Config (Except String Scale.Cursor))
    (hrun : Run (launch tk.L tk.rank env)
      (initial tk.L tk.rank env) sched f) :
    ¬ Fault (launch tk.L tk.rank env) f := by
  intro hf
  obtain ⟨u, hr⟩ := run_chain tk env initH hrun
  obtain ⟨bx, tx, hb, ht, ⟨p, hp⟩, hn⟩ := (k22_fault_iff _ _ _ _ _ hr).mp hf
  apply hn
  have hm : K22Matched (k22PFull tk.L tk.rank) (.thread (Layout.layoutCta tk.rank bx) (tx / 32) tx) :=
    k22PThreads_matched.mpr ⟨rfl, hb, tk.h.h256 ▸ ht⟩
  have hT := (simReach_rel hr).pcSim (Layout.layoutCta tk.rank bx) tx
  rw [hp] at hT
  rcases hT with ⟨h, -⟩ | ⟨bx', body, he, hcur, hS⟩
  · cases h
  have he' : bx = bx' := by simpa [Layout.layoutCta] using he
  subst bx'
  generalize hu : u.pc (.thread (Layout.layoutCta tk.rank bx) 0 tx) = v at hcur hS
  cases hcur with
  | start =>
    rcases Nat.lt_or_ge bx tk.L.smBegin with hsm | hsm
    · exact start_step hr hp hu (.inl hsm)
    have hj : k22J tk.L bx = 1 := by simp [k22J, Nat.not_lt.mpr hsm]
    have h9 := hS.2.2.2.2.2.2.2.2.1 p rfl rfl
    rw [hj] at h9
    have hcns : seenOf f.history (.thread (Layout.layoutCta tk.rank bx) (tx / 32) tx) = 0 ∨
        seenOf f.history (.thread (Layout.layoutCta tk.rank bx) (tx / 32) tx) = 1 ∨
        seenOf f.history (.thread (Layout.layoutCta tk.rank bx) (tx / 32) tx) = 2 := by omega
    rcases hcns with h0 | h1 | h2
    · exact start_step hr hp hu (.inr h0)
    · obtain ⟨hcode, hpend, hterm, -, hrest, hthreads, hk⟩ :=
        (hS.2.2.2.2.2.2.2.2.2.1 hj).2.2.2.2.2.2.1 p rfl rfl h1
      exact mid_step hr hp hm hcode hpend hterm hrest hthreads hk rfl
    · exact rank_step hr hsm hp (.inl ⟨hu, h2⟩)
  | betweenHalves _ _ hcode hpend hterm hrest hthreads hk _ =>
    obtain ⟨ss, hss⟩ := hrest
    exact mid_step hr hp hm hcode hpend hterm hss hthreads hk (by omega)
  | afterExpBarrier | afterBarrier =>
    rcases Nat.lt_or_ge bx tk.L.smBegin with hsm | hsm
    · exact expert_step hr hsm hp hu
    · exact rank_step hr hsm hp (.inr hu)

/-- UNSIGNED. Every generated prefix extends to completion. The empty prefix gives a
completing race-free run. No scheduler fairness assumption is required. -/
theorem k22P_completion (tk : Input)
    (env : Dist.Launch Unit) (initH : DistState) :
    let l := launch tk.L tk.rank env
    CanCompleteFromEveryPrefix l (k22PMem tk.L tk.L.numRanks tk.rank) ∧
      Completes l (k22PMem tk.L tk.L.numRanks tk.rank) := by
  have hcan : CanCompleteFromEveryPrefix (table tk env) (k22PMem tk.L tk.L.numRanks tk.rank) := by
    intro sched f hrun
    obtain ⟨rest, g, hg, -, -, hend⟩ := k22_terminal_extension tk env initH hrun
    exact ⟨rest, g, hg, hend.resolve_right
      (k22P_no_fault tk env initH _ _ (run_append' hrun hg))⟩
  obtain ⟨sched, f, hrun, hdone⟩ := hcan [] _ (.nil _)
  exact ⟨hcan, sched, f, hrun, hdone, k22P_generated_drf tk.h tk.hr tk.hrng env _ _ hrun⟩

/-- Each reachable generated segment has a sound footprint. The matching
hand prefix agrees on completion and satisfies the hand layout postcondition
if complete. This theorem makes no claim about the generated output values. -/
theorem k22P_correspondence (tk : Input) (env : Dist.Launch Unit) (initH : DistState)
    {sched : Schedule} {s : Config (Except String Scale.Cursor)}
    (hrun : Run (launch tk.L tk.rank env) (initial tk.L tk.rank env) sched s) :
    s.pending = [] ∧
    (∀ a p, s.pc a = some (.ready p) →
      (((launch tk.L tk.rank env).program a).segment p).FootprintSound) ∧
    ∃ cs u, Run (Layout.k22Launch tk.L tk.rank {})
        ((Layout.k22Launch tk.L tk.rank {}).initial initH) cs u ∧
      K22SimRel k22WCfg k22WClear tk.L tk.rank initH s u ∧
      (Complete s ↔ Complete u) ∧
      (Complete s → Layout.K22LayoutPost tk.L tk.rank initH u) := by
  obtain ⟨hpend, cs, u, hru, hR, hr⟩ := k22P_run tk.h tk.hr tk.hrng env initH hrun
  refine ⟨hpend, ?_, cs, u, hru, hR, complete_iff hR, ?_⟩
  · have hsc := k22Reach_scoped_ofDL135 k22DL135StepScoped (k22WEnvR env)
      (k22PMem tk.L tk.L.numRanks tk.rank) (k22PFull tk.L tk.rank)
      (k22PVals tk.L) k22WCfg k22WClear tk.L tk.rank initH
      (k22PMem tk.L tk.L.numRanks tk.rank) (k22PThreads_wf _ _ _ _)
      (fun a _ => k22Worker_allocsScoped a)
      (k22P_scoped_init tk.hr tk.hw tk.h.hg tk.h.hT _ _
        (σ := k22PMem tk.L tk.L.numRanks tk.rank) rfl _ _ _) hr
    exact fun _ _ hp => genK22C_segment_footprintSound _ _ _ _ _ hsc hp
  · intro hs
    exact (Layout.k22_implementsAll tk.L tk.rank {} Layout.dl85CompilerBarrier_satisfiable
      initH).2 cs u hru ((complete_iff hR).mp hs)

/-- Symbolic single-rank launch. Existence of a finite completing extension
for every generated prefix is independent of scheduler fairness. -/
theorem k22P_progress {L : LayoutParams} {rank : Rank}
    (h : K22PShape L) (hr : rank < L.numRanks)
    (hrng : ∀ t j, -2^31 ≤ L.topkIdx t j ∧ L.topkIdx t j < 2^31)
    (env : Dist.Launch Unit) :
    let l := launch L rank env
    let σ := k22PMem L L.numRanks rank
    DRF l σ ∧ (∀ sched f, Run l (l.initial σ) sched f → ¬ Fault l f) ∧
    CanCompleteFromEveryPrefix l σ ∧ Completes l σ :=
  ⟨k22P_generated_drf h hr hrng env,
    k22P_no_fault ⟨L, rank, h, hr, hrng⟩ env (k22PMem L L.numRanks rank),
    k22P_completion ⟨L, rank, h, hr, hrng⟩ env (k22PMem L L.numRanks rank)⟩

/-- Each thread of every live CTA issues the last barrier return in every
complete generated run, including the partial expert and rank tiles. -/
theorem k22P_last_return (tk : Input) (env : Dist.Launch Unit)
    {sched : Schedule} {s : Config (Except String Scale.Cursor)}
    (hrun : Run (launch tk.L tk.rank env) (initial tk.L tk.rank env) sched s)
    (hc : Complete s) (bx tx : Nat) (hbx : bx < tk.L.numSMs) (htx : tx < 256) :
    ∃ (w : Nat) (e : Emission),
      s.history[w]? = some (.issued (.thread (Layout.layoutCta tk.rank bx) (tx / 32) tx) e) ∧
      e.event = SyncCut.half (Layout.layoutCta tk.rank bx) 256 (2 * k22J tk.L bx + 1) := by
  let σ := k22PMem tk.L tk.L.numRanks tk.rank
  obtain ⟨-, _, _, -, -, hr⟩ := k22P_run tk.h tk.hr tk.hrng env σ hrun
  have hm : K22Matched (k22PFull tk.L tk.rank)
      (.thread (Layout.layoutCta tk.rank bx) (tx / 32) tx) :=
    k22PThreads_matched.mpr ⟨rfl, hbx, htx⟩
  have hs := k22P_noEarlyFinish tk.h tk.hr env σ hr hm (hc.1 _)
  have hlt : 2 * k22J tk.L bx + 1 < seenOf (s.history.take s.history.length)
      (.thread (Layout.layoutCta tk.rank bx) (tx / 32) tx) := by
    rw [List.take_length]
    exact hs
  obtain ⟨w, e, -, hw, hs'⟩ := seenOf_reach hlt
  exact ⟨w, e, hw, k22P_return_event tk.L tk.rank env σ hr hw hs'⟩

/-- A single concrete completed run on rank 10 of the 257-token fixture
witnesses all final returns, including thread 255 on both partial tiles. -/
theorem k22P_tail_returns (env : Dist.Launch Unit) :
    ∃ sched s, Run (launch k22PTail 10 env) (initial k22PTail 10 env) sched s ∧
      Complete s ∧ ∀ bx tx : Nat, bx < 11 → tx < 256 →
        ∃ (w : Nat) (e : Emission),
          s.history[w]? = some (.issued (.thread (Layout.layoutCta 10 bx) (tx / 32) tx) e) ∧
          e.event = SyncCut.half (Layout.layoutCta 10 bx) 256 (2 * k22J k22PTail bx + 1) := by
  have hrng : ∀ t j, -2^31 ≤ k22PTail.topkIdx t j ∧ k22PTail.topkIdx t j < 2^31 := by
    intro t j
    simp only [k22PTail]
    omega
  let tk : Input := ⟨k22PTail, 10, k22PTail_shape, by decide, hrng⟩
  obtain ⟨sched, s, run, hc, -⟩ := (k22P_progress tk.h tk.hr tk.hrng env).2.2.2
  refine ⟨sched, s, run, hc, fun bx tx hb ht => k22P_last_return tk env run hc bx tx ?_ ht⟩
  change bx < k22PTail.numSMs
  rwa [show k22PTail.numSMs = 11 by decide]

#axiomsClean Input.hw
#axiomsClean k22_terminal_extension
#axiomsClean k22P_last_return
#axiomsClean k22P_tail_returns

#axiomsClean k22P_no_fault
#axiomsClean k22P_completion
#axiomsClean k22P_progress
#axiomsClean k22P_correspondence

end VeriTile.Bench.TileScaleDeepEPV1.GeneratedK22ParamCorrect
