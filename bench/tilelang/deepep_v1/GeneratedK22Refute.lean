import bench.tilelang.deepep_v1.GeneratedK22Drf

/-!
# K22 generated barrier deletions (UNSIGNED, #2597)

The two edits below are measured against the generated program with the rank-clear
barrier still installed. The source cuts and the walk equations are unconditional.
The DRF reductions use *output observations* of finite prefixes, with no hypotheses on
conflict addresses, recorded accesses or happens-before. For the expert deletion,
`expert_runs` constructs both executions and `dropped_expert_not_drf` proves the race.
The corresponding comparison after the rank clear is a separate obligation.
-/

namespace VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout.Refute

open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.TileScaleDeepEPV1.Layout
  (K22BarrierCfg droppedExpertBarrierCfg droppedRankBarrierCfg layoutThread)
open VeriTile.Bench.TileScaleDeepEPV1.DL85Insertion (barrier)

def expert (cfg : K22BarrierCfg) := armOf (dl95C cfg k22WClear)
def ranks (cfg : K22BarrierCfg) := armOf (dl118C cfg k22WClear)

-- These are small reductions of the quoted, lowered program, before execution.
set_option maxRecDepth 8192 in
set_option maxHeartbeats 2000000 in
/-- UNSIGNED. Drop just the site before the expert reduction. The rank arm is byte-for-byte
the same syntax tree, including its clear. -/
theorem expert_splice :
    expert k22WCfg = (expert k22WCfg).take 1 ++ barrier :: (expert k22WCfg).drop 2 ∧
    expert droppedExpertBarrierCfg = (expert k22WCfg).take 1 ++ (expert k22WCfg).drop 2 ∧
    ranks droppedExpertBarrierCfg = ranks k22WCfg := by
  exact ⟨rfl, rfl, rfl⟩

set_option maxRecDepth 8192 in
set_option maxHeartbeats 2000000 in
/-- UNSIGNED. Drop just the rank-reduction site, retaining the clear site at index 2. -/
theorem rank_splice :
    ranks k22WCfg = (ranks k22WCfg).take 8 ++ barrier :: (ranks k22WCfg).drop 9 ∧
    ranks droppedRankBarrierCfg = (ranks k22WCfg).take 8 ++ (ranks k22WCfg).drop 9 ∧
    (ranks droppedRankBarrierCfg)[2]? = some barrier ∧
    expert droppedRankBarrierCfg = expert k22WCfg := by
  exact ⟨rfl, rfl, rfl, rfl⟩

set_option maxRecDepth 8192 in
set_option maxHeartbeats 2000000 in
/-- UNSIGNED. In every thread's lowered entry cursor, the only modified statement is
the respective branch. Both branch guards and the remainder after each branch agree. -/
theorem entry_splices (tx : Nat) :
    let intact := k22LowBody k22WCfg k22WClear tx
    k22LowBody droppedExpertBarrierCfg k22WClear tx =
      intact.take 8 ++ .branch expertGuard (expert droppedExpertBarrierCfg) [] :: intact.drop 9 ∧
    k22LowBody droppedRankBarrierCfg k22WClear tx =
      intact.take 15 ++ .branch rankGuard (ranks droppedRankBarrierCfg) [] :: intact.drop 16 := by
  exact ⟨rfl, rfl⟩

set_option maxRecDepth 8192 in
set_option maxHeartbeats 2000000 in
/-- UNSIGNED. A control against using the intact program for either counterfactual.
Skip precisely the allocation, clear and clear barrier on the rank path. -/
theorem site_controls :
    Macro.anyNestedList (Cursor.site []) (expert droppedExpertBarrierCfg) = Bool.false ∧
    Macro.anyNestedList (Cursor.site []) (expert k22WCfg) = Bool.true ∧
    Macro.anyNestedList (Cursor.site []) ((ranks droppedRankBarrierCfg).drop 3) = Bool.false ∧
    Macro.anyNestedList (Cursor.site []) ((ranks k22WCfg).drop 3) = Bool.true := by
  decide +kernel

/-- UNSIGNED. With the expert barrier removed, the producer and reduction are executed
as one plain list by the nested walker. This equation includes its error path. -/
theorem expert_walk (ctx : Worker) (chk : List Statement → Expr.Frame → Except String Unit)
    (lib : Ops.Library) (after : List Statement) (K : Walk) (f : Expr.Frame) :
    (Nested.walkL ctx [] chk (expert droppedExpertBarrierCfg) after K lib).run f =
      (stmtsFx ctx (expert droppedExpertBarrierCfg) lib).run f >>= K.run :=
  walkL_plain ctx [] chk lib _ after K site_controls.1 f

/-- UNSIGNED. After the rank clear, the producer and rank reduction run as one plain list. -/
theorem rank_walk (ctx : Worker) (chk : List Statement → Expr.Frame → Except String Unit)
    (lib : Ops.Library) (after : List Statement) (K : Walk) (f : Expr.Frame) :
    (Nested.walkL ctx [] chk ((ranks droppedRankBarrierCfg).drop 3) after K lib).run f =
      (stmtsFx ctx ((ranks droppedRankBarrierCfg).drop 3) lib).run f >>= K.run :=
  walkL_plain ctx [] chk lib _ after K site_controls.2.2.1 f

/-! ## An observable interference test for adjacent generated segments -/

-- A difference at q need not mean q itself is the conflicting cell: the two threads
-- can write distinct outputs and communicate through a shared reduction row.
private theorem interference {a b : Segment} {x y w z : DistState} {q : Addr}
    (sa : a.FootprintSound) (sb : b.FootprintSound)
    (ab : ¬ a.agent.within b.agent) (ba : ¬ b.agent.within a.agent)
    (ha : a.run x = some y) (hb : b.run x = some w) (hc : b.run y = some z)
    (keep : y.cell q = x.cell q) (diff : z.cell q ≠ w.cell q) :
    ∃ p, p ∈ a.writes x ∧ p ∈ b.reads y := by
  by_contra disjoint
  have agree : DistState.AgreesOn (b.reads y) y x :=
    fun p hp => sa.frame _ _ ha p fun hw => disjoint ⟨p, hw, hp⟩
  have same := (sa.confined _ _ ha).2 b.agent ba ab
  have rev : DistState.SameLocal b.agent y x := by
    unfold DistState.SameLocal at *
    exact (congrArg (fun v => { v with mem := (x.view b.agent).mem }) same).symm
  obtain ⟨_, writes, determine⟩ := sb.reads_determine _ _ agree rev
  obtain ⟨w', hw', obs, _⟩ := determine _ hc
  rw [hb] at hw'
  cases hw'
  apply diff
  by_cases h : q ∈ b.writes y
  · exact obs q h
  · exact (sb.frame _ _ hc q h).trans (keep.trans (sb.frame _ _ hb q (by rwa [writes])).symm)

private theorem adjacent {P : Type} {l : Launch P} {h : History} {p : Addr}
    {i : Nat} {a b : Agent} {R W R' W' : Set Addr}
    (ne : a ≠ b) (hi : h[i]? = some (.segment a R W))
    (hj : h[i+1]? = some (.segment b R' W')) : ¬ HB l h p i (i+1) := by
  intro hhb
  cases hhb with
  | tail h₁ h₂ =>
    have hlt := HB.lt h₁
    have hlt' : _ < i + 1 := h₂.choose_spec.choose_spec.2.2.1
    omega
  | single edge =>
    obtain ⟨_, _, hx, hy, _, rel⟩ := edge
    rw [hi] at hx
    rw [hj] at hy
    cases hx
    cases hy
    rcases rel with ⟨c, hx, hy⟩ | round | ⟨_, _, ev, _⟩ | ⟨_, _, _, _, ev, _⟩ | count | bar | quiet
    · simp only [Occurrence.program?, Option.some.injEq] at hx hy
      exact ne (hx.trans hy.symm)
    · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, ev, _⟩ := round
      simp [hi, Occurrence.event?] at ev
    · simp [Occurrence.event?] at ev
    · simp [Occurrence.event?] at ev
    · obtain ⟨_, _, _, _, _, _, _, _, _, _, ev, _⟩ := count
      simp [hi, Occurrence.event?] at ev
    · obtain ⟨_, _, _, _, _, _, ev, _⟩ := bar
      rw [hi] at ev
      cases ev
    · obtain ⟨_, _, _, _, _, _, _, _, ev, _⟩ := quiet
      rw [hi] at ev
      cases ev

private theorem successful {P : Type} {l : Launch P} {x y : Config P} {a : Agent} {pc : P}
    (hp : x.pc a = some (.ready pc)) (h : step l x (.agent a) y) :
    ((l.program a).segment pc).agent = a ∧ ((l.program a).segment pc).run x.mem = some y.mem := by
  cases h with
  | segment atPC code owner _ suc =>
    rw [hp] at atPC
    cases atPC
    subst code
    exact ⟨owner, suc⟩
  | fire atPC => rw [hp] at atPC; cases atPC

/-- UNSIGNED. Schedule the writer immediately before the reader. Compare with the
reader alone from the same prefix. If the writer leaves the observed output alone
but changes the reader's result, the longer prefix witnesses a data race. -/
theorem race_of_output_change {P : Type} {l : Launch P} {x y w z : Config P}
    {bx : Nat} {pa pb : P} {q : Addr}
    (ha : x.pc (layoutThread 0 bx 1) = some (.ready pa))
    (hb : x.pc (layoutThread 0 bx 0) = some (.ready pb))
    (sa : ((l.program (layoutThread 0 bx 1)).segment pa).FootprintSound)
    (sb : ((l.program (layoutThread 0 bx 0)).segment pb).FootprintSound)
    (A : step l x (.agent (layoutThread 0 bx 1)) y)
    (B : step l x (.agent (layoutThread 0 bx 0)) w)
    (C : step l y (.agent (layoutThread 0 bx 0)) z)
    (keep : y.mem.cell q = x.mem.cell q) (diff : z.mem.cell q ≠ w.mem.cell q) :
    DataRace l z.history := by
  have ne : layoutThread 0 bx 1 ≠ layoutThread 0 bx 0 := by simp [layoutThread]
  have hc := (step_pc_frame A _ ne.symm).trans hb
  obtain ⟨oa, ra⟩ := successful ha A
  obtain ⟨ob, rb⟩ := successful hb B
  obtain ⟨p, hw, hr⟩ := interference sa sb (by rw [oa, ob]; exact ne)
    (by rw [oa, ob]; exact ne.symm) ra rb (successful hc C).2 keep diff
  have hy := (step_segment_after ha A).2
  have hz := (step_segment_after hc C).2
  let a := layoutThread 0 bx 1
  let b := layoutThread 0 bx 0
  let first := (l.program a).segment pa
  let second := (l.program b).segment pb
  have hi : z.history[x.history.length]? =
      some (.segment a (first.reads x.mem) (first.writes x.mem)) := by
    rw [hz, hy, List.append_assoc, List.getElem?_append_right (by omega), Nat.sub_self]
    rfl
  have hj : z.history[x.history.length + 1]? =
      some (.segment b (second.reads y.mem) (second.writes y.mem)) := by
    rw [hz, hy, List.append_assoc, List.getElem?_append_right (by omega), Nat.add_sub_cancel_left]
    rfl
  exact ⟨_, _, _, _, p, .store, .load, .plain, .plain, Nat.lt_succ_self _,
    hi, hj, hw, hr, .inl rfl, by simp [Mode.AtomicFor], adjacent ne hi hj⟩

/-! ## Two specializations to the generated 9 × 256 launch -/

/-- Every token selects experts 0 through 7 once each. -/
def input (_ : Fin 64) (j : Fin 8) : Int := j.val

/-- A typed zero is needed for a shared row that a reader reaches before its owner has
even cleared it. The default block's uninitialized cells are real-valued. -/
def expertMem : DistState :=
  k22WMemV fun p => match p.space with
    | .shared _ => .of .int 0
    | _ => (k22WMemTk input).cell p

/-- UNSIGNED. No global cell changes under this choice of initial shared memory. -/
theorem expertMem_global (r : Rank) (name : VeriTile.Triton.RegionName) (i : Nat) :
    expertMem.cell ⟨.global r, name, i⟩ = (k22WMemTk input).cell ⟨.global r, name, i⟩ := rfl

/-- UNSIGNED. Both memories have the pinned top-k input, with 32-bit values. -/
theorem inputs : K22TopkCells (k22WL input) 0 expertMem ∧
    K22TopkCells (k22WL input) 0 (k22WMemTk input) := by
  have base : K22TopkCells (k22WL input) 0 (k22WMemTk input) := by
    refine ⟨fun t j => ?_, fun _ j => ?_⟩
    · have ht : t.val < 64 := t.isLt
      have hj : j.val < 8 := j.isLt
      show (if h : _ then _ else _) = _
      rw [dif_pos ⟨rfl, rfl, by simp only [k22WL]; omega⟩]
      simp [input, k22WL, Nat.add_mod, Nat.mod_eq_of_lt hj]
    · have hj : j.val < 8 := j.isLt
      change -2^31 ≤ (j.val : Int) ∧ (j.val : Int) < 2^31
      omega
  exact ⟨⟨fun t j => (expertMem_global _ _ _).trans (base.1 t j), base.2⟩, base⟩

/-- The two counterfactuals share the original roster, launch dimensions and clear barrier. -/
noncomputable def launch (env : Launch Unit) (σ : DistState) (cfg : K22BarrierCfg) :=
  genLaunchC (k22WEnv env) σ k22WThreadsF k22WVals cfg k22WClear

private theorem initial_ready (env : Launch Unit) (σ : DistState) (one : σ.numRanks = 1)
    (cfg : K22BarrierCfg) (hc : LoweredAllocs cfg) {tx : Nat} (ht : tx < 2) :
    ∃ pc, ((launch env σ cfg).initial σ).pc (layoutThread 0 0 tx) = some (.ready pc) := by
  have bound : tx < 256 := by omega
  obtain ⟨_, hf⟩ := k22WT_frame_ok (bx := 0) (by decide) bound one
  have hp := k22WT_initial_pc (k22WEnv env) σ σ (S := fun _ => Bool.true) (bx := 0)
    rfl (by decide) bound cfg k22WClear hc hf
  rw [k22WArgsT_agent, Nat.div_eq_of_lt (show tx < 32 by omega)] at hp
  exact ⟨_, hp⟩

private theorem not_drf {env : Launch Unit} {σ : DistState} {cfg : K22BarrierCfg}
    {x y w z : Config (Except String Cursor)} {cs : Schedule} {pa pb : Except String Cursor}
    {bx : Nat} {q : Addr}
    (prefixRun : Run (launch env σ cfg) ((launch env σ cfg).initial σ) cs x)
    (sc : K22ScopedCursors k22WThreadsF x)
    (ha : x.pc (layoutThread 0 bx 1) = some (.ready pa))
    (hb : x.pc (layoutThread 0 bx 0) = some (.ready pb))
    (A : step (launch env σ cfg) x (.agent (layoutThread 0 bx 1)) y)
    (B : step (launch env σ cfg) x (.agent (layoutThread 0 bx 0)) w)
    (C : step (launch env σ cfg) y (.agent (layoutThread 0 bx 0)) z)
    (keep : y.mem.cell q = x.mem.cell q) (diff : z.mem.cell q ≠ w.mem.cell q) :
    ¬ DRF (launch env σ cfg) σ := by
  have sa := genK22C_segment_footprintSound (k22WEnv env) σ k22WThreadsF
    (vals := k22WVals) cfg k22WClear sc ha
  have sb := genK22C_segment_footprintSound (k22WEnv env) σ k22WThreadsF
    (vals := k22WVals) cfg k22WClear sc hb
  intro safe
  exact safe _ _ (run_append' prefixRun (.cons A (.cons C (.nil _))))
    (race_of_output_change ha hb sa sb A B C keep diff)

/-- UNSIGNED. Expert deletion reduces to three enabled segments and two cell comparisons.
The two threads are ready from the start. No schedule or simulation premise is needed. -/
theorem expert_not_drf (env : Launch Unit) (hc : LoweredAllocs droppedExpertBarrierCfg)
    {y w z : Config (Except String Cursor)} :
    let l := launch env expertMem droppedExpertBarrierCfg
    let x := l.initial expertMem
    let q := Layout.numTokensPerExpertAddr 0 0
    step l x (.agent (layoutThread 0 0 1)) y →
    step l x (.agent (layoutThread 0 0 0)) w →
    step l y (.agent (layoutThread 0 0 0)) z →
    y.mem.cell q = x.mem.cell q → z.mem.cell q ≠ w.mem.cell q →
    ¬ DRF l expertMem := by
  intro l x q A B C keep diff
  obtain ⟨_, ha⟩ := initial_ready env expertMem rfl _ hc (tx := 1) (by decide)
  obtain ⟨_, hb⟩ := initial_ready env expertMem rfl _ hc (tx := 0) (by decide)
  have sc := k22WS_hsc00 (fun _ => Bool.true) (k22WEnv env) (σ := expertMem)
    rfl expertMem _ k22WClear hc
  exact not_drf (.nil _) sc ha hb A B C keep diff


/-- The initial expert segment evaluated in memory `m`. Only the start frame uses
`expertMem`. The second thread sees the first thread's writes through `m`. -/
noncomputable def firstRun (tx : Nat) (m : DistState) : Option DistState :=
  let a := k22WArgsT 0 tx
  (a.toExecFrameDyn [(`num_tokens, .integer 64)] expertMem none).toOption.bind fun f =>
    ((Nested.program a.worker a.signalRegion
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).segment
        (.ok (Cursor.start f (k22LowBody droppedExpertBarrierCfg k22WClear tx) []))).run m

private theorem expert_step (env : Launch Unit) (hc : LoweredAllocs droppedExpertBarrierCfg)
    {tx : Nat} (ht : tx < 2) {x : Config (Except String Cursor)} {result : DistState}
    (pc : x.pc (layoutThread 0 0 tx) =
      ((launch env expertMem droppedExpertBarrierCfg).initial expertMem).pc (layoutThread 0 0 tx))
    (trace : x.trace = []) (ok : firstRun tx x.mem = some result) :
    ∃ y, step (launch env expertMem droppedExpertBarrierCfg) x (.agent (layoutThread 0 0 tx)) y ∧
      y.mem = result ∧ y.trace = [] := by
  have bound : tx < 256 := by omega
  obtain ⟨f, hf⟩ := k22WT_frame_ok (bx := 0) (by decide) bound (σ := expertMem) rfl
  have member : k22WThreadsF (k22WArgsT 0 tx).threadAgent = some (k22WArgsT 0 tx) :=
    k22WThreadsS_self rfl (by decide) bound
  have actor : (k22WArgsT 0 tx).threadAgent = layoutThread 0 0 tx := by
    rw [k22WArgsT_agent, Nat.div_eq_of_lt (show tx < 32 by omega)]
    rfl
  have worker := (ScaleArgs.worker_agent (k22WArgsT 0 tx)).trans actor
  have hp := k22WT_initial_pc (k22WEnv env) expertMem expertMem (S := fun _ => Bool.true) (bx := 0)
    rfl (by decide) bound droppedExpertBarrierCfg k22WClear hc hf
  rw [actor] at hp
  have code := (genLaunchC_program_nested (env := k22WEnv env) (σ := expertMem)
    (vals := k22WVals) (cfg := droppedExpertBarrierCfg) (clearCfg := k22WClear) member
    (p := Cursor.start f (k22LowBody droppedExpertBarrierCfg k22WClear tx) [])
    (.inl (k22LowBody_noLoopHide _ _ tx))).1
  rw [actor] at code
  have home : Expr.Home (launch env expertMem droppedExpertBarrierCfg).symm
      (k22WArgsT 0 tx).worker.agent
      (Cursor.start f (k22LowBody droppedExpertBarrierCfg k22WClear tx) []).names := by
    apply Expr.home_of_homeB
    show Expr.homeB _ _ f.names = Bool.true
    rw [(k22WT_frame hf).1, worker]
    rfl
  refine ⟨_, .segment (mem := result) (pc.trans hp) rfl ?_ ?_ ?_, rfl, ?_⟩
  · unfold launch
    rw [code]
    exact worker
  · intro q hq
    refine ⟨?_, ?_⟩
    · unfold launch at hq
      rw [← actor, genLaunchC_program member] at hq
      rw [← worker]
      exact Unroll.program_segment_home
        (threadLibraryAt_contractsHome _ _ _ _ _ _) (k22Worker_allocsScoped _) _ _ home _ q hq
    · rw [trace]
      rintro ⟨t, ht', -⟩
      simp [Transfer.pending] at ht'
  · unfold launch
    rw [code]
    unfold firstRun at ok
    simp only [hf] at ok
    exact ok
  · unfold Machine.trace at trace
    simp only [Machine.trace, List.filterMap_append, trace, List.nil_append]
    rfl

/-- UNSIGNED. It suffices to evaluate three generated nested segments. All launch
membership, access checks and schedule construction for these prefixes are internal. -/
theorem expert_not_drf_of_runs (env : Launch Unit) (hc : LoweredAllocs droppedExpertBarrierCfg)
    {y w z : DistState} (A : firstRun 1 expertMem = some y) (B : firstRun 0 expertMem = some w)
    (C : firstRun 0 y = some z)
    (keep : y.cell (Layout.numTokensPerExpertAddr 0 0) =
      expertMem.cell (Layout.numTokensPerExpertAddr 0 0))
    (diff : z.cell (Layout.numTokensPerExpertAddr 0 0) ≠ w.cell (Layout.numTokensPerExpertAddr 0 0)) :
    ¬ DRF (launch env expertMem droppedExpertBarrierCfg) expertMem := by
  let x := (launch env expertMem droppedExpertBarrierCfg).initial expertMem
  obtain ⟨a, ha, hya, ht⟩ := expert_step env hc (tx := 1) (x := x) (by decide) rfl rfl A
  obtain ⟨b, hb, hwb, _⟩ := expert_step env hc (tx := 0) (x := x) (by decide) rfl rfl B
  obtain ⟨c, hc', hzc, _⟩ := expert_step env hc (tx := 0) (x := a) (by decide)
    (step_pc_frame ha _ (by simp [layoutThread])) ht (by rwa [hya])
  exact expert_not_drf env hc ha hb hc' (by rw [hya]; exact keep) (by rwa [hzc, hwb])

private theorem preserve {P : Type} {l : Launch P} {x y : Config P} {cs : Schedule}
    {I : Config P → Prop} (keep : ∀ s c t, I s → step l s c t → I t)
    (run : Run l x cs y) (hx : I x) : I y := by
  induction run with
  | nil => exact hx
  | cons st _ ih => exact ih (keep _ _ _ hx st)

/-- UNSIGNED. Rank deletion reduces to the same experiment after a reachable prefix
(e.g. all participants in CTA 8 have passed the rank clear). DL-135 supplies the
scoping invariant along that prefix. -/
theorem rank_not_drf (env : Launch Unit) (hc : LoweredAllocs droppedRankBarrierCfg)
    (scope : DL135StepScoped) {x y w z : Config (Except String Cursor)}
    {cs : Schedule} {pa pb : Except String Cursor} :
    let σ := k22WMemTk input
    let l := launch env σ droppedRankBarrierCfg
    let q := Layout.numTokensPerRankAddr 0 0
    Run l (l.initial σ) cs x →
    x.pc (layoutThread 0 8 1) = some (.ready pa) →
    x.pc (layoutThread 0 8 0) = some (.ready pb) →
    step l x (.agent (layoutThread 0 8 1)) y →
    step l x (.agent (layoutThread 0 8 0)) w →
    step l y (.agent (layoutThread 0 8 0)) z →
    y.mem.cell q = x.mem.cell q → z.mem.cell q ≠ w.mem.cell q →
    ¬ DRF l σ := by
  intro σ l q run ha hb A B C keep diff
  have sc0 := k22WS_hsc00 (fun _ => Bool.true) (k22WEnv env)
    (k22WMemTk_numRanks input) σ _ k22WClear hc
  have advance := genK22C_hscSW scope (k22WEnv env) σ k22WThreadsF k22WVals
    droppedRankBarrierCfg k22WClear (k22WThreadsS_wf _) (fun a _ => k22Worker_allocsScoped a)
  have sc := preserve advance run (scopedCursorsW_initial sc0)
  exact not_drf run sc.ready ha hb A B C keep diff

/-! ## Executing the expert producer before the dropped site -/

private def counts : Expr.Region :=
  ⟨⟨.shared (Layout.layoutCta 0 0), "tokens_per_expert_per_thread", 0⟩,
    Expr.denseAxes [256, 4], .int, Bool.false⟩

private def out : Expr.Region :=
  ⟨Layout.numTokensPerExpertAddr 0 0, Expr.denseAxes [32], .int, Bool.false⟩

private structure Ready (m : DistState) (tx : Nat) (h : Expr.Frame) : Prop where
  tid : h.names.lookup `tx = some (.integer tx)
  threads : h.names.lookup `threads = some (.integer 256)
  free : h.fixed.contains `i = Bool.false
  sh : h.names.lookup `tokens_per_expert_per_thread = some (.region counts)
  output : h.names.lookup `num_tokens_per_expert = some (.region out)
  beginView : h.names.lookup `expert_begin_idx =
    some (.region (k22Var (k22WArgsT 0 tx).worker `expert_begin_idx))
  lo : Expr.eval h (sc `expert_begin_idx) = .ok (.integer 0)
  hi : Expr.eval h (sc `expert_end_idx) = .ok (.integer 4)
  rank : K22RankHeadIn h 0 32 8
  row : ∀ j < 2, h.memory.cell (rowCell counts tx j) = .of .int 1
  frame : ∀ p ∉ localCells, (∀ e < 4, p ≠ rowCell counts tx e) → h.memory.cell p = m.cell p

private theorem contribution {tx : Nat} (ht : tx < 2) :
    ∀ j < 2, (k22WL input).threadExpertCount 0 tx j = 1 := by
  intro j hj
  interval_cases tx <;> interval_cases j <;> decide +kernel

private theorem producer {m : DistState} (top : K22TopkCells (k22WL input) 0 m)
    {tx : Nat} (ht : tx < 2) {f : Expr.Frame}
    (hf : (k22WArgsT 0 tx).toExecFrameDyn [(`num_tokens, .integer 64)] expertMem none = .ok f) :
    let c := (k22WArgsT 0 tx).worker
    let lib := Ops.threadLibraryAt c.mode c.support c.rounding k22Plan
    let body := k22LowBody droppedExpertBarrierCfg k22WClear tx
    ∃ g h : Expr.Frame, (stmtsFx c (body.take 8) lib).run ((Cursor.start f body []).frame m) = .ok g ∧
      Expr.eval g expertGuard = .ok (.boolean Bool.true) ∧
      (stmtsFx c ((expert droppedExpertBarrierCfg).take 1) lib).run g = .ok h ∧
      Ready m tx h := by
  intro c lib body
  let s := (Cursor.start f body []).frame m
  obtain ⟨hn, hfx⟩ := k22WT_frame hf
  have hn' : s.names = ((k22WArgsT 0 0).binders.zip ((k22WArgsT 0 0).cta.pid.map
      fun i => Expr.Scalar.integer (Int.ofNat i)) ++ (k22WArgsT 0 0).tensors) ++
      (k22WArgsT 0 0).boundConsts ++ [(`num_tokens, .integer 64)] := hn
  have hfx' : s.fixed = ((k22WArgsT 0 0).tensors.map Prod.fst ++ (k22WArgsT 0 0).binders) ++
      (k22WArgsT 0 0).boundConsts.map Prod.fst ++ [`num_tokens] := hfx
  have init : K22StartFrame s := by
    unfold K22StartFrame
    rw [hn', hfx']
    exact ⟨by decide, by decide, rfl, rfl⟩
  have tkn : K22TopkNames (k22WL input) 0 s := by
    unfold K22TopkNames
    rw [hn']
    exact ⟨⟨⟨⟨.global 0, "topk_idx", 0⟩, Expr.denseAxes [64, 8], .int, Bool.true⟩,
      rfl, rfl, rfl, rfl, rfl⟩, rfl⟩
  have tk := K22TopkInput.of_parts tkn top
  have a : c.agent = .thread c.cta (tx / 32) tx := k22WArgsT_agent 0 tx
  have bx : s.names.lookup `bx = some (.integer 0) := by rw [hn']; rfl
  have eps : s.names.lookup `experts_per_sm = some (.integer 4) := by rw [hn']; rfl
  have ne : s.names.lookup `num_experts = some (.integer 32) := by rw [hn']; rfl
  have k : K22Consts c.consts := ⟨rfl, rfl, rfl⟩
  have bound : tx < 256 := by omega
  obtain ⟨g, h1, h, h2, row⟩ := genK22_expertSeg_handCounts droppedExpertBarrierCfg k22WClear
    (k22WL input) 0 0 tx (tx / 32) c bound rfl k a (k22Worker_tid (k22WArgsT 0 tx))
    (k22Worker_storage_ne (k22WArgsT 0 tx)) (k22Worker_storage_exp (k22WArgsT 0 tx)).1
    (k22Worker_storage_exp (k22WArgsT 0 tx)).2 s init bx eps ne
    (by rw [hn']; rfl) (by rw [hn']; rfl) (by rw [hfx']; decide) (by rw [hfx']; decide)
    tk rfl (by unfold K22ExpertCountBound; decide) rfl rfl (by decide) (by decide)
  obtain ⟨g', h1', hb, he, -, -, hl, hfxg, htx, hsh, hbeg, hend, -, hm⟩ :=
    genK22_lowHead8_ok droppedExpertBarrierCfg k22WClear
      bound c rfl k a (k22Worker_tid (k22WArgsT 0 tx)) (k22Worker_storage_ne (k22WArgsT 0 tx))
      s init bx eps ne (by decide) (by decide)
  cases h1.symm.trans h1'
  refine ⟨g, h, h1, by rw [eval_expertGuard hb he]; rfl, h2, ?_⟩
  have H := k22ExpLoopFrame_of_head (rank := 0) (L := k22WL input) rfl bound (c := c) rfl
    (k22Worker_tid (k22WArgsT 0 tx)) (k22Worker_storage_exp (k22WArgsT 0 tx)).1
    (k22Worker_storage_exp (k22WArgsT 0 tx)).2 (f := s)
    (by rw [hn']; rfl) (by rw [hn']; rfl) (by rw [hfx']; decide) (by rw [hfx']; decide)
    tk hb he hl hfxg htx hsh hbeg hend hm
  have hs : RegionsIn k22ExpHeadNames localCells s := by
    have hf' : (k22WArgsT 0 tx).toExecFrameDyn
        ((genProgram droppedExpertBarrierCfg).launchDims k22WVals) expertMem none = .ok f := by
      rw [k22WDims_eq]; exact hf
    exact k22_regionsIn_start_free_dyn hf' (by
      show K22HeadNamesFree (k22WArgsT 0 0)
      unfold K22HeadNamesFree
      decide) (by decide) localCells body m
  obtain ⟨hw, -, hr⟩ := genK22C_expHead_fp droppedExpertBarrierCfg k22WClear c a bound rfl k s hs
  have loc : K22ExpLocal g := by
    intro n r hnr hrn
    exact hr g h1 n (by simpa [k22ExpHeadNames] using hnr) r (mem_of_lookup hrn)
  have hscope := k22Worker_allocsScoped (k22WArgsT 0 tx)
  obtain ⟨-, -, endSeg⟩ := genK22_expSeg_framed droppedExpertBarrierCfg k22WClear k22Plan H loc
    hscope g ⟨g.memory, rfl, fun _ _ => rfl⟩
  obtain ⟨⟨σ, hh, hfσ⟩, frame⟩ := endSeg h h2
  have names : h.names = g.names := by rw [hh]; rfl
  have fixed : h.fixed = g.fixed := by rw [hh]; rfl
  have floats : h.floats = g.floats := by rw [hh]; rfl
  have keep : ∀ p, p ∉ k22ExpW c counts → h.memory.cell p = g.memory.cell p := by
    rw [hh]; exact hfσ
  have lb := H.lbeg
  have le := H.lend
  obtain ⟨rb, rb1, rb2⟩ := lb
  obtain ⟨re, re1, re2⟩ := le
  refine ⟨by rw [names]; exact H.ltx, by rw [names]; exact H.th, by rw [fixed]; exact H.fi,
    by rw [names]; exact H.sh, ?_, by rw [names]; exact hbeg, ?_, ?_, ?_, ?_, ?_⟩
  · rw [names, hl _ (by decide), hn']; rfl
  · rw [eval_sc_stable rb1 rb2 (by rw [names]) floats keep]; exact hb
  · rw [eval_sc_stable re1 re2 (by rw [names]) floats keep]; exact he
  · refine ⟨?_, ?_, ?_, ?_, ?_, by decide, by decide, by decide, by decide⟩ <;>
      rw [names, hl _ (by decide), hn'] <;> rfl
  · intro j hj
    have val := row j (show j < 4 by omega)
    rw [contribution ht j hj] at val
    exact val
  · intro p hp hrow
    have avoid : p ∉ k22ExpWx c counts tx 0 4 := by
      rintro (hvar | ⟨e, he, eq⟩)
      · exact hp (k22Var_local _ _ hvar)
      · exact hrow e (by omega) eq
    refine (frame p avoid).trans ?_
    have sound := stmtsFx_sound_lib c (contractsSoundAt_threadLibraryAt c k22Plan) hscope
      (body.take 8)
    refine sound.frame s g h1 p ?_
    intro hp'
    rcases hw p hp' with hx | ⟨e, he, eq⟩
    · exact hp hx
    · exact hrow e he eq

/-- Remaining execution from the frame after DL:102, using the original consumer. -/
noncomputable def consume (tx : Nat) (f h : Expr.Frame) : Option DistState :=
  let a := k22WArgsT 0 tx
  let c := a.worker
  let p := Cursor.start f (k22LowBody droppedExpertBarrierCfg k22WClear tx) []
  let chk := Nested.check c a.signalRegion p
  let lib := Ops.threadLibraryAt c.mode c.support c.rounding k22Plan
  let tail := Nested.walkL c [] chk ((genBodyC droppedExpertBarrierCfg k22WClear).drop 9) []
    (.leaf (chk []) []) lib
  (Prod.fst <$> ((stmtsFx c ((expert k22WCfg).drop 2) lib).run h >>= tail.run)).toOption.map
    (·.memory)

set_option maxRecDepth 8192 in
set_option maxHeartbeats 120000 in
private theorem producer_walk {tx : Nat} (c : Worker)
    (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library)
    (K : Walk) {s g h : Expr.Frame}
    (headRun : (stmtsFx c ((k22LowBody droppedExpertBarrierCfg k22WClear tx).take 8)
      lib).run s = .ok g) (guardRun : Expr.eval g expertGuard = .ok (.boolean Bool.true))
    (loopRun : (stmtsFx c ((expert droppedExpertBarrierCfg).take 1) lib).run g = .ok h) :
    (Nested.walkL c [] chk (k22LowBody droppedExpertBarrierCfg k22WClear tx) [] K lib).run s =
      (stmtsFx c ((expert k22WCfg).drop 2) lib).run h >>=
        (Nested.walkL c [] chk ((genBodyC droppedExpertBarrierCfg k22WClear).drop 9) [] K lib).run := by
  have cut : (genBodyC droppedExpertBarrierCfg k22WClear).drop 8 =
      .branch expertGuard (expert droppedExpertBarrierCfg) [] ::
        (genBodyC droppedExpertBarrierCfg k22WClear).drop 9 := rfl
  have plain : Macro.anyNested (Cursor.site [])
      (.branch expertGuard (expert droppedExpertBarrierCfg) []) = Bool.false := by decide +kernel
  have split : expert droppedExpertBarrierCfg =
      (expert droppedExpertBarrierCfg).take 1 ++ (expert k22WCfg).drop 2 := rfl
  conv_lhs => rw [k22LowBody_split, cut]
  rw [walkL_append, walkL_plain c [] chk lib _ _ _ (k22LowBody_head_free _ _ tx), headRun]
  conv_lhs => simp only [bind, Except.bind]
  rw [Nested.walkL, walkS_plain c [] chk lib plain]
  simp only [Walk.seq, stmtFx_branch_run c lib guardRun, if_true]
  rw [split, stmtsFx_append_run, loopRun]
  rfl

private theorem start_run (c : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library) (f : Expr.Frame) (body : List Statement) (m : DistState)
    (hn : Macro.anyNestedList (Cursor.site []) (body.takeWhile fun s => !Cursor.site [] s) = Bool.true) :
    let p := Cursor.start f body []
    let chk := Nested.check c layout p
    ((Nested.program c layout lib).segment (.ok p)).run m =
      (Prod.fst <$> (Nested.walkL c [] chk body [] (.leaf (chk []) []) lib).run
        (p.frame m)).toOption.map (·.memory) := by
  intro p chk
  change (Prod.fst <$> (Nested.walk c layout p lib).run (p.frame m)).toOption.map (·.memory) = _
  have hp : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.true := hn
  rw [Nested.walk, if_pos hp]
  rfl

private theorem prepare {m : DistState} (top : K22TopkCells (k22WL input) 0 m)
    {tx : Nat} (ht : tx < 2) :
    ∃ f h : Expr.Frame, (k22WArgsT 0 tx).toExecFrameDyn [(`num_tokens, .integer 64)] expertMem none = .ok f ∧
      Ready m tx h ∧ firstRun tx m = consume tx f h := by
  obtain ⟨f, hf⟩ := k22WT_frame_ok (bx := 0) (tx := tx) (by decide) (by omega)
    (σ := expertMem) rfl
  obtain ⟨g, h, h1, hg, h2, value⟩ := producer top ht hf
  refine ⟨f, h, hf, value, ?_⟩
  let a := k22WArgsT 0 tx
  let c := a.worker
  let p := Cursor.start f (k22LowBody droppedExpertBarrierCfg k22WClear tx) []
  let chk := Nested.check c a.signalRegion p
  let lib := Ops.threadLibraryAt c.mode c.support c.rounding k22Plan
  have nested : Macro.anyNestedList (Cursor.site []) ((k22LowBody droppedExpertBarrierCfg
      k22WClear tx).takeWhile fun s => !Cursor.site [] s) = Bool.true := by
    rw [k22LowBody_code]
    decide +kernel
  have walk := producer_walk (tx := tx) c chk lib (.leaf (chk []) []) h1 hg h2
  unfold firstRun
  dsimp only
  rw [hf]
  change ((Nested.program c a.signalRegion lib).segment (.ok p)).run m = _
  refine (start_run c a.signalRegion lib f _ m nested).trans ?_
  change (Prod.fst <$> (Nested.walkL c [] chk (k22LowBody droppedExpertBarrierCfg
    k22WClear tx) [] (.leaf (chk []) []) lib).run (p.frame m)).toOption.map (·.memory) = _
  rw [walk]
  rfl

/-- UNSIGNED. From the actual entry, either selected thread enters DL:95 and writes
one to its first count cell. The remaining segment is the original reduction and
postlude with no intervening site. No segment-success assumption is used. -/
theorem expert_produces {m : DistState} (top : K22TopkCells (k22WL input) 0 m)
    {tx : Nat} (ht : tx < 2) :
    ∃ f h : Expr.Frame, (k22WArgsT 0 tx).toExecFrameDyn [(`num_tokens, .integer 64)] expertMem none = .ok f ∧
      h.memory.cell ⟨.shared (Layout.layoutCta 0 0), "tokens_per_expert_per_thread", tx * 4⟩ =
        .of .int 1 ∧ firstRun tx m = consume tx f h := by
  obtain ⟨f, h, hf, r, run⟩ := prepare top ht
  have val := r.row 0 (by decide)
  simp only [rowCell, counts, Nat.zero_add, Nat.add_zero] at val
  exact ⟨f, h, hf, val, run⟩

open private assign lookupView narrow from VeriTile.TileLang.DSL.Expr in
private theorem store1 {f : Expr.Frame} {n : Name} {x y : Value} {r : Expr.Region} {N a : Nat}
    {v : Int} (hl : f.names.lookup n = some (.region r)) (hax : r.axes = Expr.denseAxes [N])
    (hd : r.dtype = .int) (h64 : r.int64 = Bool.false) (hx : Expr.eval f x = .ok (.integer a))
    (ha : a < N) (hy : Expr.eval f y = .ok (.integer v)) (hv : -2^31 ≤ v ∧ v < 2^31) :
    ∃ g, Expr.step f (.assign (.index n [.atIndex x]) y) = .ok g ∧
      g.memory = f.memory.putCell (inCell r a) (.of .int v) ∧ g.names = f.names := by
  have hs : Expr.subscripts f [.atIndex x] = .ok [.point a] := by
    simp [Expr.subscripts, hx, bind, Except.bind, pure, Except.pure]
    unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.integer
    rfl
  have hn : (Int32.ofInt v).toInt = v := narrow_self hv
  rw [Int32.toInt_ofInt] at hn
  simp only [Expr.step, hy, assign, lookupView, hl, hs, select_one r N a hax ha, bind, Except.bind]
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.narrow
  simp [hd, h64, hn, pure, Except.pure, inCell]

-- Carry the partial sums through DL:106 and execute DL:108. The footprint
-- lemma genK22C_expRed_hits stops before the store.
open private intBound from VeriTile.TileLang.Exec.Stmt in
private theorem reduce (ctx : Worker) (hctx : ctx.allocs = k22Allocs)
    (htid : ctx.tid.isSome = Bool.true) {f : Expr.Frame} {tx N : Nat}
    {bv ev : Int} {rsh rb rout : Expr.Region}
    (hltx : f.names.lookup `tx = some (.integer tx))
    (hth : f.names.lookup `threads = some (.integer 256)) (hfi : f.fixed.contains `i = Bool.false)
    (hsh : f.names.lookup `tokens_per_expert_per_thread = some (.region rsh))
    (hshax : rsh.axes = Expr.denseAxes [256, 4]) (hshd : rsh.dtype = .int)
    (hsh64 : rsh.int64 = Bool.false)
    (hshs : ∀ i, rowCell rsh i tx ∉ regionSet (k22Var ctx `sum))
    (hout : f.names.lookup `num_tokens_per_expert = some (.region rout))
    (hoax : rout.axes = Expr.denseAxes [N])
    (hlb : f.names.lookup `expert_begin_idx = some (.region rb))
    (hrbs : ∀ p ∈ regionSet rb, p ∉ regionSet (k22Var ctx `sum))
    (hvb : Expr.eval f (sc `expert_begin_idx) = .ok (.integer bv))
    (hve : Expr.eval f (sc `expert_end_idx) = .ok (.integer ev))
    (hbt : -2^31 ≤ bv + tx ∧ bv + tx < 2^31) (hbv0 : 0 ≤ bv) (hevN : ev ≤ N)
    (hG : bv + tx < ev) (htx4 : tx < 4) (hod : rout.dtype = .int)
    (ho64 : rout.int64 = Bool.false) (v : Nat → Int)
    (hcv : ∀ i < 256, f.memory.cell (rowCell rsh i tx) = .of .int (v i) ∧
      -2^31 ≤ v i ∧ v i < 2^31)
    (hsum : ∀ i ≤ 256, -2^31 ≤ ((List.range i).map v).sum ∧ ((List.range i).map v).sum < 2^31) :
    ∃ g, (stmtsFx ctx ((expert k22WCfg).drop 2)
          (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run f = .ok g ∧
      g.memory.cell (inCell rout (bv + tx).toNat) = .of .int (((List.range 256).map v).sum) ∧
      (∀ n, (n == `sum) = Bool.false → g.names.lookup n = f.names.lookup n) ∧
      ∀ p, p ∉ regionSet (k22Var ctx `sum) → p ≠ inCell rout (bv + tx).toNat →
        g.memory.cell p = f.memory.cell p := by
  set lib := Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan
  have hloc : ∀ {g : Expr.Frame} {n : Name} {r : Expr.Region} {cs : List Index} {p : Addr},
      g.names.lookup n = some (.region r) → p ∈ Expr.indexCell g n cs → p ∈ regionSet r :=
    fun hl hp => by
    obtain ⟨r', hl', hp'⟩ := indexCell_region hp
    rw [hl] at hl'
    cases hl'
    exact hp'
  have hgv : Expr.eval f redGuard = .ok (.boolean (decide (bv + tx < ev))) :=
    eval_lt_int (eval_add_int hvb (eval_ident hltx) hbt) hve
  have hfs : ctx.allocs.find? (·.name == `sum) = some ⟨`sum, .var (.string "int32") none⟩ := by
    rw [hctx]; rfl
  obtain ⟨f1, e1, hn1, hm1, hfl1⟩ := stmtFx_var_ok ctx lib htid `sum hfs f
  have hfx1 := stmtFx_var_fixed ctx lib htid `sum hfs e1
  have e1' : (stmtFx ctx redAlloc lib).run f = .ok f1 := e1
  have hs1 : f1.names.lookup `sum = some (.region (k22Var ctx `sum)) := by
    rw [hn1]; simp [List.lookup]
  have hl1 : ∀ n, (n == `sum) = Bool.false → f1.names.lookup n = f.names.lookup n := fun n h => by
    rw [hn1, lookup_cons_ne h]
  have h0 : Expr.eval f1 (.integer 0) = .ok (.integer 0) := by
    simp [Expr.eval, pure, Except.pure]
    rfl
  obtain ⟨f2, h2''⟩ := step_sc_store_ok (x := .integer 0) hs1 rfl rfl rfl h0
  have h2 : (stmtFx ctx redInit lib).run f1 = .ok f2 := by
    simpa only [redInit, stmtFx, stepFx] using h2''
  obtain ⟨hn2, hsum2⟩ := eval_sc_store hs1 rfl rfl rfl h0 (by norm_num) h2''
  have hfx2 : f2.fixed = f1.fixed := (step_fields h2'').1
  have hfl2 : f2.floats = f1.floats := (step_fields h2'').2
  have hfr2 : ∀ p, p ∉ regionSet (k22Var ctx `sum) → f2.memory.cell p = f.memory.cell p :=
    fun p hp => ((stepFx_sound ctx redInit).frame f1 f2 h2'' p fun h => hp (hloc hs1 h)).trans
      (by rw [hm1])
  have hl2 : ∀ n, (n == `sum) = Bool.false → f2.names.lookup n = f.names.lookup n := fun n h => by
    rw [hn2]; exact hl1 n h
  have hs2 : f2.names.lookup `sum = some (.region (k22Var ctx `sum)) := by rw [hn2]; exact hs1
  have hif : f2.fixed.contains `i = Bool.false := by
    rw [hfx2, hfx1]; simpa using hfi
  have hth2 : f2.names.lookup `threads = some (.integer 256) := (hl2 _ (by decide)).trans hth
  have hz : intBound f2 (.integer 0) = .ok 0 := by
    simp [intBound, Expr.eval, bind, Except.bind, pure, Except.pure]
  have hTb : intBound f2 (.ident `threads) = .ok 256 := by
    simp [intBound, eval_ident hth2, bind, Except.bind, pure, Except.pure]
  have h1b : intBound f2 (.integer 1) = .ok 1 := by
    simp [intBound, Expr.eval, bind, Except.bind, pure, Except.pure]
  have hplan : loopPlan f2 ⟨.serial, [⟨`i, .integer 0, .ident `threads, .integer 1⟩], [redAdd]⟩ =
      .ok ((List.range 256).map fun (k : Nat) => [(`i, Expr.Scalar.integer ((0 : Int) + k))]) := by
    unfold loopPlan
    rw [serialPlan_unit _ _ _ _ _ _ _ hif hz hTb h1b [redAdd]]
    have key : ∀ l : List Nat, List.flatMap (fun (a : Nat) => [((a : Nat) : Int)]) l =
        List.map (fun (a : Nat) => ((a : Nat) : Int)) l := fun l => by induction l <;> simp_all
    simp [key]
  have hrun3 := stmtFx_loop_run ctx lib (args := [.pos (.ident `threads)]) (bs := [`i])
    (it := `T.serial) (code := [redAdd])
    (l := ⟨.serial, [⟨`i, .integer 0, .ident `threads, .integer 1⟩], [redAdd]⟩) rfl f2
  rw [hplan] at hrun3
  set gI : Nat → List (Name × Expr.Scalar) :=
    fun (k : Nat) => [(`i, Expr.Scalar.integer ((0 : Int) + k))] with hgI
  set kI : List (Name × Expr.Scalar) → Fx := fun b => Fx.scope b (stmtsFx ctx [redAdd] lib) with hkI
  set S : Nat → Int := fun m => ((List.range m).map v).sum with hSdef
  let I : Nat → Expr.Frame → Prop := fun m F => ∃ σ, F = expFrame f2 σ [] ∧
    Expr.eval F (sc `sum) = .ok (.integer (S m)) ∧
    ∀ p, p ∉ regionSet (k22Var ctx `sum) → σ.cell p = f.memory.cell p
  have hk : ∀ m F, m < 256 → I m F →
      ∃ F', (kI (gI m)).run F = .ok F' ∧ I (m + 1) F' := by
    rintro m F hm ⟨σ, rfl, hsS, hσ⟩
    set F' := expFrame f2 σ (gI m ++ []) with hF'
    have hFn : ∀ n, (n == `i) = Bool.false → F'.names.lookup n = f2.names.lookup n := fun n h => by
      show ((`i, _) :: f2.names).lookup n = _
      rw [lookup_cons_ne h]
    have hshF : F'.names.lookup `tokens_per_expert_per_thread = some (.region rsh) := by
      rw [hFn _ (by decide), hl2 _ (by decide)]; exact hsh
    have hiF : Expr.eval F' (.ident `i) = .ok (.integer (m : Nat)) := by
      apply eval_ident; show ((`i, _) :: f2.names).lookup `i = _; simp [List.lookup]
    have htxF : Expr.eval F' (.ident `tx) = .ok (.integer tx) := by
      apply eval_ident; rw [hFn _ (by decide), hl2 _ (by decide)]; exact hltx
    have hsF : F'.names.lookup `sum = some (.region (k22Var ctx `sum)) := by
      rw [hFn _ (by decide)]; exact hs2
    · have hsS' : Expr.eval F' (sc `sum) = .ok (.integer (S m)) := by
        rw [eval_sc_congr (f := expFrame f2 σ []) (hFn _ (by decide)) rfl rfl]; exact hsS
      have hcF : F'.memory.cell { rsh.base with offset := rsh.base.offset + m * 4 + tx } =
          .of .int (v m) := (hσ _ (hshs m)).trans (hcv m hm).1
      have hxF := eval_index2 hshF hshax hshd hsh64 hiF htxF hm htx4 hcF (hcv m hm).2
      have hSm : S (m + 1) = S m + v m := by
        simp only [hSdef, List.range_succ, List.map_append, List.sum_append, List.map_cons,
          List.map_nil, List.sum_cons, List.sum_nil, add_zero]
      obtain ⟨g, hg, hgn, hgf, hgs⟩ := step_add_sc_ok hsF rfl rfl rfl hsS' hxF
        (by rw [← hSm]; exact hsum (m + 1) (by omega))
      have hg' : (stmtFx ctx redAdd lib).run F' = .ok g := by
        simpa only [redAdd, stmtFx, stepFx] using hg
      refine ⟨expFrame f2 g.memory [], ?_, g.memory, rfl, ?_, fun p hp => ?_⟩
      · show (Fx.scope (gI m) (stmtsFx ctx [redAdd] lib)).run (expFrame f2 σ []) = _
        rw [scope_expFrame]
        simp only [stmtsFx, Fx.seq, Fx.ok]
        rw [show (stmtFx ctx redAdd lib).run (expFrame f2 σ (gI m ++ [])) = .ok g from hg']
        rfl
      · rw [hSm, ← hgs]
        refine eval_sc_congr ?_ rfl hgf.symm
        show f2.names.lookup `sum = g.names.lookup `sum
        rw [hgn, hsF, hs2]
      · refine ((stepFx_sound ctx redAdd).frame F' g hg p fun h => hp ?_).trans (hσ p hp)
        exact hloc hsF (by simpa only [redAdd, stepFx, Expr.stepWrites] using h)
  have hI0 : I 0 f2 := ⟨f2.memory, rfl, by simpa [hSdef] using hsum2, hfr2⟩
  obtain ⟨f3, e3, σ3, rfl, hs3, hσ3⟩ := Fx.iter_range'_ok gI kI I 256
    (fun m F hm hF => hk m F hm hF) 256 0 f2 (by omega) hI0
  have h3 : (stmtFx ctx redLoop lib).run f2 = .ok (expFrame f2 σ3 []) := by
    show (stmtFx ctx (.loop [`i] `T.serial [.pos (.ident `threads)] [redAdd]) lib).run f2 = _
    rw [hrun3]
    simp only [bind, Except.bind]
    rw [List.range_eq_range']
    exact e3
  have hl3 : ∀ n, (n == `sum) = Bool.false →
      (expFrame f2 σ3 []).names.lookup n = f.names.lookup n := fun n h => hl2 n h
  have heb3 : Expr.eval (expFrame f2 σ3 []) (sc `expert_begin_idx) = .ok (.integer bv) := by
    rw [eval_sc_stable hlb hrbs (hl3 _ (by decide))
      (by show f2.floats = _; rw [hfl2, hfl1]) hσ3]
    exact hvb
  have hix : Expr.eval (expFrame f2 σ3 []) (.binary .add (sc `expert_begin_idx) (.ident `tx)) =
      .ok (.integer (((bv + tx).toNat : Nat) : Int)) := by
    rw [Int.toNat_of_nonneg (by omega)]
    exact eval_add_int heb3 (eval_ident ((hl3 _ (by decide)).trans hltx)) hbt
  obtain ⟨g, e, mem, names⟩ := store1 ((hl3 _ (by decide)).trans hout) hoax hod ho64 hix
    (by omega) hs3 (hsum 256 le_rfl)
  have h4 : (stmtFx ctx redStore lib).run (expFrame f2 σ3 []) = .ok g := by
    simpa only [redStore, stmtFx, stepFx] using e
  refine ⟨g, ?_, ?_, fun n h => by rw [names]; exact hl3 n h, fun p hp hq => ?_⟩
  · unfold expert
    rw [dl95C_drop2 k22WCfg k22WClear rfl]
    simp only [stmtsFx, Fx.seq, stmtFx_branch_run ctx lib hgv, decide_eq_true hG, if_true,
      e1', h2, h3, h4, Fx.ok, bind, Except.bind]
  · rw [mem, DistState.cell_putCell]
  · rw [mem, DistState.cell_putCell_ne _ hq]
    exact hσ3 p hp

private theorem post (tx : Nat) (p : Cursor) (pt : p.terminal = none)
    (g : Expr.Frame) (hg : K22RankHeadIn g 0 32 8) :
    let a := k22WArgsT 0 tx
    let c := a.worker
    let chk := Nested.check c a.signalRegion p
    let lib := Ops.threadLibraryAt c.mode c.support c.rounding k22Plan
    ∃ u, (Nested.walkL c [] chk ((genBodyC droppedExpertBarrierCfg k22WClear).drop 9)
      [] (.leaf (chk []) []) lib).run g = .ok (u, []) ∧
      ∀ q ∉ localCells, u.memory.cell q = g.memory.cell q := by
  intro a c chk lib
  obtain ⟨bx, eps, ne, rps, nr, he, hr, hb, -⟩ := hg
  obtain ⟨u, run, ub, ue, -⟩ := genK22_rankHead6_ok c lib rfl (k22Worker_tid a)
    (k22Label_ne (by decide) a) g bx eps ne rps nr he hr hb
  have neg : Expr.eval u rankGuard = .ok (.boolean Bool.false) := by
    rw [eval_rankGuard ub ue]
    rfl
  refine ⟨u, ?_, fun q hq => genK22_rankHead6_memL c lib rfl (k22Worker_tid a) run q
    (fun h => hq ⟨_, _, h⟩)⟩
  rw [genBodyC_drop9 _ _ ⟨rfl⟩, genBodyC_drop16 _ _ ⟨rfl⟩, walkL_append,
    walkL_plain c [] chk lib _ _ _ (by decide +kernel), run]
  simp only [bind, Except.bind]
  rw [Nested.walkL, Nested.walkS_branch_lib c [] chk lib (by decide +kernel) (by decide +kernel)]
  have check : chk [] u = .ok () := by
    simp [chk, Nested.check, Nested.resume, Cursor.cutAfter, pt, Cursor.rest]
  simp [neg, Nested.walkL, Walk.leaf, check, bind, Except.bind]

private def rows (a b : Int) (i : Nat) : Int := if i = 0 then a else if i = 1 then b else 0

private theorem sums (a b : Int) (n : Nat) :
    ((List.range n).map (rows a b)).sum = (if n = 0 then 0 else if n = 1 then a else a + b) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ, List.map_append, List.sum_append, ih]
    simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero, rows]
    rcases n with _ | _ | n <;> simp

private theorem nonlocal_row (i j : Nat) : rowCell counts i j ∉ localCells := by
  rintro ⟨_, _, h⟩
  cases h

private theorem nonlocal_output (j : Nat) : Layout.numTokensPerExpertAddr 0 j ∉ localCells := by
  rintro ⟨_, _, h⟩
  cases h

private theorem other_row {tx i j : Nat} (hj : j < 2) (hi : i ≠ tx) :
    ∀ e < 4, rowCell counts i j ≠ rowCell counts tx e := by
  intro e he h
  have eq := congrArg Addr.offset h
  simp [rowCell, counts] at eq
  omega

private theorem consume_success {m : DistState} {tx : Nat} {h : Expr.Frame}
    (f : Expr.Frame) (ht : tx < 2) (hr : Ready m tx h)
    {a b : Int} (ha : 0 ≤ a ∧ a ≤ 1) (hb : 0 ≤ b ∧ b ≤ 1)
    (cells : ∀ i < 256, h.memory.cell (rowCell counts i tx) = .of .int (rows a b i)) :
    ∃ y, consume tx f h = some y ∧
      y.cell (Layout.numTokensPerExpertAddr 0 tx) = .of .int (a + b) ∧
      ∀ p ∉ localCells, p ≠ Layout.numTokensPerExpertAddr 0 tx → y.cell p = h.memory.cell p := by
  let arg := k22WArgsT 0 tx
  let c := arg.worker
  let pc := Cursor.start f (k22LowBody droppedExpertBarrierCfg k22WClear tx) []
  have shs : ∀ i, rowCell counts i tx ∉ regionSet (k22Var c `sum) :=
    fun i hi => nonlocal_row _ _ (k22Var_local _ _ hi)
  have rbs : ∀ p ∈ regionSet (k22Var c `expert_begin_idx), p ∉ regionSet (k22Var c `sum) := by
    intro p hp hp'
    apply k22Worker_storage_sum arg
    exact congrArg (fun n : VeriTile.Triton.RegionName => n.name) (hp.2.symm.trans hp'.2)
  have hrng : ∀ i < 256, h.memory.cell (rowCell counts i tx) = .of .int (rows a b i) ∧
      -2^31 ≤ rows a b i ∧ rows a b i < 2^31 := by
    intro i hi
    refine ⟨cells i hi, ?_⟩
    unfold rows
    split_ifs <;> omega
  have hs : ∀ i ≤ 256, -2^31 ≤ ((List.range i).map (rows a b)).sum ∧
      ((List.range i).map (rows a b)).sum < 2^31 := by
    intro i _
    rw [sums]
    split_ifs <;> omega
  obtain ⟨g, run, val, names, frame⟩ := reduce c rfl (k22Worker_tid arg) (N := 32)
    hr.tid hr.threads hr.free hr.sh rfl rfl rfl shs hr.output rfl hr.beginView rbs hr.lo hr.hi
    (by omega) (by decide) (by decide) (by omega) (by omega) rfl rfl (rows a b) hrng hs
  have head : K22RankHeadIn g 0 32 8 := by
    obtain ⟨h1, h2, h3, h4, h5, rest⟩ := hr.rank
    exact ⟨(names _ (by decide)).trans h1, (names _ (by decide)).trans h2,
      (names _ (by decide)).trans h3, (names _ (by decide)).trans h4,
      (names _ (by decide)).trans h5, rest⟩
  obtain ⟨u, finish, keep⟩ := post tx pc rfl g head
  have addr : inCell out (0 + (tx : Int)).toNat = Layout.numTokensPerExpertAddr 0 tx := by
    simp [inCell, out, Layout.numTokensPerExpertAddr]
  rw [addr, sums] at val
  rw [addr] at frame
  refine ⟨u.memory, ?_, (keep _ (nonlocal_output tx)).trans val, ?_⟩
  · unfold consume
    dsimp only
    rw [run]
    simp only [bind, Except.bind]
    unfold pc at finish
    rw [finish]
    rfl
  · intro p hp hn
    exact (keep p hp).trans (frame p (fun h => hp (k22Var_local _ _ h)) hn)

private theorem writer :
    ∃ y, firstRun 1 expertMem = some y ∧ K22TopkCells (k22WL input) 0 y ∧
      y.cell (Layout.numTokensPerExpertAddr 0 0) =
        expertMem.cell (Layout.numTokensPerExpertAddr 0 0) ∧
      ∀ i < 256, i ≠ 0 → y.cell (rowCell counts i 0) = .of .int (if i = 1 then 1 else 0) := by
  obtain ⟨f, h, -, hr, run⟩ := prepare inputs.1 (tx := 1) (by decide)
  have cells : ∀ i < 256, h.memory.cell (rowCell counts i 1) = .of .int (rows 0 1 i) := by
    intro i _
    by_cases hi : i = 1
    · subst i
      exact hr.row 1 (by decide)
    rw [hr.frame _ (nonlocal_row i 1) (other_row (by decide) hi)]
    simp [rows, hi]
    rfl
  obtain ⟨y, ey, -, keep⟩ := consume_success f (tx := 1) (a := 0) (b := 1) (by decide) hr (by decide) (by decide) cells
  have globalKeep : ∀ p : Addr, p.space = .global 0 → p ≠ Layout.numTokensPerExpertAddr 0 1 →
      y.cell p = expertMem.cell p := by
    intro p hg hn
    have nl : p ∉ localCells := by
      rintro ⟨_, _, hp⟩
      rw [hg] at hp
      cases hp
    refine (keep p nl hn).trans (hr.frame p nl ?_)
    intro e _ he
    rw [he] at hg
    cases hg
  refine ⟨y, run.trans ey, ⟨?_, inputs.1.2⟩, globalKeep _ rfl (by decide), ?_⟩
  · intro t j
    refine (globalKeep _ rfl ?_).trans (inputs.1.1 t j)
    intro he
    have := congrArg Addr.region he
    exact (by decide : ("topk_idx" : VeriTile.Triton.RegionName) ≠ "num_tokens_per_expert") this
  · intro i _ _
    rw [keep _ (nonlocal_row i _) (by intro he; cases he)]
    by_cases hi : i = 1
    · subst i
      exact hr.row 0 (by decide)
    rw [hr.frame _ (nonlocal_row i _) (other_row (by decide) hi), if_neg hi]
    rfl

private theorem reader {m : DistState} (top : K22TopkCells (k22WL input) 0 m)
    {b : Int} (hb : 0 ≤ b ∧ b ≤ 1)
    (other : ∀ i < 256, i ≠ 0 → m.cell (rowCell counts i 0) = .of .int (if i = 1 then b else 0)) :
    ∃ z, firstRun 0 m = some z ∧ z.cell (Layout.numTokensPerExpertAddr 0 0) = .of .int (1 + b) := by
  obtain ⟨f, h, -, hr, run⟩ := prepare top (tx := 0) (by decide)
  have cells : ∀ i < 256, h.memory.cell (rowCell counts i 0) = .of .int (rows 1 b i) := by
    intro i hi
    by_cases hz : i = 0
    · subst i
      exact hr.row 0 (by decide)
    rw [hr.frame _ (nonlocal_row i _) (other_row (by decide) hz), other i hi hz, rows, if_neg hz]
  obtain ⟨z, ez, val, -⟩ := consume_success f (tx := 0) (a := 1) (by decide) hr (by decide) hb cells
  exact ⟨z, run.trans ez, val⟩

/-- UNSIGNED. Thread 0 alone counts its own row. After thread 1 writes, it counts
two rows. Both experiments execute the actual generated entry, including the reduction. -/
theorem expert_runs :
    ∃ y w z, firstRun 1 expertMem = some y ∧ firstRun 0 expertMem = some w ∧
      firstRun 0 y = some z ∧
      y.cell (Layout.numTokensPerExpertAddr 0 0) = expertMem.cell (Layout.numTokensPerExpertAddr 0 0) ∧
      w.cell (Layout.numTokensPerExpertAddr 0 0) = .of .int 1 ∧
      z.cell (Layout.numTokensPerExpertAddr 0 0) = .of .int 2 := by
  obtain ⟨y, A, top, keep, cells⟩ := writer
  obtain ⟨w, B, vw⟩ := reader inputs.1 (b := 0) (by decide) (by
    intro i _ _
    rw [ite_self]
    rfl)
  obtain ⟨z, C, vz⟩ := reader top (b := 1) (by decide) cells
  exact ⟨y, w, z, A, B, C, keep, vw, vz⟩

/-- UNSIGNED. Deleting just the expert barrier admits a data race on the pinned launch. -/
theorem dropped_expert_not_drf (env : Launch Unit) (hc : LoweredAllocs droppedExpertBarrierCfg) :
    ¬ DRF (launch env expertMem droppedExpertBarrierCfg) expertMem := by
  obtain ⟨y, w, z, A, B, C, keep, vw, vz⟩ := expert_runs
  refine expert_not_drf_of_runs env hc A B C keep ?_
  rw [vz, vw]
  intro he
  have bad := congrArg (fun x : VeriTile.Triton.MemCell => x.readAs .int) he
  simp only [VeriTile.Triton.MemCell.readAs_of_same, Option.some.injEq] at bad
  exact (by decide : (2 : Int) ≠ 1) bad

/-! ## The surviving rank clear -/

set_option maxRecDepth 8192 in
private theorem walk_clear (ctx : Worker)
    (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library) (K : Walk)
    (H B : List Statement) (hB : B = H ++ (genBodyC droppedRankBarrierCfg k22WClear).drop 8)
    (hH : Macro.anyNestedList (Cursor.site []) H = Bool.false) {f g1 g2 g3 : Expr.Frame}
    (h1 : (stmtsFx ctx H lib).run f = .ok g1)
    (hg1 : Expr.eval g1 expertGuard = .ok (.boolean Bool.false))
    (h2 : (stmtsFx ctx (((genBodyC droppedRankBarrierCfg k22WClear).drop 9).take 6) lib).run g1 = .ok g2)
    (hg2 : Expr.eval g2 rankGuard = .ok (.boolean Bool.true))
    (h3 : (stmtsFx ctx ((ranks droppedRankBarrierCfg).take 2) lib).run g2 = .ok g3) :
    let rest := (ranks droppedRankBarrierCfg).drop 3 ++ (genBodyC droppedRankBarrierCfg k22WClear).drop 16
    (Nested.walkL ctx [] chk B [] K lib).run f =
      (fun _ => (g3, barrier :: rest)) <$> chk (barrier :: rest) g3 := by
  have hd : (genBodyC droppedRankBarrierCfg k22WClear).drop 8 =
      .branch expertGuard (armOf (dl95C droppedRankBarrierCfg k22WClear)) [] ::
        (((genBodyC droppedRankBarrierCfg k22WClear).drop 9).take 6 ++
          .branch rankGuard (ranks droppedRankBarrierCfg) [] :: (genBodyC droppedRankBarrierCfg k22WClear).drop 16) := rfl
  have ha : ranks droppedRankBarrierCfg =
      (ranks droppedRankBarrierCfg).take 2 ++ barrier :: (ranks droppedRankBarrierCfg).drop 3 := rfl
  have hsite : Cursor.site [] barrier = Bool.true := by decide +kernel
  subst hB
  intro rest
  conv_lhs => rw [hd]
  rw [walkL_append, walkL_plain ctx [] chk lib _ _ _ hH f, h1]
  rw [bind_ok_eq, Nested.walkL]
  rw [Nested.walkS_branch_lib ctx [] chk lib (by decide +kernel) (by decide +kernel) g1, hg1]
  simp only [bind, Except.bind, Bool.false_eq_true, if_false]
  rw [Nested.walkL, walkL_append, walkL_plain ctx [] chk lib _ _ _ (by decide +kernel) g1, h2]
  rw [bind_ok_eq, Nested.walkL]
  rw [Nested.walkS_branch_lib ctx [] chk lib (by decide +kernel) (by decide +kernel) g2, hg2]
  simp only [bind, Except.bind, if_true]
  conv_lhs => rw [ha]
  rw [walkL_append, walkL_plain ctx [] chk lib _ _ _ (by decide +kernel) g2, h3]
  have hb : barrier = .invoke `T.sync_threads [] := rfl
  have hok : ∀ (x : Expr.Frame) (k : Expr.Frame → Except String (Expr.Frame × List Statement)),
      (Except.ok x >>= k) = k x := fun _ _ => rfl
  rw [hok]
  rw [hb] at hsite ⊢
  rw [Nested.walkL]
  simp only [Nested.walkS, Nested.plain, hsite, if_true, List.append_nil]
  rfl


private def atRank (tx : Nat) := Agent.thread (Layout.layoutCta 0 8) (tx / 32) tx
private def arrive (tx : Nat) : Emission :=
  ⟨atRank tx, SyncCut.half (Layout.layoutCta 0 8) 256 0, .noValue⟩

private theorem run_clear {tx : Nat} (ht : tx < 256) {f : Expr.Frame}
    (hf : (k22WArgsT 8 tx).toExecFrameDyn [(`num_tokens, .integer 64)] (k22WMemTk input) none = .ok f)
    (m : DistState) :
    let a := k22WArgsT 8 tx
    let c := a.worker
    let lib := Ops.threadLibraryAt c.mode c.support c.rounding k22Plan
    let p := Cursor.start f (k22LowBody droppedRankBarrierCfg k22WClear tx) []
    let prog := Nested.program c a.signalRegion lib
    ∃ y k, (prog.segment (.ok p)).run m = some y ∧
      prog.next (.ok p) m = .emitGroup (arrive tx) [] k ∧
      ∃ q, k [none] = .ok q ∧ K22ClearMid droppedRankBarrierCfg k22WClear q := by
  intro a c lib p prog
  let s := p.frame m
  obtain ⟨hn, hfx⟩ := k22WT_frame hf
  have hn' : s.names = ((k22WArgsT 8 0).binders.zip ((k22WArgsT 8 0).cta.pid.map
      fun i => Expr.Scalar.integer (Int.ofNat i)) ++ (k22WArgsT 8 0).tensors) ++
      (k22WArgsT 8 0).boundConsts ++ [(`num_tokens, .integer 64)] := hn
  have hfx' : s.fixed = ((k22WArgsT 8 0).tensors.map Prod.fst ++ (k22WArgsT 8 0).binders) ++
      (k22WArgsT 8 0).boundConsts.map Prod.fst ++ [`num_tokens] := hfx
  have init : K22StartFrame s := by
    unfold K22StartFrame
    rw [hn', hfx']
    exact ⟨by decide, by decide, rfl, rfl⟩
  have ag : c.agent = .thread c.cta (tx / 32) tx := k22WArgsT_agent 8 tx
  have consts : K22Consts c.consts := ⟨rfl, rfl, rfl⟩
  obtain ⟨g1, h1, hb, he, hn1, -, hl1, -⟩ := genK22_lowHead8_ok droppedRankBarrierCfg
    k22WClear ht c rfl consts ag (k22Worker_tid a) (k22Worker_storage_ne a) s init
    (bx := 8) (ne := 32) (by rw [hn']; rfl) (by rw [hn']; rfl) (by rw [hn']; rfl)
    (by decide) (by decide)
  have hg1 : Expr.eval g1 expertGuard = .ok (.boolean Bool.false) := by
    rw [eval_expertGuard hb he]; rfl
  obtain ⟨g2, h2, rb, re, hl2⟩ := genK22_rankHead6_ok c lib rfl (k22Worker_tid a)
    (k22Label_ne (by decide) a) g1 (bx := 8) (ne := 32) (nr := 8)
    (by rw [hl1 _ (by decide), hn']; rfl) (by rw [hl1 _ (by decide), hn']; rfl)
    (by rw [hl1 _ (by decide), hn']; rfl) (by rw [hl1 _ (by decide), hn']; rfl)
    (by rw [hl1 _ (by decide), hn']; rfl) (by decide) (by decide) (by decide)
  have hg2 : Expr.eval g2 rankGuard = .ok (.boolean Bool.true) := by
    rw [eval_rankGuard rb re]; rfl
  obtain ⟨g3, h3, hn3⟩ := genK22_rankArm2_ok c ag ht rfl consts g2
  have hn3' : SyncCut.threadsOf g3.names = .ok 256 := by
    unfold SyncCut.threadsOf
    rw [hn3, lookup_cons_ne (by decide), hl2 _ (by decide)]
    exact hn1
  have hk : SyncCut.phaseOf g3.names = .ok (2 * 0) := by
    unfold SyncCut.phaseOf
    rw [hn3, lookup_cons_ne (by decide), hl2 _ (by decide), hl1 _ (by decide), hn']
    rfl
  let rest := (ranks droppedRankBarrierCfg).drop 3 ++ (genBodyC droppedRankBarrierCfg k22WClear).drop 16
  let chk := Nested.check c a.signalRegion p
  have hs : (Nested.resume p (barrier :: rest)).rest = Cursor.syncThreads :: rest := rfl
  obtain ⟨k, cut, round⟩ := Cursor.syncThreads_round (layout := a.signalRegion) ag
    (p := Nested.resume p (barrier :: rest)) rfl hs hn3' hk
  have ok : chk (barrier :: rest) g3 = .ok () := by
    simp only [chk, Nested.check, cut]
    rfl
  have w := walk_clear c chk lib (.leaf (chk []) []) _ _ (k22LowBody_split _ _ tx)
    (k22LowBody_head_free _ _ tx) h1 hg1 (by rw [k22RankHead_eq]; exact h2) hg2
    (by unfold ranks; rw [k22RankArm_take2 _ _ ⟨rfl⟩]; exact h3)
  have nested : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.true :=
    k22LowBody_nested _ _ ⟨rfl⟩ rfl tx
  have run : (Nested.walk c a.signalRegion p lib).run (p.frame m) = .ok (g3, barrier :: rest) := by
    rw [Nested.walk, if_pos nested]
    change (Nested.walkL c [] chk (k22LowBody droppedRankBarrierCfg k22WClear tx)
      [] (.leaf (chk []) []) lib).run s = _
    rw [w]
    erw [ok]
    rfl
  refine ⟨g3.memory, k, ?_, ?_, ?_⟩
  · change (Prod.fst <$> (Nested.walk c a.signalRegion p lib).run (p.frame m)).toOption.map
      (·.memory) = _
    rw [run]
    rfl
  · change ((Nested.walk c a.signalRegion p lib).run (p.frame m) >>= fun fr =>
      (Nested.resume p fr.2).cutAfter c a.signalRegion fr.1).toOption.getD .finish = _
    rw [run]
    simp only [bind, Except.bind, cut]
    rfl
  · obtain ⟨q, eq, -⟩ := round [none]
    obtain ⟨q1, q2, q3, q4, q5, q6, q7, -⟩ :=
      syncThreads_round_mid (m := 0) ag rfl hs hn3' hk cut eq
    exact ⟨q, eq, q1, q2, q3, q7, q4, q5, q6⟩

private noncomputable abbrev rankLaunch (env : Launch Unit) := launch env (k22WMemTk input) droppedRankBarrierCfg

private def AtClear (y : Config (Except String Cursor)) (i : Nat) : Prop :=
  ∃ k, y.pc (atRank i) = some (.waiting (arrive i) [] k) ∧
    ∃ q, k [none] = .ok q ∧ K22ClearMid droppedRankBarrierCfg k22WClear q

private theorem clear_step (env : Launch Unit) (hc : LoweredAllocs droppedRankBarrierCfg)
    {tx : Nat} (ht : tx < 256) {x : Config (Except String Cursor)}
    (pc : x.pc (atRank tx) = ((rankLaunch env).initial (k22WMemTk input)).pc (atRank tx))
    (trace : x.trace = []) :
    ∃ y, step (rankLaunch env) x (.agent (atRank tx)) y ∧ y.trace = [] ∧
      y.pending = x.pending ∧ AtClear y tx := by
  obtain ⟨f, hf⟩ := k22WT_frame_ok (bx := 8) (by decide) ht (σ := k22WMemTk input) rfl
  have member : k22WThreadsF (k22WArgsT 8 tx).threadAgent = some (k22WArgsT 8 tx) :=
    k22WThreadsS_self rfl (by decide) ht
  have actor : (k22WArgsT 8 tx).threadAgent = atRank tx := k22WArgsT_agent 8 tx
  have worker := (ScaleArgs.worker_agent (k22WArgsT 8 tx)).trans actor
  have hp := k22WT_initial_pc (k22WEnv env) (k22WMemTk input) (k22WMemTk input)
    (S := fun _ => Bool.true) (bx := 8) rfl (by decide) ht droppedRankBarrierCfg k22WClear hc hf
  rw [actor] at hp
  obtain ⟨code, nxt⟩ := genLaunchC_program_nested (env := k22WEnv env) (σ := k22WMemTk input)
    (vals := k22WVals) (cfg := droppedRankBarrierCfg) (clearCfg := k22WClear) member
    (p := Cursor.start f (k22LowBody droppedRankBarrierCfg k22WClear tx) [])
    (.inl (k22LowBody_noLoopHide _ _ tx))
  rw [actor] at code nxt
  have home : Expr.Home (rankLaunch env).symm (k22WArgsT 8 tx).worker.agent
      (Cursor.start f (k22LowBody droppedRankBarrierCfg k22WClear tx) []).names := by
    apply Expr.home_of_homeB
    show Expr.homeB _ _ f.names = Bool.true
    rw [(k22WT_frame hf).1, worker]
    rfl
  obtain ⟨mem, k, ok, hk, mid⟩ := run_clear ht hf x.mem
  refine ⟨_, .segment (mem := mem) (pc.trans hp) rfl ?_ ?_ ?_, ?_, rfl, k, ?_, mid⟩
  · unfold rankLaunch launch
    rw [code]
    exact worker
  · intro q hq
    refine ⟨?_, ?_⟩
    · unfold rankLaunch launch at hq
      rw [← actor, genLaunchC_program member] at hq
      rw [← worker]
      exact Unroll.program_segment_home
        (threadLibraryAt_contractsHome _ _ _ _ _ _) (k22Worker_allocsScoped _) _ _ home _ q hq
    · rw [trace]
      rintro ⟨t, ht', -⟩
      simp [Transfer.pending] at ht'
  · unfold rankLaunch launch
    rw [code]
    exact ok
  · unfold Machine.trace at trace
    simp only [Machine.trace, List.filterMap_append, trace, List.nil_append]
    rfl
  · simp only [Function.update_self, rankLaunch, launch, nxt, hk, Next.cursor]

private theorem atRank_ne {i j : Nat} (hne : i ≠ j) : atRank i ≠ atRank j := by
  intro h
  exact hne (Agent.thread.inj h).2.2

private theorem partial_clear (env : Launch Unit) (hc : LoweredAllocs droppedRankBarrierCfg)
    (n : Nat) (bound : n ≤ 256) :
    let l := rankLaunch env
    let x := l.initial (k22WMemTk input)
    ∃ cs y, Run l x cs y ∧ y.trace = [] ∧ y.pending = [] ∧
      (∀ i < n, AtClear y i) ∧
      ∀ i ≥ n, y.pc (atRank i) = x.pc (atRank i) := by
  intro l x
  induction n with
  | zero => exact ⟨[], x, .nil _, rfl, rfl, fun _ h => by omega, fun _ _ => rfl⟩
  | succ n ih =>
    obtain ⟨cs, y, run, trace, pending, seen, later⟩ := ih (by omega)
    obtain ⟨z, step, trace', pend, here⟩ := clear_step env hc (tx := n) bound (later n le_rfl) trace
    refine ⟨_, z, run_append' run (.cons step (.nil _)), trace', pend.trans pending, ?_, ?_⟩
    · intro i hi
      by_cases heq : i = n
      · subst i; exact here
      unfold AtClear
      rw [step_pc_frame step _ (atRank_ne heq)]
      exact seen i (by omega)
    · intro i hi
      exact (step_pc_frame step _ (atRank_ne (by omega))).trans (later i (by omega))

private theorem arrive_step (env0 : Dist.Launch Unit) {tx : Nat}
    {s : Config (Except String Cursor)} {k1 : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hpc : s.pc (atRank tx) = some (.waiting (arrive tx) [] k1)) (hpend : s.pending = []) :
    step (rankLaunch env0) s (.agent (atRank tx))
      { s with history := s.history ++ [.issued (atRank tx) (arrive tx)]
               pc := Function.update s.pc (atRank tx) (some (.ready (k1 [none]))) } := by
  have hacc : (arrive tx).event.AccessibleBy (rankLaunch env0).symm (arrive tx).actor := by
    intro k p m h
    simp [arrive, SyncCut.half, Event.accesses, Bump.accesses, SyncCut.phaseObject] at h
  exact .fire hpc (fun x hx => by simp at hx; subst hx; simp [arrive, atRank, Agent.within])
    (.cons hacc (fun k p m h => by
        simp [arrive, SyncCut.half, Event.accesses, Bump.accesses, SyncCut.phaseObject] at h)
      (by simp [PendingFence, PendingArrival, hpend])
      (.bump _ _ _ (fun _ => rfl)) (.nil _))

private def Mid (s : Config (Except String Cursor)) (i : Nat) : Prop :=
  ∃ q, s.pc (atRank i) = some (.ready (.ok q)) ∧ K22ClearMid droppedRankBarrierCfg k22WClear q

private theorem all_arrive (env : Launch Unit) {x : Config (Except String Cursor)}
    (clear : ∀ i < 256, AtClear x i) (trace : x.trace = []) (pending : x.pending = [])
    (n : Nat) (hn : n ≤ 256) :
    ∃ cs y, Run (rankLaunch env) x cs y ∧ y.mem = x.mem ∧ y.pending = [] ∧
      y.trace = roundBlock (Layout.layoutCta 0 8) 0 n ∧
      (∀ i < n, Mid y i) ∧ ∀ i ≥ n, i < 256 → AtClear y i := by
  induction n with
  | zero => exact ⟨[], x, .nil _, rfl, pending, trace, fun _ h => by omega, fun i _ => clear i⟩
  | succ n ih =>
    obtain ⟨cs, y, run, mem, pend, tr, mid, later⟩ := ih (by omega)
    obtain ⟨k, pc, q, hk, hq⟩ := later n le_rfl hn
    have step := arrive_step env pc pend
    refine ⟨_, _, run_append' run (.cons step (.nil _)), mem, pend, ?_, ?_, ?_⟩
    · unfold Machine.trace at tr
      simp only [Machine.trace, List.filterMap_append, tr]
      simp [Occurrence.event?, roundBlock, List.range_succ, atRank, arrive]
    · intro i hi
      by_cases heq : i = n
      · subst i
        exact ⟨q, by simp [hk], hq⟩
      unfold Mid
      rw [step_pc_frame step _ (atRank_ne heq)]
      exact mid i (by omega)
    · intro i hi h
      unfold AtClear
      rw [step_pc_frame step _ (atRank_ne (by omega))]
      exact later i (by omega) h

private theorem nil_run (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library) {p : Cursor} (hc : p.code = []) (hp : p.pending = none) (σ : DistState)
    {n : Next (Except String Cursor)} (hcut : p.cutAfter ctx layout (p.frame σ) = .ok n) :
    ((Nested.program ctx layout lib).segment (.ok p)).run σ = some σ := by
  have hl : p.localPrefix = .ok [] := by simp [Cursor.localPrefix, hc, Macro.anyNestedList]
  simp [Nested.program, Nested.walk, hc, Macro.anyNestedList, Nested.flat, Walk.fx, Fx.segment,
    Cursor.checkedEffect, Cursor.effect, hl, hp, LocalWord.writeback, Fx.seq, Fx.ok, Fx.cond, stmtsFx,
    bind, Except.bind]
  split
  · rename_i heq; cases heq.symm.trans hcut
  · exact ⟨_, rfl, rfl⟩

private abbrev ret (t : Nat) : Emission :=
  ⟨atRank t, SyncCut.half (Layout.layoutCta 0 8) 256 1, .noValue⟩

private def Resumed (p : Cursor) : Prop :=
  p.todo = k22RankRest droppedRankBarrierCfg k22WClear ∧ p.pending = none ∧
  p.terminal = none ∧ p.signals = []

private theorem mid_step (env : Launch Unit) {t : Nat}
    (ht : t < 256) {s : Config (Except String Cursor)} (hmid : Mid s t) :
    ∃ k2 : List (Option VeriTile.Triton.MemCell) → Except String Cursor,
      step (rankLaunch env) s (.agent (atRank t))
        { s with history := s.history ++ [.segment (atRank t) ∅ ∅]
                 pc := Function.update s.pc (atRank t) (some (.waiting (ret t) [] k2)) } ∧
      ∃ p2, k2 [none] = .ok p2 ∧ Resumed p2 := by
  obtain ⟨p1, hpc, hc, hpd, htm, hsP, hrP, hn, hk⟩ := hmid
  have hthF : k22WThreadsF (k22WArgsT 8 t).threadAgent = some (k22WArgsT 8 t) :=
    k22WThreadsS_self rfl (by decide) ht
  have hagt : (k22WArgsT 8 t).threadAgent = .thread (Layout.layoutCta 0 8) (t / 32) t :=
    k22WArgsT_agent 8 t
  have hag' : (k22WArgsT 8 t).worker.agent = .thread (Layout.layoutCta 0 8) (t / 32) t := by
    rw [ScaleArgs.worker_agent, hagt]
  obtain ⟨hseg, hnx⟩ := genLaunchC_program_nested (env := k22WEnv env) (σ := k22WMemTk input)
    (vals := k22WVals) (cfg := droppedRankBarrierCfg) (clearCfg := k22WClear) hthF (p := p1)
    (.inr (by simp [hc, Macro.anyNestedList]))
  rw [hagt] at hseg hnx
  obtain ⟨k2, hk2, hres2⟩ := Cursor.cut_mid_resume (layout := (k22WArgsT 8 t).signalRegion)
    (ctx := (k22WArgsT 8 t).worker) hag' htm hrP hn hk (by decide) s.mem
  obtain ⟨hrd, hwr⟩ := Nested.program_segment_nil (k22WArgsT 8 t).worker (k22WArgsT 8 t).signalRegion
    (Ops.threadLibraryAt (k22WArgsT 8 t).worker.mode (k22WArgsT 8 t).worker.support
      (k22WArgsT 8 t).worker.rounding k22Plan) hc hpd s.mem
  have hnext := Nested.program_next_nil (k22WArgsT 8 t).worker (k22WArgsT 8 t).signalRegion
    (Ops.threadLibraryAt (k22WArgsT 8 t).worker.mode (k22WArgsT 8 t).worker.support
      (k22WArgsT 8 t).worker.rounding k22Plan) hc hpd s.mem hk2
  have hpc' : s.pc (.thread (Layout.layoutCta 0 8) (t / 32) t) = some (.ready (.ok p1)) := hpc
  have st := step.segment (l := genLaunchC (k22WEnv env) (k22WMemTk input) k22WThreadsF k22WVals
    droppedRankBarrierCfg k22WClear) (mem := s.mem) hpc' rfl (by rw [hseg]; exact hag')
    (fun q hq => by rw [hseg, hrd, hwr] at hq; simp at hq)
    (by rw [hseg]; exact nil_run _ _ _ hc hpd s.mem hk2)
  rw [hseg, hrd, hwr, hnx s.mem, hnext] at st
  refine ⟨k2, ?_, ?_⟩
  · simp only [Next.cursor, hag'] at st
    exact st
  · obtain ⟨p2, hp2, ht2, hpd2, htm2, -, hsg2, -⟩ := hres2 [none]
    exact ⟨p2, hp2, ht2, hpd2, htm2, hsg2.trans hsP⟩

private theorem half_odd : SyncCut.half (Layout.layoutCta 0 8) 256 1 =
    .wait (k22Phase (Layout.layoutCta 0 8)) .ge 256 (.atomic .cta .acquire) := by
  simp [SyncCut.half]

private theorem wait_step (env0 : Dist.Launch Unit) {t : Nat}
    {s : Config (Except String Cursor)} {k2 : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hpc : s.pc (atRank t) = some (.waiting (ret t) [] k2)) (hpend : s.pending = [])
    (hv : Counter.value (rankLaunch env0).initialCount s.trace (k22Phase (Layout.layoutCta 0 8)) = 256) :
    step (rankLaunch env0) s (.agent (atRank t))
      { s with history := s.history ++ [.issued (atRank t) (ret t)]
               pc := Function.update s.pc (atRank t) (some (.ready (k2 [none]))) } := by
  have hacc : (ret t).event.AccessibleBy (rankLaunch env0).symm (ret t).actor := by
    intro k p m h
    simp [SyncCut.half, Event.accesses, SyncCut.phaseObject] at h
  have hpc' : s.pc (atRank t) = some (.waiting
      ⟨atRank t, .wait (k22Phase (Layout.layoutCta 0 8)) .ge 256 (.atomic .cta .acquire), .noValue⟩ []
        k2) := by
    rw [hpc]
    show some (Cursor.waiting ⟨atRank t, SyncCut.half (Layout.layoutCta 0 8) 256 1, .noValue⟩ [] k2) = _
    rw [half_odd]
  have st := step.fire (l := rankLaunch env0) hpc' (fun x hx => by simp at hx; subst hx; simp [atRank, Agent.within])
    (.cons (by rw [← half_odd]; exact hacc)
      (fun k p m h => by simp [Event.accesses, SyncCut.phaseObject] at h)
      (by simp [PendingFence, PendingArrival, hpend])
      (.wait _ _ _ _ _ _ rfl (by show 256 ≤ _; rw [hv])) (.nil _))
  rw [← half_odd] at st
  exact st


private theorem release_thread (env : Launch Unit) {t : Nat}
    (ht : t < 256) {x : Config (Except String Cursor)} (hmid : Mid x t)
    (pend : x.pending = [])
    (hv : Counter.value (rankLaunch env).initialCount x.trace (k22Phase (Layout.layoutCta 0 8)) = 256) :
    ∃ z p, Run (rankLaunch env) x [.agent (atRank t), .agent (atRank t)] z ∧
      z.pc (atRank t) = some (.ready (.ok p)) ∧ Resumed p ∧
      z.mem = x.mem ∧ z.pending = [] ∧ z.trace = x.trace ++ [(atRank t, (ret t).event)] ∧
      ∀ i, i ≠ t → z.pc (atRank i) = x.pc (atRank i) := by
  obtain ⟨k, st, p, hp, hr⟩ := mid_step env ht hmid
  let y : Config (Except String Cursor) :=
    { x with history := x.history ++ [.segment (atRank t) ∅ ∅]
             pc := Function.update x.pc (atRank t) (some (.waiting (ret t) [] k)) }
  have trace : y.trace = x.trace := by
    simp [y, Machine.trace, Occurrence.event?]
  have st' := wait_step env (t := t) (s := y) (k2 := k) (by simp [y]) pend (by rwa [trace])
  refine ⟨_, p, .cons st (.cons st' (.nil _)), by simp [hp], hr, rfl, pend, ?_, ?_⟩
  · simp [y, Machine.trace, Occurrence.event?]
  · intro i hi
    exact (step_pc_frame st' _ (atRank_ne hi)).trans (step_pc_frame st _ (atRank_ne hi))

/-- UNSIGNED. All threads run the clear and fire its arrival, then threads zero and one
return through the surviving barrier. Both are ready to execute the rank arm's suffix. -/
theorem rank_clear_prefix (env : Launch Unit) (hc : LoweredAllocs droppedRankBarrierCfg) :
    let l := launch env (k22WMemTk input) droppedRankBarrierCfg
    ∃ cs y, Run l (l.initial (k22WMemTk input)) cs y ∧
      ∀ t < 2, ∃ p, y.pc (layoutThread 0 8 t) = some (.ready (.ok p)) ∧
        p.todo = (ranks droppedRankBarrierCfg).drop 3 ∧
        p.pending = none ∧ p.terminal = none ∧ p.signals = [] := by
  obtain ⟨_, x, clear, tr, pend, ready, -⟩ := partial_clear env hc 256 le_rfl
  obtain ⟨_, y, arriveAll, _, py, ty, mid, -⟩ := all_arrive env ready tr pend 256 le_rfl
  have hv : Counter.value (rankLaunch env).initialCount y.trace (k22Phase (Layout.layoutCta 0 8)) =
      256 := by
    rw [ty, ← List.nil_append (roundBlock _ 0 256), value_roundBlock]
    rfl
  obtain ⟨z, p, r0, pc0, h0, _, pz, tz, other⟩ :=
    release_thread env (t := 0) (by decide) (mid 0 (by decide)) py hv
  have mid1 : Mid z 1 := by
    unfold Mid
    rw [other 1 (by decide)]
    exact mid 1 (by decide)
  have hv' : Counter.value (rankLaunch env).initialCount z.trace (k22Phase (Layout.layoutCta 0 8)) =
      256 := by
    rw [tz]
    change Counter.value _ (y.trace ++ roundBlock (Layout.layoutCta 0 8) 1 1) _ = _
    rw [value_roundBlock, hv]
    rfl
  obtain ⟨u, q, r1, pc1, h1, _, _, _, other'⟩ := release_thread env (by decide) mid1 pz hv'
  refine ⟨_, u, run_append' (run_append' (run_append' clear arriveAll) r0) r1, ?_⟩
  intro t ht
  interval_cases t
  · exact ⟨p, (other' 0 (by decide)).trans pc0, h0⟩
  · exact ⟨q, pc1, h1⟩

end VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout.Refute
