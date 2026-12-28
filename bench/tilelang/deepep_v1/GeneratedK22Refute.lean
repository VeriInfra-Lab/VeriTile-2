import bench.tilelang.deepep_v1.GeneratedLayoutLaunch

/-!
# K22 generated barrier deletions (UNSIGNED, #2597)

The two edits below are measured against the generated program with the rank-clear
barrier still installed. The source cuts and the walk equations are unconditional.
The DRF reductions use *output observations* of finite prefixes, with no hypotheses on
conflict addresses, recorded accesses or happens-before. Constructing the concrete
prefixes and evaluating their outputs remain separate obligations.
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

private theorem contribution {tx : Nat} (ht : tx < 2) :
    (k22WL input).threadExpertCount 0 tx 0 = 1 := by
  interval_cases tx <;> decide +kernel

private theorem producer {m : DistState} (top : K22TopkCells (k22WL input) 0 m)
    {tx : Nat} (ht : tx < 2) {f : Expr.Frame}
    (hf : (k22WArgsT 0 tx).toExecFrameDyn [(`num_tokens, .integer 64)] expertMem none = .ok f) :
    let c := (k22WArgsT 0 tx).worker
    let lib := Ops.threadLibraryAt c.mode c.support c.rounding k22Plan
    let body := k22LowBody droppedExpertBarrierCfg k22WClear tx
    ∃ g h : Expr.Frame, (stmtsFx c (body.take 8) lib).run ((Cursor.start f body []).frame m) = .ok g ∧
      Expr.eval g expertGuard = .ok (.boolean Bool.true) ∧
      (stmtsFx c ((expert droppedExpertBarrierCfg).take 1) lib).run g = .ok h ∧
      h.memory.cell ⟨.shared (Layout.layoutCta 0 0),
        "tokens_per_expert_per_thread", tx * 4⟩ = .of .int 1 := by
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
  obtain ⟨g', h1', hb, he, _⟩ := genK22_lowHead8_ok droppedExpertBarrierCfg k22WClear
    bound c rfl k a (k22Worker_tid (k22WArgsT 0 tx)) (k22Worker_storage_ne (k22WArgsT 0 tx))
    s init bx eps ne (by decide) (by decide)
  cases h1.symm.trans h1'
  refine ⟨g, h, h1, ?_, h2, ?_⟩
  · rw [eval_expertGuard hb he]; rfl
  · have val := row 0 (by decide)
    rw [contribution ht] at val
    exact val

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
set_option maxHeartbeats 2000000 in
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
  show (Nested.walkS c [] chk _ _ _ lib).run g = _
  rw [walkS_plain c [] chk lib plain]
  simp only [Walk.seq, stmtFx_branch_run c lib guardRun, if_true]
  rw [split, stmtsFx_append_run, loopRun]
  rfl

set_option maxRecDepth 8192 in
set_option maxHeartbeats 2000000 in
/-- UNSIGNED. From the actual entry, either selected thread enters DL:95 and writes
one to its first count cell. The remaining segment is the original reduction and
postlude with no intervening site. No segment-success assumption is used. -/
theorem expert_produces {m : DistState} (top : K22TopkCells (k22WL input) 0 m)
    {tx : Nat} (ht : tx < 2) :
    ∃ f h : Expr.Frame, (k22WArgsT 0 tx).toExecFrameDyn [(`num_tokens, .integer 64)] expertMem none = .ok f ∧
      h.memory.cell ⟨.shared (Layout.layoutCta 0 0), "tokens_per_expert_per_thread", tx * 4⟩ =
        .of .int 1 ∧ firstRun tx m = consume tx f h := by
  obtain ⟨f, hf⟩ := k22WT_frame_ok (bx := 0) (tx := tx) (by decide) (by omega)
    (σ := expertMem) rfl
  obtain ⟨g, h, h1, hg, h2, value⟩ := producer top ht hf
  refine ⟨f, h, hf, value, ?_⟩
  let a := k22WArgsT 0 tx
  let c := a.worker
  let p := Cursor.start f (k22LowBody droppedExpertBarrierCfg k22WClear tx) []
  let chk := Nested.check c a.signalRegion p
  let lib := Ops.threadLibraryAt c.mode c.support c.rounding k22Plan
  have nested : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.true := by
    change Macro.anyNestedList (Cursor.site []) ((k22LowBody droppedExpertBarrierCfg
      k22WClear tx).takeWhile fun s => !Cursor.site [] s) = Bool.true
    rw [k22LowBody_code]
    decide +kernel
  have walk := producer_walk c chk lib (.leaf (chk []) []) h1 hg h2
  unfold firstRun
  simp only [hf]
  change (Prod.fst <$> (Nested.walk c a.signalRegion p lib).run (p.frame m)).toOption.map
    (·.memory) = _
  rw [Nested.walk, if_pos nested]
  change (Prod.fst <$> (Nested.walkL c [] chk (k22LowBody droppedExpertBarrierCfg
    k22WClear tx) [] (.leaf (chk []) []) lib).run (p.frame m)).toOption.map (·.memory) = _
  rw [walk]
  rfl

end VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout.Refute
