import VeriTile.TileLang.Scale.StepScoped
import bench.tilelang.deepep_v1.GeneratedK22Drf

/-!
# K22 generated barrier deletions (UNSIGNED, #2597)

The two edits below are measured against the generated program with the rank-clear
barrier still installed. The source cuts and the walk equations are unconditional.
The DRF reductions use *output observations* of finite prefixes, with no hypotheses on
conflict addresses, recorded accesses or happens-before. On the row's initial memory,
`dropped_expert_run_fault` witnesses a fault before the first step. The auxiliary
`expert_runs` and `dropped_expert_not_drf` use typed zero initial shared cells.
For the rank deletion, `rank_runs` compares the outputs after the clear barrier and
`dropped_rank_not_drf` proves the race on the row's initial memory. The step-scoping
obligation is discharged by the front-end theorem from #3022.
-/

namespace VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout.Refute

open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.TileScaleDeepEPV1.Layout
  (LayoutParams K22BarrierCfg droppedExpertBarrierCfg droppedRankBarrierCfg layoutThread)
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
    {x y w z : Config (Except String Cursor)}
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
  have advance := genK22C_hscSW Scale.Nested.dl135StepScoped (k22WEnv env) σ k22WThreadsF k22WVals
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

private theorem producer {σ m : DistState} (top : K22TopkCells (k22WL input) 0 m)
    {tx : Nat} (ht : tx < 2) {f : Expr.Frame}
    (hf : (k22WArgsT 0 tx).toExecFrameDyn [(`num_tokens, .integer 64)] σ none = .ok f) :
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
        ((genProgram droppedExpertBarrierCfg).launchDims k22WVals) σ none = .ok f := by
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

private theorem expertAllocs : LoweredAllocs droppedExpertBarrierCfg := by
  obtain ⟨b, hb, ha⟩ := Program.threadBody_ok_allocs_of_eq
    (p := genProgram droppedExpertBarrierCfg) (expected := k22Allocs) (by decide +kernel)
  unfold LoweredAllocs genLowered
  rw [hb]
  exact ha

private theorem rankAllocs : LoweredAllocs droppedRankBarrierCfg := by
  obtain ⟨b, hb, ha⟩ := Program.threadBody_ok_allocs_of_eq
    (p := genProgram droppedRankBarrierCfg) (expected := k22Allocs) (by decide +kernel)
  unfold LoweredAllocs genLowered
  rw [hb]
  exact ha

/-- UNSIGNED. Deleting the expert barrier admits a race with typed zero initial shared cells.
This auxiliary experiment changes the default shared-memory contents. -/
theorem dropped_expert_not_drf (env : Launch Unit) :
    ¬ DRF (launch env expertMem droppedExpertBarrierCfg) expertMem := by
  have hc := expertAllocs
  obtain ⟨y, w, z, A, B, C, keep, vw, vz⟩ := expert_runs
  refine expert_not_drf_of_runs env hc A B C keep ?_
  rw [vz, vw]
  intro he
  have bad := congrArg (fun x : VeriTile.Triton.MemCell => x.readAs .int) he
  simp only [VeriTile.Triton.MemCell.readAs_of_same, Option.some.injEq] at bad
  exact (by decide : (2 : Int) ≠ 1) bad

/-! ## Expert fault on the pinned memory -/
open private lookupView read from VeriTile.TileLang.DSL.Expr in
private theorem bad_read {f : Expr.Frame} {n : Name} {x y : Value} {r : Expr.Region} {R C a b : Nat}
    (hl : f.names.lookup n = some (.region r)) (hax : r.axes = Expr.denseAxes [R, C])
    (hd : r.dtype = .int)
    (hx : Expr.eval f x = .ok (.integer a)) (hy : Expr.eval f y = .ok (.integer b))
    (ha : a < R) (hb : b < C)
    (hc : (f.memory.cell { r.base with offset := r.base.offset + a * C + b }).readAs .int = none) :
    Expr.eval f (.index n [.atIndex x, .atIndex y]) = .error "buffer cell is not an integer" := by
  have hs : Expr.subscripts f [.atIndex x, .atIndex y] = .ok [.point a, .point b] := by
    simp [Expr.subscripts, hx, hy, bind, Except.bind, pure, Except.pure]
    unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.integer
    rfl
  simp only [Expr.eval, lookupView, hl, hs, select_two r R C a b hax ha hb, bind, Except.bind]
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.read
  simp [hd, hc, pure, Except.pure]
  rfl

open private intBound from VeriTile.TileLang.Exec.Stmt in
private theorem reduce_fault (ctx : Worker) (hctx : ctx.allocs = k22Allocs)
    (htid : ctx.tid.isSome = Bool.true) {f : Expr.Frame} {tx : Nat}
    {bv ev : Int} {rsh : Expr.Region}
    (hltx : f.names.lookup `tx = some (.integer tx))
    (hth : f.names.lookup `threads = some (.integer 256)) (hfi : f.fixed.contains `i = Bool.false)
    (hsh : f.names.lookup `tokens_per_expert_per_thread = some (.region rsh))
    (hshax : rsh.axes = Expr.denseAxes [256, 4]) (hshd : rsh.dtype = .int)
    (hshs : rowCell rsh 0 tx ∉ regionSet (k22Var ctx `sum))
    (hvb : Expr.eval f (sc `expert_begin_idx) = .ok (.integer bv))
    (hve : Expr.eval f (sc `expert_end_idx) = .ok (.integer ev))
    (hbt : -2^31 ≤ bv + tx ∧ bv + tx < 2^31) (hG : bv + tx < ev) (htx4 : tx < 4)
    (bad : (f.memory.cell (rowCell rsh 0 tx)).readAs .int = none) :
    (stmtsFx ctx ((expert k22WCfg).drop 2)
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run f =
      .error "buffer cell is not an integer" := by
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
  obtain ⟨f1, e1, hn1, hm1, -⟩ := stmtFx_var_ok ctx lib htid `sum hfs f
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
  have hfr2 : ∀ p, p ∉ regionSet (k22Var ctx `sum) → f2.memory.cell p = f.memory.cell p :=
    fun p hp => ((stepFx_sound ctx redInit).frame f1 f2 h2'' p fun h => hp (hloc hs1 h)).trans
      (by rw [hm1])
  have hl2 : ∀ n, (n == `sum) = Bool.false → f2.names.lookup n = f.names.lookup n := fun n h => by
    rw [hn2]; exact hl1 n h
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

  let F := expFrame f2 f2.memory (gI 0 ++ [])
  have hFn : ∀ n, (n == `i) = Bool.false → F.names.lookup n = f2.names.lookup n := fun n h => by
    show ((`i, _) :: f2.names).lookup n = _
    rw [lookup_cons_ne h]
  have hshF : F.names.lookup `tokens_per_expert_per_thread = some (.region rsh) := by
    rw [hFn _ (by decide), hl2 _ (by decide)]; exact hsh
  have hiF : Expr.eval F (.ident `i) = .ok (.integer (0 : Nat)) := by
    apply eval_ident; show ((`i, _) :: f2.names).lookup `i = _; simp [List.lookup]
  have htxF : Expr.eval F (.ident `tx) = .ok (.integer tx) := by
    apply eval_ident; rw [hFn _ (by decide), hl2 _ (by decide)]; exact hltx
  have hsF : Expr.eval F (.index `sum [.atIndex (.integer 0)]) = .ok (.integer 0) := by
    change Expr.eval F (sc `sum) = _
    rw [eval_sc_congr (f := f2) (hFn _ (by decide)) rfl rfl]
    exact hsum2
  have hcell : (F.memory.cell (rowCell rsh 0 tx)).readAs .int = none := by
    change (f2.memory.cell _).readAs .int = none
    rw [hfr2 _ hshs]; exact bad
  have hx := bad_read hshF hshax hshd hiF htxF (by decide) htx4 hcell
  have fail : (stmtFx ctx redAdd lib).run F = .error "buffer cell is not an integer" := by
    change Expr.step F redAdd = _
    simp only [redAdd, Expr.step, hsF, hx, bind, Except.bind]
  have first : (kI (gI 0)).run f2 = .error "buffer cell is not an integer" := by
    show (Fx.scope (gI 0) (stmtsFx ctx [redAdd] lib)).run (expFrame f2 f2.memory []) = _
    rw [scope_expFrame]
    simp only [stmtsFx, Fx.seq, Fx.ok]
    rw [show (stmtFx ctx redAdd lib).run (expFrame f2 f2.memory (gI 0 ++ [])) = _ from fail]
    rfl
  have h3 : (stmtFx ctx redLoop lib).run f2 = .error "buffer cell is not an integer" := by
    show (stmtFx ctx (.loop [`i] `T.serial [.pos (.ident `threads)] [redAdd]) lib).run f2 = _
    rw [hrun3]
    simp only [bind, Except.bind]
    have split : List.range 256 = 0 :: List.range' 1 255 := by
      rw [List.range_eq_range']
      rfl
    rw [split, List.map_cons, Fx.iter]
    simp only [Fx.seq, first, bind, Except.bind]
  unfold expert
  rw [dl95C_drop2 k22WCfg k22WClear rfl]
  simp only [stmtsFx, Fx.seq, stmtFx_branch_run ctx lib hgv, decide_eq_true hG, if_true,
    e1', h2, h3, Fx.ok, bind, Except.bind]

/-- UNSIGNED. Thread 1 consumes row 0 before its owner runs. The pinned shared cell
is not an integer, so the initial expert segment cannot step. -/
theorem dropped_expert_fault (env : Launch Unit) :
    let m := k22WMemTk input
    let l := launch env m droppedExpertBarrierCfg
    Fault l (l.initial m) := by
  intro m l
  have hc := expertAllocs
  have bound : 1 < 256 := by decide
  obtain ⟨f, hf⟩ := k22WT_frame_ok (bx := 0) (by decide) bound (σ := m) rfl
  obtain ⟨g, h, h1, hg, h2, hr⟩ := producer (tx := 1) inputs.2 (by decide) hf
  let a := k22WArgsT 0 1
  let c := a.worker
  let p := Cursor.start f (k22LowBody droppedExpertBarrierCfg k22WClear 1) []
  let chk := Nested.check c a.signalRegion p
  let lib := Ops.threadLibraryAt c.mode c.support c.rounding k22Plan
  have bad : (h.memory.cell (rowCell counts 0 1)).readAs .int = none := by
    rw [hr.frame _ (nonlocal_row 0 1) (other_row (by decide) (by decide))]
    rfl
  have fail := reduce_fault c rfl (k22Worker_tid a) hr.tid hr.threads hr.free hr.sh rfl rfl
    (fun hi => nonlocal_row _ _ (k22Var_local _ _ hi)) hr.lo hr.hi
    (by decide) (by decide) (by decide) bad
  have nested : Macro.anyNestedList (Cursor.site []) ((k22LowBody droppedExpertBarrierCfg
      k22WClear 1).takeWhile fun s => !Cursor.site [] s) = Bool.true := by
    rw [k22LowBody_code]
    decide +kernel
  have walk := producer_walk (tx := 1) c chk lib (.leaf (chk []) []) h1 hg h2
  have run : ((Nested.program c a.signalRegion lib).segment (.ok p)).run m = none := by
    refine (start_run c a.signalRegion lib f _ m nested).trans ?_
    change (Prod.fst <$> (Nested.walkL c [] chk (k22LowBody droppedExpertBarrierCfg
      k22WClear 1) [] (.leaf (chk []) []) lib).run (p.frame m)).toOption.map (·.memory) = _
    rw [walk, fail]
    rfl
  have member : k22WThreadsF a.threadAgent = some a := k22WThreadsS_self rfl (by decide) bound
  have hp := k22WT_initial_pc (k22WEnv env) m m (S := fun _ => Bool.true) (bx := 0)
    rfl (by decide) bound droppedExpertBarrierCfg k22WClear hc hf
  have code := (genLaunchC_program_nested (env := k22WEnv env) (σ := m)
    (vals := k22WVals) (cfg := droppedExpertBarrierCfg) (clearCfg := k22WClear) member
    (p := p) (.inl (k22LowBody_noLoopHide _ _ 1))).1
  have start : (l.initial m).pc a.threadAgent = some (.ready (.ok p)) := by
    unfold l launch a p k22WThreadsF
    exact hp
  have dead : ((l.program a.threadAgent).segment (.ok p)).run (l.initial m).mem = none := by
    unfold l launch
    rw [code]
    exact run
  refine .inl ⟨_, _, start, ?_, trivial⟩
  rintro ⟨_, st⟩
  cases st with
  | segment hat hcode _ _ hrun =>
    rw [start] at hat
    cases hat
    rw [hcode, dead] at hrun
    cases hrun
  | fire hat => rw [start] at hat; cases hat

/-- UNSIGNED. The empty schedule already witnesses the fault on the row's own memory. -/
theorem dropped_expert_run_fault (env : Launch Unit) :
    let m := k22WMemTk input
    let l := launch env m droppedExpertBarrierCfg
    Run l (l.initial m) [] (l.initial m) ∧ Fault l (l.initial m) :=
  ⟨.nil _, dropped_expert_fault env⟩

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

private abbrev rankW (t : Nat) := (k22WArgsT 8 t).worker
private abbrev rankSet (t : Nat) := k22TokLoopW (k22WL input) 0 8 t (rankW t).storage
private abbrev rankCells := k22ShCell 0 8

private def rankNames (t : Nat) :=
  let a := k22WArgsT 8 0
  k22HeadPre (rankW t) t ++ (a.binders.zip (a.cta.pid.map
    fun i => Expr.Scalar.integer (Int.ofNat i)) ++ a.tensors ++ a.boundConsts ++
      [(`num_tokens, Expr.Scalar.integer 64)])

private def RangeKept (t : Nat) (m old : DistState) : Prop :=
  ∀ n ∈ [`rank_begin_idx, `rank_end_idx], ∀ q ∈ regionSet (k22Var (rankW t) n),
    m.cell q = old.cell q

private structure HeadState (t : Nat) (g : Expr.Frame) : Prop where
  names : g.names = rankNames t
  inv : K22SegInv (k22WL input) 0 8 t (rankSet t) g

private structure Cleared (tx : Nat) (m y : DistState) : Prop where
  other : ∀ i, i < tx → RangeKept i y m
  globalCells : ∀ q : Addr, q.space = .global 0 → y.cell q = m.cell q
  zero : ∀ i < 256, ∀ j < 8, (2 * i + j / 4) % 256 = tx →
    y.cell (rankCells i j) = .of .int 0
  preserve : ∀ i j, m.cell (rankCells i j) = .of .int 0 →
    y.cell (rankCells i j) = .of .int 0

private theorem keep_zero (c : Worker) {g t : Nat} (hag : c.agent = .thread c.cta g t)
    (ht : t < 256) (hctx : c.allocs = k22Allocs) (hk : K22Consts c.consts) {f f' : Expr.Frame}
    (h : (stmtsFx c [dl119, dl120Stmt]
      (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run f = .ok f')
    (q : Addr) (hz : f.memory.cell q = .of .int 0) : f'.memory.cell q = .of .int 0 := by
  have hfind : c.allocs.find? (·.name == `tokens_per_rank_per_thread) = some rankShAlloc := by
    rw [hctx]; rfl
  obtain ⟨g1, e1, h⟩ := stmtsFx_cons_inv c _ h
  obtain ⟨g2, e2, h⟩ := stmtsFx_cons_inv c _ h
  obtain rfl : g2 = f' := Except.ok.inj h
  have v1 : (stmtFx c dl119 (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run f =
      .ok { f with
        names := (rankShAlloc.name, .region (k22View c.storage c.cta c.tid rankShAlloc [256, 8])) ::
          f.names,
        fixed := rankShAlloc.name :: f.fixed } := by
    simp only [dl119, stmtFx, hfind, allocFx]
    exact allocate_rankSh_ok _ _ _ _ _ hk
  obtain rfl := Except.ok.inj (v1.symm.trans e1)
  have v2 := genK22_sharedClear_ok c hag ht rankShAlloc [256, 8] { f with
    names := (rankShAlloc.name, .region (k22View c.storage c.cta c.tid rankShAlloc [256, 8])) :: f.names,
    fixed := rankShAlloc.name :: f.fixed } (by simp [List.lookup, rankShAlloc]) rfl
  obtain rfl := Except.ok.inj (v2.symm.trans e2)
  simp only [Ops.threadClearContract, Ops.threadFillContract, Ops.writeContract]
  unfold Ops.overlay
  dsimp only
  split
  · rfl
  · exact hz

private theorem rankStorage (t : Nat) :
    ∀ n ∈ [`rank_begin_idx, `rank_end_idx], ∀ k ∈ [`expert_begin, `expert_end,
      `is_in_rank, `expert_idx, `rank_idx], (rankW t).storage n ≠ (rankW t).storage k := by
  intro n hn k hk
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hn hk
  rcases hn with rfl | rfl <;> rcases hk with rfl | rfl | rfl | rfl | rfl <;>
    exact k22Label_ne (by decide) (k22WArgsT 8 t)

private theorem clear_facts {tx : Nat} (ht : tx < 256) {f : Expr.Frame}
    (hf : (k22WArgsT 8 tx).toExecFrameDyn [(`num_tokens, .integer 64)] (k22WMemTk input) none = .ok f)
    (m : DistState) {g1 g2 g3 : Expr.Frame}
    (runs : K22HeadRuns droppedRankBarrierCfg k22WClear (rankW tx) tx
      ((Cursor.start f (k22LowBody droppedRankBarrierCfg k22WClear tx) []).frame m) g1 g2 g3) :
    HeadState tx g3 ∧ Cleared tx m g3.memory := by
  let a := k22WArgsT 8 tx
  let c := a.worker
  let body := k22LowBody droppedRankBarrierCfg k22WClear tx
  let s := (Cursor.start f body []).frame m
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
  have name := genK22_head_names droppedRankBarrierCfg k22WClear ⟨rfl⟩ ht c rfl consts ag
    (k22Worker_tid a) s init runs
  obtain ⟨h1, -, h2, -, h3, -⟩ := runs
  rw [hn'] at name
  have inv := genK22C_segInv_headL droppedRankBarrierCfg k22WClear ⟨rfl⟩ (k22WL input) 0 8 ht
    c rfl consts ag (k22Worker_tid a) rfl (k22Worker_storage_shR a) (k22Worker_storage_ne a)
    (k22Label_ne (by decide) a) (rankStorage tx `rank_begin_idx (by simp))
    (rankStorage tx `rank_end_idx (by simp)) s init h1 h2 h3
    (by rw [hn']; rfl) (by rw [hn']; rfl) (by rw [hn']; rfl) (by rw [hn']; rfl) (by rw [hn']; rfl)
    (by rw [hn']; exact ⟨⟨⟨.global 0, "is_token_in_rank", 0⟩, Expr.denseAxes [64, 8], .bool,
      Bool.false⟩, rfl, rfl, rfl⟩) (by rw [hn']; rfl) (by rw [hn']; rfl)
    (by rw [hfx']; decide) (by rw [hfx']; decide) (by
      intro n hn
      rw [hn']
      simp only [List.mem_append, k22TokNames, rankHeadScalars, List.mem_cons, List.not_mem_nil,
        or_false] at hn
      rcases hn with (rfl | rfl | rfl) | (rfl | rfl) <;> rfl)
    rfl rfl (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
  rw [k22RankHead_eq] at h2
  rw [k22RankArm_take2 _ _ ⟨rfl⟩] at h3
  obtain ⟨_, e, _, _, _, _, _, _, _, _, _, _, _, keep⟩ := genK22_lowHead8_ok
    droppedRankBarrierCfg k22WClear ht c rfl consts ag (k22Worker_tid a)
    (k22Worker_storage_ne a) s init (bx := 8) (ne := 32)
    (by rw [hn']; rfl) (by rw [hn']; rfl) (by rw [hn']; rfl) (by decide) (by decide)
  cases e.symm.trans h1
  have keep2 := genK22_rankHead6_memL c _ rfl (k22Worker_tid a) h2
  have keep3 := (genK22_rankArm2_frameL c ag ht rfl consts h3).2.2.2
  have other : ∀ p, p.space ≠ .shared c.cta → p.space ≠ .local c.cta (c.tid.getD 0) →
      g3.memory.cell p = m.cell p :=
    fun p hs hl => (keep3 p hs).trans ((keep2 p hl).trans (keep p hs hl))
  refine ⟨⟨name, inv⟩, ?_, ?_, ?_, ?_⟩
  · intro i hi n _ q hq
    have sp : q.space = .local (Layout.layoutCta 0 8) i := hq.1
    apply other
    · rw [sp]; simp
    · change q.space ≠ .local (Layout.layoutCta 0 8) tx
      rw [sp]; simp [Nat.ne_of_lt hi]
  · intro q hg
    exact other q (by rw [hg]; simp) (by rw [hg]; simp)
  · intro i hi j hj hown
    have hz := genK22_rankArm2_zero c ag ht rfl consts h3 hi hj hown
    simp only [rowCell8, show (k22View c.storage c.cta c.tid rankShAlloc [256, 8]).base =
        ⟨.shared (Layout.layoutCta 0 8), "tokens_per_rank_per_thread", 0⟩ from rfl, Nat.zero_add] at hz
    exact hz
  · intro i j hz
    apply keep_zero c ag ht rfl consts h3
    rw [keep2 _ (by simp [rankCells, k22ShCell])]
    have hs : RegionsIn k22ExpHeadNames localCells s := by
      have hf' : (k22WArgsT 8 tx).toExecFrameDyn
          ((genProgram droppedRankBarrierCfg).launchDims k22WVals) (k22WMemTk input) none = .ok f := by
        rw [k22WDims_eq]; exact hf
      exact k22_regionsIn_start_free_dyn hf' (by
        show K22HeadNamesFree (k22WArgsT 8 0)
        unfold K22HeadNamesFree
        decide) (by decide) localCells body m
    have hw := (genK22C_expHead_fp droppedRankBarrierCfg k22WClear c ag ht rfl consts s hs).1
    have sound := stmtsFx_sound_lib c (contractsSoundAt_threadLibraryAt c k22Plan)
      (k22Worker_allocsScoped a) (body.take 8)
    refine (sound.frame s _ h1 _ ?_).trans hz
    intro hq
    rcases hw _ hq with ⟨_, _, h⟩ | ⟨e, -, h⟩
    · cases h
    · have bad := congrArg Addr.region h
      exact (by decide : ("tokens_per_rank_per_thread" : VeriTile.Triton.RegionName) ≠
        "tokens_per_expert_per_thread") bad

private def OnePhase (t : Nat) (p : Cursor) (m : DistState) : Prop :=
  ∃ g, HeadState t g ∧ p.names = (SyncCut.phaseName, .integer 1) :: g.names ∧
    p.fixed = g.fixed ∧ RangeKept t m g.memory

private def TwoPhases (t : Nat) (p : Cursor) (m : DistState) : Prop :=
  ∃ g, HeadState t g ∧ p.names = (SyncCut.phaseName, .integer 2) ::
    (SyncCut.phaseName, .integer 1) :: g.names ∧ p.fixed = g.fixed ∧ RangeKept t m g.memory

private structure ClearedSoFar (n : Nat) (m : DistState) : Prop where
  globals : ∀ q : Addr, q.space = .global 0 → m.cell q = (k22WMemTk input).cell q
  zero : ∀ i < 256, ∀ j < 8, (2 * i + j / 4) % 256 < n → m.cell (rankCells i j) = .of .int 0

private theorem ClearedSoFar.extend {n : Nat} {m y : DistState}
    (h : ClearedSoFar n m) (step : Cleared n m y) : ClearedSoFar (n + 1) y := by
  refine ⟨fun q hq => (step.globalCells q hq).trans (h.globals q hq), ?_⟩
  intro i hi j hj hown
  rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hown) with lt | eq
  · exact step.preserve _ _ (h.zero i hi j hj lt)
  · exact step.zero i hi j hj eq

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
      Cleared tx m y ∧ ∃ q, k [none] = .ok q ∧
        K22ClearMid droppedRankBarrierCfg k22WClear q ∧ OnePhase tx q y := by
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
  obtain ⟨head, effect⟩ := clear_facts ht hf m (g1 := g1) (g2 := g2) (g3 := g3)
    ⟨h1, hg1, by rw [k22RankHead_eq]; exact h2, hg2, by
      rw [k22RankArm_take2 _ _ ⟨rfl⟩]; exact h3, hn3', hk⟩
  refine ⟨g3.memory, k, ?_, ?_, effect, ?_⟩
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
    obtain ⟨q1, q2, q3, q4, q5, q6, q7, q8⟩ :=
      syncThreads_round_mid (m := 0) ag rfl hs hn3' hk cut eq
    have fx := syncThreads_round_mid_fixed (m := 0) ag rfl hs hn3' hk cut eq
    exact ⟨q, eq, ⟨q1, q2, q3, q7, q4, q5, q6⟩, g3, head, q8, fx, fun _ _ _ _ => rfl⟩

private noncomputable abbrev rankLaunch (env : Launch Unit) := launch env (k22WMemTk input) droppedRankBarrierCfg

private def AtClear (y : Config (Except String Cursor)) (i : Nat) : Prop :=
  ∃ k, y.pc (atRank i) = some (.waiting (arrive i) [] k) ∧
    ∃ q, k [none] = .ok q ∧ K22ClearMid droppedRankBarrierCfg k22WClear q ∧ OnePhase i q y.mem

private theorem clear_step (env : Launch Unit) (hc : LoweredAllocs droppedRankBarrierCfg)
    {tx : Nat} (ht : tx < 256) {x : Config (Except String Cursor)}
    (pc : x.pc (atRank tx) = ((rankLaunch env).initial (k22WMemTk input)).pc (atRank tx))
    (trace : x.trace = []) :
    ∃ y, step (rankLaunch env) x (.agent (atRank tx)) y ∧ y.trace = [] ∧
      y.pending = x.pending ∧ Cleared tx x.mem y.mem ∧ AtClear y tx := by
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
  obtain ⟨mem, k, ok, hk, effect, mid⟩ := run_clear ht hf x.mem
  refine ⟨_, .segment (mem := mem) (pc.trans hp) rfl ?_ ?_ ?_, ?_, rfl, effect, k, ?_, mid⟩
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
    ∃ cs y, Run l x cs y ∧ y.trace = [] ∧ y.pending = [] ∧ ClearedSoFar n y.mem ∧
      (∀ i < n, AtClear y i) ∧
      ∀ i ≥ n, y.pc (atRank i) = x.pc (atRank i) := by
  intro l x
  induction n with
  | zero => exact ⟨[], x, .nil _, rfl, rfl, ⟨fun _ _ => rfl, fun _ _ _ _ h => by omega⟩,
      fun _ h => by omega, fun _ _ => rfl⟩
  | succ n ih =>
    obtain ⟨cs, y, run, trace, pending, state, seen, later⟩ := ih (by omega)
    obtain ⟨z, step, trace', pend, effect, here⟩ := clear_step env hc (tx := n) bound (later n le_rfl) trace
    refine ⟨_, z, run_append' run (.cons step (.nil _)), trace', pend.trans pending, state.extend effect, ?_, ?_⟩
    · intro i hi
      by_cases heq : i = n
      · subst i; exact here
      unfold AtClear
      rw [step_pc_frame step _ (atRank_ne heq)]
      obtain ⟨k, pc, q, ok, mid, g, hg, names, fixed, kept⟩ := seen i (by omega)
      exact ⟨k, pc, q, ok, mid, g, hg, names, fixed, fun n hn p hp =>
        (effect.other i (by omega) n hn p hp).trans (kept n hn p hp)⟩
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
  ∃ q, s.pc (atRank i) = some (.ready (.ok q)) ∧ K22ClearMid droppedRankBarrierCfg k22WClear q ∧ OnePhase i q s.mem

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
      ∃ p2, k2 [none] = .ok p2 ∧ Resumed p2 ∧ TwoPhases t p2 s.mem := by
  obtain ⟨p1, hpc, ⟨hc, hpd, htm, hsP, hrP, hn, hk⟩, g, hg, names, fixed, kept⟩ := hmid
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
  · obtain ⟨p2, hp2, ht2, hpd2, htm2, -, hsg2, hpnames⟩ := hres2 [none]
    have fx := Cursor.cut_mid_fixed (layout := (k22WArgsT 8 t).signalRegion)
      (ctx := (k22WArgsT 8 t).worker) hag' htm hrP hn hk s.mem hk2 hp2
    exact ⟨p2, hp2, ⟨ht2, hpd2, htm2, hsg2.trans hsP⟩, g, hg,
      by rw [hpnames, names]; rfl, fx.trans fixed, kept⟩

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
      z.pc (atRank t) = some (.ready (.ok p)) ∧ Resumed p ∧ TwoPhases t p x.mem ∧
      z.mem = x.mem ∧ z.pending = [] ∧ z.trace = x.trace ++ [(atRank t, (ret t).event)] ∧
      ∀ i, i ≠ t → z.pc (atRank i) = x.pc (atRank i) := by
  obtain ⟨k, st, p, hp, hr, info⟩ := mid_step env ht hmid
  let y : Config (Except String Cursor) :=
    { x with history := x.history ++ [.segment (atRank t) ∅ ∅]
             pc := Function.update x.pc (atRank t) (some (.waiting (ret t) [] k)) }
  have trace : y.trace = x.trace := by
    simp [y, Machine.trace, Occurrence.event?]
  have st' := wait_step env (t := t) (s := y) (k2 := k) (by simp [y]) pend (by rwa [trace])
  refine ⟨_, p, .cons st (.cons st' (.nil _)), by simp [hp], hr, info, rfl, pend, ?_, ?_⟩
  · simp [y, Machine.trace, Occurrence.event?]
  · intro i hi
    exact (step_pc_frame st' _ (atRank_ne hi)).trans (step_pc_frame st _ (atRank_ne hi))

/-- UNSIGNED. All threads run the clear and fire its arrival, then threads zero and one
return through the surviving barrier. Both are ready to execute the rank arm's suffix. -/
private theorem rank_prefix (env : Launch Unit) (hc : LoweredAllocs droppedRankBarrierCfg) :
    let l := launch env (k22WMemTk input) droppedRankBarrierCfg
    ∃ cs y, Run l (l.initial (k22WMemTk input)) cs y ∧ ClearedSoFar 256 y.mem ∧
      y.trace = roundBlock (Layout.layoutCta 0 8) 0 256 ++
        [(atRank 0, (ret 0).event), (atRank 1, (ret 1).event)] ∧
      ∀ t < 2, ∃ p, y.pc (layoutThread 0 8 t) = some (.ready (.ok p)) ∧
        Resumed p ∧ TwoPhases t p y.mem := by
  obtain ⟨_, x, clear, tr, pend, state, ready, -⟩ := partial_clear env hc 256 le_rfl
  obtain ⟨_, y, arriveAll, my, py, ty, mid, -⟩ := all_arrive env ready tr pend 256 le_rfl
  have hv : Counter.value (rankLaunch env).initialCount y.trace (k22Phase (Layout.layoutCta 0 8)) =
      256 := by
    rw [ty, ← List.nil_append (roundBlock _ 0 256), value_roundBlock]
    rfl
  obtain ⟨z, p, r0, pc0, h0, info0, mz, pz, tz, other⟩ :=
    release_thread env (t := 0) (by decide) (mid 0 (by decide)) py hv
  have mid1 : Mid z 1 := by
    unfold Mid
    rw [other 1 (by decide), mz]
    exact mid 1 (by decide)
  have hv' : Counter.value (rankLaunch env).initialCount z.trace (k22Phase (Layout.layoutCta 0 8)) =
      256 := by
    rw [tz]
    change Counter.value _ (y.trace ++ roundBlock (Layout.layoutCta 0 8) 1 1) _ = _
    rw [value_roundBlock, hv]
    rfl
  obtain ⟨u, q, r1, pc1, h1, info1, mu, _, tu, other'⟩ := release_thread env (by decide) mid1 pz hv'
  refine ⟨_, u, run_append' (run_append' (run_append' clear arriveAll) r0) r1,
    by rw [mu, mz, my]; exact state, by rw [tu, tz, ty, List.append_assoc]; rfl, ?_⟩
  intro t ht
  interval_cases t
  · exact ⟨p, (other' 0 (by decide)).trans pc0, h0, by rw [mu, mz]; exact info0⟩
  · exact ⟨q, pc1, h1, by rw [mu]; exact info1⟩

/-- UNSIGNED. Both rank consumers are ready after the concrete 256-thread clear.
Every cell of the shared rank-count array is a typed zero, including the rows
that are cleared by threads other than their later producers. -/
theorem rank_clear_prefix (env : Launch Unit) (hc : LoweredAllocs droppedRankBarrierCfg) :
    let l := launch env (k22WMemTk input) droppedRankBarrierCfg
    ∃ cs y, Run l (l.initial (k22WMemTk input)) cs y ∧
      (∀ i < 256, ∀ j < 8, y.mem.cell (k22ShCell 0 8 i j) = .of .int 0) ∧
      ∀ t < 2, ∃ p, y.pc (layoutThread 0 8 t) = some (.ready (.ok p)) ∧
        p.todo = (ranks droppedRankBarrierCfg).drop 3 ∧
        p.pending = none ∧ p.terminal = none ∧ p.signals = [] := by
  obtain ⟨cs, y, run, state, _, pcs⟩ := rank_prefix env hc
  refine ⟨cs, y, run, fun i hi j hj => state.zero i hi j hj (Nat.mod_lt _ (by decide)), ?_⟩
  intro t ht
  obtain ⟨p, pc, hp, -⟩ := pcs t ht
  exact ⟨p, pc, hp⟩

/-! ## Rank reduction and observed outputs -/

private theorem suffix_no_inflight {tr : Trace}
    (hist : tr = roundBlock (Layout.layoutCta 0 8) 0 256 ++
      [(atRank 0, (ret 0).event), (atRank 1, (ret 1).event)]) (q : Addr) :
    ¬ InFlight tr q := by
  rintro ⟨tf, htf, -⟩
  have hz : tr.countP (fun x => x.2 = .initiate tf) = 0 := by
    rw [List.countP_eq_zero]
    intro x hx
    rw [hist] at hx
    rcases List.mem_append.mp hx with h | h
    · obtain ⟨i, _, rfl⟩ := List.mem_map.mp h
      simp [SyncCut.half]
    · simp only [List.mem_cons, List.not_mem_nil, or_false] at h
      rcases h with rfl | rfl <;> simp [SyncCut.half]
  simp [Transfer.pending, hz] at htf

set_option maxRecDepth 8192 in
private theorem suffix_code {p : Cursor} (h : Resumed p) :
    p.code = (ranks droppedRankBarrierCfg).drop 3 ∧ p.rest = [] ∧
      Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.false := by
  obtain ⟨todo, _, _, sig⟩ := h
  have eq : p.todo = (ranks droppedRankBarrierCfg).drop 3 := todo
  have hc : p.code = (ranks droppedRankBarrierCfg).drop 3 := by
    rw [Cursor.code, eq, sig]
    rfl
  refine ⟨hc, ?_, ?_⟩
  · rw [Cursor.rest, eq, sig]
    rfl
  · rw [sig, hc]
    exact site_controls.2.2.1

private theorem suffix_run (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library) {p : Cursor} (resume : Resumed p) {m : DistState} {g : Expr.Frame}
    (ok : (stmtsFx ctx ((ranks droppedRankBarrierCfg).drop 3) lib).run (p.frame m) = .ok g) :
    ((Nested.program ctx layout lib).segment (.ok p)).run m = some g.memory := by
  obtain ⟨hc, hr, hn⟩ := suffix_code resume
  obtain ⟨_, hp, ht, _⟩ := resume
  have hl : p.localPrefix = .ok ((ranks droppedRankBarrierCfg).drop 3) := by
    rw [Cursor.localPrefix, hn, hc]; rfl
  have cut : p.cutAfter ctx layout g = .ok .finish := by simp [Cursor.cutAfter, ht, hr]
  simp only [Cursor.frame] at ok
  simp [Nested.program, Nested.walk, hn, Nested.flat, Walk.fx, Fx.segment,
    Cursor.checkedEffect, Cursor.effect, hl, hp, LocalWord.writeback, Fx.seq, Fx.ok, Fx.cond,
    Cursor.frame, ok, cut, bind, Except.bind, Functor.map, Except.map, Except.toOption]

private theorem suffix_step (env : Launch Unit) {tx : Nat} (ht : tx < 2)
    {x : Config (Except String Cursor)} {p : Cursor} {g : Expr.Frame}
    (hp : x.pc (atRank tx) = some (.ready (.ok p))) (resume : Resumed p)
    (home : Expr.Home (rankLaunch env).symm (atRank tx) p.names)
    (no : ∀ q, ¬ InFlight x.trace q)
    (ok : let c := (k22WArgsT 8 tx).worker
          (stmtsFx c ((ranks droppedRankBarrierCfg).drop 3)
            (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run (p.frame x.mem) = .ok g) :
    ∃ y, step (rankLaunch env) x (.agent (atRank tx)) y ∧ y.mem = g.memory ∧ y.trace = x.trace := by
  have member : k22WThreadsF (k22WArgsT 8 tx).threadAgent = some (k22WArgsT 8 tx) :=
    k22WThreadsS_self rfl (by decide) (by omega)
  have actor : (k22WArgsT 8 tx).threadAgent = atRank tx := k22WArgsT_agent 8 tx
  have worker := (ScaleArgs.worker_agent (k22WArgsT 8 tx)).trans actor
  have code := (genLaunchC_program_nested (env := k22WEnv env) (σ := k22WMemTk input)
    (vals := k22WVals) (cfg := droppedRankBarrierCfg) (clearCfg := k22WClear) member
    (p := p) (.inr (suffix_code resume).2.2)).1
  rw [actor] at code
  rw [← worker] at home
  refine ⟨_, .segment (mem := g.memory) hp rfl ?_ ?_ ?_, rfl, ?_⟩
  · unfold rankLaunch launch
    rw [code]
    exact worker
  · intro q hq
    refine ⟨?_, no q⟩
    unfold rankLaunch launch at hq
    rw [← actor, genLaunchC_program member] at hq
    rw [← worker]
    exact Unroll.program_segment_home
      (threadLibraryAt_contractsHome _ _ _ _ _ _) (k22Worker_allocsScoped _) _ _ home _ q hq
  · unfold rankLaunch launch
    rw [code]
    exact suffix_run _ _ _ resume ok
  · simp [Machine.trace, Occurrence.event?]

open private intBound from VeriTile.TileLang.Exec.Stmt in
set_option maxRecDepth 8192 in
private theorem rank_reduce_run (ctx : Worker)
    (hctx : ctx.allocs = k22Allocs) (htid : ctx.tid.isSome = Bool.true) {f : Expr.Frame}
    {tx N : Nat} {bv ev : Int} {rsh rb rout : Expr.Region}
    (hltx : f.names.lookup `tx = some (.integer tx))
    (hth : f.names.lookup `threads = some (.integer 256)) (hfi : f.fixed.contains `i = Bool.false)
    (hsh : f.names.lookup `tokens_per_rank_per_thread = some (.region rsh))
    (hshax : rsh.axes = Expr.denseAxes [256, 8]) (hshd : rsh.dtype = .int)
    (hsh64 : rsh.int64 = Bool.false)
    (hshs : ∀ i, rowCell8 rsh i tx ∉ regionSet (k22Var ctx `sum))
    (hout : f.names.lookup `num_tokens_per_rank = some (.region rout))
    (hoax : rout.axes = Expr.denseAxes [N])
    (hlb : f.names.lookup `rank_begin_idx = some (.region rb))
    (hrbs : ∀ p ∈ regionSet rb, p ∉ regionSet (k22Var ctx `sum))
    (hvb : Expr.eval f (sc `rank_begin_idx) = .ok (.integer bv))
    (hve : Expr.eval f (sc `rank_end_idx) = .ok (.integer ev))
    (hbt : -2^31 ≤ bv + tx ∧ bv + tx < 2^31) (hbv0 : 0 ≤ bv) (hevN : ev ≤ N)
    (hG : bv + tx < ev) (htx8 : tx < 8) (hod : rout.dtype = .int)
    (ho64 : rout.int64 = Bool.false) (v : Nat → Int)
    (hcv : ∀ i < 256, f.memory.cell (rowCell8 rsh i tx) = .of .int (v i) ∧
      -2^31 ≤ v i ∧ v i < 2^31)
    (hsum : ∀ i ≤ 256, -2^31 ≤ ((List.range i).map v).sum ∧ ((List.range i).map v).sum < 2^31) :
    ∃ g, (stmtsFx ctx ((ranks k22WCfg).drop 9)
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
  have hgv : Expr.eval f rankRedGuard = .ok (.boolean (decide (bv + tx < ev))) :=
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
  have hplan : loopPlan f2 ⟨.serial, [⟨`i, .integer 0, .ident `threads, .integer 1⟩], [rankRedAdd]⟩ =
      .ok ((List.range 256).map fun (k : Nat) => [(`i, Expr.Scalar.integer ((0 : Int) + k))]) := by
    unfold loopPlan
    rw [serialPlan_unit _ _ _ _ _ _ _ hif hz hTb h1b [rankRedAdd]]
    have key : ∀ l : List Nat, List.flatMap (fun (a : Nat) => [((a : Nat) : Int)]) l =
        List.map (fun (a : Nat) => ((a : Nat) : Int)) l := fun l => by induction l <;> simp_all
    simp [key]
  have hrun3 := stmtFx_loop_run ctx lib (args := [.pos (.ident `threads)]) (bs := [`i])
    (it := `T.serial) (code := [rankRedAdd])
    (l := ⟨.serial, [⟨`i, .integer 0, .ident `threads, .integer 1⟩], [rankRedAdd]⟩) rfl f2
  rw [hplan] at hrun3
  set gI : Nat → List (Name × Expr.Scalar) :=
    fun (k : Nat) => [(`i, Expr.Scalar.integer ((0 : Int) + k))] with hgI
  set kI : List (Name × Expr.Scalar) → Fx := fun b => Fx.scope b (stmtsFx ctx [rankRedAdd] lib)
    with hkI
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
    have hshF : F'.names.lookup `tokens_per_rank_per_thread = some (.region rsh) := by
      rw [hFn _ (by decide), hl2 _ (by decide)]; exact hsh
    have hiF : Expr.eval F' (.ident `i) = .ok (.integer (m : Nat)) := by
      apply eval_ident; show ((`i, _) :: f2.names).lookup `i = _; simp [List.lookup]
    have htxF : Expr.eval F' (.ident `tx) = .ok (.integer tx) := by
      apply eval_ident; rw [hFn _ (by decide), hl2 _ (by decide)]; exact hltx
    have hsF : F'.names.lookup `sum = some (.region (k22Var ctx `sum)) := by
      rw [hFn _ (by decide)]; exact hs2
    have hsS' : Expr.eval F' (sc `sum) = .ok (.integer (S m)) := by
      rw [eval_sc_congr (f := expFrame f2 σ []) (hFn _ (by decide)) rfl rfl]; exact hsS
    have hcF : F'.memory.cell { rsh.base with offset := rsh.base.offset + m * 8 + tx } =
        .of .int (v m) := (hσ _ (hshs m)).trans (hcv m hm).1
    have hxF := eval_index2 hshF hshax hshd hsh64 hiF htxF hm htx8 hcF (hcv m hm).2
    have hSm : S (m + 1) = S m + v m := by
      simp only [hSdef, List.range_succ, List.map_append, List.sum_append, List.map_cons,
        List.map_nil, List.sum_cons, List.sum_nil, add_zero]
    obtain ⟨g, hg, hgn, hgf, hgs⟩ := step_add_sc_ok hsF rfl rfl rfl hsS' hxF
      (by rw [← hSm]; exact hsum (m + 1) (by omega))
    have hg' : (stmtFx ctx rankRedAdd lib).run F' = .ok g := by
      simpa only [rankRedAdd, stmtFx, stepFx] using hg
    refine ⟨expFrame f2 g.memory [], ?_, g.memory, rfl, ?_, fun p hp => ?_⟩
    · show (Fx.scope (gI m) (stmtsFx ctx [rankRedAdd] lib)).run (expFrame f2 σ []) = _
      rw [scope_expFrame]
      simp only [stmtsFx, Fx.seq, Fx.ok]
      rw [show (stmtFx ctx rankRedAdd lib).run (expFrame f2 σ (gI m ++ [])) = .ok g from hg']
      rfl
    · rw [hSm, ← hgs]
      refine eval_sc_congr ?_ rfl hgf.symm
      show f2.names.lookup `sum = g.names.lookup `sum
      rw [hgn, hsF, hs2]
    · refine ((stepFx_sound ctx rankRedAdd).frame F' g hg p fun h => hp ?_).trans (hσ p hp)
      exact hloc hsF (by simpa only [rankRedAdd, stepFx, Expr.stepWrites] using h)
  have hI0 : I 0 f2 := ⟨f2.memory, rfl, by simpa [hSdef] using hsum2, hfr2⟩
  obtain ⟨f3, e3, σ3, rfl, hs3, hσ3⟩ := Fx.iter_range'_ok gI kI I 256
    (fun m F hm hF => hk m F hm hF) 256 0 f2 (by omega) hI0
  have h3 : (stmtFx ctx rankRedLoop lib).run f2 = .ok (expFrame f2 σ3 []) := by
    show (stmtFx ctx (.loop [`i] `T.serial [.pos (.ident `threads)] [rankRedAdd]) lib).run f2 = _
    rw [hrun3]
    simp only [bind, Except.bind]
    rw [List.range_eq_range']
    exact e3
  have hl3 : ∀ n, (n == `sum) = Bool.false →
      (expFrame f2 σ3 []).names.lookup n = f.names.lookup n := fun n h => hl2 n h
  have heb3 : Expr.eval (expFrame f2 σ3 []) (sc `rank_begin_idx) = .ok (.integer bv) := by
    rw [eval_sc_stable hlb hrbs (hl3 _ (by decide))
      (by show f2.floats = _; rw [hfl2, hfl1]) hσ3]
    exact hvb
  have hix : Expr.eval (expFrame f2 σ3 []) (.binary .add (sc `rank_begin_idx) (.ident `tx)) =
      .ok (.integer (((bv + tx).toNat : Nat) : Int)) := by
    rw [Int.toNat_of_nonneg (by omega)]
    exact eval_add_int heb3 (eval_ident ((hl3 _ (by decide)).trans hltx)) hbt
  obtain ⟨g, e, mem, names⟩ := store1 ((hl3 _ (by decide)).trans hout) hoax hod ho64 hix
    (by omega) hs3 (hsum 256 le_rfl)
  have h4 : (stmtFx ctx rankRedStore lib).run (expFrame f2 σ3 []) = .ok g := by
    simpa only [rankRedStore, stmtFx, stepFx] using e
  refine ⟨g, ?_, ?_, fun n h => by rw [names]; exact hl3 n h, fun p hp hq => ?_⟩
  · have arm : (ranks k22WCfg).drop 9 =
        [.branch rankRedGuard [redAlloc, redInit, rankRedLoop, rankRedStore] []] := by rfl
    rw [arm]
    simp only [stmtsFx, Fx.seq, stmtFx_branch_run ctx lib hgv, decide_eq_true hG, if_true,
      e1', h2, h3, h4, Fx.ok, bind, Except.bind]
  · rw [mem, DistState.cell_putCell]
  · rw [mem, DistState.cell_putCell_ne _ hq]
    exact hσ3 p hp

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1500000 in
private theorem rank_join_run (L : LayoutParams)
    (rank : Rank) (bx tx : Nat) (c : Worker) {g0 t0 : Nat} (hag : c.agent = .thread c.cta g0 t0)
    (hctx : c.allocs = k22Allocs) (ha : AllocsScoped c) (htid : c.tid.isSome = Bool.true)
    (hk8 : c.consts.lookup `ranks_per_sm = some (.integer 8))
    (hst : c.storage `is_in_rank ≠ c.storage `expert_idx ∧ c.storage `is_in_rank ≠ c.storage `rank_idx)
    (hsb : ∀ n ∈ k22TokNames, c.storage `expert_begin ≠ c.storage n)
    (hse : ∀ n ∈ k22TokNames, c.storage `expert_end ≠ c.storage n)
    (hbe : c.storage `expert_begin ≠ c.storage `expert_end)
    (h256 : L.threads = 256) (htx : tx < 256) (h8 : L.ranksPerSM ≤ 8)
    (hNT : L.numTokens < 2^31) {f : Expr.Frame}
    (hf : K22SegInv L rank bx tx (k22TokLoopW L rank bx tx c.storage) f)
    (hX : K22SegExtra L rank bx tx c.storage f)
    (hdt : ∀ r, f.names.lookup `is_token_in_rank = some (.region r) → r.dtype = .bool)
    (hsd : ∀ r, f.names.lookup `tokens_per_rank_per_thread = some (.region r) →
      r.dtype = .int ∧ r.int64 = Bool.false)
    (hz : ∀ col < L.rankCount bx, f.memory.cell (k22ShCell rank bx tx col) = .of .int 0)
    (hfreeH : ∀ m ∈ rankHeadScalars, f.names.lookup m = none)
    (hcol : tx < L.rankCount bx) (hbt : L.rankBegin bx + tx < 2^31)
    (hend : L.rankBegin bx + L.rankCount bx ≤ L.numRanks)
    {rout : Expr.Region} (hout : f.names.lookup `num_tokens_per_rank = some (.region rout))
    (hob : rout.base = ⟨.global rank, "num_tokens_per_rank", 0⟩)
    (hoax : rout.axes = Expr.denseAxes [L.numRanks]) (hod : rout.dtype = .int)
    (ho64 : rout.int64 = Bool.false)
    (hrbs : ∀ rb, f.names.lookup `rank_begin_idx = some (.region rb) →
      ∀ p ∈ regionSet rb, p ∉ regionSet (k22Var c `sum))
    (v : Nat → Int) (own : v tx = (L.threadRankCount bx tx tx : Int))
    (others : ∀ i < 256, i ≠ tx → f.memory.cell (k22ShCell rank bx i tx) = .of .int (v i))
    (hval : ∀ i < 256, -2^31 ≤ v i ∧ v i < 2^31)
    (hsum : ∀ i ≤ 256, -2^31 ≤ ((List.range i).map v).sum ∧ ((List.range i).map v).sum < 2^31) :
    ∃ g, (stmtsFx c ((ranks droppedRankBarrierCfg).drop 3)
      (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run f = .ok g ∧
      g.memory.cell (inCell rout (L.rankBegin bx + tx)) = .of .int (((List.range 256).map v).sum) ∧
      (∀ j < L.rankCount bx, g.memory.cell (k22ShCell rank bx tx j) =
        .of .int (L.threadRankCount bx tx j)) ∧
      (∀ n, (n == `sum) = Bool.false → (n == `expert_end) = Bool.false →
        (n == `expert_begin) = Bool.false → g.names.lookup n = f.names.lookup n) ∧
      ∀ p, p ∉ k22TokLoopW L rank bx tx c.storage → p ∉ regionSet (k22Var c `sum) →
        p ≠ inCell rout (L.rankBegin bx + tx) → g.memory.cell p = f.memory.cell p := by
  have clear : RankClearBarrier k22WClear := ⟨rfl⟩
  obtain ⟨mid, run, names, _, _⟩ := genK22_rankSeg_run k22WCfg k22WClear clear rfl L rank bx tx
    c hag hctx ha htid hk8 hst hsb hse hbe h256 htx h8 hNT hf hX hdt hsd hz
  have counts := genK22C_rankSeg_counts k22WCfg k22WClear clear rfl L rank bx tx c hag hctx ha
    hk8 hst hsb hse hbe h256 htx h8 hNT hf hX hfreeH hsd
    (fun j hj => by rw [k22ShCell_eq]; exact hz j hj) run
  simp only [k22ShCell_eq] at counts
  obtain ⟨⟨⟨base, _, hfi, _, _, hth⟩, _⟩, frame⟩ :=
    (genK22C_rankSeg_framed k22WCfg k22WClear clear rfl L rank bx tx c hctx ha h256 htx h8 f hf).2.2 mid run
  obtain ⟨rsh, hsh, hshb, hshax⟩ := base.sh
  obtain ⟨rb, hlb, _, hvb⟩ := base.rb
  obtain ⟨_, _, _, hve⟩ := base.re
  have prev : ∀ n, (n == `expert_end) = Bool.false → (n == `expert_begin) = Bool.false →
      mid.names.lookup n = f.names.lookup n := by
    intro n ha' hb'
    rw [names, lookup_cons_ne ha', lookup_cons_ne hb']
  obtain ⟨hd, h64⟩ := hsd rsh ((prev _ (by decide) (by decide)).symm.trans hsh)
  have hshs : ∀ i, rowCell8 rsh i tx ∉ regionSet (k22Var c `sum) := fun i hq => by
    obtain ⟨cta, t, hsp⟩ := k22Var_local c _ hq
    simp [rowCell8, hshb] at hsp
  have hc8 := (L.rankCount_le_ranksPerSM bx).trans h8
  have col : ∀ i < 256, mid.memory.cell (rowCell8 rsh i tx) = .of .int (v i) ∧
      -2^31 ≤ v i ∧ v i < 2^31 := by
    intro i hi
    refine ⟨?_, hval i hi⟩
    rw [rowCell8_shRank hshb L, k22ShCell_eq]
    by_cases eq : i = tx
    · rw [eq, own, counts tx hcol]
    refine (frame _ ?_).trans (others i hi eq)
    rintro ((h | ⟨t, _, j, _, he⟩) | ⟨j, hj, he⟩)
    · exact k22ShCell_notLocalW _ _ _ _ _ h
    · rw [k22φ_tok] at he
      exact k22ShCell_ne_global he
    · rw [k22ShCell_eq] at he
      simp [k22ShCell] at he
      omega
  obtain ⟨g, tail, out, ng, fg⟩ := rank_reduce_run c hctx htid base.tx hth hfi hsh hshax hd h64
    hshs ((prev _ (by decide) (by decide)).trans hout) hoax hlb
    (hrbs rb ((prev _ (by decide) (by decide)).symm.trans hlb))
    hvb hve ⟨by omega, by omega⟩ (by omega) (by omega) (by omega) (by omega) hod ho64 v col hsum
  have idx : ((L.rankBegin bx : Int) + tx).toNat = L.rankBegin bx + tx := by omega
  rw [idx] at out fg
  refine ⟨g, ?_, out, ?_, fun n hs he hb => (ng n hs).trans (prev n he hb), ?_⟩
  · have split : (ranks droppedRankBarrierCfg).drop 3 =
        rankSeg k22WCfg k22WClear ++ (ranks k22WCfg).drop 9 := by rfl
    rw [split, stmtsFx_append_run, run]
    exact tail
  · intro j hj
    refine (fg _ ?_ ?_).trans (counts j hj)
    · intro h
      obtain ⟨cta, t, hs⟩ := k22Var_local c _ h
      cases hs
    · simp [inCell, hob, k22ShCell]
  · exact fun p hp hs hq => (fg p hs hq).trans (frame p hp)

private def rankOut : Expr.Region :=
  ⟨Layout.numTokensPerRankAddr 0 0, Expr.denseAxes [8], .int, Bool.false⟩

private def TopHeld (m : DistState) : Prop :=
  ∀ o, m.cell ⟨.global 0, "topk_idx", o⟩ = (k22WMemTk input).cell ⟨.global 0, "topk_idx", o⟩

private theorem suffix_inputs {tx : Nat} {p : Cursor} {m : DistState}
    (saved : TwoPhases tx p m) (top : TopHeld m) :
    let f := p.frame m
    K22SegInv (k22WL input) 0 8 tx (rankSet tx) f ∧
    K22SegExtra (k22WL input) 0 8 tx (rankW tx).storage f ∧
    (∀ r, f.names.lookup `is_token_in_rank = some (.region r) → r.dtype = .bool) ∧
    (∀ r, f.names.lookup `tokens_per_rank_per_thread = some (.region r) →
      r.dtype = .int ∧ r.int64 = Bool.false) ∧
    (∀ n ∈ rankHeadScalars, f.names.lookup n = none) ∧
    f.names.lookup `num_tokens_per_rank = some (.region rankOut) ∧
    (∀ rb, f.names.lookup `rank_begin_idx = some (.region rb) →
      ∀ q ∈ regionSet rb, q ∉ regionSet (k22Var (rankW tx) `sum)) := by
  intro f
  obtain ⟨g, state, names, fixed, kept⟩ := saved
  have hn : f.names = (SyncCut.phaseName, .integer 2) :: (SyncCut.phaseName, .integer 1) ::
      rankNames tx := by show p.names = _; rw [names, state.names]
  have eq : ∀ n ∈ [`rank_begin_idx, `rank_end_idx], Expr.eval f (sc n) = Expr.eval g (sc n) := by
    intro n h
    have hl : g.names.lookup n = some (.region (k22Var (rankW tx) n)) := by
      rw [state.names]
      simp only [List.mem_cons, List.not_mem_nil, or_false] at h
      rcases h with rfl | rfl <;> rfl
    have hfl := eval_sc_floats hl rfl rfl f.floats
    refine Eq.trans ?_ hfl
    refine eval_sc_cell0 (r := k22Var (rankW tx) n) hl rfl ?_ rfl ?_
    · change p.names.lookup n = g.names.lookup n
      rw [names]
      simp only [List.mem_cons, List.not_mem_nil, or_false] at h
      rcases h with rfl | rfl <;> rfl
    · exact kept n h _ ⟨rfl, rfl⟩
  have none : ∀ n ∈ k22TokNames ++ rankHeadScalars, f.names.lookup n = Option.none := by
    intro n h
    rw [hn]
    simp only [List.mem_append, k22TokNames, rankHeadScalars, List.mem_cons, List.not_mem_nil,
      or_false] at h
    rcases h with (rfl | rfl | rfl) | (rfl | rfl) <;> rfl
  have tk : K22TopkInput (k22WL input) 0 f := by
    apply K22TopkInput.of_parts
    · unfold K22TopkNames
      rw [hn]
      exact ⟨⟨⟨⟨.global 0, "topk_idx", 0⟩, Expr.denseAxes [64, 8], .int, Bool.true⟩,
        rfl, rfl, rfl, rfl, rfl⟩, rfl⟩
    · exact ⟨fun t j => (top _).trans (inputs.2.1 t j), inputs.2.2⟩
  refine ⟨k22SegInv_resumeL state.inv names fixed (eq _ (by simp)) (eq _ (by simp)),
    ⟨tk, by rw [hn]; rfl, by decide, by decide, ?_⟩, ?_, ?_,
    fun n h => none n (List.mem_append_right _ h), by rw [hn]; rfl, ?_⟩
  · intro n h r hm
    exact absurd (none n (List.mem_append_left _ h)) (lookup_ne_none_of_mem hm)
  · intro r hr
    have h : f.names.lookup `is_token_in_rank = some (.region
        ⟨⟨.global 0, "is_token_in_rank", 0⟩, Expr.denseAxes [64, 8], .bool, Bool.false⟩) := by
      rw [hn]; rfl
    rw [h] at hr
    cases hr; rfl
  · intro r hr
    have h : f.names.lookup `tokens_per_rank_per_thread = some (.region
        (k22View (rankW tx).storage (rankW tx).cta (rankW tx).tid rankShAlloc [256, 8])) := by
      rw [hn]; rfl
    rw [h] at hr
    cases hr; exact ⟨rfl, rfl⟩
  · intro rb hr q hq hs
    have h : f.names.lookup `rank_begin_idx = some (.region (k22Var (rankW tx) `rank_begin_idx)) := by
      rw [hn]; rfl
    rw [h] at hr
    cases hr
    exact k22_storage_rankBegin_sum (k22WArgsT 8 tx)
      (congrArg (fun n : VeriTile.Triton.RegionName => n.name) (hq.2.symm.trans hs.2))

private theorem suffix_home (env : Launch Unit) {tx : Nat} {p : Cursor} {m : DistState}
    (ht : tx < 2) (saved : TwoPhases tx p m) :
    Expr.Home (rankLaunch env).symm (atRank tx) p.names := by
  obtain ⟨g, state, names, -⟩ := saved
  apply Expr.home_of_homeB
  rw [names, state.names]
  interval_cases tx <;> rfl
set_option maxRecDepth 8192 in
private theorem rank_contribution {tx : Nat} (ht : tx < 2) :
    ∀ j < 2, (k22WL input).threadRankCount 8 tx j = 1 := by
  intro j hj
  interval_cases tx <;> interval_cases j <;> decide +kernel

private theorem writer_frame {m m' : DistState}
    (frame : ∀ p, p ∉ k22TokLoopW (k22WL input) 0 8 1 (k22WArgsT 8 1).worker.storage →
      p ∉ regionSet (k22Var (k22WArgsT 8 1).worker `sum) →
      p ≠ Layout.numTokensPerRankAddr 0 1 → m'.cell p = m.cell p) :
    (∀ q : Addr, q.space = .global 0 → q.region = "topk_idx" → m'.cell q = m.cell q) ∧
    m'.cell (Layout.numTokensPerRankAddr 0 0) = m.cell (Layout.numTokensPerRankAddr 0 0) ∧
    (∀ i < 256, i ≠ 1 → ∀ j < 8, m'.cell (k22ShCell 0 8 i j) = m.cell (k22ShCell 0 8 i j)) ∧
    (∀ n ∈ [`rank_begin_idx, `rank_end_idx], ∀ q ∈ regionSet (k22Var (k22WArgsT 8 0).worker n),
      m'.cell q = m.cell q) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · rintro ⟨s, r, i⟩ hs hr
    change s = _ at hs
    change r = _ at hr
    subst s r
    refine frame _ (k22_topk_notTokLoopW _ _ _ _ _ _) ?_ ?_
    · intro h
      obtain ⟨_, _, he⟩ := k22Var_local _ _ h
      cases he
    · intro he
      exact (by decide : ("topk_idx" : VeriTile.Triton.RegionName) ≠ "num_tokens_per_rank")
        (congrArg Addr.region he)
  · refine frame _ ?_ ?_ (by decide)
    · rintro ((⟨⟨_, _, he⟩, -⟩ | ⟨t, _, j, _, he⟩) | ⟨j, _, he⟩)
      · cases he
      · rw [k22φ_tok] at he
        exact (by decide : ("num_tokens_per_rank" : VeriTile.Triton.RegionName) ≠ "is_token_in_rank")
          (congrArg Addr.region he)
      · rw [k22ShCell_eq] at he
        exact k22ShCell_ne_global he.symm
    · intro h
      obtain ⟨_, _, he⟩ := k22Var_local _ _ h
      cases he
  · intro i _ hi j hj
    refine frame _ ?_ ?_ k22ShCell_ne_global
    · rintro ((h | ⟨t, _, k, _, he⟩) | ⟨k, hk, he⟩)
      · exact k22ShCell_notLocalW _ _ _ _ _ h
      · rw [k22φ_tok] at he
        exact k22ShCell_ne_global he
      · rw [k22ShCell_eq] at he
        change k < 8 at hk
        simp [k22ShCell] at he
        omega
    · intro h
      obtain ⟨_, _, he⟩ := k22Var_local _ _ h
      cases he
  · intro n hn q hq
    refine frame _ ?_ ?_ ?_
    · refine k22Var_notWL (k22WL input) 0 8 1 (k22WArgsT 8 0).worker ?_ q hq
      intro a ha
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hn ha
      rcases hn with rfl | rfl <;> rcases ha with rfl | rfl | rfl | rfl | rfl <;> decide
    · intro h
      have e := hq.1.symm.trans h.1
      cases e
    · rintro rfl
      obtain ⟨_, _, he⟩ := k22Var_local _ _ hq
      cases he

private theorem observe_rank (env : Launch Unit) {x : Config (Except String Cursor)}
    {tx : Nat} (ht : tx < 2) {p : Cursor}
    (pc : x.pc (atRank tx) = some (.ready (.ok p))) (resume : Resumed p)
    (saved : TwoPhases tx p x.mem) (top : TopHeld x.mem)
    (no : ∀ q, ¬ InFlight x.trace q)
    (zero : ∀ j < 8, x.mem.cell (rankCells tx j) = .of .int 0)
    (a b : Int) (ha : 0 ≤ a ∧ a ≤ 1) (hb : 0 ≤ b ∧ b ≤ 1)
    (own : rows a b tx = 1)
    (other : ∀ i < 256, i ≠ tx → x.mem.cell (rankCells i tx) = .of .int (rows a b i)) :
    ∃ y, step (rankLaunch env) x (.agent (atRank tx)) y ∧ y.trace = x.trace ∧
      y.mem.cell (Layout.numTokensPerRankAddr 0 tx) = .of .int (a + b) ∧
      y.mem.cell (rankCells tx 0) = .of .int 1 ∧
      ∀ q, q ∉ rankSet tx → q ∉ regionSet (k22Var (rankW tx) `sum) →
        q ≠ Layout.numTokensPerRankAddr 0 tx → y.mem.cell q = x.mem.cell q := by
  obtain ⟨inv, extra, dt, sd, free, out, rb⟩ := suffix_inputs saved top
  have ag : (rankW tx).agent = .thread (rankW tx).cta (tx / 32) tx := k22WArgsT_agent 8 tx
  obtain ⟨hsb, hse, hbe⟩ := k22Worker_storage_head (k22WArgsT 8 tx)
  have hv : ∀ i < 256, -2^31 ≤ rows a b i ∧ rows a b i < 2^31 := by
    intro i _
    unfold rows
    split_ifs <;> omega
  have hs : ∀ i ≤ 256, -2^31 ≤ ((List.range i).map (rows a b)).sum ∧
      ((List.range i).map (rows a b)).sum < 2^31 := by
    intro i _
    rw [sums]
    split_ifs <;> omega
  obtain ⟨g, run, value, row, -, frame⟩ := rank_join_run (k22WL input) 0 8 tx (rankW tx) ag
    rfl (k22Worker_allocsScoped _) (k22Worker_tid _) rfl (k22Worker_storage_inRank _)
    hsb hse hbe rfl (by omega) (by decide) (by decide) inv extra dt sd zero free
    (show tx < 8 by omega) (show 0 + tx < 2^31 by omega) (by decide) out rfl rfl rfl rfl rb
    (rows a b) (by rw [rank_contribution ht tx ht]; exact own) other hv hs
  have addr : inCell rankOut ((k22WL input).rankBegin 8 + tx) =
      Layout.numTokensPerRankAddr 0 tx := by
    change inCell rankOut (0 + tx) = _
    simp [inCell, rankOut, Layout.numTokensPerRankAddr]
  rw [addr, sums] at value
  rw [addr] at frame
  have col := row 0 (by decide)
  rw [rank_contribution ht 0 (by decide)] at col
  obtain ⟨y, st, mem, tr⟩ := suffix_step env ht pc resume (suffix_home env ht saved) no run
  refine ⟨y, st, tr, ?_, ?_, ?_⟩ <;> rw [mem]
  · exact value
  · exact col
  · exact frame

/-- UNSIGNED. After every rank row is cleared, thread zero observes only its own
contribution when it runs first. Running thread one immediately before it changes
that output from one to two. -/
theorem rank_runs (env : Launch Unit) (hc : LoweredAllocs droppedRankBarrierCfg) :
    let σ := k22WMemTk input
    let l := launch env σ droppedRankBarrierCfg
    let q := Layout.numTokensPerRankAddr 0 0
    ∃ cs x y w z pa pb,
      Run l (l.initial σ) cs x ∧
      x.pc (layoutThread 0 8 1) = some (.ready pa) ∧
      x.pc (layoutThread 0 8 0) = some (.ready pb) ∧
      step l x (.agent (layoutThread 0 8 1)) y ∧
      step l x (.agent (layoutThread 0 8 0)) w ∧
      step l y (.agent (layoutThread 0 8 0)) z ∧
      y.mem.cell q = x.mem.cell q ∧ w.mem.cell q = .of .int 1 ∧ z.mem.cell q = .of .int 2 := by
  obtain ⟨cs, x, run, state, trace, pcs⟩ := rank_prefix env hc
  have top : TopHeld x.mem := fun _ => state.globals _ rfl
  have zero : ∀ i < 256, ∀ j < 8, x.mem.cell (rankCells i j) = .of .int 0 :=
    fun i hi j hj => state.zero i hi j hj (Nat.mod_lt _ (by decide))
  obtain ⟨p1, pc1, resume1, save1⟩ := pcs 1 (by decide)
  obtain ⟨p0, pc0, resume0, save0⟩ := pcs 0 (by decide)
  obtain ⟨y, A, ty, -, row, frame⟩ := observe_rank env (tx := 1) (by decide) pc1 resume1 save1
    top (suffix_no_inflight trace) (zero 1 (by decide)) 0 1 (by decide) (by decide) rfl
    (by
      intro i hi ne
      rw [zero i hi 1 (by decide)]
      simp [rows, ne])
  obtain ⟨w, B, -, vw, -⟩ := observe_rank env (tx := 0) (by decide) pc0 resume0 save0
    top (suffix_no_inflight trace) (zero 0 (by decide)) 1 0 (by decide) (by decide) rfl
    (by
      intro i hi ne
      rw [zero i hi 0 (by decide)]
      simp [rows, ne])
  obtain ⟨same, keep, other, ranges⟩ := writer_frame frame
  have top' : TopHeld y.mem := fun o => (same _ rfl rfl).trans (top o)
  have save' : TwoPhases 0 p0 y.mem := by
    obtain ⟨g, h, names, fixed, kept⟩ := save0
    exact ⟨g, h, names, fixed, fun n hn q hq => (ranges n hn q hq).trans (kept n hn q hq)⟩
  have pc' := (step_pc_frame A (atRank 0) (atRank_ne (by decide))).trans pc0
  obtain ⟨z, C, -, vz, -⟩ := observe_rank env (tx := 0) (by decide) pc' resume0 save' top'
    (suffix_no_inflight (ty.trans trace)) (fun j hj =>
      (other 0 (by decide) (by decide) j hj).trans (zero 0 (by decide) j hj))
    1 1 (by decide) (by decide) rfl (by
      intro i hi ne
      by_cases hi1 : i = 1
      · subst i; exact row
      exact ((other i hi hi1 0 (by decide)).trans (zero i hi 0 (by decide))).trans (by
        simp [rows, ne, hi1]))
  exact ⟨cs, x, y, w, z, _, _, run, pc1, pc0, A, B, C, keep, vw, vz⟩

/-- UNSIGNED. Deleting only the rank reduction barrier admits a data race even
when all threads first participate in the rank clear. -/
theorem dropped_rank_not_drf (env : Launch Unit) :
    ¬ DRF (launch env (k22WMemTk input) droppedRankBarrierCfg) (k22WMemTk input) := by
  have hc := rankAllocs
  obtain ⟨_, _, _, _, _, _, _, run, pa, pb, A, B, C, keep, vw, vz⟩ := rank_runs env hc
  refine rank_not_drf env hc run pa pb A B C keep ?_
  rw [vz, vw]
  intro he
  have bad := congrArg (fun x : VeriTile.Triton.MemCell => x.readAs .int) he
  simp only [VeriTile.Triton.MemCell.readAs_of_same, Option.some.injEq] at bad
  exact (by decide : (2 : Int) ≠ 1) bad

end VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout.Refute
