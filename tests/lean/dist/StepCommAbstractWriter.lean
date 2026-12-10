/- C1 (#51), first counterexample to the former C1 `step_comm` (restated here as
`FormerStepComm`): an abstract writer.

The client below is copied verbatim from the #51 comment of 2026-12-01 that
refutes the signed statement (`refutes_signed_C1`). Its launch writes cells
through a `CellWrites` port that satisfies all four signed laws but also sets
`numRanks` from a register of another CTA, so the two orders of a register
step and an independent store end in different `DistState`s. The configuration
is reachable: one opening step from an initial configuration.

Appended below the client: `signed_false`, the same witness as the negation of
the signed constant's type, and `canonical_needed`. The repaired candidate
`step_comm_canonical_reachable` (VeriTile/Staging/Dist/StepComm.lean) without
its canonical-writer premise is false, because this witness satisfies its
reachability premise. This file does not use any unproved theorem. -/
import VeriTile.Staging.Dist.JudgmentSpec
import VeriTile.Dist.Roster

namespace CommuteCounter
open VeriTile.Dist VeriTile.Triton
noncomputable section

def ca : Cta := ⟨0,[0]⟩
def cb : Cta := ⟨0,[1]⟩
def a := Agent.cta ca
def b := Agent.cta cb
def p : Addr := ⟨.global 0,"data",0⟩
def markCode : List Stmt := [.assign .nat [] "marked" (.constNat 1)]
def stamp (s : DistState) : Nat := if ((s.context a).regs .nat [] "marked").isSome then 2 else 1
def taggedPut (s : DistState) (q : Addr) (v : MemCell) : DistState :=
  {s.putCell q v with numRanks := stamp s}

def writer : CellWrites where
  put := taggedPut
  read_same := DistState.cell_putCell
  read_other := fun s p q v h => DistState.cell_putCell_ne s h v
  local_frame := by intro s p v a; cases a <;> rfl
  commute := by
    intro s p q u v h
    unfold taggedPut DistState.putCell
    rw [Function.update_comm h]
    rfl

def emission : Emission := ⟨b,.access .store p .plain,.store (.of .nat 7)⟩
def idle (u : Agent) : Segment := ⟨u,some,fun _ => ∅,fun _ => ∅⟩
def seg (u : Agent) := if u = a then Segment.ofStmts (.cta ca) markCode else idle u
def next (u : Agent) (done_ : Bool) : Next Bool :=
  if u = b ∧ done_ = Bool.false then .emitGroup emission [] (fun _ => Bool.true) else .finish

def launch : Launch Bool where
  program u := ⟨fun _ => seg u,fun pc _ => next u pc⟩
  start u := if u = a ∨ u = b then some Bool.false else none
  symm := fun _ => Bool.true
  reach := .global
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fun _ => none
  cells := writer

private theorem idle_sound (u : Agent) : (idle u).FootprintSound := by
  constructor
  · intro s t run; cases run; intro _ _; rfl
  · intro s t run; cases run
    exact ⟨⟨s.view u,(s.setView_view u).symm⟩,fun _ _ _ => rfl⟩
  · intro s t _ same
    refine ⟨rfl,rfl,?_⟩; intro z run; cases run
    exact ⟨t,rfl,fun _ h => h.elim,same⟩

private theorem next_single (u : Agent) (pc : Bool) {h es k}
    (hn : next u pc = .emitGroup h es k) : h.actor = u ∧ es = [] := by
  unfold next at hn
  split at hn
  · rename_i hu; cases hn; exact ⟨hu.1.symm,rfl⟩
  · cases hn

private def Cursors (s : Config Bool) := ∀ u h es k,
  s.pc u = some (.waiting h es k) → h.actor = u ∧ es = []
private def Hist (s : Machine) := ∀ x ∈ s.history, ∀ (u : Agent), x.program? = some u → x.owner = u

private theorem preserve {s t : Config Bool} (move : step launch s ch t)
    (pcs : Cursors s) (hist : Hist s.toMachine) : Cursors t ∧ Hist t.toMachine := by
  cases move with
  | @segment u pc g mem ap code owner acc run =>
    constructor
    · intro v h es k cursor
      by_cases eq : v = u
      · subst v
        simp only [Function.update_self] at cursor
        change (next u pc).cursor = some (.waiting h es k) at cursor
        cases hn : next u pc with
        | finish => simp [hn, Next.cursor] at cursor
        | emitGroup head tail cont =>
          simp [hn, Next.cursor] at cursor
          obtain ⟨rfl,rfl,rfl⟩ := cursor
          exact next_single u pc hn
      · exact pcs v h es k (by simpa [Function.update,eq] using cursor)
    · intro x hx v hv; simp only [List.mem_append,List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact hist x hx v hv
      · exact Option.some.inj hv
  | @fire u h es k final vs atPC owned events =>
    obtain ⟨actor,rfl⟩ := pcs _ _ _ _ atPC
    cases events with
    | cons access free ordered fire rest =>
      cases rest
      constructor
      · intro v head tail cont cursor
        by_cases eq : v = u
        · subst v; simp [Function.update] at cursor
        · exact pcs v head tail cont (by simpa [Function.update,eq] using cursor)
      · intro x hx v hv; simp only [List.mem_append,List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact hist x hx v hv
        · exact actor.trans (Option.some.inj hv)
  | deliver =>
    refine ⟨pcs,?_⟩; intro x hx v hv; simp only [List.mem_append,List.mem_singleton] at hx
    rcases hx with hx | rfl
    · exact hist x hx v hv
    · cases hv

private theorem history {s cs f} (run : Run launch (launch.initial s) cs f) : Hist f.toMachine := by
  have go {u ts v} (hr : Run launch u ts v) : Cursors u → Hist u.toMachine → Hist v.toMachine := by
    induction hr with
    | nil => exact fun _ h => h
    | cons step _ ih => intro pcs hist; exact ih (preserve step pcs hist).1 (preserve step pcs hist).2
  apply go run
  · intro u h es k e; change (launch.start u).map Cursor.ready = some (.waiting h es k) at e
    cases hstart : launch.start u <;> simp [hstart] at e
  · intro _ hx; cases hx

theorem sound : SoundLaunch launch := by
  constructor
  · exact fun _ _ _ _ _ _ => rfl
  · intro u _; change (seg u).FootprintSound
    unfold seg; split
    · exact Segment.ofStmts_footprintSound ca markCode
    · exact idle_sound u
  · intro u c active same
    change (if u = a ∨ u = b then some Bool.false else none).isSome at active
    split at active
    · rename_i h; rcases h with rfl|rfl <;> cases same <;> rfl
    · contradiction
  · intro u pc s h es k e
    obtain ⟨owner,rfl⟩ := next_single u pc e
    refine ⟨Or.inl rfl,?_⟩; intro x hx
    have eq := List.mem_singleton.mp hx
    subst x
    rw [owner]
    cases u <;> simp [Agent.within,Agent.cta?,Agent.rankOf]
  · intro s cs f run x hx y hy u xpr ypr
    rw [history run x hx u xpr,history run y hy u ypr]
    left; cases u <;> simp [Agent.within,Agent.cta?,Agent.rankOf]
  · intro s cs f run x hx y hy c g t hx' hy' u v xpr ypr
    exact (history run x hx u xpr).symm.trans (hx'.trans (hy'.symm.trans (history run y hy v ypr)))
  · refine Launch.BarrierFree.rosters fun x ⟨u, pc, _, _, _, _, e, hx⟩ => ?_
    change next u pc = _ at e
    unfold next at e; split at e
    · cases e; simp only [List.mem_singleton] at hx; subst hx
      exact ⟨fun _ hb => by simp [emission, Event.bump?] at hb, fun _ _ _ _ _ _ => rfl,
        fun _ _ h => by simp [emission] at h⟩
    · cases e
private theorem ab : a ≠ b := by decide
private theorem ba : b ≠ a := ab.symm
private def z : DistState := DistState.single default
private def root := launch.initial z
private def opened : Config Bool :=
  {root with history := [.segment b ∅ ∅],
             pc := Function.update root.pc b (some (.waiting emission [] (fun _ => Bool.true)))}

private theorem openStep : step launch root (.agent b) opened := by
  have bp : root.pc b = some (.ready Bool.false) := by simp [root,Launch.initial,launch]
  simpa [launch,seg,ba,idle,root,opened,next,Next.cursor,Launch.initial] using
    (step.segment (s := root) (l := launch) (pc := Bool.false) bp
      (seg := seg b) rfl (by simp [seg,ba,idle]) (by simp [seg,ba,idle])
      (mem := root.mem) (by simp [seg,ba,idle]))

private def g := Segment.ofStmts (.cta ca) markCode
private def markState (s : DistState) := s.setBlock ca.rank ca.pid
  ((s.block ca.rank ca.pid).setReg "marked" .nat [] ⟨fun _ => 1⟩)
private def marked (s : Config Bool) : Config Bool :=
  {s with mem := markState s.mem, history := s.history ++ [.segment a (g.reads s.mem) (g.writes s.mem)],
          pc := Function.update s.pc a none}
private theorem noFoot (s) : g.reads s = ∅ ∧ g.writes s = ∅ := by
  simp [g,Segment.ofStmts,markCode,stmtsFoot_singleton,stmtFoot,opReads]
private theorem markStep (s : Config Bool) (ready : s.pc a = some (.ready Bool.false)) :
    step launch s (.agent a) (marked s) := by
  have m : g.run s.mem = some (markState s.mem) := by
    simp [g,Segment.ofStmts_run,markCode,markState,stepStmts,stepStmt]
  have move := step.segment (l := launch) ready (seg := g) (by simp [launch,seg,a,g]) rfl
    (by simp [(noFoot s.mem).1,(noFoot s.mem).2]) m
  simpa only [launch,next,ab,false_and,if_false,Next.cursor,marked] using move

private def stored (s : Config Bool) : Config Bool :=
  {s with mem := writer.put s.mem p (.of .nat 7), history := s.history ++ [.issued b emission],
          pc := Function.update s.pc b (some (.ready Bool.true))}
private theorem storeStep (s : Config Bool)
    (ready : s.pc b = some (.waiting emission [] (fun _ => Bool.true)))
    (nonblock : s.trace = []) (pending : s.pending = []) :
    step launch s (.agent b) (stored s) := by
  apply step.fire (s := s) (l := launch) (values := [none]) ready
  · intro x hx; have eq := List.mem_singleton.mp hx; subst x; decide
  · refine .cons ?_ ?_ ?_ (.store ..) (.nil _)
    · intro k q m access
      simp [emission,Event.accesses] at access
      obtain ⟨rfl,rfl,rfl⟩ := access
      decide
    · intro k q m _; simp [nonblock,InFlight,Transfer.pending]
    · rintro (⟨old,member,_⟩ | ⟨_,old,member,_⟩) <;> simp [pending] at member

private theorem aReady : opened.pc a = some (.ready Bool.false) := by
  simp [opened,Function.update,ab,root,Launch.initial,launch]
private theorem bReady : opened.pc b = some (.waiting emission [] (fun _ => Bool.true)) := by
  simp [opened]

theorem original : Run launch opened [.agent a,.agent b] (stored (marked opened)) :=
  .cons (markStep _ aReady) (.cons (storeStep _ (by simp [marked,Function.update,ba,bReady]) rfl rfl) (.nil _))

theorem swapped : Run launch opened [.agent b,.agent a] (marked (stored opened)) :=
  .cons (storeStep _ bReady rfl rfl) (.cons (markStep _ (by simp [stored,Function.update,ab,aReady])) (.nil _))

private def resources (u : Agent) (writes : Set Addr) : Resources := ⟨{u},∅,writes,∅,∅⟩

theorem reserveA : Reserves launch opened (.agent a) (resources a ∅) := by
  simp only [Reserves,aReady]
  exact ⟨rfl, by simpa [launch,seg,g,a,resources] using (noFoot opened.mem).1.le,
    by simpa [launch,seg,g,a,resources] using (noFoot opened.mem).2.le⟩

theorem reserveB : Reserves launch opened (.agent b) (resources b {p}) := by
  simp only [Reserves,bReady]
  refine ⟨rfl,?_⟩
  intro x hx; have eq := List.mem_singleton.mp hx; subst x
  simp [emission,resources,Event.accesses,Event.bump?,AccessKind.reads,AccessKind.writes]
  intros; aesop

theorem separate : Independent (resources a ∅) (resources b {p}) := by
  simp [Independent,resources]
  decide

theorem ranks : (stored (marked opened)).mem.numRanks = 2 ∧ (marked (stored opened)).mem.numRanks = 1 := by
  constructor <;> rfl

private theorem uniqueStep {l : Launch P} {s t u : Config P}
    (m : step l s (.agent who) t) (q : step l s (.agent who) u) : t = u := by
  cases m with
  | @segment _ pc g v atPC defn own acc succ =>
    cases q with
    | @segment _ pc' g' v' atPC' defn' own' acc' succ' =>
      have eq := Option.some.inj (atPC.symm.trans atPC'); cases eq
      subst g g'
      have eq := Option.some.inj (succ.symm.trans succ'); cases eq; rfl
    | fire atPC' => rw [atPC] at atPC'; cases atPC'
  | @fire _ h es k f vs atPC own fire =>
    cases q with
    | segment atPC' => rw [atPC] at atPC'; cases atPC'
    | @fire _ h' es' k' f' vs' atPC' own' fire' =>
      have eq := Option.some.inj (atPC.symm.trans atPC'); cases eq
      obtain ⟨rfl,rfl⟩ := fire.deterministic fire'; rfl

theorem no_swap : ¬ ∃ t, Run launch opened [.agent b,.agent a] t ∧
    t.mem = (stored (marked opened)).mem ∧ t.pc = (stored (marked opened)).pc := by
  rintro ⟨t,run,same,_⟩
  cases run with
  | cons m rest =>
    have eq := uniqueStep m (storeStep _ bReady rfl rfl); cases eq
    cases rest with
    | cons n stop =>
      have eq := uniqueStep n (markStep _ (by simp [stored,Function.update,ab,aReady])); cases eq
      cases stop
      have bad := congrArg DistState.numRanks same
      rw [ranks.1,ranks.2] at bad
      contradiction

/-- The initial prefix is a real step; reachability is already satisfied. -/
theorem refutes_signed_C1 :
    ∃ (l : Launch Bool) (s₀ : DistState) (s f : Config Bool) (i j : Choice) (ri rj : Resources),
      SoundLaunch l ∧ Run l (l.initial s₀) [j] s ∧ Run l s [i,j] f ∧
      Reserves l s i ri ∧ Reserves l s j rj ∧ Independent ri rj ∧
      ¬ ∃ t, Run l s [j,i] t ∧ t.mem = f.mem ∧ t.pc = f.pc :=
  ⟨launch,z,opened,_,.agent a,.agent b,_,_, sound,.cons openStep (.nil _),original,
   reserveA,reserveB,separate,no_swap⟩

#print axioms refutes_signed_C1
#print axioms ranks
#print axioms sound
#print axioms original
#print axioms swapped
#print axioms no_swap

end
end CommuteCounter

namespace CommuteCounter
open VeriTile.Dist

/-- The former C1 statement `VeriTile.Dist.step_comm` (signed 2026-11-25, unsigned in the
bv package of 2026-12-05, deleted by #51 decision D3 (a)), restated verbatim. -/
def FormerStepComm : Prop := ∀ {P : Type} {l : Launch P}, SoundLaunch l →
  ∀ {s final : Config P} {a b : Choice}, Run l s [a,b] final → ∀ (ra rb : Resources),
  Reserves l s a ra → Reserves l s b rb → Independent ra rb →
  ∃ swapped, Run l s [b,a] swapped ∧ swapped.mem = final.mem ∧ swapped.pc = final.pc

/-- The same witness, stated as the negation of the former C1. -/
theorem signed_false : ¬ FormerStepComm :=
  fun h => no_swap (h sound original _ _ reserveA reserveB separate)

/-- Reachability alone does not save C1: dropping the canonical-writer premise from
`step_comm_canonical_reachable` gives a false statement. -/
theorem canonical_needed : ¬ (∀ {P : Type} {l : Launch P}, SoundLaunch l →
    ∀ {σ₀ : DistState} {pre : Schedule} {s final : Config P} {a b : Choice},
    Run l (l.initial σ₀) pre s → Run l s [a,b] final → ∀ (ra rb : Resources),
    Reserves l s a ra → Reserves l s b rb → Independent ra rb →
    ∃ swapped, Run l s [b,a] swapped ∧ swapped.mem = final.mem ∧ swapped.pc = final.pc) :=
  fun h => no_swap (h sound (.cons openStep (.nil _)) original _ _ reserveA reserveB separate)

#print axioms signed_false
#print axioms canonical_needed
end CommuteCounter
