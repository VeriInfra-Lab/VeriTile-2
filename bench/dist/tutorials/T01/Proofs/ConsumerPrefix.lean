import bench.dist.tutorials.T01.Proofs.Execution
namespace VeriTile.Bench.T01.Fixed.ConsumerPrefix
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist Execution
open private prologue_empty from bench.dist.tutorials.T01.Proofs.Execution

set_option maxRecDepth 100000
set_option maxHeartbeats 2500000

private def cfg (r : DL.WaitReading) := launchArgs r 2 1 16
private noncomputable def pc := (body 2 1).start
private noncomputable def before (r : DL.WaitReading) := producerWaitMemory r
private noncomputable def cut (r : DL.WaitReading) :=
  (pc.prepare (cfg r) ((before r).view consumer0)).get (by cases r <;> rfl')
private noncomputable def waitMem (r : DL.WaitReading) :=
  (before r).setView consumer0 (cut r).evaluated.state
private def acquire (r : DL.WaitReading) : Emission := ⟨consumer0,firstWait r 1 0 1,.noValue⟩

private theorem cutRun (r : DL.WaitReading) :
    (Segment.ofStmts consumer0 (cut r).evaluated.code).run (before r) = some (waitMem r) := by
  change (stepStmts _ _).map _ = _
  rw [Cursor.prepare_code_runs (pc := pc) (args := cfg r) (cut := cut r)
    ((Option.some_get _).symm) (show pc.enter ((before r).view consumer0) = some _ by rfl)]
  rfl

private theorem noAccesses (r : DL.WaitReading) :
    ∀ s, stmtsFoot (cut r).evaluated.code s = (∅,∅) := by
  apply prologue_empty
  cases r <;> rfl'

private noncomputable def entrySeg (r : DL.WaitReading) (w : CellWrites) :=
  ((hostLaunch r w).program consumer0).segment pc

private theorem segmentFacts (r : DL.WaitReading) (w : CellWrites) :
    (entrySeg r w).run (before r) = some (waitMem r) ∧
    (entrySeg r w).reads (before r) = ∅ ∧ (entrySeg r w).writes (before r) = ∅ := by
  let prep := pc.prepare (cfg r) ((before r).view consumer0)
  have hp : prep = some (cut r) := (Option.some_get _).symm
  have transfer (b : Body) :
      let prepB := b.start.prepare (cfg r) ((before r).view consumer0)
      let seg := ((hostLaunch r w).program consumer0).segment b.start
      (seg.run (before r) = prepB.bind (fun c => (Segment.ofStmts consumer0 c.evaluated.code).run (before r))) ∧
      (seg.reads (before r) = match (generalizing := false) prepB, some (before r) with
         | some c, some start => (Segment.ofStmts consumer0 c.evaluated.code).reads start
         | _, _ => ∅) ∧
      (seg.writes (before r) = match (generalizing := false) prepB, some (before r) with
         | some c, some start => (Segment.ofStmts consumer0 c.evaluated.code).writes start
         | _, _ => ∅) := by exact ⟨rfl,rfl,rfl⟩
  have eqn := transfer (body 2 1)
  change _ = prep.bind _ ∧ (_ = match (generalizing := false) prep, some (before r) with
    | some c, some start => _ | _, _ => ∅) ∧ (_ = match (generalizing := false) prep, some (before r) with
    | some c, some start => _ | _, _ => ∅) at eqn
  rw [hp] at eqn
  refine ⟨eqn.1.trans (cutRun r),eqn.2.1.trans ?_,eqn.2.2.trans ?_⟩ <;>
    ext p <;> simp [Segment.ofStmts,noAccesses]

private noncomputable def emitted (r : DL.WaitReading) := (cut r).next.get (by cases r <;> rfl')
private noncomputable def resume (r : DL.WaitReading) := (emitted r).2.resume (emitted r).1

private theorem nextAt (r : DL.WaitReading) (w : CellWrites) :
    ((hostLaunch r w).program consumer0).next pc (before r) = .emitGroup (acquire r) [] (resume r) := by
  let pair := emitted r
  have pe : (cut r).next = some pair := (Option.some_get _).symm
  have he : (pair.1.head.emission consumer0, pair.1.tail.map (·.emission consumer0)) =
      (acquire r, []) := by cases r <;> rfl'
  have bridge (b : Body) : ((hostLaunch r w).program consumer0).next b.start (before r) =
      (match (b.start.prepare (cfg r) ((before r).view consumer0)).bind (·.next) with
       | none => .finish
       | some (g,k) => .emitGroup (g.head.emission consumer0) (g.tail.map (·.emission consumer0)) (k.resume g)) := by rfl'
  change ((hostLaunch r w).program consumer0).next (body 2 1).start (before r) = _
  rw [bridge (body 2 1), show (body 2 1).start.prepare (cfg r) _ = some (cut r) from (Option.some_get _).symm]
  simp only [Option.bind_some,pe,(Prod.mk.inj he).1,(Prod.mk.inj he).2]
  rfl

/-- Schedule PE one's CTA 16 on the machine reached by PE zero's first
wait. Its actual register-only segment parks it at threshold one. All
physical cells and the producer's program counter and registers are framed. -/
theorem consumer_parks (r : DL.WaitReading) (w : CellWrites) :
    let l := hostLaunch r w
    let start := afterProducerWait r w
    ∃ f k, step l start (.agent consumer0) f ∧
      f.pc consumer0 = some (.waiting ⟨consumer0,firstWait r 1 0 1,.noValue⟩ [] k) ∧
      f.history = start.history ++ [.segment consumer0 ∅ ∅] ∧
      (∀ p, f.mem.cell p = start.mem.cell p) ∧
      f.pc producer0 = start.pc producer0 ∧ f.mem.context producer0 = start.mem.context producer0 ∧
      ¬ ∃ m pend v, Fire l f.toMachine ⟨consumer0,firstWait r 1 0 1,.noValue⟩ m pend v := by
  classical
  let l := hostLaunch r w
  let start := afterProducerWait r w
  let seg := entrySeg r w
  obtain ⟨out,reads,writes⟩ := segmentFacts r w
  have atPC : start.pc consumer0 = some (.ready pc) := by
    change Function.update (l.initial hostState).pc producer0 (some (.ready (producerWaitContinue r [some (.of .nat 0)]))) consumer0 = _
    rw [Function.update_of_ne (by decide : consumer0 ≠ producer0)]
    rfl
  have action := step.segment (l := l) (s := start) (a := consumer0) (pc := pc) (seg := seg)
    atPC rfl rfl (by intro p hp; change p ∈ (entrySeg r w).reads (before r) ∪ (entrySeg r w).writes (before r) at hp
                     rw [reads,writes] at hp; exact False.elim (hp.elim id id)) out
  have cells (p : Addr) : (waitMem r).cell p = (before r).cell p := by
    apply (Segment.ofStmts_footprintSound ⟨1,[16]⟩ (cut r).evaluated.code).frame _ _ (cutRun r) p
    simp [Segment.ofStmts,noAccesses]
  refine ⟨_,resume r,action,?_,?_,cells,?_,?_,?_⟩
  · change Function.update start.pc consumer0 (((l.program consumer0).next pc (before r)).cursor) consumer0 = _
    rw [Function.update_self,nextAt r w]; rfl
  · change start.history ++ [Occurrence.segment consumer0 ((entrySeg r w).reads (before r)) ((entrySeg r w).writes (before r))] = _
    rw [reads,writes]
  · change Function.update start.pc consumer0 (((l.program consumer0).next pc (before r)).cursor) producer0 = _
    exact Function.update_of_ne (by decide : producer0 ≠ consumer0) _ _
  · unfold waitMem
    rw [DistState.setView_eq_setSubView]
    exact DistState.context_setSubView_ne _ (by decide : producer0 ≠ consumer0) _
  · obtain ⟨_,_,frame,_⟩ := producer_first_wait_exact r w
    rintro ⟨m,pend,v,fire⟩
    cases fire with
    | wait _ _ _ _ _ old read enabled =>
      change ((waitMem r).cell peerSignal).readAs .nat = some old at read
      rw [cells] at read
      change ((afterProducerWait r w).mem.cell peerSignal).readAs .nat = _ at read
      rw [frame] at read
      have zero : (0 : Nat) = old := Option.some.inj read
      subst old
      cases r <;> simp [waitCmp,Cmp.holds] at enabled

private theorem cannotAdvance {l : Launch P} {f : Config P} {a : Agent} {wait : Emission}
    {k} (pc : f.pc a = some (.waiting wait [] k))
    (no : ¬ ∃ mem pending result, Fire l f.toMachine wait mem pending result) :
    ¬ ∃ g, step l f (.agent a) g := by
  rintro ⟨g,move⟩
  cases move with
  | segment ready _ _ _ _ => rw [pc] at ready; cases ready
  | fire atWait owned events =>
    rw [pc] at atWait
    cases atWait
    cases events with
    | cons _ _ _ fired _ => exact no ⟨_,_,_,fired⟩

/-- The initialized grid reaches the consumer's actual unsatisfied wait
after three scheduler choices. Re-selecting just that consumer is disabled
at this prefix. The first producer's pending continuation and its local
registers are retained, as are all physical source/queue/output cells. -/
theorem three_step_prefix (r : DL.WaitReading) (w : CellWrites) :
    let l := hostLaunch r w
    let p := afterProducerWait r w
    ∃ f k, Run l (l.initial hostState) [.agent producer0,.agent producer0,.agent consumer0] f ∧
      f.pc consumer0 = some (.waiting ⟨consumer0,firstWait r 1 0 1,.noValue⟩ [] k) ∧
      f.history = p.history ++ [.segment consumer0 ∅ ∅] ∧
      (∀ location, f.mem.cell location = hostState.cell location) ∧
      f.pc producer0 = p.pc producer0 ∧ f.mem.context producer0 = p.mem.context producer0 ∧
      ¬ ∃ g, step l f (.agent consumer0) g := by
  obtain ⟨run,_,initialCells,_⟩ := producer_first_wait_exact r w
  obtain ⟨f,k,move,pc,history,frame,producerPC,producerRegs,no⟩ := consumer_parks r w
  refine ⟨f,k,?_,pc,history,fun location => (frame location).trans (initialCells location),
    producerPC,producerRegs,cannotAdvance pc no⟩
  cases run with
  | cons first rest =>
    cases rest with
    | cons second zero =>
      cases zero
      exact .cons first (.cons second (.cons move (.nil _)))

#axiomsClean three_step_prefix
#axiomsClean consumer_parks
end VeriTile.Bench.T01.Fixed.ConsumerPrefix
