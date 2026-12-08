import bench.dist.tutorials.T01.Proofs.SourceExit

namespace VeriTile.Tests.T01SourceExit
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist VeriTile.Bench.T01.Fixed
open SourceProgress Execution ConsumerOutput

set_option maxRecDepth 75000
set_option maxHeartbeats 1500000

/-- One input item per PE, forty launched CTAs, distinct ranks and physical
data. Producer PID 0 owns item zero; PID 1 has a genuinely empty strided loop. -/
private noncomputable def singleItem : DistState :=
  { hostState with context := (DistState.single ((entryState 0).setReg "num_inputs" .int []
        (Tile.scalar (1 : Int)))).context }

private abbrev a := ctaAgent (0,1)
private abbrev b := ctaAgent (0,0)
private noncomputable abbrev l := hostLaunch .eq physicalWriter
private noncomputable abbrev entry := (body 2 0).start
private noncomputable abbrev start := l.initial singleItem
private noncomputable def afterEntry (x : Config Cursor) (agent : Agent) : Config Cursor :=
  let seg := (l.program agent).segment entry
  {x with mem := (seg.run x.mem).getD x.mem,
          pc := Function.update x.pc agent (((l.program agent).next entry x.mem).cursor),
          history := x.history ++ [.segment agent (seg.reads x.mem) (seg.writes x.mem)]}

open private prepareIn enterDist from VeriTile.Staging.Dist.TritonDistProgram
open private prologueStmt prologue_empty from bench.dist.tutorials.T01.Proofs.Execution

private theorem entry_step (x : Config Cursor) (pid : Fin 20) (r : Fin 2) (c : CutResult)
    (q : Agent := ctaAgent (r,pid)) (agent : q = ctaAgent (r,pid) := by rfl)
    (ready : x.pc q = some (.ready entry)) (geometry : x.mem.numRanks = 2)
    (prepared : entry.prepare (launchArgs .eq 2 r pid) (x.mem.view q) = some c)
    (pureCode : c.evaluated.code.all prologueStmt = Bool.true) :
    step l x (.agent q) (afterEntry x q) := by
  subst q
  let args := launchArgs .eq 2 r pid
  let who := ctaAgent (r,pid)
  let seg := (l.program who).segment entry
  have atEntry : prepareIn args entry x.mem = some c := by
    simpa [prepareIn,geometry,args,launchArgs,ctaAgent] using prepared
  have enter : enterDist args entry x.mem = some x.mem := rfl
  have body := Cursor.prepare_code_runs prepared (show entry.enter _ = some _ by rfl)
  let image := x.mem.setView who c.evaluated.state
  have done_ : (Segment.ofStmts who c.evaluated.code).run x.mem = some image := by
    rw [Segment.ofStmts_run_view,body]; rfl
  have runs : seg.run x.mem = some image := by
    change ((agentProgram args).segment entry).run x.mem = _
    simpa only [agentProgram,atEntry,enter,Option.bind_some,bind] using done_
  have empty := prologue_empty _ pureCode
  have accesses : seg.reads x.mem = ∅ ∧ seg.writes x.mem = ∅ := by
    change ((agentProgram args).segment entry).reads x.mem = _ ∧ ((agentProgram args).segment entry).writes x.mem = _
    simp [agentProgram,atEntry,enter,Segment.ofStmts,empty]
  have success : seg.run x.mem = some ((seg.run x.mem).getD x.mem) := by rw [runs]; rfl
  exact step.segment ready rfl rfl
    (fun p hp => by change p ∈ seg.reads x.mem ∪ seg.writes x.mem at hp; simp [accesses] at hp) success

private noncomputable def idleCut :=
  (entry.prepare (launchArgs .eq 2 0 1) (start.mem.view a)).get (by rfl')
private noncomputable abbrev idle := afterEntry start a
private noncomputable def activeCut :=
  (entry.prepare (launchArgs .eq 2 0 0) (start.mem.view b)).get (by rfl')
private noncomputable abbrev parked := afterEntry idle b

/-- On the reduced positive control the first source CTA returns and the
other CTA parks and fires an actual EQ0; its running cursor prevents `Complete`.
The idle CTA's terminal cut and its position are recovered from this same run. -/
theorem return_with_active_peer :
    ∃ (f : Config Cursor) (k : List (Option MemCell) → Cursor), Run l start [.agent a,.agent b,.agent b] f ∧
      SourceExit .eq singleItem (0,1) [.agent a,.agent b,.agent b] f ∧
      f.pc b = some (.ready (k [some (.of .nat 0)])) ∧
      f.trace = [(b,firstWait .eq 1 0 0)] ∧ ¬ Complete f := by
  have hIdlePrep : entry.prepare (launchArgs .eq 2 0 1) (start.mem.view a) = some idleCut :=
    (Option.some_get (x := entry.prepare (launchArgs .eq 2 0 1) (start.mem.view a)) (by rfl')).symm
  have hIdleRun : ((l.program a).segment entry).run start.mem =
      some (start.mem.setView a idleCut.evaluated.state) := by
    have atEntry : prepareIn (launchArgs .eq 2 0 1) entry start.mem = some idleCut := by
      simpa [prepareIn, launchArgs, a, ctaAgent, start] using hIdlePrep
    have enter : enterDist (launchArgs .eq 2 0 1) entry start.mem = some start.mem := rfl
    have bodyRun := Cursor.prepare_code_runs hIdlePrep (show entry.enter _ = some _ by rfl)
    have done_ : (Segment.ofStmts a idleCut.evaluated.code).run start.mem =
        some (start.mem.setView a idleCut.evaluated.state) := by
      rw [Segment.ofStmts_run_view, bodyRun]; rfl
    change ((agentProgram (launchArgs .eq 2 0 1)).segment entry).run start.mem = _
    simpa only [agentProgram, atEntry, enter, Option.bind_some, bind] using done_
  have hIdleMem : idle.mem = start.mem.setView a idleCut.evaluated.state := by
    dsimp only [idle, afterEntry]; rw [hIdleRun]; rfl
  have hIdleCell : ∀ p, idle.mem.cell p = start.mem.cell p := by
    intro p
    have hOfStmts : (Segment.ofStmts a idleCut.evaluated.code).run start.mem = some idle.mem := by
      rw [hIdleMem, Segment.ofStmts_run_view,
        Cursor.prepare_code_runs hIdlePrep (show entry.enter _ = some _ by rfl)]; rfl
    have hempty := prologue_empty _ (by rfl' : idleCut.evaluated.code.all prologueStmt = Bool.true)
      (start.mem.view a)
    exact Segment.frame (Segment.ofStmts_footprintSound ⟨0, [1]⟩ idleCut.evaluated.code) hOfStmts (by
      simp only [Segment.ofStmts]
      rw [show Agent.cta { rank := 0, pid := [1] } = a from rfl, hempty]
      simp)
  have hViewB : idle.mem.view b = start.mem.view b := by
    have hLoc := (DistState.sameLocal_setView_ne start.mem (by decide : b ≠ a) idleCut.evaluated.state).symm
    rw [← hIdleMem] at hLoc
    apply BlockState.ext
    · intro reg off
      have hc := hIdleCell (ViewName.address b reg off)
      simpa [DistState.view_eq_subView, DistState.subView] using hc
    · intro name dt sh; exact congrArg (fun st => st.regs name dt sh) hLoc
    · intro ax; exact congrArg (fun st => st.pids ax) hLoc
    · intro name sh; exact congrArg (fun st => st.undef name sh) hLoc
    · intro ax; exact congrArg (fun st => st.numPids ax) hLoc
  have hActPrep : entry.prepare (launchArgs .eq 2 0 0) (idle.mem.view b) = some activeCut := by
    rw [hViewB]
    exact (Option.some_get (x := entry.prepare (launchArgs .eq 2 0 0) (start.mem.view b)) (by rfl')).symm
  have s₁ : step l start (.agent a) idle :=
    entry_step start 1 0 idleCut (ready := by rfl') (geometry := rfl) (prepared := hIdlePrep)
      (pureCode := by rfl')
  have s₂ : step l idle (.agent b) parked :=
    entry_step idle 0 0 activeCut (ready := by simp [idle, afterEntry, Function.update_of_ne (by decide : b ≠ a)]; rfl')
      (geometry := by rw [hIdleMem]; rfl) (prepared := hActPrep) (pureCode := by rfl')
  let pair := activeCut.next.get (by rfl')
  let k := pair.2.resume pair.1
  have hActPrepareIn : prepareIn (launchArgs .eq 2 0 0) entry idle.mem = some activeCut := by
    have geo : idle.mem.numRanks = 2 := by rw [hIdleMem]; rfl
    simpa [prepareIn, geo, launchArgs, b, ctaAgent] using hActPrep
  have waiting : parked.pc b = some (.waiting (Generations.waitAt .eq 1 0) [] k) := by
    change Function.update idle.pc b (((l.program b).next entry idle.mem).cursor) b = _
    rw [Function.update_self]
    change (match (prepareIn (launchArgs .eq 2 0 0) entry idle.mem).bind (·.next) with
      | none => Next.finish
      | some (g, k') => Next.emitGroup (g.head.emission b) (g.tail.map (SiteEvent.emission b)) (k'.resume g)).cursor = _
    rw [hActPrepareIn, Option.bind_some]
    have hPair : activeCut.next = some pair :=
      (Option.some_get (x := activeCut.next) (by rfl')).symm
    rw [hPair]
    change some (Dist.Cursor.waiting (pair.1.head.emission b) (pair.1.tail.map (SiteEvent.emission b)) k) = _
    congr 1; congr 1
    · rfl'
    · rfl'
  have noFlight : ¬ InFlight parked.trace (Generations.signal 1 (Generations.position 0)) := by
    change ¬ InFlight [] _; simp [InFlight,Transfer.pending]
  have hActRun : ((l.program b).segment entry).run idle.mem =
      some (idle.mem.setView b activeCut.evaluated.state) := by
    have enter : enterDist (launchArgs .eq 2 0 0) entry idle.mem = some idle.mem := rfl
    have bodyRun := Cursor.prepare_code_runs hActPrep (show entry.enter _ = some _ by rfl)
    have done_ : (Segment.ofStmts b activeCut.evaluated.code).run idle.mem =
        some (idle.mem.setView b activeCut.evaluated.state) := by
      rw [Segment.ofStmts_run_view, bodyRun]; rfl
    change ((agentProgram (launchArgs .eq 2 0 0)).segment entry).run idle.mem = _
    simpa only [agentProgram, hActPrepareIn, enter, Option.bind_some, bind] using done_
  have hParkedMem : parked.mem = idle.mem.setView b activeCut.evaluated.state := by
    dsimp only [parked, afterEntry]; rw [hActRun]; rfl
  have signal : (parked.mem.cell (Generations.signal 1 (Generations.position 0))).readAs .nat =
      some (Generations.threshold 0) := by
    rw [hParkedMem, hIdleMem]
    rfl'
  let final := resumed parked b (Generations.waitAt .eq 1 0) k 0
  have s₃ : step l parked (.agent b) final :=
    fire_word .eq physicalWriter parked 1 0 signal noFlight k waiting
  have run : Run l start [.agent a,.agent b,.agent b] final := .cons s₁ (.cons s₂ (.cons s₃ (.nil _)))
  have gone : final.pc a = none := by
    dsimp only [final, resumed, parked, idle, afterEntry]
    rw [Function.update_of_ne (by decide : a ≠ b), Function.update_of_ne (by decide : a ≠ b),
      Function.update_self]
    have atEntry : prepareIn (launchArgs .eq 2 0 1) entry start.mem = some idleCut := by
      simpa [prepareIn, launchArgs, a, ctaAgent, start] using hIdlePrep
    change (match (prepareIn (launchArgs .eq 2 0 1) entry start.mem).bind (·.next) with
      | none => Next.finish
      | some (g, k') => Next.emitGroup (g.head.emission a) (g.tail.map (SiteEvent.emission a)) (k'.resume g)).cursor = none
    rw [atEntry, Option.bind_some]
    have hIdleNone : idleCut.next = none := by rfl'
    rw [hIdleNone]; rfl
  have active : final.pc b = some (.ready (k [some (.of .nat 0)])) := by
    simp [final, resumed]
  exact ⟨final,k,run,source_exit_of_run .eq _ run gone,active,by
    simp [final, resumed, parked, idle, afterEntry, Machine.trace, Occurrence.event?, start, Launch.initial]
    exact ⟨rfl, rfl⟩,fun done_ => by
    have bad := done_.1 b; rw [active] at bad; contradiction⟩

/-- At the two sides of the terminal-slot boundary, the last source uses are
items 2024 and 1993. Replaying their actual emissions changes one signal cell
from zero and frames the other rank's cell at the same offset. -/
theorem terminal_boundary (rd : DL.WaitReading) (r : Fin 2) (p : Fin slots) :
    ∃ e mem, sourceRetirement rd r (lastSlotItem p) = some e ∧
      Fire (hostLaunch rd physicalWriter) ⟨hostState,[],[]⟩ e mem [] none ∧
      (hostState.cell (Generations.signal r p.val)).readAs .nat = some 0 ∧
      (mem.cell (Generations.signal r p.val)).readAs .nat = some (Generations.terminalValue p.val) ∧
      mem.cell (Generations.signal ((r.val+1)%2) p.val) = hostState.cell (Generations.signal ((r.val+1)%2) p.val) := by
  let e := (sourceRetirement rd r (lastSlotItem p)).get (by rw [source_terminal_set]; rfl)
  have site : sourceRetirement rd r (lastSlotItem p) = some e := (Option.some_get _).symm
  obtain h := (source_terminal_set rd r p).symm.trans site
  let target := hostState.putCell (Generations.signal r p.val) (.of .nat (Generations.terminalValue p.val))
  have fire : Fire (hostLaunch rd physicalWriter) ⟨hostState,[],[]⟩ e target [] none := by
    rw [←Option.some.inj h]
    exact Fire.bump _ _ 0 (by intro impossible; cases impossible)
  have facts := terminal_set_readback rd r p site fire
  refine ⟨e,target,site,fire,rfl,facts.1,facts.2 _ ?_⟩
  intro h; fin_cases r <;> simp [Generations.signal] at h

/-- The step client starts at the exposed terminal notify cut. The input
signal is zero; the issue is recorded and the continuation resumes. This
local cut fixture supplies its cursor explicitly, without claiming that the
full host run has reached this point. -/
theorem parked_last_use (rd : DL.WaitReading) (r : Fin 2) (p : Fin slots) :
    let who := Agent.cta ⟨r.val,[16 + p.val % 4]⟩
    ∃ (e : Emission) (s t : Config Cursor), sourceRetirement rd r (lastSlotItem p) = some e ∧
      (s.mem.cell (Generations.signal r p.val)).readAs .nat = some 0 ∧
      step (hostLaunch rd physicalWriter) s (.agent who) t ∧ t.history = [.issued who e] ∧
      (t.mem.cell (Generations.signal r p.val)).readAs .nat = some (Generations.terminalValue p.val) := by
  let who := Agent.cta ⟨r.val,[16 + p.val % 4]⟩
  let e := (sourceRetirement rd r (lastSlotItem p)).get (by rw [source_terminal_set]; rfl)
  let k := fun (_ : List (Option MemCell)) => (body 2 r).start
  let s : Config Cursor := {mem := hostState, pc := Function.update (fun _ => none) who (some (.waiting e [] k))}
  have source : sourceRetirement rd r (lastSlotItem p) = some e := (Option.some_get _).symm
  have parked : s.pc who = some (.waiting e [] k) := by simp [s]
  have clear : ¬ InFlight s.trace (Generations.signal r p.val) := by
    change ¬ InFlight [] _; simp [InFlight,Transfer.pending]
  obtain ⟨t,actual,history,_,word,_⟩ := terminal_set_step rd r p s k source parked clear
  exact ⟨e,s,t,source,rfl,actual,history,word⟩

#axiomsClean parked_last_use
example : (lastSlotItem ⟨8,by decide⟩).val = 2024 ∧ Generations.terminalValue 8 = 128 ∧
    (lastSlotItem ⟨9,by decide⟩).val = 1993 ∧ Generations.terminalValue 9 = 126 := by decide

#axiomsClean return_with_active_peer
#axiomsClean terminal_boundary
end VeriTile.Tests.T01SourceExit
