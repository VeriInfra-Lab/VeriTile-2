import bench.dist.tutorials.T01.Proofs.AppendixProjection
import tests.lean.dist.Tutorial01AppendixRounds
import tests.lean.dist.Tutorial01Retirement

namespace VeriTile.Tests.T01WordProjection
open VeriTile.Dist VeriTile.Dist.Frontend.TritonDist VeriTile.Bench.T01.Fixed AppendixProjection

/-- Four alternating slot-zero acquire/SET pairs. The actual fixed host
fixture starts with a physical count of zero; both readings end at four. -/
example (r : DL.WaitReading) :
    let l := Execution.hostLaunch r ConsumerOutput.physicalWriter
    let m := (l.initial Execution.hostState).toMachine
    ∃ t f, joined r = some t ∧ WordFires l m (words t) f ∧
      WordFires l m (words (ScopeCheckTutorial01.variant .sys .sys (ScopeCheckTutorial01.original (comparison r)))) f ∧
      f.count? l.initialCount (.word Tutorial01.signal) = some 4 := by
  obtain ⟨tr,f,j,physical,hand,read,_⟩ := checked_projection
    (Execution.hostLaunch r ConsumerOutput.physicalWriter)
    (((Execution.hostLaunch r ConsumerOutput.physicalWriter).initial Execution.hostState).toMachine) r (by rfl)
  exact ⟨tr,f,j,physical,hand,read⟩

example : sourcePhase Bool.true 1 = 3 ∧ sourcePhase Bool.false 1 = 9 ∧
    handCount Bool.true 2 = 1 ∧ handCount Bool.false 8 = 1 ∧
    handCount Bool.false 9 = 2 := by decide

/-- A nonword wait cannot change word addresses, scopes or thresholds but
can disable a full replay. This witnesses the accepted-replay premise. -/
example :
    let t := ScopeCheckTutorial01.original .eq
    let bad := (Tutorial01.consumer,Event.wait (.phase Tutorial01.consCta 0) .ge 9 (.atomic .cta .acquire)) :: t
    words bad = words t ∧ ScopeCheckTutorial01.extract Tutorial01.queue [] bad = none ∧
      (ScopeCheckTutorial01.extract Tutorial01.queue [] t).isSome := by decide

/-- Removing the first nonzero publication also prevents the signed word Fire sequence. -/
example :
    let l := Execution.hostLaunch .eq ConsumerOutput.physicalWriter
    let m := (l.initial Execution.hostState).toMachine
    ∀ f, ¬ WordFires l m [(Tutorial01.consumer,.wait (.word Tutorial01.signal) .eq 1 (.atomic .sys .acquire))] f := by
  dsimp only
  intro f yes
  cases yes with
  | cons fire _ =>
    cases fire with
    | wait _ _ _ _ _ n seen holds =>
      change some 0 = some n at seen
      cases seen
      contradiction

/-- A transfer completion can be the physical writer. Dropping it from the
word projection would hide the release relied on by a subsequent wait. -/
example :
    let b : Bump := ⟨.word Tutorial01.signal,.set,1,.shmem .release⟩
    let x : Agent × Event := (Tutorial01.producer,.complete ⟨[],[],Bool.false,some b⟩)
    words [x] = [x] := by decide

/-- The admitted host allocation feeds both the scheduled, full-source
first round and the two-round word projection. The former reads back SET2
and the latter reads back SET4 from their respective final states. -/
theorem same_initial_host :
    let l := Execution.hostLaunch .eq ConsumerOutput.physicalWriter
    ∃ typed f t m, HostSignals.install HostSignals.hostWords HostSignals.rawHost = .ok typed ∧
      Run l (l.initial (Output.algorithmState typed)) Retirement.firstRoundSchedule f ∧
      f.trace = T01FirstRound.handRound ∧
      f.mem.cell Tutorial01.signal = .of .nat 2 ∧ joined .eq = some t ∧
      WordFires l (l.initial (Output.algorithmState typed)).toMachine (words t) m ∧
      m.count? l.initialCount (.word Tutorial01.signal) = some 4 := by
  obtain ⟨typed,f,install,ran,trace,read,_⟩ := T01FirstRound.scheduled_first_round
  obtain rfl := Except.ok.inj (install.symm.trans HostSignals.installsPhysicalWords)
  obtain ⟨t,m,j,steps,_,four,_⟩ := checked_projection (Execution.hostLaunch .eq ConsumerOutput.physicalWriter)
    (((Execution.hostLaunch .eq ConsumerOutput.physicalWriter).initial Execution.hostState).toMachine) .eq (by rfl)
  exact ⟨Execution.typedFixture,f,t,m,install,ran,trace,read,j,steps,four⟩

#axiomsClean same_initial_host
#axiomsClean checked_projection
#print_trust_assumptions checked_projection
end VeriTile.Tests.T01WordProjection
