import bench.dist.tutorials.T05.Correct

/-! The single-node host passes its rank twice to K11 and launches one CTA of 128
threads. Compare its initial source cursor with the hand-transcribed scheduler.
The two sequence markers belong to the host stream and flank the quoted body. -/
namespace VeriTile.Bench.T05.RankedBarrier
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Tests.T05Pilot VeriTile.Tests.T05Pilot.Whole
open private events laneArgs from bench.dist.tutorials.T05.Client

/-- T05's per-thread projection declares the pilot's physical signed int32 flag
and the host's actual rank count. -/
def sourceArgs (n r t : Nat) : LaunchArgs :=
  { laneArgs r t "flag" with numRanks := n }

/-- The real source-body roster checker admits all 128 group-zero threads,
including the threads above the rank count. -/
theorem checkedRoster (n : Nat) (r : Fin n) :
    (barrierAt "flag" r r n).checkedThreadArgs
        { sourceArgs n r 0 with agent := .cta ⟨r,[0]⟩, wholeCta := Bool.true } 128 =
      .ok ((List.range 128).map (sourceArgs n r)) := by rfl'

/-- Each admitted physical lane has the scheduler's issuer and the caller's
rank count. The optional lookup checks the roster through its public entry. -/
theorem checkedLane (n : Nat) (r : Fin n) (t : Fin 128) :
    ((barrierAt "flag" r r n).checkedThreadArgs
      { sourceArgs n r 0 with agent := .cta ⟨r,[0]⟩, wholeCta := Bool.true } 128).toOption.bind
      (fun lanes => lanes[t.val]?) = some (sourceArgs n r t) := by
  rw [checkedRoster]
  change ((List.range 128).map (sourceArgs n r))[t.val]? = _
  simp [t.isLt]

def insideStream {n rows cols : Nat} (lane : Role n 128 rows cols) : List (Event × List Event) :=
  ((lane.groups Bool.true).drop 1).dropLast.map fun g => (g.1.event, g.2.map (·.event))

open private lowerExtra visitWork visitNode visitNodes visitSite lowerSite scalarResult writeCode
  Prefix.run stepPrefixCode stepPrefixStmt noAtomicStmt from VeriTile.Dist.Frontend.TritonDist.Segments

set_option maxRecDepth 64000 in
set_option maxHeartbeats 500000 in
/-- Every nonparticipating thread skips both CAS branches, arrives at the CTA
barrier, waits for its 128 participants and terminates. The comparison runs
the quoted source from its initial local state. -/
theorem inactiveEvents {n rows cols : Nat} (r : Fin n) (t : Fin 128) (inactive : ¬ t.val < n) :
    events (sourceArgs n r t) (barrierAt "flag" r r n).start default 2 =
      some (insideStream (.lane r t : Role n 128 rows cols)) := by
  have condition :
      (Tile.cop ComparableDType.nat.lt Broadcast.nil (Tile.scalar t.val) (Tile.scalar n)).data PUnit.unit =
        Bool.false := decide_eq_false inactive
  have whole : (barrierAt "flag" r r n).wholeSimt = Bool.true := by rfl'
  simp only [events, Cursor.prepare, Body.start, whole, sourceArgs, laneArgs, Agent.cta?,
    Agent.rankOf, Bool.not_true, Bool.true_and, Bool.and_true, Bool.false_or, Option.isSome_some,
    Fin.is_lt, decide_true, guard, Bool.not_false, if_true, Option.pure_def, Cursor.enter]
  simp only [barrierAt, cutNodes, cutNode, noAtomicStmts, noAtomicStmt, Bool.true_and,
    if_true, List.cons_append, List.nil_append]
  simp (config := {maxSteps := 900000}) (disch := decide) only [condition, visitWork,
    visitNodes, visitNode, visitSite, Prefix.run, lowerSite, scalarResult, writeCode,
    BlockState.setReg_same, BlockState.setReg_ne_name, Bool.false_eq_true, if_false, and_true,
    guard, if_true, noAtomicStmts, noAtomicStmt, stepPrefixCode, stepPrefixStmt, Bind.bind,
    Option.bind, Option.map, Bool.true_and, Option.pure_def, evalOp]
  simp only [lowerExtra, LanguageExtra.Call.lower, LanguageExtra.Barrier.events, zero_add,
    Nat.zero_lt_one, Fin.is_lt, and_true, guard, if_true, Option.pure_def, Bind.bind,
    Option.bind, List.map_cons, List.map_nil, List.nil_append, List.cons_append]
  simp only [insideStream, Role.groups, inactive, if_false, List.cons_append, List.nil_append]
  rfl'

private def outgoing : Counter := .word ⟨.global 2,"flag",1⟩
private def incoming : Counter := .word ⟨.global 1,"flag",2⟩

set_option maxRecDepth 24000 in
/-- A cross-rank active lane in the three-rank launch uses the physical sender
and receiver word, the release/acquire modes, and the four-warp CTA join. -/
theorem threeRankActive :
    events (sourceArgs 3 1 2) (barrierAt "flag" 1 1 3).start default 4 = some
      [(.wait outgoing .eq 0 (.atomic .sys .relaxed),[.bump ⟨outgoing,.set,1,.atomic .sys .release⟩]),
       (.wait incoming .eq 1 (.atomic .sys .acquire),[.bump ⟨incoming,.set,0,.atomic .sys .relaxed⟩]),
       (.bump ⟨.phase ⟨1,[0]⟩ 0,.add,1,.atomic .cta .release⟩,[]),
       (.wait (.phase ⟨1,[0]⟩ 0) .ge 128 (.atomic .cta .acquire),[])] := by rfl'

set_option maxRecDepth 24000 in
theorem threeRankMatchesRole :
    events (sourceArgs 3 1 2) (barrierAt "flag" 1 1 3).start default 4 =
      some (insideStream (.lane 1 2 : Role 3 128 1 1)) := threeRankActive

set_option maxRecDepth 24000 in
theorem missingWordRejected :
    events { sourceArgs 3 1 2 with signalRegion := fun _ => none }
      (barrierAt "flag" 1 1 3).start default 4 = none := by rfl'

set_option maxRecDepth 24000 in
/-- The source attempts peer 3 when its quoted team size is 4, but the actual
three-rank launch rejects that address. -/
theorem outsidePeerRejected :
    events (sourceArgs 3 1 3) (barrierAt "flag" 1 1 4).start default 4 = none := by rfl'

private def threeRankInputs : RankTensor 3 (Fin (3*1) × Fin 1) :=
  fun r _ => (r.val + 1 : Nat)
private def threeRankState : DistState where
  numRanks := 3
  cell p := if p.region = "input" then
    match p.space with
    | .global rank => finiteCell (rank + 1 : Nat)
    | _ => .of .nat 0
    else .of .nat 0
  context a := (DistState.single default).context a

open VeriTile.Tests.E2ReadsFromDetermined (filterA fullLog)
/-- In a single completed scheduler run with nonzero inputs on three ranks,
every lane's CAS/CTA waits that occur in its role actually fire. The checked
source comparisons above identify the inactive lanes and the sampled active
lane. This witness concerns the scheduler's segments and event groups. -/
theorem threeRankWaitsFire :
    let l := launch Bool.true 3 128 1 1 VeriTile.Tests.FetchAddObservation.putCellWrites
    ∃ cs f, Run l (l.initial threeRankState) cs f ∧ Complete f ∧
      ∀ r : Fin 3, ∀ t : Fin 128, let lane : Role 3 128 1 1 := .lane r t
        filterA lane.owner (f.history.map erase) = fullLog lane.owner (lane.groups Bool.true) := by
  have initial : Initial threeRankInputs threeRankState := by
    refine ⟨?_,?_,?_⟩
    · intro src peer u; simp [inputSlot,threeRankInputs,threeRankState,finiteCell]
    · intro r t; rfl
    · intro r stage; rfl
  obtain ⟨cs,f,run,done⟩ := ScheduleProof.completeRun (lanes := 128) (by decide)
    VeriTile.Tests.FetchAddObservation.putCellWrites initial
  refine ⟨cs,f,run,done,?_⟩
  intro r t
  exact BF16.completedRoleLog run done (.lane r t)

#axiomsClean checkedRoster
#axiomsClean checkedLane
#axiomsClean inactiveEvents
#axiomsClean threeRankActive
#axiomsClean threeRankMatchesRole
#axiomsClean missingWordRejected
#axiomsClean outsidePeerRejected
#axiomsClean threeRankWaitsFire
end VeriTile.Bench.T05.RankedBarrier
