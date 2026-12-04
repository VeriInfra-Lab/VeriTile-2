import bench.dist.tutorials.T05.Proofs.RankedBarrier

/-! General single-node K11 source correspondence for the pilot's 128-thread
CTA. Typed pointer registers are interpreted by the quoted cursor. The source
modes and addresses, the terminal cursor, and the scheduler's actual issued
history are all conclusions. The scheduler supplies the host stream markers
and its existing segment actions. -/
namespace VeriTile.Bench.T05.RankedBarrier
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Tests.T05Pilot VeriTile.Tests.T05Pilot.Whole
open private events laneArgs from bench.dist.tutorials.T05.Client
open Lean Meta Elab Tactic

/-- Expose the successive scrutinees of the suspended Option binds. Conversion
checks each reduction. The protected continuation stops reduction at the next
source cut, before its state or its physical peer name can be unfolded. -/
private partial def exposeCutScrutinee (e : Expr) : MetaM Expr := do
  let w ← whnf e
  let head := w.getAppFn
  let arguments := w.getAppArgs
  let .const name _ := head | return w
  let major? ← do
    if let .recInfo ri ← getConstInfo name then pure (some ri.getMajorIdx)
    else if let some mi ← getMatcherInfo? name then pure (some mi.getFirstDiscrPos)
    else pure none
  let some i := major? | return w
  return mkAppN head (arguments.set! i (← exposeCutScrutinee arguments[i]!))

local elab "exposeK11Cut" : tactic => withMainContext do
  let_expr Eq _ lhs rhs := ← getMainTarget | throwError "expected a cursor equality"
  let reduced ← withTransparency .all (exposeCutScrutinee lhs)
  let goal ← (← getMainGoal).change (← mkEq reduced rhs)
  replaceMainGoal [goal]

open private scalarAddr evalAddr from VeriTile.Dist.Frontend.TritonDist.LanguageExtra
open private CallSite.checkedReading CallSite.operandType operandName lowerDL scalarAddress
  operandAddress operandNat operandValue readOperand pointerAddr scalarNat pointerResult lowerExtra
  visitWork visitNode visitNodes visitSite lowerSite scalarResult writeCode Prefix.run
  stepPrefixCode stepPrefixStmt noAtomicStmt from VeriTile.Dist.Frontend.TritonDist.Segments
private theorem quotedName (k : Name) (name : String) (raw : Substring.Raw) :
    operandName (.node .none k #[.ident .none raw (.str .anonymous name) []]) = some name := rfl

private theorem scalarOperand (s : BlockState) (name : RegName) (dtype : TileDType) (lane : Nat) :
    readOperand s ⟨name,dtype,[]⟩ lane =
      (s.regs dtype [] name).map (fun v => MemCell.of dtype (v.data PUnit.unit)) := by
  unfold readOperand
  cases s.regs dtype [] name <;> rfl

private theorem homeFlag (r t i : Nat) : ViewName.address (.thread ⟨r,[0]⟩ 0 t) "flag" i =
    ⟨.global r,"flag",i⟩ := by rfl'

private theorem peerFlag (a : Agent) (q i : Nat) :
    ViewName.address a (ViewName.ofSpace a (.global q) "flag") i = ⟨.global q,"flag",i⟩ :=
  ViewName.address_name a _ (ViewName.visible_global a q "flag" i)

/-- A pointer register rebuilds the region record from its encoded name. Preserve
its physical rank, region, and offset across that representation. -/
private theorem etaPeerFlag (a : Agent) (q i : Nat) :
    ViewName.address a ⟨(ViewName.ofSpace a (.global q) "flag").name⟩ i =
      ⟨.global q,"flag",i⟩ := peerFlag a q i

private theorem scalarLanes : (TileShape.allIndices []).length = 1 := rfl

private theorem peerIndex (t r : Nat) :
    (let q := Int.ofNat t + ((r : Int) - Int.ofNat r)
     if q < 0 then none else some q.toNat) = some t := by simp

/-- Evaluate one source cut, including its typed register operands and the
physical flag check. The two passes first resolve dl.symm_at and then consume
the pointer it placed in the operand register. -/
local macro "runK11Cut" "[" active:term "," whole:term "," condition:term ","
    tileCondition:term "]" : tactic => `(tactic| (
  try simp only [Cursor.prepare, Body.start, ($whole), sourceArgs, laneArgs, Agent.cta?,
    Agent.rankOf, Bool.not_true, Bool.true_and, Bool.and_true, Bool.false_or, Option.isSome_some,
    Fin.is_lt, decide_true, guard, Bool.not_false, if_true, Option.pure_def, Cursor.enter,
    pure_bind, bind_pure_comp, Function.comp_apply]
  try simp only [barrierAt, cutNodes, cutNode, noAtomicStmts, noAtomicStmt, Bool.true_and, if_true,
    List.cons_append, List.nil_append]
  iterate 2
    try simp (config := {maxSteps := 900000}) (disch := decide) only [($condition),
      ($tileCondition), visitWork, visitNodes, visitNode, visitSite, Prefix.run, lowerSite,
      scalarResult, writeCode, BlockState.setReg_same, BlockState.setReg_ne_name,
      Bool.false_eq_true, if_false, true_and, and_true, guard, if_true, Bool.not_false,
      noAtomicStmts, noAtomicStmt, stepPrefixCode, stepPrefixStmt, Option.bind_some, Bind.bind,
      Option.bind, Functor.map, Option.map, Option.map_some, decide_true, Bool.true_and,
      Option.pure_def, evalOp]
    try simp only [lowerExtra, LanguageExtra.Call.lower, scalarAddr, evalAddr,
      CallSite.checkedReading, Option.join, Frontend.SignalRegion.typedOperand,
      Frontend.SignalRegion.Reading.limit, LanguageExtra.Barrier.events, zero_add, Nat.zero_lt_one,
      Fin.is_lt, true_and, and_true, guard, if_true, Bool.not_false, Bool.true_eq, decide_true,
      Option.pure_def, Bind.bind, Option.bind, List.map_cons, List.map_nil, List.nil_append,
      List.cons_append, Option.isNone_none]
    try simp only [lowerDL, DL.Call.lower, pointerResult, scalarAddress, operandAddress,
      operandNat, operandValue, scalarOperand, pointerAddr, scalarNat, guard, if_true, true_and,
      and_true, Option.pure_def, Bind.bind, Option.bind, Option.map, Functor.map, Option.map_some,
      symmAt, ($active), BlockState.setReg_same]
    try simp (config := {maxSteps := 800000}) (disch := decide) only [CallSite.operandType,
      quotedName, scalarLanes, ($active), symmAt, peerIndex, dif_pos, cast_eq, Region.cast,
      Tile.bop_data, NumericDType.add, NumericDType.sub, sub_self, add_zero, Tile.ptrAdd_data,
      Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex, zero_add, homeFlag, peerFlag,
      etaPeerFlag, AccessibleAt, Accessible, or_true, String.reduceBEq, scalarOperand, MemCell.of,
      MemCell.readAs, List.find?, Option.bind, Bind.bind, Option.map, Functor.map, Option.pure_def,
      BlockState.setReg_same, BlockState.setReg_ne_name, List.isEmpty_nil, if_true, guard,
      true_and, and_true]
  try simp only [($tileCondition), scalarLanes, if_true, Option.pure_def, Bind.bind, Option.bind]
  exposeK11Cut))

set_option maxRecDepth 64000 in
set_option maxHeartbeats 4000000 in
set_option linter.unusedSimpArgs false in
/-- Every active default thread runs two system CAS handshakes on the physical
outgoing and incoming words, then the 128-thread CTA barrier. The final prepare
is terminal. The source rank parameters agree because T05 runs on one node. -/
theorem activeEvents {n rows cols : Nat} (r : Fin n) (t : Fin 128) (active : t.val < n) :
    events (sourceArgs n r t) (barrierAt "flag" r r n).start default 4 =
      some (insideStream (.lane r t : Role n 128 rows cols)) := by
  have condition :
      (Tile.cop ComparableDType.nat.lt Broadcast.nil (Tile.scalar t.val) (Tile.scalar n)).data PUnit.unit =
        Bool.true := decide_eq_true active
  have tileCondition :
      (Tile.cop ComparableDType.nat.lt Broadcast.nil ⟨fun _ => t.val⟩ ⟨fun _ => n⟩).data PUnit.unit =
        Bool.true := condition
  have whole : (barrierAt "flag" r r n).wholeSimt = Bool.true := by rfl'
  simp only [insideStream, Role.groups, active, if_true, List.cons_append, List.nil_append]
  -- Sealing the recursive call keeps the reducer on the current cut.
  iterate 4
    rw [events]
    generalize contEq : events = continuation
    runK11Cut [active, whole, condition, tileCondition]
    rw [← contEq]
    clear contEq continuation
  -- The fifth prepare has no event and accepts fuel zero.
  rw [events]
  runK11Cut [active, whole, condition, tileCondition]
  rfl'

/-- Prepare the complete quoted K11 lane from its initial source state, using
the default roster, tested signal layout, and team-dependent event count. -/
noncomputable def sourceEvents {n : Nat} (r : Fin n) (t : Fin 128) : Option (List (Event × List Event)) :=
  events (sourceArgs n r t) (barrierAt "flag" r r n).start default (if t.val < n then 4 else 2)

/-- The bounded source cursor for every physical lane in the default CTA. -/
theorem laneEvents {n rows cols : Nat} (r : Fin n) (t : Fin 128) :
    sourceEvents r t = some (insideStream (.lane r t : Role n 128 rows cols)) := by
  unfold sourceEvents
  split
  · next h => exact activeEvents r t h
  · next h => exact inactiveEvents r t h

open VeriTile.Tests.E2ReadsFromDetermined (Group fullLog filterA)

/-- Add the two host-stream events around the ordered groups obtained from
the source cursor. T05's K11 emissions all have the issuing lane and no value. -/
def withHostStream (r t : Nat) (groups : List (Event × List Event)) : List Group :=
  let a := Stream.lane r t
  let issue (e : Event) : Emission := ⟨a,e,.noValue⟩
  [(take a (Stream.streamCounter r Bool.false) .gpu 1,[])] ++
    groups.map (fun (head,tail) => (issue head,tail.map issue)) ++
    [(give a (Stream.streamCounter r Bool.true) .gpu,[])]

private theorem restoreLane {n rows cols : Nat} (r : Fin n) (t : Fin 128) :
    let lane : Role n 128 rows cols := .lane r t
    withHostStream r t (insideStream lane) = lane.groups Bool.true := by
  dsimp only
  by_cases h : t.val < n <;> simp only [insideStream, Role.groups, h, if_true, if_false] <;> rfl

/-- On every completed pilot schedule, the public source cursor's groups with
the host markers reconstruct the lane's complete issue history including both
CAS updates, or just the CTA barrier when the lane has no peer. The slice
starts at the initial local source state; the scheduler supplies the run. -/
theorem completedSourceHistory {n rows cols : Nat} {w : CellWrites} {s : DistState} {cs f}
    (run : Run (launch Bool.true n 128 rows cols w)
      ((launch Bool.true n 128 rows cols w).initial s) cs f) (done : Complete f)
    (r : Fin n) (t : Fin 128) :
    let lane : Role n 128 rows cols := .lane r t
    (sourceEvents r t).map (fun gs => fullLog lane.owner (withHostStream r t gs)) =
      some (filterA lane.owner (f.history.map erase)) := by
  dsimp only
  rw [laneEvents (rows := rows) (cols := cols), Option.map_some, restoreLane,
    BF16.completedRoleLog run done]

/-- A complete scheduler execution with all lanes' source-derived histories on
one run, for any rank count admitted by the pilot's default launch. Each wait
in these histories fired. Initialization covers the input, flag and stream
cells; K10 segments and host-scheduled operations use the existing pilot. -/
theorem sourceWaitsFire {n rows cols : Nat} {x : RankTensor n (Fin (n*rows) × Fin cols)}
    {s : DistState} (fits : n ≤ 128) (w : CellWrites) (initial : Initial x s) :
    let l := launch Bool.true n 128 rows cols w
    ∃ cs f, Run l (l.initial s) cs f ∧ Complete f ∧
      ∀ r : Fin n, ∀ t : Fin 128, let lane : Role n 128 rows cols := .lane r t
        (sourceEvents r t).map (fun gs => fullLog lane.owner (withHostStream r t gs)) =
          some (filterA lane.owner (f.history.map erase)) := by
  obtain ⟨cs,f,run,done⟩ := ScheduleProof.completeRun fits w initial
  exact ⟨cs,f,run,done,completedSourceHistory run done⟩

#axiomsClean activeEvents
#axiomsClean laneEvents
#axiomsClean completedSourceHistory
#axiomsClean sourceWaitsFire
end VeriTile.Bench.T05.RankedBarrier
