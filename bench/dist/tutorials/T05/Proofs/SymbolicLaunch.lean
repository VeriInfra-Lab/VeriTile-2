import bench.dist.tutorials.T05.Proofs.BarrierSpec

/-! #1810. The K11 quotation at symbolic CTA width. One CTA runs per rank, and
all lanes, including inactive ones, join its barrier. This changes the
launch arguments only. The pinned Python host chooses four warps. -/
namespace VeriTile.Bench.T05.Symbolic
open Lean Meta Elab Tactic
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T05
open VeriTile.Tests.E2ReadsFromDetermined (flag w0 s1 w1 s0 Quiet quiet_free)
open VeriTile.Tests.T05Pilot
open VeriTile.Tests.T05Pilot.Whole (phase take give)
open VeriTile.Bench.T05.BarrierSpec (barrierAt_readFree barrierAt_atomicCasModes BarrierGroup
  laneAgent preEmission entryEmission postEmission cursorCuts)
open scoped VeriTile.Dist.Frontend.TritonDist
open private laneArgs from bench.dist.tutorials.T05.Client
open private prepareLocal blockAgree_empty_of_sameLocal enterDist from VeriTile.Staging.Dist.TritonDistProgram
open private scalarAddr evalAddr from VeriTile.Dist.Frontend.TritonDist.LanguageExtra
open private CallSite.checkedReading CallSite.operandType operandName lowerDL scalarAddress
  operandAddress operandNat operandValue readOperand pointerAddr scalarNat pointerResult lowerExtra
  visitWork visitNode visitNodes visitSite lowerSite scalarResult writeCode Prefix.run
  stepPrefixCode stepPrefixStmt noAtomicStmt from VeriTile.Dist.Frontend.TritonDist.Segments
open private stmtWriteFreeBool noopSeg exposeCutScrutinee quotedName' scalarOperand' homeFlag'
  peerFlag' etaPeerFlag' scalarLanes' peerIndex'
  from bench.dist.tutorials.T05.Proofs.BarrierSpec

/-- Actual per-thread launch arguments of the quoted barrier at this width. -/
def sourceArgs (threads n r t : Nat) : LaunchArgs :=
  { laneArgs r t "flag" with numRanks := n, threadCount := threads }

theorem sourceArgs_byteRangeRespects (threads : Nat) (n r t : Nat) :
    (sourceArgs threads n r t).ByteRangeRespects ∅ :=
  LaunchArgs.byteRangeRespects_of_static _ (fun _ _ _ => none) (fun _ => rfl) ∅

/-- Cursors reachable from `(barrierAt "flag" r r n).start` under `agentProgramLocal`. -/
inductive K11CursorReachable (threads : Nat) (n r t : Nat) : Cursor → Prop where
  | start : K11CursorReachable threads n r t (barrierAt "flag" r r n).start
  | step {pc σ h tl k vs} :
      K11CursorReachable threads n r t pc →
      (agentProgramLocal (sourceArgs threads n r t)).next pc σ = .emitGroup h tl k →
      vs.length = tl.length + 1 →
      K11CursorReachable threads n r t (k vs)

theorem K11CursorReachable.validWork {threads : Nat} {n r t : Nat} {pc : Cursor}
    (hreach : K11CursorReachable threads n r t pc) : pc.ValidWork (sourceArgs threads n r t).agent := by
  induction hreach with
  | start => exact Body.start_validWork _ (barrierAt_atomicCasModes r n)
  | step _ hnext _ ih => exact (agentProgramLocal_next_validGroup ih hnext).2.2 _

theorem K11CursorReachable.readFree {threads : Nat} {n r t : Nat} {pc : Cursor}
    (hreach : K11CursorReachable threads n r t pc) : pc.ReadFree := by
  induction hreach with
  | start => exact Body.start_readFree (barrierAt_readFree r n)
  | step _ hnext _ ih => exact agentProgramLocal_next_readFree ih hnext _

/-- Program state of `k11BarrierLaunch threads n w`. -/
inductive K11BarrierState (threads : Nat) (n : Nat) where
  | pre (r : Fin n)
  | laneEntry (r : Fin n) (t : Fin threads)
  | laneCursor (r : Fin n) (t : Fin threads) (pc : Cursor) (reach : K11CursorReachable threads n r.val t.val pc)
  | done (a : Agent)

private noncomputable def k11BarrierProgram (threads : Nat) (n : Nat) (a : Agent) :
    AgentProgram (K11BarrierState threads n) :=
  match a with
  | .cta ⟨r, pid⟩ =>
    if h : r < n ∧ pid = [1] then
      { segment := fun _ => noopSeg (.cta ⟨r, pid⟩)
        next := fun st _ => match st with
          | .pre r' =>
            if r'.val = r then
              .emitGroup (preEmission r) [] (fun _ => .done (.cta ⟨r, pid⟩))
            else .finish
          | _ => .finish }
    else
      { segment := fun _ => { agent := .cta ⟨r, pid⟩, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ }
        next := fun _ _ => .finish }
  | .thread ⟨r, pid⟩ 0 t =>
    if h : r < n ∧ pid = [0] ∧ t < threads then
      { segment := fun st => match st with
          | .laneCursor r' t' pc _ =>
            if r'.val = r ∧ t'.val = t then
              (agentProgramLocal (sourceArgs threads n r t)).segment pc
            else noopSeg (.thread ⟨r, pid⟩ 0 t)
          | _ => noopSeg (.thread ⟨r, pid⟩ 0 t)
        next := fun st σ => match st with
          | .laneEntry r' t' =>
            if r'.val = r ∧ t'.val = t then
              .emitGroup (entryEmission r t) []
                (fun _ => .laneCursor ⟨r, h.1⟩ ⟨t, h.2.2⟩ (barrierAt "flag" r r n).start .start)
            else .finish
          | .laneCursor r' t' pc hreach =>
            if heq : r'.val = r ∧ t'.val = t then
              have hreach' : K11CursorReachable threads n r t pc := by
                rw [← heq.1, ← heq.2]; exact hreach
              match hn : (agentProgramLocal (sourceArgs threads n r t)).next pc σ with
              | .emitGroup hd tl k =>
                .emitGroup hd tl fun vs =>
                  if hlen : vs.length = tl.length + 1 then
                    .laneCursor ⟨r, h.1⟩ ⟨t, h.2.2⟩ (k vs) (.step hreach' hn hlen)
                  else .done (.thread ⟨r, pid⟩ 0 t)
              | .finish =>
                .emitGroup (postEmission r t) [] (fun _ => .done (.thread ⟨r, pid⟩ 0 t))
            else .finish
          | _ => .finish }
    else
      { segment := fun _ => { agent := .thread ⟨r, pid⟩ 0 t, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ }
        next := fun _ _ => .finish }
  | other =>
    { segment := fun _ => { agent := other, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ }
      next := fun _ _ => .finish }

/-- Group zero of the single CTA at this rank. -/
def k11CtaRoster (threads : Nat) (r : Nat) : List Agent :=
  (List.range threads).map (laneAgent r)

/-- The body checker accepts the entire group-zero thread list, including
lanes with no CAS pair. Each accepted argument binds this CTA's width. -/
theorem checkedRoster (threads : Nat) (positive : 0 < threads) (n : Nat) (r : Fin n) :
    (barrierAt "flag" r r n).checkedThreadArgs
      { sourceArgs threads n r 0 with agent := .cta ⟨r,[0]⟩, wholeCta := Bool.true } threads =
    .ok ((List.range threads).map (sourceArgs threads n r)) := by
  simp only [Body.checkedThreadArgs, sourceArgs, laneArgs, positive, decide_true]
  cases h : decide (32 ≤ threads) <;> rfl'

theorem k11CtaRoster_eq_checkedRoster (threads : Nat) (positive : 0 < threads) (n : Nat) (r : Fin n) :
    ((barrierAt "flag" r r n).checkedThreadArgs
        { sourceArgs threads n r 0 with agent := .cta ⟨r, [0]⟩, wholeCta := Bool.true } threads).map
      (List.map LaunchArgs.agent) = .ok (k11CtaRoster threads r) := by
  rw [checkedRoster threads positive n r]
  simp [k11CtaRoster, Except.map, List.map_map, Function.comp_def, sourceArgs, laneArgs,
    laneAgent, Stream.lane]

/-- Source-cursor K11 launch in the T05 call shape: `n` ranks, one CTA of
`threads` lanes per rank, one round from zeroed flags. Each lane runs the
actual quoted `barrierAt "flag" r r n` cursor via `agentProgramLocal (sourceArgs threads n r t)`
between its rank's pre-K11 host-stream release and its per-lane post-K11 marker. -/
noncomputable def k11BarrierLaunch (threads : Nat) (n : Nat) (w : CellWrites) : Launch (K11BarrierState threads n) where
  program := k11BarrierProgram threads n
  start a := match a with
    | .cta ⟨r, pid⟩ => if h : r < n ∧ pid = [1] then some (.pre ⟨r, h.1⟩) else none
    | .thread ⟨r, pid⟩ 0 t =>
      if h : r < n ∧ pid = [0] ∧ t < threads then some (.laneEntry ⟨r, h.1⟩ ⟨t, h.2.2⟩) else none
    | _ => none
  symm _ := Bool.true
  reach := .ownRank
  gridRank _ := 1
  abstractInitial _ := 0
  roster c := match c with
    | .phase ⟨r, [0]⟩ 0 => if r < n then some (k11CtaRoster threads r) else none
    | _ => none
  cells := w

local elab "exposeK11SpecCut" : tactic => withMainContext do
  let_expr Eq _ lhs rhs := ← getMainTarget | throwError "expected a cursor equality"
  let reduced ← withTransparency .all (exposeCutScrutinee lhs)
  let goal ← (← getMainGoal).change (← mkEq reduced rhs)
  replaceMainGoal [goal]

/-- Expected K11 source-cursor groups for lane `(r, t)` in an `n`-rank launch. -/
def k11ExpectedGroups (threads : Nat) (n r t : Nat) : List BarrierGroup :=
  let a := laneAgent r t
  let ctaEvents : List BarrierGroup :=
    [(⟨a, .bump ⟨phase r, .add, 1, .atomic .cta .release⟩, .noValue⟩, []),
     (⟨a, .wait (phase r) .ge threads (.atomic .cta .acquire), .noValue⟩, [])]
  if t < n then
    [(w0 r t, [s1 r t]), (w1 r t, [s0 r t])] ++ ctaEvents
  else
    ctaEvents

/-- Full per-lane group sequence: stream entry, K11 source cursor, post-K11 marker. -/
def laneFullGroups (threads : Nat) (n r t : Nat) : List BarrierGroup :=
  [(entryEmission r t, [])] ++ k11ExpectedGroups threads n r t ++ [(postEmission r t, [])]


local macro "runK11SpecCut" "[" active:term "," whole:term "," condition:term ","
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
      operandNat, operandValue, scalarOperand', pointerAddr, scalarNat, guard, if_true, true_and,
      and_true, Option.pure_def, Bind.bind, Option.bind, Option.map, Functor.map, Option.map_some,
      symmAt, ($active), BlockState.setReg_same]
    try simp (config := {maxSteps := 800000}) (disch := decide) only [CallSite.operandType,
      quotedName', scalarLanes', ($active), symmAt, peerIndex', dif_pos, cast_eq, Region.cast,
      Tile.bop_data, NumericDType.add, NumericDType.sub, sub_self, add_zero, Tile.ptrAdd_data,
      Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex, zero_add, homeFlag', peerFlag',
      etaPeerFlag', AccessibleAt, Accessible, or_true, String.reduceBEq, scalarOperand', MemCell.of,
      MemCell.readAs, List.find?, Option.bind, Bind.bind, Option.map, Functor.map, Option.pure_def,
      BlockState.setReg_same, BlockState.setReg_ne_name, List.isEmpty_nil, if_true, guard,
      true_and, and_true]
  try simp only [($tileCondition), scalarLanes', List.all_cons, List.all_nil, stmtWriteFreeBool,
    Bool.and_true, Bool.true_and, SiteEvent.emission, Option.map_none,
    Option.getD_none, guard, if_true, Option.pure_def, Bind.bind, Option.bind]
  exposeK11SpecCut))

set_option maxRecDepth 64000 in
set_option maxHeartbeats 4000000 in
set_option linter.unusedSimpArgs false in
private theorem k11Cuts_active (threads : Nat) (n : Nat) (r : Fin n) (t : Fin threads) (active : t.val < n)
    (s₀ : BlockState) :
    cursorCuts (sourceArgs threads n r.val t.val) (barrierAt "flag" r.val r.val n).start s₀ 4 =
      some (k11ExpectedGroups threads n r.val t.val) := by
  have condition :
      (Tile.cop ComparableDType.nat.lt Broadcast.nil (Tile.scalar t.val) (Tile.scalar n)).data PUnit.unit =
        Bool.true := decide_eq_true active
  have tileCondition :
      (Tile.cop ComparableDType.nat.lt Broadcast.nil ⟨fun _ => t.val⟩ ⟨fun _ => n⟩).data PUnit.unit =
        Bool.true := condition
  have whole : (barrierAt "flag" r.val r.val n).wholeSimt = Bool.true := by rfl'
  simp only [k11ExpectedGroups, active, if_true, List.cons_append, List.nil_append,
    w0, s1, w1, s0, VeriTile.Tests.E2ReadsFromDetermined.thr,
    VeriTile.Tests.E2ReadsFromDetermined.sysM, laneAgent, Stream.lane, phase, flag]
  iterate 4
    rw [cursorCuts]
    generalize contEq : cursorCuts = continuation
    runK11SpecCut [active, whole, condition, tileCondition]
    rw [← contEq]
    clear contEq continuation
  rw [cursorCuts]
  runK11SpecCut [active, whole, condition, tileCondition]
  rw [Nat.one_mul]
  rfl'

set_option maxRecDepth 64000 in
set_option maxHeartbeats 1000000 in
set_option linter.unusedSimpArgs false in
private theorem k11Cuts_inactive (threads : Nat) (n : Nat) (r : Fin n) (t : Fin threads) (inactive : ¬ t.val < n)
    (s₀ : BlockState) :
    cursorCuts (sourceArgs threads n r.val t.val) (barrierAt "flag" r.val r.val n).start s₀ 2 =
      some (k11ExpectedGroups threads n r.val t.val) := by
  have condition :
      (Tile.cop ComparableDType.nat.lt Broadcast.nil (Tile.scalar t.val) (Tile.scalar n)).data PUnit.unit =
        Bool.false := decide_eq_false inactive
  have whole : (barrierAt "flag" r.val r.val n).wholeSimt = Bool.true := by rfl'
  simp only [cursorCuts, Cursor.prepare, Body.start, whole, sourceArgs, laneArgs, Agent.cta?,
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
    Option.bind, List.map_cons, List.map_nil, List.nil_append, List.cons_append,
    List.all_cons, List.all_nil, stmtWriteFreeBool, Bool.and_true, Bool.true_and,
    SiteEvent.emission, Option.map_none, Option.getD_none]
  simp only [Nat.one_mul, k11ExpectedGroups, inactive, if_false, laneAgent, Stream.lane, phase]
  rfl'

/-- For every rank count `n`, every rank `r : Fin n`, every lane `t : Fin threads`
(active or inactive), and every initial local `BlockState` `s₀`, the actual quoted
`barrierAt` source cursor emits write-free segments and exactly `k11ExpectedGroups threads n r.val t.val`. -/
theorem k11Cuts_source (threads : Nat) (n : Nat) (r : Fin n) (t : Fin threads) (s₀ : BlockState) :
    cursorCuts (sourceArgs threads n r.val t.val) (barrierAt "flag" r.val r.val n).start s₀
      (if t.val < n then 4 else 2) = some (k11ExpectedGroups threads n r.val t.val) := by
  split
  · next h => exact k11Cuts_active threads n r t h s₀
  · next h => exact k11Cuts_inactive threads n r t h s₀

#axiomsClean sourceArgs_byteRangeRespects
#print_trust_assumptions sourceArgs_byteRangeRespects
#axiomsClean K11CursorReachable.validWork
#print_trust_assumptions K11CursorReachable.validWork
#axiomsClean K11CursorReachable.readFree
#print_trust_assumptions K11CursorReachable.readFree
#axiomsClean checkedRoster
#print_trust_assumptions checkedRoster
#axiomsClean k11CtaRoster_eq_checkedRoster
#print_trust_assumptions k11CtaRoster_eq_checkedRoster
#axiomsClean k11Cuts_active
#print_trust_assumptions k11Cuts_active
#axiomsClean k11Cuts_inactive
#print_trust_assumptions k11Cuts_inactive
#axiomsClean k11Cuts_source
#print_trust_assumptions k11Cuts_source

end VeriTile.Bench.T05.Symbolic
