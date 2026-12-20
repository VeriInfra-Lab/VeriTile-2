import VeriTile.Staging.Dist.SegmentSpec
import VeriTile.Dist.Event.Access
import VeriTile.Dist.Judgment
import VeriTile.Dist.SegmentBridge
import VeriTile.Dist.Frontend.TritonDist.Segments

/-! Bridge from composed Triton-distributed bodies to the signed S3 program.
This is the one staging module that kernel transcriptions may import while
the S3 execution types live in staging (decision Q1 of #82, gate #704).
Main frontend modules depend only on S1/S2, never on this bridge. -/

namespace VeriTile.Dist.Frontend.TritonDist

open VeriTile.Triton

/-- The one construction of an `AccessValue.update` payload under the front
end (#696). Mutation tests of the S3 bridge target this definition. -/
def AtomicOp.toValue (op : AtomicOp) : AccessValue := .update op.apply

def SiteEvent.emission (a : Agent) : SiteEvent → Emission
  | .mk event store => ⟨a, event, store.map AccessValue.store |>.getD .noValue⟩
  | .ldAcquire wait => ⟨a, wait.event, .noValue⟩
  | .threadZero c event => ⟨.thread c 0 0, event, .noValue⟩
  | .atomic addr mode op => ⟨a, .access .update addr mode, op.toValue⟩

private noncomputable def enterDist (args : LaunchArgs) (pc : Cursor) (σ : DistState) :
    Option DistState := do
  if pc.returned.isNone then return σ
  let entered ← pc.enter (σ.view args.agent)
  return σ.setView args.agent entered

private noncomputable def prepareIn (args : LaunchArgs) (pc : Cursor) (σ : DistState) :
    Option CutResult := do
  guard args.agent.cta?.isSome
  guard (σ.numRanks = args.numRanks)
  pc.prepare args (σ.view args.agent)

/-- Build the segment selected by the same preparation that produces its
next event. A failed projection has a failed run. The signed Next type has
no error case, and Step tests the run before taking the continuation. -/
noncomputable def agentProgram (args : LaunchArgs) : AgentProgram Cursor where
  segment pc := {
    agent := args.agent
    run := fun σ => do
      let cut ← prepareIn args pc σ
      let start ← enterDist args pc σ
      (Segment.ofStmts args.agent cut.evaluated.code).run start
    reads := fun σ => match prepareIn args pc σ, enterDist args pc σ with
      | some cut, some start => (Segment.ofStmts args.agent cut.evaluated.code).reads start
      | _, _ => ∅
    writes := fun σ => match prepareIn args pc σ, enterDist args pc σ with
      | some cut, some start => (Segment.ofStmts args.agent cut.evaluated.code).writes start
      | _, _ => ∅ }
  next pc σ := match (prepareIn args pc σ).bind (·.next) with
    | none => .finish
    | some (group, rest) =>
      .emitGroup (group.head.emission args.agent) (group.tail.map (·.emission args.agent))
        (rest.resume group)

/-- True when `(r, off)` maps under `args.agent` to a cell declared `.nvshmem`
in `args.signalRegion` (`#1577` item 1). -/
private def isNvshmemSignalCell (args : LaunchArgs) (r : RegionName) (off : Nat) : Bool :=
  match args.signalRegion (ViewName.address args.agent r off) with
  | some (.nvshmem _) => Bool.true
  | _ => Bool.false

private noncomputable def maskActiveBool {d : TileDType} {sh : TileShape}
    (mask : MaskOpt d sh) (s : BlockState) : TileIndex sh → Bool :=
  match mask with
  | .none => fun _ => Bool.true
  | .mask m | .maskOther m _ =>
    match evalOp m s with
    | some v => fun i => v.data i
    | none => fun _ => Bool.false

private noncomputable def accessCellsNoNvshmem {d : TileDType} {sh : TileShape}
    (args : LaunchArgs) (mem : MemAccess d sh) (s : BlockState)
    (active : TileIndex sh → Bool) : Bool :=
  match mem with
  | .region r off =>
    match evalOp off s with
    | some offs =>
      (TileShape.allIndices sh).all fun i =>
        !active i || !isNvshmemSignalCell args (Region.cast r) (offs.data i)
    | none => Bool.true
  | .ptr p =>
    match evalOp p s with
    | some ps =>
      (TileShape.allIndices sh).all fun i =>
        !active i || !isNvshmemSignalCell args (ps.data i).1 (ps.data i).2
    | none => Bool.true
  | .blockPtr p bc =>
    match evalOp p s with
    | some ps =>
      (TileShape.allIndices sh).all fun i =>
        !active i || !(ps.data i).inBounds (TileShape.indexToList sh i) bc ||
          !isNvshmemSignalCell args (ps.data i).region
            ((ps.data i).address (TileShape.indexToList sh i))
    | none => Bool.true

set_option maxHeartbeats 1600000 in
/-- Computable `Bool` mirror of `opReads`: true iff no cell read by `evalOp e s`
lies in a declared `.nvshmem` signal region of `args.signalRegion`. -/
private noncomputable def opNoNvshmem (args : LaunchArgs) :
    {d : TileDType} → {sh : TileShape} → Op d sh → BlockState → Bool
  | _, _, .const _, _ => Bool.true
  | _, _, .constFloat _ _, _ => Bool.true
  | _, _, .constNat _, _ => Bool.true
  | _, _, .constInt _, _ => Bool.true
  | _, _, .constBool _, _ => Bool.true
  | _, _, .negInf, _ => Bool.true
  | _, _, .programId _, _ => Bool.true
  | _, _, .numPrograms _, _ => Bool.true
  | _, _, .ref _ _ _, _ => Bool.true
  | _, _, .arange _, _ => Bool.true
  | _, _, .philox4x32 _ _ _ seed c0 c1 c2 c3, s =>
      opNoNvshmem args seed s && opNoNvshmem args c0 s && opNoNvshmem args c1 s &&
        opNoNvshmem args c2 s && opNoNvshmem args c3 s
  | _, _, .uniform32 word, s => opNoNvshmem args word s
  | _, _, .rand _ seed offsets, s => opNoNvshmem args seed s && opNoNvshmem args offsets s
  | _, _, .randTensor _ seed offsets, s => opNoNvshmem args seed s && opNoNvshmem args offsets s
  | _, _, .broadcast e _, s => opNoNvshmem args e s
  | _, _, .full _ e, s => opNoNvshmem args e s
  | _, _, .withPrecision _ _ e, s => opNoNvshmem args e s
  | _, _, .castFloat _ _ e, s => opNoNvshmem args e s
  | _, _, .castNatToInt e, s => opNoNvshmem args e s
  | _, _, .negFloat _ e, s => opNoNvshmem args e s
  | _, _, .absFloat _ e, s => opNoNvshmem args e s
  | _, _, .floatToInt _ _ _ e, s => opNoNvshmem args e s
  | _, _, .floatToNat _ _ _ e, s => opNoNvshmem args e s
  | _, _, .castIntToNat e, s => opNoNvshmem args e s
  | _, _, .castRealToInt8 e, s => opNoNvshmem args e s
  | _, _, .decodeFloat8E5 _ e, s => opNoNvshmem args e s
  | _, _, .add _ _ a b, s => opNoNvshmem args a s && opNoNvshmem args b s
  | _, _, .sub _ _ a b, s => opNoNvshmem args a s && opNoNvshmem args b s
  | _, _, .mul _ _ a b, s => opNoNvshmem args a s && opNoNvshmem args b s
  | _, _, .div _ _ a b, s => opNoNvshmem args a s && opNoNvshmem args b s
  | _, _, .divRN _ a b, s => opNoNvshmem args a s && opNoNvshmem args b s
  | _, _, .natRequire a b, s => opNoNvshmem args a s && opNoNvshmem args b s
  | _, _, .intRequire a b, s => opNoNvshmem args a s && opNoNvshmem args b s
  | _, _, .floorDiv _ _ a b, s => opNoNvshmem args a s && opNoNvshmem args b s
  | _, _, .mod _ _ a b, s => opNoNvshmem args a s && opNoNvshmem args b s
  | _, _, .bitAnd _ a b, s => opNoNvshmem args a s && opNoNvshmem args b s
  | _, _, .bitOr _ a b, s => opNoNvshmem args a s && opNoNvshmem args b s
  | _, _, .bitXor _ a b, s => opNoNvshmem args a s && opNoNvshmem args b s
  | _, _, .shiftLeft _ a b, s => opNoNvshmem args a s && opNoNvshmem args b s
  | _, _, .shiftRight _ a b, s => opNoNvshmem args a s && opNoNvshmem args b s
  | _, _, .exp a, s => opNoNvshmem args a s
  | _, _, .libdeviceExp a, s => opNoNvshmem args a s
  | _, _, .libdeviceLog a, s => opNoNvshmem args a s
  | _, _, .libdeviceExpm1 a, s => opNoNvshmem args a s
  | _, _, .libdeviceTanh a, s => opNoNvshmem args a s
  | _, _, .libdeviceLog1p a, s => opNoNvshmem args a s
  | _, _, .exp2 a, s => opNoNvshmem args a s
  | _, _, .log a, s => opNoNvshmem args a s
  | _, _, .log2 a, s => opNoNvshmem args a s
  | _, _, .sigmoid a, s => opNoNvshmem args a s
  | _, _, .sqrt a, s => opNoNvshmem args a s
  | _, _, .sqrtRN a, s => opNoNvshmem args a s
  | _, _, .rsqrt a, s => opNoNvshmem args a s
  | _, _, .libdeviceRsqrt a, s => opNoNvshmem args a s
  | _, _, .tanh a, s => opNoNvshmem args a s
  | _, _, .sin a, s => opNoNvshmem args a s
  | _, _, .cos a, s => opNoNvshmem args a s
  | _, _, .tan a, s => opNoNvshmem args a s
  | _, _, .atan a, s => opNoNvshmem args a s
  | _, _, .cosh a, s => opNoNvshmem args a s
  | _, _, .sinh a, s => opNoNvshmem args a s
  | _, _, .erf a, s => opNoNvshmem args a s
  | _, _, .minPosInf a, s => opNoNvshmem args a s
  | _, _, .lt _ _ a b, s => opNoNvshmem args a s && opNoNvshmem args b s
  | _, _, .le _ _ a b, s => opNoNvshmem args a s && opNoNvshmem args b s
  | _, _, .eq _ _ a b, s => opNoNvshmem args a s && opNoNvshmem args b s
  | _, _, .gt _ _ a b, s => opNoNvshmem args a s && opNoNvshmem args b s
  | _, _, .ge _ _ a b, s => opNoNvshmem args a s && opNoNvshmem args b s
  | _, _, .ne _ _ a b, s => opNoNvshmem args a s && opNoNvshmem args b s
  | _, _, .boolAnd _ a b, s => opNoNvshmem args a s && opNoNvshmem args b s
  | _, _, .boolOr _ a b, s => opNoNvshmem args a s && opNoNvshmem args b s
  | _, _, .boolNot a, s => opNoNvshmem args a s
  | _, _, .max2 _ a b, s => opNoNvshmem args a s && opNoNvshmem args b s
  | _, _, .maximumFloat _ _ a b, s => opNoNvshmem args a s && opNoNvshmem args b s
  | _, _, .minimumFloat _ _ a b, s => opNoNvshmem args a s && opNoNvshmem args b s
  | _, _, .pow _ a b, s => opNoNvshmem args a s && opNoNvshmem args b s
  | _, _, .libdevicePowi _ a b, s => opNoNvshmem args a s && opNoNvshmem args b s
  | _, _, .where c a b, s => opNoNvshmem args c s && opNoNvshmem args a s && opNoNvshmem args b s
  | _, _, .ite c a b, s => opNoNvshmem args c s && opNoNvshmem args a s && opNoNvshmem args b s
  | _, _, .reduceMin _ _ a, s => opNoNvshmem args a s
  | _, _, .reduceMax _ _ a, s => opNoNvshmem args a s
  | _, _, .reduceMaxNat _ _ a, s => opNoNvshmem args a s
  | _, _, .reduceMaxInt _ _ a, s => opNoNvshmem args a s
  | _, _, .reduceSum _ _ a, s => opNoNvshmem args a s
  | _, _, .reduceSumInt _ _ a, s => opNoNvshmem args a s
  | _, _, .reduceSumBool _ _ a, s => opNoNvshmem args a s
  | _, _, .reduceSumTyped _ _ _ a, s => opNoNvshmem args a s
  | _, _, .reduceMaxTyped _ _ _ a, s => opNoNvshmem args a s
  | _, _, .scan _ _ _ a, s => opNoNvshmem args a s
  | _, _, .argMax _ a, s => opNoNvshmem args a s
  | _, _, .argMaxInt _ a, s => opNoNvshmem args a s
  | _, _, .argMaxTyped _ _ a _, s => opNoNvshmem args a s
  | _, _, .indexedMaxValue _ _ a, s => opNoNvshmem args a s
  | _, _, .argMin _ a, s => opNoNvshmem args a s
  | _, _, .sort _ a, s => opNoNvshmem args a s
  | _, _, .dot a b _, s => opNoNvshmem args a s && opNoNvshmem args b s
  | _, _, .dotAcc _ _ _ a b acc _, s =>
      opNoNvshmem args a s && opNoNvshmem args b s && opNoNvshmem args acc s
  | _, _, .dotTyped _ _ _ a b _, s => opNoNvshmem args a s && opNoNvshmem args b s
  | _, _, .dotInt a b _, s => opNoNvshmem args a s && opNoNvshmem args b s
  | _, _, .transpose a, s => opNoNvshmem args a s
  | _, _, .reshape _ a, s => opNoNvshmem args a s
  | _, _, .remap _ _ a, s => opNoNvshmem args a s
  | _, _, .join a b, s => opNoNvshmem args a s && opNoNvshmem args b s
  | _, _, .split _ a, s => opNoNvshmem args a s
  | _, _, .expandDim _ a, s => opNoNvshmem args a s
  | _, _, .ptrBase _, _ => Bool.true
  | _, _, .ptrAdd _ ptr off, s => opNoNvshmem args ptr s && opNoNvshmem args off s
  | _, _, .ptrSub _ ptr off, s => opNoNvshmem args ptr s && opNoNvshmem args off s
  | _, _, .makeBlockPtr _ _ _ _ _ _, _ => Bool.true
  | _, _, .makeBlockPtrDyn _ base _ _ _ _, s => opNoNvshmem args base s
  | _, _, .makeBlockPtrDynOffsets _ base _ _ _ offsets, s =>
      let rec goOffsets : List (Op .nat []) → Bool
        | [] => Bool.true
        | o :: rest => opNoNvshmem args o s && goOffsets rest
      opNoNvshmem args base s && goOffsets offsets
  | _, _, .makeBlockPtrDynMetadata _ base _ _ strides offsets, s =>
      let rec goStrides : List (Op .nat []) → Bool
        | [] => Bool.true
        | o :: rest => opNoNvshmem args o s && goStrides rest
      let rec goMetaOffsets : List (Op .nat []) → Bool
        | [] => Bool.true
        | o :: rest => opNoNvshmem args o s && goMetaOffsets rest
      opNoNvshmem args base s && goStrides strides && goMetaOffsets offsets
  | _, _, .advanceBlockPtr ptr _, s => opNoNvshmem args ptr s
  | _, _, .advanceBlockPtrDyn ptr deltas, s =>
      let rec goDeltas : List (Op .int []) → Bool
        | [] => Bool.true
        | o :: rest => opNoNvshmem args o s && goDeltas rest
      opNoNvshmem args ptr s && goDeltas deltas
  | _, _, .load _ mem mask _, s =>
      (match mem with
        | .region _ off => opNoNvshmem args off s
        | .ptr ptr => opNoNvshmem args ptr s
        | .blockPtr ptr _ => opNoNvshmem args ptr s) &&
      (match mask with
        | .none => Bool.true
        | .mask m => opNoNvshmem args m s
        | .maskOther m other => opNoNvshmem args m s && opNoNvshmem args other s) &&
      accessCellsNoNvshmem args mem s (maskActiveBool mask s)
  | _, _, .natToReal a, s => opNoNvshmem args a s
  | _, _, .intToReal a, s => opNoNvshmem args a s

private noncomputable def memReadsNoNvshmem {d : TileDType} {sh : TileShape}
    (args : LaunchArgs) (mem : MemAccess d sh) (s : BlockState) : Bool :=
  match mem with
  | .region _ off => opNoNvshmem args off s
  | .ptr p => opNoNvshmem args p s
  | .blockPtr p _ => opNoNvshmem args p s

private noncomputable def maskReadsNoNvshmem {d : TileDType} {sh : TileShape}
    (args : LaunchArgs) (mask : MaskOpt d sh) (s : BlockState) : Bool :=
  match mask with
  | .none => Bool.true
  | .mask m => opNoNvshmem args m s
  | .maskOther m _ => opNoNvshmem args m s

private noncomputable def extraReadsNoNvshmem {d : TileDType} {sh : TileShape}
    (args : LaunchArgs) (extra : Option (Op d sh)) (s : BlockState) : Bool :=
  match extra with
  | none => Bool.true
  | some x => opNoNvshmem args x s

mutual

private noncomputable def stmtNoNvshmem (args : LaunchArgs) : Stmt → BlockState → Bool
  | .assign _ _ _ e, s => opNoNvshmem args e s
  | .store _ _ mem val mask, s =>
      memReadsNoNvshmem args mem s && opNoNvshmem args val s &&
        maskReadsNoNvshmem args mask s &&
        accessCellsNoNvshmem args mem s (maskActiveBool mask s)
  | .atomicAdd _ _ mem val mask, s =>
      memReadsNoNvshmem args mem s && opNoNvshmem args val s &&
        maskReadsNoNvshmem args mask s &&
        accessCellsNoNvshmem args mem s (maskActiveBool mask s)
  | .atomicRMW _ _ _ mem input extra mask _, s =>
      memReadsNoNvshmem args mem s && opNoNvshmem args input s &&
        extraReadsNoNvshmem args extra s && maskReadsNoNvshmem args mask s &&
        accessCellsNoNvshmem args mem s (maskActiveBool mask s)
  | .forLoop idx n body, s => loopNoNvshmem args idx 0 n body s
  | .forRange idx start stop step body, s => rangeNoNvshmem args idx start stop step body s
  | .forRangeDyn idx start stop step body, s =>
      opNoNvshmem args start s && opNoNvshmem args stop s && opNoNvshmem args step s &&
        match evalOp start s, evalOp stop s, evalOp step s with
        | some a, some b, some c =>
            rangeNoNvshmem args idx (a.data PUnit.unit) (b.data PUnit.unit) (c.data PUnit.unit) body s
        | _, _, _ => Bool.true
  | .forRangeInt idx start stop step body, s =>
      opNoNvshmem args start s && opNoNvshmem args stop s && opNoNvshmem args step s &&
        match evalOp start s, evalOp stop s, evalOp step s with
        | some a, some b, some c =>
            rangeIntNoNvshmem args idx (a.data PUnit.unit) (b.data PUnit.unit) (c.data PUnit.unit) body s
        | _, _, _ => Bool.true
  | .ifThen c body, s =>
      opNoNvshmem args c s &&
        match evalOp c s with
        | some vc => if vc.data PUnit.unit then stmtsNoNvshmem args body s else Bool.true
        | none => Bool.true
  | .ifThenElse c tb eb, s =>
      opNoNvshmem args c s &&
        match evalOp c s with
        | some vc => if vc.data PUnit.unit then stmtsNoNvshmem args tb s else stmtsNoNvshmem args eb s
        | none => Bool.true
  termination_by st _ => (sizeOf st, 0)
  decreasing_by
    all_goals simp_wf
    all_goals (try omega)
    all_goals (have : 0 < sizeOf idx := by cases idx; simp)
    all_goals omega

private noncomputable def stmtsNoNvshmem (args : LaunchArgs) : List Stmt → BlockState → Bool
  | [], _ => Bool.true
  | [st], s => stmtNoNvshmem args st s
  | st :: next :: rest, s =>
      stmtNoNvshmem args st s &&
        match stepStmt st s with
        | some s' => stmtsNoNvshmem args (next :: rest) s'
        | none => Bool.true
  termination_by l _ => (sizeOf l, 0)
  decreasing_by all_goals (simp_wf; omega)

private noncomputable def loopNoNvshmem (args : LaunchArgs) (idx : RegName) (start n : Nat)
    (body : List Stmt) (s : BlockState) : Bool :=
  if start < n then
    stmtsNoNvshmem args body (s.setReg idx .nat [] (Tile.scalar start)) &&
      match stepStmts body (s.setReg idx .nat [] (Tile.scalar start)) with
      | some s' => loopNoNvshmem args idx (start + 1) n body s'
      | none => Bool.true
  else Bool.true
  termination_by (sizeOf body + 1, n - start)
  decreasing_by all_goals omega

private noncomputable def rangeNoNvshmem (args : LaunchArgs) (idx : RegName) (cur stop step : Nat)
    (body : List Stmt) (s : BlockState) : Bool :=
  if step = 0 then Bool.true
  else if cur < stop then
    stmtsNoNvshmem args body (s.setReg idx .nat [] (Tile.scalar cur)) &&
      match stepStmts body (s.setReg idx .nat [] (Tile.scalar cur)) with
      | some s' => rangeNoNvshmem args idx (cur + step) stop step body s'
      | none => Bool.true
  else Bool.true
  termination_by (sizeOf body + 1, stop - cur)
  decreasing_by all_goals omega

private noncomputable def rangeIntNoNvshmem (args : LaunchArgs) (idx : RegName)
    (cur stop : Int) (step : Nat) (body : List Stmt) (s : BlockState) : Bool :=
  if step = 0 then Bool.true
  else if cur < stop then
    stmtsNoNvshmem args body (s.setReg idx .int [] (Tile.scalar cur)) &&
      match stepStmts body (s.setReg idx .int [] (Tile.scalar cur)) with
      | some s' => rangeIntNoNvshmem args idx (cur + step) stop step body s'
      | none => Bool.true
  else Bool.true
  termination_by (sizeOf body + 1, (stop - cur).toNat)
  decreasing_by all_goals omega

end

private noncomputable def stepStmtFast : Stmt → BlockState → Option BlockState
  | .assign dtype shape name op, state => do
    let value ← evalOp op state
    return state.setReg name dtype shape value
  | .store dtype [] (.region region offset) op .none, state => do
    let value ← evalOp op state
    let offset ← evalOp offset state
    return state.writeMemTyped dtype (Region.cast region) (offset.data PUnit.unit)
      (value.data PUnit.unit)
  | .store dtype [] (.ptr ptr) op .none, state => do
    let value ← evalOp op state
    let address := (← evalOp ptr state).data PUnit.unit
    return state.writeMemTyped dtype address.1 address.2 (value.data PUnit.unit)
  | stmt, state => stepStmt stmt state

/-- Structurally recursive fast-path for `stmtsNoNvshmem` so kernel reduction (`rfl'`)
evaluates empty segments, assignments, loads, and stores without unfolding the
well-founded fixed point of `stmtNoNvshmem`. -/
private noncomputable def stmtNoNvshmemFast (args : LaunchArgs) : Stmt → BlockState → Bool
  | .assign _ _ _ e, s => opNoNvshmem args e s
  | .store _ _ mem val mask, s =>
      memReadsNoNvshmem args mem s && opNoNvshmem args val s &&
        maskReadsNoNvshmem args mask s &&
        accessCellsNoNvshmem args mem s (maskActiveBool mask s)
  | st, s => stmtNoNvshmem args st s

private noncomputable def stmtsNoNvshmemFast (args : LaunchArgs) : List Stmt → BlockState → Bool
  | [], _ => Bool.true
  | [st], s => stmtNoNvshmemFast args st s
  | st :: next :: rest, s =>
      stmtNoNvshmemFast args st s &&
        match stepStmtFast st s with
        | some s' => stmtsNoNvshmemFast args (next :: rest) s'
        | none => Bool.true

/-- A finite projection of a closed path. A bound counts cuts, rather than
ordinary statements. Paths that need a runtime event return or an indivisible
multi-event group use the cursor program. Refuses any upstream `tl.store` /
`tl.load` accessing a declared `.nvshmem` signal word (`#1577` item 1, Option 1B). -/
private noncomputable def projectFlatGo (args : LaunchArgs) :
    Nat → Cursor → BlockState → Option (List (Stmt ⊕ SiteEvent))
  | 0, pc, state => do
    let prepared ← pc.prepare args state
    let entered ← pc.enter state
    guard (stmtsNoNvshmemFast args prepared.evaluated.code entered)
    guard prepared.next.isNone
    return prepared.evaluated.code.map Sum.inl
  | remaining + 1, pc, state => do
    let prepared ← pc.prepare args state
    let entered ← pc.enter state
    guard (stmtsNoNvshmemFast args prepared.evaluated.code entered)
    let code := prepared.evaluated.code.map Sum.inl
    match prepared.next with
    | none => return code
    | some (group, rest) =>
      guard (group.tail.isEmpty && group.readLane.isNone)
      let suffix ← projectFlatGo args remaining rest prepared.evaluated.state
      return code ++ [.inr group.head] ++ suffix

/-- Project the same path as `projectFlat`, keeping source tags at their
original statement or emission index. -/
noncomputable def projectFlatSites (args : LaunchArgs)
    (cuts : Nat) (pc : Cursor) (state : BlockState) : Option (List (Stmt ⊕ SiteEvent)) := do
  let c ← args.agent.cta?
  projectFlatGo args cuts pc { state with pids := DistState.programIds c.pid }

noncomputable def projectFlat (args : LaunchArgs)
    (cuts : Nat) (pc : Cursor) (state : BlockState) : Option (List (Stmt ⊕ Emission)) :=
  (projectFlatSites args cuts pc state).map (List.map (Sum.map id (SiteEvent.emission args.agent)))

/-- A rank agent has no enclosing CTA (`Agent.cta? (.rank r) = none`), so
`agentProgram` never runs a segment for a rank agent (#881). -/
theorem agentProgram_run_rank (args : LaunchArgs) (r : Rank) (h : args.agent = .rank r)
    (pc : Cursor) (σ : DistState) :
    ((agentProgram args).segment pc).run σ = none := by
  simp [agentProgram, prepareIn, h, Agent.cta?]

/-- A rank agent has no enclosing CTA (`Agent.cta? (.rank r) = none`), so
`projectFlat` returns `none` on a rank agent (#881). -/
theorem projectFlat_rank (args : LaunchArgs) (r : Rank) (h : args.agent = .rank r)
    (cuts : Nat) (pc : Cursor) (state : BlockState) :
    projectFlat args cuts pc state = none := by
  simp [projectFlat, projectFlatSites, h, Agent.cta?]

#print axioms agentProgram_run_rank
#print axioms projectFlat_rank

/-- A source-tagged spin and its emitted wait occupy the same flat index.
The tagged result determines the flat entry. Its word is the evaluated
spin operand, including any view and offset. -/
def FlatLdAcquireWaitsPlain : Prop :=
  ∀ {args : LaunchArgs} {cuts : Nat} {pc : Cursor} {state : BlockState}
    {sites : List (Stmt ⊕ SiteEvent)}
    {i : Nat} {wait : LanguageExtra.LdAcquireWait},
    projectFlatSites args cuts pc state = some sites →
    sites[i]? = some (.inr (.ldAcquire wait)) →
    ∃ emission : Emission,
      (projectFlat args cuts pc state).bind (·[i]?) = some (.inr emission) ∧
      emission.event.acquireOf? = some (.word wait.addr, .plain) ∧
      (.load, wait.addr, .plain) ∈ emission.event.accesses

theorem projectFlat_ldAcquire_plain : FlatLdAcquireWaitsPlain := by
  unfold FlatLdAcquireWaitsPlain
  intro args cuts pc state sites i wait hs hi
  refine ⟨(SiteEvent.ldAcquire wait).emission args.agent, ?_, rfl, List.Mem.head []⟩
  simp [projectFlat, hs, List.getElem?_map, hi]

theorem projectFlat_ldAcquire_noSync {args : LaunchArgs} {cuts : Nat} {pc : Cursor} {state : BlockState}
    {sites : List (Stmt ⊕ SiteEvent)}
    {i : Nat} {wait : LanguageExtra.LdAcquireWait}
    (hs : projectFlatSites args cuts pc state = some sites)
    (hi : sites[i]? = some (.inr (.ldAcquire wait)))
    (reach : ShmemReach) (addr : Addr) (writer : Agent × Event) :
    ∃ emission : Emission,
      (projectFlat args cuts pc state).bind (·[i]?) = some (.inr emission) ∧
      emission.event.acquireOf? = some (.word wait.addr, .plain) ∧
      ¬ SyncEdge reach addr writer (emission.actor, emission.event) := by
  obtain ⟨emission, hat, hmode, _⟩ := projectFlat_ldAcquire_plain hs hi
  exact ⟨emission, hat, hmode, not_syncEdge_of_plain (Or.inr hmode)⟩

/-- The plain read conflicts with a write to the same word, in particular
with an NVSHMEM signal. The conclusion exposes the plain load. -/
theorem projectFlat_ldAcquire_conflict {args : LaunchArgs} {cuts : Nat} {pc : Cursor} {state : BlockState}
    {sites : List (Stmt ⊕ SiteEvent)}
    {i : Nat} {wait : LanguageExtra.LdAcquireWait}
    (hs : projectFlatSites args cuts pc state = some sites)
    (hi : sites[i]? = some (.inr (.ldAcquire wait)))
    {writer : Agent × Event} {kind : AccessKind} {mode : Mode}
    (hwrite : (kind, wait.addr, mode) ∈ writer.2.accesses) (hw : kind.writes = Bool.true) :
    ∃ emission : Emission,
      (projectFlat args cuts pc state).bind (·[i]?) = some (.inr emission) ∧
      (.load, wait.addr, .plain) ∈ emission.event.accesses ∧
      Conflict (emission.actor, emission.event) writer := by
  obtain ⟨emission, hat, _, hread⟩ := projectFlat_ldAcquire_plain hs hi
  exact ⟨emission, hat, hread, conflict_of_plain hread hwrite (Or.inr hw)⟩

#print axioms projectFlat_ldAcquire_plain
#print axioms projectFlat_ldAcquire_noSync
#print axioms projectFlat_ldAcquire_conflict

/-- Compare the termination or the complete group issued by two steps with
different continuation representations. -/
def sameIssue {P Q : Type} : Next P → Next Q → Prop
  | .finish, .finish => True
  | .emitGroup e es _, .emitGroup f fs _ => e = f ∧ es = fs
  | _, _ => False

private theorem view_pids {a : Agent} {c : Cta} (σ : DistState)
    (h : a.cta? = some c) : (σ.view a).pids = DistState.programIds c.pid := by
  cases a with
  | rank r => simp [Agent.cta?] at h
  | cta c' =>
    cases h
    rfl
  | group c' g => exact DistState.subView_pids σ h
  | thread c' g t => exact DistState.subView_pids σ h

private theorem maskActiveBool_iff {d : TileDType} {sh : TileShape}
    (mask : MaskOpt d sh) (s : BlockState) (i : TileIndex sh) :
    maskActiveBool mask s i = Bool.true ↔ mask.Active s i := by
  cases mask with
  | none => simp [maskActiveBool, MaskOpt.Active]
  | mask m | maskOther m _ =>
    simp only [maskActiveBool, MaskOpt.Active]
    cases h : evalOp m s with
    | none => simp
    | some v => simp

private theorem all_allIndices_iff {sh : TileShape} {p : TileIndex sh → Bool} :
    ((TileShape.allIndices sh).all p = Bool.true) ↔ ∀ i : TileIndex sh, p i = Bool.true := by
  simp [List.all_eq_true, TileShape.mem_allIndices]

private theorem accessCellsNoNvshmem_iff {d : TileDType} {sh : TileShape}
    (args : LaunchArgs) (mem : MemAccess d sh) (s : BlockState) (mask : MaskOpt d sh) :
    accessCellsNoNvshmem args mem s (maskActiveBool mask s) = Bool.true ↔
      ∀ c ∈ accessCells mem s (mask.Active s), isNvshmemSignalCell args c.1 c.2 = Bool.false := by
  cases mem with
  | region r off =>
    simp only [accessCellsNoNvshmem, accessCells, Set.mem_setOf_eq]
    cases h : evalOp off s with
    | none => simp
    | some offs =>
      rw [all_allIndices_iff]
      constructor
      · intro hall c ⟨offs', h', i, hact, hc⟩
        have heq : offs = offs' := Option.some.inj h'
        subst heq; subst hc
        have hactB : maskActiveBool mask s i = Bool.true := (maskActiveBool_iff mask s i).mpr hact
        have hi := hall i
        simp [hactB] at hi
        exact hi
      · intro hcell i
        cases hb : maskActiveBool mask s i with
        | «false» => simp
        | «true» =>
          have h := hcell _ ⟨offs, rfl, i, (maskActiveBool_iff mask s i).mp hb, rfl⟩
          simp [h]
  | ptr p =>
    simp only [accessCellsNoNvshmem, accessCells, Set.mem_setOf_eq]
    cases h : evalOp p s with
    | none => simp
    | some ps =>
      rw [all_allIndices_iff]
      constructor
      · intro hall c ⟨ps', h', i, hact, hc⟩
        have heq : ps = ps' := Option.some.inj h'
        subst heq; subst hc
        have hactB : maskActiveBool mask s i = Bool.true := (maskActiveBool_iff mask s i).mpr hact
        have hi := hall i
        simp [hactB] at hi
        exact hi
      · intro hcell i
        cases hb : maskActiveBool mask s i with
        | «false» => simp
        | «true» =>
          have h := hcell _ ⟨ps, rfl, i, (maskActiveBool_iff mask s i).mp hb, rfl⟩
          simp [h]
  | blockPtr p bc =>
    simp only [accessCellsNoNvshmem, accessCells, Set.mem_setOf_eq]
    cases h : evalOp p s with
    | none => simp
    | some ps =>
      rw [all_allIndices_iff]
      constructor
      · intro hall c ⟨ps', h', i, hact, hinb, hc⟩
        have heq : ps = ps' := Option.some.inj h'
        subst heq; subst hc
        have hactB : maskActiveBool mask s i = Bool.true := (maskActiveBool_iff mask s i).mpr hact
        have hi := hall i
        simp [hactB, hinb] at hi
        exact hi
      · intro hcell i
        cases hb : maskActiveBool mask s i with
        | «false» => simp
        | «true» =>
          cases hin : (ps.data i).inBounds (TileShape.indexToList sh i) bc with
          | «false» => simp
          | «true» =>
            have h := hcell _ ⟨ps, rfl, i, (maskActiveBool_iff mask s i).mp hb, hin, rfl⟩
            simp [h]

private theorem and_forall_union {α : Type _} {P : α → Prop} {b₁ b₂ : Bool} {S₁ S₂ : Set α}
    (h₁ : b₁ = Bool.true ↔ ∀ c ∈ S₁, P c) (h₂ : b₂ = Bool.true ↔ ∀ c ∈ S₂, P c) :
    (b₁ && b₂) = Bool.true ↔ ∀ c ∈ S₁ ∪ S₂, P c := by
  rw [Bool.and_eq_true, h₁, h₂]
  exact ⟨fun ⟨ha, hb⟩ c hc => hc.elim (ha c) (hb c),
    fun h => ⟨fun c hc => h c (Or.inl hc), fun c hc => h c (Or.inr hc)⟩⟩

private theorem and_forall_or {α : Type _} {P : α → Prop} {b₁ b₂ : Bool} {S₁ S₂ : Set α}
    (h₁ : b₁ = Bool.true ↔ ∀ c ∈ S₁, P c) (h₂ : b₂ = Bool.true ↔ ∀ c ∈ S₂, P c) :
    (b₁ && b₂) = Bool.true ↔ ∀ c, (c ∈ S₁ ∨ c ∈ S₂) → P c :=
  and_forall_union h₁ h₂

private theorem listAllOp_iff {d : TileDType} {f : Op d [] → Bool} {g : List (Op d []) → Bool}
    (hnil : g [] = Bool.true) (hcons : ∀ o rest, g (o :: rest) = (f o && g rest))
    (args : LaunchArgs) (s : BlockState) (l : List (Op d []))
    (hmem : ∀ o ∈ l, f o = Bool.true ↔
      ∀ c ∈ opReads o s, isNvshmemSignalCell args c.1 c.2 = Bool.false) :
    g l = Bool.true ↔
      ∀ c ∈ {c | ∃ o, ∃ _ : o ∈ l, c ∈ opReads o s},
        isNvshmemSignalCell args c.1 c.2 = Bool.false := by
  induction l with
  | nil => simp [hnil]
  | cons o rest ih =>
    rw [hcons, Bool.and_eq_true, hmem o (List.mem_cons_self ..),
      ih (fun x hx => hmem x (List.mem_cons_of_mem _ hx))]
    simp only [Set.mem_setOf_eq]
    constructor
    · rintro ⟨ho, hrest⟩ c ⟨x, hx, hc⟩
      rcases List.mem_cons.mp hx with rfl | hxr
      · exact ho c hc
      · exact hrest c ⟨x, hxr, hc⟩
    · intro hall
      exact ⟨fun c hc => hall c ⟨o, List.mem_cons_self .., hc⟩,
        fun c ⟨x, hxr, hc⟩ => hall c ⟨x, List.mem_cons_of_mem _ hxr, hc⟩⟩

set_option maxHeartbeats 1600000 in
private theorem opNoNvshmem_iff (args : LaunchArgs) :
    ∀ {d : TileDType} {sh : TileShape} (e : Op d sh) (s : BlockState),
      opNoNvshmem args e s = Bool.true ↔
        ∀ c ∈ opReads e s, isNvshmemSignalCell args c.1 c.2 = Bool.false
  | _, _, .const _, _ | _, _, .constFloat _ _, _ | _, _, .constNat _, _
  | _, _, .constInt _, _ | _, _, .constBool _, _ | _, _, .negInf, _
  | _, _, .programId _, _ | _, _, .numPrograms _, _ | _, _, .ref _ _ _, _
  | _, _, .arange _, _ | _, _, .ptrBase _, _ | _, _, .makeBlockPtr _ _ _ _ _ _, _ => by
      simp [opNoNvshmem, opReads]
  | _, _, .uniform32 a, s | _, _, .broadcast a _, s | _, _, .full _ a, s
  | _, _, .withPrecision _ _ a, s | _, _, .castFloat _ _ a, s | _, _, .castNatToInt a, s
  | _, _, .negFloat _ a, s | _, _, .absFloat _ a, s | _, _, .floatToInt _ _ _ a, s
  | _, _, .floatToNat _ _ _ a, s | _, _, .castIntToNat a, s | _, _, .castRealToInt8 a, s
  | _, _, .decodeFloat8E5 _ a, s | _, _, .exp a, s | _, _, .libdeviceExp a, s
  | _, _, .libdeviceLog a, s | _, _, .libdeviceExpm1 a, s | _, _, .libdeviceTanh a, s
  | _, _, .libdeviceLog1p a, s | _, _, .exp2 a, s | _, _, .log a, s | _, _, .log2 a, s
  | _, _, .sqrtRN a, s | _, _, .reduceSumInt _ _ a, s
  | _, _, .sigmoid a, s | _, _, .sqrt a, s | _, _, .rsqrt a, s | _, _, .libdeviceRsqrt a, s
  | _, _, .tanh a, s | _, _, .sin a, s | _, _, .cos a, s | _, _, .tan a, s
  | _, _, .atan a, s | _, _, .cosh a, s | _, _, .sinh a, s | _, _, .erf a, s
  | _, _, .minPosInf a, s | _, _, .boolNot a, s | _, _, .reduceMin _ _ a, s
  | _, _, .reduceMax _ _ a, s | _, _, .reduceMaxNat _ _ a, s | _, _, .reduceMaxInt _ _ a, s
  | _, _, .reduceSum _ _ a, s | _, _, .reduceSumBool _ _ a, s | _, _, .reduceSumTyped _ _ _ a, s
  | _, _, .reduceMaxTyped _ _ _ a, s | _, _, .scan _ _ _ a, s | _, _, .argMax _ a, s
  | _, _, .argMaxInt _ a, s | _, _, .argMaxTyped _ _ a _, s | _, _, .indexedMaxValue _ _ a, s
  | _, _, .argMin _ a, s | _, _, .sort _ a, s | _, _, .transpose a, s | _, _, .reshape _ a, s
  | _, _, .remap _ _ a, s | _, _, .split _ a, s | _, _, .expandDim _ a, s
  | _, _, .makeBlockPtrDyn _ a _ _ _ _, s | _, _, .advanceBlockPtr a _, s
  | _, _, .natToReal a, s | _, _, .intToReal a, s => by
      simpa [opNoNvshmem, opReads] using opNoNvshmem_iff args a s
  | _, _, .rand _ a b, s | _, _, .randTensor _ a b, s | _, _, .add _ _ a b, s
  | _, _, .sub _ _ a b, s | _, _, .mul _ _ a b, s | _, _, .div _ _ a b, s
  | _, _, .natRequire a b, s | _, _, .intRequire a b, s
  | _, _, .divRN _ a b, s | _, _, .floorDiv _ _ a b, s | _, _, .mod _ _ a b, s
  | _, _, .bitAnd _ a b, s | _, _, .bitOr _ a b, s | _, _, .bitXor _ a b, s
  | _, _, .shiftLeft _ a b, s | _, _, .shiftRight _ a b, s | _, _, .lt _ _ a b, s
  | _, _, .le _ _ a b, s | _, _, .eq _ _ a b, s | _, _, .gt _ _ a b, s
  | _, _, .ge _ _ a b, s | _, _, .ne _ _ a b, s | _, _, .boolAnd _ a b, s
  | _, _, .boolOr _ a b, s | _, _, .max2 _ a b, s | _, _, .maximumFloat _ _ a b, s
  | _, _, .minimumFloat _ _ a b, s | _, _, .pow _ a b, s | _, _, .libdevicePowi _ a b, s
  | _, _, .dot a b _, s | _, _, .dotTyped _ _ _ a b _, s | _, _, .dotInt a b _, s
  | _, _, .join a b, s | _, _, .ptrAdd _ a b, s | _, _, .ptrSub _ a b, s => by
      simpa [opNoNvshmem, opReads] using
        and_forall_union (opNoNvshmem_iff args a s) (opNoNvshmem_iff args b s)
  | _, _, .where a b c, s | _, _, .ite a b c, s | _, _, .dotAcc _ _ _ a b c _, s => by
      simpa [opNoNvshmem, opReads, Bool.and_assoc] using
        and_forall_union (opNoNvshmem_iff args a s)
          (and_forall_union (opNoNvshmem_iff args b s) (opNoNvshmem_iff args c s))
  | _, _, .philox4x32 _ _ _ a b c d e, s => by
      simpa [opNoNvshmem, opReads, Bool.and_assoc] using
        and_forall_union (opNoNvshmem_iff args a s)
          (and_forall_union (opNoNvshmem_iff args b s)
            (and_forall_union (opNoNvshmem_iff args c s)
              (and_forall_union (opNoNvshmem_iff args d s) (opNoNvshmem_iff args e s))))
  | _, _, .makeBlockPtrDynOffsets _ base _ _ _ offsets, s => by
      simpa [opNoNvshmem, opReads] using
        and_forall_union (opNoNvshmem_iff args base s)
          (listAllOp_iff rfl (fun _ _ => rfl) args s offsets fun o _ => opNoNvshmem_iff args o s)
  | _, _, .makeBlockPtrDynMetadata _ base _ _ strides offsets, s => by
      simpa [opNoNvshmem, opReads, Bool.and_assoc] using
        and_forall_union (opNoNvshmem_iff args base s)
          (and_forall_union
            (listAllOp_iff rfl (fun _ _ => rfl) args s strides fun o _ => opNoNvshmem_iff args o s)
            (listAllOp_iff rfl (fun _ _ => rfl) args s offsets fun o _ => opNoNvshmem_iff args o s))
  | _, _, .advanceBlockPtrDyn ptr deltas, s => by
      simpa [opNoNvshmem, opReads] using
        and_forall_union (opNoNvshmem_iff args ptr s)
          (listAllOp_iff rfl (fun _ _ => rfl) args s deltas fun o _ => opNoNvshmem_iff args o s)
  | _, _, .load _ mem mask _, s => by
      have hmem :
          (match mem with
            | .region _ off => opNoNvshmem args off s
            | .ptr ptr => opNoNvshmem args ptr s
            | .blockPtr ptr _ => opNoNvshmem args ptr s) = Bool.true ↔
          ∀ (c : BlockCell), c ∈ (match mem with
            | .region _ off => opReads off s
            | .ptr ptr => opReads ptr s
            | .blockPtr ptr _ => opReads ptr s) → isNvshmemSignalCell args c.1 c.2 = Bool.false := by
        cases mem with
        | region _ off => exact opNoNvshmem_iff args off s
        | ptr ptr => exact opNoNvshmem_iff args ptr s
        | blockPtr ptr _ => exact opNoNvshmem_iff args ptr s
      have hmask :
          (match mask with
            | .none => Bool.true
            | .mask m => opNoNvshmem args m s
            | .maskOther m other => opNoNvshmem args m s && opNoNvshmem args other s) = Bool.true ↔
          ∀ (c : BlockCell), c ∈ (match mask with
            | .none => (∅ : Set BlockCell)
            | .mask m => opReads m s
            | .maskOther m other => opReads m s ∪ opReads other s) →
            isNvshmemSignalCell args c.1 c.2 = Bool.false := by
        cases mask with
        | none => simp
        | mask m => exact opNoNvshmem_iff args m s
        | maskOther m other =>
          exact and_forall_union (opNoNvshmem_iff args m s) (opNoNvshmem_iff args other s)
      have hres := and_forall_union hmem (and_forall_union hmask (accessCellsNoNvshmem_iff args mem s mask))
      rw [← Bool.and_assoc] at hres
      conv_lhs => unfold opNoNvshmem
      conv_rhs => unfold opReads
      cases mem <;> cases mask <;> exact hres

private theorem memReadsNoNvshmem_iff {d : TileDType} {sh : TileShape}
    (args : LaunchArgs) (mem : MemAccess d sh) (s : BlockState) :
    memReadsNoNvshmem args mem s = Bool.true ↔
      ∀ c ∈ memReads mem s, isNvshmemSignalCell args c.1 c.2 = Bool.false := by
  cases mem <;> exact opNoNvshmem_iff args _ s

private theorem maskReadsNoNvshmem_iff {d : TileDType} {sh : TileShape}
    (args : LaunchArgs) (mask : MaskOpt d sh) (s : BlockState) :
    maskReadsNoNvshmem args mask s = Bool.true ↔
      ∀ c ∈ maskReads mask s, isNvshmemSignalCell args c.1 c.2 = Bool.false := by
  cases mask with
  | none => simp [maskReadsNoNvshmem, maskReads]
  | mask m | maskOther m _ => exact opNoNvshmem_iff args m s

private theorem extraReadsNoNvshmem_iff {d : TileDType} {sh : TileShape}
    (args : LaunchArgs) (extra : Option (Op d sh)) (s : BlockState) :
    extraReadsNoNvshmem args extra s = Bool.true ↔
      ∀ c ∈ extraReads extra s, isNvshmemSignalCell args c.1 c.2 = Bool.false := by
  cases extra with
  | none => simp [extraReadsNoNvshmem, extraReads]
  | some x => exact opNoNvshmem_iff args x s

private theorem foot_seq_iff {P : BlockCell → Prop} {b₁ b₂ : Bool} {f₁ f₂ : Foot}
    (h₁ : b₁ = Bool.true ↔ ∀ c, (c ∈ f₁.1 ∨ c ∈ f₁.2) → P c)
    (h₂ : b₂ = Bool.true ↔ ∀ c, (c ∈ f₂.1 ∨ c ∈ f₂.2) → P c) :
    (b₁ && b₂) = Bool.true ↔ ∀ c, (c ∈ (Foot.seq f₁ f₂).1 ∨ c ∈ (Foot.seq f₁ f₂).2) → P c := by
  rw [Bool.and_eq_true, h₁, h₂]
  simp only [Foot.seq, Set.mem_union]
  constructor
  · rintro ⟨ha, hb⟩ c (⟨hc | hc⟩ | ⟨hc | hc⟩)
    · exact ha c (Or.inl hc)
    · exact hb c (Or.inl hc)
    · exact ha c (Or.inr hc)
    · exact hb c (Or.inr hc)
  · intro hall
    exact ⟨fun c hc => hall c (hc.elim (fun h => Or.inl (Or.inl h)) (fun h => Or.inr (Or.inl h))),
      fun c hc => hall c (hc.elim (fun h => Or.inl (Or.inr h)) (fun h => Or.inr (Or.inr h)))⟩

private theorem empty_foot_iff {P : BlockCell → Prop} :
    Bool.true = Bool.true ↔
      ∀ c, (c ∈ ((∅ : Set BlockCell), (∅ : Set BlockCell)).1 ∨
            c ∈ ((∅ : Set BlockCell), (∅ : Set BlockCell)).2) → P c := by
  simp

mutual

private theorem stmtNoNvshmem_iff (args : LaunchArgs) (st : Stmt) (s : BlockState) :
    stmtNoNvshmem args st s = Bool.true ↔
      ∀ c, (c ∈ (stmtFoot st s).1 ∨ c ∈ (stmtFoot st s).2) →
        isNvshmemSignalCell args c.1 c.2 = Bool.false := by
  cases st with
  | assign _ _ _ e =>
    simp only [stmtNoNvshmem, stmtFoot, Set.mem_empty_iff_false, or_false, opNoNvshmem_iff]
  | store _ _ mem val mask =>
    have h := and_forall_union (memReadsNoNvshmem_iff args mem s)
      (and_forall_union (opNoNvshmem_iff args val s)
        (and_forall_union (maskReadsNoNvshmem_iff args mask s)
          (accessCellsNoNvshmem_iff args mem s mask)))
    simpa [stmtNoNvshmem, stmtFoot, Bool.and_assoc, Set.mem_union, or_assoc] using h
  | atomicAdd _ _ mem val mask =>
    have h := and_forall_union (memReadsNoNvshmem_iff args mem s)
      (and_forall_union (opNoNvshmem_iff args val s)
        (and_forall_union (maskReadsNoNvshmem_iff args mask s)
          (accessCellsNoNvshmem_iff args mem s mask)))
    simpa [stmtNoNvshmem, stmtFoot, Bool.and_assoc, Set.mem_union, or_assoc, or_self] using h
  | atomicRMW _ _ _ mem input extra mask _ =>
    have h := and_forall_union (memReadsNoNvshmem_iff args mem s)
      (and_forall_union (opNoNvshmem_iff args input s)
        (and_forall_union (extraReadsNoNvshmem_iff args extra s)
          (and_forall_union (maskReadsNoNvshmem_iff args mask s)
            (accessCellsNoNvshmem_iff args mem s mask))))
    simpa [stmtNoNvshmem, stmtFoot, Bool.and_assoc, Set.mem_union, or_assoc, or_self] using h
  | forLoop idx n body =>
    simpa [stmtNoNvshmem, stmtFoot] using loopNoNvshmem_iff args idx 0 n body s
  | forRange idx start stop step body =>
    simpa [stmtNoNvshmem, stmtFoot] using rangeNoNvshmem_iff args idx start stop step body s
  | forRangeDyn idx start stop step body =>
    have hpre :
        (opNoNvshmem args start s && opNoNvshmem args stop s && opNoNvshmem args step s) = Bool.true ↔
          ∀ c, (c ∈ (opReads start s ∪ (opReads stop s ∪ opReads step s), (∅ : Set BlockCell)).1 ∨
                c ∈ (opReads start s ∪ (opReads stop s ∪ opReads step s), (∅ : Set BlockCell)).2) →
            isNvshmemSignalCell args c.1 c.2 = Bool.false := by
      simpa [Bool.and_assoc, Set.mem_empty_iff_false, or_false] using
        and_forall_union (opNoNvshmem_iff args start s)
          (and_forall_union (opNoNvshmem_iff args stop s) (opNoNvshmem_iff args step s))
    simp only [stmtNoNvshmem, stmtFoot]
    cases evalOp start s <;> cases evalOp stop s <;> cases evalOp step s
    all_goals first
      | exact foot_seq_iff hpre empty_foot_iff
      | (rename_i a b c; exact foot_seq_iff hpre
          (rangeNoNvshmem_iff args idx (a.data PUnit.unit) (b.data PUnit.unit) (c.data PUnit.unit) body s))
  | forRangeInt idx start stop step body =>
    have hpre :
        (opNoNvshmem args start s && opNoNvshmem args stop s && opNoNvshmem args step s) = Bool.true ↔
          ∀ c, (c ∈ (opReads start s ∪ (opReads stop s ∪ opReads step s), (∅ : Set BlockCell)).1 ∨
                c ∈ (opReads start s ∪ (opReads stop s ∪ opReads step s), (∅ : Set BlockCell)).2) →
            isNvshmemSignalCell args c.1 c.2 = Bool.false := by
      simpa [Bool.and_assoc, Set.mem_empty_iff_false, or_false] using
        and_forall_union (opNoNvshmem_iff args start s)
          (and_forall_union (opNoNvshmem_iff args stop s) (opNoNvshmem_iff args step s))
    simp only [stmtNoNvshmem, stmtFoot]
    cases evalOp start s <;> cases evalOp stop s <;> cases evalOp step s
    all_goals first
      | exact foot_seq_iff hpre empty_foot_iff
      | (rename_i a b c; exact foot_seq_iff hpre
          (rangeIntNoNvshmem_iff args idx (a.data PUnit.unit) (b.data PUnit.unit) (c.data PUnit.unit) body s))
  | ifThen c body =>
    have hpre : opNoNvshmem args c s = Bool.true ↔
        ∀ x, (x ∈ (opReads c s, (∅ : Set BlockCell)).1 ∨ x ∈ (opReads c s, (∅ : Set BlockCell)).2) →
          isNvshmemSignalCell args x.1 x.2 = Bool.false := by
      simpa [Set.mem_empty_iff_false, or_false] using opNoNvshmem_iff args c s
    simp only [stmtNoNvshmem, stmtFoot]
    cases evalOp c s with
    | none => exact foot_seq_iff hpre empty_foot_iff
    | some vc =>
      cases hvc : vc.data PUnit.unit with
      | «false» => simp only [hvc, Bool.false_eq_true, ↓reduceIte]; exact foot_seq_iff hpre empty_foot_iff
      | «true» => simp only [hvc, ↓reduceIte]; exact foot_seq_iff hpre (stmtsNoNvshmem_iff args body s)
  | ifThenElse c tb eb =>
    have hpre : opNoNvshmem args c s = Bool.true ↔
        ∀ x, (x ∈ (opReads c s, (∅ : Set BlockCell)).1 ∨ x ∈ (opReads c s, (∅ : Set BlockCell)).2) →
          isNvshmemSignalCell args x.1 x.2 = Bool.false := by
      simpa [Set.mem_empty_iff_false, or_false] using opNoNvshmem_iff args c s
    simp only [stmtNoNvshmem, stmtFoot]
    cases evalOp c s with
    | none => exact foot_seq_iff hpre empty_foot_iff
    | some vc =>
      cases hvc : vc.data PUnit.unit with
      | «false» => simp only [hvc, Bool.false_eq_true, ↓reduceIte]; exact foot_seq_iff hpre (stmtsNoNvshmem_iff args eb s)
      | «true» => simp only [hvc, ↓reduceIte]; exact foot_seq_iff hpre (stmtsNoNvshmem_iff args tb s)
  termination_by (sizeOf st, 0)
  decreasing_by
    all_goals simp_wf
    all_goals (try omega)
    all_goals (have : 0 < sizeOf idx := by cases idx; simp)
    all_goals omega

private theorem stmtsNoNvshmem_iff (args : LaunchArgs) :
    ∀ (l : List Stmt) (s : BlockState),
      stmtsNoNvshmem args l s = Bool.true ↔
        ∀ c, (c ∈ (stmtsFoot l s).1 ∨ c ∈ (stmtsFoot l s).2) →
          isNvshmemSignalCell args c.1 c.2 = Bool.false
  | [], _ => by simp [stmtsNoNvshmem, stmtsFoot]
  | [st], s => by
      simp only [stmtsNoNvshmem, stmtsFoot, Foot.seq]
      cases stepStmt st s <;>
        simp [stmtNoNvshmem_iff args st s]
  | st :: next :: rest, s => by
      rw [stmtsNoNvshmem, stmtsFoot]
      cases stepStmt st s with
      | none => exact foot_seq_iff (stmtNoNvshmem_iff args st s) (by simp)
      | some s' => exact foot_seq_iff (stmtNoNvshmem_iff args st s) (stmtsNoNvshmem_iff args (next :: rest) s')
  termination_by l _ => (sizeOf l, 0)
  decreasing_by all_goals (simp_wf; omega)

private theorem loopNoNvshmem_iff (args : LaunchArgs) (idx : RegName) (start n : Nat)
    (body : List Stmt) (s : BlockState) :
    loopNoNvshmem args idx start n body s = Bool.true ↔
      ∀ c, (c ∈ (loopFoot idx start n body s).1 ∨ c ∈ (loopFoot idx start n body s).2) →
        isNvshmemSignalCell args c.1 c.2 = Bool.false := by
  unfold loopNoNvshmem loopFoot
  split
  · cases stepStmts body (s.setReg idx .nat [] (Tile.scalar start)) with
    | none =>
      exact foot_seq_iff (stmtsNoNvshmem_iff args body (s.setReg idx .nat [] (Tile.scalar start))) (by simp)
    | some s' =>
      exact foot_seq_iff (stmtsNoNvshmem_iff args body (s.setReg idx .nat [] (Tile.scalar start)))
        (loopNoNvshmem_iff args idx (start + 1) n body s')
  · simp
  termination_by (sizeOf body + 1, n - start)
  decreasing_by all_goals omega

private theorem rangeNoNvshmem_iff (args : LaunchArgs) (idx : RegName) (cur stop step : Nat)
    (body : List Stmt) (s : BlockState) :
    rangeNoNvshmem args idx cur stop step body s = Bool.true ↔
      ∀ c, (c ∈ (rangeFoot idx cur stop step body s).1 ∨ c ∈ (rangeFoot idx cur stop step body s).2) →
        isNvshmemSignalCell args c.1 c.2 = Bool.false := by
  unfold rangeNoNvshmem rangeFoot
  split
  · simp
  · split
    · cases stepStmts body (s.setReg idx .nat [] (Tile.scalar cur)) with
      | none =>
        exact foot_seq_iff (stmtsNoNvshmem_iff args body (s.setReg idx .nat [] (Tile.scalar cur))) (by simp)
      | some s' =>
        exact foot_seq_iff (stmtsNoNvshmem_iff args body (s.setReg idx .nat [] (Tile.scalar cur)))
          (rangeNoNvshmem_iff args idx (cur + step) stop step body s')
    · simp
  termination_by (sizeOf body + 1, stop - cur)
  decreasing_by all_goals omega

private theorem rangeIntNoNvshmem_iff (args : LaunchArgs) (idx : RegName)
    (cur stop : Int) (step : Nat) (body : List Stmt) (s : BlockState) :
    rangeIntNoNvshmem args idx cur stop step body s = Bool.true ↔
      ∀ c, (c ∈ (rangeIntFoot idx cur stop step body s).1 ∨
            c ∈ (rangeIntFoot idx cur stop step body s).2) →
        isNvshmemSignalCell args c.1 c.2 = Bool.false := by
  unfold rangeIntNoNvshmem rangeIntFoot
  split
  · simp
  · split
    · cases stepStmts body (s.setReg idx .int [] (Tile.scalar cur)) with
      | none =>
        exact foot_seq_iff (stmtsNoNvshmem_iff args body (s.setReg idx .int [] (Tile.scalar cur))) (by simp)
      | some s' =>
        exact foot_seq_iff (stmtsNoNvshmem_iff args body (s.setReg idx .int [] (Tile.scalar cur)))
          (rangeIntNoNvshmem_iff args idx (cur + step) stop step body s')
    · simp
  termination_by (sizeOf body + 1, (stop - cur).toNat)
  decreasing_by all_goals omega

end

private theorem stmtsNoNvshmem_congr (args : LaunchArgs) {Q : Set BlockCell}
    (code : List Stmt) {s₁ s₂ : BlockState}
    (hag : BlockAgree Q s₁ s₂) (hsub : (stmtsFoot code s₁).1 ⊆ Q) :
    stmtsNoNvshmem args code s₂ = stmtsNoNvshmem args code s₁ := by
  have hfoot := (stmtsFoot_congr code Q s₁ s₂ hag hsub).1
  apply Bool.eq_iff_iff.mpr
  rw [stmtsNoNvshmem_iff, stmtsNoNvshmem_iff, hfoot]

private theorem enter_frame {Q : Set BlockCell} {pc : Cursor} {s t v : BlockState}
    (hv : pc.enter s = some v) (agree : BlockAgree Q s t) :
    ∃ vt, pc.enter t = some vt ∧ BlockAgree Q v vt := by
  unfold Cursor.enter at hv ⊢
  cases hinv : pc.invalid with
  | «true» => simp [hinv] at hv
  | «false» =>
    simp only [hinv, Bool.not_false, guard, Option.pure_def, Option.bind_eq_bind] at hv ⊢
    cases hret : pc.returned with
    | none =>
      simp only [hret] at hv ⊢
      cases hv
      exact ⟨t, rfl, agree⟩
    | some pair =>
      rcases pair with ⟨reg, lanes⟩
      simp only [hret, Option.bind_eq_some_iff] at hv ⊢
      obtain ⟨_, hguard, vals, hvals, hv'⟩ := hv
      cases hv'
      exact ⟨_, ⟨(), hguard, vals, hvals, rfl⟩,
        ⟨fun _ _ h => agree.mem h, by simp [BlockState.setReg, agree.regs],
          agree.pids, agree.undef, agree.numPids⟩⟩

private theorem stepStmtFast_eq (stmt : Stmt) (state : BlockState) :
    stepStmtFast stmt state = stepStmt stmt state := by
  unfold stepStmtFast
  split <;> first | rfl | (rw [stepStmt]; rfl)

private theorem stmtNoNvshmemFast_eq (args : LaunchArgs) (st : Stmt) (s : BlockState) :
    stmtNoNvshmemFast args st s = stmtNoNvshmem args st s := by
  cases st with
  | assign _ _ _ _ => rw [stmtNoNvshmemFast, stmtNoNvshmem]
  | store _ _ _ _ _ => rw [stmtNoNvshmemFast, stmtNoNvshmem]
  | _ => rfl

private theorem stmtsNoNvshmemFast_eq (args : LaunchArgs) :
    ∀ (l : List Stmt) (s : BlockState),
      stmtsNoNvshmemFast args l s = stmtsNoNvshmem args l s
  | [], _ => by rw [stmtsNoNvshmemFast, stmtsNoNvshmem]
  | [st], s => by
      rw [stmtsNoNvshmemFast, stmtsNoNvshmem]
      exact stmtNoNvshmemFast_eq args st s
  | st :: next :: rest, s => by
      rw [stmtsNoNvshmemFast, stmtsNoNvshmem, stmtNoNvshmemFast_eq, stepStmtFast_eq]
      cases stepStmt st s with
      | none => rfl
      | some s' =>
        dsimp only
        rw [stmtsNoNvshmemFast_eq args (next :: rest) s']

private theorem stmtsNoNvshmemFast_congr (args : LaunchArgs) {Q : Set BlockCell}
    (code : List Stmt) {s₁ s₂ : BlockState}
    (hag : BlockAgree Q s₁ s₂) (hsub : (stmtsFoot code s₁).1 ⊆ Q) :
    stmtsNoNvshmemFast args code s₂ = stmtsNoNvshmemFast args code s₁ := by
  rw [stmtsNoNvshmemFast_eq, stmtsNoNvshmemFast_eq]
  exact stmtsNoNvshmem_congr args code hag hsub

private theorem projectFlatGo_head {args : LaunchArgs} {cuts : Nat} {pc : Cursor}
    {state : BlockState} {sites : List (Stmt ⊕ SiteEvent)} {prepared : CutResult}
    (hp : pc.prepare args state = some prepared)
    (hf : projectFlatGo args cuts pc state = some sites) :
    match prepared.next with
    | none => sites = prepared.evaluated.code.map Sum.inl
    | some (group, _) => group.tail = [] ∧ ∃ suffix,
        sites = prepared.evaluated.code.map Sum.inl ++ .inr group.head :: suffix := by
  cases he : pc.enter state with
  | none => cases cuts <;> simp [projectFlatGo, hp, he] at hf
  | some entered =>
    cases hsig : stmtsNoNvshmemFast args prepared.evaluated.code entered with
    | «false» => cases cuts <;> simp [projectFlatGo, hp, he, hsig] at hf
    | «true» =>
      cases hn : prepared.next with
      | none =>
        change sites = prepared.evaluated.code.map Sum.inl
        symm
        cases cuts <;> simpa [projectFlatGo, hp, he, hsig, hn] using hf
      | some pair =>
        obtain ⟨group, rest⟩ := pair
        cases cuts with
        | zero => simp [projectFlatGo, hp, he, hsig, hn] at hf
        | succ n =>
          cases ht : group.tail with
          | cons e es => simp [projectFlatGo, hp, he, hsig, hn, ht] at hf
          | nil =>
            cases hr : group.readLane with
            | some lane => simp [projectFlatGo, hp, he, hsig, hn, ht, hr] at hf
            | none =>
              cases hs : projectFlatGo args n rest prepared.evaluated.state with
              | none => simp [projectFlatGo, hp, he, hsig, hn, ht, hr, hs] at hf
              | some suffix =>
                refine ⟨ht, suffix, ?_⟩
                symm
                simpa [projectFlatGo, hp, he, hsig, hn, ht, hr, hs] using hf

private theorem flatPrefix (code : List Stmt) (tail : List (Stmt ⊕ Emission)) :
    ((code.map Sum.inl ++ tail).takeWhile Sum.isLeft).filterMap Sum.getLeft? =
        code ++ (tail.takeWhile Sum.isLeft).filterMap Sum.getLeft? ∧
      (code.map Sum.inl ++ tail).dropWhile Sum.isLeft = tail.dropWhile Sum.isLeft := by
  induction code with
  | nil => simp
  | cons s code ih => simp [ih.2]

/-- The first step at the state of a successful flat projection agrees on the
segment's run, reads, writes and issued events when the cursor has no pending
load result, as with `Body.start`. See `agentProgram_projectFlat_steps` for agreement
through all cuts whose following views equal their evaluated prefix states. -/
theorem agentProgram_projectFlat_agrees {args : LaunchArgs} {cuts : Nat} {pc : Cursor}
    {σ : DistState} {flat : List (Stmt ⊕ Emission)}
    (hranks : σ.numRanks = args.numRanks) (hreturned : pc.returned = none)
    (hflat : projectFlat args cuts pc (σ.view args.agent) = some flat) :
    let dyn := agentProgram args
    let projected := AgentProgram.ofBody args.agent .executingAgent
    (dyn.segment pc).run σ = (projected.segment flat).run σ ∧
    (dyn.segment pc).reads σ = (projected.segment flat).reads σ ∧
    (dyn.segment pc).writes σ = (projected.segment flat).writes σ ∧
    sameIssue (dyn.next pc σ) (projected.next flat σ) := by
  cases hc : args.agent.cta? with
  | none => simp [projectFlat, projectFlatSites, hc] at hflat
  | some c =>
    have hpid : { σ.view args.agent with pids := DistState.programIds c.pid } =
        σ.view args.agent := by
      rw [← view_pids σ hc]
    have hprojection : (projectFlatGo args cuts pc (σ.view args.agent)).map
        (List.map (Sum.map id (SiteEvent.emission args.agent))) = some flat := by
      simpa [projectFlat, projectFlatSites, hc, hpid] using hflat
    cases hs : projectFlatGo args cuts pc (σ.view args.agent) with
    | none => simp [hs] at hprojection
    | some sites =>
      have hitems : sites.map (Sum.map id (SiteEvent.emission args.agent)) = flat := by
        simpa [hs] using hprojection
      cases hp : pc.prepare args (σ.view args.agent) with
      | none => cases cuts <;> simp [projectFlatGo, hp] at hs
      | some ready =>
        have hprepare : prepareIn args pc σ = some ready := by
          simp [prepareIn, hc, hranks, hp]
        have henter : enterDist args pc σ = some σ := by
          simp [enterDist, hreturned]
        have hhead := projectFlatGo_head hp hs
        cases hn : ready.next with
        | none =>
          have hf : flat = ready.evaluated.code.map Sum.inl := by
            simp [hn] at hhead
            simpa [hhead, List.map_map, Function.comp_def] using hitems.symm
          have hpre := flatPrefix ready.evaluated.code []
          simp only [List.append_nil, List.takeWhile_nil, List.filterMap_nil,
            List.dropWhile_nil] at hpre
          simp [hf, agentProgram, hprepare, henter, hn, AgentProgram.ofBody,
            BodySpelling.statements, sameIssue, hpre.1, hpre.2]
        | some pair =>
          obtain ⟨group, rest⟩ := pair
          simp [hn] at hhead
          obtain ⟨htail, suffix, hsites⟩ := hhead
          let tail : List (Stmt ⊕ Emission) :=
            .inr (group.head.emission args.agent) ::
              suffix.map (Sum.map id (SiteEvent.emission args.agent))
          have hf : flat = ready.evaluated.code.map Sum.inl ++ tail := by
            simpa [hsites, tail, List.map_map, Function.comp_def] using hitems.symm
          have hpre := flatPrefix ready.evaluated.code tail
          simp [hf, agentProgram, hprepare, henter, hn, htail, AgentProgram.ofBody,
            BodySpelling.statements, sameIssue, hpre.2, tail]

/-- The first successful cursor step at the projection state has a flat step
with the same result state and issue. This relates the two step outcomes. -/
theorem agentProgram_projectFlat_step {args : LaunchArgs} {cuts : Nat} {pc : Cursor}
    {σ σ' : DistState} {flat : List (Stmt ⊕ Emission)} {next : Next Cursor}
    (hranks : σ.numRanks = args.numRanks) (hreturned : pc.returned = none)
    (hflat : projectFlat args cuts pc (σ.view args.agent) = some flat)
    (hstep : (agentProgram args).Step pc σ σ' next) :
    ∃ other, (AgentProgram.ofBody args.agent .executingAgent).Step flat σ σ' other ∧ sameIssue next other := by
  obtain ⟨hrun, _, _, hissue⟩ := agentProgram_projectFlat_agrees hranks hreturned hflat
  exact ⟨_, ⟨hrun.symm.trans hstep.1, rfl⟩, hstep.2 ▸ hissue⟩

/-- A flat cut has no return lane, so the cursor takes the same continuation
for every result vector. -/
theorem Cursor.resume_flat {pc : Cursor} {group : SiteGroup} (hr : group.readLane = none)
    (vs : List (Option MemCell)) : pc.resume group vs = pc := by
  simp [Cursor.resume, hr]

private theorem projectFlat_view {args : LaunchArgs} {c : Cta} (hc : args.agent.cta? = some c)
    (cuts : Nat) (pc : Cursor) (σ : DistState) :
    projectFlat args cuts pc (σ.view args.agent) =
      (projectFlatGo args cuts pc (σ.view args.agent)).map
        (List.map (Sum.map id (SiteEvent.emission args.agent))) := by
  have normalized : { σ.view args.agent with pids := DistState.programIds c.pid } =
      σ.view args.agent := by rw [← view_pids σ hc]
  simp [projectFlat, projectFlatSites, hc, normalized]

/-- Reuse a projection prepared from another block state, including `default`,
when installing the CTA's program IDs makes it equal to the actual initial view. -/
theorem projectFlat_of_normalized_view {args : LaunchArgs} {c : Cta} {state : BlockState}
    {σ : DistState} (hc : args.agent.cta? = some c)
    (hv : { state with pids := DistState.programIds c.pid } = σ.view args.agent)
    (cuts : Nat) (pc : Cursor) :
    projectFlat args cuts pc state = projectFlat args cuts pc (σ.view args.agent) := by
  rw [projectFlat_view hc]
  simp [projectFlat, projectFlatSites, hc, hv]

/-- A cut starts reading its statement footprint after installing the returned register. -/
def CutReads (Q : Set BlockCell) (pc : Cursor) (s : BlockState) (cut : CutResult) : Prop :=
  ∀ entered, pc.enter s = some entered → (stmtsFoot cut.evaluated.code entered).1 ⊆ Q

/-- Read support of the actual remaining path. Failing, terminal and
non-flat cuts have no further flat suffix. -/
def ProjectionReads (args : LaunchArgs) (Q : Set BlockCell) : Nat → Cursor → BlockState → Prop
  | 0, pc, s => ∀ cut, pc.prepare args s = some cut → CutReads Q pc s cut
  | n+1, pc, s => ∀ cut, pc.prepare args s = some cut → CutReads Q pc s cut ∧
      ∀ g rest, cut.next = some (g,rest) → g.tail = [] → g.readLane = none →
        ProjectionReads args Q n rest cut.evaluated.state

theorem ProjectionReads.univ (args : LaunchArgs) (n : Nat) (pc : Cursor) (s : BlockState) :
    ProjectionReads args Set.univ n pc s := by
  induction n generalizing pc s with
  | zero => exact fun _ _ _ _ => Set.subset_univ _
  | succ n ih => exact fun _ _ => ⟨fun _ _ => Set.subset_univ _, fun _ _ _ _ _ => ih _ _⟩

private theorem projectFlatGo_frame {args : LaunchArgs} {Q : Set BlockCell}
    (resolver : args.ByteRangeRespects Q) (n : Nat) (pc : Cursor) (s t : BlockState)
    (agree : BlockAgree Q s t) (read : ProjectionReads args Q n pc s)
    {flat} (run : projectFlatGo args n pc s = some flat) :
    projectFlatGo args n pc t = some flat := by
  cases hp : pc.prepare args s with
  | none => cases n <;> simp [projectFlatGo,hp] at run
  | some cut =>
    have entered : ∃ v, pc.enter s = some v := by
      unfold Cursor.prepare at hp
      obtain ⟨_,_,h⟩ := Option.bind_eq_some_iff.mp hp
      obtain ⟨v,hv,_⟩ := Option.bind_eq_some_iff.mp h
      exact ⟨v,hv⟩
    obtain ⟨v,hv⟩ := entered
    obtain ⟨vt, hvt, hagreeV⟩ := enter_frame hv agree
    cases hsig : stmtsNoNvshmemFast args cut.evaluated.code v with
    | «false» => cases n <;> simp [projectFlatGo, hp, hv, hsig] at run
    | «true» =>
      cases n with
      | zero =>
        obtain ⟨other,otherRun,nextEq,codeEq,_⟩ :=
          pc.prepare_frame resolver hp hv agree (read _ hp v hv)
        have hsigT : stmtsNoNvshmemFast args cut.evaluated.code vt = Bool.true := by
          rw [stmtsNoNvshmemFast_congr args cut.evaluated.code hagreeV (read _ hp v hv), hsig]
        simpa [projectFlatGo,otherRun,hvt,codeEq,hsigT,nextEq] using
          (show (do guard cut.next.isNone; pure (cut.evaluated.code.map Sum.inl)) = some flat from
            by simpa [projectFlatGo,hp,hv,hsig] using run)
      | succ n =>
        obtain ⟨covers,nextReads⟩ := read _ hp
        obtain ⟨other,otherRun,nextEq,codeEq,after⟩ :=
          pc.prepare_frame resolver hp hv agree (covers v hv)
        have hsigT : stmtsNoNvshmemFast args cut.evaluated.code vt = Bool.true := by
          rw [stmtsNoNvshmemFast_congr args cut.evaluated.code hagreeV (covers v hv), hsig]
        cases hn : cut.next with
        | none => simpa [projectFlatGo,otherRun,hvt,codeEq,hsigT,nextEq,hn] using
            (show cut.evaluated.code.map Sum.inl = flat from
              by simpa [projectFlatGo,hp,hv,hsig,hn] using run)
        | some pair =>
          rcases pair with ⟨g,rest⟩
          cases ht : g.tail with
          | cons => simp [projectFlatGo,hp,hv,hsig,hn,ht] at run
          | nil =>
            cases hr : g.readLane with
            | some => simp [projectFlatGo,hp,hv,hsig,hn,ht,hr] at run
            | none =>
              cases hs : projectFlatGo args n rest cut.evaluated.state with
              | none => simp [projectFlatGo,hp,hv,hsig,hn,ht,hr,hs] at run
              | some suffix =>
                have more := nextReads g rest hn ht hr
                have replay := projectFlatGo_frame resolver n rest _ _ after more hs
                simpa [projectFlatGo,otherRun,hvt,codeEq,hsigT,nextEq,hn,ht,hr,replay] using
                  (show cut.evaluated.code.map Sum.inl ++ Sum.inr g.head :: suffix = flat from
                    by simpa [projectFlatGo,hp,hv,hsig,hn,ht,hr,hs] using run)
termination_by n

/-- Every statement read on the remaining path and every layout callback
read is in a common frame. The observed block states can differ elsewhere. -/
def SuffixFrame (args : LaunchArgs) (pc : Cursor) (s t : BlockState) : Prop :=
  ∃ Q, args.ByteRangeRespects Q ∧ BlockAgree Q s t ∧ ∀ n, ProjectionReads args Q n pc s

theorem SuffixFrame.refl (args : LaunchArgs) (pc : Cursor) (s : BlockState) :
    SuffixFrame args pc s s :=
  ⟨Set.univ, args.byteRangeRespects_univ, ⟨fun _ _ _ => rfl,rfl,rfl,rfl,rfl⟩,
    fun n => ProjectionReads.univ args n pc s⟩

/-- Reusing an actually successful projection at another CTA view requires
only its finite read support, including the resolver. -/
theorem projectFlat_frame {args : LaunchArgs} {pc : Cursor} {σ τ : DistState}
    {n : Nat} {flat : List (Stmt ⊕ Emission)}
    (frame : SuffixFrame args pc (σ.view args.agent) (τ.view args.agent))
    (projected : projectFlat args n pc (σ.view args.agent) = some flat) :
    projectFlat args n pc (τ.view args.agent) = some flat := by
  cases hc : args.agent.cta? with
  | none => simp [projectFlat, projectFlatSites, hc] at projected
  | some c =>
    rw [projectFlat_view hc] at projected ⊢
    obtain ⟨Q,resolver,agree,reads⟩ := frame
    cases run : projectFlatGo args n pc (σ.view args.agent) with
    | none => simp [run] at projected
    | some result =>
      have next := projectFlatGo_frame resolver n pc _ _ agree (reads n) run
      simpa only [next] using (show (some result).map _ = some flat from
        by simpa only [run] using projected)

/-- With support for each starting view, projections agree as Options, even
when neither view admits a complete flat projection. The one-way successful
form above suffices at an already projected continuation. -/
theorem projectFlat_eq_of_frames {args : LaunchArgs} {pc : Cursor} {σ τ : DistState}
    (n : Nat) (forward : SuffixFrame args pc (σ.view args.agent) (τ.view args.agent))
    (backward : SuffixFrame args pc (τ.view args.agent) (σ.view args.agent)) :
    projectFlat args n pc (σ.view args.agent) = projectFlat args n pc (τ.view args.agent) := by
  cases left : projectFlat args n pc (σ.view args.agent) with
  | some flat => exact (projectFlat_frame forward left).symm
  | none =>
    cases right : projectFlat args n pc (τ.view args.agent) with
    | none => rfl
    | some flat =>
      have contradiction := projectFlat_frame backward right
      rw [left] at contradiction
      cases contradiction

/-- After an event or another agent's write changes a word read by the
continuation, re-project at that actual next view. Even without a frame
from the previous view, one real resumed cursor step is then reproduced by
the fresh flat body with exactly the same issue. -/
theorem projectFlat_reproject_step {args : LaunchArgs} {pc rest : Cursor}
    {original : BlockState} {ready : CutResult} {g : SiteGroup} {vs : List (Option MemCell)}
    {τ τ' : DistState} {flat : List (Stmt ⊕ Emission)} {next : Next Cursor}
    {n : Nat} (first : pc.prepare args original = some ready)
    (cut : ready.next = some (g,rest)) (noRead : g.readLane = none)
    (ranks : τ.numRanks = args.numRanks)
    (fresh : projectFlat args n (rest.resume g vs) (τ.view args.agent) = some flat)
    (step : (agentProgram args).Step (rest.resume g vs) τ τ' next) :
    ∃ other, (AgentProgram.ofBody args.agent .executingAgent).Step flat τ τ' other ∧ sameIssue next other := by
  apply agentProgram_projectFlat_step ranks _ fresh step
  rw [Cursor.resume_flat noRead]
  exact Cursor.prepare_rest_returned_none first cut

/-- Relate the actual flat tail and the actual resumed cursor at the next cut.
The input views of both states already carry the CTA's program IDs. -/
theorem projectFlat_continuation {args : LaunchArgs} {cuts : Nat} {pc rest : Cursor}
    {σ τ : DistState} {flat : List (Stmt ⊕ Emission)} {ready : CutResult} {group : SiteGroup}
    (hf : projectFlat args cuts pc (σ.view args.agent) = some flat)
    (hp : pc.prepare args (σ.view args.agent) = some ready)
    (hn : ready.next = some (group, rest))
    (frame : SuffixFrame args rest ready.evaluated.state (τ.view args.agent)) :
    ∃ n suffix, cuts = n + 1 ∧ group.tail = [] ∧ group.readLane = none ∧
      flat = ready.evaluated.code.map Sum.inl ++ .inr (group.head.emission args.agent) :: suffix ∧
      rest.returned = none ∧ ∀ vs, rest.resume group vs = rest ∧
        projectFlat args n (rest.resume group vs) (τ.view args.agent) = some suffix := by
  cases hc : args.agent.cta? with
  | none => simp [projectFlat, projectFlatSites, hc] at hf
  | some c =>
    rw [projectFlat_view hc] at hf
    cases he : pc.enter (σ.view args.agent) with
    | none => cases cuts <;> simp [projectFlatGo, hp, he] at hf
    | some entered =>
      cases hsig : stmtsNoNvshmemFast args ready.evaluated.code entered with
      | «false» => cases cuts <;> simp [projectFlatGo, hp, he, hsig] at hf
      | «true» =>
        cases cuts with
        | zero => simp [projectFlatGo, hp, he, hsig, hn] at hf
        | succ n =>
          cases ht : group.tail with
          | cons x xs => simp [projectFlatGo, hp, he, hsig, hn, ht] at hf
          | nil =>
            cases hr : group.readLane with
            | some lane => simp [projectFlatGo, hp, he, hsig, hn, ht, hr] at hf
            | none =>
              cases hs : projectFlatGo args n rest ready.evaluated.state with
              | none => simp [projectFlatGo, hp, he, hsig, hn, ht, hr, hs] at hf
              | some suffix =>
                refine ⟨n, suffix.map (Sum.map id (SiteEvent.emission args.agent)), rfl, rfl, rfl, ?_,
                  Cursor.prepare_rest_returned_none hp hn, fun vs => ⟨Cursor.resume_flat hr vs, ?_⟩⟩
                · simpa [projectFlatGo, hp, he, hsig, hn, ht, hr, hs, List.map_map, Function.comp_def] using hf.symm
                · obtain ⟨Q,resolver,agrees,reads⟩ := frame
                  have replay := projectFlatGo_frame resolver n rest _ _ agrees (reads n) hs
                  rw [Cursor.resume_flat hr, projectFlat_view hc, replay]; rfl

/-- Witness the states chosen by the signed Steps constructors. After an
issue the next chosen state must agree with the evaluated prefix on the issuing
agent's view. Other agents' state is unrestricted. -/
inductive ViewStableSteps (args : LaunchArgs) :
    Cursor → DistState → List (DistState × (Segment ⊕ Event)) → Prop where
  | finish {pc σ} (ranks : σ.numRanks = args.numRanks)
      (issue : (agentProgram args).next pc σ = .finish) :
      ViewStableSteps args pc σ [(σ, .inl ((agentProgram args).segment pc))]
  | emit {pc σ τ e es k vs observed} (ranks : σ.numRanks = args.numRanks)
      (issue : (agentProgram args).next pc σ = .emitGroup e es k)
      (arity : vs.length = es.length + 1)
      (view : ∀ ready, pc.prepare args (σ.view args.agent) = some ready →
        τ.view args.agent = ready.evaluated.state)
      (more : ViewStableSteps args (k vs) τ observed) :
      ViewStableSteps args pc σ ((σ, .inl ((agentProgram args).segment pc)) ::
        ((e :: es).map (fun x => (σ, .inr x.event)) ++ observed))

/-- Each interleaving can modify cells outside the actual suffix frame.
State-independent resolvers contribute no additional memory reads. -/
inductive FramedSteps (args : LaunchArgs) :
    Cursor → DistState → List (DistState × (Segment ⊕ Event)) → Prop where
  | finish {pc σ} (ranks : σ.numRanks = args.numRanks)
      (issue : (agentProgram args).next pc σ = .finish) :
      FramedSteps args pc σ [(σ, .inl ((agentProgram args).segment pc))]
  | emit {pc σ τ e es k vs observed} (ranks : σ.numRanks = args.numRanks)
      (issue : (agentProgram args).next pc σ = .emitGroup e es k)
      (arity : vs.length = es.length + 1)
      (frame : ∀ ready group rest, pc.prepare args (σ.view args.agent) = some ready →
        ready.next = some (group,rest) → SuffixFrame args rest ready.evaluated.state (τ.view args.agent))
      (more : FramedSteps args (k vs) τ observed) :
      FramedSteps args pc σ ((σ, .inl ((agentProgram args).segment pc)) ::
        ((e :: es).map (fun x => (σ, .inr x.event)) ++ observed))

/-- Whole-view stability is a special case, including an arbitrary resolver. -/
theorem ViewStableSteps.framed {args pc σ observed} (p : ViewStableSteps args pc σ observed) :
    FramedSteps args pc σ observed := by
  induction p with
  | finish ranks issue => exact .finish ranks issue
  | emit ranks issue arity same _ ih =>
    refine .emit ranks issue arity (fun ready _ _ ok _ => ?_) ih
    rw [same ready ok]
    exact SuffixFrame.refl _ _ _

/-- The dynamic cursor path is independent of any flat projection. -/
theorem FramedSteps.steps {args pc σ observed} (path : FramedSteps args pc σ observed) :
    (agentProgram args).Steps pc (observed.map Prod.snd) := by
  induction path with
  | finish _ issue => exact .finish issue
  | emit _ issue arity _ _ ih => simpa using AgentProgram.Steps.emitGroup issue arity ih

/-- Segments are observed at the states of the cursor derivation. Their other
state inputs may select different paths. Events retain signed Steps ordering. -/
def AgreesAt : DistState × (Segment ⊕ Event) → Segment ⊕ Event → Prop
  | (σ, .inl a), .inl b =>
    a.agent = b.agent ∧ a.run σ = b.run σ ∧ a.reads σ = b.reads σ ∧ a.writes σ = b.writes σ
  | (_, .inr a), .inr b => a = b
  | _, _ => False

/-- A framed cursor execution has a flat execution with equal events and
equal segment results and footprints at every chosen state. Its own signed
Steps derivation is available separately from `FramedSteps.steps`.
The initial projection is for the actual initial view; each later projection
follows from `projectFlat_continuation`, including for arbitrary event results. -/
theorem agentProgram_projectFlat_steps {args : LaunchArgs} {pc : Cursor} {σ : DistState}
    {observed : List (DistState × (Segment ⊕ Event))} (path : FramedSteps args pc σ observed)
    {cuts : Nat} {flat : List (Stmt ⊕ Emission)} (clear : pc.returned = none)
    (projection : projectFlat args cuts pc (σ.view args.agent) = some flat) :
    ∃ trace, (AgentProgram.ofBody args.agent .executingAgent).Steps flat trace ∧
        List.Forall₂ AgreesAt observed trace := by
  induction path generalizing cuts flat with
  | @finish pc σ ranks issue =>
    obtain ⟨run, reads, writes, same⟩ := agentProgram_projectFlat_agrees ranks clear projection
    rw [issue] at same
    cases hf : (AgentProgram.ofBody args.agent .executingAgent).next flat σ with
    | finish =>
      exact ⟨_, .finish hf, .cons ⟨rfl, run, reads, writes⟩ .nil⟩
    | emitGroup => simp [hf, sameIssue] at same
  | @emit pc σ τ e es k vs observed ranks issue arity view more ih =>
    obtain ⟨run, reads, writes, _⟩ := agentProgram_projectFlat_agrees ranks clear projection
    cases hc : args.agent.cta? with
    | none => simp [projectFlat, projectFlatSites, hc] at projection
    | some c =>
      cases hp : pc.prepare args (σ.view args.agent) with
      | none => simp [agentProgram, prepareIn, hc, ranks, hp] at issue
      | some ready =>
        cases hn : ready.next with
        | none => simp [agentProgram, prepareIn, hc, ranks, hp, hn] at issue
        | some pair =>
          obtain ⟨group, rest⟩ := pair
          obtain ⟨n, tail, _, empty, _, head, returned, nextTail⟩ :=
            projectFlat_continuation projection hp hn (view ready group rest hp hn)
          have pre : prepareIn args pc σ = some ready := by simp [prepareIn, hc, ranks, hp]
          have dyn : (agentProgram args).next pc σ =
              .emitGroup (group.head.emission args.agent) [] (rest.resume group) := by
            simp [agentProgram, pre, hn, empty]
          cases dyn.symm.trans issue
          obtain ⟨resume, projected⟩ := nextTail vs
          obtain ⟨flatTrace, flatSteps, agree⟩ := ih (by rw [resume]; exact returned) projected
          let event := group.head.emission args.agent
          have advance : (AgentProgram.ofBody args.agent .executingAgent).next flat σ =
              .emitGroup event [] (fun _ => tail) := by
            rw [head]
            simp [AgentProgram.ofBody, (flatPrefix ready.evaluated.code (.inr event :: tail)).2, event]
          exact ⟨_, AgentProgram.Steps.emitGroup advance arity flatSteps,
            .cons ⟨rfl, run, reads, writes⟩ (.cons rfl agree)⟩

/-- Record the first chosen state of a signed cursor trace. Later choices
remain those of the signed Steps relation. -/
inductive CursorStepsAt (args : LaunchArgs) (pc : Cursor) (σ : DistState) :
    List (Segment ⊕ Event) → Prop where
  | finish (h : (agentProgram args).next pc σ = .finish) :
      CursorStepsAt args pc σ [.inl ((agentProgram args).segment pc)]
  | emit {e es k vs tail} (h : (agentProgram args).next pc σ = .emitGroup e es k)
      (arity : vs.length = es.length + 1) (more : (agentProgram args).Steps (k vs) tail) :
      CursorStepsAt args pc σ (.inl ((agentProgram args).segment pc) ::
        ((e :: es).map (fun x => .inr x.event) ++ tail))

theorem CursorStepsAt.steps {args pc σ trace} (atState : CursorStepsAt args pc σ trace) :
    (agentProgram args).Steps pc trace := by
  cases atState with
  | finish h => exact .finish h
  | emit h arity more => exact .emitGroup h arity more

/-- A cursor path through its first failed suffix frame. The last observed
group has already issued. The updated view selected for its continuation is
the first one for which the original flat suffix is no longer justified. -/
inductive UntilUnstable (args : LaunchArgs) :
    Cursor → DistState → List (DistState × (Segment ⊕ Event)) → List (Segment ⊕ Event) → Prop where
  | stop {pc} {σ τ : DistState} {e es k vs ready group rest later}
      (ranks : σ.numRanks = args.numRanks)
      (issue : (agentProgram args).next pc σ = .emitGroup e es k)
      (arity : vs.length = es.length + 1)
      (prepared : pc.prepare args (σ.view args.agent) = some ready)
      (next : ready.next = some (group,rest))
      (unstable : ¬ SuffixFrame args rest ready.evaluated.state (τ.view args.agent))
      (suffix : CursorStepsAt args (k vs) τ later) :
      UntilUnstable args pc σ ((σ, .inl ((agentProgram args).segment pc)) ::
        (e :: es).map (fun x => (σ, .inr x.event))) later
  | emit {pc σ τ e es k vs earlier later}
      (ranks : σ.numRanks = args.numRanks)
      (issue : (agentProgram args).next pc σ = .emitGroup e es k)
      (arity : vs.length = es.length + 1)
      (frame : ∀ ready group rest, pc.prepare args (σ.view args.agent) = some ready →
        ready.next = some (group,rest) → SuffixFrame args rest ready.evaluated.state (τ.view args.agent))
      (more : UntilUnstable args (k vs) τ earlier later) :
      UntilUnstable args pc σ ((σ, .inl ((agentProgram args).segment pc)) ::
        ((e :: es).map (fun x => (σ, .inr x.event)) ++ earlier)) later

theorem UntilUnstable.steps {args pc σ observed later}
    (p : UntilUnstable args pc σ observed later) :
    (agentProgram args).Steps pc (observed.map Prod.snd ++ later) := by
  induction p with
  | stop _ issue arity _ _ _ suffix =>
    simpa using AgentProgram.Steps.emitGroup issue arity suffix.steps
  | emit _ issue arity _ _ ih =>
    simpa [List.append_assoc] using AgentProgram.Steps.emitGroup issue arity ih

private theorem issuedEvents_agree (σ : DistState) (events : List Emission) :
    List.Forall₂ AgreesAt (events.map (fun x => (σ, .inr x.event)))
      (events.map (fun x => .inr x.event)) := by
  induction events with
  | nil => exact .nil
  | cons _ _ ih => exact .cons rfl ih

/-- Along the supplied path, the two signed executions agree on each observed
segment and event, including the group issued at the chosen stopping point.
Prefix agreement uses only `ranks`, `issue` and `arity` from `UntilUnstable.stop`
and ignores its `prepared`, `next`, `unstable` and `suffix` fields; it does not
establish minimality of the stopping point. See `UntilUnstable.stop_no_suffixFrame`
and `agentProgram_projectFlat_untilUnstable_boundary` for conclusions that
consume `prepared`, `next` and `unstable`. -/
theorem agentProgram_projectFlat_untilUnstable {args : LaunchArgs} {pc : Cursor} {σ : DistState}
    {observed : List (DistState × (Segment ⊕ Event))} {later : List (Segment ⊕ Event)}
    (path : UntilUnstable args pc σ observed later) {cuts : Nat} {flat : List (Stmt ⊕ Emission)}
    (clear : pc.returned = none)
    (projection : projectFlat args cuts pc (σ.view args.agent) = some flat) :
    ∃ before after, (AgentProgram.ofBody args.agent .executingAgent).Steps flat (before ++ after) ∧
      List.Forall₂ AgreesAt observed before := by
  induction path generalizing cuts flat with
  | @stop pc σ τ e es k vs ready group rest later ranks issue arity _ _ _ _ =>
    obtain ⟨run, reads, writes, same⟩ := agentProgram_projectFlat_agrees ranks clear projection
    rw [issue] at same
    cases hf : (AgentProgram.ofBody args.agent .executingAgent).next flat σ with
    | finish => simp [hf, sameIssue] at same
    | emitGroup f fs next =>
      rw [hf] at same
      obtain ⟨rfl,rfl⟩ := same
      let future := slice args.agent (next vs) .executingAgent
      have suffix : (AgentProgram.ofBody args.agent .executingAgent).Steps (next vs) future :=
        (AgentProgram.ofBody_steps _ _ _ .executingAgent).mpr rfl
      exact ⟨(.inl ((AgentProgram.ofBody args.agent .executingAgent).segment flat) :: (e :: es).map (fun (x : Emission) => (Sum.inr (Emission.event x) : Segment ⊕ Event))),
        future, AgentProgram.Steps.emitGroup hf arity suffix,
        .cons ⟨rfl,run,reads,writes⟩ (issuedEvents_agree _ _)⟩
  | @emit pc σ τ e es k vs earlier later ranks issue arity frame _ ih =>
    obtain ⟨run, reads, writes, _⟩ := agentProgram_projectFlat_agrees ranks clear projection
    cases hc : args.agent.cta? with
    | none => simp [projectFlat, projectFlatSites, hc] at projection
    | some c =>
      cases hp : pc.prepare args (σ.view args.agent) with
      | none => simp [agentProgram, prepareIn, hc, ranks, hp] at issue
      | some ready =>
        cases hn : ready.next with
        | none => simp [agentProgram, prepareIn, hc, ranks, hp, hn] at issue
        | some pair =>
          obtain ⟨group, rest⟩ := pair
          obtain ⟨n, tail, _, empty, _, head, returned, nextTail⟩ :=
            projectFlat_continuation projection hp hn (frame ready group rest hp hn)
          have pre : prepareIn args pc σ = some ready := by simp [prepareIn, hc, ranks, hp]
          have dyn : (agentProgram args).next pc σ =
              .emitGroup (group.head.emission args.agent) [] (rest.resume group) := by
            simp [agentProgram, pre, hn, empty]
          cases dyn.symm.trans issue
          obtain ⟨resume, projected⟩ := nextTail vs
          obtain ⟨before,after,flatSteps,agree⟩ := ih (by rw [resume]; exact returned) projected
          let event := group.head.emission args.agent
          have advance : (AgentProgram.ofBody args.agent .executingAgent).next flat σ =
              .emitGroup event [] (fun _ => tail) := by
            rw [head]
            simp [AgentProgram.ofBody, (flatPrefix ready.evaluated.code (.inr event :: tail)).2, event]
          exact ⟨.inl ((AgentProgram.ofBody args.agent .executingAgent).segment flat) :: .inr event.event :: before,
            after, AgentProgram.Steps.emitGroup advance arity flatSteps,
            .cons ⟨rfl,run,reads,writes⟩ (.cons rfl agree)⟩

/-- An `UntilUnstable` path yields a cut where `prepare` succeeds with a next
group, and `SuffixFrame` fails between its continuation state and some view
`τ'`. The statement does not relate these witnesses to the path. -/
theorem UntilUnstable.stop_no_suffixFrame {args : LaunchArgs} {pc : Cursor} {σ : DistState}
    {observed : List (DistState × (Segment ⊕ Event))} {later : List (Segment ⊕ Event)}
    (path : UntilUnstable args pc σ observed later) :
    ∃ (pc' : Cursor) (σ' τ' : DistState) (ready : CutResult) (group : SiteGroup) (rest : Cursor),
      pc'.prepare args (σ'.view args.agent) = some ready ∧
      ready.next = some (group, rest) ∧
      ¬ SuffixFrame args rest ready.evaluated.state (τ'.view args.agent) := by
  induction path with
  | @stop pc σ τ _ _ _ _ ready group rest _ _ _ _ prepared next unstable _ =>
    exact ⟨pc, σ, τ, ready, group, rest, prepared, next, unstable⟩
  | emit _ _ _ _ _ ih => exact ih

/-- Along an `UntilUnstable` path from a flat projection, there exists a cut
at which `projectFlat` succeeds and the `SuffixFrame` hypothesis of
`projectFlat_continuation` fails. The statement exposes existential witnesses
and rules out `projectFlat_continuation`'s frame hypothesis at that cut; it
does not relate those witnesses to the path or to the original `flat` (#884). -/
theorem agentProgram_projectFlat_untilUnstable_boundary {args : LaunchArgs} {pc : Cursor}
    {σ : DistState} {observed : List (DistState × (Segment ⊕ Event))}
    {later : List (Segment ⊕ Event)}
    (path : UntilUnstable args pc σ observed later) {cuts : Nat} {flat : List (Stmt ⊕ Emission)}
    (clear : pc.returned = none)
    (projection : projectFlat args cuts pc (σ.view args.agent) = some flat) :
    ∃ (pc' : Cursor) (σ' τ' : DistState) (ready : CutResult) (group : SiteGroup) (rest : Cursor)
      (n : Nat) (flat' : List (Stmt ⊕ Emission)),
      projectFlat args (n + 1) pc' (σ'.view args.agent) = some flat' ∧
      pc'.prepare args (σ'.view args.agent) = some ready ∧
      ready.next = some (group, rest) ∧
      ¬ SuffixFrame args rest ready.evaluated.state (τ'.view args.agent) := by
  induction path generalizing cuts flat with
  | @stop pc σ τ _ _ _ _ ready group rest _ _ _ _ prepared next unstable _ =>
    cases hc : args.agent.cta? with
    | none => simp [projectFlat, projectFlatSites, hc] at projection
    | some c =>
      cases cuts with
      | zero =>
        rw [projectFlat_view hc] at projection
        cases he : pc.enter (σ.view args.agent) with
        | none => simp [projectFlatGo, prepared, he] at projection
        | some entered =>
          cases hsig : stmtsNoNvshmemFast args ready.evaluated.code entered <;>
            simp [projectFlatGo, prepared, he, hsig, next] at projection
      | succ n =>
        exact ⟨pc, σ, τ, ready, group, rest, n, flat, projection, prepared, next, unstable⟩
  | @emit pc σ τ e es k vs earlier later ranks issue arity frame _ ih =>
    cases hc : args.agent.cta? with
    | none => simp [projectFlat, projectFlatSites, hc] at projection
    | some c =>
      cases hp : pc.prepare args (σ.view args.agent) with
      | none => simp [agentProgram, prepareIn, hc, ranks, hp] at issue
      | some ready =>
        cases hn : ready.next with
        | none => simp [agentProgram, prepareIn, hc, ranks, hp, hn] at issue
        | some pair =>
          obtain ⟨group, rest⟩ := pair
          obtain ⟨n, tail, _, empty, _, _, returned, nextTail⟩ :=
            projectFlat_continuation projection hp hn (frame ready group rest hp hn)
          have pre : prepareIn args pc σ = some ready := by simp [prepareIn, hc, ranks, hp]
          have dyn : (agentProgram args).next pc σ =
              .emitGroup (group.head.emission args.agent) [] (rest.resume group) := by
            simp [agentProgram, pre, hn, empty]
          cases dyn.symm.trans issue
          obtain ⟨resume, projected⟩ := nextTail vs
          exact ih (by rw [resume]; exact returned) projected

#print axioms agentProgram_projectFlat_untilUnstable
#print axioms UntilUnstable.stop_no_suffixFrame
#print axioms agentProgram_projectFlat_untilUnstable_boundary

#print axioms projectFlat_eq_of_frames
#print axioms projectFlat_frame
#print axioms projectFlat_reproject_step
#print axioms FramedSteps.steps
#print axioms projectFlat_of_normalized_view
#print axioms projectFlat_continuation
#print axioms agentProgram_projectFlat_steps

#print axioms agentProgram_projectFlat_agrees
#print axioms agentProgram_projectFlat_step

/-- A successful flat projection supplies the body run by `AgentProgram.ofBody`.
Its traces are the slices of that body, using the signed S3.3 statement (#45).
For the cursor's complete annotated trace, use `agentProgram_projectFlat_steps`.
Its first projection uses the initial agent view. It reprojects the resumed
cursor after every event when its callback support and all remaining reads
are preserved. Outside that frame, the tail must be projected anew. A flat body
prepared from `default` instead needs equality after CTA program IDs have
been installed, or a separate proof that both views select the same trace. -/
theorem flat_steps (args : LaunchArgs) (pc : Cursor) (state : BlockState) (cuts : Nat)
    (trace : List (Segment ⊕ Event)) :
    (projectFlat args cuts pc state).map
      (fun flat => (AgentProgram.ofBody args.agent .executingAgent).Steps flat trace) =
    (projectFlat args cuts pc state).map (fun flat => trace = slice args.agent flat .executingAgent) := by
  cases projectFlat args cuts pc state with
  | none => rfl
  | some flat => exact congrArg some (propext (AgentProgram.ofBody_steps args.agent flat trace .executingAgent))

/-- The plain-kernel entry point for a kernel without atomics uses the
existing algorithm body directly. `Body.ofKernel` cuts the atomics of any
other kernel (#696). -/
def projectPlain (k : Kernel) : Option (List (Stmt ⊕ Emission)) :=
  if noAtomicStmts k.body then some (k.body.map Sum.inl) else none

theorem projectPlain_noSync (c : Cta) (k : Kernel) (h : noAtomicStmts k.body = Bool.true) :
    (projectPlain k).map (slice (.cta c)) = some [.inl (Segment.ofStmts (.cta c) k.body)] := by
  simp [projectPlain, h, slice_noSync, BodySpelling.statements]

private theorem inr_not_mem_stmts (body : List Stmt) (e : Emission) :
    Sum.inr e ∉ body.map Sum.inl := by
  simp

/-- The S3.4 semantic corollary, from the signed `exec_noSync_eq_exec` (#46). -/
theorem projectPlain_step (c : Cta) (k : Kernel) (h : noAtomicStmts k.body = Bool.true)
    (σ σ' : DistState) (next : Next (List (Stmt ⊕ Emission))) :
    ((projectPlain k).map fun flat => (AgentProgram.ofBody (.cta c)).Step flat σ σ' next) =
      some ((exec k (σ.block c.rank c.pid)).map (σ.setBlock c.rank c.pid) = some σ' ∧
        next = .finish) := by
  have proj : projectPlain k = some (k.body.map Sum.inl) := by simp [projectPlain, h]
  rw [proj]
  change some ((AgentProgram.ofBody (.cta c)).Step (k.body.map Sum.inl) σ σ' next) = some _
  congr 1
  apply propext
  exact exec_noSync_eq_exec c k _ (by simp) (inr_not_mem_stmts k.body) σ σ' next

/-! Obligation Q3 (a) condition 1 of #696, owned by #46, discharged in the
soundness direction (F4). For a kernel with atomic statements and no
distributed call, running `agentProgram` from `(Body.ofKernel k).start`
sequentially as its one CTA agent, firing each update by `Fire.update`, gives
the result of upstream `exec k`, apart from the lifted registers, which are
fresh for `k` (#755, #758): `seqRun_ofKernel_exec`, under the identity launch
order at every site. It composes the cursor simulation (`seqRun_readBack`,
F2) with the register frame (`exec_of_readBack`, F3); the atomic legs rest on
`atomicLanes_identity` and the lane fold of F1, and the atomic-free case is
`agentProgram_ofKernel_noAtomic`. Not proved: the converse (a successful
`exec k` has a run; it fails for `atomicRMW` and block-pointer atomics, which
stay code and have no projection), other lane orders (false for the float
dtypes), and that a scheduler `FireGroup` run maps to a `SeqRun`. A committed
run with two fired updates is `loopAtomic_seqRun` in
`tests/lean/dist/SegmentBridge.lean`. -/

/-- The atomic-free case of Q3 (a) condition 1 (#46). From the start of an
atomic-free kernel, the one CTA agent takes one step: upstream `exec k` on the
block state of the CTA, written back, then it finishes. Nothing is lifted, so
the result is exact. -/
theorem agentProgram_ofKernel_noAtomic {args : LaunchArgs} {c : Cta}
    (hagent : args.agent = .cta c) (hrank : c.rank < args.numRanks)
    (k : Kernel) (h : noAtomicStmts k.body = Bool.true)
    {σ σ' : DistState} (hranks : σ.numRanks = args.numRanks) (n : Next Cursor) :
    (agentProgram args).Step (Body.ofKernel k).start σ σ' n ↔
      (exec k (σ.block c.rank c.pid)).map (σ.setBlock c.rank c.pid) = some σ' ∧
        n = .finish := by
  have hargs : (args.agent.cta?.isSome && args.agent.rankOf < args.numRanks) = Bool.true := by
    simp [hagent, Agent.cta?, Agent.rankOf, hrank]
  have hprep : prepareIn args (Body.ofKernel k).start σ =
      (stepStmts k.body (σ.view args.agent)).map fun after => ⟨⟨after, k.body⟩, none⟩ := by
    simp [prepareIn, hagent, Agent.cta?, hranks, Cursor.prepare_ofKernel_noAtomic k h args _ hargs]
  have henter : enterDist args (Body.ofKernel k).start σ = some σ := by
    simp [enterDist, Body.start]
  have hview : σ.view args.agent = σ.block c.rank c.pid := by rw [hagent]; rfl
  have hset : ∀ b, σ.setView args.agent b = σ.setBlock c.rank c.pid b := by
    rw [hagent]; exact fun _ => rfl
  rw [hview] at hprep
  simp only [AgentProgram.Step, agentProgram, hprep, henter, exec, Segment.ofStmts_run_view]
  cases hrun : stepStmts k.body (σ.block c.rank c.pid) <;> simp [eq_comm (a := n), hrun, hview, hset]

#print axioms flat_steps
#print axioms projectPlain_noSync
#print axioms inr_not_mem_stmts
#print axioms projectPlain_step
#print axioms agentProgram_ofKernel_noAtomic

/-! ### The S3 bridge for atomics (#696)

`SiteEvent.atomic` is the source tag of a documented atomic. The composed
lowering builds it in two places only: `projectAccess` for the add plan of
`language_extra.atomic_add` and scoped `tl.atomic_add`, and `atomicLanes` for
a base `Stmt.atomicAdd`. Every other site event carries no update payload. -/

/-- Only the atomic tag carries an update payload, and it is `toValue` of its operation. -/
theorem SiteEvent.emission_update {a : Agent} {e : SiteEvent} {f : MemCell → MemCell}
    (h : (e.emission a).data = .update f) :
    ∃ addr mode op, e = .atomic addr mode op ∧ (e.emission a).data = op.toValue ∧ f = op.apply := by
  cases e with
  | mk event store => cases store <;> simp [SiteEvent.emission] at h
  | ldAcquire wait => simp [SiteEvent.emission] at h
  | threadZero c event => simp [SiteEvent.emission] at h
  | atomic addr mode op =>
    refine ⟨addr, mode, op, rfl, rfl, ?_⟩
    simp only [SiteEvent.emission, AtomicOp.toValue, AccessValue.update.injEq] at h
    exact h.symm

/-- The projection theorem of the S3 bridge. Every emission with an update
payload `f`, in the head or the tail of a group issued by the projected program
from any cursor and state, is the update access of an atomic site event whose
payload is `toValue op`, so `f = op.apply` for an `AtomicOp` `op`. -/
theorem agentProgram_update_documented {args : LaunchArgs} {pc : Cursor} {σ : DistState}
    {head : Emission} {tail : List Emission} {k : List (Option MemCell) → Cursor}
    (hnext : (agentProgram args).next pc σ = .emitGroup head tail k)
    {x : Emission} (hx : x ∈ head :: tail) {f : MemCell → MemCell} (hf : x.data = .update f) :
    ∃ addr mode op, x = (SiteEvent.atomic addr mode op).emission args.agent ∧
      x.event = .access .update addr mode ∧ x.data = op.toValue ∧ f = op.apply := by
  simp only [agentProgram] at hnext
  split at hnext
  · cases hnext
  · rename_i group rest _
    cases hnext
    obtain ⟨e, rfl⟩ : ∃ e : SiteEvent, x = e.emission args.agent := by
      simp only [List.mem_cons, List.mem_map] at hx
      rcases hx with rfl | ⟨e, -, rfl⟩
      exacts [⟨_, rfl⟩, ⟨_, rfl⟩]
    obtain ⟨addr, mode, op, rfl, hv, hfa⟩ := SiteEvent.emission_update hf
    exact ⟨addr, mode, op, rfl, rfl, hv, hfa⟩

/-- The same law for a flat projection. -/
theorem projectFlat_update_documented {args : LaunchArgs} {cuts : Nat} {pc : Cursor}
    {state : BlockState} {flat : List (Stmt ⊕ Emission)}
    (hflat : projectFlat args cuts pc state = some flat)
    {x : Emission} (hx : .inr x ∈ flat) {f : MemCell → MemCell} (hf : x.data = .update f) :
    ∃ addr mode op, x = (SiteEvent.atomic addr mode op).emission args.agent ∧
      x.data = op.toValue ∧ f = op.apply := by
  simp only [projectFlat, Option.map_eq_some_iff] at hflat
  obtain ⟨sites, -, rfl⟩ := hflat
  simp only [List.mem_map] at hx
  obtain ⟨item, -, hitem⟩ := hx
  cases item with
  | inl _ => cases hitem
  | inr e =>
    cases hitem
    obtain ⟨addr, mode, op, rfl, hv, hfa⟩ := SiteEvent.emission_update hf
    exact ⟨addr, mode, op, rfl, hv, hfa⟩

/-- Upstream agreement (#696). A scalar base `Stmt.atomicAdd` with no mask,
issued by a CTA, has one update. When it fires, it writes the cell that
upstream `stepStmt` writes on the block state of that CTA, and it returns the
old cell. -/
theorem baseAtomic_fire_agrees {P : Type} {l : Launch P} {s : Machine} {args : LaunchArgs}
    {c : Cta} (hagent : args.agent = .cta c) {site : Nat} {dtype : TileDType}
    {numeric : NumericDType dtype} {mem : MemAccess dtype []} {value : Op dtype []}
    {lanes : List SiteEvent}
    (hlanes : atomicLanes args site numeric [] mem value .none (s.mem.block c.rank c.pid) =
      some lanes) :
    ∃ e after region offset, lanes = [e] ∧
      stepStmt (.atomicAdd numeric [] mem value .none) (s.mem.block c.rank c.pid) = some after ∧
      e.event = .access .update (ViewName.address args.agent region offset) baseAtomicMode ∧
      ∀ {mem' : DistState} {pending : List Outstanding} {old : Option MemCell},
        Fire l s (e.emission args.agent) mem' pending old →
          mem'.cell (ViewName.address args.agent region offset) = after.mem region offset ∧
          old = some ((s.mem.block c.rank c.pid).mem region offset) := by
  obtain ⟨region, offset, v, -, rfl, hstep⟩ := atomicLanes_scalar hlanes
  refine ⟨_, _, region, offset, rfl, hstep, rfl, ?_⟩
  intro mem' pending old hfire
  simp only [SiteEvent.emission, AtomicOp.toValue] at hfire
  cases hfire
  have hcell : s.mem.cell (ViewName.address args.agent region offset) =
      (s.mem.block c.rank c.pid).mem region offset := by
    rw [hagent]; rfl
  rw [l.cells.read_same, hcell, AtomicOp.apply_add]
  exact ⟨rfl, rfl⟩

/-- The upstream fold of a base atomic, written on its evaluated operands. -/
private theorem stepStmt_atomicAdd_fold {dtype : TileDType} {numeric : NumericDType dtype}
    {shape : TileShape} {mem : MemAccess dtype shape} {value : Op dtype shape}
    {mask : MaskOpt dtype shape} {state : BlockState} {values : Tile dtype shape}
    {active : TileIndex shape → Bool} {cell : TileIndex shape → RegionName × Nat}
    (hv : evalOp value state = some values) (ha : atomicActive state mask = some active)
    (hc : atomicCell state mem = some cell) :
    stepStmt (.atomicAdd numeric shape mem value mask) state =
      some ((TileShape.allIndices shape).foldl (fun acc i =>
        if active i then
          acc.writeMemTyped dtype (cell i).1 (cell i).2
            (numeric.add (acc.readMemValue dtype (cell i).1 (cell i).2) (values.data i))
        else acc) state) := by
  cases mem with
  | blockPtr => simp [atomicCell] at hc
  | region region off =>
    simp only [atomicCell, Option.map_eq_some_iff] at hc
    obtain ⟨offsets, ho, rfl⟩ := hc
    cases mask <;> rw [stepStmt] <;> simp only [atomicActive, Option.map_eq_some_iff, Option.some.injEq] at ha <;>
      (try obtain ⟨_, hm, rfl⟩ := ha) <;> simp [*]
  | ptr ptr =>
    simp only [atomicCell, Option.map_eq_some_iff] at hc
    obtain ⟨ptrs, hp, rfl⟩ := hc
    cases mask <;> rw [stepStmt] <;> simp only [atomicActive, Option.map_eq_some_iff, Option.some.injEq] at ha <;>
      (try obtain ⟨_, hm, rfl⟩ := ha) <;> simp [*]

/-- An update at a cell named by a CTA changes that one cell of the block
state of the CTA (the cell writes of S1.5). -/
private theorem block_put_address {P : Type} (l : Launch P) (σ : DistState) (c : Cta)
    (n : RegionName) (i : Nat) (v : MemCell) :
    (l.cells.put σ (ViewName.address (.cta c) n i) v).block c.rank c.pid =
      { σ.block c.rank c.pid with mem := fun n' i' =>
          if n' = n ∧ i' = i then v else (σ.block c.rank c.pid).mem n' i' } := by
  have hlocal : { σ.block c.rank c.pid with
      mem := (l.cells.put σ (ViewName.address (.cta c) n i) v).block c.rank c.pid |>.mem } =
      (l.cells.put σ (ViewName.address (.cta c) n i) v).block c.rank c.pid :=
    l.cells.local_frame σ _ v (.cta c)
  rw [← hlocal]
  dsimp only
  congr 1
  funext n' i'
  change (l.cells.put σ _ v).cell (ViewName.address (.cta c) n' i') = _
  by_cases h : n' = n ∧ i' = i
  · obtain ⟨rfl, rfl⟩ := h
    simp [l.cells.read_same]
  · rw [l.cells.read_other _ _ _ _ ?_, if_neg h]
    · rfl
    intro heq
    have hi : i' = i := congrArg Addr.offset heq
    subst hi
    exact h ⟨ViewName.address_injective (.cta c) i' heq, rfl⟩

/-- A typed write changes one cell. -/
private theorem writeMemTyped_eq (s : BlockState) (dtype : TileDType) (n : RegionName) (i : Nat)
    (x : TileCarrier dtype) :
    s.writeMemTyped dtype n i x = { s with mem := fun n' i' =>
      if n' = n ∧ i' = i then (s.writeMemTyped dtype n i x).mem n i else s.mem n' i' } := by
  cases dtype <;> simp only [BlockState.writeMemTyped, BlockState.writeMemAs] <;> congr 1

/-- Fire each site event of `es` as its own group, in order (#46). Each lane
of a base atomic is its own group (`visitNode`), so the sequential run fires
its lanes one by one. -/
inductive FireEach {P : Type} (l : Launch P) (a : Agent) : Machine → List SiteEvent → Machine → Prop
  | nil (s : Machine) : FireEach l a s [] s
  | cons {s : Machine} {e : SiteEvent} {mem : DistState} {pending : List Outstanding}
      {v : Option MemCell} {es : List SiteEvent} {t : Machine}
      (fire : Fire l s (e.emission a) mem pending v)
      (rest : FireEach l a ⟨mem, s.history ++ [.issued a (e.emission a)], pending⟩ es t) :
      FireEach l a s (e :: es) t

/-- Updates always fire: a list of atomic site events has a sequential run
from every machine. -/
theorem FireEach.exists_of_atomic {P : Type} (l : Launch P) (a : Agent) :
    ∀ {lanes : List SiteEvent}, (∀ e ∈ lanes, ∃ addr mode op, e = .atomic addr mode op) →
      ∀ s, ∃ t, FireEach l a s lanes t
  | [], _, s => ⟨s, .nil s⟩
  | e :: es, h, s => by
    obtain ⟨addr, mode, op, rfl⟩ := h e List.mem_cons_self
    obtain ⟨t, ht⟩ := FireEach.exists_of_atomic l a (fun x hx => h x (List.mem_cons_of_mem _ hx)) _
    exact ⟨t, .cons (.update _ _ _ _) ht⟩

/-- The lanes of a base atomic, fired in order from machine `s`, fold the
upstream lane writes over the block state of the CTA. -/
private theorem fireEach_fold {P : Type} {l : Launch P} {args : LaunchArgs} {c : Cta}
    (hagent : args.agent = .cta c) {dtype : TileDType} (numeric : NumericDType dtype)
    {shape : TileShape} (values : Tile dtype shape) (active : TileIndex shape → Bool)
    (cell : TileIndex shape → RegionName × Nat) :
    ∀ (L : List (TileIndex shape)) {s t : Machine} {lanes : List SiteEvent},
      (L.filter active).mapM (fun lane => do
        let addr := ViewName.address args.agent (cell lane).1 (cell lane).2
        guard (AccessibleAt args.symmetric args.agent addr)
        return SiteEvent.atomic addr baseAtomicMode (.add numeric (values.data lane))) = some lanes →
      FireEach l args.agent s lanes t →
      t.mem.block c.rank c.pid = L.foldl (fun acc i =>
        if active i then
          acc.writeMemTyped dtype (cell i).1 (cell i).2
            (numeric.add (acc.readMemValue dtype (cell i).1 (cell i).2) (values.data i))
        else acc) (s.mem.block c.rank c.pid)
  | [], s, t, lanes, hmap, hfire => by
    simp only [List.filter_nil, List.mapM_nil, Option.pure_def, Option.some.injEq] at hmap
    subst hmap
    cases hfire
    rfl
  | i :: L, s, t, lanes, hmap, hfire => by
    by_cases hi : active i
    · simp only [List.filter_cons_of_pos hi, List.mapM_cons, Option.bind_eq_bind, Option.pure_def] at hmap
      by_cases hacc : AccessibleAt args.symmetric args.agent
          (ViewName.address args.agent (cell i).1 (cell i).2)
      · simp only [hacc, guard_true, Option.pure_def, Option.bind_some, Option.bind_eq_some_iff,
          Option.some.injEq] at hmap
        obtain ⟨es, hes, rfl⟩ := hmap
        cases hfire with
        | cons fire rest =>
          simp only [SiteEvent.emission, AtomicOp.toValue] at fire
          cases fire
          rw [fireEach_fold hagent numeric values active cell L hes rest, List.foldl_cons, if_pos hi]
          congr 1
          rw [hagent, block_put_address, writeMemTyped_eq, ← AtomicOp.apply_add]
          rfl
      · simp [hacc] at hmap
    · simp only [List.filter_cons_of_neg hi] at hmap
      simpa [hi] using fireEach_fold hagent numeric values active cell L hmap hfire

/-- Upstream agreement for a whole base atomic (#46, generalising
`baseAtomic_fire_agrees`). A base `Stmt.atomicAdd` of any shape and mask,
issued by a CTA whose launch order is the identity at its site: firing its
updates in order, each as its own event, from machine `s` to `t` gives the
block state of the CTA that upstream `stepStmt` gives. Under another order,
lanes that share a cell add in another order, and the result can differ
because storing `⊥` (negative infinity) writes 0: with the cell at 1 and lanes
`⊥` then 5 on that cell, index order leaves 5 and the swapped order leaves 0. -/
theorem atomicLanes_fire_agrees {P : Type} {l : Launch P} {s t : Machine} {args : LaunchArgs}
    {c : Cta} (hagent : args.agent = .cta c) {site : Nat} (horder : ∀ n, args.order site n = 1)
    {dtype : TileDType} {numeric : NumericDType dtype} {shape : TileShape}
    {mem : MemAccess dtype shape} {value : Op dtype shape} {mask : MaskOpt dtype shape}
    {lanes : List SiteEvent}
    (hlanes : atomicLanes args site numeric shape mem value mask (s.mem.block c.rank c.pid) =
      some lanes)
    (hfire : FireEach l args.agent s lanes t) :
    stepStmt (.atomicAdd numeric shape mem value mask) (s.mem.block c.rank c.pid) =
      some (t.mem.block c.rank c.pid) := by
  rw [atomicLanes_identity horder] at hlanes
  simp only [Option.bind_eq_bind, Option.bind_eq_some_iff] at hlanes
  obtain ⟨values, hv, active, ha, cell, hc, hmap⟩ := hlanes
  rw [stepStmt_atomicAdd_fold hv ha hc, fireEach_fold hagent numeric values active cell _ hmap hfire]

#print axioms baseAtomic_fire_agrees
#print axioms atomicLanes_fire_agrees
#print axioms FireEach.exists_of_atomic
#print axioms SiteEvent.emission_update
#print axioms agentProgram_update_documented
#print axioms projectFlat_update_documented

/-! ### Cursor simulation (#46, F2)

The sequential run of `agentProgram` as its one CTA agent: a step, then the
single lane its group holds, fired by `Fire`, then the resumed cursor. From work
`[.code nodes]` it leaves the block state that upstream `stepStmts` of the
nodes' read-back (`Nodes.readBack`) computes. -/

/-- The lanes of a base atomic, applied in order to a block state by their
updates, fold the upstream lane writes. The block form of `fireEach_fold`. -/
private theorem laneRuns_fold {args : LaunchArgs} {dtype : TileDType} (numeric : NumericDType dtype)
    {shape : TileShape} (values : Tile dtype shape) (active : TileIndex shape → Bool)
    (cell : TileIndex shape → RegionName × Nat) :
    ∀ (L : List (TileIndex shape)) {b b' : BlockState} {lanes : List SiteEvent},
      (L.filter active).mapM (fun lane => do
        let addr := ViewName.address args.agent (cell lane).1 (cell lane).2
        guard (AccessibleAt args.symmetric args.agent addr)
        return SiteEvent.atomic addr baseAtomicMode (.add numeric (values.data lane))) = some lanes →
      WorkRuns args.agent (lanes.map fun e => .emit { head := e }) b b' →
      b' = L.foldl (fun acc i =>
        if active i then
          acc.writeMemTyped dtype (cell i).1 (cell i).2
            (numeric.add (acc.readMemValue dtype (cell i).1 (cell i).2) (values.data i))
        else acc) b
  | [], b, b', lanes, hmap, hrun => by
    simp only [List.filter_nil, List.mapM_nil, Option.pure_def, Option.some.injEq] at hmap
    subst hmap
    cases hrun
    rfl
  | i :: L, b, b', lanes, hmap, hrun => by
    by_cases hi : active i
    · simp only [List.filter_cons_of_pos hi, List.mapM_cons, Option.bind_eq_bind, Option.pure_def] at hmap
      by_cases hacc : AccessibleAt args.symmetric args.agent
          (ViewName.address args.agent (cell i).1 (cell i).2)
      · simp only [hacc, guard_true, Option.pure_def, Option.bind_some, Option.bind_eq_some_iff,
          Option.some.injEq] at hmap
        obtain ⟨es, hes, rfl⟩ := hmap
        cases hrun with
        | lane fire rest =>
          obtain ⟨n, j, mode, op, he, rfl⟩ := fire
          simp only [SiteEvent.atomic.injEq] at he
          obtain ⟨haddr, rfl, rfl⟩ := he
          have hj : (cell i).2 = j := congrArg Addr.offset haddr
          subst hj
          have hn : (cell i).1 = n := ViewName.address_injective args.agent _ haddr
          subst hn
          rw [laneRuns_fold numeric values active cell L hes rest, List.foldl_cons, if_pos hi]
          congr 1
          rw [writeMemTyped_eq, ← AtomicOp.apply_add]
      · simp [hacc] at hmap
    · simp only [List.filter_cons_of_neg hi] at hmap
      simpa [hi] using laneRuns_fold numeric values active cell L hmap hrun

/-- Under the identity lane order at every site, the lanes of a lifted atomic,
fired in order, give upstream `stepStmt` of the atomic on its registers. -/
theorem laneAgreement_of_identity {args : LaunchArgs} (horder : ∀ site n, args.order site n = 1) :
    LaneAgreement args := by
  intro id dtype numeric shape address value mask b b' lanes hl hrun
  unfold liftedLanes at hl
  rw [atomicLanes_identity (horder id)] at hl
  simp only [Option.bind_eq_bind, Option.bind_eq_some_iff] at hl
  obtain ⟨values, hv, active, ha, cell, hc, hmap⟩ := hl
  rw [stepStmt_atomicAdd_fold hv ha hc, laneRuns_fold numeric values active cell _ hmap hrun]

/-- The sequential run of `agentProgram` as the only running agent (#46, F2):
a step, then the single member of the group it issues, fired by `Fire`, then
the resumed cursor, until the step that finishes. -/
inductive SeqRun {P : Type} (l : Launch P) (args : LaunchArgs) : Cursor → Machine → Machine → Prop
  | finish {pc : Cursor} {s : Machine} {σ' : DistState}
      (step : (agentProgram args).Step pc s.mem σ' .finish) :
      SeqRun l args pc s { s with mem := σ' }
  | emit {pc : Cursor} {s t : Machine} {σ' mem : DistState} {e : Emission}
      {k : List (Option MemCell) → Cursor} {pending : List Outstanding} {v : Option MemCell}
      (step : (agentProgram args).Step pc s.mem σ' (.emitGroup e [] k))
      (fire : Fire l { s with mem := σ' } e mem pending v)
      (rest : SeqRun l args (k [v]) ⟨mem, s.history ++ [.issued args.agent e], pending⟩ t) :
      SeqRun l args pc s t

/-- A step of a CTA's cursor with no pending load result runs its prepared cut
and writes the cut state back as the CTA's view. -/
private theorem agentProgram_step_cut {args : LaunchArgs} {c : Cta} (hagent : args.agent = .cta c)
    {pc : Cursor} {σ σ' : DistState} {n : Next Cursor} (hret : pc.returned = none)
    (step : (agentProgram args).Step pc σ σ' n) :
    ∃ cut, pc.prepare args (σ.view args.agent) = some cut ∧
      σ'.view args.agent = cut.evaluated.state ∧
      n = match cut.next with
        | none => .finish
        | some (group, rest) => .emitGroup (group.head.emission args.agent)
            (group.tail.map (·.emission args.agent)) (rest.resume group) := by
  obtain ⟨hrun, hnext⟩ := step
  cases hp : prepareIn args pc σ with
  | none => simp [agentProgram, hp] at hrun
  | some cut =>
    have hprep : pc.prepare args (σ.view args.agent) = some cut := by
      unfold prepareIn at hp
      obtain ⟨_, _, hp⟩ := Option.bind_eq_some_iff.mp hp
      obtain ⟨_, _, hp⟩ := Option.bind_eq_some_iff.mp hp
      exact hp
    have henter : pc.enter (σ.view args.agent) = some (σ.view args.agent) := by
      cases hi : pc.invalid
      · simp [Cursor.enter, hret, hi]
      · simp [Cursor.prepare, Cursor.enter, hi] at hprep
    have hcode := Cursor.prepare_code_runs hprep henter
    have hdist : enterDist args pc σ = some σ := by simp [enterDist, hret]
    simp only [agentProgram, hp, hdist, Option.bind_eq_bind, Option.bind_some,
      Segment.ofStmts_run_view, hcode, Option.map_some, Option.some.injEq] at hrun
    subst hrun
    refine ⟨cut, hprep, DistState.view_setView_after_stepStmts (by rw [hagent]; rfl) σ _ hcode, ?_⟩
    rw [← hnext]
    simp only [agentProgram, hp, Option.bind_some]

private theorem seqRun_workRuns {P : Type} {l : Launch P} {args : LaunchArgs} {c : Cta}
    (hagent : args.agent = .cta c) (agree : LaneAgreement args) {pc : Cursor} {s t : Machine}
    (run : SeqRun l args pc s t) : pc.returned = none → (∀ x ∈ pc.work, x.ReadsBack args.agent) →
    WorkRuns args.agent pc.work (s.mem.view args.agent) (t.mem.view args.agent) := by
  induction run with
  | @finish pc s σ' step =>
    intro hret hwork
    obtain ⟨cut, hprep, hview, hn⟩ := agentProgram_step_cut hagent hret step
    obtain ⟨hfin, -⟩ := Cursor.prepare_workRuns agree hret hwork hprep
    cases hnext : cut.next with
    | none =>
      change WorkRuns args.agent pc.work (s.mem.view args.agent) (σ'.view args.agent)
      rw [hview]
      exact hfin hnext
    | some pair =>
      obtain ⟨g, r⟩ := pair
      rw [hnext] at hn
      cases hn
  | @emit pc s t σ' mem e k pending v step fire rest ih =>
    intro hret hwork
    obtain ⟨cut, hprep, hview, hn⟩ := agentProgram_step_cut hagent hret step
    obtain ⟨-, hcut⟩ := Cursor.prepare_workRuns agree hret hwork hprep
    cases hnext : cut.next with
    | none =>
      rw [hnext] at hn
      cases hn
    | some pair =>
      obtain ⟨g, r⟩ := pair
      rw [hnext] at hn
      simp only [Next.emitGroup.injEq] at hn
      obtain ⟨rfl, -, rfl⟩ := hn
      obtain ⟨⟨-, hgr, n, i, mode, op, hhead⟩, hrw, hback⟩ := hcut g r hnext
      have hk : r.resume g [v] = r := Cursor.resume_flat hgr _
      have ih' := ih (by rw [hk]; exact Cursor.prepare_rest_returned_none hprep hnext)
        (by rw [hk]; exact hrw)
      rw [hk] at ih'
      refine hback _ _ ⟨n, i, mode, op, hhead, ?_⟩ ih'
      rw [hhead] at fire
      simp only [SiteEvent.emission, AtomicOp.toValue] at fire
      cases fire
      rw [← hview]
      revert hhead
      rw [hagent]
      intro _
      change (l.cells.put σ' _ _).block c.rank c.pid = _
      rw [block_put_address]
      rfl

/-- Cursor simulation (#46, F2). A sequential run of `agentProgram` from a
cursor with work `[.code nodes]` and no pending load result, as a CTA whose
launch order is the identity at every site (`horder` quantifies over all
sites, not only atomic ones), leaves the block state of
the CTA that upstream `stepStmts` of the nodes' read-back computes: an atomic
node as `atomicAdd` on its registers, a lifted loop as `forRangeDyn` or
`forRangeInt` on its bound registers, a lifted branch as `ifThenElse`. This is
the soundness direction: the run is given. -/
theorem seqRun_readBack {P : Type} {l : Launch P} {args : LaunchArgs} {c : Cta}
    (hagent : args.agent = .cta c) (horder : ∀ site n, args.order site n = 1)
    {nodes : List Node} {body : List Stmt} (hread : Nodes.readBack nodes = some body)
    {pc : Cursor} (hwork : pc.work = [.code nodes]) (hret : pc.returned = none)
    {s t : Machine} (run : SeqRun l args pc s t) :
    stepStmts body (s.mem.block c.rank c.pid) = some (t.mem.block c.rank c.pid) := by
  have h := seqRun_workRuns hagent (laneAgreement_of_identity horder) run hret
    (by rw [hwork]; simp [Work.ReadsBack, hread])
  rw [hwork, hagent] at h
  cases h with
  | code read run rest =>
    rw [hread] at read
    cases read
    cases rest
    exact run

/-- Q3 (a) condition 1 of #696 with base atomics (#46, F4). For an upstream
kernel `k`, which by its type has no distributed call and so no
synchronization point, every sequential run of `agentProgram` from the start
of its cut body, as a CTA whose launch order is the identity at every site,
firing each update by `Fire`, is matched by upstream `exec k` on the block
state of the CTA: `exec k` succeeds, and its result agrees with the block
state after the run except on the lifted registers, which are fresh for `k`
(`liftPrefix`). F2's `seqRun_readBack` composed with F3's `exec_of_readBack`.
This is the soundness direction: the run is given. -/
theorem seqRun_ofKernel_exec {P : Type} {l : Launch P} {args : LaunchArgs} {c : Cta}
    (hagent : args.agent = .cta c) (horder : ∀ site n, args.order site n = 1) (k : Kernel)
    {s t : Machine} (run : SeqRun l args (Body.ofKernel k).start s t) :
    ∃ e, exec k (s.mem.block c.rank c.pid) = some e ∧
      AgreeOff (liftPrefix k) e (t.mem.block c.rank c.pid) := by
  obtain ⟨stmts, hread, -⟩ := Body.ofKernel_readBack_frame k
  exact exec_of_readBack hread (seqRun_readBack hagent horder hread rfl rfl run)

/-- A CTA's cursor with no pending load result takes a step whenever its cut
prepares on the CTA's view: it writes the cut state back as the view, then
finishes or issues the cut's group (#46, F4, for building runs). -/
theorem agentProgram_step_of_prepare {args : LaunchArgs} {c : Cta} (hagent : args.agent = .cta c)
    {pc : Cursor} (hret : pc.returned = none) {σ : DistState} (hranks : σ.numRanks = args.numRanks)
    {cut : CutResult} (hprep : pc.prepare args (σ.view args.agent) = some cut) :
    (agentProgram args).Step pc σ (σ.setView args.agent cut.evaluated.state)
      (match cut.next with
        | none => .finish
        | some (group, rest) => .emitGroup (group.head.emission args.agent)
            (group.tail.map (·.emission args.agent)) (rest.resume group)) := by
  have hp : prepareIn args pc σ = some cut := by
    have hcta : args.agent.cta?.isSome = Bool.true := by rw [hagent]; rfl
    simp [prepareIn, hcta, hranks, hprep]
  have henter : pc.enter (σ.view args.agent) = some (σ.view args.agent) := by
    cases hi : pc.invalid
    · simp [Cursor.enter, hret, hi]
    · simp [Cursor.prepare, Cursor.enter, hi] at hprep
  have hdist : enterDist args pc σ = some σ := by simp [enterDist, hret]
  refine ⟨?_, ?_⟩
  · simp only [agentProgram, hp, hdist, Option.bind_eq_bind, Option.bind_some,
      Segment.ofStmts_run_view, Cursor.prepare_code_runs hprep henter, Option.map_some]
  · simp only [agentProgram, hp, Option.bind_some]

/-- The last step of a sequential run: the cut prepares and has no next group. -/
theorem SeqRun.finish_of_prepare {P : Type} {l : Launch P} {args : LaunchArgs} {c : Cta}
    (hagent : args.agent = .cta c) {pc : Cursor} (hret : pc.returned = none) {s : Machine}
    (hranks : s.mem.numRanks = args.numRanks) {cut : CutResult}
    (hprep : pc.prepare args (s.mem.view args.agent) = some cut) (hnext : cut.next = none) :
    SeqRun l args pc s { s with mem := s.mem.setView args.agent cut.evaluated.state } := by
  have step := agentProgram_step_of_prepare hagent hret hranks hprep
  rw [hnext] at step
  exact .finish step

/-- An emit step of a sequential run: the cut prepares, its group is one atomic
update that returns no lane to the continuation, and `Fire.update` fires it. -/
theorem SeqRun.atomic_of_prepare {P : Type} {l : Launch P} {args : LaunchArgs} {c : Cta}
    (hagent : args.agent = .cta c) {pc : Cursor} (hret : pc.returned = none) {s t : Machine}
    (hranks : s.mem.numRanks = args.numRanks) {cut : CutResult}
    (hprep : pc.prepare args (s.mem.view args.agent) = some cut)
    {g : SiteGroup} {rest : Cursor} (hnext : cut.next = some (g, rest))
    {addr : Addr} {mode : Mode} {op : AtomicOp} (hhead : g.head = .atomic addr mode op)
    (htail : g.tail = []) (hread : g.readLane = none)
    (run : SeqRun l args rest
      ⟨l.cells.put (s.mem.setView args.agent cut.evaluated.state) addr
          (op.apply ((s.mem.setView args.agent cut.evaluated.state).cell addr)),
        s.history ++ [.issued args.agent (g.head.emission args.agent)], s.pending⟩ t) :
    SeqRun l args pc s t := by
  have step := agentProgram_step_of_prepare hagent hret hranks hprep
  rw [hnext] at step
  simp only [htail, List.map_nil] at step
  have fire : Fire l { s with mem := s.mem.setView args.agent cut.evaluated.state }
      (g.head.emission args.agent)
      (l.cells.put (s.mem.setView args.agent cut.evaluated.state) addr
        (op.apply ((s.mem.setView args.agent cut.evaluated.state).cell addr)))
      s.pending (some ((s.mem.setView args.agent cut.evaluated.state).cell addr)) := by
    rw [hhead]
    exact .update _ _ _ _
  exact .emit step fire (by rw [Cursor.resume_flat hread]; exact run)

#print axioms laneAgreement_of_identity
#print axioms seqRun_readBack
#print axioms seqRun_ofKernel_exec
#print axioms agentProgram_step_of_prepare
#print axioms SeqRun.finish_of_prepare
#print axioms SeqRun.atomic_of_prepare

private theorem agent_within_self (a : Agent) : a.within a := by
  cases a with
  | rank r => rfl
  | cta c => rfl
  | group c g => exact ⟨rfl, rfl⟩
  | thread c g t => rfl

/-- Any `SiteEvent` satisfying `withinAgent a` emits an actor within `a`. -/
theorem SiteEvent.emission_actor_within {a : Agent} {e : SiteEvent}
    (h : e.withinAgent a) : (e.emission a).actor.within a := by
  cases e with
  | mk _ _ | ldAcquire _ | atomic _ _ _ => exact agent_within_self a
  | threadZero _ _ => exact h

/-- Every `SiteGroup` emitted by `agentProgram args` from a cursor with
well-formed work is a `CASGroup` whose members stay within `args.agent`, and
every continuation preserves `Cursor.ValidWork` (#828). -/
theorem agentProgram_next_validGroup {args : LaunchArgs} {pc : Cursor} {σ : DistState}
    {h : Emission} {t : List Emission} {k : List (Option MemCell) → Cursor}
    (hvalid : pc.ValidWork args.agent)
    (hnext : (agentProgram args).next pc σ = .emitGroup h t k) :
    CASGroup h t ∧ (∀ x ∈ h :: t, x.actor.within args.agent) ∧
      ∀ vs, (k vs).ValidWork args.agent := by
  unfold agentProgram at hnext
  dsimp only at hnext
  cases hprep : prepareIn args pc σ with
  | none => simp [hprep] at hnext
  | some ready =>
    cases hn : ready.next with
    | none => simp [hprep, hn] at hnext
    | some pair =>
      obtain ⟨group, rest⟩ := pair
      simp only [hprep, hn, Option.bind_some, Next.emitGroup.injEq] at hnext
      obtain ⟨rfl, rfl, rfl⟩ := hnext
      unfold prepareIn at hprep
      obtain ⟨_, _, hprep⟩ := Option.bind_eq_some_iff.mp hprep
      obtain ⟨_, _, hprep⟩ := Option.bind_eq_some_iff.mp hprep
      obtain ⟨⟨hcas, hhd, htl⟩, hrest⟩ := Cursor.prepare_validWork hvalid hprep hn
      refine ⟨?_, ?_, ?_⟩
      · rcases hcas with hnil | ⟨p, expected, next, scope, rOrd, wOrd, hhead, htail, hr, hw⟩
        · exact .inl (by simp [hnil])
        · exact .inr ⟨args.agent, p, expected, next, scope, rOrd, wOrd,
            by simp [hhead, SiteEvent.emission],
            by simp [htail, SiteEvent.emission], hr, hw⟩
      · intro x hx
        rcases List.mem_cons.mp hx with rfl | hx
        · exact SiteEvent.emission_actor_within hhd
        · obtain ⟨e, he, rfl⟩ := List.mem_map.mp hx
          exact SiteEvent.emission_actor_within (htl e he)
      · intro vs
        exact (Cursor.resume_validWork args.agent rest group vs).mpr hrest

#print axioms SiteEvent.emission_actor_within
#print axioms agentProgram_next_validGroup

/-! ### Local-state-only cursor preparation and `SoundLaunch` lemmas (#1047)

`prepareIn` guards `σ.numRanks = args.numRanks`, which depends on `σ.numRanks`
outside `DistState.SameLocal args.agent σ τ` (so raw `agentProgram` fails
`AgentProgram.NextLocal` across states differing only in `numRanks`).
`prepareLocal` / `agentProgramLocal` drop that guard while retaining the exact
same cursor lowering whenever `σ.numRanks = args.numRanks`. For `Cursor.ReadFree`
cursors and static byte-range resolvers (`args.ByteRangeRespects ∅`), every
prepared cut reads no memory cells, giving both `NextLocal` and `FootprintSound`
for every CTA, group, and thread agent (`a.cta? = some c`). -/

private noncomputable def prepareLocal (args : LaunchArgs) (pc : Cursor) (σ : DistState) :
    Option CutResult := do
  guard args.agent.cta?.isSome
  pc.prepare args (σ.view args.agent)

/-- Local-state cursor program identical to `agentProgram` except that
preparation does not guard `σ.numRanks = args.numRanks` (#1047). -/
noncomputable def agentProgramLocal (args : LaunchArgs) : AgentProgram Cursor where
  segment pc := {
    agent := args.agent
    run := fun σ => do
      let cut ← prepareLocal args pc σ
      let start ← enterDist args pc σ
      (Segment.ofStmts args.agent cut.evaluated.code).run start
    reads := fun σ => match prepareLocal args pc σ, enterDist args pc σ with
      | some cut, some start => (Segment.ofStmts args.agent cut.evaluated.code).reads start
      | _, _ => ∅
    writes := fun σ => match prepareLocal args pc σ, enterDist args pc σ with
      | some cut, some start => (Segment.ofStmts args.agent cut.evaluated.code).writes start
      | _, _ => ∅ }
  next pc σ := match (prepareLocal args pc σ).bind (·.next) with
    | none => .finish
    | some (group, rest) =>
      .emitGroup (group.head.emission args.agent) (group.tail.map (·.emission args.agent))
        (rest.resume group)

/-- When `σ.numRanks = args.numRanks`, `prepareLocal` agrees with `prepareIn`. -/
theorem prepareLocal_eq_prepareIn {args : LaunchArgs} {pc : Cursor} {σ : DistState}
    (h : σ.numRanks = args.numRanks) :
    prepareLocal args pc σ = prepareIn args pc σ := by
  simp [prepareLocal, prepareIn, h]

/-- When `σ.numRanks = args.numRanks`, `agentProgramLocal` has the same `next`
transition as `agentProgram`. -/
theorem agentProgramLocal_next_eq_agentProgram {args : LaunchArgs} {pc : Cursor} {σ : DistState}
    (h : σ.numRanks = args.numRanks) :
    (agentProgramLocal args).next pc σ = (agentProgram args).next pc σ := by
  simp [agentProgramLocal, agentProgram, prepareLocal_eq_prepareIn h]

/-- An empty/failing segment (used for unlaunched agents or inactive lanes)
trivially satisfies `Segment.FootprintSound` (#1047). -/
theorem emptySegment_footprintSound (a : Agent) :
    ({ agent := a, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ } : Segment).FootprintSound where
  frame _ _ h := nomatch h
  confined _ _ h := nomatch h
  reads_determine _ _ _ _ := ⟨rfl, rfl, fun _ h => nomatch h⟩

/-- Group validity and `Cursor.ValidWork` preservation for `agentProgramLocal` (#1047). -/
theorem agentProgramLocal_next_validGroup {args : LaunchArgs} {pc : Cursor} {σ : DistState}
    {h : Emission} {t : List Emission} {k : List (Option MemCell) → Cursor}
    (hvalid : pc.ValidWork args.agent)
    (hnext : (agentProgramLocal args).next pc σ = .emitGroup h t k) :
    CASGroup h t ∧ (∀ x ∈ h :: t, x.actor.within args.agent) ∧
      ∀ vs, (k vs).ValidWork args.agent := by
  unfold agentProgramLocal at hnext
  dsimp only at hnext
  cases hprep : prepareLocal args pc σ with
  | none => simp [hprep] at hnext
  | some ready =>
    cases hn : ready.next with
    | none => simp [hprep, hn] at hnext
    | some pair =>
      obtain ⟨group, rest⟩ := pair
      simp only [hprep, hn, Option.bind_some, Next.emitGroup.injEq] at hnext
      obtain ⟨rfl, rfl, rfl⟩ := hnext
      unfold prepareLocal at hprep
      obtain ⟨_, _, hprep⟩ := Option.bind_eq_some_iff.mp hprep
      obtain ⟨⟨hcas, hhd, htl⟩, hrest⟩ := Cursor.prepare_validWork hvalid hprep hn
      refine ⟨?_, ?_, ?_⟩
      · rcases hcas with hnil | ⟨p, expected, next, scope, rOrd, wOrd, hhead, htail, hr, hw⟩
        · exact .inl (by simp [hnil])
        · exact .inr ⟨args.agent, p, expected, next, scope, rOrd, wOrd,
            by simp [hhead, SiteEvent.emission],
            by simp [htail, SiteEvent.emission], hr, hw⟩
      · intro x hx
        rcases List.mem_cons.mp hx with rfl | hx
        · exact SiteEvent.emission_actor_within hhd
        · obtain ⟨e, he, rfl⟩ := List.mem_map.mp hx
          exact SiteEvent.emission_actor_within (htl e he)
      · intro vs
        exact (Cursor.resume_validWork args.agent rest group vs).mpr hrest

/-- Every continuation of `agentProgramLocal` from a `Cursor.ReadFree` cursor
preserves `Cursor.ReadFree` (#1047). -/
theorem agentProgramLocal_next_readFree {args : LaunchArgs} {pc : Cursor} {σ : DistState}
    {h : Emission} {t : List Emission} {k : List (Option MemCell) → Cursor}
    (hrf : pc.ReadFree)
    (hnext : (agentProgramLocal args).next pc σ = .emitGroup h t k) :
    ∀ vs, (k vs).ReadFree := by
  unfold agentProgramLocal at hnext
  dsimp only at hnext
  cases hprep : prepareLocal args pc σ with
  | none => simp [hprep] at hnext
  | some ready =>
    cases hn : ready.next with
    | none => simp [hprep, hn] at hnext
    | some pair =>
      obtain ⟨group, rest⟩ := pair
      simp only [hprep, hn, Option.bind_some, Next.emitGroup.injEq] at hnext
      obtain ⟨rfl, rfl, rfl⟩ := hnext
      unfold prepareLocal at hprep
      obtain ⟨_, _, hprep⟩ := Option.bind_eq_some_iff.mp hprep
      obtain ⟨_, hrest⟩ := Cursor.prepare_readFree hrf hprep
      obtain ⟨hrl, hrestRF⟩ := hrest group rest hn
      intro vs
      exact (Cursor.resume_readFree hrl vs).mpr hrestRF

private theorem blockAgree_empty_of_sameLocal {a : Agent} {σ₁ σ₂ : DistState}
    (hl : DistState.SameLocal a σ₁ σ₂) : BlockAgree ∅ (σ₁.view a) (σ₂.view a) := by
  have hl' : { σ₁.view a with mem := (σ₂.view a).mem } = σ₂.view a := hl
  have hr := congrArg BlockState.regs hl'
  have hp := congrArg BlockState.pids hl'
  have hu := congrArg BlockState.undef hl'
  have hn := congrArg BlockState.numPids hl'
  exact ⟨fun _ _ h => False.elim h, hr, hp, hu, hn⟩

private theorem sameLocal_symm {a : Agent} {σ₁ σ₂ : DistState}
    (hl : DistState.SameLocal a σ₁ σ₂) : DistState.SameLocal a σ₂ σ₁ := by
  have hl' : { σ₁.view a with mem := (σ₂.view a).mem } = σ₂.view a := hl
  have hr := (congrArg BlockState.regs hl').symm
  have hp := (congrArg BlockState.pids hl').symm
  have hu := (congrArg BlockState.undef hl').symm
  have hn := (congrArg BlockState.numPids hl').symm
  unfold DistState.SameLocal
  cases h1 : σ₁.view a
  cases h2 : σ₂.view a
  rw [h1, h2] at hr hp hu hn
  dsimp only at hr hp hu hn
  cases hr; cases hp; cases hu; cases hn
  rfl

private theorem prepareLocal_congr_of_readFree {args : LaunchArgs} {pc : Cursor}
    {σ₁ σ₂ : DistState} {cut₁ : CutResult}
    (hbr : args.ByteRangeRespects ∅) (hrf : pc.ReadFree)
    (hlocal : DistState.SameLocal args.agent σ₁ σ₂)
    (h1 : prepareLocal args pc σ₁ = some cut₁) :
    ∃ cut₂, prepareLocal args pc σ₂ = some cut₂ ∧
      cut₂.next = cut₁.next ∧ cut₂.evaluated.code = cut₁.evaluated.code := by
  unfold prepareLocal at h1 ⊢
  obtain ⟨_, hcta, hp1⟩ := Option.bind_eq_some_iff.mp h1
  have hent : pc.enter (σ₁.view args.agent) = some (σ₁.view args.agent) := by
    unfold Cursor.prepare at hp1
    obtain ⟨_, _, hp1'⟩ := Option.bind_eq_some_iff.mp hp1
    obtain ⟨e, he, _⟩ := Option.bind_eq_some_iff.mp hp1'
    unfold Cursor.enter at he ⊢
    by_cases hinv : pc.invalid = Bool.true
    · simp [hinv] at he
    · simp [hinv, hrf.1] at he ⊢
  have hcov : (stmtsFoot cut₁.evaluated.code (σ₁.view args.agent)).1 ⊆ ∅ := by
    rw [(Cursor.prepare_readFree hrf hp1).1]
  obtain ⟨cut₂, hp2, hnext, hcode, _⟩ :=
    Cursor.prepare_frame hbr hp1 hent (blockAgree_empty_of_sameLocal hlocal) hcov
  refine ⟨cut₂, ?_, hnext, hcode⟩
  rw [hcta]; exact hp2

/-- `NextLocal` congruence for `agentProgramLocal` on any `Cursor.ReadFree`
cursor with a memory-independent byte-range resolver (`args.ByteRangeRespects ∅`),
including across states with different `numRanks` (#1047). -/
theorem agentProgramLocal_next_congr_of_readFree {args : LaunchArgs} {pc : Cursor}
    {σ₁ σ₂ : DistState}
    (hbr : args.ByteRangeRespects ∅) (hrf : pc.ReadFree)
    (hlocal : DistState.SameLocal args.agent σ₁ σ₂) :
    (agentProgramLocal args).next pc σ₁ = (agentProgramLocal args).next pc σ₂ := by
  unfold agentProgramLocal
  dsimp only
  cases h1 : prepareLocal args pc σ₁ with
  | some cut₁ =>
    obtain ⟨cut₂, h2, hnext, _⟩ := prepareLocal_congr_of_readFree hbr hrf hlocal h1
    rw [h2, Option.bind_some, Option.bind_some, hnext]
  | none =>
    cases h2 : prepareLocal args pc σ₂ with
    | none => rfl
    | some cut₂ =>
      obtain ⟨cut₁, h1', _, _⟩ := prepareLocal_congr_of_readFree hbr hrf (sameLocal_symm hlocal) h2
      rw [h1] at h1'
      cases h1'

/-- `FootprintSound` for every CTA, group, and thread agent (`args.agent.cta? = some c`)
on any `Cursor.ReadFree` cursor of `agentProgramLocal` with `args.ByteRangeRespects ∅` (#1047). -/
theorem agentProgramLocal_segment_footprintSound_of_readFree {args : LaunchArgs} {c : Cta}
    {pc : Cursor} (ha : args.agent.cta? = some c)
    (hbr : args.ByteRangeRespects ∅) (hrf : pc.ReadFree) :
    ((agentProgramLocal args).segment pc).FootprintSound := by
  have henter : ∀ σ : DistState, enterDist args pc σ = some σ := fun σ => by
    simp [enterDist, hrf.1]
  have hrunEq : ∀ σ : DistState,
      ((agentProgramLocal args).segment pc).run σ =
        (prepareLocal args pc σ).bind fun cut => (Segment.ofStmts args.agent cut.evaluated.code).run σ := fun σ => by
    simp [agentProgramLocal, henter]
  have hreadsEq : ∀ σ : DistState,
      ((agentProgramLocal args).segment pc).reads σ =
        match prepareLocal args pc σ with
        | some cut => (Segment.ofStmts args.agent cut.evaluated.code).reads σ
        | none => ∅ := fun σ => by
    simp only [agentProgramLocal, henter]
    cases prepareLocal args pc σ <;> rfl
  have hwritesEq : ∀ σ : DistState,
      ((agentProgramLocal args).segment pc).writes σ =
        match prepareLocal args pc σ with
        | some cut => (Segment.ofStmts args.agent cut.evaluated.code).writes σ
        | none => ∅ := fun σ => by
    simp only [agentProgramLocal, henter]
    cases prepareLocal args pc σ <;> rfl
  constructor
  · intro σ σ' hrun p hp
    rw [hrunEq] at hrun
    obtain ⟨cut, hprep, hsegRun⟩ := Option.bind_eq_some_iff.mp hrun
    rw [hwritesEq, hprep] at hp
    exact (Segment.ofStmts_footprintSound_of_cta ha cut.evaluated.code).frame σ σ' hsegRun p hp
  · intro σ σ' hrun
    rw [hrunEq] at hrun
    obtain ⟨cut, hprep, hsegRun⟩ := Option.bind_eq_some_iff.mp hrun
    exact (Segment.ofStmts_footprintSound_of_cta ha cut.evaluated.code).confined σ σ' hsegRun
  · intro σ₁ σ₂ hagree hlocal
    change DistState.SameLocal args.agent σ₁ σ₂ at hlocal
    cases h1 : prepareLocal args pc σ₁ with
    | some cut₁ =>
      obtain ⟨cut₂, h2, _, hcode⟩ := prepareLocal_congr_of_readFree hbr hrf hlocal h1
      have hseg := Segment.ofStmts_footprintSound_of_cta ha cut₁.evaluated.code
      simp only [hreadsEq, h1] at hagree
      obtain ⟨hr, hw, hdet⟩ := hseg.reads_determine σ₁ σ₂ hagree hlocal
      refine ⟨?_, ?_, ?_⟩
      · simp only [hreadsEq, h1, h2, hcode]; exact hr
      · simp only [hwritesEq, h1, h2, hcode]; exact hw
      · intro σ₁' hrun₁
        rw [hrunEq, h1, Option.bind_some] at hrun₁
        obtain ⟨σ₂', hrun₂, hagW, hlocW⟩ := hdet σ₁' hrun₁
        refine ⟨σ₂', ?_, ?_, hlocW⟩
        · rw [hrunEq, h2, Option.bind_some, hcode]; exact hrun₂
        · simp only [hwritesEq, h1]; exact hagW
    | none =>
      have h2 : prepareLocal args pc σ₂ = none := by
        cases h2' : prepareLocal args pc σ₂ with
        | none => rfl
        | some cut₂ =>
          obtain ⟨cut₁, h1', _, _⟩ := prepareLocal_congr_of_readFree hbr hrf (sameLocal_symm hlocal) h2'
          rw [h1] at h1'; cases h1'
      refine ⟨?_, ?_, ?_⟩
      · rw [hreadsEq, hreadsEq, h1, h2]
      · rw [hwritesEq, hwritesEq, h1, h2]
      · intro σ₁' hrun₁
        rw [hrunEq, h1] at hrun₁
        cases hrun₁

#print axioms prepareLocal_eq_prepareIn
#print axioms agentProgramLocal_next_eq_agentProgram
#print axioms emptySegment_footprintSound
#print axioms agentProgramLocal_next_validGroup
#print axioms agentProgramLocal_next_readFree
#print axioms agentProgramLocal_next_congr_of_readFree
#print axioms agentProgramLocal_segment_footprintSound_of_readFree

end VeriTile.Dist.Frontend.TritonDist
