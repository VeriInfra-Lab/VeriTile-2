import VeriTile.Staging.Dist.TritonDistProgram

/-! # D3 R5 (#1534): a structural evaluator for kernel `rfl`, UNSIGNED

`stepStmt` and `stepStmts` are well-founded definitions, so kernel reduction
stops at them. The cursor's fast path `stepPrefixStmt` covers assignments and
scalar stores only. `stepF` and `stepsF` are structural, cover every statement
kind that the lowered D3 kernel uses (vector stores, `ifThen`, `forRangeDyn`),
and equal `stepStmt` and `stepStmts` (`stepF_eq`, `stepsF_eq`).

The cursor functions from `prepare` down to `Prefix.run` are mirrored with
`stepsF` and proved equal to the originals (`prepareF_eq`,
`agentProgramLocalF_eq`). No signed definition changes. -/

namespace VeriTile.Bench.MoeAllToAllInterNode.R5FastStep
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend VeriTile.Dist.Frontend.TritonDist
open private stepPrefixCode Prefix.run visitSite visitIterations visitNodes visitNode visitWork
  iterationBindings lowerSite Advance Advance.cut Advance.more
  from VeriTile.Dist.Frontend.TritonDist.Segments
open private prepareLocal enterDist from VeriTile.Staging.Dist.TritonDistProgram

/-- `stepForRangeAux` with the remaining iteration bound `k` as structural fuel. -/
noncomputable def rangeF (f : BlockState → Option BlockState) (idx : RegName) (stop step : Nat) :
    Nat → Nat → BlockState → Option BlockState
  | 0, _, s => some s
  | k + 1, cur, s =>
    if step = 0 then some s
    else if cur < stop then
      match f (s.setReg idx .nat [] (Tile.scalar cur)) with
      | some s' => rangeF f idx stop step k (cur + step) s'
      | none => none
    else some s

theorem rangeF_eq (idx : RegName) (stop step : Nat) (body : List Stmt) :
    ∀ k cur s, stop - cur ≤ k →
      rangeF (stepStmts body) idx stop step k cur s = stepForRangeAux idx cur stop step body s := by
  intro k
  induction k with
  | zero =>
    intro cur s h
    rw [rangeF, stepForRangeAux]
    split_ifs <;> first | rfl | omega
  | succ k ih =>
    intro cur s h
    rw [rangeF, stepForRangeAux]
    split_ifs with h0 hlt
    · rfl
    · cases stepStmts body (s.setReg idx .nat [] (Tile.scalar cur)) with
      | none => rfl
      | some s' => exact ih _ _ (by omega)
    · rfl

mutual
/-- Structural `stepStmt`: same code on every case it covers, `stepStmt` otherwise. -/
noncomputable def stepF : Stmt → BlockState → Option BlockState
  | .assign dtype shape name e, s => do
      let v ← evalOp e s
      some (s.setReg name dtype shape v)
  | .store dtype shape mem val mask, s => do
      let values ← evalOp val s
      let mkActive : Option (TileIndex shape → Bool) :=
        match mask with
        | .none => some (fun _ : TileIndex shape => Bool.true)
        | .mask mask =>
            (evalOp mask s).map fun masks => fun i : TileIndex shape => masks.data i
        | .maskOther mask _ =>
            (evalOp mask s).map fun masks => fun i : TileIndex shape => masks.data i
      let active ← mkActive
      let writeValue : TileIndex shape → TileCarrier dtype := fun i => values.data i
      match mem with
      | .region region off => do
          let offsets ← evalOp off s
          some ((TileShape.allIndices shape).foldl
            (fun acc i =>
              if active i then acc.writeMemTyped dtype (Region.cast region) (offsets.data i) (writeValue i)
              else acc) s)
      | .ptr ptr => do
          let ptrs ← evalOp ptr s
          some ((TileShape.allIndices shape).foldl
            (fun acc i =>
              let p := ptrs.data i
              if active i then acc.writeMemTyped dtype p.1 p.2 (writeValue i)
              else acc) s)
      | .blockPtr ptr boundaryCheck => do
          let ptrTile ← evalOp ptr s
          some ((TileShape.allIndices shape).foldl
            (fun acc i =>
              let bp := ptrTile.data i
              let idx := TileShape.indexToList shape i
              if active i && bp.inBounds idx boundaryCheck then
                acc.writeMemTyped dtype bp.region (bp.address idx) (writeValue i)
              else acc) s)
  | .forRangeDyn idx start stop step body, s => do
      let start' ← evalOp start s
      let stop' ← evalOp stop s
      let step' ← evalOp step s
      rangeF (fun s => stepsF body s) idx (stop'.data PUnit.unit) (step'.data PUnit.unit)
        (stop'.data PUnit.unit - start'.data PUnit.unit) (start'.data PUnit.unit) s
  | .ifThen cond body, s => do
      let c ← evalOp cond s
      if c.data PUnit.unit then stepsF body s else some s
  | .ifThenElse cond thenBody elseBody, s => do
      let c ← evalOp cond s
      if c.data PUnit.unit then stepsF thenBody s else stepsF elseBody s
  | st, s => stepStmt st s
termination_by structural st => st

/-- Structural `stepStmts`. -/
noncomputable def stepsF : List Stmt → BlockState → Option BlockState
  | [], s => some s
  | st :: rest, s =>
      match stepF st s with
      | some s' => stepsF rest s'
      | none => none
termination_by structural l => l
end

mutual
theorem stepF_eq : (st : Stmt) → (s : BlockState) → stepF st s = stepStmt st s
  | .assign .., s => by rw [stepF, stepStmt]
  | .store .., s => by rw [stepF.eq_def, stepStmt.eq_def]; rfl
  | .atomicAdd .., s => by unfold stepF; rfl
  | .atomicRMW .., s => by unfold stepF; rfl
  | .forLoop .., s => by unfold stepF; rfl
  | .forRange .., s => by unfold stepF; rfl
  | .forRangeInt .., s => by unfold stepF; rfl
  | .forRangeDyn idx start stop step body, s => by
      have hb : (fun s => stepsF body s) = stepStmts body := funext (stepsF_eq body)
      rw [stepF, stepStmt, hb]
      cases evalOp start s <;> cases evalOp stop s <;> cases evalOp step s <;> try rfl
      exact rangeF_eq _ _ _ _ _ _ _ (Nat.le_refl _)
  | .ifThen cond body, s => by
      rw [stepF, stepStmt, funext (stepsF_eq body)]
  | .ifThenElse cond a b, s => by
      rw [stepF, stepStmt, funext (stepsF_eq a), funext (stepsF_eq b)]
termination_by structural st => st

theorem stepsF_eq : (l : List Stmt) → (s : BlockState) → stepsF l s = stepStmts l s
  | [], s => by rw [stepsF, stepStmts]
  | st :: rest, s => by
      rw [stepsF, stepStmts, stepF_eq st s]
      cases stepStmt st s with
      | none => rfl
      | some s' => exact stepsF_eq rest s'
termination_by structural l => l
end

/-! ## The cursor, mirrored with `stepsF` -/

noncomputable def runF (evaluated : Prefix) (code : List Stmt) : Option Prefix := do
  guard (noAtomicStmts code)
  return ⟨← stepsF code evaluated.state, evaluated.code ++ code⟩

theorem runF_eq : runF = Prefix.run := by
  funext evaluated code
  have h : stepsF code evaluated.state = stepPrefixCode code evaluated.state := by
    rw [stepsF_eq, stepPrefixCode_eq]
  simp only [runF, h]
  rfl

/-- `Option Advance`; the private type is named only through an inferred type. -/
private abbrev OAdv := type_of% (visitSite ⟨default, []⟩ (Body.start ⟨[], [], []⟩) [])

private noncomputable def visitSiteF (evaluated : Prefix) (pc : Cursor) : List Work → OAdv
  | [] => some (Advance.more evaluated pc)
  | .code [.code code] :: more => do
    visitSiteF (← runF evaluated code) pc more
  | .finishWait id :: more => visitSiteF evaluated { pc with waits := id :: pc.waits } more
  | .emit e :: more => some (Advance.cut evaluated e { pc with work := more })
  | _ => none

private noncomputable def visitIterationsF
    (visit : Prefix → Cursor → OAdv) (body : List Node) :
    List Stmt → Prefix → Cursor → OAdv
  | [], evaluated, pc => some (Advance.more evaluated pc)
  | binding :: rest, evaluated, pc => do
    match ← visit (← runF evaluated [binding]) pc with
    | Advance.more p k => visitIterationsF visit body rest p k
    | Advance.cut p evt k => return (Advance.cut p evt { k with work := k.work ++ [.iterations rest body] })

mutual
private noncomputable def visitNodesF (args : LaunchArgs) :
    (body : List Node) → Prefix → Cursor → OAdv
  | [], evaluated, pc => some (Advance.more evaluated pc)
  | node :: rest, evaluated, pc => do
    match ← visitNodeF args node evaluated pc with
    | Advance.more p k => visitNodesF args rest p k
    | Advance.cut p evt k => return (Advance.cut p evt { k with work := k.work ++ [.code rest] })
termination_by structural body _ _ => body

private noncomputable def visitNodeF (args : LaunchArgs) :
    (node : Node) → Prefix → Cursor → OAdv
  | .code code, evaluated, pc => do
    return Advance.more (← runF evaluated code) pc
  | .site site, evaluated, pc => do
    let (next, work) ← lowerSite args pc evaluated.state site
    visitSiteF evaluated next work
  | .branch condition yes no, evaluated, pc => do
    let v ← evaluated.state.regs .bool [] condition
    if v.data PUnit.unit then visitNodesF args yes evaluated pc else visitNodesF args no evaluated pc
  | .atomic id numeric shape address value mask, evaluated, pc => do
    let lanes ← liftedLanes args id numeric shape address value mask evaluated.state
    visitSiteF evaluated pc (lanes.map fun lane => .emit { head := lane })
  | .loop idx bounds body, evaluated, pc => do
    let indices ← iterationBindings evaluated.state idx bounds
    visitIterationsF (visitNodesF args body) body indices evaluated pc
termination_by structural node _ _ => node
end

noncomputable def visitWorkF (args : LaunchArgs) :
    List Work → Prefix → Cursor → Option CutResult
  | [], evaluated, _ => some ⟨evaluated, none⟩
  | task :: rest, evaluated, pc => do
    let advanced ← match task with
      | .code body => visitNodesF args body evaluated pc
      | .iterations bindings body => visitIterationsF (visitNodesF args body) body bindings evaluated pc
      | .emit group => return ⟨evaluated, some (group, { pc with work := rest })⟩
      | .finishWait site => return ← visitWorkF args rest evaluated { pc with waits := site :: pc.waits }
    match advanced with
    | Advance.more p k => visitWorkF args rest p k
    | Advance.cut p evt k => return ⟨p, some (evt, { k with work := k.work ++ rest })⟩

noncomputable def prepareF (pc : Cursor) (args : LaunchArgs) (state : BlockState) : Option CutResult := do
  let validThread := match args.agent with
    | .thread _ 0 t => decide (t < args.threadCount)
    | _ => Bool.false
  guard ((args.agent.cta?.isSome && args.agent.rankOf < args.numRanks) &&
    (!pc.wholeSimt || validThread))
  let state ← pc.enter state
  visitWorkF args pc.work ⟨state, []⟩ { pc with work := [], returned := none }

private theorem visitSiteF_eq : ∀ (w : List Work) (e : Prefix) (pc : Cursor),
    visitSiteF e pc w = visitSite e pc w := by
  intro w
  induction w with
  | nil => intro e pc; simp only [visitSiteF, visitSite]
  | cons t more ih =>
    intro e pc
    cases t with
    | code body =>
      rcases body with _ | ⟨n, _ | ⟨n2, tl⟩⟩
      · simp [visitSiteF, visitSite]
      · cases n <;> simp [visitSiteF, visitSite, runF_eq, ih]
      · cases n <;> simp [visitSiteF, visitSite]
    | _ => simp [visitSiteF, visitSite, ih]

private theorem visitIterationsF_eq (visit : Prefix → Cursor → OAdv) (body : List Node) :
    ∀ (l : List Stmt) (e : Prefix) (pc : Cursor),
      visitIterationsF visit body l e pc = visitIterations visit body l e pc := by
  intro l
  induction l with
  | nil => intro e pc; simp only [visitIterationsF, visitIterations]
  | cons b rest ih => intro e pc; simp only [visitIterationsF, visitIterations, runF_eq, ih]; rfl

mutual
private theorem visitNodesF_eq (args : LaunchArgs) : (body : List Node) → (e : Prefix) → (pc : Cursor) →
    visitNodesF args body e pc = visitNodes args body e pc
  | [], e, pc => by simp only [visitNodesF, visitNodes]
  | node :: rest, e, pc => by
    simp only [visitNodesF, visitNodes, visitNodeF_eq args node e pc,
      funext₂ (visitNodesF_eq args rest)]; rfl
termination_by structural body _ _ => body

private theorem visitNodeF_eq (args : LaunchArgs) : (node : Node) → (e : Prefix) → (pc : Cursor) →
    visitNodeF args node e pc = visitNode args node e pc
  | .code code, e, pc => by simp only [visitNodeF, visitNode, runF_eq]
  | .site site, e, pc => by simp only [visitNodeF, visitNode, visitSiteF_eq]
  | .branch c yes no, e, pc => by
    simp only [visitNodeF, visitNode, funext₂ (visitNodesF_eq args yes), funext₂ (visitNodesF_eq args no)]
  | .atomic .., e, pc => by simp only [visitNodeF, visitNode, visitSiteF_eq]
  | .loop idx bounds body, e, pc => by
    simp only [visitNodeF, visitNode, funext₂ (visitNodesF_eq args body), visitIterationsF_eq]
termination_by structural node _ _ => node
end

theorem visitWorkF_eq (args : LaunchArgs) : ∀ (w : List Work) (e : Prefix) (pc : Cursor),
    visitWorkF args w e pc = visitWork args w e pc := by
  intro w
  induction w with
  | nil => intro e pc; simp only [visitWorkF, visitWork]
  | cons t rest ih =>
    intro e pc
    cases t <;> (simp only [visitWorkF, visitWork, ih, funext₃ (visitNodesF_eq args),
      visitIterationsF_eq] <;> rfl)

theorem prepareF_eq : prepareF = Cursor.prepare := by
  funext pc args state
  simp only [prepareF, Cursor.prepare, funext₃ (visitWorkF_eq args)]; rfl

/-- `agentProgramLocal` with `prepareF`, and `stepsF` for the segment run (`Segment.ofStmts`). -/
noncomputable def agentProgramLocalF (args : LaunchArgs) : AgentProgram Cursor where
  segment pc := {
    agent := args.agent
    run := fun σ => do
      let cut ← (do guard args.agent.cta?.isSome; prepareF pc args (σ.view args.agent))
      let start ← enterDist args pc σ
      (stepsF cut.evaluated.code (start.view args.agent)).map (start.setView args.agent)
    reads := fun σ => match (do guard args.agent.cta?.isSome; prepareF pc args (σ.view args.agent)),
        enterDist args pc σ with
      | some cut, some start => (Segment.ofStmts args.agent cut.evaluated.code).reads start
      | _, _ => ∅
    writes := fun σ => match (do guard args.agent.cta?.isSome; prepareF pc args (σ.view args.agent)),
        enterDist args pc σ with
      | some cut, some start => (Segment.ofStmts args.agent cut.evaluated.code).writes start
      | _, _ => ∅ }
  next pc σ := match (do guard args.agent.cta?.isSome; prepareF pc args (σ.view args.agent)).bind (·.next) with
    | none => .finish
    | some (group, rest) =>
      .emitGroup (group.head.emission args.agent) (group.tail.map (·.emission args.agent))
        (rest.resume group)

theorem agentProgramLocalF_eq : agentProgramLocalF = agentProgramLocal := by
  funext args
  simp only [agentProgramLocalF, prepareF_eq, stepsF_eq]
  rfl

end VeriTile.Bench.MoeAllToAllInterNode.R5FastStep
