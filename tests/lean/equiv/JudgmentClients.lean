import VeriTile.Meta.StatementAudit
import VeriTile.Equiv
open VeriTile.Equiv VeriTile.Triton VeriTile.Dist
noncomputable section
namespace VeriTile.Tests.ReadWriteAlias
private def g : Grid := ⟨[2]⟩
private def idx (n : Fin 2) : GridIndex g := fun a =>
  ⟨n.val, by have z : a.val = 0 := by have := a.isLt; change a.val < 1 at this; omega
             simp [Grid.dim,g,n.isLt]⟩
private def out : RegionName := "out"
private def k : AlgKernel := ⟨[],[out],[
  .store .nat [] (.region out (.programId 0)) (.constNat 7) .none,
  .assign .nat [] "discarded" (.load .nat (.region out (.constNat 1)) .none)]⟩
private def state : BlockState := { (default : BlockState) with mem := fun _ _ => .of .nat 7 }

private theorem wrote :
    (out,1) ∈ (RoundedFootprint.stmtsFoot .triv k.body (state.withGridIndex (idx 1))).2 := by
  simp [k, RoundedFootprint.stmtsFoot, RoundedFootprint.stmtFoot, stmtFoot, Foot.seq, accessCells, MaskOpt.Active,
    BlockState.withGridIndex, GridIndex.toPids, g, idx, out]

private theorem readIgnored :
    (out,1) ∈ (RoundedFootprint.stmtsFoot .triv k.body (state.withGridIndex (idx 0))).1 := by
  simp [k, RoundedFootprint.stmtsFoot, RoundedFootprint.stmtFoot, stmtFoot, Foot.seq, memReads, opReads, maskReads,
    accessCells, MaskOpt.Active, BlockState.withGridIndex, GridIndex.toPids, g, idx, out, stepStmtR_triv, stepStmt]

private theorem writes_only (n : Fin 2) :
    (RoundedFootprint.stmtsFoot .triv k.body (state.withGridIndex (idx n))).2 = {(out,n.val)} := by
  ext c
  simp [k, RoundedFootprint.stmtsFoot, RoundedFootprint.stmtFoot, stmtFoot, Foot.seq, accessCells, MaskOpt.Active,
    BlockState.withGridIndex, GridIndex.toPids, g, idx, out, stepStmtR_triv, stepStmt]

theorem write_only_check_misses_conflict :
    Disjoint (RoundedFootprint.stmtsFoot .triv k.body (state.withGridIndex (idx 0))).2
      (RoundedFootprint.stmtsFoot .triv k.body (state.withGridIndex (idx 1))).2 := by
  rw [writes_only, writes_only]
  simp

theorem cannot_drop_read : ¬ BlocksIndependent .triv k state (.grid g) := by
  rintro ⟨frame,apart⟩
  have w := (frame.covers (idx 1) state.mem).2 wrote
  have r := (frame.covers (idx 0) state.mem).1 readIgnored
  have ne : idx 1 ≠ idx 0 := by
    intro h; have := congrArg (fun i : GridIndex g => (i ⟨0,by decide⟩).val) h; cases this
  exact Set.disjoint_left.mp (apart _ _ ne) w (Or.inl r)
#print axioms cannot_drop_read
end VeriTile.Tests.ReadWriteAlias

namespace VeriTile.Tests.JudgmentClients
/-- The AST contains a real store to a distinct cell at each of the two PIDs. -/
private def storePid : Stmt := .store .nat [] (.region "out" (.programId 0)) (.constNat 7) .none
private def k : AlgKernel := ⟨[], ["out"], [storePid]⟩
private def g : Grid := ⟨[2]⟩

private theorem sites {z} (h : KernelSite.InBody k.body z) :
    z = .stmt storePid ∨ z = .expr (.programId 0) ∨ z = .expr (.constNat 7) := by
  induction h with
  | root h => exact Or.inl (congrArg _ (List.mem_singleton.mp h))
  | child _ direct ih =>
    rcases ih with rfl | rfl | rfl
    · change _ ∈ [KernelSite.expr (.programId 0), .expr (.constNat 7)] at direct
      exact Or.inr (by simpa using direct)
    · contradiction
    · contradiction

private theorem runAt (R : RoundingModel) (s : BlockState) :
    execR R k s = some (s.writeMemTyped .nat "out" (s.pids 0) 7) := by
  simp [k,storePid,execR,stepStmtsR,stepStmtR,evalOpR,BlockState.writeMemTypedR]

/-- Shared physical-address argument for a real store to output[pid] on two blocks. -/
private theorem independentStore (R : RoundingModel) (s : BlockState) (prog : AlgKernel)
    (cell : MemCell)
    (inputs : ∀ {ty sh} (e : Op ty sh), KernelSite.FootprintInput prog.body (.expr e) →
      ∀ t, evalOpR R e t = evalOp e t)
    (foot : ∀ t, RoundedFootprint.stmtsFoot R prog.body t = (∅, {(("out" : RegionName),t.pids 0)}))
    (runs : ∀ t, execR R prog t = some (t.writeCell "out" (t.pids 0) cell)) :
    BlocksIndependent R prog s (.grid g) := by
  let f : GridAccessFrame R prog g s := {
    reads := fun _ => ∅
    writes := fun i => {(("out" : RegionName),i.toPids 0)}
    evalAgrees := inputs
    covers := by
      intro i m
      simp [foot, BlockState.withGridIndex]
    frame := by
      intro i m final ran r n away
      rw [runs] at ran
      cases ran
      simp [BlockState.writeCell, BlockState.withGridIndex, show ¬(r = "out" ∧ n = i.toPids 0) by
        simpa using away]
    determined := by
      intro i m t _ final ran
      rw [runs] at ran
      cases ran
      refine ⟨_,runs _,?_⟩
      rintro r n mem
      obtain ⟨rfl,rfl⟩ : r = "out" ∧ n = i.toPids 0 := by simpa using mem
      simp [BlockState.writeCell,BlockState.withGridIndex]
  }
  refine ⟨f,?_⟩
  intro i j ne
  apply Set.disjoint_left.mpr
  rintro cell h1 h2
  change cell ∈ ({(("out" : RegionName),i.toPids 0)} : Set (RegionName × Nat)) at h1
  change cell ∈ (∅ ∪ {(("out" : RegionName),j.toPids 0)} : Set (RegionName × Nat)) at h2
  rw [Set.empty_union] at h2
  have equal : i.toPids 0 = j.toPids 0 := congrArg Prod.snd (h1.symm.trans h2)
  apply ne
  funext axis
  have z : axis = ⟨0,by decide⟩ := by
    apply Fin.ext
    change axis.val = 0
    have bound : axis.val < 1 := axis.isLt
    omega
  subst axis
  apply Fin.ext
  simpa [GridIndex.toPids,g,Grid.rank] using equal

/-- The PID-indexed integer store remains independent under every model. -/
theorem pidIndependent (R : RoundingModel) (s : BlockState) : BlocksIndependent R k s (.grid g) := by
  apply independentStore R s k (.of .nat 7)
  · rintro ty sh e ⟨parent, below, input⟩ t
    rcases sites below with rfl | rfl | rfl
    · change KernelSite.expr e ∈ [KernelSite.expr (.programId 0)] at input
      cases List.mem_singleton.mp input
      simp [evalOpR]
    · contradiction
    · contradiction
  · intro t
    simp [k, storePid, RoundedFootprint.stmtFoot, stmtFoot, memReads, opReads, maskReads,
      accessCells, MaskOpt.Active]
  · exact runAt R

private def zeroFloat : RoundingModel where
  round d x := if d = .real then x else 0
  round_real := rfl
  round_idem d x := by by_cases h : d = .real <;> simp [h]

theorem nonexact_instance (s : BlockState) :
    zeroFloat.round .fp32 1 ≠ 1 ∧ BlocksIndependent zeroFloat k s (.grid g) :=
  ⟨by change (0 : ℝ) ≠ 1; norm_num, pidIndependent _ _⟩

theorem exact_instance (s : BlockState) : BlocksIndependent .triv k s (.grid g) :=
  pidIndependent _ _

private def payload : Op .fp32 [] := .castFloat .real .fp32 (.const 1)
private def saveRounded : Stmt := .store .fp32 [] (.region "out" (.programId 0)) payload .none
private def rounded : AlgKernel := ⟨[], ["out"], [saveRounded]⟩

private theorem floatSites {z} (h : KernelSite.InBody rounded.body z) :
    z = .stmt saveRounded ∨ z = .expr (.programId 0) ∨ z = .expr payload ∨ z = .expr (.const 1) := by
  induction h with
  | root h => exact Or.inl (congrArg _ (List.mem_singleton.mp h))
  | child _ direct ih =>
    rcases ih with rfl | rfl | rfl | rfl
    · change _ ∈ [KernelSite.expr (.programId 0), .expr payload] at direct
      simp only [List.mem_cons, List.not_mem_nil, or_false] at direct
      exact direct.elim (fun h => Or.inr (Or.inl h)) (fun h => Or.inr (Or.inr (Or.inl h)))
    · contradiction
    · exact Or.inr (Or.inr (Or.inr (List.mem_singleton.mp direct)))
    · contradiction

/-- A nested load still contributes its address and active mask, even as a
store's payload. Only the store's own offset is an immediate footprint input. -/
private theorem nestedInputs (off : Op .nat []) (mask : Op .bool []) :
    let read : Op .fp32 [] := .load .fp32 (.region "in" off) (.maskOther mask payload)
    let save := Stmt.store .fp32 [] (.region "out" (.programId 0)) read .none
    KernelSite.FootprintInput [save] (.expr off) ∧
      KernelSite.FootprintInput [save] (.expr mask) := by
  intro read save
  have inner : KernelSite.InBody [save] (.expr read) :=
    .child (.root (List.mem_singleton_self save)) (List.Mem.tail _ (.head _))
  exact ⟨⟨_,inner,.head _⟩,⟨_,inner,List.Mem.tail _ (.head _)⟩⟩

private theorem castR (s : BlockState) : evalOpR zeroFloat payload s =
    some (Tile.scalar (FloatDType.fp32.ofReal 0)) := by
  have c : evalOpR zeroFloat (.const 1) s = some (Tile.scalar (FloatDType.real.ofReal 1)) := by
    rw [evalOpR.eq_def]; rfl
  unfold payload
  rw [evalOpR.eq_def]
  change (evalOpR zeroFloat (.const 1) s).bind _ = _
  rw [c]; rfl

private theorem castExact (s : BlockState) : evalOp payload s =
    some (Tile.scalar (FloatDType.fp32.ofReal 1)) := by
  have c : evalOp (.const 1) s = some (Tile.scalar (FloatDType.real.ofReal 1)) := by
    rw [evalOp.eq_def]; rfl
  unfold payload
  rw [evalOp.eq_def]
  change (evalOp (.const 1) s).bind _ = _
  rw [c]; rfl

/-- On the same state the stored payload differs. Demanding agreement for
every expression in this kernel would rule out the certified rounded store. -/
theorem roundedPayloadDiffers (s : BlockState) : evalOpR zeroFloat payload s ≠ evalOp payload s := by
  rw [castR, castExact]
  intro equal
  have lane := congrArg (fun t : Tile .fp32 [] => t.data PUnit.unit) (Option.some.inj equal)
  change (0 : WithBot ℝ) = 1 at lane
  norm_num at lane

private theorem roundedRuns (s : BlockState) :
    execR zeroFloat rounded s = some (s.writeCell "out" (s.pids 0) (.of .fp32 (FloatDType.fp32.ofReal 0))) := by
  simp [execR, rounded, saveRounded, castR, stepStmtsR, stepStmtR, evalOpR,
    BlockState.writeMemTypedR, BlockState.writeMemAsR]
  rfl

/-- Both PIDs store a value that actually rounds, in their own physical output cell. -/
theorem roundedIndependent (s : BlockState) : BlocksIndependent zeroFloat rounded s (.grid g) := by
  apply independentStore zeroFloat s rounded (.of .fp32 (FloatDType.fp32.ofReal 0))
  · rintro ty sh e ⟨parent, below, input⟩ t
    rcases floatSites below with rfl | rfl | rfl | rfl
    · change KernelSite.expr e ∈ [KernelSite.expr (.programId 0)] at input
      cases List.mem_singleton.mp input
      simp [evalOpR]
    · contradiction
    · contradiction
    · contradiction
  · intro t
    have reads : opReads payload t = ∅ := by
      unfold payload
      rw [opReads.eq_def]
      change opReads (.const 1) t = ∅
      rw [opReads.eq_def]
    simp [rounded, saveRounded, RoundedFootprint.stmtFoot, stmtFoot, memReads, reads,
      opReads, maskReads, accessCells, MaskOpt.Active]
  · exact roundedRuns

/-- Same source, PID and input: actual stored fp32 value is zero under R0 and one under exact rounding. -/
theorem roundedOutput (s : BlockState) :
    let read := fun (state : BlockState) => state.mem "out" (s.pids 0)
    (execR zeroFloat rounded s).map read = some (.of .fp32 (FloatDType.fp32.ofReal 0)) ∧
    (execR .triv rounded s).map read = some (.of .fp32 (FloatDType.fp32.ofReal 1)) := by
  dsimp only
  rw [roundedRuns, execR_triv]
  simp [rounded, saveRounded, castExact, exec, stepStmts, stepStmt,
    BlockState.writeCell, BlockState.writeMemTyped, BlockState.writeMemAs]
  rfl

#print axioms roundedPayloadDiffers
#print axioms roundedIndependent
#print axioms roundedOutput

/-- The first statement rounds 1 to 0 in a local register. The branch reads
that register and stores only along the rounded path. -/
private def branchAfterCast : List Stmt := [
  .assign .fp32 [] "v" payload,
  .ifThen (.eq .fp32 .nil (.ref .fp32 [] "v") (.constFloat .fp32 0)) [storePid]]

theorem roundedBranchWrites (s : BlockState) :
    (("out" : RegionName), s.pids 0) ∈ (RoundedFootprint.stmtsFoot zeroFloat branchAfterCast s).2 ∧
    (("out" : RegionName), s.pids 0) ∉ (stmtsFoot branchAfterCast s).2 := by
  let cond : Op .bool [] := .eq .fp32 .nil (.ref .fp32 [] "v") (.constFloat .fp32 0)
  let r (x : ℝ) := s.setReg "v" .fp32 [] (Tile.scalar (FloatDType.fp32.ofReal x))
  have runR : stepStmtR zeroFloat (.assign .fp32 [] "v" payload) s = some (r 0) := by
    simp only [stepStmtR, castR]; rfl
  have runE : stepStmt (.assign .fp32 [] "v" payload) s = some (r 1) := by
    simp only [stepStmt, castExact]; rfl
  have condAt (x : ℝ) : evalOp cond (r x) = some (Tile.scalar (decide (x = 0))) := by
    simp only [cond, r, evalOp, BlockState.setReg_same]
    have z (t : BlockState) : evalOp (.constFloat .fp32 0) t =
        some (Tile.scalar (FloatDType.fp32.ofReal 0)) := by rw [evalOp.eq_def]
    change (evalOp (.constFloat .fp32 0) (r x)).bind (fun b =>
      some (Tile.cop ComparableDType.fp32.eq .nil (Tile.scalar (FloatDType.fp32.ofReal x)) b)) = _
    rw [z]
    change some (Tile.scalar (dtype := .bool) (decide ((↑x : WithBot ℝ) = ↑(0 : ℝ)))) = _
    simp
  change _ ∈ (RoundedFootprint.stmtsFoot zeroFloat
      [.assign .fp32 [] "v" payload, .ifThen cond [storePid]] s).2 ∧
    _ ∉ (stmtsFoot [.assign .fp32 [] "v" payload, .ifThen cond [storePid]] s).2
  rw [RoundedFootprint.stmtsFoot, stmtsFoot, runR, runE]
  simp only [Foot.seq, RoundedFootprint.stmtsFoot_singleton, stmtsFoot_singleton, RoundedFootprint.stmtFoot, stmtFoot, condAt,
    decide_true, one_ne_zero, decide_false, Tile.scalar, reduceCtorEq, if_true, if_false,
    Set.empty_union, Set.notMem_empty]
  simp [storePid, r, RoundedFootprint.stmtFoot, stmtFoot, accessCells, MaskOpt.Active]


#print axioms roundedBranchWrites

-- Rounding the operand here changes the branch decision on the very same state.
private def roundedGuard : Op .bool [] := .eq .fp32 .nil payload (.constFloat .fp32 0)

private theorem guardDiffers (s : BlockState) :
    evalOpR zeroFloat roundedGuard s ≠ evalOp roundedGuard s := by
  have zR : evalOpR zeroFloat (.constFloat .fp32 0) s =
      some (Tile.scalar (FloatDType.fp32.ofReal 0)) := by rw [evalOpR.eq_def]
  have zE : evalOp (.constFloat .fp32 0) s =
      some (Tile.scalar (FloatDType.fp32.ofReal 0)) := by rw [evalOp.eq_def]
  unfold roundedGuard
  rw [evalOpR.eq_def, evalOp.eq_def]
  change (evalOpR zeroFloat payload s).bind (fun a =>
      (evalOpR zeroFloat (.constFloat .fp32 0) s).bind fun b =>
        some (Tile.cop ComparableDType.fp32.eq .nil a b)) ≠
    (evalOp payload s).bind (fun a =>
      (evalOp (.constFloat .fp32 0) s).bind fun b =>
        some (Tile.cop ComparableDType.fp32.eq .nil a b))
  rw [castR, castExact, zR, zE]
  intro eq
  have lane := congrArg (fun t : Tile .bool [] => t.data PUnit.unit) (Option.some.inj eq)
  change decide ((0 : WithBot ℝ) = 0) = decide ((1 : WithBot ℝ) = 0) at lane
  norm_num at lane

private theorem guardPrecludesIndependence (k : AlgKernel) (s : BlockState) (grid : Grid)
    (input : KernelSite.FootprintInput k.body (.expr roundedGuard)) :
    ¬ BlocksIndependent zeroFloat k s (.grid grid) := by
  rintro ⟨frame, _⟩
  exact guardDiffers s (frame.evalAgrees _ input s)

/-- Testing the cast directly in a statement guard must reject the grid frame,
for either form of conditional and for every grid. -/
theorem roundedGuardNotIndependent (s : BlockState) (grid : Grid) :
    let yes := [storePid]
    let one : AlgKernel := ⟨[], ["out"], [.ifThen roundedGuard yes]⟩
    let two : AlgKernel := ⟨[], ["out"], [.ifThenElse roundedGuard yes []]⟩
    ¬ BlocksIndependent zeroFloat one s (.grid grid) ∧
    ¬ BlocksIndependent zeroFloat two s (.grid grid) := by
  intro yes one two
  constructor
  · apply guardPrecludesIndependence
    exact ⟨_, .root (List.mem_singleton_self _), .head _⟩
  · apply guardPrecludesIndependence
    exact ⟨_, .root (List.mem_singleton_self _), .head _⟩

#axiomsClean roundedGuardNotIndependent

private def save (n : Nat) : Stmt := .store .nat [] (.region "out" (.constNat 0)) (.constNat n) .none
private def once : AlgKernel := ⟨[],["out"],[save 1]⟩
private def twice : AlgKernel := ⟨[],["out"],[save 0, save 1]⟩
private def read (m : RegionName → Nat → MemCell) := (m "out" 0).readAs .nat

private theorem once_runs (s : BlockState) :
    execR .triv once s = some (s.writeMemTyped .nat "out" 0 1) := by
  rw [execR_triv]; simp [exec,once,save,stepStmts,stepStmt]
private theorem twice_runs (s : BlockState) :
    execR .triv twice s = some ((s.writeMemTyped .nat "out" 0 0).writeMemTyped .nat "out" 0 1) := by
  rw [execR_triv]; simp [exec,twice,save,stepStmts,stepStmt]

theorem distinct_programs_grid (s : BlockState) :
    GridEquiv .triv once twice .single .single s read := by
  intro o
  simp [ambientOutput,once_runs,twice_runs,read,BlockState.writeMemTyped]
theorem distinct_programs_dist (w : CellWrites) (s : BlockState) :
    DistEquiv (singleLaunch w .triv once s) (singleLaunch w .triv twice s)
      (singleInitial s) (fun cells => read (rankZeroMemory cells)) := by
  intro o
  rw [oneActorOutputs w (once_runs s) read, oneActorOutputs w (twice_runs s) read]
  simp [read,BlockState.writeMemTyped]

#print axioms exact_instance
#print axioms nonexact_instance
#print axioms distinct_programs_grid
#print axioms distinct_programs_dist
end VeriTile.Tests.JudgmentClients
