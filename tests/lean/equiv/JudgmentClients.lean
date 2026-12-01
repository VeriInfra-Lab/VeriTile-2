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
    (out,1) ∈ (stmtsFoot k.body (state.withGridIndex (idx 1))).2 := by
  simp [k, stmtsFoot, stmtFoot, Foot.seq, accessCells, MaskOpt.Active,
    BlockState.withGridIndex, GridIndex.toPids, g, idx, out, stepStmt]

private theorem readIgnored :
    (out,1) ∈ (stmtsFoot k.body (state.withGridIndex (idx 0))).1 := by
  simp [k, stmtsFoot, stmtFoot, Foot.seq, memReads, opReads, maskReads,
    accessCells, MaskOpt.Active, BlockState.withGridIndex, GridIndex.toPids, g, idx, out, stepStmt]

private theorem writes_only (n : Fin 2) :
    (stmtsFoot k.body (state.withGridIndex (idx n))).2 = {(out,n.val)} := by
  ext c
  simp [k, stmtsFoot, stmtFoot, Foot.seq, accessCells, MaskOpt.Active,
    BlockState.withGridIndex, GridIndex.toPids, g, idx, out, stepStmt]

theorem write_only_check_misses_conflict :
    Disjoint (stmtsFoot k.body (state.withGridIndex (idx 0))).2
      (stmtsFoot k.body (state.withGridIndex (idx 1))).2 := by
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

/-- The same two-block certificate works independently of how floating operations round. -/
theorem pidIndependent (R : RoundingModel) (s : BlockState) : BlocksIndependent R k s (.grid g) := by
  let f : GridAccessFrame R k g s := {
    reads := fun _ => ∅
    writes := fun i => {(("out" : RegionName),i.toPids 0)}
    evalAgrees := by
      intro ty sh e h t
      rcases sites h with bad | op | op
      all_goals first | contradiction | cases op; simp [evalOpR]
    stepAgrees := by
      intro st h t
      rcases sites h with stmt | bad | bad
      · cases stmt; simp [storePid,stepStmtR,stepStmt,evalOpR,BlockState.writeMemTypedR]
      · contradiction
      · contradiction
    covers := by
      intro i m
      simp [k,storePid,stmtFoot,memReads,opReads,maskReads,
        accessCells,MaskOpt.Active,BlockState.withGridIndex]
    frame := by
      intro i m final ran r n away
      rw [runAt] at ran
      cases ran
      simpa [BlockState.writeMemTyped,BlockState.withGridIndex] using
        (show (if r = "out" ∧ n = i.toPids 0 then MemCell.of .nat 7 else m r n) = m r n from by
          rw [if_neg]; simpa using away)
    determined := by
      intro i m t _ final ran
      rw [runAt] at ran
      cases ran
      refine ⟨_,runAt _ _,?_⟩
      rintro r n mem
      obtain ⟨rfl,rfl⟩ : r = "out" ∧ n = i.toPids 0 := by simpa using mem
      simp [BlockState.writeMemTyped,BlockState.withGridIndex]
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

private def zeroFloat : RoundingModel where
  round d x := if d = .real then x else 0
  round_real := rfl
  round_idem d x := by by_cases h : d = .real <;> simp [h]

theorem nonexact_instance (s : BlockState) :
    zeroFloat.round .fp32 1 ≠ 1 ∧ BlocksIndependent zeroFloat k s (.grid g) :=
  ⟨by change (0 : ℝ) ≠ 1; norm_num, pidIndependent _ _⟩

theorem exact_instance (s : BlockState) : BlocksIndependent .triv k s (.grid g) :=
  pidIndependent _ _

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
