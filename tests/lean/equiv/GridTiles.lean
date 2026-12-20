import VeriTile.Triton.Launch.Composition
import VeriTile.Equiv
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Clients of `GridEquiv.of_tiles` (#239). A two-block grid storing at `out[pid]` and a
one-block grid storing both cells are equivalent on the two output cells, and both
observations are attained. On the negative side, two blocks that each increment
`out[0]` satisfy every stated premise except independence (the `observes` premise for
`readZero` holds trivially and is not restated), and the conclusion fails against
the one-block launch of the same kernel. -/

namespace VeriTile.Tests.GridTiles
open Equiv Triton Dist
noncomputable section

private def out : RegionName := "out"
private def two : Grid := ⟨[2]⟩
private def one : Grid := ⟨[]⟩
private def idx (n : Fin 2) : GridIndex two := fun a =>
  ⟨n.val, by have z : a.val = 0 := by have := a.isLt; change a.val < 1 at this; omega
             simp [Grid.dim,two,n.isLt]⟩
private def only : GridIndex one := fun i => Fin.elim0 i
private theorem only_eq (i : GridIndex one) : i = only := funext fun a => Fin.elim0 a

private theorem pid_injective {i j : GridIndex two} (eq : i.toPids 0 = j.toPids 0) : i = j := by
  funext a
  have za : a = ⟨0, by decide⟩ := by
    apply Fin.ext
    have lt := a.isLt
    change a.val < 1 at lt
    change a.val = 0
    omega
  subst a
  apply Fin.ext
  simpa [GridIndex.toPids, two, Grid.rank] using eq

private theorem idx_pid (n : Fin 2) : (idx n).toPids 0 = n.val := by
  simp [idx, GridIndex.toPids, two, Grid.rank]

private theorem indices (i : GridIndex two) : i = idx 0 ∨ i = idx 1 := by
  have lt : i.toPids 0 < 2 := by simpa [GridIndex.toPids, two, Grid.rank] using (i ⟨0, by decide⟩).isLt
  rcases (show i.toPids 0 = 0 ∨ i.toPids 0 = 1 by omega) with eq | eq
  · exact Or.inl (pid_injective (by rw [eq, idx_pid]; rfl))
  · exact Or.inr (pid_injective (by rw [eq, idx_pid]; rfl))

private theorem distinct : idx 0 ≠ idx 1 := fun eq => by
  have := congrArg (fun i : GridIndex two => i.toPids 0) eq
  simp [idx_pid] at this

private def forward : BlockOrder (.grid two) := .grid [idx 0, idx 1]
  (by simp [distinct]) (fun i => by simpa using indices i)
private def alone : BlockOrder (.grid one) := .grid [only] (by simp) (fun i => by simp [only_eq i])

/-! ### Witness: different grids, same two output cells -/

private def put (off : Op .nat []) : Stmt := .store .nat [] (.region out off) (.constNat 7) .none
/-- Two blocks, each storing 7 at `out[pid]`. -/
private def perBlock : AlgKernel := ⟨[], [out], [put (.programId 0)]⟩
/-- One block storing 7 at `out[0]` and `out[1]`. -/
private def whole : AlgKernel := ⟨[], [out], [put (.constNat 0), put (.constNat 1)]⟩

private theorem perBlock_runs (t : BlockState) :
    execR .triv perBlock t = some (t.writeMemTyped .nat out (t.pids 0) 7) := by
  rw [execR_triv]; simp [exec, perBlock, put, stepStmts, stepStmt]

private theorem whole_runs (t : BlockState) :
    execR .triv whole t = some ((t.writeMemTyped .nat out 0 7).writeMemTyped .nat out 1 7) := by
  rw [execR_triv]; simp [exec, whole, put, stepStmts, stepStmt]

private def perBlockFrame (s : BlockState) : GridAccessFrame .triv perBlock two s where
  reads _ := ∅
  writes i := {(out, i.toPids 0)}
  evalAgrees e _ t := evalOpR_triv e t
  covers i m := by
    simp [perBlock, put, RoundedFootprint.stmtFoot, stmtFoot, memReads, opReads, maskReads,
      accessCells, MaskOpt.Active, BlockState.withGridIndex]
  frame i m f ran r n away := by
    rw [perBlock_runs] at ran; cases ran
    simp only [Set.mem_singleton_iff, Prod.mk.injEq] at away
    simp [BlockState.writeMemTyped, BlockState.withGridIndex, away]
  determined i m t _ f ran := by
    rw [perBlock_runs] at ran; cases ran
    refine ⟨_, perBlock_runs _, fun r n mem => ?_⟩
    obtain ⟨rfl, rfl⟩ : r = out ∧ n = i.toPids 0 := by simpa using mem
    simp [BlockState.writeMemTyped, BlockState.withGridIndex]

private def wholeFrame (s : BlockState) : GridAccessFrame .triv whole one s where
  reads _ := ∅
  writes _ := {(out, 0), (out, 1)}
  evalAgrees e _ t := evalOpR_triv e t
  covers i m := by
    simp [whole, put, RoundedFootprint.stmtsFoot, RoundedFootprint.stmtFoot, stmtFoot, Foot.seq,
      memReads, opReads, maskReads, accessCells, MaskOpt.Active, stepStmtR_triv, stepStmt]
    exact (Set.pair_comm _ _).subset
  frame i m f ran r n away := by
    rw [whole_runs] at ran; cases ran
    simp only [Set.mem_insert_iff, Set.mem_singleton_iff, Prod.mk.injEq, not_or] at away
    simp [BlockState.writeMemTyped, BlockState.withGridIndex, away]
  determined i m t _ f ran := by
    rw [whole_runs] at ran; cases ran
    refine ⟨_, whole_runs _, fun r n mem => ?_⟩
    simp only [Set.mem_insert_iff, Set.mem_singleton_iff, Prod.mk.injEq] at mem
    rcases mem with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> simp [BlockState.writeMemTyped, BlockState.withGridIndex]

private def cells : Set (RegionName × Nat) := {(out, 0), (out, 1)}
private def readCells (m : RegionName → Nat → MemCell) := (m out 0, m out 1)

theorem perBlock_whole_equiv (s : BlockState) :
    GridEquiv .triv perBlock whole (.grid two) (.grid one) s readCells := by
  apply GridEquiv.of_tiles .triv (perBlockFrame s) (wholeFrame s)
    (fun i j ne => by
      apply Set.disjoint_left.mpr
      intro c hi hj
      change c ∈ ({(out, i.toPids 0)} : Set _) at hi
      change c ∈ (∅ ∪ {(out, j.toPids 0)} : Set _) at hj
      rw [Set.empty_union] at hj
      exact ne (pid_injective (congrArg Prod.snd (hi.symm.trans hj))))
    (fun i j ne => absurd ((only_eq i).trans (only_eq j).symm) ne)
    (allOrdersSucceed_of_total _ _ _ _ fun t => ⟨_, perBlock_runs t⟩)
    (allOrdersSucceed_of_total _ _ _ _ fun t => ⟨_, whole_runs t⟩)
    cells readCells
  · intro m t agree
    simp only [readCells, agree out 0 (by simp [cells]), agree out 1 (by simp [cells])]
  · intro r n hrn
    simp only [cells, Set.mem_insert_iff, Set.mem_singleton_iff, Prod.mk.injEq] at hrn
    rcases hrn with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
    · refine ⟨idx 0, only, by simp [perBlockFrame, idx_pid], by simp [wholeFrame], fun fa fb ha hb => ?_⟩
      rw [perBlock_runs] at ha; rw [whole_runs] at hb; cases ha; cases hb
      simp [BlockState.writeMemTyped, BlockState.withGridIndex, idx_pid]
    · refine ⟨idx 1, only, by simp [perBlockFrame, idx_pid], by simp [wholeFrame], fun fa fb ha hb => ?_⟩
      rw [perBlock_runs] at ha; rw [whole_runs] at hb; cases ha; cases hb
      simp [BlockState.writeMemTyped, BlockState.withGridIndex, idx_pid]

/-- The shared observation is attained on both sides, so the equivalence is not between empty sets. -/
theorem perBlock_whole_attained (s : BlockState) :
    GridOutput .triv perBlock (.grid two) s readCells (.of .nat 7, .of .nat 7) ∧
    GridOutput .triv whole (.grid one) s readCells (.of .nat 7, .of .nat 7) := by
  let a := (runPartition .triv perBlock forward s).getD s
  let b := (runPartition .triv whole alone s).getD s
  refine ⟨⟨forward, a, ?_, ?_⟩, ⟨alone, b, ?_, ?_⟩⟩ <;>
    simp [a, b, forward, alone, runPartition, perBlock_runs, whole_runs, readCells,
      BlockState.writeMemTyped, BlockState.withGridIndex, idx_pid]

#print_trust_assumptions GridEquiv.of_tiles
#print_trust_assumptions perBlock_whole_equiv
#axiomsClean perBlock_whole_equiv
#axiomsClean perBlock_whole_attained

/-! ### Negative example: overlapping non-idempotent writes -/

/-- Every block increments `out[0]`. -/
private def bump : AlgKernel := ⟨[out], [out], [.store .nat [] (.region out (.constNat 0))
  (.add .nat .nil (.load .nat (.region out (.constNat 0)) .none) (.constNat 1)) .none]⟩

private theorem bump_runs (t : BlockState) :
    execR .triv bump t = some (t.writeMemTyped .nat out 0 (t.readMemValue .nat out 0 + 1)) := by
  rw [execR_triv]; simp [exec, bump, stepStmts, stepStmt, NumericDType.add]

private theorem bump_writes (t : BlockState) : (out, 0) ∈ (RoundedFootprint.stmtsFoot .triv bump.body t).2 := by
  simp [bump, RoundedFootprint.stmtFoot, stmtFoot, accessCells, MaskOpt.Active]

/-- On any grid, every block reads and writes exactly `out[0]`. -/
private def bumpFrame (g : Grid) (s : BlockState) : GridAccessFrame .triv bump g s where
  reads _ := {(out, 0)}
  writes _ := {(out, 0)}
  evalAgrees e _ t := evalOpR_triv e t
  covers i m := by
    simp [bump, RoundedFootprint.stmtFoot, stmtFoot, memReads, opReads, maskReads,
      accessCells, MaskOpt.Active]
  frame i m f ran r n away := by
    rw [bump_runs] at ran; cases ran
    simp only [Set.mem_singleton_iff, Prod.mk.injEq] at away
    simp [BlockState.writeMemTyped, BlockState.withGridIndex, away]
  determined i m t agree f ran := by
    rw [bump_runs] at ran; cases ran
    have same := agree out 0 rfl
    refine ⟨_, bump_runs _, fun r n mem => ?_⟩
    obtain ⟨rfl, rfl⟩ : r = out ∧ n = 0 := by simpa using mem
    simp [BlockState.writeMemTyped, BlockState.withGridIndex, BlockState.readMemValue,
      BlockState.readMemTyped, same]

private def zeros : BlockState := { (default : BlockState) with mem := fun _ _ => .of .nat 0 }
private def readZero (m : RegionName → Nat → MemCell) := m out 0

/-- Every premise of `GridEquiv.of_tiles` except independence of the two-block side
holds (the `observes` premise for `readZero` holds trivially and is not restated as a
conjunct), and the conclusion fails: two increments give 2, one increment gives 1. -/
theorem overlap_not_equiv :
    AllOrdersSucceed .triv bump (.grid two) zeros ∧ AllOrdersSucceed .triv bump (.grid one) zeros ∧
    (bumpFrame one zeros).Independent ∧
    (∀ r n, (r, n) ∈ ({(out, 0)} : Set (RegionName × Nat)) → ∃ i j,
      (r, n) ∈ (bumpFrame two zeros).writes i ∧ (r, n) ∈ (bumpFrame one zeros).writes j ∧
      ∀ fa fb, execR .triv bump (zeros.withGridIndex i) = some fa →
        execR .triv bump (zeros.withGridIndex j) = some fb → fa.mem r n = fb.mem r n) ∧
    ¬ BlocksIndependent .triv bump zeros (.grid two) ∧
    ¬ GridEquiv .triv bump bump (.grid two) (.grid one) zeros readZero := by
  have indepOne : (bumpFrame one zeros).Independent :=
    fun i j ne => absurd ((only_eq i).trans (only_eq j).symm) ne
  refine ⟨allOrdersSucceed_of_total _ _ _ _ fun t => ⟨_, bump_runs t⟩,
    allOrdersSucceed_of_total _ _ _ _ fun t => ⟨_, bump_runs t⟩, indepOne, ?_, ?_, ?_⟩
  · intro r n hrn
    obtain ⟨rfl, rfl⟩ : r = out ∧ n = 0 := by simpa using hrn
    refine ⟨idx 0, only, rfl, rfl, fun fa fb ha hb => ?_⟩
    rw [bump_runs] at ha hb; cases ha; cases hb
    simp [BlockState.writeMemTyped, BlockState.withGridIndex, BlockState.readMemValue,
      BlockState.readMemTyped]
  · rintro ⟨frame, apart⟩
    have w0 := (frame.covers (idx 0) zeros.mem).2 (bump_writes _)
    have w1 := (frame.covers (idx 1) zeros.mem).2 (bump_writes _)
    exact Set.disjoint_left.mp (apart _ _ distinct) w0 (Or.inr w1)
  · intro equiv
    let a := (runPartition .triv bump forward zeros).getD zeros
    have twice : GridOutput .triv bump (.grid two) zeros readZero (.of .nat 2) := by
      refine ⟨forward, a, ?_, ?_⟩ <;>
        simp [a, forward, runPartition, bump_runs, readZero, zeros, BlockState.writeMemTyped,
          BlockState.withGridIndex, BlockState.readMemValue, BlockState.readMemTyped]
    obtain ⟨ob, fb, hb, obs⟩ := (equiv _).mp twice
    obtain ⟨f, hf, val⟩ := ((bumpFrame one zeros).final_cells indepOne ob hb).2 only
    rw [bump_runs] at hf; cases hf
    have := val out 0 rfl
    simp [readZero] at obs
    simp [obs, zeros, BlockState.writeMemTyped, BlockState.withGridIndex, BlockState.readMemValue,
      BlockState.readMemTyped] at this
    simpa using congrArg (MemCell.readAs · .nat) this

#print axioms overlap_not_equiv
#axiomsClean overlap_not_equiv

/-! ### #2397: disjoint writes do not protect reads across programs. -/

private def reverseOrder : BlockOrder (.grid two) := .grid [idx 1, idx 0]
  (by simp [Ne.symm distinct]) (fun i => by simpa [or_comm] using indices i)

private theorem two_orders (order : BlockOrder (.grid two)) :
    order = forward ∨ order = reverseOrder := by
  cases order with
  | grid l nd all =>
    have perm : l.Perm [idx 0, idx 1] :=
      (List.perm_ext_iff_of_nodup nd (by simp [distinct])).mpr
        (fun i => iff_of_true (all i) (by simpa using indices i))
    have len := perm.length_eq
    match l with
    | [a, b] =>
      rcases indices a with rfl | rfl <;> rcases indices b with rfl | rfl
      · simp at nd
      · exact Or.inl rfl
      · exact Or.inr rfl
      · simp at nd
    | [] | [_] | _ :: _ :: _ :: _ => simp at len

/-- Both programs write their own cell. The control only changes which cell they load. -/
private def increment (crossRead : Bool) : AlgKernel :=
  let offset := if crossRead then Op.sub .nat .nil (.constNat 1) (.programId 0) else .programId 0
  ⟨[out], [out], [.store .nat [] (.region out (.programId 0))
    (.add .nat .nil (.load .nat (.region out offset) .none) (.constNat 1)) .none]⟩

private def afterIncrement (crossRead : Bool) (s : BlockState) : BlockState :=
  let src := if crossRead then 1 - s.pids 0 else s.pids 0
  s.writeMemTyped .nat out (s.pids 0) (s.readMemValue .nat out src + 1)

private theorem increment_runs (b : Bool) (s : BlockState) :
    exec (increment b) s = some (afterIncrement b s) := by
  cases b <;> simp [exec, increment, stepStmts, stepStmt, afterIncrement,
    NumericDType.add, NumericDType.sub]

private def incFrames (b : Bool) : Kernel.GridFrames (increment b) two zeros :=
  fun i => ⟨afterIncrement b (zeros.withGridIndex i), fun a => a.1 = out ∧ a.2 = i.toPids 0,
    increment_runs b _, by
      intro r o away
      simp [afterIncrement, BlockState.writeMemTyped, BlockState.withGridIndex, away]⟩

private theorem inc_disjoint (b : Bool) : Kernel.GridWritesDisjoint (incFrames b) :=
  fun _ _ ne _ hi hj => ne (pid_injective (hi.2.symm.trans hj.2))

private def pair (x y : Nat) : MemCell × MemCell := (.of .nat x, .of .nat y)

private theorem snapshot (b : Bool) :
    ∃ f, Nonempty (Kernel.GridLaunchedOrdinary (increment b) two zeros f) ∧
      readCells f.mem = pair 1 1 := by
  refine ⟨_, ⟨⟨incFrames b, inc_disjoint b, rfl⟩⟩, ?_⟩
  unfold readCells
  rw [Kernel.mergeFrames_mem_written (inc_disjoint b) (idx 0) out 0 ⟨rfl, rfl⟩,
      Kernel.mergeFrames_mem_written (inc_disjoint b) (idx 1) out 1 ⟨rfl, rfl⟩]
  cases b <;> rfl

private def serialPair (b : Bool) (order : BlockOrder (.grid two)) :=
  (runPartition .triv (increment b) order zeros).map fun f => readCells f.mem

private theorem serial_pairs :
    serialPair true forward = some (pair 1 2) ∧
    serialPair true reverseOrder = some (pair 2 1) ∧
    serialPair false forward = some (pair 1 1) ∧
    serialPair false reverseOrder = some (pair 1 1) := by
  simp [serialPair, runPartition, forward, reverseOrder, execR_triv, increment_runs,
    afterIncrement, zeros, readCells, pair, BlockState.writeMemTyped, BlockState.withGridIndex,
    BlockState.readMemValue, BlockState.readMemTyped, idx_pid]

/-- The merge exists and returns (1,1). Both serial orders run, but neither returns it. -/
theorem cross_read_no_serial_agreement :
    (∃ f, Nonempty (Kernel.GridLaunchedOrdinary (increment true) two zeros f) ∧
      readCells f.mem = pair 1 1) ∧
    ¬ GridOutput .triv (increment true) (.grid two) zeros readCells (pair 1 1) := by
  refine ⟨snapshot true, ?_⟩
  rintro ⟨order, f, run, result⟩
  have h : serialPair true order = some (pair 1 1) := by simp [serialPair, run, result]
  rcases two_orders order with rfl | rfl
  · rw [serial_pairs.1, Option.some.injEq] at h
    exact absurd (congrArg (fun p => p.2.readAs .nat) h) (by decide)
  · rw [serial_pairs.2.1, Option.some.injEq] at h
    exact absurd (congrArg (fun p => p.1.readAs .nat) h) (by decide)

/-- Redirecting each load to its own cell restores agreement in every legal order. -/
theorem independent_read_serial_agreement :
    (∃ f, Nonempty (Kernel.GridLaunchedOrdinary (increment false) two zeros f) ∧
      readCells f.mem = pair 1 1) ∧
    ∀ order : BlockOrder (.grid two), serialPair false order = some (pair 1 1) := by
  refine ⟨snapshot false, fun order => ?_⟩
  rcases two_orders order with rfl | rfl
  · exact serial_pairs.2.2.1
  · exact serial_pairs.2.2.2

#axiomsClean cross_read_no_serial_agreement
#axiomsClean independent_read_serial_agreement
#print_trust_assumptions cross_read_no_serial_agreement
#print_trust_assumptions independent_read_serial_agreement

end
end VeriTile.Tests.GridTiles
