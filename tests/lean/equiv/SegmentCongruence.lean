import VeriTile.Equiv
import VeriTile.Meta.StatementAudit

namespace VeriTile.Tests.SegmentCongruence
open Equiv Triton Dist
noncomputable section

private def put (buf : RegionName) (n : Nat) : Stmt :=
  .store .nat [] (.region buf (.constNat 0)) (.constNat n) .none
private def kernel (code : List Stmt) : AlgKernel := ⟨[], ["out"], code⟩
private def state (n : Nat) : BlockState := { (default : BlockState) with mem := fun _ _ => .of .nat n }
private def readOut (m : RegionName → Nat → MemCell) := m "out" 0

private theorem runPut (s : BlockState) :
    stepStmtsR R [put buf n] s = some (s.writeMemTyped .nat buf 0 n) := by
  simp [put,stepStmtsR,stepStmtR,evalOpR,BlockState.writeMemTypedR]

private theorem unchanged (s : BlockState) (h : s.mem buf 0 = .of .nat n) :
    s.writeMemTyped .nat buf 0 n = s := by
  have cell : (fun r i => if r = buf ∧ i = 0 then MemCell.of .nat n else s.mem r i) = s.mem := by
    funext r i
    split_ifs with hi
    · obtain ⟨rfl,rfl⟩ := hi
      exact h.symm
    · rfl
  change { s with mem := _ } = s
  rw [cell]

/-- Remove a redundant physical store inside a nonempty prefix and suffix, for
every partition, legal order, rounding model and initial block memory. -/
theorem redundant_grid_store (R : RoundingModel) (p : Partition) (s : BlockState) :
    GridEquiv R (splice (kernel []) [put "out" 7] [put "out" 7] [put "seen" 1])
      (splice (kernel []) [put "out" 7] [] [put "seen" 1]) p p s readOut := by
  apply GridEquiv.segment_congr
  intro entry t _ ran
  rw [runPut] at ran
  cases ran
  rw [runPut,unchanged _ (by simp [BlockState.writeMemTyped])]
  simp [stepStmtsR]

private theorem singleOutput (ran : execR R k s = some f) :
    GridOutput R k .single s readOut out ↔ readOut f.mem = out := by
  constructor
  · rintro ⟨o,t,h,rfl⟩
    cases o
    change execR R k s = some t at h
    rw [ran] at h
    cases h
    rfl
  · exact fun h => ⟨.single,f,ran,h⟩

private theorem runEmpty (R : RoundingModel) (s : BlockState) :
    execR R (kernel []) s = some s := by simp [kernel,execR,stepStmtsR]
private theorem runStore (R : RoundingModel) (s : BlockState) :
    execR R (kernel [put "out" 7]) s = some (s.writeMemTyped .nat "out" 0 7) := runPut s

/-- Without the initializing prefix the same store changes the sole grid output. -/
theorem missing_grid_store : ¬ GridEquiv .triv (kernel []) (kernel [put "out" 7])
    .single .single (state 0) readOut := by
  intro equiv
  have h := (singleOutput (runStore .triv (state 0))).mp
    ((equiv (.of .nat 0)).mp ((singleOutput (runEmpty .triv (state 0))).mpr rfl))
  have bad := congrArg (fun cell : MemCell => cell.readAs .nat) h
  change (some 7 : Option Nat) = some 0 at bad
  contradiction

private def writes : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other s _ _ v h := DistState.cell_putCell_ne s h v
  local_frame s p v a := by cases a <;> rfl
  commute s _ _ u v h := DistState.putCell_commute s h u v

private def actor : Agent := .cta ⟨0,[]⟩
private def left (n : Nat) := singleLaunch writes .triv (kernel []) (state n)
private def right (n : Nat) := singleLaunch writes .triv (kernel [put "out" 7]) (state n)
private def observe (cells : Addr → MemCell) := readOut (rankZeroMemory cells)

private theorem halted {l : Launch P} (run : Run l c cs f)
    (stop : ∀ a, c.pc a = none) (empty : c.pending = []) : f = c := by
  cases run with
  | nil => rfl
  | cons st _ =>
    cases st with
    | segment atPC _ _ _ _ => simp [stop] at atPC
    | fire atPC _ _ => simp [stop] at atPC
    | deliver pending _ _ _ _ _ _ => simp [empty] at pending

private theorem ready_initial {s : DistState} (run : Run (left n) ((left n).initial s) cs c)
    (ready : c.pc a = some (.ready pc)) : c.mem = s := by
  cases run with
  | nil => rfl
  | cons first rest =>
    cases first with
    | @segment b pc seg mem atPC code owner access success =>
      have eq : b = actor := by
        simpa [Launch.initial,left,singleLaunch,actor] using atPC
      clear owner
      subst b
      have stop : ∀ a, (Function.update ((left n).initial s).pc actor
          (((left n).program actor).next pc ((left n).initial s).mem).cursor) a = none := by
        intro a
        by_cases h : a = actor
        · subst a; simp [left,singleLaunch,Next.cursor]
        · change a ≠ .cta ⟨0,[]⟩ at h
          simp [Function.update,h,left,singleLaunch,Launch.initial,actor]
      rw [halted rest stop rfl] at ready
      cases (stop a).symm.trans ready
    | fire atPC _ _ => simp [left,singleLaunch,Launch.initial] at atPC
    | deliver pending _ _ _ _ _ _ => simp [Launch.initial] at pending

/-- On initial value seven, the concrete one-actor programs have a complete
schedule and may be substituted by the reachable-segment theorem. -/
theorem redundant_dist_store : DistEquiv (left 7) (right 7) (singleInitial (state 7)) observe := by
  apply DistEquiv.segment_congr (left 7) (fun a => ((left 7).program a).segment)
    (fun a => ((right 7).program a).segment)
  intro path c run a pc ready
  have h := ready_initial run ready
  rw [h]
  refine ⟨rfl,rfl,rfl,?_⟩
  change (execR .triv (kernel []) _).map _ = (execR .triv (kernel [put "out" 7]) _).map _
  rw [runEmpty,runStore,unchanged _ rfl]

theorem attained : CompleteOutput (left 7) (singleInitial (state 7)) observe (.of .nat 7) :=
  (oneActorOutputs writes (runEmpty .triv _) readOut).mpr rfl

/-- These same replacements actually differ away from the reachable input,
even with the original ambient template and agent. -/
theorem different_segments :
    ((left 7).program actor).segment () ≠ ((right 7).program actor).segment () := by
  intro eq
  have h := congrArg (fun seg : Segment =>
    (seg.run (singleInitial (state 0))).bind (fun f => (observe f.cell).readAs .nat)) eq
  change ((execR .triv (kernel []) _).map _).bind _ = ((execR .triv (kernel [put "out" 7]) _).map _).bind _ at h
  rw [runEmpty,runStore] at h
  change some 0 = (some 7 : Option Nat) at h
  contradiction

theorem different_launches : left 7 ≠ right 7 :=
  fun h => different_segments (congrArg (fun l : Launch Unit => (l.program actor).segment ()) h)

/-- With zero at the observed physical address, completing the replacement
produces seven and completing the original produces zero. -/
theorem missing_dist_store : ¬ DistEquiv (left 0) (right 0) (singleInitial (state 0)) observe := by
  intro equiv
  have h := (oneActorOutputs writes (runStore .triv (state 0)) readOut).mp
    ((equiv (.of .nat 0)).mp ((oneActorOutputs writes (runEmpty .triv _) readOut).mpr rfl))
  have bad := congrArg (fun cell : MemCell => cell.readAs .nat) h
  change (some 7 : Option Nat) = some 0 at bad
  contradiction

/-- Both failing substitutions still pass a check of success alone on every input. -/
theorem grid_success_only (s : BlockState) :
    (stepStmtsR .triv [] s).isSome = (stepStmtsR .triv [put "out" 7] s).isSome := by
  rw [runPut]
  simp [stepStmtsR]

theorem dist_success_only (s : DistState) (a : Agent) :
    let x := ((left 0).program a).segment ()
    let y := ((right 0).program a).segment ()
    x.agent = y.agent ∧ x.reads s = y.reads s ∧ x.writes s = y.writes s ∧
      (x.run s).isSome = (y.run s).isSome := by
  refine ⟨rfl,rfl,rfl,?_⟩
  change ((execR .triv (kernel []) _).map _).isSome =
    ((execR .triv (kernel [put "out" 7]) _).map _).isSome
  rw [runEmpty,runStore]
  rfl

#axiomsClean grid_success_only
#axiomsClean dist_success_only
#axiomsClean GridEquiv.segment_congr
#axiomsClean DistEquiv.segment_congr
#axiomsClean redundant_grid_store
#axiomsClean missing_grid_store
#axiomsClean redundant_dist_store
#axiomsClean attained
#axiomsClean different_segments
#axiomsClean different_launches
#axiomsClean missing_dist_store
end
end VeriTile.Tests.SegmentCongruence
