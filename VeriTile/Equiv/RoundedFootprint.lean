import VeriTile.Dist.Footprint.Stmt
import VeriTile.Triton.Float.StepR

/-! `GridAccessFrame` certifies exact evaluation of the address, mask and control
operands in the current state. This lets each statement reuse the signed base
access collector. After each statement or iteration the state advances through
the rounded interpreter: a later address or branch can depend on rounded data. -/
namespace VeriTile.Equiv.RoundedFootprint
open VeriTile.Triton VeriTile.Dist

mutual
/-- Accesses of one statement. Plain operations use the signed leaf collector. -/
noncomputable def stmtFoot (R : RoundingModel) : Stmt → BlockState → Foot
  | st@(.assign ..), s | st@(.store ..), s | st@(.atomicAdd ..), s | st@(.atomicRMW ..), s =>
      Dist.stmtFoot st s
  | .forLoop idx n body, s => rangeFoot R idx 0 n 1 body s
  | .forRange idx start stop step body, s => rangeFoot R idx start stop step body s
  | .forRangeDyn idx start stop step body, s =>
      Foot.seq (opReads start s ∪ (opReads stop s ∪ opReads step s), ∅)
        (match evalOp start s, evalOp stop s, evalOp step s with
          | some a, some b, some c =>
              rangeFoot R idx (a.data PUnit.unit) (b.data PUnit.unit) (c.data PUnit.unit) body s
          | _, _, _ => (∅, ∅))
  | .forRangeInt idx start stop step body, s =>
      Foot.seq (opReads start s ∪ (opReads stop s ∪ opReads step s), ∅)
        (match evalOp start s, evalOp stop s, evalOp step s with
          | some a, some b, some c =>
              intRangeFoot R idx (a.data PUnit.unit) (b.data PUnit.unit) (c.data PUnit.unit) body s
          | _, _, _ => (∅, ∅))
  | .ifThen c body, s =>
      Foot.seq (opReads c s, ∅)
        (match evalOp c s with
          | some vc => if vc.data PUnit.unit then stmtsFoot R body s else (∅, ∅)
          | none => (∅, ∅))
  | .ifThenElse c tb eb, s =>
      Foot.seq (opReads c s, ∅)
        (match evalOp c s with
          | some vc => if vc.data PUnit.unit then stmtsFoot R tb s else stmtsFoot R eb s
          | none => (∅, ∅))
  termination_by st _ => (sizeOf st, 0)
  decreasing_by
    all_goals simp_wf
    all_goals (try omega)
    all_goals (have : 0 < sizeOf idx := by cases idx; simp)
    all_goals omega

/-- Reads and writes through the sequence, using the actual rounded successor state. -/
noncomputable def stmtsFoot (R : RoundingModel) : List Stmt → BlockState → Foot
  | [], _ => (∅, ∅)
  | st :: rest, s =>
      Foot.seq (stmtFoot R st s)
        (match stepStmtR R st s with
          | some s' => stmtsFoot R rest s'
          | none => (∅, ∅))
  termination_by l _ => (sizeOf l, 0)
  decreasing_by all_goals (simp_wf; omega)

/-- Read and write sets for a natural-number loop. -/
noncomputable def rangeFoot (R : RoundingModel) (idx : RegName) (cur stop step : Nat) (body : List Stmt) (s : BlockState) :
    Foot :=
  if step = 0 then (∅, ∅)
  else if cur < stop then
    Foot.seq (stmtsFoot R body (s.setReg idx .nat [] (Tile.scalar cur)))
      (match stepStmtsR R body (s.setReg idx .nat [] (Tile.scalar cur)) with
        | some s' => rangeFoot R idx (cur + step) stop step body s'
        | none => (∅, ∅))
  else (∅, ∅)
  termination_by (sizeOf body + 1, stop - cur)
  decreasing_by all_goals omega

/-- Read and write sets for a signed-index loop. -/
noncomputable def intRangeFoot (R : RoundingModel) (idx : RegName) (cur stop : Int) (step : Nat) (body : List Stmt)
    (s : BlockState) : Foot :=
  if step = 0 then (∅, ∅)
  else if cur < stop then
    Foot.seq (stmtsFoot R body (s.setReg idx .int [] (Tile.scalar cur)))
      (match stepStmtsR R body (s.setReg idx .int [] (Tile.scalar cur)) with
        | some s' => intRangeFoot R idx (cur + step) stop step body s'
        | none => (∅, ∅))
  else (∅, ∅)
  termination_by (sizeOf body + 1, (stop - cur).toNat)
  decreasing_by all_goals omega

end

@[simp] theorem stmtsFoot_singleton (R : RoundingModel) (st : Stmt) (s : BlockState) :
    stmtsFoot R [st] s = stmtFoot R st s := by
  rw [stmtsFoot]
  cases stepStmtR R st s <;> simp [stmtsFoot, Foot.seq]

end VeriTile.Equiv.RoundedFootprint
