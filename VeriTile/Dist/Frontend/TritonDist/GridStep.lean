import VeriTile.Triton.Float.SignedCast
import VeriTile.Triton.Semantics.Step

/-! The guarded grid step of #1534 (D3 L220). `SignedIntegers.prepare` lowers
`for i in range(a, b, n - 1)`, with `n = tl.num_programs(k)`, on a path where a
program id `p = tl.program_id(k)` is nonzero, as
`if n > 1: for i in range(a, b, tl.cast(tl.cast(tl.cast(n, tl.int32) - 1, tl.int32), tl.uint32))`.
`guard` and `step` are those two generated operations. The theorems below show that the
branch condition `p != 0` and the launch fact `p < n` make the guard true, so the generated
`if` changes no run, and that the step is the int32 value `n - 1 ≥ 1` Triton uses
(for grids below `2^31`, as the signed program-index lowering already assumes).
The guard excludes no launch: on a run where it is false, the source loop has step 0. -/
namespace VeriTile.Dist.Frontend.TritonDist.GridStep
open VeriTile.Triton

/-- The generated guard `n > 1`. -/
abbrev guard (n : RegName) : Op .bool [] :=
  .gt .nat .nil (.ref .nat [] n) (.constNat 1)

/-- The generated step: Triton's int32 `n - 1`, read as uint32. -/
abbrev step (n : RegName) : Op .nat [] :=
  Op.intToUnsigned 32 (Op.intToSigned 32
    (.sub .int .nil (Op.intToSigned 32 (.castNatToInt (.ref .nat [] n))) (.constInt 1)))

/-- The branch condition `p != 0` (the arms after `if p == 0`) with `p < n` gives `n > 1`. -/
theorem guard_of_branch {s : BlockState} {p n : RegName} {k : Nat}
    (hp : s.regs .nat [] p = some (Tile.scalar (s.pids k)))
    (hn : s.regs .nat [] n = some (Tile.scalar (s.numPids k)))
    (hbranch : evalOp (.eq .nat .nil (.ref .nat [] p) (.constNat 0)) s = some (Tile.scalar false))
    (hgrid : s.pids k < s.numPids k) :
    evalOp (guard n) s = some (Tile.scalar true) := by
  simp [evalOp, hp, Tile.cop] at hbranch
  have hne : s.pids k ≠ 0 := by
    simpa [ComparableDType.eq] using congrArg (·.data PUnit.unit) hbranch
  have hgt : 1 < s.numPids k := by omega
  simp [guard, hn, Tile.cop, ComparableDType.gt, hgt]

/-- Under the branch condition the generated `if` is the loop itself. -/
theorem guarded_eq {s : BlockState} {p n : RegName} {k : Nat} (body : List Stmt)
    (hp : s.regs .nat [] p = some (Tile.scalar (s.pids k)))
    (hn : s.regs .nat [] n = some (Tile.scalar (s.numPids k)))
    (hbranch : evalOp (.eq .nat .nil (.ref .nat [] p) (.constNat 0)) s = some (Tile.scalar false))
    (hgrid : s.pids k < s.numPids k) :
    stepStmt (.ifThen (guard n) body) s = stepStmts body s := by
  have h := guard_of_branch hp hn hbranch hgrid
  unfold stepStmt
  simp only [h, Option.bind_eq_bind, Option.bind_some, Tile.scalar_data, if_true]

/-- Under the guard the step is Triton's int32 `n - 1`, at least 1. -/
theorem step_eq {s : BlockState} {n : RegName} {k : Nat}
    (hn : s.regs .nat [] n = some (Tile.scalar (s.numPids k)))
    (hpos : 1 < s.numPids k) (hsmall : s.numPids k < 2^31) :
    evalOp (step n) s = some (Tile.scalar (s.numPids k - 1)) := by
  simp only [step, eval_intToUnsigned, eval_intToSigned]
  have hmod : ((s.numPids k : Int) % 4294967296) = s.numPids k :=
    Int.emod_eq_of_lt (by omega) (by omega)
  have hlt : s.numPids k % 4294967296 = s.numPids k := Nat.mod_eq_of_lt (by omega)
  have hx : ((s.numPids k : Int) - 1) % 4294967296 = (s.numPids k : Int) - 1 :=
    Int.emod_eq_of_lt (by omega) (by omega)
  have hb : Int.bmod ((s.numPids k : Int) - 1) 4294967296 = (s.numPids k : Int) - 1 := by
    simp only [Int.bmod, Nat.cast_ofNat, hx]
    split_ifs <;> omega
  have hif : 2 * s.numPids k < 4294967296 := by omega
  simp [evalOp, hn, hmod, hlt, NumericDType.mul, NumericDType.sub, hif, hb, hx]

end VeriTile.Dist.Frontend.TritonDist.GridStep
