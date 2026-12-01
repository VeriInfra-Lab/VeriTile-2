import VeriTile.Meta.StatementAudit
import bench.nanogpt.linear.Spec
import bench.nanogpt.linear.triton.Kernels
import VeriTile.Triton.Semantics
import VeriTile.Triton.Math.Reduction
import VeriTile.Triton.Semantics.MaskedReduction
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Tactic

namespace VeriTile.NanoGPT.Linear.Triton
open VeriTile.Triton

/-- Termination, exact output and a frame for every other region and offset. -/
def Writes (k : ComputeKernel) (s : BlockState) (out : RegionName) (off : Nat) (v : ℝ) : Prop :=
  ∃ t, exec k.toAlgKernel s = some t ∧ t.readMem out off = v ∧
    ∀ r i, (r ≠ out ∨ i ≠ off) → t.mem r i = s.mem r i

attribute [local simp] ComputeKernel.eraseDType ComputeKernel.toAlgorithm?
  ComputeKernel.toAlgKernel ComputeKernel.fromKernelBody ComputeStmt.listToAlgorithm?
  ComputeStmt.toAlgorithm? ComputeExpr.toAlgorithm? ComputeOp.toAlgorithm?
  VeriTile.Triton.Kernel.eraseDType Stmt.eraseDTypeList Stmt.eraseDType Op.eraseDType.eq_def
  MemAccess.eraseDType.eq_def MaskOpt.eraseDType.eq_def VeriTile.Triton.eraseDType
  NumericDType.eraseDType ComparableDType.eraseDType IntegralDType.eraseDType ComputeDType.eraseDType

@[simp] private theorem ok_bind {α β ε : Type _} (x : α) (f : α → Except ε β) :
    (Except.ok x : Except ε α) >>= f = f x := rfl

/-- The frontend successfully projects the source at every storage dtype.
The legacy fallback in `toAlgKernel` is unreachable for these bodies. -/
theorem sourceDot_projects (p : FloatDType) (lhs rhs b out : RegionName)
    (n block ar ak bc bk w : Nat) (add : Bool) :
    (sourceDot p lhs rhs b out n block ar ak bc bk w add).toAlgorithm? = .ok
      (sourceDot p lhs rhs b out n block ar ak bc bk w add).toAlgKernel := by
  cases add <;> cases p <;> rfl

theorem sourceDb_projects (p : FloatDType) (lhs out : RegionName) (block rows outputs : Nat) :
    (sourceDb p lhs out block rows outputs).toAlgorithm? =
      .ok (sourceDb p lhs out block rows outputs).toAlgKernel := by
  cases p <;> rfl

/-- The physical precision annotations and casts remain in the source. The
official real-arithmetic projection of each source gives the certified kernel. -/
theorem sourceDot_math (p : FloatDType) (lhs rhs b out : RegionName)
    (n block ar ak bc bk w : Nat) (add : Bool) :
    (sourceDot p lhs rhs b out n block ar ak bc bk w add).eraseDType =
      dot lhs rhs b out n block ar ak bc bk w add := by
  cases add <;> cases p <;> simp [dot, sourceDot]

theorem sourceDb_math (p : FloatDType) (lhs out : RegionName) (block rows outputs : Nat) :
    (sourceDb p lhs out block rows outputs).eraseDType = db lhs out block rows outputs := by
  cases p <;> simp [db, sourceDb]

@[local simp] private theorem wide_input (r stride k step : Nat) :
    ((r : Int) * stride + k * step).toNat = r * stride + k * step := by
  exact_mod_cast (Int.toNat_natCast (r * stride + k * step))

@[local simp] private theorem wide_output (r stride c : Nat) :
    ((r : Int) * stride + c).toNat = r * stride + c := by
  exact_mod_cast (Int.toNat_natCast (r * stride + c))

@[local simp] private theorem wide_column (c k stride : Nat) :
    ((c : Int) + k * stride).toNat = c + k * stride := by
  exact_mod_cast (Int.toNat_natCast (c + k * stride))

private theorem db_run (s : BlockState) (lhs out : RegionName) (block rows outputs : Nat) :
    Writes (db lhs out block rows outputs) s out (s.pids 0)
      (∑ k : Fin block, if k.val < rows then s.readMem lhs (s.pids 0 + k.val * outputs) else 0) := by
  simp [Writes, db, sourceDb, exec, ComputeKernel.toAlgKernel, stepStmts, stepStmt, Tile.bop,
    NumericDType.mul, NumericDType.add, evalOp.eq_def, Tile.reduceSum, Tile.reduceSumDrop,
    TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex]
  constructor
  · apply MaskedReduction.unbotD_sum_guarded_eq
    intro i
    split_ifs <;> norm_num
  · intro r i miss
    rw [BlockState.writeMem_mem, if_neg (not_and_or.mpr miss)]
    rfl

private noncomputable def dotSum (s : BlockState) (lhs rhs : RegionName)
    (size block aRow aK bCol bK : Nat) : ℝ :=
  ∑ k : Fin block, if k.val < size then
    s.readMem lhs (s.pids 0 * aRow + k.val * aK) *
    s.readMem rhs (s.pids 1 * bCol + k.val * bK) else 0

private theorem dot_run (s : BlockState) (lhs rhs bias out : RegionName)
    (size block aRow aK bCol bK width : Nat) (addBias : Bool) :
    Writes (dot lhs rhs bias out size block aRow aK bCol bK width addBias) s out
      (s.pids 0 * width + s.pids 1)
      (dotSum s lhs rhs size block aRow aK bCol bK +
        if addBias then s.readMem bias (s.pids 1) else 0) := by
  cases addBias <;>
    simp [Writes, dot, sourceDot, exec, ComputeKernel.toAlgKernel, stepStmts, stepStmt, Tile.bop,
      NumericDType.mul, NumericDType.add, evalOp.eq_def, Tile.reduceSum, Tile.reduceSumDrop,
      TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex]
  all_goals constructor
  all_goals try
    intro r i miss
    rw [BlockState.writeMem_mem, if_neg (not_and_or.mpr miss)]
    rfl
  case false.left =>
    unfold dotSum
    apply MaskedReduction.unbotD_sum_guarded_eq
    intro i
    split_ifs <;> norm_num [Option.map₂]
  case true.left =>
    apply congrArg (fun x : WithBot ℝ => WithBot.unbotD 0 (x.map (· + s.readMem bias (s.pids 1)))) (_ : _ = some _)
    unfold dotSum
    apply MaskedReduction.sum_guarded_eq_coe
    intro i
    split_ifs <;> norm_num [Option.map₂]

/-- Convert a power-of-two tile with zero lanes outside the true extent to the
logical finite sum. Arithmetic correctness also holds for every larger tile. -/
private theorem unpad {n block : Nat} (cover : n ≤ block) (g : Nat → ℝ)
    (f : Fin n → ℝ) (value : ∀ i : Fin n, g i.val = f i) :
    (∑ k : Fin block, if k.val < n then g k.val else 0) = ∑ i, f i := by
  induction block, cover using Nat.le_induction with
  | base => exact Finset.sum_congr rfl fun i _ => by simp [i.isLt, value i]
  | succ k hk ih =>
    rw [Fin.sum_univ_castSucc]
    simpa [Fin.val_last, Nat.not_lt.mpr hk] using ih

private theorem dotSum_eq (s : BlockState) (lhs rhs : RegionName)
    (size block aRow aK bCol bK : Nat) (cover : size ≤ block) (f : Fin size → ℝ)
    (point : ∀ k : Fin size,
      s.readMem lhs (s.pids 0 * aRow + k.val * aK) *
      s.readMem rhs (s.pids 1 * bCol + k.val * bK) = f k) :
    dotSum s lhs rhs size block aRow aK bCol bK = ∑ k, f k :=
  unpad cover (fun k => s.readMem lhs (s.pids 0 * aRow + k * aK) *
    s.readMem rhs (s.pids 1 * bCol + k * bK)) f point

/-- Low-level load map for the independent row-major mathematical tensor. -/
def Loaded (s : BlockState) (reg : RegionName) (a : Matrix rows cols) : Prop :=
  ∀ i j, s.readMem reg (i.val * cols + j.val) = a i j

/-- `none` requires no loaded bias cells. -/
def BiasLoaded (s : BlockState) (bias : Option (Fin outputs → ℝ)) : Prop :=
  ∀ b, bias = some b → ∀ o, s.readMem ⟨"b"⟩ o.val = b o

theorem forward_correct (s : BlockState) (x : Matrix rows inputs) (w : Matrix outputs inputs)
    (bias : Option (Fin outputs → ℝ)) (r : Fin rows) (o : Fin outputs) (block : Nat)
    (cover : inputs ≤ block) (pr : s.pids 0 = r.val) (pc : s.pids 1 = o.val)
    (hx : Loaded s ⟨"x"⟩ x) (hw : Loaded s ⟨"w"⟩ w) (hb : BiasLoaded s bias) :
    Writes (Kernel.forward inputs outputs block bias.isSome) s ⟨"y"⟩ (r.val * outputs + o.val)
      (forward x w bias r o) := by
  have sum : dotSum s ⟨"x"⟩ ⟨"w"⟩ inputs block inputs 1 inputs 1 = ∑ k, x r k * w o k := by
    apply dotSum_eq _ _ _ _ _ _ _ _ _ cover (fun k => x r k * w o k)
    intro k
    simp [pr, pc, hx r k, hw o k]
  have run := dot_run s ⟨"x"⟩ ⟨"w"⟩ ⟨"b"⟩ ⟨"y"⟩ inputs block inputs 1 inputs 1 outputs bias.isSome
  cases bias with
  | none => simpa [Kernel.forward, forward, sum, pr, pc] using run
  | some b => simpa [Kernel.forward, forward, sum, pr, pc, hb b rfl o] using run

theorem gradX_correct (s : BlockState) (dy : Matrix rows outputs) (w : Matrix outputs inputs)
    (r : Fin rows) (i : Fin inputs) (block : Nat) (cover : outputs ≤ block)
    (pr : s.pids 0 = r.val) (pc : s.pids 1 = i.val)
    (hd : Loaded s ⟨"dy"⟩ dy) (hw : Loaded s ⟨"w"⟩ w) :
    Writes (Kernel.gradX inputs outputs block) s ⟨"dx"⟩ (r.val * inputs + i.val)
      (gradX dy w r i) := by
  have sum : dotSum s ⟨"dy"⟩ ⟨"w"⟩ outputs block outputs 1 1 inputs = ∑ o, dy r o * w o i := by
    apply dotSum_eq _ _ _ _ _ _ _ _ _ cover (fun o => dy r o * w o i)
    intro o
    simp [pr, pc, Nat.add_comm i.val (o.val * inputs), hd r o, hw o i]
  simpa [Kernel.gradX, gradX, sum, pr, pc] using
    dot_run s ⟨"dy"⟩ ⟨"w"⟩ ⟨"b"⟩ ⟨"dx"⟩ outputs block outputs 1 1 inputs inputs Bool.false

theorem gradW_correct (s : BlockState) (dy : Matrix rows outputs) (x : Matrix rows inputs)
    (o : Fin outputs) (i : Fin inputs) (block : Nat) (cover : rows ≤ block)
    (pr : s.pids 0 = o.val) (pc : s.pids 1 = i.val)
    (hd : Loaded s ⟨"dy"⟩ dy) (hx : Loaded s ⟨"x"⟩ x) :
    Writes (Kernel.gradW rows inputs outputs block) s ⟨"dw"⟩ (o.val * inputs + i.val)
      (gradW dy x o i) := by
  have sum : dotSum s ⟨"dy"⟩ ⟨"x"⟩ rows block 1 outputs 1 inputs = ∑ r, dy r o * x r i := by
    apply dotSum_eq _ _ _ _ _ _ _ _ _ cover (fun r => dy r o * x r i)
    intro r
    simp [pr, pc, Nat.add_comm o.val (r.val * outputs), Nat.add_comm i.val (r.val * inputs),
      hd r o, hx r i]
  simpa [Kernel.gradW, gradW, sum, pr, pc] using
    dot_run s ⟨"dy"⟩ ⟨"x"⟩ ⟨"b"⟩ ⟨"dw"⟩ rows block 1 outputs 1 inputs inputs Bool.false

theorem gradB_correct (s : BlockState) (dy : Matrix rows outputs)
    (o : Fin outputs) (block : Nat) (cover : rows ≤ block) (pc : s.pids 0 = o.val)
    (hd : Loaded s ⟨"dy"⟩ dy) :
    Writes (Kernel.gradB rows outputs block) s ⟨"db"⟩ o.val (gradB dy o) := by
  have sum : (∑ k : Fin block, if k.val < rows then
      s.readMem ⟨"dy"⟩ (s.pids 0 + k.val * outputs) else 0) = gradB dy o := by
    apply unpad cover (fun k => s.readMem ⟨"dy"⟩ (s.pids 0 + k * outputs)) (fun r => dy r o)
    intro r
    simpa [pc, Nat.add_comm] using hd r o
  have run := db_run s ⟨"dy"⟩ ⟨"db"⟩ block rows outputs
  rw [sum, pc] at run
  exact run

#axiomsClean sourceDot_projects
#axiomsClean sourceDb_projects
#axiomsClean sourceDot_math
#axiomsClean sourceDb_math
#axiomsClean forward_correct
#axiomsClean gradX_correct
#axiomsClean gradW_correct
#axiomsClean gradB_correct

end VeriTile.NanoGPT.Linear.Triton
