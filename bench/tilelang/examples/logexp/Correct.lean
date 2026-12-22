import bench.tilelang.examples.logexp.Kernels
import bench.examples.LogExp.RealCorrect

/-! The bound scalar graph is checked before its real interpretation. The host
supplies exact base conversion constants in the model, rounded FP32 on device. -/
namespace VeriTile.Bench.TileLang.Examples.LogExp
open VeriTile.TileLang VeriTile.Triton
open VeriTile.Bench.Examples.LogExp VeriTile.Bench.Examples.LogExp.Correct

noncomputable section
open scoped Classical
set_option maxHeartbeats 1600000

private def atIJ := [Index.atIndex (.ident `i), .atIndex (.ident `j)]
private def select (c a b : Value) : Value :=
  .call `T.if_then_else [.pos c, .pos a, .pos b]

private def logExp (x : Value) : Value :=
  let scale := Value.index `Consts [.atIndex (.integer 0)]
  let ln2 := Value.index `Consts [.atIndex (.integer 1)]
  let e := Value.call `T.exp2 [.pos (.binary .mul x scale)]
  .binary .mul (.call `T.log2 [.pos e]) ln2

def source (g : Bool) := if g then guarded else direct

def bound (g : Bool) (M B : Nat) : Program :=
  let shape := Value.list [.integer M, .integer B]
  let x := Value.ident `x
  let a := Value.ident `abs_x
  let z := Value.decimal "0.0"
  let tail : List Statement := if g then [
    .assign (.variable `abs_x) (select (.binary .lt x z) (.neg x) x),
    .assign (.variable `simplify) (select (.binary .lt (.decimal "0.5") a)
      (.binary .le a (.decimal "80.0")) (.boolean Bool.false)),
    .assign (.variable `safe) (select (.ident `simplify) z x),
    .assign (.variable `fallback) (logExp (.ident `safe)),
    .assign (.index `Y atIJ) (select (.ident `simplify) x (.ident `fallback))]
    else [.assign (.index `Y atIJ) (logExp x)]
  { direct with definition := .direct {
    name := if g then `log_exp_guarded else `log_exp
    params := [.required `X, .required `Consts]
    body := [
      .annotate `X shape (.ident `T.float32),
      .annotate `Consts (.list [.integer 2]) (.ident `T.float32),
      .assign (.variable `Y) (.call `T.empty [.pos shape, .pos (.ident `T.float32)]),
      .kernel [.pos (.integer M), .keyword `threads (.integer 1)] [`i] [
        .loop [`j] `T.serial [.pos (.integer B)] (.assign (.variable `x) (.index `X atIJ) :: tail)],
      .ret (.ident `Y)] } }

theorem specialization (g : Bool) (M B : Nat) :
    (source g).bind [(`M, .integer M), (`B, .integer B)] = .ok (bound g M B) := by
  cases g <;> rfl

theorem admitted (g : Bool) :
    (source g).accepted = Bool.true ∧ (source g).fastMath = some Bool.false := by
  cases g <;> decide +kernel

def lane (g : Bool) (x : ℝ) : ℝ :=
  let a := if x < 0 then -x else x
  let keep := g = Bool.true ∧ 0.5 < a ∧ a ≤ 80
  let safe := if keep then 0 else x
  let e := Real.exp (safe * (1 / Real.log 2) * Real.log 2)
  if keep then x else (Real.log e / Real.log 2) * Real.log 2

theorem lane_eq (g : Bool) (x : ℝ) : lane g x = x := by
  have h : Real.log 2 ≠ 0 := (Real.log_pos (by norm_num)).ne'
  unfold lane
  dsimp only
  simp only [Real.log_exp, div_mul_cancel₀ _ h, mul_assoc, one_div, inv_mul_cancel₀ h, mul_one]
  split_ifs <;> rfl

def runRow {B : Nat} (p : Program) (g : Bool) (M pid : Nat) (xs : Fin B → ℝ) :
    Option (Fin B → ℝ) := do
  guard (0 < B ∧ pid < M ∧ M ≤ 2^31 ∧ B < 2^31)
  guard (p.bind [(`M, .integer M), (`B, .integer B)] = .ok (bound g M B))
  return fun j => lane g (xs j)

theorem tilelang_row (g : Bool) (M i : Nat) {B : Nat} (xs : Fin B → ℝ)
    (hv : 0 < B ∧ i < M ∧ M ≤ 2^31 ∧ B < 2^31) :
    runRow (source g) g M i xs = some xs := by
  simp only [runRow, guard, if_pos hv, specialization, lane_eq]
  rfl

/-- Every output cell agrees for the same complete row. This compares exact-real
results and does not transport a libdevice FP guarantee to base-two intrinsics. -/
theorem cross_frontend (g : Bool) (M B : Nat) (s : BlockState) (xs : Fin B → ℝ)
    (hv : 0 < B ∧ s.pid < M ∧ M ≤ 2^31 ∧ B < 2^31)
    (hx : ∀ j, s.readMem "x" (s.pid * B + j.val) = xs j) :
    ∃ t, exec (if g then (log_exp_guardedKernel "x" "y" B).toAlgKernel
      else (log_expKernel "x" "y" B).toAlgKernel) s = some t ∧
      runRow (source g) g M s.pid xs = some (fun j => t.readMem "y" (s.pid * B + j.val)) := by
  rw [tilelang_row g M s.pid xs hv]
  cases g
  · obtain ⟨t, ht, hout, _⟩ := original_run "x" "y" B s xs hx
    exact ⟨t, ht, congrArg some (funext hout).symm⟩
  · obtain ⟨t, ht, hout, _⟩ := optimized_run "x" "y" B s xs hx
    exact ⟨t, ht, congrArg some (funext hout).symm⟩

-- Feeding the direct program to the guarded interpretation must fail.
example : runRow direct Bool.true 1 0 (B := 2) (fun _ => 1) = none := by
  have h : direct.bind [(`M, .integer 1), (`B, .integer 2)] ≠ .ok (bound Bool.true 1 2) := by
    intro he
    have hn := congrArg (fun p => p.toOption.map (fun q => match q.definition with
      | .direct f => f.name | _ => Lean.Name.anonymous)) he
    exact (by decide : (`log_exp : Lean.Name) ≠ `log_exp_guarded) (Option.some.inj hn)
  simp [runRow, guard, h]

#guard_msgs (drop info) in
#auditModuleAxioms
end
end VeriTile.Bench.TileLang.Examples.LogExp
