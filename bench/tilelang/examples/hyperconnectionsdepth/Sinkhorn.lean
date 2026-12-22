import VeriTile.TileLang
import VeriTile.Triton.Math.SinkhornMemory
import VeriTile.Meta.StatementAudit

/-! Shared source patterns and finite log-domain normalization for the two
HyperConnections examples. Model a local array by a tile, one completed serial
sum by a reduction and the final sums of products by a dot. No convergence,
rounding order, CUDA lowering or physical local-memory claim. -/
namespace VeriTile.Bench.TileLang.Examples.Sinkhorn
open VeriTile.TileLang VeriTile.Triton VeriTile.Triton.LogSinkhorn

namespace Pattern

def loadAt (buf : Lean.Name) (coords : List Value) : Value :=
  .index buf (coords.map Index.atIndex)

def put (buf : Lean.Name) (coords : List Value) (v : Value) : Statement :=
  .assign (.index buf (coords.map Index.atIndex)) v

def alloc (buf : Lean.Name) (dims : List Value) (op : Lean.Name := `T.alloc_local) : Statement :=
  .assign (.variable buf) (.call op [.pos (.list dims), .pos (.ident `T.float32)])

def serial (idx size : Lean.Name) (body : List Statement) : Statement :=
  .loop [idx] `T.serial [.pos (.ident size)] body

def tau := loadAt `Tau [.integer 0]
def exponential (x : Value) : Value :=
  .call `T.exp2 [.pos (.binary .mul x (loadAt `Consts [.integer 0]))]

def scaled (recip : Bool) (x : Value) : Value :=
  if recip then .binary .mul x (.binary .div (.decimal "1.0") tau) else .binary .div x tau

def kernel (name : Lean.Name) (args : List (Lean.Name × List Value)) (out : List Value)
    (dims : List Lean.Name) (steps : List Statement) : Program :=
  let inputs := args ++ [(`Tau, [.integer 1]), (`Consts, [.integer 2])]
  { mode := .tileLang, layouts := []
    jit := some [.flag (.symbol `tilelang.PassConfigKey.TL_ENABLE_FAST_MATH) Bool.false]
    definition := .direct {
      name := name
      params := ((inputs.map Prod.fst) ++ dims).map Parameter.required
      body := inputs.map (fun (a, shape) => .annotate a (.list shape) (.ident `T.float32)) ++
        [alloc `Out out `T.empty, .kernel [.pos (.ident `M), .keyword `threads (.integer 1)] [`b] steps,
         .ret (.ident `Out)] } }

def normalize (z u v acc logits rows cols : Lean.Name) (recip : Bool) : List Statement :=
  let i := Value.ident `i
  let j := Value.ident `j
  let zero := Value.decimal "0.0"
  let a := loadAt acc [.integer 0]
  let x := loadAt z [i, j]
  let left := loadAt u [i]
  let right := loadAt v [j]
  let addExp := fun t => put acc [.integer 0] (.binary .add a (exponential (.binary .add x t)))
  let negLog := Value.binary .sub zero
    (.binary .mul (.call `T.log2 [.pos a]) (loadAt `Consts [.integer 1]))
  [alloc z [.ident rows, .ident cols], alloc u [.ident rows], alloc v [.ident cols],
   alloc acc [.integer 1],
   serial `i rows [put u [i] zero,
     serial `j cols [put z [i, j] (scaled recip (loadAt logits [i, j]))]],
   serial `j cols [put v [j] zero],
   serial `step `Iters [
     serial `i rows [put acc [.integer 0] zero, serial `j cols [addExp right], put u [i] negLog],
     serial `j cols [put acc [.integer 0] zero, serial `i rows [addExp left], put v [j] negLog]],
   serial `i rows [serial `j cols [put z [i, j] (exponential (.binary .add (.binary .add x left) right))]]]

def mix := loadAt `Mix [.integer 0]
def accumulate (idx size : Lean.Name) (a b : Value) (store : Statement) : List Statement :=
  [put `Mix [.integer 0] (.decimal "0.0"),
   serial idx size [put `Mix [.integer 0] (.binary .add mix (.binary .mul a b))], store]

end Pattern

noncomputable section
def expBaseTwo (x : ℝ) := Real.exp (x * (1 / Real.log 2) * Real.log 2)

theorem exp_eq (x : ℝ) : expBaseTwo x = Real.exp x := by
  have h : Real.log 2 ≠ 0 := (Real.log_pos (by norm_num)).ne'
  simp [expBaseTwo, h]

theorem log_eq (x : ℝ) : Real.log x / Real.log 2 * Real.log 2 = Real.log x :=
  div_mul_cancel₀ _ (Real.log_pos (by norm_num)).ne'

variable {A B : Nat}

/-- Row updates read the previous column vector. Column updates see the new row. -/
def rounds (z : Tile .real [A, B]) (n : Nat) : Tile .real [A] × Tile .real [B] :=
  Nat.rec (motive := fun _ => Tile .real [A] × Tile .real [B])
    (⟨fun _ => 0⟩, ⟨fun _ => 0⟩)
    (fun _ prev => let r := rowUpdate z prev.2; (r, colUpdate z r)) n

theorem rounds_eq (z : Tile .real [A, B]) (n : Nat) : rounds z n = iterates z n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    change (rowUpdate z (rounds z n).2, colUpdate z (rowUpdate z (rounds z n).2)) = _
    rw [ih, iterates]

def normalize (recip : Bool) (x : Tile .real [A, B]) (tau : ℝ) (n : Nat) : Tile .real [A, B] :=
  let z := if recip then Tile.bop WithBot.realMul .scalarR x (Tile.scalar ((1 / tau : ℝ) : WithBot ℝ))
    else scale x tau
  let uv := rounds z n
  Tile.uop WithBot.realExp (Tile.bop WithBot.realAdd (.consR (.consSame .nil))
    (Tile.bop WithBot.realAdd (.consSame (.consR .nil)) z
      (Tile.expandDim ⟨1, by simp⟩ uv.1)) (Tile.expandDim ⟨0, by simp⟩ uv.2))

theorem normalize_eq (recip : Bool) (x : Tile .real [A, B]) (tau : ℝ) (n : Nat) :
    normalize recip x tau n = weights (scale x tau) n := by
  have e : Tile.bop WithBot.realMul .scalarR x (Tile.scalar ((1 / tau : ℝ) : WithBot ℝ))
      = scale x tau := by
    apply Tile.ext
    intro i
    change WithBot.realMul (x.data i) (some (1 / tau)) = WithBot.realDiv (x.data i) (some tau)
    cases x.data i <;> simp [Option.map₂, div_eq_mul_inv]
  simp only [normalize, e, ite_self, rounds_eq, weights]

#guard_msgs (drop info) in
#auditModuleAxioms
end
end VeriTile.Bench.TileLang.Examples.Sinkhorn
