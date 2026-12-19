import Lean.Elab.Term
import VeriTile.Triton.Semantics.EvalOp

/-! Fork-owned entry point for base Triton source with checked natural subtraction. -/
namespace VeriTile.Interp.CheckedQuotation
open VeriTile.Triton

/-- The complete row-reversal expression, including the scalar broadcast and the same arange width. -/
def reversedIndices (width : Nat) : Op .nat [width] :=
  let last := Op.natRequire (.ge .nat .nil (.constNat width) (.constNat 1))
    (.sub .nat .nil (.constNat width) (.constNat 1))
  .natRequire (.ge .nat .scalarL last (.arange width))
    (.sub .nat .scalarL last (.arange width))

/-- Exactness on each active lane. The scalar guard requires a positive width. -/
theorem reversedIndices_exact (width : Nat) (positive : 0 < width) (s : BlockState) :
    ∃ values, evalOp (reversedIndices width) s = some values ∧
      ∀ i : Fin width, (values.data (i, PUnit.unit) : Int) = (width : Int) - 1 - i.val := by
  refine ⟨⟨fun i => width - 1 - i.1.val⟩, ?_, ?_⟩
  · have h : 1 ≤ width := positive
    have lanes : ∀ (a : Fin width) (b : TileIndex []), (a, b) ∈ TileShape.allIndices [width] →
        a.val ≤ width - 1 := fun a _ _ => by omega
    simp [reversedIndices, evalOp.eq_def, Tile.bop, NumericDType.sub, h]
    exact lanes
  · intro i
    have := i.isLt
    change ((width - 1 - i.val : Nat) : Int) = _
    omega

/-- An ordered scalar pair agrees with integer subtraction at its actual typed operator. -/
theorem scalarSub_exact (a b : Nat) (ordered : b ≤ a) (s : BlockState) :
    ∃ values, evalOp (.sub .nat .nil (.constNat a) (.constNat b)) s = some values ∧
      (values.data PUnit.unit : Int) = (a : Int) - b := by
  refine ⟨⟨fun _ => a - b⟩, ?_, ?_⟩
  · simp [Tile.bop, NumericDType.sub]
  · change ((a - b : Nat) : Int) = _
    omega

/-- Keep each scalar ordering proof in the elaborated declaration, including section variables. -/
def checkedWith {p : Prop} (_ : p) (k : ComputeKernel) : ComputeKernel := k

open Lean Meta Elab Term

/-- Return true only when the complete subtree matches the proved active-lane rule.
All other subtractions must have a known non-natural dtype. -/
private def checkSub (node : Expr) (evidence : IO.Ref (Array Expr)) : TermElabM Bool := do
  -- Match the entire guarded tree before descending into either copy of the inner subtraction.
  if node.isAppOf ``Op.natRequire then
    let value ← whnf node.getAppArgs.back!
    if value.isAppOf ``Op.sub then
      let rhs ← whnf value.getAppArgs.back!
      if rhs.isAppOf ``Op.arange then
        let exact ← mkAppM ``reversedIndices #[rhs.getAppArgs.back!]
        if ← isDefEq node exact then return true
  unless node.isAppOfArity ``Op.sub 8 do return false
  let args := node.getAppArgs
  let dtype ← whnf args[0]!
  let some typeName := dtype.getAppFn.constName? |
    throwError "checked_base_triton: cannot determine the subtraction dtype"
  unless (← getConstInfo typeName).isCtor do
    throwError "checked_base_triton: cannot determine the subtraction dtype"
  unless typeName == ``TileDType.nat do return false
  let right ← whnf args.back!
  let left ← whnf args[6]!
  if left.isAppOf ``Op.constNat && right.isAppOf ``Op.constNat then
    let order ← mkAppM ``LE.le #[right.getAppArgs.back!, left.getAppArgs.back!]
    -- Require a kernel-checked proof in the actual caller's context.
    for decl in ← getLCtx do
      if !decl.isImplementationDetail && (← isDefEq decl.type order) then
        evidence.modify (·.push decl.toExpr)
        return true
  throwError "checked_base_triton: natural subtraction can truncate a negative result; use signed operands or an exact active-lane rule"

private def carriesAst (type : Expr) : Bool :=
  (type.find? fun e => e.constName?.any fun n =>
    [``ComputeKernel, ``ComputeStmt, ``ComputeExpr, ``ComputeOp, ``Stmt, ``Op, ``MemAccess, ``MaskOpt].contains n).isSome

/-- Inspect the typed surface tree, including computations that have no algorithm projection.
An opaque AST or unresolved control flow cannot hide an unchecked operand. -/
private partial def check (e : Expr) (evidence : IO.Ref (Array Expr)) : TermElabM Unit := do
  unless carriesAst (← whnf (← inferType e)) do return
  let node ← whnf e
  let some head := node.getAppFn.constName? |
    throwError "checked_base_triton: cannot inspect an open kernel or operand"
  unless (← getConstInfo head).isCtor do
    throwError "checked_base_triton: cannot inspect the kernel constructor {head}"
  -- `evalOp` maps a negative value to 0 at each of these nodes (`Int.toNat` or `Nat` subtraction).
  if head == ``Op.castIntToNat then
    throwError "checked_base_triton: signed-to-natural conversion (castIntToNat) is refused on the checked entry because it maps a negative value to zero; use natural operands with exact ordering evidence"
  if head == ``Op.ptrSub then
    throwError "checked_base_triton: pointer subtraction (ptrSub) is refused on the checked entry because it clamps a negative address to zero; write the address as base plus a natural offset"
  if head == ``Op.advanceBlockPtr || head == ``Op.advanceBlockPtrDyn then
    throwError "checked_base_triton: block-pointer advance ({head}) is refused on the checked entry because it clamps a negative offset to zero"
  unless ← checkSub node evidence do
    for arg in node.getAppArgs do check arg evidence

/-- Elaborate a base quotation or an existing kernel through its original frontend, check the
resulting typed AST, and return the original kernel definitionally unchanged. -/
elab "checked_base_triton " k:term : term => do
  let value ← elabTermEnsuringType k (mkConst ``ComputeKernel)
  synthesizeSyntheticMVarsNoPostponing
  let value ← instantiateMVars value
  let evidence ← IO.mkRef #[]
  withRef k <| check value evidence
  (← evidence.get).foldlM (fun result proof => mkAppM ``checkedWith #[proof, result]) value

end VeriTile.Interp.CheckedQuotation
