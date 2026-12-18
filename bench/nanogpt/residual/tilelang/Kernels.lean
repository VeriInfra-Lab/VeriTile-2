import VeriTile.TileLang
import VeriTile.TileLang.DSL.Params

/-! TileLang source quotation of `residual_add` in `residual.py` (K-N.15, #212).
`residualAddTemplate` quotes the parameterized `@tilelang.jit` source verbatim;
`residualAddAt n` binds the outer extent `N := n` structurally to produce
`residualAddKernel n`, which launches a 1D grid of `n` CTAs (`with T.Kernel(n, threads=1) as b`)
computing `Out[b] = X[b] + Y[b]`. -/
namespace VeriTile.Bench.NanoGPT.Residual.Tile

open Lean VeriTile.TileLang

/-- Verbatim TileLang quotation of `residual_add(X, Y, N)` from `residual.py`. -/
def residualAddTemplate : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
  def residual_add(X, Y, N): {
    X: T.Tensor([N], T.float32);
    Y: T.Tensor([N], T.float32);
    Out = T.empty([N], T.float32);
    with T.Kernel(N, threads=1) as b: {
      Out[b] = X[b] + Y[b]
    };
    return Out
  }
}

/-- Indexing expression `buf[b]` for grid binder `b`. -/
def atB (buf : Name) : Value := .index buf [.atIndex (.ident `b)]

/-- Pointwise binary RHS `X[b] <op> Y[b]` (used with `.add` in `residual_add` and
`.sub` in the negative control). -/
def binExpr (op : Binary) : Value := .binary op (atB `X) (atB `Y)

/-- Device body of `residual_add` for a chosen binary operator. -/
def bodyWith (op : Binary) : List Statement :=
  [.assign (.index `Out [.atIndex (.ident `b)]) (binExpr op)]

/-- Specializing `residualAddTemplate` at concrete or symbolic length `n : Nat`. -/
def residualAddAt (n : Nat) : Except String Program :=
  residualAddTemplate.bind [(`N, .integer n)]

/-- Explicit bound `Program` obtained from `residualAddTemplate.bind [(`N, .integer n)]`. -/
def residualAddKernel (n : Nat) : Program :=
  { residualAddTemplate with
    definition := .direct ⟨`residual_add, [.required `X, .required `Y], [
      .annotate `X (.list [.integer n]) (.ident `T.float32),
      .annotate `Y (.list [.integer n]) (.ident `T.float32),
      .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer n]), .pos (.ident `T.float32)]),
      .kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`b] (bodyWith .add),
      .ret (.ident `Out)
    ]⟩ }

/-- Structural binding theorem: `residualAddTemplate.bind [(`N, .integer n)]` reduces
definitionally to `.ok (residualAddKernel n)` for every `n : Nat`. -/
theorem residualAddAt_eq (n : Nat) :
    residualAddAt n = .ok (residualAddKernel n) := rfl

open private checkProcedure hasCopy from VeriTile.TileLang.DSL.Transfer in
private theorem residualAddKernel_tma (n : Nat) :
    (residualAddKernel n).tmaSourcesAccepted = true := by
  simp [Program.tmaSourcesAccepted, residualAddKernel, residualAddTemplate,
    checkProcedure, hasCopy, bodyWith, binExpr, atB]

open private directOK staticOK launchOK valueOK argOK fits
  callsEmpty argCallsEmpty stmtCallsEmpty
  from VeriTile.TileLang.DSL.Accepted in
/-- Every bound instance `residualAddKernel n` stays inside the admitted TileLang subset. -/
theorem residualAddKernel_accepted (n : Nat) :
    (residualAddKernel n).accepted = true := by
  have hnc : (residualAddKernel n).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang (residualAddKernel n) rfl
  have htma : (residualAddKernel n).tmaSourcesAccepted = true := residualAddKernel_tma n
  have hvalInt : ∀ c, valueOK .tileLang c [] (.integer n) = true := fun _ => by simp [valueOK]
  have hcallsInt : callsEmpty (.integer n) = false := by simp [callsEmpty]
  have hfits : fits [.pos (.integer n), .keyword `threads (.integer 1)] 1 [`threads] = true := by
    with_unfolding_all rfl
  have hst1 : staticOK .tileLang
      (.annotate `X (.list [.integer n]) (.ident `T.float32)) = true := by
    simp [staticOK, valueOK, hvalInt]; decide
  have hst2 : staticOK .tileLang
      (.annotate `Y (.list [.integer n]) (.ident `T.float32)) = true := by
    simp [staticOK, valueOK, hvalInt]; decide
  have hst3 : staticOK .tileLang
      (.assign (.variable `Out) (.call `T.empty [.pos (.list [.integer n]), .pos (.ident `T.float32)])) = true := by
    simp only [staticOK, valueOK, argOK, hvalInt, List.attach, List.attachWith, List.pmap,
      List.all, Bool.and_true]
    with_unfolding_all rfl
  have hst4 : ∀ body, staticOK .tileLang
      (.kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`b] body) = false := fun _ => by
    simp [staticOK]
  have hlaunch : launchOK .tileLang []
      (.kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`b] (bodyWith .add)) = true := by
    simp only [launchOK, argOK, hvalInt, List.all, List.length, hfits, Bool.or_true, Bool.and_true]
    with_unfolding_all rfl
  unfold Program.accepted
  rw [htma, hnc]
  simp only [Id.run, pure, residualAddKernel, residualAddTemplate,
    directOK, hst1, hst2, hst3, hst4, hlaunch,
    callsEmpty, argCallsEmpty, stmtCallsEmpty, assignedNames, hcallsInt,
    List.takeWhile, List.pmap, List.attach, List.attachWith,
    List.all, List.any, List.map, List.flatMap, List.filterMap, List.drop, List.length,
    List.count, Bool.and_true, Bool.true_and, Bool.not_false, Bool.or_false, Bool.false_or]
  simp only [bodyWith, List.pmap, List.any, List.map]
  with_unfolding_all rfl

/-- Every bound instance disables fast math (`TL_ENABLE_FAST_MATH: False`). -/
theorem residualAddKernel_fastMath (n : Nat) :
    (residualAddKernel n).fastMath = some false := by
  with_unfolding_all rfl

/-- Extract the device statements inside `with T.Kernel(...)`. -/
def statements (p : Program) : List Statement :=
  match p.definition with
  | .direct f => f.body.findSome? (fun | .kernel _ _ b => some b | _ => none) |>.getD []
  | _ => []

#guard residualAddTemplate.accepted
#guard residualAddTemplate.fastMath == some false
#guard statements residualAddTemplate == bodyWith .add
#guard (residualAddAt 4).map Program.accepted == .ok true
#guard (residualAddAt 4).bind Program.signature == .ok
  ⟨`residual_add, [],
    [⟨`X, [.static 4], .float32⟩, ⟨`Y, [.static 4], .float32⟩],
    [⟨`Out, [.static 4], .float32⟩]⟩

end VeriTile.Bench.NanoGPT.Residual.Tile
