import VeriTile.TileLang

/-! Native TileLang quotations for exact-erf GELU forward and backward (#211),
matching `bench/nanogpt/gelu/tilelang/kernels.py` and `bench/nanogpt/gelu/Spec.lean`.

Both kernels parameterize the 1D vector length `N` as an outer parameter and bind
one CTA per element (`with T.Kernel(N, threads=1) as i`). `forwardKernel` uses
`T.erf` and `2.0 ** 0.5` (`Real.sqrt 2`); `backwardKernel` additionally uses
`T.exp2` and `Consts: T.Tensor([2], T.float32)` holding `[1 / Real.log 2, Real.pi]`
so that `exp(-x^2 / 2) = exp2((-x^2 / 2) * log2(e))` and `√(2π) = (2 * π) ** 0.5`
in exact real arithmetic. -/
namespace VeriTile.Bench.NanoGPT.GELU.TileLang
open VeriTile.TileLang

def forwardKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def gelu_forward(X, N): {
    X: T.Tensor([N], T.float32);
    Out = T.empty([N], T.float32);
    with T.Kernel(N, threads=1) as i: {
      x = X[i];
      cdf = (1.0 + T.erf(x / (2.0 ** 0.5))) / 2.0;
      Out[i] = x * cdf
    };
    return Out
  }
}

def backwardKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def gelu_backward(X, DY, Consts, N): {
    X: T.Tensor([N], T.float32);
    DY: T.Tensor([N], T.float32);
    Consts: T.Tensor([2], T.float32);
    DX = T.empty([N], T.float32);
    with T.Kernel(N, threads=1) as i: {
      x = X[i];
      dy = DY[i];
      cdf = (1.0 + T.erf(x / (2.0 ** 0.5))) / 2.0;
      density = T.exp2((-(x * x) / 2.0) * Consts[0]) / ((2.0 * Consts[1]) ** 0.5);
      DX[i] = dy * (cdf + x * density)
    };
    return DX
  }
}

def sqrt2Expr : Value := .binary .pow (.decimal "2.0") (.decimal "0.5")

def cdfExpr : Value :=
  .binary .div
    (.binary .add (.decimal "1.0")
      (.call `T.erf [.pos (.binary .div (.ident `x) sqrt2Expr)]))
    (.decimal "2.0")

def forwardOutExpr : Value :=
  .binary .mul (.ident `x) (.ident `cdf)

def densityExpr (negateExp : Bool := true) : Value :=
  let sq : Value := .binary .mul (.ident `x) (.ident `x)
  let num : Value := if negateExp then .neg sq else sq
  .binary .div
    (.call `T.exp2 [.pos (.binary .mul (.binary .div num (.decimal "2.0"))
      (.index `Consts [.atIndex (.integer 0)]))])
    (.binary .pow
      (.binary .mul (.decimal "2.0") (.index `Consts [.atIndex (.integer 1)]))
      (.decimal "0.5"))

def backwardOutExpr (includeDensity : Bool := true) : Value :=
  if includeDensity then
    .binary .mul (.ident `dy)
      (.binary .add (.ident `cdf) (.binary .mul (.ident `x) (.ident `density)))
  else
    .binary .mul (.ident `dy) (.ident `cdf)

def forwardBody : List Statement :=
  [.assign (.variable `x) (.index `X [.atIndex (.ident `i)]),
   .assign (.variable `cdf) cdfExpr,
   .assign (.index `Out [.atIndex (.ident `i)]) forwardOutExpr]

def backwardBody : List Statement :=
  [.assign (.variable `x) (.index `X [.atIndex (.ident `i)]),
   .assign (.variable `dy) (.index `DY [.atIndex (.ident `i)]),
   .assign (.variable `cdf) cdfExpr,
   .assign (.variable `density) (densityExpr true),
   .assign (.index `DX [.atIndex (.ident `i)]) (backwardOutExpr true)]

def forwardBound (n : Nat) : Program :=
  { forwardKernel with
    definition := .direct {
      name := `gelu_forward
      params := [.required `X]
      body := [
        .annotate `X (.list [.integer n]) (.ident `T.float32),
        .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer n]), .pos (.ident `T.float32)]),
        .kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`i] forwardBody,
        .ret (.ident `Out)
      ]
    } }

def backwardBound (n : Nat) : Program :=
  { backwardKernel with
    definition := .direct {
      name := `gelu_backward
      params := [.required `X, .required `DY, .required `Consts]
      body := [
        .annotate `X (.list [.integer n]) (.ident `T.float32),
        .annotate `DY (.list [.integer n]) (.ident `T.float32),
        .annotate `Consts (.list [.integer 2]) (.ident `T.float32),
        .assign (.variable `DX) (.call `T.empty [.pos (.list [.integer n]), .pos (.ident `T.float32)]),
        .kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`i] backwardBody,
        .ret (.ident `DX)
      ]
    } }

/-- Specializing `N := n` in `forwardKernel` via `Program.bind` produces `forwardBound n`. -/
theorem forwardKernel_bind (n : Nat) :
    forwardKernel.bind [(`N, .integer n)] = .ok (forwardBound n) := rfl

/-- Specializing `N := n` in `backwardKernel` via `Program.bind` produces `backwardBound n`. -/
theorem backwardKernel_bind (n : Nat) :
    backwardKernel.bind [(`N, .integer n)] = .ok (backwardBound n) := rfl

open private checkProcedure hasCopy from VeriTile.TileLang.DSL.Transfer in
private theorem forwardBound_tma (n : Nat) : (forwardBound n).tmaSourcesAccepted = true := by
  unfold Program.tmaSourcesAccepted checkProcedure
  simp [forwardBound, forwardBody, hasCopy]

open private checkProcedure hasCopy from VeriTile.TileLang.DSL.Transfer in
private theorem backwardBound_tma (n : Nat) : (backwardBound n).tmaSourcesAccepted = true := by
  unfold Program.tmaSourcesAccepted checkProcedure
  simp [backwardBound, backwardBody, hasCopy]

open private Context.prelude callAllowed from VeriTile.TileLang.DSL.Accepted in
private theorem callAllowed_empty (n : Nat) :
    callAllowed .tileLang Context.prelude [] `T.empty
      [.pos (.list [.integer n]), .pos (.ident `T.float32)] = true := rfl

open private fits from VeriTile.TileLang.DSL.Accepted in
private theorem fits_grid1 (n : Nat) :
    fits [.pos (.integer n), .keyword `threads (.integer 1)] 1 [`threads] = true := rfl

set_option maxRecDepth 16384 in
open private directOK launchOK staticOK valueOK argOK stmtCallsEmpty callsEmpty
    argCallsEmpty from VeriTile.TileLang.DSL.Accepted in
private theorem forwardBound_directOK (n : Nat) :
    directOK .tileLang [] (match (forwardBound n).definition with
      | .direct f => f
      | _ => ⟨`x, [], []⟩) = true := by
  have h1 : launchOK .tileLang []
      (.kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`i] forwardBody) = true := by
    simp only [launchOK, valueOK, argOK, List.all, Bool.and_true, List.length_singleton, fits_grid1,
      Bool.or_true]
    with_unfolding_all rfl
  simp only [forwardBound, directOK, staticOK, valueOK, argOK, callAllowed_empty,
    stmtCallsEmpty, callsEmpty, argCallsEmpty, List.takeWhile, List.length, List.drop, List.all,
    List.any, List.attach, List.attachWith, List.pmap, List.filterMap, List.flatMap, List.map,
    List.flatten, List.mapM, assignedNames, Bool.and_true, Bool.true_and, Bool.false_or,
    Bool.or_false, Bool.not_false, Id.run, Pure.pure, show sourceIdentifier `X = true from rfl,
    show sourceIdentifier `Out = true from rfl, show sourceValueName `T.float32 = true from rfl, h1]
  with_unfolding_all rfl

set_option maxRecDepth 16384 in
open private directOK launchOK staticOK valueOK argOK stmtCallsEmpty callsEmpty
    argCallsEmpty from VeriTile.TileLang.DSL.Accepted in
private theorem backwardBound_directOK (n : Nat) :
    directOK .tileLang [] (match (backwardBound n).definition with
      | .direct f => f
      | _ => ⟨`x, [], []⟩) = true := by
  have h1 : launchOK .tileLang []
      (.kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`i] backwardBody) = true := by
    simp only [launchOK, valueOK, argOK, List.all, Bool.and_true, List.length_singleton, fits_grid1,
      Bool.or_true]
    with_unfolding_all rfl
  simp only [backwardBound, directOK, staticOK, valueOK, argOK, callAllowed_empty,
    stmtCallsEmpty, callsEmpty, argCallsEmpty, List.takeWhile, List.length, List.drop, List.all,
    List.any, List.attach, List.attachWith, List.pmap, List.filterMap, List.flatMap, List.map,
    List.flatten, List.mapM, assignedNames, Bool.and_true, Bool.true_and, Bool.false_or,
    Bool.or_false, Bool.not_false, Id.run, Pure.pure, show sourceIdentifier `X = true from rfl,
    show sourceIdentifier `DY = true from rfl, show sourceIdentifier `Consts = true from rfl,
    show sourceIdentifier `DX = true from rfl, show sourceValueName `T.float32 = true from rfl, h1]
  with_unfolding_all rfl

open private optionsOK parametersOK from VeriTile.TileLang.DSL.Accepted in
/-- Every specialized instance `forwardBound n` stays inside the admitted TileLang subset. -/
theorem forwardBound_accepted (n : Nat) : (forwardBound n).accepted = true := by
  have htma := forwardBound_tma n
  have hnc : (forwardBound n).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have hdir := forwardBound_directOK n
  unfold Program.accepted
  rw [htma, hnc]
  simpa [forwardBound, forwardKernel, optionsOK, parametersOK, sourceIdentifier, Id.run] using hdir

open private optionsOK parametersOK from VeriTile.TileLang.DSL.Accepted in
/-- Every specialized instance `backwardBound n` stays inside the admitted TileLang subset. -/
theorem backwardBound_accepted (n : Nat) : (backwardBound n).accepted = true := by
  have htma := backwardBound_tma n
  have hnc : (backwardBound n).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have hdir := backwardBound_directOK n
  unfold Program.accepted
  rw [htma, hnc]
  simpa [backwardBound, backwardKernel, optionsOK, parametersOK, sourceIdentifier, Id.run] using hdir

theorem forwardBound_fastMath (n : Nat) : (forwardBound n).fastMath = some false := rfl
theorem backwardBound_fastMath (n : Nat) : (backwardBound n).fastMath = some false := rfl

def statements (p : Program) : List Statement :=
  match p.definition with
  | .direct f => f.body.findSome? (fun | .kernel _ _ b => some b | _ => none) |>.getD []
  | _ => []

#guard forwardKernel.accepted
#guard backwardKernel.accepted
#guard forwardKernel.fastMath == some false
#guard backwardKernel.fastMath == some false
#guard statements forwardKernel == forwardBody
#guard statements backwardKernel == backwardBody

end VeriTile.Bench.NanoGPT.GELU.TileLang
