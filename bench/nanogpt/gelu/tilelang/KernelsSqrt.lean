import VeriTile.TileLang
import bench.nanogpt.gelu.tilelang.Kernels

/-! #2782 (owner decision (a)): the GELU backward quotation of `Kernels.lean` with the density
denominator written `T.sqrt(2.0 * Consts[1])` instead of `(2.0 * Consts[1]) ** 0.5`, which pinned
TileLang rejects on a TIR operand. It matches `bench/nanogpt/gelu/tilelang/kernels_sqrt.py`.
`2.0 ** 0.5` on two Python numbers compiles on the pin and stays. Only the definitions that change
are repeated here, in namespace `Sqrt`; the forward kernel and the unchanged expressions
(`cdfExpr`, `sqrt2Expr`, `backwardOutExpr`, `statements`) are those of `Kernels.lean`, which is
kept unchanged. -/
namespace VeriTile.Bench.NanoGPT.GELU.TileLang.Sqrt
open VeriTile.TileLang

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
      density = T.exp2((-(x * x) / 2.0) * Consts[0]) / T.sqrt(2.0 * Consts[1]);
      DX[i] = dy * (cdf + x * density)
    };
    return DX
  }
}

def densityExpr (negateExp : Bool := true) : Value :=
  let sq : Value := .binary .mul (.ident `x) (.ident `x)
  let num : Value := if negateExp then .neg sq else sq
  .binary .div
    (.call `T.exp2 [.pos (.binary .mul (.binary .div num (.decimal "2.0"))
      (.index `Consts [.atIndex (.integer 0)]))])
    (.call `T.sqrt [.pos (.binary .mul (.decimal "2.0") (.index `Consts [.atIndex (.integer 1)]))])

def backwardBody : List Statement :=
  [.assign (.variable `x) (.index `X [.atIndex (.ident `i)]),
   .assign (.variable `dy) (.index `DY [.atIndex (.ident `i)]),
   .assign (.variable `cdf) cdfExpr,
   .assign (.variable `density) (densityExpr true),
   .assign (.index `DX [.atIndex (.ident `i)]) (backwardOutExpr true)]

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

/-- Specializing `N := n` in `backwardKernel` via `Program.bind` produces `backwardBound n`. -/
theorem backwardKernel_bind (n : Nat) :
    backwardKernel.bind [(`N, .integer n)] = .ok (backwardBound n) := rfl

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
/-- Every specialized instance `backwardBound n` stays inside the admitted TileLang subset. -/
theorem backwardBound_accepted (n : Nat) : (backwardBound n).accepted = true := by
  have htma := backwardBound_tma n
  have hnc : (backwardBound n).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have hdir := backwardBound_directOK n
  unfold Program.accepted
  rw [htma, hnc]
  simpa [backwardBound, backwardKernel, optionsOK, parametersOK, sourceIdentifier, Id.run] using hdir

theorem backwardBound_fastMath (n : Nat) : (backwardBound n).fastMath = some false := rfl

#guard backwardKernel.accepted
#guard backwardKernel.fastMath == some false
#guard statements backwardKernel == backwardBody

/-! ### The `**` refusal (#2782, DL-99)

The original backward kernel is refused; the restatement passes, and so does `2.0 ** 0.5` on two
Python numbers, in the forward kernel and in the restatement. -/

theorem original_backwardKernel_powRefused :
    VeriTile.Bench.NanoGPT.GELU.TileLang.backwardKernel.powRefusal? = some powRefusal := by
  decide +kernel
theorem original_forwardKernel_powFree :
    VeriTile.Bench.NanoGPT.GELU.TileLang.forwardKernel.powRefusal? = none := by decide +kernel
theorem backwardKernel_powFree : backwardKernel.powRefusal? = none := by decide +kernel

end VeriTile.Bench.NanoGPT.GELU.TileLang.Sqrt
