import VeriTile.TileLang

/-! Native TileLang quotations for nanoGPT dropout with `p > 0` (#225),
matching `bench/nanogpt/dropout/tilelang/kernels.py` and the shared specification
`bench/nanogpt/dropout/Spec.lean`.

Fallback reason (authorized in #225):
TileLang `35850c06` (`tilelang/cuda/language/random.py`) exposes cuRAND-backed
`T.rng_init` / `T.rng_rand` / `T.rng_rand_float`, whose stream differs from
Triton's `tl.rand` and which are outside the admitted `VeriTile/TileLang/DSL`
subset (`Exports.lean` L567–569 only; not admitted in `Accepted.lean` or
evaluated in `Expr.lean`). Passing the keep mask as an input tensor `Mask`
(`Mask[i] > 0.0` keeps lane `i`) keeps all three kernels inside the admitted
subset with zero new axioms and enables exact `Triton ≡ TileLang` equivalence
given the same mask.

All three kernels bind one CTA per element (`with T.Kernel(N, threads=1) as i`)
and disable fast math (`TL_ENABLE_FAST_MATH: False`):
- `forwardKernel`: `Out[i] = T.if_then_else(m > 0.0, x / (1.0 - p), 0.0)`
- `backwardKernel`: `DX[i] = T.if_then_else(m > 0.0, dy / (1.0 - p), 0.0)`
- `backwardShiftedKernel` (negative control): reads `Mask[i + 1]` from
  `Mask: T.Tensor([M], T.float32)` instead of `Mask[i]`, mirroring Triton's
  `dropout_backward_shifted_kernel` (`tl.rand(seed, offsets + 1)`). -/
namespace VeriTile.Bench.NanoGPT.Dropout.TileLang
open VeriTile.TileLang

def forwardKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def dropout_forward(X, Mask, Cfg, N): {
    X: T.Tensor([N], T.float32);
    Mask: T.Tensor([N], T.float32);
    Cfg: T.Tensor([1], T.float32);
    Out = T.empty([N], T.float32);
    with T.Kernel(N, threads=1) as i: {
      x = X[i];
      m = Mask[i];
      p = Cfg[0];
      Out[i] = T.if_then_else(m > 0.0, x / (1.0 - p), 0.0)
    };
    return Out
  }
}

def backwardKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def dropout_backward(DY, Mask, Cfg, N): {
    DY: T.Tensor([N], T.float32);
    Mask: T.Tensor([N], T.float32);
    Cfg: T.Tensor([1], T.float32);
    DX = T.empty([N], T.float32);
    with T.Kernel(N, threads=1) as i: {
      dy = DY[i];
      m = Mask[i];
      p = Cfg[0];
      DX[i] = T.if_then_else(m > 0.0, dy / (1.0 - p), 0.0)
    };
    return DX
  }
}

def backwardShiftedKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def dropout_backward_shifted(DY, Mask, Cfg, N, M): {
    DY: T.Tensor([N], T.float32);
    Mask: T.Tensor([M], T.float32);
    Cfg: T.Tensor([1], T.float32);
    DX = T.empty([N], T.float32);
    with T.Kernel(N, threads=1) as i: {
      dy = DY[i];
      m = Mask[i + 1];
      p = Cfg[0];
      DX[i] = T.if_then_else(m > 0.0, dy / (1.0 - p), 0.0)
    };
    return DX
  }
}

def dropoutSelectExpr (valVar : Lean.Name) : Value :=
  .call `T.if_then_else
    [.pos (.binary .gt (.ident `m) (.decimal "0.0")),
     .pos (.binary .div (.ident valVar) (.binary .sub (.decimal "1.0") (.ident `p))),
     .pos (.decimal "0.0")]

def forwardBody : List Statement :=
  [.assign (.variable `x) (.index `X [.atIndex (.ident `i)]),
   .assign (.variable `m) (.index `Mask [.atIndex (.ident `i)]),
   .assign (.variable `p) (.index `Cfg [.atIndex (.integer 0)]),
   .assign (.index `Out [.atIndex (.ident `i)]) (dropoutSelectExpr `x)]

def backwardBody : List Statement :=
  [.assign (.variable `dy) (.index `DY [.atIndex (.ident `i)]),
   .assign (.variable `m) (.index `Mask [.atIndex (.ident `i)]),
   .assign (.variable `p) (.index `Cfg [.atIndex (.integer 0)]),
   .assign (.index `DX [.atIndex (.ident `i)]) (dropoutSelectExpr `dy)]

def backwardShiftedBody : List Statement :=
  [.assign (.variable `dy) (.index `DY [.atIndex (.ident `i)]),
   .assign (.variable `m) (.index `Mask [.atIndex (.binary .add (.ident `i) (.integer 1))]),
   .assign (.variable `p) (.index `Cfg [.atIndex (.integer 0)]),
   .assign (.index `DX [.atIndex (.ident `i)]) (dropoutSelectExpr `dy)]

def forwardBound (n : Nat) : Program :=
  { forwardKernel with
    definition := .direct {
      name := `dropout_forward
      params := [.required `X, .required `Mask, .required `Cfg]
      body := [
        .annotate `X (.list [.integer n]) (.ident `T.float32),
        .annotate `Mask (.list [.integer n]) (.ident `T.float32),
        .annotate `Cfg (.list [.integer 1]) (.ident `T.float32),
        .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer n]), .pos (.ident `T.float32)]),
        .kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`i] forwardBody,
        .ret (.ident `Out)
      ]
    } }

def backwardBound (n : Nat) : Program :=
  { backwardKernel with
    definition := .direct {
      name := `dropout_backward
      params := [.required `DY, .required `Mask, .required `Cfg]
      body := [
        .annotate `DY (.list [.integer n]) (.ident `T.float32),
        .annotate `Mask (.list [.integer n]) (.ident `T.float32),
        .annotate `Cfg (.list [.integer 1]) (.ident `T.float32),
        .assign (.variable `DX) (.call `T.empty [.pos (.list [.integer n]), .pos (.ident `T.float32)]),
        .kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`i] backwardBody,
        .ret (.ident `DX)
      ]
    } }

def backwardShiftedBound (n m : Nat) : Program :=
  { backwardShiftedKernel with
    definition := .direct {
      name := `dropout_backward_shifted
      params := [.required `DY, .required `Mask, .required `Cfg]
      body := [
        .annotate `DY (.list [.integer n]) (.ident `T.float32),
        .annotate `Mask (.list [.integer m]) (.ident `T.float32),
        .annotate `Cfg (.list [.integer 1]) (.ident `T.float32),
        .assign (.variable `DX) (.call `T.empty [.pos (.list [.integer n]), .pos (.ident `T.float32)]),
        .kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`i] backwardShiftedBody,
        .ret (.ident `DX)
      ]
    } }

/-- Specializing `N := n` in `forwardKernel` via `Program.bind` produces `forwardBound n`. -/
theorem forwardKernel_bind (n : Nat) :
    forwardKernel.bind [(`N, .integer n)] = .ok (forwardBound n) := rfl

/-- Specializing `N := n` in `backwardKernel` via `Program.bind` produces `backwardBound n`. -/
theorem backwardKernel_bind (n : Nat) :
    backwardKernel.bind [(`N, .integer n)] = .ok (backwardBound n) := rfl

/-- Specializing `N := n, M := m` in `backwardShiftedKernel` via `Program.bind`
produces `backwardShiftedBound n m`. -/
theorem backwardShiftedKernel_bind (n m : Nat) :
    backwardShiftedKernel.bind [(`N, .integer n), (`M, .integer m)] =
      .ok (backwardShiftedBound n m) := rfl

open private checkProcedure hasCopy from VeriTile.TileLang.DSL.Transfer in
private theorem forwardBound_tma (n : Nat) : (forwardBound n).tmaSourcesAccepted = true := by
  unfold Program.tmaSourcesAccepted checkProcedure
  simp [forwardBound, forwardBody, hasCopy]

open private checkProcedure hasCopy from VeriTile.TileLang.DSL.Transfer in
private theorem backwardBound_tma (n : Nat) : (backwardBound n).tmaSourcesAccepted = true := by
  unfold Program.tmaSourcesAccepted checkProcedure
  simp [backwardBound, backwardBody, hasCopy]

open private checkProcedure hasCopy from VeriTile.TileLang.DSL.Transfer in
private theorem backwardShiftedBound_tma (n m : Nat) :
    (backwardShiftedBound n m).tmaSourcesAccepted = true := by
  unfold Program.tmaSourcesAccepted checkProcedure
  simp [backwardShiftedBound, backwardShiftedBody, hasCopy]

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
    show sourceIdentifier `Mask = true from rfl, show sourceIdentifier `Cfg = true from rfl,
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
    Bool.or_false, Bool.not_false, Id.run, Pure.pure, show sourceIdentifier `DY = true from rfl,
    show sourceIdentifier `Mask = true from rfl, show sourceIdentifier `Cfg = true from rfl,
    show sourceIdentifier `DX = true from rfl, show sourceValueName `T.float32 = true from rfl, h1]
  with_unfolding_all rfl

set_option maxRecDepth 16384 in
open private directOK launchOK staticOK valueOK argOK stmtCallsEmpty callsEmpty
    argCallsEmpty from VeriTile.TileLang.DSL.Accepted in
private theorem backwardShiftedBound_directOK (n m : Nat) :
    directOK .tileLang [] (match (backwardShiftedBound n m).definition with
      | .direct f => f
      | _ => ⟨`x, [], []⟩) = true := by
  have h1 : launchOK .tileLang []
      (.kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`i] backwardShiftedBody) =
        true := by
    simp only [launchOK, valueOK, argOK, List.all, Bool.and_true, List.length_singleton, fits_grid1,
      Bool.or_true]
    with_unfolding_all rfl
  simp only [backwardShiftedBound, directOK, staticOK, valueOK, argOK, callAllowed_empty,
    stmtCallsEmpty, callsEmpty, argCallsEmpty, List.takeWhile, List.length, List.drop, List.all,
    List.any, List.attach, List.attachWith, List.pmap, List.filterMap, List.flatMap, List.map,
    List.flatten, List.mapM, assignedNames, Bool.and_true, Bool.true_and, Bool.false_or,
    Bool.or_false, Bool.not_false, Id.run, Pure.pure, show sourceIdentifier `DY = true from rfl,
    show sourceIdentifier `Mask = true from rfl, show sourceIdentifier `Cfg = true from rfl,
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

open private optionsOK parametersOK from VeriTile.TileLang.DSL.Accepted in
/-- Every specialized instance `backwardShiftedBound n m` stays inside the admitted TileLang subset. -/
theorem backwardShiftedBound_accepted (n m : Nat) : (backwardShiftedBound n m).accepted = true := by
  have htma := backwardShiftedBound_tma n m
  have hnc : (backwardShiftedBound n m).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have hdir := backwardShiftedBound_directOK n m
  unfold Program.accepted
  rw [htma, hnc]
  simpa [backwardShiftedBound, backwardShiftedKernel, optionsOK, parametersOK, sourceIdentifier,
    Id.run] using hdir

theorem forwardBound_fastMath (n : Nat) : (forwardBound n).fastMath = some false := rfl
theorem backwardBound_fastMath (n : Nat) : (backwardBound n).fastMath = some false := rfl
theorem backwardShiftedBound_fastMath (n m : Nat) :
    (backwardShiftedBound n m).fastMath = some false := rfl

def statements (p : Program) : List Statement :=
  match p.definition with
  | .direct f => f.body.findSome? (fun | .kernel _ _ b => some b | _ => none) |>.getD []
  | _ => []

#guard forwardKernel.accepted
#guard backwardKernel.accepted
#guard backwardShiftedKernel.accepted
#guard forwardKernel.fastMath == some false
#guard backwardKernel.fastMath == some false
#guard backwardShiftedKernel.fastMath == some false
#guard statements forwardKernel == forwardBody
#guard statements backwardKernel == backwardBody
#guard statements backwardShiftedKernel == backwardShiftedBody

end VeriTile.Bench.NanoGPT.Dropout.TileLang
