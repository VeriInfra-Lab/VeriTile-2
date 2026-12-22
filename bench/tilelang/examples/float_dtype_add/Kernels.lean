import VeriTile.TileLang
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Native TileLang quotations for FloatDTypeAdd (#2585, Part A), matching
`bench/tilelang/examples/float_dtype_add/kernels.py` and the Triton specification
under `bench/examples/FloatDTypeAdd/`.

Kernels:
1. `floatAddKernel` (`float_add`): 1-D FP32 addition with explicit FP32 fragment register
   staging `out_fp32 = T.alloc_fragment([1], T.float32)` mirroring Triton's explicit
   `output.to(tl.float32)` cast before the global FP32 store.
2. `floatAddCommutedKernel` (`float_add_commuted`): commutes addition to `y + x` with the
   same explicit FP32 fragment staging.
3. `floatSubKernel` (`float_sub`, negative control): computes `x - y`.

Every kernel disables fast math (`TL_ENABLE_FAST_MATH: False`), satisfies `accepted = true`,
and specializes symbolically via `Program.bind`. -/
namespace VeriTile.Bench.TileLang.Examples.FloatDTypeAdd
open VeriTile.TileLang

def floatAddKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def float_add(X, Y, N): {
    X: T.Tensor([N], T.float32);
    Y: T.Tensor([N], T.float32);
    Out = T.empty([N], T.float32);
    with T.Kernel(N, threads=1) as i: {
      out_fp32 = T.alloc_fragment([1], T.float32);
      x = X[i];
      y = Y[i];
      out_fp32[0] = x + y;
      Out[i] = out_fp32[0]
    };
    return Out
  }
}

def floatAddCommutedKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def float_add_commuted(X, Y, N): {
    X: T.Tensor([N], T.float32);
    Y: T.Tensor([N], T.float32);
    Out = T.empty([N], T.float32);
    with T.Kernel(N, threads=1) as i: {
      out_fp32 = T.alloc_fragment([1], T.float32);
      x = X[i];
      y = Y[i];
      out_fp32[0] = y + x;
      Out[i] = out_fp32[0]
    };
    return Out
  }
}

def floatSubKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def float_sub(X, Y, N): {
    X: T.Tensor([N], T.float32);
    Y: T.Tensor([N], T.float32);
    Out = T.empty([N], T.float32);
    with T.Kernel(N, threads=1) as i: {
      out_fp32 = T.alloc_fragment([1], T.float32);
      x = X[i];
      y = Y[i];
      out_fp32[0] = x - y;
      Out[i] = out_fp32[0]
    };
    return Out
  }
}

/-! ### Explicit device bodies and bound programs -/

def floatAddBody : List Statement :=
  [.assign (.variable `out_fp32) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
   .assign (.variable `x) (.index `X [.atIndex (.ident `i)]),
   .assign (.variable `y) (.index `Y [.atIndex (.ident `i)]),
   .assign (.index `out_fp32 [.atIndex (.integer 0)]) (.binary .add (.ident `x) (.ident `y)),
   .assign (.index `Out [.atIndex (.ident `i)]) (.index `out_fp32 [.atIndex (.integer 0)])]

def floatAddCommutedBody : List Statement :=
  [.assign (.variable `out_fp32) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
   .assign (.variable `x) (.index `X [.atIndex (.ident `i)]),
   .assign (.variable `y) (.index `Y [.atIndex (.ident `i)]),
   .assign (.index `out_fp32 [.atIndex (.integer 0)]) (.binary .add (.ident `y) (.ident `x)),
   .assign (.index `Out [.atIndex (.ident `i)]) (.index `out_fp32 [.atIndex (.integer 0)])]

def floatSubBody : List Statement :=
  [.assign (.variable `out_fp32) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
   .assign (.variable `x) (.index `X [.atIndex (.ident `i)]),
   .assign (.variable `y) (.index `Y [.atIndex (.ident `i)]),
   .assign (.index `out_fp32 [.atIndex (.integer 0)]) (.binary .sub (.ident `x) (.ident `y)),
   .assign (.index `Out [.atIndex (.ident `i)]) (.index `out_fp32 [.atIndex (.integer 0)])]

def floatAddBound (n : Nat) : Program :=
  { floatAddKernel with
    definition := .direct {
      name := `float_add
      params := [.required `X, .required `Y]
      body := [
        .annotate `X (.list [.integer n]) (.ident `T.float32),
        .annotate `Y (.list [.integer n]) (.ident `T.float32),
        .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer n]), .pos (.ident `T.float32)]),
        .kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`i] floatAddBody,
        .ret (.ident `Out)
      ]
    } }

def floatAddCommutedBound (n : Nat) : Program :=
  { floatAddCommutedKernel with
    definition := .direct {
      name := `float_add_commuted
      params := [.required `X, .required `Y]
      body := [
        .annotate `X (.list [.integer n]) (.ident `T.float32),
        .annotate `Y (.list [.integer n]) (.ident `T.float32),
        .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer n]), .pos (.ident `T.float32)]),
        .kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`i] floatAddCommutedBody,
        .ret (.ident `Out)
      ]
    } }

def floatSubBound (n : Nat) : Program :=
  { floatSubKernel with
    definition := .direct {
      name := `float_sub
      params := [.required `X, .required `Y]
      body := [
        .annotate `X (.list [.integer n]) (.ident `T.float32),
        .annotate `Y (.list [.integer n]) (.ident `T.float32),
        .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer n]), .pos (.ident `T.float32)]),
        .kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`i] floatSubBody,
        .ret (.ident `Out)
      ]
    } }

/-! ### Structural `Program.bind`, admission, and fast-math theorems -/

theorem floatAddKernel_bind (n : Nat) :
    floatAddKernel.bind [(`N, .integer n)] = .ok (floatAddBound n) := rfl

theorem floatAddCommutedKernel_bind (n : Nat) :
    floatAddCommutedKernel.bind [(`N, .integer n)] = .ok (floatAddCommutedBound n) := rfl

theorem floatSubKernel_bind (n : Nat) :
    floatSubKernel.bind [(`N, .integer n)] = .ok (floatSubBound n) := rfl

#guard floatAddKernel.accepted
#guard floatAddCommutedKernel.accepted
#guard floatSubKernel.accepted

#guard floatAddKernel.fastMath == some false
#guard floatAddCommutedKernel.fastMath == some false
#guard floatSubKernel.fastMath == some false

set_option maxRecDepth 32768

section AcceptedProofs
open private Context Context.prelude Context.expression Context.statement Context.iterator
    callAllowed fits directOK launchOK staticOK statementOK topAllocationOK placeOK valueOK
    argOK indexOK stmtCallsEmpty callsEmpty argCallsEmpty indexCallsEmpty optionsOK parametersOK
    from VeriTile.TileLang.DSL.Accepted
open private checkProcedure hasCopy from VeriTile.TileLang.DSL.Transfer

private theorem callAllowed_empty_fp32 (n : Nat) :
    callAllowed .tileLang Context.prelude [] `T.empty
      [.pos (.list [.integer n]), .pos (.ident `T.float32)] = true := rfl

private theorem fits_grid1 (v : Value) (t : Nat) :
    fits [.pos v, .keyword `threads (.integer t)] 1 [`threads] = true := rfl

private theorem tma_direct_of_no_copy (p : Program) (f : Procedure)
    (hm : p.mode = .tileLang) (hd : p.definition = .direct f)
    (hno : f.body.any hasCopy = false) :
    p.tmaSourcesAccepted = true := by
  unfold Program.tmaSourcesAccepted
  rw [hm, hd]
  simp [checkProcedure, hno]

theorem floatAddBound_accepted (n : Nat) :
    (floatAddBound n).accepted = Bool.true := by
  have htma : (floatAddBound n).tmaSourcesAccepted = true := by
    apply tma_direct_of_no_copy _ _ rfl rfl; simp [floatAddBody, hasCopy]
  have hnc : (floatAddBound n).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have h1 : launchOK .tileLang []
      (.kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`i] floatAddBody) = true := by
    simp only [launchOK, valueOK, argOK, List.all, Bool.and_true, List.length_singleton, fits_grid1,
      Bool.or_true]
    with_unfolding_all rfl
  unfold Program.accepted
  rw [htma, hnc]
  simp only [floatAddBound, floatAddKernel, optionsOK, parametersOK, directOK, staticOK, valueOK,
    argOK, callAllowed_empty_fp32, stmtCallsEmpty, callsEmpty, argCallsEmpty, List.takeWhile,
    List.length, List.drop, List.all, List.any, List.attach, List.attachWith, List.pmap,
    List.filterMap, List.flatMap, List.map, List.flatten, List.mapM, assignedNames,
    Bool.and_true, Bool.true_and, Bool.false_or, Bool.or_false, Bool.not_false, Id.run, Pure.pure,
    show sourceIdentifier `X = true from rfl, show sourceIdentifier `Y = true from rfl,
    show sourceIdentifier `Out = true from rfl, show sourceValueName `T.float32 = true from rfl, h1]
  with_unfolding_all rfl

theorem floatAddCommutedBound_accepted (n : Nat) :
    (floatAddCommutedBound n).accepted = Bool.true := by
  have htma : (floatAddCommutedBound n).tmaSourcesAccepted = true := by
    apply tma_direct_of_no_copy _ _ rfl rfl; simp [floatAddCommutedBody, hasCopy]
  have hnc : (floatAddCommutedBound n).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have h1 : launchOK .tileLang []
      (.kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`i] floatAddCommutedBody) = true := by
    simp only [launchOK, valueOK, argOK, List.all, Bool.and_true, List.length_singleton, fits_grid1,
      Bool.or_true]
    with_unfolding_all rfl
  unfold Program.accepted
  rw [htma, hnc]
  simp only [floatAddCommutedBound, floatAddCommutedKernel, optionsOK, parametersOK, directOK, staticOK, valueOK,
    argOK, callAllowed_empty_fp32, stmtCallsEmpty, callsEmpty, argCallsEmpty, List.takeWhile,
    List.length, List.drop, List.all, List.any, List.attach, List.attachWith, List.pmap,
    List.filterMap, List.flatMap, List.map, List.flatten, List.mapM, assignedNames,
    Bool.and_true, Bool.true_and, Bool.false_or, Bool.or_false, Bool.not_false, Id.run, Pure.pure,
    show sourceIdentifier `X = true from rfl, show sourceIdentifier `Y = true from rfl,
    show sourceIdentifier `Out = true from rfl, show sourceValueName `T.float32 = true from rfl, h1]
  with_unfolding_all rfl

theorem floatSubBound_accepted (n : Nat) :
    (floatSubBound n).accepted = Bool.true := by
  have htma : (floatSubBound n).tmaSourcesAccepted = true := by
    apply tma_direct_of_no_copy _ _ rfl rfl; simp [floatSubBody, hasCopy]
  have hnc : (floatSubBound n).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have h1 : launchOK .tileLang []
      (.kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`i] floatSubBody) = true := by
    simp only [launchOK, valueOK, argOK, List.all, Bool.and_true, List.length_singleton, fits_grid1,
      Bool.or_true]
    with_unfolding_all rfl
  unfold Program.accepted
  rw [htma, hnc]
  simp only [floatSubBound, floatSubKernel, optionsOK, parametersOK, directOK, staticOK, valueOK,
    argOK, callAllowed_empty_fp32, stmtCallsEmpty, callsEmpty, argCallsEmpty, List.takeWhile,
    List.length, List.drop, List.all, List.any, List.attach, List.attachWith, List.pmap,
    List.filterMap, List.flatMap, List.map, List.flatten, List.mapM, assignedNames,
    Bool.and_true, Bool.true_and, Bool.false_or, Bool.or_false, Bool.not_false, Id.run, Pure.pure,
    show sourceIdentifier `X = true from rfl, show sourceIdentifier `Y = true from rfl,
    show sourceIdentifier `Out = true from rfl, show sourceValueName `T.float32 = true from rfl, h1]
  with_unfolding_all rfl

end AcceptedProofs

theorem floatAddBound_fastMath (n : Nat) :
    (floatAddBound n).fastMath = some Bool.false := rfl

theorem floatAddCommutedBound_fastMath (n : Nat) :
    (floatAddCommutedBound n).fastMath = some Bool.false := rfl

theorem floatSubBound_fastMath (n : Nat) :
    (floatSubBound n).fastMath = some Bool.false := rfl

#axiomsClean floatAddKernel_bind
#axiomsClean floatAddCommutedKernel_bind
#axiomsClean floatSubKernel_bind
#axiomsClean floatAddBound_accepted
#axiomsClean floatAddCommutedBound_accepted
#axiomsClean floatSubBound_accepted

#print_trust_assumptions floatAddKernel_bind
#print_trust_assumptions floatAddBound_accepted

end VeriTile.Bench.TileLang.Examples.FloatDTypeAdd
