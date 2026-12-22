import VeriTile.TileLang
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Native TileLang quotations for FlatVectorAdd (#2585, Part A), matching
`bench/tilelang/examples/flat_vector_add/kernels.py` and the Triton specification
under `bench/examples/FlatVectorAdd/`.

Kernels:
1. `flatVectorAddKernel` (`flat_vector_add`): active lanes `i < N` store `x + y`,
   inactive tail lanes `N ≤ i < M` preserve `Out[i]`.
2. `flatVectorAddCommutedKernel` (`flat_vector_add_commuted`): commutes the sum to
   `y + x` on active lanes `i < N`, preserving `Out[i]` on inactive tail lanes `N ≤ i < M`.
3. `flatVectorAddUnmaskedKernel` (`flat_vector_add_unmasked`, negative control): drops
   the `i < N` store guard, overwriting inactive tail cells `N ≤ i < M` with `0.0`.
4. `flatVectorSubKernel` (`flat_vector_sub`, negative control): computes `x - y` on
   active lanes `i < N`.

**Tail-handling contract difference vs Triton (`bench/examples/FlatVectorAdd/FlatVectorAdd.py`):**
In Triton, `tl.load(ptr + offsets, mask=mask)` executes masked vector loads across all
`blockSize` lanes (producing undefined/masked values on inactive tail lanes `i ≥ nElements`),
and `tl.store(outReg + offsets, output, mask=mask)` skips writes on inactive tail lanes
(neither reading nor writing `out[i]`).
In TileLang's admitted scalar/expression subset, tail lanes `N ≤ i < M` are handled by
explicit short-circuiting `T.if_then_else(i < N, ...)` guards:
- `x = T.if_then_else(i < N, X[i], 0.0)` and `y = T.if_then_else(i < N, Y[i], 0.0)` avoid
  out-of-bounds reads on `X`/`Y` when `i ≥ N`, producing the defined fallback `0.0`.
- `Out[i] = T.if_then_else(i < N, x + y, Out[i])` preserves inactive tail lanes `N ≤ i < M`
  by reading and writing back `Out[i]` (requiring readable `.fp32` tail cells in `Out`).

Every kernel disables fast math (`TL_ENABLE_FAST_MATH: False`), satisfies `accepted = true`,
and specializes symbolically via `Program.bind`. -/
namespace VeriTile.Bench.TileLang.Examples.FlatVectorAdd
open VeriTile.TileLang

def flatVectorAddKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def flat_vector_add(X, Y, M, N): {
    X: T.Tensor([N], T.float32);
    Y: T.Tensor([N], T.float32);
    Out = T.empty([M], T.float32);
    with T.Kernel(M, threads=1) as i: {
      x = T.if_then_else(i < N, X[i], 0.0);
      y = T.if_then_else(i < N, Y[i], 0.0);
      Out[i] = T.if_then_else(i < N, x + y, Out[i])
    };
    return Out
  }
}

def flatVectorAddCommutedKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def flat_vector_add_commuted(X, Y, M, N): {
    X: T.Tensor([N], T.float32);
    Y: T.Tensor([N], T.float32);
    Out = T.empty([M], T.float32);
    with T.Kernel(M, threads=1) as i: {
      x = T.if_then_else(i < N, X[i], 0.0);
      y = T.if_then_else(i < N, Y[i], 0.0);
      Out[i] = T.if_then_else(i < N, y + x, Out[i])
    };
    return Out
  }
}

def flatVectorAddUnmaskedKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def flat_vector_add_unmasked(X, Y, M, N): {
    X: T.Tensor([N], T.float32);
    Y: T.Tensor([N], T.float32);
    Out = T.empty([M], T.float32);
    with T.Kernel(M, threads=1) as i: {
      x = T.if_then_else(i < N, X[i], 0.0);
      y = T.if_then_else(i < N, Y[i], 0.0);
      Out[i] = x + y
    };
    return Out
  }
}

def flatVectorSubKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def flat_vector_sub(X, Y, M, N): {
    X: T.Tensor([N], T.float32);
    Y: T.Tensor([N], T.float32);
    Out = T.empty([M], T.float32);
    with T.Kernel(M, threads=1) as i: {
      x = T.if_then_else(i < N, X[i], 0.0);
      y = T.if_then_else(i < N, Y[i], 0.0);
      Out[i] = T.if_then_else(i < N, x - y, Out[i])
    };
    return Out
  }
}

/-! ### Explicit device bodies and bound programs -/

def flatVectorAddBody (n : Nat) : List Statement :=
  let cond : Value := .binary .lt (.ident `i) (.integer n)
  [.assign (.variable `x) (.call `T.if_then_else [.pos cond, .pos (.index `X [.atIndex (.ident `i)]), .pos (.decimal "0.0")]),
   .assign (.variable `y) (.call `T.if_then_else [.pos cond, .pos (.index `Y [.atIndex (.ident `i)]), .pos (.decimal "0.0")]),
   .assign (.index `Out [.atIndex (.ident `i)])
     (.call `T.if_then_else [.pos cond, .pos (.binary .add (.ident `x) (.ident `y)), .pos (.index `Out [.atIndex (.ident `i)])])]

def flatVectorAddCommutedBody (n : Nat) : List Statement :=
  let cond : Value := .binary .lt (.ident `i) (.integer n)
  [.assign (.variable `x) (.call `T.if_then_else [.pos cond, .pos (.index `X [.atIndex (.ident `i)]), .pos (.decimal "0.0")]),
   .assign (.variable `y) (.call `T.if_then_else [.pos cond, .pos (.index `Y [.atIndex (.ident `i)]), .pos (.decimal "0.0")]),
   .assign (.index `Out [.atIndex (.ident `i)])
     (.call `T.if_then_else [.pos cond, .pos (.binary .add (.ident `y) (.ident `x)), .pos (.index `Out [.atIndex (.ident `i)])])]

def flatVectorAddUnmaskedBody (n : Nat) : List Statement :=
  let cond : Value := .binary .lt (.ident `i) (.integer n)
  [.assign (.variable `x) (.call `T.if_then_else [.pos cond, .pos (.index `X [.atIndex (.ident `i)]), .pos (.decimal "0.0")]),
   .assign (.variable `y) (.call `T.if_then_else [.pos cond, .pos (.index `Y [.atIndex (.ident `i)]), .pos (.decimal "0.0")]),
   .assign (.index `Out [.atIndex (.ident `i)]) (.binary .add (.ident `x) (.ident `y))]

def flatVectorSubBody (n : Nat) : List Statement :=
  let cond : Value := .binary .lt (.ident `i) (.integer n)
  [.assign (.variable `x) (.call `T.if_then_else [.pos cond, .pos (.index `X [.atIndex (.ident `i)]), .pos (.decimal "0.0")]),
   .assign (.variable `y) (.call `T.if_then_else [.pos cond, .pos (.index `Y [.atIndex (.ident `i)]), .pos (.decimal "0.0")]),
   .assign (.index `Out [.atIndex (.ident `i)])
     (.call `T.if_then_else [.pos cond, .pos (.binary .sub (.ident `x) (.ident `y)), .pos (.index `Out [.atIndex (.ident `i)])])]

def flatVectorAddBound (m n : Nat) : Program :=
  { flatVectorAddKernel with
    definition := .direct {
      name := `flat_vector_add
      params := [.required `X, .required `Y]
      body := [
        .annotate `X (.list [.integer n]) (.ident `T.float32),
        .annotate `Y (.list [.integer n]) (.ident `T.float32),
        .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer m]), .pos (.ident `T.float32)]),
        .kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i] (flatVectorAddBody n),
        .ret (.ident `Out)
      ]
    } }

def flatVectorAddCommutedBound (m n : Nat) : Program :=
  { flatVectorAddCommutedKernel with
    definition := .direct {
      name := `flat_vector_add_commuted
      params := [.required `X, .required `Y]
      body := [
        .annotate `X (.list [.integer n]) (.ident `T.float32),
        .annotate `Y (.list [.integer n]) (.ident `T.float32),
        .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer m]), .pos (.ident `T.float32)]),
        .kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i] (flatVectorAddCommutedBody n),
        .ret (.ident `Out)
      ]
    } }

def flatVectorAddUnmaskedBound (m n : Nat) : Program :=
  { flatVectorAddUnmaskedKernel with
    definition := .direct {
      name := `flat_vector_add_unmasked
      params := [.required `X, .required `Y]
      body := [
        .annotate `X (.list [.integer n]) (.ident `T.float32),
        .annotate `Y (.list [.integer n]) (.ident `T.float32),
        .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer m]), .pos (.ident `T.float32)]),
        .kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i] (flatVectorAddUnmaskedBody n),
        .ret (.ident `Out)
      ]
    } }

def flatVectorSubBound (m n : Nat) : Program :=
  { flatVectorSubKernel with
    definition := .direct {
      name := `flat_vector_sub
      params := [.required `X, .required `Y]
      body := [
        .annotate `X (.list [.integer n]) (.ident `T.float32),
        .annotate `Y (.list [.integer n]) (.ident `T.float32),
        .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer m]), .pos (.ident `T.float32)]),
        .kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i] (flatVectorSubBody n),
        .ret (.ident `Out)
      ]
    } }

/-! ### Structural `Program.bind`, admission, and fast-math theorems -/

theorem flatVectorAddKernel_bind (m n : Nat) :
    flatVectorAddKernel.bind [(`M, .integer m), (`N, .integer n)] =
      .ok (flatVectorAddBound m n) := rfl

theorem flatVectorAddCommutedKernel_bind (m n : Nat) :
    flatVectorAddCommutedKernel.bind [(`M, .integer m), (`N, .integer n)] =
      .ok (flatVectorAddCommutedBound m n) := rfl

theorem flatVectorAddUnmaskedKernel_bind (m n : Nat) :
    flatVectorAddUnmaskedKernel.bind [(`M, .integer m), (`N, .integer n)] =
      .ok (flatVectorAddUnmaskedBound m n) := rfl

theorem flatVectorSubKernel_bind (m n : Nat) :
    flatVectorSubKernel.bind [(`M, .integer m), (`N, .integer n)] =
      .ok (flatVectorSubBound m n) := rfl

#guard flatVectorAddKernel.accepted
#guard flatVectorAddCommutedKernel.accepted
#guard flatVectorAddUnmaskedKernel.accepted
#guard flatVectorSubKernel.accepted

#guard flatVectorAddKernel.fastMath == some false
#guard flatVectorAddCommutedKernel.fastMath == some false
#guard flatVectorAddUnmaskedKernel.fastMath == some false
#guard flatVectorSubKernel.fastMath == some false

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

private theorem callAllowed_ite3 (a b c : Value) :
    callAllowed .tileLang Context.expression [] `T.if_then_else [.pos a, .pos b, .pos c] = true := rfl

private theorem valueOK_cond_lt (n : Nat) :
    valueOK .tileLang Context.expression [] (.binary .lt (.ident `i) (.integer n)) = true := by
  simp [valueOK]; decide

private theorem tma_direct_of_no_copy (p : Program) (f : Procedure)
    (hm : p.mode = .tileLang) (hd : p.definition = .direct f)
    (hno : f.body.any hasCopy = false) :
    p.tmaSourcesAccepted = true := by
  unfold Program.tmaSourcesAccepted
  rw [hm, hd]
  simp [checkProcedure, hno]

theorem flatVectorAddBound_accepted (m n : Nat) :
    (flatVectorAddBound m n).accepted = Bool.true := by
  have htma : (flatVectorAddBound m n).tmaSourcesAccepted = true := by
    apply tma_direct_of_no_copy _ _ rfl rfl; simp [flatVectorAddBody, hasCopy]
  have hnc : (flatVectorAddBound m n).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have h1 : launchOK .tileLang []
      (.kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i] (flatVectorAddBody n)) = true := by
    simp only [flatVectorAddBody, launchOK, statementOK, topAllocationOK, placeOK, valueOK, argOK,
      callAllowed_ite3, valueOK_cond_lt, List.length, List.all, List.attach,
      List.attachWith, List.pmap, Bool.and_true, Bool.true_and]
    with_unfolding_all rfl
  have hno : stmtCallsEmpty
      (.kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i] (flatVectorAddBody n)) = false := by
    simp [flatVectorAddBody, stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty]
  have hasg : assignedNames
      (.kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i] (flatVectorAddBody n)) =
      [`i, `x, `y] := by
    simp [flatVectorAddBody, assignedNames]
  unfold Program.accepted
  rw [htma, hnc]
  simp only [flatVectorAddBound, flatVectorAddKernel, optionsOK, parametersOK, directOK, staticOK,
    valueOK, argOK, callAllowed_empty_fp32, h1, hno, hasg, stmtCallsEmpty, callsEmpty,
    argCallsEmpty, List.takeWhile, List.length, List.drop, List.all, List.any, List.attach,
    List.attachWith, List.pmap, List.filterMap, List.flatMap, List.map, List.flatten, List.mapM,
    assignedNames, Bool.and_true, Bool.true_and, Bool.or_false, Bool.not_false,
    Id.run, Pure.pure, show sourceIdentifier `X = true from rfl,
    show sourceIdentifier `Y = true from rfl, show sourceIdentifier `Out = true from rfl,
    show sourceValueName `T.float32 = true from rfl]
  with_unfolding_all rfl

theorem flatVectorAddCommutedBound_accepted (m n : Nat) :
    (flatVectorAddCommutedBound m n).accepted = Bool.true := by
  have htma : (flatVectorAddCommutedBound m n).tmaSourcesAccepted = true := by
    apply tma_direct_of_no_copy _ _ rfl rfl; simp [flatVectorAddCommutedBody, hasCopy]
  have hnc : (flatVectorAddCommutedBound m n).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have h1 : launchOK .tileLang []
      (.kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i] (flatVectorAddCommutedBody n)) = true := by
    simp only [flatVectorAddCommutedBody, launchOK, statementOK, topAllocationOK, placeOK, valueOK, argOK,
      callAllowed_ite3, valueOK_cond_lt, List.length, List.all, List.attach,
      List.attachWith, List.pmap, Bool.and_true, Bool.true_and]
    with_unfolding_all rfl
  have hno : stmtCallsEmpty
      (.kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i] (flatVectorAddCommutedBody n)) = false := by
    simp [flatVectorAddCommutedBody, stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty]
  have hasg : assignedNames
      (.kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i] (flatVectorAddCommutedBody n)) =
      [`i, `x, `y] := by
    simp [flatVectorAddCommutedBody, assignedNames]
  unfold Program.accepted
  rw [htma, hnc]
  simp only [flatVectorAddCommutedBound, flatVectorAddCommutedKernel, optionsOK, parametersOK, directOK, staticOK,
    valueOK, argOK, callAllowed_empty_fp32, h1, hno, hasg, stmtCallsEmpty, callsEmpty,
    argCallsEmpty, List.takeWhile, List.length, List.drop, List.all, List.any, List.attach,
    List.attachWith, List.pmap, List.filterMap, List.flatMap, List.map, List.flatten, List.mapM,
    assignedNames, Bool.and_true, Bool.true_and, Bool.or_false, Bool.not_false,
    Id.run, Pure.pure, show sourceIdentifier `X = true from rfl,
    show sourceIdentifier `Y = true from rfl, show sourceIdentifier `Out = true from rfl,
    show sourceValueName `T.float32 = true from rfl]
  with_unfolding_all rfl

theorem flatVectorAddUnmaskedBound_accepted (m n : Nat) :
    (flatVectorAddUnmaskedBound m n).accepted = Bool.true := by
  have htma : (flatVectorAddUnmaskedBound m n).tmaSourcesAccepted = true := by
    apply tma_direct_of_no_copy _ _ rfl rfl; simp [flatVectorAddUnmaskedBody, hasCopy]
  have hnc : (flatVectorAddUnmaskedBound m n).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have h1 : launchOK .tileLang []
      (.kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i] (flatVectorAddUnmaskedBody n)) = true := by
    simp only [flatVectorAddUnmaskedBody, launchOK, statementOK, topAllocationOK, placeOK, valueOK, argOK,
      callAllowed_ite3, valueOK_cond_lt, List.length, List.all, List.attach,
      List.attachWith, List.pmap, Bool.and_true, Bool.true_and]
    with_unfolding_all rfl
  have hno : stmtCallsEmpty
      (.kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i] (flatVectorAddUnmaskedBody n)) = false := by
    simp [flatVectorAddUnmaskedBody, stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty]
  have hasg : assignedNames
      (.kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i] (flatVectorAddUnmaskedBody n)) =
      [`i, `x, `y] := by
    simp [flatVectorAddUnmaskedBody, assignedNames]
  unfold Program.accepted
  rw [htma, hnc]
  simp only [flatVectorAddUnmaskedBound, flatVectorAddUnmaskedKernel, optionsOK, parametersOK, directOK, staticOK,
    valueOK, argOK, callAllowed_empty_fp32, h1, hno, hasg, stmtCallsEmpty, callsEmpty,
    argCallsEmpty, List.takeWhile, List.length, List.drop, List.all, List.any, List.attach,
    List.attachWith, List.pmap, List.filterMap, List.flatMap, List.map, List.flatten, List.mapM,
    assignedNames, Bool.and_true, Bool.true_and, Bool.or_false, Bool.not_false,
    Id.run, Pure.pure, show sourceIdentifier `X = true from rfl,
    show sourceIdentifier `Y = true from rfl, show sourceIdentifier `Out = true from rfl,
    show sourceValueName `T.float32 = true from rfl]
  with_unfolding_all rfl

theorem flatVectorSubBound_accepted (m n : Nat) :
    (flatVectorSubBound m n).accepted = Bool.true := by
  have htma : (flatVectorSubBound m n).tmaSourcesAccepted = true := by
    apply tma_direct_of_no_copy _ _ rfl rfl; simp [flatVectorSubBody, hasCopy]
  have hnc : (flatVectorSubBound m n).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have h1 : launchOK .tileLang []
      (.kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i] (flatVectorSubBody n)) = true := by
    simp only [flatVectorSubBody, launchOK, statementOK, topAllocationOK, placeOK, valueOK, argOK,
      callAllowed_ite3, valueOK_cond_lt, List.length, List.all, List.attach,
      List.attachWith, List.pmap, Bool.and_true, Bool.true_and]
    with_unfolding_all rfl
  have hno : stmtCallsEmpty
      (.kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i] (flatVectorSubBody n)) = false := by
    simp [flatVectorSubBody, stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty]
  have hasg : assignedNames
      (.kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i] (flatVectorSubBody n)) =
      [`i, `x, `y] := by
    simp [flatVectorSubBody, assignedNames]
  unfold Program.accepted
  rw [htma, hnc]
  simp only [flatVectorSubBound, flatVectorSubKernel, optionsOK, parametersOK, directOK, staticOK,
    valueOK, argOK, callAllowed_empty_fp32, h1, hno, hasg, stmtCallsEmpty, callsEmpty,
    argCallsEmpty, List.takeWhile, List.length, List.drop, List.all, List.any, List.attach,
    List.attachWith, List.pmap, List.filterMap, List.flatMap, List.map, List.flatten, List.mapM,
    assignedNames, Bool.and_true, Bool.true_and, Bool.or_false, Bool.not_false,
    Id.run, Pure.pure, show sourceIdentifier `X = true from rfl,
    show sourceIdentifier `Y = true from rfl, show sourceIdentifier `Out = true from rfl,
    show sourceValueName `T.float32 = true from rfl]
  with_unfolding_all rfl

end AcceptedProofs

theorem flatVectorAddBound_fastMath (m n : Nat) :
    (flatVectorAddBound m n).fastMath = some Bool.false := rfl

theorem flatVectorAddCommutedBound_fastMath (m n : Nat) :
    (flatVectorAddCommutedBound m n).fastMath = some Bool.false := rfl

theorem flatVectorAddUnmaskedBound_fastMath (m n : Nat) :
    (flatVectorAddUnmaskedBound m n).fastMath = some Bool.false := rfl

theorem flatVectorSubBound_fastMath (m n : Nat) :
    (flatVectorSubBound m n).fastMath = some Bool.false := rfl

#axiomsClean flatVectorAddKernel_bind
#axiomsClean flatVectorAddCommutedKernel_bind
#axiomsClean flatVectorAddUnmaskedKernel_bind
#axiomsClean flatVectorSubKernel_bind
#axiomsClean flatVectorAddBound_accepted
#axiomsClean flatVectorAddCommutedBound_accepted
#axiomsClean flatVectorAddUnmaskedBound_accepted
#axiomsClean flatVectorSubBound_accepted

#print_trust_assumptions flatVectorAddKernel_bind
#print_trust_assumptions flatVectorAddBound_accepted

end VeriTile.Bench.TileLang.Examples.FlatVectorAdd
