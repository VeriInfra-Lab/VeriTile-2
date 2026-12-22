import VeriTile.TileLang
import VeriTile.TileLang.DSL.Params
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Verbatim TileLang kernel quotations and symbolic `Program.bind` / admission /
allocation / tile-op theorems for List 71 (#2585): `FloatDTypeSoftmax`.

Every `@tilelang.jit` quotation matches `bench/tilelang/examples/float_dtype_softmax/kernels.py`
AST-for-AST (verified by `check_correspondence.py --self-test` and `--typed`).

**Dtype contract boundary:** Triton's `bench/examples/FloatDTypeSoftmax/FloatDTypeSoftmax.py`
widens FP32 inputs to `tl.float64` internally and narrows output back to `tl.float32`.
In TileLang (`VeriTile/TileLang/DSL/Accepted.lean`), `T.float64` is outside the admitted
6-dtype TileLang DSL subset (`float16`, `float32`, `bfloat16`, `int32`, `int64`, `bool`).
These TileLang kernels therefore use `T.float32` input, working, and output storage, with
`Consts[0] = log₂(e) = 1 / Real.log 2` for exact `T.exp2`. Real semantics (`Spec.Real` /
`CrossFrontendEquiv` at `RoundingModel.triv`) match identically over `ℝ`, while FP64-vs-FP32
rounding behavior stays explicitly outside the real-semantics claim. -/
namespace VeriTile.Bench.TileLang.Examples.FloatDTypeSoftmax
open Lean VeriTile.TileLang

/-! ### 1. Verbatim `tilelang { ... }` quotations -/

def stableSoftmaxKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def stable_softmax_fp32(X, Consts, M, B): {
    X: T.Tensor([M, B], T.float32);
    Consts: T.Tensor([1], T.float32);
    Out = T.empty([M, B], T.float32);
    with T.Kernel(M, threads=128) as row: {
      x_frag = T.alloc_fragment([B], T.float32);
      e_frag = T.alloc_fragment([B], T.float32);
      peak = T.alloc_fragment([1], T.float32);
      total = T.alloc_fragment([1], T.float32);
      T.copy(X[row, 0:B], x_frag);
      T.reduce_max(x_frag, peak, dim=0, clear=True);
      for j in T.Parallel(B): {
        e_frag[j] = T.exp2((x_frag[j] - peak[0]) * Consts[0])
      };
      T.reduce_sum(e_frag, total, dim=0, clear=True);
      for j in T.Parallel(B): {
        Out[row, j] = e_frag[j] / total[0]
      }
    };
    return Out
  }
}

def reciprocalSoftmaxKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def reciprocal_softmax_fp32(X, Consts, M, B): {
    X: T.Tensor([M, B], T.float32);
    Consts: T.Tensor([1], T.float32);
    Out = T.empty([M, B], T.float32);
    with T.Kernel(M, threads=128) as row: {
      x_frag = T.alloc_fragment([B], T.float32);
      e_frag = T.alloc_fragment([B], T.float32);
      peak = T.alloc_fragment([1], T.float32);
      total = T.alloc_fragment([1], T.float32);
      T.copy(X[row, 0:B], x_frag);
      T.reduce_max(x_frag, peak, dim=0, clear=True);
      for j in T.Parallel(B): {
        e_frag[j] = T.exp2((x_frag[j] - peak[0]) * Consts[0])
      };
      T.reduce_sum(e_frag, total, dim=0, clear=True);
      inv_s = 1.0 / total[0];
      for j in T.Parallel(B): {
        Out[row, j] = e_frag[j] * inv_s
      }
    };
    return Out
  }
}

/-- Negative control: omits `T.reduce_sum` and denominator normalization, storing
unnormalized shifted exponentials `exp(x_j - max x)`. -/
def unnormalizedSoftmaxKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def unnormalized_softmax_fp32(X, Consts, M, B): {
    X: T.Tensor([M, B], T.float32);
    Consts: T.Tensor([1], T.float32);
    Out = T.empty([M, B], T.float32);
    with T.Kernel(M, threads=128) as row: {
      x_frag = T.alloc_fragment([B], T.float32);
      e_frag = T.alloc_fragment([B], T.float32);
      peak = T.alloc_fragment([1], T.float32);
      T.copy(X[row, 0:B], x_frag);
      T.reduce_max(x_frag, peak, dim=0, clear=True);
      for j in T.Parallel(B): {
        e_frag[j] = T.exp2((x_frag[j] - peak[0]) * Consts[0])
      };
      for j in T.Parallel(B): {
        Out[row, j] = e_frag[j]
      }
    };
    return Out
  }
}

/-- Fast-math negative control: `TL_ENABLE_FAST_MATH: True` is rejected by the exact-math gate. -/
def stableSoftmaxFastMathKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True}) def stable_softmax_fp32_fast_math(X, Consts, M, B): {
    X: T.Tensor([M, B], T.float32);
    Consts: T.Tensor([1], T.float32);
    Out = T.empty([M, B], T.float32);
    with T.Kernel(M, threads=128) as row: {
      x_frag = T.alloc_fragment([B], T.float32);
      e_frag = T.alloc_fragment([B], T.float32);
      peak = T.alloc_fragment([1], T.float32);
      total = T.alloc_fragment([1], T.float32);
      T.copy(X[row, 0:B], x_frag);
      T.reduce_max(x_frag, peak, dim=0, clear=True);
      for j in T.Parallel(B): {
        e_frag[j] = T.exp2((x_frag[j] - peak[0]) * Consts[0])
      };
      T.reduce_sum(e_frag, total, dim=0, clear=True);
      for j in T.Parallel(B): {
        Out[row, j] = e_frag[j] / total[0]
      }
    };
    return Out
  }
}

/-! ### 2. Admission and fast-math guards -/

#guard stableSoftmaxKernel.accepted == true
#guard reciprocalSoftmaxKernel.accepted == true
#guard unnormalizedSoftmaxKernel.accepted == true
#guard stableSoftmaxFastMathKernel.accepted == true

#guard stableSoftmaxKernel.fastMath == some false
#guard reciprocalSoftmaxKernel.fastMath == some false
#guard unnormalizedSoftmaxKernel.fastMath == some false
#guard stableSoftmaxFastMathKernel.fastMath == some true

theorem stableSoftmaxKernel_accepted : stableSoftmaxKernel.accepted = true := by decide +kernel
theorem reciprocalSoftmaxKernel_accepted : reciprocalSoftmaxKernel.accepted = true := by decide +kernel
theorem unnormalizedSoftmaxKernel_accepted : unnormalizedSoftmaxKernel.accepted = true := by decide +kernel

theorem stableSoftmaxKernel_fastMath : stableSoftmaxKernel.fastMath = some false := rfl
theorem reciprocalSoftmaxKernel_fastMath : reciprocalSoftmaxKernel.fastMath = some false := rfl
theorem unnormalizedSoftmaxKernel_fastMath : unnormalizedSoftmaxKernel.fastMath = some false := rfl
theorem stableSoftmaxFastMathKernel_fastMath : stableSoftmaxFastMathKernel.fastMath = some true := rfl

/-! ### 3. Symbolic specialization (`Program.bind`) -/

def mkSoftmaxProgram (name : Name) (M B : Nat) (body : List Statement)
    (fastMath : Bool := false) : Program :=
  { mode := .tileLang,
    layouts := [],
    jit := some [.flag (.symbol `tilelang.PassConfigKey.TL_ENABLE_FAST_MATH) fastMath],
    definition := .direct {
      name := name,
      params := [.required `X, .required `Consts],
      body := [
        .annotate `X (.list [.integer M, .integer B]) (.ident `T.float32),
        .annotate `Consts (.list [.integer 1]) (.ident `T.float32),
        .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer M, .integer B]), .pos (.ident `T.float32)]),
        .kernel [.pos (.integer M), .keyword `threads (.integer 128)] [`row] body,
        .ret (.ident `Out)
      ] } }

def stableSoftmaxBody (B : Nat) : List Statement :=
  [ .assign (.variable `x_frag) (.call `T.alloc_fragment [.pos (.list [.integer B]), .pos (.ident `T.float32)]),
    .assign (.variable `e_frag) (.call `T.alloc_fragment [.pos (.list [.integer B]), .pos (.ident `T.float32)]),
    .assign (.variable `peak) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
    .assign (.variable `total) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
    .invoke `T.copy [.pos (.index `X [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer B))]),
      .pos (.ident `x_frag)],
    .invoke `T.reduce_max [.pos (.ident `x_frag), .pos (.ident `peak),
      .keyword `dim (.integer 0), .keyword `clear (.boolean true)],
    .loop [`j] `T.Parallel [.pos (.integer B)] [
      .assign (.index `e_frag [.atIndex (.ident `j)])
        (.call `T.exp2 [.pos (.binary .mul
          (.binary .sub (.index `x_frag [.atIndex (.ident `j)]) (.index `peak [.atIndex (.integer 0)]))
          (.index `Consts [.atIndex (.integer 0)]))])
    ],
    .invoke `T.reduce_sum [.pos (.ident `e_frag), .pos (.ident `total),
      .keyword `dim (.integer 0), .keyword `clear (.boolean true)],
    .loop [`j] `T.Parallel [.pos (.integer B)] [
      .assign (.index `Out [.atIndex (.ident `row), .atIndex (.ident `j)])
        (.binary .div (.index `e_frag [.atIndex (.ident `j)]) (.index `total [.atIndex (.integer 0)]))
    ] ]

def reciprocalSoftmaxBody (B : Nat) : List Statement :=
  [ .assign (.variable `x_frag) (.call `T.alloc_fragment [.pos (.list [.integer B]), .pos (.ident `T.float32)]),
    .assign (.variable `e_frag) (.call `T.alloc_fragment [.pos (.list [.integer B]), .pos (.ident `T.float32)]),
    .assign (.variable `peak) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
    .assign (.variable `total) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
    .invoke `T.copy [.pos (.index `X [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer B))]),
      .pos (.ident `x_frag)],
    .invoke `T.reduce_max [.pos (.ident `x_frag), .pos (.ident `peak),
      .keyword `dim (.integer 0), .keyword `clear (.boolean true)],
    .loop [`j] `T.Parallel [.pos (.integer B)] [
      .assign (.index `e_frag [.atIndex (.ident `j)])
        (.call `T.exp2 [.pos (.binary .mul
          (.binary .sub (.index `x_frag [.atIndex (.ident `j)]) (.index `peak [.atIndex (.integer 0)]))
          (.index `Consts [.atIndex (.integer 0)]))])
    ],
    .invoke `T.reduce_sum [.pos (.ident `e_frag), .pos (.ident `total),
      .keyword `dim (.integer 0), .keyword `clear (.boolean true)],
    .assign (.variable `inv_s) (.binary .div (.decimal "1.0") (.index `total [.atIndex (.integer 0)])),
    .loop [`j] `T.Parallel [.pos (.integer B)] [
      .assign (.index `Out [.atIndex (.ident `row), .atIndex (.ident `j)])
        (.binary .mul (.index `e_frag [.atIndex (.ident `j)]) (.ident `inv_s))
    ] ]

def unnormalizedSoftmaxBody (B : Nat) : List Statement :=
  [ .assign (.variable `x_frag) (.call `T.alloc_fragment [.pos (.list [.integer B]), .pos (.ident `T.float32)]),
    .assign (.variable `e_frag) (.call `T.alloc_fragment [.pos (.list [.integer B]), .pos (.ident `T.float32)]),
    .assign (.variable `peak) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
    .invoke `T.copy [.pos (.index `X [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer B))]),
      .pos (.ident `x_frag)],
    .invoke `T.reduce_max [.pos (.ident `x_frag), .pos (.ident `peak),
      .keyword `dim (.integer 0), .keyword `clear (.boolean true)],
    .loop [`j] `T.Parallel [.pos (.integer B)] [
      .assign (.index `e_frag [.atIndex (.ident `j)])
        (.call `T.exp2 [.pos (.binary .mul
          (.binary .sub (.index `x_frag [.atIndex (.ident `j)]) (.index `peak [.atIndex (.integer 0)]))
          (.index `Consts [.atIndex (.integer 0)]))])
    ],
    .loop [`j] `T.Parallel [.pos (.integer B)] [
      .assign (.index `Out [.atIndex (.ident `row), .atIndex (.ident `j)])
        (.index `e_frag [.atIndex (.ident `j)])
    ] ]

def stableSoftmaxBound (M B : Nat) : Program :=
  mkSoftmaxProgram `stable_softmax_fp32 M B (stableSoftmaxBody B)

def reciprocalSoftmaxBound (M B : Nat) : Program :=
  mkSoftmaxProgram `reciprocal_softmax_fp32 M B (reciprocalSoftmaxBody B)

def unnormalizedSoftmaxBound (M B : Nat) : Program :=
  mkSoftmaxProgram `unnormalized_softmax_fp32 M B (unnormalizedSoftmaxBody B)

def stableSoftmaxFastMathBound (M B : Nat) : Program :=
  mkSoftmaxProgram `stable_softmax_fp32_fast_math M B (stableSoftmaxBody B) true

theorem stableSoftmaxKernel_bind (M B : Nat) :
    stableSoftmaxKernel.bind [(`M, .integer M), (`B, .integer B)] = .ok (stableSoftmaxBound M B) := rfl

theorem reciprocalSoftmaxKernel_bind (M B : Nat) :
    reciprocalSoftmaxKernel.bind [(`M, .integer M), (`B, .integer B)] = .ok (reciprocalSoftmaxBound M B) := rfl

theorem unnormalizedSoftmaxKernel_bind (M B : Nat) :
    unnormalizedSoftmaxKernel.bind [(`M, .integer M), (`B, .integer B)] = .ok (unnormalizedSoftmaxBound M B) := rfl

theorem stableSoftmaxFastMathKernel_bind (M B : Nat) :
    stableSoftmaxFastMathKernel.bind [(`M, .integer M), (`B, .integer B)] =
      .ok (stableSoftmaxFastMathBound M B) := rfl

section AcceptedProofs
open private Context Context.prelude Context.expression Context.statement Context.iterator
    callAllowed fits directOK launchOK staticOK statementOK topAllocationOK placeOK valueOK
    argOK indexOK stmtCallsEmpty callsEmpty argCallsEmpty indexCallsEmpty optionsOK parametersOK
    from VeriTile.TileLang.DSL.Accepted
open private checkProcedure hasCopy from VeriTile.TileLang.DSL.Transfer

private theorem callAllowed_empty_fp32 (m b : Nat) :
    callAllowed .tileLang Context.prelude [] `T.empty
      [.pos (.list [.integer m, .integer b]), .pos (.ident `T.float32)] = true := rfl

private theorem callAllowed_allocFrag_fp32 (b : Nat) :
    callAllowed .tileLang Context.expression [] `T.alloc_fragment
      [.pos (.list [.integer b]), .pos (.ident `T.float32)] = true := rfl

private theorem callAllowed_copy_slice (b : Nat) :
    callAllowed .tileLang Context.statement [] `T.copy
      [.pos (.index `X [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer b))]),
       .pos (.ident `x_frag)] = true := rfl

private theorem callAllowed_par (b : Nat) :
    callAllowed .tileLang Context.iterator [] `T.Parallel [.pos (.integer b)] = true := rfl

private theorem loopBinders_par (b : Nat) :
    loopBinders `T.Parallel [.pos (.integer b)] = 1 := rfl

private theorem tma_direct_of_no_copy (p : Program) (f : Procedure)
    (hm : p.mode = .tileLang) (hd : p.definition = .direct f)
    (hno : f.body.any hasCopy = false) :
    p.tmaSourcesAccepted = true := by
  unfold Program.tmaSourcesAccepted
  rw [hm, hd]
  simp [checkProcedure, hno]

private theorem mkSoftmaxProgram_accepted (name : Name) (hname : sourceIdentifier name = true)
    (m b : Nat) (body : List Statement) (fm : Bool)
    (htma_b : body.any hasCopy = false)
    (hlaunch : launchOK .tileLang [] (.kernel [.pos (.integer m), .keyword `threads (.integer 128)] [`row] body) = true)
    (hempty : stmtCallsEmpty (.kernel [.pos (.integer m), .keyword `threads (.integer 128)] [`row] body) = false)
    (hcount : List.count `Out (assignedNames (.kernel [.pos (.integer m), .keyword `threads (.integer 128)] [`row] body)) = 0) :
    (mkSoftmaxProgram name m b body fm).accepted = true := by
  have htma : (mkSoftmaxProgram name m b body fm).tmaSourcesAccepted = true := by
    apply tma_direct_of_no_copy _ _ rfl rfl
    simp [hasCopy, htma_b]
  have hnc : (mkSoftmaxProgram name m b body fm).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  unfold Program.accepted
  rw [htma, hnc]
  simp only [mkSoftmaxProgram, optionsOK, parametersOK, directOK, staticOK, valueOK, argOK,
    callAllowed_empty_fp32, hlaunch, hempty, stmtCallsEmpty, callsEmpty, argCallsEmpty,
    List.takeWhile, List.length, List.drop, List.all, List.any, List.attach, List.attachWith,
    List.pmap, List.filterMap, List.flatMap, List.map, List.flatten, List.mapM,
    List.append_eq, List.count_append, hcount,
    Bool.and_true, Bool.true_and, Bool.or_false, Bool.not_false, Id.run, Pure.pure,
    hname, show sourceIdentifier `X = true from rfl, show sourceIdentifier `Consts = true from rfl,
    show sourceIdentifier `Out = true from rfl, show sourceValueName `T.float32 = true from rfl]
  simp only [assignedNames, List.count_cons, List.count_nil]
  cases fm <;> with_unfolding_all rfl

private theorem launchOK_of_body (m : Nat) (body : List Statement)
    (hne : body ≠ [])
    (hb : body.all (fun s => topAllocationOK .tileLang [] s || statementOK .tileLang [] true s) = true) :
    launchOK .tileLang [] (.kernel [.pos (.integer m), .keyword `threads (.integer 128)] [`row] body) = true := by
  have hrow : sourceIdentifier `row = true := rfl
  have hfit : fits [.pos (.integer m), .keyword `threads (.integer 128)] 1 [`threads] = true := rfl
  have hne' : (!body.isEmpty) = true := by cases body with | nil => exact absurd rfl hne | cons _ _ => rfl
  simp only [launchOK, valueOK, argOK, List.length, List.all, Bool.and_true, hrow, hfit, Bool.or_true]
  rw [hne', hb]
  decide

theorem stableSoftmaxBound_accepted (M B : Nat) : (stableSoftmaxBound M B).accepted = true := by
  apply mkSoftmaxProgram_accepted `stable_softmax_fp32 (by decide) M B (stableSoftmaxBody B) false
  · simp [stableSoftmaxBody, hasCopy]
  · apply launchOK_of_body M _ (by simp [stableSoftmaxBody])
    simp only [stableSoftmaxBody, statementOK, topAllocationOK, placeOK, valueOK, argOK, indexOK,
      callAllowed_allocFrag_fp32, callAllowed_copy_slice, callAllowed_par, loopBinders_par,
      List.length, List.all, List.attach, List.attachWith, List.pmap,
      Bool.and_true, Bool.true_and, Bool.false_or]
    with_unfolding_all rfl
  · simp [stableSoftmaxBody, stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty]
  · simp [stableSoftmaxBody, assignedNames]

theorem reciprocalSoftmaxBound_accepted (M B : Nat) : (reciprocalSoftmaxBound M B).accepted = true := by
  apply mkSoftmaxProgram_accepted `reciprocal_softmax_fp32 (by decide) M B (reciprocalSoftmaxBody B) false
  · simp [reciprocalSoftmaxBody, hasCopy]
  · apply launchOK_of_body M _ (by simp [reciprocalSoftmaxBody])
    simp only [reciprocalSoftmaxBody, statementOK, topAllocationOK, placeOK, valueOK, argOK, indexOK,
      callAllowed_allocFrag_fp32, callAllowed_copy_slice, callAllowed_par, loopBinders_par,
      List.length, List.all, List.attach, List.attachWith, List.pmap,
      Bool.and_true, Bool.true_and, Bool.false_or]
    with_unfolding_all rfl
  · simp [reciprocalSoftmaxBody, stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty]
  · simp [reciprocalSoftmaxBody, assignedNames]

theorem unnormalizedSoftmaxBound_accepted (M B : Nat) : (unnormalizedSoftmaxBound M B).accepted = true := by
  apply mkSoftmaxProgram_accepted `unnormalized_softmax_fp32 (by decide) M B (unnormalizedSoftmaxBody B) false
  · simp [unnormalizedSoftmaxBody, hasCopy]
  · apply launchOK_of_body M _ (by simp [unnormalizedSoftmaxBody])
    simp only [unnormalizedSoftmaxBody, statementOK, topAllocationOK, placeOK, valueOK, argOK, indexOK,
      callAllowed_allocFrag_fp32, callAllowed_copy_slice, callAllowed_par, loopBinders_par,
      List.length, List.all, List.attach, List.attachWith, List.pmap,
      Bool.and_true, Bool.true_and, Bool.false_or]
    with_unfolding_all rfl
  · simp [unnormalizedSoftmaxBody, stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty]
  · simp [unnormalizedSoftmaxBody, assignedNames]

end AcceptedProofs

theorem stableSoftmaxBound_allocations (M B : Nat) :
    (stableSoftmaxBound M B).allocations = .ok [
      ⟨`x_frag, .fragment (.list [.integer B]) (.ident `T.float32)⟩,
      ⟨`e_frag, .fragment (.list [.integer B]) (.ident `T.float32)⟩,
      ⟨`peak, .fragment (.list [.integer 1]) (.ident `T.float32)⟩,
      ⟨`total, .fragment (.list [.integer 1]) (.ident `T.float32)⟩
    ] := rfl

theorem reciprocalSoftmaxBound_allocations (M B : Nat) :
    (reciprocalSoftmaxBound M B).allocations = .ok [
      ⟨`x_frag, .fragment (.list [.integer B]) (.ident `T.float32)⟩,
      ⟨`e_frag, .fragment (.list [.integer B]) (.ident `T.float32)⟩,
      ⟨`peak, .fragment (.list [.integer 1]) (.ident `T.float32)⟩,
      ⟨`total, .fragment (.list [.integer 1]) (.ident `T.float32)⟩
    ] := rfl

theorem unnormalizedSoftmaxBound_allocations (M B : Nat) :
    (unnormalizedSoftmaxBound M B).allocations = .ok [
      ⟨`x_frag, .fragment (.list [.integer B]) (.ident `T.float32)⟩,
      ⟨`e_frag, .fragment (.list [.integer B]) (.ident `T.float32)⟩,
      ⟨`peak, .fragment (.list [.integer 1]) (.ident `T.float32)⟩
    ] := rfl

#axiomsClean stableSoftmaxKernel_accepted
#axiomsClean reciprocalSoftmaxKernel_accepted
#axiomsClean unnormalizedSoftmaxKernel_accepted
#axiomsClean stableSoftmaxKernel_bind
#axiomsClean reciprocalSoftmaxKernel_bind
#axiomsClean unnormalizedSoftmaxKernel_bind

end VeriTile.Bench.TileLang.Examples.FloatDTypeSoftmax
