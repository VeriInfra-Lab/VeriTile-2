import VeriTile.TileLang
import VeriTile.TileLang.DSL.Params
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Verbatim TileLang kernel quotations and symbolic `Program.bind` / admission /
allocation theorems for List 71 (#2585): `FusedLayerNorm`.

Every `@tilelang.jit` quotation matches `bench/tilelang/examples/fused_layernorm/kernels.py`
AST-for-AST (verified by `check_correspondence.py --self-test` and `--typed`).

Mirrors `bench/examples/FusedLayerNorm/FusedLayerNorm.py` (`twoPassLayerNormKernel` and
`fusedLayerNormKernel`): FP32 inputs `X` (`[M, S]`), `Gamma` (`[N]`), `Beta` (`[N]`),
`Eps` (`[1]`), BF16 output `Y` (`[M, S]`) with arbitrary row stride `S ≥ N`. -/
namespace VeriTile.Bench.TileLang.Examples.FusedLayerNorm
open Lean VeriTile.TileLang

/-! ### 1. Verbatim `tilelang { ... }` quotations -/

def twoPassLayerNormKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def two_pass_layernorm(X, Gamma, Beta, Eps, M, N, S): {
    X: T.Tensor([M, S], T.float32);
    Gamma: T.Tensor([N], T.float32);
    Beta: T.Tensor([N], T.float32);
    Eps: T.Tensor([1], T.float32);
    Y = T.empty([M, S], T.bfloat16);
    with T.Kernel(M, threads=128) as row: {
      x_frag = T.alloc_fragment([N], T.float32);
      sum_x = T.alloc_fragment([1], T.float32);
      diff_sq = T.alloc_fragment([N], T.float32);
      sum_sq = T.alloc_fragment([1], T.float32);
      T.copy(X[row, 0:N], x_frag);
      T.reduce_sum(x_frag, sum_x, dim=0, clear=True);
      mu = sum_x[0] / N;
      for j in T.Parallel(N): {
        d = x_frag[j] - mu;
        diff_sq[j] = d * d
      };
      T.reduce_sum(diff_sq, sum_sq, dim=0, clear=True);
      var = sum_sq[0] / N;
      rstd = 1.0 / ((var + Eps[0]) ** 0.5);
      for j in T.Parallel(N): {
        Y[row, j] = (x_frag[j] - mu) * rstd * Gamma[j] + Beta[j]
      }
    };
    return Y
  }
}

def fusedLayerNormKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def fused_layernorm(X, Gamma, Beta, Eps, M, N, S): {
    X: T.Tensor([M, S], T.float32);
    Gamma: T.Tensor([N], T.float32);
    Beta: T.Tensor([N], T.float32);
    Eps: T.Tensor([1], T.float32);
    Y = T.empty([M, S], T.bfloat16);
    with T.Kernel(M, threads=128) as row: {
      x_frag = T.alloc_fragment([N], T.float32);
      cnt_f = T.alloc_fragment([1], T.float32);
      mean_f = T.alloc_fragment([1], T.float32);
      m2_f = T.alloc_fragment([1], T.float32);
      T.copy(X[row, 0:N], x_frag);
      T.clear(cnt_f);
      T.clear(mean_f);
      T.clear(m2_f);
      for i in T.Serial(N): {
        cnt_f[0] = cnt_f[0] + 1.0;
        delta = x_frag[i] - mean_f[0];
        mean_f[0] = mean_f[0] + delta / cnt_f[0];
        delta2 = x_frag[i] - mean_f[0];
        m2_f[0] = m2_f[0] + delta * delta2
      };
      mu = mean_f[0];
      var = m2_f[0] / cnt_f[0];
      rstd = 1.0 / ((var + Eps[0]) ** 0.5);
      for j in T.Parallel(N): {
        Y[row, j] = (x_frag[j] - mu) * rstd * Gamma[j] + Beta[j]
      }
    };
    return Y
  }
}

/-- Negative control: drops `+ Beta[j]` in the affine output loop. -/
def layerNormNoBetaKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def layernorm_no_beta(X, Gamma, Beta, Eps, M, N, S): {
    X: T.Tensor([M, S], T.float32);
    Gamma: T.Tensor([N], T.float32);
    Beta: T.Tensor([N], T.float32);
    Eps: T.Tensor([1], T.float32);
    Y = T.empty([M, S], T.bfloat16);
    with T.Kernel(M, threads=128) as row: {
      x_frag = T.alloc_fragment([N], T.float32);
      sum_x = T.alloc_fragment([1], T.float32);
      diff_sq = T.alloc_fragment([N], T.float32);
      sum_sq = T.alloc_fragment([1], T.float32);
      T.copy(X[row, 0:N], x_frag);
      T.reduce_sum(x_frag, sum_x, dim=0, clear=True);
      mu = sum_x[0] / N;
      for j in T.Parallel(N): {
        d = x_frag[j] - mu;
        diff_sq[j] = d * d
      };
      T.reduce_sum(diff_sq, sum_sq, dim=0, clear=True);
      var = sum_sq[0] / N;
      rstd = 1.0 / ((var + Eps[0]) ** 0.5);
      for j in T.Parallel(N): {
        Y[row, j] = (x_frag[j] - mu) * rstd * Gamma[j]
      }
    };
    return Y
  }
}

/-- Fast-math negative control: `TL_ENABLE_FAST_MATH: True` is rejected by the exact-math gate. -/
def twoPassFastMathKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True}) def two_pass_layernorm_fast_math(X, Gamma, Beta, Eps, M, N, S): {
    X: T.Tensor([M, S], T.float32);
    Gamma: T.Tensor([N], T.float32);
    Beta: T.Tensor([N], T.float32);
    Eps: T.Tensor([1], T.float32);
    Y = T.empty([M, S], T.bfloat16);
    with T.Kernel(M, threads=128) as row: {
      x_frag = T.alloc_fragment([N], T.float32);
      sum_x = T.alloc_fragment([1], T.float32);
      diff_sq = T.alloc_fragment([N], T.float32);
      sum_sq = T.alloc_fragment([1], T.float32);
      T.copy(X[row, 0:N], x_frag);
      T.reduce_sum(x_frag, sum_x, dim=0, clear=True);
      mu = sum_x[0] / N;
      for j in T.Parallel(N): {
        d = x_frag[j] - mu;
        diff_sq[j] = d * d
      };
      T.reduce_sum(diff_sq, sum_sq, dim=0, clear=True);
      var = sum_sq[0] / N;
      rstd = 1.0 / ((var + Eps[0]) ** 0.5);
      for j in T.Parallel(N): {
        Y[row, j] = (x_frag[j] - mu) * rstd * Gamma[j] + Beta[j]
      }
    };
    return Y
  }
}

/-! ### 2. Admission and fast-math guards -/

#guard twoPassLayerNormKernel.accepted == true
#guard fusedLayerNormKernel.accepted == true
#guard layerNormNoBetaKernel.accepted == true
#guard twoPassFastMathKernel.accepted == true

#guard twoPassLayerNormKernel.fastMath == some false
#guard fusedLayerNormKernel.fastMath == some false
#guard layerNormNoBetaKernel.fastMath == some false
#guard twoPassFastMathKernel.fastMath == some true

theorem twoPassLayerNormKernel_accepted : twoPassLayerNormKernel.accepted = true := by decide +kernel
theorem fusedLayerNormKernel_accepted : fusedLayerNormKernel.accepted = true := by decide +kernel
theorem layerNormNoBetaKernel_accepted : layerNormNoBetaKernel.accepted = true := by decide +kernel

theorem twoPassLayerNormKernel_fastMath : twoPassLayerNormKernel.fastMath = some false := rfl
theorem fusedLayerNormKernel_fastMath : fusedLayerNormKernel.fastMath = some false := rfl
theorem layerNormNoBetaKernel_fastMath : layerNormNoBetaKernel.fastMath = some false := rfl
theorem twoPassFastMathKernel_fastMath : twoPassFastMathKernel.fastMath = some true := rfl

/-! ### 3. Symbolic specialization (`Program.bind`) -/

def mkLayerNormProgram (name : Name) (M N S : Nat) (body : List Statement)
    (fastMath : Bool := false) : Program :=
  { mode := .tileLang,
    layouts := [],
    jit := some [.flag (.symbol `tilelang.PassConfigKey.TL_ENABLE_FAST_MATH) fastMath],
    definition := .direct {
      name := name,
      params := [.required `X, .required `Gamma, .required `Beta, .required `Eps],
      body := [
        .annotate `X (.list [.integer M, .integer S]) (.ident `T.float32),
        .annotate `Gamma (.list [.integer N]) (.ident `T.float32),
        .annotate `Beta (.list [.integer N]) (.ident `T.float32),
        .annotate `Eps (.list [.integer 1]) (.ident `T.float32),
        .assign (.variable `Y) (.call `T.empty [.pos (.list [.integer M, .integer S]), .pos (.ident `T.bfloat16)]),
        .kernel [.pos (.integer M), .keyword `threads (.integer 128)] [`row] body,
        .ret (.ident `Y)
      ] } }

def twoPassLayerNormBody (N : Nat) : List Statement :=
  [ .assign (.variable `x_frag) (.call `T.alloc_fragment [.pos (.list [.integer N]), .pos (.ident `T.float32)]),
    .assign (.variable `sum_x) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
    .assign (.variable `diff_sq) (.call `T.alloc_fragment [.pos (.list [.integer N]), .pos (.ident `T.float32)]),
    .assign (.variable `sum_sq) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
    .invoke `T.copy [.pos (.index `X [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer N))]),
      .pos (.ident `x_frag)],
    .invoke `T.reduce_sum [.pos (.ident `x_frag), .pos (.ident `sum_x),
      .keyword `dim (.integer 0), .keyword `clear (.boolean true)],
    .assign (.variable `mu) (.binary .div (.index `sum_x [.atIndex (.integer 0)]) (.integer N)),
    .loop [`j] `T.Parallel [.pos (.integer N)] [
      .assign (.variable `d) (.binary .sub (.index `x_frag [.atIndex (.ident `j)]) (.ident `mu)),
      .assign (.index `diff_sq [.atIndex (.ident `j)]) (.binary .mul (.ident `d) (.ident `d))
    ],
    .invoke `T.reduce_sum [.pos (.ident `diff_sq), .pos (.ident `sum_sq),
      .keyword `dim (.integer 0), .keyword `clear (.boolean true)],
    .assign (.variable `var) (.binary .div (.index `sum_sq [.atIndex (.integer 0)]) (.integer N)),
    .assign (.variable `rstd) (.binary .div (.decimal "1.0")
      (.binary .pow (.binary .add (.ident `var) (.index `Eps [.atIndex (.integer 0)])) (.decimal "0.5"))),
    .loop [`j] `T.Parallel [.pos (.integer N)] [
      .assign (.index `Y [.atIndex (.ident `row), .atIndex (.ident `j)])
        (.binary .add
          (.binary .mul
            (.binary .mul (.binary .sub (.index `x_frag [.atIndex (.ident `j)]) (.ident `mu)) (.ident `rstd))
            (.index `Gamma [.atIndex (.ident `j)]))
          (.index `Beta [.atIndex (.ident `j)]))
    ] ]

def fusedLayerNormBody (N : Nat) : List Statement :=
  [ .assign (.variable `x_frag) (.call `T.alloc_fragment [.pos (.list [.integer N]), .pos (.ident `T.float32)]),
    .assign (.variable `cnt_f) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
    .assign (.variable `mean_f) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
    .assign (.variable `m2_f) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
    .invoke `T.copy [.pos (.index `X [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer N))]),
      .pos (.ident `x_frag)],
    .invoke `T.clear [.pos (.ident `cnt_f)],
    .invoke `T.clear [.pos (.ident `mean_f)],
    .invoke `T.clear [.pos (.ident `m2_f)],
    .loop [`i] `T.Serial [.pos (.integer N)] [
      .assign (.index `cnt_f [.atIndex (.integer 0)]) (.binary .add (.index `cnt_f [.atIndex (.integer 0)]) (.decimal "1.0")),
      .assign (.variable `delta) (.binary .sub (.index `x_frag [.atIndex (.ident `i)]) (.index `mean_f [.atIndex (.integer 0)])),
      .assign (.index `mean_f [.atIndex (.integer 0)])
        (.binary .add (.index `mean_f [.atIndex (.integer 0)]) (.binary .div (.ident `delta) (.index `cnt_f [.atIndex (.integer 0)]))),
      .assign (.variable `delta2) (.binary .sub (.index `x_frag [.atIndex (.ident `i)]) (.index `mean_f [.atIndex (.integer 0)])),
      .assign (.index `m2_f [.atIndex (.integer 0)])
        (.binary .add (.index `m2_f [.atIndex (.integer 0)]) (.binary .mul (.ident `delta) (.ident `delta2)))
    ],
    .assign (.variable `mu) (.index `mean_f [.atIndex (.integer 0)]),
    .assign (.variable `var) (.binary .div (.index `m2_f [.atIndex (.integer 0)]) (.index `cnt_f [.atIndex (.integer 0)])),
    .assign (.variable `rstd) (.binary .div (.decimal "1.0")
      (.binary .pow (.binary .add (.ident `var) (.index `Eps [.atIndex (.integer 0)])) (.decimal "0.5"))),
    .loop [`j] `T.Parallel [.pos (.integer N)] [
      .assign (.index `Y [.atIndex (.ident `row), .atIndex (.ident `j)])
        (.binary .add
          (.binary .mul
            (.binary .mul (.binary .sub (.index `x_frag [.atIndex (.ident `j)]) (.ident `mu)) (.ident `rstd))
            (.index `Gamma [.atIndex (.ident `j)]))
          (.index `Beta [.atIndex (.ident `j)]))
    ] ]

def layerNormNoBetaBody (N : Nat) : List Statement :=
  [ .assign (.variable `x_frag) (.call `T.alloc_fragment [.pos (.list [.integer N]), .pos (.ident `T.float32)]),
    .assign (.variable `sum_x) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
    .assign (.variable `diff_sq) (.call `T.alloc_fragment [.pos (.list [.integer N]), .pos (.ident `T.float32)]),
    .assign (.variable `sum_sq) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
    .invoke `T.copy [.pos (.index `X [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer N))]),
      .pos (.ident `x_frag)],
    .invoke `T.reduce_sum [.pos (.ident `x_frag), .pos (.ident `sum_x),
      .keyword `dim (.integer 0), .keyword `clear (.boolean true)],
    .assign (.variable `mu) (.binary .div (.index `sum_x [.atIndex (.integer 0)]) (.integer N)),
    .loop [`j] `T.Parallel [.pos (.integer N)] [
      .assign (.variable `d) (.binary .sub (.index `x_frag [.atIndex (.ident `j)]) (.ident `mu)),
      .assign (.index `diff_sq [.atIndex (.ident `j)]) (.binary .mul (.ident `d) (.ident `d))
    ],
    .invoke `T.reduce_sum [.pos (.ident `diff_sq), .pos (.ident `sum_sq),
      .keyword `dim (.integer 0), .keyword `clear (.boolean true)],
    .assign (.variable `var) (.binary .div (.index `sum_sq [.atIndex (.integer 0)]) (.integer N)),
    .assign (.variable `rstd) (.binary .div (.decimal "1.0")
      (.binary .pow (.binary .add (.ident `var) (.index `Eps [.atIndex (.integer 0)])) (.decimal "0.5"))),
    .loop [`j] `T.Parallel [.pos (.integer N)] [
      .assign (.index `Y [.atIndex (.ident `row), .atIndex (.ident `j)])
        (.binary .mul
          (.binary .mul (.binary .sub (.index `x_frag [.atIndex (.ident `j)]) (.ident `mu)) (.ident `rstd))
          (.index `Gamma [.atIndex (.ident `j)]))
    ] ]

def twoPassLayerNormBound (M N S : Nat) : Program :=
  mkLayerNormProgram `two_pass_layernorm M N S (twoPassLayerNormBody N)

def fusedLayerNormBound (M N S : Nat) : Program :=
  mkLayerNormProgram `fused_layernorm M N S (fusedLayerNormBody N)

def layerNormNoBetaBound (M N S : Nat) : Program :=
  mkLayerNormProgram `layernorm_no_beta M N S (layerNormNoBetaBody N)

def twoPassFastMathBound (M N S : Nat) : Program :=
  mkLayerNormProgram `two_pass_layernorm_fast_math M N S (twoPassLayerNormBody N) true

theorem twoPassLayerNormKernel_bind (M N S : Nat) :
    twoPassLayerNormKernel.bind [(`M, .integer M), (`N, .integer N), (`S, .integer S)] =
      .ok (twoPassLayerNormBound M N S) := rfl

theorem fusedLayerNormKernel_bind (M N S : Nat) :
    fusedLayerNormKernel.bind [(`M, .integer M), (`N, .integer N), (`S, .integer S)] =
      .ok (fusedLayerNormBound M N S) := rfl

theorem layerNormNoBetaKernel_bind (M N S : Nat) :
    layerNormNoBetaKernel.bind [(`M, .integer M), (`N, .integer N), (`S, .integer S)] =
      .ok (layerNormNoBetaBound M N S) := rfl

theorem twoPassFastMathKernel_bind (M N S : Nat) :
    twoPassFastMathKernel.bind [(`M, .integer M), (`N, .integer N), (`S, .integer S)] =
      .ok (twoPassFastMathBound M N S) := rfl

section AcceptedProofs
open private Context Context.prelude Context.expression Context.statement Context.iterator
    callAllowed fits directOK launchOK staticOK statementOK topAllocationOK placeOK valueOK
    argOK indexOK stmtCallsEmpty callsEmpty argCallsEmpty indexCallsEmpty optionsOK parametersOK
    from VeriTile.TileLang.DSL.Accepted
open private checkProcedure hasCopy from VeriTile.TileLang.DSL.Transfer

private theorem callAllowed_empty_bf16 (m s : Nat) :
    callAllowed .tileLang Context.prelude [] `T.empty
      [.pos (.list [.integer m, .integer s]), .pos (.ident `T.bfloat16)] = true := rfl

private theorem callAllowed_allocFrag_fp32 (n : Nat) :
    callAllowed .tileLang Context.expression [] `T.alloc_fragment
      [.pos (.list [.integer n]), .pos (.ident `T.float32)] = true := rfl

private theorem callAllowed_copy_slice (n : Nat) :
    callAllowed .tileLang Context.statement [] `T.copy
      [.pos (.index `X [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer n))]),
       .pos (.ident `x_frag)] = true := rfl

private theorem callAllowed_par (n : Nat) :
    callAllowed .tileLang Context.iterator [] `T.Parallel [.pos (.integer n)] = true := rfl

private theorem loopBinders_par (n : Nat) :
    loopBinders `T.Parallel [.pos (.integer n)] = 1 := rfl

private theorem callAllowed_ser (n : Nat) :
    callAllowed .tileLang Context.iterator [] `T.Serial [.pos (.integer n)] = true := rfl

private theorem loopBinders_ser (n : Nat) :
    loopBinders `T.Serial [.pos (.integer n)] = 1 := rfl

private theorem tma_direct_of_no_copy (p : Program) (f : Procedure)
    (hm : p.mode = .tileLang) (hd : p.definition = .direct f)
    (hno : f.body.any hasCopy = false) :
    p.tmaSourcesAccepted = true := by
  unfold Program.tmaSourcesAccepted
  rw [hm, hd]
  simp [checkProcedure, hno]

private theorem mkLayerNormProgram_accepted (name : Name) (hname : sourceIdentifier name = true)
    (m n s : Nat) (body : List Statement) (fm : Bool)
    (htma_b : body.any hasCopy = false)
    (hlaunch : launchOK .tileLang [] (.kernel [.pos (.integer m), .keyword `threads (.integer 128)] [`row] body) = true)
    (hempty : stmtCallsEmpty (.kernel [.pos (.integer m), .keyword `threads (.integer 128)] [`row] body) = false)
    (hcount : List.count `Y (assignedNames (.kernel [.pos (.integer m), .keyword `threads (.integer 128)] [`row] body)) = 0) :
    (mkLayerNormProgram name m n s body fm).accepted = true := by
  have htma : (mkLayerNormProgram name m n s body fm).tmaSourcesAccepted = true := by
    apply tma_direct_of_no_copy _ _ rfl rfl
    simp [hasCopy, htma_b]
  have hnc : (mkLayerNormProgram name m n s body fm).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  unfold Program.accepted
  rw [htma, hnc]
  simp only [mkLayerNormProgram, optionsOK, parametersOK, directOK, staticOK, valueOK, argOK,
    callAllowed_empty_bf16, hlaunch, hempty, stmtCallsEmpty, callsEmpty, argCallsEmpty,
    List.takeWhile, List.length, List.drop, List.all, List.any, List.attach, List.attachWith,
    List.pmap, List.filterMap, List.flatMap, List.map, List.flatten, List.mapM,
    List.append_eq, List.count_append, hcount,
    Bool.and_true, Bool.true_and, Bool.or_false, Bool.not_false, Id.run, Pure.pure,
    hname, show sourceIdentifier `X = true from rfl, show sourceIdentifier `Gamma = true from rfl,
    show sourceIdentifier `Beta = true from rfl, show sourceIdentifier `Eps = true from rfl,
    show sourceIdentifier `Y = true from rfl,
    show sourceValueName `T.float32 = true from rfl, show sourceValueName `T.bfloat16 = true from rfl]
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

theorem twoPassLayerNormBound_accepted (M N S : Nat) : (twoPassLayerNormBound M N S).accepted = true := by
  apply mkLayerNormProgram_accepted `two_pass_layernorm (by decide) M N S (twoPassLayerNormBody N) false
  · simp [twoPassLayerNormBody, hasCopy]
  · apply launchOK_of_body M _ (by simp [twoPassLayerNormBody])
    simp only [twoPassLayerNormBody, statementOK, topAllocationOK, placeOK, valueOK, argOK, indexOK,
      callAllowed_allocFrag_fp32, callAllowed_copy_slice, callAllowed_par, loopBinders_par,
      List.length, List.all, List.attach, List.attachWith, List.pmap,
      Bool.and_true, Bool.true_and, Bool.false_or]
    with_unfolding_all rfl
  · simp [twoPassLayerNormBody, stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty]
  · simp [twoPassLayerNormBody, assignedNames]

theorem fusedLayerNormBound_accepted (M N S : Nat) : (fusedLayerNormBound M N S).accepted = true := by
  apply mkLayerNormProgram_accepted `fused_layernorm (by decide) M N S (fusedLayerNormBody N) false
  · simp [fusedLayerNormBody, hasCopy]
  · apply launchOK_of_body M _ (by simp [fusedLayerNormBody])
    simp only [fusedLayerNormBody, statementOK, topAllocationOK, placeOK, valueOK, argOK, indexOK,
      callAllowed_allocFrag_fp32, callAllowed_copy_slice, callAllowed_par, loopBinders_par,
      callAllowed_ser, loopBinders_ser,
      List.length, List.all, List.attach, List.attachWith, List.pmap,
      Bool.and_true, Bool.true_and, Bool.false_or]
    with_unfolding_all rfl
  · simp [fusedLayerNormBody, stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty]
  · simp [fusedLayerNormBody, assignedNames]

theorem layerNormNoBetaBound_accepted (M N S : Nat) : (layerNormNoBetaBound M N S).accepted = true := by
  apply mkLayerNormProgram_accepted `layernorm_no_beta (by decide) M N S (layerNormNoBetaBody N) false
  · simp [layerNormNoBetaBody, hasCopy]
  · apply launchOK_of_body M _ (by simp [layerNormNoBetaBody])
    simp only [layerNormNoBetaBody, statementOK, topAllocationOK, placeOK, valueOK, argOK, indexOK,
      callAllowed_allocFrag_fp32, callAllowed_copy_slice, callAllowed_par, loopBinders_par,
      List.length, List.all, List.attach, List.attachWith, List.pmap,
      Bool.and_true, Bool.true_and, Bool.false_or]
    with_unfolding_all rfl
  · simp [layerNormNoBetaBody, stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty]
  · simp [layerNormNoBetaBody, assignedNames]

end AcceptedProofs

theorem twoPassLayerNormBound_allocations (M N S : Nat) :
    (twoPassLayerNormBound M N S).allocations = .ok [
      ⟨`x_frag, .fragment (.list [.integer N]) (.ident `T.float32)⟩,
      ⟨`sum_x, .fragment (.list [.integer 1]) (.ident `T.float32)⟩,
      ⟨`diff_sq, .fragment (.list [.integer N]) (.ident `T.float32)⟩,
      ⟨`sum_sq, .fragment (.list [.integer 1]) (.ident `T.float32)⟩
    ] := rfl

theorem fusedLayerNormBound_allocations (M N S : Nat) :
    (fusedLayerNormBound M N S).allocations = .ok [
      ⟨`x_frag, .fragment (.list [.integer N]) (.ident `T.float32)⟩,
      ⟨`cnt_f, .fragment (.list [.integer 1]) (.ident `T.float32)⟩,
      ⟨`mean_f, .fragment (.list [.integer 1]) (.ident `T.float32)⟩,
      ⟨`m2_f, .fragment (.list [.integer 1]) (.ident `T.float32)⟩
    ] := rfl

theorem layerNormNoBetaBound_allocations (M N S : Nat) :
    (layerNormNoBetaBound M N S).allocations = .ok [
      ⟨`x_frag, .fragment (.list [.integer N]) (.ident `T.float32)⟩,
      ⟨`sum_x, .fragment (.list [.integer 1]) (.ident `T.float32)⟩,
      ⟨`diff_sq, .fragment (.list [.integer N]) (.ident `T.float32)⟩,
      ⟨`sum_sq, .fragment (.list [.integer 1]) (.ident `T.float32)⟩
    ] := rfl

#axiomsClean twoPassLayerNormKernel_accepted
#axiomsClean fusedLayerNormKernel_accepted
#axiomsClean layerNormNoBetaKernel_accepted
#axiomsClean twoPassLayerNormKernel_bind
#axiomsClean fusedLayerNormKernel_bind
#axiomsClean layerNormNoBetaKernel_bind

/-! ### 4. `T.rsqrt` restatement (#2782)

Pinned TileLang `35850c06875bcc84751417982bf7b4d662bafdbc` rejects the `** 0.5` line of
the three kernels above at eager IR generation: the eager `IRGenerator`
(`tilelang/language/eager/ast.py`) has no `visit_BinOp`, so Python evaluates `left**right`
directly, and TVM's `ExprOp` (`python/tvm/tirx/expr.py:68-225` at
`0215a96cba91eabac903afa4ec1e42c99257e4c3`) defines no `__pow__` or `__rpow__`, so
`(var + Eps[0]) ** 0.5` raises `TypeError` (GPU batch `tilelang-l71-fused-layernorm-001`).
The kernels below are those of GPU batch `tilelang-l71-fused-layernorm-002`
(`experiments/interp_gpu/batches/tilelang-l71-fused-layernorm-002/kernels.py`), which write
`rstd = T.rsqrt(var + Eps[0])` (`tilelang/language/tir/ir.py:251`) and are otherwise the
kernels above. The `** 0.5` statements above are kept. -/

def twoPassLayerNormRsqrtKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def two_pass_layernorm(X, Gamma, Beta, Eps, M, N, S): {
    X: T.Tensor([M, S], T.float32);
    Gamma: T.Tensor([N], T.float32);
    Beta: T.Tensor([N], T.float32);
    Eps: T.Tensor([1], T.float32);
    Y = T.empty([M, S], T.bfloat16);
    with T.Kernel(M, threads=128) as row: {
      x_frag = T.alloc_fragment([N], T.float32);
      sum_x = T.alloc_fragment([1], T.float32);
      diff_sq = T.alloc_fragment([N], T.float32);
      sum_sq = T.alloc_fragment([1], T.float32);
      T.copy(X[row, 0:N], x_frag);
      T.reduce_sum(x_frag, sum_x, dim=0, clear=True);
      mu = sum_x[0] / N;
      for j in T.Parallel(N): {
        d = x_frag[j] - mu;
        diff_sq[j] = d * d
      };
      T.reduce_sum(diff_sq, sum_sq, dim=0, clear=True);
      var = sum_sq[0] / N;
      rstd = T.rsqrt(var + Eps[0]);
      for j in T.Parallel(N): {
        Y[row, j] = (x_frag[j] - mu) * rstd * Gamma[j] + Beta[j]
      }
    };
    return Y
  }
}

def fusedLayerNormRsqrtKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def fused_layernorm(X, Gamma, Beta, Eps, M, N, S): {
    X: T.Tensor([M, S], T.float32);
    Gamma: T.Tensor([N], T.float32);
    Beta: T.Tensor([N], T.float32);
    Eps: T.Tensor([1], T.float32);
    Y = T.empty([M, S], T.bfloat16);
    with T.Kernel(M, threads=128) as row: {
      x_frag = T.alloc_fragment([N], T.float32);
      cnt_f = T.alloc_fragment([1], T.float32);
      mean_f = T.alloc_fragment([1], T.float32);
      m2_f = T.alloc_fragment([1], T.float32);
      T.copy(X[row, 0:N], x_frag);
      T.clear(cnt_f);
      T.clear(mean_f);
      T.clear(m2_f);
      for i in T.Serial(N): {
        cnt_f[0] = cnt_f[0] + 1.0;
        delta = x_frag[i] - mean_f[0];
        mean_f[0] = mean_f[0] + delta / cnt_f[0];
        delta2 = x_frag[i] - mean_f[0];
        m2_f[0] = m2_f[0] + delta * delta2
      };
      mu = mean_f[0];
      var = m2_f[0] / cnt_f[0];
      rstd = T.rsqrt(var + Eps[0]);
      for j in T.Parallel(N): {
        Y[row, j] = (x_frag[j] - mu) * rstd * Gamma[j] + Beta[j]
      }
    };
    return Y
  }
}

def layerNormNoBetaRsqrtKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def layernorm_no_beta(X, Gamma, Beta, Eps, M, N, S): {
    X: T.Tensor([M, S], T.float32);
    Gamma: T.Tensor([N], T.float32);
    Beta: T.Tensor([N], T.float32);
    Eps: T.Tensor([1], T.float32);
    Y = T.empty([M, S], T.bfloat16);
    with T.Kernel(M, threads=128) as row: {
      x_frag = T.alloc_fragment([N], T.float32);
      sum_x = T.alloc_fragment([1], T.float32);
      diff_sq = T.alloc_fragment([N], T.float32);
      sum_sq = T.alloc_fragment([1], T.float32);
      T.copy(X[row, 0:N], x_frag);
      T.reduce_sum(x_frag, sum_x, dim=0, clear=True);
      mu = sum_x[0] / N;
      for j in T.Parallel(N): {
        d = x_frag[j] - mu;
        diff_sq[j] = d * d
      };
      T.reduce_sum(diff_sq, sum_sq, dim=0, clear=True);
      var = sum_sq[0] / N;
      rstd = T.rsqrt(var + Eps[0]);
      for j in T.Parallel(N): {
        Y[row, j] = (x_frag[j] - mu) * rstd * Gamma[j]
      }
    };
    return Y
  }
}

#guard twoPassLayerNormRsqrtKernel.accepted == true
#guard fusedLayerNormRsqrtKernel.accepted == true
#guard layerNormNoBetaRsqrtKernel.accepted == true
#guard twoPassLayerNormRsqrtKernel.fastMath == some false
#guard fusedLayerNormRsqrtKernel.fastMath == some false
#guard layerNormNoBetaRsqrtKernel.fastMath == some false

theorem twoPassLayerNormRsqrtKernel_accepted : twoPassLayerNormRsqrtKernel.accepted = true := by decide +kernel
theorem fusedLayerNormRsqrtKernel_accepted : fusedLayerNormRsqrtKernel.accepted = true := by decide +kernel
theorem layerNormNoBetaRsqrtKernel_accepted : layerNormNoBetaRsqrtKernel.accepted = true := by decide +kernel

theorem twoPassLayerNormRsqrtKernel_fastMath : twoPassLayerNormRsqrtKernel.fastMath = some false := rfl
theorem fusedLayerNormRsqrtKernel_fastMath : fusedLayerNormRsqrtKernel.fastMath = some false := rfl
theorem layerNormNoBetaRsqrtKernel_fastMath : layerNormNoBetaRsqrtKernel.fastMath = some false := rfl

def twoPassLayerNormRsqrtBody (N : Nat) : List Statement :=
  [ .assign (.variable `x_frag) (.call `T.alloc_fragment [.pos (.list [.integer N]), .pos (.ident `T.float32)]),
    .assign (.variable `sum_x) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
    .assign (.variable `diff_sq) (.call `T.alloc_fragment [.pos (.list [.integer N]), .pos (.ident `T.float32)]),
    .assign (.variable `sum_sq) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
    .invoke `T.copy [.pos (.index `X [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer N))]),
      .pos (.ident `x_frag)],
    .invoke `T.reduce_sum [.pos (.ident `x_frag), .pos (.ident `sum_x),
      .keyword `dim (.integer 0), .keyword `clear (.boolean true)],
    .assign (.variable `mu) (.binary .div (.index `sum_x [.atIndex (.integer 0)]) (.integer N)),
    .loop [`j] `T.Parallel [.pos (.integer N)] [
      .assign (.variable `d) (.binary .sub (.index `x_frag [.atIndex (.ident `j)]) (.ident `mu)),
      .assign (.index `diff_sq [.atIndex (.ident `j)]) (.binary .mul (.ident `d) (.ident `d))
    ],
    .invoke `T.reduce_sum [.pos (.ident `diff_sq), .pos (.ident `sum_sq),
      .keyword `dim (.integer 0), .keyword `clear (.boolean true)],
    .assign (.variable `var) (.binary .div (.index `sum_sq [.atIndex (.integer 0)]) (.integer N)),
    .assign (.variable `rstd)
      (.call `T.rsqrt [.pos (.binary .add (.ident `var) (.index `Eps [.atIndex (.integer 0)]))]),
    .loop [`j] `T.Parallel [.pos (.integer N)] [
      .assign (.index `Y [.atIndex (.ident `row), .atIndex (.ident `j)])
        (.binary .add
          (.binary .mul
            (.binary .mul (.binary .sub (.index `x_frag [.atIndex (.ident `j)]) (.ident `mu)) (.ident `rstd))
            (.index `Gamma [.atIndex (.ident `j)]))
          (.index `Beta [.atIndex (.ident `j)]))
    ] ]

def fusedLayerNormRsqrtBody (N : Nat) : List Statement :=
  [ .assign (.variable `x_frag) (.call `T.alloc_fragment [.pos (.list [.integer N]), .pos (.ident `T.float32)]),
    .assign (.variable `cnt_f) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
    .assign (.variable `mean_f) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
    .assign (.variable `m2_f) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
    .invoke `T.copy [.pos (.index `X [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer N))]),
      .pos (.ident `x_frag)],
    .invoke `T.clear [.pos (.ident `cnt_f)],
    .invoke `T.clear [.pos (.ident `mean_f)],
    .invoke `T.clear [.pos (.ident `m2_f)],
    .loop [`i] `T.Serial [.pos (.integer N)] [
      .assign (.index `cnt_f [.atIndex (.integer 0)]) (.binary .add (.index `cnt_f [.atIndex (.integer 0)]) (.decimal "1.0")),
      .assign (.variable `delta) (.binary .sub (.index `x_frag [.atIndex (.ident `i)]) (.index `mean_f [.atIndex (.integer 0)])),
      .assign (.index `mean_f [.atIndex (.integer 0)])
        (.binary .add (.index `mean_f [.atIndex (.integer 0)]) (.binary .div (.ident `delta) (.index `cnt_f [.atIndex (.integer 0)]))),
      .assign (.variable `delta2) (.binary .sub (.index `x_frag [.atIndex (.ident `i)]) (.index `mean_f [.atIndex (.integer 0)])),
      .assign (.index `m2_f [.atIndex (.integer 0)])
        (.binary .add (.index `m2_f [.atIndex (.integer 0)]) (.binary .mul (.ident `delta) (.ident `delta2)))
    ],
    .assign (.variable `mu) (.index `mean_f [.atIndex (.integer 0)]),
    .assign (.variable `var) (.binary .div (.index `m2_f [.atIndex (.integer 0)]) (.index `cnt_f [.atIndex (.integer 0)])),
    .assign (.variable `rstd)
      (.call `T.rsqrt [.pos (.binary .add (.ident `var) (.index `Eps [.atIndex (.integer 0)]))]),
    .loop [`j] `T.Parallel [.pos (.integer N)] [
      .assign (.index `Y [.atIndex (.ident `row), .atIndex (.ident `j)])
        (.binary .add
          (.binary .mul
            (.binary .mul (.binary .sub (.index `x_frag [.atIndex (.ident `j)]) (.ident `mu)) (.ident `rstd))
            (.index `Gamma [.atIndex (.ident `j)]))
          (.index `Beta [.atIndex (.ident `j)]))
    ] ]

def layerNormNoBetaRsqrtBody (N : Nat) : List Statement :=
  [ .assign (.variable `x_frag) (.call `T.alloc_fragment [.pos (.list [.integer N]), .pos (.ident `T.float32)]),
    .assign (.variable `sum_x) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
    .assign (.variable `diff_sq) (.call `T.alloc_fragment [.pos (.list [.integer N]), .pos (.ident `T.float32)]),
    .assign (.variable `sum_sq) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
    .invoke `T.copy [.pos (.index `X [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer N))]),
      .pos (.ident `x_frag)],
    .invoke `T.reduce_sum [.pos (.ident `x_frag), .pos (.ident `sum_x),
      .keyword `dim (.integer 0), .keyword `clear (.boolean true)],
    .assign (.variable `mu) (.binary .div (.index `sum_x [.atIndex (.integer 0)]) (.integer N)),
    .loop [`j] `T.Parallel [.pos (.integer N)] [
      .assign (.variable `d) (.binary .sub (.index `x_frag [.atIndex (.ident `j)]) (.ident `mu)),
      .assign (.index `diff_sq [.atIndex (.ident `j)]) (.binary .mul (.ident `d) (.ident `d))
    ],
    .invoke `T.reduce_sum [.pos (.ident `diff_sq), .pos (.ident `sum_sq),
      .keyword `dim (.integer 0), .keyword `clear (.boolean true)],
    .assign (.variable `var) (.binary .div (.index `sum_sq [.atIndex (.integer 0)]) (.integer N)),
    .assign (.variable `rstd)
      (.call `T.rsqrt [.pos (.binary .add (.ident `var) (.index `Eps [.atIndex (.integer 0)]))]),
    .loop [`j] `T.Parallel [.pos (.integer N)] [
      .assign (.index `Y [.atIndex (.ident `row), .atIndex (.ident `j)])
        (.binary .mul
          (.binary .mul (.binary .sub (.index `x_frag [.atIndex (.ident `j)]) (.ident `mu)) (.ident `rstd))
          (.index `Gamma [.atIndex (.ident `j)]))
    ] ]

def twoPassLayerNormRsqrtBound (M N S : Nat) : Program :=
  mkLayerNormProgram `two_pass_layernorm M N S (twoPassLayerNormRsqrtBody N)

def fusedLayerNormRsqrtBound (M N S : Nat) : Program :=
  mkLayerNormProgram `fused_layernorm M N S (fusedLayerNormRsqrtBody N)

def layerNormNoBetaRsqrtBound (M N S : Nat) : Program :=
  mkLayerNormProgram `layernorm_no_beta M N S (layerNormNoBetaRsqrtBody N)

theorem twoPassLayerNormRsqrtKernel_bind (M N S : Nat) :
    twoPassLayerNormRsqrtKernel.bind [(`M, .integer M), (`N, .integer N), (`S, .integer S)] =
      .ok (twoPassLayerNormRsqrtBound M N S) := rfl

theorem fusedLayerNormRsqrtKernel_bind (M N S : Nat) :
    fusedLayerNormRsqrtKernel.bind [(`M, .integer M), (`N, .integer N), (`S, .integer S)] =
      .ok (fusedLayerNormRsqrtBound M N S) := rfl

theorem layerNormNoBetaRsqrtKernel_bind (M N S : Nat) :
    layerNormNoBetaRsqrtKernel.bind [(`M, .integer M), (`N, .integer N), (`S, .integer S)] =
      .ok (layerNormNoBetaRsqrtBound M N S) := rfl

section AcceptedProofsRsqrt
open private Context Context.prelude Context.expression Context.statement Context.iterator
    callAllowed fits directOK launchOK staticOK statementOK topAllocationOK placeOK valueOK
    argOK indexOK stmtCallsEmpty callsEmpty argCallsEmpty indexCallsEmpty optionsOK parametersOK
    from VeriTile.TileLang.DSL.Accepted
open private checkProcedure hasCopy from VeriTile.TileLang.DSL.Transfer

theorem twoPassLayerNormRsqrtBound_accepted (M N S : Nat) : (twoPassLayerNormRsqrtBound M N S).accepted = true := by
  apply mkLayerNormProgram_accepted `two_pass_layernorm (by decide) M N S (twoPassLayerNormRsqrtBody N) false
  · simp [twoPassLayerNormRsqrtBody, hasCopy]
  · apply launchOK_of_body M _ (by simp [twoPassLayerNormRsqrtBody])
    simp only [twoPassLayerNormRsqrtBody, statementOK, topAllocationOK, placeOK, valueOK, argOK, indexOK,
      callAllowed_allocFrag_fp32, callAllowed_copy_slice, callAllowed_par, loopBinders_par,
      List.length, List.all, List.attach, List.attachWith, List.pmap,
      Bool.and_true, Bool.true_and, Bool.false_or]
    with_unfolding_all rfl
  · simp [twoPassLayerNormRsqrtBody, stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty]
  · simp [twoPassLayerNormRsqrtBody, assignedNames]

theorem fusedLayerNormRsqrtBound_accepted (M N S : Nat) : (fusedLayerNormRsqrtBound M N S).accepted = true := by
  apply mkLayerNormProgram_accepted `fused_layernorm (by decide) M N S (fusedLayerNormRsqrtBody N) false
  · simp [fusedLayerNormRsqrtBody, hasCopy]
  · apply launchOK_of_body M _ (by simp [fusedLayerNormRsqrtBody])
    simp only [fusedLayerNormRsqrtBody, statementOK, topAllocationOK, placeOK, valueOK, argOK, indexOK,
      callAllowed_allocFrag_fp32, callAllowed_copy_slice, callAllowed_par, loopBinders_par,
      callAllowed_ser, loopBinders_ser,
      List.length, List.all, List.attach, List.attachWith, List.pmap,
      Bool.and_true, Bool.true_and, Bool.false_or]
    with_unfolding_all rfl
  · simp [fusedLayerNormRsqrtBody, stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty]
  · simp [fusedLayerNormRsqrtBody, assignedNames]

theorem layerNormNoBetaRsqrtBound_accepted (M N S : Nat) : (layerNormNoBetaRsqrtBound M N S).accepted = true := by
  apply mkLayerNormProgram_accepted `layernorm_no_beta (by decide) M N S (layerNormNoBetaRsqrtBody N) false
  · simp [layerNormNoBetaRsqrtBody, hasCopy]
  · apply launchOK_of_body M _ (by simp [layerNormNoBetaRsqrtBody])
    simp only [layerNormNoBetaRsqrtBody, statementOK, topAllocationOK, placeOK, valueOK, argOK, indexOK,
      callAllowed_allocFrag_fp32, callAllowed_copy_slice, callAllowed_par, loopBinders_par,
      List.length, List.all, List.attach, List.attachWith, List.pmap,
      Bool.and_true, Bool.true_and, Bool.false_or]
    with_unfolding_all rfl
  · simp [layerNormNoBetaRsqrtBody, stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty]
  · simp [layerNormNoBetaRsqrtBody, assignedNames]

end AcceptedProofsRsqrt

theorem twoPassLayerNormRsqrtBound_allocations (M N S : Nat) :
    (twoPassLayerNormRsqrtBound M N S).allocations = .ok [
      ⟨`x_frag, .fragment (.list [.integer N]) (.ident `T.float32)⟩,
      ⟨`sum_x, .fragment (.list [.integer 1]) (.ident `T.float32)⟩,
      ⟨`diff_sq, .fragment (.list [.integer N]) (.ident `T.float32)⟩,
      ⟨`sum_sq, .fragment (.list [.integer 1]) (.ident `T.float32)⟩
    ] := rfl

theorem fusedLayerNormRsqrtBound_allocations (M N S : Nat) :
    (fusedLayerNormRsqrtBound M N S).allocations = .ok [
      ⟨`x_frag, .fragment (.list [.integer N]) (.ident `T.float32)⟩,
      ⟨`cnt_f, .fragment (.list [.integer 1]) (.ident `T.float32)⟩,
      ⟨`mean_f, .fragment (.list [.integer 1]) (.ident `T.float32)⟩,
      ⟨`m2_f, .fragment (.list [.integer 1]) (.ident `T.float32)⟩
    ] := rfl

theorem layerNormNoBetaRsqrtBound_allocations (M N S : Nat) :
    (layerNormNoBetaRsqrtBound M N S).allocations = .ok [
      ⟨`x_frag, .fragment (.list [.integer N]) (.ident `T.float32)⟩,
      ⟨`sum_x, .fragment (.list [.integer 1]) (.ident `T.float32)⟩,
      ⟨`diff_sq, .fragment (.list [.integer N]) (.ident `T.float32)⟩,
      ⟨`sum_sq, .fragment (.list [.integer 1]) (.ident `T.float32)⟩
    ] := rfl

#axiomsClean twoPassLayerNormRsqrtKernel_accepted
#axiomsClean fusedLayerNormRsqrtKernel_accepted
#axiomsClean layerNormNoBetaRsqrtKernel_accepted
#axiomsClean twoPassLayerNormRsqrtKernel_bind
#axiomsClean fusedLayerNormRsqrtKernel_bind
#axiomsClean layerNormNoBetaRsqrtKernel_bind
#axiomsClean twoPassLayerNormRsqrtBound_accepted
#axiomsClean fusedLayerNormRsqrtBound_accepted
#axiomsClean layerNormNoBetaRsqrtBound_accepted

/-! ### 5. The `**` refusal (#2782, DL-99)

`Program.powRefusal?` refuses the `** 0.5` line of the four original kernels, as pinned TileLang
does, and passes the `T.rsqrt` restatements. Admission is unchanged: the originals stay accepted
and their theorems above stand. -/

theorem twoPassLayerNormKernel_powRefused :
    twoPassLayerNormKernel.powRefusal? = some powRefusal := by decide +kernel
theorem fusedLayerNormKernel_powRefused :
    fusedLayerNormKernel.powRefusal? = some powRefusal := by decide +kernel
theorem layerNormNoBetaKernel_powRefused :
    layerNormNoBetaKernel.powRefusal? = some powRefusal := by decide +kernel
theorem twoPassFastMathKernel_powRefused :
    twoPassFastMathKernel.powRefusal? = some powRefusal := by decide +kernel
theorem twoPassLayerNormRsqrtKernel_powFree :
    twoPassLayerNormRsqrtKernel.powRefusal? = none := by decide +kernel
theorem fusedLayerNormRsqrtKernel_powFree :
    fusedLayerNormRsqrtKernel.powRefusal? = none := by decide +kernel
theorem layerNormNoBetaRsqrtKernel_powFree :
    layerNormNoBetaRsqrtKernel.powRefusal? = none := by decide +kernel

#guard fusedLayerNormKernel.accepted && fusedLayerNormKernel.powRefusal?.isSome
#guard fusedLayerNormRsqrtKernel.accepted && fusedLayerNormRsqrtKernel.powRefusal?.isNone

end VeriTile.Bench.TileLang.Examples.FusedLayerNorm
