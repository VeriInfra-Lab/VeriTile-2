import VeriTile.TileLang
import VeriTile.TileLang.DSL.Params
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Verbatim TileLang kernel quotations and symbolic `Program.bind` / admission /
allocation / loop-form / tile-op theorems for K-L.5 (#232): `Welford`.

Every `@tilelang.jit` quotation matches `bench/tilelang/examples/welford/kernels.py`
AST-for-AST (verified by `check_correspondence.py --self-test` and `--typed`).
`welfordOnlineKernel` explicitly exercises **loop-carried fragment buffers**
(`cnt_f`, `mean_f`, `m2_f`) initialized with `T.clear` and read/written across
iterations of `for i in T.Serial(N):`. -/
namespace VeriTile.Bench.TileLang.Examples.Welford
open Lean VeriTile.TileLang

/-! ### 1. Verbatim `tilelang { ... }` quotations -/

def welfordOnlineKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def welford_online(X, Mean, M2, M, N): {
    X: T.Tensor([M, N], T.float32);
    Mean: T.Tensor([M], T.bfloat16);
    M2: T.Tensor([M], T.float32);
    Var = T.empty([M], T.bfloat16);
    with T.Kernel(M, threads=128) as row: {
      x_f = T.alloc_fragment([N], T.float32);
      cnt_f = T.alloc_fragment([1], T.float32);
      mean_f = T.alloc_fragment([1], T.float32);
      m2_f = T.alloc_fragment([1], T.float32);
      T.copy(X[row, 0:N], x_f);
      T.clear(cnt_f);
      T.clear(mean_f);
      T.clear(m2_f);
      for i in T.Serial(N): {
        cnt_f[0] = cnt_f[0] + 1.0;
        delta = x_f[i] - mean_f[0];
        mean_f[0] = mean_f[0] + delta / cnt_f[0];
        delta2 = x_f[i] - mean_f[0];
        m2_f[0] = m2_f[0] + delta * delta2
      };
      Mean[row] = mean_f[0];
      M2[row] = m2_f[0];
      Var[row] = m2_f[0] / cnt_f[0]
    };
    return Var
  }
}

def welfordTwoPassKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def welford_twopass(X, Mean, M2, M, N): {
    X: T.Tensor([M, N], T.float32);
    Mean: T.Tensor([M], T.bfloat16);
    M2: T.Tensor([M], T.float32);
    Var = T.empty([M], T.bfloat16);
    with T.Kernel(M, threads=128) as row: {
      x_f = T.alloc_fragment([N], T.float32);
      ones_f = T.alloc_fragment([N], T.float32);
      cnt_f = T.alloc_fragment([1], T.float32);
      sum_f = T.alloc_fragment([1], T.float32);
      sq_f = T.alloc_fragment([N], T.float32);
      m2_f = T.alloc_fragment([1], T.float32);
      T.copy(X[row, 0:N], x_f);
      T.fill(ones_f, 1);
      T.reduce_sum(ones_f, cnt_f, dim=-1, clear=True);
      T.reduce_sum(x_f, sum_f, dim=-1, clear=True);
      mu = sum_f[0] / cnt_f[0];
      for j in T.Parallel(N): {
        d = x_f[j] - mu;
        sq_f[j] = d * d
      };
      T.reduce_sum(sq_f, m2_f, dim=-1, clear=True);
      Mean[row] = mu;
      M2[row] = m2_f[0];
      Var[row] = m2_f[0] / cnt_f[0]
    };
    return Var
  }
}

def welfordOnlineSqDeltaKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def welford_online_sq_delta(X, Mean, M2, M, N): {
    X: T.Tensor([M, N], T.float32);
    Mean: T.Tensor([M], T.bfloat16);
    M2: T.Tensor([M], T.float32);
    Var = T.empty([M], T.bfloat16);
    with T.Kernel(M, threads=128) as row: {
      x_f = T.alloc_fragment([N], T.float32);
      cnt_f = T.alloc_fragment([1], T.float32);
      mean_f = T.alloc_fragment([1], T.float32);
      m2_f = T.alloc_fragment([1], T.float32);
      T.copy(X[row, 0:N], x_f);
      T.clear(cnt_f);
      T.clear(mean_f);
      T.clear(m2_f);
      for i in T.Serial(N): {
        cnt_f[0] = cnt_f[0] + 1.0;
        delta = x_f[i] - mean_f[0];
        mean_f[0] = mean_f[0] + delta / cnt_f[0];
        m2_f[0] = m2_f[0] + delta * delta
      };
      Mean[row] = mean_f[0];
      M2[row] = m2_f[0];
      Var[row] = m2_f[0] / cnt_f[0]
    };
    return Var
  }
}

def welfordOnlineResetInLoopKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def welford_online_reset_in_loop(X, Mean, M2, M, N): {
    X: T.Tensor([M, N], T.float32);
    Mean: T.Tensor([M], T.bfloat16);
    M2: T.Tensor([M], T.float32);
    Var = T.empty([M], T.bfloat16);
    with T.Kernel(M, threads=128) as row: {
      x_f = T.alloc_fragment([N], T.float32);
      cnt_f = T.alloc_fragment([1], T.float32);
      mean_f = T.alloc_fragment([1], T.float32);
      m2_f = T.alloc_fragment([1], T.float32);
      T.copy(X[row, 0:N], x_f);
      T.clear(cnt_f);
      T.clear(mean_f);
      T.clear(m2_f);
      for i in T.Serial(N): {
        T.clear(m2_f);
        cnt_f[0] = cnt_f[0] + 1.0;
        delta = x_f[i] - mean_f[0];
        mean_f[0] = mean_f[0] + delta / cnt_f[0];
        delta2 = x_f[i] - mean_f[0];
        m2_f[0] = m2_f[0] + delta * delta2
      };
      Mean[row] = mean_f[0];
      M2[row] = m2_f[0];
      Var[row] = m2_f[0] / cnt_f[0]
    };
    return Var
  }
}

/-- Fast-math negative control: `TL_ENABLE_FAST_MATH: True` is rejected by the exact-math gate. -/
def welfordOnlineFastMathKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True}) def welford_online_fast_math(X, Mean, M2, M, N): {
    X: T.Tensor([M, N], T.float32);
    Mean: T.Tensor([M], T.bfloat16);
    M2: T.Tensor([M], T.float32);
    Var = T.empty([M], T.bfloat16);
    with T.Kernel(M, threads=128) as row: {
      x_f = T.alloc_fragment([N], T.float32);
      cnt_f = T.alloc_fragment([1], T.float32);
      mean_f = T.alloc_fragment([1], T.float32);
      m2_f = T.alloc_fragment([1], T.float32);
      T.copy(X[row, 0:N], x_f);
      T.clear(cnt_f);
      T.clear(mean_f);
      T.clear(m2_f);
      for i in T.Serial(N): {
        cnt_f[0] = cnt_f[0] + 1.0;
        delta = x_f[i] - mean_f[0];
        mean_f[0] = mean_f[0] + delta / cnt_f[0];
        delta2 = x_f[i] - mean_f[0];
        m2_f[0] = m2_f[0] + delta * delta2
      };
      Mean[row] = mean_f[0];
      M2[row] = m2_f[0];
      Var[row] = m2_f[0] / cnt_f[0]
    };
    return Var
  }
}

/-! ### 2. Symbolic bound programs & `Program.bind` theorems -/

def mkWelfordProgram (name : Lean.Name) (m n : Nat) (body : List Statement)
    (fastMathFlag : Bool := false) : Program :=
  { mode := .tileLang
    jit := some [.flag (.symbol `tilelang.PassConfigKey.TL_ENABLE_FAST_MATH) fastMathFlag]
    layouts := []
    definition := .direct
      { name := name
        params := [.required `X, .required `Mean, .required `M2]
        body :=
          [ .annotate `X (.list [.integer m, .integer n]) (.ident `T.float32),
            .annotate `Mean (.list [.integer m]) (.ident `T.bfloat16),
            .annotate `M2 (.list [.integer m]) (.ident `T.float32),
            .assign (.variable `Var) (.call `T.empty [.pos (.list [.integer m]), .pos (.ident `T.bfloat16)]),
            .kernel [.pos (.integer m), .keyword `threads (.integer 128)] [`row] body,
            .ret (.ident `Var) ] } }

def welfordOnlinePrefix (n : Nat) : List Statement :=
  [ .assign (.variable `x_f) (.call `T.alloc_fragment [.pos (.list [.integer n]), .pos (.ident `T.float32)]),
    .assign (.variable `cnt_f) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
    .assign (.variable `mean_f) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
    .assign (.variable `m2_f) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
    .invoke `T.copy [.pos (.index `X [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer n))]), .pos (.ident `x_f)],
    .invoke `T.clear [.pos (.ident `cnt_f)],
    .invoke `T.clear [.pos (.ident `mean_f)],
    .invoke `T.clear [.pos (.ident `m2_f)] ]

def welfordOnlineStoreTail : List Statement :=
  [ .assign (.index `Mean [.atIndex (.ident `row)]) (.index `mean_f [.atIndex (.integer 0)]),
    .assign (.index `M2 [.atIndex (.ident `row)]) (.index `m2_f [.atIndex (.integer 0)]),
    .assign (.index `Var [.atIndex (.ident `row)])
      (.binary .div (.index `m2_f [.atIndex (.integer 0)]) (.index `cnt_f [.atIndex (.integer 0)])) ]

def welfordOnlineLoopBody : List Statement :=
  [ .assign (.index `cnt_f [.atIndex (.integer 0)])
      (.binary .add (.index `cnt_f [.atIndex (.integer 0)]) (.decimal "1.0")),
    .assign (.variable `delta)
      (.binary .sub (.index `x_f [.atIndex (.ident `i)]) (.index `mean_f [.atIndex (.integer 0)])),
    .assign (.index `mean_f [.atIndex (.integer 0)])
      (.binary .add (.index `mean_f [.atIndex (.integer 0)])
        (.binary .div (.ident `delta) (.index `cnt_f [.atIndex (.integer 0)]))),
    .assign (.variable `delta2)
      (.binary .sub (.index `x_f [.atIndex (.ident `i)]) (.index `mean_f [.atIndex (.integer 0)])),
    .assign (.index `m2_f [.atIndex (.integer 0)])
      (.binary .add (.index `m2_f [.atIndex (.integer 0)])
        (.binary .mul (.ident `delta) (.ident `delta2))) ]

def welfordOnlineBody (n : Nat) : List Statement :=
  welfordOnlinePrefix n ++
  [ .loop [`i] `T.Serial [.pos (.integer n)] welfordOnlineLoopBody ] ++
  welfordOnlineStoreTail

def welfordTwoPassBody (n : Nat) : List Statement :=
  [ .assign (.variable `x_f) (.call `T.alloc_fragment [.pos (.list [.integer n]), .pos (.ident `T.float32)]),
    .assign (.variable `ones_f) (.call `T.alloc_fragment [.pos (.list [.integer n]), .pos (.ident `T.float32)]),
    .assign (.variable `cnt_f) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
    .assign (.variable `sum_f) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
    .assign (.variable `sq_f) (.call `T.alloc_fragment [.pos (.list [.integer n]), .pos (.ident `T.float32)]),
    .assign (.variable `m2_f) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
    .invoke `T.copy [.pos (.index `X [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer n))]), .pos (.ident `x_f)],
    .invoke `T.fill [.pos (.ident `ones_f), .pos (.integer 1)],
    .invoke `T.reduce_sum [.pos (.ident `ones_f), .pos (.ident `cnt_f), .keyword `dim (.neg (.integer 1)), .keyword `clear (.boolean true)],
    .invoke `T.reduce_sum [.pos (.ident `x_f), .pos (.ident `sum_f), .keyword `dim (.neg (.integer 1)), .keyword `clear (.boolean true)],
    .assign (.variable `mu)
      (.binary .div (.index `sum_f [.atIndex (.integer 0)]) (.index `cnt_f [.atIndex (.integer 0)])),
    .loop [`j] `T.Parallel [.pos (.integer n)]
      [ .assign (.variable `d) (.binary .sub (.index `x_f [.atIndex (.ident `j)]) (.ident `mu)),
        .assign (.index `sq_f [.atIndex (.ident `j)]) (.binary .mul (.ident `d) (.ident `d)) ],
    .invoke `T.reduce_sum [.pos (.ident `sq_f), .pos (.ident `m2_f), .keyword `dim (.neg (.integer 1)), .keyword `clear (.boolean true)],
    .assign (.index `Mean [.atIndex (.ident `row)]) (.ident `mu),
    .assign (.index `M2 [.atIndex (.ident `row)]) (.index `m2_f [.atIndex (.integer 0)]),
    .assign (.index `Var [.atIndex (.ident `row)])
      (.binary .div (.index `m2_f [.atIndex (.integer 0)]) (.index `cnt_f [.atIndex (.integer 0)])) ]

def welfordOnlineSqDeltaLoopBody : List Statement :=
  [ .assign (.index `cnt_f [.atIndex (.integer 0)])
      (.binary .add (.index `cnt_f [.atIndex (.integer 0)]) (.decimal "1.0")),
    .assign (.variable `delta)
      (.binary .sub (.index `x_f [.atIndex (.ident `i)]) (.index `mean_f [.atIndex (.integer 0)])),
    .assign (.index `mean_f [.atIndex (.integer 0)])
      (.binary .add (.index `mean_f [.atIndex (.integer 0)])
        (.binary .div (.ident `delta) (.index `cnt_f [.atIndex (.integer 0)]))),
    .assign (.index `m2_f [.atIndex (.integer 0)])
      (.binary .add (.index `m2_f [.atIndex (.integer 0)])
        (.binary .mul (.ident `delta) (.ident `delta))) ]

def welfordOnlineSqDeltaBody (n : Nat) : List Statement :=
  welfordOnlinePrefix n ++
  [ .loop [`i] `T.Serial [.pos (.integer n)] welfordOnlineSqDeltaLoopBody ] ++
  welfordOnlineStoreTail

def welfordOnlineResetLoopBody : List Statement :=
  .invoke `T.clear [.pos (.ident `m2_f)] :: welfordOnlineLoopBody

def welfordOnlineResetInLoopBody (n : Nat) : List Statement :=
  welfordOnlinePrefix n ++
  [ .loop [`i] `T.Serial [.pos (.integer n)] welfordOnlineResetLoopBody ] ++
  welfordOnlineStoreTail

def welfordOnlineBound (m n : Nat) : Program :=
  mkWelfordProgram `welford_online m n (welfordOnlineBody n)

def welfordTwoPassBound (m n : Nat) : Program :=
  mkWelfordProgram `welford_twopass m n (welfordTwoPassBody n)

def welfordOnlineSqDeltaBound (m n : Nat) : Program :=
  mkWelfordProgram `welford_online_sq_delta m n (welfordOnlineSqDeltaBody n)

def welfordOnlineResetInLoopBound (m n : Nat) : Program :=
  mkWelfordProgram `welford_online_reset_in_loop m n (welfordOnlineResetInLoopBody n)

def welfordOnlineFastMathBound (m n : Nat) : Program :=
  mkWelfordProgram `welford_online_fast_math m n (welfordOnlineBody n) true

theorem welfordOnlineKernel_bind (m n : Nat) :
    welfordOnlineKernel.bind [(`M, .integer m), (`N, .integer n)] = .ok (welfordOnlineBound m n) := rfl

theorem welfordTwoPassKernel_bind (m n : Nat) :
    welfordTwoPassKernel.bind [(`M, .integer m), (`N, .integer n)] = .ok (welfordTwoPassBound m n) := rfl

theorem welfordOnlineSqDeltaKernel_bind (m n : Nat) :
    welfordOnlineSqDeltaKernel.bind [(`M, .integer m), (`N, .integer n)] = .ok (welfordOnlineSqDeltaBound m n) := rfl

theorem welfordOnlineResetInLoopKernel_bind (m n : Nat) :
    welfordOnlineResetInLoopKernel.bind [(`M, .integer m), (`N, .integer n)] = .ok (welfordOnlineResetInLoopBound m n) := rfl

theorem welfordOnlineFastMathKernel_bind (m n : Nat) :
    welfordOnlineFastMathKernel.bind [(`M, .integer m), (`N, .integer n)] = .ok (welfordOnlineFastMathBound m n) := rfl

/-! ### 3. Admission (`Program.accepted`), `fastMath`, `allocations`, `tileOps`, and `loops` -/

section AcceptedProofs
open private Context Context.prelude Context.expression Context.statement Context.iterator
    callAllowed fits directOK launchOK staticOK statementOK topAllocationOK placeOK valueOK
    argOK indexOK stmtCallsEmpty callsEmpty argCallsEmpty indexCallsEmpty optionsOK parametersOK
    from VeriTile.TileLang.DSL.Accepted
open private checkProcedure hasCopy from VeriTile.TileLang.DSL.Transfer

private theorem callAllowed_empty_bf16 (m : Nat) :
    callAllowed .tileLang Context.prelude [] `T.empty
      [.pos (.list [.integer m]), .pos (.ident `T.bfloat16)] = true := rfl

private theorem callAllowed_allocFrag_fp32 (n : Nat) :
    callAllowed .tileLang Context.expression [] `T.alloc_fragment
      [.pos (.list [.integer n]), .pos (.ident `T.float32)] = true := rfl

private theorem callAllowed_copy_slice (n : Nat) :
    callAllowed .tileLang Context.statement [] `T.copy
      [.pos (.index `X [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer n))]),
       .pos (.ident `x_f)] = true := rfl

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

private theorem mkWelfordProgram_accepted (name : Name) (hname : sourceIdentifier name = true)
    (m n : Nat) (body : List Statement) (fm : Bool)
    (htma_b : body.any hasCopy = false)
    (hlaunch : launchOK .tileLang [] (.kernel [.pos (.integer m), .keyword `threads (.integer 128)] [`row] body) = true)
    (hempty : stmtCallsEmpty (.kernel [.pos (.integer m), .keyword `threads (.integer 128)] [`row] body) = false)
    (hcount : List.count `Var (assignedNames (.kernel [.pos (.integer m), .keyword `threads (.integer 128)] [`row] body)) = 0) :
    (mkWelfordProgram name m n body fm).accepted = true := by
  have htma : (mkWelfordProgram name m n body fm).tmaSourcesAccepted = true := by
    apply tma_direct_of_no_copy _ _ rfl rfl
    simp [hasCopy, htma_b]
  have hnc : (mkWelfordProgram name m n body fm).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  unfold Program.accepted
  rw [htma, hnc]
  simp only [mkWelfordProgram, optionsOK, parametersOK, directOK, staticOK, valueOK, argOK,
    callAllowed_empty_bf16, hlaunch, hempty, stmtCallsEmpty, callsEmpty, argCallsEmpty,
    List.takeWhile, List.length, List.drop, List.all, List.any, List.attach, List.attachWith,
    List.pmap, List.filterMap, List.flatMap, List.map, List.flatten, List.mapM,
    List.append_eq, List.count_append, hcount,
    Bool.and_true, Bool.true_and, Bool.or_false, Bool.not_false, Id.run, Pure.pure,
    hname, show sourceIdentifier `X = true from rfl, show sourceIdentifier `Mean = true from rfl,
    show sourceIdentifier `M2 = true from rfl, show sourceIdentifier `Var = true from rfl,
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

private theorem online_prefix_stmts_ok (n : Nat) :
    (welfordOnlinePrefix n).all (fun s => topAllocationOK .tileLang [] s || statementOK .tileLang [] true s) = true := by
  simp only [welfordOnlinePrefix, statementOK, topAllocationOK, placeOK, valueOK, argOK, indexOK,
    callAllowed_allocFrag_fp32, callAllowed_copy_slice,
    List.all, List.attach, List.attachWith, List.pmap,
    Bool.and_true, Bool.true_and, Bool.false_or]
  with_unfolding_all rfl

private theorem online_tail_stmts_ok :
    welfordOnlineStoreTail.all (fun s => topAllocationOK .tileLang [] s || statementOK .tileLang [] true s) = true := by
  with_unfolding_all rfl

private theorem serial_loop_stmt_ok (n : Nat) (loopBody : List Statement)
    (hlb : loopBody.all (statementOK .tileLang [] true) = true)
    (hlne : (!loopBody.isEmpty) = true) :
    (fun s => topAllocationOK .tileLang [] s || statementOK .tileLang [] true s)
      (.loop [`i] `T.Serial [.pos (.integer n)] loopBody) = true := by
  have hi : sourceIdentifier `i = true := rfl
  have hattach : (loopBody.attach.all fun x => statementOK .tileLang [] true x.val) = true := by
    rw [List.all_eq_true] at hlb ⊢
    intro x _
    exact hlb x.val x.property
  simp only [topAllocationOK, statementOK, valueOK, argOK, callAllowed_ser, loopBinders_ser,
    List.length, List.all, Bool.and_true, Bool.false_or, hi, hattach, hlne]
  decide

theorem welfordOnlineBound_accepted (m n : Nat) :
    (welfordOnlineBound m n).accepted = true := by
  apply mkWelfordProgram_accepted `welford_online (by decide) m n (welfordOnlineBody n) false
  · simp [welfordOnlineBody, welfordOnlinePrefix, welfordOnlineLoopBody, welfordOnlineStoreTail, hasCopy]
  · apply launchOK_of_body m _ (by simp [welfordOnlineBody, welfordOnlinePrefix])
    rw [welfordOnlineBody, List.all_append, List.all_append, online_prefix_stmts_ok n, online_tail_stmts_ok]
    simp only [List.all_cons, List.all_nil, Bool.and_true, Bool.true_and]
    exact serial_loop_stmt_ok n welfordOnlineLoopBody (by with_unfolding_all rfl) rfl
  · simp [welfordOnlineBody, welfordOnlinePrefix, welfordOnlineLoopBody, welfordOnlineStoreTail,
      stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty]
  · simp [welfordOnlineBody, welfordOnlinePrefix, welfordOnlineLoopBody, welfordOnlineStoreTail, assignedNames]

theorem welfordTwoPassBound_accepted (m n : Nat) :
    (welfordTwoPassBound m n).accepted = true := by
  apply mkWelfordProgram_accepted `welford_twopass (by decide) m n (welfordTwoPassBody n) false
  · simp [welfordTwoPassBody, hasCopy]
  · apply launchOK_of_body m _ (by simp [welfordTwoPassBody])
    simp only [welfordTwoPassBody, statementOK, topAllocationOK, placeOK, valueOK, argOK, indexOK,
      callAllowed_allocFrag_fp32, callAllowed_copy_slice, callAllowed_par, loopBinders_par,
      List.length, List.all, List.attach, List.attachWith, List.pmap,
      Bool.and_true, Bool.true_and, Bool.false_or]
    with_unfolding_all rfl
  · simp [welfordTwoPassBody, stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty]
  · simp [welfordTwoPassBody, assignedNames]

theorem welfordOnlineSqDeltaBound_accepted (m n : Nat) :
    (welfordOnlineSqDeltaBound m n).accepted = true := by
  apply mkWelfordProgram_accepted `welford_online_sq_delta (by decide) m n (welfordOnlineSqDeltaBody n) false
  · simp [welfordOnlineSqDeltaBody, welfordOnlinePrefix, welfordOnlineSqDeltaLoopBody, welfordOnlineStoreTail, hasCopy]
  · apply launchOK_of_body m _ (by simp [welfordOnlineSqDeltaBody, welfordOnlinePrefix])
    rw [welfordOnlineSqDeltaBody, List.all_append, List.all_append, online_prefix_stmts_ok n, online_tail_stmts_ok]
    simp only [List.all_cons, List.all_nil, Bool.and_true, Bool.true_and]
    exact serial_loop_stmt_ok n welfordOnlineSqDeltaLoopBody (by with_unfolding_all rfl) rfl
  · simp [welfordOnlineSqDeltaBody, welfordOnlinePrefix, welfordOnlineSqDeltaLoopBody, welfordOnlineStoreTail,
      stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty]
  · simp [welfordOnlineSqDeltaBody, welfordOnlinePrefix, welfordOnlineSqDeltaLoopBody, welfordOnlineStoreTail, assignedNames]

theorem welfordOnlineResetInLoopBound_accepted (m n : Nat) :
    (welfordOnlineResetInLoopBound m n).accepted = true := by
  apply mkWelfordProgram_accepted `welford_online_reset_in_loop (by decide) m n (welfordOnlineResetInLoopBody n) false
  · simp [welfordOnlineResetInLoopBody, welfordOnlinePrefix, welfordOnlineResetLoopBody, welfordOnlineLoopBody, welfordOnlineStoreTail, hasCopy]
  · apply launchOK_of_body m _ (by simp [welfordOnlineResetInLoopBody, welfordOnlinePrefix])
    rw [welfordOnlineResetInLoopBody, List.all_append, List.all_append, online_prefix_stmts_ok n, online_tail_stmts_ok]
    simp only [List.all_cons, List.all_nil, Bool.and_true, Bool.true_and]
    exact serial_loop_stmt_ok n welfordOnlineResetLoopBody (by with_unfolding_all rfl) rfl
  · simp [welfordOnlineResetInLoopBody, welfordOnlinePrefix, welfordOnlineResetLoopBody, welfordOnlineLoopBody, welfordOnlineStoreTail,
      stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty]
  · simp [welfordOnlineResetInLoopBody, welfordOnlinePrefix, welfordOnlineResetLoopBody, welfordOnlineLoopBody, welfordOnlineStoreTail, assignedNames]

theorem welfordOnlineFastMathBound_accepted (m n : Nat) :
    (welfordOnlineFastMathBound m n).accepted = true := by
  apply mkWelfordProgram_accepted `welford_online_fast_math (by decide) m n (welfordOnlineBody n) true
  · simp [welfordOnlineBody, welfordOnlinePrefix, welfordOnlineLoopBody, welfordOnlineStoreTail, hasCopy]
  · apply launchOK_of_body m _ (by simp [welfordOnlineBody, welfordOnlinePrefix])
    rw [welfordOnlineBody, List.all_append, List.all_append, online_prefix_stmts_ok n, online_tail_stmts_ok]
    simp only [List.all_cons, List.all_nil, Bool.and_true, Bool.true_and]
    exact serial_loop_stmt_ok n welfordOnlineLoopBody (by with_unfolding_all rfl) rfl
  · simp [welfordOnlineBody, welfordOnlinePrefix, welfordOnlineLoopBody, welfordOnlineStoreTail,
      stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty]
  · simp [welfordOnlineBody, welfordOnlinePrefix, welfordOnlineLoopBody, welfordOnlineStoreTail, assignedNames]

end AcceptedProofs

theorem welfordOnlineBound_fastMath (m n : Nat) :
    (welfordOnlineBound m n).fastMath = some false := rfl

theorem welfordTwoPassBound_fastMath (m n : Nat) :
    (welfordTwoPassBound m n).fastMath = some false := rfl

theorem welfordOnlineSqDeltaBound_fastMath (m n : Nat) :
    (welfordOnlineSqDeltaBound m n).fastMath = some false := rfl

theorem welfordOnlineResetInLoopBound_fastMath (m n : Nat) :
    (welfordOnlineResetInLoopBound m n).fastMath = some false := rfl

theorem welfordOnlineFastMathBound_fastMath (m n : Nat) :
    (welfordOnlineFastMathBound m n).fastMath = some true := rfl

/-- `welford_online` explicitly allocates the row buffer `x_f` plus the three
loop-carried fragment accumulators `cnt_f`, `mean_f`, and `m2_f`. -/
theorem welfordOnlineBound_allocations (m n : Nat) :
    (welfordOnlineBound m n).allocations = .ok
      [ ⟨`x_f, .fragment (.list [.integer n]) (.ident `T.float32)⟩,
        ⟨`cnt_f, .fragment (.list [.integer 1]) (.ident `T.float32)⟩,
        ⟨`mean_f, .fragment (.list [.integer 1]) (.ident `T.float32)⟩,
        ⟨`m2_f, .fragment (.list [.integer 1]) (.ident `T.float32)⟩ ] := rfl

theorem welfordTwoPassBound_allocations (m n : Nat) :
    (welfordTwoPassBound m n).allocations = .ok
      [ ⟨`x_f, .fragment (.list [.integer n]) (.ident `T.float32)⟩,
        ⟨`ones_f, .fragment (.list [.integer n]) (.ident `T.float32)⟩,
        ⟨`cnt_f, .fragment (.list [.integer 1]) (.ident `T.float32)⟩,
        ⟨`sum_f, .fragment (.list [.integer 1]) (.ident `T.float32)⟩,
        ⟨`sq_f, .fragment (.list [.integer n]) (.ident `T.float32)⟩,
        ⟨`m2_f, .fragment (.list [.integer 1]) (.ident `T.float32)⟩ ] := rfl

private theorem tileOp_copy (n : Nat) :
    Statement.tileOp
      (.invoke `T.copy [.pos (.index `X [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer n))]),
                        .pos (.ident `x_f)]) =
      .ok ⟨`T.copy, [(`src, some (.index `X [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer n))])),
                     (`dst, some (.ident `x_f))]⟩ := rfl

private theorem loopForm_serial (n : Nat) (body : List Statement) :
    Statement.loopForm (.loop [`i] `T.Serial [.pos (.integer n)] body) =
      .ok ⟨.serial, [⟨`i, .integer 0, .integer n, .integer 1⟩], body⟩ := rfl

private theorem loopForm_parallel (n : Nat) (body : List Statement) :
    Statement.loopForm (.loop [`j] `T.Parallel [.pos (.integer n)] body) =
      .ok ⟨.parallel, [⟨`j, .integer 0, .integer n, .integer 1⟩], body⟩ := rfl

theorem welfordOnlineBound_tileOps (m n : Nat) :
    ((welfordOnlineBound m n).tileOps.map (·.map TileOpCall.contract)) =
      .ok [`T.copy, `T.clear, `T.clear, `T.clear] := by
  unfold Program.tileOps
  rw [welfordOnlineBound_accepted m n]
  simp [welfordOnlineBound, mkWelfordProgram, welfordOnlineBody, welfordOnlinePrefix,
    welfordOnlineLoopBody, welfordOnlineStoreTail, Statement.tileOps, tileSignature?, tileOp_copy]
  rfl

theorem welfordTwoPassBound_tileOps (m n : Nat) :
    ((welfordTwoPassBound m n).tileOps.map (·.map TileOpCall.contract)) =
      .ok [`T.copy, `T.fill, `T.reduce_sum, `T.reduce_sum, `T.reduce_sum] := by
  unfold Program.tileOps
  rw [welfordTwoPassBound_accepted m n]
  simp [welfordTwoPassBound, mkWelfordProgram, welfordTwoPassBody,
    Statement.tileOps, tileSignature?, tileOp_copy]
  rfl

theorem welfordOnlineResetInLoopBound_tileOps (m n : Nat) :
    ((welfordOnlineResetInLoopBound m n).tileOps.map (·.map TileOpCall.contract)) =
      .ok [`T.copy, `T.clear, `T.clear, `T.clear, `T.clear] := by
  unfold Program.tileOps
  rw [welfordOnlineResetInLoopBound_accepted m n]
  simp [welfordOnlineResetInLoopBound, mkWelfordProgram, welfordOnlineResetInLoopBody,
    welfordOnlinePrefix, welfordOnlineResetLoopBody, welfordOnlineLoopBody, welfordOnlineStoreTail,
    Statement.tileOps, tileSignature?, tileOp_copy]
  rfl

/-- `welford_online` carries its fragment buffers across a `T.Serial(N)` loop. -/
theorem welfordOnlineBound_loops (m n : Nat) :
    (welfordOnlineBound m n).loops =
      .ok [⟨.serial, [⟨`i, .integer 0, .integer n, .integer 1⟩], welfordOnlineLoopBody⟩] := by
  unfold Program.loops
  rw [welfordOnlineBound_accepted m n]
  simp [welfordOnlineBound, mkWelfordProgram, welfordOnlineBody, welfordOnlinePrefix,
    welfordOnlineLoopBody, welfordOnlineStoreTail, Statement.loops, loopForm_serial]

/-- `welford_twopass` computes squared deviations across a `T.Parallel(N)` loop. -/
theorem welfordTwoPassBound_loops (m n : Nat) :
    (welfordTwoPassBound m n).loops =
      .ok [⟨.parallel, [⟨`j, .integer 0, .integer n, .integer 1⟩],
        [ .assign (.variable `d) (.binary .sub (.index `x_f [.atIndex (.ident `j)]) (.ident `mu)),
          .assign (.index `sq_f [.atIndex (.ident `j)]) (.binary .mul (.ident `d) (.ident `d)) ]⟩] := by
  unfold Program.loops
  rw [welfordTwoPassBound_accepted m n]
  simp [welfordTwoPassBound, mkWelfordProgram, welfordTwoPassBody, Statement.loops, loopForm_parallel]

/-! ### Axiom & Trust Audits -/

#axiomsClean welfordOnlineKernel_bind
#axiomsClean welfordTwoPassKernel_bind
#axiomsClean welfordOnlineSqDeltaKernel_bind
#axiomsClean welfordOnlineResetInLoopKernel_bind
#axiomsClean welfordOnlineFastMathKernel_bind
#axiomsClean welfordOnlineBound_accepted
#axiomsClean welfordTwoPassBound_accepted
#axiomsClean welfordOnlineSqDeltaBound_accepted
#axiomsClean welfordOnlineResetInLoopBound_accepted
#axiomsClean welfordOnlineFastMathBound_accepted
#axiomsClean welfordOnlineBound_allocations
#axiomsClean welfordTwoPassBound_allocations
#axiomsClean welfordOnlineBound_tileOps
#axiomsClean welfordTwoPassBound_tileOps
#axiomsClean welfordOnlineResetInLoopBound_tileOps
#axiomsClean welfordOnlineBound_loops
#axiomsClean welfordTwoPassBound_loops

#print_trust_assumptions welfordOnlineKernel_bind
#print_trust_assumptions welfordTwoPassKernel_bind
#print_trust_assumptions welfordOnlineBound_accepted
#print_trust_assumptions welfordTwoPassBound_accepted
#print_trust_assumptions welfordOnlineBound_loops

end VeriTile.Bench.TileLang.Examples.Welford
