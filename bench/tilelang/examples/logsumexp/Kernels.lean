import VeriTile.TileLang
import VeriTile.TileLang.DSL.Params
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Native TileLang quotations for the K-L.5 `StableLogSumExp` worked example (#232),
matching `bench/tilelang/examples/logsumexp/kernels.py`, `bench/tilelang/examples/SELECTION.md`,
and the existing Triton specification under `bench/examples/StableLogSumExp/`.

Covers:
1. `directLogSumExpKernel` (`direct_logsumexp`): direct `log(∑ exp(x))` with FP32 row input,
   fragment staging (`x_f`, `e_f`, `s_f`), `T.Parallel(N)` exponentiation via `T.exp2`,
   `T.reduce_sum(..., dim=-1, clear=True)`, and BF16 scalar output `Y[row]`.
2. `stableLogSumExpKernel` (`stable_logsumexp`): max-shifted `m + log(∑ exp(x - m))` via
   `T.reduce_max(x_f, m_f, dim=-1, clear=True)` → `T.Parallel(N)` shifted `T.exp2` →
   `T.reduce_sum(e_f, s_f, dim=-1, clear=True)` → `m_f[0] + T.log2(s_f[0]) * Consts[1]`.
3. `guardedLogSumExpKernel` (`guarded_logsumexp`): retains both guarded fallback branches
   (`keep` log-product branch and `simplify`/`fallback` log-exp cancellation branch) from
   `bench/examples/StableLogSumExp/StableLogSumExp.py`.
4. Negative controls:
   - `logSumExpMissingMaxKernel` (`logsumexp_missing_max`): drops `+ m_f[0]`.
   - `logSumExpWrongReduceKernel` (`logsumexp_wrong_reduce`): uses `T.reduce_max` instead of
     `T.reduce_sum` on `e_f`.
   - `stableLogSumExpFastMathKernel`: `TL_ENABLE_FAST_MATH: True` fast-math rejection control.

Every production kernel disables fast math (`TL_ENABLE_FAST_MATH: False`), satisfies
`Program.accepted = true`, specializes symbolically via `Program.bind`, and exposes
A3.3 `allocations`, A3.5 `loops`, and A3.6 `tileOps`. -/
namespace VeriTile.Bench.TileLang.Examples.LogSumExp
open Lean VeriTile.TileLang

/-! ### Verbatim `tilelang { ... }` quotations -/

def directLogSumExpKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def direct_logsumexp(X, Consts, M, N): {
    X: T.Tensor([M, N], T.float32);
    Consts: T.Tensor([2], T.float32);
    Y = T.empty([M], T.bfloat16);
    with T.Kernel(M, threads=128) as row: {
      x_f = T.alloc_fragment([N], T.float32);
      e_f = T.alloc_fragment([N], T.float32);
      s_f = T.alloc_fragment([1], T.float32);
      T.copy(X[row, 0:N], x_f);
      for j in T.Parallel(N): {
        e_f[j] = T.exp2(x_f[j] * Consts[0])
      };
      T.reduce_sum(e_f, s_f, dim=-1, clear=True);
      Y[row] = T.log2(s_f[0]) * Consts[1]
    };
    return Y
  }
}

def stableLogSumExpKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def stable_logsumexp(X, Consts, M, N): {
    X: T.Tensor([M, N], T.float32);
    Consts: T.Tensor([2], T.float32);
    Y = T.empty([M], T.bfloat16);
    with T.Kernel(M, threads=128) as row: {
      x_f = T.alloc_fragment([N], T.float32);
      e_f = T.alloc_fragment([N], T.float32);
      m_f = T.alloc_fragment([1], T.float32);
      s_f = T.alloc_fragment([1], T.float32);
      T.copy(X[row, 0:N], x_f);
      T.reduce_max(x_f, m_f, dim=-1, clear=True);
      for j in T.Parallel(N): {
        e_f[j] = T.exp2((x_f[j] - m_f[0]) * Consts[0])
      };
      T.reduce_sum(e_f, s_f, dim=-1, clear=True);
      Y[row] = m_f[0] + T.log2(s_f[0]) * Consts[1]
    };
    return Y
  }
}

def guardedLogSumExpKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def guarded_logsumexp(X, Consts, M, N): {
    X: T.Tensor([M, N], T.float32);
    Consts: T.Tensor([2], T.float32);
    Y = T.empty([M], T.bfloat16);
    with T.Kernel(M, threads=128) as row: {
      x_f = T.alloc_fragment([N], T.float32);
      e_f = T.alloc_fragment([N], T.float32);
      m_f = T.alloc_fragment([1], T.float32);
      s_f = T.alloc_fragment([1], T.float32);
      T.copy(X[row, 0:N], x_f);
      T.reduce_max(x_f, m_f, dim=-1, clear=True);
      for j in T.Parallel(N): {
        e_f[j] = T.exp2((x_f[j] - m_f[0]) * Consts[0])
      };
      T.reduce_sum(e_f, s_f, dim=-1, clear=True);
      m = m_f[0];
      s = s_f[0];
      p = s * T.exp2(m * Consts[0]);
      keep = T.if_then_else(p >= 0.5, p <= 2.0, False);
      direct = T.log2(T.if_then_else(keep, p, 1.0)) * Consts[1];
      split_m = T.if_then_else(keep, 0.0, m);
      abs_m = T.if_then_else(split_m < 0.0, -split_m, split_m);
      simplify = T.if_then_else(0.5 < abs_m, abs_m <= 80.0, False);
      fallback = T.log2(T.exp2(T.if_then_else(simplify, 0.0, split_m) * Consts[0])) * Consts[1];
      log_em = T.if_then_else(simplify, split_m, fallback);
      split = T.log2(T.if_then_else(keep, 1.0, s)) * Consts[1] + log_em;
      Y[row] = T.if_then_else(keep, direct, split)
    };
    return Y
  }
}

def logSumExpMissingMaxKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def logsumexp_missing_max(X, Consts, M, N): {
    X: T.Tensor([M, N], T.float32);
    Consts: T.Tensor([2], T.float32);
    Y = T.empty([M], T.bfloat16);
    with T.Kernel(M, threads=128) as row: {
      x_f = T.alloc_fragment([N], T.float32);
      e_f = T.alloc_fragment([N], T.float32);
      m_f = T.alloc_fragment([1], T.float32);
      s_f = T.alloc_fragment([1], T.float32);
      T.copy(X[row, 0:N], x_f);
      T.reduce_max(x_f, m_f, dim=-1, clear=True);
      for j in T.Parallel(N): {
        e_f[j] = T.exp2((x_f[j] - m_f[0]) * Consts[0])
      };
      T.reduce_sum(e_f, s_f, dim=-1, clear=True);
      Y[row] = T.log2(s_f[0]) * Consts[1]
    };
    return Y
  }
}

def logSumExpWrongReduceKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def logsumexp_wrong_reduce(X, Consts, M, N): {
    X: T.Tensor([M, N], T.float32);
    Consts: T.Tensor([2], T.float32);
    Y = T.empty([M], T.bfloat16);
    with T.Kernel(M, threads=128) as row: {
      x_f = T.alloc_fragment([N], T.float32);
      e_f = T.alloc_fragment([N], T.float32);
      m_f = T.alloc_fragment([1], T.float32);
      s_f = T.alloc_fragment([1], T.float32);
      T.copy(X[row, 0:N], x_f);
      T.reduce_max(x_f, m_f, dim=-1, clear=True);
      for j in T.Parallel(N): {
        e_f[j] = T.exp2((x_f[j] - m_f[0]) * Consts[0])
      };
      T.reduce_max(e_f, s_f, dim=-1, clear=True);
      Y[row] = m_f[0] + T.log2(s_f[0]) * Consts[1]
    };
    return Y
  }
}

/-- Fast-math negative control: identical to `stableLogSumExpKernel` except
`TL_ENABLE_FAST_MATH: True`, rejected by the `fastMath = some false` requirement. -/
def stableLogSumExpFastMathKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True}) def stable_logsumexp_fast_math(X, Consts, M, N): {
    X: T.Tensor([M, N], T.float32);
    Consts: T.Tensor([2], T.float32);
    Y = T.empty([M], T.bfloat16);
    with T.Kernel(M, threads=128) as row: {
      x_f = T.alloc_fragment([N], T.float32);
      e_f = T.alloc_fragment([N], T.float32);
      m_f = T.alloc_fragment([1], T.float32);
      s_f = T.alloc_fragment([1], T.float32);
      T.copy(X[row, 0:N], x_f);
      T.reduce_max(x_f, m_f, dim=-1, clear=True);
      for j in T.Parallel(N): {
        e_f[j] = T.exp2((x_f[j] - m_f[0]) * Consts[0])
      };
      T.reduce_sum(e_f, s_f, dim=-1, clear=True);
      Y[row] = m_f[0] + T.log2(s_f[0]) * Consts[1]
    };
    return Y
  }
}

/-! ### Symbolic specialization via `Program.bind` -/

def mkLogSumExpProgram (name : Name) (m n : Nat) (body : List Statement) : Program :=
  { mode := .tileLang
    layouts := []
    jit := some [.flag (.symbol `tilelang.PassConfigKey.TL_ENABLE_FAST_MATH) false]
    definition := .direct ⟨name, [.required `X, .required `Consts], [
      .annotate `X (.list [.integer m, .integer n]) (.ident `T.float32),
      .annotate `Consts (.list [.integer 2]) (.ident `T.float32),
      .assign (.variable `Y) (.call `T.empty [.pos (.list [.integer m]), .pos (.ident `T.bfloat16)]),
      .kernel [.pos (.integer m), .keyword `threads (.integer 128)] [`row] body,
      .ret (.ident `Y)
    ]⟩ }

def directLogSumExpBody (n : Nat) : List Statement :=
  [ .assign (.variable `x_f) (.call `T.alloc_fragment [.pos (.list [.integer n]), .pos (.ident `T.float32)]),
    .assign (.variable `e_f) (.call `T.alloc_fragment [.pos (.list [.integer n]), .pos (.ident `T.float32)]),
    .assign (.variable `s_f) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
    .invoke `T.copy [.pos (.index `X [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer n))]), .pos (.ident `x_f)],
    .loop [`j] `T.Parallel [.pos (.integer n)]
      [.assign (.index `e_f [.atIndex (.ident `j)])
        (.call `T.exp2 [.pos (.binary .mul (.index `x_f [.atIndex (.ident `j)]) (.index `Consts [.atIndex (.integer 0)]))])],
    .invoke `T.reduce_sum [.pos (.ident `e_f), .pos (.ident `s_f), .keyword `dim (.neg (.integer 1)), .keyword `clear (.boolean true)],
    .assign (.index `Y [.atIndex (.ident `row)])
      (.binary .mul (.call `T.log2 [.pos (.index `s_f [.atIndex (.integer 0)])]) (.index `Consts [.atIndex (.integer 1)])) ]

def stableLogSumExpPrefix (n : Nat) (reduceOp : Name := `T.reduce_sum) : List Statement :=
  [ .assign (.variable `x_f) (.call `T.alloc_fragment [.pos (.list [.integer n]), .pos (.ident `T.float32)]),
    .assign (.variable `e_f) (.call `T.alloc_fragment [.pos (.list [.integer n]), .pos (.ident `T.float32)]),
    .assign (.variable `m_f) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
    .assign (.variable `s_f) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
    .invoke `T.copy [.pos (.index `X [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer n))]), .pos (.ident `x_f)],
    .invoke `T.reduce_max [.pos (.ident `x_f), .pos (.ident `m_f), .keyword `dim (.neg (.integer 1)), .keyword `clear (.boolean true)],
    .loop [`j] `T.Parallel [.pos (.integer n)]
      [.assign (.index `e_f [.atIndex (.ident `j)])
        (.call `T.exp2 [.pos (.binary .mul
          (.binary .sub (.index `x_f [.atIndex (.ident `j)]) (.index `m_f [.atIndex (.integer 0)]))
          (.index `Consts [.atIndex (.integer 0)]))])],
    .invoke reduceOp [.pos (.ident `e_f), .pos (.ident `s_f), .keyword `dim (.neg (.integer 1)), .keyword `clear (.boolean true)] ]

def stableLogSumExpBody (n : Nat) : List Statement :=
  stableLogSumExpPrefix n `T.reduce_sum ++
  [ .assign (.index `Y [.atIndex (.ident `row)])
      (.binary .add (.index `m_f [.atIndex (.integer 0)])
        (.binary .mul (.call `T.log2 [.pos (.index `s_f [.atIndex (.integer 0)])]) (.index `Consts [.atIndex (.integer 1)]))) ]

def guardedLogSumExpTail : List Statement :=
  [ .assign (.variable `m) (.index `m_f [.atIndex (.integer 0)]),
    .assign (.variable `s) (.index `s_f [.atIndex (.integer 0)]),
    .assign (.variable `p) (.binary .mul (.ident `s)
      (.call `T.exp2 [.pos (.binary .mul (.ident `m) (.index `Consts [.atIndex (.integer 0)]))])),
    .assign (.variable `keep) (.call `T.if_then_else [.pos (.binary .ge (.ident `p) (.decimal "0.5")), .pos (.binary .le (.ident `p) (.decimal "2.0")), .pos (.boolean false)]),
    .assign (.variable `direct) (.binary .mul
      (.call `T.log2 [.pos (.call `T.if_then_else [.pos (.ident `keep), .pos (.ident `p), .pos (.decimal "1.0")])])
      (.index `Consts [.atIndex (.integer 1)])),
    .assign (.variable `split_m) (.call `T.if_then_else [.pos (.ident `keep), .pos (.decimal "0.0"), .pos (.ident `m)]),
    .assign (.variable `abs_m) (.call `T.if_then_else [.pos (.binary .lt (.ident `split_m) (.decimal "0.0")), .pos (.neg (.ident `split_m)), .pos (.ident `split_m)]),
    .assign (.variable `simplify) (.call `T.if_then_else [.pos (.binary .lt (.decimal "0.5") (.ident `abs_m)), .pos (.binary .le (.ident `abs_m) (.decimal "80.0")), .pos (.boolean false)]),
    .assign (.variable `fallback) (.binary .mul
      (.call `T.log2 [.pos (.call `T.exp2 [.pos (.binary .mul
        (.call `T.if_then_else [.pos (.ident `simplify), .pos (.decimal "0.0"), .pos (.ident `split_m)])
        (.index `Consts [.atIndex (.integer 0)]))])])
      (.index `Consts [.atIndex (.integer 1)])),
    .assign (.variable `log_em) (.call `T.if_then_else [.pos (.ident `simplify), .pos (.ident `split_m), .pos (.ident `fallback)]),
    .assign (.variable `split) (.binary .add
      (.binary .mul (.call `T.log2 [.pos (.call `T.if_then_else [.pos (.ident `keep), .pos (.decimal "1.0"), .pos (.ident `s)])])
        (.index `Consts [.atIndex (.integer 1)]))
      (.ident `log_em)),
    .assign (.index `Y [.atIndex (.ident `row)])
      (.call `T.if_then_else [.pos (.ident `keep), .pos (.ident `direct), .pos (.ident `split)]) ]

def guardedLogSumExpBody (n : Nat) : List Statement :=
  stableLogSumExpPrefix n `T.reduce_sum ++ guardedLogSumExpTail

def logSumExpMissingMaxBody (n : Nat) : List Statement :=
  stableLogSumExpPrefix n `T.reduce_sum ++
  [ .assign (.index `Y [.atIndex (.ident `row)])
      (.binary .mul (.call `T.log2 [.pos (.index `s_f [.atIndex (.integer 0)])]) (.index `Consts [.atIndex (.integer 1)])) ]

def logSumExpWrongReduceBody (n : Nat) : List Statement :=
  stableLogSumExpPrefix n `T.reduce_max ++
  [ .assign (.index `Y [.atIndex (.ident `row)])
      (.binary .add (.index `m_f [.atIndex (.integer 0)])
        (.binary .mul (.call `T.log2 [.pos (.index `s_f [.atIndex (.integer 0)])]) (.index `Consts [.atIndex (.integer 1)]))) ]

def directLogSumExpBound (m n : Nat) : Program :=
  mkLogSumExpProgram `direct_logsumexp m n (directLogSumExpBody n)

def stableLogSumExpBound (m n : Nat) : Program :=
  mkLogSumExpProgram `stable_logsumexp m n (stableLogSumExpBody n)

def guardedLogSumExpBound (m n : Nat) : Program :=
  mkLogSumExpProgram `guarded_logsumexp m n (guardedLogSumExpBody n)

def logSumExpMissingMaxBound (m n : Nat) : Program :=
  mkLogSumExpProgram `logsumexp_missing_max m n (logSumExpMissingMaxBody n)

def logSumExpWrongReduceBound (m n : Nat) : Program :=
  mkLogSumExpProgram `logsumexp_wrong_reduce m n (logSumExpWrongReduceBody n)

theorem directLogSumExpKernel_bind (m n : Nat) :
    directLogSumExpKernel.bind [(`M, .integer m), (`N, .integer n)] = .ok (directLogSumExpBound m n) := rfl

theorem stableLogSumExpKernel_bind (m n : Nat) :
    stableLogSumExpKernel.bind [(`M, .integer m), (`N, .integer n)] = .ok (stableLogSumExpBound m n) := rfl

theorem guardedLogSumExpKernel_bind (m n : Nat) :
    guardedLogSumExpKernel.bind [(`M, .integer m), (`N, .integer n)] = .ok (guardedLogSumExpBound m n) := rfl

theorem logSumExpMissingMaxKernel_bind (m n : Nat) :
    logSumExpMissingMaxKernel.bind [(`M, .integer m), (`N, .integer n)] = .ok (logSumExpMissingMaxBound m n) := rfl

theorem logSumExpWrongReduceKernel_bind (m n : Nat) :
    logSumExpWrongReduceKernel.bind [(`M, .integer m), (`N, .integer n)] = .ok (logSumExpWrongReduceBound m n) := rfl

/-! ### Fast-math theorems -/

theorem directLogSumExpKernel_fastMath : directLogSumExpKernel.fastMath = some false := rfl
theorem stableLogSumExpKernel_fastMath : stableLogSumExpKernel.fastMath = some false := rfl
theorem guardedLogSumExpKernel_fastMath : guardedLogSumExpKernel.fastMath = some false := rfl
theorem logSumExpMissingMaxKernel_fastMath : logSumExpMissingMaxKernel.fastMath = some false := rfl
theorem logSumExpWrongReduceKernel_fastMath : logSumExpWrongReduceKernel.fastMath = some false := rfl
theorem stableLogSumExpFastMathKernel_fastMath : stableLogSumExpFastMathKernel.fastMath = some true := rfl

/-! ### Symbolic `accepted = true` proofs -/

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

private theorem tma_direct_of_no_copy (p : Program) (f : Procedure)
    (hm : p.mode = .tileLang) (hd : p.definition = .direct f)
    (hno : f.body.any hasCopy = false) :
    p.tmaSourcesAccepted = true := by
  unfold Program.tmaSourcesAccepted
  rw [hm, hd]
  simp [checkProcedure, hno]

private theorem mkLogSumExpProgram_accepted (name : Name) (hname : sourceIdentifier name = true)
    (m n : Nat) (body : List Statement)
    (htma_b : body.any hasCopy = false)
    (hlaunch : launchOK .tileLang [] (.kernel [.pos (.integer m), .keyword `threads (.integer 128)] [`row] body) = true)
    (hempty : stmtCallsEmpty (.kernel [.pos (.integer m), .keyword `threads (.integer 128)] [`row] body) = false)
    (hcount : List.count `Y (assignedNames (.kernel [.pos (.integer m), .keyword `threads (.integer 128)] [`row] body)) = 0) :
    (mkLogSumExpProgram name m n body).accepted = true := by
  have htma : (mkLogSumExpProgram name m n body).tmaSourcesAccepted = true := by
    apply tma_direct_of_no_copy _ _ rfl rfl
    simp [hasCopy, htma_b]
  have hnc : (mkLogSumExpProgram name m n body).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  unfold Program.accepted
  rw [htma, hnc]
  simp only [mkLogSumExpProgram, optionsOK, parametersOK, directOK, staticOK, valueOK, argOK,
    callAllowed_empty_bf16, hlaunch, hempty, stmtCallsEmpty, callsEmpty, argCallsEmpty,
    List.takeWhile, List.length, List.drop, List.all, List.any, List.attach, List.attachWith,
    List.pmap, List.filterMap, List.flatMap, List.map, List.flatten, List.mapM,
    List.append_eq, List.count_append, hcount,
    Bool.and_true, Bool.true_and, Bool.or_false, Bool.not_false, Id.run, Pure.pure,
    hname, show sourceIdentifier `X = true from rfl, show sourceIdentifier `Consts = true from rfl,
    show sourceIdentifier `Y = true from rfl, show sourceValueName `T.float32 = true from rfl,
    show sourceValueName `T.bfloat16 = true from rfl]
  simp only [assignedNames, List.count_cons, List.count_nil]
  with_unfolding_all rfl

private theorem prefix_stmts_ok (n : Nat) (op : Name)
    (hop : op = `T.reduce_sum ∨ op = `T.reduce_max) :
    (stableLogSumExpPrefix n op).all (fun s => topAllocationOK .tileLang [] s || statementOK .tileLang [] true s) = true := by
  rcases hop with rfl | rfl <;>
    simp only [stableLogSumExpPrefix, statementOK, topAllocationOK, placeOK, valueOK, argOK, indexOK,
      callAllowed_allocFrag_fp32, callAllowed_copy_slice, callAllowed_par, loopBinders_par,
      List.length, List.all, List.attach, List.attachWith, List.pmap,
      Bool.and_true, Bool.true_and, Bool.false_or] <;>
    with_unfolding_all rfl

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

theorem directLogSumExpBound_accepted (m n : Nat) : (directLogSumExpBound m n).accepted = true := by
  apply mkLogSumExpProgram_accepted `direct_logsumexp (by decide) m n (directLogSumExpBody n)
  · simp [directLogSumExpBody, hasCopy]
  · apply launchOK_of_body m _ (by simp [directLogSumExpBody])
    simp only [directLogSumExpBody, statementOK, topAllocationOK, placeOK, valueOK, argOK,
      indexOK, callAllowed_allocFrag_fp32, callAllowed_copy_slice, callAllowed_par,
      loopBinders_par, List.length, List.all, List.attach, List.attachWith, List.pmap,
      Bool.and_true, Bool.true_and, Bool.false_or]
    with_unfolding_all rfl
  · simp [directLogSumExpBody, stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty]
  · simp [directLogSumExpBody, assignedNames]

theorem stableLogSumExpBound_accepted (m n : Nat) : (stableLogSumExpBound m n).accepted = true := by
  have hp := prefix_stmts_ok n `T.reduce_sum (Or.inl rfl)
  apply mkLogSumExpProgram_accepted `stable_logsumexp (by decide) m n (stableLogSumExpBody n)
  · simp [stableLogSumExpBody, stableLogSumExpPrefix, hasCopy]
  · apply launchOK_of_body m _ (by simp [stableLogSumExpBody, stableLogSumExpPrefix])
    rw [stableLogSumExpBody, List.all_append, hp, Bool.true_and]
    with_unfolding_all rfl
  · simp [stableLogSumExpBody, stableLogSumExpPrefix, stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty]
  · simp [stableLogSumExpBody, stableLogSumExpPrefix, assignedNames]

theorem guardedLogSumExpBound_accepted (m n : Nat) : (guardedLogSumExpBound m n).accepted = true := by
  have hp := prefix_stmts_ok n `T.reduce_sum (Or.inl rfl)
  apply mkLogSumExpProgram_accepted `guarded_logsumexp (by decide) m n (guardedLogSumExpBody n)
  · simp [guardedLogSumExpBody, stableLogSumExpPrefix, guardedLogSumExpTail, hasCopy]
  · apply launchOK_of_body m _ (by simp [guardedLogSumExpBody, stableLogSumExpPrefix])
    rw [guardedLogSumExpBody, List.all_append, hp, Bool.true_and]
    with_unfolding_all rfl
  · simp [guardedLogSumExpBody, stableLogSumExpPrefix, guardedLogSumExpTail, stmtCallsEmpty,
      callsEmpty, argCallsEmpty, indexCallsEmpty]
  · simp [guardedLogSumExpBody, stableLogSumExpPrefix, guardedLogSumExpTail, assignedNames]

theorem logSumExpMissingMaxBound_accepted (m n : Nat) : (logSumExpMissingMaxBound m n).accepted = true := by
  have hp := prefix_stmts_ok n `T.reduce_sum (Or.inl rfl)
  apply mkLogSumExpProgram_accepted `logsumexp_missing_max (by decide) m n (logSumExpMissingMaxBody n)
  · simp [logSumExpMissingMaxBody, stableLogSumExpPrefix, hasCopy]
  · apply launchOK_of_body m _ (by simp [logSumExpMissingMaxBody, stableLogSumExpPrefix])
    rw [logSumExpMissingMaxBody, List.all_append, hp, Bool.true_and]
    with_unfolding_all rfl
  · simp [logSumExpMissingMaxBody, stableLogSumExpPrefix, stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty]
  · simp [logSumExpMissingMaxBody, stableLogSumExpPrefix, assignedNames]

theorem logSumExpWrongReduceBound_accepted (m n : Nat) : (logSumExpWrongReduceBound m n).accepted = true := by
  have hp := prefix_stmts_ok n `T.reduce_max (Or.inr rfl)
  apply mkLogSumExpProgram_accepted `logsumexp_wrong_reduce (by decide) m n (logSumExpWrongReduceBody n)
  · simp [logSumExpWrongReduceBody, stableLogSumExpPrefix, hasCopy]
  · apply launchOK_of_body m _ (by simp [logSumExpWrongReduceBody, stableLogSumExpPrefix])
    rw [logSumExpWrongReduceBody, List.all_append, hp, Bool.true_and]
    with_unfolding_all rfl
  · simp [logSumExpWrongReduceBody, stableLogSumExpPrefix, stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty]
  · simp [logSumExpWrongReduceBody, stableLogSumExpPrefix, assignedNames]

end AcceptedProofs

/-! ### Allocations, A3.6 `tileOps`, and A3.5 `loops` theorems -/

theorem stableLogSumExpBound_allocations (m n : Nat) :
    (stableLogSumExpBound m n).allocations = .ok [
      ⟨`x_f, .fragment (.list [.integer n]) (.ident `T.float32)⟩,
      ⟨`e_f, .fragment (.list [.integer n]) (.ident `T.float32)⟩,
      ⟨`m_f, .fragment (.list [.integer 1]) (.ident `T.float32)⟩,
      ⟨`s_f, .fragment (.list [.integer 1]) (.ident `T.float32)⟩
    ] := rfl

private theorem tileOp_copy (src dst : Value) :
    Statement.tileOp (.invoke `T.copy [.pos src, .pos dst]) =
      .ok ⟨`T.copy, [(`src, some src), (`dst, some dst)]⟩ := rfl

private theorem tileOp_reduce_max (buf out : Value) :
    Statement.tileOp (.invoke `T.reduce_max [.pos buf, .pos out, .keyword `dim (.neg (.integer 1)), .keyword `clear (.boolean true)]) =
      .ok ⟨`T.reduce_max, [(`buffer, some buf), (`out, some out), (`dim, some (.neg (.integer 1))), (`clear, some (.boolean true))]⟩ := rfl

private theorem tileOp_reduce_sum (buf out : Value) :
    Statement.tileOp (.invoke `T.reduce_sum [.pos buf, .pos out, .keyword `dim (.neg (.integer 1)), .keyword `clear (.boolean true)]) =
      .ok ⟨`T.reduce_sum, [(`buffer, some buf), (`out, some out), (`dim, some (.neg (.integer 1))), (`clear, some (.boolean true))]⟩ := rfl

private theorem loopForm_parallel (v : Name) (bound : Value) (body : List Statement) :
    Statement.loopForm (.loop [v] `T.Parallel [.pos bound] body) =
      .ok ⟨.parallel, [⟨v, .integer 0, bound, .integer 1⟩], body⟩ := rfl

theorem stableLogSumExpBound_tileOps (m n : Nat) :
    (stableLogSumExpBound m n).tileOps = .ok [
      ⟨`T.copy, [(`src, some (.index `X [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer n))])),
                 (`dst, some (.ident `x_f))]⟩,
      ⟨`T.reduce_max, [(`buffer, some (.ident `x_f)), (`out, some (.ident `m_f)),
                       (`dim, some (.neg (.integer 1))), (`clear, some (.boolean true))]⟩,
      ⟨`T.reduce_sum, [(`buffer, some (.ident `e_f)), (`out, some (.ident `s_f)),
                       (`dim, some (.neg (.integer 1))), (`clear, some (.boolean true))]⟩
    ] := by
  unfold Program.tileOps
  rw [stableLogSumExpBound_accepted m n]
  simp [stableLogSumExpBound, mkLogSumExpProgram, stableLogSumExpBody, stableLogSumExpPrefix,
    Statement.tileOps, tileSignature?, tileOp_copy, tileOp_reduce_max, tileOp_reduce_sum]
  rfl

def stableLogSumExpParallelHook (n : Nat) : ParallelObligation :=
  ⟨[⟨`j, .integer 0, .integer n, .integer 1⟩],
   [.assign (.index `e_f [.atIndex (.ident `j)])
     (.call `T.exp2 [.pos (.binary .mul
       (.binary .sub (.index `x_f [.atIndex (.ident `j)]) (.index `m_f [.atIndex (.integer 0)]))
       (.index `Consts [.atIndex (.integer 0)]))]) ]⟩

theorem stableLogSumExpBound_loops (m n : Nat) :
    ((stableLogSumExpBound m n).loops.map fun ls => ls.map (·.parallelObligation?)) =
      .ok [some (stableLogSumExpParallelHook n)] := by
  unfold Program.loops
  rw [stableLogSumExpBound_accepted m n]
  simp [stableLogSumExpBound, mkLogSumExpProgram, stableLogSumExpBody, stableLogSumExpPrefix,
    Statement.loops, loopForm_parallel, LoopForm.parallelObligation?, stableLogSumExpParallelHook]
  rfl

theorem guardedLogSumExpBound_tileOps (m n : Nat) :
    (guardedLogSumExpBound m n).tileOps = .ok [
      ⟨`T.copy, [(`src, some (.index `X [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer n))])),
                 (`dst, some (.ident `x_f))]⟩,
      ⟨`T.reduce_max, [(`buffer, some (.ident `x_f)), (`out, some (.ident `m_f)),
                       (`dim, some (.neg (.integer 1))), (`clear, some (.boolean true))]⟩,
      ⟨`T.reduce_sum, [(`buffer, some (.ident `e_f)), (`out, some (.ident `s_f)),
                       (`dim, some (.neg (.integer 1))), (`clear, some (.boolean true))]⟩
    ] := by
  unfold Program.tileOps
  rw [guardedLogSumExpBound_accepted m n]
  simp [guardedLogSumExpBound, mkLogSumExpProgram, guardedLogSumExpBody, stableLogSumExpPrefix,
    guardedLogSumExpTail, Statement.tileOps, tileSignature?, tileOp_copy, tileOp_reduce_max, tileOp_reduce_sum]
  rfl

#guard directLogSumExpKernel.accepted
#guard stableLogSumExpKernel.accepted
#guard guardedLogSumExpKernel.accepted
#guard logSumExpMissingMaxKernel.accepted
#guard logSumExpWrongReduceKernel.accepted
#guard stableLogSumExpFastMathKernel.accepted

#axiomsClean directLogSumExpKernel_bind
#axiomsClean stableLogSumExpKernel_bind
#axiomsClean guardedLogSumExpKernel_bind
#axiomsClean logSumExpMissingMaxKernel_bind
#axiomsClean logSumExpWrongReduceKernel_bind
#axiomsClean directLogSumExpBound_accepted
#axiomsClean stableLogSumExpBound_accepted
#axiomsClean guardedLogSumExpBound_accepted
#axiomsClean logSumExpMissingMaxBound_accepted
#axiomsClean logSumExpWrongReduceBound_accepted
#axiomsClean stableLogSumExpBound_allocations
#axiomsClean stableLogSumExpBound_tileOps
#axiomsClean stableLogSumExpBound_loops
#axiomsClean guardedLogSumExpBound_tileOps

#guard_msgs (drop info) in
#print_trust_assumptions stableLogSumExpKernel_bind
#guard_msgs (drop info) in
#print_trust_assumptions guardedLogSumExpKernel_bind
#guard_msgs (drop info) in
#print_trust_assumptions stableLogSumExpBound_tileOps

end VeriTile.Bench.TileLang.Examples.LogSumExp
