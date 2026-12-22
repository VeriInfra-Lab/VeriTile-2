import VeriTile.TileLang
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Native TileLang quotations for AdamUpdateGridLaunch (Lion update, #2585, Part A),
matching `bench/tilelang/examples/adam_update/kernels.py` and the Triton specification
under `bench/examples/AdamUpdateGridLaunch/`.

Kernels:
1. `adamUpdateKernel` (`adam_update`): in-place Lion update on `P` and `ExpAvg` (with
   returned mirror `POut`) guarded on `i < N`, hyperparameters `[lr, wd, beta1, beta2]`
   in `Params : T.Tensor([4], T.float32)`.
2. `adamUpdateCommutedKernel` (`adam_update_commuted`): commutes only the final momentum
   addition to `grad + diff * beta2`, matching Triton's `commuted_update`.
3. `adamUpdateWrongSignKernel` (`adam_update_wrong_sign`, negative control): flips
   `-lr` and `lr` in the Lion sign step.
4. `adamUpdateUnmaskedKernel` (`adam_update_unmasked`, negative control): drops the
   `i < N` store guard, overwriting inactive tail cells `N ≤ i < M`.

Every kernel disables fast math (`TL_ENABLE_FAST_MATH: False`), satisfies `accepted = true`,
and specializes symbolically via `Program.bind`. -/
namespace VeriTile.Bench.TileLang.Examples.AdamUpdate
open VeriTile.TileLang

def adamUpdateKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def adam_update(P, Grad, ExpAvg, Params, M, N): {
    P: T.Tensor([M], T.float32);
    Grad: T.Tensor([N], T.float32);
    ExpAvg: T.Tensor([M], T.float32);
    Params: T.Tensor([4], T.float32);
    POut = T.empty([M], T.float32);
    with T.Kernel(M, threads=1) as i: {
      lr = Params[0];
      wd = Params[1];
      beta1 = Params[2];
      beta2 = Params[3];
      p = T.if_then_else(i < N, P[i], 0.0);
      grad = T.if_then_else(i < N, Grad[i], 0.0);
      exp_avg = T.if_then_else(i < N, ExpAvg[i], 0.0);
      p_decayed = p * (1.0 - lr * wd);
      diff = exp_avg - grad;
      update = diff * beta1 + grad;
      step = T.if_then_else(update != 0.0, T.if_then_else(update > 0.0, -lr, lr), 0.0);
      p_new = p_decayed + step;
      exp_avg_new = diff * beta2 + grad;
      p_out = T.if_then_else(i < N, p_new, P[i]);
      exp_avg_out = T.if_then_else(i < N, exp_avg_new, ExpAvg[i]);
      P[i] = p_out;
      ExpAvg[i] = exp_avg_out;
      POut[i] = p_out
    };
    return POut
  }
}

def adamUpdateCommutedKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def adam_update_commuted(P, Grad, ExpAvg, Params, M, N): {
    P: T.Tensor([M], T.float32);
    Grad: T.Tensor([N], T.float32);
    ExpAvg: T.Tensor([M], T.float32);
    Params: T.Tensor([4], T.float32);
    POut = T.empty([M], T.float32);
    with T.Kernel(M, threads=1) as i: {
      lr = Params[0];
      wd = Params[1];
      beta1 = Params[2];
      beta2 = Params[3];
      p = T.if_then_else(i < N, P[i], 0.0);
      grad = T.if_then_else(i < N, Grad[i], 0.0);
      exp_avg = T.if_then_else(i < N, ExpAvg[i], 0.0);
      p_decayed = p * (1.0 - lr * wd);
      diff = exp_avg - grad;
      update = diff * beta1 + grad;
      step = T.if_then_else(update != 0.0, T.if_then_else(update > 0.0, -lr, lr), 0.0);
      p_new = p_decayed + step;
      exp_avg_new = grad + diff * beta2;
      p_out = T.if_then_else(i < N, p_new, P[i]);
      exp_avg_out = T.if_then_else(i < N, exp_avg_new, ExpAvg[i]);
      P[i] = p_out;
      ExpAvg[i] = exp_avg_out;
      POut[i] = p_out
    };
    return POut
  }
}

def adamUpdateWrongSignKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def adam_update_wrong_sign(P, Grad, ExpAvg, Params, M, N): {
    P: T.Tensor([M], T.float32);
    Grad: T.Tensor([N], T.float32);
    ExpAvg: T.Tensor([M], T.float32);
    Params: T.Tensor([4], T.float32);
    POut = T.empty([M], T.float32);
    with T.Kernel(M, threads=1) as i: {
      lr = Params[0];
      wd = Params[1];
      beta1 = Params[2];
      beta2 = Params[3];
      p = T.if_then_else(i < N, P[i], 0.0);
      grad = T.if_then_else(i < N, Grad[i], 0.0);
      exp_avg = T.if_then_else(i < N, ExpAvg[i], 0.0);
      p_decayed = p * (1.0 - lr * wd);
      diff = exp_avg - grad;
      update = diff * beta1 + grad;
      step = T.if_then_else(update != 0.0, T.if_then_else(update > 0.0, lr, -lr), 0.0);
      p_new = p_decayed + step;
      exp_avg_new = diff * beta2 + grad;
      p_out = T.if_then_else(i < N, p_new, P[i]);
      exp_avg_out = T.if_then_else(i < N, exp_avg_new, ExpAvg[i]);
      P[i] = p_out;
      ExpAvg[i] = exp_avg_out;
      POut[i] = p_out
    };
    return POut
  }
}

def adamUpdateUnmaskedKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def adam_update_unmasked(P, Grad, ExpAvg, Params, M, N): {
    P: T.Tensor([M], T.float32);
    Grad: T.Tensor([N], T.float32);
    ExpAvg: T.Tensor([M], T.float32);
    Params: T.Tensor([4], T.float32);
    POut = T.empty([M], T.float32);
    with T.Kernel(M, threads=1) as i: {
      lr = Params[0];
      wd = Params[1];
      beta1 = Params[2];
      beta2 = Params[3];
      p = T.if_then_else(i < N, P[i], 0.0);
      grad = T.if_then_else(i < N, Grad[i], 0.0);
      exp_avg = T.if_then_else(i < N, ExpAvg[i], 0.0);
      p_decayed = p * (1.0 - lr * wd);
      diff = exp_avg - grad;
      update = diff * beta1 + grad;
      step = T.if_then_else(update != 0.0, T.if_then_else(update > 0.0, -lr, lr), 0.0);
      p_new = p_decayed + step;
      exp_avg_new = diff * beta2 + grad;
      P[i] = p_new;
      ExpAvg[i] = exp_avg_new;
      POut[i] = p_new
    };
    return POut
  }
}

/-! ### Explicit device bodies and bound programs -/

def adamCommonPrefix (n : Nat) : List Statement :=
  let cond : Value := .binary .lt (.ident `i) (.integer n)
  [.assign (.variable `lr) (.index `Params [.atIndex (.integer 0)]),
   .assign (.variable `wd) (.index `Params [.atIndex (.integer 1)]),
   .assign (.variable `beta1) (.index `Params [.atIndex (.integer 2)]),
   .assign (.variable `beta2) (.index `Params [.atIndex (.integer 3)]),
   .assign (.variable `p) (.call `T.if_then_else [.pos cond, .pos (.index `P [.atIndex (.ident `i)]), .pos (.decimal "0.0")]),
   .assign (.variable `grad) (.call `T.if_then_else [.pos cond, .pos (.index `Grad [.atIndex (.ident `i)]), .pos (.decimal "0.0")]),
   .assign (.variable `exp_avg) (.call `T.if_then_else [.pos cond, .pos (.index `ExpAvg [.atIndex (.ident `i)]), .pos (.decimal "0.0")]),
   .assign (.variable `p_decayed) (.binary .mul (.ident `p) (.binary .sub (.decimal "1.0") (.binary .mul (.ident `lr) (.ident `wd)))),
   .assign (.variable `diff) (.binary .sub (.ident `exp_avg) (.ident `grad)),
   .assign (.variable `update) (.binary .add (.binary .mul (.ident `diff) (.ident `beta1)) (.ident `grad))]

def adamStepExpr (wrongSign : Bool := false) : Value :=
  let inner : Value :=
    if wrongSign then
      .call `T.if_then_else [.pos (.binary .gt (.ident `update) (.decimal "0.0")), .pos (.ident `lr), .pos (.neg (.ident `lr))]
    else
      .call `T.if_then_else [.pos (.binary .gt (.ident `update) (.decimal "0.0")), .pos (.neg (.ident `lr)), .pos (.ident `lr)]
  .call `T.if_then_else [.pos (.binary .ne (.ident `update) (.decimal "0.0")), .pos inner, .pos (.decimal "0.0")]

def adamUpdateBody (n : Nat) : List Statement :=
  let cond : Value := .binary .lt (.ident `i) (.integer n)
  adamCommonPrefix n ++ [
    .assign (.variable `step) (adamStepExpr false),
    .assign (.variable `p_new) (.binary .add (.ident `p_decayed) (.ident `step)),
    .assign (.variable `exp_avg_new) (.binary .add (.binary .mul (.ident `diff) (.ident `beta2)) (.ident `grad)),
    .assign (.variable `p_out) (.call `T.if_then_else [.pos cond, .pos (.ident `p_new), .pos (.index `P [.atIndex (.ident `i)])]),
    .assign (.variable `exp_avg_out) (.call `T.if_then_else [.pos cond, .pos (.ident `exp_avg_new), .pos (.index `ExpAvg [.atIndex (.ident `i)])]),
    .assign (.index `P [.atIndex (.ident `i)]) (.ident `p_out),
    .assign (.index `ExpAvg [.atIndex (.ident `i)]) (.ident `exp_avg_out),
    .assign (.index `POut [.atIndex (.ident `i)]) (.ident `p_out)
  ]

def adamUpdateCommutedBody (n : Nat) : List Statement :=
  let cond : Value := .binary .lt (.ident `i) (.integer n)
  adamCommonPrefix n ++ [
    .assign (.variable `step) (adamStepExpr false),
    .assign (.variable `p_new) (.binary .add (.ident `p_decayed) (.ident `step)),
    .assign (.variable `exp_avg_new) (.binary .add (.ident `grad) (.binary .mul (.ident `diff) (.ident `beta2))),
    .assign (.variable `p_out) (.call `T.if_then_else [.pos cond, .pos (.ident `p_new), .pos (.index `P [.atIndex (.ident `i)])]),
    .assign (.variable `exp_avg_out) (.call `T.if_then_else [.pos cond, .pos (.ident `exp_avg_new), .pos (.index `ExpAvg [.atIndex (.ident `i)])]),
    .assign (.index `P [.atIndex (.ident `i)]) (.ident `p_out),
    .assign (.index `ExpAvg [.atIndex (.ident `i)]) (.ident `exp_avg_out),
    .assign (.index `POut [.atIndex (.ident `i)]) (.ident `p_out)
  ]

def adamUpdateWrongSignBody (n : Nat) : List Statement :=
  let cond : Value := .binary .lt (.ident `i) (.integer n)
  adamCommonPrefix n ++ [
    .assign (.variable `step) (adamStepExpr true),
    .assign (.variable `p_new) (.binary .add (.ident `p_decayed) (.ident `step)),
    .assign (.variable `exp_avg_new) (.binary .add (.binary .mul (.ident `diff) (.ident `beta2)) (.ident `grad)),
    .assign (.variable `p_out) (.call `T.if_then_else [.pos cond, .pos (.ident `p_new), .pos (.index `P [.atIndex (.ident `i)])]),
    .assign (.variable `exp_avg_out) (.call `T.if_then_else [.pos cond, .pos (.ident `exp_avg_new), .pos (.index `ExpAvg [.atIndex (.ident `i)])]),
    .assign (.index `P [.atIndex (.ident `i)]) (.ident `p_out),
    .assign (.index `ExpAvg [.atIndex (.ident `i)]) (.ident `exp_avg_out),
    .assign (.index `POut [.atIndex (.ident `i)]) (.ident `p_out)
  ]

def adamUpdateUnmaskedBody (n : Nat) : List Statement :=
  adamCommonPrefix n ++ [
    .assign (.variable `step) (adamStepExpr false),
    .assign (.variable `p_new) (.binary .add (.ident `p_decayed) (.ident `step)),
    .assign (.variable `exp_avg_new) (.binary .add (.binary .mul (.ident `diff) (.ident `beta2)) (.ident `grad)),
    .assign (.index `P [.atIndex (.ident `i)]) (.ident `p_new),
    .assign (.index `ExpAvg [.atIndex (.ident `i)]) (.ident `exp_avg_new),
    .assign (.index `POut [.atIndex (.ident `i)]) (.ident `p_new)
  ]

def adamUpdateBound (m n : Nat) : Program :=
  { adamUpdateKernel with
    definition := .direct {
      name := `adam_update
      params := [.required `P, .required `Grad, .required `ExpAvg, .required `Params]
      body := [
        .annotate `P (.list [.integer m]) (.ident `T.float32),
        .annotate `Grad (.list [.integer n]) (.ident `T.float32),
        .annotate `ExpAvg (.list [.integer m]) (.ident `T.float32),
        .annotate `Params (.list [.integer 4]) (.ident `T.float32),
        .assign (.variable `POut) (.call `T.empty [.pos (.list [.integer m]), .pos (.ident `T.float32)]),
        .kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i] (adamUpdateBody n),
        .ret (.ident `POut)
      ]
    } }

def adamUpdateCommutedBound (m n : Nat) : Program :=
  { adamUpdateCommutedKernel with
    definition := .direct {
      name := `adam_update_commuted
      params := [.required `P, .required `Grad, .required `ExpAvg, .required `Params]
      body := [
        .annotate `P (.list [.integer m]) (.ident `T.float32),
        .annotate `Grad (.list [.integer n]) (.ident `T.float32),
        .annotate `ExpAvg (.list [.integer m]) (.ident `T.float32),
        .annotate `Params (.list [.integer 4]) (.ident `T.float32),
        .assign (.variable `POut) (.call `T.empty [.pos (.list [.integer m]), .pos (.ident `T.float32)]),
        .kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i] (adamUpdateCommutedBody n),
        .ret (.ident `POut)
      ]
    } }

def adamUpdateWrongSignBound (m n : Nat) : Program :=
  { adamUpdateWrongSignKernel with
    definition := .direct {
      name := `adam_update_wrong_sign
      params := [.required `P, .required `Grad, .required `ExpAvg, .required `Params]
      body := [
        .annotate `P (.list [.integer m]) (.ident `T.float32),
        .annotate `Grad (.list [.integer n]) (.ident `T.float32),
        .annotate `ExpAvg (.list [.integer m]) (.ident `T.float32),
        .annotate `Params (.list [.integer 4]) (.ident `T.float32),
        .assign (.variable `POut) (.call `T.empty [.pos (.list [.integer m]), .pos (.ident `T.float32)]),
        .kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i] (adamUpdateWrongSignBody n),
        .ret (.ident `POut)
      ]
    } }

def adamUpdateUnmaskedBound (m n : Nat) : Program :=
  { adamUpdateUnmaskedKernel with
    definition := .direct {
      name := `adam_update_unmasked
      params := [.required `P, .required `Grad, .required `ExpAvg, .required `Params]
      body := [
        .annotate `P (.list [.integer m]) (.ident `T.float32),
        .annotate `Grad (.list [.integer n]) (.ident `T.float32),
        .annotate `ExpAvg (.list [.integer m]) (.ident `T.float32),
        .annotate `Params (.list [.integer 4]) (.ident `T.float32),
        .assign (.variable `POut) (.call `T.empty [.pos (.list [.integer m]), .pos (.ident `T.float32)]),
        .kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i] (adamUpdateUnmaskedBody n),
        .ret (.ident `POut)
      ]
    } }

/-! ### Structural `Program.bind`, admission, and fast-math theorems -/

theorem adamUpdateKernel_bind (m n : Nat) :
    adamUpdateKernel.bind [(`M, .integer m), (`N, .integer n)] =
      .ok (adamUpdateBound m n) := rfl

theorem adamUpdateCommutedKernel_bind (m n : Nat) :
    adamUpdateCommutedKernel.bind [(`M, .integer m), (`N, .integer n)] =
      .ok (adamUpdateCommutedBound m n) := rfl

theorem adamUpdateWrongSignKernel_bind (m n : Nat) :
    adamUpdateWrongSignKernel.bind [(`M, .integer m), (`N, .integer n)] =
      .ok (adamUpdateWrongSignBound m n) := rfl

theorem adamUpdateUnmaskedKernel_bind (m n : Nat) :
    adamUpdateUnmaskedKernel.bind [(`M, .integer m), (`N, .integer n)] =
      .ok (adamUpdateUnmaskedBound m n) := rfl

#guard adamUpdateKernel.accepted
#guard adamUpdateCommutedKernel.accepted
#guard adamUpdateWrongSignKernel.accepted
#guard adamUpdateUnmaskedKernel.accepted

#guard adamUpdateKernel.fastMath == some false
#guard adamUpdateCommutedKernel.fastMath == some false
#guard adamUpdateWrongSignKernel.fastMath == some false
#guard adamUpdateUnmaskedKernel.fastMath == some false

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

private theorem fits_grid1 (v : Value) (t : Nat) :
    fits [.pos v, .keyword `threads (.integer t)] 1 [`threads] = true := rfl

private theorem adamCommonPrefix_noEmpty (n : Nat) :
    (adamCommonPrefix n).any stmtCallsEmpty = false := by
  simp [adamCommonPrefix, stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty]

private theorem adamCommonPrefix_hasCopy (n : Nat) :
    (adamCommonPrefix n).any hasCopy = false := by
  simp [adamCommonPrefix, hasCopy]

theorem adamUpdateBound_accepted (m n : Nat) :
    (adamUpdateBound m n).accepted = Bool.true := by
  have htma : (adamUpdateBound m n).tmaSourcesAccepted = true := by
    apply tma_direct_of_no_copy _ _ rfl rfl
    simp [adamUpdateBody, adamCommonPrefix_hasCopy, hasCopy]
  have hnc : (adamUpdateBound m n).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have h1 : launchOK .tileLang []
      (.kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i] (adamUpdateBody n)) = true := by
    simp only [adamUpdateBody, adamCommonPrefix, launchOK, statementOK, topAllocationOK, placeOK,
      valueOK, argOK, adamStepExpr, callAllowed_ite3, valueOK_cond_lt, fits_grid1,
      List.length_singleton, List.all, List.attach, List.attachWith, List.pmap,
      List.cons_append, List.nil_append, Bool.and_true, Bool.true_and, Bool.or_true]
    with_unfolding_all rfl
  have hno : stmtCallsEmpty
      (.kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i] (adamUpdateBody n)) = false := by
    simp [adamUpdateBody, adamCommonPrefix_noEmpty, adamStepExpr, stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty]
  have hasg : assignedNames
      (.kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i] (adamUpdateBody n)) =
      [`i, `lr, `wd, `beta1, `beta2, `p, `grad, `exp_avg, `p_decayed, `diff, `update, `step, `p_new, `exp_avg_new, `p_out, `exp_avg_out] := by
    simp [adamUpdateBody, adamCommonPrefix, assignedNames]
  unfold Program.accepted
  rw [htma, hnc]
  simp only [adamUpdateBound, adamUpdateKernel, optionsOK, parametersOK, directOK, staticOK,
    valueOK, argOK, callAllowed_empty_fp32, h1, hno, hasg, stmtCallsEmpty, callsEmpty,
    argCallsEmpty, List.takeWhile, List.length, List.drop, List.all, List.any, List.attach,
    List.attachWith, List.pmap, List.filterMap, List.flatMap, List.map, List.flatten, List.mapM,
    assignedNames, Bool.and_true, Bool.true_and, Bool.or_false, Bool.not_false,
    Id.run, Pure.pure, show sourceIdentifier `P = true from rfl,
    show sourceIdentifier `Grad = true from rfl, show sourceIdentifier `ExpAvg = true from rfl,
    show sourceIdentifier `Params = true from rfl, show sourceIdentifier `POut = true from rfl,
    show sourceValueName `T.float32 = true from rfl]
  with_unfolding_all rfl

theorem adamUpdateCommutedBound_accepted (m n : Nat) :
    (adamUpdateCommutedBound m n).accepted = Bool.true := by
  have htma : (adamUpdateCommutedBound m n).tmaSourcesAccepted = true := by
    apply tma_direct_of_no_copy _ _ rfl rfl
    simp [adamUpdateCommutedBody, adamCommonPrefix_hasCopy, hasCopy]
  have hnc : (adamUpdateCommutedBound m n).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have h1 : launchOK .tileLang []
      (.kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i] (adamUpdateCommutedBody n)) = true := by
    simp only [adamUpdateCommutedBody, adamCommonPrefix, launchOK, statementOK, topAllocationOK, placeOK,
      valueOK, argOK, adamStepExpr, callAllowed_ite3, valueOK_cond_lt, fits_grid1,
      List.length_singleton, List.all, List.attach, List.attachWith, List.pmap,
      List.cons_append, List.nil_append, Bool.and_true, Bool.true_and, Bool.or_true]
    with_unfolding_all rfl
  have hno : stmtCallsEmpty
      (.kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i] (adamUpdateCommutedBody n)) = false := by
    simp [adamUpdateCommutedBody, adamCommonPrefix_noEmpty, adamStepExpr, stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty]
  have hasg : assignedNames
      (.kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i] (adamUpdateCommutedBody n)) =
      [`i, `lr, `wd, `beta1, `beta2, `p, `grad, `exp_avg, `p_decayed, `diff, `update, `step, `p_new, `exp_avg_new, `p_out, `exp_avg_out] := by
    simp [adamUpdateCommutedBody, adamCommonPrefix, assignedNames]
  unfold Program.accepted
  rw [htma, hnc]
  simp only [adamUpdateCommutedBound, adamUpdateCommutedKernel, optionsOK, parametersOK, directOK, staticOK,
    valueOK, argOK, callAllowed_empty_fp32, h1, hno, hasg, stmtCallsEmpty, callsEmpty,
    argCallsEmpty, List.takeWhile, List.length, List.drop, List.all, List.any, List.attach,
    List.attachWith, List.pmap, List.filterMap, List.flatMap, List.map, List.flatten, List.mapM,
    assignedNames, Bool.and_true, Bool.true_and, Bool.or_false, Bool.not_false,
    Id.run, Pure.pure, show sourceIdentifier `P = true from rfl,
    show sourceIdentifier `Grad = true from rfl, show sourceIdentifier `ExpAvg = true from rfl,
    show sourceIdentifier `Params = true from rfl, show sourceIdentifier `POut = true from rfl,
    show sourceValueName `T.float32 = true from rfl]
  with_unfolding_all rfl

theorem adamUpdateWrongSignBound_accepted (m n : Nat) :
    (adamUpdateWrongSignBound m n).accepted = Bool.true := by
  have htma : (adamUpdateWrongSignBound m n).tmaSourcesAccepted = true := by
    apply tma_direct_of_no_copy _ _ rfl rfl
    simp [adamUpdateWrongSignBody, adamCommonPrefix_hasCopy, hasCopy]
  have hnc : (adamUpdateWrongSignBound m n).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have h1 : launchOK .tileLang []
      (.kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i] (adamUpdateWrongSignBody n)) = true := by
    simp only [adamUpdateWrongSignBody, adamCommonPrefix, launchOK, statementOK, topAllocationOK, placeOK,
      valueOK, argOK, adamStepExpr, callAllowed_ite3, valueOK_cond_lt, fits_grid1,
      List.length_singleton, List.all, List.attach, List.attachWith, List.pmap,
      List.cons_append, List.nil_append, Bool.and_true, Bool.true_and, Bool.or_true]
    with_unfolding_all rfl
  have hno : stmtCallsEmpty
      (.kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i] (adamUpdateWrongSignBody n)) = false := by
    simp [adamUpdateWrongSignBody, adamCommonPrefix_noEmpty, adamStepExpr, stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty]
  have hasg : assignedNames
      (.kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i] (adamUpdateWrongSignBody n)) =
      [`i, `lr, `wd, `beta1, `beta2, `p, `grad, `exp_avg, `p_decayed, `diff, `update, `step, `p_new, `exp_avg_new, `p_out, `exp_avg_out] := by
    simp [adamUpdateWrongSignBody, adamCommonPrefix, assignedNames]
  unfold Program.accepted
  rw [htma, hnc]
  simp only [adamUpdateWrongSignBound, adamUpdateWrongSignKernel, optionsOK, parametersOK, directOK, staticOK,
    valueOK, argOK, callAllowed_empty_fp32, h1, hno, hasg, stmtCallsEmpty, callsEmpty,
    argCallsEmpty, List.takeWhile, List.length, List.drop, List.all, List.any, List.attach,
    List.attachWith, List.pmap, List.filterMap, List.flatMap, List.map, List.flatten, List.mapM,
    assignedNames, Bool.and_true, Bool.true_and, Bool.or_false, Bool.not_false,
    Id.run, Pure.pure, show sourceIdentifier `P = true from rfl,
    show sourceIdentifier `Grad = true from rfl, show sourceIdentifier `ExpAvg = true from rfl,
    show sourceIdentifier `Params = true from rfl, show sourceIdentifier `POut = true from rfl,
    show sourceValueName `T.float32 = true from rfl]
  with_unfolding_all rfl

theorem adamUpdateUnmaskedBound_accepted (m n : Nat) :
    (adamUpdateUnmaskedBound m n).accepted = Bool.true := by
  have htma : (adamUpdateUnmaskedBound m n).tmaSourcesAccepted = true := by
    apply tma_direct_of_no_copy _ _ rfl rfl
    simp [adamUpdateUnmaskedBody, adamCommonPrefix_hasCopy, hasCopy]
  have hnc : (adamUpdateUnmaskedBound m n).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have h1 : launchOK .tileLang []
      (.kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i] (adamUpdateUnmaskedBody n)) = true := by
    simp only [adamUpdateUnmaskedBody, adamCommonPrefix, launchOK, statementOK, topAllocationOK, placeOK,
      valueOK, argOK, adamStepExpr, callAllowed_ite3, valueOK_cond_lt, fits_grid1,
      List.length_singleton, List.all, List.attach, List.attachWith, List.pmap,
      List.cons_append, List.nil_append, Bool.and_true, Bool.true_and, Bool.or_true]
    with_unfolding_all rfl
  have hno : stmtCallsEmpty
      (.kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i] (adamUpdateUnmaskedBody n)) = false := by
    simp [adamUpdateUnmaskedBody, adamCommonPrefix_noEmpty, adamStepExpr, stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty]
  have hasg : assignedNames
      (.kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i] (adamUpdateUnmaskedBody n)) =
      [`i, `lr, `wd, `beta1, `beta2, `p, `grad, `exp_avg, `p_decayed, `diff, `update, `step, `p_new, `exp_avg_new] := by
    simp [adamUpdateUnmaskedBody, adamCommonPrefix, assignedNames]
  unfold Program.accepted
  rw [htma, hnc]
  simp only [adamUpdateUnmaskedBound, adamUpdateUnmaskedKernel, optionsOK, parametersOK, directOK, staticOK,
    valueOK, argOK, callAllowed_empty_fp32, h1, hno, hasg, stmtCallsEmpty, callsEmpty,
    argCallsEmpty, List.takeWhile, List.length, List.drop, List.all, List.any, List.attach,
    List.attachWith, List.pmap, List.filterMap, List.flatMap, List.map, List.flatten, List.mapM,
    assignedNames, Bool.and_true, Bool.true_and, Bool.or_false, Bool.not_false,
    Id.run, Pure.pure, show sourceIdentifier `P = true from rfl,
    show sourceIdentifier `Grad = true from rfl, show sourceIdentifier `ExpAvg = true from rfl,
    show sourceIdentifier `Params = true from rfl, show sourceIdentifier `POut = true from rfl,
    show sourceValueName `T.float32 = true from rfl]
  with_unfolding_all rfl

end AcceptedProofs

theorem adamUpdateBound_fastMath (m n : Nat) :
    (adamUpdateBound m n).fastMath = some Bool.false := rfl

theorem adamUpdateCommutedBound_fastMath (m n : Nat) :
    (adamUpdateCommutedBound m n).fastMath = some Bool.false := rfl

theorem adamUpdateWrongSignBound_fastMath (m n : Nat) :
    (adamUpdateWrongSignBound m n).fastMath = some Bool.false := rfl

theorem adamUpdateUnmaskedBound_fastMath (m n : Nat) :
    (adamUpdateUnmaskedBound m n).fastMath = some Bool.false := rfl

#axiomsClean adamUpdateKernel_bind
#axiomsClean adamUpdateCommutedKernel_bind
#axiomsClean adamUpdateWrongSignKernel_bind
#axiomsClean adamUpdateUnmaskedKernel_bind
#axiomsClean adamUpdateBound_accepted
#axiomsClean adamUpdateCommutedBound_accepted
#axiomsClean adamUpdateWrongSignBound_accepted
#axiomsClean adamUpdateUnmaskedBound_accepted

#print_trust_assumptions adamUpdateKernel_bind
#print_trust_assumptions adamUpdateBound_accepted

end VeriTile.Bench.TileLang.Examples.AdamUpdate
