import VeriTile.TileLang

/-! Native TileLang quotations for nanoGPT cross-entropy forward and backward
(`ignore_index = -1`, #215), plus the mandatory negative-control kernel
`meanCountAllKernel` that counts all `N` rows (including ignored rows) in the
mean denominator.

Matches `bench/nanogpt/cross_entropy/tilelang/kernels.py` verbatim and targets
the shared signed specification `bench/nanogpt/cross_entropy/Spec.lean`.

Structure:
- `rowFwdKernel` (`cross_entropy_row_fwd`): one CTA per row `i < N`, using
  A5.2 `T.copy`, A5.5 `T.reduce_max` / `T.reduce_sum`, A5.7 `T.Parallel(V)`,
  and `T.exp2` / `T.log2` with `Consts = [1 / Real.log 2, Real.log 2]`.
- `meanKernel` (`cross_entropy_mean`): single CTA reducing `RowLoss[0..N)` and
  `Active[0..N)` via A5.2 `T.copy` and A5.5 `T.reduce_sum`, writing
  `ActiveCount[0]` and `Out[0]`.
- `bwdKernel` (`cross_entropy_bwd`): one CTA per row `i < N`, using A5.2
  `T.copy`, saved `Lse[i]` and `ActiveCount[0]`, and A5.7 `T.Parallel(V)` to
  write `DLogits[i, 0:V]`.
- `meanCountAllKernel` (`cross_entropy_mean_count_all`): negative control using
  A5.5 `T.fill(ones_f, 1)` + `T.reduce_sum` to divide by total `N` instead of
  `activeCount`. -/
namespace VeriTile.Bench.NanoGPT.CrossEntropy.TileLang
open VeriTile.TileLang

def rowFwdKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def cross_entropy_row_fwd(Logits, Targets, Consts, Active, Lse, N, V): {
    Logits: T.Tensor([N, V], T.float32);
    Targets: T.Tensor([N], T.int64);
    Consts: T.Tensor([2], T.float32);
    Active: T.Tensor([N], T.float32);
    Lse: T.Tensor([N], T.float32);
    RowLoss = T.empty([N], T.float32);
    with T.Kernel(N, threads=128) as i: {
      x_f = T.alloc_fragment([V], T.float32);
      e_f = T.alloc_fragment([V], T.float32);
      y_f = T.alloc_fragment([V], T.float32);
      m_f = T.alloc_fragment([1], T.float32);
      s_f = T.alloc_fragment([1], T.float32);
      yv_f = T.alloc_fragment([1], T.float32);
      T.copy(Logits[i, 0:V], x_f);
      T.reduce_max(x_f, m_f, dim=0);
      for c in T.Parallel(V): {
        e_f[c] = T.exp2((x_f[c] - m_f[0]) * Consts[0])
      };
      T.reduce_sum(e_f, s_f, dim=0);
      for c in T.Parallel(V): {
        y_f[c] = x_f[c] if c == Targets[i] else 0.0
      };
      T.reduce_sum(y_f, yv_f, dim=0);
      lse = T.log2(s_f[0]) * Consts[1] + m_f[0];
      is_active = Targets[i] != -1;
      Lse[i] = lse;
      RowLoss[i] = (lse - yv_f[0]) if is_active else 0.0;
      Active[i] = 1.0 if is_active else 0.0
    };
    return RowLoss
  }
}

def meanKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def cross_entropy_mean(RowLoss, Active, ActiveCount, N): {
    RowLoss: T.Tensor([N], T.float32);
    Active: T.Tensor([N], T.float32);
    ActiveCount: T.Tensor([1], T.float32);
    Out = T.empty([1], T.float32);
    with T.Kernel(1, threads=128) as bx: {
      loss_f = T.alloc_fragment([N], T.float32);
      cnt_f = T.alloc_fragment([N], T.float32);
      total_loss = T.alloc_fragment([1], T.float32);
      total_cnt = T.alloc_fragment([1], T.float32);
      T.copy(RowLoss, loss_f);
      T.copy(Active, cnt_f);
      T.reduce_sum(loss_f, total_loss, dim=0);
      T.reduce_sum(cnt_f, total_cnt, dim=0);
      ActiveCount[0] = total_cnt[0];
      Out[0] = (total_loss[0] / total_cnt[0]) if total_cnt[0] > 0.0 else 0.0
    };
    return Out
  }
}

def bwdKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def cross_entropy_bwd(Logits, Targets, Lse, DLoss, ActiveCount, Consts, N, V): {
    Logits: T.Tensor([N, V], T.float32);
    Targets: T.Tensor([N], T.int64);
    Lse: T.Tensor([N], T.float32);
    DLoss: T.Tensor([1], T.float32);
    ActiveCount: T.Tensor([1], T.float32);
    Consts: T.Tensor([2], T.float32);
    DLogits = T.empty([N, V], T.float32);
    with T.Kernel(N, threads=128) as i: {
      x_f = T.alloc_fragment([V], T.float32);
      dx_f = T.alloc_fragment([V], T.float32);
      T.copy(Logits[i, 0:V], x_f);
      target = Targets[i];
      lse = Lse[i];
      cnt = ActiveCount[0];
      dloss = DLoss[0];
      is_active = target != -1;
      scale = (dloss / cnt) if cnt > 0.0 else 0.0;
      for c in T.Parallel(V): {
        prob = T.exp2((x_f[c] - lse) * Consts[0]);
        one_hot = 1.0 if c == target else 0.0;
        dx_f[c] = ((prob - one_hot) * scale) if is_active else 0.0
      };
      T.copy(dx_f, DLogits[i, 0:V])
    };
    return DLogits
  }
}

def meanCountAllKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def cross_entropy_mean_count_all(RowLoss, ActiveCount, N): {
    RowLoss: T.Tensor([N], T.float32);
    ActiveCount: T.Tensor([1], T.float32);
    Out = T.empty([1], T.float32);
    with T.Kernel(1, threads=128) as bx: {
      loss_f = T.alloc_fragment([N], T.float32);
      ones_f = T.alloc_fragment([N], T.float32);
      total_loss = T.alloc_fragment([1], T.float32);
      total_cnt = T.alloc_fragment([1], T.float32);
      T.copy(RowLoss, loss_f);
      T.fill(ones_f, 1);
      T.reduce_sum(loss_f, total_loss, dim=0);
      T.reduce_sum(ones_f, total_cnt, dim=0);
      ActiveCount[0] = total_cnt[0];
      Out[0] = total_loss[0] / total_cnt[0]
    };
    return Out
  }
}

/-! ### Reusable quoted statement fragments (used by `Program.bind` and `Correct.lean`) -/

def rowExpBody : List Statement :=
  [.assign (.index `e_f [.atIndex (.ident `c)])
    (.call `T.exp2 [.pos (.binary .mul
      (.binary .sub (.index `x_f [.atIndex (.ident `c)]) (.index `m_f [.atIndex (.integer 0)]))
      (.index `Consts [.atIndex (.integer 0)]))])]

def rowTargetBody : List Statement :=
  [.assign (.index `y_f [.atIndex (.ident `c)])
    (.conditional (.index `x_f [.atIndex (.ident `c)])
      (.binary .eq (.ident `c) (.index `Targets [.atIndex (.ident `i)]))
      (.decimal "0.0"))]

def rowFwdEpilogue : List Statement :=
  [.assign (.variable `lse)
    (.binary .add
      (.binary .mul (.call `T.log2 [.pos (.index `s_f [.atIndex (.integer 0)])])
        (.index `Consts [.atIndex (.integer 1)]))
      (.index `m_f [.atIndex (.integer 0)])),
   .assign (.variable `is_active)
    (.binary .ne (.index `Targets [.atIndex (.ident `i)]) (.neg (.integer 1))),
   .assign (.index `Lse [.atIndex (.ident `i)]) (.ident `lse),
   .assign (.index `RowLoss [.atIndex (.ident `i)])
    (.conditional (.binary .sub (.ident `lse) (.index `yv_f [.atIndex (.integer 0)]))
      (.ident `is_active) (.decimal "0.0")),
   .assign (.index `Active [.atIndex (.ident `i)])
    (.conditional (.decimal "1.0") (.ident `is_active) (.decimal "0.0"))]

def rowFwdBody (v : Value) : List Statement :=
  [.assign (.variable `x_f) (.call `T.alloc_fragment [.pos (.list [v]), .pos (.ident `T.float32)]),
   .assign (.variable `e_f) (.call `T.alloc_fragment [.pos (.list [v]), .pos (.ident `T.float32)]),
   .assign (.variable `y_f) (.call `T.alloc_fragment [.pos (.list [v]), .pos (.ident `T.float32)]),
   .assign (.variable `m_f) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
   .assign (.variable `s_f) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
   .assign (.variable `yv_f) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
   .invoke `T.copy [.pos (.index `Logits [.atIndex (.ident `i), .slice (some (.integer 0)) (some v)]),
     .pos (.ident `x_f)],
   .invoke `T.reduce_max [.pos (.ident `x_f), .pos (.ident `m_f), .keyword `dim (.integer 0)],
   .loop [`c] `T.Parallel [.pos v] rowExpBody,
   .invoke `T.reduce_sum [.pos (.ident `e_f), .pos (.ident `s_f), .keyword `dim (.integer 0)],
   .loop [`c] `T.Parallel [.pos v] rowTargetBody,
   .invoke `T.reduce_sum [.pos (.ident `y_f), .pos (.ident `yv_f), .keyword `dim (.integer 0)]] ++
  rowFwdEpilogue

def meanEpilogue : List Statement :=
  [.assign (.index `ActiveCount [.atIndex (.integer 0)])
    (.index `total_cnt [.atIndex (.integer 0)]),
   .assign (.index `Out [.atIndex (.integer 0)])
    (.conditional
      (.binary .div (.index `total_loss [.atIndex (.integer 0)])
        (.index `total_cnt [.atIndex (.integer 0)]))
      (.binary .gt (.index `total_cnt [.atIndex (.integer 0)]) (.decimal "0.0"))
      (.decimal "0.0"))]

def meanBody (n : Value) : List Statement :=
  [.assign (.variable `loss_f) (.call `T.alloc_fragment [.pos (.list [n]), .pos (.ident `T.float32)]),
   .assign (.variable `cnt_f) (.call `T.alloc_fragment [.pos (.list [n]), .pos (.ident `T.float32)]),
   .assign (.variable `total_loss) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
   .assign (.variable `total_cnt) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
   .invoke `T.copy [.pos (.ident `RowLoss), .pos (.ident `loss_f)],
   .invoke `T.copy [.pos (.ident `Active), .pos (.ident `cnt_f)],
   .invoke `T.reduce_sum [.pos (.ident `loss_f), .pos (.ident `total_loss), .keyword `dim (.integer 0)],
   .invoke `T.reduce_sum [.pos (.ident `cnt_f), .pos (.ident `total_cnt), .keyword `dim (.integer 0)]] ++
  meanEpilogue

def bwdPrelude : List Statement :=
  [.assign (.variable `target) (.index `Targets [.atIndex (.ident `i)]),
   .assign (.variable `lse) (.index `Lse [.atIndex (.ident `i)]),
   .assign (.variable `cnt) (.index `ActiveCount [.atIndex (.integer 0)]),
   .assign (.variable `dloss) (.index `DLoss [.atIndex (.integer 0)]),
   .assign (.variable `is_active) (.binary .ne (.ident `target) (.neg (.integer 1))),
   .assign (.variable `scale)
    (.conditional (.binary .div (.ident `dloss) (.ident `cnt))
      (.binary .gt (.ident `cnt) (.decimal "0.0")) (.decimal "0.0"))]

def bwdLoopBody : List Statement :=
  [.assign (.variable `prob)
    (.call `T.exp2 [.pos (.binary .mul
      (.binary .sub (.index `x_f [.atIndex (.ident `c)]) (.ident `lse))
      (.index `Consts [.atIndex (.integer 0)]))]),
   .assign (.variable `one_hot)
    (.conditional (.decimal "1.0") (.binary .eq (.ident `c) (.ident `target)) (.decimal "0.0")),
   .assign (.index `dx_f [.atIndex (.ident `c)])
    (.conditional (.binary .mul (.binary .sub (.ident `prob) (.ident `one_hot)) (.ident `scale))
      (.ident `is_active) (.decimal "0.0"))]

def bwdBody (v : Value) : List Statement :=
  [.assign (.variable `x_f) (.call `T.alloc_fragment [.pos (.list [v]), .pos (.ident `T.float32)]),
   .assign (.variable `dx_f) (.call `T.alloc_fragment [.pos (.list [v]), .pos (.ident `T.float32)]),
   .invoke `T.copy [.pos (.index `Logits [.atIndex (.ident `i), .slice (some (.integer 0)) (some v)]),
     .pos (.ident `x_f)]] ++
  bwdPrelude ++
  [.loop [`c] `T.Parallel [.pos v] bwdLoopBody,
   .invoke `T.copy [.pos (.ident `dx_f),
     .pos (.index `DLogits [.atIndex (.ident `i), .slice (some (.integer 0)) (some v)])]]

def meanCountAllEpilogue : List Statement :=
  [.assign (.index `ActiveCount [.atIndex (.integer 0)])
    (.index `total_cnt [.atIndex (.integer 0)]),
   .assign (.index `Out [.atIndex (.integer 0)])
    (.binary .div (.index `total_loss [.atIndex (.integer 0)])
      (.index `total_cnt [.atIndex (.integer 0)]))]

def meanCountAllBody (n : Value) : List Statement :=
  [.assign (.variable `loss_f) (.call `T.alloc_fragment [.pos (.list [n]), .pos (.ident `T.float32)]),
   .assign (.variable `ones_f) (.call `T.alloc_fragment [.pos (.list [n]), .pos (.ident `T.float32)]),
   .assign (.variable `total_loss) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
   .assign (.variable `total_cnt) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
   .invoke `T.copy [.pos (.ident `RowLoss), .pos (.ident `loss_f)],
   .invoke `T.fill [.pos (.ident `ones_f), .pos (.integer 1)],
   .invoke `T.reduce_sum [.pos (.ident `loss_f), .pos (.ident `total_loss), .keyword `dim (.integer 0)],
   .invoke `T.reduce_sum [.pos (.ident `ones_f), .pos (.ident `total_cnt), .keyword `dim (.integer 0)]] ++
  meanCountAllEpilogue

/-! ### Specialized bound programs (`Program.bind`) -/

def rowFwdBound (n v : Nat) : Program :=
  { rowFwdKernel with
    definition := .direct {
      name := `cross_entropy_row_fwd
      params := [.required `Logits, .required `Targets, .required `Consts,
        .required `Active, .required `Lse]
      body := [
        .annotate `Logits (.list [.integer n, .integer v]) (.ident `T.float32),
        .annotate `Targets (.list [.integer n]) (.ident `T.int64),
        .annotate `Consts (.list [.integer 2]) (.ident `T.float32),
        .annotate `Active (.list [.integer n]) (.ident `T.float32),
        .annotate `Lse (.list [.integer n]) (.ident `T.float32),
        .assign (.variable `RowLoss) (.call `T.empty [.pos (.list [.integer n]), .pos (.ident `T.float32)]),
        .kernel [.pos (.integer n), .keyword `threads (.integer 128)] [`i] (rowFwdBody (.integer v)),
        .ret (.ident `RowLoss)
      ]
    } }

def meanBound (n : Nat) : Program :=
  { meanKernel with
    definition := .direct {
      name := `cross_entropy_mean
      params := [.required `RowLoss, .required `Active, .required `ActiveCount]
      body := [
        .annotate `RowLoss (.list [.integer n]) (.ident `T.float32),
        .annotate `Active (.list [.integer n]) (.ident `T.float32),
        .annotate `ActiveCount (.list [.integer 1]) (.ident `T.float32),
        .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
        .kernel [.pos (.integer 1), .keyword `threads (.integer 128)] [`bx] (meanBody (.integer n)),
        .ret (.ident `Out)
      ]
    } }

def bwdBound (n v : Nat) : Program :=
  { bwdKernel with
    definition := .direct {
      name := `cross_entropy_bwd
      params := [.required `Logits, .required `Targets, .required `Lse,
        .required `DLoss, .required `ActiveCount, .required `Consts]
      body := [
        .annotate `Logits (.list [.integer n, .integer v]) (.ident `T.float32),
        .annotate `Targets (.list [.integer n]) (.ident `T.int64),
        .annotate `Lse (.list [.integer n]) (.ident `T.float32),
        .annotate `DLoss (.list [.integer 1]) (.ident `T.float32),
        .annotate `ActiveCount (.list [.integer 1]) (.ident `T.float32),
        .annotate `Consts (.list [.integer 2]) (.ident `T.float32),
        .assign (.variable `DLogits) (.call `T.empty [.pos (.list [.integer n, .integer v]), .pos (.ident `T.float32)]),
        .kernel [.pos (.integer n), .keyword `threads (.integer 128)] [`i] (bwdBody (.integer v)),
        .ret (.ident `DLogits)
      ]
    } }

def meanCountAllBound (n : Nat) : Program :=
  { meanCountAllKernel with
    definition := .direct {
      name := `cross_entropy_mean_count_all
      params := [.required `RowLoss, .required `ActiveCount]
      body := [
        .annotate `RowLoss (.list [.integer n]) (.ident `T.float32),
        .annotate `ActiveCount (.list [.integer 1]) (.ident `T.float32),
        .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
        .kernel [.pos (.integer 1), .keyword `threads (.integer 128)] [`bx] (meanCountAllBody (.integer n)),
        .ret (.ident `Out)
      ]
    } }

theorem rowFwdKernel_bind (n v : Nat) :
    rowFwdKernel.bind [(`N, .integer n), (`V, .integer v)] = .ok (rowFwdBound n v) := rfl

theorem meanKernel_bind (n : Nat) :
    meanKernel.bind [(`N, .integer n)] = .ok (meanBound n) := rfl

theorem bwdKernel_bind (n v : Nat) :
    bwdKernel.bind [(`N, .integer n), (`V, .integer v)] = .ok (bwdBound n v) := rfl

theorem meanCountAllKernel_bind (n : Nat) :
    meanCountAllKernel.bind [(`N, .integer n)] = .ok (meanCountAllBound n) := rfl

/-! ### Universal admission (`accepted = true`) and fast-math disablement -/

open private checkProcedure hasCopy from VeriTile.TileLang.DSL.Transfer in
private theorem rowFwdBound_tma (n v : Nat) : (rowFwdBound n v).tmaSourcesAccepted = true := by
  unfold Program.tmaSourcesAccepted checkProcedure
  simp [rowFwdBound, rowFwdBody, rowExpBody, rowTargetBody, rowFwdEpilogue, hasCopy]

open private checkProcedure hasCopy from VeriTile.TileLang.DSL.Transfer in
private theorem meanBound_tma (n : Nat) : (meanBound n).tmaSourcesAccepted = true := by
  unfold Program.tmaSourcesAccepted checkProcedure
  simp [meanBound, meanBody, meanEpilogue, hasCopy]

open private checkProcedure hasCopy from VeriTile.TileLang.DSL.Transfer in
private theorem bwdBound_tma (n v : Nat) : (bwdBound n v).tmaSourcesAccepted = true := by
  unfold Program.tmaSourcesAccepted checkProcedure
  simp [bwdBound, bwdBody, bwdPrelude, bwdLoopBody, hasCopy]

open private checkProcedure hasCopy from VeriTile.TileLang.DSL.Transfer in
private theorem meanCountAllBound_tma (n : Nat) : (meanCountAllBound n).tmaSourcesAccepted = true := by
  unfold Program.tmaSourcesAccepted checkProcedure
  simp [meanCountAllBound, meanCountAllBody, meanCountAllEpilogue, hasCopy]

open private Context.prelude callAllowed from VeriTile.TileLang.DSL.Accepted in
private theorem callAllowed_empty1 (n : Nat) :
    callAllowed .tileLang Context.prelude [] `T.empty
      [.pos (.list [.integer n]), .pos (.ident `T.float32)] = true := rfl

open private Context.prelude callAllowed from VeriTile.TileLang.DSL.Accepted in
private theorem callAllowed_empty2 (n v : Nat) :
    callAllowed .tileLang Context.prelude [] `T.empty
      [.pos (.list [.integer n, .integer v]), .pos (.ident `T.float32)] = true := rfl

open private fits from VeriTile.TileLang.DSL.Accepted in
private theorem fits_grid1 (n : Nat) :
    fits [.pos (.integer n), .keyword `threads (.integer 128)] 1 [`threads] = true := rfl

open private Context.expression callAllowed from VeriTile.TileLang.DSL.Accepted in
private theorem callAllowed_allocFrag (m : Nat) :
    callAllowed .tileLang Context.expression [] `T.alloc_fragment
      [.pos (.list [.integer m]), .pos (.ident `T.float32)] = true := rfl

open private Context.iterator callAllowed from VeriTile.TileLang.DSL.Accepted in
private theorem callAllowed_parallel1 (m : Nat) :
    callAllowed .tileLang Context.iterator [] `T.Parallel [.pos (.integer m)] = true := rfl

set_option maxRecDepth 32768 in
set_option maxHeartbeats 2000000 in
open private directOK launchOK topAllocationOK statementOK staticOK placeOK valueOK argOK indexOK
    stmtCallsEmpty callsEmpty argCallsEmpty indexCallsEmpty from VeriTile.TileLang.DSL.Accepted in
private theorem rowFwdBound_directOK (n v : Nat) :
    directOK .tileLang [] (match (rowFwdBound n v).definition with
      | .direct f => f
      | _ => ⟨`x, [], []⟩) = true := by
  have h1 : launchOK .tileLang []
      (.kernel [.pos (.integer n), .keyword `threads (.integer 128)] [`i]
        (rowFwdBody (.integer v))) = true := by
    simp only [launchOK, rowFwdBody, rowExpBody, rowTargetBody, rowFwdEpilogue,
      topAllocationOK, statementOK, placeOK, valueOK, argOK, indexOK,
      callAllowed_allocFrag, callAllowed_parallel1,
      List.cons_append, List.nil_append, List.all, List.attach, List.attachWith, List.pmap,
      List.length, Bool.and_true, Bool.true_and, Bool.false_or]
    with_unfolding_all rfl
  have h2 : stmtCallsEmpty
      (.kernel [.pos (.integer n), .keyword `threads (.integer 128)] [`i]
        (rowFwdBody (.integer v))) = false := by
    simp only [rowFwdBody, rowExpBody, rowTargetBody, rowFwdEpilogue,
      stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty,
      List.cons_append, List.nil_append, List.any, List.attach, List.attachWith, List.pmap,
      Bool.false_or, Bool.or_false]
    with_unfolding_all rfl
  have h3 : assignedNames
      (.kernel [.pos (.integer n), .keyword `threads (.integer 128)] [`i]
        (rowFwdBody (.integer v))) =
      [`i, `x_f, `e_f, `y_f, `m_f, `s_f, `yv_f, `c, `c, `lse, `is_active] := by
    simp only [assignedNames, rowFwdBody, rowExpBody, rowTargetBody, rowFwdEpilogue,
      List.cons_append, List.nil_append, List.attach, List.attachWith, List.pmap,
      List.flatMap, List.map, List.flatten]
    rfl
  simp only [rowFwdBound, directOK, staticOK, valueOK, argOK, callAllowed_empty1,
    stmtCallsEmpty, callsEmpty, argCallsEmpty, h1, h2, h3,
    List.takeWhile, List.length, List.drop, List.all, List.any, List.filterMap, List.flatMap,
    List.map, List.flatten, List.mapM, List.mapM.loop, List.reverse, List.reverseAux, List.attach,
    List.attachWith, List.pmap, assignedNames, Bool.and_true, Bool.true_and,
    Bool.or_false, Bool.not_false, Id.run, Pure.pure,
    show sourceIdentifier `Logits = true from rfl,
    show sourceIdentifier `Targets = true from rfl,
    show sourceIdentifier `Consts = true from rfl,
    show sourceIdentifier `Active = true from rfl,
    show sourceIdentifier `Lse = true from rfl,
    show sourceIdentifier `RowLoss = true from rfl,
    show sourceValueName `T.float32 = true from rfl,
    show sourceValueName `T.int64 = true from rfl]
  with_unfolding_all rfl

set_option maxRecDepth 32768 in
set_option maxHeartbeats 2000000 in
open private directOK launchOK topAllocationOK statementOK staticOK placeOK valueOK argOK indexOK
    stmtCallsEmpty callsEmpty argCallsEmpty indexCallsEmpty from VeriTile.TileLang.DSL.Accepted in
private theorem meanBound_directOK (n : Nat) :
    directOK .tileLang [] (match (meanBound n).definition with
      | .direct f => f
      | _ => ⟨`x, [], []⟩) = true := by
  have h1 : launchOK .tileLang []
      (.kernel [.pos (.integer 1), .keyword `threads (.integer 128)] [`bx]
        (meanBody (.integer n))) = true := by
    simp only [launchOK, meanBody, meanEpilogue, topAllocationOK, statementOK, placeOK, valueOK,
      argOK, indexOK, callAllowed_allocFrag,
      List.cons_append, List.nil_append, List.all, List.attach, List.attachWith, List.pmap,
      List.length, Bool.and_true, Bool.true_and, Bool.false_or]
    with_unfolding_all rfl
  have h2 : stmtCallsEmpty
      (.kernel [.pos (.integer 1), .keyword `threads (.integer 128)] [`bx]
        (meanBody (.integer n))) = false := by
    simp only [meanBody, meanEpilogue,
      stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty,
      List.cons_append, List.nil_append, List.any, List.attach, List.attachWith, List.pmap,
      Bool.false_or, Bool.or_false]
    with_unfolding_all rfl
  have h3 : assignedNames
      (.kernel [.pos (.integer 1), .keyword `threads (.integer 128)] [`bx]
        (meanBody (.integer n))) =
      [`bx, `loss_f, `cnt_f, `total_loss, `total_cnt] := by
    simp only [assignedNames, meanBody, meanEpilogue,
      List.cons_append, List.nil_append, List.attach, List.attachWith, List.pmap,
      List.flatMap, List.map, List.flatten]
    rfl
  simp only [meanBound, directOK, staticOK, valueOK, argOK, callAllowed_empty1,
    stmtCallsEmpty, callsEmpty, argCallsEmpty, h1, h2, h3,
    List.takeWhile, List.length, List.drop, List.all, List.any, List.filterMap, List.flatMap,
    List.map, List.flatten, List.mapM, List.mapM.loop, List.reverse, List.reverseAux, List.attach,
    List.attachWith, List.pmap, assignedNames, Bool.and_true, Bool.true_and,
    Bool.or_false, Bool.not_false, Id.run, Pure.pure,
    show sourceIdentifier `RowLoss = true from rfl,
    show sourceIdentifier `Active = true from rfl,
    show sourceIdentifier `ActiveCount = true from rfl,
    show sourceIdentifier `Out = true from rfl,
    show sourceValueName `T.float32 = true from rfl]
  with_unfolding_all rfl

set_option maxRecDepth 32768 in
set_option maxHeartbeats 2000000 in
open private directOK launchOK topAllocationOK statementOK staticOK placeOK valueOK argOK indexOK
    stmtCallsEmpty callsEmpty argCallsEmpty indexCallsEmpty from VeriTile.TileLang.DSL.Accepted in
private theorem bwdBound_directOK (n v : Nat) :
    directOK .tileLang [] (match (bwdBound n v).definition with
      | .direct f => f
      | _ => ⟨`x, [], []⟩) = true := by
  have h1 : launchOK .tileLang []
      (.kernel [.pos (.integer n), .keyword `threads (.integer 128)] [`i]
        (bwdBody (.integer v))) = true := by
    simp only [launchOK, bwdBody, bwdPrelude, bwdLoopBody, topAllocationOK, statementOK, placeOK,
      valueOK, argOK, indexOK, callAllowed_allocFrag, callAllowed_parallel1,
      List.cons_append, List.nil_append, List.all, List.attach, List.attachWith, List.pmap,
      List.length, Bool.and_true, Bool.true_and, Bool.false_or]
    with_unfolding_all rfl
  have h2 : stmtCallsEmpty
      (.kernel [.pos (.integer n), .keyword `threads (.integer 128)] [`i]
        (bwdBody (.integer v))) = false := by
    simp only [bwdBody, bwdPrelude, bwdLoopBody,
      stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty,
      List.cons_append, List.nil_append, List.any, List.attach, List.attachWith, List.pmap,
      Bool.false_or, Bool.or_false]
    with_unfolding_all rfl
  have h3 : assignedNames
      (.kernel [.pos (.integer n), .keyword `threads (.integer 128)] [`i]
        (bwdBody (.integer v))) =
      [`i, `x_f, `dx_f, `target, `lse, `cnt, `dloss, `is_active, `scale, `c, `prob, `one_hot] := by
    simp only [assignedNames, bwdBody, bwdPrelude, bwdLoopBody,
      List.cons_append, List.nil_append, List.attach, List.attachWith, List.pmap,
      List.flatMap, List.map, List.flatten]
    rfl
  simp only [bwdBound, directOK, staticOK, valueOK, argOK, callAllowed_empty2,
    stmtCallsEmpty, callsEmpty, argCallsEmpty, h1, h2, h3,
    List.takeWhile, List.length, List.drop, List.all, List.any, List.filterMap, List.flatMap,
    List.map, List.flatten, List.mapM, List.mapM.loop, List.reverse, List.reverseAux, List.attach,
    List.attachWith, List.pmap, assignedNames, Bool.and_true, Bool.true_and,
    Bool.or_false, Bool.not_false, Id.run, Pure.pure,
    show sourceIdentifier `Logits = true from rfl,
    show sourceIdentifier `Targets = true from rfl,
    show sourceIdentifier `Lse = true from rfl,
    show sourceIdentifier `DLoss = true from rfl,
    show sourceIdentifier `ActiveCount = true from rfl,
    show sourceIdentifier `Consts = true from rfl,
    show sourceIdentifier `DLogits = true from rfl,
    show sourceValueName `T.float32 = true from rfl,
    show sourceValueName `T.int64 = true from rfl]
  with_unfolding_all rfl

set_option maxRecDepth 32768 in
set_option maxHeartbeats 2000000 in
open private directOK launchOK topAllocationOK statementOK staticOK placeOK valueOK argOK indexOK
    stmtCallsEmpty callsEmpty argCallsEmpty indexCallsEmpty from VeriTile.TileLang.DSL.Accepted in
private theorem meanCountAllBound_directOK (n : Nat) :
    directOK .tileLang [] (match (meanCountAllBound n).definition with
      | .direct f => f
      | _ => ⟨`x, [], []⟩) = true := by
  have h1 : launchOK .tileLang []
      (.kernel [.pos (.integer 1), .keyword `threads (.integer 128)] [`bx]
        (meanCountAllBody (.integer n))) = true := by
    simp only [launchOK, meanCountAllBody, meanCountAllEpilogue, topAllocationOK, statementOK,
      placeOK, valueOK, argOK, indexOK, callAllowed_allocFrag,
      List.cons_append, List.nil_append, List.all, List.attach, List.attachWith, List.pmap,
      List.length, Bool.and_true, Bool.true_and, Bool.false_or]
    with_unfolding_all rfl
  have h2 : stmtCallsEmpty
      (.kernel [.pos (.integer 1), .keyword `threads (.integer 128)] [`bx]
        (meanCountAllBody (.integer n))) = false := by
    simp only [meanCountAllBody, meanCountAllEpilogue,
      stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty,
      List.cons_append, List.nil_append, List.any, List.attach, List.attachWith, List.pmap,
      Bool.false_or, Bool.or_false]
    with_unfolding_all rfl
  have h3 : assignedNames
      (.kernel [.pos (.integer 1), .keyword `threads (.integer 128)] [`bx]
        (meanCountAllBody (.integer n))) =
      [`bx, `loss_f, `ones_f, `total_loss, `total_cnt] := by
    simp only [assignedNames, meanCountAllBody, meanCountAllEpilogue,
      List.cons_append, List.nil_append, List.attach, List.attachWith, List.pmap,
      List.flatMap, List.map, List.flatten]
    rfl
  simp only [meanCountAllBound, directOK, staticOK, valueOK, argOK, callAllowed_empty1,
    stmtCallsEmpty, callsEmpty, argCallsEmpty, h1, h2, h3,
    List.takeWhile, List.length, List.drop, List.all, List.any, List.filterMap, List.flatMap,
    List.map, List.flatten, List.mapM, List.mapM.loop, List.reverse, List.reverseAux, List.attach,
    List.attachWith, List.pmap, assignedNames, Bool.and_true, Bool.true_and,
    Bool.or_false, Bool.not_false, Id.run, Pure.pure,
    show sourceIdentifier `RowLoss = true from rfl,
    show sourceIdentifier `ActiveCount = true from rfl,
    show sourceIdentifier `Out = true from rfl,
    show sourceValueName `T.float32 = true from rfl]
  with_unfolding_all rfl

open private optionsOK parametersOK from VeriTile.TileLang.DSL.Accepted in
theorem rowFwdBound_accepted (n v : Nat) : (rowFwdBound n v).accepted = true := by
  have htma := rowFwdBound_tma n v
  have hnc : (rowFwdBound n v).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have hdir := rowFwdBound_directOK n v
  unfold Program.accepted
  rw [htma, hnc]
  simpa [rowFwdBound, rowFwdKernel, optionsOK, parametersOK, sourceIdentifier, Id.run] using hdir

open private optionsOK parametersOK from VeriTile.TileLang.DSL.Accepted in
theorem meanBound_accepted (n : Nat) : (meanBound n).accepted = true := by
  have htma := meanBound_tma n
  have hnc : (meanBound n).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have hdir := meanBound_directOK n
  unfold Program.accepted
  rw [htma, hnc]
  simpa [meanBound, meanKernel, optionsOK, parametersOK, sourceIdentifier, Id.run] using hdir

open private optionsOK parametersOK from VeriTile.TileLang.DSL.Accepted in
theorem bwdBound_accepted (n v : Nat) : (bwdBound n v).accepted = true := by
  have htma := bwdBound_tma n v
  have hnc : (bwdBound n v).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have hdir := bwdBound_directOK n v
  unfold Program.accepted
  rw [htma, hnc]
  simpa [bwdBound, bwdKernel, optionsOK, parametersOK, sourceIdentifier, Id.run] using hdir

open private optionsOK parametersOK from VeriTile.TileLang.DSL.Accepted in
theorem meanCountAllBound_accepted (n : Nat) : (meanCountAllBound n).accepted = true := by
  have htma := meanCountAllBound_tma n
  have hnc : (meanCountAllBound n).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have hdir := meanCountAllBound_directOK n
  unfold Program.accepted
  rw [htma, hnc]
  simpa [meanCountAllBound, meanCountAllKernel, optionsOK, parametersOK, sourceIdentifier, Id.run]
    using hdir

theorem rowFwdBound_fastMath (n v : Nat) : (rowFwdBound n v).fastMath = some false := rfl
theorem meanBound_fastMath (n : Nat) : (meanBound n).fastMath = some false := rfl
theorem bwdBound_fastMath (n v : Nat) : (bwdBound n v).fastMath = some false := rfl
theorem meanCountAllBound_fastMath (n : Nat) : (meanCountAllBound n).fastMath = some false := rfl

/-! ### Structural hooks: allocations, tile ops (A3.6/A5.2/A5.5), and parallel loops (A3.5/A5.7) -/

def rowExpLoop (v : Nat) : ParallelObligation :=
  ⟨[⟨`c, .integer 0, .integer v, .integer 1⟩], rowExpBody⟩

def rowTargetLoop (v : Nat) : ParallelObligation :=
  ⟨[⟨`c, .integer 0, .integer v, .integer 1⟩], rowTargetBody⟩

def bwdParallelLoop (v : Nat) : ParallelObligation :=
  ⟨[⟨`c, .integer 0, .integer v, .integer 1⟩], bwdLoopBody⟩

def statements (p : Program) : List Statement :=
  match p.definition with
  | .direct f => f.body.findSome? (fun | .kernel _ _ b => some b | _ => none) |>.getD []
  | _ => []

#guard rowFwdKernel.accepted
#guard meanKernel.accepted
#guard bwdKernel.accepted
#guard meanCountAllKernel.accepted
#guard rowFwdKernel.fastMath == some false
#guard meanKernel.fastMath == some false
#guard bwdKernel.fastMath == some false
#guard meanCountAllKernel.fastMath == some false
#guard statements rowFwdKernel == rowFwdBody (.ident `V)
#guard statements meanKernel == meanBody (.ident `N)
#guard statements bwdKernel == bwdBody (.ident `V)
#guard statements meanCountAllKernel == meanCountAllBody (.ident `N)

-- Check A3.5 loop extraction and A3.6 tile-op extraction on bound instances.
#guard (((rowFwdBound 4 5).loops.map (·.map (·.parallelObligation?))).toOption) ==
  some [some (rowExpLoop 5), some (rowTargetLoop 5)]
#guard (((bwdBound 4 5).loops.map (·.map (·.parallelObligation?))).toOption) ==
  some [some (bwdParallelLoop 5)]
#guard (((rowFwdBound 4 5).tileOps.map (·.map (·.contract))).toOption) ==
  some [`T.copy, `T.reduce_max, `T.reduce_sum, `T.reduce_sum]
#guard (((meanBound 4).tileOps.map (·.map (·.contract))).toOption) ==
  some [`T.copy, `T.copy, `T.reduce_sum, `T.reduce_sum]
#guard (((bwdBound 4 5).tileOps.map (·.map (·.contract))).toOption) ==
  some [`T.copy, `T.copy]
#guard (((meanCountAllBound 4).tileOps.map (·.map (·.contract))).toOption) ==
  some [`T.copy, `T.fill, `T.reduce_sum, `T.reduce_sum]

end VeriTile.Bench.NanoGPT.CrossEntropy.TileLang
