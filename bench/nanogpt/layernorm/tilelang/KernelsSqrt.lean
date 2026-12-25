import VeriTile.TileLang
import VeriTile.TileLang.DSL.Params
import bench.nanogpt.layernorm.tilelang.Kernels

/-! #2782 (owner decision (a)): the two LayerNorm forward quotations of `Kernels.lean`
(`layernorm_forward_bias`, `layernorm_forward_nobias`) with `rstd = 1.0 / T.sqrt(var + 1.0e-5)`
instead of `rstd = 1.0 / ((var + 1.0e-5) ** 0.5)`, which pinned TileLang rejects on a TIR operand.
They match `bench/nanogpt/layernorm/tilelang/kernels_sqrt.py`. Only the forward definitions are
repeated here, in namespace `Sqrt`, with their binding, fast-math and admission theorems; the three
backward kernels have no `**` and are those of `Kernels.lean`, which is kept unchanged. -/
namespace VeriTile.Bench.NanoGPT.LayerNorm.Tile.Sqrt

open Lean VeriTile.TileLang

/-! ## Verbatim `tilelang { }` quotations matching `kernels.py` -/

def forwardBiasTemplate : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
  def layernorm_forward_bias(X, W, B, Mean, Rstd, M, N): {
    X: T.Tensor([M, N], T.float32);
    W: T.Tensor([N], T.float32);
    B: T.Tensor([N], T.float32);
    Mean: T.Tensor([M], T.float32);
    Rstd: T.Tensor([M], T.float32);
    Y = T.empty([M, N], T.float32);
    with T.Kernel(M, threads=128) as row: {
      x_frag = T.alloc_fragment([N], T.float32);
      diff_sq = T.alloc_fragment([N], T.float32);
      sum_x = T.alloc_fragment([1], T.float32);
      sum_sq = T.alloc_fragment([1], T.float32);
      T.copy(X[row, :], x_frag);
      T.reduce_sum(x_frag, sum_x, dim=0, clear=True);
      mu = sum_x[0] / N;
      Mean[row] = mu;
      for j in T.Parallel(N): {
        diff_sq[j] = (x_frag[j] - mu) * (x_frag[j] - mu)
      };
      T.reduce_sum(diff_sq, sum_sq, dim=0, clear=True);
      var = sum_sq[0] / N;
      rstd = 1.0 / T.sqrt(var + 1.0e-5);
      Rstd[row] = rstd;
      for j in T.Parallel(N): {
        Y[row, j] = (x_frag[j] - mu) * rstd * W[j] + B[j]
      }
    };
    return Y
  }
}

def forwardNoBiasTemplate : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
  def layernorm_forward_nobias(X, W, Mean, Rstd, M, N): {
    X: T.Tensor([M, N], T.float32);
    W: T.Tensor([N], T.float32);
    Mean: T.Tensor([M], T.float32);
    Rstd: T.Tensor([M], T.float32);
    Y = T.empty([M, N], T.float32);
    with T.Kernel(M, threads=128) as row: {
      x_frag = T.alloc_fragment([N], T.float32);
      diff_sq = T.alloc_fragment([N], T.float32);
      sum_x = T.alloc_fragment([1], T.float32);
      sum_sq = T.alloc_fragment([1], T.float32);
      T.copy(X[row, :], x_frag);
      T.reduce_sum(x_frag, sum_x, dim=0, clear=True);
      mu = sum_x[0] / N;
      Mean[row] = mu;
      for j in T.Parallel(N): {
        diff_sq[j] = (x_frag[j] - mu) * (x_frag[j] - mu)
      };
      T.reduce_sum(diff_sq, sum_sq, dim=0, clear=True);
      var = sum_sq[0] / N;
      rstd = 1.0 / T.sqrt(var + 1.0e-5);
      Rstd[row] = rstd;
      for j in T.Parallel(N): {
        Y[row, j] = (x_frag[j] - mu) * rstd * W[j]
      }
    };
    return Y
  }
}

/-! ## Structural specialization at symbolic `(m, n : Nat)` -/

def forwardBiasAt (m n : Nat) : Except String Program :=
  forwardBiasTemplate.bind [(`M, .integer m), (`N, .integer n)]

def forwardNoBiasAt (m n : Nat) : Except String Program :=
  forwardNoBiasTemplate.bind [(`M, .integer m), (`N, .integer n)]

/-- Device statements shared by the forward kernels (parameterized by `hasBias`). -/
def forwardBody (n : Nat) (hasBias : Bool) : List Statement :=
  let yRhs : Value :=
    let scaled := .binary .mul (.binary .mul (.binary .sub (.index `x_frag [.atIndex (.ident `j)]) (.ident `mu)) (.ident `rstd))
      (.index `W [.atIndex (.ident `j)])
    if hasBias then .binary .add scaled (.index `B [.atIndex (.ident `j)]) else scaled
  [ .assign (.variable `x_frag) (.call `T.alloc_fragment [.pos (.list [.integer n]), .pos (.ident `T.float32)]),
    .assign (.variable `diff_sq) (.call `T.alloc_fragment [.pos (.list [.integer n]), .pos (.ident `T.float32)]),
    .assign (.variable `sum_x) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
    .assign (.variable `sum_sq) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
    .invoke `T.copy [.pos (.index `X [.atIndex (.ident `row), .slice none none]), .pos (.ident `x_frag)],
    .invoke `T.reduce_sum [.pos (.ident `x_frag), .pos (.ident `sum_x), .keyword `dim (.integer 0), .keyword `clear (.boolean true)],
    .assign (.variable `mu) (.binary .div (.index `sum_x [.atIndex (.integer 0)]) (.integer n)),
    .assign (.index `Mean [.atIndex (.ident `row)]) (.ident `mu),
    .loop [`j] `T.Parallel [.pos (.integer n)]
      [.assign (.index `diff_sq [.atIndex (.ident `j)])
        (.binary .mul (.binary .sub (.index `x_frag [.atIndex (.ident `j)]) (.ident `mu))
                      (.binary .sub (.index `x_frag [.atIndex (.ident `j)]) (.ident `mu)))],
    .invoke `T.reduce_sum [.pos (.ident `diff_sq), .pos (.ident `sum_sq), .keyword `dim (.integer 0), .keyword `clear (.boolean true)],
    .assign (.variable `var) (.binary .div (.index `sum_sq [.atIndex (.integer 0)]) (.integer n)),
    .assign (.variable `rstd) (.binary .div (.decimal "1.0") (.call `T.sqrt [.pos (.binary .add (.ident `var) (.decimal "1.0e-5"))])),
    .assign (.index `Rstd [.atIndex (.ident `row)]) (.ident `rstd),
    .loop [`j] `T.Parallel [.pos (.integer n)]
      [.assign (.index `Y [.atIndex (.ident `row), .atIndex (.ident `j)]) yRhs] ]

/-- Explicit bound forward `Program` for `hasBias = true` (`layernorm_forward_bias`) or
`hasBias = false` (`layernorm_forward_nobias`). -/
def forwardKernel (m n : Nat) (hasBias : Bool) : Program :=
  if hasBias then
    { forwardBiasTemplate with
      definition := .direct ⟨`layernorm_forward_bias,
        [.required `X, .required `W, .required `B, .required `Mean, .required `Rstd], [
        .annotate `X (.list [.integer m, .integer n]) (.ident `T.float32),
        .annotate `W (.list [.integer n]) (.ident `T.float32),
        .annotate `B (.list [.integer n]) (.ident `T.float32),
        .annotate `Mean (.list [.integer m]) (.ident `T.float32),
        .annotate `Rstd (.list [.integer m]) (.ident `T.float32),
        .assign (.variable `Y) (.call `T.empty [.pos (.list [.integer m, .integer n]), .pos (.ident `T.float32)]),
        .kernel [.pos (.integer m), .keyword `threads (.integer 128)] [`row] (forwardBody n true),
        .ret (.ident `Y)
      ]⟩ }
  else
    { forwardNoBiasTemplate with
      definition := .direct ⟨`layernorm_forward_nobias,
        [.required `X, .required `W, .required `Mean, .required `Rstd], [
        .annotate `X (.list [.integer m, .integer n]) (.ident `T.float32),
        .annotate `W (.list [.integer n]) (.ident `T.float32),
        .annotate `Mean (.list [.integer m]) (.ident `T.float32),
        .annotate `Rstd (.list [.integer m]) (.ident `T.float32),
        .assign (.variable `Y) (.call `T.empty [.pos (.list [.integer m, .integer n]), .pos (.ident `T.float32)]),
        .kernel [.pos (.integer m), .keyword `threads (.integer 128)] [`row] (forwardBody n false),
        .ret (.ident `Y)
      ]⟩ }

/-! ## Definitional structural-binding theorems -/

theorem forwardBiasAt_eq (m n : Nat) :
    forwardBiasAt m n = .ok (forwardKernel m n true) := rfl

theorem forwardNoBiasAt_eq (m n : Nat) :
    forwardNoBiasAt m n = .ok (forwardKernel m n false) := rfl

/-! ## Parametric `fastMath = some false` and `accepted = true` proofs -/

theorem forwardKernel_fastMath (m n : Nat) (hasBias : Bool) :
    (forwardKernel m n hasBias).fastMath = some false := by
  cases hasBias <;> with_unfolding_all rfl

open private checkProcedure hasCopy from VeriTile.TileLang.DSL.Transfer in
private theorem forwardKernel_tma (m n : Nat) (hasBias : Bool) :
    (forwardKernel m n hasBias).tmaSourcesAccepted = true := by
  cases hasBias <;>
    simp [Program.tmaSourcesAccepted, forwardKernel, forwardBiasTemplate, forwardNoBiasTemplate,
      forwardBody, checkProcedure, hasCopy]

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty
  from VeriTile.TileLang.DSL.Accepted in
private theorem valueOK_int (c) (k : Nat) : valueOK .tileLang c [] (.integer k) = true := by
  simp [valueOK]

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty
  from VeriTile.TileLang.DSL.Accepted in
private theorem callsEmpty_int (k : Nat) : callsEmpty (.integer k) = false := by
  simp [callsEmpty]

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty
  from VeriTile.TileLang.DSL.Accepted in
private theorem staticOK_ann1 (nm : Name) (k : Nat) (hnm : sourceIdentifier nm = true) :
    staticOK .tileLang (.annotate nm (.list [.integer k]) (.ident `T.float32)) = true := by
  simp [staticOK, valueOK, valueOK_int, hnm]; decide

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty
  from VeriTile.TileLang.DSL.Accepted in
private theorem staticOK_ann2 (nm : Name) (m n : Nat) (hnm : sourceIdentifier nm = true) :
    staticOK .tileLang (.annotate nm (.list [.integer m, .integer n]) (.ident `T.float32)) = true := by
  simp [staticOK, valueOK, valueOK_int, hnm]; decide

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty
  from VeriTile.TileLang.DSL.Accepted in
private theorem staticOK_empty1 (nm : Name) (k : Nat) (hnm : sourceIdentifier nm = true) :
    staticOK .tileLang
      (.assign (.variable nm) (.call `T.empty [.pos (.list [.integer k]), .pos (.ident `T.float32)])) = true := by
  simp only [staticOK, hnm, Bool.true_and, valueOK, argOK, valueOK_int,
    List.attach, List.attachWith, List.pmap, List.all, Bool.and_true]
  with_unfolding_all rfl

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty
  from VeriTile.TileLang.DSL.Accepted in
private theorem staticOK_empty2 (nm : Name) (m n : Nat) (hnm : sourceIdentifier nm = true) :
    staticOK .tileLang
      (.assign (.variable nm) (.call `T.empty [.pos (.list [.integer m, .integer n]), .pos (.ident `T.float32)])) = true := by
  simp only [staticOK, hnm, Bool.true_and, valueOK, argOK, valueOK_int,
    List.attach, List.attachWith, List.pmap, List.all, Bool.and_true]
  with_unfolding_all rfl

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty
  from VeriTile.TileLang.DSL.Accepted in
private theorem staticOK_kernel (args : List Argument) (bs : List Name) (body : List Statement) :
    staticOK .tileLang (.kernel args bs body) = false := by
  simp [staticOK]

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty
  from VeriTile.TileLang.DSL.Accepted in
private theorem stmtCallsEmpty_forwardKernel (m n : Nat) (hasBias : Bool) :
    stmtCallsEmpty (.kernel [.pos (.integer m), .keyword `threads (.integer 128)] [`row] (forwardBody n hasBias)) = false := by
  cases hasBias <;> (
    simp only [forwardBody, ↓reduceIte, Bool.false_eq_true, stmtCallsEmpty, callsEmpty,
      argCallsEmpty, indexCallsEmpty, callsEmpty_int, List.attach, List.attachWith, List.pmap,
      List.any, Bool.or_false, Bool.false_or]
    with_unfolding_all rfl)

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty
  from VeriTile.TileLang.DSL.Accepted in
private theorem launchOK_forward (m n : Nat) (hasBias : Bool) :
    launchOK .tileLang []
      (.kernel [.pos (.integer m), .keyword `threads (.integer 128)] [`row] (forwardBody n hasBias)) = true := by
  cases hasBias <;> (
    simp only [launchOK, forwardBody, ↓reduceIte, Bool.false_eq_true, statementOK, topAllocationOK,
      valueOK, argOK, indexOK, valueOK_int, List.attach, List.attachWith, List.pmap, List.all,
      Bool.and_true, Bool.true_and]
    with_unfolding_all rfl)

private theorem assignedNames_forward (m n : Nat) (hasBias : Bool) :
    assignedNames (.kernel [.pos (.integer m), .keyword `threads (.integer 128)] [`row] (forwardBody n hasBias)) =
      [`row, `x_frag, `diff_sq, `sum_x, `sum_sq, `mu, `j, `var, `rstd, `j] := by
  cases hasBias <;>
    simp [forwardBody, assignedNames]

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty optionsOK parametersOK
  from VeriTile.TileLang.DSL.Accepted in
private theorem accepted_of_direct (p : Program) (name : Name) (params : List Parameter)
    (body : List Statement)
    (hmode : p.mode = .tileLang)
    (htma : p.tmaSourcesAccepted = true)
    (hnc : p.noncoherentLoadsAccepted = true)
    (hlay : p.layouts = [])
    (hjit : p.jit = some [.flag (.symbol `tilelang.PassConfigKey.TL_ENABLE_FAST_MATH) false])
    (hdef : p.definition = .direct ⟨name, params, body⟩)
    (hname : sourceIdentifier name = true)
    (hparams : parametersOK .tileLang params = true)
    (hdir : directOK .tileLang [] ⟨name, params, body⟩ = true) :
    p.accepted = true := by
  unfold Program.accepted
  rw [htma, hnc, hlay, hjit, hdef, hmode]
  simp only [Id.run, pure, List.map, List.all, List.any, Option.getD_some,
    Bool.and_true, Bool.true_and, Bool.not_false, hname, hparams, hdir]
  have hopt : optionsOK [.flag (.symbol `tilelang.PassConfigKey.TL_ENABLE_FAST_MATH) false] = true := by
    decide
  have hnd : ([] : List Name).Nodup := List.nodup_nil
  simp only [hopt, hnd, decide_true, Bool.and_self, ↓reduceIte]
  rfl

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty parametersOK
  from VeriTile.TileLang.DSL.Accepted in
theorem forwardKernel_accepted (m n : Nat) (hasBias : Bool) :
    (forwardKernel m n hasBias).accepted = true := by
  have htma := forwardKernel_tma m n hasBias
  have hnc : (forwardKernel m n hasBias).noncoherentLoadsAccepted = true := by
    cases hasBias <;> exact noncoherentLoadsAccepted_tileLang _ rfl
  have hX := staticOK_ann2 `X m n (by decide)
  have hW := staticOK_ann1 `W n (by decide)
  have hB := staticOK_ann1 `B n (by decide)
  have hM := staticOK_ann1 `Mean m (by decide)
  have hR := staticOK_ann1 `Rstd m (by decide)
  have hY := staticOK_empty2 `Y m n (by decide)
  have hlaunch := launchOK_forward m n hasBias
  have hempty := stmtCallsEmpty_forwardKernel m n hasBias
  have hassign := assignedNames_forward m n hasBias
  cases hasBias with
  | true =>
    refine accepted_of_direct _ `layernorm_forward_bias
      [.required `X, .required `W, .required `B, .required `Mean, .required `Rstd] _
      rfl htma hnc rfl rfl rfl (by decide) (by decide) ?_
    simp only [directOK, Id.run, pure, bind, Option.bind, List.mapM, List.mapM.loop, List.reverse,
      List.reverseAux, hX, hW, hB, hM, hR, hY, staticOK_kernel, hlaunch, hempty,
      List.takeWhile, List.drop, List.length, List.filterMap, List.all,
      stmtCallsEmpty, callsEmpty, argCallsEmpty, callsEmpty_int,
      List.attach, List.attachWith, List.pmap, List.any, List.flatMap, List.map, hassign,
      assignedNames, Bool.and_true, Bool.true_and, Bool.or_false, Bool.not_false]
    with_unfolding_all rfl
  | false =>
    refine accepted_of_direct _ `layernorm_forward_nobias
      [.required `X, .required `W, .required `Mean, .required `Rstd] _
      rfl htma hnc rfl rfl rfl (by decide) (by decide) ?_
    simp only [directOK, Id.run, pure, bind, Option.bind, List.mapM, List.mapM.loop, List.reverse,
      List.reverseAux, hX, hW, hM, hR, hY, staticOK_kernel, hlaunch, hempty,
      List.takeWhile, List.drop, List.length, List.filterMap, List.all,
      stmtCallsEmpty, callsEmpty, argCallsEmpty, callsEmpty_int,
      List.attach, List.attachWith, List.pmap, List.any, List.flatMap, List.map, hassign,
      assignedNames, Bool.and_true, Bool.true_and, Bool.or_false, Bool.not_false]
    with_unfolding_all rfl

/-! ## Concrete front-end guards -/

#guard forwardBiasTemplate.accepted
#guard forwardNoBiasTemplate.accepted

#guard forwardBiasTemplate.fastMath == some false
#guard forwardNoBiasTemplate.fastMath == some false

#guard (forwardBiasAt 2 3).bind Program.signature == .ok
  ⟨`layernorm_forward_bias, [],
    [⟨`X, [.static 2, .static 3], .float32⟩, ⟨`W, [.static 3], .float32⟩,
     ⟨`B, [.static 3], .float32⟩, ⟨`Mean, [.static 2], .float32⟩, ⟨`Rstd, [.static 2], .float32⟩],
    [⟨`Y, [.static 2, .static 3], .float32⟩]⟩
#guard (forwardNoBiasAt 2 3).bind Program.signature == .ok
  ⟨`layernorm_forward_nobias, [],
    [⟨`X, [.static 2, .static 3], .float32⟩, ⟨`W, [.static 3], .float32⟩,
     ⟨`Mean, [.static 2], .float32⟩, ⟨`Rstd, [.static 2], .float32⟩],
    [⟨`Y, [.static 2, .static 3], .float32⟩]⟩

/-! ### The `**` refusal (#2782, DL-99): the original forward templates are refused, the
restatements pass, before and after binding. -/

theorem original_forwardBiasTemplate_powRefused :
    VeriTile.Bench.NanoGPT.LayerNorm.Tile.forwardBiasTemplate.powRefusal? = some powRefusal := by
  decide +kernel
theorem original_forwardNoBiasTemplate_powRefused :
    VeriTile.Bench.NanoGPT.LayerNorm.Tile.forwardNoBiasTemplate.powRefusal? = some powRefusal := by
  decide +kernel
theorem forwardBiasTemplate_powFree : forwardBiasTemplate.powRefusal? = none := by decide +kernel
theorem forwardNoBiasTemplate_powFree : forwardNoBiasTemplate.powRefusal? = none := by
  decide +kernel
#guard (forwardBiasAt 2 3).map Program.powRefusal? == .ok none
#guard (forwardNoBiasAt 2 3).map Program.powRefusal? == .ok none

end VeriTile.Bench.NanoGPT.LayerNorm.Tile.Sqrt

