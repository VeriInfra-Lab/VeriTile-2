import VeriTile.TileLang
import VeriTile.TileLang.DSL.Params
import VeriTile.TileLang.DSL.TileOps

/-! TileLang source quotations for nanoGPT's token and position embedding (K-N.3, #200).

`forwardTemplate` and `backwardTemplate` quote `embedding_forward` and
`embedding_backward` from `kernels.py` verbatim; `check_correspondence.py`
verifies exact Python-to-Lean AST and typed round-trip correspondence.

Also includes two negative-control quotations used by `Correct.lean` and `Check.lean`:
- `storeScatterBackwardTemplate`: replaces `T.atomic_add` with plain global stores,
  losing updates on repeated token IDs and violating `Spec.wteGrad` / `Spec.wteGradTied`.
- `noPosForwardTemplate`: omits `+ Wpe[pos, c]` in forward, violating `Spec.forward`. -/
namespace VeriTile.Bench.NanoGPT.Embedding.Tile

open Lean VeriTile.TileLang

/-! ### 1. Forward kernel -/

/-- Verbatim TileLang quotation of `embedding_forward(Idx, Wte, Wpe, N, T_seq, V, C)`
from `kernels.py`. -/
def forwardTemplate : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
  def embedding_forward(Idx, Wte, Wpe, N, T_seq, V, C): {
    Idx: T.Tensor([N], T.int64);
    Wte: T.Tensor([V, C], T.float32);
    Wpe: T.Tensor([T_seq, C], T.float32);
    Out = T.empty([N, C], T.float32);
    with T.Kernel(N, C, threads=1) as (n, c): {
      tok = Idx[n];
      pos = n % T_seq;
      Out[n, c] = Wte[tok, c] + Wpe[pos, c]
    };
    return Out
  }
}

/-- Device body of `embedding_forward` specialized at `T_seq`. -/
def forwardBody (T_seq : Nat) : List Statement :=
  [ .assign (.variable `tok) (.index `Idx [.atIndex (.ident `n)])
  , .assign (.variable `pos) (.binary .mod (.ident `n) (.integer T_seq))
  , .assign (.index `Out [.atIndex (.ident `n), .atIndex (.ident `c)])
      (.binary .add
        (.index `Wte [.atIndex (.ident `tok), .atIndex (.ident `c)])
        (.index `Wpe [.atIndex (.ident `pos), .atIndex (.ident `c)])) ]

/-- Specializing `forwardTemplate` at dimensions `N, T_seq, V, C`. -/
def forwardAt (N T_seq V C : Nat) : Except String Program :=
  forwardTemplate.bind [(`N, .integer N), (`T_seq, .integer T_seq), (`V, .integer V), (`C, .integer C)]

/-- Explicit bound `Program` obtained from `forwardAt N T_seq V C`. -/
def forwardKernel (N T_seq V C : Nat) : Program :=
  { forwardTemplate with
    definition := .direct ⟨`embedding_forward, [.required `Idx, .required `Wte, .required `Wpe], [
      .annotate `Idx (.list [.integer N]) (.ident `T.int64),
      .annotate `Wte (.list [.integer V, .integer C]) (.ident `T.float32),
      .annotate `Wpe (.list [.integer T_seq, .integer C]) (.ident `T.float32),
      .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer N, .integer C]), .pos (.ident `T.float32)]),
      .kernel [.pos (.integer N), .pos (.integer C), .keyword `threads (.integer 1)] [`n, `c]
        (forwardBody T_seq),
      .ret (.ident `Out)
    ]⟩ }

/-- Structural binding theorem: `forwardAt N T_seq V C` reduces definitionally to
`.ok (forwardKernel N T_seq V C)` for every `N, T_seq, V, C : Nat`. -/
theorem forwardAt_eq (N T_seq V C : Nat) :
    forwardAt N T_seq V C = .ok (forwardKernel N T_seq V C) := rfl

/-- Every bound forward instance disables fast math (`TL_ENABLE_FAST_MATH: False`). -/
theorem forwardKernel_fastMath (N T_seq V C : Nat) :
    (forwardKernel N T_seq V C).fastMath = some false := by
  with_unfolding_all rfl

open private checkProcedure hasCopy from VeriTile.TileLang.DSL.Transfer in
private theorem forwardKernel_tma (N T_seq V C : Nat) :
    (forwardKernel N T_seq V C).tmaSourcesAccepted = true := by
  simp [Program.tmaSourcesAccepted, forwardKernel, forwardTemplate,
    checkProcedure, hasCopy, forwardBody]

open private directOK staticOK launchOK valueOK argOK indexOK placeOK statementOK topAllocationOK fits
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty
  from VeriTile.TileLang.DSL.Accepted in
/-- Every bound forward instance stays inside the admitted TileLang subset. -/
theorem forwardKernel_accepted (N T_seq V C : Nat) :
    (forwardKernel N T_seq V C).accepted = true := by
  have hnc : (forwardKernel N T_seq V C).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang (forwardKernel N T_seq V C) rfl
  have htma : (forwardKernel N T_seq V C).tmaSourcesAccepted = true := forwardKernel_tma N T_seq V C
  have hvalInt : ∀ c k, valueOK .tileLang c [] (.integer k) = true := fun _ _ => by simp [valueOK]
  have hcallsInt : ∀ k, callsEmpty (.integer k) = false := fun _ => by simp [callsEmpty]
  have hfits : fits [.pos (.integer N), .pos (.integer C), .keyword `threads (.integer 1)] 2 [`threads] = true := by
    with_unfolding_all rfl
  have hst1 : staticOK .tileLang
      (.annotate `Idx (.list [.integer N]) (.ident `T.int64)) = true := by
    simp [staticOK, valueOK, hvalInt]; decide
  have hst2 : staticOK .tileLang
      (.annotate `Wte (.list [.integer V, .integer C]) (.ident `T.float32)) = true := by
    simp [staticOK, valueOK, hvalInt]; decide
  have hst3 : staticOK .tileLang
      (.annotate `Wpe (.list [.integer T_seq, .integer C]) (.ident `T.float32)) = true := by
    simp [staticOK, valueOK, hvalInt]; decide
  have hst4 : staticOK .tileLang
      (.assign (.variable `Out) (.call `T.empty [.pos (.list [.integer N, .integer C]), .pos (.ident `T.float32)])) = true := by
    simp only [staticOK, valueOK, argOK, hvalInt, List.attach, List.attachWith, List.pmap,
      List.all, Bool.and_true]
    with_unfolding_all rfl
  have hst5 : ∀ body, staticOK .tileLang
      (.kernel [.pos (.integer N), .pos (.integer C), .keyword `threads (.integer 1)] [`n, `c] body) = false :=
    fun _ => by simp [staticOK]
  have hstmtPos : statementOK .tileLang [] true
      (.assign (.variable `pos) (.binary .mod (.ident `n) (.integer T_seq))) = true := by
    simp [statementOK, placeOK, valueOK, hvalInt]; decide
  have hlaunch : launchOK .tileLang []
      (.kernel [.pos (.integer N), .pos (.integer C), .keyword `threads (.integer 1)] [`n, `c]
        (forwardBody T_seq)) = true := by
    simp only [launchOK, forwardBody, argOK, hvalInt, List.all, List.length, hfits,
      hstmtPos, Bool.or_true, Bool.and_true]
    with_unfolding_all rfl
  unfold Program.accepted
  rw [htma, hnc]
  simp only [Id.run, pure, forwardKernel, forwardTemplate,
    directOK, hst1, hst2, hst3, hst4, hst5, hlaunch,
    callsEmpty, argCallsEmpty, stmtCallsEmpty, assignedNames, hcallsInt,
    List.takeWhile, List.pmap, List.attach, List.attachWith,
    List.all, List.any, List.map, List.flatMap, List.filterMap, List.drop, List.length,
    List.count, Bool.and_true, Bool.true_and, Bool.not_false, Bool.or_false, Bool.false_or]
  simp only [forwardBody, stmtCallsEmpty, callsEmpty, indexCallsEmpty, assignedNames, hcallsInt,
    List.pmap, List.attach, List.attachWith, List.any, List.map, Bool.or_false]
  with_unfolding_all rfl

/-! ### 2. Backward kernel (`T.atomic_add`) -/

/-- Verbatim TileLang quotation of `embedding_backward(N, T_seq, V, C)` from `kernels.py`. -/
def backwardTemplate : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
  def embedding_backward(N, T_seq, V, C): {
    @T.prim_func
    def main(Idx: T.Tensor([N], T.int64), dOut: T.Tensor([N, C], T.float32), dWte: T.Tensor([V, C], T.float32), dWpe: T.Tensor([T_seq, C], T.float32)): {
      with T.Kernel(N, C, threads=1) as (n, c): {
        tok = Idx[n];
        pos = n % T_seq;
        g = dOut[n, c];
        T.atomic_add(dWte[tok, c], g);
        T.atomic_add(dWpe[pos, c], g)
      }
    };
    return main
  }
}

/-- Scalar prefix statements of `embedding_backward` specialized at `T_seq`. -/
def backwardPrefix (T_seq : Nat) : List Statement :=
  [ .assign (.variable `tok) (.index `Idx [.atIndex (.ident `n)])
  , .assign (.variable `pos) (.binary .mod (.ident `n) (.integer T_seq))
  , .assign (.variable `g) (.index `dOut [.atIndex (.ident `n), .atIndex (.ident `c)]) ]

/-- The `T.atomic_add(dWte[tok, c], g)` statement. -/
def wteAtomicStmt : Statement :=
  .invoke `T.atomic_add [.pos (.index `dWte [.atIndex (.ident `tok), .atIndex (.ident `c)]), .pos (.ident `g)]

/-- The `T.atomic_add(dWpe[pos, c], g)` statement. -/
def wpeAtomicStmt : Statement :=
  .invoke `T.atomic_add [.pos (.index `dWpe [.atIndex (.ident `pos), .atIndex (.ident `c)]), .pos (.ident `g)]

/-- Complete device body of `embedding_backward` specialized at `T_seq`. -/
def backwardBody (T_seq : Nat) : List Statement :=
  backwardPrefix T_seq ++ [wteAtomicStmt, wpeAtomicStmt]

/-- Specializing `backwardTemplate` at dimensions `N, T_seq, V, C`. -/
def backwardAt (N T_seq V C : Nat) : Except String Program :=
  backwardTemplate.bind [(`N, .integer N), (`T_seq, .integer T_seq), (`V, .integer V), (`C, .integer C)]

/-- Explicit bound `Program` obtained from `backwardAt N T_seq V C`. -/
def backwardKernel (N T_seq V C : Nat) : Program :=
  { backwardTemplate with
    definition := .factory
      ⟨`embedding_backward, [], []⟩
      []
      ⟨`main,
        [ .tensor `Idx (.list [.integer N]) (.ident `T.int64)
        , .tensor `dOut (.list [.integer N, .integer C]) (.ident `T.float32)
        , .tensor `dWte (.list [.integer V, .integer C]) (.ident `T.float32)
        , .tensor `dWpe (.list [.integer T_seq, .integer C]) (.ident `T.float32) ],
        [ .kernel [.pos (.integer N), .pos (.integer C), .keyword `threads (.integer 1)] [`n, `c]
            (backwardBody T_seq) ]⟩
      `main }

/-- Structural binding theorem: `backwardAt N T_seq V C` reduces definitionally to
`.ok (backwardKernel N T_seq V C)` for every `N, T_seq, V, C : Nat`. -/
theorem backwardAt_eq (N T_seq V C : Nat) :
    backwardAt N T_seq V C = .ok (backwardKernel N T_seq V C) := rfl

/-- Every bound backward instance disables fast math (`TL_ENABLE_FAST_MATH: False`). -/
theorem backwardKernel_fastMath (N T_seq V C : Nat) :
    (backwardKernel N T_seq V C).fastMath = some false := by
  with_unfolding_all rfl

open private checkProcedure hasCopy from VeriTile.TileLang.DSL.Transfer in
private theorem backwardKernel_tma (N T_seq V C : Nat) :
    (backwardKernel N T_seq V C).tmaSourcesAccepted = true := by
  simp [Program.tmaSourcesAccepted, backwardKernel, backwardTemplate,
    checkProcedure, hasCopy, backwardBody, backwardPrefix, wteAtomicStmt, wpeAtomicStmt]

open private staticOK launchOK parametersOK valueOK argOK placeOK statementOK fits
  from VeriTile.TileLang.DSL.Accepted in
/-- Every bound backward instance stays inside the admitted TileLang subset. -/
theorem backwardKernel_accepted (N T_seq V C : Nat) :
    (backwardKernel N T_seq V C).accepted = true := by
  have hnc : (backwardKernel N T_seq V C).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang (backwardKernel N T_seq V C) rfl
  have htma : (backwardKernel N T_seq V C).tmaSourcesAccepted = true := backwardKernel_tma N T_seq V C
  have hvalInt : ∀ c k, valueOK .tileLang c [] (.integer k) = true := fun _ _ => by simp [valueOK]
  have hfits : fits [.pos (.integer N), .pos (.integer C), .keyword `threads (.integer 1)] 2 [`threads] = true := by
    with_unfolding_all rfl
  have hparams : parametersOK .tileLang
      [ .tensor `Idx (.list [.integer N]) (.ident `T.int64)
      , .tensor `dOut (.list [.integer N, .integer C]) (.ident `T.float32)
      , .tensor `dWte (.list [.integer V, .integer C]) (.ident `T.float32)
      , .tensor `dWpe (.list [.integer T_seq, .integer C]) (.ident `T.float32) ] = true := by
    simp only [parametersOK, valueOK, hvalInt, List.attach, List.attachWith, List.pmap,
      List.all, List.map, List.dropWhile, Bool.and_true]
    with_unfolding_all rfl
  have hstK : ∀ body, staticOK .tileLang
      (.kernel [.pos (.integer N), .pos (.integer C), .keyword `threads (.integer 1)] [`n, `c] body) = false :=
    fun _ => by simp [staticOK]
  have hstmtPos : statementOK .tileLang [] true
      (.assign (.variable `pos) (.binary .mod (.ident `n) (.integer T_seq))) = true := by
    simp [statementOK, placeOK, valueOK, hvalInt]; decide
  have hlaunch : launchOK .tileLang []
      (.kernel [.pos (.integer N), .pos (.integer C), .keyword `threads (.integer 1)] [`n, `c]
        (backwardBody T_seq)) = true := by
    simp only [launchOK, backwardBody, backwardPrefix, wteAtomicStmt, wpeAtomicStmt,
      List.cons_append, List.nil_append,
      argOK, hvalInt, List.all, List.length, hfits, hstmtPos, Bool.or_true, Bool.and_true]
    with_unfolding_all rfl
  unfold Program.accepted
  rw [htma, hnc]
  simp only [Id.run, pure, bind, backwardKernel, backwardTemplate, hparams, hstK, hlaunch,
    List.dropWhile, List.forIn_nil, List.all, List.any, List.map, Bool.and_true, Bool.true_and]
  with_unfolding_all rfl

/-- Elaborated A3.6 `TileOpCall` for `T.atomic_add(dWte[tok, c], g)`. -/
def wteAtomicCall : TileOpCall :=
  ⟨`T.atomic_add,
    [ (`dst, some (.index `dWte [.atIndex (.ident `tok), .atIndex (.ident `c)]))
    , (`value, some (.ident `g)) ]⟩

/-- Elaborated A3.6 `TileOpCall` for `T.atomic_add(dWpe[pos, c], g)`. -/
def wpeAtomicCall : TileOpCall :=
  ⟨`T.atomic_add,
    [ (`dst, some (.index `dWpe [.atIndex (.ident `pos), .atIndex (.ident `c)]))
    , (`value, some (.ident `g)) ]⟩

/-- Every bound backward instance elaborates via A3.6 `Program.tileOps` to exactly
the two `T.atomic_add` calls (`dWte[tok, c]` then `dWpe[pos, c]`). -/
theorem backwardKernel_tileOps (N T_seq V C : Nat) :
    (backwardKernel N T_seq V C).tileOps = .ok [wteAtomicCall, wpeAtomicCall] := by
  have hacc := backwardKernel_accepted N T_seq V C
  unfold Program.tileOps
  rw [hacc]
  simp [backwardKernel, backwardTemplate, backwardBody, backwardPrefix,
    wteAtomicStmt, wpeAtomicStmt, wteAtomicCall, wpeAtomicCall,
    Statement.tileOps, Statement.tileOp, tileSignature?, TileSignature.binds,
    bind, pure, Except.bind, Except.pure]; rfl

/-! ### 3. Negative-control kernels -/

/-- Negative control for backward: replaces both `T.atomic_add` calls with plain global stores. -/
def storeScatterBackwardTemplate : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
  def embedding_backward_store(N, T_seq, V, C): {
    @T.prim_func
    def main(Idx: T.Tensor([N], T.int64), dOut: T.Tensor([N, C], T.float32), dWte: T.Tensor([V, C], T.float32), dWpe: T.Tensor([T_seq, C], T.float32)): {
      with T.Kernel(N, C, threads=1) as (n, c): {
        tok = Idx[n];
        pos = n % T_seq;
        g = dOut[n, c];
        dWte[tok, c] = g;
        dWpe[pos, c] = g
      }
    };
    return main
  }
}

/-- Device body of the plain-store backward negative control. -/
def storeScatterBackwardBody (T_seq : Nat) : List Statement :=
  backwardPrefix T_seq ++
    [ .assign (.index `dWte [.atIndex (.ident `tok), .atIndex (.ident `c)]) (.ident `g)
    , .assign (.index `dWpe [.atIndex (.ident `pos), .atIndex (.ident `c)]) (.ident `g) ]

/-- Specializing `storeScatterBackwardTemplate` at `N, T_seq, V, C`. -/
def storeScatterBackwardAt (N T_seq V C : Nat) : Except String Program :=
  storeScatterBackwardTemplate.bind
    [(`N, .integer N), (`T_seq, .integer T_seq), (`V, .integer V), (`C, .integer C)]

/-- Explicit bound `Program` for the plain-store backward negative control. -/
def storeScatterBackwardKernel (N T_seq V C : Nat) : Program :=
  { storeScatterBackwardTemplate with
    definition := .factory
      ⟨`embedding_backward_store, [], []⟩
      []
      ⟨`main,
        [ .tensor `Idx (.list [.integer N]) (.ident `T.int64)
        , .tensor `dOut (.list [.integer N, .integer C]) (.ident `T.float32)
        , .tensor `dWte (.list [.integer V, .integer C]) (.ident `T.float32)
        , .tensor `dWpe (.list [.integer T_seq, .integer C]) (.ident `T.float32) ],
        [ .kernel [.pos (.integer N), .pos (.integer C), .keyword `threads (.integer 1)] [`n, `c]
            (storeScatterBackwardBody T_seq) ]⟩
      `main }

theorem storeScatterBackwardAt_eq (N T_seq V C : Nat) :
    storeScatterBackwardAt N T_seq V C = .ok (storeScatterBackwardKernel N T_seq V C) := rfl

theorem storeScatterBackwardKernel_fastMath (N T_seq V C : Nat) :
    (storeScatterBackwardKernel N T_seq V C).fastMath = some false := by
  with_unfolding_all rfl

open private checkProcedure hasCopy from VeriTile.TileLang.DSL.Transfer in
private theorem storeScatterBackwardKernel_tma (N T_seq V C : Nat) :
    (storeScatterBackwardKernel N T_seq V C).tmaSourcesAccepted = true := by
  simp [Program.tmaSourcesAccepted, storeScatterBackwardKernel, storeScatterBackwardTemplate,
    checkProcedure, hasCopy, storeScatterBackwardBody, backwardPrefix]

open private staticOK launchOK parametersOK valueOK argOK placeOK statementOK fits
  from VeriTile.TileLang.DSL.Accepted in
theorem storeScatterBackwardKernel_accepted (N T_seq V C : Nat) :
    (storeScatterBackwardKernel N T_seq V C).accepted = true := by
  have hnc : (storeScatterBackwardKernel N T_seq V C).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang (storeScatterBackwardKernel N T_seq V C) rfl
  have htma : (storeScatterBackwardKernel N T_seq V C).tmaSourcesAccepted = true :=
    storeScatterBackwardKernel_tma N T_seq V C
  have hvalInt : ∀ c k, valueOK .tileLang c [] (.integer k) = true := fun _ _ => by simp [valueOK]
  have hfits : fits [.pos (.integer N), .pos (.integer C), .keyword `threads (.integer 1)] 2 [`threads] = true := by
    with_unfolding_all rfl
  have hparams : parametersOK .tileLang
      [ .tensor `Idx (.list [.integer N]) (.ident `T.int64)
      , .tensor `dOut (.list [.integer N, .integer C]) (.ident `T.float32)
      , .tensor `dWte (.list [.integer V, .integer C]) (.ident `T.float32)
      , .tensor `dWpe (.list [.integer T_seq, .integer C]) (.ident `T.float32) ] = true := by
    simp only [parametersOK, valueOK, hvalInt, List.attach, List.attachWith, List.pmap,
      List.all, List.map, List.dropWhile, Bool.and_true]
    with_unfolding_all rfl
  have hstK : ∀ body, staticOK .tileLang
      (.kernel [.pos (.integer N), .pos (.integer C), .keyword `threads (.integer 1)] [`n, `c] body) = false :=
    fun _ => by simp [staticOK]
  have hstmtPos : statementOK .tileLang [] true
      (.assign (.variable `pos) (.binary .mod (.ident `n) (.integer T_seq))) = true := by
    simp [statementOK, placeOK, valueOK, hvalInt]; decide
  have hlaunch : launchOK .tileLang []
      (.kernel [.pos (.integer N), .pos (.integer C), .keyword `threads (.integer 1)] [`n, `c]
        (storeScatterBackwardBody T_seq)) = true := by
    simp only [launchOK, storeScatterBackwardBody, backwardPrefix,
      List.cons_append, List.nil_append,
      argOK, hvalInt, List.all, List.length, hfits, hstmtPos, Bool.or_true, Bool.and_true]
    with_unfolding_all rfl
  unfold Program.accepted
  rw [htma, hnc]
  simp only [Id.run, pure, bind, storeScatterBackwardKernel, storeScatterBackwardTemplate,
    hparams, hstK, hlaunch, List.dropWhile, List.forIn_nil, List.all, List.any, List.map,
    Bool.and_true, Bool.true_and]
  with_unfolding_all rfl

/-- The plain-store backward negative control emits zero `T.atomic_add` (or other tile) ops. -/
theorem storeScatterBackwardKernel_tileOps (N T_seq V C : Nat) :
    (storeScatterBackwardKernel N T_seq V C).tileOps = .ok [] := by
  have hacc := storeScatterBackwardKernel_accepted N T_seq V C
  unfold Program.tileOps
  rw [hacc]
  simp [storeScatterBackwardKernel, storeScatterBackwardTemplate,
    storeScatterBackwardBody, backwardPrefix,
    Statement.tileOps, bind, pure, Except.bind, Except.pure]; rfl

/-- Negative control for forward: omits the position embedding `+ Wpe[pos, c]`. -/
def noPosForwardTemplate : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
  def embedding_forward_no_pos(Idx, Wte, Wpe, N, T_seq, V, C): {
    Idx: T.Tensor([N], T.int64);
    Wte: T.Tensor([V, C], T.float32);
    Wpe: T.Tensor([T_seq, C], T.float32);
    Out = T.empty([N, C], T.float32);
    with T.Kernel(N, C, threads=1) as (n, c): {
      tok = Idx[n];
      pos = n % T_seq;
      Out[n, c] = Wte[tok, c]
    };
    return Out
  }
}

/-- Device body of the no-position forward negative control. -/
def noPosForwardBody (T_seq : Nat) : List Statement :=
  [ .assign (.variable `tok) (.index `Idx [.atIndex (.ident `n)])
  , .assign (.variable `pos) (.binary .mod (.ident `n) (.integer T_seq))
  , .assign (.index `Out [.atIndex (.ident `n), .atIndex (.ident `c)])
      (.index `Wte [.atIndex (.ident `tok), .atIndex (.ident `c)]) ]

def noPosForwardAt (N T_seq V C : Nat) : Except String Program :=
  noPosForwardTemplate.bind [(`N, .integer N), (`T_seq, .integer T_seq), (`V, .integer V), (`C, .integer C)]

def noPosForwardKernel (N T_seq V C : Nat) : Program :=
  { noPosForwardTemplate with
    definition := .direct ⟨`embedding_forward_no_pos, [.required `Idx, .required `Wte, .required `Wpe], [
      .annotate `Idx (.list [.integer N]) (.ident `T.int64),
      .annotate `Wte (.list [.integer V, .integer C]) (.ident `T.float32),
      .annotate `Wpe (.list [.integer T_seq, .integer C]) (.ident `T.float32),
      .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer N, .integer C]), .pos (.ident `T.float32)]),
      .kernel [.pos (.integer N), .pos (.integer C), .keyword `threads (.integer 1)] [`n, `c]
        (noPosForwardBody T_seq),
      .ret (.ident `Out)
    ]⟩ }

theorem noPosForwardAt_eq (N T_seq V C : Nat) :
    noPosForwardAt N T_seq V C = .ok (noPosForwardKernel N T_seq V C) := rfl

theorem noPosForwardKernel_fastMath (N T_seq V C : Nat) :
    (noPosForwardKernel N T_seq V C).fastMath = some false := by
  with_unfolding_all rfl

open private checkProcedure hasCopy from VeriTile.TileLang.DSL.Transfer in
private theorem noPosForwardKernel_tma (N T_seq V C : Nat) :
    (noPosForwardKernel N T_seq V C).tmaSourcesAccepted = true := by
  simp [Program.tmaSourcesAccepted, noPosForwardKernel, noPosForwardTemplate,
    checkProcedure, hasCopy, noPosForwardBody]

open private directOK staticOK launchOK valueOK argOK indexOK placeOK statementOK topAllocationOK fits
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty
  from VeriTile.TileLang.DSL.Accepted in
theorem noPosForwardKernel_accepted (N T_seq V C : Nat) :
    (noPosForwardKernel N T_seq V C).accepted = true := by
  have hnc : (noPosForwardKernel N T_seq V C).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang (noPosForwardKernel N T_seq V C) rfl
  have htma : (noPosForwardKernel N T_seq V C).tmaSourcesAccepted = true := noPosForwardKernel_tma N T_seq V C
  have hvalInt : ∀ c k, valueOK .tileLang c [] (.integer k) = true := fun _ _ => by simp [valueOK]
  have hcallsInt : ∀ k, callsEmpty (.integer k) = false := fun _ => by simp [callsEmpty]
  have hfits : fits [.pos (.integer N), .pos (.integer C), .keyword `threads (.integer 1)] 2 [`threads] = true := by
    with_unfolding_all rfl
  have hst1 : staticOK .tileLang
      (.annotate `Idx (.list [.integer N]) (.ident `T.int64)) = true := by
    simp [staticOK, valueOK, hvalInt]; decide
  have hst2 : staticOK .tileLang
      (.annotate `Wte (.list [.integer V, .integer C]) (.ident `T.float32)) = true := by
    simp [staticOK, valueOK, hvalInt]; decide
  have hst3 : staticOK .tileLang
      (.annotate `Wpe (.list [.integer T_seq, .integer C]) (.ident `T.float32)) = true := by
    simp [staticOK, valueOK, hvalInt]; decide
  have hst4 : staticOK .tileLang
      (.assign (.variable `Out) (.call `T.empty [.pos (.list [.integer N, .integer C]), .pos (.ident `T.float32)])) = true := by
    simp only [staticOK, valueOK, argOK, hvalInt, List.attach, List.attachWith, List.pmap,
      List.all, Bool.and_true]
    with_unfolding_all rfl
  have hst5 : ∀ body, staticOK .tileLang
      (.kernel [.pos (.integer N), .pos (.integer C), .keyword `threads (.integer 1)] [`n, `c] body) = false :=
    fun _ => by simp [staticOK]
  have hstmtPos : statementOK .tileLang [] true
      (.assign (.variable `pos) (.binary .mod (.ident `n) (.integer T_seq))) = true := by
    simp [statementOK, placeOK, valueOK, hvalInt]; decide
  have hlaunch : launchOK .tileLang []
      (.kernel [.pos (.integer N), .pos (.integer C), .keyword `threads (.integer 1)] [`n, `c]
        (noPosForwardBody T_seq)) = true := by
    simp only [launchOK, noPosForwardBody, argOK, hvalInt, List.all, List.length, hfits,
      hstmtPos, Bool.or_true, Bool.and_true]
    with_unfolding_all rfl
  unfold Program.accepted
  rw [htma, hnc]
  simp only [Id.run, pure, noPosForwardKernel, noPosForwardTemplate,
    directOK, hst1, hst2, hst3, hst4, hst5, hlaunch,
    callsEmpty, argCallsEmpty, stmtCallsEmpty, assignedNames, hcallsInt,
    List.takeWhile, List.pmap, List.attach, List.attachWith,
    List.all, List.any, List.map, List.flatMap, List.filterMap, List.drop, List.length,
    List.count, Bool.and_true, Bool.true_and, Bool.not_false, Bool.or_false, Bool.false_or]
  simp only [noPosForwardBody, stmtCallsEmpty, callsEmpty, indexCallsEmpty, assignedNames, hcallsInt,
    List.pmap, List.attach, List.attachWith, List.any, List.map, Bool.or_false]
  with_unfolding_all rfl

/-! ### 4. Executable admission, signature, and fast-math guards -/

#guard forwardTemplate.accepted
#guard forwardTemplate.fastMath == some false
#guard (forwardAt 3 2 3 2).map Program.accepted == .ok true
#guard (forwardAt 3 2 3 2).bind Program.signature == .ok
  ⟨`embedding_forward, [],
    [ ⟨`Idx, [.static 3], .int64⟩
    , ⟨`Wte, [.static 3, .static 2], .float32⟩
    , ⟨`Wpe, [.static 2, .static 2], .float32⟩ ],
    [ ⟨`Out, [.static 3, .static 2], .float32⟩ ]⟩

#guard backwardTemplate.accepted
#guard backwardTemplate.fastMath == some false
#guard (backwardAt 3 2 3 2).map Program.accepted == .ok true
#guard (backwardAt 3 2 3 2).bind Program.signature == .ok
  ⟨`main, [],
    [ ⟨`Idx, [.static 3], .int64⟩
    , ⟨`dOut, [.static 3, .static 2], .float32⟩
    , ⟨`dWte, [.static 3, .static 2], .float32⟩
    , ⟨`dWpe, [.static 2, .static 2], .float32⟩ ],
    []⟩

#guard storeScatterBackwardTemplate.accepted
#guard storeScatterBackwardTemplate.fastMath == some false
#guard noPosForwardTemplate.accepted
#guard noPosForwardTemplate.fastMath == some false

end VeriTile.Bench.NanoGPT.Embedding.Tile
