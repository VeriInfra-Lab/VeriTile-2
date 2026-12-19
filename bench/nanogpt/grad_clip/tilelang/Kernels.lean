import VeriTile.TileLang
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Meta.StatementAudit

/-! Native TileLang quotations for nanoGPT L2 gradient clipping (#219),
matching `bench/nanogpt/grad_clip/tilelang/kernels.py` and
`bench/nanogpt/grad_clip/Spec.lean`.

Three device kernels, all with `TL_ENABLE_FAST_MATH: False`:
1. `reduceTileKernel`: factory kernel reducing each tile of `X : T.Tensor([N], T.float32)`
   into `Partial[BASE + pid : BASE + pid + 1]` via `T.clear`, `T.Parallel(BLOCK)`,
   static `if SQUARE:` (specialized by `Program.expand`), `T.reduce_sum`, and `T.copy`.
2. `coefficientKernel`: direct scalar kernel computing `norm = Total[0] ** 0.5` and
   `coeff = T.min(1.0, MaxNorm[0] / (norm + 1.0e-6))`, writing `Norm[0]` and returning
   `Coeff = T.empty([1], T.float32)`. Directly executable via `Program.evalFloatThread`.
3. `scaleKernel`: factory kernel scaling `Grad[pid * BLOCK + i]` in-place by `Coeff[0]`
   inside `T.Parallel(BLOCK)` with tail guard `pid * BLOCK + i < N`.

Also defines `unclampedCoefficientKernel` (omitting `T.min(1.0, ...)`) for the
direct-execution negative control in `Correct.lean` and `Check.lean`. -/
namespace VeriTile.Bench.NanoGPT.GradClip.TileLang
open VeriTile.TileLang

def reduceTileKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def reduce_tile(N, BLOCK, BASE, NUM_BLOCKS, OUT_LEN, SQUARE): {
    @T.prim_func def main(X: T.Tensor([N], T.float32), Partial: T.Tensor([OUT_LEN], T.float32)): {
      with T.Kernel(NUM_BLOCKS, threads=128) as pid: {
        tile = T.alloc_fragment([BLOCK], T.float32);
        acc = T.alloc_fragment([1], T.float32);
        T.clear(tile);
        for i in T.Parallel(BLOCK): {
          if pid * BLOCK + i < N: {
            if SQUARE: {
              tile[i] = X[pid * BLOCK + i] * X[pid * BLOCK + i]
            } else: {
              tile[i] = X[pid * BLOCK + i]
            }
          }
        };
        T.reduce_sum(tile, acc, dim=0);
        T.copy(acc, Partial[BASE + pid : BASE + pid + 1])
      }
    };
    return main
  }
}

def coefficientKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def coefficient(Total, MaxNorm, Norm): {
    Total: T.Tensor([1], T.float32);
    MaxNorm: T.Tensor([1], T.float32);
    Norm: T.Tensor([1], T.float32);
    Coeff = T.empty([1], T.float32);
    with T.Kernel(1, threads=1) as pid: {
      norm = Total[0] ** 0.5;
      coeff = T.min(1.0, MaxNorm[0] / (norm + 1.0e-6));
      Norm[0] = norm;
      Coeff[0] = coeff
    };
    return Coeff
  }
}

def scaleKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def scale(N, BLOCK, NUM_BLOCKS): {
    @T.prim_func def main(Grad: T.Tensor([N], T.float32), Coeff: T.Tensor([1], T.float32)): {
      with T.Kernel(NUM_BLOCKS, threads=128) as pid: {
        for i in T.Parallel(BLOCK): {
          if pid * BLOCK + i < N: {
            Grad[pid * BLOCK + i] = Coeff[0] * Grad[pid * BLOCK + i]
          }
        }
      }
    };
    return main
  }
}

/-! ### Explicit AST components and bound / expanded forms -/

def normExpr : Value :=
  .binary .pow (.index `Total [.atIndex (.integer 0)]) (.decimal "0.5")

def rawRatioExpr : Value :=
  .binary .div
    (.index `MaxNorm [.atIndex (.integer 0)])
    (.binary .add (.ident `norm) (.decimal "1.0e-6"))

def coeffExpr (clamped : Bool := true) : Value :=
  if clamped then .call `T.min [.pos (.decimal "1.0"), .pos rawRatioExpr]
  else rawRatioExpr

def coefficientBody (clamped : Bool := true) : List Statement :=
  [.assign (.variable `norm) normExpr,
   .assign (.variable `coeff) (coeffExpr clamped),
   .assign (.index `Norm [.atIndex (.integer 0)]) (.ident `norm),
   .assign (.index `Coeff [.atIndex (.integer 0)]) (.ident `coeff)]

/-- Negative-control variant of `coefficientKernel` omitting `T.min(1.0, ...)`. -/
def unclampedCoefficientKernel : Program :=
  { coefficientKernel with
    definition := .direct {
      name := `coefficient
      params := [.required `Total, .required `MaxNorm, .required `Norm]
      body := [
        .annotate `Total (.list [.integer 1]) (.ident `T.float32),
        .annotate `MaxNorm (.list [.integer 1]) (.ident `T.float32),
        .annotate `Norm (.list [.integer 1]) (.ident `T.float32),
        .assign (.variable `Coeff) (.call `T.empty [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
        .kernel [.pos (.integer 1), .keyword `threads (.integer 1)] [`pid] (coefficientBody false),
        .ret (.ident `Coeff)
      ]
    } }

private def tileIdxVal (block : Nat) : Value :=
  .binary .add (.binary .mul (.ident `pid) (.integer block)) (.ident `i)

def reduceTileLoopBody (n block : Nat) (sq : Bool) : List Statement :=
  let idx := tileIdxVal block
  [.branch (.binary .lt idx (.integer n))
    [.branch (.boolean sq)
      [.assign (.index `tile [.atIndex (.ident `i)])
        (.binary .mul (.index `X [.atIndex idx]) (.index `X [.atIndex idx]))]
      [.assign (.index `tile [.atIndex (.ident `i)])
        (.index `X [.atIndex idx])]]
    []]

def reduceTileExpandedLoopBody (n block : Nat) (sq : Bool) : List Statement :=
  let idx := tileIdxVal block
  [.branch (.binary .lt idx (.integer n))
    [if sq then
       .assign (.index `tile [.atIndex (.ident `i)])
         (.binary .mul (.index `X [.atIndex idx]) (.index `X [.atIndex idx]))
     else
       .assign (.index `tile [.atIndex (.ident `i)])
         (.index `X [.atIndex idx])]
    []]

def reduceTileCopyDst (base : Nat) : Value :=
  .index `Partial [.slice
    (some (.binary .add (.integer base) (.ident `pid)))
    (some (.binary .add (.binary .add (.integer base) (.ident `pid)) (.integer 1)))]

def reduceTileBound (n block base numBlocks outLen : Nat) (sq : Bool) : Program :=
  { reduceTileKernel with
    definition := .factory
      { name := `reduce_tile, params := [], body := [] }
      []
      { name := `main
        params := [
          .tensor `X (.list [.integer n]) (.ident `T.float32),
          .tensor `Partial (.list [.integer outLen]) (.ident `T.float32)
        ]
        body := [
          .kernel [.pos (.integer numBlocks), .keyword `threads (.integer 128)] [`pid] [
            .assign (.variable `tile)
              (.call `T.alloc_fragment [.pos (.list [.integer block]), .pos (.ident `T.float32)]),
            .assign (.variable `acc)
              (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
            .invoke `T.clear [.pos (.ident `tile)],
            .loop [`i] `T.Parallel [.pos (.integer block)] (reduceTileLoopBody n block sq),
            .invoke `T.reduce_sum [.pos (.ident `tile), .pos (.ident `acc), .keyword `dim (.integer 0)],
            .invoke `T.copy [.pos (.ident `acc), .pos (reduceTileCopyDst base)]
          ]
        ] }
      `main }

def reduceTileExpanded (n block base numBlocks outLen : Nat) (sq : Bool) : Program :=
  { reduceTileKernel with
    definition := .factory
      { name := `reduce_tile, params := [], body := [] }
      []
      { name := `main
        params := [
          .tensor `X (.list [.integer n]) (.ident `T.float32),
          .tensor `Partial (.list [.integer outLen]) (.ident `T.float32)
        ]
        body := [
          .kernel [.pos (.integer numBlocks), .keyword `threads (.integer 128)] [`pid] [
            .assign (.variable `tile)
              (.call `T.alloc_fragment [.pos (.list [.integer block]), .pos (.ident `T.float32)]),
            .assign (.variable `acc)
              (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
            .invoke `T.clear [.pos (.ident `tile)],
            .loop [`i] `T.Parallel [.pos (.integer block)] (reduceTileExpandedLoopBody n block sq),
            .invoke `T.reduce_sum [.pos (.ident `tile), .pos (.ident `acc), .keyword `dim (.integer 0)],
            .invoke `T.copy [.pos (.ident `acc), .pos (reduceTileCopyDst base)]
          ]
        ] }
      `main }

def scaleLoopBody (n block : Nat) : List Statement :=
  let idx := tileIdxVal block
  [.branch (.binary .lt idx (.integer n))
    [.assign (.index `Grad [.atIndex idx])
      (.binary .mul (.index `Coeff [.atIndex (.integer 0)]) (.index `Grad [.atIndex idx]))]
    []]

def scaleBound (n block numBlocks : Nat) : Program :=
  { scaleKernel with
    definition := .factory
      { name := `scale, params := [], body := [] }
      []
      { name := `main
        params := [
          .tensor `Grad (.list [.integer n]) (.ident `T.float32),
          .tensor `Coeff (.list [.integer 1]) (.ident `T.float32)
        ]
        body := [
          .kernel [.pos (.integer numBlocks), .keyword `threads (.integer 128)] [`pid] [
            .loop [`i] `T.Parallel [.pos (.integer block)] (scaleLoopBody n block)
          ]
        ] }
      `main }

/-! ### Binding, admission, fast-math, tileOps, loops, and expansion theorems -/

/-- Specializing `reduceTileKernel` via `Program.bind` produces `reduceTileBound`. -/
theorem reduceTileKernel_bind (n block base numBlocks outLen : Nat) (sq : Bool) :
    reduceTileKernel.bind [
      (`N, .integer n), (`BLOCK, .integer block), (`BASE, .integer base),
      (`NUM_BLOCKS, .integer numBlocks), (`OUT_LEN, .integer outLen),
      (`SQUARE, .boolean sq)] =
    .ok (reduceTileBound n block base numBlocks outLen sq) := rfl

/-- Specializing `scaleKernel` via `Program.bind` produces `scaleBound`. -/
theorem scaleKernel_bind (n block numBlocks : Nat) :
    scaleKernel.bind [(`N, .integer n), (`BLOCK, .integer block), (`NUM_BLOCKS, .integer numBlocks)] =
    .ok (scaleBound n block numBlocks) := rfl

theorem reduceTileKernel_accepted : reduceTileKernel.accepted = true := by
  with_unfolding_all rfl

theorem coefficientKernel_accepted : coefficientKernel.accepted = true := by
  with_unfolding_all rfl

theorem unclampedCoefficientKernel_accepted : unclampedCoefficientKernel.accepted = true := by
  with_unfolding_all rfl

theorem scaleKernel_accepted : scaleKernel.accepted = true := by
  with_unfolding_all rfl

theorem reduceTileKernel_fastMath : reduceTileKernel.fastMath = some false := rfl
theorem coefficientKernel_fastMath : coefficientKernel.fastMath = some false := rfl
theorem unclampedCoefficientKernel_fastMath : unclampedCoefficientKernel.fastMath = some false := rfl
theorem scaleKernel_fastMath : scaleKernel.fastMath = some false := rfl

theorem reduceTileBound_fastMath (n block base numBlocks outLen : Nat) (sq : Bool) :
    (reduceTileBound n block base numBlocks outLen sq).fastMath = some false := rfl

theorem reduceTileExpanded_fastMath (n block base numBlocks outLen : Nat) (sq : Bool) :
    (reduceTileExpanded n block base numBlocks outLen sq).fastMath = some false := rfl

theorem scaleBound_fastMath (n block numBlocks : Nat) :
    (scaleBound n block numBlocks).fastMath = some false := rfl

open private checkProcedure hasCopy from VeriTile.TileLang.DSL.Transfer in
private theorem reduceTileBound_tma (n block base numBlocks outLen : Nat) (sq : Bool) :
    (reduceTileBound n block base numBlocks outLen sq).tmaSourcesAccepted = true := by
  unfold Program.tmaSourcesAccepted checkProcedure
  simp [reduceTileBound, reduceTileLoopBody, tileIdxVal, reduceTileCopyDst, hasCopy]

open private checkProcedure hasCopy from VeriTile.TileLang.DSL.Transfer in
private theorem reduceTileExpanded_tma (n block base numBlocks outLen : Nat) (sq : Bool) :
    (reduceTileExpanded n block base numBlocks outLen sq).tmaSourcesAccepted = true := by
  unfold Program.tmaSourcesAccepted checkProcedure
  cases sq <;>
    simp [reduceTileExpanded, reduceTileExpandedLoopBody, tileIdxVal, reduceTileCopyDst, hasCopy]

open private checkProcedure hasCopy from VeriTile.TileLang.DSL.Transfer in
private theorem scaleBound_tma (n block numBlocks : Nat) :
    (scaleBound n block numBlocks).tmaSourcesAccepted = true := by
  unfold Program.tmaSourcesAccepted checkProcedure
  simp [scaleBound, scaleLoopBody, tileIdxVal, hasCopy]

open private Context.iterator callAllowed from VeriTile.TileLang.DSL.Accepted in
private theorem callAllowed_parallel (block : Nat) :
    callAllowed .tileLang Context.iterator [] `T.Parallel [.pos (.integer block)] = true := rfl

open private Context.expression callAllowed from VeriTile.TileLang.DSL.Accepted in
private theorem callAllowed_allocFrag (block : Nat) :
    callAllowed .tileLang Context.expression [] `T.alloc_fragment
      [.pos (.list [.integer block]), .pos (.ident `T.float32)] = true := rfl

open private statementOK topAllocationOK from VeriTile.TileLang.DSL.Accepted in
private theorem stmtOK_allocAcc :
    statementOK .tileLang [] true
      (.assign (.variable `acc) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)])) = true := by
  with_unfolding_all rfl

open private statementOK from VeriTile.TileLang.DSL.Accepted in
private theorem stmtOK_clearTile :
    statementOK .tileLang [] true (.invoke `T.clear [.pos (.ident `tile)]) = true := by
  with_unfolding_all rfl

open private statementOK from VeriTile.TileLang.DSL.Accepted in
private theorem stmtOK_reduceSum :
    statementOK .tileLang [] true
      (.invoke `T.reduce_sum [.pos (.ident `tile), .pos (.ident `acc), .keyword `dim (.integer 0)]) = true := by
  with_unfolding_all rfl

open private optionsOK from VeriTile.TileLang.DSL.Accepted in
private theorem optionsOK_fastMathFalse :
    optionsOK (reduceTileKernel.jit.getD []) = true := by
  with_unfolding_all rfl

open private valueOK argOK indexOK placeOK statementOK from VeriTile.TileLang.DSL.Accepted in
private theorem stmtOK_tileAlloc (block : Nat) :
    statementOK .tileLang [] true
      (.assign (.variable `tile)
        (.call `T.alloc_fragment [.pos (.list [.integer block]), .pos (.ident `T.float32)])) = true := by
  have hvalNat : ∀ (c : _) (k : Nat), valueOK .tileLang c [] (.integer k) = true :=
    fun _ _ => by simp [valueOK]
  simp only [statementOK, placeOK, valueOK, argOK, callAllowed_allocFrag, hvalNat,
    List.all, List.attach, List.attachWith, List.pmap, Bool.and_true, Bool.true_and]
  with_unfolding_all rfl

open private valueOK argOK indexOK statementOK from VeriTile.TileLang.DSL.Accepted in
private theorem stmtOK_copy (base : Nat) :
    statementOK .tileLang [] true
      (.invoke `T.copy [.pos (.ident `acc), .pos (reduceTileCopyDst base)]) = true := by
  have hvalNat : ∀ (c : _) (k : Nat), valueOK .tileLang c [] (.integer k) = true :=
    fun _ _ => by simp [valueOK]
  simp only [reduceTileCopyDst, statementOK, valueOK, argOK, indexOK, hvalNat,
    List.all, List.attach, List.attachWith, List.pmap, Bool.and_true]
  with_unfolding_all rfl

open private parametersOK valueOK from VeriTile.TileLang.DSL.Accepted in
private theorem paramsOK_reduceMain (n outLen : Nat) :
    parametersOK .tileLang [
      .tensor `X (.list [.integer n]) (.ident `T.float32),
      .tensor `Partial (.list [.integer outLen]) (.ident `T.float32)] = true := by
  have hvalNat : ∀ (c : _) (k : Nat), valueOK .tileLang c [] (.integer k) = true :=
    fun _ _ => by simp [valueOK]
  simp only [parametersOK, valueOK, hvalNat, List.all, List.map, List.attach, List.attachWith,
    List.pmap, Bool.and_true, Bool.true_and]
  with_unfolding_all rfl

open private parametersOK valueOK from VeriTile.TileLang.DSL.Accepted in
private theorem paramsOK_scaleMain (n : Nat) :
    parametersOK .tileLang [
      .tensor `Grad (.list [.integer n]) (.ident `T.float32),
      .tensor `Coeff (.list [.integer 1]) (.ident `T.float32)] = true := by
  have hvalNat : ∀ (c : _) (k : Nat), valueOK .tileLang c [] (.integer k) = true :=
    fun _ _ => by simp [valueOK]
  simp only [parametersOK, valueOK, hvalNat, List.all, List.map, List.attach, List.attachWith,
    List.pmap, Bool.and_true, Bool.true_and]
  with_unfolding_all rfl

private theorem reduceTileKernel_meta :
    reduceTileKernel.mode = .tileLang ∧ reduceTileKernel.layouts = [] := ⟨rfl, rfl⟩

private theorem scaleKernel_meta :
    scaleKernel.mode = .tileLang ∧ scaleKernel.layouts = [] := ⟨rfl, rfl⟩

private theorem decide_nodup_nil : decide ([] : List Lean.Name).Nodup = true := rfl

private theorem forIn_nil_id {α β : Type} (init : β) (f : α → β → Id (ForInStep β)) :
    (forIn ([] : List α) init f : Id β) = pure init := rfl

set_option maxRecDepth 16384 in
open private optionsOK parametersOK staticOK launchOK topAllocationOK statementOK
    valueOK argOK indexOK placeOK
    from VeriTile.TileLang.DSL.Accepted in
/-- Every bound `reduceTileBound` instance stays inside the admitted TileLang subset. -/
theorem reduceTileBound_accepted (n block base numBlocks outLen : Nat) (sq : Bool) :
    (reduceTileBound n block base numBlocks outLen sq).accepted = true := by
  have htma := reduceTileBound_tma n block base numBlocks outLen sq
  have hnc : (reduceTileBound n block base numBlocks outLen sq).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have hvalNat : ∀ (c : _) (k : Nat), valueOK .tileLang c [] (.integer k) = true :=
    fun _ _ => by simp [valueOK]
  have hvalBool : ∀ (c : _) (b : Bool), valueOK .tileLang c [] (.boolean b) = true :=
    fun _ _ => by simp [valueOK]
  have hloop : statementOK .tileLang [] true
      (.loop [`i] `T.Parallel [.pos (.integer block)] (reduceTileLoopBody n block sq)) = true := by
    simp only [reduceTileLoopBody, tileIdxVal, statementOK, placeOK, valueOK, argOK, indexOK,
      callAllowed_parallel, hvalNat, hvalBool, List.all, List.attach, List.attachWith, List.pmap,
      List.isEmpty, Bool.and_true, Bool.true_and, Bool.not_false]
    with_unfolding_all rfl
  have hlaunch : launchOK .tileLang []
      (.kernel [.pos (.integer numBlocks), .keyword `threads (.integer 128)] [`pid] [
        .assign (.variable `tile)
          (.call `T.alloc_fragment [.pos (.list [.integer block]), .pos (.ident `T.float32)]),
        .assign (.variable `acc)
          (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
        .invoke `T.clear [.pos (.ident `tile)],
        .loop [`i] `T.Parallel [.pos (.integer block)] (reduceTileLoopBody n block sq),
        .invoke `T.reduce_sum [.pos (.ident `tile), .pos (.ident `acc), .keyword `dim (.integer 0)],
        .invoke `T.copy [.pos (.ident `acc), .pos (reduceTileCopyDst base)]
      ]) = true := by
    simp only [launchOK, argOK, hvalNat, stmtOK_tileAlloc, stmtOK_allocAcc,
      stmtOK_clearTile, hloop, stmtOK_reduceSum, stmtOK_copy,
      List.all, Bool.or_true, Bool.and_true]
    with_unfolding_all rfl
  have hhdr : (`reduce_tile != `main && sourceIdentifier `reduce_tile && sourceIdentifier `main &&
      `main == `main && parametersOK .tileLang []) = true := by with_unfolding_all rfl
  unfold Program.accepted
  rw [htma, hnc]
  simp only [Id.run, reduceTileBound, reduceTileKernel_meta.1, reduceTileKernel_meta.2,
    optionsOK_fastMathFalse, paramsOK_reduceMain, staticOK, hhdr, decide_nodup_nil,
    List.dropWhile, List.all, List.any, List.map, Bool.and_true, Bool.not_false,
    ↓reduceIte, forIn_nil_id, Pure.pure, Bind.bind, hlaunch]

set_option maxRecDepth 16384 in
open private optionsOK parametersOK staticOK launchOK topAllocationOK statementOK
    valueOK argOK indexOK placeOK
    from VeriTile.TileLang.DSL.Accepted in
/-- Every expanded `reduceTileExpanded` instance stays inside the admitted TileLang subset. -/
theorem reduceTileExpanded_accepted (n block base numBlocks outLen : Nat) (sq : Bool) :
    (reduceTileExpanded n block base numBlocks outLen sq).accepted = true := by
  have htma := reduceTileExpanded_tma n block base numBlocks outLen sq
  have hnc : (reduceTileExpanded n block base numBlocks outLen sq).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have hvalNat : ∀ (c : _) (k : Nat), valueOK .tileLang c [] (.integer k) = true :=
    fun _ _ => by simp [valueOK]
  have hloop : statementOK .tileLang [] true
      (.loop [`i] `T.Parallel [.pos (.integer block)] (reduceTileExpandedLoopBody n block sq)) = true := by
    cases sq <;> (
      simp only [reduceTileExpandedLoopBody, tileIdxVal, ↓reduceIte, Bool.false_eq_true,
        statementOK, placeOK, valueOK, argOK, indexOK,
        callAllowed_parallel, hvalNat, List.all, List.attach, List.attachWith, List.pmap,
        List.isEmpty, Bool.and_true, Bool.true_and, Bool.not_false]
      with_unfolding_all rfl)
  have hlaunch : launchOK .tileLang []
      (.kernel [.pos (.integer numBlocks), .keyword `threads (.integer 128)] [`pid] [
        .assign (.variable `tile)
          (.call `T.alloc_fragment [.pos (.list [.integer block]), .pos (.ident `T.float32)]),
        .assign (.variable `acc)
          (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
        .invoke `T.clear [.pos (.ident `tile)],
        .loop [`i] `T.Parallel [.pos (.integer block)] (reduceTileExpandedLoopBody n block sq),
        .invoke `T.reduce_sum [.pos (.ident `tile), .pos (.ident `acc), .keyword `dim (.integer 0)],
        .invoke `T.copy [.pos (.ident `acc), .pos (reduceTileCopyDst base)]
      ]) = true := by
    simp only [launchOK, argOK, hvalNat, stmtOK_tileAlloc, stmtOK_allocAcc,
      stmtOK_clearTile, hloop, stmtOK_reduceSum, stmtOK_copy,
      List.all, Bool.or_true, Bool.and_true]
    with_unfolding_all rfl
  have hhdr : (`reduce_tile != `main && sourceIdentifier `reduce_tile && sourceIdentifier `main &&
      `main == `main && parametersOK .tileLang []) = true := by with_unfolding_all rfl
  unfold Program.accepted
  rw [htma, hnc]
  simp only [Id.run, reduceTileExpanded, reduceTileKernel_meta.1, reduceTileKernel_meta.2,
    optionsOK_fastMathFalse, paramsOK_reduceMain, staticOK, hhdr, decide_nodup_nil,
    List.dropWhile, List.all, List.any, List.map, Bool.and_true, Bool.not_false,
    ↓reduceIte, forIn_nil_id, Pure.pure, Bind.bind, hlaunch]

set_option maxRecDepth 16384 in
open private optionsOK parametersOK staticOK launchOK topAllocationOK statementOK
    valueOK argOK indexOK placeOK
    from VeriTile.TileLang.DSL.Accepted in
/-- Every bound `scaleBound` instance stays inside the admitted TileLang subset. -/
theorem scaleBound_accepted (n block numBlocks : Nat) :
    (scaleBound n block numBlocks).accepted = true := by
  have htma := scaleBound_tma n block numBlocks
  have hnc : (scaleBound n block numBlocks).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have hvalNat : ∀ (c : _) (k : Nat), valueOK .tileLang c [] (.integer k) = true :=
    fun _ _ => by simp [valueOK]
  have hloop : statementOK .tileLang [] true
      (.loop [`i] `T.Parallel [.pos (.integer block)] (scaleLoopBody n block)) = true := by
    simp only [scaleLoopBody, tileIdxVal, statementOK, placeOK, valueOK, argOK, indexOK,
      callAllowed_parallel, hvalNat, List.all, List.attach, List.attachWith, List.pmap,
      List.isEmpty, Bool.and_true, Bool.true_and, Bool.not_false]
    with_unfolding_all rfl
  have hlaunch : launchOK .tileLang []
      (.kernel [.pos (.integer numBlocks), .keyword `threads (.integer 128)] [`pid] [
        .loop [`i] `T.Parallel [.pos (.integer block)] (scaleLoopBody n block)
      ]) = true := by
    simp only [launchOK, argOK, hvalNat, hloop, List.all, Bool.or_true, Bool.and_true]
    with_unfolding_all rfl
  have hopt : optionsOK (scaleKernel.jit.getD []) = true := by with_unfolding_all rfl
  have hhdr : (`scale != `main && sourceIdentifier `scale && sourceIdentifier `main &&
      `main == `main && parametersOK .tileLang []) = true := by with_unfolding_all rfl
  unfold Program.accepted
  rw [htma, hnc]
  simp only [Id.run, scaleBound, scaleKernel_meta.1, scaleKernel_meta.2,
    hopt, paramsOK_scaleMain, staticOK, hhdr, decide_nodup_nil,
    List.dropWhile, List.all, List.any, List.map, Bool.and_true, Bool.not_false,
    ↓reduceIte, forIn_nil_id, Pure.pure, Bind.bind, hlaunch]

/-! ### A3.6 `tileOps` and A3.5 `loops` inspection -/

/-- The exact A3.6 tile-operator calls extracted from `reduceTileBound`:
`T.clear(tile)`, `T.reduce_sum(tile, acc, dim=0)`, and `T.copy(acc, Partial[base + pid : base + pid + 1])`. -/
def reduceTileExpectedOps (base : Nat) : List TileOpCall :=
  [ ⟨`T.clear, [(`buffer, some (.ident `tile))]⟩,
    ⟨`T.reduce_sum, [(`buffer, some (.ident `tile)), (`out, some (.ident `acc)),
      (`dim, some (.integer 0)), (`clear, none)]⟩,
    ⟨`T.copy, [(`src, some (.ident `acc)), (`dst, some (reduceTileCopyDst base))]⟩ ]

private theorem tileOp_clear :
    Statement.tileOp (.invoke `T.clear [.pos (.ident `tile)]) =
      .ok ⟨`T.clear, [(`buffer, some (.ident `tile))]⟩ := rfl

private theorem tileOp_reduceSum :
    Statement.tileOp (.invoke `T.reduce_sum
        [.pos (.ident `tile), .pos (.ident `acc), .keyword `dim (.integer 0)]) =
      .ok ⟨`T.reduce_sum, [(`buffer, some (.ident `tile)), (`out, some (.ident `acc)),
        (`dim, some (.integer 0)), (`clear, none)]⟩ := rfl

private theorem tileOp_copy (base : Nat) :
    Statement.tileOp (.invoke `T.copy [.pos (.ident `acc), .pos (reduceTileCopyDst base)]) =
      .ok ⟨`T.copy, [(`src, some (.ident `acc)), (`dst, some (reduceTileCopyDst base))]⟩ := rfl

/-- A3.6 `tileOps` on `reduceTileBound` extracts the three signed-contract tile ops in source order. -/
theorem reduceTileBound_tileOps (n block base numBlocks outLen : Nat) (sq : Bool) :
    (reduceTileBound n block base numBlocks outLen sq).tileOps =
      .ok (reduceTileExpectedOps base) := by
  have hloop : Statement.tileOps
      (.loop [`i] `T.Parallel [.pos (.integer block)] (reduceTileLoopBody n block sq)) = [] := by
    simp [reduceTileLoopBody, Statement.tileOps]
  unfold Program.tileOps
  rw [reduceTileBound_accepted n block base numBlocks outLen sq]
  simp only [reduceTileBound, reduceTileKernel_meta.1, reduceTileExpectedOps, Statement.tileOps,
    hloop, tileSignature?, Option.isSome_some, ↓reduceIte,
    show (Mode.tileLang == Mode.tileLang) = true from rfl,
    List.flatMap, List.map, List.flatten, List.append_eq, List.attach, List.attachWith, List.pmap,
    List.append_nil, List.nil_append, List.cons_append, List.mapM, List.mapM.loop,
    List.reverse, List.reverseAux, tileOp_clear, tileOp_reduceSum, tileOp_copy,
    Bind.bind, Except.bind, Pure.pure, Except.pure]

/-- A3.6 `tileOps` on `reduceTileExpanded` extracts the exact same three tile ops. -/
theorem reduceTileExpanded_tileOps (n block base numBlocks outLen : Nat) (sq : Bool) :
    (reduceTileExpanded n block base numBlocks outLen sq).tileOps =
      .ok (reduceTileExpectedOps base) := by
  have hloop : Statement.tileOps
      (.loop [`i] `T.Parallel [.pos (.integer block)] (reduceTileExpandedLoopBody n block sq)) = [] := by
    cases sq <;> simp [reduceTileExpandedLoopBody, Statement.tileOps]
  unfold Program.tileOps
  rw [reduceTileExpanded_accepted n block base numBlocks outLen sq]
  simp only [reduceTileExpanded, reduceTileKernel_meta.1, reduceTileExpectedOps, Statement.tileOps,
    hloop, tileSignature?, Option.isSome_some, ↓reduceIte,
    show (Mode.tileLang == Mode.tileLang) = true from rfl,
    List.flatMap, List.map, List.flatten, List.append_eq, List.attach, List.attachWith, List.pmap,
    List.append_nil, List.nil_append, List.cons_append, List.mapM, List.mapM.loop,
    List.reverse, List.reverseAux, tileOp_clear, tileOp_reduceSum, tileOp_copy,
    Bind.bind, Except.bind, Pure.pure, Except.pure]

private theorem loopForm_parallel (block : Nat) (body : List Statement) :
    Statement.loopForm (.loop [`i] `T.Parallel [.pos (.integer block)] body) =
      .ok ⟨.parallel, [⟨`i, .integer 0, .integer block, .integer 1⟩], body⟩ := rfl

/-- A3.5 `loops` on `reduceTileExpanded` yields one `T.Parallel(block)` loop over `0..block`. -/
theorem reduceTileExpanded_loops (n block base numBlocks outLen : Nat) (sq : Bool) :
    (reduceTileExpanded n block base numBlocks outLen sq).loops =
      .ok [⟨.parallel, [⟨`i, .integer 0, .integer block, .integer 1⟩],
        reduceTileExpandedLoopBody n block sq⟩] := by
  have hloop : Statement.loops
      (.loop [`i] `T.Parallel [.pos (.integer block)] (reduceTileExpandedLoopBody n block sq)) =
      [.loop [`i] `T.Parallel [.pos (.integer block)] (reduceTileExpandedLoopBody n block sq)] := by
    cases sq <;> simp [reduceTileExpandedLoopBody, Statement.loops]
  unfold Program.loops
  rw [reduceTileExpanded_accepted n block base numBlocks outLen sq]
  simp only [reduceTileExpanded, Statement.loops, hloop, ↓reduceIte,
    List.flatMap, List.map, List.flatten, List.append_eq, List.attach, List.attachWith, List.pmap,
    List.append_nil, List.nil_append, List.cons_append, List.mapM, List.mapM.loop,
    List.reverse, List.reverseAux, loopForm_parallel,
    Bind.bind, Except.bind, Pure.pure, Except.pure]

/-- A3.5 `loops` on `scaleBound` yields one `T.Parallel(block)` loop over `0..block`. -/
theorem scaleBound_loops (n block numBlocks : Nat) :
    (scaleBound n block numBlocks).loops =
      .ok [⟨.parallel, [⟨`i, .integer 0, .integer block, .integer 1⟩],
        scaleLoopBody n block⟩] := by
  have hloop : Statement.loops
      (.loop [`i] `T.Parallel [.pos (.integer block)] (scaleLoopBody n block)) =
      [.loop [`i] `T.Parallel [.pos (.integer block)] (scaleLoopBody n block)] := by
    simp [scaleLoopBody, Statement.loops]
  unfold Program.loops
  rw [scaleBound_accepted n block numBlocks]
  simp only [scaleBound, Statement.loops, hloop, ↓reduceIte,
    List.flatMap, List.map, List.flatten, List.append_eq, List.attach, List.attachWith, List.pmap,
    List.append_nil, List.nil_append, List.cons_append, List.mapM, List.mapM.loop,
    List.reverse, List.reverseAux, loopForm_parallel,
    Bind.bind, Except.bind, Pure.pure, Except.pure]

/-- The A3.5 `ParallelObligation` hook for `reduceTileExpanded`. -/
def reduceTileParallelObligation (n block : Nat) (sq : Bool) : ParallelObligation :=
  ⟨[⟨`i, .integer 0, .integer block, .integer 1⟩], reduceTileExpandedLoopBody n block sq⟩

/-- The A3.5 `ParallelObligation` hook for `scaleBound`. -/
def scaleParallelObligation (n block : Nat) : ParallelObligation :=
  ⟨[⟨`i, .integer 0, .integer block, .integer 1⟩], scaleLoopBody n block⟩

private theorem flatten_singleton_map (xs : List Nat) :
    (xs.map fun i => [[i]]).flatten = xs.map fun i => [i] := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [ih]

theorem reduceTileParallelObligation_iterations (n block : Nat) (sq : Bool) :
    (reduceTileParallelObligation n block sq).iterations =
      some ((List.range block).map fun i => [i]) := by
  unfold ParallelObligation.iterations reduceTileParallelObligation
  simp [List.flatMap, flatten_singleton_map]

theorem scaleParallelObligation_iterations (n block : Nat) :
    (scaleParallelObligation n block).iterations =
      some ((List.range block).map fun i => [i]) := by
  unfold ParallelObligation.iterations scaleParallelObligation
  simp [List.flatMap, flatten_singleton_map]

/-! ### Executable checks of `bind`, `expand`, `signature`, `allocations`, and `tileOps` -/

#guard reduceTileKernel.accepted
#guard coefficientKernel.accepted
#guard unclampedCoefficientKernel.accepted
#guard scaleKernel.accepted
#guard reduceTileKernel.fastMath == some false
#guard coefficientKernel.fastMath == some false
#guard unclampedCoefficientKernel.fastMath == some false
#guard scaleKernel.fastMath == some false
#guard (reduceTileBound 5 4 0 2 2 true).expand.toOption == some (reduceTileExpanded 5 4 0 2 2 true)
#guard (reduceTileBound 5 4 0 2 2 false).expand.toOption == some (reduceTileExpanded 5 4 0 2 2 false)
#guard (scaleBound 5 4 2).expand.toOption == some (scaleBound 5 4 2)
#guard (reduceTileBound 5 4 0 2 2 true).allocations.toOption == some [
  ⟨`tile, .fragment (.list [.integer 4]) (.ident `T.float32)⟩,
  ⟨`acc, .fragment (.list [.integer 1]) (.ident `T.float32)⟩]
#guard (reduceTileBound 5 4 0 2 2 true).tileOps.toOption == some (reduceTileExpectedOps 0)
#guard (scaleBound 5 4 2).tileOps.toOption == some []

/-! ### Axiom and trust-assumption audit -/

#axiomsClean reduceTileKernel_bind
#axiomsClean scaleKernel_bind
#axiomsClean reduceTileKernel_accepted
#axiomsClean coefficientKernel_accepted
#axiomsClean unclampedCoefficientKernel_accepted
#axiomsClean scaleKernel_accepted
#axiomsClean reduceTileBound_accepted
#axiomsClean reduceTileExpanded_accepted
#axiomsClean scaleBound_accepted
#axiomsClean reduceTileBound_tileOps
#axiomsClean reduceTileExpanded_tileOps
#axiomsClean reduceTileExpanded_loops
#axiomsClean scaleBound_loops
#axiomsClean reduceTileParallelObligation_iterations
#axiomsClean scaleParallelObligation_iterations

#print_trust_assumptions reduceTileKernel_bind
#print_trust_assumptions scaleKernel_bind
#print_trust_assumptions reduceTileBound_accepted
#print_trust_assumptions reduceTileExpanded_accepted
#print_trust_assumptions scaleBound_accepted
#print_trust_assumptions reduceTileBound_tileOps
#print_trust_assumptions reduceTileExpanded_tileOps
#print_trust_assumptions reduceTileExpanded_loops
#print_trust_assumptions scaleBound_loops

end VeriTile.Bench.NanoGPT.GradClip.TileLang
