import bench.equiv.nanogpt_fusion.tilelang.Kernels
import bench.equiv.nanogpt_fusion.Equiv
import bench.tilelang.examples.hyperconnectionsdepth.Correct
import VeriTile.Meta.StatementAudit

/-! Correctness of the two project-written (项目自写) fused TileLang nanoGPT kernels (#2673).

`Program.execCta` runs the bound source of each kernel on the shared executor (#2594): the
local accumulator allocation, the serial K loop, the point loads, the erf epilogue or the
residual add, and the FP32 global store. For every rounding model `R`, CTA `(c, r)` writes
`R.round .fp32 v` into `Y[r, c]` and changes no other global cell, where `v` is
`linearGeluSpec` or `linearResidualSpec` of `bench/equiv/nanogpt_fusion/Exec.lean`, the same
specifications the fused Triton launches of V3.9 meet (`pair1_ordinary_launch_equiv`,
`pair2_ordinary_launch_equiv`). The cross-front-end theorems state both facts at `R = .triv`.

UNSIGNED. Exact reals with abstract store rounding; FP32 local stores are exact in this
model. No IEEE-754 claim, no claim about TileLang lowering or GPU execution. One CTA at a
time; the CTAs write disjoint cells. -/
namespace VeriTile.Bench.Equiv.NanoGPTFusion.TileLang
open VeriTile.TileLang VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.TileLang.Examples.Sinkhorn.Pattern
open VeriTile.Bench.TileLang.Examples.Steps
open VeriTile.Bench.TileLang.Examples.HyperConnectionsDepth (loopN allocN loop_inv bindIdx
  execStmts_ok_cons execStmts_ok_append execStmt_put eval_dec_0_0 eval_dec_1_0 evalG1 evalG2 acc acc_succ acc_eq_sum
  glob_ne_local)
open VeriTile.Bench.NanoGPT.GELU (normalCdf)

noncomputable section
set_option maxRecDepth 16384
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false

/-! ## The bound sources -/

def accVal : Value := loadAt `Acc [.integer 0]
def dotTerm : Value := .binary .mul (loadAt `X [.ident `r, .ident `k]) (loadAt `W [.ident `c, .ident `k])
def accumStmt : Statement := put `Acc [.integer 0] (.binary .add accVal dotTerm)
def zExpr : Value := .binary .add accVal (loadAt `Bias [.ident `c])
def sqrt2 : Value := .binary .pow (.decimal "2.0") (.decimal "0.5")
def cdfExpr : Value :=
  .binary .div (.binary .add (.decimal "1.0") (.call `T.erf [.pos (.binary .div (.ident `z) sqrt2)]))
    (.decimal "2.0")
def geluExpr : Value := .binary .mul (.ident `z) cdfExpr
def residualExpr : Value := .binary .add (loadAt `Res [.ident `r, .ident `c]) zExpr

/-- The shared prefix: allocate `Acc`, clear it and accumulate the dot product. -/
def preCode (K : Nat) : List Statement :=
  [allocN `Acc [1], put `Acc [.integer 0] (.decimal "0.0"), loopN `k K [accumStmt]]

def geluCode (K : Nat) : List Statement :=
  preCode K ++ [.assign (.variable `z) zExpr, put `Y [.ident `r, .ident `c] geluExpr]

def residualCode (K : Nat) : List Statement :=
  preCode K ++ [put `Y [.ident `r, .ident `c] residualExpr]

def boundGelu (M N K : Nat) : Program :=
  let f32 := Value.ident `T.float32
  { fusedLinearGelu with definition := .direct {
    name := `fused_linear_gelu
    params := [.required `X, .required `W, .required `Bias]
    body := [
      .annotate `X (.list [.integer M, .integer K]) f32, .annotate `W (.list [.integer N, .integer K]) f32,
      .annotate `Bias (.list [.integer N]) f32,
      .assign (.variable `Y) (.call `T.empty [.pos (.list [.integer M, .integer N]), .pos f32]),
      .kernel [.pos (.integer N), .pos (.integer M), .keyword `threads (.integer 1)] [`c, `r] (geluCode K),
      .ret (.ident `Y)] } }

def boundResidual (M N K : Nat) : Program :=
  let f32 := Value.ident `T.float32
  { fusedLinearResidual with definition := .direct {
    name := `fused_linear_residual
    params := [.required `X, .required `W, .required `Bias, .required `Res]
    body := [
      .annotate `X (.list [.integer M, .integer K]) f32, .annotate `W (.list [.integer N, .integer K]) f32,
      .annotate `Bias (.list [.integer N]) f32, .annotate `Res (.list [.integer M, .integer N]) f32,
      .assign (.variable `Y) (.call `T.empty [.pos (.list [.integer M, .integer N]), .pos f32]),
      .kernel [.pos (.integer N), .pos (.integer M), .keyword `threads (.integer 1)] [`c, `r]
        (residualCode K),
      .ret (.ident `Y)] } }

theorem gelu_specialization (M N K : Nat) :
    fusedLinearGelu.bind [(`M, .integer M), (`N, .integer N), (`K, .integer K)] = .ok (boundGelu M N K) :=
  rfl

theorem residual_specialization (M N K : Nat) :
    fusedLinearResidual.bind [(`M, .integer M), (`N, .integer N), (`K, .integer K)] =
      .ok (boundResidual M N K) :=
  rfl

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK placeOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty optionsOK parametersOK callAllowed Context Context.prelude
  from VeriTile.TileLang.DSL.Accepted in
open private checkProcedure hasCopy from VeriTile.TileLang.DSL.Transfer in
theorem gelu_accepted (M N K : Nat) : (boundGelu M N K).accepted = Bool.true := by
  have hnc : (boundGelu M N K).noncoherentLoadsAccepted = Bool.true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have htma : (boundGelu M N K).tmaSourcesAccepted = Bool.true := by
    simp [Program.tmaSourcesAccepted, boundGelu, geluCode, preCode, accumStmt, accVal, dotTerm, zExpr,
      geluExpr, cdfExpr, sqrt2, loopN, allocN, alloc, put, loadAt, checkProcedure, hasCopy]
  have hF : sourceValueName `T.float32 = Bool.true := by decide
  have n0 : sourceIdentifier `X = Bool.true := by decide
  have n1 : sourceIdentifier `W = Bool.true := by decide
  have n2 : sourceIdentifier `Bias = Bool.true := by decide
  have n3 : sourceIdentifier `Y = Bool.true := by decide
  have n4 : sourceIdentifier `Acc = Bool.true := by decide
  have hE : callAllowed .tileLang Context.prelude [] `T.empty
      [.pos (.list [.integer M, .integer N]), .pos (.ident `T.float32)] = Bool.true := by
    with_unfolding_all rfl
  refine accepted_of_direct _ _ _ _ rfl htma hnc rfl rfl rfl (by decide) (by decide) ?_
  simp only [directOK, launchOK, statementOK, topAllocationOK, staticOK, valueOK, argOK, indexOK,
    placeOK, callsEmpty, argCallsEmpty, indexCallsEmpty, stmtCallsEmpty, assignedNames,
    geluCode, preCode, accumStmt, accVal, dotTerm, zExpr, geluExpr, cdfExpr, sqrt2,
    loopN, allocN, alloc, put, loadAt, ↓reduceIte, Bool.false_eq_true,
    List.attach, List.attachWith, List.pmap, List.all, List.any, List.takeWhile, List.drop,
    List.length, List.filterMap, List.flatMap, List.map, List.mapM, List.mapM.loop, List.reverse,
    List.reverseAux, List.append, List.cons_append, List.nil_append, Id.run, pure, bind, Option.bind,
    Bool.and_true, Bool.true_and, Bool.or_false, Bool.false_or, Bool.not_false, hF, hE,
    n0, n1, n2, n3, n4]
  all_goals with_unfolding_all rfl

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK placeOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty optionsOK parametersOK callAllowed Context Context.prelude
  from VeriTile.TileLang.DSL.Accepted in
open private checkProcedure hasCopy from VeriTile.TileLang.DSL.Transfer in
theorem residual_accepted (M N K : Nat) : (boundResidual M N K).accepted = Bool.true := by
  have hnc : (boundResidual M N K).noncoherentLoadsAccepted = Bool.true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have htma : (boundResidual M N K).tmaSourcesAccepted = Bool.true := by
    simp [Program.tmaSourcesAccepted, boundResidual, residualCode, preCode, accumStmt, accVal, dotTerm,
      zExpr, residualExpr, loopN, allocN, alloc, put, loadAt, checkProcedure, hasCopy]
  have hF : sourceValueName `T.float32 = Bool.true := by decide
  have n0 : sourceIdentifier `X = Bool.true := by decide
  have n1 : sourceIdentifier `W = Bool.true := by decide
  have n2 : sourceIdentifier `Bias = Bool.true := by decide
  have n3 : sourceIdentifier `Y = Bool.true := by decide
  have n4 : sourceIdentifier `Acc = Bool.true := by decide
  have n5 : sourceIdentifier `Res = Bool.true := by decide
  have hE : callAllowed .tileLang Context.prelude [] `T.empty
      [.pos (.list [.integer M, .integer N]), .pos (.ident `T.float32)] = Bool.true := by
    with_unfolding_all rfl
  refine accepted_of_direct _ _ _ _ rfl htma hnc rfl rfl rfl (by decide) (by decide) ?_
  simp only [directOK, launchOK, statementOK, topAllocationOK, staticOK, valueOK, argOK, indexOK,
    placeOK, callsEmpty, argCallsEmpty, indexCallsEmpty, stmtCallsEmpty, assignedNames,
    residualCode, preCode, accumStmt, accVal, dotTerm, zExpr, residualExpr,
    loopN, allocN, alloc, put, loadAt, ↓reduceIte, Bool.false_eq_true,
    List.attach, List.attachWith, List.pmap, List.all, List.any, List.takeWhile, List.drop,
    List.length, List.filterMap, List.flatMap, List.map, List.mapM, List.mapM.loop, List.reverse,
    List.reverseAux, List.append, List.cons_append, List.nil_append, Id.run, pure, bind, Option.bind,
    Bool.and_true, Bool.true_and, Bool.or_false, Bool.false_or, Bool.not_false, hF, hE,
    n0, n1, n2, n3, n4, n5]
  all_goals with_unfolding_all rfl

/-! ## Launch preparation -/

def xRegion (M K : Nat) : Expr.Scalar := .region ⟨addr `X, [⟨M, K⟩, ⟨K, 1⟩], .fp32, Bool.false⟩
def wRegion (N K : Nat) : Expr.Scalar := .region ⟨addr `W, [⟨N, K⟩, ⟨K, 1⟩], .fp32, Bool.false⟩
def bRegion (N : Nat) : Expr.Scalar := .region ⟨addr `Bias, [⟨N, 1⟩], .fp32, Bool.false⟩
def resRegion (M N : Nat) : Expr.Scalar := .region ⟨addr `Res, [⟨M, N⟩, ⟨N, 1⟩], .fp32, Bool.false⟩
def yRegion (M N : Nat) : Expr.Scalar := .region ⟨addr `Y, [⟨M, N⟩, ⟨N, 1⟩], .fp32, Bool.false⟩

def geluTensors (M N K : Nat) : List (Lean.Name × Expr.Scalar) :=
  [(`X, xRegion M K), (`W, wRegion N K), (`Bias, bRegion N), (`Y, yRegion M N)]

def residualTensors (M N K : Nat) : List (Lean.Name × Expr.Scalar) :=
  [(`X, xRegion M K), (`W, wRegion N K), (`Bias, bRegion N), (`Res, resRegion M N), (`Y, yRegion M N)]

def accAllocs : List Allocation := [⟨`Acc, .local (.list [.integer 1]) (.ident `T.float32)⟩]

open private tensorsAt from VeriTile.TileLang.Exec.Cta in
theorem gelu_prepare (M N K : Nat) (hM : 0 < M ∧ M ≤ 2^31) (hN : 0 < N ∧ N ≤ 2^31) :
    Exec.prepare (boundGelu M N K) 0 = .ok ⟨[N, M], [`c, `r], geluTensors M N K, accAllocs, geluCode K⟩ := by
  unfold Exec.prepare
  rw [gelu_accepted]
  have hctx : (boundGelu M N K).kernelContext =
      .ok ⟨[.integer N, .integer M], [`c, `r], [.integer 1, .integer 1, .integer 1]⟩ := by
    with_unfolding_all rfl
  have hal : (boundGelu M N K).allocations = .ok accAllocs := by with_unfolding_all rfl
  rw [hctx, hal]
  have h1 : 0 < M ∧ M ≤ 2147483648 := ⟨hM.1, by simpa using hM.2⟩
  have h2 : 0 < N ∧ N ≤ 2147483648 := ⟨hN.1, by simpa using hN.2⟩
  have n1 : (`W == `X) = Bool.false := rfl
  have n2 : (`Bias == `X) = Bool.false := rfl
  have n3 : (`Bias == `W) = Bool.false := rfl
  have hcb : ∀ outer, Scale.checkArmBindings outer (geluCode K) = .ok () :=
    fun outer => Scale.checkArmBindings_of_noBranchPlainBinds outer rfl
  simp (config := {decide := Bool.true}) [boundGelu, h1, h2, tensorsAt, n1, n2, n3, hcb, Exec.region,
    Exec.staticDim, Expr.denseAxes, Params.preludeOf, Params.readPrelude, geluTensors, xRegion, wRegion,
    bRegion, yRegion, addr, List.lookup, List.mapM, List.mapM.loop, bind, pure, Except.bind, Except.pure]

open private tensorsAt from VeriTile.TileLang.Exec.Cta in
theorem residual_prepare (M N K : Nat) (hM : 0 < M ∧ M ≤ 2^31) (hN : 0 < N ∧ N ≤ 2^31) :
    Exec.prepare (boundResidual M N K) 0 =
      .ok ⟨[N, M], [`c, `r], residualTensors M N K, accAllocs, residualCode K⟩ := by
  unfold Exec.prepare
  rw [residual_accepted]
  have hctx : (boundResidual M N K).kernelContext =
      .ok ⟨[.integer N, .integer M], [`c, `r], [.integer 1, .integer 1, .integer 1]⟩ := by
    with_unfolding_all rfl
  have hal : (boundResidual M N K).allocations = .ok accAllocs := by with_unfolding_all rfl
  rw [hctx, hal]
  have h1 : 0 < M ∧ M ≤ 2147483648 := ⟨hM.1, by simpa using hM.2⟩
  have h2 : 0 < N ∧ N ≤ 2147483648 := ⟨hN.1, by simpa using hN.2⟩
  have n1 : (`W == `X) = Bool.false := rfl
  have n2 : (`Bias == `X) = Bool.false := rfl
  have n3 : (`Bias == `W) = Bool.false := rfl
  have n4 : (`Res == `X) = Bool.false := rfl
  have n5 : (`Res == `W) = Bool.false := rfl
  have n6 : (`Res == `Bias) = Bool.false := rfl
  have hcb : ∀ outer, Scale.checkArmBindings outer (residualCode K) = .ok () :=
    fun outer => Scale.checkArmBindings_of_noBranchPlainBinds outer rfl
  simp (config := {decide := Bool.true}) [boundResidual, h1, h2, tensorsAt, n1, n2, n3, n4, n5, n6, hcb,
    Exec.region, Exec.staticDim, Expr.denseAxes, Params.preludeOf, Params.readPrelude, residualTensors,
    xRegion, wRegion, bRegion, resRegion, yRegion, addr, List.lookup, List.mapM, List.mapM.loop,
    bind, pure, Except.bind, Except.pure]

/-! ## The local accumulator of CTA `(c, r)` -/

/-- Local address of allocation `n` at element `o` for thread 0 of `cta`. -/
def lad (cta : Cta) (n : Lean.Name) (o : Nat := 0) : Addr := ⟨.local cta 0, ⟨n.toString⟩, o⟩

abbrev ctxC (R : RoundingModel) (cta : Cta) : Exec.Context :=
  ⟨.tileLang, R, Ops.supportConservative, accAllocs, cta, fun n => n.toString, []⟩

def accRegion (cta : Cta) : Expr.Scalar := .region ⟨lad cta `Acc, [⟨1, 1⟩], .fp32, Bool.false⟩

theorem alloc_acc (R : RoundingModel) (cta : Cta) (f : Expr.Frame) :
    Exec.execStmt (ctxC R cta) f (allocN `Acc [1]) =
      .ok { f with names := (`Acc, accRegion cta) :: f.names, fixed := `Acc :: f.fixed } := by
  unfold allocN alloc
  rw [Exec.execStmt_assign]
  simp [accAllocs, Exec.allocate, Exec.region, bind, pure, Except.bind, Except.pure, Expr.denseAxes,
    accRegion, lad, Allocation.addr, AllocForm.space]

theorem eval_acc (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R)) (cta : Cta)
    (v : ℝ) (hbuf : f.names.lookup `Acc = some (accRegion cta))
    (hc : f.memory.cell (lad cta `Acc 0) = .of .fp32 (some v)) :
    Expr.eval f accVal = .ok (.float .fp32 (some v)) :=
  eval_load1 f R hfl `Acc _ 1 (.integer 0) ⟨0, by decide⟩ v hbuf (eval_int f 0 (by decide))
    (by simpa [lad] using hc)

theorem step_acc (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R)) (cta : Cta)
    (rhs : Value) (d : FloatDType) (hd : d = .fp32 ∨ d = .real) (v : ℝ)
    (hbuf : f.names.lookup `Acc = some (accRegion cta))
    (hrhs : Expr.eval f rhs = .ok (.float d (some v))) :
    Expr.step f (put `Acc [.integer 0] rhs) =
      .ok { f with memory := f.memory.putCell (lad cta `Acc 0) (.of .fp32 (some v)) } := by
  rw [step_put1 f R hfl `Acc _ 1 (.integer 0) rhs ⟨0, by decide⟩ d v hbuf (eval_int f 0 (by decide)) hrhs]
  rcases hd with rfl | rfl <;> simp [lad] <;> rfl

/-- Global cells keep their launch values. -/
def GlobEq (s σ : DistState) : Prop := ∀ a : Addr, a.space = .global 0 → σ.cell a = s.cell a

theorem globEq_put_local {s σ : DistState} (cta : Cta) (o : Nat) (c : MemCell) (h : GlobEq s σ) :
    GlobEq s (σ.putCell (lad cta `Acc o) c) := fun a ha => by
  rw [putCell_cell_ne _ _ _ _ (fun h => by rw [h] at ha; cases ha)]; exact h a ha

/-- The serial K loop: `Acc[0]` ends with the sum of `X[r, k] * W[c, k]` in loop order. -/
theorem accum_phase (R : RoundingModel) (cta : Cta) (f : Expr.Frame) (hfl : f.floats = some (.real R))
    (s : DistState) (M N K r c : Nat) (hr : r < M) (hc : c < N) (hK : K < 2^31)
    (x w : Nat → ℝ) (hfix : `k ∉ f.fixed)
    (hA : f.names.lookup `Acc = some (accRegion cta))
    (hX : f.names.lookup `X = some (xRegion M K)) (hW : f.names.lookup `W = some (wRegion N K))
    (hrv : f.names.lookup `r = some (.integer r)) (hcv : f.names.lookup `c = some (.integer c))
    (hxs : ∀ k < K, s.cell (addr `X (r * K + k)) = .of .fp32 (some (x k)))
    (hws : ∀ k < K, s.cell (addr `W (c * K + k)) = .of .fp32 (some (w k)))
    (hg : GlobEq s f.memory) (h0 : f.memory.cell (lad cta `Acc 0) = .of .fp32 (some 0)) :
    ∃ σ, Exec.execStmt (ctxC R cta) f (loopN `k K [accumStmt]) = .ok { f with memory := σ } ∧
      GlobEq s σ ∧ σ.cell (lad cta `Acc 0) = .of .fp32 (some (acc K (fun k => x k * w k))) := by
  obtain ⟨σ, h, hP⟩ := loop_inv (ctxC R cta) f `k K [accumStmt]
    (fun q σ => GlobEq s σ ∧ σ.cell (lad cta `Acc 0) = .of .fp32 (some (acc q (fun k => x k * w k))))
    hK hfix ⟨hg, by simpa [acc] using h0⟩ (by
      intro q σ hq ⟨hi, hcell⟩
      let fr := bindIdx { f with memory := σ } `k q
      have hAq : fr.names.lookup `Acc = some (accRegion cta) := hA
      have hkq : Expr.eval fr (.ident `k) = .ok (.integer q) := eval_ident _ _ _ rfl
      have hXq := evalG2 fr R hfl `X M K (.ident `r) (.ident `k) r q hr hq (x q) hX
        (eval_ident _ _ _ hrv) hkq ((hi _ rfl).trans (hxs q hq))
      have hWq := evalG2 fr R hfl `W N K (.ident `c) (.ident `k) c q hc hq (w q) hW
        (eval_ident _ _ _ hcv) hkq ((hi _ rfl).trans (hws q hq))
      have hAv := eval_acc fr R hfl cta _ hAq hcell
      have hs := step_acc fr R hfl cta _ .fp32 (Or.inl rfl) _ hAq
        (eval_fp32_add fr R hfl _ _ _ _ hAv (eval_fp32_mul fr R hfl _ _ _ _ hXq hWq))
      have hI := (execStmts_ok_cons (ctxC R cta) _ _ _ [] ((execStmt_put (ctxC R cta) _ _ _ _).trans hs)).trans
        (Exec.execStmts_nil _ _)
      exact ⟨_, hI, globEq_put_local cta 0 _ hi, by rw [acc_succ]; exact putCell_cell_eq _ _ _⟩)
  exact ⟨σ, h, hP⟩

/-! ## The GELU epilogue -/

private theorem ofSci_2_0 : (OfScientific.ofScientific 20 Bool.true 1 : ℝ) = 2 := by norm_num
private theorem ofSci_0_5 : (OfScientific.ofScientific 5 Bool.true 1 : ℝ) = 1 / 2 := by norm_num
private theorem rpow_two_half : (2 : ℝ) ^ ((1 : ℝ) / 2) = Real.sqrt 2 := by
  rw [← Real.sqrt_eq_rpow]

open private Expr.floats from VeriTile.TileLang.DSL.Expr in
private theorem eval_dec_2_0 (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R)) :
    Expr.eval f (.decimal "2.0") = .ok (.float .real (some 2)) := by
  rw [Expr.eval]
  simp only [Expr.floats, hfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
  rw [← ofSci_2_0]
  with_unfolding_all rfl

open private Expr.floats from VeriTile.TileLang.DSL.Expr in
private theorem eval_dec_0_5 (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R)) :
    Expr.eval f (.decimal "0.5") = .ok (.float .real (some (1 / 2))) := by
  rw [Expr.eval]
  simp only [Expr.floats, hfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
  rw [← ofSci_0_5]
  with_unfolding_all rfl

private theorem eval_sqrt2 (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R)) :
    Expr.eval f sqrt2 = .ok (.float .real (some (Real.sqrt 2))) := by
  unfold sqrt2
  rw [Expr.eval]
  · rw [eval_dec_2_0 f R hfl, eval_dec_0_5 f R hfl]
    simp only [hfl, Bind.bind, Except.bind]
    rw [← rpow_two_half]
    with_unfolding_all rfl
  all_goals intro h; cases h

open private Expr.unary Expr.floats from VeriTile.TileLang.DSL.Expr in
/-- `z * ((1.0 + T.erf(z / (2.0 ** 0.5))) / 2.0)` is `z * Φ(z)` over the reals. -/
theorem eval_gelu (f : Expr.Frame) (R : RoundingModel) (v : ℝ) (hfl : f.floats = some (.real R))
    (hz : f.names.lookup `z = some (.float .fp32 (some v))) :
    Expr.eval f geluExpr = .ok (.float .fp32 (some (v * normalCdf v))) := by
  have hdiv : Expr.eval f (.binary .div (.ident `z) sqrt2) =
      .ok (.float .fp32 (some (v / Real.sqrt 2))) := by
    rw [Expr.eval]
    · rw [Expr.eval, hz, eval_sqrt2 f R hfl]
      simp only [hfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
      with_unfolding_all rfl
    all_goals intro h; cases h
  have herf : Expr.eval f (.call `T.erf [.pos (.binary .div (.ident `z) sqrt2)]) =
      .ok (.float .fp32 (some (VeriTile.Math.realErf (v / Real.sqrt 2)))) := by
    rw [Expr.eval, hdiv]
    simp only [Expr.unary, Expr.floats, hfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
    with_unfolding_all rfl
  have hadd : Expr.eval f (.binary .add (.decimal "1.0")
      (.call `T.erf [.pos (.binary .div (.ident `z) sqrt2)])) =
      .ok (.float .fp32 (some (1 + VeriTile.Math.realErf (v / Real.sqrt 2)))) := by
    rw [Expr.eval]
    · rw [eval_dec_1_0 f R hfl, herf]
      simp only [hfl, Bind.bind, Except.bind]
      with_unfolding_all rfl
    all_goals intro h; cases h
  have hcdf : Expr.eval f cdfExpr = .ok (.float .fp32 (some (normalCdf v))) := by
    unfold cdfExpr
    rw [Expr.eval]
    · rw [hadd, eval_dec_2_0 f R hfl]
      simp only [hfl, Bind.bind, Except.bind]
      unfold normalCdf
      with_unfolding_all rfl
    all_goals intro h; cases h
  exact eval_fp32_mul f R hfl _ _ _ _ (eval_ident _ _ _ hz) hcdf

/-! ## One CTA of each kernel -/

def cta2 (c r : Nat) : Cta := ⟨0, [c, r]⟩

def frameOf (R : RoundingModel) (T : List (Lean.Name × Expr.Scalar)) (c r : Nat) (s : DistState) :
    Expr.Frame :=
  ⟨s, (`c, .integer c) :: (`r, .integer r) :: T, T.map Prod.fst ++ [`c, `r], some (.real R)⟩

/-- The value CTA `(c, r)` computes before its store. -/
def dotBias (K : Nat) (x w : Nat → ℝ) (b : ℝ) : ℝ := acc K (fun k => x k * w k) + b

/-- The frame after the shared prefix: `Acc` allocated, memory `σ`. -/
def preFrame (R : RoundingModel) (T : List (Lean.Name × Expr.Scalar)) (c r : Nat) (s σ : DistState) :
    Expr.Frame :=
  ⟨σ, (`Acc, accRegion (cta2 c r)) :: (frameOf R T c r s).names, `Acc :: (frameOf R T c r s).fixed,
    some (.real R)⟩

/-- Prefix of both bodies, run in a frame binding the inputs: `Acc` holds the dot product. -/
theorem pre_phase (R : RoundingModel) (T : List (Lean.Name × Expr.Scalar)) (M N K c r : Nat)
    (s : DistState) (x w : Nat → ℝ) (hr : r < M) (hc : c < N) (hK : K < 2^31)
    (hX : T.lookup `X = some (xRegion M K)) (hW : T.lookup `W = some (wRegion N K))
    (hfix : `k ∉ `Acc :: (T.map Prod.fst ++ [`c, `r]))
    (hxs : ∀ k < K, s.cell (addr `X (r * K + k)) = .of .fp32 (some (x k)))
    (hws : ∀ k < K, s.cell (addr `W (c * K + k)) = .of .fp32 (some (w k))) :
    ∃ σ, Exec.execStmts (ctxC R (cta2 c r)) (frameOf R T c r s) (preCode K) =
        .ok (preFrame R T c r s σ) ∧
      GlobEq s σ ∧ σ.cell (lad (cta2 c r) `Acc 0) = .of .fp32 (some (acc K (fun k => x k * w k))) := by
  let f0 := frameOf R T c r s
  let f1 : Expr.Frame := { f0 with names := (`Acc, accRegion (cta2 c r)) :: f0.names, fixed := `Acc :: f0.fixed }
  have hA1 : f1.names.lookup `Acc = some (accRegion (cta2 c r)) := rfl
  have h2 := step_acc f1 R rfl (cta2 c r) _ .real (Or.inr rfl) 0 hA1 (eval_dec_0_0 f1 R rfl)
  let f2 : Expr.Frame := { f1 with memory := s.putCell (lad (cta2 c r) `Acc 0) (.of .fp32 (some 0)) }
  obtain ⟨σ, h3, hg, hcell⟩ := accum_phase R (cta2 c r) f2 rfl s M N K r c hr hc hK x w hfix
    hA1 hX hW rfl rfl hxs hws (globEq_put_local _ 0 _ (fun _ _ => rfl)) (putCell_cell_eq _ _ _)
  refine ⟨σ, ?_, hg, hcell⟩
  have hrun := (execStmts_ok_cons (ctxC R (cta2 c r)) f0 f1 _ _ (alloc_acc R (cta2 c r) f0)).trans
    ((execStmts_ok_cons (ctxC R (cta2 c r)) _ _ _ _ ((execStmt_put (ctxC R (cta2 c r)) _ _ _ _).trans h2)).trans
      ((execStmts_ok_cons (ctxC R (cta2 c r)) _ _ _ [] h3).trans (Exec.execStmts_nil _ _)))
  exact hrun

theorem gelu_body (R : RoundingModel) (M N K c r : Nat) (s : DistState) (x w : Nat → ℝ) (b : ℝ)
    (hr : r < M) (hc : c < N) (hK : K < 2^31)
    (hxs : ∀ k < K, s.cell (addr `X (r * K + k)) = .of .fp32 (some (x k)))
    (hws : ∀ k < K, s.cell (addr `W (c * K + k)) = .of .fp32 (some (w k)))
    (hbs : s.cell (addr `Bias c) = .of .fp32 (some b)) :
    ∃ after, Exec.execStmts (ctxC R (cta2 c r)) (frameOf R (geluTensors M N K) c r s) (geluCode K) =
        .ok after ∧
      (∀ a : Addr, a.space = .global 0 → a ≠ addr `Y (r * N + c) → after.memory.cell a = s.cell a) ∧
      after.memory.cell (addr `Y (r * N + c)) =
        .of .fp32 (some (R.round .fp32 (dotBias K x w b * normalCdf (dotBias K x w b)))) := by
  obtain ⟨σ, h1, hg, hcell⟩ := pre_phase R (geluTensors M N K) M N K c r s x w hr hc hK rfl rfl
    (by first | decide | simp [geluTensors]) hxs hws
  let f3 : Expr.Frame := preFrame R (geluTensors M N K) c r s σ
  have hAv := eval_acc f3 R rfl (cta2 c r) _ rfl hcell
  have hB := evalG1 f3 R rfl `Bias N (.ident `c) c hc b rfl (eval_ident _ _ _ rfl)
    ((hg _ rfl).trans hbs)
  have hZ := eval_fp32_add f3 R rfl _ _ _ _ hAv hB
  let v := dotBias K x w b
  let f4 : Expr.Frame := { f3 with names := (`z, .float .fp32 (some v)) :: f3.names }
  have hzf : `z ∉ f3.fixed := by
    first
      | decide
      | simp [f3, preFrame, frameOf, geluTensors]
  have h4 : Expr.step f3 (.assign (.variable `z) zExpr) = .ok f4 :=
    step_assign_var_fresh f3 `z zExpr _ hzf rfl hZ (fun r h => by cases h)
  have hG := eval_gelu f4 R v rfl rfl
  have h5 := step_put2 f4 R rfl `Y (addr `Y) M N (.ident `r) (.ident `c) geluExpr ⟨r, hr⟩ ⟨c, hc⟩ .fp32 _
    rfl (eval_ident _ _ _ rfl) (eval_ident _ _ _ rfl) hG
  let out : MemCell := .of .fp32 (some (R.round .fp32 (v * normalCdf v)))
  have hY : Exec.execStmt (ctxC R (cta2 c r)) f4 (put `Y [.ident `r, .ident `c] geluExpr) =
      .ok { f4 with memory := σ.putCell (addr `Y (r * N + c)) out } := by
    rw [execStmt_put, h5]
    simp [f4, f3, preFrame, out, addr, storeCell_global]
  have hrun : Exec.execStmts (ctxC R (cta2 c r)) (frameOf R (geluTensors M N K) c r s) (geluCode K) =
      .ok { f4 with memory := σ.putCell (addr `Y (r * N + c)) out } :=
    (execStmts_ok_append _ _ f3 _ _ h1).trans
      ((execStmts_ok_cons _ _ f4 _ _
        ((execStmt_assign_var _ _ _ _ (fun _ _ h => by simp [zExpr] at h)).trans h4)).trans
        ((execStmts_ok_cons _ _ _ _ [] hY).trans (Exec.execStmts_nil _ _)))
  refine ⟨_, hrun, fun a ha hne => ?_, putCell_cell_eq _ _ _⟩
  exact (putCell_cell_ne _ _ _ _ hne).trans (hg a ha)

theorem residual_body (R : RoundingModel) (M N K c r : Nat) (s : DistState) (x w : Nat → ℝ)
    (b res : ℝ) (hr : r < M) (hc : c < N) (hK : K < 2^31)
    (hxs : ∀ k < K, s.cell (addr `X (r * K + k)) = .of .fp32 (some (x k)))
    (hws : ∀ k < K, s.cell (addr `W (c * K + k)) = .of .fp32 (some (w k)))
    (hbs : s.cell (addr `Bias c) = .of .fp32 (some b))
    (hres : s.cell (addr `Res (r * N + c)) = .of .fp32 (some res)) :
    ∃ after, Exec.execStmts (ctxC R (cta2 c r)) (frameOf R (residualTensors M N K) c r s)
        (residualCode K) = .ok after ∧
      (∀ a : Addr, a.space = .global 0 → a ≠ addr `Y (r * N + c) → after.memory.cell a = s.cell a) ∧
      after.memory.cell (addr `Y (r * N + c)) = .of .fp32 (some (R.round .fp32 (res + dotBias K x w b))) := by
  obtain ⟨σ, h1, hg, hcell⟩ := pre_phase R (residualTensors M N K) M N K c r s x w hr hc hK rfl rfl
    (by first | decide | simp [residualTensors]) hxs hws
  let f3 : Expr.Frame := preFrame R (residualTensors M N K) c r s σ
  have hAv := eval_acc f3 R rfl (cta2 c r) _ rfl hcell
  have hB := evalG1 f3 R rfl `Bias N (.ident `c) c hc b rfl (eval_ident _ _ _ rfl)
    ((hg _ rfl).trans hbs)
  have hRs := evalG2 f3 R rfl `Res M N (.ident `r) (.ident `c) r c hr hc res rfl
    (eval_ident _ _ _ rfl) (eval_ident _ _ _ rfl) ((hg _ rfl).trans hres)
  have hV := eval_fp32_add f3 R rfl _ _ _ _ hRs (eval_fp32_add f3 R rfl _ _ _ _ hAv hB)
  have h5 := step_put2 f3 R rfl `Y (addr `Y) M N (.ident `r) (.ident `c) residualExpr ⟨r, hr⟩ ⟨c, hc⟩ .fp32 _
    rfl (eval_ident _ _ _ rfl) (eval_ident _ _ _ rfl) hV
  let out : MemCell := .of .fp32 (some (R.round .fp32 (res + dotBias K x w b)))
  have hY : Exec.execStmt (ctxC R (cta2 c r)) f3 (put `Y [.ident `r, .ident `c] residualExpr) =
      .ok { f3 with memory := σ.putCell (addr `Y (r * N + c)) out } := by
    rw [execStmt_put, h5]
    simp [f3, preFrame, out, addr, storeCell_global, dotBias]
  have hrun : Exec.execStmts (ctxC R (cta2 c r)) (frameOf R (residualTensors M N K) c r s)
      (residualCode K) = .ok { f3 with memory := σ.putCell (addr `Y (r * N + c)) out } :=
    (execStmts_ok_append _ _ f3 _ _ h1).trans
      ((execStmts_ok_cons _ _ _ _ [] hY).trans (Exec.execStmts_nil _ _))
  refine ⟨_, hrun, fun a ha hne => ?_, putCell_cell_eq _ _ _⟩
  exact (putCell_cell_ne _ _ _ _ hne).trans (hg a ha)

/-! ## `Program.execCta` and the nanoGPT specifications -/

/-- Row `r` of `x` and row `c` of `w` as functions of `k`, zero past `K`. -/
def rowOf {A K : Nat} (m : Fin A → Fin K → ℝ) (i : Fin A) (k : Nat) : ℝ :=
  if h : k < K then m i ⟨k, h⟩ else 0

theorem dotBias_eq {M N K : Nat} (x : VeriTile.NanoGPT.Linear.Matrix M K)
    (w : VeriTile.NanoGPT.Linear.Matrix N K) (b : Fin N → ℝ) (r : Fin M) (c : Fin N) :
    dotBias K (rowOf x r) (rowOf w c) (b c) = VeriTile.NanoGPT.Linear.forward x w (some b) r c := by
  unfold dotBias VeriTile.NanoGPT.Linear.forward
  rw [acc_eq_sum]
  simp [rowOf]

/-- The cells of the launch hold the matrices, the bias and (for Pair 2) the residual. -/
structure InputsLoaded {M N K : Nat} (s : DistState) (x : VeriTile.NanoGPT.Linear.Matrix M K)
    (w : VeriTile.NanoGPT.Linear.Matrix N K) (b : Fin N → ℝ) : Prop where
  hx : ∀ (i : Fin M) (k : Fin K), s.cell (addr `X (i.val * K + k.val)) = .of .fp32 (some (x i k))
  hw : ∀ (o : Fin N) (k : Fin K), s.cell (addr `W (o.val * K + k.val)) = .of .fp32 (some (w o k))
  hb : ∀ o : Fin N, s.cell (addr `Bias o.val) = .of .fp32 (some (b o))

open private runCta from VeriTile.TileLang.Exec.Cta in
/-- Pair 1. CTA `(c, r)` of `fused_linear_gelu` on the shared executor stores the rounded
`linearGeluSpec` cell into `Y[r, c]` and changes no other global cell. -/
theorem tilelang_fused_linear_gelu (R : RoundingModel) {M N K : Nat} (hM : M ≤ 2^31) (hN : N ≤ 2^31)
    (hK : K < 2^31) (x : VeriTile.NanoGPT.Linear.Matrix M K) (w : VeriTile.NanoGPT.Linear.Matrix N K)
    (b : Fin N → ℝ) (s : DistState) (hranks : 0 < s.numRanks) (hl : InputsLoaded s x w b)
    (r : Fin M) (c : Fin N) :
    ∃ t, (boundGelu M N K).execCta R Ops.supportConservative (cta2 c.val r.val) s = .ok t ∧
      t.cell (addr `Y (r.val * N + c.val)) =
        .of .fp32 (some (R.round .fp32 (linearGeluSpec x w (some b) r c))) ∧
      ∀ a : Addr, a.space = .global 0 → a ≠ addr `Y (r.val * N + c.val) → t.cell a = s.cell a := by
  obtain ⟨after, hrun, hframe, hout⟩ := gelu_body R M N K c.val r.val s (rowOf x r) (rowOf w c) (b c)
    r.isLt c.isLt hK (fun k hk => by simpa [rowOf, hk] using hl.hx r ⟨k, hk⟩)
    (fun k hk => by simpa [rowOf, hk] using hl.hw c ⟨k, hk⟩) (hl.hb c)
  refine ⟨after.memory, ?_, ?_, hframe⟩
  · have hmode : (boundGelu M N K).mode = .tileLang := rfl
    unfold Program.execCta
    rw [show (cta2 c.val r.val).rank = 0 from rfl, gelu_prepare M N K ⟨by have := r.isLt; omega, hM⟩ ⟨by have := c.isLt; omega, hN⟩, hmode]
    simp [runCta, hranks, cta2, r.isLt, c.isLt, bind, pure, Except.bind, Except.pure]
    erw [hrun]
  · rw [hout, dotBias_eq, linearGeluSpec, VeriTile.Bench.NanoGPT.GELU.forward_eq]

open private runCta from VeriTile.TileLang.Exec.Cta in
/-- Pair 2. CTA `(c, r)` of `fused_linear_residual` stores the rounded `linearResidualSpec`
cell into `Y[r, c]` and changes no other global cell. -/
theorem tilelang_fused_linear_residual (R : RoundingModel) {M N K : Nat} (hM : M ≤ 2^31)
    (hN : N ≤ 2^31) (hK : K < 2^31) (x : VeriTile.NanoGPT.Linear.Matrix M K)
    (w : VeriTile.NanoGPT.Linear.Matrix N K) (b : Fin N → ℝ) (res : VeriTile.NanoGPT.Linear.Matrix M N)
    (s : DistState) (hranks : 0 < s.numRanks) (hl : InputsLoaded s x w b)
    (hres : ∀ (i : Fin M) (o : Fin N), s.cell (addr `Res (i.val * N + o.val)) = .of .fp32 (some (res i o)))
    (r : Fin M) (c : Fin N) :
    ∃ t, (boundResidual M N K).execCta R Ops.supportConservative (cta2 c.val r.val) s = .ok t ∧
      t.cell (addr `Y (r.val * N + c.val)) =
        .of .fp32 (some (R.round .fp32 (linearResidualSpec res x w (some b) r c))) ∧
      ∀ a : Addr, a.space = .global 0 → a ≠ addr `Y (r.val * N + c.val) → t.cell a = s.cell a := by
  obtain ⟨after, hrun, hframe, hout⟩ := residual_body R M N K c.val r.val s (rowOf x r) (rowOf w c) (b c)
    (res r c) r.isLt c.isLt hK (fun k hk => by simpa [rowOf, hk] using hl.hx r ⟨k, hk⟩)
    (fun k hk => by simpa [rowOf, hk] using hl.hw c ⟨k, hk⟩) (hl.hb c) (hres r c)
  refine ⟨after.memory, ?_, ?_, hframe⟩
  · have hmode : (boundResidual M N K).mode = .tileLang := rfl
    unfold Program.execCta
    rw [show (cta2 c.val r.val).rank = 0 from rfl, residual_prepare M N K ⟨by have := r.isLt; omega, hM⟩ ⟨by have := c.isLt; omega, hN⟩, hmode]
    simp [runCta, hranks, cta2, r.isLt, c.isLt, bind, pure, Except.bind, Except.pure]
    erw [hrun]
  · rw [hout, dotBias_eq, linearResidualSpec]

/-! ## Cross-front-end statements at exact reals

Under `R = .triv`, the TileLang cell holds the value that every ordinary launch of the fused
V3.9 Triton kernel writes, for the same matrices and bias. -/

theorem pair1_tilelang_matches_triton {M N K : Nat} (block : Nat) (hM : M ≤ 2^31) (hN : N ≤ 2^31)
    (hK : K < 2^31) (cover : K ≤ block) (x : VeriTile.NanoGPT.Linear.Matrix M K)
    (w : VeriTile.NanoGPT.Linear.Matrix N K) (b : Fin N → ℝ) (bs : BlockState)
    (hx : VeriTile.NanoGPT.Linear.Triton.Loaded bs ⟨"x"⟩ x)
    (hw : VeriTile.NanoGPT.Linear.Triton.Loaded bs ⟨"w"⟩ w)
    (hb : VeriTile.NanoGPT.Linear.Triton.BiasLoaded bs (some b))
    (s : DistState) (hranks : 0 < s.numRanks) (hl : InputsLoaded s x w b)
    (sFused : BlockState)
    (hFused : Kernel.GridLaunchedOrdinary (fusedLinearGeluAlg K N block Bool.true) (matrixGrid M N) bs sFused)
    (r : Fin M) (c : Fin N) :
    ∃ t, (boundGelu M N K).execCta .triv Ops.supportConservative (cta2 c.val r.val) s = .ok t ∧
      t.cell (addr `Y (r.val * N + c.val)) = .of .fp32 (some (linearGeluSpec x w (some b) r c)) ∧
      sFused.mem ⟨"y"⟩ (r.val * N + c.val) = MemCell.real (linearGeluSpec x w (some b) r c) := by
  obtain ⟨t, ht, hcell, _⟩ := tilelang_fused_linear_gelu .triv hM hN hK x w b s hranks hl r c
  obtain ⟨⟨sTwo, hTwo⟩, _, hall⟩ := pair1_ordinary_launch_equiv block bs x w (some b) cover hx hw hb
  exact ⟨t, ht, by rw [hcell]; rfl, ((hall sTwo sFused hTwo hFused).2.1 r c)⟩

theorem pair2_tilelang_matches_triton {M N K : Nat} (block : Nat) (hM : M ≤ 2^31) (hN : N ≤ 2^31)
    (hK : K < 2^31) (cover : K ≤ block) (x : VeriTile.NanoGPT.Linear.Matrix M K)
    (w : VeriTile.NanoGPT.Linear.Matrix N K) (b : Fin N → ℝ) (res : VeriTile.NanoGPT.Linear.Matrix M N)
    (bs : BlockState)
    (hx : VeriTile.NanoGPT.Linear.Triton.Loaded bs ⟨"x"⟩ x)
    (hw : VeriTile.NanoGPT.Linear.Triton.Loaded bs ⟨"w"⟩ w)
    (hb : VeriTile.NanoGPT.Linear.Triton.BiasLoaded bs (some b))
    (hrs : VeriTile.NanoGPT.Linear.Triton.Loaded bs ⟨"res"⟩ res)
    (s : DistState) (hranks : 0 < s.numRanks) (hl : InputsLoaded s x w b)
    (hres : ∀ (i : Fin M) (o : Fin N), s.cell (addr `Res (i.val * N + o.val)) = .of .fp32 (some (res i o)))
    (sFused : BlockState)
    (hFused : Kernel.GridLaunchedOrdinary (fusedLinearResidualAlg K N block Bool.true) (matrixGrid M N) bs sFused)
    (r : Fin M) (c : Fin N) :
    ∃ t, (boundResidual M N K).execCta .triv Ops.supportConservative (cta2 c.val r.val) s = .ok t ∧
      t.cell (addr `Y (r.val * N + c.val)) = .of .fp32 (some (linearResidualSpec res x w (some b) r c)) ∧
      sFused.mem ⟨"y"⟩ (r.val * N + c.val) = MemCell.real (linearResidualSpec res x w (some b) r c) := by
  obtain ⟨t, ht, hcell, _⟩ := tilelang_fused_linear_residual .triv hM hN hK x w b res s hranks hl hres r c
  obtain ⟨⟨sTwo, hTwo⟩, _, hall⟩ := pair2_ordinary_launch_equiv block bs res x w (some b) cover hrs hx hw hb
  exact ⟨t, ht, by rw [hcell]; rfl, ((hall sTwo sFused hTwo hFused).2.1 r c)⟩

/-! ## Negative control: the epilogue bites -/

/-- Dropping the GELU epilogue would store the pre-activation; the two differ at `z = -1`,
so a kernel without the epilogue cannot meet `linearGeluSpec`. -/
theorem gelu_epilogue_needed : (-1 : ℝ) * normalCdf (-1) ≠ -1 := by
  rw [VeriTile.Bench.NanoGPT.GELU.normalCdf]
  have hpos : (0 : ℝ) ≤ 1 / Real.sqrt 2 := by positivity
  have h01 := VeriTile.Math.realErf_mem_unitInterval_of_nonneg hpos
  have hneg : VeriTile.Math.realErf (-1 / Real.sqrt 2) = -VeriTile.Math.realErf (1 / Real.sqrt 2) := by
    rw [neg_div, VeriTile.Math.realErf_neg]
  rw [hneg]
  intro h
  linarith [h01.1]

#guard_msgs (drop info) in
#auditModuleAxioms

#print axioms tilelang_fused_linear_gelu
#print axioms tilelang_fused_linear_residual
#print axioms pair1_tilelang_matches_triton
#print axioms pair2_tilelang_matches_triton
#print axioms gelu_epilogue_needed

end
end VeriTile.Bench.Equiv.NanoGPTFusion.TileLang
