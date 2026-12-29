import bench.tilelang.examples.hyperconnectionswidth.Kernels
import bench.tilelang.examples.hyperconnectionsdepth.Sinkhorn
import bench.examples.HyperConnectionsWidth.RealCorrect
import bench.tilelang.examples.hyperconnectionsdepth.Steps
import bench.tilelang.examples.hyperconnectionsdepth.Correct

/-! Width. Both endpoints run the bound source on the shared executor. In the
matrix endpoint the first S rows of `Out` go to res_mix and the following N to
branch_in. -/
namespace VeriTile.Bench.TileLang.Examples.HyperConnectionsWidth
open VeriTile.TileLang VeriTile.Triton VeriTile.Triton.LogSinkhorn VeriTile.Dist
open VeriTile.Bench.TileLang.Examples.Sinkhorn
open VeriTile.Bench.TileLang.Examples.Sinkhorn.Pattern
open VeriTile.Bench.Examples.HyperConnectionsWidth

noncomputable section
open scoped Classical
set_option maxRecDepth 16384
set_option maxHeartbeats 6400000
set_option linter.unusedSimpArgs false

inductive Form where
  | original | middle | optimized
  deriving DecidableEq

def first (f : Form) := decide (f ≠ .original)
def second (f : Form) := decide (f = .optimized)

def src (matrix : Bool) (f : Form) : Program :=
  match f with
  | .original => if matrix then matrixKernel else scalarKernel
  | .middle => if matrix then matrixMiddle else scalarMiddle
  | .optimized => if matrix then matrixOptimized else scalarOptimized

private def product (swap : Bool) (logits : Lean.Name) : Value :=
  let x := loadAt `Res [.ident `b]
  let w := exponential (scaled Bool.false (loadAt logits [.integer 0]))
  if swap then .binary .mul x w else .binary .mul w x

def patternFor (matrix : Bool) (f : Form) : Program :=
  let b := Value.ident `b
  let m := Value.ident `M
  let n := Value.ident `N
  let s := Value.ident `S
  let w := Value.ident `D
  let i := Value.ident `i
  let j := Value.ident `j
  let d := Value.ident `d
  if matrix then
    kernel (match f with | .original => `matrixKernel | .middle => `matrixMiddle | .optimized => `matrixOptimized)
      [(`Res, [m,s,w]), (`Logits, [s,s]), (`Pre, [s,n])] [m,.binary .add s n,w] [`M,`S,`N,`D,`Iters]
      (Pattern.normalize `RZ `RU `RV `RAcc `Logits `S `S (first f) ++
       Pattern.normalize `PZ `PU `PV `PAcc `Pre `S `N (second f) ++
       [alloc `Mix [.integer 1],
        serial `i `S [serial `d `D (accumulate `j `S (loadAt `RZ [i,j]) (loadAt `Res [b,j,d])
          (put `Out [b,i,d] mix))],
        serial `j `N [serial `d `D (accumulate `i `S (loadAt `PZ [i,j]) (loadAt `Res [b,i,d])
          (put `Out [b,.binary .add s j,d] mix))]])
  else
    kernel (match f with | .original => `scalarKernel | .middle => `scalarMiddle | .optimized => `scalarOptimized)
      [(`Res, [m]), (`Logits, [.integer 1]), (`Pre, [.integer 1])] [m,.integer 2] [`M]
      [put `Out [b,.integer 0] (product (first f) `Logits),
       put `Out [b,.integer 1] (product (second f) `Pre)]

theorem pinned (matrix : Bool) (f : Form) : src matrix f = patternFor matrix f := by
  cases matrix <;> cases f <;> rfl

theorem admitted (matrix : Bool) (f : Form) : (src matrix f).accepted = Bool.true := by
  cases matrix <;> cases f <;> decide +kernel

def tritonScalar (tau : ℝ) : Form → ComputeKernel
  | .original => Kernels.originalKernel tau
  | .middle => Kernels.middleKernel tau
  | .optimized => Kernels.optimizedKernel tau

private theorem middle_exec (tau : ℝ) (s : BlockState) :
    exec (Kernels.middleKernel tau).toAlgKernel s = exec (Kernels.originalKernel tau).toAlgKernel s := by
  simp [Kernels.middleKernel, Kernels.originalKernel, Kernels.scalarKernel, exec, stepStmts, stepStmt,
    evalOp.eq_def, Region.cast, Tile.bop, Tile.uop, NumericDType.mul, NumericDType.div, mul_comm,
    ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType,
    ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
    ComputeStmt.toAlgorithm?]

/-! ## Scalar endpoint on the shared executor (#2594)

`Program.execCta` runs the bound source: the FP32 point reads, both divisions,
`T.exp2`, the products and both global FP32 stores. The host constant log2(e)
is a symbolic real here and rounded FP32 on device. -/

open Steps

def scalarName : Form → Lean.Name
  | .original => `scalarKernel
  | .middle => `scalarMiddle
  | .optimized => `scalarOptimized

/-- The launch body of the scalar kernel. -/
def scalarCode (f : Form) : List Statement :=
  [put `Out [.ident `b, .integer 0] (product (first f) `Logits),
   put `Out [.ident `b, .integer 1] (product (second f) `Pre)]

def boundScalar (f : Form) (M : Nat) : Program :=
  let m := Value.integer M
  let f32 := Value.ident `T.float32
  { scalarKernel with definition := .direct {
    name := scalarName f
    params := [.required `Res, .required `Logits, .required `Pre, .required `Tau, .required `Consts]
    body := [
      .annotate `Res (.list [m]) f32, .annotate `Logits (.list [.integer 1]) f32,
      .annotate `Pre (.list [.integer 1]) f32, .annotate `Tau (.list [.integer 1]) f32,
      .annotate `Consts (.list [.integer 2]) f32,
      .assign (.variable `Out) (.call `T.empty [.pos (.list [m, .integer 2]), .pos f32]),
      .kernel [.pos m, .keyword `threads (.integer 1)] [`b] (scalarCode f),
      .ret (.ident `Out)] } }

theorem scalar_specialization (f : Form) (M : Nat) :
    (src Bool.false f).bind [(`M, .integer M)] = .ok (boundScalar f M) := by
  cases f <;> rfl

/-- The six tensors in parameter and creation order. -/
def scalarTensors (M : Nat) : List (Lean.Name × Expr.Scalar) :=
  [(`Res, .region ⟨addr `Res, [⟨M, 1⟩], .fp32, Bool.false⟩),
   (`Logits, .region ⟨addr `Logits, [⟨1, 1⟩], .fp32, Bool.false⟩),
   (`Pre, .region ⟨addr `Pre, [⟨1, 1⟩], .fp32, Bool.false⟩),
   (`Tau, .region ⟨addr `Tau, [⟨1, 1⟩], .fp32, Bool.false⟩),
   (`Consts, .region ⟨addr `Consts, [⟨2, 1⟩], .fp32, Bool.false⟩),
   (`Out, .region ⟨addr `Out, [⟨M, 2⟩, ⟨2, 1⟩], .fp32, Bool.false⟩)]

/-- One output cell as a real number for host constant `c₀`. -/
def scalarValue (swap : Bool) (c₀ r l τ : ℝ) : ℝ :=
  let w := Real.exp (l / τ * c₀ * Real.log 2)
  if swap then r * w else w * r

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK placeOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty optionsOK parametersOK callAllowed Context Context.prelude
  from VeriTile.TileLang.DSL.Accepted in
open private checkProcedure hasCopy from VeriTile.TileLang.DSL.Transfer in
theorem scalar_accepted (f : Form) (M : Nat) : (boundScalar f M).accepted = Bool.true := by
  have hnc : (boundScalar f M).noncoherentLoadsAccepted = Bool.true :=
    noncoherentLoadsAccepted_tileLang _ (by cases f <;> rfl)
  have htma : (boundScalar f M).tmaSourcesAccepted = Bool.true := by
    cases f <;> simp [Program.tmaSourcesAccepted, boundScalar, scalarCode, product, put, loadAt,
      exponential, scaled, first, second, checkProcedure, hasCopy]
  have hF : sourceValueName `T.float32 = Bool.true := by decide
  have h1 : sourceIdentifier `Res = Bool.true := by decide
  have h2 : sourceIdentifier `Logits = Bool.true := by decide
  have h3 : sourceIdentifier `Pre = Bool.true := by decide
  have h4 : sourceIdentifier `Tau = Bool.true := by decide
  have h5 : sourceIdentifier `Consts = Bool.true := by decide
  have h6 : sourceIdentifier `Out = Bool.true := by decide
  have hE : callAllowed .tileLang Context.prelude [] `T.empty
      [.pos (.list [.integer M, .integer 2]), .pos (.ident `T.float32)] = Bool.true := by
    with_unfolding_all rfl
  cases f <;>
  refine accepted_of_direct _ _ _ _ rfl htma hnc rfl rfl rfl (by decide) (by decide) ?_ <;>
  simp only [directOK, launchOK, statementOK, topAllocationOK, staticOK, valueOK, argOK, indexOK,
    placeOK, callsEmpty, argCallsEmpty, indexCallsEmpty, stmtCallsEmpty, assignedNames,
    scalarCode, product, first, second, put, loadAt, exponential, scaled, Pattern.tau, ↓reduceIte,
    Bool.false_eq_true, decide_true, decide_false, ne_eq, not_true_eq_false, not_false_eq_true,
    List.attach, List.attachWith, List.pmap, List.all, List.any, List.takeWhile, List.drop,
    List.length, List.filterMap, List.flatMap, List.map, List.mapM, List.mapM.loop, List.reverse,
    List.reverseAux, Id.run, pure, bind, Option.bind, Bool.and_true, Bool.true_and, Bool.or_false,
    Bool.false_or, Bool.not_false, hF, hE, h1, h2, h3, h4, h5, h6]
  all_goals with_unfolding_all rfl

open private tensorsAt from VeriTile.TileLang.Exec.Cta in
theorem scalar_prepare (f : Form) (M : Nat) (hM : 0 < M ∧ M ≤ 2^31) :
    Exec.prepare (boundScalar f M) 0 = .ok ⟨[M], [`b], scalarTensors M, [], scalarCode f⟩ := by
  unfold Exec.prepare
  rw [scalar_accepted]
  have hctx : (boundScalar f M).kernelContext =
      .ok ⟨[.integer M], [`b], [.integer 1, .integer 1, .integer 1]⟩ := by
    cases f <;> with_unfolding_all rfl
  have hal : (boundScalar f M).allocations = .ok [] := by cases f <;> with_unfolding_all rfl
  rw [hctx, hal]
  have h3 : 0 < M ∧ M ≤ 2147483648 := ⟨hM.1, by simpa using hM.2⟩
  have n1 : (`Logits == `Res) = Bool.false := rfl
  have n2 : (`Pre == `Res) = Bool.false := rfl
  have n3 : (`Pre == `Logits) = Bool.false := rfl
  have n4 : (`Tau == `Res) = Bool.false := rfl
  have n5 : (`Tau == `Logits) = Bool.false := rfl
  have n6 : (`Tau == `Pre) = Bool.false := rfl
  have n7 : (`Consts == `Res) = Bool.false := rfl
  have n8 : (`Consts == `Logits) = Bool.false := rfl
  have n9 : (`Consts == `Pre) = Bool.false := rfl
  have n10 : (`Consts == `Tau) = Bool.false := rfl
  have hcb : ∀ f' outer, Scale.checkArmBindings outer (scalarCode f') = .ok () := by
    intro f' outer; cases f' <;> exact Scale.checkArmBindings_of_noBranchPlainBinds outer rfl
  cases f <;> simp (config := {decide := Bool.true}) [boundScalar, h3, tensorsAt,
    n1, n2, n3, n4, n5, n6, n7, n8, n9, n10, hcb, Exec.region,
    Expr.denseAxes, Params.preludeOf, Params.readPrelude, scalarTensors, addr, List.lookup,
    List.mapM, List.mapM.loop, bind, pure, Except.bind, Except.pure]

/-- The frame in which the scalar launch body starts. -/
def scalarFrame (R : RoundingModel) (M b : Nat) (s : DistState) : Expr.Frame :=
  ⟨s, (`b, .integer b) :: scalarTensors M, [`Res, `Logits, `Pre, `Tau, `Consts, `Out, `b],
    some (.real R)⟩

/-- One product of the scalar kernel, from any frame with the scalar names. -/
private theorem eval_product (R : RoundingModel) (fr : Expr.Frame) (hfl : fr.floats = some (.real R))
    (M b : Nat) (hb : b < M) (swap : Bool) (buf : Lean.Name) (c₀ r l τ : ℝ)
    (hnb : fr.names.lookup `b = some (.integer b))
    (hnr : fr.names.lookup `Res = some (.region ⟨addr `Res, [⟨M, 1⟩], .fp32, Bool.false⟩))
    (hnl : fr.names.lookup buf = some (.region ⟨addr buf, [⟨1, 1⟩], .fp32, Bool.false⟩))
    (hnt : fr.names.lookup `Tau = some (.region ⟨addr `Tau, [⟨1, 1⟩], .fp32, Bool.false⟩))
    (hnc : fr.names.lookup `Consts = some (.region ⟨addr `Consts, [⟨2, 1⟩], .fp32, Bool.false⟩))
    (hres : fr.memory.cell (addr `Res b) = .of .fp32 (some r))
    (hl : fr.memory.cell (addr buf 0) = .of .fp32 (some l))
    (htau : fr.memory.cell (addr `Tau 0) = .of .fp32 (some τ))
    (hc₀ : fr.memory.cell (addr `Consts 0) = .of .fp32 (some c₀)) :
    Expr.eval fr (product swap buf) = .ok (.float .fp32 (some (scalarValue swap c₀ r l τ))) := by
  have hbv : Expr.eval fr (.ident `b) = .ok (.integer (⟨b, hb⟩ : Fin M).val) := eval_ident _ _ _ hnb
  have hz : Expr.eval fr (.integer 0) = .ok (.integer (⟨0, by decide⟩ : Fin 1).val) :=
    eval_int fr 0 (by decide)
  have hz2 : Expr.eval fr (.integer 0) = .ok (.integer (⟨0, by decide⟩ : Fin 2).val) :=
    eval_int fr 0 (by decide)
  have hL := eval_load1 fr R hfl buf (addr buf) 1 _ ⟨0, by decide⟩ l hnl hz (by simpa [addr] using hl)
  have hT := eval_load1 fr R hfl `Tau (addr `Tau) 1 _ ⟨0, by decide⟩ τ hnt hz (by simpa [addr] using htau)
  have hC := eval_load1 fr R hfl `Consts (addr `Consts) 2 _ ⟨0, by decide⟩ c₀ hnc hz2
    (by simpa [addr] using hc₀)
  have hR := eval_load1 fr R hfl `Res (addr `Res) M _ ⟨b, hb⟩ r hnr hbv (by simpa [addr] using hres)
  have hexp := eval_fp32_exp2 fr R hfl _ _ (eval_fp32_mul fr R hfl _ _ _ _ (eval_fp32_div fr R hfl _ _ _ _ hL hT) hC)
  unfold product
  cases swap
  · exact eval_fp32_mul fr R hfl _ _ _ _ hexp hR
  · exact eval_fp32_mul fr R hfl _ _ _ _ hR hexp

private theorem scalar_body (f : Form) (R : RoundingModel) (M b : Nat) (s : DistState)
    (c₀ r l q τ : ℝ) (hb : b < M) (hM : M ≤ 2^31)
    (hres : s.cell (addr `Res b) = .of .fp32 (some r))
    (hl : s.cell (addr `Logits 0) = .of .fp32 (some l))
    (hq : s.cell (addr `Pre 0) = .of .fp32 (some q))
    (htau : s.cell (addr `Tau 0) = .of .fp32 (some τ))
    (hc₀ : s.cell (addr `Consts 0) = .of .fp32 (some c₀)) :
    ∃ after, Exec.execStmts (ctxOf R b) (scalarFrame R M b s) (scalarCode f) = .ok after ∧
      after.memory = (s.putCell (addr `Out (b * 2))
        (.of .fp32 (some (R.round .fp32 (scalarValue (first f) c₀ r l τ))))).putCell (addr `Out (b * 2 + 1))
        (.of .fp32 (some (R.round .fp32 (scalarValue (second f) c₀ r q τ)))) := by
  let f0 := scalarFrame R M b s
  have hb2 : b < 2^31 := by omega
  have hbv : Expr.eval f0 (.ident `b) = .ok (.integer (⟨b, hb⟩ : Fin M).val) := eval_ident _ _ _ rfl
  have h0 : Expr.eval f0 (.integer 0) = .ok (.integer (⟨0, by decide⟩ : Fin 2).val) :=
    eval_int f0 0 (by decide)
  have hp1 := eval_product R f0 rfl M b hb (first f) `Logits c₀ r l τ rfl rfl rfl rfl rfl
    (by simpa [f0, scalarFrame] using hres) (by simpa [f0, scalarFrame] using hl)
    (by simpa [f0, scalarFrame] using htau) (by simpa [f0, scalarFrame] using hc₀)
  have h1 := step_put2 f0 R rfl `Out (addr `Out) M 2 _ _ _ ⟨b, hb⟩ ⟨0, by decide⟩ _ _ rfl hbv h0 hp1
  let v1 := Expr.storeCell R (addr `Out).space .fp32 .fp32 (some (scalarValue (first f) c₀ r l τ))
  let A1 : Addr := ⟨(addr `Out).space, (addr `Out).region, (addr `Out).offset + b * 2 + 0⟩
  let σ1 := s.putCell A1 v1
  let f1 : Expr.Frame := { f0 with memory := σ1 }
  have h1' : Expr.step f0 (put `Out [.ident `b, .integer 0] (product (first f) `Logits)) = .ok f1 := h1
  have hne : ∀ (n : Lean.Name) (o : Nat), n.toString ≠ (`Out : Lean.Name).toString →
      σ1.cell (addr n o) = s.cell (addr n o) :=
    fun n o h => putCell_cell_ne _ _ _ _ (fun heq => h (congrArg (fun x => x.region.name) heq))
  have hbv1 : Expr.eval f1 (.ident `b) = .ok (.integer (⟨b, hb⟩ : Fin M).val) := eval_ident _ _ _ rfl
  have h01 : Expr.eval f1 (.integer 1) = .ok (.integer (⟨1, by decide⟩ : Fin 2).val) :=
    eval_int f1 1 (by decide)
  have hp2 := eval_product R f1 rfl M b hb (second f) `Pre c₀ r q τ rfl rfl rfl rfl rfl
    (by rw [show f1.memory = σ1 from rfl, hne _ _ (by name_ne)]; exact hres)
    (by rw [show f1.memory = σ1 from rfl, hne _ _ (by name_ne)]; exact hq)
    (by rw [show f1.memory = σ1 from rfl, hne _ _ (by name_ne)]; exact htau)
    (by rw [show f1.memory = σ1 from rfl, hne _ _ (by name_ne)]; exact hc₀)
  have h2 := step_put2 f1 R rfl `Out (addr `Out) M 2 _ _ _ ⟨b, hb⟩ ⟨1, by decide⟩ _ _ rfl hbv1 h01 hp2
  have hrun : Exec.execStmts (ctxOf R b) f0 (scalarCode f) =
      Expr.step f1 (put `Out [.ident `b, .integer 1] (product (second f) `Pre)) := by
    rw [Exec.execStmts_fold]
    simp only [scalarCode, List.foldlM_cons, List.foldlM_nil]
    erw [execStmt_assign_index, h1']
    simp only [bind, Except.bind]
    erw [execStmt_assign_index, h2]
    rfl
  rw [h2] at hrun
  refine ⟨_, hrun, ?_⟩
  simp [f1, f0, σ1, v1, A1, scalarFrame, addr, storeCell_global]

open private runCta from VeriTile.TileLang.Exec.Cta in
/-- CTA `b` of the scalar kernel on the shared executor. Both output cells hold the
stored values of `scalarValue`, and no other cell changes. -/
theorem tilelang_scalar (f : Form) (R : RoundingModel) (M b : Nat) (c₀ r l q τ : ℝ)
    (s : DistState) (hv : b < M ∧ M ≤ 2^31) (hr : 0 < s.numRanks)
    (hres : s.cell (addr `Res b) = .of .fp32 (some r))
    (hl : s.cell (addr `Logits 0) = .of .fp32 (some l))
    (hq : s.cell (addr `Pre 0) = .of .fp32 (some q))
    (htau : s.cell (addr `Tau 0) = .of .fp32 (some τ))
    (hc₀ : s.cell (addr `Consts 0) = .of .fp32 (some c₀)) :
    ∃ t, (boundScalar f M).execCta R Ops.supportConservative ⟨0, [b]⟩ s = .ok t ∧
      t.cell (addr `Out (b * 2)) = .of .fp32 (some (R.round .fp32 (scalarValue (first f) c₀ r l τ))) ∧
      t.cell (addr `Out (b * 2 + 1)) =
        .of .fp32 (some (R.round .fp32 (scalarValue (second f) c₀ r q τ))) ∧
      ∀ a, a ≠ addr `Out (b * 2) → a ≠ addr `Out (b * 2 + 1) → t.cell a = s.cell a := by
  obtain ⟨hb, hM⟩ := hv
  obtain ⟨after, hrun, hmem⟩ := scalar_body f R M b s c₀ r l q τ hb hM hres hl hq htau hc₀
  refine ⟨after.memory, ?_, ?_, by rw [hmem]; exact putCell_cell_eq _ _ _, fun a h1 h2 => ?_⟩
  · have hmode : (boundScalar f M).mode = .tileLang := by cases f <;> rfl
    unfold Program.execCta
    rw [scalar_prepare f M ⟨by omega, hM⟩, hmode]
    simp [runCta, hr, hb, bind, pure, Except.bind, Except.pure]
    erw [hrun]
  · rw [hmem, putCell_cell_ne _ _ _ _ (addr_ne_of_offset (by omega)), putCell_cell_eq]
  · rw [hmem, putCell_cell_ne _ _ _ _ h2, putCell_cell_ne _ _ _ _ h1]

/-- Under exact reals and log2(e) in `Consts[0]`, both TileLang cells equal the
Triton outputs of the same form. -/
theorem scalar_cross_frontend (f : Form) (M : Nat) (tau : ℝ) (s : BlockState) (d : DistState)
    (hv : s.pid < M ∧ M ≤ 2^31) (hr : 0 < d.numRanks)
    (hres : d.cell (addr `Res s.pid) = .of .fp32 (some (s.readMem "res" s.pid)))
    (hl : d.cell (addr `Logits 0) = .of .fp32 (some (s.readMem "h_res" 0)))
    (hq : d.cell (addr `Pre 0) = .of .fp32 (some (s.readMem "h_pre" 0)))
    (htau : d.cell (addr `Tau 0) = .of .fp32 (some tau))
    (hc₀ : d.cell (addr `Consts 0) = .of .fp32 (some (1 / Real.log 2))) :
    ∃ t u, exec (tritonScalar tau f).toAlgKernel s = some t ∧
      (boundScalar f M).execCta .triv Ops.supportConservative ⟨0, [s.pid]⟩ d = .ok u ∧
      u.cell (addr `Out (s.pid * 2)) = .of .fp32 (some (t.readMem "res_mix" s.pid)) ∧
      u.cell (addr `Out (s.pid * 2 + 1)) = .of .fp32 (some (t.readMem "branch_in" s.pid)) := by
  obtain ⟨t, ht, hv1, hw1, _⟩ := mhcWidth_region_run tau s
    (fun j => s.readMem "res" (s.pid + j.val))
    (fun j => s.readMem "h_res" (0 + j.val))
    (fun j => s.readMem "h_pre" (0 + j.val)) (fun _ => rfl) (fun _ => rfl) (fun _ => rfl)
  obtain ⟨u, hu, hout1, hout2, _⟩ :=
    tilelang_scalar f .triv M s.pid _ _ _ _ _ d hv hr hres hl hq htau hc₀
  have h := hv1 0
  have k := hw1 0
  simp only [Fin.val_zero, Nat.add_zero, zero_add] at h k
  have he : ∀ x : ℝ, Real.exp (x / tau * (1 / Real.log 2) * Real.log 2) = Real.exp (x / tau) :=
    fun x => exp_eq _
  have hs : ∀ (sw : Bool) (x : ℝ), scalarValue sw (1 / Real.log 2) (s.readMem "res" s.pid) x tau =
      Real.exp (x / tau) * s.readMem "res" s.pid := by
    intro sw x
    cases sw
    · simp only [scalarValue, he, Bool.false_eq_true, ↓reduceIte]
    · simp only [scalarValue, he, ↓reduceIte]; ring
  refine ⟨t, u, ?_, hu, ?_, ?_⟩
  · cases f
    · exact ht
    · exact (middle_exec tau s).trans ht
    · exact (optimized_exec tau s).trans ht
  · rw [hout1, h, RoundingModel.triv_round, id, hs]
  · rw [hout2, k, RoundingModel.triv_round, id, hs]

/-- The GPU control: zero in place of log2(e) gives the weight one in both cells. -/
theorem scalar_wrong_base (f : Form) (R : RoundingModel) (M b : Nat) (r l q τ : ℝ)
    (s : DistState) (hv : b < M ∧ M ≤ 2^31) (hr : 0 < s.numRanks)
    (hres : s.cell (addr `Res b) = .of .fp32 (some r))
    (hl : s.cell (addr `Logits 0) = .of .fp32 (some l))
    (hq : s.cell (addr `Pre 0) = .of .fp32 (some q))
    (htau : s.cell (addr `Tau 0) = .of .fp32 (some τ))
    (hc₀ : s.cell (addr `Consts 0) = .of .fp32 (some 0)) :
    ∃ t, (boundScalar f M).execCta R Ops.supportConservative ⟨0, [b]⟩ s = .ok t ∧
      t.cell (addr `Out (b * 2)) = .of .fp32 (some (R.round .fp32 r)) ∧
      t.cell (addr `Out (b * 2 + 1)) = .of .fp32 (some (R.round .fp32 r)) := by
  obtain ⟨t, ht, h1, h2, _⟩ := tilelang_scalar f R M b 0 r l q τ s hv hr hres hl hq htau hc₀
  refine ⟨t, ht, ?_, ?_⟩
  · rw [h1]; cases first f <;> simp [scalarValue]
  · rw [h2]; cases second f <;> simp [scalarValue]

/-! ## Matrix endpoint on the shared executor (#2594)

`Program.execCta` runs the bound source. The executor reads the packed extent `S + N` of
`Out` as one static sum (#2586). The two serial normalizations use the generic lemmas of
the Depth proof, and two output loops fill rows `0..S` and `S..S+N` of `Out`. -/

open VeriTile.Bench.TileLang.Examples.HyperConnectionsDepth (loopN allocN laddr ctxL alloc_step bindIdx
  loop_inv execStmts_ok_cons execStmts_ok_append execStmt_put Glob ZOK Keeps NormNames NormFrame norm_run
  initLoop zeroLoop rowLoop colLoop weightLoop expTerm negLog wt acc acc_eq_sum accum_loop putL_glob
  putL_region evalG3 evalL1 evalL2 stepL1 stepG3 eval_dec_0_0 OutInv glob_ne_local addr_ne_name off3_inj
  weights_data fin_val idx_lt)

def matrixName : Form → Lean.Name
  | .original => `matrixKernel
  | .middle => `matrixMiddle
  | .optimized => `matrixOptimized

/-- One output loop: for each outer index and column `d`, row `row` of `Out` gets the serial
sum over the inner index of `w * x`. -/
def outLoop (o q : Lean.Name) (no nq D : Nat) (w x row : Value) : Statement :=
  loopN o no [loopN `d D [put `Mix [.integer 0] (.decimal "0.0"),
    loopN q nq [put `Mix [.integer 0] (.binary .add mix (.binary .mul w x))],
    put `Out [.ident `b, row, .ident `d] mix]]

def outRes (S D : Nat) : Statement :=
  outLoop `i `j S S D (loadAt `RZ [.ident `i, .ident `j]) (loadAt `Res [.ident `b, .ident `j, .ident `d])
    (.ident `i)

def outBranch (S N D : Nat) : Statement :=
  outLoop `j `i N S D (loadAt `PZ [.ident `i, .ident `j]) (loadAt `Res [.ident `b, .ident `i, .ident `d])
    (.binary .add (.integer S) (.ident `j))

/-- The specialized launch body: both normalizations, then the two output loops. -/
def matrixCode (f : Form) (S N D iters : Nat) : List Statement :=
  allocN `RZ [S, S] :: allocN `RU [S] :: allocN `RV [S] :: allocN `RAcc [1] ::
  ([initLoop `RZ `RU `Logits S S (first f), zeroLoop `RV S,
    loopN `step iters [rowLoop `RZ `RU `RV `RAcc S S, colLoop `RZ `RU `RV `RAcc S S],
    weightLoop `RZ `RU `RV S S] ++
  allocN `PZ [S, N] :: allocN `PU [S] :: allocN `PV [N] :: allocN `PAcc [1] ::
  ([initLoop `PZ `PU `Pre S N (second f), zeroLoop `PV N,
    loopN `step iters [rowLoop `PZ `PU `PV `PAcc S N, colLoop `PZ `PU `PV `PAcc S N],
    weightLoop `PZ `PU `PV S N] ++
  [allocN `Mix [1], outRes S D, outBranch S N D]))

def boundMatrix (f : Form) (M S N D iters : Nat) : Program :=
  let f32 := Value.ident `T.float32
  let sh := fun (xs : List Nat) => Value.list (xs.map Value.integer)
  { matrixKernel with definition := .direct {
    name := matrixName f
    params := [.required `Res, .required `Logits, .required `Pre, .required `Tau, .required `Consts]
    body := [
      .annotate `Res (sh [M, S, D]) f32, .annotate `Logits (sh [S, S]) f32,
      .annotate `Pre (sh [S, N]) f32, .annotate `Tau (sh [1]) f32,
      .annotate `Consts (sh [2]) f32,
      .assign (.variable `Out) (.call `T.empty
        [.pos (.list [.integer M, .binary .add (.integer S) (.integer N), .integer D]), .pos f32]),
      .kernel [.pos (.integer M), .keyword `threads (.integer 1)] [`b] (matrixCode f S N D iters),
      .ret (.ident `Out)] } }

theorem matrix_specialization (f : Form) (M S N D iters : Nat) :
    (src Bool.true f).bind [(`M, .integer M), (`S, .integer S), (`N, .integer N), (`D, .integer D),
      (`Iters, .integer iters)] = .ok (boundMatrix f M S N D iters) := by
  cases f <;> rfl

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK placeOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty optionsOK parametersOK callAllowed Context Context.prelude
  from VeriTile.TileLang.DSL.Accepted in
open private checkProcedure hasCopy from VeriTile.TileLang.DSL.Transfer in
theorem matrix_accepted (f : Form) (M S N D iters : Nat) :
    (boundMatrix f M S N D iters).accepted = Bool.true := by
  have hnc : (boundMatrix f M S N D iters).noncoherentLoadsAccepted = Bool.true :=
    noncoherentLoadsAccepted_tileLang _ (by cases f <;> rfl)
  have htma : (boundMatrix f M S N D iters).tmaSourcesAccepted = Bool.true := by
    cases f <;> simp [Program.tmaSourcesAccepted, boundMatrix, matrixCode, initLoop, zeroLoop, rowLoop,
      colLoop, weightLoop, expTerm, negLog, outRes, outBranch, outLoop, loopN, allocN, alloc, put, loadAt,
      exponential, scaled, mix, first, second, checkProcedure, hasCopy]
  have hF : sourceValueName `T.float32 = Bool.true := by decide
  have n0 : sourceIdentifier `Res = Bool.true := by decide
  have n1 : sourceIdentifier `Logits = Bool.true := by decide
  have n2 : sourceIdentifier `Pre = Bool.true := by decide
  have n3 : sourceIdentifier `Tau = Bool.true := by decide
  have n4 : sourceIdentifier `Consts = Bool.true := by decide
  have n5 : sourceIdentifier `Out = Bool.true := by decide
  have n6 : sourceIdentifier `RZ = Bool.true := by decide
  have n7 : sourceIdentifier `RU = Bool.true := by decide
  have n8 : sourceIdentifier `RV = Bool.true := by decide
  have n9 : sourceIdentifier `RAcc = Bool.true := by decide
  have n10 : sourceIdentifier `PZ = Bool.true := by decide
  have n11 : sourceIdentifier `PU = Bool.true := by decide
  have n12 : sourceIdentifier `PV = Bool.true := by decide
  have n13 : sourceIdentifier `PAcc = Bool.true := by decide
  have n14 : sourceIdentifier `Mix = Bool.true := by decide
  have hm : (Mode.tileLang == Mode.tileScale || ! [Binary.and, Binary.or].contains Binary.add) =
      Bool.true := by decide
  have hE : callAllowed .tileLang Context.prelude [] `T.empty
      [.pos (.list [.integer M, .binary .add (.integer S) (.integer N), .integer D]),
        .pos (.ident `T.float32)] = Bool.true := by
    with_unfolding_all rfl
  cases f <;>
  refine accepted_of_direct _ _ _ _ rfl htma hnc rfl rfl rfl (by decide) (by decide) ?_ <;>
  simp only [directOK, launchOK, statementOK, topAllocationOK, staticOK, valueOK, argOK, indexOK,
    placeOK, callsEmpty, argCallsEmpty, indexCallsEmpty, stmtCallsEmpty, assignedNames,
    matrixCode, initLoop, zeroLoop, rowLoop, colLoop, weightLoop, expTerm, negLog, outRes, outBranch,
    outLoop, loopN, allocN, alloc, put, loadAt, exponential, scaled, mix, Pattern.tau, first, second,
    ↓reduceIte, Bool.false_eq_true, decide_true, decide_false, ne_eq, not_true_eq_false, not_false_eq_true,
    List.attach, List.attachWith, List.pmap, List.all, List.any, List.takeWhile, List.drop,
    List.length, List.filterMap, List.flatMap, List.map, List.mapM, List.mapM.loop, List.reverse,
    List.reverseAux, List.append, List.cons_append, List.nil_append, Id.run, pure, bind, Option.bind,
    Bool.and_true, Bool.true_and, Bool.or_false, Bool.false_or, Bool.not_false, hF, hE, hm,
    n0, n1, n2, n3, n4, n5, n6, n7, n8, n9, n10, n11, n12, n13, n14]
  all_goals with_unfolding_all rfl

/-- The six tensors in parameter and creation order. `Out` has the packed extent `S + N`. -/
def matrixTensors (M S N D : Nat) : List (Lean.Name × Expr.Scalar) :=
  [(`Res, .region ⟨addr `Res, [⟨M, S * D⟩, ⟨S, D⟩, ⟨D, 1⟩], .fp32, Bool.false⟩),
   (`Logits, .region ⟨addr `Logits, [⟨S, S⟩, ⟨S, 1⟩], .fp32, Bool.false⟩),
   (`Pre, .region ⟨addr `Pre, [⟨S, N⟩, ⟨N, 1⟩], .fp32, Bool.false⟩),
   (`Tau, .region ⟨addr `Tau, [⟨1, 1⟩], .fp32, Bool.false⟩),
   (`Consts, .region ⟨addr `Consts, [⟨2, 1⟩], .fp32, Bool.false⟩),
   (`Out, .region ⟨addr `Out, [⟨M, (S + N) * D⟩, ⟨S + N, D⟩, ⟨D, 1⟩], .fp32, Bool.false⟩)]

/-- The nine local allocations in source order. -/
def matrixAllocs (S N : Nat) : List Allocation :=
  let f32 := Value.ident `T.float32
  let sh := fun (xs : List Nat) => Value.list (xs.map Value.integer)
  [⟨`RZ, .local (sh [S, S]) f32⟩, ⟨`RU, .local (sh [S]) f32⟩, ⟨`RV, .local (sh [S]) f32⟩,
   ⟨`RAcc, .local (sh [1]) f32⟩, ⟨`PZ, .local (sh [S, N]) f32⟩, ⟨`PU, .local (sh [S]) f32⟩,
   ⟨`PV, .local (sh [N]) f32⟩, ⟨`PAcc, .local (sh [1]) f32⟩, ⟨`Mix, .local (sh [1]) f32⟩]

theorem matrix_allocations (f : Form) (M S N D iters : Nat) :
    (boundMatrix f M S N D iters).allocations = .ok (matrixAllocs S N) := by
  cases f <;> with_unfolding_all rfl

open private tensorsAt from VeriTile.TileLang.Exec.Cta in
theorem matrix_prepare (f : Form) (M S N D iters : Nat) (hM : 0 < M ∧ M ≤ 2^31) :
    Exec.prepare (boundMatrix f M S N D iters) 0 =
      .ok ⟨[M], [`b], matrixTensors M S N D, matrixAllocs S N, matrixCode f S N D iters⟩ := by
  unfold Exec.prepare
  rw [matrix_accepted]
  have hctx : (boundMatrix f M S N D iters).kernelContext =
      .ok ⟨[.integer M], [`b], [.integer 1, .integer 1, .integer 1]⟩ := by
    cases f <;> with_unfolding_all rfl
  rw [hctx, matrix_allocations]
  have h3 : 0 < M ∧ M ≤ 2147483648 := ⟨hM.1, by simpa using hM.2⟩
  have n1 : (`Logits == `Res) = Bool.false := rfl
  have n2 : (`Pre == `Res) = Bool.false := rfl
  have n3 : (`Pre == `Logits) = Bool.false := rfl
  have n4 : (`Tau == `Res) = Bool.false := rfl
  have n5 : (`Tau == `Logits) = Bool.false := rfl
  have n6 : (`Tau == `Pre) = Bool.false := rfl
  have n7 : (`Consts == `Res) = Bool.false := rfl
  have n8 : (`Consts == `Logits) = Bool.false := rfl
  have n9 : (`Consts == `Pre) = Bool.false := rfl
  have n10 : (`Consts == `Tau) = Bool.false := rfl
  have hcb : ∀ f' outer, Scale.checkArmBindings outer (matrixCode f' S N D iters) = .ok () := by
    intro f' outer; cases f' <;> exact Scale.checkArmBindings_of_noBranchPlainBinds outer rfl
  cases f <;> simp (config := {decide := Bool.true}) [boundMatrix, h3, tensorsAt,
    n1, n2, n3, n4, n5, n6, n7, n8, n9, n10, hcb, Exec.region,
    Expr.denseAxes, Params.preludeOf, Params.readPrelude, matrixTensors, addr, List.lookup,
    List.mapM, List.mapM.loop, bind, pure, Except.bind, Except.pure]

/-- The executor context of CTA `b`. -/
abbrev ctxW (R : RoundingModel) (b S N : Nat) : Exec.Context := ctxL R b (matrixAllocs S N)

/-- The frame in which the matrix launch body starts. -/
def matrixFrame (R : RoundingModel) (M S N D b : Nat) (s : DistState) : Expr.Frame :=
  ⟨s, (`b, .integer b) :: matrixTensors M S N D, [`Res, `Logits, `Pre, `Tau, `Consts, `Out, `b],
    some (.real R)⟩

/-- The frame after the four allocations of the `Res_mix` normalization. -/
def fR (R : RoundingModel) (M S N D b : Nat) (σ : DistState) : Expr.Frame :=
  ⟨σ, (`RAcc, .region ⟨laddr b `RAcc, [⟨1, 1⟩], .fp32, Bool.false⟩) ::
      (`RV, .region ⟨laddr b `RV, [⟨S, 1⟩], .fp32, Bool.false⟩) ::
      (`RU, .region ⟨laddr b `RU, [⟨S, 1⟩], .fp32, Bool.false⟩) ::
      (`RZ, .region ⟨laddr b `RZ, [⟨S, S⟩, ⟨S, 1⟩], .fp32, Bool.false⟩) ::
      (`b, .integer b) :: matrixTensors M S N D,
    [`RAcc, `RV, `RU, `RZ, `Res, `Logits, `Pre, `Tau, `Consts, `Out, `b], some (.real R)⟩

/-- The frame after the four allocations of the `Branch_in` normalization. -/
def fP (R : RoundingModel) (M S N D b : Nat) (σ : DistState) : Expr.Frame :=
  ⟨σ, (`PAcc, .region ⟨laddr b `PAcc, [⟨1, 1⟩], .fp32, Bool.false⟩) ::
      (`PV, .region ⟨laddr b `PV, [⟨N, 1⟩], .fp32, Bool.false⟩) ::
      (`PU, .region ⟨laddr b `PU, [⟨S, 1⟩], .fp32, Bool.false⟩) ::
      (`PZ, .region ⟨laddr b `PZ, [⟨S, N⟩, ⟨N, 1⟩], .fp32, Bool.false⟩) :: (fR R M S N D b σ).names,
    `PAcc :: `PV :: `PU :: `PZ :: (fR R M S N D b σ).fixed, some (.real R)⟩

/-- The frame after the `Mix` allocation. -/
def fX (R : RoundingModel) (M S N D b : Nat) (σ : DistState) : Expr.Frame :=
  { fP R M S N D b σ with
    names := (`Mix, .region ⟨laddr b `Mix, [⟨1, 1⟩], .fp32, Bool.false⟩) :: (fP R M S N D b σ).names,
    fixed := `Mix :: (fP R M S N D b σ).fixed }

theorem rNames : NormNames `RZ `RU `RV `RAcc `Logits :=
  ⟨by decide, by name_ne, by name_ne, by name_ne, by name_ne, by name_ne, by name_ne⟩

theorem pNames : NormNames `PZ `PU `PV `PAcc `Pre :=
  ⟨by decide, by name_ne, by name_ne, by name_ne, by name_ne, by name_ne, by name_ne⟩

theorem rFrame (R : RoundingModel) (M S N D b : Nat) (σ : DistState) :
    NormFrame R b S S `RZ `RU `RV `RAcc `Logits (fR R M S N D b σ) :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

theorem pFrame (R : RoundingModel) (M S N D b : Nat) (σ : DistState) :
    NormFrame R b S N `PZ `PU `PV `PAcc `Pre (fP R M S N D b σ) :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

open private binary intOf signed int32 from VeriTile.TileLang.DSL.Expr in
theorem eval_int_add (f : Expr.Frame) (x y : Value) (a c : Nat)
    (hx : Expr.eval f x = .ok (.integer (a : Int))) (hy : Expr.eval f y = .ok (.integer (c : Int)))
    (h : a + c < 2^31) : Expr.eval f (.binary .add x y) = .ok (.integer ((a + c : Nat) : Int)) := by
  have hlo : -(2 : Int)^31 ≤ (a : Int) + (c : Int) := by omega
  have hhi : (a : Int) + (c : Int) < (2 : Int)^31 := by
    have : ((a + c : Nat) : Int) < (2 : Int)^31 := by omega
    simpa [Int.natCast_add] using this
  simp only [Expr.eval, hx, hy, bind, Except.bind, pure, Except.pure,
    binary, intOf, signed, int32, Bool.false_or, Bool.false_eq_true, ↓reduceIte,
    hlo, hhi, decide_true, Bool.and_self, Int.natCast_add]

/-- The output loop over `i`: row `row` of `Out` gets the serial sum over `j` of `w * x`. -/
theorem out_i (ctx : Exec.Context) (R : RoundingModel) (M S N D b : Nat) (σ0 : DistState)
    (no nq off : Nat) (w x row : Value) (hb : b < M) (hno : no < 2^31) (hnq : nq < 2^31)
    (hD : D < 2^31) (hT : off + no ≤ S + N) (s : DistState) (val : Nat → Nat → ℝ)
    (g : Nat → Nat → Nat → ℝ) (Keep : DistState → Prop)
    (hkM : ∀ σ c, Keep σ → Keep (σ.putCell (laddr b `Mix 0) c))
    (hkO : ∀ σ c p, Keep σ → Keep (σ.putCell (addr `Out p) c))
    (hrow : ∀ (fr : Expr.Frame) (k : Nat), k < no → fr.names.lookup `i = some (.integer k) →
      Expr.eval fr row = .ok (.integer ((off + k : Nat) : Int)))
    (hterm : ∀ σ k m p, k < no → m < D → p < nq → Keep σ →
      (∀ (n : Lean.Name) i, n.toString ≠ (`Out).toString → σ.cell (addr n i) = s.cell (addr n i)) →
      Expr.eval (bindIdx { bindIdx { bindIdx { fX R M S N D b σ0 with memory := σ } `i k with memory := σ }
        `d m with memory := σ } `j p) (.binary .mul w x) = .ok (.float .fp32 (some (g k m p))))
    (hv : ∀ k < no, ∀ m < D, val (off + k) m = acc nq (g k m))
    (h0 : OutInv R s σ0 b (S + N) D val (fun r _ => r < off)) (hk0 : Keep σ0) :
    ∃ σ', Exec.execStmt ctx (fX R M S N D b σ0) (outLoop `i `j no nq D w x row) =
        .ok { fX R M S N D b σ0 with memory := σ' } ∧
      OutInv R s σ' b (S + N) D val (fun r _ => r < off + no) ∧ Keep σ' := by
  let C : Nat → Nat → Nat → Nat → Prop := fun k m r e => r < off + k ∨ (r = off + k ∧ e < m)
  let I : (Nat → Nat → Prop) → DistState → Prop := fun done σ =>
    OutInv R s σ b (S + N) D val done ∧ Keep σ
  have hmix : ∀ done σ c, I done σ → I done (σ.putCell (laddr b `Mix 0) c) := by
    intro done σ c ⟨⟨h1, h2⟩, h3⟩
    exact ⟨⟨fun a ha hn' => by rw [putL_glob _ _ _ _ _ _ ha]; exact h1 a ha hn',
      fun j hj d hd hdn => by rw [putL_glob _ _ _ _ _ _ rfl]; exact h2 j hj d hd hdn⟩, hkM _ _ h3⟩
  have hread : ∀ done σ (n : Lean.Name) i, I done σ → n.toString ≠ (`Out).toString →
      σ.cell (addr n i) = s.cell (addr n i) :=
    fun done σ n i h hn => h.1.1 _ rfl (fun _ _ _ _ _ => addr_ne_name _ _ hn)
  obtain ⟨σ', h, hP⟩ := loop_inv ctx (fX R M S N D b σ0) `i no
    [loopN `d D [put `Mix [.integer 0] (.decimal "0.0"),
      loopN `j nq [put `Mix [.integer 0] (.binary .add mix (.binary .mul w x))],
      put `Out [.ident `b, row, .ident `d] mix]]
    (fun k σ => I (fun r _ => r < off + k) σ) hno
    (by simp (config := {decide := Bool.true}) [fX, fP, fR]) ⟨h0, hk0⟩ (by
      intro k σk hk hIk
      let fk := bindIdx { fX R M S N D b σ0 with memory := σk } `i k
      obtain ⟨σ2, h2, hP2⟩ := loop_inv ctx fk `d D
        [put `Mix [.integer 0] (.decimal "0.0"),
         loopN `j nq [put `Mix [.integer 0] (.binary .add mix (.binary .mul w x))],
         put `Out [.ident `b, row, .ident `d] mix]
        (fun m σ => I (C k m) σ) hD
        (by simp (config := {decide := Bool.true}) [fk, fX, fP, fR, bindIdx])
        (by
          obtain ⟨⟨h1, h2⟩, h3⟩ := hIk
          refine ⟨⟨fun a ha hn => h1 a ha (fun j hj d hd hjk => hn j hj d hd (Or.inl hjk)),
            fun j hj d hd hc => h2 j hj d hd (by
              rcases hc with hc | ⟨_, hc⟩
              · exact hc
              · exact absurd hc (Nat.not_lt_zero _))⟩, h3⟩) (by
          intro m σm hm hIm
          let fd := bindIdx { fk with memory := σm } `d m
          have h1 := stepL1 fd R rfl b `Mix 1 (.integer 0) _ 0 (by decide) .real (Or.inr rfl) 0 rfl
            (eval_int fd 0 (by decide)) (eval_dec_0_0 fd R rfl)
          let f1 : Expr.Frame := { fd with memory := σm.putCell (laddr b `Mix 0) (.of .fp32 (some 0)) }
          obtain ⟨σ2, h2, hI2, ha2⟩ := accum_loop ctx R b f1 rfl `j `Mix nq (.binary .mul w x)
            (fun p => g k m p) (I (C k m)) hnq
            (by simp (config := {decide := Bool.true}) [f1, fd, fk, fX, fP, fR, bindIdx]) (fun _ _ => rfl)
            (fun σ c h => hmix _ σ c h)
            (fun p σ hp hI => hterm σ k m p hk hm hp hI.2 (fun n i hn => hread _ σ n i hI hn))
            (hmix _ _ _ hIm) (putCell_cell_eq _ _ _)
          let f2 : Expr.Frame := { f1 with memory := σ2 }
          have hMx : Expr.eval f2 mix = .ok (.float .fp32 (some (acc nq (g k m)))) :=
            evalL1 f2 R rfl b `Mix 1 (.integer 0) 0 (by decide) _ rfl (eval_int f2 0 (by decide)) ha2
          have h3 := stepG3 f2 R rfl `Out M (S + N) D (.ident `b) row (.ident `d) _ b (off + k) m hb
            (by omega) hm _ rfl (eval_ident _ _ _ rfl) (hrow f2 k hk rfl) (eval_ident _ _ _ rfl) hMx
          have hI := (execStmts_ok_cons ctx _ _ _ _ ((execStmt_put ctx _ _ _ _).trans h1)).trans
            ((execStmts_ok_cons ctx _ _ _ _ h2).trans
            ((execStmts_ok_cons ctx _ _ _ [] ((execStmt_put ctx _ _ _ _).trans h3)).trans
              (Exec.execStmts_nil _ _)))
          refine ⟨_, hI, ⟨⟨?_, ?_⟩, hkO _ _ _ hI2.2⟩⟩
          · intro a ha hn
            rw [putCell_cell_ne _ _ _ _ (hn (off + k) (by omega) m hm (Or.inr ⟨rfl, Nat.lt_succ_self _⟩))]
            refine hI2.1.1 a ha (fun j hj d hd hc => hn j hj d hd ?_)
            rcases hc with hc | ⟨h1, h2⟩
            · exact Or.inl hc
            · exact Or.inr ⟨h1, by omega⟩
          · intro j hj d hd hc
            by_cases he : j = off + k ∧ d = m
            · obtain ⟨rfl, rfl⟩ := he; rw [hv k hk _ (by assumption)]; exact putCell_cell_eq _ _ _
            · rw [putCell_cell_ne _ _ _ _ (fun h => he (off3_inj hd hm (congrArg Addr.offset h)))]
              refine hI2.1.2 j hj d hd ?_
              rcases hc with hc | ⟨h1, h2⟩
              · exact Or.inl hc
              · exact Or.inr ⟨h1, by
                  rcases Nat.lt_succ_iff_lt_or_eq.mp h2 with h3 | h3
                  · exact h3
                  · exact absurd ⟨h1, h3⟩ he⟩)
      have hI := (execStmts_ok_cons ctx _ _ _ [] h2).trans (Exec.execStmts_nil _ _)
      obtain ⟨⟨h1, h2'⟩, h3⟩ := hP2
      refine ⟨_, hI, ⟨⟨fun a ha hn => h1 a ha (fun j hj d hd hc => hn j hj d hd (by
          rcases hc with hc | ⟨rfl, _⟩
          · omega
          · omega)), fun j hj d hd hc => h2' j hj d hd (by
          rcases Nat.lt_succ_iff_lt_or_eq.mp (show j < off + k + 1 by omega) with hc | hc
          · exact Or.inl hc
          · exact Or.inr ⟨hc, hd⟩)⟩, h3⟩⟩)
  exact ⟨σ', h, hP⟩

/-- The output loop over `j`: row `row` of `Out` gets the serial sum over `i` of `w * x`. -/
theorem out_j (ctx : Exec.Context) (R : RoundingModel) (M S N D b : Nat) (σ0 : DistState)
    (no nq off : Nat) (w x row : Value) (hb : b < M) (hno : no < 2^31) (hnq : nq < 2^31)
    (hD : D < 2^31) (hT : off + no ≤ S + N) (s : DistState) (val : Nat → Nat → ℝ)
    (g : Nat → Nat → Nat → ℝ) (Keep : DistState → Prop)
    (hkM : ∀ σ c, Keep σ → Keep (σ.putCell (laddr b `Mix 0) c))
    (hkO : ∀ σ c p, Keep σ → Keep (σ.putCell (addr `Out p) c))
    (hrow : ∀ (fr : Expr.Frame) (k : Nat), k < no → fr.names.lookup `j = some (.integer k) →
      Expr.eval fr row = .ok (.integer ((off + k : Nat) : Int)))
    (hterm : ∀ σ k m p, k < no → m < D → p < nq → Keep σ →
      (∀ (n : Lean.Name) i, n.toString ≠ (`Out).toString → σ.cell (addr n i) = s.cell (addr n i)) →
      Expr.eval (bindIdx { bindIdx { bindIdx { fX R M S N D b σ0 with memory := σ } `j k with memory := σ }
        `d m with memory := σ } `i p) (.binary .mul w x) = .ok (.float .fp32 (some (g k m p))))
    (hv : ∀ k < no, ∀ m < D, val (off + k) m = acc nq (g k m))
    (h0 : OutInv R s σ0 b (S + N) D val (fun r _ => r < off)) (hk0 : Keep σ0) :
    ∃ σ', Exec.execStmt ctx (fX R M S N D b σ0) (outLoop `j `i no nq D w x row) =
        .ok { fX R M S N D b σ0 with memory := σ' } ∧
      OutInv R s σ' b (S + N) D val (fun r _ => r < off + no) ∧ Keep σ' := by
  let C : Nat → Nat → Nat → Nat → Prop := fun k m r e => r < off + k ∨ (r = off + k ∧ e < m)
  let I : (Nat → Nat → Prop) → DistState → Prop := fun done σ =>
    OutInv R s σ b (S + N) D val done ∧ Keep σ
  have hmix : ∀ done σ c, I done σ → I done (σ.putCell (laddr b `Mix 0) c) := by
    intro done σ c ⟨⟨h1, h2⟩, h3⟩
    exact ⟨⟨fun a ha hn' => by rw [putL_glob _ _ _ _ _ _ ha]; exact h1 a ha hn',
      fun j hj d hd hdn => by rw [putL_glob _ _ _ _ _ _ rfl]; exact h2 j hj d hd hdn⟩, hkM _ _ h3⟩
  have hread : ∀ done σ (n : Lean.Name) i, I done σ → n.toString ≠ (`Out).toString →
      σ.cell (addr n i) = s.cell (addr n i) :=
    fun done σ n i h hn => h.1.1 _ rfl (fun _ _ _ _ _ => addr_ne_name _ _ hn)
  obtain ⟨σ', h, hP⟩ := loop_inv ctx (fX R M S N D b σ0) `j no
    [loopN `d D [put `Mix [.integer 0] (.decimal "0.0"),
      loopN `i nq [put `Mix [.integer 0] (.binary .add mix (.binary .mul w x))],
      put `Out [.ident `b, row, .ident `d] mix]]
    (fun k σ => I (fun r _ => r < off + k) σ) hno
    (by simp (config := {decide := Bool.true}) [fX, fP, fR]) ⟨h0, hk0⟩ (by
      intro k σk hk hIk
      let fk := bindIdx { fX R M S N D b σ0 with memory := σk } `j k
      obtain ⟨σ2, h2, hP2⟩ := loop_inv ctx fk `d D
        [put `Mix [.integer 0] (.decimal "0.0"),
         loopN `i nq [put `Mix [.integer 0] (.binary .add mix (.binary .mul w x))],
         put `Out [.ident `b, row, .ident `d] mix]
        (fun m σ => I (C k m) σ) hD
        (by simp (config := {decide := Bool.true}) [fk, fX, fP, fR, bindIdx])
        (by
          obtain ⟨⟨h1, h2⟩, h3⟩ := hIk
          refine ⟨⟨fun a ha hn => h1 a ha (fun j hj d hd hjk => hn j hj d hd (Or.inl hjk)),
            fun j hj d hd hc => h2 j hj d hd (by
              rcases hc with hc | ⟨_, hc⟩
              · exact hc
              · exact absurd hc (Nat.not_lt_zero _))⟩, h3⟩) (by
          intro m σm hm hIm
          let fd := bindIdx { fk with memory := σm } `d m
          have h1 := stepL1 fd R rfl b `Mix 1 (.integer 0) _ 0 (by decide) .real (Or.inr rfl) 0 rfl
            (eval_int fd 0 (by decide)) (eval_dec_0_0 fd R rfl)
          let f1 : Expr.Frame := { fd with memory := σm.putCell (laddr b `Mix 0) (.of .fp32 (some 0)) }
          obtain ⟨σ2, h2, hI2, ha2⟩ := accum_loop ctx R b f1 rfl `i `Mix nq (.binary .mul w x)
            (fun p => g k m p) (I (C k m)) hnq
            (by simp (config := {decide := Bool.true}) [f1, fd, fk, fX, fP, fR, bindIdx]) (fun _ _ => rfl)
            (fun σ c h => hmix _ σ c h)
            (fun p σ hp hI => hterm σ k m p hk hm hp hI.2 (fun n i hn => hread _ σ n i hI hn))
            (hmix _ _ _ hIm) (putCell_cell_eq _ _ _)
          let f2 : Expr.Frame := { f1 with memory := σ2 }
          have hMx : Expr.eval f2 mix = .ok (.float .fp32 (some (acc nq (g k m)))) :=
            evalL1 f2 R rfl b `Mix 1 (.integer 0) 0 (by decide) _ rfl (eval_int f2 0 (by decide)) ha2
          have h3 := stepG3 f2 R rfl `Out M (S + N) D (.ident `b) row (.ident `d) _ b (off + k) m hb
            (by omega) hm _ rfl (eval_ident _ _ _ rfl) (hrow f2 k hk rfl) (eval_ident _ _ _ rfl) hMx
          have hI := (execStmts_ok_cons ctx _ _ _ _ ((execStmt_put ctx _ _ _ _).trans h1)).trans
            ((execStmts_ok_cons ctx _ _ _ _ h2).trans
            ((execStmts_ok_cons ctx _ _ _ [] ((execStmt_put ctx _ _ _ _).trans h3)).trans
              (Exec.execStmts_nil _ _)))
          refine ⟨_, hI, ⟨⟨?_, ?_⟩, hkO _ _ _ hI2.2⟩⟩
          · intro a ha hn
            rw [putCell_cell_ne _ _ _ _ (hn (off + k) (by omega) m hm (Or.inr ⟨rfl, Nat.lt_succ_self _⟩))]
            refine hI2.1.1 a ha (fun j hj d hd hc => hn j hj d hd ?_)
            rcases hc with hc | ⟨h1, h2⟩
            · exact Or.inl hc
            · exact Or.inr ⟨h1, by omega⟩
          · intro j hj d hd hc
            by_cases he : j = off + k ∧ d = m
            · obtain ⟨rfl, rfl⟩ := he; rw [hv k hk _ (by assumption)]; exact putCell_cell_eq _ _ _
            · rw [putCell_cell_ne _ _ _ _ (fun h => he (off3_inj hd hm (congrArg Addr.offset h)))]
              refine hI2.1.2 j hj d hd ?_
              rcases hc with hc | ⟨h1, h2⟩
              · exact Or.inl hc
              · exact Or.inr ⟨h1, by
                  rcases Nat.lt_succ_iff_lt_or_eq.mp h2 with h3 | h3
                  · exact h3
                  · exact absurd ⟨h1, h3⟩ he⟩)
      have hI := (execStmts_ok_cons ctx _ _ _ [] h2).trans (Exec.execStmts_nil _ _)
      obtain ⟨⟨h1, h2'⟩, h3⟩ := hP2
      refine ⟨_, hI, ⟨⟨fun a ha hn => h1 a ha (fun j hj d hd hc => hn j hj d hd (by
          rcases hc with hc | ⟨rfl, _⟩
          · omega
          · omega)), fun j hj d hd hc => h2' j hj d hd (by
          rcases Nat.lt_succ_iff_lt_or_eq.mp (show j < off + k + 1 by omega) with hc | hc
          · exact Or.inl hc
          · exact Or.inr ⟨hc, hd⟩)⟩, h3⟩⟩)
  exact ⟨σ', h, hP⟩

/-- One output cell: row `r < S` is a `res_mix` row and row `S + j` is a `branch_in` row. -/
def outVal (S N iters : Nat) (c₀ c₁ : ℝ) (zl zp res : Nat → Nat → ℝ) (r d : Nat) : ℝ :=
  if r < S then acc S (fun j => wt S S iters c₀ c₁ zl r j * res j d)
  else acc S (fun i => wt S N iters c₀ c₁ zp i (r - S) * res i d)

theorem matrix_body (f : Form) (R : RoundingModel) (M S N D iters b : Nat) (s : DistState)
    (c₀ c₁ τ : ℝ) (xl xp res : Nat → Nat → ℝ) (hb : b < M) (hSN : S + N < 2^31)
    (hD : D < 2^31) (hI : iters < 2^31)
    (hres : ∀ j < S, ∀ d < D, s.cell (addr `Res (b * (S * D) + j * D + d)) = .of .fp32 (some (res j d)))
    (hl : ∀ i < S, ∀ j < S, s.cell (addr `Logits (i * S + j)) = .of .fp32 (some (xl i j)))
    (hp : ∀ i < S, ∀ j < N, s.cell (addr `Pre (i * N + j)) = .of .fp32 (some (xp i j)))
    (htau : s.cell (addr `Tau 0) = .of .fp32 (some τ))
    (hc₀ : s.cell (addr `Consts 0) = .of .fp32 (some c₀))
    (hc₁ : s.cell (addr `Consts 1) = .of .fp32 (some c₁)) :
    ∃ after, Exec.execStmts (ctxW R b S N) (matrixFrame R M S N D b s) (matrixCode f S N D iters) =
        .ok after ∧
      OutInv R s after.memory b (S + N) D
        (outVal S N iters c₀ c₁ (fun i j => xl i j / τ) (fun i j => xp i j / τ) res)
        (fun r _ => r < S + N) := by
  have hS : S < 2^31 := by omega
  have hN : N < 2^31 := by omega
  let wR := wt S S iters c₀ c₁ (fun i j => xl i j / τ)
  let wP := wt S N iters c₀ c₁ (fun i j => xp i j / τ)
  let val := outVal S N iters c₀ c₁ (fun i j => xl i j / τ) (fun i j => xp i j / τ) res
  obtain ⟨σ1, h1, hg1, hz1⟩ := norm_run (ctxW R b S N) R b S S `RZ `RU `RV `RAcc `Logits rNames (first f)
    (fR R M S N D b s) (rFrame R M S N D b s) (by simp [fR]) (by simp [fR]) (by simp [fR])
    s iters c₀ c₁ τ xl hS hS hI (Glob s)
    (fun _ _ _ _ _ h a ha => by rw [putL_glob _ _ _ _ _ _ ha]; exact h a ha) (fun _ h => h) (fun _ _ => rfl)
    hl htau hc₀ hc₁
  obtain ⟨σ2, h2, hg2, hz2⟩ := norm_run (ctxW R b S N) R b S N `PZ `PU `PV `PAcc `Pre pNames (second f)
    (fP R M S N D b σ1) (pFrame R M S N D b σ1) (by simp [fP, fR]) (by simp [fP, fR]) (by simp [fP, fR])
    s iters c₀ c₁ τ xp hS hN hI (fun σ => Glob s σ ∧ ZOK b `RZ S S σ wR)
    (by
      intro σ n o c hn ⟨hg, hz⟩
      refine ⟨fun a ha => by rw [putL_glob _ _ _ _ _ _ ha]; exact hg a ha, fun i hi j hj => ?_⟩
      have hne : (`RZ : Lean.Name).toString ≠ n.toString := by
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hn
        rcases hn with rfl | rfl | rfl | rfl <;> name_ne
      rw [putL_region _ _ _ _ _ _ _ hne]
      exact hz i hi j hj)
    (fun _ h => h.1) ⟨hg1, hz1⟩ hp htau hc₀ hc₁
  let Keep : DistState → Prop := fun σ => ZOK b `RZ S S σ wR ∧ ZOK b `PZ S N σ wP
  have hkM : ∀ σ c, Keep σ → Keep (σ.putCell (laddr b `Mix 0) c) := by
    intro σ c ⟨h1, h2⟩
    exact ⟨fun i hi j hj => by rw [putL_region _ _ _ _ _ _ _ (by name_ne)]; exact h1 i hi j hj,
      fun i hi j hj => by rw [putL_region _ _ _ _ _ _ _ (by name_ne)]; exact h2 i hi j hj⟩
  have hkO : ∀ σ c p, Keep σ → Keep (σ.putCell (addr `Out p) c) := by
    intro σ c p ⟨h1, h2⟩
    exact ⟨fun i hi j hj => by
        rw [putCell_cell_ne _ _ _ _ (fun h => glob_ne_local _ _ _ _ _ h.symm)]; exact h1 i hi j hj,
      fun i hi j hj => by
        rw [putCell_cell_ne _ _ _ _ (fun h => glob_ne_local _ _ _ _ _ h.symm)]; exact h2 i hi j hj⟩
  obtain ⟨σ3, h3, hO3, hk3⟩ := out_i (ctxW R b S N) R M S N D b σ2 S S 0 (loadAt `RZ [.ident `i, .ident `j])
    (loadAt `Res [.ident `b, .ident `j, .ident `d]) (.ident `i) hb hS hS hD (by omega) s val
    (fun k m p => wR k p * res p m) Keep hkM hkO
    (fun fr k _ h => by simpa using eval_ident fr _ _ h)
    (fun σ k m p hk hm hq hK hrd =>
      eval_fp32_mul _ R rfl _ _ _ _
        (evalL2 _ R rfl b `RZ S S (.ident `i) (.ident `j) k p hk hq _ rfl
          (eval_ident _ _ _ rfl) (eval_ident _ _ _ rfl) (hK.1 k hk p hq))
        (evalG3 _ R rfl `Res M S D (.ident `b) (.ident `j) (.ident `d) b p m hb hq hm _ rfl
          (eval_ident _ _ _ rfl) (eval_ident _ _ _ rfl) (eval_ident _ _ _ rfl)
          ((hrd `Res _ (by name_ne)).trans (hres p hq m hm))))
    (fun k hk m _ => by simp [val, outVal, hk, wR])
    ⟨fun a ha _ => hg2.1 a ha, fun _ _ _ _ h => absurd h (Nat.not_lt_zero _)⟩ ⟨hg2.2, hz2⟩
  obtain ⟨σ4, h4, hO4, -⟩ := out_j (ctxW R b S N) R M S N D b σ3 N S S (loadAt `PZ [.ident `i, .ident `j])
    (loadAt `Res [.ident `b, .ident `i, .ident `d]) (.binary .add (.integer S) (.ident `j)) hb hN hS hD (by omega) s val
    (fun k m p => wP p k * res p m) Keep hkM hkO
    (fun fr k hk h => eval_int_add fr _ _ S k (eval_int fr S hS) (eval_ident fr _ _ h) (by omega))
    (fun σ k m p hk hm hq hK hrd =>
      eval_fp32_mul _ R rfl _ _ _ _
        (evalL2 _ R rfl b `PZ S N (.ident `i) (.ident `j) p k hq hk _ rfl
          (eval_ident _ _ _ rfl) (eval_ident _ _ _ rfl) (hK.2 p hq k hk))
        (evalG3 _ R rfl `Res M S D (.ident `b) (.ident `i) (.ident `d) b p m hb hq hm _ rfl
          (eval_ident _ _ _ rfl) (eval_ident _ _ _ rfl) (eval_ident _ _ _ rfl)
          ((hrd `Res _ (by name_ne)).trans (hres p hq m hm))))
    (fun k _ m _ => by simp [val, outVal, wP])
    (by simpa using hO3) hk3
  refine ⟨{ fX R M S N D b σ3 with memory := σ4 }, ?_, hO4⟩
  unfold matrixCode
  refine (execStmts_ok_cons _ _ _ _ _ (alloc_step R b (matrixAllocs S N) (matrixFrame R M S N D b s) `RZ
    [S, S] [⟨S, S⟩, ⟨S, 1⟩] rfl (by simp [Expr.denseAxes]))).trans ?_
  refine (execStmts_ok_cons _ _ _ _ _ (alloc_step R b (matrixAllocs S N) _ `RU [S] [⟨S, 1⟩] rfl
    (by simp [Expr.denseAxes]))).trans ?_
  refine (execStmts_ok_cons _ _ _ _ _ (alloc_step R b (matrixAllocs S N) _ `RV [S] [⟨S, 1⟩] rfl
    (by simp [Expr.denseAxes]))).trans ?_
  refine (execStmts_ok_cons _ _ _ _ _ (alloc_step R b (matrixAllocs S N) _ `RAcc [1] [⟨1, 1⟩] rfl
    (by simp [Expr.denseAxes]))).trans ?_
  refine (execStmts_ok_append _ _ _ _ _ h1).trans ?_
  refine (execStmts_ok_cons _ _ _ _ _ (alloc_step R b (matrixAllocs S N) _ `PZ [S, N] [⟨S, N⟩, ⟨N, 1⟩] rfl
    (by simp [Expr.denseAxes]))).trans ?_
  refine (execStmts_ok_cons _ _ _ _ _ (alloc_step R b (matrixAllocs S N) _ `PU [S] [⟨S, 1⟩] rfl
    (by simp [Expr.denseAxes]))).trans ?_
  refine (execStmts_ok_cons _ _ _ _ _ (alloc_step R b (matrixAllocs S N) _ `PV [N] [⟨N, 1⟩] rfl
    (by simp [Expr.denseAxes]))).trans ?_
  refine (execStmts_ok_cons _ _ _ _ _ (alloc_step R b (matrixAllocs S N) _ `PAcc [1] [⟨1, 1⟩] rfl
    (by simp [Expr.denseAxes]))).trans ?_
  refine (execStmts_ok_append _ _ _ _ _ h2).trans ?_
  refine (execStmts_ok_cons _ _ _ _ _ (alloc_step R b (matrixAllocs S N) (fP R M S N D b σ2) `Mix [1]
    [⟨1, 1⟩] rfl (by simp [Expr.denseAxes]))).trans ?_
  refine (execStmts_ok_cons _ _ _ _ _ h3).trans ?_
  exact (execStmts_ok_cons _ _ _ _ [] h4).trans (Exec.execStmts_nil _ _)

open private runCta from VeriTile.TileLang.Exec.Cta in
/-- CTA `b` of the matrix kernel on the shared executor. Each output cell `(b, r, d)` with
`r < S + N` holds the stored value of `outVal`, and no other global cell changes. -/
theorem tilelang_matrix (f : Form) (R : RoundingModel) (M S N D iters b : Nat) (c₀ c₁ τ : ℝ)
    (xl xp res : Nat → Nat → ℝ) (s : DistState) (hv : b < M ∧ M ≤ 2^31) (hSN : S + N < 2^31)
    (hD : D < 2^31) (hI : iters < 2^31) (hr : 0 < s.numRanks)
    (hres : ∀ j < S, ∀ d < D, s.cell (addr `Res (b * (S * D) + j * D + d)) = .of .fp32 (some (res j d)))
    (hl : ∀ i < S, ∀ j < S, s.cell (addr `Logits (i * S + j)) = .of .fp32 (some (xl i j)))
    (hp : ∀ i < S, ∀ j < N, s.cell (addr `Pre (i * N + j)) = .of .fp32 (some (xp i j)))
    (htau : s.cell (addr `Tau 0) = .of .fp32 (some τ))
    (hc₀ : s.cell (addr `Consts 0) = .of .fp32 (some c₀))
    (hc₁ : s.cell (addr `Consts 1) = .of .fp32 (some c₁)) :
    ∃ t, (boundMatrix f M S N D iters).execCta R Ops.supportConservative ⟨0, [b]⟩ s = .ok t ∧
      OutInv R s t b (S + N) D
        (outVal S N iters c₀ c₁ (fun i j => xl i j / τ) (fun i j => xp i j / τ) res) (fun _ _ => True) := by
  obtain ⟨hb, hM⟩ := hv
  obtain ⟨after, hrun, hP⟩ := matrix_body f R M S N D iters b s c₀ c₁ τ xl xp res hb hSN hD hI
    hres hl hp htau hc₀ hc₁
  refine ⟨after.memory, ?_, fun a ha hn => hP.1 a ha (fun r hr d hd _ => hn r hr d hd trivial),
    fun r hr d hd _ => hP.2 r hr d hd hr⟩
  have hmode : (boundMatrix f M S N D iters).mode = .tileLang := by cases f <;> rfl
  unfold Program.execCta
  rw [matrix_prepare f M S N D iters ⟨by omega, hM⟩, hmode]
  simp [runCta, hr, hb, bind, pure, Except.bind, Except.pure]
  erw [hrun]

/-! ## Bridge to the Triton recurrence -/

def tritonMatrix (S N D iters : Nat) (tau : ℝ) : Form → ComputeKernel
  | .original => Kernels.matrixOriginal S N D iters tau
  | .middle => Kernels.matrixMiddleKernel "res" "h_res" "h_pre" "res_mix" "branch_in" S N D iters tau
  | .optimized => Kernels.matrixOptimizedKernel "res" "h_res" "h_pre" "res_mix" "branch_in" S N D iters tau

theorem scale_data {A B : Nat} (zs : Fin (A * B) → ℝ) (tau : ℝ) (a : Fin A) (b : Fin B) :
    (scale (matrixTile zs) tau).data (a, b, ()) = some (zs (finProdFinEquiv (a, b)) / tau) := by
  simp only [scale, matrixTile, Tile.bop_data]; rfl

/-- Under exact reals, log2(e) in `Consts[0]` and ln 2 in `Consts[1]`, the first `S` rows of the
TileLang output equal the Triton `res_mix` and the last `N` rows equal `branch_in`. -/
theorem matrix_cross_frontend (f : Form) (M S N D iters : Nat) (tau : ℝ) (s : BlockState)
    (d : DistState) (hv : s.pid < M ∧ M ≤ 2^31) (hSN : S + N < 2^31) (hD : D < 2^31)
    (hI : iters < 2^31) (hr : 0 < d.numRanks)
    (hres : ∀ i : Fin (S * D), d.cell (addr `Res (s.pid * (S * D) + i)) =
      .of .fp32 (some (s.readMem "res" (s.pid * (S * D) + i))))
    (hl : ∀ i : Fin (S * S), d.cell (addr `Logits i) = .of .fp32 (some (s.readMem "h_res" i)))
    (hp : ∀ i : Fin (S * N), d.cell (addr `Pre i) = .of .fp32 (some (s.readMem "h_pre" i)))
    (htau : d.cell (addr `Tau 0) = .of .fp32 (some tau))
    (hc₀ : d.cell (addr `Consts 0) = .of .fp32 (some (1 / Real.log 2)))
    (hc₁ : d.cell (addr `Consts 1) = .of .fp32 (some (Real.log 2))) :
    ∃ t u, exec (tritonMatrix S N D iters tau f) s = some t ∧
      (boundMatrix f M S N D iters).execCta .triv Ops.supportConservative ⟨0, [s.pid]⟩ d = .ok u ∧
      (∀ i : Fin (S * D), u.cell (addr `Out (s.pid * ((S + N) * D) + i)) =
        .of .fp32 (some (t.readMem "res_mix" (s.pid * (S * D) + i)))) ∧
      (∀ j : Fin (N * D), u.cell (addr `Out (s.pid * ((S + N) * D) + S * D + j)) =
        .of .fp32 (some (t.readMem "branch_in" (s.pid * (N * D) + j)))) := by
  let xs : Fin (S * D) → ℝ := fun i => s.readMem "res" (s.pid * (S * D) + i.val)
  let ys : Fin (S * S) → ℝ := fun i => s.readMem "h_res" (0 + i.val)
  let zs : Fin (S * N) → ℝ := fun i => s.readMem "h_pre" (0 + i.val)
  obtain ⟨t, ht, hv1, hw1, _⟩ := MatrixCorrect.matrix_region_run (second f) S N D iters tau s xs ys zs
    (fun _ => rfl) (fun _ => rfl) (fun _ => rfl)
  let xl : Nat → Nat → ℝ := fun i j => s.readMem "h_res" (i * S + j)
  let xp : Nat → Nat → ℝ := fun i j => s.readMem "h_pre" (i * N + j)
  let res : Nat → Nat → ℝ := fun j e => s.readMem "res" (s.pid * (S * D) + (j * D + e))
  obtain ⟨u, hu, hout⟩ := tilelang_matrix f .triv M S N D iters s.pid (1 / Real.log 2) (Real.log 2) tau
    xl xp res d hv hSN hD hI hr
    (fun j hj e he => by rw [Nat.add_assoc]; exact hres ⟨j * D + e, idx_lt hj he⟩)
    (fun i hi j hj => hl ⟨i * S + j, idx_lt hi hj⟩)
    (fun i hi j hj => hp ⟨i * N + j, idx_lt hi hj⟩) htau hc₀ hc₁
  have hfin : ∀ {A B : Nat} (a : Fin A) (b : Fin B), 0 + (finProdFinEquiv (a, b)).val = a.val * B + b.val := by
    intro A B a b; rw [finProdFinEquiv_apply_val]; simp only; ring
  have hZl : ∀ (a : Fin S) (b : Fin S), (scale (matrixTile ys) tau).data (a, b, ()) = some (xl a b / tau) := by
    intro a b; rw [scale_data]; simp only [ys, xl, hfin]
  have hZp : ∀ (a : Fin S) (b : Fin N), (scale (matrixTile zs) tau).data (a, b, ()) = some (xp a b / tau) := by
    intro a b; rw [scale_data]; simp only [zs, xp, hfin]
  have hWl := weights_data _ (fun a b => xl a b / tau) hZl iters
  have hWp := weights_data _ (fun a b => xp a b / tau) hZp iters
  have hX : ∀ (e : Fin S) (m : Fin D), xs (finProdFinEquiv (e, m)) = res e m := by
    intro e m
    show s.readMem _ (_ + (finProdFinEquiv (e, m)).val) = s.readMem _ (_ + (e.val * D + m.val))
    rw [finProdFinEquiv_apply_val]; congr 2; simp only; ring
  refine ⟨t, u, ?_, hu, fun i => ?_, fun j => ?_⟩
  · cases f
    · exact ht
    · exact MatrixRewrite.div_mul_rcp ((Kernels.matrixOriginal S N D iters tau).body.take 9)
        ((Kernels.matrixOriginal S N D iters tau).body.drop 10) "z" _ tau s t ht
    · exact ht
  · have e : s.pid * ((S + N) * D) + i.val = s.pid * ((S + N) * D) + i.divNat.val * D + i.modNat.val := by
      rw [Nat.add_assoc, fin_val]
    have hd := tile_dot_data S S D _ (matrixTile xs) i.divNat i.modNat
      (fun e => wt S S iters (1 / Real.log 2) (Real.log 2) (fun a b => xl a b / tau) i.divNat e)
      (fun e => xs (finProdFinEquiv (e, i.modNat))) (fun e => hWl i.divNat e) (fun e => rfl)
    rw [e, hout.2 i.divNat (by have := i.divNat.isLt; omega) i.modNat i.modNat.isLt trivial, hv1 i, RoundingModel.triv_round]
    simp only [matrixIndex] at hd ⊢
    erw [hd]
    simp only [outVal, i.divNat.isLt, if_true, ↓reduceIte, acc_eq_sum, hX, id]
    rfl
  · have e : s.pid * ((S + N) * D) + S * D + j.val =
        s.pid * ((S + N) * D) + (S + j.divNat.val) * D + j.modNat.val := by
      conv_lhs => rw [← fin_val j]
      ring
    have hd := tile_dot_data N S D (Tile.transpose [] _) (matrixTile xs) j.divNat j.modNat
      (fun e => wt S N iters (1 / Real.log 2) (Real.log 2) (fun a b => xp a b / tau) e j.divNat)
      (fun e => xs (finProdFinEquiv (e, j.modNat))) (fun e => by rw [Tile.transpose_nil_data, hWp])
      (fun e => rfl)
    rw [e, hout.2 (S + j.divNat) (by have := j.divNat.isLt; omega) j.modNat j.modNat.isLt trivial, hw1 j, RoundingModel.triv_round]
    simp only [matrixIndex] at hd ⊢
    erw [hd]
    simp only [outVal, show ¬ (S + j.divNat.val < S) by omega, if_false, ↓reduceIte, Nat.add_sub_cancel_left,
      acc_eq_sum, hX, id]
    rfl

-- The optimized entry cannot be used as the original scalar or matrix program.
example (matrix : Bool) : src matrix .optimized ≠
    patternFor matrix .original := by
  cases matrix <;> intro h <;>
    have he := congrArg (fun p => match p.definition with
      | .direct f => f.name | _ => Lean.Name.anonymous) h
  · exact (by decide : (`scalarOptimized : Lean.Name) ≠ `scalarKernel) he
  · exact (by decide : (`matrixOptimized : Lean.Name) ≠ `matrixKernel) he

#guard_msgs (drop info) in
#auditModuleAxioms
end
end VeriTile.Bench.TileLang.Examples.HyperConnectionsWidth
