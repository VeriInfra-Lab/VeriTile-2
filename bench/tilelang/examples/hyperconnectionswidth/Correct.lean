import bench.tilelang.examples.hyperconnectionswidth.Kernels
import bench.tilelang.examples.hyperconnectionsdepth.Sinkhorn
import bench.examples.HyperConnectionsWidth.RealCorrect
import bench.tilelang.examples.hyperconnectionsdepth.Steps

/-! Width. The scalar endpoint runs the bound source on the shared executor.
In the matrix endpoint the first S rows go to res_mix, the following N to
branch_in, and the guarded real model returns the two slices in that order. -/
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
  cases f <;> simp (config := {decide := Bool.true}) [boundScalar, h3, tensorsAt,
    n1, n2, n3, n4, n5, n6, n7, n8, n9, n10, Exec.region,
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

/-! ## Matrix endpoint (proof on hand model) -/

def tritonMatrix (S N D iters : Nat) (tau : ℝ) : Form → ComputeKernel
  | .original => Kernels.matrixOriginal S N D iters tau
  | .middle => Kernels.matrixMiddleKernel "res" "h_res" "h_pre" "res_mix" "branch_in" S N D iters tau
  | .optimized => Kernels.matrixOptimizedKernel "res" "h_res" "h_pre" "res_mix" "branch_in" S N D iters tau

def matrixRow (p : Program) (f : Form) (S N D iters : Nat) (tau : ℝ)
    (res : Fin (S * D) → ℝ) (logits : Fin (S * S) → ℝ) (pre : Fin (S * N) → ℝ) :
    Option ((Fin (S * D) → ℝ) × (Fin (N * D) → ℝ)) := do
  guard (p = patternFor Bool.true f)
  let x := matrixTile res
  let r := Sinkhorn.normalize (first f) (matrixTile logits) tau iters
  let w := Sinkhorn.normalize (second f) (matrixTile pre) tau iters
  return ((fun i => ((Tile.dot [] r x).data (matrixIndex i)).unbotD 0),
    (fun j => ((Tile.dot [] (Tile.transpose [] w) x).data (matrixIndex j)).unbotD 0))

theorem matrix_cross_frontend (f : Form) (S N D iters : Nat) (tau : ℝ)
    (s : BlockState) (xs : Fin (S * D) → ℝ) (ys : Fin (S * S) → ℝ) (zs : Fin (S * N) → ℝ)
    (hx : ∀ i, s.readMem "res" (s.pid * (S * D) + i.val) = xs i)
    (hy : ∀ i, s.readMem "h_res" (0 + i.val) = ys i)
    (hz : ∀ i, s.readMem "h_pre" (0 + i.val) = zs i) :
    ∃ t, exec (tritonMatrix S N D iters tau f) s = some t ∧
      matrixRow (src Bool.true f) f S N D iters tau xs ys zs =
        some ((fun i => t.readMem "res_mix" (s.pid * (S * D) + i.val)),
          (fun j => t.readMem "branch_in" (s.pid * (N * D) + j.val))) := by
  obtain ⟨t, ht, hv, hw, _⟩ := MatrixCorrect.matrix_region_run (second f) S N D iters tau s xs ys zs hx hy hz
  refine ⟨t, ?_, ?_⟩
  · cases f
    · exact ht
    · exact MatrixRewrite.div_mul_rcp ((Kernels.matrixOriginal S N D iters tau).body.take 9)
        ((Kernels.matrixOriginal S N D iters tau).body.drop 10) "z" _ tau s t ht
    · exact ht
  · simp only [matrixRow, pinned, guard, if_pos, normalize_eq, hv, hw]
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
