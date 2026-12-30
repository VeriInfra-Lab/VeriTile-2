import bench.tilelang.examples.hyperconnectionsdepth.Kernels
import bench.tilelang.examples.hyperconnectionsdepth.Sinkhorn
import bench.examples.HyperConnectionsDepth.RealCorrect
import bench.tilelang.examples.hyperconnectionsdepth.Steps

/-! Depth. Both endpoints run the bound source on the shared executor. The matrix
proof follows the serial Sinkhorn loops cell by cell and then matches the result
with the Triton recurrence of `weights`. -/
namespace VeriTile.Bench.TileLang.Examples.HyperConnectionsDepth
open VeriTile.TileLang VeriTile.Triton VeriTile.Triton.LogSinkhorn VeriTile.Dist
open VeriTile.Bench.TileLang.Examples.Sinkhorn
open VeriTile.Bench.TileLang.Examples.Sinkhorn.Pattern
open VeriTile.Bench.Examples.HyperConnectionsDepth

noncomputable section
open scoped Classical
set_option maxRecDepth 16384
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false

def src (matrix opt : Bool) : Program :=
  if matrix then (if opt then matrixOptimized else matrixKernel)
  else if opt then scalarOptimized else scalarKernel

private def plus (opt : Bool) (r m : Value) : Value :=
  if opt then .binary .add m r else .binary .add r m

def patternFor (matrix opt : Bool) : Program :=
  let b := Value.ident `b
  let m := Value.ident `M
  let n := Value.ident `N
  let s := Value.ident `S
  let w := Value.ident `D
  let i := Value.ident `i
  let j := Value.ident `j
  let d := Value.ident `d
  if matrix then
    kernel (if opt then `matrixOptimized else `matrixKernel)
      [(`Res, [m,s,w]), (`Branch, [m,n,w]), (`Post, [n,s])] [m,s,w] [`M,`S,`N,`D,`Iters]
      (Pattern.normalize `PZ `PU `PV `PAcc `Post `N `S Bool.false ++
        [alloc `Mix [.integer 1], serial `j `S [serial `d `D
          (accumulate `i `N (loadAt `PZ [i,j]) (loadAt `Branch [b,i,d])
            (put `Out [b,j,d] (plus opt (loadAt `Res [b,j,d]) mix)))]])
  else
    kernel (if opt then `scalarOptimized else `scalarKernel)
      [(`Res, [m]), (`Branch, [m]), (`Post, [.integer 1])] [m] [`M]
      [.assign (.variable `mix) (.binary .mul
         (exponential (scaled Bool.false (loadAt `Post [.integer 0]))) (loadAt `Branch [b])),
       put `Out [b] (plus opt (loadAt `Res [b]) (.ident `mix))]

theorem pinned (matrix opt : Bool) : src matrix opt = patternFor matrix opt := by
  cases matrix <;> cases opt <;> rfl

theorem admitted (matrix opt : Bool) : (src matrix opt).accepted = Bool.true := by
  cases matrix <;> cases opt <;> decide +kernel

/-! ## Scalar endpoint on the shared executor (#2594)

`Program.execCta` runs the bound source: the FP32 point reads, the division,
`T.exp2`, both products, the sum and the global FP32 store. The host constant
log2(e) is a symbolic real here and rounded FP32 on device. -/

open Steps

/-- The launch body of the scalar kernel. -/
def scalarCode (opt : Bool) : List Statement :=
  [.assign (.variable `mix) (.binary .mul
     (exponential (scaled Bool.false (loadAt `Post [.integer 0]))) (loadAt `Branch [.ident `b])),
   put `Out [.ident `b] (plus opt (loadAt `Res [.ident `b]) (.ident `mix))]

def boundScalar (opt : Bool) (M : Nat) : Program :=
  let m := Value.integer M
  let f32 := Value.ident `T.float32
  { scalarKernel with definition := .direct {
    name := if opt then `scalarOptimized else `scalarKernel
    params := [.required `Res, .required `Branch, .required `Post, .required `Tau, .required `Consts]
    body := [
      .annotate `Res (.list [m]) f32, .annotate `Branch (.list [m]) f32,
      .annotate `Post (.list [.integer 1]) f32, .annotate `Tau (.list [.integer 1]) f32,
      .annotate `Consts (.list [.integer 2]) f32,
      .assign (.variable `Out) (.call `T.empty [.pos (.list [m]), .pos f32]),
      .kernel [.pos m, .keyword `threads (.integer 1)] [`b] (scalarCode opt),
      .ret (.ident `Out)] } }

theorem scalar_specialization (opt : Bool) (M : Nat) :
    (src Bool.false opt).bind [(`M, .integer M)] = .ok (boundScalar opt M) := by
  cases opt <;> rfl

/-- The six tensors in parameter and creation order. -/
def scalarTensors (M : Nat) : List (Lean.Name × Expr.Scalar) :=
  [(`Res, .region ⟨addr `Res, [⟨M, 1⟩], .fp32, Bool.false⟩),
   (`Branch, .region ⟨addr `Branch, [⟨M, 1⟩], .fp32, Bool.false⟩),
   (`Post, .region ⟨addr `Post, [⟨1, 1⟩], .fp32, Bool.false⟩),
   (`Tau, .region ⟨addr `Tau, [⟨1, 1⟩], .fp32, Bool.false⟩),
   (`Consts, .region ⟨addr `Consts, [⟨2, 1⟩], .fp32, Bool.false⟩),
   (`Out, .region ⟨addr `Out, [⟨M, 1⟩], .fp32, Bool.false⟩)]

/-- One output cell as a real number for host constant `c₀`. -/
def scalarValue (opt : Bool) (c₀ r x p τ : ℝ) : ℝ :=
  let mix := Real.exp (p / τ * c₀ * Real.log 2) * x
  if opt then mix + r else r + mix

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK placeOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty optionsOK parametersOK callAllowed Context Context.prelude
  from VeriTile.TileLang.DSL.Accepted in
open private checkProcedure hasCopy from VeriTile.TileLang.DSL.Transfer in
theorem scalar_accepted (opt : Bool) (M : Nat) : (boundScalar opt M).accepted = Bool.true := by
  have hnc : (boundScalar opt M).noncoherentLoadsAccepted = Bool.true :=
    noncoherentLoadsAccepted_tileLang _ (by cases opt <;> rfl)
  have htma : (boundScalar opt M).tmaSourcesAccepted = Bool.true := by
    cases opt <;> simp [Program.tmaSourcesAccepted, boundScalar, scalarCode, plus, put, loadAt,
      exponential, scaled, checkProcedure, hasCopy]
  have hF : sourceValueName `T.float32 = Bool.true := by decide
  have h1 : sourceIdentifier `Res = Bool.true := by decide
  have h2 : sourceIdentifier `Branch = Bool.true := by decide
  have h3 : sourceIdentifier `Post = Bool.true := by decide
  have h4 : sourceIdentifier `Tau = Bool.true := by decide
  have h5 : sourceIdentifier `Consts = Bool.true := by decide
  have h6 : sourceIdentifier `Out = Bool.true := by decide
  have hE : callAllowed .tileLang Context.prelude [] `T.empty
      [.pos (.list [.integer M]), .pos (.ident `T.float32)] = Bool.true := by
    with_unfolding_all rfl
  cases opt <;>
  refine accepted_of_direct _ _ _ _ rfl htma hnc rfl rfl rfl (by decide) (by decide) ?_ <;>
  simp only [directOK, launchOK, statementOK, topAllocationOK, staticOK, valueOK, argOK, indexOK,
    placeOK, callsEmpty, argCallsEmpty, indexCallsEmpty, stmtCallsEmpty, assignedNames,
    scalarCode, plus, put, loadAt, exponential, scaled, Pattern.tau, ↓reduceIte, Bool.false_eq_true,
    List.attach, List.attachWith, List.pmap, List.all, List.any, List.takeWhile, List.drop,
    List.length, List.filterMap, List.flatMap, List.map, List.mapM, List.mapM.loop, List.reverse,
    List.reverseAux, Id.run, pure, bind, Option.bind, Bool.and_true, Bool.true_and, Bool.or_false,
    Bool.false_or, Bool.not_false, hF, hE, h1, h2, h3, h4, h5, h6]
  all_goals with_unfolding_all rfl

open private tensorsAt from VeriTile.TileLang.Exec.Cta in
theorem scalar_prepare (opt : Bool) (M : Nat) (hM : 0 < M ∧ M ≤ 2^31) :
    Exec.prepare (boundScalar opt M) 0 = .ok ⟨[M], [`b], scalarTensors M, [], scalarCode opt⟩ := by
  unfold Exec.prepare
  rw [scalar_accepted]
  have hctx : (boundScalar opt M).kernelContext =
      .ok ⟨[.integer M], [`b], [.integer 1, .integer 1, .integer 1]⟩ := by
    cases opt <;> with_unfolding_all rfl
  have hal : (boundScalar opt M).allocations = .ok [] := by cases opt <;> with_unfolding_all rfl
  rw [hctx, hal]
  have h1 : decide (0 < M) = Bool.true := decide_eq_true hM.1
  have h2 : decide (M ≤ 2^31) = Bool.true := decide_eq_true hM.2
  have h3 : 0 < M ∧ M ≤ 2147483648 := ⟨hM.1, by simpa using hM.2⟩
  have n1 : (`Branch == `Res) = Bool.false := rfl
  have n2 : (`Post == `Res) = Bool.false := rfl
  have n3 : (`Post == `Branch) = Bool.false := rfl
  have n4 : (`Tau == `Res) = Bool.false := rfl
  have n5 : (`Tau == `Branch) = Bool.false := rfl
  have n6 : (`Tau == `Post) = Bool.false := rfl
  have n7 : (`Consts == `Res) = Bool.false := rfl
  have n8 : (`Consts == `Branch) = Bool.false := rfl
  have n9 : (`Consts == `Post) = Bool.false := rfl
  have n10 : (`Consts == `Tau) = Bool.false := rfl
  have hcb : ∀ b : Bool, Scale.checkArmBindings [`Res, `Branch, `Post, `Tau, `Consts, `Out, `b] (scalarCode b) = .ok () := by
    intro b; cases b <;> exact Scale.checkArmBindings_of_noBranchPlainBinds _ rfl
  cases opt <;> simp (config := {decide := Bool.true}) [boundScalar, h1, h2, h3, tensorsAt,
    n1, n2, n3, n4, n5, n6, n7, n8, n9, n10, Exec.region, hcb,
    Expr.denseAxes, Params.preludeOf, Params.readPrelude, scalarTensors, addr, List.lookup,
    List.mapM, List.mapM.loop, bind, pure, Except.bind, Except.pure]

/-- The frame in which the scalar launch body starts. -/
def scalarFrame (R : RoundingModel) (M b : Nat) (s : DistState) : Expr.Frame :=
  ⟨s, (`b, .integer b) :: scalarTensors M, [`Res, `Branch, `Post, `Tau, `Consts, `Out, `b],
    some (.real R)⟩

private theorem scalar_body (opt : Bool) (R : RoundingModel) (M b : Nat) (s : DistState)
    (c₀ r x p τ : ℝ) (hb : b < M) (hM : M ≤ 2^31)
    (hres : s.cell (addr `Res b) = .of .fp32 (some r))
    (hbr : s.cell (addr `Branch b) = .of .fp32 (some x))
    (hpost : s.cell (addr `Post 0) = .of .fp32 (some p))
    (htau : s.cell (addr `Tau 0) = .of .fp32 (some τ))
    (hc₀ : s.cell (addr `Consts 0) = .of .fp32 (some c₀)) :
    ∃ after, Exec.execStmts (ctxOf R b) (scalarFrame R M b s) (scalarCode opt) = .ok after ∧
      after.memory = s.putCell (addr `Out b)
        (.of .fp32 (some (R.round .fp32 (scalarValue opt c₀ r x p τ)))) := by
  let f0 := scalarFrame R M b s
  have hb' : b < 2^31 := by omega
  have hbv : Expr.eval f0 (.ident `b) = .ok (.integer (⟨b, hb⟩ : Fin M).val) := eval_ident _ _ _ rfl
  have hz : Expr.eval f0 (.integer 0) = .ok (.integer (⟨0, by decide⟩ : Fin 1).val) :=
    eval_int f0 0 (by decide)
  have hz2 : Expr.eval f0 (.integer 0) = .ok (.integer (⟨0, by decide⟩ : Fin 2).val) :=
    eval_int f0 0 (by decide)
  have hP := eval_load1 f0 R rfl `Post (addr `Post) 1 _ ⟨0, by decide⟩ p rfl hz
    (by simpa [f0, scalarFrame, addr] using hpost)
  have hT := eval_load1 f0 R rfl `Tau (addr `Tau) 1 _ ⟨0, by decide⟩ τ rfl hz
    (by simpa [f0, scalarFrame, addr] using htau)
  have hC := eval_load1 f0 R rfl `Consts (addr `Consts) 2 _ ⟨0, by decide⟩ c₀ rfl hz2
    (by simpa [f0, scalarFrame, addr] using hc₀)
  have hB := eval_load1 f0 R rfl `Branch (addr `Branch) M _ ⟨b, hb⟩ x rfl hbv
    (by simpa [f0, scalarFrame, addr] using hbr)
  have hdiv := eval_fp32_div f0 R rfl _ _ _ _ hP hT
  have hmul := eval_fp32_mul f0 R rfl _ _ _ _ hdiv hC
  have hexp := eval_fp32_exp2 f0 R rfl _ _ hmul
  have hmix := eval_fp32_mul f0 R rfl _ _ _ _ hexp hB
  have h1 := step_assign_var_fresh f0 `mix _ _
    (by simp (config := {decide := Bool.true}) [f0, scalarFrame]) rfl hmix (fun r h => by cases h)
  simp only at h1
  let E := Real.exp (p / τ * c₀ * Real.log 2) * x
  let f1 : Expr.Frame := { f0 with names := (`mix, .float .fp32 (some E)) :: f0.names }
  have hbv1 : Expr.eval f1 (.ident `b) = .ok (.integer (⟨b, hb⟩ : Fin M).val) := eval_ident _ _ _ rfl
  have hR := eval_load1 f1 R rfl `Res (addr `Res) M _ ⟨b, hb⟩ r rfl hbv1
    (by simpa [f1, f0, scalarFrame, addr] using hres)
  have hm : Expr.eval f1 (.ident `mix) = .ok (.float .fp32 (some E)) := eval_ident _ _ _ rfl
  have hsum : Expr.eval f1 (plus opt (loadAt `Res [.ident `b]) (.ident `mix)) =
      .ok (.float .fp32 (some (scalarValue opt c₀ r x p τ))) := by
    cases opt
    · exact eval_fp32_add f1 R rfl _ _ _ _ hR hm
    · exact eval_fp32_add f1 R rfl _ _ _ _ hm hR
  have h2 := step_put1 f1 R rfl `Out (addr `Out) M _ _ ⟨b, hb⟩ _ _ rfl hbv1 hsum
  have hrun : Exec.execStmts (ctxOf R b) f0 (scalarCode opt) =
      Expr.step f1 (put `Out [.ident `b] (plus opt (loadAt `Res [.ident `b]) (.ident `mix))) := by
    rw [Exec.execStmts_fold]
    simp only [scalarCode, List.foldlM_cons, List.foldlM_nil]
    rw [execStmt_assign_var _ _ _ _ (fun _ _ h => by cases h)]
    erw [h1]
    simp only [bind, Except.bind]
    erw [execStmt_assign_index, h2]
    rfl
  rw [h2] at hrun
  refine ⟨_, hrun, ?_⟩
  simp [f1, f0, scalarFrame, addr, storeCell_global]

open private runCta from VeriTile.TileLang.Exec.Cta in
/-- CTA `b` of the scalar kernel on the shared executor. Its output cell holds the
stored value of `scalarValue`, and no other cell changes. -/
theorem tilelang_scalar (opt : Bool) (R : RoundingModel) (M b : Nat) (c₀ r x p τ : ℝ)
    (s : DistState) (hv : b < M ∧ M ≤ 2^31) (hr : 0 < s.numRanks)
    (hres : s.cell (addr `Res b) = .of .fp32 (some r))
    (hbr : s.cell (addr `Branch b) = .of .fp32 (some x))
    (hpost : s.cell (addr `Post 0) = .of .fp32 (some p))
    (htau : s.cell (addr `Tau 0) = .of .fp32 (some τ))
    (hc₀ : s.cell (addr `Consts 0) = .of .fp32 (some c₀)) :
    ∃ t, (boundScalar opt M).execCta R Ops.supportConservative ⟨0, [b]⟩ s = .ok t ∧
      t.cell (addr `Out b) = .of .fp32 (some (R.round .fp32 (scalarValue opt c₀ r x p τ))) ∧
      ∀ a, a ≠ addr `Out b → t.cell a = s.cell a := by
  obtain ⟨hb, hM⟩ := hv
  obtain ⟨after, hrun, hmem⟩ := scalar_body opt R M b s c₀ r x p τ hb hM hres hbr hpost htau hc₀
  refine ⟨after.memory, ?_, by rw [hmem]; exact putCell_cell_eq _ _ _,
    fun a ha => by rw [hmem]; exact putCell_cell_ne _ _ _ _ ha⟩
  have hmode : (boundScalar opt M).mode = .tileLang := by cases opt <;> rfl
  unfold Program.execCta
  rw [scalar_prepare opt M ⟨by omega, hM⟩, hmode]
  simp [runCta, hr, hb, bind, pure, Except.bind, Except.pure]
  erw [hrun]

/-- Under exact reals and log2(e) in `Consts[0]`, the TileLang cell equals the Triton
output of the original or the optimized kernel. -/
theorem scalar_cross_frontend (opt : Bool) (M : Nat) (tau : ℝ) (s : BlockState) (d : DistState)
    (hv : s.pid < M ∧ M ≤ 2^31) (hr : 0 < d.numRanks)
    (hres : d.cell (addr `Res s.pid) = .of .fp32 (some (s.readMem "res_mix" s.pid)))
    (hbr : d.cell (addr `Branch s.pid) = .of .fp32 (some (s.readMem "branch_out" s.pid)))
    (hpost : d.cell (addr `Post 0) = .of .fp32 (some (s.readMem "h_post" 0)))
    (htau : d.cell (addr `Tau 0) = .of .fp32 (some tau))
    (hc₀ : d.cell (addr `Consts 0) = .of .fp32 (some (1 / Real.log 2))) :
    ∃ t u, exec (if opt then (Kernels.optimizedKernel tau).toAlgKernel
      else (Kernels.mhcDepthConnectionKernel "res_mix" "branch_out" "h_post" "out" 1 1 1 0 tau).toAlgKernel)
      s = some t ∧
      (boundScalar opt M).execCta .triv Ops.supportConservative ⟨0, [s.pid]⟩ d = .ok u ∧
      u.cell (addr `Out s.pid) = .of .fp32 (some (t.readMem "out" s.pid)) := by
  obtain ⟨t, ht, hval, _⟩ := mhcDepth_region_run tau s
    (fun j => s.readMem "res_mix" (s.pid + j.val))
    (fun j => s.readMem "branch_out" (s.pid + j.val))
    (fun j => s.readMem "h_post" (0 + j.val)) (fun _ => rfl) (fun _ => rfl) (fun _ => rfl)
  obtain ⟨u, hu, hout, _⟩ := tilelang_scalar opt .triv M s.pid _ _ _ _ _ d hv hr hres hbr hpost htau hc₀
  refine ⟨t, u, ?_, hu, ?_⟩
  · cases opt
    · exact ht
    · exact (optimized_exec tau s).trans ht
  · have h := hval 0
    simp only [Fin.val_zero, Nat.add_zero, zero_add] at h
    have he : Real.exp (s.readMem "h_post" 0 / tau * (1 / Real.log 2) * Real.log 2) =
        Real.exp (s.readMem "h_post" 0 / tau) := exp_eq _
    rw [hout, h, RoundingModel.triv_round]
    cases opt
    · simp only [scalarValue, he, id, Bool.false_eq_true, ↓reduceIte]
    · simp only [scalarValue, he, id, ↓reduceIte]; rw [add_comm]

/-- The GPU control: zero in place of log2(e) gives the weight one. -/
theorem scalar_wrong_base (opt : Bool) (R : RoundingModel) (M b : Nat) (r x p τ : ℝ)
    (s : DistState) (hv : b < M ∧ M ≤ 2^31) (hr : 0 < s.numRanks)
    (hres : s.cell (addr `Res b) = .of .fp32 (some r))
    (hbr : s.cell (addr `Branch b) = .of .fp32 (some x))
    (hpost : s.cell (addr `Post 0) = .of .fp32 (some p))
    (htau : s.cell (addr `Tau 0) = .of .fp32 (some τ))
    (hc₀ : s.cell (addr `Consts 0) = .of .fp32 (some 0)) :
    ∃ t, (boundScalar opt M).execCta R Ops.supportConservative ⟨0, [b]⟩ s = .ok t ∧
      t.cell (addr `Out b) = .of .fp32 (some (R.round .fp32 (if opt then x + r else r + x))) := by
  obtain ⟨t, ht, hout, _⟩ := tilelang_scalar opt R M b 0 r x p τ s hv hr hres hbr hpost htau hc₀
  exact ⟨t, ht, by rw [hout]; cases opt <;> simp [scalarValue]⟩

/-! ## Matrix endpoint on the shared executor -/

/-- `T.serial(n)` for a specialized extent. -/
def loopN (idx : Lean.Name) (n : Nat) (body : List Statement) : Statement :=
  .loop [idx] `T.serial [.pos (.integer n)] body

def allocN (buf : Lean.Name) (dims : List Nat) : Statement :=
  alloc buf (dims.map Value.integer)

/-- The specialized log-domain normalization of `Pattern.normalize` for `Post`. -/
def normN (N S iters : Nat) : List Statement :=
  let i := Value.ident `i
  let j := Value.ident `j
  let zero := Value.decimal "0.0"
  let a := loadAt `PAcc [.integer 0]
  let x := loadAt `PZ [i, j]
  let left := loadAt `PU [i]
  let right := loadAt `PV [j]
  let addExp := fun t => put `PAcc [.integer 0] (.binary .add a (exponential (.binary .add x t)))
  let negLog := Value.binary .sub zero
    (.binary .mul (.call `T.log2 [.pos a]) (loadAt `Consts [.integer 1]))
  [allocN `PZ [N, S], allocN `PU [N], allocN `PV [S], allocN `PAcc [1],
   loopN `i N [put `PU [i] zero, loopN `j S [put `PZ [i, j] (scaled Bool.false (loadAt `Post [i, j]))]],
   loopN `j S [put `PV [j] zero],
   loopN `step iters [
     loopN `i N [put `PAcc [.integer 0] zero, loopN `j S [addExp right], put `PU [i] negLog],
     loopN `j S [put `PAcc [.integer 0] zero, loopN `i N [addExp left], put `PV [j] negLog]],
   loopN `i N [loopN `j S [put `PZ [i, j] (exponential (.binary .add (.binary .add x left) right))]]]

def matrixCode (opt : Bool) (N S D iters : Nat) : List Statement :=
  let b := Value.ident `b
  let i := Value.ident `i
  let j := Value.ident `j
  let d := Value.ident `d
  normN N S iters ++
    [allocN `Mix [1], loopN `j S [loopN `d D
      [put `Mix [.integer 0] (.decimal "0.0"),
       loopN `i N [put `Mix [.integer 0] (.binary .add mix (.binary .mul (loadAt `PZ [i, j]) (loadAt `Branch [b, i, d])))],
       put `Out [b, j, d] (if opt then .binary .add mix (loadAt `Res [b, j, d]) else .binary .add (loadAt `Res [b, j, d]) mix)]]]

def boundMatrix (opt : Bool) (M S N D iters : Nat) : Program :=
  let f32 := Value.ident `T.float32
  let sh := fun (xs : List Nat) => Value.list (xs.map Value.integer)
  { matrixKernel with definition := .direct {
    name := if opt then `matrixOptimized else `matrixKernel
    params := [.required `Res, .required `Branch, .required `Post, .required `Tau, .required `Consts]
    body := [
      .annotate `Res (sh [M, S, D]) f32, .annotate `Branch (sh [M, N, D]) f32,
      .annotate `Post (sh [N, S]) f32, .annotate `Tau (sh [1]) f32,
      .annotate `Consts (sh [2]) f32,
      .assign (.variable `Out) (.call `T.empty [.pos (sh [M, S, D]), .pos f32]),
      .kernel [.pos (.integer M), .keyword `threads (.integer 1)] [`b] (matrixCode opt N S D iters),
      .ret (.ident `Out)] } }

theorem matrix_specialization (opt : Bool) (M S N D iters : Nat) :
    (src Bool.true opt).bind [(`M, .integer M), (`S, .integer S), (`N, .integer N), (`D, .integer D),
      (`Iters, .integer iters)] = .ok (boundMatrix opt M S N D iters) := by
  cases opt <;> rfl

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK placeOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty optionsOK parametersOK callAllowed Context Context.prelude
  from VeriTile.TileLang.DSL.Accepted in
open private checkProcedure hasCopy from VeriTile.TileLang.DSL.Transfer in
theorem matrix_accepted (opt : Bool) (M S N D iters : Nat) :
    (boundMatrix opt M S N D iters).accepted = Bool.true := by
  have hnc : (boundMatrix opt M S N D iters).noncoherentLoadsAccepted = Bool.true :=
    noncoherentLoadsAccepted_tileLang _ (by cases opt <;> rfl)
  have htma : (boundMatrix opt M S N D iters).tmaSourcesAccepted = Bool.true := by
    cases opt <;> simp [Program.tmaSourcesAccepted, boundMatrix, matrixCode, normN, loopN, allocN,
      alloc, put, loadAt, exponential, scaled, mix, checkProcedure, hasCopy]
  have hF : sourceValueName `T.float32 = Bool.true := by decide
  have n0 : sourceIdentifier `Res = Bool.true := by decide
  have n1 : sourceIdentifier `Branch = Bool.true := by decide
  have n2 : sourceIdentifier `Post = Bool.true := by decide
  have n3 : sourceIdentifier `Tau = Bool.true := by decide
  have n4 : sourceIdentifier `Consts = Bool.true := by decide
  have n5 : sourceIdentifier `Out = Bool.true := by decide
  have n6 : sourceIdentifier `PZ = Bool.true := by decide
  have n7 : sourceIdentifier `PU = Bool.true := by decide
  have n8 : sourceIdentifier `PV = Bool.true := by decide
  have n9 : sourceIdentifier `PAcc = Bool.true := by decide
  have n10 : sourceIdentifier `Mix = Bool.true := by decide
  have hE : callAllowed .tileLang Context.prelude [] `T.empty
      [.pos (.list [.integer M, .integer S, .integer D]), .pos (.ident `T.float32)] = Bool.true := by
    with_unfolding_all rfl
  cases opt <;>
  refine accepted_of_direct _ _ _ _ rfl htma hnc rfl rfl rfl (by decide) (by decide) ?_ <;>
  simp only [directOK, launchOK, statementOK, topAllocationOK, staticOK, valueOK, argOK, indexOK,
    placeOK, callsEmpty, argCallsEmpty, indexCallsEmpty, stmtCallsEmpty, assignedNames,
    matrixCode, normN, loopN, allocN, alloc, put, loadAt, exponential, scaled, mix, Pattern.tau,
    ↓reduceIte, Bool.false_eq_true,
    List.attach, List.attachWith, List.pmap, List.all, List.any, List.takeWhile, List.drop,
    List.length, List.filterMap, List.flatMap, List.map, List.mapM, List.mapM.loop, List.reverse,
    List.reverseAux, List.append, List.cons_append, List.nil_append, Id.run, pure, bind, Option.bind,
    Bool.and_true, Bool.true_and, Bool.or_false, Bool.false_or, Bool.not_false, hF, hE,
    n0, n1, n2, n3, n4, n5, n6, n7, n8, n9, n10]
  all_goals with_unfolding_all rfl

/-- The six tensors in parameter and creation order. -/
def matrixTensors (M S N D : Nat) : List (Lean.Name × Expr.Scalar) :=
  [(`Res, .region ⟨addr `Res, [⟨M, S * D⟩, ⟨S, D⟩, ⟨D, 1⟩], .fp32, Bool.false⟩),
   (`Branch, .region ⟨addr `Branch, [⟨M, N * D⟩, ⟨N, D⟩, ⟨D, 1⟩], .fp32, Bool.false⟩),
   (`Post, .region ⟨addr `Post, [⟨N, S⟩, ⟨S, 1⟩], .fp32, Bool.false⟩),
   (`Tau, .region ⟨addr `Tau, [⟨1, 1⟩], .fp32, Bool.false⟩),
   (`Consts, .region ⟨addr `Consts, [⟨2, 1⟩], .fp32, Bool.false⟩),
   (`Out, .region ⟨addr `Out, [⟨M, S * D⟩, ⟨S, D⟩, ⟨D, 1⟩], .fp32, Bool.false⟩)]

/-- The five local allocations in source order. -/
def matrixAllocs (N S : Nat) : List Allocation :=
  let f32 := Value.ident `T.float32
  let sh := fun (xs : List Nat) => Value.list (xs.map Value.integer)
  [⟨`PZ, .local (sh [N, S]) f32⟩, ⟨`PU, .local (sh [N]) f32⟩, ⟨`PV, .local (sh [S]) f32⟩,
   ⟨`PAcc, .local (sh [1]) f32⟩, ⟨`Mix, .local (sh [1]) f32⟩]

theorem matrix_allocations (opt : Bool) (M S N D iters : Nat) :
    (boundMatrix opt M S N D iters).allocations = .ok (matrixAllocs N S) := by
  cases opt <;> with_unfolding_all rfl

open private tensorsAt from VeriTile.TileLang.Exec.Cta in
theorem matrix_prepare (opt : Bool) (M S N D iters : Nat) (hM : 0 < M ∧ M ≤ 2^31) :
    Exec.prepare (boundMatrix opt M S N D iters) 0 =
      .ok ⟨[M], [`b], matrixTensors M S N D, matrixAllocs N S, matrixCode opt N S D iters⟩ := by
  unfold Exec.prepare
  rw [matrix_accepted]
  have hctx : (boundMatrix opt M S N D iters).kernelContext =
      .ok ⟨[.integer M], [`b], [.integer 1, .integer 1, .integer 1]⟩ := by
    cases opt <;> with_unfolding_all rfl
  rw [hctx, matrix_allocations]
  have h3 : 0 < M ∧ M ≤ 2147483648 := ⟨hM.1, by simpa using hM.2⟩
  have n1 : (`Branch == `Res) = Bool.false := rfl
  have n2 : (`Post == `Res) = Bool.false := rfl
  have n3 : (`Post == `Branch) = Bool.false := rfl
  have n4 : (`Tau == `Res) = Bool.false := rfl
  have n5 : (`Tau == `Branch) = Bool.false := rfl
  have n6 : (`Tau == `Post) = Bool.false := rfl
  have n7 : (`Consts == `Res) = Bool.false := rfl
  have n8 : (`Consts == `Branch) = Bool.false := rfl
  have n9 : (`Consts == `Post) = Bool.false := rfl
  have n10 : (`Consts == `Tau) = Bool.false := rfl
  have hcb : ∀ (b : Bool) (outer : List Lean.Name),
      Scale.checkArmBindings outer (matrixCode b N S D iters) = .ok () := by
    intro b outer; cases b <;> exact Scale.checkArmBindings_of_noBranchPlainBinds outer rfl
  cases opt <;> simp (config := {decide := Bool.true}) [boundMatrix, h3, tensorsAt,
    n1, n2, n3, n4, n5, n6, n7, n8, n9, n10, Exec.region,
    Expr.denseAxes, Params.preludeOf, Params.readPrelude, matrixTensors, addr, List.lookup,
    List.mapM, List.mapM.loop, hcb, bind, pure, Except.bind, Except.pure]

section MoreSteps
open private lookupView read assign binary floatBinary unary negate floats from VeriTile.TileLang.DSL.Expr

theorem select_3d (base : Addr) (l m n : Nat) (a : Fin l) (r : Fin m) (j : Fin n) :
    Expr.Region.select { base := base, axes := [⟨l, m * n⟩, ⟨m, n⟩, ⟨n, 1⟩], dtype := .fp32 }
      [.point (a.val : Int), .point (r.val : Int), .point (j.val : Int)] =
      .ok { base := { base with offset := base.offset + a.val * (m * n) + r.val * n + j.val },
            axes := [], dtype := .fp32 } := by
  have ha0 : decide ((0 : Int) ≤ (a.val : Int)) = Bool.true := decide_eq_true (Int.natCast_nonneg a.val)
  have hal : decide ((a.val : Int) < (l : Int)) = Bool.true := decide_eq_true (Int.ofNat_lt.mpr a.isLt)
  have hr0 : decide ((0 : Int) ≤ (r.val : Int)) = Bool.true := decide_eq_true (Int.natCast_nonneg r.val)
  have hrm : decide ((r.val : Int) < (m : Int)) = Bool.true := decide_eq_true (Int.ofNat_lt.mpr r.isLt)
  have hj0 : decide ((0 : Int) ≤ (j.val : Int)) = Bool.true := decide_eq_true (Int.natCast_nonneg j.val)
  have hjn : decide ((j.val : Int) < (n : Int)) = Bool.true := decide_eq_true (Int.ofNat_lt.mpr j.isLt)
  unfold Expr.Region.select
  simp only [List.length, List.zip, List.zipWith, List.forIn_cons, List.forIn_nil,
    ha0, hal, hr0, hrm, hj0, hjn, Bool.and_self, Int.toNat_natCast, Nat.mul_one, beq_self_eq_true,
    ↓reduceIte, bind, pure, Except.bind, Except.pure]

theorem eval_real_sub_fp32 (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) (x y : Value) (a b : ℝ)
    (hx : Expr.eval f x = .ok (.float .real (some a)))
    (hy : Expr.eval f y = .ok (.float .fp32 (some b))) :
    Expr.eval f (.binary .sub x y) = .ok (.float .fp32 (some (a - b))) := by
  rw [Expr.eval, hx, hy, hfl]; · with_unfolding_all rfl
  all_goals intro h; cases h

theorem eval_fp32_log2 (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) (x : Value) (a : ℝ)
    (hx : Expr.eval f x = .ok (.float .fp32 (some a))) :
    Expr.eval f (.call `T.log2 [.pos x]) = .ok (.float .fp32 (some (Real.log a / Real.log 2))) := by
  rw [Expr.eval, hx]
  simp only [bind, Except.bind, unary, floats, hfl]
  with_unfolding_all rfl

theorem eval_dec_0_0 (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R)) :
    Expr.eval f (.decimal "0.0") = .ok (.float .real (some 0)) := by
  rw [Expr.eval]; simp only [floats, hfl, bind, pure, Except.bind, Except.pure]
  change Except.ok (Expr.Scalar.float .real (some (OfScientific.ofScientific 0 Bool.true 1 : ℝ))) = _
  norm_num

theorem storeCell_local (R : RoundingModel) (c : Cta) (t : Nat) (d : FloatDType)
    (hd : d = .fp32 ∨ d = .real) (v : ℝ) :
    Expr.storeCell R (.local c t) .fp32 d (some v) = .of .fp32 (some v) := by
  rcases hd with rfl | rfl <;> rfl

end MoreSteps

theorem eval_load2 (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R))
    (buf : Lean.Name) (base : Addr) (m n : Nat) (i₁ i₂ : Value) (r : Fin m) (j : Fin n) (v : ℝ)
    (hbuf : f.names.lookup buf = some (.region ⟨base, [⟨m, n⟩, ⟨n, 1⟩], .fp32, Bool.false⟩))
    (h₁ : Expr.eval f i₁ = .ok (.integer r.val)) (h₂ : Expr.eval f i₂ = .ok (.integer j.val))
    (hc : f.memory.cell { base with offset := base.offset + r.val * n + j.val } = .of .fp32 (some v)) :
    Expr.eval f (loadAt buf [i₁, i₂]) = .ok (.float .fp32 (some v)) :=
  eval_index_fp32 f R hfl buf _ _ _ _ v hbuf
    (subscripts_cons f _ _ _ _ h₁ (subscripts_cons f _ _ _ _ h₂ (subscripts_nil f)))
    (select_2d base m n r j) hc

theorem eval_load3 (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R))
    (buf : Lean.Name) (base : Addr) (l m n : Nat) (i₁ i₂ i₃ : Value) (a : Fin l) (r : Fin m) (j : Fin n)
    (v : ℝ)
    (hbuf : f.names.lookup buf =
      some (.region ⟨base, [⟨l, m * n⟩, ⟨m, n⟩, ⟨n, 1⟩], .fp32, Bool.false⟩))
    (h₁ : Expr.eval f i₁ = .ok (.integer a.val)) (h₂ : Expr.eval f i₂ = .ok (.integer r.val))
    (h₃ : Expr.eval f i₃ = .ok (.integer j.val))
    (hc : f.memory.cell { base with offset := base.offset + a.val * (m * n) + r.val * n + j.val } =
      .of .fp32 (some v)) :
    Expr.eval f (loadAt buf [i₁, i₂, i₃]) = .ok (.float .fp32 (some v)) :=
  eval_index_fp32 f R hfl buf _ _ _ _ v hbuf
    (subscripts_cons f _ _ _ _ h₁ (subscripts_cons f _ _ _ _ h₂
      (subscripts_cons f _ _ _ _ h₃ (subscripts_nil f))))
    (select_3d base l m n a r j) hc

theorem step_put3 (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R))
    (buf : Lean.Name) (base : Addr) (l m n : Nat) (i₁ i₂ i₃ rhs : Value) (a : Fin l) (r : Fin m)
    (j : Fin n) (d : FloatDType) (v : ℝ)
    (hbuf : f.names.lookup buf =
      some (.region ⟨base, [⟨l, m * n⟩, ⟨m, n⟩, ⟨n, 1⟩], .fp32, Bool.false⟩))
    (h₁ : Expr.eval f i₁ = .ok (.integer a.val)) (h₂ : Expr.eval f i₂ = .ok (.integer r.val))
    (h₃ : Expr.eval f i₃ = .ok (.integer j.val))
    (hrhs : Expr.eval f rhs = .ok (.float d (some v))) :
    Expr.step f (put buf [i₁, i₂, i₃] rhs) = .ok { f with memory := (f.memory.putCell
      (Addr.mk base.space base.region (base.offset + a.val * (m * n) + r.val * n + j.val))
      (Expr.storeCell R base.space .fp32 d (some v))) } :=
  step_store_fp32 f R hfl buf _ _ _ _ rhs d v hbuf
    (subscripts_cons f _ _ _ _ h₁ (subscripts_cons f _ _ _ _ h₂
      (subscripts_cons f _ _ _ _ h₃ (subscripts_nil f))))
    (select_3d base l m n a r j) hrhs

/-! ## Loops and sequencing on the executor -/

theorem execStmts_append (ctx : Exec.Context) (f : Expr.Frame) (xs ys : List Statement) :
    Exec.execStmts ctx f (xs ++ ys) = (do Exec.execStmts ctx (← Exec.execStmts ctx f xs) ys) := by
  simp only [Exec.execStmts_fold, List.foldlM_append]

theorem execStmts_ok_cons (ctx : Exec.Context) (f g : Expr.Frame) (x : Statement) (xs : List Statement)
    (h : Exec.execStmt ctx f x = .ok g) :
    Exec.execStmts ctx f (x :: xs) = Exec.execStmts ctx g xs := by
  rw [Exec.execStmts_cons, h]; rfl

theorem execStmts_ok_append (ctx : Exec.Context) (f g : Expr.Frame) (xs ys : List Statement)
    (h : Exec.execStmts ctx f xs = .ok g) :
    Exec.execStmts ctx f (xs ++ ys) = Exec.execStmts ctx g ys := by
  rw [execStmts_append, h]; rfl

private theorem loopForm_loopN (idx : Lean.Name) (n : Nat) (code : List Statement) :
    (loopN idx n code).loopForm = .ok ⟨.serial, [⟨idx, .integer 0, .integer n, .integer 1⟩], code⟩ := by
  with_unfolding_all rfl

/-- The frame of one loop iteration. -/
def bindIdx (f : Expr.Frame) (idx : Lean.Name) (k : Nat) : Expr.Frame :=
  { f with names := (idx, .integer k) :: f.names, fixed := idx :: f.fixed }

open private runSerial intBound from VeriTile.TileLang.Exec.Stmt in
/-- A serial loop preserves an invariant of its memory when each iteration does. Only
memory leaves an iteration. -/
theorem loop_inv (ctx : Exec.Context) (f : Expr.Frame) (idx : Lean.Name) (n : Nat)
    (code : List Statement) (P : Nat → DistState → Prop) (hn : n < 2^31) (hfix : idx ∉ f.fixed)
    (h0 : P 0 f.memory)
    (hstep : ∀ k σ, k < n → P k σ → ∃ g, Exec.execStmts ctx
      (bindIdx { f with memory := σ } idx k) code = .ok g ∧ P (k + 1) g.memory) :
    ∃ σ, Exec.execStmt ctx f (loopN idx n code) = .ok { f with memory := σ } ∧ P n σ := by
  have hn' : n < 2147483648 := by simpa using hn
  have hrun : Exec.execStmt ctx f (loopN idx n code) =
      (List.range n).foldlM (fun acc (k : Nat) =>
        Exec.iteration (Exec.execStmts ctx · code) acc [(idx, .integer k)]) f := by
    unfold loopN
    rw [Exec.execStmt_loopForm]
    erw [loopForm_loopN]
    simp [Exec.runLoop, runSerial, intBound, Expr.eval, hfix, hn', bind, pure, Except.bind, Except.pure]
  rw [hrun]
  have key : ∀ m, m ≤ n → ∃ σ, (List.range m).foldlM (fun acc (k : Nat) =>
      Exec.iteration (Exec.execStmts ctx · code) acc [(idx, .integer k)]) f = .ok { f with memory := σ } ∧
      P m σ := by
    intro m
    induction m with
    | zero => intro _; exact ⟨f.memory, rfl, h0⟩
    | succ m ih =>
      intro hm
      obtain ⟨σ, hr, hp⟩ := ih (by omega)
      obtain ⟨g, hg, hpg⟩ := hstep m σ (by omega) hp
      refine ⟨g.memory, ?_, hpg⟩
      rw [List.range_succ, List.foldlM_append, hr]
      simp only [List.foldlM_cons, List.foldlM_nil, bind, Except.bind]
      unfold Exec.iteration
      simp only [List.map, List.cons_append, List.nil_append]
      erw [hg]
      rfl
  exact key n le_rfl

/-! ## Local buffers -/

/-- Local address of allocation `n` at element `o` for thread 0 of CTA `b` on rank 0. -/
def laddr (b : Nat) (n : Lean.Name) (o : Nat := 0) : Addr := ⟨.local ⟨0, [b]⟩ 0, ⟨n.toString⟩, o⟩

/-- The executor context of CTA `b` with local allocations `allocs`. -/
abbrev ctxL (R : RoundingModel) (b : Nat) (allocs : List Allocation) : Exec.Context :=
  ⟨.tileLang, R, Ops.supportConservative, allocs, ⟨0, [b]⟩, fun n => n.toString, []⟩

/-- The executor context of CTA `b`. -/
abbrev ctxM (R : RoundingModel) (b N S : Nat) : Exec.Context := ctxL R b (matrixAllocs N S)

theorem mapM_ints (dims : List Nat) (g : Value → Except String Nat)
    (hg : ∀ n, g (.integer n) = .ok n) : (dims.map Value.integer).mapM g = .ok dims := by
  induction dims with
  | nil => rfl
  | cons d ds ih => simp [List.mapM_cons, hg, ih, pure, Except.pure, bind, Except.bind]

theorem alloc_step (R : RoundingModel) (b : Nat) (allocs : List Allocation) (f : Expr.Frame) (n : Lean.Name)
    (dims : List Nat) (axes : List Expr.Axis)
    (hfind : allocs.find? (·.name == n) =
      some ⟨n, .local (.list (dims.map Value.integer)) (.ident `T.float32)⟩)
    (hax : Expr.denseAxes dims = axes) :
    Exec.execStmt (ctxL R b allocs) f (allocN n dims) =
      .ok { f with names := (n, .region ⟨laddr b n, axes, .fp32, Bool.false⟩) :: f.names,
                   fixed := n :: f.fixed } := by
  unfold allocN alloc
  rw [Exec.execStmt_assign]
  simp only [hfind, Exec.allocate, Exec.region, bind, pure, Except.bind, Except.pure]
  rw [mapM_ints _ _ (fun _ => rfl)]
  simp [laddr, Allocation.addr, AllocForm.space, hax]

theorem putL_glob (σ : DistState) (b : Nat) (n : Lean.Name) (o : Nat) (c : MemCell) (a : Addr)
    (ha : a.space = .global 0) : (σ.putCell (laddr b n o) c).cell a = σ.cell a :=
  putCell_cell_ne _ _ _ _ (fun h => by rw [h] at ha; cases ha)

theorem putL_region (σ : DistState) (b : Nat) (n m : Lean.Name) (o o' : Nat) (c : MemCell)
    (h : m.toString ≠ n.toString) : (σ.putCell (laddr b n o) c).cell (laddr b m o') = σ.cell (laddr b m o') :=
  putCell_cell_ne _ _ _ _ (fun heq => h (congrArg (fun x => x.region.name) heq))

theorem putL_offset (σ : DistState) (b : Nat) (n : Lean.Name) (o o' : Nat) (c : MemCell)
    (h : o' ≠ o) : (σ.putCell (laddr b n o) c).cell (laddr b n o') = σ.cell (laddr b n o') :=
  putCell_cell_ne _ _ _ _ (fun heq => h (congrArg Addr.offset heq))

/-! ## Point reads and stores at global and local addresses -/

theorem evalG1 (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R))
    (buf : Lean.Name) (n : Nat) (idx : Value) (j : Nat) (hj : j < n) (v : ℝ)
    (hbuf : f.names.lookup buf = some (.region ⟨addr buf, [⟨n, 1⟩], .fp32, Bool.false⟩))
    (hidx : Expr.eval f idx = .ok (.integer j))
    (hc : f.memory.cell (addr buf j) = .of .fp32 (some v)) :
    Expr.eval f (loadAt buf [idx]) = .ok (.float .fp32 (some v)) :=
  eval_load1 f R hfl buf _ n idx ⟨j, hj⟩ v hbuf hidx (by simpa [addr] using hc)

theorem evalG2 (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R))
    (buf : Lean.Name) (m n : Nat) (i₁ i₂ : Value) (r j : Nat) (hr : r < m) (hj : j < n) (v : ℝ)
    (hbuf : f.names.lookup buf = some (.region ⟨addr buf, [⟨m, n⟩, ⟨n, 1⟩], .fp32, Bool.false⟩))
    (h₁ : Expr.eval f i₁ = .ok (.integer r)) (h₂ : Expr.eval f i₂ = .ok (.integer j))
    (hc : f.memory.cell (addr buf (r * n + j)) = .of .fp32 (some v)) :
    Expr.eval f (loadAt buf [i₁, i₂]) = .ok (.float .fp32 (some v)) :=
  eval_load2 f R hfl buf _ m n i₁ i₂ ⟨r, hr⟩ ⟨j, hj⟩ v hbuf h₁ h₂ (by simpa [addr] using hc)

theorem evalG3 (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R))
    (buf : Lean.Name) (l m n : Nat) (i₁ i₂ i₃ : Value) (a r j : Nat) (ha : a < l) (hr : r < m)
    (hj : j < n) (v : ℝ)
    (hbuf : f.names.lookup buf =
      some (.region ⟨addr buf, [⟨l, m * n⟩, ⟨m, n⟩, ⟨n, 1⟩], .fp32, Bool.false⟩))
    (h₁ : Expr.eval f i₁ = .ok (.integer a)) (h₂ : Expr.eval f i₂ = .ok (.integer r))
    (h₃ : Expr.eval f i₃ = .ok (.integer j))
    (hc : f.memory.cell (addr buf (a * (m * n) + r * n + j)) = .of .fp32 (some v)) :
    Expr.eval f (loadAt buf [i₁, i₂, i₃]) = .ok (.float .fp32 (some v)) :=
  eval_load3 f R hfl buf _ l m n i₁ i₂ i₃ ⟨a, ha⟩ ⟨r, hr⟩ ⟨j, hj⟩ v hbuf h₁ h₂ h₃
    (by simpa [addr, Nat.add_assoc] using hc)

theorem evalL1 (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R)) (b : Nat)
    (buf : Lean.Name) (n : Nat) (idx : Value) (j : Nat) (hj : j < n) (v : ℝ)
    (hbuf : f.names.lookup buf = some (.region ⟨laddr b buf, [⟨n, 1⟩], .fp32, Bool.false⟩))
    (hidx : Expr.eval f idx = .ok (.integer j))
    (hc : f.memory.cell (laddr b buf j) = .of .fp32 (some v)) :
    Expr.eval f (loadAt buf [idx]) = .ok (.float .fp32 (some v)) :=
  eval_load1 f R hfl buf _ n idx ⟨j, hj⟩ v hbuf hidx (by simpa [laddr] using hc)

theorem evalL2 (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R)) (b : Nat)
    (buf : Lean.Name) (m n : Nat) (i₁ i₂ : Value) (r j : Nat) (hr : r < m) (hj : j < n) (v : ℝ)
    (hbuf : f.names.lookup buf = some (.region ⟨laddr b buf, [⟨m, n⟩, ⟨n, 1⟩], .fp32, Bool.false⟩))
    (h₁ : Expr.eval f i₁ = .ok (.integer r)) (h₂ : Expr.eval f i₂ = .ok (.integer j))
    (hc : f.memory.cell (laddr b buf (r * n + j)) = .of .fp32 (some v)) :
    Expr.eval f (loadAt buf [i₁, i₂]) = .ok (.float .fp32 (some v)) :=
  eval_load2 f R hfl buf _ m n i₁ i₂ ⟨r, hr⟩ ⟨j, hj⟩ v hbuf h₁ h₂ (by simpa [laddr] using hc)

theorem stepL1 (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R)) (b : Nat)
    (buf : Lean.Name) (n : Nat) (idx rhs : Value) (j : Nat) (hj : j < n) (d : FloatDType)
    (hd : d = .fp32 ∨ d = .real) (v : ℝ)
    (hbuf : f.names.lookup buf = some (.region ⟨laddr b buf, [⟨n, 1⟩], .fp32, Bool.false⟩))
    (hidx : Expr.eval f idx = .ok (.integer j))
    (hrhs : Expr.eval f rhs = .ok (.float d (some v))) :
    Expr.step f (put buf [idx] rhs) =
      .ok { f with memory := f.memory.putCell (laddr b buf j) (.of .fp32 (some v)) } := by
  rw [step_put1 f R hfl buf _ n idx rhs ⟨j, hj⟩ d v hbuf hidx hrhs]
  rcases hd with rfl | rfl <;> simp [laddr] <;> rfl

theorem stepL2 (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R)) (b : Nat)
    (buf : Lean.Name) (m n : Nat) (i₁ i₂ rhs : Value) (r j : Nat) (hr : r < m) (hj : j < n)
    (v : ℝ)
    (hbuf : f.names.lookup buf = some (.region ⟨laddr b buf, [⟨m, n⟩, ⟨n, 1⟩], .fp32, Bool.false⟩))
    (h₁ : Expr.eval f i₁ = .ok (.integer r)) (h₂ : Expr.eval f i₂ = .ok (.integer j))
    (hrhs : Expr.eval f rhs = .ok (.float .fp32 (some v))) :
    Expr.step f (put buf [i₁, i₂] rhs) =
      .ok { f with memory := f.memory.putCell (laddr b buf (r * n + j)) (.of .fp32 (some v)) } := by
  rw [step_put2 f R hfl buf _ m n i₁ i₂ rhs ⟨r, hr⟩ ⟨j, hj⟩ .fp32 v hbuf h₁ h₂ hrhs]
  simp [laddr]; rfl

theorem stepG3 (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R))
    (buf : Lean.Name) (l m n : Nat) (i₁ i₂ i₃ rhs : Value) (a r j : Nat) (ha : a < l) (hr : r < m)
    (hj : j < n) (v : ℝ)
    (hbuf : f.names.lookup buf =
      some (.region ⟨addr buf, [⟨l, m * n⟩, ⟨m, n⟩, ⟨n, 1⟩], .fp32, Bool.false⟩))
    (h₁ : Expr.eval f i₁ = .ok (.integer a)) (h₂ : Expr.eval f i₂ = .ok (.integer r))
    (h₃ : Expr.eval f i₃ = .ok (.integer j))
    (hrhs : Expr.eval f rhs = .ok (.float .fp32 (some v))) :
    Expr.step f (put buf [i₁, i₂, i₃] rhs) = .ok { f with memory := (f.memory.putCell
      (addr buf (a * (m * n) + r * n + j)) (.of .fp32 (some (R.round .fp32 v)))) } := by
  rw [step_put3 f R hfl buf _ l m n i₁ i₂ i₃ rhs ⟨a, ha⟩ ⟨r, hr⟩ ⟨j, hj⟩ .fp32 v hbuf h₁ h₂ h₃ hrhs]
  simp [addr, Nat.add_assoc]; rfl

/-! ## The real recurrence the executor follows -/

/-- `T.exp2(x * Consts[0])` and `T.log2(a) * Consts[1]` as reals. -/
def ex (c₀ x : ℝ) : ℝ := Real.exp (x * c₀ * Real.log 2)
def lg (c₁ a : ℝ) : ℝ := Real.log a / Real.log 2 * c₁

/-- A serial accumulation from zero in loop order. -/
def acc (n : Nat) (g : Nat → ℝ) : ℝ := (List.range n).foldl (fun a k => a + g k) 0

theorem acc_succ (n : Nat) (g : Nat → ℝ) : acc (n + 1) g = acc n g + g n := by
  simp [acc, List.range_succ, List.foldl_append]

/-- One row update, then one column update on the new rows. -/
def rowU (S : Nat) (c₀ c₁ : ℝ) (z : Nat → Nat → ℝ) (v : Nat → ℝ) (i : Nat) : ℝ :=
  0 - lg c₁ (acc S (fun j => ex c₀ (z i j + v j)))
def colV (N : Nat) (c₀ c₁ : ℝ) (z : Nat → Nat → ℝ) (u : Nat → ℝ) (j : Nat) : ℝ :=
  0 - lg c₁ (acc N (fun i => ex c₀ (z i j + u i)))

def uv (N S : Nat) (c₀ c₁ : ℝ) (z : Nat → Nat → ℝ) : Nat → (Nat → ℝ) × (Nat → ℝ)
  | 0 => (fun _ => 0, fun _ => 0)
  | k + 1 => let u := rowU S c₀ c₁ z (uv N S c₀ c₁ z k).2; (u, colV N c₀ c₁ z u)

/-- The normalized weight of cell `(i, j)` after `iters` rounds. -/
def wt (N S iters : Nat) (c₀ c₁ : ℝ) (z : Nat → Nat → ℝ) (i j : Nat) : ℝ :=
  ex c₀ (z i j + (uv N S c₀ c₁ z iters).1 i + (uv N S c₀ c₁ z iters).2 j)

/-- One output cell of row `j`, column `d`. -/
def outVal (opt : Bool) (N S iters : Nat) (c₀ c₁ : ℝ) (z : Nat → Nat → ℝ)
    (res : Nat → Nat → ℝ) (br : Nat → Nat → ℝ) (j d : Nat) : ℝ :=
  let m := acc N (fun i => wt N S iters c₀ c₁ z i j * br i d)
  if opt then m + res j d else res j d + m

/-! ## Frames and the initialization loops -/

theorem execStmt_put (ctx : Exec.Context) (f : Expr.Frame) (buf : Lean.Name) (cs : List Value)
    (v : Value) : Exec.execStmt ctx f (put buf cs v) = Expr.step f (put buf cs v) :=
  execStmt_assign_index ctx f buf _ v

theorem laddr_off (b : Nat) (n : Lean.Name) (o : Nat) :
    (⟨(laddr b n).space, (laddr b n).region, (laddr b n).offset + o⟩ : Addr) = laddr b n o := by
  simp [laddr]

@[simp] theorem laddr_space (b : Nat) (n : Lean.Name) (o : Nat) :
    (laddr b n o).space = .local ⟨0, [b]⟩ 0 := rfl

theorem addr_off (n : Lean.Name) (o : Nat) :
    (⟨(addr n).space, (addr n).region, (addr n).offset + o⟩ : Addr) = addr n o := by
  simp [addr]

/-- Global cells keep their launch values. -/
def Glob (s σ : DistState) : Prop := ∀ a : Addr, a.space = .global 0 → σ.cell a = s.cell a

/-- The frame after the four normalization allocations. -/
def fA (R : RoundingModel) (M S N D b : Nat) (σ : DistState) : Expr.Frame :=
  ⟨σ, (`PAcc, .region ⟨laddr b `PAcc, [⟨1, 1⟩], .fp32, Bool.false⟩) ::
      (`PV, .region ⟨laddr b `PV, [⟨S, 1⟩], .fp32, Bool.false⟩) ::
      (`PU, .region ⟨laddr b `PU, [⟨N, 1⟩], .fp32, Bool.false⟩) ::
      (`PZ, .region ⟨laddr b `PZ, [⟨N, S⟩, ⟨S, 1⟩], .fp32, Bool.false⟩) ::
      (`b, .integer b) :: matrixTensors M S N D,
    [`PAcc, `PV, `PU, `PZ, `Res, `Branch, `Post, `Tau, `Consts, `Out, `b], some (.real R)⟩

/-! ## One normalization on any frame

`Pattern.normalize` of an `N × S` input `ib` into the local buffers `zb ub vb ab`. The
lemmas hold in any context and in any frame that binds these names. The Depth matrix
endpoint runs one normalization, and the Width matrix endpoint runs two. -/

theorem lookup_bindIdx (f : Expr.Frame) (idx n : Lean.Name) (k : Nat) (h : (n == idx) = Bool.false) :
    (bindIdx f idx k).names.lookup n = f.names.lookup n := by
  simp [bindIdx, List.lookup, h]

theorem fixed_bindIdx {f : Expr.Frame} {x y : Lean.Name} (σ : DistState) (k : Nat) (hxy : x ≠ y)
    (h : x ∉ f.fixed) : x ∉ (bindIdx { f with memory := σ } y k).fixed := by
  simp only [bindIdx, List.mem_cons, not_or]; exact ⟨hxy, h⟩

/-- The buffers and the input avoid the loop indices, and the buffers have distinct region labels. -/
structure NormNames (zb ub vb ab ib : Lean.Name) : Prop where
  avoid : ∀ n ∈ [zb, ub, vb, ab, ib, `Tau, `Consts], ∀ x ∈ [`i, `j, `step], (n == x) = Bool.false
  zu : zb.toString ≠ ub.toString
  zv : zb.toString ≠ vb.toString
  za : zb.toString ≠ ab.toString
  uv : ub.toString ≠ vb.toString
  ua : ub.toString ≠ ab.toString
  va : vb.toString ≠ ab.toString

/-- The bindings a normalization reads: four local buffers, the input, `Tau` and `Consts`. -/
structure NormFrame (R : RoundingModel) (b N S : Nat) (zb ub vb ab ib : Lean.Name) (f : Expr.Frame) :
    Prop where
  floats : f.floats = some (.real R)
  lz : f.names.lookup zb = some (.region ⟨laddr b zb, [⟨N, S⟩, ⟨S, 1⟩], .fp32, Bool.false⟩)
  lu : f.names.lookup ub = some (.region ⟨laddr b ub, [⟨N, 1⟩], .fp32, Bool.false⟩)
  lv : f.names.lookup vb = some (.region ⟨laddr b vb, [⟨S, 1⟩], .fp32, Bool.false⟩)
  la : f.names.lookup ab = some (.region ⟨laddr b ab, [⟨1, 1⟩], .fp32, Bool.false⟩)
  li : f.names.lookup ib = some (.region ⟨addr ib, [⟨N, S⟩, ⟨S, 1⟩], .fp32, Bool.false⟩)
  lt : f.names.lookup `Tau = some (.region ⟨addr `Tau, [⟨1, 1⟩], .fp32, Bool.false⟩)
  lc : f.names.lookup `Consts = some (.region ⟨addr `Consts, [⟨2, 1⟩], .fp32, Bool.false⟩)

theorem NormFrame.bind {R : RoundingModel} {b N S : Nat} {zb ub vb ab ib : Lean.Name} {f : Expr.Frame}
    (h : NormFrame R b N S zb ub vb ab ib f) (nm : NormNames zb ub vb ab ib) {x : Lean.Name}
    (hx : x ∈ [`i, `j, `step]) (σ : DistState) (k : Nat) :
    NormFrame R b N S zb ub vb ab ib (bindIdx { f with memory := σ } x k) :=
  have av := fun n (hn : n ∈ [zb, ub, vb, ab, ib, `Tau, `Consts]) =>
    lookup_bindIdx { f with memory := σ } x n k (nm.avoid n hn x hx)
  ⟨h.floats, (av zb (by simp)).trans h.lz, (av ub (by simp)).trans h.lu, (av vb (by simp)).trans h.lv,
    (av ab (by simp)).trans h.la, (av ib (by simp)).trans h.li, (av `Tau (by simp)).trans h.lt,
    (av `Consts (by simp)).trans h.lc⟩

open private floats from VeriTile.TileLang.DSL.Expr in
theorem eval_dec_1_0 (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R)) :
    Expr.eval f (.decimal "1.0") = .ok (.float .real (some 1)) := by
  rw [Expr.eval]; simp only [floats, hfl, bind, pure, Except.bind, Except.pure]
  change Except.ok (Expr.Scalar.float .real (some (OfScientific.ofScientific 10 Bool.true 1 : ℝ))) = _
  norm_num

theorem eval_real_div_fp32 (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) (x y : Value) (a b : ℝ)
    (hx : Expr.eval f x = .ok (.float .real (some a)))
    (hy : Expr.eval f y = .ok (.float .fp32 (some b))) :
    Expr.eval f (.binary .div x y) = .ok (.float .fp32 (some (a / b))) := by
  rw [Expr.eval, hx, hy, hfl]; · with_unfolding_all rfl
  all_goals intro h; cases h

/-- Both forms of the scaling, `x / Tau[0]` and `x * (1.0 / Tau[0])`, give `x / τ` over the reals. -/
theorem eval_scaled (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R))
    (recip : Bool) (X : Value) (xv τ : ℝ) (hX : Expr.eval f X = .ok (.float .fp32 (some xv)))
    (hT : Expr.eval f Pattern.tau = .ok (.float .fp32 (some τ))) :
    Expr.eval f (scaled recip X) = .ok (.float .fp32 (some (xv / τ))) := by
  cases recip
  · exact eval_fp32_div f R hfl _ _ _ _ hX hT
  · rw [show xv / τ = xv * (1 / τ) from (mul_one_div xv τ).symm]
    exact eval_fp32_mul f R hfl _ _ _ _ hX
      (eval_real_div_fp32 f R hfl _ _ _ _ (eval_dec_1_0 f R hfl) hT)

/-- `G` survives every write to one of the buffers `bufs`. -/
def Keeps (G : DistState → Prop) (b : Nat) (bufs : List Lean.Name) : Prop :=
  ∀ σ n o c, n ∈ bufs → G σ → G (σ.putCell (laddr b n o) c)

def initLoop (zb ub ib : Lean.Name) (N S : Nat) (recip : Bool) : Statement :=
  loopN `i N [put ub [.ident `i] (.decimal "0.0"),
    loopN `j S [put zb [.ident `i, .ident `j] (scaled recip (loadAt ib [.ident `i, .ident `j]))]]

/-- The local buffer contents during normalization. -/
def ZOK (b : Nat) (zb : Lean.Name) (N S : Nat) (σ : DistState) (z : Nat → Nat → ℝ) : Prop :=
  ∀ i < N, ∀ j < S, σ.cell (laddr b zb (i * S + j)) = .of .fp32 (some (z i j))
def VecOK (b : Nat) (buf : Lean.Name) (n : Nat) (σ : DistState) (u : Nat → ℝ) : Prop :=
  ∀ i < n, σ.cell (laddr b buf i) = .of .fp32 (some (u i))

theorem norm_init (ctx : Exec.Context) (R : RoundingModel) (b N S : Nat) (zb ub vb ab ib : Lean.Name)
    (nm : NormNames zb ub vb ab ib) (recip : Bool) (f : Expr.Frame) (nf : NormFrame R b N S zb ub vb ab ib f)
    (hfi : `i ∉ f.fixed) (hfj : `j ∉ f.fixed) (s : DistState) (τ : ℝ) (x : Nat → Nat → ℝ)
    (hN : N < 2^31) (hS : S < 2^31) (G : DistState → Prop) (hG : Keeps G b [zb, ub, vb, ab])
    (hGs : ∀ σ, G σ → Glob s σ) (hg : G f.memory)
    (hx : ∀ i < N, ∀ j < S, s.cell (addr ib (i * S + j)) = .of .fp32 (some (x i j)))
    (htau : s.cell (addr `Tau 0) = .of .fp32 (some τ)) :
    ∃ σ', Exec.execStmt ctx f (initLoop zb ub ib N S recip) = .ok { f with memory := σ' } ∧ G σ' ∧
      ZOK b zb N S σ' (fun i j => x i j / τ) ∧ VecOK b ub N σ' (fun _ => 0) := by
  let P : Nat → DistState → Prop := fun k σ => G σ ∧
    (∀ i < k, ∀ j < S, σ.cell (laddr b zb (i * S + j)) = .of .fp32 (some (x i j / τ))) ∧
    (∀ i < k, σ.cell (laddr b ub i) = .of .fp32 (some 0))
  obtain ⟨σ', hrun, hP⟩ := loop_inv ctx f `i N
    [put ub [.ident `i] (.decimal "0.0"),
     loopN `j S [put zb [.ident `i, .ident `j] (scaled recip (loadAt ib [.ident `i, .ident `j]))]] P hN
    hfi ⟨hg, fun _ h => absurd h (Nat.not_lt_zero _), fun _ h => absurd h (Nat.not_lt_zero _)⟩ (by
    intro k σk hk ⟨hg, hz, hu⟩
    let fk : Expr.Frame := bindIdx { f with memory := σk } `i k
    have nk : NormFrame R b N S zb ub vb ab ib fk := nf.bind nm (by simp) σk k
    have h1 := stepL1 fk R nk.floats b ub N (.ident `i) _ k hk .real (Or.inr rfl) 0 nk.lu
      (eval_ident _ _ _ rfl) (eval_dec_0_0 fk R nk.floats)
    let σ1 := σk.putCell (laddr b ub k) (.of .fp32 (some 0))
    let f1 : Expr.Frame := { fk with memory := σ1 }
    let Q : Nat → DistState → Prop := fun m σ => G σ ∧
      (∀ i < k, ∀ j < S, σ.cell (laddr b zb (i * S + j)) = .of .fp32 (some (x i j / τ))) ∧
      (∀ i < k + 1, σ.cell (laddr b ub i) = .of .fp32 (some 0)) ∧
      (∀ j < m, σ.cell (laddr b zb (k * S + j)) = .of .fp32 (some (x k j / τ)))
    have hQ0 : Q 0 σ1 := by
      refine ⟨hG _ _ _ _ (by simp) hg,
        fun i hi j hj => by rw [putL_region _ _ _ _ _ _ _ nm.zu]; exact hz i hi j hj,
        fun i hi => ?_, fun _ h => absurd h (Nat.not_lt_zero _)⟩
      by_cases h : i = k
      · subst h; exact putCell_cell_eq _ _ _
      · rw [putL_offset _ _ _ _ _ _ h]; exact hu i (by omega)
    obtain ⟨σ2, hrun2, hQ⟩ := loop_inv ctx f1 `j S
      [put zb [.ident `i, .ident `j] (scaled recip (loadAt ib [.ident `i, .ident `j]))] Q hS
      (fixed_bindIdx σk k (by decide) hfj) hQ0 (by
        intro m σm hm ⟨hg, hz, hu, hrow⟩
        let g : Expr.Frame := bindIdx { f1 with memory := σm } `j m
        have ng : NormFrame R b N S zb ub vb ab ib g := nk.bind nm (by simp) σm m
        have hglob : ∀ a : Addr, a.space = .global 0 → g.memory.cell a = s.cell a := hGs _ hg
        have hP := evalG2 g R ng.floats ib N S (.ident `i) (.ident `j) k m hk hm (x k m) ng.li
          (eval_ident _ _ _ rfl) (eval_ident _ _ _ rfl) (by rw [hglob _ rfl]; exact hx k hk m hm)
        have hT := evalG1 g R ng.floats `Tau 1 (.integer 0) 0 (by decide) τ ng.lt
          (eval_int g 0 (by decide)) (by rw [hglob _ rfl]; exact htau)
        have h2 := stepL2 g R ng.floats b zb N S (.ident `i) (.ident `j) _ k m hk hm _ ng.lz
          (eval_ident _ _ _ rfl) (eval_ident _ _ _ rfl) (eval_scaled g R ng.floats recip _ _ _ hP hT)
        have hI := (execStmts_ok_cons ctx _ _ _ [] ((execStmt_put ctx _ _ _ _).trans h2)).trans
          (Exec.execStmts_nil _ _)
        refine ⟨_, hI, ?_⟩
        refine ⟨?_, ?_, ?_, ?_⟩
        · exact hG _ _ _ _ (by simp) hg
        · intro i hi j hj
          have hlt : i * S + j < k * S :=
            calc i * S + j < (i + 1) * S := by rw [Nat.succ_mul]; omega
              _ ≤ k * S := Nat.mul_le_mul_right _ hi
          rw [putL_offset _ _ _ _ _ _ (by omega)]; exact hz i hi j hj
        · intro i hi; rw [putL_region _ _ _ _ _ _ _ nm.zu.symm]; exact hu i hi
        · intro j hj
          by_cases h : j = m
          · subst h; exact putCell_cell_eq _ _ _
          · rw [putL_offset _ _ _ _ _ _ (by omega)]; exact hrow j (by omega))
    have hO := (execStmts_ok_cons ctx _ _ _ _ ((execStmt_put ctx _ _ _ _).trans h1)).trans
      ((execStmts_ok_cons ctx _ _ _ [] hrun2).trans (Exec.execStmts_nil _ _))
    refine ⟨_, hO, ?_⟩
    · obtain ⟨hg2, hz2, hu2, hrow2⟩ := hQ
      refine ⟨hg2, fun i hi j hj => ?_, hu2⟩
      by_cases h : i = k
      · subst h; exact hrow2 j hj
      · exact hz2 i (by omega) j hj)
  exact ⟨σ', hrun, hP⟩

/-- A serial accumulation `Acc[0] = Acc[0] + term` into a one-cell local buffer. -/
theorem accum_loop (ctx : Exec.Context) (R : RoundingModel) (b : Nat) (f : Expr.Frame)
    (hfl : f.floats = some (.real R))
    (idx accN : Lean.Name) (n : Nat) (term : Value) (g : Nat → ℝ) (Inv : DistState → Prop)
    (hn : n < 2^31) (hfix : idx ∉ f.fixed)
    (hlk : ∀ σ q, (bindIdx { f with memory := σ } idx q).names.lookup accN =
      some (.region ⟨laddr b accN, [⟨1, 1⟩], .fp32, Bool.false⟩))
    (hinv : ∀ σ c, Inv σ → Inv (σ.putCell (laddr b accN 0) c))
    (hterm : ∀ q σ, q < n → Inv σ →
      Expr.eval (bindIdx { f with memory := σ } idx q) term = .ok (.float .fp32 (some (g q))))
    (h0 : Inv f.memory) (ha : f.memory.cell (laddr b accN 0) = .of .fp32 (some 0)) :
    ∃ σ, Exec.execStmt ctx f
        (loopN idx n [put accN [.integer 0] (.binary .add (loadAt accN [.integer 0]) term)]) =
        .ok { f with memory := σ } ∧ Inv σ ∧ σ.cell (laddr b accN 0) = .of .fp32 (some (acc n g)) := by
  obtain ⟨σ, h, hP⟩ := loop_inv ctx f idx n
    [put accN [.integer 0] (.binary .add (loadAt accN [.integer 0]) term)]
    (fun q σ => Inv σ ∧ σ.cell (laddr b accN 0) = .of .fp32 (some (acc q g))) hn hfix
    ⟨h0, by simpa [acc] using ha⟩ (by
      intro q σ hq ⟨hi, hc⟩
      let fr := bindIdx { f with memory := σ } idx q
      have hz : Expr.eval fr (.integer 0) = .ok (.integer 0) := eval_int fr 0 (by decide)
      have hA := evalL1 fr R hfl b accN 1 (.integer 0) 0 (by decide) _ (hlk σ q) hz hc
      have hs := stepL1 fr R hfl b accN 1 (.integer 0) _ 0 (by decide) .fp32 (Or.inl rfl) _ (hlk σ q) hz
        (eval_fp32_add fr R hfl _ _ _ _ hA (hterm q σ hq hi))
      have hI := (execStmts_ok_cons ctx _ _ _ [] ((execStmt_put ctx _ _ _ _).trans hs)).trans
        (Exec.execStmts_nil _ _)
      exact ⟨_, hI, hinv _ _ hi, by rw [acc_succ]; exact putCell_cell_eq _ _ _⟩)
  exact ⟨σ, h, hP⟩

def zeroLoop (vb : Lean.Name) (S : Nat) : Statement := loopN `j S [put vb [.ident `j] (.decimal "0.0")]

theorem norm_zero (ctx : Exec.Context) (R : RoundingModel) (b N S : Nat) (zb ub vb ab ib : Lean.Name)
    (nm : NormNames zb ub vb ab ib) (f : Expr.Frame) (nf : NormFrame R b N S zb ub vb ab ib f)
    (hfj : `j ∉ f.fixed) (s : DistState) (z : Nat → Nat → ℝ)
    (hS : S < 2^31) (G : DistState → Prop) (hG : Keeps G b [zb, ub, vb, ab])
    (hGs : ∀ σ, G σ → Glob s σ) (hg : G f.memory) (hz : ZOK b zb N S f.memory z)
    (hu : VecOK b ub N f.memory (fun _ => 0)) :
    ∃ σ', Exec.execStmt ctx f (zeroLoop vb S) = .ok { f with memory := σ' } ∧ G σ' ∧
      ZOK b zb N S σ' z ∧ VecOK b ub N σ' (fun _ => 0) ∧ VecOK b vb S σ' (fun _ => 0) := by
  obtain ⟨σ', h, hP⟩ := loop_inv ctx f `j S [put vb [.ident `j] (.decimal "0.0")]
    (fun k σ => G σ ∧ ZOK b zb N S σ z ∧ VecOK b ub N σ (fun _ => 0) ∧
      ∀ j < k, σ.cell (laddr b vb j) = .of .fp32 (some 0)) hS
    hfj ⟨hg, hz, hu, fun _ h => absurd h (Nat.not_lt_zero _)⟩ (by
      intro k σk hk ⟨hg, hz, hu, hv⟩
      let fr := bindIdx { f with memory := σk } `j k
      have nr : NormFrame R b N S zb ub vb ab ib fr := nf.bind nm (by simp) σk k
      have hs := stepL1 fr R nr.floats b vb S (.ident `j) _ k hk .real (Or.inr rfl) 0 nr.lv
        (eval_ident _ _ _ rfl) (eval_dec_0_0 fr R nr.floats)
      have hI := (execStmts_ok_cons ctx _ _ _ [] ((execStmt_put ctx _ _ _ _).trans hs)).trans
        (Exec.execStmts_nil _ _)
      refine ⟨_, hI, ?_, ?_, ?_, ?_⟩
      · exact hG _ _ _ _ (by simp) hg
      · intro i hi j hj; rw [putL_region _ _ _ _ _ _ _ nm.zv]; exact hz i hi j hj
      · intro i hi; rw [putL_region _ _ _ _ _ _ _ nm.uv]; exact hu i hi
      · intro j hj
        by_cases h : j = k
        · subst h; exact putCell_cell_eq _ _ _
        · rw [putL_offset _ _ _ _ _ _ h]; exact hv j (by omega))
  exact ⟨σ', h, hP.1, hP.2.1, hP.2.2.1, hP.2.2.2⟩

/-! ## One Sinkhorn round -/

def expTerm (zb : Lean.Name) (t : Value) : Value :=
  exponential (.binary .add (loadAt zb [.ident `i, .ident `j]) t)

def negLog (ab : Lean.Name) : Value :=
  .binary .sub (.decimal "0.0")
    (.binary .mul (.call `T.log2 [.pos (loadAt ab [.integer 0])]) (loadAt `Consts [.integer 1]))

def rowLoop (zb ub vb ab : Lean.Name) (N S : Nat) : Statement :=
  loopN `i N [put ab [.integer 0] (.decimal "0.0"),
    loopN `j S [put ab [.integer 0] (.binary .add (loadAt ab [.integer 0]) (expTerm zb (loadAt vb [.ident `j])))],
    put ub [.ident `i] (negLog ab)]

def colLoop (zb ub vb ab : Lean.Name) (N S : Nat) : Statement :=
  loopN `j S [put ab [.integer 0] (.decimal "0.0"),
    loopN `i N [put ab [.integer 0] (.binary .add (loadAt ab [.integer 0]) (expTerm zb (loadAt ub [.ident `i])))],
    put vb [.ident `j] (negLog ab)]

theorem eval_negLog (R : RoundingModel) (b : Nat) (ab : Lean.Name) (f : Expr.Frame)
    (hfl : f.floats = some (.real R)) (s : DistState) (c₁ a : ℝ)
    (hlk : f.names.lookup ab = some (.region ⟨laddr b ab, [⟨1, 1⟩], .fp32, Bool.false⟩))
    (hlc : f.names.lookup `Consts = some (.region ⟨addr `Consts, [⟨2, 1⟩], .fp32, Bool.false⟩))
    (hg : ∀ a : Addr, a.space = .global 0 → f.memory.cell a = s.cell a)
    (hc₁ : s.cell (addr `Consts 1) = .of .fp32 (some c₁))
    (ha : f.memory.cell (laddr b ab 0) = .of .fp32 (some a)) :
    Expr.eval f (negLog ab) = .ok (.float .fp32 (some (0 - lg c₁ a))) := by
  have hA := evalL1 f R hfl b ab 1 (.integer 0) 0 (by decide) a hlk (eval_int f 0 (by decide)) ha
  have hC := evalG1 f R hfl `Consts 2 (.integer 1) 1 (by decide) c₁ hlc (eval_int f 1 (by decide))
    (by rw [hg _ rfl]; exact hc₁)
  exact eval_real_sub_fp32 f R hfl _ _ _ _ (eval_dec_0_0 f R hfl)
    (eval_fp32_mul f R hfl _ _ _ _ (eval_fp32_log2 f R hfl _ _ hA) hC)

theorem eval_expTerm (R : RoundingModel) (zb : Lean.Name) (f : Expr.Frame) (hfl : f.floats = some (.real R))
    (s : DistState) (t : Value) (c₀ zv tv : ℝ) (b N S i j : Nat) (hi : i < N) (hj : j < S)
    (hlz : f.names.lookup zb = some (.region ⟨laddr b zb, [⟨N, S⟩, ⟨S, 1⟩], .fp32, Bool.false⟩))
    (hlc : f.names.lookup `Consts = some (.region ⟨addr `Consts, [⟨2, 1⟩], .fp32, Bool.false⟩))
    (hli : f.names.lookup `i = some (.integer i)) (hlj : f.names.lookup `j = some (.integer j))
    (hg : ∀ a : Addr, a.space = .global 0 → f.memory.cell a = s.cell a)
    (hc₀ : s.cell (addr `Consts 0) = .of .fp32 (some c₀))
    (hz : f.memory.cell (laddr b zb (i * S + j)) = .of .fp32 (some zv))
    (ht : Expr.eval f t = .ok (.float .fp32 (some tv))) :
    Expr.eval f (expTerm zb t) = .ok (.float .fp32 (some (ex c₀ (zv + tv)))) := by
  have hZ := evalL2 f R hfl b zb N S (.ident `i) (.ident `j) i j hi hj zv hlz
    (eval_ident _ _ _ hli) (eval_ident _ _ _ hlj) hz
  have hC := evalG1 f R hfl `Consts 2 (.integer 0) 0 (by decide) c₀ hlc (eval_int f 0 (by decide))
    (by rw [hg _ rfl]; exact hc₀)
  exact eval_fp32_exp2 f R hfl _ _ (eval_fp32_mul f R hfl _ _ _ _ (eval_fp32_add f R hfl _ _ _ _ hZ ht) hC)

theorem row_loop (ctx : Exec.Context) (R : RoundingModel) (b N S : Nat) (zb ub vb ab ib : Lean.Name)
    (nm : NormNames zb ub vb ab ib) (f : Expr.Frame) (nf : NormFrame R b N S zb ub vb ab ib f)
    (hfi : `i ∉ f.fixed) (hfj : `j ∉ f.fixed) (s : DistState)
    (c₀ c₁ : ℝ) (z : Nat → Nat → ℝ) (v : Nat → ℝ) (hN : N < 2^31) (hS : S < 2^31)
    (G : DistState → Prop) (hG : Keeps G b [zb, ub, vb, ab])
    (hGs : ∀ σ, G σ → Glob s σ) (hg : G f.memory) (hz : ZOK b zb N S f.memory z) (hv : VecOK b vb S f.memory v)
    (hc₀ : s.cell (addr `Consts 0) = .of .fp32 (some c₀))
    (hc₁ : s.cell (addr `Consts 1) = .of .fp32 (some c₁)) :
    ∃ σ', Exec.execStmt ctx f (rowLoop zb ub vb ab N S) = .ok { f with memory := σ' } ∧
      G σ' ∧ ZOK b zb N S σ' z ∧ VecOK b vb S σ' v ∧ VecOK b ub N σ' (rowU S c₀ c₁ z v) := by
  obtain ⟨σ', h, hP⟩ := loop_inv ctx f `i N
    [put ab [.integer 0] (.decimal "0.0"),
     loopN `j S [put ab [.integer 0] (.binary .add (loadAt ab [.integer 0]) (expTerm zb (loadAt vb [.ident `j])))],
     put ub [.ident `i] (negLog ab)]
    (fun m σ => G σ ∧ ZOK b zb N S σ z ∧ VecOK b vb S σ v ∧
      ∀ i < m, σ.cell (laddr b ub i) = .of .fp32 (some (rowU S c₀ c₁ z v i))) hN
    hfi ⟨hg, hz, hv, fun _ h => absurd h (Nat.not_lt_zero _)⟩ (by
      intro m σm hm ⟨hg, hz, hv, hu⟩
      let fr := bindIdx { f with memory := σm } `i m
      have nr : NormFrame R b N S zb ub vb ab ib fr := nf.bind nm (by simp) σm m
      have h1 := stepL1 fr R nr.floats b ab 1 (.integer 0) _ 0 (by decide) .real (Or.inr rfl) 0 nr.la
        (eval_int fr 0 (by decide)) (eval_dec_0_0 fr R nr.floats)
      let σ1 := σm.putCell (laddr b ab 0) (.of .fp32 (some 0))
      let f1 : Expr.Frame := { fr with memory := σ1 }
      let Inv : DistState → Prop := fun σ => G σ ∧ ZOK b zb N S σ z ∧ VecOK b vb S σ v ∧
        ∀ i < m, σ.cell (laddr b ub i) = .of .fp32 (some (rowU S c₀ c₁ z v i))
      have hinv : ∀ σ c, Inv σ → Inv (σ.putCell (laddr b ab 0) c) := by
        intro σ c ⟨hg, hz, hv, hu⟩
        refine ⟨hG _ _ _ _ (by simp) hg, ?_, ?_, ?_⟩
        · intro i hi j hj; rw [putL_region _ _ _ _ _ _ _ nm.za]; exact hz i hi j hj
        · intro j hj; rw [putL_region _ _ _ _ _ _ _ nm.va]; exact hv j hj
        · intro i hi; rw [putL_region _ _ _ _ _ _ _ nm.ua]; exact hu i hi
      obtain ⟨σ2, h2, hI2, ha2⟩ := accum_loop ctx R b f1 nr.floats `j ab S (expTerm zb (loadAt vb [.ident `j]))
        (fun q => ex c₀ (z m q + v q)) Inv hS (fixed_bindIdx σm m (by decide) hfj)
        (fun σ q => (nr.bind nm (x := `j) (by simp) σ q).la) hinv
        (by
          intro q σ hq ⟨hg, hz, hv, _⟩
          let fq := bindIdx { f1 with memory := σ } `j q
          have nq : NormFrame R b N S zb ub vb ab ib fq := nr.bind nm (by simp) σ q
          exact eval_expTerm R zb fq nq.floats s _ c₀ _ _ b N S m q hm hq nq.lz nq.lc rfl rfl (hGs _ hg) hc₀
            (hz m hm q hq) (evalL1 fq R nq.floats b vb S (.ident `j) q hq _ nq.lv (eval_ident _ _ _ rfl) (hv q hq)))
        (hinv _ _ ⟨hg, hz, hv, hu⟩) (putCell_cell_eq _ _ _)
      obtain ⟨hg2, hz2, hv2, hu2⟩ := hI2
      let f2 : Expr.Frame := { f1 with memory := σ2 }
      have h3 := stepL1 f2 R nr.floats b ub N (.ident `i) (negLog ab) m hm .fp32 (Or.inl rfl) _ nr.lu
        (eval_ident _ _ _ rfl) (eval_negLog R b ab f2 nr.floats s c₁ _ nr.la nr.lc (hGs _ hg2) hc₁ ha2)
      have hI := (execStmts_ok_cons ctx _ _ _ _ ((execStmt_put ctx _ _ _ _).trans h1)).trans
        ((execStmts_ok_cons ctx _ _ _ _ h2).trans
        ((execStmts_ok_cons ctx _ _ _ [] ((execStmt_put ctx _ _ _ _).trans h3)).trans
          (Exec.execStmts_nil _ _)))
      refine ⟨_, hI, ?_, ?_, ?_, ?_⟩
      · exact hG _ _ _ _ (by simp) hg2
      · intro i hi j hj; rw [putL_region _ _ _ _ _ _ _ nm.zu]; exact hz2 i hi j hj
      · intro j hj; rw [putL_region _ _ _ _ _ _ _ nm.uv.symm]; exact hv2 j hj
      · intro i hi
        by_cases h : i = m
        · subst h; exact putCell_cell_eq _ _ _
        · rw [putL_offset _ _ _ _ _ _ h]; exact hu2 i (by omega))
  exact ⟨σ', h, hP⟩

theorem col_loop (ctx : Exec.Context) (R : RoundingModel) (b N S : Nat) (zb ub vb ab ib : Lean.Name)
    (nm : NormNames zb ub vb ab ib) (f : Expr.Frame) (nf : NormFrame R b N S zb ub vb ab ib f)
    (hfi : `i ∉ f.fixed) (hfj : `j ∉ f.fixed) (s : DistState)
    (c₀ c₁ : ℝ) (z : Nat → Nat → ℝ) (u : Nat → ℝ) (hN : N < 2^31) (hS : S < 2^31)
    (G : DistState → Prop) (hG : Keeps G b [zb, ub, vb, ab])
    (hGs : ∀ σ, G σ → Glob s σ) (hg : G f.memory) (hz : ZOK b zb N S f.memory z) (hv : VecOK b ub N f.memory u)
    (hc₀ : s.cell (addr `Consts 0) = .of .fp32 (some c₀))
    (hc₁ : s.cell (addr `Consts 1) = .of .fp32 (some c₁)) :
    ∃ σ', Exec.execStmt ctx f (colLoop zb ub vb ab N S) = .ok { f with memory := σ' } ∧
      G σ' ∧ ZOK b zb N S σ' z ∧ VecOK b ub N σ' u ∧ VecOK b vb S σ' (colV N c₀ c₁ z u) := by
  obtain ⟨σ', h, hP⟩ := loop_inv ctx f `j S
    [put ab [.integer 0] (.decimal "0.0"),
     loopN `i N [put ab [.integer 0] (.binary .add (loadAt ab [.integer 0]) (expTerm zb (loadAt ub [.ident `i])))],
     put vb [.ident `j] (negLog ab)]
    (fun m σ => G σ ∧ ZOK b zb N S σ z ∧ VecOK b ub N σ u ∧
      ∀ j < m, σ.cell (laddr b vb j) = .of .fp32 (some (colV N c₀ c₁ z u j))) hS
    hfj ⟨hg, hz, hv, fun _ h => absurd h (Nat.not_lt_zero _)⟩ (by
      intro m σm hm ⟨hg, hz, hv, hu⟩
      let fr := bindIdx { f with memory := σm } `j m
      have nr : NormFrame R b N S zb ub vb ab ib fr := nf.bind nm (by simp) σm m
      have h1 := stepL1 fr R nr.floats b ab 1 (.integer 0) _ 0 (by decide) .real (Or.inr rfl) 0 nr.la
        (eval_int fr 0 (by decide)) (eval_dec_0_0 fr R nr.floats)
      let σ1 := σm.putCell (laddr b ab 0) (.of .fp32 (some 0))
      let f1 : Expr.Frame := { fr with memory := σ1 }
      let Inv : DistState → Prop := fun σ => G σ ∧ ZOK b zb N S σ z ∧ VecOK b ub N σ u ∧
        ∀ j < m, σ.cell (laddr b vb j) = .of .fp32 (some (colV N c₀ c₁ z u j))
      have hinv : ∀ σ c, Inv σ → Inv (σ.putCell (laddr b ab 0) c) := by
        intro σ c ⟨hg, hz, hv, hu⟩
        refine ⟨hG _ _ _ _ (by simp) hg, ?_, ?_, ?_⟩
        · intro i hi j hj; rw [putL_region _ _ _ _ _ _ _ nm.za]; exact hz i hi j hj
        · intro i hi; rw [putL_region _ _ _ _ _ _ _ nm.ua]; exact hv i hi
        · intro j hj; rw [putL_region _ _ _ _ _ _ _ nm.va]; exact hu j hj
      obtain ⟨σ2, h2, hI2, ha2⟩ := accum_loop ctx R b f1 nr.floats `i ab N (expTerm zb (loadAt ub [.ident `i]))
        (fun q => ex c₀ (z q m + u q)) Inv hN (fixed_bindIdx σm m (by decide) hfi)
        (fun σ q => (nr.bind nm (x := `i) (by simp) σ q).la) hinv
        (by
          intro q σ hq ⟨hg, hz, hv, _⟩
          let fq := bindIdx { f1 with memory := σ } `i q
          have nq : NormFrame R b N S zb ub vb ab ib fq := nr.bind nm (by simp) σ q
          exact eval_expTerm R zb fq nq.floats s _ c₀ _ _ b N S q m hq hm nq.lz nq.lc rfl rfl (hGs _ hg) hc₀
            (hz q hq m hm) (evalL1 fq R nq.floats b ub N (.ident `i) q hq _ nq.lu (eval_ident _ _ _ rfl) (hv q hq)))
        (hinv _ _ ⟨hg, hz, hv, hu⟩) (putCell_cell_eq _ _ _)
      obtain ⟨hg2, hz2, hv2, hu2⟩ := hI2
      let f2 : Expr.Frame := { f1 with memory := σ2 }
      have h3 := stepL1 f2 R nr.floats b vb S (.ident `j) (negLog ab) m hm .fp32 (Or.inl rfl) _ nr.lv
        (eval_ident _ _ _ rfl) (eval_negLog R b ab f2 nr.floats s c₁ _ nr.la nr.lc (hGs _ hg2) hc₁ ha2)
      have hI := (execStmts_ok_cons ctx _ _ _ _ ((execStmt_put ctx _ _ _ _).trans h1)).trans
        ((execStmts_ok_cons ctx _ _ _ _ h2).trans
        ((execStmts_ok_cons ctx _ _ _ [] ((execStmt_put ctx _ _ _ _).trans h3)).trans
          (Exec.execStmts_nil _ _)))
      refine ⟨_, hI, ?_, ?_, ?_, ?_⟩
      · exact hG _ _ _ _ (by simp) hg2
      · intro i hi j hj; rw [putL_region _ _ _ _ _ _ _ nm.zv]; exact hz2 i hi j hj
      · intro i hi; rw [putL_region _ _ _ _ _ _ _ nm.uv]; exact hv2 i hi
      · intro j hj
        by_cases h : j = m
        · subst h; exact putCell_cell_eq _ _ _
        · rw [putL_offset _ _ _ _ _ _ h]; exact hu2 j (by omega))
  exact ⟨σ', h, hP⟩

theorem norm_iter (ctx : Exec.Context) (R : RoundingModel) (b N S : Nat) (zb ub vb ab ib : Lean.Name)
    (nm : NormNames zb ub vb ab ib) (f : Expr.Frame) (nf : NormFrame R b N S zb ub vb ab ib f)
    (hfi : `i ∉ f.fixed) (hfj : `j ∉ f.fixed) (hfs : `step ∉ f.fixed) (s : DistState) (iters : Nat)
    (c₀ c₁ : ℝ) (z : Nat → Nat → ℝ) (hN : N < 2^31) (hS : S < 2^31) (hI : iters < 2^31)
    (G : DistState → Prop) (hG : Keeps G b [zb, ub, vb, ab])
    (hGs : ∀ σ, G σ → Glob s σ) (hg : G f.memory) (hz : ZOK b zb N S f.memory z) (hu : VecOK b ub N f.memory (fun _ => 0))
    (hv : VecOK b vb S f.memory (fun _ => 0))
    (hc₀ : s.cell (addr `Consts 0) = .of .fp32 (some c₀))
    (hc₁ : s.cell (addr `Consts 1) = .of .fp32 (some c₁)) :
    ∃ σ', Exec.execStmt ctx f (loopN `step iters [rowLoop zb ub vb ab N S, colLoop zb ub vb ab N S]) =
        .ok { f with memory := σ' } ∧ G σ' ∧ ZOK b zb N S σ' z ∧
      VecOK b ub N σ' (uv N S c₀ c₁ z iters).1 ∧ VecOK b vb S σ' (uv N S c₀ c₁ z iters).2 := by
  obtain ⟨σ', h, hP⟩ := loop_inv ctx f `step iters
    [rowLoop zb ub vb ab N S, colLoop zb ub vb ab N S]
    (fun k σ => G σ ∧ ZOK b zb N S σ z ∧ VecOK b ub N σ (uv N S c₀ c₁ z k).1 ∧
      VecOK b vb S σ (uv N S c₀ c₁ z k).2) hI
    hfs ⟨hg, hz, hu, hv⟩ (by
      intro k σk _ ⟨hg, hz, _, hv⟩
      let fs := bindIdx { f with memory := σk } `step k
      have ns : NormFrame R b N S zb ub vb ab ib fs := nf.bind nm (by simp) σk k
      have hsi : `i ∉ fs.fixed := fixed_bindIdx σk k (by decide) hfi
      have hsj : `j ∉ fs.fixed := fixed_bindIdx σk k (by decide) hfj
      obtain ⟨σ1, h1, hg1, hz1, hv1, hu1⟩ :=
        row_loop ctx R b N S zb ub vb ab ib nm fs ns hsi hsj s c₀ c₁ z _ hN hS G hG hGs hg hz hv hc₀ hc₁
      obtain ⟨σ2, h2, hg2, hz2, hu2, hv2⟩ :=
        col_loop ctx R b N S zb ub vb ab ib nm { fs with memory := σ1 } ⟨ns.1, ns.2, ns.3, ns.4, ns.5, ns.6,
          ns.7, ns.8⟩ hsi hsj s c₀ c₁ z _ hN hS G hG hGs hg1 hz1 hu1 hc₀ hc₁
      have hI := (execStmts_ok_cons ctx _ _ _ _ h1).trans
        ((execStmts_ok_cons ctx _ _ _ [] h2).trans (Exec.execStmts_nil _ _))
      exact ⟨_, hI, hg2, hz2, hu2, hv2⟩)
  exact ⟨σ', h, hP⟩

theorem off_inj {i j k m S : Nat} (hj : j < S) (hm : m < S) (h : i * S + j = k * S + m) :
    i = k ∧ j = m := by
  have h1 : (i * S + j) % S = j := by rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hj]
  have h2 : (k * S + m) % S = m := by rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hm]
  have hjm : j = m := by rw [← h1, h, h2]
  subst hjm
  exact ⟨Nat.eq_of_mul_eq_mul_right (show 0 < S by omega) (by omega), rfl⟩

def weightLoop (zb ub vb : Lean.Name) (N S : Nat) : Statement :=
  loopN `i N [loopN `j S [put zb [.ident `i, .ident `j]
    (exponential (.binary .add (.binary .add (loadAt zb [.ident `i, .ident `j]) (loadAt ub [.ident `i]))
      (loadAt vb [.ident `j])))]]

theorem norm_weight (ctx : Exec.Context) (R : RoundingModel) (b N S : Nat) (zb ub vb ab ib : Lean.Name)
    (nm : NormNames zb ub vb ab ib) (f : Expr.Frame) (nf : NormFrame R b N S zb ub vb ab ib f)
    (hfi : `i ∉ f.fixed) (hfj : `j ∉ f.fixed) (s : DistState)
    (c₀ : ℝ) (z : Nat → Nat → ℝ) (u v : Nat → ℝ) (hN : N < 2^31) (hS : S < 2^31)
    (G : DistState → Prop) (hG : Keeps G b [zb, ub, vb, ab])
    (hGs : ∀ σ, G σ → Glob s σ) (hg : G f.memory) (hz : ZOK b zb N S f.memory z) (hu : VecOK b ub N f.memory u)
    (hv : VecOK b vb S f.memory v) (hc₀ : s.cell (addr `Consts 0) = .of .fp32 (some c₀)) :
    ∃ σ', Exec.execStmt ctx f (weightLoop zb ub vb N S) = .ok { f with memory := σ' } ∧ G σ' ∧
      ZOK b zb N S σ' (fun i j => ex c₀ (z i j + u i + v j)) := by
  let W := fun i j => ex c₀ (z i j + u i + v j)
  let C : Nat → Nat → Nat → Nat → Prop := fun k m i j => i < k ∨ (i = k ∧ j < m)
  let Z : DistState → (Nat → Nat → Prop) → Prop := fun σ done => ∀ i < N, ∀ j < S,
    σ.cell (laddr b zb (i * S + j)) = .of .fp32 (some (if done i j then W i j else z i j))
  obtain ⟨σ', h, hP⟩ := loop_inv ctx f `i N
    [loopN `j S [put zb [.ident `i, .ident `j]
      (exponential (.binary .add (.binary .add (loadAt zb [.ident `i, .ident `j]) (loadAt ub [.ident `i]))
        (loadAt vb [.ident `j])))]]
    (fun k σ => G σ ∧ VecOK b ub N σ u ∧ VecOK b vb S σ v ∧ Z σ (fun i _ => i < k)) hN
    hfi ⟨hg, hu, hv, fun i hi j hj => by simpa using hz i hi j hj⟩ (by
      intro k σk hk ⟨hg, hu, hv, hz⟩
      let fk := bindIdx { f with memory := σk } `i k
      have nk : NormFrame R b N S zb ub vb ab ib fk := nf.bind nm (by simp) σk k
      obtain ⟨σ2, h2, hP2⟩ := loop_inv ctx fk `j S
        [put zb [.ident `i, .ident `j]
          (exponential (.binary .add (.binary .add (loadAt zb [.ident `i, .ident `j]) (loadAt ub [.ident `i]))
            (loadAt vb [.ident `j])))]
        (fun m σ => G σ ∧ VecOK b ub N σ u ∧ VecOK b vb S σ v ∧ Z σ (C k m)) hS
        (fixed_bindIdx σk k (by decide) hfj)
        ⟨hg, hu, hv, fun i hi j hj => by
          refine (hz i hi j hj).trans ?_; simp only [C, Nat.not_lt_zero, and_false, or_false]; try congr⟩ (by
          intro m σm hm ⟨hg, hu, hv, hz⟩
          let g := bindIdx { fk with memory := σm } `j m
          have ng : NormFrame R b N S zb ub vb ab ib g := nk.bind nm (by simp) σm m
          have hglob : ∀ a : Addr, a.space = .global 0 → g.memory.cell a = s.cell a := hGs _ hg
          have hzk : g.memory.cell (laddr b zb (k * S + m)) = .of .fp32 (some (z k m)) := by
            rw [show g.memory = σm from rfl, hz k hk m hm]; simp [C]
          have hZ := evalL2 g R ng.floats b zb N S (.ident `i) (.ident `j) k m hk hm _ ng.lz
            (eval_ident _ _ _ rfl) (eval_ident _ _ _ rfl) hzk
          have hU := evalL1 g R ng.floats b ub N (.ident `i) k hk _ ng.lu (eval_ident _ _ _ rfl) (hu k hk)
          have hV := evalL1 g R ng.floats b vb S (.ident `j) m hm _ ng.lv (eval_ident _ _ _ rfl) (hv m hm)
          have hC := evalG1 g R ng.floats `Consts 2 (.integer 0) 0 (by decide) c₀ ng.lc
            (eval_int g 0 (by decide)) (by rw [hglob _ rfl]; exact hc₀)
          have hval := eval_fp32_exp2 g R ng.floats _ _ (eval_fp32_mul g R ng.floats _ _ _ _
            (eval_fp32_add g R ng.floats _ _ _ _ (eval_fp32_add g R ng.floats _ _ _ _ hZ hU) hV) hC)
          have hs := stepL2 g R ng.floats b zb N S (.ident `i) (.ident `j) _ k m hk hm _ ng.lz
            (eval_ident _ _ _ rfl) (eval_ident _ _ _ rfl) hval
          have hI := (execStmts_ok_cons ctx _ _ _ [] ((execStmt_put ctx _ _ _ _).trans hs)).trans
            (Exec.execStmts_nil _ _)
          refine ⟨_, hI, ?_, ?_, ?_, ?_⟩
          · exact hG _ _ _ _ (by simp) hg
          · intro i hi; rw [putL_region _ _ _ _ _ _ _ nm.zu.symm]; exact hu i hi
          · intro j hj; rw [putL_region _ _ _ _ _ _ _ nm.zv.symm]; exact hv j hj
          · intro i hi j hj
            by_cases he : i = k ∧ j = m
            · obtain ⟨rfl, rfl⟩ := he
              refine (putCell_cell_eq _ _ _).trans ?_
              simp [C, W, ex]
            · rw [putL_offset _ _ _ _ _ _ (fun h => he (off_inj hj hm h))]
              have : C k m i j ↔ C k (m + 1) i j := by
                simp only [C]; constructor
                · rintro (h | ⟨h1, h2⟩); exact Or.inl h; exact Or.inr ⟨h1, by omega⟩
                · rintro (h | ⟨h1, h2⟩)
                  · exact Or.inl h
                  · exact Or.inr ⟨h1, by
                      rcases Nat.lt_succ_iff_lt_or_eq.mp h2 with h3 | h3
                      · exact h3
                      · exact absurd ⟨h1, h3⟩ he⟩
              refine (hz i hi j hj).trans ?_
              simp only [this]; try congr)
      have hI := (execStmts_ok_cons ctx _ _ _ [] h2).trans (Exec.execStmts_nil _ _)
      obtain ⟨hg2, hu2, hv2, hz2⟩ := hP2
      refine ⟨_, hI, hg2, hu2, hv2, fun i hi j hj => ?_⟩
      rw [hz2 i hi j hj]
      have : C k S i j ↔ i < k + 1 := by simp only [C]; omega
      simp only [this]; try congr)
  refine ⟨σ', h, hP.1, fun i hi j hj => ?_⟩
  refine (hP.2.2.2 i hi j hj).trans ?_; rw [if_pos hi]

/-- One whole normalization from a frame whose buffers are allocated: after it, `zb` holds the
weights `wt` of the scaled input. -/
theorem norm_run (ctx : Exec.Context) (R : RoundingModel) (b N S : Nat) (zb ub vb ab ib : Lean.Name)
    (nm : NormNames zb ub vb ab ib) (recip : Bool) (f : Expr.Frame) (nf : NormFrame R b N S zb ub vb ab ib f)
    (hfi : `i ∉ f.fixed) (hfj : `j ∉ f.fixed) (hfs : `step ∉ f.fixed) (s : DistState) (iters : Nat)
    (c₀ c₁ τ : ℝ) (x : Nat → Nat → ℝ) (hN : N < 2^31) (hS : S < 2^31) (hI : iters < 2^31)
    (G : DistState → Prop) (hG : Keeps G b [zb, ub, vb, ab])
    (hGs : ∀ σ, G σ → Glob s σ) (hg : G f.memory)
    (hx : ∀ i < N, ∀ j < S, s.cell (addr ib (i * S + j)) = .of .fp32 (some (x i j)))
    (htau : s.cell (addr `Tau 0) = .of .fp32 (some τ))
    (hc₀ : s.cell (addr `Consts 0) = .of .fp32 (some c₀))
    (hc₁ : s.cell (addr `Consts 1) = .of .fp32 (some c₁)) :
    ∃ σ', Exec.execStmts ctx f [initLoop zb ub ib N S recip, zeroLoop vb S,
        loopN `step iters [rowLoop zb ub vb ab N S, colLoop zb ub vb ab N S], weightLoop zb ub vb N S] =
        .ok { f with memory := σ' } ∧ G σ' ∧
      ZOK b zb N S σ' (wt N S iters c₀ c₁ (fun i j => x i j / τ)) := by
  let z : Nat → Nat → ℝ := fun i j => x i j / τ
  have re : ∀ σ, NormFrame R b N S zb ub vb ab ib { f with memory := σ } :=
    fun _ => ⟨nf.1, nf.2, nf.3, nf.4, nf.5, nf.6, nf.7, nf.8⟩
  obtain ⟨σ1, h1, hg1, hz1, hu1⟩ :=
    norm_init ctx R b N S zb ub vb ab ib nm recip f nf hfi hfj s τ x hN hS G hG hGs hg hx htau
  obtain ⟨σ2, h2, hg2, hz2, hu2, hv2⟩ :=
    norm_zero ctx R b N S zb ub vb ab ib nm _ (re σ1) hfj s z hS G hG hGs hg1 hz1 hu1
  obtain ⟨σ3, h3, hg3, hz3, hu3, hv3⟩ :=
    norm_iter ctx R b N S zb ub vb ab ib nm _ (re σ2) hfi hfj hfs s iters c₀ c₁ z hN hS hI G hG hGs hg2 hz2 hu2 hv2 hc₀ hc₁
  obtain ⟨σ4, h4, hg4, hz4⟩ :=
    norm_weight ctx R b N S zb ub vb ab ib nm _ (re σ3) hfi hfj s c₀ z _ _ hN hS G hG hGs hg3 hz3 hu3 hv3 hc₀
  refine ⟨σ4, ?_, hg4, hz4⟩
  refine (execStmts_ok_cons _ _ _ _ _ h1).trans ?_
  refine (execStmts_ok_cons _ _ _ _ _ h2).trans ?_
  refine (execStmts_ok_cons _ _ _ _ _ h3).trans ?_
  exact (execStmts_ok_cons _ _ _ _ [] h4).trans (Exec.execStmts_nil _ _)

/-! ## The output loop -/

/-- The frame after the `Mix` allocation. -/
def fM (R : RoundingModel) (M S N D b : Nat) (σ : DistState) : Expr.Frame :=
  { fA R M S N D b σ with
    names := (`Mix, .region ⟨laddr b `Mix, [⟨1, 1⟩], .fp32, Bool.false⟩) :: (fA R M S N D b σ).names,
    fixed := `Mix :: (fA R M S N D b σ).fixed }

def outLoop (opt : Bool) (N S D : Nat) : Statement :=
  loopN `j S [loopN `d D
    [put `Mix [.integer 0] (.decimal "0.0"),
     loopN `i N [put `Mix [.integer 0] (.binary .add mix
       (.binary .mul (loadAt `PZ [.ident `i, .ident `j]) (loadAt `Branch [.ident `b, .ident `i, .ident `d])))],
     put `Out [.ident `b, .ident `j, .ident `d]
       (if opt then .binary .add mix (loadAt `Res [.ident `b, .ident `j, .ident `d])
        else .binary .add (loadAt `Res [.ident `b, .ident `j, .ident `d]) mix)]]

theorem glob_ne_local (n m : Lean.Name) (o o' b : Nat) : addr n o ≠ laddr b m o' := by
  intro h; have := congrArg Addr.space h; simp [addr, laddr] at this

theorem addr_ne_name {n m : Lean.Name} (o o' : Nat) (h : n.toString ≠ m.toString) : addr n o ≠ addr m o' :=
  fun heq => h (congrArg (fun x => x.region.name) heq)

theorem off3_inj {b S D j d k m : Nat} (hd : d < D) (hm : m < D)
    (h : b * (S * D) + j * D + d = b * (S * D) + k * D + m) : j = k ∧ d = m :=
  off_inj hd hm (by omega)

def OutInv (R : RoundingModel) (s σ : DistState) (b S D : Nat) (val : Nat → Nat → ℝ)
    (done : Nat → Nat → Prop) : Prop :=
  (∀ a : Addr, a.space = .global 0 →
    (∀ j < S, ∀ d < D, done j d → a ≠ addr `Out (b * (S * D) + j * D + d)) → σ.cell a = s.cell a) ∧
  (∀ j < S, ∀ d < D, done j d →
    σ.cell (addr `Out (b * (S * D) + j * D + d)) = .of .fp32 (some (R.round .fp32 (val j d))))

theorem phase_out (opt : Bool) (R : RoundingModel) (M S N D b : Nat) (s σ : DistState)
    (w res br : Nat → Nat → ℝ) (hb : b < M) (hN : N < 2^31) (hS : S < 2^31)
    (hD : D < 2^31) (hg : Glob s σ) (hz : ZOK b `PZ N S σ w)
    (hres : ∀ j < S, ∀ d < D, s.cell (addr `Res (b * (S * D) + j * D + d)) = .of .fp32 (some (res j d)))
    (hbr : ∀ i < N, ∀ d < D, s.cell (addr `Branch (b * (N * D) + i * D + d)) = .of .fp32 (some (br i d))) :
    ∃ σ', Exec.execStmt (ctxM R b N S) (fM R M S N D b σ) (outLoop opt N S D) =
        .ok { fM R M S N D b σ with memory := σ' } ∧
      OutInv R s σ' b S D (fun j d => let m := acc N (fun i => w i j * br i d)
        if opt then m + res j d else res j d + m) (fun _ _ => True) := by
  let val : Nat → Nat → ℝ := fun j d => let m := acc N (fun i => w i j * br i d)
    if opt then m + res j d else res j d + m
  let C : Nat → Nat → Nat → Nat → Prop := fun k m j d => j < k ∨ (j = k ∧ d < m)
  let I : (Nat → Nat → Prop) → DistState → Prop := fun done σ => OutInv R s σ b S D val done ∧ ZOK b `PZ N S σ w
  have hloc : ∀ done σ c n o, I done σ → (n.toString ≠ (`PZ).toString) → I done (σ.putCell (laddr b n o) c) := by
    intro done σ c n o ⟨⟨h1, h2⟩, h3⟩ hn
    refine ⟨⟨fun a ha hn' => by rw [putL_glob _ _ _ _ _ _ ha]; exact h1 a ha hn',
      fun j hj d hd hdn => by rw [putL_glob _ _ _ _ _ _ rfl]; exact h2 j hj d hd hdn⟩, ?_⟩
    intro i hi j hj; rw [putL_region _ _ _ _ _ _ _ (fun h => hn h.symm)]; exact h3 i hi j hj
  have hread : ∀ done σ n o, I done σ → n.toString ≠ (`Out).toString → σ.cell (addr n o) = s.cell (addr n o) :=
    fun done σ n o h hn => h.1.1 _ rfl (fun _ _ _ _ _ => addr_ne_name _ _ hn)
  obtain ⟨σ', h, hP⟩ := loop_inv (ctxM R b N S) (fM R M S N D b σ) `j S
    [loopN `d D
    [put `Mix [.integer 0] (.decimal "0.0"),
     loopN `i N [put `Mix [.integer 0] (.binary .add mix
       (.binary .mul (loadAt `PZ [.ident `i, .ident `j]) (loadAt `Branch [.ident `b, .ident `i, .ident `d])))],
     put `Out [.ident `b, .ident `j, .ident `d]
       (if opt then .binary .add mix (loadAt `Res [.ident `b, .ident `j, .ident `d])
        else .binary .add (loadAt `Res [.ident `b, .ident `j, .ident `d]) mix)]]
    (fun k σ => I (fun j _ => j < k) σ) hS
    (by simp (config := {decide := Bool.true}) [fM, fA])
    ⟨⟨fun a ha _ => hg a ha, fun _ _ _ _ h => absurd h (Nat.not_lt_zero _)⟩, hz⟩ (by
      intro k σk hk hIk
      let fk := bindIdx { fM R M S N D b σ with memory := σk } `j k
      obtain ⟨σ2, h2, hP2⟩ := loop_inv (ctxM R b N S) fk `d D
        [put `Mix [.integer 0] (.decimal "0.0"),
         loopN `i N [put `Mix [.integer 0] (.binary .add mix
           (.binary .mul (loadAt `PZ [.ident `i, .ident `j]) (loadAt `Branch [.ident `b, .ident `i, .ident `d])))],
         put `Out [.ident `b, .ident `j, .ident `d]
           (if opt then .binary .add mix (loadAt `Res [.ident `b, .ident `j, .ident `d])
            else .binary .add (loadAt `Res [.ident `b, .ident `j, .ident `d]) mix)]
        (fun m σ => I (C k m) σ) hD
        (by simp (config := {decide := Bool.true}) [fk, fM, fA, bindIdx])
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
          obtain ⟨σ2, h2, hI2, ha2⟩ := accum_loop (ctxM R b N S) R b f1 rfl `i `Mix N
            (.binary .mul (loadAt `PZ [.ident `i, .ident `j]) (loadAt `Branch [.ident `b, .ident `i, .ident `d]))
            (fun q => w q k * br q m) (I (C k m)) hN
            (by simp (config := {decide := Bool.true}) [f1, fd, fk, fM, fA, bindIdx]) (fun _ _ => rfl)
            (fun σ c h => hloc _ σ c `Mix 0 h (by name_ne))
            (by
              intro q σ hq hI
              let fq := bindIdx { f1 with memory := σ } `i q
              have hZ := evalL2 fq R rfl b `PZ N S (.ident `i) (.ident `j) q k hq hk _ rfl
                (eval_ident _ _ _ rfl) (eval_ident _ _ _ rfl) (hI.2 q hq k hk)
              have hB := evalG3 fq R rfl `Branch M N D (.ident `b) (.ident `i) (.ident `d) b q m hb hq hm _ rfl
                (eval_ident _ _ _ rfl) (eval_ident _ _ _ rfl) (eval_ident _ _ _ rfl)
                (by rw [show fq.memory = σ from rfl, hread _ σ _ _ hI (by name_ne)]; exact hbr q hq m hm)
              exact eval_fp32_mul fq R rfl _ _ _ _ hZ hB)
            (hloc _ _ _ `Mix 0 hIm (by name_ne)) (putCell_cell_eq _ _ _)
          let f2 : Expr.Frame := { f1 with memory := σ2 }
          have hMx : Expr.eval f2 mix = .ok (.float .fp32 (some (acc N (fun q => w q k * br q m)))) :=
            evalL1 f2 R rfl b `Mix 1 (.integer 0) 0 (by decide) _ rfl (eval_int f2 0 (by decide)) ha2
          have hRs := evalG3 f2 R rfl `Res M S D (.ident `b) (.ident `j) (.ident `d) b k m hb hk hm _ rfl
            (eval_ident _ _ _ rfl) (eval_ident _ _ _ rfl) (eval_ident _ _ _ rfl)
            (by rw [show f2.memory = σ2 from rfl, hread _ σ2 _ _ hI2 (by name_ne)]; exact hres k hk m hm)
          have hV : Expr.eval f2 (if opt then .binary .add mix (loadAt `Res [.ident `b, .ident `j, .ident `d])
              else .binary .add (loadAt `Res [.ident `b, .ident `j, .ident `d]) mix) =
              .ok (.float .fp32 (some (val k m))) := by
            cases opt
            · exact eval_fp32_add f2 R rfl _ _ _ _ hRs hMx
            · exact eval_fp32_add f2 R rfl _ _ _ _ hMx hRs
          have h3 := stepG3 f2 R rfl `Out M S D (.ident `b) (.ident `j) (.ident `d) _ b k m hb hk hm _ rfl
            (eval_ident _ _ _ rfl) (eval_ident _ _ _ rfl) (eval_ident _ _ _ rfl) hV
          have hI := (execStmts_ok_cons (ctxM R b N S) _ _ _ _ ((execStmt_put (ctxM R b N S) _ _ _ _).trans h1)).trans
            ((execStmts_ok_cons (ctxM R b N S) _ _ _ _ h2).trans
            ((execStmts_ok_cons (ctxM R b N S) _ _ _ [] ((execStmt_put (ctxM R b N S) _ _ _ _).trans h3)).trans
              (Exec.execStmts_nil _ _)))
          refine ⟨_, hI, ⟨⟨?_, ?_⟩, ?_⟩⟩
          · intro a ha hn
            rw [putCell_cell_ne _ _ _ _ (hn k hk m hm (Or.inr ⟨rfl, Nat.lt_succ_self _⟩))]
            refine hI2.1.1 a ha (fun j hj d hd hc => hn j hj d hd ?_)
            rcases hc with hc | ⟨h1, h2⟩
            · exact Or.inl hc
            · exact Or.inr ⟨h1, by omega⟩
          · intro j hj d hd hc
            by_cases he : j = k ∧ d = m
            · obtain ⟨rfl, rfl⟩ := he; exact putCell_cell_eq _ _ _
            · rw [putCell_cell_ne _ _ _ _ (fun h => he (off3_inj hd hm (congrArg Addr.offset h)))]
              refine hI2.1.2 j hj d hd ?_
              rcases hc with hc | ⟨h1, h2⟩
              · exact Or.inl hc
              · exact Or.inr ⟨h1, by
                  rcases Nat.lt_succ_iff_lt_or_eq.mp h2 with h3 | h3
                  · exact h3
                  · exact absurd ⟨h1, h3⟩ he⟩
          · intro i hi j hj
            rw [putCell_cell_ne _ _ _ _ (fun h => glob_ne_local _ _ _ _ _ h.symm)]
            exact hI2.2 i hi j hj)
      have hI := (execStmts_ok_cons (ctxM R b N S) _ _ _ [] h2).trans (Exec.execStmts_nil _ _)
      obtain ⟨⟨h1, h2'⟩, h3⟩ := hP2
      refine ⟨_, hI, ⟨⟨fun a ha hn => h1 a ha (fun j hj d hd hc => hn j hj d hd (by
          rcases hc with hc | ⟨rfl, _⟩
          · omega
          · omega)), fun j hj d hd hc => h2' j hj d hd (by
          rcases Nat.lt_succ_iff_lt_or_eq.mp hc with hc | hc
          · exact Or.inl hc
          · exact Or.inr ⟨hc, hd⟩)⟩, h3⟩⟩)
  refine ⟨σ', h, fun a ha hn => hP.1.1 a ha (fun j hj d hd _ => hn j hj d hd trivial),
    fun j hj d hd _ => hP.1.2 j hj d hd hj⟩

/-! ## The whole launch body -/

def matrixFrame (R : RoundingModel) (M S N D b : Nat) (s : DistState) : Expr.Frame :=
  ⟨s, (`b, .integer b) :: matrixTensors M S N D, [`Res, `Branch, `Post, `Tau, `Consts, `Out, `b],
    some (.real R)⟩

theorem matrixCode_eq (opt : Bool) (N S D iters : Nat) : matrixCode opt N S D iters =
    allocN `PZ [N, S] :: allocN `PU [N] :: allocN `PV [S] :: allocN `PAcc [1] ::
    ([initLoop `PZ `PU `Post N S Bool.false, zeroLoop `PV S,
      loopN `step iters [rowLoop `PZ `PU `PV `PAcc N S, colLoop `PZ `PU `PV `PAcc N S],
      weightLoop `PZ `PU `PV N S] ++ [allocN `Mix [1], outLoop opt N S D]) := rfl

theorem depthNames : NormNames `PZ `PU `PV `PAcc `Post :=
  ⟨by decide, by name_ne, by name_ne, by name_ne, by name_ne, by name_ne, by name_ne⟩

theorem depthFrame (R : RoundingModel) (M S N D b : Nat) (σ : DistState) :
    NormFrame R b N S `PZ `PU `PV `PAcc `Post (fA R M S N D b σ) :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

theorem matrix_body (opt : Bool) (R : RoundingModel) (M S N D iters b : Nat) (s : DistState)
    (c₀ c₁ τ : ℝ) (post res br : Nat → Nat → ℝ) (hb : b < M) (hN : N < 2^31)
    (hS : S < 2^31) (hD : D < 2^31) (hI : iters < 2^31)
    (hres : ∀ j < S, ∀ d < D, s.cell (addr `Res (b * (S * D) + j * D + d)) = .of .fp32 (some (res j d)))
    (hbr : ∀ i < N, ∀ d < D, s.cell (addr `Branch (b * (N * D) + i * D + d)) = .of .fp32 (some (br i d)))
    (hpost : ∀ i < N, ∀ j < S, s.cell (addr `Post (i * S + j)) = .of .fp32 (some (post i j)))
    (htau : s.cell (addr `Tau 0) = .of .fp32 (some τ))
    (hc₀ : s.cell (addr `Consts 0) = .of .fp32 (some c₀))
    (hc₁ : s.cell (addr `Consts 1) = .of .fp32 (some c₁)) :
    ∃ after, Exec.execStmts (ctxM R b N S) (matrixFrame R M S N D b s) (matrixCode opt N S D iters) =
        .ok after ∧
      OutInv R s after.memory b S D (outVal opt N S iters c₀ c₁ (fun i j => post i j / τ) res br)
        (fun _ _ => True) := by
  obtain ⟨σ4, h4, hg4, hz4⟩ := norm_run (ctxM R b N S) R b N S `PZ `PU `PV `PAcc `Post depthNames
    Bool.false (fA R M S N D b s) (depthFrame R M S N D b s) (by simp [fA]) (by simp [fA]) (by simp [fA])
    s iters c₀ c₁ τ post hN hS hI (Glob s)
    (fun _ _ _ _ _ h a ha => by rw [putL_glob _ _ _ _ _ _ ha]; exact h a ha) (fun _ h => h) (fun _ _ => rfl) hpost htau hc₀ hc₁
  obtain ⟨σ5, h5, hP⟩ := phase_out opt R M S N D b s σ4 (wt N S iters c₀ c₁ (fun i j => post i j / τ)) res br
    hb hN hS hD hg4 hz4 hres hbr
  have a1 := alloc_step R b (matrixAllocs N S) (matrixFrame R M S N D b s) `PZ [N, S] [⟨N, S⟩, ⟨S, 1⟩] rfl
    (by simp [Expr.denseAxes])
  have a5 := alloc_step R b (matrixAllocs N S) (fA R M S N D b σ4) `Mix [1] [⟨1, 1⟩] rfl
    (by simp [Expr.denseAxes])
  refine ⟨{ fM R M S N D b σ4 with memory := σ5 }, ?_, by simpa [outVal, wt] using hP⟩
  rw [matrixCode_eq]
  refine (execStmts_ok_cons _ _ _ _ _ a1).trans ?_
  refine (execStmts_ok_cons _ _ _ _ _ (alloc_step R b (matrixAllocs N S) _ `PU [N] [⟨N, 1⟩] rfl
    (by simp [Expr.denseAxes]))).trans ?_
  refine (execStmts_ok_cons _ _ _ _ _ (alloc_step R b (matrixAllocs N S) _ `PV [S] [⟨S, 1⟩] rfl
    (by simp [Expr.denseAxes]))).trans ?_
  refine (execStmts_ok_cons _ _ _ _ _ (alloc_step R b (matrixAllocs N S) _ `PAcc [1] [⟨1, 1⟩] rfl
    (by simp [Expr.denseAxes]))).trans ?_
  refine (execStmts_ok_append _ _ _ _ _ h4).trans ?_
  refine (execStmts_ok_cons _ _ _ _ _ a5).trans ?_
  exact (execStmts_ok_cons _ _ _ _ [] h5).trans (Exec.execStmts_nil _ _)

open private runCta from VeriTile.TileLang.Exec.Cta in
/-- CTA `b` of the matrix kernel on the shared executor. Each output cell `(b, j, d)` holds the
stored value of `outVal`, and no other global cell changes. -/
theorem tilelang_matrix (opt : Bool) (R : RoundingModel) (M S N D iters b : Nat) (c₀ c₁ τ : ℝ)
    (post res br : Nat → Nat → ℝ) (s : DistState) (hv : b < M ∧ M ≤ 2^31) (hN : N < 2^31)
    (hS : S < 2^31) (hD : D < 2^31) (hI : iters < 2^31) (hr : 0 < s.numRanks)
    (hres : ∀ j < S, ∀ d < D, s.cell (addr `Res (b * (S * D) + j * D + d)) = .of .fp32 (some (res j d)))
    (hbr : ∀ i < N, ∀ d < D, s.cell (addr `Branch (b * (N * D) + i * D + d)) = .of .fp32 (some (br i d)))
    (hpost : ∀ i < N, ∀ j < S, s.cell (addr `Post (i * S + j)) = .of .fp32 (some (post i j)))
    (htau : s.cell (addr `Tau 0) = .of .fp32 (some τ))
    (hc₀ : s.cell (addr `Consts 0) = .of .fp32 (some c₀))
    (hc₁ : s.cell (addr `Consts 1) = .of .fp32 (some c₁)) :
    ∃ t, (boundMatrix opt M S N D iters).execCta R Ops.supportConservative ⟨0, [b]⟩ s = .ok t ∧
      OutInv R s t b S D (outVal opt N S iters c₀ c₁ (fun i j => post i j / τ) res br) (fun _ _ => True) := by
  obtain ⟨hb, hM⟩ := hv
  obtain ⟨after, hrun, hP⟩ := matrix_body opt R M S N D iters b s c₀ c₁ τ post res br hb hN hS hD hI
    hres hbr hpost htau hc₀ hc₁
  refine ⟨after.memory, ?_, hP⟩
  have hmode : (boundMatrix opt M S N D iters).mode = .tileLang := by cases opt <;> rfl
  unfold Program.execCta
  rw [matrix_prepare opt M S N D iters ⟨by omega, hM⟩, hmode]
  simp [runCta, hr, hb, bind, pure, Except.bind, Except.pure]
  erw [hrun]

/-! ## Bridge to the Triton recurrence -/

theorem acc_eq_sum (n : Nat) (g : Nat → ℝ) : acc n g = ∑ k : Fin n, g k := by
  induction n with
  | zero => simp [acc]
  | succ n ih => rw [acc_succ, ih, Fin.sum_univ_castSucc]; simp

theorem sum_some {n : Nat} (g : Fin n → ℝ) :
    (∑ x : Fin n, ((g x : ℝ) : WithBot ℝ)) = (((∑ x, g x : ℝ)) : WithBot ℝ) :=
  (WithBot.coe_sum _ _).symm

theorem row_data (Z : Tile .real [N, S]) (v : Tile .real [S]) (z : Nat → Nat → ℝ) (vv : Nat → ℝ)
    (hZ : ∀ (i : Fin N) (j : Fin S), Z.data (i, j, ()) = some (z i j))
    (hv : ∀ j : Fin S, v.data (j, ()) = some (vv j)) (i : Fin N) :
    (rowUpdate Z v).data (i, ()) = some (0 - Real.log (∑ j : Fin S, Real.exp (z i j + vv j))) := by
  have e1 : ∀ x, (TileShape.insertAxisIndex [N, S] 1 (i, ()) x).1 = i := fun _ => rfl
  have e2 : ∀ x, (TileShape.insertAxisIndex [N, S] 1 (i, ()) x).2.1 = x := fun _ => rfl
  have e3 : ∀ x, ((TileShape.insertAxisIndex [N, S] 1 (i, ()) x).1 : Nat) = i := fun _ => rfl
  have e4 : ∀ x, ((TileShape.insertAxisIndex [N, S] 1 (i, ()) x).2.1 : Nat) = x := fun _ => rfl
  simp [rowUpdate, e1, e2, e3, e4, hZ, hv]
  exact congrArg some (zero_sub _)

theorem col_data (Z : Tile .real [N, S]) (u : Tile .real [N]) (z : Nat → Nat → ℝ) (uu : Nat → ℝ)
    (hZ : ∀ (i : Fin N) (j : Fin S), Z.data (i, j, ()) = some (z i j))
    (hu : ∀ i : Fin N, u.data (i, ()) = some (uu i)) (j : Fin S) :
    (colUpdate Z u).data (j, ()) = some (0 - Real.log (∑ i : Fin N, Real.exp (z i j + uu i))) := by
  have e1 : ∀ x, (TileShape.insertAxisIndex [N, S] 0 (j, ()) x).2.1 = j := fun _ => rfl
  have e2 : ∀ x, (TileShape.insertAxisIndex [N, S] 0 (j, ()) x).1 = x := fun _ => rfl
  have e3 : ∀ x, ((TileShape.insertAxisIndex [N, S] 0 (j, ()) x).2.1 : Nat) = j := fun _ => rfl
  have e4 : ∀ x, ((TileShape.insertAxisIndex [N, S] 0 (j, ()) x).1 : Nat) = x := fun _ => rfl
  simp [colUpdate, e1, e2, e3, e4, hZ, hu]
  exact congrArg some (zero_sub _)

theorem ex_base (x : ℝ) : ex (1 / Real.log 2) x = Real.exp x := exp_eq x

theorem rowU_eq (S : Nat) (z : Nat → Nat → ℝ) (v : Nat → ℝ) (i : Nat) :
    rowU S (1 / Real.log 2) (Real.log 2) z v i = 0 - Real.log (∑ j : Fin S, Real.exp (z i j + v j)) := by
  simp only [rowU, lg, log_eq, acc_eq_sum, ex_base]

theorem colV_eq (N : Nat) (z : Nat → Nat → ℝ) (u : Nat → ℝ) (j : Nat) :
    colV N (1 / Real.log 2) (Real.log 2) z u j = 0 - Real.log (∑ i : Fin N, Real.exp (z i j + u i)) := by
  simp only [colV, lg, log_eq, acc_eq_sum, ex_base]

theorem iter_data (Z : Tile .real [N, S]) (z : Nat → Nat → ℝ)
    (hZ : ∀ (i : Fin N) (j : Fin S), Z.data (i, j, ()) = some (z i j)) (k : Nat) :
    (∀ i : Fin N, (iterates Z k).1.data (i, ()) = some ((uv N S (1 / Real.log 2) (Real.log 2) z k).1 i)) ∧
    (∀ j : Fin S, (iterates Z k).2.data (j, ()) = some ((uv N S (1 / Real.log 2) (Real.log 2) z k).2 j)) := by
  induction k with
  | zero => exact ⟨fun _ => rfl, fun _ => rfl⟩
  | succ k ih =>
    have hr := row_data Z (iterates Z k).2 z _ hZ ih.2
    refine ⟨fun i => by rw [iterates, hr i, uv]; simp only; rw [rowU_eq], fun j => ?_⟩
    rw [iterates, uv]
    simp only
    rw [col_data Z _ z (rowU S (1 / Real.log 2) (Real.log 2) z (uv N S (1 / Real.log 2) (Real.log 2) z k).2) hZ
      (fun i => by rw [hr i, rowU_eq]), colV_eq]

theorem weights_data (Z : Tile .real [N, S]) (z : Nat → Nat → ℝ)
    (hZ : ∀ (i : Fin N) (j : Fin S), Z.data (i, j, ()) = some (z i j)) (k : Nat) (i : Fin N) (j : Fin S) :
    (weights Z k).data (i, j, ()) = some (wt N S k (1 / Real.log 2) (Real.log 2) z i j) := by
  have h := iter_data Z z hZ k
  have e : wt N S k (1 / Real.log 2) (Real.log 2) z i j = Real.exp (z i j +
      (uv N S (1 / Real.log 2) (Real.log 2) z k).1 i + (uv N S (1 / Real.log 2) (Real.log 2) z k).2 j) :=
    ex_base _
  rw [e]
  simp [weights, hZ, h.1, h.2]

theorem fin_pair (idx : Fin (S * D)) : finProdFinEquiv (idx.divNat, idx.modNat) = idx := by
  have : (idx.divNat, idx.modNat) = finProdFinEquiv.symm idx := rfl
  rw [this, Equiv.apply_symm_apply]

theorem out_data (xs : Fin (S * D) → ℝ) (W : Tile .real [N, S]) (w : Nat → Nat → ℝ)
    (hW : ∀ (i : Fin N) (j : Fin S), W.data (i, j, ()) = some (w i j)) (ys : Fin (N * D) → ℝ)
    (idx : Fin (S * D)) :
    ((Tile.bop WithBot.realAdd (.consSame (.consSame .nil)) (matrixTile xs)
        (Tile.dot [] (Tile.transpose [] W) (matrixTile ys))).data (matrixIndex idx)).unbotD 0 =
      xs idx + ∑ e : Fin N, w e idx.divNat * ys (finProdFinEquiv (e, idx.modNat)) := by
  have hd := tile_dot_data S N D (Tile.transpose [] W) (matrixTile ys) idx.divNat idx.modNat
    (fun e => w e idx.divNat) (fun e => ys (finProdFinEquiv (e, idx.modNat)))
    (fun e => by rw [Tile.transpose_nil_data, hW]) (fun e => rfl)
  simp only [matrixIndex] at hd ⊢
  simp [matrixTile, fin_pair]
  erw [hd]
  rfl

theorem idx_lt {j d S D : Nat} (hj : j < S) (hd : d < D) : j * D + d < S * D :=
  calc j * D + d < (j + 1) * D := by rw [Nat.succ_mul]; omega
    _ ≤ S * D := Nat.mul_le_mul_right _ hj

theorem fin_val (i : Fin (S * D)) : (i.divNat : Nat) * D + i.modNat = i := by
  simpa [matrixIndex] using matrixIndex_address i

/-- Under exact reals, log2(e) in `Consts[0]` and ln 2 in `Consts[1]`, each TileLang output
cell of the matrix kernel equals the Triton output of the original or the optimized kernel. -/
theorem matrix_cross_frontend (opt : Bool) (M S N D iters : Nat) (tau : ℝ) (s : BlockState)
    (d : DistState) (hv : s.pid < M ∧ M ≤ 2^31) (hN : N < 2^31) (hS : S < 2^31) (hD : D < 2^31)
    (hI : iters < 2^31) (hr : 0 < d.numRanks)
    (hres : ∀ i : Fin (S * D), d.cell (addr `Res (s.pid * (S * D) + i)) =
      .of .fp32 (some (s.readMem "res_mix" (s.pid * (S * D) + i))))
    (hbr : ∀ i : Fin (N * D), d.cell (addr `Branch (s.pid * (N * D) + i)) =
      .of .fp32 (some (s.readMem "branch_out" (s.pid * (N * D) + i))))
    (hpost : ∀ i : Fin (N * S), d.cell (addr `Post i) = .of .fp32 (some (s.readMem "h_post" i)))
    (htau : d.cell (addr `Tau 0) = .of .fp32 (some tau))
    (hc₀ : d.cell (addr `Consts 0) = .of .fp32 (some (1 / Real.log 2)))
    (hc₁ : d.cell (addr `Consts 1) = .of .fp32 (some (Real.log 2))) :
    ∃ t u, exec (if opt then
        Kernels.matrixOptimizedKernel "res_mix" "branch_out" "h_post" "out" S N D iters tau
      else Kernels.matrixOriginal S N D iters tau) s = some t ∧
      (boundMatrix opt M S N D iters).execCta .triv Ops.supportConservative ⟨0, [s.pid]⟩ d = .ok u ∧
      ∀ i : Fin (S * D), u.cell (addr `Out (s.pid * (S * D) + i)) =
        .of .fp32 (some (t.readMem "out" (s.pid * (S * D) + i))) := by
  let xs : Fin (S * D) → ℝ := fun i => s.readMem "res_mix" (s.pid * (S * D) + i.val)
  let ys : Fin (N * D) → ℝ := fun i => s.readMem "branch_out" (s.pid * (N * D) + i.val)
  let zs : Fin (N * S) → ℝ := fun i => s.readMem "h_post" (0 + i.val)
  obtain ⟨t, ht, hval, _⟩ := MatrixCorrect.matrix_region_run opt S N D iters tau s xs ys zs
    (fun _ => rfl) (fun _ => rfl) (fun _ => rfl)
  let post : Nat → Nat → ℝ := fun i j => s.readMem "h_post" (i * S + j)
  let res : Nat → Nat → ℝ := fun j e => s.readMem "res_mix" (s.pid * (S * D) + (j * D + e))
  let br : Nat → Nat → ℝ := fun i e => s.readMem "branch_out" (s.pid * (N * D) + (i * D + e))
  obtain ⟨u, hu, hout⟩ := tilelang_matrix opt .triv M S N D iters s.pid (1 / Real.log 2) (Real.log 2) tau
    post res br d hv hN hS hD hI hr
    (fun j hj e he => by rw [Nat.add_assoc]; exact hres ⟨j * D + e, idx_lt hj he⟩)
    (fun i hi e he => by rw [Nat.add_assoc]; exact hbr ⟨i * D + e, idx_lt hi he⟩)
    (fun i hi j hj => hpost ⟨i * S + j, idx_lt hi hj⟩) htau hc₀ hc₁
  refine ⟨t, u, ht, hu, fun i => ?_⟩
  have e : s.pid * (S * D) + i.val = s.pid * (S * D) + i.divNat.val * D + i.modNat.val := by
    rw [Nat.add_assoc, fin_val]
  have hZ : ∀ (a : Fin N) (b : Fin S), (scale (matrixTile zs) tau).data (a, b, ()) = some (post a b / tau) := by
    intro a b
    have h : 0 + (finProdFinEquiv (a, b)).val = a.val * S + b.val := by
      rw [finProdFinEquiv_apply_val]; simp only; ring
    simp only [scale, matrixTile, Tile.bop_data]
    show ((zs (finProdFinEquiv (a, b)) / tau : ℝ) : WithBot ℝ) = _
    simp only [zs, h]; rfl
  rw [e, hout.2 _ i.divNat.isLt _ i.modNat.isLt trivial, ← e, hval i,
    out_data xs _ _ (weights_data _ (fun a b => post a b / tau) hZ iters) ys i, RoundingModel.triv_round]
  have hx : res i.divNat i.modNat = xs i := by
    show s.readMem _ (_ + (_ * D + _)) = s.readMem _ (_ + i.val); rw [fin_val]
  have hy : ∀ e : Fin N, ys (finProdFinEquiv (e, i.modNat)) = br e i.modNat := by
    intro e
    show s.readMem _ (_ + (finProdFinEquiv (e, i.modNat)).val) = s.readMem _ (_ + (e.val * D + i.modNat.val))
    rw [finProdFinEquiv_apply_val]; congr 2; simp only; ring
  simp only [hy, outVal, acc_eq_sum, hx, id]
  cases opt
  · rfl
  · simp only [if_true]; rw [add_comm]

/-- The GPU control: zero in place of log2(e) gives the weight one in every cell, so each
output cell holds the residual plus the column sum of the branch. -/
theorem matrix_wrong_base (opt : Bool) (R : RoundingModel) (M S N D iters b : Nat) (c₁ τ : ℝ)
    (post res br : Nat → Nat → ℝ) (s : DistState) (hv : b < M ∧ M ≤ 2^31) (hN : N < 2^31)
    (hS : S < 2^31) (hD : D < 2^31) (hI : iters < 2^31) (hr : 0 < s.numRanks)
    (hres : ∀ j < S, ∀ d < D, s.cell (addr `Res (b * (S * D) + j * D + d)) = .of .fp32 (some (res j d)))
    (hbr : ∀ i < N, ∀ d < D, s.cell (addr `Branch (b * (N * D) + i * D + d)) = .of .fp32 (some (br i d)))
    (hpost : ∀ i < N, ∀ j < S, s.cell (addr `Post (i * S + j)) = .of .fp32 (some (post i j)))
    (htau : s.cell (addr `Tau 0) = .of .fp32 (some τ))
    (hc₀ : s.cell (addr `Consts 0) = .of .fp32 (some 0))
    (hc₁ : s.cell (addr `Consts 1) = .of .fp32 (some c₁)) :
    ∃ t, (boundMatrix opt M S N D iters).execCta R Ops.supportConservative ⟨0, [b]⟩ s = .ok t ∧
      ∀ j < S, ∀ d < D, t.cell (addr `Out (b * (S * D) + j * D + d)) =
        .of .fp32 (some (R.round .fp32 (res j d + ∑ i : Fin N, br i d))) := by
  obtain ⟨t, ht, hP⟩ := tilelang_matrix opt R M S N D iters b 0 c₁ τ post res br s hv hN hS hD hI hr
    hres hbr hpost htau hc₀ hc₁
  refine ⟨t, ht, fun j hj d hd => ?_⟩
  rw [hP.2 j hj d hd trivial]
  have hw : ∀ i, wt N S iters 0 c₁ (fun i j => post i j / τ) i j = 1 := fun i => by simp [wt, ex]
  cases opt
  · simp [outVal, hw, acc_eq_sum]
  · simp [outVal, hw, acc_eq_sum, add_comm]

-- The optimized entry cannot be used as the original scalar or matrix program.
example (matrix : Bool) : src matrix Bool.true ≠
    patternFor matrix Bool.false := by
  cases matrix <;> intro h <;>
    have he := congrArg (fun p => match p.definition with
      | .direct f => f.name | _ => Lean.Name.anonymous) h
  · exact (by decide : (`scalarOptimized : Lean.Name) ≠ `scalarKernel) he
  · exact (by decide : (`matrixOptimized : Lean.Name) ≠ `matrixKernel) he

#guard_msgs (drop info) in
#auditModuleAxioms
end
end VeriTile.Bench.TileLang.Examples.HyperConnectionsDepth
