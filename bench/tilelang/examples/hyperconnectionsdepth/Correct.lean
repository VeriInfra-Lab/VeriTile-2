import bench.tilelang.examples.hyperconnectionsdepth.Kernels
import bench.tilelang.examples.hyperconnectionsdepth.Sinkhorn
import bench.examples.HyperConnectionsDepth.RealCorrect
import bench.tilelang.examples.hyperconnectionsdepth.Steps

/-! Depth. The scalar endpoint runs the bound source on the shared executor.
The matrix endpoint still checks the entire quotation against the serial loop
pattern before interpreting the two local reductions and the terminal
transposed dot. -/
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
  cases opt <;> simp (config := {decide := Bool.true}) [boundScalar, h1, h2, h3, tensorsAt,
    n1, n2, n3, n4, n5, n6, n7, n8, n9, n10, Exec.region,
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

/-! ## Matrix endpoint (proof on hand model) -/

def matrixRow (p : Program) (opt : Bool) (S N D iters : Nat) (tau : ℝ)
    (res : Fin (S * D) → ℝ) (branch : Fin (N * D) → ℝ) (post : Fin (N * S) → ℝ) :
    Option (Fin (S * D) → ℝ) := do
  guard (p = patternFor Bool.true opt)
  let w := Sinkhorn.normalize Bool.false (matrixTile post) tau iters
  let y := Tile.dot [] (Tile.transpose [] w) (matrixTile branch)
  return fun j =>
    let x := (matrixTile res).data (matrixIndex j)
    let z := y.data (matrixIndex j)
    (if opt then WithBot.realAdd z x else WithBot.realAdd x z).unbotD 0

private theorem commute (x y : WithBot ℝ) : WithBot.realAdd x y = WithBot.realAdd y x := by
  cases x <;> cases y <;> try rfl
  rename_i a b
  exact congrArg some (add_comm a b)

theorem matrix_cross_frontend (opt : Bool) (S N D iters : Nat) (tau : ℝ)
    (s : BlockState) (xs : Fin (S * D) → ℝ) (ys : Fin (N * D) → ℝ) (zs : Fin (N * S) → ℝ)
    (hx : ∀ i, s.readMem "res_mix" (s.pid * (S * D) + i.val) = xs i)
    (hy : ∀ i, s.readMem "branch_out" (s.pid * (N * D) + i.val) = ys i)
    (hz : ∀ i, s.readMem "h_post" (0 + i.val) = zs i) :
    ∃ t, exec (if opt then
        Kernels.matrixOptimizedKernel "res_mix" "branch_out" "h_post" "out" S N D iters tau
      else Kernels.matrixOriginal S N D iters tau) s = some t ∧
      matrixRow (src Bool.true opt) opt S N D iters tau xs ys zs =
        some (fun j => t.readMem "out" (s.pid * (S * D) + j.val)) := by
  obtain ⟨t, ht, hv, _⟩ := MatrixCorrect.matrix_region_run opt S N D iters tau s xs ys zs hx hy hz
  refine ⟨t, ht, ?_⟩
  simp only [matrixRow, pinned, guard, if_pos, normalize_eq, Option.bind_eq_bind, Option.bind,
    pure, hv]
  congr 1
  funext j
  split
  · rw [commute]; rfl
  · rfl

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
