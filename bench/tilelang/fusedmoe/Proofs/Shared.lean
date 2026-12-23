import bench.tilelang.fusedmoe.Proofs.AstExec

/-! # AST-Driven Correctness Proofs for TileLang Shared Fused MoE (`#192`)

Proves end-to-end real-semantics correctness of `moeForwardSharedStage1Program` and
`moeForwardSharedStage2Program` (`Kernels.lean`) directly through the AST executor
`AstExec.execProgramGridSwizzled` (`T.use_swizzle(10)`) and arbitrary `Nodup` covering
CTA schedules, against `Contract.sharedMoEStage1Spec`, `Contract.sharedMoEStage2Spec`,
and `Contract.sharedMoESpec`, for all admitted shapes, block sizes, thread counts,
`num_stages`, and storage dtypes (`MoEDType`: `fp16`, `bf16`, `fp32`), with full global
frame preservation. -/
namespace VeriTile.Bench.TileLang.FusedMoE.Shared

open Lean BigOperators
open VeriTile.Dist VeriTile.Triton VeriTile.TileLang VeriTile.TileLang.Ops
open VeriTile.TileLang.Expr VeriTile.TileLang.UseSwizzle
open VeriTile.Bench.TileLang.FusedMoE VeriTile.Bench.TileLang.FusedMoE.Contract
open VeriTile.Bench.TileLang.FusedMoE.AstExec

noncomputable section
set_option maxHeartbeats 2000000

/-! ## 1. Arithmetic & `Expr.eval` Helpers (Reused by Shared & Routed) -/

theorem tile_lt_prod {a b n m : Nat} (ha : a < n) (hb : b < m) :
    a * m + b < n * m := by
  have h1 : (a + 1) * m ≤ n * m := Nat.mul_le_mul_right m ha
  rw [Nat.add_mul, Nat.one_mul] at h1
  omega

theorem mul_lt_prod_of_lt {a n m : Nat} (ha : a < n) (hm : 0 < m) :
    a * m < n * m :=
  Nat.mul_lt_mul_of_pos_right ha hm

theorem regName_ne {a b : Name} (h : a.toString ≠ b.toString) :
    (⟨a.toString⟩ : RegionName) ≠ ⟨b.toString⟩ :=
  fun heq => h (congrArg VeriTile.Triton.Region.name heq)

theorem ofScientific_1_0 : (OfScientific.ofScientific 10 true 1 : ℝ) = 1 := by
  norm_num [OfScientific.ofScientific]

theorem eval_integer (f : Expr.Frame) {n : Nat} (hn : n < 2^31) :
    Expr.eval f (.integer n) = .ok (.integer n) := by
  have hn' : n < 2147483648 := by omega
  simp [Expr.eval, hn', bind, Except.bind, pure, Except.pure]

theorem eval_ident (f : Expr.Frame) {n : Name} {v : Expr.Scalar}
    (h : f.names.lookup n = some v) :
    Expr.eval f (.ident n) = .ok v := by
  simp [Expr.eval, h]; rfl

theorem swizzle10_ofArgs :
    SwizzleConfig.ofCall? (swizzleCallOfArgs [.pos (.integer 10)]) = some ⟨10, .row, true⟩ := by
  decide

theorem execAlloc_2d (cta : Cta) (dimEnv : List (Name × Nat)) (ef : ExecFrame)
    (name : Name) (isShared : Bool) (r c : Nat) (dtVal : Value) (dt : TileDType) (i64 : Bool)
    (hdt : evalTileDType dtVal = .ok (dt, i64)) :
    execAlloc cta dimEnv ef name isShared
      [.pos (.tuple [.integer r, .integer c]), .keyword `dtype dtVal] =
    .ok {
      frame := { ef.frame with
        names := (name, .region ⟨if isShared then sharedAddr cta name 0 else fragAddr cta name 0,
          denseAxes [r, c], dt, i64⟩) :: ef.frame.names,
        fixed := name :: ef.frame.fixed }
      allocShapes := (name, [r, c]) :: ef.allocShapes
    } := by
  simp [execAlloc, posArgs, findKwArg, evalShape, evalNatVal, hdt, bind, Except.bind, pure, Except.pure]

theorem execInvoke_swizzle10 (R : RoundingModel) (cta : Cta) (ef : ExecFrame) :
    execInvoke R cta ef `T.use_swizzle [.pos (.integer 10)] = .ok ef := by
  simp [execInvoke, swizzle10_ofArgs]; rfl

theorem execInvoke_clear_ok (R : RoundingModel) (cta : Cta) (ef : ExecFrame)
    (buf : Name) (reg : Expr.Region) (σ' : DistState)
    (hlk : lookupBuf ef.frame buf = .ok reg)
    (hrun : (clearContract (.cta cta) reg).run ef.frame.memory = some σ') :
    execInvoke R cta ef `T.clear [.pos (.ident buf)] =
      .ok { ef with frame := { ef.frame with memory := σ' } } := by
  simp [execInvoke, Exec.applyContract, posArgs, hlk, hrun, bind, Except.bind, pure, Except.pure]

theorem execInvoke_copy_origin2d_load (R : RoundingModel) (cta : Cta) (ef : ExecFrame)
    (srcName dstName : Name) (e0 e1 : Value) (r0 c0 : Nat)
    (srcBuf dstReg : Expr.Region) (rows cols sRows sCols : Nat) (σ' : DistState)
    (hlkS : lookupBuf ef.frame srcName = .ok srcBuf)
    (hlkD : lookupBuf ef.frame dstName = .ok dstReg)
    (hSAx : srcBuf.axes = denseAxes [sRows, sCols])
    (hDAx : dstReg.axes = denseAxes [rows, cols])
    (he0 : Expr.eval ef.frame e0 = .ok (.integer r0))
    (he1 : Expr.eval ef.frame e1 = .ok (.integer c0))
    (hrun : (copyContract R (.cta cta)
        { srcBuf with
          base := { srcBuf.base with offset := srcBuf.base.offset + r0 * sCols + c0 },
          axes := [⟨rows, sCols⟩, ⟨cols, 1⟩] } dstReg).run ef.frame.memory = some σ') :
    execInvoke R cta ef `T.copy
      [.pos (.index srcName [.atIndex e0, .atIndex e1]), .pos (.ident dstName)] =
      .ok { ef with frame := { ef.frame with memory := σ' } } := by
  simp [execInvoke, Exec.applyContract, posArgs, resolveCopyRegions, allPointIndices, resolveOriginRegion,
    evalNonnegInt, scalarToInt, hlkS, hlkD, hSAx, hDAx, Region.extents, denseAxes,
    he0, he1, hrun, bind, Except.bind, pure, Except.pure]

theorem execInvoke_copy_origin2d_store (R : RoundingModel) (cta : Cta) (ef : ExecFrame)
    (srcName dstName : Name) (e0 e1 : Value) (r0 c0 : Nat)
    (srcReg dstBuf : Expr.Region) (rows cols dRows dCols : Nat) (σ' : DistState)
    (hlkS : lookupBuf ef.frame srcName = .ok srcReg)
    (hlkD : lookupBuf ef.frame dstName = .ok dstBuf)
    (hSAx : srcReg.axes = denseAxes [rows, cols])
    (hDAx : dstBuf.axes = denseAxes [dRows, dCols])
    (he0 : Expr.eval ef.frame e0 = .ok (.integer r0))
    (he1 : Expr.eval ef.frame e1 = .ok (.integer c0))
    (hrun : (copyContract R (.cta cta) srcReg
        { dstBuf with
          base := { dstBuf.base with offset := dstBuf.base.offset + r0 * dCols + c0 },
          axes := [⟨rows, dCols⟩, ⟨cols, 1⟩] }).run ef.frame.memory = some σ') :
    execInvoke R cta ef `T.copy
      [.pos (.ident srcName), .pos (.index dstName [.atIndex e0, .atIndex e1])] =
      .ok { ef with frame := { ef.frame with memory := σ' } } := by
  simp [execInvoke, Exec.applyContract, posArgs, resolveCopyRegions, allPointIndices, resolveOriginRegion,
    evalNonnegInt, scalarToInt, hlkS, hlkD, hSAx, hDAx, Region.extents, denseAxes,
    he0, he1, hrun, bind, Except.bind, pure, Except.pure]

theorem execInvoke_gemm_transB_ok (R : RoundingModel) (cta : Cta) (ef : ExecFrame)
    (aName bName cName : Name) (regA regB regC : Expr.Region)
    (allocA allocB allocC : List Nat) (σ' : DistState)
    (hlkA : lookupBuf ef.frame aName = .ok regA)
    (hlkB : lookupBuf ef.frame bName = .ok regB)
    (hlkC : lookupBuf ef.frame cName = .ok regC)
    (hshA : ef.allocShapes.lookup aName = some allocA)
    (hshB : ef.allocShapes.lookup bName = some allocB)
    (hshC : ef.allocShapes.lookup cName = some allocC)
    (hrun : (gemmContract supportConservative (.cta cta) regA regB regC
        allocA allocB allocC false true false).run ef.frame.memory = some σ') :
    execInvoke R cta ef `T.gemm
      [.pos (.ident aName), .pos (.ident bName), .pos (.ident cName),
       .keyword `transpose_B (.boolean true)] =
      .ok { ef with frame := { ef.frame with memory := σ' } } := by
  simp [execInvoke, Exec.applyContract, posArgs, findKwArg, boolKwArg, hlkA, hlkB, hlkC, hshA, hshB, hshC, hrun,
    bind, Except.bind, pure, Except.pure]

open private binary intOf signed int32 from VeriTile.TileLang.DSL.Expr in
theorem eval_mul_nat (f : Expr.Frame) {e₁ e₂ : Value} {a b : Nat}
    (h1 : Expr.eval f e₁ = .ok (.integer a))
    (h2 : Expr.eval f e₂ = .ok (.integer b))
    (hab : a * b < 2^31) :
    Expr.eval f (.binary .mul e₁ e₂) = .ok (.integer (a * b)) := by
  have hlo : -(2 : Int)^31 ≤ (a : Int) * (b : Int) := by omega
  have hhi : (a : Int) * (b : Int) < (2 : Int)^31 := by
    have : ((a * b : Nat) : Int) < (2 : Int)^31 := by omega
    simpa [Int.natCast_mul] using this
  simp only [Expr.eval, h1, h2, bind, Except.bind, pure, Except.pure,
    binary, intOf, signed, int32, Bool.false_or, Bool.false_eq_true, ↓reduceIte,
    hlo, hhi, decide_true, Bool.and_self]

open private binary intOf signed int32 from VeriTile.TileLang.DSL.Expr in
theorem eval_add_int (f : Expr.Frame) {e₁ e₂ : Value} {a b : Int}
    (h1 : Expr.eval f e₁ = .ok (.integer a))
    (h2 : Expr.eval f e₂ = .ok (.integer b))
    (hlo : -(2 : Int)^31 ≤ a + b) (hhi : a + b < (2 : Int)^31) :
    Expr.eval f (.binary .add e₁ e₂) = .ok (.integer (a + b)) := by
  simp only [Expr.eval, h1, h2, bind, Except.bind, pure, Except.pure,
    binary, intOf, signed, int32, Bool.false_or, Bool.false_eq_true, ↓reduceIte,
    hlo, hhi, decide_true, Bool.and_self]

open private binary intOf signed int32 from VeriTile.TileLang.DSL.Expr in
theorem eval_sub_int (f : Expr.Frame) {e₁ e₂ : Value} {a b : Int}
    (h1 : Expr.eval f e₁ = .ok (.integer a))
    (h2 : Expr.eval f e₂ = .ok (.integer b))
    (hlo : -(2 : Int)^31 ≤ a - b) (hhi : a - b < (2 : Int)^31) :
    Expr.eval f (.binary .sub e₁ e₂) = .ok (.integer (a - b)) := by
  simp only [Expr.eval, h1, h2, bind, Except.bind, pure, Except.pure,
    binary, intOf, signed, int32, Bool.false_or, Bool.false_eq_true, ↓reduceIte,
    hlo, hhi, decide_true, Bool.and_self]

open private binary intOf from VeriTile.TileLang.DSL.Expr in
theorem eval_lt_int (f : Expr.Frame) {e₁ e₂ : Value} {a b : Int}
    (h1 : Expr.eval f e₁ = .ok (.integer a))
    (h2 : Expr.eval f e₂ = .ok (.integer b)) :
    Expr.eval f (.binary .lt e₁ e₂) = .ok (.boolean (decide (a < b))) := by
  simp only [Expr.eval, h1, h2, bind, Except.bind, pure, Except.pure, binary, intOf]

open private extreme intOf signed int32 from VeriTile.TileLang.DSL.Expr in
theorem eval_min_int (f : Expr.Frame) {e₁ e₂ : Value} {a b : Int}
    (h1 : Expr.eval f e₁ = .ok (.integer a))
    (h2 : Expr.eval f e₂ = .ok (.integer b))
    (hlo : -(2 : Int)^31 ≤ min a b) (hhi : min a b < (2 : Int)^31) :
    Expr.eval f (.call `T.min [.pos e₁, .pos e₂]) = .ok (.integer (min a b)) := by
  simp only [Expr.eval, h1, h2, bind, Except.bind, pure, Except.pure,
    extreme, intOf, signed, int32, Bool.false_or, Bool.false_eq_true, ↓reduceIte,
    hlo, hhi, decide_true, Bool.and_self]

open private extreme intOf signed int32 from VeriTile.TileLang.DSL.Expr in
theorem eval_max_int (f : Expr.Frame) {e₁ e₂ : Value} {a b : Int}
    (h1 : Expr.eval f e₁ = .ok (.integer a))
    (h2 : Expr.eval f e₂ = .ok (.integer b))
    (hlo : -(2 : Int)^31 ≤ max a b) (hhi : max a b < (2 : Int)^31) :
    Expr.eval f (.call `T.max [.pos e₁, .pos e₂]) = .ok (.integer (max a b)) := by
  simp only [Expr.eval, h1, h2, bind, Except.bind, pure, Except.pure,
    extreme, intOf, signed, int32, Bool.false_or, Bool.false_eq_true, ↓reduceIte,
    hlo, hhi, decide_true, Bool.and_self]

/-! ## 2. Reusable SiLU + Mul `T.Parallel` Loop Lemma (Shared & Routed Stage 1) -/

/-- The exact two-statement `T.Parallel` SiLU + Mul body after `Program.bind` (identical in
`moeForwardSharedStage1Program` and `moeForwardRoutedStage1Program`). -/
def siluMulBody : List Statement :=
  [ .assign (.index `gate_logits_local [.atIndex (.ident `i), .atIndex (.ident `j)])
      (.binary .mul
        (.index `gate_logits_local [.atIndex (.ident `i), .atIndex (.ident `j)])
        (.binary .div (.decimal "1.0")
          (.binary .add (.decimal "1.0")
            (.call `T.exp2 [.pos (.binary .mul
              (.neg (.index `gate_logits_local [.atIndex (.ident `i), .atIndex (.ident `j)]))
              (.decimal "1.44269504"))])))),
    .assign (.index `up_logits_local [.atIndex (.ident `i), .atIndex (.ident `j)])
      (.binary .mul
        (.index `up_logits_local [.atIndex (.ident `i), .atIndex (.ident `j)])
        (.index `gate_logits_local [.atIndex (.ident `i), .atIndex (.ident `j)])) ]

open private read floats floatOfTile from VeriTile.TileLang.DSL.Expr in
private theorem read_fp32_cell (f : Expr.Frame) (p : Addr) (v : ℝ)
    (hfl : f.floats = some (Expr.Floats.real .triv))
    (hcell : f.memory.cell p = ⟨.fp32, some v⟩) :
    read f ⟨p, [], .fp32, false⟩ = .ok (.float .fp32 (some v)) := by
  rcases f with ⟨mem, names, fixed, fl⟩
  dsimp only at hfl hcell
  subst hfl
  have hread : ∀ (fr : Expr.Frame) (r : Expr.Region), read fr r = (do
      unless r.axes.isEmpty do throw "vector-valued slice load is unsupported"
      let cell := fr.memory.cell r.base
      match r.dtype with
      | .int =>
        let some i := cell.readAs .int | throw "buffer cell is not an integer"
        return if r.int64 then .int64 (Int64.ofInt i).toInt else .integer ((Int32.ofInt i).toInt)
      | .bool =>
        let some b := cell.readAs .bool | throw "buffer cell is not boolean"
        return .boolean b
      | t =>
        let some d := floatOfTile t | throw "unsupported buffer element dtype"
        let _ ← floats fr
        let some v := cell.readAs d.toTileDType | throw "buffer cell does not hold the buffer dtype"
        return .float d (d.toWithBot v)) := fun _ _ => rfl
  rw [hread]
  dsimp only [List.isEmpty, floatOfTile, floats, bind, Except.bind, pure, Except.pure,
    FloatDType.toTileDType]
  rw [hcell]
  rfl

open private assign lookupView binary integer negate unary floats floatBinary floatPair
  target wider castTo floatOfTile scientific from VeriTile.TileLang.DSL.Expr in
/-- Single `(i, j)` iteration of `siluMulBody` via `Expr.step`: transforms `gate_logits_local[i, j]`
to `siluExp2 g` and `up_logits_local[i, j]` to `u * siluExp2 g`, preserving all other cells. -/
theorem execStmts_siluMul_iter (cta : Cta) (dimEnv : List (Name × Nat))
    (bt bde i j : Nat) (hi : i < bt) (hj : j < bde)
    (g u : ℝ) (ef : ExecFrame)
    (hfl : ef.frame.floats = some (Expr.Floats.real .triv))
    (hni : ef.frame.names.lookup `i = some (.integer i))
    (hnj : ef.frame.names.lookup `j = some (.integer j))
    (hng : ef.frame.names.lookup `gate_logits_local =
      some (.region ⟨fragAddr cta `gate_logits_local 0, denseAxes [bt, bde], .fp32, false⟩))
    (hnu : ef.frame.names.lookup `up_logits_local =
      some (.region ⟨fragAddr cta `up_logits_local 0, denseAxes [bt, bde], .fp32, false⟩))
    (hcellG : ef.frame.memory.cell (fragAddr cta `gate_logits_local (i * bde + j)) = ⟨.fp32, some g⟩)
    (hcellU : ef.frame.memory.cell (fragAddr cta `up_logits_local (i * bde + j)) = ⟨.fp32, some u⟩) :
    ∃ ef', execStmts .triv cta dimEnv ef siluMulBody = .ok ef' ∧
      ef'.frame.names = ef.frame.names ∧
      ef'.frame.fixed = ef.frame.fixed ∧
      ef'.frame.floats = ef.frame.floats ∧
      ef'.allocShapes = ef.allocShapes ∧
      ef'.frame.memory =
        (ef.frame.memory.putCell (fragAddr cta `gate_logits_local (i * bde + j))
          ⟨.fp32, some (siluExp2 g)⟩).putCell
          (fragAddr cta `up_logits_local (i * bde + j))
          ⟨.fp32, some (u * siluExp2 g)⟩ := by
  let rG : Expr.Region := ⟨fragAddr cta `gate_logits_local 0, denseAxes [bt, bde], .fp32, false⟩
  let rU : Expr.Region := ⟨fragAddr cta `up_logits_local 0, denseAxes [bt, bde], .fp32, false⟩
  have hneGU : fragAddr cta `up_logits_local (i * bde + j) ≠
      fragAddr cta `gate_logits_local (i * bde + j) :=
    frag_ne_of_region VeriTile.TileLang.DSL.atomicName_toString_ne
  have hselG : rG.select [.point (i : Int), .point (j : Int)] =
      .ok ⟨fragAddr cta `gate_logits_local (i * bde + j), [], .fp32, false⟩ := by
    have h := (select_points (v := rG) (idx := [i, j])).2
      ⟨by simp [rG, Region.extents, denseAxes, inBounds, hi, hj], rfl⟩
    simpa [rG, dense2_addrAt, fragAddr] using h
  have hselU : rU.select [.point (i : Int), .point (j : Int)] =
      .ok ⟨fragAddr cta `up_logits_local (i * bde + j), [], .fp32, false⟩ := by
    have h := (select_points (v := rU) (idx := [i, j])).2
      ⟨by simp [rU, Region.extents, denseAxes, inBounds, hi, hj], rfl⟩
    simpa [rU, dense2_addrAt, fragAddr] using h
  have hsci10_eq : scientific "1.0" = some (10, true, 1) := by decide
  have hsciSc_eq : scientific "1.44269504" = some (144269504, true, 8) := by decide
  have hsci10 : Expr.eval ef.frame (.decimal "1.0") = .ok (.float .real (some 1)) := by
    simp only [Expr.eval, floats, hfl, hsci10_eq, bind, Except.bind, pure, Except.pure,
      Expr.Floats.real, ofScientific_1_0]
  have hsciScale : Expr.eval ef.frame (.decimal "1.44269504") = .ok (.float .real (some siluScale)) := by
    simp only [Expr.eval, floats, hfl, hsciSc_eq, bind, Except.bind, pure, Except.pure,
      Expr.Floats.real, siluScale_eq_ofScientific]
  have hevalSub : Expr.subscripts ef.frame [.atIndex (.ident `i), .atIndex (.ident `j)] =
      .ok [.point (i : Int), .point (j : Int)] := by
    simp [Expr.subscripts, Expr.eval, hni, hnj, integer, bind, Except.bind, pure, Except.pure]
  have hlkG : lookupView ef.frame `gate_logits_local = .ok rG := by
    simp [lookupView, hng, rG]
  have hevalGate :
      Expr.eval ef.frame (.index `gate_logits_local [.atIndex (.ident `i), .atIndex (.ident `j)]) =
        .ok (.float .fp32 (some g)) := by
    simp only [Expr.eval, hlkG, hevalSub, hselG, bind, Except.bind]
    exact read_fp32_cell ef.frame _ g hfl hcellG
  let m1 := ef.frame.memory.putCell (fragAddr cta `gate_logits_local (i * bde + j))
    ⟨.fp32, some (siluExp2 g)⟩
  have hstep1 :
      Expr.step ef.frame
        (.assign (.index `gate_logits_local [.atIndex (.ident `i), .atIndex (.ident `j)])
          (.binary .mul
            (.index `gate_logits_local [.atIndex (.ident `i), .atIndex (.ident `j)])
            (.binary .div (.decimal "1.0")
              (.binary .add (.decimal "1.0")
                (.call `T.exp2 [.pos (.binary .mul
                  (.neg (.index `gate_logits_local [.atIndex (.ident `i), .atIndex (.ident `j)]))
                  (.decimal "1.44269504"))]))))) =
      .ok { ef.frame with memory := m1 } := by
    simp only [Expr.step, Expr.eval, hevalGate, hsci10, hsciScale, hfl, hlkG, hevalSub, hselG,
      negate, unary, binary, floats, floatBinary, floatPair, target, wider, castTo,
      assign, floatOfTile, Expr.Floats.real, bind, Except.bind]
    rfl
  let f1 : Expr.Frame := { ef.frame with memory := m1 }
  have hevalSub1 : Expr.subscripts f1 [.atIndex (.ident `i), .atIndex (.ident `j)] =
      .ok [.point (i : Int), .point (j : Int)] := by
    simp [f1, Expr.subscripts, Expr.eval, hni, hnj, integer, bind, Except.bind, pure, Except.pure]
  have hlkG1 : lookupView f1 `gate_logits_local = .ok rG := by simp [f1, lookupView, hng, rG]
  have hlkU1 : lookupView f1 `up_logits_local = .ok rU := by simp [f1, lookupView, hnu, rU]
  have hcellU1 : f1.memory.cell (fragAddr cta `up_logits_local (i * bde + j)) = ⟨.fp32, some u⟩ := by
    simp [f1, m1, DistState.cell_putCell_ne _ hneGU, hcellU]
  have hcellG1 : f1.memory.cell (fragAddr cta `gate_logits_local (i * bde + j)) = ⟨.fp32, some (siluExp2 g)⟩ := by
    simp [f1, m1, DistState.cell_putCell]
  have hevalG1 : Expr.eval f1 (.index `gate_logits_local [.atIndex (.ident `i), .atIndex (.ident `j)]) =
      .ok (.float .fp32 (some (siluExp2 g))) := by
    simp only [Expr.eval, hlkG1, hevalSub1, hselG, bind, Except.bind]
    exact read_fp32_cell f1 _ (siluExp2 g) hfl hcellG1
  have hevalU1 : Expr.eval f1 (.index `up_logits_local [.atIndex (.ident `i), .atIndex (.ident `j)]) =
      .ok (.float .fp32 (some u)) := by
    simp only [Expr.eval, hlkU1, hevalSub1, hselU, bind, Except.bind]
    exact read_fp32_cell f1 _ u hfl hcellU1
  let m2 := m1.putCell (fragAddr cta `up_logits_local (i * bde + j)) ⟨.fp32, some (u * siluExp2 g)⟩
  have hstep2 :
      Expr.step f1
        (.assign (.index `up_logits_local [.atIndex (.ident `i), .atIndex (.ident `j)])
          (.binary .mul
            (.index `up_logits_local [.atIndex (.ident `i), .atIndex (.ident `j)])
            (.index `gate_logits_local [.atIndex (.ident `i), .atIndex (.ident `j)]))) =
      .ok { f1 with memory := m2 } := by
    simp only [Expr.step, Expr.eval, hevalG1, hevalU1, hlkU1, hevalSub1, hselU,
      floatOfTile, floats, binary, floatBinary, floatPair,
      target, wider, castTo, assign,
      bind, Except.bind, pure, Except.pure,
      WithBot.realMul, Option.map₂, m2]
    have hfl1 : f1.floats = some (Expr.Floats.real .triv) := hfl
    simp only [hfl1]
    rfl
  refine ⟨{ ef with frame := { f1 with memory := m2 } }, ?_, rfl, rfl, rfl, rfl, rfl⟩
  simp only [execStmts_nil, execStmts_cons, execStmt_assign, factoryLeaf, siluMulBody,
    bind, Except.bind, pure, Except.pure, hstep1, f1, hstep2]

/-- Whole 2D `execParallel2D` induction for `siluMulBody` over any `Nodup` list of in-bounds
`(i, j)` pairs: transforms every `(i, j) ∈ pairs` to `u i j * siluExp2 (g i j)` and leaves all
other cells (including global memory) untouched. -/
theorem execParallel2D_siluMul_list (cta : Cta) (dimEnv : List (Name × Nat))
    (bt bde : Nat) (hbt31 : bt < 2^31) (hbde31 : bde < 2^31)
    (gFn uFn : Nat → Nat → ℝ)
    (ef : ExecFrame)
    (hfl : ef.frame.floats = some (Expr.Floats.real .triv))
    (hng : ef.frame.names.lookup `gate_logits_local =
      some (.region ⟨fragAddr cta `gate_logits_local 0, denseAxes [bt, bde], .fp32, false⟩))
    (hnu : ef.frame.names.lookup `up_logits_local =
      some (.region ⟨fragAddr cta `up_logits_local 0, denseAxes [bt, bde], .fp32, false⟩))
    (pairs : List (List Nat))
    (hnd : pairs.Nodup)
    (hvalid : ∀ idx ∈ pairs, ∃ i j, idx = [i, j] ∧ i < bt ∧ j < bde)
    (hinit : ∀ i j, [i, j] ∈ pairs →
      ef.frame.memory.cell (fragAddr cta `gate_logits_local (i * bde + j)) = ⟨.fp32, some (gFn i j)⟩ ∧
      ef.frame.memory.cell (fragAddr cta `up_logits_local (i * bde + j)) = ⟨.fp32, some (uFn i j)⟩) :
    ∃ ef', execParallel2D `i `j (execStmts .triv cta dimEnv · siluMulBody) pairs ef = .ok ef' ∧
      ef'.frame.names = ef.frame.names ∧
      ef'.frame.fixed = ef.frame.fixed ∧
      ef'.frame.floats = ef.frame.floats ∧
      ef'.allocShapes = ef.allocShapes ∧
      (∀ i j, [i, j] ∈ pairs →
        ef'.frame.memory.cell (fragAddr cta `up_logits_local (i * bde + j)) =
          ⟨.fp32, some (uFn i j * siluExp2 (gFn i j))⟩) ∧
      (∀ p, (∀ i j, [i, j] ∈ pairs →
          p ≠ fragAddr cta `gate_logits_local (i * bde + j) ∧
          p ≠ fragAddr cta `up_logits_local (i * bde + j)) →
        ef'.frame.memory.cell p = ef.frame.memory.cell p) := by
  induction pairs generalizing ef with
  | nil =>
    exact ⟨ef, rfl, rfl, rfl, rfl, rfl, fun _ _ h => absurd h List.not_mem_nil, fun _ _ => rfl⟩
  | cons idx rest ih =>
    rw [List.nodup_cons] at hnd
    obtain ⟨i, j, rfl, hi, hj⟩ := hvalid idx List.mem_cons_self
    have hi31 : i < 2^31 := lt_trans hi hbt31
    have hj31 : j < 2^31 := lt_trans hj hbde31
    obtain ⟨hcellG, hcellU⟩ := hinit i j List.mem_cons_self
    let efIter : ExecFrame := { ef with frame := { ef.frame with
      names := (`i, .integer i) :: (`j, .integer j) :: ef.frame.names } }
    have hngIter : efIter.frame.names.lookup `gate_logits_local =
        some (.region ⟨fragAddr cta `gate_logits_local 0, denseAxes [bt, bde], .fp32, false⟩) := by
      simpa [efIter, List.lookup] using hng
    have hnuIter : efIter.frame.names.lookup `up_logits_local =
        some (.region ⟨fragAddr cta `up_logits_local 0, denseAxes [bt, bde], .fp32, false⟩) := by
      simpa [efIter, List.lookup] using hnu
    obtain ⟨efMid, hmid, _, _, _, _, hmemMid⟩ :=
      execStmts_siluMul_iter cta dimEnv bt bde i j hi hj (gFn i j) (uFn i j) efIter
        hfl rfl rfl hngIter hnuIter hcellG hcellU
    let efRestored : ExecFrame := { ef with frame := { efMid.frame with
      names := ef.frame.names, fixed := ef.frame.fixed } }
    have hneOff : ∀ i' j', [i', j'] ∈ rest → i' * bde + j' ≠ i * bde + j := by
      intro i' j' hmem heq
      obtain ⟨i'', j'', hpair, hi', hj'⟩ := hvalid [i', j'] (List.mem_cons_of_mem _ hmem)
      cases hpair
      have hdiv := congrArg (· / bde) heq
      have hbdePos : 0 < bde := Nat.zero_lt_of_lt hj
      have hiEq : i' = i := by
        simpa [Nat.mul_comm _ bde, Nat.mul_add_div hbdePos,
          Nat.div_eq_of_lt hj', Nat.div_eq_of_lt hj] using hdiv
      subst hiEq
      have hjEq : j' = j := by omega
      subst hjEq
      exact hnd.1 hmem
    have hinitRest : ∀ i' j', [i', j'] ∈ rest →
        efRestored.frame.memory.cell (fragAddr cta `gate_logits_local (i' * bde + j')) = ⟨.fp32, some (gFn i' j')⟩ ∧
        efRestored.frame.memory.cell (fragAddr cta `up_logits_local (i' * bde + j')) = ⟨.fp32, some (uFn i' j')⟩ := by
      intro i' j' hmem
      have hne := hneOff i' j' hmem
      have hne1 : fragAddr cta `gate_logits_local (i' * bde + j') ≠ fragAddr cta `up_logits_local (i * bde + j) :=
        frag_ne_of_region VeriTile.TileLang.DSL.atomicName_toString_ne
      have hne2 : fragAddr cta `gate_logits_local (i' * bde + j') ≠ fragAddr cta `gate_logits_local (i * bde + j) :=
        fun h => hne (congrArg Addr.offset h)
      have hne3 : fragAddr cta `up_logits_local (i' * bde + j') ≠ fragAddr cta `up_logits_local (i * bde + j) :=
        fun h => hne (congrArg Addr.offset h)
      have hne4 : fragAddr cta `up_logits_local (i' * bde + j') ≠ fragAddr cta `gate_logits_local (i * bde + j) :=
        frag_ne_of_region VeriTile.TileLang.DSL.atomicName_toString_ne
      obtain ⟨hg0, hu0⟩ := hinit i' j' (List.mem_cons_of_mem _ hmem)
      refine ⟨?_, ?_⟩
      · simp only [efRestored, hmemMid, efIter]
        rw [DistState.cell_putCell_ne _ hne1, DistState.cell_putCell_ne _ hne2]
        exact hg0
      · simp only [efRestored, hmemMid, efIter]
        rw [DistState.cell_putCell_ne _ hne3, DistState.cell_putCell_ne _ hne4]
        exact hu0
    have hflRest : efRestored.frame.floats = some (Expr.Floats.real .triv) := by
      show efMid.frame.floats = _; rw [‹efMid.frame.floats = efIter.frame.floats›]; exact hfl
    obtain ⟨efFinal, hfinal, hnamesF, hfixedF, hflF, hallocF, hupF, hframeF⟩ :=
      ih efRestored hflRest hng hnu hnd.2
        (fun x hx => hvalid x (List.mem_cons_of_mem _ hx)) hinitRest
    refine ⟨efFinal, ?_, hnamesF, hfixedF, hflF.trans (hflRest.trans hfl.symm), hallocF, ?_, ?_⟩
    · simp only [execParallel2D, hi31, hj31, decide_true, Bool.and_self, ↓reduceIte,
        bind, Except.bind, efIter, hmid]
      exact hfinal
    · intro i' j' hmem
      rcases List.mem_cons.1 hmem with heq | hmemR
      · cases heq
        rw [hframeF _ (fun i'' j'' hmr => by
          have hne := hneOff i'' j'' hmr
          exact ⟨frag_ne_of_region VeriTile.TileLang.DSL.atomicName_toString_ne,
            fun h => hne (congrArg Addr.offset h).symm⟩)]
        simp [efRestored, hmemMid, DistState.cell_putCell]
      · exact hupF i' j' hmemR
    · intro p hp
      rw [hframeF p (fun i' j' hmr => hp i' j' (List.mem_cons_of_mem _ hmr))]
      have hne0 := hp i j List.mem_cons_self
      simp only [efRestored, hmemMid]
      rw [DistState.cell_putCell_ne _ hne0.2, DistState.cell_putCell_ne _ hne0.1]

/-! ## 3. Shared MoE Bindings, Loaded Memory Predicates, and Geometry -/

/-- Symbolic outer bindings for `moeForwardSharedStage1Program` and `moeForwardSharedStage2Program`. -/
def sharedBindings (d : MoEDType) (bt bdh bde th ns : Nat) : Bindings :=
  [(`dtype, d.toValue),
   (`block_token, .integer bt),
   (`block_dhidden, .integer bdh),
   (`block_dexpert, .integer bde),
   (`threads, .integer th),
   (`num_stages, .integer ns)]

/-- Dynamic dimension environment `(num_tokens, dhidden, dexpert)` for Shared MoE. -/
def sharedDimEnv (numTokens dhidden dexpert : Nat) : List (Name × Nat) :=
  [(`num_tokens, numTokens), (`dhidden, dhidden), (`dexpert, dexpert)]

/-- Global input matrix `input : (numTokens, dhidden)` loaded in `σ` at dtype `d`. -/
def LoadedSharedInput (numTokens dhidden : Nat) (d : MoEDType)
    (input : Fin numTokens → Fin dhidden → ℝ) (σ : DistState) : Prop :=
  ∀ (t : Fin numTokens) (k : Fin dhidden),
    σ.cell (addr `input (t.val * dhidden + k.val)) = cellOf d (input t k)

/-- Global shared weight matrix `(rows, cols)` loaded in `σ` at `name` and dtype `d`. -/
def LoadedSharedWeight2D (name : Name) (rows cols : Nat) (d : MoEDType)
    (W : Fin rows → Fin cols → ℝ) (σ : DistState) : Prop :=
  ∀ (r : Fin rows) (c : Fin cols),
    σ.cell (addr name (r.val * cols + c.val)) = cellOf d (W r c)

/-- Global `up_logits : (numTokens, dexpert)` loaded in `σ` at dtype `d`. -/
def LoadedSharedUpLogits (numTokens dexpert : Nat) (d : MoEDType)
    (upLogits : Fin numTokens → Fin dexpert → ℝ) (σ : DistState) : Prop :=
  ∀ (t : Fin numTokens) (e : Fin dexpert),
    σ.cell (addr `up_logits (t.val * dexpert + e.val)) = cellOf d (upLogits t e)

/-- Admission conditions on Shared MoE shapes, tile sizes, and int32 index bounds. -/
structure SharedGeometry (gridT gridH gridE bt bdh bde : Nat) : Prop where
  gridT_pos : 0 < gridT
  gridH_pos : 0 < gridH
  gridE_pos : 0 < gridE
  bt_pos : 0 < bt
  bdh_pos : 0 < bdh
  bde_pos : 0 < bde
  tokens_lt : gridT * bt < 2^31
  dhidden_lt : gridH * bdh < 2^31
  dexpert_lt : gridE * bde < 2^31

/-! ## 4. Shared MoE Stage 1 (`moeForwardSharedStage1Program`) Correctness -/

private def sharedStage1KBody (bt bdh bde : Nat) : List Statement :=
  [ .invoke `T.copy [.pos (.index `input
        [.atIndex (.binary .mul (.ident `bx) (.integer bt)),
         .atIndex (.binary .mul (.ident `k) (.integer bdh))]),
      .pos (.ident `input_shared)],
    .invoke `T.copy [.pos (.index `shared_W_gate
        [.atIndex (.binary .mul (.ident `by) (.integer bde)),
         .atIndex (.binary .mul (.ident `k) (.integer bdh))]),
      .pos (.ident `W_gate_shared)],
    .invoke `T.copy [.pos (.index `shared_W_up
        [.atIndex (.binary .mul (.ident `by) (.integer bde)),
         .atIndex (.binary .mul (.ident `k) (.integer bdh))]),
      .pos (.ident `W_up_shared)],
    .invoke `T.gemm [.pos (.ident `input_shared), .pos (.ident `W_gate_shared),
      .pos (.ident `gate_logits_local), .keyword `transpose_B (.boolean true)],
    .invoke `T.gemm [.pos (.ident `input_shared), .pos (.ident `W_up_shared),
      .pos (.ident `up_logits_local), .keyword `transpose_B (.boolean true)] ]

private def sharedStage1BoundBody (bt bdh bde ns : Nat) (d : MoEDType) : List Statement :=
  [ .assign (.variable `input_shared)
      (.call `T.alloc_fragment [.pos (.tuple [.integer bt, .integer bdh]), .keyword `dtype d.toValue]),
    .assign (.variable `W_gate_shared)
      (.call `T.alloc_shared [.pos (.tuple [.integer bde, .integer bdh]), .keyword `dtype d.toValue]),
    .assign (.variable `W_up_shared)
      (.call `T.alloc_shared [.pos (.tuple [.integer bde, .integer bdh]), .keyword `dtype d.toValue]),
    .assign (.variable `gate_logits_local)
      (.call `T.alloc_fragment [.pos (.tuple [.integer bt, .integer bde]), .keyword `dtype (.ident `T.float32)]),
    .assign (.variable `up_logits_local)
      (.call `T.alloc_fragment [.pos (.tuple [.integer bt, .integer bde]), .keyword `dtype (.ident `T.float32)]),
    .invoke `T.use_swizzle [.pos (.integer 10)],
    .invoke `T.clear [.pos (.ident `gate_logits_local)],
    .invoke `T.clear [.pos (.ident `up_logits_local)],
    .loop [`k] `T.Pipelined
      [.pos (.call `T.ceildiv [.pos (.ident `dhidden), .pos (.integer bdh)]),
       .keyword `num_stages (.integer ns)]
      (sharedStage1KBody bt bdh bde),
    .loop [`i, `j] `T.Parallel [.pos (.integer bt), .pos (.integer bde)] siluMulBody,
    .invoke `T.copy [.pos (.ident `up_logits_local),
      .pos (.index `up_logits
        [.atIndex (.binary .mul (.ident `bx) (.integer bt)),
         .atIndex (.binary .mul (.ident `by) (.integer bde))])] ]

private theorem sharedStage1_bind_prim (d : MoEDType) (bt bdh bde th ns : Nat) :
    (moeForwardSharedStage1Program.bind (sharedBindings d bt bdh bde th ns)).map
      (fun bp => match bp.definition with
        | .factory _ _ prim _ => some (prim.params, prim.body)
        | _ => none) =
    .ok (some (
      [ .tensor `input (.tuple [.ident `num_tokens, .ident `dhidden]) d.toValue,
        .tensor `shared_W_gate (.tuple [.ident `dexpert, .ident `dhidden]) d.toValue,
        .tensor `shared_W_up (.tuple [.ident `dexpert, .ident `dhidden]) d.toValue,
        .tensor `up_logits (.tuple [.ident `num_tokens, .ident `dexpert]) d.toValue ],
      [ .kernel
          [.pos (.call `T.ceildiv [.pos (.ident `num_tokens), .pos (.integer bt)]),
           .pos (.call `T.ceildiv [.pos (.ident `dexpert), .pos (.integer bde)]),
           .keyword `threads (.integer th)]
          [`bx, `by]
          (sharedStage1BoundBody bt bdh bde ns d) ])) := by
  cases d <;> rfl

/-- Single CTA correctness of `moeForwardSharedStage1Program` directly through `execProgramCta`. -/
theorem sharedStage1_cta_correct
    (gridT gridH gridE bt bdh bde th ns : Nat) (d : MoEDType)
    (hg : SharedGeometry gridT gridH gridE bt bdh bde)
    (input : Fin (gridT * bt) → Fin (gridH * bdh) → ℝ)
    (wGate wUp : Fin (gridE * bde) → Fin (gridH * bdh) → ℝ)
    (b : BlockIdx) (hb : (⟨gridT, gridE, 1⟩ : GridDim).InBounds b)
    (σ : DistState)
    (hIn : LoadedSharedInput (gridT * bt) (gridH * bdh) d input σ)
    (hWg : LoadedSharedWeight2D `shared_W_gate (gridE * bde) (gridH * bdh) d wGate σ)
    (hWu : LoadedSharedWeight2D `shared_W_up (gridE * bde) (gridH * bdh) d wUp σ) :
    ∃ σ',
      execProgramCta .triv moeForwardSharedStage1Program
        (sharedBindings d bt bdh bde th ns)
        (sharedDimEnv (gridT * bt) (gridH * bdh) (gridE * bde))
        ⟨gridT, gridE, 1⟩ b σ = .ok σ' ∧
      (∀ (i : Fin bt) (j : Fin bde),
        σ'.cell (addr `up_logits ((b.bx * bt + i.val) * (gridE * bde) + (b.by_ * bde + j.val))) =
          cellOf d (sharedMoEStage1Spec input wGate wUp
            ⟨b.bx * bt + i.val, tile_lt_prod hb.1 i.isLt⟩
            ⟨b.by_ * bde + j.val, tile_lt_prod hb.2.1 j.isLt⟩)) ∧
      (∀ p : Addr,
        (p.space = .global 0 →
          ¬ (p.region = ⟨(`up_logits).toString⟩ ∧
              ∃ i < bt, ∃ j < bde,
                p.offset = (b.bx * bt + i) * (gridE * bde) + (b.by_ * bde + j))) →
        p.space = .global 0 →
        σ'.cell p = σ.cell p) := by
  have hbx : b.bx < gridT := hb.1
  have hby : b.by_ < gridE := hb.2.1
  have hbz : b.bz = 0 := by have : b.bz < 1 := hb.2.2; omega
  have hbt31 : bt < 2^31 := lt_of_le_of_lt (Nat.le_mul_of_pos_left bt hg.gridT_pos) hg.tokens_lt
  have hbdh31 : bdh < 2^31 := lt_of_le_of_lt (Nat.le_mul_of_pos_left bdh hg.gridH_pos) hg.dhidden_lt
  have hbde31 : bde < 2^31 := lt_of_le_of_lt (Nat.le_mul_of_pos_left bde hg.gridE_pos) hg.dexpert_lt
  have hbxbt31 : b.bx * bt < 2^31 := lt_trans (mul_lt_prod_of_lt hbx hg.bt_pos) hg.tokens_lt
  have hbybde31 : b.by_ * bde < 2^31 := lt_trans (mul_lt_prod_of_lt hby hg.bde_pos) hg.dexpert_lt
  have hbx31 : b.bx < 2^31 := lt_of_le_of_lt (Nat.le_mul_of_pos_right b.bx hg.bt_pos) hbxbt31
  have hby31 : b.by_ < 2^31 := lt_of_le_of_lt (Nat.le_mul_of_pos_right b.by_ hg.bde_pos) hbybde31
  let grid : GridDim := ⟨gridT, gridE, 1⟩
  let cta : Cta := blockCta grid b
  let dimEnv := sharedDimEnv (gridT * bt) (gridH * bdh) (gridE * bde)
  let rInSh : Expr.Region := ⟨fragAddr cta `input_shared 0, denseAxes [bt, bdh], d.toTileDType, false⟩
  let rWgSh : Expr.Region := ⟨sharedAddr cta `W_gate_shared 0, denseAxes [bde, bdh], d.toTileDType, false⟩
  let rWuSh : Expr.Region := ⟨sharedAddr cta `W_up_shared 0, denseAxes [bde, bdh], d.toTileDType, false⟩
  let rGate : Expr.Region := ⟨fragAddr cta `gate_logits_local 0, denseAxes [bt, bde], .fp32, false⟩
  let rUp : Expr.Region := ⟨fragAddr cta `up_logits_local 0, denseAxes [bt, bde], .fp32, false⟩
  let rGIn : Expr.Region := ⟨addr `input 0, denseAxes [gridT * bt, gridH * bdh], d.toTileDType, false⟩
  let rGWg : Expr.Region := ⟨addr `shared_W_gate 0, denseAxes [gridE * bde, gridH * bdh], d.toTileDType, false⟩
  let rGWu : Expr.Region := ⟨addr `shared_W_up 0, denseAxes [gridE * bde, gridH * bdh], d.toTileDType, false⟩
  let rGUp : Expr.Region := ⟨addr `up_logits 0, denseAxes [gridT * bt, gridE * bde], d.toTileDType, false⟩
  obtain ⟨σ1, hclr1, hclr1R, hclr1F⟩ := clearContract_frag_run cta rGate rfl σ
  obtain ⟨σ2, hclr2, hclr2R, hclr2F⟩ := clearContract_frag_run cta rUp rfl σ1
  let allocNames : List (Name × Expr.Scalar) :=
    [(`up_logits_local, .region rUp),
     (`gate_logits_local, .region rGate),
     (`W_up_shared, .region rWuSh),
     (`W_gate_shared, .region rWgSh),
     (`input_shared, .region rInSh),
     (`bx, .integer b.bx), (`by, .integer b.by_),
     (`input, .region rGIn), (`shared_W_gate, .region rGWg),
     (`shared_W_up, .region rGWu), (`up_logits, .region rGUp),
     (`num_tokens, .integer ((gridT * bt : Nat) : Int)),
     (`dhidden, .integer ((gridH * bdh : Nat) : Int)),
     (`dexpert, .integer ((gridE * bde : Nat) : Int))]
  let allocFixed : List Name :=
    [`up_logits_local, `gate_logits_local, `W_up_shared, `W_gate_shared, `input_shared,
     `bx, `by, `input, `shared_W_gate, `shared_W_up, `up_logits]
  let allocShapes : List (Name × List Nat) :=
    [(`up_logits_local, [bt, bde]), (`gate_logits_local, [bt, bde]),
     (`W_up_shared, [bde, bdh]), (`W_gate_shared, [bde, bdh]), (`input_shared, [bt, bdh])]
  have hKLoop : ∀ (rem k0 : Nat) (hsum : k0 + rem = gridH) (mem : DistState),
      (∀ p : Addr, p.space = .global 0 → mem.cell p = σ.cell p) →
      (∀ i (hi : i < bt) j (hj : j < bde),
        mem.cell (fragAddr cta `gate_logits_local (i * bde + j)) =
          ⟨.fp32, some (∑ kt : Fin k0, ∑ kk : Fin bdh,
            input ⟨b.bx * bt + i, tile_lt_prod hbx hi⟩
                  ⟨kt.val * bdh + kk.val, tile_lt_prod (lt_of_lt_of_le kt.isLt (by omega)) kk.isLt⟩ *
            wGate ⟨b.by_ * bde + j, tile_lt_prod hby hj⟩
                  ⟨kt.val * bdh + kk.val, tile_lt_prod (lt_of_lt_of_le kt.isLt (by omega)) kk.isLt⟩)⟩) →
      (∀ i (hi : i < bt) j (hj : j < bde),
        mem.cell (fragAddr cta `up_logits_local (i * bde + j)) =
          ⟨.fp32, some (∑ kt : Fin k0, ∑ kk : Fin bdh,
            input ⟨b.bx * bt + i, tile_lt_prod hbx hi⟩
                  ⟨kt.val * bdh + kk.val, tile_lt_prod (lt_of_lt_of_le kt.isLt (by omega)) kk.isLt⟩ *
            wUp ⟨b.by_ * bde + j, tile_lt_prod hby hj⟩
                ⟨kt.val * bdh + kk.val, tile_lt_prod (lt_of_lt_of_le kt.isLt (by omega)) kk.isLt⟩)⟩) →
      ∃ efK,
        execLoopRange `k (execStmts .triv cta dimEnv · (sharedStage1KBody bt bdh bde))
          rem k0 ⟨{ memory := mem, names := allocNames, fixed := allocFixed,
                    floats := some (Expr.Floats.real .triv) }, allocShapes⟩ = .ok efK ∧
        efK.frame.names = allocNames ∧
        efK.frame.fixed = allocFixed ∧
        efK.frame.floats = some (Expr.Floats.real .triv) ∧
        efK.allocShapes = allocShapes ∧
        (∀ p : Addr, p.space = .global 0 → efK.frame.memory.cell p = σ.cell p) ∧
        (∀ i (hi : i < bt) j (hj : j < bde),
          efK.frame.memory.cell (fragAddr cta `gate_logits_local (i * bde + j)) =
            ⟨.fp32, some (gateLogit
              (input ⟨b.bx * bt + i, tile_lt_prod hbx hi⟩) wGate ⟨b.by_ * bde + j, tile_lt_prod hby hj⟩)⟩) ∧
        (∀ i (hi : i < bt) j (hj : j < bde),
          efK.frame.memory.cell (fragAddr cta `up_logits_local (i * bde + j)) =
            ⟨.fp32, some (upLogit
              (input ⟨b.bx * bt + i, tile_lt_prod hbx hi⟩) wUp ⟨b.by_ * bde + j, tile_lt_prod hby hj⟩)⟩) := by
    intro rem
    induction rem with
    | zero =>
      intro k0 hsum mem hglob hG hU
      have hk0 : k0 = gridH := by omega
      subst k0
      refine ⟨_, rfl, rfl, rfl, rfl, rfl, hglob, ?_, ?_⟩
      · intro i hi j hj
        rw [hG i hi j hj]
        congr 2
        let f : Nat → ℝ := fun c =>
          if hc : c < gridH * bdh then
            input ⟨b.bx * bt + i, tile_lt_prod hbx hi⟩ ⟨c, hc⟩ *
            wGate ⟨b.by_ * bde + j, tile_lt_prod hby hj⟩ ⟨c, hc⟩
          else 0
        have h1 : (∑ kt : Fin gridH, ∑ kk : Fin bdh,
            input ⟨b.bx * bt + i, tile_lt_prod hbx hi⟩ ⟨kt.val * bdh + kk.val, tile_lt_prod kt.isLt kk.isLt⟩ *
            wGate ⟨b.by_ * bde + j, tile_lt_prod hby hj⟩ ⟨kt.val * bdh + kk.val, tile_lt_prod kt.isLt kk.isLt⟩) =
            ∑ kt : Fin gridH, ∑ kk : Fin bdh, f (kt.val * bdh + kk.val) :=
          Finset.sum_congr rfl fun kt _ => Finset.sum_congr rfl fun kk _ => by
            simp [f, tile_lt_prod kt.isLt kk.isLt]
        rw [h1, gemmDot_sum_tiles]
        unfold gateLogit
        refine Finset.sum_congr rfl fun x _ => by simp [f, x.isLt]
      · intro i hi j hj
        rw [hU i hi j hj]
        congr 2
        let f : Nat → ℝ := fun c =>
          if hc : c < gridH * bdh then
            input ⟨b.bx * bt + i, tile_lt_prod hbx hi⟩ ⟨c, hc⟩ *
            wUp ⟨b.by_ * bde + j, tile_lt_prod hby hj⟩ ⟨c, hc⟩
          else 0
        have h1 : (∑ kt : Fin gridH, ∑ kk : Fin bdh,
            input ⟨b.bx * bt + i, tile_lt_prod hbx hi⟩ ⟨kt.val * bdh + kk.val, tile_lt_prod kt.isLt kk.isLt⟩ *
            wUp ⟨b.by_ * bde + j, tile_lt_prod hby hj⟩ ⟨kt.val * bdh + kk.val, tile_lt_prod kt.isLt kk.isLt⟩) =
            ∑ kt : Fin gridH, ∑ kk : Fin bdh, f (kt.val * bdh + kk.val) :=
          Finset.sum_congr rfl fun kt _ => Finset.sum_congr rfl fun kk _ => by
            simp [f, tile_lt_prod kt.isLt kk.isLt]
        rw [h1, gemmDot_sum_tiles]
        unfold upLogit
        refine Finset.sum_congr rfl fun x _ => by simp [f, x.isLt]
    | succ r ih =>
      intro k0 hsum mem hglob hG hU
      have hk0lt : k0 < gridH := by omega
      have hk0bdh31 : k0 * bdh < 2^31 := lt_trans (mul_lt_prod_of_lt hk0lt hg.bdh_pos) hg.dhidden_lt
      have hk031 : k0 < 2^31 := lt_of_le_of_lt (Nat.le_mul_of_pos_right k0 hg.bdh_pos) hk0bdh31
      let rSrcIn : Expr.Region :=
        ⟨addr `input (b.bx * bt * (gridH * bdh) + k0 * bdh),
         [⟨bt, gridH * bdh⟩, ⟨bdh, 1⟩], d.toTileDType, false⟩
      let rSrcWg : Expr.Region :=
        ⟨addr `shared_W_gate (b.by_ * bde * (gridH * bdh) + k0 * bdh),
         [⟨bde, gridH * bdh⟩, ⟨bdh, 1⟩], d.toTileDType, false⟩
      let rSrcWu : Expr.Region :=
        ⟨addr `shared_W_up (b.by_ * bde * (gridH * bdh) + k0 * bdh),
         [⟨bde, gridH * bdh⟩, ⟨bdh, 1⟩], d.toTileDType, false⟩
      obtain ⟨m1, hm1, hm1R, hm1F⟩ := copyContract_rank2_run .triv cta rSrcIn rInSh
        (by simp [rSrcIn, copySpace, addr, cta, blockCta])
        (by simp [rInSh, copySpace, fragAddr])
        (moeDType_copyDTypes_self d rSrcIn rInSh rfl rfl rfl rfl)
        rfl (by simp [rInSh, denseAxes]) le_rfl
        (Or.inl (by simp [rSrcIn, rInSh, addr, fragAddr]))
        (by simp [rSrcIn, isFragment, addr]) mem
      obtain ⟨m2, hm2, hm2R, hm2F⟩ := copyContract_rank2_run .triv cta rSrcWg rWgSh
        (by simp [rSrcWg, copySpace, addr, cta, blockCta])
        (by simp [rWgSh, copySpace, sharedAddr])
        (moeDType_copyDTypes_self d rSrcWg rWgSh rfl rfl rfl rfl)
        rfl (by simp [rWgSh, denseAxes]) le_rfl
        (Or.inl (by simp [rSrcWg, rWgSh, addr, sharedAddr]))
        (by simp [rSrcWg, isFragment, addr]) m1
      obtain ⟨m3, hm3, hm3R, hm3F⟩ := copyContract_rank2_run .triv cta rSrcWu rWuSh
        (by simp [rSrcWu, copySpace, addr, cta, blockCta])
        (by simp [rWuSh, copySpace, sharedAddr])
        (moeDType_copyDTypes_self d rSrcWu rWuSh rfl rfl rfl rfl)
        rfl (by simp [rWuSh, denseAxes]) le_rfl
        (Or.inl (by simp [rSrcWu, rWuSh, addr, sharedAddr]))
        (by simp [rSrcWu, isFragment, addr]) m2
      obtain ⟨m4, hm4, hm4R, hm4F⟩ := gemmContract_rs_transB_run cta rInSh rWgSh rGate
        rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl
        (regName_ne VeriTile.TileLang.DSL.atomicName_toString_ne) m3
      obtain ⟨m5, hm5, hm5R, hm5F⟩ := gemmContract_rs_transB_run cta rInSh rWuSh rUp
        rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl
        (regName_ne VeriTile.TileLang.DSL.atomicName_toString_ne) m4
      have hglob5 : ∀ p : Addr, p.space = .global 0 → m5.cell p = σ.cell p := by
        intro p hp
        rw [hm5F p (fun hc => by have := (mem_cells_space hc).1; rw [hp] at this; cases this),
            hm4F p (fun hc => by have := (mem_cells_space hc).1; rw [hp] at this; cases this),
            hm3F p (fun hc => by have := (mem_cells_space hc).1; rw [hp] at this; cases this),
            hm2F p (fun hc => by have := (mem_cells_space hc).1; rw [hp] at this; cases this),
            hm1F p (fun hc => by have := (mem_cells_space hc).1; rw [hp] at this; cases this),
            hglob p hp]
      have hm3In : ∀ i (hi : i < bt) kk (hkk : kk < bdh),
          m3.cell (rInSh.addrAt [i, kk]) =
            cellOf d (input ⟨b.bx * bt + i, tile_lt_prod hbx hi⟩ ⟨k0 * bdh + kk, tile_lt_prod hk0lt hkk⟩) := by
        intro i hi kk hkk
        rw [hm3F _ (fun hc => by have := (mem_cells_space hc).1; simp [rInSh, rWuSh, dense2_addrAt, fragAddr, sharedAddr] at this),
            hm2F _ (fun hc => by have := (mem_cells_space hc).1; simp [rInSh, rWgSh, dense2_addrAt, fragAddr, sharedAddr] at this),
            hm1R i hi kk hkk]
        have hidx : rSrcIn.addrAt [i, kk] =
            addr `input ((b.bx * bt + i) * (gridH * bdh) + (k0 * bdh + kk)) := by
          simp only [rSrcIn, rank2_addrAt_eq, addr]; congr 1; ring
        rw [hidx, hglob _ rfl, hIn ⟨b.bx * bt + i, tile_lt_prod hbx hi⟩ ⟨k0 * bdh + kk, tile_lt_prod hk0lt hkk⟩]
        exact copyCell_triv_fragment cta d _
      have hm3Wg : ∀ j (hj : j < bde) kk (hkk : kk < bdh),
          m3.cell (rWgSh.addrAt [j, kk]) =
            cellOf d (wGate ⟨b.by_ * bde + j, tile_lt_prod hby hj⟩ ⟨k0 * bdh + kk, tile_lt_prod hk0lt hkk⟩) := by
        intro j hj kk hkk
        rw [hm3F _ (fun hc => by
              have hreg := (mem_cells_space hc).2
              simp only [rWgSh, rWuSh, dense2_addrAt, sharedAddr] at hreg
              exact regName_ne VeriTile.TileLang.DSL.atomicName_toString_ne hreg),
            hm2R j hj kk hkk]
        have hidx : rSrcWg.addrAt [j, kk] =
            addr `shared_W_gate ((b.by_ * bde + j) * (gridH * bdh) + (k0 * bdh + kk)) := by
          simp only [rSrcWg, rank2_addrAt_eq, addr]; congr 1; ring
        rw [hidx, hm1F _ (fun hc => by have := (mem_cells_space hc).1; cases this),
            hglob _ rfl, hWg ⟨b.by_ * bde + j, tile_lt_prod hby hj⟩ ⟨k0 * bdh + kk, tile_lt_prod hk0lt hkk⟩]
        exact copyCell_triv_shared cta d _
      have hm4Wu : ∀ j (hj : j < bde) kk (hkk : kk < bdh),
          m4.cell (rWuSh.addrAt [j, kk]) =
            cellOf d (wUp ⟨b.by_ * bde + j, tile_lt_prod hby hj⟩ ⟨k0 * bdh + kk, tile_lt_prod hk0lt hkk⟩) := by
        intro j hj kk hkk
        rw [hm4F _ (fun hc => by have := (mem_cells_space hc).1; simp [rWuSh, rGate, dense2_addrAt, sharedAddr, fragAddr] at this),
            hm3R j hj kk hkk]
        have hidx : rSrcWu.addrAt [j, kk] =
            addr `shared_W_up ((b.by_ * bde + j) * (gridH * bdh) + (k0 * bdh + kk)) := by
          simp only [rSrcWu, rank2_addrAt_eq, addr]; congr 1; ring
        rw [hidx, hm2F _ (fun hc => by have := (mem_cells_space hc).1; cases this),
            hm1F _ (fun hc => by have := (mem_cells_space hc).1; cases this),
            hglob _ rfl, hWu ⟨b.by_ * bde + j, tile_lt_prod hby hj⟩ ⟨k0 * bdh + kk, tile_lt_prod hk0lt hkk⟩]
        exact copyCell_triv_shared cta d _
      have hm4In : ∀ i (hi : i < bt) kk (hkk : kk < bdh),
          m4.cell (rInSh.addrAt [i, kk]) =
            cellOf d (input ⟨b.bx * bt + i, tile_lt_prod hbx hi⟩ ⟨k0 * bdh + kk, tile_lt_prod hk0lt hkk⟩) := by
        intro i hi kk hkk
        rw [hm4F _ (fun hc => by
              have hreg := (mem_cells_space hc).2
              simp only [rInSh, rGate, dense2_addrAt, fragAddr] at hreg
              exact regName_ne VeriTile.TileLang.DSL.atomicName_toString_ne hreg)]
        exact hm3In i hi kk hkk
      have hG5 : ∀ i (hi : i < bt) j (hj : j < bde),
          m5.cell (fragAddr cta `gate_logits_local (i * bde + j)) =
            ⟨.fp32, some (∑ kt : Fin (k0 + 1), ∑ kk : Fin bdh,
              input ⟨b.bx * bt + i, tile_lt_prod hbx hi⟩
                    ⟨kt.val * bdh + kk.val, tile_lt_prod (lt_of_lt_of_le kt.isLt (by omega)) kk.isLt⟩ *
              wGate ⟨b.by_ * bde + j, tile_lt_prod hby hj⟩
                    ⟨kt.val * bdh + kk.val, tile_lt_prod (lt_of_lt_of_le kt.isLt (by omega)) kk.isLt⟩)⟩ := by
        intro i hi j hj
        have haddr : rGate.addrAt [i, j] = fragAddr cta `gate_logits_local (i * bde + j) := by
          simp [rGate, dense2_addrAt, fragAddr]
        rw [← haddr, hm5F _ (fun hc => by
              have hreg := (mem_cells_space hc).2
              simp only [rGate, rUp, dense2_addrAt, fragAddr] at hreg
              exact regName_ne VeriTile.TileLang.DSL.atomicName_toString_ne hreg),
            hm4R i hi j hj]
        have hm3G : m3.cell (rGate.addrAt [i, j]) = mem.cell (fragAddr cta `gate_logits_local (i * bde + j)) := by
          rw [hm3F _ (fun hc => by have := (mem_cells_space hc).1; simp [rGate, rWuSh, dense2_addrAt, fragAddr, sharedAddr] at this),
              hm2F _ (fun hc => by have := (mem_cells_space hc).1; simp [rGate, rWgSh, dense2_addrAt, fragAddr, sharedAddr] at this),
              hm1F _ (fun hc => by
                have hreg := (mem_cells_space hc).2
                simp only [rGate, rInSh, dense2_addrAt, fragAddr] at hreg
                exact regName_ne VeriTile.TileLang.DSL.atomicName_toString_ne hreg),
              haddr]
        rw [hm3G, hG i hi j hj]
        have hmap : ((List.range bdh).map fun kk =>
            wmul (realValue (m3.cell (rInSh.addrAt [i, kk]))) (realValue (m3.cell (rWgSh.addrAt [j, kk])))) =
            ((List.range bdh).map fun kk =>
              ((if hkk : kk < bdh then
                  input ⟨b.bx * bt + i, tile_lt_prod hbx hi⟩ ⟨k0 * bdh + kk, tile_lt_prod hk0lt hkk⟩ *
                  wGate ⟨b.by_ * bde + j, tile_lt_prod hby hj⟩ ⟨k0 * bdh + kk, tile_lt_prod hk0lt hkk⟩
                else 0 : ℝ) : WithBot ℝ)) := by
          refine List.map_congr_left fun kk hkk => ?_
          have hlt := List.mem_range.1 hkk
          rw [hm3In i hi kk hlt, hm3Wg j hj kk hlt, cellOf_realValue, cellOf_realValue]
          simp only [wmul, Option.map₂, hlt, ↓reduceDIte]
          rfl
        rw [hmap, list_range_map_some_sum]
        simp only [realValue, accumCell, Fin.sum_univ_castSucc, Fin.val_castSucc, Fin.val_last]
        rw [show ((∑ k : Fin bdh, if hkk : k.val < bdh then
            input ⟨b.bx * bt + i, tile_lt_prod hbx hi⟩ ⟨k0 * bdh + k.val, tile_lt_prod hk0lt hkk⟩ *
            wGate ⟨b.by_ * bde + j, tile_lt_prod hby hj⟩ ⟨k0 * bdh + k.val, tile_lt_prod hk0lt hkk⟩
          else 0 : ℝ) : WithBot ℝ) =
          some (∑ kk : Fin bdh,
            input ⟨b.bx * bt + i, tile_lt_prod hbx hi⟩ ⟨k0 * bdh + kk.val, tile_lt_prod hk0lt kk.isLt⟩ *
            wGate ⟨b.by_ * bde + j, tile_lt_prod hby hj⟩ ⟨k0 * bdh + kk.val, tile_lt_prod hk0lt kk.isLt⟩) from
          congrArg some (Finset.sum_congr rfl fun kk _ => by simp [kk.isLt])]
        rfl
      have hU5 : ∀ i (hi : i < bt) j (hj : j < bde),
          m5.cell (fragAddr cta `up_logits_local (i * bde + j)) =
            ⟨.fp32, some (∑ kt : Fin (k0 + 1), ∑ kk : Fin bdh,
              input ⟨b.bx * bt + i, tile_lt_prod hbx hi⟩
                    ⟨kt.val * bdh + kk.val, tile_lt_prod (lt_of_lt_of_le kt.isLt (by omega)) kk.isLt⟩ *
              wUp ⟨b.by_ * bde + j, tile_lt_prod hby hj⟩
                  ⟨kt.val * bdh + kk.val, tile_lt_prod (lt_of_lt_of_le kt.isLt (by omega)) kk.isLt⟩)⟩ := by
        intro i hi j hj
        have haddr : rUp.addrAt [i, j] = fragAddr cta `up_logits_local (i * bde + j) := by
          simp [rUp, dense2_addrAt, fragAddr]
        rw [← haddr, hm5R i hi j hj]
        have hm4U : m4.cell (rUp.addrAt [i, j]) = mem.cell (fragAddr cta `up_logits_local (i * bde + j)) := by
          rw [hm4F _ (fun hc => by
                have hreg := (mem_cells_space hc).2
                simp only [rUp, rGate, dense2_addrAt, fragAddr] at hreg
                exact regName_ne VeriTile.TileLang.DSL.atomicName_toString_ne hreg),
              hm3F _ (fun hc => by have := (mem_cells_space hc).1; simp [rUp, rWuSh, dense2_addrAt, fragAddr, sharedAddr] at this),
              hm2F _ (fun hc => by have := (mem_cells_space hc).1; simp [rUp, rWgSh, dense2_addrAt, fragAddr, sharedAddr] at this),
              hm1F _ (fun hc => by
                have hreg := (mem_cells_space hc).2
                simp only [rUp, rInSh, dense2_addrAt, fragAddr] at hreg
                exact regName_ne VeriTile.TileLang.DSL.atomicName_toString_ne hreg),
              haddr]
        rw [hm4U, hU i hi j hj]
        have hmap : ((List.range bdh).map fun kk =>
            wmul (realValue (m4.cell (rInSh.addrAt [i, kk]))) (realValue (m4.cell (rWuSh.addrAt [j, kk])))) =
            ((List.range bdh).map fun kk =>
              ((if hkk : kk < bdh then
                  input ⟨b.bx * bt + i, tile_lt_prod hbx hi⟩ ⟨k0 * bdh + kk, tile_lt_prod hk0lt hkk⟩ *
                  wUp ⟨b.by_ * bde + j, tile_lt_prod hby hj⟩ ⟨k0 * bdh + kk, tile_lt_prod hk0lt hkk⟩
                else 0 : ℝ) : WithBot ℝ)) := by
          refine List.map_congr_left fun kk hkk => ?_
          have hlt := List.mem_range.1 hkk
          rw [hm4In i hi kk hlt, hm4Wu j hj kk hlt, cellOf_realValue, cellOf_realValue]
          simp only [wmul, Option.map₂, hlt, ↓reduceDIte]
          rfl
        rw [hmap, list_range_map_some_sum]
        simp only [realValue, accumCell, Fin.sum_univ_castSucc, Fin.val_castSucc, Fin.val_last]
        rw [show ((∑ k : Fin bdh, if hkk : k.val < bdh then
            input ⟨b.bx * bt + i, tile_lt_prod hbx hi⟩ ⟨k0 * bdh + k.val, tile_lt_prod hk0lt hkk⟩ *
            wUp ⟨b.by_ * bde + j, tile_lt_prod hby hj⟩ ⟨k0 * bdh + k.val, tile_lt_prod hk0lt hkk⟩
          else 0 : ℝ) : WithBot ℝ) =
          some (∑ kk : Fin bdh,
            input ⟨b.bx * bt + i, tile_lt_prod hbx hi⟩ ⟨k0 * bdh + kk.val, tile_lt_prod hk0lt kk.isLt⟩ *
            wUp ⟨b.by_ * bde + j, tile_lt_prod hby hj⟩ ⟨k0 * bdh + kk.val, tile_lt_prod hk0lt kk.isLt⟩) from
          congrArg some (Finset.sum_congr rfl fun kk _ => by simp [kk.isLt])]
        rfl
      -- Step the AST K-loop body at iteration k0
      let mkFrame (m : DistState) : Expr.Frame :=
        { memory := m, names := (`k, .integer k0) :: allocNames, fixed := allocFixed,
          floats := some (Expr.Floats.real .triv) }
      have hevalMulBx : ∀ m, Expr.eval (mkFrame m) (.binary .mul (.ident `bx) (.integer bt)) = .ok (.integer (b.bx * bt)) :=
        fun m => eval_mul_nat (mkFrame m) (eval_ident _ rfl) (eval_integer _ hbt31) hbxbt31
      have hevalMulK : ∀ m, Expr.eval (mkFrame m) (.binary .mul (.ident `k) (.integer bdh)) = .ok (.integer (k0 * bdh)) :=
        fun m => eval_mul_nat (mkFrame m) (eval_ident _ rfl) (eval_integer _ hbdh31) hk0bdh31
      have hevalMulBy : ∀ m, Expr.eval (mkFrame m) (.binary .mul (.ident `by) (.integer bde)) = .ok (.integer (b.by_ * bde)) :=
        fun m => eval_mul_nat (mkFrame m) (eval_ident _ rfl) (eval_integer _ hbde31) hbybde31
      have hbody :
          execStmts .triv cta dimEnv ⟨mkFrame mem, allocShapes⟩ (sharedStage1KBody bt bdh bde) =
          .ok ⟨mkFrame m5, allocShapes⟩ := by
        unfold sharedStage1KBody
        simp only [execStmts_nil, execStmts_cons, execStmt_invoke, factoryLeaf, bind, Except.bind]
        rw [execInvoke_copy_origin2d_load .triv cta _ `input `input_shared _ _ (b.bx * bt) (k0 * bdh)
              rGIn rInSh bt bdh (gridT * bt) (gridH * bdh) m1 rfl rfl rfl rfl (hevalMulBx mem) (hevalMulK mem)
              (by simpa [rGIn, rSrcIn, addr] using hm1)]
        dsimp only
        rw [execInvoke_copy_origin2d_load .triv cta _ `shared_W_gate `W_gate_shared _ _ (b.by_ * bde) (k0 * bdh)
              rGWg rWgSh bde bdh (gridE * bde) (gridH * bdh) m2 rfl rfl rfl rfl (hevalMulBy m1) (hevalMulK m1)
              (by simpa [rGWg, rSrcWg, addr] using hm2)]
        dsimp only
        rw [execInvoke_copy_origin2d_load .triv cta _ `shared_W_up `W_up_shared _ _ (b.by_ * bde) (k0 * bdh)
              rGWu rWuSh bde bdh (gridE * bde) (gridH * bdh) m3 rfl rfl rfl rfl (hevalMulBy m2) (hevalMulK m2)
              (by simpa [rGWu, rSrcWu, addr] using hm3)]
        dsimp only
        rw [execInvoke_gemm_transB_ok .triv cta _ `input_shared `W_gate_shared `gate_logits_local
              rInSh rWgSh rGate [bt, bdh] [bde, bdh] [bt, bde] m4 rfl rfl rfl rfl rfl rfl hm4]
        dsimp only
        rw [execInvoke_gemm_transB_ok .triv cta _ `input_shared `W_up_shared `up_logits_local
              rInSh rWuSh rUp [bt, bdh] [bde, bdh] [bt, bde] m5 rfl rfl rfl rfl rfl rfl hm5]
      obtain ⟨efK, hefK, hnamesK, hfixedK, hflK, hallocK, hglobK, hGK, hUK⟩ :=
        ih (k0 + 1) (by omega) m5 hglob5 hG5 hU5
      refine ⟨efK, ?_, hnamesK, hfixedK, hflK, hallocK, hglobK, hGK, hUK⟩
      simp only [execLoopRange, hk031, ↓reduceIte, bind, Except.bind]
      change (execStmts .triv cta dimEnv ⟨mkFrame mem, allocShapes⟩ (sharedStage1KBody bt bdh bde) >>= _) = _
      rw [hbody]
      exact hefK
  have hglob2 : ∀ p : Addr, p.space = .global 0 → σ2.cell p = σ.cell p := by
    intro p hp
    rw [hclr2F p (fun hc => by have := (mem_cells_space hc).1; rw [hp] at this; cases this),
        hclr1F p (fun hc => by have := (mem_cells_space hc).1; rw [hp] at this; cases this)]
  have hG2 : ∀ i (hi : i < bt) j (hj : j < bde),
      σ2.cell (fragAddr cta `gate_logits_local (i * bde + j)) = ⟨.fp32, some 0⟩ := by
    intro i hi j hj
    rw [hclr2F _ (fun hc => by
          have hreg := (mem_cells_space hc).2
          simp only [rUp, fragAddr] at hreg
          exact regName_ne VeriTile.TileLang.DSL.atomicName_toString_ne hreg)]
    have hmem : fragAddr cta `gate_logits_local (i * bde + j) ∈ rGate.cells := by
      have hax : rGate.axes = [⟨bt, bde⟩, ⟨bde, 1⟩] := by simp [rGate, denseAxes]
      have := mem_cells_rank2 hax hi hj
      simpa [rGate, dense2_addrAt, fragAddr] using this
    exact hclr1R _ hmem
  have hU2 : ∀ i (hi : i < bt) j (hj : j < bde),
      σ2.cell (fragAddr cta `up_logits_local (i * bde + j)) = ⟨.fp32, some 0⟩ := by
    intro i hi j hj
    have hmem : fragAddr cta `up_logits_local (i * bde + j) ∈ rUp.cells := by
      have hax : rUp.axes = [⟨bt, bde⟩, ⟨bde, 1⟩] := by simp [rUp, denseAxes]
      have := mem_cells_rank2 hax hi hj
      simpa [rUp, dense2_addrAt, fragAddr] using this
    exact hclr2R _ hmem
  obtain ⟨efK, hefK, hnamesK, hfixedK, hflK, hallocK, hglobK, hGK, hUK⟩ :=
    hKLoop gridH 0 (Nat.zero_add gridH) σ2 hglob2
      (fun i hi j hj => by simpa using hG2 i hi j hj)
      (fun i hi j hj => by simpa using hU2 i hi j hj)
  let gFn : Nat → Nat → ℝ := fun i j =>
    if h : i < bt ∧ j < bde then
      gateLogit (input ⟨b.bx * bt + i, tile_lt_prod hbx h.1⟩) wGate ⟨b.by_ * bde + j, tile_lt_prod hby h.2⟩
    else 0
  let uFn : Nat → Nat → ℝ := fun i j =>
    if h : i < bt ∧ j < bde then
      upLogit (input ⟨b.bx * bt + i, tile_lt_prod hbx h.1⟩) wUp ⟨b.by_ * bde + j, tile_lt_prod hby h.2⟩
    else 0
  obtain ⟨efP, hefP, hnamesP, _, _, _, hupP, hframeP⟩ :=
    execParallel2D_siluMul_list cta dimEnv bt bde hbt31 hbde31 gFn uFn efK
      hflK (by rw [hnamesK]; rfl) (by rw [hnamesK]; rfl)
      (indices [bt, bde]) (indices_nodup [bt, bde])
      (fun idx hidx => by
        have hb' := mem_indices.1 hidx
        rcases idx with _ | ⟨i, _ | ⟨j, _ | ⟨_, _⟩⟩⟩ <;> simp [inBounds] at hb'
        exact ⟨i, j, rfl, hb'.1, hb'.2⟩)
      (fun i j hij => by
        have hb' := mem_indices.1 hij
        simp only [inBounds, Bool.and_eq_true, decide_eq_true_eq] at hb'
        refine ⟨?_, ?_⟩
        · simpa [gFn, hb'.1, hb'.2.1] using hGK i hb'.1 j hb'.2.1
        · simpa [uFn, hb'.1, hb'.2.1] using hUK i hb'.1 j hb'.2.1)
  let rDstUp : Expr.Region :=
    ⟨addr `up_logits (b.bx * bt * (gridE * bde) + b.by_ * bde),
     [⟨bt, gridE * bde⟩, ⟨bde, 1⟩], d.toTileDType, false⟩
  obtain ⟨σFinal, hcopyOut, hcopyOutR, hcopyOutF⟩ :=
    copyContract_rank2_run .triv cta rUp rDstUp
      (by simp [rUp, copySpace, fragAddr])
      (by simp [rDstUp, copySpace, addr, cta, blockCta])
      (moeDType_copyDTypes_fp32_to d rUp rDstUp rfl rfl rfl rfl)
      (by simp [rUp, denseAxes]; rfl) rfl (Nat.le_mul_of_pos_left bde hg.gridE_pos)
      (Or.inl (by simp [rUp, rDstUp, fragAddr, addr]))
      (by simp [rDstUp, isFragment, addr]) efP.frame.memory
  refine ⟨σFinal, ?_, ?_, ?_⟩
  · -- Fast reduction using sharedStage1_bind_prim (no Params unfolding in simp!)
    unfold execProgramCta
    rw [moeForwardSharedStage1Program_accepted]
    have hbp := sharedStage1_bind_prim d bt bdh bde th ns
    cases hbind : moeForwardSharedStage1Program.bind (sharedBindings d bt bdh bde th ns) with
    | error e => rw [hbind] at hbp; cases hbp
    | ok bp =>
      rw [hbind] at hbp
      simp only [Except.map] at hbp
      cases hdef : bp.definition with
      | direct _ => rw [hdef] at hbp; cases hbp
      | factory outer macros prim ret =>
        rw [hdef] at hbp
        simp only [Except.ok.injEq, Option.some.injEq, Prod.mk.injEq] at hbp
        obtain ⟨hparams, hbodyEq⟩ := hbp
        have hceilT : moeCeilDiv (gridT * bt) bt = gridT := moeCeilDiv_mul_right hg.bt_pos
        have hceilE : moeCeilDiv (gridE * bde) bde = gridE := moeCeilDiv_mul_right hg.bde_pos
        have hceilH : moeCeilDiv (gridH * bdh) bdh = gridH := moeCeilDiv_mul_right hg.bdh_pos
        have hdtVal : evalTileDType d.toValue = .ok (d.toTileDType, false) := by cases d <;> rfl
        have hmulBx : Expr.eval efP.frame (.binary .mul (.ident `bx) (.integer bt)) = .ok (.integer (b.bx * bt)) :=
          eval_mul_nat efP.frame (eval_ident _ (by rw [hnamesP, hnamesK]; rfl))
            (eval_integer _ hbt31) hbxbt31
        have hmulBy : Expr.eval efP.frame (.binary .mul (.ident `by) (.integer bde)) = .ok (.integer (b.by_ * bde)) :=
          eval_mul_nat efP.frame (eval_ident _ (by rw [hnamesP, hnamesK]; rfl))
            (eval_integer _ hbde31) hbybde31
        have hlkUpP : lookupBuf efP.frame `up_logits_local = .ok rUp := by
          unfold lookupBuf; rw [hnamesP, hnamesK]; rfl
        have hlkGUpP : lookupBuf efP.frame `up_logits = .ok rGUp := by
          unfold lookupBuf; rw [hnamesP, hnamesK]; rfl
        have hfp32Val : evalTileDType (.ident `T.float32) = .ok (.fp32, false) := rfl
        have hlkNT : List.lookup `num_tokens (sharedDimEnv (gridT * bt) (gridH * bdh) (gridE * bde)) = some (gridT * bt) := rfl
        have hlkDH : List.lookup `dhidden (sharedDimEnv (gridT * bt) (gridH * bdh) (gridE * bde)) = some (gridH * bdh) := rfl
        have hlkDE : List.lookup `dexpert (sharedDimEnv (gridT * bt) (gridH * bdh) (gridE * bde)) = some (gridE * bde) := rfl
        have hbuildParams : buildGlobalParams
            (sharedDimEnv (gridT * bt) (gridH * bdh) (gridE * bde))
            [Parameter.tensor `input (.tuple [.ident `num_tokens, .ident `dhidden]) d.toValue,
             Parameter.tensor `shared_W_gate (.tuple [.ident `dexpert, .ident `dhidden]) d.toValue,
             Parameter.tensor `shared_W_up (.tuple [.ident `dexpert, .ident `dhidden]) d.toValue,
             Parameter.tensor `up_logits (.tuple [.ident `num_tokens, .ident `dexpert]) d.toValue] =
            .ok [(`input, .region rGIn), (`shared_W_gate, .region rGWg),
                 (`shared_W_up, .region rGWu), (`up_logits, .region rGUp)] := by
          simp [buildGlobalParams, evalShape, evalNatVal, hlkNT, hlkDH, hlkDE, hdtVal,
            rGIn, rGWg, rGWu, rGUp, bind, Except.bind, pure, Except.pure]
        have hdimMap : List.mapM (fun x : Name × Nat =>
            if x.2 < 2 ^ 31 then Except.ok (x.1, Expr.Scalar.integer ↑x.2)
            else Except.error (toString "dimension " ++ toString x.1 ++ toString " exceeds signed int32"))
            (sharedDimEnv (gridT * bt) (gridH * bdh) (gridE * bde)) =
            (Except.ok [(`num_tokens, .integer ((gridT * bt : Nat) : Int)),
                        (`dhidden, .integer ((gridH * bdh : Nat) : Int)),
                        (`dexpert, .integer ((gridE * bde : Nat) : Int))] : Except String (List (Name × Expr.Scalar))) := by
          have h1 : gridT * bt < 2 ^ 31 := by have := hg.tokens_lt; omega
          have h2 : gridH * bdh < 2 ^ 31 := by have := hg.dhidden_lt; omega
          have h3 : gridE * bde < 2 ^ 31 := by have := hg.dexpert_lt; omega
          simp only [sharedDimEnv, List.mapM_cons, List.mapM_nil,
            h1, h2, h3, ↓reduceIte, bind, Except.bind, pure, Except.pure]
        have hbx31' : b.bx < 2 ^ 31 := by omega
        have hby31' : b.by_ < 2 ^ 31 := by omega
        simp only [hdef, hbodyEq, hparams, sharedStage1BoundBody,
          posArgs, List.filterMap, evalNatVal, hlkNT, hlkDE,
          hg.bt_pos, hg.bde_pos, hceilT, hceilE,
          hbx, hby, hbz, hbx31', hby31',
          hbuildParams, hdimMap,
          decide_true, Bool.and_self, ↓reduceIte, beq_self_eq_true,
          bind, Except.bind, pure, Except.pure, List.cons_append, List.nil_append,
          List.map]
        simp only [execStmts_nil, execStmts_cons, execStmt_assign, execStmt_invoke, execStmt_loop,
          factoryLeaf, factoryLoop, bind, Except.bind]
        rw [execAlloc_2d _ _ _ `input_shared false bt bdh d.toValue d.toTileDType false hdtVal]; dsimp only
        rw [execAlloc_2d _ _ _ `W_gate_shared true bde bdh d.toValue d.toTileDType false hdtVal]; dsimp only
        rw [execAlloc_2d _ _ _ `W_up_shared true bde bdh d.toValue d.toTileDType false hdtVal]; dsimp only
        rw [execAlloc_2d _ _ _ `gate_logits_local false bt bde (.ident `T.float32) .fp32 false hfp32Val]; dsimp only
        rw [execAlloc_2d _ _ _ `up_logits_local false bt bde (.ident `T.float32) .fp32 false hfp32Val]; dsimp only
        rw [execInvoke_swizzle10]; dsimp only
        rw [execInvoke_clear_ok .triv cta _ `gate_logits_local rGate σ1 rfl hclr1]; dsimp only
        rw [execInvoke_clear_ok .triv cta _ `up_logits_local rUp σ2 rfl hclr2]; dsimp only
        simp only [posArgs, findKwArg, List.filterMap, List.findSome?,
          List.getElem?_cons_zero, beq_self_eq_true, evalNatVal, hlkDH,
          hg.bdh_pos, hceilH, Bool.false_eq_true, ↓reduceIte, bind, Except.bind, pure, Except.pure]
        rw [show execLoopRange `k
            (fun x => execStmts .triv (blockCta { gx := gridT, gy := gridE, gz := 1 } b)
              (sharedDimEnv (gridT * bt) (gridH * bdh) (gridE * bde)) x (sharedStage1KBody bt bdh bde))
            gridH 0 _ = .ok efK from hefK]
        dsimp only
        rw [show execParallel2D `i `j
            (fun x => execStmts .triv (blockCta { gx := gridT, gy := gridE, gz := 1 } b)
              (sharedDimEnv (gridT * bt) (gridH * bdh) (gridE * bde)) x siluMulBody)
            (indices [bt, bde]) efK = .ok efP from hefP]
        dsimp only
        rw [execInvoke_copy_origin2d_store .triv cta efP `up_logits_local `up_logits _ _
              (b.bx * bt) (b.by_ * bde) rUp rGUp bt bde (gridT * bt) (gridE * bde) σFinal
              hlkUpP hlkGUpP rfl rfl hmulBx hmulBy (by simpa [rGUp, rDstUp, addr] using hcopyOut)]
  · intro i j
    have hidx : rDstUp.addrAt [i.val, j.val] =
        addr `up_logits ((b.bx * bt + i.val) * (gridE * bde) + (b.by_ * bde + j.val)) := by
      simp only [rDstUp, rank2_addrAt_eq, addr]; congr 1; ring
    rw [← hidx, hcopyOutR i.val i.isLt j.val j.isLt]
    have hmem : [i.val, j.val] ∈ indices [bt, bde] :=
      mem_indices.2 (by simp [inBounds, i.isLt, j.isLt])
    have hu := hupP i.val j.val hmem
    have haddrU : rUp.addrAt [i.val, j.val] = fragAddr cta `up_logits_local (i.val * bde + j.val) := by
      simp [rUp, dense2_addrAt, fragAddr]
    rw [haddrU, hu]
    simp only [gFn, uFn, i.isLt, j.isLt, and_self, ↓reduceDIte, rDstUp, rUp, addr]
    rw [copyCell_triv_global_from_fp32]
    rfl
  · intro p hnot hp
    have hnotMem : p ∉ rDstUp.cells := by
      intro hmem
      rw [mem_cells, Region.addrs] at hmem
      obtain ⟨idx, hidx, rfl⟩ := List.mem_map.1 hmem
      have hb' := mem_indices.1 hidx
      rcases idx with _ | ⟨i, _ | ⟨j, _ | ⟨_, _⟩⟩⟩ <;> simp [Region.extents, rDstUp, inBounds] at hb'
      apply hnot hp
      refine ⟨rfl, i, hb'.1, j, hb'.2, ?_⟩
      simp only [rDstUp, rank2_addrAt_eq, addr]; ring
    have hneFrag : ∀ (name : Name) (off : Nat), p ≠ fragAddr cta name off := by
      intro name off h
      have hs := congrArg Addr.space h
      rw [hp] at hs
      cases hs
    rw [hcopyOutF p hnotMem,
        hframeP p (fun i j _ => ⟨hneFrag _ _, hneFrag _ _⟩),
        hglobK p hp]

/-! ## 5. Shared MoE Stage 2 (`moeForwardSharedStage2Program`) Correctness -/

private def sharedStage2KBody (bt bdh bde : Nat) : List Statement :=
  [ .invoke `T.copy [.pos (.index `up_logits
        [.atIndex (.binary .mul (.ident `bx) (.integer bt)),
         .atIndex (.binary .mul (.ident `k) (.integer bde))]),
      .pos (.ident `up_logits_shared)],
    .invoke `T.copy [.pos (.index `shared_W_down
        [.atIndex (.binary .mul (.ident `by) (.integer bdh)),
         .atIndex (.binary .mul (.ident `k) (.integer bde))]),
      .pos (.ident `W_down_shared)],
    .invoke `T.gemm [.pos (.ident `up_logits_shared), .pos (.ident `W_down_shared),
      .pos (.ident `output_local), .keyword `transpose_B (.boolean true)] ]

private def sharedStage2BoundBody (bt bdh bde ns : Nat) (d : MoEDType) : List Statement :=
  [ .assign (.variable `up_logits_shared)
      (.call `T.alloc_fragment [.pos (.tuple [.integer bt, .integer bde]), .keyword `dtype d.toValue]),
    .assign (.variable `W_down_shared)
      (.call `T.alloc_shared [.pos (.tuple [.integer bdh, .integer bde]), .keyword `dtype d.toValue]),
    .assign (.variable `output_local)
      (.call `T.alloc_fragment [.pos (.tuple [.integer bt, .integer bdh]), .keyword `dtype (.ident `T.float32)]),
    .invoke `T.use_swizzle [.pos (.integer 10)],
    .invoke `T.clear [.pos (.ident `output_local)],
    .loop [`k] `T.Pipelined
      [.pos (.call `T.ceildiv [.pos (.ident `dexpert), .pos (.integer bde)]),
       .keyword `num_stages (.integer ns)]
      (sharedStage2KBody bt bdh bde),
    .invoke `T.copy [.pos (.ident `output_local),
      .pos (.index `output
        [.atIndex (.binary .mul (.ident `bx) (.integer bt)),
         .atIndex (.binary .mul (.ident `by) (.integer bdh))])] ]

private theorem sharedStage2_bind_prim (d : MoEDType) (bt bdh bde th ns : Nat) :
    (moeForwardSharedStage2Program.bind (sharedBindings d bt bdh bde th ns)).map
      (fun bp => match bp.definition with
        | .factory _ _ prim _ => some (prim.params, prim.body)
        | _ => none) =
    .ok (some (
      [ .tensor `up_logits (.tuple [.ident `num_tokens, .ident `dexpert]) d.toValue,
        .tensor `shared_W_down (.tuple [.ident `dhidden, .ident `dexpert]) d.toValue,
        .tensor `output (.tuple [.ident `num_tokens, .ident `dhidden]) d.toValue ],
      [ .kernel
          [.pos (.call `T.ceildiv [.pos (.ident `num_tokens), .pos (.integer bt)]),
           .pos (.call `T.ceildiv [.pos (.ident `dhidden), .pos (.integer bdh)]),
           .keyword `threads (.integer th)]
          [`bx, `by]
          (sharedStage2BoundBody bt bdh bde ns d) ])) := by
  cases d <;> rfl

/-- Single CTA correctness of `moeForwardSharedStage2Program` directly through `execProgramCta`. -/
theorem sharedStage2_cta_correct
    (gridT gridH gridE bt bdh bde th ns : Nat) (d : MoEDType)
    (hg : SharedGeometry gridT gridH gridE bt bdh bde)
    (upLogits : Fin (gridT * bt) → Fin (gridE * bde) → ℝ)
    (wDown : Fin (gridH * bdh) → Fin (gridE * bde) → ℝ)
    (b : BlockIdx) (hb : (⟨gridT, gridH, 1⟩ : GridDim).InBounds b)
    (σ : DistState)
    (hUp : LoadedSharedUpLogits (gridT * bt) (gridE * bde) d upLogits σ)
    (hWd : LoadedSharedWeight2D `shared_W_down (gridH * bdh) (gridE * bde) d wDown σ) :
    ∃ σ',
      execProgramCta .triv moeForwardSharedStage2Program
        (sharedBindings d bt bdh bde th ns)
        (sharedDimEnv (gridT * bt) (gridH * bdh) (gridE * bde))
        ⟨gridT, gridH, 1⟩ b σ = .ok σ' ∧
      (∀ (i : Fin bt) (j : Fin bdh),
        σ'.cell (addr `output ((b.bx * bt + i.val) * (gridH * bdh) + (b.by_ * bdh + j.val))) =
          cellOf d (sharedMoEStage2Spec upLogits wDown
            ⟨b.bx * bt + i.val, tile_lt_prod hb.1 i.isLt⟩
            ⟨b.by_ * bdh + j.val, tile_lt_prod hb.2.1 j.isLt⟩)) ∧
      (∀ p : Addr,
        (p.space = .global 0 →
          ¬ (p.region = ⟨(`output).toString⟩ ∧
              ∃ i < bt, ∃ j < bdh,
                p.offset = (b.bx * bt + i) * (gridH * bdh) + (b.by_ * bdh + j))) →
        p.space = .global 0 →
        σ'.cell p = σ.cell p) := by
  have hbx : b.bx < gridT := hb.1
  have hby : b.by_ < gridH := hb.2.1
  have hbz : b.bz = 0 := by have : b.bz < 1 := hb.2.2; omega
  have hbt31 : bt < 2^31 := lt_of_le_of_lt (Nat.le_mul_of_pos_left bt hg.gridT_pos) hg.tokens_lt
  have hbdh31 : bdh < 2^31 := lt_of_le_of_lt (Nat.le_mul_of_pos_left bdh hg.gridH_pos) hg.dhidden_lt
  have hbde31 : bde < 2^31 := lt_of_le_of_lt (Nat.le_mul_of_pos_left bde hg.gridE_pos) hg.dexpert_lt
  have hbxbt31 : b.bx * bt < 2^31 := lt_trans (mul_lt_prod_of_lt hbx hg.bt_pos) hg.tokens_lt
  have hbybdh31 : b.by_ * bdh < 2^31 := lt_trans (mul_lt_prod_of_lt hby hg.bdh_pos) hg.dhidden_lt
  have hbx31 : b.bx < 2^31 := lt_of_le_of_lt (Nat.le_mul_of_pos_right b.bx hg.bt_pos) hbxbt31
  have hby31 : b.by_ < 2^31 := lt_of_le_of_lt (Nat.le_mul_of_pos_right b.by_ hg.bdh_pos) hbybdh31
  let grid : GridDim := ⟨gridT, gridH, 1⟩
  let cta : Cta := blockCta grid b
  let dimEnv := sharedDimEnv (gridT * bt) (gridH * bdh) (gridE * bde)
  let rUpSh : Expr.Region := ⟨fragAddr cta `up_logits_shared 0, denseAxes [bt, bde], d.toTileDType, false⟩
  let rWdSh : Expr.Region := ⟨sharedAddr cta `W_down_shared 0, denseAxes [bdh, bde], d.toTileDType, false⟩
  let rOut : Expr.Region := ⟨fragAddr cta `output_local 0, denseAxes [bt, bdh], .fp32, false⟩
  let rGUp : Expr.Region := ⟨addr `up_logits 0, denseAxes [gridT * bt, gridE * bde], d.toTileDType, false⟩
  let rGWd : Expr.Region := ⟨addr `shared_W_down 0, denseAxes [gridH * bdh, gridE * bde], d.toTileDType, false⟩
  let rGOut : Expr.Region := ⟨addr `output 0, denseAxes [gridT * bt, gridH * bdh], d.toTileDType, false⟩
  obtain ⟨σ1, hclr1, hclr1R, hclr1F⟩ := clearContract_frag_run cta rOut rfl σ
  let allocNames : List (Name × Expr.Scalar) :=
    [(`output_local, .region rOut), (`W_down_shared, .region rWdSh),
     (`up_logits_shared, .region rUpSh),
     (`bx, .integer b.bx), (`by, .integer b.by_),
     (`up_logits, .region rGUp), (`shared_W_down, .region rGWd), (`output, .region rGOut),
     (`num_tokens, .integer ((gridT * bt : Nat) : Int)),
     (`dhidden, .integer ((gridH * bdh : Nat) : Int)),
     (`dexpert, .integer ((gridE * bde : Nat) : Int))]
  let allocFixed : List Name :=
    [`output_local, `W_down_shared, `up_logits_shared,
     `bx, `by, `up_logits, `shared_W_down, `output]
  let allocShapes : List (Name × List Nat) :=
    [(`output_local, [bt, bdh]), (`W_down_shared, [bdh, bde]), (`up_logits_shared, [bt, bde])]
  have hKLoop : ∀ (rem k0 : Nat) (hsum : k0 + rem = gridE) (mem : DistState),
      (∀ p : Addr, p.space = .global 0 → mem.cell p = σ.cell p) →
      (∀ i (hi : i < bt) j (hj : j < bdh),
        mem.cell (fragAddr cta `output_local (i * bdh + j)) =
          ⟨.fp32, some (∑ kt : Fin k0, ∑ kk : Fin bde,
            upLogits ⟨b.bx * bt + i, tile_lt_prod hbx hi⟩
                     ⟨kt.val * bde + kk.val, tile_lt_prod (lt_of_lt_of_le kt.isLt (by omega)) kk.isLt⟩ *
            wDown ⟨b.by_ * bdh + j, tile_lt_prod hby hj⟩
                  ⟨kt.val * bde + kk.val, tile_lt_prod (lt_of_lt_of_le kt.isLt (by omega)) kk.isLt⟩)⟩) →
      ∃ efK,
        execLoopRange `k (execStmts .triv cta dimEnv · (sharedStage2KBody bt bdh bde))
          rem k0 ⟨{ memory := mem, names := allocNames, fixed := allocFixed,
                    floats := some (Expr.Floats.real .triv) }, allocShapes⟩ = .ok efK ∧
        efK.frame.names = allocNames ∧
        (∀ p : Addr, p.space = .global 0 → efK.frame.memory.cell p = σ.cell p) ∧
        (∀ i (hi : i < bt) j (hj : j < bdh),
          efK.frame.memory.cell (fragAddr cta `output_local (i * bdh + j)) =
            ⟨.fp32, some (sharedMoEStage2Spec upLogits wDown
              ⟨b.bx * bt + i, tile_lt_prod hbx hi⟩ ⟨b.by_ * bdh + j, tile_lt_prod hby hj⟩)⟩) := by
    intro rem
    induction rem with
    | zero =>
      intro k0 hsum mem hglob hO
      have hk0 : k0 = gridE := by omega
      subst k0
      refine ⟨_, rfl, rfl, hglob, ?_⟩
      intro i hi j hj
      rw [hO i hi j hj]
      congr 2
      let f : Nat → ℝ := fun c =>
        if hc : c < gridE * bde then
          upLogits ⟨b.bx * bt + i, tile_lt_prod hbx hi⟩ ⟨c, hc⟩ *
          wDown ⟨b.by_ * bdh + j, tile_lt_prod hby hj⟩ ⟨c, hc⟩
        else 0
      have h1 : (∑ kt : Fin gridE, ∑ kk : Fin bde,
          upLogits ⟨b.bx * bt + i, tile_lt_prod hbx hi⟩ ⟨kt.val * bde + kk.val, tile_lt_prod kt.isLt kk.isLt⟩ *
          wDown ⟨b.by_ * bdh + j, tile_lt_prod hby hj⟩ ⟨kt.val * bde + kk.val, tile_lt_prod kt.isLt kk.isLt⟩) =
          ∑ kt : Fin gridE, ∑ kk : Fin bde, f (kt.val * bde + kk.val) :=
        Finset.sum_congr rfl fun kt _ => Finset.sum_congr rfl fun kk _ => by
          simp [f, tile_lt_prod kt.isLt kk.isLt]
      rw [h1, gemmDot_sum_tiles]
      unfold sharedMoEStage2Spec expertStage2Spec
      refine Finset.sum_congr rfl fun x _ => by simp [f, x.isLt]
    | succ r ih =>
      intro k0 hsum mem hglob hO
      have hk0lt : k0 < gridE := by omega
      have hk0bde31 : k0 * bde < 2^31 := lt_trans (mul_lt_prod_of_lt hk0lt hg.bde_pos) hg.dexpert_lt
      have hk031 : k0 < 2^31 := lt_of_le_of_lt (Nat.le_mul_of_pos_right k0 hg.bde_pos) hk0bde31
      let rSrcUp : Expr.Region :=
        ⟨addr `up_logits (b.bx * bt * (gridE * bde) + k0 * bde),
         [⟨bt, gridE * bde⟩, ⟨bde, 1⟩], d.toTileDType, false⟩
      let rSrcWd : Expr.Region :=
        ⟨addr `shared_W_down (b.by_ * bdh * (gridE * bde) + k0 * bde),
         [⟨bdh, gridE * bde⟩, ⟨bde, 1⟩], d.toTileDType, false⟩
      obtain ⟨m1, hm1, hm1R, hm1F⟩ := copyContract_rank2_run .triv cta rSrcUp rUpSh
        (by simp [rSrcUp, copySpace, addr, cta, blockCta])
        (by simp [rUpSh, copySpace, fragAddr])
        (moeDType_copyDTypes_self d rSrcUp rUpSh rfl rfl rfl rfl)
        rfl (by simp [rUpSh, denseAxes]) le_rfl
        (Or.inl (by simp [rSrcUp, rUpSh, addr, fragAddr]))
        (by simp [rSrcUp, isFragment, addr]) mem
      obtain ⟨m2, hm2, hm2R, hm2F⟩ := copyContract_rank2_run .triv cta rSrcWd rWdSh
        (by simp [rSrcWd, copySpace, addr, cta, blockCta])
        (by simp [rWdSh, copySpace, sharedAddr])
        (moeDType_copyDTypes_self d rSrcWd rWdSh rfl rfl rfl rfl)
        rfl (by simp [rWdSh, denseAxes]) le_rfl
        (Or.inl (by simp [rSrcWd, rWdSh, addr, sharedAddr]))
        (by simp [rSrcWd, isFragment, addr]) m1
      obtain ⟨m3, hm3, hm3R, hm3F⟩ := gemmContract_rs_transB_run cta rUpSh rWdSh rOut
        rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl
        (regName_ne VeriTile.TileLang.DSL.atomicName_toString_ne) m2
      have hglob3 : ∀ p : Addr, p.space = .global 0 → m3.cell p = σ.cell p := by
        intro p hp
        rw [hm3F p (fun hc => by have := (mem_cells_space hc).1; rw [hp] at this; cases this),
            hm2F p (fun hc => by have := (mem_cells_space hc).1; rw [hp] at this; cases this),
            hm1F p (fun hc => by have := (mem_cells_space hc).1; rw [hp] at this; cases this),
            hglob p hp]
      have hm2Up : ∀ i (hi : i < bt) kk (hkk : kk < bde),
          m2.cell (rUpSh.addrAt [i, kk]) =
            cellOf d (upLogits ⟨b.bx * bt + i, tile_lt_prod hbx hi⟩ ⟨k0 * bde + kk, tile_lt_prod hk0lt hkk⟩) := by
        intro i hi kk hkk
        rw [hm2F _ (fun hc => by have := (mem_cells_space hc).1; simp [rUpSh, rWdSh, dense2_addrAt, fragAddr, sharedAddr] at this),
            hm1R i hi kk hkk]
        have hidx : rSrcUp.addrAt [i, kk] =
            addr `up_logits ((b.bx * bt + i) * (gridE * bde) + (k0 * bde + kk)) := by
          simp only [rSrcUp, rank2_addrAt_eq, addr]; congr 1; ring
        rw [hidx, hglob _ rfl, hUp ⟨b.bx * bt + i, tile_lt_prod hbx hi⟩ ⟨k0 * bde + kk, tile_lt_prod hk0lt hkk⟩]
        exact copyCell_triv_fragment cta d _
      have hm2Wd : ∀ j (hj : j < bdh) kk (hkk : kk < bde),
          m2.cell (rWdSh.addrAt [j, kk]) =
            cellOf d (wDown ⟨b.by_ * bdh + j, tile_lt_prod hby hj⟩ ⟨k0 * bde + kk, tile_lt_prod hk0lt hkk⟩) := by
        intro j hj kk hkk
        rw [hm2R j hj kk hkk]
        have hidx : rSrcWd.addrAt [j, kk] =
            addr `shared_W_down ((b.by_ * bdh + j) * (gridE * bde) + (k0 * bde + kk)) := by
          simp only [rSrcWd, rank2_addrAt_eq, addr]; congr 1; ring
        rw [hidx, hm1F _ (fun hc => by have := (mem_cells_space hc).1; cases this),
            hglob _ rfl, hWd ⟨b.by_ * bdh + j, tile_lt_prod hby hj⟩ ⟨k0 * bde + kk, tile_lt_prod hk0lt hkk⟩]
        exact copyCell_triv_shared cta d _
      have hO3 : ∀ i (hi : i < bt) j (hj : j < bdh),
          m3.cell (fragAddr cta `output_local (i * bdh + j)) =
            ⟨.fp32, some (∑ kt : Fin (k0 + 1), ∑ kk : Fin bde,
              upLogits ⟨b.bx * bt + i, tile_lt_prod hbx hi⟩
                       ⟨kt.val * bde + kk.val, tile_lt_prod (lt_of_lt_of_le kt.isLt (by omega)) kk.isLt⟩ *
              wDown ⟨b.by_ * bdh + j, tile_lt_prod hby hj⟩
                    ⟨kt.val * bde + kk.val, tile_lt_prod (lt_of_lt_of_le kt.isLt (by omega)) kk.isLt⟩)⟩ := by
        intro i hi j hj
        have haddr : rOut.addrAt [i, j] = fragAddr cta `output_local (i * bdh + j) := by
          simp [rOut, dense2_addrAt, fragAddr]
        rw [← haddr, hm3R i hi j hj]
        have hm2O : m2.cell (rOut.addrAt [i, j]) = mem.cell (fragAddr cta `output_local (i * bdh + j)) := by
          rw [hm2F _ (fun hc => by have := (mem_cells_space hc).1; simp [rOut, rWdSh, dense2_addrAt, fragAddr, sharedAddr] at this),
              hm1F _ (fun hc => by
                have hreg := (mem_cells_space hc).2
                simp only [rOut, rUpSh, dense2_addrAt, fragAddr] at hreg
                exact regName_ne VeriTile.TileLang.DSL.atomicName_toString_ne hreg),
              haddr]
        rw [hm2O, hO i hi j hj]
        have hmap : ((List.range bde).map fun kk =>
            wmul (realValue (m2.cell (rUpSh.addrAt [i, kk]))) (realValue (m2.cell (rWdSh.addrAt [j, kk])))) =
            ((List.range bde).map fun kk =>
              ((if hkk : kk < bde then
                  upLogits ⟨b.bx * bt + i, tile_lt_prod hbx hi⟩ ⟨k0 * bde + kk, tile_lt_prod hk0lt hkk⟩ *
                  wDown ⟨b.by_ * bdh + j, tile_lt_prod hby hj⟩ ⟨k0 * bde + kk, tile_lt_prod hk0lt hkk⟩
                else 0 : ℝ) : WithBot ℝ)) := by
          refine List.map_congr_left fun kk hkk => ?_
          have hlt := List.mem_range.1 hkk
          rw [hm2Up i hi kk hlt, hm2Wd j hj kk hlt, cellOf_realValue, cellOf_realValue]
          simp only [wmul, Option.map₂, hlt, ↓reduceDIte]
          rfl
        rw [hmap, list_range_map_some_sum]
        simp only [realValue, accumCell, Fin.sum_univ_castSucc, Fin.val_castSucc, Fin.val_last]
        rw [show ((∑ k : Fin bde, if hkk : k.val < bde then
            upLogits ⟨b.bx * bt + i, tile_lt_prod hbx hi⟩ ⟨k0 * bde + k.val, tile_lt_prod hk0lt hkk⟩ *
            wDown ⟨b.by_ * bdh + j, tile_lt_prod hby hj⟩ ⟨k0 * bde + k.val, tile_lt_prod hk0lt hkk⟩
          else 0 : ℝ) : WithBot ℝ) =
          some (∑ kk : Fin bde,
            upLogits ⟨b.bx * bt + i, tile_lt_prod hbx hi⟩ ⟨k0 * bde + kk.val, tile_lt_prod hk0lt kk.isLt⟩ *
            wDown ⟨b.by_ * bdh + j, tile_lt_prod hby hj⟩ ⟨k0 * bde + kk.val, tile_lt_prod hk0lt kk.isLt⟩) from
          congrArg some (Finset.sum_congr rfl fun kk _ => by simp [kk.isLt])]
        rfl
      let mkFrame (m : DistState) : Expr.Frame :=
        { memory := m, names := (`k, .integer k0) :: allocNames, fixed := allocFixed,
          floats := some (Expr.Floats.real .triv) }
      have hevalMulBx : ∀ m, Expr.eval (mkFrame m) (.binary .mul (.ident `bx) (.integer bt)) = .ok (.integer (b.bx * bt)) :=
        fun m => eval_mul_nat (mkFrame m) (eval_ident _ rfl) (eval_integer _ hbt31) hbxbt31
      have hevalMulK : ∀ m, Expr.eval (mkFrame m) (.binary .mul (.ident `k) (.integer bde)) = .ok (.integer (k0 * bde)) :=
        fun m => eval_mul_nat (mkFrame m) (eval_ident _ rfl) (eval_integer _ hbde31) hk0bde31
      have hevalMulBy : ∀ m, Expr.eval (mkFrame m) (.binary .mul (.ident `by) (.integer bdh)) = .ok (.integer (b.by_ * bdh)) :=
        fun m => eval_mul_nat (mkFrame m) (eval_ident _ rfl) (eval_integer _ hbdh31) hbybdh31
      have hbody :
          execStmts .triv cta dimEnv ⟨mkFrame mem, allocShapes⟩ (sharedStage2KBody bt bdh bde) =
          .ok ⟨mkFrame m3, allocShapes⟩ := by
        unfold sharedStage2KBody
        simp only [execStmts_nil, execStmts_cons, execStmt_invoke, factoryLeaf, bind, Except.bind]
        rw [execInvoke_copy_origin2d_load .triv cta _ `up_logits `up_logits_shared _ _ (b.bx * bt) (k0 * bde)
              rGUp rUpSh bt bde (gridT * bt) (gridE * bde) m1 rfl rfl rfl rfl (hevalMulBx mem) (hevalMulK mem)
              (by simpa [rGUp, rSrcUp, addr] using hm1)]
        dsimp only
        rw [execInvoke_copy_origin2d_load .triv cta _ `shared_W_down `W_down_shared _ _ (b.by_ * bdh) (k0 * bde)
              rGWd rWdSh bdh bde (gridH * bdh) (gridE * bde) m2 rfl rfl rfl rfl (hevalMulBy m1) (hevalMulK m1)
              (by simpa [rGWd, rSrcWd, addr] using hm2)]
        dsimp only
        rw [execInvoke_gemm_transB_ok .triv cta _ `up_logits_shared `W_down_shared `output_local
              rUpSh rWdSh rOut [bt, bde] [bdh, bde] [bt, bdh] m3 rfl rfl rfl rfl rfl rfl hm3]
      obtain ⟨efK, hefK, hnamesK, hglobK, hOK⟩ := ih (k0 + 1) (by omega) m3 hglob3 hO3
      refine ⟨efK, ?_, hnamesK, hglobK, hOK⟩
      simp only [execLoopRange, hk031, ↓reduceIte, bind, Except.bind]
      change (execStmts .triv cta dimEnv ⟨mkFrame mem, allocShapes⟩ (sharedStage2KBody bt bdh bde) >>= _) = _
      rw [hbody]
      exact hefK
  have hglob1 : ∀ p : Addr, p.space = .global 0 → σ1.cell p = σ.cell p := fun p hp =>
    hclr1F p (fun hc => by have := (mem_cells_space hc).1; rw [hp] at this; cases this)
  have hO1 : ∀ i (hi : i < bt) j (hj : j < bdh), σ1.cell (fragAddr cta `output_local (i * bdh + j)) = ⟨.fp32, some 0⟩ := by
    intro i hi j hj
    have hmem : fragAddr cta `output_local (i * bdh + j) ∈ rOut.cells := by
      have hax : rOut.axes = [⟨bt, bdh⟩, ⟨bdh, 1⟩] := by simp [rOut, denseAxes]
      have := mem_cells_rank2 hax hi hj
      simpa [rOut, dense2_addrAt, fragAddr] using this
    exact hclr1R _ hmem
  obtain ⟨efK, hefK, hnamesK, hglobK, hOK⟩ :=
    hKLoop gridE 0 (Nat.zero_add gridE) σ1 hglob1 (fun i hi j hj => by simpa using hO1 i hi j hj)
  let rDstOut : Expr.Region :=
    ⟨addr `output (b.bx * bt * (gridH * bdh) + b.by_ * bdh),
     [⟨bt, gridH * bdh⟩, ⟨bdh, 1⟩], d.toTileDType, false⟩
  obtain ⟨σFinal, hcopyOut, hcopyOutR, hcopyOutF⟩ :=
    copyContract_rank2_run .triv cta rOut rDstOut
      (by simp [rOut, copySpace, fragAddr])
      (by simp [rDstOut, copySpace, addr, cta, blockCta])
      (moeDType_copyDTypes_fp32_to d rOut rDstOut rfl rfl rfl rfl)
      (by simp [rOut, denseAxes]; rfl) rfl (Nat.le_mul_of_pos_left bdh hg.gridH_pos)
      (Or.inl (by simp [rOut, rDstOut, fragAddr, addr]))
      (by simp [rDstOut, isFragment, addr]) efK.frame.memory
  refine ⟨σFinal, ?_, ?_, ?_⟩
  · unfold execProgramCta
    rw [moeForwardSharedStage2Program_accepted]
    have hbp := sharedStage2_bind_prim d bt bdh bde th ns
    cases hbind : moeForwardSharedStage2Program.bind (sharedBindings d bt bdh bde th ns) with
    | error e => rw [hbind] at hbp; cases hbp
    | ok bp =>
      rw [hbind] at hbp
      simp only [Except.map] at hbp
      cases hdef : bp.definition with
      | direct _ => rw [hdef] at hbp; cases hbp
      | factory outer macros prim ret =>
        rw [hdef] at hbp
        simp only [Except.ok.injEq, Option.some.injEq, Prod.mk.injEq] at hbp
        obtain ⟨hparams, hbodyEq⟩ := hbp
        have hceilT : moeCeilDiv (gridT * bt) bt = gridT := moeCeilDiv_mul_right hg.bt_pos
        have hceilE : moeCeilDiv (gridE * bde) bde = gridE := moeCeilDiv_mul_right hg.bde_pos
        have hceilH : moeCeilDiv (gridH * bdh) bdh = gridH := moeCeilDiv_mul_right hg.bdh_pos
        have hdtVal : evalTileDType d.toValue = .ok (d.toTileDType, false) := by cases d <;> rfl
        have hmulBx : Expr.eval efK.frame (.binary .mul (.ident `bx) (.integer bt)) = .ok (.integer (b.bx * bt)) :=
          eval_mul_nat efK.frame (eval_ident _ (by rw [hnamesK]; rfl))
            (eval_integer _ hbt31) hbxbt31
        have hmulBy : Expr.eval efK.frame (.binary .mul (.ident `by) (.integer bdh)) = .ok (.integer (b.by_ * bdh)) :=
          eval_mul_nat efK.frame (eval_ident _ (by rw [hnamesK]; rfl))
            (eval_integer _ hbdh31) hbybdh31
        have hlkOutK : lookupBuf efK.frame `output_local = .ok rOut := by
          unfold lookupBuf; rw [hnamesK]; rfl
        have hlkGOutK : lookupBuf efK.frame `output = .ok rGOut := by
          unfold lookupBuf; rw [hnamesK]; rfl
        have hfp32Val : evalTileDType (.ident `T.float32) = .ok (.fp32, false) := rfl
        have hlkNT : List.lookup `num_tokens (sharedDimEnv (gridT * bt) (gridH * bdh) (gridE * bde)) = some (gridT * bt) := rfl
        have hlkDH : List.lookup `dhidden (sharedDimEnv (gridT * bt) (gridH * bdh) (gridE * bde)) = some (gridH * bdh) := rfl
        have hlkDE : List.lookup `dexpert (sharedDimEnv (gridT * bt) (gridH * bdh) (gridE * bde)) = some (gridE * bde) := rfl
        have hbuildParams : buildGlobalParams
            (sharedDimEnv (gridT * bt) (gridH * bdh) (gridE * bde))
            [Parameter.tensor `up_logits (.tuple [.ident `num_tokens, .ident `dexpert]) d.toValue,
             Parameter.tensor `shared_W_down (.tuple [.ident `dhidden, .ident `dexpert]) d.toValue,
             Parameter.tensor `output (.tuple [.ident `num_tokens, .ident `dhidden]) d.toValue] =
            .ok [(`up_logits, .region rGUp), (`shared_W_down, .region rGWd),
                 (`output, .region rGOut)] := by
          simp [buildGlobalParams, evalShape, evalNatVal, hlkNT, hlkDH, hlkDE, hdtVal,
            rGUp, rGWd, rGOut, bind, Except.bind, pure, Except.pure]
        have hdimMap : List.mapM (fun x : Name × Nat =>
            if x.2 < 2 ^ 31 then Except.ok (x.1, Expr.Scalar.integer ↑x.2)
            else Except.error (toString "dimension " ++ toString x.1 ++ toString " exceeds signed int32"))
            (sharedDimEnv (gridT * bt) (gridH * bdh) (gridE * bde)) =
            (Except.ok [(`num_tokens, .integer ((gridT * bt : Nat) : Int)),
                        (`dhidden, .integer ((gridH * bdh : Nat) : Int)),
                        (`dexpert, .integer ((gridE * bde : Nat) : Int))] : Except String (List (Name × Expr.Scalar))) := by
          have h1 : gridT * bt < 2 ^ 31 := by have := hg.tokens_lt; omega
          have h2 : gridH * bdh < 2 ^ 31 := by have := hg.dhidden_lt; omega
          have h3 : gridE * bde < 2 ^ 31 := by have := hg.dexpert_lt; omega
          simp only [sharedDimEnv, List.mapM_cons, List.mapM_nil,
            h1, h2, h3, ↓reduceIte, bind, Except.bind, pure, Except.pure]
        have hbx31' : b.bx < 2 ^ 31 := by omega
        have hby31' : b.by_ < 2 ^ 31 := by omega
        simp only [hdef, hbodyEq, hparams, sharedStage2BoundBody,
          posArgs, List.filterMap, evalNatVal, hlkNT, hlkDH,
          hg.bt_pos, hg.bdh_pos, hceilT, hceilH,
          hbx, hby, hbz, hbx31', hby31',
          hbuildParams, hdimMap,
          decide_true, Bool.and_self, ↓reduceIte, beq_self_eq_true,
          bind, Except.bind, pure, Except.pure, List.cons_append, List.nil_append,
          List.map]
        simp only [execStmts_nil, execStmts_cons, execStmt_assign, execStmt_invoke, execStmt_loop,
          factoryLeaf, factoryLoop, bind, Except.bind]
        rw [execAlloc_2d _ _ _ `up_logits_shared false bt bde d.toValue d.toTileDType false hdtVal]; dsimp only
        rw [execAlloc_2d _ _ _ `W_down_shared true bdh bde d.toValue d.toTileDType false hdtVal]; dsimp only
        rw [execAlloc_2d _ _ _ `output_local false bt bdh (.ident `T.float32) .fp32 false hfp32Val]; dsimp only
        rw [execInvoke_swizzle10]; dsimp only
        rw [execInvoke_clear_ok .triv cta _ `output_local rOut σ1 rfl hclr1]; dsimp only
        simp only [posArgs, findKwArg, List.filterMap, List.findSome?,
          List.getElem?_cons_zero, beq_self_eq_true, evalNatVal, hlkDE,
          hg.bde_pos, hceilE, Bool.false_eq_true, ↓reduceIte, bind, Except.bind, pure, Except.pure]
        rw [show execLoopRange `k
            (fun x => execStmts .triv (blockCta { gx := gridT, gy := gridH, gz := 1 } b)
              (sharedDimEnv (gridT * bt) (gridH * bdh) (gridE * bde)) x (sharedStage2KBody bt bdh bde))
            gridE 0 _ = .ok efK from hefK]
        dsimp only
        rw [execInvoke_copy_origin2d_store .triv cta efK `output_local `output _ _
              (b.bx * bt) (b.by_ * bdh) rOut rGOut bt bdh (gridT * bt) (gridH * bdh) σFinal
              hlkOutK hlkGOutK rfl rfl hmulBx hmulBy (by simpa [rGOut, rDstOut, addr] using hcopyOut)]
  · intro i j
    have hidx : rDstOut.addrAt [i.val, j.val] =
        addr `output ((b.bx * bt + i.val) * (gridH * bdh) + (b.by_ * bdh + j.val)) := by
      simp only [rDstOut, rank2_addrAt_eq, addr]; congr 1; ring
    rw [← hidx, hcopyOutR i.val i.isLt j.val j.isLt]
    have haddrO : rOut.addrAt [i.val, j.val] = fragAddr cta `output_local (i.val * bdh + j.val) := by
      simp [rOut, dense2_addrAt, fragAddr]
    rw [haddrO, hOK i.val i.isLt j.val j.isLt]
    dsimp only [rDstOut, rOut, addr]
    exact copyCell_triv_global_from_fp32 d _
  · intro p hnot hp
    have hnotMem : p ∉ rDstOut.cells := by
      intro hmem
      rw [mem_cells, Region.addrs] at hmem
      obtain ⟨idx, hidx, rfl⟩ := List.mem_map.1 hmem
      have hb' := mem_indices.1 hidx
      rcases idx with _ | ⟨i, _ | ⟨j, _ | ⟨_, _⟩⟩⟩ <;> simp [Region.extents, rDstOut, inBounds] at hb'
      apply hnot hp
      refine ⟨rfl, i, hb'.1, j, hb'.2, ?_⟩
      simp only [rDstOut, rank2_addrAt_eq, addr]; ring
    rw [hcopyOutF p hnotMem, hglobK p hp]

/-! ## 6. Whole-Grid (`T.use_swizzle(10)`) & End-to-End Shared MoE Correctness -/

theorem sharedStage1_extractSwizzle :
    extractProgramSwizzle moeForwardSharedStage1Program = .ok ⟨10, .row, true⟩ := by
  unfold extractProgramSwizzle
  rw [moeForwardSharedStage1Program_tileOps]
  rfl

theorem sharedStage2_extractSwizzle :
    extractProgramSwizzle moeForwardSharedStage2Program = .ok ⟨10, .row, true⟩ := by
  unfold extractProgramSwizzle
  rw [moeForwardSharedStage2Program_tileOps]
  rfl

/-- Whole-grid swizzled (`T.use_swizzle(10)`) correctness of `moeForwardSharedStage1Program`. -/
theorem sharedStage1_grid_swizzled_correct
    (gridT gridH gridE bt bdh bde th ns : Nat) (d : MoEDType)
    (hg : SharedGeometry gridT gridH gridE bt bdh bde)
    (input : Fin (gridT * bt) → Fin (gridH * bdh) → ℝ)
    (wGate wUp : Fin (gridE * bde) → Fin (gridH * bdh) → ℝ)
    (σ : DistState)
    (hIn : LoadedSharedInput (gridT * bt) (gridH * bdh) d input σ)
    (hWg : LoadedSharedWeight2D `shared_W_gate (gridE * bde) (gridH * bdh) d wGate σ)
    (hWu : LoadedSharedWeight2D `shared_W_up (gridE * bde) (gridH * bdh) d wUp σ) :
    ∃ σ',
      execProgramGridSwizzled .triv moeForwardSharedStage1Program
        (sharedBindings d bt bdh bde th ns)
        (sharedDimEnv (gridT * bt) (gridH * bdh) (gridE * bde))
        ⟨gridT, gridE, 1⟩ σ = .ok σ' ∧
      LoadedSharedUpLogits (gridT * bt) (gridE * bde) d (sharedMoEStage1Spec input wGate wUp) σ' ∧
      (∀ (name : Name) (off : Nat), name.toString ≠ (`up_logits).toString →
        σ'.cell (addr name off) = σ.cell (addr name off)) := by
  let grid : GridDim := ⟨gridT, gridE, 1⟩
  let writes : BlockIdx → Addr → Prop := fun b p =>
    p.space = .global 0 ∧ p.region = ⟨(`up_logits).toString⟩ ∧
    ∃ i < bt, ∃ j < bde, p.offset = (b.bx * bt + i) * (gridE * bde) + (b.by_ * bde + j)
  let outVal : BlockIdx → Addr → MemCell := fun _ p =>
    if h1 : p.offset / (gridE * bde) < gridT * bt then
      cellOf d (sharedMoEStage1Spec input wGate wUp
        ⟨p.offset / (gridE * bde), h1⟩
        ⟨p.offset % (gridE * bde), Nat.mod_lt _ (Nat.mul_pos hg.gridE_pos hg.bde_pos)⟩)
    else cellOf d 0
  let Inv : DistState → Prop := fun s =>
    LoadedSharedInput (gridT * bt) (gridH * bdh) d input s ∧
    LoadedSharedWeight2D `shared_W_gate (gridE * bde) (gridH * bdh) d wGate s ∧
    LoadedSharedWeight2D `shared_W_up (gridE * bde) (gridH * bdh) d wUp s
  have hdePos : 0 < gridE * bde := Nat.mul_pos hg.gridE_pos hg.bde_pos
  have hcta : ∀ b, grid.InBounds b → ∀ s, Inv s →
      ∃ s', execProgramCta .triv moeForwardSharedStage1Program
        (sharedBindings d bt bdh bde th ns)
        (sharedDimEnv (gridT * bt) (gridH * bdh) (gridE * bde))
        grid b s = .ok s' ∧ Inv s' ∧
        (∀ p, writes b p → s'.cell p = outVal b p) ∧
        (∀ p, ¬ writes b p → p.space = .global 0 → s'.cell p = s.cell p) := by
    intro b hb s ⟨hInS, hWgS, hWuS⟩
    obtain ⟨s', hrun, hread, hframe⟩ :=
      sharedStage1_cta_correct gridT gridH gridE bt bdh bde th ns d hg input wGate wUp b hb s hInS hWgS hWuS
    have hInv' : Inv s' := by
      refine ⟨fun t k => ?_, fun r c => ?_, fun r c => ?_⟩
      · rw [hframe _ (fun _ h => regName_ne VeriTile.TileLang.DSL.atomicName_toString_ne h.1) rfl]
        exact hInS t k
      · rw [hframe _ (fun _ h => regName_ne VeriTile.TileLang.DSL.atomicName_toString_ne h.1) rfl]
        exact hWgS r c
      · rw [hframe _ (fun _ h => regName_ne VeriTile.TileLang.DSL.atomicName_toString_ne h.1) rfl]
        exact hWuS r c
    refine ⟨s', hrun, hInv', ?_, fun p hnw hp => hframe p (fun _ hw => hnw ⟨hp, hw⟩) hp⟩
    intro p ⟨hpSp, hpReg, i, hi, j, hj, hpOff⟩
    have hpEq : p = addr `up_logits ((b.bx * bt + i) * (gridE * bde) + (b.by_ * bde + j)) := by
      cases p; simp only [addr, Addr.mk.injEq] at hpSp hpReg hpOff ⊢; exact ⟨hpSp, hpReg, hpOff⟩
    rw [hpEq, hread ⟨i, hi⟩ ⟨j, hj⟩]
    have hcolLt : b.by_ * bde + j < gridE * bde := tile_lt_prod hb.2.1 hj
    have hrowLt : b.bx * bt + i < gridT * bt := tile_lt_prod hb.1 hi
    have hdiv : ((b.bx * bt + i) * (gridE * bde) + (b.by_ * bde + j)) / (gridE * bde) = b.bx * bt + i := by
      rw [Nat.mul_comm, Nat.mul_add_div hdePos, Nat.div_eq_of_lt hcolLt, Nat.add_zero]
    have hmod : ((b.bx * bt + i) * (gridE * bde) + (b.by_ * bde + j)) % (gridE * bde) = b.by_ * bde + j := by
      rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hcolLt]
    simp only [outVal, addr, hdiv, hmod, hrowLt, ↓reduceDIte]
  have hdisj : ∀ b₁ b₂, grid.InBounds b₁ → grid.InBounds b₂ → b₁ ≠ b₂ →
      ∀ p, writes b₁ p → ¬ writes b₂ p := by
    intro b₁ b₂ hb₁ hb₂ hne p ⟨_, _, i₁, hi₁, j₁, hj₁, ho₁⟩ ⟨_, _, i₂, hi₂, j₂, hj₂, ho₂⟩
    have hEq := ho₁.symm.trans ho₂
    have hc1 : b₁.by_ * bde + j₁ < gridE * bde := tile_lt_prod hb₁.2.1 hj₁
    have hc2 : b₂.by_ * bde + j₂ < gridE * bde := tile_lt_prod hb₂.2.1 hj₂
    have hrEq : b₁.bx * bt + i₁ = b₂.bx * bt + i₂ := by
      have hd := congrArg (· / (gridE * bde)) hEq
      simpa [Nat.mul_comm _ (gridE * bde), Nat.mul_add_div hdePos,
        Nat.div_eq_of_lt hc1, Nat.div_eq_of_lt hc2] using hd
    have hcEq : b₁.by_ * bde + j₁ = b₂.by_ * bde + j₂ := by
      rw [hrEq] at hEq; omega
    have hbxEq : b₁.bx = b₂.bx := by
      have hd := congrArg (· / bt) hrEq
      simpa [Nat.mul_comm _ bt, Nat.mul_add_div hg.bt_pos,
        Nat.div_eq_of_lt hi₁, Nat.div_eq_of_lt hi₂] using hd
    have hbyEq : b₁.by_ = b₂.by_ := by
      have hd := congrArg (· / bde) hcEq
      simpa [Nat.mul_comm _ bde, Nat.mul_add_div hg.bde_pos,
        Nat.div_eq_of_lt hj₁, Nat.div_eq_of_lt hj₂] using hd
    have hbzEq : b₁.bz = b₂.bz := by have : b₁.bz < 1 := hb₁.2.2; have : b₂.bz < 1 := hb₂.2.2; omega
    exact hne (by cases b₁; cases b₂; simp_all)
  have hperm := UseSwizzle.swizzledBlocks_perm (cfg := ⟨10, .row, true⟩) (g := grid)
    ⟨hg.gridT_pos, hg.gridE_pos, Nat.zero_lt_one⟩ (Or.inr (by decide))
  have hnd : (swizzledBlocks ⟨10, .row, true⟩ grid).Nodup :=
    hperm.nodup_iff.mpr (UseSwizzle.gridBlocks_nodup grid)
  have hin : ∀ b ∈ swizzledBlocks ⟨10, .row, true⟩ grid, grid.InBounds b := fun b hb =>
    UseSwizzle.mem_gridBlocks.mp (hperm.subset hb)
  have hfold : ∀ (bs : List BlockIdx), (∀ b ∈ bs, grid.InBounds b) → bs.Nodup →
      ∀ s₀, Inv s₀ →
        ∃ s', execProgramGrid .triv moeForwardSharedStage1Program
            (sharedBindings d bt bdh bde th ns)
            (sharedDimEnv (gridT * bt) (gridH * bdh) (gridE * bde)) grid bs s₀ = .ok s' ∧
          Inv s' ∧
          (∀ b ∈ bs, ∀ p, writes b p → s'.cell p = outVal b p) ∧
          (∀ p, p.space = .global 0 → (∀ b ∈ bs, ¬ writes b p) → s'.cell p = s₀.cell p) := by
    intro bs
    induction bs with
    | nil => intro _ _ s₀ hI; exact ⟨s₀, rfl, hI, fun _ h => absurd h List.not_mem_nil, fun _ _ _ => rfl⟩
    | cons b bs ih =>
      intro hInB hndB s₀ hI
      rw [List.nodup_cons] at hndB
      have hbIn := hInB b List.mem_cons_self
      obtain ⟨s₁, hr₁, hI₁, hw₁, hf₁⟩ := hcta b hbIn s₀ hI
      obtain ⟨s₂, hr₂, hI₂, hw₂, hf₂⟩ := ih (fun x hx => hInB x (List.mem_cons_of_mem _ hx)) hndB.2 s₁ hI₁
      refine ⟨s₂, ?_, hI₂, ?_, ?_⟩
      · simp only [execProgramGrid, UseSwizzle.runGrid, Erase.runSteps_cons, bind, Except.bind, hr₁]
        exact hr₂
      · intro b' hb' p hp
        rcases List.mem_cons.1 hb' with rfl | hmem
        · rw [hf₂ p hp.1 (fun x hx hwx =>
            hdisj b' x hbIn (hInB x (List.mem_cons_of_mem _ hx)) (fun h => hndB.1 (h ▸ hx)) p hp hwx)]
          exact hw₁ p hp
        · exact hw₂ b' hmem p hp
      · intro p hpS hnw
        rw [hf₂ p hpS (fun x hx => hnw x (List.mem_cons_of_mem _ hx)),
            hf₁ p (hnw b List.mem_cons_self) hpS]
  obtain ⟨σ', hrun, _, hw, hf⟩ := hfold _ hin hnd σ ⟨hIn, hWg, hWu⟩
  refine ⟨σ', ?_, ?_, ?_⟩
  · unfold execProgramGridSwizzled
    simp only [bind, Except.bind, sharedStage1_extractSwizzle,
      hg.gridT_pos, hg.gridE_pos, decide_true, Bool.and_self]
    exact hrun
  · intro t e
    let b : BlockIdx := ⟨t.val / bt, e.val / bde, 0⟩
    have hbIn : grid.InBounds b :=
      ⟨Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq t.isLt (Nat.mul_comm gridT bt)),
       Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq e.isLt (Nat.mul_comm gridE bde)), Nat.zero_lt_one⟩
    have hbMem : b ∈ swizzledBlocks ⟨10, .row, true⟩ grid :=
      hperm.symm.subset (UseSwizzle.mem_gridBlocks.mpr hbIn)
    have hdivT : b.bx * bt + t.val % bt = t.val := by
      simp only [b]; rw [Nat.mul_comm]; exact Nat.div_add_mod t.val bt
    have hdivE : b.by_ * bde + e.val % bde = e.val := by
      simp only [b]; rw [Nat.mul_comm]; exact Nat.div_add_mod e.val bde
    have hwp : writes b (addr `up_logits (t.val * (gridE * bde) + e.val)) :=
      ⟨rfl, rfl, t.val % bt, Nat.mod_lt _ hg.bt_pos, e.val % bde, Nat.mod_lt _ hg.bde_pos,
       by dsimp only [addr]; rw [hdivT, hdivE]⟩
    have hcell := hw b hbMem _ hwp
    have hdiv : (t.val * (gridE * bde) + e.val) / (gridE * bde) = t.val := by
      rw [Nat.mul_comm, Nat.mul_add_div hdePos, Nat.div_eq_of_lt e.isLt, Nat.add_zero]
    have hmod : (t.val * (gridE * bde) + e.val) % (gridE * bde) = e.val := by
      rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt e.isLt]
    dsimp only [outVal, addr] at hcell
    simp only [hdiv, hmod, t.isLt, ↓reduceDIte] at hcell
    exact hcell
  · intro name off hne
    refine hf (addr name off) rfl (fun b _ hwb => ?_)
    exact hne (congrArg VeriTile.Triton.Region.name hwb.2.1)

/-- Whole-grid swizzled (`T.use_swizzle(10)`) correctness of `moeForwardSharedStage2Program`. -/
theorem sharedStage2_grid_swizzled_correct
    (gridT gridH gridE bt bdh bde th ns : Nat) (d : MoEDType)
    (hg : SharedGeometry gridT gridH gridE bt bdh bde)
    (upLogits : Fin (gridT * bt) → Fin (gridE * bde) → ℝ)
    (wDown : Fin (gridH * bdh) → Fin (gridE * bde) → ℝ)
    (σ : DistState)
    (hUp : LoadedSharedUpLogits (gridT * bt) (gridE * bde) d upLogits σ)
    (hWd : LoadedSharedWeight2D `shared_W_down (gridH * bdh) (gridE * bde) d wDown σ) :
    ∃ σ',
      execProgramGridSwizzled .triv moeForwardSharedStage2Program
        (sharedBindings d bt bdh bde th ns)
        (sharedDimEnv (gridT * bt) (gridH * bdh) (gridE * bde))
        ⟨gridT, gridH, 1⟩ σ = .ok σ' ∧
      (∀ (t : Fin (gridT * bt)) (h : Fin (gridH * bdh)),
        σ'.cell (addr `output (t.val * (gridH * bdh) + h.val)) =
          cellOf d (sharedMoEStage2Spec upLogits wDown t h)) ∧
      (∀ (name : Name) (off : Nat), name.toString ≠ (`output).toString →
        σ'.cell (addr name off) = σ.cell (addr name off)) := by
  let grid : GridDim := ⟨gridT, gridH, 1⟩
  let writes : BlockIdx → Addr → Prop := fun b p =>
    p.space = .global 0 ∧ p.region = ⟨(`output).toString⟩ ∧
    ∃ i < bt, ∃ j < bdh, p.offset = (b.bx * bt + i) * (gridH * bdh) + (b.by_ * bdh + j)
  let outVal : BlockIdx → Addr → MemCell := fun _ p =>
    if h1 : p.offset / (gridH * bdh) < gridT * bt then
      cellOf d (sharedMoEStage2Spec upLogits wDown
        ⟨p.offset / (gridH * bdh), h1⟩
        ⟨p.offset % (gridH * bdh), Nat.mod_lt _ (Nat.mul_pos hg.gridH_pos hg.bdh_pos)⟩)
    else cellOf d 0
  let Inv : DistState → Prop := fun s =>
    LoadedSharedUpLogits (gridT * bt) (gridE * bde) d upLogits s ∧
    LoadedSharedWeight2D `shared_W_down (gridH * bdh) (gridE * bde) d wDown s
  have hdhPos : 0 < gridH * bdh := Nat.mul_pos hg.gridH_pos hg.bdh_pos
  have hcta : ∀ b, grid.InBounds b → ∀ s, Inv s →
      ∃ s', execProgramCta .triv moeForwardSharedStage2Program
        (sharedBindings d bt bdh bde th ns)
        (sharedDimEnv (gridT * bt) (gridH * bdh) (gridE * bde))
        grid b s = .ok s' ∧ Inv s' ∧
        (∀ p, writes b p → s'.cell p = outVal b p) ∧
        (∀ p, ¬ writes b p → p.space = .global 0 → s'.cell p = s.cell p) := by
    intro b hb s ⟨hUpS, hWdS⟩
    obtain ⟨s', hrun, hread, hframe⟩ :=
      sharedStage2_cta_correct gridT gridH gridE bt bdh bde th ns d hg upLogits wDown b hb s hUpS hWdS
    have hInv' : Inv s' := by
      refine ⟨fun t e => ?_, fun r c => ?_⟩
      · rw [hframe _ (fun _ h => regName_ne VeriTile.TileLang.DSL.atomicName_toString_ne h.1) rfl]
        exact hUpS t e
      · rw [hframe _ (fun _ h => regName_ne VeriTile.TileLang.DSL.atomicName_toString_ne h.1) rfl]
        exact hWdS r c
    refine ⟨s', hrun, hInv', ?_, fun p hnw hp => hframe p (fun _ hw => hnw ⟨hp, hw⟩) hp⟩
    intro p ⟨hpSp, hpReg, i, hi, j, hj, hpOff⟩
    have hpEq : p = addr `output ((b.bx * bt + i) * (gridH * bdh) + (b.by_ * bdh + j)) := by
      cases p; simp only [addr, Addr.mk.injEq] at hpSp hpReg hpOff ⊢; exact ⟨hpSp, hpReg, hpOff⟩
    rw [hpEq, hread ⟨i, hi⟩ ⟨j, hj⟩]
    have hcolLt : b.by_ * bdh + j < gridH * bdh := tile_lt_prod hb.2.1 hj
    have hrowLt : b.bx * bt + i < gridT * bt := tile_lt_prod hb.1 hi
    have hdiv : ((b.bx * bt + i) * (gridH * bdh) + (b.by_ * bdh + j)) / (gridH * bdh) = b.bx * bt + i := by
      rw [Nat.mul_comm, Nat.mul_add_div hdhPos, Nat.div_eq_of_lt hcolLt, Nat.add_zero]
    have hmod : ((b.bx * bt + i) * (gridH * bdh) + (b.by_ * bdh + j)) % (gridH * bdh) = b.by_ * bdh + j := by
      rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hcolLt]
    simp only [outVal, addr, hdiv, hmod, hrowLt, ↓reduceDIte]
  have hdisj : ∀ b₁ b₂, grid.InBounds b₁ → grid.InBounds b₂ → b₁ ≠ b₂ →
      ∀ p, writes b₁ p → ¬ writes b₂ p := by
    intro b₁ b₂ hb₁ hb₂ hne p ⟨_, _, i₁, hi₁, j₁, hj₁, ho₁⟩ ⟨_, _, i₂, hi₂, j₂, hj₂, ho₂⟩
    have hEq := ho₁.symm.trans ho₂
    have hc1 : b₁.by_ * bdh + j₁ < gridH * bdh := tile_lt_prod hb₁.2.1 hj₁
    have hc2 : b₂.by_ * bdh + j₂ < gridH * bdh := tile_lt_prod hb₂.2.1 hj₂
    have hrEq : b₁.bx * bt + i₁ = b₂.bx * bt + i₂ := by
      have hd := congrArg (· / (gridH * bdh)) hEq
      simpa [Nat.mul_comm _ (gridH * bdh), Nat.mul_add_div hdhPos,
        Nat.div_eq_of_lt hc1, Nat.div_eq_of_lt hc2] using hd
    have hcEq : b₁.by_ * bdh + j₁ = b₂.by_ * bdh + j₂ := by
      rw [hrEq] at hEq; omega
    have hbxEq : b₁.bx = b₂.bx := by
      have hd := congrArg (· / bt) hrEq
      simpa [Nat.mul_comm _ bt, Nat.mul_add_div hg.bt_pos,
        Nat.div_eq_of_lt hi₁, Nat.div_eq_of_lt hi₂] using hd
    have hbyEq : b₁.by_ = b₂.by_ := by
      have hd := congrArg (· / bdh) hcEq
      simpa [Nat.mul_comm _ bdh, Nat.mul_add_div hg.bdh_pos,
        Nat.div_eq_of_lt hj₁, Nat.div_eq_of_lt hj₂] using hd
    have hbzEq : b₁.bz = b₂.bz := by have : b₁.bz < 1 := hb₁.2.2; have : b₂.bz < 1 := hb₂.2.2; omega
    exact hne (by cases b₁; cases b₂; simp_all)
  have hperm := UseSwizzle.swizzledBlocks_perm (cfg := ⟨10, .row, true⟩) (g := grid)
    ⟨hg.gridT_pos, hg.gridH_pos, Nat.zero_lt_one⟩ (Or.inr (by decide))
  have hnd : (swizzledBlocks ⟨10, .row, true⟩ grid).Nodup :=
    hperm.nodup_iff.mpr (UseSwizzle.gridBlocks_nodup grid)
  have hin : ∀ b ∈ swizzledBlocks ⟨10, .row, true⟩ grid, grid.InBounds b := fun b hb =>
    UseSwizzle.mem_gridBlocks.mp (hperm.subset hb)
  have hfold : ∀ (bs : List BlockIdx), (∀ b ∈ bs, grid.InBounds b) → bs.Nodup →
      ∀ s₀, Inv s₀ →
        ∃ s', execProgramGrid .triv moeForwardSharedStage2Program
            (sharedBindings d bt bdh bde th ns)
            (sharedDimEnv (gridT * bt) (gridH * bdh) (gridE * bde)) grid bs s₀ = .ok s' ∧
          Inv s' ∧
          (∀ b ∈ bs, ∀ p, writes b p → s'.cell p = outVal b p) ∧
          (∀ p, p.space = .global 0 → (∀ b ∈ bs, ¬ writes b p) → s'.cell p = s₀.cell p) := by
    intro bs
    induction bs with
    | nil => intro _ _ s₀ hI; exact ⟨s₀, rfl, hI, fun _ h => absurd h List.not_mem_nil, fun _ _ _ => rfl⟩
    | cons b bs ih =>
      intro hInB hndB s₀ hI
      rw [List.nodup_cons] at hndB
      have hbIn := hInB b List.mem_cons_self
      obtain ⟨s₁, hr₁, hI₁, hw₁, hf₁⟩ := hcta b hbIn s₀ hI
      obtain ⟨s₂, hr₂, hI₂, hw₂, hf₂⟩ := ih (fun x hx => hInB x (List.mem_cons_of_mem _ hx)) hndB.2 s₁ hI₁
      refine ⟨s₂, ?_, hI₂, ?_, ?_⟩
      · simp only [execProgramGrid, UseSwizzle.runGrid, Erase.runSteps_cons, bind, Except.bind, hr₁]
        exact hr₂
      · intro b' hb' p hp
        rcases List.mem_cons.1 hb' with rfl | hmem
        · rw [hf₂ p hp.1 (fun x hx hwx =>
            hdisj b' x hbIn (hInB x (List.mem_cons_of_mem _ hx)) (fun h => hndB.1 (h ▸ hx)) p hp hwx)]
          exact hw₁ p hp
        · exact hw₂ b' hmem p hp
      · intro p hpS hnw
        rw [hf₂ p hpS (fun x hx => hnw x (List.mem_cons_of_mem _ hx)),
            hf₁ p (hnw b List.mem_cons_self) hpS]
  obtain ⟨σ', hrun, _, hw, hf⟩ := hfold _ hin hnd σ ⟨hUp, hWd⟩
  refine ⟨σ', ?_, ?_, ?_⟩
  · unfold execProgramGridSwizzled
    simp only [bind, Except.bind, sharedStage2_extractSwizzle,
      hg.gridT_pos, hg.gridH_pos, decide_true, Bool.and_self]
    exact hrun
  · intro t h
    let b : BlockIdx := ⟨t.val / bt, h.val / bdh, 0⟩
    have hbIn : grid.InBounds b :=
      ⟨Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq t.isLt (Nat.mul_comm gridT bt)),
       Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq h.isLt (Nat.mul_comm gridH bdh)), Nat.zero_lt_one⟩
    have hbMem : b ∈ swizzledBlocks ⟨10, .row, true⟩ grid :=
      hperm.symm.subset (UseSwizzle.mem_gridBlocks.mpr hbIn)
    have hdivT : b.bx * bt + t.val % bt = t.val := by
      simp only [b]; rw [Nat.mul_comm]; exact Nat.div_add_mod t.val bt
    have hdivH : b.by_ * bdh + h.val % bdh = h.val := by
      simp only [b]; rw [Nat.mul_comm]; exact Nat.div_add_mod h.val bdh
    have hwp : writes b (addr `output (t.val * (gridH * bdh) + h.val)) :=
      ⟨rfl, rfl, t.val % bt, Nat.mod_lt _ hg.bt_pos, h.val % bdh, Nat.mod_lt _ hg.bdh_pos,
       by dsimp only [addr]; rw [hdivT, hdivH]⟩
    have hcell := hw b hbMem _ hwp
    have hdiv : (t.val * (gridH * bdh) + h.val) / (gridH * bdh) = t.val := by
      rw [Nat.mul_comm, Nat.mul_add_div hdhPos, Nat.div_eq_of_lt h.isLt, Nat.add_zero]
    have hmod : (t.val * (gridH * bdh) + h.val) % (gridH * bdh) = h.val := by
      rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt h.isLt]
    dsimp only [outVal, addr] at hcell
    simp only [hdiv, hmod, t.isLt, ↓reduceDIte] at hcell
    exact hcell
  · intro name off hne
    refine hf (addr name off) rfl (fun b _ hwb => ?_)
    exact hne (congrArg VeriTile.Triton.Region.name hwb.2.1)

/-- End-to-end two-stage execution of `moeForwardSharedStage1Program` followed by
`moeForwardSharedStage2Program` through `execProgramGridSwizzled` (`T.use_swizzle(10)`). -/
def execSharedMoESwizzled (R : RoundingModel)
    (gridT gridH gridE bt bdh bde th ns : Nat) (d : MoEDType) (σ : DistState) :
    Except String DistState := do
  let σMid ← execProgramGridSwizzled R moeForwardSharedStage1Program
    (sharedBindings d bt bdh bde th ns)
    (sharedDimEnv (gridT * bt) (gridH * bdh) (gridE * bde))
    ⟨gridT, gridE, 1⟩ σ
  execProgramGridSwizzled R moeForwardSharedStage2Program
    (sharedBindings d bt bdh bde th ns)
    (sharedDimEnv (gridT * bt) (gridH * bdh) (gridE * bde))
    ⟨gridT, gridH, 1⟩ σMid

/-- End-to-end parametric correctness of `moe_forward_tilelang_shared` (Stage 1 + Stage 2,
swizzled with `T.use_swizzle(10)`) against `Contract.sharedMoESpec`. -/
theorem sharedMoE_end_to_end_correct
    (gridT gridH gridE bt bdh bde th ns : Nat) (d : MoEDType)
    (hg : SharedGeometry gridT gridH gridE bt bdh bde)
    (input : Fin (gridT * bt) → Fin (gridH * bdh) → ℝ)
    (wGate wUp : Fin (gridE * bde) → Fin (gridH * bdh) → ℝ)
    (wDown : Fin (gridH * bdh) → Fin (gridE * bde) → ℝ)
    (σ : DistState)
    (hIn : LoadedSharedInput (gridT * bt) (gridH * bdh) d input σ)
    (hWg : LoadedSharedWeight2D `shared_W_gate (gridE * bde) (gridH * bdh) d wGate σ)
    (hWu : LoadedSharedWeight2D `shared_W_up (gridE * bde) (gridH * bdh) d wUp σ)
    (hWd : LoadedSharedWeight2D `shared_W_down (gridH * bdh) (gridE * bde) d wDown σ) :
    ∃ σFinal,
      execSharedMoESwizzled .triv gridT gridH gridE bt bdh bde th ns d σ = .ok σFinal ∧
      (∀ (t : Fin (gridT * bt)) (h : Fin (gridH * bdh)),
        σFinal.cell (addr `output (t.val * (gridH * bdh) + h.val)) =
          cellOf d (sharedMoESpec input wGate wUp wDown t h)) ∧
      (∀ (name : Name) (off : Nat),
        name.toString ≠ (`up_logits).toString →
        name.toString ≠ (`output).toString →
        σFinal.cell (addr name off) = σ.cell (addr name off)) := by
  obtain ⟨σMid, h1, hUpMid, hFr1⟩ :=
    sharedStage1_grid_swizzled_correct gridT gridH gridE bt bdh bde th ns d hg input wGate wUp σ hIn hWg hWu
  have hWdMid : LoadedSharedWeight2D `shared_W_down (gridH * bdh) (gridE * bde) d wDown σMid := by
    intro r c
    rw [hFr1 `shared_W_down _ VeriTile.TileLang.DSL.atomicName_toString_ne]
    exact hWd r c
  obtain ⟨σFinal, h2, hOutFinal, hFr2⟩ :=
    sharedStage2_grid_swizzled_correct gridT gridH gridE bt bdh bde th ns d hg
      (sharedMoEStage1Spec input wGate wUp) wDown σMid hUpMid hWdMid
  refine ⟨σFinal, ?_, hOutFinal, ?_⟩
  · unfold execSharedMoESwizzled
    simp only [bind, Except.bind, h1]
    exact h2
  · intro name off hneUp hneOut
    rw [hFr2 name off hneOut]
    exact hFr1 name off hneUp

/-! ## 7. Axiom & Trust-Assumption Audits -/

#axiomsClean execParallel2D_siluMul_list
#axiomsClean sharedStage1_cta_correct
#axiomsClean sharedStage2_cta_correct
#axiomsClean sharedStage1_grid_swizzled_correct
#axiomsClean sharedStage2_grid_swizzled_correct
#axiomsClean sharedMoE_end_to_end_correct

#print_trust_assumptions sharedStage1_grid_swizzled_correct
#print_trust_assumptions sharedStage2_grid_swizzled_correct
#print_trust_assumptions sharedMoE_end_to_end_correct

end
end VeriTile.Bench.TileLang.FusedMoE.Shared
