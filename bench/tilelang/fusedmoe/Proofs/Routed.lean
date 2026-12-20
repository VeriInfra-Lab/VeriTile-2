import bench.tilelang.fusedmoe.Proofs.Shared

/-! # AST-Driven Correctness & Negative-Control Proofs for TileLang Routed Fused MoE (`#192`)

Proves end-to-end real-semantics correctness of `moeForwardRoutedStage1Program` and
`moeForwardRoutedStage2Program` (`Kernels.lean`) directly through the AST executor
`AstExec.execProgramGridSwizzled` (`T.use_swizzle(10)`) against `Contract.routedMoEStage1Spec`,
`Contract.routedMoEStage2Spec`, and `Contract.routedMoESpec`, for all admitted shapes, block sizes,
thread counts, `num_stages`, storage dtypes (`MoEDType`: `fp16`, `bf16`, `fp32`), and arbitrary
per-expert token counts (including empty experts, non-multiple group sizes, and padding CTAs with
`actual_rows = 0`), with full global frame preservation outside active rows `< groupSum`.

Also proves AST-level negative controls by executing mutated quoted TileLang programs through the
exact same `execProgramGridSwizzled`:
- `moeForwardRoutedStage1WrongExpertProgram`: indexes `routed_expert_gate[0, ...]` and
  `routed_expert_up[0, ...]` instead of `cur_group_idx`; disagrees with `routedMoEStage1Spec`.
- `moeForwardRoutedStage2WrongExpertProgram`: indexes `routed_expert_down[0, ...]` instead of
  `cur_group_idx`; disagrees with `routedMoEStage2Spec`.
- `moeForwardRoutedStage2UnweightedProgram`: omits `* routed_expert_weights[m_start + i]`;
  disagrees with `routedMoEStage2Spec`. -/
namespace VeriTile.Bench.TileLang.FusedMoE.Routed

open Lean BigOperators
open VeriTile.Dist VeriTile.Triton VeriTile.TileLang VeriTile.TileLang.Ops
open VeriTile.TileLang.Expr VeriTile.TileLang.UseSwizzle
open VeriTile.Bench.TileLang.FusedMoE VeriTile.Bench.TileLang.FusedMoE.Contract
open VeriTile.Bench.TileLang.FusedMoE.AstExec VeriTile.Bench.TileLang.FusedMoE.Shared

noncomputable section
set_option maxHeartbeats 2000000

/-! ## 1. Routed AST Expression, Prelude, and Slice-Copy Helpers -/

theorem int32_ofInt_toInt_nat {n : Nat} (hn : n < 2 ^ 31) :
    (Int32.ofInt (n : Int)).toInt = (n : Int) := by
  rw [Int32.toInt_ofInt, Int.bmod_def]
  have hsz : (Int32.size : Int) = 2 ^ 32 := rfl
  rw [hsz]
  have hmod : (n : Int) % (2 ^ 32 : Int) = (n : Int) :=
    Int.emod_eq_of_lt (by omega) (by omega)
  rw [hmod]
  split_ifs <;> omega

theorem storeCell_global_triv (d : MoEDType) (v : ℝ) :
    Expr.storeCell .triv (.global 0) d.toFloatDType .fp32 (some v) = cellOf d v := by
  cases d <;> rfl

theorem wider_fp32_moe (d : MoEDType) :
    (if FloatDType.fp32 == d.toFloatDType then Except.ok FloatDType.fp32
     else if FloatDType.fp32 == FloatDType.fp32 || d.toFloatDType == FloatDType.fp32 then
       Except.ok FloatDType.fp32
     else Except.error "float16 against bfloat16 needs an explicit cast") =
      (Except.ok FloatDType.fp32 : Except String FloatDType) := by
  cases d <;> rfl

open private read narrow floats floatOfTile from VeriTile.TileLang.DSL.Expr in
theorem read_int32_cell (f : Expr.Frame) (p : Addr) (n : Nat) (hn : n < 2 ^ 31)
    (hcell : f.memory.cell p = intCellOf n) :
    read f ⟨p, [], .int, false⟩ = .ok (.integer n) := by
  rcases f with ⟨mem, names, fixed, fl⟩
  dsimp only at hcell
  have hread : ∀ (fr : Expr.Frame) (r : Expr.Region), read fr r = (do
      unless r.axes.isEmpty do throw "vector-valued slice load is unsupported"
      let cell := fr.memory.cell r.base
      match r.dtype with
      | .int =>
        let some i := cell.readAs .int | throw "buffer cell is not an integer"
        return if r.int64 then .int64 (Int64.ofInt i).toInt else .integer (narrow i)
      | .bool =>
        let some b := cell.readAs .bool | throw "buffer cell is not boolean"
        return .boolean b
      | t =>
        let some d := floatOfTile t | throw "unsupported buffer element dtype"
        let _ ← floats fr
        let some v := cell.readAs d.toTileDType | throw "buffer cell does not hold the buffer dtype"
        return .float d (d.toWithBot v)) := fun _ _ => rfl
  rw [hread]
  dsimp only [List.isEmpty, bind, Except.bind, pure, Except.pure]
  rw [hcell]
  dsimp only [intCellOf, MemCell.readAs, MemCell.of, Bool.false_eq_true, ↓reduceIte]
  change Except.ok (Expr.Scalar.integer (Int32.ofInt (n : Int)).toInt) = _
  rw [int32_ofInt_toInt_nat hn]

open private read floats floatOfTile from VeriTile.TileLang.DSL.Expr in
theorem read_moeDType_cell (f : Expr.Frame) (p : Addr) (d : MoEDType) (v : ℝ)
    (hfl : f.floats = some (Expr.Floats.real .triv))
    (hcell : f.memory.cell p = cellOf d v) :
    read f ⟨p, [], d.toTileDType, false⟩ = .ok (.float d.toFloatDType (some v)) := by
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
  cases d <;> (
    dsimp only [MoEDType.toTileDType, MoEDType.toFloatDType, List.isEmpty, floatOfTile, floats,
      bind, Except.bind, pure, Except.pure, FloatDType.toTileDType]
    rw [hcell]
    rfl)

open private lookupView integer from VeriTile.TileLang.DSL.Expr in
theorem eval_index1d_int32 (f : Expr.Frame) (buf : Name) (idxExpr : Value)
    (len idx val : Nat)
    (hlk : f.names.lookup buf = some (.region ⟨addr buf 0, denseAxes [len], .int, false⟩))
    (he : Expr.eval f idxExpr = .ok (.integer idx))
    (hidx : idx < len) (hval : val < 2 ^ 31)
    (hcell : f.memory.cell (addr buf idx) = intCellOf val) :
    Expr.eval f (.index buf [.atIndex idxExpr]) = .ok (.integer val) := by
  have hlkV : lookupView f buf = .ok ⟨addr buf 0, denseAxes [len], .int, false⟩ := by
    simp [lookupView, hlk]
  have hsub : Expr.subscripts f [.atIndex idxExpr] = .ok [.point (idx : Int)] := by
    simp [Expr.subscripts, he, integer, bind, Except.bind, pure, Except.pure]
  have hsel : Expr.Region.select ⟨addr buf 0, denseAxes [len], .int, false⟩ [.point (idx : Int)] =
      .ok ⟨addr buf idx, [], .int, false⟩ := by
    have hlt : (idx : Int) < (len : Int) := by omega
    simp [Expr.Region.select, denseAxes, hlt, addr, bind, Except.bind, pure, Except.pure]
  simp only [Expr.eval, hlkV, hsub, hsel, bind, Except.bind]
  exact read_int32_cell f (addr buf idx) val hval hcell

open private lookupView integer from VeriTile.TileLang.DSL.Expr in
theorem eval_index1d_moeDType (f : Expr.Frame) (buf : Name) (idxExpr : Value)
    (len idx : Nat) (d : MoEDType) (val : ℝ)
    (hfl : f.floats = some (Expr.Floats.real .triv))
    (hlk : f.names.lookup buf = some (.region ⟨addr buf 0, denseAxes [len], d.toTileDType, false⟩))
    (he : Expr.eval f idxExpr = .ok (.integer idx))
    (hidx : idx < len)
    (hcell : f.memory.cell (addr buf idx) = cellOf d val) :
    Expr.eval f (.index buf [.atIndex idxExpr]) = .ok (.float d.toFloatDType (some val)) := by
  have hlkV : lookupView f buf = .ok ⟨addr buf 0, denseAxes [len], d.toTileDType, false⟩ := by
    simp [lookupView, hlk]
  have hsub : Expr.subscripts f [.atIndex idxExpr] = .ok [.point (idx : Int)] := by
    simp [Expr.subscripts, he, integer, bind, Except.bind, pure, Except.pure]
  have hsel : Expr.Region.select ⟨addr buf 0, denseAxes [len], d.toTileDType, false⟩ [.point (idx : Int)] =
      .ok ⟨addr buf idx, [], d.toTileDType, false⟩ := by
    have hlt : (idx : Int) < (len : Int) := by omega
    simp [Expr.Region.select, denseAxes, hlt, addr, bind, Except.bind, pure, Except.pure]
  simp only [Expr.eval, hlkV, hsub, hsel, bind, Except.bind]
  exact read_moeDType_cell f (addr buf idx) d val hfl hcell

open private assign from VeriTile.TileLang.DSL.Expr in
theorem execStep_assign_var_int (f : Expr.Frame) (name : Name) (rhs : Value) (v : Int)
    (hnf : name ∉ f.fixed) (hfresh : f.names.lookup name = none)
    (he : Expr.eval f rhs = .ok (.integer v)) :
    Expr.step f (.assign (.variable name) rhs) =
      .ok { f with names := (name, .integer v) :: f.names } := by
  simp [Expr.step, assign, hnf, hfresh, he, bind, Except.bind, pure, Except.pure]

theorem execInvoke_copy_slice2d_load (R : RoundingModel) (cta : Cta) (ef : ExecFrame)
    (srcName dstName : Name) (rLoE rHiE cLoE cHiE : Value)
    (rLo rHi cLo cHi rows cols sRows sCols : Nat)
    (srcBuf dstReg : Expr.Region) (σ' : DistState)
    (hlkS : lookupBuf ef.frame srcName = .ok srcBuf)
    (hlkD : lookupBuf ef.frame dstName = .ok dstReg)
    (hSAx : srcBuf.axes = denseAxes [sRows, sCols])
    (hrLo : Expr.eval ef.frame rLoE = .ok (.integer rLo))
    (hrHi : Expr.eval ef.frame rHiE = .ok (.integer rHi))
    (hcLo : Expr.eval ef.frame cLoE = .ok (.integer cLo))
    (hcHi : Expr.eval ef.frame cHiE = .ok (.integer cHi))
    (hrLe : rLo ≤ rHi) (hcLe : cLo ≤ cHi)
    (hrDiff : rHi - rLo = rows) (hcDiff : cHi - cLo = cols)
    (hrun : (copyContract R (.cta cta)
        { srcBuf with
          base := { srcBuf.base with offset := srcBuf.base.offset + rLo * sCols + cLo },
          axes := [⟨rows, sCols⟩, ⟨cols, 1⟩] } dstReg).run ef.frame.memory = some σ') :
    execInvoke R cta ef `T.copy
      [.pos (.index srcName [.slice (some rLoE) (some rHiE), .slice (some cLoE) (some cHiE)]),
       .pos (.ident dstName)] =
      .ok { ef with frame := { ef.frame with memory := σ' } } := by
  simp [execInvoke, posArgs, resolveCopyRegions, allPointIndices, resolveSliceRegion,
    evalNonnegInt, scalarToInt, hlkS, hlkD, hSAx, denseAxes,
    hrLo, hrHi, hcLo, hcHi, hrLe, hcLe, hrDiff, hcDiff, hrun,
    bind, Except.bind, pure, Except.pure]

theorem execInvoke_copy_slice3d_load (R : RoundingModel) (cta : Cta) (ef : ExecFrame)
    (srcName dstName : Name) (eExpr rLoE rHiE cLoE cHiE : Value)
    (eIdx rLo rHi cLo cHi rows cols nExp sRows sCols : Nat)
    (srcBuf dstReg : Expr.Region) (σ' : DistState)
    (hlkS : lookupBuf ef.frame srcName = .ok srcBuf)
    (hlkD : lookupBuf ef.frame dstName = .ok dstReg)
    (hSAx : srcBuf.axes = denseAxes [nExp, sRows, sCols])
    (heIdx : Expr.eval ef.frame eExpr = .ok (.integer eIdx))
    (heLt : eIdx < nExp)
    (hrLo : Expr.eval ef.frame rLoE = .ok (.integer rLo))
    (hrHi : Expr.eval ef.frame rHiE = .ok (.integer rHi))
    (hcLo : Expr.eval ef.frame cLoE = .ok (.integer cLo))
    (hcHi : Expr.eval ef.frame cHiE = .ok (.integer cHi))
    (hrLe : rLo ≤ rHi) (hcLe : cLo ≤ cHi)
    (hrDiff : rHi - rLo = rows) (hcDiff : cHi - cLo = cols)
    (hrun : (copyContract R (.cta cta)
        { srcBuf with
          base := { srcBuf.base with offset := srcBuf.base.offset + eIdx * (sRows * sCols) + rLo * sCols + cLo },
          axes := [⟨rows, sCols⟩, ⟨cols, 1⟩] } dstReg).run ef.frame.memory = some σ') :
    execInvoke R cta ef `T.copy
      [.pos (.index srcName [.atIndex eExpr,
                             .slice (some rLoE) (some rHiE),
                             .slice (some cLoE) (some cHiE)]),
       .pos (.ident dstName)] =
      .ok { ef with frame := { ef.frame with memory := σ' } } := by
  simp [execInvoke, posArgs, resolveCopyRegions, allPointIndices, resolveSliceRegion,
    evalNonnegInt, scalarToInt, hlkS, hlkD, hSAx, denseAxes,
    heIdx, heLt, hrLo, hrHi, hcLo, hcHi, hrLe, hcLe, hrDiff, hcDiff, hrun,
    bind, Except.bind, pure, Except.pure]

/-! ## 2. Guarded Store `T.Parallel` Loops (Routed Stage 1 & Stage 2) -/

/-- The exact row-guarded Stage 1 store body inside `T.Parallel(block_token, block_dexpert)`. -/
def routedStage1StoreBody (bde : Nat) : List Statement :=
  [ .branch (.binary .lt (.ident `i) (.ident `actual_rows))
      [ .assign (.index `up_logits
            [.atIndex (.binary .add (.ident `m_start) (.ident `i)),
             .atIndex (.binary .add (.binary .mul (.ident `by) (.integer bde)) (.ident `j))])
          (.index `up_logits_local [.atIndex (.ident `i), .atIndex (.ident `j)]) ]
      [] ]

/-- The exact row-guarded Stage 2 store body inside `T.Parallel(block_token, block_dhidden)`
(`weighted = true` for `moeForwardRoutedStage2Program`, `weighted = false` for the unweighted
negative-control program). -/
def routedStage2StoreBody (bdh : Nat) (weighted : Bool) : List Statement :=
  [ .branch (.binary .lt (.ident `i) (.ident `actual_rows))
      [ .assign (.index `output
            [.atIndex (.binary .add (.ident `m_start) (.ident `i)),
             .atIndex (.binary .add (.binary .mul (.ident `by) (.integer bdh)) (.ident `j))])
          (if weighted then
            .binary .mul
              (.index `output_local [.atIndex (.ident `i), .atIndex (.ident `j)])
              (.index `routed_expert_weights [.atIndex (.binary .add (.ident `m_start) (.ident `i))])
          else
            .index `output_local [.atIndex (.ident `i), .atIndex (.ident `j)]) ]
      [] ]

open private assign lookupView integer floats floatOfTile read from VeriTile.TileLang.DSL.Expr in
/-- Single `(i, j)` iteration of `routedStage1StoreBody`. -/
theorem execStmts_routedStage1Store_iter (cta : Cta) (dimEnv : List (Name × Nat))
    (groupSum gridE bt bde by_ mStart actualRows i j : Nat) (d : MoEDType)
    (hi : i < bt) (hj : j < bde) (hby : by_ < gridE)
    (hbt31 : bt < 2 ^ 31) (hbde31 : bde < 2 ^ 31)
    (hbybde31 : by_ * bde < 2 ^ 31) (hdexp31 : gridE * bde < 2 ^ 31)
    (hmStartRow : i < actualRows → mStart + i < groupSum)
    (hgs31 : groupSum < 2 ^ 31)
    (val : ℝ) (ef : ExecFrame)
    (hfl : ef.frame.floats = some (Expr.Floats.real .triv))
    (hni : ef.frame.names.lookup `i = some (.integer i))
    (hnj : ef.frame.names.lookup `j = some (.integer j))
    (hnBy : ef.frame.names.lookup `by = some (.integer by_))
    (hnMs : ef.frame.names.lookup `m_start = some (.integer mStart))
    (hnAr : ef.frame.names.lookup `actual_rows = some (.integer actualRows))
    (hnUpLoc : ef.frame.names.lookup `up_logits_local =
      some (.region ⟨fragAddr cta `up_logits_local 0, denseAxes [bt, bde], .fp32, false⟩))
    (hnUpGlob : ef.frame.names.lookup `up_logits =
      some (.region ⟨addr `up_logits 0, denseAxes [groupSum, gridE * bde], d.toTileDType, false⟩))
    (hcellLoc : ef.frame.memory.cell (fragAddr cta `up_logits_local (i * bde + j)) = ⟨.fp32, some val⟩) :
    execStmts .triv cta dimEnv ef (routedStage1StoreBody bde) =
      .ok { ef with frame := { ef.frame with memory :=
        (if i < actualRows then
          ef.frame.memory.putCell
            (addr `up_logits ((mStart + i) * (gridE * bde) + (by_ * bde + j)))
            (cellOf d val)
        else ef.frame.memory) } } := by
  have hcond : Expr.eval ef.frame (.binary .lt (.ident `i) (.ident `actual_rows)) =
      .ok (.boolean (decide ((i : Int) < (actualRows : Int)))) :=
    eval_lt_int ef.frame (eval_ident _ hni) (eval_ident _ hnAr)
  by_cases hlt : i < actualRows
  · have hltI : (i : Int) < (actualRows : Int) := by omega
    have hrow : mStart + i < groupSum := hmStartRow hlt
    have hcol : by_ * bde + j < gridE * bde := tile_lt_prod hby hj
    have hrow31 : -(2 : Int) ^ 31 ≤ (mStart : Int) + (i : Int) ∧ (mStart : Int) + (i : Int) < (2 : Int) ^ 31 := by omega
    have hcol31 : -(2 : Int) ^ 31 ≤ ((by_ * bde : Nat) : Int) + (j : Int) ∧ ((by_ * bde : Nat) : Int) + (j : Int) < (2 : Int) ^ 31 := by omega
    have heRow : Expr.eval ef.frame (.binary .add (.ident `m_start) (.ident `i)) =
        .ok (.integer ((mStart + i : Nat) : Int)) := by
      simpa [Int.natCast_add] using eval_add_int ef.frame (eval_ident _ hnMs) (eval_ident _ hni) hrow31.1 hrow31.2
    have heByMul : Expr.eval ef.frame (.binary .mul (.ident `by) (.integer bde)) =
        .ok (.integer ((by_ * bde : Nat) : Int)) := by
      simpa [Int.natCast_mul] using eval_mul_nat ef.frame (eval_ident _ hnBy) (eval_integer _ hbde31) hbybde31
    have heCol : Expr.eval ef.frame (.binary .add (.binary .mul (.ident `by) (.integer bde)) (.ident `j)) =
        .ok (.integer ((by_ * bde + j : Nat) : Int)) := by
      simpa [Int.natCast_add] using eval_add_int ef.frame heByMul (eval_ident _ hnj) hcol31.1 hcol31.2
    have hlkLoc : lookupView ef.frame `up_logits_local =
        .ok ⟨fragAddr cta `up_logits_local 0, denseAxes [bt, bde], .fp32, false⟩ := by
      simp [lookupView, hnUpLoc]
    have hlkGlob : lookupView ef.frame `up_logits =
        .ok ⟨addr `up_logits 0, denseAxes [groupSum, gridE * bde], d.toTileDType, false⟩ := by
      simp [lookupView, hnUpGlob]
    have hsubLoc : Expr.subscripts ef.frame [.atIndex (.ident `i), .atIndex (.ident `j)] =
        .ok [.point (i : Int), .point (j : Int)] := by
      simp [Expr.subscripts, Expr.eval, hni, hnj, integer, bind, Except.bind, pure, Except.pure]
    have hselLoc : Expr.Region.select ⟨fragAddr cta `up_logits_local 0, denseAxes [bt, bde], .fp32, false⟩
        [.point (i : Int), .point (j : Int)] =
        .ok ⟨fragAddr cta `up_logits_local (i * bde + j), [], .fp32, false⟩ := by
      have hi' : (i : Int) < (bt : Int) := by omega
      have hj' : (j : Int) < (bde : Int) := by omega
      simp [Expr.Region.select, denseAxes, hi', hj', fragAddr, bind, Except.bind, pure, Except.pure]
    have hevalLoc : Expr.eval ef.frame (.index `up_logits_local [.atIndex (.ident `i), .atIndex (.ident `j)]) =
        .ok (.float .fp32 (some val)) := by
      simp only [Expr.eval, hlkLoc, hsubLoc, hselLoc, bind, Except.bind]
      exact read_moeDType_cell ef.frame (fragAddr cta `up_logits_local (i * bde + j)) .fp32 val hfl hcellLoc
    have hsubGlob : Expr.subscripts ef.frame
        [.atIndex (.binary .add (.ident `m_start) (.ident `i)),
         .atIndex (.binary .add (.binary .mul (.ident `by) (.integer bde)) (.ident `j))] =
        .ok [.point ((mStart + i : Nat) : Int), .point ((by_ * bde + j : Nat) : Int)] := by
      simp [Expr.subscripts, heRow, heCol, integer, bind, Except.bind, pure, Except.pure]
    have hselGlob : Expr.Region.select ⟨addr `up_logits 0, denseAxes [groupSum, gridE * bde], d.toTileDType, false⟩
        [.point ((mStart + i : Nat) : Int), .point ((by_ * bde + j : Nat) : Int)] =
        .ok ⟨addr `up_logits ((mStart + i) * (gridE * bde) + (by_ * bde + j)), [], d.toTileDType, false⟩ := by
      have h := (select_points (v := (⟨addr `up_logits 0, denseAxes [groupSum, gridE * bde], d.toTileDType, false⟩ : Expr.Region))
        (idx := [mStart + i, by_ * bde + j])).2
        ⟨by simp [Region.extents, denseAxes, inBounds, hrow, hcol], rfl⟩
      simpa [dense2_addrAt, addr] using h
    have hstep : Expr.step ef.frame (.assign (.index `up_logits
          [.atIndex (.binary .add (.ident `m_start) (.ident `i)),
           .atIndex (.binary .add (.binary .mul (.ident `by) (.integer bde)) (.ident `j))])
        (.index `up_logits_local [.atIndex (.ident `i), .atIndex (.ident `j)])) =
        .ok { ef.frame with memory :=
          (ef.frame.memory.putCell
            (addr `up_logits ((mStart + i) * (gridE * bde) + (by_ * bde + j))) (cellOf d val)) } := by
      simp only [Expr.step, hevalLoc, assign, hlkGlob, hsubGlob, hselGlob, bind, Except.bind,
        pure, Except.pure, List.isEmpty]
      cases d <;> simp [MoEDType.toTileDType, floatOfTile, floats, hfl, Expr.Floats.real,
        Expr.storeCell, RoundingModel.triv, RoundingModel.storeValue, FloatDType.storeValue,
        FloatDType.ofReal, FloatDType.ofWithBot, MemCell.of, cellOf, addr]
    simp only [routedStage1StoreBody, execStmts, execStmt, hcond, hltI, hlt,
      decide_true, ↓reduceIte, hstep, bind, Except.bind, pure, Except.pure]
  · have hgeI : ¬ ((i : Int) < (actualRows : Int)) := by omega
    simp only [routedStage1StoreBody, execStmts, execStmt, hcond, hgeI, hlt,
      decide_false, ↓reduceIte, bind, Except.bind]

/-- Multi-element `execParallel2D` execution of `routedStage1StoreBody`. -/
theorem execParallel2D_routedStage1Store_list (cta : Cta) (dimEnv : List (Name × Nat))
    (groupSum gridE bt bde by_ mStart actualRows : Nat) (d : MoEDType)
    (hby : by_ < gridE)
    (hbt31 : bt < 2 ^ 31) (hbde31 : bde < 2 ^ 31)
    (hbybde31 : by_ * bde < 2 ^ 31) (hdexp31 : gridE * bde < 2 ^ 31)
    (hmStartRow : ∀ i, i < actualRows → mStart + i < groupSum)
    (hgs31 : groupSum < 2 ^ 31)
    (vals : Nat → Nat → ℝ) (ps : List (List Nat)) (ef : ExecFrame)
    (hfl : ef.frame.floats = some (Expr.Floats.real .triv))
    (hnBy : ef.frame.names.lookup `by = some (.integer by_))
    (hnMs : ef.frame.names.lookup `m_start = some (.integer mStart))
    (hnAr : ef.frame.names.lookup `actual_rows = some (.integer actualRows))
    (hnUpLoc : ef.frame.names.lookup `up_logits_local =
      some (.region ⟨fragAddr cta `up_logits_local 0, denseAxes [bt, bde], .fp32, false⟩))
    (hnUpGlob : ef.frame.names.lookup `up_logits =
      some (.region ⟨addr `up_logits 0, denseAxes [groupSum, gridE * bde], d.toTileDType, false⟩))
    (hnd : ps.Nodup)
    (hvalid : ∀ x ∈ ps, ∃ i j, x = [i, j] ∧ i < bt ∧ j < bde)
    (hinit : ∀ i j, [i, j] ∈ ps →
      ef.frame.memory.cell (fragAddr cta `up_logits_local (i * bde + j)) = ⟨.fp32, some (vals i j)⟩) :
    ∃ ef',
      execParallel2D `i `j (execStmts .triv cta dimEnv · (routedStage1StoreBody bde)) ps ef = .ok ef' ∧
      ef'.frame.names = ef.frame.names ∧
      (∀ i j, [i, j] ∈ ps → i < actualRows →
        ef'.frame.memory.cell (addr `up_logits ((mStart + i) * (gridE * bde) + (by_ * bde + j))) =
          cellOf d (vals i j)) ∧
      (∀ p : Addr,
        (∀ i j, [i, j] ∈ ps → i < actualRows →
          p ≠ addr `up_logits ((mStart + i) * (gridE * bde) + (by_ * bde + j))) →
        ef'.frame.memory.cell p = ef.frame.memory.cell p) := by
  induction ps generalizing ef with
  | nil =>
    exact ⟨ef, rfl, rfl, (fun _ _ h _ => nomatch h), (fun _ _ => rfl)⟩
  | cons x rest ih =>
    obtain ⟨i, j, rfl, hi, hj⟩ := hvalid x List.mem_cons_self
    rw [List.nodup_cons] at hnd
    have hi31 : i < 2 ^ 31 := lt_trans hi hbt31
    have hj31 : j < 2 ^ 31 := lt_trans hj hbde31
    let efIter : ExecFrame :=
      { ef with frame := { ef.frame with names := (`i, .integer i) :: (`j, .integer j) :: ef.frame.names } }
    have hstep := execStmts_routedStage1Store_iter cta dimEnv groupSum gridE bt bde by_ mStart actualRows i j d
      hi hj hby hbt31 hbde31 hbybde31 hdexp31 (hmStartRow i) hgs31 (vals i j) efIter
      hfl rfl rfl hnBy hnMs hnAr hnUpLoc hnUpGlob (hinit i j List.mem_cons_self)
    let mMid := if i < actualRows then
      ef.frame.memory.putCell (addr `up_logits ((mStart + i) * (gridE * bde) + (by_ * bde + j))) (cellOf d (vals i j))
      else ef.frame.memory
    let efRestored : ExecFrame := { ef with frame := { ef.frame with memory := mMid } }
    have hinitRest : ∀ i' j', [i', j'] ∈ rest →
        efRestored.frame.memory.cell (fragAddr cta `up_logits_local (i' * bde + j')) = ⟨.fp32, some (vals i' j')⟩ := by
      intro i' j' hm
      show mMid.cell _ = _
      by_cases hlt : i < actualRows
      · simp only [mMid, hlt, ↓reduceIte]
        rw [DistState.cell_putCell_ne _ (by simp [addr, fragAddr])]
        exact hinit i' j' (List.mem_cons_of_mem _ hm)
      · simp only [mMid, hlt, ↓reduceIte]
        exact hinit i' j' (List.mem_cons_of_mem _ hm)
    obtain ⟨efFinal, hfinal, hnamesF, hwF, hfF⟩ :=
      ih efRestored hfl hnBy hnMs hnAr hnUpLoc hnUpGlob hnd.2
        (fun y hy => hvalid y (List.mem_cons_of_mem _ hy)) hinitRest
    refine ⟨efFinal, ?_, hnamesF, ?_, ?_⟩
    · simp only [execParallel2D, hi31, hj31, decide_true, Bool.and_self, ↓reduceIte,
        bind, Except.bind, efIter, hstep]
      exact hfinal
    · intro i' j' hmem hlt'
      rcases List.mem_cons.1 hmem with heq | hmemR
      · cases heq
        rw [hfF _ (fun i'' j'' hmR _ hEq => by
          obtain ⟨i0, j0, hEqL, hi'', hj''⟩ := hvalid [i'', j''] (List.mem_cons_of_mem _ hmR)
          injection hEqL with h1 h2; injection h2 with h2 _; subst h1 h2
          have hOff : (mStart + i) * (gridE * bde) + (by_ * bde + j) =
              (mStart + i'') * (gridE * bde) + (by_ * bde + j'') := congrArg Addr.offset hEq
          have hcol1 : by_ * bde + j < gridE * bde := tile_lt_prod hby hj
          have hcol2 : by_ * bde + j'' < gridE * bde := tile_lt_prod hby hj''
          have hdePos : 0 < gridE * bde := Nat.mul_pos (Nat.zero_lt_of_lt hby) (Nat.zero_lt_of_lt hj)
          have hdiv1 : ((mStart + i) * (gridE * bde) + (by_ * bde + j)) / (gridE * bde) = mStart + i := by
            rw [Nat.mul_comm, Nat.mul_add_div hdePos, Nat.div_eq_of_lt hcol1, Nat.add_zero]
          have hdiv2 : ((mStart + i'') * (gridE * bde) + (by_ * bde + j'')) / (gridE * bde) = mStart + i'' := by
            rw [Nat.mul_comm, Nat.mul_add_div hdePos, Nat.div_eq_of_lt hcol2, Nat.add_zero]
          have hmod1 : ((mStart + i) * (gridE * bde) + (by_ * bde + j)) % (gridE * bde) = by_ * bde + j := by
            rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hcol1]
          have hmod2 : ((mStart + i'') * (gridE * bde) + (by_ * bde + j'')) % (gridE * bde) = by_ * bde + j'' := by
            rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hcol2]
          have hiEq : i = i'' := by
            have := congrArg (· / (gridE * bde)) hOff; dsimp only at this; rw [hdiv1, hdiv2] at this; omega
          have hjEq : j = j'' := by
            have := congrArg (· % (gridE * bde)) hOff; dsimp only at this; rw [hmod1, hmod2] at this; omega
          subst hiEq; subst hjEq
          exact hnd.1 hmR)]
        simp [efRestored, mMid, hlt', DistState.cell_putCell]
      · exact hwF i' j' hmemR hlt'
    · intro p hp
      rw [hfF p (fun i' j' hmR => hp i' j' (List.mem_cons_of_mem _ hmR))]
      show mMid.cell p = _
      by_cases hlt : i < actualRows
      · simp only [mMid, hlt, ↓reduceIte]
        exact DistState.cell_putCell_ne _ (hp i j List.mem_cons_self hlt) _
      · simp only [mMid, hlt, ↓reduceIte]

open private assign lookupView binary integer floats floatBinary floatPair target wider castTo
  floatOfTile read from VeriTile.TileLang.DSL.Expr in
/-- Single `(i, j)` iteration of `routedStage2StoreBody` (`weighted = true` or `false`). -/
theorem execStmts_routedStage2Store_iter (cta : Cta) (dimEnv : List (Name × Nat))
    (groupSum gridH bt bdh by_ mStart actualRows i j : Nat) (d : MoEDType) (weighted : Bool)
    (hi : i < bt) (hj : j < bdh) (hby : by_ < gridH)
    (hbt31 : bt < 2 ^ 31) (hbdh31 : bdh < 2 ^ 31)
    (hbybdh31 : by_ * bdh < 2 ^ 31) (hdhid31 : gridH * bdh < 2 ^ 31)
    (hmStartRow : i < actualRows → mStart + i < groupSum)
    (hgs31 : groupSum < 2 ^ 31)
    (val rwgt : ℝ) (ef : ExecFrame)
    (hfl : ef.frame.floats = some (Expr.Floats.real .triv))
    (hni : ef.frame.names.lookup `i = some (.integer i))
    (hnj : ef.frame.names.lookup `j = some (.integer j))
    (hnBy : ef.frame.names.lookup `by = some (.integer by_))
    (hnMs : ef.frame.names.lookup `m_start = some (.integer mStart))
    (hnAr : ef.frame.names.lookup `actual_rows = some (.integer actualRows))
    (hnOutLoc : ef.frame.names.lookup `output_local =
      some (.region ⟨fragAddr cta `output_local 0, denseAxes [bt, bdh], .fp32, false⟩))
    (hnWgt : ef.frame.names.lookup `routed_expert_weights =
      some (.region ⟨addr `routed_expert_weights 0, denseAxes [groupSum], d.toTileDType, false⟩))
    (hnOutGlob : ef.frame.names.lookup `output =
      some (.region ⟨addr `output 0, denseAxes [groupSum, gridH * bdh], d.toTileDType, false⟩))
    (hcellLoc : ef.frame.memory.cell (fragAddr cta `output_local (i * bdh + j)) = ⟨.fp32, some val⟩)
    (hcellWgt : i < actualRows → ef.frame.memory.cell (addr `routed_expert_weights (mStart + i)) = cellOf d rwgt) :
    execStmts .triv cta dimEnv ef (routedStage2StoreBody bdh weighted) =
      .ok { ef with frame := { ef.frame with memory :=
        (if i < actualRows then
          ef.frame.memory.putCell
            (addr `output ((mStart + i) * (gridH * bdh) + (by_ * bdh + j)))
            (cellOf d (if weighted then val * rwgt else val))
        else ef.frame.memory) } } := by
  have hcond : Expr.eval ef.frame (.binary .lt (.ident `i) (.ident `actual_rows)) =
      .ok (.boolean (decide ((i : Int) < (actualRows : Int)))) :=
    eval_lt_int ef.frame (eval_ident _ hni) (eval_ident _ hnAr)
  by_cases hlt : i < actualRows
  · have hltI : (i : Int) < (actualRows : Int) := by omega
    have hrow : mStart + i < groupSum := hmStartRow hlt
    have hcol : by_ * bdh + j < gridH * bdh := tile_lt_prod hby hj
    have hrow31 : -(2 : Int) ^ 31 ≤ (mStart : Int) + (i : Int) ∧ (mStart : Int) + (i : Int) < (2 : Int) ^ 31 := by omega
    have hcol31 : -(2 : Int) ^ 31 ≤ ((by_ * bdh : Nat) : Int) + (j : Int) ∧ ((by_ * bdh : Nat) : Int) + (j : Int) < (2 : Int) ^ 31 := by omega
    have heRow : Expr.eval ef.frame (.binary .add (.ident `m_start) (.ident `i)) =
        .ok (.integer ((mStart + i : Nat) : Int)) := by
      simpa [Int.natCast_add] using eval_add_int ef.frame (eval_ident _ hnMs) (eval_ident _ hni) hrow31.1 hrow31.2
    have heByMul : Expr.eval ef.frame (.binary .mul (.ident `by) (.integer bdh)) =
        .ok (.integer ((by_ * bdh : Nat) : Int)) := by
      simpa [Int.natCast_mul] using eval_mul_nat ef.frame (eval_ident _ hnBy) (eval_integer _ hbdh31) hbybdh31
    have heCol : Expr.eval ef.frame (.binary .add (.binary .mul (.ident `by) (.integer bdh)) (.ident `j)) =
        .ok (.integer ((by_ * bdh + j : Nat) : Int)) := by
      simpa [Int.natCast_add] using eval_add_int ef.frame heByMul (eval_ident _ hnj) hcol31.1 hcol31.2
    have hlkLoc : lookupView ef.frame `output_local =
        .ok ⟨fragAddr cta `output_local 0, denseAxes [bt, bdh], .fp32, false⟩ := by
      simp [lookupView, hnOutLoc]
    have hlkGlob : lookupView ef.frame `output =
        .ok ⟨addr `output 0, denseAxes [groupSum, gridH * bdh], d.toTileDType, false⟩ := by
      simp [lookupView, hnOutGlob]
    have hsubLoc : Expr.subscripts ef.frame [.atIndex (.ident `i), .atIndex (.ident `j)] =
        .ok [.point (i : Int), .point (j : Int)] := by
      simp [Expr.subscripts, Expr.eval, hni, hnj, integer, bind, Except.bind, pure, Except.pure]
    have hselLoc : Expr.Region.select ⟨fragAddr cta `output_local 0, denseAxes [bt, bdh], .fp32, false⟩
        [.point (i : Int), .point (j : Int)] =
        .ok ⟨fragAddr cta `output_local (i * bdh + j), [], .fp32, false⟩ := by
      have hi' : (i : Int) < (bt : Int) := by omega
      have hj' : (j : Int) < (bdh : Int) := by omega
      simp [Expr.Region.select, denseAxes, hi', hj', fragAddr, bind, Except.bind, pure, Except.pure]
    have hevalLoc : Expr.eval ef.frame (.index `output_local [.atIndex (.ident `i), .atIndex (.ident `j)]) =
        .ok (.float .fp32 (some val)) := by
      simp only [Expr.eval, hlkLoc, hsubLoc, hselLoc, bind, Except.bind]
      exact read_moeDType_cell ef.frame (fragAddr cta `output_local (i * bdh + j)) .fp32 val hfl hcellLoc
    have hevalWgt : Expr.eval ef.frame (.index `routed_expert_weights [.atIndex (.binary .add (.ident `m_start) (.ident `i))]) =
        .ok (.float d.toFloatDType (some rwgt)) :=
      eval_index1d_moeDType ef.frame `routed_expert_weights _ groupSum (mStart + i) d rwgt
        hfl hnWgt heRow hrow (hcellWgt hlt)
    have hsubGlob : Expr.subscripts ef.frame
        [.atIndex (.binary .add (.ident `m_start) (.ident `i)),
         .atIndex (.binary .add (.binary .mul (.ident `by) (.integer bdh)) (.ident `j))] =
        .ok [.point ((mStart + i : Nat) : Int), .point ((by_ * bdh + j : Nat) : Int)] := by
      simp [Expr.subscripts, heRow, heCol, integer, bind, Except.bind, pure, Except.pure]
    have hselGlob : Expr.Region.select ⟨addr `output 0, denseAxes [groupSum, gridH * bdh], d.toTileDType, false⟩
        [.point ((mStart + i : Nat) : Int), .point ((by_ * bdh + j : Nat) : Int)] =
        .ok ⟨addr `output ((mStart + i) * (gridH * bdh) + (by_ * bdh + j)), [], d.toTileDType, false⟩ := by
      have h := (select_points (v := (⟨addr `output 0, denseAxes [groupSum, gridH * bdh], d.toTileDType, false⟩ : Expr.Region))
        (idx := [mStart + i, by_ * bdh + j])).2
        ⟨by simp [Region.extents, denseAxes, inBounds, hrow, hcol], rfl⟩
      simpa [dense2_addrAt, addr] using h
    have hevalRhs : Expr.eval ef.frame (if weighted then
          .binary .mul
            (.index `output_local [.atIndex (.ident `i), .atIndex (.ident `j)])
            (.index `routed_expert_weights [.atIndex (.binary .add (.ident `m_start) (.ident `i))])
        else
          .index `output_local [.atIndex (.ident `i), .atIndex (.ident `j)]) =
        .ok (.float .fp32 (some (if weighted then val * rwgt else val))) := by
      cases weighted
      · simpa using hevalLoc
      · simp only [↓reduceIte, Expr.eval, hevalLoc, hevalWgt, hfl, binary, floatBinary, floatPair,
          target, wider, castTo, Expr.Floats.real, bind, Except.bind, pure, Except.pure]
        cases d <;> rfl
    have hstep : Expr.step ef.frame (.assign (.index `output
          [.atIndex (.binary .add (.ident `m_start) (.ident `i)),
           .atIndex (.binary .add (.binary .mul (.ident `by) (.integer bdh)) (.ident `j))])
        (if weighted then
          .binary .mul
            (.index `output_local [.atIndex (.ident `i), .atIndex (.ident `j)])
            (.index `routed_expert_weights [.atIndex (.binary .add (.ident `m_start) (.ident `i))])
        else
          .index `output_local [.atIndex (.ident `i), .atIndex (.ident `j)])) =
        .ok { ef.frame with memory :=
          (ef.frame.memory.putCell
            (addr `output ((mStart + i) * (gridH * bdh) + (by_ * bdh + j)))
            (cellOf d (if weighted then val * rwgt else val))) } := by
      simp only [Expr.step, hevalRhs, assign, hlkGlob, hsubGlob, hselGlob, bind, Except.bind,
        pure, Except.pure, List.isEmpty]
      cases d <;> simp [MoEDType.toTileDType, floatOfTile, floats, hfl, Expr.Floats.real,
        Expr.storeCell, RoundingModel.triv, RoundingModel.storeValue, FloatDType.storeValue,
        FloatDType.ofReal, FloatDType.ofWithBot, MemCell.of, cellOf, addr]
    simp only [routedStage2StoreBody, execStmts, execStmt, hcond, hltI, hlt,
      decide_true, ↓reduceIte, hstep, bind, Except.bind, pure, Except.pure]
  · have hgeI : ¬ ((i : Int) < (actualRows : Int)) := by omega
    simp only [routedStage2StoreBody, execStmts, execStmt, hcond, hgeI, hlt,
      decide_false, ↓reduceIte, bind, Except.bind]

/-- Multi-element `execParallel2D` execution of `routedStage2StoreBody`. -/
theorem execParallel2D_routedStage2Store_list (cta : Cta) (dimEnv : List (Name × Nat))
    (groupSum gridH bt bdh by_ mStart actualRows : Nat) (d : MoEDType) (weighted : Bool)
    (hby : by_ < gridH)
    (hbt31 : bt < 2 ^ 31) (hbdh31 : bdh < 2 ^ 31)
    (hbybdh31 : by_ * bdh < 2 ^ 31) (hdhid31 : gridH * bdh < 2 ^ 31)
    (hmStartRow : ∀ i, i < actualRows → mStart + i < groupSum)
    (hgs31 : groupSum < 2 ^ 31)
    (vals : Nat → Nat → ℝ) (rwgts : Nat → ℝ) (ps : List (List Nat)) (ef : ExecFrame)
    (hfl : ef.frame.floats = some (Expr.Floats.real .triv))
    (hnBy : ef.frame.names.lookup `by = some (.integer by_))
    (hnMs : ef.frame.names.lookup `m_start = some (.integer mStart))
    (hnAr : ef.frame.names.lookup `actual_rows = some (.integer actualRows))
    (hnOutLoc : ef.frame.names.lookup `output_local =
      some (.region ⟨fragAddr cta `output_local 0, denseAxes [bt, bdh], .fp32, false⟩))
    (hnWgt : ef.frame.names.lookup `routed_expert_weights =
      some (.region ⟨addr `routed_expert_weights 0, denseAxes [groupSum], d.toTileDType, false⟩))
    (hnOutGlob : ef.frame.names.lookup `output =
      some (.region ⟨addr `output 0, denseAxes [groupSum, gridH * bdh], d.toTileDType, false⟩))
    (hnd : ps.Nodup)
    (hvalid : ∀ x ∈ ps, ∃ i j, x = [i, j] ∧ i < bt ∧ j < bdh)
    (hinit : ∀ i j, [i, j] ∈ ps →
      ef.frame.memory.cell (fragAddr cta `output_local (i * bdh + j)) = ⟨.fp32, some (vals i j)⟩)
    (hwgtInit : ∀ i, i < actualRows →
      ef.frame.memory.cell (addr `routed_expert_weights (mStart + i)) = cellOf d (rwgts i)) :
    ∃ ef',
      execParallel2D `i `j (execStmts .triv cta dimEnv · (routedStage2StoreBody bdh weighted)) ps ef = .ok ef' ∧
      ef'.frame.names = ef.frame.names ∧
      (∀ i j, [i, j] ∈ ps → i < actualRows →
        ef'.frame.memory.cell (addr `output ((mStart + i) * (gridH * bdh) + (by_ * bdh + j))) =
          cellOf d (if weighted then vals i j * rwgts i else vals i j)) ∧
      (∀ p : Addr,
        (∀ i j, [i, j] ∈ ps → i < actualRows →
          p ≠ addr `output ((mStart + i) * (gridH * bdh) + (by_ * bdh + j))) →
        ef'.frame.memory.cell p = ef.frame.memory.cell p) := by
  induction ps generalizing ef with
  | nil =>
    exact ⟨ef, rfl, rfl, (fun _ _ h _ => nomatch h), (fun _ _ => rfl)⟩
  | cons x rest ih =>
    obtain ⟨i, j, rfl, hi, hj⟩ := hvalid x List.mem_cons_self
    rw [List.nodup_cons] at hnd
    have hi31 : i < 2 ^ 31 := lt_trans hi hbt31
    have hj31 : j < 2 ^ 31 := lt_trans hj hbdh31
    let efIter : ExecFrame :=
      { ef with frame := { ef.frame with names := (`i, .integer i) :: (`j, .integer j) :: ef.frame.names } }
    have hstep := execStmts_routedStage2Store_iter cta dimEnv groupSum gridH bt bdh by_ mStart actualRows i j d weighted
      hi hj hby hbt31 hbdh31 hbybdh31 hdhid31 (hmStartRow i) hgs31 (vals i j) (rwgts i) efIter
      hfl rfl rfl hnBy hnMs hnAr hnOutLoc hnWgt hnOutGlob
      (hinit i j List.mem_cons_self) (hwgtInit i)
    let mMid := if i < actualRows then
      ef.frame.memory.putCell (addr `output ((mStart + i) * (gridH * bdh) + (by_ * bdh + j)))
        (cellOf d (if weighted then vals i j * rwgts i else vals i j))
      else ef.frame.memory
    let efRestored : ExecFrame := { ef with frame := { ef.frame with memory := mMid } }
    have hinitRest : ∀ i' j', [i', j'] ∈ rest →
        efRestored.frame.memory.cell (fragAddr cta `output_local (i' * bdh + j')) = ⟨.fp32, some (vals i' j')⟩ := by
      intro i' j' hm
      show mMid.cell _ = _
      by_cases hlt : i < actualRows
      · simp only [mMid, hlt, ↓reduceIte]
        rw [DistState.cell_putCell_ne _ (by simp [addr, fragAddr])]
        exact hinit i' j' (List.mem_cons_of_mem _ hm)
      · simp only [mMid, hlt, ↓reduceIte]
        exact hinit i' j' (List.mem_cons_of_mem _ hm)
    have hwgtRest : ∀ i', i' < actualRows →
        efRestored.frame.memory.cell (addr `routed_expert_weights (mStart + i')) = cellOf d (rwgts i') := by
      intro i' hlt'
      show mMid.cell _ = _
      by_cases hlt : i < actualRows
      · simp only [mMid, hlt, ↓reduceIte]
        rw [DistState.cell_putCell_ne _ (by
          intro h
          have hreg := congrArg Addr.region h
          exact absurd (congrArg VeriTile.Triton.Region.name hreg) VeriTile.TileLang.DSL.atomicName_toString_ne)]
        exact hwgtInit i' hlt'
      · simp only [mMid, hlt, ↓reduceIte]
        exact hwgtInit i' hlt'
    obtain ⟨efFinal, hfinal, hnamesF, hwF, hfF⟩ :=
      ih efRestored hfl hnBy hnMs hnAr hnOutLoc hnWgt hnOutGlob hnd.2
        (fun y hy => hvalid y (List.mem_cons_of_mem _ hy)) hinitRest hwgtRest
    refine ⟨efFinal, ?_, hnamesF, ?_, ?_⟩
    · simp only [execParallel2D, hi31, hj31, decide_true, Bool.and_self, ↓reduceIte,
        bind, Except.bind, efIter, hstep]
      exact hfinal
    · intro i' j' hmem hlt'
      rcases List.mem_cons.1 hmem with heq | hmemR
      · cases heq
        rw [hfF _ (fun i'' j'' hmR _ hEq => by
          obtain ⟨i0, j0, hEqL, hi'', hj''⟩ := hvalid [i'', j''] (List.mem_cons_of_mem _ hmR)
          injection hEqL with h1 h2; injection h2 with h2 _; subst h1 h2
          have hOff : (mStart + i) * (gridH * bdh) + (by_ * bdh + j) =
              (mStart + i'') * (gridH * bdh) + (by_ * bdh + j'') := congrArg Addr.offset hEq
          have hcol1 : by_ * bdh + j < gridH * bdh := tile_lt_prod hby hj
          have hcol2 : by_ * bdh + j'' < gridH * bdh := tile_lt_prod hby hj''
          have hdhPos : 0 < gridH * bdh := Nat.mul_pos (Nat.zero_lt_of_lt hby) (Nat.zero_lt_of_lt hj)
          have hdiv1 : ((mStart + i) * (gridH * bdh) + (by_ * bdh + j)) / (gridH * bdh) = mStart + i := by
            rw [Nat.mul_comm, Nat.mul_add_div hdhPos, Nat.div_eq_of_lt hcol1, Nat.add_zero]
          have hdiv2 : ((mStart + i'') * (gridH * bdh) + (by_ * bdh + j'')) / (gridH * bdh) = mStart + i'' := by
            rw [Nat.mul_comm, Nat.mul_add_div hdhPos, Nat.div_eq_of_lt hcol2, Nat.add_zero]
          have hmod1 : ((mStart + i) * (gridH * bdh) + (by_ * bdh + j)) % (gridH * bdh) = by_ * bdh + j := by
            rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hcol1]
          have hmod2 : ((mStart + i'') * (gridH * bdh) + (by_ * bdh + j'')) % (gridH * bdh) = by_ * bdh + j'' := by
            rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hcol2]
          have hiEq : i = i'' := by
            have := congrArg (· / (gridH * bdh)) hOff; dsimp only at this; rw [hdiv1, hdiv2] at this; omega
          have hjEq : j = j'' := by
            have := congrArg (· % (gridH * bdh)) hOff; dsimp only at this; rw [hmod1, hmod2] at this; omega
          subst hiEq; subst hjEq
          exact hnd.1 hmR)]
        simp [efRestored, mMid, hlt', DistState.cell_putCell]
      · exact hwF i' j' hmemR hlt'
    · intro p hp
      rw [hfF p (fun i' j' hmR => hp i' j' (List.mem_cons_of_mem _ hmR))]
      show mMid.cell p = _
      by_cases hlt : i < actualRows
      · simp only [mMid, hlt, ↓reduceIte]
        exact DistState.cell_putCell_ne _ (hp i j List.mem_cons_self hlt) _
      · simp only [mMid, hlt, ↓reduceIte]

/-! ## 3. Quoted Negative-Control Programs (Wrong Expert Index & Unweighted Store) -/

/-- Negative-control quoted TileLang program: identical to `moeForwardRoutedStage1Program`
except `routed_expert_gate` and `routed_expert_up` are indexed with wrong expert index `0`
instead of `cur_group_idx`. -/
def moeForwardRoutedStage1WrongExpertProgram : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}) def moe_forward_tilelang_routed_stage1(dtype, group_sum, group_count, block_token=128, block_dhidden=128, block_dexpert=128, threads=256, num_stages=1): {
    dhidden, dexpert, n_routed_experts = T.const("dhidden, dexpert, n_routed_experts");
    scale = 1.44269504;
    M = math.ceil(group_sum / block_token) + group_count;
    accum_dtype = T.float32;
    input_shape = (group_sum, dhidden);
    intermediate_shape = (group_sum, dexpert);
    routed_expert_gate_shape = (n_routed_experts, dexpert, dhidden);
    routed_expert_up_shape = (n_routed_experts, dexpert, dhidden);
    group_sizes_shape = n_routed_experts;
    @T.prim_func def main(input: T.Tensor(input_shape, dtype), routed_expert_gate: T.Tensor(routed_expert_gate_shape, dtype), routed_expert_up: T.Tensor(routed_expert_up_shape, dtype), group_sizes: T.Tensor(group_sizes_shape, T.int32), group_offsets: T.Tensor(group_sizes_shape, T.int32), group_padded_offsets: T.Tensor(group_sizes_shape, T.int32), group_idx_for_bx: T.Tensor((M,), T.int32), up_logits: T.Tensor(intermediate_shape, dtype)): {
      with T.Kernel(M, T.ceildiv(dexpert, block_dexpert), threads=threads) as (bx, by): {
        input_shared = T.alloc_fragment((block_token, block_dhidden), dtype=dtype);
        routed_expert_gate_shared = T.alloc_shared((block_dexpert, block_dhidden), dtype=dtype);
        routed_expert_up_shared = T.alloc_shared((block_dexpert, block_dhidden), dtype=dtype);
        gate_logits_local = T.alloc_fragment((block_token, block_dexpert), dtype=accum_dtype);
        up_logits_local = T.alloc_fragment((block_token, block_dexpert), dtype=accum_dtype);
        T.use_swizzle(10);
        m_start_padded = bx * block_token;
        cur_group_idx = group_idx_for_bx[bx];
        cur_group_size = group_sizes[cur_group_idx];
        m_start = m_start_padded - group_padded_offsets[cur_group_idx] + group_offsets[cur_group_idx];
        actual_rows = T.max(0, T.min(block_token, cur_group_size - (m_start_padded - group_padded_offsets[cur_group_idx])));
        T.clear(gate_logits_local);
        T.clear(up_logits_local);
        for k in T.Pipelined(T.ceildiv(dhidden, block_dhidden), num_stages=num_stages): {
          T.copy(input[m_start:m_start + block_token, k * block_dhidden:(k + 1) * block_dhidden], input_shared);
          T.copy(routed_expert_gate[0, by * block_dexpert:(by + 1) * block_dexpert, k * block_dhidden:(k + 1) * block_dhidden], routed_expert_gate_shared);
          T.gemm(input_shared, routed_expert_gate_shared, gate_logits_local, transpose_B=True);
          T.copy(routed_expert_up[0, by * block_dexpert:(by + 1) * block_dexpert, k * block_dhidden:(k + 1) * block_dhidden], routed_expert_up_shared);
          T.gemm(input_shared, routed_expert_up_shared, up_logits_local, transpose_B=True)
        };
        for i, j in T.Parallel(block_token, block_dexpert): {
          gate_logits_local[i, j] = gate_logits_local[i, j] * (1.0 / (1.0 + T.exp2(-gate_logits_local[i, j] * scale)));
          up_logits_local[i, j] = up_logits_local[i, j] * gate_logits_local[i, j]
        };
        for i, j in T.Parallel(block_token, block_dexpert): {
          if i < actual_rows: {
            up_logits[m_start + i, by * block_dexpert + j] = up_logits_local[i, j]
          }
        }
      }
    };
    return main
  }
}

/-- Negative-control quoted TileLang program: identical to `moeForwardRoutedStage2Program`
except `routed_expert_down` is indexed with wrong expert index `0` instead of `cur_group_idx`. -/
def moeForwardRoutedStage2WrongExpertProgram : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}) def moe_forward_tilelang_routed_stage2(dtype, group_sum, group_count, block_token=128, block_dhidden=128, block_dexpert=128, threads=256, num_stages=1): {
    dhidden, dexpert, n_routed_experts = T.const("dhidden, dexpert, n_routed_experts");
    M = math.ceil(group_sum / block_token) + group_count;
    accum_dtype = T.float32;
    input_shape = (group_sum, dhidden);
    intermediate_shape = (group_sum, dexpert);
    routed_expert_down_shape = (n_routed_experts, dhidden, dexpert);
    routed_expert_weights_shape = group_sum;
    group_sizes_shape = n_routed_experts;
    @T.prim_func def main(up_logits: T.Tensor(intermediate_shape, dtype), routed_expert_down: T.Tensor(routed_expert_down_shape, dtype), routed_expert_weights: T.Tensor(routed_expert_weights_shape, dtype), group_sizes: T.Tensor(group_sizes_shape, T.int32), group_offsets: T.Tensor(group_sizes_shape, T.int32), group_padded_offsets: T.Tensor(group_sizes_shape, T.int32), group_idx_for_bx: T.Tensor((M,), T.int32), output: T.Tensor(input_shape, dtype)): {
      with T.Kernel(M, T.ceildiv(dhidden, block_dhidden), threads=threads) as (bx, by): {
        up_logits_shared = T.alloc_fragment((block_token, block_dexpert), dtype=dtype);
        routed_expert_down_shared = T.alloc_shared((block_dhidden, block_dexpert), dtype=dtype);
        output_local = T.alloc_fragment((block_token, block_dhidden), dtype=accum_dtype);
        T.use_swizzle(10);
        m_start_padded = bx * block_token;
        cur_group_idx = group_idx_for_bx[bx];
        cur_group_size = group_sizes[cur_group_idx];
        m_start = m_start_padded - group_padded_offsets[cur_group_idx] + group_offsets[cur_group_idx];
        actual_rows = T.max(0, T.min(block_token, cur_group_size - (m_start_padded - group_padded_offsets[cur_group_idx])));
        T.clear(output_local);
        for k in T.Pipelined(T.ceildiv(dexpert, block_dexpert), num_stages=num_stages): {
          T.copy(up_logits[m_start:m_start + block_token, k * block_dexpert:(k + 1) * block_dexpert], up_logits_shared);
          T.copy(routed_expert_down[0, by * block_dhidden:(by + 1) * block_dhidden, k * block_dexpert:(k + 1) * block_dexpert], routed_expert_down_shared);
          T.gemm(up_logits_shared, routed_expert_down_shared, output_local, transpose_B=True)
        };
        for i, j in T.Parallel(block_token, block_dhidden): {
          if i < actual_rows: {
            output[m_start + i, by * block_dhidden + j] = output_local[i, j] * routed_expert_weights[m_start + i]
          }
        }
      }
    };
    return main
  }
}

/-- Negative-control quoted TileLang program: identical to `moeForwardRoutedStage2Program`
except the routing-weight multiplication `* routed_expert_weights[m_start + i]` is omitted. -/
def moeForwardRoutedStage2UnweightedProgram : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}) def moe_forward_tilelang_routed_stage2(dtype, group_sum, group_count, block_token=128, block_dhidden=128, block_dexpert=128, threads=256, num_stages=1): {
    dhidden, dexpert, n_routed_experts = T.const("dhidden, dexpert, n_routed_experts");
    M = math.ceil(group_sum / block_token) + group_count;
    accum_dtype = T.float32;
    input_shape = (group_sum, dhidden);
    intermediate_shape = (group_sum, dexpert);
    routed_expert_down_shape = (n_routed_experts, dhidden, dexpert);
    routed_expert_weights_shape = group_sum;
    group_sizes_shape = n_routed_experts;
    @T.prim_func def main(up_logits: T.Tensor(intermediate_shape, dtype), routed_expert_down: T.Tensor(routed_expert_down_shape, dtype), routed_expert_weights: T.Tensor(routed_expert_weights_shape, dtype), group_sizes: T.Tensor(group_sizes_shape, T.int32), group_offsets: T.Tensor(group_sizes_shape, T.int32), group_padded_offsets: T.Tensor(group_sizes_shape, T.int32), group_idx_for_bx: T.Tensor((M,), T.int32), output: T.Tensor(input_shape, dtype)): {
      with T.Kernel(M, T.ceildiv(dhidden, block_dhidden), threads=threads) as (bx, by): {
        up_logits_shared = T.alloc_fragment((block_token, block_dexpert), dtype=dtype);
        routed_expert_down_shared = T.alloc_shared((block_dhidden, block_dexpert), dtype=dtype);
        output_local = T.alloc_fragment((block_token, block_dhidden), dtype=accum_dtype);
        T.use_swizzle(10);
        m_start_padded = bx * block_token;
        cur_group_idx = group_idx_for_bx[bx];
        cur_group_size = group_sizes[cur_group_idx];
        m_start = m_start_padded - group_padded_offsets[cur_group_idx] + group_offsets[cur_group_idx];
        actual_rows = T.max(0, T.min(block_token, cur_group_size - (m_start_padded - group_padded_offsets[cur_group_idx])));
        T.clear(output_local);
        for k in T.Pipelined(T.ceildiv(dexpert, block_dexpert), num_stages=num_stages): {
          T.copy(up_logits[m_start:m_start + block_token, k * block_dexpert:(k + 1) * block_dexpert], up_logits_shared);
          T.copy(routed_expert_down[cur_group_idx, by * block_dhidden:(by + 1) * block_dhidden, k * block_dexpert:(k + 1) * block_dexpert], routed_expert_down_shared);
          T.gemm(up_logits_shared, routed_expert_down_shared, output_local, transpose_B=True)
        };
        for i, j in T.Parallel(block_token, block_dhidden): {
          if i < actual_rows: {
            output[m_start + i, by * block_dhidden + j] = output_local[i, j]
          }
        }
      }
    };
    return main
  }
}

theorem moeForwardRoutedStage1WrongExpertProgram_accepted :
    moeForwardRoutedStage1WrongExpertProgram.accepted = true := by decide +kernel

theorem moeForwardRoutedStage2WrongExpertProgram_accepted :
    moeForwardRoutedStage2WrongExpertProgram.accepted = true := by decide +kernel

theorem moeForwardRoutedStage2UnweightedProgram_accepted :
    moeForwardRoutedStage2UnweightedProgram.accepted = true := by decide +kernel

theorem routedStage1_extractSwizzle :
    extractProgramSwizzle moeForwardRoutedStage1Program = .ok ⟨10, .row, true⟩ := by
  unfold extractProgramSwizzle
  rw [moeForwardRoutedStage1Program_tileOps]
  rfl

theorem routedStage2_extractSwizzle :
    extractProgramSwizzle moeForwardRoutedStage2Program = .ok ⟨10, .row, true⟩ := by
  unfold extractProgramSwizzle
  rw [moeForwardRoutedStage2Program_tileOps]
  rfl

theorem routedStage1WrongExpert_extractSwizzle :
    extractProgramSwizzle moeForwardRoutedStage1WrongExpertProgram = .ok ⟨10, .row, true⟩ := by
  unfold extractProgramSwizzle; decide +kernel

theorem routedStage2WrongExpert_extractSwizzle :
    extractProgramSwizzle moeForwardRoutedStage2WrongExpertProgram = .ok ⟨10, .row, true⟩ := by
  unfold extractProgramSwizzle; decide +kernel

theorem routedStage2Unweighted_extractSwizzle :
    extractProgramSwizzle moeForwardRoutedStage2UnweightedProgram = .ok ⟨10, .row, true⟩ := by
  unfold extractProgramSwizzle; decide +kernel

/-! ## 4. Bindings, Geometry, Memory Loaders, and `Program.bind` Lemmas -/

/-- Runtime bindings passed to `moeForwardRoutedStage1Program` and `moeForwardRoutedStage2Program`. -/
def routedBindings (d : MoEDType) (gs gc bt bdh bde th ns : Nat) : List (Name × Value) :=
  [ (`dtype, d.toValue),
    (`group_sum, .integer gs),
    (`group_count, .integer gc),
    (`block_token, .integer bt),
    (`block_dhidden, .integer bdh),
    (`block_dexpert, .integer bde),
    (`threads, .integer th),
    (`num_stages, .integer ns) ]

/-- Dynamic dimension environment matching `T.const("dhidden, dexpert, n_routed_experts")`. -/
def routedDimEnv (dhidden dexpert nExperts : Nat) : List (Name × Nat) :=
  [(`dhidden, dhidden), (`dexpert, dexpert), (`n_routed_experts, nExperts)]

/-- The bound AST expression for `M = math.ceil(group_sum / block_token) + group_count`. -/
def mExpr (gs gc bt : Nat) : Value :=
  .binary .add (.call `math.ceil [.pos (.binary .div (.integer gs) (.integer bt))]) (.integer gc)

/-- Admitted geometry for Routed MoE (`dhidden = gridH * bdh`, `dexpert = gridE * bde`,
arbitrary `groupSum` and `nExperts > 0`, signed int32 bounds). -/
structure RoutedGeometry (nExperts groupSum gridH gridE bt bdh bde : Nat) : Prop where
  nExperts_pos : 0 < nExperts
  gridH_pos : 0 < gridH
  gridE_pos : 0 < gridE
  bt_pos : 0 < bt
  bdh_pos : 0 < bdh
  bde_pos : 0 < bde
  nExperts_lt : nExperts < 2 ^ 30
  dhidden_lt : gridH * bdh < 2 ^ 30
  dexpert_lt : gridE * bde < 2 ^ 30
  rowSpan_lt : routedGridM groupSum nExperts bt * bt + groupSum + bt < 2 ^ 30

/-- The 4 int32 routing-table tensors loaded in global memory. -/
def LoadedRoutingTable {nExperts gridM : Nat} (rt : RoutingTable nExperts gridM)
    (σ : DistState) : Prop :=
  (∀ g : Fin nExperts, σ.cell (addr `group_sizes g.val) = intCellOf (rt.groupSizes g)) ∧
  (∀ g : Fin nExperts, σ.cell (addr `group_offsets g.val) = intCellOf (rt.groupOffsets g)) ∧
  (∀ g : Fin nExperts, σ.cell (addr `group_padded_offsets g.val) = intCellOf (rt.groupPaddedOffsets g)) ∧
  (∀ bx : Fin gridM, σ.cell (addr `group_idx_for_bx bx.val) = intCellOf (rt.groupIdxForBx bx).val)

/-- A 2D routed activation tensor `[groupSum, cols]` loaded in global memory, with finite
`d`-typed backing cells in trailing rows `groupSum ≤ r < maxRow` (which unmasked `T.copy`
tiled loads read and `if i < actual_rows:` discards). -/
def LoadedRoutedRows (name : Name) (groupSum cols maxRow : Nat) (d : MoEDType)
    (vals : Fin groupSum → Fin cols → ℝ) (σ : DistState) : Prop :=
  (∀ (r : Fin groupSum) (c : Fin cols),
    σ.cell (addr name (r.val * cols + c.val)) = cellOf d (vals r c)) ∧
  (∀ (r : Nat) (c : Fin cols), groupSum ≤ r → r < maxRow →
    ∃ v : ℝ, σ.cell (addr name (r * cols + c.val)) = cellOf d v)

/-- Finite trailing backing cells for `up_logits` in `[groupSum, maxRow)`. -/
def RoutedTailFinite (name : Name) (groupSum cols maxRow : Nat) (d : MoEDType)
    (σ : DistState) : Prop :=
  ∀ (r : Nat) (c : Fin cols), groupSum ≤ r → r < maxRow →
    ∃ v : ℝ, σ.cell (addr name (r * cols + c.val)) = cellOf d v

/-- A 3D routed expert weight tensor `[nExperts, rows, cols]` loaded in global memory. -/
def LoadedRoutedWeight3D (name : Name) (nExperts rows cols : Nat) (d : MoEDType)
    (w : Fin nExperts → Fin rows → Fin cols → ℝ) (σ : DistState) : Prop :=
  ∀ (g : Fin nExperts) (r : Fin rows) (c : Fin cols),
    σ.cell (addr name (g.val * (rows * cols) + r.val * cols + c.val)) = cellOf d (w g r c)

/-- The 1D per-row routing weights `[groupSum]` loaded in global memory. -/
def LoadedRoutedExpertWeights (groupSum : Nat) (d : MoEDType)
    (rw : Fin groupSum → ℝ) (σ : DistState) : Prop :=
  ∀ r : Fin groupSum, σ.cell (addr `routed_expert_weights r.val) = cellOf d (rw r)

private def extRowOf {groupSum cols maxRow : Nat} {d : MoEDType} {name : Name}
    {vals : Fin groupSum → Fin cols → ℝ} {σ : DistState}
    (h : LoadedRoutedRows name groupSum cols maxRow d vals σ)
    (r : Nat) (c : Fin cols) : ℝ :=
  if hr : r < groupSum then vals ⟨r, hr⟩ c
  else if hm : r < maxRow then Classical.choose (h.2 r c (Nat.le_of_not_lt hr) hm)
  else 0

private theorem extRowOf_cell {groupSum cols maxRow : Nat} {d : MoEDType} {name : Name}
    {vals : Fin groupSum → Fin cols → ℝ} {σ : DistState}
    (h : LoadedRoutedRows name groupSum cols maxRow d vals σ)
    {r : Nat} (hrM : r < maxRow) (c : Fin cols) :
    σ.cell (addr name (r * cols + c.val)) = cellOf d (extRowOf h r c) := by
  unfold extRowOf
  by_cases hr : r < groupSum
  · simp only [hr, ↓reduceDIte]
    exact h.1 ⟨r, hr⟩ c
  · simp only [hr, hrM, ↓reduceDIte]
    exact Classical.choose_spec (h.2 r c (Nat.le_of_not_lt hr) hrM)

private theorem extRowOf_lt {groupSum cols maxRow : Nat} {d : MoEDType} {name : Name}
    {vals : Fin groupSum → Fin cols → ℝ} {σ : DistState}
    (h : LoadedRoutedRows name groupSum cols maxRow d vals σ)
    {r : Nat} (hr : r < groupSum) (c : Fin cols) :
    extRowOf h r c = vals ⟨r, hr⟩ c := by
  simp [extRowOf, hr]

private def routedPrelude (bt : Nat) : List Statement :=
  [ .assign (.variable `m_start_padded) (.binary .mul (.ident `bx) (.integer bt)),
    .assign (.variable `cur_group_idx) (.index `group_idx_for_bx [.atIndex (.ident `bx)]),
    .assign (.variable `cur_group_size) (.index `group_sizes [.atIndex (.ident `cur_group_idx)]),
    .assign (.variable `m_start)
      (.binary .add
        (.binary .sub (.ident `m_start_padded) (.index `group_padded_offsets [.atIndex (.ident `cur_group_idx)]))
        (.index `group_offsets [.atIndex (.ident `cur_group_idx)])),
    .assign (.variable `actual_rows)
      (.call `T.max [.pos (.integer 0), .pos (.call `T.min [.pos (.integer bt), .pos
        (.binary .sub (.ident `cur_group_size)
          (.binary .sub (.ident `m_start_padded)
            (.index `group_padded_offsets [.atIndex (.ident `cur_group_idx)])))])]) ]

private def routedStage1KBody (expertIdx : Value) (bt bdh bde : Nat) : List Statement :=
  [ .invoke `T.copy [.pos (.index `input
        [.slice (some (.ident `m_start)) (some (.binary .add (.ident `m_start) (.integer bt))),
         .slice (some (.binary .mul (.ident `k) (.integer bdh)))
                (some (.binary .mul (.binary .add (.ident `k) (.integer 1)) (.integer bdh)))]),
      .pos (.ident `input_shared)],
    .invoke `T.copy [.pos (.index `routed_expert_gate
        [.atIndex expertIdx,
         .slice (some (.binary .mul (.ident `by) (.integer bde)))
                (some (.binary .mul (.binary .add (.ident `by) (.integer 1)) (.integer bde))),
         .slice (some (.binary .mul (.ident `k) (.integer bdh)))
                (some (.binary .mul (.binary .add (.ident `k) (.integer 1)) (.integer bdh)))]),
      .pos (.ident `routed_expert_gate_shared)],
    .invoke `T.gemm [.pos (.ident `input_shared), .pos (.ident `routed_expert_gate_shared),
      .pos (.ident `gate_logits_local), .keyword `transpose_B (.boolean true)],
    .invoke `T.copy [.pos (.index `routed_expert_up
        [.atIndex expertIdx,
         .slice (some (.binary .mul (.ident `by) (.integer bde)))
                (some (.binary .mul (.binary .add (.ident `by) (.integer 1)) (.integer bde))),
         .slice (some (.binary .mul (.ident `k) (.integer bdh)))
                (some (.binary .mul (.binary .add (.ident `k) (.integer 1)) (.integer bdh)))]),
      .pos (.ident `routed_expert_up_shared)],
    .invoke `T.gemm [.pos (.ident `input_shared), .pos (.ident `routed_expert_up_shared),
      .pos (.ident `up_logits_local), .keyword `transpose_B (.boolean true)] ]

private def routedStage1BoundBody (expertIdx : Value) (d : MoEDType) (bt bdh bde ns : Nat) : List Statement :=
  [ .assign (.variable `input_shared)
      (.call `T.alloc_fragment [.pos (.tuple [.integer bt, .integer bdh]), .keyword `dtype d.toValue]),
    .assign (.variable `routed_expert_gate_shared)
      (.call `T.alloc_shared [.pos (.tuple [.integer bde, .integer bdh]), .keyword `dtype d.toValue]),
    .assign (.variable `routed_expert_up_shared)
      (.call `T.alloc_shared [.pos (.tuple [.integer bde, .integer bdh]), .keyword `dtype d.toValue]),
    .assign (.variable `gate_logits_local)
      (.call `T.alloc_fragment [.pos (.tuple [.integer bt, .integer bde]), .keyword `dtype (.ident `T.float32)]),
    .assign (.variable `up_logits_local)
      (.call `T.alloc_fragment [.pos (.tuple [.integer bt, .integer bde]), .keyword `dtype (.ident `T.float32)]),
    .invoke `T.use_swizzle [.pos (.integer 10)] ] ++
  routedPrelude bt ++
  [ .invoke `T.clear [.pos (.ident `gate_logits_local)],
    .invoke `T.clear [.pos (.ident `up_logits_local)],
    .loop [`k] `T.Pipelined
      [.pos (.call `T.ceildiv [.pos (.ident `dhidden), .pos (.integer bdh)]),
       .keyword `num_stages (.integer ns)]
      (routedStage1KBody expertIdx bt bdh bde),
    .loop [`i, `j] `T.Parallel [.pos (.integer bt), .pos (.integer bde)] siluMulBody,
    .loop [`i, `j] `T.Parallel [.pos (.integer bt), .pos (.integer bde)] (routedStage1StoreBody bde) ]

private def routedStage2KBody (expertIdx : Value) (bt bdh bde : Nat) : List Statement :=
  [ .invoke `T.copy [.pos (.index `up_logits
        [.slice (some (.ident `m_start)) (some (.binary .add (.ident `m_start) (.integer bt))),
         .slice (some (.binary .mul (.ident `k) (.integer bde)))
                (some (.binary .mul (.binary .add (.ident `k) (.integer 1)) (.integer bde)))]),
      .pos (.ident `up_logits_shared)],
    .invoke `T.copy [.pos (.index `routed_expert_down
        [.atIndex expertIdx,
         .slice (some (.binary .mul (.ident `by) (.integer bdh)))
                (some (.binary .mul (.binary .add (.ident `by) (.integer 1)) (.integer bdh))),
         .slice (some (.binary .mul (.ident `k) (.integer bde)))
                (some (.binary .mul (.binary .add (.ident `k) (.integer 1)) (.integer bde)))]),
      .pos (.ident `routed_expert_down_shared)],
    .invoke `T.gemm [.pos (.ident `up_logits_shared), .pos (.ident `routed_expert_down_shared),
      .pos (.ident `output_local), .keyword `transpose_B (.boolean true)] ]

private def routedStage2BoundBody (expertIdx : Value) (weighted : Bool)
    (d : MoEDType) (bt bdh bde ns : Nat) : List Statement :=
  [ .assign (.variable `up_logits_shared)
      (.call `T.alloc_fragment [.pos (.tuple [.integer bt, .integer bde]), .keyword `dtype d.toValue]),
    .assign (.variable `routed_expert_down_shared)
      (.call `T.alloc_shared [.pos (.tuple [.integer bdh, .integer bde]), .keyword `dtype d.toValue]),
    .assign (.variable `output_local)
      (.call `T.alloc_fragment [.pos (.tuple [.integer bt, .integer bdh]), .keyword `dtype (.ident `T.float32)]),
    .invoke `T.use_swizzle [.pos (.integer 10)] ] ++
  routedPrelude bt ++
  [ .invoke `T.clear [.pos (.ident `output_local)],
    .loop [`k] `T.Pipelined
      [.pos (.call `T.ceildiv [.pos (.ident `dexpert), .pos (.integer bde)]),
       .keyword `num_stages (.integer ns)]
      (routedStage2KBody expertIdx bt bdh bde),
    .loop [`i, `j] `T.Parallel [.pos (.integer bt), .pos (.integer bdh)] (routedStage2StoreBody bdh weighted) ]

private def routedStage1Prog (wrongExpert : Bool) : Program :=
  if wrongExpert then moeForwardRoutedStage1WrongExpertProgram else moeForwardRoutedStage1Program

private def routedStage2Prog (wrongExpert weighted : Bool) : Program :=
  if wrongExpert then moeForwardRoutedStage2WrongExpertProgram
  else if weighted then moeForwardRoutedStage2Program
  else moeForwardRoutedStage2UnweightedProgram

private def routedStage1ExpertExpr (wrongExpert : Bool) : Value :=
  if wrongExpert then .integer 0 else .ident `cur_group_idx

private theorem routedStage1_bind_prim (wrongExpert : Bool) (d : MoEDType)
    (gs gc bt bdh bde th ns : Nat) :
    ∃ bp outer prelude prim ret,
      (routedStage1Prog wrongExpert).bind (routedBindings d gs gc bt bdh bde th ns) = .ok bp ∧
      bp.definition = .factory outer prelude prim ret ∧
      prim.params =
        [ Parameter.tensor `input (.tuple [.integer gs, .ident `dhidden]) d.toValue,
          Parameter.tensor `routed_expert_gate (.tuple [.ident `n_routed_experts, .ident `dexpert, .ident `dhidden]) d.toValue,
          Parameter.tensor `routed_expert_up (.tuple [.ident `n_routed_experts, .ident `dexpert, .ident `dhidden]) d.toValue,
          Parameter.tensor `group_sizes (.ident `n_routed_experts) (.ident `T.int32),
          Parameter.tensor `group_offsets (.ident `n_routed_experts) (.ident `T.int32),
          Parameter.tensor `group_padded_offsets (.ident `n_routed_experts) (.ident `T.int32),
          Parameter.tensor `group_idx_for_bx (.tuple [mExpr gs gc bt]) (.ident `T.int32),
          Parameter.tensor `up_logits (.tuple [.integer gs, .ident `dexpert]) d.toValue ] ∧
      prim.body =
        [ .kernel
            [ .pos (mExpr gs gc bt),
              .pos (.call `T.ceildiv [.pos (.ident `dexpert), .pos (.integer bde)]),
              .keyword `threads (.integer th) ]
            [`bx, `by]
            (routedStage1BoundBody (routedStage1ExpertExpr wrongExpert) d bt bdh bde ns) ] := by
  cases wrongExpert <;> cases d <;> exact ⟨_, _, _, _, _, rfl, rfl, rfl, rfl⟩

private theorem routedStage2_bind_prim (wrongExpert weighted : Bool)
    (hvalid : wrongExpert = true → weighted = true) (d : MoEDType)
    (gs gc bt bdh bde th ns : Nat) :
    ∃ bp outer prelude prim ret,
      (routedStage2Prog wrongExpert weighted).bind (routedBindings d gs gc bt bdh bde th ns) = .ok bp ∧
      bp.definition = .factory outer prelude prim ret ∧
      prim.params =
        [ Parameter.tensor `up_logits (.tuple [.integer gs, .ident `dexpert]) d.toValue,
          Parameter.tensor `routed_expert_down (.tuple [.ident `n_routed_experts, .ident `dhidden, .ident `dexpert]) d.toValue,
          Parameter.tensor `routed_expert_weights (.integer gs) d.toValue,
          Parameter.tensor `group_sizes (.ident `n_routed_experts) (.ident `T.int32),
          Parameter.tensor `group_offsets (.ident `n_routed_experts) (.ident `T.int32),
          Parameter.tensor `group_padded_offsets (.ident `n_routed_experts) (.ident `T.int32),
          Parameter.tensor `group_idx_for_bx (.tuple [mExpr gs gc bt]) (.ident `T.int32),
          Parameter.tensor `output (.tuple [.integer gs, .ident `dhidden]) d.toValue ] ∧
      prim.body =
        [ .kernel
            [ .pos (mExpr gs gc bt),
              .pos (.call `T.ceildiv [.pos (.ident `dhidden), .pos (.integer bdh)]),
              .keyword `threads (.integer th) ]
            [`bx, `by]
            (routedStage2BoundBody (routedStage1ExpertExpr wrongExpert) weighted d bt bdh bde ns) ] := by
  cases wrongExpert
  · cases weighted <;> cases d <;> exact ⟨_, _, _, _, _, rfl, rfl, rfl, rfl⟩
  · have hw := hvalid rfl; subst hw
    cases d <;> exact ⟨_, _, _, _, _, rfl, rfl, rfl, rfl⟩

/-! ## 5. Unified Per-CTA & Swizzled Grid Proofs for Routed Stage 1 -/

private theorem routedPrelude_exec (cta : Cta) (dimEnv : List (Name × Nat))
    (nExperts groupSum bt gridM : Nat)
    (rt : RoutingTable nExperts gridM) (hv : ValidRouting rt groupSum bt)
    (bx : Fin gridM)
    (hnExp31 : nExperts < 2 ^ 30)
    (hspan31 : gridM * bt + groupSum + bt < 2 ^ 30)
    (ef : ExecFrame)
    (hRT : LoadedRoutingTable rt ef.frame.memory)
    (hnBx : ef.frame.names.lookup `bx = some (.integer bx.val))
    (hnGs : ef.frame.names.lookup `group_sizes =
      some (.region ⟨addr `group_sizes 0, denseAxes [nExperts], .int, false⟩))
    (hnGo : ef.frame.names.lookup `group_offsets =
      some (.region ⟨addr `group_offsets 0, denseAxes [nExperts], .int, false⟩))
    (hnGp : ef.frame.names.lookup `group_padded_offsets =
      some (.region ⟨addr `group_padded_offsets 0, denseAxes [nExperts], .int, false⟩))
    (hnGi : ef.frame.names.lookup `group_idx_for_bx =
      some (.region ⟨addr `group_idx_for_bx 0, denseAxes [gridM], .int, false⟩))
    (hnf1 : `m_start_padded ∉ ef.frame.fixed)
    (hnf2 : `cur_group_idx ∉ ef.frame.fixed)
    (hnf3 : `cur_group_size ∉ ef.frame.fixed)
    (hnf4 : `m_start ∉ ef.frame.fixed)
    (hnf5 : `actual_rows ∉ ef.frame.fixed)
    (hfr1 : ef.frame.names.lookup `m_start_padded = none)
    (hfr2 : ef.frame.names.lookup `cur_group_idx = none)
    (hfr3 : ef.frame.names.lookup `cur_group_size = none)
    (hfr4 : ef.frame.names.lookup `m_start = none)
    (hfr5 : ef.frame.names.lookup `actual_rows = none) :
    execStmts .triv cta dimEnv ef (routedPrelude bt) =
      .ok { ef with frame := { ef.frame with names :=
        (`actual_rows, .integer (rt.actualRows bt bx : Int)) ::
        (`m_start, .integer (rt.mStart bt bx : Int)) ::
        (`cur_group_size, .integer (rt.groupSizes (rt.groupIdxForBx bx) : Int)) ::
        (`cur_group_idx, .integer ((rt.groupIdxForBx bx).val : Int)) ::
        (`m_start_padded, .integer ((bx.val * bt : Nat) : Int)) ::
        ef.frame.names } } := by
  let g := rt.groupIdxForBx bx
  have hbt31 : bt < 2 ^ 31 := by omega
  have hbxbt : bx.val * bt < gridM * bt := mul_lt_prod_of_lt bx.isLt hv.blockToken_pos
  have hbxbt31 : bx.val * bt < 2 ^ 31 := by omega
  have hg31 : g.val < 2 ^ 31 := by have := g.isLt; omega
  have hgszBound : rt.groupSizes g ≤ groupSum := by have := hv.offsets_bound g; omega
  have hgsz31 : rt.groupSizes g < 2 ^ 31 := by omega
  have hgoBound : rt.groupOffsets g ≤ groupSum := by have := hv.offsets_bound g; omega
  have hgo31 : rt.groupOffsets g < 2 ^ 31 := by omega
  have hgpLe : rt.groupPaddedOffsets g ≤ bx.val * bt := hv.padded_le_mstart bx
  have hgp31 : rt.groupPaddedOffsets g < 2 ^ 31 := by omega
  -- Step 1: m_start_padded = bx * bt
  have hs1 : Expr.step ef.frame (.assign (.variable `m_start_padded) (.binary .mul (.ident `bx) (.integer bt))) =
      .ok { ef.frame with names := (`m_start_padded, .integer ((bx.val * bt : Nat) : Int)) :: ef.frame.names } := by
    refine execStep_assign_var_int ef.frame `m_start_padded _ _ hnf1 hfr1 ?_
    simpa [Int.natCast_mul] using eval_mul_nat ef.frame (eval_ident _ hnBx) (eval_integer _ hbt31) hbxbt31
  let f1 : Expr.Frame := { ef.frame with names := (`m_start_padded, .integer ((bx.val * bt : Nat) : Int)) :: ef.frame.names }
  -- Step 2: cur_group_idx = group_idx_for_bx[bx]
  have hs2 : Expr.step f1 (.assign (.variable `cur_group_idx) (.index `group_idx_for_bx [.atIndex (.ident `bx)])) =
      .ok { f1 with names := (`cur_group_idx, .integer g.val) :: f1.names } := by
    refine execStep_assign_var_int f1 `cur_group_idx _ _ hnf2 hfr2 ?_
    exact eval_index1d_int32 f1 `group_idx_for_bx _ gridM bx.val g.val
      hnGi (eval_ident _ hnBx) bx.isLt hg31 (hRT.2.2.2 bx)
  let f2 : Expr.Frame := { f1 with names := (`cur_group_idx, .integer g.val) :: f1.names }
  -- Step 3: cur_group_size = group_sizes[cur_group_idx]
  have hs3 : Expr.step f2 (.assign (.variable `cur_group_size) (.index `group_sizes [.atIndex (.ident `cur_group_idx)])) =
      .ok { f2 with names := (`cur_group_size, .integer (rt.groupSizes g)) :: f2.names } := by
    refine execStep_assign_var_int f2 `cur_group_size _ _ hnf3 hfr3 ?_
    exact eval_index1d_int32 f2 `group_sizes _ nExperts g.val (rt.groupSizes g)
      hnGs (eval_ident _ rfl) g.isLt hgsz31 (hRT.1 g)
  let f3 : Expr.Frame := { f2 with names := (`cur_group_size, .integer (rt.groupSizes g)) :: f2.names }
  -- Step 4: m_start = m_start_padded - group_padded_offsets[cur_group_idx] + group_offsets[cur_group_idx]
  have heGp3 : Expr.eval f3 (.index `group_padded_offsets [.atIndex (.ident `cur_group_idx)]) =
      .ok (.integer (rt.groupPaddedOffsets g)) :=
    eval_index1d_int32 f3 `group_padded_offsets _ nExperts g.val (rt.groupPaddedOffsets g)
      hnGp (eval_ident _ rfl) g.isLt hgp31 (hRT.2.2.1 g)
  have heGo3 : Expr.eval f3 (.index `group_offsets [.atIndex (.ident `cur_group_idx)]) =
      .ok (.integer (rt.groupOffsets g)) :=
    eval_index1d_int32 f3 `group_offsets _ nExperts g.val (rt.groupOffsets g)
      hnGo (eval_ident _ rfl) g.isLt hgo31 (hRT.2.1 g)
  have heLocOff3 : Expr.eval f3 (.binary .sub (.ident `m_start_padded) (.index `group_padded_offsets [.atIndex (.ident `cur_group_idx)])) =
      .ok (.integer (rt.localOffset bt bx : Int)) := by
    have hlo : -(2 : Int) ^ 31 ≤ ((bx.val * bt : Nat) : Int) - (rt.groupPaddedOffsets g : Int) := by omega
    have hhi : ((bx.val * bt : Nat) : Int) - (rt.groupPaddedOffsets g : Int) < (2 : Int) ^ 31 := by omega
    have hsub := eval_sub_int f3 (eval_ident f3 (n := `m_start_padded) rfl) heGp3 hlo hhi
    have heq : ((bx.val * bt : Nat) : Int) - (rt.groupPaddedOffsets g : Int) = (rt.localOffset bt bx : Int) := by
      unfold RoutingTable.localOffset; dsimp only [g] at *; omega
    rwa [heq] at hsub
  have hs4 : Expr.step f3 (.assign (.variable `m_start)
        (.binary .add
          (.binary .sub (.ident `m_start_padded) (.index `group_padded_offsets [.atIndex (.ident `cur_group_idx)]))
          (.index `group_offsets [.atIndex (.ident `cur_group_idx)]))) =
      .ok { f3 with names := (`m_start, .integer (rt.mStart bt bx)) :: f3.names } := by
    refine execStep_assign_var_int f3 `m_start _ _ hnf4 hfr4 ?_
    have hlo : -(2 : Int) ^ 31 ≤ (rt.localOffset bt bx : Int) + (rt.groupOffsets g : Int) := by omega
    have hhi : (rt.localOffset bt bx : Int) + (rt.groupOffsets g : Int) < (2 : Int) ^ 31 := by
      unfold RoutingTable.localOffset; dsimp only [g] at *; omega
    have hadd := eval_add_int f3 heLocOff3 heGo3 hlo hhi
    have heq : (rt.localOffset bt bx : Int) + (rt.groupOffsets g : Int) = (rt.mStart bt bx : Int) := by
      unfold RoutingTable.mStart; dsimp only [g] at *; omega
    rwa [heq] at hadd
  let f4 : Expr.Frame := { f3 with names := (`m_start, .integer (rt.mStart bt bx)) :: f3.names }
  -- Step 5: actual_rows = T.max(0, T.min(bt, cur_group_size - (m_start_padded - group_padded_offsets[cur_group_idx])))
  have heGp4 : Expr.eval f4 (.index `group_padded_offsets [.atIndex (.ident `cur_group_idx)]) =
      .ok (.integer (rt.groupPaddedOffsets g)) :=
    eval_index1d_int32 f4 `group_padded_offsets _ nExperts g.val (rt.groupPaddedOffsets g)
      hnGp (eval_ident _ rfl) g.isLt hgp31 (hRT.2.2.1 g)
  have heLocOff4 : Expr.eval f4 (.binary .sub (.ident `m_start_padded) (.index `group_padded_offsets [.atIndex (.ident `cur_group_idx)])) =
      .ok (.integer (rt.localOffset bt bx : Int)) := by
    have hlo : -(2 : Int) ^ 31 ≤ ((bx.val * bt : Nat) : Int) - (rt.groupPaddedOffsets g : Int) := by omega
    have hhi : ((bx.val * bt : Nat) : Int) - (rt.groupPaddedOffsets g : Int) < (2 : Int) ^ 31 := by omega
    have hsub := eval_sub_int f4 (eval_ident f4 (n := `m_start_padded) rfl) heGp4 hlo hhi
    have heq : ((bx.val * bt : Nat) : Int) - (rt.groupPaddedOffsets g : Int) = (rt.localOffset bt bx : Int) := by
      unfold RoutingTable.localOffset; dsimp only [g] at *; omega
    rwa [heq] at hsub
  have heDiff4 : Expr.eval f4 (.binary .sub (.ident `cur_group_size)
        (.binary .sub (.ident `m_start_padded) (.index `group_padded_offsets [.atIndex (.ident `cur_group_idx)]))) =
      .ok (.integer ((rt.groupSizes g : Int) - (rt.localOffset bt bx : Int))) := by
    have hlo : -(2 : Int) ^ 31 ≤ (rt.groupSizes g : Int) - (rt.localOffset bt bx : Int) := by
      unfold RoutingTable.localOffset; dsimp only [g] at *; omega
    have hhi : (rt.groupSizes g : Int) - (rt.localOffset bt bx : Int) < (2 : Int) ^ 31 := by
      unfold RoutingTable.localOffset; dsimp only [g] at *; omega
    exact eval_sub_int f4 (eval_ident _ rfl) heLocOff4 hlo hhi
  have heMin4 : Expr.eval f4 (.call `T.min [.pos (.integer bt), .pos (.binary .sub (.ident `cur_group_size)
        (.binary .sub (.ident `m_start_padded) (.index `group_padded_offsets [.atIndex (.ident `cur_group_idx)])))]) =
      .ok (.integer (min (bt : Int) ((rt.groupSizes g : Int) - (rt.localOffset bt bx : Int)))) := by
    have hlo : -(2 : Int) ^ 31 ≤ min (bt : Int) ((rt.groupSizes g : Int) - (rt.localOffset bt bx : Int)) := by
      unfold RoutingTable.localOffset; dsimp only [g] at *; omega
    have hhi : min (bt : Int) ((rt.groupSizes g : Int) - (rt.localOffset bt bx : Int)) < (2 : Int) ^ 31 := by
      unfold RoutingTable.localOffset; dsimp only [g] at *; omega
    exact eval_min_int f4 (eval_integer _ hbt31) heDiff4 hlo hhi
  have hs5 : Expr.step f4 (.assign (.variable `actual_rows)
        (.call `T.max [.pos (.integer 0), .pos (.call `T.min [.pos (.integer bt), .pos
          (.binary .sub (.ident `cur_group_size)
            (.binary .sub (.ident `m_start_padded)
              (.index `group_padded_offsets [.atIndex (.ident `cur_group_idx)])))])])) =
      .ok { f4 with names := (`actual_rows, .integer (rt.actualRows bt bx)) :: f4.names } := by
    refine execStep_assign_var_int f4 `actual_rows _ _ hnf5 hfr5 ?_
    have hlo : -(2 : Int) ^ 31 ≤ max (0 : Int) (min (bt : Int) ((rt.groupSizes g : Int) - (rt.localOffset bt bx : Int))) := by
      unfold RoutingTable.localOffset; dsimp only [g] at *; omega
    have hhi : max (0 : Int) (min (bt : Int) ((rt.groupSizes g : Int) - (rt.localOffset bt bx : Int))) < (2 : Int) ^ 31 := by
      unfold RoutingTable.localOffset; dsimp only [g] at *; omega
    have hzero : Expr.eval f4 (.integer 0) = .ok (.integer (0 : Int)) :=
      eval_integer f4 (n := 0) (by omega)
    have hmax := eval_max_int f4 hzero heMin4 hlo hhi
    have heq := rt.actualRows_int_eq bt bx
    change max (0 : Int) (min (bt : Int) ((rt.groupSizes g : Int) - (rt.localOffset bt bx : Int))) =
      (rt.actualRows bt bx : Int) at heq
    rwa [heq] at hmax
  have hst5 : execStmt .triv cta dimEnv ⟨f4, ef.allocShapes⟩
        (.assign (.variable `actual_rows)
          (.call `T.max [.pos (.integer 0), .pos (.call `T.min [.pos (.integer bt), .pos
            (.binary .sub (.ident `cur_group_size)
              (.binary .sub (.ident `m_start_padded)
                (.index `group_padded_offsets [.atIndex (.ident `cur_group_idx)])))])])) =
      .ok { ef with frame := { f4 with names := (`actual_rows, .integer (rt.actualRows bt bx : Int)) :: f4.names } } := by
    change (do let f' ← Expr.step f4 _; pure { ef with frame := f' }) = _
    rw [hs5]; rfl
  simp only [routedPrelude, execStmts, bind, Except.bind]
  have hst1 : execStmt .triv cta dimEnv ef (.assign (.variable `m_start_padded) (.binary .mul (.ident `bx) (.integer bt))) =
      .ok ⟨f1, ef.allocShapes⟩ := by
    change (do let f' ← Expr.step ef.frame _; pure { ef with frame := f' }) = _
    rw [hs1]; rfl
  have hst2 : execStmt .triv cta dimEnv ⟨f1, ef.allocShapes⟩ (.assign (.variable `cur_group_idx) (.index `group_idx_for_bx [.atIndex (.ident `bx)])) =
      .ok ⟨f2, ef.allocShapes⟩ := by
    change (do let f' ← Expr.step f1 _; pure { ef with frame := f' }) = _
    rw [hs2]; rfl
  have hst3 : execStmt .triv cta dimEnv ⟨f2, ef.allocShapes⟩ (.assign (.variable `cur_group_size) (.index `group_sizes [.atIndex (.ident `cur_group_idx)])) =
      .ok ⟨f3, ef.allocShapes⟩ := by
    change (do let f' ← Expr.step f2 _; pure { ef with frame := f' }) = _
    rw [hs3]; rfl
  have hst4 : execStmt .triv cta dimEnv ⟨f3, ef.allocShapes⟩ (.assign (.variable `m_start)
        (.binary .add (.binary .sub (.ident `m_start_padded)
          (.index `group_padded_offsets [.atIndex (.ident `cur_group_idx)]))
          (.index `group_offsets [.atIndex (.ident `cur_group_idx)]))) =
      .ok ⟨f4, ef.allocShapes⟩ := by
    change (do let f' ← Expr.step f3 _; pure { ef with frame := f' }) = _
    rw [hs4]; rfl
  rw [hst1]; dsimp only; rw [hst2]; dsimp only; rw [hst3]; dsimp only; rw [hst4]; dsimp only; rw [hst5]

/-- Unified per-CTA correctness of `routedStage1Prog wrongExpert` (`false` = `moeForwardRoutedStage1Program`,
`true` = `moeForwardRoutedStage1WrongExpertProgram`). -/
theorem routedStage1_cta_eval (wrongExpert : Bool)
    (nExperts groupSum gridH gridE bt bdh bde th ns : Nat) (d : MoEDType)
    (hg : RoutedGeometry nExperts groupSum gridH gridE bt bdh bde)
    (rt : RoutingTable nExperts (routedGridM groupSum nExperts bt))
    (hv : ValidRouting rt groupSum bt)
    (input : Fin groupSum → Fin (gridH * bdh) → ℝ)
    (wGate wUp : Fin nExperts → Fin (gridE * bde) → Fin (gridH * bdh) → ℝ)
    (b : BlockIdx) (hb : ({ gx := routedGridM groupSum nExperts bt, gy := gridE, gz := 1 } : GridDim).InBounds b)
    (σ : DistState)
    (hRT : LoadedRoutingTable rt σ)
    (hIn : LoadedRoutedRows `input groupSum (gridH * bdh)
      (routedGridM groupSum nExperts bt * bt + groupSum + bt) d input σ)
    (hWg : LoadedRoutedWeight3D `routed_expert_gate nExperts (gridE * bde) (gridH * bdh) d wGate σ)
    (hWu : LoadedRoutedWeight3D `routed_expert_up nExperts (gridE * bde) (gridH * bdh) d wUp σ) :
    let bx : Fin (routedGridM groupSum nExperts bt) := ⟨b.bx, hb.1⟩
    let effExp : Fin nExperts := if wrongExpert then ⟨0, hg.nExperts_pos⟩ else rt.groupIdxForBx bx
    ∃ σ',
      execProgramCta .triv (routedStage1Prog wrongExpert)
        (routedBindings d groupSum nExperts bt bdh bde th ns)
        (routedDimEnv (gridH * bdh) (gridE * bde) nExperts)
        ⟨routedGridM groupSum nExperts bt, gridE, 1⟩ b σ = .ok σ' ∧
      (∀ (i : Nat) (hi : i < rt.actualRows bt bx) (j : Fin bde),
        σ'.cell (addr `up_logits ((rt.mStart bt bx + i) * (gridE * bde) + (b.by_ * bde + j.val))) =
          cellOf d (expertStage1Spec
            (input ⟨rt.mStart bt bx + i, (hv.row_in_expert_slice bx hi).2.2⟩)
            (wGate effExp) (wUp effExp)
            ⟨b.by_ * bde + j.val, tile_lt_prod hb.2.1 j.isLt⟩)) ∧
      (∀ p : Addr,
        (p.space = .global 0 →
          ¬ (p.region = ⟨(`up_logits).toString⟩ ∧
              ∃ i < rt.actualRows bt bx, ∃ j < bde,
                p.offset = (rt.mStart bt bx + i) * (gridE * bde) + (b.by_ * bde + j))) →
        p.space = .global 0 →
        σ'.cell p = σ.cell p) := by
  intro bx effExp
  let gridM := routedGridM groupSum nExperts bt
  let maxRow := gridM * bt + groupSum + bt
  have hbx : b.bx < gridM := hb.1
  have hby : b.by_ < gridE := hb.2.1
  have hbz : b.bz = 0 := by have : b.bz < 1 := hb.2.2; omega
  have hspan : maxRow < 2 ^ 30 := hg.rowSpan_lt
  have hbt31 : bt < 2 ^ 31 := by omega
  have hbdh31 : bdh < 2 ^ 31 := lt_of_le_of_lt (Nat.le_mul_of_pos_left bdh hg.gridH_pos) (by have := hg.dhidden_lt; omega)
  have hbde31 : bde < 2 ^ 31 := lt_of_le_of_lt (Nat.le_mul_of_pos_left bde hg.gridE_pos) (by have := hg.dexpert_lt; omega)
  have hbybde31 : b.by_ * bde < 2 ^ 31 := lt_trans (mul_lt_prod_of_lt hby hg.bde_pos) (by have := hg.dexpert_lt; omega)
  have hby1bde31 : (b.by_ + 1) * bde < 2 ^ 31 := by
    have hle : (b.by_ + 1) * bde ≤ gridE * bde := Nat.mul_le_mul_right bde hby
    have := hg.dexpert_lt; omega
  have hdexp31 : gridE * bde < 2 ^ 31 := by have := hg.dexpert_lt; omega
  have hgs31 : groupSum < 2 ^ 31 := by omega
  have hbx31 : b.bx < 2 ^ 31 := by
    have : b.bx ≤ b.bx * bt := Nat.le_mul_of_pos_right b.bx hg.bt_pos
    have : b.bx * bt < gridM * bt := mul_lt_prod_of_lt hbx hg.bt_pos
    omega
  have hby31 : b.by_ < 2 ^ 31 := lt_of_le_of_lt (Nat.le_mul_of_pos_right b.by_ hg.bde_pos) hbybde31
  have hmStartLe : rt.mStart bt bx + bt ≤ maxRow := by
    have h1 : rt.groupOffsets (rt.groupIdxForBx bx) ≤ groupSum := by
      have := hv.offsets_bound (rt.groupIdxForBx bx); omega
    have h2 : rt.localOffset bt bx ≤ b.bx * bt := Nat.sub_le _ _
    have h3 : b.bx * bt < gridM * bt := mul_lt_prod_of_lt hbx hg.bt_pos
    unfold RoutingTable.mStart
    omega
  have hmStartBt31 : rt.mStart bt bx + bt < 2 ^ 31 := by omega
  let grid : GridDim := ⟨gridM, gridE, 1⟩
  let cta : Cta := blockCta grid b
  let dimEnv := routedDimEnv (gridH * bdh) (gridE * bde) nExperts
  let extIn : Nat → Fin (gridH * bdh) → ℝ := extRowOf hIn
  -- Allocated CTA regions
  let rInSh : Expr.Region := ⟨fragAddr cta `input_shared 0, denseAxes [bt, bdh], d.toTileDType, false⟩
  let rWgSh : Expr.Region := ⟨sharedAddr cta `routed_expert_gate_shared 0, denseAxes [bde, bdh], d.toTileDType, false⟩
  let rWuSh : Expr.Region := ⟨sharedAddr cta `routed_expert_up_shared 0, denseAxes [bde, bdh], d.toTileDType, false⟩
  let rGate : Expr.Region := ⟨fragAddr cta `gate_logits_local 0, denseAxes [bt, bde], .fp32, false⟩
  let rUp : Expr.Region := ⟨fragAddr cta `up_logits_local 0, denseAxes [bt, bde], .fp32, false⟩
  -- Global parameter regions
  let rGIn : Expr.Region := ⟨addr `input 0, denseAxes [groupSum, gridH * bdh], d.toTileDType, false⟩
  let rGWg : Expr.Region := ⟨addr `routed_expert_gate 0, denseAxes [nExperts, gridE * bde, gridH * bdh], d.toTileDType, false⟩
  let rGWu : Expr.Region := ⟨addr `routed_expert_up 0, denseAxes [nExperts, gridE * bde, gridH * bdh], d.toTileDType, false⟩
  let rGGs : Expr.Region := ⟨addr `group_sizes 0, denseAxes [nExperts], .int, false⟩
  let rGGo : Expr.Region := ⟨addr `group_offsets 0, denseAxes [nExperts], .int, false⟩
  let rGGp : Expr.Region := ⟨addr `group_padded_offsets 0, denseAxes [nExperts], .int, false⟩
  let rGGi : Expr.Region := ⟨addr `group_idx_for_bx 0, denseAxes [gridM], .int, false⟩
  let rGUp : Expr.Region := ⟨addr `up_logits 0, denseAxes [groupSum, gridE * bde], d.toTileDType, false⟩
  -- Clear gate & up accumulators
  obtain ⟨σ1, hclr1, hclr1R, hclr1F⟩ := clearContract_frag_run cta rGate rfl σ
  obtain ⟨σ2, hclr2, hclr2R, hclr2F⟩ := clearContract_frag_run cta rUp rfl σ1
  let preNames : List (Name × Expr.Scalar) :=
    [ (`actual_rows, .integer (rt.actualRows bt bx : Int)),
      (`m_start, .integer (rt.mStart bt bx : Int)),
      (`cur_group_size, .integer (rt.groupSizes (rt.groupIdxForBx bx) : Int)),
      (`cur_group_idx, .integer ((rt.groupIdxForBx bx).val : Int)),
      (`m_start_padded, .integer ((b.bx * bt : Nat) : Int)),
      (`up_logits_local, .region rUp), (`gate_logits_local, .region rGate),
      (`routed_expert_up_shared, .region rWuSh), (`routed_expert_gate_shared, .region rWgSh),
      (`input_shared, .region rInSh),
      (`bx, .integer b.bx), (`by, .integer b.by_),
      (`input, .region rGIn), (`routed_expert_gate, .region rGWg), (`routed_expert_up, .region rGWu),
      (`group_sizes, .region rGGs), (`group_offsets, .region rGGo),
      (`group_padded_offsets, .region rGGp), (`group_idx_for_bx, .region rGGi),
      (`up_logits, .region rGUp),
      (`dhidden, .integer ((gridH * bdh : Nat) : Int)),
      (`dexpert, .integer ((gridE * bde : Nat) : Int)),
      (`n_routed_experts, .integer nExperts) ]
  let allocFixed : List Name :=
    [ `up_logits_local, `gate_logits_local, `routed_expert_up_shared, `routed_expert_gate_shared, `input_shared,
      `bx, `by, `input, `routed_expert_gate, `routed_expert_up,
      `group_sizes, `group_offsets, `group_padded_offsets, `group_idx_for_bx, `up_logits ]
  let allocShapes : List (Name × List Nat) :=
    [ (`up_logits_local, [bt, bde]), (`gate_logits_local, [bt, bde]),
      (`routed_expert_up_shared, [bde, bdh]), (`routed_expert_gate_shared, [bde, bdh]),
      (`input_shared, [bt, bdh]) ]
  -- K-loop invariant over `rem` remaining K-tiles starting at `k0`
  have hKLoop : ∀ (rem k0 : Nat) (hsum : k0 + rem = gridH) (mem : DistState),
      (∀ p : Addr, p.space = .global 0 → mem.cell p = σ.cell p) →
      (∀ i (hi : i < bt) j (hj : j < bde),
        mem.cell (fragAddr cta `gate_logits_local (i * bde + j)) =
          ⟨.fp32, some (∑ kt : Fin k0, ∑ kk : Fin bdh,
            extIn (rt.mStart bt bx + i)
              ⟨kt.val * bdh + kk.val, tile_lt_prod (lt_of_lt_of_le kt.isLt (by omega)) kk.isLt⟩ *
            wGate effExp ⟨b.by_ * bde + j, tile_lt_prod hby hj⟩
              ⟨kt.val * bdh + kk.val, tile_lt_prod (lt_of_lt_of_le kt.isLt (by omega)) kk.isLt⟩)⟩) →
      (∀ i (hi : i < bt) j (hj : j < bde),
        mem.cell (fragAddr cta `up_logits_local (i * bde + j)) =
          ⟨.fp32, some (∑ kt : Fin k0, ∑ kk : Fin bdh,
            extIn (rt.mStart bt bx + i)
              ⟨kt.val * bdh + kk.val, tile_lt_prod (lt_of_lt_of_le kt.isLt (by omega)) kk.isLt⟩ *
            wUp effExp ⟨b.by_ * bde + j, tile_lt_prod hby hj⟩
              ⟨kt.val * bdh + kk.val, tile_lt_prod (lt_of_lt_of_le kt.isLt (by omega)) kk.isLt⟩)⟩) →
      ∃ efK,
        execLoopRange `k
          (execStmts .triv cta dimEnv · (routedStage1KBody (routedStage1ExpertExpr wrongExpert) bt bdh bde))
          rem k0 ⟨{ memory := mem, names := preNames, fixed := allocFixed,
                    floats := some (Expr.Floats.real .triv) }, allocShapes⟩ = .ok efK ∧
        efK.frame.names = preNames ∧
        efK.frame.fixed = allocFixed ∧
        efK.frame.floats = some (Expr.Floats.real .triv) ∧
        efK.allocShapes = allocShapes ∧
        (∀ p : Addr, p.space = .global 0 → efK.frame.memory.cell p = σ.cell p) ∧
        (∀ i (hi : i < bt) j (hj : j < bde),
          efK.frame.memory.cell (fragAddr cta `gate_logits_local (i * bde + j)) =
            ⟨.fp32, some (gateLogit (extIn (rt.mStart bt bx + i)) (wGate effExp)
              ⟨b.by_ * bde + j, tile_lt_prod hby hj⟩)⟩) ∧
        (∀ i (hi : i < bt) j (hj : j < bde),
          efK.frame.memory.cell (fragAddr cta `up_logits_local (i * bde + j)) =
            ⟨.fp32, some (upLogit (extIn (rt.mStart bt bx + i)) (wUp effExp)
              ⟨b.by_ * bde + j, tile_lt_prod hby hj⟩)⟩) := by
    intro rem
    induction rem with
    | zero =>
      intro k0 hsum mem hglob hG hU
      have hk0 : k0 = gridH := by omega
      subst k0
      refine ⟨_, rfl, rfl, rfl, rfl, rfl, hglob, ?_, ?_⟩
      · intro i hi j hj
        rw [hG i hi j hj]; congr 2
        let f : Nat → ℝ := fun c =>
          if hc : c < gridH * bdh then
            extIn (rt.mStart bt bx + i) ⟨c, hc⟩ * wGate effExp ⟨b.by_ * bde + j, tile_lt_prod hby hj⟩ ⟨c, hc⟩
          else 0
        have h1 : (∑ kt : Fin gridH, ∑ kk : Fin bdh,
            extIn (rt.mStart bt bx + i) ⟨kt.val * bdh + kk.val, tile_lt_prod kt.isLt kk.isLt⟩ *
            wGate effExp ⟨b.by_ * bde + j, tile_lt_prod hby hj⟩ ⟨kt.val * bdh + kk.val, tile_lt_prod kt.isLt kk.isLt⟩) =
            ∑ kt : Fin gridH, ∑ kk : Fin bdh, f (kt.val * bdh + kk.val) :=
          Finset.sum_congr rfl fun kt _ => Finset.sum_congr rfl fun kk _ => by simp [f, tile_lt_prod kt.isLt kk.isLt]
        rw [h1, gemmDot_sum_tiles]
        unfold gateLogit
        exact Finset.sum_congr rfl fun x _ => by simp [f, x.isLt]
      · intro i hi j hj
        rw [hU i hi j hj]; congr 2
        let f : Nat → ℝ := fun c =>
          if hc : c < gridH * bdh then
            extIn (rt.mStart bt bx + i) ⟨c, hc⟩ * wUp effExp ⟨b.by_ * bde + j, tile_lt_prod hby hj⟩ ⟨c, hc⟩
          else 0
        have h1 : (∑ kt : Fin gridH, ∑ kk : Fin bdh,
            extIn (rt.mStart bt bx + i) ⟨kt.val * bdh + kk.val, tile_lt_prod kt.isLt kk.isLt⟩ *
            wUp effExp ⟨b.by_ * bde + j, tile_lt_prod hby hj⟩ ⟨kt.val * bdh + kk.val, tile_lt_prod kt.isLt kk.isLt⟩) =
            ∑ kt : Fin gridH, ∑ kk : Fin bdh, f (kt.val * bdh + kk.val) :=
          Finset.sum_congr rfl fun kt _ => Finset.sum_congr rfl fun kk _ => by simp [f, tile_lt_prod kt.isLt kk.isLt]
        rw [h1, gemmDot_sum_tiles]
        unfold upLogit
        exact Finset.sum_congr rfl fun x _ => by simp [f, x.isLt]
    | succ r ih =>
      intro k0 hsum mem hglob hG hU
      have hk0lt : k0 < gridH := by omega
      have hk0bdh31 : k0 * bdh < 2 ^ 31 := lt_trans (mul_lt_prod_of_lt hk0lt hg.bdh_pos) (by have := hg.dhidden_lt; omega)
      have hk01bdh31 : (k0 + 1) * bdh < 2 ^ 31 := by
        have hle : (k0 + 1) * bdh ≤ gridH * bdh := Nat.mul_le_mul_right bdh hk0lt
        have := hg.dhidden_lt; omega
      have hk031 : k0 < 2 ^ 31 := lt_of_le_of_lt (Nat.le_mul_of_pos_right k0 hg.bdh_pos) hk0bdh31
      have hk01_31 : k0 + 1 < 2 ^ 31 := lt_of_le_of_lt (Nat.le_mul_of_pos_right (k0 + 1) hg.bdh_pos) hk01bdh31
      let rSrcIn : Expr.Region :=
        ⟨addr `input (rt.mStart bt bx * (gridH * bdh) + k0 * bdh), [⟨bt, gridH * bdh⟩, ⟨bdh, 1⟩], d.toTileDType, false⟩
      let rSrcWg : Expr.Region :=
        ⟨addr `routed_expert_gate (effExp.val * (gridE * bde * (gridH * bdh)) + b.by_ * bde * (gridH * bdh) + k0 * bdh),
          [⟨bde, gridH * bdh⟩, ⟨bdh, 1⟩], d.toTileDType, false⟩
      let rSrcWu : Expr.Region :=
        ⟨addr `routed_expert_up (effExp.val * (gridE * bde * (gridH * bdh)) + b.by_ * bde * (gridH * bdh) + k0 * bdh),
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
      obtain ⟨m3, hm3, hm3R, hm3F⟩ := gemmContract_rs_transB_run cta rInSh rWgSh rGate
        rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl
        (regName_ne VeriTile.TileLang.DSL.atomicName_toString_ne) m2
      obtain ⟨m4, hm4, hm4R, hm4F⟩ := copyContract_rank2_run .triv cta rSrcWu rWuSh
        (by simp [rSrcWu, copySpace, addr, cta, blockCta])
        (by simp [rWuSh, copySpace, sharedAddr])
        (moeDType_copyDTypes_self d rSrcWu rWuSh rfl rfl rfl rfl)
        rfl (by simp [rWuSh, denseAxes]) le_rfl
        (Or.inl (by simp [rSrcWu, rWuSh, addr, sharedAddr]))
        (by simp [rSrcWu, isFragment, addr]) m3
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
      have hm2In : ∀ i (hi : i < bt) kk (hkk : kk < bdh),
          m2.cell (rInSh.addrAt [i, kk]) =
            cellOf d (extIn (rt.mStart bt bx + i) ⟨k0 * bdh + kk, tile_lt_prod hk0lt hkk⟩) := by
        intro i hi kk hkk
        rw [hm2F _ (fun hc => by have := (mem_cells_space hc).1; simp [rInSh, rWgSh, dense2_addrAt, fragAddr, sharedAddr] at this),
            hm1R i hi kk hkk]
        have hidx : rSrcIn.addrAt [i, kk] =
            addr `input ((rt.mStart bt bx + i) * (gridH * bdh) + (k0 * bdh + kk)) := by
          simp only [rSrcIn, rank2_addrAt_eq, addr]; congr 1; ring
        rw [hidx, hglob _ rfl, extRowOf_cell hIn (by dsimp only [gridM, maxRow] at hmStartLe; omega) ⟨k0 * bdh + kk, tile_lt_prod hk0lt hkk⟩]
        exact copyCell_triv_fragment cta d _
      have hm2Wg : ∀ j (hj : j < bde) kk (hkk : kk < bdh),
          m2.cell (rWgSh.addrAt [j, kk]) =
            cellOf d (wGate effExp ⟨b.by_ * bde + j, tile_lt_prod hby hj⟩ ⟨k0 * bdh + kk, tile_lt_prod hk0lt hkk⟩) := by
        intro j hj kk hkk
        rw [hm2R j hj kk hkk]
        have hidx : rSrcWg.addrAt [j, kk] =
            addr `routed_expert_gate
              (effExp.val * (gridE * bde * (gridH * bdh)) + (b.by_ * bde + j) * (gridH * bdh) + (k0 * bdh + kk)) := by
          simp only [rSrcWg, rank2_addrAt_eq, addr]; congr 1; ring
        rw [hidx,
            hm1F _ (fun hc => by have := (mem_cells_space hc).1; simp [rInSh, addr, fragAddr] at this),
            hglob _ rfl,
            hWg effExp ⟨b.by_ * bde + j, tile_lt_prod hby hj⟩ ⟨k0 * bdh + kk, tile_lt_prod hk0lt hkk⟩]
        exact copyCell_triv_shared cta d _
      have hm4In : ∀ i (hi : i < bt) kk (hkk : kk < bdh),
          m4.cell (rInSh.addrAt [i, kk]) =
            cellOf d (extIn (rt.mStart bt bx + i) ⟨k0 * bdh + kk, tile_lt_prod hk0lt hkk⟩) := by
        intro i hi kk hkk
        rw [hm4F _ (fun hc => by have := (mem_cells_space hc).1; simp [rInSh, rWuSh, dense2_addrAt, fragAddr, sharedAddr] at this),
            hm3F _ (fun hc => by
              have hreg := (mem_cells_space hc).2
              simp only [rInSh, rGate, dense2_addrAt, fragAddr] at hreg
              exact absurd (congrArg VeriTile.Triton.Region.name hreg) VeriTile.TileLang.DSL.atomicName_toString_ne),
            hm2In i hi kk hkk]
      have hm4Wu : ∀ j (hj : j < bde) kk (hkk : kk < bdh),
          m4.cell (rWuSh.addrAt [j, kk]) =
            cellOf d (wUp effExp ⟨b.by_ * bde + j, tile_lt_prod hby hj⟩ ⟨k0 * bdh + kk, tile_lt_prod hk0lt hkk⟩) := by
        intro j hj kk hkk
        rw [hm4R j hj kk hkk]
        have hidx : rSrcWu.addrAt [j, kk] =
            addr `routed_expert_up
              (effExp.val * (gridE * bde * (gridH * bdh)) + (b.by_ * bde + j) * (gridH * bdh) + (k0 * bdh + kk)) := by
          simp only [rSrcWu, rank2_addrAt_eq, addr]; congr 1; ring
        rw [hidx,
            hm3F _ (fun hc => by have := (mem_cells_space hc).1; simp [rGate, addr, fragAddr] at this),
            hm2F _ (fun hc => by have := (mem_cells_space hc).1; simp [rWgSh, addr, sharedAddr] at this),
            hm1F _ (fun hc => by have := (mem_cells_space hc).1; simp [rInSh, addr, fragAddr] at this),
            hglob _ rfl,
            hWu effExp ⟨b.by_ * bde + j, tile_lt_prod hby hj⟩ ⟨k0 * bdh + kk, tile_lt_prod hk0lt hkk⟩]
        exact copyCell_triv_shared cta d _
      have hm5G : ∀ i (hi : i < bt) j (hj : j < bde),
          m5.cell (fragAddr cta `gate_logits_local (i * bde + j)) =
            ⟨.fp32, some (∑ kt : Fin (k0 + 1), ∑ kk : Fin bdh,
              extIn (rt.mStart bt bx + i)
                ⟨kt.val * bdh + kk.val, tile_lt_prod (lt_of_lt_of_le kt.isLt (by omega)) kk.isLt⟩ *
              wGate effExp ⟨b.by_ * bde + j, tile_lt_prod hby hj⟩
                ⟨kt.val * bdh + kk.val, tile_lt_prod (lt_of_lt_of_le kt.isLt (by omega)) kk.isLt⟩)⟩ := by
        intro i hi j hj
        rw [hm5F _ (fun hc => by
              have hreg := (mem_cells_space hc).2
              simp only [rUp, fragAddr] at hreg
              exact absurd (congrArg VeriTile.Triton.Region.name hreg) VeriTile.TileLang.DSL.atomicName_toString_ne),
            hm4F _ (fun hc => by have := (mem_cells_space hc).1; simp [rWuSh, fragAddr, sharedAddr] at this)]
        have haddrG : rGate.addrAt [i, j] = fragAddr cta `gate_logits_local (i * bde + j) := by
          simp [rGate, dense2_addrAt, fragAddr]
        rw [← haddrG, hm3R i hi j hj]
        have hm2G : m2.cell (rGate.addrAt [i, j]) = mem.cell (fragAddr cta `gate_logits_local (i * bde + j)) := by
          rw [haddrG,
              hm2F _ (fun hc => by have := (mem_cells_space hc).1; simp [rWgSh, fragAddr, sharedAddr] at this),
              hm1F _ (fun hc => by
                have hreg := (mem_cells_space hc).2
                simp only [rInSh, fragAddr] at hreg
                exact absurd (congrArg VeriTile.Triton.Region.name hreg) VeriTile.TileLang.DSL.atomicName_toString_ne)]
        have hmap : ((List.range bdh).map fun kk =>
            wmul (realValue (m2.cell (rInSh.addrAt [i, kk])))
              (realValue (m2.cell (rWgSh.addrAt [j, kk])))) =
            ((List.range bdh).map fun kk =>
              ((if hkk : kk < bdh then
                  extIn (rt.mStart bt bx + i) ⟨k0 * bdh + kk, tile_lt_prod hk0lt hkk⟩ *
                  wGate effExp ⟨b.by_ * bde + j, tile_lt_prod hby hj⟩ ⟨k0 * bdh + kk, tile_lt_prod hk0lt hkk⟩
                else 0 : ℝ) : WithBot ℝ)) := by
          refine List.map_congr_left fun kk hkk => ?_
          have hlt := List.mem_range.1 hkk
          rw [hm2In i hi kk hlt, hm2Wg j hj kk hlt, cellOf_realValue, cellOf_realValue]
          simp only [wmul, Option.map₂, hlt, ↓reduceDIte]
          rfl
        rw [hm2G, hG i hi j hj, hmap, list_range_map_some_sum]
        simp only [realValue, accumCell, Fin.sum_univ_castSucc, Fin.val_castSucc, Fin.val_last]
        rw [show ((∑ k : Fin bdh, if hkk : k.val < bdh then
            extIn (rt.mStart bt bx + i) ⟨k0 * bdh + k.val, tile_lt_prod hk0lt hkk⟩ *
            wGate effExp ⟨b.by_ * bde + j, tile_lt_prod hby hj⟩ ⟨k0 * bdh + k.val, tile_lt_prod hk0lt hkk⟩
          else 0 : ℝ) : WithBot ℝ) =
          some (∑ kk : Fin bdh,
            extIn (rt.mStart bt bx + i) ⟨k0 * bdh + kk.val, tile_lt_prod hk0lt kk.isLt⟩ *
            wGate effExp ⟨b.by_ * bde + j, tile_lt_prod hby hj⟩ ⟨k0 * bdh + kk.val, tile_lt_prod hk0lt kk.isLt⟩) from
          congrArg some (Finset.sum_congr rfl fun kk _ => by simp [kk.isLt])]
        rfl
      have hm5U : ∀ i (hi : i < bt) j (hj : j < bde),
          m5.cell (fragAddr cta `up_logits_local (i * bde + j)) =
            ⟨.fp32, some (∑ kt : Fin (k0 + 1), ∑ kk : Fin bdh,
              extIn (rt.mStart bt bx + i)
                ⟨kt.val * bdh + kk.val, tile_lt_prod (lt_of_lt_of_le kt.isLt (by omega)) kk.isLt⟩ *
              wUp effExp ⟨b.by_ * bde + j, tile_lt_prod hby hj⟩
                ⟨kt.val * bdh + kk.val, tile_lt_prod (lt_of_lt_of_le kt.isLt (by omega)) kk.isLt⟩)⟩ := by
        intro i hi j hj
        have haddrU : rUp.addrAt [i, j] = fragAddr cta `up_logits_local (i * bde + j) := by
          simp [rUp, dense2_addrAt, fragAddr]
        rw [← haddrU, hm5R i hi j hj]
        have hm4U : m4.cell (rUp.addrAt [i, j]) = mem.cell (fragAddr cta `up_logits_local (i * bde + j)) := by
          rw [haddrU,
              hm4F _ (fun hc => by have := (mem_cells_space hc).1; simp [rWuSh, fragAddr, sharedAddr] at this),
              hm3F _ (fun hc => by
                have hreg := (mem_cells_space hc).2
                simp only [rGate, fragAddr] at hreg
                exact absurd (congrArg VeriTile.Triton.Region.name hreg) VeriTile.TileLang.DSL.atomicName_toString_ne),
              hm2F _ (fun hc => by have := (mem_cells_space hc).1; simp [rWgSh, fragAddr, sharedAddr] at this),
              hm1F _ (fun hc => by
                have hreg := (mem_cells_space hc).2
                simp only [rInSh, fragAddr] at hreg
                exact absurd (congrArg VeriTile.Triton.Region.name hreg) VeriTile.TileLang.DSL.atomicName_toString_ne)]
        have hmap : ((List.range bdh).map fun kk =>
            wmul (realValue (m4.cell (rInSh.addrAt [i, kk])))
              (realValue (m4.cell (rWuSh.addrAt [j, kk])))) =
            ((List.range bdh).map fun kk =>
              ((if hkk : kk < bdh then
                  extIn (rt.mStart bt bx + i) ⟨k0 * bdh + kk, tile_lt_prod hk0lt hkk⟩ *
                  wUp effExp ⟨b.by_ * bde + j, tile_lt_prod hby hj⟩ ⟨k0 * bdh + kk, tile_lt_prod hk0lt hkk⟩
                else 0 : ℝ) : WithBot ℝ)) := by
          refine List.map_congr_left fun kk hkk => ?_
          have hlt := List.mem_range.1 hkk
          rw [hm4In i hi kk hlt, hm4Wu j hj kk hlt, cellOf_realValue, cellOf_realValue]
          simp only [wmul, Option.map₂, hlt, ↓reduceDIte]
          rfl
        rw [hm4U, hU i hi j hj, hmap, list_range_map_some_sum]
        simp only [realValue, accumCell, Fin.sum_univ_castSucc, Fin.val_castSucc, Fin.val_last]
        rw [show ((∑ k : Fin bdh, if hkk : k.val < bdh then
            extIn (rt.mStart bt bx + i) ⟨k0 * bdh + k.val, tile_lt_prod hk0lt hkk⟩ *
            wUp effExp ⟨b.by_ * bde + j, tile_lt_prod hby hj⟩ ⟨k0 * bdh + k.val, tile_lt_prod hk0lt hkk⟩
          else 0 : ℝ) : WithBot ℝ) =
          some (∑ kk : Fin bdh,
            extIn (rt.mStart bt bx + i) ⟨k0 * bdh + kk.val, tile_lt_prod hk0lt kk.isLt⟩ *
            wUp effExp ⟨b.by_ * bde + j, tile_lt_prod hby hj⟩ ⟨k0 * bdh + kk.val, tile_lt_prod hk0lt kk.isLt⟩) from
          congrArg some (Finset.sum_congr rfl fun kk _ => by simp [kk.isLt])]
        rfl
      -- Step all 5 AST statements in `routedStage1KBody`
      let f0 : Expr.Frame := ⟨mem, (`k, .integer k0) :: preNames, allocFixed, some (Expr.Floats.real .triv)⟩
      have hby1_31 : b.by_ + 1 < 2 ^ 31 :=
        lt_of_le_of_lt (Nat.le_mul_of_pos_right (b.by_ + 1) hg.bde_pos) hby1bde31
      have heMs : Expr.eval f0 (.ident `m_start) = .ok (.integer (rt.mStart bt bx)) :=
        eval_ident f0 rfl
      have heMsBt : Expr.eval f0 (.binary .add (.ident `m_start) (.integer bt)) =
          .ok (.integer ((rt.mStart bt bx + bt : Nat) : Int)) := by
        simpa [Int.natCast_add] using
          eval_add_int f0 heMs (eval_integer f0 hbt31) (by omega) (by omega)
      have heKBdh : ∀ m : DistState, Expr.eval { f0 with memory := m } (.binary .mul (.ident `k) (.integer bdh)) =
          .ok (.integer ((k0 * bdh : Nat) : Int)) := fun m => by
        simpa [Int.natCast_mul] using
          eval_mul_nat { f0 with memory := m } (eval_ident _ rfl) (eval_integer _ hbdh31) hk0bdh31
      have heK1 : ∀ m : DistState, Expr.eval { f0 with memory := m } (.binary .add (.ident `k) (.integer 1)) =
          .ok (.integer ((k0 + 1 : Nat) : Int)) := fun m => by
        simpa [Int.natCast_add] using
          eval_add_int { f0 with memory := m } (eval_ident _ rfl) (eval_integer _ (n := 1) (by omega)) (by omega) (by omega)
      have heK1Bdh : ∀ m : DistState, Expr.eval { f0 with memory := m } (.binary .mul (.binary .add (.ident `k) (.integer 1)) (.integer bdh)) =
          .ok (.integer (((k0 + 1) * bdh : Nat) : Int)) := fun m => by
        simpa [Int.natCast_mul] using eval_mul_nat { f0 with memory := m } (heK1 m) (eval_integer _ hbdh31) hk01bdh31
      have heByBde : ∀ m : DistState, Expr.eval { f0 with memory := m } (.binary .mul (.ident `by) (.integer bde)) =
          .ok (.integer ((b.by_ * bde : Nat) : Int)) := fun m => by
        simpa [Int.natCast_mul] using
          eval_mul_nat { f0 with memory := m } (eval_ident _ rfl) (eval_integer _ hbde31) hbybde31
      have heBy1 : ∀ m : DistState, Expr.eval { f0 with memory := m } (.binary .add (.ident `by) (.integer 1)) =
          .ok (.integer ((b.by_ + 1 : Nat) : Int)) := fun m => by
        simpa [Int.natCast_add] using
          eval_add_int { f0 with memory := m } (eval_ident _ rfl) (eval_integer _ (n := 1) (by omega)) (by omega) (by omega)
      have heBy1Bde : ∀ m : DistState, Expr.eval { f0 with memory := m } (.binary .mul (.binary .add (.ident `by) (.integer 1)) (.integer bde)) =
          .ok (.integer (((b.by_ + 1) * bde : Nat) : Int)) := fun m => by
        simpa [Int.natCast_mul] using eval_mul_nat { f0 with memory := m } (heBy1 m) (eval_integer _ hbde31) hby1bde31
      have heExp : ∀ m : DistState,
          Expr.eval { f0 with memory := m } (routedStage1ExpertExpr wrongExpert) = .ok (.integer effExp.val) := by
        intro m
        cases wrongExpert
        · exact eval_ident _ rfl
        · exact eval_integer _ (n := 0) (by omega)
      have hbody : execStmts .triv cta dimEnv ⟨f0, allocShapes⟩
          (routedStage1KBody (routedStage1ExpertExpr wrongExpert) bt bdh bde) =
          .ok ⟨{ f0 with memory := m5 }, allocShapes⟩ := by
        simp only [routedStage1KBody, execStmts, execStmt, bind, Except.bind]
        rw [execInvoke_copy_slice2d_load .triv cta _ `input `input_shared _ _ _ _
              (rt.mStart bt bx) (rt.mStart bt bx + bt) (k0 * bdh) ((k0 + 1) * bdh)
              bt bdh groupSum (gridH * bdh) rGIn rInSh m1
              rfl rfl rfl heMs heMsBt (heKBdh mem) (heK1Bdh mem)
              (Nat.le_add_right _ _) (Nat.mul_le_mul_right bdh (Nat.le_succ k0))
              (Nat.add_sub_cancel_left _ _) (by rw [Nat.add_mul, Nat.one_mul, Nat.add_sub_cancel_left])
              (by simpa [rGIn, rSrcIn, addr] using hm1)]
        dsimp only
        rw [execInvoke_copy_slice3d_load .triv cta _ `routed_expert_gate `routed_expert_gate_shared _ _ _ _ _
              effExp.val (b.by_ * bde) ((b.by_ + 1) * bde) (k0 * bdh) ((k0 + 1) * bdh)
              bde bdh nExperts (gridE * bde) (gridH * bdh) rGWg rWgSh m2
              rfl rfl rfl (heExp m1) effExp.isLt (heByBde m1) (heBy1Bde m1) (heKBdh m1) (heK1Bdh m1)
              (Nat.mul_le_mul_right bde (Nat.le_succ b.by_)) (Nat.mul_le_mul_right bdh (Nat.le_succ k0))
              (by rw [Nat.add_mul, Nat.one_mul, Nat.add_sub_cancel_left])
              (by rw [Nat.add_mul, Nat.one_mul, Nat.add_sub_cancel_left])
              (by simpa [rGWg, rSrcWg, addr] using hm2)]
        dsimp only
        rw [execInvoke_gemm_transB_ok .triv cta _ `input_shared `routed_expert_gate_shared `gate_logits_local
              rInSh rWgSh rGate [bt, bdh] [bde, bdh] [bt, bde] m3 rfl rfl rfl rfl rfl rfl hm3]
        dsimp only
        rw [execInvoke_copy_slice3d_load .triv cta _ `routed_expert_up `routed_expert_up_shared _ _ _ _ _
              effExp.val (b.by_ * bde) ((b.by_ + 1) * bde) (k0 * bdh) ((k0 + 1) * bdh)
              bde bdh nExperts (gridE * bde) (gridH * bdh) rGWu rWuSh m4
              rfl rfl rfl (heExp m3) effExp.isLt (heByBde m3) (heBy1Bde m3) (heKBdh m3) (heK1Bdh m3)
              (Nat.mul_le_mul_right bde (Nat.le_succ b.by_)) (Nat.mul_le_mul_right bdh (Nat.le_succ k0))
              (by rw [Nat.add_mul, Nat.one_mul, Nat.add_sub_cancel_left])
              (by rw [Nat.add_mul, Nat.one_mul, Nat.add_sub_cancel_left])
              (by simpa [rGWu, rSrcWu, addr] using hm4)]
        dsimp only
        rw [execInvoke_gemm_transB_ok .triv cta _ `input_shared `routed_expert_up_shared `up_logits_local
              rInSh rWuSh rUp [bt, bdh] [bde, bdh] [bt, bde] m5 rfl rfl rfl rfl rfl rfl hm5]
      obtain ⟨efFinal, hfinal, hnF, hfxF, hflF, halF, hglobF, hGF, hUF⟩ :=
        ih (k0 + 1) (by omega) m5 hglob5 hm5G hm5U
      refine ⟨efFinal, ?_, hnF, hfxF, hflF, halF, hglobF, hGF, hUF⟩
      simp only [execLoopRange, hk031, ↓reduceIte, bind, Except.bind]
      change (do let efAfter ← execStmts .triv cta dimEnv ⟨f0, allocShapes⟩
                   (routedStage1KBody (routedStage1ExpertExpr wrongExpert) bt bdh bde)
                 let efRestored : ExecFrame := ⟨{ efAfter.frame with names := preNames, fixed := allocFixed }, allocShapes⟩
                 execLoopRange `k
                   (execStmts .triv cta dimEnv · (routedStage1KBody (routedStage1ExpertExpr wrongExpert) bt bdh bde))
                   r (k0 + 1) efRestored) = .ok efFinal
      rw [hbody]; exact hfinal
  -- Instantiate K-loop from `σ2`
  have hglob2 : ∀ p : Addr, p.space = .global 0 → σ2.cell p = σ.cell p := by
    intro p hp
    rw [hclr2F p (fun hc => by have := (mem_cells_space hc).1; rw [hp] at this; cases this),
        hclr1F p (fun hc => by have := (mem_cells_space hc).1; rw [hp] at this; cases this)]
  have hG0 : ∀ i (hi : i < bt) j (hj : j < bde),
      σ2.cell (fragAddr cta `gate_logits_local (i * bde + j)) =
        ⟨.fp32, some (∑ kt : Fin 0, ∑ kk : Fin bdh,
          extIn (rt.mStart bt bx + i) ⟨kt.val * bdh + kk.val, tile_lt_prod (lt_of_lt_of_le kt.isLt (Nat.zero_le _)) kk.isLt⟩ *
          wGate effExp ⟨b.by_ * bde + j, tile_lt_prod hby hj⟩ ⟨kt.val * bdh + kk.val, tile_lt_prod (lt_of_lt_of_le kt.isLt (Nat.zero_le _)) kk.isLt⟩)⟩ := by
    intro i hi j hj
    rw [hclr2F _ (fun hc => by
          have hreg := (mem_cells_space hc).2
          simp only [rUp, fragAddr] at hreg
          exact absurd (congrArg VeriTile.Triton.Region.name hreg) VeriTile.TileLang.DSL.atomicName_toString_ne)]
    have hmem : fragAddr cta `gate_logits_local (i * bde + j) ∈ rGate.cells := by
      have hax : rGate.axes = [⟨bt, bde⟩, ⟨bde, 1⟩] := by simp [rGate, denseAxes]
      have := mem_cells_rank2 hax hi hj
      simpa [rGate, dense2_addrAt, fragAddr] using this
    simpa [rGate, BlockState.defaultCarrier, MemCell.of] using hclr1R _ hmem
  have hU0 : ∀ i (hi : i < bt) j (hj : j < bde),
      σ2.cell (fragAddr cta `up_logits_local (i * bde + j)) =
        ⟨.fp32, some (∑ kt : Fin 0, ∑ kk : Fin bdh,
          extIn (rt.mStart bt bx + i) ⟨kt.val * bdh + kk.val, tile_lt_prod (lt_of_lt_of_le kt.isLt (Nat.zero_le _)) kk.isLt⟩ *
          wUp effExp ⟨b.by_ * bde + j, tile_lt_prod hby hj⟩ ⟨kt.val * bdh + kk.val, tile_lt_prod (lt_of_lt_of_le kt.isLt (Nat.zero_le _)) kk.isLt⟩)⟩ := by
    intro i hi j hj
    have hmem : fragAddr cta `up_logits_local (i * bde + j) ∈ rUp.cells := by
      have hax : rUp.axes = [⟨bt, bde⟩, ⟨bde, 1⟩] := by simp [rUp, denseAxes]
      have := mem_cells_rank2 hax hi hj
      simpa [rUp, dense2_addrAt, fragAddr] using this
    simpa [rUp, BlockState.defaultCarrier, MemCell.of] using hclr2R _ hmem
  obtain ⟨efK, hefK, hnamesK, _, hflK, _, hglobK, hGK, hUK⟩ :=
    hKLoop gridH 0 (Nat.zero_add gridH) σ2 hglob2 hG0 hU0
  -- Execute SiLU + Mul `T.Parallel`
  let gVal : Nat → Nat → ℝ := fun i j =>
    if hj : j < bde then gateLogit (extIn (rt.mStart bt bx + i)) (wGate effExp) ⟨b.by_ * bde + j, tile_lt_prod hby hj⟩ else 0
  let uVal : Nat → Nat → ℝ := fun i j =>
    if hj : j < bde then upLogit (extIn (rt.mStart bt bx + i)) (wUp effExp) ⟨b.by_ * bde + j, tile_lt_prod hby hj⟩ else 0
  obtain ⟨efP, hefP, hnamesP, _, hflP, _, hupP, hframeP⟩ :=
    execParallel2D_siluMul_list cta dimEnv bt bde hbt31 hbde31 gVal uVal efK
      hflK (by rw [hnamesK]; rfl) (by rw [hnamesK]; rfl)
      (indices [bt, bde]) (indices_nodup [bt, bde])
      (fun x hx => by
        rw [mem_indices] at hx
        rcases x with _ | ⟨i, _ | ⟨j, _ | _⟩⟩ <;> simp [inBounds] at hx
        exact ⟨i, j, rfl, hx.1, hx.2⟩)
      (fun i j hm => by
        rw [mem_indices] at hm; simp [inBounds] at hm
        exact ⟨by simpa [gVal, hm.2] using hGK i hm.1 j hm.2,
               by simpa [uVal, hm.2] using hUK i hm.1 j hm.2⟩)
  have hglobP : ∀ p : Addr, p.space = .global 0 → efP.frame.memory.cell p = σ.cell p := by
    intro p hp
    rw [hframeP p (fun _ _ _ => ⟨(fun h => by rw [h] at hp; cases hp), (fun h => by rw [h] at hp; cases hp)⟩), hglobK p hp]
  -- Execute row-guarded store `T.Parallel`
  let storeVals : Nat → Nat → ℝ := fun i j => uVal i j * siluExp2 (gVal i j)
  obtain ⟨efS, hefS, _, hwS, hfS⟩ :=
    execParallel2D_routedStage1Store_list cta dimEnv groupSum gridE bt bde b.by_
      (rt.mStart bt bx) (rt.actualRows bt bx) d hby hbt31 hbde31 hbybde31 hdexp31
      (fun i hi => (hv.row_in_expert_slice bx hi).2.2) hgs31
      storeVals (indices [bt, bde]) efP (hflP.trans hflK)
      (by rw [hnamesP, hnamesK]; rfl) (by rw [hnamesP, hnamesK]; rfl)
      (by rw [hnamesP, hnamesK]; rfl) (by rw [hnamesP, hnamesK]; rfl)
      (by rw [hnamesP, hnamesK]; rfl)
      (indices_nodup [bt, bde])
      (fun x hx => by
        rw [mem_indices] at hx
        rcases x with _ | ⟨i, _ | ⟨j, _ | _⟩⟩ <;> simp [inBounds] at hx
        exact ⟨i, j, rfl, hx.1, hx.2⟩)
      (fun i j hm => hupP i j hm)
  -- Assemble full `execProgramCta`
  refine ⟨efS.frame.memory, ?_, ?_, ?_⟩
  · unfold execProgramCta
    have hacc : (routedStage1Prog wrongExpert).accepted = true := by
      cases wrongExpert
      · exact moeForwardRoutedStage1Program_accepted
      · exact moeForwardRoutedStage1WrongExpertProgram_accepted
    rw [hacc]; dsimp only
    obtain ⟨bp, outer, prelude, prim, ret, hbind, hdef, hparams, hbodyEq⟩ :=
      routedStage1_bind_prim wrongExpert d groupSum nExperts bt bdh bde th ns
    rw [hbind]
    have hceilH : moeCeilDiv (gridH * bdh) bdh = gridH := moeCeilDiv_mul_right hg.bdh_pos
    have hceilE : moeCeilDiv (gridE * bde) bde = gridE := moeCeilDiv_mul_right hg.bde_pos
    have hdtVal : evalTileDType d.toValue = .ok (d.toTileDType, false) := by cases d <;> rfl
    have hfp32Val : evalTileDType (.ident `T.float32) = .ok (.fp32, false) := rfl
    have hint32Val : evalTileDType (.ident `T.int32) = .ok (.int, false) := rfl
    have hlkDH : List.lookup `dhidden dimEnv = some (gridH * bdh) := rfl
    have hlkDE : List.lookup `dexpert dimEnv = some (gridE * bde) := rfl
    have hlkNE : List.lookup `n_routed_experts dimEnv = some nExperts := rfl
    have hmEval : evalNatVal dimEnv (mExpr groupSum nExperts bt) = .ok gridM := by
      simp [mExpr, evalNatVal, hg.bt_pos, gridM, routedGridM, bind, Except.bind, pure, Except.pure]
    have hbuildParams : buildGlobalParams dimEnv
        [ Parameter.tensor `input (.tuple [.integer groupSum, .ident `dhidden]) d.toValue,
          Parameter.tensor `routed_expert_gate (.tuple [.ident `n_routed_experts, .ident `dexpert, .ident `dhidden]) d.toValue,
          Parameter.tensor `routed_expert_up (.tuple [.ident `n_routed_experts, .ident `dexpert, .ident `dhidden]) d.toValue,
          Parameter.tensor `group_sizes (.ident `n_routed_experts) (.ident `T.int32),
          Parameter.tensor `group_offsets (.ident `n_routed_experts) (.ident `T.int32),
          Parameter.tensor `group_padded_offsets (.ident `n_routed_experts) (.ident `T.int32),
          Parameter.tensor `group_idx_for_bx (.tuple [mExpr groupSum nExperts bt]) (.ident `T.int32),
          Parameter.tensor `up_logits (.tuple [.integer groupSum, .ident `dexpert]) d.toValue ] =
        .ok [ (`input, .region rGIn), (`routed_expert_gate, .region rGWg), (`routed_expert_up, .region rGWu),
              (`group_sizes, .region rGGs), (`group_offsets, .region rGGo),
              (`group_padded_offsets, .region rGGp), (`group_idx_for_bx, .region rGGi),
              (`up_logits, .region rGUp) ] := by
      simp [buildGlobalParams, evalShape, evalNatVal, hmEval, hlkDH, hlkDE, hlkNE, hdtVal, hint32Val,
        rGIn, rGWg, rGWu, rGGs, rGGo, rGGp, rGGi, rGUp, bind, Except.bind, pure, Except.pure]
    have hdimMap : List.mapM (fun x : Name × Nat =>
        if x.2 < 2 ^ 31 then Except.ok (x.1, Expr.Scalar.integer ↑x.2)
        else Except.error (toString "dimension " ++ toString x.1 ++ toString " exceeds signed int32"))
        dimEnv =
        (Except.ok [ (`dhidden, .integer ((gridH * bdh : Nat) : Int)),
                     (`dexpert, .integer ((gridE * bde : Nat) : Int)),
                     (`n_routed_experts, .integer nExperts) ] : Except String (List (Name × Expr.Scalar))) := by
      have h1 : gridH * bdh < 2 ^ 31 := by have := hg.dhidden_lt; omega
      have h2 : gridE * bde < 2 ^ 31 := by have := hg.dexpert_lt; omega
      have h3 : nExperts < 2 ^ 31 := by have := hg.nExperts_lt; omega
      simp only [dimEnv, routedDimEnv, List.mapM_cons, List.mapM_nil,
        h1, h2, h3, ↓reduceIte, bind, Except.bind, pure, Except.pure]
    have hpreExec := routedPrelude_exec cta dimEnv nExperts groupSum bt gridM rt hv bx
      hg.nExperts_lt hspan
      ⟨{ memory := σ,
         names := (`up_logits_local, .region rUp) :: (`gate_logits_local, .region rGate) ::
           (`routed_expert_up_shared, .region rWuSh) :: (`routed_expert_gate_shared, .region rWgSh) ::
           (`input_shared, .region rInSh) :: (`bx, .integer b.bx) :: (`by, .integer b.by_) ::
           (`input, .region rGIn) :: (`routed_expert_gate, .region rGWg) :: (`routed_expert_up, .region rGWu) ::
           (`group_sizes, .region rGGs) :: (`group_offsets, .region rGGo) ::
           (`group_padded_offsets, .region rGGp) :: (`group_idx_for_bx, .region rGGi) ::
           (`up_logits, .region rGUp) ::
           [ (`dhidden, .integer ((gridH * bdh : Nat) : Int)),
             (`dexpert, .integer ((gridE * bde : Nat) : Int)),
             (`n_routed_experts, .integer nExperts) ],
         fixed := allocFixed,
         floats := some (Expr.Floats.real .triv) }, allocShapes⟩
      hRT rfl rfl rfl rfl rfl (by simp [allocFixed]) (by simp [allocFixed]) (by simp [allocFixed])
      (by simp [allocFixed]) (by simp [allocFixed])
      rfl rfl rfl rfl rfl
    dsimp only [dimEnv, gridM] at hmEval hlkDH hlkDE hlkNE hbuildParams hdimMap hbx
    simp only [hdef, hbodyEq, hparams, routedStage1BoundBody,
      posArgs, List.filterMap, evalNatVal, hmEval, hlkDE,
      hg.bde_pos, hceilE, hbx, hby, hbz, hbx31, hby31,
      hbuildParams, hdimMap,
      decide_true, Bool.and_self, ↓reduceIte, beq_self_eq_true,
      bind, Except.bind, pure, Except.pure, List.cons_append, List.nil_append, List.map]
    simp only [execStmts, execStmt, bind, Except.bind]
    rw [execAlloc_2d _ _ _ `input_shared false bt bdh d.toValue d.toTileDType false hdtVal]; dsimp only
    rw [execAlloc_2d _ _ _ `routed_expert_gate_shared true bde bdh d.toValue d.toTileDType false hdtVal]; dsimp only
    rw [execAlloc_2d _ _ _ `routed_expert_up_shared true bde bdh d.toValue d.toTileDType false hdtVal]; dsimp only
    rw [execAlloc_2d _ _ _ `gate_logits_local false bt bde (.ident `T.float32) .fp32 false hfp32Val]; dsimp only
    rw [execAlloc_2d _ _ _ `up_logits_local false bt bde (.ident `T.float32) .fp32 false hfp32Val]; dsimp only
    rw [execInvoke_swizzle10]; dsimp only
    simp only [Bool.false_eq_true, ↓reduceIte]
    have hsplit : ∀ (ef0 : ExecFrame) (s1 s2 : List Statement),
        execStmts .triv cta dimEnv ef0 (s1 ++ s2) =
          (execStmts .triv cta dimEnv ef0 s1 >>= fun ef1 => execStmts .triv cta dimEnv ef1 s2) := by
      intro ef0 s1 s2
      induction s1 generalizing ef0 with
      | nil => simp [execStmts, bind, Except.bind]
      | cons a as ih =>
        simp only [List.cons_append, execStmts, bind, Except.bind]
        cases execStmt .triv cta dimEnv ef0 a <;> simp [ih, bind, Except.bind]
    change (do
      let ef1 ← execStmts .triv cta dimEnv
        ⟨{ memory := σ,
           names := (`up_logits_local, .region rUp) :: (`gate_logits_local, .region rGate) ::
             (`routed_expert_up_shared, .region rWuSh) :: (`routed_expert_gate_shared, .region rWgSh) ::
             (`input_shared, .region rInSh) :: (`bx, .integer b.bx) :: (`by, .integer b.by_) ::
             (`input, .region rGIn) :: (`routed_expert_gate, .region rGWg) :: (`routed_expert_up, .region rGWu) ::
             (`group_sizes, .region rGGs) :: (`group_offsets, .region rGGo) ::
             (`group_padded_offsets, .region rGGp) :: (`group_idx_for_bx, .region rGGi) ::
             (`up_logits, .region rGUp) ::
             [ (`dhidden, .integer ((gridH * bdh : Nat) : Int)),
               (`dexpert, .integer ((gridE * bde : Nat) : Int)),
               (`n_routed_experts, .integer nExperts) ],
           fixed := allocFixed,
           floats := some (Expr.Floats.real .triv) }, allocShapes⟩
        (routedPrelude bt ++
          ([ .invoke `T.clear [.pos (.ident `gate_logits_local)],
             .invoke `T.clear [.pos (.ident `up_logits_local)],
             .loop [`k] `T.Pipelined
               [.pos (.call `T.ceildiv [.pos (.ident `dhidden), .pos (.integer bdh)]),
                .keyword `num_stages (.integer ns)]
               (routedStage1KBody (routedStage1ExpertExpr wrongExpert) bt bdh bde),
             .loop [`i, `j] `T.Parallel [.pos (.integer bt), .pos (.integer bde)] siluMulBody,
             .loop [`i, `j] `T.Parallel [.pos (.integer bt), .pos (.integer bde)] (routedStage1StoreBody bde) ] : List Statement))
      pure ef1.frame.memory) = .ok efS.frame.memory
    rw [hsplit, hpreExec]
    dsimp only [bind, Except.bind]
    simp only [execStmts, execStmt, bind, Except.bind]
    rw [execInvoke_clear_ok .triv cta _ `gate_logits_local rGate σ1 rfl hclr1]; dsimp only
    rw [execInvoke_clear_ok .triv cta _ `up_logits_local rUp σ2 rfl hclr2]; dsimp only
    have hlkDH' : List.lookup `dhidden dimEnv = some (gridH * bdh) := rfl
    simp only [posArgs, findKwArg, List.filterMap, List.findSome?,
      List.getElem?_cons_zero, beq_self_eq_true, evalNatVal, hlkDH',
      hg.bdh_pos, hceilH, ↓reduceIte, bind, Except.bind, pure, Except.pure]
    rw [show execLoopRange `k
        (fun x => execStmts .triv cta dimEnv x
          (routedStage1KBody (routedStage1ExpertExpr wrongExpert) bt bdh bde))
        gridH 0 _ = .ok efK from hefK]
    dsimp only
    rw [show execParallel2D `i `j
        (fun x => execStmts .triv cta dimEnv x siluMulBody)
        (indices [bt, bde]) efK = .ok efP from hefP]
    dsimp only
    rw [show execParallel2D `i `j
        (fun x => execStmts .triv cta dimEnv x (routedStage1StoreBody bde))
        (indices [bt, bde]) efP = .ok efS from hefS]
  · intro i hi j
    have hiBt : i < bt := Nat.lt_of_lt_of_le hi (Nat.min_le_left _ _)
    have hmem : [i, j.val] ∈ indices [bt, bde] := mem_indices.2 (by simp [inBounds, hiBt, j.isLt])
    rw [hwS i j.val hmem hi]
    have hrow : rt.mStart bt bx + i < groupSum := (hv.row_in_expert_slice bx hi).2.2
    have hExt : extIn (rt.mStart bt bx + i) = input ⟨rt.mStart bt bx + i, hrow⟩ := by
      funext c; exact extRowOf_lt hIn hrow c
    simp only [storeVals, uVal, gVal, j.isLt, ↓reduceDIte, hExt]
    unfold expertStage1Spec
    rw [mul_comm]
  · intro p hnot hp
    rw [hfS p (fun i j hmem hi hEq => by
      rw [mem_indices] at hmem; simp [inBounds] at hmem
      exact hnot hp ⟨by rw [hEq]; rfl, i, hi, j, hmem.2, congrArg Addr.offset hEq⟩),
      hglobP p hp]

/-- Unified whole-grid swizzled (`T.use_swizzle(10)`) evaluation of `routedStage1Prog wrongExpert`. -/
theorem routedStage1_grid_swizzled_eval (wrongExpert : Bool)
    (nExperts groupSum gridH gridE bt bdh bde th ns : Nat) (d : MoEDType)
    (hg : RoutedGeometry nExperts groupSum gridH gridE bt bdh bde)
    (rt : RoutingTable nExperts (routedGridM groupSum nExperts bt))
    (hv : ValidRouting rt groupSum bt)
    (input : Fin groupSum → Fin (gridH * bdh) → ℝ)
    (wGate wUp : Fin nExperts → Fin (gridE * bde) → Fin (gridH * bdh) → ℝ)
    (σ : DistState)
    (hRT : LoadedRoutingTable rt σ)
    (hIn : LoadedRoutedRows `input groupSum (gridH * bdh)
      (routedGridM groupSum nExperts bt * bt + groupSum + bt) d input σ)
    (hWg : LoadedRoutedWeight3D `routed_expert_gate nExperts (gridE * bde) (gridH * bdh) d wGate σ)
    (hWu : LoadedRoutedWeight3D `routed_expert_up nExperts (gridE * bde) (gridH * bdh) d wUp σ) :
    ∃ σ',
      execProgramGridSwizzled .triv (routedStage1Prog wrongExpert)
        (routedBindings d groupSum nExperts bt bdh bde th ns)
        (routedDimEnv (gridH * bdh) (gridE * bde) nExperts)
        ⟨routedGridM groupSum nExperts bt, gridE, 1⟩ σ = .ok σ' ∧
      (∀ (r : Fin groupSum) (e : Fin (gridE * bde)),
        let effExp : Fin nExperts := if wrongExpert then ⟨0, hg.nExperts_pos⟩ else hv.expertOfRow r
        σ'.cell (addr `up_logits (r.val * (gridE * bde) + e.val)) =
          cellOf d (expertStage1Spec (input r) (wGate effExp) (wUp effExp) e)) ∧
      (∀ (name : Name) (off : Nat),
        (name.toString ≠ (`up_logits).toString ∨ groupSum * (gridE * bde) ≤ off) →
        σ'.cell (addr name off) = σ.cell (addr name off)) := by
  let gridM := routedGridM groupSum nExperts bt
  let grid : GridDim := ⟨gridM, gridE, 1⟩
  have hgridMPos : 0 < gridM := by
    unfold gridM routedGridM; have := hg.nExperts_pos; omega
  have hdePos : 0 < gridE * bde := Nat.mul_pos hg.gridE_pos hg.bde_pos
  let writes : BlockIdx → Addr → Prop := fun b p =>
    p.space = .global 0 ∧ p.region = ⟨(`up_logits).toString⟩ ∧
    ∃ (hbx : b.bx < gridM), ∃ i < rt.actualRows bt ⟨b.bx, hbx⟩, ∃ j < bde,
      p.offset = (rt.mStart bt ⟨b.bx, hbx⟩ + i) * (gridE * bde) + (b.by_ * bde + j)
  let outVal : BlockIdx → Addr → MemCell := fun _ p =>
    if h1 : p.offset / (gridE * bde) < groupSum then
      let r : Fin groupSum := ⟨p.offset / (gridE * bde), h1⟩
      let e : Fin (gridE * bde) := ⟨p.offset % (gridE * bde), Nat.mod_lt _ hdePos⟩
      let effExp : Fin nExperts := if wrongExpert then ⟨0, hg.nExperts_pos⟩ else hv.expertOfRow r
      cellOf d (expertStage1Spec (input r) (wGate effExp) (wUp effExp) e)
    else cellOf d 0
  let Inv : DistState → Prop := fun s =>
    LoadedRoutingTable rt s ∧
    LoadedRoutedRows `input groupSum (gridH * bdh) (gridM * bt + groupSum + bt) d input s ∧
    LoadedRoutedWeight3D `routed_expert_gate nExperts (gridE * bde) (gridH * bdh) d wGate s ∧
    LoadedRoutedWeight3D `routed_expert_up nExperts (gridE * bde) (gridH * bdh) d wUp s
  have hcta : ∀ b, grid.InBounds b → ∀ s, Inv s →
      ∃ s', execProgramCta .triv (routedStage1Prog wrongExpert)
          (routedBindings d groupSum nExperts bt bdh bde th ns)
          (routedDimEnv (gridH * bdh) (gridE * bde) nExperts) grid b s = .ok s' ∧
        Inv s' ∧
        (∀ p, writes b p → s'.cell p = outVal b p) ∧
        (∀ p, ¬ writes b p → p.space = .global 0 → s'.cell p = s.cell p) := by
    intro b hb s ⟨hsRT, hsIn, hsWg, hsWu⟩
    have hcta1 :=
      routedStage1_cta_eval wrongExpert nExperts groupSum gridH gridE bt bdh bde th ns d hg rt hv
        input wGate wUp b hb s hsRT hsIn hsWg hsWu
    dsimp only at hcta1
    obtain ⟨s', hrun, hwrite, hframe⟩ := hcta1
    have hpresOther : ∀ (name : Name) (off : Nat), name.toString ≠ (`up_logits).toString →
        s'.cell (addr name off) = s.cell (addr name off) := fun name off hne =>
      hframe (addr name off) (fun _ hc => hne (congrArg VeriTile.Triton.Region.name hc.1)) rfl
    refine ⟨s', hrun, ⟨?_, ?_, ?_, ?_⟩, ?_, ?_⟩
    · exact ⟨fun g => by rw [hpresOther _ _ VeriTile.TileLang.DSL.atomicName_toString_ne]; exact hsRT.1 g,
             fun g => by rw [hpresOther _ _ VeriTile.TileLang.DSL.atomicName_toString_ne]; exact hsRT.2.1 g,
             fun g => by rw [hpresOther _ _ VeriTile.TileLang.DSL.atomicName_toString_ne]; exact hsRT.2.2.1 g,
             fun bx => by rw [hpresOther _ _ VeriTile.TileLang.DSL.atomicName_toString_ne]; exact hsRT.2.2.2 bx⟩
    · exact ⟨fun r c => by rw [hpresOther _ _ VeriTile.TileLang.DSL.atomicName_toString_ne]; exact hsIn.1 r c,
             fun r c h1 h2 => by rw [hpresOther _ _ VeriTile.TileLang.DSL.atomicName_toString_ne]; exact hsIn.2 r c h1 h2⟩
    · intro g r c; rw [hpresOther _ _ VeriTile.TileLang.DSL.atomicName_toString_ne]; exact hsWg g r c
    · intro g r c; rw [hpresOther _ _ VeriTile.TileLang.DSL.atomicName_toString_ne]; exact hsWu g r c
    · intro p ⟨hpS, hpR, hbx', i, hi, j, hj, hpO⟩
      have hpEq : p = addr `up_logits ((rt.mStart bt ⟨b.bx, hbx'⟩ + i) * (gridE * bde) + (b.by_ * bde + j)) := by
        cases p; simp only [addr] at *; subst hpS hpR hpO; rfl
      rw [hpEq, hwrite i hi ⟨j, hj⟩]
      have hrow : rt.mStart bt ⟨b.bx, hbx'⟩ + i < groupSum := (hv.row_in_expert_slice ⟨b.bx, hbx'⟩ hi).2.2
      have hcol : b.by_ * bde + j < gridE * bde := tile_lt_prod hb.2.1 hj
      have hdiv : ((rt.mStart bt ⟨b.bx, hbx'⟩ + i) * (gridE * bde) + (b.by_ * bde + j)) / (gridE * bde) =
          rt.mStart bt ⟨b.bx, hbx'⟩ + i := by
        rw [Nat.mul_comm, Nat.mul_add_div hdePos, Nat.div_eq_of_lt hcol, Nat.add_zero]
      have hmod : ((rt.mStart bt ⟨b.bx, hbx'⟩ + i) * (gridE * bde) + (b.by_ * bde + j)) % (gridE * bde) =
          b.by_ * bde + j := by
        rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hcol]
      dsimp only [outVal, addr]
      simp only [hdiv, hmod, hrow, ↓reduceDIte]
      cases wrongExpert
      · simp only [Bool.false_eq_true, ↓reduceIte]
        rw [hv.expertOfRow_mStart_add ⟨b.bx, hbx'⟩ hi]
      · rfl
    · intro p hnw hpS
      refine hframe p ?_ hpS
      intro _ h
      rcases h with ⟨hreg, i, hi, j, hj, hoff⟩
      exact hnw ⟨hpS, hreg, hb.1, i, hi, j, hj, hoff⟩
  have hdisj : ∀ b₁ b₂, grid.InBounds b₁ → grid.InBounds b₂ → b₁ ≠ b₂ →
      ∀ p, writes b₁ p → ¬ writes b₂ p := by
    intro b₁ b₂ hb₁ hb₂ hne p ⟨_, _, hbx1, i₁, hi₁, j₁, hj₁, ho₁⟩ ⟨_, _, hbx2, i₂, hi₂, j₂, hj₂, ho₂⟩
    have hoff : (rt.mStart bt ⟨b₁.bx, hbx1⟩ + i₁) * (gridE * bde) + (b₁.by_ * bde + j₁) =
        (rt.mStart bt ⟨b₂.bx, hbx2⟩ + i₂) * (gridE * bde) + (b₂.by_ * bde + j₂) := ho₁.symm.trans ho₂
    have hc1 : b₁.by_ * bde + j₁ < gridE * bde := tile_lt_prod hb₁.2.1 hj₁
    have hc2 : b₂.by_ * bde + j₂ < gridE * bde := tile_lt_prod hb₂.2.1 hj₂
    have hdiv1 : ((rt.mStart bt ⟨b₁.bx, hbx1⟩ + i₁) * (gridE * bde) + (b₁.by_ * bde + j₁)) / (gridE * bde) =
        rt.mStart bt ⟨b₁.bx, hbx1⟩ + i₁ := by
      rw [Nat.mul_comm, Nat.mul_add_div hdePos, Nat.div_eq_of_lt hc1, Nat.add_zero]
    have hdiv2 : ((rt.mStart bt ⟨b₂.bx, hbx2⟩ + i₂) * (gridE * bde) + (b₂.by_ * bde + j₂)) / (gridE * bde) =
        rt.mStart bt ⟨b₂.bx, hbx2⟩ + i₂ := by
      rw [Nat.mul_comm, Nat.mul_add_div hdePos, Nat.div_eq_of_lt hc2, Nat.add_zero]
    have hmod1 : ((rt.mStart bt ⟨b₁.bx, hbx1⟩ + i₁) * (gridE * bde) + (b₁.by_ * bde + j₁)) % (gridE * bde) =
        b₁.by_ * bde + j₁ := by
      rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hc1]
    have hmod2 : ((rt.mStart bt ⟨b₂.bx, hbx2⟩ + i₂) * (gridE * bde) + (b₂.by_ * bde + j₂)) % (gridE * bde) =
        b₂.by_ * bde + j₂ := by
      rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hc2]
    have hrowEq : rt.mStart bt ⟨b₁.bx, hbx1⟩ + i₁ = rt.mStart bt ⟨b₂.bx, hbx2⟩ + i₂ := by
      have := congrArg (· / (gridE * bde)) hoff; dsimp only at this; rwa [hdiv1, hdiv2] at this
    have hcolEq : b₁.by_ * bde + j₁ = b₂.by_ * bde + j₂ := by
      have := congrArg (· % (gridE * bde)) hoff; dsimp only at this; rwa [hmod1, hmod2] at this
    have hbxEq : b₁.bx = b₂.bx := by
      by_contra hbxNe
      exact hv.disjoint_rows (fun h => hbxNe (congrArg Fin.val h)) hi₁ hi₂ hrowEq
    have hbyEq : b₁.by_ = b₂.by_ := by
      have h1 : (b₁.by_ * bde + j₁) / bde = b₁.by_ := by
        rw [Nat.mul_comm, Nat.mul_add_div hg.bde_pos, Nat.div_eq_of_lt hj₁, Nat.add_zero]
      have h2 : (b₂.by_ * bde + j₂) / bde = b₂.by_ := by
        rw [Nat.mul_comm, Nat.mul_add_div hg.bde_pos, Nat.div_eq_of_lt hj₂, Nat.add_zero]
      have := congrArg (· / bde) hcolEq; dsimp only at this; rwa [h1, h2] at this
    have hbzEq : b₁.bz = b₂.bz := by
      have h1 := hb₁.2.2; have h2 := hb₂.2.2; dsimp only [grid] at h1 h2; omega
    cases b₁; cases b₂; simp at hbxEq hbyEq hbzEq; exact hne (by subst hbxEq hbyEq hbzEq; rfl)
  have hperm := UseSwizzle.swizzledBlocks_perm (cfg := ⟨10, .row, true⟩) (g := grid)
    ⟨hgridMPos, hg.gridE_pos, Nat.zero_lt_one⟩ (by decide)
  have hnd : (swizzledBlocks ⟨10, .row, true⟩ grid).Nodup := hperm.nodup_iff.mpr (UseSwizzle.gridBlocks_nodup grid)
  have hin : ∀ b ∈ swizzledBlocks ⟨10, .row, true⟩ grid, grid.InBounds b := fun b hb =>
    UseSwizzle.mem_gridBlocks.mp (hperm.subset hb)
  have hfold : ∀ (bs : List BlockIdx), (∀ b ∈ bs, grid.InBounds b) → bs.Nodup →
      ∀ s₀, Inv s₀ →
        ∃ s', execProgramGrid .triv (routedStage1Prog wrongExpert)
            (routedBindings d groupSum nExperts bt bdh bde th ns)
            (routedDimEnv (gridH * bdh) (gridE * bde) nExperts) grid bs s₀ = .ok s' ∧
          Inv s' ∧
          (∀ b ∈ bs, ∀ p, writes b p → s'.cell p = outVal b p) ∧
          (∀ p, p.space = .global 0 → (∀ b ∈ bs, ¬ writes b p) → s'.cell p = s₀.cell p) := by
    intro bs
    induction bs with
    | nil => intro _ _ s₀ hI; exact ⟨s₀, rfl, hI, (fun _ h => nomatch h), (fun _ _ _ => rfl)⟩
    | cons b rest ih =>
      intro hInB hndB s₀ hI₀
      rw [List.nodup_cons] at hndB
      have hbIn : grid.InBounds b := hInB b List.mem_cons_self
      obtain ⟨s₁, hr₁, hI₁, hw₁, hf₁⟩ := hcta b hbIn s₀ hI₀
      obtain ⟨s₂, hr₂, hI₂, hw₂, hf₂⟩ :=
        ih (fun x hx => hInB x (List.mem_cons_of_mem _ hx)) hndB.2 s₁ hI₁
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
  obtain ⟨σ', hrun, _, hw, hf⟩ := hfold _ hin hnd σ ⟨hRT, hIn, hWg, hWu⟩
  refine ⟨σ', ?_, ?_, ?_⟩
  · unfold execProgramGridSwizzled
    have hext : extractProgramSwizzle (routedStage1Prog wrongExpert) = .ok ⟨10, .row, true⟩ := by
      cases wrongExpert
      · exact routedStage1_extractSwizzle
      · exact routedStage1WrongExpert_extractSwizzle
    have hgm : 0 < routedGridM groupSum nExperts bt := hgridMPos
    simp only [bind, Except.bind, hext, hgm, hg.gridE_pos, decide_true, Bool.and_self]
    exact hrun
  · intro r e
    obtain ⟨bx, i, _, hi, hrowEq⟩ := hv.covers_row r
    let b : BlockIdx := ⟨bx.val, e.val / bde, 0⟩
    have hbIn : grid.InBounds b :=
      ⟨bx.isLt, Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq e.isLt (Nat.mul_comm gridE bde)), Nat.zero_lt_one⟩
    have hbMem : b ∈ swizzledBlocks ⟨10, .row, true⟩ grid :=
      hperm.symm.subset (UseSwizzle.mem_gridBlocks.mpr hbIn)
    have hdivE : b.by_ * bde + e.val % bde = e.val := by
      simp only [b]; rw [Nat.mul_comm]; exact Nat.div_add_mod e.val bde
    have hwp : writes b (addr `up_logits (r.val * (gridE * bde) + e.val)) :=
      ⟨rfl, rfl, bx.isLt, i, hi, e.val % bde, Nat.mod_lt _ hg.bde_pos,
       by dsimp only [addr]; rw [hrowEq, hdivE]⟩
    have hcell := hw b hbMem _ hwp
    have hdiv : (r.val * (gridE * bde) + e.val) / (gridE * bde) = r.val := by
      rw [Nat.mul_comm, Nat.mul_add_div hdePos, Nat.div_eq_of_lt e.isLt, Nat.add_zero]
    have hmod : (r.val * (gridE * bde) + e.val) % (gridE * bde) = e.val := by
      rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt e.isLt]
    dsimp only [outVal, addr] at hcell
    simp only [hdiv, hmod, r.isLt, ↓reduceDIte] at hcell
    exact hcell
  · intro name off hcond
    refine hf (addr name off) rfl (fun b hbMem ⟨_, hreg, hbx', i, hi, j, hj, hoff⟩ => ?_)
    rcases hcond with hne | hge
    · exact hne (congrArg VeriTile.Triton.Region.name hreg)
    · have hrow : rt.mStart bt ⟨b.bx, hbx'⟩ + i < groupSum := (hv.row_in_expert_slice ⟨b.bx, hbx'⟩ hi).2.2
      have hcol : b.by_ * bde + j < gridE * bde := tile_lt_prod (hin b hbMem).2.1 hj
      have hlt : (rt.mStart bt ⟨b.bx, hbx'⟩ + i) * (gridE * bde) + (b.by_ * bde + j) <
          groupSum * (gridE * bde) := tile_lt_prod hrow hcol
      dsimp only [addr] at hoff
      omega

/-- Whole-grid swizzled (`T.use_swizzle(10)`) correctness of `moeForwardRoutedStage1Program`
from `Kernels.lean` against `Contract.routedMoEStage1Spec`. -/
theorem routedStage1_grid_swizzled_correct
    (nExperts groupSum gridH gridE bt bdh bde th ns : Nat) (d : MoEDType)
    (hg : RoutedGeometry nExperts groupSum gridH gridE bt bdh bde)
    (rt : RoutingTable nExperts (routedGridM groupSum nExperts bt))
    (hv : ValidRouting rt groupSum bt)
    (input : Fin groupSum → Fin (gridH * bdh) → ℝ)
    (wGate wUp : Fin nExperts → Fin (gridE * bde) → Fin (gridH * bdh) → ℝ)
    (σ : DistState)
    (hRT : LoadedRoutingTable rt σ)
    (hIn : LoadedRoutedRows `input groupSum (gridH * bdh)
      (routedGridM groupSum nExperts bt * bt + groupSum + bt) d input σ)
    (hWg : LoadedRoutedWeight3D `routed_expert_gate nExperts (gridE * bde) (gridH * bdh) d wGate σ)
    (hWu : LoadedRoutedWeight3D `routed_expert_up nExperts (gridE * bde) (gridH * bdh) d wUp σ) :
    ∃ σ',
      execProgramGridSwizzled .triv moeForwardRoutedStage1Program
        (routedBindings d groupSum nExperts bt bdh bde th ns)
        (routedDimEnv (gridH * bdh) (gridE * bde) nExperts)
        ⟨routedGridM groupSum nExperts bt, gridE, 1⟩ σ = .ok σ' ∧
      (∀ (r : Fin groupSum) (e : Fin (gridE * bde)),
        σ'.cell (addr `up_logits (r.val * (gridE * bde) + e.val)) =
          cellOf d (routedMoEStage1Spec input wGate wUp hv.expertOfRow r e)) ∧
      (∀ (name : Name) (off : Nat),
        (name.toString ≠ (`up_logits).toString ∨ groupSum * (gridE * bde) ≤ off) →
        σ'.cell (addr name off) = σ.cell (addr name off)) :=
  routedStage1_grid_swizzled_eval false nExperts groupSum gridH gridE bt bdh bde th ns d
    hg rt hv input wGate wUp σ hRT hIn hWg hWu

/-- **Negative Control (AST-Level Wrong Expert Index in Stage 1):**
Executing `moeForwardRoutedStage1WrongExpertProgram` (which indexes `routed_expert_gate[0, ...]`
and `routed_expert_up[0, ...]`) through `execProgramGridSwizzled` strictly disagrees with
`routedMoEStage1Spec` on any row `r` and channel `e` where expert `0` produces a different
Stage 1 value from row `r`'s true routed expert `hv.expertOfRow r`. -/
theorem routedStage1_wrongExpert_disagrees
    (nExperts groupSum gridH gridE bt bdh bde th ns : Nat) (d : MoEDType)
    (hg : RoutedGeometry nExperts groupSum gridH gridE bt bdh bde)
    (rt : RoutingTable nExperts (routedGridM groupSum nExperts bt))
    (hv : ValidRouting rt groupSum bt)
    (input : Fin groupSum → Fin (gridH * bdh) → ℝ)
    (wGate wUp : Fin nExperts → Fin (gridE * bde) → Fin (gridH * bdh) → ℝ)
    (σ : DistState)
    (hRT : LoadedRoutingTable rt σ)
    (hIn : LoadedRoutedRows `input groupSum (gridH * bdh)
      (routedGridM groupSum nExperts bt * bt + groupSum + bt) d input σ)
    (hWg : LoadedRoutedWeight3D `routed_expert_gate nExperts (gridE * bde) (gridH * bdh) d wGate σ)
    (hWu : LoadedRoutedWeight3D `routed_expert_up nExperts (gridE * bde) (gridH * bdh) d wUp σ)
    (r : Fin groupSum) (e : Fin (gridE * bde))
    (hdiff : expertStage1Spec (input r) (wGate ⟨0, hg.nExperts_pos⟩) (wUp ⟨0, hg.nExperts_pos⟩) e ≠
             routedMoEStage1Spec input wGate wUp hv.expertOfRow r e) :
    ∃ σ',
      execProgramGridSwizzled .triv moeForwardRoutedStage1WrongExpertProgram
        (routedBindings d groupSum nExperts bt bdh bde th ns)
        (routedDimEnv (gridH * bdh) (gridE * bde) nExperts)
        ⟨routedGridM groupSum nExperts bt, gridE, 1⟩ σ = .ok σ' ∧
      σ'.cell (addr `up_logits (r.val * (gridE * bde) + e.val)) ≠
        cellOf d (routedMoEStage1Spec input wGate wUp hv.expertOfRow r e) := by
  obtain ⟨σ', hrun, hw, _⟩ :=
    routedStage1_grid_swizzled_eval true nExperts groupSum gridH gridE bt bdh bde th ns d
      hg rt hv input wGate wUp σ hRT hIn hWg hWu
  refine ⟨σ', hrun, ?_⟩
  rw [hw r e]
  intro heq
  apply hdiff
  have hr := congrArg realValue heq
  simp only [cellOf_realValue] at hr
  exact Option.some.inj hr

/-! ## 6. Unified Per-CTA & Swizzled Grid Proofs for Routed Stage 2 -/

/-- Unified per-CTA evaluation of `routedStage2Prog wrongExpert weighted`. -/
theorem routedStage2_cta_eval (wrongExpert weighted : Bool)
    (hvalid : wrongExpert = true → weighted = true)
    (nExperts groupSum gridH gridE bt bdh bde th ns : Nat) (d : MoEDType)
    (hg : RoutedGeometry nExperts groupSum gridH gridE bt bdh bde)
    (rt : RoutingTable nExperts (routedGridM groupSum nExperts bt))
    (hv : ValidRouting rt groupSum bt)
    (upLogits : Fin groupSum → Fin (gridE * bde) → ℝ)
    (wDown : Fin nExperts → Fin (gridH * bdh) → Fin (gridE * bde) → ℝ)
    (rwgts : Fin groupSum → ℝ)
    (b : BlockIdx) (hb : ({ gx := routedGridM groupSum nExperts bt, gy := gridH, gz := 1 } : GridDim).InBounds b)
    (σ : DistState)
    (hRT : LoadedRoutingTable rt σ)
    (hUp : LoadedRoutedRows `up_logits groupSum (gridE * bde)
      (routedGridM groupSum nExperts bt * bt + groupSum + bt) d upLogits σ)
    (hWd : LoadedRoutedWeight3D `routed_expert_down nExperts (gridH * bdh) (gridE * bde) d wDown σ)
    (hRw : LoadedRoutedExpertWeights groupSum d rwgts σ) :
    let bx : Fin (routedGridM groupSum nExperts bt) := ⟨b.bx, hb.1⟩
    let effExp : Fin nExperts := if wrongExpert then ⟨0, hg.nExperts_pos⟩ else rt.groupIdxForBx bx
    ∃ σ',
      execProgramCta .triv (routedStage2Prog wrongExpert weighted)
        (routedBindings d groupSum nExperts bt bdh bde th ns)
        (routedDimEnv (gridH * bdh) (gridE * bde) nExperts)
        ⟨routedGridM groupSum nExperts bt, gridH, 1⟩ b σ = .ok σ' ∧
      (∀ (i : Nat) (hi : i < rt.actualRows bt bx) (j : Fin bdh),
        let r : Fin groupSum := ⟨rt.mStart bt bx + i, (hv.row_in_expert_slice bx hi).2.2⟩
        let h : Fin (gridH * bdh) := ⟨b.by_ * bdh + j.val, tile_lt_prod hb.2.1 j.isLt⟩
        let base := expertStage2Spec (upLogits r) (wDown effExp) h
        σ'.cell (addr `output (r.val * (gridH * bdh) + h.val)) =
          cellOf d (if weighted then base * rwgts r else base)) ∧
      (∀ p : Addr,
        (p.space = .global 0 →
          ¬ (p.region = ⟨(`output).toString⟩ ∧
              ∃ i < rt.actualRows bt bx, ∃ j < bdh,
                p.offset = (rt.mStart bt bx + i) * (gridH * bdh) + (b.by_ * bdh + j))) →
        p.space = .global 0 →
        σ'.cell p = σ.cell p) := by
  intro bx effExp
  let gridM := routedGridM groupSum nExperts bt
  let maxRow := gridM * bt + groupSum + bt
  have hbx : b.bx < gridM := hb.1
  have hby : b.by_ < gridH := hb.2.1
  have hbz : b.bz = 0 := by have : b.bz < 1 := hb.2.2; omega
  have hspan : maxRow < 2 ^ 30 := hg.rowSpan_lt
  have hbt31 : bt < 2 ^ 31 := by omega
  have hbdh31 : bdh < 2 ^ 31 := lt_of_le_of_lt (Nat.le_mul_of_pos_left bdh hg.gridH_pos) (by have := hg.dhidden_lt; omega)
  have hbde31 : bde < 2 ^ 31 := lt_of_le_of_lt (Nat.le_mul_of_pos_left bde hg.gridE_pos) (by have := hg.dexpert_lt; omega)
  have hbybdh31 : b.by_ * bdh < 2 ^ 31 := lt_trans (mul_lt_prod_of_lt hby hg.bdh_pos) (by have := hg.dhidden_lt; omega)
  have hby1bdh31 : (b.by_ + 1) * bdh < 2 ^ 31 := by
    have hle : (b.by_ + 1) * bdh ≤ gridH * bdh := Nat.mul_le_mul_right bdh hby
    have := hg.dhidden_lt; omega
  have hdhid31 : gridH * bdh < 2 ^ 31 := by have := hg.dhidden_lt; omega
  have hgs31 : groupSum < 2 ^ 31 := by omega
  have hbx31 : b.bx < 2 ^ 31 := by
    have : b.bx ≤ b.bx * bt := Nat.le_mul_of_pos_right b.bx hg.bt_pos
    have : b.bx * bt < gridM * bt := mul_lt_prod_of_lt hbx hg.bt_pos
    omega
  have hby31 : b.by_ < 2 ^ 31 := lt_of_le_of_lt (Nat.le_mul_of_pos_right b.by_ hg.bdh_pos) hbybdh31
  have hmStartLe : rt.mStart bt bx + bt ≤ maxRow := by
    have h1 : rt.groupOffsets (rt.groupIdxForBx bx) ≤ groupSum := by
      have := hv.offsets_bound (rt.groupIdxForBx bx); omega
    have h2 : rt.localOffset bt bx ≤ b.bx * bt := Nat.sub_le _ _
    have h3 : b.bx * bt < gridM * bt := mul_lt_prod_of_lt hbx hg.bt_pos
    unfold RoutingTable.mStart
    omega
  have hmStartBt31 : rt.mStart bt bx + bt < 2 ^ 31 := by omega
  let grid : GridDim := ⟨gridM, gridH, 1⟩
  let cta : Cta := blockCta grid b
  let dimEnv := routedDimEnv (gridH * bdh) (gridE * bde) nExperts
  let extUp : Nat → Fin (gridE * bde) → ℝ := extRowOf hUp
  -- Allocated CTA regions
  let rUpSh : Expr.Region := ⟨fragAddr cta `up_logits_shared 0, denseAxes [bt, bde], d.toTileDType, false⟩
  let rWdSh : Expr.Region := ⟨sharedAddr cta `routed_expert_down_shared 0, denseAxes [bdh, bde], d.toTileDType, false⟩
  let rOut : Expr.Region := ⟨fragAddr cta `output_local 0, denseAxes [bt, bdh], .fp32, false⟩
  -- Global parameter regions
  let rGUp : Expr.Region := ⟨addr `up_logits 0, denseAxes [groupSum, gridE * bde], d.toTileDType, false⟩
  let rGWd : Expr.Region := ⟨addr `routed_expert_down 0, denseAxes [nExperts, gridH * bdh, gridE * bde], d.toTileDType, false⟩
  let rGRw : Expr.Region := ⟨addr `routed_expert_weights 0, denseAxes [groupSum], d.toTileDType, false⟩
  let rGGs : Expr.Region := ⟨addr `group_sizes 0, denseAxes [nExperts], .int, false⟩
  let rGGo : Expr.Region := ⟨addr `group_offsets 0, denseAxes [nExperts], .int, false⟩
  let rGGp : Expr.Region := ⟨addr `group_padded_offsets 0, denseAxes [nExperts], .int, false⟩
  let rGGi : Expr.Region := ⟨addr `group_idx_for_bx 0, denseAxes [gridM], .int, false⟩
  let rGOut : Expr.Region := ⟨addr `output 0, denseAxes [groupSum, gridH * bdh], d.toTileDType, false⟩
  -- Clear `output_local`
  obtain ⟨σ1, hclr1, hclr1R, hclr1F⟩ := clearContract_frag_run cta rOut rfl σ
  let preNames : List (Name × Expr.Scalar) :=
    [ (`actual_rows, .integer (rt.actualRows bt bx : Int)),
      (`m_start, .integer (rt.mStart bt bx : Int)),
      (`cur_group_size, .integer (rt.groupSizes (rt.groupIdxForBx bx) : Int)),
      (`cur_group_idx, .integer ((rt.groupIdxForBx bx).val : Int)),
      (`m_start_padded, .integer ((b.bx * bt : Nat) : Int)),
      (`output_local, .region rOut), (`routed_expert_down_shared, .region rWdSh),
      (`up_logits_shared, .region rUpSh),
      (`bx, .integer b.bx), (`by, .integer b.by_),
      (`up_logits, .region rGUp), (`routed_expert_down, .region rGWd), (`routed_expert_weights, .region rGRw),
      (`group_sizes, .region rGGs), (`group_offsets, .region rGGo),
      (`group_padded_offsets, .region rGGp), (`group_idx_for_bx, .region rGGi),
      (`output, .region rGOut),
      (`dhidden, .integer ((gridH * bdh : Nat) : Int)),
      (`dexpert, .integer ((gridE * bde : Nat) : Int)),
      (`n_routed_experts, .integer nExperts) ]
  let allocFixed : List Name :=
    [ `output_local, `routed_expert_down_shared, `up_logits_shared,
      `bx, `by, `up_logits, `routed_expert_down, `routed_expert_weights,
      `group_sizes, `group_offsets, `group_padded_offsets, `group_idx_for_bx, `output ]
  let allocShapes : List (Name × List Nat) :=
    [ (`output_local, [bt, bdh]), (`routed_expert_down_shared, [bdh, bde]), (`up_logits_shared, [bt, bde]) ]
  -- K-loop invariant over `rem` remaining expert-dim tiles starting at `k0`
  have hKLoop : ∀ (rem k0 : Nat) (hsum : k0 + rem = gridE) (mem : DistState),
      (∀ p : Addr, p.space = .global 0 → mem.cell p = σ.cell p) →
      (∀ i (hi : i < bt) j (hj : j < bdh),
        mem.cell (fragAddr cta `output_local (i * bdh + j)) =
          ⟨.fp32, some (∑ kt : Fin k0, ∑ kk : Fin bde,
            extUp (rt.mStart bt bx + i)
              ⟨kt.val * bde + kk.val, tile_lt_prod (lt_of_lt_of_le kt.isLt (by omega)) kk.isLt⟩ *
            wDown effExp ⟨b.by_ * bdh + j, tile_lt_prod hby hj⟩
              ⟨kt.val * bde + kk.val, tile_lt_prod (lt_of_lt_of_le kt.isLt (by omega)) kk.isLt⟩)⟩) →
      ∃ efK,
        execLoopRange `k
          (execStmts .triv cta dimEnv · (routedStage2KBody (routedStage1ExpertExpr wrongExpert) bt bdh bde))
          rem k0 ⟨{ memory := mem, names := preNames, fixed := allocFixed,
                    floats := some (Expr.Floats.real .triv) }, allocShapes⟩ = .ok efK ∧
        efK.frame.names = preNames ∧
        efK.frame.floats = some (Expr.Floats.real .triv) ∧
        (∀ p : Addr, p.space = .global 0 → efK.frame.memory.cell p = σ.cell p) ∧
        (∀ i (hi : i < bt) j (hj : j < bdh),
          efK.frame.memory.cell (fragAddr cta `output_local (i * bdh + j)) =
            ⟨.fp32, some (expertStage2Spec (extUp (rt.mStart bt bx + i)) (wDown effExp)
              ⟨b.by_ * bdh + j, tile_lt_prod hby hj⟩)⟩) := by
    intro rem
    induction rem with
    | zero =>
      intro k0 hsum mem hglob hO
      have hk0 : k0 = gridE := by omega
      subst k0
      refine ⟨_, rfl, rfl, rfl, hglob, ?_⟩
      intro i hi j hj
      rw [hO i hi j hj]; congr 2
      let f : Nat → ℝ := fun c =>
        if hc : c < gridE * bde then
          extUp (rt.mStart bt bx + i) ⟨c, hc⟩ * wDown effExp ⟨b.by_ * bdh + j, tile_lt_prod hby hj⟩ ⟨c, hc⟩
        else 0
      have h1 : (∑ kt : Fin gridE, ∑ kk : Fin bde,
          extUp (rt.mStart bt bx + i) ⟨kt.val * bde + kk.val, tile_lt_prod kt.isLt kk.isLt⟩ *
          wDown effExp ⟨b.by_ * bdh + j, tile_lt_prod hby hj⟩ ⟨kt.val * bde + kk.val, tile_lt_prod kt.isLt kk.isLt⟩) =
          ∑ kt : Fin gridE, ∑ kk : Fin bde, f (kt.val * bde + kk.val) :=
        Finset.sum_congr rfl fun kt _ => Finset.sum_congr rfl fun kk _ => by simp [f, tile_lt_prod kt.isLt kk.isLt]
      rw [h1, gemmDot_sum_tiles]
      unfold expertStage2Spec
      exact Finset.sum_congr rfl fun x _ => by simp [f, x.isLt]
    | succ r ih =>
      intro k0 hsum mem hglob hO
      have hk0lt : k0 < gridE := by omega
      have hk0bde31 : k0 * bde < 2 ^ 31 := lt_trans (mul_lt_prod_of_lt hk0lt hg.bde_pos) (by have := hg.dexpert_lt; omega)
      have hk01bde31 : (k0 + 1) * bde < 2 ^ 31 := by
        have hle : (k0 + 1) * bde ≤ gridE * bde := Nat.mul_le_mul_right bde hk0lt
        have := hg.dexpert_lt; omega
      have hk031 : k0 < 2 ^ 31 := lt_of_le_of_lt (Nat.le_mul_of_pos_right k0 hg.bde_pos) hk0bde31
      have hk01_31 : k0 + 1 < 2 ^ 31 := lt_of_le_of_lt (Nat.le_mul_of_pos_right (k0 + 1) hg.bde_pos) hk01bde31
      let rSrcUp : Expr.Region :=
        ⟨addr `up_logits (rt.mStart bt bx * (gridE * bde) + k0 * bde), [⟨bt, gridE * bde⟩, ⟨bde, 1⟩], d.toTileDType, false⟩
      let rSrcWd : Expr.Region :=
        ⟨addr `routed_expert_down (effExp.val * (gridH * bdh * (gridE * bde)) + b.by_ * bdh * (gridE * bde) + k0 * bde),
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
            cellOf d (extUp (rt.mStart bt bx + i) ⟨k0 * bde + kk, tile_lt_prod hk0lt hkk⟩) := by
        intro i hi kk hkk
        rw [hm2F _ (fun hc => by have := (mem_cells_space hc).1; simp [rUpSh, rWdSh, dense2_addrAt, fragAddr, sharedAddr] at this),
            hm1R i hi kk hkk]
        have hidx : rSrcUp.addrAt [i, kk] =
            addr `up_logits ((rt.mStart bt bx + i) * (gridE * bde) + (k0 * bde + kk)) := by
          simp only [rSrcUp, rank2_addrAt_eq, addr]; congr 1; ring
        rw [hidx, hglob _ rfl, extRowOf_cell hUp (by dsimp only [gridM, maxRow] at hmStartLe; omega) ⟨k0 * bde + kk, tile_lt_prod hk0lt hkk⟩]
        exact copyCell_triv_fragment cta d _
      have hm2Wd : ∀ j (hj : j < bdh) kk (hkk : kk < bde),
          m2.cell (rWdSh.addrAt [j, kk]) =
            cellOf d (wDown effExp ⟨b.by_ * bdh + j, tile_lt_prod hby hj⟩ ⟨k0 * bde + kk, tile_lt_prod hk0lt hkk⟩) := by
        intro j hj kk hkk
        rw [hm2R j hj kk hkk]
        have hidx : rSrcWd.addrAt [j, kk] =
            addr `routed_expert_down
              (effExp.val * (gridH * bdh * (gridE * bde)) + (b.by_ * bdh + j) * (gridE * bde) + (k0 * bde + kk)) := by
          simp only [rSrcWd, rank2_addrAt_eq, addr]; congr 1; ring
        rw [hidx,
            hm1F _ (fun hc => by have := (mem_cells_space hc).1; simp [rUpSh, addr, fragAddr] at this),
            hglob _ rfl,
            hWd effExp ⟨b.by_ * bdh + j, tile_lt_prod hby hj⟩ ⟨k0 * bde + kk, tile_lt_prod hk0lt hkk⟩]
        exact copyCell_triv_shared cta d _
      have hm3O : ∀ i (hi : i < bt) j (hj : j < bdh),
          m3.cell (fragAddr cta `output_local (i * bdh + j)) =
            ⟨.fp32, some (∑ kt : Fin (k0 + 1), ∑ kk : Fin bde,
              extUp (rt.mStart bt bx + i)
                ⟨kt.val * bde + kk.val, tile_lt_prod (lt_of_lt_of_le kt.isLt (by omega)) kk.isLt⟩ *
              wDown effExp ⟨b.by_ * bdh + j, tile_lt_prod hby hj⟩
                ⟨kt.val * bde + kk.val, tile_lt_prod (lt_of_lt_of_le kt.isLt (by omega)) kk.isLt⟩)⟩ := by
        intro i hi j hj
        have haddrO : rOut.addrAt [i, j] = fragAddr cta `output_local (i * bdh + j) := by
          simp [rOut, dense2_addrAt, fragAddr]
        rw [← haddrO, hm3R i hi j hj]
        have hm2O : m2.cell (rOut.addrAt [i, j]) = mem.cell (fragAddr cta `output_local (i * bdh + j)) := by
          rw [haddrO,
              hm2F _ (fun hc => by have := (mem_cells_space hc).1; simp [rWdSh, fragAddr, sharedAddr] at this),
              hm1F _ (fun hc => by
                have hreg := (mem_cells_space hc).2
                simp only [rUpSh, fragAddr] at hreg
                exact absurd (congrArg VeriTile.Triton.Region.name hreg) VeriTile.TileLang.DSL.atomicName_toString_ne)]
        have hmap : ((List.range bde).map fun kk =>
            wmul (realValue (m2.cell (rUpSh.addrAt [i, kk])))
              (realValue (m2.cell (rWdSh.addrAt [j, kk])))) =
            ((List.range bde).map fun kk =>
              ((if hkk : kk < bde then
                  extUp (rt.mStart bt bx + i) ⟨k0 * bde + kk, tile_lt_prod hk0lt hkk⟩ *
                  wDown effExp ⟨b.by_ * bdh + j, tile_lt_prod hby hj⟩ ⟨k0 * bde + kk, tile_lt_prod hk0lt hkk⟩
                else 0 : ℝ) : WithBot ℝ)) := by
          refine List.map_congr_left fun kk hkk => ?_
          have hlt := List.mem_range.1 hkk
          rw [hm2Up i hi kk hlt, hm2Wd j hj kk hlt, cellOf_realValue, cellOf_realValue]
          simp only [wmul, Option.map₂, hlt, ↓reduceDIte]
          rfl
        rw [hm2O, hO i hi j hj, hmap, list_range_map_some_sum]
        simp only [realValue, accumCell, Fin.sum_univ_castSucc, Fin.val_castSucc, Fin.val_last]
        rw [show ((∑ k : Fin bde, if hkk : k.val < bde then
            extUp (rt.mStart bt bx + i) ⟨k0 * bde + k.val, tile_lt_prod hk0lt hkk⟩ *
            wDown effExp ⟨b.by_ * bdh + j, tile_lt_prod hby hj⟩ ⟨k0 * bde + k.val, tile_lt_prod hk0lt hkk⟩
          else 0 : ℝ) : WithBot ℝ) =
          some (∑ kk : Fin bde,
            extUp (rt.mStart bt bx + i) ⟨k0 * bde + kk.val, tile_lt_prod hk0lt kk.isLt⟩ *
            wDown effExp ⟨b.by_ * bdh + j, tile_lt_prod hby hj⟩ ⟨k0 * bde + kk.val, tile_lt_prod hk0lt kk.isLt⟩) from
          congrArg some (Finset.sum_congr rfl fun kk _ => by simp [kk.isLt])]
        rfl
      -- Step all 3 AST statements in `routedStage2KBody`
      let f0 : Expr.Frame := ⟨mem, (`k, .integer k0) :: preNames, allocFixed, some (Expr.Floats.real .triv)⟩
      have hby1_31 : b.by_ + 1 < 2 ^ 31 :=
        lt_of_le_of_lt (Nat.le_mul_of_pos_right (b.by_ + 1) hg.bdh_pos) hby1bdh31
      have heMs : Expr.eval f0 (.ident `m_start) = .ok (.integer (rt.mStart bt bx)) :=
        eval_ident f0 rfl
      have heMsBt : Expr.eval f0 (.binary .add (.ident `m_start) (.integer bt)) =
          .ok (.integer ((rt.mStart bt bx + bt : Nat) : Int)) := by
        simpa [Int.natCast_add] using eval_add_int f0 heMs (eval_integer f0 hbt31) (by omega) (by omega)
      have heKBde : ∀ m : DistState, Expr.eval { f0 with memory := m } (.binary .mul (.ident `k) (.integer bde)) =
          .ok (.integer ((k0 * bde : Nat) : Int)) := fun m => by
        simpa [Int.natCast_mul] using eval_mul_nat { f0 with memory := m } (eval_ident _ rfl) (eval_integer _ hbde31) hk0bde31
      have heK1 : ∀ m : DistState, Expr.eval { f0 with memory := m } (.binary .add (.ident `k) (.integer 1)) =
          .ok (.integer ((k0 + 1 : Nat) : Int)) := fun m => by
        simpa [Int.natCast_add] using eval_add_int { f0 with memory := m } (eval_ident _ rfl) (eval_integer _ (n := 1) (by omega)) (by omega) (by omega)
      have heK1Bde : ∀ m : DistState, Expr.eval { f0 with memory := m } (.binary .mul (.binary .add (.ident `k) (.integer 1)) (.integer bde)) =
          .ok (.integer (((k0 + 1) * bde : Nat) : Int)) := fun m => by
        simpa [Int.natCast_mul] using eval_mul_nat { f0 with memory := m } (heK1 m) (eval_integer _ hbde31) hk01bde31
      have heByBdh : ∀ m : DistState, Expr.eval { f0 with memory := m } (.binary .mul (.ident `by) (.integer bdh)) =
          .ok (.integer ((b.by_ * bdh : Nat) : Int)) := fun m => by
        simpa [Int.natCast_mul] using
          eval_mul_nat { f0 with memory := m } (eval_ident _ rfl) (eval_integer _ hbdh31) hbybdh31
      have heBy1 : ∀ m : DistState, Expr.eval { f0 with memory := m } (.binary .add (.ident `by) (.integer 1)) =
          .ok (.integer ((b.by_ + 1 : Nat) : Int)) := fun m => by
        simpa [Int.natCast_add] using
          eval_add_int { f0 with memory := m } (eval_ident _ rfl) (eval_integer _ (n := 1) (by omega)) (by omega) (by omega)
      have heBy1Bdh : ∀ m : DistState, Expr.eval { f0 with memory := m } (.binary .mul (.binary .add (.ident `by) (.integer 1)) (.integer bdh)) =
          .ok (.integer (((b.by_ + 1) * bdh : Nat) : Int)) := fun m => by
        simpa [Int.natCast_mul] using eval_mul_nat { f0 with memory := m } (heBy1 m) (eval_integer _ hbdh31) hby1bdh31
      have heExp : Expr.eval { f0 with memory := m1 } (routedStage1ExpertExpr wrongExpert) = .ok (.integer effExp.val) := by
        cases wrongExpert
        · exact eval_ident _ rfl
        · exact eval_integer _ (n := 0) (by omega)
      have hbody : execStmts .triv cta dimEnv ⟨f0, allocShapes⟩
          (routedStage2KBody (routedStage1ExpertExpr wrongExpert) bt bdh bde) =
          .ok ⟨{ f0 with memory := m3 }, allocShapes⟩ := by
        simp only [routedStage2KBody, execStmts, execStmt, bind, Except.bind]
        rw [execInvoke_copy_slice2d_load .triv cta _ `up_logits `up_logits_shared _ _ _ _
              (rt.mStart bt bx) (rt.mStart bt bx + bt) (k0 * bde) ((k0 + 1) * bde)
              bt bde groupSum (gridE * bde) rGUp rUpSh m1
              rfl rfl rfl heMs heMsBt (heKBde mem) (heK1Bde mem)
              (Nat.le_add_right _ _) (Nat.mul_le_mul_right bde (Nat.le_succ k0))
              (Nat.add_sub_cancel_left _ _) (by rw [Nat.add_mul, Nat.one_mul, Nat.add_sub_cancel_left])
              (by simpa [rGUp, rSrcUp, addr] using hm1)]
        dsimp only
        rw [execInvoke_copy_slice3d_load .triv cta _ `routed_expert_down `routed_expert_down_shared _ _ _ _ _
              effExp.val (b.by_ * bdh) ((b.by_ + 1) * bdh) (k0 * bde) ((k0 + 1) * bde)
              bdh bde nExperts (gridH * bdh) (gridE * bde) rGWd rWdSh m2
              rfl rfl rfl heExp effExp.isLt (heByBdh m1) (heBy1Bdh m1) (heKBde m1) (heK1Bde m1)
              (Nat.mul_le_mul_right bdh (Nat.le_succ b.by_)) (Nat.mul_le_mul_right bde (Nat.le_succ k0))
              (by rw [Nat.add_mul, Nat.one_mul, Nat.add_sub_cancel_left])
              (by rw [Nat.add_mul, Nat.one_mul, Nat.add_sub_cancel_left])
              (by simpa [rGWd, rSrcWd, addr] using hm2)]
        dsimp only
        rw [execInvoke_gemm_transB_ok .triv cta _ `up_logits_shared `routed_expert_down_shared `output_local
              rUpSh rWdSh rOut [bt, bde] [bdh, bde] [bt, bdh] m3 rfl rfl rfl rfl rfl rfl hm3]
      obtain ⟨efFinal, hfinal, hnF, hflF, hglobF, hOF⟩ := ih (k0 + 1) (by omega) m3 hglob3 hm3O
      refine ⟨efFinal, ?_, hnF, hflF, hglobF, hOF⟩
      simp only [execLoopRange, hk031, ↓reduceIte, bind, Except.bind]
      change (do let efAfter ← execStmts .triv cta dimEnv ⟨f0, allocShapes⟩
                   (routedStage2KBody (routedStage1ExpertExpr wrongExpert) bt bdh bde)
                 let efRestored : ExecFrame := ⟨{ efAfter.frame with names := preNames, fixed := allocFixed }, allocShapes⟩
                 execLoopRange `k
                   (execStmts .triv cta dimEnv · (routedStage2KBody (routedStage1ExpertExpr wrongExpert) bt bdh bde))
                   r (k0 + 1) efRestored) = .ok efFinal
      rw [hbody]; exact hfinal
  -- Instantiate K-loop from `σ1`
  have hglob1 : ∀ p : Addr, p.space = .global 0 → σ1.cell p = σ.cell p := fun p hp =>
    hclr1F p (fun hc => by have := (mem_cells_space hc).1; rw [hp] at this; cases this)
  have hO0 : ∀ i (hi : i < bt) j (hj : j < bdh),
      σ1.cell (fragAddr cta `output_local (i * bdh + j)) =
        ⟨.fp32, some (∑ kt : Fin 0, ∑ kk : Fin bde,
          extUp (rt.mStart bt bx + i) ⟨kt.val * bde + kk.val, tile_lt_prod (lt_of_lt_of_le kt.isLt (Nat.zero_le _)) kk.isLt⟩ *
          wDown effExp ⟨b.by_ * bdh + j, tile_lt_prod hby hj⟩ ⟨kt.val * bde + kk.val, tile_lt_prod (lt_of_lt_of_le kt.isLt (Nat.zero_le _)) kk.isLt⟩)⟩ := by
    intro i hi j hj
    have hmem : fragAddr cta `output_local (i * bdh + j) ∈ rOut.cells := by
      have hax : rOut.axes = [⟨bt, bdh⟩, ⟨bdh, 1⟩] := by simp [rOut, denseAxes]
      have := mem_cells_rank2 hax hi hj
      simpa [rOut, dense2_addrAt, fragAddr] using this
    simpa [rOut, BlockState.defaultCarrier, MemCell.of] using hclr1R _ hmem
  obtain ⟨efK, hefK, hnamesK, hflK, hglobK, hOK⟩ :=
    hKLoop gridE 0 (Nat.zero_add gridE) σ1 hglob1 hO0
  -- Execute row-guarded (weighted / unweighted) store `T.Parallel`
  let storeVals : Nat → Nat → ℝ := fun i j =>
    if hj : j < bdh then expertStage2Spec (extUp (rt.mStart bt bx + i)) (wDown effExp) ⟨b.by_ * bdh + j, tile_lt_prod hby hj⟩ else 0
  let rowWgts : Nat → ℝ := fun i =>
    if hi : i < rt.actualRows bt bx then rwgts ⟨rt.mStart bt bx + i, (hv.row_in_expert_slice bx hi).2.2⟩ else 0
  obtain ⟨efS, hefS, _, hwS, hfS⟩ :=
    execParallel2D_routedStage2Store_list cta dimEnv groupSum gridH bt bdh b.by_
      (rt.mStart bt bx) (rt.actualRows bt bx) d weighted hby hbt31 hbdh31 hbybdh31 hdhid31
      (fun i hi => (hv.row_in_expert_slice bx hi).2.2) hgs31
      storeVals rowWgts (indices [bt, bdh]) efK hflK
      (by rw [hnamesK]; rfl) (by rw [hnamesK]; rfl) (by rw [hnamesK]; rfl)
      (by rw [hnamesK]; rfl) (by rw [hnamesK]; rfl) (by rw [hnamesK]; rfl)
      (indices_nodup [bt, bdh])
      (fun x hx => by
        rw [mem_indices] at hx
        rcases x with _ | ⟨i, _ | ⟨j, _ | _⟩⟩ <;> simp [inBounds] at hx
        exact ⟨i, j, rfl, hx.1, hx.2⟩)
      (fun i j hm => by
        rw [mem_indices] at hm; simp [inBounds] at hm
        simpa [storeVals, hm.2] using hOK i hm.1 j hm.2)
      (fun i hi => by
        rw [hglobK _ rfl]
        simpa [rowWgts, hi] using hRw ⟨rt.mStart bt bx + i, (hv.row_in_expert_slice bx hi).2.2⟩)
  -- Assemble full `execProgramCta`
  refine ⟨efS.frame.memory, ?_, ?_, ?_⟩
  · unfold execProgramCta
    have hacc : (routedStage2Prog wrongExpert weighted).accepted = true := by
      cases wrongExpert
      · cases weighted
        · exact moeForwardRoutedStage2UnweightedProgram_accepted
        · exact moeForwardRoutedStage2Program_accepted
      · exact moeForwardRoutedStage2WrongExpertProgram_accepted
    rw [hacc]
    obtain ⟨bp, outer, prelude, prim, ret, hbind, hdef, hparams, hbodyEq⟩ :=
      routedStage2_bind_prim wrongExpert weighted hvalid d groupSum nExperts bt bdh bde th ns
    rw [hbind]
    have hceilH : moeCeilDiv (gridH * bdh) bdh = gridH := moeCeilDiv_mul_right hg.bdh_pos
    have hceilE : moeCeilDiv (gridE * bde) bde = gridE := moeCeilDiv_mul_right hg.bde_pos
    have hdtVal : evalTileDType d.toValue = .ok (d.toTileDType, false) := by cases d <;> rfl
    have hfp32Val : evalTileDType (.ident `T.float32) = .ok (.fp32, false) := rfl
    have hint32Val : evalTileDType (.ident `T.int32) = .ok (.int, false) := rfl
    have hlkDH : List.lookup `dhidden dimEnv = some (gridH * bdh) := rfl
    have hlkDE : List.lookup `dexpert dimEnv = some (gridE * bde) := rfl
    have hlkNE : List.lookup `n_routed_experts dimEnv = some nExperts := rfl
    have hmEval : evalNatVal dimEnv (mExpr groupSum nExperts bt) = .ok gridM := by
      simp [mExpr, evalNatVal, hg.bt_pos, gridM, routedGridM, bind, Except.bind, pure, Except.pure]
    have hbuildParams : buildGlobalParams dimEnv
        [ Parameter.tensor `up_logits (.tuple [.integer groupSum, .ident `dexpert]) d.toValue,
          Parameter.tensor `routed_expert_down (.tuple [.ident `n_routed_experts, .ident `dhidden, .ident `dexpert]) d.toValue,
          Parameter.tensor `routed_expert_weights (.integer groupSum) d.toValue,
          Parameter.tensor `group_sizes (.ident `n_routed_experts) (.ident `T.int32),
          Parameter.tensor `group_offsets (.ident `n_routed_experts) (.ident `T.int32),
          Parameter.tensor `group_padded_offsets (.ident `n_routed_experts) (.ident `T.int32),
          Parameter.tensor `group_idx_for_bx (.tuple [mExpr groupSum nExperts bt]) (.ident `T.int32),
          Parameter.tensor `output (.tuple [.integer groupSum, .ident `dhidden]) d.toValue ] =
        .ok [ (`up_logits, .region rGUp), (`routed_expert_down, .region rGWd), (`routed_expert_weights, .region rGRw),
              (`group_sizes, .region rGGs), (`group_offsets, .region rGGo),
              (`group_padded_offsets, .region rGGp), (`group_idx_for_bx, .region rGGi),
              (`output, .region rGOut) ] := by
      simp [buildGlobalParams, evalShape, evalNatVal, hmEval, hlkDH, hlkDE, hlkNE, hdtVal, hint32Val,
        rGUp, rGWd, rGRw, rGGs, rGGo, rGGp, rGGi, rGOut, bind, Except.bind, pure, Except.pure]
    have hdimMap : List.mapM (fun x : Name × Nat =>
        if x.2 < 2 ^ 31 then Except.ok (x.1, Expr.Scalar.integer ↑x.2)
        else Except.error (toString "dimension " ++ toString x.1 ++ toString " exceeds signed int32"))
        dimEnv =
        (Except.ok [ (`dhidden, .integer ((gridH * bdh : Nat) : Int)),
                     (`dexpert, .integer ((gridE * bde : Nat) : Int)),
                     (`n_routed_experts, .integer nExperts) ] : Except String (List (Name × Expr.Scalar))) := by
      have h1 : gridH * bdh < 2 ^ 31 := by have := hg.dhidden_lt; omega
      have h2 : gridE * bde < 2 ^ 31 := by have := hg.dexpert_lt; omega
      have h3 : nExperts < 2 ^ 31 := by have := hg.nExperts_lt; omega
      simp only [dimEnv, routedDimEnv, List.mapM_cons, List.mapM_nil,
        h1, h2, h3, ↓reduceIte, bind, Except.bind, pure, Except.pure]
    have hpreExec := routedPrelude_exec cta dimEnv nExperts groupSum bt gridM rt hv bx
      hg.nExperts_lt hspan
      ⟨{ memory := σ,
         names := (`output_local, .region rOut) :: (`routed_expert_down_shared, .region rWdSh) ::
           (`up_logits_shared, .region rUpSh) :: (`bx, .integer b.bx) :: (`by, .integer b.by_) ::
           (`up_logits, .region rGUp) :: (`routed_expert_down, .region rGWd) :: (`routed_expert_weights, .region rGRw) ::
           (`group_sizes, .region rGGs) :: (`group_offsets, .region rGGo) ::
           (`group_padded_offsets, .region rGGp) :: (`group_idx_for_bx, .region rGGi) ::
           (`output, .region rGOut) ::
           [ (`dhidden, .integer ((gridH * bdh : Nat) : Int)),
             (`dexpert, .integer ((gridE * bde : Nat) : Int)),
             (`n_routed_experts, .integer nExperts) ],
         fixed := allocFixed,
         floats := some (Expr.Floats.real .triv) }, allocShapes⟩
      hRT rfl rfl rfl rfl rfl (by simp [allocFixed]) (by simp [allocFixed]) (by simp [allocFixed])
      (by simp [allocFixed]) (by simp [allocFixed])
      rfl rfl rfl rfl rfl
    have hsplit : ∀ (ef0 : ExecFrame) (s1 s2 : List Statement),
        execStmts .triv cta dimEnv ef0 (s1 ++ s2) =
          (execStmts .triv cta dimEnv ef0 s1 >>= fun ef1 => execStmts .triv cta dimEnv ef1 s2) := by
      intro ef0 s1 s2
      induction s1 generalizing ef0 with
      | nil => simp [execStmts, bind, Except.bind]
      | cons a as ih =>
        simp only [List.cons_append, execStmts, bind, Except.bind]
        cases execStmt .triv cta dimEnv ef0 a <;> simp [ih, bind, Except.bind]
    dsimp only [dimEnv, gridM] at hmEval hlkDH hlkDE hlkNE hbuildParams hdimMap hbx
    simp only [hdef, hbodyEq, hparams, routedStage2BoundBody,
      posArgs, List.filterMap, evalNatVal, hmEval, hlkDH,
      hg.bdh_pos, hceilH, hbx, hby, hbz, hbx31, hby31,
      hbuildParams, hdimMap,
      decide_true, Bool.and_self, ↓reduceIte, beq_self_eq_true,
      bind, Except.bind, pure, Except.pure, List.cons_append, List.nil_append, List.map]
    simp only [execStmts, execStmt, bind, Except.bind]
    rw [execAlloc_2d _ _ _ `up_logits_shared false bt bde d.toValue d.toTileDType false hdtVal]; dsimp only
    rw [execAlloc_2d _ _ _ `routed_expert_down_shared true bdh bde d.toValue d.toTileDType false hdtVal]; dsimp only
    rw [execAlloc_2d _ _ _ `output_local false bt bdh (.ident `T.float32) .fp32 false hfp32Val]; dsimp only
    rw [execInvoke_swizzle10]; dsimp only
    simp only [Bool.false_eq_true, ↓reduceIte]
    change (do
      let ef1 ← execStmts .triv cta dimEnv
        ⟨{ memory := σ,
           names := (`output_local, .region rOut) :: (`routed_expert_down_shared, .region rWdSh) ::
             (`up_logits_shared, .region rUpSh) :: (`bx, .integer b.bx) :: (`by, .integer b.by_) ::
             (`up_logits, .region rGUp) :: (`routed_expert_down, .region rGWd) :: (`routed_expert_weights, .region rGRw) ::
             (`group_sizes, .region rGGs) :: (`group_offsets, .region rGGo) ::
             (`group_padded_offsets, .region rGGp) :: (`group_idx_for_bx, .region rGGi) ::
             (`output, .region rGOut) ::
             [ (`dhidden, .integer ((gridH * bdh : Nat) : Int)),
               (`dexpert, .integer ((gridE * bde : Nat) : Int)),
               (`n_routed_experts, .integer nExperts) ],
           fixed := allocFixed,
           floats := some (Expr.Floats.real .triv) }, allocShapes⟩
        (routedPrelude bt ++
          ([ .invoke `T.clear [.pos (.ident `output_local)],
             .loop [`k] `T.Pipelined
               [.pos (.call `T.ceildiv [.pos (.ident `dexpert), .pos (.integer bde)]),
                .keyword `num_stages (.integer ns)]
               (routedStage2KBody (routedStage1ExpertExpr wrongExpert) bt bdh bde),
             .loop [`i, `j] `T.Parallel [.pos (.integer bt), .pos (.integer bdh)] (routedStage2StoreBody bdh weighted) ] : List Statement))
      pure ef1.frame.memory) = .ok efS.frame.memory
    rw [hsplit, hpreExec]
    dsimp only [bind, Except.bind]
    simp only [execStmts, execStmt, bind, Except.bind]
    rw [execInvoke_clear_ok .triv cta _ `output_local rOut σ1 rfl hclr1]; dsimp only
    have hlkDE' : List.lookup `dexpert dimEnv = some (gridE * bde) := rfl
    simp only [posArgs, findKwArg, List.filterMap, List.findSome?,
      List.getElem?_cons_zero, beq_self_eq_true, evalNatVal, hlkDE',
      hg.bde_pos, hceilE, ↓reduceIte, bind, Except.bind, pure, Except.pure]
    rw [show execLoopRange `k
        (fun x => execStmts .triv cta dimEnv x
          (routedStage2KBody (routedStage1ExpertExpr wrongExpert) bt bdh bde))
        gridE 0 _ = .ok efK from hefK]
    dsimp only
    rw [show execParallel2D `i `j
        (fun x => execStmts .triv cta dimEnv x (routedStage2StoreBody bdh weighted))
        (indices [bt, bdh]) efK = .ok efS from hefS]
  · intro i hi j
    dsimp only
    have hiBt : i < bt := Nat.lt_of_lt_of_le hi (Nat.min_le_left _ _)
    have hmem : [i, j.val] ∈ indices [bt, bdh] := mem_indices.2 (by simp [inBounds, hiBt, j.isLt])
    rw [hwS i j.val hmem hi]
    have hrow : rt.mStart bt bx + i < groupSum := (hv.row_in_expert_slice bx hi).2.2
    have hExt : extUp (rt.mStart bt bx + i) = upLogits ⟨rt.mStart bt bx + i, hrow⟩ := by
      funext c; exact extRowOf_lt hUp hrow c
    simp only [storeVals, rowWgts, hi, j.isLt, ↓reduceDIte, hExt]
  · intro p hnot hp
    rw [hfS p (fun i j hmem hi hEq => by
      rw [mem_indices] at hmem; simp [inBounds] at hmem
      exact hnot hp ⟨by rw [hEq]; rfl, i, hi, j, hmem.2, congrArg Addr.offset hEq⟩),
      hglobK p hp]

/-- Unified whole-grid swizzled (`T.use_swizzle(10)`) evaluation of `routedStage2Prog wrongExpert weighted`. -/
theorem routedStage2_grid_swizzled_eval (wrongExpert weighted : Bool)
    (hvalid : wrongExpert = true → weighted = true)
    (nExperts groupSum gridH gridE bt bdh bde th ns : Nat) (d : MoEDType)
    (hg : RoutedGeometry nExperts groupSum gridH gridE bt bdh bde)
    (rt : RoutingTable nExperts (routedGridM groupSum nExperts bt))
    (hv : ValidRouting rt groupSum bt)
    (upLogits : Fin groupSum → Fin (gridE * bde) → ℝ)
    (wDown : Fin nExperts → Fin (gridH * bdh) → Fin (gridE * bde) → ℝ)
    (rwgts : Fin groupSum → ℝ)
    (σ : DistState)
    (hRT : LoadedRoutingTable rt σ)
    (hUp : LoadedRoutedRows `up_logits groupSum (gridE * bde)
      (routedGridM groupSum nExperts bt * bt + groupSum + bt) d upLogits σ)
    (hWd : LoadedRoutedWeight3D `routed_expert_down nExperts (gridH * bdh) (gridE * bde) d wDown σ)
    (hRw : LoadedRoutedExpertWeights groupSum d rwgts σ) :
    ∃ σ',
      execProgramGridSwizzled .triv (routedStage2Prog wrongExpert weighted)
        (routedBindings d groupSum nExperts bt bdh bde th ns)
        (routedDimEnv (gridH * bdh) (gridE * bde) nExperts)
        ⟨routedGridM groupSum nExperts bt, gridH, 1⟩ σ = .ok σ' ∧
      (∀ (r : Fin groupSum) (h : Fin (gridH * bdh)),
        let effExp : Fin nExperts := if wrongExpert then ⟨0, hg.nExperts_pos⟩ else hv.expertOfRow r
        let base := expertStage2Spec (upLogits r) (wDown effExp) h
        σ'.cell (addr `output (r.val * (gridH * bdh) + h.val)) =
          cellOf d (if weighted then base * rwgts r else base)) ∧
      (∀ (name : Name) (off : Nat),
        (name.toString ≠ (`output).toString ∨ groupSum * (gridH * bdh) ≤ off) →
        σ'.cell (addr name off) = σ.cell (addr name off)) := by
  let gridM := routedGridM groupSum nExperts bt
  let grid : GridDim := ⟨gridM, gridH, 1⟩
  have hgridMPos : 0 < gridM := by unfold gridM routedGridM; have := hg.nExperts_pos; omega
  have hdhPos : 0 < gridH * bdh := Nat.mul_pos hg.gridH_pos hg.bdh_pos
  let writes : BlockIdx → Addr → Prop := fun b p =>
    p.space = .global 0 ∧ p.region = ⟨(`output).toString⟩ ∧
    ∃ (hbx : b.bx < gridM), ∃ i < rt.actualRows bt ⟨b.bx, hbx⟩, ∃ j < bdh,
      p.offset = (rt.mStart bt ⟨b.bx, hbx⟩ + i) * (gridH * bdh) + (b.by_ * bdh + j)
  let outVal : BlockIdx → Addr → MemCell := fun _ p =>
    if h1 : p.offset / (gridH * bdh) < groupSum then
      let r : Fin groupSum := ⟨p.offset / (gridH * bdh), h1⟩
      let h : Fin (gridH * bdh) := ⟨p.offset % (gridH * bdh), Nat.mod_lt _ hdhPos⟩
      let effExp : Fin nExperts := if wrongExpert then ⟨0, hg.nExperts_pos⟩ else hv.expertOfRow r
      let base := expertStage2Spec (upLogits r) (wDown effExp) h
      cellOf d (if weighted then base * rwgts r else base)
    else cellOf d 0
  let Inv : DistState → Prop := fun s =>
    LoadedRoutingTable rt s ∧
    LoadedRoutedRows `up_logits groupSum (gridE * bde) (gridM * bt + groupSum + bt) d upLogits s ∧
    LoadedRoutedWeight3D `routed_expert_down nExperts (gridH * bdh) (gridE * bde) d wDown s ∧
    LoadedRoutedExpertWeights groupSum d rwgts s
  have hcta : ∀ b, grid.InBounds b → ∀ s, Inv s →
      ∃ s', execProgramCta .triv (routedStage2Prog wrongExpert weighted)
          (routedBindings d groupSum nExperts bt bdh bde th ns)
          (routedDimEnv (gridH * bdh) (gridE * bde) nExperts) grid b s = .ok s' ∧
        Inv s' ∧
        (∀ p, writes b p → s'.cell p = outVal b p) ∧
        (∀ p, ¬ writes b p → p.space = .global 0 → s'.cell p = s.cell p) := by
    intro b hb s ⟨hsRT, hsUp, hsWd, hsRw⟩
    have hcta2 :=
      routedStage2_cta_eval wrongExpert weighted hvalid nExperts groupSum gridH gridE bt bdh bde th ns d
        hg rt hv upLogits wDown rwgts b hb s hsRT hsUp hsWd hsRw
    dsimp only at hcta2
    obtain ⟨s', hrun, hwrite, hframe⟩ := hcta2
    have hpresOther : ∀ (name : Name) (off : Nat), name.toString ≠ (`output).toString →
        s'.cell (addr name off) = s.cell (addr name off) := fun name off hne =>
      hframe (addr name off) (fun _ hc => hne (congrArg VeriTile.Triton.Region.name hc.1)) rfl
    refine ⟨s', hrun, ⟨?_, ?_, ?_, ?_⟩, ?_, ?_⟩
    · exact ⟨fun g => by rw [hpresOther _ _ VeriTile.TileLang.DSL.atomicName_toString_ne]; exact hsRT.1 g,
             fun g => by rw [hpresOther _ _ VeriTile.TileLang.DSL.atomicName_toString_ne]; exact hsRT.2.1 g,
             fun g => by rw [hpresOther _ _ VeriTile.TileLang.DSL.atomicName_toString_ne]; exact hsRT.2.2.1 g,
             fun bx => by rw [hpresOther _ _ VeriTile.TileLang.DSL.atomicName_toString_ne]; exact hsRT.2.2.2 bx⟩
    · exact ⟨fun r c => by rw [hpresOther _ _ VeriTile.TileLang.DSL.atomicName_toString_ne]; exact hsUp.1 r c,
             fun r c h1 h2 => by rw [hpresOther _ _ VeriTile.TileLang.DSL.atomicName_toString_ne]; exact hsUp.2 r c h1 h2⟩
    · intro g r c; rw [hpresOther _ _ VeriTile.TileLang.DSL.atomicName_toString_ne]; exact hsWd g r c
    · intro r; rw [hpresOther _ _ VeriTile.TileLang.DSL.atomicName_toString_ne]; exact hsRw r
    · intro p ⟨hpS, hpR, hbx', i, hi, j, hj, hpO⟩
      have hpEq : p = addr `output ((rt.mStart bt ⟨b.bx, hbx'⟩ + i) * (gridH * bdh) + (b.by_ * bdh + j)) := by
        cases p; simp only [addr] at *; subst hpS hpR hpO; rfl
      rw [hpEq, hwrite i hi ⟨j, hj⟩]
      have hrow : rt.mStart bt ⟨b.bx, hbx'⟩ + i < groupSum := (hv.row_in_expert_slice ⟨b.bx, hbx'⟩ hi).2.2
      have hcol : b.by_ * bdh + j < gridH * bdh := tile_lt_prod hb.2.1 hj
      have hdiv : ((rt.mStart bt ⟨b.bx, hbx'⟩ + i) * (gridH * bdh) + (b.by_ * bdh + j)) / (gridH * bdh) =
          rt.mStart bt ⟨b.bx, hbx'⟩ + i := by
        rw [Nat.mul_comm, Nat.mul_add_div hdhPos, Nat.div_eq_of_lt hcol, Nat.add_zero]
      have hmod : ((rt.mStart bt ⟨b.bx, hbx'⟩ + i) * (gridH * bdh) + (b.by_ * bdh + j)) % (gridH * bdh) =
          b.by_ * bdh + j := by
        rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hcol]
      dsimp only [outVal, addr]
      simp only [hdiv, hmod, hrow, ↓reduceDIte]
      cases wrongExpert
      · simp only [Bool.false_eq_true, ↓reduceIte]
        rw [hv.expertOfRow_mStart_add ⟨b.bx, hbx'⟩ hi]
      · rfl
    · intro p hnw hpS
      refine hframe p ?_ hpS
      intro _ h
      rcases h with ⟨hreg, i, hi, j, hj, hoff⟩
      exact hnw ⟨hpS, hreg, hb.1, i, hi, j, hj, hoff⟩
  have hdisj : ∀ b₁ b₂, grid.InBounds b₁ → grid.InBounds b₂ → b₁ ≠ b₂ →
      ∀ p, writes b₁ p → ¬ writes b₂ p := by
    intro b₁ b₂ hb₁ hb₂ hne p ⟨_, _, hbx1, i₁, hi₁, j₁, hj₁, ho₁⟩ ⟨_, _, hbx2, i₂, hi₂, j₂, hj₂, ho₂⟩
    have hoff : (rt.mStart bt ⟨b₁.bx, hbx1⟩ + i₁) * (gridH * bdh) + (b₁.by_ * bdh + j₁) =
        (rt.mStart bt ⟨b₂.bx, hbx2⟩ + i₂) * (gridH * bdh) + (b₂.by_ * bdh + j₂) := ho₁.symm.trans ho₂
    have hc1 : b₁.by_ * bdh + j₁ < gridH * bdh := tile_lt_prod hb₁.2.1 hj₁
    have hc2 : b₂.by_ * bdh + j₂ < gridH * bdh := tile_lt_prod hb₂.2.1 hj₂
    have hdiv1 : ((rt.mStart bt ⟨b₁.bx, hbx1⟩ + i₁) * (gridH * bdh) + (b₁.by_ * bdh + j₁)) / (gridH * bdh) =
        rt.mStart bt ⟨b₁.bx, hbx1⟩ + i₁ := by
      rw [Nat.mul_comm, Nat.mul_add_div hdhPos, Nat.div_eq_of_lt hc1, Nat.add_zero]
    have hdiv2 : ((rt.mStart bt ⟨b₂.bx, hbx2⟩ + i₂) * (gridH * bdh) + (b₂.by_ * bdh + j₂)) / (gridH * bdh) =
        rt.mStart bt ⟨b₂.bx, hbx2⟩ + i₂ := by
      rw [Nat.mul_comm, Nat.mul_add_div hdhPos, Nat.div_eq_of_lt hc2, Nat.add_zero]
    have hmod1 : ((rt.mStart bt ⟨b₁.bx, hbx1⟩ + i₁) * (gridH * bdh) + (b₁.by_ * bdh + j₁)) % (gridH * bdh) =
        b₁.by_ * bdh + j₁ := by
      rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hc1]
    have hmod2 : ((rt.mStart bt ⟨b₂.bx, hbx2⟩ + i₂) * (gridH * bdh) + (b₂.by_ * bdh + j₂)) % (gridH * bdh) =
        b₂.by_ * bdh + j₂ := by
      rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hc2]
    have hrowEq : rt.mStart bt ⟨b₁.bx, hbx1⟩ + i₁ = rt.mStart bt ⟨b₂.bx, hbx2⟩ + i₂ := by
      have := congrArg (· / (gridH * bdh)) hoff; dsimp only at this; rwa [hdiv1, hdiv2] at this
    have hcolEq : b₁.by_ * bdh + j₁ = b₂.by_ * bdh + j₂ := by
      have := congrArg (· % (gridH * bdh)) hoff; dsimp only at this; rwa [hmod1, hmod2] at this
    have hbxEq : b₁.bx = b₂.bx := by
      by_contra hbxNe
      exact hv.disjoint_rows (fun h => hbxNe (congrArg Fin.val h)) hi₁ hi₂ hrowEq
    have hbyEq : b₁.by_ = b₂.by_ := by
      have h1 : (b₁.by_ * bdh + j₁) / bdh = b₁.by_ := by
        rw [Nat.mul_comm, Nat.mul_add_div hg.bdh_pos, Nat.div_eq_of_lt hj₁, Nat.add_zero]
      have h2 : (b₂.by_ * bdh + j₂) / bdh = b₂.by_ := by
        rw [Nat.mul_comm, Nat.mul_add_div hg.bdh_pos, Nat.div_eq_of_lt hj₂, Nat.add_zero]
      have := congrArg (· / bdh) hcolEq; dsimp only at this; rwa [h1, h2] at this
    have hbzEq : b₁.bz = b₂.bz := by
      have h1 := hb₁.2.2; have h2 := hb₂.2.2; dsimp only [grid] at h1 h2; omega
    cases b₁; cases b₂; simp at hbxEq hbyEq hbzEq; exact hne (by subst hbxEq hbyEq hbzEq; rfl)
  have hperm := UseSwizzle.swizzledBlocks_perm (cfg := ⟨10, .row, true⟩) (g := grid)
    ⟨hgridMPos, hg.gridH_pos, Nat.zero_lt_one⟩ (by decide)
  have hnd : (swizzledBlocks ⟨10, .row, true⟩ grid).Nodup := hperm.nodup_iff.mpr (UseSwizzle.gridBlocks_nodup grid)
  have hin : ∀ b ∈ swizzledBlocks ⟨10, .row, true⟩ grid, grid.InBounds b := fun b hb =>
    UseSwizzle.mem_gridBlocks.mp (hperm.subset hb)
  have hfold : ∀ (bs : List BlockIdx), (∀ b ∈ bs, grid.InBounds b) → bs.Nodup →
      ∀ s₀, Inv s₀ →
        ∃ s', execProgramGrid .triv (routedStage2Prog wrongExpert weighted)
            (routedBindings d groupSum nExperts bt bdh bde th ns)
            (routedDimEnv (gridH * bdh) (gridE * bde) nExperts) grid bs s₀ = .ok s' ∧
          Inv s' ∧
          (∀ b ∈ bs, ∀ p, writes b p → s'.cell p = outVal b p) ∧
          (∀ p, p.space = .global 0 → (∀ b ∈ bs, ¬ writes b p) → s'.cell p = s₀.cell p) := by
    intro bs
    induction bs with
    | nil => intro _ _ s₀ hI; exact ⟨s₀, rfl, hI, (fun _ h => nomatch h), (fun _ _ _ => rfl)⟩
    | cons b rest ih =>
      intro hInB hndB s₀ hI₀
      rw [List.nodup_cons] at hndB
      have hbIn : grid.InBounds b := hInB b List.mem_cons_self
      obtain ⟨s₁, hr₁, hI₁, hw₁, hf₁⟩ := hcta b hbIn s₀ hI₀
      obtain ⟨s₂, hr₂, hI₂, hw₂, hf₂⟩ :=
        ih (fun x hx => hInB x (List.mem_cons_of_mem _ hx)) hndB.2 s₁ hI₁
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
  obtain ⟨σ', hrun, _, hw, hf⟩ := hfold _ hin hnd σ ⟨hRT, hUp, hWd, hRw⟩
  refine ⟨σ', ?_, ?_, ?_⟩
  · unfold execProgramGridSwizzled
    have hext : extractProgramSwizzle (routedStage2Prog wrongExpert weighted) = .ok ⟨10, .row, true⟩ := by
      cases wrongExpert
      · cases weighted
        · exact routedStage2Unweighted_extractSwizzle
        · exact routedStage2_extractSwizzle
      · exact routedStage2WrongExpert_extractSwizzle
    have hgm : 0 < routedGridM groupSum nExperts bt := hgridMPos
    simp only [bind, Except.bind, hext, hgm, hg.gridH_pos, decide_true, Bool.and_self]
    exact hrun
  · intro r h
    obtain ⟨bx, i, _, hi, hrowEq⟩ := hv.covers_row r
    let b : BlockIdx := ⟨bx.val, h.val / bdh, 0⟩
    have hbIn : grid.InBounds b :=
      ⟨bx.isLt, Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq h.isLt (Nat.mul_comm gridH bdh)), Nat.zero_lt_one⟩
    have hbMem : b ∈ swizzledBlocks ⟨10, .row, true⟩ grid :=
      hperm.symm.subset (UseSwizzle.mem_gridBlocks.mpr hbIn)
    have hdivH : b.by_ * bdh + h.val % bdh = h.val := by
      simp only [b]; rw [Nat.mul_comm]; exact Nat.div_add_mod h.val bdh
    have hwp : writes b (addr `output (r.val * (gridH * bdh) + h.val)) :=
      ⟨rfl, rfl, bx.isLt, i, hi, h.val % bdh, Nat.mod_lt _ hg.bdh_pos,
       by dsimp only [addr]; rw [hrowEq, hdivH]⟩
    have hcell := hw b hbMem _ hwp
    have hdiv : (r.val * (gridH * bdh) + h.val) / (gridH * bdh) = r.val := by
      rw [Nat.mul_comm, Nat.mul_add_div hdhPos, Nat.div_eq_of_lt h.isLt, Nat.add_zero]
    have hmod : (r.val * (gridH * bdh) + h.val) % (gridH * bdh) = h.val := by
      rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt h.isLt]
    dsimp only [outVal, addr] at hcell
    simp only [hdiv, hmod, r.isLt, ↓reduceDIte] at hcell
    exact hcell
  · intro name off hcond
    refine hf (addr name off) rfl (fun b hbMem ⟨_, hreg, hbx', i, hi, j, hj, hoff⟩ => ?_)
    rcases hcond with hne | hge
    · exact hne (congrArg VeriTile.Triton.Region.name hreg)
    · have hrow : rt.mStart bt ⟨b.bx, hbx'⟩ + i < groupSum := (hv.row_in_expert_slice ⟨b.bx, hbx'⟩ hi).2.2
      have hcol : b.by_ * bdh + j < gridH * bdh := tile_lt_prod (hin b hbMem).2.1 hj
      have hlt : (rt.mStart bt ⟨b.bx, hbx'⟩ + i) * (gridH * bdh) + (b.by_ * bdh + j) <
          groupSum * (gridH * bdh) := tile_lt_prod hrow hcol
      dsimp only [addr] at hoff
      omega

/-- Whole-grid swizzled (`T.use_swizzle(10)`) correctness of `moeForwardRoutedStage2Program`
from `Kernels.lean` against `Contract.routedMoEStage2Spec`. -/
theorem routedStage2_grid_swizzled_correct
    (nExperts groupSum gridH gridE bt bdh bde th ns : Nat) (d : MoEDType)
    (hg : RoutedGeometry nExperts groupSum gridH gridE bt bdh bde)
    (rt : RoutingTable nExperts (routedGridM groupSum nExperts bt))
    (hv : ValidRouting rt groupSum bt)
    (upLogits : Fin groupSum → Fin (gridE * bde) → ℝ)
    (wDown : Fin nExperts → Fin (gridH * bdh) → Fin (gridE * bde) → ℝ)
    (rwgts : Fin groupSum → ℝ)
    (σ : DistState)
    (hRT : LoadedRoutingTable rt σ)
    (hUp : LoadedRoutedRows `up_logits groupSum (gridE * bde)
      (routedGridM groupSum nExperts bt * bt + groupSum + bt) d upLogits σ)
    (hWd : LoadedRoutedWeight3D `routed_expert_down nExperts (gridH * bdh) (gridE * bde) d wDown σ)
    (hRw : LoadedRoutedExpertWeights groupSum d rwgts σ) :
    ∃ σ',
      execProgramGridSwizzled .triv moeForwardRoutedStage2Program
        (routedBindings d groupSum nExperts bt bdh bde th ns)
        (routedDimEnv (gridH * bdh) (gridE * bde) nExperts)
        ⟨routedGridM groupSum nExperts bt, gridH, 1⟩ σ = .ok σ' ∧
      (∀ (r : Fin groupSum) (h : Fin (gridH * bdh)),
        σ'.cell (addr `output (r.val * (gridH * bdh) + h.val)) =
          cellOf d (routedMoEStage2Spec upLogits wDown rwgts hv.expertOfRow r h)) ∧
      (∀ (name : Name) (off : Nat),
        (name.toString ≠ (`output).toString ∨ groupSum * (gridH * bdh) ≤ off) →
        σ'.cell (addr name off) = σ.cell (addr name off)) :=
  routedStage2_grid_swizzled_eval false true (fun h => nomatch h)
    nExperts groupSum gridH gridE bt bdh bde th ns d hg rt hv upLogits wDown rwgts σ hRT hUp hWd hRw

/-- **Negative Control (AST-Level Wrong Expert Index in Stage 2):**
Executing `moeForwardRoutedStage2WrongExpertProgram` (which indexes `routed_expert_down[0, ...]`)
through `execProgramGridSwizzled` strictly disagrees with `routedMoEStage2Spec` on any row `r`
and hidden coordinate `h` where expert `0`'s scaled down-projection differs from row `r`'s true
routed expert `hv.expertOfRow r`. -/
theorem routedStage2_wrongExpert_disagrees
    (nExperts groupSum gridH gridE bt bdh bde th ns : Nat) (d : MoEDType)
    (hg : RoutedGeometry nExperts groupSum gridH gridE bt bdh bde)
    (rt : RoutingTable nExperts (routedGridM groupSum nExperts bt))
    (hv : ValidRouting rt groupSum bt)
    (upLogits : Fin groupSum → Fin (gridE * bde) → ℝ)
    (wDown : Fin nExperts → Fin (gridH * bdh) → Fin (gridE * bde) → ℝ)
    (rwgts : Fin groupSum → ℝ)
    (σ : DistState)
    (hRT : LoadedRoutingTable rt σ)
    (hUp : LoadedRoutedRows `up_logits groupSum (gridE * bde)
      (routedGridM groupSum nExperts bt * bt + groupSum + bt) d upLogits σ)
    (hWd : LoadedRoutedWeight3D `routed_expert_down nExperts (gridH * bdh) (gridE * bde) d wDown σ)
    (hRw : LoadedRoutedExpertWeights groupSum d rwgts σ)
    (r : Fin groupSum) (h : Fin (gridH * bdh))
    (hdiff : expertStage2Spec (upLogits r) (wDown ⟨0, hg.nExperts_pos⟩) h * rwgts r ≠
             routedMoEStage2Spec upLogits wDown rwgts hv.expertOfRow r h) :
    ∃ σ',
      execProgramGridSwizzled .triv moeForwardRoutedStage2WrongExpertProgram
        (routedBindings d groupSum nExperts bt bdh bde th ns)
        (routedDimEnv (gridH * bdh) (gridE * bde) nExperts)
        ⟨routedGridM groupSum nExperts bt, gridH, 1⟩ σ = .ok σ' ∧
      σ'.cell (addr `output (r.val * (gridH * bdh) + h.val)) ≠
        cellOf d (routedMoEStage2Spec upLogits wDown rwgts hv.expertOfRow r h) := by
  obtain ⟨σ', hrun, hw, _⟩ :=
    routedStage2_grid_swizzled_eval true true (fun _ => rfl)
      nExperts groupSum gridH gridE bt bdh bde th ns d hg rt hv upLogits wDown rwgts σ hRT hUp hWd hRw
  refine ⟨σ', hrun, ?_⟩
  rw [hw r h]
  intro heq
  apply hdiff
  have hr := congrArg realValue heq
  simp only [cellOf_realValue] at hr
  exact Option.some.inj hr

/-- **Negative Control (AST-Level Omitted Routing Weight in Stage 2):**
Executing `moeForwardRoutedStage2UnweightedProgram` (which omits `* routed_expert_weights[m_start + i]`)
through `execProgramGridSwizzled` strictly disagrees with `routedMoEStage2Spec` whenever
`rwgts r ≠ 1` and the unscaled down-projection is nonzero. -/
theorem routedStage2_unweighted_disagrees
    (nExperts groupSum gridH gridE bt bdh bde th ns : Nat) (d : MoEDType)
    (hg : RoutedGeometry nExperts groupSum gridH gridE bt bdh bde)
    (rt : RoutingTable nExperts (routedGridM groupSum nExperts bt))
    (hv : ValidRouting rt groupSum bt)
    (upLogits : Fin groupSum → Fin (gridE * bde) → ℝ)
    (wDown : Fin nExperts → Fin (gridH * bdh) → Fin (gridE * bde) → ℝ)
    (rwgts : Fin groupSum → ℝ)
    (σ : DistState)
    (hRT : LoadedRoutingTable rt σ)
    (hUp : LoadedRoutedRows `up_logits groupSum (gridE * bde)
      (routedGridM groupSum nExperts bt * bt + groupSum + bt) d upLogits σ)
    (hWd : LoadedRoutedWeight3D `routed_expert_down nExperts (gridH * bdh) (gridE * bde) d wDown σ)
    (hRw : LoadedRoutedExpertWeights groupSum d rwgts σ)
    (r : Fin groupSum) (h : Fin (gridH * bdh))
    (hwNe : rwgts r ≠ 1)
    (hnz : expertStage2Spec (upLogits r) (wDown (hv.expertOfRow r)) h ≠ 0) :
    ∃ σ',
      execProgramGridSwizzled .triv moeForwardRoutedStage2UnweightedProgram
        (routedBindings d groupSum nExperts bt bdh bde th ns)
        (routedDimEnv (gridH * bdh) (gridE * bde) nExperts)
        ⟨routedGridM groupSum nExperts bt, gridH, 1⟩ σ = .ok σ' ∧
      σ'.cell (addr `output (r.val * (gridH * bdh) + h.val)) ≠
        cellOf d (routedMoEStage2Spec upLogits wDown rwgts hv.expertOfRow r h) := by
  obtain ⟨σ', hrun, hw, _⟩ :=
    routedStage2_grid_swizzled_eval false false (fun h => nomatch h)
      nExperts groupSum gridH gridE bt bdh bde th ns d hg rt hv upLogits wDown rwgts σ hRT hUp hWd hRw
  refine ⟨σ', hrun, ?_⟩
  rw [hw r h]
  intro heq
  have hr : expertStage2Spec (upLogits r) (wDown (hv.expertOfRow r)) h =
      expertStage2Spec (upLogits r) (wDown (hv.expertOfRow r)) h * rwgts r := by
    have := congrArg realValue heq
    exact WithBot.coe_injective (by simpa [cellOf_realValue, routedMoEStage2Spec] using this)
  have hfac : (1 - rwgts r) * expertStage2Spec (upLogits r) (wDown (hv.expertOfRow r)) h = 0 := by
    linarith
  rcases mul_eq_zero.mp hfac with h1 | h2
  · exact hwNe (by linarith)
  · exact hnz h2

/-! ## 7. End-to-End Two-Stage Routed MoE Correctness & Wrong-Expert Negative Control -/

/-- End-to-end two-stage execution of `moeForwardRoutedStage1Program` followed by
`moeForwardRoutedStage2Program` through `execProgramGridSwizzled` (`T.use_swizzle(10)`). -/
def execRoutedMoESwizzled (R : RoundingModel)
    (nExperts groupSum gridH gridE bt bdh bde th ns : Nat) (d : MoEDType) (σ : DistState) :
    Except String DistState := do
  let σ₁ ← execProgramGridSwizzled R moeForwardRoutedStage1Program
    (routedBindings d groupSum nExperts bt bdh bde th ns)
    (routedDimEnv (gridH * bdh) (gridE * bde) nExperts)
    ⟨routedGridM groupSum nExperts bt, gridE, 1⟩ σ
  execProgramGridSwizzled R moeForwardRoutedStage2Program
    (routedBindings d groupSum nExperts bt bdh bde th ns)
    (routedDimEnv (gridH * bdh) (gridE * bde) nExperts)
    ⟨routedGridM groupSum nExperts bt, gridH, 1⟩ σ₁

/-- End-to-end two-stage execution of the mutated wrong-expert programs
(`moeForwardRoutedStage1WrongExpertProgram` followed by `moeForwardRoutedStage2WrongExpertProgram`)
through the exact same `execProgramGridSwizzled`. -/
def execRoutedMoEWrongExpertSwizzled (R : RoundingModel)
    (nExperts groupSum gridH gridE bt bdh bde th ns : Nat) (d : MoEDType) (σ : DistState) :
    Except String DistState := do
  let σ₁ ← execProgramGridSwizzled R moeForwardRoutedStage1WrongExpertProgram
    (routedBindings d groupSum nExperts bt bdh bde th ns)
    (routedDimEnv (gridH * bdh) (gridE * bde) nExperts)
    ⟨routedGridM groupSum nExperts bt, gridE, 1⟩ σ
  execProgramGridSwizzled R moeForwardRoutedStage2WrongExpertProgram
    (routedBindings d groupSum nExperts bt bdh bde th ns)
    (routedDimEnv (gridH * bdh) (gridE * bde) nExperts)
    ⟨routedGridM groupSum nExperts bt, gridH, 1⟩ σ₁

/-- **Headline Theorem (Routed Fused MoE End-to-End):**
Executing `moeForwardRoutedStage1Program` followed by `moeForwardRoutedStage2Program` from
`Kernels.lean` through `execProgramGridSwizzled` (`T.use_swizzle(10)`) computes
`Contract.routedMoESpec` on every active row `r < groupSum` and hidden coordinate
`h < gridH * bdh`, while preserving every global cell outside `up_logits[0..groupSum-1]`
and `output[0..groupSum-1]` (including trailing padding rows `≥ groupSum` of `output` and
all other buffers). -/
theorem routedMoE_end_to_end_correct
    (nExperts groupSum gridH gridE bt bdh bde th ns : Nat) (d : MoEDType)
    (hg : RoutedGeometry nExperts groupSum gridH gridE bt bdh bde)
    (rt : RoutingTable nExperts (routedGridM groupSum nExperts bt))
    (hv : ValidRouting rt groupSum bt)
    (input : Fin groupSum → Fin (gridH * bdh) → ℝ)
    (wGate wUp : Fin nExperts → Fin (gridE * bde) → Fin (gridH * bdh) → ℝ)
    (wDown : Fin nExperts → Fin (gridH * bdh) → Fin (gridE * bde) → ℝ)
    (rwgts : Fin groupSum → ℝ)
    (σ : DistState)
    (hRT : LoadedRoutingTable rt σ)
    (hIn : LoadedRoutedRows `input groupSum (gridH * bdh)
      (routedGridM groupSum nExperts bt * bt + groupSum + bt) d input σ)
    (hUpTail : RoutedTailFinite `up_logits groupSum (gridE * bde)
      (routedGridM groupSum nExperts bt * bt + groupSum + bt) d σ)
    (hWg : LoadedRoutedWeight3D `routed_expert_gate nExperts (gridE * bde) (gridH * bdh) d wGate σ)
    (hWu : LoadedRoutedWeight3D `routed_expert_up nExperts (gridE * bde) (gridH * bdh) d wUp σ)
    (hWd : LoadedRoutedWeight3D `routed_expert_down nExperts (gridH * bdh) (gridE * bde) d wDown σ)
    (hRw : LoadedRoutedExpertWeights groupSum d rwgts σ) :
    ∃ σ',
      execRoutedMoESwizzled .triv nExperts groupSum gridH gridE bt bdh bde th ns d σ = .ok σ' ∧
      (∀ (r : Fin groupSum) (h : Fin (gridH * bdh)),
        σ'.cell (addr `output (r.val * (gridH * bdh) + h.val)) =
          cellOf d (routedMoESpec input wGate wUp wDown rwgts hv.expertOfRow r h)) ∧
      (∀ (name : Name) (off : Nat),
        name.toString ≠ (`up_logits).toString →
        name.toString ≠ (`output).toString →
        σ'.cell (addr name off) = σ.cell (addr name off)) ∧
      (∀ (off : Nat), groupSum * (gridH * bdh) ≤ off →
        σ'.cell (addr `output off) = σ.cell (addr `output off)) := by
  obtain ⟨σ₁, hrun₁, hw₁, hf₁⟩ :=
    routedStage1_grid_swizzled_correct nExperts groupSum gridH gridE bt bdh bde th ns d
      hg rt hv input wGate wUp σ hRT hIn hWg hWu
  have hRT₁ : LoadedRoutingTable rt σ₁ :=
    ⟨fun g => by rw [hf₁ _ _ (Or.inl VeriTile.TileLang.DSL.atomicName_toString_ne)]; exact hRT.1 g,
     fun g => by rw [hf₁ _ _ (Or.inl VeriTile.TileLang.DSL.atomicName_toString_ne)]; exact hRT.2.1 g,
     fun g => by rw [hf₁ _ _ (Or.inl VeriTile.TileLang.DSL.atomicName_toString_ne)]; exact hRT.2.2.1 g,
     fun bx => by rw [hf₁ _ _ (Or.inl VeriTile.TileLang.DSL.atomicName_toString_ne)]; exact hRT.2.2.2 bx⟩
  have hUp₁ : LoadedRoutedRows `up_logits groupSum (gridE * bde)
      (routedGridM groupSum nExperts bt * bt + groupSum + bt) d
      (routedMoEStage1Spec input wGate wUp hv.expertOfRow) σ₁ := by
    refine ⟨hw₁, fun r c hrGe hrLt => ?_⟩
    have hoff : groupSum * (gridE * bde) ≤ r * (gridE * bde) + c.val :=
      le_trans (Nat.mul_le_mul_right _ hrGe) (Nat.le_add_right _ _)
    rw [hf₁ `up_logits _ (Or.inr hoff)]
    exact hUpTail r c hrGe hrLt
  have hWd₁ : LoadedRoutedWeight3D `routed_expert_down nExperts (gridH * bdh) (gridE * bde) d wDown σ₁ :=
    fun g r c => by rw [hf₁ _ _ (Or.inl VeriTile.TileLang.DSL.atomicName_toString_ne)]; exact hWd g r c
  have hRw₁ : LoadedRoutedExpertWeights groupSum d rwgts σ₁ :=
    fun r => by rw [hf₁ _ _ (Or.inl VeriTile.TileLang.DSL.atomicName_toString_ne)]; exact hRw r
  obtain ⟨σ₂, hrun₂, hw₂, hf₂⟩ :=
    routedStage2_grid_swizzled_correct nExperts groupSum gridH gridE bt bdh bde th ns d
      hg rt hv (routedMoEStage1Spec input wGate wUp hv.expertOfRow) wDown rwgts σ₁ hRT₁ hUp₁ hWd₁ hRw₁
  refine ⟨σ₂, ?_, ?_, ?_, ?_⟩
  · dsimp only [execRoutedMoESwizzled, bind, Except.bind]
    rw [hrun₁]; exact hrun₂
  · intro r h
    rw [hw₂ r h, ← routedMoESpec_eq_compose input wGate wUp wDown rwgts hv.expertOfRow r h]
  · intro name off hneUp hneOut
    rw [hf₂ name off (Or.inl hneOut), hf₁ name off (Or.inl hneUp)]
  · intro off hge
    rw [hf₂ `output off (Or.inr hge), hf₁ `output off (Or.inl VeriTile.TileLang.DSL.atomicName_toString_ne)]

/-- **Universal Constructive-Routing Corollary:**
For ANY per-expert token counts `groupSizes : Fin nExperts → Nat` (including empty experts and
non-multiples of `block_token`) with total `groupSum = totalGroupSum groupSizes`, the host-side
table builder `Contract.buildRoutingTable` produces a `ValidRouting`, so `execRoutedMoESwizzled`
computes `Contract.routedMoESpec` end-to-end with full frame preservation. -/
theorem routedMoE_buildRoutingTable_end_to_end_correct
    (nExperts gridH gridE bt bdh bde th ns : Nat) (d : MoEDType)
    (groupSizes : Fin nExperts → Nat)
    (hg : RoutedGeometry nExperts (totalGroupSum groupSizes) gridH gridE bt bdh bde)
    (input : Fin (totalGroupSum groupSizes) → Fin (gridH * bdh) → ℝ)
    (wGate wUp : Fin nExperts → Fin (gridE * bde) → Fin (gridH * bdh) → ℝ)
    (wDown : Fin nExperts → Fin (gridH * bdh) → Fin (gridE * bde) → ℝ)
    (rwgts : Fin (totalGroupSum groupSizes) → ℝ)
    (σ : DistState)
    (hRT : LoadedRoutingTable (buildRoutingTable bt hg.nExperts_pos groupSizes) σ)
    (hIn : LoadedRoutedRows `input (totalGroupSum groupSizes) (gridH * bdh)
      (routedGridM (totalGroupSum groupSizes) nExperts bt * bt +
        totalGroupSum groupSizes + bt) d input σ)
    (hUpTail : RoutedTailFinite `up_logits (totalGroupSum groupSizes) (gridE * bde)
      (routedGridM (totalGroupSum groupSizes) nExperts bt * bt +
        totalGroupSum groupSizes + bt) d σ)
    (hWg : LoadedRoutedWeight3D `routed_expert_gate nExperts (gridE * bde) (gridH * bdh) d wGate σ)
    (hWu : LoadedRoutedWeight3D `routed_expert_up nExperts (gridE * bde) (gridH * bdh) d wUp σ)
    (hWd : LoadedRoutedWeight3D `routed_expert_down nExperts (gridH * bdh) (gridE * bde) d wDown σ)
    (hRw : LoadedRoutedExpertWeights (totalGroupSum groupSizes) d rwgts σ) :
    let hv := buildRoutingTable_valid bt hg.nExperts_pos hg.bt_pos groupSizes
    ∃ σ',
      execRoutedMoESwizzled .triv nExperts (totalGroupSum groupSizes)
        gridH gridE bt bdh bde th ns d σ = .ok σ' ∧
      (∀ (r : Fin (totalGroupSum groupSizes)) (h : Fin (gridH * bdh)),
        σ'.cell (addr `output (r.val * (gridH * bdh) + h.val)) =
          cellOf d (routedMoESpec input wGate wUp wDown rwgts hv.expertOfRow r h)) ∧
      (∀ (name : Name) (off : Nat),
        name.toString ≠ (`up_logits).toString →
        name.toString ≠ (`output).toString →
        σ'.cell (addr name off) = σ.cell (addr name off)) ∧
      (∀ (off : Nat), totalGroupSum groupSizes * (gridH * bdh) ≤ off →
        σ'.cell (addr `output off) = σ.cell (addr `output off)) :=
  routedMoE_end_to_end_correct nExperts (totalGroupSum groupSizes) gridH gridE bt bdh bde th ns d
    hg (buildRoutingTable bt hg.nExperts_pos groupSizes)
    (buildRoutingTable_valid bt hg.nExperts_pos hg.bt_pos groupSizes)
    input wGate wUp wDown rwgts σ hRT hIn hUpTail hWg hWu hWd hRw

/-- **Headline Negative Control (End-to-End Wrong Expert Index Fails):**
Executing `execRoutedMoEWrongExpertSwizzled` (Stage 1 + Stage 2 with wrong expert index `0`)
strictly disagrees with `Contract.routedMoESpec` on any row `r` and coordinate `h` where
expert `0`'s SwiGLU output differs from row `r`'s true routed expert `hv.expertOfRow r` and
`rwgts r ≠ 0`. -/
theorem routedMoE_wrongExpert_end_to_end_disagrees
    (nExperts groupSum gridH gridE bt bdh bde th ns : Nat) (d : MoEDType)
    (hg : RoutedGeometry nExperts groupSum gridH gridE bt bdh bde)
    (rt : RoutingTable nExperts (routedGridM groupSum nExperts bt))
    (hv : ValidRouting rt groupSum bt)
    (input : Fin groupSum → Fin (gridH * bdh) → ℝ)
    (wGate wUp : Fin nExperts → Fin (gridE * bde) → Fin (gridH * bdh) → ℝ)
    (wDown : Fin nExperts → Fin (gridH * bdh) → Fin (gridE * bde) → ℝ)
    (rwgts : Fin groupSum → ℝ)
    (σ : DistState)
    (hRT : LoadedRoutingTable rt σ)
    (hIn : LoadedRoutedRows `input groupSum (gridH * bdh)
      (routedGridM groupSum nExperts bt * bt + groupSum + bt) d input σ)
    (hUpTail : RoutedTailFinite `up_logits groupSum (gridE * bde)
      (routedGridM groupSum nExperts bt * bt + groupSum + bt) d σ)
    (hWg : LoadedRoutedWeight3D `routed_expert_gate nExperts (gridE * bde) (gridH * bdh) d wGate σ)
    (hWu : LoadedRoutedWeight3D `routed_expert_up nExperts (gridE * bde) (gridH * bdh) d wUp σ)
    (hWd : LoadedRoutedWeight3D `routed_expert_down nExperts (gridH * bdh) (gridE * bde) d wDown σ)
    (hRw : LoadedRoutedExpertWeights groupSum d rwgts σ)
    (r : Fin groupSum) (h : Fin (gridH * bdh))
    (hdiff : swigluExpertSpec (input r) (wGate ⟨0, hg.nExperts_pos⟩)
               (wUp ⟨0, hg.nExperts_pos⟩) (wDown ⟨0, hg.nExperts_pos⟩) h * rwgts r ≠
             routedMoESpec input wGate wUp wDown rwgts hv.expertOfRow r h) :
    ∃ σ',
      execRoutedMoEWrongExpertSwizzled .triv nExperts groupSum gridH gridE bt bdh bde th ns d σ = .ok σ' ∧
      σ'.cell (addr `output (r.val * (gridH * bdh) + h.val)) ≠
        cellOf d (routedMoESpec input wGate wUp wDown rwgts hv.expertOfRow r h) := by
  let up0 : Fin groupSum → Fin (gridE * bde) → ℝ := fun r' e =>
    expertStage1Spec (input r') (wGate ⟨0, hg.nExperts_pos⟩) (wUp ⟨0, hg.nExperts_pos⟩) e
  obtain ⟨σ₁, hrun₁, hw₁, hf₁⟩ :=
    routedStage1_grid_swizzled_eval true nExperts groupSum gridH gridE bt bdh bde th ns d
      hg rt hv input wGate wUp σ hRT hIn hWg hWu
  have hRT₁ : LoadedRoutingTable rt σ₁ :=
    ⟨fun g => by rw [hf₁ _ _ (Or.inl VeriTile.TileLang.DSL.atomicName_toString_ne)]; exact hRT.1 g,
     fun g => by rw [hf₁ _ _ (Or.inl VeriTile.TileLang.DSL.atomicName_toString_ne)]; exact hRT.2.1 g,
     fun g => by rw [hf₁ _ _ (Or.inl VeriTile.TileLang.DSL.atomicName_toString_ne)]; exact hRT.2.2.1 g,
     fun bx => by rw [hf₁ _ _ (Or.inl VeriTile.TileLang.DSL.atomicName_toString_ne)]; exact hRT.2.2.2 bx⟩
  have hUp₁ : LoadedRoutedRows `up_logits groupSum (gridE * bde)
      (routedGridM groupSum nExperts bt * bt + groupSum + bt) d up0 σ₁ := by
    refine ⟨fun r' e => by simpa [up0] using hw₁ r' e, fun r' c hrGe hrLt => ?_⟩
    have hoff : groupSum * (gridE * bde) ≤ r' * (gridE * bde) + c.val :=
      le_trans (Nat.mul_le_mul_right _ hrGe) (Nat.le_add_right _ _)
    rw [hf₁ `up_logits _ (Or.inr hoff)]
    exact hUpTail r' c hrGe hrLt
  have hWd₁ : LoadedRoutedWeight3D `routed_expert_down nExperts (gridH * bdh) (gridE * bde) d wDown σ₁ :=
    fun g r' c => by rw [hf₁ _ _ (Or.inl VeriTile.TileLang.DSL.atomicName_toString_ne)]; exact hWd g r' c
  have hRw₁ : LoadedRoutedExpertWeights groupSum d rwgts σ₁ :=
    fun r' => by rw [hf₁ _ _ (Or.inl VeriTile.TileLang.DSL.atomicName_toString_ne)]; exact hRw r'
  obtain ⟨σ₂, hrun₂, hw₂, _⟩ :=
    routedStage2_grid_swizzled_eval true true (fun _ => rfl)
      nExperts groupSum gridH gridE bt bdh bde th ns d hg rt hv up0 wDown rwgts σ₁ hRT₁ hUp₁ hWd₁ hRw₁
  refine ⟨σ₂, ?_, ?_⟩
  · dsimp only [execRoutedMoEWrongExpertSwizzled, bind, Except.bind]
    simp only [routedStage1Prog, ↓reduceIte] at hrun₁
    simp only [routedStage2Prog, ↓reduceIte] at hrun₂
    rw [hrun₁]; exact hrun₂
  · rw [hw₂ r h]
    intro heq
    apply hdiff
    have hr := congrArg realValue heq
    simp only [cellOf_realValue, up0] at hr
    exact Option.some.inj hr

/-! ## 8. Axiom & Trust Audits -/

#axiomsClean routedStage1_grid_swizzled_correct
#axiomsClean routedStage2_grid_swizzled_correct
#axiomsClean routedMoE_end_to_end_correct
#axiomsClean routedMoE_buildRoutingTable_end_to_end_correct
#axiomsClean routedStage1_wrongExpert_disagrees
#axiomsClean routedStage2_wrongExpert_disagrees
#axiomsClean routedStage2_unweighted_disagrees
#axiomsClean routedMoE_wrongExpert_end_to_end_disagrees

#print_trust_assumptions routedStage1_grid_swizzled_correct
#print_trust_assumptions routedStage2_grid_swizzled_correct
#print_trust_assumptions routedMoE_end_to_end_correct
#print_trust_assumptions routedMoE_buildRoutingTable_end_to_end_correct
#print_trust_assumptions routedMoE_wrongExpert_end_to_end_disagrees

end
end VeriTile.Bench.TileLang.FusedMoE.Routed
