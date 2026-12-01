import VeriTile.Meta.StatementAudit
import bench.nanogpt.layernorm.triton.Reductions
import bench.nanogpt.layernorm.triton.Kernels
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Semantics
import VeriTile.Triton.Semantics.ProgramRewrite

open VeriTile VeriTile.Triton
namespace VeriTile.Bench.NanoGPT.LayerNorm.AffineExec
noncomputable section
set_option maxRecDepth 16000
set_option maxHeartbeats 2500000

private def body (m n t c : Nat) (bias : Bool) : List Stmt :=
  (Source._backward_affine "dy" "x" "mean" "rstd" "dwOut" "dbOut" m n t c bias).eraseDType.toAlgKernel.body

/-- The fifth source statement is the chunk loop. `run` checks the decomposition against
    the projected source for both bias settings and every trip count. -/
private def iteration (m n t : Nat) (bias : Bool) : List Stmt :=
  match (body m n t 0 bias)[4]? with
  | some (Stmt.forLoop _ _ stmts) => stmts
  | _ => []

private def ready (t : Nat) (s : BlockState) (col : Nat) (dw db : Fin t → ℝ) : Prop :=
  s.regs .nat [] "col" = some (Tile.scalar col) ∧
  s.regs .nat [t] "lanes" = some (Tile.vec (fun i => i.val)) ∧
  s.regs .real [t] "dw" = some (Tile.vec (fun i => some (dw i))) ∧
  s.regs .real [t] "db" = some (Tile.vec (fun i => some (db i)))

local macro "openBody" : tactic => `(tactic| simp only [body, Source._backward_affine, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
      ComputeKernel.fromKernelBody, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
      ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeKernel.eraseDType,
      Kernel.eraseDType, Stmt.eraseDTypeList, Stmt.eraseDType, Op.eraseDType.eq_def,
      MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def, VeriTile.Triton.eraseDType,
      NumericDType.eraseDType, ComparableDType.eraseDType, ComputeDType.eraseDType, Except.bind, bind, List.map])

private theorem head (m n t c : Nat) (bias : Bool) (s : BlockState) :
    ∃ q, stepStmts ((body m n t c bias).take 4) s = some q ∧ q.mem = s.mem ∧
      ready t q (s.pids 0) (fun _ => 0) (fun _ => 0) := by
  cases bias <;> (
    openBody
    simp [List.take, stepStmts, stepStmt, evalOp.eq_def, Tile.vec, ready, BlockState.setReg,
      Option.bind, show (0.0 : ℝ) = 0 by norm_num])

private def entry (s : BlockState) (tag : RegionName) (m n col row : Nat) : ℝ :=
  if row < m then s.readMem tag (row * n + col) else 0

private def termW (s : BlockState) (m n col row : Nat) : ℝ :=
  if row < m then
    s.readMem "dy" (row * n + col) * ((s.readMem "x" (row * n + col) - s.readMem "mean" row) * s.readMem "rstd" row)
  else 0

private theorem chunk (m n t col k : Nat) (bias : Bool) (s : BlockState) (dw db : Fin t → ℝ)
    (h : ready t s col dw db) :
    ∃ u, stepStmts (iteration m n t bias) (s.setReg "chunk" .nat [] (Tile.scalar k)) = some u ∧
      u.mem = s.mem ∧ ready t u col (fun j => dw j + termW s m n col (k * t + j.val))
        (fun j => db j + if bias then entry s "dy" m n col (k * t + j.val) else 0) := by
  obtain ⟨hc, hl, hw, hb⟩ := h
  cases bias <;> (
    unfold iteration
    openBody
    simp [stepStmts, stepStmt, evalOp.eq_def, ready, hc, hl, hw, hb, Tile.bop, Tile.cop,
      NumericDType.add, NumericDType.mul, NumericDType.sub, ComparableDType.lt, Tile.vec, Option.bind, -Tile.scalar_eta]
    refine ⟨rfl, ?_⟩
    repeat' apply And.intro
    all_goals
      funext j
      by_cases live : k * t + j.1.val < m <;> simp [termW, entry, Nat.add_comm j.1.val (k * t), live, show (0.0 : ℝ) = 0 by norm_num])

private def accW (s : BlockState) (m n t col k : Nat) (j : Fin t) :=
  ∑ z ∈ Finset.range k, termW s m n col (z * t + j.val)

private def accB (s : BlockState) (m n t col k : Nat) (bias : Bool) (j : Fin t) :=
  ∑ z ∈ Finset.range k, if bias then entry s "dy" m n col (z * t + j.val) else 0

private theorem loop (m n t c col : Nat) (bias : Bool) (initial : BlockState) (k : Nat) (s : BlockState)
    (le : k ≤ c) (hm : s.mem = initial.mem)
    (hr : ready t s col (accW initial m n t col k) (accB initial m n t col k bias)) :
    ∃ u, stepForLoopAux "chunk" k c (iteration m n t bias) s = some u ∧ u.mem = initial.mem ∧
      ready t u col (accW initial m n t col c) (accB initial m n t col c bias) := by
  by_cases endAt : k = c
  · subst k
    exact ⟨s, stepForLoopAux.step_eq_self _, hm, hr⟩
  · have lt : k < c := by omega
    obtain ⟨q, one, hq, rq⟩ := chunk m n t col k bias s _ _ hr
    have wEq : termW s m n col = termW initial m n col := by
      funext r
      simp [termW, BlockState.readMem, hm]
    have bEq : entry s "dy" m n col = entry initial "dy" m n col := by
      funext r
      simp [entry, BlockState.readMem, hm]
    have next : ready t q col (accW initial m n t col (k + 1)) (accB initial m n t col (k + 1) bias) := by
      have ws : accW initial m n t col (k + 1) =
          fun j => accW initial m n t col k j + termW initial m n col (k * t + j.val) := by
        funext j
        simp only [accW, Finset.sum_range_succ]
      have bs : accB initial m n t col (k + 1) bias =
          fun j => accB initial m n t col k bias j + (if bias then entry initial "dy" m n col (k * t + j.val) else 0) := by
        funext j
        simp only [accB, Finset.sum_range_succ]
      rw [ws, bs]
      simpa only [wEq, bEq] using rq
    obtain ⟨u, rest, mem, readyOut⟩ := loop m n t c col bias initial (k + 1) q lt (hq.trans hm) next
    refine ⟨u, ?_, mem, readyOut⟩
    rw [stepForLoopAux.step_lt lt, one]
    exact rest
termination_by c - k

private theorem storeResults (m n t c col : Nat) (bias : Bool) (s : BlockState) (dw db : Fin t → ℝ)
    (hr : ready t s col dw db) :
    ∃ u, stepStmts ((body m n t c bias).drop 5) s = some u ∧
      u.readMem "dwOut" col = ∑ j, dw j ∧ u.readMem "dbOut" col =
        (if bias then ∑ j, db j else s.readMem "dbOut" col) := by
  obtain ⟨hc, _, hw, hb⟩ := hr
  cases bias <;> (
    openBody
    simp [List.drop, stepStmts, stepStmt, evalOp.eq_def, hc, hw, hb, Tile.vec, Option.bind,
      TileShape.insertAxisIndex, TileShape.axisDim, WithBot.sum_someTerm_eq_some]
    first | rfl | exact ⟨rfl, rfl⟩)

/-- Execute the quoted affine-backward kernel from its initial loads through both output stores. -/

private theorem run (m n t c : Nat) (bias : Bool) (s : BlockState) :
    ∃ u, exec
        (Source._backward_affine "dy" "x" "mean" "rstd" "dwOut" "dbOut" m n t c bias).eraseDType.toAlgKernel s = some u ∧
      u.readMem "dwOut" (s.pids 0) = ∑ j, accW s m n t (s.pids 0) c j ∧
      u.readMem "dbOut" (s.pids 0) = if bias then
        ∑ j, accB s m n t (s.pids 0) c bias j else s.readMem "dbOut" (s.pids 0) := by
  let col := s.pids 0
  obtain ⟨q, first, qm, qr⟩ := head m n t c bias s
  have zeroW : accW s m n t col 0 = fun _ => 0 := by funext j; simp [accW]
  have zeroB : accB s m n t col 0 bias = fun _ => 0 := by funext j; simp [accB]
  obtain ⟨f, steps, fm, fr⟩ := loop m n t c col bias s 0 q (Nat.zero_le _) qm (by rwa [zeroW,zeroB])
  obtain ⟨u, suffixRun, weight, biasOut⟩ := storeResults m n t c col bias f _ _ fr
  refine ⟨u, ?_, weight, ?_⟩
  · change stepStmts (body m n t c bias) s = some u
    have shape : body m n t c bias = (body m n t c bias).take 4 ++
      .forLoop "chunk" c (iteration m n t bias) :: (body m n t c bias).drop 5 := by
      cases bias <;> (unfold iteration; openBody; simp [List.take, List.drop])
    rw [shape, ProgramRewrite.append, first]
    change stepStmts (.forLoop "chunk" c (iteration m n t bias) :: _) q = some u
    simpa only [stepStmts, stepForLoopAux.forLoop_unfold, steps] using suffixRun
  · simpa [col, BlockState.readMem, fm] using biasOut

private theorem collectRows {m t c : Nat} (cover : m ≤ c * t) (g : Nat → ℝ) (f : Row m)
    (agree : ∀ i, g i = loadMasked f i) :
    (∑ j : Fin t, ∑ k ∈ Finset.range c, g (k * t + j.val)) = ∑ r, f r := by
  rw [← chunkedSum_eq (chunks := c) (tile := t) cover f]
  unfold chunkedSum
  rw [Finset.sum_fin_eq_sum_range]
  apply Finset.sum_congr rfl
  intro j hj
  simp [Finset.mem_range.mp hj, agree]

/-- The actual affine backward program returns the scale gradient at this column and, when
requested, the bias gradient. With bias disabled the old destination value is preserved.
The four input-region hypotheses identify the row tensors and their saved forward statistics. -/
theorem backward_affine_exec {m n tile chunks : Nat} (cover : m ≤ chunks * tile)
    (bias : Bool) (s : BlockState) (x dy : Fin m → Row n) (i : Fin n) (col : s.pids 0 = i.val)
    (hx : ∀ (r : Fin m) (j : Fin n), s.readMem "x" (r.val * n + j.val) = x r j)
    (hd : ∀ (r : Fin m) (j : Fin n), s.readMem "dy" (r.val * n + j.val) = dy r j)
    (hm : ∀ r : Fin m, s.readMem "mean" r = mean (x r))
    (hs : ∀ r : Fin m, s.readMem "rstd" r = invStd (x r)) :
    ∃ u, exec
        (Source._backward_affine "dy" "x" "mean" "rstd" "dwOut" "dbOut" m n tile chunks bias).eraseDType.toAlgKernel s = some u ∧
      u.readMem "dwOut" i = weightGrad x dy i ∧
      u.readMem "dbOut" i = (if bias then biasGrad dy i else s.readMem "dbOut" i) := by
  obtain ⟨u, success, dw, db⟩ := run m n tile chunks bias s
  rw [col] at dw db
  refine ⟨u, success, dw.trans ?_, db.trans ?_⟩
  · apply collectRows cover
    intro row
    by_cases live : row < m
    · simp only [termW, loadMasked, live, if_true, dif_pos]
      rw [hx ⟨row, live⟩ i, hd ⟨row, live⟩ i, hm ⟨row, live⟩, hs ⟨row, live⟩]
      rfl
    · simp [termW, loadMasked, live]
  · cases bias
    · rfl
    · simp only [if_true, accB]
      apply collectRows cover
      intro row
      by_cases live : row < m
      · exact (show entry s "dy" m n i.val row = loadMasked (fun r => dy r i) row by
          simpa [entry, loadMasked, live] using hd ⟨row, live⟩ i)
      · simp [entry, loadMasked, live]

end
end VeriTile.Bench.NanoGPT.LayerNorm.AffineExec
