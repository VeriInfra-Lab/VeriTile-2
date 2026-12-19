import bench.dist.tutorials.T04.Kernels
import VeriTile.Triton.Launch.Composition
import VeriTile.Meta.StatementAudit

/-! Correctness proofs for the two event-free local T04 kernels (#1207):
- K5 (`VeriTile.Bench.T04.ceil_div`, `T04:78-79`): proven over the quoted helper
  expanded by `with_local_jit_helpers` (`ceil_div_is_local_helper`). For all
  nonnegative `a` and positive `b` (covering K6's loop bounds
  `ceil_div(num_rows_cur_block, BM)` at `T04:198, 223`), it evaluates to
  `(a + b - 1) / b`. (K7's host grid uses `triton.cdiv` at `T04:321`, covered
  separately by `cdiv_covers`.)
- K7 (`VeriTile.Bench.T04._kernel`, `T04:296-313`): grid-level
  (`Kernel.GridLaunchedOrdinary`) correctness over the complete quoted body for
  every host launch satisfying the T04 host premises (`T04:288-332, 473-486`).
  The expected output `gatherIndexSpec` is written directly from the host sort
  specification (`exp_indices.flatten().argsort(stable=True)`), not from the
  kernel body. Real (dtype-erased) integer semantics; no floating-point claim. -/

namespace VeriTile.Bench.T04.Proofs.LocalHelpers
open VeriTile VeriTile.Triton VeriTile.Bench.T04
open VeriTile.Dist.Frontend.TritonDist VeriTile.Dist.Frontend.TritonExt.SourceHelpers

/-! ## K5: `ceil_div` correctness over the quoted helper -/

def ceilDivSig : CallSignature where
  pointers := []
  scalars := [("a", .integer), ("b", .integer)]
  constexpr := []

section Quotation
open scoped VeriTile.Dist.Frontend.TritonDist

/-- Minimal caller expanding K5 (`VeriTile.Bench.T04.ceil_div`, proved equal to
`SourceHelpers.ceilDiv` by `ceil_div_is_local_helper`) via `with_local_jit_helpers`. -/
def ceilDivCaller : ComputeKernel :=
  with_local_jit_helpers in with_triton_signature ceilDivSig in triton {
    res = ceil_div(a, b)
  }

end Quotation

/-- Originally signed under #1207. `ceilDivCaller` expands K5 (`VeriTile.Bench.T04.ceil_div`)
to integer division guarded by a nonzero divisor. The guarded syntax in #1752 awaits re-signing. -/
theorem ceilDivCaller_uses_k5 :
    VeriTile.Bench.T04.ceil_div = VeriTile.Dist.Frontend.TritonExt.SourceHelpers.ceilDiv ∧
    ceilDivCaller.toAlgKernel.body =
      [Stmt.assign .int [] "res"
        (Op.tritonDiv .int .nil
          (Op.sub .int .nil
            (Op.add .int .nil (Op.ref .int [] "a") (Op.ref .int [] "b"))
            (Op.constInt 1))
          (Op.intRequire (.ne .int .nil (Op.ref .int [] "b") (.constInt 0)) (Op.ref .int [] "b")))] :=
  ⟨ceil_div_is_local_helper, rfl⟩

/-- Signed (K-T04 follow-up, #1207). K5 integer correctness: for every `a ≥ 0` and `b > 0` (covering K6's
`ceil_div(num_rows_cur_block, BM)` call sites at `T04:198, 223`), executing the
quoted helper expansion yields `(a + b - 1) / b`. No floating-point claim. -/
theorem k5_ceil_div_int_correct (a b : Int) (ha : 0 ≤ a) (hb : 0 < b) (s : BlockState)
    (hA : s.regs .int [] "a" = some (Tile.scalar a))
    (hB : s.regs .int [] "b" = some (Tile.scalar b)) :
    ∃ s', exec ceilDivCaller.toAlgKernel s = some s' ∧
      s'.regs .int [] "res" = some (Tile.scalar ((a + b - 1) / b)) := by
  have hnum : ¬ (a + b - 1 < 0) := by omega
  have heval : evalOp
      (Op.tritonDiv .int .nil
        (Op.sub .int .nil
          (Op.add .int .nil (Op.ref .int [] "a") (Op.ref .int [] "b"))
          (Op.constInt 1))
        (Op.intRequire (.ne .int .nil (Op.ref .int [] "b") (.constInt 0)) (Op.ref .int [] "b"))) s =
      some (Tile.scalar (dtype := .int) ((a + b - 1) / b)) := by
    have guard : evalOp
        (Op.intRequire (.ne .int .nil (Op.ref .int [] "b") (.constInt 0)) (Op.ref .int [] "b")) s =
        some (Tile.scalar b) := by
      simp [evalOp, hB, Tile.cop, Tile.scalar, ComparableDType.ne, TileShape.allIndices,
        Broadcast.leftIndex, Broadcast.rightIndex, hb.ne', -Tile.scalar_eta]
    simp only [Op.tritonDiv, Op.truncDiv, guard, evalOp, hA, hB]
    ext idx
    cases idx
    simp [Tile.select, Tile.bop, Tile.cop, Broadcast.leftIndex, Broadcast.rightIndex,
      NumericDType.add, NumericDType.sub, ComparableDType.lt, IntegralDType.floorDiv,
      IntegerExpr.sameShape, hnum]
  refine ⟨s.setReg "res" .int [] (Tile.scalar ((a + b - 1) / b)), ?_, ?_⟩
  · change stepStmts ceilDivCaller.toAlgKernel.body s = _
    rw [ceilDivCaller_uses_k5.2]
    simp [stepStmts, stepStmt, heval]
  · simp [BlockState.setReg]

/-- Signed (K-T04 follow-up, #1207). K5 natural-number corollary for `a : Nat`, `b : Nat` (`0 < b`): the expanded
K5 helper computes `((a + b - 1) / b : Nat)`. -/
theorem k5_ceil_div_nat_correct (a b : Nat) (hb : 0 < b) (s : BlockState)
    (hA : s.regs .int [] "a" = some (Tile.scalar (a : Int)))
    (hB : s.regs .int [] "b" = some (Tile.scalar (b : Int))) :
    ∃ s', exec ceilDivCaller.toAlgKernel s = some s' ∧
      s'.regs .int [] "res" = some (Tile.scalar (((a + b - 1) / b : Nat) : Int)) := by
  obtain ⟨s', hExec, hRes⟩ := k5_ceil_div_int_correct (a : Int) (b : Int)
    (Int.natCast_nonneg a) (by omega) s hA hB
  refine ⟨s', hExec, ?_⟩
  have hcast : ((a : Int) + (b : Int) - 1) / (b : Int) = (((a + b - 1) / b : Nat) : Int) := by
    have h1 : (a : Int) + (b : Int) - 1 = (((a + b - 1 : Nat)) : Int) := by omega
    rw [h1]
    exact (Int.natCast_ediv (a + b - 1) b).symm
  simpa [hcast] using hRes

/-! ## K7: `calc_gather_index._kernel` grid-level correctness -/

/-- Plain Lean specification of K7's output written from the host source
(`T04:315-316, 485-494`), not from the kernel body.
`sortedPos` is the permutation produced by `exp_indices.flatten().argsort(stable=True)`:
sorted position `r` originates from flat `(token, k)` index `sortedPos r`, whose
token index is `(sortedPos r).val / topk`. -/
def gatherIndexSpec {ntokens topk : Nat}
    (sortedPos : Equiv.Perm (Fin (ntokens * topk)))
    (rowStart : Nat) (j : Nat) (hj : rowStart + j < ntokens * topk) : Nat :=
  (sortedPos ⟨rowStart + j, hj⟩).val / topk

private def firstAxis (N : Nat) : Fin (Grid.rank ⟨[N]⟩) :=
  ⟨0, by simp [Grid.rank]⟩

private theorem axis_eq_firstAxis {N : Nat} (ax : Fin (Grid.rank ⟨[N]⟩)) :
    ax = firstAxis N := by
  apply Fin.ext
  have h := ax.isLt
  simp [Grid.rank] at h
  simp [firstAxis]

private def gridIdx (N : Nat) (i : Fin N) : GridIndex ⟨[N]⟩ :=
  fun ax => Fin.cast (by rw [axis_eq_firstAxis ax]; rfl) i

private theorem gridIdx_firstAxis (N : Nat) (i : Fin N) :
    gridIdx N i (firstAxis N) = i := rfl

private theorem gridIndex_eq_of_firstAxis {N : Nat} {p q : GridIndex ⟨[N]⟩}
    (h : (p (firstAxis N)).val = (q (firstAxis N)).val) : p = q := by
  funext ax
  rw [axis_eq_firstAxis ax]
  exact Fin.ext h

private theorem withGridIndex_pids0 {N : Nat} (s : BlockState) (idx : GridIndex ⟨[N]⟩) :
    (s.withGridIndex idx).pids 0 = (idx (firstAxis N)).val := by
  simp [BlockState.withGridIndex, GridIndex.toPids, firstAxis, Grid.rank]

/-- Signed 32-bit narrowing (`Op.intToSigned 32`) is the identity on `[0, 2^31)`. -/
private theorem intToSigned32_of_lt {v : Nat} (hv : v < 2 ^ 31) :
    let bits : Nat := ((v : Int) % (2 ^ 32 : Int)).toNat % (2 ^ 32)
    (if 2 * bits < 2 ^ 32 then (bits : Int) else (bits : Int) - (2 ^ 32 : Int)) = (v : Int) := by
  dsimp only
  have hv32 : v < 2 ^ 32 := by omega
  have hmod1 : (v : Int) % (2 ^ 32 : Int) = (v : Int) :=
    Int.emod_eq_of_lt (by omega) (by omega)
  have htoNat : ((v : Int) % (2 ^ 32 : Int)).toNat = v := by
    rw [hmod1]; rfl
  have hbits : ((v : Int) % (2 ^ 32 : Int)).toNat % (2 ^ 32) = v := by
    rw [htoNat, Nat.mod_eq_of_lt hv32]
  rw [hbits]
  have hlt : 2 * v < 2 ^ 32 := by omega
  rw [if_pos hlt]

/-- Foldl over masked stores to pairwise-distinct addresses in `region`:
every active element in `l` lands at its written address, and every cell not
targeted by any active element in `l` is preserved. -/
private theorem foldl_masked_store_distinct {α : Type}
    (region : RegionName) (active : α → Bool) (addr : α → Nat) (val : α → Int) :
    ∀ (l : List α) (s : BlockState),
      (∀ x ∈ l, ∀ y ∈ l, active x = Bool.true → active y = Bool.true → addr x = addr y → val x = val y) →
      (∀ x ∈ l, active x = Bool.true →
        (l.foldl (fun acc i =>
          if active i then acc.writeMemTyped .int region (addr i) (val i) else acc) s).mem
            region (addr x) = MemCell.of .int (val x)) ∧
      (∀ r o, (∀ x ∈ l, active x = Bool.true → (r, o) ≠ (region, addr x)) →
        (l.foldl (fun acc i =>
          if active i then acc.writeMemTyped .int region (addr i) (val i) else acc) s).mem r o =
          s.mem r o)
  | [], s, _ => ⟨fun _ hx => by simp at hx, fun _ _ _ => rfl⟩
  | a :: rest, s, hagree => by
      let step : BlockState → α → BlockState := fun acc i =>
        if active i then acc.writeMemTyped .int region (addr i) (val i) else acc
      have hagreeRest :
          ∀ x ∈ rest, ∀ y ∈ rest, active x = Bool.true → active y = Bool.true → addr x = addr y → val x = val y :=
        fun x hx y hy => hagree x (List.mem_cons_of_mem a hx) y (List.mem_cons_of_mem a hy)
      have ih := foldl_masked_store_distinct region active addr val rest (step s a) hagreeRest
      constructor
      · intro x hx hax
        simp only [List.foldl_cons]
        rcases List.mem_cons.mp hx with rfl | hxrest
        · by_cases hhit : ∃ y ∈ rest, active y = Bool.true ∧ addr y = addr x
          · obtain ⟨y, hy, hay, haddr⟩ := hhit
            have hval := hagree x (List.mem_cons_self ..) y (List.mem_cons_of_mem _ hy) hax hay haddr.symm
            have hih := ih.1 y hy hay
            rw [haddr] at hih
            exact hih.trans (by rw [hval])
          · push Not at hhit
            rw [ih.2 region (addr x) (fun y hy hay heq =>
              hhit y hy hay (congrArg Prod.snd heq).symm)]
            simp [step, hax, BlockState.writeMemTyped]
        · exact ih.1 x hxrest hax
      · intro r o hnot
        simp only [List.foldl_cons]
        rw [ih.2 r o (fun y hy hay => hnot y (List.mem_cons_of_mem a hy) hay)]
        by_cases ha : active a = Bool.true
        · have hne := hnot a (List.mem_cons_self ..) ha
          simp only [step, ha, ↓reduceIte, BlockState.writeMemTyped]
          by_cases hr : r = region
          · subst hr
            have ho : o ≠ addr a := fun h => hne (Prod.ext rfl h)
            simp [ho]
          · simp [hr]
        · simp [step, ha]

private theorem mem_allIndices_1d (B : Nat) (i : TileIndex [B]) :
    i ∈ TileShape.allIndices [B] := by
  cases i with
  | mk lane u =>
      cases u
      simp only [TileShape.allIndices, List.mem_flatMap, List.mem_map]
      refine ⟨lane, List.mem_finRange lane, PUnit.unit, by simp, rfl⟩

/-- Signed (K-T04 follow-up, #1207). Single-program execution of K7 (`VeriTile.Bench.T04._kernel.toAlgKernel`).
For any program `pid`, every active lane `l` (`offset = pid * BLOCK_SIZE + l < ntokens * topk`
with `rowStart ≤ scatter_index[offset] < rowEnd`) stores `offset / topk` at
`gather_index[scatter_index[offset] - rowStart]`, and all other cells are preserved. -/
theorem k7_program_exec
    (scatter_index gather_index : RegionName)
    {BLOCK_SIZE ntokens topk rowStart rowEnd : Nat}
    (hTopk : 0 < topk)
    (hI32 : ntokens ≤ 2 ^ 31)
    (sortedPos : Equiv.Perm (Fin (ntokens * topk)))
    (s : BlockState)
    (hNtokens : s.regs .int [] "ntokens" = some (Tile.scalar (ntokens : Int)))
    (hTopkReg : s.regs .int [] "topk" = some (Tile.scalar (topk : Int)))
    (hRowStart : s.regs .int [] "row_start" = some (Tile.scalar (rowStart : Int)))
    (hRowEnd : s.regs .int [] "row_end" = some (Tile.scalar (rowEnd : Int)))
    (hScatter : ∀ o : Fin (ntokens * topk),
      s.readMemValue .int scatter_index o.val = ((sortedPos.symm o).val : Int)) :
    ∃ t, exec (_kernel scatter_index gather_index BLOCK_SIZE).toAlgKernel s = some t ∧
      (∀ (l : Fin BLOCK_SIZE) (hoff : s.pids 0 * BLOCK_SIZE + l.val < ntokens * topk),
        rowStart ≤ (sortedPos.symm ⟨s.pids 0 * BLOCK_SIZE + l.val, hoff⟩).val →
        (sortedPos.symm ⟨s.pids 0 * BLOCK_SIZE + l.val, hoff⟩).val < rowEnd →
        t.mem gather_index ((sortedPos.symm ⟨s.pids 0 * BLOCK_SIZE + l.val, hoff⟩).val - rowStart) =
          MemCell.of .int ((((s.pids 0 * BLOCK_SIZE + l.val) / topk : Nat) : Int))) ∧
      (∀ r o,
        (∀ (l : Fin BLOCK_SIZE) (hoff : s.pids 0 * BLOCK_SIZE + l.val < ntokens * topk),
          rowStart ≤ (sortedPos.symm ⟨s.pids 0 * BLOCK_SIZE + l.val, hoff⟩).val →
          (sortedPos.symm ⟨s.pids 0 * BLOCK_SIZE + l.val, hoff⟩).val < rowEnd →
          (r, o) ≠ (gather_index, (sortedPos.symm ⟨s.pids 0 * BLOCK_SIZE + l.val, hoff⟩).val - rowStart)) →
        t.mem r o = s.mem r o) := by
  let pid := s.pids 0
  let offFn : TileIndex [BLOCK_SIZE] → Nat := fun idx => pid * BLOCK_SIZE + idx.1.val
  let maskFn : TileIndex [BLOCK_SIZE] → Bool := fun idx => decide (offFn idx < ntokens * topk)
  let scatFn : TileIndex [BLOCK_SIZE] → Int := fun idx =>
    if h : offFn idx < ntokens * topk then ((sortedPos.symm ⟨offFn idx, h⟩).val : Int) else -1
  let tokFn : TileIndex [BLOCK_SIZE] → Int := fun idx => ((offFn idx / topk : Nat) : Int)
  let tokMaskFn : TileIndex [BLOCK_SIZE] → Bool := fun idx =>
    decide ((rowStart : Int) ≤ scatFn idx) && decide (scatFn idx < (rowEnd : Int))
  let addrFn : TileIndex [BLOCK_SIZE] → Nat := fun idx => (scatFn idx - (rowStart : Int)).toNat
  let storeValFn : TileIndex [BLOCK_SIZE] → Int := fun idx =>
    let bits : Nat := (tokFn idx % (2 ^ 32 : Int)).toNat % (2 ^ 32)
    if 2 * bits < 2 ^ 32 then (bits : Int) else (bits : Int) - (2 ^ 32 : Int)
  let s1 := s.setReg "pid" .nat [] (Tile.scalar pid)
  let s2 := s1.setReg "offset" .nat [BLOCK_SIZE] ⟨offFn⟩
  let s3 := s2.setReg "mask" .bool [BLOCK_SIZE] ⟨maskFn⟩
  let s4 := s3.setReg "scatter_idx" .int [BLOCK_SIZE] ⟨scatFn⟩
  let s5 := s4.setReg "token_idx" .int [BLOCK_SIZE] ⟨tokFn⟩
  let s6 := s5.setReg "token_idx_mask" .bool [BLOCK_SIZE] ⟨tokMaskFn⟩
  let t := (TileShape.allIndices [BLOCK_SIZE]).foldl
    (fun acc i => if tokMaskFn i then acc.writeMemTyped .int gather_index (addrFn i) (storeValFn i) else acc) s6
  have hreg_ntok : s2.regs .int [] "ntokens" = some (Tile.scalar (ntokens : Int)) := by
    simp [s2, s1, BlockState.setReg, hNtokens]
  have hreg_topk2 : s2.regs .int [] "topk" = some (Tile.scalar (topk : Int)) := by
    simp [s2, s1, BlockState.setReg, hTopkReg]
  have hreg_topk4 : s4.regs .int [] "topk" = some (Tile.scalar (topk : Int)) := by
    simp [s4, s3, s2, s1, BlockState.setReg, hTopkReg]
  have hreg_rs5 : s5.regs .int [] "row_start" = some (Tile.scalar (rowStart : Int)) := by
    simp [s5, s4, s3, s2, s1, BlockState.setReg, hRowStart]
  have hreg_re5 : s5.regs .int [] "row_end" = some (Tile.scalar (rowEnd : Int)) := by
    simp [s5, s4, s3, s2, s1, BlockState.setReg, hRowEnd]
  have hreg_rs6 : s6.regs .int [] "row_start" = some (Tile.scalar (rowStart : Int)) := by
    simp [s6, BlockState.setReg, hreg_rs5]
  have hmem3 : s3.mem = s.mem := rfl
  have hmem6 : s6.mem = s.mem := rfl
  have hstep1 : stepStmt (Stmt.assign .nat [] "pid" (Op.programId 0)) s = some s1 := by
    simp [stepStmt, s1, pid]
  have hstep2 : stepStmt
      (Stmt.assign .nat [BLOCK_SIZE] "offset"
        (Op.add .nat .scalarL
          (Op.mul .nat .nil (Op.ref .nat [] "pid") (Op.constNat BLOCK_SIZE))
          (Op.arange BLOCK_SIZE))) s1 = some s2 := by
    have hpid1 : s1.regs .nat [] "pid" = some (Tile.scalar pid) := by
      simp [s1, BlockState.setReg]
    simp only [stepStmt, evalOp, hpid1]
    rfl
  have hstep3 : stepStmt
      (Stmt.assign .bool [BLOCK_SIZE] "mask"
        (Op.lt .int .scalarR
          (Op.ref .nat [BLOCK_SIZE] "offset").castNatToInt
          (Op.mul .int .nil (Op.ref .int [] "ntokens") (Op.ref .int [] "topk")))) s2 = some s3 := by
    have hoff2 : s2.regs .nat [BLOCK_SIZE] "offset" = some ⟨offFn⟩ := by
      simp [s2, BlockState.setReg]
    have hev : evalOp
        (Op.lt .int .scalarR
          (Op.ref .nat [BLOCK_SIZE] "offset").castNatToInt
          (Op.mul .int .nil (Op.ref .int [] "ntokens") (Op.ref .int [] "topk"))) s2 =
        some ⟨maskFn⟩ := by
      simp [evalOp, hoff2, hreg_ntok, hreg_topk2]
      ext idx
      simp [ComparableDType.lt, NumericDType.mul, maskFn]
      rw [← Int.natCast_mul, Int.ofNat_lt]
    simp [stepStmt, hev, s3]
  have hstep4 : stepStmt
      (Stmt.assign .int [BLOCK_SIZE] "scatter_idx"
        (Op.load .int (MemAccess.region (Region.cast scatter_index) (Op.ref .nat [BLOCK_SIZE] "offset"))
          (MaskOpt.maskOther (Op.ref .bool [BLOCK_SIZE] "mask")
            ((Op.constInt (-1)).broadcast [BLOCK_SIZE])))) s3 = some s4 := by
    have hoff3 : s3.regs .nat [BLOCK_SIZE] "offset" = some ⟨offFn⟩ := by
      simp [s3, s2, BlockState.setReg]
    have hmask3 : s3.regs .bool [BLOCK_SIZE] "mask" = some ⟨maskFn⟩ := by
      simp [s3, BlockState.setReg]
    have hev : evalOp
        (Op.load .int (MemAccess.region (Region.cast scatter_index) (Op.ref .nat [BLOCK_SIZE] "offset"))
          (MaskOpt.maskOther (Op.ref .bool [BLOCK_SIZE] "mask")
            ((Op.constInt (-1)).broadcast [BLOCK_SIZE]))) s3 =
        some ⟨scatFn⟩ := by
      simp [evalOp, hoff3, hmask3]
      ext idx
      by_cases hlt : offFn idx < ntokens * topk
      · have hread : s3.readMemValue .int scatter_index (offFn idx) =
            ((sortedPos.symm ⟨offFn idx, hlt⟩).val : Int) := by
          simpa [BlockState.readMemValue, hmem3] using hScatter ⟨offFn idx, hlt⟩
        simp [maskFn, scatFn, hlt, hread]
      · simp [maskFn, scatFn, hlt]
    simp [stepStmt, hev, s4]
  have hstep5 : stepStmt
      (Stmt.assign .int [BLOCK_SIZE] "token_idx"
        (Op.tritonDiv .int .scalarR
          (Op.ref .nat [BLOCK_SIZE] "offset").castNatToInt
          (Op.intRequire (.ne .int .nil (Op.ref .int [] "topk") (.constInt 0)) (Op.ref .int [] "topk")))) s4 = some s5 := by
    have hoff4 : s4.regs .nat [BLOCK_SIZE] "offset" = some ⟨offFn⟩ := by
      simp [s4, s3, s2, BlockState.setReg]
    have hev : evalOp
        (Op.tritonDiv .int .scalarR
          (Op.ref .nat [BLOCK_SIZE] "offset").castNatToInt
          (Op.intRequire (.ne .int .nil (Op.ref .int [] "topk") (.constInt 0)) (Op.ref .int [] "topk"))) s4 =
        some ⟨tokFn⟩ := by
      have guard : evalOp
          (Op.intRequire (.ne .int .nil (Op.ref .int [] "topk") (.constInt 0)) (Op.ref .int [] "topk")) s4 =
          some (Tile.scalar (topk : Int)) := by
        simp [evalOp, hreg_topk4, Tile.cop, Tile.scalar, ComparableDType.ne, TileShape.allIndices,
          Broadcast.leftIndex, Broadcast.rightIndex, hTopk.ne', -Tile.scalar_eta]
      simp [Op.tritonDiv, Op.truncDiv, guard, evalOp, hoff4]
      ext idx
      cases idx with
      | mk lane u =>
          cases u
          have hnn : ¬ ((offFn (lane, PUnit.unit) : Int) < 0) := by omega
          simp [Tile.select, NumericDType.add, ComparableDType.lt, IntegralDType.floorDiv,
            hnn, tokFn, Int.natCast_ediv]
    simp [stepStmt, hev, s5]
  have hstep6 : stepStmt
      (Stmt.assign .bool [BLOCK_SIZE] "token_idx_mask"
        (Op.boolAnd Broadcast.nil.consSame
          (Op.ge .int .scalarR (Op.ref .int [BLOCK_SIZE] "scatter_idx") (Op.ref .int [] "row_start"))
          (Op.lt .int .scalarR (Op.ref .int [BLOCK_SIZE] "scatter_idx") (Op.ref .int [] "row_end"))))
      s5 = some s6 := by
    have hsc5 : s5.regs .int [BLOCK_SIZE] "scatter_idx" = some ⟨scatFn⟩ := by
      simp [s5, s4, BlockState.setReg]
    have hev : evalOp
        (Op.boolAnd Broadcast.nil.consSame
          (Op.ge .int .scalarR (Op.ref .int [BLOCK_SIZE] "scatter_idx") (Op.ref .int [] "row_start"))
          (Op.lt .int .scalarR (Op.ref .int [BLOCK_SIZE] "scatter_idx") (Op.ref .int [] "row_end")))
        s5 = some ⟨tokMaskFn⟩ := by
      simp [evalOp, hsc5, hreg_rs5, hreg_re5]
      ext idx
      cases idx with
      | mk lane u =>
          cases u
          simp [ComparableDType.ge, ComparableDType.lt, tokMaskFn]
    simp [stepStmt, hev, s6]
  have hstep7 : stepStmt
      (Stmt.store .int [BLOCK_SIZE]
        (MemAccess.region (Region.cast gather_index)
          (Op.sub .int .scalarR (Op.ref .int [BLOCK_SIZE] "scatter_idx")
            (Op.ref .int [] "row_start")).castIntToNat)
        (Op.intToSigned 32 (Op.ref .int [BLOCK_SIZE] "token_idx"))
        (MaskOpt.mask (Op.ref .bool [BLOCK_SIZE] "token_idx_mask"))) s6 = some t := by
    have hsc6 : s6.regs .int [BLOCK_SIZE] "scatter_idx" = some ⟨scatFn⟩ := by
      simp [s6, s5, s4, BlockState.setReg]
    have htok6 : s6.regs .int [BLOCK_SIZE] "token_idx" = some ⟨tokFn⟩ := by
      simp [s6, s5, BlockState.setReg]
    have htm6 : s6.regs .bool [BLOCK_SIZE] "token_idx_mask" = some ⟨tokMaskFn⟩ := by
      simp [s6, BlockState.setReg]
    have hvalEval : evalOp (Op.intToSigned 32 (Op.ref .int [BLOCK_SIZE] "token_idx")) s6 =
        some ⟨storeValFn⟩ := by
      simp [Op.intToSigned, Op.unsignedToInt, Op.intToUnsigned, Op.natToUnsigned, evalOp, htok6]
      ext idx
      cases idx with
      | mk lane u =>
          cases u
          simp [Tile.select, NumericDType.mul, NumericDType.sub, ComparableDType.lt,
            IntegralDType.mod, storeValFn]
    have hoffEval : evalOp
        (Op.sub .int .scalarR (Op.ref .int [BLOCK_SIZE] "scatter_idx")
          (Op.ref .int [] "row_start")).castIntToNat s6 = some ⟨addrFn⟩ := by
      simp [evalOp, hsc6, hreg_rs6]
      ext idx
      cases idx with
      | mk lane u =>
          cases u
          simp [NumericDType.sub, addrFn]
    simp [stepStmt, hvalEval, hoffEval, htm6, Region.cast, t]
  have hExec : exec (_kernel scatter_index gather_index BLOCK_SIZE).toAlgKernel s = some t := by
    change stepStmts (_kernel scatter_index gather_index BLOCK_SIZE).toAlgKernel.body s = some t
    unfold _kernel ComputeKernel.toAlgKernel
    simp [stepStmts, hstep1, hstep2, hstep3, hstep4, hstep5, hstep6, hstep7]
  have htokMask_iff : ∀ idx : TileIndex [BLOCK_SIZE],
      tokMaskFn idx = Bool.true ↔
        ∃ h : offFn idx < ntokens * topk,
          rowStart ≤ (sortedPos.symm ⟨offFn idx, h⟩).val ∧
          (sortedPos.symm ⟨offFn idx, h⟩).val < rowEnd := by
    intro idx
    by_cases hlt : offFn idx < ntokens * topk
    · simp [tokMaskFn, scatFn, hlt]
    · have hneg : ¬ ((rowStart : Int) ≤ -1) := by omega
      simp [tokMaskFn, scatFn, hlt, hneg]
  have hstoreVal_active : ∀ idx : TileIndex [BLOCK_SIZE],
      tokMaskFn idx = Bool.true → storeValFn idx = ((offFn idx / topk : Nat) : Int) := by
    intro idx hact
    obtain ⟨hlt, _, _⟩ := (htokMask_iff idx).mp hact
    have hdiv : offFn idx / topk < ntokens := (Nat.div_lt_iff_lt_mul hTopk).mpr hlt
    have hv : offFn idx / topk < 2 ^ 31 := lt_of_lt_of_le hdiv hI32
    simpa [storeValFn, tokFn] using intToSigned32_of_lt hv
  have hagree : ∀ x ∈ TileShape.allIndices [BLOCK_SIZE], ∀ y ∈ TileShape.allIndices [BLOCK_SIZE],
      tokMaskFn x = Bool.true → tokMaskFn y = Bool.true → addrFn x = addrFn y → storeValFn x = storeValFn y := by
    intro x _ y _ hax hay haddr
    obtain ⟨hltx, hrsx, _⟩ := (htokMask_iff x).mp hax
    obtain ⟨hlty, hrsy, _⟩ := (htokMask_iff y).mp hay
    have hax' : addrFn x = (sortedPos.symm ⟨offFn x, hltx⟩).val - rowStart := by
      simp [addrFn, scatFn, hltx]
    have hay' : addrFn y = (sortedPos.symm ⟨offFn y, hlty⟩).val - rowStart := by
      simp [addrFn, scatFn, hlty]
    have hposEq : (sortedPos.symm ⟨offFn x, hltx⟩).val = (sortedPos.symm ⟨offFn y, hlty⟩).val := by
      omega
    have hoffEq : offFn x = offFn y :=
      congrArg Fin.val (sortedPos.symm.injective (Fin.ext hposEq))
    rw [hstoreVal_active x hax, hstoreVal_active y hay, hoffEq]
  have hfold := foldl_masked_store_distinct gather_index tokMaskFn addrFn storeValFn
    (TileShape.allIndices [BLOCK_SIZE]) s6 hagree
  refine ⟨t, hExec, ?_, ?_⟩
  · intro l hoff hrs hre
    let idx : TileIndex [BLOCK_SIZE] := (l, PUnit.unit)
    have hact : tokMaskFn idx = Bool.true := (htokMask_iff idx).mpr ⟨hoff, hrs, hre⟩
    have haddr : addrFn idx = (sortedPos.symm ⟨pid * BLOCK_SIZE + l.val, hoff⟩).val - rowStart := by
      dsimp only [addrFn, scatFn, offFn, idx]
      rw [dif_pos hoff]
      omega
    have hmem := hfold.1 idx (mem_allIndices_1d BLOCK_SIZE idx) hact
    rw [haddr, hstoreVal_active idx hact] at hmem
    exact hmem
  · intro r o hnot
    have hnot' : ∀ x ∈ TileShape.allIndices [BLOCK_SIZE], tokMaskFn x = Bool.true →
        (r, o) ≠ (gather_index, addrFn x) := by
      intro x _ hax
      obtain ⟨hlt, hrs, hre⟩ := (htokMask_iff x).mp hax
      have haddr : addrFn x = (sortedPos.symm ⟨offFn x, hlt⟩).val - rowStart := by
        simp [addrFn, scatFn, hlt]
      rw [haddr]
      exact hnot x.1 hlt hrs hre
    simpa [hmem6] using hfold.2 r o hnot'

/-- Signed (K-T04 follow-up, #1207). Grid-level (`Kernel.GridLaunchedOrdinary`) correctness of K7
(`VeriTile.Bench.T04._kernel`, `T04:296-313`) over the complete quoted body.
For every host launch satisfying the T04 launch premises (`T04:288-332, 473-486`):
1. An ordinary disjoint grid launch exists (non-vacuous).
2. For every ordinary grid launch `sFinal`, every output cell `j < rowEnd - rowStart`
   holds `gatherIndexSpec sortedPos rowStart j _ = (sortedPos (rowStart + j)) / topk`.
3. Every cell outside `gather_index[0 .. rowEnd - rowStart)` is unchanged.
`_hDistinct : scatter_index ≠ gather_index` is not used by the proof: ordinary
launches run every program on the initial memory and do not track reads, so the
statement excludes aliased buffers, for which a real launch races (K7 programs
store into cells other programs load).
Real (dtype-erased) integer semantics; no floating-point claim. -/
theorem k7_grid_correct
    (scatter_index gather_index : RegionName)
    (_hDistinct : scatter_index ≠ gather_index)
    {BLOCK_SIZE ntokens topk rowStart rowEnd gridSize : Nat}
    (hTopk : 0 < topk)
    (hBlock : 0 < BLOCK_SIZE)
    (hRowEnd : rowEnd ≤ ntokens * topk)
    (hI32 : ntokens ≤ 2 ^ 31)
    (hGridCover : ntokens * topk ≤ gridSize * BLOCK_SIZE)
    (sortedPos : Equiv.Perm (Fin (ntokens * topk)))
    (s : BlockState)
    (hNtokens : s.regs .int [] "ntokens" = some (Tile.scalar (ntokens : Int)))
    (hTopkReg : s.regs .int [] "topk" = some (Tile.scalar (topk : Int)))
    (hRowStart : s.regs .int [] "row_start" = some (Tile.scalar (rowStart : Int)))
    (hRowEndReg : s.regs .int [] "row_end" = some (Tile.scalar (rowEnd : Int)))
    (hScatter : ∀ o : Fin (ntokens * topk),
      s.readMemValue .int scatter_index o.val = ((sortedPos.symm o).val : Int)) :
    let k := (_kernel scatter_index gather_index BLOCK_SIZE).toAlgKernel
    let grid : Grid := ⟨[gridSize]⟩
    (∃ final, Nonempty (Kernel.GridLaunchedOrdinary k grid s final)) ∧
    ∀ sFinal, Kernel.GridLaunchedOrdinary k grid s sFinal →
      (∀ (j : Nat) (hj : j < rowEnd - rowStart),
        sFinal.mem gather_index j =
          MemCell.of .int
            ((gatherIndexSpec sortedPos rowStart j (by omega) : Nat) : Int)) ∧
      (∀ r o, (r ≠ gather_index ∨ rowEnd - rowStart ≤ o) → sFinal.mem r o = s.mem r o) := by
  classical
  dsimp only
  let k := (_kernel scatter_index gather_index BLOCK_SIZE).toAlgKernel
  let grid : Grid := ⟨[gridSize]⟩
  let progWrites (idx : GridIndex grid) : WriteFootprint := fun addr =>
    ∃ (l : Fin BLOCK_SIZE) (hoff : (idx (firstAxis gridSize)).val * BLOCK_SIZE + l.val < ntokens * topk),
      rowStart ≤ (sortedPos.symm ⟨(idx (firstAxis gridSize)).val * BLOCK_SIZE + l.val, hoff⟩).val ∧
      (sortedPos.symm ⟨(idx (firstAxis gridSize)).val * BLOCK_SIZE + l.val, hoff⟩).val < rowEnd ∧
      addr = (gather_index, (sortedPos.symm ⟨(idx (firstAxis gridSize)).val * BLOCK_SIZE + l.val, hoff⟩).val - rowStart)
  have hrun : ∀ idx : GridIndex grid,
      ∃ t, exec k (s.withGridIndex idx) = some t ∧
        (∀ (l : Fin BLOCK_SIZE) (hoff : (idx (firstAxis gridSize)).val * BLOCK_SIZE + l.val < ntokens * topk),
          rowStart ≤ (sortedPos.symm ⟨(idx (firstAxis gridSize)).val * BLOCK_SIZE + l.val, hoff⟩).val →
          (sortedPos.symm ⟨(idx (firstAxis gridSize)).val * BLOCK_SIZE + l.val, hoff⟩).val < rowEnd →
          t.mem gather_index ((sortedPos.symm ⟨(idx (firstAxis gridSize)).val * BLOCK_SIZE + l.val, hoff⟩).val - rowStart) =
            MemCell.of .int
              ((((idx (firstAxis gridSize)).val * BLOCK_SIZE + l.val) / topk : Nat) : Int)) ∧
        (∀ r o, ¬ progWrites idx (r, o) → t.mem r o = s.mem r o) := by
    intro idx
    have hpid := withGridIndex_pids0 s idx
    obtain ⟨t, hExec, hW, hF⟩ := k7_program_exec scatter_index gather_index hTopk hI32 sortedPos
      (s.withGridIndex idx) hNtokens hTopkReg hRowStart hRowEndReg hScatter
    refine ⟨t, hExec, ?_, ?_⟩
    · intro l hoff hrs hre
      simpa only [hpid] using hW l (by simpa only [hpid] using hoff)
        (by simpa only [hpid] using hrs) (by simpa only [hpid] using hre)
    · intro r o hnot
      have hnot' : ∀ (l : Fin BLOCK_SIZE)
          (hoff : (s.withGridIndex idx).pids 0 * BLOCK_SIZE + l.val < ntokens * topk),
          rowStart ≤ (sortedPos.symm ⟨(s.withGridIndex idx).pids 0 * BLOCK_SIZE + l.val, hoff⟩).val →
          (sortedPos.symm ⟨(s.withGridIndex idx).pids 0 * BLOCK_SIZE + l.val, hoff⟩).val < rowEnd →
          (r, o) ≠ (gather_index, (sortedPos.symm ⟨(s.withGridIndex idx).pids 0 * BLOCK_SIZE + l.val, hoff⟩).val - rowStart) := by
        intro l hoff hrs hre heq
        exact hnot ⟨l, by simpa only [hpid] using hoff,
          by simpa only [hpid] using hrs, by simpa only [hpid] using hre,
          by simpa only [hpid] using heq⟩
      simpa only [BlockState.withGridIndex] using hF r o hnot'
  let frames : Kernel.GridFrames k grid s := fun idx => {
    final := (hrun idx).choose
    h_exec := (hrun idx).choose_spec.1
    writes := progWrites idx
    h_writeWithin := fun r o hnot => ((hrun idx).choose_spec.2.2 r o hnot).symm
  }
  have hdisjoint : Kernel.GridWritesDisjoint frames := by
    intro p q hne addr hp hq
    obtain ⟨lp, hoffp, hrsp, _, heqp⟩ := hp
    obtain ⟨lq, hoffq, hrsq, _, heqq⟩ := hq
    have hsubEq : (sortedPos.symm ⟨(p (firstAxis gridSize)).val * BLOCK_SIZE + lp.val, hoffp⟩).val - rowStart =
        (sortedPos.symm ⟨(q (firstAxis gridSize)).val * BLOCK_SIZE + lq.val, hoffq⟩).val - rowStart :=
      congrArg Prod.snd (heqp.symm.trans heqq)
    have hposEq : (sortedPos.symm ⟨(p (firstAxis gridSize)).val * BLOCK_SIZE + lp.val, hoffp⟩).val =
        (sortedPos.symm ⟨(q (firstAxis gridSize)).val * BLOCK_SIZE + lq.val, hoffq⟩).val := by omega
    have hoffEq : (p (firstAxis gridSize)).val * BLOCK_SIZE + lp.val =
        (q (firstAxis gridSize)).val * BLOCK_SIZE + lq.val :=
      congrArg Fin.val (sortedPos.symm.injective (Fin.ext hposEq))
    have hpidEq : (p (firstAxis gridSize)).val = (q (firstAxis gridSize)).val := by
      have hdiv : ((p (firstAxis gridSize)).val * BLOCK_SIZE + lp.val) / BLOCK_SIZE =
          ((q (firstAxis gridSize)).val * BLOCK_SIZE + lq.val) / BLOCK_SIZE :=
        congrArg (· / BLOCK_SIZE) hoffEq
      rw [Nat.mul_comm _ BLOCK_SIZE, Nat.mul_comm _ BLOCK_SIZE,
        Nat.mul_add_div hBlock, Nat.mul_add_div hBlock,
        Nat.div_eq_of_lt lp.isLt, Nat.div_eq_of_lt lq.isLt, Nat.add_zero, Nat.add_zero] at hdiv
      exact hdiv
    exact hne (gridIndex_eq_of_firstAxis hpidEq)
  refine ⟨⟨Kernel.mergeFrames grid s frames, ⟨⟨frames, hdisjoint, rfl⟩⟩⟩, ?_⟩
  intro sFinal hLaunch
  have hDet : ∀ m : GridIndex grid,
      (∀ (l : Fin BLOCK_SIZE) (hoff : (m (firstAxis gridSize)).val * BLOCK_SIZE + l.val < ntokens * topk),
        rowStart ≤ (sortedPos.symm ⟨(m (firstAxis gridSize)).val * BLOCK_SIZE + l.val, hoff⟩).val →
        (sortedPos.symm ⟨(m (firstAxis gridSize)).val * BLOCK_SIZE + l.val, hoff⟩).val < rowEnd →
        (hLaunch.frames m).final.mem gather_index
            ((sortedPos.symm ⟨(m (firstAxis gridSize)).val * BLOCK_SIZE + l.val, hoff⟩).val - rowStart) =
          MemCell.of .int
            ((((m (firstAxis gridSize)).val * BLOCK_SIZE + l.val) / topk : Nat) : Int)) ∧
      (∀ r o, ¬ progWrites m (r, o) → (hLaunch.frames m).final.mem r o = s.mem r o) := by
    intro m
    obtain ⟨t, hExec, h1, h2⟩ := hrun m
    have h := (hLaunch.frames m).h_exec
    rw [hExec, Option.some.injEq] at h
    rw [← h]
    exact ⟨h1, h2⟩
  constructor
  · intro j hj
    have hposLt : rowStart + j < ntokens * topk := by omega
    let off := (sortedPos ⟨rowStart + j, hposLt⟩).val
    have hoffLt : off < ntokens * topk := (sortedPos ⟨rowStart + j, hposLt⟩).isLt
    have hpidLt : off / BLOCK_SIZE < gridSize :=
      (Nat.div_lt_iff_lt_mul hBlock).mpr (lt_of_lt_of_le hoffLt hGridCover)
    let idx := gridIdx gridSize ⟨off / BLOCK_SIZE, hpidLt⟩
    let lane : Fin BLOCK_SIZE := ⟨off % BLOCK_SIZE, Nat.mod_lt off hBlock⟩
    have hoffDecomp : (idx (firstAxis gridSize)).val * BLOCK_SIZE + lane.val = off := by
      simp only [idx, gridIdx_firstAxis, lane]
      rw [Nat.mul_comm]
      exact Nat.div_add_mod off BLOCK_SIZE
    have hsymm : (sortedPos.symm ⟨(idx (firstAxis gridSize)).val * BLOCK_SIZE + lane.val,
        by omega⟩).val = rowStart + j := by
      have hfin : (⟨(idx (firstAxis gridSize)).val * BLOCK_SIZE + lane.val, by omega⟩ :
          Fin (ntokens * topk)) = sortedPos ⟨rowStart + j, hposLt⟩ := Fin.ext hoffDecomp
      rw [hfin, Equiv.symm_apply_apply]
    have hval : (hLaunch.frames idx).final.mem gather_index j =
        MemCell.of .int ((gatherIndexSpec sortedPos rowStart j hposLt : Nat) : Int) := by
      have h1 := (hDet idx).1 lane (by omega) (by omega) (by omega)
      have hsub : (sortedPos.symm ⟨(idx (firstAxis gridSize)).val * BLOCK_SIZE + lane.val, by omega⟩).val -
          rowStart = j := by omega
      rw [hsub, hoffDecomp] at h1
      exact h1
    by_cases hw : (hLaunch.frames idx).writes (gather_index, j)
    · rw [hLaunch.observeOrdinaryCell idx gather_index j hw, hval]
    · have hs : s.mem gather_index j =
          MemCell.of .int ((gatherIndexSpec sortedPos rowStart j hposLt : Nat) : Int) := by
        rw [← hval]
        exact (Kernel.execFrame_mem_eq_initial_of_not_writes idx (hLaunch.frames idx)
          gather_index j hw).symm
      by_cases hfp : Kernel.GridWriteFootprint hLaunch.frames (gather_index, j)
      · obtain ⟨m, hm⟩ := hfp
        have hmi : m ≠ idx := fun h => hw (h ▸ hm)
        have hnotm : ¬ progWrites m (gather_index, j) := by
          intro hpm
          have hpidx : progWrites idx (gather_index, j) :=
            ⟨lane, by omega, by omega, by omega, by simp [hsymm]⟩
          exact hdisjoint m idx hmi (gather_index, j) hpm hpidx
        rw [hLaunch.observeOrdinaryCell m gather_index j hm,
          (hDet m).2 gather_index j hnotm, hs]
      · rw [hLaunch.observeUnwrittenCell gather_index j hfp, hs]
  · intro r o hout
    by_cases hfp : Kernel.GridWriteFootprint hLaunch.frames (r, o)
    · obtain ⟨m, hm⟩ := hfp
      have hnotm : ¬ progWrites m (r, o) := by
        intro ⟨_, _, hrs, hre, heq⟩
        have hr : r = gather_index := congrArg Prod.fst heq
        have ho : o = (sortedPos.symm _).val - rowStart := congrArg Prod.snd heq
        rcases hout with hne | hge
        · exact hne hr
        · omega
      rw [hLaunch.observeOrdinaryCell m r o hm, (hDet m).2 r o hnotm]
    · exact hLaunch.observeUnwrittenCell r o hfp

/-- Host `triton.cdiv(ntokens * topk, BLOCK_SIZE)` grid covers `ntokens * topk`. -/
theorem cdiv_covers (N B : Nat) (hB : 0 < B) : N ≤ ((N + B - 1) / B) * B := by
  by_cases hN : N = 0
  · subst hN; simp
  · have hmod : ((N + B - 1) / B) * B + (N + B - 1) % B = N + B - 1 := by
      rw [Nat.mul_comm]; exact Nat.div_add_mod (N + B - 1) B
    have hlt := Nat.mod_lt (N + B - 1) hB
    omega

/-- Signed (K-T04 follow-up, #1207). Specialization of `k7_grid_correct` to the exact T04 host launch
(`T04:321-331, 485-486`): `grid = (triton.cdiv(ntokens * topk, BLOCK_SIZE),)`,
`row_start = 0`, `row_end = ntokens * topk`.
`_hDistinct : scatter_index ≠ gather_index` is not used by the proof: ordinary
launches run every program on the initial memory and do not track reads, so the
statement excludes aliased buffers, for which a real launch races (K7 programs
store into cells other programs load). -/
theorem k7_host_launch_correct
    (scatter_index gather_index : RegionName)
    (_hDistinct : scatter_index ≠ gather_index)
    {BLOCK_SIZE ntokens topk : Nat}
    (hTopk : 0 < topk)
    (hBlock : 0 < BLOCK_SIZE)
    (hI32 : ntokens ≤ 2 ^ 31)
    (sortedPos : Equiv.Perm (Fin (ntokens * topk)))
    (s : BlockState)
    (hNtokens : s.regs .int [] "ntokens" = some (Tile.scalar (ntokens : Int)))
    (hTopkReg : s.regs .int [] "topk" = some (Tile.scalar (topk : Int)))
    (hRowStart : s.regs .int [] "row_start" = some (Tile.scalar (0 : Int)))
    (hRowEndReg : s.regs .int [] "row_end" = some (Tile.scalar ((ntokens * topk : Nat) : Int)))
    (hScatter : ∀ o : Fin (ntokens * topk),
      s.readMemValue .int scatter_index o.val = ((sortedPos.symm o).val : Int)) :
    let k := (_kernel scatter_index gather_index BLOCK_SIZE).toAlgKernel
    let gridSize := (ntokens * topk + BLOCK_SIZE - 1) / BLOCK_SIZE
    let grid : Grid := ⟨[gridSize]⟩
    (∃ final, Nonempty (Kernel.GridLaunchedOrdinary k grid s final)) ∧
    ∀ sFinal, Kernel.GridLaunchedOrdinary k grid s sFinal →
      (∀ (j : Nat) (hj : j < ntokens * topk),
        sFinal.mem gather_index j =
          MemCell.of .int ((gatherIndexSpec sortedPos 0 j (by omega) : Nat) : Int)) ∧
      (∀ r o, (r ≠ gather_index ∨ ntokens * topk ≤ o) → sFinal.mem r o = s.mem r o) := by
  simpa using k7_grid_correct scatter_index gather_index _hDistinct hTopk hBlock (le_refl _) hI32
    (cdiv_covers (ntokens * topk) BLOCK_SIZE hBlock) sortedPos s
    hNtokens hTopkReg hRowStart hRowEndReg hScatter

#axiomsClean ceilDivCaller_uses_k5
#axiomsClean k5_ceil_div_int_correct
#axiomsClean k5_ceil_div_nat_correct
#axiomsClean k7_program_exec
#axiomsClean k7_grid_correct
#axiomsClean k7_host_launch_correct

end VeriTile.Bench.T04.Proofs.LocalHelpers

#stmtSurfaceSubset VeriTile.Bench.T04.Proofs.LocalHelpers.ceilDivCaller_uses_k5 ⊆
  [VeriTile.Bench.T04.Proofs.LocalHelpers.ceilDivCaller, VeriTile.Bench.T04.ceil_div,
   VeriTile.Dist.Frontend.TritonExt.SourceHelpers.ceilDiv, VeriTile.Triton.Broadcast.nil,
   VeriTile.Triton.ComputeKernel.toAlgKernel, VeriTile.Triton.IntegralDType.int,
   VeriTile.Triton.Kernel.body, VeriTile.Triton.NumericDType.int, VeriTile.Triton.Op.add,
   VeriTile.Triton.Op.constInt, VeriTile.Triton.Op.ref, VeriTile.Triton.Op.sub,
   VeriTile.Triton.Op.intRequire, VeriTile.Triton.Op.ne, VeriTile.Triton.ComparableDType.int,
   VeriTile.Triton.Op.tritonDiv, VeriTile.Triton.StatementJitFunction, VeriTile.Triton.Stmt,
   VeriTile.Triton.Stmt.assign, VeriTile.Triton.TileDType.int]

#stmtSurfaceSubset VeriTile.Bench.T04.Proofs.LocalHelpers.k5_ceil_div_int_correct ⊆
  [VeriTile.Bench.T04.Proofs.LocalHelpers.ceilDivCaller, VeriTile.Triton.BlockState,
   VeriTile.Triton.BlockState.regs, VeriTile.Triton.ComputeKernel.toAlgKernel,
   VeriTile.Triton.Tile, VeriTile.Triton.Tile.scalar, VeriTile.Triton.TileCarrier,
   VeriTile.Triton.TileDType.int, VeriTile.Triton.exec]

#stmtSurfaceSubset VeriTile.Bench.T04.Proofs.LocalHelpers.k5_ceil_div_nat_correct ⊆
  [VeriTile.Bench.T04.Proofs.LocalHelpers.ceilDivCaller, VeriTile.Triton.BlockState,
   VeriTile.Triton.BlockState.regs, VeriTile.Triton.ComputeKernel.toAlgKernel,
   VeriTile.Triton.Tile, VeriTile.Triton.Tile.scalar, VeriTile.Triton.TileDType.int,
   VeriTile.Triton.exec]

#stmtSurfaceSubset VeriTile.Bench.T04.Proofs.LocalHelpers.k7_program_exec ⊆
  [VeriTile.Bench.T04._kernel, VeriTile.Triton.BlockState, VeriTile.Triton.BlockState.mem,
   VeriTile.Triton.BlockState.pids, VeriTile.Triton.BlockState.readMemValue,
   VeriTile.Triton.BlockState.regs, VeriTile.Triton.ComputeKernel.toAlgKernel,
   VeriTile.Triton.MemCell, VeriTile.Triton.MemCell.of, VeriTile.Triton.RegionName,
   VeriTile.Triton.Tile, VeriTile.Triton.Tile.scalar, VeriTile.Triton.TileCarrier,
   VeriTile.Triton.TileDType.int, VeriTile.Triton.exec]

#stmtSurfaceSubset VeriTile.Bench.T04.Proofs.LocalHelpers.k7_grid_correct ⊆
  [VeriTile.Bench.T04.Proofs.LocalHelpers.gatherIndexSpec,
   VeriTile.Bench.T04.Proofs.LocalHelpers.k7_grid_correct._proof_1, VeriTile.Bench.T04._kernel,
   VeriTile.Triton.AlgKernel, VeriTile.Triton.BlockState, VeriTile.Triton.BlockState.mem,
   VeriTile.Triton.BlockState.readMemValue, VeriTile.Triton.BlockState.regs,
   VeriTile.Triton.ComputeKernel.toAlgKernel, VeriTile.Triton.Grid, VeriTile.Triton.Grid.mk,
   VeriTile.Triton.Kernel.GridLaunchedOrdinary, VeriTile.Triton.MemCell,
   VeriTile.Triton.MemCell.of, VeriTile.Triton.RegionName, VeriTile.Triton.Tile,
   VeriTile.Triton.Tile.scalar, VeriTile.Triton.TileCarrier, VeriTile.Triton.TileDType.int]

#stmtSurfaceSubset VeriTile.Bench.T04.Proofs.LocalHelpers.k7_host_launch_correct ⊆
  [VeriTile.Bench.T04.Proofs.LocalHelpers.gatherIndexSpec,
   VeriTile.Bench.T04.Proofs.LocalHelpers.k7_host_launch_correct._proof_1,
   VeriTile.Bench.T04._kernel, VeriTile.Triton.AlgKernel, VeriTile.Triton.BlockState,
   VeriTile.Triton.BlockState.mem, VeriTile.Triton.BlockState.readMemValue,
   VeriTile.Triton.BlockState.regs, VeriTile.Triton.ComputeKernel.toAlgKernel,
   VeriTile.Triton.Grid, VeriTile.Triton.Grid.mk, VeriTile.Triton.Kernel.GridLaunchedOrdinary,
   VeriTile.Triton.MemCell, VeriTile.Triton.MemCell.of, VeriTile.Triton.RegionName,
   VeriTile.Triton.Tile, VeriTile.Triton.Tile.scalar, VeriTile.Triton.TileCarrier,
   VeriTile.Triton.TileDType.int]
