import bench.dist.tutorials.T04.Proofs.LocalHelpers
import VeriTile.Meta.StatementAudit

/-! Concrete clients and one-token negative checks for #1207 (T04 K5 `ceil_div`
and K7 `calc_gather_index._kernel`):
- K5 client: instantiates `k5_ceil_div_nat_correct` on K6's default `BM = 16`.
- K5 negative check: 1-token mutation `(a + b - 0) // b` disagrees
  with `(a + b - 1) / b` at `a = 16, b = 16` (`2 ≠ 1`).
- K7 client: instantiates `k7_host_launch_correct` on a concrete 2-program grid
  (`ntokens = 3, topk = 2, BLOCK_SIZE = 4, gridSize = 2`) with a nontrivial
  expert-sort permutation (`sortedPos = [5, 2, 1, 4, 3, 0]`, so `gather[0] = 2`),
  reading back all 6 `gather_index` cells plus untouched out-of-range and input cells.
- K7 negative check: 1-token off-by-one mutation on K7's store address
  (`gather_index + scatter_idx - row_start + 1`) disagrees on that same concrete
  launch (`gather_index[0] = 0 ≠ 2`), refuting K7's specification. -/

namespace VeriTile.Tests.Dist.Tutorial04LocalHelpers
open VeriTile VeriTile.Triton VeriTile.Bench.T04 VeriTile.Bench.T04.Proofs.LocalHelpers
open VeriTile.Dist.Frontend.TritonDist

/-! ## K5 client & 1-token negative check -/

private def k5State (a b : Nat) : BlockState :=
  ((default : BlockState).setReg "a" .int [] (Tile.scalar (a : Int))).setReg
    "b" .int [] (Tile.scalar (b : Int))

/-- Concrete K5 client at K6's default `BM = 16`: `ceil_div(16, 16) = 1` and
`ceil_div(17, 16) = 2`. -/
theorem k5_concrete_client :
    (∃ s', exec ceilDivCaller.toAlgKernel (k5State 16 16) = some s' ∧
      s'.regs .int [] "res" = some (Tile.scalar (1 : Int))) ∧
    (∃ s', exec ceilDivCaller.toAlgKernel (k5State 17 16) = some s' ∧
      s'.regs .int [] "res" = some (Tile.scalar (2 : Int))) := by
  constructor
  · simpa using k5_ceil_div_nat_correct 16 16 (by omega) (k5State 16 16)
      (by simp [k5State, BlockState.setReg]) (by simp [k5State, BlockState.setReg])
  · simpa using k5_ceil_div_nat_correct 17 16 (by omega) (k5State 17 16)
      (by simp [k5State, BlockState.setReg]) (by simp [k5State, BlockState.setReg])

section MutatedQuotations
open scoped VeriTile.Dist.Frontend.TritonDist

/-- One-token mutation of K5: `(a + b - 0) // b` instead of `(a + b - 1) // b`. -/
def k5MutatedCaller : ComputeKernel :=
  with_triton_signature ceilDivSig in triton {
    res = (a + b - 0) // b
  }

/-- One-token mutation of K7: off-by-one store address
`gather_index + scatter_idx - row_start + 1` instead of
`gather_index + scatter_idx - row_start`. -/
def k7Mutated (scatter_index gather_index : RegionName) (BLOCK_SIZE : Nat) : ComputeKernel :=
  with_triton_signature gatherSignature in triton {
        pid = tl.program_id(axis=0)
        offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offset < ntokens * topk
        scatter_idx = tl.load(scatter_index + offset, mask=mask, other=-1)
        token_idx = offset // topk
        token_idx_mask = (scatter_idx >= row_start) & (scatter_idx < row_end)
        tl.store(gather_index + scatter_idx - row_start + 1,
                 token_idx,
                 mask=token_idx_mask)
}

end MutatedQuotations

/-- Negative check for K5: the 1-token mutated helper `(a + b - 0) // b`
violates the K5 specification at `a = 16, b = 16` (produces `2 ≠ 1`). -/
theorem k5_mutated_refuted :
    ¬ (∃ s', exec k5MutatedCaller.toAlgKernel (k5State 16 16) = some s' ∧
        s'.regs .int [] "res" = some (Tile.scalar (((16 + 16 - 1) / 16 : Nat) : Int))) := by
  rintro ⟨s', hExec, hRes⟩
  have hrun : exec k5MutatedCaller.toAlgKernel (k5State 16 16) =
      some ((k5State 16 16).setReg "res" .int [] (Tile.scalar (2 : Int))) := by
    change stepStmts k5MutatedCaller.toAlgKernel.body (k5State 16 16) = _
    have hA : (k5State 16 16).regs .int [] "a" = some (Tile.scalar (16 : Int)) := by
      simp [k5State, BlockState.setReg]
    have hB : (k5State 16 16).regs .int [] "b" = some (Tile.scalar (16 : Int)) := by
      simp [k5State, BlockState.setReg]
    have hev : evalOp
        (Op.tritonDiv .int .nil
          (Op.sub .int .nil
            (Op.add .int .nil (Op.ref .int [] "a") (Op.ref .int [] "b"))
            (Op.constInt 0))
          (Op.intRequire (.ne .int .nil (Op.ref .int [] "b") (.constInt 0)) (Op.ref .int [] "b"))) (k5State 16 16) =
        some (Tile.scalar (dtype := .int) (2 : Int)) := by
      have guard : evalOp
          (Op.intRequire (.ne .int .nil (Op.ref .int [] "b") (.constInt 0)) (Op.ref .int [] "b")) (k5State 16 16) =
          some (Tile.scalar (16 : Int)) := by
        simp [evalOp, hB, Tile.cop, Tile.scalar, ComparableDType.ne, TileShape.allIndices,
          Broadcast.leftIndex, Broadcast.rightIndex, -Tile.scalar_eta]
      simp only [Op.tritonDiv, Op.truncDiv, guard, evalOp, hA, hB]
      ext idx
      cases idx
      simp [Tile.select, Tile.bop, Tile.cop, Broadcast.leftIndex, Broadcast.rightIndex,
        NumericDType.add, NumericDType.sub, ComparableDType.lt, IntegralDType.floorDiv,
        IntegerExpr.sameShape]
    unfold k5MutatedCaller ComputeKernel.toAlgKernel
    simp [stepStmts, stepStmt, hev]
  rw [hrun, Option.some.injEq] at hExec
  subst hExec
  simp [BlockState.setReg] at hRes
  have h21 : (2 : Int) = 1 := congrArg (fun t : Tile .int [] => t.data PUnit.unit) hRes
  omega

/-! ## K7 client & 1-token negative check -/

/-- Concrete permutation of `Fin 6` (`ntokens = 3, topk = 2`):
`sortedPos = [5, 2, 1, 4, 3, 0]`, which is an involution (`sortedPos.symm = sortedPos`).
The expected `gather_index` tokens (`sortedPos j / 2`) are `[2, 1, 0, 2, 1, 0]`. -/
private def exPermFn : Fin 6 → Fin 6
  | ⟨0, _⟩ => ⟨5, by omega⟩
  | ⟨1, _⟩ => ⟨2, by omega⟩
  | ⟨2, _⟩ => ⟨1, by omega⟩
  | ⟨3, _⟩ => ⟨4, by omega⟩
  | ⟨4, _⟩ => ⟨3, by omega⟩
  | ⟨5, _⟩ => ⟨0, by omega⟩

private def exPerm : Equiv.Perm (Fin 6) where
  toFun := exPermFn
  invFun := exPermFn
  left_inv := by intro x; fin_cases x <;> rfl
  right_inv := by intro x; fin_cases x <;> rfl

/-- Initial state for the concrete K7 2-program launch (`ntokens = 3, topk = 2,
BLOCK_SIZE = 4, gridSize = 2`): `scatter_index` holds `exPerm.symm`,
`gather_index` starts zero-initialized (`torch.zeros`, `T04:318`), and
sentinel cell `gather_index[6]` holds `99`. -/
private def k7InitState : BlockState :=
  let base : BlockState := {
    (default : BlockState) with
    mem := fun r o =>
      if r == "scatter_index" then
        if h : o < 6 then MemCell.of .int ((exPerm.symm ⟨o, h⟩).val : Int) else MemCell.of .int 0
      else if r == "gather_index" then
        if o == 6 then MemCell.of .int 99 else MemCell.of .int 0
      else MemCell.of .int 0
  }
  (((base.setReg "ntokens" .int [] (Tile.scalar (3 : Int))).setReg
    "topk" .int [] (Tile.scalar (2 : Int))).setReg
    "row_start" .int [] (Tile.scalar (0 : Int))).setReg
    "row_end" .int [] (Tile.scalar (6 : Int))

/-- Concrete K7 client: 2-program launch (`BLOCK_SIZE = 4`, `gridSize = 2`,
exercising both full program 0 and masked tail program 1) produces
`gather_index = [2, 1, 0, 2, 1, 0]` and preserves sentinel `gather_index[6] = 99`
and `scatter_index[0] = 5`. -/
theorem k7_concrete_client :
    let k := (_kernel "scatter_index" "gather_index" 4).toAlgKernel
    (∃ final, Nonempty (Kernel.GridLaunchedOrdinary k ⟨[2]⟩ k7InitState final)) ∧
    ∀ sFinal, Kernel.GridLaunchedOrdinary k ⟨[2]⟩ k7InitState sFinal →
      sFinal.mem "gather_index" 0 = MemCell.of .int 2 ∧
      sFinal.mem "gather_index" 1 = MemCell.of .int 1 ∧
      sFinal.mem "gather_index" 2 = MemCell.of .int 0 ∧
      sFinal.mem "gather_index" 3 = MemCell.of .int 2 ∧
      sFinal.mem "gather_index" 4 = MemCell.of .int 1 ∧
      sFinal.mem "gather_index" 5 = MemCell.of .int 0 ∧
      sFinal.mem "gather_index" 6 = MemCell.of .int 99 ∧
      sFinal.mem "scatter_index" 0 = MemCell.of .int 5 := by
  have h := k7_host_launch_correct "scatter_index" "gather_index" (by decide)
    (BLOCK_SIZE := 4) (ntokens := 3) (topk := 2)
    (by omega) (by omega) (by omega) exPerm k7InitState
    (by simp [k7InitState, BlockState.setReg])
    (by simp [k7InitState, BlockState.setReg])
    (by simp [k7InitState, BlockState.setReg])
    (by simp [k7InitState, BlockState.setReg])
    (by
      intro o
      simp only [k7InitState, BlockState.setReg, BlockState.readMemValue]
      fin_cases o <;> rfl)
  refine ⟨h.1, fun sFinal hLaunch => ?_⟩
  have hres := h.2 sFinal hLaunch
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simpa [gatherIndexSpec, exPerm, exPermFn] using hres.1 0 (by omega)
  · simpa [gatherIndexSpec, exPerm, exPermFn] using hres.1 1 (by omega)
  · simpa [gatherIndexSpec, exPerm, exPermFn] using hres.1 2 (by omega)
  · simpa [gatherIndexSpec, exPerm, exPermFn] using hres.1 3 (by omega)
  · simpa [gatherIndexSpec, exPerm, exPermFn] using hres.1 4 (by omega)
  · simpa [gatherIndexSpec, exPerm, exPermFn] using hres.1 5 (by omega)
  · simpa [k7InitState, BlockState.setReg] using hres.2 "gather_index" 6 (Or.inr (by omega))
  · simpa [k7InitState, BlockState.setReg, exPerm, exPermFn] using
      hres.2 "scatter_index" 0 (Or.inl (by decide))

private theorem foldl_store_preserves_addr {α : Type} (region : RegionName) (target : Nat)
    (active : α → Bool) (addr : α → Nat) (val : α → Int) :
    ∀ (l : List α) (s : BlockState),
      (∀ x ∈ l, active x = Bool.true → addr x ≠ target) →
      (l.foldl (fun acc i =>
        if active i then acc.writeMemTyped .int region (addr i) (val i) else acc) s).mem
          region target = s.mem region target
  | [], _, _ => rfl
  | a :: rest, s, hne => by
      simp only [List.foldl_cons]
      rw [foldl_store_preserves_addr region target active addr val rest _
        (fun x hx => hne x (List.mem_cons_of_mem a hx))]
      by_cases ha : active a = Bool.true
      · have hneq : target ≠ addr a := (hne a (List.mem_cons_self ..) ha).symm
        simp [ha, BlockState.writeMemTyped, hneq]
      · simp [ha]

private theorem stepStmt_assign_mem {d : TileDType} {sh : TileShape} {nm : String} {op : Op d sh}
    {s s' : BlockState} (h : stepStmt (Stmt.assign d sh nm op) s = some s') :
    s'.mem = s.mem := by
  simp only [stepStmt] at h
  cases he : evalOp op s with
  | none => simp [he] at h
  | some v =>
      simp [he] at h
      subst h; rfl

private theorem stepStmt_assign_regs_ne {d d' : TileDType} {sh sh' : TileShape}
    {nm nm' : String} {op : Op d sh} {s s' : BlockState} (hne : nm' ≠ nm)
    (h : stepStmt (Stmt.assign d sh nm op) s = some s') :
    s'.regs d' sh' nm' = s.regs d' sh' nm' := by
  simp only [stepStmt] at h
  cases he : evalOp op s with
  | none => simp [he] at h
  | some v =>
      simp [he] at h
      subst h
      simp [BlockState.setReg, hne]

private theorem k7Mutated_body (scatter_index gather_index : RegionName) (BLOCK_SIZE : Nat) :
    (k7Mutated scatter_index gather_index BLOCK_SIZE).toAlgKernel.body =
      [ Stmt.assign .nat [] "pid" (Op.programId 0),
        Stmt.assign .nat [BLOCK_SIZE] "offset"
          (Op.add .nat .scalarL
            (Op.mul .nat .nil (Op.ref .nat [] "pid") (Op.constNat BLOCK_SIZE))
            (Op.arange BLOCK_SIZE)),
        Stmt.assign .bool [BLOCK_SIZE] "mask"
          (Op.lt .int .scalarR
            (Op.ref .nat [BLOCK_SIZE] "offset").castNatToInt
            (Op.mul .int .nil (Op.ref .int [] "ntokens") (Op.ref .int [] "topk"))),
        Stmt.assign .int [BLOCK_SIZE] "scatter_idx"
          (Op.load .int (MemAccess.region (Region.cast scatter_index) (Op.ref .nat [BLOCK_SIZE] "offset"))
            (MaskOpt.maskOther (Op.ref .bool [BLOCK_SIZE] "mask")
              ((Op.constInt (-1)).broadcast [BLOCK_SIZE]))),
        Stmt.assign .int [BLOCK_SIZE] "token_idx"
          (Op.tritonDiv .int .scalarR
            (Op.ref .nat [BLOCK_SIZE] "offset").castNatToInt
            (Op.intRequire (.ne .int .nil (Op.ref .int [] "topk") (.constInt 0)) (Op.ref .int [] "topk"))),
        Stmt.assign .bool [BLOCK_SIZE] "token_idx_mask"
          (Op.boolAnd Broadcast.nil.consSame
            (Op.ge .int .scalarR (Op.ref .int [BLOCK_SIZE] "scatter_idx") (Op.ref .int [] "row_start"))
            (Op.lt .int .scalarR (Op.ref .int [BLOCK_SIZE] "scatter_idx") (Op.ref .int [] "row_end"))),
        Stmt.store .int [BLOCK_SIZE]
          (MemAccess.region (Region.cast gather_index)
            (Op.add .int .scalarR
              (Op.sub .int .scalarR (Op.ref .int [BLOCK_SIZE] "scatter_idx")
                (Op.ref .int [] "row_start"))
              (Op.constNat 1).castNatToInt).castIntToNat)
          (Op.intToSigned 32 (Op.ref .int [BLOCK_SIZE] "token_idx"))
          (MaskOpt.mask (Op.ref .bool [BLOCK_SIZE] "token_idx_mask")) ] := rfl

private theorem stepStmts_cons_eq_some {st : Stmt} {rest : List Stmt} {s t : BlockState}
    (h : stepStmts (st :: rest) s = some t) :
    ∃ s', stepStmt st s = some s' ∧ stepStmts rest s' = some t := by
  simp only [stepStmts] at h
  cases hs : stepStmt st s with
  | none => simp [hs] at h
  | some s' =>
      simp [hs] at h
      exact ⟨s', rfl, h⟩

private theorem stepStmt_store_preserves_addr {sh : TileShape} {reg : RegionName}
    {offOp : Op .nat sh} {valOp : Op .int sh} {maskOp : Op .bool sh}
    {s t : BlockState} {target : Nat}
    (hstep : stepStmt (Stmt.store .int sh (MemAccess.region (Region.cast reg) offOp) valOp (MaskOpt.mask maskOp)) s = some t)
    (hcheck : ∀ offs masks, evalOp offOp s = some offs → evalOp maskOp s = some masks →
      ∀ i, masks.data i = Bool.true → offs.data i ≠ target) :
    t.mem reg target = s.mem reg target := by
  simp only [stepStmt] at hstep
  cases hv : evalOp valOp s with
  | none => simp [hv] at hstep
  | some vals =>
      cases hm : evalOp maskOp s with
      | none => simp [hv, hm] at hstep
      | some masks =>
          cases ho : evalOp offOp s with
          | none => simp [hv, hm, ho] at hstep
          | some offs =>
              simp [hv, hm, ho, Region.cast] at hstep
              subst hstep
              exact foldl_store_preserves_addr reg target masks.data offs.data vals.data
                (TileShape.allIndices sh) s (fun i _ hi => hcheck offs masks ho hm i hi)

/-- Every execution of the 1-token mutated K7 (`gather_index + scatter_idx - row_start + 1`)
with `row_start = 0` preserves `gather_index[0]`: every active store writes at
`(scatter_idx - 0 + 1).toNat ≥ 1 ≠ 0`. -/
private theorem k7Mutated_preserves_zero (scatter_index gather_index : RegionName)
    (BLOCK_SIZE : Nat) (s t : BlockState)
    (hRS : s.regs .int [] "row_start" = some (Tile.scalar (0 : Int)))
    (hExec : exec (k7Mutated scatter_index gather_index BLOCK_SIZE).toAlgKernel s = some t) :
    t.mem gather_index 0 = s.mem gather_index 0 := by
  change stepStmts (k7Mutated scatter_index gather_index BLOCK_SIZE).toAlgKernel.body s = some t at hExec
  rw [k7Mutated_body] at hExec
  obtain ⟨s1, h1, hExec⟩ := stepStmts_cons_eq_some hExec
  obtain ⟨s2, h2, hExec⟩ := stepStmts_cons_eq_some hExec
  obtain ⟨s3, h3, hExec⟩ := stepStmts_cons_eq_some hExec
  obtain ⟨s4, h4, hExec⟩ := stepStmts_cons_eq_some hExec
  obtain ⟨s5, h5, hExec⟩ := stepStmts_cons_eq_some hExec
  obtain ⟨s6, h6, hExec⟩ := stepStmts_cons_eq_some hExec
  obtain ⟨s7, h7, hnil⟩ := stepStmts_cons_eq_some hExec
  simp only [stepStmts, Option.some.injEq] at hnil
  subst hnil
  have hmem6 : s6.mem = s.mem := by
    rw [stepStmt_assign_mem h6, stepStmt_assign_mem h5, stepStmt_assign_mem h4,
      stepStmt_assign_mem h3, stepStmt_assign_mem h2, stepStmt_assign_mem h1]
  have hRS5 : s5.regs .int [] "row_start" = some (Tile.scalar (0 : Int)) := by
    rw [stepStmt_assign_regs_ne (by decide) h5, stepStmt_assign_regs_ne (by decide) h4,
      stepStmt_assign_regs_ne (by decide) h3, stepStmt_assign_regs_ne (by decide) h2,
      stepStmt_assign_regs_ne (by decide) h1, hRS]
  have hRS6 : s6.regs .int [] "row_start" = some (Tile.scalar (0 : Int)) := by
    rw [stepStmt_assign_regs_ne (by decide) h6, hRS5]
  rw [← hmem6]
  apply stepStmt_store_preserves_addr h7
  intro offs masks ho hm i hi
  cases hsc5 : s5.regs .int [BLOCK_SIZE] "scatter_idx" with
  | none => simp [stepStmt, evalOp, hsc5] at h6
  | some sc =>
      cases hre5 : s5.regs .int [] "row_end" with
      | none => simp [stepStmt, evalOp, hsc5, hRS5, hre5] at h6
      | some re =>
          simp [stepStmt, evalOp, hsc5, hRS5, hre5] at h6
          subst h6
          simp [BlockState.setReg] at hm
          subst hm
          simp [evalOp, hsc5, hRS5] at ho
          subst ho
          cases i with
          | mk lane u =>
              cases u
              simp [Tile.bop, Tile.cop, Broadcast.leftIndex, Broadcast.rightIndex,
                ComparableDType.ge, ComparableDType.lt] at hi
              have hge : 0 ≤ sc.data (lane, PUnit.unit) := hi.1
              simp [NumericDType.sub, NumericDType.add]
              omega

/-- Negative check for K7: with the 1-token off-by-one store address mutation
`gather_index + scatter_idx - row_start + 1`, no program in the grid ever writes
offset 0 (every active store writes `scatter_idx + 1 ≥ 1`), so `gather_index[0]`
remains `0 ≠ 2 = gatherIndexSpec exPerm 0 0 _`, refuting the K7 specification. -/
theorem k7_mutated_refuted :
    let k := (k7Mutated "scatter_index" "gather_index" 4).toAlgKernel
    ∀ sFinal, Kernel.GridLaunchedOrdinary k ⟨[2]⟩ k7InitState sFinal →
      sFinal.mem "gather_index" 0 ≠ MemCell.of .int 2 := by
  intro k sFinal hLaunch
  have hpres : ∀ idx : GridIndex ⟨[2]⟩,
      (hLaunch.frames idx).final.mem "gather_index" 0 = MemCell.of .int 0 := by
    intro idx
    have hEq := k7Mutated_preserves_zero "scatter_index" "gather_index" 4
      (k7InitState.withGridIndex idx) (hLaunch.frames idx).final
      (by simp [BlockState.withGridIndex, k7InitState, BlockState.setReg])
      (hLaunch.frames idx).h_exec
    simpa [BlockState.withGridIndex, k7InitState, BlockState.setReg] using hEq
  have hzero : sFinal.mem "gather_index" 0 = MemCell.of .int 0 := by
    by_cases hfp : Kernel.GridWriteFootprint hLaunch.frames ("gather_index", 0)
    · obtain ⟨m, hm⟩ := hfp
      rw [hLaunch.observeOrdinaryCell m "gather_index" 0 hm, hpres m]
    · rw [hLaunch.observeUnwrittenCell "gather_index" 0 hfp]
      rfl
  rw [hzero]
  intro heq
  have h' := congrArg (fun c : MemCell => c.readAs .int) heq
  simp [MemCell.of, MemCell.readAs] at h'

#axiomsClean k5_concrete_client
#axiomsClean k5_mutated_refuted
#axiomsClean k7_concrete_client
#axiomsClean k7_mutated_refuted

end VeriTile.Tests.Dist.Tutorial04LocalHelpers
