import bench.nanogpt.attention.triton.Backward.BoundaryEvents
import VeriTile.Meta.StatementAudit

/-! Input-level symbolic prefix execution lemmas and event-level correctness
theorems for the four concrete FA-1 query-boundary and D-tail backward kernels
(#1286 item 5, manifest rows 149, 151, 153, 155).

Sits beside the existing owner/tail-factored register-level theorems in
`BoundaryEvents.lean` (which remain untouched). Unlike the register-level
theorems, none of the theorems here assume a pre-store register state `sPre`
or register equalities `hPtrs`/`hMask`/`hVal`/`hValK`/`hValV`:

- Each kernel's full pre-store prefix (`36`, `40`, `40`, and `44` statements
  respectively) is executed symbolically from clean physical input memory
  (`BoundaryInputs`) for arbitrary dimensions `(S_q, M, D, [Bd], B, N, qStart, scale)`;
- Each input-level event theorem proves per-program completion, exact `dQ`
  accumulation across every permutation of statefully computed atomic-add
  events (`Kernel.AtomicTraceStateful`), concrete owner `dK`/`dV` readback,
  byte-for-byte peer preservation, and preservation of all five input regions,
  with no `GridLaunchedAtomic`, `GridLaunchedRMW`, `hNoOrdinaryWrite`, or
  `hAtomicContrib`;
- Non-vacuous concrete nonzero satisfying instances instantiate all four
  input-level theorems directly (including `Bd = 2 > D = 1` head-dimension tail
  padding on rows 153 and 155, verifying that padded columns remain `0` in `dQ`,
  `dK`, and `dV`), paired with load-bearing negative controls showing that
  weakening the query boundary `S_q`, dropping the causal mask, or weakening the
  D-tail bound `D` changes the observed output. -/

namespace VeriTile.Bench.NanoGPT.Attention.BoundaryInputEvents

open VeriTile.Triton VeriTile.Examples VeriTile.Examples.FA1Backward
open VeriTile.Equiv.AtomicEvents
open VeriTile.Bench.NanoGPT.Attention.CausalEvents
  (Regions rowOff blockOff writes distinct unique_block)
open VeriTile.Bench.NanoGPT.Attention.BoundaryEvents
open scoped BigOperators

/-! ## Physical inputs and pre-atomic snapshots -/

/-- Physical input tensors for the four FA-1 query-boundary backward kernels:
`Q` and `dO` have logical shape `[S_q, D]` in row-major layout, `LSE` has length
`S_q`, and `K`, `V` have shape `[B * N, D]` in row-major layout. -/
structure BoundaryInputs {S_q D B N : Nat} (r : Regions)
    (Q : TileIndex [S_q, D] → ℝ) (K V : TileIndex [B * N, D] → ℝ)
    (dO : TileIndex [S_q, D] → ℝ) (LSE : Fin S_q → ℝ)
    (s : BlockState) : Prop where
  q : InputAt s r.q rowOff Q
  k : InputAt s r.k rowOff K
  v : InputAt s r.v rowOff V
  dO : InputAt s r.dO rowOff dO
  lse : InputAt (shape := [S_q]) s r.lse (fun i => i.1.val) (fun i => LSE i.1)

/-- Post-prefix register snapshot immediately before the 3-statement store/atomic
tail of `fa1BackwardAtomicDQBoundaryKernel` (36 statements, row 149). -/
structure BoundaryPreAtomicSnapshot {S_q D M B N : Nat}
    (r : Regions) (qStart : Nat) (scale : ℝ)
    (Q : TileIndex [S_q, D] → ℝ) (K V : TileIndex [B * N, D] → ℝ)
    (dO : TileIndex [S_q, D] → ℝ) (LSE : Fin S_q → ℝ)
    (block : Fin N) (s₀ pre : BlockState) : Prop where
  hStep : stepStmts
    ((fa1BackwardAtomicDQBoundaryKernel r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV
      S_q M D B N qStart scale).toAlgKernel.body.take 36) s₀ = some pre
  hMem : pre.mem = s₀.mem
  hPtrs : pre.regs .nat [M, D] "dq_ptrs" =
    some (⟨Offset.rowMajor2D (rows := M) (cols := D) 0 D⟩ : Tile .nat [M, D])
  hMask : pre.regs .bool [M, D] "qd_mask" =
    some ({ data := fun idx : TileIndex [M, D] => decide (qStart * M + idx.1.val < S_q) } :
      Tile .bool [M, D])
  hVal : pre.regs .real [M, D] "dQ_part" =
    some (Tile.ofReal (dQBlockContributionBoundary qStart Q K V dO LSE scale block))
  hPtrsK : pre.regs .nat [B, D] "k_block_ptrs" =
    some (⟨Offset.rowMajor2D (rows := B) (cols := D) (block.val * B * D) D⟩ : Tile .nat [B, D])
  hPtrsV : pre.regs .nat [B, D] "v_block_ptrs" =
    some (⟨Offset.rowMajor2D (rows := B) (cols := D) (block.val * B * D) D⟩ : Tile .nat [B, D])
  hValK : pre.regs .real [B, D] "dK_block" =
    some (Tile.ofReal fun idx : TileIndex [B, D] =>
      (attentionBackwardRealBoundary (M := M) qStart Q K V dO LSE scale).dK
        (StreamingAccumulator.blockIndex B N block.val block.isLt idx.1, idx.2.1, PUnit.unit))
  hValV : pre.regs .real [B, D] "dV_block" =
    some (Tile.ofReal fun idx : TileIndex [B, D] =>
      (attentionBackwardRealBoundary (M := M) qStart Q K V dO LSE scale).dV
        (StreamingAccumulator.blockIndex B N block.val block.isLt idx.1, idx.2.1, PUnit.unit))

/-- Post-prefix register snapshot immediately before the 3-statement store/atomic
tail of `fa1BackwardAtomicDQCausalBoundaryKernel` (40 statements, row 151). -/
structure CausalBoundaryPreAtomicSnapshot {S_q D M B N : Nat}
    (r : Regions) (qStart : Nat) (scale : ℝ)
    (Q : TileIndex [S_q, D] → ℝ) (K V : TileIndex [B * N, D] → ℝ)
    (dO : TileIndex [S_q, D] → ℝ) (LSE : Fin S_q → ℝ)
    (block : Fin N) (s₀ pre : BlockState) : Prop where
  hStep : stepStmts
    ((fa1BackwardAtomicDQCausalBoundaryKernel r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV
      S_q M D B N qStart scale).toAlgKernel.body.take 40) s₀ = some pre
  hMem : pre.mem = s₀.mem
  hPtrs : pre.regs .nat [M, D] "dq_ptrs" =
    some (⟨Offset.rowMajor2D (rows := M) (cols := D) 0 D⟩ : Tile .nat [M, D])
  hMask : pre.regs .bool [M, D] "qd_mask" =
    some ({ data := fun idx : TileIndex [M, D] => decide (qStart * M + idx.1.val < S_q) } :
      Tile .bool [M, D])
  hVal : pre.regs .real [M, D] "dQ_part" =
    some (Tile.ofReal (dQBlockContributionCausalBoundary qStart Q K V dO LSE scale block))
  hPtrsK : pre.regs .nat [B, D] "k_block_ptrs" =
    some (⟨Offset.rowMajor2D (rows := B) (cols := D) (block.val * B * D) D⟩ : Tile .nat [B, D])
  hPtrsV : pre.regs .nat [B, D] "v_block_ptrs" =
    some (⟨Offset.rowMajor2D (rows := B) (cols := D) (block.val * B * D) D⟩ : Tile .nat [B, D])
  hValK : pre.regs .real [B, D] "dK_block" =
    some (Tile.ofReal fun idx : TileIndex [B, D] =>
      (attentionBackwardRealCausalBoundary (M := M) qStart Q K V dO LSE scale).dK
        (StreamingAccumulator.blockIndex B N block.val block.isLt idx.1, idx.2.1, PUnit.unit))
  hValV : pre.regs .real [B, D] "dV_block" =
    some (Tile.ofReal fun idx : TileIndex [B, D] =>
      (attentionBackwardRealCausalBoundary (M := M) qStart Q K V dO LSE scale).dV
        (StreamingAccumulator.blockIndex B N block.val block.isLt idx.1, idx.2.1, PUnit.unit))

/-- Post-prefix register snapshot immediately before the 3-statement store/atomic
tail of `fa1BackwardAtomicDQBoundaryDKernel` (40 statements, row 153). -/
structure BoundaryDPreAtomicSnapshot {S_q D Bd M B N : Nat}
    (r : Regions) (qStart : Nat) (scale : ℝ)
    (Q : TileIndex [S_q, D] → ℝ) (K V : TileIndex [B * N, D] → ℝ)
    (dO : TileIndex [S_q, D] → ℝ) (LSE : Fin S_q → ℝ)
    (block : Fin N) (s₀ pre : BlockState) : Prop where
  hStep : stepStmts
    ((fa1BackwardAtomicDQBoundaryDKernel r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV
      S_q M D Bd B N qStart scale).toAlgKernel.body.take 40) s₀ = some pre
  hMem : pre.mem = s₀.mem
  hPtrs : pre.regs .nat [M, Bd] "dq_ptrs" =
    some (⟨Offset.rowMajor2D (rows := M) (cols := Bd) 0 Bd⟩ : Tile .nat [M, Bd])
  hMask : pre.regs .bool [M, Bd] "qd_mask" =
    some ({ data := fun idx : TileIndex [M, Bd] =>
      decide (qStart * M + idx.1.val < S_q ∧ idx.2.1.val < D) } : Tile .bool [M, Bd])
  hVal : pre.regs .real [M, Bd] "dQ_part" =
    some (Tile.ofReal (dQBlockContributionBoundaryD qStart Q K V dO LSE scale block))
  hPtrsK : pre.regs .nat [B, Bd] "k_block_out" =
    some (⟨Offset.rowMajor2D (rows := B) (cols := Bd) (block.val * B * Bd) Bd⟩ : Tile .nat [B, Bd])
  hPtrsV : pre.regs .nat [B, Bd] "v_block_out" =
    some (⟨Offset.rowMajor2D (rows := B) (cols := Bd) (block.val * B * Bd) Bd⟩ : Tile .nat [B, Bd])
  hValK : pre.regs .real [B, Bd] "dK_block" =
    some (Tile.ofReal fun idx : TileIndex [B, Bd] =>
      (attentionBackwardRealBoundaryD (M := M) (Bd := Bd) qStart Q K V dO LSE scale).dK
        (StreamingAccumulator.blockIndex B N block.val block.isLt idx.1, idx.2.1, PUnit.unit))
  hValV : pre.regs .real [B, Bd] "dV_block" =
    some (Tile.ofReal fun idx : TileIndex [B, Bd] =>
      (attentionBackwardRealBoundaryD (M := M) (Bd := Bd) qStart Q K V dO LSE scale).dV
        (StreamingAccumulator.blockIndex B N block.val block.isLt idx.1, idx.2.1, PUnit.unit))

/-- Post-prefix register snapshot immediately before the 3-statement store/atomic
tail of `fa1BackwardAtomicDQCausalBoundaryDKernel` (44 statements, row 155). -/
structure CausalBoundaryDPreAtomicSnapshot {S_q D Bd M B N : Nat}
    (r : Regions) (qStart : Nat) (scale : ℝ)
    (Q : TileIndex [S_q, D] → ℝ) (K V : TileIndex [B * N, D] → ℝ)
    (dO : TileIndex [S_q, D] → ℝ) (LSE : Fin S_q → ℝ)
    (block : Fin N) (s₀ pre : BlockState) : Prop where
  hStep : stepStmts
    ((fa1BackwardAtomicDQCausalBoundaryDKernel r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV
      S_q M D Bd B N qStart scale).toAlgKernel.body.take 44) s₀ = some pre
  hMem : pre.mem = s₀.mem
  hPtrs : pre.regs .nat [M, Bd] "dq_ptrs" =
    some (⟨Offset.rowMajor2D (rows := M) (cols := Bd) 0 Bd⟩ : Tile .nat [M, Bd])
  hMask : pre.regs .bool [M, Bd] "qd_mask" =
    some ({ data := fun idx : TileIndex [M, Bd] =>
      decide (qStart * M + idx.1.val < S_q ∧ idx.2.1.val < D) } : Tile .bool [M, Bd])
  hVal : pre.regs .real [M, Bd] "dQ_part" =
    some (Tile.ofReal (dQBlockContributionCausalBoundaryD qStart Q K V dO LSE scale block))
  hPtrsK : pre.regs .nat [B, Bd] "k_block_out" =
    some (⟨Offset.rowMajor2D (rows := B) (cols := Bd) (block.val * B * Bd) Bd⟩ : Tile .nat [B, Bd])
  hPtrsV : pre.regs .nat [B, Bd] "v_block_out" =
    some (⟨Offset.rowMajor2D (rows := B) (cols := Bd) (block.val * B * Bd) Bd⟩ : Tile .nat [B, Bd])
  hValK : pre.regs .real [B, Bd] "dK_block" =
    some (Tile.ofReal fun idx : TileIndex [B, Bd] =>
      (attentionBackwardRealCausalBoundaryD (M := M) (Bd := Bd) qStart Q K V dO LSE scale).dK
        (StreamingAccumulator.blockIndex B N block.val block.isLt idx.1, idx.2.1, PUnit.unit))
  hValV : pre.regs .real [B, Bd] "dV_block" =
    some (Tile.ofReal fun idx : TileIndex [B, Bd] =>
      (attentionBackwardRealCausalBoundaryD (M := M) (Bd := Bd) qStart Q K V dO LSE scale).dV
        (StreamingAccumulator.blockIndex B N block.val block.isLt idx.1, idx.2.1, PUnit.unit))

/-! ## Shared symbolic execution helpers -/

private theorem readMemValue_real_eq_some (s : BlockState) (r : RegionName) (off : Nat) :
    s.readMemValue .real r off = some (s.readMem r off) := by
  simp only [BlockState.readMemValue, BlockState.readMemAs, BlockState.readMem,
    FloatDType.toTileDType, FloatDType.ofReal, FloatDType.storeValue,
    FloatDType.toWithBot, FloatDType.ofWithBot]
  cases (s.mem r off).readAs .real with
  | none => rfl
  | some v => cases v <;> rfl

private theorem setReg_same {s : BlockState} {d : TileDType} {sh : TileShape}
    {name : RegName} {v : Tile d sh} :
    (s.setReg name d sh v).regs d sh name = some v := by
  simp [BlockState.setReg]

private theorem setReg_other {s : BlockState} {d d' : TileDType} {sh sh' : TileShape}
    {n n' : RegName} {v : Tile d sh} (hne : n' ≠ n) :
    (s.setReg n d sh v).regs d' sh' n' = s.regs d' sh' n' := by
  simp [BlockState.setReg, hne]

private theorem step_assign {d : TileDType} {sh : TileShape} {name : RegName} {e : Op d sh}
    {rest : List Stmt} {s : BlockState} {v : Tile d sh} {P : BlockState → Prop}
    (hv : evalOp e s = some v)
    (hrest : ∀ s' : BlockState,
      s'.mem = s.mem →
      s'.regs d sh name = some v →
      (∀ d' sh' n', n' ≠ name → s'.regs d' sh' n' = s.regs d' sh' n') →
      ∃ final, stepStmts rest s' = some final ∧ P final) :
    ∃ final, stepStmts (Stmt.assign d sh name e :: rest) s = some final ∧ P final := by
  obtain ⟨final, hstep, hp⟩ :=
    hrest (s.setReg name d sh v) rfl setReg_same (fun _ _ _ hne => setReg_other hne)
  exact ⟨final, by simp [stepStmts, stepStmt, hv, hstep], hp⟩

private theorem list_take_split {α : Type*} (a b : Nat) (l : List α) :
    l.take (a + b) = l.take a ++ (l.drop a).take b := by
  induction a generalizing l with
  | zero => simp
  | succ n ih =>
    cases l with
    | nil => simp
    | cons x xs =>
      simp only [Nat.succ_add, List.take_succ_cons, List.drop_succ_cons, List.cons_append]
      exact congrArg (x :: ·) (ih xs)

private theorem blockIndex_lt {B N : Nat} (block : Fin N) (j : Fin B) :
    block.val * B + j.val < B * N :=
  (StreamingAccumulator.blockIndex B N block.val block.isLt j).isLt

/-! ### Shared 11-statement compute suffix (all four boundary kernels) -/

/-- The 11-statement masked backward compute suffix shared by all four boundary
kernels (`scores_all` through `dK_block`), parameterized by head tile width `C`
(`D` or `Bd`) and the all/block mask register names (`all_mask`/`block_mask` or
`active_all`/`active_block`). -/
private noncomputable def computeSuffixStmts (M C B N : Nat) (scale : ℝ)
    (allMaskName blockMaskName : RegName) : List Stmt :=
  [ Stmt.assign .real [M, B * N] "scores_all"
      (Op.mul NumericDType.real Broadcast.scalarR
        (Op.dot (batch := []) (Op.ref .real [M, C] "q")
          (Op.transpose (batch := []) (Op.ref .real [B * N, C] "k_all")))
        (Op.const scale))
  , Stmt.assign .real [M, B * N] "p_all"
      (Op.where (Op.ref .bool [M, B * N] allMaskName)
        (Op.exp (Op.sub NumericDType.real Broadcast.nil.consR.consSame
          (Op.ref .real [M, B * N] "scores_all")
          (Op.expandDim ⟨1, by simp⟩ (Op.ref .real [M] "lse"))))
        (Op.broadcast (Op.const 0.0) [M, B * N]))
  , Stmt.assign .real [M, B * N] "dP_all"
      (Op.dot (batch := []) (Op.ref .real [M, C] "dO")
        (Op.transpose (batch := []) (Op.ref .real [B * N, C] "v_all")))
  , Stmt.assign .real [M] "corr"
      (Op.reduceSum ⟨1, by simp⟩ Bool.false
        (Op.mul NumericDType.real Broadcast.nil.consSame.consSame
          (Op.ref .real [M, B * N] "p_all") (Op.ref .real [M, B * N] "dP_all")))
  , Stmt.assign .real [M, B] "scores_block"
      (Op.mul NumericDType.real Broadcast.scalarR
        (Op.dot (batch := []) (Op.ref .real [M, C] "q")
          (Op.transpose (batch := []) (Op.ref .real [B, C] "k_block")))
        (Op.const scale))
  , Stmt.assign .real [M, B] "p_block"
      (Op.where (Op.ref .bool [M, B] blockMaskName)
        (Op.exp (Op.sub NumericDType.real Broadcast.nil.consR.consSame
          (Op.ref .real [M, B] "scores_block")
          (Op.expandDim ⟨1, by simp⟩ (Op.ref .real [M] "lse"))))
        (Op.broadcast (Op.const 0.0) [M, B]))
  , Stmt.assign .real [B, C] "dV_block"
      (Op.dot (batch := []) (Op.transpose (batch := []) (Op.ref .real [M, B] "p_block"))
        (Op.ref .real [M, C] "dO"))
  , Stmt.assign .real [M, B] "dP_block"
      (Op.dot (batch := []) (Op.ref .real [M, C] "dO")
        (Op.transpose (batch := []) (Op.ref .real [B, C] "v_block")))
  , Stmt.assign .real [M, B] "dS_block"
      (Op.mul NumericDType.real Broadcast.nil.consSame.consSame
        (Op.ref .real [M, B] "p_block")
        (Op.sub NumericDType.real Broadcast.nil.consR.consSame
          (Op.ref .real [M, B] "dP_block")
          (Op.expandDim ⟨1, by simp⟩ (Op.ref .real [M] "corr"))))
  , Stmt.assign .real [M, C] "dQ_part"
      (Op.mul NumericDType.real Broadcast.scalarR
        (Op.dot (batch := []) (Op.ref .real [M, B] "dS_block") (Op.ref .real [B, C] "k_block"))
        (Op.const scale))
  , Stmt.assign .real [B, C] "dK_block"
      (Op.mul NumericDType.real Broadcast.scalarR
        (Op.dot (batch := []) (Op.transpose (batch := []) (Op.ref .real [M, B] "dS_block"))
          (Op.ref .real [M, C] "q"))
        (Op.const scale))
  ]

set_option maxHeartbeats 800000 in
private theorem compute_suffix_exec {M C B N : Nat}
    (allMaskName blockMaskName kOutPtrName vOutPtrName : RegName)
    (hKOut : kOutPtrName ∉ ["scores_all", "p_all", "dP_all", "corr", "scores_block",
      "p_block", "dV_block", "dP_block", "dS_block", "dQ_part", "dK_block"])
    (hVOut : vOutPtrName ∉ ["scores_all", "p_all", "dP_all", "corr", "scores_block",
      "p_block", "dV_block", "dP_block", "dS_block", "dQ_part", "dK_block"])
    (hAllMask : allMaskName ∉ ["scores_all"])
    (hBlkMask : blockMaskName ∉ ["scores_all", "p_all", "dP_all", "corr", "scores_block"])
    (vis : Fin M → Fin (B * N) → Bool)
    (Q : TileIndex [M, C] → ℝ) (K V : TileIndex [B * N, C] → ℝ)
    (dO : TileIndex [M, C] → ℝ) (LSE : Fin M → ℝ) (scale : ℝ) (block : Fin N)
    (s : BlockState)
    {dqPtrs : Tile .nat [M, C]} {qdMask : Tile .bool [M, C]}
    {kOutPtrs vOutPtrs : Tile .nat [B, C]}
    (hDQPtrs : s.regs .nat [M, C] "dq_ptrs" = some dqPtrs)
    (hQDMask : s.regs .bool [M, C] "qd_mask" = some qdMask)
    (hKOutPtrs : s.regs .nat [B, C] kOutPtrName = some kOutPtrs)
    (hVOutPtrs : s.regs .nat [B, C] vOutPtrName = some vOutPtrs)
    (hAllM : s.regs .bool [M, B * N] allMaskName =
      some (⟨fun idx : TileIndex [M, B * N] => vis idx.1 idx.2.1⟩ : Tile .bool [M, B * N]))
    (hBlkM : s.regs .bool [M, B] blockMaskName =
      some (⟨fun idx : TileIndex [M, B] =>
        vis idx.1 (StreamingAccumulator.blockIndex B N block.val block.isLt idx.2.1)⟩ : Tile .bool [M, B]))
    (hQ : s.regs .real [M, C] "q" = some (Tile.ofReal Q))
    (hdO : s.regs .real [M, C] "dO" = some (Tile.ofReal dO))
    (hLSE : s.regs .real [M] "lse" = some (Tile.ofReal fun idx : TileIndex [M] => LSE idx.1))
    (hKBlk : s.regs .real [B, C] "k_block" =
      some (Tile.ofReal fun idx : TileIndex [B, C] =>
        K (StreamingAccumulator.blockIndex B N block.val block.isLt idx.1, idx.2.1, PUnit.unit)))
    (hVBlk : s.regs .real [B, C] "v_block" =
      some (Tile.ofReal fun idx : TileIndex [B, C] =>
        V (StreamingAccumulator.blockIndex B N block.val block.isLt idx.1, idx.2.1, PUnit.unit)))
    (hKAll : s.regs .real [B * N, C] "k_all" = some (Tile.ofReal K))
    (hVAll : s.regs .real [B * N, C] "v_all" = some (Tile.ofReal V)) :
    ∃ pre,
      stepStmts (computeSuffixStmts M C B N scale allMaskName blockMaskName) s = some pre ∧
      pre.mem = s.mem ∧
      pre.regs .nat [M, C] "dq_ptrs" = some dqPtrs ∧
      pre.regs .bool [M, C] "qd_mask" = some qdMask ∧
      pre.regs .nat [B, C] kOutPtrName = some kOutPtrs ∧
      pre.regs .nat [B, C] vOutPtrName = some vOutPtrs ∧
      pre.regs .real [M, C] "dQ_part" =
        some (Tile.ofReal (dQBlockContributionMasked vis Q K V dO LSE scale block)) ∧
      pre.regs .real [B, C] "dK_block" =
        some (Tile.ofReal fun idx : TileIndex [B, C] =>
          (attentionBackwardRealMasked vis Q K V dO LSE scale).dK
            (StreamingAccumulator.blockIndex B N block.val block.isLt idx.1, idx.2.1, PUnit.unit)) ∧
      pre.regs .real [B, C] "dV_block" =
        some (Tile.ofReal fun idx : TileIndex [B, C] =>
          (attentionBackwardRealMasked vis Q K V dO LSE scale).dV
            (StreamingAccumulator.blockIndex B N block.val block.isLt idx.1, idx.2.1, PUnit.unit)) := by
  let bIdx (jL : Fin B) : Fin (B * N) := StreamingAccumulator.blockIndex B N block.val block.isLt jL
  let tScoresAll : Tile .real [M, B * N] :=
    Tile.ofReal fun idx => StreamingAccumulator.scaledScore Q K scale idx.1 idx.2.1
  let tPAll : Tile .real [M, B * N] :=
    Tile.ofReal fun idx => probabilityMasked vis Q K LSE scale idx.1 idx.2.1
  let tdPAll : Tile .real [M, B * N] := Tile.ofReal fun idx => dP V dO idx.1 idx.2.1
  let tCorr : Tile .real [M] :=
    Tile.ofReal fun idx => rowCorrectionMasked vis Q K V dO LSE scale idx.1
  let tScoresBlk : Tile .real [M, B] :=
    Tile.ofReal fun idx => StreamingAccumulator.scaledScore Q K scale idx.1 (bIdx idx.2.1)
  let tPBlk : Tile .real [M, B] :=
    Tile.ofReal fun idx => probabilityMasked vis Q K LSE scale idx.1 (bIdx idx.2.1)
  let tdVBlk : Tile .real [B, C] :=
    Tile.ofReal fun idx =>
      (attentionBackwardRealMasked vis Q K V dO LSE scale).dV (bIdx idx.1, idx.2.1, PUnit.unit)
  let tdPBlk : Tile .real [M, B] := Tile.ofReal fun idx => dP V dO idx.1 (bIdx idx.2.1)
  let tdSBlk : Tile .real [M, B] :=
    Tile.ofReal fun idx => dSMasked vis Q K V dO LSE scale idx.1 (bIdx idx.2.1)
  let tdQPart : Tile .real [M, C] :=
    Tile.ofReal (dQBlockContributionMasked vis Q K V dO LSE scale block)
  let tdKBlk : Tile .real [B, C] :=
    Tile.ofReal fun idx =>
      (attentionBackwardRealMasked vis Q K V dO LSE scale).dK (bIdx idx.1, idx.2.1, PUnit.unit)
  have hzero : (0.0 : ℝ) = 0 := by norm_num
  simp only [List.mem_cons, List.not_mem_nil, or_false, not_or] at hKOut hVOut hAllMask hBlkMask
  unfold computeSuffixStmts
  -- 1. scores_all
  refine step_assign (v := tScoresAll) (by
    repeat unfold evalOp
    simp [Option.bind, hQ, hKAll, NumericDType.mul, Tile.bop, Tile.dot, Tile.transpose,
      tScoresAll, Tile.ofReal]
    funext ⟨i, j, ⟨⟩⟩
    simp only [StreamingAccumulator.scaledScore]
    congr 1; ring) fun s1 hm1 rSA1 o1 => ?_
  have rDQP1 := (o1 _ _ _ (by decide)).trans hDQPtrs
  have rQDM1 := (o1 _ _ _ (by decide)).trans hQDMask
  have rKOP1 := (o1 _ _ _ hKOut.1).trans hKOutPtrs
  have rVOP1 := (o1 _ _ _ hVOut.1).trans hVOutPtrs
  have rAM1 := (o1 _ _ _ hAllMask).trans hAllM
  have rBM1 := (o1 _ _ _ hBlkMask.1).trans hBlkM
  have rQ1 := (o1 _ _ _ (by decide)).trans hQ
  have rdO1 := (o1 _ _ _ (by decide)).trans hdO
  have rLSE1 := (o1 _ _ _ (by decide)).trans hLSE
  have rKB1 := (o1 _ _ _ (by decide)).trans hKBlk
  have rVB1 := (o1 _ _ _ (by decide)).trans hVBlk
  have rVA1 := (o1 _ _ _ (by decide)).trans hVAll
  -- 2. p_all
  refine step_assign (v := tPAll) (by
    repeat unfold evalOp
    simp [Option.bind, rAM1, rSA1, rLSE1, NumericDType.sub, Tile.uop, Tile.bop, Tile.select,
      Tile.expandDim, TileShape.dropInsertedIndex, tScoresAll, tPAll, Tile.ofReal,
      -Tile.scalar_eta, Tile.scalar]
    funext ⟨i, j, ⟨⟩⟩
    simp only [probabilityMasked, probability, hzero]
    split_ifs <;> rfl) fun s2 hm2 rPA2 o2 => ?_
  have hmem2 : s2.mem = s.mem := hm2.trans hm1
  have rDQP2 := (o2 _ _ _ (by decide)).trans rDQP1
  have rQDM2 := (o2 _ _ _ (by decide)).trans rQDM1
  have rKOP2 := (o2 _ _ _ hKOut.2.1).trans rKOP1
  have rVOP2 := (o2 _ _ _ hVOut.2.1).trans rVOP1
  have rBM2 := (o2 _ _ _ hBlkMask.2.1).trans rBM1
  have rQ2 := (o2 _ _ _ (by decide)).trans rQ1
  have rdO2 := (o2 _ _ _ (by decide)).trans rdO1
  have rLSE2 := (o2 _ _ _ (by decide)).trans rLSE1
  have rKB2 := (o2 _ _ _ (by decide)).trans rKB1
  have rVB2 := (o2 _ _ _ (by decide)).trans rVB1
  have rVA2 := (o2 _ _ _ (by decide)).trans rVA1
  -- 3. dP_all
  refine step_assign (v := tdPAll) (by
    repeat unfold evalOp
    simp [Option.bind, rdO2, rVA2, Tile.dot, Tile.transpose, tdPAll, Tile.ofReal, dP])
    fun s3 hm3 rdPA3 o3 => ?_
  have hmem3 : s3.mem = s.mem := hm3.trans hmem2
  have rDQP3 := (o3 _ _ _ (by decide)).trans rDQP2
  have rQDM3 := (o3 _ _ _ (by decide)).trans rQDM2
  have rKOP3 := (o3 _ _ _ hKOut.2.2.1).trans rKOP2
  have rVOP3 := (o3 _ _ _ hVOut.2.2.1).trans rVOP2
  have rBM3 := (o3 _ _ _ hBlkMask.2.2.1).trans rBM2
  have rQ3 := (o3 _ _ _ (by decide)).trans rQ2
  have rdO3 := (o3 _ _ _ (by decide)).trans rdO2
  have rLSE3 := (o3 _ _ _ (by decide)).trans rLSE2
  have rKB3 := (o3 _ _ _ (by decide)).trans rKB2
  have rVB3 := (o3 _ _ _ (by decide)).trans rVB2
  have rPA3 := (o3 _ _ _ (by decide)).trans rPA2
  -- 4. corr
  refine step_assign (v := tCorr) (by
    repeat unfold evalOp
    simp [Option.bind, rPA3, rdPA3, NumericDType.mul, Tile.reduceSumDrop, Tile.bop,
      TileShape.insertAxisIndex, tPAll, tdPAll, tCorr, Tile.ofReal, rowCorrectionMasked]; rfl)
    fun s4 hm4 rC4 o4 => ?_
  have hmem4 : s4.mem = s.mem := hm4.trans hmem3
  have rDQP4 := (o4 _ _ _ (by decide)).trans rDQP3
  have rQDM4 := (o4 _ _ _ (by decide)).trans rQDM3
  have rKOP4 := (o4 _ _ _ hKOut.2.2.2.1).trans rKOP3
  have rVOP4 := (o4 _ _ _ hVOut.2.2.2.1).trans rVOP3
  have rBM4 := (o4 _ _ _ hBlkMask.2.2.2.1).trans rBM3
  have rQ4 := (o4 _ _ _ (by decide)).trans rQ3
  have rdO4 := (o4 _ _ _ (by decide)).trans rdO3
  have rLSE4 := (o4 _ _ _ (by decide)).trans rLSE3
  have rKB4 := (o4 _ _ _ (by decide)).trans rKB3
  have rVB4 := (o4 _ _ _ (by decide)).trans rVB3
  -- 5. scores_block
  refine step_assign (v := tScoresBlk) (by
    repeat unfold evalOp
    simp [Option.bind, rQ4, rKB4, NumericDType.mul, Tile.bop, Tile.dot, Tile.transpose,
      tScoresBlk, Tile.ofReal]
    funext ⟨i, j, ⟨⟩⟩
    simp only [StreamingAccumulator.scaledScore, bIdx]
    congr 1; ring) fun s5 hm5 rSB5 o5 => ?_
  have hmem5 : s5.mem = s.mem := hm5.trans hmem4
  have rDQP5 := (o5 _ _ _ (by decide)).trans rDQP4
  have rQDM5 := (o5 _ _ _ (by decide)).trans rQDM4
  have rKOP5 := (o5 _ _ _ hKOut.2.2.2.2.1).trans rKOP4
  have rVOP5 := (o5 _ _ _ hVOut.2.2.2.2.1).trans rVOP4
  have rBM5 := (o5 _ _ _ hBlkMask.2.2.2.2).trans rBM4
  have rQ5 := (o5 _ _ _ (by decide)).trans rQ4
  have rdO5 := (o5 _ _ _ (by decide)).trans rdO4
  have rLSE5 := (o5 _ _ _ (by decide)).trans rLSE4
  have rKB5 := (o5 _ _ _ (by decide)).trans rKB4
  have rVB5 := (o5 _ _ _ (by decide)).trans rVB4
  have rC5 := (o5 _ _ _ (by decide)).trans rC4
  -- 6. p_block
  refine step_assign (v := tPBlk) (by
    repeat unfold evalOp
    simp [Option.bind, rBM5, rSB5, rLSE5, NumericDType.sub, Tile.uop, Tile.bop, Tile.select,
      Tile.expandDim, TileShape.dropInsertedIndex, tScoresBlk, tPBlk, Tile.ofReal,
      -Tile.scalar_eta, Tile.scalar]
    funext ⟨i, j, ⟨⟩⟩
    simp only [bIdx, probabilityMasked, probability, hzero]
    split_ifs <;> rfl)
    fun s6 hm6 rPB6 o6 => ?_
  have hmem6 : s6.mem = s.mem := hm6.trans hmem5
  have rDQP6 := (o6 _ _ _ (by decide)).trans rDQP5
  have rQDM6 := (o6 _ _ _ (by decide)).trans rQDM5
  have rKOP6 := (o6 _ _ _ hKOut.2.2.2.2.2.1).trans rKOP5
  have rVOP6 := (o6 _ _ _ hVOut.2.2.2.2.2.1).trans rVOP5
  have rQ6 := (o6 _ _ _ (by decide)).trans rQ5
  have rdO6 := (o6 _ _ _ (by decide)).trans rdO5
  have rKB6 := (o6 _ _ _ (by decide)).trans rKB5
  have rVB6 := (o6 _ _ _ (by decide)).trans rVB5
  have rC6 := (o6 _ _ _ (by decide)).trans rC5
  -- 7. dV_block
  refine step_assign (v := tdVBlk) (by
    repeat unfold evalOp
    simp [Option.bind, rPB6, rdO6, Tile.dot, Tile.transpose, tPBlk, tdVBlk, Tile.ofReal,
      attentionBackwardRealMasked]) fun s7 hm7 rdVB7 o7 => ?_
  have hmem7 : s7.mem = s.mem := hm7.trans hmem6
  have rDQP7 := (o7 _ _ _ (by decide)).trans rDQP6
  have rQDM7 := (o7 _ _ _ (by decide)).trans rQDM6
  have rKOP7 := (o7 _ _ _ hKOut.2.2.2.2.2.2.1).trans rKOP6
  have rVOP7 := (o7 _ _ _ hVOut.2.2.2.2.2.2.1).trans rVOP6
  have rQ7 := (o7 _ _ _ (by decide)).trans rQ6
  have rdO7 := (o7 _ _ _ (by decide)).trans rdO6
  have rKB7 := (o7 _ _ _ (by decide)).trans rKB6
  have rVB7 := (o7 _ _ _ (by decide)).trans rVB6
  have rC7 := (o7 _ _ _ (by decide)).trans rC6
  have rPB7 := (o7 _ _ _ (by decide)).trans rPB6
  -- 8. dP_block
  refine step_assign (v := tdPBlk) (by
    repeat unfold evalOp
    simp [Option.bind, rdO7, rVB7, Tile.dot, Tile.transpose, tdPBlk, Tile.ofReal, dP, bIdx])
    fun s8 hm8 rdPB8 o8 => ?_
  have hmem8 : s8.mem = s.mem := hm8.trans hmem7
  have rDQP8 := (o8 _ _ _ (by decide)).trans rDQP7
  have rQDM8 := (o8 _ _ _ (by decide)).trans rQDM7
  have rKOP8 := (o8 _ _ _ hKOut.2.2.2.2.2.2.2.1).trans rKOP7
  have rVOP8 := (o8 _ _ _ hVOut.2.2.2.2.2.2.2.1).trans rVOP7
  have rQ8 := (o8 _ _ _ (by decide)).trans rQ7
  have rKB8 := (o8 _ _ _ (by decide)).trans rKB7
  have rC8 := (o8 _ _ _ (by decide)).trans rC7
  have rPB8 := (o8 _ _ _ (by decide)).trans rPB7
  have rdVB8 := (o8 _ _ _ (by decide)).trans rdVB7
  -- 9. dS_block
  refine step_assign (v := tdSBlk) (by
    repeat unfold evalOp
    simp [Option.bind, rPB8, rdPB8, rC8, NumericDType.mul, NumericDType.sub, Tile.bop,
      Tile.expandDim, TileShape.dropInsertedIndex, tPBlk, tdPBlk, tCorr, tdSBlk, Tile.ofReal]
    funext ⟨i, j, ⟨⟩⟩
    simp [dSMasked, bIdx]) fun s9 hm9 rdSB9 o9 => ?_
  have hmem9 : s9.mem = s.mem := hm9.trans hmem8
  have rDQP9 := (o9 _ _ _ (by decide)).trans rDQP8
  have rQDM9 := (o9 _ _ _ (by decide)).trans rQDM8
  have rKOP9 := (o9 _ _ _ hKOut.2.2.2.2.2.2.2.2.1).trans rKOP8
  have rVOP9 := (o9 _ _ _ hVOut.2.2.2.2.2.2.2.2.1).trans rVOP8
  have rQ9 := (o9 _ _ _ (by decide)).trans rQ8
  have rKB9 := (o9 _ _ _ (by decide)).trans rKB8
  have rdVB9 := (o9 _ _ _ (by decide)).trans rdVB8
  -- 10. dQ_part
  refine step_assign (v := tdQPart) (by
    repeat unfold evalOp
    simp [Option.bind, rdSB9, rKB9, NumericDType.mul, Tile.bop, Tile.dot, tdSBlk, tdQPart,
      Tile.ofReal]
    funext ⟨i, d, ⟨⟩⟩
    simp only [dQBlockContributionMasked, bIdx]
    congr 1; ring) fun s10 hm10 rdQP10 o10 => ?_
  have hmem10 : s10.mem = s.mem := hm10.trans hmem9
  have rDQP10 := (o10 _ _ _ (by decide)).trans rDQP9
  have rQDM10 := (o10 _ _ _ (by decide)).trans rQDM9
  have rKOP10 := (o10 _ _ _ hKOut.2.2.2.2.2.2.2.2.2.1).trans rKOP9
  have rVOP10 := (o10 _ _ _ hVOut.2.2.2.2.2.2.2.2.2.1).trans rVOP9
  have rQ10 := (o10 _ _ _ (by decide)).trans rQ9
  have rdSB10 := (o10 _ _ _ (by decide)).trans rdSB9
  have rdVB10 := (o10 _ _ _ (by decide)).trans rdVB9
  -- 11. dK_block
  refine step_assign (v := tdKBlk) (by
    repeat unfold evalOp
    simp [Option.bind, rdSB10, rQ10, NumericDType.mul, Tile.bop, Tile.dot, Tile.transpose,
      tdSBlk, tdKBlk, Tile.ofReal]
    funext ⟨j, d, ⟨⟩⟩
    simp only [attentionBackwardRealMasked, bIdx]
    congr 1; ring) fun s11 hm11 rdKB11 o11 => ?_
  have hmem11 : s11.mem = s.mem := hm11.trans hmem10
  have rDQP11 := (o11 _ _ _ (by decide)).trans rDQP10
  have rQDM11 := (o11 _ _ _ (by decide)).trans rQDM10
  have rKOP11 := (o11 _ _ _ hKOut.2.2.2.2.2.2.2.2.2.2).trans rKOP10
  have rVOP11 := (o11 _ _ _ hVOut.2.2.2.2.2.2.2.2.2.2).trans rVOP10
  have rdQP11 := (o11 _ _ _ (by decide)).trans rdQP10
  have rdVB11 := (o11 _ _ _ (by decide)).trans rdVB10
  exact ⟨s11, stepStmts.nil, hmem11, rDQP11, rQDM11, rKOP11, rVOP11, rdQP11, rdKB11, rdVB11⟩

/-! ### Shared 4-statement causal mask block (`causalBoundary` and `causalBoundaryD`) -/

private def causalMidStmts (M B N : Nat) : List Stmt :=
  [ Stmt.assign .bool [M, B * N] "causal_all"
      (Op.ge ComparableDType.nat Broadcast.nil.consL.consR
        (Op.expandDim ⟨1, by simp⟩ (Op.ref .nat [M] "q_rows"))
        (Op.expandDim ⟨0, by simp⟩ (Op.ref .nat [B * N] "offs_n")))
  , Stmt.assign .bool [M, B * N] "active_all"
      (Op.boolAnd Broadcast.nil.consSame.consSame
        (Op.ref .bool [M, B * N] "all_mask")
        (Op.ref .bool [M, B * N] "causal_all"))
  , Stmt.assign .bool [M, B] "causal_block"
      (Op.ge ComparableDType.nat Broadcast.nil.consL.consR
        (Op.expandDim ⟨1, by simp⟩ (Op.ref .nat [M] "q_rows"))
        (Op.expandDim ⟨0, by simp⟩ (Op.ref .nat [B] "offs_b")))
  , Stmt.assign .bool [M, B] "active_block"
      (Op.boolAnd Broadcast.nil.consSame.consSame
        (Op.ref .bool [M, B] "block_mask")
        (Op.ref .bool [M, B] "causal_block"))
  ]

private theorem causal_mid_exec {S_q M C B N : Nat} (qStart : Nat) (block : Fin N)
    (kOutPtrName vOutPtrName : RegName)
    (hKOut : kOutPtrName ∉ ["causal_all", "active_all", "causal_block", "active_block"])
    (hVOut : vOutPtrName ∉ ["causal_all", "active_all", "causal_block", "active_block"])
    (s : BlockState)
    {dqPtrs : Tile .nat [M, C]} {qdMask : Tile .bool [M, C]}
    {kOutPtrs vOutPtrs : Tile .nat [B, C]}
    {tQ tdO : Tile .real [M, C]} {tLSE : Tile .real [M]}
    {tKBlk tVBlk : Tile .real [B, C]} {tKAll tVAll : Tile .real [B * N, C]}
    (hQRows : s.regs .nat [M] "q_rows" = some ⟨fun idx => qStart * M + idx.1.val⟩)
    (hOffsB : s.regs .nat [B] "offs_b" = some ⟨fun idx => block.val * B + idx.1.val⟩)
    (hOffsN : s.regs .nat [B * N] "offs_n" = some ⟨fun idx => idx.1.val⟩)
    (hAllM : s.regs .bool [M, B * N] "all_mask" =
      some ⟨fun idx => queryBoundaryVisible (S_q := S_q) (S_k := B * N) (M := M) qStart idx.1 idx.2.1⟩)
    (hBlkM : s.regs .bool [M, B] "block_mask" =
      some ⟨fun idx => queryBoundaryVisible (S_q := S_q) (S_k := B * N) (M := M) qStart idx.1
        (StreamingAccumulator.blockIndex B N block.val block.isLt idx.2.1)⟩)
    (hDQPtrs : s.regs .nat [M, C] "dq_ptrs" = some dqPtrs)
    (hQDMask : s.regs .bool [M, C] "qd_mask" = some qdMask)
    (hKOutPtrs : s.regs .nat [B, C] kOutPtrName = some kOutPtrs)
    (hVOutPtrs : s.regs .nat [B, C] vOutPtrName = some vOutPtrs)
    (hQ : s.regs .real [M, C] "q" = some tQ)
    (hdO : s.regs .real [M, C] "dO" = some tdO)
    (hLSE : s.regs .real [M] "lse" = some tLSE)
    (hKBlk : s.regs .real [B, C] "k_block" = some tKBlk)
    (hVBlk : s.regs .real [B, C] "v_block" = some tVBlk)
    (hKAll : s.regs .real [B * N, C] "k_all" = some tKAll)
    (hVAll : s.regs .real [B * N, C] "v_all" = some tVAll) :
    ∃ sMid,
      stepStmts (causalMidStmts M B N) s = some sMid ∧
      sMid.mem = s.mem ∧
      sMid.regs .nat [M, C] "dq_ptrs" = some dqPtrs ∧
      sMid.regs .bool [M, C] "qd_mask" = some qdMask ∧
      sMid.regs .nat [B, C] kOutPtrName = some kOutPtrs ∧
      sMid.regs .nat [B, C] vOutPtrName = some vOutPtrs ∧
      sMid.regs .bool [M, B * N] "active_all" =
        some ⟨fun idx => queryBoundaryCausalVisible (S_q := S_q) (S_k := B * N) (M := M) qStart
          idx.1 idx.2.1⟩ ∧
      sMid.regs .bool [M, B] "active_block" =
        some ⟨fun idx => queryBoundaryCausalVisible (S_q := S_q) (S_k := B * N) (M := M) qStart
          idx.1 (StreamingAccumulator.blockIndex B N block.val block.isLt idx.2.1)⟩ ∧
      sMid.regs .real [M, C] "q" = some tQ ∧
      sMid.regs .real [M, C] "dO" = some tdO ∧
      sMid.regs .real [M] "lse" = some tLSE ∧
      sMid.regs .real [B, C] "k_block" = some tKBlk ∧
      sMid.regs .real [B, C] "v_block" = some tVBlk ∧
      sMid.regs .real [B * N, C] "k_all" = some tKAll ∧
      sMid.regs .real [B * N, C] "v_all" = some tVAll := by
  let tCausalAll : Tile .bool [M, B * N] :=
    ⟨fun idx => decide (idx.2.1.val ≤ qStart * M + idx.1.val)⟩
  let tActiveAll : Tile .bool [M, B * N] :=
    ⟨fun idx => queryBoundaryCausalVisible (S_q := S_q) (S_k := B * N) (M := M) qStart
      idx.1 idx.2.1⟩
  let tCausalBlk : Tile .bool [M, B] :=
    ⟨fun idx => decide (block.val * B + idx.2.1.val ≤ qStart * M + idx.1.val)⟩
  let tActiveBlk : Tile .bool [M, B] :=
    ⟨fun idx => queryBoundaryCausalVisible (S_q := S_q) (S_k := B * N) (M := M) qStart
      idx.1 (StreamingAccumulator.blockIndex B N block.val block.isLt idx.2.1)⟩
  simp only [List.mem_cons, List.not_mem_nil, or_false, not_or] at hKOut hVOut
  unfold causalMidStmts
  -- 1. causal_all
  refine step_assign (v := tCausalAll) (by
    repeat unfold evalOp
    simp [Option.bind, hQRows, hOffsN, Tile.cop, Tile.expandDim, TileShape.dropInsertedIndex,
      tCausalAll]
    rfl) fun s1 hm1 rCA1 o1 => ?_
  have rQR1 := (o1 _ _ _ (by decide)).trans hQRows
  have rOB1 := (o1 _ _ _ (by decide)).trans hOffsB
  have rAM1 := (o1 _ _ _ (by decide)).trans hAllM
  have rBM1 := (o1 _ _ _ (by decide)).trans hBlkM
  have rDQP1 := (o1 _ _ _ (by decide)).trans hDQPtrs
  have rQDM1 := (o1 _ _ _ (by decide)).trans hQDMask
  have rKOP1 := (o1 _ _ _ hKOut.1).trans hKOutPtrs
  have rVOP1 := (o1 _ _ _ hVOut.1).trans hVOutPtrs
  have rQ1 := (o1 _ _ _ (by decide)).trans hQ
  have rdO1 := (o1 _ _ _ (by decide)).trans hdO
  have rLSE1 := (o1 _ _ _ (by decide)).trans hLSE
  have rKB1 := (o1 _ _ _ (by decide)).trans hKBlk
  have rVB1 := (o1 _ _ _ (by decide)).trans hVBlk
  have rKA1 := (o1 _ _ _ (by decide)).trans hKAll
  have rVA1 := (o1 _ _ _ (by decide)).trans hVAll
  -- 2. active_all
  refine step_assign (v := tActiveAll) (by
    repeat unfold evalOp
    simp [Option.bind, rAM1, rCA1, Tile.bop, tCausalAll, tActiveAll]
    funext ⟨i, j, ⟨⟩⟩
    simp [queryBoundaryVisible, queryBoundaryCausalVisible]) fun s2 hm2 rAA2 o2 => ?_
  have hmem2 : s2.mem = s.mem := hm2.trans hm1
  have rQR2 := (o2 _ _ _ (by decide)).trans rQR1
  have rOB2 := (o2 _ _ _ (by decide)).trans rOB1
  have rBM2 := (o2 _ _ _ (by decide)).trans rBM1
  have rDQP2 := (o2 _ _ _ (by decide)).trans rDQP1
  have rQDM2 := (o2 _ _ _ (by decide)).trans rQDM1
  have rKOP2 := (o2 _ _ _ hKOut.2.1).trans rKOP1
  have rVOP2 := (o2 _ _ _ hVOut.2.1).trans rVOP1
  have rQ2 := (o2 _ _ _ (by decide)).trans rQ1
  have rdO2 := (o2 _ _ _ (by decide)).trans rdO1
  have rLSE2 := (o2 _ _ _ (by decide)).trans rLSE1
  have rKB2 := (o2 _ _ _ (by decide)).trans rKB1
  have rVB2 := (o2 _ _ _ (by decide)).trans rVB1
  have rKA2 := (o2 _ _ _ (by decide)).trans rKA1
  have rVA2 := (o2 _ _ _ (by decide)).trans rVA1
  -- 3. causal_block
  refine step_assign (v := tCausalBlk) (by
    repeat unfold evalOp
    simp [Option.bind, rQR2, rOB2, Tile.cop, Tile.expandDim, TileShape.dropInsertedIndex,
      tCausalBlk]
    rfl) fun s3 hm3 rCB3 o3 => ?_
  have hmem3 : s3.mem = s.mem := hm3.trans hmem2
  have rBM3 := (o3 _ _ _ (by decide)).trans rBM2
  have rAA3 := (o3 _ _ _ (by decide)).trans rAA2
  have rDQP3 := (o3 _ _ _ (by decide)).trans rDQP2
  have rQDM3 := (o3 _ _ _ (by decide)).trans rQDM2
  have rKOP3 := (o3 _ _ _ hKOut.2.2.1).trans rKOP2
  have rVOP3 := (o3 _ _ _ hVOut.2.2.1).trans rVOP2
  have rQ3 := (o3 _ _ _ (by decide)).trans rQ2
  have rdO3 := (o3 _ _ _ (by decide)).trans rdO2
  have rLSE3 := (o3 _ _ _ (by decide)).trans rLSE2
  have rKB3 := (o3 _ _ _ (by decide)).trans rKB2
  have rVB3 := (o3 _ _ _ (by decide)).trans rVB2
  have rKA3 := (o3 _ _ _ (by decide)).trans rKA2
  have rVA3 := (o3 _ _ _ (by decide)).trans rVA2
  -- 4. active_block
  refine step_assign (v := tActiveBlk) (by
    repeat unfold evalOp
    simp [Option.bind, rBM3, rCB3, Tile.bop, tCausalBlk, tActiveBlk]
    funext ⟨i, j, ⟨⟩⟩
    simp [queryBoundaryVisible, queryBoundaryCausalVisible, StreamingAccumulator.blockIndex])
    fun s4 hm4 rAB4 o4 => ?_
  have hmem4 : s4.mem = s.mem := hm4.trans hmem3
  have rAA4 := (o4 _ _ _ (by decide)).trans rAA3
  have rDQP4 := (o4 _ _ _ (by decide)).trans rDQP3
  have rQDM4 := (o4 _ _ _ (by decide)).trans rQDM3
  have rKOP4 := (o4 _ _ _ hKOut.2.2.2).trans rKOP3
  have rVOP4 := (o4 _ _ _ hVOut.2.2.2).trans rVOP3
  have rQ4 := (o4 _ _ _ (by decide)).trans rQ3
  have rdO4 := (o4 _ _ _ (by decide)).trans rdO3
  have rLSE4 := (o4 _ _ _ (by decide)).trans rLSE3
  have rKB4 := (o4 _ _ _ (by decide)).trans rKB3
  have rVB4 := (o4 _ _ _ (by decide)).trans rVB3
  have rKA4 := (o4 _ _ _ (by decide)).trans rKA3
  have rVA4 := (o4 _ _ _ (by decide)).trans rVA3
  exact ⟨s4, stepStmts.nil, hmem4, rDQP4, rQDM4, rKOP4, rVOP4, rAA4, rAB4,
    rQ4, rdO4, rLSE4, rKB4, rVB4, rKA4, rVA4⟩

/-! ### Shared 25-statement load prefix (`boundary` and `causalBoundary`) -/

set_option maxHeartbeats 800000 in
private theorem boundary_load_prefix_exec
    {S_q D M B N : Nat} (r : Regions) (qStart : Nat) (scale : ℝ)
    (Q : TileIndex [S_q, D] → ℝ) (K V : TileIndex [B * N, D] → ℝ)
    (dO : TileIndex [S_q, D] → ℝ) (LSE : Fin S_q → ℝ)
    (s₀ : BlockState) (block : Fin N)
    (hPid : s₀.pids 0 = block.val)
    (inputs : BoundaryInputs r Q K V dO LSE s₀) :
    ∃ s25,
      stepStmts ((fa1BackwardAtomicDQBoundaryKernel r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV
        S_q M D B N qStart scale).toAlgKernel.body.take 25) s₀ = some s25 ∧
      s25.mem = s₀.mem ∧
      s25.regs .nat [M] "q_rows" = some ⟨fun idx : TileIndex [M] => qStart * M + idx.1.val⟩ ∧
      s25.regs .nat [B] "offs_b" = some ⟨fun idx : TileIndex [B] => block.val * B + idx.1.val⟩ ∧
      s25.regs .nat [B * N] "offs_n" = some ⟨fun idx : TileIndex [B * N] => idx.1.val⟩ ∧
      s25.regs .nat [M, D] "dq_ptrs" =
        some (⟨Offset.rowMajor2D (rows := M) (cols := D) 0 D⟩ : Tile .nat [M, D]) ∧
      s25.regs .bool [M, D] "qd_mask" =
        some ({ data := fun idx : TileIndex [M, D] => decide (qStart * M + idx.1.val < S_q) } :
          Tile .bool [M, D]) ∧
      s25.regs .nat [B, D] "k_block_ptrs" =
        some (⟨Offset.rowMajor2D (rows := B) (cols := D) (block.val * B * D) D⟩ : Tile .nat [B, D]) ∧
      s25.regs .nat [B, D] "v_block_ptrs" =
        some (⟨Offset.rowMajor2D (rows := B) (cols := D) (block.val * B * D) D⟩ : Tile .nat [B, D]) ∧
      s25.regs .bool [M, B * N] "all_mask" =
        some (⟨fun idx : TileIndex [M, B * N] =>
          queryBoundaryVisible (S_q := S_q) (S_k := B * N) (M := M) qStart idx.1 idx.2.1⟩ :
          Tile .bool [M, B * N]) ∧
      s25.regs .bool [M, B] "block_mask" =
        some (⟨fun idx : TileIndex [M, B] =>
          queryBoundaryVisible (S_q := S_q) (S_k := B * N) (M := M) qStart
            idx.1 (StreamingAccumulator.blockIndex B N block.val block.isLt idx.2.1)⟩ :
          Tile .bool [M, B]) ∧
      s25.regs .real [M, D] "q" = some (Tile.ofReal (boundaryQBlock qStart Q)) ∧
      s25.regs .real [M, D] "dO" = some (Tile.ofReal (boundaryDOBlock qStart dO)) ∧
      s25.regs .real [M] "lse" = some (Tile.ofReal fun idx : TileIndex [M] => boundaryLSEBlock qStart LSE idx.1) ∧
      s25.regs .real [B, D] "k_block" =
        some (Tile.ofReal fun idx : TileIndex [B, D] =>
          K (StreamingAccumulator.blockIndex B N block.val block.isLt idx.1, idx.2.1, PUnit.unit)) ∧
      s25.regs .real [B, D] "v_block" =
        some (Tile.ofReal fun idx : TileIndex [B, D] =>
          V (StreamingAccumulator.blockIndex B N block.val block.isLt idx.1, idx.2.1, PUnit.unit)) ∧
      s25.regs .real [B * N, D] "k_all" = some (Tile.ofReal K) ∧
      s25.regs .real [B * N, D] "v_all" = some (Tile.ofReal V) := by
  have hQ0 : ∀ (i : Fin S_q) (d : Fin D),
      s₀.readMem r.q (i.val * D + d.val) = Q (i, d, PUnit.unit) := by
    intro i d
    simpa [InputAt, rowOff, Offset.rowMajor2D, Offset.strided] using inputs.q (i, d, PUnit.unit)
  have hK0 : ∀ (j : Fin (B * N)) (d : Fin D),
      s₀.readMem r.k (j.val * D + d.val) = K (j, d, PUnit.unit) := by
    intro j d
    simpa [InputAt, rowOff, Offset.rowMajor2D, Offset.strided] using inputs.k (j, d, PUnit.unit)
  have hV0 : ∀ (j : Fin (B * N)) (d : Fin D),
      s₀.readMem r.v (j.val * D + d.val) = V (j, d, PUnit.unit) := by
    intro j d
    simpa [InputAt, rowOff, Offset.rowMajor2D, Offset.strided] using inputs.v (j, d, PUnit.unit)
  have hdO0 : ∀ (i : Fin S_q) (d : Fin D),
      s₀.readMem r.dO (i.val * D + d.val) = dO (i, d, PUnit.unit) := by
    intro i d
    simpa [InputAt, rowOff, Offset.rowMajor2D, Offset.strided] using inputs.dO (i, d, PUnit.unit)
  have hLSE0 : ∀ (i : Fin S_q), s₀.readMem r.lse i.val = LSE i := by
    intro i
    simpa [InputAt] using inputs.lse (i, PUnit.unit)
  let bIdx (jL : Fin B) : Fin (B * N) := StreamingAccumulator.blockIndex B N block.val block.isLt jL
  let tBlockN : Tile .nat [] := Tile.scalar block.val
  let tOffsM : Tile .nat [M] := ⟨fun idx => idx.1.val⟩
  let tQRows : Tile .nat [M] := ⟨fun idx => qStart * M + idx.1.val⟩
  let tQMask : Tile .bool [M] := ⟨fun idx => decide (qStart * M + idx.1.val < S_q)⟩
  let tOffsB : Tile .nat [B] := ⟨fun idx => block.val * B + idx.1.val⟩
  let tOffsN : Tile .nat [B * N] := ⟨fun idx => idx.1.val⟩
  let tOffsD : Tile .nat [D] := ⟨fun idx => idx.1.val⟩
  let tDMask : Tile .bool [D] := ⟨fun _ => Bool.true⟩
  let tQDMask : Tile .bool [M, D] := ⟨fun idx => decide (qStart * M + idx.1.val < S_q)⟩
  let tAllMask : Tile .bool [M, B * N] :=
    ⟨fun idx => queryBoundaryVisible (S_q := S_q) (S_k := B * N) (M := M) qStart idx.1 idx.2.1⟩
  let tBlkMask : Tile .bool [M, B] :=
    ⟨fun idx => queryBoundaryVisible (S_q := S_q) (S_k := B * N) (M := M) qStart idx.1 (bIdx idx.2.1)⟩
  let tQPtrs : Tile .nat [M, D] := ⟨fun idx => (qStart * M + idx.1.val) * D + idx.2.1.val⟩
  let tDQPtrs : Tile .nat [M, D] := ⟨Offset.rowMajor2D (rows := M) (cols := D) 0 D⟩
  let tKBlkPtrs : Tile .nat [B, D] := ⟨Offset.rowMajor2D (rows := B) (cols := D) (block.val * B * D) D⟩
  let tKAllPtrs : Tile .nat [B * N, D] := ⟨Offset.rowMajor2D (rows := B * N) (cols := D) 0 D⟩
  let tQ : Tile .real [M, D] := Tile.ofReal (boundaryQBlock qStart Q)
  let tdO : Tile .real [M, D] := Tile.ofReal (boundaryDOBlock qStart dO)
  let tLSE : Tile .real [M] := Tile.ofReal fun idx => boundaryLSEBlock qStart LSE idx.1
  let tKBlk : Tile .real [B, D] := Tile.ofReal fun idx => K (bIdx idx.1, idx.2.1, PUnit.unit)
  let tVBlk : Tile .real [B, D] := Tile.ofReal fun idx => V (bIdx idx.1, idx.2.1, PUnit.unit)
  let tKAll : Tile .real [B * N, D] := Tile.ofReal K
  let tVAll : Tile .real [B * N, D] := Tile.ofReal V
  simp only [fa1BackwardAtomicDQBoundaryKernel, ComputeKernel.toAlgKernel_mk,
    ComputeStmt.listToAlgorithm?_nil, ComputeStmt.listToAlgorithm?_cons_assign_alg,
    ComputeStmt.listToAlgorithm?_cons_store_alg, ComputeStmt.listToAlgorithm?_cons_atomicAdd_alg,
    List.take]
  -- 1. block_n
  refine step_assign (v := tBlockN) (by simp [hPid, tBlockN]) fun s1 hm1 rBN1 o1 => ?_
  -- 2. offs_m
  refine step_assign (v := tOffsM) (by simp [Tile.vec, tOffsM]) fun s2 hm2 rOM2 o2 => ?_
  have rBN2 := (o2 _ _ _ (by decide)).trans rBN1
  -- 3. q_rows
  refine step_assign (v := tQRows) (by
    repeat unfold evalOp
    simp [Option.bind, rOM2, NumericDType.mul, NumericDType.add, Tile.bop, tOffsM, tQRows,
      -Tile.scalar_eta, Tile.scalar]) fun s3 hm3 rQR3 o3 => ?_
  have rBN3 := (o3 _ _ _ (by decide)).trans rBN2
  have rOM3 := (o3 _ _ _ (by decide)).trans rOM2
  -- 4. q_mask
  refine step_assign (v := tQMask) (by
    repeat unfold evalOp
    simp [Option.bind, rQR3, Tile.cop, ComparableDType.lt, tQRows, tQMask,
      -Tile.scalar_eta, Tile.scalar]
    rfl) fun s4 hm4 rQM4 o4 => ?_
  have rBN4 := (o4 _ _ _ (by decide)).trans rBN3
  have rOM4 := (o4 _ _ _ (by decide)).trans rOM3
  have rQR4 := (o4 _ _ _ (by decide)).trans rQR3
  -- 5. offs_b
  refine step_assign (v := tOffsB) (by
    simp [rBN4, NumericDType.mul, NumericDType.add, Tile.bop, Tile.vec, tBlockN, tOffsB])
    fun s5 hm5 rOB5 o5 => ?_
  have rOM5 := (o5 _ _ _ (by decide)).trans rOM4
  have rQR5 := (o5 _ _ _ (by decide)).trans rQR4
  have rQM5 := (o5 _ _ _ (by decide)).trans rQM4
  -- 6. offs_n
  refine step_assign (v := tOffsN) (by simp [Tile.vec, tOffsN]) fun s6 hm6 rON6 o6 => ?_
  have rOM6 := (o6 _ _ _ (by decide)).trans rOM5
  have rQR6 := (o6 _ _ _ (by decide)).trans rQR5
  have rQM6 := (o6 _ _ _ (by decide)).trans rQM5
  have rOB6 := (o6 _ _ _ (by decide)).trans rOB5
  -- 7. offs_d
  refine step_assign (v := tOffsD) (by simp [Tile.vec, tOffsD]) fun s7 hm7 rOD7 o7 => ?_
  have rOM7 := (o7 _ _ _ (by decide)).trans rOM6
  have rQR7 := (o7 _ _ _ (by decide)).trans rQR6
  have rQM7 := (o7 _ _ _ (by decide)).trans rQM6
  have rOB7 := (o7 _ _ _ (by decide)).trans rOB6
  have rON7 := (o7 _ _ _ (by decide)).trans rON6
  -- 8. d_mask
  refine step_assign (v := tDMask) (by
    repeat unfold evalOp
    simp [Option.bind, rOD7, Tile.cop, ComparableDType.lt, tOffsD, tDMask,
      -Tile.scalar_eta, Tile.scalar]) fun s8 hm8 rDM8 o8 => ?_
  have rOM8 := (o8 _ _ _ (by decide)).trans rOM7
  have rQR8 := (o8 _ _ _ (by decide)).trans rQR7
  have rQM8 := (o8 _ _ _ (by decide)).trans rQM7
  have rOB8 := (o8 _ _ _ (by decide)).trans rOB7
  have rON8 := (o8 _ _ _ (by decide)).trans rON7
  have rOD8 := (o8 _ _ _ (by decide)).trans rOD7
  -- 9. qd_mask
  refine step_assign (v := tQDMask) (by
    repeat unfold evalOp
    simp [Option.bind, rQM8, rDM8, Tile.bop, Tile.expandDim, TileShape.dropInsertedIndex,
      tQMask, tDMask, tQDMask]) fun s9 hm9 rQDM9 o9 => ?_
  have rOM9 := (o9 _ _ _ (by decide)).trans rOM8
  have rQR9 := (o9 _ _ _ (by decide)).trans rQR8
  have rQM9 := (o9 _ _ _ (by decide)).trans rQM8
  have rOB9 := (o9 _ _ _ (by decide)).trans rOB8
  have rON9 := (o9 _ _ _ (by decide)).trans rON8
  have rOD9 := (o9 _ _ _ (by decide)).trans rOD8
  -- 10. all_mask
  refine step_assign (v := tAllMask) (by
    repeat unfold evalOp
    simp [Option.bind, rQM9, rON9, Tile.bop, Tile.cop, ComparableDType.lt, Tile.expandDim,
      TileShape.dropInsertedIndex, tQMask, tOffsN, tAllMask, -Tile.scalar_eta, Tile.scalar]
    funext ⟨i, j, ⟨⟩⟩
    simp [queryBoundaryVisible]) fun s10 hm10 rAM10 o10 => ?_
  have rOM10 := (o10 _ _ _ (by decide)).trans rOM9
  have rQR10 := (o10 _ _ _ (by decide)).trans rQR9
  have rQM10 := (o10 _ _ _ (by decide)).trans rQM9
  have rOB10 := (o10 _ _ _ (by decide)).trans rOB9
  have rON10 := (o10 _ _ _ (by decide)).trans rON9
  have rOD10 := (o10 _ _ _ (by decide)).trans rOD9
  have rQDM10 := (o10 _ _ _ (by decide)).trans rQDM9
  -- 11. block_mask
  refine step_assign (v := tBlkMask) (by
    repeat unfold evalOp
    simp [Option.bind, rQM10, rOB10, Tile.bop, Tile.cop, ComparableDType.lt, Tile.expandDim,
      TileShape.dropInsertedIndex, tQMask, tOffsB, tBlkMask, -Tile.scalar_eta, Tile.scalar]
    funext ⟨i, j, ⟨⟩⟩
    simp [queryBoundaryVisible, blockIndex_lt block j]) fun s11 hm11 rBM11 o11 => ?_
  have rOM11 := (o11 _ _ _ (by decide)).trans rOM10
  have rQR11 := (o11 _ _ _ (by decide)).trans rQR10
  have rQM11 := (o11 _ _ _ (by decide)).trans rQM10
  have rOB11 := (o11 _ _ _ (by decide)).trans rOB10
  have rON11 := (o11 _ _ _ (by decide)).trans rON10
  have rOD11 := (o11 _ _ _ (by decide)).trans rOD10
  have rQDM11 := (o11 _ _ _ (by decide)).trans rQDM10
  have rAM11 := (o11 _ _ _ (by decide)).trans rAM10
  -- 12. q_ptrs
  refine step_assign (v := tQPtrs) (by
    repeat unfold evalOp
    simp [Option.bind, rQR11, rOD11, NumericDType.mul, NumericDType.add, Tile.bop,
      Tile.expandDim, TileShape.dropInsertedIndex, tQRows, tOffsD, tQPtrs]) fun s12 hm12 rQP12 o12 => ?_
  have rOM12 := (o12 _ _ _ (by decide)).trans rOM11
  have rQR12 := (o12 _ _ _ (by decide)).trans rQR11
  have rQM12 := (o12 _ _ _ (by decide)).trans rQM11
  have rOB12 := (o12 _ _ _ (by decide)).trans rOB11
  have rON12 := (o12 _ _ _ (by decide)).trans rON11
  have rOD12 := (o12 _ _ _ (by decide)).trans rOD11
  have rQDM12 := (o12 _ _ _ (by decide)).trans rQDM11
  have rAM12 := (o12 _ _ _ (by decide)).trans rAM11
  have rBM12 := (o12 _ _ _ (by decide)).trans rBM11
  -- 13. do_ptrs
  refine step_assign (v := tQPtrs) (by
    repeat unfold evalOp
    simp [Option.bind, rQR12, rOD12, NumericDType.mul, NumericDType.add, Tile.bop,
      Tile.expandDim, TileShape.dropInsertedIndex, tQRows, tOffsD, tQPtrs]) fun s13 hm13 rDP13 o13 => ?_
  have rOM13 := (o13 _ _ _ (by decide)).trans rOM12
  have rQR13 := (o13 _ _ _ (by decide)).trans rQR12
  have rQM13 := (o13 _ _ _ (by decide)).trans rQM12
  have rOB13 := (o13 _ _ _ (by decide)).trans rOB12
  have rON13 := (o13 _ _ _ (by decide)).trans rON12
  have rOD13 := (o13 _ _ _ (by decide)).trans rOD12
  have rQDM13 := (o13 _ _ _ (by decide)).trans rQDM12
  have rAM13 := (o13 _ _ _ (by decide)).trans rAM12
  have rBM13 := (o13 _ _ _ (by decide)).trans rBM12
  have rQP13 := (o13 _ _ _ (by decide)).trans rQP12
  -- 14. dq_ptrs
  refine step_assign (v := tDQPtrs) (by
    repeat unfold evalOp
    simp [Option.bind, rOM13, rOD13, NumericDType.mul, NumericDType.add, Tile.bop,
      Tile.expandDim, TileShape.dropInsertedIndex, tOffsM, tOffsD, tDQPtrs]
    funext ⟨i, d, ⟨⟩⟩; simp [Offset.rowMajor2D, Offset.strided]) fun s14 hm14 rDQP14 o14 => ?_
  have rQR14 := (o14 _ _ _ (by decide)).trans rQR13
  have rQM14 := (o14 _ _ _ (by decide)).trans rQM13
  have rOB14 := (o14 _ _ _ (by decide)).trans rOB13
  have rON14 := (o14 _ _ _ (by decide)).trans rON13
  have rOD14 := (o14 _ _ _ (by decide)).trans rOD13
  have rQDM14 := (o14 _ _ _ (by decide)).trans rQDM13
  have rAM14 := (o14 _ _ _ (by decide)).trans rAM13
  have rBM14 := (o14 _ _ _ (by decide)).trans rBM13
  have rQP14 := (o14 _ _ _ (by decide)).trans rQP13
  have rDP14 := (o14 _ _ _ (by decide)).trans rDP13
  -- 15. k_block_ptrs
  refine step_assign (v := tKBlkPtrs) (by
    repeat unfold evalOp
    simp [Option.bind, rOB14, rOD14, NumericDType.mul, NumericDType.add, Tile.bop,
      Tile.expandDim, TileShape.dropInsertedIndex, tOffsB, tOffsD, tKBlkPtrs]
    funext ⟨j, d, ⟨⟩⟩; simp [Offset.rowMajor2D, Offset.strided]; ring) fun s15 hm15 rKBP15 o15 => ?_
  have rQR15 := (o15 _ _ _ (by decide)).trans rQR14
  have rQM15 := (o15 _ _ _ (by decide)).trans rQM14
  have rOB15 := (o15 _ _ _ (by decide)).trans rOB14
  have rON15 := (o15 _ _ _ (by decide)).trans rON14
  have rOD15 := (o15 _ _ _ (by decide)).trans rOD14
  have rQDM15 := (o15 _ _ _ (by decide)).trans rQDM14
  have rAM15 := (o15 _ _ _ (by decide)).trans rAM14
  have rBM15 := (o15 _ _ _ (by decide)).trans rBM14
  have rQP15 := (o15 _ _ _ (by decide)).trans rQP14
  have rDP15 := (o15 _ _ _ (by decide)).trans rDP14
  have rDQP15 := (o15 _ _ _ (by decide)).trans rDQP14
  -- 16. v_block_ptrs
  refine step_assign (v := tKBlkPtrs) (by
    repeat unfold evalOp
    simp [Option.bind, rOB15, rOD15, NumericDType.mul, NumericDType.add, Tile.bop,
      Tile.expandDim, TileShape.dropInsertedIndex, tOffsB, tOffsD, tKBlkPtrs]
    funext ⟨j, d, ⟨⟩⟩; simp [Offset.rowMajor2D, Offset.strided]; ring) fun s16 hm16 rVBP16 o16 => ?_
  have rQR16 := (o16 _ _ _ (by decide)).trans rQR15
  have rQM16 := (o16 _ _ _ (by decide)).trans rQM15
  have rOB16 := (o16 _ _ _ (by decide)).trans rOB15
  have rON16 := (o16 _ _ _ (by decide)).trans rON15
  have rOD16 := (o16 _ _ _ (by decide)).trans rOD15
  have rQDM16 := (o16 _ _ _ (by decide)).trans rQDM15
  have rAM16 := (o16 _ _ _ (by decide)).trans rAM15
  have rBM16 := (o16 _ _ _ (by decide)).trans rBM15
  have rQP16 := (o16 _ _ _ (by decide)).trans rQP15
  have rDP16 := (o16 _ _ _ (by decide)).trans rDP15
  have rDQP16 := (o16 _ _ _ (by decide)).trans rDQP15
  have rKBP16 := (o16 _ _ _ (by decide)).trans rKBP15
  -- 17. k_all_ptrs
  refine step_assign (v := tKAllPtrs) (by
    repeat unfold evalOp
    simp [Option.bind, rON16, rOD16, NumericDType.mul, NumericDType.add, Tile.bop,
      Tile.expandDim, TileShape.dropInsertedIndex, tOffsN, tOffsD, tKAllPtrs]
    funext ⟨j, d, ⟨⟩⟩; simp [Offset.rowMajor2D, Offset.strided]) fun s17 hm17 rKAP17 o17 => ?_
  have rQR17 := (o17 _ _ _ (by decide)).trans rQR16
  have rQM17 := (o17 _ _ _ (by decide)).trans rQM16
  have rOB17 := (o17 _ _ _ (by decide)).trans rOB16
  have rON17 := (o17 _ _ _ (by decide)).trans rON16
  have rOD17 := (o17 _ _ _ (by decide)).trans rOD16
  have rQDM17 := (o17 _ _ _ (by decide)).trans rQDM16
  have rAM17 := (o17 _ _ _ (by decide)).trans rAM16
  have rBM17 := (o17 _ _ _ (by decide)).trans rBM16
  have rQP17 := (o17 _ _ _ (by decide)).trans rQP16
  have rDP17 := (o17 _ _ _ (by decide)).trans rDP16
  have rDQP17 := (o17 _ _ _ (by decide)).trans rDQP16
  have rKBP17 := (o17 _ _ _ (by decide)).trans rKBP16
  have rVBP17 := (o17 _ _ _ (by decide)).trans rVBP16
  -- 18. v_all_ptrs
  refine step_assign (v := tKAllPtrs) (by
    repeat unfold evalOp
    simp [Option.bind, rON17, rOD17, NumericDType.mul, NumericDType.add, Tile.bop,
      Tile.expandDim, TileShape.dropInsertedIndex, tOffsN, tOffsD, tKAllPtrs]
    funext ⟨j, d, ⟨⟩⟩; simp [Offset.rowMajor2D, Offset.strided]) fun s18 hm18 rVAP18 o18 => ?_
  have hmem18 : s18.mem = s₀.mem := by
    rw [hm18, hm17, hm16, hm15, hm14, hm13, hm12, hm11, hm10, hm9, hm8, hm7, hm6, hm5, hm4, hm3, hm2, hm1]
  have rQR18 := (o18 _ _ _ (by decide)).trans rQR17
  have rQM18 := (o18 _ _ _ (by decide)).trans rQM17
  have rOB18 := (o18 _ _ _ (by decide)).trans rOB17
  have rON18 := (o18 _ _ _ (by decide)).trans rON17
  have rQDM18 := (o18 _ _ _ (by decide)).trans rQDM17
  have rAM18 := (o18 _ _ _ (by decide)).trans rAM17
  have rBM18 := (o18 _ _ _ (by decide)).trans rBM17
  have rQP18 := (o18 _ _ _ (by decide)).trans rQP17
  have rDP18 := (o18 _ _ _ (by decide)).trans rDP17
  have rDQP18 := (o18 _ _ _ (by decide)).trans rDQP17
  have rKBP18 := (o18 _ _ _ (by decide)).trans rKBP17
  have rVBP18 := (o18 _ _ _ (by decide)).trans rVBP17
  have rKAP18 := (o18 _ _ _ (by decide)).trans rKAP17
  -- 19. q
  refine step_assign (v := tQ) (by
    simp only [evalOp, rQP18, rQDM18, Option.bind_eq_bind, Option.bind_some, Region.cast]
    congr 1; congr 1; funext ⟨i, d, ⟨⟩⟩
    simp only [tQDMask, tQPtrs, boundaryQBlock]
    by_cases hlt : qStart * M + i.val < S_q
    · simp only [hlt, decide_true, ↓reduceIte, ↓reduceDIte]
      rw [readMemValue_real_eq_some]
      simp only [BlockState.readMem, hmem18]
      exact congrArg some (hQ0 ⟨qStart * M + i.val, hlt⟩ d)
    · simp [hlt, -Tile.scalar_eta, Tile.scalar]) fun s19 hm19 rQ19 o19 => ?_
  have hmem19 : s19.mem = s₀.mem := hm19.trans hmem18
  have rQR19 := (o19 _ _ _ (by decide)).trans rQR18
  have rQM19 := (o19 _ _ _ (by decide)).trans rQM18
  have rOB19 := (o19 _ _ _ (by decide)).trans rOB18
  have rON19 := (o19 _ _ _ (by decide)).trans rON18
  have rQDM19 := (o19 _ _ _ (by decide)).trans rQDM18
  have rAM19 := (o19 _ _ _ (by decide)).trans rAM18
  have rBM19 := (o19 _ _ _ (by decide)).trans rBM18
  have rDP19 := (o19 _ _ _ (by decide)).trans rDP18
  have rDQP19 := (o19 _ _ _ (by decide)).trans rDQP18
  have rKBP19 := (o19 _ _ _ (by decide)).trans rKBP18
  have rVBP19 := (o19 _ _ _ (by decide)).trans rVBP18
  have rKAP19 := (o19 _ _ _ (by decide)).trans rKAP18
  have rVAP19 := (o19 _ _ _ (by decide)).trans rVAP18
  -- 20. dO
  refine step_assign (v := tdO) (by
    simp only [evalOp, rDP19, rQDM19, Option.bind_eq_bind, Option.bind_some, Region.cast]
    congr 1; congr 1; funext ⟨i, d, ⟨⟩⟩
    simp only [tQDMask, tQPtrs, boundaryDOBlock]
    by_cases hlt : qStart * M + i.val < S_q
    · simp only [hlt, decide_true, ↓reduceIte, ↓reduceDIte]
      rw [readMemValue_real_eq_some]
      simp only [BlockState.readMem, hmem19]
      exact congrArg some (hdO0 ⟨qStart * M + i.val, hlt⟩ d)
    · simp [hlt, -Tile.scalar_eta, Tile.scalar]) fun s20 hm20 rdO20 o20 => ?_
  have hmem20 : s20.mem = s₀.mem := hm20.trans hmem19
  have rQR20 := (o20 _ _ _ (by decide)).trans rQR19
  have rQM20 := (o20 _ _ _ (by decide)).trans rQM19
  have rOB20 := (o20 _ _ _ (by decide)).trans rOB19
  have rON20 := (o20 _ _ _ (by decide)).trans rON19
  have rQDM20 := (o20 _ _ _ (by decide)).trans rQDM19
  have rAM20 := (o20 _ _ _ (by decide)).trans rAM19
  have rBM20 := (o20 _ _ _ (by decide)).trans rBM19
  have rDQP20 := (o20 _ _ _ (by decide)).trans rDQP19
  have rKBP20 := (o20 _ _ _ (by decide)).trans rKBP19
  have rVBP20 := (o20 _ _ _ (by decide)).trans rVBP19
  have rKAP20 := (o20 _ _ _ (by decide)).trans rKAP19
  have rVAP20 := (o20 _ _ _ (by decide)).trans rVAP19
  have rQ20 := (o20 _ _ _ (by decide)).trans rQ19
  -- 21. lse
  refine step_assign (v := tLSE) (by
    simp only [evalOp, rQR20, rQM20, Option.bind_eq_bind, Option.bind_some, Region.cast]
    congr 1; congr 1; funext ⟨i, ⟨⟩⟩
    simp only [tQMask, tQRows, boundaryLSEBlock]
    by_cases hlt : qStart * M + i.val < S_q
    · simp only [hlt, decide_true, ↓reduceIte, ↓reduceDIte]
      rw [readMemValue_real_eq_some]
      simp only [BlockState.readMem, hmem20]
      exact congrArg some (hLSE0 ⟨qStart * M + i.val, hlt⟩)
    · simp [hlt, -Tile.scalar_eta, Tile.scalar]) fun s21 hm21 rLSE21 o21 => ?_
  have hmem21 : s21.mem = s₀.mem := hm21.trans hmem20
  have rQR21 := (o21 _ _ _ (by decide)).trans rQR20
  have rOB21 := (o21 _ _ _ (by decide)).trans rOB20
  have rON21 := (o21 _ _ _ (by decide)).trans rON20
  have rQDM21 := (o21 _ _ _ (by decide)).trans rQDM20
  have rAM21 := (o21 _ _ _ (by decide)).trans rAM20
  have rBM21 := (o21 _ _ _ (by decide)).trans rBM20
  have rDQP21 := (o21 _ _ _ (by decide)).trans rDQP20
  have rKBP21 := (o21 _ _ _ (by decide)).trans rKBP20
  have rVBP21 := (o21 _ _ _ (by decide)).trans rVBP20
  have rKAP21 := (o21 _ _ _ (by decide)).trans rKAP20
  have rVAP21 := (o21 _ _ _ (by decide)).trans rVAP20
  have rQ21 := (o21 _ _ _ (by decide)).trans rQ20
  have rdO21 := (o21 _ _ _ (by decide)).trans rdO20
  -- 22. k_block
  refine step_assign (v := tKBlk) (by
    simp only [evalOp, rKBP21, Option.bind_eq_bind, Option.bind_some, Region.cast]
    congr 1; congr 1; funext ⟨j, d, ⟨⟩⟩
    rw [readMemValue_real_eq_some, BlockState.readMem, hmem21]
    have hOff : block.val * B * D + j.val * D + d.val * 1 = (bIdx j).val * D + d.val := by
      simp [bIdx, StreamingAccumulator.blockIndex]; ring
    change some (s₀.readMem r.k (Offset.rowMajor2D (block.val * B * D) D (j, d, PUnit.unit))) =
      some (K (bIdx j, d, PUnit.unit))
    simp only [Offset.rowMajor2D, Offset.strided, hOff]
    exact congrArg some (hK0 (bIdx j) d)) fun s22 hm22 rKB22 o22 => ?_
  have hmem22 : s22.mem = s₀.mem := hm22.trans hmem21
  have rQR22 := (o22 _ _ _ (by decide)).trans rQR21
  have rOB22 := (o22 _ _ _ (by decide)).trans rOB21
  have rON22 := (o22 _ _ _ (by decide)).trans rON21
  have rQDM22 := (o22 _ _ _ (by decide)).trans rQDM21
  have rAM22 := (o22 _ _ _ (by decide)).trans rAM21
  have rBM22 := (o22 _ _ _ (by decide)).trans rBM21
  have rDQP22 := (o22 _ _ _ (by decide)).trans rDQP21
  have rKBP22 := (o22 _ _ _ (by decide)).trans rKBP21
  have rVBP22 := (o22 _ _ _ (by decide)).trans rVBP21
  have rKAP22 := (o22 _ _ _ (by decide)).trans rKAP21
  have rVAP22 := (o22 _ _ _ (by decide)).trans rVAP21
  have rQ22 := (o22 _ _ _ (by decide)).trans rQ21
  have rdO22 := (o22 _ _ _ (by decide)).trans rdO21
  have rLSE22 := (o22 _ _ _ (by decide)).trans rLSE21
  -- 23. v_block
  refine step_assign (v := tVBlk) (by
    simp only [evalOp, rVBP22, Option.bind_eq_bind, Option.bind_some, Region.cast]
    congr 1; congr 1; funext ⟨j, d, ⟨⟩⟩
    rw [readMemValue_real_eq_some, BlockState.readMem, hmem22]
    have hOff : block.val * B * D + j.val * D + d.val * 1 = (bIdx j).val * D + d.val := by
      simp [bIdx, StreamingAccumulator.blockIndex]; ring
    change some (s₀.readMem r.v (Offset.rowMajor2D (block.val * B * D) D (j, d, PUnit.unit))) =
      some (V (bIdx j, d, PUnit.unit))
    simp only [Offset.rowMajor2D, Offset.strided, hOff]
    exact congrArg some (hV0 (bIdx j) d)) fun s23 hm23 rVB23 o23 => ?_
  have hmem23 : s23.mem = s₀.mem := hm23.trans hmem22
  have rQR23 := (o23 _ _ _ (by decide)).trans rQR22
  have rOB23 := (o23 _ _ _ (by decide)).trans rOB22
  have rON23 := (o23 _ _ _ (by decide)).trans rON22
  have rQDM23 := (o23 _ _ _ (by decide)).trans rQDM22
  have rAM23 := (o23 _ _ _ (by decide)).trans rAM22
  have rBM23 := (o23 _ _ _ (by decide)).trans rBM22
  have rDQP23 := (o23 _ _ _ (by decide)).trans rDQP22
  have rKBP23 := (o23 _ _ _ (by decide)).trans rKBP22
  have rVBP23 := (o23 _ _ _ (by decide)).trans rVBP22
  have rKAP23 := (o23 _ _ _ (by decide)).trans rKAP22
  have rVAP23 := (o23 _ _ _ (by decide)).trans rVAP22
  have rQ23 := (o23 _ _ _ (by decide)).trans rQ22
  have rdO23 := (o23 _ _ _ (by decide)).trans rdO22
  have rLSE23 := (o23 _ _ _ (by decide)).trans rLSE22
  have rKB23 := (o23 _ _ _ (by decide)).trans rKB22
  -- 24. k_all
  refine step_assign (v := tKAll) (by
    simp only [evalOp, rKAP23, Option.bind_eq_bind, Option.bind_some, Region.cast]
    congr 1; congr 1; funext ⟨j, d, ⟨⟩⟩
    rw [readMemValue_real_eq_some]
    simp only [BlockState.readMem, hmem23, tKAllPtrs, Offset.rowMajor2D,
      Offset.strided, Nat.zero_add, Nat.mul_one]
    exact congrArg some (hK0 j d)) fun s24 hm24 rKA24 o24 => ?_
  have hmem24 : s24.mem = s₀.mem := hm24.trans hmem23
  have rQR24 := (o24 _ _ _ (by decide)).trans rQR23
  have rOB24 := (o24 _ _ _ (by decide)).trans rOB23
  have rON24 := (o24 _ _ _ (by decide)).trans rON23
  have rQDM24 := (o24 _ _ _ (by decide)).trans rQDM23
  have rAM24 := (o24 _ _ _ (by decide)).trans rAM23
  have rBM24 := (o24 _ _ _ (by decide)).trans rBM23
  have rDQP24 := (o24 _ _ _ (by decide)).trans rDQP23
  have rKBP24 := (o24 _ _ _ (by decide)).trans rKBP23
  have rVBP24 := (o24 _ _ _ (by decide)).trans rVBP23
  have rVAP24 := (o24 _ _ _ (by decide)).trans rVAP23
  have rQ24 := (o24 _ _ _ (by decide)).trans rQ23
  have rdO24 := (o24 _ _ _ (by decide)).trans rdO23
  have rLSE24 := (o24 _ _ _ (by decide)).trans rLSE23
  have rKB24 := (o24 _ _ _ (by decide)).trans rKB23
  have rVB24 := (o24 _ _ _ (by decide)).trans rVB23
  -- 25. v_all
  refine step_assign (v := tVAll) (by
    simp only [evalOp, rVAP24, Option.bind_eq_bind, Option.bind_some, Region.cast]
    congr 1; congr 1; funext ⟨j, d, ⟨⟩⟩
    rw [readMemValue_real_eq_some]
    simp only [BlockState.readMem, hmem24, tKAllPtrs, Offset.rowMajor2D,
      Offset.strided, Nat.zero_add, Nat.mul_one]
    exact congrArg some (hV0 j d)) fun s25 hm25 rVA25 o25 => ?_
  have hmem25 : s25.mem = s₀.mem := hm25.trans hmem24
  have rQR25 := (o25 _ _ _ (by decide)).trans rQR24
  have rOB25 := (o25 _ _ _ (by decide)).trans rOB24
  have rON25 := (o25 _ _ _ (by decide)).trans rON24
  have rQDM25 := (o25 _ _ _ (by decide)).trans rQDM24
  have rAM25 := (o25 _ _ _ (by decide)).trans rAM24
  have rBM25 := (o25 _ _ _ (by decide)).trans rBM24
  have rDQP25 := (o25 _ _ _ (by decide)).trans rDQP24
  have rKBP25 := (o25 _ _ _ (by decide)).trans rKBP24
  have rVBP25 := (o25 _ _ _ (by decide)).trans rVBP24
  have rQ25 := (o25 _ _ _ (by decide)).trans rQ24
  have rdO25 := (o25 _ _ _ (by decide)).trans rdO24
  have rLSE25 := (o25 _ _ _ (by decide)).trans rLSE24
  have rKB25 := (o25 _ _ _ (by decide)).trans rKB24
  have rVB25 := (o25 _ _ _ (by decide)).trans rVB24
  have rKA25 := (o25 _ _ _ (by decide)).trans rKA24
  exact ⟨s25, stepStmts.nil, hmem25, rQR25, rOB25, rON25, rDQP25, rQDM25,
    rKBP25, rVBP25, rAM25, rBM25, rQ25, rdO25, rLSE25, rKB25, rVB25, rKA25, rVA25⟩

/-! ### Shared 29-statement D-tail load prefix (`boundaryD` and `causalBoundaryD`) -/

set_option maxHeartbeats 1200000 in
private theorem boundaryD_load_prefix_exec
    {S_q D Bd M B N : Nat} (r : Regions) (qStart : Nat) (scale : ℝ)
    (Q : TileIndex [S_q, D] → ℝ) (K V : TileIndex [B * N, D] → ℝ)
    (dO : TileIndex [S_q, D] → ℝ) (LSE : Fin S_q → ℝ)
    (s₀ : BlockState) (block : Fin N)
    (hPid : s₀.pids 0 = block.val)
    (inputs : BoundaryInputs r Q K V dO LSE s₀) :
    ∃ s29,
      stepStmts ((fa1BackwardAtomicDQBoundaryDKernel r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV
        S_q M D Bd B N qStart scale).toAlgKernel.body.take 29) s₀ = some s29 ∧
      s29.mem = s₀.mem ∧
      s29.regs .nat [M] "q_rows" = some ⟨fun idx : TileIndex [M] => qStart * M + idx.1.val⟩ ∧
      s29.regs .nat [B] "offs_b" = some ⟨fun idx : TileIndex [B] => block.val * B + idx.1.val⟩ ∧
      s29.regs .nat [B * N] "offs_n" = some ⟨fun idx : TileIndex [B * N] => idx.1.val⟩ ∧
      s29.regs .nat [M, Bd] "dq_ptrs" =
        some (⟨Offset.rowMajor2D (rows := M) (cols := Bd) 0 Bd⟩ : Tile .nat [M, Bd]) ∧
      s29.regs .bool [M, Bd] "qd_mask" =
        some ({ data := fun idx : TileIndex [M, Bd] =>
          decide (qStart * M + idx.1.val < S_q ∧ idx.2.1.val < D) } : Tile .bool [M, Bd]) ∧
      s29.regs .nat [B, Bd] "k_block_out" =
        some (⟨Offset.rowMajor2D (rows := B) (cols := Bd) (block.val * B * Bd) Bd⟩ : Tile .nat [B, Bd]) ∧
      s29.regs .nat [B, Bd] "v_block_out" =
        some (⟨Offset.rowMajor2D (rows := B) (cols := Bd) (block.val * B * Bd) Bd⟩ : Tile .nat [B, Bd]) ∧
      s29.regs .bool [M, B * N] "all_mask" =
        some (⟨fun idx : TileIndex [M, B * N] =>
          queryBoundaryVisible (S_q := S_q) (S_k := B * N) (M := M) qStart idx.1 idx.2.1⟩ :
          Tile .bool [M, B * N]) ∧
      s29.regs .bool [M, B] "block_mask" =
        some (⟨fun idx : TileIndex [M, B] =>
          queryBoundaryVisible (S_q := S_q) (S_k := B * N) (M := M) qStart
            idx.1 (StreamingAccumulator.blockIndex B N block.val block.isLt idx.2.1)⟩ :
          Tile .bool [M, B]) ∧
      s29.regs .real [M, Bd] "q" =
        some (Tile.ofReal (boundaryQBlock qStart (Examples.padHeadD (Bd := Bd) Q))) ∧
      s29.regs .real [M, Bd] "dO" =
        some (Tile.ofReal (boundaryDOBlock qStart (Examples.padHeadD (Bd := Bd) dO))) ∧
      s29.regs .real [M] "lse" = some (Tile.ofReal fun idx : TileIndex [M] => boundaryLSEBlock qStart LSE idx.1) ∧
      s29.regs .real [B, Bd] "k_block" =
        some (Tile.ofReal fun idx : TileIndex [B, Bd] =>
          Examples.padHeadD (Bd := Bd) K
            (StreamingAccumulator.blockIndex B N block.val block.isLt idx.1, idx.2.1, PUnit.unit)) ∧
      s29.regs .real [B, Bd] "v_block" =
        some (Tile.ofReal fun idx : TileIndex [B, Bd] =>
          Examples.padHeadD (Bd := Bd) V
            (StreamingAccumulator.blockIndex B N block.val block.isLt idx.1, idx.2.1, PUnit.unit)) ∧
      s29.regs .real [B * N, Bd] "k_all" = some (Tile.ofReal (Examples.padHeadD (Bd := Bd) K)) ∧
      s29.regs .real [B * N, Bd] "v_all" = some (Tile.ofReal (Examples.padHeadD (Bd := Bd) V)) := by
  have hQ0 : ∀ (i : Fin S_q) (d : Fin D),
      s₀.readMem r.q (i.val * D + d.val) = Q (i, d, PUnit.unit) := by
    intro i d
    simpa [InputAt, rowOff, Offset.rowMajor2D, Offset.strided] using inputs.q (i, d, PUnit.unit)
  have hK0 : ∀ (j : Fin (B * N)) (d : Fin D),
      s₀.readMem r.k (j.val * D + d.val) = K (j, d, PUnit.unit) := by
    intro j d
    simpa [InputAt, rowOff, Offset.rowMajor2D, Offset.strided] using inputs.k (j, d, PUnit.unit)
  have hV0 : ∀ (j : Fin (B * N)) (d : Fin D),
      s₀.readMem r.v (j.val * D + d.val) = V (j, d, PUnit.unit) := by
    intro j d
    simpa [InputAt, rowOff, Offset.rowMajor2D, Offset.strided] using inputs.v (j, d, PUnit.unit)
  have hdO0 : ∀ (i : Fin S_q) (d : Fin D),
      s₀.readMem r.dO (i.val * D + d.val) = dO (i, d, PUnit.unit) := by
    intro i d
    simpa [InputAt, rowOff, Offset.rowMajor2D, Offset.strided] using inputs.dO (i, d, PUnit.unit)
  have hLSE0 : ∀ (i : Fin S_q), s₀.readMem r.lse i.val = LSE i := by
    intro i
    simpa [InputAt] using inputs.lse (i, PUnit.unit)
  let bIdx (jL : Fin B) : Fin (B * N) := StreamingAccumulator.blockIndex B N block.val block.isLt jL
  let tBlockN : Tile .nat [] := Tile.scalar block.val
  let tOffsM : Tile .nat [M] := ⟨fun idx => idx.1.val⟩
  let tQRows : Tile .nat [M] := ⟨fun idx => qStart * M + idx.1.val⟩
  let tQMask : Tile .bool [M] := ⟨fun idx => decide (qStart * M + idx.1.val < S_q)⟩
  let tOffsB : Tile .nat [B] := ⟨fun idx => block.val * B + idx.1.val⟩
  let tOffsN : Tile .nat [B * N] := ⟨fun idx => idx.1.val⟩
  let tOffsD : Tile .nat [Bd] := ⟨fun idx => idx.1.val⟩
  let tDMask : Tile .bool [Bd] := ⟨fun idx => decide (idx.1.val < D)⟩
  let tQDMask : Tile .bool [M, Bd] :=
    ⟨fun idx => decide (qStart * M + idx.1.val < S_q ∧ idx.2.1.val < D)⟩
  let tKVBlkMask : Tile .bool [B, Bd] := ⟨fun idx => decide (idx.2.1.val < D)⟩
  let tKVAllMask : Tile .bool [B * N, Bd] := ⟨fun idx => decide (idx.2.1.val < D)⟩
  let tAllMask : Tile .bool [M, B * N] :=
    ⟨fun idx => queryBoundaryVisible (S_q := S_q) (S_k := B * N) (M := M) qStart idx.1 idx.2.1⟩
  let tBlkMask : Tile .bool [M, B] :=
    ⟨fun idx => queryBoundaryVisible (S_q := S_q) (S_k := B * N) (M := M) qStart idx.1 (bIdx idx.2.1)⟩
  let tQPtrs : Tile .nat [M, Bd] := ⟨fun idx => (qStart * M + idx.1.val) * D + idx.2.1.val⟩
  let tDQPtrs : Tile .nat [M, Bd] := ⟨Offset.rowMajor2D (rows := M) (cols := Bd) 0 Bd⟩
  let tKBlkIn : Tile .nat [B, Bd] := ⟨fun idx => (block.val * B + idx.1.val) * D + idx.2.1.val⟩
  let tKAllIn : Tile .nat [B * N, Bd] := ⟨fun idx => idx.1.val * D + idx.2.1.val⟩
  let tKBlkOut : Tile .nat [B, Bd] :=
    ⟨Offset.rowMajor2D (rows := B) (cols := Bd) (block.val * B * Bd) Bd⟩
  let tQ : Tile .real [M, Bd] :=
    Tile.ofReal (boundaryQBlock qStart (Examples.padHeadD (Bd := Bd) Q))
  let tdO : Tile .real [M, Bd] :=
    Tile.ofReal (boundaryDOBlock qStart (Examples.padHeadD (Bd := Bd) dO))
  let tLSE : Tile .real [M] := Tile.ofReal fun idx => boundaryLSEBlock qStart LSE idx.1
  let tKBlk : Tile .real [B, Bd] :=
    Tile.ofReal fun idx => Examples.padHeadD (Bd := Bd) K (bIdx idx.1, idx.2.1, PUnit.unit)
  let tVBlk : Tile .real [B, Bd] :=
    Tile.ofReal fun idx => Examples.padHeadD (Bd := Bd) V (bIdx idx.1, idx.2.1, PUnit.unit)
  let tKAll : Tile .real [B * N, Bd] := Tile.ofReal (Examples.padHeadD (Bd := Bd) K)
  let tVAll : Tile .real [B * N, Bd] := Tile.ofReal (Examples.padHeadD (Bd := Bd) V)
  simp only [fa1BackwardAtomicDQBoundaryDKernel, ComputeKernel.toAlgKernel_mk,
    ComputeStmt.listToAlgorithm?_nil, ComputeStmt.listToAlgorithm?_cons_assign_alg,
    ComputeStmt.listToAlgorithm?_cons_store_alg, ComputeStmt.listToAlgorithm?_cons_atomicAdd_alg,
    List.take]
  -- 1. block_n
  refine step_assign (v := tBlockN) (by simp [hPid, tBlockN]) fun s1 hm1 rBN1 o1 => ?_
  -- 2. offs_m
  refine step_assign (v := tOffsM) (by simp [Tile.vec, tOffsM]) fun s2 hm2 rOM2 o2 => ?_
  have rBN2 := (o2 _ _ _ (by decide)).trans rBN1
  -- 3. q_rows
  refine step_assign (v := tQRows) (by
    repeat unfold evalOp
    simp [Option.bind, rOM2, NumericDType.mul, NumericDType.add, Tile.bop, tOffsM, tQRows,
      -Tile.scalar_eta, Tile.scalar]) fun s3 hm3 rQR3 o3 => ?_
  have rBN3 := (o3 _ _ _ (by decide)).trans rBN2
  have rOM3 := (o3 _ _ _ (by decide)).trans rOM2
  -- 4. q_mask
  refine step_assign (v := tQMask) (by
    repeat unfold evalOp
    simp [Option.bind, rQR3, Tile.cop, ComparableDType.lt, tQRows, tQMask,
      -Tile.scalar_eta, Tile.scalar]
    rfl) fun s4 hm4 rQM4 o4 => ?_
  have rBN4 := (o4 _ _ _ (by decide)).trans rBN3
  have rOM4 := (o4 _ _ _ (by decide)).trans rOM3
  have rQR4 := (o4 _ _ _ (by decide)).trans rQR3
  -- 5. offs_b
  refine step_assign (v := tOffsB) (by
    simp [rBN4, NumericDType.mul, NumericDType.add, Tile.bop, Tile.vec, tBlockN, tOffsB])
    fun s5 hm5 rOB5 o5 => ?_
  have rOM5 := (o5 _ _ _ (by decide)).trans rOM4
  have rQR5 := (o5 _ _ _ (by decide)).trans rQR4
  have rQM5 := (o5 _ _ _ (by decide)).trans rQM4
  -- 6. offs_n
  refine step_assign (v := tOffsN) (by simp [Tile.vec, tOffsN]) fun s6 hm6 rON6 o6 => ?_
  have rOM6 := (o6 _ _ _ (by decide)).trans rOM5
  have rQR6 := (o6 _ _ _ (by decide)).trans rQR5
  have rQM6 := (o6 _ _ _ (by decide)).trans rQM5
  have rOB6 := (o6 _ _ _ (by decide)).trans rOB5
  -- 7. offs_d
  refine step_assign (v := tOffsD) (by simp [Tile.vec, tOffsD]) fun s7 hm7 rOD7 o7 => ?_
  have rOM7 := (o7 _ _ _ (by decide)).trans rOM6
  have rQR7 := (o7 _ _ _ (by decide)).trans rQR6
  have rQM7 := (o7 _ _ _ (by decide)).trans rQM6
  have rOB7 := (o7 _ _ _ (by decide)).trans rOB6
  have rON7 := (o7 _ _ _ (by decide)).trans rON6
  -- 8. d_mask
  refine step_assign (v := tDMask) (by
    repeat unfold evalOp
    simp [Option.bind, rOD7, Tile.cop, ComparableDType.lt, tOffsD, tDMask,
      -Tile.scalar_eta, Tile.scalar]
    rfl) fun s8 hm8 rDM8 o8 => ?_
  have rOM8 := (o8 _ _ _ (by decide)).trans rOM7
  have rQR8 := (o8 _ _ _ (by decide)).trans rQR7
  have rQM8 := (o8 _ _ _ (by decide)).trans rQM7
  have rOB8 := (o8 _ _ _ (by decide)).trans rOB7
  have rON8 := (o8 _ _ _ (by decide)).trans rON7
  have rOD8 := (o8 _ _ _ (by decide)).trans rOD7
  -- 9. qd_mask
  refine step_assign (v := tQDMask) (by
    repeat unfold evalOp
    simp [Option.bind, rQM8, rDM8, Tile.bop, Tile.expandDim, TileShape.dropInsertedIndex,
      tQMask, tDMask, tQDMask]) fun s9 hm9 rQDM9 o9 => ?_
  have rOM9 := (o9 _ _ _ (by decide)).trans rOM8
  have rQR9 := (o9 _ _ _ (by decide)).trans rQR8
  have rQM9 := (o9 _ _ _ (by decide)).trans rQM8
  have rOB9 := (o9 _ _ _ (by decide)).trans rOB8
  have rON9 := (o9 _ _ _ (by decide)).trans rON8
  have rOD9 := (o9 _ _ _ (by decide)).trans rOD8
  have rDM9 := (o9 _ _ _ (by decide)).trans rDM8
  -- 10. kv_block_mask
  refine step_assign (v := tKVBlkMask) (by
    repeat unfold evalOp
    simp [Option.bind, rOB9, rDM9, Tile.bop, Tile.cop, ComparableDType.lt, Tile.expandDim,
      TileShape.dropInsertedIndex, tOffsB, tDMask, tKVBlkMask, -Tile.scalar_eta, Tile.scalar]
    funext ⟨j, d, ⟨⟩⟩
    simp [blockIndex_lt block j]) fun s10 hm10 rKVBM10 o10 => ?_
  have rOM10 := (o10 _ _ _ (by decide)).trans rOM9
  have rQR10 := (o10 _ _ _ (by decide)).trans rQR9
  have rQM10 := (o10 _ _ _ (by decide)).trans rQM9
  have rOB10 := (o10 _ _ _ (by decide)).trans rOB9
  have rON10 := (o10 _ _ _ (by decide)).trans rON9
  have rOD10 := (o10 _ _ _ (by decide)).trans rOD9
  have rDM10 := (o10 _ _ _ (by decide)).trans rDM9
  have rQDM10 := (o10 _ _ _ (by decide)).trans rQDM9
  -- 11. kv_all_mask
  refine step_assign (v := tKVAllMask) (by
    repeat unfold evalOp
    simp [Option.bind, rON10, rDM10, Tile.bop, Tile.cop, ComparableDType.lt, Tile.expandDim,
      TileShape.dropInsertedIndex, tOffsN, tDMask, tKVAllMask, -Tile.scalar_eta, Tile.scalar])
    fun s11 hm11 rKVAM11 o11 => ?_
  have rOM11 := (o11 _ _ _ (by decide)).trans rOM10
  have rQR11 := (o11 _ _ _ (by decide)).trans rQR10
  have rQM11 := (o11 _ _ _ (by decide)).trans rQM10
  have rOB11 := (o11 _ _ _ (by decide)).trans rOB10
  have rON11 := (o11 _ _ _ (by decide)).trans rON10
  have rOD11 := (o11 _ _ _ (by decide)).trans rOD10
  have rQDM11 := (o11 _ _ _ (by decide)).trans rQDM10
  have rKVBM11 := (o11 _ _ _ (by decide)).trans rKVBM10
  -- 12. all_mask
  refine step_assign (v := tAllMask) (by
    repeat unfold evalOp
    simp [Option.bind, rQM11, rON11, Tile.bop, Tile.cop, ComparableDType.lt, Tile.expandDim,
      TileShape.dropInsertedIndex, tQMask, tOffsN, tAllMask, -Tile.scalar_eta, Tile.scalar]
    funext ⟨i, j, ⟨⟩⟩
    simp [queryBoundaryVisible]) fun s12 hm12 rAM12 o12 => ?_
  have rOM12 := (o12 _ _ _ (by decide)).trans rOM11
  have rQR12 := (o12 _ _ _ (by decide)).trans rQR11
  have rQM12 := (o12 _ _ _ (by decide)).trans rQM11
  have rOB12 := (o12 _ _ _ (by decide)).trans rOB11
  have rON12 := (o12 _ _ _ (by decide)).trans rON11
  have rOD12 := (o12 _ _ _ (by decide)).trans rOD11
  have rQDM12 := (o12 _ _ _ (by decide)).trans rQDM11
  have rKVBM12 := (o12 _ _ _ (by decide)).trans rKVBM11
  have rKVAM12 := (o12 _ _ _ (by decide)).trans rKVAM11
  -- 13. block_mask
  refine step_assign (v := tBlkMask) (by
    repeat unfold evalOp
    simp [Option.bind, rQM12, rOB12, Tile.bop, Tile.cop, ComparableDType.lt, Tile.expandDim,
      TileShape.dropInsertedIndex, tQMask, tOffsB, tBlkMask, -Tile.scalar_eta, Tile.scalar]
    funext ⟨i, j, ⟨⟩⟩
    simp [queryBoundaryVisible, blockIndex_lt block j]) fun s13 hm13 rBM13 o13 => ?_
  have rOM13 := (o13 _ _ _ (by decide)).trans rOM12
  have rQR13 := (o13 _ _ _ (by decide)).trans rQR12
  have rQM13 := (o13 _ _ _ (by decide)).trans rQM12
  have rOB13 := (o13 _ _ _ (by decide)).trans rOB12
  have rON13 := (o13 _ _ _ (by decide)).trans rON12
  have rOD13 := (o13 _ _ _ (by decide)).trans rOD12
  have rQDM13 := (o13 _ _ _ (by decide)).trans rQDM12
  have rKVBM13 := (o13 _ _ _ (by decide)).trans rKVBM12
  have rKVAM13 := (o13 _ _ _ (by decide)).trans rKVAM12
  have rAM13 := (o13 _ _ _ (by decide)).trans rAM12
  -- 14. q_ptrs
  refine step_assign (v := tQPtrs) (by
    repeat unfold evalOp
    simp [Option.bind, rQR13, rOD13, NumericDType.mul, NumericDType.add, Tile.bop,
      Tile.expandDim, TileShape.dropInsertedIndex, tQRows, tOffsD, tQPtrs]) fun s14 hm14 rQP14 o14 => ?_
  have rOM14 := (o14 _ _ _ (by decide)).trans rOM13
  have rQR14 := (o14 _ _ _ (by decide)).trans rQR13
  have rQM14 := (o14 _ _ _ (by decide)).trans rQM13
  have rOB14 := (o14 _ _ _ (by decide)).trans rOB13
  have rON14 := (o14 _ _ _ (by decide)).trans rON13
  have rOD14 := (o14 _ _ _ (by decide)).trans rOD13
  have rQDM14 := (o14 _ _ _ (by decide)).trans rQDM13
  have rKVBM14 := (o14 _ _ _ (by decide)).trans rKVBM13
  have rKVAM14 := (o14 _ _ _ (by decide)).trans rKVAM13
  have rAM14 := (o14 _ _ _ (by decide)).trans rAM13
  have rBM14 := (o14 _ _ _ (by decide)).trans rBM13
  -- 15. do_ptrs
  refine step_assign (v := tQPtrs) (by
    repeat unfold evalOp
    simp [Option.bind, rQR14, rOD14, NumericDType.mul, NumericDType.add, Tile.bop,
      Tile.expandDim, TileShape.dropInsertedIndex, tQRows, tOffsD, tQPtrs]) fun s15 hm15 rDP15 o15 => ?_
  have rOM15 := (o15 _ _ _ (by decide)).trans rOM14
  have rQR15 := (o15 _ _ _ (by decide)).trans rQR14
  have rQM15 := (o15 _ _ _ (by decide)).trans rQM14
  have rOB15 := (o15 _ _ _ (by decide)).trans rOB14
  have rON15 := (o15 _ _ _ (by decide)).trans rON14
  have rOD15 := (o15 _ _ _ (by decide)).trans rOD14
  have rQDM15 := (o15 _ _ _ (by decide)).trans rQDM14
  have rKVBM15 := (o15 _ _ _ (by decide)).trans rKVBM14
  have rKVAM15 := (o15 _ _ _ (by decide)).trans rKVAM14
  have rAM15 := (o15 _ _ _ (by decide)).trans rAM14
  have rBM15 := (o15 _ _ _ (by decide)).trans rBM14
  have rQP15 := (o15 _ _ _ (by decide)).trans rQP14
  -- 16. dq_ptrs
  refine step_assign (v := tDQPtrs) (by
    repeat unfold evalOp
    simp [Option.bind, rOM15, rOD15, NumericDType.mul, NumericDType.add, Tile.bop,
      Tile.expandDim, TileShape.dropInsertedIndex, tOffsM, tOffsD, tDQPtrs]
    funext ⟨i, d, ⟨⟩⟩; simp [Offset.rowMajor2D, Offset.strided]) fun s16 hm16 rDQP16 o16 => ?_
  have rQR16 := (o16 _ _ _ (by decide)).trans rQR15
  have rQM16 := (o16 _ _ _ (by decide)).trans rQM15
  have rOB16 := (o16 _ _ _ (by decide)).trans rOB15
  have rON16 := (o16 _ _ _ (by decide)).trans rON15
  have rOD16 := (o16 _ _ _ (by decide)).trans rOD15
  have rQDM16 := (o16 _ _ _ (by decide)).trans rQDM15
  have rKVBM16 := (o16 _ _ _ (by decide)).trans rKVBM15
  have rKVAM16 := (o16 _ _ _ (by decide)).trans rKVAM15
  have rAM16 := (o16 _ _ _ (by decide)).trans rAM15
  have rBM16 := (o16 _ _ _ (by decide)).trans rBM15
  have rQP16 := (o16 _ _ _ (by decide)).trans rQP15
  have rDP16 := (o16 _ _ _ (by decide)).trans rDP15
  -- 17. k_block_in
  refine step_assign (v := tKBlkIn) (by
    repeat unfold evalOp
    simp [Option.bind, rOB16, rOD16, NumericDType.mul, NumericDType.add, Tile.bop,
      Tile.expandDim, TileShape.dropInsertedIndex, tOffsB, tOffsD, tKBlkIn]) fun s17 hm17 rKBI17 o17 => ?_
  have rQR17 := (o17 _ _ _ (by decide)).trans rQR16
  have rQM17 := (o17 _ _ _ (by decide)).trans rQM16
  have rOB17 := (o17 _ _ _ (by decide)).trans rOB16
  have rON17 := (o17 _ _ _ (by decide)).trans rON16
  have rOD17 := (o17 _ _ _ (by decide)).trans rOD16
  have rQDM17 := (o17 _ _ _ (by decide)).trans rQDM16
  have rKVBM17 := (o17 _ _ _ (by decide)).trans rKVBM16
  have rKVAM17 := (o17 _ _ _ (by decide)).trans rKVAM16
  have rAM17 := (o17 _ _ _ (by decide)).trans rAM16
  have rBM17 := (o17 _ _ _ (by decide)).trans rBM16
  have rQP17 := (o17 _ _ _ (by decide)).trans rQP16
  have rDP17 := (o17 _ _ _ (by decide)).trans rDP16
  have rDQP17 := (o17 _ _ _ (by decide)).trans rDQP16
  -- 18. v_block_in
  refine step_assign (v := tKBlkIn) (by
    repeat unfold evalOp
    simp [Option.bind, rOB17, rOD17, NumericDType.mul, NumericDType.add, Tile.bop,
      Tile.expandDim, TileShape.dropInsertedIndex, tOffsB, tOffsD, tKBlkIn]) fun s18 hm18 rVBI18 o18 => ?_
  have rQR18 := (o18 _ _ _ (by decide)).trans rQR17
  have rQM18 := (o18 _ _ _ (by decide)).trans rQM17
  have rOB18 := (o18 _ _ _ (by decide)).trans rOB17
  have rON18 := (o18 _ _ _ (by decide)).trans rON17
  have rOD18 := (o18 _ _ _ (by decide)).trans rOD17
  have rQDM18 := (o18 _ _ _ (by decide)).trans rQDM17
  have rKVBM18 := (o18 _ _ _ (by decide)).trans rKVBM17
  have rKVAM18 := (o18 _ _ _ (by decide)).trans rKVAM17
  have rAM18 := (o18 _ _ _ (by decide)).trans rAM17
  have rBM18 := (o18 _ _ _ (by decide)).trans rBM17
  have rQP18 := (o18 _ _ _ (by decide)).trans rQP17
  have rDP18 := (o18 _ _ _ (by decide)).trans rDP17
  have rDQP18 := (o18 _ _ _ (by decide)).trans rDQP17
  have rKBI18 := (o18 _ _ _ (by decide)).trans rKBI17
  -- 19. k_all_in
  refine step_assign (v := tKAllIn) (by
    repeat unfold evalOp
    simp [Option.bind, rON18, rOD18, NumericDType.mul, NumericDType.add, Tile.bop,
      Tile.expandDim, TileShape.dropInsertedIndex, tOffsN, tOffsD, tKAllIn]) fun s19 hm19 rKAI19 o19 => ?_
  have rQR19 := (o19 _ _ _ (by decide)).trans rQR18
  have rQM19 := (o19 _ _ _ (by decide)).trans rQM18
  have rOB19 := (o19 _ _ _ (by decide)).trans rOB18
  have rON19 := (o19 _ _ _ (by decide)).trans rON18
  have rOD19 := (o19 _ _ _ (by decide)).trans rOD18
  have rQDM19 := (o19 _ _ _ (by decide)).trans rQDM18
  have rKVBM19 := (o19 _ _ _ (by decide)).trans rKVBM18
  have rKVAM19 := (o19 _ _ _ (by decide)).trans rKVAM18
  have rAM19 := (o19 _ _ _ (by decide)).trans rAM18
  have rBM19 := (o19 _ _ _ (by decide)).trans rBM18
  have rQP19 := (o19 _ _ _ (by decide)).trans rQP18
  have rDP19 := (o19 _ _ _ (by decide)).trans rDP18
  have rDQP19 := (o19 _ _ _ (by decide)).trans rDQP18
  have rKBI19 := (o19 _ _ _ (by decide)).trans rKBI18
  have rVBI19 := (o19 _ _ _ (by decide)).trans rVBI18
  -- 20. v_all_in
  refine step_assign (v := tKAllIn) (by
    repeat unfold evalOp
    simp [Option.bind, rON19, rOD19, NumericDType.mul, NumericDType.add, Tile.bop,
      Tile.expandDim, TileShape.dropInsertedIndex, tOffsN, tOffsD, tKAllIn]) fun s20 hm20 rVAI20 o20 => ?_
  have rQR20 := (o20 _ _ _ (by decide)).trans rQR19
  have rQM20 := (o20 _ _ _ (by decide)).trans rQM19
  have rOB20 := (o20 _ _ _ (by decide)).trans rOB19
  have rON20 := (o20 _ _ _ (by decide)).trans rON19
  have rOD20 := (o20 _ _ _ (by decide)).trans rOD19
  have rQDM20 := (o20 _ _ _ (by decide)).trans rQDM19
  have rKVBM20 := (o20 _ _ _ (by decide)).trans rKVBM19
  have rKVAM20 := (o20 _ _ _ (by decide)).trans rKVAM19
  have rAM20 := (o20 _ _ _ (by decide)).trans rAM19
  have rBM20 := (o20 _ _ _ (by decide)).trans rBM19
  have rQP20 := (o20 _ _ _ (by decide)).trans rQP19
  have rDP20 := (o20 _ _ _ (by decide)).trans rDP19
  have rDQP20 := (o20 _ _ _ (by decide)).trans rDQP19
  have rKBI20 := (o20 _ _ _ (by decide)).trans rKBI19
  have rVBI20 := (o20 _ _ _ (by decide)).trans rVBI19
  have rKAI20 := (o20 _ _ _ (by decide)).trans rKAI19
  -- 21. k_block_out
  refine step_assign (v := tKBlkOut) (by
    repeat unfold evalOp
    simp [Option.bind, rOB20, rOD20, NumericDType.mul, NumericDType.add, Tile.bop,
      Tile.expandDim, TileShape.dropInsertedIndex, tOffsB, tOffsD, tKBlkOut]
    funext ⟨j, d, ⟨⟩⟩; simp [Offset.rowMajor2D, Offset.strided]; ring) fun s21 hm21 rKBO21 o21 => ?_
  have rQR21 := (o21 _ _ _ (by decide)).trans rQR20
  have rQM21 := (o21 _ _ _ (by decide)).trans rQM20
  have rOB21 := (o21 _ _ _ (by decide)).trans rOB20
  have rON21 := (o21 _ _ _ (by decide)).trans rON20
  have rOD21 := (o21 _ _ _ (by decide)).trans rOD20
  have rQDM21 := (o21 _ _ _ (by decide)).trans rQDM20
  have rKVBM21 := (o21 _ _ _ (by decide)).trans rKVBM20
  have rKVAM21 := (o21 _ _ _ (by decide)).trans rKVAM20
  have rAM21 := (o21 _ _ _ (by decide)).trans rAM20
  have rBM21 := (o21 _ _ _ (by decide)).trans rBM20
  have rQP21 := (o21 _ _ _ (by decide)).trans rQP20
  have rDP21 := (o21 _ _ _ (by decide)).trans rDP20
  have rDQP21 := (o21 _ _ _ (by decide)).trans rDQP20
  have rKBI21 := (o21 _ _ _ (by decide)).trans rKBI20
  have rVBI21 := (o21 _ _ _ (by decide)).trans rVBI20
  have rKAI21 := (o21 _ _ _ (by decide)).trans rKAI20
  have rVAI21 := (o21 _ _ _ (by decide)).trans rVAI20
  -- 22. v_block_out
  refine step_assign (v := tKBlkOut) (by
    repeat unfold evalOp
    simp [Option.bind, rOB21, rOD21, NumericDType.mul, NumericDType.add, Tile.bop,
      Tile.expandDim, TileShape.dropInsertedIndex, tOffsB, tOffsD, tKBlkOut]
    funext ⟨j, d, ⟨⟩⟩; simp [Offset.rowMajor2D, Offset.strided]; ring) fun s22 hm22 rVBO22 o22 => ?_
  have hmem22 : s22.mem = s₀.mem := by
    rw [hm22, hm21, hm20, hm19, hm18, hm17, hm16, hm15, hm14, hm13, hm12, hm11, hm10, hm9, hm8, hm7, hm6, hm5, hm4, hm3, hm2, hm1]
  have rQR22 := (o22 _ _ _ (by decide)).trans rQR21
  have rQM22 := (o22 _ _ _ (by decide)).trans rQM21
  have rOB22 := (o22 _ _ _ (by decide)).trans rOB21
  have rON22 := (o22 _ _ _ (by decide)).trans rON21
  have rQDM22 := (o22 _ _ _ (by decide)).trans rQDM21
  have rKVBM22 := (o22 _ _ _ (by decide)).trans rKVBM21
  have rKVAM22 := (o22 _ _ _ (by decide)).trans rKVAM21
  have rAM22 := (o22 _ _ _ (by decide)).trans rAM21
  have rBM22 := (o22 _ _ _ (by decide)).trans rBM21
  have rQP22 := (o22 _ _ _ (by decide)).trans rQP21
  have rDP22 := (o22 _ _ _ (by decide)).trans rDP21
  have rDQP22 := (o22 _ _ _ (by decide)).trans rDQP21
  have rKBI22 := (o22 _ _ _ (by decide)).trans rKBI21
  have rVBI22 := (o22 _ _ _ (by decide)).trans rVBI21
  have rKAI22 := (o22 _ _ _ (by decide)).trans rKAI21
  have rVAI22 := (o22 _ _ _ (by decide)).trans rVAI21
  have rKBO22 := (o22 _ _ _ (by decide)).trans rKBO21
  -- 23. q
  refine step_assign (v := tQ) (by
    simp only [evalOp, rQP22, rQDM22, Option.bind_eq_bind, Option.bind_some, Region.cast]
    congr 1; congr 1; funext ⟨i, d, ⟨⟩⟩
    simp only [tQDMask, tQPtrs, Tile.scalar, boundaryQBlock, Examples.padHeadD]
    by_cases hq : qStart * M + i.val < S_q
    · by_cases hd : d.val < D
      · simp only [hq, hd, and_self, decide_true, ↓reduceIte, ↓reduceDIte]
        rw [readMemValue_real_eq_some]
        simp only [BlockState.readMem, hmem22]
        exact congrArg some (hQ0 ⟨qStart * M + i.val, hq⟩ ⟨d.val, hd⟩)
      · simp [hq, hd]
    · simp [hq]) fun s23 hm23 rQ23 o23 => ?_
  have hmem23 : s23.mem = s₀.mem := hm23.trans hmem22
  have rQR23 := (o23 _ _ _ (by decide)).trans rQR22
  have rQM23 := (o23 _ _ _ (by decide)).trans rQM22
  have rOB23 := (o23 _ _ _ (by decide)).trans rOB22
  have rON23 := (o23 _ _ _ (by decide)).trans rON22
  have rQDM23 := (o23 _ _ _ (by decide)).trans rQDM22
  have rKVBM23 := (o23 _ _ _ (by decide)).trans rKVBM22
  have rKVAM23 := (o23 _ _ _ (by decide)).trans rKVAM22
  have rAM23 := (o23 _ _ _ (by decide)).trans rAM22
  have rBM23 := (o23 _ _ _ (by decide)).trans rBM22
  have rDP23 := (o23 _ _ _ (by decide)).trans rDP22
  have rDQP23 := (o23 _ _ _ (by decide)).trans rDQP22
  have rKBI23 := (o23 _ _ _ (by decide)).trans rKBI22
  have rVBI23 := (o23 _ _ _ (by decide)).trans rVBI22
  have rKAI23 := (o23 _ _ _ (by decide)).trans rKAI22
  have rVAI23 := (o23 _ _ _ (by decide)).trans rVAI22
  have rKBO23 := (o23 _ _ _ (by decide)).trans rKBO22
  have rVBO23 := (o23 _ _ _ (by decide)).trans rVBO22
  -- 24. dO
  refine step_assign (v := tdO) (by
    simp only [evalOp, rDP23, rQDM23, Option.bind_eq_bind, Option.bind_some, Region.cast]
    congr 1; congr 1; funext ⟨i, d, ⟨⟩⟩
    simp only [tQDMask, tQPtrs, Tile.scalar, boundaryDOBlock, Examples.padHeadD]
    by_cases hq : qStart * M + i.val < S_q
    · by_cases hd : d.val < D
      · simp only [hq, hd, and_self, decide_true, ↓reduceIte, ↓reduceDIte]
        rw [readMemValue_real_eq_some]
        simp only [BlockState.readMem, hmem23]
        exact congrArg some (hdO0 ⟨qStart * M + i.val, hq⟩ ⟨d.val, hd⟩)
      · simp [hq, hd]
    · simp [hq]) fun s24 hm24 rdO24 o24 => ?_
  have hmem24 : s24.mem = s₀.mem := hm24.trans hmem23
  have rQR24 := (o24 _ _ _ (by decide)).trans rQR23
  have rQM24 := (o24 _ _ _ (by decide)).trans rQM23
  have rOB24 := (o24 _ _ _ (by decide)).trans rOB23
  have rON24 := (o24 _ _ _ (by decide)).trans rON23
  have rQDM24 := (o24 _ _ _ (by decide)).trans rQDM23
  have rKVBM24 := (o24 _ _ _ (by decide)).trans rKVBM23
  have rKVAM24 := (o24 _ _ _ (by decide)).trans rKVAM23
  have rAM24 := (o24 _ _ _ (by decide)).trans rAM23
  have rBM24 := (o24 _ _ _ (by decide)).trans rBM23
  have rDQP24 := (o24 _ _ _ (by decide)).trans rDQP23
  have rKBI24 := (o24 _ _ _ (by decide)).trans rKBI23
  have rVBI24 := (o24 _ _ _ (by decide)).trans rVBI23
  have rKAI24 := (o24 _ _ _ (by decide)).trans rKAI23
  have rVAI24 := (o24 _ _ _ (by decide)).trans rVAI23
  have rKBO24 := (o24 _ _ _ (by decide)).trans rKBO23
  have rVBO24 := (o24 _ _ _ (by decide)).trans rVBO23
  have rQ24 := (o24 _ _ _ (by decide)).trans rQ23
  -- 25. lse
  refine step_assign (v := tLSE) (by
    simp only [evalOp, rQR24, rQM24, Option.bind_eq_bind, Option.bind_some, Region.cast]
    congr 1; congr 1; funext ⟨i, ⟨⟩⟩
    simp only [tQMask, tQRows, boundaryLSEBlock]
    by_cases hlt : qStart * M + i.val < S_q
    · simp only [hlt, decide_true, ↓reduceIte, ↓reduceDIte]
      rw [readMemValue_real_eq_some]
      simp only [BlockState.readMem, hmem24]
      exact congrArg some (hLSE0 ⟨qStart * M + i.val, hlt⟩)
    · simp [hlt, -Tile.scalar_eta, Tile.scalar]) fun s25 hm25 rLSE25 o25 => ?_
  have hmem25 : s25.mem = s₀.mem := hm25.trans hmem24
  have rQR25 := (o25 _ _ _ (by decide)).trans rQR24
  have rOB25 := (o25 _ _ _ (by decide)).trans rOB24
  have rON25 := (o25 _ _ _ (by decide)).trans rON24
  have rQDM25 := (o25 _ _ _ (by decide)).trans rQDM24
  have rKVBM25 := (o25 _ _ _ (by decide)).trans rKVBM24
  have rKVAM25 := (o25 _ _ _ (by decide)).trans rKVAM24
  have rAM25 := (o25 _ _ _ (by decide)).trans rAM24
  have rBM25 := (o25 _ _ _ (by decide)).trans rBM24
  have rDQP25 := (o25 _ _ _ (by decide)).trans rDQP24
  have rKBI25 := (o25 _ _ _ (by decide)).trans rKBI24
  have rVBI25 := (o25 _ _ _ (by decide)).trans rVBI24
  have rKAI25 := (o25 _ _ _ (by decide)).trans rKAI24
  have rVAI25 := (o25 _ _ _ (by decide)).trans rVAI24
  have rKBO25 := (o25 _ _ _ (by decide)).trans rKBO24
  have rVBO25 := (o25 _ _ _ (by decide)).trans rVBO24
  have rQ25 := (o25 _ _ _ (by decide)).trans rQ24
  have rdO25 := (o25 _ _ _ (by decide)).trans rdO24
  -- 26. k_block
  refine step_assign (v := tKBlk) (by
    simp only [evalOp, rKBI25, rKVBM25, Option.bind_eq_bind, Option.bind_some, Region.cast]
    congr 1; congr 1; funext ⟨j, d, ⟨⟩⟩
    simp only [tKVBlkMask, tKBlkIn, Tile.scalar, Examples.padHeadD]
    by_cases hd : d.val < D
    · simp only [hd, decide_true, ↓reduceIte, ↓reduceDIte]
      rw [readMemValue_real_eq_some]
      simp only [BlockState.readMem, hmem25]
      have hOff : (block.val * B + j.val) * D + d.val = (bIdx j).val * D + d.val := by
        simp [bIdx, StreamingAccumulator.blockIndex]
      rw [hOff]
      exact congrArg some (hK0 (bIdx j) ⟨d.val, hd⟩)
    · simp [hd]) fun s26 hm26 rKB26 o26 => ?_
  have hmem26 : s26.mem = s₀.mem := hm26.trans hmem25
  have rQR26 := (o26 _ _ _ (by decide)).trans rQR25
  have rOB26 := (o26 _ _ _ (by decide)).trans rOB25
  have rON26 := (o26 _ _ _ (by decide)).trans rON25
  have rQDM26 := (o26 _ _ _ (by decide)).trans rQDM25
  have rKVBM26 := (o26 _ _ _ (by decide)).trans rKVBM25
  have rKVAM26 := (o26 _ _ _ (by decide)).trans rKVAM25
  have rAM26 := (o26 _ _ _ (by decide)).trans rAM25
  have rBM26 := (o26 _ _ _ (by decide)).trans rBM25
  have rDQP26 := (o26 _ _ _ (by decide)).trans rDQP25
  have rVBI26 := (o26 _ _ _ (by decide)).trans rVBI25
  have rKAI26 := (o26 _ _ _ (by decide)).trans rKAI25
  have rVAI26 := (o26 _ _ _ (by decide)).trans rVAI25
  have rKBO26 := (o26 _ _ _ (by decide)).trans rKBO25
  have rVBO26 := (o26 _ _ _ (by decide)).trans rVBO25
  have rQ26 := (o26 _ _ _ (by decide)).trans rQ25
  have rdO26 := (o26 _ _ _ (by decide)).trans rdO25
  have rLSE26 := (o26 _ _ _ (by decide)).trans rLSE25
  -- 27. v_block
  refine step_assign (v := tVBlk) (by
    simp only [evalOp, rVBI26, rKVBM26, Option.bind_eq_bind, Option.bind_some, Region.cast]
    congr 1; congr 1; funext ⟨j, d, ⟨⟩⟩
    simp only [tKVBlkMask, tKBlkIn, Tile.scalar, Examples.padHeadD]
    by_cases hd : d.val < D
    · simp only [hd, decide_true, ↓reduceIte, ↓reduceDIte]
      rw [readMemValue_real_eq_some]
      simp only [BlockState.readMem, hmem26]
      have hOff : (block.val * B + j.val) * D + d.val = (bIdx j).val * D + d.val := by
        simp [bIdx, StreamingAccumulator.blockIndex]
      rw [hOff]
      exact congrArg some (hV0 (bIdx j) ⟨d.val, hd⟩)
    · simp [hd]) fun s27 hm27 rVB27 o27 => ?_
  have hmem27 : s27.mem = s₀.mem := hm27.trans hmem26
  have rQR27 := (o27 _ _ _ (by decide)).trans rQR26
  have rOB27 := (o27 _ _ _ (by decide)).trans rOB26
  have rON27 := (o27 _ _ _ (by decide)).trans rON26
  have rQDM27 := (o27 _ _ _ (by decide)).trans rQDM26
  have rKVAM27 := (o27 _ _ _ (by decide)).trans rKVAM26
  have rAM27 := (o27 _ _ _ (by decide)).trans rAM26
  have rBM27 := (o27 _ _ _ (by decide)).trans rBM26
  have rDQP27 := (o27 _ _ _ (by decide)).trans rDQP26
  have rKAI27 := (o27 _ _ _ (by decide)).trans rKAI26
  have rVAI27 := (o27 _ _ _ (by decide)).trans rVAI26
  have rKBO27 := (o27 _ _ _ (by decide)).trans rKBO26
  have rVBO27 := (o27 _ _ _ (by decide)).trans rVBO26
  have rQ27 := (o27 _ _ _ (by decide)).trans rQ26
  have rdO27 := (o27 _ _ _ (by decide)).trans rdO26
  have rLSE27 := (o27 _ _ _ (by decide)).trans rLSE26
  have rKB27 := (o27 _ _ _ (by decide)).trans rKB26
  -- 28. k_all
  refine step_assign (v := tKAll) (by
    simp only [evalOp, rKAI27, rKVAM27, Option.bind_eq_bind, Option.bind_some, Region.cast]
    congr 1; congr 1; funext ⟨j, d, ⟨⟩⟩
    simp only [tKVAllMask, tKAllIn, Tile.scalar, Examples.padHeadD]
    by_cases hd : d.val < D
    · simp only [hd, decide_true, ↓reduceIte, ↓reduceDIte]
      rw [readMemValue_real_eq_some]
      simp only [BlockState.readMem, hmem27]
      exact congrArg some (hK0 j ⟨d.val, hd⟩)
    · simp [hd]) fun s28 hm28 rKA28 o28 => ?_
  have hmem28 : s28.mem = s₀.mem := hm28.trans hmem27
  have rQR28 := (o28 _ _ _ (by decide)).trans rQR27
  have rOB28 := (o28 _ _ _ (by decide)).trans rOB27
  have rON28 := (o28 _ _ _ (by decide)).trans rON27
  have rQDM28 := (o28 _ _ _ (by decide)).trans rQDM27
  have rKVAM28 := (o28 _ _ _ (by decide)).trans rKVAM27
  have rAM28 := (o28 _ _ _ (by decide)).trans rAM27
  have rBM28 := (o28 _ _ _ (by decide)).trans rBM27
  have rDQP28 := (o28 _ _ _ (by decide)).trans rDQP27
  have rVAI28 := (o28 _ _ _ (by decide)).trans rVAI27
  have rKBO28 := (o28 _ _ _ (by decide)).trans rKBO27
  have rVBO28 := (o28 _ _ _ (by decide)).trans rVBO27
  have rQ28 := (o28 _ _ _ (by decide)).trans rQ27
  have rdO28 := (o28 _ _ _ (by decide)).trans rdO27
  have rLSE28 := (o28 _ _ _ (by decide)).trans rLSE27
  have rKB28 := (o28 _ _ _ (by decide)).trans rKB27
  have rVB28 := (o28 _ _ _ (by decide)).trans rVB27
  -- 29. v_all
  refine step_assign (v := tVAll) (by
    simp only [evalOp, rVAI28, rKVAM28, Option.bind_eq_bind, Option.bind_some, Region.cast]
    congr 1; congr 1; funext ⟨j, d, ⟨⟩⟩
    simp only [tKVAllMask, tKAllIn, Tile.scalar, Examples.padHeadD]
    by_cases hd : d.val < D
    · simp only [hd, decide_true, ↓reduceIte, ↓reduceDIte]
      rw [readMemValue_real_eq_some]
      simp only [BlockState.readMem, hmem28]
      exact congrArg some (hV0 j ⟨d.val, hd⟩)
    · simp [hd]) fun s29 hm29 rVA29 o29 => ?_
  have hmem29 : s29.mem = s₀.mem := hm29.trans hmem28
  have rQR29 := (o29 _ _ _ (by decide)).trans rQR28
  have rOB29 := (o29 _ _ _ (by decide)).trans rOB28
  have rON29 := (o29 _ _ _ (by decide)).trans rON28
  have rQDM29 := (o29 _ _ _ (by decide)).trans rQDM28
  have rAM29 := (o29 _ _ _ (by decide)).trans rAM28
  have rBM29 := (o29 _ _ _ (by decide)).trans rBM28
  have rDQP29 := (o29 _ _ _ (by decide)).trans rDQP28
  have rKBO29 := (o29 _ _ _ (by decide)).trans rKBO28
  have rVBO29 := (o29 _ _ _ (by decide)).trans rVBO28
  have rQ29 := (o29 _ _ _ (by decide)).trans rQ28
  have rdO29 := (o29 _ _ _ (by decide)).trans rdO28
  have rLSE29 := (o29 _ _ _ (by decide)).trans rLSE28
  have rKB29 := (o29 _ _ _ (by decide)).trans rKB28
  have rVB29 := (o29 _ _ _ (by decide)).trans rVB28
  have rKA29 := (o29 _ _ _ (by decide)).trans rKA28
  exact ⟨s29, stepStmts.nil, hmem29, rQR29, rOB29, rON29, rDQP29, rQDM29,
    rKBO29, rVBO29, rAM29, rBM29, rQ29, rdO29, rLSE29, rKB29, rVB29, rKA29, rVA29⟩

/-! ## Public symbolic input-level prefix lemmas (rows 149, 151, 153, 155) -/

private theorem boundary_suffix_eq (r : Regions) (S_q M D B N qStart : Nat) (scale : ℝ) :
    (((fa1BackwardAtomicDQBoundaryKernel r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV
      S_q M D B N qStart scale).toAlgKernel.body.drop 25).take 11) =
      computeSuffixStmts M D B N scale "all_mask" "block_mask" := by
  simp only [fa1BackwardAtomicDQBoundaryKernel, computeSuffixStmts, ComputeKernel.toAlgKernel_mk,
    ComputeStmt.listToAlgorithm?_nil, ComputeStmt.listToAlgorithm?_cons_assign_alg,
    ComputeStmt.listToAlgorithm?_cons_store_alg, ComputeStmt.listToAlgorithm?_cons_atomicAdd_alg,
    List.drop, List.take]

private theorem causalBoundary_take25_eq (r : Regions) (S_q M D B N qStart : Nat) (scale : ℝ) :
    (fa1BackwardAtomicDQCausalBoundaryKernel r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV
      S_q M D B N qStart scale).toAlgKernel.body.take 25 =
    (fa1BackwardAtomicDQBoundaryKernel r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV
      S_q M D B N qStart scale).toAlgKernel.body.take 25 := by
  simp only [fa1BackwardAtomicDQCausalBoundaryKernel, fa1BackwardAtomicDQBoundaryKernel,
    ComputeKernel.toAlgKernel_mk, ComputeStmt.listToAlgorithm?_nil,
    ComputeStmt.listToAlgorithm?_cons_assign_alg, ComputeStmt.listToAlgorithm?_cons_store_alg,
    ComputeStmt.listToAlgorithm?_cons_atomicAdd_alg, List.take]

private theorem causalBoundary_mid_eq (r : Regions) (S_q M D B N qStart : Nat) (scale : ℝ) :
    (((fa1BackwardAtomicDQCausalBoundaryKernel r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV
      S_q M D B N qStart scale).toAlgKernel.body.drop 25).take 4) =
      causalMidStmts M B N := by
  simp only [fa1BackwardAtomicDQCausalBoundaryKernel, causalMidStmts, ComputeKernel.toAlgKernel_mk,
    ComputeStmt.listToAlgorithm?_nil, ComputeStmt.listToAlgorithm?_cons_assign_alg,
    ComputeStmt.listToAlgorithm?_cons_store_alg, ComputeStmt.listToAlgorithm?_cons_atomicAdd_alg,
    List.drop, List.take]

private theorem causalBoundary_suffix_eq (r : Regions) (S_q M D B N qStart : Nat) (scale : ℝ) :
    (((fa1BackwardAtomicDQCausalBoundaryKernel r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV
      S_q M D B N qStart scale).toAlgKernel.body.drop 29).take 11) =
      computeSuffixStmts M D B N scale "active_all" "active_block" := by
  simp only [fa1BackwardAtomicDQCausalBoundaryKernel, computeSuffixStmts,
    ComputeKernel.toAlgKernel_mk, ComputeStmt.listToAlgorithm?_nil,
    ComputeStmt.listToAlgorithm?_cons_assign_alg, ComputeStmt.listToAlgorithm?_cons_store_alg,
    ComputeStmt.listToAlgorithm?_cons_atomicAdd_alg, List.drop, List.take]

private theorem boundaryD_suffix_eq (r : Regions) (S_q M D Bd B N qStart : Nat) (scale : ℝ) :
    (((fa1BackwardAtomicDQBoundaryDKernel r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV
      S_q M D Bd B N qStart scale).toAlgKernel.body.drop 29).take 11) =
      computeSuffixStmts M Bd B N scale "all_mask" "block_mask" := by
  simp only [fa1BackwardAtomicDQBoundaryDKernel, computeSuffixStmts, ComputeKernel.toAlgKernel_mk,
    ComputeStmt.listToAlgorithm?_nil, ComputeStmt.listToAlgorithm?_cons_assign_alg,
    ComputeStmt.listToAlgorithm?_cons_store_alg, ComputeStmt.listToAlgorithm?_cons_atomicAdd_alg,
    List.drop, List.take]

private theorem causalBoundaryD_take29_eq (r : Regions) (S_q M D Bd B N qStart : Nat) (scale : ℝ) :
    (fa1BackwardAtomicDQCausalBoundaryDKernel r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV
      S_q M D Bd B N qStart scale).toAlgKernel.body.take 29 =
    (fa1BackwardAtomicDQBoundaryDKernel r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV
      S_q M D Bd B N qStart scale).toAlgKernel.body.take 29 := by
  simp only [fa1BackwardAtomicDQCausalBoundaryDKernel, fa1BackwardAtomicDQBoundaryDKernel,
    ComputeKernel.toAlgKernel_mk, ComputeStmt.listToAlgorithm?_nil,
    ComputeStmt.listToAlgorithm?_cons_assign_alg, ComputeStmt.listToAlgorithm?_cons_store_alg,
    ComputeStmt.listToAlgorithm?_cons_atomicAdd_alg, List.take]

private theorem causalBoundaryD_mid_eq (r : Regions) (S_q M D Bd B N qStart : Nat) (scale : ℝ) :
    (((fa1BackwardAtomicDQCausalBoundaryDKernel r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV
      S_q M D Bd B N qStart scale).toAlgKernel.body.drop 29).take 4) =
      causalMidStmts M B N := by
  simp only [fa1BackwardAtomicDQCausalBoundaryDKernel, causalMidStmts, ComputeKernel.toAlgKernel_mk,
    ComputeStmt.listToAlgorithm?_nil, ComputeStmt.listToAlgorithm?_cons_assign_alg,
    ComputeStmt.listToAlgorithm?_cons_store_alg, ComputeStmt.listToAlgorithm?_cons_atomicAdd_alg,
    List.drop, List.take]

private theorem causalBoundaryD_suffix_eq (r : Regions) (S_q M D Bd B N qStart : Nat) (scale : ℝ) :
    (((fa1BackwardAtomicDQCausalBoundaryDKernel r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV
      S_q M D Bd B N qStart scale).toAlgKernel.body.drop 33).take 11) =
      computeSuffixStmts M Bd B N scale "active_all" "active_block" := by
  simp only [fa1BackwardAtomicDQCausalBoundaryDKernel, computeSuffixStmts,
    ComputeKernel.toAlgKernel_mk, ComputeStmt.listToAlgorithm?_nil,
    ComputeStmt.listToAlgorithm?_cons_assign_alg, ComputeStmt.listToAlgorithm?_cons_store_alg,
    ComputeStmt.listToAlgorithm?_cons_atomicAdd_alg, List.drop, List.take]

/-- Symbolic input-level prefix execution for `fa1BackwardAtomicDQBoundaryKernel`
(36 statements, row 149): executes the full masked prefix from physical inputs
for arbitrary dimensions with no `sPre` assumption. -/
theorem boundary_prefix_exec
    {S_q D M B N : Nat} (r : Regions) (qStart : Nat) (scale : ℝ)
    (Q : TileIndex [S_q, D] → ℝ) (K V : TileIndex [B * N, D] → ℝ)
    (dO : TileIndex [S_q, D] → ℝ) (LSE : Fin S_q → ℝ)
    (s₀ : BlockState) (block : Fin N)
    (hPid : s₀.pids 0 = block.val)
    (inputs : BoundaryInputs r Q K V dO LSE s₀) :
    ∃ pre, BoundaryPreAtomicSnapshot (M := M) r qStart scale Q K V dO LSE block s₀ pre := by
  obtain ⟨s25, h25, hmem25, _, _, _, rDQP, rQDM, rKBP, rVBP, rAM, rBM,
      rQ, rdO, rLSE, rKB, rVB, rKA, rVA⟩ :=
    boundary_load_prefix_exec (M := M) r qStart scale Q K V dO LSE s₀ block hPid inputs
  obtain ⟨pre, h11, hmem11, rDQP', rQDM', rKBP', rVBP', rdQP, rdKB, rdVB⟩ :=
    compute_suffix_exec "all_mask" "block_mask" "k_block_ptrs" "v_block_ptrs"
      (by decide) (by decide) (by decide) (by decide)
      (queryBoundaryVisible (S_q := S_q) (S_k := B * N) (M := M) qStart)
      (boundaryQBlock qStart Q) K V (boundaryDOBlock qStart dO) (boundaryLSEBlock qStart LSE)
      scale block s25 rDQP rQDM rKBP rVBP rAM rBM rQ rdO rLSE rKB rVB rKA rVA
  refine ⟨pre, ?_, hmem11.trans hmem25, rDQP', rQDM', rdQP, rKBP', rVBP', rdKB, rdVB⟩
  rw [show (36 : Nat) = 25 + 11 by rfl, list_take_split, stepStmts.append_some h25,
    boundary_suffix_eq]
  exact h11

/-- Symbolic input-level prefix execution for
`fa1BackwardAtomicDQCausalBoundaryKernel` (40 statements, row 151): executes the
full masked causal prefix from physical inputs for arbitrary dimensions with no
`sPre` assumption. -/
theorem causalBoundary_prefix_exec
    {S_q D M B N : Nat} (r : Regions) (qStart : Nat) (scale : ℝ)
    (Q : TileIndex [S_q, D] → ℝ) (K V : TileIndex [B * N, D] → ℝ)
    (dO : TileIndex [S_q, D] → ℝ) (LSE : Fin S_q → ℝ)
    (s₀ : BlockState) (block : Fin N)
    (hPid : s₀.pids 0 = block.val)
    (inputs : BoundaryInputs r Q K V dO LSE s₀) :
    ∃ pre, CausalBoundaryPreAtomicSnapshot (M := M) r qStart scale Q K V dO LSE block s₀ pre := by
  obtain ⟨s25, h25, hmem25, rQR, rOB, rON, rDQP, rQDM, rKBP, rVBP, rAM, rBM,
      rQ, rdO, rLSE, rKB, rVB, rKA, rVA⟩ :=
    boundary_load_prefix_exec (M := M) r qStart scale Q K V dO LSE s₀ block hPid inputs
  obtain ⟨s29, h4, hmem4, rDQP1, rQDM1, rKBP1, rVBP1, rAA, rAB,
      rQ1, rdO1, rLSE1, rKB1, rVB1, rKA1, rVA1⟩ :=
    causal_mid_exec (S_q := S_q) qStart block "k_block_ptrs" "v_block_ptrs"
      (by decide) (by decide) s25 rQR rOB rON rAM rBM rDQP rQDM rKBP rVBP
      rQ rdO rLSE rKB rVB rKA rVA
  obtain ⟨pre, h11, hmem11, rDQP', rQDM', rKBP', rVBP', rdQP, rdKB, rdVB⟩ :=
    compute_suffix_exec "active_all" "active_block" "k_block_ptrs" "v_block_ptrs"
      (by decide) (by decide) (by decide) (by decide)
      (queryBoundaryCausalVisible (S_q := S_q) (S_k := B * N) (M := M) qStart)
      (boundaryQBlock qStart Q) K V (boundaryDOBlock qStart dO) (boundaryLSEBlock qStart LSE)
      scale block s29 rDQP1 rQDM1 rKBP1 rVBP1 rAA rAB rQ1 rdO1 rLSE1 rKB1 rVB1 rKA1 rVA1
  have h25' : stepStmts ((fa1BackwardAtomicDQCausalBoundaryKernel r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV
      S_q M D B N qStart scale).toAlgKernel.body.take 25) s₀ = some s25 := by
    rw [causalBoundary_take25_eq]; exact h25
  have h29 : stepStmts ((fa1BackwardAtomicDQCausalBoundaryKernel r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV
      S_q M D B N qStart scale).toAlgKernel.body.take 29) s₀ = some s29 := by
    rw [show (29 : Nat) = 25 + 4 by rfl, list_take_split, stepStmts.append_some h25',
      causalBoundary_mid_eq]
    exact h4
  refine ⟨pre, ?_, hmem11.trans (hmem4.trans hmem25), rDQP', rQDM', rdQP, rKBP', rVBP', rdKB, rdVB⟩
  rw [show (40 : Nat) = 29 + 11 by rfl, list_take_split, stepStmts.append_some h29,
    causalBoundary_suffix_eq]
  exact h11

/-- Symbolic input-level prefix execution for
`fa1BackwardAtomicDQBoundaryDKernel` (40 statements, row 153): executes the full
query-boundary + D-tail masked prefix from physical inputs for arbitrary
dimensions `(S_q, M, D, Bd, B, N, qStart, scale)` with no `sPre` assumption. -/
theorem boundaryD_prefix_exec
    {S_q D Bd M B N : Nat} (r : Regions) (qStart : Nat) (scale : ℝ)
    (Q : TileIndex [S_q, D] → ℝ) (K V : TileIndex [B * N, D] → ℝ)
    (dO : TileIndex [S_q, D] → ℝ) (LSE : Fin S_q → ℝ)
    (s₀ : BlockState) (block : Fin N)
    (hPid : s₀.pids 0 = block.val)
    (inputs : BoundaryInputs r Q K V dO LSE s₀) :
    ∃ pre, BoundaryDPreAtomicSnapshot (Bd := Bd) (M := M) r qStart scale Q K V dO LSE block s₀ pre := by
  obtain ⟨s29, h29, hmem29, _, _, _, rDQP, rQDM, rKBO, rVBO, rAM, rBM,
      rQ, rdO, rLSE, rKB, rVB, rKA, rVA⟩ :=
    boundaryD_load_prefix_exec (Bd := Bd) (M := M) r qStart scale Q K V dO LSE s₀ block hPid inputs
  obtain ⟨pre, h11, hmem11, rDQP', rQDM', rKBO', rVBO', rdQP, rdKB, rdVB⟩ :=
    compute_suffix_exec "all_mask" "block_mask" "k_block_out" "v_block_out"
      (by decide) (by decide) (by decide) (by decide)
      (queryBoundaryVisible (S_q := S_q) (S_k := B * N) (M := M) qStart)
      (boundaryQBlock qStart (Examples.padHeadD (Bd := Bd) Q))
      (Examples.padHeadD (Bd := Bd) K) (Examples.padHeadD (Bd := Bd) V)
      (boundaryDOBlock qStart (Examples.padHeadD (Bd := Bd) dO))
      (boundaryLSEBlock qStart LSE)
      scale block s29 rDQP rQDM rKBO rVBO rAM rBM rQ rdO rLSE rKB rVB rKA rVA
  refine ⟨pre, ?_, hmem11.trans hmem29, rDQP', rQDM', rdQP, rKBO', rVBO', rdKB, rdVB⟩
  rw [show (40 : Nat) = 29 + 11 by rfl, list_take_split, stepStmts.append_some h29,
    boundaryD_suffix_eq]
  exact h11

/-- Symbolic input-level prefix execution for
`fa1BackwardAtomicDQCausalBoundaryDKernel` (44 statements, row 155): executes
the full causal + query-boundary + D-tail masked prefix from physical inputs for
arbitrary dimensions `(S_q, M, D, Bd, B, N, qStart, scale)` with no `sPre`
assumption. -/
theorem causalBoundaryD_prefix_exec
    {S_q D Bd M B N : Nat} (r : Regions) (qStart : Nat) (scale : ℝ)
    (Q : TileIndex [S_q, D] → ℝ) (K V : TileIndex [B * N, D] → ℝ)
    (dO : TileIndex [S_q, D] → ℝ) (LSE : Fin S_q → ℝ)
    (s₀ : BlockState) (block : Fin N)
    (hPid : s₀.pids 0 = block.val)
    (inputs : BoundaryInputs r Q K V dO LSE s₀) :
    ∃ pre, CausalBoundaryDPreAtomicSnapshot (Bd := Bd) (M := M) r qStart scale Q K V dO LSE block s₀ pre := by
  obtain ⟨s29, h29, hmem29, rQR, rOB, rON, rDQP, rQDM, rKBO, rVBO, rAM, rBM,
      rQ, rdO, rLSE, rKB, rVB, rKA, rVA⟩ :=
    boundaryD_load_prefix_exec (Bd := Bd) (M := M) r qStart scale Q K V dO LSE s₀ block hPid inputs
  obtain ⟨s33, h4, hmem4, rDQP1, rQDM1, rKBO1, rVBO1, rAA, rAB,
      rQ1, rdO1, rLSE1, rKB1, rVB1, rKA1, rVA1⟩ :=
    causal_mid_exec (S_q := S_q) qStart block "k_block_out" "v_block_out"
      (by decide) (by decide) s29 rQR rOB rON rAM rBM rDQP rQDM rKBO rVBO
      rQ rdO rLSE rKB rVB rKA rVA
  obtain ⟨pre, h11, hmem11, rDQP', rQDM', rKBO', rVBO', rdQP, rdKB, rdVB⟩ :=
    compute_suffix_exec "active_all" "active_block" "k_block_out" "v_block_out"
      (by decide) (by decide) (by decide) (by decide)
      (queryBoundaryCausalVisible (S_q := S_q) (S_k := B * N) (M := M) qStart)
      (boundaryQBlock qStart (Examples.padHeadD (Bd := Bd) Q))
      (Examples.padHeadD (Bd := Bd) K) (Examples.padHeadD (Bd := Bd) V)
      (boundaryDOBlock qStart (Examples.padHeadD (Bd := Bd) dO))
      (boundaryLSEBlock qStart LSE)
      scale block s33 rDQP1 rQDM1 rKBO1 rVBO1 rAA rAB rQ1 rdO1 rLSE1 rKB1 rVB1 rKA1 rVA1
  have h29' : stepStmts ((fa1BackwardAtomicDQCausalBoundaryDKernel r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV
      S_q M D Bd B N qStart scale).toAlgKernel.body.take 29) s₀ = some s29 := by
    rw [causalBoundaryD_take29_eq]; exact h29
  have h33 : stepStmts ((fa1BackwardAtomicDQCausalBoundaryDKernel r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV
      S_q M D Bd B N qStart scale).toAlgKernel.body.take 33) s₀ = some s33 := by
    rw [show (33 : Nat) = 29 + 4 by rfl, list_take_split, stepStmts.append_some h29',
      causalBoundaryD_mid_eq]
    exact h4
  refine ⟨pre, ?_, hmem11.trans (hmem4.trans hmem29), rDQP', rQDM', rdQP, rKBO', rVBO', rdKB, rdVB⟩
  rw [show (44 : Nat) = 33 + 11 by rfl, list_take_split, stepStmts.append_some h33,
    causalBoundaryD_suffix_eq]
  exact h11

/-! ## Shared input-preservation helper for the 3-statement tail -/

private theorem boundary_inputs_preserved_of_tail
    {S_q D M C B N : Nat} (r : Regions) (kPtrName vPtrName : RegName)
    (Q : TileIndex [S_q, D] → ℝ) (K V : TileIndex [B * N, D] → ℝ)
    (dO : TileIndex [S_q, D] → ℝ) (LSE : Fin S_q → ℝ)
    (s sPre final : BlockState) (blockIdx : Nat)
    (inputs : BoundaryInputs r Q K V dO LSE s) (apart : distinct r)
    (hPreMem : sPre.mem = s.mem)
    (hPtrsK : sPre.regs .nat [B, C] kPtrName =
      some (⟨Offset.rowMajor2D (rows := B) (cols := C) (blockIdx * B * C) C⟩ : Tile .nat [B, C]))
    (hPtrsV : sPre.regs .nat [B, C] vPtrName =
      some (⟨Offset.rowMajor2D (rows := B) (cols := C) (blockIdx * B * C) C⟩ : Tile .nat [B, C]))
    (hTail :
      stepStmts
        [ Stmt.atomicAdd NumericDType.real [M, C]
            (MemAccess.region r.dQ (Op.ref .nat [M, C] "dq_ptrs"))
            (Op.ref .real [M, C] "dQ_part")
            (MaskOpt.mask (Op.ref .bool [M, C] "qd_mask")),
          Stmt.store .real [B, C]
            (MemAccess.region r.dK (Op.ref .nat [B, C] kPtrName))
            (Op.ref .real [B, C] "dK_block") MaskOpt.none,
          Stmt.store .real [B, C]
            (MemAccess.region r.dV (Op.ref .nat [B, C] vPtrName))
            (Op.ref .real [B, C] "dV_block") MaskOpt.none ]
        sPre = some final) :
    BoundaryInputs r Q K V dO LSE final := by
  obtain ⟨s1, atomic, tail⟩ := TraceProofs.cons_inv hTail
  obtain ⟨s2, storeK, tail⟩ := TraceProofs.cons_inv tail
  obtain ⟨s3, storeV, done⟩ := TraceProofs.cons_inv tail
  simp at done; subst s3
  let P := writes r B C blockIdx
  have frameQ : BlockState.WriteWithin P sPre s1 :=
    stepStmt_atomicAdd_writeWithin atomic (fun _ _ _ _ _ _ => Or.inl rfl)
  have k₁ := (stepStmt_atomicAdd_regs .real atomic .nat [B, C] kPtrName).trans hPtrsK
  have v₁ := (stepStmt_atomicAdd_regs .real atomic .nat [B, C] vPtrName).trans hPtrsV
  have v₂ := TraceProofs.store_regs _ _ _ _ _ storeK
  have frameK : BlockState.WriteWithin P s1 s2 := by
    apply stepStmt_store_writeWithin storeK
    intro offsets off j
    simp only [evalOp] at off; rw [k₁] at off; cases off
    exact Or.inr ⟨Or.inl rfl, j, rfl⟩
  have frameV : BlockState.WriteWithin P s2 final := by
    apply stepStmt_store_writeWithin storeV
    intro offsets off j
    simp only [evalOp] at off; rw [v₂, v₁] at off; cases off
    exact Or.inr ⟨Or.inr rfl, j, rfl⟩
  have hFrame := BlockState.writeWithin_trans frameQ (BlockState.writeWithin_trans frameK frameV)
  have hOut : ∀ reg : RegionName, reg ∉ [r.dQ, r.dK, r.dV] → ∀ off : Nat,
      final.readMem reg off = s.readMem reg off := by
    intro reg hnot off
    have eq := hFrame reg off (by rintro (e | ⟨e | e, _⟩) <;> simp_all)
    unfold BlockState.readMem
    rw [← eq, hPreMem]
  simp [distinct] at apart
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro a; rw [hOut r.q (by simp_all)]; exact inputs.q a
  · intro a; rw [hOut r.k (by simp_all)]; exact inputs.k a
  · intro a; rw [hOut r.v (by simp_all)]; exact inputs.v a
  · intro a; rw [hOut r.dO (by simp_all)]; exact inputs.dO a
  · intro a; rw [hOut r.lse (by simp_all)]; exact inputs.lse a

/-! ## Input-level event-level backward theorems (rows 149, 151, 153, 155) -/

/-- Input-level event-level query-boundary backward correctness (row 149) for
`fa1BackwardAtomicDQBoundaryKernel`. Executes all 36 pre-store prefix statements
symbolically from physical inputs (no `sPre` assumption), proving completion,
all-schedule `dQ` accumulation, concrete owner `dK`/`dV` readback, byte-for-byte
peer preservation, and preservation of all five input regions. -/
theorem boundary_input_correct
    {S_q D M B N : Nat} (r : Regions) (qStart : Nat) (scale : ℝ) (s : BlockState)
    (Q : TileIndex [S_q, D] → ℝ) (K V : TileIndex [B * N, D] → ℝ)
    (dO : TileIndex [S_q, D] → ℝ) (LSE : Fin S_q → ℝ)
    (inputs : BoundaryInputs r Q K V dO LSE s)
    (apart : distinct r)
    (zero : ∀ a : TileIndex [M, D], s.readMem r.dQ (rowOff a) = 0) :
    let k := (fa1BackwardAtomicDQBoundaryKernel r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV
      S_q M D B N qStart scale).toAlgKernel
    let bw := attentionBackwardRealBoundary (M := M) qStart Q K V dO LSE scale
    (∀ i : GridIndex (tokenGrid N), Nonempty (Kernel.ProgramRun k (tokenGrid N) s i)) ∧
    ∀ runs : (i : GridIndex (tokenGrid N)) → Kernel.ProgramRun k (tokenGrid N) s i,
      (∀ sched : Trace, sched.Perm (allEvents runs) → ∀ a : TileIndex [M, D],
        s.readMem r.dQ (rowOff a) + sched.atomicAddRealSum (r.dQ, rowOff a) = bw.dQ a) ∧
      (∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, D]),
        let b := tokenOf i
        let addr := blockOff B D b.val a
        let row := StreamingAccumulator.blockIndex B N b.val b.isLt a.1
        (runs i).final.readMem r.dK addr = bw.dK (row, a.2.1, PUnit.unit) ∧
        (runs i).final.readMem r.dV addr = bw.dV (row, a.2.1, PUnit.unit) ∧
        ∀ j : GridIndex (tokenGrid N), j ≠ i →
          (runs j).final.mem r.dK addr = s.mem r.dK addr ∧
          (runs j).final.mem r.dV addr = s.mem r.dV addr) ∧
      (∀ i : GridIndex (tokenGrid N), BoundaryInputs r Q K V dO LSE (runs i).final) := by
  classical
  intro k bw
  have hSnapAll : ∀ b : Fin N,
      ∃ pre, BoundaryPreAtomicSnapshot (M := M) r qStart scale Q K V dO LSE b
        (s.withGridIndex ((gridEquiv N).symm b)) pre := by
    intro b
    have hPid : (s.withGridIndex ((gridEquiv N).symm b)).pids 0 = b.val := by
      have := withGridIndex_pids_zero s ((gridEquiv N).symm b)
      simpa using this
    exact boundary_prefix_exec r qStart scale Q K V dO LSE _ b hPid
      ⟨inputs.q, inputs.k, inputs.v, inputs.dO, inputs.lse⟩
  let sPre : Fin N → BlockState := fun b => Classical.choose (hSnapAll b)
  have hSnap : ∀ b : Fin N,
      BoundaryPreAtomicSnapshot (M := M) r qStart scale Q K V dO LSE b
        (s.withGridIndex ((gridEquiv N).symm b)) (sPre b) :=
    fun b => Classical.choose_spec (hSnapAll b)
  have hPre : ∀ i : GridIndex (tokenGrid N),
      stepStmts (k.body.take 36) (s.withGridIndex i) = some (sPre (tokenOf i)) := by
    intro i
    have hi : (gridEquiv N).symm (tokenOf i) = i := (gridEquiv N).symm_apply_apply i
    simpa [k, hi] using (hSnap (tokenOf i)).hStep
  have hDQK : r.dK ≠ r.dQ := by simp [distinct] at apart; grind
  have hDQV : r.dV ≠ r.dQ := by simp [distinct] at apart; grind
  have hdKdV : r.dK ≠ r.dV := by simp [distinct] at apart; grind
  have hCore := boundary_kernel_correct r qStart scale s Q K V dO LSE sPre hPre
    (fun b => (hSnap b).hPtrs) (fun b => (hSnap b).hMask) (fun b => (hSnap b).hVal)
    (fun b => (hSnap b).hPtrsK) (fun b => (hSnap b).hPtrsV)
    (fun b => (hSnap b).hValK) (fun b => (hSnap b).hValV)
    hDQK hDQV hdKdV zero
  refine ⟨hCore.1, fun runs => ⟨(hCore.2 runs).1, (hCore.2 runs).2, fun i => ?_⟩⟩
  have hExec := (runs i).h_exec
  change stepStmts k.body (s.withGridIndex i) = some (runs i).final at hExec
  rw [← List.take_append_drop 36 k.body, stepStmts.append_some (hPre i),
    fa1BackwardAtomicDQBoundaryKernel_drop36] at hExec
  exact boundary_inputs_preserved_of_tail r "k_block_ptrs" "v_block_ptrs"
    Q K V dO LSE s (sPre (tokenOf i)) (runs i).final (tokenOf i).val
    inputs apart (hSnap (tokenOf i)).hMem (hSnap (tokenOf i)).hPtrsK (hSnap (tokenOf i)).hPtrsV hExec

/-- Input-level event-level causal query-boundary backward correctness (row 151)
for `fa1BackwardAtomicDQCausalBoundaryKernel`. Executes all 40 pre-store prefix
statements symbolically from physical inputs (no `sPre` assumption). -/
theorem causalBoundary_input_correct
    {S_q D M B N : Nat} (r : Regions) (qStart : Nat) (scale : ℝ) (s : BlockState)
    (Q : TileIndex [S_q, D] → ℝ) (K V : TileIndex [B * N, D] → ℝ)
    (dO : TileIndex [S_q, D] → ℝ) (LSE : Fin S_q → ℝ)
    (inputs : BoundaryInputs r Q K V dO LSE s)
    (apart : distinct r)
    (zero : ∀ a : TileIndex [M, D], s.readMem r.dQ (rowOff a) = 0) :
    let k := (fa1BackwardAtomicDQCausalBoundaryKernel r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV
      S_q M D B N qStart scale).toAlgKernel
    let bw := attentionBackwardRealCausalBoundary (M := M) qStart Q K V dO LSE scale
    (∀ i : GridIndex (tokenGrid N), Nonempty (Kernel.ProgramRun k (tokenGrid N) s i)) ∧
    ∀ runs : (i : GridIndex (tokenGrid N)) → Kernel.ProgramRun k (tokenGrid N) s i,
      (∀ sched : Trace, sched.Perm (allEvents runs) → ∀ a : TileIndex [M, D],
        s.readMem r.dQ (rowOff a) + sched.atomicAddRealSum (r.dQ, rowOff a) = bw.dQ a) ∧
      (∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, D]),
        let b := tokenOf i
        let addr := blockOff B D b.val a
        let row := StreamingAccumulator.blockIndex B N b.val b.isLt a.1
        (runs i).final.readMem r.dK addr = bw.dK (row, a.2.1, PUnit.unit) ∧
        (runs i).final.readMem r.dV addr = bw.dV (row, a.2.1, PUnit.unit) ∧
        ∀ j : GridIndex (tokenGrid N), j ≠ i →
          (runs j).final.mem r.dK addr = s.mem r.dK addr ∧
          (runs j).final.mem r.dV addr = s.mem r.dV addr) ∧
      (∀ i : GridIndex (tokenGrid N), BoundaryInputs r Q K V dO LSE (runs i).final) := by
  classical
  intro k bw
  have hSnapAll : ∀ b : Fin N,
      ∃ pre, CausalBoundaryPreAtomicSnapshot (M := M) r qStart scale Q K V dO LSE b
        (s.withGridIndex ((gridEquiv N).symm b)) pre := by
    intro b
    have hPid : (s.withGridIndex ((gridEquiv N).symm b)).pids 0 = b.val := by
      have := withGridIndex_pids_zero s ((gridEquiv N).symm b)
      simpa using this
    exact causalBoundary_prefix_exec r qStart scale Q K V dO LSE _ b hPid
      ⟨inputs.q, inputs.k, inputs.v, inputs.dO, inputs.lse⟩
  let sPre : Fin N → BlockState := fun b => Classical.choose (hSnapAll b)
  have hSnap : ∀ b : Fin N,
      CausalBoundaryPreAtomicSnapshot (M := M) r qStart scale Q K V dO LSE b
        (s.withGridIndex ((gridEquiv N).symm b)) (sPre b) :=
    fun b => Classical.choose_spec (hSnapAll b)
  have hPre : ∀ i : GridIndex (tokenGrid N),
      stepStmts (k.body.take 40) (s.withGridIndex i) = some (sPre (tokenOf i)) := by
    intro i
    have hi : (gridEquiv N).symm (tokenOf i) = i := (gridEquiv N).symm_apply_apply i
    simpa [k, hi] using (hSnap (tokenOf i)).hStep
  have hDQK : r.dK ≠ r.dQ := by simp [distinct] at apart; grind
  have hDQV : r.dV ≠ r.dQ := by simp [distinct] at apart; grind
  have hdKdV : r.dK ≠ r.dV := by simp [distinct] at apart; grind
  have hCore := causalBoundary_kernel_correct r qStart scale s Q K V dO LSE sPre hPre
    (fun b => (hSnap b).hPtrs) (fun b => (hSnap b).hMask) (fun b => (hSnap b).hVal)
    (fun b => (hSnap b).hPtrsK) (fun b => (hSnap b).hPtrsV)
    (fun b => (hSnap b).hValK) (fun b => (hSnap b).hValV)
    hDQK hDQV hdKdV zero
  refine ⟨hCore.1, fun runs => ⟨(hCore.2 runs).1, (hCore.2 runs).2, fun i => ?_⟩⟩
  have hExec := (runs i).h_exec
  change stepStmts k.body (s.withGridIndex i) = some (runs i).final at hExec
  rw [← List.take_append_drop 40 k.body, stepStmts.append_some (hPre i),
    fa1BackwardAtomicDQCausalBoundaryKernel_drop40] at hExec
  exact boundary_inputs_preserved_of_tail r "k_block_ptrs" "v_block_ptrs"
    Q K V dO LSE s (sPre (tokenOf i)) (runs i).final (tokenOf i).val
    inputs apart (hSnap (tokenOf i)).hMem (hSnap (tokenOf i)).hPtrsK (hSnap (tokenOf i)).hPtrsV hExec

/-- Input-level event-level query-boundary D-tail backward correctness (row 153)
for `fa1BackwardAtomicDQBoundaryDKernel`. Executes all 40 pre-store prefix
statements symbolically from physical inputs (no `sPre` assumption). -/
theorem boundaryD_input_correct
    {S_q D Bd M B N : Nat} (r : Regions) (qStart : Nat) (scale : ℝ) (s : BlockState)
    (Q : TileIndex [S_q, D] → ℝ) (K V : TileIndex [B * N, D] → ℝ)
    (dO : TileIndex [S_q, D] → ℝ) (LSE : Fin S_q → ℝ)
    (inputs : BoundaryInputs r Q K V dO LSE s)
    (apart : distinct r)
    (zero : ∀ a : TileIndex [M, Bd], s.readMem r.dQ (rowOff a) = 0) :
    let k := (fa1BackwardAtomicDQBoundaryDKernel r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV
      S_q M D Bd B N qStart scale).toAlgKernel
    let bw := attentionBackwardRealBoundaryD (M := M) (Bd := Bd) qStart Q K V dO LSE scale
    (∀ i : GridIndex (tokenGrid N), Nonempty (Kernel.ProgramRun k (tokenGrid N) s i)) ∧
    ∀ runs : (i : GridIndex (tokenGrid N)) → Kernel.ProgramRun k (tokenGrid N) s i,
      (∀ sched : Trace, sched.Perm (allEvents runs) → ∀ a : TileIndex [M, Bd],
        s.readMem r.dQ (rowOff a) + sched.atomicAddRealSum (r.dQ, rowOff a) = bw.dQ a) ∧
      (∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, Bd]),
        let b := tokenOf i
        let addr := blockOff B Bd b.val a
        let row := StreamingAccumulator.blockIndex B N b.val b.isLt a.1
        (runs i).final.readMem r.dK addr = bw.dK (row, a.2.1, PUnit.unit) ∧
        (runs i).final.readMem r.dV addr = bw.dV (row, a.2.1, PUnit.unit) ∧
        ∀ j : GridIndex (tokenGrid N), j ≠ i →
          (runs j).final.mem r.dK addr = s.mem r.dK addr ∧
          (runs j).final.mem r.dV addr = s.mem r.dV addr) ∧
      (∀ i : GridIndex (tokenGrid N), BoundaryInputs r Q K V dO LSE (runs i).final) := by
  classical
  intro k bw
  have hSnapAll : ∀ b : Fin N,
      ∃ pre, BoundaryDPreAtomicSnapshot (Bd := Bd) (M := M) r qStart scale Q K V dO LSE b
        (s.withGridIndex ((gridEquiv N).symm b)) pre := by
    intro b
    have hPid : (s.withGridIndex ((gridEquiv N).symm b)).pids 0 = b.val := by
      have := withGridIndex_pids_zero s ((gridEquiv N).symm b)
      simpa using this
    exact boundaryD_prefix_exec (Bd := Bd) r qStart scale Q K V dO LSE _ b hPid
      ⟨inputs.q, inputs.k, inputs.v, inputs.dO, inputs.lse⟩
  let sPre : Fin N → BlockState := fun b => Classical.choose (hSnapAll b)
  have hSnap : ∀ b : Fin N,
      BoundaryDPreAtomicSnapshot (Bd := Bd) (M := M) r qStart scale Q K V dO LSE b
        (s.withGridIndex ((gridEquiv N).symm b)) (sPre b) :=
    fun b => Classical.choose_spec (hSnapAll b)
  have hPre : ∀ i : GridIndex (tokenGrid N),
      stepStmts (k.body.take 40) (s.withGridIndex i) = some (sPre (tokenOf i)) := by
    intro i
    have hi : (gridEquiv N).symm (tokenOf i) = i := (gridEquiv N).symm_apply_apply i
    simpa [k, hi] using (hSnap (tokenOf i)).hStep
  have hDQK : r.dK ≠ r.dQ := by simp [distinct] at apart; grind
  have hDQV : r.dV ≠ r.dQ := by simp [distinct] at apart; grind
  have hdKdV : r.dK ≠ r.dV := by simp [distinct] at apart; grind
  have hCore := boundaryD_kernel_correct (Bd := Bd) r qStart scale s Q K V dO LSE sPre hPre
    (fun b => (hSnap b).hPtrs) (fun b => (hSnap b).hMask) (fun b => (hSnap b).hVal)
    (fun b => (hSnap b).hPtrsK) (fun b => (hSnap b).hPtrsV)
    (fun b => (hSnap b).hValK) (fun b => (hSnap b).hValV)
    hDQK hDQV hdKdV zero
  refine ⟨hCore.1, fun runs => ⟨(hCore.2 runs).1, (hCore.2 runs).2, fun i => ?_⟩⟩
  have hExec := (runs i).h_exec
  change stepStmts k.body (s.withGridIndex i) = some (runs i).final at hExec
  rw [← List.take_append_drop 40 k.body, stepStmts.append_some (hPre i),
    fa1BackwardAtomicDQBoundaryDKernel_drop40] at hExec
  exact boundary_inputs_preserved_of_tail r "k_block_out" "v_block_out"
    Q K V dO LSE s (sPre (tokenOf i)) (runs i).final (tokenOf i).val
    inputs apart (hSnap (tokenOf i)).hMem (hSnap (tokenOf i)).hPtrsK (hSnap (tokenOf i)).hPtrsV hExec

/-- Input-level event-level causal query-boundary D-tail backward correctness
(row 155) for `fa1BackwardAtomicDQCausalBoundaryDKernel`. Executes all 44
pre-store prefix statements symbolically from physical inputs (no `sPre`
assumption). -/
theorem causalBoundaryD_input_correct
    {S_q D Bd M B N : Nat} (r : Regions) (qStart : Nat) (scale : ℝ) (s : BlockState)
    (Q : TileIndex [S_q, D] → ℝ) (K V : TileIndex [B * N, D] → ℝ)
    (dO : TileIndex [S_q, D] → ℝ) (LSE : Fin S_q → ℝ)
    (inputs : BoundaryInputs r Q K V dO LSE s)
    (apart : distinct r)
    (zero : ∀ a : TileIndex [M, Bd], s.readMem r.dQ (rowOff a) = 0) :
    let k := (fa1BackwardAtomicDQCausalBoundaryDKernel r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV
      S_q M D Bd B N qStart scale).toAlgKernel
    let bw := attentionBackwardRealCausalBoundaryD (M := M) (Bd := Bd) qStart Q K V dO LSE scale
    (∀ i : GridIndex (tokenGrid N), Nonempty (Kernel.ProgramRun k (tokenGrid N) s i)) ∧
    ∀ runs : (i : GridIndex (tokenGrid N)) → Kernel.ProgramRun k (tokenGrid N) s i,
      (∀ sched : Trace, sched.Perm (allEvents runs) → ∀ a : TileIndex [M, Bd],
        s.readMem r.dQ (rowOff a) + sched.atomicAddRealSum (r.dQ, rowOff a) = bw.dQ a) ∧
      (∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, Bd]),
        let b := tokenOf i
        let addr := blockOff B Bd b.val a
        let row := StreamingAccumulator.blockIndex B N b.val b.isLt a.1
        (runs i).final.readMem r.dK addr = bw.dK (row, a.2.1, PUnit.unit) ∧
        (runs i).final.readMem r.dV addr = bw.dV (row, a.2.1, PUnit.unit) ∧
        ∀ j : GridIndex (tokenGrid N), j ≠ i →
          (runs j).final.mem r.dK addr = s.mem r.dK addr ∧
          (runs j).final.mem r.dV addr = s.mem r.dV addr) ∧
      (∀ i : GridIndex (tokenGrid N), BoundaryInputs r Q K V dO LSE (runs i).final) := by
  classical
  intro k bw
  have hSnapAll : ∀ b : Fin N,
      ∃ pre, CausalBoundaryDPreAtomicSnapshot (Bd := Bd) (M := M) r qStart scale Q K V dO LSE b
        (s.withGridIndex ((gridEquiv N).symm b)) pre := by
    intro b
    have hPid : (s.withGridIndex ((gridEquiv N).symm b)).pids 0 = b.val := by
      have := withGridIndex_pids_zero s ((gridEquiv N).symm b)
      simpa using this
    exact causalBoundaryD_prefix_exec (Bd := Bd) r qStart scale Q K V dO LSE _ b hPid
      ⟨inputs.q, inputs.k, inputs.v, inputs.dO, inputs.lse⟩
  let sPre : Fin N → BlockState := fun b => Classical.choose (hSnapAll b)
  have hSnap : ∀ b : Fin N,
      CausalBoundaryDPreAtomicSnapshot (Bd := Bd) (M := M) r qStart scale Q K V dO LSE b
        (s.withGridIndex ((gridEquiv N).symm b)) (sPre b) :=
    fun b => Classical.choose_spec (hSnapAll b)
  have hPre : ∀ i : GridIndex (tokenGrid N),
      stepStmts (k.body.take 44) (s.withGridIndex i) = some (sPre (tokenOf i)) := by
    intro i
    have hi : (gridEquiv N).symm (tokenOf i) = i := (gridEquiv N).symm_apply_apply i
    simpa [k, hi] using (hSnap (tokenOf i)).hStep
  have hDQK : r.dK ≠ r.dQ := by simp [distinct] at apart; grind
  have hDQV : r.dV ≠ r.dQ := by simp [distinct] at apart; grind
  have hdKdV : r.dK ≠ r.dV := by simp [distinct] at apart; grind
  have hCore := causalBoundaryD_kernel_correct (Bd := Bd) r qStart scale s Q K V dO LSE sPre hPre
    (fun b => (hSnap b).hPtrs) (fun b => (hSnap b).hMask) (fun b => (hSnap b).hVal)
    (fun b => (hSnap b).hPtrsK) (fun b => (hSnap b).hPtrsV)
    (fun b => (hSnap b).hValK) (fun b => (hSnap b).hValV)
    hDQK hDQV hdKdV zero
  refine ⟨hCore.1, fun runs => ⟨(hCore.2 runs).1, (hCore.2 runs).2, fun i => ?_⟩⟩
  have hExec := (runs i).h_exec
  change stepStmts k.body (s.withGridIndex i) = some (runs i).final at hExec
  rw [← List.take_append_drop 44 k.body, stepStmts.append_some (hPre i),
    fa1BackwardAtomicDQCausalBoundaryDKernel_drop44] at hExec
  exact boundary_inputs_preserved_of_tail r "k_block_out" "v_block_out"
    Q K V dO LSE s (sPre (tokenOf i)) (runs i).final (tokenOf i).val
    inputs apart (hSnap (tokenOf i)).hMem (hSnap (tokenOf i)).hPtrsK (hSnap (tokenOf i)).hPtrsV hExec

/-! ## Concrete non-vacuous nonzero instances & negative controls -/

private def sampleRegions : Regions := ⟨"Q", "K", "V", "dO", "LSE", "dQ", "dK", "dV"⟩

private theorem sampleRegions_distinct : distinct sampleRegions := by
  unfold distinct sampleRegions; decide

private def bQ : TileIndex [1, 1] → ℝ := fun _ => 1
private def bKV : TileIndex [1 * 2, 1] → ℝ := fun a => if a.1.val = 0 then 0 else 1
private noncomputable def bLSE : Fin 1 → ℝ := fun _ => Real.log (1 + Real.exp 1)
private def bRow0 : TileIndex [2, 1] := (⟨0, by decide⟩, ⟨0, by decide⟩, PUnit.unit)
private def bRow1 : TileIndex [2, 1] := (⟨1, by decide⟩, ⟨0, by decide⟩, PUnit.unit)

private noncomputable def bInit : BlockState where
  mem r o :=
    if r = "Q" ∨ r = "dO" then MemCell.real 1
    else if r = "K" ∨ r = "V" then MemCell.real (if o = 0 then 0 else 1)
    else if r = "LSE" then MemCell.real (Real.log (1 + Real.exp 1))
    else MemCell.real 0
  regs _ _ _ := none
  pids _ := 0
  numPids _ := 1
  undef _ _ := 0

private theorem bInit_inputs : BoundaryInputs sampleRegions bQ bKV bKV bQ bLSE bInit := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · rintro ⟨i, d, u⟩; fin_cases i; fin_cases d; rfl
  · rintro ⟨j, d, u⟩; fin_cases j <;> fin_cases d <;> rfl
  · rintro ⟨j, d, u⟩; fin_cases j <;> fin_cases d <;> rfl
  · rintro ⟨i, d, u⟩; fin_cases i; fin_cases d; rfl
  · rintro ⟨i, u⟩; fin_cases i; rfl

private def onesQ : TileIndex [1, 1] → ℝ := fun _ => 1
private def onesKV : TileIndex [1 * 2, 1] → ℝ := fun _ => 1
private def zeroLSE : Fin 1 → ℝ := fun _ => 0

private def onesInit : BlockState where
  mem r _ :=
    if r = "Q" ∨ r = "K" ∨ r = "V" ∨ r = "dO" then MemCell.real 1
    else MemCell.real 0
  regs _ _ _ := none
  pids _ := 0
  numPids _ := 1
  undef _ _ := 0

private theorem onesInit_inputs : BoundaryInputs sampleRegions onesQ onesKV onesKV onesQ zeroLSE onesInit := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · rintro ⟨i, d, u⟩; fin_cases i; fin_cases d; rfl
  · rintro ⟨j, d, u⟩; fin_cases j <;> fin_cases d <;> rfl
  · rintro ⟨j, d, u⟩; fin_cases j <;> fin_cases d <;> rfl
  · rintro ⟨i, d, u⟩; fin_cases i; fin_cases d; rfl
  · rintro ⟨i, u⟩; fin_cases i; rfl

private def bdCell00 : TileIndex [2, 2] := (⟨0, by decide⟩, ⟨0, by decide⟩, PUnit.unit)
private def bdCell01 : TileIndex [2, 2] := (⟨0, by decide⟩, ⟨1, by decide⟩, PUnit.unit)
private def bdCell10 : TileIndex [2, 2] := (⟨1, by decide⟩, ⟨0, by decide⟩, PUnit.unit)
private def bdCell11 : TileIndex [2, 2] := (⟨1, by decide⟩, ⟨1, by decide⟩, PUnit.unit)
private def blkCell00 : TileIndex [1, 2] := (⟨0, by decide⟩, ⟨0, by decide⟩, PUnit.unit)
private def blkCell01 : TileIndex [1, 2] := (⟨0, by decide⟩, ⟨1, by decide⟩, PUnit.unit)
private def blkCell1D : TileIndex [1, 1] := (⟨0, by decide⟩, ⟨0, by decide⟩, PUnit.unit)

/-- Non-vacuous input-level nonzero instance for row 149 (`S_q = 1, M = 2, D = 1,
Bk = 1, N = 2, qStart = 0`) derived directly from `boundary_input_correct`:
active row 0 accumulates `exp 1 / (1 + exp 1)^2 > 0`, out-of-bounds row 1 is `0`,
owner 0 reads back concrete nonzero `dV[0] = 1 / (1 + exp 1)` and `dK[0]`, peer 1
preserves both cells byte-for-byte, and both programs preserve all inputs. -/
theorem boundary_input_nonzero_instance :
    let k := (fa1BackwardAtomicDQBoundaryKernel "Q" "K" "V" "dO" "LSE" "dQ" "dK" "dV"
      1 2 1 1 2 0 1).toAlgKernel
    ∃ runs : (i : GridIndex (tokenGrid 2)) → Kernel.ProgramRun k (tokenGrid 2) bInit i,
      0 < (allEvents runs).atomicAddRealSum ("dQ", rowOff bRow0) ∧
      (∀ tr : Trace, tr.Perm (allEvents runs) →
        tr.atomicAddRealSum ("dQ", rowOff bRow0) = Real.exp 1 / (1 + Real.exp 1) ^ 2 ∧
        tr.atomicAddRealSum ("dQ", rowOff bRow1) = 0) ∧
      let owner0 := (runs ((gridEquiv 2).symm 0)).final
      let peer1 := (runs ((gridEquiv 2).symm 1)).final
      owner0.readMem "dK" 0 = -(Real.exp 1 / (1 + Real.exp 1) ^ 2) ∧
      owner0.readMem "dV" 0 = 1 / (1 + Real.exp 1) ∧
      peer1.mem "dK" 0 = bInit.mem "dK" 0 ∧
      peer1.mem "dV" 0 = bInit.mem "dV" 0 ∧
      ∀ i, BoundaryInputs sampleRegions bQ bKV bKV bQ bLSE (runs i).final := by
  classical
  have hMain := boundary_input_correct (M := 2) sampleRegions 0 1 bInit bQ bKV bKV bQ bLSE
    bInit_inputs sampleRegions_distinct (fun _ => rfl)
  let runs := fun i => Classical.choice (hMain.1 i)
  have hpos : (0 : ℝ) < 1 + Real.exp 1 := by positivity
  have hexp_sub1 : Real.exp (1 - Real.log (1 + Real.exp 1)) = Real.exp 1 / (1 + Real.exp 1) := by
    rw [Real.exp_sub, Real.exp_log hpos]
  have hRow0Eq : (attentionBackwardRealBoundary (M := 2) 0 bQ bKV bKV bQ bLSE 1).dQ bRow0 =
      Real.exp 1 / (1 + Real.exp 1) ^ 2 := by
    simp [attentionBackwardRealBoundary, attentionBackwardRealMasked, dSMasked,
      rowCorrectionMasked, probabilityMasked, probability, dP, StreamingAccumulator.scaledScore,
      queryBoundaryVisible, boundaryQBlock, boundaryDOBlock, boundaryLSEBlock,
      bQ, bKV, bLSE, bRow0, Fin.sum_univ_two, hexp_sub1]
    field_simp; ring
  have hRow1Eq : (attentionBackwardRealBoundary (M := 2) 0 bQ bKV bKV bQ bLSE 1).dQ bRow1 = 0 := by
    simp [attentionBackwardRealBoundary, attentionBackwardRealMasked, dSMasked,
      probabilityMasked, queryBoundaryVisible, bRow1]
  have hDK0Eq : (attentionBackwardRealBoundary (M := 2) 0 bQ bKV bKV bQ bLSE 1).dK (0, 0, PUnit.unit) =
      -(Real.exp 1 / (1 + Real.exp 1) ^ 2) := by
    simp [attentionBackwardRealBoundary, attentionBackwardRealMasked, dSMasked,
      rowCorrectionMasked, probabilityMasked, probability, dP, StreamingAccumulator.scaledScore,
      queryBoundaryVisible, boundaryQBlock, boundaryDOBlock, boundaryLSEBlock,
      bQ, bKV, bLSE, Fin.sum_univ_two, Real.exp_neg, Real.exp_log hpos, hexp_sub1]
    field_simp
  have hDV0Eq : (attentionBackwardRealBoundary (M := 2) 0 bQ bKV bKV bQ bLSE 1).dV (0, 0, PUnit.unit) =
      1 / (1 + Real.exp 1) := by
    simp [attentionBackwardRealBoundary, attentionBackwardRealMasked,
      probabilityMasked, probability, StreamingAccumulator.scaledScore,
      queryBoundaryVisible, boundaryQBlock, boundaryDOBlock, boundaryLSEBlock,
      bQ, bKV, bLSE, Fin.sum_univ_two, Real.exp_neg, Real.exp_log hpos]
  have howner := (hMain.2 runs).2.1 ((gridEquiv 2).symm 0) blkCell1D
  have hdiff : (gridEquiv 2).symm 1 ≠ (gridEquiv 2).symm 0 :=
    (gridEquiv 2).symm.injective.ne (by decide)
  have hpeer := howner.2.2 ((gridEquiv 2).symm 1) hdiff
  refine ⟨runs, ?_, fun tr hperm => ?_, ?_, ?_, hpeer.1, hpeer.2, (hMain.2 runs).2.2⟩
  · have h0 := (hMain.2 runs).1 (allEvents runs) (List.Perm.refl _) bRow0
    have hz : bInit.readMem "dQ" (rowOff bRow0) = 0 := rfl
    dsimp only [sampleRegions] at h0
    rw [hz, zero_add, hRow0Eq] at h0
    rw [h0]; positivity
  · have h0 := (hMain.2 runs).1 tr hperm bRow0
    have h1 := (hMain.2 runs).1 tr hperm bRow1
    have hz0 : bInit.readMem "dQ" (rowOff bRow0) = 0 := rfl
    have hz1 : bInit.readMem "dQ" (rowOff bRow1) = 0 := rfl
    dsimp only [sampleRegions] at h0 h1
    rw [hz0, zero_add, hRow0Eq] at h0
    rw [hz1, zero_add, hRow1Eq] at h1
    exact ⟨h0, h1⟩
  · simpa [sampleRegions, blockOff, Offset.rowMajor2D, Offset.strided, blkCell1D,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using howner.1.trans hDK0Eq
  · simpa [sampleRegions, blockOff, Offset.rowMajor2D, Offset.strided, blkCell1D,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using howner.2.1.trans hDV0Eq

/-- Non-vacuous input-level nonzero instance for row 151 (`S_q = 1, M = 2, D = 1,
Bk = 1, N = 2, qStart = 0`) derived directly from `causalBoundary_input_correct`:
active row 0 accumulates `exp 1 * (1 - exp 1) ≠ 0`, out-of-bounds row 1 is `0`,
owner 0 reads back concrete nonzero `dK[0]` and `dV[0] = exp 1`, peer 1 preserves
both cells byte-for-byte, and both programs preserve all inputs. -/
theorem causalBoundary_input_nonzero_instance :
    let k := (fa1BackwardAtomicDQCausalBoundaryKernel "Q" "K" "V" "dO" "LSE" "dQ" "dK" "dV"
      1 2 1 1 2 0 1).toAlgKernel
    ∃ runs : (i : GridIndex (tokenGrid 2)) → Kernel.ProgramRun k (tokenGrid 2) onesInit i,
      (allEvents runs).atomicAddRealSum ("dQ", rowOff bRow0) ≠ 0 ∧
      (∀ tr : Trace, tr.Perm (allEvents runs) →
        tr.atomicAddRealSum ("dQ", rowOff bRow0) = Real.exp 1 * (1 - Real.exp 1) ∧
        tr.atomicAddRealSum ("dQ", rowOff bRow1) = 0) ∧
      let owner0 := (runs ((gridEquiv 2).symm 0)).final
      let peer1 := (runs ((gridEquiv 2).symm 1)).final
      owner0.readMem "dK" 0 = Real.exp 1 * (1 - Real.exp 1) ∧
      owner0.readMem "dV" 0 = Real.exp 1 ∧
      peer1.mem "dK" 0 = onesInit.mem "dK" 0 ∧
      peer1.mem "dV" 0 = onesInit.mem "dV" 0 ∧
      ∀ i, BoundaryInputs sampleRegions onesQ onesKV onesKV onesQ zeroLSE (runs i).final := by
  classical
  have hMain := causalBoundary_input_correct (M := 2) sampleRegions 0 1 onesInit onesQ onesKV onesKV
    onesQ zeroLSE onesInit_inputs sampleRegions_distinct (fun _ => rfl)
  let runs := fun i => Classical.choice (hMain.1 i)
  have hRow0Eq : (attentionBackwardRealCausalBoundary (M := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dQ bRow0 =
      Real.exp 1 * (1 - Real.exp 1) := by
    simp [attentionBackwardRealCausalBoundary, attentionBackwardRealMasked, dSMasked,
      rowCorrectionMasked, probabilityMasked, probability, dP, StreamingAccumulator.scaledScore,
      queryBoundaryCausalVisible, boundaryQBlock, boundaryDOBlock, boundaryLSEBlock,
      onesQ, onesKV, zeroLSE, bRow0, Fin.sum_univ_two]
  have hRow1Eq : (attentionBackwardRealCausalBoundary (M := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dQ bRow1 = 0 := by
    simp [attentionBackwardRealCausalBoundary, attentionBackwardRealMasked, dSMasked,
      probabilityMasked, queryBoundaryCausalVisible, bRow1]
  have hDK0Eq : (attentionBackwardRealCausalBoundary (M := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dK (0, 0, PUnit.unit) =
      Real.exp 1 * (1 - Real.exp 1) := by
    simp [attentionBackwardRealCausalBoundary, attentionBackwardRealMasked, dSMasked,
      rowCorrectionMasked, probabilityMasked, probability, dP, StreamingAccumulator.scaledScore,
      queryBoundaryCausalVisible, boundaryQBlock, boundaryDOBlock, boundaryLSEBlock,
      onesQ, onesKV, zeroLSE, Fin.sum_univ_two]
  have hDV0Eq : (attentionBackwardRealCausalBoundary (M := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dV (0, 0, PUnit.unit) =
      Real.exp 1 := by
    simp [attentionBackwardRealCausalBoundary, attentionBackwardRealMasked,
      probabilityMasked, probability, StreamingAccumulator.scaledScore,
      queryBoundaryCausalVisible, boundaryQBlock, boundaryDOBlock, boundaryLSEBlock,
      onesQ, onesKV, zeroLSE, Fin.sum_univ_two]
  have hne : Real.exp 1 * (1 - Real.exp 1) ≠ 0 := by
    have hgt : (1 : ℝ) < Real.exp 1 := Real.one_lt_exp_iff.mpr one_pos
    nlinarith
  have howner := (hMain.2 runs).2.1 ((gridEquiv 2).symm 0) blkCell1D
  have hdiff : (gridEquiv 2).symm 1 ≠ (gridEquiv 2).symm 0 :=
    (gridEquiv 2).symm.injective.ne (by decide)
  have hpeer := howner.2.2 ((gridEquiv 2).symm 1) hdiff
  refine ⟨runs, ?_, fun tr hperm => ?_, ?_, ?_, hpeer.1, hpeer.2, (hMain.2 runs).2.2⟩
  · have h0 := (hMain.2 runs).1 (allEvents runs) (List.Perm.refl _) bRow0
    have hz : onesInit.readMem "dQ" (rowOff bRow0) = 0 := rfl
    dsimp only [sampleRegions] at h0
    rw [hz, zero_add, hRow0Eq] at h0
    exact fun h => hne (h0.symm.trans h)
  · have h0 := (hMain.2 runs).1 tr hperm bRow0
    have h1 := (hMain.2 runs).1 tr hperm bRow1
    have hz0 : onesInit.readMem "dQ" (rowOff bRow0) = 0 := rfl
    have hz1 : onesInit.readMem "dQ" (rowOff bRow1) = 0 := rfl
    dsimp only [sampleRegions] at h0 h1
    rw [hz0, zero_add, hRow0Eq] at h0
    rw [hz1, zero_add, hRow1Eq] at h1
    exact ⟨h0, h1⟩
  · simpa [sampleRegions, blockOff, Offset.rowMajor2D, Offset.strided, blkCell1D,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using howner.1.trans hDK0Eq
  · simpa [sampleRegions, blockOff, Offset.rowMajor2D, Offset.strided, blkCell1D,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using howner.2.1.trans hDV0Eq

/-- Non-vacuous input-level nonzero instance with `Bd = 2 > D = 1` for row 153
(`S_q = 1, M = 2, D = 1, Bd = 2, Bk = 1, N = 2, qStart = 0`) derived directly
from `boundaryD_input_correct`: active cell `(0, 0)` accumulates
`2 * exp 1 * (1 - 2 * exp 1) ≠ 0`, D-tail padded column `(0, 1)` and
out-of-bounds query row `(1, 0), (1, 1)` are `0`, owner 0 reads back nonzero
`dK[0, 0]`/`dV[0, 0]` and exact `0` at padded column `d = 1 ≥ D`, peer 1
preserves owner 0's cells byte-for-byte, and inputs are preserved. -/
theorem boundaryD_input_nonzero_instance :
    let k := (fa1BackwardAtomicDQBoundaryDKernel "Q" "K" "V" "dO" "LSE" "dQ" "dK" "dV"
      1 2 1 2 1 2 0 1).toAlgKernel
    ∃ runs : (i : GridIndex (tokenGrid 2)) → Kernel.ProgramRun k (tokenGrid 2) onesInit i,
      (allEvents runs).atomicAddRealSum ("dQ", rowOff bdCell00) ≠ 0 ∧
      (∀ tr : Trace, tr.Perm (allEvents runs) →
        tr.atomicAddRealSum ("dQ", rowOff bdCell00) = 2 * Real.exp 1 * (1 - 2 * Real.exp 1) ∧
        tr.atomicAddRealSum ("dQ", rowOff bdCell01) = 0 ∧
        tr.atomicAddRealSum ("dQ", rowOff bdCell10) = 0 ∧
        tr.atomicAddRealSum ("dQ", rowOff bdCell11) = 0) ∧
      let owner0 := (runs ((gridEquiv 2).symm 0)).final
      let peer1 := (runs ((gridEquiv 2).symm 1)).final
      owner0.readMem "dK" 0 = Real.exp 1 * (1 - 2 * Real.exp 1) ∧
      owner0.readMem "dK" 1 = 0 ∧
      owner0.readMem "dV" 0 = Real.exp 1 ∧
      owner0.readMem "dV" 1 = 0 ∧
      peer1.mem "dK" 0 = onesInit.mem "dK" 0 ∧
      peer1.mem "dV" 0 = onesInit.mem "dV" 0 ∧
      ∀ i, BoundaryInputs sampleRegions onesQ onesKV onesKV onesQ zeroLSE (runs i).final := by
  classical
  have hMain := boundaryD_input_correct (Bd := 2) (M := 2) sampleRegions 0 1 onesInit
    onesQ onesKV onesKV onesQ zeroLSE onesInit_inputs sampleRegions_distinct (fun _ => rfl)
  let runs := fun i => Classical.choice (hMain.1 i)
  have h00Eq : (attentionBackwardRealBoundaryD (M := 2) (Bd := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dQ bdCell00 =
      2 * Real.exp 1 * (1 - 2 * Real.exp 1) := by
    simp [attentionBackwardRealBoundaryD, attentionBackwardRealBoundary, attentionBackwardRealMasked,
      dSMasked, rowCorrectionMasked, probabilityMasked, probability, dP,
      StreamingAccumulator.scaledScore, queryBoundaryVisible, boundaryQBlock, boundaryDOBlock,
      boundaryLSEBlock, Examples.padHeadD, onesQ, onesKV, zeroLSE, bdCell00]
    ring
  have h01Eq : (attentionBackwardRealBoundaryD (M := 2) (Bd := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dQ bdCell01 = 0 := by
    simp [attentionBackwardRealBoundaryD, attentionBackwardRealBoundary, attentionBackwardRealMasked,
      Examples.padHeadD, bdCell01]
  have h10Eq : (attentionBackwardRealBoundaryD (M := 2) (Bd := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dQ bdCell10 = 0 := by
    simp [attentionBackwardRealBoundaryD, attentionBackwardRealBoundary, attentionBackwardRealMasked,
      dSMasked, probabilityMasked, queryBoundaryVisible, bdCell10]
  have h11Eq : (attentionBackwardRealBoundaryD (M := 2) (Bd := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dQ bdCell11 = 0 := by
    simp [attentionBackwardRealBoundaryD, attentionBackwardRealBoundary, attentionBackwardRealMasked,
      Examples.padHeadD, bdCell11]
  have hDK00Eq : (attentionBackwardRealBoundaryD (M := 2) (Bd := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dK (0, 0, PUnit.unit) =
      Real.exp 1 * (1 - 2 * Real.exp 1) := by
    simp [attentionBackwardRealBoundaryD, attentionBackwardRealBoundary, attentionBackwardRealMasked,
      dSMasked, rowCorrectionMasked, probabilityMasked, probability, dP,
      StreamingAccumulator.scaledScore, queryBoundaryVisible, boundaryQBlock, boundaryDOBlock,
      boundaryLSEBlock, Examples.padHeadD, onesQ, onesKV, zeroLSE]
  have hDK01Eq : (attentionBackwardRealBoundaryD (M := 2) (Bd := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dK (0, 1, PUnit.unit) = 0 := by
    simp [attentionBackwardRealBoundaryD, attentionBackwardRealBoundary, attentionBackwardRealMasked,
      boundaryQBlock, Examples.padHeadD]
  have hDV00Eq : (attentionBackwardRealBoundaryD (M := 2) (Bd := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dV (0, 0, PUnit.unit) =
      Real.exp 1 := by
    simp [attentionBackwardRealBoundaryD, attentionBackwardRealBoundary, attentionBackwardRealMasked,
      probabilityMasked, probability, StreamingAccumulator.scaledScore, queryBoundaryVisible,
      boundaryQBlock, boundaryDOBlock, boundaryLSEBlock, Examples.padHeadD, onesQ, onesKV, zeroLSE]
  have hDV01Eq : (attentionBackwardRealBoundaryD (M := 2) (Bd := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dV (0, 1, PUnit.unit) = 0 := by
    simp [attentionBackwardRealBoundaryD, attentionBackwardRealBoundary, attentionBackwardRealMasked,
      boundaryDOBlock, Examples.padHeadD]
  have hne : 2 * Real.exp 1 * (1 - 2 * Real.exp 1) ≠ 0 := by
    have hgt : (1 : ℝ) < Real.exp 1 := Real.one_lt_exp_iff.mpr one_pos
    nlinarith
  have howner0 := (hMain.2 runs).2.1 ((gridEquiv 2).symm 0) blkCell00
  have howner1 := (hMain.2 runs).2.1 ((gridEquiv 2).symm 0) blkCell01
  have hdiff : (gridEquiv 2).symm 1 ≠ (gridEquiv 2).symm 0 :=
    (gridEquiv 2).symm.injective.ne (by decide)
  have hpeer := howner0.2.2 ((gridEquiv 2).symm 1) hdiff
  refine ⟨runs, ?_, fun tr hperm => ?_, ?_, ?_, ?_, ?_, hpeer.1, hpeer.2, (hMain.2 runs).2.2⟩
  · have h0 := (hMain.2 runs).1 (allEvents runs) (List.Perm.refl _) bdCell00
    have hz : onesInit.readMem "dQ" (rowOff bdCell00) = 0 := rfl
    dsimp only [sampleRegions] at h0
    rw [hz, zero_add, h00Eq] at h0
    exact fun h => hne (h0.symm.trans h)
  · have h00 := (hMain.2 runs).1 tr hperm bdCell00
    have h01 := (hMain.2 runs).1 tr hperm bdCell01
    have h10 := (hMain.2 runs).1 tr hperm bdCell10
    have h11 := (hMain.2 runs).1 tr hperm bdCell11
    have hz00 : onesInit.readMem "dQ" (rowOff bdCell00) = 0 := rfl
    have hz01 : onesInit.readMem "dQ" (rowOff bdCell01) = 0 := rfl
    have hz10 : onesInit.readMem "dQ" (rowOff bdCell10) = 0 := rfl
    have hz11 : onesInit.readMem "dQ" (rowOff bdCell11) = 0 := rfl
    dsimp only [sampleRegions] at h00 h01 h10 h11
    rw [hz00, zero_add, h00Eq] at h00
    rw [hz01, zero_add, h01Eq] at h01
    rw [hz10, zero_add, h10Eq] at h10
    rw [hz11, zero_add, h11Eq] at h11
    exact ⟨h00, h01, h10, h11⟩
  · simpa [sampleRegions, blockOff, Offset.rowMajor2D, Offset.strided, blkCell00,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using howner0.1.trans hDK00Eq
  · simpa [sampleRegions, blockOff, Offset.rowMajor2D, Offset.strided, blkCell01,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using howner1.1.trans hDK01Eq
  · simpa [sampleRegions, blockOff, Offset.rowMajor2D, Offset.strided, blkCell00,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using howner0.2.1.trans hDV00Eq
  · simpa [sampleRegions, blockOff, Offset.rowMajor2D, Offset.strided, blkCell01,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using howner1.2.1.trans hDV01Eq

/-- Non-vacuous input-level nonzero instance with `Bd = 2 > D = 1` for row 155
(`S_q = 1, M = 2, D = 1, Bd = 2, Bk = 1, N = 2, qStart = 0`) derived directly
from `causalBoundaryD_input_correct`: active cell `(0, 0)` accumulates
`exp 1 * (1 - exp 1) ≠ 0`, D-tail padded column `(0, 1)` and out-of-bounds
query row `(1, 0), (1, 1)` are `0`, owner 0 reads back nonzero `dK[0, 0]`/`dV[0, 0]`
and exact `0` at padded column `d = 1 ≥ D`, peer 1 preserves owner 0's cells
byte-for-byte, and inputs are preserved. -/
theorem causalBoundaryD_input_nonzero_instance :
    let k := (fa1BackwardAtomicDQCausalBoundaryDKernel "Q" "K" "V" "dO" "LSE" "dQ" "dK" "dV"
      1 2 1 2 1 2 0 1).toAlgKernel
    ∃ runs : (i : GridIndex (tokenGrid 2)) → Kernel.ProgramRun k (tokenGrid 2) onesInit i,
      (allEvents runs).atomicAddRealSum ("dQ", rowOff bdCell00) ≠ 0 ∧
      (∀ tr : Trace, tr.Perm (allEvents runs) →
        tr.atomicAddRealSum ("dQ", rowOff bdCell00) = Real.exp 1 * (1 - Real.exp 1) ∧
        tr.atomicAddRealSum ("dQ", rowOff bdCell01) = 0 ∧
        tr.atomicAddRealSum ("dQ", rowOff bdCell10) = 0 ∧
        tr.atomicAddRealSum ("dQ", rowOff bdCell11) = 0) ∧
      let owner0 := (runs ((gridEquiv 2).symm 0)).final
      let peer1 := (runs ((gridEquiv 2).symm 1)).final
      owner0.readMem "dK" 0 = Real.exp 1 * (1 - Real.exp 1) ∧
      owner0.readMem "dK" 1 = 0 ∧
      owner0.readMem "dV" 0 = Real.exp 1 ∧
      owner0.readMem "dV" 1 = 0 ∧
      peer1.mem "dK" 0 = onesInit.mem "dK" 0 ∧
      peer1.mem "dV" 0 = onesInit.mem "dV" 0 ∧
      ∀ i, BoundaryInputs sampleRegions onesQ onesKV onesKV onesQ zeroLSE (runs i).final := by
  classical
  have hMain := causalBoundaryD_input_correct (Bd := 2) (M := 2) sampleRegions 0 1 onesInit
    onesQ onesKV onesKV onesQ zeroLSE onesInit_inputs sampleRegions_distinct (fun _ => rfl)
  let runs := fun i => Classical.choice (hMain.1 i)
  have h00Eq : (attentionBackwardRealCausalBoundaryD (M := 2) (Bd := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dQ bdCell00 =
      Real.exp 1 * (1 - Real.exp 1) := by
    simp [attentionBackwardRealCausalBoundaryD, attentionBackwardRealCausalBoundary,
      attentionBackwardRealMasked, dSMasked, rowCorrectionMasked, probabilityMasked, probability,
      dP, StreamingAccumulator.scaledScore, queryBoundaryCausalVisible, boundaryQBlock,
      boundaryDOBlock, boundaryLSEBlock, Examples.padHeadD, onesQ, onesKV, zeroLSE, bdCell00,
      Fin.sum_univ_two]
  have h01Eq : (attentionBackwardRealCausalBoundaryD (M := 2) (Bd := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dQ bdCell01 = 0 := by
    simp [attentionBackwardRealCausalBoundaryD, attentionBackwardRealCausalBoundary,
      attentionBackwardRealMasked, Examples.padHeadD, bdCell01]
  have h10Eq : (attentionBackwardRealCausalBoundaryD (M := 2) (Bd := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dQ bdCell10 = 0 := by
    simp [attentionBackwardRealCausalBoundaryD, attentionBackwardRealCausalBoundary,
      attentionBackwardRealMasked, dSMasked, probabilityMasked, queryBoundaryCausalVisible, bdCell10]
  have h11Eq : (attentionBackwardRealCausalBoundaryD (M := 2) (Bd := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dQ bdCell11 = 0 := by
    simp [attentionBackwardRealCausalBoundaryD, attentionBackwardRealCausalBoundary,
      attentionBackwardRealMasked, Examples.padHeadD, bdCell11]
  have hDK00Eq : (attentionBackwardRealCausalBoundaryD (M := 2) (Bd := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dK (0, 0, PUnit.unit) =
      Real.exp 1 * (1 - Real.exp 1) := by
    simp [attentionBackwardRealCausalBoundaryD, attentionBackwardRealCausalBoundary,
      attentionBackwardRealMasked, dSMasked, rowCorrectionMasked, probabilityMasked, probability,
      dP, StreamingAccumulator.scaledScore, queryBoundaryCausalVisible, boundaryQBlock,
      boundaryDOBlock, boundaryLSEBlock, Examples.padHeadD, onesQ, onesKV, zeroLSE, Fin.sum_univ_two]
  have hDK01Eq : (attentionBackwardRealCausalBoundaryD (M := 2) (Bd := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dK (0, 1, PUnit.unit) = 0 := by
    simp [attentionBackwardRealCausalBoundaryD, attentionBackwardRealCausalBoundary,
      attentionBackwardRealMasked, boundaryQBlock, Examples.padHeadD]
  have hDV00Eq : (attentionBackwardRealCausalBoundaryD (M := 2) (Bd := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dV (0, 0, PUnit.unit) =
      Real.exp 1 := by
    simp [attentionBackwardRealCausalBoundaryD, attentionBackwardRealCausalBoundary,
      attentionBackwardRealMasked, probabilityMasked, probability, StreamingAccumulator.scaledScore,
      queryBoundaryCausalVisible, boundaryQBlock, boundaryDOBlock, boundaryLSEBlock,
      Examples.padHeadD, onesQ, onesKV, zeroLSE, Fin.sum_univ_two]
  have hDV01Eq : (attentionBackwardRealCausalBoundaryD (M := 2) (Bd := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dV (0, 1, PUnit.unit) = 0 := by
    simp [attentionBackwardRealCausalBoundaryD, attentionBackwardRealCausalBoundary,
      attentionBackwardRealMasked, boundaryDOBlock, Examples.padHeadD]
  have hne : Real.exp 1 * (1 - Real.exp 1) ≠ 0 := by
    have hgt : (1 : ℝ) < Real.exp 1 := Real.one_lt_exp_iff.mpr one_pos
    nlinarith
  have howner0 := (hMain.2 runs).2.1 ((gridEquiv 2).symm 0) blkCell00
  have howner1 := (hMain.2 runs).2.1 ((gridEquiv 2).symm 0) blkCell01
  have hdiff : (gridEquiv 2).symm 1 ≠ (gridEquiv 2).symm 0 :=
    (gridEquiv 2).symm.injective.ne (by decide)
  have hpeer := howner0.2.2 ((gridEquiv 2).symm 1) hdiff
  refine ⟨runs, ?_, fun tr hperm => ?_, ?_, ?_, ?_, ?_, hpeer.1, hpeer.2, (hMain.2 runs).2.2⟩
  · have h0 := (hMain.2 runs).1 (allEvents runs) (List.Perm.refl _) bdCell00
    have hz : onesInit.readMem "dQ" (rowOff bdCell00) = 0 := rfl
    dsimp only [sampleRegions] at h0
    rw [hz, zero_add, h00Eq] at h0
    exact fun h => hne (h0.symm.trans h)
  · have h00 := (hMain.2 runs).1 tr hperm bdCell00
    have h01 := (hMain.2 runs).1 tr hperm bdCell01
    have h10 := (hMain.2 runs).1 tr hperm bdCell10
    have h11 := (hMain.2 runs).1 tr hperm bdCell11
    have hz00 : onesInit.readMem "dQ" (rowOff bdCell00) = 0 := rfl
    have hz01 : onesInit.readMem "dQ" (rowOff bdCell01) = 0 := rfl
    have hz10 : onesInit.readMem "dQ" (rowOff bdCell10) = 0 := rfl
    have hz11 : onesInit.readMem "dQ" (rowOff bdCell11) = 0 := rfl
    dsimp only [sampleRegions] at h00 h01 h10 h11
    rw [hz00, zero_add, h00Eq] at h00
    rw [hz01, zero_add, h01Eq] at h01
    rw [hz10, zero_add, h10Eq] at h10
    rw [hz11, zero_add, h11Eq] at h11
    exact ⟨h00, h01, h10, h11⟩
  · simpa [sampleRegions, blockOff, Offset.rowMajor2D, Offset.strided, blkCell00,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using howner0.1.trans hDK00Eq
  · simpa [sampleRegions, blockOff, Offset.rowMajor2D, Offset.strided, blkCell01,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using howner1.1.trans hDK01Eq
  · simpa [sampleRegions, blockOff, Offset.rowMajor2D, Offset.strided, blkCell00,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using howner0.2.1.trans hDV00Eq
  · simpa [sampleRegions, blockOff, Offset.rowMajor2D, Offset.strided, blkCell01,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using howner1.2.1.trans hDV01Eq

/-! ### Load-bearing negative controls -/

private def bQ2 : TileIndex [2, 1] → ℝ := fun _ => 1
private noncomputable def bLSE2 : Fin 2 → ℝ := fun _ => Real.log (1 + Real.exp 1)

private theorem bInit_inputs_sq2 : BoundaryInputs sampleRegions bQ2 bKV bKV bQ2 bLSE2 bInit := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · rintro ⟨i, d, u⟩; fin_cases i <;> fin_cases d <;> rfl
  · rintro ⟨j, d, u⟩; fin_cases j <;> fin_cases d <;> rfl
  · rintro ⟨j, d, u⟩; fin_cases j <;> fin_cases d <;> rfl
  · rintro ⟨i, d, u⟩; fin_cases i <;> fin_cases d <;> rfl
  · rintro ⟨i, u⟩; fin_cases i <;> rfl

/-- Negative control 1 (weakening the query-boundary guard `S_q` from `1` to `2`):
on the exact same initial memory `bInit`, dropping the query-boundary mask on
row 1 changes its accumulated `dQ` from `0` to `exp 1 / (1 + exp 1)^2 ≠ 0`. -/
theorem boundary_wrong_sq_changes_dq :
    let k1 := (fa1BackwardAtomicDQBoundaryKernel "Q" "K" "V" "dO" "LSE" "dQ" "dK" "dV"
      1 2 1 1 2 0 1).toAlgKernel
    let k2 := (fa1BackwardAtomicDQBoundaryKernel "Q" "K" "V" "dO" "LSE" "dQ" "dK" "dV"
      2 2 1 1 2 0 1).toAlgKernel
    ∀ (runs1 : (i : GridIndex (tokenGrid 2)) → Kernel.ProgramRun k1 (tokenGrid 2) bInit i)
      (runs2 : (i : GridIndex (tokenGrid 2)) → Kernel.ProgramRun k2 (tokenGrid 2) bInit i),
      (allEvents runs1).atomicAddRealSum ("dQ", rowOff bRow1) = 0 ∧
      (allEvents runs2).atomicAddRealSum ("dQ", rowOff bRow1) = Real.exp 1 / (1 + Real.exp 1) ^ 2 ∧
      (allEvents runs1).atomicAddRealSum ("dQ", rowOff bRow1) ≠
        (allEvents runs2).atomicAddRealSum ("dQ", rowOff bRow1) := by
  intro k1 k2 runs1 runs2
  have h1 := ((boundary_input_correct (M := 2) sampleRegions 0 1 bInit bQ bKV bKV bQ bLSE
    bInit_inputs sampleRegions_distinct (fun _ => rfl)).2 runs1).1
    (allEvents runs1) (List.Perm.refl _) bRow1
  have h2 := ((boundary_input_correct (M := 2) sampleRegions 0 1 bInit bQ2 bKV bKV bQ2 bLSE2
    bInit_inputs_sq2 sampleRegions_distinct (fun _ => rfl)).2 runs2).1
    (allEvents runs2) (List.Perm.refl _) bRow1
  have hz : bInit.readMem "dQ" (rowOff bRow1) = 0 := rfl
  dsimp only [sampleRegions] at h1 h2
  rw [hz, zero_add] at h1 h2
  have hpos : (0 : ℝ) < 1 + Real.exp 1 := by positivity
  have hexp_sub1 : Real.exp (1 - Real.log (1 + Real.exp 1)) = Real.exp 1 / (1 + Real.exp 1) := by
    rw [Real.exp_sub, Real.exp_log hpos]
  have hVal1 : (attentionBackwardRealBoundary (M := 2) 0 bQ bKV bKV bQ bLSE 1).dQ bRow1 = 0 := by
    simp [attentionBackwardRealBoundary, attentionBackwardRealMasked, dSMasked,
      probabilityMasked, queryBoundaryVisible, bRow1]
  have hVal2 : (attentionBackwardRealBoundary (M := 2) 0 bQ2 bKV bKV bQ2 bLSE2 1).dQ bRow1 =
      Real.exp 1 / (1 + Real.exp 1) ^ 2 := by
    simp [attentionBackwardRealBoundary, attentionBackwardRealMasked, dSMasked,
      rowCorrectionMasked, probabilityMasked, probability, dP, StreamingAccumulator.scaledScore,
      queryBoundaryVisible, boundaryQBlock, boundaryDOBlock, boundaryLSEBlock,
      bQ2, bKV, bLSE2, bRow1, Fin.sum_univ_two, hexp_sub1]
    field_simp; ring
  have hEq1 : (allEvents runs1).atomicAddRealSum ("dQ", rowOff bRow1) = 0 := h1.trans hVal1
  have hEq2 : (allEvents runs2).atomicAddRealSum ("dQ", rowOff bRow1) =
      Real.exp 1 / (1 + Real.exp 1) ^ 2 := h2.trans hVal2
  refine ⟨hEq1, hEq2, ?_⟩
  rw [hEq1, hEq2]
  exact ne_of_lt (by positivity)

/-- Negative control 2 (dropping the causal guard on `Bd = 2 > D = 1`):
running the non-causal `boundaryD` kernel vs the causal `causalBoundaryD` kernel
on the exact same initial memory `onesInit` strictly disagrees at active cell
`(0, 0)` (`2 * exp 1 * (1 - 2 * exp 1) ≠ exp 1 * (1 - exp 1)`). -/
theorem causalBoundaryD_dropping_causal_changes_dq :
    let kNC := (fa1BackwardAtomicDQBoundaryDKernel "Q" "K" "V" "dO" "LSE" "dQ" "dK" "dV"
      1 2 1 2 1 2 0 1).toAlgKernel
    let kC := (fa1BackwardAtomicDQCausalBoundaryDKernel "Q" "K" "V" "dO" "LSE" "dQ" "dK" "dV"
      1 2 1 2 1 2 0 1).toAlgKernel
    ∀ (runsNC : (i : GridIndex (tokenGrid 2)) → Kernel.ProgramRun kNC (tokenGrid 2) onesInit i)
      (runsC : (i : GridIndex (tokenGrid 2)) → Kernel.ProgramRun kC (tokenGrid 2) onesInit i),
      (allEvents runsNC).atomicAddRealSum ("dQ", rowOff bdCell00) ≠
        (allEvents runsC).atomicAddRealSum ("dQ", rowOff bdCell00) := by
  intro kNC kC runsNC runsC
  have hNC := ((boundaryD_input_correct (Bd := 2) (M := 2) sampleRegions 0 1 onesInit
    onesQ onesKV onesKV onesQ zeroLSE onesInit_inputs sampleRegions_distinct (fun _ => rfl)).2 runsNC).1
    (allEvents runsNC) (List.Perm.refl _) bdCell00
  have hC := ((causalBoundaryD_input_correct (Bd := 2) (M := 2) sampleRegions 0 1 onesInit
    onesQ onesKV onesKV onesQ zeroLSE onesInit_inputs sampleRegions_distinct (fun _ => rfl)).2 runsC).1
    (allEvents runsC) (List.Perm.refl _) bdCell00
  have hz : onesInit.readMem "dQ" (rowOff bdCell00) = 0 := rfl
  dsimp only [sampleRegions] at hNC hC
  rw [hz, zero_add] at hNC hC
  have hVNC : (attentionBackwardRealBoundaryD (M := 2) (Bd := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dQ bdCell00 =
      2 * Real.exp 1 * (1 - 2 * Real.exp 1) := by
    simp [attentionBackwardRealBoundaryD, attentionBackwardRealBoundary, attentionBackwardRealMasked,
      dSMasked, rowCorrectionMasked, probabilityMasked, probability, dP,
      StreamingAccumulator.scaledScore, queryBoundaryVisible, boundaryQBlock, boundaryDOBlock,
      boundaryLSEBlock, Examples.padHeadD, onesQ, onesKV, zeroLSE, bdCell00]
    ring
  have hVC : (attentionBackwardRealCausalBoundaryD (M := 2) (Bd := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dQ bdCell00 =
      Real.exp 1 * (1 - Real.exp 1) := by
    simp [attentionBackwardRealCausalBoundaryD, attentionBackwardRealCausalBoundary,
      attentionBackwardRealMasked, dSMasked, rowCorrectionMasked, probabilityMasked, probability,
      dP, StreamingAccumulator.scaledScore, queryBoundaryCausalVisible, boundaryQBlock,
      boundaryDOBlock, boundaryLSEBlock, Examples.padHeadD, onesQ, onesKV, zeroLSE, bdCell00,
      Fin.sum_univ_two]
  rw [hNC.trans hVNC, hC.trans hVC]
  have hgt : (1 : ℝ) < Real.exp 1 := Real.one_lt_exp_iff.mpr one_pos
  nlinarith

private def onesQ_D2 : TileIndex [1, 2] → ℝ := fun _ => 1
private def onesKV_D2 : TileIndex [1 * 2, 2] → ℝ := fun _ => 1

private theorem onesInit_inputs_D2 :
    BoundaryInputs sampleRegions onesQ_D2 onesKV_D2 onesKV_D2 onesQ_D2 zeroLSE onesInit := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · rintro ⟨i, d, u⟩; fin_cases i; fin_cases d <;> rfl
  · rintro ⟨j, d, u⟩; fin_cases j <;> fin_cases d <;> rfl
  · rintro ⟨j, d, u⟩; fin_cases j <;> fin_cases d <;> rfl
  · rintro ⟨i, d, u⟩; fin_cases i; fin_cases d <;> rfl
  · rintro ⟨i, u⟩; fin_cases i; rfl

/-- Negative control 3 (weakening the D-tail bound from `D = 1` to `D = 2` on
`Bd = 2`): on the exact same initial memory `onesInit`, dropping the `d < 1`
tail mask changes padded column `(0, 1)` from `0` to `4 * exp 2 * (1 - 2 * exp 2) ≠ 0`. -/
theorem boundaryD_wrong_d_changes_padded_col :
    let kD1 := (fa1BackwardAtomicDQBoundaryDKernel "Q" "K" "V" "dO" "LSE" "dQ" "dK" "dV"
      1 2 1 2 1 2 0 1).toAlgKernel
    let kD2 := (fa1BackwardAtomicDQBoundaryDKernel "Q" "K" "V" "dO" "LSE" "dQ" "dK" "dV"
      1 2 2 2 1 2 0 1).toAlgKernel
    ∀ (runs1 : (i : GridIndex (tokenGrid 2)) → Kernel.ProgramRun kD1 (tokenGrid 2) onesInit i)
      (runs2 : (i : GridIndex (tokenGrid 2)) → Kernel.ProgramRun kD2 (tokenGrid 2) onesInit i),
      (allEvents runs1).atomicAddRealSum ("dQ", rowOff bdCell01) = 0 ∧
      (allEvents runs2).atomicAddRealSum ("dQ", rowOff bdCell01) =
        4 * Real.exp 2 * (1 - 2 * Real.exp 2) ∧
      (allEvents runs1).atomicAddRealSum ("dQ", rowOff bdCell01) ≠
        (allEvents runs2).atomicAddRealSum ("dQ", rowOff bdCell01) := by
  intro kD1 kD2 runs1 runs2
  have h1 := ((boundaryD_input_correct (Bd := 2) (M := 2) sampleRegions 0 1 onesInit
    onesQ onesKV onesKV onesQ zeroLSE onesInit_inputs sampleRegions_distinct (fun _ => rfl)).2 runs1).1
    (allEvents runs1) (List.Perm.refl _) bdCell01
  have h2 := ((boundaryD_input_correct (Bd := 2) (M := 2) sampleRegions 0 1 onesInit
    onesQ_D2 onesKV_D2 onesKV_D2 onesQ_D2 zeroLSE onesInit_inputs_D2 sampleRegions_distinct
    (fun _ => rfl)).2 runs2).1 (allEvents runs2) (List.Perm.refl _) bdCell01
  have hz : onesInit.readMem "dQ" (rowOff bdCell01) = 0 := rfl
  dsimp only [sampleRegions] at h1 h2
  rw [hz, zero_add] at h1 h2
  have hV1 : (attentionBackwardRealBoundaryD (M := 2) (Bd := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dQ bdCell01 = 0 := by
    simp [attentionBackwardRealBoundaryD, attentionBackwardRealBoundary, attentionBackwardRealMasked,
      Examples.padHeadD, bdCell01]
  have hV2 : (attentionBackwardRealBoundaryD (M := 2) (Bd := 2) 0 onesQ_D2 onesKV_D2 onesKV_D2 onesQ_D2 zeroLSE 1).dQ bdCell01 =
      4 * Real.exp 2 * (1 - 2 * Real.exp 2) := by
    simp [attentionBackwardRealBoundaryD, attentionBackwardRealBoundary, attentionBackwardRealMasked,
      dSMasked, rowCorrectionMasked, probabilityMasked, probability, dP,
      StreamingAccumulator.scaledScore, queryBoundaryVisible, boundaryQBlock, boundaryDOBlock,
      boundaryLSEBlock, Examples.padHeadD, onesQ_D2, onesKV_D2, zeroLSE, bdCell01]
    norm_num; ring
  have hEq1 : (allEvents runs1).atomicAddRealSum ("dQ", rowOff bdCell01) = 0 := h1.trans hV1
  have hEq2 : (allEvents runs2).atomicAddRealSum ("dQ", rowOff bdCell01) =
      4 * Real.exp 2 * (1 - 2 * Real.exp 2) := h2.trans hV2
  refine ⟨hEq1, hEq2, ?_⟩
  rw [hEq1, hEq2]
  have hgt : (1 : ℝ) < Real.exp 2 := Real.one_lt_exp_iff.mpr (by norm_num)
  nlinarith

#axiomsClean boundary_prefix_exec
#axiomsClean causalBoundary_prefix_exec
#axiomsClean boundaryD_prefix_exec
#axiomsClean causalBoundaryD_prefix_exec
#axiomsClean boundary_input_correct
#axiomsClean causalBoundary_input_correct
#axiomsClean boundaryD_input_correct
#axiomsClean causalBoundaryD_input_correct
#axiomsClean boundary_input_nonzero_instance
#axiomsClean causalBoundary_input_nonzero_instance
#axiomsClean boundaryD_input_nonzero_instance
#axiomsClean causalBoundaryD_input_nonzero_instance
#axiomsClean boundary_wrong_sq_changes_dq
#axiomsClean causalBoundaryD_dropping_causal_changes_dq
#axiomsClean boundaryD_wrong_d_changes_padded_col

end VeriTile.Bench.NanoGPT.Attention.BoundaryInputEvents
