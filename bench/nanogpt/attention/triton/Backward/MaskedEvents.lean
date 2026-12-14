import bench.nanogpt.attention.triton.Backward.NonCausalEvents
import VeriTile.Meta.StatementAudit

/-! Concrete masked FA-1 backward kernel and event-level correctness theorem
(#1286 item 4, manifest row 146; also provides concrete `dK`/`dV` owner readback
and peer preservation without passed-through `hDKBlock`/`hDVBlock`/`hPreserve`).

Unlike `fa1BackwardAtomicDQKernel` (which has no mask and therefore only
discharged row 146 for the all-visible mask), `fa1BackwardAtomicDQMaskedKernel`
loads an arbitrary `[M, Bk * numKVBlocks]` visibility mask from physical region
`maskReg` and masks both the full-KV correction path and the block-local
contribution path via `tl.where(mask, score, -inf)`.

No `GridLaunchedAtomic`, `hNoOrdinaryWrite`, or `hAtomicContrib` appears in any
statement. Every program completes from physical inputs, emits its statefully
computed atomic-add events (`Kernel.AtomicTraceStateful`), every permutation
`sched` of all programs' events accumulates `(attentionBackwardRealMasked
visible ...).dQ`, each `dK`/`dV` cell is read back by its unique owning program
and preserved byte-for-byte by every other program, and all six physical input
regions (including `maskReg`) are preserved.

Includes a non-vacuous nonzero satisfying instance with a non-trivial partial,
non-causal mask (`partialMask = [[false, true], [true, true]]`) and negative
checks showing that dropping the mask (switching to all-visible) or dropping
block 1's trace changes the observed `dQ`. -/

namespace VeriTile.Bench.NanoGPT.Attention.MaskedEvents

open VeriTile.Triton VeriTile.Examples VeriTile.Examples.FA1Backward
open VeriTile.Equiv.AtomicEvents
open VeriTile.Bench.NanoGPT.Attention.CausalEvents (Regions Tensors Inputs rowOff blockOff writes unique_block)
open scoped BigOperators

/-- Concrete arbitrary-mask FA-1 backward kernel with atomic `dQ` accumulation
and ordinary `dK`/`dV` stores (row 146).

The physical mask tensor in `maskReg` has row-major shape `[M, Bk * numKVBlocks]`;
entry `(i, j)` is visible iff its stored real value is strictly positive. -/
def fa1BackwardAtomicDQMaskedKernel
    (qReg kReg vReg dOReg lseReg maskReg dQReg dKReg dVReg : RegionName)
    (M D Bk numKVBlocks : Nat) (scale : ℝ) : ComputeKernel := triton {
  block_n := tl.program_id(0)
  offs_m  := tl.arange(0, $(M))
  offs_b  := block_n * $(Bk) + tl.arange(0, $(Bk))
  offs_n  := tl.arange(0, $(Bk * numKVBlocks))
  offs_d  := tl.arange(0, $(D))

  q_ptrs          := offs_m[:, None] * $(D) + offs_d[None, :]
  do_ptrs         := offs_m[:, None] * $(D) + offs_d[None, :]
  k_block_ptrs    := offs_b[:, None] * $(D) + offs_d[None, :]
  v_block_ptrs    := offs_b[:, None] * $(D) + offs_d[None, :]
  k_all_ptrs      := offs_n[:, None] * $(D) + offs_d[None, :]
  v_all_ptrs      := offs_n[:, None] * $(D) + offs_d[None, :]
  mask_all_ptrs   := offs_m[:, None] * $(Bk * numKVBlocks) + offs_n[None, :]
  mask_block_ptrs := offs_m[:, None] * $(Bk * numKVBlocks) + offs_b[None, :]

  q          := tl.load($(qReg) + q_ptrs)
  dO         := tl.load($(dOReg) + do_ptrs)
  lse        := tl.load($(lseReg) + offs_m)
  k_block    := tl.load($(kReg) + k_block_ptrs)
  v_block    := tl.load($(vReg) + v_block_ptrs)
  k_all      := tl.load($(kReg) + k_all_ptrs)
  v_all      := tl.load($(vReg) + v_all_ptrs)
  mask_all_v := tl.load($(maskReg) + mask_all_ptrs)
  mask_blk_v := tl.load($(maskReg) + mask_block_ptrs)

  scores_all_raw := tl.dot(q, tl.trans(k_all)) * $(scale)
  mask_all       := mask_all_v > 0.0
  scores_all     := tl.where(mask_all, scores_all_raw, -inf)
  p_all          := tl.exp(scores_all - lse[:, None])
  dP_all         := tl.dot(dO, tl.trans(v_all))
  corr           := tl.sum(p_all * dP_all, axis = 1)

  scores_block_raw := tl.dot(q, tl.trans(k_block)) * $(scale)
  mask_block       := mask_blk_v > 0.0
  scores_block     := tl.where(mask_block, scores_block_raw, -inf)
  p_block          := tl.exp(scores_block - lse[:, None])
  dV_block         := tl.dot(tl.trans(p_block), dO)
  dP_block         := tl.dot(dO, tl.trans(v_block))
  dS_block         := p_block * (dP_block - corr[:, None])
  dQ_part          := tl.dot(dS_block, k_block) * $(scale)
  dK_block         := tl.dot(tl.trans(dS_block), q) * $(scale)

  tl.atomic_add($(dQReg) + q_ptrs, dQ_part)
  tl.store($(dKReg) + k_block_ptrs, dK_block)
  tl.store($(dVReg) + v_block_ptrs, dV_block)
}

/-- Physical regions for the masked FA-1 backward launch (extending the 8 base
regions with `mask`). -/
structure MaskedRegions where
  base : Regions
  mask : RegionName

def MaskedRegions.distinct (r : MaskedRegions) : Prop :=
  ([r.base.q, r.base.k, r.base.v, r.base.dO, r.base.lse, r.mask,
    r.base.dQ, r.base.dK, r.base.dV] : List RegionName).Nodup

/-- Row-major real mask tensor in `maskReg` realizing boolean visibility `visible`:
cell `(i, j)` is strictly positive iff `visible i j = true`. -/
def MaskLoaded {M S : Nat} (s : BlockState) (maskReg : RegionName)
    (visible : Fin M → Fin S → Bool) : Prop :=
  ∀ (i : Fin M) (j : Fin S),
    decide (0 < s.readMem maskReg (i.val * S + j.val)) = visible i j

/-- All six physical inputs (the five base tensors plus the visibility mask). -/
structure MaskedInputs (r : MaskedRegions) (visible : Fin M → Fin (B * N) → Bool)
    (x : Tensors M D B N) (s : BlockState) : Prop where
  base : Inputs r.base x s
  mask : MaskLoaded s r.mask visible

noncomputable abbrev kernel (r : MaskedRegions) (x : Tensors M D B N) : Kernel :=
  (fa1BackwardAtomicDQMaskedKernel r.base.q r.base.k r.base.v r.base.dO r.base.lse r.mask
    r.base.dQ r.base.dK r.base.dV M D B N x.scale).toAlgKernel

noncomputable def events (r : MaskedRegions) (visible : Fin M → Fin (B * N) → Bool)
    (x : Tensors M D B N) (i : GridIndex (tokenGrid N)) : Trace :=
  (TileShape.allIndices [M, D]).filterMap fun a => some
    (Stmt.atomicTraceEvent (Kernel.threadIdOf i) r.base.dQ (rowOff a) .real
      (some (dQBlockContributionMasked visible x.q x.k x.v x.dO x.lse x.scale (tokenOf i) a)))

/-! ### Step-by-step symbolic execution of the 37-statement masked prefix -/

private theorem readMemValue_real_eq_some (s : BlockState) (r : RegionName) (off : Nat) :
    s.readMemValue .real r off = some (s.readMem r off) := by
  simp only [BlockState.readMemValue, BlockState.readMemAs, BlockState.readMem,
    FloatDType.toTileDType, FloatDType.ofReal, FloatDType.storeValue,
    FloatDType.toWithBot, FloatDType.ofWithBot]
  cases (s.mem r off).readAs .real with
  | none => rfl
  | some v => cases v <;> rfl

private theorem gt_real_some_zero (x : ℝ) :
    ComparableDType.real.gt (some x) (some (0.0 : ℝ)) = decide (0 < x) := by
  have h0 : (0.0 : ℝ) = 0 := by norm_num
  rw [h0]
  change decide (((0 : ℝ) : WithBot ℝ) < ((x : ℝ) : WithBot ℝ)) = decide (0 < x)
  simp only [WithBot.coe_lt_coe]

/-- Exact pre-atomic register snapshot after the 37-statement store-free prefix of
`fa1BackwardAtomicDQMaskedKernel`. -/
private structure PreAtomicSnapshot
    {M D B N : Nat} (r : MaskedRegions) (visible : Fin M → Fin (B * N) → Bool)
    (x : Tensors M D B N) (block : Fin N) (s₀ pre : BlockState) : Prop where
  hStep : stepStmts ((kernel r x).body.take 37) s₀ = some pre
  hMem : pre.mem = s₀.mem
  hQPtrs : pre.regs .nat [M, D] "q_ptrs" =
    some (⟨Offset.rowMajor2D (rows := M) (cols := D) 0 D⟩ : Tile .nat [M, D])
  hKPtrs : pre.regs .nat [B, D] "k_block_ptrs" =
    some (⟨Offset.rowMajor2D (rows := B) (cols := D) (block.val * B * D) D⟩ : Tile .nat [B, D])
  hVPtrs : pre.regs .nat [B, D] "v_block_ptrs" =
    some (⟨Offset.rowMajor2D (rows := B) (cols := D) (block.val * B * D) D⟩ : Tile .nat [B, D])
  hDQ : pre.regs .real [M, D] "dQ_part" =
    some (Tile.ofReal (dQBlockContributionMasked visible x.q x.k x.v x.dO x.lse x.scale block))
  hDK : pre.regs .real [B, D] "dK_block" =
    some (Tile.ofReal fun idx : TileIndex [B, D] =>
      (attentionBackwardRealMasked visible x.q x.k x.v x.dO x.lse x.scale).dK
        (StreamingAccumulator.blockIndex B N block.val block.isLt idx.1, idx.2.1, PUnit.unit))
  hDV : pre.regs .real [B, D] "dV_block" =
    some (Tile.ofReal fun idx : TileIndex [B, D] =>
      (attentionBackwardRealMasked visible x.q x.k x.v x.dO x.lse x.scale).dV
        (StreamingAccumulator.blockIndex B N block.val block.isLt idx.1, idx.2.1, PUnit.unit))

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

private theorem masked_prefix_snapshot
    {M D B N : Nat} (r : MaskedRegions) (visible : Fin M → Fin (B * N) → Bool)
    (x : Tensors M D B N) (s₀ : BlockState) (block : Fin N)
    (hPid : s₀.pids 0 = block.val)
    (inputs : MaskedInputs r visible x s₀) :
    ∃ pre, PreAtomicSnapshot r visible x block s₀ pre := by
  have hQ0 : ∀ (i : Fin M) (d : Fin D),
      s₀.readMem r.base.q (i.val * D + d.val) = x.q (i, d, PUnit.unit) := by
    intro i d
    simpa [InputAt, rowOff, Offset.rowMajor2D, Offset.strided] using inputs.base.q (i, d, PUnit.unit)
  have hK0 : ∀ (j : Fin (B * N)) (d : Fin D),
      s₀.readMem r.base.k (j.val * D + d.val) = x.k (j, d, PUnit.unit) := by
    intro j d
    simpa [InputAt, rowOff, Offset.rowMajor2D, Offset.strided] using inputs.base.k (j, d, PUnit.unit)
  have hV0 : ∀ (j : Fin (B * N)) (d : Fin D),
      s₀.readMem r.base.v (j.val * D + d.val) = x.v (j, d, PUnit.unit) := by
    intro j d
    simpa [InputAt, rowOff, Offset.rowMajor2D, Offset.strided] using inputs.base.v (j, d, PUnit.unit)
  have hdO0 : ∀ (i : Fin M) (d : Fin D),
      s₀.readMem r.base.dO (i.val * D + d.val) = x.dO (i, d, PUnit.unit) := by
    intro i d
    simpa [InputAt, rowOff, Offset.rowMajor2D, Offset.strided] using inputs.base.dO (i, d, PUnit.unit)
  have hLSE0 : ∀ (i : Fin M), s₀.readMem r.base.lse i.val = x.lse i := by
    intro i
    simpa [InputAt] using inputs.base.lse (i, PUnit.unit)
  have hMask0 : ∀ (i : Fin M) (j : Fin (B * N)),
      decide (0 < s₀.readMem r.mask (i.val * (B * N) + j.val)) = visible i j :=
    inputs.mask
  let tBlockN : Tile .nat [] := Tile.scalar block.val
  let tOffsM : Tile .nat [M] := ⟨fun idx => idx.1.val⟩
  let tOffsB : Tile .nat [B] := ⟨fun idx => block.val * B + idx.1.val⟩
  let tOffsN : Tile .nat [B * N] := ⟨fun idx => idx.1.val⟩
  let tOffsD : Tile .nat [D] := ⟨fun idx => idx.1.val⟩
  let tQPtrs : Tile .nat [M, D] := ⟨Offset.rowMajor2D (rows := M) (cols := D) 0 D⟩
  let tKBlkPtrs : Tile .nat [B, D] := ⟨Offset.rowMajor2D (rows := B) (cols := D) (block.val * B * D) D⟩
  let tKAllPtrs : Tile .nat [B * N, D] := ⟨Offset.rowMajor2D (rows := B * N) (cols := D) 0 D⟩
  let tMaskAllPtrs : Tile .nat [M, B * N] := ⟨fun idx => idx.1.val * (B * N) + idx.2.1.val⟩
  let tMaskBlkPtrs : Tile .nat [M, B] :=
    ⟨fun idx => idx.1.val * (B * N) + (block.val * B + idx.2.1.val)⟩
  let tQ : Tile .real [M, D] := Tile.ofReal x.q
  let tdO : Tile .real [M, D] := Tile.ofReal x.dO
  let tLSE : Tile .real [M] := Tile.ofReal (fun idx => x.lse idx.1)
  let bIdx (jL : Fin B) : Fin (B * N) := StreamingAccumulator.blockIndex B N block.val block.isLt jL
  let tKBlk : Tile .real [B, D] := Tile.ofReal (fun idx => x.k (bIdx idx.1, idx.2.1, PUnit.unit))
  let tVBlk : Tile .real [B, D] := Tile.ofReal (fun idx => x.v (bIdx idx.1, idx.2.1, PUnit.unit))
  let tKAll : Tile .real [B * N, D] := Tile.ofReal x.k
  let tVAll : Tile .real [B * N, D] := Tile.ofReal x.v
  let tMaskAllV : Tile .real [M, B * N] :=
    Tile.ofReal (fun idx => s₀.readMem r.mask (idx.1.val * (B * N) + idx.2.1.val))
  let tMaskBlkV : Tile .real [M, B] :=
    Tile.ofReal (fun idx => s₀.readMem r.mask (idx.1.val * (B * N) + (block.val * B + idx.2.1.val)))
  let tScoresAllRaw : Tile .real [M, B * N] :=
    Tile.ofReal (fun idx => StreamingAccumulator.scaledScore x.q x.k x.scale idx.1 idx.2.1)
  let tMaskAll : Tile .bool [M, B * N] := ⟨fun idx => visible idx.1 idx.2.1⟩
  let tScoresAll : Tile .real [M, B * N] :=
    ⟨fun idx => if visible idx.1 idx.2.1 then
      some (StreamingAccumulator.scaledScore x.q x.k x.scale idx.1 idx.2.1) else none⟩
  let tPAll : Tile .real [M, B * N] :=
    Tile.ofReal (fun idx => probabilityMasked visible x.q x.k x.lse x.scale idx.1 idx.2.1)
  let tdPAll : Tile .real [M, B * N] :=
    Tile.ofReal (fun idx => dP x.v x.dO idx.1 idx.2.1)
  let tCorr : Tile .real [M] :=
    Tile.ofReal (fun idx => rowCorrectionMasked visible x.q x.k x.v x.dO x.lse x.scale idx.1)
  let tScoresBlkRaw : Tile .real [M, B] :=
    Tile.ofReal (fun idx => StreamingAccumulator.scaledScore x.q x.k x.scale idx.1 (bIdx idx.2.1))
  let tMaskBlk : Tile .bool [M, B] := ⟨fun idx => visible idx.1 (bIdx idx.2.1)⟩
  let tScoresBlk : Tile .real [M, B] :=
    ⟨fun idx => if visible idx.1 (bIdx idx.2.1) then
      some (StreamingAccumulator.scaledScore x.q x.k x.scale idx.1 (bIdx idx.2.1)) else none⟩
  let tPBlk : Tile .real [M, B] :=
    Tile.ofReal (fun idx => probabilityMasked visible x.q x.k x.lse x.scale idx.1 (bIdx idx.2.1))
  let tdVBlk : Tile .real [B, D] :=
    Tile.ofReal (fun idx =>
      (attentionBackwardRealMasked visible x.q x.k x.v x.dO x.lse x.scale).dV
        (bIdx idx.1, idx.2.1, PUnit.unit))
  let tdPBlk : Tile .real [M, B] :=
    Tile.ofReal (fun idx => dP x.v x.dO idx.1 (bIdx idx.2.1))
  let tdSBlk : Tile .real [M, B] :=
    Tile.ofReal (fun idx => dSMasked visible x.q x.k x.v x.dO x.lse x.scale idx.1 (bIdx idx.2.1))
  let tdQPart : Tile .real [M, D] :=
    Tile.ofReal (dQBlockContributionMasked visible x.q x.k x.v x.dO x.lse x.scale block)
  let tdKBlk : Tile .real [B, D] :=
    Tile.ofReal (fun idx =>
      (attentionBackwardRealMasked visible x.q x.k x.v x.dO x.lse x.scale).dK
        (bIdx idx.1, idx.2.1, PUnit.unit))
  suffices hGoal : ∃ pre,
      stepStmts ((kernel r x).body.take 37) s₀ = some pre ∧
      (pre.mem = s₀.mem ∧
        pre.regs .nat [M, D] "q_ptrs" = some tQPtrs ∧
        pre.regs .nat [B, D] "k_block_ptrs" = some tKBlkPtrs ∧
        pre.regs .nat [B, D] "v_block_ptrs" = some tKBlkPtrs ∧
        pre.regs .real [M, D] "dQ_part" = some tdQPart ∧
        pre.regs .real [B, D] "dK_block" = some tdKBlk ∧
        pre.regs .real [B, D] "dV_block" = some tdVBlk) by
    obtain ⟨pre, hS, hM, hQP, hKP, hVP, hDQ, hDK, hDV⟩ := hGoal
    exact ⟨pre, ⟨hS, hM, hQP, hKP, hVP, hDQ, hDK, hDV⟩⟩
  simp only [kernel, fa1BackwardAtomicDQMaskedKernel, ComputeKernel.toAlgKernel_mk,
    ComputeStmt.listToAlgorithm?_nil, ComputeStmt.listToAlgorithm?_cons_assign_alg,
    ComputeStmt.listToAlgorithm?_cons_store_alg, ComputeStmt.listToAlgorithm?_cons_atomicAdd_alg,
    List.take]
  -- 1. block_n
  refine step_assign (v := tBlockN) (by simp [hPid, tBlockN]) fun s1 hm1 rBN1 o1 => ?_
  -- 2. offs_m
  refine step_assign (v := tOffsM) (by simp [Tile.vec, tOffsM]) fun s2 hm2 rOM2 o2 => ?_
  have rBN2 := (o2 _ _ _ (by decide)).trans rBN1
  -- 3. offs_b
  refine step_assign (v := tOffsB) (by
    simp [rBN2, NumericDType.mul, NumericDType.add, Tile.bop, Tile.vec, tBlockN, tOffsB])
    fun s3 hm3 rOB3 o3 => ?_
  have rOM3 := (o3 _ _ _ (by decide)).trans rOM2
  -- 4. offs_n
  refine step_assign (v := tOffsN) (by simp [Tile.vec, tOffsN]) fun s4 hm4 rON4 o4 => ?_
  have rOM4 := (o4 _ _ _ (by decide)).trans rOM3
  have rOB4 := (o4 _ _ _ (by decide)).trans rOB3
  -- 5. offs_d
  refine step_assign (v := tOffsD) (by simp [Tile.vec, tOffsD]) fun s5 hm5 rOD5 o5 => ?_
  have rOM5 := (o5 _ _ _ (by decide)).trans rOM4
  have rOB5 := (o5 _ _ _ (by decide)).trans rOB4
  have rON5 := (o5 _ _ _ (by decide)).trans rON4
  -- 6. q_ptrs
  refine step_assign (v := tQPtrs) (by
    repeat unfold evalOp
    simp [Option.bind, rOM5, rOD5, NumericDType.mul, NumericDType.add, Tile.bop, Tile.expandDim,
      TileShape.dropInsertedIndex, tOffsM, tOffsD, tQPtrs]
    funext ⟨i, d, ⟨⟩⟩; simp [Offset.rowMajor2D, Offset.strided]) fun s6 hm6 rQP6 o6 => ?_
  have rOM6 := (o6 _ _ _ (by decide)).trans rOM5
  have rOB6 := (o6 _ _ _ (by decide)).trans rOB5
  have rON6 := (o6 _ _ _ (by decide)).trans rON5
  have rOD6 := (o6 _ _ _ (by decide)).trans rOD5
  -- 7. do_ptrs
  refine step_assign (v := tQPtrs) (by
    repeat unfold evalOp
    simp [Option.bind, rOM6, rOD6, NumericDType.mul, NumericDType.add, Tile.bop, Tile.expandDim,
      TileShape.dropInsertedIndex, tOffsM, tOffsD, tQPtrs]
    funext ⟨i, d, ⟨⟩⟩; simp [Offset.rowMajor2D, Offset.strided]) fun s7 hm7 rDP7 o7 => ?_
  have rOM7 := (o7 _ _ _ (by decide)).trans rOM6
  have rOB7 := (o7 _ _ _ (by decide)).trans rOB6
  have rON7 := (o7 _ _ _ (by decide)).trans rON6
  have rOD7 := (o7 _ _ _ (by decide)).trans rOD6
  have rQP7 := (o7 _ _ _ (by decide)).trans rQP6
  -- 8. k_block_ptrs
  refine step_assign (v := tKBlkPtrs) (by
    repeat unfold evalOp
    simp [Option.bind, rOB7, rOD7, NumericDType.mul, NumericDType.add, Tile.bop, Tile.expandDim,
      TileShape.dropInsertedIndex, tOffsB, tOffsD, tKBlkPtrs]
    funext ⟨j, d, ⟨⟩⟩; simp [Offset.rowMajor2D, Offset.strided]; ring) fun s8 hm8 rKP8 o8 => ?_
  have rOM8 := (o8 _ _ _ (by decide)).trans rOM7
  have rOB8 := (o8 _ _ _ (by decide)).trans rOB7
  have rON8 := (o8 _ _ _ (by decide)).trans rON7
  have rOD8 := (o8 _ _ _ (by decide)).trans rOD7
  have rQP8 := (o8 _ _ _ (by decide)).trans rQP7
  have rDP8 := (o8 _ _ _ (by decide)).trans rDP7
  -- 9. v_block_ptrs
  refine step_assign (v := tKBlkPtrs) (by
    repeat unfold evalOp
    simp [Option.bind, rOB8, rOD8, NumericDType.mul, NumericDType.add, Tile.bop, Tile.expandDim,
      TileShape.dropInsertedIndex, tOffsB, tOffsD, tKBlkPtrs]
    funext ⟨j, d, ⟨⟩⟩; simp [Offset.rowMajor2D, Offset.strided]; ring) fun s9 hm9 rVP9 o9 => ?_
  have rOM9 := (o9 _ _ _ (by decide)).trans rOM8
  have rOB9 := (o9 _ _ _ (by decide)).trans rOB8
  have rON9 := (o9 _ _ _ (by decide)).trans rON8
  have rOD9 := (o9 _ _ _ (by decide)).trans rOD8
  have rQP9 := (o9 _ _ _ (by decide)).trans rQP8
  have rDP9 := (o9 _ _ _ (by decide)).trans rDP8
  have rKP9 := (o9 _ _ _ (by decide)).trans rKP8
  -- 10. k_all_ptrs
  refine step_assign (v := tKAllPtrs) (by
    repeat unfold evalOp
    simp [Option.bind, rON9, rOD9, NumericDType.mul, NumericDType.add, Tile.bop, Tile.expandDim,
      TileShape.dropInsertedIndex, tOffsN, tOffsD, tKAllPtrs]
    funext ⟨j, d, ⟨⟩⟩; simp [Offset.rowMajor2D, Offset.strided]) fun s10 hm10 rKAP10 o10 => ?_
  have rOM10 := (o10 _ _ _ (by decide)).trans rOM9
  have rOB10 := (o10 _ _ _ (by decide)).trans rOB9
  have rON10 := (o10 _ _ _ (by decide)).trans rON9
  have rOD10 := (o10 _ _ _ (by decide)).trans rOD9
  have rQP10 := (o10 _ _ _ (by decide)).trans rQP9
  have rDP10 := (o10 _ _ _ (by decide)).trans rDP9
  have rKP10 := (o10 _ _ _ (by decide)).trans rKP9
  have rVP10 := (o10 _ _ _ (by decide)).trans rVP9
  -- 11. v_all_ptrs
  refine step_assign (v := tKAllPtrs) (by
    repeat unfold evalOp
    simp [Option.bind, rON10, rOD10, NumericDType.mul, NumericDType.add, Tile.bop, Tile.expandDim,
      TileShape.dropInsertedIndex, tOffsN, tOffsD, tKAllPtrs]
    funext ⟨j, d, ⟨⟩⟩; simp [Offset.rowMajor2D, Offset.strided]) fun s11 hm11 rVAP11 o11 => ?_
  have rOM11 := (o11 _ _ _ (by decide)).trans rOM10
  have rOB11 := (o11 _ _ _ (by decide)).trans rOB10
  have rON11 := (o11 _ _ _ (by decide)).trans rON10
  have rQP11 := (o11 _ _ _ (by decide)).trans rQP10
  have rDP11 := (o11 _ _ _ (by decide)).trans rDP10
  have rKP11 := (o11 _ _ _ (by decide)).trans rKP10
  have rVP11 := (o11 _ _ _ (by decide)).trans rVP10
  have rKAP11 := (o11 _ _ _ (by decide)).trans rKAP10
  -- 12. mask_all_ptrs
  refine step_assign (v := tMaskAllPtrs) (by
    repeat unfold evalOp
    simp [Option.bind, rOM11, rON11, NumericDType.mul, NumericDType.add, Tile.bop, Tile.expandDim,
      TileShape.dropInsertedIndex, tOffsM, tOffsN, tMaskAllPtrs]) fun s12 hm12 rMAP12 o12 => ?_
  have rOM12 := (o12 _ _ _ (by decide)).trans rOM11
  have rOB12 := (o12 _ _ _ (by decide)).trans rOB11
  have rQP12 := (o12 _ _ _ (by decide)).trans rQP11
  have rDP12 := (o12 _ _ _ (by decide)).trans rDP11
  have rKP12 := (o12 _ _ _ (by decide)).trans rKP11
  have rVP12 := (o12 _ _ _ (by decide)).trans rVP11
  have rKAP12 := (o12 _ _ _ (by decide)).trans rKAP11
  have rVAP12 := (o12 _ _ _ (by decide)).trans rVAP11
  -- 13. mask_block_ptrs
  refine step_assign (v := tMaskBlkPtrs) (by
    repeat unfold evalOp
    simp [Option.bind, rOM12, rOB12, NumericDType.mul, NumericDType.add, Tile.bop, Tile.expandDim,
      TileShape.dropInsertedIndex, tOffsM, tOffsB, tMaskBlkPtrs]) fun s13 hm13 rMBP13 o13 => ?_
  have hmem13 : s13.mem = s₀.mem := by
    rw [hm13, hm12, hm11, hm10, hm9, hm8, hm7, hm6, hm5, hm4, hm3, hm2, hm1]
  have rOM13 := (o13 _ _ _ (by decide)).trans rOM12
  have rQP13 := (o13 _ _ _ (by decide)).trans rQP12
  have rDP13 := (o13 _ _ _ (by decide)).trans rDP12
  have rKP13 := (o13 _ _ _ (by decide)).trans rKP12
  have rVP13 := (o13 _ _ _ (by decide)).trans rVP12
  have rKAP13 := (o13 _ _ _ (by decide)).trans rKAP12
  have rVAP13 := (o13 _ _ _ (by decide)).trans rVAP12
  have rMAP13 := (o13 _ _ _ (by decide)).trans rMAP12
  -- 14. q
  refine step_assign (v := tQ) (by
    simp only [evalOp, rQP13, Option.bind_eq_bind, Option.bind_some, Region.cast]
    congr 1; congr 1; funext ⟨i, d, ⟨⟩⟩
    rw [readMemValue_real_eq_some]
    simp only [BlockState.readMem, hmem13, tQPtrs, Offset.rowMajor2D,
      Offset.strided, Nat.zero_add, Nat.mul_one]
    exact congrArg some (hQ0 i d)) fun s14 hm14 rQ14 o14 => ?_
  have hmem14 : s14.mem = s₀.mem := hm14.trans hmem13
  have rOM14 := (o14 _ _ _ (by decide)).trans rOM13
  have rQP14 := (o14 _ _ _ (by decide)).trans rQP13
  have rDP14 := (o14 _ _ _ (by decide)).trans rDP13
  have rKP14 := (o14 _ _ _ (by decide)).trans rKP13
  have rVP14 := (o14 _ _ _ (by decide)).trans rVP13
  have rKAP14 := (o14 _ _ _ (by decide)).trans rKAP13
  have rVAP14 := (o14 _ _ _ (by decide)).trans rVAP13
  have rMAP14 := (o14 _ _ _ (by decide)).trans rMAP13
  have rMBP14 := (o14 _ _ _ (by decide)).trans rMBP13
  -- 15. dO
  refine step_assign (v := tdO) (by
    simp only [evalOp, rDP14, Option.bind_eq_bind, Option.bind_some, Region.cast]
    congr 1; congr 1; funext ⟨i, d, ⟨⟩⟩
    rw [readMemValue_real_eq_some]
    simp only [BlockState.readMem, hmem14, tQPtrs, Offset.rowMajor2D,
      Offset.strided, Nat.zero_add, Nat.mul_one]
    exact congrArg some (hdO0 i d)) fun s15 hm15 rdO15 o15 => ?_
  have hmem15 : s15.mem = s₀.mem := hm15.trans hmem14
  have rOM15 := (o15 _ _ _ (by decide)).trans rOM14
  have rQP15 := (o15 _ _ _ (by decide)).trans rQP14
  have rKP15 := (o15 _ _ _ (by decide)).trans rKP14
  have rVP15 := (o15 _ _ _ (by decide)).trans rVP14
  have rKAP15 := (o15 _ _ _ (by decide)).trans rKAP14
  have rVAP15 := (o15 _ _ _ (by decide)).trans rVAP14
  have rMAP15 := (o15 _ _ _ (by decide)).trans rMAP14
  have rMBP15 := (o15 _ _ _ (by decide)).trans rMBP14
  have rQ15 := (o15 _ _ _ (by decide)).trans rQ14
  -- 16. lse
  refine step_assign (v := tLSE) (by
    simp only [evalOp, rOM15, Option.bind_eq_bind, Option.bind_some, Region.cast]
    congr 1; congr 1; funext ⟨i, ⟨⟩⟩
    rw [readMemValue_real_eq_some]
    simp only [BlockState.readMem, hmem15, tOffsM]
    exact congrArg some (hLSE0 i))
    fun s16 hm16 rLSE16 o16 => ?_
  have hmem16 : s16.mem = s₀.mem := hm16.trans hmem15
  have rQP16 := (o16 _ _ _ (by decide)).trans rQP15
  have rKP16 := (o16 _ _ _ (by decide)).trans rKP15
  have rVP16 := (o16 _ _ _ (by decide)).trans rVP15
  have rKAP16 := (o16 _ _ _ (by decide)).trans rKAP15
  have rVAP16 := (o16 _ _ _ (by decide)).trans rVAP15
  have rMAP16 := (o16 _ _ _ (by decide)).trans rMAP15
  have rMBP16 := (o16 _ _ _ (by decide)).trans rMBP15
  have rQ16 := (o16 _ _ _ (by decide)).trans rQ15
  have rdO16 := (o16 _ _ _ (by decide)).trans rdO15
  -- 17. k_block
  refine step_assign (v := tKBlk) (by
    simp only [evalOp, rKP16, Option.bind_eq_bind, Option.bind_some, Region.cast]
    congr 1; congr 1; funext ⟨j, d, ⟨⟩⟩
    rw [readMemValue_real_eq_some, BlockState.readMem, hmem16]
    have hOff : block.val * B * D + j.val * D + d.val * 1 = (bIdx j).val * D + d.val := by
      simp [bIdx, StreamingAccumulator.blockIndex]; ring
    change some (s₀.readMem r.base.k (Offset.rowMajor2D (block.val * B * D) D (j, d, PUnit.unit))) =
      some (x.k (bIdx j, d, PUnit.unit))
    simp only [Offset.rowMajor2D, Offset.strided, hOff]
    exact congrArg some (hK0 (bIdx j) d)) fun s17 hm17 rKB17 o17 => ?_
  have hmem17 : s17.mem = s₀.mem := hm17.trans hmem16
  have rQP17 := (o17 _ _ _ (by decide)).trans rQP16
  have rKP17 := (o17 _ _ _ (by decide)).trans rKP16
  have rVP17 := (o17 _ _ _ (by decide)).trans rVP16
  have rKAP17 := (o17 _ _ _ (by decide)).trans rKAP16
  have rVAP17 := (o17 _ _ _ (by decide)).trans rVAP16
  have rMAP17 := (o17 _ _ _ (by decide)).trans rMAP16
  have rMBP17 := (o17 _ _ _ (by decide)).trans rMBP16
  have rQ17 := (o17 _ _ _ (by decide)).trans rQ16
  have rdO17 := (o17 _ _ _ (by decide)).trans rdO16
  have rLSE17 := (o17 _ _ _ (by decide)).trans rLSE16
  -- 18. v_block
  refine step_assign (v := tVBlk) (by
    simp only [evalOp, rVP17, Option.bind_eq_bind, Option.bind_some, Region.cast]
    congr 1; congr 1; funext ⟨j, d, ⟨⟩⟩
    rw [readMemValue_real_eq_some, BlockState.readMem, hmem17]
    have hOff : block.val * B * D + j.val * D + d.val * 1 = (bIdx j).val * D + d.val := by
      simp [bIdx, StreamingAccumulator.blockIndex]; ring
    change some (s₀.readMem r.base.v (Offset.rowMajor2D (block.val * B * D) D (j, d, PUnit.unit))) =
      some (x.v (bIdx j, d, PUnit.unit))
    simp only [Offset.rowMajor2D, Offset.strided, hOff]
    exact congrArg some (hV0 (bIdx j) d)) fun s18 hm18 rVB18 o18 => ?_
  have hmem18 : s18.mem = s₀.mem := hm18.trans hmem17
  have rQP18 := (o18 _ _ _ (by decide)).trans rQP17
  have rKP18 := (o18 _ _ _ (by decide)).trans rKP17
  have rVP18 := (o18 _ _ _ (by decide)).trans rVP17
  have rKAP18 := (o18 _ _ _ (by decide)).trans rKAP17
  have rVAP18 := (o18 _ _ _ (by decide)).trans rVAP17
  have rMAP18 := (o18 _ _ _ (by decide)).trans rMAP17
  have rMBP18 := (o18 _ _ _ (by decide)).trans rMBP17
  have rQ18 := (o18 _ _ _ (by decide)).trans rQ17
  have rdO18 := (o18 _ _ _ (by decide)).trans rdO17
  have rLSE18 := (o18 _ _ _ (by decide)).trans rLSE17
  have rKB18 := (o18 _ _ _ (by decide)).trans rKB17
  -- 19. k_all
  refine step_assign (v := tKAll) (by
    simp only [evalOp, rKAP18, Option.bind_eq_bind, Option.bind_some, Region.cast]
    congr 1; congr 1; funext ⟨j, d, ⟨⟩⟩
    rw [readMemValue_real_eq_some]
    simp only [BlockState.readMem, hmem18, tKAllPtrs, Offset.rowMajor2D,
      Offset.strided, Nat.zero_add, Nat.mul_one]
    exact congrArg some (hK0 j d)) fun s19 hm19 rKA19 o19 => ?_
  have hmem19 : s19.mem = s₀.mem := hm19.trans hmem18
  have rQP19 := (o19 _ _ _ (by decide)).trans rQP18
  have rKP19 := (o19 _ _ _ (by decide)).trans rKP18
  have rVP19 := (o19 _ _ _ (by decide)).trans rVP18
  have rVAP19 := (o19 _ _ _ (by decide)).trans rVAP18
  have rMAP19 := (o19 _ _ _ (by decide)).trans rMAP18
  have rMBP19 := (o19 _ _ _ (by decide)).trans rMBP18
  have rQ19 := (o19 _ _ _ (by decide)).trans rQ18
  have rdO19 := (o19 _ _ _ (by decide)).trans rdO18
  have rLSE19 := (o19 _ _ _ (by decide)).trans rLSE18
  have rKB19 := (o19 _ _ _ (by decide)).trans rKB18
  have rVB19 := (o19 _ _ _ (by decide)).trans rVB18
  -- 20. v_all
  refine step_assign (v := tVAll) (by
    simp only [evalOp, rVAP19, Option.bind_eq_bind, Option.bind_some, Region.cast]
    congr 1; congr 1; funext ⟨j, d, ⟨⟩⟩
    rw [readMemValue_real_eq_some]
    simp only [BlockState.readMem, hmem19, tKAllPtrs, Offset.rowMajor2D,
      Offset.strided, Nat.zero_add, Nat.mul_one]
    exact congrArg some (hV0 j d)) fun s20 hm20 rVA20 o20 => ?_
  have hmem20 : s20.mem = s₀.mem := hm20.trans hmem19
  have rQP20 := (o20 _ _ _ (by decide)).trans rQP19
  have rKP20 := (o20 _ _ _ (by decide)).trans rKP19
  have rVP20 := (o20 _ _ _ (by decide)).trans rVP19
  have rMAP20 := (o20 _ _ _ (by decide)).trans rMAP19
  have rMBP20 := (o20 _ _ _ (by decide)).trans rMBP19
  have rQ20 := (o20 _ _ _ (by decide)).trans rQ19
  have rdO20 := (o20 _ _ _ (by decide)).trans rdO19
  have rLSE20 := (o20 _ _ _ (by decide)).trans rLSE19
  have rKB20 := (o20 _ _ _ (by decide)).trans rKB19
  have rVB20 := (o20 _ _ _ (by decide)).trans rVB19
  have rKA20 := (o20 _ _ _ (by decide)).trans rKA19
  -- 21. mask_all_v
  refine step_assign (v := tMaskAllV) (by
    simp only [evalOp, rMAP20, Option.bind_eq_bind, Option.bind_some, Region.cast]
    congr 1; congr 1; funext ⟨i, j, ⟨⟩⟩
    rw [readMemValue_real_eq_some, BlockState.readMem, hmem20]; rfl) fun s21 hm21 rMAV21 o21 => ?_
  have hmem21 : s21.mem = s₀.mem := hm21.trans hmem20
  have rQP21 := (o21 _ _ _ (by decide)).trans rQP20
  have rKP21 := (o21 _ _ _ (by decide)).trans rKP20
  have rVP21 := (o21 _ _ _ (by decide)).trans rVP20
  have rMBP21 := (o21 _ _ _ (by decide)).trans rMBP20
  have rQ21 := (o21 _ _ _ (by decide)).trans rQ20
  have rdO21 := (o21 _ _ _ (by decide)).trans rdO20
  have rLSE21 := (o21 _ _ _ (by decide)).trans rLSE20
  have rKB21 := (o21 _ _ _ (by decide)).trans rKB20
  have rVB21 := (o21 _ _ _ (by decide)).trans rVB20
  have rKA21 := (o21 _ _ _ (by decide)).trans rKA20
  have rVA21 := (o21 _ _ _ (by decide)).trans rVA20
  -- 22. mask_blk_v
  refine step_assign (v := tMaskBlkV) (by
    simp only [evalOp, rMBP21, Option.bind_eq_bind, Option.bind_some, Region.cast]
    congr 1; congr 1; funext ⟨i, j, ⟨⟩⟩
    rw [readMemValue_real_eq_some, BlockState.readMem, hmem21]; rfl) fun s22 hm22 rMBV22 o22 => ?_
  have hmem22 : s22.mem = s₀.mem := hm22.trans hmem21
  have rQP22 := (o22 _ _ _ (by decide)).trans rQP21
  have rKP22 := (o22 _ _ _ (by decide)).trans rKP21
  have rVP22 := (o22 _ _ _ (by decide)).trans rVP21
  have rQ22 := (o22 _ _ _ (by decide)).trans rQ21
  have rdO22 := (o22 _ _ _ (by decide)).trans rdO21
  have rLSE22 := (o22 _ _ _ (by decide)).trans rLSE21
  have rKB22 := (o22 _ _ _ (by decide)).trans rKB21
  have rVB22 := (o22 _ _ _ (by decide)).trans rVB21
  have rKA22 := (o22 _ _ _ (by decide)).trans rKA21
  have rVA22 := (o22 _ _ _ (by decide)).trans rVA21
  have rMAV22 := (o22 _ _ _ (by decide)).trans rMAV21
  -- 23. scores_all_raw
  refine step_assign (v := tScoresAllRaw) (by
    repeat unfold evalOp
    simp [Option.bind, rQ22, rKA22, NumericDType.mul, Tile.bop, Tile.dot, Tile.transpose,
      tQ, tKAll, tScoresAllRaw, Tile.ofReal]
    funext ⟨i, j, ⟨⟩⟩
    simp only [StreamingAccumulator.scaledScore]
    congr 1; ring) fun s23 hm23 rSAR23 o23 => ?_
  have hmem23 : s23.mem = s₀.mem := hm23.trans hmem22
  have rQP23 := (o23 _ _ _ (by decide)).trans rQP22
  have rKP23 := (o23 _ _ _ (by decide)).trans rKP22
  have rVP23 := (o23 _ _ _ (by decide)).trans rVP22
  have rQ23 := (o23 _ _ _ (by decide)).trans rQ22
  have rdO23 := (o23 _ _ _ (by decide)).trans rdO22
  have rLSE23 := (o23 _ _ _ (by decide)).trans rLSE22
  have rKB23 := (o23 _ _ _ (by decide)).trans rKB22
  have rVB23 := (o23 _ _ _ (by decide)).trans rVB22
  have rVA23 := (o23 _ _ _ (by decide)).trans rVA22
  have rMAV23 := (o23 _ _ _ (by decide)).trans rMAV22
  have rMBV23 := (o23 _ _ _ (by decide)).trans rMBV22
  -- 24. mask_all
  refine step_assign (v := tMaskAll) (by
    repeat unfold evalOp
    simp [Option.bind, rMAV23, Tile.cop, tMaskAllV, tMaskAll, Tile.ofReal, -Tile.scalar_eta, Tile.scalar]
    funext ⟨i, j, ⟨⟩⟩
    rw [gt_real_some_zero]; exact hMask0 i j) fun s24 hm24 rMA24 o24 => ?_
  have hmem24 : s24.mem = s₀.mem := hm24.trans hmem23
  have rQP24 := (o24 _ _ _ (by decide)).trans rQP23
  have rKP24 := (o24 _ _ _ (by decide)).trans rKP23
  have rVP24 := (o24 _ _ _ (by decide)).trans rVP23
  have rQ24 := (o24 _ _ _ (by decide)).trans rQ23
  have rdO24 := (o24 _ _ _ (by decide)).trans rdO23
  have rLSE24 := (o24 _ _ _ (by decide)).trans rLSE23
  have rKB24 := (o24 _ _ _ (by decide)).trans rKB23
  have rVB24 := (o24 _ _ _ (by decide)).trans rVB23
  have rVA24 := (o24 _ _ _ (by decide)).trans rVA23
  have rMBV24 := (o24 _ _ _ (by decide)).trans rMBV23
  have rSAR24 := (o24 _ _ _ (by decide)).trans rSAR23
  -- 25. scores_all
  refine step_assign (v := tScoresAll) (by
    repeat unfold evalOp
    simp [Option.bind, rMA24, rSAR24, Tile.select, tMaskAll, tScoresAllRaw, tScoresAll, Tile.ofReal])
    fun s25 hm25 rSA25 o25 => ?_
  have hmem25 : s25.mem = s₀.mem := hm25.trans hmem24
  have rQP25 := (o25 _ _ _ (by decide)).trans rQP24
  have rKP25 := (o25 _ _ _ (by decide)).trans rKP24
  have rVP25 := (o25 _ _ _ (by decide)).trans rVP24
  have rQ25 := (o25 _ _ _ (by decide)).trans rQ24
  have rdO25 := (o25 _ _ _ (by decide)).trans rdO24
  have rLSE25 := (o25 _ _ _ (by decide)).trans rLSE24
  have rKB25 := (o25 _ _ _ (by decide)).trans rKB24
  have rVB25 := (o25 _ _ _ (by decide)).trans rVB24
  have rVA25 := (o25 _ _ _ (by decide)).trans rVA24
  have rMBV25 := (o25 _ _ _ (by decide)).trans rMBV24
  -- 26. p_all
  refine step_assign (v := tPAll) (by
    repeat unfold evalOp
    simp [Option.bind, rSA25, rLSE25, NumericDType.sub, Tile.uop, Tile.bop, Tile.expandDim,
      TileShape.dropInsertedIndex, tScoresAll, tLSE, tPAll, Tile.ofReal]
    funext ⟨i, j, ⟨⟩⟩
    cases hv : visible i j <;>
      simp [hv, probabilityMasked, probability, WithBot.realExp]) fun s26 hm26 rPA26 o26 => ?_
  have hmem26 : s26.mem = s₀.mem := hm26.trans hmem25
  have rQP26 := (o26 _ _ _ (by decide)).trans rQP25
  have rKP26 := (o26 _ _ _ (by decide)).trans rKP25
  have rVP26 := (o26 _ _ _ (by decide)).trans rVP25
  have rQ26 := (o26 _ _ _ (by decide)).trans rQ25
  have rdO26 := (o26 _ _ _ (by decide)).trans rdO25
  have rLSE26 := (o26 _ _ _ (by decide)).trans rLSE25
  have rKB26 := (o26 _ _ _ (by decide)).trans rKB25
  have rVB26 := (o26 _ _ _ (by decide)).trans rVB25
  have rVA26 := (o26 _ _ _ (by decide)).trans rVA25
  have rMBV26 := (o26 _ _ _ (by decide)).trans rMBV25
  -- 27. dP_all
  refine step_assign (v := tdPAll) (by
    repeat unfold evalOp
    simp [Option.bind, rdO26, rVA26, Tile.dot, Tile.transpose, tdO, tVAll, tdPAll, Tile.ofReal, dP])
    fun s27 hm27 rdPA27 o27 => ?_
  have hmem27 : s27.mem = s₀.mem := hm27.trans hmem26
  have rQP27 := (o27 _ _ _ (by decide)).trans rQP26
  have rKP27 := (o27 _ _ _ (by decide)).trans rKP26
  have rVP27 := (o27 _ _ _ (by decide)).trans rVP26
  have rQ27 := (o27 _ _ _ (by decide)).trans rQ26
  have rdO27 := (o27 _ _ _ (by decide)).trans rdO26
  have rLSE27 := (o27 _ _ _ (by decide)).trans rLSE26
  have rKB27 := (o27 _ _ _ (by decide)).trans rKB26
  have rVB27 := (o27 _ _ _ (by decide)).trans rVB26
  have rMBV27 := (o27 _ _ _ (by decide)).trans rMBV26
  have rPA27 := (o27 _ _ _ (by decide)).trans rPA26
  -- 28. corr
  refine step_assign (v := tCorr) (by
    repeat unfold evalOp
    simp [Option.bind, rPA27, rdPA27, NumericDType.mul, Tile.reduceSumDrop, Tile.bop,
      TileShape.insertAxisIndex, tPAll, tdPAll, tCorr, Tile.ofReal, rowCorrectionMasked]; rfl)
    fun s28 hm28 rC28 o28 => ?_
  have hmem28 : s28.mem = s₀.mem := hm28.trans hmem27
  have rQP28 := (o28 _ _ _ (by decide)).trans rQP27
  have rKP28 := (o28 _ _ _ (by decide)).trans rKP27
  have rVP28 := (o28 _ _ _ (by decide)).trans rVP27
  have rQ28 := (o28 _ _ _ (by decide)).trans rQ27
  have rdO28 := (o28 _ _ _ (by decide)).trans rdO27
  have rLSE28 := (o28 _ _ _ (by decide)).trans rLSE27
  have rKB28 := (o28 _ _ _ (by decide)).trans rKB27
  have rVB28 := (o28 _ _ _ (by decide)).trans rVB27
  have rMBV28 := (o28 _ _ _ (by decide)).trans rMBV27
  -- 29. scores_block_raw
  refine step_assign (v := tScoresBlkRaw) (by
    repeat unfold evalOp
    simp [Option.bind, rQ28, rKB28, NumericDType.mul, Tile.bop, Tile.dot, Tile.transpose,
      tQ, tKBlk, tScoresBlkRaw, Tile.ofReal]
    funext ⟨i, j, ⟨⟩⟩
    simp only [StreamingAccumulator.scaledScore]
    congr 1; ring) fun s29 hm29 rSBR29 o29 => ?_
  have hmem29 : s29.mem = s₀.mem := hm29.trans hmem28
  have rQP29 := (o29 _ _ _ (by decide)).trans rQP28
  have rKP29 := (o29 _ _ _ (by decide)).trans rKP28
  have rVP29 := (o29 _ _ _ (by decide)).trans rVP28
  have rQ29 := (o29 _ _ _ (by decide)).trans rQ28
  have rdO29 := (o29 _ _ _ (by decide)).trans rdO28
  have rLSE29 := (o29 _ _ _ (by decide)).trans rLSE28
  have rKB29 := (o29 _ _ _ (by decide)).trans rKB28
  have rVB29 := (o29 _ _ _ (by decide)).trans rVB28
  have rMBV29 := (o29 _ _ _ (by decide)).trans rMBV28
  have rC29 := (o29 _ _ _ (by decide)).trans rC28
  -- 30. mask_block
  refine step_assign (v := tMaskBlk) (by
    repeat unfold evalOp
    simp [Option.bind, rMBV29, Tile.cop, tMaskBlkV, tMaskBlk, Tile.ofReal, -Tile.scalar_eta, Tile.scalar]
    funext ⟨i, j, ⟨⟩⟩
    rw [gt_real_some_zero]
    simpa [bIdx, StreamingAccumulator.blockIndex] using hMask0 i (bIdx j))
    fun s30 hm30 rMB30 o30 => ?_
  have hmem30 : s30.mem = s₀.mem := hm30.trans hmem29
  have rQP30 := (o30 _ _ _ (by decide)).trans rQP29
  have rKP30 := (o30 _ _ _ (by decide)).trans rKP29
  have rVP30 := (o30 _ _ _ (by decide)).trans rVP29
  have rQ30 := (o30 _ _ _ (by decide)).trans rQ29
  have rdO30 := (o30 _ _ _ (by decide)).trans rdO29
  have rLSE30 := (o30 _ _ _ (by decide)).trans rLSE29
  have rKB30 := (o30 _ _ _ (by decide)).trans rKB29
  have rVB30 := (o30 _ _ _ (by decide)).trans rVB29
  have rC30 := (o30 _ _ _ (by decide)).trans rC29
  have rSBR30 := (o30 _ _ _ (by decide)).trans rSBR29
  -- 31. scores_block
  refine step_assign (v := tScoresBlk) (by
    repeat unfold evalOp
    simp [Option.bind, rMB30, rSBR30, Tile.select, tMaskBlk, tScoresBlkRaw, tScoresBlk, Tile.ofReal])
    fun s31 hm31 rSB31 o31 => ?_
  have hmem31 : s31.mem = s₀.mem := hm31.trans hmem30
  have rQP31 := (o31 _ _ _ (by decide)).trans rQP30
  have rKP31 := (o31 _ _ _ (by decide)).trans rKP30
  have rVP31 := (o31 _ _ _ (by decide)).trans rVP30
  have rQ31 := (o31 _ _ _ (by decide)).trans rQ30
  have rdO31 := (o31 _ _ _ (by decide)).trans rdO30
  have rLSE31 := (o31 _ _ _ (by decide)).trans rLSE30
  have rKB31 := (o31 _ _ _ (by decide)).trans rKB30
  have rVB31 := (o31 _ _ _ (by decide)).trans rVB30
  have rC31 := (o31 _ _ _ (by decide)).trans rC30
  -- 32. p_block
  refine step_assign (v := tPBlk) (by
    repeat unfold evalOp
    simp [Option.bind, rSB31, rLSE31, NumericDType.sub, Tile.uop, Tile.bop, Tile.expandDim,
      TileShape.dropInsertedIndex, tScoresBlk, tLSE, tPBlk, Tile.ofReal]
    funext ⟨i, j, ⟨⟩⟩
    cases hv : visible i (bIdx j) <;>
      simp [hv, probabilityMasked, probability, WithBot.realExp]) fun s32 hm32 rPB32 o32 => ?_
  have hmem32 : s32.mem = s₀.mem := hm32.trans hmem31
  have rQP32 := (o32 _ _ _ (by decide)).trans rQP31
  have rKP32 := (o32 _ _ _ (by decide)).trans rKP31
  have rVP32 := (o32 _ _ _ (by decide)).trans rVP31
  have rQ32 := (o32 _ _ _ (by decide)).trans rQ31
  have rdO32 := (o32 _ _ _ (by decide)).trans rdO31
  have rKB32 := (o32 _ _ _ (by decide)).trans rKB31
  have rVB32 := (o32 _ _ _ (by decide)).trans rVB31
  have rC32 := (o32 _ _ _ (by decide)).trans rC31
  -- 33. dV_block
  refine step_assign (v := tdVBlk) (by
    repeat unfold evalOp
    simp [Option.bind, rPB32, rdO32, Tile.dot, Tile.transpose, tPBlk, tdO, tdVBlk, Tile.ofReal,
      attentionBackwardRealMasked])
    fun s33 hm33 rdVB33 o33 => ?_
  have hmem33 : s33.mem = s₀.mem := hm33.trans hmem32
  have rQP33 := (o33 _ _ _ (by decide)).trans rQP32
  have rKP33 := (o33 _ _ _ (by decide)).trans rKP32
  have rVP33 := (o33 _ _ _ (by decide)).trans rVP32
  have rQ33 := (o33 _ _ _ (by decide)).trans rQ32
  have rdO33 := (o33 _ _ _ (by decide)).trans rdO32
  have rKB33 := (o33 _ _ _ (by decide)).trans rKB32
  have rVB33 := (o33 _ _ _ (by decide)).trans rVB32
  have rC33 := (o33 _ _ _ (by decide)).trans rC32
  have rPB33 := (o33 _ _ _ (by decide)).trans rPB32
  -- 34. dP_block
  refine step_assign (v := tdPBlk) (by
    repeat unfold evalOp
    simp [Option.bind, rdO33, rVB33, Tile.dot, Tile.transpose, tdO, tVBlk, tdPBlk, Tile.ofReal, dP])
    fun s34 hm34 rdPB34 o34 => ?_
  have hmem34 : s34.mem = s₀.mem := hm34.trans hmem33
  have rQP34 := (o34 _ _ _ (by decide)).trans rQP33
  have rKP34 := (o34 _ _ _ (by decide)).trans rKP33
  have rVP34 := (o34 _ _ _ (by decide)).trans rVP33
  have rQ34 := (o34 _ _ _ (by decide)).trans rQ33
  have rKB34 := (o34 _ _ _ (by decide)).trans rKB33
  have rC34 := (o34 _ _ _ (by decide)).trans rC33
  have rPB34 := (o34 _ _ _ (by decide)).trans rPB33
  have rdVB34 := (o34 _ _ _ (by decide)).trans rdVB33
  -- 35. dS_block
  refine step_assign (v := tdSBlk) (by
    repeat unfold evalOp
    simp [Option.bind, rPB34, rdPB34, rC34, NumericDType.mul, NumericDType.sub, Tile.bop,
      Tile.expandDim, TileShape.dropInsertedIndex, tPBlk, tdPBlk, tCorr, tdSBlk, Tile.ofReal]
    funext ⟨i, j, ⟨⟩⟩
    simp [dSMasked]) fun s35 hm35 rdSB35 o35 => ?_
  have hmem35 : s35.mem = s₀.mem := hm35.trans hmem34
  have rQP35 := (o35 _ _ _ (by decide)).trans rQP34
  have rKP35 := (o35 _ _ _ (by decide)).trans rKP34
  have rVP35 := (o35 _ _ _ (by decide)).trans rVP34
  have rQ35 := (o35 _ _ _ (by decide)).trans rQ34
  have rKB35 := (o35 _ _ _ (by decide)).trans rKB34
  have rdVB35 := (o35 _ _ _ (by decide)).trans rdVB34
  -- 36. dQ_part
  refine step_assign (v := tdQPart) (by
    repeat unfold evalOp
    simp [Option.bind, rdSB35, rKB35, NumericDType.mul, Tile.bop, Tile.dot, tdSBlk, tKBlk,
      tdQPart, Tile.ofReal]
    funext ⟨i, d, ⟨⟩⟩
    simp only [dQBlockContributionMasked]
    congr 1; ring) fun s36 hm36 rdQP36 o36 => ?_
  have hmem36 : s36.mem = s₀.mem := hm36.trans hmem35
  have rQP36 := (o36 _ _ _ (by decide)).trans rQP35
  have rKP36 := (o36 _ _ _ (by decide)).trans rKP35
  have rVP36 := (o36 _ _ _ (by decide)).trans rVP35
  have rQ36 := (o36 _ _ _ (by decide)).trans rQ35
  have rdSB36 := (o36 _ _ _ (by decide)).trans rdSB35
  have rdVB36 := (o36 _ _ _ (by decide)).trans rdVB35
  -- 37. dK_block
  refine step_assign (v := tdKBlk) (by
    repeat unfold evalOp
    simp [Option.bind, rdSB36, rQ36, NumericDType.mul, Tile.bop, Tile.dot, Tile.transpose,
      tdSBlk, tQ, tdKBlk, Tile.ofReal]
    funext ⟨j, d, ⟨⟩⟩
    simp only [attentionBackwardRealMasked]
    congr 1; ring) fun s37 hm37 rdKB37 o37 => ?_
  have hmem37 : s37.mem = s₀.mem := hm37.trans hmem36
  have rQP37 := (o37 _ _ _ (by decide)).trans rQP36
  have rKP37 := (o37 _ _ _ (by decide)).trans rKP36
  have rVP37 := (o37 _ _ _ (by decide)).trans rVP36
  have rdQP37 := (o37 _ _ _ (by decide)).trans rdQP36
  have rdVB37 := (o37 _ _ _ (by decide)).trans rdVB36
  exact ⟨s37, stepStmts.nil, hmem37, rQP37, rKP37, rVP37, rdQP37, rdKB37, rdVB37⟩

private theorem drop37_eq {M D B N : Nat} (r : MaskedRegions) (x : Tensors M D B N) :
    (kernel r x).body.drop 37 =
      [ Stmt.atomicAdd NumericDType.real [M, D]
          (MemAccess.region r.base.dQ (Op.ref .nat [M, D] "q_ptrs"))
          (Op.ref .real [M, D] "dQ_part") MaskOpt.none
      , Stmt.store .real [B, D]
          (MemAccess.region r.base.dK (Op.ref .nat [B, D] "k_block_ptrs"))
          (Op.ref .real [B, D] "dK_block") MaskOpt.none
      , Stmt.store .real [B, D]
          (MemAccess.region r.base.dV (Op.ref .nat [B, D] "v_block_ptrs"))
          (Op.ref .real [B, D] "dV_block") MaskOpt.none
      ] := by
  simp only [kernel, fa1BackwardAtomicDQMaskedKernel, ComputeKernel.toAlgKernel_mk,
    ComputeStmt.listToAlgorithm?_nil, ComputeStmt.listToAlgorithm?_cons_assign_alg,
    ComputeStmt.listToAlgorithm?_cons_store_alg, ComputeStmt.listToAlgorithm?_cons_atomicAdd_alg,
    List.drop]

private theorem prefix_no_atomic {M D B N : Nat} (r : MaskedRegions) (x : Tensors M D B N)
    (tid : ThreadId) (s₀ pre : BlockState)
    (hStep : stepStmts ((kernel r x).body.take 37) s₀ = some pre) :
    Kernel.AtomicTraceStatefulList tid ((kernel r x).body.take 37) s₀ = some ([], pre) := by
  apply Kernel.AtomicTraceStatefulList_empty_of_stepStmts
  · intro st hmem s0
    simp only [kernel, fa1BackwardAtomicDQMaskedKernel, ComputeKernel.toAlgKernel_mk,
      ComputeStmt.listToAlgorithm?_nil, ComputeStmt.listToAlgorithm?_cons_assign_alg,
      ComputeStmt.listToAlgorithm?_cons_store_alg, ComputeStmt.listToAlgorithm?_cons_atomicAdd_alg,
      List.take, List.mem_cons, List.not_mem_nil, or_false] at hmem
    rcases hmem with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
      rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
      rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
      rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> rfl
  · exact hStep

/-! ### Per-program trace extraction, completion, framing, and owner readback -/

/-- Every program of `fa1BackwardAtomicDQMaskedKernel` completes from physical
inputs and emits its statefully computed `dQ` atomic-add trace, while storing
exact `dK`/`dV` tiles for its owned KV block. -/
theorem trace_and_tail_of_initial
    {M D B N : Nat} (r : MaskedRegions) (visible : Fin M → Fin (B * N) → Bool)
    (x : Tensors M D B N) (s : BlockState) (i : GridIndex (tokenGrid N))
    (inputs : MaskedInputs r visible x s) :
    ∃ final,
      Kernel.AtomicTraceStateful (kernel r x) (Kernel.threadIdOf i) (s.withGridIndex i)
        (events r visible x i) final ∧
      BlockState.WriteWithin (writes r.base B D (tokenOf i).val) (s.withGridIndex i) final ∧
      (r.base.dK ≠ r.base.dV →
        ∀ a : TileIndex [B, D],
          let b := tokenOf i
          let addr := blockOff B D b.val a
          let row := StreamingAccumulator.blockIndex B N b.val b.isLt a.1
          let bw := attentionBackwardRealMasked visible x.q x.k x.v x.dO x.lse x.scale
          final.readMem r.base.dK addr = bw.dK (row, a.2.1, PUnit.unit) ∧
          final.readMem r.base.dV addr = bw.dV (row, a.2.1, PUnit.unit)) := by
  let s₀ := s.withGridIndex i
  have hIn₀ : MaskedInputs r visible x s₀ :=
    ⟨⟨inputs.base.q, inputs.base.k, inputs.base.v, inputs.base.dO, inputs.base.lse⟩, inputs.mask⟩
  obtain ⟨pre, hSnap⟩ := masked_prefix_snapshot r visible x s₀ (tokenOf i)
    (withGridIndex_pids_zero s i) hIn₀
  have hPreTrace : Kernel.AtomicTraceStatefulList (Kernel.threadIdOf i)
      ((kernel r x).body.take 37) s₀ = some ([], pre) :=
    prefix_no_atomic r x (Kernel.threadIdOf i) s₀ pre hSnap.hStep
  -- Tail statement 1: atomic_add dQ
  let stA := Stmt.atomicAdd NumericDType.real [M, D]
    (MemAccess.region r.base.dQ (Op.ref .nat [M, D] "q_ptrs"))
    (Op.ref .real [M, D] "dQ_part") MaskOpt.none
  let stK := Stmt.store .real [B, D]
    (MemAccess.region r.base.dK (Op.ref .nat [B, D] "k_block_ptrs"))
    (Op.ref .real [B, D] "dK_block") MaskOpt.none
  let stV := Stmt.store .real [B, D]
    (MemAccess.region r.base.dV (Op.ref .nat [B, D] "v_block_ptrs"))
    (Op.ref .real [B, D] "dV_block") MaskOpt.none
  have hATrace : Stmt.atomicTraceEvents (Kernel.threadIdOf i) pre stA =
      some (events r visible x i) := by
    simpa [stA, events, rowOff, Tile.ofReal] using
      Stmt.atomicTraceEvents_atomicAdd_region_none_of_reg_refs NumericDType.real
        (Kernel.threadIdOf i) pre r.base.dQ "q_ptrs" "dQ_part"
        ⟨Offset.rowMajor2D (rows := M) (cols := D) 0 D⟩
        (Tile.ofReal (dQBlockContributionMasked visible x.q x.k x.v x.dO x.lse x.scale (tokenOf i)))
        hSnap.hQPtrs hSnap.hDQ
  have hAStep : ∃ s1, stepStmt stA pre = some s1 := by
    simp only [stA, stepStmt, evalOp, hSnap.hQPtrs, hSnap.hDQ, Option.bind_eq_bind, Option.bind_some]
    exact ⟨_, rfl⟩
  obtain ⟨s1, hs1⟩ := hAStep
  have hKPtrs1 : s1.regs .nat [B, D] "k_block_ptrs" =
      some (⟨Offset.rowMajor2D (rows := B) (cols := D) ((tokenOf i).val * B * D) D⟩ : Tile .nat [B, D]) :=
    (stepStmt_atomicAdd_regs .real hs1 .nat [B, D] "k_block_ptrs").trans hSnap.hKPtrs
  have hVPtrs1 : s1.regs .nat [B, D] "v_block_ptrs" =
      some (⟨Offset.rowMajor2D (rows := B) (cols := D) ((tokenOf i).val * B * D) D⟩ : Tile .nat [B, D]) :=
    (stepStmt_atomicAdd_regs .real hs1 .nat [B, D] "v_block_ptrs").trans hSnap.hVPtrs
  have hDK1 : s1.regs .real [B, D] "dK_block" =
      some (Tile.ofReal fun idx : TileIndex [B, D] =>
        (attentionBackwardRealMasked visible x.q x.k x.v x.dO x.lse x.scale).dK
          (StreamingAccumulator.blockIndex B N (tokenOf i).val (tokenOf i).isLt idx.1, idx.2.1, PUnit.unit)) :=
    (stepStmt_atomicAdd_regs .real hs1 .real [B, D] "dK_block").trans hSnap.hDK
  have hDV1 : s1.regs .real [B, D] "dV_block" =
      some (Tile.ofReal fun idx : TileIndex [B, D] =>
        (attentionBackwardRealMasked visible x.q x.k x.v x.dO x.lse x.scale).dV
          (StreamingAccumulator.blockIndex B N (tokenOf i).val (tokenOf i).isLt idx.1, idx.2.1, PUnit.unit)) :=
    (stepStmt_atomicAdd_regs .real hs1 .real [B, D] "dV_block").trans hSnap.hDV
  -- Tail statement 2: store dK
  let s2 := (TileShape.allIndices [B, D]).foldl
    (fun acc idx => acc.writeMemTyped .real r.base.dK
      (blockOff B D (tokenOf i).val idx)
      (some ((attentionBackwardRealMasked visible x.q x.k x.v x.dO x.lse x.scale).dK
        (StreamingAccumulator.blockIndex B N (tokenOf i).val (tokenOf i).isLt idx.1, idx.2.1, PUnit.unit))))
    s1
  have hs2 : stepStmt stK s1 = some s2 := by
    simp only [stK, stepStmt, evalOp, hKPtrs1, hDK1, Option.bind_eq_bind, Option.bind_some,
      Region.cast, Tile.ofReal, blockOff, s2, ↓reduceIte]
  have hVPtrs2 : s2.regs .nat [B, D] "v_block_ptrs" =
      some (⟨Offset.rowMajor2D (rows := B) (cols := D) ((tokenOf i).val * B * D) D⟩ : Tile .nat [B, D]) := by
    rw [TraceProofs.store_regs _ _ _ _ _ hs2]; exact hVPtrs1
  have hDV2 : s2.regs .real [B, D] "dV_block" =
      some (Tile.ofReal fun idx : TileIndex [B, D] =>
        (attentionBackwardRealMasked visible x.q x.k x.v x.dO x.lse x.scale).dV
          (StreamingAccumulator.blockIndex B N (tokenOf i).val (tokenOf i).isLt idx.1, idx.2.1, PUnit.unit)) := by
    rw [TraceProofs.store_regs _ _ _ _ _ hs2]; exact hDV1
  -- Tail statement 3: store dV
  let s3 := (TileShape.allIndices [B, D]).foldl
    (fun acc idx => acc.writeMemTyped .real r.base.dV
      (blockOff B D (tokenOf i).val idx)
      (some ((attentionBackwardRealMasked visible x.q x.k x.v x.dO x.lse x.scale).dV
        (StreamingAccumulator.blockIndex B N (tokenOf i).val (tokenOf i).isLt idx.1, idx.2.1, PUnit.unit))))
    s2
  have hs3 : stepStmt stV s2 = some s3 := by
    simp only [stV, stepStmt, evalOp, hVPtrs2, hDV2, Option.bind_eq_bind, Option.bind_some,
      Region.cast, Tile.ofReal, blockOff, s3, ↓reduceIte]
  have hTailTrace :
      Kernel.AtomicTraceStatefulList (Kernel.threadIdOf i) ((kernel r x).body.drop 37) pre =
        some (events r visible x i, s3) := by
    rw [drop37_eq]
    have hKTr : Stmt.atomicTraceEvents (Kernel.threadIdOf i) s1 stK = some [] := rfl
    have hVTr : Stmt.atomicTraceEvents (Kernel.threadIdOf i) s2 stV = some [] := rfl
    simpa using Kernel.AtomicTraceStatefulList_cons_some hATrace hs1
      (Kernel.AtomicTraceStatefulList_cons_some hKTr hs2
        (Kernel.AtomicTraceStatefulList_cons_some hVTr hs3
          (Kernel.AtomicTraceStatefulList_nil _ s3)))
  have hFullTrace :
      Kernel.AtomicTraceStateful (kernel r x) (Kernel.threadIdOf i) s₀
        (events r visible x i) s3 := by
    unfold Kernel.AtomicTraceStateful
    rw [← List.take_append_drop 37 (kernel r x).body]
    simpa using Kernel.AtomicTraceStatefulList_append_some hPreTrace hTailTrace
  -- Frame
  let P := writes r.base B D (tokenOf i).val
  have frameQ : BlockState.WriteWithin P pre s1 :=
    stepStmt_atomicAdd_writeWithin hs1 (fun _ _ _ => Or.inl rfl)
  have frameK : BlockState.WriteWithin P s1 s2 := by
    apply stepStmt_store_writeWithin hs2
    intro offsets off j
    simp only [evalOp, hKPtrs1] at off
    cases off
    exact Or.inr ⟨Or.inl rfl, j, rfl⟩
  have frameV : BlockState.WriteWithin P s2 s3 := by
    apply stepStmt_store_writeWithin hs3
    intro offsets off j
    simp only [evalOp, hVPtrs2] at off
    cases off
    exact Or.inr ⟨Or.inr rfl, j, rfl⟩
  have hFrame : BlockState.WriteWithin P s₀ s3 := by
    intro region offset outside
    rw [← hSnap.hMem]
    exact BlockState.writeWithin_trans frameQ (BlockState.writeWithin_trans frameK frameV)
      region offset outside
  -- Owner readback for dK and dV
  have hRead :
      r.base.dK ≠ r.base.dV →
      ∀ a : TileIndex [B, D],
        let b := tokenOf i
        let addr := blockOff B D b.val a
        let row := StreamingAccumulator.blockIndex B N b.val b.isLt a.1
        let bw := attentionBackwardRealMasked visible x.q x.k x.v x.dO x.lse x.scale
        s3.readMem r.base.dK addr = bw.dK (row, a.2.1, PUnit.unit) ∧
        s3.readMem r.base.dV addr = bw.dV (row, a.2.1, PUnit.unit) := by
    intro hApart a
    have hInj : Function.Injective (blockOff B D (tokenOf i).val) :=
      Offset.rowMajor2D_inj ((tokenOf i).val * B * D) D (le_refl D)
    have hFoldRead :
        ∀ (reg : RegionName) (f : TileIndex [B, D] → ℝ) (st : BlockState)
          (l : List (TileIndex [B, D])),
          l.Nodup → a ∈ l →
          ((l.foldl (fun acc idx => acc.writeMemTyped .real reg
            (blockOff B D (tokenOf i).val idx) (some (f idx))) st).readMem reg
              (blockOff B D (tokenOf i).val a)) = f a := by
      intro reg f st l hnd hmem
      induction l generalizing st with
      | nil => cases hmem
      | cons hd tl ih =>
          rw [List.nodup_cons] at hnd
          simp only [List.foldl_cons]
          rcases List.mem_cons.mp hmem with rfl | htl
          · have hPres : ∀ (l' : List (TileIndex [B, D])) (st' : BlockState),
                a ∉ l' →
                (l'.foldl (fun acc idx => acc.writeMemTyped .real reg
                  (blockOff B D (tokenOf i).val idx) (some (f idx))) st').readMem reg
                    (blockOff B D (tokenOf i).val a) =
                  st'.readMem reg (blockOff B D (tokenOf i).val a) := by
              intro l' st' hnot
              induction l' generalizing st' with
              | nil => rfl
              | cons x' xs' ih' =>
                  simp only [List.foldl_cons]
                  rw [ih' _ (fun hm => hnot (List.mem_cons_of_mem x' hm))]
                  have hne : blockOff B D (tokenOf i).val a ≠ blockOff B D (tokenOf i).val x' :=
                    fun heq => hnot (hInj heq ▸ List.mem_cons_self)
                  simp [BlockState.readMem, BlockState.writeMemTyped, BlockState.writeMem, hne]
            rw [hPres tl _ hnd.1]
            simp [BlockState.readMem, BlockState.writeMemTyped, BlockState.writeMem,
              MemCell.real, MemCell.readAs_of_same]
          · exact ih _ hnd.2 htl
    have hKInS2 : s2.readMem r.base.dK (blockOff B D (tokenOf i).val a) =
        (attentionBackwardRealMasked visible x.q x.k x.v x.dO x.lse x.scale).dK
          (StreamingAccumulator.blockIndex B N (tokenOf i).val (tokenOf i).isLt a.1, a.2.1, PUnit.unit) :=
      hFoldRead r.base.dK _ s1 (TileShape.allIndices [B, D])
        (TileShape.allIndices_nodup _) (TileShape.mem_allIndices _ a)
    have hKPresV : s3.readMem r.base.dK (blockOff B D (tokenOf i).val a) =
        s2.readMem r.base.dK (blockOff B D (tokenOf i).val a) := by
      have hVMem : s3.mem r.base.dK (blockOff B D (tokenOf i).val a) =
          s2.mem r.base.dK (blockOff B D (tokenOf i).val a) := by
        have hOut : ∀ (l : List (TileIndex [B, D])) (st : BlockState),
            (l.foldl (fun acc idx => acc.writeMemTyped .real r.base.dV
              (blockOff B D (tokenOf i).val idx)
              (some ((attentionBackwardRealMasked visible x.q x.k x.v x.dO x.lse x.scale).dV
                (StreamingAccumulator.blockIndex B N (tokenOf i).val (tokenOf i).isLt idx.1, idx.2.1, PUnit.unit))))
              st).mem r.base.dK (blockOff B D (tokenOf i).val a) =
              st.mem r.base.dK (blockOff B D (tokenOf i).val a) := by
          intro l st
          induction l generalizing st with
          | nil => rfl
          | cons hd tl ih =>
              simp only [List.foldl_cons, ih]
              simp [BlockState.writeMemTyped, BlockState.writeMem, hApart]
        exact hOut _ s2
      simp [BlockState.readMem, hVMem]
    have hVInS3 : s3.readMem r.base.dV (blockOff B D (tokenOf i).val a) =
        (attentionBackwardRealMasked visible x.q x.k x.v x.dO x.lse x.scale).dV
          (StreamingAccumulator.blockIndex B N (tokenOf i).val (tokenOf i).isLt a.1, a.2.1, PUnit.unit) :=
      hFoldRead r.base.dV _ s2 (TileShape.allIndices [B, D])
        (TileShape.allIndices_nodup _) (TileShape.mem_allIndices _ a)
    exact ⟨hKPresV.trans hKInS2, hVInS3⟩
  exact ⟨s3, hFullTrace, hFrame, hRead⟩

theorem completes {M D B N : Nat} (r : MaskedRegions) (visible : Fin M → Fin (B * N) → Bool)
    (x : Tensors M D B N) (s : BlockState) (i : GridIndex (tokenGrid N))
    (inputs : MaskedInputs r visible x s) :
    Nonempty (Kernel.ProgramRun (kernel r x) (tokenGrid N) s i) := by
  obtain ⟨final, htr, _, _⟩ := trace_and_tail_of_initial r visible x s i inputs
  exact ⟨⟨events r visible x i, final, htr⟩⟩

theorem run_trace {M D B N : Nat} (r : MaskedRegions) (visible : Fin M → Fin (B * N) → Bool)
    (x : Tensors M D B N) (s : BlockState) (i : GridIndex (tokenGrid N))
    (inputs : MaskedInputs r visible x s)
    (run : Kernel.ProgramRun (kernel r x) (tokenGrid N) s i) :
    run.trace = events r visible x i := by
  obtain ⟨_, htr, _, _⟩ := trace_and_tail_of_initial r visible x s i inputs
  exact congrArg Prod.fst (Option.some.inj (run.h_trace.symm.trans htr))

theorem events_sum {M D B N : Nat} (r : MaskedRegions) (visible : Fin M → Fin (B * N) → Bool)
    (x : Tensors M D B N) (i : GridIndex (tokenGrid N)) (a : TileIndex [M, D]) :
    (events r visible x i).atomicAddRealSum (r.base.dQ, rowOff a) =
      dQBlockContributionMasked visible x.q x.k x.v x.dO x.lse x.scale (tokenOf i) a := by
  classical
  let val := dQBlockContributionMasked visible x.q x.k x.v x.dO x.lse x.scale (tokenOf i)
  let ev := fun b => Stmt.atomicTraceEvent (Kernel.threadIdOf i) r.base.dQ (rowOff b) .real (some (val b))
  have inj : Function.Injective (rowOff (M := M) (D := D)) :=
    Offset.rowMajor2D_inj 0 D (le_refl D)
  have h := SumLemmas.atomicAddRealSum_filterMap (TileShape.allIndices [M, D])
    (fun _ => True) ev (r.base.dQ, rowOff a)
  simp only [if_true] at h
  unfold events
  rw [h]
  simp only [ev, SumLemmas.atomicAddRealSum_single, Prod.mk.injEq,
    true_and, inj.eq_iff]
  let all : Finset (TileIndex [M, D]) :=
    ⟨(TileShape.allIndices [M, D]), TileShape.allIndices_nodup _⟩
  have hAll : a ∈ all := TileShape.mem_allIndices _ _
  change (∑ b ∈ all, if b = a then val b else 0) = val a
  simp [hAll, val]

/-- Concrete arbitrary-mask `dQ` accumulation theorem (row 146): for every
permutation `sched` of all programs' computed atomic-add events, the sum at
every `dQ` cell equals `(attentionBackwardRealMasked visible ...).dQ`. -/
theorem masked_dq_all_schedules {M D B N : Nat} (r : MaskedRegions)
    (visible : Fin M → Fin (B * N) → Bool) (x : Tensors M D B N) (s : BlockState)
    (inputs : MaskedInputs r visible x s)
    (runs : (i : GridIndex (tokenGrid N)) → Kernel.ProgramRun (kernel r x) (tokenGrid N) s i)
    (sched : Trace) (order : sched.Perm (allEvents runs)) (a : TileIndex [M, D]) :
    sched.atomicAddRealSum (r.base.dQ, rowOff a) =
      (attentionBackwardRealMasked visible x.q x.k x.v x.dO x.lse x.scale).dQ a :=
  NonCausalEvents.generic_masked_dq_all_schedules visible x runs
    (fun i b => by rw [run_trace r visible x s i inputs, events_sum])
    sched order a

/-- Public concrete arbitrary-mask FA-1 backward theorem (row 146, with full
concrete `dK`/`dV` owner readback and byte-for-byte peer preservation — no
`GridLaunchedAtomic`, `hNoOrdinaryWrite`, `hAtomicContrib`, or passed-through
`hDKBlock`/`hDVBlock`/`hPreserve`). -/
theorem masked_correct {M D B N : Nat} (r : MaskedRegions)
    (visible : Fin M → Fin (B * N) → Bool) (x : Tensors M D B N) (s : BlockState)
    (inputs : MaskedInputs r visible x s) (apart : r.distinct)
    (zero : ∀ a : TileIndex [M, D], s.readMem r.base.dQ (rowOff a) = 0) :
    (∀ i : GridIndex (tokenGrid N), Nonempty (Kernel.ProgramRun (kernel r x) (tokenGrid N) s i)) ∧
    ∀ runs : (i : GridIndex (tokenGrid N)) → Kernel.ProgramRun (kernel r x) (tokenGrid N) s i,
      let bw := attentionBackwardRealMasked visible x.q x.k x.v x.dO x.lse x.scale
      (∀ sched : Trace, sched.Perm (allEvents runs) → ∀ a : TileIndex [M, D],
        s.readMem r.base.dQ (rowOff a) + sched.atomicAddRealSum (r.base.dQ, rowOff a) = bw.dQ a) ∧
      (∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, D]),
        let b := tokenOf i
        let addr := blockOff B D b.val a
        let row := StreamingAccumulator.blockIndex B N b.val b.isLt a.1
        (runs i).final.readMem r.base.dK addr = bw.dK (row, a.2.1, PUnit.unit) ∧
        (runs i).final.readMem r.base.dV addr = bw.dV (row, a.2.1, PUnit.unit) ∧
        ∀ j : GridIndex (tokenGrid N), j ≠ i →
          (runs j).final.mem r.base.dK addr = s.mem r.base.dK addr ∧
          (runs j).final.mem r.base.dV addr = s.mem r.base.dV addr) ∧
      (∀ i, MaskedInputs r visible x (runs i).final) := by
  have hkv : r.base.dK ≠ r.base.dV := by
    simp [MaskedRegions.distinct] at apart; grind
  refine ⟨fun i => completes r visible x s i inputs, fun runs => ⟨?_, ?_, ?_⟩⟩
  · intro sched order a
    rw [zero, zero_add]
    exact masked_dq_all_schedules r visible x s inputs runs sched order a
  · intro i a
    obtain ⟨final, htr, _, hRead⟩ := trace_and_tail_of_initial r visible x s i inputs
    have hFinalEq : (runs i).final = final :=
      congrArg Prod.snd (Option.some.inj ((runs i).h_trace.symm.trans htr))
    have ⟨hk, hv⟩ := hRead hkv a
    refine ⟨hFinalEq ▸ hk, hFinalEq ▸ hv, fun j hne => ?_⟩
    obtain ⟨finalJ, htrJ, hFrameJ, _⟩ := trace_and_tail_of_initial r visible x s j inputs
    have hFinalJEq : (runs j).final = finalJ :=
      congrArg Prod.snd (Option.some.inj ((runs j).h_trace.symm.trans htrJ))
    have hDiff : tokenOf j ≠ tokenOf i := fun e => hne ((gridEquiv N).injective e)
    simp [MaskedRegions.distinct] at apart
    have hPres : ∀ reg : RegionName, reg ≠ r.base.dQ →
        finalJ.mem reg (blockOff B D (tokenOf i).val a) =
          s.mem reg (blockOff B D (tokenOf i).val a) := by
      intro reg hneq
      apply Eq.symm
      apply hFrameJ
      rintro (atomic | ⟨_, b, same⟩)
      · exact hneq atomic
      · exact hDiff (Fin.ext (unique_block a b same).symm)
    exact ⟨hFinalJEq ▸ hPres r.base.dK (by grind), hFinalJEq ▸ hPres r.base.dV (by grind)⟩
  · intro i
    obtain ⟨final, htr, hFrame, _⟩ := trace_and_tail_of_initial r visible x s i inputs
    have hFinalEq : (runs i).final = final :=
      congrArg Prod.snd (Option.some.inj ((runs i).h_trace.symm.trans htr))
    have hOut : ∀ reg : RegionName, reg ∉ [r.base.dQ, r.base.dK, r.base.dV] → ∀ off : Nat,
        final.readMem reg off = s.readMem reg off := by
      intro reg hnot off
      have eq := hFrame reg off (by rintro (e | ⟨e | e, _⟩) <;> simp_all)
      unfold BlockState.readMem
      rw [← eq]
      rfl
    simp [MaskedRegions.distinct] at apart
    rw [hFinalEq]
    refine ⟨⟨?_, ?_, ?_, ?_, ?_⟩, ?_⟩
    · intro a; rw [hOut r.base.q (by simp_all)]; exact inputs.base.q a
    · intro a; rw [hOut r.base.k (by simp_all)]; exact inputs.base.k a
    · intro a; rw [hOut r.base.v (by simp_all)]; exact inputs.base.v a
    · intro a; rw [hOut r.base.dO (by simp_all)]; exact inputs.base.dO a
    · intro a; rw [hOut r.base.lse (by simp_all)]; exact inputs.base.lse a
    · intro p q; rw [hOut r.mask (by simp_all)]; exact inputs.mask p q

/-! ### Non-vacuous nonzero satisfying instance with a non-trivial partial mask + negative checks -/

/-- Non-trivial partial, non-causal 2×2 mask:
- query 0 sees ONLY key 1 (`partialMask 0 0 = false`, `partialMask 0 1 = true`);
- query 1 sees BOTH keys 0 and 1 (`partialMask 1 0 = true`, `partialMask 1 1 = true`). -/
def partialMask : Fin 2 → Fin 2 → Bool :=
  fun i j => !(decide (i.val = 0 ∧ j.val = 0))

def sampleQ : TileIndex [2, 1] → ℝ := fun _ => 1
def sampleK : TileIndex [2, 1] → ℝ := fun a => if a.1.val = 0 then 1 else 2
def sampleV : TileIndex [2, 1] → ℝ := fun a => if a.1.val = 0 then 0 else 1
def sampleDO : TileIndex [2, 1] → ℝ := fun _ => 1
noncomputable def sampleLSE : Fin 2 → ℝ := fun i =>
  if i.val = 0 then 2 else Real.log (Real.exp 1 + Real.exp 2)

def sampleRegions : MaskedRegions :=
  ⟨⟨"Q", "K", "V", "dO", "LSE", "dQ", "dK", "dV"⟩, "M"⟩

noncomputable def sampleTensors : Tensors 2 1 1 2 :=
  ⟨sampleQ, sampleK, sampleV, sampleDO, sampleLSE, 1⟩

noncomputable def sampleState : BlockState := { (default : BlockState) with
  mem := fun n off => MemCell.real (
    if n = "Q" ∨ n = "dO" then 1
    else if n = "K" then (if off = 0 then 1 else 2)
    else if n = "V" then (if off = 0 then 0 else 1)
    else if n = "LSE" then (if off = 0 then 2 else Real.log (Real.exp 1 + Real.exp 2))
    else if n = "M" then (if off = 0 then 0 else 1)
    else 0) }

/-- Same physical inputs as `sampleState`, except the mask is dropped (all-visible:
every cell in `"M"` is `1`). Used for the negative check showing that dropping
the mask changes the observed `dQ` at query 0. -/
noncomputable def unmaskedState : BlockState := { (default : BlockState) with
  mem := fun n off => MemCell.real (
    if n = "Q" ∨ n = "dO" ∨ n = "M" then 1
    else if n = "K" then (if off = 0 then 1 else 2)
    else if n = "V" then (if off = 0 then 0 else 1)
    else if n = "LSE" then (if off = 0 then 2 else Real.log (Real.exp 1 + Real.exp 2))
    else 0) }

theorem sample_lse_matches_masked_forward (i : Fin 2) :
    sampleLSE i = Real.log (∑ j : Fin 2,
      if partialMask i j then Real.exp (StreamingAccumulator.scaledScore sampleQ sampleK 1 i j)
      else 0) := by
  fin_cases i
  · norm_num [sampleLSE, partialMask, Fin.sum_univ_two, StreamingAccumulator.scaledScore,
      sampleQ, sampleK, Real.log_exp]
  · norm_num [sampleLSE, partialMask, Fin.sum_univ_two, StreamingAccumulator.scaledScore,
      sampleQ, sampleK]

theorem sample_inputs : MaskedInputs sampleRegions partialMask sampleTensors sampleState := by
  refine ⟨⟨?_, ?_, ?_, ?_, ?_⟩, ?_⟩
  · rintro ⟨i, d, u⟩; fin_cases i <;> fin_cases d <;> rfl
  · rintro ⟨j, d, u⟩; fin_cases j <;> fin_cases d <;> rfl
  · rintro ⟨j, d, u⟩; fin_cases j <;> fin_cases d <;> rfl
  · rintro ⟨i, d, u⟩; fin_cases i <;> fin_cases d <;> rfl
  · rintro ⟨i, u⟩; fin_cases i <;> rfl
  · intro i j
    fin_cases i <;> fin_cases j <;>
      (simp [sampleRegions, sampleState, BlockState.readMem, MemCell.real,
        MemCell.readAs_of_same, partialMask])

theorem unmasked_inputs :
    MaskedInputs sampleRegions (fun _ _ => Bool.true) sampleTensors unmaskedState := by
  refine ⟨⟨?_, ?_, ?_, ?_, ?_⟩, ?_⟩
  · rintro ⟨i, d, u⟩; fin_cases i <;> fin_cases d <;> rfl
  · rintro ⟨j, d, u⟩; fin_cases j <;> fin_cases d <;> rfl
  · rintro ⟨j, d, u⟩; fin_cases j <;> fin_cases d <;> rfl
  · rintro ⟨i, d, u⟩; fin_cases i <;> fin_cases d <;> rfl
  · rintro ⟨i, u⟩; fin_cases i <;> rfl
  · intro i j
    fin_cases i <;> fin_cases j <;>
      (simp [sampleRegions, unmaskedState, BlockState.readMem, MemCell.real,
        MemCell.readAs_of_same])

private theorem sample_masked_dq_values :
    (attentionBackwardRealMasked partialMask sampleQ sampleK sampleV sampleDO sampleLSE 1).dQ
        (0, 0, PUnit.unit) = 0 ∧
    (attentionBackwardRealMasked partialMask sampleQ sampleK sampleV sampleDO sampleLSE 1).dQ
        (1, 0, PUnit.unit) = Real.exp 1 / (1 + Real.exp 1) ^ 2 := by
  have hpos : 0 < Real.exp 1 + Real.exp 2 := by positivity
  have hexp2 : Real.exp 2 = Real.exp 1 * Real.exp 1 := by
    rw [← Real.exp_add]; norm_num
  have hpos1 : 0 < 1 + Real.exp 1 := by positivity
  have hposE : 0 < Real.exp 1 := Real.exp_pos 1
  constructor
  · norm_num [attentionBackwardRealMasked, dSMasked, rowCorrectionMasked, probabilityMasked,
      probability, dP, StreamingAccumulator.scaledScore, partialMask, sampleQ, sampleK, sampleV,
      sampleDO, sampleLSE, Fin.sum_univ_two]
  · norm_num [attentionBackwardRealMasked, dSMasked, rowCorrectionMasked, probabilityMasked,
      probability, dP, StreamingAccumulator.scaledScore, partialMask, sampleQ, sampleK, sampleV,
      sampleDO, sampleLSE, Fin.sum_univ_two, Real.exp_sub, Real.exp_log hpos]
    rw [hexp2]
    field_simp
    ring

private theorem sample_masked_dkdv_block0 :
    (attentionBackwardRealMasked partialMask sampleQ sampleK sampleV sampleDO sampleLSE 1).dK
        (0, 0, PUnit.unit) = -(Real.exp 1 / (1 + Real.exp 1) ^ 2) ∧
    (attentionBackwardRealMasked partialMask sampleQ sampleK sampleV sampleDO sampleLSE 1).dV
        (0, 0, PUnit.unit) = 1 / (1 + Real.exp 1) := by
  have hpos : 0 < Real.exp 1 + Real.exp 2 := by positivity
  have hexp2 : Real.exp 2 = Real.exp 1 * Real.exp 1 := by
    rw [← Real.exp_add]; norm_num
  have hpos1 : 0 < 1 + Real.exp 1 := by positivity
  have hposE : 0 < Real.exp 1 := Real.exp_pos 1
  constructor <;>
    (norm_num [attentionBackwardRealMasked, dSMasked, rowCorrectionMasked, probabilityMasked,
      probability, dP, StreamingAccumulator.scaledScore, partialMask, sampleQ, sampleK, sampleV,
      sampleDO, sampleLSE, Fin.sum_univ_two, Real.exp_sub, Real.exp_log hpos];
     rw [hexp2]; field_simp)

/-- Non-vacuous nonzero satisfying instance for row 146 on a non-trivial partial,
non-causal mask (`partialMask = [[false, true], [true, true]]`):
both programs complete from physical memory, every permutation of computed events
gives `dQ[0] = 0` (masked) and `dQ[1] = exp 1 / (1 + exp 1)^2 > 0` (nonzero),
owner 0 reads back concrete nonzero `dK[0]` and `dV[0]`, peer 1 preserves both
cells byte-for-byte, and both programs preserve all six input regions. -/
theorem masked_nonzero_instance :
    ∃ runs : (i : GridIndex (tokenGrid 2)) →
        Kernel.ProgramRun (kernel sampleRegions sampleTensors) (tokenGrid 2) sampleState i,
      (∀ sched : Trace, sched.Perm (allEvents runs) →
        sampleState.readMem "dQ" 0 + sched.atomicAddRealSum ("dQ", 0) = 0 ∧
        sampleState.readMem "dQ" 1 + sched.atomicAddRealSum ("dQ", 1) =
          Real.exp 1 / (1 + Real.exp 1) ^ 2 ∧
        0 < sampleState.readMem "dQ" 1 + sched.atomicAddRealSum ("dQ", 1)) ∧
      let owner0 := (runs ((gridEquiv 2).symm 0)).final
      let peer1 := (runs ((gridEquiv 2).symm 1)).final
      owner0.readMem "dK" 0 = -(Real.exp 1 / (1 + Real.exp 1) ^ 2) ∧
      owner0.readMem "dV" 0 = 1 / (1 + Real.exp 1) ∧
      peer1.mem "dK" 0 = sampleState.mem "dK" 0 ∧
      peer1.mem "dV" 0 = sampleState.mem "dV" 0 ∧
      ∀ i, MaskedInputs sampleRegions partialMask sampleTensors (runs i).final := by
  have hdis : sampleRegions.distinct := by
    unfold MaskedRegions.distinct sampleRegions
    decide
  classical
  have h := masked_correct sampleRegions partialMask sampleTensors sampleState
    sample_inputs hdis (fun _ => rfl)
  let runs := fun i => Classical.choice (h.1 i)
  have hruns := h.2 runs
  have hpos : 0 < Real.exp 1 / (1 + Real.exp 1) ^ 2 := by positivity
  have howner := hruns.2.1 ((gridEquiv 2).symm 0) (0, 0, PUnit.unit)
  have hdiff : (gridEquiv 2).symm 1 ≠ (gridEquiv 2).symm 0 :=
    (gridEquiv 2).symm.injective.ne (by decide)
  have hpeer := howner.2.2 ((gridEquiv 2).symm 1) hdiff
  refine ⟨runs, ?_, ?_, ?_, hpeer.1, hpeer.2, hruns.2.2⟩
  · intro sched hperm
    have h0 := hruns.1 sched hperm (0, 0, PUnit.unit)
    have h1 := hruns.1 sched hperm (1, 0, PUnit.unit)
    have h0' : sampleState.readMem "dQ" 0 + sched.atomicAddRealSum ("dQ", 0) = 0 := by
      simpa [sampleRegions, rowOff, Offset.rowMajor2D, Offset.strided, sampleTensors] using
        h0.trans sample_masked_dq_values.1
    have h1' : sampleState.readMem "dQ" 1 + sched.atomicAddRealSum ("dQ", 1) =
        Real.exp 1 / (1 + Real.exp 1) ^ 2 := by
      simpa [sampleRegions, rowOff, Offset.rowMajor2D, Offset.strided, sampleTensors] using
        h1.trans sample_masked_dq_values.2
    exact ⟨h0', h1', h1' ▸ hpos⟩
  · simpa [sampleRegions, blockOff, Offset.rowMajor2D, Offset.strided, sampleTensors,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using
      howner.1.trans sample_masked_dkdv_block0.1
  · simpa [sampleRegions, blockOff, Offset.rowMajor2D, Offset.strided, sampleTensors,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using
      howner.2.1.trans sample_masked_dkdv_block0.2

/-- Negative check 1 for row 146 (dropping the mask): running the exact same
kernel on `unmaskedState` (mask dropped to all-visible) produces
`dQ[0] = -exp (-1) < 0 ≠ 0`, strictly disagreeing with the masked result `0`. -/
theorem dropping_mask_changes_dq :
    ∀ (runsMasked : (i : GridIndex (tokenGrid 2)) →
        Kernel.ProgramRun (kernel sampleRegions sampleTensors) (tokenGrid 2) sampleState i)
      (runsUnmasked : (i : GridIndex (tokenGrid 2)) →
        Kernel.ProgramRun (kernel sampleRegions sampleTensors) (tokenGrid 2) unmaskedState i),
      (allEvents runsUnmasked).atomicAddRealSum ("dQ", 0) = -(Real.exp (-1)) ∧
      (allEvents runsUnmasked).atomicAddRealSum ("dQ", 0) ≠
        (allEvents runsMasked).atomicAddRealSum ("dQ", 0) := by
  intro runsMasked runsUnmasked
  have hM := masked_dq_all_schedules sampleRegions partialMask sampleTensors sampleState
    sample_inputs runsMasked (allEvents runsMasked) (List.Perm.refl _) (0, 0, PUnit.unit)
  have hU := masked_dq_all_schedules sampleRegions (fun _ _ => Bool.true) sampleTensors
    unmaskedState unmasked_inputs runsUnmasked (allEvents runsUnmasked) (List.Perm.refl _)
    (0, 0, PUnit.unit)
  have hM0 : (allEvents runsMasked).atomicAddRealSum ("dQ", 0) = 0 := by
    simpa [sampleRegions, rowOff, Offset.rowMajor2D, Offset.strided, sampleTensors] using
      hM.trans sample_masked_dq_values.1
  have hU0 : (allEvents runsUnmasked).atomicAddRealSum ("dQ", 0) = -(Real.exp (-1)) := by
    have hspec :
        (attentionBackwardRealMasked (fun _ _ => Bool.true) sampleQ sampleK sampleV sampleDO
          sampleLSE 1).dQ (0, 0, PUnit.unit) = -(Real.exp (-1)) := by
      norm_num [attentionBackwardRealMasked, dSMasked, rowCorrectionMasked, probabilityMasked,
        probability, dP, StreamingAccumulator.scaledScore, sampleQ, sampleK, sampleV,
        sampleDO, sampleLSE, Fin.sum_univ_two]
    simpa [sampleRegions, rowOff, Offset.rowMajor2D, Offset.strided, sampleTensors] using
      hU.trans hspec
  refine ⟨hU0, ?_⟩
  rw [hU0, hM0]
  have hne : Real.exp (-1) ≠ 0 := (Real.exp_pos (-1)).ne'
  exact neg_ne_zero.mpr hne

/-- Negative check 2 for row 146 (dropping block 1's atomic trace): with only
block 0's trace, `dQ[1] = -exp 1 / (1 + exp 1)^2 ≠ exp 1 / (1 + exp 1)^2`. -/
theorem masked_skip_last_block
    (runs : (i : GridIndex (tokenGrid 2)) →
      Kernel.ProgramRun (kernel sampleRegions sampleTensors) (tokenGrid 2) sampleState i) :
    (runs ((gridEquiv 2).symm 0)).trace.atomicAddRealSum ("dQ", 1) ≠
      Real.exp 1 / (1 + Real.exp 1) ^ 2 := by
  have h0 := run_trace sampleRegions partialMask sampleTensors sampleState
    ((gridEquiv 2).symm 0) sample_inputs (runs ((gridEquiv 2).symm 0))
  have hsum := events_sum sampleRegions partialMask sampleTensors ((gridEquiv 2).symm 0)
    (1, 0, PUnit.unit)
  have hval : (runs ((gridEquiv 2).symm 0)).trace.atomicAddRealSum ("dQ", 1) =
      -(Real.exp 1 / (1 + Real.exp 1) ^ 2) := by
    rw [h0]
    have hsum' : (events sampleRegions partialMask sampleTensors ((gridEquiv 2).symm 0)).atomicAddRealSum ("dQ", 1) =
        dQBlockContributionMasked (Bk := 1) (numKVBlocks := 2) partialMask
          sampleTensors.q sampleTensors.k sampleTensors.v sampleTensors.dO sampleTensors.lse
          sampleTensors.scale 0 (1, 0, PUnit.unit) := by
      simpa [sampleRegions, rowOff, Offset.rowMajor2D, Offset.strided, tokenOf, gridEquiv] using hsum
    rw [hsum']
    have hpos : 0 < Real.exp 1 + Real.exp 2 := by positivity
    have hexp2 : Real.exp 2 = Real.exp 1 * Real.exp 1 := by
      rw [← Real.exp_add]; norm_num
    have hpos1 : 0 < 1 + Real.exp 1 := by positivity
    have hposE : 0 < Real.exp 1 := Real.exp_pos 1
    norm_num [dQBlockContributionMasked, dSMasked, rowCorrectionMasked, probabilityMasked,
      probability, dP, StreamingAccumulator.scaledScore, StreamingAccumulator.blockIndex,
      partialMask, sampleTensors, sampleQ, sampleK, sampleV, sampleDO, sampleLSE, Fin.sum_univ_one,
      Fin.sum_univ_succ, Real.exp_sub, Real.exp_log hpos]
    rw [hexp2]
    field_simp
  rw [hval]
  have hpos : 0 < Real.exp 1 / (1 + Real.exp 1) ^ 2 := by positivity
  linarith

#axiomsClean trace_and_tail_of_initial
#axiomsClean masked_dq_all_schedules
#axiomsClean masked_correct
#axiomsClean sample_lse_matches_masked_forward
#axiomsClean masked_nonzero_instance
#axiomsClean dropping_mask_changes_dq
#axiomsClean masked_skip_last_block

end VeriTile.Bench.NanoGPT.Attention.MaskedEvents
