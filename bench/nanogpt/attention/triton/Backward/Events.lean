import VeriTile.Examples.FlashAttention1.Backward
import VeriTile.Equiv.AtomicEvents
import VeriTile.Triton.Memory.TraceProofs
import VeriTile.Triton.Memory.Frame.Stmt
import VeriTile.Meta.StatementAudit

/-! Causal FA-1 backward, with events extracted from the actual program at
each grid index. The grid has one program per key/value block. -/

namespace VeriTile.Bench.NanoGPT.Attention.CausalEvents

open VeriTile.Triton VeriTile.Examples VeriTile.Examples.FA1Backward
open VeriTile.Equiv.AtomicEvents
open scoped BigOperators

structure Regions where
  q : RegionName
  k : RegionName
  v : RegionName
  dO : RegionName
  lse : RegionName
  dQ : RegionName
  dK : RegionName
  dV : RegionName

structure Tensors (M D B N : Nat) where
  q : TileIndex [M, D] → ℝ
  k : TileIndex [B * N, D] → ℝ
  v : TileIndex [B * N, D] → ℝ
  dO : TileIndex [M, D] → ℝ
  lse : Fin M → ℝ
  scale : ℝ

abbrev rowOff {M D : Nat} := Offset.rowMajor2D (rows := M) (cols := D) 0 D

structure Inputs (r : Regions) (x : Tensors M D B N) (s : BlockState) : Prop where
  q : InputAt s r.q rowOff x.q
  k : InputAt s r.k rowOff x.k
  v : InputAt s r.v rowOff x.v
  dO : InputAt s r.dO rowOff x.dO
  lse : InputAt (shape := [M]) s r.lse (fun i => i.1.val) (fun i => x.lse i.1)

noncomputable abbrev kernel (r : Regions) (x : Tensors M D B N) : Kernel :=
  (fa1BackwardAtomicDQCausalKernel r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV
    M D B N x.scale).toAlgKernel

noncomputable def events (r : Regions) (x : Tensors M D B N) (i : GridIndex (tokenGrid N)) : Trace :=
  (TileShape.allIndices [M, D]).filterMap fun a => some
    (Stmt.atomicTraceEvent (Kernel.threadIdOf i) r.dQ (rowOff a) .real
      (some (dQBlockContributionCausal x.q x.k x.v x.dO x.lse x.scale (tokenOf i) a)))

/-- The causal prefix runs from the actual input cells. Splitting at its exact
length recovers the stateful event sequence from an ordinary successful exec. -/
theorem trace_of_exec (r : Regions) (x : Tensors M D B N) (s final : BlockState)
    (i : GridIndex (tokenGrid N)) (inputs : Inputs r x s)
    (executed : exec (kernel r x) (s.withGridIndex i) = some final) :
    Kernel.AtomicTraceStateful (kernel r x) (Kernel.threadIdOf i) (s.withGridIndex i)
      (events r x i) final := by
  let s₀ := s.withGridIndex i
  let pre := fa1BackwardAtomicDQCausalPreAtomicState r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV
    M D B N x.scale s₀
  have hPrefix : stepStmts ((kernel r x).body.take 33) s₀ = some pre :=
    fa1BackwardAtomicDQCausalPreAtomic_step r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV
      x.q x.k x.v x.dO x.lse x.scale (tokenOf i) s₀
      (withGridIndex_pids_zero s i) inputs.q inputs.k inputs.v inputs.dO inputs.lse
  apply fa1BackwardAtomicDQCausalKernel_statefulTrace_blockContribution_from_inputs
    r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV x.scale _ s₀ final x.q x.k x.v x.dO x.lse
    (tokenOf i) (withGridIndex_pids_zero s i) inputs.q inputs.k inputs.v inputs.dO inputs.lse
  change stepStmts (kernel r x).body s₀ = some final at executed
  rw [← List.take_append_drop 33 (kernel r x).body, stepStmts.append_some hPrefix] at executed
  exact executed

/-- A physical dK cell in each positive-width tile gives a completion witness
for the actual full kernel, independently of the values present in dQ. -/
theorem completes (r : Regions) (x : Tensors M D B N) (s : BlockState)
    (i : GridIndex (tokenGrid N)) (inputs : Inputs r x s) (apart : r.dK ≠ r.dV)
    (hB : 0 < B) (hD : 0 < D) : Nonempty (Kernel.ProgramRun (kernel r x) (tokenGrid N) s i) := by
  obtain ⟨readback, _⟩ := fa1BackwardAtomicDQCausalKernel_tailStores_readback_from_inputs
    r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV x.scale (s.withGridIndex i)
    x.q x.k x.v x.dO x.lse (tokenOf i) (withGridIndex_pids_zero s i)
    inputs.q inputs.k inputs.v inputs.dO inputs.lse apart
  have observed := readback (⟨0, hB⟩, ⟨0, hD⟩, PUnit.unit)
  cases e : exec (kernel r x) (s.withGridIndex i) with
  | none =>
    simp [kernel] at e
    simp [observeTileAt, e] at observed
  | some final => exact ⟨⟨events r x i, final, trace_of_exec r x s final i inputs e⟩⟩


/-- Each tile has exactly one actual event for the requested row-major dQ cell. -/
theorem events_sum (r : Regions) (x : Tensors M D B N) (i : GridIndex (tokenGrid N))
    (a : TileIndex [M, D]) :
    (events r x i).atomicAddRealSum (r.dQ, rowOff a) =
      dQBlockContributionCausal x.q x.k x.v x.dO x.lse x.scale (tokenOf i) a := by
  classical
  let val := dQBlockContributionCausal x.q x.k x.v x.dO x.lse x.scale (tokenOf i)
  let ev := fun b => Stmt.atomicTraceEvent (Kernel.threadIdOf i) r.dQ (rowOff b) .real (some (val b))
  have inj : Function.Injective (rowOff (M := M) (D := D)) :=
    Offset.rowMajor2D_inj 0 D (le_refl D)
  have h := SumLemmas.atomicAddRealSum_filterMap (TileShape.allIndices [M, D])
    (fun _ => True) ev (r.dQ, rowOff a)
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

theorem run_trace (r : Regions) (x : Tensors M D B N) (s : BlockState)
    (i : GridIndex (tokenGrid N)) (inputs : Inputs r x s)
    (run : Kernel.ProgramRun (kernel r x) (tokenGrid N) s i) : run.trace = events r x i := by
  have actual := trace_of_exec r x s run.final i inputs run.h_exec
  have equal := run.h_trace.symm.trans actual
  exact congrArg Prod.fst (Option.some.inj equal)

/-- Every permutation of the actual grid's events accumulates the causal
dQ specification, at every output cell. -/
theorem dq_all_schedules (r : Regions) (x : Tensors M D B N) (s : BlockState)
    (inputs : Inputs r x s) (runs : (i : GridIndex (tokenGrid N)) →
      Kernel.ProgramRun (kernel r x) (tokenGrid N) s i)
    (sched : Trace) (order : sched.Perm (allEvents runs)) (a : TileIndex [M, D]) :
    sched.atomicAddRealSum (r.dQ, rowOff a) =
      (attentionBackwardRealCausal x.q x.k x.v x.dO x.lse x.scale).dQ a := by
  rw [SumLemmas.atomicAddRealSum_perm order, allEvents_sum,
    ← dQBlockContributionCausal_sum_eq_attentionBackwardRealCausal (Bk := B) (numKVBlocks := N)]
  apply Fintype.sum_equiv (gridEquiv N)
  intro i
  rw [run_trace r x s i inputs, events_sum]
  rfl


private def keeps (n : RegName) : Stmt → Bool
  | .assign _ _ target _ => target != n
  | _ => Bool.false

private theorem kept_regs {n : RegName} {body : List Stmt} {s t : BlockState} {d sh}
    (held : body.all (keeps n) = Bool.true) (run : stepStmts body s = some t) :
    t.regs d sh n = s.regs d sh n := by
  induction body generalizing s with
  | nil => simp at run; subst t; rfl
  | cons st tail ih =>
    obtain ⟨mid,first,rest⟩ := TraceProofs.cons_inv run
    simp only [List.all_cons, Bool.and_eq_true] at held
    rw [ih held.2 rest]
    cases st <;> simp_all [keeps]
    obtain ⟨_, _, rfl⟩ := TraceProofs.assign_inv first
    apply BlockState.setReg_ne_name
    grind

/-- The two ordinary stores consume the actual pointer registers. Only the
first nine assignments bind those names; later numerical operations preserve them. -/
theorem destination_registers (r : Regions) (x : Tensors M D B N)
    (s t : BlockState) (i : GridIndex (tokenGrid N))
    (run : stepStmts ((kernel r x).body.take 33) (s.withGridIndex i) = some t) :
    let target := (⟨Offset.rowMajor2D (rows := B) (cols := D) ((tokenOf i).val * B * D) D⟩ : Tile .nat [B,D])
    t.regs .nat [B,D] "k_block_ptrs" = some target ∧
    t.regs .nat [B,D] "v_block_ptrs" = some target := by
  let body := (kernel r x).body.take 33
  change stepStmts body _ = _ at run
  rw [← List.take_append_drop 9 body, stepStmts.append_some_iff] at run
  obtain ⟨mid,early,late⟩ := run
  rw [kept_regs (s := mid) (body := body.drop 9) (by rfl) late (n := "k_block_ptrs"),
      kept_regs (s := mid) (body := body.drop 9) (by rfl) late (n := "v_block_ptrs")]
  simp [body, kernel, fa1BackwardAtomicDQCausalKernel, stepStmts, stepStmt] at early
  repeat unfold evalOp at early
  simp [Option.bind, NumericDType.add, NumericDType.mul, Tile.expandDim, Tile.bop, TileShape.dropInsertedIndex] at early
  subst mid
  simp [Tile.vec, -Tile.scalar_eta, Tile.scalar, Offset.rowMajor2D, Offset.strided]
  funext a
  obtain ⟨j, d, ⟨⟩⟩ := a
  simp [tokenOf]
  ring


abbrev blockOff (B D block : Nat) :=
  Offset.rowMajor2D (rows := B) (cols := D) (block * B * D) D

/-- A change outside dQ must be in this program's ordinary dK/dV output slice. -/
def writes (r : Regions) (B D block : Nat) (cell : MemCellAddr) : Prop :=
  cell.1 = r.dQ ∨ ((cell.1 = r.dK ∨ cell.1 = r.dV) ∧
    ∃ j : TileIndex [B, D], cell.2 = blockOff B D block j)

theorem write_frame (r : Regions) (x : Tensors M D B N) (s : BlockState)
    (i : GridIndex (tokenGrid N)) (run : Kernel.ProgramRun (kernel r x) (tokenGrid N) s i) :
    BlockState.WriteWithin (writes r B D (tokenOf i).val) (s.withGridIndex i) run.final := by
  have hRun := run.h_exec
  change stepStmts (kernel r x).body _ = _ at hRun
  rw [← List.take_append_drop 33 (kernel r x).body, stepStmts.append_some_iff] at hRun
  obtain ⟨pre, early, tail⟩ := hRun
  have frame₀ := storeFree_stepStmts_mem _ _ _
    (by simp [kernel, fa1BackwardAtomicDQCausalKernel, storeFree]) early
  have ⟨kptr, vptr⟩ := destination_registers r x s pre i early
  rw [show ((kernel r x).body.drop 33) = _ from
    fa1BackwardAtomicDQCausalKernel_drop33 r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV M D B N x.scale] at tail
  obtain ⟨s1, atomic, tail⟩ := TraceProofs.cons_inv tail
  obtain ⟨s2, storeK, tail⟩ := TraceProofs.cons_inv tail
  obtain ⟨s3, storeV, done⟩ := TraceProofs.cons_inv tail
  simp at done
  subst s3
  let P := writes r B D (tokenOf i).val
  have frameQ : BlockState.WriteWithin P pre s1 :=
    stepStmt_atomicAdd_writeWithin atomic (fun _ _ _ => Or.inl rfl)
  have k₁ := (stepStmt_atomicAdd_regs .real atomic .nat [B,D] "k_block_ptrs").trans kptr
  have v₁ := (stepStmt_atomicAdd_regs .real atomic .nat [B,D] "v_block_ptrs").trans vptr
  have v₂ := TraceProofs.store_regs _ _ _ _ _ storeK
  have frameK : BlockState.WriteWithin P s1 s2 := by
    apply stepStmt_store_writeWithin storeK
    intro offsets off j
    simp only [evalOp] at off
    rw [k₁] at off
    cases off
    exact Or.inr ⟨Or.inl rfl, j, rfl⟩
  have frameV : BlockState.WriteWithin P s2 run.final := by
    apply stepStmt_store_writeWithin storeV
    intro offsets off j
    simp only [evalOp] at off
    rw [v₂, v₁] at off
    cases off
    exact Or.inr ⟨Or.inr rfl, j, rfl⟩
  intro region offset outside
  rw [← frame₀]
  exact BlockState.writeWithin_trans frameQ (BlockState.writeWithin_trans frameK frameV) _ _ outside


private theorem block_bounds (j : TileIndex [B,D]) (b : Nat) :
    b * (B * D) ≤ blockOff B D b j ∧ blockOff B D b j < (b+1) * (B * D) := by
  obtain ⟨row, col, ⟨⟩⟩ := j
  have hWithin : row.val * D + col.val < B * D := calc
    _ < row.val * D + D := Nat.add_lt_add_left col.isLt _
    _ = (row.val + 1) * D := by ring
    _ ≤ B * D := Nat.mul_le_mul_right _ row.isLt
  simp [blockOff, Offset.rowMajor2D, Offset.strided, Nat.add_mul, Nat.mul_assoc]
  omega

theorem unique_block {i j : Nat} (a b : TileIndex [B,D])
    (same : blockOff B D i a = blockOff B D j b) : i = j := by
  have hi := block_bounds a i
  have hj := block_bounds b j
  rcases lt_trichotomy i j with lt | eq | gt
  · have := Nat.mul_le_mul_right (B*D) (show i+1 ≤ j from lt)
    omega
  · exact eq
  · have := Nat.mul_le_mul_right (B*D) (show j+1 ≤ i from gt)
    omega

/-- Every other program leaves this physical dK/dV cell untouched, including
its dtype and validity. It has a different key/value block. -/
theorem other_owner_preserves (r : Regions) (x : Tensors M D B N) (s : BlockState)
    (i : GridIndex (tokenGrid N)) (run : Kernel.ProgramRun (kernel r x) (tokenGrid N) s i)
    (owner : Fin N) (a : TileIndex [B,D]) (different : tokenOf i ≠ owner)
    (region : RegionName) (apart : region ≠ r.dQ) :
    run.final.mem region (blockOff B D owner.val a) = s.mem region (blockOff B D owner.val a) := by
  apply Eq.symm
  apply write_frame r x s i run
  rintro (atomic | ⟨_, b, same⟩)
  · exact apart atomic
  · exact different (Fin.ext (unique_block a b same).symm)

/-- The unique owner reads back the reference dK and dV values from its
actual final memory. The corresponding cell in every other run is framed. -/
theorem owner_reads (r : Regions) (x : Tensors M D B N) (s : BlockState)
    (i : GridIndex (tokenGrid N)) (inputs : Inputs r x s) (apart : r.dK ≠ r.dV)
    (run : Kernel.ProgramRun (kernel r x) (tokenGrid N) s i) (a : TileIndex [B,D]) :
    let block := tokenOf i
    let address := blockOff B D block.val a
    let global := (StreamingAccumulator.blockIndex B N block.val block.isLt a.1, a.2.1, PUnit.unit)
    let bw := attentionBackwardRealCausal x.q x.k x.v x.dO x.lse x.scale
    run.final.readMem r.dK address = bw.dK global ∧ run.final.readMem r.dV address = bw.dV global := by
  have ⟨hk, hv⟩ := fa1BackwardAtomicDQCausalKernel_tailStores_readback_from_inputs
    r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV x.scale (s.withGridIndex i)
    x.q x.k x.v x.dO x.lse (tokenOf i) (withGridIndex_pids_zero s i)
    inputs.q inputs.k inputs.v inputs.dO inputs.lse apart
  have e := run.h_exec
  unfold kernel at e
  have k := hk a
  have v := hv a
  rw [e] at k v
  exact ⟨Option.some.inj k, Option.some.inj v⟩


private theorem input_unchanged (r : Regions) (x : Tensors M D B N) (s : BlockState)
    (i : GridIndex (tokenGrid N)) (run : Kernel.ProgramRun (kernel r x) (tokenGrid N) s i)
    (region : RegionName) (outside : region ∉ [r.dQ, r.dK, r.dV]) (offset : Nat) :
    run.final.readMem region offset = s.readMem region offset := by
  have eq := write_frame r x s i run region offset (by
    rintro (eq | ⟨eq | eq, _⟩) <;> simp_all)
  unfold BlockState.readMem
  rw [← eq]
  rfl

abbrev distinct (r : Regions) := [r.q, r.k, r.v, r.dO, r.lse, r.dQ, r.dK, r.dV].Nodup

/-- Other programs can change their own outputs while all five tensors used
to compute the next program's payload remain the original physical inputs. -/
theorem preserves_inputs (r : Regions) (x : Tensors M D B N) (s : BlockState)
    (i : GridIndex (tokenGrid N)) (run : Kernel.ProgramRun (kernel r x) (tokenGrid N) s i)
    (inputs : Inputs r x s) (apart : distinct r) : Inputs r x run.final := by
  simp [distinct] at apart
  constructor <;> intro a
  · rw [input_unchanged r x s i run r.q (by simp_all)]; exact inputs.q a
  · rw [input_unchanged r x s i run r.k (by simp_all)]; exact inputs.k a
  · rw [input_unchanged r x s i run r.v (by simp_all)]; exact inputs.v a
  · rw [input_unchanged r x s i run r.dO (by simp_all)]; exact inputs.dO a
  · rw [input_unchanged r x s i run r.lse (by simp_all)]; exact inputs.lse a

/-- Public causal FA-1 backward statement for rows 157/159. Each PID completes.
The scheduled dQ observations use the computed payloads in every permutation.
The ordinary dK/dV cells are observed in their owner and preserved byte-for-byte
by all other programs. Every program preserves the five physical input tensors. -/
theorem causal_correct (r : Regions) (x : Tensors M D B N) (s : BlockState)
    (inputs : Inputs r x s) (apart : distinct r) (hB : 0 < B) (hD : 0 < D)
    (zero : ∀ a : TileIndex [M,D], s.readMem r.dQ (rowOff a) = 0) :
    (∀ i : GridIndex (tokenGrid N), Nonempty (Kernel.ProgramRun (kernel r x) (tokenGrid N) s i)) ∧
    ∀ runs : (i : GridIndex (tokenGrid N)) → Kernel.ProgramRun (kernel r x) (tokenGrid N) s i,
      let bw := attentionBackwardRealCausal x.q x.k x.v x.dO x.lse x.scale
      (∀ sched : Trace, sched.Perm (allEvents runs) → ∀ a : TileIndex [M,D],
        s.readMem r.dQ (rowOff a) + sched.atomicAddRealSum (r.dQ, rowOff a) = bw.dQ a) ∧
      (∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B,D]),
        let b := tokenOf i
        let addr := blockOff B D b.val a
        let row := StreamingAccumulator.blockIndex B N b.val b.isLt a.1
        (runs i).final.readMem r.dK addr = bw.dK (row, a.2.1, PUnit.unit) ∧
        (runs i).final.readMem r.dV addr = bw.dV (row, a.2.1, PUnit.unit) ∧
        ∀ j : GridIndex (tokenGrid N), j ≠ i →
          (runs j).final.mem r.dK addr = s.mem r.dK addr ∧
          (runs j).final.mem r.dV addr = s.mem r.dV addr) ∧
      (∀ i, Inputs r x (runs i).final) := by
  have kv : r.dK ≠ r.dV := by simp [distinct] at apart; grind
  refine ⟨fun i => completes r x s i inputs kv hB hD, fun runs => ⟨?_, ?_, ?_⟩⟩
  · intro sched order a
    rw [zero, zero_add]
    exact dq_all_schedules r x s inputs runs sched order a
  · intro i a
    have ⟨k, v⟩ := owner_reads r x s i inputs kv (runs i) a
    refine ⟨k, v, fun j other => ?_⟩
    have diff : tokenOf j ≠ tokenOf i := fun e => other ((gridEquiv N).injective e)
    simp [distinct] at apart
    exact ⟨other_owner_preserves r x s j (runs j) (tokenOf i) a diff r.dK (by grind),
      other_owner_preserves r x s j (runs j) (tokenOf i) a diff r.dV (by grind)⟩
  · exact fun i => preserves_inputs r x s i (runs i) inputs apart

#axiomsClean causal_correct
#axiomsClean destination_registers
#axiomsClean write_frame
#axiomsClean dq_all_schedules

end VeriTile.Bench.NanoGPT.Attention.CausalEvents
