import bench.nanogpt.attention.triton.Backward.Events
import VeriTile.Meta.StatementAudit

/-! Non-causal FA-1 backward (rows 144, 158) and generic/masked FA-1 dQ
event-level composition (rows 145, dQ part of 147, 156), with events extracted from the
actual program at each grid index (#790 Q1(b), remaining F1 family).

No `GridLaunchedAtomic`, `hNoOrdinaryWrite`, or `hAtomicContrib` appears in any
statement. Every program's `exec` succeeds, its atomic events are computed from
`Kernel.AtomicTraceStateful`, every permutation `sched` of all programs' events
accumulates the reference `dQ`, and ordinary `dK`/`dV` cells are read back by
their unique owner and preserved byte-for-byte by every other program. -/

namespace VeriTile.Bench.NanoGPT.Attention.NonCausalEvents

open VeriTile.Triton VeriTile.Examples VeriTile.Examples.FA1Backward
open VeriTile.Equiv.AtomicEvents
open VeriTile.Bench.NanoGPT.Attention.CausalEvents (Regions Tensors Inputs rowOff blockOff writes distinct unique_block)
open scoped BigOperators

noncomputable abbrev kernel (r : Regions) (x : Tensors M D B N) : Kernel :=
  (fa1BackwardAtomicDQKernel r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV
    M D B N x.scale).toAlgKernel

noncomputable def events (r : Regions) (x : Tensors M D B N) (i : GridIndex (tokenGrid N)) : Trace :=
  (TileShape.allIndices [M, D]).filterMap fun a => some
    (Stmt.atomicTraceEvent (Kernel.threadIdOf i) r.dQ (rowOff a) .real
      (some (dQBlockContribution x.q x.k x.v x.dO x.lse x.scale (tokenOf i) a)))

/-- The non-causal prefix (29 statements) runs from the actual input cells.
Splitting at its exact length recovers the stateful event sequence from an
ordinary successful `exec`. -/
theorem trace_of_exec (r : Regions) (x : Tensors M D B N) (s final : BlockState)
    (i : GridIndex (tokenGrid N)) (inputs : Inputs r x s)
    (executed : exec (kernel r x) (s.withGridIndex i) = some final) :
    Kernel.AtomicTraceStateful (kernel r x) (Kernel.threadIdOf i) (s.withGridIndex i)
      (events r x i) final := by
  let s₀ := s.withGridIndex i
  let pre := fa1BackwardAtomicDQPreAtomicState r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV
    M D B N x.scale s₀
  have hPrefix : stepStmts ((kernel r x).body.take 29) s₀ = some pre :=
    fa1BackwardAtomicDQPreAtomic_step r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV
      x.q x.k x.v x.dO x.lse x.scale (tokenOf i) s₀
      (withGridIndex_pids_zero s i) inputs.q inputs.k inputs.v inputs.dO inputs.lse
  apply fa1BackwardAtomicDQKernel_statefulTrace_blockContribution_from_inputs
    r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV x.scale _ s₀ final x.q x.k x.v x.dO x.lse
    (tokenOf i) (withGridIndex_pids_zero s i) inputs.q inputs.k inputs.v inputs.dO inputs.lse
  change stepStmts (kernel r x).body s₀ = some final at executed
  rw [← List.take_append_drop 29 (kernel r x).body, stepStmts.append_some hPrefix] at executed
  exact executed

/-- A physical `dK` cell in each positive-width tile gives a completion witness
for the actual full non-causal kernel, independently of the values in `dQ`. -/
theorem completes (r : Regions) (x : Tensors M D B N) (s : BlockState)
    (i : GridIndex (tokenGrid N)) (inputs : Inputs r x s) (apart : r.dK ≠ r.dV)
    (hB : 0 < B) (hD : 0 < D) : Nonempty (Kernel.ProgramRun (kernel r x) (tokenGrid N) s i) := by
  obtain ⟨readback, _⟩ := fa1BackwardAtomicDQKernel_tailStores_readback_from_inputs
    r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV x.scale (s.withGridIndex i)
    x.q x.k x.v x.dO x.lse (tokenOf i) (withGridIndex_pids_zero s i)
    inputs.q inputs.k inputs.v inputs.dO inputs.lse apart
  have observed := readback (⟨0, hB⟩, ⟨0, hD⟩, PUnit.unit)
  cases e : exec (kernel r x) (s.withGridIndex i) with
  | none =>
    simp [kernel] at e
    simp [observeTileAt, e] at observed
  | some final => exact ⟨⟨events r x i, final, trace_of_exec r x s final i inputs e⟩⟩

/-- Each tile has exactly one actual event for the requested row-major `dQ` cell. -/
theorem events_sum (r : Regions) (x : Tensors M D B N) (i : GridIndex (tokenGrid N))
    (a : TileIndex [M, D]) :
    (events r x i).atomicAddRealSum (r.dQ, rowOff a) =
      dQBlockContribution x.q x.k x.v x.dO x.lse x.scale (tokenOf i) a := by
  classical
  let val := dQBlockContribution x.q x.k x.v x.dO x.lse x.scale (tokenOf i)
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

/-- Generic event-level `dQ` composition (replaces vacuous generic `GridLaunchedAtomic`
rows 145, dQ part of 147, 156): given any `ProgramRun` family whose computed traces sum to
each block's `dQ` contribution, every permutation `sched` of `allEvents runs`
accumulates the full reference `dQ`. -/
theorem generic_dq_all_schedules
    {M D B N : Nat} {k : Kernel} {dQReg : RegionName} {s : BlockState}
    (x : Tensors M D B N)
    (runs : (i : GridIndex (tokenGrid N)) → Kernel.ProgramRun k (tokenGrid N) s i)
    (hBlock : ∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [M, D]),
      (runs i).trace.atomicAddRealSum (dQReg, rowOff a) =
        dQBlockContribution x.q x.k x.v x.dO x.lse x.scale (tokenOf i) a)
    (sched : Trace) (order : sched.Perm (allEvents runs)) (a : TileIndex [M, D]) :
    sched.atomicAddRealSum (dQReg, rowOff a) =
      (attentionBackwardReal x.q x.k x.v x.dO x.lse x.scale).dQ a := by
  rw [SumLemmas.atomicAddRealSum_perm order, allEvents_sum,
    ← dQBlockContribution_sum_eq_attentionBackwardReal (Bk := B) (numKVBlocks := N)]
  apply Fintype.sum_equiv (gridEquiv N)
  intro i
  exact hBlock i a

/-- Generic masked event-level `dQ` composition (dQ part of row 147). -/
theorem generic_masked_dq_all_schedules
    {M D B N : Nat} {k : Kernel} {dQReg : RegionName} {s : BlockState}
    (visible : Fin M → Fin (B * N) → Bool)
    (x : Tensors M D B N)
    (runs : (i : GridIndex (tokenGrid N)) → Kernel.ProgramRun k (tokenGrid N) s i)
    (hBlock : ∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [M, D]),
      (runs i).trace.atomicAddRealSum (dQReg, rowOff a) =
        dQBlockContributionMasked visible x.q x.k x.v x.dO x.lse x.scale (tokenOf i) a)
    (sched : Trace) (order : sched.Perm (allEvents runs)) (a : TileIndex [M, D]) :
    sched.atomicAddRealSum (dQReg, rowOff a) =
      (attentionBackwardRealMasked visible x.q x.k x.v x.dO x.lse x.scale).dQ a := by
  rw [SumLemmas.atomicAddRealSum_perm order, allEvents_sum,
    ← dQBlockContributionMasked_sum_eq_attentionBackwardRealMasked (Bk := B) (numKVBlocks := N)]
  apply Fintype.sum_equiv (gridEquiv N)
  intro i
  exact hBlock i a

/-- Generic causal event-level `dQ` composition (row 156). -/
theorem generic_causal_dq_all_schedules
    {M D B N : Nat} {k : Kernel} {dQReg : RegionName} {s : BlockState}
    (x : Tensors M D B N)
    (runs : (i : GridIndex (tokenGrid N)) → Kernel.ProgramRun k (tokenGrid N) s i)
    (hBlock : ∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [M, D]),
      (runs i).trace.atomicAddRealSum (dQReg, rowOff a) =
        dQBlockContributionCausal x.q x.k x.v x.dO x.lse x.scale (tokenOf i) a)
    (sched : Trace) (order : sched.Perm (allEvents runs)) (a : TileIndex [M, D]) :
    sched.atomicAddRealSum (dQReg, rowOff a) =
      (attentionBackwardRealCausal x.q x.k x.v x.dO x.lse x.scale).dQ a := by
  rw [SumLemmas.atomicAddRealSum_perm order, allEvents_sum,
    ← dQBlockContributionCausal_sum_eq_attentionBackwardRealCausal (Bk := B) (numKVBlocks := N)]
  apply Fintype.sum_equiv (gridEquiv N)
  intro i
  exact hBlock i a

/-- Every permutation of the actual non-causal grid's events accumulates the
non-causal `dQ` specification at every output cell (row 144). -/
theorem dq_all_schedules (r : Regions) (x : Tensors M D B N) (s : BlockState)
    (inputs : Inputs r x s) (runs : (i : GridIndex (tokenGrid N)) →
      Kernel.ProgramRun (kernel r x) (tokenGrid N) s i)
    (sched : Trace) (order : sched.Perm (allEvents runs)) (a : TileIndex [M, D]) :
    sched.atomicAddRealSum (r.dQ, rowOff a) =
      (attentionBackwardReal x.q x.k x.v x.dO x.lse x.scale).dQ a :=
  generic_dq_all_schedules x runs (fun i a => by rw [run_trace r x s i inputs, events_sum])
    sched order a

private def keeps (n : RegName) : Stmt → Bool
  | .assign _ _ target _ => target != n
  | _ => Bool.false

private theorem kept_regs {n : RegName} {body : List Stmt} {s t : BlockState} {d sh}
    (held : body.all (keeps n) = Bool.true) (run : stepStmts body s = some t) :
    t.regs d sh n = s.regs d sh n := by
  induction body generalizing s with
  | nil => simp at run; subst t; rfl
  | cons st tail ih =>
    obtain ⟨mid, first, rest⟩ := TraceProofs.cons_inv run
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
    (run : stepStmts ((kernel r x).body.take 29) (s.withGridIndex i) = some t) :
    let target := (⟨Offset.rowMajor2D (rows := B) (cols := D) ((tokenOf i).val * B * D) D⟩ : Tile .nat [B, D])
    t.regs .nat [B, D] "k_block_ptrs" = some target ∧
    t.regs .nat [B, D] "v_block_ptrs" = some target := by
  let body := (kernel r x).body.take 29
  change stepStmts body _ = _ at run
  rw [← List.take_append_drop 9 body, stepStmts.append_some_iff] at run
  obtain ⟨mid, early, late⟩ := run
  rw [kept_regs (s := mid) (body := body.drop 9) (by rfl) late (n := "k_block_ptrs"),
      kept_regs (s := mid) (body := body.drop 9) (by rfl) late (n := "v_block_ptrs")]
  simp [body, kernel, fa1BackwardAtomicDQKernel, stepStmts, stepStmt] at early
  repeat unfold evalOp at early
  simp [Option.bind, NumericDType.add, NumericDType.mul, Tile.expandDim, Tile.bop, TileShape.dropInsertedIndex] at early
  subst mid
  simp [Tile.vec, -Tile.scalar_eta, Tile.scalar, Offset.rowMajor2D, Offset.strided]
  funext a
  obtain ⟨j, d, ⟨⟩⟩ := a
  simp [tokenOf]
  ring

theorem write_frame (r : Regions) (x : Tensors M D B N) (s : BlockState)
    (i : GridIndex (tokenGrid N)) (run : Kernel.ProgramRun (kernel r x) (tokenGrid N) s i) :
    BlockState.WriteWithin (writes r B D (tokenOf i).val) (s.withGridIndex i) run.final := by
  have hRun := run.h_exec
  change stepStmts (kernel r x).body _ = _ at hRun
  rw [← List.take_append_drop 29 (kernel r x).body, stepStmts.append_some_iff] at hRun
  obtain ⟨pre, early, tail⟩ := hRun
  have frame₀ := storeFree_stepStmts_mem _ _ _
    (by simp [kernel, fa1BackwardAtomicDQKernel, storeFree]) early
  have ⟨kptr, vptr⟩ := destination_registers r x s pre i early
  rw [show ((kernel r x).body.drop 29) = _ from
    fa1BackwardAtomicDQKernel_drop29 r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV M D B N x.scale] at tail
  obtain ⟨s1, atomic, tail⟩ := TraceProofs.cons_inv tail
  obtain ⟨s2, storeK, tail⟩ := TraceProofs.cons_inv tail
  obtain ⟨s3, storeV, done⟩ := TraceProofs.cons_inv tail
  simp at done
  subst s3
  let P := writes r B D (tokenOf i).val
  have frameQ : BlockState.WriteWithin P pre s1 :=
    stepStmt_atomicAdd_writeWithin atomic (fun _ _ _ => Or.inl rfl)
  have k₁ := (stepStmt_atomicAdd_regs .real atomic .nat [B, D] "k_block_ptrs").trans kptr
  have v₁ := (stepStmt_atomicAdd_regs .real atomic .nat [B, D] "v_block_ptrs").trans vptr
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

theorem other_owner_preserves (r : Regions) (x : Tensors M D B N) (s : BlockState)
    (i : GridIndex (tokenGrid N)) (run : Kernel.ProgramRun (kernel r x) (tokenGrid N) s i)
    (owner : Fin N) (a : TileIndex [B, D]) (different : tokenOf i ≠ owner)
    (region : RegionName) (apart : region ≠ r.dQ) :
    run.final.mem region (blockOff B D owner.val a) = s.mem region (blockOff B D owner.val a) := by
  apply Eq.symm
  apply write_frame r x s i run
  rintro (atomic | ⟨_, b, same⟩)
  · exact apart atomic
  · exact different (Fin.ext (unique_block a b same).symm)

theorem owner_reads (r : Regions) (x : Tensors M D B N) (s : BlockState)
    (i : GridIndex (tokenGrid N)) (inputs : Inputs r x s) (apart : r.dK ≠ r.dV)
    (run : Kernel.ProgramRun (kernel r x) (tokenGrid N) s i) (a : TileIndex [B, D]) :
    let block := tokenOf i
    let address := blockOff B D block.val a
    let global := (StreamingAccumulator.blockIndex B N block.val block.isLt a.1, a.2.1, PUnit.unit)
    let bw := attentionBackwardReal x.q x.k x.v x.dO x.lse x.scale
    run.final.readMem r.dK address = bw.dK global ∧ run.final.readMem r.dV address = bw.dV global := by
  have ⟨hk, hv⟩ := fa1BackwardAtomicDQKernel_tailStores_readback_from_inputs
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

/-- Public non-causal FA-1 backward statement for rows 144/158 (and FA-2 aliases
rows 91/92). Each PID completes, every permutation of computed events sums to
`attentionBackwardReal.dQ`, each `dK`/`dV` cell is observed in its owner and
preserved byte-for-byte by all other programs, and every program preserves all
five physical input tensors. -/
theorem noncausal_correct (r : Regions) (x : Tensors M D B N) (s : BlockState)
    (inputs : Inputs r x s) (apart : distinct r) (hB : 0 < B) (hD : 0 < D)
    (zero : ∀ a : TileIndex [M, D], s.readMem r.dQ (rowOff a) = 0) :
    (∀ i : GridIndex (tokenGrid N), Nonempty (Kernel.ProgramRun (kernel r x) (tokenGrid N) s i)) ∧
    ∀ runs : (i : GridIndex (tokenGrid N)) → Kernel.ProgramRun (kernel r x) (tokenGrid N) s i,
      let bw := attentionBackwardReal x.q x.k x.v x.dO x.lse x.scale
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

/-- Concrete-kernel specialization of generic masked event-level `dQ` composition
to `fa1BackwardAtomicDQKernel` (row 146). When `visible = fun _ _ => true`,
`fa1_allVisible_masked_dq_all_schedules` below discharges `hBlock` directly from
physical inputs with zero trace assumption. -/
theorem fa1_masked_dq_all_schedules
    {M D B N : Nat} (r : Regions) (visible : Fin M → Fin (B * N) → Bool)
    (x : Tensors M D B N) (s : BlockState)
    (runs : (i : GridIndex (tokenGrid N)) → Kernel.ProgramRun (kernel r x) (tokenGrid N) s i)
    (hBlock : ∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [M, D]),
      (runs i).trace.atomicAddRealSum (r.dQ, rowOff a) =
        dQBlockContributionMasked visible x.q x.k x.v x.dO x.lse x.scale (tokenOf i) a)
    (sched : Trace) (order : sched.Perm (allEvents runs)) (a : TileIndex [M, D]) :
    sched.atomicAddRealSum (r.dQ, rowOff a) =
      (attentionBackwardRealMasked visible x.q x.k x.v x.dO x.lse x.scale).dQ a :=
  generic_masked_dq_all_schedules visible x runs hBlock sched order a

/-- Discharged all-visible instance of row 146 on `fa1BackwardAtomicDQKernel`:
no `hBlock` hypothesis is needed because `trace_of_exec` extracts the exact
block contributions from physical inputs. -/
theorem fa1_allVisible_masked_dq_all_schedules
    {M D B N : Nat} (r : Regions) (x : Tensors M D B N) (s : BlockState)
    (inputs : Inputs r x s)
    (runs : (i : GridIndex (tokenGrid N)) → Kernel.ProgramRun (kernel r x) (tokenGrid N) s i)
    (sched : Trace) (order : sched.Perm (allEvents runs)) (a : TileIndex [M, D]) :
    sched.atomicAddRealSum (r.dQ, rowOff a) =
      (attentionBackwardRealMasked (fun _ _ => Bool.true) x.q x.k x.v x.dO x.lse x.scale).dQ a := by
  have hspec : (attentionBackwardRealMasked (fun _ _ => Bool.true) x.q x.k x.v x.dO x.lse x.scale).dQ a =
      (attentionBackwardReal x.q x.k x.v x.dO x.lse x.scale).dQ a := by
    simp [attentionBackwardRealMasked, attentionBackwardReal, dSMasked, dS,
      rowCorrectionMasked, rowCorrection, probabilityMasked, probability]
  rw [hspec]
  exact dq_all_schedules r x s inputs runs sched order a

/-- Full generic event-level arbitrary-mask backward composition (both `dQ` and
`dK`/`dV` halves of row 147), replacing `gridLaunchedAtomic_masked_backward_correct`
without `GridLaunchedAtomic` or `hNoOrdinaryWrite`. -/
theorem generic_masked_backward_all_schedules
    {M D B N : Nat} {k : Kernel} {dQReg dKReg dVReg : RegionName} {s : BlockState}
    (visible : Fin M → Fin (B * N) → Bool)
    (x : Tensors M D B N)
    (runs : (i : GridIndex (tokenGrid N)) → Kernel.ProgramRun k (tokenGrid N) s i)
    (zero : ∀ a : TileIndex [M, D], s.readMem dQReg (rowOff a) = 0)
    (hBlock : ∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [M, D]),
      (runs i).trace.atomicAddRealSum (dQReg, rowOff a) =
        dQBlockContributionMasked visible x.q x.k x.v x.dO x.lse x.scale (tokenOf i) a)
    (hDKBlock : ∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, D]),
      let b := tokenOf i
      (runs i).final.readMem dKReg (blockOff B D b.val a) =
        (attentionBackwardRealMasked visible x.q x.k x.v x.dO x.lse x.scale).dK
          (StreamingAccumulator.blockIndex B N b.val b.isLt a.1, a.2.1, PUnit.unit))
    (hDVBlock : ∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, D]),
      let b := tokenOf i
      (runs i).final.readMem dVReg (blockOff B D b.val a) =
        (attentionBackwardRealMasked visible x.q x.k x.v x.dO x.lse x.scale).dV
          (StreamingAccumulator.blockIndex B N b.val b.isLt a.1, a.2.1, PUnit.unit))
    (hPreserve : ∀ (i j : GridIndex (tokenGrid N)) (a : TileIndex [B, D]), j ≠ i →
      let b := tokenOf i
      let addr := blockOff B D b.val a
      (runs j).final.mem dKReg addr = s.mem dKReg addr ∧
      (runs j).final.mem dVReg addr = s.mem dVReg addr) :
    let bw := attentionBackwardRealMasked visible x.q x.k x.v x.dO x.lse x.scale
    (∀ sched : Trace, sched.Perm (allEvents runs) → ∀ a : TileIndex [M, D],
      s.readMem dQReg (rowOff a) + sched.atomicAddRealSum (dQReg, rowOff a) = bw.dQ a) ∧
    (∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, D]),
      let b := tokenOf i
      let addr := blockOff B D b.val a
      let row := StreamingAccumulator.blockIndex B N b.val b.isLt a.1
      (runs i).final.readMem dKReg addr = bw.dK (row, a.2.1, PUnit.unit) ∧
      (runs i).final.readMem dVReg addr = bw.dV (row, a.2.1, PUnit.unit) ∧
      ∀ j : GridIndex (tokenGrid N), j ≠ i →
        (runs j).final.mem dKReg addr = s.mem dKReg addr ∧
        (runs j).final.mem dVReg addr = s.mem dVReg addr) := by
  refine ⟨fun sched order a => ?_, fun i a => ⟨hDKBlock i a, hDVBlock i a, fun j hne => hPreserve i j a hne⟩⟩
  rw [zero a, zero_add]
  exact generic_masked_dq_all_schedules visible x runs hBlock sched order a

#axiomsClean generic_dq_all_schedules
#axiomsClean generic_masked_dq_all_schedules
#axiomsClean generic_masked_backward_all_schedules
#axiomsClean generic_causal_dq_all_schedules
#axiomsClean fa1_masked_dq_all_schedules
#axiomsClean fa1_allVisible_masked_dq_all_schedules
#axiomsClean noncausal_correct
#axiomsClean destination_registers
#axiomsClean write_frame
#axiomsClean dq_all_schedules

end VeriTile.Bench.NanoGPT.Attention.NonCausalEvents
