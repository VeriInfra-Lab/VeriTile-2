import VeriTile.Triton
import VeriTile.Triton.Memory.Locality
import VeriTile.Triton.Memory.TraceProofs
import VeriTile.Triton.KernelLemmas
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import bench.tritonbench_g.fast_layernorm.Kernels
import bench.tritonbench_g.fast_rms_layernorm.Kernels
import bench.tritonbench_g.fused_layernorm_triton.Kernels
import bench.tritonbench_g.layer_norm_fwd.Kernels
import bench.tritonbench_g.layer_norm_liger.Kernels
import bench.tritonbench_g.layer_norm_ops.Kernels
import bench.tritonbench_g.layer_norm_triton.Kernels
import bench.tritonbench_g.layer_norm_welfold.Kernels
import bench.tritonbench_g.layernorm_fwd_triton.Kernels
import bench.tritonbench_g.rms_norm_triton.Kernels

/-! # Issue #2692 (Batch 2): LayerNorm / RMSNorm Structural Opaque-FP Triton Proofs

Purely structural (opaque floating-point payload) verification for the 10
LayerNorm / RMSNorm group-(ii) supplemental Triton rows from #2686:

1. `fast_layernorm`
2. `fast_rms_layernorm`
3. `fused_layernorm_triton`
4. `layer_norm_fwd`
5. `layer_norm_liger`
6. `layer_norm_ops`
7. `layer_norm_triton`
8. `layer_norm_welfold`
9. `layernorm_fwd_triton`
10. `rms_norm_triton`

Every theorem in this module is strictly structural:
- exact algorithm-layer projection (`ComputeKernel.toAlgorithm? = Except.ok k.toAlgKernel`),
- ordinary whole-grid launch existence (`∃ F, Nonempty (Kernel.GridLaunchedOrdinary ...)`),
- cross-program write-footprint disjointness (`WriteFootprint.disjoint`),
- masked / in-bounds write frame (`F.mem r o = s.mem r o` outside active owned outputs), and
- read-domain locality (`Kernel.TraceSafe` / `exec_agreeOn` / whole-grid merged agreement).

Zero floating-point value, rounding, NaN, or tie claims are made.
-/
namespace VeriTile.Bench.Equiv.Examples.StructuralNorm1

open VeriTile.Triton

noncomputable section

set_option maxRecDepth 32768
set_option maxHeartbeats 4000000

/-! ## Section 0: Shared Structural Contract and Symbolic Stepping Framework -/

/-- Purely structural (opaque-FP) whole-grid contract for a Triton `ComputeKernel`.
    Exposes the exact per-program write footprint `writes` and allocated memory window `bounds`
    in the theorem statement. Makes zero floating-point value, rounding, NaN, or tie claims. -/
structure GridStructural (ck : ComputeKernel) (g : Grid) (s : BlockState)
    (writes : GridIndex g → WriteFootprint) (bounds : RegionBounds) : Prop where
  /-- Exact algorithm-layer projection (`ComputeKernel.toAlgorithm?`). -/
  alg_ok : ck.toAlgorithm? = Except.ok ck.toAlgKernel
  /-- Ordinary whole-grid launch existence and masked / in-bounds exterior write frame. -/
  launch_and_frame : ∃ F, Nonempty (Kernel.GridLaunchedOrdinary ck.toAlgKernel g s F) ∧
    (∀ r o, (∀ idx : GridIndex g, ¬ writes idx (r, o)) → F.mem r o = s.mem r o)
  /-- Cross-program pairwise disjoint write footprints. -/
  writes_disjoint : ∀ i j : GridIndex g, i ≠ j → WriteFootprint.disjoint (writes i) (writes j)
  /-- Per-program trace safety inside `bounds.Window` (all active loads & stores in bounds). -/
  trace_safe : ∀ idx : GridIndex g, ck.toAlgKernel.TraceSafe bounds (s.withGridIndex idx)
  /-- Per-program read-domain locality (`exec_agreeOn`): states agreeing on `bounds.Window`
      execute in lockstep to final states agreeing on `bounds.Window`. -/
  prog_locality : ∀ s' : BlockState, s.AgreeOn bounds.Window s' →
    ∀ idx : GridIndex g, ∃ t t',
      exec ck.toAlgKernel (s.withGridIndex idx) = some t ∧
      exec ck.toAlgKernel (s'.withGridIndex idx) = some t' ∧
      t.AgreeOn bounds.Window t'
  /-- Whole-grid merged read-domain locality: any two ordinary launches with footprint `writes`
      from states agreeing on `bounds.Window` produce final states agreeing on `bounds.Window`. -/
  grid_locality : ∀ (F₁ : BlockState) (hL₁ : Kernel.GridLaunchedOrdinary ck.toAlgKernel g s F₁),
    (∀ idx, (hL₁.frames idx).writes = writes idx) →
    ∀ (s' F₂ : BlockState), s.AgreeOn bounds.Window s' →
    ∀ (hL₂ : Kernel.GridLaunchedOrdinary ck.toAlgKernel g s' F₂),
    (∀ idx, (hL₂.frames idx).writes = writes idx) →
    F₁.AgreeOn bounds.Window F₂

/-! ### Compositional structural stepping (`StmtsStruct`) -/

/-- Single-program structural execution obligation over a statement list:
    succeeds, writes only within `W`, stays `TraceSafe` inside `bounds`,
    preserves control channels, and establishes `Q` on the final state. -/
private def StmtsStruct (bounds : RegionBounds) (W : WriteFootprint) (body : List Stmt)
    (s : BlockState) (Q : BlockState → Prop) : Prop :=
  ∃ t, stepStmts body s = some t ∧
    BlockState.WriteWithin W s t ∧
    Stmt.TraceSafeList bounds body s ∧
    t.pids = s.pids ∧ t.numPids = s.numPids ∧ t.undef = s.undef ∧
    Q t

private theorem StmtsStruct.nil {bounds : RegionBounds} {W : WriteFootprint}
    {s : BlockState} {Q : BlockState → Prop} (hQ : Q s) :
    StmtsStruct bounds W [] s Q :=
  ⟨s, stepStmts.nil, BlockState.writeWithin_refl W s, Stmt.TraceSafeList.nil_intro,
    rfl, rfl, rfl, hQ⟩

/-- An expression evaluates to some tile in state `s` (payload kept opaque). -/
private abbrev HasEval {d : TileDType} {sh : TileShape} (e : Op d sh) (s : BlockState) : Prop :=
  ∃ v, evalOp e s = some v

/-- A register holds some tile in state `s` (payload kept opaque). -/
private abbrev HasReg (s : BlockState) (d : TileDType) (sh : TileShape) (nm : RegName) : Prop :=
  ∃ v, s.regs d sh nm = some v

private theorem op_safeAt_load_ptr_maskOther {bounds : RegionBounds} {s : BlockState}
    {d : TileDType} {sh : TileShape} {ptr : Op .ptr sh} {m : Op .bool sh}
    {other : Op d sh} {pad : PaddingOption}
    (hp : ptr.SafeAt bounds s) (hm : m.SafeAt bounds s) (ho : other.SafeAt bounds s)
    (hpm : ptr.MemorySafe bounds)
    (haddr : ∀ ptrs, evalOp ptr s = some ptrs → ∀ i, (MaskOpt.maskOther m other).Active s i →
      (ptrs.data i).2 < bounds (ptrs.data i).1) :
    (Op.load d (.ptr ptr) (.maskOther m other) pad).SafeAt bounds s := by
  unfold Op.SafeAt
  exact ⟨hp, ⟨hm, ho⟩, hpm, haddr⟩

private theorem op_safeAt_load_ptr_mask {bounds : RegionBounds} {s : BlockState}
    {d : TileDType} {sh : TileShape} {ptr : Op .ptr sh} {m : Op .bool sh}
    {pad : PaddingOption}
    (hp : ptr.SafeAt bounds s) (hm : m.SafeAt bounds s)
    (hpm : ptr.MemorySafe bounds)
    (haddr : ∀ ptrs, evalOp ptr s = some ptrs → ∀ i, (MaskOpt.mask (dtype := d) m).Active s i →
      (ptrs.data i).2 < bounds (ptrs.data i).1) :
    (Op.load d (.ptr ptr) (.mask m) pad).SafeAt bounds s := by
  unfold Op.SafeAt
  exact ⟨hp, hm, hpm, haddr⟩

private theorem op_safeAt_load_ptr_none {bounds : RegionBounds} {s : BlockState}
    {d : TileDType} {sh : TileShape} {ptr : Op .ptr sh} {pad : PaddingOption}
    (hp : ptr.SafeAt bounds s) (hpm : ptr.MemorySafe bounds)
    (haddr : ∀ ptrs, evalOp ptr s = some ptrs → ∀ i, (ptrs.data i).2 < bounds (ptrs.data i).1) :
    (Op.load d (.ptr ptr) .none pad).SafeAt bounds s := by
  unfold Op.SafeAt
  exact ⟨hp, trivial, hpm, fun ptrs hptrs i _ => haddr ptrs hptrs i⟩

private theorem op_safeAt_load_region_maskOther {bounds : RegionBounds} {s : BlockState}
    {d : TileDType} {sh : TileShape} {reg : Region d} {off : Op .nat sh} {m : Op .bool sh}
    {other : Op d sh} {pad : PaddingOption}
    (ho : off.SafeAt bounds s) (hm : m.SafeAt bounds s) (hot : other.SafeAt bounds s)
    (haddr : ∀ offs, evalOp off s = some offs → ∀ i, (MaskOpt.maskOther m other).Active s i →
      offs.data i < bounds (Region.cast reg)) :
    (Op.load d (.region reg off) (.maskOther m other) pad).SafeAt bounds s := by
  unfold Op.SafeAt
  exact ⟨ho, ⟨hm, hot⟩, haddr⟩

private theorem op_safeAt_load_region_mask {bounds : RegionBounds} {s : BlockState}
    {d : TileDType} {sh : TileShape} {reg : Region d} {off : Op .nat sh} {m : Op .bool sh}
    {pad : PaddingOption}
    (ho : off.SafeAt bounds s) (hm : m.SafeAt bounds s)
    (haddr : ∀ offs, evalOp off s = some offs → ∀ i, (MaskOpt.mask (dtype := d) m).Active s i →
      offs.data i < bounds (Region.cast reg)) :
    (Op.load d (.region reg off) (.mask m) pad).SafeAt bounds s := by
  unfold Op.SafeAt
  exact ⟨ho, hm, haddr⟩

private theorem toAlgorithm?_eq_ok_toAlgKernel {ck : ComputeKernel}
    (h : ∃ k, ck.toAlgorithm? = Except.ok k) : ck.toAlgorithm? = Except.ok ck.toAlgKernel := by
  rcases h with ⟨k, hk⟩
  simp only [ComputeKernel.toAlgKernel, hk]

private theorem op_safeAt_load_region_none {bounds : RegionBounds} {s : BlockState}
    {d : TileDType} {sh : TileShape} {reg : Region d} {off : Op .nat sh} {pad : PaddingOption}
    (ho : off.SafeAt bounds s)
    (haddr : ∀ offs, evalOp off s = some offs → ∀ i, (offs.data i : Nat) < bounds (Region.cast reg)) :
    (Op.load d (.region reg off) .none pad).SafeAt bounds s := by
  unfold Op.SafeAt
  exact ⟨ho, trivial, fun offs hoffs i _ => haddr offs hoffs i⟩

private theorem StmtsStruct.assign_opaque {bounds : RegionBounds} {W : WriteFootprint}
    {d : TileDType} {sh : TileShape} {name : RegName} {e : Op d sh}
    {rest : List Stmt} {s : BlockState} {Q : BlockState → Prop}
    (he : HasEval e s)
    (hsafe : e.SafeAt bounds s)
    (hrest : ∀ v, StmtsStruct bounds W rest (s.setReg name d sh v) Q) :
    StmtsStruct bounds W (.assign d sh name e :: rest) s Q := by
  rcases he with ⟨v, hv⟩
  obtain ⟨t, ht, hw, hts, hp, hnp, hu, hQ⟩ := hrest v
  have hstep : stepStmt (.assign d sh name e) s = some (s.setReg name d sh v) := by
    simp only [stepStmt, hv, Option.bind_eq_bind, Option.bind_some]
  refine ⟨t, (stepStmts.cons_some hstep).trans ht, hw, ?_, hp, hnp, hu, hQ⟩
  refine Stmt.TraceSafeList.cons_intro (by simpa only [Stmt.TraceSafe] using hsafe) ?_
  intro s' hs'
  rw [hstep] at hs'
  cases hs'
  exact hts

private theorem StmtsStruct.assign_exact {bounds : RegionBounds} {W : WriteFootprint}
    {d : TileDType} {sh : TileShape} {name : RegName} {e : Op d sh} {v : Tile d sh}
    {rest : List Stmt} {s : BlockState} {Q : BlockState → Prop}
    (he : evalOp e s = some v)
    (hsafe : e.SafeAt bounds s)
    (hrest : StmtsStruct bounds W rest (s.setReg name d sh v) Q) :
    StmtsStruct bounds W (.assign d sh name e :: rest) s Q := by
  obtain ⟨t, ht, hw, hts, hp, hnp, hu, hQ⟩ := hrest
  have hstep : stepStmt (.assign d sh name e) s = some (s.setReg name d sh v) := by
    simp only [stepStmt, he, Option.bind_eq_bind, Option.bind_some]
  refine ⟨t, (stepStmts.cons_some hstep).trans ht, hw, ?_, hp, hnp, hu, hQ⟩
  refine Stmt.TraceSafeList.cons_intro (by simpa only [Stmt.TraceSafe] using hsafe) ?_
  intro s' hs'
  rw [hstep] at hs'
  cases hs'
  exact hts

private theorem StmtsStruct.debug_barrier {bounds : RegionBounds} {W : WriteFootprint}
    {rest : List Stmt} {s : BlockState} {Q : BlockState → Prop}
    (hrest : StmtsStruct bounds W rest s Q) :
    StmtsStruct bounds W (.ifThen (.constBool Bool.false) [] :: rest) s Q := by
  obtain ⟨t, ht, hw, hts, hp, hnp, hu, hQ⟩ := hrest
  have hstep : stepStmt (.ifThen (.constBool Bool.false) []) s = some s := by
    simp only [stepStmt, evalOp, Option.bind_eq_bind, Option.bind_some, Tile.scalar,
      Bool.false_eq_true, ↓reduceIte]
  refine ⟨t, (stepStmts.cons_some hstep).trans ht, hw, ?_, hp, hnp, hu, hQ⟩
  refine Stmt.TraceSafeList.cons_intro ?_ ?_
  · simp only [Stmt.TraceSafe, Op.SafeAt, evalOp, Tile.scalar, Bool.false_eq_true, ↓reduceIte,
      and_self]
  · intro s' hs'
    rw [hstep] at hs'
    cases hs'
    exact hts

private theorem foldl_writeMemTyped_control {α : Type} (dtype : TileDType)
    (regionFn : α → RegionName) (offsetFn : α → Nat)
    (valueFn : α → TileCarrier dtype) (active : α → Bool) :
    ∀ (l : List α) (s : BlockState),
      let t := l.foldl (fun acc i =>
        if active i then acc.writeMemTyped dtype (regionFn i) (offsetFn i) (valueFn i) else acc) s
      t.regs = s.regs ∧ t.pids = s.pids ∧ t.numPids = s.numPids ∧ t.undef = s.undef
  | [], s => ⟨rfl, rfl, rfl, rfl⟩
  | hd :: tl, s => by
      dsimp only
      rw [List.foldl_cons]
      by_cases ha : active hd = Bool.true
      · simp only [ha, ↓reduceIte]
        have ih := foldl_writeMemTyped_control dtype regionFn offsetFn valueFn active tl
          (s.writeMemTyped dtype (regionFn hd) (offsetFn hd) (valueFn hd))
        refine ⟨?_, ?_, ?_, ?_⟩
        · funext d sh nm
          rw [congrFun (congrFun (congrFun ih.1 d) sh) nm, BlockState.writeMemTyped_regs]
        · rw [ih.2.1, BlockState.writeMemTyped_pids]
        · rw [ih.2.2.1, BlockState.writeMemTyped_numPids]
        · funext r o
          rw [congrFun (congrFun ih.2.2.2 r) o, BlockState.writeMemTyped_undef]
      · simp only [ha, ↓reduceIte]
        exact foldl_writeMemTyped_control dtype regionFn offsetFn valueFn active tl s

private theorem StmtsStruct.store_ptr_mask {bounds : RegionBounds} {W : WriteFootprint}
    {d : TileDType} {sh : TileShape} {ptr : Op .ptr sh} {val : Op d sh} {maskOp : Op .bool sh}
    {ptrs : Tile .ptr sh} {masks : Tile .bool sh}
    {rest : List Stmt} {s : BlockState} {Q : BlockState → Prop}
    (hval : ∃ v, evalOp val s = some v)
    (hvalSafe : val.SafeAt bounds s)
    (hmask : evalOp maskOp s = some masks)
    (hmaskSafe : maskOp.SafeAt bounds s)
    (hptr : evalOp ptr s = some ptrs)
    (hptrSafe : ptr.SafeAt bounds s)
    (hptrMemSafe : ptr.MemorySafe bounds)
    (hW : ∀ i, masks.data i = Bool.true → W (ptrs.data i))
    (hB : ∀ i, masks.data i = Bool.true → (ptrs.data i).2 < bounds (ptrs.data i).1)
    (hrest : ∀ s', s'.regs = s.regs → s'.pids = s.pids → s'.numPids = s.numPids →
      s'.undef = s.undef → StmtsStruct bounds W rest s' Q) :
    StmtsStruct bounds W (.store d sh (.ptr ptr) val (.mask maskOp) :: rest) s Q := by
  rcases hval with ⟨values, hvalEq⟩
  let sMid := (TileShape.allIndices sh).foldl
    (fun acc i => if masks.data i then acc.writeMemTyped d (ptrs.data i).1 (ptrs.data i).2 (values.data i) else acc) s
  have hstep : stepStmt (.store d sh (.ptr ptr) val (.mask maskOp)) s = some sMid := by
    simp only [stepStmt, hvalEq, hmask, hptr, Option.bind_eq_bind, Option.bind_some, Option.map_some, sMid]
  have hctrl := foldl_writeMemTyped_control d (fun i => (ptrs.data i).1) (fun i => (ptrs.data i).2)
    (fun i => values.data i) (fun i => masks.data i) (TileShape.allIndices sh) s
  have hwMid : BlockState.WriteWithin W s sMid :=
    BlockState.foldl_writeMemTypedAt_masked_writeWithin d (fun i => (ptrs.data i).1)
      (fun i => (ptrs.data i).2) (fun i => values.data i) (fun i => masks.data i)
      (TileShape.allIndices sh) s (fun i _ hm => hW i hm)
  obtain ⟨t, ht, hwRest, htsRest, hp, hnp, hu, hQ⟩ := hrest sMid hctrl.1 hctrl.2.1 hctrl.2.2.1 hctrl.2.2.2
  refine ⟨t, (stepStmts.cons_some hstep).trans ht, BlockState.writeWithin_trans hwMid hwRest, ?_,
    hp.trans hctrl.2.1, hnp.trans hctrl.2.2.1, hu.trans hctrl.2.2.2, hQ⟩
  refine Stmt.TraceSafeList.cons_intro ?_ ?_
  · simp only [Stmt.TraceSafe, MemAccess.SafeAt, MaskOpt.SafeAt, MemAccess.ActiveAddressSafe,
      memAccessActiveAddressSafe, Op.PointerAddressesSafeOn]
    refine ⟨hptrSafe, hvalSafe, hmaskSafe, hptrMemSafe, ?_⟩
    intro ptrs' hptrs' i hact
    obtain ⟨masks', hmasks', hmi⟩ := hact
    have hpEq : ptrs' = ptrs := Option.some.inj (hptrs'.symm.trans hptr)
    have hmEq : masks' = masks := Option.some.inj (hmasks'.symm.trans hmask)
    subst hpEq; subst hmEq
    exact hB i hmi
  · intro s' hs'
    rw [hstep] at hs'
    cases hs'
    exact htsRest

private theorem StmtsStruct.store_ptr_none {bounds : RegionBounds} {W : WriteFootprint}
    {d : TileDType} {sh : TileShape} {ptr : Op .ptr sh} {val : Op d sh}
    {ptrs : Tile .ptr sh}
    {rest : List Stmt} {s : BlockState} {Q : BlockState → Prop}
    (hval : ∃ v, evalOp val s = some v)
    (hvalSafe : val.SafeAt bounds s)
    (hptr : evalOp ptr s = some ptrs)
    (hptrSafe : ptr.SafeAt bounds s)
    (hptrMemSafe : ptr.MemorySafe bounds)
    (hW : ∀ i, W (ptrs.data i))
    (hB : ∀ i, (ptrs.data i).2 < bounds (ptrs.data i).1)
    (hrest : ∀ s', s'.regs = s.regs → s'.pids = s.pids → s'.numPids = s.numPids →
      s'.undef = s.undef → StmtsStruct bounds W rest s' Q) :
    StmtsStruct bounds W (.store d sh (.ptr ptr) val .none :: rest) s Q := by
  rcases hval with ⟨values, hvalEq⟩
  let sMid := (TileShape.allIndices sh).foldl
    (fun acc i => if Bool.true then acc.writeMemTyped d (ptrs.data i).1 (ptrs.data i).2 (values.data i) else acc) s
  have hstep : stepStmt (.store d sh (.ptr ptr) val .none) s = some sMid := by
    simp only [stepStmt, hvalEq, hptr, Option.bind_eq_bind, Option.bind_some, sMid]
  have hctrl := foldl_writeMemTyped_control d (fun i => (ptrs.data i).1) (fun i => (ptrs.data i).2)
    (fun i => values.data i) (fun _ => Bool.true) (TileShape.allIndices sh) s
  have hwMid : BlockState.WriteWithin W s sMid :=
    BlockState.foldl_writeMemTypedAt_masked_writeWithin d (fun i => (ptrs.data i).1)
      (fun i => (ptrs.data i).2) (fun i => values.data i) (fun _ => Bool.true)
      (TileShape.allIndices sh) s (fun i _ _ => hW i)
  obtain ⟨t, ht, hwRest, htsRest, hp, hnp, hu, hQ⟩ := hrest sMid hctrl.1 hctrl.2.1 hctrl.2.2.1 hctrl.2.2.2
  refine ⟨t, (stepStmts.cons_some hstep).trans ht, BlockState.writeWithin_trans hwMid hwRest, ?_,
    hp.trans hctrl.2.1, hnp.trans hctrl.2.2.1, hu.trans hctrl.2.2.2, hQ⟩
  refine Stmt.TraceSafeList.cons_intro ?_ ?_
  · simp only [Stmt.TraceSafe, MemAccess.SafeAt, MaskOpt.SafeAt, MemAccess.ActiveAddressSafe,
      memAccessActiveAddressSafe, Op.PointerAddressesSafeOn]
    refine ⟨hptrSafe, hvalSafe, trivial, hptrMemSafe, ?_⟩
    intro ptrs' hptrs' i _
    have hpEq : ptrs' = ptrs := Option.some.inj (hptrs'.symm.trans hptr)
    subst hpEq
    exact hB i
  · intro s' hs'
    rw [hstep] at hs'
    cases hs'
    exact htsRest

private theorem StmtsStruct.store_region_mask {bounds : RegionBounds} {W : WriteFootprint}
    {d : TileDType} {sh : TileShape} {reg : Region d} {off : Op .nat sh}
    {val : Op d sh} {maskOp : Op .bool sh}
    {offs : Tile .nat sh} {masks : Tile .bool sh}
    {rest : List Stmt} {s : BlockState} {Q : BlockState → Prop}
    (hval : ∃ v, evalOp val s = some v)
    (hvalSafe : val.SafeAt bounds s)
    (hmask : evalOp maskOp s = some masks)
    (hmaskSafe : maskOp.SafeAt bounds s)
    (hoff : evalOp off s = some offs)
    (hoffSafe : off.SafeAt bounds s)
    (hW : ∀ i, masks.data i = Bool.true → W (Region.cast reg, offs.data i))
    (hB : ∀ i, masks.data i = Bool.true → offs.data i < bounds (Region.cast reg))
    (hrest : ∀ s', s'.regs = s.regs → s'.pids = s.pids → s'.numPids = s.numPids →
      s'.undef = s.undef → StmtsStruct bounds W rest s' Q) :
    StmtsStruct bounds W (.store d sh (.region reg off) val (.mask maskOp) :: rest) s Q := by
  rcases hval with ⟨values, hvalEq⟩
  let sMid := (TileShape.allIndices sh).foldl
    (fun acc i => if masks.data i then acc.writeMemTyped d (Region.cast reg) (offs.data i) (values.data i) else acc) s
  have hstep : stepStmt (.store d sh (.region reg off) val (.mask maskOp)) s = some sMid := by
    simp only [stepStmt, hvalEq, hmask, hoff, Option.bind_eq_bind, Option.bind_some, Option.map_some, sMid]
  have hctrl := foldl_writeMemTyped_control d (fun _ => Region.cast reg) (fun i => offs.data i)
    (fun i => values.data i) (fun i => masks.data i) (TileShape.allIndices sh) s
  have hwMid : BlockState.WriteWithin W s sMid :=
    BlockState.foldl_writeMemTypedAt_masked_writeWithin d (fun _ => Region.cast reg)
      (fun i => offs.data i) (fun i => values.data i) (fun i => masks.data i)
      (TileShape.allIndices sh) s (fun i _ hm => hW i hm)
  obtain ⟨t, ht, hwRest, htsRest, hp, hnp, hu, hQ⟩ := hrest sMid hctrl.1 hctrl.2.1 hctrl.2.2.1 hctrl.2.2.2
  refine ⟨t, (stepStmts.cons_some hstep).trans ht, BlockState.writeWithin_trans hwMid hwRest, ?_,
    hp.trans hctrl.2.1, hnp.trans hctrl.2.2.1, hu.trans hctrl.2.2.2, hQ⟩
  refine Stmt.TraceSafeList.cons_intro ?_ ?_
  · simp only [Stmt.TraceSafe, MemAccess.SafeAt, MaskOpt.SafeAt, MemAccess.ActiveAddressSafe,
      memAccessActiveAddressSafe]
    refine ⟨hoffSafe, hvalSafe, hmaskSafe, ?_⟩
    intro offs' hoffs' i hact
    obtain ⟨masks', hmasks', hmi⟩ := hact
    have hoEq : offs' = offs := Option.some.inj (hoffs'.symm.trans hoff)
    have hmEq : masks' = masks := Option.some.inj (hmasks'.symm.trans hmask)
    subst hoEq; subst hmEq
    exact hB i hmi
  · intro s' hs'
    rw [hstep] at hs'
    cases hs'
    exact htsRest

private theorem StmtsStruct.store_region_none {bounds : RegionBounds} {W : WriteFootprint}
    {d : TileDType} {sh : TileShape} {reg : Region d} {off : Op .nat sh}
    {val : Op d sh} {offs : Tile .nat sh}
    {rest : List Stmt} {s : BlockState} {Q : BlockState → Prop}
    (hval : ∃ v, evalOp val s = some v)
    (hvalSafe : val.SafeAt bounds s)
    (hoff : evalOp off s = some offs)
    (hoffSafe : off.SafeAt bounds s)
    (hW : ∀ i, W (Region.cast reg, offs.data i))
    (hB : ∀ i, offs.data i < bounds (Region.cast reg))
    (hrest : ∀ s', s'.regs = s.regs → s'.pids = s.pids → s'.numPids = s.numPids →
      s'.undef = s.undef → StmtsStruct bounds W rest s' Q) :
    StmtsStruct bounds W (.store d sh (.region reg off) val .none :: rest) s Q := by
  rcases hval with ⟨values, hvalEq⟩
  let sMid := (TileShape.allIndices sh).foldl
    (fun acc i => if Bool.true then acc.writeMemTyped d (Region.cast reg) (offs.data i) (values.data i) else acc) s
  have hstep : stepStmt (.store d sh (.region reg off) val .none) s = some sMid := by
    simp only [stepStmt, hvalEq, hoff, Option.bind_eq_bind, Option.bind_some, sMid]
  have hctrl := foldl_writeMemTyped_control d (fun _ => Region.cast reg) (fun i => offs.data i)
    (fun i => values.data i) (fun _ => Bool.true) (TileShape.allIndices sh) s
  have hwMid : BlockState.WriteWithin W s sMid :=
    BlockState.foldl_writeMemTypedAt_masked_writeWithin d (fun _ => Region.cast reg)
      (fun i => offs.data i) (fun i => values.data i) (fun _ => Bool.true)
      (TileShape.allIndices sh) s (fun i _ _ => hW i)
  obtain ⟨t, ht, hwRest, htsRest, hp, hnp, hu, hQ⟩ := hrest sMid hctrl.1 hctrl.2.1 hctrl.2.2.1 hctrl.2.2.2
  refine ⟨t, (stepStmts.cons_some hstep).trans ht, BlockState.writeWithin_trans hwMid hwRest, ?_,
    hp.trans hctrl.2.1, hnp.trans hctrl.2.2.1, hu.trans hctrl.2.2.2, hQ⟩
  refine Stmt.TraceSafeList.cons_intro ?_ ?_
  · simp only [Stmt.TraceSafe, MemAccess.SafeAt, MaskOpt.SafeAt, MemAccess.ActiveAddressSafe,
      memAccessActiveAddressSafe]
    refine ⟨hoffSafe, hvalSafe, trivial, ?_⟩
    intro offs' hoffs' i _
    have hoEq : offs' = offs := Option.some.inj (hoffs'.symm.trans hoff)
    subst hoEq
    exact hB i
  · intro s' hs'
    rw [hstep] at hs'
    cases hs'
    exact htsRest

private theorem forRangeAux_struct {bounds : RegionBounds} {W : WriteFootprint}
    {idx : RegName} {stop step : Nat} {body : List Stmt}
    {P : Nat → BlockState → Prop}
    (hstep : step ≠ 0)
    (hbody : ∀ cur u, cur < stop → P cur u →
      StmtsStruct bounds W body (u.setReg idx .nat [] (Tile.scalar cur))
        (fun u' => P (cur + step) u')) :
    ∀ cur u, P cur u →
      ∃ final u_end,
        stepForRangeAux idx cur stop step body u = some u_end ∧
        BlockState.WriteWithin W u u_end ∧
        Stmt.forRangeTraceSafe bounds idx cur stop step body u ∧
        u_end.pids = u.pids ∧ u_end.numPids = u.numPids ∧ u_end.undef = u.undef ∧
        stop ≤ final ∧ P final u_end := by
  have hpos : 0 < step := Nat.pos_of_ne_zero hstep
  have key : ∀ k cur u, stop - cur = k → P cur u →
      ∃ final u_end,
        stepForRangeAux idx cur stop step body u = some u_end ∧
        BlockState.WriteWithin W u u_end ∧
        Stmt.forRangeTraceSafe bounds idx cur stop step body u ∧
        u_end.pids = u.pids ∧ u_end.numPids = u.numPids ∧ u_end.undef = u.undef ∧
        stop ≤ final ∧ P final u_end := by
    intro k
    induction k using Nat.strong_induction_on with
    | h k ih =>
      intro cur u hk hP
      by_cases hdone : stop ≤ cur
      · refine ⟨cur, u, stepForRangeAux.step_ge hstep hdone, BlockState.writeWithin_refl W u,
          ?_, rfl, rfl, rfl, hdone, hP⟩
        rw [Stmt.forRangeTraceSafe]
        simp only [hstep, Nat.not_lt.mpr hdone, ↓reduceIte]
      · have hlt : cur < stop := Nat.lt_of_not_ge hdone
        obtain ⟨u', hstepB, hwB, htsB, hpB, hnpB, huB, hP'⟩ := hbody cur u hlt hP
        obtain ⟨final, u_end, haux, hwE, htsE, hpE, hnpE, huE, hfin, hPfin⟩ :=
          ih (stop - (cur + step)) (by omega) (cur + step) u' rfl hP'
        refine ⟨final, u_end, ?_, BlockState.writeWithin_trans hwB hwE, ?_,
          hpE.trans hpB, hnpE.trans hnpB, huE.trans huB, hfin, hPfin⟩
        · rw [stepForRangeAux.step_lt hstep hlt, hstepB]
          exact haux
        · rw [Stmt.forRangeTraceSafe]
          simp only [hstep, hlt, ↓reduceIte]
          exact ⟨htsB, by rw [hstepB]; exact htsE⟩
  intro cur u hP
  exact key (stop - cur) cur u rfl hP

private theorem forRangeIntAux_struct {bounds : RegionBounds} {W : WriteFootprint}
    {idx : RegName} {stop : Int} {step : Nat} {body : List Stmt}
    {P : Int → BlockState → Prop}
    (hstep : step ≠ 0)
    (hbody : ∀ cur u, cur < stop → P cur u →
      StmtsStruct bounds W body (u.setReg idx .int [] (Tile.scalar cur))
        (fun u' => P (cur + step) u')) :
    ∀ cur u, P cur u →
      ∃ final u_end,
        stepForRangeIntAux idx cur stop step body u = some u_end ∧
        BlockState.WriteWithin W u u_end ∧
        Stmt.forRangeIntTraceSafe bounds idx cur stop step body u ∧
        u_end.pids = u.pids ∧ u_end.numPids = u.numPids ∧ u_end.undef = u.undef ∧
        stop ≤ final ∧ P final u_end := by
  have hpos : 0 < step := Nat.pos_of_ne_zero hstep
  have key : ∀ k cur u, (stop - cur).toNat = k → P cur u →
      ∃ final u_end,
        stepForRangeIntAux idx cur stop step body u = some u_end ∧
        BlockState.WriteWithin W u u_end ∧
        Stmt.forRangeIntTraceSafe bounds idx cur stop step body u ∧
        u_end.pids = u.pids ∧ u_end.numPids = u.numPids ∧ u_end.undef = u.undef ∧
        stop ≤ final ∧ P final u_end := by
    intro k
    induction k using Nat.strong_induction_on with
    | h k ih =>
      intro cur u hk hP
      by_cases hdone : stop ≤ cur
      · refine ⟨cur, u, stepForRangeIntAux.step_ge hstep hdone, BlockState.writeWithin_refl W u,
          ?_, rfl, rfl, rfl, hdone, hP⟩
        rw [Stmt.forRangeIntTraceSafe]
        simp only [hstep, Int.not_lt.mpr hdone, ↓reduceIte]
      · have hlt : cur < stop := Int.lt_of_not_ge hdone
        obtain ⟨u', hstepB, hwB, htsB, hpB, hnpB, huB, hP'⟩ := hbody cur u hlt hP
        obtain ⟨final, u_end, haux, hwE, htsE, hpE, hnpE, huE, hfin, hPfin⟩ :=
          ih (stop - (cur + step)).toNat (by omega) (cur + step) u' rfl hP'
        refine ⟨final, u_end, ?_, BlockState.writeWithin_trans hwB hwE, ?_,
          hpE.trans hpB, hnpE.trans hnpB, huE.trans huB, hfin, hPfin⟩
        · rw [stepForRangeIntAux.step_lt hstep hlt, hstepB]
          exact haux
        · rw [Stmt.forRangeIntTraceSafe]
          simp only [hstep, hlt, ↓reduceIte]
          exact ⟨htsB, by rw [hstepB]; exact htsE⟩
  intro cur u hP
  exact key (stop - cur).toNat cur u rfl hP

private theorem StmtsStruct.forRange_cons {bounds : RegionBounds} {W : WriteFootprint}
    {idx : RegName} {start stop step : Nat} {body rest : List Stmt}
    {s : BlockState} {Q : BlockState → Prop}
    (hstep : step ≠ 0)
    (P : Nat → BlockState → Prop)
    (hinit : P start s)
    (hbody : ∀ cur u, cur < stop → P cur u →
      StmtsStruct bounds W body (u.setReg idx .nat [] (Tile.scalar cur))
        (fun u' => P (cur + step) u'))
    (hrest : ∀ final u, stop ≤ final → P final u →
      u.pids = s.pids → u.numPids = s.numPids → u.undef = s.undef →
      StmtsStruct bounds W rest u Q) :
    StmtsStruct bounds W (.forRange idx start stop step body :: rest) s Q := by
  obtain ⟨final, u, hloop, hwL, htsL, hpL, hnpL, huL, hfin, hPfin⟩ :=
    forRangeAux_struct hstep hbody start s hinit
  obtain ⟨t, ht, hwR, htsR, hpR, hnpR, huR, hQ⟩ := hrest final u hfin hPfin hpL hnpL huL
  have hstepStmt : stepStmt (.forRange idx start stop step body) s = some u := by
    simpa [stepForRangeAux.forRange_unfold] using hloop
  refine ⟨t, (stepStmts.cons_some hstepStmt).trans ht, BlockState.writeWithin_trans hwL hwR, ?_,
    hpR.trans hpL, hnpR.trans hnpL, huR.trans huL, hQ⟩
  refine Stmt.TraceSafeList.cons_intro (by simpa only [Stmt.TraceSafe] using htsL) ?_
  intro s' hs'
  rw [hstepStmt] at hs'
  cases hs'
  exact htsR

private theorem StmtsStruct.forRangeDyn_cons {bounds : RegionBounds} {W : WriteFootprint}
    {idx : RegName} {startOp stopOp stepOp : Op .nat []} {body rest : List Stmt}
    {sv ev stv : Tile .nat []} {s : BlockState} {Q : BlockState → Prop}
    (hstart : evalOp startOp s = some sv) (hstartSafe : startOp.SafeAt bounds s)
    (hstop : evalOp stopOp s = some ev) (hstopSafe : stopOp.SafeAt bounds s)
    (hstep : evalOp stepOp s = some stv) (hstepSafe : stepOp.SafeAt bounds s)
    (hstepPos : stv.data PUnit.unit ≠ 0)
    (P : Nat → BlockState → Prop)
    (hinit : P (sv.data PUnit.unit) s)
    (hbody : ∀ cur u, cur < ev.data PUnit.unit → P cur u →
      StmtsStruct bounds W body (u.setReg idx .nat [] (Tile.scalar cur))
        (fun u' => P (cur + stv.data PUnit.unit) u'))
    (hrest : ∀ final u, ev.data PUnit.unit ≤ final → P final u →
      u.pids = s.pids → u.numPids = s.numPids → u.undef = s.undef →
      StmtsStruct bounds W rest u Q) :
    StmtsStruct bounds W (.forRangeDyn idx startOp stopOp stepOp body :: rest) s Q := by
  obtain ⟨final, u, hloop, hwL, htsL, hpL, hnpL, huL, hfin, hPfin⟩ :=
    forRangeAux_struct hstepPos hbody (sv.data PUnit.unit) s hinit
  obtain ⟨t, ht, hwR, htsR, hpR, hnpR, huR, hQ⟩ := hrest final u hfin hPfin hpL hnpL huL
  have hstepStmt : stepStmt (.forRangeDyn idx startOp stopOp stepOp body) s = some u := by
    simp only [stepForRangeAux.forRangeDyn_unfold, hstart, hstop, hstep,
      Option.bind_eq_bind, Option.bind_some]
    exact hloop
  refine ⟨t, (stepStmts.cons_some hstepStmt).trans ht, BlockState.writeWithin_trans hwL hwR, ?_,
    hpR.trans hpL, hnpR.trans hnpL, huR.trans huL, hQ⟩
  refine Stmt.TraceSafeList.cons_intro ?_ ?_
  · simp only [Stmt.TraceSafe]
    refine ⟨hstartSafe, hstopSafe, hstepSafe, ?_⟩
    rw [hstart, hstop, hstep]
    exact htsL
  · intro s' hs'
    rw [hstepStmt] at hs'
    cases hs'
    exact htsR

private theorem StmtsStruct.forRangeInt_cons {bounds : RegionBounds} {W : WriteFootprint}
    {idx : RegName} {startOp stopOp : Op .int []} {stepOp : Op .nat []} {body rest : List Stmt}
    {sv ev : Tile .int []} {stv : Tile .nat []} {s : BlockState} {Q : BlockState → Prop}
    (hstart : evalOp startOp s = some sv) (hstartSafe : startOp.SafeAt bounds s)
    (hstop : evalOp stopOp s = some ev) (hstopSafe : stopOp.SafeAt bounds s)
    (hstep : evalOp stepOp s = some stv) (hstepSafe : stepOp.SafeAt bounds s)
    (hstepPos : (stv.data PUnit.unit : Nat) ≠ 0)
    (P : Int → BlockState → Prop)
    (hinit : P (sv.data PUnit.unit) s)
    (hbody : ∀ (cur : Int) u, cur < (ev.data PUnit.unit : Int) → P cur u →
      StmtsStruct bounds W body (u.setReg idx .int [] (Tile.scalar cur))
        (fun u' => P (cur + (stv.data PUnit.unit : Nat)) u'))
    (hrest : ∀ (final : Int) u, (ev.data PUnit.unit : Int) ≤ final → P final u →
      u.pids = s.pids → u.numPids = s.numPids → u.undef = s.undef →
      StmtsStruct bounds W rest u Q) :
    StmtsStruct bounds W (.forRangeInt idx startOp stopOp stepOp body :: rest) s Q := by
  obtain ⟨final, u, hloop, hwL, htsL, hpL, hnpL, huL, hfin, hPfin⟩ :=
    forRangeIntAux_struct hstepPos hbody (sv.data PUnit.unit) s hinit
  obtain ⟨t, ht, hwR, htsR, hpR, hnpR, huR, hQ⟩ := hrest final u hfin hPfin hpL hnpL huL
  have hstepStmt : stepStmt (.forRangeInt idx startOp stopOp stepOp body) s = some u := by
    simp only [stepForRangeIntAux.forRangeInt_unfold, hstart, hstop, hstep,
      Option.bind_eq_bind, Option.bind_some]
    exact hloop
  refine ⟨t, (stepStmts.cons_some hstepStmt).trans ht, BlockState.writeWithin_trans hwL hwR, ?_,
    hpR.trans hpL, hnpR.trans hnpL, huR.trans huL, hQ⟩
  refine Stmt.TraceSafeList.cons_intro ?_ ?_
  · simp only [Stmt.TraceSafe]
    refine ⟨hstartSafe, hstopSafe, hstepSafe, ?_⟩
    rw [hstart, hstop, hstep]
    exact htsL
  · intro s' hs'
    rw [hstepStmt] at hs'
    cases hs'
    exact htsR

private theorem StmtsStruct.ifThen_cons {bounds : RegionBounds} {W : WriteFootprint}
    {cond : Op .bool []} {vc : Tile .bool []} {body rest : List Stmt}
    {s : BlockState} {Q : BlockState → Prop}
    (hc : evalOp cond s = some vc) (hcSafe : cond.SafeAt bounds s)
    (hbranch : if vc.data PUnit.unit then
        StmtsStruct bounds W body s (fun u =>
          u.pids = s.pids → u.numPids = s.numPids → u.undef = s.undef →
          StmtsStruct bounds W rest u Q)
      else StmtsStruct bounds W rest s Q) :
    StmtsStruct bounds W (.ifThen cond body :: rest) s Q := by
  by_cases hb : vc.data PUnit.unit = Bool.true
  · rw [if_pos hb] at hbranch
    obtain ⟨u, hu, hwB, htsB, hpB, hnpB, huB, hrest⟩ := hbranch
    obtain ⟨t, ht, hwR, htsR, hpR, hnpR, huR, hQ⟩ := hrest hpB hnpB huB
    have hstepStmt : stepStmt (.ifThen cond body) s = some u := by
      simp only [stepStmt, hc, Option.bind_eq_bind, Option.bind_some, hb, ↓reduceIte]
      exact hu
    refine ⟨t, (stepStmts.cons_some hstepStmt).trans ht, BlockState.writeWithin_trans hwB hwR, ?_,
      hpR.trans hpB, hnpR.trans hnpB, huR.trans huB, hQ⟩
    refine Stmt.TraceSafeList.cons_intro ?_ ?_
    · simp only [Stmt.TraceSafe]
      refine ⟨hcSafe, ?_⟩
      rw [hc]; simp only [hb, ↓reduceIte]
      exact htsB
    · intro s' hs'
      rw [hstepStmt] at hs'
      cases hs'
      exact htsR
  · rw [if_neg hb] at hbranch
    obtain ⟨t, ht, hwR, htsR, hpR, hnpR, huR, hQ⟩ := hbranch
    have hstepStmt : stepStmt (.ifThen cond body) s = some s := by
      unfold stepStmt
      rw [hc]
      simp only [Option.bind_eq_bind, Option.bind_some, hb, Bool.false_eq_true, ↓reduceIte]
    refine ⟨t, (stepStmts.cons_some hstepStmt).trans ht, hwR, ?_, hpR, hnpR, huR, hQ⟩
    refine Stmt.TraceSafeList.cons_intro ?_ ?_
    · simp only [Stmt.TraceSafe]
      refine ⟨hcSafe, ?_⟩
      rw [hc]; simp only [hb, ↓reduceIte]
      trivial
    · intro s' hs'
      rw [hstepStmt] at hs'
      cases hs'
      exact htsR

private theorem StmtsStruct.ifThenElse_cons {bounds : RegionBounds} {W : WriteFootprint}
    {cond : Op .bool []} {vc : Tile .bool []} {tb eb rest : List Stmt}
    {s : BlockState} {Q : BlockState → Prop}
    (hc : evalOp cond s = some vc) (hcSafe : cond.SafeAt bounds s)
    (hbranch : if vc.data PUnit.unit then
        StmtsStruct bounds W tb s (fun u =>
          u.pids = s.pids → u.numPids = s.numPids → u.undef = s.undef →
          StmtsStruct bounds W rest u Q)
      else
        StmtsStruct bounds W eb s (fun u =>
          u.pids = s.pids → u.numPids = s.numPids → u.undef = s.undef →
          StmtsStruct bounds W rest u Q)) :
    StmtsStruct bounds W (.ifThenElse cond tb eb :: rest) s Q := by
  by_cases hb : vc.data PUnit.unit = Bool.true
  · rw [if_pos hb] at hbranch
    obtain ⟨u, hu, hwB, htsB, hpB, hnpB, huB, hrest⟩ := hbranch
    obtain ⟨t, ht, hwR, htsR, hpR, hnpR, huR, hQ⟩ := hrest hpB hnpB huB
    have hstepStmt : stepStmt (.ifThenElse cond tb eb) s = some u := by
      simp only [stepStmt, hc, Option.bind_eq_bind, Option.bind_some, hb, ↓reduceIte]
      exact hu
    refine ⟨t, (stepStmts.cons_some hstepStmt).trans ht, BlockState.writeWithin_trans hwB hwR, ?_,
      hpR.trans hpB, hnpR.trans hnpB, huR.trans huB, hQ⟩
    refine Stmt.TraceSafeList.cons_intro ?_ ?_
    · simp only [Stmt.TraceSafe]
      refine ⟨hcSafe, ?_⟩
      rw [hc]; simp only [hb, ↓reduceIte]
      exact htsB
    · intro s' hs'
      rw [hstepStmt] at hs'
      cases hs'
      exact htsR
  · rw [if_neg hb] at hbranch
    obtain ⟨u, hu, hwB, htsB, hpB, hnpB, huB, hrest⟩ := hbranch
    obtain ⟨t, ht, hwR, htsR, hpR, hnpR, huR, hQ⟩ := hrest hpB hnpB huB
    have hstepStmt : stepStmt (.ifThenElse cond tb eb) s = some u := by
      simp only [stepStmt, hc, Option.bind_eq_bind, Option.bind_some, hb, ↓reduceIte]
      exact hu
    refine ⟨t, (stepStmts.cons_some hstepStmt).trans ht, BlockState.writeWithin_trans hwB hwR, ?_,
      hpR.trans hpB, hnpR.trans hnpB, huR.trans huB, hQ⟩
    refine Stmt.TraceSafeList.cons_intro ?_ ?_
    · simp only [Stmt.TraceSafe]
      refine ⟨hcSafe, ?_⟩
      rw [hc]; simp only [hb, ↓reduceIte]
      exact htsB
    · intro s' hs'
      rw [hstepStmt] at hs'
      cases hs'
      exact htsR

/-- Continuation-passing `ifThen` on a static `Bool` flag: joins both branches at `Inv`
    so `K` flags compose in `O(K)` steps rather than `O(2^K)`. -/
private theorem StmtsStruct.ifThen_constBool {bounds : RegionBounds} {W : WriteFootprint}
    {flag : Bool} {body rest : List Stmt} {s : BlockState} {Q Inv : BlockState → Prop}
    (hthen : flag = Bool.true → StmtsStruct bounds W body s Inv)
    (helse : flag = Bool.false → Inv s)
    (hrest : ∀ u, Inv u → u.pids = s.pids → u.numPids = s.numPids → u.undef = s.undef →
      StmtsStruct bounds W rest u Q) :
    StmtsStruct bounds W (.ifThen (.constBool flag) body :: rest) s Q := by
  apply StmtsStruct.ifThen_cons (vc := Tile.scalar flag)
  · simp only [evalOp]
  · unfold Op.SafeAt; trivial
  · simp only [Tile.scalar]
    cases hb : flag
    · simp only [Bool.false_eq_true, ↓reduceIte]
      exact hrest s (helse hb) rfl rfl rfl
    · simp only [↓reduceIte]
      obtain ⟨u, hu, hw, hts, hp, hnp, hu', hInv⟩ := hthen hb
      exact ⟨u, hu, hw, hts, hp, hnp, hu', fun hp' hnp' hu'' => hrest u hInv hp' hnp' hu''⟩

/-- Continuation-passing `ifThenElse` on a static `Bool` flag: joins both branches at `Inv`. -/
private theorem StmtsStruct.ifThenElse_constBool {bounds : RegionBounds} {W : WriteFootprint}
    {flag : Bool} {tb eb rest : List Stmt} {s : BlockState} {Q Inv : BlockState → Prop}
    (hthen : flag = Bool.true → StmtsStruct bounds W tb s Inv)
    (helse : flag = Bool.false → StmtsStruct bounds W eb s Inv)
    (hrest : ∀ u, Inv u → u.pids = s.pids → u.numPids = s.numPids → u.undef = s.undef →
      StmtsStruct bounds W rest u Q) :
    StmtsStruct bounds W (.ifThenElse (.constBool flag) tb eb :: rest) s Q := by
  apply StmtsStruct.ifThenElse_cons (vc := Tile.scalar flag)
  · simp only [evalOp]
  · simp only [Op.SafeAt]
  · simp only [Tile.scalar]
    cases flag
    · simp only [Bool.false_eq_true, ↓reduceIte]
      obtain ⟨u, hu, hw, hts, hp, hnp, hu', hInv⟩ := helse rfl
      exact ⟨u, hu, hw, hts, hp, hnp, hu', fun hp' hnp' hu'' => hrest u hInv hp' hnp' hu''⟩
    · simp only [↓reduceIte]
      obtain ⟨u, hu, hw, hts, hp, hnp, hu', hInv⟩ := hthen rfl
      exact ⟨u, hu, hw, hts, hp, hnp, hu', fun hp' hnp' hu'' => hrest u hInv hp' hnp' hu''⟩

/-- Continuation-passing `ifThenElse` on `¬ Op.constBool b`: joins both branches at `Inv`. -/
private theorem StmtsStruct.ifThenElse_notConstBool {bounds : RegionBounds} {W : WriteFootprint}
    {b : Bool} {tb eb rest : List Stmt} {s : BlockState} {Q Inv : BlockState → Prop}
    (hthen : b = Bool.false → StmtsStruct bounds W tb s Inv)
    (helse : b = Bool.true → StmtsStruct bounds W eb s Inv)
    (hrest : ∀ u, Inv u → u.pids = s.pids → u.numPids = s.numPids → u.undef = s.undef →
      StmtsStruct bounds W rest u Q) :
    StmtsStruct bounds W (.ifThenElse (.boolNot (.constBool b)) tb eb :: rest) s Q := by
  apply StmtsStruct.ifThenElse_cons (vc := Tile.scalar (!b))
  · simp only [evalOp, Option.bind_eq_bind, Option.bind_some, Tile.uop, Tile.scalar]
  · unfold Op.SafeAt; unfold Op.SafeAt; trivial
  · cases hb : b
    · simp only [Bool.not_false, Tile.scalar, ↓reduceIte]
      obtain ⟨u, hu, hw, hts, hp, hnp, hu', hInv⟩ := hthen hb
      exact ⟨u, hu, hw, hts, hp, hnp, hu', fun hp' hnp' hu'' => hrest u hInv hp' hnp' hu''⟩
    · simp only [Bool.not_true, Tile.scalar, Bool.false_eq_true, ↓reduceIte]
      obtain ⟨u, hu, hw, hts, hp, hnp, hu', hInv⟩ := helse hb
      exact ⟨u, hu, hw, hts, hp, hnp, hu', fun hp' hnp' hu'' => hrest u hInv hp' hnp' hu''⟩

/-- Continuation-passing `ifThenElse` on a dynamic `Bool` condition: joins both branches at `Inv`. -/
private theorem StmtsStruct.ifThenElse_join {bounds : RegionBounds} {W : WriteFootprint}
    {cond : Op .bool []} {vc : Tile .bool []} {tb eb rest : List Stmt}
    {s : BlockState} {Q Inv : BlockState → Prop}
    (hc : evalOp cond s = some vc) (hcSafe : cond.SafeAt bounds s)
    (hthen : vc.data PUnit.unit = Bool.true → StmtsStruct bounds W tb s Inv)
    (helse : vc.data PUnit.unit = Bool.false → StmtsStruct bounds W eb s Inv)
    (hrest : ∀ u, Inv u → u.pids = s.pids → u.numPids = s.numPids → u.undef = s.undef →
      StmtsStruct bounds W rest u Q) :
    StmtsStruct bounds W (.ifThenElse cond tb eb :: rest) s Q := by
  apply StmtsStruct.ifThenElse_cons hc hcSafe
  cases h : vc.data PUnit.unit
  · simp only [Bool.false_eq_true, ↓reduceIte]
    obtain ⟨u, hu, hw, hts, hp, hnp, hu', hInv⟩ := helse h
    exact ⟨u, hu, hw, hts, hp, hnp, hu', fun hp' hnp' hu'' => hrest u hInv hp' hnp' hu''⟩
  · simp only [↓reduceIte]
    obtain ⟨u, hu, hw, hts, hp, hnp, hu', hInv⟩ := hthen h
    exact ⟨u, hu, hw, hts, hp, hnp, hu', fun hp' hnp' hu'' => hrest u hInv hp' hnp' hu''⟩

/-- Convert a per-program `StmtsStruct` proof into a `GridStructural` theorem witness. -/
private theorem mkGridStructural
    (ck : ComputeKernel) (g : Grid) (s : BlockState)
    (halg : ck.toAlgorithm? = Except.ok ck.toAlgKernel)
    (writes : GridIndex g → WriteFootprint)
    (bounds : RegionBounds)
    (hprog : ∀ idx : GridIndex g,
      StmtsStruct bounds (writes idx) ck.toAlgKernel.body (s.withGridIndex idx) (fun _ => True))
    (hdisj : ∀ i j : GridIndex g, i ≠ j → WriteFootprint.disjoint (writes i) (writes j)) :
    GridStructural ck g s writes bounds := by
  let frames : Kernel.GridFrames ck.toAlgKernel g s := fun idx =>
    { final := (hprog idx).choose
      writes := writes idx
      h_exec := (hprog idx).choose_spec.1
      h_writeWithin := (hprog idx).choose_spec.2.1 }
  have hts : ∀ idx : GridIndex g, ck.toAlgKernel.TraceSafe bounds (s.withGridIndex idx) :=
    fun idx => (hprog idx).choose_spec.2.2.1
  have hloc : ∀ s' : BlockState, s.AgreeOn bounds.Window s' →
      ∀ idx : GridIndex g, ∃ t t',
        exec ck.toAlgKernel (s.withGridIndex idx) = some t ∧
        exec ck.toAlgKernel (s'.withGridIndex idx) = some t' ∧
        t.AgreeOn bounds.Window t' := by
    intro s' hag idx
    have hagIdx : (s.withGridIndex idx).AgreeOn bounds.Window (s'.withGridIndex idx) :=
      ⟨hag.1, hag.2.1, rfl, hag.2.2.2.1, rfl⟩
    have hrel := exec_agreeOn bounds ck.toAlgKernel (s.withGridIndex idx) (s'.withGridIndex idx)
      (hts idx) hagIdx
    rw [(frames idx).h_exec] at hrel
    cases h2 : exec ck.toAlgKernel (s'.withGridIndex idx) with
    | none => rw [h2] at hrel; cases hrel
    | some t' =>
        rw [h2] at hrel
        cases hrel with
        | some hfin => exact ⟨(frames idx).final, t', (frames idx).h_exec, rfl, hfin⟩
  refine
    { alg_ok := halg
      launch_and_frame := ⟨Kernel.mergeFrames g s frames, ⟨⟨frames, hdisj, rfl⟩⟩, fun r o hout =>
        Kernel.mergeFrames_mem_unwritten r o (fun ⟨idx, hw⟩ => hout idx hw)⟩
      writes_disjoint := hdisj
      trace_safe := hts
      prog_locality := hloc
      grid_locality := ?_ }
  intro F₁ hL₁ hW₁ s' F₂ hag hL₂ hW₂
  have hregs : F₁.regs = F₂.regs := by
    rw [hL₁.h_final, hL₂.h_final]; exact hag.regs
  have hpids : F₁.pids = F₂.pids := by
    rw [hL₁.h_final, hL₂.h_final]; exact hag.pids
  have hundef : F₁.undef = F₂.undef := by
    rw [hL₁.h_final, hL₂.h_final]; exact hag.undef
  have hnum : F₁.numPids = F₂.numPids := by
    rw [hL₁.h_final, hL₂.h_final]; exact hag.numPids
  refine ⟨?_, hregs, hpids, hundef, hnum⟩
  intro r o hwin
  by_cases hwritten : ∃ idx : GridIndex g, writes idx (r, o)
  · rcases hwritten with ⟨idx, hw⟩
    have hw₁ : (hL₁.frames idx).writes (r, o) := (hW₁ idx).symm ▸ hw
    have hw₂ : (hL₂.frames idx).writes (r, o) := (hW₂ idx).symm ▸ hw
    rw [hL₁.observeOrdinaryCell idx r o hw₁, hL₂.observeOrdinaryCell idx r o hw₂]
    obtain ⟨t₁, t₂, he₁, he₂, hfin⟩ := hloc s' hag idx
    have eq₁ : (hL₁.frames idx).final = t₁ := Option.some.inj ((hL₁.frames idx).h_exec.symm.trans he₁)
    have eq₂ : (hL₂.frames idx).final = t₂ := Option.some.inj ((hL₂.frames idx).h_exec.symm.trans he₂)
    rw [eq₁, eq₂]
    exact hfin.mem hwin
  · have hnot₁ : ¬ Kernel.GridWriteFootprint hL₁.frames (r, o) := by
      rintro ⟨idx, hw⟩; exact hwritten ⟨idx, hW₁ idx ▸ hw⟩
    have hnot₂ : ¬ Kernel.GridWriteFootprint hL₂.frames (r, o) := by
      rintro ⟨idx, hw⟩; exact hwritten ⟨idx, hW₂ idx ▸ hw⟩
    rw [hL₁.observeUnwrittenCell r o hnot₁, hL₂.observeUnwrittenCell r o hnot₂]
    exact hag.mem hwin

/-! ### Stride and row-column arithmetic helpers -/

private theorem row_col_injective {r₁ r₂ c₁ c₂ stride : Nat}
    (hc₁ : c₁ < stride) (hc₂ : c₂ < stride)
    (heq : r₁ * stride + c₁ = r₂ * stride + c₂) : r₁ = r₂ := by
  have hpos : 0 < stride := by omega
  have hdiv : (r₁ * stride + c₁) / stride = (r₂ * stride + c₂) / stride :=
    congrArg (· / stride) heq
  rw [Nat.mul_comm r₁ stride, Nat.mul_comm r₂ stride,
    Nat.mul_add_div hpos, Nat.mul_add_div hpos,
    Nat.div_eq_of_lt hc₁, Nat.div_eq_of_lt hc₂, Nat.add_zero, Nat.add_zero] at hdiv
  exact hdiv

private theorem row_col_lt_mul {r M c stride : Nat}
    (hr : r < M) (hc : c < stride) : r * stride + c < M * stride := by
  have h := Nat.mul_le_mul_right stride hr
  rw [Nat.succ_mul] at h
  omega

private theorem row_col_2d_injective {s₁ s₂ h₁ h₂ c₁ c₂ H strideS strideH : Nat}
    (hh₁ : h₁ < H) (hh₂ : h₂ < H)
    (hc₁ : c₁ < strideH) (hc₂ : c₂ < strideH)
    (hSH : H * strideH ≤ strideS)
    (heq : s₁ * strideS + h₁ * strideH + c₁ = s₂ * strideS + h₂ * strideH + c₂) :
    s₁ = s₂ ∧ h₁ = h₂ := by
  have hb₁ : h₁ * strideH + c₁ < strideS := lt_of_lt_of_le (row_col_lt_mul hh₁ hc₁) hSH
  have hb₂ : h₂ * strideH + c₂ < strideS := lt_of_lt_of_le (row_col_lt_mul hh₂ hc₂) hSH
  have hs : s₁ = s₂ := row_col_injective hb₁ hb₂ (by omega)
  subst hs
  have hh : h₁ = h₂ := row_col_injective hc₁ hc₂ (by omega)
  exact ⟨rfl, hh⟩

/-! ### Grid index helpers (1D and 2D grids) -/

private theorem gridIndex1D_ne_pid0 {M : Nat} {i j : GridIndex ⟨[M]⟩} (hne : i ≠ j) :
    i.toPids 0 ≠ j.toPids 0 := by
  intro heq
  apply hne
  funext ax
  have hr : ({ dims := [M] } : Grid).rank = 1 := rfl
  have hlt : ax.val < 1 := by simpa only [hr] using ax.isLt
  have hax : ax = ⟨0, Nat.zero_lt_one⟩ := Fin.ext (by omega)
  subst hax
  have h1 : i.toPids 0 = (i ⟨0, Nat.zero_lt_one⟩).val :=
    GridIndex.toPids_in_rank i ⟨0, Nat.zero_lt_one⟩
  have h2 : j.toPids 0 = (j ⟨0, Nat.zero_lt_one⟩).val :=
    GridIndex.toPids_in_rank j ⟨0, Nat.zero_lt_one⟩
  exact Fin.ext (by omega)

private theorem gridIndex1D_pid0_lt {M : Nat} (i : GridIndex ⟨[M]⟩) :
    i.toPids 0 < M := by
  have h : i.toPids 0 = (i ⟨0, Nat.zero_lt_one⟩).val :=
    GridIndex.toPids_in_rank i ⟨0, Nat.zero_lt_one⟩
  have hlt : (i ⟨0, Nat.zero_lt_one⟩).val < M := (i ⟨0, Nat.zero_lt_one⟩).isLt
  omega

private theorem gridIndex2D_ne_pids {S H : Nat} {i j : GridIndex ⟨[S, H]⟩} (hne : i ≠ j) :
    i.toPids 0 ≠ j.toPids 0 ∨ i.toPids 1 ≠ j.toPids 1 := by
  by_contra h
  push Not at h
  apply hne
  funext ax
  have hr : ({ dims := [S, H] } : Grid).rank = 2 := rfl
  rcases ax with ⟨v, hv⟩
  have hlt : v < 2 := by simpa only [hr] using hv
  have h0 : v = 0 ∨ v = 1 := by omega
  rcases h0 with rfl | rfl
  · have h1 : i.toPids 0 = (i ⟨0, by rw [hr]; omega⟩).val :=
      GridIndex.toPids_in_rank i ⟨0, by rw [hr]; omega⟩
    have h2 : j.toPids 0 = (j ⟨0, by rw [hr]; omega⟩).val :=
      GridIndex.toPids_in_rank j ⟨0, by rw [hr]; omega⟩
    exact Fin.ext (by omega)
  · have h1 : i.toPids 1 = (i ⟨1, by rw [hr]; omega⟩).val :=
      GridIndex.toPids_in_rank i ⟨1, by rw [hr]; omega⟩
    have h2 : j.toPids 1 = (j ⟨1, by rw [hr]; omega⟩).val :=
      GridIndex.toPids_in_rank j ⟨1, by rw [hr]; omega⟩
    exact Fin.ext (by omega)

private theorem gridIndex2D_pid0_lt {S H : Nat} (i : GridIndex ⟨[S, H]⟩) :
    i.toPids 0 < S := by
  have hr : ({ dims := [S, H] } : Grid).rank = 2 := rfl
  have h : i.toPids 0 = (i ⟨0, by rw [hr]; omega⟩).val :=
    GridIndex.toPids_in_rank i ⟨0, by rw [hr]; omega⟩
  have hlt : (i ⟨0, by rw [hr]; omega⟩).val < S := (i ⟨0, by rw [hr]; omega⟩).isLt
  omega

private theorem gridIndex2D_pid1_lt {S H : Nat} (i : GridIndex ⟨[S, H]⟩) :
    i.toPids 1 < H := by
  have hr : ({ dims := [S, H] } : Grid).rank = 2 := rfl
  have h : i.toPids 1 = (i ⟨1, by rw [hr]; omega⟩).val :=
    GridIndex.toPids_in_rank i ⟨1, by rw [hr]; omega⟩
  have hlt : (i ⟨1, by rw [hr]; omega⟩).val < H := (i ⟨1, by rw [hr]; omega⟩).isLt
  omega

/-! ### Opaque expression evaluation (`HasEval`) and `WelfordSource` helpers -/

private theorem hasEval_of_eq {d : TileDType} {sh : TileShape} {e : Op d sh} {s : BlockState}
    {v : Tile d sh} (h : evalOp e s = some v) : HasEval e s := ⟨v, h⟩

private theorem hasEval_const (c : ℝ) (s : BlockState) : HasEval (.const c) s := by
  unfold HasEval; simp only [evalOp]; exact ⟨_, rfl⟩
private theorem hasEval_constFloat (fd : FloatDType) (c : ℝ) (s : BlockState) :
    HasEval (.constFloat fd c) s := by
  unfold HasEval; simp only [evalOp]; exact ⟨_, rfl⟩
private theorem hasEval_constNat (n : Nat) (s : BlockState) : HasEval (.constNat n) s := by
  unfold HasEval; simp only [evalOp]; exact ⟨_, rfl⟩
private theorem hasEval_constInt (n : Int) (s : BlockState) : HasEval (.constInt n) s := by
  unfold HasEval; simp only [evalOp]; exact ⟨_, rfl⟩
private theorem hasEval_constBool (b : Bool) (s : BlockState) : HasEval (.constBool b) s := by
  unfold HasEval; simp only [evalOp]; exact ⟨_, rfl⟩
private theorem hasEval_programId (ax : Nat) (s : BlockState) : HasEval (.programId ax) s := by
  unfold HasEval; simp only [evalOp]; exact ⟨_, rfl⟩
private theorem hasEval_arange (n : Nat) (s : BlockState) : HasEval (.arange n) s := by
  unfold HasEval; simp only [evalOp]; exact ⟨_, rfl⟩
private theorem hasEval_ptrBase (r : RegionName) (s : BlockState) : HasEval (.ptrBase r) s := by
  unfold HasEval; simp only [evalOp]; exact ⟨_, rfl⟩
private theorem hasEval_ref {d : TileDType} {sh : TileShape} {nm : RegName} {s : BlockState}
    (h : HasReg s d sh nm) : HasEval (.ref d sh nm) s := by
  rcases h with ⟨v, hv⟩; exact ⟨v, by simpa only [evalOp] using hv⟩

private theorem hasEval_broadcast {d : TileDType} {e : Op d []} (sh : TileShape) {s : BlockState}
    (h : HasEval e s) : HasEval (.broadcast e sh) s := by
  rcases h with ⟨v, hv⟩; unfold HasEval; simp only [evalOp, hv, Option.bind_eq_bind, Option.bind_some]; exact ⟨_, rfl⟩

private theorem hasEval_full {d : TileDType} (sh : TileShape) {e : Op d []} {s : BlockState}
    (h : HasEval e s) : HasEval (.full sh e) s := by
  rcases h with ⟨v, hv⟩; unfold HasEval; simp only [evalOp, hv, Option.bind_eq_bind, Option.bind_some]; exact ⟨_, rfl⟩

private theorem hasEval_withPrecision {fd : FloatDType} {p : IndexComputePrecision} {sh : TileShape}
    {e : Op fd.toTileDType sh} {s : BlockState}
    (h : HasEval e s) : HasEval (.withPrecision fd p e) s := by
  rcases h with ⟨v, hv⟩; exact ⟨v, by simpa only [evalOp] using hv⟩

private theorem hasEval_castFloat {src dst : FloatDType} {sh : TileShape}
    {e : Op src.toTileDType sh} {s : BlockState}
    (h : HasEval e s) : HasEval (.castFloat src dst e) s := by
  rcases h with ⟨v, hv⟩; unfold HasEval; simp only [evalOp, hv, Option.bind_eq_bind, Option.bind_some]; exact ⟨_, rfl⟩

private theorem hasEval_castFloat_real {src : FloatDType} {sh : TileShape}
    {e : Op src.toTileDType sh} {s : BlockState}
    (h : HasEval e s) : HasEval (d := .real) (.castFloat src .real e) s :=
  hasEval_castFloat h

private theorem hasEval_castFloat_bf16 {src : FloatDType} {sh : TileShape}
    {e : Op src.toTileDType sh} {s : BlockState}
    (h : HasEval e s) : HasEval (d := .bf16) (.castFloat src .bf16 e) s :=
  hasEval_castFloat h

private theorem hasEval_castNatToInt {sh : TileShape} {e : Op .nat sh} {s : BlockState}
    (h : HasEval e s) : HasEval (.castNatToInt e) s := by
  rcases h with ⟨v, hv⟩; unfold HasEval; simp only [evalOp, hv, Option.bind_eq_bind, Option.bind_some]; exact ⟨_, rfl⟩

private theorem hasEval_castIntToNat {sh : TileShape} {e : Op .int sh} {s : BlockState}
    (h : HasEval e s) : HasEval (.castIntToNat e) s := by
  rcases h with ⟨v, hv⟩; unfold HasEval; simp only [evalOp, hv, Option.bind_eq_bind, Option.bind_some]; exact ⟨_, rfl⟩

private theorem hasEval_natToReal {sh : TileShape} {e : Op .nat sh} {s : BlockState}
    (h : HasEval e s) : HasEval (.natToReal e) s := by
  rcases h with ⟨v, hv⟩; unfold HasEval; simp only [evalOp, hv, Option.bind_eq_bind, Option.bind_some]; exact ⟨_, rfl⟩

private theorem hasEval_intToReal {sh : TileShape} {e : Op .int sh} {s : BlockState}
    (h : HasEval e s) : HasEval (.intToReal e) s := by
  rcases h with ⟨v, hv⟩; unfold HasEval; simp only [evalOp, hv, Option.bind_eq_bind, Option.bind_some]; exact ⟨_, rfl⟩

private theorem hasEval_add {d : TileDType} {a b sh : TileShape} (nd : NumericDType d)
    (bc : Broadcast a b sh) {x : Op d a} {y : Op d b} {s : BlockState}
    (hx : HasEval x s) (hy : HasEval y s) : HasEval (.add nd bc x y) s := by
  rcases hx with ⟨vx, hvx⟩; rcases hy with ⟨vy, hvy⟩
  unfold HasEval; simp only [evalOp, hvx, hvy, Option.bind_eq_bind, Option.bind_some]; exact ⟨_, rfl⟩

private theorem hasEval_sub {d : TileDType} {a b sh : TileShape} (nd : NumericDType d)
    (bc : Broadcast a b sh) {x : Op d a} {y : Op d b} {s : BlockState}
    (hx : HasEval x s) (hy : HasEval y s) : HasEval (.sub nd bc x y) s := by
  rcases hx with ⟨vx, hvx⟩; rcases hy with ⟨vy, hvy⟩
  unfold HasEval; simp only [evalOp, hvx, hvy, Option.bind_eq_bind, Option.bind_some]; exact ⟨_, rfl⟩

private theorem hasEval_mul {d : TileDType} {a b sh : TileShape} (nd : NumericDType d)
    (bc : Broadcast a b sh) {x : Op d a} {y : Op d b} {s : BlockState}
    (hx : HasEval x s) (hy : HasEval y s) : HasEval (.mul nd bc x y) s := by
  rcases hx with ⟨vx, hvx⟩; rcases hy with ⟨vy, hvy⟩
  unfold HasEval; simp only [evalOp, hvx, hvy, Option.bind_eq_bind, Option.bind_some]; exact ⟨_, rfl⟩

private theorem hasEval_div {d : TileDType} {a b sh : TileShape} (nd : NumericDType d)
    (bc : Broadcast a b sh) {x : Op d a} {y : Op d b} {s : BlockState}
    (hx : HasEval x s) (hy : HasEval y s) : HasEval (.div nd bc x y) s := by
  rcases hx with ⟨vx, hvx⟩; rcases hy with ⟨vy, hvy⟩
  unfold HasEval; simp only [evalOp, hvx, hvy, Option.bind_eq_bind, Option.bind_some]; exact ⟨_, rfl⟩

private theorem hasEval_sqrt {sh : TileShape} {x : Op .real sh} {s : BlockState}
    (hx : HasEval x s) : HasEval (.sqrt x) s := by
  rcases hx with ⟨vx, hvx⟩
  exact ⟨_, by simp only [evalOp, hvx, Option.bind_eq_bind, Option.bind_some]; rfl⟩

private theorem hasEval_rsqrt {sh : TileShape} {x : Op .real sh} {s : BlockState}
    (hx : HasEval x s) : HasEval (.rsqrt x) s := by
  rcases hx with ⟨vx, hvx⟩
  exact ⟨_, by simp only [evalOp, hvx, Option.bind_eq_bind, Option.bind_some]; rfl⟩

private theorem hasEval_libdeviceRsqrt {sh : TileShape} {x : Op .real sh} {s : BlockState}
    (hx : HasEval x s) : HasEval (.libdeviceRsqrt x) s := by
  rcases hx with ⟨vx, hvx⟩
  exact ⟨_, by simp only [evalOp, hvx, Option.bind_eq_bind, Option.bind_some]; rfl⟩

private theorem hasEval_eq {d : TileDType} {a b sh : TileShape} (cd : ComparableDType d)
    (bc : Broadcast a b sh) {x : Op d a} {y : Op d b} {s : BlockState}
    (hx : HasEval x s) (hy : HasEval y s) : HasEval (.eq cd bc x y) s := by
  rcases hx with ⟨vx, hvx⟩; rcases hy with ⟨vy, hvy⟩
  exact ⟨_, by simp only [evalOp, hvx, hvy, Option.bind_eq_bind, Option.bind_some]; rfl⟩

private theorem hasEval_lt {d : TileDType} {a b sh : TileShape} (cd : ComparableDType d)
    (bc : Broadcast a b sh) {x : Op d a} {y : Op d b} {s : BlockState}
    (hx : HasEval x s) (hy : HasEval y s) : HasEval (.lt cd bc x y) s := by
  rcases hx with ⟨vx, hvx⟩; rcases hy with ⟨vy, hvy⟩
  exact ⟨_, by simp only [evalOp, hvx, hvy, Option.bind_eq_bind, Option.bind_some]; rfl⟩

private theorem hasEval_gt {d : TileDType} {a b sh : TileShape} (cd : ComparableDType d)
    (bc : Broadcast a b sh) {x : Op d a} {y : Op d b} {s : BlockState}
    (hx : HasEval x s) (hy : HasEval y s) : HasEval (.gt cd bc x y) s := by
  rcases hx with ⟨vx, hvx⟩; rcases hy with ⟨vy, hvy⟩
  exact ⟨_, by simp only [evalOp, hvx, hvy, Option.bind_eq_bind, Option.bind_some]; rfl⟩

private theorem hasEval_where {d : TileDType} {sh : TileShape}
    {c : Op .bool sh} {x y : Op d sh} {s : BlockState}
    (hc : HasEval c s) (hx : HasEval x s) (hy : HasEval y s) : HasEval (.where c x y) s := by
  rcases hc with ⟨vc, hvc⟩; rcases hx with ⟨vx, hvx⟩; rcases hy with ⟨vy, hvy⟩
  unfold HasEval
  simp only [evalOp, hvc, hvx, hvy, Option.bind_eq_bind, Option.bind_some]
  exact ⟨_, rfl⟩

private theorem hasEval_ite {d : TileDType} {sh : TileShape}
    {c : Op .bool []} {x y : Op d sh} {s : BlockState}
    (hc : HasEval c s) (hx : HasEval x s) (hy : HasEval y s) : HasEval (.ite c x y) s := by
  rcases hc with ⟨vc, hvc⟩; rcases hx with ⟨vx, hvx⟩; rcases hy with ⟨vy, hvy⟩
  unfold HasEval
  simp only [evalOp, hvc, Option.bind_eq_bind, Option.bind_some]
  cases vc.data PUnit.unit
  · exact ⟨vy, hvy⟩
  · exact ⟨vx, hvx⟩

private theorem hasEval_ite_true {d : TileDType} {sh : TileShape}
    {c : Op .bool []} {x y : Op d sh} {s : BlockState}
    (hc : evalOp c s = some (Tile.scalar Bool.true)) (hx : HasEval x s) :
    HasEval (.ite c x y) s := by
  rcases hx with ⟨vx, hvx⟩
  unfold HasEval
  simp only [evalOp, hc, Tile.scalar, Option.bind_eq_bind, Option.bind_some]
  exact ⟨vx, hvx⟩

private theorem hasEval_ite_false {d : TileDType} {sh : TileShape}
    {c : Op .bool []} {x y : Op d sh} {s : BlockState}
    (hc : evalOp c s = some (Tile.scalar Bool.false)) (hy : HasEval y s) :
    HasEval (.ite c x y) s := by
  rcases hy with ⟨vy, hvy⟩
  unfold HasEval
  simp only [evalOp, hc, Tile.scalar, Option.bind_eq_bind, Option.bind_some]
  exact ⟨vy, hvy⟩

private theorem hasEval_mod {d : TileDType} {a b sh : TileShape} (id : IntegralDType d)
    (bc : Broadcast a b sh) {x : Op d a} {y : Op d b} {s : BlockState}
    (hx : HasEval x s) (hy : HasEval y s) : HasEval (.mod id bc x y) s := by
  rcases hx with ⟨vx, hvx⟩; rcases hy with ⟨vy, hvy⟩
  exact ⟨_, by simp only [evalOp, hvx, hvy, Option.bind_eq_bind, Option.bind_some]; rfl⟩

private theorem region_cast_self (r : RegionName) : Region.cast r = r := rfl

private theorem region_cast_cast {d : TileDType} (r : RegionName) :
    Region.cast (Region.cast r : Region d) = r := rfl

private theorem int_mul_nat_toNat {a : Int} (ha : 0 ≤ a) (b : Nat) :
    (a * (b : Int)).toNat = a.toNat * b := by
  conv_lhs => rw [show a = (a.toNat : Int) by omega]
  rw [← Int.natCast_mul, Int.toNat_natCast]

private theorem int_add_mul_nat_toNat {a : Int} (ha : 0 ≤ a) (d r : Nat) :
    (a + (d : Int) * (r : Int)).toNat = r * d + a.toNat := by
  conv_lhs => rw [show a = (a.toNat : Int) by omega]
  rw [← Int.natCast_mul, ← Int.natCast_add, Int.toNat_natCast, Nat.add_comm, Nat.mul_comm]

private theorem evalOp_expandDim_arange_1 (n : Nat) (h : 1 < ([n] : TileShape).length + 1) (s : BlockState) :
    evalOp (dtype := .nat) (shape := [n, 1]) (.expandDim ⟨1, h⟩ (.arange n)) s =
      some (Tile.expandDim (shape := [n]) ⟨1, h⟩ (Tile.vec (fun i : Fin n => i.val))) := by
  trans (do let v ← evalOp (.arange n) s; some (Tile.expandDim (shape := [n]) ⟨1, h⟩ v))
  · exact evalOp_expandDim (shape := [n]) ⟨1, h⟩ (.arange n) s
  · simp only [evalOp, Option.bind_eq_bind, Option.bind_some]; rfl

private theorem evalOp_expandDim_arange_0 (n : Nat) (h : 0 < ([n] : TileShape).length + 1) (s : BlockState) :
    evalOp (dtype := .nat) (shape := [1, n]) (.expandDim ⟨0, h⟩ (.arange n)) s =
      some (Tile.expandDim (shape := [n]) ⟨0, h⟩ (Tile.vec (fun i : Fin n => i.val))) := by
  trans (do let v ← evalOp (.arange n) s; some (Tile.expandDim (shape := [n]) ⟨0, h⟩ v))
  · exact evalOp_expandDim (shape := [n]) ⟨0, h⟩ (.arange n) s
  · simp only [evalOp, Option.bind_eq_bind, Option.bind_some]; rfl

private theorem rand_u32_inRange (x : Int) :
    Random.IntegerType.u32.inRange (Int.ofNat (Int.toNat (x % (2 ^ 32 : Int)))) = Bool.true := by
  simp only [Random.IntegerType.inRange, decide_eq_true_eq, Int.ofNat_eq_natCast]
  have hpos : (0 : Int) < (2 : Int) ^ 32 := pow_pos (by norm_num) 32
  have hmod_nn : (0 : Int) ≤ x % ((2 : Int) ^ 32) := Int.emod_nonneg _ (ne_of_gt hpos)
  have hmod_lt : x % ((2 : Int) ^ 32) < (2 : Int) ^ 32 := Int.emod_lt_of_pos _ hpos
  rw [Int.toNat_of_nonneg hmod_nn]
  exact ⟨hmod_nn, hmod_lt⟩

private theorem rand_i32_arange_inRange {BN : Nat} (hB : Random.ArangeSizeDomain BN)
    (j : Fin (Random.i32ArangeSize BN hB)) :
    Random.IntegerType.i32.inRange (Int.ofNat j.val) = Bool.true := by
  simp only [Random.IntegerType.inRange, decide_eq_true_eq, Int.ofNat_eq_natCast]
  have h31nn : (0 : Int) ≤ (2 : Int) ^ 31 := pow_nonneg (by norm_num) 31
  have h10 : (2 : Int) ^ 10 = 1024 := by norm_num
  have h20 : (1048576 : Int) = (2 : Int) ^ 20 := by
    calc (1048576 : Int) = 1024 * 1024 := by norm_num
      _ = (2 : Int) ^ 10 * (2 : Int) ^ 10 := by rw [h10]
      _ = (2 : Int) ^ 20 := by rw [← pow_add]
  have h20_lt : (2 : Int) ^ 20 < (2 : Int) ^ 31 :=
    pow_lt_pow_right₀ (by norm_num) (by norm_num)
  have hj_lt : (j.val : Int) < (1048576 : Int) := by
    exact_mod_cast lt_of_lt_of_le j.isLt hB.2.1
  exact ⟨le_trans (Int.neg_nonpos_of_nonneg h31nn) (Int.natCast_nonneg j.val),
    lt_trans hj_lt (h20 ▸ h20_lt)⟩

private theorem hasEval_rand_of_valid {cfg : Random.SourceProfile} {sh : TileShape}
    {seedOp : Op .int []} {offsOp : Op .int sh} {s : BlockState}
    {vseed : Tile .int []} {voffs : Tile .int sh}
    (hseed : evalOp seedOp s = some vseed)
    (hoffs : evalOp offsOp s = some voffs)
    (hvalid : cfg.inputsValid (vseed.data PUnit.unit) voffs.data = Bool.true) :
    HasEval (.rand cfg seedOp offsOp) s := by
  unfold HasEval
  simp only [evalOp, hseed, hoffs, Option.bind_eq_bind, Option.bind_some, hvalid, ↓reduceIte]
  exact ⟨_, rfl⟩

private theorem hasEval_rand_u32_arange {BN nRounds : Nat} {hB : Random.ArangeSizeDomain BN}
    {seedOp : Op .int []} {offsOp : Op .nat [Random.i32ArangeSize BN hB]} {s : BlockState}
    (hseed : HasEval seedOp s)
    (hoffs : evalOp offsOp s = some (Tile.vec (fun j : Fin (Random.i32ArangeSize BN hB) => j.val))) :
    HasEval (.rand { seedType := .u32, offsetType := .i32, nRounds := nRounds }
      (Op.intToUnsigned 32 seedOp).castNatToInt offsOp.castNatToInt) s := by
  rcases hseed with ⟨vs, hvs⟩
  apply hasEval_rand_of_valid
    (vseed := Tile.scalar (Int.ofNat (Int.toNat (vs.data PUnit.unit % (2 ^ 32 : Int)))))
    (voffs := Tile.vec (fun j : Fin (Random.i32ArangeSize BN hB) => Int.ofNat j.val))
  · simp only [evalOp, Op.intToUnsigned, hvs, Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; rintro ⟨⟩
    simp only [Tile.bop, Tile.scalar, IntegralDType.mod, IntegerExpr.same_left]
  · simp only [evalOp, hoffs, Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; rintro ⟨j, ⟨⟩⟩
    simp only [Tile.vec]
  · rw [Random.SourceProfile.inputsValid_iff]
    constructor
    · exact rand_u32_inRange (vs.data PUnit.unit)
    · rintro ⟨j, ⟨⟩⟩
      exact rand_i32_arange_inRange hB j

private theorem hasEval_ptrAdd {a b sh : TileShape} (bc : Broadcast a b sh)
    {p : Op .ptr a} {off : Op .nat b} {s : BlockState}
    (hp : HasEval p s) (ho : HasEval off s) : HasEval (.ptrAdd bc p off) s := by
  rcases hp with ⟨vp, hvp⟩; rcases ho with ⟨vo, hvo⟩
  unfold HasEval
  simp only [evalOp, hvp, hvo, Option.bind_eq_bind, Option.bind_some]
  exact ⟨_, rfl⟩

private theorem hasEval_le {d : TileDType} {a b sh : TileShape} (cd : ComparableDType d)
    (bc : Broadcast a b sh) {x : Op d a} {y : Op d b} {s : BlockState}
    (hx : HasEval x s) (hy : HasEval y s) : HasEval (.le cd bc x y) s := by
  rcases hx with ⟨vx, hvx⟩; rcases hy with ⟨vy, hvy⟩
  exact ⟨_, by simp only [evalOp, hvx, hvy, Option.bind_eq_bind, Option.bind_some]; rfl⟩

private theorem hasEval_ge {d : TileDType} {a b sh : TileShape} (cd : ComparableDType d)
    (bc : Broadcast a b sh) {x : Op d a} {y : Op d b} {s : BlockState}
    (hx : HasEval x s) (hy : HasEval y s) : HasEval (.ge cd bc x y) s := by
  rcases hx with ⟨vx, hvx⟩; rcases hy with ⟨vy, hvy⟩
  exact ⟨_, by simp only [evalOp, hvx, hvy, Option.bind_eq_bind, Option.bind_some]; rfl⟩

private theorem hasEval_ne {d : TileDType} {a b sh : TileShape} (cd : ComparableDType d)
    (bc : Broadcast a b sh) {x : Op d a} {y : Op d b} {s : BlockState}
    (hx : HasEval x s) (hy : HasEval y s) : HasEval (.ne cd bc x y) s := by
  rcases hx with ⟨vx, hvx⟩; rcases hy with ⟨vy, hvy⟩
  exact ⟨_, by simp only [evalOp, hvx, hvy, Option.bind_eq_bind, Option.bind_some]; rfl⟩

private theorem hasEval_boolAnd {a b sh : TileShape} (bc : Broadcast a b sh)
    {x : Op .bool a} {y : Op .bool b} {s : BlockState}
    (hx : HasEval x s) (hy : HasEval y s) : HasEval (.boolAnd bc x y) s := by
  rcases hx with ⟨vx, hvx⟩; rcases hy with ⟨vy, hvy⟩
  unfold HasEval; simp only [evalOp, hvx, hvy, Option.bind_eq_bind, Option.bind_some]; exact ⟨_, rfl⟩

private theorem hasEval_boolOr {a b sh : TileShape} (bc : Broadcast a b sh)
    {x : Op .bool a} {y : Op .bool b} {s : BlockState}
    (hx : HasEval x s) (hy : HasEval y s) : HasEval (.boolOr bc x y) s := by
  rcases hx with ⟨vx, hvx⟩; rcases hy with ⟨vy, hvy⟩
  unfold HasEval; simp only [evalOp, hvx, hvy, Option.bind_eq_bind, Option.bind_some]; exact ⟨_, rfl⟩

private theorem hasEval_boolNot {sh : TileShape} {x : Op .bool sh} {s : BlockState}
    (hx : HasEval x s) : HasEval (.boolNot x) s := by
  rcases hx with ⟨vx, hvx⟩
  unfold HasEval; simp only [evalOp, hvx, Option.bind_eq_bind, Option.bind_some]; exact ⟨_, rfl⟩

private theorem hasEval_reduceSum {sh : TileShape} (ax : Fin sh.length) (kd : Bool)
    {x : Op .real sh} {s : BlockState} (hx : HasEval x s) :
    HasEval (.reduceSum ax kd x) s := by
  rcases hx with ⟨vx, hvx⟩
  exact ⟨_, by simp only [evalOp, hvx, Option.bind_eq_bind, Option.bind_some]; rfl⟩

private theorem hasEval_reduceSumTyped (fd : FloatDType) {sh : TileShape} (ax : Fin sh.length)
    (kd : Bool) {x : Op fd.toTileDType sh} {s : BlockState} (hx : HasEval x s) :
    HasEval (.reduceSumTyped fd ax kd x) s := by
  rcases hx with ⟨vx, hvx⟩
  exact ⟨_, by simp only [evalOp, hvx, Option.bind_eq_bind, Option.bind_some]; rfl⟩

private theorem hasEval_expandDim {d : TileDType} {sh : TileShape} (ax : Fin (sh.length + 1))
    {x : Op d sh} {s : BlockState} (hx : HasEval x s) : HasEval (.expandDim ax x) s := by
  rcases hx with ⟨vx, hvx⟩
  exact ⟨_, by simp only [evalOp, hvx, Option.bind_eq_bind, Option.bind_some]; rfl⟩

private theorem hasEval_reshape {d : TileDType} {sh₁ : TileShape} (sh₂ : TileShape)
    {x : Op d sh₁} {s : BlockState} (hx : HasEval x s) : HasEval (.reshape sh₂ x) s := by
  rcases hx with ⟨vx, hvx⟩
  exact ⟨_, by simp only [evalOp, hvx, Option.bind_eq_bind, Option.bind_some]; rfl⟩

private theorem hasEval_remap {d : TileDType} {sh₁ : TileShape} (sh₂ : TileShape)
    (f : TileIndex sh₂ → TileIndex sh₁) {x : Op d sh₁} {s : BlockState}
    (hx : HasEval x s) : HasEval (.remap sh₂ f x) s := by
  rcases hx with ⟨vx, hvx⟩
  exact ⟨_, by simp only [evalOp, hvx, Option.bind_eq_bind, Option.bind_some]; rfl⟩

private theorem hasEval_load_ptr_none (d : TileDType) {sh : TileShape}
    {ptr : Op .ptr sh} (pad : PaddingOption) {s : BlockState}
    (hptr : HasEval ptr s) : HasEval (.load d (.ptr ptr) .none pad) s := by
  rcases hptr with ⟨vp, hvp⟩
  unfold HasEval
  simp only [evalOp, hvp, Option.bind_eq_bind, Option.bind_some]
  exact ⟨_, rfl⟩

private theorem hasEval_load_ptr_mask (d : TileDType) {sh : TileShape}
    {ptr : Op .ptr sh} {m : Op .bool sh} (pad : PaddingOption) {s : BlockState}
    (hptr : HasEval ptr s) (hm : HasEval m s) : HasEval (.load d (.ptr ptr) (.mask m) pad) s := by
  rcases hptr with ⟨vp, hvp⟩; rcases hm with ⟨vm, hvm⟩
  unfold HasEval
  simp only [evalOp, hvp, hvm, Option.bind_eq_bind, Option.bind_some]
  exact ⟨_, rfl⟩

private theorem hasEval_load_ptr_maskOther (d : TileDType) {sh : TileShape}
    {ptr : Op .ptr sh} {m : Op .bool sh} {o : Op d sh} (pad : PaddingOption) {s : BlockState}
    (hptr : HasEval ptr s) (hm : HasEval m s) (ho : HasEval o s) :
    HasEval (.load d (.ptr ptr) (.maskOther m o) pad) s := by
  rcases hptr with ⟨vp, hvp⟩; rcases hm with ⟨vm, hvm⟩; rcases ho with ⟨vo, hvo⟩
  unfold HasEval
  simp only [evalOp, hvp, hvm, hvo, Option.bind_eq_bind, Option.bind_some]
  exact ⟨_, rfl⟩

private theorem hasEval_load_region_none (d : TileDType) {sh : TileShape}
    (reg : Region d) {off : Op .nat sh} (pad : PaddingOption) {s : BlockState}
    (hoff : HasEval off s) : HasEval (.load d (.region reg off) .none pad) s := by
  rcases hoff with ⟨vo, hvo⟩
  unfold HasEval
  simp only [evalOp, hvo, Option.bind_eq_bind, Option.bind_some]
  exact ⟨_, rfl⟩

private theorem hasEval_load_region_mask (d : TileDType) {sh : TileShape}
    (reg : Region d) {off : Op .nat sh} {m : Op .bool sh} (pad : PaddingOption) {s : BlockState}
    (hoff : HasEval off s) (hm : HasEval m s) :
    HasEval (.load d (.region reg off) (.mask m) pad) s := by
  rcases hoff with ⟨vo, hvo⟩; rcases hm with ⟨vm, hvm⟩
  unfold HasEval
  simp only [evalOp, hvo, hvm, Option.bind_eq_bind, Option.bind_some]
  exact ⟨_, rfl⟩

private theorem hasEval_load_region_maskOther (d : TileDType) {sh : TileShape}
    (reg : Region d) {off : Op .nat sh} {m : Op .bool sh} {other : Op d sh}
    (pad : PaddingOption) {s : BlockState}
    (hoff : HasEval off s) (hm : HasEval m s) (ho : HasEval other s) :
    HasEval (.load d (.region reg off) (.maskOther m other) pad) s := by
  rcases hoff with ⟨vo, hvo⟩; rcases hm with ⟨vm, hvm⟩; rcases ho with ⟨vot, hvot⟩
  unfold HasEval
  simp only [evalOp, hvo, hvm, hvot, Option.bind_eq_bind, Option.bind_some]
  exact ⟨_, rfl⟩

/-- Parametric ordered-sum evaluation totality for any `WelfordSource.Tree`. -/
private theorem welford_sum_hasEval {B : Nat} (input : Op .real [1, B]) (s : BlockState)
    (hi : HasEval input s) :
    ∀ (tree : DSL.WelfordSource.Tree B),
      HasEval (DSL.WelfordSource.sumExpression input tree) s
  | .leaf _ => hasEval_remap [] _ hi
  | .node l r =>
      hasEval_add .real .nil (welford_sum_hasEval input s hi l) (welford_sum_hasEval input s hi r)

/-- Parametric ordered-sum `Op.SafeAt` for any `WelfordSource.Tree`. -/
private theorem welford_sum_safeAt {B : Nat} (bounds : RegionBounds)
    (input : Op .real [1, B]) (s : BlockState) (hi : input.SafeAt bounds s) :
    ∀ (tree : DSL.WelfordSource.Tree B),
      (DSL.WelfordSource.sumExpression input tree).SafeAt bounds s
  | .leaf _ => by simpa only [DSL.WelfordSource.sumExpression, Op.SafeAt] using hi
  | .node l r => by
      simp only [DSL.WelfordSource.sumExpression, Op.SafeAt]
      exact ⟨welford_sum_safeAt bounds input s hi l, welford_sum_safeAt bounds input s hi r⟩

/-- Parametric Welford combine totality. -/
private theorem welford_combine_hasEval (s : BlockState)
    {l r : DSL.WelfordSource.Triple (Op .real [])}
    (hl : HasEval l.mean s ∧ HasEval l.m2 s ∧ HasEval l.weight s)
    (hr : HasEval r.mean s ∧ HasEval r.m2 s ∧ HasEval r.weight s) :
    let c := DSL.WelfordSource.combine l r
    HasEval c.mean s ∧ HasEval c.m2 s ∧ HasEval c.weight s := by
  have hzero : HasEval (Op.const 0.0) s := hasEval_const 0.0 s
  have hdelta : HasEval (Op.where (.eq .real .nil l.mean r.mean) (.const 0.0)
      (.sub .real .nil r.mean l.mean)) s :=
    hasEval_where (hasEval_eq .real .nil hl.1 hr.1) hzero (hasEval_sub .real .nil hr.1 hl.1)
  have hweight : HasEval (Op.add .real .nil l.weight r.weight) s :=
    hasEval_add .real .nil hl.2.2 hr.2.2
  have hratio : HasEval (Op.where (.eq .real .nil (Op.add .real .nil l.weight r.weight) (.const 0.0))
      (.const 0.0) (.div .real .nil r.weight (Op.add .real .nil l.weight r.weight))) s :=
    hasEval_where (hasEval_eq .real .nil hweight hzero) hzero (hasEval_div .real .nil hr.2.2 hweight)
  refine ⟨?_, ?_, hweight⟩
  · exact hasEval_add .real .nil hl.1 (hasEval_mul .real .nil hdelta hratio)
  · exact hasEval_add .real .nil (hasEval_add .real .nil hl.2.1 hr.2.1)
      (hasEval_mul .real .nil (hasEval_mul .real .nil (hasEval_mul .real .nil hdelta hdelta) hl.2.2) hratio)

/-- Parametric Welford tree evaluation totality for any `WelfordSource.Tree`. -/
private theorem welford_expr_hasEval {B : Nat} (mean m2 weight : Op .real [1, B]) (s : BlockState)
    (hm : HasEval mean s) (hm2 : HasEval m2 s) (hw : HasEval weight s) :
    ∀ (tree : DSL.WelfordSource.Tree B),
      let t := DSL.WelfordSource.expressions mean m2 weight tree
      HasEval t.mean s ∧ HasEval t.m2 s ∧ HasEval t.weight s
  | .leaf _ => ⟨hasEval_remap [] _ hm, hasEval_remap [] _ hm2, hasEval_remap [] _ hw⟩
  | .node l r =>
      welford_combine_hasEval s (welford_expr_hasEval mean m2 weight s hm hm2 hw l)
        (welford_expr_hasEval mean m2 weight s hm hm2 hw r)

/-- Parametric Welford combine `Op.SafeAt`. -/
private theorem welford_combine_safeAt (bounds : RegionBounds) (s : BlockState)
    {l r : DSL.WelfordSource.Triple (Op .real [])}
    (hl : l.mean.SafeAt bounds s ∧ l.m2.SafeAt bounds s ∧ l.weight.SafeAt bounds s)
    (hr : r.mean.SafeAt bounds s ∧ r.m2.SafeAt bounds s ∧ r.weight.SafeAt bounds s) :
    let c := DSL.WelfordSource.combine l r
    c.mean.SafeAt bounds s ∧ c.m2.SafeAt bounds s ∧ c.weight.SafeAt bounds s := by
  simp only [DSL.WelfordSource.combine, Op.SafeAt]
  tauto

/-- Parametric Welford tree `Op.SafeAt` for any `WelfordSource.Tree`. -/
private theorem welford_expr_safeAt {B : Nat} (bounds : RegionBounds)
    (mean m2 weight : Op .real [1, B]) (s : BlockState)
    (hm : mean.SafeAt bounds s) (hm2 : m2.SafeAt bounds s) (hw : weight.SafeAt bounds s) :
    ∀ (tree : DSL.WelfordSource.Tree B),
      let t := DSL.WelfordSource.expressions mean m2 weight tree
      t.mean.SafeAt bounds s ∧ t.m2.SafeAt bounds s ∧ t.weight.SafeAt bounds s
  | .leaf _ => by
      simp only [DSL.WelfordSource.expressions, Op.SafeAt]
      exact ⟨hm, hm2, hw⟩
  | .node l r =>
      welford_combine_safeAt bounds s
        (welford_expr_safeAt bounds mean m2 weight s hm hm2 hw l)
        (welford_expr_safeAt bounds mean m2 weight s hm hm2 hw r)

private theorem hasReg_setReg_same {s : BlockState} {d : TileDType} {sh : TileShape}
    {nm : RegName} {v : Tile d sh} :
    HasReg (s.setReg nm d sh v) d sh nm :=
  ⟨v, BlockState.setReg_same s nm d sh v⟩

private theorem hasReg_setReg_ne_name {s : BlockState} {d d' : TileDType} {sh sh' : TileShape}
    {nm nm' : RegName} {v : Tile d' sh'} (h : nm ≠ nm') (hr : HasReg s d sh nm) :
    HasReg (s.setReg nm' d' sh' v) d sh nm := by
  rcases hr with ⟨w, hw⟩
  exact ⟨w, by rw [BlockState.setReg_ne_name s nm' nm d' d sh' sh v h]; exact hw⟩

private theorem tile_eq_of_data {d : TileDType} {sh : TileShape} {a b : Tile d sh}
    (h : ∀ i, a.data i = b.data i) : a = b := by
  cases a; cases b; congr; funext i; exact h i

/-- Tactic to discharge `HasReg` through a chain of `BlockState.setReg` bindings. -/
local macro "solve_hasReg" : tactic =>
  `(tactic| repeat (first
    | assumption
    | exact hasReg_setReg_same
    | (apply hasReg_setReg_ne_name (by decide))))

/-- Tactic to discharge `HasEval` for opaque-FP / address / mask expressions without
    unfolding floating-point values. -/
local macro "solve_hasEval" : tactic =>
  `(tactic| repeat (first
    | assumption
    | exact hasEval_const _ _
    | exact hasEval_constFloat _ _ _
    | exact hasEval_constNat _ _
    | exact hasEval_constInt _ _
    | exact hasEval_constBool _ _
    | exact hasEval_programId _ _
    | exact hasEval_arange _ _
    | exact hasEval_ptrBase _ _
    | (apply hasEval_ref; solve_hasReg)
    | apply hasEval_broadcast
    | apply hasEval_full
    | apply hasEval_withPrecision
    | apply hasEval_castFloat_real
    | apply hasEval_castFloat_bf16
    | apply hasEval_castFloat
    | apply hasEval_castNatToInt
    | apply hasEval_castIntToNat
    | apply hasEval_natToReal
    | apply hasEval_intToReal
    | apply hasEval_add
    | apply hasEval_sub
    | apply hasEval_mul
    | apply hasEval_div
    | apply hasEval_sqrt
    | apply hasEval_rsqrt
    | apply hasEval_libdeviceRsqrt
    | apply hasEval_eq
    | apply hasEval_lt
    | apply hasEval_le
    | apply hasEval_gt
    | apply hasEval_ge
    | apply hasEval_ne
    | apply hasEval_boolAnd
    | apply hasEval_boolOr
    | apply hasEval_boolNot
    | apply hasEval_where
    | apply hasEval_ite
    | apply hasEval_ptrAdd
    | apply hasEval_reduceSum
    | refine hasEval_reduceSumTyped _ _ _ ?_
    | apply hasEval_expandDim
    | apply hasEval_reshape
    | apply hasEval_remap
    | apply hasEval_load_ptr_none
    | apply hasEval_load_ptr_mask
    | apply hasEval_load_ptr_maskOther
    | apply hasEval_load_region_none
    | apply hasEval_load_region_mask
    | apply hasEval_load_region_maskOther
    | apply welford_sum_hasEval))

private theorem safeAt_const (b : RegionBounds) (s : BlockState) (c : ℝ) :
    (Op.const c).SafeAt b s := by unfold Op.SafeAt; trivial
private theorem safeAt_constFloat (b : RegionBounds) (s : BlockState) (fd : FloatDType) (c : ℝ) :
    (Op.constFloat fd c).SafeAt b s := by unfold Op.SafeAt; trivial
private theorem safeAt_constNat (b : RegionBounds) (s : BlockState) (n : Nat) :
    (Op.constNat n).SafeAt b s := by unfold Op.SafeAt; trivial
private theorem safeAt_constInt (b : RegionBounds) (s : BlockState) (n : Int) :
    (Op.constInt n).SafeAt b s := by unfold Op.SafeAt; trivial
private theorem safeAt_constBool (b : RegionBounds) (s : BlockState) (x : Bool) :
    (Op.constBool x).SafeAt b s := by unfold Op.SafeAt; trivial
private theorem safeAt_programId (b : RegionBounds) (s : BlockState) (ax : Nat) :
    (Op.programId ax).SafeAt b s := by unfold Op.SafeAt; trivial
private theorem safeAt_arange (b : RegionBounds) (s : BlockState) (n : Nat) :
    (Op.arange n).SafeAt b s := by unfold Op.SafeAt; trivial
private theorem safeAt_ptrBase (b : RegionBounds) (s : BlockState) (r : RegionName) :
    (Op.ptrBase r).SafeAt b s := by unfold Op.SafeAt; trivial
private theorem safeAt_ref (b : RegionBounds) (s : BlockState)
    (d : TileDType) (sh : TileShape) (nm : RegName) :
    (Op.ref d sh nm).SafeAt b s := by unfold Op.SafeAt; trivial
private theorem safeAt_broadcast {b : RegionBounds} {s : BlockState} {d : TileDType}
    {sh : TileShape} {e : Op d []} (h : e.SafeAt b s) :
    (Op.broadcast e sh).SafeAt b s := by unfold Op.SafeAt; exact h
private theorem safeAt_full {b : RegionBounds} {s : BlockState} {d : TileDType}
    {sh : TileShape} {e : Op d []} (h : e.SafeAt b s) :
    (Op.full sh e).SafeAt b s := by unfold Op.SafeAt; exact h
private theorem safeAt_withPrecision {b : RegionBounds} {s : BlockState} {fd : FloatDType}
    {prec : IndexComputePrecision} {sh : TileShape} {e : Op fd.toTileDType sh}
    (h : e.SafeAt b s) : (Op.withPrecision fd prec e).SafeAt b s := by unfold Op.SafeAt; exact h
private theorem safeAt_castFloat {b : RegionBounds} {s : BlockState} {src dst : FloatDType}
    {sh : TileShape} {e : Op src.toTileDType sh}
    (h : e.SafeAt b s) : (Op.castFloat src dst e).SafeAt b s := by unfold Op.SafeAt; exact h
private theorem safeAt_castFloat_real {b : RegionBounds} {s : BlockState} {sh : TileShape}
    {e : Op .real sh} (h : e.SafeAt b s) :
    (Op.castFloat .real .real e).SafeAt b s := by unfold Op.SafeAt; exact h
private theorem safeAt_castNatToInt {b : RegionBounds} {s : BlockState} {sh : TileShape}
    {e : Op .nat sh} (h : e.SafeAt b s) : (Op.castNatToInt e).SafeAt b s := by unfold Op.SafeAt; exact h
private theorem safeAt_castIntToNat {b : RegionBounds} {s : BlockState} {sh : TileShape}
    {e : Op .int sh} (h : e.SafeAt b s) : (Op.castIntToNat e).SafeAt b s := by unfold Op.SafeAt; exact h
private theorem safeAt_natToReal {b : RegionBounds} {s : BlockState} {sh : TileShape}
    {e : Op .nat sh} (h : e.SafeAt b s) : (Op.natToReal e).SafeAt b s := by unfold Op.SafeAt; exact h
private theorem safeAt_intToReal {b : RegionBounds} {s : BlockState} {sh : TileShape}
    {e : Op .int sh} (h : e.SafeAt b s) : (Op.intToReal e).SafeAt b s := by unfold Op.SafeAt; exact h
private theorem safeAt_add {b : RegionBounds} {s : BlockState} {d : TileDType}
    {nd : NumericDType d} {a1 b1 sh : TileShape} {bc : Broadcast a1 b1 sh}
    {x : Op d a1} {y : Op d b1} (hx : x.SafeAt b s) (hy : y.SafeAt b s) :
    (Op.add nd bc x y).SafeAt b s := by unfold Op.SafeAt; exact ⟨hx, hy⟩
private theorem safeAt_sub {b : RegionBounds} {s : BlockState} {d : TileDType}
    {nd : NumericDType d} {a1 b1 sh : TileShape} {bc : Broadcast a1 b1 sh}
    {x : Op d a1} {y : Op d b1} (hx : x.SafeAt b s) (hy : y.SafeAt b s) :
    (Op.sub nd bc x y).SafeAt b s := by unfold Op.SafeAt; exact ⟨hx, hy⟩
private theorem safeAt_mul {b : RegionBounds} {s : BlockState} {d : TileDType}
    {nd : NumericDType d} {a1 b1 sh : TileShape} {bc : Broadcast a1 b1 sh}
    {x : Op d a1} {y : Op d b1} (hx : x.SafeAt b s) (hy : y.SafeAt b s) :
    (Op.mul nd bc x y).SafeAt b s := by unfold Op.SafeAt; exact ⟨hx, hy⟩
private theorem safeAt_div {b : RegionBounds} {s : BlockState} {d : TileDType}
    {nd : NumericDType d} {a1 b1 sh : TileShape} {bc : Broadcast a1 b1 sh}
    {x : Op d a1} {y : Op d b1} (hx : x.SafeAt b s) (hy : y.SafeAt b s) :
    (Op.div nd bc x y).SafeAt b s := by unfold Op.SafeAt; exact ⟨hx, hy⟩
private theorem safeAt_mod {b : RegionBounds} {s : BlockState} {d : TileDType}
    {id : IntegralDType d} {a1 b1 sh : TileShape} {bc : Broadcast a1 b1 sh}
    {x : Op d a1} {y : Op d b1} (hx : x.SafeAt b s) (hy : y.SafeAt b s) :
    (Op.mod id bc x y).SafeAt b s := by unfold Op.SafeAt; exact ⟨hx, hy⟩
private theorem safeAt_sqrt {b : RegionBounds} {s : BlockState} {sh : TileShape}
    {e : Op .real sh} (h : e.SafeAt b s) : (Op.sqrt e).SafeAt b s := by unfold Op.SafeAt; exact h
private theorem safeAt_rsqrt {b : RegionBounds} {s : BlockState} {sh : TileShape}
    {e : Op .real sh} (h : e.SafeAt b s) : (Op.rsqrt e).SafeAt b s := by unfold Op.SafeAt; exact h
private theorem safeAt_libdeviceRsqrt {b : RegionBounds} {s : BlockState} {sh : TileShape}
    {e : Op .real sh} (h : e.SafeAt b s) : (Op.libdeviceRsqrt e).SafeAt b s := by unfold Op.SafeAt; exact h
private theorem safeAt_eq {b : RegionBounds} {s : BlockState} {d : TileDType}
    {cd : ComparableDType d} {a1 b1 sh : TileShape} {bc : Broadcast a1 b1 sh}
    {x : Op d a1} {y : Op d b1} (hx : x.SafeAt b s) (hy : y.SafeAt b s) :
    (Op.eq cd bc x y).SafeAt b s := by unfold Op.SafeAt; exact ⟨hx, hy⟩
private theorem safeAt_ne {b : RegionBounds} {s : BlockState} {d : TileDType}
    {cd : ComparableDType d} {a1 b1 sh : TileShape} {bc : Broadcast a1 b1 sh}
    {x : Op d a1} {y : Op d b1} (hx : x.SafeAt b s) (hy : y.SafeAt b s) :
    (Op.ne cd bc x y).SafeAt b s := by unfold Op.SafeAt; exact ⟨hx, hy⟩
private theorem safeAt_lt {b : RegionBounds} {s : BlockState} {d : TileDType}
    {cd : ComparableDType d} {a1 b1 sh : TileShape} {bc : Broadcast a1 b1 sh}
    {x : Op d a1} {y : Op d b1} (hx : x.SafeAt b s) (hy : y.SafeAt b s) :
    (Op.lt cd bc x y).SafeAt b s := by unfold Op.SafeAt; exact ⟨hx, hy⟩
private theorem safeAt_le {b : RegionBounds} {s : BlockState} {d : TileDType}
    {cd : ComparableDType d} {a1 b1 sh : TileShape} {bc : Broadcast a1 b1 sh}
    {x : Op d a1} {y : Op d b1} (hx : x.SafeAt b s) (hy : y.SafeAt b s) :
    (Op.le cd bc x y).SafeAt b s := by unfold Op.SafeAt; exact ⟨hx, hy⟩
private theorem safeAt_gt {b : RegionBounds} {s : BlockState} {d : TileDType}
    {cd : ComparableDType d} {a1 b1 sh : TileShape} {bc : Broadcast a1 b1 sh}
    {x : Op d a1} {y : Op d b1} (hx : x.SafeAt b s) (hy : y.SafeAt b s) :
    (Op.gt cd bc x y).SafeAt b s := by unfold Op.SafeAt; exact ⟨hx, hy⟩
private theorem safeAt_ge {b : RegionBounds} {s : BlockState} {d : TileDType}
    {cd : ComparableDType d} {a1 b1 sh : TileShape} {bc : Broadcast a1 b1 sh}
    {x : Op d a1} {y : Op d b1} (hx : x.SafeAt b s) (hy : y.SafeAt b s) :
    (Op.ge cd bc x y).SafeAt b s := by unfold Op.SafeAt; exact ⟨hx, hy⟩
private theorem safeAt_boolAnd {b : RegionBounds} {s : BlockState}
    {a1 b1 sh : TileShape} {bc : Broadcast a1 b1 sh}
    {x : Op .bool a1} {y : Op .bool b1} (hx : x.SafeAt b s) (hy : y.SafeAt b s) :
    (Op.boolAnd bc x y).SafeAt b s := by unfold Op.SafeAt; exact ⟨hx, hy⟩
private theorem safeAt_boolOr {b : RegionBounds} {s : BlockState}
    {a1 b1 sh : TileShape} {bc : Broadcast a1 b1 sh}
    {x : Op .bool a1} {y : Op .bool b1} (hx : x.SafeAt b s) (hy : y.SafeAt b s) :
    (Op.boolOr bc x y).SafeAt b s := by unfold Op.SafeAt; exact ⟨hx, hy⟩
private theorem safeAt_boolNot {b : RegionBounds} {s : BlockState} {sh : TileShape}
    {x : Op .bool sh} (hx : x.SafeAt b s) : (Op.boolNot x).SafeAt b s := by unfold Op.SafeAt; exact hx
private theorem safeAt_where {b : RegionBounds} {s : BlockState} {d : TileDType} {sh : TileShape}
    {c : Op .bool sh} {x y : Op d sh}
    (hc : c.SafeAt b s) (hx : x.SafeAt b s) (hy : y.SafeAt b s) :
    (Op.where c x y).SafeAt b s := by unfold Op.SafeAt; exact ⟨hc, hx, hy⟩
private theorem safeAt_ite {b : RegionBounds} {s : BlockState} {d : TileDType} {sh : TileShape}
    {c : Op .bool []} {x y : Op d sh}
    (hc : c.SafeAt b s) (hx : x.SafeAt b s) (hy : y.SafeAt b s) :
    (Op.ite c x y).SafeAt b s := by unfold Op.SafeAt; exact ⟨hc, hx, hy⟩
private theorem safeAt_ptrAdd {b : RegionBounds} {s : BlockState}
    {a1 b1 sh : TileShape} {bc : Broadcast a1 b1 sh}
    {p : Op .ptr a1} {off : Op .nat b1} (hp : p.SafeAt b s) (ho : off.SafeAt b s) :
    (Op.ptrAdd bc p off).SafeAt b s := by unfold Op.SafeAt; exact ⟨hp, ho⟩
private theorem safeAt_reduceSum {b : RegionBounds} {s : BlockState} {sh : TileShape}
    {ax : Fin sh.length} {kd : Bool} {x : Op .real sh}
    (hx : x.SafeAt b s) : (Op.reduceSum ax kd x).SafeAt b s := by unfold Op.SafeAt; exact hx
private theorem safeAt_reduceSumTyped {b : RegionBounds} {s : BlockState} {fd : FloatDType}
    {sh : TileShape} {ax : Fin sh.length} {kd : Bool} {x : Op fd.toTileDType sh}
    (hx : x.SafeAt b s) : (Op.reduceSumTyped fd ax kd x).SafeAt b s := by unfold Op.SafeAt; exact hx
private theorem safeAt_expandDim {b : RegionBounds} {s : BlockState} {d : TileDType}
    {sh : TileShape} {ax : Fin (sh.length + 1)} {x : Op d sh}
    (hx : x.SafeAt b s) : (Op.expandDim ax x).SafeAt b s := by unfold Op.SafeAt; exact hx
private theorem safeAt_reshape {b : RegionBounds} {s : BlockState} {d : TileDType}
    {sh1 sh2 : TileShape} {x : Op d sh1}
    (hx : x.SafeAt b s) : (Op.reshape sh2 x).SafeAt b s := by unfold Op.SafeAt; exact hx
private theorem safeAt_remap {b : RegionBounds} {s : BlockState} {d : TileDType}
    {sh1 sh2 : TileShape} {f : TileIndex sh2 → TileIndex sh1} {x : Op d sh1}
    (hx : x.SafeAt b s) : (Op.remap sh2 f x).SafeAt b s := by unfold Op.SafeAt; exact hx
private theorem safeAt_rand {b : RegionBounds} {s : BlockState} {cfg : Random.SourceProfile}
    {sh : TileShape} {seed : Op .int []} {offs : Op .int sh}
    (hs : seed.SafeAt b s) (ho : offs.SafeAt b s) :
    (Op.rand cfg seed offs).SafeAt b s := by unfold Op.SafeAt; exact ⟨hs, ho⟩

/-- Tactic to discharge `Op.SafeAt` for any load-free expression. -/
local macro "solve_safeAt_noload" : tactic =>
  `(tactic| repeat (first
    | assumption
    | exact safeAt_const _ _ _
    | exact safeAt_constFloat _ _ _ _
    | exact safeAt_constNat _ _ _
    | exact safeAt_constInt _ _ _
    | exact safeAt_constBool _ _ _
    | exact safeAt_programId _ _ _
    | exact safeAt_arange _ _ _
    | exact safeAt_ptrBase _ _ _
    | exact safeAt_ref _ _ _ _ _
    | apply safeAt_broadcast
    | apply safeAt_full
    | apply safeAt_withPrecision
    | apply safeAt_castFloat_real
    | apply safeAt_castFloat
    | apply safeAt_castNatToInt
    | apply safeAt_castIntToNat
    | apply safeAt_natToReal
    | apply safeAt_intToReal
    | apply safeAt_add
    | apply safeAt_sub
    | apply safeAt_mul
    | apply safeAt_div
    | apply safeAt_mod
    | apply safeAt_sqrt
    | apply safeAt_rsqrt
    | apply safeAt_libdeviceRsqrt
    | apply safeAt_eq
    | apply safeAt_ne
    | apply safeAt_lt
    | apply safeAt_le
    | apply safeAt_gt
    | apply safeAt_ge
    | apply safeAt_boolAnd
    | apply safeAt_boolOr
    | apply safeAt_boolNot
    | apply safeAt_where
    | apply safeAt_ite
    | apply safeAt_ptrAdd
    | apply safeAt_reduceSum
    | refine safeAt_reduceSumTyped ?_
    | apply safeAt_expandDim
    | apply safeAt_reshape
    | apply safeAt_remap
    | apply safeAt_rand
    | apply welford_sum_safeAt
    | exact trivial
    | constructor))

/-- Step one opaque non-load assignment statement. -/
local macro "step_opaque_noload" : tactic =>
  `(tactic| (
    apply StmtsStruct.assign_opaque
    focus solve_hasEval
    focus solve_safeAt_noload
    intro _))

/-! ## Section 1: `fast_layernorm` (Row 1 of Batch 2) -/

/-- Active write footprint for `fast_layernorm` forward program `idx` on a 1D row grid. -/
def fastLayernormWrites (Y r mu : RegionName) (N B : Nat) {M : Nat}
    (idx : GridIndex ⟨[M]⟩) : WriteFootprint :=
  fun a =>
    a = (r, idx.toPids 0) ∨
    a = (mu, idx.toPids 0) ∨
    (a.1 = Y ∧ ∃ c : Fin B, c.val < N ∧ a.2 = idx.toPids 0 * N + c.val)

/-- Allocated memory window for `fast_layernorm` forward. -/
def fastLayernormBounds (Y X W b r mu : RegionName) (M N : Nat) : RegionBounds :=
  fun reg =>
    if reg = Y then M * N
    else if reg = X then M * N
    else if reg = W then N
    else if reg = b then N
    else if reg = r then M
    else if reg = mu then M
    else 0

/-- Exact algorithm-layer projection for `fast_layernorm` (`forwardKernel`). -/
theorem fastLayernorm_forward_alg_ok (Y X W b r mu : RegionName) (N B : Nat) (eps : ℝ)
    (hasBias : Bool) :
    (VeriTile.Bench.Repairs.FastLayernorm.forwardKernel Y X W b r mu N B eps hasBias).toAlgorithm? =
      Except.ok (VeriTile.Bench.Repairs.FastLayernorm.forwardKernel Y X W b r mu N B eps hasBias).toAlgKernel :=
  rfl

/-- Whole-grid structural contract for `fast_layernorm` (`forwardKernel`, arbitrary `hasBias : Bool`).
    Zero FP value claims. -/
theorem fastLayernorm_forward_structural (Y X W b r mu : RegionName)
    (hYX : Y ≠ X) (hYW : Y ≠ W) (hYb : Y ≠ b) (hYr : Y ≠ r) (hYmu : Y ≠ mu)
    (hXW : X ≠ W) (hXb : X ≠ b) (hXr : X ≠ r) (hXmu : X ≠ mu)
    (hWb : W ≠ b) (hWr : W ≠ r) (hWmu : W ≠ mu)
    (hbr : b ≠ r) (hbmu : b ≠ mu) (hrmu : r ≠ mu)
    {M N B : Nat} (eps : ℝ) (hasBias : Bool) (s : BlockState) :
    GridStructural
      (VeriTile.Bench.Repairs.FastLayernorm.forwardKernel Y X W b r mu N B eps hasBias)
      ⟨[M]⟩ s (fastLayernormWrites Y r mu N B) (fastLayernormBounds Y X W b r mu M N) := by
  refine mkGridStructural _ ⟨[M]⟩ s (fastLayernorm_forward_alg_ok Y X W b r mu N B eps hasBias)
    (fastLayernormWrites Y r mu N B) (fastLayernormBounds Y X W b r mu M N) ?_ ?_
  · intro idx
    have hpidLt : idx.toPids 0 < M := gridIndex1D_pid0_lt idx
    change StmtsStruct (fastLayernormBounds Y X W b r mu M N) (fastLayernormWrites Y r mu N B idx)
      (VeriTile.Bench.Repairs.FastLayernorm.forwardKernel Y X W b r mu N B eps hasBias).toAlgKernel.body
      (s.withGridIndex idx) (fun _ => True)
    dsimp only [VeriTile.Bench.Repairs.FastLayernorm.forwardKernel,
      VeriTile.Bench.Repairs.FastLayernorm.forwardBodyPastedKernel,
      ComputeKernel.withScalarArguments, ScalarArgument.integer, ScalarArgument.fp32,
      ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
      ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
      ComputeOp.toAlgorithm?, Except.bind, Kernel.body, List.map_cons, List.map_nil,
      List.cons_append, List.nil_append]
    -- Scalar args: Y_row_stride, X_row_stride, n_cols, eps
    apply StmtsStruct.assign_exact (v := Tile.scalar (N : Int))
    · simp only [evalOp]
    · simp only [Op.SafeAt]; try trivial
    apply StmtsStruct.assign_exact (v := Tile.scalar (N : Int))
    · simp only [evalOp]
    · simp only [Op.SafeAt]; try trivial
    apply StmtsStruct.assign_exact (v := Tile.scalar (N : Int))
    · simp only [evalOp]
    · simp only [Op.SafeAt]; try trivial
    step_opaque_noload -- eps
    -- n_cols = tl.cast(n_cols, tl.int64)
    apply StmtsStruct.assign_exact (v := Tile.scalar (N : Int))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same]
    · simp only [Op.SafeAt]; try trivial
    -- row_idx = tl.program_id(0).to(tl.int64)
    apply StmtsStruct.assign_exact (v := Tile.scalar (idx.toPids 0 : Int))
    · simp only [evalOp, BlockState.setReg_pids, BlockState.withGridIndex,
        BlockState.withNumPids_pids, BlockState.withPids_pids, Option.bind_eq_bind, Option.bind_some,
        Tile.scalar]
      rfl
    · simp only [Op.SafeAt]; try trivial
    -- col_offsets = tl.arange(0, B).to(tl.int64)
    apply StmtsStruct.assign_exact (v := Tile.vec (fun j : Fin B => (j.val : Int)))
    · simp only [evalOp, Option.bind_eq_bind, Option.bind_some, Tile.vec]
      rfl
    · simp only [Op.SafeAt]; try trivial
    -- mask = col_offsets < n_cols
    apply StmtsStruct.assign_exact (v := Tile.vec (fun j : Fin B => decide (j.val < N)))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same,
        Option.bind_eq_bind, Option.bind_some]
      apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
      simp only [Tile.cop, Tile.vec, Tile.scalar, ComparableDType.lt, ComparableDType.int,
        Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_lt]
    · simp only [Op.SafeAt, and_self]; try trivial
    -- Y += row_idx * Y_row_stride
    apply StmtsStruct.assign_exact (v := Tile.scalar (Y, idx.toPids 0 * N))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same,
        Option.bind_eq_bind, Option.bind_some, Tile.ptrAdd, Tile.bop, Tile.scalar,
        NumericDType.mul, NumericDType.add, NumericDType.int, Broadcast.leftIndex, Broadcast.rightIndex, Region.cast, Nat.zero_add,
        ← Int.natCast_mul, Int.ofNat_eq_natCast, Nat.cast_zero, Int.zero_add, Int.toNat_natCast]
      try rfl
    · simp only [Op.SafeAt, and_self]; try trivial
    -- X += row_idx * X_row_stride
    apply StmtsStruct.assign_exact (v := Tile.scalar (X, idx.toPids 0 * N))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same,
        Option.bind_eq_bind, Option.bind_some, Tile.ptrAdd, Tile.bop, Tile.scalar,
        NumericDType.mul, NumericDType.add, NumericDType.int, Broadcast.leftIndex, Broadcast.rightIndex, Region.cast, Nat.zero_add,
        ← Int.natCast_mul, Int.ofNat_eq_natCast, Nat.cast_zero, Int.zero_add, Int.toNat_natCast]
      try rfl
    · simp only [Op.SafeAt, and_self]; try trivial
    -- r += row_idx
    apply StmtsStruct.assign_exact (v := Tile.scalar (r, idx.toPids 0))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same,
        Option.bind_eq_bind, Option.bind_some, Tile.ptrAdd, Tile.bop, Tile.scalar, NumericDType.add, NumericDType.int,
        Broadcast.leftIndex, Broadcast.rightIndex, Region.cast, Nat.zero_add,
        Int.ofNat_eq_natCast, Nat.cast_zero, Int.zero_add, Int.toNat_natCast]
      try rfl
    · simp only [Op.SafeAt, and_self]; try trivial
    -- mu += row_idx
    apply StmtsStruct.assign_exact (v := Tile.scalar (mu, idx.toPids 0))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same,
        Option.bind_eq_bind, Option.bind_some, Tile.ptrAdd, Tile.bop, Tile.scalar, NumericDType.add, NumericDType.int,
        Broadcast.leftIndex, Broadcast.rightIndex, Region.cast, Nat.zero_add,
        Int.ofNat_eq_natCast, Nat.cast_zero, Int.zero_add, Int.toNat_natCast]
      try rfl
    · simp only [Op.SafeAt, and_self]; try trivial
    -- __veritile_load_0 = tl.load(X + col_offsets, mask=mask, other=0)
    apply StmtsStruct.assign_opaque
    · solve_hasEval
    · apply op_safeAt_load_ptr_maskOther (by simp only [Op.SafeAt, and_self])
        (by simp only [Op.SafeAt]) (by simp only [Op.SafeAt]) (by simp only [Op.MemorySafe, and_self])
      intro ptrs hptrs i hact
      obtain ⟨masks, hmasks, hmi⟩ := hact
      simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
        BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some] at hptrs hmasks
      cases hptrs; cases hmasks
      rcases i with ⟨j, ⟨⟩⟩
      simp only [Tile.vec, decide_eq_true_eq] at hmi
      simp only [Tile.ptrAdd, Tile.vec, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex, Int.toNat_natCast,
        fastLayernormBounds, hYX.symm, ↓reduceIte]
      exact row_col_lt_mul hpidLt hmi
    intro _
    -- X_row
    step_opaque_noload
    -- __veritile_load_1 = tl.load(W + col_offsets, mask=mask, other=0)
    apply StmtsStruct.assign_opaque
    · solve_hasEval
    · apply op_safeAt_load_region_maskOther (by simp only [Op.SafeAt, and_self])
        (by simp only [Op.SafeAt]) (by simp only [Op.SafeAt])
      intro offs hoffs i hact
      obtain ⟨masks, hmasks, hmi⟩ := hact
      simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
        BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some] at hoffs hmasks
      cases hoffs; cases hmasks
      rcases i with ⟨j, ⟨⟩⟩
      simp only [Tile.vec, decide_eq_true_eq] at hmi
      simp only [Tile.bop, Tile.vec, Tile.scalar, NumericDType.add, NumericDType.int,
        Broadcast.leftIndex, Broadcast.rightIndex, Region.cast, Int.ofNat_eq_natCast,
        Nat.cast_zero, Int.zero_add, Int.toNat_natCast, fastLayernormBounds,
        hYW.symm, hXW.symm, ↓reduceIte]
      exact hmi
    intro _
    -- W_row
    step_opaque_noload
    -- if HAS_BIAS: b_row = tl.load(b + col_offsets, mask=mask, other=0).to(fp32) else full(0)
    apply StmtsStruct.ifThenElse_constBool
      (Inv := fun u =>
        HasReg u .real [] "eps" ∧
        HasReg u .int [] "n_cols" ∧
        u.regs .int [B] "col_offsets" = some (Tile.vec (fun j : Fin B => (j.val : Int))) ∧
        u.regs .bool [B] "mask" = some (Tile.vec (fun j : Fin B => decide (j.val < N))) ∧
        u.regs .ptr [] "Y" = some (Tile.scalar (Y, idx.toPids 0 * N)) ∧
        u.regs .ptr [] "r" = some (Tile.scalar (r, idx.toPids 0)) ∧
        u.regs .ptr [] "mu" = some (Tile.scalar (mu, idx.toPids 0)) ∧
        HasReg u .real [B] "X_row" ∧
        HasReg u .real [B] "W_row" ∧
        HasReg u .real [B] "b_row")
    · intro _
      apply StmtsStruct.assign_opaque
      · solve_hasEval
      · apply op_safeAt_load_region_maskOther (by simp only [Op.SafeAt, and_self])
          (by simp only [Op.SafeAt]) (by simp only [Op.SafeAt])
        intro offs hoffs i hact
        obtain ⟨masks, hmasks, hmi⟩ := hact
        simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
          BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some] at hoffs hmasks
        cases hoffs; cases hmasks
        rcases i with ⟨j, ⟨⟩⟩
        simp only [Tile.vec, decide_eq_true_eq] at hmi
        simp only [Tile.bop, Tile.vec, Tile.scalar, NumericDType.add, NumericDType.int,
          Broadcast.leftIndex, Broadcast.rightIndex, Region.cast, Int.ofNat_eq_natCast,
          Nat.cast_zero, Int.zero_add, Int.toNat_natCast, fastLayernormBounds,
          hYb.symm, hXb.symm, hWb.symm, ↓reduceIte]
        exact hmi
      intro _
      step_opaque_noload -- b_row
      apply StmtsStruct.nil
      refine ⟨by solve_hasReg, by solve_hasReg, ?_, ?_, ?_, ?_, ?_,
        by solve_hasReg, by solve_hasReg, by solve_hasReg⟩ <;>
        simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same]
    · intro _
      step_opaque_noload -- b_row
      apply StmtsStruct.nil
      refine ⟨by solve_hasReg, by solve_hasReg, ?_, ?_, ?_, ?_, ?_,
        by solve_hasReg, by solve_hasReg, by solve_hasReg⟩ <;>
        simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same]
    · intro u hInv _ _ _
      rcases hInv with ⟨heps, hncols, hcols, hmask, hY, hr, hmu, hXrow, hWrow, hbrow⟩
      have hmaskHas : HasReg u .bool [B] "mask" := ⟨_, hmask⟩
      -- mean_X, XX, row_var, inv_var
      step_opaque_noload
      step_opaque_noload
      step_opaque_noload
      step_opaque_noload
      -- tl.store(r, inv_var)
      apply StmtsStruct.store_ptr_none (ptrs := Tile.scalar (r, idx.toPids 0))
      · solve_hasEval
      · simp only [Op.SafeAt]; try trivial
      · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hr]
      · simp only [Op.SafeAt]; try trivial
      · simp only [Op.MemorySafe]; try trivial
      · intro _; exact Or.inl rfl
      · intro _; simp only [Tile.scalar, fastLayernormBounds, hYr.symm, hXr.symm, hWr.symm,
          hbr.symm, ↓reduceIte]; exact hpidLt
      · intro s1 hs1 _ _ _
        have hmu1 : s1.regs .ptr [] "mu" = some (Tile.scalar (mu, idx.toPids 0)) := by
          rw [hs1]; simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hmu]
        have hY1 : s1.regs .ptr [] "Y" = some (Tile.scalar (Y, idx.toPids 0 * N)) := by
          rw [hs1]; simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hY]
        have hcols1 : s1.regs .int [B] "col_offsets" = some (Tile.vec (fun j : Fin B => (j.val : Int))) := by
          rw [hs1]; simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hcols]
        have hmask1 : s1.regs .bool [B] "mask" = some (Tile.vec (fun j : Fin B => decide (j.val < N))) := by
          rw [hs1]; simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hmask]
        have hmean1 : HasReg s1 .real [] "mean_X" := by rw [HasReg, hs1]; solve_hasReg
        have hXX1 : HasReg s1 .real [B] "XX" := by rw [HasReg, hs1]; solve_hasReg
        have hinv1 : HasReg s1 .real [] "inv_var" := by rw [HasReg, hs1]; solve_hasReg
        have hW1 : HasReg s1 .real [B] "W_row" := by rw [HasReg, hs1]; solve_hasReg
        have hb1 : HasReg s1 .real [B] "b_row" := by rw [HasReg, hs1]; solve_hasReg
        -- tl.store(mu, mean_X)
        apply StmtsStruct.store_ptr_none (ptrs := Tile.scalar (mu, idx.toPids 0))
        · solve_hasEval
        · simp only [Op.SafeAt]; try trivial
        · simp only [evalOp, hmu1]
        · simp only [Op.SafeAt]; try trivial
        · simp only [Op.MemorySafe]; try trivial
        · intro _; exact Or.inr (Or.inl rfl)
        · intro _; simp only [Tile.scalar, fastLayernormBounds, hYmu.symm, hXmu.symm, hWmu.symm,
            hbmu.symm, hrmu.symm, ↓reduceIte]; exact hpidLt
        · intro s2 hs2 _ _ _
          have hY2 : s2.regs .ptr [] "Y" = some (Tile.scalar (Y, idx.toPids 0 * N)) := by rw [hs2]; exact hY1
          have hcols2 : s2.regs .int [B] "col_offsets" = some (Tile.vec (fun j : Fin B => (j.val : Int))) := by rw [hs2]; exact hcols1
          have hmask2 : s2.regs .bool [B] "mask" = some (Tile.vec (fun j : Fin B => decide (j.val < N))) := by rw [hs2]; exact hmask1
          have hXX2 : HasReg s2 .real [B] "XX" := by rw [HasReg, hs2]; exact hXX1
          have hinv2 : HasReg s2 .real [] "inv_var" := by rw [HasReg, hs2]; exact hinv1
          have hW2 : HasReg s2 .real [B] "W_row" := by rw [HasReg, hs2]; exact hW1
          have hb2 : HasReg s2 .real [B] "b_row" := by rw [HasReg, hs2]; exact hb1
          -- output = (XX * inv_var) * W_row + b_row
          step_opaque_noload
          -- tl.store(Y + col_offsets, output, mask=mask)
          apply StmtsStruct.store_ptr_mask
            (ptrs := Tile.vec (fun j : Fin B => (Y, idx.toPids 0 * N + j.val)))
            (masks := Tile.vec (fun j : Fin B => decide (j.val < N)))
          · solve_hasEval
          · simp only [Op.SafeAt]; try trivial
          · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hmask2]
          · simp only [Op.SafeAt]; try trivial
          · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hY2, hcols2,
              Option.bind_eq_bind, Option.bind_some]
            apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
            simp only [Tile.ptrAdd, Tile.vec, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex, Int.toNat_natCast]
          · simp only [Op.SafeAt, and_self]; try trivial
          · simp only [Op.MemorySafe, and_self]; try trivial
          · rintro ⟨j, ⟨⟩⟩ hmj
            simp only [Tile.vec, decide_eq_true_eq] at hmj
            exact Or.inr (Or.inr ⟨rfl, j, hmj, rfl⟩)
          · rintro ⟨j, ⟨⟩⟩ hmj
            simp only [Tile.vec, decide_eq_true_eq] at hmj
            simp only [Tile.vec, fastLayernormBounds, ↓reduceIte]
            exact row_col_lt_mul hpidLt hmj
          · intro _ _ _ _ _
            exact StmtsStruct.nil trivial
  · intro i j hne ⟨reg, o⟩ h1 h2
    have hpidNe : i.toPids 0 ≠ j.toPids 0 := gridIndex1D_ne_pid0 hne
    rcases h1 with h1r | h1mu | ⟨h1Y, c1, hc1, ho1⟩ <;>
    rcases h2 with h2r | h2mu | ⟨h2Y, c2, hc2, ho2⟩
    · exact hpidNe (congrArg Prod.snd (h1r.symm.trans h2r))
    · exact hrmu (congrArg Prod.fst (h1r.symm.trans h2mu))
    · exact hYr (h2Y.symm.trans (congrArg Prod.fst h1r))
    · exact hrmu.symm (congrArg Prod.fst (h1mu.symm.trans h2r))
    · exact hpidNe (congrArg Prod.snd (h1mu.symm.trans h2mu))
    · exact hYmu (h2Y.symm.trans (congrArg Prod.fst h1mu))
    · exact hYr (h1Y.symm.trans (congrArg Prod.fst h2r))
    · exact hYmu (h1Y.symm.trans (congrArg Prod.fst h2mu))
    · exact hpidNe (row_col_injective hc1 hc2 (ho1.symm.trans ho2))

#axiomsClean fastLayernorm_forward_alg_ok
/--
info: Trust assumptions used by fastLayernorm_forward_alg_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions fastLayernorm_forward_alg_ok

#axiomsClean fastLayernorm_forward_structural
/--
info: Trust assumptions used by fastLayernorm_forward_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions fastLayernorm_forward_structural

/-! ## Section 2: `fast_rms_layernorm` (Row 2 of Batch 2) -/

/-- Active write footprint for `fast_rms_layernorm` forward program `idx` on a 1D row grid. -/
def fastRmsLayernormWrites (Y r : RegionName) (YR RR N B : Nat) {M : Nat}
    (idx : GridIndex ⟨[M]⟩) : WriteFootprint :=
  fun a =>
    a = (r, idx.toPids 0 * RR) ∨
    (a.1 = Y ∧ ∃ c : Fin B, c.val < N ∧ a.2 = idx.toPids 0 * YR + c.val)

/-- Allocated memory window for `fast_rms_layernorm` forward. -/
def fastRmsLayernormBounds (Y X W r : RegionName) (M YR XR WR RR N : Nat) : RegionBounds :=
  fun reg =>
    if reg = Y then M * YR
    else if reg = X then M * XR
    else if reg = W then N * WR
    else if reg = r then M * RR
    else 0

/-- Exact algorithm-layer projection for `fast_rms_layernorm` (`regularSource`). -/
theorem fastRmsLayernorm_regular_alg_ok (Y X W r : RegionName)
    (YR XR WR RR N B : Nat) (eps : ℝ) :
    (VeriTile.Bench.Repairs.FastRmsLayernorm.Kernels.regularSource Y X W r YR XR WR RR N B eps).toAlgorithm? =
      Except.ok (VeriTile.Bench.Repairs.FastRmsLayernorm.Kernels.regularSource Y X W r YR XR WR RR N B eps).toAlgKernel :=
  rfl

/-- Exact algorithm-layer projection for `fast_rms_layernorm` (`gemmaSource`). -/
theorem fastRmsLayernorm_gemma_alg_ok (Y X W r : RegionName)
    (YR XR WR RR N B : Nat) (eps : ℝ) :
    (VeriTile.Bench.Repairs.FastRmsLayernorm.Kernels.gemmaSource Y X W r YR XR WR RR N B eps).toAlgorithm? =
      Except.ok (VeriTile.Bench.Repairs.FastRmsLayernorm.Kernels.gemmaSource Y X W r YR XR WR RR N B eps).toAlgKernel :=
  rfl

/-- Whole-grid structural contract for `fast_rms_layernorm` (`regularSource`). Zero FP value claims. -/
theorem fastRmsLayernorm_regular_structural (Y X W r : RegionName)
    (hYX : Y ≠ X) (hYW : Y ≠ W) (hYr : Y ≠ r) (hXW : X ≠ W) (hXr : X ≠ r) (hWr : W ≠ r)
    {M YR XR WR RR N B : Nat} (eps : ℝ)
    (hYR : N ≤ YR) (hXR : N ≤ XR) (hWR : 0 < WR) (hRR : 0 < RR)
    (s : BlockState) :
    GridStructural
      (VeriTile.Bench.Repairs.FastRmsLayernorm.Kernels.regularSource Y X W r YR XR WR RR N B eps)
      ⟨[M]⟩ s (fastRmsLayernormWrites Y r YR RR N B)
      (fastRmsLayernormBounds Y X W r M YR XR WR RR N) := by
  refine mkGridStructural _ ⟨[M]⟩ s (fastRmsLayernorm_regular_alg_ok Y X W r YR XR WR RR N B eps)
    (fastRmsLayernormWrites Y r YR RR N B) (fastRmsLayernormBounds Y X W r M YR XR WR RR N) ?_ ?_
  · intro idx
    have hpidLt : idx.toPids 0 < M := gridIndex1D_pid0_lt idx
    change StmtsStruct (fastRmsLayernormBounds Y X W r M YR XR WR RR N)
      (fastRmsLayernormWrites Y r YR RR N B idx)
      (VeriTile.Bench.Repairs.FastRmsLayernorm.Kernels.regularSource Y X W r YR XR WR RR N B eps).toAlgKernel.body
      (s.withGridIndex idx) (fun _ => True)
    dsimp only [VeriTile.Bench.Repairs.FastRmsLayernorm.Kernels.regularSource,
      VeriTile.Bench.Repairs.FastRmsLayernorm.Kernels.regularRuntimeKernel,
      ComputeKernel.withScalarArguments, ScalarArgument.fp32,
      ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
      ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
      ComputeOp.toAlgorithm?, Except.bind, Kernel.body, List.map_cons, List.map_nil,
      List.cons_append, List.nil_append]
    -- eps (opaque)
    step_opaque_noload
    -- row_idx = tl.program_id(0).to(tl.int64)
    apply StmtsStruct.assign_exact (v := Tile.scalar (idx.toPids 0 : Int))
    · simp only [evalOp, BlockState.setReg_pids, BlockState.withGridIndex,
        BlockState.withNumPids_pids, BlockState.withPids_pids, Option.bind_eq_bind, Option.bind_some,
        Tile.scalar]
      rfl
    · simp only [Op.SafeAt]; try trivial
    -- col_offsets = tl.arange(0, B)
    apply StmtsStruct.assign_exact (v := Tile.vec (fun j : Fin B => j.val))
    · simp only [evalOp]
    · simp only [Op.SafeAt]; try trivial
    -- mask = col_offsets < N
    apply StmtsStruct.assign_exact (v := Tile.vec (fun j : Fin B => decide (j.val < N)))
    · simp only [evalOp, BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some]
      apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
      simp only [Tile.cop, Tile.vec, Tile.scalar, ComparableDType.lt, ComparableDType.nat,
        Broadcast.leftIndex, Broadcast.rightIndex]
      rfl
    · simp only [Op.SafeAt, and_self]; try trivial
    -- Y += row_idx * YR
    apply StmtsStruct.assign_exact (v := Tile.scalar (Y, idx.toPids 0 * YR))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same,
        Option.bind_eq_bind, Option.bind_some, Tile.ptrAdd, Tile.bop, Tile.scalar,
        NumericDType.mul, NumericDType.add, NumericDType.int, Broadcast.leftIndex, Broadcast.rightIndex, Region.cast, Nat.zero_add,
        ← Int.natCast_mul, Int.ofNat_eq_natCast, Nat.cast_zero, Int.zero_add, Int.toNat_natCast]
      try rfl
    · simp only [Op.SafeAt, and_self]; try trivial
    -- X += row_idx * XR
    apply StmtsStruct.assign_exact (v := Tile.scalar (X, idx.toPids 0 * XR))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same,
        Option.bind_eq_bind, Option.bind_some, Tile.ptrAdd, Tile.bop, Tile.scalar,
        NumericDType.mul, NumericDType.add, NumericDType.int, Broadcast.leftIndex, Broadcast.rightIndex, Region.cast, Nat.zero_add,
        ← Int.natCast_mul, Int.ofNat_eq_natCast, Nat.cast_zero, Int.zero_add, Int.toNat_natCast]
      try rfl
    · simp only [Op.SafeAt, and_self]; try trivial
    -- r += row_idx * RR
    apply StmtsStruct.assign_exact (v := Tile.scalar (r, idx.toPids 0 * RR))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same,
        Option.bind_eq_bind, Option.bind_some, Tile.ptrAdd, Tile.bop, Tile.scalar,
        NumericDType.mul, NumericDType.add, NumericDType.int, Broadcast.leftIndex, Broadcast.rightIndex, Region.cast, Nat.zero_add,
        ← Int.natCast_mul, Int.ofNat_eq_natCast, Nat.cast_zero, Int.zero_add, Int.toNat_natCast]
      try rfl
    · simp only [Op.SafeAt, and_self]; try trivial
    -- __veritile_load_0 = tl.load(X + col_offsets, mask=mask, other=0)
    apply StmtsStruct.assign_opaque
    · solve_hasEval
    · apply op_safeAt_load_ptr_maskOther (by simp only [Op.SafeAt, and_self])
        (by simp only [Op.SafeAt]) (by simp only [Op.SafeAt]) (by simp only [Op.MemorySafe, and_self])
      intro ptrs hptrs i hact
      obtain ⟨masks, hmasks, hmi⟩ := hact
      simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
        BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some] at hptrs hmasks
      cases hptrs; cases hmasks
      rcases i with ⟨j, ⟨⟩⟩
      simp only [Tile.vec, decide_eq_true_eq] at hmi
      simp only [Tile.ptrAdd, Tile.vec, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex,
        fastRmsLayernormBounds, hYX.symm, ↓reduceIte]
      exact row_col_lt_mul hpidLt (lt_of_lt_of_le hmi hXR)
    intro _
    -- X_row
    step_opaque_noload
    -- W_row = tl.load(W + col_offsets * WR, mask=mask, other=0)
    apply StmtsStruct.assign_opaque
    · solve_hasEval
    · apply op_safeAt_load_region_maskOther (by simp only [Op.SafeAt, and_self])
        (by simp only [Op.SafeAt]) (by simp only [Op.SafeAt])
      intro offs hoffs i hact
      obtain ⟨masks, hmasks, hmi⟩ := hact
      simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
        BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some] at hoffs hmasks
      cases hoffs; cases hmasks
      rcases i with ⟨j, ⟨⟩⟩
      simp only [Tile.vec, decide_eq_true_eq] at hmi
      simp only [Tile.bop, Tile.vec, Tile.scalar, NumericDType.mul, NumericDType.add, NumericDType.nat, Broadcast.leftIndex, Broadcast.rightIndex,
        Region.cast, fastRmsLayernormBounds, hYW.symm, hXW.symm, ↓reduceIte]
      exact Nat.mul_lt_mul_of_pos_right hmi hWR
    intro _
    -- row_var, inv_var
    step_opaque_noload
    step_opaque_noload
    -- tl.store(r, inv_var)
    apply StmtsStruct.store_ptr_none (ptrs := Tile.scalar (r, idx.toPids 0 * RR))
    · solve_hasEval
    · simp only [Op.SafeAt]; try trivial
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same]
    · simp only [Op.SafeAt]; try trivial
    · simp only [Op.MemorySafe]; try trivial
    · intro _; exact Or.inl rfl
    · intro _; simp only [Tile.scalar, fastRmsLayernormBounds, hYr.symm, hXr.symm, hWr.symm, ↓reduceIte]
      exact Nat.mul_lt_mul_of_pos_right hpidLt hRR
    · intro s1 hs1 _ _ _
      have hY1 : s1.regs .ptr [] "Y" = some (Tile.scalar (Y, idx.toPids 0 * YR)) := by
        rw [hs1]; simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same]
      have hcols1 : s1.regs .nat [B] "col_offsets" = some (Tile.vec (fun j : Fin B => j.val)) := by
        rw [hs1]; simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same]
      have hmask1 : s1.regs .bool [B] "mask" = some (Tile.vec (fun j : Fin B => decide (j.val < N))) := by
        rw [hs1]; simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same]
      have hX1 : HasReg s1 .real [B] "X_row" := by rw [HasReg, hs1]; solve_hasReg
      have hW1 : HasReg s1 .real [B] "W_row" := by rw [HasReg, hs1]; solve_hasReg
      have hinv1 : HasReg s1 .real [] "inv_var" := by rw [HasReg, hs1]; solve_hasReg
      -- normed, normed.to, output
      step_opaque_noload
      step_opaque_noload
      step_opaque_noload
      -- tl.store(Y + col_offsets, output, mask=mask)
      apply StmtsStruct.store_ptr_mask
        (ptrs := Tile.vec (fun j : Fin B => (Y, idx.toPids 0 * YR + j.val)))
        (masks := Tile.vec (fun j : Fin B => decide (j.val < N)))
      · solve_hasEval
      · simp only [Op.SafeAt]; try trivial
      · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hmask1]
      · simp only [Op.SafeAt]; try trivial
      · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hY1, hcols1,
          Option.bind_eq_bind, Option.bind_some]
        apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
        simp only [Tile.ptrAdd, Tile.vec, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex]
      · simp only [Op.SafeAt, and_self]; try trivial
      · simp only [Op.MemorySafe, and_self]; try trivial
      · rintro ⟨j, ⟨⟩⟩ hmj
        simp only [Tile.vec, decide_eq_true_eq] at hmj
        exact Or.inr ⟨rfl, j, hmj, rfl⟩
      · rintro ⟨j, ⟨⟩⟩ hmj
        simp only [Tile.vec, decide_eq_true_eq] at hmj
        simp only [Tile.vec, fastRmsLayernormBounds, ↓reduceIte]
        exact row_col_lt_mul hpidLt (lt_of_lt_of_le hmj hYR)
      · intro _ _ _ _ _
        exact StmtsStruct.nil trivial
  · intro i j hne ⟨reg, o⟩ h1 h2
    have hpidNe : i.toPids 0 ≠ j.toPids 0 := gridIndex1D_ne_pid0 hne
    rcases h1 with h1r | ⟨h1Y, c1, hc1, ho1⟩ <;> rcases h2 with h2r | ⟨h2Y, c2, hc2, ho2⟩
    · have := congrArg Prod.snd (h1r.symm.trans h2r)
      exact hpidNe (Nat.eq_of_mul_eq_mul_right hRR this)
    · exact hYr (h2Y.symm.trans (congrArg Prod.fst h1r))
    · exact hYr (h1Y.symm.trans (congrArg Prod.fst h2r))
    · exact hpidNe (row_col_injective (lt_of_lt_of_le hc1 hYR) (lt_of_lt_of_le hc2 hYR) (ho1.symm.trans ho2))

/-- Whole-grid structural contract for `fast_rms_layernorm` (`gemmaSource`). Zero FP value claims. -/
theorem fastRmsLayernorm_gemma_structural (Y X W r : RegionName)
    (hYX : Y ≠ X) (hYW : Y ≠ W) (hYr : Y ≠ r) (hXW : X ≠ W) (hXr : X ≠ r) (hWr : W ≠ r)
    {M YR XR WR RR N B : Nat} (eps : ℝ)
    (hYR : N ≤ YR) (hXR : N ≤ XR) (hWR : 0 < WR) (hRR : 0 < RR)
    (s : BlockState) :
    GridStructural
      (VeriTile.Bench.Repairs.FastRmsLayernorm.Kernels.gemmaSource Y X W r YR XR WR RR N B eps)
      ⟨[M]⟩ s (fastRmsLayernormWrites Y r YR RR N B)
      (fastRmsLayernormBounds Y X W r M YR XR WR RR N) := by
  refine mkGridStructural _ ⟨[M]⟩ s (fastRmsLayernorm_gemma_alg_ok Y X W r YR XR WR RR N B eps)
    (fastRmsLayernormWrites Y r YR RR N B) (fastRmsLayernormBounds Y X W r M YR XR WR RR N) ?_ ?_
  · intro idx
    have hpidLt : idx.toPids 0 < M := gridIndex1D_pid0_lt idx
    change StmtsStruct (fastRmsLayernormBounds Y X W r M YR XR WR RR N)
      (fastRmsLayernormWrites Y r YR RR N B idx)
      (VeriTile.Bench.Repairs.FastRmsLayernorm.Kernels.gemmaSource Y X W r YR XR WR RR N B eps).toAlgKernel.body
      (s.withGridIndex idx) (fun _ => True)
    dsimp only [VeriTile.Bench.Repairs.FastRmsLayernorm.Kernels.gemmaSource,
      VeriTile.Bench.Repairs.FastRmsLayernorm.Kernels.gemmaRuntimeKernel,
      ComputeKernel.withScalarArguments, ScalarArgument.fp32,
      ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
      ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
      ComputeOp.toAlgorithm?, Except.bind, Kernel.body, List.map_cons, List.map_nil,
      List.cons_append, List.nil_append]
    step_opaque_noload -- eps
    apply StmtsStruct.assign_exact (v := Tile.scalar (idx.toPids 0 : Int))
    · simp only [evalOp, BlockState.setReg_pids, BlockState.withGridIndex,
        BlockState.withNumPids_pids, BlockState.withPids_pids, Option.bind_eq_bind, Option.bind_some,
        Tile.scalar]
      rfl
    · simp only [Op.SafeAt]; try trivial
    apply StmtsStruct.assign_exact (v := Tile.vec (fun j : Fin B => j.val))
    · simp only [evalOp]
    · simp only [Op.SafeAt]; try trivial
    apply StmtsStruct.assign_exact (v := Tile.vec (fun j : Fin B => decide (j.val < N)))
    · simp only [evalOp, BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some]
      apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
      simp only [Tile.cop, Tile.vec, Tile.scalar, ComparableDType.lt, ComparableDType.nat,
        Broadcast.leftIndex, Broadcast.rightIndex]
      rfl
    · simp only [Op.SafeAt, and_self]; try trivial
    apply StmtsStruct.assign_exact (v := Tile.scalar (Y, idx.toPids 0 * YR))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same,
        Option.bind_eq_bind, Option.bind_some, Tile.ptrAdd, Tile.bop, Tile.scalar,
        NumericDType.mul, NumericDType.add, NumericDType.int, Broadcast.leftIndex, Broadcast.rightIndex, Region.cast, Nat.zero_add,
        ← Int.natCast_mul, Int.ofNat_eq_natCast, Nat.cast_zero, Int.zero_add, Int.toNat_natCast]
      try rfl
    · simp only [Op.SafeAt, and_self]; try trivial
    apply StmtsStruct.assign_exact (v := Tile.scalar (X, idx.toPids 0 * XR))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same,
        Option.bind_eq_bind, Option.bind_some, Tile.ptrAdd, Tile.bop, Tile.scalar,
        NumericDType.mul, NumericDType.add, NumericDType.int, Broadcast.leftIndex, Broadcast.rightIndex, Region.cast, Nat.zero_add,
        ← Int.natCast_mul, Int.ofNat_eq_natCast, Nat.cast_zero, Int.zero_add, Int.toNat_natCast]
      try rfl
    · simp only [Op.SafeAt, and_self]; try trivial
    apply StmtsStruct.assign_exact (v := Tile.scalar (r, idx.toPids 0 * RR))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same,
        Option.bind_eq_bind, Option.bind_some, Tile.ptrAdd, Tile.bop, Tile.scalar,
        NumericDType.mul, NumericDType.add, NumericDType.int, Broadcast.leftIndex, Broadcast.rightIndex, Region.cast, Nat.zero_add,
        ← Int.natCast_mul, Int.ofNat_eq_natCast, Nat.cast_zero, Int.zero_add, Int.toNat_natCast]
      try rfl
    · simp only [Op.SafeAt, and_self]; try trivial
    -- X load + X_row
    apply StmtsStruct.assign_opaque
    · solve_hasEval
    · apply op_safeAt_load_ptr_maskOther (by simp only [Op.SafeAt, and_self])
        (by simp only [Op.SafeAt]) (by simp only [Op.SafeAt]) (by simp only [Op.MemorySafe, and_self])
      intro ptrs hptrs i hact
      obtain ⟨masks, hmasks, hmi⟩ := hact
      simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
        BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some] at hptrs hmasks
      cases hptrs; cases hmasks
      rcases i with ⟨j, ⟨⟩⟩
      simp only [Tile.vec, decide_eq_true_eq] at hmi
      simp only [Tile.ptrAdd, Tile.vec, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex,
        fastRmsLayernormBounds, hYX.symm, ↓reduceIte]
      exact row_col_lt_mul hpidLt (lt_of_lt_of_le hmi hXR)
    intro _
    step_opaque_noload -- X_row
    -- W load + W_row
    apply StmtsStruct.assign_opaque
    · solve_hasEval
    · apply op_safeAt_load_region_maskOther (by simp only [Op.SafeAt, and_self])
        (by simp only [Op.SafeAt]) (by simp only [Op.SafeAt])
      intro offs hoffs i hact
      obtain ⟨masks, hmasks, hmi⟩ := hact
      simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
        BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some] at hoffs hmasks
      cases hoffs; cases hmasks
      rcases i with ⟨j, ⟨⟩⟩
      simp only [Tile.vec, decide_eq_true_eq] at hmi
      simp only [Tile.vec, Region.cast, fastRmsLayernormBounds, hYW.symm, hXW.symm, ↓reduceIte]
      exact lt_of_lt_of_le hmi (Nat.le_mul_of_pos_right N hWR)
    intro _
    step_opaque_noload -- W_row
    step_opaque_noload -- row_var
    step_opaque_noload -- inv_var
    -- tl.store(r, inv_var)
    apply StmtsStruct.store_ptr_none (ptrs := Tile.scalar (r, idx.toPids 0 * RR))
    · solve_hasEval
    · simp only [Op.SafeAt]; try trivial
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same]
    · simp only [Op.SafeAt]; try trivial
    · simp only [Op.MemorySafe]; try trivial
    · intro _; exact Or.inl rfl
    · intro _; simp only [Tile.scalar, fastRmsLayernormBounds, hYr.symm, hXr.symm, hWr.symm, ↓reduceIte]
      exact Nat.mul_lt_mul_of_pos_right hpidLt hRR
    · intro s1 hs1 _ _ _
      have hY1 : s1.regs .ptr [] "Y" = some (Tile.scalar (Y, idx.toPids 0 * YR)) := by
        rw [hs1]; simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same]
      have hcols1 : s1.regs .nat [B] "col_offsets" = some (Tile.vec (fun j : Fin B => j.val)) := by
        rw [hs1]; simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same]
      have hmask1 : s1.regs .bool [B] "mask" = some (Tile.vec (fun j : Fin B => decide (j.val < N))) := by
        rw [hs1]; simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same]
      have hX1 : HasReg s1 .real [B] "X_row" := by rw [HasReg, hs1]; solve_hasReg
      have hW1 : HasReg s1 .real [B] "W_row" := by rw [HasReg, hs1]; solve_hasReg
      have hinv1 : HasReg s1 .real [] "inv_var" := by rw [HasReg, hs1]; solve_hasReg
      step_opaque_noload -- normed
      step_opaque_noload -- output
      apply StmtsStruct.store_ptr_mask
        (ptrs := Tile.vec (fun j : Fin B => (Y, idx.toPids 0 * YR + j.val)))
        (masks := Tile.vec (fun j : Fin B => decide (j.val < N)))
      · solve_hasEval
      · simp only [Op.SafeAt]; try trivial
      · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hmask1]
      · simp only [Op.SafeAt]; try trivial
      · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hY1, hcols1,
          Option.bind_eq_bind, Option.bind_some]
        apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
        simp only [Tile.ptrAdd, Tile.vec, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex]
      · simp only [Op.SafeAt, and_self]; try trivial
      · simp only [Op.MemorySafe, and_self]; try trivial
      · rintro ⟨j, ⟨⟩⟩ hmj
        simp only [Tile.vec, decide_eq_true_eq] at hmj
        exact Or.inr ⟨rfl, j, hmj, rfl⟩
      · rintro ⟨j, ⟨⟩⟩ hmj
        simp only [Tile.vec, decide_eq_true_eq] at hmj
        simp only [Tile.vec, fastRmsLayernormBounds, ↓reduceIte]
        exact row_col_lt_mul hpidLt (lt_of_lt_of_le hmj hYR)
      · intro _ _ _ _ _
        exact StmtsStruct.nil trivial
  · intro i j hne ⟨reg, o⟩ h1 h2
    have hpidNe : i.toPids 0 ≠ j.toPids 0 := gridIndex1D_ne_pid0 hne
    rcases h1 with h1r | ⟨h1Y, c1, hc1, ho1⟩ <;> rcases h2 with h2r | ⟨h2Y, c2, hc2, ho2⟩
    · have := congrArg Prod.snd (h1r.symm.trans h2r)
      exact hpidNe (Nat.eq_of_mul_eq_mul_right hRR this)
    · exact hYr (h2Y.symm.trans (congrArg Prod.fst h1r))
    · exact hYr (h1Y.symm.trans (congrArg Prod.fst h2r))
    · exact hpidNe (row_col_injective (lt_of_lt_of_le hc1 hYR) (lt_of_lt_of_le hc2 hYR) (ho1.symm.trans ho2))

/-- Unified forward structural theorem for `FastRmsLayernorm.Kernels.forward (h : Call)` (both regular and Gemma). -/
theorem fastRmsLayernorm_forward_structural (h : VeriTile.Bench.Repairs.FastRmsLayernorm.Call)
    (s : BlockState) :
    GridStructural (VeriTile.Bench.Repairs.FastRmsLayernorm.Kernels.forward h) ⟨[h.rows]⟩ s
      (fastRmsLayernormWrites "y" "r" h.cols 1 h.cols h.block)
      (fastRmsLayernormBounds "y" "x" "w" "r" h.rows h.cols h.cols 1 1 h.cols) := by
  unfold VeriTile.Bench.Repairs.FastRmsLayernorm.Kernels.forward
  cases h.gemma
  · simp only [Bool.false_eq_true, ↓reduceIte]
    exact fastRmsLayernorm_regular_structural "y" "x" "w" "r"
      (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
      h.eps (le_refl _) (le_refl _) (by decide) (by decide) s
  · simp only [↓reduceIte]
    exact fastRmsLayernorm_gemma_structural "y" "x" "w" "r"
      (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
      h.eps (le_refl _) (le_refl _) (by decide) (by decide) s

#axiomsClean fastRmsLayernorm_regular_alg_ok
/--
info: Trust assumptions used by fastRmsLayernorm_regular_alg_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions fastRmsLayernorm_regular_alg_ok

#axiomsClean fastRmsLayernorm_gemma_alg_ok
/--
info: Trust assumptions used by fastRmsLayernorm_gemma_alg_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions fastRmsLayernorm_gemma_alg_ok

#axiomsClean fastRmsLayernorm_regular_structural
/--
info: Trust assumptions used by fastRmsLayernorm_regular_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions fastRmsLayernorm_regular_structural

#axiomsClean fastRmsLayernorm_gemma_structural
/--
info: Trust assumptions used by fastRmsLayernorm_gemma_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions fastRmsLayernorm_gemma_structural

#axiomsClean fastRmsLayernorm_forward_structural
/--
info: Trust assumptions used by fastRmsLayernorm_forward_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions fastRmsLayernorm_forward_structural

/-! ## Section 5: `layer_norm_liger` (Row 5 of Batch 2) -/

/-- Active write footprint for `layer_norm_liger` forward program `idx` on a 1D row grid. -/
def layerNormLigerFwdWrites (Y Mean RSTD : RegionName) (yStride meanStride rstdStride N B : Nat)
    {M : Nat} (idx : GridIndex ⟨[M]⟩) : WriteFootprint :=
  fun a =>
    a = (Mean, idx.toPids 0 * meanStride) ∨
    a = (RSTD, idx.toPids 0 * rstdStride) ∨
    (a.1 = Y ∧ ∃ c : Fin B, c.val < N ∧ a.2 = idx.toPids 0 * yStride + c.val)

/-- Allocated memory window for `layer_norm_liger` forward. -/
def layerNormLigerFwdBounds (Y X W Bias Mean RSTD : RegionName)
    (M yStride xStride meanStride rstdStride N : Nat) : RegionBounds :=
  fun reg =>
    if reg = Y then M * yStride
    else if reg = X then M * xStride
    else if reg = W then N
    else if reg = Bias then N
    else if reg = Mean then M * meanStride
    else if reg = RSTD then M * rstdStride
    else 0

/-- Exact algorithm-layer projection for `layer_norm_liger` (`Forward.kernel`). -/
theorem layerNormLiger_forward_alg_ok (p : VeriTile.Bench.Repairs.LayerNormLiger.Forward.Parameters) :
    (VeriTile.Bench.Repairs.LayerNormLiger.Forward.kernel p).toAlgorithm? =
      Except.ok (VeriTile.Bench.Repairs.LayerNormLiger.Forward.kernel p).toAlgKernel :=
  rfl

/-- Whole-grid structural contract for `layer_norm_liger` (`Forward.kernel`). Zero FP value claims. -/
theorem layerNormLiger_forward_structural
    (p : VeriTile.Bench.Repairs.LayerNormLiger.Forward.Parameters)
    (hYX : p.y ≠ p.x) (hYW : p.y ≠ p.weight) (hYB : p.y ≠ p.bias)
    (hYM : p.y ≠ p.mean) (hYR : p.y ≠ p.rstd)
    (hXW : p.x ≠ p.weight) (hXB : p.x ≠ p.bias) (hXM : p.x ≠ p.mean) (hXR : p.x ≠ p.rstd)
    (hWB : p.weight ≠ p.bias) (hWM : p.weight ≠ p.mean) (hWR : p.weight ≠ p.rstd)
    (hBM : p.bias ≠ p.mean) (hBR : p.bias ≠ p.rstd) (hMR : p.mean ≠ p.rstd)
    {M : Nat}
    (hyS : p.columns ≤ p.yStride) (hxS : p.columns ≤ p.xStride)
    (hmS : 0 < p.meanStride) (hrS : 0 < p.rstdStride)
    (s : BlockState) :
    GridStructural (VeriTile.Bench.Repairs.LayerNormLiger.Forward.kernel p) ⟨[M]⟩ s
      (layerNormLigerFwdWrites p.y p.mean p.rstd p.yStride p.meanStride p.rstdStride p.columns p.block)
      (layerNormLigerFwdBounds p.y p.x p.weight p.bias p.mean p.rstd M
        p.yStride p.xStride p.meanStride p.rstdStride p.columns) := by
  refine mkGridStructural _ ⟨[M]⟩ s (layerNormLiger_forward_alg_ok p)
    (layerNormLigerFwdWrites p.y p.mean p.rstd p.yStride p.meanStride p.rstdStride p.columns p.block)
    (layerNormLigerFwdBounds p.y p.x p.weight p.bias p.mean p.rstd M
      p.yStride p.xStride p.meanStride p.rstdStride p.columns) ?_ ?_
  · intro idx
    have hpidLt : idx.toPids 0 < M := gridIndex1D_pid0_lt idx
    change StmtsStruct
      (layerNormLigerFwdBounds p.y p.x p.weight p.bias p.mean p.rstd M
        p.yStride p.xStride p.meanStride p.rstdStride p.columns)
      (layerNormLigerFwdWrites p.y p.mean p.rstd p.yStride p.meanStride p.rstdStride p.columns p.block idx)
      (VeriTile.Bench.Repairs.LayerNormLiger.Forward.kernel p).toAlgKernel.body
      (s.withGridIndex idx) (fun _ => True)
    dsimp only [VeriTile.Bench.Repairs.LayerNormLiger.Forward.kernel,
      VeriTile.Bench.Repairs.LayerNormLiger.Forward.sourceKernel,
      ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
      ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
      ComputeOp.toAlgorithm?, Except.bind, Kernel.body]
    -- Y_row_stride, X_row_stride, Mean_row_stride, RSTD_row_stride, n_cols
    apply StmtsStruct.assign_exact (v := Tile.scalar (p.yStride : Int))
    · simp only [evalOp]
    · simp only [Op.SafeAt]; try trivial
    apply StmtsStruct.assign_exact (v := Tile.scalar (p.xStride : Int))
    · simp only [evalOp]
    · simp only [Op.SafeAt]; try trivial
    apply StmtsStruct.assign_exact (v := Tile.scalar (p.meanStride : Int))
    · simp only [evalOp]
    · simp only [Op.SafeAt]; try trivial
    apply StmtsStruct.assign_exact (v := Tile.scalar (p.rstdStride : Int))
    · simp only [evalOp]
    · simp only [Op.SafeAt]; try trivial
    apply StmtsStruct.assign_exact (v := Tile.scalar (p.columns : Int))
    · simp only [evalOp]
    · simp only [Op.SafeAt]; try trivial
    -- row_idx
    apply StmtsStruct.assign_exact (v := Tile.scalar (idx.toPids 0 : Int))
    · simp only [evalOp, BlockState.setReg_pids, BlockState.withGridIndex,
        BlockState.withNumPids_pids, BlockState.withPids_pids, Option.bind_eq_bind, Option.bind_some,
        Tile.scalar]
      rfl
    · simp only [Op.SafeAt]; try trivial
    -- col_offsets
    apply StmtsStruct.assign_exact (v := Tile.vec (fun j : Fin p.block => (j.val : Int)))
    · simp only [evalOp, Option.bind_eq_bind, Option.bind_some, Tile.vec]
      rfl
    · simp only [Op.SafeAt]; try trivial
    -- mask
    apply StmtsStruct.assign_exact (v := Tile.vec (fun j : Fin p.block => decide (j.val < p.columns)))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same,
        Option.bind_eq_bind, Option.bind_some]
      apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
      simp only [Tile.cop, Tile.vec, Tile.scalar, ComparableDType.lt, ComparableDType.int,
        Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_lt]
    · simp only [Op.SafeAt, and_self]; try trivial
    -- Y_ptr, X_ptr, Mean_ptr, RSTD_ptr
    apply StmtsStruct.assign_exact (v := Tile.scalar (p.y, idx.toPids 0 * p.yStride))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same,
        Option.bind_eq_bind, Option.bind_some, Tile.ptrAdd, Tile.bop, Tile.scalar,
        NumericDType.mul, NumericDType.add, NumericDType.int, Broadcast.leftIndex, Broadcast.rightIndex, Region.cast, Nat.zero_add,
        ← Int.natCast_mul, Int.ofNat_eq_natCast, Nat.cast_zero, Int.zero_add, Int.toNat_natCast]
      try rfl
    · simp only [Op.SafeAt, and_self]; try trivial
    apply StmtsStruct.assign_exact (v := Tile.scalar (p.x, idx.toPids 0 * p.xStride))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same,
        Option.bind_eq_bind, Option.bind_some, Tile.ptrAdd, Tile.bop, Tile.scalar,
        NumericDType.mul, NumericDType.add, NumericDType.int, Broadcast.leftIndex, Broadcast.rightIndex, Region.cast, Nat.zero_add,
        ← Int.natCast_mul, Int.ofNat_eq_natCast, Nat.cast_zero, Int.zero_add, Int.toNat_natCast]
      try rfl
    · simp only [Op.SafeAt, and_self]; try trivial
    apply StmtsStruct.assign_exact (v := Tile.scalar (p.mean, idx.toPids 0 * p.meanStride))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same,
        Option.bind_eq_bind, Option.bind_some, Tile.ptrAdd, Tile.bop, Tile.scalar,
        NumericDType.mul, NumericDType.add, NumericDType.int, Broadcast.leftIndex, Broadcast.rightIndex, Region.cast, Nat.zero_add,
        ← Int.natCast_mul, Int.ofNat_eq_natCast, Nat.cast_zero, Int.zero_add, Int.toNat_natCast]
      try rfl
    · simp only [Op.SafeAt, and_self]; try trivial
    apply StmtsStruct.assign_exact (v := Tile.scalar (p.rstd, idx.toPids 0 * p.rstdStride))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same,
        Option.bind_eq_bind, Option.bind_some, Tile.ptrAdd, Tile.bop, Tile.scalar,
        NumericDType.mul, NumericDType.add, NumericDType.int, Broadcast.leftIndex, Broadcast.rightIndex, Region.cast, Nat.zero_add,
        ← Int.natCast_mul, Int.ofNat_eq_natCast, Nat.cast_zero, Int.zero_add, Int.toNat_natCast]
      try rfl
    · simp only [Op.SafeAt, and_self]; try trivial
    -- X_row
    apply StmtsStruct.assign_opaque
    · solve_hasEval
    · apply op_safeAt_load_ptr_maskOther (by simp only [Op.SafeAt, and_self])
        (by simp only [Op.SafeAt]) (by simp only [Op.SafeAt]) (by simp only [Op.MemorySafe, and_self])
      intro ptrs hptrs i hact
      obtain ⟨masks, hmasks, hmi⟩ := hact
      simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
        BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some] at hptrs hmasks
      cases hptrs; cases hmasks
      rcases i with ⟨j, ⟨⟩⟩
      simp only [Tile.vec, decide_eq_true_eq] at hmi
      simp only [Tile.ptrAdd, Tile.vec, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex, Int.toNat_natCast,
        layerNormLigerFwdBounds, hYX.symm, ↓reduceIte]
      exact row_col_lt_mul hpidLt (lt_of_lt_of_le hmi hxS)
    intro _
    -- W_row
    apply StmtsStruct.assign_opaque
    · solve_hasEval
    · apply op_safeAt_load_region_maskOther (by simp only [Op.SafeAt, and_self])
        (by simp only [Op.SafeAt]) (by simp only [Op.SafeAt])
      intro offs hoffs i hact
      obtain ⟨masks, hmasks, hmi⟩ := hact
      simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
        BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some] at hoffs hmasks
      cases hoffs; cases hmasks
      rcases i with ⟨j, ⟨⟩⟩
      simp only [Tile.vec, decide_eq_true_eq] at hmi
      simp only [Tile.vec, Region.cast, Int.toNat_natCast, layerNormLigerFwdBounds,
        hYW.symm, hXW.symm, ↓reduceIte]
      exact hmi
    intro _
    -- B_row
    apply StmtsStruct.assign_opaque
    · solve_hasEval
    · apply op_safeAt_load_region_maskOther (by simp only [Op.SafeAt, and_self])
        (by simp only [Op.SafeAt]) (by simp only [Op.SafeAt])
      intro offs hoffs i hact
      obtain ⟨masks, hmasks, hmi⟩ := hact
      simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
        BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some] at hoffs hmasks
      cases hoffs; cases hmasks
      rcases i with ⟨j, ⟨⟩⟩
      simp only [Tile.vec, decide_eq_true_eq] at hmi
      simp only [Tile.vec, Region.cast, Int.toNat_natCast, layerNormLigerFwdBounds,
        hYB.symm, hXB.symm, hWB.symm, ↓reduceIte]
      exact hmi
    intro _
    -- mean, var, rstd
    step_opaque_noload
    step_opaque_noload
    step_opaque_noload
    -- tl.store(Mean_ptr, mean)
    apply StmtsStruct.store_ptr_none (ptrs := Tile.scalar (p.mean, idx.toPids 0 * p.meanStride))
    · solve_hasEval
    · simp only [Op.SafeAt]; try trivial
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same]
    · simp only [Op.SafeAt]; try trivial
    · simp only [Op.MemorySafe]; try trivial
    · intro _; exact Or.inl rfl
    · intro _; simp only [Tile.scalar, layerNormLigerFwdBounds, hYM.symm, hXM.symm, hWM.symm,
        hBM.symm, ↓reduceIte]
      exact Nat.mul_lt_mul_of_pos_right hpidLt hmS
    · intro s1 hs1 _ _ _
      have hR1 : s1.regs .ptr [] "RSTD_ptr" = some (Tile.scalar (p.rstd, idx.toPids 0 * p.rstdStride)) := by
        rw [hs1]; simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same]
      have hY1 : s1.regs .ptr [] "Y_ptr" = some (Tile.scalar (p.y, idx.toPids 0 * p.yStride)) := by
        rw [hs1]; simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same]
      have hcols1 : s1.regs .int [p.block] "col_offsets" = some (Tile.vec (fun j : Fin p.block => (j.val : Int))) := by
        rw [hs1]; simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same]
      have hmask1 : s1.regs .bool [p.block] "mask" = some (Tile.vec (fun j : Fin p.block => decide (j.val < p.columns))) := by
        rw [hs1]; simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same]
      have hXr1 : HasReg s1 .real [p.block] "X_row" := by rw [HasReg, hs1]; solve_hasReg
      have hWr1 : HasReg s1 .real [p.block] "W_row" := by rw [HasReg, hs1]; solve_hasReg
      have hBr1 : HasReg s1 .real [p.block] "B_row" := by rw [HasReg, hs1]; solve_hasReg
      have hmn1 : HasReg s1 .real [] "mean" := by rw [HasReg, hs1]; solve_hasReg
      have hrs1 : HasReg s1 .real [] "rstd" := by rw [HasReg, hs1]; solve_hasReg
      -- tl.store(RSTD_ptr, rstd)
      apply StmtsStruct.store_ptr_none (ptrs := Tile.scalar (p.rstd, idx.toPids 0 * p.rstdStride))
      · solve_hasEval
      · simp only [Op.SafeAt]; try trivial
      · simp only [evalOp, hR1]
      · simp only [Op.SafeAt]; try trivial
      · simp only [Op.MemorySafe]; try trivial
      · intro _; exact Or.inr (Or.inl rfl)
      · intro _; simp only [Tile.scalar, layerNormLigerFwdBounds, hYR.symm, hXR.symm, hWR.symm,
          hBR.symm, hMR.symm, ↓reduceIte]
        exact Nat.mul_lt_mul_of_pos_right hpidLt hrS
      · intro s2 hs2 _ _ _
        have hY2 : s2.regs .ptr [] "Y_ptr" = some (Tile.scalar (p.y, idx.toPids 0 * p.yStride)) := by rw [hs2]; exact hY1
        have hcols2 : s2.regs .int [p.block] "col_offsets" = some (Tile.vec (fun j : Fin p.block => (j.val : Int))) := by rw [hs2]; exact hcols1
        have hmask2 : s2.regs .bool [p.block] "mask" = some (Tile.vec (fun j : Fin p.block => decide (j.val < p.columns))) := by rw [hs2]; exact hmask1
        have hXr2 : HasReg s2 .real [p.block] "X_row" := by rw [HasReg, hs2]; exact hXr1
        have hWr2 : HasReg s2 .real [p.block] "W_row" := by rw [HasReg, hs2]; exact hWr1
        have hBr2 : HasReg s2 .real [p.block] "B_row" := by rw [HasReg, hs2]; exact hBr1
        have hmn2 : HasReg s2 .real [] "mean" := by rw [HasReg, hs2]; exact hmn1
        have hrs2 : HasReg s2 .real [] "rstd" := by rw [HasReg, hs2]; exact hrs1
        -- Y_row
        step_opaque_noload
        -- tl.store(Y_ptr + col_offsets, Y_row, mask=mask)
        apply StmtsStruct.store_ptr_mask
          (ptrs := Tile.vec (fun j : Fin p.block => (p.y, idx.toPids 0 * p.yStride + j.val)))
          (masks := Tile.vec (fun j : Fin p.block => decide (j.val < p.columns)))
        · solve_hasEval
        · simp only [Op.SafeAt]; try trivial
        · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hmask2]
        · simp only [Op.SafeAt]; try trivial
        · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hY2, hcols2,
            Option.bind_eq_bind, Option.bind_some]
          apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
          simp only [Tile.ptrAdd, Tile.vec, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex, Int.toNat_natCast]
        · simp only [Op.SafeAt, and_self]; try trivial
        · simp only [Op.MemorySafe, and_self]; try trivial
        · rintro ⟨j, ⟨⟩⟩ hmj
          simp only [Tile.vec, decide_eq_true_eq] at hmj
          exact Or.inr (Or.inr ⟨rfl, j, hmj, rfl⟩)
        · rintro ⟨j, ⟨⟩⟩ hmj
          simp only [Tile.vec, decide_eq_true_eq] at hmj
          simp only [Tile.vec, layerNormLigerFwdBounds, ↓reduceIte]
          exact row_col_lt_mul hpidLt (lt_of_lt_of_le hmj hyS)
        · intro _ _ _ _ _
          exact StmtsStruct.nil trivial
  · intro i j hne ⟨reg, o⟩ h1 h2
    have hpidNe : i.toPids 0 ≠ j.toPids 0 := gridIndex1D_ne_pid0 hne
    rcases h1 with h1m | h1r | ⟨h1Y, c1, hc1, ho1⟩ <;>
    rcases h2 with h2m | h2r | ⟨h2Y, c2, hc2, ho2⟩
    · exact hpidNe (Nat.eq_of_mul_eq_mul_right hmS (congrArg Prod.snd (h1m.symm.trans h2m)))
    · exact hMR (congrArg Prod.fst (h1m.symm.trans h2r))
    · exact hYM (h2Y.symm.trans (congrArg Prod.fst h1m))
    · exact hMR.symm (congrArg Prod.fst (h1r.symm.trans h2m))
    · exact hpidNe (Nat.eq_of_mul_eq_mul_right hrS (congrArg Prod.snd (h1r.symm.trans h2r)))
    · exact hYR (h2Y.symm.trans (congrArg Prod.fst h1r))
    · exact hYM (h1Y.symm.trans (congrArg Prod.fst h2m))
    · exact hYR (h1Y.symm.trans (congrArg Prod.fst h2r))
    · exact hpidNe (row_col_injective (lt_of_lt_of_le hc1 hyS) (lt_of_lt_of_le hc2 hyS) (ho1.symm.trans ho2))

#axiomsClean layerNormLiger_forward_alg_ok
/--
info: Trust assumptions used by layerNormLiger_forward_alg_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions layerNormLiger_forward_alg_ok

#axiomsClean layerNormLiger_forward_structural
/--
info: Trust assumptions used by layerNormLiger_forward_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions layerNormLiger_forward_structural

/-! ## Section 10: `rms_norm_triton` (Row 10 of Batch 2) -/

/-- Active write footprint for `rms_norm_triton` program `idx` on a 1D row grid. -/
def rmsNormTritonWrites (Y : RegionName) (yStrideR yStrideC N B : Nat) {M : Nat}
    (idx : GridIndex ⟨[M]⟩) : WriteFootprint :=
  fun a => a.1 = Y ∧ ∃ c : Fin B, c.val < N ∧ a.2 = idx.toPids 0 * yStrideR + c.val * yStrideC

/-- Allocated memory window for `rms_norm_triton`. -/
def rmsNormTritonBounds (Y X W : RegionName) (M yStrideR xStrideR N : Nat) : RegionBounds :=
  fun r =>
    if r = Y then M * yStrideR
    else if r = X then M * xStrideR
    else if r = W then N
    else 0

/-- Exact algorithm-layer projection for `rms_norm_triton` (`TritonBenchG.RmsNormTriton.kernel`). -/
theorem rmsNormTriton_alg_ok (Y X W : RegionName)
    (yr yc xr xc N : Nat) (eps : ℝ) (B : Nat) :
    (VeriTile.Bench.TritonBenchG.RmsNormTriton.kernel Y X W yr yc xr xc N eps B).toAlgorithm? =
      Except.ok (VeriTile.Bench.TritonBenchG.RmsNormTriton.kernel Y X W yr yc xr xc N eps B).toAlgKernel :=
  rfl

/-- Whole-grid structural contract for `rms_norm_triton` (`TritonBenchG.RmsNormTriton.kernel`):
    ordinary launch existence, cross-program write disjointness, masked write frame,
    and read-domain locality. Zero FP value claims. -/
theorem rmsNormTriton_structural (Y X W : RegionName)
    (hYX : Y ≠ X) (hYW : Y ≠ W) (hXW : X ≠ W)
    {M yr yc xr xc N B : Nat} (eps : ℝ)
    (hyc : 0 < yc) (hyr : N * yc ≤ yr)
    (hxc : 0 < xc) (hxr : N * xc ≤ xr)
    (s : BlockState) :
    GridStructural (VeriTile.Bench.TritonBenchG.RmsNormTriton.kernel Y X W yr yc xr xc N eps B)
      ⟨[M]⟩ s (rmsNormTritonWrites Y yr yc N B) (rmsNormTritonBounds Y X W M yr xr N) := by
  refine mkGridStructural _ ⟨[M]⟩ s (rmsNormTriton_alg_ok Y X W yr yc xr xc N eps B)
    (rmsNormTritonWrites Y yr yc N B) (rmsNormTritonBounds Y X W M yr xr N) ?_ ?_
  · intro idx
    have hpidLt : idx.toPids 0 < M := gridIndex1D_pid0_lt idx
    change StmtsStruct (rmsNormTritonBounds Y X W M yr xr N) (rmsNormTritonWrites Y yr yc N B idx)
      (VeriTile.Bench.TritonBenchG.RmsNormTriton.kernel Y X W yr yc xr xc N eps B).toAlgKernel.body
      (s.withGridIndex idx) (fun _ => True)
    dsimp only [VeriTile.Bench.TritonBenchG.RmsNormTriton.kernel,
      VeriTile.Bench.TritonBenchG.RmsNormTriton.rawKernel,
      VeriTile.Bench.TritonBenchG.RmsNormTriton.epsilonArgument,
      ComputeKernel.withScalarArguments, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
      ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
      ComputeOp.toAlgorithm?, Except.bind, Kernel.body, List.map_cons, List.map_nil,
      List.cons_append, List.nil_append]
    -- 1. eps (opaque FP)
    step_opaque_noload
    -- 2. pid = tl.program_id(0)
    apply StmtsStruct.assign_exact (v := Tile.scalar (idx.toPids 0))
    · simp only [evalOp, BlockState.setReg_pids, BlockState.withGridIndex,
        BlockState.withNumPids_pids, BlockState.withPids_pids]
    · simp only [Op.SafeAt]; try trivial
    -- 3. Y += pid * y_stride_r
    apply StmtsStruct.assign_exact (v := Tile.scalar (Y, idx.toPids 0 * yr))
    · simp only [evalOp, BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some,
        Tile.ptrAdd, Tile.bop, Tile.scalar, NumericDType.mul, NumericDType.add, NumericDType.nat, Broadcast.leftIndex, Broadcast.rightIndex,
        Region.cast, Nat.zero_add]
    · simp only [Op.SafeAt, and_self]; try trivial
    -- 4. X += pid * x_stride_r
    apply StmtsStruct.assign_exact (v := Tile.scalar (X, idx.toPids 0 * xr))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
        BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some,
        Tile.ptrAdd, Tile.bop, Tile.scalar, NumericDType.mul, NumericDType.add, NumericDType.nat, Broadcast.leftIndex, Broadcast.rightIndex,
        Region.cast, Nat.zero_add]
    · simp only [Op.SafeAt, and_self]; try trivial
    -- 5. mask = tl.arange(0, B) < N
    apply StmtsStruct.assign_exact (v := Tile.vec (fun j : Fin B => decide (j.val < N)))
    · simp only [evalOp, Option.bind_eq_bind, Option.bind_some, Tile.cop, Tile.vec, Tile.scalar,
        ComparableDType.nat, Broadcast.leftIndex, Broadcast.rightIndex]
      rfl
    · simp only [Op.SafeAt, and_self]; try trivial
    -- 6. cols = tl.arange(0, B)
    apply StmtsStruct.assign_exact (v := Tile.vec (fun j : Fin B => j.val))
    · simp only [evalOp]
    · simp only [Op.SafeAt]; try trivial
    -- 7. __veritile_load_0 = tl.load(X + cols * xc, mask, other=0.0)
    apply StmtsStruct.assign_opaque
    · solve_hasEval
    · apply op_safeAt_load_ptr_maskOther (by simp only [Op.SafeAt, and_self])
        (by simp only [Op.SafeAt]) (by simp only [Op.SafeAt]) (by simp only [Op.MemorySafe, and_self])
      intro ptrs hptrs i hact
      obtain ⟨masks, hmasks, hmi⟩ := hact
      simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
        BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some] at hptrs hmasks
      cases hptrs; cases hmasks
      rcases i with ⟨j, ⟨⟩⟩
      simp only [Tile.vec, decide_eq_true_eq] at hmi
      simp only [Tile.ptrAdd, Tile.bop, Tile.vec, Tile.scalar, NumericDType.nat,
        Broadcast.leftIndex, Broadcast.rightIndex, rmsNormTritonBounds, hYX.symm, ↓reduceIte]
      exact row_col_lt_mul hpidLt
        (lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hmi hxc) hxr)
    intro _
    -- 8. x = __veritile_load_0.to(fp32)
    step_opaque_noload
    -- 9. var = tl.sum(x * x, axis=0) / N
    step_opaque_noload
    -- 10. rrms = 1 / tl.sqrt(var + eps)
    step_opaque_noload
    -- 11. w = tl.load(W + tl.arange(0, B), mask=mask, other=0.0)
    apply StmtsStruct.assign_opaque
    · solve_hasEval
    · apply op_safeAt_load_region_maskOther (by simp only [Op.SafeAt, and_self])
        (by simp only [Op.SafeAt]) (by simp only [Op.SafeAt])
      intro offs hoffs i hact
      obtain ⟨masks, hmasks, hmi⟩ := hact
      simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
        BlockState.setReg_same] at hoffs hmasks
      cases hoffs; cases hmasks
      rcases i with ⟨j, ⟨⟩⟩
      simp only [Tile.vec, decide_eq_true_eq] at hmi
      simp only [Tile.vec, Region.cast, rmsNormTritonBounds, hYW.symm, hXW.symm, ↓reduceIte]
      exact hmi
    intro _
    -- 12. y = (x * rrms).to(Y.dtype.element_ty) * w
    step_opaque_noload
    -- 13. tl.store(Y + cols * yc, y, mask=mask)
    apply StmtsStruct.store_ptr_mask
      (ptrs := Tile.vec (fun j : Fin B => (Y, idx.toPids 0 * yr + j.val * yc)))
      (masks := Tile.vec (fun j : Fin B => decide (j.val < N)))
    · solve_hasEval
    · simp only [Op.SafeAt]; try trivial
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same]
    · simp only [Op.SafeAt]; try trivial
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
        BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some]
      apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
      simp only [Tile.ptrAdd, Tile.bop, Tile.vec, Tile.scalar, NumericDType.mul, NumericDType.add, NumericDType.nat, Broadcast.leftIndex, Broadcast.rightIndex]
    · simp only [Op.SafeAt, and_self]; try trivial
    · simp only [Op.MemorySafe, and_self]; try trivial
    · rintro ⟨j, ⟨⟩⟩ hmj
      simp only [Tile.vec, decide_eq_true_eq] at hmj
      exact ⟨rfl, j, hmj, rfl⟩
    · rintro ⟨j, ⟨⟩⟩ hmj
      simp only [Tile.vec, decide_eq_true_eq] at hmj
      simp only [Tile.vec, rmsNormTritonBounds, ↓reduceIte]
      exact row_col_lt_mul hpidLt (lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hmj hyc) hyr)
    · intro _ _ _ _ _
      exact StmtsStruct.nil trivial
  · intro i j hne ⟨r, o⟩ ⟨hr1, c1, hc1, ho1⟩ ⟨hr2, c2, hc2, ho2⟩
    exact gridIndex1D_ne_pid0 hne (row_col_injective
      (lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hc1 hyc) hyr)
      (lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hc2 hyc) hyr)
      (ho1.symm.trans ho2))

/-- Specialized structural theorem for `Repairs.RmsNormTriton.kernel` (contiguous stride `N`, col stride `1`). -/
theorem rmsNormTriton_repairs_structural (Y X W : RegionName)
    (hYX : Y ≠ X) (hYW : Y ≠ W) (hXW : X ≠ W)
    {M N B : Nat} (eps : ℝ) (s : BlockState) :
    GridStructural (VeriTile.Bench.Repairs.RmsNormTriton.kernel Y X W N B eps) ⟨[M]⟩ s
      (rmsNormTritonWrites Y N 1 N B) (rmsNormTritonBounds Y X W M N N N) :=
  rmsNormTriton_structural Y X W hYX hYW hXW eps (by decide) (by omega) (by decide) (by omega) s

#axiomsClean rmsNormTriton_alg_ok
/--
info: Trust assumptions used by rmsNormTriton_alg_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions rmsNormTriton_alg_ok

#axiomsClean rmsNormTriton_structural
/--
info: Trust assumptions used by rmsNormTriton_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions rmsNormTriton_structural

#axiomsClean rmsNormTriton_repairs_structural
/--
info: Trust assumptions used by rmsNormTriton_repairs_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions rmsNormTriton_repairs_structural

/-! ## Section 5: `layer_norm_ops` (Row 6 of Batch 2) -/

/-- Active write footprint for `layer_norm_ops` forward program `idx` on a 1D row grid. -/
def layerNormOpsFwdWrites (p : VeriTile.Bench.Repairs.LayerNormOps.ForwardParameters) {M : Nat}
    (idx : GridIndex ⟨[M]⟩) : WriteFootprint :=
  fun a =>
    (p.storeResidual = Bool.true ∧ a.1 = p.residualOut ∧
      ∃ c : Fin p.block, c.val < p.columns ∧ a.2 = idx.toPids 0 * p.residualOutStride + c.val) ∨
    (p.rms = Bool.false ∧ a = (p.mean, idx.toPids 0)) ∨
    a = (p.rstd, idx.toPids 0) ∨
    (a.1 = p.y ∧ ∃ c : Fin p.block, c.val < p.columns ∧ a.2 = idx.toPids 0 * p.yStride + c.val)

/-- Read/write region bounds for `layer_norm_ops` forward on grid `⟨[M]⟩`. -/
def layerNormOpsFwdBounds (p : VeriTile.Bench.Repairs.LayerNormOps.ForwardParameters)
    (M : Nat) : RegionBounds :=
  fun reg =>
    if reg = p.y then M * p.yStride
    else if reg = p.residualOut then M * p.residualOutStride
    else if reg = p.mean then M
    else if reg = p.rstd then M
    else if reg = p.x then M * p.xStride
    else if reg = p.residual then M * p.residualStride
    else if reg = p.weight then p.columns
    else if reg = p.bias then p.columns
    else 0

/-- Exact algorithm-layer projection for `layer_norm_ops` forward kernel. -/
theorem layerNormOps_forward_alg_ok (p : VeriTile.Bench.Repairs.LayerNormOps.ForwardParameters) :
    (VeriTile.Bench.Repairs.LayerNormOps.forwardKernel p).toAlgorithm? =
      Except.ok (VeriTile.Bench.Repairs.LayerNormOps.forwardKernel p).toAlgKernel :=
  rfl

/-- Full structural opaque-FP contract for `layer_norm_ops` forward (all 16 Bool flag combinations). -/
theorem layerNormOps_forward_structural
    (p : VeriTile.Bench.Repairs.LayerNormOps.ForwardParameters)
    (hnodup : [p.y, p.residualOut, p.mean, p.rstd, p.x, p.residual, p.weight, p.bias].Nodup)
    {M : Nat}
    (hyS : p.columns ≤ p.yStride) (hxS : p.columns ≤ p.xStride)
    (hresS : p.columns ≤ p.residualStride) (hroS : p.columns ≤ p.residualOutStride)
    (s : BlockState) :
    GridStructural (VeriTile.Bench.Repairs.LayerNormOps.forwardKernel p) ⟨[M]⟩ s
      (layerNormOpsFwdWrites p) (layerNormOpsFwdBounds p M) := by
  simp only [List.nodup_cons, List.mem_cons, List.not_mem_nil, or_false, not_or,
    ← ne_eq, List.nodup_nil, not_false_eq_true, and_true] at hnodup
  rcases hnodup with ⟨⟨hYRO, hYM, hYR, hYX, hYRes, hYW, hYB⟩,
    ⟨hROM, hROR, hROX, hRORes, hROW, hROB⟩,
    ⟨hMR, hMX, hMRes, hMW, hMB⟩,
    ⟨hRX, hRRes, hRW, hRB⟩,
    ⟨hXRes, hXW, hXB⟩, ⟨hResW, hResB⟩, hWB⟩
  apply mkGridStructural _ _ _ (layerNormOps_forward_alg_ok p)
  · intro idx
    have hpidLt : idx.toPids 0 < M := gridIndex1D_pid0_lt idx
    dsimp only [VeriTile.Bench.Repairs.LayerNormOps.forwardKernel,
      VeriTile.Bench.Repairs.LayerNormOps.forwardSourcePastedKernel,
      ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
      ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
      ComputeOp.toAlgorithm?, Except.bind, Kernel.body]
    -- row = tl.program_id(0)
    apply StmtsStruct.assign_exact (v := Tile.scalar (idx.toPids 0))
    · simp only [evalOp, BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids, Tile.scalar]
    · exact safeAt_programId _ _ _
    -- X += row * xStride
    apply StmtsStruct.assign_exact (v := Tile.scalar (p.x, idx.toPids 0 * p.xStride))
    · simp only [evalOp, BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some,
        Tile.ptrAdd, Tile.bop, Tile.scalar, NumericDType.mul, Broadcast.leftIndex,
        Broadcast.rightIndex, region_cast_self, Nat.zero_add]
    · solve_safeAt_noload
    -- Y += row * yStride
    apply StmtsStruct.assign_exact (v := Tile.scalar (p.y, idx.toPids 0 * p.yStride))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
        BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some,
        Tile.ptrAdd, Tile.bop, Tile.scalar, NumericDType.mul, Broadcast.leftIndex,
        Broadcast.rightIndex, region_cast_self, Nat.zero_add]
    · solve_safeAt_noload
    -- if HAS_RESIDUAL: RESIDUAL += row * residualStride
    apply StmtsStruct.ifThen_constBool
      (Inv := fun u =>
        u.regs .nat [] "row" = some (Tile.scalar (idx.toPids 0)) ∧
        u.regs .ptr [] "X" = some (Tile.scalar (p.x, idx.toPids 0 * p.xStride)) ∧
        u.regs .ptr [] "Y" = some (Tile.scalar (p.y, idx.toPids 0 * p.yStride)) ∧
        (p.hasResidual = Bool.true →
          u.regs .ptr [] "RESIDUAL" = some (Tile.scalar (p.residual, idx.toPids 0 * p.residualStride))))
    · intro _
      apply StmtsStruct.assign_exact (v := Tile.scalar (p.residual, idx.toPids 0 * p.residualStride))
      · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
          BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some,
          Tile.ptrAdd, Tile.bop, Tile.scalar, NumericDType.mul, Broadcast.leftIndex,
          Broadcast.rightIndex, region_cast_self, Nat.zero_add]
      · solve_safeAt_noload
      apply StmtsStruct.nil
      refine ⟨?_, ?_, ?_, fun _ => ?_⟩ <;>
        simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same]
    · intro hfalse
      refine ⟨?_, ?_, ?_, fun h => by rw [hfalse] at h; cases h⟩ <;>
        simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same]
    · intro u1 hInv1 _ _ _
      rcases hInv1 with ⟨hrow1, hX1, hY1, hRes1⟩
      -- if STORE_RESIDUAL_OUT: RESIDUAL_OUT += row * residualOutStride
      apply StmtsStruct.ifThen_constBool
        (Inv := fun u =>
          u.regs .nat [] "row" = some (Tile.scalar (idx.toPids 0)) ∧
          u.regs .ptr [] "X" = some (Tile.scalar (p.x, idx.toPids 0 * p.xStride)) ∧
          u.regs .ptr [] "Y" = some (Tile.scalar (p.y, idx.toPids 0 * p.yStride)) ∧
          (p.hasResidual = Bool.true →
            u.regs .ptr [] "RESIDUAL" = some (Tile.scalar (p.residual, idx.toPids 0 * p.residualStride))) ∧
          (p.storeResidual = Bool.true →
            u.regs .ptr [] "RESIDUAL_OUT" = some (Tile.scalar (p.residualOut, idx.toPids 0 * p.residualOutStride))))
      · intro _
        apply StmtsStruct.assign_exact (v := Tile.scalar (p.residualOut, idx.toPids 0 * p.residualOutStride))
        · simp only [evalOp, hrow1, Option.bind_eq_bind, Option.bind_some,
            Tile.ptrAdd, Tile.bop, Tile.scalar, NumericDType.mul, Broadcast.leftIndex,
            Broadcast.rightIndex, region_cast_self, Nat.zero_add]
        · solve_safeAt_noload
        apply StmtsStruct.nil
        refine ⟨?_, ?_, ?_, fun h => ?_, fun _ => ?_⟩ <;>
          simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
            BlockState.setReg_same, hrow1, hX1, hY1]
        exact hRes1 h
      · intro hfalse
        exact ⟨hrow1, hX1, hY1, hRes1, fun h => by rw [hfalse] at h; cases h⟩
      · intro u2 hInv2 _ _ _
        rcases hInv2 with ⟨hrow2, hX2, hY2, hRes2, hRO2⟩
        -- cols = tl.arange(0, BLOCK_N)
        apply StmtsStruct.assign_exact (v := Tile.vec (fun j : Fin p.block => j.val))
        · simp only [evalOp, Tile.vec]
        · exact safeAt_arange _ _ _
        -- __veritile_load_0 = tl.load(X + cols, mask=cols < N, other=0.0)
        apply StmtsStruct.assign_opaque
        · have : HasReg u2 .ptr [] "X" := ⟨_, hX2⟩
          solve_hasEval
        · apply op_safeAt_load_ptr_maskOther (by solve_safeAt_noload)
            (by solve_safeAt_noload) (by solve_safeAt_noload) (by simp only [Op.MemorySafe, and_self])
          intro ptrs hptrs i hact
          obtain ⟨masks, hmasks, hmi⟩ := hact
          simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
            BlockState.setReg_same, hX2, Option.bind_eq_bind, Option.bind_some] at hptrs hmasks
          cases hptrs; cases hmasks
          rcases i with ⟨j, ⟨⟩⟩
          simp only [Tile.cop, Tile.vec, Tile.scalar, ComparableDType.lt, Broadcast.leftIndex,
            Broadcast.rightIndex, decide_eq_true_eq] at hmi
          simp only [Tile.ptrAdd, Tile.vec, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex,
            layerNormOpsFwdBounds, hYX.symm, hROX.symm, hMX.symm, hRX.symm, ↓reduceIte]
          exact row_col_lt_mul hpidLt (lt_of_lt_of_le hmi hxS)
        intro _
        -- x = __veritile_load_0.to(fp32)
        step_opaque_noload
        -- if HAS_RESIDUAL: residual = tl.load(RESIDUAL + cols, ...).to(fp32); x += residual
        apply StmtsStruct.ifThen_constBool
          (Inv := fun u =>
            u.regs .nat [] "row" = some (Tile.scalar (idx.toPids 0)) ∧
            u.regs .ptr [] "Y" = some (Tile.scalar (p.y, idx.toPids 0 * p.yStride)) ∧
            (p.storeResidual = Bool.true →
              u.regs .ptr [] "RESIDUAL_OUT" = some (Tile.scalar (p.residualOut, idx.toPids 0 * p.residualOutStride))) ∧
            u.regs .nat [p.block] "cols" = some (Tile.vec (fun j : Fin p.block => j.val)) ∧
            HasReg u .real [p.block] "x")
        · intro hhr
          have hResCur := hRes2 hhr
          apply StmtsStruct.assign_opaque
          · have : HasReg u2 .ptr [] "RESIDUAL" := ⟨_, hResCur⟩
            solve_hasEval
          · apply op_safeAt_load_ptr_maskOther (by solve_safeAt_noload)
              (by solve_safeAt_noload) (by solve_safeAt_noload) (by simp only [Op.MemorySafe, and_self])
            intro ptrs hptrs i hact
            obtain ⟨masks, hmasks, hmi⟩ := hact
            simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
              BlockState.setReg_same, hResCur, Option.bind_eq_bind, Option.bind_some] at hptrs hmasks
            cases hptrs; cases hmasks
            rcases i with ⟨j, ⟨⟩⟩
            simp only [Tile.cop, Tile.vec, Tile.scalar, ComparableDType.lt, Broadcast.leftIndex,
              Broadcast.rightIndex, decide_eq_true_eq] at hmi
            simp only [Tile.ptrAdd, Tile.vec, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex,
              layerNormOpsFwdBounds, hYRes.symm, hRORes.symm, hMRes.symm, hRRes.symm, hXRes.symm, ↓reduceIte]
            exact row_col_lt_mul hpidLt (lt_of_lt_of_le hmi hresS)
          intro _
          step_opaque_noload -- residual
          step_opaque_noload -- x += residual
          apply StmtsStruct.nil
          refine ⟨?_, ?_, fun h => ?_, ?_, by solve_hasReg⟩ <;>
            simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
              BlockState.setReg_same, hrow2, hY2]
          exact hRO2 h
        · intro _
          refine ⟨?_, ?_, fun h => ?_, ?_, by solve_hasReg⟩ <;>
            simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
              BlockState.setReg_same, hrow2, hY2]
          exact hRO2 h
        · intro u3 hInv3 _ _ _
          rcases hInv3 with ⟨hrow3, hY3, hRO3, hcols3, hx3⟩
          -- if STORE_RESIDUAL_OUT: tl.store(RESIDUAL_OUT + cols, x, mask=cols < N)
          apply StmtsStruct.ifThen_constBool
            (Inv := fun u =>
              u.regs .nat [] "row" = some (Tile.scalar (idx.toPids 0)) ∧
              u.regs .ptr [] "Y" = some (Tile.scalar (p.y, idx.toPids 0 * p.yStride)) ∧
              u.regs .nat [p.block] "cols" = some (Tile.vec (fun j : Fin p.block => j.val)) ∧
              HasReg u .real [p.block] "x")
          · intro hsr
            have hROCur := hRO3 hsr
            apply StmtsStruct.store_ptr_mask
              (ptrs := Tile.vec (fun j : Fin p.block => (p.residualOut, idx.toPids 0 * p.residualOutStride + j.val)))
              (masks := Tile.vec (fun j : Fin p.block => decide (j.val < p.columns)))
            · solve_hasEval
            · solve_safeAt_noload
            · simp only [evalOp, hcols3, Option.bind_eq_bind, Option.bind_some]
              apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
              simp only [Tile.cop, Tile.vec, Tile.scalar, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex]
              rfl
            · solve_safeAt_noload
            · simp only [evalOp, hROCur, hcols3, Option.bind_eq_bind, Option.bind_some]
              apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
              simp only [Tile.ptrAdd, Tile.vec, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex]
            · solve_safeAt_noload
            · simp only [Op.MemorySafe, and_self]
            · rintro ⟨j, ⟨⟩⟩ hmj
              simp only [Tile.vec, decide_eq_true_eq] at hmj
              exact Or.inl ⟨hsr, rfl, j, hmj, rfl⟩
            · rintro ⟨j, ⟨⟩⟩ hmj
              simp only [Tile.vec, decide_eq_true_eq] at hmj
              simp only [Tile.vec, layerNormOpsFwdBounds, hYRO.symm, ↓reduceIte]
              exact row_col_lt_mul hpidLt (lt_of_lt_of_le hmj hroS)
            · intro u3' hregs3' _ _ _
              apply StmtsStruct.nil
              exact ⟨by rw [hregs3']; exact hrow3, by rw [hregs3']; exact hY3,
                by rw [hregs3']; exact hcols3, by rw [HasReg, hregs3']; exact hx3⟩
          · intro _
            exact ⟨hrow3, hY3, hcols3, hx3⟩
          · intro u4 hInv4 _ _ _
            rcases hInv4 with ⟨hrow4, hY4, hcols4, hx4⟩
            have hcols4Has : HasReg u4 .nat [p.block] "cols" := ⟨_, hcols4⟩
            -- if not IS_RMS_NORM: mean; store(Mean+row, mean); xbar; var else xbar; var
            apply StmtsStruct.ifThenElse_notConstBool
              (Inv := fun u =>
                u.regs .nat [] "row" = some (Tile.scalar (idx.toPids 0)) ∧
                u.regs .ptr [] "Y" = some (Tile.scalar (p.y, idx.toPids 0 * p.yStride)) ∧
                u.regs .nat [p.block] "cols" = some (Tile.vec (fun j : Fin p.block => j.val)) ∧
                HasReg u .real [p.block] "x" ∧
                HasReg u .real [] "var" ∧
                (p.rms = Bool.false → HasReg u .real [] "mean"))
            · intro hrmsFalse
              step_opaque_noload -- mean
              -- tl.store(Mean + row, mean)
              apply StmtsStruct.store_region_none (offs := Tile.scalar (idx.toPids 0))
              · solve_hasEval
              · solve_safeAt_noload
              · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hrow4]
              · solve_safeAt_noload
              · intro _; exact Or.inr (Or.inl ⟨hrmsFalse, by simp only [Tile.scalar, Region.cast]⟩)
              · intro _; simp only [Tile.scalar, Region.cast, layerNormOpsFwdBounds,
                  hYM.symm, hROM.symm, ↓reduceIte]
                exact hpidLt
              · intro u4' hregs4' _ _ _
                have hrow4' : u4'.regs .nat [] "row" = some (Tile.scalar (idx.toPids 0)) := by
                  rw [hregs4']; simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hrow4]
                have hY4' : u4'.regs .ptr [] "Y" = some (Tile.scalar (p.y, idx.toPids 0 * p.yStride)) := by
                  rw [hregs4']; simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hY4]
                have hcols4' : u4'.regs .nat [p.block] "cols" = some (Tile.vec (fun j : Fin p.block => j.val)) := by
                  rw [hregs4']; simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hcols4]
                have hcols4'Has : HasReg u4' .nat [p.block] "cols" := ⟨_, hcols4'⟩
                have hx4' : HasReg u4' .real [p.block] "x" := by
                  rw [HasReg, hregs4']; solve_hasReg
                have hmean4' : HasReg u4' .real [] "mean" := by
                  rw [HasReg, hregs4']; solve_hasReg
                step_opaque_noload -- xbar
                step_opaque_noload -- var
                apply StmtsStruct.nil
                refine ⟨?_, ?_, ?_, by solve_hasReg, by solve_hasReg, fun _ => by solve_hasReg⟩ <;>
                  simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hrow4', hY4', hcols4']
            · intro hrmsTrue
              step_opaque_noload -- xbar
              step_opaque_noload -- var
              apply StmtsStruct.nil
              refine ⟨?_, ?_, ?_, by solve_hasReg, by solve_hasReg, fun h => by rw [hrmsTrue] at h; cases h⟩ <;>
                simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hrow4, hY4, hcols4]
            · intro u5 hInv5 _ _ _
              rcases hInv5 with ⟨hrow5, hY5, hcols5, hx5, hvar5, hmean5⟩
              -- rstd = 1 / tl.sqrt(var + eps)
              step_opaque_noload
              -- tl.store(Rstd + row, rstd)
              apply StmtsStruct.store_region_none (offs := Tile.scalar (idx.toPids 0))
              · solve_hasEval
              · solve_safeAt_noload
              · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hrow5]
              · solve_safeAt_noload
              · intro _; exact Or.inr (Or.inr (Or.inl (by simp only [Tile.scalar, Region.cast])))
              · intro _; simp only [Tile.scalar, Region.cast, layerNormOpsFwdBounds,
                  hYR.symm, hROR.symm, hMR.symm, ↓reduceIte]
                exact hpidLt
              · intro u6 hregs6 _ _ _
                have hY6 : u6.regs .ptr [] "Y" = some (Tile.scalar (p.y, idx.toPids 0 * p.yStride)) := by
                  rw [hregs6]; simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hY5]
                have hcols6 : u6.regs .nat [p.block] "cols" = some (Tile.vec (fun j : Fin p.block => j.val)) := by
                  rw [hregs6]; simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hcols5]
                have hx6 : HasReg u6 .real [p.block] "x" := by rw [HasReg, hregs6]; solve_hasReg
                have hrstd6 : HasReg u6 .real [] "rstd" := by rw [HasReg, hregs6]; solve_hasReg
                have hmean6 : p.rms = Bool.false → HasReg u6 .real [] "mean" := fun h => by
                  rw [HasReg, hregs6]; have := hmean5 h; solve_hasReg
                -- mask = cols < N
                apply StmtsStruct.assign_exact (v := Tile.vec (fun j : Fin p.block => decide (j.val < p.columns)))
                · simp only [evalOp, hcols6, Option.bind_eq_bind, Option.bind_some]
                  apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
                  simp only [Tile.cop, Tile.vec, Tile.scalar, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex]
                  rfl
                · solve_safeAt_noload
                -- __veritile_load_2 = tl.load(W + cols, mask=mask)
                apply StmtsStruct.assign_opaque
                · have : HasReg u6 .nat [p.block] "cols" := ⟨_, hcols6⟩
                  solve_hasEval
                · apply op_safeAt_load_region_mask (by solve_safeAt_noload) (by solve_safeAt_noload)
                  intro offs hoffs i hact
                  obtain ⟨masks, hmasks, hmi⟩ := hact
                  simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                    BlockState.setReg_same, hcols6] at hoffs hmasks
                  cases hoffs; cases hmasks
                  rcases i with ⟨j, ⟨⟩⟩
                  simp only [Tile.vec, decide_eq_true_eq] at hmi
                  simp only [Tile.vec, Region.cast, layerNormOpsFwdBounds,
                    hYW.symm, hROW.symm, hMW.symm, hRW.symm, hXW.symm, hResW.symm, ↓reduceIte]
                  exact hmi
                intro _
                step_opaque_noload -- w
                -- if HAS_BIAS: b = tl.load(B + cols, mask=mask).to(fp32)
                apply StmtsStruct.ifThen_constBool
                  (Inv := fun u =>
                    u.regs .ptr [] "Y" = some (Tile.scalar (p.y, idx.toPids 0 * p.yStride)) ∧
                    u.regs .nat [p.block] "cols" = some (Tile.vec (fun j : Fin p.block => j.val)) ∧
                    u.regs .bool [p.block] "mask" = some (Tile.vec (fun j : Fin p.block => decide (j.val < p.columns))) ∧
                    HasReg u .real [p.block] "x" ∧
                    HasReg u .real [] "rstd" ∧
                    (p.rms = Bool.false → HasReg u .real [] "mean") ∧
                    HasReg u .real [p.block] "w" ∧
                    (p.hasBias = Bool.true → HasReg u .real [p.block] "b"))
                · intro _
                  apply StmtsStruct.assign_opaque
                  · have : HasReg u6 .nat [p.block] "cols" := ⟨_, hcols6⟩
                    solve_hasEval
                  · apply op_safeAt_load_region_mask (by solve_safeAt_noload) (by solve_safeAt_noload)
                    intro offs hoffs i hact
                    obtain ⟨masks, hmasks, hmi⟩ := hact
                    simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                      BlockState.setReg_same, hcols6] at hoffs hmasks
                    cases hoffs; cases hmasks
                    rcases i with ⟨j, ⟨⟩⟩
                    simp only [Tile.vec, decide_eq_true_eq] at hmi
                    simp only [Tile.vec, Region.cast, layerNormOpsFwdBounds,
                      hYB.symm, hROB.symm, hMB.symm, hRB.symm, hXB.symm, hResB.symm, hWB.symm, ↓reduceIte]
                    exact hmi
                  intro _
                  step_opaque_noload -- b
                  apply StmtsStruct.nil
                  refine ⟨?_, ?_, ?_, by solve_hasReg, by solve_hasReg,
                    fun h => by have := hmean6 h; solve_hasReg, by solve_hasReg, fun _ => by solve_hasReg⟩ <;>
                    simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                      BlockState.setReg_same, hY6, hcols6]
                · intro hbfalse
                  refine ⟨?_, ?_, ?_, by solve_hasReg, by solve_hasReg,
                    fun h => by have := hmean6 h; solve_hasReg, by solve_hasReg,
                    fun h => by rw [hbfalse] at h; cases h⟩ <;>
                    simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                      BlockState.setReg_same, hY6, hcols6]
                · intro u7 hInv7 _ _ _
                  rcases hInv7 with ⟨hY7, hcols7, hmask7, hx7, hrstd7, hmean7, hw7, hb7⟩
                  -- x_hat = (x - mean) * rstd if not IS_RMS_NORM else x * rstd
                  apply StmtsStruct.assign_opaque
                  · cases hrms : p.rms
                    · apply hasEval_ite_true
                      · simp only [evalOp, hrms, Option.bind_eq_bind, Option.bind_some, Tile.uop, Tile.scalar, Bool.not_false]
                      · have := hmean7 hrms; solve_hasEval
                    · apply hasEval_ite_false
                      · simp only [evalOp, hrms, Option.bind_eq_bind, Option.bind_some, Tile.uop, Tile.scalar, Bool.not_true]
                      · solve_hasEval
                  · solve_safeAt_noload
                  intro _
                  -- y = x_hat * w + b if HAS_BIAS else x_hat * w
                  apply StmtsStruct.assign_opaque
                  · cases hbias : p.hasBias
                    · apply hasEval_ite_false
                      · simp only [evalOp, hbias]
                      · solve_hasEval
                    · apply hasEval_ite_true
                      · simp only [evalOp, hbias]
                      · have := hb7 hbias; solve_hasEval
                  · solve_safeAt_noload
                  intro _
                  -- tl.store(Y + cols, y, mask=mask)
                  apply StmtsStruct.store_ptr_mask
                    (ptrs := Tile.vec (fun j : Fin p.block => (p.y, idx.toPids 0 * p.yStride + j.val)))
                    (masks := Tile.vec (fun j : Fin p.block => decide (j.val < p.columns)))
                  · solve_hasEval
                  · solve_safeAt_noload
                  · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hmask7]
                  · solve_safeAt_noload
                  · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                      hY7, hcols7, Option.bind_eq_bind, Option.bind_some]
                    apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
                    simp only [Tile.ptrAdd, Tile.vec, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex]
                  · solve_safeAt_noload
                  · simp only [Op.MemorySafe, and_self]
                  · rintro ⟨j, ⟨⟩⟩ hmj
                    simp only [Tile.vec, decide_eq_true_eq] at hmj
                    exact Or.inr (Or.inr (Or.inr ⟨rfl, j, hmj, rfl⟩))
                  · rintro ⟨j, ⟨⟩⟩ hmj
                    simp only [Tile.vec, decide_eq_true_eq] at hmj
                    simp only [Tile.vec, layerNormOpsFwdBounds, ↓reduceIte]
                    exact row_col_lt_mul hpidLt (lt_of_lt_of_le hmj hyS)
                  · intro _ _ _ _ _
                    exact StmtsStruct.nil trivial
  · intro i j hne ⟨reg, o⟩ h1 h2
    have hpidNe : i.toPids 0 ≠ j.toPids 0 := gridIndex1D_ne_pid0 hne
    rcases h1 with ⟨_, h1ro, c1, hc1, ho1⟩ | ⟨_, h1m⟩ | h1r | ⟨h1y, c1, hc1, ho1⟩ <;>
    rcases h2 with ⟨_, h2ro, c2, hc2, ho2⟩ | ⟨_, h2m⟩ | h2r | ⟨h2y, c2, hc2, ho2⟩
    · exact hpidNe (row_col_injective (lt_of_lt_of_le hc1 hroS) (lt_of_lt_of_le hc2 hroS) (ho1.symm.trans ho2))
    · exact hROM (h1ro.symm.trans (congrArg Prod.fst h2m))
    · exact hROR (h1ro.symm.trans (congrArg Prod.fst h2r))
    · exact hYRO (h2y.symm.trans h1ro)
    · exact hROM.symm ((congrArg Prod.fst h1m).symm.trans h2ro)
    · exact hpidNe (congrArg Prod.snd (h1m.symm.trans h2m))
    · exact hMR (congrArg Prod.fst (h1m.symm.trans h2r))
    · exact hYM (h2y.symm.trans (congrArg Prod.fst h1m))
    · exact hROR.symm ((congrArg Prod.fst h1r).symm.trans h2ro)
    · exact hMR.symm (congrArg Prod.fst (h1r.symm.trans h2m))
    · exact hpidNe (congrArg Prod.snd (h1r.symm.trans h2r))
    · exact hYR (h2y.symm.trans (congrArg Prod.fst h1r))
    · exact hYRO (h1y.symm.trans h2ro)
    · exact hYM (h1y.symm.trans (congrArg Prod.fst h2m))
    · exact hYR (h1y.symm.trans (congrArg Prod.fst h2r))
    · exact hpidNe (row_col_injective (lt_of_lt_of_le hc1 hyS) (lt_of_lt_of_le hc2 hyS) (ho1.symm.trans ho2))

#axiomsClean layerNormOps_forward_alg_ok
/--
info: Trust assumptions used by layerNormOps_forward_alg_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions layerNormOps_forward_alg_ok

#axiomsClean layerNormOps_forward_structural
/--
info: Trust assumptions used by layerNormOps_forward_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions layerNormOps_forward_structural

/-! ## Section 6: `layer_norm_fwd` (Row 4 of Batch 2) -/

/-- Active write footprint for `layer_norm_fwd` program `idx` on a 1D row grid. -/
def layerNormFwdWrites
    (Y Y1 RESIDUAL_OUT : RegionName) (DROPOUT_MASK : Region .bool) (Mean Rstd : RegionName)
    (sy sy1 sro M N BN : Nat)
    (isRms sroB hd sdm hx1 hw1 : Bool)
    (idx : GridIndex ⟨[M]⟩) : WriteFootprint :=
  fun a =>
    (hd = Bool.true ∧ sdm = Bool.true ∧ a.1 = DROPOUT_MASK.cast ∧
      ∃ c : Fin BN, c.val < N ∧ a.2 = idx.toPids 0 * N + c.val) ∨
    (hx1 = Bool.true ∧ hd = Bool.true ∧ sdm = Bool.true ∧ a.1 = DROPOUT_MASK.cast ∧
      ∃ c : Fin BN, c.val < N ∧ a.2 = (M + idx.toPids 0) * N + c.val) ∨
    (sroB = Bool.true ∧ a.1 = RESIDUAL_OUT ∧
      ∃ c : Fin BN, c.val < N ∧ a.2 = idx.toPids 0 * sro + c.val) ∨
    (isRms = Bool.false ∧ a = (Mean, idx.toPids 0)) ∨
    a = (Rstd, idx.toPids 0) ∨
    (a.1 = Y ∧ ∃ c : Fin BN, c.val < N ∧ a.2 = idx.toPids 0 * sy + c.val) ∨
    (hw1 = Bool.true ∧ a.1 = Y1 ∧ ∃ c : Fin BN, c.val < N ∧ a.2 = idx.toPids 0 * sy1 + c.val)

/-- Read/write region bounds for `layer_norm_fwd` on grid `⟨[M]⟩`. -/
def layerNormFwdBounds
    (X Y W B RESIDUAL X1 W1 B1 Y1 RESIDUAL_OUT ROWSCALE : RegionName)
    (SEEDS : Region .int) (DROPOUT_MASK : Region .bool) (Mean Rstd : RegionName)
    (sx sy sr sro sx1 sy1 M N : Nat) : RegionBounds :=
  fun reg =>
    if reg = Y then M * sy
    else if reg = Y1 then M * sy1
    else if reg = RESIDUAL_OUT then M * sro
    else if reg = DROPOUT_MASK.cast then 2 * M * N
    else if reg = Mean then M
    else if reg = Rstd then M
    else if reg = X then M * sx
    else if reg = X1 then M * sx1
    else if reg = RESIDUAL then M * sr
    else if reg = ROWSCALE then 2 * M
    else if reg = SEEDS.cast then 2 * M
    else if reg = W then N
    else if reg = B then N
    else if reg = W1 then N
    else if reg = B1 then N
    else 0

/-- Exact algorithm-layer projection for `layer_norm_fwd` (`originalKernel`). -/
theorem layerNormFwd_alg_ok
    (X Y W B RESIDUAL X1 W1 B1 Y1 RESIDUAL_OUT ROWSCALE : RegionName)
    (SEEDS : Region .int) (DROPOUT_MASK : Region .bool) (Mean Rstd : RegionName)
    (sx sy sr sro sx1 sy1 M N : Nat) (eps dp : ℝ) (isRms : Bool)
    (BN : Nat) (hB : Random.ArangeSizeDomain BN)
    (hr sroB hb hd sdm hrs hx1 hw1 hb1 : Bool) :
    (VeriTile.Bench.Repairs.LayerNormFwdSelectedSource.originalKernel
      X Y W B RESIDUAL X1 W1 B1 Y1 RESIDUAL_OUT ROWSCALE SEEDS DROPOUT_MASK Mean Rstd
      sx sy sr sro sx1 sy1 M N eps dp isRms BN hB hr sroB hb hd sdm hrs hx1 hw1 hb1).toAlgorithm? =
    Except.ok (VeriTile.Bench.Repairs.LayerNormFwdSelectedSource.originalKernel
      X Y W B RESIDUAL X1 W1 B1 Y1 RESIDUAL_OUT ROWSCALE SEEDS DROPOUT_MASK Mean Rstd
      sx sy sr sro sx1 sy1 M N eps dp isRms BN hB hr sroB hb hd sdm hrs hx1 hw1 hb1).toAlgKernel :=
  rfl

set_option maxHeartbeats 800000 in
/-- Full structural opaque-FP contract for `layer_norm_fwd` across all 1024 Bool flag combinations. -/
theorem layerNormFwd_structural
    (X Y W B RESIDUAL X1 W1 B1 Y1 RESIDUAL_OUT ROWSCALE : RegionName)
    (SEEDS : Region .int) (DROPOUT_MASK : Region .bool) (Mean Rstd : RegionName)
    (hnodup : [Y, Y1, RESIDUAL_OUT, DROPOUT_MASK.cast, Mean, Rstd,
               X, X1, RESIDUAL, ROWSCALE, SEEDS.cast, W, B, W1, B1].Nodup)
    {sx sy sr sro sx1 sy1 M N : Nat} (eps dp : ℝ) (isRms : Bool)
    {BN : Nat} (hB : Random.ArangeSizeDomain BN)
    (hr sroB hb hd sdm hrs hx1 hw1 hb1 : Bool)
    (hxS : N ≤ sx) (hyS : N ≤ sy) (hrS : N ≤ sr) (hroS : N ≤ sro)
    (hx1S : N ≤ sx1) (hy1S : N ≤ sy1)
    (s : BlockState) :
    GridStructural
      (VeriTile.Bench.Repairs.LayerNormFwdSelectedSource.originalKernel
        X Y W B RESIDUAL X1 W1 B1 Y1 RESIDUAL_OUT ROWSCALE SEEDS DROPOUT_MASK Mean Rstd
        sx sy sr sro sx1 sy1 M N eps dp isRms BN hB hr sroB hb hd sdm hrs hx1 hw1 hb1)
      ⟨[M]⟩ s
      (layerNormFwdWrites Y Y1 RESIDUAL_OUT DROPOUT_MASK Mean Rstd sy sy1 sro M N BN
        isRms sroB hd sdm hx1 hw1)
      (layerNormFwdBounds X Y W B RESIDUAL X1 W1 B1 Y1 RESIDUAL_OUT ROWSCALE SEEDS DROPOUT_MASK
        Mean Rstd sx sy sr sro sx1 sy1 M N) := by
  simp only [List.nodup_cons, List.mem_cons, List.not_mem_nil, or_false, not_or,
    ← ne_eq, List.nodup_nil, not_false_eq_true, and_true] at hnodup
  rcases hnodup with ⟨⟨hYY1, hYRO, hYDM, hYM, hYR, hYX, hYX1, hYRes, hYRS, hYSd, hYW, hYB, hYW1, hYB1⟩,
    ⟨hY1RO, hY1DM, hY1M, hY1R, hY1X, hY1X1, hY1Res, hY1RS, hY1Sd, hY1W, hY1B, hY1W1, hY1B1⟩,
    ⟨hRODM, hROM, hROR, hROX, hROX1, hRORes, hRORS, hROSd, hROW, hROB, hROW1, hROB1⟩,
    ⟨hDMM, hDMR, hDMX, hDMX1, hDMRes, hDMRS, hDMSd, hDMW, hDMB, hDMW1, hDMB1⟩,
    ⟨hMR, hMX, hMX1, hMRes, hMRS, hMSd, hMW, hMB, hMW1, hMB1⟩,
    ⟨hRX, hRX1, hRRes, hRRS, hRSd, hRW, hRB, hRW1, hRB1⟩,
    ⟨hXX1, hXRes, hXRS, hXSd, hXW, hXB, hXW1, hXB1⟩,
    ⟨hX1Res, hX1RS, hX1Sd, hX1W, hX1B, hX1W1, hX1B1⟩,
    ⟨hResRS, hResSd, hResW, hResB, hResW1, hResB1⟩,
    ⟨hRSSd, hRSW, hRSB, hRSW1, hRSB1⟩,
    ⟨hSdW, hSdB, hSdW1, hSdB1⟩,
    ⟨hWB, hWW1, hWB1⟩, ⟨hBW1, hBB1⟩, hW1B1⟩
  apply mkGridStructural _ _ _ (layerNormFwd_alg_ok ..)
  · intro idx
    have hpidLt : idx.toPids 0 < M := gridIndex1D_pid0_lt idx
    dsimp only [VeriTile.Bench.Repairs.LayerNormFwdSelectedSource.originalKernel,
      ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
      ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
      ComputeOp.toAlgorithm?, Except.bind, Kernel.body]
    -- row = tl.program_id(0).to(tl.int64)
    apply StmtsStruct.assign_exact (v := Tile.scalar (idx.toPids 0 : Int))
    · simp only [evalOp, BlockState.withGridIndex, Option.bind_eq_bind, Option.bind_some,
        Tile.scalar, Int.ofNat_eq_natCast]
      rfl
    · solve_safeAt_noload
    -- X += row * sx
    apply StmtsStruct.assign_exact (v := Tile.scalar (X, idx.toPids 0 * sx))
    · simp only [evalOp, BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some,
        Tile.ptrAdd, Tile.bop, Tile.scalar, NumericDType.mul, NumericDType.int,
        Broadcast.leftIndex, Broadcast.rightIndex, region_cast_self, Nat.zero_add, Int.ofNat_eq_natCast,
        ← Int.natCast_mul, Int.toNat_natCast]
    · solve_safeAt_noload
    -- Y += row * sy
    apply StmtsStruct.assign_exact (v := Tile.scalar (Y, idx.toPids 0 * sy))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
        BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some,
        Tile.ptrAdd, Tile.bop, Tile.scalar, NumericDType.mul, NumericDType.int,
        Broadcast.leftIndex, Broadcast.rightIndex, region_cast_self, Nat.zero_add, Int.ofNat_eq_natCast,
        ← Int.natCast_mul, Int.toNat_natCast]
    · solve_safeAt_noload
    -- if HAS_RESIDUAL: RESIDUAL += row * sr
    apply StmtsStruct.ifThen_constBool
      (Inv := fun u =>
        u.regs .int [] "row" = some (Tile.scalar (idx.toPids 0 : Int)) ∧
        u.regs .ptr [] "X" = some (Tile.scalar (X, idx.toPids 0 * sx)) ∧
        u.regs .ptr [] "Y" = some (Tile.scalar (Y, idx.toPids 0 * sy)) ∧
        (hr = Bool.true → u.regs .ptr [] "RESIDUAL" = some (Tile.scalar (RESIDUAL, idx.toPids 0 * sr))))
    · intro _
      apply StmtsStruct.assign_exact (v := Tile.scalar (RESIDUAL, idx.toPids 0 * sr))
      · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
          BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some,
          Tile.ptrAdd, Tile.bop, Tile.scalar, NumericDType.mul, NumericDType.int,
          Broadcast.leftIndex, Broadcast.rightIndex, region_cast_self, Nat.zero_add, Int.ofNat_eq_natCast,
          ← Int.natCast_mul, Int.toNat_natCast]
      · solve_safeAt_noload
      apply StmtsStruct.nil
      refine ⟨?_, ?_, ?_, fun _ => ?_⟩ <;>
        simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same]
    · intro hfalse
      refine ⟨?_, ?_, ?_, fun h => by rw [hfalse] at h; cases h⟩ <;>
        simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same]
    · intro u1 hInv1 _ _ _
      rcases hInv1 with ⟨hrow1, hX1, hY1, hRes1⟩
      -- if STORE_RESIDUAL_OUT: RESIDUAL_OUT += row * sro
      apply StmtsStruct.ifThen_constBool
        (Inv := fun u =>
          u.regs .int [] "row" = some (Tile.scalar (idx.toPids 0 : Int)) ∧
          u.regs .ptr [] "X" = some (Tile.scalar (X, idx.toPids 0 * sx)) ∧
          u.regs .ptr [] "Y" = some (Tile.scalar (Y, idx.toPids 0 * sy)) ∧
          (hr = Bool.true → u.regs .ptr [] "RESIDUAL" = some (Tile.scalar (RESIDUAL, idx.toPids 0 * sr))) ∧
          (sroB = Bool.true → u.regs .ptr [] "RESIDUAL_OUT" = some (Tile.scalar (RESIDUAL_OUT, idx.toPids 0 * sro))))
      · intro _
        apply StmtsStruct.assign_exact (v := Tile.scalar (RESIDUAL_OUT, idx.toPids 0 * sro))
        · simp only [evalOp, hrow1, Option.bind_eq_bind, Option.bind_some,
            Tile.ptrAdd, Tile.bop, Tile.scalar, NumericDType.mul, NumericDType.int,
            Broadcast.leftIndex, Broadcast.rightIndex, region_cast_self, Nat.zero_add, Int.ofNat_eq_natCast,
            ← Int.natCast_mul, Int.toNat_natCast]
        · solve_safeAt_noload
        apply StmtsStruct.nil
        refine ⟨?_, ?_, ?_, fun h => ?_, fun _ => ?_⟩ <;>
          simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
            BlockState.setReg_same, hrow1, hX1, hY1]
        exact hRes1 h
      · intro hfalse
        exact ⟨hrow1, hX1, hY1, hRes1, fun h => by rw [hfalse] at h; cases h⟩
      · intro u2 hInv2 _ _ _
        rcases hInv2 with ⟨hrow2, hX2, hY2, hRes2, hRO2⟩
        -- if HAS_X1: X1 += row * sx1
        apply StmtsStruct.ifThen_constBool
          (Inv := fun u =>
            u.regs .int [] "row" = some (Tile.scalar (idx.toPids 0 : Int)) ∧
            u.regs .ptr [] "X" = some (Tile.scalar (X, idx.toPids 0 * sx)) ∧
            u.regs .ptr [] "Y" = some (Tile.scalar (Y, idx.toPids 0 * sy)) ∧
            (hr = Bool.true → u.regs .ptr [] "RESIDUAL" = some (Tile.scalar (RESIDUAL, idx.toPids 0 * sr))) ∧
            (sroB = Bool.true → u.regs .ptr [] "RESIDUAL_OUT" = some (Tile.scalar (RESIDUAL_OUT, idx.toPids 0 * sro))) ∧
            (hx1 = Bool.true → u.regs .ptr [] "X1" = some (Tile.scalar (X1, idx.toPids 0 * sx1))))
        · intro _
          apply StmtsStruct.assign_exact (v := Tile.scalar (X1, idx.toPids 0 * sx1))
          · simp only [evalOp, hrow2, Option.bind_eq_bind, Option.bind_some,
              Tile.ptrAdd, Tile.bop, Tile.scalar, NumericDType.mul, NumericDType.int,
              Broadcast.leftIndex, Broadcast.rightIndex, region_cast_self, Nat.zero_add, Int.ofNat_eq_natCast,
              ← Int.natCast_mul, Int.toNat_natCast]
          · solve_safeAt_noload
          apply StmtsStruct.nil
          refine ⟨?_, ?_, ?_, fun h => ?_, fun h => ?_, fun _ => ?_⟩ <;>
            simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
              BlockState.setReg_same, hrow2, hX2, hY2]
          · exact hRes2 h
          · exact hRO2 h
        · intro hfalse
          exact ⟨hrow2, hX2, hY2, hRes2, hRO2, fun h => by rw [hfalse] at h; cases h⟩
        · intro u3 hInv3 _ _ _
          rcases hInv3 with ⟨hrow3, hX3, hY3, hRes3, hRO3, hX1_3⟩
          -- if HAS_W1: Y1 += row * sy1
          apply StmtsStruct.ifThen_constBool
            (Inv := fun u =>
              u.regs .int [] "row" = some (Tile.scalar (idx.toPids 0 : Int)) ∧
              u.regs .ptr [] "X" = some (Tile.scalar (X, idx.toPids 0 * sx)) ∧
              u.regs .ptr [] "Y" = some (Tile.scalar (Y, idx.toPids 0 * sy)) ∧
              (hr = Bool.true → u.regs .ptr [] "RESIDUAL" = some (Tile.scalar (RESIDUAL, idx.toPids 0 * sr))) ∧
              (sroB = Bool.true → u.regs .ptr [] "RESIDUAL_OUT" = some (Tile.scalar (RESIDUAL_OUT, idx.toPids 0 * sro))) ∧
              (hx1 = Bool.true → u.regs .ptr [] "X1" = some (Tile.scalar (X1, idx.toPids 0 * sx1))) ∧
              (hw1 = Bool.true → u.regs .ptr [] "Y1" = some (Tile.scalar (Y1, idx.toPids 0 * sy1))))
          · intro _
            apply StmtsStruct.assign_exact (v := Tile.scalar (Y1, idx.toPids 0 * sy1))
            · simp only [evalOp, hrow3, Option.bind_eq_bind, Option.bind_some,
                Tile.ptrAdd, Tile.bop, Tile.scalar, NumericDType.mul, NumericDType.int,
                Broadcast.leftIndex, Broadcast.rightIndex, region_cast_self, Nat.zero_add, Int.ofNat_eq_natCast,
                ← Int.natCast_mul, Int.toNat_natCast]
            · solve_safeAt_noload
            apply StmtsStruct.nil
            refine ⟨?_, ?_, ?_, fun h => ?_, fun h => ?_, fun h => ?_, fun _ => ?_⟩ <;>
              simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                BlockState.setReg_same, hrow3, hX3, hY3]
            · exact hRes3 h
            · exact hRO3 h
            · exact hX1_3 h
          · intro hfalse
            exact ⟨hrow3, hX3, hY3, hRes3, hRO3, hX1_3, fun h => by rw [hfalse] at h; cases h⟩
          · intro u4 hInv4 _ _ _
            rcases hInv4 with ⟨hrow4, hX4, hY4, hRes4, hRO4, hX1_4, hY1_4⟩
            -- cols = tl.arange(0, BLOCK_N)
            apply StmtsStruct.assign_exact (v := Tile.vec (fun j : Fin (Random.i32ArangeSize BN hB) => j.val))
            · simp only [evalOp, Tile.vec]
            · exact safeAt_arange _ _ _
            -- __veritile_load_0 = tl.load(X + cols, mask=cols < N, other=0.0)
            apply StmtsStruct.assign_opaque
            · have : HasReg u4 .ptr [] "X" := ⟨_, hX4⟩
              solve_hasEval
            · apply op_safeAt_load_ptr_maskOther (by solve_safeAt_noload)
                (by solve_safeAt_noload) (by solve_safeAt_noload) (by simp only [Op.MemorySafe, and_self])
              intro ptrs hptrs i hact
              obtain ⟨masks, hmasks, hmi⟩ := hact
              simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                BlockState.setReg_same, hX4, Option.bind_eq_bind, Option.bind_some] at hptrs hmasks
              cases hptrs; cases hmasks
              rcases i with ⟨j, ⟨⟩⟩
              simp only [Tile.cop, Tile.vec, Tile.scalar, ComparableDType.lt, Broadcast.leftIndex,
                Broadcast.rightIndex, decide_eq_true_eq] at hmi
              simp only [Tile.ptrAdd, Tile.vec, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex,
                layerNormFwdBounds, hYX.symm, hY1X.symm, hROX.symm, hDMX.symm, hMX.symm, hRX.symm, ↓reduceIte]
              exact row_col_lt_mul hpidLt (lt_of_lt_of_le hmi hxS)
            intro _
            step_opaque_noload -- x
            -- if HAS_ROWSCALE: rowscale = tl.load(ROWSCALE + row).to(fp32); x *= rowscale
            apply StmtsStruct.ifThen_constBool
              (Inv := fun u =>
                u.regs .int [] "row" = some (Tile.scalar (idx.toPids 0 : Int)) ∧
                u.regs .ptr [] "Y" = some (Tile.scalar (Y, idx.toPids 0 * sy)) ∧
                (hr = Bool.true → u.regs .ptr [] "RESIDUAL" = some (Tile.scalar (RESIDUAL, idx.toPids 0 * sr))) ∧
                (sroB = Bool.true → u.regs .ptr [] "RESIDUAL_OUT" = some (Tile.scalar (RESIDUAL_OUT, idx.toPids 0 * sro))) ∧
                (hx1 = Bool.true → u.regs .ptr [] "X1" = some (Tile.scalar (X1, idx.toPids 0 * sx1))) ∧
                (hw1 = Bool.true → u.regs .ptr [] "Y1" = some (Tile.scalar (Y1, idx.toPids 0 * sy1))) ∧
                u.regs .nat [Random.i32ArangeSize BN hB] "cols" = some (Tile.vec (fun j : Fin (Random.i32ArangeSize BN hB) => j.val)) ∧
                HasReg u .real [Random.i32ArangeSize BN hB] "x")
            · intro _
              apply StmtsStruct.assign_opaque
              · have : HasReg u4 .int [] "row" := ⟨_, hrow4⟩
                solve_hasEval
              · apply op_safeAt_load_region_none (by solve_safeAt_noload)
                intro offs hoffs i
                simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                  hrow4, Option.bind_eq_bind, Option.bind_some] at hoffs
                cases hoffs
                simp only [Tile.scalar, region_cast_self, Int.toNat_natCast, layerNormFwdBounds,
                  hYRS.symm, hY1RS.symm, hRORS.symm, hDMRS.symm, hMRS.symm, hRRS.symm,
                  hXRS.symm, hX1RS.symm, hResRS.symm, ↓reduceIte]
                exact (by omega : idx.toPids 0 < 2 * M)
              intro _
              step_opaque_noload -- rowscale
              step_opaque_noload -- x *= rowscale
              apply StmtsStruct.nil
              refine ⟨?_, ?_, fun h => ?_, fun h => ?_, fun h => ?_, fun h => ?_, ?_, by solve_hasReg⟩ <;>
                simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                  BlockState.setReg_same, hrow4, hY4]
              · exact hRes4 h
              · exact hRO4 h
              · exact hX1_4 h
              · exact hY1_4 h
            · intro _
              refine ⟨?_, ?_, fun h => ?_, fun h => ?_, fun h => ?_, fun h => ?_, ?_, by solve_hasReg⟩ <;>
                simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                  BlockState.setReg_same, hrow4, hY4]
              · exact hRes4 h
              · exact hRO4 h
              · exact hX1_4 h
              · exact hY1_4 h
            · intro u5 hInv5 _ _ _
              rcases hInv5 with ⟨hrow5, hY5, hRes5, hRO5, hX1_5, hY1_5, hcols5, hx5⟩
              -- if HAS_DROPOUT: keep_mask; x; if STORE_DROPOUT_MASK: store(DROPOUT_MASK + row*N + cols, ...)
              apply StmtsStruct.ifThen_constBool
                (Inv := fun u =>
                  u.regs .int [] "row" = some (Tile.scalar (idx.toPids 0 : Int)) ∧
                  u.regs .ptr [] "Y" = some (Tile.scalar (Y, idx.toPids 0 * sy)) ∧
                  (hr = Bool.true → u.regs .ptr [] "RESIDUAL" = some (Tile.scalar (RESIDUAL, idx.toPids 0 * sr))) ∧
                  (sroB = Bool.true → u.regs .ptr [] "RESIDUAL_OUT" = some (Tile.scalar (RESIDUAL_OUT, idx.toPids 0 * sro))) ∧
                  (hx1 = Bool.true → u.regs .ptr [] "X1" = some (Tile.scalar (X1, idx.toPids 0 * sx1))) ∧
                  (hw1 = Bool.true → u.regs .ptr [] "Y1" = some (Tile.scalar (Y1, idx.toPids 0 * sy1))) ∧
                  u.regs .nat [Random.i32ArangeSize BN hB] "cols" = some (Tile.vec (fun j : Fin (Random.i32ArangeSize BN hB) => j.val)) ∧
                  HasReg u .real [Random.i32ArangeSize BN hB] "x")
              · intro hhd
                -- keep_mask
                apply StmtsStruct.assign_opaque
                · apply hasEval_gt
                  · apply hasEval_withPrecision
                    apply hasEval_rand_u32_arange (hB := hB)
                    · have : HasReg u5 .int [] "row" := ⟨_, hrow5⟩
                      solve_hasEval
                    · simp only [evalOp, hcols5]
                  · exact hasEval_withPrecision (hasEval_const _ _)
                · apply safeAt_gt
                  · apply safeAt_withPrecision
                    apply safeAt_rand
                    · apply safeAt_castNatToInt; apply safeAt_castIntToNat; apply safeAt_mod
                      · apply op_safeAt_load_region_none (by solve_safeAt_noload)
                        intro offs hoffs i
                        simp only [evalOp, hrow5, Option.bind_eq_bind, Option.bind_some] at hoffs
                        cases hoffs
                        simp only [Tile.scalar, Int.toNat_natCast, layerNormFwdBounds,
                          hYSd.symm, hY1Sd.symm, hROSd.symm, hDMSd.symm, hMSd.symm, hRSd.symm,
                          hXSd.symm, hX1Sd.symm, hResSd.symm, hRSSd.symm, ↓reduceIte]
                        exact (by omega : idx.toPids 0 < 2 * M)
                      · exact safeAt_full (safeAt_constInt _ _ _)
                    · exact safeAt_castNatToInt (safeAt_ref _ _ _ _ _)
                  · exact safeAt_withPrecision (safeAt_const _ _ _)
                intro _
                step_opaque_noload -- x = tl.where(keep_mask, ...)
                -- if STORE_DROPOUT_MASK: tl.store(DROPOUT_MASK + row * N + cols, ...)
                apply StmtsStruct.ifThen_constBool
                  (Inv := fun u =>
                    u.regs .int [] "row" = some (Tile.scalar (idx.toPids 0 : Int)) ∧
                    u.regs .ptr [] "Y" = some (Tile.scalar (Y, idx.toPids 0 * sy)) ∧
                    (hr = Bool.true → u.regs .ptr [] "RESIDUAL" = some (Tile.scalar (RESIDUAL, idx.toPids 0 * sr))) ∧
                    (sroB = Bool.true → u.regs .ptr [] "RESIDUAL_OUT" = some (Tile.scalar (RESIDUAL_OUT, idx.toPids 0 * sro))) ∧
                    (hx1 = Bool.true → u.regs .ptr [] "X1" = some (Tile.scalar (X1, idx.toPids 0 * sx1))) ∧
                    (hw1 = Bool.true → u.regs .ptr [] "Y1" = some (Tile.scalar (Y1, idx.toPids 0 * sy1))) ∧
                    u.regs .nat [Random.i32ArangeSize BN hB] "cols" = some (Tile.vec (fun j : Fin (Random.i32ArangeSize BN hB) => j.val)) ∧
                    HasReg u .real [Random.i32ArangeSize BN hB] "x")
                · intro hsdm
                  apply StmtsStruct.store_region_mask
                    (offs := Tile.vec (fun j : Fin (Random.i32ArangeSize BN hB) => idx.toPids 0 * N + j.val))
                    (masks := Tile.vec (fun j : Fin (Random.i32ArangeSize BN hB) => decide (j.val < N)))
                  · solve_hasEval
                  · solve_safeAt_noload
                  · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                      hcols5, Option.bind_eq_bind, Option.bind_some]
                    apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
                    simp only [Tile.cop, Tile.vec, Tile.scalar, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex]
                    rfl
                  · solve_safeAt_noload
                  · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                      hrow5, hcols5, Option.bind_eq_bind, Option.bind_some]
                    apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
                    simp only [Tile.bop, Tile.vec, Tile.scalar, NumericDType.add, NumericDType.mul, NumericDType.int,
                      Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast, ← Int.natCast_mul,
                      ← Int.natCast_add, Int.toNat_natCast]
                  · solve_safeAt_noload
                  · rintro ⟨j, ⟨⟩⟩ hmj
                    simp only [Tile.vec, decide_eq_true_eq] at hmj
                    exact Or.inl ⟨hhd, hsdm, rfl, ⟨j.val, j.isLt⟩, hmj, rfl⟩
                  · rintro ⟨j, ⟨⟩⟩ hmj
                    simp only [Tile.vec, decide_eq_true_eq] at hmj
                    simp only [Tile.vec, layerNormFwdBounds, hYDM.symm, hY1DM.symm, hRODM.symm, ↓reduceIte]
                    have h1 := row_col_lt_mul hpidLt hmj
                    have h2 : M * N ≤ 2 * M * N := by
                      have : M ≤ 2 * M := by omega
                      exact Nat.mul_le_mul_right N this
                    exact lt_of_lt_of_le h1 h2
                  · intro u5' hregs5' _ _ _
                    apply StmtsStruct.nil
                    refine ⟨?_, ?_, fun h => ?_, fun h => ?_, fun h => ?_, fun h => ?_, ?_, by rw [HasReg, hregs5']; solve_hasReg⟩ <;>
                      rw [hregs5'] <;>
                      simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                        hrow5, hY5, hcols5]
                    · exact hRes5 h
                    · exact hRO5 h
                    · exact hX1_5 h
                    · exact hY1_5 h
                · intro _
                  refine ⟨?_, ?_, fun h => ?_, fun h => ?_, fun h => ?_, fun h => ?_, ?_, by solve_hasReg⟩ <;>
                    simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                      hrow5, hY5, hcols5]
                  · exact hRes5 h
                  · exact hRO5 h
                  · exact hX1_5 h
                  · exact hY1_5 h
                · intro u5'' hInv5'' _ _ _
                  exact StmtsStruct.nil hInv5''
              · intro _
                exact ⟨hrow5, hY5, hRes5, hRO5, hX1_5, hY1_5, hcols5, hx5⟩
              · intro u6 hInv6 _ _ _
                rcases hInv6 with ⟨hrow6, hY6, hRes6, hRO6, hX1_6, hY1_6, hcols6, hx6⟩
                -- if HAS_X1: load x1; if HAS_ROWSCALE; if HAS_DROPOUT; x += x1
                apply StmtsStruct.ifThen_constBool
                  (Inv := fun u =>
                    u.regs .int [] "row" = some (Tile.scalar (idx.toPids 0 : Int)) ∧
                    u.regs .ptr [] "Y" = some (Tile.scalar (Y, idx.toPids 0 * sy)) ∧
                    (hr = Bool.true → u.regs .ptr [] "RESIDUAL" = some (Tile.scalar (RESIDUAL, idx.toPids 0 * sr))) ∧
                    (sroB = Bool.true → u.regs .ptr [] "RESIDUAL_OUT" = some (Tile.scalar (RESIDUAL_OUT, idx.toPids 0 * sro))) ∧
                    (hw1 = Bool.true → u.regs .ptr [] "Y1" = some (Tile.scalar (Y1, idx.toPids 0 * sy1))) ∧
                    u.regs .nat [Random.i32ArangeSize BN hB] "cols" = some (Tile.vec (fun j : Fin (Random.i32ArangeSize BN hB) => j.val)) ∧
                    HasReg u .real [Random.i32ArangeSize BN hB] "x")
                · intro hhx1
                  have hX1Cur := hX1_6 hhx1
                  apply StmtsStruct.assign_opaque
                  · have : HasReg u6 .ptr [] "X1" := ⟨_, hX1Cur⟩
                    have : HasReg u6 .nat [Random.i32ArangeSize BN hB] "cols" := ⟨_, hcols6⟩
                    solve_hasEval
                  · apply op_safeAt_load_ptr_maskOther (by solve_safeAt_noload)
                      (by solve_safeAt_noload) (by solve_safeAt_noload) (by simp only [Op.MemorySafe, and_self])
                    intro ptrs hptrs i hact
                    obtain ⟨masks, hmasks, hmi⟩ := hact
                    simp only [evalOp, hX1Cur, hcols6, Option.bind_eq_bind, Option.bind_some] at hptrs hmasks
                    cases hptrs; cases hmasks
                    rcases i with ⟨j, ⟨⟩⟩
                    simp only [Tile.cop, Tile.vec, Tile.scalar, ComparableDType.lt, Broadcast.leftIndex,
                      Broadcast.rightIndex, decide_eq_true_eq] at hmi
                    simp only [Tile.ptrAdd, Tile.vec, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex,
                      layerNormFwdBounds, hYX1.symm, hY1X1.symm, hROX1.symm, hDMX1.symm, hMX1.symm,
                      hRX1.symm, hXX1.symm, ↓reduceIte]
                    exact row_col_lt_mul hpidLt (lt_of_lt_of_le hmi hx1S)
                  intro _
                  step_opaque_noload -- x1
                  -- if HAS_ROWSCALE inside HAS_X1
                  apply StmtsStruct.ifThen_constBool
                    (Inv := fun u =>
                      u.regs .int [] "row" = some (Tile.scalar (idx.toPids 0 : Int)) ∧
                      u.regs .ptr [] "Y" = some (Tile.scalar (Y, idx.toPids 0 * sy)) ∧
                      (hr = Bool.true → u.regs .ptr [] "RESIDUAL" = some (Tile.scalar (RESIDUAL, idx.toPids 0 * sr))) ∧
                      (sroB = Bool.true → u.regs .ptr [] "RESIDUAL_OUT" = some (Tile.scalar (RESIDUAL_OUT, idx.toPids 0 * sro))) ∧
                      (hw1 = Bool.true → u.regs .ptr [] "Y1" = some (Tile.scalar (Y1, idx.toPids 0 * sy1))) ∧
                      u.regs .nat [Random.i32ArangeSize BN hB] "cols" = some (Tile.vec (fun j : Fin (Random.i32ArangeSize BN hB) => j.val)) ∧
                      HasReg u .real [Random.i32ArangeSize BN hB] "x" ∧
                      HasReg u .real [Random.i32ArangeSize BN hB] "x1")
                  · intro _
                    apply StmtsStruct.assign_opaque
                    · have : HasReg u6 .int [] "row" := ⟨_, hrow6⟩
                      solve_hasEval
                    · apply op_safeAt_load_region_none (by solve_safeAt_noload)
                      intro offs hoffs i
                      simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                        hrow6, Option.bind_eq_bind, Option.bind_some] at hoffs
                      cases hoffs
                      simp only [Tile.bop, Tile.scalar, NumericDType.add,
                        Broadcast.leftIndex, Broadcast.rightIndex, region_cast_self, Int.ofNat_eq_natCast,
                        ← Int.natCast_add, Int.toNat_natCast, layerNormFwdBounds,
                        hYRS.symm, hY1RS.symm, hRORS.symm, hDMRS.symm, hMRS.symm, hRRS.symm,
                        hXRS.symm, hX1RS.symm, hResRS.symm, ↓reduceIte]
                      exact (by omega : M + idx.toPids 0 < 2 * M)
                    intro _
                    step_opaque_noload -- rowscale
                    step_opaque_noload -- x1 *= rowscale
                    apply StmtsStruct.nil
                    refine ⟨?_, ?_, fun h => ?_, fun h => ?_, fun h => ?_, ?_, by solve_hasReg, by solve_hasReg⟩ <;>
                      simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                        hrow6, hY6, hcols6]
                    · exact hRes6 h
                    · exact hRO6 h
                    · exact hY1_6 h
                  · intro _
                    refine ⟨?_, ?_, fun h => ?_, fun h => ?_, fun h => ?_, ?_, by solve_hasReg, by solve_hasReg⟩ <;>
                      simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                        hrow6, hY6, hcols6]
                    · exact hRes6 h
                    · exact hRO6 h
                    · exact hY1_6 h
                  · intro u6a hInv6a _ _ _
                    rcases hInv6a with ⟨hrow6a, hY6a, hRes6a, hRO6a, hY1_6a, hcols6a, hx6a, hx1_6a⟩
                    -- if HAS_DROPOUT inside HAS_X1
                    apply StmtsStruct.ifThen_constBool
                      (Inv := fun u =>
                        u.regs .int [] "row" = some (Tile.scalar (idx.toPids 0 : Int)) ∧
                        u.regs .ptr [] "Y" = some (Tile.scalar (Y, idx.toPids 0 * sy)) ∧
                        (hr = Bool.true → u.regs .ptr [] "RESIDUAL" = some (Tile.scalar (RESIDUAL, idx.toPids 0 * sr))) ∧
                        (sroB = Bool.true → u.regs .ptr [] "RESIDUAL_OUT" = some (Tile.scalar (RESIDUAL_OUT, idx.toPids 0 * sro))) ∧
                        (hw1 = Bool.true → u.regs .ptr [] "Y1" = some (Tile.scalar (Y1, idx.toPids 0 * sy1))) ∧
                        u.regs .nat [Random.i32ArangeSize BN hB] "cols" = some (Tile.vec (fun j : Fin (Random.i32ArangeSize BN hB) => j.val)) ∧
                        HasReg u .real [Random.i32ArangeSize BN hB] "x" ∧
                        HasReg u .real [Random.i32ArangeSize BN hB] "x1")
                    · intro hhd
                      apply StmtsStruct.assign_opaque
                      · apply hasEval_gt
                        · apply hasEval_withPrecision
                          apply hasEval_rand_u32_arange (hB := hB)
                          · have : HasReg u6a .int [] "row" := ⟨_, hrow6a⟩
                            solve_hasEval
                          · simp only [evalOp, hcols6a]
                        · exact hasEval_withPrecision (hasEval_const _ _)
                      · apply safeAt_gt
                        · apply safeAt_withPrecision
                          apply safeAt_rand
                          · apply safeAt_castNatToInt; apply safeAt_castIntToNat; apply safeAt_mod
                            · apply op_safeAt_load_region_none (by solve_safeAt_noload)
                              intro offs hoffs i
                              simp only [evalOp, hrow6a, Option.bind_eq_bind, Option.bind_some] at hoffs
                              cases hoffs
                              simp only [Tile.bop, Tile.scalar, NumericDType.add,
                                Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast,
                                ← Int.natCast_add, Int.toNat_natCast, layerNormFwdBounds,
                                hYSd.symm, hY1Sd.symm, hROSd.symm, hDMSd.symm, hMSd.symm, hRSd.symm,
                                hXSd.symm, hX1Sd.symm, hResSd.symm, hRSSd.symm, ↓reduceIte]
                              exact (by omega : M + idx.toPids 0 < 2 * M)
                            · exact safeAt_full (safeAt_constInt _ _ _)
                          · exact safeAt_castNatToInt (safeAt_ref _ _ _ _ _)
                        · exact safeAt_withPrecision (safeAt_const _ _ _)
                      intro _
                      step_opaque_noload -- x1 = tl.where(...)
                      -- if STORE_DROPOUT_MASK inside HAS_X1
                      apply StmtsStruct.ifThen_constBool
                        (Inv := fun u =>
                          u.regs .int [] "row" = some (Tile.scalar (idx.toPids 0 : Int)) ∧
                          u.regs .ptr [] "Y" = some (Tile.scalar (Y, idx.toPids 0 * sy)) ∧
                          (hr = Bool.true → u.regs .ptr [] "RESIDUAL" = some (Tile.scalar (RESIDUAL, idx.toPids 0 * sr))) ∧
                          (sroB = Bool.true → u.regs .ptr [] "RESIDUAL_OUT" = some (Tile.scalar (RESIDUAL_OUT, idx.toPids 0 * sro))) ∧
                          (hw1 = Bool.true → u.regs .ptr [] "Y1" = some (Tile.scalar (Y1, idx.toPids 0 * sy1))) ∧
                          u.regs .nat [Random.i32ArangeSize BN hB] "cols" = some (Tile.vec (fun j : Fin (Random.i32ArangeSize BN hB) => j.val)) ∧
                          HasReg u .real [Random.i32ArangeSize BN hB] "x" ∧
                          HasReg u .real [Random.i32ArangeSize BN hB] "x1")
                      · intro hsdm
                        apply StmtsStruct.store_region_mask
                          (offs := Tile.vec (fun j : Fin (Random.i32ArangeSize BN hB) => (M + idx.toPids 0) * N + j.val))
                          (masks := Tile.vec (fun j : Fin (Random.i32ArangeSize BN hB) => decide (j.val < N)))
                        · solve_hasEval
                        · solve_safeAt_noload
                        · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                            hcols6a, Option.bind_eq_bind, Option.bind_some]
                          apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
                          simp only [Tile.cop, Tile.vec, Tile.scalar, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex]
                          rfl
                        · solve_safeAt_noload
                        · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                            hrow6a, hcols6a, Option.bind_eq_bind, Option.bind_some]
                          apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
                          simp only [Tile.bop, Tile.vec, Tile.scalar, NumericDType.add, NumericDType.mul, NumericDType.int,
                            Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast, ← Int.natCast_add,
                            ← Int.natCast_mul, Int.toNat_natCast]
                        · solve_safeAt_noload
                        · rintro ⟨j, ⟨⟩⟩ hmj
                          simp only [Tile.vec, decide_eq_true_eq] at hmj
                          exact Or.inr (Or.inl ⟨hhx1, hhd, hsdm, rfl, ⟨j.val, j.isLt⟩, hmj, rfl⟩)
                        · rintro ⟨j, ⟨⟩⟩ hmj
                          simp only [Tile.vec, decide_eq_true_eq] at hmj
                          simp only [Tile.vec, layerNormFwdBounds, hYDM.symm, hY1DM.symm, hRODM.symm, ↓reduceIte]
                          have hlt2M : M + idx.toPids 0 < 2 * M := by omega
                          exact row_col_lt_mul hlt2M hmj
                        · intro u6b hregs6b _ _ _
                          apply StmtsStruct.nil
                          refine ⟨?_, ?_, fun h => ?_, fun h => ?_, fun h => ?_, ?_,
                            by rw [HasReg, hregs6b]; solve_hasReg, by rw [HasReg, hregs6b]; solve_hasReg⟩ <;>
                            rw [hregs6b] <;>
                            simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                              hrow6a, hY6a, hcols6a]
                          · exact hRes6a h
                          · exact hRO6a h
                          · exact hY1_6a h
                      · intro _
                        refine ⟨?_, ?_, fun h => ?_, fun h => ?_, fun h => ?_, ?_,
                          by solve_hasReg, by solve_hasReg⟩ <;>
                          simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                            hrow6a, hY6a, hcols6a]
                        · exact hRes6a h
                        · exact hRO6a h
                        · exact hY1_6a h
                      · intro u6c hInv6c _ _ _
                        exact StmtsStruct.nil hInv6c
                    · intro _
                      exact ⟨hrow6a, hY6a, hRes6a, hRO6a, hY1_6a, hcols6a, hx6a, hx1_6a⟩
                    · intro u6d hInv6d _ _ _
                      rcases hInv6d with ⟨hrow6d, hY6d, hRes6d, hRO6d, hY1_6d, hcols6d, hx6d, hx1_6d⟩
                      step_opaque_noload -- x += x1
                      apply StmtsStruct.nil
                      refine ⟨?_, ?_, fun h => ?_, fun h => ?_, fun h => ?_, ?_, by solve_hasReg⟩ <;>
                        simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                          hrow6d, hY6d, hcols6d]
                      · exact hRes6d h
                      · exact hRO6d h
                      · exact hY1_6d h
                · intro _
                  exact ⟨hrow6, hY6, hRes6, hRO6, hY1_6, hcols6, hx6⟩
                · intro u7 hInv7 _ _ _
                  rcases hInv7 with ⟨hrow7, hY7, hRes7, hRO7, hY1_7, hcols7, hx7⟩
                  -- if HAS_RESIDUAL: residual = tl.load(RESIDUAL + cols, ...).to(fp32); x += residual
                  apply StmtsStruct.ifThen_constBool
                    (Inv := fun u =>
                      u.regs .int [] "row" = some (Tile.scalar (idx.toPids 0 : Int)) ∧
                      u.regs .ptr [] "Y" = some (Tile.scalar (Y, idx.toPids 0 * sy)) ∧
                      (sroB = Bool.true → u.regs .ptr [] "RESIDUAL_OUT" = some (Tile.scalar (RESIDUAL_OUT, idx.toPids 0 * sro))) ∧
                      (hw1 = Bool.true → u.regs .ptr [] "Y1" = some (Tile.scalar (Y1, idx.toPids 0 * sy1))) ∧
                      u.regs .nat [Random.i32ArangeSize BN hB] "cols" = some (Tile.vec (fun j : Fin (Random.i32ArangeSize BN hB) => j.val)) ∧
                      HasReg u .real [Random.i32ArangeSize BN hB] "x")
                  · intro hhr
                    have hResCur := hRes7 hhr
                    apply StmtsStruct.assign_opaque
                    · have : HasReg u7 .ptr [] "RESIDUAL" := ⟨_, hResCur⟩
                      have : HasReg u7 .nat [Random.i32ArangeSize BN hB] "cols" := ⟨_, hcols7⟩
                      solve_hasEval
                    · apply op_safeAt_load_ptr_maskOther (by solve_safeAt_noload)
                        (by solve_safeAt_noload) (by solve_safeAt_noload) (by simp only [Op.MemorySafe, and_self])
                      intro ptrs hptrs i hact
                      obtain ⟨masks, hmasks, hmi⟩ := hact
                      simp only [evalOp, hResCur, hcols7, Option.bind_eq_bind, Option.bind_some] at hptrs hmasks
                      cases hptrs; cases hmasks
                      rcases i with ⟨j, ⟨⟩⟩
                      simp only [Tile.cop, Tile.vec, Tile.scalar, ComparableDType.lt, Broadcast.leftIndex,
                        Broadcast.rightIndex, decide_eq_true_eq] at hmi
                      simp only [Tile.ptrAdd, Tile.vec, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex,
                        layerNormFwdBounds, hYRes.symm, hY1Res.symm, hRORes.symm, hDMRes.symm, hMRes.symm,
                        hRRes.symm, hXRes.symm, hX1Res.symm, ↓reduceIte]
                      exact row_col_lt_mul hpidLt (lt_of_lt_of_le hmi hrS)
                    intro _
                    step_opaque_noload -- residual
                    step_opaque_noload -- x += residual
                    apply StmtsStruct.nil
                    refine ⟨?_, ?_, fun h => ?_, fun h => ?_, ?_, by solve_hasReg⟩ <;>
                      simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                        hrow7, hY7, hcols7]
                    · exact hRO7 h
                    · exact hY1_7 h
                  · intro _
                    exact ⟨hrow7, hY7, hRO7, hY1_7, hcols7, hx7⟩
                  · intro u8 hInv8 _ _ _
                    rcases hInv8 with ⟨hrow8, hY8, hRO8, hY1_8, hcols8, hx8⟩
                    -- if STORE_RESIDUAL_OUT: tl.store(RESIDUAL_OUT + cols, x, mask=cols < N)
                    apply StmtsStruct.ifThen_constBool
                      (Inv := fun u =>
                        u.regs .int [] "row" = some (Tile.scalar (idx.toPids 0 : Int)) ∧
                        u.regs .ptr [] "Y" = some (Tile.scalar (Y, idx.toPids 0 * sy)) ∧
                        (hw1 = Bool.true → u.regs .ptr [] "Y1" = some (Tile.scalar (Y1, idx.toPids 0 * sy1))) ∧
                        u.regs .nat [Random.i32ArangeSize BN hB] "cols" = some (Tile.vec (fun j : Fin (Random.i32ArangeSize BN hB) => j.val)) ∧
                        HasReg u .real [Random.i32ArangeSize BN hB] "x")
                    · intro hsro
                      have hROCur := hRO8 hsro
                      apply StmtsStruct.store_ptr_mask
                        (ptrs := Tile.vec (fun j : Fin (Random.i32ArangeSize BN hB) => (RESIDUAL_OUT, idx.toPids 0 * sro + j.val)))
                        (masks := Tile.vec (fun j : Fin (Random.i32ArangeSize BN hB) => decide (j.val < N)))
                      · solve_hasEval
                      · solve_safeAt_noload
                      · simp only [evalOp, hcols8, Option.bind_eq_bind, Option.bind_some]
                        apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
                        simp only [Tile.cop, Tile.vec, Tile.scalar, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex]
                        rfl
                      · solve_safeAt_noload
                      · simp only [evalOp, hROCur, hcols8, Option.bind_eq_bind, Option.bind_some]
                        apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
                        simp only [Tile.ptrAdd, Tile.vec, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex]
                      · solve_safeAt_noload
                      · simp only [Op.MemorySafe, and_self]
                      · rintro ⟨j, ⟨⟩⟩ hmj
                        simp only [Tile.vec, decide_eq_true_eq] at hmj
                        exact Or.inr (Or.inr (Or.inl ⟨hsro, rfl, ⟨j.val, j.isLt⟩, hmj, rfl⟩))
                      · rintro ⟨j, ⟨⟩⟩ hmj
                        simp only [Tile.vec, decide_eq_true_eq] at hmj
                        simp only [Tile.vec, layerNormFwdBounds, hYRO.symm, hY1RO.symm, ↓reduceIte]
                        exact row_col_lt_mul hpidLt (lt_of_lt_of_le hmj hroS)
                      · intro u8' hregs8' _ _ _
                        apply StmtsStruct.nil
                        exact ⟨by rw [hregs8']; exact hrow8, by rw [hregs8']; exact hY8,
                          fun h => by rw [hregs8']; exact hY1_8 h,
                          by rw [hregs8']; exact hcols8, by rw [HasReg, hregs8']; exact hx8⟩
                    · intro _
                      exact ⟨hrow8, hY8, hY1_8, hcols8, hx8⟩
                    · intro u9 hInv9 _ _ _
                      rcases hInv9 with ⟨hrow9, hY9, hY1_9, hcols9, hx9⟩
                      have hcols9Has : HasReg u9 .nat [Random.i32ArangeSize BN hB] "cols" := ⟨_, hcols9⟩
                      -- if not IS_RMS_NORM: mean; store(Mean+row, mean); xbar; var else xbar; var
                      apply StmtsStruct.ifThenElse_notConstBool
                        (Inv := fun u =>
                          u.regs .int [] "row" = some (Tile.scalar (idx.toPids 0 : Int)) ∧
                          u.regs .ptr [] "Y" = some (Tile.scalar (Y, idx.toPids 0 * sy)) ∧
                          (hw1 = Bool.true → u.regs .ptr [] "Y1" = some (Tile.scalar (Y1, idx.toPids 0 * sy1))) ∧
                          u.regs .nat [Random.i32ArangeSize BN hB] "cols" = some (Tile.vec (fun j : Fin (Random.i32ArangeSize BN hB) => j.val)) ∧
                          HasReg u .real [Random.i32ArangeSize BN hB] "x" ∧
                          HasReg u .real [] "var" ∧
                          (isRms = Bool.false → HasReg u .real [] "mean"))
                      · intro hrmsFalse
                        step_opaque_noload -- mean
                        apply StmtsStruct.store_region_none (offs := Tile.scalar (idx.toPids 0))
                        · solve_hasEval
                        · solve_safeAt_noload
                        · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                            hrow9, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Int.toNat_natCast]
                        · solve_safeAt_noload
                        · intro _; exact Or.inr (Or.inr (Or.inr (Or.inl ⟨hrmsFalse, by simp only [Tile.scalar, region_cast_self]⟩)))
                        · intro _; simp only [Tile.scalar, region_cast_self, layerNormFwdBounds,
                            hYM.symm, hY1M.symm, hROM.symm, hDMM.symm, ↓reduceIte]
                          exact hpidLt
                        · intro u9' hregs9' _ _ _
                          have hrow9' : u9'.regs .int [] "row" = some (Tile.scalar (idx.toPids 0 : Int)) := by
                            rw [hregs9']; simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hrow9]
                          have hY9' : u9'.regs .ptr [] "Y" = some (Tile.scalar (Y, idx.toPids 0 * sy)) := by
                            rw [hregs9']; simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hY9]
                          have hY1_9' : hw1 = Bool.true → u9'.regs .ptr [] "Y1" = some (Tile.scalar (Y1, idx.toPids 0 * sy1)) := fun h => by
                            rw [hregs9']; simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true]; exact hY1_9 h
                          have hcols9' : u9'.regs .nat [Random.i32ArangeSize BN hB] "cols" = some (Tile.vec (fun j : Fin (Random.i32ArangeSize BN hB) => j.val)) := by
                            rw [hregs9']; simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hcols9]
                          have hcols9'Has : HasReg u9' .nat [Random.i32ArangeSize BN hB] "cols" := ⟨_, hcols9'⟩
                          have hx9' : HasReg u9' .real [Random.i32ArangeSize BN hB] "x" := by rw [HasReg, hregs9']; solve_hasReg
                          have hmean9' : HasReg u9' .real [] "mean" := by rw [HasReg, hregs9']; solve_hasReg
                          step_opaque_noload -- xbar
                          step_opaque_noload -- var
                          apply StmtsStruct.nil
                          refine ⟨?_, ?_, fun h => ?_, ?_, by solve_hasReg, by solve_hasReg, fun _ => by solve_hasReg⟩ <;>
                            simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hrow9', hY9', hcols9']
                          exact hY1_9' h
                      · intro hrmsTrue
                        step_opaque_noload -- xbar
                        step_opaque_noload -- var
                        apply StmtsStruct.nil
                        refine ⟨?_, ?_, fun h => ?_, ?_, by solve_hasReg, by solve_hasReg, fun h => by rw [hrmsTrue] at h; cases h⟩ <;>
                          simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hrow9, hY9, hcols9]
                        exact hY1_9 h
                      · intro u10 hInv10 _ _ _
                        rcases hInv10 with ⟨hrow10, hY10, hY1_10, hcols10, hx10, hvar10, hmean10⟩
                        step_opaque_noload -- rstd
                        apply StmtsStruct.store_region_none (offs := Tile.scalar (idx.toPids 0))
                        · solve_hasEval
                        · solve_safeAt_noload
                        · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                            hrow10, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Int.toNat_natCast]
                        · solve_safeAt_noload
                        · intro _; exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl (by simp only [Tile.scalar, region_cast_self])))))
                        · intro _; simp only [Tile.scalar, region_cast_self, layerNormFwdBounds,
                            hYR.symm, hY1R.symm, hROR.symm, hDMR.symm, hMR.symm, ↓reduceIte]
                          exact hpidLt
                        · intro u11 hregs11 _ _ _
                          have hY11 : u11.regs .ptr [] "Y" = some (Tile.scalar (Y, idx.toPids 0 * sy)) := by
                            rw [hregs11]; simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hY10]
                          have hY1_11 : hw1 = Bool.true → u11.regs .ptr [] "Y1" = some (Tile.scalar (Y1, idx.toPids 0 * sy1)) := fun h => by
                            rw [hregs11]; simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true]; exact hY1_10 h
                          have hcols11 : u11.regs .nat [Random.i32ArangeSize BN hB] "cols" = some (Tile.vec (fun j : Fin (Random.i32ArangeSize BN hB) => j.val)) := by
                            rw [hregs11]; simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hcols10]
                          have hx11 : HasReg u11 .real [Random.i32ArangeSize BN hB] "x" := by rw [HasReg, hregs11]; solve_hasReg
                          have hrstd11 : HasReg u11 .real [] "rstd" := by rw [HasReg, hregs11]; solve_hasReg
                          have hmean11 : isRms = Bool.false → HasReg u11 .real [] "mean" := fun h => by
                            rw [HasReg, hregs11]; have := hmean10 h; solve_hasReg
                          -- mask = cols < N
                          apply StmtsStruct.assign_exact (v := Tile.vec (fun j : Fin (Random.i32ArangeSize BN hB) => decide (j.val < N)))
                          · simp only [evalOp, hcols11, Option.bind_eq_bind, Option.bind_some]
                            apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
                            simp only [Tile.cop, Tile.vec, Tile.scalar, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex]
                            rfl
                          · solve_safeAt_noload
                          -- w = tl.load(W + cols, mask=mask).to(fp32)
                          apply StmtsStruct.assign_opaque
                          · have : HasReg u11 .nat [Random.i32ArangeSize BN hB] "cols" := ⟨_, hcols11⟩
                            solve_hasEval
                          · apply op_safeAt_load_region_mask (by solve_safeAt_noload) (by solve_safeAt_noload)
                            intro offs hoffs i hact
                            obtain ⟨masks, hmasks, hmi⟩ := hact
                            simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                              BlockState.setReg_same, hcols11] at hoffs hmasks
                            cases hoffs; cases hmasks
                            rcases i with ⟨j, ⟨⟩⟩
                            simp only [Tile.vec, decide_eq_true_eq] at hmi
                            simp only [Tile.vec, region_cast_self, layerNormFwdBounds,
                              hYW.symm, hY1W.symm, hROW.symm, hDMW.symm, hMW.symm, hRW.symm,
                              hXW.symm, hX1W.symm, hResW.symm, hRSW.symm, hSdW.symm, ↓reduceIte]
                            exact hmi
                          intro _
                          step_opaque_noload -- w
                          -- if HAS_BIAS: b = tl.load(B + cols, mask=mask).to(fp32)
                          apply StmtsStruct.ifThen_constBool
                            (Inv := fun u =>
                              u.regs .ptr [] "Y" = some (Tile.scalar (Y, idx.toPids 0 * sy)) ∧
                              (hw1 = Bool.true → u.regs .ptr [] "Y1" = some (Tile.scalar (Y1, idx.toPids 0 * sy1))) ∧
                              u.regs .nat [Random.i32ArangeSize BN hB] "cols" = some (Tile.vec (fun j : Fin (Random.i32ArangeSize BN hB) => j.val)) ∧
                              u.regs .bool [Random.i32ArangeSize BN hB] "mask" = some (Tile.vec (fun j : Fin (Random.i32ArangeSize BN hB) => decide (j.val < N))) ∧
                              HasReg u .real [Random.i32ArangeSize BN hB] "x" ∧
                              HasReg u .real [] "rstd" ∧
                              (isRms = Bool.false → HasReg u .real [] "mean") ∧
                              HasReg u .real [Random.i32ArangeSize BN hB] "w" ∧
                              (hb = Bool.true → HasReg u .real [Random.i32ArangeSize BN hB] "b"))
                          · intro _
                            apply StmtsStruct.assign_opaque
                            · have : HasReg u11 .nat [Random.i32ArangeSize BN hB] "cols" := ⟨_, hcols11⟩
                              solve_hasEval
                            · apply op_safeAt_load_region_mask (by solve_safeAt_noload) (by solve_safeAt_noload)
                              intro offs hoffs i hact
                              obtain ⟨masks, hmasks, hmi⟩ := hact
                              simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                                BlockState.setReg_same, hcols11] at hoffs hmasks
                              cases hoffs; cases hmasks
                              rcases i with ⟨j, ⟨⟩⟩
                              simp only [Tile.vec, decide_eq_true_eq] at hmi
                              simp only [Tile.vec, region_cast_self, layerNormFwdBounds,
                                hYB.symm, hY1B.symm, hROB.symm, hDMB.symm, hMB.symm, hRB.symm,
                                hXB.symm, hX1B.symm, hResB.symm, hRSB.symm, hSdB.symm, hWB.symm, ↓reduceIte]
                              exact hmi
                            intro _
                            step_opaque_noload -- b
                            apply StmtsStruct.nil
                            refine ⟨?_, fun h => ?_, ?_, ?_, by solve_hasReg, by solve_hasReg,
                              fun h => by have := hmean11 h; solve_hasReg, by solve_hasReg, fun _ => by solve_hasReg⟩ <;>
                              simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                                BlockState.setReg_same, hY11, hcols11]
                            exact hY1_11 h
                          · intro hbfalse
                            refine ⟨?_, fun h => ?_, ?_, ?_, by solve_hasReg, by solve_hasReg,
                              fun h => by have := hmean11 h; solve_hasReg, by solve_hasReg,
                              fun h => by rw [hbfalse] at h; cases h⟩ <;>
                              simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                                BlockState.setReg_same, hY11, hcols11]
                            exact hY1_11 h
                          · intro u12 hInv12 _ _ _
                            rcases hInv12 with ⟨hY12, hY1_12, hcols12, hmask12, hx12, hrstd12, hmean12, hw12, hb12⟩
                            -- x_hat
                            apply StmtsStruct.assign_opaque
                            · cases hrms : isRms
                              · apply hasEval_ite_true
                                · simp only [evalOp, hrms, Option.bind_eq_bind, Option.bind_some, Tile.uop, Tile.scalar, Bool.not_false]
                                · have := hmean12 hrms; solve_hasEval
                              · apply hasEval_ite_false
                                · simp only [evalOp, hrms, Option.bind_eq_bind, Option.bind_some, Tile.uop, Tile.scalar, Bool.not_true]
                                · solve_hasEval
                            · solve_safeAt_noload
                            intro _
                            -- y
                            apply StmtsStruct.assign_opaque
                            · cases hbias : hb
                              · apply hasEval_ite_false
                                · simp only [evalOp, hbias]
                                · solve_hasEval
                              · apply hasEval_ite_true
                                · simp only [evalOp, hbias]
                                · have := hb12 hbias; solve_hasEval
                            · solve_safeAt_noload
                            intro _
                            -- tl.store(Y + cols, y, mask=mask)
                            apply StmtsStruct.store_ptr_mask
                              (ptrs := Tile.vec (fun j : Fin (Random.i32ArangeSize BN hB) => (Y, idx.toPids 0 * sy + j.val)))
                              (masks := Tile.vec (fun j : Fin (Random.i32ArangeSize BN hB) => decide (j.val < N)))
                            · solve_hasEval
                            · solve_safeAt_noload
                            · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hmask12]
                            · solve_safeAt_noload
                            · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                                hY12, hcols12, Option.bind_eq_bind, Option.bind_some]
                              apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
                              simp only [Tile.ptrAdd, Tile.vec, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex]
                            · solve_safeAt_noload
                            · simp only [Op.MemorySafe, and_self]
                            · rintro ⟨j, ⟨⟩⟩ hmj
                              simp only [Tile.vec, decide_eq_true_eq] at hmj
                              exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, ⟨j.val, j.isLt⟩, hmj, rfl⟩)))))
                            · rintro ⟨j, ⟨⟩⟩ hmj
                              simp only [Tile.vec, decide_eq_true_eq] at hmj
                              simp only [Tile.vec, layerNormFwdBounds, ↓reduceIte]
                              exact row_col_lt_mul hpidLt (lt_of_lt_of_le hmj hyS)
                            · intro u13 hregs13 _ _ _
                              have hY1_13 : hw1 = Bool.true → u13.regs .ptr [] "Y1" = some (Tile.scalar (Y1, idx.toPids 0 * sy1)) := fun h => by
                                rw [hregs13]; simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true]; exact hY1_12 h
                              have hcols13 : u13.regs .nat [Random.i32ArangeSize BN hB] "cols" = some (Tile.vec (fun j : Fin (Random.i32ArangeSize BN hB) => j.val)) := by
                                rw [hregs13]; simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hcols12]
                              have hmask13 : u13.regs .bool [Random.i32ArangeSize BN hB] "mask" = some (Tile.vec (fun j : Fin (Random.i32ArangeSize BN hB) => decide (j.val < N))) := by
                                rw [hregs13]; simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hmask12]
                              have hxhat13 : HasReg u13 .real [Random.i32ArangeSize BN hB] "x_hat" := by
                                rw [HasReg, hregs13]; solve_hasReg
                              -- if HAS_W1: w1; if HAS_B1: b1; y1; store(Y1 + cols, y1, mask=mask)
                              apply StmtsStruct.ifThen_constBool (Inv := fun _ => True)
                              · intro hhw1
                                have hY1Cur := hY1_13 hhw1
                                apply StmtsStruct.assign_opaque
                                · have : HasReg u13 .nat [Random.i32ArangeSize BN hB] "cols" := ⟨_, hcols13⟩
                                  have : HasReg u13 .bool [Random.i32ArangeSize BN hB] "mask" := ⟨_, hmask13⟩
                                  solve_hasEval
                                · apply op_safeAt_load_region_mask (by solve_safeAt_noload) (by solve_safeAt_noload)
                                  intro offs hoffs i hact
                                  obtain ⟨masks, hmasks, hmi⟩ := hact
                                  simp only [evalOp, hcols13, hmask13] at hoffs hmasks
                                  cases hoffs; cases hmasks
                                  rcases i with ⟨j, ⟨⟩⟩
                                  simp only [Tile.vec, decide_eq_true_eq] at hmi
                                  simp only [Tile.vec, region_cast_self, layerNormFwdBounds,
                                    hYW1.symm, hY1W1.symm, hROW1.symm, hDMW1.symm, hMW1.symm, hRW1.symm,
                                    hXW1.symm, hX1W1.symm, hResW1.symm, hRSW1.symm, hSdW1.symm,
                                    hWW1.symm, hBW1.symm, ↓reduceIte]
                                  exact hmi
                                intro _
                                step_opaque_noload -- w1
                                apply StmtsStruct.ifThen_constBool
                                  (Inv := fun u =>
                                    u.regs .ptr [] "Y1" = some (Tile.scalar (Y1, idx.toPids 0 * sy1)) ∧
                                    u.regs .nat [Random.i32ArangeSize BN hB] "cols" = some (Tile.vec (fun j : Fin (Random.i32ArangeSize BN hB) => j.val)) ∧
                                    u.regs .bool [Random.i32ArangeSize BN hB] "mask" = some (Tile.vec (fun j : Fin (Random.i32ArangeSize BN hB) => decide (j.val < N))) ∧
                                    HasReg u .real [Random.i32ArangeSize BN hB] "x_hat" ∧
                                    HasReg u .real [Random.i32ArangeSize BN hB] "w1" ∧
                                    (hb1 = Bool.true → HasReg u .real [Random.i32ArangeSize BN hB] "b1"))
                                · intro _
                                  apply StmtsStruct.assign_opaque
                                  · have : HasReg u13 .nat [Random.i32ArangeSize BN hB] "cols" := ⟨_, hcols13⟩
                                    have : HasReg u13 .bool [Random.i32ArangeSize BN hB] "mask" := ⟨_, hmask13⟩
                                    solve_hasEval
                                  · apply op_safeAt_load_region_mask (by solve_safeAt_noload) (by solve_safeAt_noload)
                                    intro offs hoffs i hact
                                    obtain ⟨masks, hmasks, hmi⟩ := hact
                                    simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                                      hcols13, hmask13] at hoffs hmasks
                                    cases hoffs; cases hmasks
                                    rcases i with ⟨j, ⟨⟩⟩
                                    simp only [Tile.vec, decide_eq_true_eq] at hmi
                                    simp only [Tile.vec, region_cast_self, layerNormFwdBounds,
                                      hYB1.symm, hY1B1.symm, hROB1.symm, hDMB1.symm, hMB1.symm, hRB1.symm,
                                      hXB1.symm, hX1B1.symm, hResB1.symm, hRSB1.symm, hSdB1.symm,
                                      hWB1.symm, hBB1.symm, hW1B1.symm, ↓reduceIte]
                                    exact hmi
                                  intro _
                                  step_opaque_noload -- b1
                                  apply StmtsStruct.nil
                                  refine ⟨?_, ?_, ?_, by solve_hasReg, by solve_hasReg, fun _ => by solve_hasReg⟩ <;>
                                    simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                                      hY1Cur, hcols13, hmask13]
                                · intro hb1false
                                  refine ⟨?_, ?_, ?_, by solve_hasReg, by solve_hasReg,
                                    fun h => by rw [hb1false] at h; cases h⟩ <;>
                                    simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                                      hY1Cur, hcols13, hmask13]
                                · intro u14 hInv14 _ _ _
                                  rcases hInv14 with ⟨hY1_14, hcols14, hmask14, hxhat14, hw1_14, hb1_14⟩
                                  -- y1
                                  apply StmtsStruct.assign_opaque
                                  · cases hbias1 : hb1
                                    · apply hasEval_ite_false
                                      · simp only [evalOp, hbias1]
                                      · solve_hasEval
                                    · apply hasEval_ite_true
                                      · simp only [evalOp, hbias1]
                                      · have := hb1_14 hbias1; solve_hasEval
                                  · solve_safeAt_noload
                                  intro _
                                  -- tl.store(Y1 + cols, y1, mask=mask)
                                  apply StmtsStruct.store_ptr_mask
                                    (ptrs := Tile.vec (fun j : Fin (Random.i32ArangeSize BN hB) => (Y1, idx.toPids 0 * sy1 + j.val)))
                                    (masks := Tile.vec (fun j : Fin (Random.i32ArangeSize BN hB) => decide (j.val < N)))
                                  · solve_hasEval
                                  · solve_safeAt_noload
                                  · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hmask14]
                                  · solve_safeAt_noload
                                  · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                                      hY1_14, hcols14, Option.bind_eq_bind, Option.bind_some]
                                    apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
                                    simp only [Tile.ptrAdd, Tile.vec, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex]
                                  · solve_safeAt_noload
                                  · simp only [Op.MemorySafe, and_self]
                                  · rintro ⟨j, ⟨⟩⟩ hmj
                                    simp only [Tile.vec, decide_eq_true_eq] at hmj
                                    exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨hhw1, rfl, ⟨j.val, j.isLt⟩, hmj, rfl⟩)))))
                                  · rintro ⟨j, ⟨⟩⟩ hmj
                                    simp only [Tile.vec, decide_eq_true_eq] at hmj
                                    simp only [Tile.vec, layerNormFwdBounds, hYY1.symm, ↓reduceIte]
                                    exact row_col_lt_mul hpidLt (lt_of_lt_of_le hmj hy1S)
                                  · intro _ _ _ _ _
                                    exact StmtsStruct.nil trivial
                              · intro _; trivial
                              · intro _ _ _ _ _
                                exact StmtsStruct.nil trivial
  · intro i j hne ⟨reg, o⟩ h1 h2
    have hpidNe : i.toPids 0 ≠ j.toPids 0 := gridIndex1D_ne_pid0 hne
    have hiLt : i.toPids 0 < M := gridIndex1D_pid0_lt i
    have hjLt : j.toPids 0 < M := gridIndex1D_pid0_lt j
    rcases h1 with ⟨_, _, h1dm, c1, hc1, ho1⟩ | ⟨_, _, _, h1dm, c1, hc1, ho1⟩ |
      ⟨_, h1ro, c1, hc1, ho1⟩ | ⟨_, h1m⟩ | h1r | ⟨h1y, c1, hc1, ho1⟩ | ⟨_, h1y1, c1, hc1, ho1⟩ <;>
    rcases h2 with ⟨_, _, h2dm, c2, hc2, ho2⟩ | ⟨_, _, _, h2dm, c2, hc2, ho2⟩ |
      ⟨_, h2ro, c2, hc2, ho2⟩ | ⟨_, h2m⟩ | h2r | ⟨h2y, c2, hc2, ho2⟩ | ⟨_, h2y1, c2, hc2, ho2⟩
    · exact hpidNe (row_col_injective hc1 hc2 (ho1.symm.trans ho2))
    · have hlt := row_col_lt_mul hiLt hc1
      have hge : M * N ≤ (M + j.toPids 0) * N + c2.val :=
        le_trans (Nat.mul_le_mul_right N (Nat.le_add_right M _)) (Nat.le_add_right _ _)
      omega
    · exact hRODM (h2ro.symm.trans h1dm)
    · exact hDMM (h1dm.symm.trans (congrArg Prod.fst h2m))
    · exact hDMR (h1dm.symm.trans (congrArg Prod.fst h2r))
    · exact hYDM (h2y.symm.trans h1dm)
    · exact hY1DM (h2y1.symm.trans h1dm)
    · have hlt := row_col_lt_mul hjLt hc2
      have hge : M * N ≤ (M + i.toPids 0) * N + c1.val :=
        le_trans (Nat.mul_le_mul_right N (Nat.le_add_right M _)) (Nat.le_add_right _ _)
      omega
    · have hEq := row_col_injective hc1 hc2 (ho1.symm.trans ho2)
      omega
    · exact hRODM (h2ro.symm.trans h1dm)
    · exact hDMM (h1dm.symm.trans (congrArg Prod.fst h2m))
    · exact hDMR (h1dm.symm.trans (congrArg Prod.fst h2r))
    · exact hYDM (h2y.symm.trans h1dm)
    · exact hY1DM (h2y1.symm.trans h1dm)
    · exact hRODM.symm (h2dm.symm.trans h1ro)
    · exact hRODM.symm (h2dm.symm.trans h1ro)
    · exact hpidNe (row_col_injective (lt_of_lt_of_le hc1 hroS) (lt_of_lt_of_le hc2 hroS) (ho1.symm.trans ho2))
    · exact hROM (h1ro.symm.trans (congrArg Prod.fst h2m))
    · exact hROR (h1ro.symm.trans (congrArg Prod.fst h2r))
    · exact hYRO (h2y.symm.trans h1ro)
    · exact hY1RO (h2y1.symm.trans h1ro)
    · exact hDMM.symm ((congrArg Prod.fst h1m).symm.trans h2dm)
    · exact hDMM.symm ((congrArg Prod.fst h1m).symm.trans h2dm)
    · exact hROM.symm ((congrArg Prod.fst h1m).symm.trans h2ro)
    · exact hpidNe (congrArg Prod.snd (h1m.symm.trans h2m))
    · exact hMR (congrArg Prod.fst (h1m.symm.trans h2r))
    · exact hYM (h2y.symm.trans (congrArg Prod.fst h1m))
    · exact hY1M (h2y1.symm.trans (congrArg Prod.fst h1m))
    · exact hDMR.symm ((congrArg Prod.fst h1r).symm.trans h2dm)
    · exact hDMR.symm ((congrArg Prod.fst h1r).symm.trans h2dm)
    · exact hROR.symm ((congrArg Prod.fst h1r).symm.trans h2ro)
    · exact hMR.symm (congrArg Prod.fst (h1r.symm.trans h2m))
    · exact hpidNe (congrArg Prod.snd (h1r.symm.trans h2r))
    · exact hYR (h2y.symm.trans (congrArg Prod.fst h1r))
    · exact hY1R (h2y1.symm.trans (congrArg Prod.fst h1r))
    · exact hYDM (h1y.symm.trans h2dm)
    · exact hYDM (h1y.symm.trans h2dm)
    · exact hYRO (h1y.symm.trans h2ro)
    · exact hYM (h1y.symm.trans (congrArg Prod.fst h2m))
    · exact hYR (h1y.symm.trans (congrArg Prod.fst h2r))
    · exact hpidNe (row_col_injective (lt_of_lt_of_le hc1 hyS) (lt_of_lt_of_le hc2 hyS) (ho1.symm.trans ho2))
    · exact hYY1 (h1y.symm.trans h2y1)
    · exact hY1DM (h1y1.symm.trans h2dm)
    · exact hY1DM (h1y1.symm.trans h2dm)
    · exact hY1RO (h1y1.symm.trans h2ro)
    · exact hY1M (h1y1.symm.trans (congrArg Prod.fst h2m))
    · exact hY1R (h1y1.symm.trans (congrArg Prod.fst h2r))
    · exact hYY1.symm (h1y1.symm.trans h2y)
    · exact hpidNe (row_col_injective (lt_of_lt_of_le hc1 hy1S) (lt_of_lt_of_le hc2 hy1S) (ho1.symm.trans ho2))

#axiomsClean layerNormFwd_alg_ok
/--
info: Trust assumptions used by layerNormFwd_alg_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions layerNormFwd_alg_ok

#axiomsClean layerNormFwd_structural
/--
info: Trust assumptions used by layerNormFwd_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions layerNormFwd_structural

/-! ## Section 7: `layer_norm_triton` (Row 7 of Batch 2) -/

/-- Active write footprint for `layer_norm_triton` forward program `idx` on grid `⟨[M]⟩`. -/
def layerNormTritonFwdWrites (Y Mean Rstd : RegionName) (stride N : Nat) {M : Nat}
    (idx : GridIndex ⟨[M]⟩) : WriteFootprint :=
  fun a =>
    a = (Mean, idx.toPids 0) ∨
    a = (Rstd, idx.toPids 0) ∨
    (a.1 = Y ∧ ∃ c : Nat, c < N ∧ a.2 = idx.toPids 0 * stride + c)

/-- Read/write region bounds for `layer_norm_triton` forward on grid `⟨[M]⟩`. -/
def layerNormTritonFwdBounds (X Y W B Mean Rstd : RegionName) (M stride N : Nat) : RegionBounds :=
  fun reg =>
    if reg = Y then M * stride
    else if reg = Mean then M
    else if reg = Rstd then M
    else if reg = X then M * stride
    else if reg = W then N
    else if reg = B then N
    else 0

/-- Exact algorithm-layer projection for `layer_norm_triton` (`forwardKernel`). -/
theorem layerNormTriton_forward_alg_ok (X Y W B Mean Rstd : RegionName)
    (stride N BLOCK_SIZE : Nat) (eps : ℝ) :
    (VeriTile.Bench.Repairs.LayerNormTriton.forwardKernel X Y W B Mean Rstd stride N BLOCK_SIZE eps).toAlgorithm? =
      Except.ok (VeriTile.Bench.Repairs.LayerNormTriton.forwardKernel X Y W B Mean Rstd stride N BLOCK_SIZE eps).toAlgKernel :=
  rfl

/-- Whole-grid structural opaque-FP contract for `layer_norm_triton` (`forwardKernel`, 3 `forRangeInt` loops). -/
theorem layerNormTriton_forward_structural (X Y W B Mean Rstd : RegionName)
    (hnodup : [Y, Mean, Rstd, X, W, B].Nodup)
    {M stride N BLOCK_SIZE : Nat} (eps : ℝ)
    (hB : 0 < BLOCK_SIZE) (hNS : N ≤ stride) (s : BlockState) :
    GridStructural
      (VeriTile.Bench.Repairs.LayerNormTriton.forwardKernel X Y W B Mean Rstd stride N BLOCK_SIZE eps)
      ⟨[M]⟩ s
      (layerNormTritonFwdWrites Y Mean Rstd stride N)
      (layerNormTritonFwdBounds X Y W B Mean Rstd M stride N) := by
  simp only [List.nodup_cons, List.mem_cons, List.not_mem_nil, or_false, not_or,
    ← ne_eq, List.nodup_nil, not_false_eq_true, and_true] at hnodup
  rcases hnodup with ⟨⟨hYM, hYR, hYX, hYW, hYB⟩, ⟨hMR, hMX, hMW, hMB⟩,
    ⟨hRX, hRW, hRB⟩, ⟨hXW, hXB⟩, hWB⟩
  apply mkGridStructural _ _ _ (layerNormTriton_forward_alg_ok ..)
  · intro idx
    have hpidLt : idx.toPids 0 < M := gridIndex1D_pid0_lt idx
    dsimp only [VeriTile.Bench.Repairs.LayerNormTriton.forwardKernel,
      ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
      ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
      ComputeOp.toAlgorithm?, Except.bind, Kernel.body]
    -- row, stride, N
    apply StmtsStruct.assign_exact (v := Tile.scalar (idx.toPids 0 : Int))
    · simp only [evalOp, BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids,
        Option.bind_eq_bind, Option.bind_some, Tile.scalar, Int.ofNat_eq_natCast]
    · solve_safeAt_noload
    step_opaque_noload -- stride
    step_opaque_noload -- N
    -- Y += row * stride
    apply StmtsStruct.assign_exact (v := Tile.scalar (Y, idx.toPids 0 * stride))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
        BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some,
        Tile.ptrAdd, Tile.bop, Tile.scalar, NumericDType.mul, NumericDType.int,
        Broadcast.leftIndex, Broadcast.rightIndex, region_cast_self, Nat.zero_add,
        Int.ofNat_eq_natCast, ← Int.natCast_mul, Int.toNat_natCast]
    · solve_safeAt_noload
    -- X += row * stride
    apply StmtsStruct.assign_exact (v := Tile.scalar (X, idx.toPids 0 * stride))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
        BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some,
        Tile.ptrAdd, Tile.bop, Tile.scalar, NumericDType.mul, NumericDType.int,
        Broadcast.leftIndex, Broadcast.rightIndex, region_cast_self, Nat.zero_add,
        Int.ofNat_eq_natCast, ← Int.natCast_mul, Int.toNat_natCast]
    · solve_safeAt_noload
    step_opaque_noload -- _mean
    -- Loop 1: for off in range(0, N, BLOCK_SIZE)
    apply StmtsStruct.forRangeInt_cons (sv := Tile.scalar (0 : Int)) (ev := Tile.scalar (N : Int))
      (stv := Tile.scalar BLOCK_SIZE)
      (P := fun cur u =>
        (0 : Int) ≤ cur ∧
        u.regs .int [] "row" = some (Tile.scalar (idx.toPids 0 : Int)) ∧
        u.regs .ptr [] "Y" = some (Tile.scalar (Y, idx.toPids 0 * stride)) ∧
        u.regs .ptr [] "X" = some (Tile.scalar (X, idx.toPids 0 * stride)) ∧
        HasReg u .real [BLOCK_SIZE] "_mean")
    · simp only [evalOp, Int.ofNat_eq_natCast, Nat.cast_zero]
    · solve_safeAt_noload
    · simp only [evalOp, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Int.ofNat_eq_natCast]
    · solve_safeAt_noload
    · simp only [evalOp]
    · solve_safeAt_noload
    · exact Nat.ne_of_gt hB
    · refine ⟨le_refl 0, ?_, ?_, ?_, by solve_hasReg⟩ <;>
        simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same]
    · intro cur u _ ⟨hcurNN, hrow, hY, hX, hmeanAcc⟩
      -- cols = off + tl.arange(0, BLOCK_SIZE).to(int64)
      apply StmtsStruct.assign_exact (v := Tile.vec (fun j : Fin BLOCK_SIZE => cur + (j.val : Int)))
      · simp only [evalOp, BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some]
        apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
        simp only [Tile.bop, Tile.vec, Tile.scalar, NumericDType.add, NumericDType.int,
          Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast]
      · solve_safeAt_noload
      -- __veritile_load_0 = tl.load(X + cols, mask=cols < N, other=0.)
      apply StmtsStruct.assign_opaque
      · have : HasReg u .ptr [] "X" := ⟨_, hX⟩
        solve_hasEval
      · apply op_safeAt_load_ptr_maskOther (by solve_safeAt_noload)
          (by solve_safeAt_noload) (by solve_safeAt_noload) (by simp only [Op.MemorySafe, and_self])
        intro ptrs hptrs i hact
        obtain ⟨masks, hmasks, hmi⟩ := hact
        simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
          BlockState.setReg_same, hX, Option.bind_eq_bind, Option.bind_some] at hptrs hmasks
        cases hptrs; cases hmasks
        rcases i with ⟨j, ⟨⟩⟩
        simp only [Tile.cop, Tile.vec, Tile.scalar, ComparableDType.lt, ComparableDType.int,
          Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast, decide_eq_true_eq] at hmi
        have hmi' : cur + (j.val : Int) < (N : Int) := hmi
        simp only [Tile.ptrAdd, Tile.vec, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex,
          layerNormTritonFwdBounds, hYX.symm, hMX.symm, hRX.symm, ↓reduceIte]
        have hcolLt : (cur + (j.val : Int)).toNat < N := by omega
        exact row_col_lt_mul hpidLt (lt_of_lt_of_le hcolLt hNS)
      intro _
      step_opaque_noload -- a
      step_opaque_noload -- _mean += a
      apply StmtsStruct.nil
      refine ⟨by simp only [Tile.scalar]; omega, ?_, ?_, ?_, by solve_hasReg⟩ <;>
        simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hrow, hY, hX]
    · intro _ u1 _ ⟨_, hrow1, hY1, hX1, hmeanAcc1⟩ _ _ _
      step_opaque_noload -- mean
      step_opaque_noload -- _var
      -- Loop 2: for off in range(0, N, BLOCK_SIZE)
      apply StmtsStruct.forRangeInt_cons (sv := Tile.scalar (0 : Int)) (ev := Tile.scalar (N : Int))
        (stv := Tile.scalar BLOCK_SIZE)
        (P := fun cur u =>
          (0 : Int) ≤ cur ∧
          u.regs .int [] "row" = some (Tile.scalar (idx.toPids 0 : Int)) ∧
          u.regs .ptr [] "Y" = some (Tile.scalar (Y, idx.toPids 0 * stride)) ∧
          u.regs .ptr [] "X" = some (Tile.scalar (X, idx.toPids 0 * stride)) ∧
          HasReg u .real [] "mean" ∧
          HasReg u .real [BLOCK_SIZE] "_var")
      · simp only [evalOp, Int.ofNat_eq_natCast, Nat.cast_zero]
      · solve_safeAt_noload
      · simp only [evalOp, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Int.ofNat_eq_natCast]
      · solve_safeAt_noload
      · simp only [evalOp]
      · solve_safeAt_noload
      · exact Nat.ne_of_gt hB
      · refine ⟨le_refl 0, ?_, ?_, ?_, by solve_hasReg, by solve_hasReg⟩ <;>
          simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hrow1, hY1, hX1]
      · intro cur u _ ⟨hcurNN, hrow, hY, hX, hmean, hvarAcc⟩
        apply StmtsStruct.assign_exact (v := Tile.vec (fun j : Fin BLOCK_SIZE => cur + (j.val : Int)))
        · simp only [evalOp, BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some]
          apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
          simp only [Tile.bop, Tile.vec, Tile.scalar, NumericDType.add, NumericDType.int,
            Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast]
        · solve_safeAt_noload
        apply StmtsStruct.assign_opaque
        · have : HasReg u .ptr [] "X" := ⟨_, hX⟩
          solve_hasEval
        · apply op_safeAt_load_ptr_maskOther (by solve_safeAt_noload)
            (by solve_safeAt_noload) (by solve_safeAt_noload) (by simp only [Op.MemorySafe, and_self])
          intro ptrs hptrs i hact
          obtain ⟨masks, hmasks, hmi⟩ := hact
          simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
            BlockState.setReg_same, hX, Option.bind_eq_bind, Option.bind_some] at hptrs hmasks
          cases hptrs; cases hmasks
          rcases i with ⟨j, ⟨⟩⟩
          simp only [Tile.cop, Tile.vec, Tile.scalar, ComparableDType.lt, Broadcast.leftIndex,
            Broadcast.rightIndex, Int.ofNat_eq_natCast, decide_eq_true_eq] at hmi
          have hmi' : cur + (j.val : Int) < (N : Int) := hmi
          simp only [Tile.ptrAdd, Tile.vec, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex,
            layerNormTritonFwdBounds, hYX.symm, hMX.symm, hRX.symm, ↓reduceIte]
          have hcolLt : (cur + (j.val : Int)).toNat < N := by omega
          exact row_col_lt_mul hpidLt (lt_of_lt_of_le hcolLt hNS)
        intro _
        step_opaque_noload -- x cast
        step_opaque_noload -- x where
        step_opaque_noload -- _var += x * x
        apply StmtsStruct.nil
        refine ⟨by simp only [Tile.scalar]; omega, ?_, ?_, ?_, by solve_hasReg, by solve_hasReg⟩ <;>
          simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hrow, hY, hX]
      · intro _ u2 _ ⟨_, hrow2, hY2, hX2, hmean2, hvarAcc2⟩ _ _ _
        step_opaque_noload -- var
        step_opaque_noload -- rstd
        -- tl.store(Mean + row, mean)
        apply StmtsStruct.store_region_none (offs := Tile.scalar (idx.toPids 0))
        · solve_hasEval
        · solve_safeAt_noload
        · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
            hrow2, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Int.toNat_natCast]
        · solve_safeAt_noload
        · intro _; exact Or.inl (by simp only [Tile.scalar, region_cast_self])
        · intro _; simp only [Tile.scalar, region_cast_self, layerNormTritonFwdBounds, hYM.symm, ↓reduceIte]
          exact hpidLt
        · intro u3 hregs3 _ _ _
          have hrow3 : u3.regs .int [] "row" = some (Tile.scalar (idx.toPids 0 : Int)) := by
            rw [hregs3]; simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hrow2]
          have hY3 : u3.regs .ptr [] "Y" = some (Tile.scalar (Y, idx.toPids 0 * stride)) := by
            rw [hregs3]; simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hY2]
          have hX3 : u3.regs .ptr [] "X" = some (Tile.scalar (X, idx.toPids 0 * stride)) := by
            rw [hregs3]; simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hX2]
          have hmean3 : HasReg u3 .real [] "mean" := by rw [HasReg, hregs3]; solve_hasReg
          have hrstd3 : HasReg u3 .real [] "rstd" := by rw [HasReg, hregs3]; solve_hasReg
          -- tl.store(Rstd + row, rstd)
          apply StmtsStruct.store_region_none (offs := Tile.scalar (idx.toPids 0))
          · solve_hasEval
          · solve_safeAt_noload
          · simp only [evalOp, hrow3, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Int.toNat_natCast]
          · solve_safeAt_noload
          · intro _; exact Or.inr (Or.inl (by simp only [Tile.scalar, region_cast_self]))
          · intro _; simp only [Tile.scalar, region_cast_self, layerNormTritonFwdBounds,
              hYR.symm, hMR.symm, ↓reduceIte]
            exact hpidLt
          · intro u4 hregs4 _ _ _
            have hY4 : u4.regs .ptr [] "Y" = some (Tile.scalar (Y, idx.toPids 0 * stride)) := by
              rw [hregs4]; exact hY3
            have hX4 : u4.regs .ptr [] "X" = some (Tile.scalar (X, idx.toPids 0 * stride)) := by
              rw [hregs4]; exact hX3
            have hmean4 : HasReg u4 .real [] "mean" := by rw [HasReg, hregs4]; exact hmean3
            have hrstd4 : HasReg u4 .real [] "rstd" := by rw [HasReg, hregs4]; exact hrstd3
            -- Loop 3: for off in range(0, N, BLOCK_SIZE)
            apply StmtsStruct.forRangeInt_cons (sv := Tile.scalar (0 : Int)) (ev := Tile.scalar (N : Int))
              (stv := Tile.scalar BLOCK_SIZE)
              (P := fun cur u =>
                (0 : Int) ≤ cur ∧
                u.regs .ptr [] "Y" = some (Tile.scalar (Y, idx.toPids 0 * stride)) ∧
                u.regs .ptr [] "X" = some (Tile.scalar (X, idx.toPids 0 * stride)) ∧
                HasReg u .real [] "mean" ∧
                HasReg u .real [] "rstd")
            · simp only [evalOp, Int.ofNat_eq_natCast, Nat.cast_zero]
            · solve_safeAt_noload
            · simp only [evalOp, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Int.ofNat_eq_natCast]
            · solve_safeAt_noload
            · simp only [evalOp]
            · solve_safeAt_noload
            · exact Nat.ne_of_gt hB
            · exact ⟨le_refl 0, hY4, hX4, hmean4, hrstd4⟩
            · intro cur u _ ⟨hcurNN, hY, hX, hmean, hrstd⟩
              -- cols
              apply StmtsStruct.assign_exact (v := Tile.vec (fun j : Fin BLOCK_SIZE => cur + (j.val : Int)))
              · simp only [evalOp, BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some]
                apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
                simp only [Tile.bop, Tile.vec, Tile.scalar, NumericDType.add, NumericDType.int,
                  Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast]
              · solve_safeAt_noload
              -- mask
              apply StmtsStruct.assign_exact (v := Tile.vec (fun j : Fin BLOCK_SIZE => decide (cur + (j.val : Int) < (N : Int))))
              · simp only [evalOp, BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some]
                apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
                simp only [Tile.cop, Tile.vec, Tile.scalar, ComparableDType.lt, Broadcast.leftIndex,
                  Broadcast.rightIndex, Int.ofNat_eq_natCast]
                rfl
              · solve_safeAt_noload
              -- w = tl.load(W + cols, mask=mask)
              apply StmtsStruct.assign_opaque
              · solve_hasEval
              · apply op_safeAt_load_region_mask (by solve_safeAt_noload) (by solve_safeAt_noload)
                intro offs hoffs i hact
                obtain ⟨masks, hmasks, hmi⟩ := hact
                simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                  BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some] at hoffs hmasks
                cases hoffs; cases hmasks
                rcases i with ⟨j, ⟨⟩⟩
                simp only [Tile.vec, decide_eq_true_eq] at hmi
                simp only [Tile.vec, region_cast_self, layerNormTritonFwdBounds,
                  hYW.symm, hMW.symm, hRW.symm, hXW.symm, ↓reduceIte]
                exact (by omega : (cur + (j.val : Int)).toNat < N)
              intro _
              -- b = tl.load(B + cols, mask=mask)
              apply StmtsStruct.assign_opaque
              · solve_hasEval
              · apply op_safeAt_load_region_mask (by solve_safeAt_noload) (by solve_safeAt_noload)
                intro offs hoffs i hact
                obtain ⟨masks, hmasks, hmi⟩ := hact
                simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                  BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some] at hoffs hmasks
                cases hoffs; cases hmasks
                rcases i with ⟨j, ⟨⟩⟩
                simp only [Tile.vec, decide_eq_true_eq] at hmi
                simp only [Tile.vec, region_cast_self, layerNormTritonFwdBounds,
                  hYB.symm, hMB.symm, hRB.symm, hXB.symm, hWB.symm, ↓reduceIte]
                exact (by omega : (cur + (j.val : Int)).toNat < N)
              intro _
              -- __veritile_load_2 = tl.load(X + cols, mask=mask, other=0.)
              apply StmtsStruct.assign_opaque
              · have : HasReg u .ptr [] "X" := ⟨_, hX⟩
                solve_hasEval
              · apply op_safeAt_load_ptr_maskOther (by solve_safeAt_noload)
                  (by solve_safeAt_noload) (by solve_safeAt_noload) (by simp only [Op.MemorySafe, and_self])
                intro ptrs hptrs i hact
                obtain ⟨masks, hmasks, hmi⟩ := hact
                simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                  BlockState.setReg_same, hX, Option.bind_eq_bind, Option.bind_some] at hptrs hmasks
                cases hptrs; cases hmasks
                rcases i with ⟨j, ⟨⟩⟩
                simp only [Tile.vec, decide_eq_true_eq] at hmi
                simp only [Tile.ptrAdd, Tile.vec, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex,
                  layerNormTritonFwdBounds, hYX.symm, hMX.symm, hRX.symm, ↓reduceIte]
                have hcolLt : (cur + (j.val : Int)).toNat < N := by omega
                exact row_col_lt_mul hpidLt (lt_of_lt_of_le hcolLt hNS)
              intro _
              step_opaque_noload -- x
              step_opaque_noload -- x_hat
              step_opaque_noload -- y
              -- tl.store(Y + cols, y, mask=mask)
              apply StmtsStruct.store_ptr_mask
                (ptrs := Tile.vec (fun j : Fin BLOCK_SIZE => (Y, idx.toPids 0 * stride + (cur + (j.val : Int)).toNat)))
                (masks := Tile.vec (fun j : Fin BLOCK_SIZE => decide (cur + (j.val : Int) < (N : Int))))
              · solve_hasEval
              · solve_safeAt_noload
              · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                  BlockState.setReg_same]
              · solve_safeAt_noload
              · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                  BlockState.setReg_same, hY, Option.bind_eq_bind, Option.bind_some]
                apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
                simp only [Tile.ptrAdd, Tile.vec, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex]
              · solve_safeAt_noload
              · simp only [Op.MemorySafe, and_self]
              · rintro ⟨j, ⟨⟩⟩ hmj
                simp only [Tile.vec, decide_eq_true_eq] at hmj
                exact Or.inr (Or.inr ⟨rfl, (cur + (j.val : Int)).toNat, by omega, rfl⟩)
              · rintro ⟨j, ⟨⟩⟩ hmj
                simp only [Tile.vec, decide_eq_true_eq] at hmj
                simp only [Tile.vec, layerNormTritonFwdBounds, ↓reduceIte]
                have hcolLt : (cur + (j.val : Int)).toNat < N := by omega
                exact row_col_lt_mul hpidLt (lt_of_lt_of_le hcolLt hNS)
              · intro u5 hregs5 _ _ _
                apply StmtsStruct.nil
                refine ⟨by simp only [Tile.scalar]; omega, ?_, ?_, by rw [HasReg, hregs5]; solve_hasReg,
                  by rw [HasReg, hregs5]; solve_hasReg⟩ <;>
                  rw [hregs5] <;>
                  simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hY, hX]
            · intro _ _ _ _ _ _ _
              exact StmtsStruct.nil trivial
  · intro i j hne ⟨reg, o⟩ h1 h2
    have hpidNe : i.toPids 0 ≠ j.toPids 0 := gridIndex1D_ne_pid0 hne
    rcases h1 with h1m | h1r | ⟨h1y, c1, hc1, ho1⟩ <;>
    rcases h2 with h2m | h2r | ⟨h2y, c2, hc2, ho2⟩
    · exact hpidNe (congrArg Prod.snd (h1m.symm.trans h2m))
    · exact hMR (congrArg Prod.fst (h1m.symm.trans h2r))
    · exact hYM (h2y.symm.trans (congrArg Prod.fst h1m))
    · exact hMR.symm (congrArg Prod.fst (h1r.symm.trans h2m))
    · exact hpidNe (congrArg Prod.snd (h1r.symm.trans h2r))
    · exact hYR (h2y.symm.trans (congrArg Prod.fst h1r))
    · exact hYM (h1y.symm.trans (congrArg Prod.fst h2m))
    · exact hYR (h1y.symm.trans (congrArg Prod.fst h2r))
    · exact hpidNe (row_col_injective (lt_of_lt_of_le hc1 hNS) (lt_of_lt_of_le hc2 hNS) (ho1.symm.trans ho2))

#axiomsClean layerNormTriton_forward_alg_ok
/--
info: Trust assumptions used by layerNormTriton_forward_alg_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions layerNormTriton_forward_alg_ok

#axiomsClean layerNormTriton_forward_structural
/--
info: Trust assumptions used by layerNormTriton_forward_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions layerNormTriton_forward_structural

/-! ## Section 8: `layernorm_fwd_triton` (Row 9 of Batch 2, 2D grid) -/

/-- Active write footprint for `layernorm_fwd_triton` program `idx` on 2D grid `⟨[SeqLen, Heads]⟩`. -/
def layernormFwdTritonWrites (p : VeriTile.Bench.Repairs.LayernormFwdTriton.Source.Parameters)
    {SeqLen Heads : Nat} (idx : GridIndex ⟨[SeqLen, Heads]⟩) : WriteFootprint :=
  fun a =>
    a.1 = p.y ∧ ∃ c : Nat, c < p.columns ∧
      a.2 = idx.toPids 0 * p.ySeqStride + idx.toPids 1 * p.yHeadStride + c * p.yDimStride

/-- Read/write region bounds for `layernorm_fwd_triton` on 2D grid `⟨[SeqLen, Heads]⟩`. -/
def layernormFwdTritonBounds (p : VeriTile.Bench.Repairs.LayernormFwdTriton.Source.Parameters)
    (SeqLen Heads : Nat) : RegionBounds :=
  fun reg =>
    if reg = p.y then SeqLen * p.ySeqStride
    else if reg = p.x then SeqLen * p.xSeqStride
    else if reg = p.weight then Heads * p.weightHeadStride
    else 0

/-- Exact algorithm-layer projection for `layernorm_fwd_triton` (`Source.kernel`). -/
theorem layernormFwdTriton_alg_ok (p : VeriTile.Bench.Repairs.LayernormFwdTriton.Source.Parameters) :
    (VeriTile.Bench.Repairs.LayernormFwdTriton.Source.kernel p).toAlgorithm? =
      Except.ok (VeriTile.Bench.Repairs.LayernormFwdTriton.Source.kernel p).toAlgKernel :=
  rfl

/-- Whole-grid structural opaque-FP contract for `layernorm_fwd_triton` on 2D grid `⟨[SeqLen, Heads]⟩`. -/
theorem layernormFwdTriton_structural
    (p : VeriTile.Bench.Repairs.LayernormFwdTriton.Source.Parameters)
    (hYX : p.y ≠ p.x) (hYW : p.y ≠ p.weight) (hXW : p.x ≠ p.weight)
    {SeqLen Heads : Nat}
    (hBlock : 0 < p.block)
    (hyD : 0 < p.yDimStride) (hyH : p.columns * p.yDimStride ≤ p.yHeadStride)
    (hyS : Heads * p.yHeadStride ≤ p.ySeqStride)
    (hxD : 0 < p.xDimStride) (hxH : p.columns * p.xDimStride ≤ p.xHeadStride)
    (hxS : Heads * p.xHeadStride ≤ p.xSeqStride)
    (hwD : 0 < p.weightDimStride) (hwH : p.columns * p.weightDimStride ≤ p.weightHeadStride)
    (s : BlockState) (heps : HasReg s .real [] "eps") :
    GridStructural
      (VeriTile.Bench.Repairs.LayernormFwdTriton.Source.kernel p)
      ⟨[SeqLen, Heads]⟩ s
      (layernormFwdTritonWrites p)
      (layernormFwdTritonBounds p SeqLen Heads) := by
  apply mkGridStructural _ _ _ (layernormFwdTriton_alg_ok p)
  · intro idx
    have hseqLt : idx.toPids 0 < SeqLen := gridIndex2D_pid0_lt idx
    have hheadLt : idx.toPids 1 < Heads := gridIndex2D_pid1_lt idx
    have hepsIdx : HasReg (s.withGridIndex idx) .real [] "eps" := heps
    dsimp only [VeriTile.Bench.Repairs.LayernormFwdTriton.Source.kernel,
      VeriTile.Bench.Repairs.LayernormFwdTriton.runtimeKernel,
      ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
      ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
      ComputeOp.toAlgorithm?, Except.bind, Kernel.body]
    -- Seq, H
    apply StmtsStruct.assign_exact (v := Tile.scalar (idx.toPids 0 : Int))
    · simp only [evalOp, BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids,
        Option.bind_eq_bind, Option.bind_some, Tile.scalar, Int.ofNat_eq_natCast]
    · solve_safeAt_noload
    apply StmtsStruct.assign_exact (v := Tile.scalar (idx.toPids 1 : Int))
    · simp only [evalOp, BlockState.setReg_pids, BlockState.withGridIndex, BlockState.withPids,
        BlockState.withNumPids, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Int.ofNat_eq_natCast]
    · solve_safeAt_noload
    -- 9 scalar casts: stride_x_N, stride_x_hn, stride_x_hd, stride_y_N, stride_y_hn, stride_y_hd, stride_w_hn, stride_w_hd, N
    step_opaque_noload
    step_opaque_noload
    step_opaque_noload
    step_opaque_noload
    step_opaque_noload
    step_opaque_noload
    step_opaque_noload
    step_opaque_noload
    step_opaque_noload
    -- zero = full () 0
    apply StmtsStruct.assign_exact (v := Tile.scalar (0 : Int))
    · simp only [evalOp, Option.bind_eq_bind, Option.bind_some, Tile.scalar]
    · solve_safeAt_noload
    -- step
    step_opaque_noload
    -- lanes = arange(0, block).to(int64)
    apply StmtsStruct.assign_exact (v := Tile.vec (fun j : Fin p.block => (j.val : Int)))
    · simp only [evalOp, Option.bind_eq_bind, Option.bind_some]
      apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
      simp only [Tile.vec, Int.ofNat_eq_natCast]
    · solve_safeAt_noload
    -- X += Seq * stride_x_N + H * stride_x_hn
    apply StmtsStruct.assign_exact (v := Tile.scalar (p.x, idx.toPids 0 * p.xSeqStride + idx.toPids 1 * p.xHeadStride))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
        BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some,
        Tile.ptrAdd, Tile.bop, Tile.scalar, NumericDType.add, NumericDType.mul, NumericDType.int,
        Broadcast.leftIndex, Broadcast.rightIndex, region_cast_self, Nat.zero_add,
        Int.ofNat_eq_natCast, ← Int.natCast_mul, ← Int.natCast_add, Int.toNat_natCast]
    · solve_safeAt_noload
    -- Y += Seq * stride_y_N + H * stride_y_hn
    apply StmtsStruct.assign_exact (v := Tile.scalar (p.y, idx.toPids 0 * p.ySeqStride + idx.toPids 1 * p.yHeadStride))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
        BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some,
        Tile.ptrAdd, Tile.bop, Tile.scalar, NumericDType.add, NumericDType.mul, NumericDType.int,
        Broadcast.leftIndex, Broadcast.rightIndex, region_cast_self, Nat.zero_add,
        Int.ofNat_eq_natCast, ← Int.natCast_mul, ← Int.natCast_add, Int.toNat_natCast]
    · solve_safeAt_noload
    -- W += H * stride_w_hn
    apply StmtsStruct.assign_exact (v := Tile.scalar (p.weight, idx.toPids 1 * p.weightHeadStride))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
        BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some,
        Tile.ptrAdd, Tile.bop, Tile.scalar, NumericDType.mul, NumericDType.int,
        Broadcast.leftIndex, Broadcast.rightIndex, region_cast_self, Nat.zero_add,
        Int.ofNat_eq_natCast, ← Int.natCast_mul, Int.toNat_natCast]
    · solve_safeAt_noload
    step_opaque_noload -- _mean
    -- Loop 1: for off in range(zero, N, step)
    apply StmtsStruct.forRangeInt_cons (sv := Tile.scalar (0 : Int)) (ev := Tile.scalar (p.columns : Int))
      (stv := Tile.scalar p.block)
      (P := fun cur u =>
        (0 : Int) ≤ cur ∧
        u.regs .int [] "zero" = some (Tile.scalar (0 : Int)) ∧
        u.regs .int [p.block] "lanes" = some (Tile.vec (fun j : Fin p.block => (j.val : Int))) ∧
        u.regs .ptr [] "X" = some (Tile.scalar (p.x, idx.toPids 0 * p.xSeqStride + idx.toPids 1 * p.xHeadStride)) ∧
        u.regs .ptr [] "Y" = some (Tile.scalar (p.y, idx.toPids 0 * p.ySeqStride + idx.toPids 1 * p.yHeadStride)) ∧
        u.regs .ptr [] "W" = some (Tile.scalar (p.weight, idx.toPids 1 * p.weightHeadStride)) ∧
        HasReg u .real [] "eps" ∧
        HasReg u .real [p.block] "_mean")
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
        BlockState.setReg_same]
    · solve_safeAt_noload
    · simp only [evalOp, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Int.ofNat_eq_natCast]
    · solve_safeAt_noload
    · simp only [evalOp]
    · solve_safeAt_noload
    · exact Nat.ne_of_gt hBlock
    · refine ⟨le_refl 0, ?_, ?_, ?_, ?_, ?_, by solve_hasReg, by solve_hasReg⟩ <;>
        simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same]
    · intro cur u _ ⟨hcurNN, hzero, hlanes, hX, hY, hW, hepsU, hmeanAcc⟩
      apply StmtsStruct.assign_exact (v := Tile.vec (fun j : Fin p.block => cur + (j.val : Int)))
      · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
          BlockState.setReg_same, hlanes, Option.bind_eq_bind, Option.bind_some]
        apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
        simp only [Tile.bop, Tile.vec, Tile.scalar, NumericDType.add, NumericDType.int,
          Broadcast.leftIndex, Broadcast.rightIndex]
      · solve_safeAt_noload
      apply StmtsStruct.assign_opaque
      · have : HasReg u .ptr [] "X" := ⟨_, hX⟩
        solve_hasEval
      · apply op_safeAt_load_ptr_maskOther (by solve_safeAt_noload)
          (by solve_safeAt_noload) (by solve_safeAt_noload) (by simp only [Op.MemorySafe, and_self])
        intro ptrs hptrs i hact
        obtain ⟨masks, hmasks, hmi⟩ := hact
        simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
          BlockState.setReg_same, hX, Option.bind_eq_bind, Option.bind_some] at hptrs hmasks
        cases hptrs; cases hmasks
        rcases i with ⟨j, ⟨⟩⟩
        simp only [Tile.cop, Tile.vec, Tile.scalar, ComparableDType.lt, ComparableDType.int,
          Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast, decide_eq_true_eq] at hmi
        have hmi' : cur + (j.val : Int) < (p.columns : Int) := hmi
        simp only [Tile.ptrAdd, Tile.bop, Tile.vec, Tile.scalar, NumericDType.mul, NumericDType.int,
          Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast,
          layernormFwdTritonBounds, hYX.symm, ↓reduceIte]
        have hcolLt : (cur + (j.val : Int)).toNat < p.columns := by omega
        rw [int_mul_nat_toNat (by omega), Nat.add_assoc]
        have hdLt : (cur + (j.val : Int)).toNat * p.xDimStride < p.xHeadStride :=
          lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hcolLt hxD) hxH
        have hhLt : idx.toPids 1 * p.xHeadStride + (cur + (j.val : Int)).toNat * p.xDimStride < p.xSeqStride :=
          lt_of_lt_of_le (row_col_lt_mul hheadLt hdLt) hxS
        exact row_col_lt_mul hseqLt hhLt
      intro _
      step_opaque_noload -- a
      step_opaque_noload -- _mean += a
      apply StmtsStruct.nil
      refine ⟨by simp only [Tile.scalar]; omega, ?_, ?_, ?_, ?_, ?_, by solve_hasReg, by solve_hasReg⟩ <;>
        simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
          hzero, hlanes, hX, hY, hW]
    · intro _ u1 _ ⟨_, hzero1, hlanes1, hX1, hY1, hW1, heps1, hmeanAcc1⟩ _ _ _
      step_opaque_noload -- mean
      step_opaque_noload -- _var
      -- Loop 2: for off in range(zero, N, step)
      apply StmtsStruct.forRangeInt_cons (sv := Tile.scalar (0 : Int)) (ev := Tile.scalar (p.columns : Int))
        (stv := Tile.scalar p.block)
        (P := fun cur u =>
          (0 : Int) ≤ cur ∧
          u.regs .int [] "zero" = some (Tile.scalar (0 : Int)) ∧
          u.regs .int [p.block] "lanes" = some (Tile.vec (fun j : Fin p.block => (j.val : Int))) ∧
          u.regs .ptr [] "X" = some (Tile.scalar (p.x, idx.toPids 0 * p.xSeqStride + idx.toPids 1 * p.xHeadStride)) ∧
          u.regs .ptr [] "Y" = some (Tile.scalar (p.y, idx.toPids 0 * p.ySeqStride + idx.toPids 1 * p.yHeadStride)) ∧
          u.regs .ptr [] "W" = some (Tile.scalar (p.weight, idx.toPids 1 * p.weightHeadStride)) ∧
          HasReg u .real [] "eps" ∧
          HasReg u .real [] "mean" ∧
          HasReg u .real [p.block] "_var")
      · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hzero1]
      · solve_safeAt_noload
      · simp only [evalOp, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Int.ofNat_eq_natCast]
      · solve_safeAt_noload
      · simp only [evalOp]
      · solve_safeAt_noload
      · exact Nat.ne_of_gt hBlock
      · refine ⟨le_refl 0, ?_, ?_, ?_, ?_, ?_, by solve_hasReg, by solve_hasReg, by solve_hasReg⟩ <;>
          simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
            hzero1, hlanes1, hX1, hY1, hW1]
      · intro cur u _ ⟨hcurNN, hzero, hlanes, hX, hY, hW, hepsU, hmean, hvarAcc⟩
        apply StmtsStruct.assign_exact (v := Tile.vec (fun j : Fin p.block => cur + (j.val : Int)))
        · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
            BlockState.setReg_same, hlanes, Option.bind_eq_bind, Option.bind_some]
          apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
          simp only [Tile.bop, Tile.vec, Tile.scalar, NumericDType.add, NumericDType.int,
            Broadcast.leftIndex, Broadcast.rightIndex]
        · solve_safeAt_noload
        apply StmtsStruct.assign_opaque
        · have : HasReg u .ptr [] "X" := ⟨_, hX⟩
          solve_hasEval
        · apply op_safeAt_load_ptr_maskOther (by solve_safeAt_noload)
            (by solve_safeAt_noload) (by solve_safeAt_noload) (by simp only [Op.MemorySafe, and_self])
          intro ptrs hptrs i hact
          obtain ⟨masks, hmasks, hmi⟩ := hact
          simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
            BlockState.setReg_same, hX, Option.bind_eq_bind, Option.bind_some] at hptrs hmasks
          cases hptrs; cases hmasks
          rcases i with ⟨j, ⟨⟩⟩
          simp only [Tile.cop, Tile.vec, Tile.scalar, ComparableDType.lt, Broadcast.leftIndex,
            Broadcast.rightIndex, Int.ofNat_eq_natCast, decide_eq_true_eq] at hmi
          have hmi' : cur + (j.val : Int) < (p.columns : Int) := hmi
          simp only [Tile.ptrAdd, Tile.bop, Tile.vec, Tile.scalar, NumericDType.mul, NumericDType.int,
            Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast,
            layernormFwdTritonBounds, hYX.symm, ↓reduceIte]
          have hcolLt : (cur + (j.val : Int)).toNat < p.columns := by omega
          rw [int_mul_nat_toNat (by omega), Nat.add_assoc]
          have hdLt : (cur + (j.val : Int)).toNat * p.xDimStride < p.xHeadStride :=
            lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hcolLt hxD) hxH
          have hhLt : idx.toPids 1 * p.xHeadStride + (cur + (j.val : Int)).toNat * p.xDimStride < p.xSeqStride :=
            lt_of_lt_of_le (row_col_lt_mul hheadLt hdLt) hxS
          exact row_col_lt_mul hseqLt hhLt
        intro _
        step_opaque_noload -- x cast
        step_opaque_noload -- x where
        step_opaque_noload -- _var += x * x
        apply StmtsStruct.nil
        refine ⟨by simp only [Tile.scalar]; omega, ?_, ?_, ?_, ?_, ?_,
          by solve_hasReg, by solve_hasReg, by solve_hasReg⟩ <;>
          simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
            hzero, hlanes, hX, hY, hW]
      · intro _ u2 _ ⟨_, hzero2, hlanes2, hX2, hY2, hW2, heps2, hmean2, hvarAcc2⟩ _ _ _
        step_opaque_noload -- var
        step_opaque_noload -- rstd
        -- Loop 3: for off in range(zero, N, step)
        apply StmtsStruct.forRangeInt_cons (sv := Tile.scalar (0 : Int)) (ev := Tile.scalar (p.columns : Int))
          (stv := Tile.scalar p.block)
          (P := fun cur u =>
            (0 : Int) ≤ cur ∧
            u.regs .int [p.block] "lanes" = some (Tile.vec (fun j : Fin p.block => (j.val : Int))) ∧
            u.regs .ptr [] "X" = some (Tile.scalar (p.x, idx.toPids 0 * p.xSeqStride + idx.toPids 1 * p.xHeadStride)) ∧
            u.regs .ptr [] "Y" = some (Tile.scalar (p.y, idx.toPids 0 * p.ySeqStride + idx.toPids 1 * p.yHeadStride)) ∧
            u.regs .ptr [] "W" = some (Tile.scalar (p.weight, idx.toPids 1 * p.weightHeadStride)) ∧
            HasReg u .real [] "mean" ∧
            HasReg u .real [] "rstd")
        · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hzero2]
        · solve_safeAt_noload
        · simp only [evalOp, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Int.ofNat_eq_natCast]
        · solve_safeAt_noload
        · simp only [evalOp]
        · solve_safeAt_noload
        · exact Nat.ne_of_gt hBlock
        · refine ⟨le_refl 0, ?_, ?_, ?_, ?_, by solve_hasReg, by solve_hasReg⟩ <;>
            simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
              hlanes2, hX2, hY2, hW2]
        · intro cur u _ ⟨hcurNN, hlanes, hX, hY, hW, hmean, hrstd⟩
          apply StmtsStruct.assign_exact (v := Tile.vec (fun j : Fin p.block => cur + (j.val : Int)))
          · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
              BlockState.setReg_same, hlanes, Option.bind_eq_bind, Option.bind_some]
            apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
            simp only [Tile.bop, Tile.vec, Tile.scalar, NumericDType.add, NumericDType.int,
              Broadcast.leftIndex, Broadcast.rightIndex]
          · solve_safeAt_noload
          apply StmtsStruct.assign_exact (v := Tile.vec (fun j : Fin p.block => decide (cur + (j.val : Int) < (p.columns : Int))))
          · simp only [evalOp, BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some]
            apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
            simp only [Tile.cop, Tile.vec, Tile.scalar, ComparableDType.lt, Broadcast.leftIndex,
              Broadcast.rightIndex, Int.ofNat_eq_natCast]
            rfl
          · solve_safeAt_noload
          -- __veritile_load_2 = tl.load(W + cols * stride_w_hd, mask=mask)
          apply StmtsStruct.assign_opaque
          · have : HasReg u .ptr [] "W" := ⟨_, hW⟩
            solve_hasEval
          · apply op_safeAt_load_ptr_mask (by solve_safeAt_noload)
              (by solve_safeAt_noload) (by simp only [Op.MemorySafe, and_self])
            intro ptrs hptrs i hact
            obtain ⟨masks, hmasks, hmi⟩ := hact
            simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
              BlockState.setReg_same, hW, Option.bind_eq_bind, Option.bind_some] at hptrs hmasks
            cases hptrs; cases hmasks
            rcases i with ⟨j, ⟨⟩⟩
            simp only [Tile.vec, decide_eq_true_eq] at hmi
            simp only [Tile.ptrAdd, Tile.bop, Tile.vec, Tile.scalar, NumericDType.mul, NumericDType.int,
              Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast,
              layernormFwdTritonBounds, hYW.symm, hXW.symm, ↓reduceIte]
            have hcolLt : (cur + (j.val : Int)).toNat < p.columns := by omega
            rw [int_mul_nat_toNat (by omega)]
            exact row_col_lt_mul hheadLt (lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hcolLt hwD) hwH)
          intro _
          step_opaque_noload -- w
          -- __veritile_load_3 = tl.load(X + cols * stride_x_hd, mask=mask, other=0.0)
          apply StmtsStruct.assign_opaque
          · have : HasReg u .ptr [] "X" := ⟨_, hX⟩
            solve_hasEval
          · apply op_safeAt_load_ptr_maskOther (by solve_safeAt_noload)
              (by solve_safeAt_noload) (by solve_safeAt_noload) (by simp only [Op.MemorySafe, and_self])
            intro ptrs hptrs i hact
            obtain ⟨masks, hmasks, hmi⟩ := hact
            simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
              BlockState.setReg_same, hX, Option.bind_eq_bind, Option.bind_some] at hptrs hmasks
            cases hptrs; cases hmasks
            rcases i with ⟨j, ⟨⟩⟩
            simp only [Tile.vec, decide_eq_true_eq] at hmi
            simp only [Tile.ptrAdd, Tile.bop, Tile.vec, Tile.scalar, NumericDType.mul, NumericDType.int,
              Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast,
              layernormFwdTritonBounds, hYX.symm, ↓reduceIte]
            have hcolLt : (cur + (j.val : Int)).toNat < p.columns := by omega
            rw [int_mul_nat_toNat (by omega), Nat.add_assoc]
            have hdLt : (cur + (j.val : Int)).toNat * p.xDimStride < p.xHeadStride :=
              lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hcolLt hxD) hxH
            have hhLt : idx.toPids 1 * p.xHeadStride + (cur + (j.val : Int)).toNat * p.xDimStride < p.xSeqStride :=
              lt_of_lt_of_le (row_col_lt_mul hheadLt hdLt) hxS
            exact row_col_lt_mul hseqLt hhLt
          intro _
          step_opaque_noload -- x
          step_opaque_noload -- x_hat
          step_opaque_noload -- y
          -- tl.store(Y + cols * stride_y_hd, y.to(X.dtype), mask=mask)
          apply StmtsStruct.store_ptr_mask
            (ptrs := Tile.vec (fun j : Fin p.block =>
              (p.y, idx.toPids 0 * p.ySeqStride + idx.toPids 1 * p.yHeadStride +
                (cur + (j.val : Int)).toNat * p.yDimStride)))
            (masks := Tile.vec (fun j : Fin p.block => decide (cur + (j.val : Int) < (p.columns : Int))))
          · solve_hasEval
          · solve_safeAt_noload
          · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
              BlockState.setReg_same]
          · solve_safeAt_noload
          · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
              BlockState.setReg_same, hY, Option.bind_eq_bind, Option.bind_some]
            apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
            simp only [Tile.ptrAdd, Tile.bop, Tile.vec, Tile.scalar, NumericDType.mul, NumericDType.int,
              Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast]
            congr 1; congr 1
            exact int_mul_nat_toNat (by omega) p.yDimStride
          · solve_safeAt_noload
          · simp only [Op.MemorySafe, and_self]
          · rintro ⟨j, ⟨⟩⟩ hmj
            simp only [Tile.vec, decide_eq_true_eq] at hmj
            exact ⟨rfl, (cur + (j.val : Int)).toNat, by omega, rfl⟩
          · rintro ⟨j, ⟨⟩⟩ hmj
            simp only [Tile.vec, decide_eq_true_eq] at hmj
            simp only [Tile.vec, layernormFwdTritonBounds, ↓reduceIte]
            have hcolLt : (cur + (j.val : Int)).toNat < p.columns := by omega
            rw [Nat.add_assoc]
            have hdLt : (cur + (j.val : Int)).toNat * p.yDimStride < p.yHeadStride :=
              lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hcolLt hyD) hyH
            have hhLt : idx.toPids 1 * p.yHeadStride + (cur + (j.val : Int)).toNat * p.yDimStride < p.ySeqStride :=
              lt_of_lt_of_le (row_col_lt_mul hheadLt hdLt) hyS
            exact row_col_lt_mul hseqLt hhLt
          · intro u3 hregs3 _ _ _
            apply StmtsStruct.nil
            refine ⟨by simp only [Tile.scalar]; omega, ?_, ?_, ?_, ?_,
              by rw [HasReg, hregs3]; solve_hasReg, by rw [HasReg, hregs3]; solve_hasReg⟩ <;>
              rw [hregs3] <;>
              simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                hlanes, hX, hY, hW]
        · intro _ _ _ _ _ _ _
          exact StmtsStruct.nil trivial
  · intro i j hne ⟨reg, o⟩ ⟨_, c1, hc1, ho1⟩ ⟨_, c2, hc2, ho2⟩
    have hiH : i.toPids 1 < Heads := gridIndex2D_pid1_lt i
    have hjH : j.toPids 1 < Heads := gridIndex2D_pid1_lt j
    have hd1 : c1 * p.yDimStride < p.yHeadStride :=
      lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hc1 hyD) hyH
    have hd2 : c2 * p.yDimStride < p.yHeadStride :=
      lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hc2 hyD) hyH
    have hh1 : i.toPids 1 * p.yHeadStride + c1 * p.yDimStride < p.ySeqStride :=
      lt_of_lt_of_le (row_col_lt_mul hiH hd1) hyS
    have hh2 : j.toPids 1 * p.yHeadStride + c2 * p.yDimStride < p.ySeqStride :=
      lt_of_lt_of_le (row_col_lt_mul hjH hd2) hyS
    have heq : i.toPids 0 * p.ySeqStride + (i.toPids 1 * p.yHeadStride + c1 * p.yDimStride) =
        j.toPids 0 * p.ySeqStride + (j.toPids 1 * p.yHeadStride + c2 * p.yDimStride) := by
      have := ho1.symm.trans ho2
      omega
    have hseqEq : i.toPids 0 = j.toPids 0 := row_col_injective hh1 hh2 heq
    have hremEq : i.toPids 1 * p.yHeadStride + c1 * p.yDimStride =
        j.toPids 1 * p.yHeadStride + c2 * p.yDimStride := by
      rw [hseqEq] at heq; exact Nat.add_left_cancel heq
    have hheadEq : i.toPids 1 = j.toPids 1 := row_col_injective hd1 hd2 hremEq
    rcases gridIndex2D_ne_pids hne with h0 | h1
    · exact h0 hseqEq
    · exact h1 hheadEq

#axiomsClean layernormFwdTriton_alg_ok
/--
info: Trust assumptions used by layernormFwdTriton_alg_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions layernormFwdTriton_alg_ok

#axiomsClean layernormFwdTriton_structural
/--
info: Trust assumptions used by layernormFwdTriton_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions layernormFwdTriton_structural

/-! ## Section 9: `layer_norm_welfold` (Row 8 of Batch 2, parametric `WelfordSource.Tree`) -/

/-- Active write footprint for `layer_norm_welfold` / `fused_layernorm_triton` program `idx`. -/
def welfordNormWrites (Y Mean Rstd : RegionName) (D : Nat) {S : Nat}
    (idx : GridIndex ⟨[S]⟩) : WriteFootprint :=
  fun a =>
    a = (Mean, idx.toPids 0) ∨
    a = (Rstd, idx.toPids 0) ∨
    (a.1 = Y ∧ ∃ c : Nat, c < D ∧ a.2 = idx.toPids 0 * D + c)

/-- Read/write region bounds for `layer_norm_welfold` / `fused_layernorm_triton` on grid `⟨[S]⟩`. -/
def welfordNormBounds (X W Bias Y Mean Rstd : RegionName) (S D : Nat) : RegionBounds :=
  fun reg =>
    if reg = Y then S * D
    else if reg = Mean then S
    else if reg = Rstd then S
    else if reg = X then S * D
    else if reg = W then D
    else if reg = Bias then D
    else 0

/-- Exact algorithm-layer projection for `layer_norm_welfold` (`rowKernel`, arbitrary `tree`). -/
theorem layerNormWelfold_alg_ok (X W Bias Y Mean Rstd : RegionName) (S D B : Nat)
    (tree : DSL.WelfordSource.Tree B) :
    (VeriTile.Bench.Repairs.LayerNormWelfold.SourceCode.rowKernel X W Bias Y Mean Rstd S D B tree).toAlgorithm? =
      Except.ok (VeriTile.Bench.Repairs.LayerNormWelfold.SourceCode.rowKernel X W Bias Y Mean Rstd S D B tree).toAlgKernel :=
  rfl

/-- Whole-grid structural opaque-FP contract for `layer_norm_welfold` (parametric in `tree : WelfordSource.Tree B`). -/
theorem layerNormWelfold_structural (X W Bias Y Mean Rstd : RegionName)
    (hnodup : [Y, Mean, Rstd, X, W, Bias].Nodup)
    {S D B : Nat} (hB : 0 < B) (tree : DSL.WelfordSource.Tree B) (s : BlockState) :
    GridStructural
      (VeriTile.Bench.Repairs.LayerNormWelfold.SourceCode.rowKernel X W Bias Y Mean Rstd S D B tree)
      ⟨[S]⟩ s
      (welfordNormWrites Y Mean Rstd D)
      (welfordNormBounds X W Bias Y Mean Rstd S D) := by
  simp only [List.nodup_cons, List.mem_cons, List.not_mem_nil, or_false, not_or,
    ← ne_eq, List.nodup_nil, not_false_eq_true, and_true] at hnodup
  rcases hnodup with ⟨⟨hYM, hYR, hYX, hYW, hYB⟩, ⟨hMR, hMX, hMW, hMB⟩,
    ⟨hRX, hRW, hRB⟩, ⟨hXW, hXB⟩, hWB⟩
  apply mkGridStructural _ _ _ (layerNormWelfold_alg_ok ..)
  · intro idx
    have hpidLt : idx.toPids 0 < S := gridIndex1D_pid0_lt idx
    dsimp only [VeriTile.Bench.Repairs.LayerNormWelfold.SourceCode.rowKernel,
      VeriTile.Bench.Repairs.LayerNormWelfold.SourceCode.sourceKernel,
      ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
      ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
      ComputeOp.toAlgorithm?, Except.bind, Kernel.body]
    -- xoffset = program_id(0) * 1
    apply StmtsStruct.assign_exact (v := Tile.scalar (idx.toPids 0))
    · simp only [evalOp, BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids,
        Option.bind_eq_bind, Option.bind_some, Tile.bop, Tile.scalar, NumericDType.mul,
        Broadcast.leftIndex, Broadcast.rightIndex, Nat.mul_one]
    · solve_safeAt_noload
    -- xindex = xoffset + expandDim 1 (arange 1)
    apply StmtsStruct.assign_exact (v := (⟨fun _ => idx.toPids 0⟩ : Tile .nat [1, 1]))
    · simp only [evalOp, evalOp_expandDim_arange_1, BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some]
      apply congrArg some; apply tile_eq_of_data; rintro ⟨i0, j0, ⟨⟩⟩
      have hi0 : i0 = ⟨0, Nat.zero_lt_one⟩ := Fin.eq_zero i0
      subst hi0
      simp only [Tile.bop, Tile.scalar, Tile.expandDim_data, TileShape.dropInsertedIndex,
        Tile.vec, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex, Nat.add_zero]
    · solve_safeAt_noload
    -- xmask
    step_opaque_noload
    -- rbase = expandDim 0 (arange B)
    apply StmtsStruct.assign_exact (v := (⟨fun i => i.2.1.val⟩ : Tile .nat [1, B]))
    · simp only [evalOp_expandDim_arange_0]
      apply congrArg some; apply tile_eq_of_data; rintro ⟨i0, j, ⟨⟩⟩
      simp only [Tile.expandDim_data, TileShape.dropInsertedIndex, Tile.vec]
    · solve_safeAt_noload
    -- x0 = xindex
    apply StmtsStruct.assign_exact (v := (⟨fun _ => idx.toPids 0⟩ : Tile .nat [1, 1]))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
        BlockState.setReg_same]
    · solve_safeAt_noload
    step_opaque_noload -- _tmp3
    -- Loop 1: forRange "roffset" 0 D B
    apply StmtsStruct.forRange_cons (by omega)
      (P := fun _ u =>
        u.regs .nat [1, B] "rbase" = some ⟨fun i => i.2.1.val⟩ ∧
        u.regs .nat [1, 1] "x0" = some ⟨fun _ => idx.toPids 0⟩ ∧
        HasReg u .real [1, B] "_tmp3")
    · refine ⟨?_, ?_, by solve_hasReg⟩ <;>
        simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same]
    · intro cur u _ ⟨hrbase, hx0, htmp3⟩
      -- rindex = roffset + rbase
      apply StmtsStruct.assign_exact (v := (⟨fun i => cur + i.2.1.val⟩ : Tile .nat [1, B]))
      · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
          BlockState.setReg_same, hrbase, Option.bind_eq_bind, Option.bind_some]
        apply congrArg some; apply tile_eq_of_data; rintro ⟨i0, j, ⟨⟩⟩
        simp only [Tile.bop, Tile.scalar, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex]
      · solve_safeAt_noload
      -- rmask = rindex < D
      apply StmtsStruct.assign_exact (v := (⟨fun i => decide (cur + i.2.1.val < D)⟩ : Tile .bool [1, B]))
      · simp only [evalOp, BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some]
        apply congrArg some; apply tile_eq_of_data; rintro ⟨i0, j, ⟨⟩⟩
        simp only [Tile.cop, Tile.scalar, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex]
        rfl
      · solve_safeAt_noload
      -- r1 = rindex
      apply StmtsStruct.assign_exact (v := (⟨fun i => cur + i.2.1.val⟩ : Tile .nat [1, B]))
      · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
          BlockState.setReg_same]
      · solve_safeAt_noload
      -- __veritile_load_0 = tl.load(X + (r1 + D * x0), rmask, other=0.0)
      apply StmtsStruct.assign_opaque
      · have : HasReg u .nat [1, 1] "x0" := ⟨_, hx0⟩
        solve_hasEval
      · apply op_safeAt_load_region_maskOther (by solve_safeAt_noload)
          (by solve_safeAt_noload) (by solve_safeAt_noload)
        intro offs hoffs i hact
        obtain ⟨masks, hmasks, hmi⟩ := hact
        simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
          BlockState.setReg_same, hx0, Option.bind_eq_bind, Option.bind_some] at hoffs hmasks
        cases hoffs; cases hmasks
        rcases i with ⟨i0, j, ⟨⟩⟩
        simp only [decide_eq_true_eq] at hmi
        simp only [Tile.bop, Tile.scalar, NumericDType.add, NumericDType.mul,
          Broadcast.leftIndex, Broadcast.rightIndex, region_cast_self,
          welfordNormBounds, hYX.symm, hMX.symm, hRX.symm, ↓reduceIte]
        have hlt := row_col_lt_mul hpidLt hmi
        rw [Nat.add_comm, Nat.mul_comm]
        exact hlt
      intro _
      step_opaque_noload -- tmp0
      step_opaque_noload -- tmp1
      step_opaque_noload -- tmp2
      step_opaque_noload -- tmp4
      step_opaque_noload -- _tmp3
      apply StmtsStruct.nil
      refine ⟨?_, ?_, by solve_hasReg⟩ <;>
        simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hrbase, hx0]
    · intro _ u1 _ ⟨hrbase1, hx0_1, htmp3_1⟩ _ _ _
      step_opaque_noload -- tmp3 (uses welford_sum_hasEval & welford_sum_safeAt!)
      step_opaque_noload -- tmp5
      step_opaque_noload -- tmp6
      -- tl.debug_barrier()
      apply StmtsStruct.debug_barrier
      -- tl.store(Mean + x0, tmp6, None)
      apply StmtsStruct.store_region_none (offs := (⟨fun _ => idx.toPids 0⟩ : Tile .nat [1, 1]))
      · solve_hasEval
      · solve_safeAt_noload
      · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hx0_1]
      · solve_safeAt_noload
      · intro _; exact Or.inl (by simp only [region_cast_self])
      · intro _; simp only [region_cast_self, welfordNormBounds, hYM.symm, ↓reduceIte]; exact hpidLt
      · intro u2 hregs2 _ _ _
        have hrbase2 : u2.regs .nat [1, B] "rbase" = some ⟨fun i => i.2.1.val⟩ := by
          rw [hregs2]; simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hrbase1]
        have hx0_2 : u2.regs .nat [1, 1] "x0" = some ⟨fun _ => idx.toPids 0⟩ := by
          rw [hregs2]; simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hx0_1]
        have htmp6_2 : HasReg u2 .real [1, 1] "tmp6" := by rw [HasReg, hregs2]; solve_hasReg
        step_opaque_noload -- _tmp12
        -- Loop 2: forRange "roffset" 0 D B
        apply StmtsStruct.forRange_cons (by omega)
          (P := fun _ u =>
            u.regs .nat [1, B] "rbase" = some ⟨fun i => i.2.1.val⟩ ∧
            u.regs .nat [1, 1] "x0" = some ⟨fun _ => idx.toPids 0⟩ ∧
            HasReg u .real [1, 1] "tmp6" ∧
            HasReg u .real [1, B] "_tmp12")
        · refine ⟨?_, ?_, by solve_hasReg, by solve_hasReg⟩ <;>
            simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hrbase2, hx0_2]
        · intro cur u _ ⟨hrbase, hx0, htmp6, htmp12⟩
          apply StmtsStruct.assign_exact (v := (⟨fun i => cur + i.2.1.val⟩ : Tile .nat [1, B]))
          · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
              BlockState.setReg_same, hrbase, Option.bind_eq_bind, Option.bind_some]
            apply congrArg some; apply tile_eq_of_data; rintro ⟨i0, j, ⟨⟩⟩
            simp only [Tile.bop, Tile.scalar, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex]
          · solve_safeAt_noload
          apply StmtsStruct.assign_exact (v := (⟨fun i => decide (cur + i.2.1.val < D)⟩ : Tile .bool [1, B]))
          · simp only [evalOp, BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some]
            apply congrArg some; apply tile_eq_of_data; rintro ⟨i0, j, ⟨⟩⟩
            simp only [Tile.cop, Tile.scalar, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex]
            rfl
          · solve_safeAt_noload
          apply StmtsStruct.assign_exact (v := (⟨fun i => cur + i.2.1.val⟩ : Tile .nat [1, B]))
          · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
              BlockState.setReg_same]
          · solve_safeAt_noload
          apply StmtsStruct.assign_opaque
          · have : HasReg u .nat [1, 1] "x0" := ⟨_, hx0⟩
            solve_hasEval
          · apply op_safeAt_load_region_maskOther (by solve_safeAt_noload)
              (by solve_safeAt_noload) (by solve_safeAt_noload)
            intro offs hoffs i hact
            obtain ⟨masks, hmasks, hmi⟩ := hact
            simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
              BlockState.setReg_same, hx0, Option.bind_eq_bind, Option.bind_some] at hoffs hmasks
            cases hoffs; cases hmasks
            rcases i with ⟨i0, j, ⟨⟩⟩
            simp only [decide_eq_true_eq] at hmi
            simp only [Tile.bop, Tile.scalar, NumericDType.add, NumericDType.mul,
              Broadcast.leftIndex, Broadcast.rightIndex, region_cast_self,
              welfordNormBounds, hYX.symm, hMX.symm, hRX.symm, ↓reduceIte]
            have hlt := row_col_lt_mul hpidLt hmi
            rw [Nat.add_comm, Nat.mul_comm]
            exact hlt
          intro _
          step_opaque_noload -- tmp7
          step_opaque_noload -- tmp8
          step_opaque_noload -- tmp9
          step_opaque_noload -- tmp10
          step_opaque_noload -- tmp11
          step_opaque_noload -- tmp13
          step_opaque_noload -- _tmp12
          apply StmtsStruct.nil
          refine ⟨?_, ?_, by solve_hasReg, by solve_hasReg⟩ <;>
            simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hrbase, hx0]
        · intro _ u3 _ ⟨hrbase3, hx0_3, htmp6_3, htmp12_3⟩ _ _ _
          step_opaque_noload -- tmp12 (welford_sum)
          step_opaque_noload -- tmp14
          step_opaque_noload -- tmp15
          step_opaque_noload -- tmp16
          step_opaque_noload -- tmp17
          step_opaque_noload -- tmp18
          apply StmtsStruct.debug_barrier
          -- tl.store(Rstd + x0, tmp18, None)
          apply StmtsStruct.store_region_none (offs := (⟨fun _ => idx.toPids 0⟩ : Tile .nat [1, 1]))
          · solve_hasEval
          · solve_safeAt_noload
          · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hx0_3]
          · solve_safeAt_noload
          · intro _; exact Or.inr (Or.inl (by simp only [region_cast_self]))
          · intro _; simp only [region_cast_self, welfordNormBounds, hYR.symm, hMR.symm, ↓reduceIte]; exact hpidLt
          · intro u4 hregs4 _ _ _
            have hrbase4 : u4.regs .nat [1, B] "rbase" = some ⟨fun i => i.2.1.val⟩ := by
              rw [hregs4]; simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hrbase3]
            have hx0_4 : u4.regs .nat [1, 1] "x0" = some ⟨fun _ => idx.toPids 0⟩ := by
              rw [hregs4]; simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hx0_3]
            have htmp6_4 : HasReg u4 .real [1, 1] "tmp6" := by rw [HasReg, hregs4]; solve_hasReg
            have htmp18_4 : HasReg u4 .real [1, 1] "tmp18" := by rw [HasReg, hregs4]; solve_hasReg
            -- Loop 3: forRange "roffset" 0 D B
            apply StmtsStruct.forRange_cons (by omega)
              (P := fun _ u =>
                u.regs .nat [1, B] "rbase" = some ⟨fun i => i.2.1.val⟩ ∧
                u.regs .nat [1, 1] "x0" = some ⟨fun _ => idx.toPids 0⟩ ∧
                HasReg u .real [1, 1] "tmp6" ∧
                HasReg u .real [1, 1] "tmp18")
            · exact ⟨hrbase4, hx0_4, htmp6_4, htmp18_4⟩
            · intro cur u _ ⟨hrbase, hx0, htmp6, htmp18⟩
              apply StmtsStruct.assign_exact (v := (⟨fun i => cur + i.2.1.val⟩ : Tile .nat [1, B]))
              · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                  BlockState.setReg_same, hrbase, Option.bind_eq_bind, Option.bind_some]
                apply congrArg some; apply tile_eq_of_data; rintro ⟨i0, j, ⟨⟩⟩
                simp only [Tile.bop, Tile.scalar, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex]
              · solve_safeAt_noload
              apply StmtsStruct.assign_exact (v := (⟨fun i => decide (cur + i.2.1.val < D)⟩ : Tile .bool [1, B]))
              · simp only [evalOp, BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some]
                apply congrArg some; apply tile_eq_of_data; rintro ⟨i0, j, ⟨⟩⟩
                simp only [Tile.cop, Tile.scalar, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex]
                rfl
              · solve_safeAt_noload
              apply StmtsStruct.assign_exact (v := (⟨fun i => cur + i.2.1.val⟩ : Tile .nat [1, B]))
              · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                  BlockState.setReg_same]
              · solve_safeAt_noload
              -- __veritile_load_2 (X)
              apply StmtsStruct.assign_opaque
              · have : HasReg u .nat [1, 1] "x0" := ⟨_, hx0⟩
                solve_hasEval
              · apply op_safeAt_load_region_mask (by solve_safeAt_noload) (by solve_safeAt_noload)
                intro offs hoffs i hact
                obtain ⟨masks, hmasks, hmi⟩ := hact
                simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                  BlockState.setReg_same, hx0, Option.bind_eq_bind, Option.bind_some] at hoffs hmasks
                cases hoffs; cases hmasks
                rcases i with ⟨i0, j, ⟨⟩⟩
                simp only [decide_eq_true_eq] at hmi
                simp only [Tile.bop, Tile.scalar, NumericDType.add, NumericDType.mul,
                  Broadcast.leftIndex, Broadcast.rightIndex, region_cast_self,
                  welfordNormBounds, hYX.symm, hMX.symm, hRX.symm, ↓reduceIte]
                have hlt := row_col_lt_mul hpidLt hmi
                rw [Nat.add_comm, Nat.mul_comm]
                exact hlt
              intro _
              step_opaque_noload -- tmp19
              -- __veritile_load_3 (W)
              apply StmtsStruct.assign_opaque
              · solve_hasEval
              · apply op_safeAt_load_region_mask (by solve_safeAt_noload) (by solve_safeAt_noload)
                intro offs hoffs i hact
                obtain ⟨masks, hmasks, hmi⟩ := hact
                simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                  BlockState.setReg_same] at hoffs hmasks
                cases hoffs; cases hmasks
                rcases i with ⟨i0, j, ⟨⟩⟩
                simp only [decide_eq_true_eq] at hmi
                simp only [region_cast_self, welfordNormBounds, hYW.symm, hMW.symm, hRW.symm, hXW.symm, ↓reduceIte]
                exact hmi
              intro _
              step_opaque_noload -- tmp23
              -- __veritile_load_4 (Bias)
              apply StmtsStruct.assign_opaque
              · solve_hasEval
              · apply op_safeAt_load_region_mask (by solve_safeAt_noload) (by solve_safeAt_noload)
                intro offs hoffs i hact
                obtain ⟨masks, hmasks, hmi⟩ := hact
                simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                  BlockState.setReg_same] at hoffs hmasks
                cases hoffs; cases hmasks
                rcases i with ⟨i0, j, ⟨⟩⟩
                simp only [decide_eq_true_eq] at hmi
                simp only [region_cast_self, welfordNormBounds,
                  hYB.symm, hMB.symm, hRB.symm, hXB.symm, hWB.symm, ↓reduceIte]
                exact hmi
              intro _
              step_opaque_noload -- tmp26
              step_opaque_noload -- tmp20
              step_opaque_noload -- tmp21
              step_opaque_noload -- tmp22
              step_opaque_noload -- tmp24
              step_opaque_noload -- tmp25
              step_opaque_noload -- tmp27
              step_opaque_noload -- tmp28
              step_opaque_noload -- tmp29
              -- tl.store(Y + (r1 + D * x0), tmp29, rmask)
              apply StmtsStruct.store_region_mask
                (offs := (⟨fun i => idx.toPids 0 * D + (cur + i.2.1.val)⟩ : Tile .nat [1, B]))
                (masks := (⟨fun i => decide (cur + i.2.1.val < D)⟩ : Tile .bool [1, B]))
              · solve_hasEval
              · solve_safeAt_noload
              · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                  BlockState.setReg_same]
              · solve_safeAt_noload
              · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                  BlockState.setReg_same, hx0, Option.bind_eq_bind, Option.bind_some]
                apply congrArg some; apply tile_eq_of_data; rintro ⟨i0, j, ⟨⟩⟩
                simp only [Tile.bop, Tile.scalar, NumericDType.add, NumericDType.mul,
                  Broadcast.leftIndex, Broadcast.rightIndex]
                rw [Nat.add_comm, Nat.mul_comm]
              · solve_safeAt_noload
              · rintro ⟨i0, j, ⟨⟩⟩ hmj
                simp only [decide_eq_true_eq] at hmj
                exact Or.inr (Or.inr ⟨by simp only [region_cast_cast], cur + j.val, hmj, rfl⟩)
              · rintro ⟨i0, j, ⟨⟩⟩ hmj
                simp only [decide_eq_true_eq] at hmj
                simp only [region_cast_cast, welfordNormBounds, ↓reduceIte]
                exact row_col_lt_mul hpidLt hmj
              · intro u5 hregs5 _ _ _
                apply StmtsStruct.nil
                refine ⟨?_, ?_, by rw [HasReg, hregs5]; solve_hasReg, by rw [HasReg, hregs5]; solve_hasReg⟩ <;>
                  rw [hregs5] <;>
                  simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hrbase, hx0]
            · intro _ _ _ _ _ _ _
              exact StmtsStruct.nil trivial
  · intro i j hne ⟨reg, o⟩ h1 h2
    have hpidNe : i.toPids 0 ≠ j.toPids 0 := gridIndex1D_ne_pid0 hne
    rcases h1 with h1m | h1r | ⟨h1y, c1, hc1, ho1⟩ <;>
    rcases h2 with h2m | h2r | ⟨h2y, c2, hc2, ho2⟩
    · exact hpidNe (congrArg Prod.snd (h1m.symm.trans h2m))
    · exact hMR (congrArg Prod.fst (h1m.symm.trans h2r))
    · exact hYM (h2y.symm.trans (congrArg Prod.fst h1m))
    · exact hMR.symm (congrArg Prod.fst (h1r.symm.trans h2m))
    · exact hpidNe (congrArg Prod.snd (h1r.symm.trans h2r))
    · exact hYR (h2y.symm.trans (congrArg Prod.fst h1r))
    · exact hYM (h1y.symm.trans (congrArg Prod.fst h2m))
    · exact hYR (h1y.symm.trans (congrArg Prod.fst h2r))
    · exact hpidNe (row_col_injective hc1 hc2 (ho1.symm.trans ho2))

#axiomsClean layerNormWelfold_alg_ok
/--
info: Trust assumptions used by layerNormWelfold_alg_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions layerNormWelfold_alg_ok

#axiomsClean layerNormWelfold_structural
/--
info: Trust assumptions used by layerNormWelfold_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions layerNormWelfold_structural

/-! ## Section 10: `fused_layernorm_triton` (Row 3 of Batch 2, parametric Welford `ReductionTree`) -/

/-- Exact algorithm-layer projection for `fused_layernorm_triton` (`Kernels.kernel`, arbitrary `tree`). -/
theorem fusedLayernormTriton_alg_ok (X W Bias Y Mean Rstd : RegionName) (S D B : Nat)
    (tree : VeriTile.Bench.Repairs.FusedLayernormTriton.Kernels.ReductionTree B) :
    (VeriTile.Bench.Repairs.FusedLayernormTriton.Kernels.kernel X W Bias Y Mean Rstd S D B tree).toAlgorithm? =
      Except.ok (VeriTile.Bench.Repairs.FusedLayernormTriton.Kernels.kernel X W Bias Y Mean Rstd S D B tree).toAlgKernel :=
  toAlgorithm?_eq_ok_toAlgKernel ⟨_, rfl⟩

/-- Whole-grid structural opaque-FP contract for `fused_layernorm_triton` (parametric in `tree : ReductionTree B`). -/
theorem fusedLayernormTriton_structural (X W Bias Y Mean Rstd : RegionName)
    (hnodup : [Y, Mean, Rstd, X, W, Bias].Nodup)
    {S D B : Nat} (hB : 0 < B)
    (tree : VeriTile.Bench.Repairs.FusedLayernormTriton.Kernels.ReductionTree B)
    (s : BlockState) :
    GridStructural
      (VeriTile.Bench.Repairs.FusedLayernormTriton.Kernels.kernel X W Bias Y Mean Rstd S D B tree)
      ⟨[S]⟩ s
      (welfordNormWrites Y Mean Rstd D)
      (welfordNormBounds X W Bias Y Mean Rstd S D) := by
  simp only [List.nodup_cons, List.mem_cons, List.not_mem_nil, or_false, not_or,
    ← ne_eq, List.nodup_nil, not_false_eq_true, and_true] at hnodup
  rcases hnodup with ⟨⟨hYM, hYR, hYX, hYW, hYB⟩, ⟨hMR, hMX, hMW, hMB⟩,
    ⟨hRX, hRW, hRB⟩, ⟨hXW, hXB⟩, hWB⟩
  apply mkGridStructural _ _ _ (fusedLayernormTriton_alg_ok ..)
  · intro idx
    have hpidLt : idx.toPids 0 < S := gridIndex1D_pid0_lt idx
    dsimp only [VeriTile.Bench.Repairs.FusedLayernormTriton.Kernels.kernel,
      VeriTile.Bench.Repairs.FusedLayernormTriton.Pasted.originalKernel,
      ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
      ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
      ComputeOp.toAlgorithm?, Except.bind, Kernel.body]
    step_opaque_noload -- xnumel
    step_opaque_noload -- rnumel
    -- zero
    apply StmtsStruct.assign_exact (v := Tile.scalar (0 : Int))
    · simp only [evalOp, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Int.ofNat_eq_natCast, Nat.cast_zero]
    · solve_safeAt_noload
    step_opaque_noload -- step
    -- xoffset = program_id(0).to(int64) * 1
    apply StmtsStruct.assign_exact (v := Tile.scalar (idx.toPids 0 : Int))
    · simp only [evalOp, BlockState.setReg_pids, BlockState.withGridIndex, BlockState.withPids,
        BlockState.withNumPids, Option.bind_eq_bind, Option.bind_some, Tile.bop, Tile.scalar,
        NumericDType.mul, NumericDType.int, Broadcast.leftIndex, Broadcast.rightIndex,
        Int.ofNat_eq_natCast, Int.mul_one]
    · solve_safeAt_noload
    -- xindex = xoffset + expandDim 1 (arange 1).to(int64)
    apply StmtsStruct.assign_exact (v := (⟨fun _ => (idx.toPids 0 : Int)⟩ : Tile .int [1, 1]))
    · simp only [evalOp, evalOp_expandDim_arange_1, BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some]
      apply congrArg some; apply tile_eq_of_data; rintro ⟨i0, j0, ⟨⟩⟩
      have hi0 : i0 = ⟨0, Nat.zero_lt_one⟩ := Fin.eq_zero i0
      subst hi0
      simp only [Tile.bop, Tile.scalar, Tile.expandDim_data, TileShape.dropInsertedIndex,
        Tile.vec, NumericDType.add, NumericDType.int, Broadcast.leftIndex, Broadcast.rightIndex,
        Int.ofNat_eq_natCast, Nat.cast_zero, Int.add_zero]
    · solve_safeAt_noload
    step_opaque_noload -- xmask
    -- rbase = expandDim 0 (arange B).to(int64)
    apply StmtsStruct.assign_exact (v := (⟨fun i => (i.2.1.val : Int)⟩ : Tile .int [1, B]))
    · simp only [evalOp, evalOp_expandDim_arange_0, Option.bind_eq_bind, Option.bind_some]
      apply congrArg some; apply tile_eq_of_data; rintro ⟨i0, j, ⟨⟩⟩
      simp only [Tile.expandDim_data, TileShape.dropInsertedIndex, Tile.vec, Int.ofNat_eq_natCast]
    · solve_safeAt_noload
    -- x0 = xindex
    apply StmtsStruct.assign_exact (v := (⟨fun _ => (idx.toPids 0 : Int)⟩ : Tile .int [1, 1]))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
        BlockState.setReg_same]
    · solve_safeAt_noload
    step_opaque_noload -- tmp3_mean
    step_opaque_noload -- tmp3_m2
    step_opaque_noload -- tmp3_weight
    -- Loop 1: for roffset in range(zero, rnumel, step)
    apply StmtsStruct.forRangeInt_cons (sv := Tile.scalar (0 : Int)) (ev := Tile.scalar (D : Int))
      (stv := Tile.scalar B)
      (P := fun cur u =>
        (0 : Int) ≤ cur ∧
        u.regs .int [] "zero" = some (Tile.scalar (0 : Int)) ∧
        u.regs .int [1, B] "rbase" = some ⟨fun i => (i.2.1.val : Int)⟩ ∧
        u.regs .int [1, 1] "x0" = some ⟨fun _ => (idx.toPids 0 : Int)⟩ ∧
        HasReg u .real [1, B] "tmp3_mean" ∧
        HasReg u .real [1, B] "tmp3_m2" ∧
        HasReg u .real [1, B] "tmp3_weight")
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
        BlockState.setReg_same]
    · solve_safeAt_noload
    · simp only [evalOp, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Int.ofNat_eq_natCast]
    · solve_safeAt_noload
    · simp only [evalOp]
    · solve_safeAt_noload
    · exact Nat.ne_of_gt hB
    · refine ⟨le_refl 0, ?_, ?_, ?_, by solve_hasReg, by solve_hasReg, by solve_hasReg⟩ <;>
        simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same]
    · intro cur u _ ⟨hcurNN, hzero, hrbase, hx0, htm, htm2, htw⟩
      -- rindex = roffset + rbase
      apply StmtsStruct.assign_exact (v := (⟨fun i => cur + (i.2.1.val : Int)⟩ : Tile .int [1, B]))
      · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
          BlockState.setReg_same, hrbase, Option.bind_eq_bind, Option.bind_some]
        apply congrArg some; apply tile_eq_of_data; rintro ⟨i0, j, ⟨⟩⟩
        simp only [Tile.bop, Tile.scalar, NumericDType.add, NumericDType.int,
          Broadcast.leftIndex, Broadcast.rightIndex]
      · solve_safeAt_noload
      -- rmask = rindex < D
      apply StmtsStruct.assign_exact (v := (⟨fun i => decide (cur + (i.2.1.val : Int) < (D : Int))⟩ : Tile .bool [1, B]))
      · simp only [evalOp, BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some]
        apply congrArg some; apply tile_eq_of_data; rintro ⟨i0, j, ⟨⟩⟩
        simp only [Tile.cop, Tile.scalar, ComparableDType.lt, Broadcast.leftIndex,
          Broadcast.rightIndex, Int.ofNat_eq_natCast]
        rfl
      · solve_safeAt_noload
      -- r1 = rindex
      apply StmtsStruct.assign_exact (v := (⟨fun i => cur + (i.2.1.val : Int)⟩ : Tile .int [1, B]))
      · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
          BlockState.setReg_same]
      · solve_safeAt_noload
      -- __veritile_load_0 (X)
      apply StmtsStruct.assign_opaque
      · have : HasReg u .int [1, 1] "x0" := ⟨_, hx0⟩
        solve_hasEval
      · apply op_safeAt_load_region_mask (by solve_safeAt_noload) (by solve_safeAt_noload)
        intro offs hoffs i hact
        obtain ⟨masks, hmasks, hmi⟩ := hact
        simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
          BlockState.setReg_same, hx0, Option.bind_eq_bind, Option.bind_some] at hoffs hmasks
        cases hoffs; cases hmasks
        rcases i with ⟨i0, j, ⟨⟩⟩
        simp only [decide_eq_true_eq] at hmi
        simp only [Tile.bop, Tile.scalar, NumericDType.add, NumericDType.mul, NumericDType.int,
          Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast, region_cast_self,
          welfordNormBounds, hYX.symm, hMX.symm, hRX.symm, ↓reduceIte]
        have hcolLt : (cur + (j.val : Int)).toNat < D := by omega
        rw [int_add_mul_nat_toNat (by omega)]
        exact row_col_lt_mul hpidLt hcolLt
      intro _
      step_opaque_noload -- tmp0
      step_opaque_noload -- tmp1
      step_opaque_noload -- tmp2
      -- if roffset == 0: ... else: ...
      apply StmtsStruct.ifThenElse_join (vc := Tile.scalar (decide (cur = 0)))
        (Inv := fun u' =>
          u'.regs .int [] "zero" = some (Tile.scalar (0 : Int)) ∧
          u'.regs .int [1, B] "rbase" = some ⟨fun i => (i.2.1.val : Int)⟩ ∧
          u'.regs .int [1, 1] "x0" = some ⟨fun _ => (idx.toPids 0 : Int)⟩ ∧
          HasReg u' .bool [1, B] "rmask" ∧
          HasReg u' .real [1, B] "tmp3_mean" ∧
          HasReg u' .real [1, B] "tmp3_m2" ∧
          HasReg u' .real [1, B] "tmp3_weight" ∧
          HasReg u' .real [1, B] "tmp3_mean_next" ∧
          HasReg u' .real [1, B] "tmp3_m2_next" ∧
          HasReg u' .real [1, B] "tmp3_weight_next")
      · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
          BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some, Tile.cop, Tile.scalar,
          ComparableDType.eq, Broadcast.leftIndex, Broadcast.rightIndex]
        rfl
      · solve_safeAt_noload
      · intro _
        step_opaque_noload -- tmp3_weight_next
        step_opaque_noload -- tmp3_mean_next
        step_opaque_noload -- tmp3_m2_next
        apply StmtsStruct.nil
        refine ⟨?_, ?_, ?_, by solve_hasReg, by solve_hasReg, by solve_hasReg, by solve_hasReg,
          by solve_hasReg, by solve_hasReg, by solve_hasReg⟩ <;>
          simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
            hzero, hrbase, hx0]
      · intro _
        step_opaque_noload -- tmp3_weight_next
        step_opaque_noload -- tmp3_mean_next
        step_opaque_noload -- tmp3_m2_next
        apply StmtsStruct.nil
        refine ⟨?_, ?_, ?_, by solve_hasReg, by solve_hasReg, by solve_hasReg, by solve_hasReg,
          by solve_hasReg, by solve_hasReg, by solve_hasReg⟩ <;>
          simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
            hzero, hrbase, hx0]
      · intro u' ⟨hzero', hrbase', hx0', hrmask', htm', htm2', htw', htmn', htm2n', htwn'⟩ _ _ _
        step_opaque_noload -- tmp3_mean
        step_opaque_noload -- tmp3_m2
        step_opaque_noload -- tmp3_weight
        apply StmtsStruct.nil
        refine ⟨by simp only [Tile.scalar]; omega, ?_, ?_, ?_,
          by solve_hasReg, by solve_hasReg, by solve_hasReg⟩ <;>
          simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
            hzero', hrbase', hx0']
    · intro _ u1 _ ⟨_, hzero1, hrbase1, hx0_1, htm1, htm2_1, htw1⟩ _ _ _
      -- if true: tmp3_tmp, tmp4_tmp, tmp5_tmp := WelfordSource.expressions ...
      apply StmtsStruct.ifThen_constBool
        (Inv := fun u =>
          u.regs .int [] "zero" = some (Tile.scalar (0 : Int)) ∧
          u.regs .int [1, B] "rbase" = some ⟨fun i => (i.2.1.val : Int)⟩ ∧
          u.regs .int [1, 1] "x0" = some ⟨fun _ => (idx.toPids 0 : Int)⟩ ∧
          HasReg u .real [1] "tmp3_tmp" ∧
          HasReg u .real [1] "tmp4_tmp" ∧
          HasReg u .real [1] "tmp5_tmp")
      · intro _
        have hwelEval := welford_expr_hasEval
          (.ref .real [1, B] "tmp3_mean") (.ref .real [1, B] "tmp3_m2") (.ref .real [1, B] "tmp3_weight")
          u1 (hasEval_ref htm1) (hasEval_ref htm2_1) (hasEval_ref htw1)
          (VeriTile.Bench.Repairs.FusedLayernormTriton.Kernels.sourceTree tree)
        have hwelSafe := welford_expr_safeAt (welfordNormBounds X W Bias Y Mean Rstd S D)
          (.ref .real [1, B] "tmp3_mean") (.ref .real [1, B] "tmp3_m2") (.ref .real [1, B] "tmp3_weight")
          u1 (safeAt_ref _ _ _ _ _) (safeAt_ref _ _ _ _ _) (safeAt_ref _ _ _ _ _)
          (VeriTile.Bench.Repairs.FusedLayernormTriton.Kernels.sourceTree tree)
        -- tmp3_tmp
        apply StmtsStruct.assign_opaque
        · exact hasEval_full [1] hwelEval.1
        · exact safeAt_full hwelSafe.1
        intro _
        -- tmp4_tmp
        apply StmtsStruct.assign_opaque
        · exact hasEval_full [1] (welford_expr_hasEval
            (.ref .real [1, B] "tmp3_mean") (.ref .real [1, B] "tmp3_m2") (.ref .real [1, B] "tmp3_weight")
            _ (by apply hasEval_ref; solve_hasReg) (by apply hasEval_ref; solve_hasReg) (by apply hasEval_ref; solve_hasReg)
            (VeriTile.Bench.Repairs.FusedLayernormTriton.Kernels.sourceTree tree)).2.1
        · exact safeAt_full (welford_expr_safeAt (welfordNormBounds X W Bias Y Mean Rstd S D)
            (.ref .real [1, B] "tmp3_mean") (.ref .real [1, B] "tmp3_m2") (.ref .real [1, B] "tmp3_weight")
            _ (safeAt_ref _ _ _ _ _) (safeAt_ref _ _ _ _ _) (safeAt_ref _ _ _ _ _)
            (VeriTile.Bench.Repairs.FusedLayernormTriton.Kernels.sourceTree tree)).2.1
        intro _
        -- tmp5_tmp
        apply StmtsStruct.assign_opaque
        · exact hasEval_full [1] (welford_expr_hasEval
            (.ref .real [1, B] "tmp3_mean") (.ref .real [1, B] "tmp3_m2") (.ref .real [1, B] "tmp3_weight")
            _ (by apply hasEval_ref; solve_hasReg) (by apply hasEval_ref; solve_hasReg) (by apply hasEval_ref; solve_hasReg)
            (VeriTile.Bench.Repairs.FusedLayernormTriton.Kernels.sourceTree tree)).2.2
        · exact safeAt_full (welford_expr_safeAt (welfordNormBounds X W Bias Y Mean Rstd S D)
            (.ref .real [1, B] "tmp3_mean") (.ref .real [1, B] "tmp3_m2") (.ref .real [1, B] "tmp3_weight")
            _ (safeAt_ref _ _ _ _ _) (safeAt_ref _ _ _ _ _) (safeAt_ref _ _ _ _ _)
            (VeriTile.Bench.Repairs.FusedLayernormTriton.Kernels.sourceTree tree)).2.2
        intro _
        apply StmtsStruct.nil
        refine ⟨?_, ?_, ?_, by solve_hasReg, by solve_hasReg, by solve_hasReg⟩ <;>
          simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
            hzero1, hrbase1, hx0_1]
      · intro h; cases h
      · intro u2 ⟨hzero2, hrbase2, hx0_2, ht3t, ht4t, ht5t⟩ _ _ _
        step_opaque_noload -- tmp3
        step_opaque_noload -- tmp4
        step_opaque_noload -- tmp5
        -- tl.store(Mean + x0, tmp3, None)
        apply StmtsStruct.store_region_none (offs := (⟨fun _ => idx.toPids 0⟩ : Tile .nat [1, 1]))
        · solve_hasEval
        · solve_safeAt_noload
        · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
            hx0_2, Option.bind_eq_bind, Option.bind_some, Int.toNat_natCast]
        · solve_safeAt_noload
        · intro _; exact Or.inl (by simp only [region_cast_self])
        · intro _; simp only [region_cast_self, welfordNormBounds, hYM.symm, ↓reduceIte]; exact hpidLt
        · intro u3 hregs3 _ _ _
          have hzero3 : u3.regs .int [] "zero" = some (Tile.scalar (0 : Int)) := by
            rw [hregs3]; simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hzero2]
          have hrbase3 : u3.regs .int [1, B] "rbase" = some ⟨fun i => (i.2.1.val : Int)⟩ := by
            rw [hregs3]; simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hrbase2]
          have hx0_3 : u3.regs .int [1, 1] "x0" = some ⟨fun _ => (idx.toPids 0 : Int)⟩ := by
            rw [hregs3]; simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hx0_2]
          have htmp3_3 : HasReg u3 .real [1, 1] "tmp3" := by rw [HasReg, hregs3]; solve_hasReg
          have htmp4_3 : HasReg u3 .real [1, 1] "tmp4" := by rw [HasReg, hregs3]; solve_hasReg
          step_opaque_noload -- tmp6
          step_opaque_noload -- tmp7
          step_opaque_noload -- tmp8
          step_opaque_noload -- tmp9
          step_opaque_noload -- tmp10
          apply StmtsStruct.debug_barrier
          -- tl.store(Rstd + x0, tmp10, None)
          apply StmtsStruct.store_region_none (offs := (⟨fun _ => idx.toPids 0⟩ : Tile .nat [1, 1]))
          · solve_hasEval
          · solve_safeAt_noload
          · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
              hx0_3, Option.bind_eq_bind, Option.bind_some, Int.toNat_natCast]
          · solve_safeAt_noload
          · intro _; exact Or.inr (Or.inl (by simp only [region_cast_self]))
          · intro _; simp only [region_cast_self, welfordNormBounds, hYR.symm, hMR.symm, ↓reduceIte]; exact hpidLt
          · intro u4 hregs4 _ _ _
            have hzero4 : u4.regs .int [] "zero" = some (Tile.scalar (0 : Int)) := by
              rw [hregs4]; simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hzero3]
            have hrbase4 : u4.regs .int [1, B] "rbase" = some ⟨fun i => (i.2.1.val : Int)⟩ := by
              rw [hregs4]; simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hrbase3]
            have hx0_4 : u4.regs .int [1, 1] "x0" = some ⟨fun _ => (idx.toPids 0 : Int)⟩ := by
              rw [hregs4]; simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hx0_3]
            have htmp3_4 : HasReg u4 .real [1, 1] "tmp3" := by rw [HasReg, hregs4]; solve_hasReg
            have htmp10_4 : HasReg u4 .real [1, 1] "tmp10" := by rw [HasReg, hregs4]; solve_hasReg
            -- Loop 2: for roffset in range(zero, rnumel, step)
            apply StmtsStruct.forRangeInt_cons (sv := Tile.scalar (0 : Int)) (ev := Tile.scalar (D : Int))
              (stv := Tile.scalar B)
              (P := fun cur u =>
                (0 : Int) ≤ cur ∧
                u.regs .int [1, B] "rbase" = some ⟨fun i => (i.2.1.val : Int)⟩ ∧
                u.regs .int [1, 1] "x0" = some ⟨fun _ => (idx.toPids 0 : Int)⟩ ∧
                HasReg u .real [1, 1] "tmp3" ∧
                HasReg u .real [1, 1] "tmp10")
            · simp only [evalOp, hzero4]
            · solve_safeAt_noload
            · simp only [evalOp, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Int.ofNat_eq_natCast]
            · solve_safeAt_noload
            · simp only [evalOp]
            · solve_safeAt_noload
            · exact Nat.ne_of_gt hB
            · exact ⟨le_refl 0, hrbase4, hx0_4, htmp3_4, htmp10_4⟩
            · intro cur u _ ⟨hcurNN, hrbase, hx0, htmp3, htmp10⟩
              apply StmtsStruct.assign_exact (v := (⟨fun i => cur + (i.2.1.val : Int)⟩ : Tile .int [1, B]))
              · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                  BlockState.setReg_same, hrbase, Option.bind_eq_bind, Option.bind_some]
                apply congrArg some; apply tile_eq_of_data; rintro ⟨i0, j, ⟨⟩⟩
                simp only [Tile.bop, Tile.scalar, NumericDType.add, NumericDType.int,
                  Broadcast.leftIndex, Broadcast.rightIndex]
              · solve_safeAt_noload
              apply StmtsStruct.assign_exact (v := (⟨fun i => decide (cur + (i.2.1.val : Int) < (D : Int))⟩ : Tile .bool [1, B]))
              · simp only [evalOp, BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some]
                apply congrArg some; apply tile_eq_of_data; rintro ⟨i0, j, ⟨⟩⟩
                simp only [Tile.cop, Tile.scalar, ComparableDType.lt, Broadcast.leftIndex,
                  Broadcast.rightIndex, Int.ofNat_eq_natCast]
                rfl
              · solve_safeAt_noload
              apply StmtsStruct.assign_exact (v := (⟨fun i => cur + (i.2.1.val : Int)⟩ : Tile .int [1, B]))
              · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                  BlockState.setReg_same]
              · solve_safeAt_noload
              -- __veritile_load_1 (X)
              apply StmtsStruct.assign_opaque
              · have : HasReg u .int [1, 1] "x0" := ⟨_, hx0⟩
                solve_hasEval
              · apply op_safeAt_load_region_mask (by solve_safeAt_noload) (by solve_safeAt_noload)
                intro offs hoffs i hact
                obtain ⟨masks, hmasks, hmi⟩ := hact
                simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                  BlockState.setReg_same, hx0, Option.bind_eq_bind, Option.bind_some] at hoffs hmasks
                cases hoffs; cases hmasks
                rcases i with ⟨i0, j, ⟨⟩⟩
                simp only [decide_eq_true_eq] at hmi
                simp only [Tile.bop, Tile.scalar, NumericDType.add, NumericDType.mul, NumericDType.int,
                  Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast, region_cast_self,
                  welfordNormBounds, hYX.symm, hMX.symm, hRX.symm, ↓reduceIte]
                have hcolLt : (cur + (j.val : Int)).toNat < D := by omega
                rw [int_add_mul_nat_toNat (by omega)]
                exact row_col_lt_mul hpidLt hcolLt
              intro _
              step_opaque_noload -- tmp11
              -- __veritile_load_2 (W)
              apply StmtsStruct.assign_opaque
              · solve_hasEval
              · apply op_safeAt_load_region_mask (by solve_safeAt_noload) (by solve_safeAt_noload)
                intro offs hoffs i hact
                obtain ⟨masks, hmasks, hmi⟩ := hact
                simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                  BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some] at hoffs hmasks
                cases hoffs; cases hmasks
                rcases i with ⟨i0, j, ⟨⟩⟩
                simp only [decide_eq_true_eq] at hmi
                simp only [region_cast_self, welfordNormBounds, hYW.symm, hMW.symm, hRW.symm, hXW.symm, ↓reduceIte]
                exact (by omega : (cur + (j.val : Int)).toNat < D)
              intro _
              step_opaque_noload -- tmp15
              -- __veritile_load_3 (Bias)
              apply StmtsStruct.assign_opaque
              · solve_hasEval
              · apply op_safeAt_load_region_mask (by solve_safeAt_noload) (by solve_safeAt_noload)
                intro offs hoffs i hact
                obtain ⟨masks, hmasks, hmi⟩ := hact
                simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                  BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some] at hoffs hmasks
                cases hoffs; cases hmasks
                rcases i with ⟨i0, j, ⟨⟩⟩
                simp only [decide_eq_true_eq] at hmi
                simp only [region_cast_self, welfordNormBounds,
                  hYB.symm, hMB.symm, hRB.symm, hXB.symm, hWB.symm, ↓reduceIte]
                exact (by omega : (cur + (j.val : Int)).toNat < D)
              intro _
              step_opaque_noload -- tmp18
              step_opaque_noload -- tmp12
              step_opaque_noload -- tmp13
              step_opaque_noload -- tmp14
              step_opaque_noload -- tmp16
              step_opaque_noload -- tmp17
              step_opaque_noload -- tmp19
              step_opaque_noload -- tmp20
              step_opaque_noload -- tmp21
              -- tl.store(Y + (r1 + D * x0), tmp21, rmask)
              apply StmtsStruct.store_region_mask
                (offs := (⟨fun i => idx.toPids 0 * D + (cur + (i.2.1.val : Int)).toNat⟩ : Tile .nat [1, B]))
                (masks := (⟨fun i => decide (cur + (i.2.1.val : Int) < (D : Int))⟩ : Tile .bool [1, B]))
              · solve_hasEval
              · solve_safeAt_noload
              · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                  BlockState.setReg_same]
              · solve_safeAt_noload
              · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                  BlockState.setReg_same, hx0, Option.bind_eq_bind, Option.bind_some]
                apply congrArg some; apply tile_eq_of_data; rintro ⟨i0, j, ⟨⟩⟩
                simp only [Tile.bop, Tile.scalar, NumericDType.add, NumericDType.mul,
                  Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast]
                exact int_add_mul_nat_toNat (by omega) D (idx.toPids 0)
              · solve_safeAt_noload
              · rintro ⟨i0, j, ⟨⟩⟩ hmj
                simp only [decide_eq_true_eq] at hmj
                exact Or.inr (Or.inr ⟨by simp only [region_cast_cast], (cur + (j.val : Int)).toNat, by omega, rfl⟩)
              · rintro ⟨i0, j, ⟨⟩⟩ hmj
                simp only [decide_eq_true_eq] at hmj
                simp only [region_cast_cast, welfordNormBounds, ↓reduceIte]
                exact row_col_lt_mul hpidLt (by omega)
              · intro u5 hregs5 _ _ _
                apply StmtsStruct.nil
                refine ⟨by simp only [Tile.scalar]; omega, ?_, ?_,
                  by rw [HasReg, hregs5]; solve_hasReg, by rw [HasReg, hregs5]; solve_hasReg⟩ <;>
                  rw [hregs5] <;>
                  simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hrbase, hx0]
            · intro _ _ _ _ _ _ _
              exact StmtsStruct.nil trivial
  · intro i j hne ⟨reg, o⟩ h1 h2
    have hpidNe : i.toPids 0 ≠ j.toPids 0 := gridIndex1D_ne_pid0 hne
    rcases h1 with h1m | h1r | ⟨h1y, c1, hc1, ho1⟩ <;>
    rcases h2 with h2m | h2r | ⟨h2y, c2, hc2, ho2⟩
    · exact hpidNe (congrArg Prod.snd (h1m.symm.trans h2m))
    · exact hMR (congrArg Prod.fst (h1m.symm.trans h2r))
    · exact hYM (h2y.symm.trans (congrArg Prod.fst h1m))
    · exact hMR.symm (congrArg Prod.fst (h1r.symm.trans h2m))
    · exact hpidNe (congrArg Prod.snd (h1r.symm.trans h2r))
    · exact hYR (h2y.symm.trans (congrArg Prod.fst h1r))
    · exact hYM (h1y.symm.trans (congrArg Prod.fst h2m))
    · exact hYR (h1y.symm.trans (congrArg Prod.fst h2r))
    · exact hpidNe (row_col_injective hc1 hc2 (ho1.symm.trans ho2))

#axiomsClean fusedLayernormTriton_alg_ok
/--
info: Trust assumptions used by fusedLayernormTriton_alg_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions fusedLayernormTriton_alg_ok

#axiomsClean fusedLayernormTriton_structural
/--
info: Trust assumptions used by fusedLayernormTriton_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions fusedLayernormTriton_structural

/-! ## Section 11: Concrete Zero-Binder Structural Witnesses

Four closed, zero-binder concrete witnesses exercising ordinary grid launch
existence, masked/stride-padded exterior write-frame preservation, and
cross-program footprint disjointness across 1D and 2D LayerNorm/RMSNorm grids. -/

/-- Zero-binder initial state for concrete structural witnesses. -/
private def witnessInitState : BlockState :=
  { mem := fun _ _ => MemCell.of .real (some 0)
    regs := fun _ _ _ => none
    pids := fun _ => 0
    undef := fun _ _ => 0
    numPids := fun _ => 1 }

/-- Zero-binder initial state with `"eps"` scalar register bound (for `layernorm_fwd_triton`). -/
private def witnessInitStateEps : BlockState :=
  witnessInitState.setReg "eps" .real [] (Tile.scalar (some (1e-5 : ℝ)))

/-- Concrete `GridIndex` constructor for a 1D grid `⟨[M]⟩`. -/
private def mkIdx1D {M : Nat} (r : Nat) (hr : r < M) : GridIndex ⟨[M]⟩ :=
  fun ax =>
    let hax : ax.val < 1 := ax.isLt
    ⟨r, by
      have h0 : ax.val = 0 := by omega
      simpa only [Grid.dim, h0] using hr⟩

/-- Concrete `GridIndex` constructor for a 2D grid `⟨[S, H]⟩`. -/
private def mkIdx2D {S H : Nat} (r h : Nat) (hr : r < S) (hh : h < H) : GridIndex ⟨[S, H]⟩ :=
  fun ax =>
    if h0 : ax.val = 0 then
      ⟨r, by simpa only [Grid.dim, h0] using hr⟩
    else
      ⟨h, by
        have hax : ax.val < 2 := ax.isLt
        have h1 : ax.val = 1 := by omega
        simpa only [Grid.dim, h1] using hh⟩

/-- Concrete zero-binder witness 1 (`rms_norm_triton`, 2 rows, `N = 3`, `B = 4`, row stride `4`):
    proves ordinary grid launch existence, masked tail-cell preservation at `("Y", 3)` and `("Y", 7)`
    plus untouched input `("X", 0)`, and cross-program disjointness between rows `0` and `1`. -/
theorem witness_rmsNormTriton_2x4 :
    (∃ F : BlockState,
      Nonempty (Kernel.GridLaunchedOrdinary
        (VeriTile.Bench.TritonBenchG.RmsNormTriton.kernel "Y" "X" "W" 4 1 4 1 3 (1e-5 : ℝ) 4).toAlgKernel
        ⟨[2]⟩ witnessInitState F) ∧
      F.mem "Y" 3 = witnessInitState.mem "Y" 3 ∧
      F.mem "Y" 7 = witnessInitState.mem "Y" 7 ∧
      F.mem "X" 0 = witnessInitState.mem "X" 0) ∧
    WriteFootprint.disjoint
      (rmsNormTritonWrites "Y" 4 1 3 4 (mkIdx1D (M := 2) 0 (by decide)))
      (rmsNormTritonWrites "Y" 4 1 3 4 (mkIdx1D (M := 2) 1 (by decide))) := by
  have hS := rmsNormTriton_structural "Y" "X" "W"
    (by decide) (by decide) (by decide) (M := 2) (yr := 4) (yc := 1) (xr := 4) (xc := 1)
    (N := 3) (B := 4) (1e-5 : ℝ) (by decide) (by decide) (by decide) (by decide) witnessInitState
  obtain ⟨F, hL, hFrame⟩ := hS.launch_and_frame
  refine ⟨⟨F, hL, ?_, ?_, ?_⟩, hS.writes_disjoint _ _ (by
    intro heq
    have h0 := congrFun heq ⟨0, by decide⟩
    simp only [mkIdx1D, Fin.mk.injEq] at h0
    omega)⟩
  · apply hFrame
    intro idx ⟨_, c, hc, ho⟩
    have hpid : idx.toPids 0 < 2 := gridIndex1D_pid0_lt idx
    omega
  · apply hFrame
    intro idx ⟨_, c, hc, ho⟩
    have hpid : idx.toPids 0 < 2 := gridIndex1D_pid0_lt idx
    omega
  · apply hFrame
    intro idx ⟨hYX, _⟩
    exact (by decide : ("X" : RegionName) ≠ "Y") hYX

/-- Concrete zero-binder witness 2 (`fast_layernorm`, 2 rows, `N = 3`, `B = 4`, `hasBias = true`):
    proves ordinary grid launch existence, exterior cell preservation at `("Y", 6)`, `("mu", 2)`,
    and untouched input `("X", 0)`, plus cross-program disjointness between rows `0` and `1`. -/
theorem witness_fastLayernorm_2x4 :
    (∃ F : BlockState,
      Nonempty (Kernel.GridLaunchedOrdinary
        (VeriTile.Bench.Repairs.FastLayernorm.forwardKernel "Y" "X" "W" "b" "r" "mu" 3 4 (1e-5 : ℝ) Bool.true).toAlgKernel
        ⟨[2]⟩ witnessInitState F) ∧
      F.mem "Y" 6 = witnessInitState.mem "Y" 6 ∧
      F.mem "mu" 2 = witnessInitState.mem "mu" 2 ∧
      F.mem "X" 0 = witnessInitState.mem "X" 0) ∧
    WriteFootprint.disjoint
      (fastLayernormWrites "Y" "r" "mu" 3 4 (mkIdx1D (M := 2) 0 (by decide)))
      (fastLayernormWrites "Y" "r" "mu" 3 4 (mkIdx1D (M := 2) 1 (by decide))) := by
  have hS := fastLayernorm_forward_structural "Y" "X" "W" "b" "r" "mu"
    (by decide) (by decide) (by decide) (by decide) (by decide)
    (by decide) (by decide) (by decide) (by decide)
    (by decide) (by decide) (by decide)
    (by decide) (by decide) (by decide)
    (M := 2) (N := 3) (B := 4) (1e-5 : ℝ) Bool.true witnessInitState
  obtain ⟨F, hL, hFrame⟩ := hS.launch_and_frame
  refine ⟨⟨F, hL, ?_, ?_, ?_⟩, hS.writes_disjoint _ _ (by
    intro heq
    have h0 := congrFun heq ⟨0, by decide⟩
    simp only [mkIdx1D, Fin.mk.injEq] at h0
    omega)⟩
  · apply hFrame
    intro idx h
    rcases h with h1 | h2 | ⟨_, c, hc, ho⟩
    · exact (by decide : ("Y" : RegionName) ≠ "r") (congrArg Prod.fst h1)
    · exact (by decide : ("Y" : RegionName) ≠ "mu") (congrArg Prod.fst h2)
    · have hpid : idx.toPids 0 < 2 := gridIndex1D_pid0_lt idx
      omega
  · apply hFrame
    intro idx h
    rcases h with h1 | h2 | ⟨h3, _⟩
    · exact (by decide : ("mu" : RegionName) ≠ "r") (congrArg Prod.fst h1)
    · have hpid : idx.toPids 0 < 2 := gridIndex1D_pid0_lt idx
      have := congrArg Prod.snd h2
      omega
    · exact (by decide : ("mu" : RegionName) ≠ "Y") h3
  · apply hFrame
    intro idx h
    rcases h with h1 | h2 | ⟨h3, _⟩
    · exact (by decide : ("X" : RegionName) ≠ "r") (congrArg Prod.fst h1)
    · exact (by decide : ("X" : RegionName) ≠ "mu") (congrArg Prod.fst h2)
    · exact (by decide : ("X" : RegionName) ≠ "Y") h3

/-- Concrete zero-binder witness 3 (`layer_norm_triton` multi-chunk loop, 2 rows, `N = 6`, `stride = 8`, `BLOCK_SIZE = 4`):
    proves ordinary grid launch existence, stride-padding preservation at `("Y", 6)` and `("Y", 14)`
    plus `("Mean", 2)`, and cross-program disjointness between rows `0` and `1`. -/
theorem witness_layerNormTriton_2x6 :
    (∃ F : BlockState,
      Nonempty (Kernel.GridLaunchedOrdinary
        (VeriTile.Bench.Repairs.LayerNormTriton.forwardKernel "X" "Y" "W" "B" "Mean" "Rstd" 8 6 4 (1e-5 : ℝ)).toAlgKernel
        ⟨[2]⟩ witnessInitState F) ∧
      F.mem "Y" 6 = witnessInitState.mem "Y" 6 ∧
      F.mem "Y" 14 = witnessInitState.mem "Y" 14 ∧
      F.mem "Mean" 2 = witnessInitState.mem "Mean" 2) ∧
    WriteFootprint.disjoint
      (layerNormTritonFwdWrites "Y" "Mean" "Rstd" 8 6 (mkIdx1D (M := 2) 0 (by decide)))
      (layerNormTritonFwdWrites "Y" "Mean" "Rstd" 8 6 (mkIdx1D (M := 2) 1 (by decide))) := by
  have hS := layerNormTriton_forward_structural "X" "Y" "W" "B" "Mean" "Rstd"
    (by decide) (M := 2) (stride := 8) (N := 6) (BLOCK_SIZE := 4) (1e-5 : ℝ)
    (by decide) (by decide) witnessInitState
  obtain ⟨F, hL, hFrame⟩ := hS.launch_and_frame
  refine ⟨⟨F, hL, ?_, ?_, ?_⟩, hS.writes_disjoint _ _ (by
    intro heq
    have h0 := congrFun heq ⟨0, by decide⟩
    simp only [mkIdx1D, Fin.mk.injEq] at h0
    omega)⟩
  · apply hFrame
    intro idx h
    rcases h with h1 | h2 | ⟨_, c, hc, ho⟩
    · exact (by decide : ("Y" : RegionName) ≠ "Mean") (congrArg Prod.fst h1)
    · exact (by decide : ("Y" : RegionName) ≠ "Rstd") (congrArg Prod.fst h2)
    · have hpid : idx.toPids 0 < 2 := gridIndex1D_pid0_lt idx
      omega
  · apply hFrame
    intro idx h
    rcases h with h1 | h2 | ⟨_, c, hc, ho⟩
    · exact (by decide : ("Y" : RegionName) ≠ "Mean") (congrArg Prod.fst h1)
    · exact (by decide : ("Y" : RegionName) ≠ "Rstd") (congrArg Prod.fst h2)
    · have hpid : idx.toPids 0 < 2 := gridIndex1D_pid0_lt idx
      omega
  · apply hFrame
    intro idx h
    rcases h with h1 | h2 | ⟨h3, _⟩
    · have hpid : idx.toPids 0 < 2 := gridIndex1D_pid0_lt idx
      have := congrArg Prod.snd h1
      omega
    · exact (by decide : ("Mean" : RegionName) ≠ "Rstd") (congrArg Prod.fst h2)
    · exact (by decide : ("Mean" : RegionName) ≠ "Y") h3

/-- Concrete zero-binder witness 4 (`layernorm_fwd_triton`, 2D grid `⟨[2, 2]⟩`, `N = 3`, `block = 2`,
    head stride `4`, seq stride `8`): proves ordinary 2D grid launch existence, head-padding cell
    preservation at `("Y", 3)` and `("Y", 15)` plus untouched `("X", 0)`, and 2D cross-program
    disjointness between `(0, 0)` and `(0, 1)` as well as `(0, 1)` and `(1, 0)`. -/
theorem witness_layernormFwdTriton_2x2x3 :
    let p : VeriTile.Bench.Repairs.LayernormFwdTriton.Source.Parameters :=
      ⟨"X", "W", "Y", 8, 4, 1, 8, 4, 1, 4, 1, 3, 2⟩
    (∃ F : BlockState,
      Nonempty (Kernel.GridLaunchedOrdinary
        (VeriTile.Bench.Repairs.LayernormFwdTriton.Source.kernel p).toAlgKernel
        ⟨[2, 2]⟩ witnessInitStateEps F) ∧
      F.mem "Y" 3 = witnessInitStateEps.mem "Y" 3 ∧
      F.mem "Y" 15 = witnessInitStateEps.mem "Y" 15 ∧
      F.mem "X" 0 = witnessInitStateEps.mem "X" 0) ∧
    WriteFootprint.disjoint
      (layernormFwdTritonWrites p (mkIdx2D (S := 2) (H := 2) 0 0 (by decide) (by decide)))
      (layernormFwdTritonWrites p (mkIdx2D (S := 2) (H := 2) 0 1 (by decide) (by decide))) ∧
    WriteFootprint.disjoint
      (layernormFwdTritonWrites p (mkIdx2D (S := 2) (H := 2) 0 1 (by decide) (by decide)))
      (layernormFwdTritonWrites p (mkIdx2D (S := 2) (H := 2) 1 0 (by decide) (by decide))) := by
  intro p
  have heps : HasReg witnessInitStateEps .real [] "eps" := by
    exact ⟨Tile.scalar (some (1e-5 : ℝ)), BlockState.setReg_same _ _ _ _ _⟩
  have hS := layernormFwdTriton_structural p
    (by decide) (by decide) (by decide) (SeqLen := 2) (Heads := 2)
    (by decide) (by decide) (by decide) (by decide)
    (by decide) (by decide) (by decide) (by decide) (by decide)
    witnessInitStateEps heps
  obtain ⟨F, hL, hFrame⟩ := hS.launch_and_frame
  refine ⟨⟨F, hL, ?_, ?_, ?_⟩, hS.writes_disjoint _ _ (by
    intro heq
    have h1 := congrFun heq ⟨1, by decide⟩
    simp only [mkIdx2D, Nat.one_ne_zero, ↓reduceDIte, Fin.mk.injEq] at h1
    omega), hS.writes_disjoint _ _ (by
    intro heq
    have h0 := congrFun heq ⟨0, by decide⟩
    simp only [mkIdx2D, ↓reduceDIte, Fin.mk.injEq] at h0
    omega)⟩
  · apply hFrame
    intro idx ⟨_, c, hc, ho⟩
    have h0 : idx.toPids 0 < 2 := gridIndex2D_pid0_lt idx
    have h1 : idx.toPids 1 < 2 := gridIndex2D_pid1_lt idx
    dsimp only [p] at hc ho
    omega
  · apply hFrame
    intro idx ⟨_, c, hc, ho⟩
    have h0 : idx.toPids 0 < 2 := gridIndex2D_pid0_lt idx
    have h1 : idx.toPids 1 < 2 := gridIndex2D_pid1_lt idx
    dsimp only [p] at hc ho
    omega
  · apply hFrame
    intro idx ⟨hYX, _⟩
    exact (by decide : ("X" : RegionName) ≠ "Y") hYX

#axiomsClean witness_rmsNormTriton_2x4
/--
info: Trust assumptions used by witness_rmsNormTriton_2x4:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_rmsNormTriton_2x4

#axiomsClean witness_fastLayernorm_2x4
/--
info: Trust assumptions used by witness_fastLayernorm_2x4:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_fastLayernorm_2x4

#axiomsClean witness_layerNormTriton_2x6
/--
info: Trust assumptions used by witness_layerNormTriton_2x6:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_layerNormTriton_2x6

#axiomsClean witness_layernormFwdTriton_2x2x3
/--
info: Trust assumptions used by witness_layernormFwdTriton_2x2x3:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_layernormFwdTriton_2x2x3

end
end VeriTile.Bench.Equiv.Examples.StructuralNorm1
