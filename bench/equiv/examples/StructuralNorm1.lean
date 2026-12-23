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
- masked / in-bounds write frame (`∀ F, ... → F.mem r o = s.mem r o` outside active owned outputs), and
- per-program read-domain locality (`∀ m F₁ F₂, ... → F₂.mem r o = F₁.mem r o` on `writes idx`
  whenever `m` agrees with `s.mem` on `readDom idx`).

Zero floating-point value, rounding, NaN, or tie claims are made.
-/
namespace VeriTile.Bench.Equiv.Examples.StructuralNorm1

open VeriTile.Triton

noncomputable section

set_option maxRecDepth 32768
set_option maxHeartbeats 4000000

/-! ## Section 0: Shared Structural Contract and Symbolic Stepping Framework -/

/-- Purely structural (opaque-FP) whole-grid contract for a Triton `ComputeKernel`.
    Exposes the exact per-program owned output footprint `writes` and per-program
    input/reduction read domain `readDom` in the theorem statement.
    Makes zero floating-point value, rounding, NaN, or tie claims. -/
structure GridStructural (ck : ComputeKernel) (g : Grid) (s : BlockState)
    (writes readDom : GridIndex g → WriteFootprint) : Prop where
  /-- Exact algorithm-layer projection (`ComputeKernel.toAlgorithm?`). -/
  alg_ok : ck.toAlgorithm? = Except.ok ck.toAlgKernel
  /-- An ordinary disjoint-write whole-grid launch exists. -/
  launch_exists : ∃ F, Nonempty (Kernel.GridLaunchedOrdinary ck.toAlgKernel g s F)
  /-- Cross-program pairwise disjoint write footprints. -/
  writes_disjoint : ∀ i j : GridIndex g, i ≠ j → WriteFootprint.disjoint (writes i) (writes j)
  /-- Every ordinary launch preserves every cell outside the union of active owned outputs. -/
  frame : ∀ F, Kernel.GridLaunchedOrdinary ck.toAlgKernel g s F →
    ∀ r o, (∀ idx : GridIndex g, ¬ writes idx (r, o)) → F.mem r o = s.mem r o
  /-- Every ordinary launch's output in `writes idx` depends only on initial memory inside `readDom idx`. -/
  read_locality : ∀ m F₁ F₂,
    Kernel.GridLaunchedOrdinary ck.toAlgKernel g s F₁ →
    Kernel.GridLaunchedOrdinary ck.toAlgKernel g { s with mem := m } F₂ →
    ∀ idx : GridIndex g, (∀ r o, readDom idx (r, o) → m r o = s.mem r o) →
      ∀ r o, writes idx (r, o) → F₂.mem r o = F₁.mem r o

/-- Single-program structural contract: execution succeeds, writes stay inside `own`, and
    any alternative memory agreeing on `readDom` produces the identical final cell on `own`. -/
private def ProgramStructural (k : Kernel) (own readDom : WriteFootprint) (s : BlockState) : Prop :=
  ∃ F, exec k s = some F ∧
    BlockState.WriteWithin own s F ∧
    ∀ m, (∀ r o, readDom (r, o) → m r o = s.mem r o) →
      ∃ F', exec k { s with mem := m } = some F' ∧
        ∀ r o, own (r, o) → F'.mem r o = F.mem r o

/-- Master grid-lifting theorem: per-program `ProgramStructural` plus pairwise footprint
    disjointness yields the full whole-grid `GridStructural` contract. -/
private theorem GridStructural.ofProgram {ck : ComputeKernel} {g : Grid}
    {writes readDom : GridIndex g → WriteFootprint} {s : BlockState}
    (halg : ck.toAlgorithm? = Except.ok ck.toAlgKernel)
    (hProg : ∀ (st : BlockState) (idx : GridIndex g),
      st.regs = s.regs → st.undef = s.undef →
      ProgramStructural ck.toAlgKernel (writes idx) (readDom idx) (st.withGridIndex idx))
    (hDisj : ∀ idx₁ idx₂ : GridIndex g, idx₁ ≠ idx₂ →
      WriteFootprint.disjoint (writes idx₁) (writes idx₂)) :
    GridStructural ck g s writes readDom := by
  let k := ck.toAlgKernel
  have hBase : ∀ idx : GridIndex g, ProgramStructural k (writes idx) (readDom idx) (s.withGridIndex idx) :=
    fun idx => hProg s idx rfl rfl
  let frames : Kernel.GridFrames k g s := fun idx =>
    { final := (hBase idx).choose
      writes := writes idx
      h_exec := (hBase idx).choose_spec.1
      h_writeWithin := fun r o hnot =>
        (hBase idx).choose_spec.2.1 r o hnot }
  have hFramesDisj : Kernel.GridWritesDisjoint frames := hDisj
  have hObserve : ∀ (st : BlockState) (hregs : st.regs = s.regs) (hundef : st.undef = s.undef)
      (F : BlockState) (hL : Kernel.GridLaunchedOrdinary k g st F)
      (idx : GridIndex g) (r : RegionName) (o : Nat),
      writes idx (r, o) →
      F.mem r o = (hProg st idx hregs hundef).choose.mem r o := by
    intro st hregs hundef F hL idx r o hown
    have hExecIdx : exec k (st.withGridIndex idx) = some (hProg st idx hregs hundef).choose :=
      (hProg st idx hregs hundef).choose_spec.1
    have hEqFinal : (hL.frames idx).final = (hProg st idx hregs hundef).choose :=
      Option.some.inj ((hL.frames idx).h_exec.symm.trans hExecIdx)
    by_cases hw : (hL.frames idx).writes (r, o)
    · rw [hL.observeOrdinaryCell idx r o hw, hEqFinal]
    · have hInit : st.mem r o = (hProg st idx hregs hundef).choose.mem r o := by
        rw [← hEqFinal]
        exact (Kernel.execFrame_mem_eq_initial_of_not_writes idx (hL.frames idx) r o hw).symm
      by_cases hfp : Kernel.GridWriteFootprint hL.frames (r, o)
      · obtain ⟨j, hj⟩ := hfp
        have hji : j ≠ idx := fun heq => hw (heq ▸ hj)
        have hExecJ := (hProg st j hregs hundef).choose_spec.1
        have hFrameJ := (hProg st j hregs hundef).choose_spec.2.1
        have hEqJ : (hL.frames j).final = (hProg st j hregs hundef).choose :=
          Option.some.inj ((hL.frames j).h_exec.symm.trans hExecJ)
        have hNotOwnJ : ¬ writes j (r, o) := fun hownJ => hDisj j idx hji (r, o) hownJ hown
        rw [hL.observeOrdinaryCell j r o hj, hEqJ, ← hFrameJ r o hNotOwnJ, BlockState.withGridIndex_mem, hInit]
      · rw [hL.observeUnwrittenCell r o hfp, hInit]
  refine ⟨halg, ⟨Kernel.mergeFrames g s frames, ⟨⟨frames, hFramesDisj, rfl⟩⟩⟩, hDisj, ?_, ?_⟩
  · intro F hL r o hall
    by_cases hfp : Kernel.GridWriteFootprint hL.frames (r, o)
    · obtain ⟨j, hj⟩ := hfp
      have hExecJ := (hBase j).choose_spec.1
      have hFrameJ := (hBase j).choose_spec.2.1
      have hEqJ : (hL.frames j).final = (hBase j).choose :=
        Option.some.inj ((hL.frames j).h_exec.symm.trans hExecJ)
      rw [hL.observeOrdinaryCell j r o hj, hEqJ, ← hFrameJ r o (hall j), BlockState.withGridIndex_mem]
    · exact hL.observeUnwrittenCell r o hfp
  · intro m F₁ F₂ hL₁ hL₂ idx hAgree r o hown
    rw [hObserve { s with mem := m } rfl rfl F₂ hL₂ idx r o hown,
        hObserve s rfl rfl F₁ hL₁ idx r o hown]
    have hLoc := (hProg s idx rfl rfl).choose_spec.2.2 m (by simpa using hAgree)
    obtain ⟨F', hExec', hEq'⟩ := hLoc
    have hSameSt : ({ s with mem := m } : BlockState).withGridIndex idx =
        { s.withGridIndex idx with mem := m } := rfl
    have hExec2 : exec k ({ s.withGridIndex idx with mem := m }) =
        some (hProg { s with mem := m } idx rfl rfl).choose := by
      rw [← hSameSt]
      exact (hProg { s with mem := m } idx rfl rfl).choose_spec.1
    have hF' : (hProg { s with mem := m } idx rfl rfl).choose = F' :=
      Option.some.inj (hExec2.symm.trans hExec')
    rw [hF']
    exact hEq' r o hown

/-! ### Compositional per-program read/write structural stepping (`StmtsStruct`) -/

/-- An expression evaluates to some tile in state `s` (payload kept opaque). -/
private abbrev HasEval {d : TileDType} {sh : TileShape} (e : Op d sh) (s : BlockState) : Prop :=
  ∃ v, evalOp e s = some v

/-- A register holds some tile in state `s` (payload kept opaque). -/
private abbrev HasReg (s : BlockState) (d : TileDType) (sh : TileShape) (nm : RegName) : Prop :=
  ∃ v, s.regs d sh nm = some v

/-- Expression `e` depends only on memory cells inside `R` (plus regs/pids/numPids/undef). -/
private def _root_.VeriTile.Triton.Op.ReadsWithin (R : WriteFootprint) {d : TileDType} {sh : TileShape}
    (e : Op d sh) (s : BlockState) : Prop :=
  ∀ s₂ : BlockState, s.AgreeOn (fun r o => R (r, o)) s₂ → evalOp e s₂ = evalOp e s

private theorem agreeOn_mono {P Q : RegionName → Nat → Prop} {s₁ s₂ : BlockState}
    (h : ∀ a : RegionName × Nat, P a.1 a.2 → Q a.1 a.2) (hag : s₁.AgreeOn Q s₂) :
    s₁.AgreeOn P s₂ :=
  ⟨fun r o hp => hag.mem (h (r, o) hp), hag.regs, hag.pids, hag.undef, hag.numPids⟩

private theorem agreeOn_setReg {P : WriteFootprint} {s₁ s₂ : BlockState}
    (hag : s₁.AgreeOn (fun r o => P (r, o)) s₂)
    (nm : RegName) (d : TileDType) (sh : TileShape) (v : Tile d sh) :
    (s₁.setReg nm d sh v).AgreeOn (fun r o => P (r, o)) (s₂.setReg nm d sh v) := by
  refine ⟨fun _ _ hp => hag.mem hp, ?_, hag.pids, hag.undef, hag.numPids⟩
  simp only [BlockState.setReg, hag.regs]

private theorem readMemValue_eq_of_agreeOn {P : WriteFootprint} {s₁ s₂ : BlockState}
    (hag : s₁.AgreeOn (fun r o => P (r, o)) s₂)
    (d : TileDType) (r : RegionName) (o : Nat) (h : P (r, o)) :
    s₂.readMemValue d r o = s₁.readMemValue d r o := by
  have hmem : s₁.mem r o = s₂.mem r o := hag.mem h
  simp only [BlockState.readMemValue, BlockState.readMemTyped, BlockState.readMemAs, hmem]

private theorem op_readsWithin_load_ptr_maskOther {R : WriteFootprint} {s : BlockState}
    {d : TileDType} {sh : TileShape} {ptr : Op .ptr sh} {m : Op .bool sh}
    {other : Op d sh} {pad : PaddingOption}
    (hp : ptr.ReadsWithin R s) (hm : m.ReadsWithin R s) (ho : other.ReadsWithin R s)
    (haddr : ∀ ptrs, evalOp ptr s = some ptrs → ∀ i, (MaskOpt.maskOther m other).Active s i →
      R (ptrs.data i)) :
    (Op.load d (.ptr ptr) (.maskOther m other) pad).ReadsWithin R s := by
  intro s₂ hag
  simp only [evalOp, hp s₂ hag, hm s₂ hag, ho s₂ hag]
  cases hptrs : evalOp ptr s with
  | none => rfl
  | some ptrs =>
    cases hmasks : evalOp m s with
    | none => simp only [Option.bind_eq_bind, Option.bind_some, Option.bind_none]
    | some masks =>
      cases hoth : evalOp other s with
      | none => simp only [Option.bind_eq_bind, Option.bind_some, Option.bind_none]
      | some others =>
        simp only [Option.bind_eq_bind, Option.bind_some, ↓reduceIte]
        apply congrArg some; apply Tile.ext; intro i
        by_cases hmi : masks.data i = Bool.true
        · simp only [hmi, Bool.false_eq_true, ↓reduceIte]
          exact readMemValue_eq_of_agreeOn hag d (ptrs.data i).1 (ptrs.data i).2
            (haddr ptrs hptrs i ⟨masks, hmasks, hmi⟩)
        · simp only [hmi, Bool.false_eq_true, ↓reduceIte]

private theorem op_readsWithin_load_ptr_mask {R : WriteFootprint} {s : BlockState}
    {d : TileDType} {sh : TileShape} {ptr : Op .ptr sh} {m : Op .bool sh}
    {pad : PaddingOption}
    (hp : ptr.ReadsWithin R s) (hm : m.ReadsWithin R s)
    (haddr : ∀ ptrs, evalOp ptr s = some ptrs → ∀ i, (MaskOpt.mask (dtype := d) m).Active s i →
      R (ptrs.data i)) :
    (Op.load d (.ptr ptr) (.mask m) pad).ReadsWithin R s := by
  intro s₂ hag
  simp only [evalOp, hp s₂ hag, hm s₂ hag]
  cases hptrs : evalOp ptr s with
  | none => rfl
  | some ptrs =>
    cases hmasks : evalOp m s with
    | none => simp only [Option.bind_eq_bind, Option.bind_some, Option.bind_none]
    | some masks =>
      simp only [Option.bind_eq_bind, Option.bind_some, ↓reduceIte]
      apply congrArg some; apply Tile.ext; intro i
      by_cases hmi : masks.data i = Bool.true
      · simp only [hmi, ↓reduceIte]
        exact readMemValue_eq_of_agreeOn hag d (ptrs.data i).1 (ptrs.data i).2
          (haddr ptrs hptrs i ⟨masks, hmasks, hmi⟩)
      · simp only [hmi, Bool.false_eq_true, ↓reduceIte, hag.undef]

private theorem op_readsWithin_load_region_maskOther {R : WriteFootprint} {s : BlockState}
    {d : TileDType} {sh : TileShape} {reg : Region d} {off : Op .nat sh} {m : Op .bool sh}
    {other : Op d sh} {pad : PaddingOption}
    (ho : off.ReadsWithin R s) (hm : m.ReadsWithin R s) (hot : other.ReadsWithin R s)
    (haddr : ∀ offs, evalOp off s = some offs → ∀ i, (MaskOpt.maskOther m other).Active s i →
      R (Region.cast reg, offs.data i)) :
    (Op.load d (.region reg off) (.maskOther m other) pad).ReadsWithin R s := by
  intro s₂ hag
  simp only [evalOp, ho s₂ hag, hm s₂ hag, hot s₂ hag]
  cases hoffs : evalOp off s with
  | none => rfl
  | some offs =>
    cases hmasks : evalOp m s with
    | none => simp only [Option.bind_eq_bind, Option.bind_some, Option.bind_none]
    | some masks =>
      cases hoth : evalOp other s with
      | none => simp only [Option.bind_eq_bind, Option.bind_some, Option.bind_none]
      | some others =>
        simp only [Option.bind_eq_bind, Option.bind_some, ↓reduceIte]
        apply congrArg some; apply Tile.ext; intro i
        by_cases hmi : masks.data i = Bool.true
        · simp only [hmi, Bool.false_eq_true, ↓reduceIte]
          exact readMemValue_eq_of_agreeOn hag d (Region.cast reg) (offs.data i)
            (haddr offs hoffs i ⟨masks, hmasks, hmi⟩)
        · simp only [hmi, Bool.false_eq_true, ↓reduceIte]

private theorem op_readsWithin_load_region_mask {R : WriteFootprint} {s : BlockState}
    {d : TileDType} {sh : TileShape} {reg : Region d} {off : Op .nat sh} {m : Op .bool sh}
    {pad : PaddingOption}
    (ho : off.ReadsWithin R s) (hm : m.ReadsWithin R s)
    (haddr : ∀ offs, evalOp off s = some offs → ∀ i, (MaskOpt.mask (dtype := d) m).Active s i →
      R (Region.cast reg, offs.data i)) :
    (Op.load d (.region reg off) (.mask m) pad).ReadsWithin R s := by
  intro s₂ hag
  simp only [evalOp, ho s₂ hag, hm s₂ hag]
  cases hoffs : evalOp off s with
  | none => rfl
  | some offs =>
    cases hmasks : evalOp m s with
    | none => simp only [Option.bind_eq_bind, Option.bind_some, Option.bind_none]
    | some masks =>
      simp only [Option.bind_eq_bind, Option.bind_some, ↓reduceIte]
      apply congrArg some; apply Tile.ext; intro i
      by_cases hmi : masks.data i = Bool.true
      · simp only [hmi, ↓reduceIte]
        exact readMemValue_eq_of_agreeOn hag d (Region.cast reg) (offs.data i)
          (haddr offs hoffs i ⟨masks, hmasks, hmi⟩)
      · simp only [hmi, Bool.false_eq_true, ↓reduceIte, hag.undef]

private theorem op_readsWithin_load_region_none {R : WriteFootprint} {s : BlockState}
    {d : TileDType} {sh : TileShape} {reg : Region d} {off : Op .nat sh} {pad : PaddingOption}
    (ho : off.ReadsWithin R s)
    (haddr : ∀ offs, evalOp off s = some offs → ∀ i, R (Region.cast reg, (offs.data i : Nat))) :
    (Op.load d (.region reg off) .none pad).ReadsWithin R s := by
  intro s₂ hag
  simp only [evalOp, ho s₂ hag]
  cases hoffs : evalOp off s with
  | none => rfl
  | some offs =>
    simp only [Option.bind_eq_bind, Option.bind_some, ↓reduceIte]
    apply congrArg some; apply Tile.ext; intro i
    exact readMemValue_eq_of_agreeOn hag d (Region.cast reg) (offs.data i)
      (haddr offs hoffs i)

private theorem toAlgorithm?_eq_ok_toAlgKernel {ck : ComputeKernel}
    (h : ∃ k, ck.toAlgorithm? = Except.ok k) : ck.toAlgorithm? = Except.ok ck.toAlgKernel := by
  rcases h with ⟨k, hk⟩
  simp only [ComputeKernel.toAlgKernel, hk]

/-- Single-program structural execution obligation over a statement list:
    succeeds, writes only within `W`, reads only within `R`, preserves control channels,
    establishes `Q` on the final state, and for any state `s₂` agreeing with `s` on `P ⊇ R`
    steps to `t₂` agreeing with `t` on `P ∪ Hit`. -/
private def StmtsStruct (R W Hit : WriteFootprint) (body : List Stmt)
    (s : BlockState) (Q : BlockState → Prop) : Prop :=
  ∃ t, stepStmts body s = some t ∧
    BlockState.WriteWithin W s t ∧
    t.pids = s.pids ∧ t.numPids = s.numPids ∧ t.undef = s.undef ∧
    Q t ∧
    ∀ (P : WriteFootprint) (s₂ : BlockState),
      (∀ a, R a → P a) →
      s.AgreeOn (fun r o => P (r, o)) s₂ →
      ∃ t₂, stepStmts body s₂ = some t₂ ∧
        t.AgreeOn (fun r o => P (r, o) ∨ Hit (r, o)) t₂

private theorem StmtsStruct.nil {R W : WriteFootprint}
    {s : BlockState} {Q : BlockState → Prop} (hQ : Q s) :
    StmtsStruct R W (fun _ => False) [] s Q :=
  ⟨s, stepStmts.nil, BlockState.writeWithin_refl W s, rfl, rfl, rfl, hQ,
    fun _ s₂ _ hag => ⟨s₂, stepStmts.nil, agreeOn_mono (fun _ h => Or.elim h id False.elim) hag⟩⟩

private theorem StmtsStruct.nil_hit {R W Hit : WriteFootprint}
    {s : BlockState} {Q : BlockState → Prop}
    (hHit : ∀ a, Hit a → False) (hQ : Q s) :
    StmtsStruct R W Hit [] s Q :=
  ⟨s, stepStmts.nil, BlockState.writeWithin_refl W s, rfl, rfl, rfl, hQ,
    fun _ s₂ _ hag => ⟨s₂, stepStmts.nil,
      agreeOn_mono (fun a h => Or.elim h id (fun hh => False.elim (hHit a hh))) hag⟩⟩

private theorem StmtsStruct.assign_opaque {R W Hit : WriteFootprint}
    {d : TileDType} {sh : TileShape} {name : RegName} {e : Op d sh}
    {rest : List Stmt} {s : BlockState} {Q : BlockState → Prop}
    (he : HasEval e s)
    (hread : e.ReadsWithin R s)
    (hrest : ∀ v, StmtsStruct R W Hit rest (s.setReg name d sh v) Q) :
    StmtsStruct R W Hit (.assign d sh name e :: rest) s Q := by
  rcases he with ⟨v, hv⟩
  obtain ⟨t, ht, hw, hp, hnp, hu, hQ, hloc⟩ := hrest v
  have hstep : stepStmt (.assign d sh name e) s = some (s.setReg name d sh v) := by
    simp only [stepStmt, hv, Option.bind_eq_bind, Option.bind_some]
  refine ⟨t, (stepStmts.cons_some hstep).trans ht, hw, hp, hnp, hu, hQ, ?_⟩
  intro P s₂ hRP hag
  have hv₂ : evalOp e s₂ = some v := (hread s₂ (agreeOn_mono hRP hag)).trans hv
  have hstep₂ : stepStmt (.assign d sh name e) s₂ = some (s₂.setReg name d sh v) := by
    simp only [stepStmt, hv₂, Option.bind_eq_bind, Option.bind_some]
  obtain ⟨t₂, ht₂, hag₂⟩ := hloc P (s₂.setReg name d sh v) hRP (agreeOn_setReg hag name d sh v)
  exact ⟨t₂, (stepStmts.cons_some hstep₂).trans ht₂, hag₂⟩

private theorem StmtsStruct.assign_exact {R W Hit : WriteFootprint}
    {d : TileDType} {sh : TileShape} {name : RegName} {e : Op d sh} {v : Tile d sh}
    {rest : List Stmt} {s : BlockState} {Q : BlockState → Prop}
    (he : evalOp e s = some v)
    (hread : e.ReadsWithin R s)
    (hrest : StmtsStruct R W Hit rest (s.setReg name d sh v) Q) :
    StmtsStruct R W Hit (.assign d sh name e :: rest) s Q := by
  obtain ⟨t, ht, hw, hp, hnp, hu, hQ, hloc⟩ := hrest
  have hstep : stepStmt (.assign d sh name e) s = some (s.setReg name d sh v) := by
    simp only [stepStmt, he, Option.bind_eq_bind, Option.bind_some]
  refine ⟨t, (stepStmts.cons_some hstep).trans ht, hw, hp, hnp, hu, hQ, ?_⟩
  intro P s₂ hRP hag
  have hv₂ : evalOp e s₂ = some v := (hread s₂ (agreeOn_mono hRP hag)).trans he
  have hstep₂ : stepStmt (.assign d sh name e) s₂ = some (s₂.setReg name d sh v) := by
    simp only [stepStmt, hv₂, Option.bind_eq_bind, Option.bind_some]
  obtain ⟨t₂, ht₂, hag₂⟩ := hloc P (s₂.setReg name d sh v) hRP (agreeOn_setReg hag name d sh v)
  exact ⟨t₂, (stepStmts.cons_some hstep₂).trans ht₂, hag₂⟩

private theorem StmtsStruct.debug_barrier {R W Hit : WriteFootprint}
    {rest : List Stmt} {s : BlockState} {Q : BlockState → Prop}
    (hrest : StmtsStruct R W Hit rest s Q) :
    StmtsStruct R W Hit (.ifThen (.constBool Bool.false) [] :: rest) s Q := by
  obtain ⟨t, ht, hw, hp, hnp, hu, hQ, hloc⟩ := hrest
  have hstep : ∀ st : BlockState, stepStmt (.ifThen (.constBool Bool.false) []) st = some st := fun st => by
    simp only [stepStmt, evalOp, Option.bind_eq_bind, Option.bind_some, Tile.scalar,
      Bool.false_eq_true, ↓reduceIte]
  refine ⟨t, (stepStmts.cons_some (hstep s)).trans ht, hw, hp, hnp, hu, hQ, ?_⟩
  intro P s₂ hRP hag
  obtain ⟨t₂, ht₂, hag₂⟩ := hloc P s₂ hRP hag
  exact ⟨t₂, (stepStmts.cons_some (hstep s₂)).trans ht₂, hag₂⟩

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

/-- Any cell actively written by a masked typed scatter receives identical memory content
    regardless of the two states' initial memories. -/
private theorem foldl_writeMemTyped_hit_congr {α : Type} (dtype : TileDType)
    (regionFn : α → RegionName) (offsetFn : α → Nat)
    (valueFn : α → TileCarrier dtype) (active : α → Bool) :
    ∀ (l : List α) (s₁ s₂ : BlockState) (r : RegionName) (o : Nat),
      (∃ i ∈ l, active i = Bool.true ∧ regionFn i = r ∧ offsetFn i = o) →
      (l.foldl (fun acc i =>
          if active i then acc.writeMemTyped dtype (regionFn i) (offsetFn i) (valueFn i)
          else acc) s₁).mem r o =
      (l.foldl (fun acc i =>
          if active i then acc.writeMemTyped dtype (regionFn i) (offsetFn i) (valueFn i)
          else acc) s₂).mem r o
  | [], _, _, _, _, ⟨_, hmem, _⟩ => by cases hmem
  | hd :: tl, s₁, s₂, r, o, hhit => by
      rw [List.foldl_cons, List.foldl_cons]
      by_cases htl : ∃ i ∈ tl, active i = Bool.true ∧ regionFn i = r ∧ offsetFn i = o
      · exact foldl_writeMemTyped_hit_congr dtype regionFn offsetFn valueFn active tl _ _ r o htl
      · rcases hhit with ⟨i, hi, hact, hreg, hoff⟩
        have hihd : i = hd := (List.mem_cons.mp hi).resolve_right
          (fun hmem => htl ⟨i, hmem, hact, hreg, hoff⟩)
        subst hihd; subst hreg; subst hoff
        rw [if_pos hact, if_pos hact]
        have hPres : ∀ (s : BlockState),
            (tl.foldl (fun acc k =>
                if active k then acc.writeMemTyped dtype (regionFn k) (offsetFn k) (valueFn k)
                else acc) s).mem (regionFn i) (offsetFn i) = s.mem (regionFn i) (offsetFn i) := by
          intro s
          have hw := BlockState.foldl_writeMemTypedAt_masked_writeWithin
            (P := fun a => a ≠ (regionFn i, offsetFn i))
            dtype regionFn offsetFn valueFn active tl s
            (fun k hk hka heq => htl ⟨k, hk, hka, congrArg Prod.fst heq, congrArg Prod.snd heq⟩)
          exact (hw (regionFn i) (offsetFn i) (fun h => h rfl)).symm
        rw [hPres, hPres]
        cases dtype <;> simp [BlockState.writeMemTyped, BlockState.writeMemAs]

/-- Masked scatter upgrades agreement from `P` to `P ∪ S` where `S` is the set of actively written cells. -/
private theorem foldl_writeMemTyped_agreeOn_union {α : Type} {P : WriteFootprint}
    (dtype : TileDType) (regionFn : α → RegionName) (offsetFn : α → Nat)
    (valueFn : α → TileCarrier dtype) (active : α → Bool)
    (l : List α) {s₁ s₂ : BlockState}
    (hag : s₁.AgreeOn (fun r o => P (r, o)) s₂) :
    let step := fun (s : BlockState) => l.foldl (fun acc i =>
      if active i then acc.writeMemTyped dtype (regionFn i) (offsetFn i) (valueFn i) else acc) s
    let S : WriteFootprint := fun a => ∃ i ∈ l, active i = Bool.true ∧ (regionFn i, offsetFn i) = a
    (step s₁).AgreeOn (fun r o => P (r, o) ∨ S (r, o)) (step s₂) := by
  intro step S
  have hc₁ := foldl_writeMemTyped_control dtype regionFn offsetFn valueFn active l s₁
  have hc₂ := foldl_writeMemTyped_control dtype regionFn offsetFn valueFn active l s₂
  refine ⟨?_, hc₁.1.trans (hag.regs.trans hc₂.1.symm), hc₁.2.1.trans (hag.pids.trans hc₂.2.1.symm),
    hc₁.2.2.2.trans (hag.undef.trans hc₂.2.2.2.symm), hc₁.2.2.1.trans (hag.numPids.trans hc₂.2.2.1.symm)⟩
  intro r o hPS
  by_cases hS : S (r, o)
  · rcases hS with ⟨i, hi, hact, heq⟩
    exact foldl_writeMemTyped_hit_congr dtype regionFn offsetFn valueFn active l s₁ s₂ r o
      ⟨i, hi, hact, congrArg Prod.fst heq, congrArg Prod.snd heq⟩
  · have hP : P (r, o) := hPS.resolve_right hS
    have hw₁ := BlockState.foldl_writeMemTypedAt_masked_writeWithin (P := S)
      dtype regionFn offsetFn valueFn active l s₁ (fun i hi hact => ⟨i, hi, hact, rfl⟩)
    have hw₂ := BlockState.foldl_writeMemTypedAt_masked_writeWithin (P := S)
      dtype regionFn offsetFn valueFn active l s₂ (fun i hi hact => ⟨i, hi, hact, rfl⟩)
    rw [← hw₁ r o hS, ← hw₂ r o hS]
    exact hag.mem hP

private theorem StmtsStruct.store_ptr_mask {R W Hit : WriteFootprint}
    {d : TileDType} {sh : TileShape} {ptr : Op .ptr sh} {val : Op d sh} {maskOp : Op .bool sh}
    {ptrs : Tile .ptr sh} {masks : Tile .bool sh}
    {rest : List Stmt} {s : BlockState} {Q : BlockState → Prop}
    (hval : ∃ v, evalOp val s = some v)
    (hvalRead : val.ReadsWithin R s)
    (hmask : evalOp maskOp s = some masks)
    (hmaskRead : maskOp.ReadsWithin R s)
    (hptr : evalOp ptr s = some ptrs)
    (hptrRead : ptr.ReadsWithin R s)
    (hW : ∀ i, masks.data i = Bool.true → W (ptrs.data i))
    (hrest : ∀ s', s'.regs = s.regs → s'.pids = s.pids → s'.numPids = s.numPids →
      s'.undef = s.undef →
      StmtsStruct R W (fun a => Hit a ∧ ¬ (∃ i : TileIndex sh, masks.data i = Bool.true ∧ ptrs.data i = a)) rest s' Q) :
    StmtsStruct R W Hit (.store d sh (.ptr ptr) val (.mask maskOp) :: rest) s Q := by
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
  obtain ⟨t, ht, hwRest, hp, hnp, hu, hQ, hloc⟩ := hrest sMid hctrl.1 hctrl.2.1 hctrl.2.2.1 hctrl.2.2.2
  refine ⟨t, (stepStmts.cons_some hstep).trans ht, BlockState.writeWithin_trans hwMid hwRest,
    hp.trans hctrl.2.1, hnp.trans hctrl.2.2.1, hu.trans hctrl.2.2.2, hQ, ?_⟩
  intro P s₂ hRP hag
  have hagR : s.AgreeOn (fun r o => R (r, o)) s₂ := agreeOn_mono hRP hag
  have hval₂ : evalOp val s₂ = some values := (hvalRead s₂ hagR).trans hvalEq
  have hmask₂ : evalOp maskOp s₂ = some masks := (hmaskRead s₂ hagR).trans hmask
  have hptr₂ : evalOp ptr s₂ = some ptrs := (hptrRead s₂ hagR).trans hptr
  let sMid₂ := (TileShape.allIndices sh).foldl
    (fun acc i => if masks.data i then acc.writeMemTyped d (ptrs.data i).1 (ptrs.data i).2 (values.data i) else acc) s₂
  have hstep₂ : stepStmt (.store d sh (.ptr ptr) val (.mask maskOp)) s₂ = some sMid₂ := by
    simp only [stepStmt, hval₂, hmask₂, hptr₂, Option.bind_eq_bind, Option.bind_some, Option.map_some, sMid₂]
  have hagMid := foldl_writeMemTyped_agreeOn_union d (fun i => (ptrs.data i).1) (fun i => (ptrs.data i).2)
    (fun i => values.data i) (fun i => masks.data i) (TileShape.allIndices sh) hag
  let S : WriteFootprint := fun a => ∃ i : TileIndex sh, masks.data i = Bool.true ∧ ptrs.data i = a
  have hagMid' : sMid.AgreeOn (fun r o => P (r, o) ∨ S (r, o)) sMid₂ :=
    agreeOn_mono (fun _ h => Or.elim h Or.inl (fun ⟨i, hm, heq⟩ => Or.inr ⟨i, TileShape.mem_allIndices sh i, hm, heq⟩)) hagMid
  obtain ⟨t₂, ht₂, hagFin⟩ := hloc (fun a => P a ∨ S a) sMid₂ (fun a ha => Or.inl (hRP a ha)) hagMid'
  refine ⟨t₂, (stepStmts.cons_some hstep₂).trans ht₂, agreeOn_mono ?_ hagFin⟩
  intro a h
  rcases h with hP | hHit
  · exact Or.inl (Or.inl hP)
  · by_cases hSa : S a
    · exact Or.inl (Or.inr hSa)
    · exact Or.inr ⟨hHit, hSa⟩

private theorem StmtsStruct.store_ptr_none {R W Hit : WriteFootprint}
    {d : TileDType} {sh : TileShape} {ptr : Op .ptr sh} {val : Op d sh}
    {ptrs : Tile .ptr sh}
    {rest : List Stmt} {s : BlockState} {Q : BlockState → Prop}
    (hval : ∃ v, evalOp val s = some v)
    (hvalRead : val.ReadsWithin R s)
    (hptr : evalOp ptr s = some ptrs)
    (hptrRead : ptr.ReadsWithin R s)
    (hW : ∀ i, W (ptrs.data i))
    (hrest : ∀ s', s'.regs = s.regs → s'.pids = s.pids → s'.numPids = s.numPids →
      s'.undef = s.undef →
      StmtsStruct R W (fun a => Hit a ∧ ¬ (∃ i : TileIndex sh, ptrs.data i = a)) rest s' Q) :
    StmtsStruct R W Hit (.store d sh (.ptr ptr) val .none :: rest) s Q := by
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
  obtain ⟨t, ht, hwRest, hp, hnp, hu, hQ, hloc⟩ := hrest sMid hctrl.1 hctrl.2.1 hctrl.2.2.1 hctrl.2.2.2
  refine ⟨t, (stepStmts.cons_some hstep).trans ht, BlockState.writeWithin_trans hwMid hwRest,
    hp.trans hctrl.2.1, hnp.trans hctrl.2.2.1, hu.trans hctrl.2.2.2, hQ, ?_⟩
  intro P s₂ hRP hag
  have hagR : s.AgreeOn (fun r o => R (r, o)) s₂ := agreeOn_mono hRP hag
  have hval₂ : evalOp val s₂ = some values := (hvalRead s₂ hagR).trans hvalEq
  have hptr₂ : evalOp ptr s₂ = some ptrs := (hptrRead s₂ hagR).trans hptr
  let sMid₂ := (TileShape.allIndices sh).foldl
    (fun acc i => if Bool.true then acc.writeMemTyped d (ptrs.data i).1 (ptrs.data i).2 (values.data i) else acc) s₂
  have hstep₂ : stepStmt (.store d sh (.ptr ptr) val .none) s₂ = some sMid₂ := by
    simp only [stepStmt, hval₂, hptr₂, Option.bind_eq_bind, Option.bind_some, sMid₂]
  have hagMid := foldl_writeMemTyped_agreeOn_union d (fun i => (ptrs.data i).1) (fun i => (ptrs.data i).2)
    (fun i => values.data i) (fun _ => Bool.true) (TileShape.allIndices sh) hag
  let S : WriteFootprint := fun a => ∃ i : TileIndex sh, ptrs.data i = a
  have hagMid' : sMid.AgreeOn (fun r o => P (r, o) ∨ S (r, o)) sMid₂ :=
    agreeOn_mono (fun _ h => Or.elim h Or.inl (fun ⟨i, heq⟩ => Or.inr ⟨i, TileShape.mem_allIndices sh i, rfl, heq⟩)) hagMid
  obtain ⟨t₂, ht₂, hagFin⟩ := hloc (fun a => P a ∨ S a) sMid₂ (fun a ha => Or.inl (hRP a ha)) hagMid'
  refine ⟨t₂, (stepStmts.cons_some hstep₂).trans ht₂, agreeOn_mono ?_ hagFin⟩
  intro a h
  rcases h with hP | hHit
  · exact Or.inl (Or.inl hP)
  · by_cases hSa : S a
    · exact Or.inl (Or.inr hSa)
    · exact Or.inr ⟨hHit, hSa⟩

private theorem StmtsStruct.store_region_mask {R W Hit : WriteFootprint}
    {d : TileDType} {sh : TileShape} {reg : Region d} {off : Op .nat sh}
    {val : Op d sh} {maskOp : Op .bool sh}
    {offs : Tile .nat sh} {masks : Tile .bool sh}
    {rest : List Stmt} {s : BlockState} {Q : BlockState → Prop}
    (hval : ∃ v, evalOp val s = some v)
    (hvalRead : val.ReadsWithin R s)
    (hmask : evalOp maskOp s = some masks)
    (hmaskRead : maskOp.ReadsWithin R s)
    (hoff : evalOp off s = some offs)
    (hoffRead : off.ReadsWithin R s)
    (hW : ∀ i, masks.data i = Bool.true → W (Region.cast reg, offs.data i))
    (hrest : ∀ s', s'.regs = s.regs → s'.pids = s.pids → s'.numPids = s.numPids →
      s'.undef = s.undef →
      StmtsStruct R W (fun a => Hit a ∧ ¬ (∃ i : TileIndex sh, masks.data i = Bool.true ∧ (Region.cast reg, offs.data i) = a)) rest s' Q) :
    StmtsStruct R W Hit (.store d sh (.region reg off) val (.mask maskOp) :: rest) s Q := by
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
  obtain ⟨t, ht, hwRest, hp, hnp, hu, hQ, hloc⟩ := hrest sMid hctrl.1 hctrl.2.1 hctrl.2.2.1 hctrl.2.2.2
  refine ⟨t, (stepStmts.cons_some hstep).trans ht, BlockState.writeWithin_trans hwMid hwRest,
    hp.trans hctrl.2.1, hnp.trans hctrl.2.2.1, hu.trans hctrl.2.2.2, hQ, ?_⟩
  intro P s₂ hRP hag
  have hagR : s.AgreeOn (fun r o => R (r, o)) s₂ := agreeOn_mono hRP hag
  have hval₂ : evalOp val s₂ = some values := (hvalRead s₂ hagR).trans hvalEq
  have hmask₂ : evalOp maskOp s₂ = some masks := (hmaskRead s₂ hagR).trans hmask
  have hoff₂ : evalOp off s₂ = some offs := (hoffRead s₂ hagR).trans hoff
  let sMid₂ := (TileShape.allIndices sh).foldl
    (fun acc i => if masks.data i then acc.writeMemTyped d (Region.cast reg) (offs.data i) (values.data i) else acc) s₂
  have hstep₂ : stepStmt (.store d sh (.region reg off) val (.mask maskOp)) s₂ = some sMid₂ := by
    simp only [stepStmt, hval₂, hmask₂, hoff₂, Option.bind_eq_bind, Option.bind_some, Option.map_some, sMid₂]
  have hagMid := foldl_writeMemTyped_agreeOn_union d (fun _ => Region.cast reg) (fun i => offs.data i)
    (fun i => values.data i) (fun i => masks.data i) (TileShape.allIndices sh) hag
  let S : WriteFootprint := fun a => ∃ i : TileIndex sh, masks.data i = Bool.true ∧ (Region.cast reg, offs.data i) = a
  have hagMid' : sMid.AgreeOn (fun r o => P (r, o) ∨ S (r, o)) sMid₂ :=
    agreeOn_mono (fun _ h => Or.elim h Or.inl (fun ⟨i, hm, heq⟩ => Or.inr ⟨i, TileShape.mem_allIndices sh i, hm, heq⟩)) hagMid
  obtain ⟨t₂, ht₂, hagFin⟩ := hloc (fun a => P a ∨ S a) sMid₂ (fun a ha => Or.inl (hRP a ha)) hagMid'
  refine ⟨t₂, (stepStmts.cons_some hstep₂).trans ht₂, agreeOn_mono ?_ hagFin⟩
  intro a h
  rcases h with hP | hHit
  · exact Or.inl (Or.inl hP)
  · by_cases hSa : S a
    · exact Or.inl (Or.inr hSa)
    · exact Or.inr ⟨hHit, hSa⟩

private theorem StmtsStruct.store_region_none {R W Hit : WriteFootprint}
    {d : TileDType} {sh : TileShape} {reg : Region d} {off : Op .nat sh}
    {val : Op d sh} {offs : Tile .nat sh}
    {rest : List Stmt} {s : BlockState} {Q : BlockState → Prop}
    (hval : ∃ v, evalOp val s = some v)
    (hvalRead : val.ReadsWithin R s)
    (hoff : evalOp off s = some offs)
    (hoffRead : off.ReadsWithin R s)
    (hW : ∀ i, W (Region.cast reg, offs.data i))
    (hrest : ∀ s', s'.regs = s.regs → s'.pids = s.pids → s'.numPids = s.numPids →
      s'.undef = s.undef →
      StmtsStruct R W (fun a => Hit a ∧ ¬ (∃ i : TileIndex sh, (Region.cast reg, offs.data i) = a)) rest s' Q) :
    StmtsStruct R W Hit (.store d sh (.region reg off) val .none :: rest) s Q := by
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
  obtain ⟨t, ht, hwRest, hp, hnp, hu, hQ, hloc⟩ := hrest sMid hctrl.1 hctrl.2.1 hctrl.2.2.1 hctrl.2.2.2
  refine ⟨t, (stepStmts.cons_some hstep).trans ht, BlockState.writeWithin_trans hwMid hwRest,
    hp.trans hctrl.2.1, hnp.trans hctrl.2.2.1, hu.trans hctrl.2.2.2, hQ, ?_⟩
  intro P s₂ hRP hag
  have hagR : s.AgreeOn (fun r o => R (r, o)) s₂ := agreeOn_mono hRP hag
  have hval₂ : evalOp val s₂ = some values := (hvalRead s₂ hagR).trans hvalEq
  have hoff₂ : evalOp off s₂ = some offs := (hoffRead s₂ hagR).trans hoff
  let sMid₂ := (TileShape.allIndices sh).foldl
    (fun acc i => if Bool.true then acc.writeMemTyped d (Region.cast reg) (offs.data i) (values.data i) else acc) s₂
  have hstep₂ : stepStmt (.store d sh (.region reg off) val .none) s₂ = some sMid₂ := by
    simp only [stepStmt, hval₂, hoff₂, Option.bind_eq_bind, Option.bind_some, sMid₂]
  have hagMid := foldl_writeMemTyped_agreeOn_union d (fun _ => Region.cast reg) (fun i => offs.data i)
    (fun i => values.data i) (fun _ => Bool.true) (TileShape.allIndices sh) hag
  let S : WriteFootprint := fun a => ∃ i : TileIndex sh, (Region.cast reg, offs.data i) = a
  have hagMid' : sMid.AgreeOn (fun r o => P (r, o) ∨ S (r, o)) sMid₂ :=
    agreeOn_mono (fun _ h => Or.elim h Or.inl (fun ⟨i, heq⟩ => Or.inr ⟨i, TileShape.mem_allIndices sh i, rfl, heq⟩)) hagMid
  obtain ⟨t₂, ht₂, hagFin⟩ := hloc (fun a => P a ∨ S a) sMid₂ (fun a ha => Or.inl (hRP a ha)) hagMid'
  refine ⟨t₂, (stepStmts.cons_some hstep₂).trans ht₂, agreeOn_mono ?_ hagFin⟩
  intro a h
  rcases h with hP | hHit
  · exact Or.inl (Or.inl hP)
  · by_cases hSa : S a
    · exact Or.inl (Or.inr hSa)
    · exact Or.inr ⟨hHit, hSa⟩

private theorem forRangeAux_struct {R W : WriteFootprint}
    {idx : RegName} {stop step : Nat} {body : List Stmt}
    {StepHit : Nat → WriteFootprint} {Pinv : Nat → BlockState → Prop}
    (hstep : step ≠ 0)
    (hbody : ∀ cur u, cur < stop → Pinv cur u →
      StmtsStruct R W (StepHit cur) body (u.setReg idx .nat [] (Tile.scalar cur))
        (fun u' => Pinv (cur + step) u')) :
    ∀ cur u, Pinv cur u →
      ∃ final u_end,
        stepForRangeAux idx cur stop step body u = some u_end ∧
        BlockState.WriteWithin W u u_end ∧
        u_end.pids = u.pids ∧ u_end.numPids = u.numPids ∧ u_end.undef = u.undef ∧
        stop ≤ final ∧ Pinv final u_end ∧
        ∀ (P : WriteFootprint) (u₂ : BlockState),
          (∀ a, R a → P a) →
          u.AgreeOn (fun r o => P (r, o)) u₂ →
          ∃ u_end₂, stepForRangeAux idx cur stop step body u₂ = some u_end₂ ∧
            u_end.AgreeOn (fun r o => P (r, o) ∨
              ∃ k : Nat, cur + k * step < stop ∧ StepHit (cur + k * step) (r, o)) u_end₂ := by
  have hpos : 0 < step := Nat.pos_of_ne_zero hstep
  have key : ∀ m cur u, stop - cur = m → Pinv cur u →
      ∃ final u_end,
        stepForRangeAux idx cur stop step body u = some u_end ∧
        BlockState.WriteWithin W u u_end ∧
        u_end.pids = u.pids ∧ u_end.numPids = u.numPids ∧ u_end.undef = u.undef ∧
        stop ≤ final ∧ Pinv final u_end ∧
        ∀ (P : WriteFootprint) (u₂ : BlockState),
          (∀ a, R a → P a) →
          u.AgreeOn (fun r o => P (r, o)) u₂ →
          ∃ u_end₂, stepForRangeAux idx cur stop step body u₂ = some u_end₂ ∧
            u_end.AgreeOn (fun r o => P (r, o) ∨
              ∃ k : Nat, cur + k * step < stop ∧ StepHit (cur + k * step) (r, o)) u_end₂ := by
    intro m
    induction m using Nat.strong_induction_on with
    | h m ih =>
      intro cur u hm hP
      by_cases hdone : stop ≤ cur
      · refine ⟨cur, u, stepForRangeAux.step_ge hstep hdone, BlockState.writeWithin_refl W u,
          rfl, rfl, rfl, hdone, hP, ?_⟩
        intro P u₂ _ hag
        refine ⟨u₂, stepForRangeAux.step_ge hstep hdone, agreeOn_mono ?_ hag⟩
        intro a h
        rcases h with hPa | ⟨k, hklt, _⟩
        · exact hPa
        · omega
      · have hlt : cur < stop := Nat.lt_of_not_ge hdone
        obtain ⟨u', hstepB, hwB, hpB, hnpB, huB, hP', hlocB⟩ := hbody cur u hlt hP
        obtain ⟨final, u_end, haux, hwE, hpE, hnpE, huE, hfin, hPfin, hlocE⟩ :=
          ih (stop - (cur + step)) (by omega) (cur + step) u' rfl hP'
        refine ⟨final, u_end, ?_, BlockState.writeWithin_trans hwB hwE,
          hpE.trans hpB, hnpE.trans hnpB, huE.trans huB, hfin, hPfin, ?_⟩
        · rw [stepForRangeAux.step_lt hstep hlt, hstepB]; exact haux
        · intro P u₂ hRP hag
          obtain ⟨u₂', hstepB₂, hag'⟩ := hlocB P (u₂.setReg idx .nat [] (Tile.scalar cur))
            hRP (agreeOn_setReg hag idx .nat [] (Tile.scalar cur))
          obtain ⟨u_end₂, haux₂, hagE⟩ := hlocE (fun a => P a ∨ StepHit cur a) u₂'
            (fun a ha => Or.inl (hRP a ha)) hag'
          refine ⟨u_end₂, ?_, agreeOn_mono ?_ hagE⟩
          · rw [stepForRangeAux.step_lt hstep hlt, hstepB₂]; exact haux₂
          · intro a h
            rcases h with hPa | ⟨k, hklt, hkHit⟩
            · exact Or.inl (Or.inl hPa)
            · cases k with
              | zero =>
                simp only [Nat.zero_mul, Nat.add_zero] at hkHit
                exact Or.inl (Or.inr hkHit)
              | succ k' =>
                have heq : cur + (k' + 1) * step = cur + step + k' * step := by
                  rw [Nat.add_mul, Nat.one_mul, Nat.add_comm (k' * step) step, Nat.add_assoc]
                rw [heq] at hklt hkHit
                exact Or.inr ⟨k', hklt, hkHit⟩
  intro cur u hP
  exact key (stop - cur) cur u rfl hP

private theorem forRangeIntAux_struct {R W : WriteFootprint}
    {idx : RegName} {stop : Int} {step : Nat} {body : List Stmt}
    {StepHit : Int → WriteFootprint} {Pinv : Int → BlockState → Prop}
    (hstep : step ≠ 0)
    (hbody : ∀ cur u, cur < stop → Pinv cur u →
      StmtsStruct R W (StepHit cur) body (u.setReg idx .int [] (Tile.scalar cur))
        (fun u' => Pinv (cur + step) u')) :
    ∀ cur u, Pinv cur u →
      ∃ final u_end,
        stepForRangeIntAux idx cur stop step body u = some u_end ∧
        BlockState.WriteWithin W u u_end ∧
        u_end.pids = u.pids ∧ u_end.numPids = u.numPids ∧ u_end.undef = u.undef ∧
        stop ≤ final ∧ Pinv final u_end ∧
        ∀ (P : WriteFootprint) (u₂ : BlockState),
          (∀ a, R a → P a) →
          u.AgreeOn (fun r o => P (r, o)) u₂ →
          ∃ u_end₂, stepForRangeIntAux idx cur stop step body u₂ = some u_end₂ ∧
            u_end.AgreeOn (fun r o => P (r, o) ∨
              ∃ k : Nat, cur + (k * step : Nat) < stop ∧ StepHit (cur + (k * step : Nat)) (r, o)) u_end₂ := by
  have hpos : 0 < step := Nat.pos_of_ne_zero hstep
  have key : ∀ m cur u, (stop - cur).toNat = m → Pinv cur u →
      ∃ final u_end,
        stepForRangeIntAux idx cur stop step body u = some u_end ∧
        BlockState.WriteWithin W u u_end ∧
        u_end.pids = u.pids ∧ u_end.numPids = u.numPids ∧ u_end.undef = u.undef ∧
        stop ≤ final ∧ Pinv final u_end ∧
        ∀ (P : WriteFootprint) (u₂ : BlockState),
          (∀ a, R a → P a) →
          u.AgreeOn (fun r o => P (r, o)) u₂ →
          ∃ u_end₂, stepForRangeIntAux idx cur stop step body u₂ = some u_end₂ ∧
            u_end.AgreeOn (fun r o => P (r, o) ∨
              ∃ k : Nat, cur + (k * step : Nat) < stop ∧ StepHit (cur + (k * step : Nat)) (r, o)) u_end₂ := by
    intro m
    induction m using Nat.strong_induction_on with
    | h m ih =>
      intro cur u hm hP
      by_cases hdone : stop ≤ cur
      · refine ⟨cur, u, stepForRangeIntAux.step_ge hstep hdone, BlockState.writeWithin_refl W u,
          rfl, rfl, rfl, hdone, hP, ?_⟩
        intro P u₂ _ hag
        refine ⟨u₂, stepForRangeIntAux.step_ge hstep hdone, agreeOn_mono ?_ hag⟩
        intro a h
        rcases h with hPa | ⟨k, hklt, _⟩
        · exact hPa
        · omega
      · have hlt : cur < stop := Int.lt_of_not_ge hdone
        obtain ⟨u', hstepB, hwB, hpB, hnpB, huB, hP', hlocB⟩ := hbody cur u hlt hP
        obtain ⟨final, u_end, haux, hwE, hpE, hnpE, huE, hfin, hPfin, hlocE⟩ :=
          ih (stop - (cur + step)).toNat (by omega) (cur + step) u' rfl hP'
        refine ⟨final, u_end, ?_, BlockState.writeWithin_trans hwB hwE,
          hpE.trans hpB, hnpE.trans hnpB, huE.trans huB, hfin, hPfin, ?_⟩
        · rw [stepForRangeIntAux.step_lt hstep hlt, hstepB]; exact haux
        · intro P u₂ hRP hag
          obtain ⟨u₂', hstepB₂, hag'⟩ := hlocB P (u₂.setReg idx .int [] (Tile.scalar cur))
            hRP (agreeOn_setReg hag idx .int [] (Tile.scalar cur))
          obtain ⟨u_end₂, haux₂, hagE⟩ := hlocE (fun a => P a ∨ StepHit cur a) u₂'
            (fun a ha => Or.inl (hRP a ha)) hag'
          refine ⟨u_end₂, ?_, agreeOn_mono ?_ hagE⟩
          · rw [stepForRangeIntAux.step_lt hstep hlt, hstepB₂]; exact haux₂
          · intro a h
            rcases h with hPa | ⟨k, hklt, hkHit⟩
            · exact Or.inl (Or.inl hPa)
            · cases k with
              | zero =>
                simp only [Nat.zero_mul, Nat.cast_zero, Int.add_zero] at hkHit
                exact Or.inl (Or.inr hkHit)
              | succ k' =>
                have heq : cur + (((k' + 1) * step : Nat) : Int) = cur + (step : Int) + ((k' * step : Nat) : Int) := by
                  have hnat : (k' + 1) * step = step + k' * step := by
                    rw [Nat.add_mul, Nat.one_mul, Nat.add_comm]
                  rw [hnat, Nat.cast_add, Int.add_assoc]
                rw [heq] at hklt hkHit
                exact Or.inr ⟨k', hklt, hkHit⟩
  intro cur u hP
  exact key (stop - cur).toNat cur u rfl hP

private theorem StmtsStruct.forRange_cons {R W Hit : WriteFootprint}
    {idx : RegName} {start stop step : Nat} {body rest : List Stmt}
    {s : BlockState} {Q : BlockState → Prop}
    (hstep : step ≠ 0)
    (Pinv : Nat → BlockState → Prop)
    (hinit : Pinv start s)
    (hbody : ∀ cur u, cur < stop → Pinv cur u →
      StmtsStruct R W (fun _ => False) body (u.setReg idx .nat [] (Tile.scalar cur))
        (fun u' => Pinv (cur + step) u'))
    (hrest : ∀ final u, stop ≤ final → Pinv final u →
      u.pids = s.pids → u.numPids = s.numPids → u.undef = s.undef →
      StmtsStruct R W Hit rest u Q) :
    StmtsStruct R W Hit (.forRange idx start stop step body :: rest) s Q := by
  obtain ⟨final, u, hloop, hwL, hpL, hnpL, huL, hfin, hPfin, hlocL⟩ :=
    forRangeAux_struct (StepHit := fun _ _ => False) hstep hbody start s hinit
  obtain ⟨t, ht, hwR, hpR, hnpR, huR, hQ, hlocR⟩ := hrest final u hfin hPfin hpL hnpL huL
  have hstepStmt : stepStmt (.forRange idx start stop step body) s = some u := by
    simpa [stepForRangeAux.forRange_unfold] using hloop
  refine ⟨t, (stepStmts.cons_some hstepStmt).trans ht, BlockState.writeWithin_trans hwL hwR,
    hpR.trans hpL, hnpR.trans hnpL, huR.trans huL, hQ, ?_⟩
  intro P s₂ hRP hag
  obtain ⟨u₂, hloop₂, hagU⟩ := hlocL P s₂ hRP hag
  have hagU' : u.AgreeOn (fun r o => P (r, o)) u₂ :=
    agreeOn_mono (fun _ h => Or.inl h) hagU
  obtain ⟨t₂, ht₂, hagT⟩ := hlocR P u₂ hRP hagU'
  have hstepStmt₂ : stepStmt (.forRange idx start stop step body) s₂ = some u₂ := by
    simpa [stepForRangeAux.forRange_unfold] using hloop₂
  exact ⟨t₂, (stepStmts.cons_some hstepStmt₂).trans ht₂, hagT⟩

private theorem StmtsStruct.forRange_cons_hit {R W Hit : WriteFootprint}
    {idx : RegName} {start stop step : Nat} {body rest : List Stmt}
    {s : BlockState} {Q : BlockState → Prop}
    (hstep : step ≠ 0)
    (StepHit : Nat → WriteFootprint)
    (Pinv : Nat → BlockState → Prop)
    (hinit : Pinv start s)
    (hbody : ∀ cur u, cur < stop → Pinv cur u →
      StmtsStruct R W (StepHit cur) body (u.setReg idx .nat [] (Tile.scalar cur))
        (fun u' => Pinv (cur + step) u'))
    (hrest : ∀ final u, stop ≤ final → Pinv final u →
      u.pids = s.pids → u.numPids = s.numPids → u.undef = s.undef →
      StmtsStruct R W (fun a => Hit a ∧ ¬ ∃ k : Nat, start + k * step < stop ∧ StepHit (start + k * step) a) rest u Q) :
    StmtsStruct R W Hit (.forRange idx start stop step body :: rest) s Q := by
  obtain ⟨final, u, hloop, hwL, hpL, hnpL, huL, hfin, hPfin, hlocL⟩ :=
    forRangeAux_struct (StepHit := StepHit) hstep hbody start s hinit
  obtain ⟨t, ht, hwR, hpR, hnpR, huR, hQ, hlocR⟩ := hrest final u hfin hPfin hpL hnpL huL
  have hstepStmt : stepStmt (.forRange idx start stop step body) s = some u := by
    simpa [stepForRangeAux.forRange_unfold] using hloop
  refine ⟨t, (stepStmts.cons_some hstepStmt).trans ht, BlockState.writeWithin_trans hwL hwR,
    hpR.trans hpL, hnpR.trans hnpL, huR.trans huL, hQ, ?_⟩
  intro P s₂ hRP hag
  let LoopHit : WriteFootprint := fun a => ∃ k : Nat, start + k * step < stop ∧ StepHit (start + k * step) a
  obtain ⟨u₂, hloop₂, hagU⟩ := hlocL P s₂ hRP hag
  obtain ⟨t₂, ht₂, hagT⟩ := hlocR (fun a => P a ∨ LoopHit a) u₂ (fun a ha => Or.inl (hRP a ha)) hagU
  have hstepStmt₂ : stepStmt (.forRange idx start stop step body) s₂ = some u₂ := by
    simpa [stepForRangeAux.forRange_unfold] using hloop₂
  refine ⟨t₂, (stepStmts.cons_some hstepStmt₂).trans ht₂, agreeOn_mono ?_ hagT⟩
  intro a h
  rcases h with hPa | hHit
  · exact Or.inl (Or.inl hPa)
  · by_cases hL : LoopHit a
    · exact Or.inl (Or.inr hL)
    · exact Or.inr ⟨hHit, hL⟩

private theorem StmtsStruct.forRangeInt_cons {R W Hit : WriteFootprint}
    {idx : RegName} {startOp stopOp : Op .int []} {stepOp : Op .nat []} {body rest : List Stmt}
    {sv ev : Tile .int []} {stv : Tile .nat []} {s : BlockState} {Q : BlockState → Prop}
    (hstart : evalOp startOp s = some sv) (hstartRead : startOp.ReadsWithin R s)
    (hstop : evalOp stopOp s = some ev) (hstopRead : stopOp.ReadsWithin R s)
    (hstep : evalOp stepOp s = some stv) (hstepRead : stepOp.ReadsWithin R s)
    (hstepPos : (stv.data PUnit.unit : Nat) ≠ 0)
    (Pinv : Int → BlockState → Prop)
    (hinit : Pinv (sv.data PUnit.unit) s)
    (hbody : ∀ (cur : Int) u, cur < (ev.data PUnit.unit : Int) → Pinv cur u →
      StmtsStruct R W (fun _ => False) body (u.setReg idx .int [] (Tile.scalar cur))
        (fun u' => Pinv (cur + (stv.data PUnit.unit : Nat)) u'))
    (hrest : ∀ (final : Int) u, (ev.data PUnit.unit : Int) ≤ final → Pinv final u →
      u.pids = s.pids → u.numPids = s.numPids → u.undef = s.undef →
      StmtsStruct R W Hit rest u Q) :
    StmtsStruct R W Hit (.forRangeInt idx startOp stopOp stepOp body :: rest) s Q := by
  obtain ⟨final, u, hloop, hwL, hpL, hnpL, huL, hfin, hPfin, hlocL⟩ :=
    forRangeIntAux_struct (StepHit := fun _ _ => False) hstepPos hbody (sv.data PUnit.unit) s hinit
  obtain ⟨t, ht, hwR, hpR, hnpR, huR, hQ, hlocR⟩ := hrest final u hfin hPfin hpL hnpL huL
  have hstepStmt : stepStmt (.forRangeInt idx startOp stopOp stepOp body) s = some u := by
    simp only [stepForRangeIntAux.forRangeInt_unfold, hstart, hstop, hstep,
      Option.bind_eq_bind, Option.bind_some]
    exact hloop
  refine ⟨t, (stepStmts.cons_some hstepStmt).trans ht, BlockState.writeWithin_trans hwL hwR,
    hpR.trans hpL, hnpR.trans hnpL, huR.trans huL, hQ, ?_⟩
  intro P s₂ hRP hag
  have hagR : s.AgreeOn (fun r o => R (r, o)) s₂ := agreeOn_mono hRP hag
  have hs₂ : evalOp startOp s₂ = some sv := (hstartRead s₂ hagR).trans hstart
  have he₂ : evalOp stopOp s₂ = some ev := (hstopRead s₂ hagR).trans hstop
  have hst₂ : evalOp stepOp s₂ = some stv := (hstepRead s₂ hagR).trans hstep
  obtain ⟨u₂, hloop₂, hagU⟩ := hlocL P s₂ hRP hag
  have hagU' : u.AgreeOn (fun r o => P (r, o)) u₂ := agreeOn_mono (fun _ h => Or.inl h) hagU
  obtain ⟨t₂, ht₂, hagT⟩ := hlocR P u₂ hRP hagU'
  have hstepStmt₂ : stepStmt (.forRangeInt idx startOp stopOp stepOp body) s₂ = some u₂ := by
    simp only [stepForRangeIntAux.forRangeInt_unfold, hs₂, he₂, hst₂,
      Option.bind_eq_bind, Option.bind_some]
    exact hloop₂
  exact ⟨t₂, (stepStmts.cons_some hstepStmt₂).trans ht₂, hagT⟩

private theorem StmtsStruct.forRangeInt_cons_hit {R W Hit : WriteFootprint}
    {idx : RegName} {startOp stopOp : Op .int []} {stepOp : Op .nat []} {body rest : List Stmt}
    {sv ev : Tile .int []} {stv : Tile .nat []} {s : BlockState} {Q : BlockState → Prop}
    (hstart : evalOp startOp s = some sv) (hstartRead : startOp.ReadsWithin R s)
    (hstop : evalOp stopOp s = some ev) (hstopRead : stopOp.ReadsWithin R s)
    (hstep : evalOp stepOp s = some stv) (hstepRead : stepOp.ReadsWithin R s)
    (hstepPos : (stv.data PUnit.unit : Nat) ≠ 0)
    (StepHit : Int → WriteFootprint)
    (Pinv : Int → BlockState → Prop)
    (hinit : Pinv (sv.data PUnit.unit) s)
    (hbody : ∀ (cur : Int) u, cur < (ev.data PUnit.unit : Int) → Pinv cur u →
      StmtsStruct R W (StepHit cur) body (u.setReg idx .int [] (Tile.scalar cur))
        (fun u' => Pinv (cur + (stv.data PUnit.unit : Nat)) u'))
    (hrest : ∀ (final : Int) u, (ev.data PUnit.unit : Int) ≤ final → Pinv final u →
      u.pids = s.pids → u.numPids = s.numPids → u.undef = s.undef →
      StmtsStruct R W
        (fun a => Hit a ∧ ¬ ∃ k : Nat,
          (sv.data PUnit.unit : Int) + ((k * (stv.data PUnit.unit : Nat) : Nat) : Int) < (ev.data PUnit.unit : Int) ∧
          StepHit ((sv.data PUnit.unit : Int) + ((k * (stv.data PUnit.unit : Nat) : Nat) : Int)) a)
        rest u Q) :
    StmtsStruct R W Hit (.forRangeInt idx startOp stopOp stepOp body :: rest) s Q := by
  obtain ⟨final, u, hloop, hwL, hpL, hnpL, huL, hfin, hPfin, hlocL⟩ :=
    forRangeIntAux_struct (StepHit := StepHit) hstepPos hbody (sv.data PUnit.unit) s hinit
  obtain ⟨t, ht, hwR, hpR, hnpR, huR, hQ, hlocR⟩ := hrest final u hfin hPfin hpL hnpL huL
  have hstepStmt : stepStmt (.forRangeInt idx startOp stopOp stepOp body) s = some u := by
    simp only [stepForRangeIntAux.forRangeInt_unfold, hstart, hstop, hstep,
      Option.bind_eq_bind, Option.bind_some]
    exact hloop
  refine ⟨t, (stepStmts.cons_some hstepStmt).trans ht, BlockState.writeWithin_trans hwL hwR,
    hpR.trans hpL, hnpR.trans hnpL, huR.trans huL, hQ, ?_⟩
  intro P s₂ hRP hag
  have hagR : s.AgreeOn (fun r o => R (r, o)) s₂ := agreeOn_mono hRP hag
  have hs₂ : evalOp startOp s₂ = some sv := (hstartRead s₂ hagR).trans hstart
  have he₂ : evalOp stopOp s₂ = some ev := (hstopRead s₂ hagR).trans hstop
  have hst₂ : evalOp stepOp s₂ = some stv := (hstepRead s₂ hagR).trans hstep
  let LoopHit : WriteFootprint := fun a =>
    ∃ k : Nat, (sv.data PUnit.unit : Int) + ((k * (stv.data PUnit.unit : Nat) : Nat) : Int) < (ev.data PUnit.unit : Int) ∧
      StepHit ((sv.data PUnit.unit : Int) + ((k * (stv.data PUnit.unit : Nat) : Nat) : Int)) a
  obtain ⟨u₂, hloop₂, hagU⟩ := hlocL P s₂ hRP hag
  obtain ⟨t₂, ht₂, hagT⟩ := hlocR (fun a => P a ∨ LoopHit a) u₂ (fun a ha => Or.inl (hRP a ha)) hagU
  have hstepStmt₂ : stepStmt (.forRangeInt idx startOp stopOp stepOp body) s₂ = some u₂ := by
    simp only [stepForRangeIntAux.forRangeInt_unfold, hs₂, he₂, hst₂,
      Option.bind_eq_bind, Option.bind_some]
    exact hloop₂
  refine ⟨t₂, (stepStmts.cons_some hstepStmt₂).trans ht₂, agreeOn_mono ?_ hagT⟩
  intro a h
  rcases h with hPa | hHit
  · exact Or.inl (Or.inl hPa)
  · by_cases hL : LoopHit a
    · exact Or.inl (Or.inr hL)
    · exact Or.inr ⟨hHit, hL⟩

private theorem StmtsStruct.ifThen_constBool_hit {R W Hit : WriteFootprint}
    {flag : Bool} {body rest : List Stmt} {s : BlockState} {Q Inv : BlockState → Prop}
    (HitBranch : WriteFootprint)
    (hthen : flag = Bool.true → StmtsStruct R W HitBranch body s Inv)
    (helse : flag = Bool.false → Inv s)
    (hrest : ∀ u, Inv u → u.pids = s.pids → u.numPids = s.numPids → u.undef = s.undef →
      StmtsStruct R W (fun a => Hit a ∧ ¬ (flag = Bool.true ∧ HitBranch a)) rest u Q) :
    StmtsStruct R W Hit (.ifThen (.constBool flag) body :: rest) s Q := by
  cases flag
  · obtain ⟨t, ht, hwR, hpR, hnpR, huR, hQ, hlocR⟩ := hrest s (helse rfl) rfl rfl rfl
    have hstep : ∀ st : BlockState, stepStmt (.ifThen (.constBool Bool.false) body) st = some st := fun st => by
      simp only [stepStmt, evalOp, Option.bind_eq_bind, Option.bind_some, Tile.scalar,
        Bool.false_eq_true, ↓reduceIte]
    refine ⟨t, (stepStmts.cons_some (hstep s)).trans ht, hwR, hpR, hnpR, huR, hQ, ?_⟩
    intro P s₂ hRP hag
    obtain ⟨t₂, ht₂, hagT⟩ := hlocR P s₂ hRP hag
    refine ⟨t₂, (stepStmts.cons_some (hstep s₂)).trans ht₂, agreeOn_mono ?_ hagT⟩
    intro a h
    rcases h with hPa | hHit
    · exact Or.inl hPa
    · exact Or.inr ⟨hHit, fun ⟨hft, _⟩ => Bool.noConfusion hft⟩
  · obtain ⟨u, hu, hwB, hpB, hnpB, huB, hInv, hlocB⟩ := hthen rfl
    obtain ⟨t, ht, hwR, hpR, hnpR, huR, hQ, hlocR⟩ := hrest u hInv hpB hnpB huB
    have hstep : stepStmt (.ifThen (.constBool Bool.true) body) s = some u := by
      simp only [stepStmt, evalOp, Option.bind_eq_bind, Option.bind_some, Tile.scalar, ↓reduceIte]
      exact hu
    refine ⟨t, (stepStmts.cons_some hstep).trans ht, BlockState.writeWithin_trans hwB hwR,
      hpR.trans hpB, hnpR.trans hnpB, huR.trans huB, hQ, ?_⟩
    intro P s₂ hRP hag
    obtain ⟨u₂, hu₂, hagU⟩ := hlocB P s₂ hRP hag
    obtain ⟨t₂, ht₂, hagT⟩ := hlocR (fun a => P a ∨ HitBranch a) u₂ (fun a ha => Or.inl (hRP a ha)) hagU
    have hstep₂ : stepStmt (.ifThen (.constBool Bool.true) body) s₂ = some u₂ := by
      simp only [stepStmt, evalOp, Option.bind_eq_bind, Option.bind_some, Tile.scalar, ↓reduceIte]
      exact hu₂
    refine ⟨t₂, (stepStmts.cons_some hstep₂).trans ht₂, agreeOn_mono ?_ hagT⟩
    intro a h
    rcases h with hPa | hHit
    · exact Or.inl (Or.inl hPa)
    · by_cases hB : HitBranch a
      · exact Or.inl (Or.inr hB)
      · exact Or.inr ⟨hHit, fun ⟨_, hb'⟩ => hB hb'⟩

private theorem StmtsStruct.ifThen_constBool {R W Hit : WriteFootprint}
    {flag : Bool} {body rest : List Stmt} {s : BlockState} {Q Inv : BlockState → Prop}
    (hthen : flag = Bool.true → StmtsStruct R W (fun _ => False) body s Inv)
    (helse : flag = Bool.false → Inv s)
    (hrest : ∀ u, Inv u → u.pids = s.pids → u.numPids = s.numPids → u.undef = s.undef →
      StmtsStruct R W Hit rest u Q) :
    StmtsStruct R W Hit (.ifThen (.constBool flag) body :: rest) s Q := by
  apply StmtsStruct.ifThen_constBool_hit (fun _ => False) hthen helse
  intro u hInv hp hnp hu
  obtain ⟨t, ht, hw, hp', hnp', hu', hQ, hloc⟩ := hrest u hInv hp hnp hu
  refine ⟨t, ht, hw, hp', hnp', hu', hQ, fun P s₂ hRP hag => ?_⟩
  obtain ⟨t₂, ht₂, hagT⟩ := hloc P s₂ hRP hag
  exact ⟨t₂, ht₂, agreeOn_mono (fun _ h => Or.elim h Or.inl (fun hh => Or.inr hh.1)) hagT⟩

private theorem StmtsStruct.ifThenElse_constBool {R W Hit : WriteFootprint}
    {flag : Bool} {tb eb rest : List Stmt} {s : BlockState} {Q Inv : BlockState → Prop}
    (hthen : flag = Bool.true → StmtsStruct R W (fun _ => False) tb s Inv)
    (helse : flag = Bool.false → StmtsStruct R W (fun _ => False) eb s Inv)
    (hrest : ∀ u, Inv u → u.pids = s.pids → u.numPids = s.numPids → u.undef = s.undef →
      StmtsStruct R W Hit rest u Q) :
    StmtsStruct R W Hit (.ifThenElse (.constBool flag) tb eb :: rest) s Q := by
  cases flag
  · obtain ⟨u, hu, hwB, hpB, hnpB, huB, hInv, hlocB⟩ := helse rfl
    obtain ⟨t, ht, hwR, hpR, hnpR, huR, hQ, hlocR⟩ := hrest u hInv hpB hnpB huB
    have hstep : stepStmt (.ifThenElse (.constBool Bool.false) tb eb) s = some u := by
      simp only [stepStmt, evalOp, Option.bind_eq_bind, Option.bind_some, Tile.scalar,
        Bool.false_eq_true, ↓reduceIte]
      exact hu
    refine ⟨t, (stepStmts.cons_some hstep).trans ht, BlockState.writeWithin_trans hwB hwR,
      hpR.trans hpB, hnpR.trans hnpB, huR.trans huB, hQ, ?_⟩
    intro P s₂ hRP hag
    obtain ⟨u₂, hu₂, hagU⟩ := hlocB P s₂ hRP hag
    obtain ⟨t₂, ht₂, hagT⟩ := hlocR P u₂ hRP (agreeOn_mono (fun _ h => Or.inl h) hagU)
    have hstep₂ : stepStmt (.ifThenElse (.constBool Bool.false) tb eb) s₂ = some u₂ := by
      simp only [stepStmt, evalOp, Option.bind_eq_bind, Option.bind_some, Tile.scalar,
        Bool.false_eq_true, ↓reduceIte]
      exact hu₂
    exact ⟨t₂, (stepStmts.cons_some hstep₂).trans ht₂, hagT⟩
  · obtain ⟨u, hu, hwB, hpB, hnpB, huB, hInv, hlocB⟩ := hthen rfl
    obtain ⟨t, ht, hwR, hpR, hnpR, huR, hQ, hlocR⟩ := hrest u hInv hpB hnpB huB
    have hstep : stepStmt (.ifThenElse (.constBool Bool.true) tb eb) s = some u := by
      simp only [stepStmt, evalOp, Option.bind_eq_bind, Option.bind_some, Tile.scalar, ↓reduceIte]
      exact hu
    refine ⟨t, (stepStmts.cons_some hstep).trans ht, BlockState.writeWithin_trans hwB hwR,
      hpR.trans hpB, hnpR.trans hnpB, huR.trans huB, hQ, ?_⟩
    intro P s₂ hRP hag
    obtain ⟨u₂, hu₂, hagU⟩ := hlocB P s₂ hRP hag
    obtain ⟨t₂, ht₂, hagT⟩ := hlocR P u₂ hRP (agreeOn_mono (fun _ h => Or.inl h) hagU)
    have hstep₂ : stepStmt (.ifThenElse (.constBool Bool.true) tb eb) s₂ = some u₂ := by
      simp only [stepStmt, evalOp, Option.bind_eq_bind, Option.bind_some, Tile.scalar, ↓reduceIte]
      exact hu₂
    exact ⟨t₂, (stepStmts.cons_some hstep₂).trans ht₂, hagT⟩

private theorem StmtsStruct.ifThenElse_notConstBool_hit {R W Hit : WriteFootprint}
    {b : Bool} {tb eb rest : List Stmt} {s : BlockState} {Q Inv : BlockState → Prop}
    (HitThen : WriteFootprint)
    (hthen : b = Bool.false → StmtsStruct R W HitThen tb s Inv)
    (helse : b = Bool.true → StmtsStruct R W (fun _ => False) eb s Inv)
    (hrest : ∀ u, Inv u → u.pids = s.pids → u.numPids = s.numPids → u.undef = s.undef →
      StmtsStruct R W (fun a => Hit a ∧ ¬ (b = Bool.false ∧ HitThen a)) rest u Q) :
    StmtsStruct R W Hit (.ifThenElse (.boolNot (.constBool b)) tb eb :: rest) s Q := by
  cases b
  · obtain ⟨u, hu, hwB, hpB, hnpB, huB, hInv, hlocB⟩ := hthen rfl
    obtain ⟨t, ht, hwR, hpR, hnpR, huR, hQ, hlocR⟩ := hrest u hInv hpB hnpB huB
    have hstep : stepStmt (.ifThenElse (.boolNot (.constBool Bool.false)) tb eb) s = some u := by
      simp only [stepStmt, evalOp, Option.bind_eq_bind, Option.bind_some, Tile.uop, Tile.scalar,
        Bool.not_false, ↓reduceIte]
      exact hu
    refine ⟨t, (stepStmts.cons_some hstep).trans ht, BlockState.writeWithin_trans hwB hwR,
      hpR.trans hpB, hnpR.trans hnpB, huR.trans huB, hQ, ?_⟩
    intro P s₂ hRP hag
    obtain ⟨u₂, hu₂, hagU⟩ := hlocB P s₂ hRP hag
    obtain ⟨t₂, ht₂, hagT⟩ := hlocR (fun a => P a ∨ HitThen a) u₂ (fun a ha => Or.inl (hRP a ha)) hagU
    have hstep₂ : stepStmt (.ifThenElse (.boolNot (.constBool Bool.false)) tb eb) s₂ = some u₂ := by
      simp only [stepStmt, evalOp, Option.bind_eq_bind, Option.bind_some, Tile.uop, Tile.scalar,
        Bool.not_false, ↓reduceIte]
      exact hu₂
    refine ⟨t₂, (stepStmts.cons_some hstep₂).trans ht₂, agreeOn_mono ?_ hagT⟩
    intro a h
    rcases h with hPa | hHit
    · exact Or.inl (Or.inl hPa)
    · by_cases hT : HitThen a
      · exact Or.inl (Or.inr hT)
      · exact Or.inr ⟨hHit, fun ⟨_, ht'⟩ => hT ht'⟩
  · obtain ⟨u, hu, hwB, hpB, hnpB, huB, hInv, hlocB⟩ := helse rfl
    obtain ⟨t, ht, hwR, hpR, hnpR, huR, hQ, hlocR⟩ := hrest u hInv hpB hnpB huB
    have hstep : stepStmt (.ifThenElse (.boolNot (.constBool Bool.true)) tb eb) s = some u := by
      simp only [stepStmt, evalOp, Option.bind_eq_bind, Option.bind_some, Tile.uop, Tile.scalar,
        Bool.not_true, Bool.false_eq_true, ↓reduceIte]
      exact hu
    refine ⟨t, (stepStmts.cons_some hstep).trans ht, BlockState.writeWithin_trans hwB hwR,
      hpR.trans hpB, hnpR.trans hnpB, huR.trans huB, hQ, ?_⟩
    intro P s₂ hRP hag
    obtain ⟨u₂, hu₂, hagU⟩ := hlocB P s₂ hRP hag
    obtain ⟨t₂, ht₂, hagT⟩ := hlocR P u₂ hRP (agreeOn_mono (fun _ h => Or.inl h) hagU)
    have hstep₂ : stepStmt (.ifThenElse (.boolNot (.constBool Bool.true)) tb eb) s₂ = some u₂ := by
      simp only [stepStmt, evalOp, Option.bind_eq_bind, Option.bind_some, Tile.uop, Tile.scalar,
        Bool.not_true, Bool.false_eq_true, ↓reduceIte]
      exact hu₂
    refine ⟨t₂, (stepStmts.cons_some hstep₂).trans ht₂, agreeOn_mono ?_ hagT⟩
    intro a h
    rcases h with hPa | hHit
    · exact Or.inl hPa
    · exact Or.inr ⟨hHit, fun ⟨hbf, _⟩ => Bool.noConfusion hbf⟩

private theorem StmtsStruct.ifThenElse_join {R W Hit : WriteFootprint}
    {cond : Op .bool []} {vc : Tile .bool []} {tb eb rest : List Stmt}
    {s : BlockState} {Q Inv : BlockState → Prop}
    (hc : evalOp cond s = some vc) (hcRead : cond.ReadsWithin R s)
    (hthen : vc.data PUnit.unit = Bool.true → StmtsStruct R W (fun _ => False) tb s Inv)
    (helse : vc.data PUnit.unit = Bool.false → StmtsStruct R W (fun _ => False) eb s Inv)
    (hrest : ∀ u, Inv u → u.pids = s.pids → u.numPids = s.numPids → u.undef = s.undef →
      StmtsStruct R W Hit rest u Q) :
    StmtsStruct R W Hit (.ifThenElse cond tb eb :: rest) s Q := by
  cases hb : vc.data PUnit.unit
  · obtain ⟨u, hu, hwB, hpB, hnpB, huB, hInv, hlocB⟩ := helse hb
    obtain ⟨t, ht, hwR, hpR, hnpR, huR, hQ, hlocR⟩ := hrest u hInv hpB hnpB huB
    have hstep : stepStmt (.ifThenElse cond tb eb) s = some u := by
      simp only [stepStmt, hc, Option.bind_eq_bind, Option.bind_some, hb, Bool.false_eq_true, ↓reduceIte]
      exact hu
    refine ⟨t, (stepStmts.cons_some hstep).trans ht, BlockState.writeWithin_trans hwB hwR,
      hpR.trans hpB, hnpR.trans hnpB, huR.trans huB, hQ, ?_⟩
    intro P s₂ hRP hag
    have hc₂ : evalOp cond s₂ = some vc := (hcRead s₂ (agreeOn_mono hRP hag)).trans hc
    obtain ⟨u₂, hu₂, hagU⟩ := hlocB P s₂ hRP hag
    obtain ⟨t₂, ht₂, hagT⟩ := hlocR P u₂ hRP (agreeOn_mono (fun _ h => Or.inl h) hagU)
    have hstep₂ : stepStmt (.ifThenElse cond tb eb) s₂ = some u₂ := by
      simp only [stepStmt, hc₂, Option.bind_eq_bind, Option.bind_some, hb, Bool.false_eq_true, ↓reduceIte]
      exact hu₂
    exact ⟨t₂, (stepStmts.cons_some hstep₂).trans ht₂, hagT⟩
  · obtain ⟨u, hu, hwB, hpB, hnpB, huB, hInv, hlocB⟩ := hthen hb
    obtain ⟨t, ht, hwR, hpR, hnpR, huR, hQ, hlocR⟩ := hrest u hInv hpB hnpB huB
    have hstep : stepStmt (.ifThenElse cond tb eb) s = some u := by
      simp only [stepStmt, hc, Option.bind_eq_bind, Option.bind_some, hb, ↓reduceIte]
      exact hu
    refine ⟨t, (stepStmts.cons_some hstep).trans ht, BlockState.writeWithin_trans hwB hwR,
      hpR.trans hpB, hnpR.trans hnpB, huR.trans huB, hQ, ?_⟩
    intro P s₂ hRP hag
    have hc₂ : evalOp cond s₂ = some vc := (hcRead s₂ (agreeOn_mono hRP hag)).trans hc
    obtain ⟨u₂, hu₂, hagU⟩ := hlocB P s₂ hRP hag
    obtain ⟨t₂, ht₂, hagT⟩ := hlocR P u₂ hRP (agreeOn_mono (fun _ h => Or.inl h) hagU)
    have hstep₂ : stepStmt (.ifThenElse cond tb eb) s₂ = some u₂ := by
      simp only [stepStmt, hc₂, Option.bind_eq_bind, Option.bind_some, hb, ↓reduceIte]
      exact hu₂
    exact ⟨t₂, (stepStmts.cons_some hstep₂).trans ht₂, hagT⟩

/-- Lift a per-program `StmtsStruct` proof into a full whole-grid `GridStructural` contract. -/
private theorem mkGridStructural
    (ck : ComputeKernel) (g : Grid) (s : BlockState)
    (halg : ck.toAlgorithm? = Except.ok ck.toAlgKernel)
    (writes readDom : GridIndex g → WriteFootprint)
    (hprog : ∀ (st : BlockState) (idx : GridIndex g),
      st.regs = s.regs → st.undef = s.undef →
      StmtsStruct (readDom idx) (writes idx) (writes idx)
        ck.toAlgKernel.body (st.withGridIndex idx) (fun _ => True))
    (hdisj : ∀ i j : GridIndex g, i ≠ j → WriteFootprint.disjoint (writes i) (writes j)) :
    GridStructural ck g s writes readDom := by
  refine GridStructural.ofProgram halg (fun st idx hregs hundef => ?_) hdisj
  obtain ⟨F, hExec, hWrite, _, _, _, _, hLoc⟩ := hprog st idx hregs hundef
  refine ⟨F, hExec, hWrite, fun m hAgree => ?_⟩
  let s₂ : BlockState := { st.withGridIndex idx with mem := m }
  have hag : (st.withGridIndex idx).AgreeOn (fun r o => readDom idx (r, o)) s₂ :=
    ⟨fun r o hr => (hAgree r o hr).symm, rfl, rfl, rfl, rfl⟩
  obtain ⟨F', hExec', hAgreeF⟩ := hLoc (readDom idx) s₂ (fun _ h => h) hag
  exact ⟨F', hExec', fun r o hown => (hAgreeF.mem (Or.inr hown)).symm⟩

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

private theorem div_mod_cover_nat {c B N : Nat} (hB : 0 < B) (hc : c < N) :
    0 + c / B * B < N ∧ 0 + c / B * B + (⟨c % B, Nat.mod_lt c hB⟩ : Fin B).val = c := by
  have hdm := Nat.div_add_mod c B
  rw [Nat.mul_comm] at hdm
  exact ⟨by omega, by dsimp; omega⟩

private theorem div_mod_cover_int {c B N : Nat} (hB : 0 < B) (hc : c < N) :
    (0 : Int) + ((c / B * B : Nat) : Int) < (N : Int) ∧
    (0 : Int) + ((c / B * B : Nat) : Int) + ((⟨c % B, Nat.mod_lt c hB⟩ : Fin B).val : Int) < (N : Int) ∧
    ((0 : Int) + ((c / B * B : Nat) : Int) + ((⟨c % B, Nat.mod_lt c hB⟩ : Fin B).val : Int)).toNat = c := by
  have hdm : c / B * B + c % B = c := by
    have := Nat.div_add_mod c B
    rw [Nat.mul_comm] at this
    exact this
  have hsum : (0 : Int) + ((c / B * B : Nat) : Int) + ((⟨c % B, Nat.mod_lt c hB⟩ : Fin B).val : Int) = (c : Int) := by
    dsimp only
    rw [Int.zero_add, ← Int.natCast_add, hdm]
  refine ⟨by rw [Int.zero_add]; exact_mod_cast (by omega : c / B * B < N), ?_, ?_⟩
  · rw [hsum]; exact_mod_cast hc
  · rw [hsum, Int.toNat_natCast]

private theorem readsWithin_const (R : WriteFootprint) (s : BlockState) (c : ℝ) :
    (Op.const c).ReadsWithin R s := fun _ _ => by simp only [evalOp]
private theorem readsWithin_constFloat (R : WriteFootprint) (s : BlockState) (fd : FloatDType) (c : ℝ) :
    (Op.constFloat fd c).ReadsWithin R s := fun _ _ => by simp only [evalOp]
private theorem readsWithin_constNat (R : WriteFootprint) (s : BlockState) (n : Nat) :
    (Op.constNat n).ReadsWithin R s := fun _ _ => by simp only [evalOp]
private theorem readsWithin_constInt (R : WriteFootprint) (s : BlockState) (n : Int) :
    (Op.constInt n).ReadsWithin R s := fun _ _ => by simp only [evalOp]
private theorem readsWithin_constBool (R : WriteFootprint) (s : BlockState) (x : Bool) :
    (Op.constBool x).ReadsWithin R s := fun _ _ => by simp only [evalOp]
private theorem readsWithin_programId (R : WriteFootprint) (s : BlockState) (ax : Nat) :
    (Op.programId ax).ReadsWithin R s := fun _ hag => by simp only [evalOp, hag.pids]
private theorem readsWithin_arange (R : WriteFootprint) (s : BlockState) (n : Nat) :
    (Op.arange n).ReadsWithin R s := fun _ _ => by simp only [evalOp]
private theorem readsWithin_ptrBase (R : WriteFootprint) (s : BlockState) (r : RegionName) :
    (Op.ptrBase r).ReadsWithin R s := fun _ _ => by simp only [evalOp]
private theorem readsWithin_ref (R : WriteFootprint) (s : BlockState)
    (d : TileDType) (sh : TileShape) (nm : RegName) :
    (Op.ref d sh nm).ReadsWithin R s := fun _ hag => by simp only [evalOp, hag.regs]
private theorem readsWithin_broadcast {R : WriteFootprint} {s : BlockState} {d : TileDType}
    {sh : TileShape} {e : Op d []} (h : e.ReadsWithin R s) :
    (Op.broadcast e sh).ReadsWithin R s := fun s₂ hag => by simp only [evalOp, h s₂ hag]
private theorem readsWithin_full {R : WriteFootprint} {s : BlockState} {d : TileDType}
    {sh : TileShape} {e : Op d []} (h : e.ReadsWithin R s) :
    (Op.full sh e).ReadsWithin R s := fun s₂ hag => by simp only [evalOp, h s₂ hag]
private theorem readsWithin_withPrecision {R : WriteFootprint} {s : BlockState} {fd : FloatDType}
    {prec : IndexComputePrecision} {sh : TileShape} {e : Op fd.toTileDType sh}
    (h : e.ReadsWithin R s) : (Op.withPrecision fd prec e).ReadsWithin R s :=
  fun s₂ hag => by simp only [evalOp, h s₂ hag]
private theorem readsWithin_castFloat {R : WriteFootprint} {s : BlockState} {src dst : FloatDType}
    {sh : TileShape} {e : Op src.toTileDType sh}
    (h : e.ReadsWithin R s) : (Op.castFloat src dst e).ReadsWithin R s :=
  fun s₂ hag => by simp only [evalOp, h s₂ hag]
private theorem readsWithin_castFloat_real {R : WriteFootprint} {s : BlockState} {sh : TileShape}
    {e : Op .real sh} (h : e.ReadsWithin R s) :
    (Op.castFloat .real .real e).ReadsWithin R s := readsWithin_castFloat h
private theorem readsWithin_castNatToInt {R : WriteFootprint} {s : BlockState} {sh : TileShape}
    {e : Op .nat sh} (h : e.ReadsWithin R s) : (Op.castNatToInt e).ReadsWithin R s :=
  fun s₂ hag => by simp only [evalOp, h s₂ hag]
private theorem readsWithin_castIntToNat {R : WriteFootprint} {s : BlockState} {sh : TileShape}
    {e : Op .int sh} (h : e.ReadsWithin R s) : (Op.castIntToNat e).ReadsWithin R s :=
  fun s₂ hag => by simp only [evalOp, h s₂ hag]
private theorem readsWithin_natToReal {R : WriteFootprint} {s : BlockState} {sh : TileShape}
    {e : Op .nat sh} (h : e.ReadsWithin R s) : (Op.natToReal e).ReadsWithin R s :=
  fun s₂ hag => by simp only [evalOp, h s₂ hag]
private theorem readsWithin_intToReal {R : WriteFootprint} {s : BlockState} {sh : TileShape}
    {e : Op .int sh} (h : e.ReadsWithin R s) : (Op.intToReal e).ReadsWithin R s :=
  fun s₂ hag => by simp only [evalOp, h s₂ hag]
private theorem readsWithin_add {R : WriteFootprint} {s : BlockState} {d : TileDType}
    {nd : NumericDType d} {a1 b1 sh : TileShape} {bc : Broadcast a1 b1 sh}
    {x : Op d a1} {y : Op d b1} (hx : x.ReadsWithin R s) (hy : y.ReadsWithin R s) :
    (Op.add nd bc x y).ReadsWithin R s := fun s₂ hag => by simp only [evalOp, hx s₂ hag, hy s₂ hag]
private theorem readsWithin_sub {R : WriteFootprint} {s : BlockState} {d : TileDType}
    {nd : NumericDType d} {a1 b1 sh : TileShape} {bc : Broadcast a1 b1 sh}
    {x : Op d a1} {y : Op d b1} (hx : x.ReadsWithin R s) (hy : y.ReadsWithin R s) :
    (Op.sub nd bc x y).ReadsWithin R s := fun s₂ hag => by simp only [evalOp, hx s₂ hag, hy s₂ hag]
private theorem readsWithin_mul {R : WriteFootprint} {s : BlockState} {d : TileDType}
    {nd : NumericDType d} {a1 b1 sh : TileShape} {bc : Broadcast a1 b1 sh}
    {x : Op d a1} {y : Op d b1} (hx : x.ReadsWithin R s) (hy : y.ReadsWithin R s) :
    (Op.mul nd bc x y).ReadsWithin R s := fun s₂ hag => by simp only [evalOp, hx s₂ hag, hy s₂ hag]
private theorem readsWithin_div {R : WriteFootprint} {s : BlockState} {d : TileDType}
    {nd : NumericDType d} {a1 b1 sh : TileShape} {bc : Broadcast a1 b1 sh}
    {x : Op d a1} {y : Op d b1} (hx : x.ReadsWithin R s) (hy : y.ReadsWithin R s) :
    (Op.div nd bc x y).ReadsWithin R s := fun s₂ hag => by simp only [evalOp, hx s₂ hag, hy s₂ hag]
private theorem readsWithin_mod {R : WriteFootprint} {s : BlockState} {d : TileDType}
    {id : IntegralDType d} {a1 b1 sh : TileShape} {bc : Broadcast a1 b1 sh}
    {x : Op d a1} {y : Op d b1} (hx : x.ReadsWithin R s) (hy : y.ReadsWithin R s) :
    (Op.mod id bc x y).ReadsWithin R s := fun s₂ hag => by simp only [evalOp, hx s₂ hag, hy s₂ hag]
private theorem readsWithin_sqrt {R : WriteFootprint} {s : BlockState} {sh : TileShape}
    {e : Op .real sh} (h : e.ReadsWithin R s) : (Op.sqrt e).ReadsWithin R s :=
  fun s₂ hag => by simp only [evalOp, h s₂ hag]
private theorem readsWithin_rsqrt {R : WriteFootprint} {s : BlockState} {sh : TileShape}
    {e : Op .real sh} (h : e.ReadsWithin R s) : (Op.rsqrt e).ReadsWithin R s :=
  fun s₂ hag => by simp only [evalOp, h s₂ hag]
private theorem readsWithin_libdeviceRsqrt {R : WriteFootprint} {s : BlockState} {sh : TileShape}
    {e : Op .real sh} (h : e.ReadsWithin R s) : (Op.libdeviceRsqrt e).ReadsWithin R s :=
  fun s₂ hag => by simp only [evalOp, h s₂ hag]
private theorem readsWithin_eq {R : WriteFootprint} {s : BlockState} {d : TileDType}
    {cd : ComparableDType d} {a1 b1 sh : TileShape} {bc : Broadcast a1 b1 sh}
    {x : Op d a1} {y : Op d b1} (hx : x.ReadsWithin R s) (hy : y.ReadsWithin R s) :
    (Op.eq cd bc x y).ReadsWithin R s := fun s₂ hag => by simp only [evalOp, hx s₂ hag, hy s₂ hag]
private theorem readsWithin_ne {R : WriteFootprint} {s : BlockState} {d : TileDType}
    {cd : ComparableDType d} {a1 b1 sh : TileShape} {bc : Broadcast a1 b1 sh}
    {x : Op d a1} {y : Op d b1} (hx : x.ReadsWithin R s) (hy : y.ReadsWithin R s) :
    (Op.ne cd bc x y).ReadsWithin R s := fun s₂ hag => by simp only [evalOp, hx s₂ hag, hy s₂ hag]
private theorem readsWithin_lt {R : WriteFootprint} {s : BlockState} {d : TileDType}
    {cd : ComparableDType d} {a1 b1 sh : TileShape} {bc : Broadcast a1 b1 sh}
    {x : Op d a1} {y : Op d b1} (hx : x.ReadsWithin R s) (hy : y.ReadsWithin R s) :
    (Op.lt cd bc x y).ReadsWithin R s := fun s₂ hag => by simp only [evalOp, hx s₂ hag, hy s₂ hag]
private theorem readsWithin_le {R : WriteFootprint} {s : BlockState} {d : TileDType}
    {cd : ComparableDType d} {a1 b1 sh : TileShape} {bc : Broadcast a1 b1 sh}
    {x : Op d a1} {y : Op d b1} (hx : x.ReadsWithin R s) (hy : y.ReadsWithin R s) :
    (Op.le cd bc x y).ReadsWithin R s := fun s₂ hag => by simp only [evalOp, hx s₂ hag, hy s₂ hag]
private theorem readsWithin_gt {R : WriteFootprint} {s : BlockState} {d : TileDType}
    {cd : ComparableDType d} {a1 b1 sh : TileShape} {bc : Broadcast a1 b1 sh}
    {x : Op d a1} {y : Op d b1} (hx : x.ReadsWithin R s) (hy : y.ReadsWithin R s) :
    (Op.gt cd bc x y).ReadsWithin R s := fun s₂ hag => by simp only [evalOp, hx s₂ hag, hy s₂ hag]
private theorem readsWithin_ge {R : WriteFootprint} {s : BlockState} {d : TileDType}
    {cd : ComparableDType d} {a1 b1 sh : TileShape} {bc : Broadcast a1 b1 sh}
    {x : Op d a1} {y : Op d b1} (hx : x.ReadsWithin R s) (hy : y.ReadsWithin R s) :
    (Op.ge cd bc x y).ReadsWithin R s := fun s₂ hag => by simp only [evalOp, hx s₂ hag, hy s₂ hag]
private theorem readsWithin_boolAnd {R : WriteFootprint} {s : BlockState}
    {a1 b1 sh : TileShape} {bc : Broadcast a1 b1 sh}
    {x : Op .bool a1} {y : Op .bool b1} (hx : x.ReadsWithin R s) (hy : y.ReadsWithin R s) :
    (Op.boolAnd bc x y).ReadsWithin R s := fun s₂ hag => by simp only [evalOp, hx s₂ hag, hy s₂ hag]
private theorem readsWithin_boolOr {R : WriteFootprint} {s : BlockState}
    {a1 b1 sh : TileShape} {bc : Broadcast a1 b1 sh}
    {x : Op .bool a1} {y : Op .bool b1} (hx : x.ReadsWithin R s) (hy : y.ReadsWithin R s) :
    (Op.boolOr bc x y).ReadsWithin R s := fun s₂ hag => by simp only [evalOp, hx s₂ hag, hy s₂ hag]
private theorem readsWithin_boolNot {R : WriteFootprint} {s : BlockState} {sh : TileShape}
    {x : Op .bool sh} (hx : x.ReadsWithin R s) : (Op.boolNot x).ReadsWithin R s :=
  fun s₂ hag => by simp only [evalOp, hx s₂ hag]
private theorem readsWithin_where {R : WriteFootprint} {s : BlockState} {d : TileDType} {sh : TileShape}
    {c : Op .bool sh} {x y : Op d sh}
    (hc : c.ReadsWithin R s) (hx : x.ReadsWithin R s) (hy : y.ReadsWithin R s) :
    (Op.where c x y).ReadsWithin R s :=
  fun s₂ hag => by simp only [evalOp, hc s₂ hag, hx s₂ hag, hy s₂ hag]
private theorem readsWithin_ite {R : WriteFootprint} {s : BlockState} {d : TileDType} {sh : TileShape}
    {c : Op .bool []} {x y : Op d sh}
    (hc : c.ReadsWithin R s) (hx : x.ReadsWithin R s) (hy : y.ReadsWithin R s) :
    (Op.ite c x y).ReadsWithin R s :=
  fun s₂ hag => by simp only [evalOp, hc s₂ hag, hx s₂ hag, hy s₂ hag]
private theorem readsWithin_ptrAdd {R : WriteFootprint} {s : BlockState}
    {a1 b1 sh : TileShape} {bc : Broadcast a1 b1 sh}
    {p : Op .ptr a1} {off : Op .nat b1} (hp : p.ReadsWithin R s) (ho : off.ReadsWithin R s) :
    (Op.ptrAdd bc p off).ReadsWithin R s := fun s₂ hag => by simp only [evalOp, hp s₂ hag, ho s₂ hag]
private theorem readsWithin_reduceSum {R : WriteFootprint} {s : BlockState} {sh : TileShape}
    {ax : Fin sh.length} {kd : Bool} {x : Op .real sh}
    (hx : x.ReadsWithin R s) : (Op.reduceSum ax kd x).ReadsWithin R s :=
  fun s₂ hag => by simp only [evalOp, hx s₂ hag]
private theorem readsWithin_reduceSumTyped {R : WriteFootprint} {s : BlockState} {fd : FloatDType}
    {sh : TileShape} {ax : Fin sh.length} {kd : Bool} {x : Op fd.toTileDType sh}
    (hx : x.ReadsWithin R s) : (Op.reduceSumTyped fd ax kd x).ReadsWithin R s :=
  fun s₂ hag => by simp only [evalOp, hx s₂ hag]
private theorem readsWithin_expandDim {R : WriteFootprint} {s : BlockState} {d : TileDType}
    {sh : TileShape} {ax : Fin (sh.length + 1)} {x : Op d sh}
    (hx : x.ReadsWithin R s) : (Op.expandDim ax x).ReadsWithin R s :=
  fun s₂ hag => by rw [evalOp_expandDim, evalOp_expandDim, hx s₂ hag]
private theorem readsWithin_reshape {R : WriteFootprint} {s : BlockState} {d : TileDType}
    {sh1 sh2 : TileShape} {x : Op d sh1}
    (hx : x.ReadsWithin R s) : (Op.reshape sh2 x).ReadsWithin R s :=
  fun s₂ hag => by simp only [evalOp, hx s₂ hag]
private theorem readsWithin_remap {R : WriteFootprint} {s : BlockState} {d : TileDType}
    {sh1 sh2 : TileShape} {f : TileIndex sh2 → TileIndex sh1} {x : Op d sh1}
    (hx : x.ReadsWithin R s) : (Op.remap sh2 f x).ReadsWithin R s :=
  fun s₂ hag => by simp only [evalOp, hx s₂ hag]
private theorem readsWithin_rand {R : WriteFootprint} {s : BlockState} {cfg : Random.SourceProfile}
    {sh : TileShape} {seed : Op .int []} {offs : Op .int sh}
    (hs : seed.ReadsWithin R s) (ho : offs.ReadsWithin R s) :
    (Op.rand cfg seed offs).ReadsWithin R s :=
  fun s₂ hag => by simp only [evalOp, hs s₂ hag, ho s₂ hag]

/-- Parametric ordered-sum `Op.ReadsWithin` for any `WelfordSource.Tree`. -/
private theorem welford_sum_readsWithin {B : Nat} (R : WriteFootprint)
    (input : Op .real [1, B]) (s : BlockState) (hi : input.ReadsWithin R s) :
    ∀ (tree : DSL.WelfordSource.Tree B),
      (DSL.WelfordSource.sumExpression input tree).ReadsWithin R s
  | .leaf _ => readsWithin_remap hi
  | .node l r => readsWithin_add (welford_sum_readsWithin R input s hi l)
      (welford_sum_readsWithin R input s hi r)

/-- Parametric Welford combine `Op.ReadsWithin`. -/
private theorem welford_combine_readsWithin (R : WriteFootprint) (s : BlockState)
    {l r : DSL.WelfordSource.Triple (Op .real [])}
    (hl : l.mean.ReadsWithin R s ∧ l.m2.ReadsWithin R s ∧ l.weight.ReadsWithin R s)
    (hr : r.mean.ReadsWithin R s ∧ r.m2.ReadsWithin R s ∧ r.weight.ReadsWithin R s) :
    let c := DSL.WelfordSource.combine l r
    c.mean.ReadsWithin R s ∧ c.m2.ReadsWithin R s ∧ c.weight.ReadsWithin R s := by
  have hzero := readsWithin_const R s 0.0
  have hdelta : (Op.where (.eq .real .nil l.mean r.mean) (.const 0.0)
      (.sub .real .nil r.mean l.mean)).ReadsWithin R s :=
    readsWithin_where (readsWithin_eq hl.1 hr.1) hzero (readsWithin_sub hr.1 hl.1)
  have hweight : (Op.add .real .nil l.weight r.weight).ReadsWithin R s :=
    readsWithin_add hl.2.2 hr.2.2
  have hratio : (Op.where (.eq .real .nil (Op.add .real .nil l.weight r.weight) (.const 0.0))
      (.const 0.0) (.div .real .nil r.weight (Op.add .real .nil l.weight r.weight))).ReadsWithin R s :=
    readsWithin_where (readsWithin_eq hweight hzero) hzero (readsWithin_div hr.2.2 hweight)
  refine ⟨?_, ?_, hweight⟩
  · exact readsWithin_add hl.1 (readsWithin_mul hdelta hratio)
  · exact readsWithin_add (readsWithin_add hl.2.1 hr.2.1)
      (readsWithin_mul (readsWithin_mul (readsWithin_mul hdelta hdelta) hl.2.2) hratio)

/-- Parametric Welford tree `Op.ReadsWithin` for any `WelfordSource.Tree`. -/
private theorem welford_expr_readsWithin {B : Nat} (R : WriteFootprint)
    (mean m2 weight : Op .real [1, B]) (s : BlockState)
    (hm : mean.ReadsWithin R s) (hm2 : m2.ReadsWithin R s) (hw : weight.ReadsWithin R s) :
    ∀ (tree : DSL.WelfordSource.Tree B),
      let t := DSL.WelfordSource.expressions mean m2 weight tree
      t.mean.ReadsWithin R s ∧ t.m2.ReadsWithin R s ∧ t.weight.ReadsWithin R s
  | .leaf _ => ⟨readsWithin_remap hm, readsWithin_remap hm2, readsWithin_remap hw⟩
  | .node l r =>
      welford_combine_readsWithin R s
        (welford_expr_readsWithin R mean m2 weight s hm hm2 hw l)
        (welford_expr_readsWithin R mean m2 weight s hm hm2 hw r)

/-- Tactic to discharge `Op.ReadsWithin` for any load-free expression. -/
local macro "solve_readsWithin_noload" : tactic =>
  `(tactic| repeat (first
    | assumption
    | exact readsWithin_const _ _ _
    | exact readsWithin_constFloat _ _ _ _
    | exact readsWithin_constNat _ _ _
    | exact readsWithin_constInt _ _ _
    | exact readsWithin_constBool _ _ _
    | exact readsWithin_programId _ _ _
    | exact readsWithin_arange _ _ _
    | exact readsWithin_ptrBase _ _ _
    | exact readsWithin_ref _ _ _ _ _
    | apply readsWithin_broadcast
    | apply readsWithin_full
    | apply readsWithin_withPrecision
    | apply readsWithin_castFloat_real
    | apply readsWithin_castFloat
    | apply readsWithin_castNatToInt
    | apply readsWithin_castIntToNat
    | apply readsWithin_natToReal
    | apply readsWithin_intToReal
    | apply readsWithin_add
    | apply readsWithin_sub
    | apply readsWithin_mul
    | apply readsWithin_div
    | apply readsWithin_mod
    | apply readsWithin_sqrt
    | apply readsWithin_rsqrt
    | apply readsWithin_libdeviceRsqrt
    | apply readsWithin_eq
    | apply readsWithin_ne
    | apply readsWithin_lt
    | apply readsWithin_le
    | apply readsWithin_gt
    | apply readsWithin_ge
    | apply readsWithin_boolAnd
    | apply readsWithin_boolOr
    | apply readsWithin_boolNot
    | apply readsWithin_where
    | apply readsWithin_ite
    | apply readsWithin_ptrAdd
    | apply readsWithin_reduceSum
    | refine readsWithin_reduceSumTyped ?_
    | apply readsWithin_expandDim
    | apply readsWithin_reshape
    | apply readsWithin_remap
    | apply readsWithin_rand
    | apply welford_sum_readsWithin))

/-- Step one opaque non-load assignment statement. -/
local macro "step_opaque_noload" : tactic =>
  `(tactic| (
    apply StmtsStruct.assign_opaque
    focus solve_hasEval
    focus solve_readsWithin_noload
    intro _))

/-! ## Section 1: `fast_layernorm` (Row 1 of Batch 2) -/

/-- Active write footprint for `fast_layernorm` forward program `idx` on a 1D row grid. -/
def fastLayernormWrites (Y r mu : RegionName) (N B : Nat) {M : Nat}
    (idx : GridIndex ⟨[M]⟩) : WriteFootprint :=
  fun a =>
    a = (r, idx.toPids 0) ∨
    a = (mu, idx.toPids 0) ∨
    (a.1 = Y ∧ ∃ c : Fin B, c.val < N ∧ a.2 = idx.toPids 0 * N + c.val)

/-- Per-program input read domain for `fast_layernorm` forward program `idx` on a 1D row grid. -/
def fastLayernormReadDom (X W b : RegionName) (N B : Nat) (hasBias : Bool) {M : Nat}
    (idx : GridIndex ⟨[M]⟩) : WriteFootprint :=
  fun a =>
    (a.1 = X ∧ ∃ c : Fin B, c.val < N ∧ a.2 = idx.toPids 0 * N + c.val) ∨
    (a.1 = W ∧ ∃ c : Fin B, c.val < N ∧ a.2 = c.val) ∨
    (hasBias = Bool.true ∧ a.1 = b ∧ ∃ c : Fin B, c.val < N ∧ a.2 = c.val)

/-- Exact algorithm-layer projection for `fast_layernorm` (`forwardKernel`). -/
theorem fastLayernorm_forward_alg_ok (Y X W b r mu : RegionName) (N B : Nat) (eps : ℝ)
    (hasBias : Bool) :
    (VeriTile.Bench.Repairs.FastLayernorm.forwardKernel Y X W b r mu N B eps hasBias).toAlgorithm? =
      Except.ok (VeriTile.Bench.Repairs.FastLayernorm.forwardKernel Y X W b r mu N B eps hasBias).toAlgKernel :=
  rfl

/-- Whole-grid structural contract for `fast_layernorm` (`forwardKernel`, arbitrary `hasBias : Bool`).
    Zero FP value claims. -/
theorem fastLayernorm_forward_structural (Y X W b r mu : RegionName)
    (hYr : Y ≠ r) (hYmu : Y ≠ mu) (hrmu : r ≠ mu)
    {M N B : Nat} (eps : ℝ) (hasBias : Bool) (s : BlockState) :
    GridStructural
      (VeriTile.Bench.Repairs.FastLayernorm.forwardKernel Y X W b r mu N B eps hasBias)
      ⟨[M]⟩ s (fastLayernormWrites Y r mu N B) (fastLayernormReadDom X W b N B hasBias) := by
  refine mkGridStructural _ ⟨[M]⟩ s (fastLayernorm_forward_alg_ok Y X W b r mu N B eps hasBias)
    (fastLayernormWrites Y r mu N B) (fastLayernormReadDom X W b N B hasBias) ?_ ?_
  · intro st idx _ _
    change StmtsStruct (fastLayernormReadDom X W b N B hasBias idx) (fastLayernormWrites Y r mu N B idx)
      (fastLayernormWrites Y r mu N B idx)
      (VeriTile.Bench.Repairs.FastLayernorm.forwardKernel Y X W b r mu N B eps hasBias).toAlgKernel.body
      (st.withGridIndex idx) (fun _ => True)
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
    · solve_readsWithin_noload
    apply StmtsStruct.assign_exact (v := Tile.scalar (N : Int))
    · simp only [evalOp]
    · solve_readsWithin_noload
    apply StmtsStruct.assign_exact (v := Tile.scalar (N : Int))
    · simp only [evalOp]
    · solve_readsWithin_noload
    step_opaque_noload -- eps
    -- n_cols = tl.cast(n_cols, tl.int64)
    apply StmtsStruct.assign_exact (v := Tile.scalar (N : Int))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same]
    · solve_readsWithin_noload
    -- row_idx = tl.program_id(0).to(tl.int64)
    apply StmtsStruct.assign_exact (v := Tile.scalar (idx.toPids 0 : Int))
    · simp only [evalOp, BlockState.setReg_pids, BlockState.withGridIndex,
        BlockState.withNumPids_pids, BlockState.withPids_pids, Option.bind_eq_bind, Option.bind_some,
        Tile.scalar]
      rfl
    · solve_readsWithin_noload
    -- col_offsets = tl.arange(0, B).to(tl.int64)
    apply StmtsStruct.assign_exact (v := Tile.vec (fun j : Fin B => (j.val : Int)))
    · simp only [evalOp, Option.bind_eq_bind, Option.bind_some, Tile.vec]
      rfl
    · solve_readsWithin_noload
    -- mask = col_offsets < n_cols
    apply StmtsStruct.assign_exact (v := Tile.vec (fun j : Fin B => decide (j.val < N)))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same,
        Option.bind_eq_bind, Option.bind_some]
      apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
      simp only [Tile.cop, Tile.vec, Tile.scalar, ComparableDType.lt,
        Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_lt]
    · solve_readsWithin_noload
    -- Y += row_idx * Y_row_stride
    apply StmtsStruct.assign_exact (v := Tile.scalar (Y, idx.toPids 0 * N))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same,
        Option.bind_eq_bind, Option.bind_some, Tile.ptrAdd, Tile.bop, Tile.scalar,
        NumericDType.mul, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex, Region.cast, Nat.zero_add,
        ← Int.natCast_mul, Int.ofNat_eq_natCast, Nat.cast_zero, Int.zero_add, Int.toNat_natCast]
      try rfl
    · solve_readsWithin_noload
    -- X += row_idx * X_row_stride
    apply StmtsStruct.assign_exact (v := Tile.scalar (X, idx.toPids 0 * N))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same,
        Option.bind_eq_bind, Option.bind_some, Tile.ptrAdd, Tile.bop, Tile.scalar,
        NumericDType.mul, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex, Region.cast, Nat.zero_add,
        ← Int.natCast_mul, Int.ofNat_eq_natCast, Nat.cast_zero, Int.zero_add, Int.toNat_natCast]
      try rfl
    · solve_readsWithin_noload
    -- r += row_idx
    apply StmtsStruct.assign_exact (v := Tile.scalar (r, idx.toPids 0))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same,
        Option.bind_eq_bind, Option.bind_some, Tile.ptrAdd, Tile.bop, Tile.scalar, NumericDType.add,
        Broadcast.leftIndex, Broadcast.rightIndex, Region.cast, Nat.zero_add,
        Int.ofNat_eq_natCast, Nat.cast_zero, Int.zero_add, Int.toNat_natCast]
      try rfl
    · solve_readsWithin_noload
    -- mu += row_idx
    apply StmtsStruct.assign_exact (v := Tile.scalar (mu, idx.toPids 0))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same,
        Option.bind_eq_bind, Option.bind_some, Tile.ptrAdd, Tile.bop, Tile.scalar, NumericDType.add,
        Broadcast.leftIndex, Broadcast.rightIndex, Region.cast, Nat.zero_add,
        Int.ofNat_eq_natCast, Nat.cast_zero, Int.zero_add, Int.toNat_natCast]
      try rfl
    · solve_readsWithin_noload
    -- __veritile_load_0 = tl.load(X + col_offsets, mask=mask, other=0)
    apply StmtsStruct.assign_opaque
    · solve_hasEval
    · apply op_readsWithin_load_ptr_maskOther (by solve_readsWithin_noload)
        (by solve_readsWithin_noload) (by solve_readsWithin_noload)
      intro ptrs hptrs i hact
      obtain ⟨masks, hmasks, hmi⟩ := hact
      simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
        BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some] at hptrs hmasks
      cases hptrs; cases hmasks
      rcases i with ⟨j, ⟨⟩⟩
      simp only [Tile.vec, decide_eq_true_eq] at hmi
      simp only [Tile.ptrAdd, Tile.vec, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex, Int.toNat_natCast]
      exact Or.inl ⟨rfl, j, hmi, rfl⟩
    intro _
    -- X_row
    step_opaque_noload
    -- __veritile_load_1 = tl.load(W + col_offsets, mask=mask, other=0)
    apply StmtsStruct.assign_opaque
    · solve_hasEval
    · apply op_readsWithin_load_region_maskOther (by solve_readsWithin_noload)
        (by solve_readsWithin_noload) (by solve_readsWithin_noload)
      intro offs hoffs i hact
      obtain ⟨masks, hmasks, hmi⟩ := hact
      simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
        BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some] at hoffs hmasks
      cases hoffs; cases hmasks
      rcases i with ⟨j, ⟨⟩⟩
      simp only [Tile.vec, decide_eq_true_eq] at hmi
      simp only [Tile.bop, Tile.vec, Tile.scalar, NumericDType.add,
        Broadcast.leftIndex, Broadcast.rightIndex, Region.cast, Int.ofNat_eq_natCast,
        Nat.cast_zero, Int.zero_add, Int.toNat_natCast]
      exact Or.inr (Or.inl ⟨rfl, j, hmi, rfl⟩)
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
    · intro hhb
      apply StmtsStruct.assign_opaque
      · solve_hasEval
      · apply op_readsWithin_load_region_maskOther (by solve_readsWithin_noload)
          (by solve_readsWithin_noload) (by solve_readsWithin_noload)
        intro offs hoffs i hact
        obtain ⟨masks, hmasks, hmi⟩ := hact
        simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
          BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some] at hoffs hmasks
        cases hoffs; cases hmasks
        rcases i with ⟨j, ⟨⟩⟩
        simp only [Tile.vec, decide_eq_true_eq] at hmi
        simp only [Tile.bop, Tile.vec, Tile.scalar, NumericDType.add,
          Broadcast.leftIndex, Broadcast.rightIndex, Region.cast, Int.ofNat_eq_natCast,
          Nat.cast_zero, Int.zero_add, Int.toNat_natCast]
        exact Or.inr (Or.inr ⟨hhb, rfl, j, hmi, rfl⟩)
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
      · solve_readsWithin_noload
      · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hr]
      · solve_readsWithin_noload
      · intro _; exact Or.inl rfl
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
        · solve_readsWithin_noload
        · simp only [evalOp, hmu1]
        · solve_readsWithin_noload
        · intro _; exact Or.inr (Or.inl rfl)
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
          · solve_readsWithin_noload
          · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hmask2]
          · solve_readsWithin_noload
          · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hY2, hcols2,
              Option.bind_eq_bind, Option.bind_some]
            apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
            simp only [Tile.ptrAdd, Tile.vec, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex, Int.toNat_natCast]
          · solve_readsWithin_noload
          · rintro ⟨j, ⟨⟩⟩ hmj
            simp only [Tile.vec, decide_eq_true_eq] at hmj
            exact Or.inr (Or.inr ⟨rfl, j, hmj, rfl⟩)
          · intro _ _ _ _ _
            refine StmtsStruct.nil_hit (fun a ⟨⟨⟨hW, hnr⟩, hnmu⟩, hnY⟩ => ?_) trivial
            rcases hW with rfl | rfl | ⟨h1, c, hc, h2⟩
            · exact hnr ⟨PUnit.unit, rfl⟩
            · exact hnmu ⟨PUnit.unit, rfl⟩
            · exact hnY ⟨⟨c, PUnit.unit⟩, by simp only [Tile.vec, decide_eq_true_eq]; exact hc,
                Prod.ext h1.symm h2.symm⟩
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

/-- Per-program input read domain for `fast_rms_layernorm` forward program `idx` on a 1D row grid. -/
def fastRmsLayernormReadDom (X W : RegionName) (XR WR N B : Nat) {M : Nat}
    (idx : GridIndex ⟨[M]⟩) : WriteFootprint :=
  fun a =>
    (a.1 = X ∧ ∃ c : Fin B, c.val < N ∧ a.2 = idx.toPids 0 * XR + c.val) ∨
    (a.1 = W ∧ ∃ c : Fin B, c.val < N ∧ a.2 = c.val * WR)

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
    (hYr : Y ≠ r)
    {M YR XR WR RR N B : Nat} (eps : ℝ)
    (hYR : N ≤ YR) (hRR : 0 < RR)
    (s : BlockState) :
    GridStructural
      (VeriTile.Bench.Repairs.FastRmsLayernorm.Kernels.regularSource Y X W r YR XR WR RR N B eps)
      ⟨[M]⟩ s (fastRmsLayernormWrites Y r YR RR N B)
      (fastRmsLayernormReadDom X W XR WR N B) := by
  refine mkGridStructural _ ⟨[M]⟩ s (fastRmsLayernorm_regular_alg_ok Y X W r YR XR WR RR N B eps)
    (fastRmsLayernormWrites Y r YR RR N B) (fastRmsLayernormReadDom X W XR WR N B) ?_ ?_
  · intro st idx _ _
    change StmtsStruct (fastRmsLayernormReadDom X W XR WR N B idx)
      (fastRmsLayernormWrites Y r YR RR N B idx)
      (fastRmsLayernormWrites Y r YR RR N B idx)
      (VeriTile.Bench.Repairs.FastRmsLayernorm.Kernels.regularSource Y X W r YR XR WR RR N B eps).toAlgKernel.body
      (st.withGridIndex idx) (fun _ => True)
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
    · solve_readsWithin_noload
    -- col_offsets = tl.arange(0, B)
    apply StmtsStruct.assign_exact (v := Tile.vec (fun j : Fin B => j.val))
    · simp only [evalOp]
    · solve_readsWithin_noload
    -- mask = col_offsets < N
    apply StmtsStruct.assign_exact (v := Tile.vec (fun j : Fin B => decide (j.val < N)))
    · simp only [evalOp, BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some]
      apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
      simp only [Tile.cop, Tile.vec, Tile.scalar, ComparableDType.lt,
        Broadcast.leftIndex, Broadcast.rightIndex]
      rfl
    · solve_readsWithin_noload
    -- Y += row_idx * YR
    apply StmtsStruct.assign_exact (v := Tile.scalar (Y, idx.toPids 0 * YR))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same,
        Option.bind_eq_bind, Option.bind_some, Tile.ptrAdd, Tile.bop, Tile.scalar,
        NumericDType.mul, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex, Region.cast, Nat.zero_add,
        ← Int.natCast_mul, Int.ofNat_eq_natCast, Nat.cast_zero, Int.zero_add, Int.toNat_natCast]
      try rfl
    · solve_readsWithin_noload
    -- X += row_idx * XR
    apply StmtsStruct.assign_exact (v := Tile.scalar (X, idx.toPids 0 * XR))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same,
        Option.bind_eq_bind, Option.bind_some, Tile.ptrAdd, Tile.bop, Tile.scalar,
        NumericDType.mul, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex, Region.cast, Nat.zero_add,
        ← Int.natCast_mul, Int.ofNat_eq_natCast, Nat.cast_zero, Int.zero_add, Int.toNat_natCast]
      try rfl
    · solve_readsWithin_noload
    -- r += row_idx * RR
    apply StmtsStruct.assign_exact (v := Tile.scalar (r, idx.toPids 0 * RR))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same,
        Option.bind_eq_bind, Option.bind_some, Tile.ptrAdd, Tile.bop, Tile.scalar,
        NumericDType.mul, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex, Region.cast, Nat.zero_add,
        ← Int.natCast_mul, Int.ofNat_eq_natCast, Nat.cast_zero, Int.zero_add, Int.toNat_natCast]
      try rfl
    · solve_readsWithin_noload
    -- __veritile_load_0 = tl.load(X + col_offsets, mask=mask, other=0)
    apply StmtsStruct.assign_opaque
    · solve_hasEval
    · apply op_readsWithin_load_ptr_maskOther (by solve_readsWithin_noload)
        (by solve_readsWithin_noload) (by solve_readsWithin_noload)
      intro ptrs hptrs i hact
      obtain ⟨masks, hmasks, hmi⟩ := hact
      simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
        BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some] at hptrs hmasks
      cases hptrs; cases hmasks
      rcases i with ⟨j, ⟨⟩⟩
      simp only [Tile.vec, decide_eq_true_eq] at hmi
      simp only [Tile.ptrAdd, Tile.vec, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex]
      exact Or.inl ⟨rfl, j, hmi, rfl⟩
    intro _
    -- X_row
    step_opaque_noload
    -- W_row = tl.load(W + col_offsets * WR, mask=mask, other=0)
    apply StmtsStruct.assign_opaque
    · solve_hasEval
    · apply op_readsWithin_load_region_maskOther (by solve_readsWithin_noload)
        (by solve_readsWithin_noload) (by solve_readsWithin_noload)
      intro offs hoffs i hact
      obtain ⟨masks, hmasks, hmi⟩ := hact
      simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
        BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some] at hoffs hmasks
      cases hoffs; cases hmasks
      rcases i with ⟨j, ⟨⟩⟩
      simp only [Tile.vec, decide_eq_true_eq] at hmi
      simp only [Tile.bop, Tile.vec, Tile.scalar, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex,
        Region.cast]
      exact Or.inr ⟨rfl, j, hmi, rfl⟩
    intro _
    -- row_var, inv_var
    step_opaque_noload
    step_opaque_noload
    -- tl.store(r, inv_var)
    apply StmtsStruct.store_ptr_none (ptrs := Tile.scalar (r, idx.toPids 0 * RR))
    · solve_hasEval
    · solve_readsWithin_noload
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same]
    · solve_readsWithin_noload
    · intro _; exact Or.inl rfl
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
      · solve_readsWithin_noload
      · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hmask1]
      · solve_readsWithin_noload
      · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hY1, hcols1,
          Option.bind_eq_bind, Option.bind_some]
        apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
        simp only [Tile.ptrAdd, Tile.vec, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex]
      · solve_readsWithin_noload
      · rintro ⟨j, ⟨⟩⟩ hmj
        simp only [Tile.vec, decide_eq_true_eq] at hmj
        exact Or.inr ⟨rfl, j, hmj, rfl⟩
      · intro _ _ _ _ _
        refine StmtsStruct.nil_hit (fun a ⟨⟨hW, hnr⟩, hnY⟩ => ?_) trivial
        rcases hW with rfl | ⟨h1, c, hc, h2⟩
        · exact hnr ⟨PUnit.unit, rfl⟩
        · exact hnY ⟨⟨c, PUnit.unit⟩, by simp only [Tile.vec, decide_eq_true_eq]; exact hc,
            Prod.ext h1.symm h2.symm⟩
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
    (hYr : Y ≠ r)
    {M YR XR WR RR N B : Nat} (eps : ℝ)
    (hYR : N ≤ YR) (hRR : 0 < RR)
    (s : BlockState) :
    GridStructural
      (VeriTile.Bench.Repairs.FastRmsLayernorm.Kernels.gemmaSource Y X W r YR XR WR RR N B eps)
      ⟨[M]⟩ s (fastRmsLayernormWrites Y r YR RR N B)
      (fastRmsLayernormReadDom X W XR 1 N B) := by
  refine mkGridStructural _ ⟨[M]⟩ s (fastRmsLayernorm_gemma_alg_ok Y X W r YR XR WR RR N B eps)
    (fastRmsLayernormWrites Y r YR RR N B) (fastRmsLayernormReadDom X W XR 1 N B) ?_ ?_
  · intro st idx _ _
    change StmtsStruct (fastRmsLayernormReadDom X W XR 1 N B idx)
      (fastRmsLayernormWrites Y r YR RR N B idx)
      (fastRmsLayernormWrites Y r YR RR N B idx)
      (VeriTile.Bench.Repairs.FastRmsLayernorm.Kernels.gemmaSource Y X W r YR XR WR RR N B eps).toAlgKernel.body
      (st.withGridIndex idx) (fun _ => True)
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
    · solve_readsWithin_noload
    apply StmtsStruct.assign_exact (v := Tile.vec (fun j : Fin B => j.val))
    · simp only [evalOp]
    · solve_readsWithin_noload
    apply StmtsStruct.assign_exact (v := Tile.vec (fun j : Fin B => decide (j.val < N)))
    · simp only [evalOp, BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some]
      apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
      simp only [Tile.cop, Tile.vec, Tile.scalar, ComparableDType.lt,
        Broadcast.leftIndex, Broadcast.rightIndex]
      rfl
    · solve_readsWithin_noload
    apply StmtsStruct.assign_exact (v := Tile.scalar (Y, idx.toPids 0 * YR))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same,
        Option.bind_eq_bind, Option.bind_some, Tile.ptrAdd, Tile.bop, Tile.scalar,
        NumericDType.mul, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex, Region.cast, Nat.zero_add,
        ← Int.natCast_mul, Int.ofNat_eq_natCast, Nat.cast_zero, Int.zero_add, Int.toNat_natCast]
      try rfl
    · solve_readsWithin_noload
    apply StmtsStruct.assign_exact (v := Tile.scalar (X, idx.toPids 0 * XR))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same,
        Option.bind_eq_bind, Option.bind_some, Tile.ptrAdd, Tile.bop, Tile.scalar,
        NumericDType.mul, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex, Region.cast, Nat.zero_add,
        ← Int.natCast_mul, Int.ofNat_eq_natCast, Nat.cast_zero, Int.zero_add, Int.toNat_natCast]
      try rfl
    · solve_readsWithin_noload
    apply StmtsStruct.assign_exact (v := Tile.scalar (r, idx.toPids 0 * RR))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same,
        Option.bind_eq_bind, Option.bind_some, Tile.ptrAdd, Tile.bop, Tile.scalar,
        NumericDType.mul, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex, Region.cast, Nat.zero_add,
        ← Int.natCast_mul, Int.ofNat_eq_natCast, Nat.cast_zero, Int.zero_add, Int.toNat_natCast]
      try rfl
    · solve_readsWithin_noload
    -- X load + X_row
    apply StmtsStruct.assign_opaque
    · solve_hasEval
    · apply op_readsWithin_load_ptr_maskOther (by solve_readsWithin_noload)
        (by solve_readsWithin_noload) (by solve_readsWithin_noload)
      intro ptrs hptrs i hact
      obtain ⟨masks, hmasks, hmi⟩ := hact
      simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
        BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some] at hptrs hmasks
      cases hptrs; cases hmasks
      rcases i with ⟨j, ⟨⟩⟩
      simp only [Tile.vec, decide_eq_true_eq] at hmi
      simp only [Tile.ptrAdd, Tile.vec, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex]
      exact Or.inl ⟨rfl, j, hmi, rfl⟩
    intro _
    step_opaque_noload -- X_row
    -- W load + W_row
    apply StmtsStruct.assign_opaque
    · solve_hasEval
    · apply op_readsWithin_load_region_maskOther (by solve_readsWithin_noload)
        (by solve_readsWithin_noload) (by solve_readsWithin_noload)
      intro offs hoffs i hact
      obtain ⟨masks, hmasks, hmi⟩ := hact
      simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
        BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some] at hoffs hmasks
      cases hoffs; cases hmasks
      rcases i with ⟨j, ⟨⟩⟩
      simp only [Tile.vec, decide_eq_true_eq] at hmi
      simp only [Tile.vec, Region.cast]
      exact Or.inr ⟨rfl, j, hmi, (Nat.mul_one j.val).symm⟩
    intro _
    step_opaque_noload -- W_row
    step_opaque_noload -- row_var
    step_opaque_noload -- inv_var
    -- tl.store(r, inv_var)
    apply StmtsStruct.store_ptr_none (ptrs := Tile.scalar (r, idx.toPids 0 * RR))
    · solve_hasEval
    · solve_readsWithin_noload
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same]
    · solve_readsWithin_noload
    · intro _; exact Or.inl rfl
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
      · solve_readsWithin_noload
      · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hmask1]
      · solve_readsWithin_noload
      · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hY1, hcols1,
          Option.bind_eq_bind, Option.bind_some]
        apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
        simp only [Tile.ptrAdd, Tile.vec, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex]
      · solve_readsWithin_noload
      · rintro ⟨j, ⟨⟩⟩ hmj
        simp only [Tile.vec, decide_eq_true_eq] at hmj
        exact Or.inr ⟨rfl, j, hmj, rfl⟩
      · intro _ _ _ _ _
        refine StmtsStruct.nil_hit (fun a ⟨⟨hW, hnr⟩, hnY⟩ => ?_) trivial
        rcases hW with rfl | ⟨h1, c, hc, h2⟩
        · exact hnr ⟨PUnit.unit, rfl⟩
        · exact hnY ⟨⟨c, PUnit.unit⟩, by simp only [Tile.vec, decide_eq_true_eq]; exact hc,
            Prod.ext h1.symm h2.symm⟩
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
      (fastRmsLayernormReadDom "x" "w" h.cols 1 h.cols h.block) := by
  unfold VeriTile.Bench.Repairs.FastRmsLayernorm.Kernels.forward
  cases h.gemma
  · simp only [Bool.false_eq_true, ↓reduceIte]
    exact fastRmsLayernorm_regular_structural "y" "x" "w" "r"
      (by decide) h.eps (le_refl _) (by decide) s
  · simp only [↓reduceIte]
    exact fastRmsLayernorm_gemma_structural "y" "x" "w" "r"
      (by decide) h.eps (le_refl _) (by decide) s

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

/-- Per-program input read domain for `layer_norm_liger` forward program `idx` on a 1D row grid. -/
def layerNormLigerFwdReadDom (X W Bias : RegionName) (xStride N B : Nat)
    {M : Nat} (idx : GridIndex ⟨[M]⟩) : WriteFootprint :=
  fun a =>
    (a.1 = X ∧ ∃ c : Fin B, c.val < N ∧ a.2 = idx.toPids 0 * xStride + c.val) ∨
    (a.1 = W ∧ ∃ c : Fin B, c.val < N ∧ a.2 = c.val) ∨
    (a.1 = Bias ∧ ∃ c : Fin B, c.val < N ∧ a.2 = c.val)

/-- Exact algorithm-layer projection for `layer_norm_liger` (`Forward.kernel`). -/
theorem layerNormLiger_forward_alg_ok (p : VeriTile.Bench.Repairs.LayerNormLiger.Forward.Parameters) :
    (VeriTile.Bench.Repairs.LayerNormLiger.Forward.kernel p).toAlgorithm? =
      Except.ok (VeriTile.Bench.Repairs.LayerNormLiger.Forward.kernel p).toAlgKernel :=
  rfl

/-- Whole-grid structural contract for `layer_norm_liger` (`Forward.kernel`). Zero FP value claims. -/
theorem layerNormLiger_forward_structural
    (p : VeriTile.Bench.Repairs.LayerNormLiger.Forward.Parameters)
    (hYM : p.y ≠ p.mean) (hYR : p.y ≠ p.rstd) (hMR : p.mean ≠ p.rstd)
    {M : Nat}
    (hyS : p.columns ≤ p.yStride)
    (hmS : 0 < p.meanStride) (hrS : 0 < p.rstdStride)
    (s : BlockState) :
    GridStructural (VeriTile.Bench.Repairs.LayerNormLiger.Forward.kernel p) ⟨[M]⟩ s
      (layerNormLigerFwdWrites p.y p.mean p.rstd p.yStride p.meanStride p.rstdStride p.columns p.block)
      (layerNormLigerFwdReadDom p.x p.weight p.bias p.xStride p.columns p.block) := by
  refine mkGridStructural _ ⟨[M]⟩ s (layerNormLiger_forward_alg_ok p)
    (layerNormLigerFwdWrites p.y p.mean p.rstd p.yStride p.meanStride p.rstdStride p.columns p.block)
    (layerNormLigerFwdReadDom p.x p.weight p.bias p.xStride p.columns p.block) ?_ ?_
  · intro st idx _ _
    change StmtsStruct
      (layerNormLigerFwdReadDom p.x p.weight p.bias p.xStride p.columns p.block idx)
      (layerNormLigerFwdWrites p.y p.mean p.rstd p.yStride p.meanStride p.rstdStride p.columns p.block idx)
      (layerNormLigerFwdWrites p.y p.mean p.rstd p.yStride p.meanStride p.rstdStride p.columns p.block idx)
      (VeriTile.Bench.Repairs.LayerNormLiger.Forward.kernel p).toAlgKernel.body
      (st.withGridIndex idx) (fun _ => True)
    dsimp only [VeriTile.Bench.Repairs.LayerNormLiger.Forward.kernel,
      VeriTile.Bench.Repairs.LayerNormLiger.Forward.sourceKernel,
      ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
      ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
      ComputeOp.toAlgorithm?, Except.bind, Kernel.body]
    -- Y_row_stride, X_row_stride, Mean_row_stride, RSTD_row_stride, n_cols
    apply StmtsStruct.assign_exact (v := Tile.scalar (p.yStride : Int))
    · simp only [evalOp]
    · solve_readsWithin_noload
    apply StmtsStruct.assign_exact (v := Tile.scalar (p.xStride : Int))
    · simp only [evalOp]
    · solve_readsWithin_noload
    apply StmtsStruct.assign_exact (v := Tile.scalar (p.meanStride : Int))
    · simp only [evalOp]
    · solve_readsWithin_noload
    apply StmtsStruct.assign_exact (v := Tile.scalar (p.rstdStride : Int))
    · simp only [evalOp]
    · solve_readsWithin_noload
    apply StmtsStruct.assign_exact (v := Tile.scalar (p.columns : Int))
    · simp only [evalOp]
    · solve_readsWithin_noload
    -- row_idx
    apply StmtsStruct.assign_exact (v := Tile.scalar (idx.toPids 0 : Int))
    · simp only [evalOp, BlockState.setReg_pids, BlockState.withGridIndex,
        BlockState.withNumPids_pids, BlockState.withPids_pids, Option.bind_eq_bind, Option.bind_some,
        Tile.scalar]
      rfl
    · solve_readsWithin_noload
    -- col_offsets
    apply StmtsStruct.assign_exact (v := Tile.vec (fun j : Fin p.block => (j.val : Int)))
    · simp only [evalOp, Option.bind_eq_bind, Option.bind_some, Tile.vec]
      rfl
    · solve_readsWithin_noload
    -- mask
    apply StmtsStruct.assign_exact (v := Tile.vec (fun j : Fin p.block => decide (j.val < p.columns)))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same,
        Option.bind_eq_bind, Option.bind_some]
      apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
      simp only [Tile.cop, Tile.vec, Tile.scalar, ComparableDType.lt,
        Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_lt]
    · solve_readsWithin_noload
    -- Y_ptr, X_ptr, Mean_ptr, RSTD_ptr
    apply StmtsStruct.assign_exact (v := Tile.scalar (p.y, idx.toPids 0 * p.yStride))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same,
        Option.bind_eq_bind, Option.bind_some, Tile.ptrAdd, Tile.bop, Tile.scalar,
        NumericDType.mul, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex, Region.cast, Nat.zero_add,
        ← Int.natCast_mul, Int.ofNat_eq_natCast, Nat.cast_zero, Int.zero_add, Int.toNat_natCast]
      try rfl
    · solve_readsWithin_noload
    apply StmtsStruct.assign_exact (v := Tile.scalar (p.x, idx.toPids 0 * p.xStride))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same,
        Option.bind_eq_bind, Option.bind_some, Tile.ptrAdd, Tile.bop, Tile.scalar,
        NumericDType.mul, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex, Region.cast, Nat.zero_add,
        ← Int.natCast_mul, Int.ofNat_eq_natCast, Nat.cast_zero, Int.zero_add, Int.toNat_natCast]
      try rfl
    · solve_readsWithin_noload
    apply StmtsStruct.assign_exact (v := Tile.scalar (p.mean, idx.toPids 0 * p.meanStride))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same,
        Option.bind_eq_bind, Option.bind_some, Tile.ptrAdd, Tile.bop, Tile.scalar,
        NumericDType.mul, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex, Region.cast, Nat.zero_add,
        ← Int.natCast_mul, Int.ofNat_eq_natCast, Nat.cast_zero, Int.zero_add, Int.toNat_natCast]
      try rfl
    · solve_readsWithin_noload
    apply StmtsStruct.assign_exact (v := Tile.scalar (p.rstd, idx.toPids 0 * p.rstdStride))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same,
        Option.bind_eq_bind, Option.bind_some, Tile.ptrAdd, Tile.bop, Tile.scalar,
        NumericDType.mul, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex, Region.cast, Nat.zero_add,
        ← Int.natCast_mul, Int.ofNat_eq_natCast, Nat.cast_zero, Int.zero_add, Int.toNat_natCast]
      try rfl
    · solve_readsWithin_noload
    -- X_row
    apply StmtsStruct.assign_opaque
    · solve_hasEval
    · apply op_readsWithin_load_ptr_maskOther (by solve_readsWithin_noload)
        (by solve_readsWithin_noload) (by solve_readsWithin_noload)
      intro ptrs hptrs i hact
      obtain ⟨masks, hmasks, hmi⟩ := hact
      simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
        BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some] at hptrs hmasks
      cases hptrs; cases hmasks
      rcases i with ⟨j, ⟨⟩⟩
      simp only [Tile.vec, decide_eq_true_eq] at hmi
      simp only [Tile.ptrAdd, Tile.vec, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex, Int.toNat_natCast]
      exact Or.inl ⟨rfl, j, hmi, rfl⟩
    intro _
    -- W_row
    apply StmtsStruct.assign_opaque
    · solve_hasEval
    · apply op_readsWithin_load_region_maskOther (by solve_readsWithin_noload)
        (by solve_readsWithin_noload) (by solve_readsWithin_noload)
      intro offs hoffs i hact
      obtain ⟨masks, hmasks, hmi⟩ := hact
      simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
        BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some] at hoffs hmasks
      cases hoffs; cases hmasks
      rcases i with ⟨j, ⟨⟩⟩
      simp only [Tile.vec, decide_eq_true_eq] at hmi
      simp only [Tile.vec, Region.cast, Int.toNat_natCast]
      exact Or.inr (Or.inl ⟨rfl, j, hmi, rfl⟩)
    intro _
    -- B_row
    apply StmtsStruct.assign_opaque
    · solve_hasEval
    · apply op_readsWithin_load_region_maskOther (by solve_readsWithin_noload)
        (by solve_readsWithin_noload) (by solve_readsWithin_noload)
      intro offs hoffs i hact
      obtain ⟨masks, hmasks, hmi⟩ := hact
      simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
        BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some] at hoffs hmasks
      cases hoffs; cases hmasks
      rcases i with ⟨j, ⟨⟩⟩
      simp only [Tile.vec, decide_eq_true_eq] at hmi
      simp only [Tile.vec, Region.cast, Int.toNat_natCast]
      exact Or.inr (Or.inr ⟨rfl, j, hmi, rfl⟩)
    intro _
    -- mean, var, rstd
    step_opaque_noload
    step_opaque_noload
    step_opaque_noload
    -- tl.store(Mean_ptr, mean)
    apply StmtsStruct.store_ptr_none (ptrs := Tile.scalar (p.mean, idx.toPids 0 * p.meanStride))
    · solve_hasEval
    · solve_readsWithin_noload
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same]
    · solve_readsWithin_noload
    · intro _; exact Or.inl rfl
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
      · solve_readsWithin_noload
      · simp only [evalOp, hR1]
      · solve_readsWithin_noload
      · intro _; exact Or.inr (Or.inl rfl)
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
        · solve_readsWithin_noload
        · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hmask2]
        · solve_readsWithin_noload
        · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hY2, hcols2,
            Option.bind_eq_bind, Option.bind_some]
          apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
          simp only [Tile.ptrAdd, Tile.vec, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex, Int.toNat_natCast]
        · solve_readsWithin_noload
        · rintro ⟨j, ⟨⟩⟩ hmj
          simp only [Tile.vec, decide_eq_true_eq] at hmj
          exact Or.inr (Or.inr ⟨rfl, j, hmj, rfl⟩)
        · intro _ _ _ _ _
          refine StmtsStruct.nil_hit (fun a ⟨⟨⟨hW, hnm⟩, hnr⟩, hnY⟩ => ?_) trivial
          rcases hW with rfl | rfl | ⟨h1, c, hc, h2⟩
          · exact hnm ⟨PUnit.unit, rfl⟩
          · exact hnr ⟨PUnit.unit, rfl⟩
          · exact hnY ⟨⟨c, PUnit.unit⟩, by simp only [Tile.vec, decide_eq_true_eq]; exact hc,
              Prod.ext h1.symm h2.symm⟩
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

/-- Per-program input read domain for `rms_norm_triton` program `idx` on a 1D row grid. -/
def rmsNormTritonReadDom (X W : RegionName) (xStrideR xStrideC N B : Nat) {M : Nat}
    (idx : GridIndex ⟨[M]⟩) : WriteFootprint :=
  fun a =>
    (a.1 = X ∧ ∃ c : Fin B, c.val < N ∧ a.2 = idx.toPids 0 * xStrideR + c.val * xStrideC) ∨
    (a.1 = W ∧ ∃ c : Fin B, c.val < N ∧ a.2 = c.val)

/-- Exact algorithm-layer projection for `rms_norm_triton` (`TritonBenchG.RmsNormTriton.kernel`). -/
theorem rmsNormTriton_alg_ok (Y X W : RegionName)
    (yr yc xr xc N : Nat) (eps : ℝ) (B : Nat) :
    (VeriTile.Bench.TritonBenchG.RmsNormTriton.kernel Y X W yr yc xr xc N eps B).toAlgorithm? =
      Except.ok (VeriTile.Bench.TritonBenchG.RmsNormTriton.kernel Y X W yr yc xr xc N eps B).toAlgKernel :=
  rfl

/-- Whole-grid structural contract for `rms_norm_triton` (`TritonBenchG.RmsNormTriton.kernel`):
    ordinary launch existence, cross-program write disjointness, masked write frame,
    and per-program read-domain locality. Zero FP value claims. -/
theorem rmsNormTriton_structural (Y X W : RegionName)
    {M yr yc xr xc N B : Nat} (eps : ℝ)
    (hyc : 0 < yc) (hyr : N * yc ≤ yr)
    (s : BlockState) :
    GridStructural (VeriTile.Bench.TritonBenchG.RmsNormTriton.kernel Y X W yr yc xr xc N eps B)
      ⟨[M]⟩ s (rmsNormTritonWrites Y yr yc N B) (rmsNormTritonReadDom X W xr xc N B) := by
  refine mkGridStructural _ ⟨[M]⟩ s (rmsNormTriton_alg_ok Y X W yr yc xr xc N eps B)
    (rmsNormTritonWrites Y yr yc N B) (rmsNormTritonReadDom X W xr xc N B) ?_ ?_
  · intro st idx _ _
    change StmtsStruct (rmsNormTritonReadDom X W xr xc N B idx) (rmsNormTritonWrites Y yr yc N B idx)
      (rmsNormTritonWrites Y yr yc N B idx)
      (VeriTile.Bench.TritonBenchG.RmsNormTriton.kernel Y X W yr yc xr xc N eps B).toAlgKernel.body
      (st.withGridIndex idx) (fun _ => True)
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
    · solve_readsWithin_noload
    -- 3. Y += pid * y_stride_r
    apply StmtsStruct.assign_exact (v := Tile.scalar (Y, idx.toPids 0 * yr))
    · simp only [evalOp, BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some,
        Tile.ptrAdd, Tile.bop, Tile.scalar, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex,
        Region.cast, Nat.zero_add]
    · solve_readsWithin_noload
    -- 4. X += pid * x_stride_r
    apply StmtsStruct.assign_exact (v := Tile.scalar (X, idx.toPids 0 * xr))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
        BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some,
        Tile.ptrAdd, Tile.bop, Tile.scalar, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex,
        Region.cast, Nat.zero_add]
    · solve_readsWithin_noload
    -- 5. mask = tl.arange(0, B) < N
    apply StmtsStruct.assign_exact (v := Tile.vec (fun j : Fin B => decide (j.val < N)))
    · simp only [evalOp, Option.bind_eq_bind, Option.bind_some, Tile.cop, Tile.vec, Tile.scalar,
        Broadcast.leftIndex, Broadcast.rightIndex]
      rfl
    · solve_readsWithin_noload
    -- 6. cols = tl.arange(0, B)
    apply StmtsStruct.assign_exact (v := Tile.vec (fun j : Fin B => j.val))
    · simp only [evalOp]
    · solve_readsWithin_noload
    -- 7. __veritile_load_0 = tl.load(X + cols * xc, mask, other=0.0)
    apply StmtsStruct.assign_opaque
    · solve_hasEval
    · apply op_readsWithin_load_ptr_maskOther (by solve_readsWithin_noload)
        (by solve_readsWithin_noload) (by solve_readsWithin_noload)
      intro ptrs hptrs i hact
      obtain ⟨masks, hmasks, hmi⟩ := hact
      simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
        BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some] at hptrs hmasks
      cases hptrs; cases hmasks
      rcases i with ⟨j, ⟨⟩⟩
      simp only [Tile.vec, decide_eq_true_eq] at hmi
      simp only [Tile.ptrAdd, Tile.bop, Tile.vec, Tile.scalar, NumericDType.mul,
        Broadcast.leftIndex, Broadcast.rightIndex]
      exact Or.inl ⟨rfl, j, hmi, rfl⟩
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
    · apply op_readsWithin_load_region_maskOther (by solve_readsWithin_noload)
        (by solve_readsWithin_noload) (by solve_readsWithin_noload)
      intro offs hoffs i hact
      obtain ⟨masks, hmasks, hmi⟩ := hact
      simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
        BlockState.setReg_same] at hoffs hmasks
      cases hoffs; cases hmasks
      rcases i with ⟨j, ⟨⟩⟩
      simp only [Tile.vec, decide_eq_true_eq] at hmi
      simp only [Tile.vec, Region.cast]
      exact Or.inr ⟨rfl, j, hmi, rfl⟩
    intro _
    -- 12. y = (x * rrms).to(Y.dtype.element_ty) * w
    step_opaque_noload
    -- 13. tl.store(Y + cols * yc, y, mask=mask)
    apply StmtsStruct.store_ptr_mask
      (ptrs := Tile.vec (fun j : Fin B => (Y, idx.toPids 0 * yr + j.val * yc)))
      (masks := Tile.vec (fun j : Fin B => decide (j.val < N)))
    · solve_hasEval
    · solve_readsWithin_noload
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, BlockState.setReg_same]
    · solve_readsWithin_noload
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
        BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some]
      apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
      simp only [Tile.ptrAdd, Tile.bop, Tile.vec, Tile.scalar, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex]
    · solve_readsWithin_noload
    · rintro ⟨j, ⟨⟩⟩ hmj
      simp only [Tile.vec, decide_eq_true_eq] at hmj
      exact ⟨rfl, j, hmj, rfl⟩
    · intro _ _ _ _ _
      refine StmtsStruct.nil_hit (fun a ⟨⟨h1, c, hc, h2⟩, hnY⟩ => ?_) trivial
      exact hnY ⟨⟨c, PUnit.unit⟩, by simp only [Tile.vec, decide_eq_true_eq]; exact hc,
        Prod.ext h1.symm h2.symm⟩
  · intro i j hne ⟨r, o⟩ ⟨hr1, c1, hc1, ho1⟩ ⟨hr2, c2, hc2, ho2⟩
    exact gridIndex1D_ne_pid0 hne (row_col_injective
      (lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hc1 hyc) hyr)
      (lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hc2 hyc) hyr)
      (ho1.symm.trans ho2))

/-- Specialized structural theorem for `Repairs.RmsNormTriton.kernel` (contiguous stride `N`, col stride `1`). -/
theorem rmsNormTriton_repairs_structural (Y X W : RegionName)
    {M N B : Nat} (eps : ℝ) (s : BlockState) :
    GridStructural (VeriTile.Bench.Repairs.RmsNormTriton.kernel Y X W N B eps) ⟨[M]⟩ s
      (rmsNormTritonWrites Y N 1 N B) (rmsNormTritonReadDom X W N 1 N B) :=
  rmsNormTriton_structural Y X W eps (by decide) (by omega) s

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

/-- Per-program input read domain for `layer_norm_ops` forward program `idx` on a 1D row grid. -/
def layerNormOpsFwdReadDom (p : VeriTile.Bench.Repairs.LayerNormOps.ForwardParameters) {M : Nat}
    (idx : GridIndex ⟨[M]⟩) : WriteFootprint :=
  fun a =>
    (a.1 = p.x ∧ ∃ c : Fin p.block, c.val < p.columns ∧ a.2 = idx.toPids 0 * p.xStride + c.val) ∨
    (p.hasResidual = Bool.true ∧ a.1 = p.residual ∧
      ∃ c : Fin p.block, c.val < p.columns ∧ a.2 = idx.toPids 0 * p.residualStride + c.val) ∨
    (a.1 = p.weight ∧ ∃ c : Fin p.block, c.val < p.columns ∧ a.2 = c.val) ∨
    (p.hasBias = Bool.true ∧ a.1 = p.bias ∧ ∃ c : Fin p.block, c.val < p.columns ∧ a.2 = c.val)

/-- Exact algorithm-layer projection for `layer_norm_ops` forward kernel. -/
theorem layerNormOps_forward_alg_ok (p : VeriTile.Bench.Repairs.LayerNormOps.ForwardParameters) :
    (VeriTile.Bench.Repairs.LayerNormOps.forwardKernel p).toAlgorithm? =
      Except.ok (VeriTile.Bench.Repairs.LayerNormOps.forwardKernel p).toAlgKernel :=
  rfl

/-- Full structural opaque-FP contract for `layer_norm_ops` forward (all 16 Bool flag combinations). -/
theorem layerNormOps_forward_structural
    (p : VeriTile.Bench.Repairs.LayerNormOps.ForwardParameters)
    (hnodup : [p.y, p.residualOut, p.mean, p.rstd].Nodup)
    {M : Nat}
    (hyS : p.columns ≤ p.yStride) (hroS : p.columns ≤ p.residualOutStride)
    (s : BlockState) :
    GridStructural (VeriTile.Bench.Repairs.LayerNormOps.forwardKernel p) ⟨[M]⟩ s
      (layerNormOpsFwdWrites p) (layerNormOpsFwdReadDom p) := by
  simp only [List.nodup_cons, List.mem_cons, List.not_mem_nil, or_false, not_or,
    ← ne_eq, List.nodup_nil, not_false_eq_true, and_true] at hnodup
  rcases hnodup with ⟨⟨hYRO, hYM, hYR⟩, ⟨hROM, hROR⟩, hMR⟩
  apply mkGridStructural _ _ _ (layerNormOps_forward_alg_ok p)
  · intro st idx _ _
    dsimp only [VeriTile.Bench.Repairs.LayerNormOps.forwardKernel,
      VeriTile.Bench.Repairs.LayerNormOps.forwardSourcePastedKernel,
      ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
      ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
      ComputeOp.toAlgorithm?, Except.bind, Kernel.body]
    -- row = tl.program_id(0)
    apply StmtsStruct.assign_exact (v := Tile.scalar (idx.toPids 0))
    · simp only [evalOp, BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids, Tile.scalar]
    · exact readsWithin_programId _ _ _
    -- X += row * xStride
    apply StmtsStruct.assign_exact (v := Tile.scalar (p.x, idx.toPids 0 * p.xStride))
    · simp only [evalOp, BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some,
        Tile.ptrAdd, Tile.bop, Tile.scalar, NumericDType.mul, Broadcast.leftIndex,
        Broadcast.rightIndex, region_cast_self, Nat.zero_add]
    · solve_readsWithin_noload
    -- Y += row * yStride
    apply StmtsStruct.assign_exact (v := Tile.scalar (p.y, idx.toPids 0 * p.yStride))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
        BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some,
        Tile.ptrAdd, Tile.bop, Tile.scalar, NumericDType.mul, Broadcast.leftIndex,
        Broadcast.rightIndex, region_cast_self, Nat.zero_add]
    · solve_readsWithin_noload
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
      · solve_readsWithin_noload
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
        · solve_readsWithin_noload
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
        · exact readsWithin_arange _ _ _
        -- __veritile_load_0 = tl.load(X + cols, mask=cols < N, other=0.0)
        apply StmtsStruct.assign_opaque
        · have : HasReg u2 .ptr [] "X" := ⟨_, hX2⟩
          solve_hasEval
        · apply op_readsWithin_load_ptr_maskOther (by solve_readsWithin_noload)
            (by solve_readsWithin_noload) (by solve_readsWithin_noload)
          intro ptrs hptrs i hact
          obtain ⟨masks, hmasks, hmi⟩ := hact
          simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
            BlockState.setReg_same, hX2, Option.bind_eq_bind, Option.bind_some] at hptrs hmasks
          cases hptrs; cases hmasks
          rcases i with ⟨j, ⟨⟩⟩
          simp only [Tile.cop, Tile.vec, Tile.scalar, ComparableDType.lt, Broadcast.leftIndex,
            Broadcast.rightIndex, decide_eq_true_eq] at hmi
          simp only [Tile.ptrAdd, Tile.vec, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex]
          exact Or.inl ⟨rfl, j, hmi, rfl⟩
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
          · apply op_readsWithin_load_ptr_maskOther (by solve_readsWithin_noload)
              (by solve_readsWithin_noload) (by solve_readsWithin_noload)
            intro ptrs hptrs i hact
            obtain ⟨masks, hmasks, hmi⟩ := hact
            simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
              BlockState.setReg_same, hResCur, Option.bind_eq_bind, Option.bind_some] at hptrs hmasks
            cases hptrs; cases hmasks
            rcases i with ⟨j, ⟨⟩⟩
            simp only [Tile.cop, Tile.vec, Tile.scalar, ComparableDType.lt, Broadcast.leftIndex,
              Broadcast.rightIndex, decide_eq_true_eq] at hmi
            simp only [Tile.ptrAdd, Tile.vec, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex]
            exact Or.inr (Or.inl ⟨hhr, rfl, j, hmi, rfl⟩)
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
          apply StmtsStruct.ifThen_constBool_hit
            (HitBranch := fun a => a.1 = p.residualOut ∧ ∃ c : Fin p.block, c.val < p.columns ∧
              a.2 = idx.toPids 0 * p.residualOutStride + c.val)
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
            · solve_readsWithin_noload
            · simp only [evalOp, hcols3, Option.bind_eq_bind, Option.bind_some]
              apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
              simp only [Tile.cop, Tile.vec, Tile.scalar, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex]
              rfl
            · solve_readsWithin_noload
            · simp only [evalOp, hROCur, hcols3, Option.bind_eq_bind, Option.bind_some]
              apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
              simp only [Tile.ptrAdd, Tile.vec, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex]
            · solve_readsWithin_noload
            · rintro ⟨j, ⟨⟩⟩ hmj
              simp only [Tile.vec, decide_eq_true_eq] at hmj
              exact Or.inl ⟨hsr, rfl, j, hmj, rfl⟩
            · intro u3' hregs3' _ _ _
              refine StmtsStruct.nil_hit (fun a ⟨⟨h1, c, hc, h2⟩, hn⟩ =>
                hn ⟨⟨c, PUnit.unit⟩, by simp only [Tile.vec, decide_eq_true_eq]; exact hc,
                  Prod.ext h1.symm h2.symm⟩) ?_
              exact ⟨by rw [hregs3']; exact hrow3, by rw [hregs3']; exact hY3,
                by rw [hregs3']; exact hcols3, by rw [HasReg, hregs3']; exact hx3⟩
          · intro _
            exact ⟨hrow3, hY3, hcols3, hx3⟩
          · intro u4 hInv4 _ _ _
            rcases hInv4 with ⟨hrow4, hY4, hcols4, hx4⟩
            have hcols4Has : HasReg u4 .nat [p.block] "cols" := ⟨_, hcols4⟩
            -- if not IS_RMS_NORM: mean; store(Mean+row, mean); xbar; var else xbar; var
            apply StmtsStruct.ifThenElse_notConstBool_hit
              (HitThen := fun a => a = (p.mean, idx.toPids 0))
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
              · solve_readsWithin_noload
              · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hrow4]
              · solve_readsWithin_noload
              · intro _; exact Or.inr (Or.inl ⟨hrmsFalse, by simp only [Tile.scalar, Region.cast]⟩)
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
                refine StmtsStruct.nil_hit (fun a ⟨hEq, hn⟩ =>
                  hn ⟨PUnit.unit, by simp only [Tile.scalar, Region.cast]; exact hEq.symm⟩) ?_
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
              · solve_readsWithin_noload
              · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hrow5]
              · solve_readsWithin_noload
              · intro _; exact Or.inr (Or.inr (Or.inl (by simp only [Tile.scalar, Region.cast])))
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
                · solve_readsWithin_noload
                -- __veritile_load_2 = tl.load(W + cols, mask=mask)
                apply StmtsStruct.assign_opaque
                · have : HasReg u6 .nat [p.block] "cols" := ⟨_, hcols6⟩
                  solve_hasEval
                · apply op_readsWithin_load_region_mask (by solve_readsWithin_noload) (by solve_readsWithin_noload)
                  intro offs hoffs i hact
                  obtain ⟨masks, hmasks, hmi⟩ := hact
                  simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                    BlockState.setReg_same, hcols6] at hoffs hmasks
                  cases hoffs; cases hmasks
                  rcases i with ⟨j, ⟨⟩⟩
                  simp only [Tile.vec, decide_eq_true_eq] at hmi
                  simp only [Tile.vec, Region.cast]
                  exact Or.inr (Or.inr (Or.inl ⟨rfl, j, hmi, rfl⟩))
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
                · intro hhb
                  apply StmtsStruct.assign_opaque
                  · have : HasReg u6 .nat [p.block] "cols" := ⟨_, hcols6⟩
                    solve_hasEval
                  · apply op_readsWithin_load_region_mask (by solve_readsWithin_noload) (by solve_readsWithin_noload)
                    intro offs hoffs i hact
                    obtain ⟨masks, hmasks, hmi⟩ := hact
                    simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                      BlockState.setReg_same, hcols6] at hoffs hmasks
                    cases hoffs; cases hmasks
                    rcases i with ⟨j, ⟨⟩⟩
                    simp only [Tile.vec, decide_eq_true_eq] at hmi
                    simp only [Tile.vec, Region.cast]
                    exact Or.inr (Or.inr (Or.inr ⟨hhb, rfl, j, hmi, rfl⟩))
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
                  · solve_readsWithin_noload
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
                  · solve_readsWithin_noload
                  intro _
                  -- tl.store(Y + cols, y, mask=mask)
                  apply StmtsStruct.store_ptr_mask
                    (ptrs := Tile.vec (fun j : Fin p.block => (p.y, idx.toPids 0 * p.yStride + j.val)))
                    (masks := Tile.vec (fun j : Fin p.block => decide (j.val < p.columns)))
                  · solve_hasEval
                  · solve_readsWithin_noload
                  · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hmask7]
                  · solve_readsWithin_noload
                  · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                      hY7, hcols7, Option.bind_eq_bind, Option.bind_some]
                    apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
                    simp only [Tile.ptrAdd, Tile.vec, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex]
                  · solve_readsWithin_noload
                  · rintro ⟨j, ⟨⟩⟩ hmj
                    simp only [Tile.vec, decide_eq_true_eq] at hmj
                    exact Or.inr (Or.inr (Or.inr ⟨rfl, j, hmj, rfl⟩))
                  · intro _ _ _ _ _
                    refine StmtsStruct.nil_hit (fun a ⟨⟨⟨⟨hW, hnro⟩, hnm⟩, hnr⟩, hnY⟩ => ?_) trivial
                    rcases hW with ⟨hsr, h1, c, hc, h2⟩ | ⟨hrms, hEq⟩ | hEq | ⟨h1, c, hc, h2⟩
                    · exact hnro ⟨hsr, h1, c, hc, h2⟩
                    · exact hnm ⟨hrms, hEq⟩
                    · exact hnr ⟨PUnit.unit, by simp only [Tile.scalar, Region.cast]; exact hEq.symm⟩
                    · exact hnY ⟨⟨c, PUnit.unit⟩, by simp only [Tile.vec, decide_eq_true_eq]; exact hc,
                        Prod.ext h1.symm h2.symm⟩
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
    (((hd = Bool.true ∧ sdm = Bool.true ∧ a.1 = DROPOUT_MASK.cast ∧
        ∃ c : Fin BN, c.val < N ∧ a.2 = idx.toPids 0 * N + c.val) ∨
      (hx1 = Bool.true ∧ hd = Bool.true ∧ sdm = Bool.true ∧ a.1 = DROPOUT_MASK.cast ∧
        ∃ c : Fin BN, c.val < N ∧ a.2 = (M + idx.toPids 0) * N + c.val)) ∨
     ((sroB = Bool.true ∧ a.1 = RESIDUAL_OUT ∧
        ∃ c : Fin BN, c.val < N ∧ a.2 = idx.toPids 0 * sro + c.val) ∨
      (isRms = Bool.false ∧ a = (Mean, idx.toPids 0)))) ∨
    ((a = (Rstd, idx.toPids 0) ∨
      (a.1 = Y ∧ ∃ c : Fin BN, c.val < N ∧ a.2 = idx.toPids 0 * sy + c.val)) ∨
     (hw1 = Bool.true ∧ a.1 = Y1 ∧ ∃ c : Fin BN, c.val < N ∧ a.2 = idx.toPids 0 * sy1 + c.val))

/-- Per-program read domain for `layer_norm_fwd` program `idx` on a 1D row grid. -/
def layerNormFwdReadDom
    (X W B RESIDUAL X1 W1 B1 ROWSCALE : RegionName) (SEEDS : Region .int)
    (sx sr sx1 M N BN : Nat)
    (hr hb hd hrs hx1 hw1 hb1 : Bool)
    (idx : GridIndex ⟨[M]⟩) : WriteFootprint :=
  fun a =>
    (((a.1 = X ∧ ∃ c : Fin BN, c.val < N ∧ a.2 = idx.toPids 0 * sx + c.val) ∨
      (hrs = Bool.true ∧ a = (ROWSCALE, idx.toPids 0))) ∨
     ((hd = Bool.true ∧ a = (SEEDS.cast, idx.toPids 0)) ∨
      (hx1 = Bool.true ∧ a.1 = X1 ∧ ∃ c : Fin BN, c.val < N ∧ a.2 = idx.toPids 0 * sx1 + c.val))) ∨
    ((((hx1 = Bool.true ∧ hrs = Bool.true ∧ a = (ROWSCALE, M + idx.toPids 0)) ∨
       (hx1 = Bool.true ∧ hd = Bool.true ∧ a = (SEEDS.cast, M + idx.toPids 0))) ∨
      ((hr = Bool.true ∧ a.1 = RESIDUAL ∧ ∃ c : Fin BN, c.val < N ∧ a.2 = idx.toPids 0 * sr + c.val) ∨
       (a.1 = W ∧ ∃ c : Fin BN, c.val < N ∧ a.2 = c.val))) ∨
     (((hb = Bool.true ∧ a.1 = B ∧ ∃ c : Fin BN, c.val < N ∧ a.2 = c.val) ∨
       (hw1 = Bool.true ∧ a.1 = W1 ∧ ∃ c : Fin BN, c.val < N ∧ a.2 = c.val)) ∨
      (hw1 = Bool.true ∧ hb1 = Bool.true ∧ a.1 = B1 ∧ ∃ c : Fin BN, c.val < N ∧ a.2 = c.val)))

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
    (hnodup : [Y, Y1, RESIDUAL_OUT, DROPOUT_MASK.cast, Mean, Rstd].Nodup)
    {sx sy sr sro sx1 sy1 M N : Nat} (eps dp : ℝ) (isRms : Bool)
    {BN : Nat} (hB : Random.ArangeSizeDomain BN)
    (hr sroB hb hd sdm hrs hx1 hw1 hb1 : Bool)
    (hyS : N ≤ sy) (hroS : N ≤ sro) (hy1S : N ≤ sy1)
    (s : BlockState) :
    GridStructural
      (VeriTile.Bench.Repairs.LayerNormFwdSelectedSource.originalKernel
        X Y W B RESIDUAL X1 W1 B1 Y1 RESIDUAL_OUT ROWSCALE SEEDS DROPOUT_MASK Mean Rstd
        sx sy sr sro sx1 sy1 M N eps dp isRms BN hB hr sroB hb hd sdm hrs hx1 hw1 hb1)
      ⟨[M]⟩ s
      (layerNormFwdWrites Y Y1 RESIDUAL_OUT DROPOUT_MASK Mean Rstd sy sy1 sro M N BN
        isRms sroB hd sdm hx1 hw1)
      (layerNormFwdReadDom X W B RESIDUAL X1 W1 B1 ROWSCALE SEEDS sx sr sx1 M N BN
        hr hb hd hrs hx1 hw1 hb1) := by
  simp only [List.nodup_cons, List.mem_cons, List.not_mem_nil, or_false, not_or,
    ← ne_eq, List.nodup_nil, not_false_eq_true, and_true] at hnodup
  rcases hnodup with ⟨⟨hYY1, hYRO, hYDM, hYM, hYR⟩, ⟨hY1RO, hY1DM, hY1M, hY1R⟩,
    ⟨hRODM, hROM, hROR⟩, ⟨hDMM, hDMR⟩, hMR⟩
  apply mkGridStructural _ _ _ (layerNormFwd_alg_ok ..)
  · intro st idx _ _
    dsimp only [VeriTile.Bench.Repairs.LayerNormFwdSelectedSource.originalKernel,
      ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
      ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
      ComputeOp.toAlgorithm?, Except.bind, Kernel.body]
    -- row = tl.program_id(0).to(tl.int64)
    apply StmtsStruct.assign_exact (v := Tile.scalar (idx.toPids 0 : Int))
    · simp only [evalOp, BlockState.withGridIndex, Option.bind_eq_bind, Option.bind_some,
        Tile.scalar, Int.ofNat_eq_natCast]
      rfl
    · solve_readsWithin_noload
    -- X += row * sx
    apply StmtsStruct.assign_exact (v := Tile.scalar (X, idx.toPids 0 * sx))
    · simp only [evalOp, BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some,
        Tile.ptrAdd, Tile.bop, Tile.scalar, NumericDType.mul, NumericDType.int,
        Broadcast.leftIndex, Broadcast.rightIndex, region_cast_self, Nat.zero_add, Int.ofNat_eq_natCast,
        ← Int.natCast_mul, Int.toNat_natCast]
    · solve_readsWithin_noload
    -- Y += row * sy
    apply StmtsStruct.assign_exact (v := Tile.scalar (Y, idx.toPids 0 * sy))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
        BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some,
        Tile.ptrAdd, Tile.bop, Tile.scalar, NumericDType.mul, NumericDType.int,
        Broadcast.leftIndex, Broadcast.rightIndex, region_cast_self, Nat.zero_add, Int.ofNat_eq_natCast,
        ← Int.natCast_mul, Int.toNat_natCast]
    · solve_readsWithin_noload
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
      · solve_readsWithin_noload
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
        · solve_readsWithin_noload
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
          · solve_readsWithin_noload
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
            · solve_readsWithin_noload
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
            · exact readsWithin_arange _ _ _
            -- __veritile_load_0 = tl.load(X + cols, mask=cols < N, other=0.0)
            apply StmtsStruct.assign_opaque
            · have : HasReg u4 .ptr [] "X" := ⟨_, hX4⟩
              solve_hasEval
            · apply op_readsWithin_load_ptr_maskOther (by solve_readsWithin_noload)
                (by solve_readsWithin_noload) (by solve_readsWithin_noload)
              intro ptrs hptrs i hact
              obtain ⟨masks, hmasks, hmi⟩ := hact
              simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                BlockState.setReg_same, hX4, Option.bind_eq_bind, Option.bind_some] at hptrs hmasks
              cases hptrs; cases hmasks
              rcases i with ⟨j, ⟨⟩⟩
              simp only [Tile.cop, Tile.vec, Tile.scalar, ComparableDType.lt, Broadcast.leftIndex,
                Broadcast.rightIndex, decide_eq_true_eq] at hmi
              simp only [Tile.ptrAdd, Tile.vec, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex]
              exact Or.inl (Or.inl (Or.inl ⟨rfl, ⟨j.val, j.isLt⟩, hmi, rfl⟩))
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
            · intro hhrs
              apply StmtsStruct.assign_opaque
              · have : HasReg u4 .int [] "row" := ⟨_, hrow4⟩
                solve_hasEval
              · apply op_readsWithin_load_region_none (by solve_readsWithin_noload)
                intro offs hoffs i
                simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                  hrow4, Option.bind_eq_bind, Option.bind_some] at hoffs
                cases hoffs
                simp only [Tile.scalar, region_cast_self, Int.toNat_natCast]
                exact Or.inl (Or.inl (Or.inr ⟨hhrs, rfl⟩))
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
              apply StmtsStruct.ifThen_constBool_hit
                (HitBranch := fun a => sdm = Bool.true ∧ a.1 = DROPOUT_MASK.cast ∧
                  ∃ c : Fin BN, c.val < N ∧ a.2 = idx.toPids 0 * N + c.val)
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
                · apply readsWithin_gt
                  · apply readsWithin_withPrecision
                    apply readsWithin_rand
                    · apply readsWithin_castNatToInt; apply readsWithin_castIntToNat; apply readsWithin_mod
                      · apply op_readsWithin_load_region_none (by solve_readsWithin_noload)
                        intro offs hoffs i
                        simp only [evalOp, hrow5, Option.bind_eq_bind, Option.bind_some] at hoffs
                        cases hoffs
                        simp only [Tile.scalar, Int.toNat_natCast]
                        exact Or.inl (Or.inr (Or.inl ⟨hhd, rfl⟩))
                      · exact readsWithin_full (readsWithin_constInt _ _ _)
                    · exact readsWithin_castNatToInt (readsWithin_ref _ _ _ _ _)
                  · exact readsWithin_withPrecision (readsWithin_const _ _ _)
                intro _
                step_opaque_noload -- x = tl.where(keep_mask, ...)
                -- if STORE_DROPOUT_MASK: tl.store(DROPOUT_MASK + row * N + cols, ...)
                apply StmtsStruct.ifThen_constBool_hit
                  (HitBranch := fun a => a.1 = DROPOUT_MASK.cast ∧
                    ∃ c : Fin BN, c.val < N ∧ a.2 = idx.toPids 0 * N + c.val)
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
                  · solve_readsWithin_noload
                  · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                      hcols5, Option.bind_eq_bind, Option.bind_some]
                    apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
                    simp only [Tile.cop, Tile.vec, Tile.scalar, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex]
                    rfl
                  · solve_readsWithin_noload
                  · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                      hrow5, hcols5, Option.bind_eq_bind, Option.bind_some]
                    apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
                    simp only [Tile.bop, Tile.vec, Tile.scalar, NumericDType.add, NumericDType.mul, NumericDType.int,
                      Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast, ← Int.natCast_mul,
                      ← Int.natCast_add, Int.toNat_natCast]
                  · solve_readsWithin_noload
                  · rintro ⟨j, ⟨⟩⟩ hmj
                    simp only [Tile.vec, decide_eq_true_eq] at hmj
                    exact Or.inl (Or.inl (Or.inl ⟨hhd, hsdm, rfl, ⟨j.val, j.isLt⟩, hmj, rfl⟩))
                  · intro u5' hregs5' _ _ _
                    refine StmtsStruct.nil_hit (fun a ⟨⟨h1, c, hc, h2⟩, hn⟩ =>
                      hn ⟨⟨⟨c.val, c.isLt⟩, PUnit.unit⟩, by simp only [Tile.vec, decide_eq_true_eq]; exact hc,
                        Prod.ext h1.symm h2.symm⟩) ?_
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
                  exact StmtsStruct.nil_hit (fun _ ⟨h1, h2⟩ => h2 h1) hInv5''
              · intro _
                exact ⟨hrow5, hY5, hRes5, hRO5, hX1_5, hY1_5, hcols5, hx5⟩
              · intro u6 hInv6 _ _ _
                rcases hInv6 with ⟨hrow6, hY6, hRes6, hRO6, hX1_6, hY1_6, hcols6, hx6⟩
                -- if HAS_X1: load x1; if HAS_ROWSCALE; if HAS_DROPOUT; x += x1
                apply StmtsStruct.ifThen_constBool_hit
                  (HitBranch := fun a => hd = Bool.true ∧ sdm = Bool.true ∧ a.1 = DROPOUT_MASK.cast ∧
                    ∃ c : Fin BN, c.val < N ∧ a.2 = (M + idx.toPids 0) * N + c.val)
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
                  · apply op_readsWithin_load_ptr_maskOther (by solve_readsWithin_noload)
                      (by solve_readsWithin_noload) (by solve_readsWithin_noload)
                    intro ptrs hptrs i hact
                    obtain ⟨masks, hmasks, hmi⟩ := hact
                    simp only [evalOp, hX1Cur, hcols6, Option.bind_eq_bind, Option.bind_some] at hptrs hmasks
                    cases hptrs; cases hmasks
                    rcases i with ⟨j, ⟨⟩⟩
                    simp only [Tile.cop, Tile.vec, Tile.scalar, ComparableDType.lt, Broadcast.leftIndex,
                      Broadcast.rightIndex, decide_eq_true_eq] at hmi
                    simp only [Tile.ptrAdd, Tile.vec, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex]
                    exact Or.inl (Or.inr (Or.inr ⟨hhx1, rfl, ⟨j.val, j.isLt⟩, hmi, rfl⟩))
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
                  · intro hhrs
                    apply StmtsStruct.assign_opaque
                    · have : HasReg u6 .int [] "row" := ⟨_, hrow6⟩
                      solve_hasEval
                    · apply op_readsWithin_load_region_none (by solve_readsWithin_noload)
                      intro offs hoffs i
                      simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                        hrow6, Option.bind_eq_bind, Option.bind_some] at hoffs
                      cases hoffs
                      simp only [Tile.bop, Tile.scalar, NumericDType.add,
                        Broadcast.leftIndex, Broadcast.rightIndex, region_cast_self, Int.ofNat_eq_natCast,
                        ← Int.natCast_add, Int.toNat_natCast]
                      exact Or.inr (Or.inl (Or.inl (Or.inl ⟨hhx1, hhrs, rfl⟩)))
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
                    apply StmtsStruct.ifThen_constBool_hit
                      (HitBranch := fun a => sdm = Bool.true ∧ a.1 = DROPOUT_MASK.cast ∧
                        ∃ c : Fin BN, c.val < N ∧ a.2 = (M + idx.toPids 0) * N + c.val)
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
                      · apply readsWithin_gt
                        · apply readsWithin_withPrecision
                          apply readsWithin_rand
                          · apply readsWithin_castNatToInt; apply readsWithin_castIntToNat; apply readsWithin_mod
                            · apply op_readsWithin_load_region_none (by solve_readsWithin_noload)
                              intro offs hoffs i
                              simp only [evalOp, hrow6a, Option.bind_eq_bind, Option.bind_some] at hoffs
                              cases hoffs
                              simp only [Tile.bop, Tile.scalar, NumericDType.add,
                                Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast,
                                ← Int.natCast_add, Int.toNat_natCast]
                              exact Or.inr (Or.inl (Or.inl (Or.inr ⟨hhx1, hhd, rfl⟩)))
                            · exact readsWithin_full (readsWithin_constInt _ _ _)
                          · exact readsWithin_castNatToInt (readsWithin_ref _ _ _ _ _)
                        · exact readsWithin_withPrecision (readsWithin_const _ _ _)
                      intro _
                      step_opaque_noload -- x1 = tl.where(...)
                      -- if STORE_DROPOUT_MASK inside HAS_X1
                      apply StmtsStruct.ifThen_constBool_hit
                        (HitBranch := fun a => a.1 = DROPOUT_MASK.cast ∧
                          ∃ c : Fin BN, c.val < N ∧ a.2 = (M + idx.toPids 0) * N + c.val)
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
                        · solve_readsWithin_noload
                        · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                            hcols6a, Option.bind_eq_bind, Option.bind_some]
                          apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
                          simp only [Tile.cop, Tile.vec, Tile.scalar, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex]
                          rfl
                        · solve_readsWithin_noload
                        · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                            hrow6a, hcols6a, Option.bind_eq_bind, Option.bind_some]
                          apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
                          simp only [Tile.bop, Tile.vec, Tile.scalar, NumericDType.add, NumericDType.mul, NumericDType.int,
                            Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast, ← Int.natCast_add,
                            ← Int.natCast_mul, Int.toNat_natCast]
                        · solve_readsWithin_noload
                        · rintro ⟨j, ⟨⟩⟩ hmj
                          simp only [Tile.vec, decide_eq_true_eq] at hmj
                          exact Or.inl (Or.inl (Or.inr ⟨hhx1, hhd, hsdm, rfl, ⟨j.val, j.isLt⟩, hmj, rfl⟩))
                        · intro u6b hregs6b _ _ _
                          refine StmtsStruct.nil_hit (fun a ⟨⟨h1, c, hc, h2⟩, hn⟩ =>
                            hn ⟨⟨⟨c.val, c.isLt⟩, PUnit.unit⟩, by simp only [Tile.vec, decide_eq_true_eq]; exact hc,
                              Prod.ext h1.symm h2.symm⟩) ?_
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
                        exact StmtsStruct.nil_hit (fun _ ⟨h1, h2⟩ => h2 h1) hInv6c
                    · intro _
                      exact ⟨hrow6a, hY6a, hRes6a, hRO6a, hY1_6a, hcols6a, hx6a, hx1_6a⟩
                    · intro u6d hInv6d _ _ _
                      rcases hInv6d with ⟨hrow6d, hY6d, hRes6d, hRO6d, hY1_6d, hcols6d, hx6d, hx1_6d⟩
                      step_opaque_noload -- x += x1
                      refine StmtsStruct.nil_hit (fun _ ⟨h1, h2⟩ => h2 h1) ?_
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
                    · apply op_readsWithin_load_ptr_maskOther (by solve_readsWithin_noload)
                        (by solve_readsWithin_noload) (by solve_readsWithin_noload)
                      intro ptrs hptrs i hact
                      obtain ⟨masks, hmasks, hmi⟩ := hact
                      simp only [evalOp, hResCur, hcols7, Option.bind_eq_bind, Option.bind_some] at hptrs hmasks
                      cases hptrs; cases hmasks
                      rcases i with ⟨j, ⟨⟩⟩
                      simp only [Tile.cop, Tile.vec, Tile.scalar, ComparableDType.lt, Broadcast.leftIndex,
                        Broadcast.rightIndex, decide_eq_true_eq] at hmi
                      simp only [Tile.ptrAdd, Tile.vec, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex]
                      exact Or.inr (Or.inl (Or.inr (Or.inl ⟨hhr, rfl, ⟨j.val, j.isLt⟩, hmi, rfl⟩)))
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
                    apply StmtsStruct.ifThen_constBool_hit
                      (HitBranch := fun a => a.1 = RESIDUAL_OUT ∧
                        ∃ c : Fin BN, c.val < N ∧ a.2 = idx.toPids 0 * sro + c.val)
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
                      · solve_readsWithin_noload
                      · simp only [evalOp, hcols8, Option.bind_eq_bind, Option.bind_some]
                        apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
                        simp only [Tile.cop, Tile.vec, Tile.scalar, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex]
                        rfl
                      · solve_readsWithin_noload
                      · simp only [evalOp, hROCur, hcols8, Option.bind_eq_bind, Option.bind_some]
                        apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
                        simp only [Tile.ptrAdd, Tile.vec, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex]
                      · solve_readsWithin_noload
                      · rintro ⟨j, ⟨⟩⟩ hmj
                        simp only [Tile.vec, decide_eq_true_eq] at hmj
                        exact Or.inl (Or.inr (Or.inl ⟨hsro, rfl, ⟨j.val, j.isLt⟩, hmj, rfl⟩))
                      · intro u8' hregs8' _ _ _
                        refine StmtsStruct.nil_hit (fun a ⟨⟨h1, c, hc, h2⟩, hn⟩ =>
                          hn ⟨⟨⟨c.val, c.isLt⟩, PUnit.unit⟩, by simp only [Tile.vec, decide_eq_true_eq]; exact hc,
                            Prod.ext h1.symm h2.symm⟩) ?_
                        exact ⟨by rw [hregs8']; exact hrow8, by rw [hregs8']; exact hY8,
                          fun h => by rw [hregs8']; exact hY1_8 h,
                          by rw [hregs8']; exact hcols8, by rw [HasReg, hregs8']; exact hx8⟩
                    · intro _
                      exact ⟨hrow8, hY8, hY1_8, hcols8, hx8⟩
                    · intro u9 hInv9 _ _ _
                      rcases hInv9 with ⟨hrow9, hY9, hY1_9, hcols9, hx9⟩
                      have hcols9Has : HasReg u9 .nat [Random.i32ArangeSize BN hB] "cols" := ⟨_, hcols9⟩
                      -- if not IS_RMS_NORM: mean; store(Mean+row, mean); xbar; var else xbar; var
                      apply StmtsStruct.ifThenElse_notConstBool_hit
                        (HitThen := fun a => a = (Mean, idx.toPids 0))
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
                        · solve_readsWithin_noload
                        · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                            hrow9, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Int.toNat_natCast]
                        · solve_readsWithin_noload
                        · intro _; exact Or.inl (Or.inr (Or.inr ⟨hrmsFalse, by simp only [Tile.scalar, region_cast_self]⟩))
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
                          refine StmtsStruct.nil_hit (fun a ⟨hEq, hn⟩ =>
                            hn ⟨PUnit.unit, by simp only [Tile.scalar, region_cast_self]; exact hEq.symm⟩) ?_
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
                        · solve_readsWithin_noload
                        · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                            hrow10, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Int.toNat_natCast]
                        · solve_readsWithin_noload
                        · intro _; exact Or.inr (Or.inl (Or.inl (by simp only [Tile.scalar, region_cast_self])))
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
                          · solve_readsWithin_noload
                          -- w = tl.load(W + cols, mask=mask).to(fp32)
                          apply StmtsStruct.assign_opaque
                          · have : HasReg u11 .nat [Random.i32ArangeSize BN hB] "cols" := ⟨_, hcols11⟩
                            solve_hasEval
                          · apply op_readsWithin_load_region_mask (by solve_readsWithin_noload) (by solve_readsWithin_noload)
                            intro offs hoffs i hact
                            obtain ⟨masks, hmasks, hmi⟩ := hact
                            simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                              BlockState.setReg_same, hcols11] at hoffs hmasks
                            cases hoffs; cases hmasks
                            rcases i with ⟨j, ⟨⟩⟩
                            simp only [Tile.vec, decide_eq_true_eq] at hmi
                            simp only [Tile.vec, region_cast_self]
                            exact Or.inr (Or.inl (Or.inr (Or.inr ⟨rfl, ⟨j.val, j.isLt⟩, hmi, rfl⟩)))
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
                          · intro hhb
                            apply StmtsStruct.assign_opaque
                            · have : HasReg u11 .nat [Random.i32ArangeSize BN hB] "cols" := ⟨_, hcols11⟩
                              solve_hasEval
                            · apply op_readsWithin_load_region_mask (by solve_readsWithin_noload) (by solve_readsWithin_noload)
                              intro offs hoffs i hact
                              obtain ⟨masks, hmasks, hmi⟩ := hact
                              simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                                BlockState.setReg_same, hcols11] at hoffs hmasks
                              cases hoffs; cases hmasks
                              rcases i with ⟨j, ⟨⟩⟩
                              simp only [Tile.vec, decide_eq_true_eq] at hmi
                              simp only [Tile.vec, region_cast_self]
                              exact Or.inr (Or.inr (Or.inl (Or.inl ⟨hhb, rfl, ⟨j.val, j.isLt⟩, hmi, rfl⟩)))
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
                            · solve_readsWithin_noload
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
                            · solve_readsWithin_noload
                            intro _
                            -- tl.store(Y + cols, y, mask=mask)
                            apply StmtsStruct.store_ptr_mask
                              (ptrs := Tile.vec (fun j : Fin (Random.i32ArangeSize BN hB) => (Y, idx.toPids 0 * sy + j.val)))
                              (masks := Tile.vec (fun j : Fin (Random.i32ArangeSize BN hB) => decide (j.val < N)))
                            · solve_hasEval
                            · solve_readsWithin_noload
                            · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hmask12]
                            · solve_readsWithin_noload
                            · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                                hY12, hcols12, Option.bind_eq_bind, Option.bind_some]
                              apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
                              simp only [Tile.ptrAdd, Tile.vec, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex]
                            · solve_readsWithin_noload
                            · rintro ⟨j, ⟨⟩⟩ hmj
                              simp only [Tile.vec, decide_eq_true_eq] at hmj
                              exact Or.inr (Or.inl (Or.inr ⟨rfl, ⟨j.val, j.isLt⟩, hmj, rfl⟩))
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
                              apply StmtsStruct.ifThen_constBool_hit
                                (HitBranch := fun a => a.1 = Y1 ∧ ∃ c : Fin BN, c.val < N ∧ a.2 = idx.toPids 0 * sy1 + c.val)
                                (Inv := fun _ => True)
                              · intro hhw1
                                have hY1Cur := hY1_13 hhw1
                                apply StmtsStruct.assign_opaque
                                · have : HasReg u13 .nat [Random.i32ArangeSize BN hB] "cols" := ⟨_, hcols13⟩
                                  have : HasReg u13 .bool [Random.i32ArangeSize BN hB] "mask" := ⟨_, hmask13⟩
                                  solve_hasEval
                                · apply op_readsWithin_load_region_mask (by solve_readsWithin_noload) (by solve_readsWithin_noload)
                                  intro offs hoffs i hact
                                  obtain ⟨masks, hmasks, hmi⟩ := hact
                                  simp only [evalOp, hcols13, hmask13] at hoffs hmasks
                                  cases hoffs; cases hmasks
                                  rcases i with ⟨j, ⟨⟩⟩
                                  simp only [Tile.vec, decide_eq_true_eq] at hmi
                                  simp only [Tile.vec, region_cast_self]
                                  exact Or.inr (Or.inr (Or.inl (Or.inr ⟨hhw1, rfl, ⟨j.val, j.isLt⟩, hmi, rfl⟩)))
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
                                · intro hhb1
                                  apply StmtsStruct.assign_opaque
                                  · have : HasReg u13 .nat [Random.i32ArangeSize BN hB] "cols" := ⟨_, hcols13⟩
                                    have : HasReg u13 .bool [Random.i32ArangeSize BN hB] "mask" := ⟨_, hmask13⟩
                                    solve_hasEval
                                  · apply op_readsWithin_load_region_mask (by solve_readsWithin_noload) (by solve_readsWithin_noload)
                                    intro offs hoffs i hact
                                    obtain ⟨masks, hmasks, hmi⟩ := hact
                                    simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                                      hcols13, hmask13] at hoffs hmasks
                                    cases hoffs; cases hmasks
                                    rcases i with ⟨j, ⟨⟩⟩
                                    simp only [Tile.vec, decide_eq_true_eq] at hmi
                                    simp only [Tile.vec, region_cast_self]
                                    exact Or.inr (Or.inr (Or.inr ⟨hhw1, hhb1, rfl, ⟨j.val, j.isLt⟩, hmi, rfl⟩))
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
                                  · solve_readsWithin_noload
                                  intro _
                                  -- tl.store(Y1 + cols, y1, mask=mask)
                                  apply StmtsStruct.store_ptr_mask
                                    (ptrs := Tile.vec (fun j : Fin (Random.i32ArangeSize BN hB) => (Y1, idx.toPids 0 * sy1 + j.val)))
                                    (masks := Tile.vec (fun j : Fin (Random.i32ArangeSize BN hB) => decide (j.val < N)))
                                  · solve_hasEval
                                  · solve_readsWithin_noload
                                  · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hmask14]
                                  · solve_readsWithin_noload
                                  · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                                      hY1_14, hcols14, Option.bind_eq_bind, Option.bind_some]
                                    apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
                                    simp only [Tile.ptrAdd, Tile.vec, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex]
                                  · solve_readsWithin_noload
                                  · rintro ⟨j, ⟨⟩⟩ hmj
                                    simp only [Tile.vec, decide_eq_true_eq] at hmj
                                    exact Or.inr (Or.inr ⟨hhw1, rfl, ⟨j.val, j.isLt⟩, hmj, rfl⟩)
                                  · intro _ _ _ _ _
                                    exact StmtsStruct.nil_hit (fun a ⟨⟨h1, c, hc, h2⟩, hn⟩ =>
                                      hn ⟨⟨⟨c.val, c.isLt⟩, PUnit.unit⟩, by simp only [Tile.vec, decide_eq_true_eq]; exact hc,
                                        Prod.ext h1.symm h2.symm⟩) trivial
                              · intro _; trivial
                              · intro _ _ _ _ _
                                refine StmtsStruct.nil_hit (fun a ⟨⟨⟨⟨⟨⟨⟨hW, hndm0⟩, hndm1⟩, hnro⟩, hnm⟩, hnr⟩, hnY⟩, hnY1⟩ => ?_) trivial
                                rcases hW with (((hdm0 | hdm1) | (hro | hm)) | ((hrst | hy) | hy1))
                                · exact hndm0 hdm0
                                · exact hndm1 hdm1
                                · exact hnro hro
                                · exact hnm hm
                                · exact hnr ⟨PUnit.unit, by simp only [Tile.scalar, region_cast_self]; exact hrst.symm⟩
                                · rcases hy with ⟨h1, c, hc, h2⟩
                                  exact hnY ⟨⟨⟨c.val, c.isLt⟩, PUnit.unit⟩, by simp only [Tile.vec, decide_eq_true_eq]; exact hc,
                                    Prod.ext h1.symm h2.symm⟩
                                · exact hnY1 hy1
  · intro i j hne ⟨reg, o⟩ h1 h2
    have hpidNe : i.toPids 0 ≠ j.toPids 0 := gridIndex1D_ne_pid0 hne
    have hiLt : i.toPids 0 < M := gridIndex1D_pid0_lt i
    have hjLt : j.toPids 0 < M := gridIndex1D_pid0_lt j
    rcases h1 with (((⟨_, _, h1dm, c1, hc1, ho1⟩ | ⟨_, _, _, h1dm, c1, hc1, ho1⟩) |
      (⟨_, h1ro, c1, hc1, ho1⟩ | ⟨_, h1m⟩)) | ((h1r | ⟨h1y, c1, hc1, ho1⟩) | ⟨_, h1y1, c1, hc1, ho1⟩)) <;>
    rcases h2 with (((⟨_, _, h2dm, c2, hc2, ho2⟩ | ⟨_, _, _, h2dm, c2, hc2, ho2⟩) |
      (⟨_, h2ro, c2, hc2, ho2⟩ | ⟨_, h2m⟩)) | ((h2r | ⟨h2y, c2, hc2, ho2⟩) | ⟨_, h2y1, c2, hc2, ho2⟩))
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

/-- Per-program input read domain for `layer_norm_triton` forward program `idx` on grid `⟨[M]⟩`. -/
def layerNormTritonFwdReadDom (X W B : RegionName) (stride N : Nat) {M : Nat}
    (idx : GridIndex ⟨[M]⟩) : WriteFootprint :=
  fun a =>
    (a.1 = X ∧ ∃ c : Nat, c < N ∧ a.2 = idx.toPids 0 * stride + c) ∨
    (a.1 = W ∧ ∃ c : Nat, c < N ∧ a.2 = c) ∨
    (a.1 = B ∧ ∃ c : Nat, c < N ∧ a.2 = c)

/-- Exact algorithm-layer projection for `layer_norm_triton` (`forwardKernel`). -/
theorem layerNormTriton_forward_alg_ok (X Y W B Mean Rstd : RegionName)
    (stride N BLOCK_SIZE : Nat) (eps : ℝ) :
    (VeriTile.Bench.Repairs.LayerNormTriton.forwardKernel X Y W B Mean Rstd stride N BLOCK_SIZE eps).toAlgorithm? =
      Except.ok (VeriTile.Bench.Repairs.LayerNormTriton.forwardKernel X Y W B Mean Rstd stride N BLOCK_SIZE eps).toAlgKernel :=
  rfl

/-- Whole-grid structural opaque-FP contract for `layer_norm_triton` (`forwardKernel`, 3 `forRangeInt` loops). -/
theorem layerNormTriton_forward_structural (X Y W B Mean Rstd : RegionName)
    (hnodup : [Y, Mean, Rstd].Nodup)
    {M stride N BLOCK_SIZE : Nat} (eps : ℝ)
    (hB : 0 < BLOCK_SIZE) (hNS : N ≤ stride) (s : BlockState) :
    GridStructural
      (VeriTile.Bench.Repairs.LayerNormTriton.forwardKernel X Y W B Mean Rstd stride N BLOCK_SIZE eps)
      ⟨[M]⟩ s
      (layerNormTritonFwdWrites Y Mean Rstd stride N)
      (layerNormTritonFwdReadDom X W B stride N) := by
  simp only [List.nodup_cons, List.mem_cons, List.not_mem_nil, or_false, not_or,
    ← ne_eq, List.nodup_nil, not_false_eq_true, and_true] at hnodup
  rcases hnodup with ⟨⟨hYM, hYR⟩, hMR⟩
  apply mkGridStructural _ _ _ (layerNormTriton_forward_alg_ok ..)
  · intro st idx _ _
    dsimp only [VeriTile.Bench.Repairs.LayerNormTriton.forwardKernel,
      ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
      ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
      ComputeOp.toAlgorithm?, Except.bind, Kernel.body]
    -- row, stride, N
    apply StmtsStruct.assign_exact (v := Tile.scalar (idx.toPids 0 : Int))
    · simp only [evalOp, BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids,
        Option.bind_eq_bind, Option.bind_some, Tile.scalar, Int.ofNat_eq_natCast]
    · solve_readsWithin_noload
    step_opaque_noload -- stride
    step_opaque_noload -- N
    -- Y += row * stride
    apply StmtsStruct.assign_exact (v := Tile.scalar (Y, idx.toPids 0 * stride))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
        BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some,
        Tile.ptrAdd, Tile.bop, Tile.scalar, NumericDType.mul, NumericDType.int,
        Broadcast.leftIndex, Broadcast.rightIndex, region_cast_self, Nat.zero_add,
        Int.ofNat_eq_natCast, ← Int.natCast_mul, Int.toNat_natCast]
    · solve_readsWithin_noload
    -- X += row * stride
    apply StmtsStruct.assign_exact (v := Tile.scalar (X, idx.toPids 0 * stride))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
        BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some,
        Tile.ptrAdd, Tile.bop, Tile.scalar, NumericDType.mul, NumericDType.int,
        Broadcast.leftIndex, Broadcast.rightIndex, region_cast_self, Nat.zero_add,
        Int.ofNat_eq_natCast, ← Int.natCast_mul, Int.toNat_natCast]
    · solve_readsWithin_noload
    step_opaque_noload -- _mean
    -- Loop 1: for off in range(0, N, BLOCK_SIZE)
    apply StmtsStruct.forRangeInt_cons (sv := Tile.scalar (0 : Int)) (ev := Tile.scalar (N : Int))
      (stv := Tile.scalar BLOCK_SIZE)
      (Pinv := fun cur u =>
        (0 : Int) ≤ cur ∧
        u.regs .int [] "row" = some (Tile.scalar (idx.toPids 0 : Int)) ∧
        u.regs .ptr [] "Y" = some (Tile.scalar (Y, idx.toPids 0 * stride)) ∧
        u.regs .ptr [] "X" = some (Tile.scalar (X, idx.toPids 0 * stride)) ∧
        HasReg u .real [BLOCK_SIZE] "_mean")
    · simp only [evalOp, Int.ofNat_eq_natCast, Nat.cast_zero]
    · solve_readsWithin_noload
    · simp only [evalOp, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Int.ofNat_eq_natCast]
    · solve_readsWithin_noload
    · simp only [evalOp]
    · solve_readsWithin_noload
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
      · solve_readsWithin_noload
      -- __veritile_load_0 = tl.load(X + cols, mask=cols < N, other=0.)
      apply StmtsStruct.assign_opaque
      · have : HasReg u .ptr [] "X" := ⟨_, hX⟩
        solve_hasEval
      · apply op_readsWithin_load_ptr_maskOther (by solve_readsWithin_noload)
          (by solve_readsWithin_noload) (by solve_readsWithin_noload)
        intro ptrs hptrs i hact
        obtain ⟨masks, hmasks, hmi⟩ := hact
        simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
          BlockState.setReg_same, hX, Option.bind_eq_bind, Option.bind_some] at hptrs hmasks
        cases hptrs; cases hmasks
        rcases i with ⟨j, ⟨⟩⟩
        simp only [Tile.cop, Tile.vec, Tile.scalar, ComparableDType.lt, ComparableDType.int,
          Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast, decide_eq_true_eq] at hmi
        have hmi' : cur + (j.val : Int) < (N : Int) := hmi
        simp only [Tile.ptrAdd, Tile.vec, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex]
        exact Or.inl ⟨rfl, (cur + (j.val : Int)).toNat, by omega, rfl⟩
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
        (Pinv := fun cur u =>
          (0 : Int) ≤ cur ∧
          u.regs .int [] "row" = some (Tile.scalar (idx.toPids 0 : Int)) ∧
          u.regs .ptr [] "Y" = some (Tile.scalar (Y, idx.toPids 0 * stride)) ∧
          u.regs .ptr [] "X" = some (Tile.scalar (X, idx.toPids 0 * stride)) ∧
          HasReg u .real [] "mean" ∧
          HasReg u .real [BLOCK_SIZE] "_var")
      · simp only [evalOp, Int.ofNat_eq_natCast, Nat.cast_zero]
      · solve_readsWithin_noload
      · simp only [evalOp, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Int.ofNat_eq_natCast]
      · solve_readsWithin_noload
      · simp only [evalOp]
      · solve_readsWithin_noload
      · exact Nat.ne_of_gt hB
      · refine ⟨le_refl 0, ?_, ?_, ?_, by solve_hasReg, by solve_hasReg⟩ <;>
          simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hrow1, hY1, hX1]
      · intro cur u _ ⟨hcurNN, hrow, hY, hX, hmean, hvarAcc⟩
        apply StmtsStruct.assign_exact (v := Tile.vec (fun j : Fin BLOCK_SIZE => cur + (j.val : Int)))
        · simp only [evalOp, BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some]
          apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
          simp only [Tile.bop, Tile.vec, Tile.scalar, NumericDType.add, NumericDType.int,
            Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast]
        · solve_readsWithin_noload
        apply StmtsStruct.assign_opaque
        · have : HasReg u .ptr [] "X" := ⟨_, hX⟩
          solve_hasEval
        · apply op_readsWithin_load_ptr_maskOther (by solve_readsWithin_noload)
            (by solve_readsWithin_noload) (by solve_readsWithin_noload)
          intro ptrs hptrs i hact
          obtain ⟨masks, hmasks, hmi⟩ := hact
          simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
            BlockState.setReg_same, hX, Option.bind_eq_bind, Option.bind_some] at hptrs hmasks
          cases hptrs; cases hmasks
          rcases i with ⟨j, ⟨⟩⟩
          simp only [Tile.cop, Tile.vec, Tile.scalar, ComparableDType.lt, Broadcast.leftIndex,
            Broadcast.rightIndex, Int.ofNat_eq_natCast, decide_eq_true_eq] at hmi
          have hmi' : cur + (j.val : Int) < (N : Int) := hmi
          simp only [Tile.ptrAdd, Tile.vec, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex]
          exact Or.inl ⟨rfl, (cur + (j.val : Int)).toNat, by omega, rfl⟩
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
        · solve_readsWithin_noload
        · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
            hrow2, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Int.toNat_natCast]
        · solve_readsWithin_noload
        · intro _; exact Or.inl (by simp only [Tile.scalar, region_cast_self])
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
          · solve_readsWithin_noload
          · simp only [evalOp, hrow3, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Int.toNat_natCast]
          · solve_readsWithin_noload
          · intro _; exact Or.inr (Or.inl (by simp only [Tile.scalar, region_cast_self]))
          · intro u4 hregs4 _ _ _
            have hY4 : u4.regs .ptr [] "Y" = some (Tile.scalar (Y, idx.toPids 0 * stride)) := by
              rw [hregs4]; exact hY3
            have hX4 : u4.regs .ptr [] "X" = some (Tile.scalar (X, idx.toPids 0 * stride)) := by
              rw [hregs4]; exact hX3
            have hmean4 : HasReg u4 .real [] "mean" := by rw [HasReg, hregs4]; exact hmean3
            have hrstd4 : HasReg u4 .real [] "rstd" := by rw [HasReg, hregs4]; exact hrstd3
            -- Loop 3: for off in range(0, N, BLOCK_SIZE)
            apply StmtsStruct.forRangeInt_cons_hit (sv := Tile.scalar (0 : Int)) (ev := Tile.scalar (N : Int))
              (stv := Tile.scalar BLOCK_SIZE)
              (StepHit := fun cur a =>
                a.1 = Y ∧ ∃ j : Fin BLOCK_SIZE, cur + (j.val : Int) < (N : Int) ∧
                  a.2 = idx.toPids 0 * stride + (cur + (j.val : Int)).toNat)
              (Pinv := fun cur u =>
                (0 : Int) ≤ cur ∧
                u.regs .ptr [] "Y" = some (Tile.scalar (Y, idx.toPids 0 * stride)) ∧
                u.regs .ptr [] "X" = some (Tile.scalar (X, idx.toPids 0 * stride)) ∧
                HasReg u .real [] "mean" ∧
                HasReg u .real [] "rstd")
            · simp only [evalOp, Int.ofNat_eq_natCast, Nat.cast_zero]
            · solve_readsWithin_noload
            · simp only [evalOp, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Int.ofNat_eq_natCast]
            · solve_readsWithin_noload
            · simp only [evalOp]
            · solve_readsWithin_noload
            · exact Nat.ne_of_gt hB
            · exact ⟨le_refl 0, hY4, hX4, hmean4, hrstd4⟩
            · intro cur u _ ⟨hcurNN, hY, hX, hmean, hrstd⟩
              -- cols
              apply StmtsStruct.assign_exact (v := Tile.vec (fun j : Fin BLOCK_SIZE => cur + (j.val : Int)))
              · simp only [evalOp, BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some]
                apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
                simp only [Tile.bop, Tile.vec, Tile.scalar, NumericDType.add, NumericDType.int,
                  Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast]
              · solve_readsWithin_noload
              -- mask
              apply StmtsStruct.assign_exact (v := Tile.vec (fun j : Fin BLOCK_SIZE => decide (cur + (j.val : Int) < (N : Int))))
              · simp only [evalOp, BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some]
                apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
                simp only [Tile.cop, Tile.vec, Tile.scalar, ComparableDType.lt, Broadcast.leftIndex,
                  Broadcast.rightIndex, Int.ofNat_eq_natCast]
                rfl
              · solve_readsWithin_noload
              -- w = tl.load(W + cols, mask=mask)
              apply StmtsStruct.assign_opaque
              · solve_hasEval
              · apply op_readsWithin_load_region_mask (by solve_readsWithin_noload) (by solve_readsWithin_noload)
                intro offs hoffs i hact
                obtain ⟨masks, hmasks, hmi⟩ := hact
                simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                  BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some] at hoffs hmasks
                cases hoffs; cases hmasks
                rcases i with ⟨j, ⟨⟩⟩
                simp only [Tile.vec, decide_eq_true_eq] at hmi
                simp only [Tile.vec, region_cast_self]
                exact Or.inr (Or.inl ⟨rfl, (cur + (j.val : Int)).toNat, by omega, rfl⟩)
              intro _
              -- b = tl.load(B + cols, mask=mask)
              apply StmtsStruct.assign_opaque
              · solve_hasEval
              · apply op_readsWithin_load_region_mask (by solve_readsWithin_noload) (by solve_readsWithin_noload)
                intro offs hoffs i hact
                obtain ⟨masks, hmasks, hmi⟩ := hact
                simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                  BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some] at hoffs hmasks
                cases hoffs; cases hmasks
                rcases i with ⟨j, ⟨⟩⟩
                simp only [Tile.vec, decide_eq_true_eq] at hmi
                simp only [Tile.vec, region_cast_self]
                exact Or.inr (Or.inr ⟨rfl, (cur + (j.val : Int)).toNat, by omega, rfl⟩)
              intro _
              -- __veritile_load_2 = tl.load(X + cols, mask=mask, other=0.)
              apply StmtsStruct.assign_opaque
              · have : HasReg u .ptr [] "X" := ⟨_, hX⟩
                solve_hasEval
              · apply op_readsWithin_load_ptr_maskOther (by solve_readsWithin_noload)
                  (by solve_readsWithin_noload) (by solve_readsWithin_noload)
                intro ptrs hptrs i hact
                obtain ⟨masks, hmasks, hmi⟩ := hact
                simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                  BlockState.setReg_same, hX, Option.bind_eq_bind, Option.bind_some] at hptrs hmasks
                cases hptrs; cases hmasks
                rcases i with ⟨j, ⟨⟩⟩
                simp only [Tile.vec, decide_eq_true_eq] at hmi
                simp only [Tile.ptrAdd, Tile.vec, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex]
                exact Or.inl ⟨rfl, (cur + (j.val : Int)).toNat, by omega, rfl⟩
              intro _
              step_opaque_noload -- x
              step_opaque_noload -- x_hat
              step_opaque_noload -- y
              -- tl.store(Y + cols, y, mask=mask)
              apply StmtsStruct.store_ptr_mask
                (ptrs := Tile.vec (fun j : Fin BLOCK_SIZE => (Y, idx.toPids 0 * stride + (cur + (j.val : Int)).toNat)))
                (masks := Tile.vec (fun j : Fin BLOCK_SIZE => decide (cur + (j.val : Int) < (N : Int))))
              · solve_hasEval
              · solve_readsWithin_noload
              · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                  BlockState.setReg_same]
              · solve_readsWithin_noload
              · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                  BlockState.setReg_same, hY, Option.bind_eq_bind, Option.bind_some]
                apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
                simp only [Tile.ptrAdd, Tile.vec, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex]
              · solve_readsWithin_noload
              · rintro ⟨j, ⟨⟩⟩ hmj
                simp only [Tile.vec, decide_eq_true_eq] at hmj
                exact Or.inr (Or.inr ⟨rfl, (cur + (j.val : Int)).toNat, by omega, rfl⟩)
              · intro u5 hregs5 _ _ _
                refine StmtsStruct.nil_hit (fun a ⟨⟨h1, j, hj, h2⟩, hn⟩ =>
                  hn ⟨⟨j, PUnit.unit⟩, by simp only [Tile.vec, decide_eq_true_eq]; exact hj,
                    Prod.ext h1.symm h2.symm⟩) ?_
                refine ⟨by simp only [Tile.scalar]; omega, ?_, ?_, by rw [HasReg, hregs5]; solve_hasReg,
                  by rw [HasReg, hregs5]; solve_hasReg⟩ <;>
                  rw [hregs5] <;>
                  simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hY, hX]
            · intro _ _ _ _ _ _ _
              refine StmtsStruct.nil_hit (fun a ⟨⟨⟨hW, hnM⟩, hnR⟩, hnY⟩ => ?_) trivial
              rcases hW with hM | hR | ⟨h1, c, hc, h2⟩
              · exact hnM ⟨PUnit.unit, by simp only [Tile.scalar, region_cast_self]; exact hM.symm⟩
              · exact hnR ⟨PUnit.unit, by simp only [Tile.scalar, region_cast_self]; exact hR.symm⟩
              · obtain ⟨h1', h2', h3'⟩ := div_mod_cover_int hB hc
                refine hnY ⟨c / BLOCK_SIZE, h1', h1, ⟨c % BLOCK_SIZE, Nat.mod_lt c hB⟩, h2', ?_⟩
                simp only [Tile.scalar]
                rw [h3']; exact h2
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

/-- Per-program input read domain for `layernorm_fwd_triton` on 2D grid `⟨[SeqLen, Heads]⟩`. -/
def layernormFwdTritonReadDom (p : VeriTile.Bench.Repairs.LayernormFwdTriton.Source.Parameters)
    {SeqLen Heads : Nat} (idx : GridIndex ⟨[SeqLen, Heads]⟩) : WriteFootprint :=
  fun a =>
    (a.1 = p.x ∧ ∃ c : Nat, c < p.columns ∧
      a.2 = idx.toPids 0 * p.xSeqStride + idx.toPids 1 * p.xHeadStride + c * p.xDimStride) ∨
    (a.1 = p.weight ∧ ∃ c : Nat, c < p.columns ∧
      a.2 = idx.toPids 1 * p.weightHeadStride + c * p.weightDimStride)

/-- Exact algorithm-layer projection for `layernorm_fwd_triton` (`Source.kernel`). -/
theorem layernormFwdTriton_alg_ok (p : VeriTile.Bench.Repairs.LayernormFwdTriton.Source.Parameters) :
    (VeriTile.Bench.Repairs.LayernormFwdTriton.Source.kernel p).toAlgorithm? =
      Except.ok (VeriTile.Bench.Repairs.LayernormFwdTriton.Source.kernel p).toAlgKernel :=
  rfl

/-- Whole-grid structural opaque-FP contract for `layernorm_fwd_triton` on 2D grid `⟨[SeqLen, Heads]⟩`. -/
theorem layernormFwdTriton_structural
    (p : VeriTile.Bench.Repairs.LayernormFwdTriton.Source.Parameters)
    {SeqLen Heads : Nat}
    (hBlock : 0 < p.block)
    (hyD : 0 < p.yDimStride) (hyH : p.columns * p.yDimStride ≤ p.yHeadStride)
    (hyS : Heads * p.yHeadStride ≤ p.ySeqStride)
    (s : BlockState) (heps : HasReg s .real [] "eps") :
    GridStructural
      (VeriTile.Bench.Repairs.LayernormFwdTriton.Source.kernel p)
      ⟨[SeqLen, Heads]⟩ s
      (layernormFwdTritonWrites p)
      (layernormFwdTritonReadDom p) := by
  apply mkGridStructural _ _ _ (layernormFwdTriton_alg_ok p)
  · intro st idx hregs _
    have hepsIdx : HasReg (st.withGridIndex idx) .real [] "eps" := by
      rw [HasReg, BlockState.withGridIndex_regs, hregs]
      exact heps
    dsimp only [VeriTile.Bench.Repairs.LayernormFwdTriton.Source.kernel,
      VeriTile.Bench.Repairs.LayernormFwdTriton.runtimeKernel,
      ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
      ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
      ComputeOp.toAlgorithm?, Except.bind, Kernel.body]
    -- Seq, H
    apply StmtsStruct.assign_exact (v := Tile.scalar (idx.toPids 0 : Int))
    · simp only [evalOp, BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids,
        Option.bind_eq_bind, Option.bind_some, Tile.scalar, Int.ofNat_eq_natCast]
    · solve_readsWithin_noload
    apply StmtsStruct.assign_exact (v := Tile.scalar (idx.toPids 1 : Int))
    · simp only [evalOp, BlockState.setReg_pids, BlockState.withGridIndex, BlockState.withPids,
        BlockState.withNumPids, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Int.ofNat_eq_natCast]
    · solve_readsWithin_noload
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
    · solve_readsWithin_noload
    -- step
    step_opaque_noload
    -- lanes = arange(0, block).to(int64)
    apply StmtsStruct.assign_exact (v := Tile.vec (fun j : Fin p.block => (j.val : Int)))
    · simp only [evalOp, Option.bind_eq_bind, Option.bind_some]
      apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
      simp only [Tile.vec, Int.ofNat_eq_natCast]
    · solve_readsWithin_noload
    -- X += Seq * stride_x_N + H * stride_x_hn
    apply StmtsStruct.assign_exact (v := Tile.scalar (p.x, idx.toPids 0 * p.xSeqStride + idx.toPids 1 * p.xHeadStride))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
        BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some,
        Tile.ptrAdd, Tile.bop, Tile.scalar, NumericDType.add, NumericDType.mul, NumericDType.int,
        Broadcast.leftIndex, Broadcast.rightIndex, region_cast_self, Nat.zero_add,
        Int.ofNat_eq_natCast, ← Int.natCast_mul, ← Int.natCast_add, Int.toNat_natCast]
    · solve_readsWithin_noload
    -- Y += Seq * stride_y_N + H * stride_y_hn
    apply StmtsStruct.assign_exact (v := Tile.scalar (p.y, idx.toPids 0 * p.ySeqStride + idx.toPids 1 * p.yHeadStride))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
        BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some,
        Tile.ptrAdd, Tile.bop, Tile.scalar, NumericDType.add, NumericDType.mul, NumericDType.int,
        Broadcast.leftIndex, Broadcast.rightIndex, region_cast_self, Nat.zero_add,
        Int.ofNat_eq_natCast, ← Int.natCast_mul, ← Int.natCast_add, Int.toNat_natCast]
    · solve_readsWithin_noload
    -- W += H * stride_w_hn
    apply StmtsStruct.assign_exact (v := Tile.scalar (p.weight, idx.toPids 1 * p.weightHeadStride))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
        BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some,
        Tile.ptrAdd, Tile.bop, Tile.scalar, NumericDType.mul, NumericDType.int,
        Broadcast.leftIndex, Broadcast.rightIndex, region_cast_self, Nat.zero_add,
        Int.ofNat_eq_natCast, ← Int.natCast_mul, Int.toNat_natCast]
    · solve_readsWithin_noload
    step_opaque_noload -- _mean
    -- Loop 1: for off in range(zero, N, step)
    apply StmtsStruct.forRangeInt_cons (sv := Tile.scalar (0 : Int)) (ev := Tile.scalar (p.columns : Int))
      (stv := Tile.scalar p.block)
      (Pinv := fun cur u =>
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
    · solve_readsWithin_noload
    · simp only [evalOp, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Int.ofNat_eq_natCast]
    · solve_readsWithin_noload
    · simp only [evalOp]
    · solve_readsWithin_noload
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
      · solve_readsWithin_noload
      apply StmtsStruct.assign_opaque
      · have : HasReg u .ptr [] "X" := ⟨_, hX⟩
        solve_hasEval
      · apply op_readsWithin_load_ptr_maskOther (by solve_readsWithin_noload)
          (by solve_readsWithin_noload) (by solve_readsWithin_noload)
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
          Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast]
        rw [int_mul_nat_toNat (by omega)]
        exact Or.inl ⟨rfl, (cur + (j.val : Int)).toNat, by omega, rfl⟩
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
        (Pinv := fun cur u =>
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
      · solve_readsWithin_noload
      · simp only [evalOp, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Int.ofNat_eq_natCast]
      · solve_readsWithin_noload
      · simp only [evalOp]
      · solve_readsWithin_noload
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
        · solve_readsWithin_noload
        apply StmtsStruct.assign_opaque
        · have : HasReg u .ptr [] "X" := ⟨_, hX⟩
          solve_hasEval
        · apply op_readsWithin_load_ptr_maskOther (by solve_readsWithin_noload)
            (by solve_readsWithin_noload) (by solve_readsWithin_noload)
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
            Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast]
          rw [int_mul_nat_toNat (by omega)]
          exact Or.inl ⟨rfl, (cur + (j.val : Int)).toNat, by omega, rfl⟩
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
        apply StmtsStruct.forRangeInt_cons_hit (sv := Tile.scalar (0 : Int)) (ev := Tile.scalar (p.columns : Int))
          (stv := Tile.scalar p.block)
          (StepHit := fun cur a =>
            a.1 = p.y ∧ ∃ j : Fin p.block, cur + (j.val : Int) < (p.columns : Int) ∧
              a.2 = idx.toPids 0 * p.ySeqStride + idx.toPids 1 * p.yHeadStride +
                (cur + (j.val : Int)).toNat * p.yDimStride)
          (Pinv := fun cur u =>
            (0 : Int) ≤ cur ∧
            u.regs .int [p.block] "lanes" = some (Tile.vec (fun j : Fin p.block => (j.val : Int))) ∧
            u.regs .ptr [] "X" = some (Tile.scalar (p.x, idx.toPids 0 * p.xSeqStride + idx.toPids 1 * p.xHeadStride)) ∧
            u.regs .ptr [] "Y" = some (Tile.scalar (p.y, idx.toPids 0 * p.ySeqStride + idx.toPids 1 * p.yHeadStride)) ∧
            u.regs .ptr [] "W" = some (Tile.scalar (p.weight, idx.toPids 1 * p.weightHeadStride)) ∧
            HasReg u .real [] "mean" ∧
            HasReg u .real [] "rstd")
        · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hzero2]
        · solve_readsWithin_noload
        · simp only [evalOp, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Int.ofNat_eq_natCast]
        · solve_readsWithin_noload
        · simp only [evalOp]
        · solve_readsWithin_noload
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
          · solve_readsWithin_noload
          apply StmtsStruct.assign_exact (v := Tile.vec (fun j : Fin p.block => decide (cur + (j.val : Int) < (p.columns : Int))))
          · simp only [evalOp, BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some]
            apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
            simp only [Tile.cop, Tile.vec, Tile.scalar, ComparableDType.lt, Broadcast.leftIndex,
              Broadcast.rightIndex, Int.ofNat_eq_natCast]
            rfl
          · solve_readsWithin_noload
          -- __veritile_load_2 = tl.load(W + cols * stride_w_hd, mask=mask)
          apply StmtsStruct.assign_opaque
          · have : HasReg u .ptr [] "W" := ⟨_, hW⟩
            solve_hasEval
          · apply op_readsWithin_load_ptr_mask (by solve_readsWithin_noload) (by solve_readsWithin_noload)
            intro ptrs hptrs i hact
            obtain ⟨masks, hmasks, hmi⟩ := hact
            simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
              BlockState.setReg_same, hW, Option.bind_eq_bind, Option.bind_some] at hptrs hmasks
            cases hptrs; cases hmasks
            rcases i with ⟨j, ⟨⟩⟩
            simp only [Tile.vec, decide_eq_true_eq] at hmi
            simp only [Tile.ptrAdd, Tile.bop, Tile.vec, Tile.scalar, NumericDType.mul, NumericDType.int,
              Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast]
            rw [int_mul_nat_toNat (by omega)]
            exact Or.inr ⟨rfl, (cur + (j.val : Int)).toNat, by omega, rfl⟩
          intro _
          step_opaque_noload -- w
          -- __veritile_load_3 = tl.load(X + cols * stride_x_hd, mask=mask, other=0.0)
          apply StmtsStruct.assign_opaque
          · have : HasReg u .ptr [] "X" := ⟨_, hX⟩
            solve_hasEval
          · apply op_readsWithin_load_ptr_maskOther (by solve_readsWithin_noload)
              (by solve_readsWithin_noload) (by solve_readsWithin_noload)
            intro ptrs hptrs i hact
            obtain ⟨masks, hmasks, hmi⟩ := hact
            simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
              BlockState.setReg_same, hX, Option.bind_eq_bind, Option.bind_some] at hptrs hmasks
            cases hptrs; cases hmasks
            rcases i with ⟨j, ⟨⟩⟩
            simp only [Tile.vec, decide_eq_true_eq] at hmi
            simp only [Tile.ptrAdd, Tile.bop, Tile.vec, Tile.scalar, NumericDType.mul, NumericDType.int,
              Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast]
            rw [int_mul_nat_toNat (by omega)]
            exact Or.inl ⟨rfl, (cur + (j.val : Int)).toNat, by omega, rfl⟩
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
          · solve_readsWithin_noload
          · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
              BlockState.setReg_same]
          · solve_readsWithin_noload
          · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
              BlockState.setReg_same, hY, Option.bind_eq_bind, Option.bind_some]
            apply congrArg some; apply tile_eq_of_data; rintro ⟨j, ⟨⟩⟩
            simp only [Tile.ptrAdd, Tile.bop, Tile.vec, Tile.scalar, NumericDType.mul, NumericDType.int,
              Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast]
            congr 1; congr 1
            exact int_mul_nat_toNat (by omega) p.yDimStride
          · solve_readsWithin_noload
          · rintro ⟨j, ⟨⟩⟩ hmj
            simp only [Tile.vec, decide_eq_true_eq] at hmj
            exact ⟨rfl, (cur + (j.val : Int)).toNat, by omega, rfl⟩
          · intro u3 hregs3 _ _ _
            refine StmtsStruct.nil_hit (fun a ⟨⟨h1, j, hj, h2⟩, hn⟩ =>
              hn ⟨⟨j, PUnit.unit⟩, by simp only [Tile.vec, decide_eq_true_eq]; exact hj,
                Prod.ext h1.symm h2.symm⟩) ?_
            refine ⟨by simp only [Tile.scalar]; omega, ?_, ?_, ?_, ?_,
              by rw [HasReg, hregs3]; solve_hasReg, by rw [HasReg, hregs3]; solve_hasReg⟩ <;>
              rw [hregs3] <;>
              simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                hlanes, hX, hY, hW]
        · intro _ _ _ _ _ _ _
          refine StmtsStruct.nil_hit (fun a ⟨⟨h1, c, hc, h2⟩, hnY⟩ => ?_) trivial
          obtain ⟨h1', h2', h3'⟩ := div_mod_cover_int hBlock hc
          refine hnY ⟨c / p.block, h1', h1, ⟨c % p.block, Nat.mod_lt c hBlock⟩, h2', ?_⟩
          simp only [Tile.scalar]
          rw [h3']; exact h2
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

/-- Per-program input read domain for `layer_norm_welfold` / `fused_layernorm_triton` program `idx`. -/
def welfordNormReadDom (X W Bias : RegionName) (D : Nat) {S : Nat}
    (idx : GridIndex ⟨[S]⟩) : WriteFootprint :=
  fun a =>
    (a.1 = X ∧ ∃ c : Nat, c < D ∧ a.2 = idx.toPids 0 * D + c) ∨
    (a.1 = W ∧ ∃ c : Nat, c < D ∧ a.2 = c) ∨
    (a.1 = Bias ∧ ∃ c : Nat, c < D ∧ a.2 = c)

/-- Exact algorithm-layer projection for `layer_norm_welfold` (`rowKernel`, arbitrary `tree`). -/
theorem layerNormWelfold_alg_ok (X W Bias Y Mean Rstd : RegionName) (S D B : Nat)
    (tree : DSL.WelfordSource.Tree B) :
    (VeriTile.Bench.Repairs.LayerNormWelfold.SourceCode.rowKernel X W Bias Y Mean Rstd S D B tree).toAlgorithm? =
      Except.ok (VeriTile.Bench.Repairs.LayerNormWelfold.SourceCode.rowKernel X W Bias Y Mean Rstd S D B tree).toAlgKernel :=
  rfl

/-- Whole-grid structural opaque-FP contract for `layer_norm_welfold` (parametric in `tree : WelfordSource.Tree B`). -/
theorem layerNormWelfold_structural (X W Bias Y Mean Rstd : RegionName)
    (hnodup : [Y, Mean, Rstd].Nodup)
    {S D B : Nat} (hB : 0 < B) (tree : DSL.WelfordSource.Tree B) (s : BlockState) :
    GridStructural
      (VeriTile.Bench.Repairs.LayerNormWelfold.SourceCode.rowKernel X W Bias Y Mean Rstd S D B tree)
      ⟨[S]⟩ s
      (welfordNormWrites Y Mean Rstd D)
      (welfordNormReadDom X W Bias D) := by
  simp only [List.nodup_cons, List.mem_cons, List.not_mem_nil, or_false, not_or,
    ← ne_eq, List.nodup_nil, not_false_eq_true, and_true] at hnodup
  rcases hnodup with ⟨⟨hYM, hYR⟩, hMR⟩
  apply mkGridStructural _ _ _ (layerNormWelfold_alg_ok ..)
  · intro st idx _ _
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
    · solve_readsWithin_noload
    -- xindex = xoffset + expandDim 1 (arange 1)
    apply StmtsStruct.assign_exact (v := (⟨fun _ => idx.toPids 0⟩ : Tile .nat [1, 1]))
    · simp only [evalOp, evalOp_expandDim_arange_1, BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some]
      apply congrArg some; apply tile_eq_of_data; rintro ⟨i0, j0, ⟨⟩⟩
      have hi0 : i0 = ⟨0, Nat.zero_lt_one⟩ := Fin.eq_zero i0
      subst hi0
      simp only [Tile.bop, Tile.scalar, Tile.expandDim_data, TileShape.dropInsertedIndex,
        Tile.vec, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex, Nat.add_zero]
    · solve_readsWithin_noload
    -- xmask
    step_opaque_noload
    -- rbase = expandDim 0 (arange B)
    apply StmtsStruct.assign_exact (v := (⟨fun i => i.2.1.val⟩ : Tile .nat [1, B]))
    · simp only [evalOp_expandDim_arange_0]
      apply congrArg some; apply tile_eq_of_data; rintro ⟨i0, j, ⟨⟩⟩
      simp only [Tile.expandDim_data, TileShape.dropInsertedIndex, Tile.vec]
    · solve_readsWithin_noload
    -- x0 = xindex
    apply StmtsStruct.assign_exact (v := (⟨fun _ => idx.toPids 0⟩ : Tile .nat [1, 1]))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
        BlockState.setReg_same]
    · solve_readsWithin_noload
    step_opaque_noload -- _tmp3
    -- Loop 1: forRange "roffset" 0 D B
    apply StmtsStruct.forRange_cons (by omega)
      (Pinv := fun _ u =>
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
      · solve_readsWithin_noload
      -- rmask = rindex < D
      apply StmtsStruct.assign_exact (v := (⟨fun i => decide (cur + i.2.1.val < D)⟩ : Tile .bool [1, B]))
      · simp only [evalOp, BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some]
        apply congrArg some; apply tile_eq_of_data; rintro ⟨i0, j, ⟨⟩⟩
        simp only [Tile.cop, Tile.scalar, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex]
        rfl
      · solve_readsWithin_noload
      -- r1 = rindex
      apply StmtsStruct.assign_exact (v := (⟨fun i => cur + i.2.1.val⟩ : Tile .nat [1, B]))
      · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
          BlockState.setReg_same]
      · solve_readsWithin_noload
      -- __veritile_load_0 = tl.load(X + (r1 + D * x0), rmask, other=0.0)
      apply StmtsStruct.assign_opaque
      · have : HasReg u .nat [1, 1] "x0" := ⟨_, hx0⟩
        solve_hasEval
      · apply op_readsWithin_load_region_maskOther (by solve_readsWithin_noload)
          (by solve_readsWithin_noload) (by solve_readsWithin_noload)
        intro offs hoffs i hact
        obtain ⟨masks, hmasks, hmi⟩ := hact
        simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
          BlockState.setReg_same, hx0, Option.bind_eq_bind, Option.bind_some] at hoffs hmasks
        cases hoffs; cases hmasks
        rcases i with ⟨i0, j, ⟨⟩⟩
        simp only [decide_eq_true_eq] at hmi
        simp only [Tile.bop, Tile.scalar, NumericDType.add, NumericDType.mul,
          Broadcast.leftIndex, Broadcast.rightIndex, region_cast_self]
        exact Or.inl ⟨rfl, cur + j.val, hmi, by rw [Nat.add_comm, Nat.mul_comm]⟩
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
      step_opaque_noload -- tmp3 (uses welford_sum_hasEval & welford_sum_readsWithin)
      step_opaque_noload -- tmp5
      step_opaque_noload -- tmp6
      -- tl.debug_barrier()
      apply StmtsStruct.debug_barrier
      -- tl.store(Mean + x0, tmp6, None)
      apply StmtsStruct.store_region_none (offs := (⟨fun _ => idx.toPids 0⟩ : Tile .nat [1, 1]))
      · solve_hasEval
      · solve_readsWithin_noload
      · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hx0_1]
      · solve_readsWithin_noload
      · intro _; exact Or.inl (by simp only [region_cast_self])
      · intro u2 hregs2 _ _ _
        have hrbase2 : u2.regs .nat [1, B] "rbase" = some ⟨fun i => i.2.1.val⟩ := by
          rw [hregs2]; simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hrbase1]
        have hx0_2 : u2.regs .nat [1, 1] "x0" = some ⟨fun _ => idx.toPids 0⟩ := by
          rw [hregs2]; simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hx0_1]
        have htmp6_2 : HasReg u2 .real [1, 1] "tmp6" := by rw [HasReg, hregs2]; solve_hasReg
        step_opaque_noload -- _tmp12
        -- Loop 2: forRange "roffset" 0 D B
        apply StmtsStruct.forRange_cons (by omega)
          (Pinv := fun _ u =>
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
          · solve_readsWithin_noload
          apply StmtsStruct.assign_exact (v := (⟨fun i => decide (cur + i.2.1.val < D)⟩ : Tile .bool [1, B]))
          · simp only [evalOp, BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some]
            apply congrArg some; apply tile_eq_of_data; rintro ⟨i0, j, ⟨⟩⟩
            simp only [Tile.cop, Tile.scalar, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex]
            rfl
          · solve_readsWithin_noload
          apply StmtsStruct.assign_exact (v := (⟨fun i => cur + i.2.1.val⟩ : Tile .nat [1, B]))
          · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
              BlockState.setReg_same]
          · solve_readsWithin_noload
          apply StmtsStruct.assign_opaque
          · have : HasReg u .nat [1, 1] "x0" := ⟨_, hx0⟩
            solve_hasEval
          · apply op_readsWithin_load_region_maskOther (by solve_readsWithin_noload)
              (by solve_readsWithin_noload) (by solve_readsWithin_noload)
            intro offs hoffs i hact
            obtain ⟨masks, hmasks, hmi⟩ := hact
            simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
              BlockState.setReg_same, hx0, Option.bind_eq_bind, Option.bind_some] at hoffs hmasks
            cases hoffs; cases hmasks
            rcases i with ⟨i0, j, ⟨⟩⟩
            simp only [decide_eq_true_eq] at hmi
            simp only [Tile.bop, Tile.scalar, NumericDType.add, NumericDType.mul,
              Broadcast.leftIndex, Broadcast.rightIndex, region_cast_self]
            exact Or.inl ⟨rfl, cur + j.val, hmi, by rw [Nat.add_comm, Nat.mul_comm]⟩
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
          · solve_readsWithin_noload
          · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hx0_3]
          · solve_readsWithin_noload
          · intro _; exact Or.inr (Or.inl (by simp only [region_cast_self]))
          · intro u4 hregs4 _ _ _
            have hrbase4 : u4.regs .nat [1, B] "rbase" = some ⟨fun i => i.2.1.val⟩ := by
              rw [hregs4]; simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hrbase3]
            have hx0_4 : u4.regs .nat [1, 1] "x0" = some ⟨fun _ => idx.toPids 0⟩ := by
              rw [hregs4]; simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hx0_3]
            have htmp6_4 : HasReg u4 .real [1, 1] "tmp6" := by rw [HasReg, hregs4]; solve_hasReg
            have htmp18_4 : HasReg u4 .real [1, 1] "tmp18" := by rw [HasReg, hregs4]; solve_hasReg
            -- Loop 3: forRange "roffset" 0 D B
            apply StmtsStruct.forRange_cons_hit (by omega)
              (StepHit := fun cur a =>
                a.1 = Y ∧ ∃ j : Fin B, cur + j.val < D ∧ a.2 = idx.toPids 0 * D + (cur + j.val))
              (Pinv := fun _ u =>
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
              · solve_readsWithin_noload
              apply StmtsStruct.assign_exact (v := (⟨fun i => decide (cur + i.2.1.val < D)⟩ : Tile .bool [1, B]))
              · simp only [evalOp, BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some]
                apply congrArg some; apply tile_eq_of_data; rintro ⟨i0, j, ⟨⟩⟩
                simp only [Tile.cop, Tile.scalar, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex]
                rfl
              · solve_readsWithin_noload
              apply StmtsStruct.assign_exact (v := (⟨fun i => cur + i.2.1.val⟩ : Tile .nat [1, B]))
              · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                  BlockState.setReg_same]
              · solve_readsWithin_noload
              -- __veritile_load_2 (X)
              apply StmtsStruct.assign_opaque
              · have : HasReg u .nat [1, 1] "x0" := ⟨_, hx0⟩
                solve_hasEval
              · apply op_readsWithin_load_region_mask (by solve_readsWithin_noload) (by solve_readsWithin_noload)
                intro offs hoffs i hact
                obtain ⟨masks, hmasks, hmi⟩ := hact
                simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                  BlockState.setReg_same, hx0, Option.bind_eq_bind, Option.bind_some] at hoffs hmasks
                cases hoffs; cases hmasks
                rcases i with ⟨i0, j, ⟨⟩⟩
                simp only [decide_eq_true_eq] at hmi
                simp only [Tile.bop, Tile.scalar, NumericDType.add, NumericDType.mul,
                  Broadcast.leftIndex, Broadcast.rightIndex, region_cast_self]
                exact Or.inl ⟨rfl, cur + j.val, hmi, by rw [Nat.add_comm, Nat.mul_comm]⟩
              intro _
              step_opaque_noload -- tmp19
              -- __veritile_load_3 (W)
              apply StmtsStruct.assign_opaque
              · solve_hasEval
              · apply op_readsWithin_load_region_mask (by solve_readsWithin_noload) (by solve_readsWithin_noload)
                intro offs hoffs i hact
                obtain ⟨masks, hmasks, hmi⟩ := hact
                simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                  BlockState.setReg_same] at hoffs hmasks
                cases hoffs; cases hmasks
                rcases i with ⟨i0, j, ⟨⟩⟩
                simp only [decide_eq_true_eq] at hmi
                simp only [region_cast_self]
                exact Or.inr (Or.inl ⟨rfl, cur + j.val, hmi, rfl⟩)
              intro _
              step_opaque_noload -- tmp23
              -- __veritile_load_4 (Bias)
              apply StmtsStruct.assign_opaque
              · solve_hasEval
              · apply op_readsWithin_load_region_mask (by solve_readsWithin_noload) (by solve_readsWithin_noload)
                intro offs hoffs i hact
                obtain ⟨masks, hmasks, hmi⟩ := hact
                simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                  BlockState.setReg_same] at hoffs hmasks
                cases hoffs; cases hmasks
                rcases i with ⟨i0, j, ⟨⟩⟩
                simp only [decide_eq_true_eq] at hmi
                simp only [region_cast_self]
                exact Or.inr (Or.inr ⟨rfl, cur + j.val, hmi, rfl⟩)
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
              · solve_readsWithin_noload
              · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                  BlockState.setReg_same]
              · solve_readsWithin_noload
              · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                  BlockState.setReg_same, hx0, Option.bind_eq_bind, Option.bind_some]
                apply congrArg some; apply tile_eq_of_data; rintro ⟨i0, j, ⟨⟩⟩
                simp only [Tile.bop, Tile.scalar, NumericDType.add, NumericDType.mul,
                  Broadcast.leftIndex, Broadcast.rightIndex]
                rw [Nat.add_comm, Nat.mul_comm]
              · solve_readsWithin_noload
              · rintro ⟨i0, j, ⟨⟩⟩ hmj
                simp only [decide_eq_true_eq] at hmj
                exact Or.inr (Or.inr ⟨by simp only [region_cast_cast], cur + j.val, hmj, rfl⟩)
              · intro u5 hregs5 _ _ _
                refine StmtsStruct.nil_hit (fun a ⟨⟨h1, j, hj, h2⟩, hn⟩ =>
                  hn ⟨⟨⟨0, Nat.zero_lt_one⟩, j, PUnit.unit⟩, by simp only [decide_eq_true_eq]; exact hj,
                    Prod.ext (by simp only [region_cast_cast]; exact h1.symm) h2.symm⟩) ?_
                refine ⟨?_, ?_, by rw [HasReg, hregs5]; solve_hasReg, by rw [HasReg, hregs5]; solve_hasReg⟩ <;>
                  rw [hregs5] <;>
                  simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hrbase, hx0]
            · intro _ _ _ _ _ _ _
              refine StmtsStruct.nil_hit (fun a ⟨⟨⟨hW, hnM⟩, hnR⟩, hnY⟩ => ?_) trivial
              rcases hW with hM | hR | ⟨h1, c, hc, h2⟩
              · exact hnM ⟨⟨⟨0, Nat.zero_lt_one⟩, ⟨0, Nat.zero_lt_one⟩, PUnit.unit⟩,
                  by simp only [region_cast_self]; exact hM.symm⟩
              · exact hnR ⟨⟨⟨0, Nat.zero_lt_one⟩, ⟨0, Nat.zero_lt_one⟩, PUnit.unit⟩,
                  by simp only [region_cast_self]; exact hR.symm⟩
              · obtain ⟨h1', h2'⟩ := div_mod_cover_nat hB hc
                refine hnY ⟨c / B, h1', h1, ⟨c % B, Nat.mod_lt c hB⟩, ?_, ?_⟩
                · rw [h2']; exact hc
                · rw [h2']; exact h2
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
    (hnodup : [Y, Mean, Rstd].Nodup)
    {S D B : Nat} (hB : 0 < B)
    (tree : VeriTile.Bench.Repairs.FusedLayernormTriton.Kernels.ReductionTree B)
    (s : BlockState) :
    GridStructural
      (VeriTile.Bench.Repairs.FusedLayernormTriton.Kernels.kernel X W Bias Y Mean Rstd S D B tree)
      ⟨[S]⟩ s
      (welfordNormWrites Y Mean Rstd D)
      (welfordNormReadDom X W Bias D) := by
  simp only [List.nodup_cons, List.mem_cons, List.not_mem_nil, or_false, not_or,
    ← ne_eq, List.nodup_nil, not_false_eq_true, and_true] at hnodup
  rcases hnodup with ⟨⟨hYM, hYR⟩, hMR⟩
  apply mkGridStructural _ _ _ (fusedLayernormTriton_alg_ok ..)
  · intro st idx _ _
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
    · solve_readsWithin_noload
    step_opaque_noload -- step
    -- xoffset = program_id(0).to(int64) * 1
    apply StmtsStruct.assign_exact (v := Tile.scalar (idx.toPids 0 : Int))
    · simp only [evalOp, BlockState.setReg_pids, BlockState.withGridIndex, BlockState.withPids,
        BlockState.withNumPids, Option.bind_eq_bind, Option.bind_some, Tile.bop, Tile.scalar,
        NumericDType.mul, NumericDType.int, Broadcast.leftIndex, Broadcast.rightIndex,
        Int.ofNat_eq_natCast, Int.mul_one]
    · solve_readsWithin_noload
    -- xindex = xoffset + expandDim 1 (arange 1).to(int64)
    apply StmtsStruct.assign_exact (v := (⟨fun _ => (idx.toPids 0 : Int)⟩ : Tile .int [1, 1]))
    · simp only [evalOp, evalOp_expandDim_arange_1, BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some]
      apply congrArg some; apply tile_eq_of_data; rintro ⟨i0, j0, ⟨⟩⟩
      have hi0 : i0 = ⟨0, Nat.zero_lt_one⟩ := Fin.eq_zero i0
      subst hi0
      simp only [Tile.bop, Tile.scalar, Tile.expandDim_data, TileShape.dropInsertedIndex,
        Tile.vec, NumericDType.add, NumericDType.int, Broadcast.leftIndex, Broadcast.rightIndex,
        Int.ofNat_eq_natCast, Nat.cast_zero, Int.add_zero]
    · solve_readsWithin_noload
    step_opaque_noload -- xmask
    -- rbase = expandDim 0 (arange B).to(int64)
    apply StmtsStruct.assign_exact (v := (⟨fun i => (i.2.1.val : Int)⟩ : Tile .int [1, B]))
    · simp only [evalOp, evalOp_expandDim_arange_0, Option.bind_eq_bind, Option.bind_some]
      apply congrArg some; apply tile_eq_of_data; rintro ⟨i0, j, ⟨⟩⟩
      simp only [Tile.expandDim_data, TileShape.dropInsertedIndex, Tile.vec, Int.ofNat_eq_natCast]
    · solve_readsWithin_noload
    -- x0 = xindex
    apply StmtsStruct.assign_exact (v := (⟨fun _ => (idx.toPids 0 : Int)⟩ : Tile .int [1, 1]))
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
        BlockState.setReg_same]
    · solve_readsWithin_noload
    step_opaque_noload -- tmp3_mean
    step_opaque_noload -- tmp3_m2
    step_opaque_noload -- tmp3_weight
    -- Loop 1: for roffset in range(zero, rnumel, step)
    apply StmtsStruct.forRangeInt_cons (sv := Tile.scalar (0 : Int)) (ev := Tile.scalar (D : Int))
      (stv := Tile.scalar B)
      (Pinv := fun cur u =>
        (0 : Int) ≤ cur ∧
        u.regs .int [] "zero" = some (Tile.scalar (0 : Int)) ∧
        u.regs .int [1, B] "rbase" = some ⟨fun i => (i.2.1.val : Int)⟩ ∧
        u.regs .int [1, 1] "x0" = some ⟨fun _ => (idx.toPids 0 : Int)⟩ ∧
        HasReg u .real [1, B] "tmp3_mean" ∧
        HasReg u .real [1, B] "tmp3_m2" ∧
        HasReg u .real [1, B] "tmp3_weight")
    · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
        BlockState.setReg_same]
    · solve_readsWithin_noload
    · simp only [evalOp, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Int.ofNat_eq_natCast]
    · solve_readsWithin_noload
    · simp only [evalOp]
    · solve_readsWithin_noload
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
      · solve_readsWithin_noload
      -- rmask = rindex < D
      apply StmtsStruct.assign_exact (v := (⟨fun i => decide (cur + (i.2.1.val : Int) < (D : Int))⟩ : Tile .bool [1, B]))
      · simp only [evalOp, BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some]
        apply congrArg some; apply tile_eq_of_data; rintro ⟨i0, j, ⟨⟩⟩
        simp only [Tile.cop, Tile.scalar, ComparableDType.lt, Broadcast.leftIndex,
          Broadcast.rightIndex, Int.ofNat_eq_natCast]
        rfl
      · solve_readsWithin_noload
      -- r1 = rindex
      apply StmtsStruct.assign_exact (v := (⟨fun i => cur + (i.2.1.val : Int)⟩ : Tile .int [1, B]))
      · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
          BlockState.setReg_same]
      · solve_readsWithin_noload
      -- __veritile_load_0 (X)
      apply StmtsStruct.assign_opaque
      · have : HasReg u .int [1, 1] "x0" := ⟨_, hx0⟩
        solve_hasEval
      · apply op_readsWithin_load_region_mask (by solve_readsWithin_noload) (by solve_readsWithin_noload)
        intro offs hoffs i hact
        obtain ⟨masks, hmasks, hmi⟩ := hact
        simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
          BlockState.setReg_same, hx0, Option.bind_eq_bind, Option.bind_some] at hoffs hmasks
        cases hoffs; cases hmasks
        rcases i with ⟨i0, j, ⟨⟩⟩
        simp only [decide_eq_true_eq] at hmi
        simp only [Tile.bop, Tile.scalar, NumericDType.add, NumericDType.mul, NumericDType.int,
          Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast, region_cast_self]
        rw [int_add_mul_nat_toNat (by omega)]
        exact Or.inl ⟨rfl, (cur + (j.val : Int)).toNat, by omega, rfl⟩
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
      · solve_readsWithin_noload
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
        have hwelRead := welford_expr_readsWithin (welfordNormReadDom X W Bias D idx)
          (.ref .real [1, B] "tmp3_mean") (.ref .real [1, B] "tmp3_m2") (.ref .real [1, B] "tmp3_weight")
          u1 (readsWithin_ref _ _ _ _ _) (readsWithin_ref _ _ _ _ _) (readsWithin_ref _ _ _ _ _)
          (VeriTile.Bench.Repairs.FusedLayernormTriton.Kernels.sourceTree tree)
        -- tmp3_tmp
        apply StmtsStruct.assign_opaque
        · exact hasEval_full [1] hwelEval.1
        · exact readsWithin_full hwelRead.1
        intro _
        -- tmp4_tmp
        apply StmtsStruct.assign_opaque
        · exact hasEval_full [1] (welford_expr_hasEval
            (.ref .real [1, B] "tmp3_mean") (.ref .real [1, B] "tmp3_m2") (.ref .real [1, B] "tmp3_weight")
            _ (by apply hasEval_ref; solve_hasReg) (by apply hasEval_ref; solve_hasReg) (by apply hasEval_ref; solve_hasReg)
            (VeriTile.Bench.Repairs.FusedLayernormTriton.Kernels.sourceTree tree)).2.1
        · exact readsWithin_full (welford_expr_readsWithin (welfordNormReadDom X W Bias D idx)
            (.ref .real [1, B] "tmp3_mean") (.ref .real [1, B] "tmp3_m2") (.ref .real [1, B] "tmp3_weight")
            _ (readsWithin_ref _ _ _ _ _) (readsWithin_ref _ _ _ _ _) (readsWithin_ref _ _ _ _ _)
            (VeriTile.Bench.Repairs.FusedLayernormTriton.Kernels.sourceTree tree)).2.1
        intro _
        -- tmp5_tmp
        apply StmtsStruct.assign_opaque
        · exact hasEval_full [1] (welford_expr_hasEval
            (.ref .real [1, B] "tmp3_mean") (.ref .real [1, B] "tmp3_m2") (.ref .real [1, B] "tmp3_weight")
            _ (by apply hasEval_ref; solve_hasReg) (by apply hasEval_ref; solve_hasReg) (by apply hasEval_ref; solve_hasReg)
            (VeriTile.Bench.Repairs.FusedLayernormTriton.Kernels.sourceTree tree)).2.2
        · exact readsWithin_full (welford_expr_readsWithin (welfordNormReadDom X W Bias D idx)
            (.ref .real [1, B] "tmp3_mean") (.ref .real [1, B] "tmp3_m2") (.ref .real [1, B] "tmp3_weight")
            _ (readsWithin_ref _ _ _ _ _) (readsWithin_ref _ _ _ _ _) (readsWithin_ref _ _ _ _ _)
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
        · solve_readsWithin_noload
        · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
            hx0_2, Option.bind_eq_bind, Option.bind_some, Int.toNat_natCast]
        · solve_readsWithin_noload
        · intro _; exact Or.inl (by simp only [region_cast_self])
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
          · solve_readsWithin_noload
          · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
              hx0_3, Option.bind_eq_bind, Option.bind_some, Int.toNat_natCast]
          · solve_readsWithin_noload
          · intro _; exact Or.inr (Or.inl (by simp only [region_cast_self]))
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
            apply StmtsStruct.forRangeInt_cons_hit (sv := Tile.scalar (0 : Int)) (ev := Tile.scalar (D : Int))
              (stv := Tile.scalar B)
              (StepHit := fun cur a =>
                a.1 = Y ∧ ∃ j : Fin B, cur + (j.val : Int) < (D : Int) ∧
                  a.2 = idx.toPids 0 * D + (cur + (j.val : Int)).toNat)
              (Pinv := fun cur u =>
                (0 : Int) ≤ cur ∧
                u.regs .int [1, B] "rbase" = some ⟨fun i => (i.2.1.val : Int)⟩ ∧
                u.regs .int [1, 1] "x0" = some ⟨fun _ => (idx.toPids 0 : Int)⟩ ∧
                HasReg u .real [1, 1] "tmp3" ∧
                HasReg u .real [1, 1] "tmp10")
            · simp only [evalOp, hzero4]
            · solve_readsWithin_noload
            · simp only [evalOp, Option.bind_eq_bind, Option.bind_some, Tile.scalar, Int.ofNat_eq_natCast]
            · solve_readsWithin_noload
            · simp only [evalOp]
            · solve_readsWithin_noload
            · exact Nat.ne_of_gt hB
            · exact ⟨le_refl 0, hrbase4, hx0_4, htmp3_4, htmp10_4⟩
            · intro cur u _ ⟨hcurNN, hrbase, hx0, htmp3, htmp10⟩
              apply StmtsStruct.assign_exact (v := (⟨fun i => cur + (i.2.1.val : Int)⟩ : Tile .int [1, B]))
              · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                  BlockState.setReg_same, hrbase, Option.bind_eq_bind, Option.bind_some]
                apply congrArg some; apply tile_eq_of_data; rintro ⟨i0, j, ⟨⟩⟩
                simp only [Tile.bop, Tile.scalar, NumericDType.add, NumericDType.int,
                  Broadcast.leftIndex, Broadcast.rightIndex]
              · solve_readsWithin_noload
              apply StmtsStruct.assign_exact (v := (⟨fun i => decide (cur + (i.2.1.val : Int) < (D : Int))⟩ : Tile .bool [1, B]))
              · simp only [evalOp, BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some]
                apply congrArg some; apply tile_eq_of_data; rintro ⟨i0, j, ⟨⟩⟩
                simp only [Tile.cop, Tile.scalar, ComparableDType.lt, Broadcast.leftIndex,
                  Broadcast.rightIndex, Int.ofNat_eq_natCast]
                rfl
              · solve_readsWithin_noload
              apply StmtsStruct.assign_exact (v := (⟨fun i => cur + (i.2.1.val : Int)⟩ : Tile .int [1, B]))
              · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                  BlockState.setReg_same]
              · solve_readsWithin_noload
              -- __veritile_load_1 (X)
              apply StmtsStruct.assign_opaque
              · have : HasReg u .int [1, 1] "x0" := ⟨_, hx0⟩
                solve_hasEval
              · apply op_readsWithin_load_region_mask (by solve_readsWithin_noload) (by solve_readsWithin_noload)
                intro offs hoffs i hact
                obtain ⟨masks, hmasks, hmi⟩ := hact
                simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                  BlockState.setReg_same, hx0, Option.bind_eq_bind, Option.bind_some] at hoffs hmasks
                cases hoffs; cases hmasks
                rcases i with ⟨i0, j, ⟨⟩⟩
                simp only [decide_eq_true_eq] at hmi
                simp only [Tile.bop, Tile.scalar, NumericDType.add, NumericDType.mul, NumericDType.int,
                  Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast, region_cast_self]
                rw [int_add_mul_nat_toNat (by omega)]
                exact Or.inl ⟨rfl, (cur + (j.val : Int)).toNat, by omega, rfl⟩
              intro _
              step_opaque_noload -- tmp11
              -- __veritile_load_2 (W)
              apply StmtsStruct.assign_opaque
              · solve_hasEval
              · apply op_readsWithin_load_region_mask (by solve_readsWithin_noload) (by solve_readsWithin_noload)
                intro offs hoffs i hact
                obtain ⟨masks, hmasks, hmi⟩ := hact
                simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                  BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some] at hoffs hmasks
                cases hoffs; cases hmasks
                rcases i with ⟨i0, j, ⟨⟩⟩
                simp only [decide_eq_true_eq] at hmi
                simp only [region_cast_self]
                exact Or.inr (Or.inl ⟨rfl, (cur + (j.val : Int)).toNat, by omega, rfl⟩)
              intro _
              step_opaque_noload -- tmp15
              -- __veritile_load_3 (Bias)
              apply StmtsStruct.assign_opaque
              · solve_hasEval
              · apply op_readsWithin_load_region_mask (by solve_readsWithin_noload) (by solve_readsWithin_noload)
                intro offs hoffs i hact
                obtain ⟨masks, hmasks, hmi⟩ := hact
                simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                  BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some] at hoffs hmasks
                cases hoffs; cases hmasks
                rcases i with ⟨i0, j, ⟨⟩⟩
                simp only [decide_eq_true_eq] at hmi
                simp only [region_cast_self]
                exact Or.inr (Or.inr ⟨rfl, (cur + (j.val : Int)).toNat, by omega, rfl⟩)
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
              · solve_readsWithin_noload
              · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                  BlockState.setReg_same]
              · solve_readsWithin_noload
              · simp only [evalOp, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true,
                  BlockState.setReg_same, hx0, Option.bind_eq_bind, Option.bind_some]
                apply congrArg some; apply tile_eq_of_data; rintro ⟨i0, j, ⟨⟩⟩
                simp only [Tile.bop, Tile.scalar, NumericDType.add, NumericDType.mul,
                  Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast]
                exact int_add_mul_nat_toNat (by omega) D (idx.toPids 0)
              · solve_readsWithin_noload
              · rintro ⟨i0, j, ⟨⟩⟩ hmj
                simp only [decide_eq_true_eq] at hmj
                exact Or.inr (Or.inr ⟨by simp only [region_cast_cast], (cur + (j.val : Int)).toNat, by omega, rfl⟩)
              · intro u5 hregs5 _ _ _
                refine StmtsStruct.nil_hit (fun a ⟨⟨h1, j, hj, h2⟩, hn⟩ =>
                  hn ⟨⟨⟨0, Nat.zero_lt_one⟩, j, PUnit.unit⟩, by simp only [decide_eq_true_eq]; exact hj,
                    Prod.ext (by simp only [region_cast_cast]; exact h1.symm) h2.symm⟩) ?_
                refine ⟨by simp only [Tile.scalar]; omega, ?_, ?_,
                  by rw [HasReg, hregs5]; solve_hasReg, by rw [HasReg, hregs5]; solve_hasReg⟩ <;>
                  rw [hregs5] <;>
                  simp only [BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hrbase, hx0]
            · intro _ _ _ _ _ _ _
              refine StmtsStruct.nil_hit (fun a ⟨⟨⟨hW, hnM⟩, hnR⟩, hnY⟩ => ?_) trivial
              rcases hW with hM | hR | ⟨h1, c, hc, h2⟩
              · exact hnM ⟨⟨⟨0, Nat.zero_lt_one⟩, ⟨0, Nat.zero_lt_one⟩, PUnit.unit⟩,
                  by simp only [region_cast_self]; exact hM.symm⟩
              · exact hnR ⟨⟨⟨0, Nat.zero_lt_one⟩, ⟨0, Nat.zero_lt_one⟩, PUnit.unit⟩,
                  by simp only [region_cast_self]; exact hR.symm⟩
              · obtain ⟨h1', h2', h3'⟩ := div_mod_cover_int hB hc
                refine hnY ⟨c / B, h1', h1, ⟨c % B, Nat.mod_lt c hB⟩, h2', ?_⟩
                simp only [Tile.scalar]
                rw [h3']; exact h2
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
existence, masked/stride-padded exterior write-frame preservation,
cross-program footprint disjointness, and per-program read-domain locality
across 1D and 2D LayerNorm/RMSNorm grids. -/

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

private theorem mkIdx1D_toPids0 {M : Nat} (r : Nat) (hr : r < M) :
    (mkIdx1D r hr).toPids 0 = r := by
  have h := GridIndex.toPids_in_rank (mkIdx1D r hr) ⟨0, Nat.zero_lt_one⟩
  simpa only [mkIdx1D] using h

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
    plus untouched input `("X", 0)`, cross-program disjointness between rows `0` and `1`, and
    per-program read-domain locality (modifying row 1's input `("X", 4)` preserves row 0's output `("Y", 0)`). -/
theorem witness_rmsNormTriton_2x4 :
    let mPerturbed : RegionName → Nat → MemCell :=
      fun r o => if r = "X" ∧ o = 4 then MemCell.of .real (some 42) else witnessInitState.mem r o
    (∃ F : BlockState,
      Nonempty (Kernel.GridLaunchedOrdinary
        (VeriTile.Bench.TritonBenchG.RmsNormTriton.kernel "Y" "X" "W" 4 1 4 1 3 (1e-5 : ℝ) 4).toAlgKernel
        ⟨[2]⟩ witnessInitState F) ∧
      F.mem "Y" 3 = witnessInitState.mem "Y" 3 ∧
      F.mem "Y" 7 = witnessInitState.mem "Y" 7 ∧
      F.mem "X" 0 = witnessInitState.mem "X" 0) ∧
    (∃ F₂ : BlockState,
      Nonempty (Kernel.GridLaunchedOrdinary
        (VeriTile.Bench.TritonBenchG.RmsNormTriton.kernel "Y" "X" "W" 4 1 4 1 3 (1e-5 : ℝ) 4).toAlgKernel
        ⟨[2]⟩ { witnessInitState with mem := mPerturbed } F₂)) ∧
    (∀ F₁ F₂ : BlockState,
      Kernel.GridLaunchedOrdinary
        (VeriTile.Bench.TritonBenchG.RmsNormTriton.kernel "Y" "X" "W" 4 1 4 1 3 (1e-5 : ℝ) 4).toAlgKernel
        ⟨[2]⟩ witnessInitState F₁ →
      Kernel.GridLaunchedOrdinary
        (VeriTile.Bench.TritonBenchG.RmsNormTriton.kernel "Y" "X" "W" 4 1 4 1 3 (1e-5 : ℝ) 4).toAlgKernel
        ⟨[2]⟩ { witnessInitState with mem := mPerturbed } F₂ →
      F₂.mem "Y" 0 = F₁.mem "Y" 0) ∧
    WriteFootprint.disjoint
      (rmsNormTritonWrites "Y" 4 1 3 4 (mkIdx1D (M := 2) 0 (by decide)))
      (rmsNormTritonWrites "Y" 4 1 3 4 (mkIdx1D (M := 2) 1 (by decide))) := by
  intro mPerturbed
  have hS := rmsNormTriton_structural "Y" "X" "W"
    (M := 2) (yr := 4) (yc := 1) (xr := 4) (xc := 1)
    (N := 3) (B := 4) (1e-5 : ℝ) (by decide) (by decide) witnessInitState
  have hS2 := rmsNormTriton_structural "Y" "X" "W"
    (M := 2) (yr := 4) (yc := 1) (xr := 4) (xc := 1)
    (N := 3) (B := 4) (1e-5 : ℝ) (by decide) (by decide) { witnessInitState with mem := mPerturbed }
  obtain ⟨F, ⟨hL⟩⟩ := hS.launch_exists
  refine ⟨⟨F, ⟨hL⟩, ?_, ?_, ?_⟩, hS2.launch_exists, ?_, hS.writes_disjoint _ _ (by
    intro heq
    have h0 := congrFun heq ⟨0, by decide⟩
    simp only [mkIdx1D, Fin.mk.injEq] at h0
    omega)⟩
  · apply hS.frame F hL
    intro idx ⟨_, c, hc, ho⟩
    have hpid : idx.toPids 0 < 2 := gridIndex1D_pid0_lt idx
    omega
  · apply hS.frame F hL
    intro idx ⟨_, c, hc, ho⟩
    have hpid : idx.toPids 0 < 2 := gridIndex1D_pid0_lt idx
    omega
  · apply hS.frame F hL
    intro idx ⟨hYX, _⟩
    exact (by decide : ("X" : RegionName) ≠ "Y") hYX
  · intro F₁ F₂ hL₁ hL₂
    refine hS.read_locality mPerturbed F₁ F₂ hL₁ hL₂ (mkIdx1D (M := 2) 0 (by decide)) ?_ "Y" 0 ?_
    · intro r o hdom
      dsimp only [mPerturbed]
      split
      · next h =>
        rcases h with ⟨rfl, rfl⟩
        rcases hdom with ⟨_, c, hc, ho⟩ | ⟨hXW, _⟩
        · rw [mkIdx1D_toPids0] at ho; omega
        · exact absurd hXW (by decide)
      · rfl
    · exact ⟨rfl, ⟨0, by decide⟩, by decide, by rw [mkIdx1D_toPids0]; rfl⟩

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
    (by decide) (by decide) (by decide)
    (M := 2) (N := 3) (B := 4) (1e-5 : ℝ) Bool.true witnessInitState
  obtain ⟨F, ⟨hL⟩⟩ := hS.launch_exists
  refine ⟨⟨F, ⟨hL⟩, ?_, ?_, ?_⟩, hS.writes_disjoint _ _ (by
    intro heq
    have h0 := congrFun heq ⟨0, by decide⟩
    simp only [mkIdx1D, Fin.mk.injEq] at h0
    omega)⟩
  · apply hS.frame F hL
    intro idx h
    rcases h with h1 | h2 | ⟨_, c, hc, ho⟩
    · exact (by decide : ("Y" : RegionName) ≠ "r") (congrArg Prod.fst h1)
    · exact (by decide : ("Y" : RegionName) ≠ "mu") (congrArg Prod.fst h2)
    · have hpid : idx.toPids 0 < 2 := gridIndex1D_pid0_lt idx
      omega
  · apply hS.frame F hL
    intro idx h
    rcases h with h1 | h2 | ⟨h3, _⟩
    · exact (by decide : ("mu" : RegionName) ≠ "r") (congrArg Prod.fst h1)
    · have hpid : idx.toPids 0 < 2 := gridIndex1D_pid0_lt idx
      have := congrArg Prod.snd h2
      omega
    · exact (by decide : ("mu" : RegionName) ≠ "Y") h3
  · apply hS.frame F hL
    intro idx h
    rcases h with h1 | h2 | ⟨h3, _⟩
    · exact (by decide : ("X" : RegionName) ≠ "r") (congrArg Prod.fst h1)
    · exact (by decide : ("X" : RegionName) ≠ "mu") (congrArg Prod.fst h2)
    · exact (by decide : ("X" : RegionName) ≠ "Y") h3

/-- Concrete zero-binder witness 3 (`layer_norm_triton` multi-chunk loop, 2 rows, `N = 6`, `stride = 8`, `BLOCK_SIZE = 4`):
    proves ordinary grid launch existence, stride-padding preservation at `("Y", 6)` and `("Y", 14)`
    plus `("Mean", 2)`, per-program read-domain locality (modifying row 1's `("X", 8)` preserves row 0's `("Y", 0)`),
    and cross-program disjointness between rows `0` and `1`. -/
theorem witness_layerNormTriton_2x6 :
    let mPerturbed : RegionName → Nat → MemCell :=
      fun r o => if r = "X" ∧ o = 8 then MemCell.of .real (some 99) else witnessInitState.mem r o
    (∃ F : BlockState,
      Nonempty (Kernel.GridLaunchedOrdinary
        (VeriTile.Bench.Repairs.LayerNormTriton.forwardKernel "X" "Y" "W" "B" "Mean" "Rstd" 8 6 4 (1e-5 : ℝ)).toAlgKernel
        ⟨[2]⟩ witnessInitState F) ∧
      F.mem "Y" 6 = witnessInitState.mem "Y" 6 ∧
      F.mem "Y" 14 = witnessInitState.mem "Y" 14 ∧
      F.mem "Mean" 2 = witnessInitState.mem "Mean" 2) ∧
    (∀ F₁ F₂ : BlockState,
      Kernel.GridLaunchedOrdinary
        (VeriTile.Bench.Repairs.LayerNormTriton.forwardKernel "X" "Y" "W" "B" "Mean" "Rstd" 8 6 4 (1e-5 : ℝ)).toAlgKernel
        ⟨[2]⟩ witnessInitState F₁ →
      Kernel.GridLaunchedOrdinary
        (VeriTile.Bench.Repairs.LayerNormTriton.forwardKernel "X" "Y" "W" "B" "Mean" "Rstd" 8 6 4 (1e-5 : ℝ)).toAlgKernel
        ⟨[2]⟩ { witnessInitState with mem := mPerturbed } F₂ →
      F₂.mem "Y" 0 = F₁.mem "Y" 0) ∧
    WriteFootprint.disjoint
      (layerNormTritonFwdWrites "Y" "Mean" "Rstd" 8 6 (mkIdx1D (M := 2) 0 (by decide)))
      (layerNormTritonFwdWrites "Y" "Mean" "Rstd" 8 6 (mkIdx1D (M := 2) 1 (by decide))) := by
  intro mPerturbed
  have hS := layerNormTriton_forward_structural "X" "Y" "W" "B" "Mean" "Rstd"
    (by decide) (M := 2) (stride := 8) (N := 6) (BLOCK_SIZE := 4) (1e-5 : ℝ)
    (by decide) (by decide) witnessInitState
  obtain ⟨F, ⟨hL⟩⟩ := hS.launch_exists
  refine ⟨⟨F, ⟨hL⟩, ?_, ?_, ?_⟩, ?_, hS.writes_disjoint _ _ (by
    intro heq
    have h0 := congrFun heq ⟨0, by decide⟩
    simp only [mkIdx1D, Fin.mk.injEq] at h0
    omega)⟩
  · apply hS.frame F hL
    intro idx h
    rcases h with h1 | h2 | ⟨_, c, hc, ho⟩
    · exact (by decide : ("Y" : RegionName) ≠ "Mean") (congrArg Prod.fst h1)
    · exact (by decide : ("Y" : RegionName) ≠ "Rstd") (congrArg Prod.fst h2)
    · have hpid : idx.toPids 0 < 2 := gridIndex1D_pid0_lt idx
      omega
  · apply hS.frame F hL
    intro idx h
    rcases h with h1 | h2 | ⟨_, c, hc, ho⟩
    · exact (by decide : ("Y" : RegionName) ≠ "Mean") (congrArg Prod.fst h1)
    · exact (by decide : ("Y" : RegionName) ≠ "Rstd") (congrArg Prod.fst h2)
    · have hpid : idx.toPids 0 < 2 := gridIndex1D_pid0_lt idx
      omega
  · apply hS.frame F hL
    intro idx h
    rcases h with h1 | h2 | ⟨h3, _⟩
    · have hpid : idx.toPids 0 < 2 := gridIndex1D_pid0_lt idx
      have := congrArg Prod.snd h1
      omega
    · exact (by decide : ("Mean" : RegionName) ≠ "Rstd") (congrArg Prod.fst h2)
    · exact (by decide : ("Mean" : RegionName) ≠ "Y") h3
  · intro F₁ F₂ hL₁ hL₂
    refine hS.read_locality mPerturbed F₁ F₂ hL₁ hL₂ (mkIdx1D (M := 2) 0 (by decide)) ?_ "Y" 0 ?_
    · intro r o hdom
      dsimp only [mPerturbed]
      split
      · next h =>
        rcases h with ⟨rfl, rfl⟩
        rcases hdom with ⟨_, c, hc, ho⟩ | ⟨hXW, _⟩ | ⟨hXB, _⟩
        · rw [mkIdx1D_toPids0] at ho; omega
        · exact absurd hXW (by decide)
        · exact absurd hXB (by decide)
      · rfl
    · exact Or.inr (Or.inr ⟨rfl, 0, by decide, by rw [mkIdx1D_toPids0]⟩)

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
    (SeqLen := 2) (Heads := 2)
    (by decide) (by decide) (by decide) (by decide)
    witnessInitStateEps heps
  obtain ⟨F, ⟨hL⟩⟩ := hS.launch_exists
  refine ⟨⟨F, ⟨hL⟩, ?_, ?_, ?_⟩, hS.writes_disjoint _ _ (by
    intro heq
    have h1 := congrFun heq ⟨1, by decide⟩
    simp only [mkIdx2D, Nat.one_ne_zero, ↓reduceDIte, Fin.mk.injEq] at h1
    omega), hS.writes_disjoint _ _ (by
    intro heq
    have h0 := congrFun heq ⟨0, by decide⟩
    simp only [mkIdx2D, ↓reduceDIte, Fin.mk.injEq] at h0
    omega)⟩
  · apply hS.frame F hL
    intro idx ⟨_, c, hc, ho⟩
    have h0 : idx.toPids 0 < 2 := gridIndex2D_pid0_lt idx
    have h1 : idx.toPids 1 < 2 := gridIndex2D_pid1_lt idx
    dsimp only [p] at hc ho
    omega
  · apply hS.frame F hL
    intro idx ⟨_, c, hc, ho⟩
    have h0 : idx.toPids 0 < 2 := gridIndex2D_pid0_lt idx
    have h1 : idx.toPids 1 < 2 := gridIndex2D_pid1_lt idx
    dsimp only [p] at hc ho
    omega
  · apply hS.frame F hL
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
